#[macro_use]
mod common;

use common::assert_close;
use ql_ad::{Dual2, Real, TapeScope};
use ql_exotics::{
    AnalyticBinaryBarrierEngine, AnalyticDoubleBarrierBinaryEngine, BarrierEngineError,
    BarrierType, BinaryBarrierPayoff, BinaryBarrierSettlement, BjerksundStenslandSpreadEngine,
    DatedBarrierOption, DatedBarrierRebateTiming, DatedDoubleBarrierOption,
    DatedFixedLookbackOption, DatedFloatingLookbackOption, DatedLookbackError,
    DatedLookbackHistory, DatedQuantoBarrierMarket, DatedQuantoBarrierOption,
    DatedSpreadOptionSpec, DoubleBarrierBinarySettlement, DoubleBarrierBinarySpec,
    DoubleBarrierOptionSpec, DoubleBarrierType, GaussianCopulaSpreadEngine,
    GaussianCopulaSpreadSpec, MonitoringFrequency, OperatorSplittingOrder,
    OperatorSplittingSpreadEngine, OptionType, PearsonQuadrature, PearsonSpreadEngine,
    PerturbativeBarrierEngine, PerturbativeTermSegment, QuantoFxQuote, SingleBarrierBinarySpec,
    SpreadEngineError, SpreadForwardInputs, SpreadMarginalSmile, SpreadOptionScalarSpec,
    SuoWangDoubleBarrierEngine, SuoWangDoubleBarrierSpec, price_double_barrier_option,
};
use ql_instruments::{DatedEquityMarket, EquityDiscountCurve, EquityVarianceCurve};
use ql_time::{Date, DayCounter};
use ql_vol::{black_scholes_price, black76_price};

fn flat_dated_market<T: Real>(
    d0: Date,
    d_max: Date,
    rate: T,
    div_yield: T,
    vol: T,
) -> DatedEquityMarket<T> {
    let dc = DayCounter::Act365Fixed;
    let t = dc.year_fraction(d0, d_max, None, None);
    let rf =
        EquityDiscountCurve::from_log_discounts(d0, dc.clone(), vec![(d_max, -rate * t)]).unwrap();
    let carry =
        EquityDiscountCurve::from_log_discounts(d0, dc.clone(), vec![(d_max, -div_yield * t)])
            .unwrap();
    let var = EquityVarianceCurve::new(d0, dc, vec![(d_max, vol * vol * t)]).unwrap();
    DatedEquityMarket {
        risk_free: rf,
        carry,
        variance: var,
    }
}

// =============================================================================
// 1. Dated Barrier Lifecycles (`DatedBarrierOption`, `DatedDoubleBarrierOption`, `DatedQuantoBarrierOption`)
// =============================================================================

#[test]
fn delayed_barrier_rebate_uses_the_log_monitoring_shift() {
    let d0 = Date::from_ymd(2026, 1, 2).unwrap();
    let expiry = d0.add_days(365);
    let pay = expiry.add_days(5);
    let market = flat_dated_market(d0, pay, 0., 0., 1e-12);
    let b = DatedBarrierOption::new(
        OptionType::Call,
        BarrierType::UpOut,
        105.,
        100.00000000010002,
        2.,
        expiry,
        pay,
    )
    .unwrap()
    .with_monitoring(MonitoringFrequency::Discrete { observations: 12 });
    // The strike is above the wall. Only a rebate can be paid, and
    // with zero rates both settlement conventions have the same PV.
    let at_hit = b.with_rebate_timing(DatedBarrierRebateTiming::AtHit);
    let expected = at_hit.price(d0, 100., false, &market).unwrap();
    assert!(expected > 0. && expected < b.rebate);
    assert_close(
        b.price(d0, 100., false, &market).unwrap(),
        expected,
        2e-13,
        "deferred discrete rebate",
    );
}

#[test]
fn dated_barrier_double_barrier_and_quanto_lifecycles_and_ad() {
    let d0 = Date::from_ymd(2025, 5, 15).unwrap();
    let d_exp = d0.add_days(365);
    let d_pay = d_exp.add_days(5);
    let d_max = d0.add_days(400);

    let mkt = flat_dated_market(d0, d_max, 0.05, 0.02, 0.20);
    let df_delay = (-0.05 * (5.0 / 365.0)).exp();
    let df_pay = (-0.05 * (370.0 / 365.0)).exp();
    let fwd = 100.0 * ((0.05 - 0.02) * 1.0_f64).exp();
    let dated_van = black76_price(fwd, 100.0, 0.20, 1.0, df_pay, true);

    // 1) Live single-barrier `AtPayment` rebate=0: KnockIn + KnockOut == DatedVanilla
    let ko = DatedBarrierOption::new(
        OptionType::Call,
        BarrierType::DownOut,
        100.0,
        85.0,
        0.0,
        d_exp,
        d_pay,
    )
    .unwrap();
    let ki = DatedBarrierOption::new(
        OptionType::Call,
        BarrierType::DownIn,
        100.0,
        85.0,
        0.0,
        d_exp,
        d_pay,
    )
    .unwrap();
    let pv_ko = ko.price(d0, 100.0, false, &mkt).unwrap();
    let pv_ki = ki.price(d0, 100.0, false, &mkt).unwrap();
    assert_close(
        pv_ko + pv_ki,
        dated_van,
        1e-12,
        "DatedBarrier live KI + KO == DatedVanilla",
    );

    // `already_triggered = true`: KI -> DatedVanilla, KO -> discounted rebate on `payment`!
    let ko_reb = DatedBarrierOption::new(
        OptionType::Call,
        BarrierType::DownOut,
        100.0,
        85.0,
        3.5,
        d_exp,
        d_pay,
    )
    .unwrap();
    assert_close(
        ki.price(d0, 100.0, true, &mkt).unwrap(),
        dated_van,
        1e-12,
        "DatedBarrier triggered KI settles to DatedVanilla",
    );
    assert_close(
        ko_reb.price(d0, 100.0, true, &mkt).unwrap(),
        3.5 * df_pay,
        1e-12,
        "DatedBarrier triggered KO settles to discounted rebate",
    );
    assert_close(
        ko_reb.price(d_pay.add_days(1), 100.0, false, &mkt).unwrap(),
        0.0,
        1e-15,
        "DatedBarrier post-payment PV is zero",
    );

    // 2) Live `DatedDoubleBarrierOption`: KI(0) + KO(0) == DatedVanilla; KI(R) + KO_AtPayment(R) == DatedVanilla + R * df_pay!
    let dko = DatedDoubleBarrierOption::new(
        OptionType::Call,
        DoubleBarrierType::KnockOut,
        100.0,
        80.0,
        125.0,
        2.5,
        d_exp,
        d_pay,
    )
    .unwrap();
    let dki = DatedDoubleBarrierOption::new(
        OptionType::Call,
        DoubleBarrierType::KnockIn,
        100.0,
        80.0,
        125.0,
        2.5,
        d_exp,
        d_pay,
    )
    .unwrap();
    let pv_dko = dko.price(d0, 100.0, false, &mkt).unwrap();
    let pv_dki = dki.price(d0, 100.0, false, &mkt).unwrap();
    assert_close(
        pv_dko + pv_dki,
        dated_van + 2.5 * df_pay,
        1e-8,
        "DatedDoubleBarrier KI(R) + KO_AtPayment(R) == DatedVanilla + R * df_pay",
    );
    assert_close(
        dki.price(d0, 100.0, true, &mkt).unwrap(),
        dated_van,
        1e-12,
        "DatedDoubleBarrier triggered KI -> DatedVanilla",
    );
    assert_close(
        dko.price(d0, 100.0, true, &mkt).unwrap(),
        2.5 * df_pay,
        1e-12,
        "DatedDoubleBarrier triggered KO -> discounted rebate",
    );

    // 3) `DatedQuantoBarrierOption` vs C++ QuantLib 156c70ecb (`QUANTO_BAR DO=8.117266701038 DI=1.468194617479`):
    let dc = DayCounter::Act365Fixed;
    let q_mkt = DatedQuantoBarrierMarket {
        domestic_risk_free: EquityDiscountCurve::from_log_discounts(
            d0,
            dc.clone(),
            vec![(d_max, -0.05 * (400.0 / 365.0))],
        )
        .unwrap(),
        foreign_risk_free: EquityDiscountCurve::from_log_discounts(
            d0,
            dc.clone(),
            vec![(d_max, -0.02 * (400.0 / 365.0))],
        )
        .unwrap(),
        foreign_carry: EquityDiscountCurve::from_log_discounts(
            d0,
            dc.clone(),
            vec![(d_max, -0.01 * (400.0 / 365.0))],
        )
        .unwrap(),
        equity_variance: EquityVarianceCurve::new(
            d0,
            dc.clone(),
            vec![(d_max, 0.20 * 0.20 * (400.0 / 365.0))],
        )
        .unwrap(),
        fx_variance: EquityVarianceCurve::new(d0, dc, vec![(d_max, 0.12 * 0.12 * (400.0 / 365.0))])
            .unwrap(),
        equity_fx_correlation: 0.35,
        fx_quote: QuantoFxQuote::DomesticPerForeign,
    };
    let q_do = DatedQuantoBarrierOption::new(
        OptionType::Call,
        BarrierType::DownOut,
        100.0,
        85.0,
        2.0,
        1.0,
        QuantoFxQuote::DomesticPerForeign,
        1.0,
        d_exp,
        d_exp,
    )
    .unwrap()
    .with_rebate_timing(DatedBarrierRebateTiming::AtHit);
    let q_di = DatedQuantoBarrierOption::new(
        OptionType::Call,
        BarrierType::DownIn,
        100.0,
        85.0,
        2.0,
        1.0,
        QuantoFxQuote::DomesticPerForeign,
        1.0,
        d_exp,
        d_exp,
    )
    .unwrap()
    .with_rebate_timing(DatedBarrierRebateTiming::AtHit);
    assert_close(
        q_do.price(d0, 100.0, false, &q_mkt).unwrap(),
        8.117_266_701_038,
        1e-10,
        "DatedQuantoBarrierOption DO vs C++ 156c70ecb",
    );
    assert_close(
        q_di.price(d0, 100.0, false, &q_mkt).unwrap(),
        1.468_194_617_479,
        1e-10,
        "DatedQuantoBarrierOption DI vs C++ 156c70ecb",
    );

    // Delayed payment discounting on QuantoBarrierOption:
    let q_do_delayed = DatedQuantoBarrierOption {
        payment: d_pay,
        ..q_do
    };
    let none = MonitoringFrequency::Discrete { observations: 0 };
    for timing in [
        DatedBarrierRebateTiming::AtHit,
        DatedBarrierRebateTiming::AtPayment,
    ] {
        let vanilla = DatedBarrierOption { rebate: 2., ..ko }
            .with_monitoring(none)
            .with_rebate_timing(timing);
        let rebate = DatedBarrierOption {
            barrier_type: BarrierType::DownIn,
            ..vanilla
        };
        assert_close(
            vanilla.price(d0, 100., false, &mkt).unwrap(),
            dated_van,
            1e-12,
            "no future hits",
        );
        assert_close(
            rebate.price(d0, 100., false, &mkt).unwrap(),
            2. * df_pay,
            1e-12,
            "no future triggers",
        );
        let naked = q_do_delayed
            .with_monitoring(none)
            .with_rebate_timing(timing);
        let dormant = DatedQuantoBarrierOption {
            barrier_type: BarrierType::DownIn,
            ..naked
        };
        assert_close(
            naked.price(d0, 100., false, &q_mkt).unwrap(),
            dormant.price(d0, 100., true, &q_mkt).unwrap(),
            1e-12,
            "unmonitored quanto",
        );
        assert_close(
            dormant.price(d0, 100., false, &q_mkt).unwrap(),
            2. * df_pay,
            1e-12,
            "untriggered quanto",
        );
    }
    assert_close(
        q_do_delayed.price(d0, 100.0, false, &q_mkt).unwrap(),
        8.117_266_701_038 * df_delay,
        1e-10,
        "DatedQuantoBarrierOption delayed payment discounting",
    );

    // 4) Dual, Dual2, and TapeVar AD + TapeScope::rollback_on_err verification:
    check_ad_vs_fd!(
        [100.0, 100.0, 85.0, 2.0, 0.05, 0.02, 0.20],
        [1e-3, 1e-3, 1e-3, 1e-3, 1e-5, 1e-5, 1e-4],
        |p| {
            let m = flat_dated_market(d0, d_max, p[4], p[5], p[6]);
            DatedBarrierOption::new(
                OptionType::Call,
                BarrierType::DownOut,
                p[1],
                p[2],
                p[3],
                d_exp,
                d_pay,
            )
            .unwrap()
            .with_rebate_timing(DatedBarrierRebateTiming::AtHit)
            .price(d0, p[0], false, &m)
            .unwrap()
        },
        1e-6,
        1e-4,
        "DatedBarrierOption Dual & Dual2 AD",
    );

    // TapeVar reverse-mode gradient + rollback_on_err check + `tape.clear()` before drop!
    TapeScope::start_recording();
    let s_tv = TapeScope::with_active(|t| t.variable(100.0));
    let k_tv = TapeScope::with_active(|t| t.variable(100.0));
    let h_tv = TapeScope::with_active(|t| t.variable(85.0));
    let r_tv = TapeScope::with_active(|t| t.variable(0.05));
    let q_tv = TapeScope::with_active(|t| t.variable(0.02));
    let v_tv = TapeScope::with_active(|t| t.variable(0.20));
    let mkt_tv = flat_dated_market(d0, d_max, r_tv, q_tv, v_tv);
    let len_before_err = TapeScope::with_active(|t| t.len());

    // Trigger an error on negative spot and confirm `rollback_on_err` leaves tape length untouched!
    let bad_spot = -s_tv;
    let len_after_neg = TapeScope::with_active(|t| t.len());
    assert!(len_after_neg >= len_before_err);
    let err_res = DatedBarrierOption::new(
        OptionType::Call,
        BarrierType::DownOut,
        k_tv,
        h_tv,
        Real::from_f64(2.0),
        d_exp,
        d_pay,
    )
    .unwrap()
    .price(d0, bad_spot, false, &mkt_tv);
    assert!(err_res.is_err());
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        len_after_neg,
        "TapeScope::rollback_on_err must roll back any ops recorded inside failed call"
    );

    let out_tv = DatedBarrierOption::new(
        OptionType::Call,
        BarrierType::DownOut,
        k_tv,
        h_tv,
        Real::from_f64(2.0),
        d_exp,
        d_pay,
    )
    .unwrap()
    .with_rebate_timing(DatedBarrierRebateTiming::AtHit)
    .price(d0, s_tv, false, &mkt_tv)
    .unwrap();
    let mut tape = TapeScope::stop_recording().unwrap();
    let adj = tape.gradient_from(out_tv);
    let eps = 1e-4;
    let p_up = DatedBarrierOption::new(
        OptionType::Call,
        BarrierType::DownOut,
        100.0,
        85.0,
        2.0,
        d_exp,
        d_pay,
    )
    .unwrap()
    .with_rebate_timing(DatedBarrierRebateTiming::AtHit)
    .price(d0, 100.0 + eps, false, &mkt)
    .unwrap();
    let p_dn = DatedBarrierOption::new(
        OptionType::Call,
        BarrierType::DownOut,
        100.0,
        85.0,
        2.0,
        d_exp,
        d_pay,
    )
    .unwrap()
    .with_rebate_timing(DatedBarrierRebateTiming::AtHit)
    .price(d0, 100.0 - eps, false, &mkt)
    .unwrap();
    assert_close(
        adj.gradient(s_tv),
        (p_up - p_dn) / (2.0 * eps),
        1e-6,
        "DatedBarrierOption TapeVar spot delta",
    );
    tape.clear();
}

// =============================================================================
// 2. SuoWangDoubleBarrierEngine, PerturbativeBarrierEngine, & Analytic Binary Barrier Engines
// =============================================================================

#[test]
fn suo_wang_curved_and_flat_double_barrier_matches_quantlib_156c70ecb_and_girsanov() {
    let eng = SuoWangDoubleBarrierEngine::new(5);

    // 1) QuantLib 156c70ecb flat holdouts (`SUO_WANG`):
    // Call: ko=1.988174035789, ki=7.238831472365, van=9.227005508154, rebIn=-11.400863253124
    // Put:  ko=1.669838218427, ki=4.660242409123, van=6.330080627550, rebIn=-11.400863253124
    let rep_call = eng
        .evaluate(&SuoWangDoubleBarrierSpec {
            option_type: OptionType::Call,
            barrier_type: DoubleBarrierType::KnockOut,
            spot: 100.0,
            strike: 100.0,
            barrier_lo: 80.0,
            barrier_hi: 125.0,
            delta1: 0.0,
            delta2: 0.0,
            rebate: 2.0,
            rate: 0.05,
            div_yield: 0.02,
            vol: 0.20,
            expiry: 1.0,
        })
        .unwrap();
    assert_close(
        rep_call.barrier_out,
        1.988_174_035_789,
        1e-11,
        "SuoWang Call KO",
    );
    assert_close(
        rep_call.barrier_in,
        7.238_831_472_365,
        1e-11,
        "SuoWang Call KI",
    );
    assert_close(
        rep_call.vanilla,
        9.227_005_508_154,
        1e-11,
        "SuoWang Call Vanilla",
    );
    assert_close(
        rep_call.rebate_in,
        -11.400_863_253_124,
        1e-10,
        "SuoWang rebateIn",
    );

    let rep_put = eng
        .evaluate(&SuoWangDoubleBarrierSpec {
            option_type: OptionType::Put,
            barrier_type: DoubleBarrierType::KnockOut,
            spot: 100.0,
            strike: 100.0,
            barrier_lo: 80.0,
            barrier_hi: 125.0,
            delta1: 0.0,
            delta2: 0.0,
            rebate: 2.0,
            rate: 0.05,
            div_yield: 0.02,
            vol: 0.20,
            expiry: 1.0,
        })
        .unwrap();
    assert_close(
        rep_put.barrier_out,
        1.669_838_218_427,
        1e-11,
        "SuoWang Put KO",
    );
    assert_close(
        rep_put.barrier_in,
        4.660_242_409_123,
        1e-11,
        "SuoWang Put KI",
    );

    // 2) Exact Girsanov parallel-barrier identity:
    // For Y_t = S_t * e^{-delta * t}, hitting L0*e^{delta*t} or U0*e^{delta*t} by S_t is identical to
    // hitting flat (L0, U0) by Y_t with adjusted dividend yield q_adj = q + delta and strike K_adj = K * e^{-delta*T},
    // scaled by e^{delta * T}!
    let delta = 0.035_f64;
    let t = 1.25_f64;
    let scale = (delta * t).exp();
    let eng8 = SuoWangDoubleBarrierEngine::new(8);
    for otype in [OptionType::Call, OptionType::Put] {
        let curved = eng8
            .price(&SuoWangDoubleBarrierSpec {
                option_type: otype,
                barrier_type: DoubleBarrierType::KnockOut,
                spot: 100.0,
                strike: 103.0,
                barrier_lo: 78.0,
                barrier_hi: 132.0,
                delta1: delta,
                delta2: delta,
                rebate: 0.0,
                rate: 0.05,
                div_yield: 0.015,
                vol: 0.22,
                expiry: t,
            })
            .unwrap();
        let flat_equiv = scale
            * eng8
                .price(&SuoWangDoubleBarrierSpec {
                    option_type: otype,
                    barrier_type: DoubleBarrierType::KnockOut,
                    spot: 100.0,
                    strike: 103.0 / scale,
                    barrier_lo: 78.0,
                    barrier_hi: 132.0,
                    delta1: 0.0,
                    delta2: 0.0,
                    rebate: 0.0,
                    rate: 0.05,
                    div_yield: 0.015 + delta,
                    vol: 0.22,
                    expiry: t,
                })
                .unwrap();
        assert_close(
            curved,
            flat_equiv,
            1e-11,
            &format!("SuoWang curved parallel Girsanov identity ({otype:?})"),
        );
    }

    // Widening upper curvature (delta2 > 0) or lowering lower curvature (delta1 < 0) increases KnockOut survival value,
    // and both single-curved-barrier limits (U0 -> inf and L0 -> 0) match exact Girsanov Reiner-Rubinstein!
    let base_curved = eng8
        .price(&SuoWangDoubleBarrierSpec {
            option_type: OptionType::Call,
            barrier_type: DoubleBarrierType::KnockOut,
            spot: 100.0,
            strike: 100.0,
            barrier_lo: 80.0,
            barrier_hi: 125.0,
            delta1: -0.02,
            delta2: 0.03,
            rebate: 0.0,
            rate: 0.05,
            div_yield: 0.02,
            vol: 0.20,
            expiry: 1.0,
        })
        .unwrap();
    assert!(base_curved > rep_call.barrier_out);

    // Single lower curved barrier limit (U0 = 1000.0, delta1 = -0.025, delta2 = 0.0):
    let d_lo = -0.025_f64;
    let sw_lo_only = eng8
        .price(&SuoWangDoubleBarrierSpec {
            option_type: OptionType::Call,
            barrier_type: DoubleBarrierType::KnockOut,
            spot: 100.0,
            strike: 100.0,
            barrier_lo: 82.0,
            barrier_hi: 1000.0,
            delta1: d_lo,
            delta2: 0.0,
            rebate: 0.0,
            rate: 0.05,
            div_yield: 0.02,
            vol: 0.20,
            expiry: 1.0,
        })
        .unwrap();
    let rr_lo_exact = d_lo.exp()
        * ql_exotics::price_barrier_option(&ql_exotics::BarrierOptionSpec {
            option_type: OptionType::Call,
            barrier_type: BarrierType::DownOut,
            spot: 100.0,
            strike: 100.0 * (-d_lo).exp(),
            barrier: 82.0,
            rebate: 0.0,
            rate: 0.05,
            div_yield: 0.02 + d_lo,
            vol: 0.20,
            expiry: 1.0,
            monitoring: MonitoringFrequency::Continuous,
        });
    assert_close(
        sw_lo_only,
        rr_lo_exact,
        1e-11,
        "SuoWang U0->inf matches curved DownOut",
    );

    // Single upper curved barrier limit (L0 = 5.0, delta1 = 0.0, delta2 = 0.03):
    let d_hi = 0.03_f64;
    let sw_hi_only = eng8
        .price(&SuoWangDoubleBarrierSpec {
            option_type: OptionType::Call,
            barrier_type: DoubleBarrierType::KnockOut,
            spot: 100.0,
            strike: 100.0,
            barrier_lo: 5.0,
            barrier_hi: 128.0,
            delta1: 0.0,
            delta2: d_hi,
            rebate: 0.0,
            rate: 0.05,
            div_yield: 0.02,
            vol: 0.20,
            expiry: 1.0,
        })
        .unwrap();
    let rr_hi_exact = d_hi.exp()
        * ql_exotics::price_barrier_option(&ql_exotics::BarrierOptionSpec {
            option_type: OptionType::Call,
            barrier_type: BarrierType::UpOut,
            spot: 100.0,
            strike: 100.0 * (-d_hi).exp(),
            barrier: 128.0,
            rebate: 0.0,
            rate: 0.05,
            div_yield: 0.02 + d_hi,
            vol: 0.20,
            expiry: 1.0,
            monitoring: MonitoringFrequency::Continuous,
        });
    assert_close(
        sw_hi_only,
        rr_hi_exact,
        1e-11,
        "SuoWang L0->0 matches curved UpOut",
    );

    // Crossing curved barriers rejected cleanly:
    assert!(matches!(
        eng8.price(&SuoWangDoubleBarrierSpec {
            option_type: OptionType::Call,
            barrier_type: DoubleBarrierType::KnockOut,
            spot: 100.0,
            strike: 100.0,
            barrier_lo: 90.0,
            barrier_hi: 110.0,
            delta1: 0.25,
            delta2: -0.05,
            rebate: 0.0,
            rate: 0.05,
            div_yield: 0.02,
            vol: 0.20,
            expiry: 1.0,
        }),
        Err(BarrierEngineError::InvalidInput(_))
    ));

    // Dual & Dual2 AD on non-parallel curved Suo-Wang double barrier:
    check_ad_vs_fd!(
        [100.0, 102.0, -0.02, 0.03, 0.05, 0.02, 0.20],
        [1e-3, 1e-3, 1e-4, 1e-4, 1e-5, 1e-5, 1e-4],
        |p| {
            eng.price(&SuoWangDoubleBarrierSpec {
                option_type: OptionType::Call,
                barrier_type: DoubleBarrierType::KnockOut,
                spot: p[0],
                strike: p[1],
                barrier_lo: Real::from_f64(80.0),
                barrier_hi: Real::from_f64(125.0),
                delta1: p[2],
                delta2: p[3],
                rebate: Real::zero(),
                rate: p[4],
                div_yield: p[5],
                vol: p[6],
                expiry: Real::one(),
            })
            .unwrap()
        },
        1e-6,
        1e-4,
        "SuoWang curved Dual & Dual2 AD",
    );
}

#[test]
fn perturbative_barrier_engine_matches_quantlib_156c70ecb_orders_0_1_2() {
    // 1) QuantLib test-suite `testPerturbative` exact holdout (`barrieroption.cpp` lines 960-1010):
    // S=100, K=105, H=120, UpOut Put, r=0.05, q=0.02, vol=0.20, T=1.0 -> exact 8.404978928131
    let flat_seg = [PerturbativeTermSegment {
        t_end: 1.0,
        rate: 0.05,
        div_yield: 0.02,
        vol: 0.20,
    }];
    for ord in [0, 1, 2] {
        let eng = PerturbativeBarrierEngine::new(ord, false, 100, 15).unwrap();
        let pv = eng
            .price_segments(
                OptionType::Put,
                BarrierType::UpOut,
                100.0,
                105.0,
                120.0,
                &flat_seg,
            )
            .unwrap();
        assert_close(
            pv,
            8.404_978_928_131,
            1e-10,
            &format!("Perturbative flat ord={ord}"),
        );
    }

    // All 4 single-barrier types & Call/Put match AnalyticBarrierEngine on flat term structure:
    let eng1 = PerturbativeBarrierEngine::new(1, false, 80, 10).unwrap();
    for btype in [
        BarrierType::UpOut,
        BarrierType::UpIn,
        BarrierType::DownOut,
        BarrierType::DownIn,
    ] {
        let h = if matches!(btype, BarrierType::DownOut | BarrierType::DownIn) {
            84.0
        } else {
            122.0
        };
        for otype in [OptionType::Call, OptionType::Put] {
            let pert = eng1
                .price_segments(otype, btype, 100.0, 98.0, h, &flat_seg)
                .unwrap();
            let exact = ql_exotics::price_barrier_option(&ql_exotics::BarrierOptionSpec {
                option_type: otype,
                barrier_type: btype,
                spot: 100.0,
                strike: 98.0,
                barrier: h,
                rebate: 0.0,
                rate: 0.05,
                div_yield: 0.02,
                vol: 0.20,
                expiry: 1.0,
                monitoring: MonitoringFrequency::Continuous,
            });
            assert_close(
                pert,
                exact,
                1e-10,
                &format!("Perturbative flat {btype:?} {otype:?} == exact Reiner-Rubinstein"),
            );
        }
    }

    // 2) Piecewise time-dependent holdout vs C++ QuantLib 156c70ecb (`PERT_TD` with npoint=200, npoint2=20):
    // ord=0: gm1=8.746009575623, gm0=10.212855493441
    // ord=1: gm1=8.710592543188, gm0=8.647293032732
    // ord=2: gm1=8.709848606119, gm0=8.709177968829
    let t_mid = 182.0 / 365.0;
    let td_segs = [
        PerturbativeTermSegment {
            t_end: t_mid,
            rate: 0.04,
            div_yield: 0.01,
            vol: 0.18,
        },
        PerturbativeTermSegment {
            t_end: 1.0,
            rate: 0.06,
            div_yield: 0.03,
            vol: 0.24,
        },
    ];
    let td_expected = [
        (0usize, 8.746_009_575_623, 10.212_855_493_441, 1e-10),
        (1usize, 8.710_592_543_188, 8.647_293_032_732, 2e-5),
        (2usize, 8.709_848_606_119, 8.709_177_968_829, 2e-5),
    ];
    for (ord, exp_gm1, exp_gm0, tol) in td_expected {
        let p_gm1 = PerturbativeBarrierEngine::new(ord, false, 200, 20)
            .unwrap()
            .price_segments(
                OptionType::Put,
                BarrierType::UpOut,
                100.0,
                105.0,
                120.0,
                &td_segs,
            )
            .unwrap();
        let p_gm0 = PerturbativeBarrierEngine::new(ord, true, 200, 20)
            .unwrap()
            .price_segments(
                OptionType::Put,
                BarrierType::UpOut,
                100.0,
                105.0,
                120.0,
                &td_segs,
            )
            .unwrap();
        assert_close(
            p_gm1,
            exp_gm1,
            tol,
            &format!("Perturbative TD ord={ord} gm1 vs C++"),
        );
        assert_close(
            p_gm0,
            exp_gm0,
            tol,
            &format!("Perturbative TD ord={ord} gm0 vs C++"),
        );
    }

    // `price_dated` over multi-knot `DatedEquityMarket` matches `price_segments` + delayed payment discounting:
    let d0 = Date::from_ymd(2025, 5, 15).unwrap();
    let d_mid = d0.add_days(182);
    let d_exp = d0.add_days(365);
    let d_pay = d_exp.add_days(7);
    let dc = DayCounter::Act365Fixed;
    let t_rem = 183.0 / 365.0;
    let t_pay_lag = 7.0 / 365.0;
    let rf = EquityDiscountCurve::from_log_discounts(
        d0,
        dc.clone(),
        vec![
            (d_mid, -0.04 * t_mid),
            (d_exp, -0.04 * t_mid - 0.06 * t_rem),
            (d_pay, -0.04 * t_mid - 0.06 * (t_rem + t_pay_lag)),
        ],
    )
    .unwrap();
    let q = EquityDiscountCurve::from_log_discounts(
        d0,
        dc.clone(),
        vec![
            (d_mid, -0.01 * t_mid),
            (d_exp, -0.01 * t_mid - 0.03 * t_rem),
        ],
    )
    .unwrap();
    let var = EquityVarianceCurve::new(
        d0,
        dc,
        vec![
            (d_mid, 0.18 * 0.18 * t_mid),
            (d_exp, 0.18 * 0.18 * t_mid + 0.24 * 0.24 * t_rem),
        ],
    )
    .unwrap();
    let mkt_td = DatedEquityMarket {
        risk_free: rf,
        carry: q,
        variance: var,
    };
    let pv_dated = PerturbativeBarrierEngine::new(1, false, 200, 20)
        .unwrap()
        .price_dated(
            OptionType::Put,
            BarrierType::UpOut,
            100.0,
            105.0,
            120.0,
            d0,
            d_exp,
            d_pay,
            &mkt_td,
        )
        .unwrap();
    assert_close(
        pv_dated,
        8.710_592_543_188 * (-0.06 * t_pay_lag).exp(),
        2e-5,
        "PerturbativeBarrierEngine::price_dated with delayed payment",
    );

    // Dual & Dual2 AD on time-dependent order-1 perturbative barrier:
    let pert_ad_eng = PerturbativeBarrierEngine::new(1, false, 40, 8).unwrap();
    check_ad_vs_fd!(
        [100.0, 105.0, 120.0, 0.04, 0.06, 0.18, 0.24],
        [1e-3, 1e-3, 1e-3, 1e-5, 1e-5, 1e-4, 1e-4],
        |p| {
            let segs = [
                PerturbativeTermSegment {
                    t_end: t_mid,
                    rate: p[3],
                    div_yield: Real::from_f64(0.01),
                    vol: p[5],
                },
                PerturbativeTermSegment {
                    t_end: 1.0,
                    rate: p[4],
                    div_yield: Real::from_f64(0.03),
                    vol: p[6],
                },
            ];
            pert_ad_eng
                .price_segments(OptionType::Put, BarrierType::UpOut, p[0], p[1], p[2], &segs)
                .unwrap()
        },
        1e-6,
        1e-4,
        "PerturbativeBarrierEngine TD order=1 AD",
    );
}

#[test]
fn analytic_single_and_double_barrier_binary_engines_match_quantlib_156c70ecb() {
    let sb_eng = AnalyticBinaryBarrierEngine;
    let db_eng = AnalyticDoubleBarrierBinaryEngine::default();

    // 1) All 16 single-barrier Cash & Asset at-expiry holdouts from C++ QuantLib 156c70ecb (`BIN_BAR_EXP`):
    let exp_cases = [
        (
            BarrierType::DownIn,
            90.0,
            85.0,
            OptionType::Call,
            3.694_127_499_166,
            36.765_876_607_323,
        ),
        (
            BarrierType::DownIn,
            90.0,
            85.0,
            OptionType::Put,
            1.847_099_076_614,
            14.113_185_510_314,
        ),
        (
            BarrierType::DownIn,
            90.0,
            102.0,
            OptionType::Call,
            1.219_131_544_188,
            13.811_316_174_853,
        ),
        (
            BarrierType::DownIn,
            90.0,
            102.0,
            OptionType::Put,
            4.322_095_031_593,
            37.067_745_942_784,
        ),
        (
            BarrierType::DownOut,
            90.0,
            85.0,
            OptionType::Call,
            3.971_067_669_227,
            47.140_805_213_039,
        ),
        (BarrierType::DownOut, 90.0, 85.0, OptionType::Put, 0.0, 0.0),
        (
            BarrierType::DownOut,
            90.0,
            102.0,
            OptionType::Call,
            3.351_092_208_929,
            41.080_491_822_651,
        ),
        (
            BarrierType::DownOut,
            90.0,
            102.0,
            OptionType::Put,
            0.619_975_460_297,
            6.060_313_390_388,
        ),
        (
            BarrierType::UpIn,
            115.0,
            85.0,
            OptionType::Call,
            4.650_374_263_597,
            54.887_503_808_903,
        ),
        (
            BarrierType::UpIn,
            115.0,
            85.0,
            OptionType::Put,
            0.121_430_149_545,
            0.965_134_026_376,
        ),
        (
            BarrierType::UpIn,
            115.0,
            102.0,
            OptionType::Call,
            3.866_669_857_469,
            47.409_174_813_485,
        ),
        (
            BarrierType::UpIn,
            115.0,
            102.0,
            OptionType::Put,
            0.905_134_555_673,
            8.443_463_021_794,
        ),
        (
            BarrierType::UpOut,
            115.0,
            85.0,
            OptionType::Call,
            3.014_820_904_796,
            29.019_178_011_459,
        ),
        (
            BarrierType::UpOut,
            115.0,
            85.0,
            OptionType::Put,
            1.725_668_927_069,
            13.148_051_483_938,
        ),
        (
            BarrierType::UpOut,
            115.0,
            102.0,
            OptionType::Call,
            0.703_553_895_648,
            7.482_633_184_019,
        ),
        (
            BarrierType::UpOut,
            115.0,
            102.0,
            OptionType::Put,
            4.036_935_936_217,
            34.684_596_311_377,
        ),
    ];

    for (btype, h, k, otype, exp_cash, exp_asset) in exp_cases {
        let got_cash = sb_eng
            .price_scalar(&SingleBarrierBinarySpec {
                option_type: otype,
                barrier_type: btype,
                payoff_type: BinaryBarrierPayoff::CashOrNothing { cash: 10.0 },
                settlement: BinaryBarrierSettlement::AtExpiry,
                spot: 100.0,
                strike: k,
                barrier: h,
                rate: 0.05,
                div_yield: 0.02,
                vol: 0.20,
                expiry: 1.0,
            })
            .unwrap();
        let got_asset = sb_eng
            .price_scalar(&SingleBarrierBinarySpec {
                option_type: otype,
                barrier_type: btype,
                payoff_type: BinaryBarrierPayoff::AssetOrNothing,
                settlement: BinaryBarrierSettlement::AtExpiry,
                spot: 100.0,
                strike: k,
                barrier: h,
                rate: 0.05,
                div_yield: 0.02,
                vol: 0.20,
                expiry: 1.0,
            })
            .unwrap();
        assert_close(
            got_cash,
            exp_cash,
            1e-11,
            &format!("BIN_BAR_EXP cash {btype:?} K={k} {otype:?}"),
        );
        assert_close(
            got_asset,
            exp_asset,
            1e-10,
            &format!("BIN_BAR_EXP asset {btype:?} K={k} {otype:?}"),
        );
    }

    // 2) Single-barrier AtHit Cash & Asset (`BIN_BAR_HIT`):
    // DownIn H=90: cash=5.729327168096, asset=51.563944512860
    // UpIn   H=115: cash=4.914374253605, asset=56.515303916463
    for (btype, h, exp_c, exp_a) in [
        (
            BarrierType::DownIn,
            90.0,
            5.729_327_168_096,
            51.563_944_512_860,
        ),
        (
            BarrierType::UpIn,
            115.0,
            4.914_374_253_605,
            56.515_303_916_463,
        ),
    ] {
        let hc = sb_eng
            .price_scalar(&SingleBarrierBinarySpec {
                option_type: OptionType::Call,
                barrier_type: btype,
                payoff_type: BinaryBarrierPayoff::CashOrNothing { cash: 10.0 },
                settlement: BinaryBarrierSettlement::AtHit,
                spot: 100.0,
                strike: h,
                barrier: h,
                rate: 0.05,
                div_yield: 0.02,
                vol: 0.20,
                expiry: 1.0,
            })
            .unwrap();
        let ha = sb_eng
            .price_scalar(&SingleBarrierBinarySpec {
                option_type: OptionType::Call,
                barrier_type: btype,
                payoff_type: BinaryBarrierPayoff::AssetOrNothing,
                settlement: BinaryBarrierSettlement::AtHit,
                spot: 100.0,
                strike: h,
                barrier: h,
                rate: 0.05,
                div_yield: 0.02,
                vol: 0.20,
                expiry: 1.0,
            })
            .unwrap();
        assert_close(hc, exp_c, 1e-11, &format!("BIN_BAR_HIT cash {btype:?}"));
        assert_close(ha, exp_a, 1e-10, &format!("BIN_BAR_HIT asset {btype:?}"));
    }

    // 3) Double-barrier binaries vs C++ QuantLib 156c70ecb (`DBL_BIN`: db=1 is KnockOut, db=0 is KnockIn):
    // KnockOut = 4.490713100510, KnockIn = 5.021581144497, KIKO = 2.423767901513, KOKI = 2.709854894733
    let dbl_cases = [
        (
            DoubleBarrierBinarySettlement::KnockOutAtExpiry,
            4.490_713_100_510,
        ),
        (
            DoubleBarrierBinarySettlement::KnockInAtExpiry,
            5.021_581_144_497,
        ),
        (DoubleBarrierBinarySettlement::KikoAtHit, 2.423_767_901_513),
        (DoubleBarrierBinarySettlement::KokiAtHit, 2.709_854_894_733),
        (
            DoubleBarrierBinarySettlement::OneTouchAtHit,
            2.423_767_901_513 + 2.709_854_894_733,
        ),
    ];
    for (settle, exp_val) in dbl_cases {
        let got = db_eng
            .price_scalar(&DoubleBarrierBinarySpec {
                payoff_type: BinaryBarrierPayoff::CashOrNothing { cash: 10.0 },
                settlement: settle,
                spot: 100.0,
                barrier_lo: 80.0,
                barrier_hi: 125.0,
                rate: 0.05,
                div_yield: 0.02,
                vol: 0.20,
                expiry: 1.0,
            })
            .unwrap();
        assert_close(got, exp_val, 1e-9, &format!("DBL_BIN {settle:?}"));
    }

    // Double-barrier AssetOrNothing at expiry: KnockOut + KnockIn == S * exp(-q * T) identically!
    let ko_a = db_eng
        .price_scalar(&DoubleBarrierBinarySpec {
            payoff_type: BinaryBarrierPayoff::AssetOrNothing,
            settlement: DoubleBarrierBinarySettlement::KnockOutAtExpiry,
            spot: 100.0,
            barrier_lo: 80.0,
            barrier_hi: 125.0,
            rate: 0.05,
            div_yield: 0.02,
            vol: 0.20,
            expiry: 1.0,
        })
        .unwrap();
    let ki_a = db_eng
        .price_scalar(&DoubleBarrierBinarySpec {
            payoff_type: BinaryBarrierPayoff::AssetOrNothing,
            settlement: DoubleBarrierBinarySettlement::KnockInAtExpiry,
            spot: 100.0,
            barrier_lo: 80.0,
            barrier_hi: 125.0,
            rate: 0.05,
            div_yield: 0.02,
            vol: 0.20,
            expiry: 1.0,
        })
        .unwrap();
    assert!(ko_a > 0.0 && ki_a > 0.0);
    assert_close(
        ko_a + ki_a,
        100.0 * (-0.02_f64).exp(),
        1e-11,
        "DoubleBarrier AssetOrNothing KO + KI == S*exp(-qT)",
    );

    // Dual & Dual2 AD on AnalyticDoubleBarrierBinaryEngine KikoAtHit:
    check_ad_vs_fd!(
        [100.0, 80.0, 125.0, 0.05, 0.02, 0.20],
        [1e-3, 1e-3, 1e-3, 1e-5, 1e-5, 1e-4],
        |p| {
            db_eng
                .price_scalar(&DoubleBarrierBinarySpec {
                    payoff_type: BinaryBarrierPayoff::CashOrNothing {
                        cash: Real::from_f64(10.0),
                    },
                    settlement: DoubleBarrierBinarySettlement::KikoAtHit,
                    spot: p[0],
                    barrier_lo: p[1],
                    barrier_hi: p[2],
                    rate: p[3],
                    div_yield: p[4],
                    vol: p[5],
                    expiry: Real::one(),
                })
                .unwrap()
        },
        1e-6,
        1e-4,
        "AnalyticDoubleBarrierBinaryEngine KIKO AD",
    );
}

// =============================================================================
// 3. Dated Lookback Lifecycles (`DatedFloatingLookbackOption`, `DatedFixedLookbackOption`)
// =============================================================================

#[test]
fn dated_floating_and_fixed_lookback_lifecycles_match_quantlib_156c70ecb_and_ad() {
    let d0 = Date::from_ymd(2025, 5, 15).unwrap();
    let d_q1 = d0.add_days(91);
    let d_6m = d0.add_days(182);
    let d_exp = d0.add_days(365);
    let d_pay = d_exp.add_days(5);
    let d_max = d0.add_days(400);

    let mkt = flat_dated_market(d0, d_max, 0.06, 0.02, 0.25);
    let df_delay = (-0.06 * (5.0 / 365.0)).exp();

    // 1) All 8 C++ QuantLib 156c70ecb `LOOKBACK` holdouts (`payment == expiry`):
    // flCall=20.734514196815, flPut=20.855912134335, fxCall=19.990503438664, fxPut=13.449209765213
    // pflCall=15.829195389316, pflPut=13.455436240182, pfxCall=19.865471746328, pfxPut=13.138118383045
    let fl_call = DatedFloatingLookbackOption::new(OptionType::Call, d_exp, d_exp)
        .unwrap()
        .price(d0, 100.0, Some(92.0), &mkt)
        .unwrap();
    let fl_put = DatedFloatingLookbackOption::new(OptionType::Put, d_exp, d_exp)
        .unwrap()
        .price(d0, 100.0, Some(112.0), &mkt)
        .unwrap();
    assert_close(
        fl_call,
        20.734_514_196_815,
        1e-10,
        "DatedFloatingLookback Call vs C++",
    );
    assert_close(
        fl_put,
        20.855_912_134_335,
        1e-10,
        "DatedFloatingLookback Put vs C++",
    );

    let fx_call = DatedFixedLookbackOption::new(OptionType::Call, 105.0, d_exp, d_exp)
        .unwrap()
        .price(d0, 100.0, Some(112.0), &mkt)
        .unwrap();
    let fx_put = DatedFixedLookbackOption::new(OptionType::Put, 95.0, d_exp, d_exp)
        .unwrap()
        .price(d0, 100.0, Some(88.0), &mkt)
        .unwrap();
    assert_close(
        fx_call,
        19.990_503_438_664,
        1e-10,
        "DatedFixedLookback Call vs C++",
    );
    assert_close(
        fx_put,
        13.449_209_765_213,
        1e-10,
        "DatedFixedLookback Put vs C++",
    );

    let pfl_call = DatedFloatingLookbackOption::new(OptionType::Call, d_exp, d_exp)
        .unwrap()
        .with_lambda(1.05)
        .unwrap()
        .with_monitoring_window(Some(d0), Some(d_6m))
        .unwrap()
        .price(d0, 100.0, Some(92.0), &mkt)
        .unwrap();
    let pfl_put = DatedFloatingLookbackOption::new(OptionType::Put, d_exp, d_exp)
        .unwrap()
        .with_lambda(0.95)
        .unwrap()
        .with_monitoring_window(Some(d0), Some(d_6m))
        .unwrap()
        .price(d0, 100.0, Some(112.0), &mkt)
        .unwrap();
    assert_close(
        pfl_call,
        15.829_195_389_316,
        1e-9,
        "DatedPartialFloatingLookback Call vs C++",
    );
    assert_close(
        pfl_put,
        13.455_436_240_182,
        1e-9,
        "DatedPartialFloatingLookback Put vs C++",
    );

    let pfx_call = DatedFixedLookbackOption::new(OptionType::Call, 102.0, d_exp, d_exp)
        .unwrap()
        .with_monitoring_start(Some(d_q1))
        .unwrap()
        .price(d0, 100.0, None, &mkt)
        .unwrap();
    let pfx_put = DatedFixedLookbackOption::new(OptionType::Put, 98.0, d_exp, d_exp)
        .unwrap()
        .with_monitoring_start(Some(d_q1))
        .unwrap()
        .price(d0, 100.0, None, &mkt)
        .unwrap();
    assert_close(
        pfx_call,
        19.865_471_746_328,
        1e-9,
        "DatedPartialFixedLookback Call vs C++",
    );
    assert_close(
        pfx_put,
        13.138_118_383_045,
        1e-9,
        "DatedPartialFixedLookback Put vs C++",
    );

    // 2) Delayed payment discounting (`d_pay = d_exp + 5d`), `DatedLookbackHistory`, and post-window lock-in:
    let hist = DatedLookbackHistory::new(Some(92.0), Some(112.0));
    let fl_call_delayed = DatedFloatingLookbackOption::new(OptionType::Call, d_exp, d_pay)
        .unwrap()
        .price_with_history(d0, 100.0, &hist, &mkt)
        .unwrap();
    assert_close(
        fl_call_delayed,
        20.734_514_196_815 * df_delay,
        1e-10,
        "DatedFloatingLookback delayed payment discounting",
    );

    // Post-window lock-in: when `as_of > monitoring_end`, partial floating lookback locks strike = lambda * M_min!
    let as_of_after_win = d_6m.add_days(30);
    let locked_opt = DatedFloatingLookbackOption::new(OptionType::Call, d_exp, d_pay)
        .unwrap()
        .with_lambda(1.05)
        .unwrap()
        .with_monitoring_window(Some(d0), Some(d_6m))
        .unwrap();
    assert_eq!(
        locked_opt.price(as_of_after_win, 103.0, None, &mkt),
        Err(DatedLookbackError::MissingRealizedExtremum)
    );
    let pv_locked = locked_opt
        .price(as_of_after_win, 103.0, Some(90.0), &mkt)
        .unwrap();
    let t_rem = (365.0 - 212.0) / 365.0;
    let bs_locked =
        black_scholes_price(103.0, 1.05 * 90.0, 0.25, t_rem, 0.06, 0.02, true) * df_delay;
    assert_close(
        pv_locked,
        bs_locked,
        1e-12,
        "Post-window partial floating lookback locks to European vanilla",
    );

    // 3) Dual, Dual2, and TapeVar AD on DatedFloatingLookbackOption & DatedFixedLookbackOption:
    check_ad_vs_fd!(
        [100.0, 92.0, 1.05, 0.06, 0.02, 0.25],
        [1e-3, 1e-3, 1e-4, 1e-5, 1e-5, 1e-4],
        |p| {
            let m = flat_dated_market(d0, d_max, p[3], p[4], p[5]);
            DatedFloatingLookbackOption::new(OptionType::Call, d_exp, d_pay)
                .unwrap()
                .with_lambda(p[2])
                .unwrap()
                .with_monitoring_window(Some(d0), Some(d_6m))
                .unwrap()
                .price(d0, p[0], Some(p[1]), &m)
                .unwrap()
        },
        1e-6,
        1e-4,
        "DatedFloatingLookbackOption partial Dual & Dual2 AD",
    );

    TapeScope::start_recording();
    let s_tv = TapeScope::with_active(|t| t.variable(100.0));
    let m_tv = TapeScope::with_active(|t| t.variable(112.0));
    let k_tv = TapeScope::with_active(|t| t.variable(105.0));
    let mkt_tv = flat_dated_market(
        d0,
        d_max,
        Real::from_f64(0.06),
        Real::from_f64(0.02),
        Real::from_f64(0.25),
    );
    let fx_tv = DatedFixedLookbackOption::new(OptionType::Call, k_tv, d_exp, d_pay)
        .unwrap()
        .price(d0, s_tv, Some(m_tv), &mkt_tv)
        .unwrap();
    let mut tape = TapeScope::stop_recording().unwrap();
    let adj = tape.gradient_from(fx_tv);
    let eps = 1e-4;
    let p_up = DatedFixedLookbackOption::new(OptionType::Call, 105.0, d_exp, d_pay)
        .unwrap()
        .price(d0, 100.0 + eps, Some(112.0), &mkt)
        .unwrap();
    let p_dn = DatedFixedLookbackOption::new(OptionType::Call, 105.0, d_exp, d_pay)
        .unwrap()
        .price(d0, 100.0 - eps, Some(112.0), &mkt)
        .unwrap();
    assert_close(
        adj.gradient(s_tv),
        (p_up - p_dn) / (2.0 * eps),
        1e-6,
        "DatedFixedLookbackOption TapeVar spot delta",
    );
    tape.clear();
}

// =============================================================================
// 4. Multi-Asset Spread Option Engine Suite (`BjerksundStensland`, `OperatorSplitting`, `Pearson`, `GaussianCopula`)
// =============================================================================

#[test]
fn pearson_tracks_rare_exercise_and_the_selected_integration_domain() {
    type D = Dual2<1>;
    let c = D::from_value;
    let s = SpreadOptionScalarSpec {
        option_type: OptionType::Put,
        spot1: D::variable(92.12099428531567, 0) * 1.6007831392252507,
        spot2: c(37.87287474752473 * 0.24121059893975555),
        strike: c(-110.20264383084728),
        rate: c(0.04636798720988437),
        div_yield1: c(-0.022046059682626164),
        div_yield2: c(0.03622742059268842),
        vol1: c(0.5044813064328494),
        vol2: c(0.7113855252988548),
        correlation: c(-0.97),
        expiry: c(0.3336458271129),
    };
    // 65-digit quadrature conditioning on the first leg gives a call
    // on the second with the always-positive strike S₁ + abs(K).
    let p = PearsonSpreadEngine::default().price_scalar(&s).unwrap();
    assert_close(p.val, 9.658929446594618e-11, 1e-22, "put");
    assert_close(p.d1[0], -2.3948533719392114e-12, 1e-23, "put delta");
    assert_close(p.d2[0][0], 6.642106041761273e-14, 1e-24, "put gamma");

    let truncated = PearsonSpreadEngine::new(PearsonQuadrature::AdaptiveGaussLobatto {
        tolerance: 1e-10,
        max_evaluations: 5000,
        n_std: 2.,
    });
    assert_eq!(truncated.price_scalar(&s).unwrap().val, 0.);
}

#[test]
fn scalar_exchange_preserves_prepaid_carry_and_rejects_singular_risk() {
    let c = Dual2::<1>::from_value;
    let q = 0.01_f64;
    let exchange = SpreadOptionScalarSpec {
        option_type: OptionType::Call,
        spot1: c(100.),
        spot2: c(100.),
        strike: c(0.),
        expiry: c(52.),
        rate: c(0.05),
        div_yield1: Dual2::variable(q, 0),
        div_yield2: c(q.next_up()),
        vol1: c(0.2),
        vol2: c(0.2),
        correlation: c(1.),
    };
    let engine = PearsonSpreadEngine::default();
    let p = engine.price_scalar(&exchange).unwrap();
    let pv = 100. * (-52. * q).exp();
    let expected = -pv * (-52. * (q.next_up() - q)).exp_m1();
    assert_close(p.val / expected, 1., 2e-15, "prepaid exchange");
    assert_close(p.d1[0] / pv, -52., 2e-14, "prepaid dividend delta");
    let active = SpreadForwardInputs {
        correlation: c(0.4),
        variance2: Dual2::variable(0., 0),
        ..exchange.to_forward_inputs().unwrap()
    };
    assert!(matches!(
        engine.price_forwards(&active),
        Err(SpreadEngineError::InvalidInput(_))
    ));

    let guard = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|g| g.input(100.));
    let tied = |spot2| {
        engine.price_forwards(&SpreadForwardInputs {
            option_type: OptionType::Call,
            forward1: x,
            forward2: spot2,
            variance1: Real::from_f64(0.04),
            variance2: Real::from_f64(0.04),
            strike: Real::zero(),
            correlation: Real::one(),
            discount: Real::one(),
        })
    };
    let common = tied(x).unwrap();
    assert_eq!(common.val(), 0.);
    let before = TapeScope::with_active(|g| g.len());
    assert!(matches!(
        tied(Real::from_f64(100.)),
        Err(SpreadEngineError::InvalidInput(_))
    ));
    assert_eq!(before, TapeScope::with_active(|g| g.len()));
    let output = common + x;
    assert_eq!(guard.stop().unwrap().gradient_from(output).gradient(x), 1.);
}

#[test]
fn nested_exchange_accepts_shared_forwards_and_variances_only() {
    use ql_ad::{Jet1, TapeVar};
    type J = Jet1<TapeVar>;
    let guard = TapeScope::guard_with_hessian();
    let [f, g, v, w] =
        TapeScope::with_active(|t| [100., 100., 0.04, 0.04].map(|x| J::variable(t.input(x))));
    let price = |forward2, variance2| {
        BjerksundStenslandSpreadEngine.price_forwards(&SpreadForwardInputs {
            option_type: OptionType::Call,
            forward1: f,
            forward2,
            variance1: v,
            variance2,
            strike: J::zero(),
            correlation: J::one(),
            discount: J::one(),
        })
    };
    let before = TapeScope::with_active(|t| t.len());
    for (forward, variance) in [(g, v), (f, w)] {
        assert!(matches!(
            price(forward, variance),
            Err(SpreadEngineError::InvalidInput(_))
        ));
        assert_eq!(before, TapeScope::with_active(|t| t.len()));
    }
    let value = price(f, v).unwrap();
    assert_eq!((value.val(), value.dv.val()), (0., 0.));
    let output = value.v + f.v;
    let adj = guard.stop().unwrap().gradient_from(output);
    assert_eq!((adj.gradient(f.v), adj.gradient(v.v)), (1., 0.));
}

#[test]
fn spread_crossings_preserve_rank_one_gamma_and_correlation_risk() {
    let c = Dual2::<2>::from_value;
    let inp = SpreadForwardInputs {
        option_type: OptionType::Call,
        forward1: Dual2::variable(100., 0),
        forward2: c(100.),
        strike: c(10.),
        variance1: c(0.04),
        variance2: c(0.04),
        correlation: Dual2::variable(-1., 1),
        discount: c(1.),
    };
    // At ρ = −1 the unique crossing has x−y=10 and xy=100² exp(−.04).
    // Differentiating the moving threshold and applying Price's identity
    // gives the two sensitivities below.
    let p = PearsonSpreadEngine::default().price_forwards(&inp).unwrap();
    let z = (5f64 / (100. * (-0.02f64).exp())).asinh() / 0.2;
    let x = 100. * (0.2 * z - 0.02).exp();
    let y = x - 10.;
    assert_close(
        p.d2[0][0],
        ql_math::norm_pdf(0.2 - z) * x / (20. * (x + y)),
        1e-14,
        "rank-one gamma",
    );
    assert_close(
        p.d1[1],
        -0.2 * x * y * ql_math::norm_pdf(z) / (x + y),
        1e-13,
        "one-sided correlation risk",
    );

    for rule in [
        PearsonQuadrature::GaussHermite { order: 1 },
        PearsonQuadrature::GaussLegendre {
            order: 32,
            n_std: f64::NAN,
        },
        PearsonQuadrature::AdaptiveGaussLobatto {
            tolerance: 1e-10,
            max_evaluations: 0,
            n_std: 8.,
        },
    ] {
        assert!(PearsonSpreadEngine::new(rule).price_forwards(&inp).is_err());
    }
    let tie = SpreadForwardInputs {
        strike: c(0.),
        correlation: Dual2::variable(1., 1),
        ..inp
    };
    assert!(matches!(
        PearsonSpreadEngine::default().price_forwards(&tie),
        Err(SpreadEngineError::InvalidInput(_))
    ));
}

#[test]
fn spread_fixed_leg_vegas_move_the_exercise_boundary_at_every_order() {
    use ql_ad::Jet1;
    type J = Jet1<Jet1<Dual2<1>>>;
    let c = J::from_f64;
    let p = PearsonSpreadEngine::default()
        .price_scalar(&SpreadOptionScalarSpec {
            option_type: OptionType::Call,
            spot1: c(110.),
            spot2: c(100.),
            strike: c(10.),
            rate: c(0.),
            div_yield1: c(0.),
            div_yield2: c(0.),
            vol1: c(0.2),
            vol2: J::variable(Jet1::variable(Dual2::variable(0., 0))),
            correlation: c(1.),
            expiry: c(1.),
        })
        .unwrap();
    // Differentiate the one-dimensional integral above the root of
    // 110 exp(.2z−.02) − 100 exp(vz−v²/2) = 10 at v = 0.
    assert_close(p.v.dv.d2[0][0], 10.068160067826026, 1e-11, "third vega");
    assert_close(p.dv.dv.d2[0][0], 6.043132813126928, 1e-11, "fourth vega");
}

#[test]
fn spread_approximations_respect_the_forward_bounds_on_both_sides() {
    for (a, k, u, v, r) in [
        (75., -30., 0.4, 0.25, 0.99999),
        (200., 100., 0.2, 0.4, 0.999999999),
        (20., -80., 1.4, 0.3, 0.999),
    ] {
        let price = |option_type| {
            let p = SpreadForwardInputs {
                option_type,
                forward1: a,
                forward2: 100.,
                strike: k,
                variance1: u * u,
                variance2: v * v,
                correlation: r,
                discount: 1.,
            };
            [
                BjerksundStenslandSpreadEngine.price_forwards(&p).unwrap(),
                OperatorSplittingSpreadEngine::new(OperatorSplittingOrder::First)
                    .price_forwards(&p)
                    .unwrap(),
                OperatorSplittingSpreadEngine::default()
                    .price_forwards(&p)
                    .unwrap(),
            ]
        };
        for (c, p) in price(OptionType::Call)
            .into_iter()
            .zip(price(OptionType::Put))
        {
            assert_close(c - p, a - 100. - k, 2e-13, "spread parity");
            assert!(c >= 0. && c <= a + (-k).max(0.));
            assert!(p >= 0. && p <= 100. + k.max(0.));
        }
    }
}

#[test]
fn dated_spreads_resolve_log_carry_and_only_query_required_curves() {
    let d = Date::from_ymd(2026, 1, 1).unwrap();
    let e = d.add_days(365);
    let pay = e.add_days(10);
    let c = |x| {
        EquityDiscountCurve::from_log_discounts(d, DayCounter::Act365Fixed, vec![(e, x), (pay, 0.)])
            .unwrap()
    };
    let book = |x, y, h| DatedEquityMarket {
        risk_free: c(x),
        carry: c(y),
        variance: EquityVarianceCurve::new(d, DayCounter::Act365Fixed, vec![(h, 0.)]).unwrap(),
    };
    let eng = PearsonSpreadEngine::default();
    let s = DatedSpreadOptionSpec::new(OptionType::Call, 0., 0.2, e, pay).unwrap();
    for x in [0.2_f64, 1., 30., -50.] {
        let y = x.next_down();
        let wanted = 100. * y.exp() * (x - y).exp_m1();
        let p = eng
            .price_dated(&s, d, 100., 100., &book(0., x, e), &book(0., y, e))
            .unwrap();
        assert_close(p / wanted, 1., 3e-15, "adjacent growth");
    }
    let a = book(-0.05, 0., e);
    let b = book(-0.05, -1e-20, e);
    let flat = SpreadMarginalSmile::FlatVariance { total_variance: 0. };
    let expected = 100. * 0.05f64.exp() * 1e-20;
    for value in [
        eng.price_dated(&s, d, 100., 100., &a, &b),
        GaussianCopulaSpreadEngine::default().price_dated_with_smiles(
            &s,
            d,
            100.,
            100.,
            &a,
            &b,
            flat.clone(),
            flat,
        ),
    ] {
        assert_close(
            value.unwrap() / expected,
            1.,
            2e-15,
            "cash carry before funding",
        );
    }
    let balanced = book(-800., -800., e);
    assert_eq!(
        eng.price_dated(&s, d, 109., 100., &balanced, &balanced)
            .unwrap(),
        9.
    );

    // Explicit marginal smiles replace both variance curves through expiry.
    let early = book(0., 0., d.add_days(120));
    let smile = SpreadMarginalSmile::FlatVariance {
        total_variance: 0.04,
    };
    let copula = GaussianCopulaSpreadEngine::default();
    assert!(
        copula
            .price_dated(&s, d, 105., 100., &early, &early)
            .is_err()
    );
    let p = copula
        .price_dated_with_smiles(&s, d, 105., 100., &early, &early, smile.clone(), smile)
        .unwrap();
    assert_close(
        p,
        black76_price(105., 100., 0.2 * 1.6f64.sqrt(), 1., 1., true),
        1e-13,
        "exchange",
    );
}

#[test]
fn copula_inverts_the_marginal_digital_and_matches_both_forward_moments() {
    use ql_ad::Jet1;
    type J = Jet1<Jet1<Dual2<1>>>;
    let c = J::from_f64;
    let w = J::variable(Jet1::variable(Dual2::variable(0.04, 0)));
    let engine = GaussianCopulaSpreadEngine::new(20).with_smile_grid(81, 6.);
    let price = |option_type, smile1| {
        engine
            .price(&GaussianCopulaSpreadSpec {
                option_type,
                forward1: c(100.),
                forward2: c(100.),
                strike: c(2.),
                smile1,
                smile2: SpreadMarginalSmile::FlatVariance {
                    total_variance: c(0.03),
                },
                correlation: c(0.45),
                discount: c(1.),
            })
            .unwrap()
    };
    let lanes = |x: J| {
        [
            x.val(),
            x.v.v.d1[0],
            x.v.v.d2[0][0],
            x.v.dv.d2[0][0],
            x.dv.dv.d2[0][0],
        ]
    };
    let svi = |b| SpreadMarginalSmile::Svi {
        a: w,
        b: c(b),
        sigma: c(0.15),
        rho: c(-0.4),
        m: c(0.),
    };
    let call = price(OptionType::Call, svi(0.08));
    let put = price(OptionType::Put, svi(0.08));
    // Independent 106-digit digital inversion followed by a monotone Hermite
    // interpolant and the normalized discrete Gaussian expectation.
    let want = [
        7.919153668002121,
        64.42266446010211,
        -630.6281343341726,
        18318.042507824455,
        -878276.5156838736,
    ];
    for (value, expected) in lanes(call).into_iter().zip(want) {
        assert_close(value / expected, 1., 2e-12, "SVI derivative");
    }
    for value in lanes(call - put + 2.) {
        assert!(value.abs() < 1e-8);
    }
    // Parameterized marginals retain the requested ±6σ grid even when
    // flat. A zero SVI slope still carries shape sensitivity.
    let constant = [
        6.921605902642378,
        62.98324213220086,
        -762.2504200331315,
        28410.173545717473,
        -1773953.0538222112,
    ];
    let tab = SpreadMarginalSmile::TabulatedTotalVariance {
        log_moneyness: vec![-1., 0., 1.],
        total_variance: vec![w; 3],
    };
    for smile in [svi(0.), tab] {
        let p = price(OptionType::Call, smile);
        for (value, expected) in lanes(p).into_iter().zip(constant) {
            assert_close(value / expected, 1., 2e-12, "constant smile derivative");
        }
    }
    let live_b = SpreadMarginalSmile::Svi {
        a: c(0.04),
        b: J::variable(Real::zero()),
        sigma: c(0.15),
        rho: c(-0.4),
        m: c(0.),
    };
    let live = price(OptionType::Call, live_b);
    assert_eq!(live.val(), price(OptionType::Call, svi(0.)).val());
    let h = 1e-5;
    let slope = (4. * price(OptionType::Call, svi(h)).val()
        - price(OptionType::Call, svi(2. * h)).val()
        - 3. * live.val())
        / (2. * h);
    assert_close(live.dv.val(), slope, 1e-7, "right SVI slope risk");

    let steep = SpreadMarginalSmile::TabulatedTotalVariance {
        log_moneyness: vec![0., 1.],
        total_variance: vec![0.04, 1e-20],
    };
    assert_eq!(steep.total_variance_at(1.).unwrap(), 1e-20);
    let negative_vol = SpreadMarginalSmile::Sabr {
        alpha: 0.2,
        beta: 1.,
        rho: -0.99,
        nu: 5.,
        expiry: 5.,
    };
    assert!(negative_vol.total_variance_at(0.).is_err());
}

#[test]
fn spread_option_engines_match_quantlib_156c70ecb_parities_and_ad() {
    // 1) QuantLib 156c70ecb `SPREAD_FLAT` holdouts:
    // S1=105, S2=100, r=0.05, q1=0.02, q2=0.01, vol1=0.22, vol2=0.18, rho=0.60, T=1.0
    // K = 4.0 Call: BS=7.464554842316, OS1=7.464610630198, OS2=7.464619544368, Pearson=7.464623589833, GCop64=7.463382874333
    // K = 4.0 Put:  BS=7.353595218026, OS1=7.353651005908, OS2=7.353659920078, Pearson=7.353663965543, GCop64=7.352423249346
    let base_call = SpreadOptionScalarSpec {
        option_type: OptionType::Call,
        spot1: 105.0,
        spot2: 100.0,
        strike: 4.0,
        rate: 0.05,
        div_yield1: 0.02,
        div_yield2: 0.01,
        vol1: 0.22,
        vol2: 0.18,
        correlation: 0.60,
        expiry: 1.0,
    };
    let base_put = SpreadOptionScalarSpec {
        option_type: OptionType::Put,
        ..base_call
    };

    let bs_eng = BjerksundStenslandSpreadEngine;
    let os1_eng = OperatorSplittingSpreadEngine::new(OperatorSplittingOrder::First);
    let os2_eng = OperatorSplittingSpreadEngine::new(OperatorSplittingOrder::Second);
    let pearson = PearsonSpreadEngine::default();
    let pearson_gl = PearsonSpreadEngine::with_gauss_legendre(96, 8.0);
    let pearson_gh = PearsonSpreadEngine::with_gauss_hermite(64);
    let gcop = GaussianCopulaSpreadEngine::new(64);

    assert_close(
        bs_eng.price_scalar(&base_call).unwrap(),
        7.464_554_842_316,
        1e-11,
        "BS Spread Call",
    );
    assert_close(
        bs_eng.price_scalar(&base_put).unwrap(),
        7.353_595_218_026,
        1e-11,
        "BS Spread Put",
    );
    assert_close(
        os1_eng.price_scalar(&base_call).unwrap(),
        7.464_610_630_198,
        1e-11,
        "OS1 Spread Call",
    );
    assert_close(
        os1_eng.price_scalar(&base_put).unwrap(),
        7.353_651_005_908,
        1e-11,
        "OS1 Spread Put",
    );
    assert_close(
        os2_eng.price_scalar(&base_call).unwrap(),
        7.464_619_544_368,
        1e-11,
        "OS2 Spread Call",
    );
    assert_close(
        os2_eng.price_scalar(&base_put).unwrap(),
        7.353_659_920_078,
        1e-11,
        "OS2 Spread Put",
    );
    assert_close(
        pearson.price_scalar(&base_call).unwrap(),
        7.464_623_589_833,
        1e-11,
        "Pearson automatic Call vs C++ 156c70ecb",
    );
    assert_close(
        pearson.price_scalar(&base_put).unwrap(),
        7.353_663_965_543,
        1e-11,
        "Pearson automatic Put vs C++ 156c70ecb",
    );
    assert_close(
        pearson_gl.price_scalar(&base_call).unwrap(),
        pearson.price_scalar(&base_call).unwrap(),
        1e-11,
        "Pearson Gauss-Legendre(96) vs automatic",
    );
    assert_close(
        pearson_gh.price_scalar(&base_call).unwrap(),
        7.464_623_589_833,
        2e-4,
        "Pearson Gauss-Hermite Call",
    );
    assert_close(
        gcop.price_scalar(&base_call).unwrap(),
        7.464_623_589_833,
        1.5e-3,
        "GaussianCopula flat Call",
    );

    // Negative strike K = -3.0 vs C++ 156c70ecb (`Pearson Call=11.168655405202, Put=4.399089809407`):
    // Plus BjerksundStensland & OperatorSplitting automatically dispatch negative strikes via swap symmetry!
    let neg_call = SpreadOptionScalarSpec {
        strike: -3.0,
        ..base_call
    };
    let neg_put = SpreadOptionScalarSpec {
        option_type: OptionType::Put,
        ..neg_call
    };
    assert_close(
        pearson.price_scalar(&neg_call).unwrap(),
        11.168_655_405_202,
        1e-11,
        "Pearson K=-3 Call vs C++",
    );
    assert_close(
        pearson.price_scalar(&neg_put).unwrap(),
        4.399_089_809_407,
        1e-11,
        "Pearson K=-3 Put vs C++",
    );
    assert_close(
        bs_eng.price_scalar(&neg_call).unwrap(),
        11.168_655_405_202,
        5e-4,
        "BS negative-strike swap symmetry",
    );
    assert_close(
        os2_eng.price_scalar(&neg_call).unwrap(),
        11.168_655_405_202,
        1e-4,
        "OS2 negative-strike swap symmetry",
    );

    let lobatto = PearsonSpreadEngine::new(PearsonQuadrature::AdaptiveGaussLobatto {
        tolerance: 1e-10,
        max_evaluations: 5000,
        n_std: 8.,
    });
    for spec in [base_call, base_put, neg_call, neg_put] {
        assert_close(
            lobatto.price_scalar(&spec).unwrap(),
            pearson.price_scalar(&spec).unwrap(),
            1e-11,
            "Pearson explicit Lobatto vs automatic",
        );
    }

    // Exact put-call parity `Call - Put == df * (F1 - F2 - K)` across all engines:
    let inp = neg_call.to_forward_inputs().unwrap();
    let pcp_rhs = inp.discount * (inp.forward1 - inp.forward2 - inp.strike);
    assert_close(
        bs_eng.price_scalar(&neg_call).unwrap() - bs_eng.price_scalar(&neg_put).unwrap(),
        pcp_rhs,
        1e-12,
        "BS spread put-call parity",
    );
    assert_close(
        os2_eng.price_scalar(&neg_call).unwrap() - os2_eng.price_scalar(&neg_put).unwrap(),
        pcp_rhs,
        1e-12,
        "OS2 spread put-call parity",
    );
    assert_close(
        gcop.price_scalar(&neg_call).unwrap() - gcop.price_scalar(&neg_put).unwrap(),
        pcp_rhs,
        1e-11,
        "GCop spread put-call parity",
    );

    // 2) `GaussianCopulaSpreadEngine` with SVI marginals vs C++ QuantLib 156c70ecb (`SPREAD_SVI`):
    // Call = 7.931207024266, Put = 7.820247436419
    let fwd_inp = base_call.to_forward_inputs().unwrap();
    let svi1 = SpreadMarginalSmile::Svi {
        a: 0.03,
        b: 0.08,
        sigma: 0.15,
        rho: -0.40,
        m: 0.0,
    };
    let svi2 = SpreadMarginalSmile::Svi {
        a: 0.025,
        b: 0.06,
        sigma: 0.12,
        rho: -0.30,
        m: 0.02,
    };
    let svi_call = gcop
        .price(&GaussianCopulaSpreadSpec {
            option_type: OptionType::Call,
            forward1: fwd_inp.forward1,
            forward2: fwd_inp.forward2,
            strike: 4.0,
            smile1: svi1.clone(),
            smile2: svi2.clone(),
            correlation: 0.55,
            discount: fwd_inp.discount,
        })
        .unwrap();
    let svi_put = gcop
        .price(&GaussianCopulaSpreadSpec {
            option_type: OptionType::Put,
            forward1: fwd_inp.forward1,
            forward2: fwd_inp.forward2,
            strike: 4.0,
            smile1: svi1,
            smile2: svi2,
            correlation: 0.55,
            discount: fwd_inp.discount,
        })
        .unwrap();
    assert_close(
        svi_call,
        7.931_207_024_266,
        2e-3,
        "GaussianCopula SVI Call vs C++ 156c70ecb",
    );
    assert_close(
        svi_put,
        7.820_247_436_419,
        2e-3,
        "GaussianCopula SVI Put vs C++ 156c70ecb",
    );
    assert_close(
        svi_call - svi_put,
        fwd_inp.discount * (fwd_inp.forward1 - fwd_inp.forward2 - 4.0),
        2e-12,
        "GaussianCopula SVI put-call parity",
    );

    // SABR & Tabulated smiles also price cleanly and satisfy put-call parity:
    let sabr1 = SpreadMarginalSmile::Sabr {
        alpha: 0.22,
        beta: 0.85,
        rho: -0.35,
        nu: 0.30,
        expiry: 1.0,
    };
    let tab2 = SpreadMarginalSmile::TabulatedTotalVariance {
        log_moneyness: vec![-0.6, -0.3, 0.0, 0.3, 0.6],
        total_variance: vec![0.048, 0.038, 0.0324, 0.031, 0.034],
    };
    let mixed_call = gcop
        .price(&GaussianCopulaSpreadSpec {
            option_type: OptionType::Call,
            forward1: fwd_inp.forward1,
            forward2: fwd_inp.forward2,
            strike: 4.0,
            smile1: sabr1.clone(),
            smile2: tab2.clone(),
            correlation: 0.50,
            discount: fwd_inp.discount,
        })
        .unwrap();
    let mixed_put = gcop
        .price(&GaussianCopulaSpreadSpec {
            option_type: OptionType::Put,
            forward1: fwd_inp.forward1,
            forward2: fwd_inp.forward2,
            strike: 4.0,
            smile1: sabr1,
            smile2: tab2,
            correlation: 0.50,
            discount: fwd_inp.discount,
        })
        .unwrap();
    assert!(mixed_call > 5.0 && mixed_put > 5.0);
    assert_close(
        mixed_call - mixed_put,
        fwd_inp.discount * (fwd_inp.forward1 - fwd_inp.forward2 - 4.0),
        3e-12,
        "GaussianCopula SABR+Tabulated put-call parity",
    );

    // 3) Dated term-structure entry points (`price_dated`) across all 4 engines:
    let d0 = Date::from_ymd(2025, 5, 15).unwrap();
    let d_exp = d0.add_days(365);
    let d_pay = d_exp.add_days(5);
    let d_max = d0.add_days(400);
    let m1 = flat_dated_market(d0, d_max, 0.05, 0.02, 0.22);
    let m2 = flat_dated_market(d0, d_max, 0.05, 0.01, 0.18);
    let df_lag = (-0.05 * (5.0 / 365.0)).exp();
    let dated_spec = DatedSpreadOptionSpec::new(OptionType::Call, 4.0, 0.60, d_exp, d_pay).unwrap();

    assert_close(
        bs_eng
            .price_dated(&dated_spec, d0, 105.0, 100.0, &m1, &m2)
            .unwrap(),
        7.464_554_842_316 * df_lag,
        1e-11,
        "BS price_dated",
    );
    assert_close(
        os2_eng
            .price_dated(&dated_spec, d0, 105.0, 100.0, &m1, &m2)
            .unwrap(),
        7.464_619_544_368 * df_lag,
        1e-11,
        "OS2 price_dated",
    );
    assert_close(
        pearson
            .price_dated(&dated_spec, d0, 105.0, 100.0, &m1, &m2)
            .unwrap(),
        7.464_623_589_833 * df_lag,
        1e-11,
        "Pearson price_dated",
    );
    assert_close(
        gcop.price_dated(&dated_spec, d0, 105.0, 100.0, &m1, &m2)
            .unwrap(),
        gcop.price_scalar(&base_call).unwrap() * df_lag,
        1e-12,
        "GaussianCopula price_dated",
    );

    // 4) Dual, Dual2, & TapeVar AD across BjerksundStensland, OperatorSplitting, Pearson, and SVI GaussianCopula!
    check_ad_vs_fd!(
        [105.0, 100.0, 4.0, 0.05, 0.22, 0.18, 0.60],
        [1e-3, 1e-3, 1e-3, 1e-5, 1e-4, 1e-4, 1e-4],
        |p| {
            os2_eng
                .price_scalar(&SpreadOptionScalarSpec {
                    option_type: OptionType::Call,
                    spot1: p[0],
                    spot2: p[1],
                    strike: p[2],
                    rate: p[3],
                    div_yield1: Real::from_f64(0.02),
                    div_yield2: Real::from_f64(0.01),
                    vol1: p[4],
                    vol2: p[5],
                    correlation: p[6],
                    expiry: Real::one(),
                })
                .unwrap()
        },
        1e-6,
        1e-4,
        "OperatorSplittingSpreadEngine Second-Order AD",
    );

    let pearson_gl32 = PearsonSpreadEngine {
        quadrature: PearsonQuadrature::GaussLegendre {
            order: 48,
            n_std: 8.0,
        },
    };
    check_ad_vs_fd!(
        [105.0, 100.0, 4.0, 0.22, 0.18, 0.60],
        [1e-3, 1e-3, 1e-3, 1e-4, 1e-4, 1e-4],
        |p| {
            pearson_gl32
                .price_scalar(&SpreadOptionScalarSpec {
                    option_type: OptionType::Call,
                    spot1: p[0],
                    spot2: p[1],
                    strike: p[2],
                    rate: Real::from_f64(0.05),
                    div_yield1: Real::from_f64(0.02),
                    div_yield2: Real::from_f64(0.01),
                    vol1: p[3],
                    vol2: p[4],
                    correlation: p[5],
                    expiry: Real::one(),
                })
                .unwrap()
        },
        1e-6,
        1e-4,
        "PearsonSpreadEngine Gauss-Legendre AD",
    );

    // TapeVar reverse-mode AD through SVI GaussianCopulaSpreadEngine (IFT knot lifting) + `tape.clear()`:
    let gcop_ad = GaussianCopulaSpreadEngine::new(32).with_smile_grid(81, 6.0);
    TapeScope::start_recording();
    let f1_tv = TapeScope::with_active(|t| t.variable(108.0));
    let f2_tv = TapeScope::with_active(|t| t.variable(104.0));
    let a1_tv = TapeScope::with_active(|t| t.variable(0.03));
    let rho_tv = TapeScope::with_active(|t| t.variable(0.55));
    let out_svi_tv = gcop_ad
        .price(&GaussianCopulaSpreadSpec {
            option_type: OptionType::Call,
            forward1: f1_tv,
            forward2: f2_tv,
            strike: Real::from_f64(4.0),
            smile1: SpreadMarginalSmile::Svi {
                a: a1_tv,
                b: Real::from_f64(0.08),
                sigma: Real::from_f64(0.15),
                rho: Real::from_f64(-0.40),
                m: Real::zero(),
            },
            smile2: SpreadMarginalSmile::FlatVariance {
                total_variance: Real::from_f64(0.18 * 0.18),
            },
            correlation: rho_tv,
            discount: Real::from_f64(0.95),
        })
        .unwrap();
    let mut tape = TapeScope::stop_recording().unwrap();
    let adj = tape.gradient_from(out_svi_tv);

    let eval_svi_f64 = |f1: f64, a1: f64| {
        gcop_ad
            .price(&GaussianCopulaSpreadSpec {
                option_type: OptionType::Call,
                forward1: f1,
                forward2: 104.0,
                strike: 4.0,
                smile1: SpreadMarginalSmile::Svi {
                    a: a1,
                    b: 0.08,
                    sigma: 0.15,
                    rho: -0.40,
                    m: 0.0,
                },
                smile2: SpreadMarginalSmile::FlatVariance {
                    total_variance: 0.18 * 0.18,
                },
                correlation: 0.55,
                discount: 0.95,
            })
            .unwrap()
    };
    let fd_f1 = (eval_svi_f64(108.0 + 1e-3, 0.03) - eval_svi_f64(108.0 - 1e-3, 0.03)) / 2e-3;
    let fd_a1 = (eval_svi_f64(108.0, 0.03 + 1e-5) - eval_svi_f64(108.0, 0.03 - 1e-5)) / 2e-5;
    assert_close(
        adj.gradient(f1_tv),
        fd_f1,
        2e-3,
        "GaussianCopula SVI TapeVar dPV/dF1",
    );
    assert_close(
        adj.gradient(a1_tv),
        fd_a1,
        2e-2,
        "GaussianCopula SVI TapeVar IFT dPV/da1",
    );
    tape.clear();
}

#[test]
fn spread_engines_negative_strike_collinear_and_zero_vol_ad_regressions() {
    let bs = BjerksundStenslandSpreadEngine;
    let os1 = OperatorSplittingSpreadEngine::new(OperatorSplittingOrder::First);
    let os2 = OperatorSplittingSpreadEngine::new(OperatorSplittingOrder::Second);
    let pearson = PearsonSpreadEngine::default();
    let pearson_gh32 = PearsonSpreadEngine::new(PearsonQuadrature::GaussHermite { order: 32 });

    // 1) Deep negative strikes K in (-F2, 0) approaching -F2 (`K = -99`) & blend zone (`K = -25`):
    for k in [-25.0, -99.0] {
        let call_spec = SpreadOptionScalarSpec {
            option_type: OptionType::Call,
            spot1: 105.0,
            spot2: 100.0,
            strike: k,
            rate: 0.05,
            div_yield1: 0.02,
            div_yield2: 0.01,
            vol1: 0.22,
            vol2: 0.18,
            correlation: 0.60,
            expiry: 1.0,
        };
        let put_spec = SpreadOptionScalarSpec {
            option_type: OptionType::Put,
            ..call_spec
        };
        let p_ref_c = pearson.price_scalar(&call_spec).unwrap();
        let p_ref_p = pearson.price_scalar(&put_spec).unwrap();
        let inp = call_spec.to_forward_inputs().unwrap();
        let pcp = inp.discount * (inp.forward1 - inp.forward2 - inp.strike);

        for (name, c, p, tol) in [
            (
                "BS",
                bs.price_scalar(&call_spec).unwrap(),
                bs.price_scalar(&put_spec).unwrap(),
                5e-3,
            ),
            (
                "OS1",
                os1.price_scalar(&call_spec).unwrap(),
                os1.price_scalar(&put_spec).unwrap(),
                2e-3,
            ),
            (
                "OS2",
                os2.price_scalar(&call_spec).unwrap(),
                os2.price_scalar(&put_spec).unwrap(),
                5e-4,
            ),
        ] {
            assert_close(c, p_ref_c, tol, &format!("{name} K={k} Call vs Pearson"));
            assert_close(p, p_ref_p, tol, &format!("{name} K={k} Put vs Pearson"));
            assert_close(c - p, pcp, 1e-12, &format!("{name} K={k} put-call parity"));
        }

        check_ad_vs_fd!(
            [105.0, 100.0, k, 0.22, 0.18, 0.60],
            [1e-3, 1e-3, 1e-3, 1e-4, 1e-4, 1e-4],
            |p| {
                os2.price_scalar(&SpreadOptionScalarSpec {
                    option_type: OptionType::Call,
                    spot1: p[0],
                    spot2: p[1],
                    strike: p[2],
                    rate: Real::from_f64(0.05),
                    div_yield1: Real::from_f64(0.02),
                    div_yield2: Real::from_f64(0.01),
                    vol1: p[3],
                    vol2: p[4],
                    correlation: p[5],
                    expiry: Real::one(),
                })
                .unwrap()
            },
            1e-6,
            2e-4,
            &format!("OS2 smootherstep Dual & Dual2 AD at K={k}"),
        );
    }

    // 2) Collinear singularity at rho = 1.0 with sigma_1 = (F2 / (F2 + K)) * sigma_2:
    let col_call = SpreadForwardInputs {
        option_type: OptionType::Call,
        forward1: 125.0,
        forward2: 100.0,
        strike: 25.0,
        variance1: 0.25 * 0.25,
        variance2: 0.3125 * 0.3125,
        correlation: 1.0,
        discount: 0.95,
    };
    let col_put = SpreadForwardInputs {
        option_type: OptionType::Put,
        ..col_call
    };
    let gh_ref = pearson_gh32.price_forwards(&col_call).unwrap();
    // Integrate the normal moments between the two crossings
    // z = −0.8147070451181102 and 1.1898533374582319.
    assert_close(gh_ref, 0.44693093655796354, 2e-13, "two rank-one crossings");
    assert_close(
        bs.price_forwards(&col_call).unwrap(),
        gh_ref,
        1e-12,
        "BS collinear call vs rank-one integral",
    );
    assert_close(
        os2.price_forwards(&col_call).unwrap(),
        gh_ref,
        1e-12,
        "OS2 collinear call vs rank-one integral",
    );
    assert_close(
        os2.price_forwards(&col_call).unwrap() - os2.price_forwards(&col_put).unwrap(),
        0.0,
        1e-12,
        "OS2 collinear ATM put-call parity",
    );

    // 3) Zero vol (`vol2 == 0.0` and `vol1 == 0.0`) with active `Dual2` & `TapeVar` lanes:
    let d2_zero_v2: [Dual2<6>; 6] =
        core::array::from_fn(|i| Dual2::variable([105.0, 100.0, 4.0, 0.22, 0.0, 0.60][i], i));
    let out_bs_d2 = bs
        .price_scalar(&SpreadOptionScalarSpec {
            option_type: OptionType::Call,
            spot1: d2_zero_v2[0],
            spot2: d2_zero_v2[1],
            strike: d2_zero_v2[2],
            rate: Dual2::from_f64(0.05),
            div_yield1: Dual2::from_f64(0.02),
            div_yield2: Dual2::from_f64(0.01),
            vol1: d2_zero_v2[3],
            vol2: d2_zero_v2[4],
            correlation: d2_zero_v2[5],
            expiry: Dual2::one(),
        })
        .unwrap();
    let out_os_d2 = os2
        .price_scalar(&SpreadOptionScalarSpec {
            option_type: OptionType::Call,
            spot1: d2_zero_v2[0],
            spot2: d2_zero_v2[1],
            strike: d2_zero_v2[2],
            rate: Dual2::from_f64(0.05),
            div_yield1: Dual2::from_f64(0.02),
            div_yield2: Dual2::from_f64(0.01),
            vol1: d2_zero_v2[3],
            vol2: d2_zero_v2[4],
            correlation: d2_zero_v2[5],
            expiry: Dual2::one(),
        })
        .unwrap();
    assert!(out_bs_d2.all_lanes_finite() && out_os_d2.all_lanes_finite());
    let f1_0 = 105.0 * 0.03_f64.exp();
    let f2_0 = 100.0 * 0.04_f64.exp();
    let df_0 = (-0.05_f64).exp();
    let exact_v2_0 = black76_price(f1_0, f2_0 + 4.0, 0.22, 1.0, df_0, true);
    assert_close(out_os_d2.val, exact_v2_0, 1e-12, "OS2 Dual2 vol2=0 primal");
    // Right derivative wrt vol2 at vol2=0+ matches forward finite difference:
    let h_v = 1e-5;
    let p_v2_eps = os2
        .price_scalar(&SpreadOptionScalarSpec {
            option_type: OptionType::Call,
            spot1: 105.0,
            spot2: 100.0,
            strike: 4.0,
            rate: 0.05,
            div_yield1: 0.02,
            div_yield2: 0.01,
            vol1: 0.22,
            vol2: h_v,
            correlation: 0.60,
            expiry: 1.0,
        })
        .unwrap();
    assert_close(
        (p_v2_eps - exact_v2_0) / h_v,
        out_os_d2.d1[4] + 0.5 * out_os_d2.d2[4][4] * h_v,
        1e-5,
        "OS2 Dual2 right-vega & volga wrt vol2 at vol2=0",
    );

    // Symmetric `vol1 == 0.0` with active `TapeVar` lanes:
    TapeScope::start_recording();
    let s1_tv = TapeScope::with_active(|t| t.variable(105.0));
    let s2_tv = TapeScope::with_active(|t| t.variable(100.0));
    let v1_tv = TapeScope::with_active(|t| t.variable(0.0));
    let v2_tv = TapeScope::with_active(|t| t.variable(0.18));
    let out_tv = os2
        .price_scalar(&SpreadOptionScalarSpec {
            option_type: OptionType::Call,
            spot1: s1_tv,
            spot2: s2_tv,
            strike: Real::from_f64(4.0),
            rate: Real::from_f64(0.05),
            div_yield1: Real::from_f64(0.02),
            div_yield2: Real::from_f64(0.01),
            vol1: v1_tv,
            vol2: v2_tv,
            correlation: Real::from_f64(0.60),
            expiry: Real::one(),
        })
        .unwrap();
    let mut tape = TapeScope::stop_recording().unwrap();
    let adj = tape.gradient_from(out_tv);
    let exact_v1_0 = black76_price(f2_0, f1_0 - 4.0, 0.18, 1.0, df_0, false);
    assert_close(out_tv.val(), exact_v1_0, 1e-12, "OS2 TapeVar vol1=0 primal");
    assert!(adj.gradient(s1_tv).is_finite() && adj.gradient(v1_tv).is_finite());
    tape.clear();
}

#[test]
fn dated_lookback_future_monitoring_start_and_zero_variance_regressions() {
    let d0 = Date::from_ymd(2025, 5, 15).unwrap();
    let d_s = d0.add_days(91);
    let d_m = d0.add_days(240);
    let d_exp = d0.add_days(365);
    let d_pay = d_exp.add_days(7);
    let d_max = d0.add_days(400);

    let mkt = flat_dated_market(d0, d_max, 0.06, 0.02, 0.25);
    let dq_pre = mkt.carry.relative_discount(d0, d_s).unwrap();

    // 1) Future `monitoring_start > as_of` martingale scale homogeneity on `DatedFloatingLookbackOption`:
    for (otype, lam, mon_end) in [
        (OptionType::Call, 1.0, None),
        (OptionType::Put, 1.0, None),
        (OptionType::Call, 1.05, Some(d_m)),
        (OptionType::Put, 0.95, Some(d_m)),
    ] {
        let opt = DatedFloatingLookbackOption::new(otype, d_exp, d_pay)
            .unwrap()
            .with_lambda(lam)
            .unwrap()
            .with_monitoring_window(Some(d_s), mon_end)
            .unwrap();
        let pv_0 = opt.price(d0, 100.0, Some(50.0), &mkt).unwrap();
        let pv_s = opt.price(d_s, 100.0, None, &mkt).unwrap();
        assert_close(
            pv_0,
            dq_pre * pv_s,
            1e-12,
            &format!("DatedFloatingLookback forward-starting homogeneity ({otype:?}, lam={lam})"),
        );
    }

    check_ad_vs_fd!(
        [100.0, 1.05, 0.06, 0.02, 0.25],
        [1e-3, 1e-4, 1e-5, 1e-5, 1e-4],
        |p| {
            let m = flat_dated_market(d0, d_max, p[2], p[3], p[4]);
            DatedFloatingLookbackOption::new(OptionType::Call, d_exp, d_pay)
                .unwrap()
                .with_lambda(p[1])
                .unwrap()
                .with_monitoring_window(Some(d_s), Some(d_m))
                .unwrap()
                .price(d0, p[0], None, &m)
                .unwrap()
        },
        1e-6,
        1e-4,
        "DatedFloatingLookback forward-starting Dual & Dual2 AD",
    );

    // At `as_of == expiry`, `monitoring_start == Some(expiry)` sets `m_final = spot` (ignoring prior `realized_extremum`):
    let exp_start_call = DatedFloatingLookbackOption::new(OptionType::Call, d_exp, d_pay)
        .unwrap()
        .with_monitoring_window(Some(d_exp), Some(d_exp))
        .unwrap();
    assert_close(
        exp_start_call
            .price(d_exp, 100.0, Some(50.0), &mkt)
            .unwrap(),
        0.0,
        1e-15,
        "DatedFloatingLookback Call monitoring_start == expiry uses m_final = spot",
    );
    let exp_start_put = DatedFloatingLookbackOption::new(OptionType::Put, d_exp, d_pay)
        .unwrap()
        .with_monitoring_window(Some(d_exp), Some(d_exp))
        .unwrap();
    assert_close(
        exp_start_put
            .price(d_exp, 100.0, Some(150.0), &mkt)
            .unwrap(),
        0.0,
        1e-15,
        "DatedFloatingLookback Put monitoring_start == expiry uses m_final = spot",
    );

    // 2) Zero-variance (`vol = 0.0`) discounted deterministic forward-trajectory payoffs:
    let mkt_zero = flat_dated_market(d0, d_max, 0.06, 0.01, 0.0);
    let mkt_tiny = flat_dated_market(d0, d_max, 0.06, 0.01, 1e-6);
    let df_pay = mkt_zero.risk_free.relative_discount(d0, d_pay).unwrap();
    let fwd_exp = 100.0 * (0.05_f64).exp();

    let fl_zero = DatedFloatingLookbackOption::new(OptionType::Call, d_exp, d_pay)
        .unwrap()
        .price(d0, 100.0, Some(95.0), &mkt_zero)
        .unwrap();
    let fl_tiny = DatedFloatingLookbackOption::new(OptionType::Call, d_exp, d_pay)
        .unwrap()
        .price(d0, 100.0, Some(95.0), &mkt_tiny)
        .unwrap();
    assert_close(
        fl_zero,
        df_pay * (fwd_exp - 95.0),
        1e-12,
        "DatedFloatingLookback vol=0 discounted deterministic forward payoff",
    );
    assert_close(
        fl_zero,
        fl_tiny,
        1e-4,
        "DatedFloatingLookback vol->0+ continuity",
    );

    let fx_zero = DatedFixedLookbackOption::new(OptionType::Call, 102.0, d_exp, d_pay)
        .unwrap()
        .price(d0, 100.0, Some(101.0), &mkt_zero)
        .unwrap();
    let fx_tiny = DatedFixedLookbackOption::new(OptionType::Call, 102.0, d_exp, d_pay)
        .unwrap()
        .price(d0, 100.0, Some(101.0), &mkt_tiny)
        .unwrap();
    assert_close(
        fx_zero,
        df_pay * (fwd_exp - 102.0),
        1e-12,
        "DatedFixedLookback vol=0 discounted deterministic forward payoff",
    );
    assert_close(
        fx_zero,
        fx_tiny,
        1e-4,
        "DatedFixedLookback vol->0+ continuity",
    );
}

#[test]
fn zero_variance_lookbacks_use_only_forwards_in_the_monitoring_window() {
    let d0 = Date::from_ymd(2025, 5, 15).unwrap();
    let [low, mid, high, expiry, payment] = [90, 180, 270, 360, 365].map(|n| d0.add_days(n));
    let c = Dual2::<2>::from_value;
    // The spot path is 100 -> 80 -> 100 -> 125 -> 100. Only carry has a knot
    // at the minimum and only the risk-free curve has one at the maximum.
    let m = DatedEquityMarket {
        risk_free: EquityDiscountCurve::new(
            d0.add_days(-30),
            DayCounter::Act360,
            vec![
                (d0, c(0.9)),
                (mid, c(0.9)),
                (high, Dual2::variable(0.72, 1)),
                (expiry, c(0.9)),
                (payment, c(0.9 * 0.96)),
            ],
        )
        .unwrap(),
        carry: EquityDiscountCurve::new(
            d0,
            DayCounter::Act365Fixed,
            vec![
                (low, Dual2::variable(0.8, 0)),
                (mid, c(1.)),
                (expiry, c(1.)),
            ],
        )
        .unwrap(),
        variance: EquityVarianceCurve::new(d0, DayCounter::Act365Fixed, vec![(expiry, c(0.))])
            .unwrap(),
    };
    let s = c(100.);
    for (fixed_type, floating_type, expected, lane, sensitivity) in [
        (OptionType::Put, OptionType::Call, 20., 0, -100.),
        (OptionType::Call, OptionType::Put, 25., 1, -125. / 0.72),
    ] {
        let fixed = DatedFixedLookbackOption::new(fixed_type, s, expiry, payment).unwrap();
        let floating = DatedFloatingLookbackOption::new(floating_type, expiry, payment).unwrap();
        for value in [
            fixed.price(d0, s, None, &m).unwrap(),
            floating.price(d0, s, None, &m).unwrap(),
            fixed
                .with_monitoring_start(Some(low))
                .unwrap()
                .price(d0, s, None, &m)
                .unwrap(),
        ] {
            assert_close(
                value.val,
                expected * 0.96,
                1e-12,
                "discounted path extremum",
            );
            assert_close(
                value.d1[lane],
                sensitivity * 0.96,
                1e-12,
                "selected knot derivative",
            );
            assert_close(value.d1[1 - lane], 0., 1e-12, "unselected knot derivative");
        }
        let history = DatedLookbackHistory::new(Some(c(70.)), Some(c(130.)));
        for value in [
            fixed.price_with_history(d0, s, &history, &m).unwrap(),
            floating.price_with_history(d0, s, &history, &m).unwrap(),
        ] {
            assert_close(value.val, 28.8, 1e-12, "realized extremum dominates");
            assert_close(
                value.d1[lane],
                0.,
                1e-12,
                "history is independent of future knots",
            );
        }
        let late = fixed
            .with_monitoring_start(Some(mid))
            .unwrap()
            .price(d0, s, None, &m)
            .unwrap();
        let early = floating
            .with_monitoring_window(None, Some(mid))
            .unwrap()
            .price(d0, s, None, &m)
            .unwrap();
        let forward = floating
            .with_monitoring_window(Some(mid), None)
            .unwrap()
            .price_with_history(d0, s, &history, &m)
            .unwrap();
        for value in [late, forward] {
            assert_close(
                value.val,
                if lane == 1 { 24. } else { 0. },
                1e-12,
                "late window",
            );
        }
        assert_close(
            early.val,
            if lane == 0 { 19.2 } else { 0. },
            1e-12,
            "early window",
        );
    }
}

#[test]
fn zero_variance_lookback_respects_each_curve_clock_between_knots() {
    let d0 = Date::from_ymd(2024, 2, 28).unwrap();
    let expiry = d0.add_days(2);
    // The carry clock skips February 29. Only the risk-free factor falls to 0.9
    // that day, even though both curves finish at 0.81.
    let market = DatedEquityMarket {
        risk_free: EquityDiscountCurve::new(d0, DayCounter::Act365Fixed, vec![(expiry, 0.81)])
            .unwrap(),
        carry: EquityDiscountCurve::new(d0, DayCounter::Act365NoLeap, vec![(expiry, 0.81)])
            .unwrap(),
        variance: EquityVarianceCurve::new(d0, DayCounter::Act365Fixed, vec![(expiry, 0.)])
            .unwrap(),
    };
    let call = DatedFixedLookbackOption::new(OptionType::Call, 100., expiry, expiry).unwrap();
    assert_close(
        call.price(d0, 100., None, &market).unwrap(),
        9.,
        1e-12,
        "leap-day maximum",
    );
}

#[test]
fn double_barrier_low_vol_binary_zero_var_and_kiko_negative_rate_regressions() {
    // 1) Low-vol (`vol = 0.004`) double-barrier reflection series free of `INFINITY * 0.0 = NaN`:
    let sw = SuoWangDoubleBarrierEngine::new(5);
    let expected_low_vol = 100.0 * (-0.02_f64).exp() - 98.0 * (-0.05_f64).exp();
    let low_flat = sw
        .evaluate(&SuoWangDoubleBarrierSpec {
            option_type: OptionType::Call,
            barrier_type: DoubleBarrierType::KnockOut,
            spot: 100.0,
            strike: 98.0,
            barrier_lo: 80.0,
            barrier_hi: 125.0,
            delta1: 0.0,
            delta2: 0.0,
            rebate: 2.0,
            rate: 0.05,
            div_yield: 0.02,
            vol: 0.004,
            expiry: 1.0,
        })
        .unwrap();
    assert!(low_flat.price.is_finite() && low_flat.rebate_in.is_finite());
    assert_close(
        low_flat.price,
        expected_low_vol,
        1e-10,
        "SuoWang flat low-vol Call KO",
    );

    let low_curved = sw
        .price(&SuoWangDoubleBarrierSpec {
            option_type: OptionType::Call,
            barrier_type: DoubleBarrierType::KnockOut,
            spot: 100.0,
            strike: 98.0,
            barrier_lo: 80.0,
            barrier_hi: 125.0,
            delta1: -0.01,
            delta2: 0.01,
            rebate: 0.0,
            rate: 0.05,
            div_yield: 0.02,
            vol: 0.004,
            expiry: 1.0,
        })
        .unwrap();
    assert_close(
        low_curved,
        expected_low_vol,
        1e-10,
        "SuoWang curved low-vol Call KO",
    );

    let low_db = price_double_barrier_option(&DoubleBarrierOptionSpec {
        option_type: OptionType::Call,
        barrier_type: DoubleBarrierType::KnockOut,
        spot: 100.0,
        strike: 98.0,
        barrier_lo: 80.0,
        barrier_hi: 125.0,
        rate: 0.05,
        div_yield: 0.02,
        vol: 0.004,
        expiry: 1.0,
        series_terms: 5,
    });
    assert_close(
        low_db,
        expected_low_vol,
        1e-10,
        "price_double_barrier_option low-vol Call KO",
    );

    // 2) `AnalyticBinaryBarrierEngine` `w == 0` (`vol = 0`) deterministic drift breach & TapeVar safety:
    let sb = AnalyticBinaryBarrierEngine;
    // S_0 = 100 -> S_T = 100 * exp(0.08) = 108.3287 crosses H = 105 and finishes > K = 102:
    TapeScope::start_recording();
    let s_tv = TapeScope::with_active(|t| t.variable(100.0));
    let v_tv = TapeScope::with_active(|t| t.variable(0.0));
    let r_tv = TapeScope::with_active(|t| t.variable(0.08));
    let ui_tv = sb
        .price_scalar(&SingleBarrierBinarySpec {
            option_type: OptionType::Call,
            barrier_type: BarrierType::UpIn,
            payoff_type: BinaryBarrierPayoff::CashOrNothing {
                cash: Real::from_f64(10.0),
            },
            settlement: BinaryBarrierSettlement::AtExpiry,
            spot: s_tv,
            strike: Real::from_f64(102.0),
            barrier: Real::from_f64(105.0),
            rate: r_tv,
            div_yield: Real::zero(),
            vol: v_tv,
            expiry: Real::one(),
        })
        .unwrap();
    let uo_tv = sb
        .price_scalar(&SingleBarrierBinarySpec {
            option_type: OptionType::Call,
            barrier_type: BarrierType::UpOut,
            payoff_type: BinaryBarrierPayoff::CashOrNothing {
                cash: Real::from_f64(10.0),
            },
            settlement: BinaryBarrierSettlement::AtExpiry,
            spot: s_tv,
            strike: Real::from_f64(102.0),
            barrier: Real::from_f64(105.0),
            rate: r_tv,
            div_yield: Real::zero(),
            vol: v_tv,
            expiry: Real::one(),
        })
        .unwrap();
    let mut tape = TapeScope::stop_recording().unwrap();
    let adj_ui = tape.gradient_from(ui_tv);
    assert_close(
        ui_tv.val(),
        10.0 * (-0.08_f64).exp(),
        1e-12,
        "Binary UpIn vol=0 deterministic breach pays discounted cash",
    );
    assert_close(
        uo_tv.val(),
        0.0,
        1e-15,
        "Binary UpOut vol=0 deterministic breach knocks out",
    );
    assert_close(
        adj_ui.gradient(r_tv),
        -10.0 * (-0.08_f64).exp(),
        1e-12,
        "Binary UpIn vol=0 TapeVar rate sensitivity without 0/0 NaN",
    );
    assert_close(
        adj_ui.gradient(v_tv),
        0.0,
        1e-15,
        "Binary UpIn vol=0 TapeVar vol sensitivity",
    );
    tape.clear();

    // 3) `AnalyticDoubleBarrierBinaryEngine::kiko_series` exact `k_1^2 == beta` removable singularity (`r < 0`):
    let db = AnalyticDoubleBarrierBinaryEngine::default();
    let l0 = 80.0_f64;
    let u0 = 125.0_f64;
    let vol = 0.20_f64;
    let sig2 = vol * vol;
    let z = (u0 / l0).ln();
    let k1_sq = (std::f64::consts::PI / z).powi(2);
    // Exact `factor = k1^2 - beta == 0` when `r - q = 0.5 * sig2` and `r = -0.5 * sig2 * k1^2`:
    let r_sing = -0.5 * sig2 * k1_sq;
    let q_sing = r_sing - 0.5 * sig2;

    check_ad_vs_fd!(
        [100.0, l0, u0, r_sing, q_sing, vol],
        [1e-3, 1e-3, 1e-3, 1e-5, 1e-5, 1e-4],
        |p| {
            db.price_scalar(&DoubleBarrierBinarySpec {
                payoff_type: BinaryBarrierPayoff::CashOrNothing {
                    cash: Real::from_f64(10.0),
                },
                settlement: DoubleBarrierBinarySettlement::OneTouchAtHit,
                spot: p[0],
                barrier_lo: p[1],
                barrier_hi: p[2],
                rate: p[3],
                div_yield: p[4],
                vol: p[5],
                expiry: Real::one(),
            })
            .unwrap()
        },
        1e-6,
        1e-4,
        "AnalyticDoubleBarrierBinaryEngine exact k1^2 == beta singularity Dual & Dual2 AD",
    );
}

#[test]
fn gaussian_copula_sabr_ift_dual2_and_butterfly_arbitrage_regressions() {
    // 1) `TapeScope::rollback_on_err` on `SpreadMarginalSmile::total_variance_at`:
    TapeScope::start_recording();
    let x_tv = TapeScope::with_active(|t| t.variable(0.05));
    let alpha_tv = TapeScope::with_active(|t| t.variable(0.22));
    let mark = TapeScope::with_active(|t| t.len());
    let bad_sabr = SpreadMarginalSmile::Sabr {
        alpha: alpha_tv,
        beta: Real::from_f64(0.85),
        rho: Real::from_f64(1.0), // invalid: |rho| must be < 1
        nu: Real::from_f64(0.30),
        expiry: Real::one(),
    };
    assert!(matches!(
        bad_sabr.total_variance_at(x_tv),
        Err(SpreadEngineError::InvalidInput(_))
    ));
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        mark,
        "total_variance_at must roll back tape on error"
    );
    let mut tape = TapeScope::stop_recording().unwrap();
    tape.clear();

    // 2) SABR parameter validation, Hagan `1 + T * (...)` factor, and C^2 ATM smoothness (`sabr.cpp:61-73`):
    for (a, b, r, n, t) in [
        (0.0, 0.5, 0.0, 0.2, 1.0),
        (0.2, -0.1, 0.0, 0.2, 1.0),
        (0.2, 1.1, 0.0, 0.2, 1.0),
        (0.2, 0.5, -1.0, 0.2, 1.0),
        (0.2, 0.5, 0.0, -0.1, 1.0),
        (0.2, 0.5, 0.0, 0.2, 0.0),
    ] {
        let s = SpreadMarginalSmile::Sabr {
            alpha: a,
            beta: b,
            rho: r,
            nu: n,
            expiry: t,
        };
        assert!(matches!(
            s.total_variance_at(0.0),
            Err(SpreadEngineError::InvalidInput(_))
        ));
    }

    let (alpha, beta, rho, nu, expiry) = (0.24_f64, 0.70_f64, -0.35_f64, 0.45_f64, 1.5_f64);
    let sabr = SpreadMarginalSmile::Sabr {
        alpha,
        beta,
        rho,
        nu,
        expiry,
    };
    let omb = 1.0 - beta;
    let atm_vol_expected = alpha
        * (1.0
            + expiry
                * (omb * omb * alpha * alpha / 24.0
                    + 0.25 * rho * beta * nu * alpha
                    + (2.0 - 3.0 * rho * rho) * nu * nu / 24.0));
    assert_close(
        sabr.total_variance_at(0.0).unwrap(),
        atm_vol_expected * atm_vol_expected * expiry,
        1e-15,
        "SABR ATM total variance includes Hagan O(T) factor",
    );

    // Check C^2 ATM curvature (`z = 0` and across small-z seam) via Dual & Dual2 AD:
    check_ad_vs_fd!(
        [0.0, alpha, beta, rho, nu, expiry],
        [1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4],
        |p| {
            SpreadMarginalSmile::Sabr {
                alpha: p[1],
                beta: p[2],
                rho: p[3],
                nu: p[4],
                expiry: p[5],
            }
            .total_variance_at(p[0])
            .unwrap()
        },
        1e-6,
        1e-4,
        "SABR ATM z=0 Dual & Dual2 AD (fixed z^2 sign + O(T) factor)",
    );

    // 3) The inverse digital retains both mixed and pure curvature.
    let gcop = GaussianCopulaSpreadEngine::new(28).with_smile_grid(61, 5.5);
    check_ad_vs_fd!(
        [108.0, 4.0, 0.035, 0.55],
        [1e-4, 1e-4, 2e-5, 1e-4],
        |p| {
            gcop.price(&GaussianCopulaSpreadSpec {
                option_type: OptionType::Call,
                forward1: p[0],
                forward2: Real::from_f64(104.0),
                strike: p[1],
                smile1: SpreadMarginalSmile::Svi {
                    a: p[2],
                    b: Real::from_f64(0.08),
                    sigma: Real::from_f64(0.15),
                    rho: Real::from_f64(-0.35),
                    m: Real::zero(),
                },
                smile2: SpreadMarginalSmile::FlatVariance {
                    total_variance: Real::from_f64(0.18 * 0.18),
                },
                correlation: p[3],
                discount: Real::from_f64(0.95),
            })
            .unwrap()
        },
        1e-4,
        5e-3,
        "GaussianCopulaSpreadEngine SVI IFT Dual & Dual2 Hessian",
    );

    // 4) Negative Breeden-Litzenberger density (butterfly arbitrage) rejected cleanly
    //    for both pure interior butterfly dips (`0 < CDF < 1` non-monotone) and severe humps:
    for butterfly_arb_smile in [
        SpreadMarginalSmile::Svi {
            a: 0.01,
            b: 1.8,
            sigma: 0.30,
            rho: 0.85,
            m: 0.0,
        },
        SpreadMarginalSmile::TabulatedTotalVariance {
            log_moneyness: vec![-0.8, -0.2, 0.0, 0.2, 0.8],
            total_variance: vec![0.04, 0.055, 0.035, 0.055, 0.04],
        },
        SpreadMarginalSmile::TabulatedTotalVariance {
            log_moneyness: vec![-0.5, -0.1, 0.0, 0.1, 0.5],
            total_variance: vec![0.04, 0.18, 0.02, 0.18, 0.04],
        },
    ] {
        let arb_res = gcop.price(&GaussianCopulaSpreadSpec {
            option_type: OptionType::Call,
            forward1: 105.0,
            forward2: 100.0,
            strike: 4.0,
            smile1: butterfly_arb_smile,
            smile2: SpreadMarginalSmile::FlatVariance {
                total_variance: 0.04,
            },
            correlation: 0.5,
            discount: 0.95,
        });
        assert_eq!(
            arb_res,
            Err(SpreadEngineError::SmileQuantile(
                "negative Breeden-Litzenberger density (butterfly arbitrage)"
            ))
        );
    }
}

#[test]
fn suo_wang_dual_primal_matches_f64_at_zero_curvature() {
    use ql_ad::Dual;
    let eng = SuoWangDoubleBarrierEngine::new(2);
    for option_type in [OptionType::Call, OptionType::Put] {
        let f64_rep = eng
            .evaluate(&SuoWangDoubleBarrierSpec {
                option_type,
                barrier_type: DoubleBarrierType::KnockOut,
                spot: 100.0,
                strike: 100.0,
                barrier_lo: 95.0,
                barrier_hi: 105.0,
                delta1: 0.0,
                delta2: 0.0,
                rebate: 0.0,
                rate: 0.05,
                div_yield: 0.02,
                vol: 0.35,
                expiry: 1.0,
            })
            .unwrap();
        let dual_rep = eng
            .evaluate(&SuoWangDoubleBarrierSpec {
                option_type,
                barrier_type: DoubleBarrierType::KnockOut,
                spot: Dual::<1>::from_value(100.0),
                strike: Dual::from_value(100.0),
                barrier_lo: Dual::from_value(95.0),
                barrier_hi: Dual::from_value(105.0),
                delta1: Dual::<1>::variable(0.0, 0),
                delta2: Dual::from_value(0.0),
                rebate: Dual::from_value(0.0),
                rate: Dual::from_value(0.05),
                div_yield: Dual::from_value(0.02),
                vol: Dual::from_value(0.35),
                expiry: Dual::from_value(1.0),
            })
            .unwrap();
        assert_close(
            dual_rep.price.val,
            f64_rep.price,
            1e-13,
            &format!("SuoWang Dual.val vs f64 at delta1=delta2=0 ({option_type:?})"),
        );
    }
}

#[test]
fn quanto_barrier_uses_only_simultaneous_equity_and_fx_variance() {
    type D = Dual2<1>;
    let c = D::from_value;
    let start = Date::from_ymd(2025, 1, 2).unwrap();
    let mid = start.add_days(180);
    let expiry = start.add_days(360);
    let payment = expiry.add_days(10);
    let discount = |r: f64| {
        EquityDiscountCurve::from_log_discounts(
            start,
            DayCounter::Act360,
            vec![(payment, c(-r * 370. / 360.))],
        )
        .unwrap()
    };
    let variance = |a, b| {
        EquityVarianceCurve::new(
            start,
            DayCounter::Act360,
            vec![(mid, c(a)), (expiry, c(a + b))],
        )
        .unwrap()
    };
    let opt = DatedQuantoBarrierOption::new(
        OptionType::Call,
        BarrierType::DownIn,
        c(100.),
        c(90.),
        c(2.),
        c(1.25),
        QuantoFxQuote::DomesticPerForeign,
        c(4.),
        expiry,
        payment,
    )
    .unwrap();
    for (first, second, expected) in [(0., 0.04, 0.), (0.01, 0.03, 0.02)] {
        for (quote, sign) in [
            (QuantoFxQuote::DomesticPerForeign, 1.),
            (QuantoFxQuote::ForeignPerDomestic, -1.),
        ] {
            let rho = D::variable(0.61, 0);
            let market = DatedQuantoBarrierMarket {
                domestic_risk_free: discount(0.03),
                foreign_risk_free: discount(0.04),
                foreign_carry: discount(0.01),
                equity_variance: variance(0.04, 0.),
                fx_variance: variance(first, second),
                equity_fx_correlation: rho,
                fx_quote: quote,
            };
            // Only the first half year has stock risk. The FX variance
            // after day 180 contributes neither drift nor correlation risk.
            let f = c(100.) * (c(0.03) - rho * (sign * expected)).exp();
            let df = c((-0.03_f64 * 370. / 360.).exp());
            let vanilla = black76_price(f, c(100.), c(0.2), c(1.), df, true);
            let triggered = opt.price(start, c(100.), true, &market).unwrap();
            let ki = opt.price(start, c(100.), false, &market).unwrap();
            let ko = DatedQuantoBarrierOption {
                barrier_type: BarrierType::DownOut,
                ..opt
            }
            .price(start, c(100.), false, &market)
            .unwrap();
            for diff in [triggered - vanilla * 5., ki + ko - (vanilla + df * 2.) * 5.] {
                assert!(diff.all_lanes_finite());
                assert!(diff.val.abs() < 2e-12, "{diff:?}");
                assert!(diff.d1[0].abs() < 2e-12, "{diff:?}");
                assert!(diff.d2[0][0].abs() < 2e-12, "{diff:?}");
            }
            if expected == 0. {
                assert_eq!(ki.d1[0], 0.);
                assert_eq!(ko.d1[0], 0.);
            }
        }
    }
}

#[test]
fn quanto_barrier_integrates_different_day_counts_by_calendar_day() {
    let start = Date::from_ymd(2024, 2, 28).unwrap();
    let expiry = start.add_days(2);
    let flat =
        EquityDiscountCurve::new(start, DayCounter::Act365Fixed, vec![(expiry, 1.)]).unwrap();
    let m = DatedQuantoBarrierMarket {
        domestic_risk_free: flat.clone(),
        foreign_risk_free: flat.clone(),
        foreign_carry: flat,
        equity_variance: EquityVarianceCurve::new(
            start,
            DayCounter::Act365Fixed,
            vec![(expiry, 0.08)],
        )
        .unwrap(),
        fx_variance: EquityVarianceCurve::new(
            start,
            DayCounter::Act365NoLeap,
            vec![(expiry, 0.01)],
        )
        .unwrap(),
        equity_fx_correlation: 1.,
        fx_quote: QuantoFxQuote::DomesticPerForeign,
    };
    let opt = DatedQuantoBarrierOption::new(
        OptionType::Call,
        BarrierType::DownIn,
        100.,
        90.,
        0.,
        1.,
        QuantoFxQuote::DomesticPerForeign,
        1.,
        expiry,
        expiry,
    )
    .unwrap();
    // FX has no variance on February 29, then 0.01. Equity contributes 0.04 on each day.
    let expected = black76_price(
        100. * (-0.02_f64).exp(),
        100.,
        0.08_f64.sqrt(),
        1.,
        1.,
        true,
    );
    assert_close(
        opt.price(start, 100., true, &m).unwrap(),
        expected,
        1e-12,
        "mixed clocks",
    );
}

#[test]
fn single_barrier_binaries_are_homogeneous_and_resolve_small_positive_widths() {
    fn binary(unit: f64, vol: f64, option: OptionType, barrier: BarrierType, asset: bool) -> f64 {
        let v = AnalyticBinaryBarrierEngine
            .price_scalar(&SingleBarrierBinarySpec {
                option_type: option,
                barrier_type: barrier,
                spot: 100. * unit,
                strike: 100. * unit,
                barrier: if matches!(barrier, BarrierType::UpIn | BarrierType::UpOut) {
                    120. * unit
                } else {
                    85. * unit
                },
                rate: 0.,
                div_yield: 0.,
                vol,
                expiry: 1.,
                payoff_type: if asset {
                    BinaryBarrierPayoff::AssetOrNothing
                } else {
                    BinaryBarrierPayoff::CashOrNothing { cash: 1. }
                },
                settlement: BinaryBarrierSettlement::AtExpiry,
            })
            .unwrap();
        if asset { v / unit } else { v }
    }
    for (ki, ko) in [
        (BarrierType::UpIn, BarrierType::UpOut),
        (BarrierType::DownIn, BarrierType::DownOut),
    ] {
        for option in [OptionType::Call, OptionType::Put] {
            for asset in [false, true] {
                for vol in [0.2, 1e-9] {
                    let dt = if asset { 0.5 } else { -0.5 };
                    let direction = if option.is_call() { 1. } else { -1. };
                    let euro =
                        ql_math::norm_cdf(vol * dt * direction) * if asset { 100. } else { 1. };
                    let base = binary(1., vol, option, ko, asset);
                    for unit in [1., 1e-200, 1e200] {
                        let live = binary(unit, vol, option, ko, asset);
                        let hit = binary(unit, vol, option, ki, asset);
                        assert_close(live, base, 1e-11, "surviving binary scaling");
                        assert_close(live + hit, euro, 1e-11, "binary parity");
                    }
                }
            }
        }
    }
}

#[test]
fn immediate_binary_rebate_near_a_wall_integrates_the_first_passage_density() {
    // At zero log drift, evaluate the discounted hitting density on
    // y = |ln(H/S)| / (vol sqrt(t)) by independent 75-digit quadrature.
    for (h, kind, expected) in [
        (100.0000001, BarrierType::UpIn, 0.999_999_996_171_226_7),
        (99.9999999, BarrierType::DownIn, 0.999_999_996_171_226_7),
        (100.00005, BarrierType::UpIn, 0.999_998_085_613_491_6),
    ] {
        let value = AnalyticBinaryBarrierEngine
            .price_scalar(&SingleBarrierBinarySpec {
                option_type: OptionType::Call,
                barrier_type: kind,
                payoff_type: BinaryBarrierPayoff::CashOrNothing { cash: 1. },
                settlement: BinaryBarrierSettlement::AtHit,
                spot: 100.,
                strike: 100.,
                barrier: h,
                rate: -0.04,
                div_yield: -0.06,
                vol: 0.2,
                expiry: 1.,
            })
            .unwrap();
        assert_close(value, expected, 1e-13, "near-wall rebate");
    }
}

#[test]
fn checked_dated_options_reject_nonfinite_settlements_and_restore_the_tape() {
    use ql_ad::TapeVar;
    TapeScope::start_recording();
    let t0 = Date::from_ymd(2025, 1, 2).unwrap();
    let t1 = t0.add_days(365);
    let c = TapeVar::from_f64;
    let r = TapeScope::with_active(|t| t.variable(-1.));
    let m = flat_dated_market(t0, t1, r, c(0.), c(0.2));
    let opt = DatedBarrierOption::new(
        OptionType::Call,
        BarrierType::DownOut,
        c(100.),
        c(80.),
        c(f64::MAX),
        t0,
        t1,
    )
    .unwrap();
    let look = DatedFixedLookbackOption::new(OptionType::Call, c(1.), t0, t1).unwrap();
    let mark = TapeScope::with_active(|t| t.len());
    assert!(opt.price(t0, c(100.), true, &m).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), mark);
    assert!(look.price(t0, c(f64::MAX), None, &m).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), mark);
    TapeScope::stop_recording();
}

#[test]
fn dated_triggered_barriers_and_lookbacks_preserve_log_carry() {
    let t0 = Date::from_ymd(2026, 1, 2).unwrap();
    let expiry = t0.add_days(365);
    let pay = expiry.add_days(10);
    let s = 1e20;
    let m = flat_dated_market(t0, expiry, 0., 0., 1e-160);
    let width = m.variance.variance_increment(t0, expiry).unwrap().sqrt();
    let value = DatedFloatingLookbackOption::new(OptionType::Call, expiry, expiry)
        .unwrap()
        .price(t0, 1e160, None, &m)
        .unwrap();
    assert_close(
        value,
        1e160 * width * (2. / std::f64::consts::PI).sqrt(),
        1e-14,
        "positive subnormal variance",
    );
    for (r, side) in [(1e-20, OptionType::Call), (-1e-16, OptionType::Put)] {
        let m = flat_dated_market(t0, pay, r, 0., 0.);
        let ki = DatedBarrierOption::new(side, BarrierType::DownIn, s, 0.8 * s, 0., expiry, pay)
            .unwrap();
        let double = DatedDoubleBarrierOption::new(
            side,
            DoubleBarrierType::KnockIn,
            s,
            0.8 * s,
            1.2 * s,
            0.,
            expiry,
            pay,
        )
        .unwrap();
        let quote = QuantoFxQuote::DomesticPerForeign;
        let qm = DatedQuantoBarrierMarket {
            domestic_risk_free: m.risk_free.clone(),
            foreign_risk_free: m.risk_free.clone(),
            foreign_carry: m.carry.clone(),
            equity_variance: m.variance.clone(),
            fx_variance: m.variance.clone(),
            equity_fx_correlation: 0.,
            fx_quote: quote,
        };
        let quanto = DatedQuantoBarrierOption::new(
            side,
            BarrierType::DownIn,
            s,
            0.8 * s,
            0.,
            1.,
            quote,
            1.,
            expiry,
            pay,
        )
        .unwrap();
        let fixed = DatedFixedLookbackOption::new(side, s, expiry, pay).unwrap();
        let float = DatedFloatingLookbackOption::new(side, expiry, pay).unwrap();
        let locked = float.with_monitoring_window(None, Some(t0)).unwrap();
        let expected = s * r.exp_m1().abs() * (-r * 375. / 365.).exp();
        for value in [
            ki.price(t0, s, true, &m).unwrap(),
            double.price(t0, s, true, &m).unwrap(),
            quanto.price(t0, s, true, &qm).unwrap(),
            fixed.price(t0, s, None, &m).unwrap(),
            float.price(t0, s, None, &m).unwrap(),
            locked.price(t0, s, None, &m).unwrap(),
        ] {
            assert_close(value / expected, 1., 1e-14, "small deterministic payoff");
        }
    }
}

#[test]
fn double_barrier_resolves_nearly_deterministic_hits_without_squaring_the_drift() {
    let engine = AnalyticDoubleBarrierBinaryEngine::default();
    let c = Dual2::<1>::from_value;
    for vol in [1e-10, 1e-100, 1e-165, 1e-300] {
        for rate in [0.04, 0.3] {
            let value = |settlement| {
                engine
                    .price_scalar(&DoubleBarrierBinarySpec {
                        spot: c(100.),
                        barrier_lo: c(80.),
                        barrier_hi: c(125.),
                        rate: c(rate),
                        div_yield: c(0.),
                        vol: Dual2::variable(vol, 0),
                        expiry: c(1.),
                        settlement,
                        payoff_type: BinaryBarrierPayoff::CashOrNothing { cash: c(1.) },
                    })
                    .unwrap()
            };
            let hit = rate > 0.2;
            let at_expiry = (-rate).exp();
            use DoubleBarrierBinarySettlement::*;
            assert_close(
                value(KnockOutAtExpiry).val,
                if hit { 0. } else { at_expiry },
                1e-15,
                "no touch",
            );
            assert_close(
                value(KnockInAtExpiry).val,
                if hit { at_expiry } else { 0. },
                1e-15,
                "deferred hit",
            );
            // With q=0 a certain upper first passage has cash price S/H,
            // independently of volatility, by the discounted stock martingale.
            let immediate = value(OneTouchAtHit);
            assert!(
                immediate.d1[0].abs() < 1e-14 && immediate.d2[0][0].abs() < 1e-13,
                "{immediate:?}"
            );
            assert_close(
                immediate.val,
                if hit { 0.8 } else { 0. },
                1e-15,
                "immediate hit",
            );
        }
    }
}

#[test]
fn double_barrier_binary_uses_a_stable_series_when_carry_dominates() {
    let binary = AnalyticDoubleBarrierBinaryEngine::default();
    for (r, expected_cash, expected_asset) in [
        (0.03, 0.970_445_533_548_508_3, 100.),
        (0.18, 0.486_990_308_028_513_73, 57.912_800_500_493_36),
    ] {
        let base = DoubleBarrierBinarySpec {
            spot: 100.,
            barrier_lo: 85.,
            barrier_hi: 120.,
            rate: r,
            div_yield: 0.,
            vol: 0.01,
            expiry: 1.,
            settlement: DoubleBarrierBinarySettlement::KnockOutAtExpiry,
            payoff_type: BinaryBarrierPayoff::CashOrNothing { cash: 1. },
        };
        // Integrate the double Brownian-bridge survival probability over
        // the terminal normal (Shevchenko 2014, Eq. 7).
        for (payoff_type, expected, total) in [
            (base.payoff_type, expected_cash, (-r).exp()),
            (BinaryBarrierPayoff::AssetOrNothing, expected_asset, 100.),
        ] {
            let ko = binary
                .price_scalar(&DoubleBarrierBinarySpec {
                    payoff_type,
                    ..base
                })
                .unwrap();
            let ki = binary
                .price_scalar(&DoubleBarrierBinarySpec {
                    payoff_type,
                    settlement: DoubleBarrierBinarySettlement::KnockInAtExpiry,
                    ..base
                })
                .unwrap();
            assert_close(ko, expected, 1e-11, "survival");
            assert_close(ko + ki, total, 1e-12, "binary in + out");
        }
        let first = |settlement| {
            binary
                .price_scalar(&DoubleBarrierBinarySpec { settlement, ..base })
                .unwrap()
        };
        let lower = first(DoubleBarrierBinarySettlement::KikoAtHit);
        let upper = first(DoubleBarrierBinarySettlement::KokiAtHit);
        let touch = first(DoubleBarrierBinarySettlement::OneTouchAtHit);
        assert_close(touch, lower + upper, 1e-14, "first exit partitions");
        // Even at zero drift the lower level is >16 standard deviations
        // away. The upper one-touch is an independent single-wall reference.
        let one = AnalyticBinaryBarrierEngine
            .price_scalar(&SingleBarrierBinarySpec {
                option_type: OptionType::Call,
                barrier_type: BarrierType::UpIn,
                settlement: BinaryBarrierSettlement::AtHit,
                payoff_type: base.payoff_type,
                spot: 100.,
                strike: 100.,
                barrier: 120.,
                rate: r,
                div_yield: 0.,
                vol: 0.01,
                expiry: 1.,
            })
            .unwrap();
        assert_close(touch, one, 1e-12, "wide-corridor first hit");
    }
}

#[test]
fn double_barrier_vanilla_payoffs_respect_scale_and_corridor_limits() {
    for (lo, hi, vol, call, put) in [
        (
            80.,
            120.,
            0.2,
            1.046_578_536_055_664_3,
            1.783_124_857_579_225_8,
        ),
        (97., 102., 0.2, 0., 0.),
        (
            98.,
            102.,
            0.02,
            0.131_228_556_786_377_96,
            0.138_358_761_439_996_84,
        ),
    ] {
        for (option_type, expected) in [(OptionType::Call, call), (OptionType::Put, put)] {
            for unit in [1., 1e200, 1e-200] {
                let value = |barrier_type| {
                    price_double_barrier_option(&DoubleBarrierOptionSpec {
                        option_type,
                        barrier_type,
                        spot: 100. * unit,
                        strike: 100. * unit,
                        barrier_lo: lo * unit,
                        barrier_hi: hi * unit,
                        rate: 0.,
                        div_yield: 0.,
                        vol,
                        expiry: 1.,
                        series_terms: 5,
                    }) / unit
                };
                let ko = value(DoubleBarrierType::KnockOut);
                let ki = value(DoubleBarrierType::KnockIn);
                assert!(ko >= 0. && ki >= 0.);
                assert_close(ko, expected, 2e-11, "conditional bridge integral");
                assert_close(
                    ki + ko,
                    black_scholes_price(100., 100., vol, 1., 0., 0., option_type.is_call()),
                    1e-12,
                    "vanilla parity",
                );
            }
        }
    }
    let tiny = price_double_barrier_option(&DoubleBarrierOptionSpec {
        option_type: OptionType::Call,
        barrier_type: DoubleBarrierType::KnockOut,
        spot: 100.,
        strike: 100.,
        barrier_lo: 80.,
        barrier_hi: 120.,
        rate: 0.,
        div_yield: 0.,
        vol: 1e-18,
        expiry: 1.,
        series_terms: 5,
    });
    assert_close(
        tiny / 1e-18,
        100. / std::f64::consts::TAU.sqrt(),
        1e-12,
        "no-hit small vol limit",
    );
}

#[test]
fn first_passage_binary_is_linear_in_cash_and_consistent_across_corridor_widths() {
    use DoubleBarrierBinarySettlement::*;
    // Independent image sums for lower and upper exits, respectively.
    for (lo, hi, r, q, v, kiko, koki) in [
        (
            80.,
            125.,
            0.05,
            0.02,
            0.20,
            2.423_767_901_357_668_3,
            2.709_854_894_558_875,
        ),
        (
            98.,
            102.,
            0.03,
            0.,
            0.02,
            0.391_405_090_658_474_2,
            8.014_008_705_797_277,
        ),
        // Symmetric driftless log process in a narrow corridor. The
        // probability left inside after one year is below 1e-50.
        (
            100. * (-0.02_f64).exp(),
            100. * (0.02_f64).exp(),
            0.,
            -0.02,
            0.2,
            5.,
            5.,
        ),
    ] {
        for unit in [1., 1e200, 1e-200] {
            for (settlement, expected) in [
                (KikoAtHit, kiko),
                (KokiAtHit, koki),
                (OneTouchAtHit, kiko + koki),
            ] {
                let v = AnalyticDoubleBarrierBinaryEngine::default()
                    .price_scalar(&DoubleBarrierBinarySpec {
                        spot: 100. * unit,
                        barrier_lo: lo * unit,
                        barrier_hi: hi * unit,
                        rate: r,
                        div_yield: q,
                        vol: v,
                        expiry: 1.,
                        payoff_type: BinaryBarrierPayoff::CashOrNothing { cash: 10. * unit },
                        settlement,
                    })
                    .unwrap();
                assert_close(v / unit, expected, 2e-12, "cash homogeneity");
            }
        }
    }
}
mod boundary_resolution {
    use super::*;
    use ql_exotics::{BarrierOptionSpec, price_barrier_option};

    fn thin_strip<T: Real>(
        spot: T,
        strike: f64,
        v: f64,
        option_type: OptionType,
    ) -> DoubleBarrierOptionSpec<T> {
        let c = T::from_f64;
        DoubleBarrierOptionSpec {
            option_type,
            barrier_type: DoubleBarrierType::KnockOut,
            spot,
            strike: c(strike),
            barrier_lo: c(80.),
            barrier_hi: c(120.),
            rate: c(0.04),
            div_yield: c(0.01),
            vol: c(v),
            expiry: c(0.5),
            series_terms: 64,
        }
    }

    #[test]
    fn one_ulp_terminal_strip_retains_its_price_and_barrier_delta() {
        // Integrate the discounted Dirichlet sine series in 110-digit arithmetic.
        for (kind, s, v, price, prob) in [
            (
                OptionType::Call,
                120_f64.next_down(),
                0.22,
                8.169_827_662_771_43e-61,
                5.435_899_271_813_694e-16,
            ),
            (
                OptionType::Call,
                120_f64.next_down(),
                0.9,
                5.742_570_947_897_715e-66,
                6.331_708_703_117_33e-21,
            ),
            (
                OptionType::Put,
                80_f64.next_up(),
                0.08,
                5.577_044_583_171_273e-59,
                3.253_595_705_752_658e-15,
            ),
            (
                OptionType::Put,
                80_f64.next_up(),
                0.38,
                4.424_851_405_326_381e-61,
                1.848_668_001_898_096e-16,
            ),
        ] {
            let d =
                price_double_barrier_option(&thin_strip(Dual2::<1>::variable(s, 0), s, v, kind));
            assert!((d.val / price - 1.).abs() < 1e-12, "{d:?}");
            let wall = if kind.is_call() { 120. } else { 80. };
            assert!((d.d1[0] * (s - wall) / price - 1.).abs() < 1e-12);
            let b = AnalyticDoubleBarrierBinaryEngine::default()
                .price_scalar(&DoubleBarrierBinarySpec {
                    spot: s,
                    barrier_lo: 80.,
                    barrier_hi: 120.,
                    rate: 0.04,
                    div_yield: 0.01,
                    vol: v,
                    expiry: 0.5,
                    payoff_type: BinaryBarrierPayoff::CashOrNothing { cash: 1. },
                    settlement: DoubleBarrierBinarySettlement::KnockOutAtExpiry,
                })
                .unwrap();
            assert!((b / prob - 1.).abs() < 1e-12, "{b} vs {prob}");
            let _guard = TapeScope::guard_with_capacity(8192);
            let input = TapeScope::with_active(|t| t.input(s));
            let out = price_double_barrier_option(&thin_strip(input, s, v, kind));
            let delta = TapeScope::gradient_from(out).gradient(input);
            assert!((delta / d.d1[0] - 1.).abs() < 1e-12);
        }
    }

    #[test]
    fn forward_on_a_rounded_wall_retains_the_log_distance() {
        // Binary64 ln(2) is about 2.319e-17 below the true log distance.
        let rate = std::f64::consts::LN_2;
        for (vol, call, hit) in [
            (1e-17, 0.004_949_018_754_666_384, 0.005_098_124_533_359_697),
            (1e-100, 0.005, 0.),
        ] {
            let b = DoubleBarrierBinarySpec {
                payoff_type: BinaryBarrierPayoff::CashOrNothing { cash: 1. },
                settlement: DoubleBarrierBinarySettlement::OneTouchAtHit,
                spot: 1.,
                barrier_lo: 0.5,
                barrier_hi: 2.,
                rate,
                div_yield: 0.,
                vol,
                expiry: 1.,
            };
            let db = AnalyticDoubleBarrierBinaryEngine::default();
            let x = db.price_scalar(&b).unwrap();
            assert!((x - hit).abs() < 2e-15, "{x} vs {hit}");
            let y = db
                .price_scalar(&DoubleBarrierBinarySpec {
                    settlement: DoubleBarrierBinarySettlement::KnockInAtExpiry,
                    ..b
                })
                .unwrap();
            assert!((y - hit).abs() < 2e-15);
            for (strike, settlement) in [
                (0., BinaryBarrierSettlement::AtHit),
                (0., BinaryBarrierSettlement::AtExpiry),
                (1.99, BinaryBarrierSettlement::AtExpiry),
            ] {
                let x = AnalyticBinaryBarrierEngine
                    .price_scalar(&SingleBarrierBinarySpec {
                        option_type: OptionType::Call,
                        barrier_type: BarrierType::UpIn,
                        payoff_type: b.payoff_type,
                        settlement,
                        spot: 1.,
                        strike,
                        barrier: 2.,
                        rate,
                        div_yield: 0.,
                        vol,
                        expiry: 1.,
                    })
                    .unwrap();
                assert!((x - hit).abs() < 2e-15);
            }
            let x = price_double_barrier_option(&DoubleBarrierOptionSpec {
                option_type: OptionType::Call,
                barrier_type: DoubleBarrierType::KnockOut,
                spot: 1.,
                strike: 1.99,
                barrier_lo: 0.5,
                barrier_hi: 2.,
                rate,
                div_yield: 0.,
                vol,
                expiry: 1.,
                series_terms: 32,
            });
            assert!((x - call).abs() < 2e-15, "{x} vs {call}");
            let y = price_barrier_option(&BarrierOptionSpec {
                option_type: OptionType::Call,
                barrier_type: BarrierType::UpOut,
                spot: 1.,
                strike: 1.99,
                barrier: 2.,
                rebate: 0.,
                rate,
                div_yield: 0.,
                vol,
                expiry: 1.,
                monitoring: MonitoringFrequency::Continuous,
            });
            assert!((y - call).abs() < 2e-15, "{y} vs {call}");
        }
    }
}
#[test]
fn suo_wang_image_intervals_keep_their_scale_and_terminal_extents() {
    let engine = SuoWangDoubleBarrierEngine::new(32);
    // Integrate the conditional bridge survival (Doob's wedge series)
    // over the terminal price restricted to each paying interval.
    for (delta1, delta2, call, put) in [
        (0., 0., 0.208_492_684_663_948_37, 0.215_051_265_240_563_7),
        (-0.01, 0.015, 0.310_368_688_751_29, 0.286_957_281_859_159_9),
    ] {
        for unit in [1., 1e200, 1e-200] {
            for (option_type, expected) in [(OptionType::Call, call), (OptionType::Put, put)] {
                let s = SuoWangDoubleBarrierSpec {
                    option_type,
                    barrier_type: DoubleBarrierType::KnockOut,
                    spot: 100. * unit,
                    strike: 98. * unit,
                    barrier_lo: 85. * unit,
                    barrier_hi: 112. * unit,
                    delta1,
                    delta2,
                    rebate: 0.,
                    rate: 0.04,
                    div_yield: 0.,
                    vol: 0.2,
                    expiry: 1.,
                };
                let x = engine.evaluate(&s).unwrap();
                assert!((x.barrier_out / unit - expected).abs() < 2e-12);
                assert!(((x.barrier_out + x.barrier_in - x.vanilla) / unit).abs() < 2e-12);
                let strike = if option_type.is_call() { 120. } else { 80. } * unit;
                assert_eq!(
                    engine
                        .price(&SuoWangDoubleBarrierSpec { strike, ..s })
                        .unwrap(),
                    0.
                );
            }
        }
    }
}

#[test]
fn adjacent_fractional_lookback_multipliers_preserve_the_strike_shift() {
    let d0 = Date::from_ymd(2025, 5, 15).unwrap();
    let d = d0.add_days(365);
    let market = flat_dated_market(d0, d, 0., 0., 1e-20);
    for (side, lambda) in [
        (OptionType::Call, 1_f64.next_up()),
        (OptionType::Put, 1_f64.next_down()),
    ] {
        let vanilla = DatedFloatingLookbackOption::new(side, d, d).unwrap();
        let base = vanilla.price(d0, 1., None, &market).unwrap();
        assert!((base / 1e-20 - (2. / std::f64::consts::PI).sqrt()).abs() < 2e-14);
        let option = vanilla.with_lambda(lambda).unwrap();
        assert_eq!(option.price(d0, 1., None, &market).unwrap(), 0.);
        let discrete = option.with_monitoring(MonitoringFrequency::Discrete { observations: 52 });
        assert!(discrete.price(d0, 1., None, &market).is_err());
    }
}
