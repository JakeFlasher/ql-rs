use ql_ad::{Dual, Dual2, Real, TapeScope};
use ql_curves::{
    CalibratedCurveSystem, Compounding, DiscountCurve, FixingPolicy, FlatForwardCurve,
    IndexFixings, RateIndex, SingleCurveHelper, YieldTermStructure,
    bootstrap_piecewise_curve_helpers,
};
use ql_instruments::{
    DatedArithmeticAverageOis, DatedArithmeticAverageOisTerms, DatedArithmeticOisRateHelper,
    DatedBasisSwapError, DatedIborBasisSwapRateHelper, DatedMultipleResetsSwapRateHelper,
    DatedOisError, DatedOisRateHelper, DatedOisSwap, DatedOisTerms,
    DatedOvernightBasisSwapRateHelper, DatedOvernightIborBasisSwapRateHelper,
    DatedOvernightIndexedFundingRateHelper, FundingPillarChoice, IborBasisTarget,
    IborCouponConvention, IborCouponForecast, IndexMarket, KatsumiTakadaConvexity, OisMaturity,
    OisPayment, OisSwapBuilder, OisValuationDates, OvernightAveraging, OvernightBasisTarget,
    OvernightConvention, OvernightIborBasisTarget, SubPeriodMethod, SwapPayment, SwapType,
    SwapValuationDates,
};
use ql_time::{
    BitsetCalendar,
    BusinessDayConvention::{Following, ModifiedFollowing},
    Date,
    DateGenerationRule::{Backward, Zero},
    DayCounter, Frequency, Period, ScheduleBuilder,
};
use std::sync::Arc;

fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).unwrap()
}

fn close(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "got {actual:.16}, expected {expected:.16} (diff {:.3e} > tol {tol:.3e})",
        (actual - expected).abs()
    );
}

fn verify_helper_second_order_quote_hessian(
    ref_date: Date,
    base_quotes: &[f64],
    build_sys: impl Fn(&[f64]) -> CalibratedCurveSystem,
    query_t: f64,
) {
    let sys = build_sys(base_quotes);
    let times = sys.curves[0].times.clone();
    let pricer = |nodes: &[ql_ad::TapeVar<f64>]| {
        let c = DiscountCurve::new(ref_date, times.clone(), nodes.to_vec());
        c.discount_factor(query_t) * 1_000_000.0
    };
    let (v0, dv01, gamma) = sys.try_value_par_dv01_and_gamma(pricer).unwrap();
    let eval = |q: &[f64]| build_sys(q).curves[0].discount_factor(query_t) * 1_000_000.0;
    let h = 1e-4;
    let n = base_quotes.len();
    for i in 0..n {
        let mut qp = base_quotes.to_vec();
        let mut qm = base_quotes.to_vec();
        qp[i] += h;
        qm[i] -= h;
        close(dv01[i], (eval(&qp) - eval(&qm)) / (2.0 * h), 5e-2);
        for j in i..n {
            let fd = if i == j {
                (eval(&qp) + eval(&qm) - 2.0 * v0) / (h * h)
            } else {
                let (mut pp, mut pm, mut mp, mut mm) = (
                    base_quotes.to_vec(),
                    base_quotes.to_vec(),
                    base_quotes.to_vec(),
                    base_quotes.to_vec(),
                );
                pp[i] += h;
                pp[j] += h;
                pm[i] += h;
                pm[j] -= h;
                mp[i] -= h;
                mp[j] += h;
                mm[i] -= h;
                mm[j] -= h;
                (eval(&pp) - eval(&pm) - eval(&mp) + eval(&mm)) / (4.0 * h * h)
            };
            assert!(
                (gamma[(i, j)] - fd).abs() < 2.5,
                "gamma[({i},{j})]: analytic {} vs fd {fd}",
                gamma[(i, j)]
            );
        }
    }
}

#[test]
fn compounded_fixed_dated_ois_and_helper_match_quantlib_156c70e_di_pre_and_all_compounding_modes() {
    let today = d(2026, 1, 5);
    let cal = Arc::new(BitsetCalendar::brazil_settlement());
    let b252 = DayCounter::Business252(cal.clone());
    let cdi = Arc::new(RateIndex::cdi());
    let history = IndexFixings::empty(&cdi);
    let policy = FixingPolicy::default();

    // FlatForward(today, 0.125, b252, Compounded, Annual) <=> continuous rate ln(1.125) on b252
    let fwd = FlatForwardCurve::with_day_counter(today, 1.125_f64.ln(), b252.clone());
    let disc = FlatForwardCurve::with_day_counter(today, 0.11, DayCounter::Act365Fixed);
    let mkt = IndexMarket {
        as_of: today,
        history: &history,
        policy,
        forward: &fwd,
        curve_clock: &b252,
    };
    let dates = OisValuationDates::at(today);

    // 1A: 1-coupon Once (2026-01-05 to 2026-07-06), QuantLib 156c70ecb holdout
    let sch1 = ScheduleBuilder::new(
        today,
        d(2026, 7, 6),
        Period::Frequency(1, Frequency::Once),
        cal.clone(),
    )
    .convention(Following)
    .termination_convention(Following)
    .rule(Zero)
    .try_build()
    .unwrap();
    let one_days = d(2026, 7, 6).days() - today.days();
    let pay0 = OisPayment {
        calendar: &cal,
        convention: Following,
        lag_business_days: 0,
    };
    let ois1 = DatedOisSwap::from_schedules_with_compounding(
        &sch1,
        &sch1,
        DatedOisTerms {
            side: SwapType::Payer,
            notional: 1_000_000.0,
            index: cdi.clone(),
            fixed_tenor: Period::Days(one_days),
            overnight_tenor: Period::Days(one_days),
            fixed_clock: b252.clone(),
            overnight_clock: b252.clone(),
            fixed_payment: pay0,
            overnight_payment: pay0,
            overnight_convention: OvernightConvention::default(),
        },
        Compounding::Compounded(Frequency::Annual),
    )
    .unwrap();
    let v1 = ois1
        .price(
            &mkt,
            &disc,
            &DayCounter::Act365Fixed,
            dates,
            0.1375,
            1.0,
            0.0,
        )
        .unwrap();
    close(v1.fixed_leg_npv, -61_953.467_608_745_86, 1e-8);
    close(v1.overnight_leg_npv, 56_484.470_037_533_42, 1e-8);
    close(v1.npv, -5_468.997_571_212_443, 1e-8);
    close(v1.fair_fixed_rate.unwrap(), 0.125, 1e-13);
    let imp1 = ois1
        .implied_fixed_rate(&disc, &DayCounter::Act365Fixed, dates, -50_000.0)
        .unwrap();
    close(imp1, 0.110_269_923_126_922_4, 1e-13);
    close(
        ois1.implied_fixed_rate(&disc, &DayCounter::Act365Fixed, dates, v1.fixed_leg_npv)
            .unwrap(),
        0.1375,
        1e-14,
    );

    // 1B: 3-year Annual multi-coupon OIS with lag=2, spread=15bp across Compounded(Annual),
    // Compounded(Semiannual), and Continuous (QuantLib 156c70ecb holdouts)
    let pay2 = OisPayment {
        calendar: &cal,
        convention: Following,
        lag_business_days: 2,
    };
    for (comp, exp_fix, exp_on, exp_npv, exp_fair, exp_imp) in [
        (
            Compounding::Compounded(Frequency::Annual),
            -282_596.944_900_519,
            302_947.442_534_969_3,
            20_350.497_634_450_26,
            0.126_501_407_463_595_6,
            0.125_270_083_672_895_9,
        ),
        (
            Compounding::Compounded(Frequency::Semiannual),
            -290_929.840_033_621,
            302_947.442_534_969_3,
            12_017.602_501_348_3,
            0.122_735_412_116_729_9,
            0.121_574_965_607_292,
        ),
        (
            Compounding::Continuous,
            -299_937.829_336_914_7,
            302_947.442_534_969_3,
            3_009.613_198_054_605,
            0.119_116_730_302_249_5,
            0.118_023_081_219_049_3,
        ),
    ] {
        let mut builder = OisSwapBuilder::new(
            today,
            *b"BRL",
            OisMaturity::Tenor(Period::Years(3)),
            cal.clone(),
        )
        .with_fixed_compounding(comp);
        builder.effective_date = Some(today);
        builder.fixed.convention = Following;
        builder.fixed.termination_convention = Following;
        builder.overnight.convention = Following;
        builder.overnight.termination_convention = Following;
        builder.maturity_end_of_month = Some(false);
        let built = builder
            .build(DatedOisTerms {
                side: SwapType::Payer,
                notional: 1_000_000.0,
                index: cdi.clone(),
                fixed_tenor: Period::Years(1),
                overnight_tenor: Period::Years(1),
                fixed_clock: b252.clone(),
                overnight_clock: b252.clone(),
                fixed_payment: pay2,
                overnight_payment: pay2,
                overnight_convention: OvernightConvention::default(),
            })
            .unwrap();
        assert_eq!(built.swap.fixed_compounding(), comp);
        let val = built
            .swap
            .price(
                &mkt,
                &disc,
                &DayCounter::Act365Fixed,
                dates,
                0.118,
                1.0,
                0.0015,
            )
            .unwrap();
        close(val.fixed_leg_npv, exp_fix, 1e-7);
        close(val.overnight_leg_npv, exp_on, 1e-7);
        close(val.npv, exp_npv, 1e-7);
        close(val.fair_fixed_rate.unwrap(), exp_fair, 1e-13);
        close(
            built
                .swap
                .implied_fixed_rate(&disc, &DayCounter::Act365Fixed, dates, -300_000.0)
                .unwrap(),
            exp_imp,
            1e-13,
        );
        // Repricing at fair_fixed_rate gives exact zero NPV
        let at_fair = built
            .swap
            .price(
                &mkt,
                &disc,
                &DayCounter::Act365Fixed,
                dates,
                val.fair_fixed_rate.unwrap(),
                1.0,
                0.0015,
            )
            .unwrap();
        close(at_fair.npv, 0.0, 1e-8);
    }

    // Hybrid conventions SimpleThenCompounded and CompoundedThenSimple + daily_spread par_spread
    for hybrid in [
        Compounding::SimpleThenCompounded(Frequency::Semiannual),
        Compounding::CompoundedThenSimple(Frequency::Semiannual),
    ] {
        let sch_semi = ScheduleBuilder::new(today, d(2027, 7, 5), Period::Months(6), cal.clone())
            .convention(Following)
            .termination_convention(Following)
            .rule(Backward)
            .try_build()
            .unwrap();
        let swap = DatedOisSwap::from_schedules_with_compounding(
            &sch_semi,
            &sch_semi,
            DatedOisTerms {
                side: SwapType::Receiver,
                notional: 1_000_000.0,
                index: cdi.clone(),
                fixed_tenor: Period::Months(6),
                overnight_tenor: Period::Months(6),
                fixed_clock: b252.clone(),
                overnight_clock: b252.clone(),
                fixed_payment: pay0,
                overnight_payment: pay0,
                overnight_convention: OvernightConvention {
                    daily_spread: true,
                    ..Default::default()
                },
            },
            hybrid,
        )
        .unwrap();
        let v = swap
            .price(
                &mkt,
                &disc,
                &DayCounter::Act365Fixed,
                dates,
                0.122,
                1.0,
                0.0,
            )
            .unwrap();
        let fair = v.fair_fixed_rate.unwrap();
        let v_par = swap
            .price(&mkt, &disc, &DayCounter::Act365Fixed, dates, fair, 1.0, 0.0)
            .unwrap();
        close(v_par.npv, 0.0, 1e-8);
        close(
            swap.implied_fixed_rate(&disc, &DayCounter::Act365Fixed, dates, v.fixed_leg_npv)
                .unwrap(),
            0.122,
            1e-13,
        );
        let par_daily_sp = swap
            .par_spread(&mkt, &disc, &DayCounter::Act365Fixed, dates, 0.128, 1.0)
            .unwrap();
        let v_sp = swap
            .price(
                &mkt,
                &disc,
                &DayCounter::Act365Fixed,
                dates,
                0.128,
                1.0,
                par_daily_sp,
            )
            .unwrap();
        close(v_sp.npv, 0.0, 1e-7);

        // Verify Dual2 second-order jet on multi-coupon Fair Fixed Rate vs finite differences
        let r0 = 0.11;
        let disc_jet = FlatForwardCurve::with_day_counter(
            today,
            Dual2::<1>::variable(r0, 0),
            DayCounter::Act365Fixed,
        );
        let fwd_frozen = FlatForwardCurve::with_day_counter(
            today,
            Dual2::<1>::from_f64(1.125_f64.ln()),
            b252.clone(),
        );
        let mkt_jet = IndexMarket {
            as_of: today,
            history: &history,
            policy,
            forward: &fwd_frozen,
            curve_clock: &b252,
        };
        let fair_jet = swap
            .price(
                &mkt_jet,
                &disc_jet,
                &DayCounter::Act365Fixed,
                dates,
                Dual2::zero(),
                Dual2::one(),
                Dual2::zero(),
            )
            .unwrap()
            .fair_fixed_rate
            .unwrap();
        let eval_fair = |dr: f64| {
            let dc = FlatForwardCurve::with_day_counter(today, r0 + dr, DayCounter::Act365Fixed);
            swap.price(&mkt, &dc, &DayCounter::Act365Fixed, dates, 0.0, 1.0, 0.0)
                .unwrap()
                .fair_fixed_rate
                .unwrap()
        };
        let eps = 1e-5;
        close(
            fair_jet.d1[0],
            (eval_fair(eps) - eval_fair(-eps)) / (2.0 * eps),
            1e-9,
        );
        close(
            fair_jet.d2[0][0],
            (eval_fair(eps) + eval_fair(-eps) - 2.0 * fair_jet.val) / (eps * eps),
            1e-6,
        );
    }

    // 1C: DatedOisRateHelper bootstrap with Compounded(Annual) (Once and Annual) vs QuantLib 156c70ecb
    let di_tenors = [
        Period::Months(6),
        Period::Years(1),
        Period::Years(2),
        Period::Years(3),
    ];
    let di_quotes = [0.115, 0.121, 0.126, 0.129];
    for (freq, exp_dfs, exp_500d) in [
        (
            Frequency::Once,
            [
                0.947_845_960_733_538_8,
                0.893_274_487_456_581_2,
                0.789_835_721_092_966_2,
                0.696_903_734_674_585_3,
            ],
            0.853_525_367_380_298_8,
        ),
        (
            Frequency::Annual,
            [
                0.947_845_960_733_538_8,
                0.893_274_487_456_581_2,
                0.789_402_664_154_4,
                0.695_769_825_147_106_7,
            ],
            0.853_352_250_025_801_5,
        ),
    ] {
        let build_helpers = |qs: &[f64]| -> Vec<DatedOisRateHelper> {
            di_tenors
                .iter()
                .zip(qs)
                .map(|(&tenor, &q)| {
                    let mut b =
                        OisSwapBuilder::new(today, *b"BRL", OisMaturity::Tenor(tenor), cal.clone())
                            .with_fixed_compounding(Compounding::Compounded(Frequency::Annual));
                    b.settlement_days = Some(0);
                    b.fixed.convention = Following;
                    b.fixed.termination_convention = Following;
                    b.overnight.convention = Following;
                    b.overnight.termination_convention = Following;
                    b.maturity_end_of_month = Some(false);
                    let leg_tenor = Period::Frequency(1, freq);
                    let built = b
                        .build(DatedOisTerms {
                            side: SwapType::Payer,
                            notional: 100.0,
                            index: cdi.clone(),
                            fixed_tenor: leg_tenor,
                            overnight_tenor: leg_tenor,
                            fixed_clock: b252.clone(),
                            overnight_clock: b252.clone(),
                            fixed_payment: pay0,
                            overnight_payment: pay0,
                            overnight_convention: OvernightConvention::default(),
                        })
                        .unwrap();
                    DatedOisRateHelper::try_new(
                        built.swap,
                        today,
                        history.clone(),
                        policy,
                        DayCounter::Act365Fixed,
                        0.0,
                        q,
                    )
                    .unwrap()
                })
                .collect()
        };
        let hs = build_helpers(&di_quotes);
        let refs = hs
            .iter()
            .map(|h| h as &dyn SingleCurveHelper)
            .collect::<Vec<_>>();
        let curve = bootstrap_piecewise_curve_helpers(today, &refs).unwrap();
        let exp_pillars = [d(2026, 7, 6), d(2027, 1, 5), d(2028, 1, 5), d(2029, 1, 5)];
        for i in 0..4 {
            assert_eq!(hs[i].latest_relevant_date(), exp_pillars[i]);
            close(curve.discounts[i], exp_dfs[i], 2e-11);
            close(hs[i].implied_quote(&curve).unwrap(), di_quotes[i], 2e-12);
        }
        close(curve.discount_factor(500.0 / 365.0), exp_500d, 2e-11);

        if freq == Frequency::Annual {
            verify_helper_second_order_quote_hessian(
                today,
                &di_quotes,
                |qs| {
                    let h = build_helpers(qs);
                    let r = h
                        .iter()
                        .map(|x| x as &dyn SingleCurveHelper)
                        .collect::<Vec<_>>();
                    CalibratedCurveSystem::from_single_curve_helpers(today, &r).unwrap()
                },
                500.0 / 365.0,
            );
        }
    }

    // Invalid compounding frequency rejected
    assert_eq!(
        ois1.clone()
            .with_fixed_compounding(Compounding::Compounded(Frequency::Once)),
        Err(DatedOisError::InvalidTerms)
    );
}

#[test]
fn daily_basis_and_ibor_substitute_share_cash_and_par_spreads_at_settlement() {
    use ql_instruments::{
        DatedOvernightBasisSwap, DatedOvernightBasisSwapTerms, DatedOvernightIborBasisSwap,
        DatedOvernightIborBasisSwapTerms,
    };
    let start = d(2025, 1, 7);
    let end = d(2025, 1, 9);
    let cal = Arc::new(BitsetCalendar::target());
    let tenor = Period::Days(2);
    let schedule = ScheduleBuilder::new(start, end, tenor, cal.clone())
        .try_build()
        .unwrap();
    let payment = SwapPayment {
        calendar: &cal,
        convention: Following,
        lag_business_days: 0,
    };
    let dc = DayCounter::Act360;
    let on = Arc::new(RateIndex::estr());
    let ibor = Arc::new(RateIndex::euribor(Period::Months(3)).unwrap());
    let daily = OvernightConvention {
        daily_spread: true,
        ..Default::default()
    };
    let mixed = DatedOvernightIborBasisSwap::from_schedules(
        &schedule,
        &schedule,
        DatedOvernightIborBasisSwapTerms {
            side: SwapType::Payer,
            notional: 360.,
            overnight_index: on.clone(),
            ibor_index: ibor.clone(),
            overnight_tenor: tenor,
            ibor_tenor: tenor,
            overnight_clock: dc.clone(),
            ibor_clock: dc.clone(),
            overnight_payment: payment,
            ibor_payment: payment,
            overnight_convention: daily,
            ibor_convention: Default::default(),
        },
    )
    .unwrap();
    let pair = DatedOvernightBasisSwap::from_schedules(
        &schedule,
        &schedule,
        DatedOvernightBasisSwapTerms {
            side: SwapType::Receiver,
            notional: 360.,
            base_index: on.clone(),
            other_index: on.clone(),
            base_tenor: tenor,
            other_tenor: tenor,
            base_clock: dc.clone(),
            other_clock: dc.clone(),
            base_payment: payment,
            other_payment: payment,
            base_convention: daily,
            other_convention: OvernightConvention {
                averaging: OvernightAveraging::Arithmetic,
                ..Default::default()
            },
        },
    )
    .unwrap();
    let index = IndexFixings::try_new(&on, vec![(start, 0.03), (start.add_days(1), 0.07)]).unwrap();
    let term =
        IndexFixings::try_new(&ibor, vec![(mixed.ibor_leg()[0].fixing_date(), 0.05)]).unwrap();
    let flat = FlatForwardCurve::new(end, 0.04);
    let market = IndexMarket {
        as_of: end,
        history: &index,
        policy: FixingPolicy::default(),
        forward: &flat,
        curve_clock: &dc,
    };
    let term_market = IndexMarket {
        history: &term,
        ..market
    };
    let dates = SwapValuationDates {
        include_settlement_payments: true,
        ..SwapValuationDates::at(end)
    };
    let price = |s, u| {
        mixed
            .price_full(&market, &term_market, &flat, &dc, dates, 1.2, s, -0.8, u)
            .unwrap()
    };
    let (a, b) = (0.005, -0.002);
    let v = price(a, b);
    let w = pair
        .price_full(&market, &market, &flat, &dc, dates, 1.2, a, -0.8, b)
        .unwrap();
    let expected_daily = 1.2 * (0.03 + a + 0.07 + a + (0.03 + a) * (0.07 + a) / 360.);
    close(v.overnight_leg_npv, -expected_daily, 1e-14);
    close(v.ibor_leg_npv, (-0.8 * 0.05 + b) * 2., 1e-14);
    close(v.npv, -w.npv, 1e-14);
    close(
        v.fair_overnight_spread.unwrap(),
        w.fair_base_spread.unwrap(),
        1e-14,
    );
    close(
        v.fair_ibor_spread.unwrap(),
        w.fair_other_spread.unwrap(),
        1e-14,
    );
    close(price(w.fair_base_spread.unwrap(), b).npv, 0., 1e-13);
    close(price(a, w.fair_other_spread.unwrap()).npv, 0., 1e-13);
    let expired = pair
        .price(
            &market,
            &market,
            &flat,
            &dc,
            SwapValuationDates::at(end),
            a,
            b,
        )
        .unwrap();
    assert_eq!(
        (
            expired.npv,
            expired.fair_base_spread,
            expired.fair_other_spread
        ),
        (0., None, None)
    );
}

#[test]
fn ibor_ibor_basis_swap_and_helper_match_quantlib_156c70e_and_all_three_targets() {
    let today = d(2024, 6, 18);
    let cal = Arc::new(BitsetCalendar::us_government_bond());
    let idx3m = Arc::new(RateIndex::usd_libor(Period::Months(3)).unwrap());
    let idx6m = Arc::new(RateIndex::usd_libor(Period::Months(6)).unwrap());
    let h3 = IndexFixings::empty(&idx3m);
    let h6 = IndexFixings::empty(&idx6m);
    let known_fwd: Arc<dyn YieldTermStructure<f64>> = Arc::new(FlatForwardCurve::new(today, 0.045));
    let disc: Arc<dyn YieldTermStructure<f64>> = Arc::new(FlatForwardCurve::new(today, 0.035));

    let tenors = [
        Period::Years(1),
        Period::Years(2),
        Period::Years(3),
        Period::Years(5),
    ];
    let quotes = [0.0010, 0.0014, 0.0017, 0.0021];
    let exp_pillars = [
        d(2025, 6, 25),
        d(2026, 6, 24),
        d(2027, 6, 23),
        d(2029, 6, 25),
    ];

    for (boot_base, exp_dfs) in [
        (
            true,
            [
                0.956_093_310_305_671_9,
                0.915_751_611_891_769_2,
                0.877_564_662_971_288_8,
                0.806_109_906_206_234_8,
            ],
        ),
        (
            false,
            [
                0.954_259_836_606_611_7,
                0.910_784_351_339_863_4,
                0.868_845_014_715_967_5,
                0.789_498_657_651_294_1,
            ],
        ),
    ] {
        let build = |qs: &[f64]| -> Vec<DatedIborBasisSwapRateHelper> {
            tenors
                .iter()
                .zip(qs)
                .map(|(&tenor, &q)| {
                    let target = if boot_base {
                        IborBasisTarget::BaseLeg {
                            other_forward: known_fwd.clone(),
                            other_clock: DayCounter::Act365Fixed,
                            discount: disc.clone(),
                            discount_clock: DayCounter::Act365Fixed,
                        }
                    } else {
                        IborBasisTarget::OtherLeg {
                            base_forward: known_fwd.clone(),
                            base_clock: DayCounter::Act365Fixed,
                            discount: disc.clone(),
                            discount_clock: DayCounter::Act365Fixed,
                        }
                    };
                    DatedIborBasisSwapRateHelper::from_tenor(
                        today,
                        q,
                        tenor,
                        2,
                        cal.clone(),
                        Following,
                        false,
                        idx3m.clone(),
                        idx6m.clone(),
                        h3.clone(),
                        h6.clone(),
                        FixingPolicy::default(),
                        target,
                        DayCounter::Act365Fixed,
                        IborCouponConvention {
                            forecast: IborCouponForecast::AtPar,
                            ..Default::default()
                        },
                        Backward,
                        2,
                    )
                    .unwrap()
                })
                .collect()
        };
        let hs = build(&quotes);
        let refs = hs
            .iter()
            .map(|h| h as &dyn SingleCurveHelper)
            .collect::<Vec<_>>();
        let curve = bootstrap_piecewise_curve_helpers(today, &refs).unwrap();
        for i in 0..4 {
            assert_eq!(hs[i].pillar_date(), exp_pillars[i]);
            close(curve.discounts[i], exp_dfs[i], 2e-11);
            close(hs[i].implied_quote(&curve).unwrap(), quotes[i], 1e-12);
        }

        if boot_base {
            verify_helper_second_order_quote_hessian(
                today,
                &quotes,
                |qs| {
                    let h = build(qs);
                    let r = h
                        .iter()
                        .map(|x| x as &dyn SingleCurveHelper)
                        .collect::<Vec<_>>();
                    CalibratedCurveSystem::from_single_curve_helpers(today, &r).unwrap()
                },
                2.4,
            );
        }
    }

    // Third target: DiscountCurve calibration when base & other forward curves have different slopes
    let base_fwd: Arc<dyn YieldTermStructure<f64>> = Arc::new(DiscountCurve::new(
        today,
        vec![1.0, 2.0, 3.0],
        vec![0.965, 0.918, 0.865],
    ));
    let other_fwd: Arc<dyn YieldTermStructure<f64>> = Arc::new(DiscountCurve::new(
        today,
        vec![1.0, 2.0, 3.0],
        vec![0.961, 0.912, 0.858],
    ));
    let true_disc = DiscountCurve::new(today, vec![1.01, 2.01], vec![0.97, 0.91]);
    let disc_helpers = [Period::Years(1), Period::Years(2)]
        .into_iter()
        .map(|tenor| {
            let target = IborBasisTarget::DiscountCurve {
                base_forward: base_fwd.clone(),
                base_clock: DayCounter::Act365Fixed,
                other_forward: other_fwd.clone(),
                other_clock: DayCounter::Act365Fixed,
            };
            let probe = DatedIborBasisSwapRateHelper::from_tenor(
                today,
                0.0,
                tenor,
                2,
                cal.clone(),
                Following,
                false,
                idx3m.clone(),
                idx6m.clone(),
                h3.clone(),
                h6.clone(),
                FixingPolicy::default(),
                target,
                DayCounter::Act365Fixed,
                IborCouponConvention::default(),
                Backward,
                2,
            )
            .unwrap();
            let q = probe.implied_quote(&true_disc).unwrap();
            probe.with_quote(q).unwrap()
        })
        .collect::<Vec<_>>();
    // On a 2Y swap (where 1Y DF is fixed by a short deposit/swap), the 2Y discount factor is identified
    let h_2y = &disc_helpers[1];
    let dual_disc = DiscountCurve::new(
        today,
        vec![1.01, h_2y.pillar_time(today)],
        vec![
            Dual::from_value(0.97),
            Dual {
                val: 0.91,
                d: [1.0],
            },
        ],
    );
    let r_dual = h_2y.residual_curve_dual(&dual_disc);
    assert!(r_dual.d[0].abs() > 1e-6);

    // Reverse-mode ArenaTape check on DatedIborBasisSwap::price (clearing stopped tape before drop!)
    let guard = TapeScope::guard();
    let (r_var, r_other, r_disc) =
        TapeScope::with_active(|t| (t.variable(0.045), t.variable(0.048), t.variable(0.035)));
    let fwd_t = FlatForwardCurve::new(today, r_var);
    let fwd_o = FlatForwardCurve::new(today, r_other);
    let disc_t = FlatForwardCurve::new(today, r_disc);
    let m3 = IndexMarket {
        as_of: today,
        history: &h3,
        policy: FixingPolicy::default(),
        forward: &fwd_t,
        curve_clock: &DayCounter::Act365Fixed,
    };
    let m6 = IndexMarket {
        as_of: today,
        history: &h6,
        policy: FixingPolicy::default(),
        forward: &fwd_o,
        curve_clock: &DayCounter::Act365Fixed,
    };
    let val_ad = disc_helpers[1]
        .swap()
        .price(
            &m3,
            &m6,
            &disc_t,
            &DayCounter::Act365Fixed,
            SwapValuationDates::at(today),
            ql_ad::TapeVar::from_f64(0.001),
            ql_ad::TapeVar::zero(),
        )
        .unwrap();
    let mut tape = guard.stop().unwrap();
    let grads = tape.gradient_from(val_ad.npv);
    assert!(grads.gradient(r_var).abs() > 1.0);
    tape.clear();
}

#[test]
fn overnight_ibor_and_overnight_overnight_basis_helpers_match_quantlib_156c70e() {
    let today = d(2024, 6, 18);
    let cal = Arc::new(BitsetCalendar::us_government_bond());
    let sofr = Arc::new(RateIndex::sofr());
    let fed_funds = Arc::new(RateIndex::fed_funds());
    let libor6m = Arc::new(RateIndex::usd_libor(Period::Months(6)).unwrap());
    let h_sofr = IndexFixings::empty(&sofr);
    let h_ff = IndexFixings::empty(&fed_funds);
    let h_libor = IndexFixings::empty(&libor6m);

    let tenors = [
        Period::Years(1),
        Period::Years(2),
        Period::Years(3),
        Period::Years(5),
    ];
    let exp_pillars = [
        d(2025, 6, 25),
        d(2026, 6, 24),
        d(2027, 6, 23),
        d(2029, 6, 25),
    ];

    // 3: OvernightIborBasisSwapRateHelper across all 4 (bootBase, extDisc) combinations
    let known_fwd: Arc<dyn YieldTermStructure<f64>> = Arc::new(FlatForwardCurve::new(today, 0.042));
    let ext_disc: Arc<dyn YieldTermStructure<f64>> = Arc::new(FlatForwardCurve::new(today, 0.036));
    let oi_quotes = [0.0011, 0.0015, 0.0018, 0.0022];

    for (boot_base, use_ext_disc, exp_dfs) in [
        (
            false,
            false,
            [
                0.957_032_346_808_622_8,
                0.916_027_386_487_737_5,
                0.876_327_790_939_911_6,
                0.800_850_644_547_615_2,
            ],
        ),
        (
            false,
            true,
            [
                0.957_032_346_481_456_7,
                0.916_030_333_983_573_9,
                0.876_337_409_157_551_1,
                0.800_882_125_884_958_2,
            ],
        ),
        (
            true,
            false,
            [
                0.959_164_908_702_872_7,
                0.921_575_284_531_830_6,
                0.885_913_708_608_947_2,
                0.818_919_890_584_859_4,
            ],
        ),
        (
            true,
            true,
            [
                0.959_164_908_924_210_5,
                0.921_573_631_076_587_2,
                0.885_908_810_081_561_7,
                0.818_905_842_070_191_3,
            ],
        ),
    ] {
        let build = |qs: &[f64]| -> Vec<DatedOvernightIborBasisSwapRateHelper> {
            tenors
                .iter()
                .zip(qs)
                .map(|(&tenor, &q)| {
                    let target = if boot_base {
                        OvernightIborBasisTarget::OvernightLeg {
                            ibor_forward: known_fwd.clone(),
                            ibor_clock: DayCounter::Act365Fixed,
                        }
                    } else {
                        OvernightIborBasisTarget::IborLeg {
                            overnight_forward: known_fwd.clone(),
                            overnight_clock: DayCounter::Act365Fixed,
                        }
                    };
                    let h = DatedOvernightIborBasisSwapRateHelper::from_tenor(
                        today,
                        q,
                        tenor,
                        2,
                        cal.clone(),
                        Following,
                        false,
                        sofr.clone(),
                        libor6m.clone(),
                        h_sofr.clone(),
                        h_libor.clone(),
                        FixingPolicy::default(),
                        target,
                        DayCounter::Act365Fixed,
                        2,
                        None,
                        OvernightAveraging::Compounded,
                        IborCouponConvention {
                            forecast: IborCouponForecast::AtPar,
                            ..Default::default()
                        },
                        Backward,
                        false,
                    )
                    .unwrap();
                    if use_ext_disc {
                        h.with_discount_curve(ext_disc.clone(), DayCounter::Act365Fixed)
                            .unwrap()
                    } else {
                        h
                    }
                })
                .collect()
        };
        let hs = build(&oi_quotes);
        let refs = hs
            .iter()
            .map(|h| h as &dyn SingleCurveHelper)
            .collect::<Vec<_>>();
        let curve = bootstrap_piecewise_curve_helpers(today, &refs).unwrap();
        for i in 0..4 {
            assert_eq!(hs[i].pillar_date(), exp_pillars[i]);
            close(curve.discounts[i], exp_dfs[i], 2e-11);
            close(hs[i].implied_quote(&curve).unwrap(), oi_quotes[i], 1e-12);
        }

        if !boot_base && !use_ext_disc {
            verify_helper_second_order_quote_hessian(
                today,
                &oi_quotes,
                |qs| {
                    let h = build(qs);
                    let r = h
                        .iter()
                        .map(|x| x as &dyn SingleCurveHelper)
                        .collect::<Vec<_>>();
                    CalibratedCurveSystem::from_single_curve_helpers(today, &r).unwrap()
                },
                2.5,
            );
        }
    }

    // 4: OvernightOvernightBasisSwapRateHelper (Arithmetic FedFunds vs Compounded SOFR)
    let oo_fwd: Arc<dyn YieldTermStructure<f64>> = Arc::new(FlatForwardCurve::new(today, 0.048));
    let oo_disc: Arc<dyn YieldTermStructure<f64>> = Arc::new(FlatForwardCurve::new(today, 0.044));
    let oo_quotes = [0.0008, 0.0010, 0.0012, 0.0015];
    for (boot_base, exp_dfs) in [
        (
            true,
            [
                0.952_767_694_120_532_6,
                0.909_093_166_941_565_9,
                0.867_787_614_282_497_3,
                0.790_812_468_293_859_2,
            ],
        ),
        (
            false,
            [
                0.951_752_179_649_416,
                0.906_419_600_814_853_2,
                0.862_885_566_858_907_6,
                0.780_879_584_320_517_2,
            ],
        ),
    ] {
        let build = |qs: &[f64]| -> Vec<DatedOvernightBasisSwapRateHelper> {
            tenors
                .iter()
                .zip(qs)
                .map(|(&tenor, &q)| {
                    let target = if boot_base {
                        OvernightBasisTarget::BaseLeg {
                            other_forward: oo_fwd.clone(),
                            other_clock: DayCounter::Act365Fixed,
                        }
                    } else {
                        OvernightBasisTarget::OtherLeg {
                            base_forward: oo_fwd.clone(),
                            base_clock: DayCounter::Act365Fixed,
                        }
                    };
                    DatedOvernightBasisSwapRateHelper::from_tenor(
                        today,
                        q,
                        tenor,
                        2,
                        cal.clone(),
                        Following,
                        false,
                        fed_funds.clone(),
                        sofr.clone(),
                        h_ff.clone(),
                        h_sofr.clone(),
                        FixingPolicy::default(),
                        target,
                        DayCounter::Act365Fixed,
                        2,
                        Frequency::Quarterly,
                        OvernightAveraging::Arithmetic,
                        OvernightAveraging::Compounded,
                        Backward,
                    )
                    .unwrap()
                    .with_discount_curve(oo_disc.clone(), DayCounter::Act365Fixed)
                    .unwrap()
                })
                .collect()
        };
        let hs = build(&oo_quotes);
        let refs = hs
            .iter()
            .map(|h| h as &dyn SingleCurveHelper)
            .collect::<Vec<_>>();
        let curve = bootstrap_piecewise_curve_helpers(today, &refs).unwrap();
        for i in 0..4 {
            assert_eq!(hs[i].pillar_date(), exp_pillars[i]);
            close(curve.discounts[i], exp_dfs[i], 2e-11);
            close(hs[i].implied_quote(&curve).unwrap(), oo_quotes[i], 1e-12);
        }

        if boot_base {
            verify_helper_second_order_quote_hessian(
                today,
                &oo_quotes,
                |qs| {
                    let h = build(qs);
                    let r = h
                        .iter()
                        .map(|x| x as &dyn SingleCurveHelper)
                        .collect::<Vec<_>>();
                    CalibratedCurveSystem::from_single_curve_helpers(today, &r).unwrap()
                },
                2.5,
            );
        }
    }
}

#[test]
fn arithmetic_ois_multiple_resets_and_funding_helpers_match_quantlib_156c70e() {
    // 5A: DatedArithmeticOisRateHelper with Katsumi-Takada convexity (mr=0.03, vol=0.012)
    let today = d(2024, 6, 18);
    let us_cal = Arc::new(BitsetCalendar::us_federal_reserve());
    let fed_funds = Arc::new(RateIndex::fed_funds());
    let h_ff = IndexFixings::empty(&fed_funds);
    let ext_disc: Arc<dyn YieldTermStructure<f64>> = Arc::new(FlatForwardCurve::new(today, 0.041));
    let kt = KatsumiTakadaConvexity {
        mean_reversion: 0.03,
        volatility: 0.012,
        telescopic_approximation: false,
    };
    let ff_tenors = [Period::Months(6), Period::Years(1), Period::Years(2)];
    let ff_quotes = [0.049, 0.0475, 0.0455];
    let build_arith = |qs: &[f64]| -> Vec<DatedArithmeticOisRateHelper> {
        let spot = us_cal
            .try_advance(today, Period::Days(2), Following, false)
            .unwrap();
        let pay = SwapPayment {
            calendar: &us_cal,
            convention: Following,
            lag_business_days: 2,
        };
        ff_tenors
            .iter()
            .zip(qs)
            .map(|(&tenor, &q)| {
                let end = us_cal
                    .try_advance(spot, tenor, BusinessDayConvention::Unadjusted, false)
                    .unwrap();
                let sch = ScheduleBuilder::new(spot, end, Period::Years(1), us_cal.clone())
                    .convention(ModifiedFollowing)
                    .termination_convention(ModifiedFollowing)
                    .rule(Backward)
                    .try_build()
                    .unwrap();
                let swap = DatedArithmeticAverageOis::from_schedules(
                    &sch,
                    &sch,
                    DatedArithmeticAverageOisTerms {
                        side: SwapType::Payer,
                        notional: 100.0,
                        index: fed_funds.clone(),
                        fixed_tenor: Period::Years(1),
                        overnight_tenor: Period::Years(1),
                        fixed_clock: DayCounter::Act360,
                        overnight_clock: DayCounter::Act360,
                        fixed_payment: pay,
                        overnight_payment: pay,
                    },
                )
                .unwrap();
                DatedArithmeticOisRateHelper::try_new(
                    swap,
                    today,
                    h_ff.clone(),
                    FixingPolicy::default(),
                    DayCounter::Act365Fixed,
                    0.0005,
                    Some(kt),
                    q,
                )
                .unwrap()
                .with_discount_curve(ext_disc.clone(), DayCounter::Act365Fixed)
                .unwrap()
            })
            .collect()
    };
    use ql_time::BusinessDayConvention;
    let arith_hs = build_arith(&ff_quotes);
    let arith_refs = arith_hs
        .iter()
        .map(|h| h as &dyn SingleCurveHelper)
        .collect::<Vec<_>>();
    let arith_curve = bootstrap_piecewise_curve_helpers(today, &arith_refs).unwrap();
    let exp_arith_pillars = [d(2024, 12, 26), d(2025, 6, 25), d(2026, 6, 24)];
    let exp_arith_dfs = [
        0.974_596_511_720_580_9,
        0.952_573_111_372_076_2,
        0.912_072_023_453_176_6,
    ];
    for i in 0..3 {
        assert_eq!(arith_hs[i].latest_relevant_date(), exp_arith_pillars[i]);
        close(arith_curve.discounts[i], exp_arith_dfs[i], 2e-11);
        close(
            arith_hs[i].implied_quote(&arith_curve).unwrap(),
            ff_quotes[i],
            1e-12,
        );
    }
    verify_helper_second_order_quote_hessian(
        today,
        &ff_quotes,
        |qs| {
            let h = build_arith(qs);
            let r = h
                .iter()
                .map(|x| x as &dyn SingleCurveHelper)
                .collect::<Vec<_>>();
            CalibratedCurveSystem::from_single_curve_helpers(today, &r).unwrap()
        },
        1.4,
    );

    // 5B: DatedMultipleResetsSwapRateHelper (Euribor3M, resetsPerCoupon=2, Compounding & Averaging)
    let euribor3m = Arc::new(RateIndex::euribor(Period::Months(3)).unwrap());
    let h_eur = IndexFixings::empty(&euribor3m);
    let mr_tenors = [Period::Years(1), Period::Years(2), Period::Years(3)];
    let mr_quotes = [0.032, 0.0335, 0.035];
    let exp_mr_pillars = [d(2025, 6, 20), d(2026, 6, 22), d(2027, 6, 22)];
    for (method, exp_dfs) in [
        (
            SubPeriodMethod::Compounding,
            [
                0.969_627_559_342_891_2,
                0.937_304_810_422_154_3,
                0.903_382_751_438_425_6,
            ],
        ),
        (
            SubPeriodMethod::Averaging,
            [
                0.969_501_293_979_865_6,
                0.937_035_821_758_709_7,
                0.902_957_715_218_304,
            ],
        ),
    ] {
        let build_mr = |qs: &[f64]| -> Vec<DatedMultipleResetsSwapRateHelper> {
            mr_tenors
                .iter()
                .zip(qs)
                .map(|(&tenor, &q)| {
                    DatedMultipleResetsSwapRateHelper::from_tenor(
                        today,
                        2,
                        tenor,
                        q,
                        euribor3m.clone(),
                        2,
                        h_eur.clone(),
                        FixingPolicy::default(),
                        DayCounter::Act365Fixed,
                        method,
                        0.0015,
                        Some(Frequency::Semiannual),
                        Some(DayCounter::Act360),
                        ModifiedFollowing,
                    )
                    .unwrap()
                    .with_discount_curve(ext_disc.clone(), DayCounter::Act365Fixed)
                    .unwrap()
                })
                .collect()
        };
        let mr_hs = build_mr(&mr_quotes);
        let mr_refs = mr_hs
            .iter()
            .map(|h| h as &dyn SingleCurveHelper)
            .collect::<Vec<_>>();
        let mr_curve = bootstrap_piecewise_curve_helpers(today, &mr_refs).unwrap();
        for i in 0..3 {
            assert_eq!(mr_hs[i].latest_relevant_date(), exp_mr_pillars[i]);
            close(mr_curve.discounts[i], exp_dfs[i], 2e-11);
            close(
                mr_hs[i].implied_quote(&mr_curve).unwrap(),
                mr_quotes[i],
                1e-12,
            );
        }
        if method == SubPeriodMethod::Compounding {
            verify_helper_second_order_quote_hessian(
                today,
                &mr_quotes,
                |qs| {
                    let h = build_mr(qs);
                    let r = h
                        .iter()
                        .map(|x| x as &dyn SingleCurveHelper)
                        .collect::<Vec<_>>();
                    CalibratedCurveSystem::from_single_curve_helpers(today, &r).unwrap()
                },
                1.7,
            );
        }
    }

    // 5C: DatedOvernightIndexedFundingRateHelper (USD COF-style 5-pillar + dated + same-day AONIA)
    let f_today = d(2025, 9, 30);
    let settle_cal = Arc::new(BitsetCalendar::us_settlement());
    let sofr = Arc::new(RateIndex::sofr());
    let h_sofr = IndexFixings::empty(&sofr);
    let sofr_proj: Arc<dyn YieldTermStructure<f64>> =
        Arc::new(FlatForwardCurve::new(f_today, 0.04));
    let fund_tenors = [
        Period::Months(3),
        Period::Months(6),
        Period::Years(1),
        Period::Years(2),
        Period::Years(5),
    ];
    let fund_quotes = [
        0.000_875_000_0,
        0.002_033_333_3,
        0.003_225_000_0,
        0.005_376_908_7,
        0.008_393_515_7,
    ];
    let exp_fund_pillars = [
        d(2026, 1, 6),
        d(2026, 4, 6),
        d(2026, 10, 6),
        d(2027, 10, 6),
        d(2030, 10, 4),
    ];
    let exp_fund_dfs = [
        0.989_084_506_183_232_7,
        0.978_594_619_223_483_3,
        0.957_027_812_205_170_6,
        0.912_268_270_517_773_6,
        0.783_657_247_138_086_4,
    ];
    let build_fund = |qs: &[f64]| -> Vec<DatedOvernightIndexedFundingRateHelper> {
        fund_tenors
            .iter()
            .zip(qs)
            .map(|(&tenor, &q)| {
                DatedOvernightIndexedFundingRateHelper::from_tenor(
                    f_today,
                    q,
                    tenor,
                    2,
                    settle_cal.clone(),
                    ModifiedFollowing,
                    false,
                    sofr.clone(),
                    h_sofr.clone(),
                    FixingPolicy::default(),
                    sofr_proj.clone(),
                    DayCounter::Act365Fixed,
                    DayCounter::Act365Fixed,
                    Period::Months(3),
                    DayCounter::Act360,
                    2,
                    Backward,
                    FundingPillarChoice::LastRelevantDate,
                )
                .unwrap()
            })
            .collect()
    };
    let fund_hs = build_fund(&fund_quotes);
    let fund_refs = fund_hs
        .iter()
        .map(|h| h as &dyn SingleCurveHelper)
        .collect::<Vec<_>>();
    let fund_curve = bootstrap_piecewise_curve_helpers(f_today, &fund_refs).unwrap();
    for i in 0..5 {
        assert_eq!(fund_hs[i].pillar_date(), exp_fund_pillars[i]);
        close(fund_curve.discounts[i], exp_fund_dfs[i], 2e-11);
        close(
            fund_hs[i].implied_quote(&fund_curve).unwrap(),
            fund_quotes[i],
            1e-12,
        );
    }
    verify_helper_second_order_quote_hessian(
        f_today,
        &fund_quotes[..3],
        |qs| {
            let h = fund_tenors[..3]
                .iter()
                .zip(qs)
                .map(|(&tenor, &q)| {
                    DatedOvernightIndexedFundingRateHelper::from_tenor(
                        f_today,
                        q,
                        tenor,
                        2,
                        settle_cal.clone(),
                        ModifiedFollowing,
                        false,
                        sofr.clone(),
                        h_sofr.clone(),
                        FixingPolicy::default(),
                        sofr_proj.clone(),
                        DayCounter::Act365Fixed,
                        DayCounter::Act365Fixed,
                        Period::Months(3),
                        DayCounter::Act360,
                        2,
                        Backward,
                        FundingPillarChoice::LastRelevantDate,
                    )
                    .unwrap()
                })
                .collect::<Vec<_>>();
            let r = h
                .iter()
                .map(|x| x as &dyn SingleCurveHelper)
                .collect::<Vec<_>>();
            CalibratedCurveSystem::from_single_curve_helpers(f_today, &r).unwrap()
        },
        0.65,
    );

    // Same-day 1D AONIA pillar (QuantLib testSameDayOvernightPillar)
    let aonia_today = d(2026, 7, 15);
    let au_cal = Arc::new(BitsetCalendar::australia_settlement());
    let aonia = Arc::new(RateIndex::aonia());
    let aonia_proj: Arc<dyn YieldTermStructure<f64>> =
        Arc::new(FlatForwardCurve::new(aonia_today, 0.04));
    let aonia_h = DatedOvernightIndexedFundingRateHelper::from_tenor(
        aonia_today,
        0.0004,
        Period::Days(1),
        0,
        au_cal.clone(),
        Following,
        false,
        aonia.clone(),
        IndexFixings::empty(&aonia),
        FixingPolicy::default(),
        aonia_proj.clone(),
        DayCounter::Act365Fixed,
        DayCounter::Act365Fixed,
        Period::Months(12),
        DayCounter::Act365Fixed,
        0,
        Backward,
        FundingPillarChoice::LastRelevantDate,
    )
    .unwrap();
    assert_eq!(aonia_h.pillar_date(), d(2026, 7, 16));
    let aonia_curve = bootstrap_piecewise_curve_helpers(aonia_today, &[&aonia_h]).unwrap();
    close(aonia_h.implied_quote(&aonia_curve).unwrap(), 0.0004, 1e-12);

    // CustomDate pillar outside [earliest, latest_relevant] rejected
    assert!(matches!(
        DatedOvernightIndexedFundingRateHelper::from_dates(
            f_today,
            0.003,
            d(2025, 10, 2),
            d(2027, 10, 2),
            settle_cal,
            ModifiedFollowing,
            false,
            sofr,
            h_sofr,
            FixingPolicy::default(),
            sofr_proj,
            DayCounter::Act365Fixed,
            DayCounter::Act365Fixed,
            Period::Months(3),
            DayCounter::Act360,
            2,
            Backward,
            FundingPillarChoice::CustomDate(d(2028, 1, 1)),
        ),
        Err(DatedBasisSwapError::InvalidTerms)
    ));
}

#[test]
fn funding_principal_exchanges_retain_tiny_signed_discount_margins_and_risk() {
    let a = d(2024, 6, 18);
    let b = d(2024, 6, 20);
    let calendar = Arc::new(BitsetCalendar::weekend_only());
    let dc = DayCounter::Act360;
    let index = Arc::new(RateIndex::overnight("ON", calendar.clone(), 0, 0, dc.clone()).unwrap());
    let history = IndexFixings::empty(&index);
    let helper = DatedOvernightIndexedFundingRateHelper::from_dates(
        a,
        0.,
        a,
        b,
        calendar,
        Following,
        false,
        index,
        history,
        FixingPolicy::default(),
        Arc::new(FlatForwardCurve::new(a, 0.)),
        dc.clone(),
        dc.clone(),
        Period::Months(1),
        dc,
        0,
        Zero,
        FundingPillarChoice::LastRelevantDate,
    )
    .unwrap();
    let t = 2. / 360.;
    for r in [-1e-20, 1e-20] {
        let q = helper
            .implied_quote(&FlatForwardCurve::new(a, Dual2::<1>::variable(r, 0)))
            .unwrap();
        // D(a)/D(b) = exp(r t), and the projected overnight return is zero.
        close(q.val, (r * t).exp_m1() / t, 1e-35);
        close(q.d1[0], (r * t).exp(), 2e-15);
        close(q.d2[0][0], t * (r * t).exp(), 2e-17);
    }
}

#[test]
fn funding_principal_nets_before_an_overflowing_gross_repayment() {
    use ql_instruments::DatedOvernightIndexedFundingSwap;
    let as_of = d(2024, 6, 17);
    let a = as_of.add_days(1);
    let b = d(2024, 12, 18);
    let calendar = Arc::new(BitsetCalendar::weekend_only());
    let dc = DayCounter::Act360;
    let tenor = Period::Months(6);
    let schedule = ScheduleBuilder::new(a, b, tenor, calendar.clone())
        .try_build()
        .unwrap();
    let index = Arc::new(RateIndex::overnight("ON", calendar.clone(), 0, 0, dc.clone()).unwrap());
    let history = IndexFixings::empty(&index);
    let notional = 1.79e308;
    let swap = DatedOvernightIndexedFundingSwap::from_schedule(
        &schedule,
        notional,
        index,
        tenor,
        dc.clone(),
        SwapPayment {
            calendar: &calendar,
            convention: Following,
            lag_business_days: 0,
        },
        Default::default(),
    )
    .unwrap();
    let market = IndexMarket {
        as_of,
        history: &history,
        policy: FixingPolicy::default(),
        forward: &FlatForwardCurve::new(as_of, 0.),
        curve_clock: &dc,
    };
    let curve = FlatForwardCurve::new(as_of, -0.03);
    let mark = swap
        .price(&market, &curve, &dc, SwapValuationDates::at(as_of), 0., 0.)
        .unwrap();
    let tau = f64::from(b - a) / 360.;
    close(
        mark.exchange_leg_npv / notional,
        -(0.03f64 / 360.).exp() * (0.03 * tau).exp_m1(),
        3e-16,
    );
    close(
        mark.fair_margin.unwrap(),
        (-0.03 * tau).exp_m1() / tau,
        5e-16,
    );
}
