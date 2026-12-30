#![allow(clippy::excessive_precision)]

use ql_ad::{ArenaTape, Dual2, Real, TapeScope, TapeVar};
use ql_commodities::{
    CommodityMoneyQuote, CommodityPhysicalBridge, DatedCommodityPrices, DatedEnergyApoPeriod,
    DatedEnergyApoValue, DatedEnergyAveragePriceOption, DatedEnergySpreadStripOption,
    DatedEnergySwap, DatedSpreadLegSpec, DatedSpreadStripPeriod, EnergyApoModel,
    EnergyDeliveryPeriod, EnergyError, EnergyExtrapolation, EnergyFixings, EnergyFxTiming,
    EnergyIndex, EnergyIndexMarket, EnergyLeg, EnergyLegMarket, EnergyLegPeriod, EnergyMarket,
    EnergyObservation, EnergyPrice, EnergyPriceDomain, EnergySpreadOptionModel, EnergyUnit,
    EnergyUnitPrice, ExtOuWithJumpsParams, ExtendedOuDiscretization, ExtendedOuParams,
    FdExerciseStyle, FdKlugeExtOuSpreadEngine, FdKlugeExtOuSpreadSpec, FdSchemeConfig,
    KlugeExtOuParams, StandardCommodityUnit, bachelier_spread_option,
    bjerksund_stensland_spread_option, kirk_spread_option_dated, price_fd_kluge_ext_ou_spread,
};
use ql_curves::{FlatForwardCurve, SwapValuationDates, TodayFixing, YieldTermStructure};
use ql_instruments::OptionType;
use ql_time::{Date, DayCounter, Period};

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{label}: got {actual:.16e}, want {expected:.16e}, diff {diff:.3e} > tol {tol:.3e}"
    );
}

fn build_quantlib_vpp_kluge_process() -> KlugeExtOuParams {
    // Matches `vpp.cpp` / `oracle_ref.cpp` section 5:
    // ouP = ExtendedOrnsteinUhlenbeckProcess(1.0, 2.0, 3.0, b(t)=3.0)
    // klugeP = ExtOUWithJumpsProcess(ouP, y0=0.0, beta=5.0, jumpIntensity=1.0, eta=2.0)
    // gasP = ExtendedOrnsteinUhlenbeckProcess(1.0, sqrt(1.4), 3.0, b(t)=3.0, Trapezodial)
    // klugeOU = KlugeExtOUProcess(0.5, klugeP, gasP)
    let power = ExtOuWithJumpsParams::new(3.0, 0.0, 1.0, 2.0, 3.0, 5.0, 1.0, 2.0);
    let mut gas = ExtendedOuParams::new(3.0, 1.0, 1.4_f64.sqrt(), 3.0);
    gas.discretization = ExtendedOuDiscretization::Trapezoidal;
    KlugeExtOuParams::new(power, gas, 0.5)
}

#[test]
fn spark_spread_expiring_today_is_intrinsic_with_an_inclusive_clock() {
    let today = Date::EPOCH;
    let value = FdKlugeExtOuSpreadEngine::new()
        .price_dated(
            &build_quantlib_vpp_kluge_process(),
            OptionType::Call,
            2.,
            0.,
            &[today],
            false,
            &FlatForwardCurve::new(today, 0.05),
            &DayCounter::Act360IncludeLast,
            None,
            None,
            5,
            15,
            10,
            11,
            FdSchemeConfig::hundsdorfer(),
        )
        .unwrap();
    assert_eq!(value.npv, value.immediate_intrinsic);
}

#[test]
fn kluge_spread_matches_fourier_europeans_quantlib_early_exercise_and_monte_carlo() {
    let process = build_quantlib_vpp_kluge_process();
    let engine = FdKlugeExtOuSpreadEngine::new();
    let dc = DayCounter::ActActIsda;
    let settle = Date::from_ymd(2011, 12, 18).unwrap();
    let maturity_date = settle.add_period(Period::Years(1), false);
    let r_ts0 = FlatForwardCurve::with_day_counter(settle, 0.0, dc.clone());
    let r_ts5 = FlatForwardCurve::with_day_counter(settle, 0.05, dc.clone());

    // QuantLib test-suite/vpp.cpp inputs. Independent European references
    // condition on log gas, then invert E[P^s] (2G + K)^(1-s) / (s(s-1))
    // on Re(s) = 1.25 and 1.65 using the Kluge spike MGF and 64 gas nodes.
    let eur_call = engine
        .price_dated(
            &process,
            OptionType::Call,
            2.0,
            0.0,
            &[maturity_date],
            false,
            &r_ts0,
            &dc,
            None,
            None,
            5,
            200,
            50,
            20,
            FdSchemeConfig::hundsdorfer(),
        )
        .unwrap();
    assert_close(
        eur_call.npv,
        24.47907871131102,
        1e-7,
        "KLUGE_SPREAD_VPP_TEST",
    );
    assert!(eur_call.d_dx0 > 0.0 && eur_call.d_dy0 > 0.0 && eur_call.d_du0 < 0.0);

    // 2. European Put (`K = 5, r = 0.05, 20x80x20x25`):
    let eur_put = engine
        .price_dated(
            &process,
            OptionType::Put,
            2.0,
            5.0,
            &[maturity_date],
            false,
            &r_ts5,
            &dc,
            None,
            None,
            20,
            80,
            20,
            25,
            FdSchemeConfig::hundsdorfer(),
        )
        .unwrap();
    assert_close(
        eur_put.npv,
        26.351129314563124,
        1e-7,
        "KLUGE_SPREAD_EUR_PUT_K5",
    );

    // 3. Bermudan Call (`{3M, 6M, 9M, 12M}, K = 5, r = 0.05, 20x60x15x20`):
    let berm_dates = [
        settle.add_period(Period::Months(3), false),
        settle.add_period(Period::Months(6), false),
        settle.add_period(Period::Months(9), false),
        maturity_date,
    ];
    let berm_call = engine
        .price_dated(
            &process,
            OptionType::Call,
            2.0,
            5.0,
            &berm_dates,
            false,
            &r_ts5,
            &dc,
            None,
            None,
            20,
            60,
            15,
            20,
            FdSchemeConfig::hundsdorfer(),
        )
        .unwrap();
    assert_close(
        berm_call.npv,
        40.679663804279883,
        1e-7,
        "KLUGE_SPREAD_BERM_CALL_K5",
    );

    // 4. American Call (`[settle, maturity], K = 5, r = 0.05, 20x60x15x20`):
    let amer_call = engine
        .price_dated(
            &process,
            OptionType::Call,
            2.0,
            5.0,
            &[settle, maturity_date],
            true,
            &r_ts5,
            &dc,
            None,
            None,
            20,
            60,
            15,
            20,
            FdSchemeConfig::hundsdorfer(),
        )
        .unwrap();
    assert_close(
        amer_call.npv,
        50.940037290613262,
        1e-7,
        "KLUGE_SPREAD_AMER_CALL_K5",
    );

    // Exercise ordering for identical K = 5, r = 0.05.
    let eur_call_k5 = price_fd_kluge_ext_ou_spread(
        &process,
        &FdKlugeExtOuSpreadSpec::european(
            OptionType::Call,
            2.0,
            5.0,
            dc.year_fraction(settle, maturity_date, None, None),
            0.05,
        )
        .with_grids(20, 60, 15, 20),
    )
    .unwrap();
    assert!(eur_call_k5 < berm_call.npv && berm_call.npv < amer_call.npv);

    // 5. Cross-check seasonal-shaped European Call & Put against exact unbiased Monte Carlo + Put-Call parity:
    let mc_proc = KlugeExtOuParams::new(
        ExtOuWithJumpsParams::new(3.0, 0.0, 2.0, 0.50, 3.0, 8.0, 1.5, 4.0),
        ExtendedOuParams::new(3.0, 1.5, 0.40, 3.0),
        0.55,
    );
    let mat = 0.5;
    let r = 0.04;
    let (p_sh, g_sh) = mc_proc.calibrate_shapes(&[mat], &[55.0], &[22.0]).unwrap();
    let p_sched = vec![(mat, p_sh[0])];
    let g_sched = vec![(mat, g_sh[0])];
    let spec_c = FdKlugeExtOuSpreadSpec {
        option_type: OptionType::Call,
        power_weight: 1.0,
        heat_rate: 2.0,
        strike: 10.0,
        exercise: FdExerciseStyle::European { maturity: mat },
        discount_rate: r,
        power_shape: Some(p_sched),
        gas_shape: Some(g_sched),
        t_grid: 25,
        x_grid: 80,
        y_grid: 45,
        u_grid: 30,
        scheme: FdSchemeConfig::hundsdorfer(),
    };
    let mut spec_p = spec_c.clone();
    spec_p.option_type = OptionType::Put;
    let fd_c = price_fd_kluge_ext_ou_spread(&mc_proc, &spec_c).unwrap();
    let fd_p = price_fd_kluge_ext_ou_spread(&mc_proc, &spec_p).unwrap();

    // Put-Call parity: C - P = exp(-r * T) * (F_power - H * F_gas - K) = exp(-0.02) * (55 - 44 - 10)
    let parity_rhs = (-r * mat).exp() * (55.0 - 2.0 * 22.0 - 10.0);
    assert_close(fd_c - fd_p, parity_rhs, 1e-11, "European put-call parity");

    // Unbiased exact transition Monte Carlo (`100_000` paths):
    let n_mc = 100_000usize;
    let sim = mc_proc
        .simulate_paths(&[mat], &[p_sh[0]], &[g_sh[0]], n_mc, 20261205)
        .unwrap();
    let df = (-r * mat).exp();
    let mut sum = 0.0;
    let mut sum_sq = 0.0;
    for path in &sim.spot_paths {
        let [sp, sg] = path[0];
        let pay = df * (sp - 2.0 * sg - 10.0).max(0.0);
        sum += pay;
        sum_sq += pay * pay;
    }
    let mc_mean = sum / (n_mc as f64);
    let mc_var = (sum_sq / (n_mc as f64) - mc_mean * mc_mean).max(0.0);
    let mc_se = (mc_var / (n_mc as f64)).sqrt();
    assert!(
        (fd_c - mc_mean).abs() <= 3.5 * mc_se + 0.15,
        "FD {fd_c:.4} vs MC {mc_mean:.4} (se={mc_se:.4})"
    );
}

#[test]
fn kirk_and_bjerksund_stensland_and_dated_spread_strips_match_quantlib_156c70ecb() {
    let dc = DayCounter::Act365Fixed;
    let t = 180.0 / 365.0;
    let df = (-0.04 * t).exp();

    // Exact C++ QuantLib `156c70ecb` KirkEngine & BjerksundStenslandSpreadEngine oracle values:
    // S1 = 95, S2 = 75, q = r = 0.04 (so F1 = 95, F2 = 75), vol1 = 0.32, vol2 = 0.28, rho = 0.78, K = 12
    let kirk_c = kirk_spread_option_dated(
        95.0,
        75.0,
        12.0,
        0.32,
        0.28,
        0.78,
        df,
        t,
        t,
        OptionType::Call,
    )
    .unwrap();
    let kirk_p = kirk_spread_option_dated(
        95.0,
        75.0,
        12.0,
        0.32,
        0.28,
        0.78,
        df,
        t,
        t,
        OptionType::Put,
    )
    .unwrap();
    let bs_c = bjerksund_stensland_spread_option(
        95.0,
        75.0,
        12.0,
        0.32,
        0.28,
        0.78,
        df,
        t,
        t,
        OptionType::Call,
    )
    .unwrap();
    let bs_p = bjerksund_stensland_spread_option(
        95.0,
        75.0,
        12.0,
        0.32,
        0.28,
        0.78,
        df,
        t,
        t,
        OptionType::Put,
    )
    .unwrap();

    assert_close(kirk_c, 9.8722294400150581, 1e-13, "SPREAD_KIRK_CALL");
    assert_close(kirk_p, 2.0284913785815788, 1e-13, "SPREAD_KIRK_PUT");
    assert_close(bs_c, 9.8722918761246383, 1e-13, "SPREAD_BS_CALL");
    assert_close(bs_p, 2.0285538146911684, 1e-13, "SPREAD_BS_PUT");

    // Negative-strike exact symmetry (`K = -90` where `f2 + K = -15 < 0`):
    let bs_neg_call = bjerksund_stensland_spread_option(
        95.0,
        75.0,
        -90.0,
        0.32,
        0.28,
        0.78,
        df,
        t,
        t,
        OptionType::Call,
    )
    .unwrap();
    let bs_flip_put = bjerksund_stensland_spread_option(
        75.0,
        95.0,
        90.0,
        0.28,
        0.32,
        0.78,
        df,
        t,
        t,
        OptionType::Put,
    )
    .unwrap();
    assert_close(
        bs_neg_call,
        bs_flip_put,
        1e-14,
        "Negative-strike swap symmetry",
    );

    // Dated Crack Spread Strip (Gasoil quoted in USD/MetricTonne at 7.45 bbl/MT vs Brent in USD/Barrel, reported in EUR):
    let as_of = Date::from_ymd(2026, 5, 15).unwrap();
    let fix1 = Date::from_ymd(2026, 8, 14).unwrap();
    let pay1 = Date::from_ymd(2026, 8, 18).unwrap();
    let fix2 = Date::from_ymd(2026, 11, 13).unwrap();
    let pay2 = Date::from_ymd(2026, 11, 17).unwrap();

    let gasoil_idx = EnergyIndex::new(
        "ICE_GASOIL",
        "USD",
        EnergyUnit::MetricTonne,
        EnergyPriceDomain::StrictlyPositive,
    )
    .unwrap();
    let brent_idx = EnergyIndex::new(
        "ICE_BRENT",
        "USD",
        EnergyUnit::Barrel,
        EnergyPriceDomain::StrictlyPositive,
    )
    .unwrap();

    // 745 USD/MT / 7.45 bbl/MT = 100 USD/bbl!
    let gasoil_curve = DatedCommodityPrices::new(
        gasoil_idx.clone(),
        vec![as_of, fix1, fix2],
        vec![730.1, 745.0, 759.9],
        EnergyExtrapolation::Flat,
    )
    .unwrap();
    let brent_curve = DatedCommodityPrices::new(
        brent_idx.clone(),
        vec![as_of, fix1, fix2],
        vec![80.0, 82.0, 84.0],
        EnergyExtrapolation::Flat,
    )
    .unwrap();

    let density = CommodityPhysicalBridge::barrels_per_metric_tonne(7.45).unwrap();
    let bbl = StandardCommodityUnit::Native(EnergyUnit::Barrel);
    let crack_strip = DatedEnergySpreadStripOption::new(
        vec![
            DatedSpreadLegSpec {
                index: gasoil_idx,
                signed_weight: 1.0,
                basis: None,
                physical_bridge: density,
                price_fx: EnergyFxTiming::Fixing,
            },
            DatedSpreadLegSpec {
                index: brent_idx.clone(),
                signed_weight: -1.0,
                basis: None,
                physical_bridge: CommodityPhysicalBridge::SameDimension,
                price_fx: EnergyFxTiming::Fixing,
            },
        ],
        "USD",
        CommodityPhysicalBridge::SameDimension,
        EnergyFxTiming::Valuation,
        vec![
            DatedSpreadStripPeriod {
                delivery_date: fix1,
                leg_fixing_dates: vec![fix1, fix1],
                payment_date: pay1,
                quantity: 10_000.0,
                quantity_unit: bbl,
                strike: CommodityMoneyQuote::new(15.0, "USD", bbl).unwrap(),
                option_type: OptionType::Call,
            },
            DatedSpreadStripPeriod {
                delivery_date: fix2,
                leg_fixing_dates: vec![fix2, fix2],
                payment_date: pay2,
                quantity: 10_000.0,
                quantity_unit: bbl,
                strike: CommodityMoneyQuote::new(15.0, "USD", bbl).unwrap(),
                option_type: OptionType::Call,
            },
        ],
    )
    .unwrap();

    let usd_disc = FlatForwardCurve::new(as_of, 0.04);
    let leg_mkts = [
        EnergyIndexMarket {
            history: None, // #2834: empty historical quotes!
            forward: Some(&gasoil_curve),
            today: TodayFixing::Forecast,
        },
        EnergyIndexMarket {
            history: None,
            forward: Some(&brent_curve),
            today: TodayFixing::Forecast,
        },
    ];
    let val_dates = SwapValuationDates {
        settlement: as_of,
        npv_date: as_of,
        include_settlement_payments: false,
    };

    let crack_val = crack_strip
        .price(
            as_of,
            "EUR",
            &leg_mkts,
            "USD",
            &usd_disc,
            &dc,
            val_dates,
            as_of,
            &dc,
            EnergySpreadOptionModel::BjerksundStensland,
            |leg_i, _, _, _| Ok(if leg_i == 0 { 0.30 } else { 0.26 }),
            |_, _, _, _| Ok(0.85),
            |q| match (q.source, q.target) {
                ("USD", "EUR") => Ok(0.92),
                _ => Err(EnergyError::InvalidFx),
            },
        )
        .unwrap();

    assert_eq!(crack_val.periods.len(), 2);
    // Period 0: Gasoil = 745 / 7.45 = 100.0 USD/bbl, Brent = 82.0 USD/bbl -> expected spread = 18.0 USD/bbl
    assert_close(
        crack_val.periods[0].expected_spread,
        18.0,
        1e-12,
        "Crack spread F1 - F2",
    );
    let t_f1 = dc.year_fraction(as_of, fix1, None, None);
    let df_p1 = usd_disc.discount_factor(dc.year_fraction(as_of, pay1, None, None));
    let ref_p0 = 10_000.0
        * 0.92
        * bjerksund_stensland_spread_option(
            100.0,
            82.0,
            15.0,
            0.30,
            0.26,
            0.85,
            df_p1,
            t_f1,
            t_f1,
            OptionType::Call,
        )
        .unwrap();
    assert_close(
        crack_val.periods[0].reporting_pv,
        ref_p0,
        1e-10,
        "Crack period 0 reporting PV",
    );

    // 3:2:1 Crack Spread (`+2/3 RBOB (USD/gal) + 1/3 ULSD (USD/gal) - 1.0 WTI (USD/bbl)`):
    let rbob_idx = EnergyIndex::new(
        "NYMEX_RBOB",
        "USD",
        EnergyUnit::UsGallon,
        EnergyPriceDomain::StrictlyPositive,
    )
    .unwrap();
    let ulsd_idx = EnergyIndex::new(
        "NYMEX_ULSD",
        "USD",
        EnergyUnit::UsGallon,
        EnergyPriceDomain::StrictlyPositive,
    )
    .unwrap();
    // 1 Barrel = 42 UsGallon exactly! So 2.50 USD/gal = 105 USD/bbl, 2.60 USD/gal = 109.2 USD/bbl!
    let rbob_crv = DatedCommodityPrices::new(
        rbob_idx.clone(),
        vec![as_of, fix1],
        vec![2.50, 2.50],
        EnergyExtrapolation::Flat,
    )
    .unwrap();
    let ulsd_crv = DatedCommodityPrices::new(
        ulsd_idx.clone(),
        vec![as_of, fix1],
        vec![2.60, 2.60],
        EnergyExtrapolation::Flat,
    )
    .unwrap();
    let crack_321 = DatedEnergySpreadStripOption::new(
        vec![
            DatedSpreadLegSpec {
                index: rbob_idx,
                signed_weight: 2.0 / 3.0,
                basis: None,
                physical_bridge: CommodityPhysicalBridge::SameDimension,
                price_fx: EnergyFxTiming::Valuation,
            },
            DatedSpreadLegSpec {
                index: ulsd_idx,
                signed_weight: 1.0 / 3.0,
                basis: None,
                physical_bridge: CommodityPhysicalBridge::SameDimension,
                price_fx: EnergyFxTiming::Valuation,
            },
            DatedSpreadLegSpec {
                index: brent_idx.clone(),
                signed_weight: -1.0,
                basis: None,
                physical_bridge: CommodityPhysicalBridge::SameDimension,
                price_fx: EnergyFxTiming::Valuation,
            },
        ],
        "USD",
        CommodityPhysicalBridge::SameDimension,
        EnergyFxTiming::Valuation,
        vec![DatedSpreadStripPeriod {
            delivery_date: fix1,
            leg_fixing_dates: vec![fix1, fix1, fix1],
            payment_date: pay1,
            quantity: 1_000.0,
            quantity_unit: bbl,
            strike: CommodityMoneyQuote::new(20.0, "USD", bbl).unwrap(),
            option_type: OptionType::Call,
        }],
    )
    .unwrap();
    let mkts_321 = [
        EnergyIndexMarket {
            history: None,
            forward: Some(&rbob_crv),
            today: TodayFixing::Forecast,
        },
        EnergyIndexMarket {
            history: None,
            forward: Some(&ulsd_crv),
            today: TodayFixing::Forecast,
        },
        EnergyIndexMarket {
            history: None,
            forward: Some(&brent_curve),
            today: TodayFixing::Forecast,
        },
    ];
    let val_321 = crack_321
        .price(
            as_of,
            "USD",
            &mkts_321,
            "USD",
            &usd_disc,
            &dc,
            val_dates,
            as_of,
            &dc,
            EnergySpreadOptionModel::BjerksundStensland,
            |_, _, _, _| Ok(0.28),
            |i, j, _, _| Ok(if i == j { 1.0 } else { 0.80 }),
            |_| Ok(1.0),
        )
        .unwrap();
    // (2/3)*105 + (1/3)*109.2 - 82 = 70 + 36.4 - 82 = 24.4 USD/bbl!
    assert_close(
        val_321.periods[0].expected_spread,
        24.4,
        1e-12,
        "3:2:1 Crack expected spread",
    );
    assert!(val_321.npv > 1_000.0 * df_p1 * (24.4 - 20.0));

    // Seasoned Calendar Spread Option where prompt leg (`fix_past < as_of`) has fixed and deferred leg is live!
    let fix_past = Date::from_ymd(2026, 5, 1).unwrap();
    let brent_hist = EnergyFixings::new(brent_idx.clone(), vec![(fix_past, 85.0)]).unwrap();
    let cal_spread = DatedEnergySpreadStripOption::new(
        vec![
            DatedSpreadLegSpec {
                index: brent_idx.clone(),
                signed_weight: 1.0,
                basis: None,
                physical_bridge: CommodityPhysicalBridge::SameDimension,
                price_fx: EnergyFxTiming::Valuation,
            },
            DatedSpreadLegSpec {
                index: brent_idx.clone(),
                signed_weight: -1.0,
                basis: None,
                physical_bridge: CommodityPhysicalBridge::SameDimension,
                price_fx: EnergyFxTiming::Valuation,
            },
        ],
        "USD",
        CommodityPhysicalBridge::SameDimension,
        EnergyFxTiming::Valuation,
        vec![DatedSpreadStripPeriod {
            delivery_date: fix1,
            leg_fixing_dates: vec![fix_past, fix1],
            payment_date: pay1,
            quantity: 100.0,
            quantity_unit: bbl,
            strike: CommodityMoneyQuote::new(2.0, "USD", bbl).unwrap(),
            option_type: OptionType::Call,
        }],
    )
    .unwrap();
    let cal_mkts = [
        EnergyIndexMarket {
            history: Some(&brent_hist),
            forward: Some(&brent_curve),
            today: TodayFixing::Forecast,
        },
        EnergyIndexMarket {
            history: Some(&brent_hist),
            forward: Some(&brent_curve),
            today: TodayFixing::Forecast,
        },
    ];
    let cal_val = cal_spread
        .price(
            as_of,
            "USD",
            &cal_mkts,
            "USD",
            &usd_disc,
            &dc,
            val_dates,
            as_of,
            &dc,
            EnergySpreadOptionModel::Kirk,
            |_, _, _, _| Ok(0.25),
            |_, _, _, _| Ok(0.90),
            |_| Ok(1.0),
        )
        .unwrap();
    // Prompt fixed at 85, strike = 2 -> max(85 - S_2 - 2, 0) == Put on S_2 struck at 83!
    assert_eq!(cal_val.periods[0].live_legs, 1);
    assert_close(
        cal_val.periods[0].expected_spread,
        85.0 - 82.0,
        1e-12,
        "Seasoned calendar spread",
    );

    // Bachelier spread option with negative power price:
    let bach_neg = bachelier_spread_option(
        -15.0,
        20.0,
        -40.0,
        18.0,
        10.0,
        0.4,
        0.98,
        0.25,
        0.25,
        OptionType::Call,
    )
    .unwrap();
    assert!(bach_neg > 0.98 * (-15.0 - 20.0 - (-40.0)));
}

#[test]
fn dated_spread_with_one_fixed_leg_is_a_single_asset_option() {
    // At F1=150, F2=100 and K=50 a call with the first leg fixed is an ATM put on F2.
    let df = 0.97;
    for (a, b, k, v1, v2, t1, t2, opt) in [
        (150., 100., 50., 0.3, 0.6, 0., 1., OptionType::Call),
        (100., 150., -50., 0.6, 0.3, 1., 0., OptionType::Put),
    ] {
        let expected = df * 100. * (2. * 0.3_f64.norm_cdf() - 1.);
        for price in [
            kirk_spread_option_dated::<f64>,
            bjerksund_stensland_spread_option::<f64>,
        ] {
            let actual = price(a, b, k, v1, v2, 0.8, df, t1, t2, opt).unwrap();
            assert_close(actual, expected, 3e-14, "one live Black leg");
        }
        let nx = if t1 == 0. { (1., 1e-200) } else { (1e-200, 1.) };
        let actual = bachelier_spread_option(a, b, k, nx.0, nx.1, 0.8, df, t1, t2, opt).unwrap();
        assert_close(
            actual / 1e-200,
            df * 0.0_f64.norm_pdf(),
            1e-14,
            "one live normal leg",
        );
    }
}

#[test]
fn almost_matching_volatilities_retain_the_atm_spread_and_vega() {
    type D = Dual2<1>;
    let f = D::from_value(100.0);
    let v2 = D::variable(1.0 + 1e-8, 0);
    let sd = v2.val - 1.0;
    for pv in [
        ql_commodities::margrabe_exchange_option(
            f,
            f,
            D::one(),
            v2,
            D::one(),
            D::zero(),
            D::one(),
            D::one(),
            D::one(),
        ),
        ql_commodities::kirk_spread_option(
            f,
            f,
            D::zero(),
            D::one(),
            v2,
            D::one(),
            D::zero(),
            D::one(),
            OptionType::Call,
        ),
    ] {
        let vega = 100.0 * (0.5 * sd).norm_pdf();
        assert_close(pv.val, sd * vega, 1e-18, "same-date exchange");
        assert_close(pv.d1[0], vega, 1e-12, "same-date exchange vega");
        assert_close(
            pv.d2[0][0],
            -sd * vega / 4.0,
            1e-13,
            "same-date exchange volga",
        );
    }
    for opt in [OptionType::Call, OptionType::Put] {
        let normal = bachelier_spread_option(
            f,
            f,
            D::zero(),
            D::one(),
            v2,
            D::one(),
            D::one(),
            1.,
            1.,
            opt,
        )
        .unwrap();
        assert_close(normal.val, sd * 0.0_f64.norm_pdf(), 1e-20, "normal spread");
        assert_close(normal.d1[0], 0.0_f64.norm_pdf(), 1e-13, "normal vega");
        assert_close(normal.d2[0][0], 0.0, 1e-13, "normal volga");
        for price in [
            kirk_spread_option_dated::<D>,
            bjerksund_stensland_spread_option::<D>,
        ] {
            let pv = price(
                f,
                f,
                D::zero(),
                D::one(),
                v2,
                D::one(),
                D::one(),
                1.,
                1.,
                opt,
            )
            .unwrap();
            let vega = 100.0 * (0.5 * sd).norm_pdf();
            assert_close(pv.val, sd * vega, 1e-18, "exchange option");
            assert_close(pv.d1[0], vega, 1e-12, "exchange vega");
            assert_close(pv.d2[0][0], -sd * vega / 4.0, 1e-13, "exchange volga");
        }
    }
}

#[test]
fn dated_spread_checks_correlations_and_preserves_a_complete_hedge() {
    type D = Dual2<1>;
    let today = Date::EPOCH;
    let expiry = today.add_days(365);
    let dc = DayCounter::Act365Fixed;
    let idx = EnergyIndex::new(
        "WTI",
        "USD",
        EnergyUnit::Barrel,
        EnergyPriceDomain::StrictlyPositive,
    )
    .unwrap();
    let bbl = StandardCommodityUnit::Native(EnergyUnit::Barrel);
    let fwd = DatedCommodityPrices::new(
        idx.clone(),
        vec![expiry],
        vec![D::variable(100.0, 0)],
        EnergyExtrapolation::Flat,
    )
    .unwrap();
    let disc = FlatForwardCurve::new(today, D::zero());
    let legs = [0.04, 0.96, -1.0].map(|signed_weight| DatedSpreadLegSpec {
        index: idx.clone(),
        signed_weight,
        basis: None,
        physical_bridge: CommodityPhysicalBridge::SameDimension,
        price_fx: EnergyFxTiming::Valuation,
    });
    let mut strip = DatedEnergySpreadStripOption::new(
        legs.to_vec(),
        "USD",
        CommodityPhysicalBridge::SameDimension,
        EnergyFxTiming::Valuation,
        vec![DatedSpreadStripPeriod {
            delivery_date: expiry,
            leg_fixing_dates: vec![expiry; 3],
            payment_date: expiry,
            quantity: 1.0,
            quantity_unit: bbl,
            strike: CommodityMoneyQuote::new(D::zero(), "USD", bbl).unwrap(),
            option_type: OptionType::Call,
        }],
    )
    .unwrap();
    let price_vols =
        |strip: &DatedEnergySpreadStripOption<D>, model, [r01, r02, r12]: [f64; 3], vols: &[D]| {
            let markets = strip
                .legs
                .iter()
                .map(|_| EnergyIndexMarket {
                    history: None,
                    forward: Some(&fwd),
                    today: TodayFixing::Forecast,
                })
                .collect::<Vec<_>>();
            strip
                .price(
                    today,
                    "USD",
                    &markets,
                    "USD",
                    &disc,
                    &dc,
                    SwapValuationDates::at(today),
                    today,
                    &dc,
                    model,
                    |i, _, t, _| {
                        if t == 0. {
                            Err(EnergyError::MissingMarket)
                        } else {
                            Ok(vols[i])
                        }
                    },
                    |i, j, _, _| {
                        Ok(D::from_value(match (i, j) {
                            (0, 1) => r01,
                            (0, 2) => r02,
                            (1, 2) => r12,
                            _ => unreachable!(),
                        }))
                    },
                    |_| unreachable!(),
                )
                .map(|value| value.npv)
        };
    let price = |strip: &DatedEnergySpreadStripOption<D>, model, rhos| {
        price_vols(strip, model, rhos, &[D::from_value(0.2); 3])
    };
    let mut offset = strip.clone();
    for (leg, weight) in offset.legs.iter_mut().zip([1e18, 0.01, -1e18]) {
        leg.signed_weight = weight;
    }
    for model in [
        EnergySpreadOptionModel::BjerksundStensland,
        EnergySpreadOptionModel::Kirk,
        EnergySpreadOptionModel::Bachelier,
    ] {
        // The small middle fixing survives cancellation of the outer legs.
        let fixed = price_vols(&offset, model, [1.; 3], &[D::zero(); 3]).unwrap();
        assert_eq!(fixed.into_parts(), (1., [0.01], [[0.]]));
        let vol = if model == EnergySpreadOptionModel::Bachelier {
            1e-18
        } else {
            1e-20
        };
        // The first leg has a unit cash deviation. The Black price and
        // its normal limit agree to machine precision at this log width.
        for middle in [0., vol] {
            let vols = [D::from_value(vol), D::from_value(middle), D::zero()];
            let partial = price_vols(&offset, model, [1.; 3], &vols).unwrap();
            assert_close(
                partial.val,
                1_f64.norm_cdf() + 1_f64.norm_pdf(),
                1e-13,
                "offset basket",
            );
        }
        let all = price_vols(&offset, model, [1.; 3], &[D::from_value(vol); 3]).unwrap();
        assert_close(all.val, 1., 1e-14, "co-moving basket");

        assert_eq!(
            price(&strip, model, [0.9, 0.9, -0.9]),
            Err(EnergyError::InvalidTerms)
        );
        for invalid in [
            [1., 0.5, 0.5000001],
            [0.5, 1., 0.5000001],
            [0.5, 0.5000001, 1.],
        ] {
            assert_eq!(
                price(&strip, model, invalid),
                Err(EnergyError::InvalidTerms)
            );
        }
        let tiny = price_vols(&strip, model, [1., 0.5, 0.5], &[D::from_value(1e-200); 3]).unwrap();
        let scale = if model == EnergySpreadOptionModel::Bachelier {
            1.
        } else {
            100.
        };
        assert_close(
            tiny.val / 1e-200,
            scale * 0.0_f64.norm_pdf(),
            1e-12,
            "tiny 3-leg spread",
        );
        let hedge = price(&strip, model, [1.0; 3]).unwrap();
        assert_eq!(hedge.val, 0.0);
        assert_eq!(hedge.d1, [0.0]);
        assert_eq!(hedge.d2, [[0.0]]);
        // The first two legs coincide, reducing this to a zero-strike exchange option.
        for rho in [-1.0, 1.0 - 1e-8] {
            let pv = price(&strip, model, [1.0, rho, rho]).unwrap();
            let sd = 0.2 * (2.0 * (1.0 - rho)).sqrt();
            let (value, delta) = if model == EnergySpreadOptionModel::Bachelier {
                (sd / std::f64::consts::TAU.sqrt(), 0.0)
            } else {
                let delta = 2.0 * (0.5 * sd).norm_cdf() - 1.0;
                (100.0 * delta, delta)
            };
            assert_close(pv.val, value, 2e-10, "exchange option");
            assert_close(pv.d1[0], delta, 2e-12, "exchange option delta");
            assert_close(pv.d2[0][0], 0.0, 1e-12, "exchange option gamma");
        }
    }

    // Rounding the two sub-baskets to the same level does not make
    // them identical. At a unit strike the projection retains time value.
    let mut period = offset.periods()[0].clone();
    period.strike.amount = D::one();
    let residual = DatedEnergySpreadStripOption::new(
        offset.legs,
        "USD",
        offset.strike_bridge,
        offset.strike_fx,
        vec![period],
    )
    .unwrap();
    let p = price_vols(
        &residual,
        EnergySpreadOptionModel::BjerksundStensland,
        [1.; 3],
        &[D::one(); 3],
    )
    .unwrap();
    assert_close(
        p.val,
        1_f64.norm_cdf() - 0.5,
        1e-14,
        "small basket residual",
    );

    // At pairwise correlation -1/2, equal normal exposures sum to a constant.
    let mut atm = strip.periods()[0].clone();
    atm.strike.amount = D::from_value(300.0);
    let mut leg = legs[0].clone();
    leg.signed_weight = 1.0;
    let balanced = DatedEnergySpreadStripOption::new(
        vec![leg; 3],
        "USD",
        strip.strike_bridge,
        strip.strike_fx,
        vec![atm],
    )
    .unwrap();
    let hedge = price_vols(
        &balanced,
        EnergySpreadOptionModel::Bachelier,
        [-0.5; 3],
        &[D::from_value(0.97); 3],
    )
    .unwrap();
    assert_eq!(hedge.val, 0.0);

    // Two co-moving positive legs give exactly one Black call.
    let mut period = strip.periods()[0].clone();
    period.leg_fixing_dates.pop();
    period.strike.amount = D::from_value(100.0);
    let basket = DatedEnergySpreadStripOption::new(
        legs[..2].to_vec(),
        "USD",
        strip.strike_bridge,
        strip.strike_fx,
        vec![period],
    )
    .unwrap();
    let pv = price(&basket, EnergySpreadOptionModel::Kirk, [1.0; 3]).unwrap();
    assert_close(
        pv.val,
        100.0 * (2.0 * 0.1_f64.norm_cdf() - 1.0),
        1e-12,
        "one basket",
    );
    assert_close(pv.d1[0], 0.1_f64.norm_cdf(), 1e-12, "one basket delta");

    // A tiny volatile leg can dominate the second moment in either input order.
    let mut asym = basket.clone();
    for weight in [1e-10, 1e-12] {
        let high = D::variable(7.0, 0);
        let low = D::from_value(0.2);
        let var = ((high * high).exp_m1() * weight * weight + (low * low).exp_m1())
            / (1.0 + weight).powi(2);
        let f = D::variable(100.0, 0) * (1.0 + weight);
        let reference = ql_vol::black76_undiscounted(
            f,
            D::from_value(100.0),
            var.ln_1p().sqrt(),
            D::one(),
            true,
        );
        for (weights, vols) in [([weight, 1.0], [high, low]), ([1.0, weight], [low, high])] {
            for (leg, w) in asym.legs.iter_mut().zip(weights) {
                leg.signed_weight = w;
            }
            let pv = price_vols(&asym, EnergySpreadOptionModel::Kirk, [0.0; 3], &vols).unwrap();
            assert_close(pv.val, reference.val, 1e-11, "basket");
            assert_close(pv.d1[0], reference.d1[0], 1e-10, "basket gradient");
            assert_close(pv.d2[0][0], reference.d2[0][0], 1e-9, "basket Hessian");
        }
    }
    // A zero volatility can still carry sensitivity through covariance with a live leg.
    let two_leg = |strike| {
        let mut period = strip.periods()[0].clone();
        period.leg_fixing_dates.pop();
        period.strike.amount = D::from_value(strike);
        let mut positive = legs[0].clone();
        positive.signed_weight = 1.0;
        DatedEnergySpreadStripOption::new(
            vec![positive, legs[2].clone()],
            "USD",
            strip.strike_bridge,
            strip.strike_fx,
            vec![period],
        )
        .unwrap()
    };
    // A projected zero-time leg needs its forward but no volatility.
    let dated = two_leg(0.0);
    let mut period = dated.periods()[0].clone();
    period.leg_fixing_dates[0] = today;
    let spot_leg = DatedEnergySpreadStripOption::new(
        dated.legs,
        "USD",
        dated.strike_bridge,
        dated.strike_fx,
        vec![period],
    )
    .unwrap();
    let value = price(&spot_leg, EnergySpreadOptionModel::Kirk, [0.5; 3]).unwrap();
    assert_close(
        value.val,
        100. * (2. * 0.1_f64.norm_cdf() - 1.),
        1e-12,
        "one live leg",
    );

    let pv = price_vols(
        &two_leg(0.0),
        EnergySpreadOptionModel::Bachelier,
        [0.5; 3],
        &[D::variable(0.0, 0), D::from_value(0.2)],
    )
    .unwrap();
    assert_close(
        pv.d1[0],
        -0.5 * 0.0_f64.norm_pdf(),
        1e-12,
        "zero-volatility vega",
    );

    // A deterministic lognormal leg reduces to a one-asset option even when differentiated.
    let shifted = two_leg(50.0);
    for model in [
        EnergySpreadOptionModel::Kirk,
        EnergySpreadOptionModel::BjerksundStensland,
    ] {
        // The common forward seed moves both legs. The additional seed
        // on a zero volatility changes the Margrabe width by -rho.
        let first = D::variable(0., 0);
        let second = D::from_value(0.2);
        for vols in [[first, second], [second, first]] {
            let price = price_vols(&two_leg(0.), model, [0.5; 3], &vols).unwrap();
            let width = (first * first - first * 0.2 + 0.04).sqrt();
            let expected = D::variable(100., 0) * ((width * 0.5).norm_cdf() * 2. - 1.);
            assert_close(
                price.d1[0],
                expected.d1[0],
                1e-12,
                "zero lognormal volatility",
            );
            assert_close(
                price.d2[0][0],
                expected.d2[0][0],
                1e-11,
                "zero volatility curvature",
            );
        }
        let price_at = |vol| {
            price_vols(&shifted, model, [0.5; 3], &[vol, D::from_value(0.6)])
                .unwrap()
                .val
        };
        assert_eq!(price_at(D::variable(0.0, 0)), price_at(D::zero()));
    }

    // The leg list is public, but each period retains its original fixing dates.
    for len in [2, 4] {
        strip.legs.resize(len, legs[0].clone());
        assert_eq!(
            price(&strip, EnergySpreadOptionModel::Kirk, [1.0; 3]),
            Err(EnergyError::InvalidTerms)
        );
    }
}

#[test]
fn dated_energy_apo_matches_quantlib_turnbull_wakeman_and_lifecycle_ad() {
    let today = Date::from_ymd(2026, 5, 15).unwrap();
    let dc = DayCounter::Act365Fixed;
    let idx = EnergyIndex::new(
        "WTI",
        "USD",
        EnergyUnit::Barrel,
        EnergyPriceDomain::StrictlyPositive,
    )
    .unwrap();
    let bbl = StandardCommodityUnit::Native(EnergyUnit::Barrel);

    // Build exact forward levels `80 * exp((0.04 - 0.01) * t)` matching `scratch/tw_ref.cpp`:
    let d_past1 = Date::from_ymd(2026, 3, 16).unwrap();
    let d_past2 = Date::from_ymd(2026, 4, 15).unwrap();
    let future_dates: Vec<Date> = [30, 60, 90, 120]
        .iter()
        .map(|&days| Date::from_days(today.days() + days))
        .collect();
    let pay_date = *future_dates.last().unwrap();

    let mut crv_dates = vec![today];
    let mut crv_levels = vec![80.0];
    for &fd in &future_dates {
        let t = dc.year_fraction(today, fd, None, None);
        crv_dates.push(fd);
        crv_levels.push(80.0 * (0.03 * t).exp());
    }
    let fwd_crv = DatedCommodityPrices::new(
        idx.clone(),
        crv_dates,
        crv_levels,
        EnergyExtrapolation::Flat,
    )
    .unwrap();
    let hist = EnergyFixings::new(idx.clone(), vec![(d_past1, 84.0), (d_past2, 86.0)]).unwrap();
    let disc = FlatForwardCurve::with_day_counter(today, 0.04, dc.clone());
    let leg_mkt = EnergyLegMarket {
        index: Some(EnergyIndexMarket {
            history: Some(&hist),
            forward: Some(&fwd_crv),
            today: TodayFixing::Forecast,
        }),
        discount_currency: "USD",
        discount: &disc,
        discount_clock: &dc,
    };
    let val_dates = SwapValuationDates {
        settlement: today,
        npv_date: today,
        include_settlement_payments: false,
    };

    // 1. Unseasoned Call (`K = 82.0`) vs C++ `TurnbullWakemanAsianEngine`: `3.0752100673688245`
    let unseasoned_obs: Vec<EnergyObservation> = future_dates
        .iter()
        .map(|&d| EnergyObservation {
            delivery_date: d,
            fixing_date: d,
            weight: 1.0,
        })
        .collect();
    let apo_unseasoned = DatedEnergyAveragePriceOption::new(
        idx.clone(),
        None,
        "USD",
        EnergyFxTiming::Valuation,
        CommodityPhysicalBridge::SameDimension,
        CommodityPhysicalBridge::SameDimension,
        vec![DatedEnergyApoPeriod {
            start: future_dates[0],
            end: pay_date,
            payment_date: pay_date,
            quantity: 1.0,
            quantity_unit: bbl,
            observations: unseasoned_obs.clone(),
            strike: CommodityMoneyQuote::new(82.0, "USD", bbl).unwrap(),
            option_type: OptionType::Call,
        }],
    )
    .unwrap();
    let tw_call = apo_unseasoned
        .price(
            today,
            "USD",
            &leg_mkt,
            val_dates,
            today,
            &dc,
            EnergyApoModel::turnbull_wakeman(),
            |_, _, _| Ok(0.30),
            |_| Ok(1.0),
        )
        .unwrap();
    assert_close(tw_call.npv, 3.0752100673688245, 1e-12, "TW_UNSEASONED_CALL");

    // Compare Vorst & Exact 3-Moment Shifted Lognormal on the same unseasoned APO:
    let vorst_call = apo_unseasoned
        .price(
            today,
            "USD",
            &leg_mkt,
            val_dates,
            today,
            &dc,
            EnergyApoModel::vorst(),
            |_, _, _| Ok(0.30),
            |_| Ok(1.0),
        )
        .unwrap();
    let m3_call = apo_unseasoned
        .price(
            today,
            "USD",
            &leg_mkt,
            val_dates,
            today,
            &dc,
            EnergyApoModel::exact_moment_matched_lognormal(),
            |_, _, _| Ok(0.30),
            |_| Ok(1.0),
        )
        .unwrap();
    assert!((vorst_call.npv - tw_call.npv).abs() < 0.03);
    assert!((m3_call.npv - tw_call.npv).abs() < 0.01);

    // 2. Seasoned Put (2 past fixings summing to 170.0, 4 future fixings, K = 83.0) vs C++ `3.0403786100653161`:
    let mut seasoned_obs = vec![
        EnergyObservation {
            delivery_date: d_past1,
            fixing_date: d_past1,
            weight: 1.0,
        },
        EnergyObservation {
            delivery_date: d_past2,
            fixing_date: d_past2,
            weight: 1.0,
        },
    ];
    seasoned_obs.extend(unseasoned_obs);
    let apo_seasoned = DatedEnergyAveragePriceOption::new(
        idx.clone(),
        None,
        "USD",
        EnergyFxTiming::Valuation,
        CommodityPhysicalBridge::SameDimension,
        CommodityPhysicalBridge::SameDimension,
        vec![DatedEnergyApoPeriod {
            start: d_past1,
            end: pay_date,
            payment_date: pay_date,
            quantity: 1.0,
            quantity_unit: bbl,
            observations: seasoned_obs.clone(),
            strike: CommodityMoneyQuote::new(83.0, "USD", bbl).unwrap(),
            option_type: OptionType::Put,
        }],
    )
    .unwrap();
    let tw_seasoned_put = apo_seasoned
        .price(
            today,
            "USD",
            &leg_mkt,
            val_dates,
            today,
            &dc,
            EnergyApoModel::turnbull_wakeman(),
            |_, _, _| Ok(0.30),
            |_| Ok(1.0),
        )
        .unwrap();
    assert_eq!(tw_seasoned_put.periods[0].realized_count, 2);
    assert_eq!(tw_seasoned_put.periods[0].future_count, 4);
    assert_close(
        tw_seasoned_put.periods[0].realized_prefix_average,
        170.0 / 6.0,
        1e-13,
        "Seasoned prefix average",
    );
    assert_close(
        tw_seasoned_put.npv,
        3.0403786100653161,
        1e-12,
        "TW_SEASONED_PUT",
    );

    // 3. Guaranteed ITM / OTM when `effective_strike <= 0` (`K = 25.0 < 170/6 = 28.333...`):
    let apo_deep = DatedEnergyAveragePriceOption::new(
        idx.clone(),
        None,
        "USD",
        EnergyFxTiming::Valuation,
        CommodityPhysicalBridge::SameDimension,
        CommodityPhysicalBridge::SameDimension,
        vec![
            DatedEnergyApoPeriod {
                start: d_past1,
                end: pay_date,
                payment_date: pay_date,
                quantity: 10.0,
                quantity_unit: bbl,
                observations: seasoned_obs.clone(),
                strike: CommodityMoneyQuote::new(25.0, "USD", bbl).unwrap(),
                option_type: OptionType::Call,
            },
            DatedEnergyApoPeriod {
                start: d_past1,
                end: pay_date,
                payment_date: pay_date,
                quantity: 10.0,
                quantity_unit: bbl,
                observations: seasoned_obs,
                strike: CommodityMoneyQuote::new(25.0, "USD", bbl).unwrap(),
                option_type: OptionType::Put,
            },
        ],
    )
    .unwrap();
    let deep_res = apo_deep
        .price(
            today,
            "USD",
            &leg_mkt,
            val_dates,
            today,
            &dc,
            EnergyApoModel::exact_moment_matched_lognormal(),
            |_, _, _| Ok(0.30),
            |_| Ok(1.0),
        )
        .unwrap();
    let df_pay = disc.discount_factor(dc.year_fraction(today, pay_date, None, None));
    assert_close(
        deep_res.periods[0].local_pv,
        10.0 * df_pay * (deep_res.periods[0].total_expected_average - 25.0),
        1e-12,
        "Guaranteed ITM Call PV",
    );
    assert_eq!(deep_res.periods[1].local_pv, 0.0);

    // 4. Dual2<4> and TapeVar sensitivities on Heat-Rate Spark Spread + Exact Moment-Matched APO!
    // Variables: [gas_price_mmbtu = 3.20, strike_eur_mwh = 24.0, vol = 0.35, eur_per_usd = 0.92]
    let gas_idx = EnergyIndex::new(
        "HENRY_HUB",
        "USD",
        EnergyUnit::MegawattHour,
        EnergyPriceDomain::StrictlyPositive,
    )
    .unwrap();
    let mwh = StandardCommodityUnit::Native(EnergyUnit::MegawattHour);
    let mmbtu = StandardCommodityUnit::MmbtuIt;
    let heat_bridge = CommodityPhysicalBridge::heat_rate(mmbtu, mwh, 7.5).unwrap();
    assert_close(
        heat_bridge.price_factor_in(mmbtu, mwh).unwrap(),
        7.5,
        1e-15,
        "HeatRate MMBtu -> MWh price factor",
    );

    let eval_apo_generic = |p: [Dual2<4>; 4]| -> DatedEnergyApoValue<Dual2<4>> {
        let g_crv = DatedCommodityPrices::from_price_unit(
            gas_idx.clone(),
            mmbtu,
            vec![today, future_dates[0], future_dates[1], pay_date],
            vec![p[0], p[0] * 1.02, p[0] * 1.04, p[0] * 1.05],
            EnergyExtrapolation::Flat,
        )
        .unwrap();
        let eur_disc = FlatForwardCurve::with_day_counter(today, Dual2::from_f64(0.03), dc.clone());
        let lm = EnergyLegMarket {
            index: Some(EnergyIndexMarket {
                history: None,
                forward: Some(&g_crv),
                today: TodayFixing::Forecast,
            }),
            discount_currency: "EUR",
            discount: &eur_disc,
            discount_clock: &dc,
        };
        let apo = DatedEnergyAveragePriceOption::new(
            gas_idx.clone(),
            None,
            "EUR",
            EnergyFxTiming::Fixing,
            CommodityPhysicalBridge::SameDimension,
            heat_bridge,
            vec![DatedEnergyApoPeriod {
                start: future_dates[0],
                end: pay_date,
                payment_date: pay_date,
                quantity: 500.0,
                quantity_unit: mwh,
                observations: vec![
                    EnergyObservation {
                        delivery_date: future_dates[0],
                        fixing_date: future_dates[0],
                        weight: 1.0,
                    },
                    EnergyObservation {
                        delivery_date: future_dates[1],
                        fixing_date: future_dates[1],
                        weight: 1.0,
                    },
                ],
                // Strike quoted in EUR per MmbtuIt converted via 7.5 MmbtuIt / MWh!
                strike: CommodityMoneyQuote::new(p[1] / 7.5, "EUR", mmbtu).unwrap(),
                option_type: OptionType::Call,
            }],
        )
        .unwrap();
        apo.price(
            today,
            "EUR",
            &lm,
            val_dates,
            today,
            &dc,
            EnergyApoModel::ExactMomentMatchedShiftedLognormal {
                decorrelation_decay: Dual2::from_f64(0.15),
            },
            |_, _, _| Ok(p[2]),
            |_| Ok(p[3]),
        )
        .unwrap()
    };

    let base_q = [3.20, 9.50, 0.35, 0.92];
    let q_d2: [Dual2<4>; 4] = std::array::from_fn(|i| Dual2::variable(base_q[i], i));
    let full_d2 = eval_apo_generic(q_d2);
    assert_close(
        full_d2.periods[0].converted_strike.val,
        9.50,
        1e-13,
        "HeatRate converted_strike == 9.50",
    );
    let res_d2 = full_d2.npv;

    // TapeVar evaluation on same setup:
    let guard = TapeScope::guard_with_capacity(4096);
    let q_tv: [TapeVar; 4] =
        std::array::from_fn(|i| TapeScope::with_active(|t| t.input(base_q[i])));
    let g_crv_tv = DatedCommodityPrices::from_price_unit(
        gas_idx.clone(),
        mmbtu,
        vec![today, future_dates[0], future_dates[1], pay_date],
        vec![q_tv[0], q_tv[0] * 1.02, q_tv[0] * 1.04, q_tv[0] * 1.05],
        EnergyExtrapolation::Flat,
    )
    .unwrap();
    let eur_disc_tv =
        FlatForwardCurve::with_day_counter(today, TapeVar::from_f64(0.03), dc.clone());
    let lm_tv = EnergyLegMarket {
        index: Some(EnergyIndexMarket {
            history: None,
            forward: Some(&g_crv_tv),
            today: TodayFixing::Forecast,
        }),
        discount_currency: "EUR",
        discount: &eur_disc_tv,
        discount_clock: &dc,
    };
    let apo_tv = DatedEnergyAveragePriceOption::new(
        gas_idx.clone(),
        None,
        "EUR",
        EnergyFxTiming::Fixing,
        CommodityPhysicalBridge::SameDimension,
        heat_bridge,
        vec![DatedEnergyApoPeriod {
            start: future_dates[0],
            end: pay_date,
            payment_date: pay_date,
            quantity: 500.0,
            quantity_unit: mwh,
            observations: vec![
                EnergyObservation {
                    delivery_date: future_dates[0],
                    fixing_date: future_dates[0],
                    weight: 1.0,
                },
                EnergyObservation {
                    delivery_date: future_dates[1],
                    fixing_date: future_dates[1],
                    weight: 1.0,
                },
            ],
            strike: CommodityMoneyQuote::new(q_tv[1] / 7.5, "EUR", mmbtu).unwrap(),
            option_type: OptionType::Call,
        }],
    )
    .unwrap();
    let npv_tv = apo_tv
        .price(
            today,
            "EUR",
            &lm_tv,
            val_dates,
            today,
            &dc,
            EnergyApoModel::ExactMomentMatchedShiftedLognormal {
                decorrelation_decay: TapeVar::from_f64(0.15),
            },
            |_, _, _| Ok(q_tv[2]),
            |_| Ok(q_tv[3]),
        )
        .unwrap()
        .npv;
    let adj = TapeScope::gradient_from(npv_tv);
    let grad_tv: [f64; 4] = std::array::from_fn(|i| adj.gradient(q_tv[i]));
    let mut stopped: ArenaTape<f64> = guard.stop().expect("tape");
    stopped.clear();
    drop(stopped);

    assert_close(
        npv_tv.val(),
        res_d2.val,
        1e-11,
        "APO TapeVar vs Dual2 primal",
    );
    let h = 5e-4;
    for i in 0..4 {
        let mut up = base_q;
        let mut dn = base_q;
        up[i] += h;
        dn[i] -= h;
        let f_up = eval_apo_generic(up.map(Dual2::from_f64)).npv.val;
        let f_dn = eval_apo_generic(dn.map(Dual2::from_f64)).npv.val;
        let g_fd = (f_up - f_dn) / (2.0 * h);
        let h_fd = (f_up - 2.0 * res_d2.val + f_dn) / (h * h);
        assert_close(
            res_d2.d1[i],
            g_fd,
            1e-5 * g_fd.abs().max(1.0),
            "APO Dual2 grad vs FD",
        );
        assert_close(
            grad_tv[i],
            res_d2.d1[i],
            1e-9 * g_fd.abs().max(1.0),
            "APO TapeVar vs Dual2",
        );
        assert_close(
            res_d2.d2[i][i],
            h_fd,
            1e-3 * h_fd.abs().max(1.0),
            "APO Dual2 Hessian vs FD",
        );
    }

    // Verify TapeScope::rollback_on_err on invalid correlation in spread option!
    let guard = TapeScope::guard_with_capacity(256);
    let v = TapeScope::with_active(|t| t.input(95.0));
    let ops_before = TapeScope::with_active(|t| t.ops.len());
    let bad = bjerksund_stensland_spread_option(
        v,
        TapeVar::from_f64(75.0),
        TapeVar::from_f64(10.0),
        TapeVar::from_f64(0.30),
        TapeVar::from_f64(0.28),
        TapeVar::from_f64(1.25), // invalid rho > 1
        TapeVar::from_f64(0.98),
        0.5,
        0.5,
        OptionType::Call,
    );
    assert_eq!(bad, Err(EnergyError::InvalidTerms));
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops_before);
    let overflow = bjerksund_stensland_spread_option(
        v,
        TapeVar::one(),
        TapeVar::zero(),
        TapeVar::zero(),
        TapeVar::zero(),
        TapeVar::zero(),
        TapeVar::from_f64(f64::MAX),
        1.0,
        1.0,
        OptionType::Call,
    );
    assert_eq!(overflow, Err(EnergyError::InvalidValue));
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops_before);
    let mut stopped = guard.stop().expect("tape");
    stopped.clear();
    drop(stopped);
}

#[test]
fn physical_density_keeps_representable_conversions_and_rejects_overflow() {
    let mt = EnergyUnit::MetricTonne.into();
    let bbl = EnergyUnit::Barrel.into();
    let density = CommodityPhysicalBridge::barrels_per_metric_tonne(f64::MAX).unwrap();
    assert_eq!(density.units_in(mt, bbl).unwrap(), f64::MAX);
    assert!((density.units_in(bbl, mt).unwrap() * f64::MAX - 1.).abs() < 1e-15);
    assert!(CommodityPhysicalBridge::barrels_per_metric_tonne(1e-310).is_err());
}

#[test]
fn red_team_heat_rate_subdims_small_vol_apo_hessian_and_swap_rollback() {
    let mwh = StandardCommodityUnit::Native(EnergyUnit::MegawattHour);
    let kwh = StandardCommodityUnit::Native(EnergyUnit::KilowattHour);
    let bbl = StandardCommodityUnit::Native(EnergyUnit::Barrel);
    let mt = StandardCommodityUnit::Native(EnergyUnit::MetricTonne);
    let mmbtu = StandardCommodityUnit::MmbtuIt;
    let therm = StandardCommodityUnit::UsTherm;

    // 1. HeatRate sub-dimensions: exact fuel_per_output across thermal <-> electrical and rejection of same-subdim!
    assert_eq!(
        CommodityPhysicalBridge::heat_rate(mmbtu, therm, 10.0),
        Err(EnergyError::InvalidTerms)
    );
    assert_eq!(
        CommodityPhysicalBridge::heat_rate(mwh, kwh, 1000.0),
        Err(EnergyError::InvalidTerms)
    );
    assert_eq!(
        (CommodityPhysicalBridge::HeatRate {
            fuel_unit: mmbtu,
            output_unit: therm,
            fuel_per_output: 10.0,
        })
        .validate(),
        Err(EnergyError::InvalidTerms)
    );

    let hb = CommodityPhysicalBridge::heat_rate(mmbtu, mwh, 7.5).unwrap();
    assert_close(
        hb.price_factor_in(mmbtu, mwh).unwrap(),
        7.5,
        1e-15,
        "mmbtu->mwh",
    );
    assert_close(
        hb.price_factor_in(mwh, mmbtu).unwrap(),
        1.0 / 7.5,
        1e-15,
        "mwh->mmbtu",
    );
    assert_close(
        hb.units_in(mmbtu, mwh).unwrap(),
        1.0 / 7.5,
        1e-15,
        "units mmbtu->mwh",
    );
    assert_close(
        hb.price_factor_in(therm, kwh).unwrap(),
        7.5 * (mmbtu.units_in(therm).unwrap() / 1_000.0),
        1e-15,
        "therm->kwh",
    );
    assert_close(
        hb.units_in(mwh, kwh).unwrap(),
        1_000.0,
        1e-15,
        "same-subdim mwh->kwh",
    );
    assert_eq!(hb.units_in(bbl, mwh), Err(EnergyError::IncompatibleUnits));
    let coal_hb = CommodityPhysicalBridge::heat_rate(mt, mwh, 0.4).unwrap();
    assert_eq!(
        coal_hb.units_in(mmbtu, mwh),
        Err(EnergyError::IncompatibleUnits)
    );

    // 2. Small-vol / small-skew APO Dual2 gradient & Hessian + Call-Put parity (both <= 1e-4 and > 1e-4 skew)!
    let today = Date::from_ymd(2026, 5, 15).unwrap();
    let d1 = Date::from_days(today.days() + 30);
    let d2 = Date::from_days(today.days() + 60);
    let d3 = Date::from_days(today.days() + 90);
    let dc = DayCounter::Act365Fixed;
    let val_dates = SwapValuationDates::at(today);
    let idx = EnergyIndex::new(
        "WTI",
        "USD",
        EnergyUnit::Barrel,
        EnergyPriceDomain::StrictlyPositive,
    )
    .unwrap();

    for &vol0 in &[1.5e-4, 2.5e-3] {
        for opt_type in [OptionType::Call, OptionType::Put] {
            let eval_d2 = |p: [Dual2<3>; 3], model: EnergyApoModel<Dual2<3>>, ot: OptionType| {
                let crv = DatedCommodityPrices::new(
                    idx.clone(),
                    vec![today, d1, d2, d3],
                    vec![p[0], p[0] * 1.01, p[0] * 1.02, p[0] * 1.03],
                    EnergyExtrapolation::Flat,
                )
                .unwrap();
                let disc =
                    FlatForwardCurve::with_day_counter(today, Dual2::from_f64(0.03), dc.clone());
                let lm = EnergyLegMarket {
                    index: Some(EnergyIndexMarket {
                        history: None,
                        forward: Some(&crv),
                        today: TodayFixing::Forecast,
                    }),
                    discount_currency: "USD",
                    discount: &disc,
                    discount_clock: &dc,
                };
                let apo = DatedEnergyAveragePriceOption::new(
                    idx.clone(),
                    None,
                    "USD",
                    EnergyFxTiming::Valuation,
                    CommodityPhysicalBridge::SameDimension,
                    CommodityPhysicalBridge::SameDimension,
                    vec![DatedEnergyApoPeriod {
                        start: d1,
                        end: d3,
                        payment_date: d3,
                        quantity: 100.0,
                        quantity_unit: bbl,
                        observations: vec![
                            EnergyObservation {
                                delivery_date: d1,
                                fixing_date: d1,
                                weight: 1.0,
                            },
                            EnergyObservation {
                                delivery_date: d2,
                                fixing_date: d2,
                                weight: 2.0,
                            },
                            EnergyObservation {
                                delivery_date: d3,
                                fixing_date: d3,
                                weight: 3.0,
                            },
                        ],
                        strike: CommodityMoneyQuote::new(p[1], "USD", bbl).unwrap(),
                        option_type: ot,
                    }],
                )
                .unwrap();
                apo.price(
                    today,
                    "USD",
                    &lm,
                    val_dates,
                    today,
                    &dc,
                    model,
                    |_, _, _| Ok(p[2]),
                    |_| Ok(Dual2::one()),
                )
                .unwrap()
            };

            let base = [80.0, 81.866, vol0];
            let p_var: [Dual2<3>; 3] = std::array::from_fn(|i| Dual2::variable(base[i], i));
            let m_exact = EnergyApoModel::ExactMomentMatchedShiftedLognormal {
                decorrelation_decay: Dual2::from_f64(0.10),
            };
            let v_opt = eval_d2(p_var, m_exact, opt_type);

            if opt_type == OptionType::Call {
                let v_put = eval_d2(p_var, m_exact, OptionType::Put);
                let df = (-0.03 * dc.year_fraction(today, d3, None, None)).exp();
                let parity_want = (v_opt.periods[0].total_expected_average
                    - v_opt.periods[0].converted_strike)
                    * (100.0 * df);
                let diff = v_opt.npv - v_put.npv;
                assert_close(diff.val, parity_want.val, 1e-11, "APO small-vol parity");
                for k in 0..3 {
                    assert_close(diff.d1[k], parity_want.d1[k], 1e-10, "APO parity d1");
                    assert_close(diff.d2[k][k], parity_want.d2[k][k], 1e-8, "APO parity d2");
                }
            }

            let steps = [1e-4, 1e-4, vol0 * 0.02];
            for i in 0..3 {
                let h = steps[i];
                let mut up = base;
                let mut dn = base;
                up[i] += h;
                dn[i] -= h;
                let f_up = eval_d2(up.map(Dual2::from_f64), m_exact, opt_type).npv.val;
                let f_dn = eval_d2(dn.map(Dual2::from_f64), m_exact, opt_type).npv.val;
                let g_fd = (f_up - f_dn) / (2.0 * h);
                let h_fd = (f_up - 2.0 * v_opt.npv.val + f_dn) / (h * h);
                assert!(v_opt.npv.d1[i].is_finite() && v_opt.npv.d2[i][i].is_finite());
                assert_close(
                    v_opt.npv.d1[i],
                    g_fd,
                    5e-5 * g_fd.abs().max(1e-3),
                    "Small-vol ExactM3 grad vs FD",
                );
                assert_close(
                    v_opt.npv.d2[i][i],
                    h_fd,
                    2e-3 * h_fd.abs().max(1e-2),
                    "Small-vol ExactM3 Hessian vs FD",
                );
            }

            // TurnbullWakeman small-vol Dual2 check via exp_m1 + ln_1p:
            let tw = eval_d2(
                p_var,
                EnergyApoModel::TurnbullWakeman {
                    decorrelation_decay: Dual2::from_f64(0.10),
                },
                opt_type,
            );
            assert!(tw.npv.d1[2].is_finite() && tw.npv.d2[2][2].is_finite());
        }
    }

    // 3. DatedEnergySwap rolls back the tape on a mid-evaluation error.
    let guard = TapeScope::guard_with_capacity(512);
    let px_tv = TapeScope::with_active(|t| t.input(80.0));
    let crv_tv = DatedCommodityPrices::new(
        idx.clone(),
        vec![today, d1, d3],
        vec![px_tv, px_tv * 1.02, px_tv * 1.04],
        EnergyExtrapolation::Flat,
    )
    .unwrap();
    let disc_tv = FlatForwardCurve::new(today, TapeVar::from_f64(0.03));
    let swap_tv = DatedEnergySwap::new(
        EnergyLeg {
            price: EnergyPrice::Fixed(EnergyUnitPrice {
                amount: px_tv,
                currency: "USD".into(),
                unit: EnergyUnit::Barrel,
            }),
            payment_currency: "USD".into(),
            price_fx: EnergyFxTiming::Valuation,
        },
        EnergyLeg {
            price: EnergyPrice::Indexed {
                index: idx,
                basis: None,
            },
            payment_currency: "EUR".into(),
            price_fx: EnergyFxTiming::Valuation,
        },
        vec![EnergyDeliveryPeriod {
            start: d1,
            end: d3,
            quantity: 100.0,
            unit: EnergyUnit::Barrel,
            pay: EnergyLegPeriod {
                payment_date: d3,
                observations: vec![EnergyObservation {
                    delivery_date: d1,
                    fixing_date: d1,
                    weight: 1.0,
                }],
            },
            receive: EnergyLegPeriod {
                payment_date: d3,
                observations: vec![EnergyObservation {
                    delivery_date: d1,
                    fixing_date: d1,
                    weight: 1.0,
                }],
            },
        }],
    )
    .unwrap();
    let mkt_tv = EnergyMarket {
        as_of: today,
        report_currency: "USD",
        pay: Some(EnergyLegMarket {
            index: None,
            discount_currency: "USD",
            discount: &disc_tv,
            discount_clock: &dc,
        }),
        receive: Some(EnergyLegMarket {
            index: Some(EnergyIndexMarket {
                history: None,
                forward: Some(&crv_tv),
                today: TodayFixing::Forecast,
            }),
            discount_currency: "EUR",
            discount: &disc_tv,
            discount_clock: &dc,
        }),
    };
    let ops_before = TapeScope::with_active(|t| t.ops.len());
    let swap_err = swap_tv.price(&mkt_tv, val_dates, |_| Ok(TapeVar::from_f64(-0.5)));
    assert_eq!(swap_err.unwrap_err(), EnergyError::InvalidFx);
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops_before);
    let mut stopped: ArenaTape<f64> = guard.stop().expect("tape");
    stopped.clear();
    drop(stopped);
}

#[test]
fn apo_zero_time_forecast_keeps_source_and_risk_but_has_no_variance() {
    type D = Dual2<1>;
    let today = Date::from_ymd(2025, 1, 1).unwrap();
    let expiry = today.add_days(365);
    let dc = DayCounter::Act365Fixed;
    for spot in [100., -10.] {
        let strike = (spot + 100.) / 2.;
        let idx =
            EnergyIndex::new("WTI", "USD", EnergyUnit::Barrel, EnergyPriceDomain::Signed).unwrap();
        let bbl = StandardCommodityUnit::Native(EnergyUnit::Barrel);
        let fwd = DatedCommodityPrices::new(
            idx.clone(),
            vec![today, expiry],
            vec![D::variable(spot, 0), D::from_value(100.)],
            EnergyExtrapolation::Reject,
        )
        .unwrap();
        let history = EnergyFixings::new(idx.clone(), vec![(today, spot)]).unwrap();
        let curve = FlatForwardCurve::new(today, D::zero());
        let market = |policy| EnergyLegMarket {
            index: Some(EnergyIndexMarket {
                history: Some(&history),
                forward: Some(&fwd),
                today: policy,
            }),
            discount_currency: "USD",
            discount: &curve,
            discount_clock: &dc,
        };
        let trade = DatedEnergyAveragePriceOption::new(
            idx,
            None,
            "USD",
            EnergyFxTiming::Valuation,
            CommodityPhysicalBridge::SameDimension,
            CommodityPhysicalBridge::SameDimension,
            vec![DatedEnergyApoPeriod {
                start: today,
                end: expiry,
                payment_date: expiry,
                quantity: 1.,
                quantity_unit: bbl,
                observations: [today, expiry]
                    .map(|day| EnergyObservation {
                        delivery_date: day,
                        fixing_date: day,
                        weight: 1.,
                    })
                    .to_vec(),
                strike: CommodityMoneyQuote::new(D::from_value(strike), "USD", bbl).unwrap(),
                option_type: OptionType::Call,
            }],
        )
        .unwrap();
        let price = |model, settle, market: &EnergyLegMarket<'_, D>| {
            trade.price(
                today,
                "USD",
                market,
                SwapValuationDates::at(settle),
                today,
                &dc,
                model,
                |_, t, _| {
                    if t == 0. {
                        Err(EnergyError::MissingMarket)
                    } else {
                        Ok(D::from_value(0.8))
                    }
                },
                |_| panic!("same currency"),
            )
        };
        let mut expired = market(TodayFixing::Require);
        expired.index = None;
        let value = price(EnergyApoModel::turnbull_wakeman(), expiry, &expired).unwrap();
        assert!(value.periods.is_empty());
        assert_eq!(value.npv.into_parts(), D::zero().into_parts());
        for model in [
            EnergyApoModel::turnbull_wakeman(),
            EnergyApoModel::vorst(),
            EnergyApoModel::exact_moment_matched_lognormal(),
            EnergyApoModel::bachelier(),
        ] {
            let known = price(model, today, &market(TodayFixing::Require)).unwrap();
            let projected = price(model, today, &market(TodayFixing::Forecast)).unwrap();
            let row = &projected.periods[0];
            assert_eq!((row.realized_count, row.future_count), (0, 2));
            assert_eq!(
                (
                    row.realized_prefix_average.val,
                    row.future_expected_average.val,
                    row.effective_strike.val
                ),
                (0., strike, strike)
            );
            // Half of one live ATM option. The zero-time forward shifts its strike.
            let (expected, delta) = if matches!(model, EnergyApoModel::Bachelier { .. }) {
                (0.4 * 0.0_f64.norm_pdf(), 0.25)
            } else {
                (
                    50. * (2. * 0.4_f64.norm_cdf() - 1.),
                    0.5 * (-0.4_f64).norm_cdf(),
                )
            };
            assert_close(known.npv.val, expected, 1e-12, "published spot");
            assert_close(projected.npv.val, expected, 1e-12, "projected spot");
            assert_close(known.npv.d1[0], 0., 1e-14, "frozen fixing");
            assert_close(projected.npv.d1[0], delta, 1e-13, "projected delta");
        }
    }
}

#[test]
fn dated_average_and_spread_options_retain_positive_time_value_across_units() {
    let today = Date::EPOCH;
    let expiry = today.add_days(365);
    let dc = DayCounter::Act365Fixed;
    let idx = EnergyIndex::new(
        "WTI",
        "USD",
        EnergyUnit::Barrel,
        EnergyPriceDomain::StrictlyPositive,
    )
    .unwrap();
    let unit = StandardCommodityUnit::Native(EnergyUnit::Barrel);
    let disc = FlatForwardCurve::with_day_counter(today, 0., dc.clone());
    for (f, v) in [
        (1e-150, 0.2),
        (1e150, 0.2),
        (100., 1e-20),
        (100., 1e-200),
        (100., 15.),
        (100., 30.),
        (100., 1e200),
    ] {
        let fwd = DatedCommodityPrices::new(
            idx.clone(),
            vec![today, expiry],
            vec![f, f],
            EnergyExtrapolation::Flat,
        )
        .unwrap();
        let market = EnergyLegMarket {
            index: Some(EnergyIndexMarket {
                history: None,
                forward: Some(&fwd),
                today: TodayFixing::Forecast,
            }),
            discount_currency: "USD",
            discount: &disc,
            discount_clock: &dc,
        };
        let apo = DatedEnergyAveragePriceOption::new(
            idx.clone(),
            None,
            "USD",
            EnergyFxTiming::Valuation,
            CommodityPhysicalBridge::SameDimension,
            CommodityPhysicalBridge::SameDimension,
            vec![DatedEnergyApoPeriod {
                start: expiry.add_days(-1),
                end: expiry,
                payment_date: expiry,
                quantity: 1.,
                quantity_unit: unit,
                observations: [expiry.add_days(-1), expiry]
                    .map(|delivery_date| EnergyObservation {
                        delivery_date,
                        fixing_date: expiry,
                        weight: 0.5,
                    })
                    .to_vec(),
                strike: CommodityMoneyQuote::new(f, "USD", unit).unwrap(),
                option_type: OptionType::Call,
            }],
        )
        .unwrap();
        let pv = |model| {
            apo.price(
                today,
                "USD",
                &market,
                SwapValuationDates::at(today),
                today,
                &dc,
                model,
                |_, _, _| Ok(v),
                |_| Ok(1.),
            )
            .unwrap()
            .npv
        };
        // Two deliveries fixed on the same day have a single shock.
        let black = ql_vol::black76_undiscounted(f, f, v, 1., true);
        for model in [
            EnergyApoModel::turnbull_wakeman(),
            EnergyApoModel::vorst(),
            EnergyApoModel::exact_moment_matched_lognormal(),
        ] {
            assert_close(pv(model) / black, 1., 1e-13, "one fixing");
        }
        assert_close(
            pv(EnergyApoModel::bachelier()) / v,
            0.0_f64.norm_pdf(),
            1e-14,
            "normal ATM",
        );
    }
    for (f2, k, v) in [
        (90., 10., 1e-20),
        (100., 1e-17, 1e-20),
        (100., -1e-17, 1e-20),
        (90., 10., 1e-200),
    ] {
        let black = ql_vol::black76_with_difference(100., f2 + k, 100. - f2 - k, v, 1., true);
        for price in [
            kirk_spread_option_dated::<f64>,
            bjerksund_stensland_spread_option::<f64>,
        ] {
            let actual = price(100., f2, k, v, 0., 0., 1., 1., 1., OptionType::Call).unwrap();
            assert_close(actual / black, 1., 1e-12, "deterministic second leg");
        }
    }
}

#[test]
fn energy_average_keeps_the_small_fixing_through_all_annual_volatility_models() {
    type D = Dual2<1>;
    let c = D::from_value;
    let today = Date::from_ymd(2025, 1, 1).unwrap();
    let expiry = today.add_days(365);
    let dc = DayCounter::Act365Fixed;
    let idx =
        EnergyIndex::new("WTI", "USD", EnergyUnit::Barrel, EnergyPriceDomain::Signed).unwrap();
    let bbl = StandardCommodityUnit::Native(EnergyUnit::Barrel);
    let fwd = DatedCommodityPrices::new(
        idx.clone(),
        vec![today, expiry],
        vec![D::variable(2., 0), c(2e20)],
        EnergyExtrapolation::Reject,
    )
    .unwrap();
    let history = EnergyFixings::new(idx.clone(), vec![(today, 2.)]).unwrap();
    let curve = FlatForwardCurve::new(today, c(0.));
    let trade = DatedEnergyAveragePriceOption::new(
        idx,
        None,
        "USD",
        EnergyFxTiming::Valuation,
        CommodityPhysicalBridge::SameDimension,
        CommodityPhysicalBridge::SameDimension,
        vec![DatedEnergyApoPeriod {
            start: today,
            end: expiry,
            payment_date: expiry,
            quantity: 1.,
            quantity_unit: bbl,
            observations: [today, expiry]
                .map(|day| EnergyObservation {
                    delivery_date: day,
                    fixing_date: day,
                    weight: 1.,
                })
                .to_vec(),
            strike: CommodityMoneyQuote::new(c(1e20), "USD", bbl).unwrap(),
            option_type: OptionType::Call,
        }],
    )
    .unwrap();
    for policy in [TodayFixing::Require, TodayFixing::Forecast] {
        let market = EnergyLegMarket {
            index: Some(EnergyIndexMarket {
                history: Some(&history),
                forward: Some(&fwd),
                today: policy,
            }),
            discount_currency: "USD",
            discount: &curve,
            discount_clock: &dc,
        };
        for model in [
            EnergyApoModel::turnbull_wakeman(),
            EnergyApoModel::vorst(),
            EnergyApoModel::exact_moment_matched_lognormal(),
            EnergyApoModel::bachelier(),
        ] {
            let value = trade
                .price(
                    today,
                    "USD",
                    &market,
                    SwapValuationDates::at(today),
                    today,
                    &dc,
                    model,
                    |_, _, _| Ok(c(1e-22)),
                    |_| panic!("same currency"),
                )
                .unwrap();
            assert_close(value.npv.val, 1., 1e-14, "one-dollar exercise margin");
            assert_close(
                value.npv.d1[0],
                if policy == TodayFixing::Forecast {
                    0.5
                } else {
                    0.
                },
                1e-14,
                "publication risk",
            );
        }
    }
}

#[test]
fn kluge_spread_identical_legs_keep_zero_value_and_tie_greeks() {
    let p = ExtOuWithJumpsParams::new(0., 0., 1., 0.4, 0., 0., 0., 2.);
    let engine = FdKlugeExtOuSpreadEngine::new();
    let identical = KlugeExtOuParams::new(p, p.ou_params(), 1.);
    for n in [10, 21, 30, 51] {
        let eur = FdKlugeExtOuSpreadSpec::european(OptionType::Call, 1., 0., 1., 0.)
            .with_grids(10, n, 3, n);
        let amer = FdKlugeExtOuSpreadSpec {
            exercise: FdExerciseStyle::American {
                start_time: 0.,
                maturity: 1.,
            },
            ..eur.clone()
        };
        let berm = FdKlugeExtOuSpreadSpec {
            exercise: FdExerciseStyle::Bermudan {
                exercise_times: vec![0.5, 1.],
            },
            ..eur.clone()
        };
        for spec in [&eur, &amer, &berm] {
            let res = engine.price(&identical, spec).unwrap();
            assert_eq!(res.npv, 0., "identical legs n={n}: {res:?}");
            assert_eq!([res.d_dx0, res.d_dy0, res.d_du0], [0., 0., 0.]);
        }
    }
}

#[test]
fn near_parallel_ou_factors_preserve_the_bermudan_exercise_bounds() {
    let p = ExtOuWithJumpsParams::new(0., 0., 1., 0.4, 0., 0., 0., 2.);
    let price = |power, rho: f64, kappa: f64, strike: f64, ng| {
        let model = KlugeExtOuParams::new(power, ExtendedOuParams::new(0., kappa, 0.4, 0.), rho);
        let spec = FdKlugeExtOuSpreadSpec {
            exercise: FdExerciseStyle::Bermudan {
                exercise_times: vec![0.5, 1.],
            },
            ..FdKlugeExtOuSpreadSpec::european(OptionType::Call, 1., strike, 1., 0.)
                .with_grids(10, 21, 11, ng)
        };
        let report = FdKlugeExtOuSpreadEngine::new()
            .price(&model, &spec)
            .unwrap();
        assert_eq!(
            report.npv,
            price_fd_kluge_ext_ou_spread(&model, &spec).unwrap()
        );
        report.npv
    };
    for rho in [
        std::f64::consts::FRAC_1_SQRT_2,
        0.99,
        0.9999,
        1_f64.next_down(),
        -0.95,
    ] {
        let european = |t| {
            let sd = p.ou_params().std_deviation(t);
            let d = sd * ((1. - rho) / 2.).sqrt();
            (0.5 * sd * sd).exp() * (2. * ql_math::norm_cdf(d) - 1.)
        };
        let a = european(0.5);
        let b = european(1.);
        // A single exercise can take either European, but never both.
        for ng in [21, 41] {
            let v = price(p, rho, 1., 0., ng);
            assert!((a.max(b)..=a + b).contains(&v), "{rho} {ng}: {a} {b} {v}");
        }
    }
    // Common Brownian motion with different decay speeds still leaves a spread.
    let v = price(p, 1., 2., 0., 21);
    assert!((0.04271685..=0.06657037).contains(&v), "{v}");
    for (rho, kappa, strike) in [(0.9, 1., 0.75), (0.99, 2., 1.)] {
        let v = price(p, rho, kappa, strike, 21);
        assert!(v >= 0., "{rho} {kappa} {strike}: {v}");
    }
    // Independent two-date control. At the first date, condition on
    // X-G and integrate the crossing of intrinsic and Margrabe
    // continuation over the independent X+G. Then integrate X-G.
    let boundary = std::f64::consts::FRAC_1_SQRT_2;
    let no_jump = price(p, boundary, 1., 0., 21);
    assert_close(no_jump, 0.09874665322, 8e-4, "two-date control");
    let almost = ExtOuWithJumpsParams {
        beta: 4.,
        jump_intensity: 1e-10,
        eta: 3.,
        ..p
    };
    assert_close(
        price(almost, boundary, 1., 0., 21),
        no_jump,
        1e-8,
        "vanishing jumps",
    );
    let active = ExtOuWithJumpsParams {
        jump_intensity: 0.5,
        ..almost
    };
    for rho in [boundary, 0.75] {
        let below = price(active, rho - 1e-9, 1., 0., 21);
        let above = price(active, rho + 1e-9, 1., 0., 21);
        assert_close(below, above, 1e-8, "continuous correlation");
    }

    // At rho=1 the payoff is exp(X) * (exp(Y)-1). At 0.5 the two
    // exercise alternatives are exponentials in X with a single crossing.
    // Integrate over X analytically, then over the first-date Erlang mixture.
    let target = 0.08611706647048449;
    let model = KlugeExtOuParams::new(active, active.ou_params(), 1.);
    let mut previous = f64::INFINITY;
    for (steps, n) in [(20, 21), (40, 41), (80, 61)] {
        let spec = FdKlugeExtOuSpreadSpec {
            exercise: FdExerciseStyle::Bermudan {
                exercise_times: vec![0.5, 1.],
            },
            ..FdKlugeExtOuSpreadSpec::european(OptionType::Call, 1., 0., 1., 0.)
                .with_grids(steps, n, n, n)
        };
        let v = price_fd_kluge_ext_ou_spread(&model, &spec).unwrap();
        let error = (v - target).abs();
        assert!(error < previous, "grid {n}, price {v}");
        previous = error;
    }
    assert!(previous < 0.0025);
}

#[test]
fn many_small_power_jumps_keep_their_continuous_probability_mass() {
    // Condition on an Erlang count, Poisson for beta=0 or negative binomial
    // with p=exp(-beta) and shape lambda/beta. Integrate each truncated
    // Erlang payoff with rates eta*exp(beta) and eta*exp(beta)-1.
    for (beta, eta, put, delta) in [
        (0., 5000., 0.013463759748996, -0.9843940606762),
        (1., 3160., 0.014077852700485, -0.98831491755535),
    ] {
        let power = ExtOuWithJumpsParams::new(0., 0., 0., 0., 0., beta, 5000., eta);
        let model = KlugeExtOuParams::new(power, power.ou_params(), 0.);
        let spec = FdKlugeExtOuSpreadSpec::european(OptionType::Put, 0., 2.7, 1., 0.);
        let res = FdKlugeExtOuSpreadEngine::new()
            .price(&model, &spec)
            .unwrap();
        assert_close(res.npv, put, 1e-10, "Erlang mixture put");
        assert_close(res.d_dx0, delta, 1e-9, "Erlang mixture power sensitivity");
    }
    // A unit quadrature step cannot advance near sqrt(lambda)=1e16.
    let power = ExtOuWithJumpsParams::new(0., 0., 0., 0., 0., 0., 1e32, 1e32);
    let model = KlugeExtOuParams::new(power, power.ou_params(), 0.);
    let spec = FdKlugeExtOuSpreadSpec::european(OptionType::Put, 0., 2.7, 1., 0.);
    assert!(matches!(
        price_fd_kluge_ext_ou_spread(&model, &spec),
        Err(ql_commodities::CommodityError::InvalidInput(_))
    ));
}

#[test]
fn kluge_spread_shot_european_zero_jump_heavy_tail_and_tie_atom() {
    let engine = FdKlugeExtOuSpreadEngine::new();

    // 1. Zero-jump with eta <= 1.0 must succeed cleanly for both Call and Put.
    for eta in [0.8, 1.0] {
        let power = ExtOuWithJumpsParams::new(0., 0., 1., 0.3, 0., 2., 0., eta);
        let gas = ExtendedOuParams::new(0., 1., 0.2, 0.);
        let model = KlugeExtOuParams::new(power, gas, 0.4);
        let call_spec = FdKlugeExtOuSpreadSpec::european(OptionType::Call, 1., 0.1, 1., 0.03);
        let put_spec = FdKlugeExtOuSpreadSpec {
            option_type: OptionType::Put,
            ..call_spec.clone()
        };
        let call = engine.price(&model, &call_spec).unwrap();
        let put = engine.price(&model, &put_spec).unwrap();
        let fp = power.forward_price(1., 0.).unwrap();
        let fg = gas.forward_price(1., 0.).unwrap();
        let df = (-0.03_f64).exp();
        assert!(call.npv.is_finite() && put.npv.is_finite());
        assert_close(
            call.npv - put.npv,
            (fp - fg - 0.1) * df,
            1e-12,
            "zero-jump eta<=1 parity",
        );
    }

    // 2. Active-jump with eta <= 1.0: Call is rejected, Put is finite and bounded.
    let heavy_p = ExtOuWithJumpsParams::new(0., 0., 1., 0.2, 0., 2., 1., 0.8);
    let heavy_g = ExtendedOuParams::new(0., 1., 0.2, 0.);
    let heavy_m = KlugeExtOuParams::new(heavy_p, heavy_g, 0.3);
    let heavy_call = FdKlugeExtOuSpreadSpec::european(OptionType::Call, 1., 0.5, 1., 0.);
    assert!(matches!(
        engine.price(&heavy_m, &heavy_call),
        Err(ql_commodities::CommodityError::InvalidInput(_))
    ));
    let heavy_put = FdKlugeExtOuSpreadSpec {
        option_type: OptionType::Put,
        ..heavy_call
    };
    let put_res = engine.price(&heavy_m, &heavy_put).unwrap();
    let put_cap = heavy_g.forward_price(1., 0.).unwrap() + 0.5;
    assert!(
        put_res.npv.is_finite() && (0. ..=put_cap).contains(&put_res.npv),
        "heavy-tail put out of bounds: {put_res:?}"
    );

    // 3. Deterministic tie-atom (sigma_x == sigma_g == 0, K == 0, fp == fg): tie retains continuation.
    let tie_p = ExtOuWithJumpsParams::new(0., 0., 1., 0., 0., 10., 5., 1.1);
    let tie_g = ExtendedOuParams::new(0., 1., 0., 0.);
    let tie_m = KlugeExtOuParams::new(tie_p, tie_g, 0.);
    let tie_spec = FdKlugeExtOuSpreadSpec::european(OptionType::Call, 1., 0., 1., 0.);
    let tie_res = engine.price(&tie_m, &tie_spec).unwrap();
    assert_close(tie_res.npv, 2.316556346679846, 1e-12, "tie atom npv");
    assert_close(tie_res.d_dx0, 1.2176141432535157, 1e-12, "tie atom d_dx0");
    assert_close(
        tie_res.d_dy0,
        0.00015026552287208654,
        1e-12,
        "tie atom d_dy0",
    );
    assert_close(tie_res.d_du0, -0.36540068899477596, 1e-12, "tie atom d_du0");

    // 4. Rank-1 Margrabe tie-atom (rho == 1, sigma_x == sigma_g > 0, K == 0, fp == fg) with jumps.
    let mar_p = ExtOuWithJumpsParams::new(0., 0., 1., 0.4, 0., 4., 2., 2.5);
    let mar_g = ExtendedOuParams::new(0., 1., 0.4, 0.);
    let mar_m = KlugeExtOuParams::new(mar_p, mar_g, 1.);
    let mar_call = engine.price(&mar_m, &tie_spec).unwrap();
    let mar_put = engine
        .price(
            &mar_m,
            &FdKlugeExtOuSpreadSpec {
                option_type: OptionType::Put,
                ..tie_spec.clone()
            },
        )
        .unwrap();
    let f_mar = mar_p.forward_price(1., 0.).unwrap();
    let fg_mar = mar_g.forward_price(1., 0.).unwrap();
    let atom = (-2.0_f64).exp();
    assert_close(mar_call.npv, f_mar - fg_mar, 1e-12, "Margrabe jump call");
    assert_close(mar_put.npv, 0., 1e-14, "Margrabe jump put");
    assert_close(
        mar_call.d_dx0,
        (f_mar - atom * fg_mar) * (-1.0_f64).exp(),
        1e-12,
        "Margrabe tie d_dx0",
    );
    assert_close(
        mar_call.d_du0,
        -(1. - atom) * fg_mar * (-1.0_f64).exp(),
        1e-12,
        "Margrabe tie d_du0",
    );

    // 5. Negative strikes (including fg + k == 0 and fg + k < 0) preserve finite prices and parity.
    let neg_m = build_quantlib_vpp_kluge_process();
    let fp_neg = neg_m.power.forward_price(0.5, 0.).unwrap();
    let fg_neg = 2. * neg_m.gas.forward_price(0.5, 0.).unwrap();
    for k in [-fg_neg, -2. * fg_neg] {
        let cs = FdKlugeExtOuSpreadSpec::european(OptionType::Call, 2., k, 0.5, 0.04);
        let ps = FdKlugeExtOuSpreadSpec {
            option_type: OptionType::Put,
            ..cs.clone()
        };
        let cv = engine.price(&neg_m, &cs).unwrap();
        let pv = engine.price(&neg_m, &ps).unwrap();
        let df = (-0.02_f64).exp();
        assert_close(
            cv.npv - pv.npv,
            (fp_neg - fg_neg - k) * df,
            1e-11,
            "neg-strike parity",
        );
        assert!(cv.d_dx0.is_finite() && pv.d_du0.is_finite());
    }
}
