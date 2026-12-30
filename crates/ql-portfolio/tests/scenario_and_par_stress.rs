use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_credit::{
    CalibratedCreditCurve, CdsQuote, CreditDefaultSwap, IsdaCdsEngine, ProtectionSide,
};
use ql_curves::{
    DiscountCurve, FixingPolicy, GlobalBootstrapOptions, IndexFixings, MultiCurveHelper,
    MultiCurveJet2Evaluator, RateIndex, YieldTermStructure,
};
use ql_instruments::{
    DatedOvernightFuture, DatedOvernightFutureRateHelper, OvernightFutureConvexity,
    SofrFutureTenor, SwapType,
};
use ql_portfolio::{
    ConvertedStressMarket, CreditDiscountLink, CreditZeroPillarKind, CustomMultiCurveHelperBuilder,
    CustomParStressDescriptor, DatedMarketSnapshot, GenericParRateKernel, HistoricalScenarioConfig,
    HistoricalScenarioGenerator, MultiCurveGroupSpec, MultiCurveInstrument,
    MultiCurveMarketSnapshot, MultiCurvePortfolioDag, MultiCurveTrade, ParCdsInstrument,
    ParCreditCurveSpec, ParCurveInstrument, ParCurveShock, ParCurveStressEntry,
    ParJacobianRegularization, ParShiftKind, ParSpotShock, ParStressConversionConfig,
    ParStressScenarioConverter, ParStressScenarioSpec, ScenarioReturnConfig, ScenarioReturnKind,
    ScenarioStressError, WindowOverlapMode, XccyLegKind, XccyLegSpec, ZeroToParConverter,
    apply_zero_shifts_to_curves, snapshot_factor_vector, try_apply_historical_return,
    try_ewma_vol_scaled_returns, try_historical_return, try_par_curve_shock_vector,
};
use ql_time::{Date, DayCounter, Frequency, Period};
use std::collections::BTreeMap;
use std::sync::Arc;

fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).unwrap()
}

fn tight_opts() -> GlobalBootstrapOptions {
    GlobalBootstrapOptions {
        accuracy: 1e-14,
        ..GlobalBootstrapOptions::default()
    }
}

fn build_multi_ccy_snapshot(
    as_of: Date,
    usd_shift: f64,
    eur_shift: f64,
    fx: f64,
) -> MultiCurveMarketSnapshot {
    let dc = DayCounter::Act365Fixed;
    let usd = MultiCurveGroupSpec::new("USD", 2)
        .with_options(tight_opts())
        .with_instrument(
            MultiCurveInstrument::Deposit {
                curve_idx: 0,
                start: as_of,
                end: as_of.add_period(Period::Months(6), false),
                day_counter: dc.clone(),
            },
            0.0440 + usd_shift,
        )
        .with_instrument(
            MultiCurveInstrument::OisSwap {
                curve_idx: 0,
                start: as_of,
                end: as_of.add_period(Period::Years(1), false),
                frequency: Frequency::Annual,
                day_counter: dc.clone(),
            },
            0.0435 + usd_shift,
        )
        .with_instrument(
            MultiCurveInstrument::OisSwap {
                curve_idx: 0,
                start: as_of,
                end: as_of.add_period(Period::Years(3), false),
                frequency: Frequency::Annual,
                day_counter: dc.clone(),
            },
            0.0425 + usd_shift,
        )
        .with_instrument(
            MultiCurveInstrument::OisSwap {
                curve_idx: 0,
                start: as_of,
                end: as_of.add_period(Period::Years(5), false),
                frequency: Frequency::Annual,
                day_counter: dc.clone(),
            },
            0.0420 + usd_shift,
        )
        .with_instrument(
            MultiCurveInstrument::OisSwap {
                curve_idx: 0,
                start: as_of,
                end: as_of.add_period(Period::Years(10), false),
                frequency: Frequency::Annual,
                day_counter: dc.clone(),
            },
            0.0430 + usd_shift,
        )
        .with_instrument(
            MultiCurveInstrument::DiscountedIrs {
                proj_idx: 1,
                disc_idx: 0,
                pillar_curve_idx: 1,
                start: as_of,
                end: as_of.add_period(Period::Years(1), false),
                fixed_frequency: Frequency::Annual,
                fixed_day_counter: dc.clone(),
                float_frequency: Some(Frequency::Quarterly),
                float_day_counter: Some(dc.clone()),
                curve_day_counter: Some(dc.clone()),
            },
            0.0465 + usd_shift,
        )
        .with_instrument(
            MultiCurveInstrument::DiscountedIrs {
                proj_idx: 1,
                disc_idx: 0,
                pillar_curve_idx: 1,
                start: as_of,
                end: as_of.add_period(Period::Years(5), false),
                fixed_frequency: Frequency::Annual,
                fixed_day_counter: dc.clone(),
                float_frequency: Some(Frequency::Quarterly),
                float_day_counter: Some(dc.clone()),
                curve_day_counter: Some(dc.clone()),
            },
            0.0455 + usd_shift,
        )
        .with_instrument(
            MultiCurveInstrument::DiscountedIrs {
                proj_idx: 1,
                disc_idx: 0,
                pillar_curve_idx: 1,
                start: as_of,
                end: as_of.add_period(Period::Years(10), false),
                fixed_frequency: Frequency::Annual,
                fixed_day_counter: dc.clone(),
                float_frequency: Some(Frequency::Quarterly),
                float_day_counter: Some(dc.clone()),
                curve_day_counter: Some(dc.clone()),
            },
            0.0468 + usd_shift,
        );

    let eur = MultiCurveGroupSpec::new("EUR", 1)
        .with_options(tight_opts())
        .with_instrument(
            MultiCurveInstrument::Deposit {
                curve_idx: 0,
                start: as_of,
                end: as_of.add_period(Period::Months(6), false),
                day_counter: dc.clone(),
            },
            0.0290 + eur_shift,
        )
        .with_instrument(
            MultiCurveInstrument::Fra {
                curve_idx: 0,
                fixing_start: as_of.add_period(Period::Months(6), false),
                fixing_end: as_of.add_period(Period::Years(1), false),
                day_counter: dc.clone(),
            },
            0.0285 + eur_shift,
        )
        .with_instrument(
            MultiCurveInstrument::OisSwap {
                curve_idx: 0,
                start: as_of,
                end: as_of.add_period(Period::Years(2), false),
                frequency: Frequency::Annual,
                day_counter: dc.clone(),
            },
            0.0280 + eur_shift,
        )
        .with_instrument(
            MultiCurveInstrument::DiscountedIrs {
                proj_idx: 0,
                disc_idx: 0,
                pillar_curve_idx: 0,
                start: as_of,
                end: as_of.add_period(Period::Years(5), false),
                fixed_frequency: Frequency::Annual,
                fixed_day_counter: dc.clone(),
                float_frequency: None,
                float_day_counter: None,
                curve_day_counter: Some(dc),
            },
            0.0295 + eur_shift,
        );

    MultiCurveMarketSnapshot {
        ref_date: as_of,
        curve_groups: vec![usd, eur],
        fx_spots: vec![fx],
        ir_lgm_alphas: vec![0.0085, 0.0075],
        ir_lgm_reversions: vec![0.03, 0.025],
        fx_vols: vec![0.11],
        correlations: vec![0.35, -0.18, 0.22],
        eq_spots: vec![100.0],
        eq_vols: vec![0.22],
    }
}

fn build_multi_ccy_portfolio(as_of: Date) -> Vec<MultiCurveTrade> {
    let dc = DayCounter::Act365Fixed;
    vec![
        MultiCurveTrade::MultiCurveIrsSwap {
            id: 1,
            curve_group: 0,
            disc_curve_idx: 0,
            proj_curve_idx: 1,
            fx_index: None,
            notional: 10_000_000.0,
            fixed_rate: 0.0440,
            start: as_of,
            end: as_of.add_period(Period::Years(10), false),
            fixed_frequency: Frequency::Annual,
            float_frequency: Frequency::Quarterly,
            fixed_dc: dc.clone(),
            float_dc: dc.clone(),
            curve_dc: dc.clone(),
            swap_type: SwapType::Payer,
        },
        MultiCurveTrade::ConstNotionalXccyFixedFloat {
            id: 2,
            domestic_leg: XccyLegSpec {
                curve_group: 0,
                disc_curve_idx: 0,
                notional: 5_500_000.0,
                kind: XccyLegKind::Floating {
                    proj_curve_idx: 1,
                    spread: 0.0010,
                },
                frequency: Frequency::Semiannual,
                accrual_dc: dc.clone(),
                curve_dc: dc.clone(),
                exchange_notionals: true,
            },
            foreign_leg: XccyLegSpec {
                curve_group: 1,
                disc_curve_idx: 0,
                notional: 5_000_000.0,
                kind: XccyLegKind::Fixed { fixed_rate: 0.0290 },
                frequency: Frequency::Annual,
                accrual_dc: dc.clone(),
                curve_dc: dc.clone(),
                exchange_notionals: true,
            },
            fx_index: 0,
            start: as_of,
            end: as_of.add_period(Period::Years(5), false),
            receive_foreign: true,
        },
        MultiCurveTrade::FxForward {
            id: 3,
            dom_curve_group: 0,
            dom_disc_curve_idx: 0,
            for_curve_group: 1,
            for_disc_curve_idx: 0,
            fx_index: 0,
            foreign_notional: 3_000_000.0,
            strike_rate: 1.115,
            maturity_date: as_of.add_period(Period::Years(2), false),
            curve_dc: dc,
            long_foreign: true,
        },
        MultiCurveTrade::CcLgmFxOption {
            id: 4,
            dom_curve_group: 0,
            dom_disc_curve_idx: 0,
            for_curve_group: 1,
            for_disc_curve_idx: 0,
            fx_index: 0,
            dom_lgm_idx: 0,
            for_lgm_idx: 1,
            fx_vol_idx: 0,
            corr_dom_for_idx: 0,
            corr_dom_fx_idx: 1,
            corr_for_fx_idx: 2,
            notional: 4_000_000.0,
            strike: 1.12,
            expiry: 1.5,
            is_call: true,
        },
    ]
}

fn build_single_curve_par_instruments(as_of: Date) -> Vec<ParCurveInstrument> {
    let dc = DayCounter::Act365Fixed;
    vec![
        ParCurveInstrument::deposit(
            0,
            as_of,
            as_of.add_period(Period::Months(6), false),
            dc.clone(),
        ),
        ParCurveInstrument::fra(
            0,
            as_of.add_period(Period::Months(6), false),
            as_of.add_period(Period::Years(1), false),
            dc.clone(),
        ),
        ParCurveInstrument::ois(
            0,
            as_of,
            as_of.add_period(Period::Years(2), false),
            Frequency::Annual,
            dc.clone(),
        ),
        ParCurveInstrument::single_curve_irs(
            0,
            as_of,
            as_of.add_period(Period::Years(5), false),
            Frequency::Annual,
            dc,
        ),
    ]
}

// ============================================================================
// 1. HistoricalScenarioGenerator Tests
// ============================================================================

#[test]
fn historical_window_extraction_and_validation_guards() {
    let as_of = d(2026, 3, 2);
    let base = build_multi_ccy_snapshot(as_of, 0.0, 0.0, 1.10);
    let dated: Vec<DatedMarketSnapshot> = (0..11)
        .map(|i| DatedMarketSnapshot {
            date: as_of.add_period(Period::Days(i), false),
            snapshot: build_multi_ccy_snapshot(
                as_of,
                (i as f64) * 0.0002,
                (i as f64) * 0.0001,
                1.10 + (i as f64) * 0.002,
            ),
        })
        .collect();

    // Overlapping: 11 dates, mpor = 3 -> 8 windows (0..3, 1..4, ..., 7..10).
    let cfg_ov = HistoricalScenarioConfig {
        mpor_steps: 3,
        overlap_mode: WindowOverlapMode::Overlapping,
        ..Default::default()
    };
    let gen_ov = HistoricalScenarioGenerator::try_new(base.clone(), &dated, cfg_ov).unwrap();
    assert_eq!(gen_ov.num_scenarios(), 8);
    let w_ov = gen_ov.date_windows();
    assert_eq!(w_ov[0], (dated[0].date, dated[3].date));
    assert_eq!(w_ov[7], (dated[7].date, dated[10].date));

    // Non-overlapping: 11 dates, mpor = 3 -> 3 windows (0..3, 3..6, 6..9).
    let cfg_no = HistoricalScenarioConfig {
        mpor_steps: 3,
        overlap_mode: WindowOverlapMode::NonOverlapping,
        ..Default::default()
    };
    let gen_no = HistoricalScenarioGenerator::try_new(base.clone(), &dated, cfg_no).unwrap();
    assert_eq!(gen_no.num_scenarios(), 3);
    assert_eq!(
        gen_no.date_windows(),
        vec![
            (dated[0].date, dated[3].date),
            (dated[3].date, dated[6].date),
            (dated[6].date, dated[9].date),
        ]
    );

    // Unsorted and duplicate dates rejected.
    let mut bad_dates = dated.clone();
    bad_dates[4].date = bad_dates[3].date;
    assert!(matches!(
        HistoricalScenarioGenerator::try_new(base.clone(), &bad_dates, cfg_ov),
        Err(ScenarioStressError::UnsortedDates(4, _, _))
    ));
    bad_dates[4].date = dated[2].date;
    assert!(matches!(
        HistoricalScenarioGenerator::try_new(base.clone(), &bad_dates, cfg_ov),
        Err(ScenarioStressError::UnsortedDates(4, _, _))
    ));

    // The margin period needs a representable endpoint in addition to the starting date.
    for mpor_steps in [0, usize::MAX] {
        assert!(matches!(
            HistoricalScenarioGenerator::try_new(
                base.clone(),
                &dated,
                HistoricalScenarioConfig {
                    mpor_steps,
                    ..cfg_ov
                }
            ),
            Err(ScenarioStressError::InvalidInput(_))
        ));
    }
    assert!(matches!(
        HistoricalScenarioGenerator::try_new(
            base.clone(),
            &dated,
            HistoricalScenarioConfig {
                mpor_steps: usize::MAX - 1,
                ..cfg_ov
            }
        ),
        Err(ScenarioStressError::InsufficientHistory(usize::MAX, 11))
    ));
    assert!(matches!(
        HistoricalScenarioGenerator::try_new(base.clone(), &dated[..3], cfg_ov),
        Err(ScenarioStressError::InsufficientHistory(4, 3))
    ));
    for bad_lam in [0.0, 1.0, -0.5, 1.2, f64::NAN] {
        assert!(matches!(
            HistoricalScenarioGenerator::try_new(
                base.clone(),
                &dated,
                HistoricalScenarioConfig {
                    ewma_lambda: Some(bad_lam),
                    ..Default::default()
                }
            ),
            Err(ScenarioStressError::InvalidInput(_))
        ));
    }
    let mut bad_layout = dated.clone();
    bad_layout[2].snapshot.fx_spots.push(1.25);
    assert!(matches!(
        HistoricalScenarioGenerator::try_new(base.clone(), &bad_layout, cfg_ov),
        Err(ScenarioStressError::InvalidInput(_))
    ));

    let mut dag = MultiCurvePortfolioDag::new();
    let trades = build_multi_ccy_portfolio(as_of);
    for bad_conf in [0.5, 1.0, 0.2, f64::NAN] {
        assert!(matches!(
            gen_no.evaluate_portfolio_pnl(&mut dag, &trades, bad_conf, 2),
            Err(ScenarioStressError::InvalidInput(_))
        ));
    }
    let tied = gen_no
        .evaluate_portfolio_pnl(&mut dag, &[], 0.90, 2)
        .unwrap();
    assert_eq!(tied.worst_scenarios, tied.scenarios[..2]);
    assert_eq!((tied.hs_var, tied.hs_es), (0., 0.));
}

#[test]
fn custom_calibration_keeps_the_live_quote_and_jacobian_in_market_units() {
    fn residual<T: Real>(curves: &[DiscountCurve<T>], quote: T) -> T {
        T::one() / curves[0].discounts[0] - 1. - quote / 100.
    }
    let start = d(2026, 1, 1);
    let market = |override_quote: Option<f64>| {
        let builder: CustomMultiCurveHelperBuilder = Arc::new(move |market_quote| {
            Ok(Arc::new(ql_curves::FnMultiCurveHelper::new(
                0,
                1.,
                override_quote.unwrap_or(market_quote),
                residual,
                residual,
                residual,
            )))
        });
        let deposit = MultiCurveInstrument::custom_with_quote_transform(1, builder, 100., 0.);
        let mut s = build_multi_ccy_snapshot(start, 0., 0., 1.1);
        s.curve_groups = vec![
            MultiCurveGroupSpec::new("USD", 1)
                .with_options(tight_opts())
                .with_instrument(deposit, 2.),
        ];
        s
    };
    let trades = [MultiCurveTrade::domestic_ois_swap(
        1,
        1e8,
        0.02,
        start,
        start.add_days(365),
        Frequency::Once,
        DayCounter::Act365Fixed,
        SwapType::Payer,
    )];
    let base = market(None);
    let mut dag = MultiCurvePortfolioDag::new();
    let live = dag.evaluate_with_quote_hessian(&trades, &base).unwrap();
    let group = dag.cached_curve_group(0).unwrap();
    let df = 1. / 1.02;
    assert_eq!(group.system.quotes, [2.]);
    assert!((group.jacobian[(0, 0)] + df * df / 100.).abs() < 1e-14);
    assert!(live.total_npv.abs() < 1e-6);
    assert!((live.quote_deltas[0] - 1e6 * df).abs() < 1e-6);
    assert!((live.quote_hessian[(0, 0)] + 2e4 * df * df).abs() < 1e-6);
    // A decimal rate or even an adjacent quote detaches this helper from the feed.
    for stale in [0.02, 2_f64.next_up()] {
        assert!(matches!(
            dag.evaluate_portfolio(&trades, &market(Some(stale))),
            Err(ql_portfolio::MultiCurvePortfolioError::CurveCalibration { group: 0, .. })
        ));
    }
    let hit = dag.evaluate_with_quote_hessian(&trades, &base).unwrap();
    assert_eq!(
        (hit.last_curve_groups_rebuilt, hit.last_trades_recomputed),
        (0, 0)
    );
    assert_eq!(hit.quote_hessian, live.quote_hessian);
}

#[test]
fn historical_rows_require_the_same_quote_definitions_and_valid_market_data() {
    let date = d(2026, 3, 2);
    let base = build_multi_ccy_snapshot(date, 0., 0., 1.1);
    let cfg = HistoricalScenarioConfig {
        return_config: ScenarioReturnConfig::uniform(ScenarioReturnKind::Absolute),
        ..Default::default()
    };
    let history = |a, b| {
        HistoricalScenarioGenerator::try_new(
            base.clone(),
            &[
                DatedMarketSnapshot { date, snapshot: a },
                DatedMarketSnapshot {
                    date: date.add_days(1),
                    snapshot: b,
                },
            ],
            cfg,
        )
    };
    // Invalid historical levels can still give an admissible absolute shock.
    for field in 0..5 {
        let mut a = base.clone();
        match field {
            0 => a.fx_spots[0] = -1.,
            1 => a.eq_spots[0] = 0.,
            2 => a.eq_vols[0] = -0.01,
            3 => a.correlations[0] = 1.01,
            _ => a.ir_lgm_reversions[0] = f64::NAN,
        }
        assert!(a.validate().is_err());
        assert!(matches!(
            history(a.clone(), a),
            Err(ScenarioStressError::Portfolio(_))
        ));
    }
    let mut moved = base.clone();
    moved.curve_groups[0].quotes.swap(1, 2);
    moved.curve_groups[0].instruments.swap(1, 2);
    assert!(matches!(
        history(base.clone(), moved),
        Err(ScenarioStressError::InvalidInput(_))
    ));
    let mut model = base.clone();
    model.ir_lgm_reversions[0] += 0.01;
    assert!(matches!(
        history(base.clone(), model),
        Err(ScenarioStressError::InvalidInput(_))
    ));
}

#[test]
fn adjacent_quotes_roundtrip_with_unit_scale_and_preserve_local_risk() {
    for x in [1.8_f64, 100., 1e-150, 1e150] {
        for y in [x.next_up(), x.next_down()] {
            let gap = (y - x) / x;
            for (kind, expected) in [
                (ScenarioReturnKind::Relative, gap),
                (ScenarioReturnKind::Log, gap.ln_1p()),
            ] {
                let end = Dual2::<1>::variable(y, 0);
                let start = Dual2::<1>::from_value(x);
                let r = try_historical_return(start, end, kind).unwrap();
                assert_eq!(r.val, expected);
                let out = try_apply_historical_return(start, r, Dual2::one(), kind).unwrap();
                assert_eq!(out.val, y);
                assert!((out.d1[0] - 1.).abs() < 1e-14);
                assert!((out.d2[0][0] * x).abs() < 1e-14);
            }
        }
    }
}

#[test]
fn par_shock_endpoints_use_distinct_tenors_even_when_very_close() {
    let mats = [1_f64.next_up(), 1.];
    let at = |shock| {
        try_par_curve_shock_vector(&shock, &mats, &[0.01, 0.02], ParShiftKind::Absolute).unwrap()
    };
    assert_eq!(
        at(ParCurveShock::Steepener {
            short_shift: -0.01,
            long_shift: 0.01
        }),
        [0.01, -0.01]
    );
    assert_eq!(
        at(ParCurveShock::Butterfly {
            wing_shift: -0.01,
            belly_shift: 0.01,
            belly_years: 1.
        }),
        [-0.01, 0.01]
    );
    assert_eq!(
        at(ParCurveShock::Twist {
            magnitude: 0.01,
            pivot_years: 1.
        }),
        [0.01, 0.]
    );
}

#[test]
fn historical_return_transforms_and_negative_zero_rates() {
    let as_of = d(2026, 3, 2);
    // Base EUR rates negative (-50 bps), historical sequence crosses through 0 bps to +25 bps.
    let mut base = build_multi_ccy_snapshot(as_of, 0.0, -0.0340, 1.12);
    // Explicitly pin EUR quotes to negative & zero values.
    base.curve_groups[1].quotes = vec![-0.0050, -0.0025, 0.0, 0.0010];
    base.correlations = vec![0.95, -0.90, 0.20];

    let mut h0 = base.clone();
    h0.curve_groups[1].quotes = vec![-0.0060, -0.0030, -0.0010, 0.0];
    h0.fx_spots = vec![1.05];
    h0.eq_spots = vec![90.0];
    h0.correlations = vec![0.80, -0.70, 0.15];

    let mut h1 = base.clone();
    h1.curve_groups[1].quotes = vec![-0.0040, 0.0, 0.0015, 0.0020];
    h1.fx_spots = vec![1.155]; // +10% relative
    h1.eq_spots = vec![99.0]; // +10% log ratio ln(1.1)
    h1.correlations = vec![0.92, -0.95, 0.25];

    let dated = vec![
        DatedMarketSnapshot {
            date: d(2026, 2, 26),
            snapshot: h0.clone(),
        },
        DatedMarketSnapshot {
            date: d(2026, 2, 27),
            snapshot: h1.clone(),
        },
    ];

    let rc = ScenarioReturnConfig {
        ir_curves: ScenarioReturnKind::Absolute,
        fx_spots: ScenarioReturnKind::Relative,
        eq_spots: ScenarioReturnKind::Log,
        ir_lgm_alphas: ScenarioReturnKind::Relative,
        fx_vols: ScenarioReturnKind::Relative,
        eq_vols: ScenarioReturnKind::Log,
        correlations: ScenarioReturnKind::Absolute,
    };
    let cfg = HistoricalScenarioConfig {
        mpor_steps: 1,
        overlap_mode: WindowOverlapMode::Overlapping,
        return_config: rc,
        ewma_lambda: None,
        clamp_correlations: true,
    };
    let generator = HistoricalScenarioGenerator::try_new(base.clone(), &dated, cfg).unwrap();
    let scens = generator.generate_scenarios().unwrap();
    assert_eq!(scens.len(), 1);
    let s = &scens[0].snapshot;

    // Absolute transform on negative/zero EUR rates: base + (h1 - h0).
    let expected_eur = [-0.0030, 0.0005, 0.0025, 0.0030];
    for (&got, &exp) in s.curve_groups[1].quotes.iter().zip(&expected_eur) {
        assert!((got - exp).abs() < 1e-14, "got={got} exp={exp}");
    }
    // Relative transform on FX spot: 1.12 * (1.155 / 1.05).
    assert!((s.fx_spots[0] - 1.12 * (1.155 / 1.05)).abs() < 1e-13);
    // Log transform on EQ spot: 100.0 * exp(ln(99 / 90)) == 110.0.
    assert!((s.eq_spots[0] - 100.0 * (99.0_f64 / 90.0).ln().exp()).abs() < 1e-12);
    // Clamped correlations: 0.95 + 0.12 -> clamped to 1.0; -0.90 - 0.25 -> clamped to -1.0.
    assert_eq!(s.correlations[0], 1.0);
    assert_eq!(s.correlations[1], -1.0);

    // Must price cleanly through MultiCurvePortfolioDag even with negative/zero rates
    // (use valid PSD correlations for the 3-factor CcLgmFxOption trade).
    let mut dag = MultiCurvePortfolioDag::new();
    let trades = build_multi_ccy_portfolio(as_of);
    assert!(
        dag.evaluate_portfolio(&trades[..3], s)
            .unwrap()
            .total_npv
            .is_finite()
    );
    let mut s_psd = s.clone();
    s_psd.correlations = vec![0.35, -0.18, 0.22];
    assert!(
        dag.evaluate_portfolio(&trades, &s_psd)
            .unwrap()
            .total_npv
            .is_finite()
    );

    // Unclamped correlations overflow [-1, 1] -> error on generate_scenarios.
    let gen_unclamped = HistoricalScenarioGenerator::try_new(
        base.clone(),
        &dated,
        HistoricalScenarioConfig {
            clamp_correlations: false,
            ..cfg
        },
    )
    .unwrap();
    assert!(gen_unclamped.generate_scenarios().is_err());

    // Relative / Log must reject non-positive historical OR base quotes with NonPositiveValue.
    for kind in [ScenarioReturnKind::Relative, ScenarioReturnKind::Log] {
        let bad_cfg = HistoricalScenarioConfig {
            return_config: ScenarioReturnConfig {
                ir_curves: kind,
                ..rc
            },
            ..cfg
        };
        assert!(matches!(
            HistoricalScenarioGenerator::try_new(base.clone(), &dated, bad_cfg),
            Err(ScenarioStressError::NonPositiveValue(k, _, _)) if k == kind
        ));
    }
    // Relative scaled multiplier <= 0 rejected cleanly.
    assert!(matches!(
        try_apply_historical_return(1.10_f64, -0.6, 2.0, ScenarioReturnKind::Relative),
        Err(ScenarioStressError::NonPositiveValue(
            ScenarioReturnKind::Relative,
            _,
            _
        ))
    ));
    // Both endpoints are positive even when their ratio cannot fit in f64.
    for (from, to) in [(1e-250, 1e250), (1e250, 1e-250)] {
        let log_move = try_historical_return(from, to, ScenarioReturnKind::Log).unwrap();
        let restored =
            try_apply_historical_return(from, log_move, 1., ScenarioReturnKind::Log).unwrap();
        assert!((restored / to - 1.0_f64).abs() < 2e-13);
    }
}

#[test]
fn historical_ewma_fhs_volatility_scaling_and_regime_shift() {
    let as_of = d(2026, 3, 2);
    let base = build_multi_ccy_snapshot(as_of, 0.0, 0.0, 1.10);
    let lambda = 0.94;

    // (a) Homoskedastic constant-magnitude ±10 bps shocks -> vol_scalings == 1.0 identically.
    let mut homo = Vec::new();
    let mut lvl = 0.0;
    for i in 0..25 {
        homo.push(DatedMarketSnapshot {
            date: as_of.add_period(Period::Days(i), false),
            snapshot: build_multi_ccy_snapshot(as_of, lvl, 0.0, 1.10),
        });
        lvl += if i % 2 == 0 { 0.0010 } else { -0.0010 };
    }
    let gen_homo = HistoricalScenarioGenerator::try_new(
        base.clone(),
        &homo,
        HistoricalScenarioConfig {
            ewma_lambda: Some(lambda),
            ..Default::default()
        },
    )
    .unwrap();
    let sc_homo = gen_homo.generate_scenarios().unwrap();
    for s in &sc_homo {
        for &sc in &s.vol_scalings {
            assert!((sc - 1.0).abs() < 1e-13, "expected 1.0 scaling, got {sc}");
        }
    }

    // (b) Exact causal recursion parity + low-to-high volatility regime shift.
    // First 20 steps: tiny ±2 bps; last 10 steps: stressed ±25 bps.
    let mut shifts_1step = Vec::new();
    for i in 0..30 {
        let amp = if i < 20 { 0.0002 } else { 0.0025 };
        shifts_1step.push(if i % 2 == 0 { amp } else { -amp });
    }
    let mut low_to_high = Vec::with_capacity(31);
    let mut acc = 0.0;
    low_to_high.push(DatedMarketSnapshot {
        date: as_of,
        snapshot: build_multi_ccy_snapshot(as_of, acc, 0.0, 1.10),
    });
    for (i, &ds) in shifts_1step.iter().enumerate() {
        acc += ds;
        low_to_high.push(DatedMarketSnapshot {
            date: as_of.add_period(Period::Days((i + 1) as i32), false),
            snapshot: build_multi_ccy_snapshot(as_of, acc, 0.0, 1.10),
        });
    }

    // Hand-compute exact causal EWMA path for USD curve quotes.
    let mut var_hand = vec![shifts_1step[..10].iter().map(|r| r * r).sum::<f64>() / 10.0];
    for &r in &shifts_1step {
        let prev = *var_hand.last().unwrap();
        var_hand.push(lambda * prev + (1.0 - lambda) * r * r);
    }
    let cur_vol_hand = var_hand[30].sqrt();

    let gen_fhs = HistoricalScenarioGenerator::try_new(
        base.clone(),
        &low_to_high,
        HistoricalScenarioConfig {
            ewma_lambda: Some(lambda),
            ..Default::default()
        },
    )
    .unwrap();
    let gen_raw = HistoricalScenarioGenerator::try_new(
        base.clone(),
        &low_to_high,
        HistoricalScenarioConfig {
            ewma_lambda: None,
            ..Default::default()
        },
    )
    .unwrap();

    let cur_vols = gen_fhs.ewma_current_vols().unwrap();
    assert!((cur_vols[0] - cur_vol_hand).abs() < 1e-14);
    let sc_fhs = gen_fhs.generate_scenarios().unwrap();
    for (t, s) in sc_fhs.iter().enumerate() {
        let expected_scale = cur_vol_hand / var_hand[t].sqrt();
        assert!((s.vol_scalings[0] - expected_scale).abs() < 1e-13);
        // Unmoved EUR curve quotes keep scale == 1.0 (no NaN / 0/0).
        assert_eq!(s.vol_scalings[8], 1.0);
    }
    assert!(sc_fhs[0].vol_scalings[0] > 3.0);

    // Multi-step mpor = 3 RMS scaling check: cur_vol / sqrt(mean(var[si..ei])).
    let gen_fhs_3 = HistoricalScenarioGenerator::try_new(
        base.clone(),
        &low_to_high,
        HistoricalScenarioConfig {
            mpor_steps: 3,
            ewma_lambda: Some(lambda),
            ..Default::default()
        },
    )
    .unwrap();
    let sc_fhs_3 = gen_fhs_3.generate_scenarios().unwrap();
    for (si, s) in sc_fhs_3.iter().enumerate() {
        let rms_vol = ((var_hand[si] + var_hand[si + 1] + var_hand[si + 2]) / 3.0).sqrt();
        assert!((s.vol_scalings[0] - cur_vol_hand / rms_vol).abs() < 1e-13);
    }

    // Portfolio VaR / ES rises strictly under FHS in a low->high volatility regime.
    let mut dag = MultiCurvePortfolioDag::new();
    let trades = build_multi_ccy_portfolio(as_of);
    let rep_raw = gen_raw
        .evaluate_portfolio_pnl(&mut dag, &trades, 0.90, 3)
        .unwrap();
    let rep_fhs = gen_fhs
        .evaluate_portfolio_pnl(&mut dag, &trades, 0.90, 3)
        .unwrap();
    assert!(rep_fhs.hs_var > rep_raw.hs_var);
    assert!(rep_fhs.hs_es > rep_raw.hs_es);

    // Reverse regime (high->low): FHS scales down old crisis shocks so VaR / ES drops strictly.
    let mut rev_shifts = shifts_1step.clone();
    rev_shifts.reverse();
    let mut high_to_low = Vec::with_capacity(31);
    let mut acc_rev = 0.0;
    high_to_low.push(DatedMarketSnapshot {
        date: as_of,
        snapshot: build_multi_ccy_snapshot(as_of, acc_rev, 0.0, 1.10),
    });
    for (i, &ds) in rev_shifts.iter().enumerate() {
        acc_rev += ds;
        high_to_low.push(DatedMarketSnapshot {
            date: as_of.add_period(Period::Days((i + 1) as i32), false),
            snapshot: build_multi_ccy_snapshot(as_of, acc_rev, 0.0, 1.10),
        });
    }
    let gen_rev_raw = HistoricalScenarioGenerator::try_new(
        base.clone(),
        &high_to_low,
        HistoricalScenarioConfig {
            ewma_lambda: None,
            ..Default::default()
        },
    )
    .unwrap();
    let gen_rev_fhs = HistoricalScenarioGenerator::try_new(
        base,
        &high_to_low,
        HistoricalScenarioConfig {
            ewma_lambda: Some(lambda),
            ..Default::default()
        },
    )
    .unwrap();
    let r_raw = gen_rev_raw
        .evaluate_portfolio_pnl(&mut dag, &trades, 0.90, 3)
        .unwrap();
    let r_fhs = gen_rev_fhs
        .evaluate_portfolio_pnl(&mut dag, &trades, 0.90, 3)
        .unwrap();
    assert!(r_fhs.hs_var < r_raw.hs_var);
    assert!(r_fhs.hs_es < r_raw.hs_es);
}

#[test]
fn historical_portfolio_full_reval_vs_dual2_taylor_and_cubic_scaling() {
    let as_of = d(2026, 3, 2);
    let base = build_multi_ccy_snapshot(as_of, 0.0, 0.0, 1.10);
    let trades = build_multi_ccy_portfolio(as_of);

    let make_history = |scale: f64| -> Vec<DatedMarketSnapshot> {
        let mut out = Vec::with_capacity(21);
        for i in 0..=20 {
            let t = i as f64;
            let usd = scale * 0.0040 * (t * 0.55).sin();
            let eur = scale * 0.0030 * (t * 0.42 + 0.7).cos();
            let fx = 1.10 * (1.0 + scale * 0.035 * (t * 0.63 + 0.3).sin());
            let mut snap = build_multi_ccy_snapshot(as_of, usd, eur, fx);
            snap.fx_vols[0] = 0.11 * (1.0 + scale * 0.08 * (t * 0.48).cos());
            out.push(DatedMarketSnapshot {
                date: as_of.add_period(Period::Days(i), false),
                snapshot: snap,
            });
        }
        out
    };

    let mut dag = MultiCurvePortfolioDag::new();
    let hist_full = make_history(1.0);
    let gen_full = HistoricalScenarioGenerator::try_new(
        base.clone(),
        &hist_full,
        HistoricalScenarioConfig {
            mpor_steps: 2,
            overlap_mode: WindowOverlapMode::Overlapping,
            ewma_lambda: Some(0.94),
            ..Default::default()
        },
    )
    .unwrap();
    let rep = gen_full
        .evaluate_portfolio_pnl(&mut dag, &trades, 0.90, 4)
        .unwrap();

    assert_eq!(rep.scenarios.len(), 19);
    assert_eq!(rep.worst_scenarios.len(), 4);
    // A tail mass of 1.9 takes the worst observation and a fraction of the next.
    let mass = (1. - rep.confidence) * rep.scenarios.len() as f64;
    let check_tail = |mut pnls: Vec<f64>, var, es| {
        pnls.sort_by(f64::total_cmp);
        assert_eq!(var, -pnls[1]);
        assert_eq!(es, -(pnls[0] + (mass - 1.) * pnls[1]) / mass);
    };
    check_tail(
        rep.scenarios.iter().map(|r| r.full_reval_pnl).collect(),
        rep.hs_var,
        rep.hs_es,
    );
    check_tail(
        rep.scenarios.iter().map(|r| r.taylor_pnl).collect(),
        rep.taylor_var,
        rep.taylor_es,
    );

    // Worst scenarios must be sorted ascending by full_reval_pnl and match global minimum.
    let min_pnl = rep
        .scenarios
        .iter()
        .map(|r| r.full_reval_pnl)
        .fold(f64::INFINITY, f64::min);
    assert!((rep.worst_scenarios[0].full_reval_pnl - min_pnl).abs() < 1e-12);
    for w in rep.worst_scenarios.windows(2) {
        assert!(w[0].full_reval_pnl <= w[1].full_reval_pnl);
    }

    // Second-order Dual2 Taylor approximation must substantially beat Delta-only approximation.
    assert!(
        rep.diagnostics.max_abs_error < 0.25 * rep.diagnostics.max_abs_delta_only_error,
        "Dual2 Taylor max err={} should beat Delta-only max err={}",
        rep.diagnostics.max_abs_error,
        rep.diagnostics.max_abs_delta_only_error
    );
    assert!(rep.diagnostics.correlation.unwrap() > 0.999);
    assert!(rep.diagnostics.relative_rmse.unwrap() < 0.02);

    // Rescaling a single trade changes cash units but leaves its fit unchanged.
    let mut fx = trades[2].clone();
    let mut diagnostics = |engine: &HistoricalScenarioGenerator, size| {
        let MultiCurveTrade::FxForward {
            foreign_notional, ..
        } = &mut fx
        else {
            unreachable!()
        };
        *foreign_notional = size;
        engine
            .evaluate_portfolio_pnl(&mut dag, std::slice::from_ref(&fx), 0.90, 0)
            .unwrap()
            .diagnostics
    };
    let unit = diagnostics(&gen_full, 1.0);
    assert!(unit.rmse > 0. && unit.correlation.is_some());
    for scale in [2.0_f64.powi(600), 2.0_f64.powi(-600)] {
        let scaled = diagnostics(&gen_full, scale);
        assert_eq!(scaled.rmse / scale, unit.rmse);
        assert_eq!(scaled.mean_abs_error / scale, unit.mean_abs_error);
        if scale > 1.0 {
            assert_eq!(scaled.relative_rmse, unit.relative_rmse);
            assert_eq!(scaled.correlation, unit.correlation);
        }
    }

    // Identical absolute FX moves have no variance, even with a rounded sample mean.
    let steps: Vec<_> = (0..20)
        .map(|i| DatedMarketSnapshot {
            date: as_of.add_days(i),
            snapshot: build_multi_ccy_snapshot(as_of, 0., 0., 1. + f64::from(i) / 8.),
        })
        .collect();
    let flat = HistoricalScenarioGenerator::try_new(
        base.clone(),
        &steps,
        HistoricalScenarioConfig {
            return_config: ScenarioReturnConfig::uniform(ScenarioReturnKind::Absolute),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        diagnostics(&flat, 1.1 * 2.0_f64.powi(600)).correlation,
        None
    );

    // Verify O(eps^3) cubic scaling of Dual2 Taylor residual vs O(eps^2) of Delta-only residual.
    let hist_big = make_history(0.4);
    let hist_small = make_history(0.04); // 10x smaller shocks
    let cfg_unscaled = HistoricalScenarioConfig {
        mpor_steps: 1,
        ..Default::default()
    };
    let rep_big = HistoricalScenarioGenerator::try_new(base.clone(), &hist_big, cfg_unscaled)
        .unwrap()
        .evaluate_portfolio_pnl(&mut dag, &trades, 0.90, 2)
        .unwrap();
    let rep_small = HistoricalScenarioGenerator::try_new(base, &hist_small, cfg_unscaled)
        .unwrap()
        .evaluate_portfolio_pnl(&mut dag, &trades, 0.90, 2)
        .unwrap();

    let taylor_ratio = rep_big.diagnostics.max_abs_error / rep_small.diagnostics.max_abs_error;
    let delta_ratio = rep_big.diagnostics.max_abs_delta_only_error
        / rep_small.diagnostics.max_abs_delta_only_error;
    assert!(
        taylor_ratio > 500.0,
        "expected ~1000x O(eps^3) Taylor error reduction, got {taylor_ratio}"
    );
    assert!(
        delta_ratio > 70.0 && delta_ratio < 140.0,
        "expected ~100x O(eps^2) delta-only reduction, got {delta_ratio}"
    );
}

#[test]
fn ad_tape_scope_rollback_and_arena_tape_gradients() {
    let guard = TapeScope::guard();
    let v0 = TapeScope::with_active(|t| t.input(1.10_f64));
    let v1 = TapeScope::with_active(|t| t.input(1.21_f64));
    let base = TapeScope::with_active(|t| t.input(1.05_f64));
    let scale = TapeScope::with_active(|t| t.input(1.35_f64));

    // Confirm error rollback leaves active tape intact before & after valid ops
    // (note: try_apply_historical_return computes `raw_return * vol_scale` and `1 + s` on the tape
    // before failing on the non-positive multiplier, verifying real tape rollback).
    let nodes_before = TapeScope::with_active(|t| t.len());
    assert!(try_historical_return(TapeVar::from_f64(-0.01), v1, ScenarioReturnKind::Log).is_err());
    assert!(
        try_apply_historical_return(
            base,
            TapeVar::from_f64(-0.9),
            scale,
            ScenarioReturnKind::Relative
        )
        .is_err()
    );
    assert!(try_ewma_vol_scaled_returns(&[v0], 1.5).is_err());
    assert!(
        try_par_curve_shock_vector(
            &ParCurveShock::Parallel(f64::NAN),
            &[1.0],
            &[base],
            ParShiftKind::Absolute
        )
        .is_err()
    );
    let nodes_after_errs = TapeScope::with_active(|t| t.len());
    assert_eq!(
        nodes_before, nodes_after_errs,
        "TapeScope::rollback_on_err must roll back failed ops"
    );

    // (1) Log return + apply return gradient check.
    let r = try_historical_return(v0, v1, ScenarioReturnKind::Log).unwrap();
    let out = try_apply_historical_return(base, r, scale, ScenarioReturnKind::Log).unwrap();
    let g = TapeScope::gradient_from(out);
    let h = 1e-6;
    let f = |a: f64, b: f64, bs: f64, sc: f64| {
        let rr = try_historical_return(a, b, ScenarioReturnKind::Log).unwrap();
        try_apply_historical_return(bs, rr, sc, ScenarioReturnKind::Log).unwrap()
    };
    let fd_v0 = (f(1.10 + h, 1.21, 1.05, 1.35) - f(1.10 - h, 1.21, 1.05, 1.35)) / (2.0 * h);
    let fd_v1 = (f(1.10, 1.21 + h, 1.05, 1.35) - f(1.10, 1.21 - h, 1.05, 1.35)) / (2.0 * h);
    let fd_sc = (f(1.10, 1.21, 1.05, 1.35 + h) - f(1.10, 1.21, 1.05, 1.35 - h)) / (2.0 * h);
    assert!((g.gradient(v0) - fd_v0).abs() < 1e-7);
    assert!((g.gradient(v1) - fd_v1).abs() < 1e-7);
    assert!((g.gradient(scale) - fd_sc).abs() < 1e-7);

    // (2) EWMA vol-scaled returns AD gradient check.
    let raw_rets = [0.0012, -0.0008, 0.0025, -0.0019, 0.0031];
    let rv: Vec<TapeVar<f64>> = raw_rets
        .iter()
        .map(|&x| TapeScope::with_active(|t| t.input(x)))
        .collect();
    let (scaled, cur_vol) = try_ewma_vol_scaled_returns(&rv, 0.90).unwrap();
    let obj = scaled[0] + scaled[2] * TapeVar::from_f64(0.5) + cur_vol;
    let g_ewma = TapeScope::gradient_from(obj);
    for idx in 0..raw_rets.len() {
        let mut up = raw_rets;
        let mut dn = raw_rets;
        up[idx] += h;
        dn[idx] -= h;
        let (su, cu) = try_ewma_vol_scaled_returns(&up, 0.90).unwrap();
        let (sd, cd) = try_ewma_vol_scaled_returns(&dn, 0.90).unwrap();
        let fd = ((su[0] + 0.5 * su[2] + cu) - (sd[0] + 0.5 * sd[2] + cd)) / (2.0 * h);
        assert!((g_ewma.gradient(rv[idx]) - fd).abs() < 1e-7);
    }

    // (3) Relative par shock vector AD gradient check.
    let base_r = [0.03, 0.04, 0.05];
    let br_v: Vec<TapeVar<f64>> = base_r
        .iter()
        .map(|&x| TapeScope::with_active(|t| t.input(x)))
        .collect();
    let dc = try_par_curve_shock_vector(
        &ParCurveShock::Steepener {
            short_shift: -0.10,
            long_shift: 0.25,
        },
        &[1.0, 5.0, 10.0],
        &br_v,
        ParShiftKind::Relative,
    )
    .unwrap();
    let sum_dc = dc.iter().copied().fold(TapeVar::zero(), |a, b| a + b);
    let g_par = TapeScope::gradient_from(sum_dc);
    assert!((g_par.gradient(br_v[0]) - (-0.10)).abs() < 1e-12);
    assert!((g_par.gradient(br_v[2]) - 0.25).abs() < 1e-12);

    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}

// ============================================================================
// 2. ParStressScenarioConverter Tests
// ============================================================================

#[test]
fn par_stress_ir_single_and_dual_curve_exact_vs_linearized() {
    let as_of = d(2026, 3, 2);
    let base = build_multi_ccy_snapshot(as_of, 0.0, 0.0, 1.10);
    let conv = ParStressScenarioConverter::from_snapshot(
        base,
        vec![],
        ParStressConversionConfig::default(),
    )
    .unwrap();
    let eur_pars = build_single_curve_par_instruments(as_of);

    let scenarios = vec![
        ParStressScenarioSpec::new("parallel_up_200bp")
            .with_ir_parallel(0, 0.0200)
            .with_ir_parallel(1, 0.0200),
        ParStressScenarioSpec::new("parallel_down_350bp_negative_rates")
            .with_ir_parallel(1, -0.0350),
        ParStressScenarioSpec::new("steepener_and_butterfly")
            .with_ir_shock(
                0,
                ParCurveStressEntry::absolute(ParCurveShock::Steepener {
                    short_shift: -0.0050,
                    long_shift: 0.0150,
                }),
            )
            .with_ir_shock(
                1,
                ParCurveStressEntry::absolute(ParCurveShock::Butterfly {
                    wing_shift: 0.0040,
                    belly_shift: -0.0080,
                    belly_years: 2.0,
                }),
            ),
        ParStressScenarioSpec::new("twist_and_proj_only_relative")
            .with_ir_shock(
                0,
                ParCurveStressEntry::relative(ParCurveShock::Parallel(0.25)).for_curve(1),
            )
            .with_ir_shock(
                1,
                ParCurveStressEntry::absolute(ParCurveShock::Twist {
                    magnitude: 0.0120,
                    pivot_years: 2.0,
                }),
            ),
        ParStressScenarioSpec::new("custom_eur").with_ir_shock(
            1,
            ParCurveStressEntry::absolute(ParCurveShock::Custom(vec![0.001, -0.002, 0.005, 0.012])),
        ),
    ];

    let mut dag = MultiCurvePortfolioDag::new();
    for spec in &scenarios {
        let rep = conv.convert_scenario(spec).unwrap();
        for (&g_idx, res) in &rep.ir_conversions {
            // Exact nonlinear re-bootstrap reprices every target par rate to < 1e-11.
            assert!(
                res.exact_max_par_error < 1e-11,
                "{} group {g_idx} exact_max_par_error={:e}",
                spec.name,
                res.exact_max_par_error
            );
            // Linearized delta_z matches ZeroToParConverter::convert_par_stress_to_zero_shifts.
            let expected_dz = conv
                .ir_converter(g_idx)
                .unwrap()
                .convert_par_stress_to_zero_shifts(&res.par_shifts)
                .unwrap();
            for (&a, &b) in res.delta_zero_linearized.iter().zip(&expected_dz) {
                assert!((a - b).abs() < 1e-14);
            }
        }

        // Verify DAG-bootstrapped curves from exact.snapshot ALSO reprice EUR target par rates to < 1e-11.
        dag.evaluate_portfolio(&[], &rep.exact.snapshot).unwrap();
        let dag_eur = &dag.cached_curve_group(1).unwrap().system.curves;
        let eur_res = &rep.ir_conversions[&1];
        for (i, inst) in eur_pars.iter().enumerate() {
            let par_from_snap = inst.try_par_rate(dag_eur).unwrap();
            assert!(
                (par_from_snap - eur_res.target_par_quotes[i]).abs() < 1e-11,
                "{} EUR pillar {i}: snap_par={par_from_snap} target={}",
                spec.name,
                eur_res.target_par_quotes[i]
            );
        }

        // Verify linearized curves match apply_zero_shifts_to_curves directly.
        dag.evaluate_portfolio(&[], conv.base_zero_snapshot())
            .unwrap();
        let base_eur = &dag.cached_curve_group(1).unwrap().system.curves;
        let direct_lin =
            apply_zero_shifts_to_curves(base_eur, &eur_res.delta_zero_linearized).unwrap();
        for (&p1, &p2) in rep.linearized.ir_curves[&1][0]
            .discounts
            .iter()
            .zip(&direct_lin[0].discounts)
        {
            assert!((p1 - p2).abs() < 1e-14);
        }
    }

    // On +200 bps parallel stress, linearized inverse-Jacobian exhibits non-zero par error
    // whereas exact nonlinear re-bootstrap is < 1e-12.
    let rep_200 = conv.convert_scenario(&scenarios[0]).unwrap();
    assert!(rep_200.ir_conversions[&0].linearized_max_par_error > 1e-5);
    assert!(rep_200.ir_conversions[&0].exact_max_par_error < 1e-12);

    // Per-curve target `.for_curve(1)` leaves OIS (curve 0) shifts strictly zero.
    let rep_proj = conv.convert_scenario(&scenarios[3]).unwrap();
    let usd_shifts = &rep_proj.ir_conversions[&0].par_shifts;
    assert!(usd_shifts[..5].iter().all(|&s| s == 0.0));
    assert!(usd_shifts[5..].iter().all(|&s| s > 0.01));

    // Negative rates scenario actually drives EUR target par quotes negative and converges cleanly.
    let rep_neg = conv.convert_scenario(&scenarios[1]).unwrap();
    assert!(
        rep_neg.ir_conversions[&1]
            .target_par_quotes
            .iter()
            .all(|&c| c < 0.0)
    );
    assert!(rep_neg.ir_conversions[&1].exact_max_par_error < 1e-12);
}

#[test]
fn par_stress_credit_cds_and_joint_ir_credit_rebootstrap() {
    let as_of = d(2026, 3, 2);
    let base = build_multi_ccy_snapshot(as_of, 0.0, 0.0, 1.10);
    let mut dag = MultiCurvePortfolioDag::new();
    dag.evaluate_portfolio(&[], &base).unwrap();
    let usd_ois = dag.cached_curve_group(0).unwrap().system.curves[0].clone();

    let recovery = 0.40;
    let cds_quotes = vec![
        CdsQuote {
            maturity_years: 1.0,
            par_spread: 0.0080,
        },
        CdsQuote {
            maturity_years: 3.0,
            par_spread: 0.0110,
        },
        CdsQuote {
            maturity_years: 5.0,
            par_spread: 0.0135,
        },
        CdsQuote {
            maturity_years: 10.0,
            par_spread: 0.0160,
        },
    ];
    let cal =
        CalibratedCreditCurve::bootstrap(as_of, usd_ois.clone(), recovery, &cds_quotes).unwrap();
    let par_cds: Vec<ParCdsInstrument> = cds_quotes
        .iter()
        .map(|q| ParCdsInstrument::quarterly(q.maturity_years, recovery).unwrap())
        .collect();

    let credit_specs = vec![
        ParCreditCurveSpec {
            name: "CORP_LINKED".into(),
            base_curve: cal.curve.clone(),
            discount_link: CreditDiscountLink::SnapshotCurve {
                curve_group: 0,
                disc_curve_idx: 0,
            },
            instruments: par_cds.clone(),
            pillar_kind: CreditZeroPillarKind::PiecewiseHazardRate,
        },
        ParCreditCurveSpec {
            name: "CORP_AVG".into(),
            base_curve: cal.curve.clone(),
            discount_link: CreditDiscountLink::Fixed(usd_ois.clone()),
            instruments: par_cds.clone(),
            pillar_kind: CreditZeroPillarKind::AverageHazardRate,
        },
    ];
    let conv = ParStressScenarioConverter::from_snapshot(
        base,
        credit_specs,
        ParStressConversionConfig::default(),
    )
    .unwrap();

    // Joint IR +200 bps + Credit +200 bps stress on linked curve and steepener on average-hazard curve.
    let joint = ParStressScenarioSpec::new("joint_ir_credit_stress")
        .with_ir_parallel(0, 0.0200)
        .with_credit_parallel("CORP_LINKED", 0.0200)
        .with_credit_shock(
            "CORP_AVG",
            ParCurveStressEntry::absolute(ParCurveShock::Steepener {
                short_shift: 0.0050,
                long_shift: 0.0250,
            }),
        );
    let rep = conv.convert_scenario(&joint).unwrap();

    for (name, res) in &rep.credit_conversions {
        assert!(
            res.exact_max_par_error < 1e-11,
            "credit '{name}' exact_max_par_error={:e}",
            res.exact_max_par_error
        );
        assert!(
            res.linearized_max_par_error > 1e-5,
            "expected non-zero credit nonlinearity on +200bp stress for '{name}'"
        );
    }

    // Independently verify stressed par CDS spreads on exact stressed discount + exact survival curve.
    let exact_disc = &rep.exact.ir_curves[&0][0];
    let exact_cr = &rep.exact.credit_curves["CORP_LINKED"];
    let target_linked = &rep.credit_conversions["CORP_LINKED"].target_par_quotes;
    for (i, inst) in par_cds.iter().enumerate() {
        let s = inst.try_par_spread(exact_disc, exact_cr).unwrap();
        assert!((s - target_linked[i]).abs() < 1e-11);
    }

    // Compare exact vs linearized CDS trade NPV via IsdaCdsEngine: tiny diff at 1bp, visible convexity at 200bp.
    let cds_trade = CreditDefaultSwap {
        side: ProtectionSide::Buyer,
        notional: 10_000_000.0,
        running_spread: 0.0100,
        recovery_rate: recovery,
        payment_times: (1..=16).map(|i| i as f64 * 0.25).collect(),
        accrual_fractions: vec![0.25; 16],
    };
    let price_cds = |m: &ConvertedStressMarket, disc: &DiscountCurve<f64>| {
        IsdaCdsEngine::try_price(&cds_trade, disc, &m.credit_curves["CORP_AVG"])
            .unwrap()
            .npv
    };
    let npv_base = IsdaCdsEngine::try_price(&cds_trade, &usd_ois, &cal.curve)
        .unwrap()
        .npv;
    let rep_1bp = conv
        .convert_scenario(&ParStressScenarioSpec::new("1bp").with_credit_parallel("CORP_AVG", 1e-4))
        .unwrap();
    let pnl_1bp_ex = price_cds(&rep_1bp.exact, &usd_ois) - npv_base;
    let pnl_1bp_lin = price_cds(&rep_1bp.linearized, &usd_ois) - npv_base;
    assert!((pnl_1bp_ex - pnl_1bp_lin).abs() / pnl_1bp_ex.abs() < 1e-3);

    let pnl_200_ex = price_cds(&rep.exact, &usd_ois) - npv_base;
    let pnl_200_lin = price_cds(&rep.linearized, &usd_ois) - npv_base;
    assert!((pnl_200_ex - pnl_200_lin).abs() > 100.0);

    // Negative target CDS spread is cleanly rejected.
    let bad_neg = ParStressScenarioSpec::new("neg_cds").with_credit_parallel("CORP_AVG", -0.0200);
    assert!(matches!(
        conv.convert_scenario(&bad_neg),
        Err(ScenarioStressError::InvalidInput(_))
    ));
}

#[test]
fn zero_stresses_reuse_the_same_base_and_tiny_fx_moves_keep_their_sign() {
    let as_of = d(2026, 3, 2);
    let base = build_multi_ccy_snapshot(as_of, 0., 0., 1.8);
    let trades = build_multi_ccy_portfolio(as_of);
    let conv = ParStressScenarioConverter::from_snapshot(base, vec![], Default::default()).unwrap();
    let mut dag = MultiCurvePortfolioDag::new();
    let scenarios = [
        ParStressScenarioSpec::new("zero"),
        ParStressScenarioSpec::new("up").with_ir_parallel(1, 0.0001),
        ParStressScenarioSpec::new("flat").with_ir_parallel(0, 0.),
    ];
    let rows = conv
        .evaluate_stress_scenarios(&mut dag, &trades, &scenarios)
        .unwrap();
    assert_ne!(rows[1].exact_reval_pnl, 0.);
    for r in [&rows[0], &rows[2]] {
        assert_eq!(r.exact_reval_npv, r.base_npv);
        assert_eq!(r.linearized_reval_pnl, 0.);
        assert_eq!(r.exact_vs_taylor_error, 0.);
    }
    let x = 1.8_f64;
    for y in [x.next_up(), x.next_down()] {
        let r = (y - x) / x;
        assert_eq!(ParSpotShock::Relative(r).apply(x).unwrap(), y);
    }
    assert!(ParSpotShock::Relative(-2.).apply(-1.).is_err());
}

#[test]
fn par_stress_portfolio_pnl_1bp_equivalence_and_200bp_convexity() {
    let as_of = d(2026, 3, 2);
    let base = build_multi_ccy_snapshot(as_of, 0.0, 0.0, 1.10);
    let trades = build_multi_ccy_portfolio(as_of);
    let conv = ParStressScenarioConverter::from_snapshot(
        base,
        vec![],
        ParStressConversionConfig::default(),
    )
    .unwrap();
    let mut dag = MultiCurvePortfolioDag::new();

    // (a) Small 1 bp shock: first-order equivalence across exact reval, linearized reval, and par Taylor.
    let spec_1bp = ParStressScenarioSpec::new("par_1bp")
        .with_ir_parallel(0, 1e-4)
        .with_ir_parallel(1, 1e-4)
        .with_fx_shock(0, ParSpotShock::Relative(1e-4));
    let rep_1bp = conv
        .evaluate_stress_pnl(&mut dag, &trades, &spec_1bp)
        .unwrap();

    assert!(rep_1bp.conversion.ir_conversions[&0].exact_max_par_error < 1e-12);
    assert!(rep_1bp.conversion.ir_conversions[&1].exact_max_par_error < 1e-12);
    assert!(
        rep_1bp.linearized_vs_exact_rel_diff.unwrap() < 5e-4,
        "1bp linearized vs exact rel diff={:?}",
        rep_1bp.linearized_vs_exact_rel_diff
    );
    assert!(
        rep_1bp.taylor_vs_exact_rel_diff.unwrap() < 1e-5,
        "1bp par Taylor vs exact rel diff={:?}",
        rep_1bp.taylor_vs_exact_rel_diff
    );
    let delta_rel =
        (rep_1bp.par_delta_pnl - rep_1bp.exact_reval_pnl).abs() / rep_1bp.exact_reval_pnl.abs();
    assert!(delta_rel < 1e-2, "1bp delta rel diff={delta_rel}");

    // (b) Large +200 bps parallel + FX shock: quantify par-to-zero convexity & O(dc^2) scaling!
    let spec_50bp = ParStressScenarioSpec::new("par_50bp")
        .with_ir_parallel(0, 0.0050)
        .with_ir_parallel(1, 0.0050);
    let spec_200bp = ParStressScenarioSpec::new("par_200bp")
        .with_ir_parallel(0, 0.0200)
        .with_ir_parallel(1, 0.0200);
    let spec_200bp_fx = spec_200bp
        .clone()
        .with_fx_shock(0, ParSpotShock::Absolute(-0.08));

    let batch = conv
        .evaluate_stress_scenarios(
            &mut dag,
            &trades,
            &[spec_50bp.clone(), spec_200bp.clone(), spec_200bp_fx.clone()],
        )
        .unwrap();
    let rep_50 = &batch[0];
    let rep_200 = &batch[1];
    let rep_200_fx = &batch[2];

    // Batch must match individual call identically.
    let single_200 = conv
        .evaluate_stress_pnl(&mut dag, &trades, &spec_200bp)
        .unwrap();
    assert!((single_200.exact_reval_pnl - rep_200.exact_reval_pnl).abs() < 1e-12);
    assert!((single_200.par_taylor_pnl - rep_200.par_taylor_pnl).abs() < 1e-12);

    // Exact re-bootstrap accuracy < 1e-11 even at +200 bps.
    assert!(rep_200.conversion.ir_conversions[&0].exact_max_par_error < 1e-12);
    assert!(rep_200.conversion.ir_conversions[&1].exact_max_par_error < 1e-12);

    // Par-to-zero convexity is genuinely non-zero on +200 bps and scales ~16x from 50bp -> 200bp (4^2).
    let conv_50 = rep_50.par_to_zero_convexity_pnl.abs();
    let conv_200 = rep_200.par_to_zero_convexity_pnl.abs();
    assert!(
        conv_200 > 500.0,
        "expected material par-to-zero convexity at +200bps, got {conv_200}"
    );
    let quad_ratio = conv_200 / conv_50;
    assert!(
        quad_ratio > 10.0 && quad_ratio < 24.0,
        "expected ~16x O(dc^2) par-to-zero convexity scaling (50bp->200bp), got {quad_ratio}"
    );

    // Par-space Delta + Gamma Taylor (exact Dual2 IFT Hessian) captures both valuation convexity
    // AND par-to-zero convexity: cubic O(dc^3) residual (~64x from 50bp -> 200bp) and >5x smaller
    // than Delta-only error on +200 bps + FX stress.
    let delta_only_err = (rep_200_fx.exact_reval_pnl - rep_200_fx.par_delta_pnl).abs();
    assert!(
        rep_200_fx.exact_vs_taylor_error.abs() < 0.25 * delta_only_err,
        "par Taylor err={} should sharply beat Delta-only err={}",
        rep_200_fx.exact_vs_taylor_error.abs(),
        delta_only_err
    );
    let cubic_ratio = rep_200.exact_vs_taylor_error.abs() / rep_50.exact_vs_taylor_error.abs();
    assert!(
        cubic_ratio > 40.0 && cubic_ratio < 95.0,
        "expected ~64x O(dc^3) Taylor error scaling (50bp->200bp), got {cubic_ratio}"
    );
    assert!(
        rep_200.exact_vs_taylor_error.abs()
            < 0.20 * (rep_200.exact_reval_pnl - rep_200.par_delta_pnl).abs(),
        "pure IR +200bp par Taylor err={} should sharply beat Delta-only err={}",
        rep_200.exact_vs_taylor_error.abs(),
        (rep_200.exact_reval_pnl - rep_200.par_delta_pnl).abs()
    );

    // Verify unknown keys & invalid FX spot fail cleanly.
    assert!(
        conv.convert_scenario(&ParStressScenarioSpec::new("bad_g").with_ir_parallel(9, 0.01))
            .is_err()
    );
    assert!(
        conv.convert_scenario(
            &ParStressScenarioSpec::new("bad_c").with_credit_parallel("NOPE", 0.01)
        )
        .is_err()
    );
    assert!(
        conv.convert_scenario(
            &ParStressScenarioSpec::new("bad_fx").with_fx_shock(5, ParSpotShock::Absolute(0.1))
        )
        .is_err()
    );
    assert!(
        conv.convert_scenario(
            &ParStressScenarioSpec::new("neg_fx").with_fx_shock(0, ParSpotShock::Relative(-1.2))
        )
        .is_err()
    );

    // Sanity check snapshot_factor_vector consistency on stressed exact snapshot.
    assert_eq!(
        snapshot_factor_vector(&rep_200_fx.conversion.exact.snapshot).len(),
        snapshot_factor_vector(conv.par_base_snapshot()).len()
    );
}

#[test]
fn red_team_par_stress_ir_credit_cross_jacobian_and_butterfly_belly_endpoint() {
    // 1. Butterfly shock at t == t_min == belly_years evaluates to belly_shift (not wing_shift).
    let bf = try_par_curve_shock_vector(
        &ParCurveShock::Butterfly {
            wing_shift: -0.0010,
            belly_shift: 0.0025,
            belly_years: 2.0,
        },
        &[2.0, 5.0, 10.0],
        &[0.03, 0.035, 0.04],
        ParShiftKind::Absolute,
    )
    .unwrap();
    assert!((bf[0] - 0.0025).abs() < 1e-15);
    assert!((bf[2] - (-0.0010)).abs() < 1e-15);

    // 2. Pure IR +1bp stress on SnapshotCurve-linked CDS curve includes J_{CR,IR} cross-Jacobian
    //    so linearized par CDS error is O(dc^2) (< 1e-9) instead of O(dc_IR).
    let as_of = d(2026, 3, 2);
    let base = build_multi_ccy_snapshot(as_of, 0.0, 0.0, 1.10);
    let mut dag = MultiCurvePortfolioDag::new();
    dag.evaluate_portfolio(&[], &base).unwrap();
    let usd_ois = dag.cached_curve_group(0).unwrap().system.curves[0].clone();
    let cds_quotes = vec![
        CdsQuote {
            maturity_years: 1.0,
            par_spread: 0.0090,
        },
        CdsQuote {
            maturity_years: 5.0,
            par_spread: 0.0150,
        },
    ];
    let cal = CalibratedCreditCurve::bootstrap(as_of, usd_ois, 0.40, &cds_quotes).unwrap();
    let par_cds: Vec<ParCdsInstrument> = cds_quotes
        .iter()
        .map(|q| ParCdsInstrument::quarterly(q.maturity_years, 0.40).unwrap())
        .collect();
    let conv = ParStressScenarioConverter::from_snapshot(
        base,
        vec![ParCreditCurveSpec {
            name: "CORP_LINKED".into(),
            base_curve: cal.curve,
            discount_link: CreditDiscountLink::SnapshotCurve {
                curve_group: 0,
                disc_curve_idx: 0,
            },
            instruments: par_cds,
            pillar_kind: CreditZeroPillarKind::PiecewiseHazardRate,
        }],
        ParStressConversionConfig::default(),
    )
    .unwrap();
    let rep_ir_1bp = conv
        .convert_scenario(&ParStressScenarioSpec::new("ir_1bp_only").with_ir_parallel(0, 0.0001))
        .unwrap();
    let cr_res = &rep_ir_1bp.credit_conversions["CORP_LINKED"];
    assert!(
        cr_res.linearized_max_par_error < 1e-9,
        "linked CDS linearized_max_par_error={:e} must be O(dc^2)",
        cr_res.linearized_max_par_error
    );
    for (&dh_l, &dh_e) in cr_res
        .delta_zero_linearized
        .iter()
        .zip(&cr_res.delta_zero_exact)
    {
        assert!((dh_l - dh_e).abs() < 1e-8);
    }
}

fn build_non_vanilla_ir_snapshot() -> (
    MultiCurveMarketSnapshot,
    DatedOvernightFutureRateHelper,
    DatedOvernightFutureRateHelper,
) {
    let as_of = d(2026, 2, 2);
    let dc = DayCounter::Act365Fixed;
    let sofr = Arc::new(RateIndex::sofr());
    let fixings = Arc::new(IndexFixings::empty(&sofr));
    let policy = FixingPolicy::default();
    let hw_conv = OvernightFutureConvexity::HullWhite {
        mean_reversion: 0.05,
        sigma: 0.009,
    };

    let fut_1m = DatedOvernightFuture::sofr(2026, 3, SofrFutureTenor::Monthly).unwrap();
    let fut_3m = DatedOvernightFuture::sofr(2026, 6, SofrFutureTenor::Quarterly).unwrap();
    let h_fut_1m = DatedOvernightFutureRateHelper::try_with_policy(
        fut_1m,
        as_of,
        Arc::clone(&fixings),
        policy,
        dc.clone(),
        95.65,
        hw_conv,
    )
    .unwrap();
    let h_fut_3m = DatedOvernightFutureRateHelper::try_with_policy(
        fut_3m,
        as_of,
        fixings,
        policy,
        dc.clone(),
        95.45,
        hw_conv,
    )
    .unwrap();

    // 4-curve group exercising ALL non-vanilla IR helpers:
    // - Curve 0: OIS discount via 1M & 3M OvernightFuture (HullWhite convexity) + 1Y/2Y/5Y OisSwap
    // - Curve 1: 3M projection via 1Y/2Y/5Y DiscountedIrs
    // - Curve 2: 6M projection via 1Y/2Y/5Y TenorBasis (curve_a=2 vs curve_b=1, disc=0)
    // - Curve 3: CSA discount via 1Y/2Y/5Y XccyBasisFloat (disc=3, proj=1)
    let group = MultiCurveGroupSpec::new("USD_NON_VANILLA_4C", 4)
        .with_options(tight_opts())
        // Curve 0: Overnight futures + OIS swaps
        .with_instrument(
            MultiCurveInstrument::OvernightFuture {
                curve_idx: 0,
                helper: h_fut_1m.clone(),
            },
            95.65,
        )
        .with_instrument(
            MultiCurveInstrument::OvernightFuture {
                curve_idx: 0,
                helper: h_fut_3m.clone(),
            },
            95.45,
        )
        .with_instrument(
            MultiCurveInstrument::OisSwap {
                curve_idx: 0,
                start: as_of,
                end: as_of.add_period(Period::Years(1), false),
                frequency: Frequency::Annual,
                day_counter: dc.clone(),
            },
            0.0445,
        )
        .with_instrument(
            MultiCurveInstrument::OisSwap {
                curve_idx: 0,
                start: as_of,
                end: as_of.add_period(Period::Years(2), false),
                frequency: Frequency::Annual,
                day_counter: dc.clone(),
            },
            0.0435,
        )
        .with_instrument(
            MultiCurveInstrument::OisSwap {
                curve_idx: 0,
                start: as_of,
                end: as_of.add_period(Period::Years(5), false),
                frequency: Frequency::Annual,
                day_counter: dc.clone(),
            },
            0.0425,
        )
        // Curve 1: 3M projection IRS
        .with_instrument(
            MultiCurveInstrument::DiscountedIrs {
                proj_idx: 1,
                disc_idx: 0,
                pillar_curve_idx: 1,
                start: as_of,
                end: as_of.add_period(Period::Years(1), false),
                fixed_frequency: Frequency::Annual,
                fixed_day_counter: dc.clone(),
                float_frequency: Some(Frequency::Quarterly),
                float_day_counter: Some(dc.clone()),
                curve_day_counter: Some(dc.clone()),
            },
            0.0470,
        )
        .with_instrument(
            MultiCurveInstrument::DiscountedIrs {
                proj_idx: 1,
                disc_idx: 0,
                pillar_curve_idx: 1,
                start: as_of,
                end: as_of.add_period(Period::Years(2), false),
                fixed_frequency: Frequency::Annual,
                fixed_day_counter: dc.clone(),
                float_frequency: Some(Frequency::Quarterly),
                float_day_counter: Some(dc.clone()),
                curve_day_counter: Some(dc.clone()),
            },
            0.0462,
        )
        .with_instrument(
            MultiCurveInstrument::DiscountedIrs {
                proj_idx: 1,
                disc_idx: 0,
                pillar_curve_idx: 1,
                start: as_of,
                end: as_of.add_period(Period::Years(5), false),
                fixed_frequency: Frequency::Annual,
                fixed_day_counter: dc.clone(),
                float_frequency: Some(Frequency::Quarterly),
                float_day_counter: Some(dc.clone()),
                curve_day_counter: Some(dc.clone()),
            },
            0.0455,
        )
        // Curve 2: 6M projection calibrated via TenorBasis vs 3M Curve 1
        .with_instrument(
            MultiCurveInstrument::TenorBasis {
                pillar_curve_idx: 2,
                curve_a: 2,
                curve_b: 1,
                disc_idx: 0,
                start: as_of,
                end: as_of.add_period(Period::Years(1), false),
                freq_a: Frequency::Semiannual,
                freq_b: Frequency::Quarterly,
                day_counter_a: dc.clone(),
                day_counter_b: dc.clone(),
                curve_day_counter: dc.clone(),
            },
            0.0018,
        )
        .with_instrument(
            MultiCurveInstrument::TenorBasis {
                pillar_curve_idx: 2,
                curve_a: 2,
                curve_b: 1,
                disc_idx: 0,
                start: as_of,
                end: as_of.add_period(Period::Years(2), false),
                freq_a: Frequency::Semiannual,
                freq_b: Frequency::Quarterly,
                day_counter_a: dc.clone(),
                day_counter_b: dc.clone(),
                curve_day_counter: dc.clone(),
            },
            0.0021,
        )
        .with_instrument(
            MultiCurveInstrument::TenorBasis {
                pillar_curve_idx: 2,
                curve_a: 2,
                curve_b: 1,
                disc_idx: 0,
                start: as_of,
                end: as_of.add_period(Period::Years(5), false),
                freq_a: Frequency::Semiannual,
                freq_b: Frequency::Quarterly,
                day_counter_a: dc.clone(),
                day_counter_b: dc.clone(),
                curve_day_counter: dc.clone(),
            },
            0.0024,
        )
        // Curve 3: CSA discount curve calibrated via XccyBasisFloat against Curve 1
        .with_instrument(
            MultiCurveInstrument::XccyBasisFloat {
                pillar_curve_idx: 3,
                proj_curve_idx: 1,
                start: as_of,
                end: as_of.add_period(Period::Years(1), false),
                frequency: Frequency::Quarterly,
                accrual_dc: dc.clone(),
                curve_dc: dc.clone(),
            },
            -0.0015,
        )
        .with_instrument(
            MultiCurveInstrument::XccyBasisFloat {
                pillar_curve_idx: 3,
                proj_curve_idx: 1,
                start: as_of,
                end: as_of.add_period(Period::Years(2), false),
                frequency: Frequency::Quarterly,
                accrual_dc: dc.clone(),
                curve_dc: dc.clone(),
            },
            -0.0020,
        )
        .with_instrument(
            MultiCurveInstrument::XccyBasisFloat {
                pillar_curve_idx: 3,
                proj_curve_idx: 1,
                start: as_of,
                end: as_of.add_period(Period::Years(5), false),
                frequency: Frequency::Quarterly,
                accrual_dc: dc.clone(),
                curve_dc: dc,
            },
            -0.0025,
        );

    let snap = MultiCurveMarketSnapshot {
        ref_date: as_of,
        curve_groups: vec![group],
        fx_spots: vec![1.10],
        ir_lgm_alphas: vec![0.008],
        ir_lgm_reversions: vec![0.03],
        fx_vols: vec![0.10],
        correlations: vec![0.25],
        eq_spots: vec![100.0],
        eq_vols: vec![0.20],
    };
    (snap, h_fut_1m, h_fut_3m)
}

#[test]
fn par_curve_instrument_non_vanilla_roundtrip_jacobian_and_ad() {
    let (snap, h_fut_1m, h_fut_3m) = build_non_vanilla_ir_snapshot();
    let as_of = snap.ref_date;
    let dc = DayCounter::Act365Fixed;

    let mut dag = MultiCurvePortfolioDag::new();
    dag.evaluate_portfolio(&[], &snap).unwrap();
    let curves = dag.cached_curve_group(0).unwrap().system.curves.clone();

    let par_insts = vec![
        ParCurveInstrument::overnight_future(0, h_fut_1m.clone()),
        ParCurveInstrument::overnight_future(0, h_fut_3m.clone()),
        ParCurveInstrument::ois(
            0,
            as_of,
            as_of.add_period(Period::Years(1), false),
            Frequency::Annual,
            dc.clone(),
        ),
        ParCurveInstrument::ois(
            0,
            as_of,
            as_of.add_period(Period::Years(2), false),
            Frequency::Annual,
            dc.clone(),
        ),
        ParCurveInstrument::ois(
            0,
            as_of,
            as_of.add_period(Period::Years(5), false),
            Frequency::Annual,
            dc.clone(),
        ),
        ParCurveInstrument::dual_curve_irs(
            1,
            0,
            as_of,
            as_of.add_period(Period::Years(1), false),
            Frequency::Annual,
            dc.clone(),
            Frequency::Quarterly,
            dc.clone(),
            dc.clone(),
        ),
        ParCurveInstrument::dual_curve_irs(
            1,
            0,
            as_of,
            as_of.add_period(Period::Years(2), false),
            Frequency::Annual,
            dc.clone(),
            Frequency::Quarterly,
            dc.clone(),
            dc.clone(),
        ),
        ParCurveInstrument::dual_curve_irs(
            1,
            0,
            as_of,
            as_of.add_period(Period::Years(5), false),
            Frequency::Annual,
            dc.clone(),
            Frequency::Quarterly,
            dc.clone(),
            dc.clone(),
        ),
        ParCurveInstrument::tenor_basis(
            2,
            1,
            0,
            as_of,
            as_of.add_period(Period::Years(1), false),
            Frequency::Semiannual,
            Frequency::Quarterly,
            dc.clone(),
            dc.clone(),
            dc.clone(),
        ),
        ParCurveInstrument::tenor_basis(
            2,
            1,
            0,
            as_of,
            as_of.add_period(Period::Years(2), false),
            Frequency::Semiannual,
            Frequency::Quarterly,
            dc.clone(),
            dc.clone(),
            dc.clone(),
        ),
        ParCurveInstrument::tenor_basis(
            2,
            1,
            0,
            as_of,
            as_of.add_period(Period::Years(5), false),
            Frequency::Semiannual,
            Frequency::Quarterly,
            dc.clone(),
            dc.clone(),
            dc.clone(),
        ),
        ParCurveInstrument::xccy_basis_float(
            3,
            1,
            as_of,
            as_of.add_period(Period::Years(1), false),
            Frequency::Quarterly,
            dc.clone(),
            dc.clone(),
        ),
        ParCurveInstrument::xccy_basis_float(
            3,
            1,
            as_of,
            as_of.add_period(Period::Years(2), false),
            Frequency::Quarterly,
            dc.clone(),
            dc.clone(),
        ),
        ParCurveInstrument::xccy_basis_float(
            3,
            1,
            as_of,
            as_of.add_period(Period::Years(5), false),
            Frequency::Quarterly,
            dc.clone(),
            dc.clone(),
        ),
    ];

    // 1. Exact par-rate roundtrip vs input quotes (futures converted from price 100*(1 - R)).
    let expected_rates = [
        (100.0 - 95.65) * 0.01,
        (100.0 - 95.45) * 0.01,
        0.0445,
        0.0435,
        0.0425,
        0.0470,
        0.0462,
        0.0455,
        0.0018,
        0.0021,
        0.0024,
        -0.0015,
        -0.0020,
        -0.0025,
    ];
    for (i, (inst, &exp)) in par_insts.iter().zip(&expected_rates).enumerate() {
        let got = inst.try_par_rate(&curves).unwrap();
        assert!(
            (got - exp).abs() < 1e-12,
            "pillar {i} roundtrip mismatch: got={got} expected={exp}"
        );
    }

    // PartialEq reflexivity / distinction check for all new variants.
    assert_eq!(par_insts[0], par_insts[0]);
    assert_ne!(par_insts[0], par_insts[1]);
    assert_eq!(par_insts[8], par_insts[8]);
    assert_ne!(par_insts[8], par_insts[9]);
    assert_eq!(par_insts[11], par_insts[11]);
    assert_ne!(par_insts[11], par_insts[12]);

    // 2. Exact ZeroToParConverter Dual<1> Jacobian vs central finite differences on every entry.
    let z2p = ZeroToParConverter::from_discount_curves(
        &curves,
        &par_insts,
        ParJacobianRegularization::None,
    )
    .unwrap();
    let j = z2p.jacobian();
    let n = par_insts.len();
    let eps = 1e-6;
    for col in 0..n {
        let mut dz_p = vec![0.0; n];
        let mut dz_m = vec![0.0; n];
        dz_p[col] = eps;
        dz_m[col] = -eps;
        let cp = apply_zero_shifts_to_curves(&curves, &dz_p).unwrap();
        let cm = apply_zero_shifts_to_curves(&curves, &dz_m).unwrap();
        for (row, inst) in par_insts.iter().enumerate() {
            let fd =
                (inst.try_par_rate(&cp).unwrap() - inst.try_par_rate(&cm).unwrap()) / (2.0 * eps);
            assert!(
                (j[(row, col)] - fd).abs() < 1e-7 * fd.abs().max(1.0),
                "Jacobian ({row},{col}) AD={} vs FD={fd}",
                j[(row, col)]
            );
        }
    }

    // 3. Reverse-mode TapeVar & Dual<1> agreement + TapeScope::rollback_on_err safety.
    let guard = TapeScope::guard_with_capacity(65_536);
    let mut z_vars = Vec::with_capacity(n);
    let mut tv_curves = Vec::with_capacity(curves.len());
    for c in &curves {
        let mut dfs = Vec::with_capacity(c.times.len());
        for (&t, &p) in c.times.iter().zip(&c.discounts) {
            let z = TapeScope::with_active(|tape| tape.input(-p.ln() / t));
            z_vars.push(z);
            dfs.push((-z * t).exp());
        }
        tv_curves.push(DiscountCurve::try_new(c.reference_date, c.times.clone(), dfs).unwrap());
    }
    let nodes_before_err = TapeScope::with_active(|t| t.len());
    assert!(
        ParCurveInstrument::tenor_basis(
            2,
            1,
            0,
            as_of,
            as_of,
            Frequency::Semiannual,
            Frequency::Quarterly,
            dc.clone(),
            dc.clone(),
            dc.clone(),
        )
        .try_par_rate(&tv_curves)
        .is_err()
    );
    assert!(
        ParCurveInstrument::xccy_basis_float(
            3,
            1,
            Date::from_days(as_of.days() - 5),
            as_of.add_period(Period::Years(1), false),
            Frequency::Quarterly,
            dc.clone(),
            dc.clone(),
        )
        .try_par_rate(&tv_curves)
        .is_err()
    );
    assert!(
        ParCurveInstrument::overnight_future(99, h_fut_1m)
            .try_par_rate(&tv_curves)
            .is_err()
    );
    assert_eq!(nodes_before_err, TapeScope::with_active(|t| t.len()));

    // Check reverse-mode TapeVar gradients for representative OvernightFuture (0, 1),
    // TenorBasis (10), and XccyBasisFloat (13) rows against Dual Jacobian j.
    for row in [0usize, 1, 10, 13] {
        let rate_tv = par_insts[row].try_par_rate(&tv_curves).unwrap();
        let grad = TapeScope::gradient_from(rate_tv);
        for (col, &zv) in z_vars.iter().enumerate() {
            assert!(
                (grad.gradient(zv) - j[(row, col)]).abs() < 1e-10,
                "TapeVar vs Dual mismatch at ({row},{col}): tv={} dual={}",
                grad.gradient(zv),
                j[(row, col)]
            );
        }
    }
    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }

    // Explicit Dual<1> sanity check on 3M compounded OvernightFuture with HullWhite convexity.
    let mut c0_dual: Vec<DiscountCurve<Dual<1>>> = curves
        .iter()
        .map(|c| {
            c.to_ad_curve(
                &c.discounts
                    .iter()
                    .map(|&p| Dual::from_value(p))
                    .collect::<Vec<_>>(),
            )
        })
        .collect();
    let t1 = curves[0].times[1];
    let p1 = curves[0].discounts[1];
    c0_dual[0].discounts[1] = Dual {
        val: p1,
        d: [-t1 * p1],
    };
    let r_fut_d = par_insts[1].try_par_rate(&c0_dual).unwrap();
    assert!((r_fut_d.d[0] - j[(1, 1)]).abs() < 1e-13);
}

#[test]
fn par_stress_non_vanilla_ir_helpers_exact_rebootstrap_and_taylor_pnl() {
    let (base, h_fut_1m, h_fut_3m) = build_non_vanilla_ir_snapshot();
    let as_of = base.ref_date;
    let dc = DayCounter::Act365Fixed;

    let conv = ParStressScenarioConverter::from_snapshot(
        base.clone(),
        vec![],
        ParStressConversionConfig::default(),
    )
    .unwrap();

    // Base par snapshot stores futures price quotes (100 * (1 - R_fut)) for OvernightFuture.
    let base_q = &conv.par_base_snapshot().curve_groups[0].quotes;
    assert!((base_q[0] - 95.65).abs() < 1e-10);
    assert!((base_q[1] - 95.45).abs() < 1e-10);

    // Custom ZeroRatePillarHelper snapshot now round-trips cleanly with exact identity Jacobian,
    // while invalid custom par-stress descriptors (e.g. zero quote_scale) are still rejected.
    let custom_zero_conv = ParStressScenarioConverter::from_snapshot(
        conv.base_zero_snapshot().clone(),
        vec![],
        ParStressConversionConfig::default(),
    )
    .expect("Custom ZeroRatePillarHelper snapshot should now succeed");
    let j_id = custom_zero_conv.ir_converter(0).unwrap().jacobian();
    for r in 0..j_id.nrows() {
        for c in 0..j_id.ncols() {
            let expected = if r == c { 1.0 } else { 0.0 };
            assert!((j_id[(r, c)] - expected).abs() < 1e-11);
        }
    }
    let bad_tag = match &conv.base_zero_snapshot().curve_groups[0].instruments[0] {
        MultiCurveInstrument::Custom { tag, .. } => *tag,
        _ => unreachable!(),
    };
    let mut bad_descs = BTreeMap::new();
    bad_descs.insert(
        bad_tag,
        CustomParStressDescriptor::from_kernel(
            0,
            as_of.add_period(Period::Years(1), false),
            dc.clone(),
            CustomForwardZeroCouponRateKernel {
                curve_idx: 0,
                start: as_of,
                end: as_of.add_period(Period::Years(1), false),
                dc: dc.clone(),
            },
        )
        .with_linear_quote_transform(0.0, 0.0),
    );
    let custom_bad = ParStressScenarioConverter::from_snapshot_with_custom_descriptors(
        conv.base_zero_snapshot().clone(),
        vec![],
        bad_descs,
        ParStressConversionConfig::default(),
    );
    assert!(matches!(
        custom_bad,
        Err(ScenarioStressError::InvalidInput(_))
    ));

    // Stress suite covering parallel, negative-rate futures (>100 price), per-curve basis shocks,
    // and relative shock on OvernightFuture + OIS curve.
    let scenarios = vec![
        ParStressScenarioSpec::new("all_parallel_up_150bp").with_ir_parallel(0, 0.0150),
        ParStressScenarioSpec::new("ois_fut_negative_rates").with_ir_shock(
            0,
            ParCurveStressEntry::absolute(ParCurveShock::Parallel(-0.0550)).for_curve(0),
        ),
        ParStressScenarioSpec::new("tenor_basis_widening_50bp").with_ir_shock(
            0,
            ParCurveStressEntry::absolute(ParCurveShock::Steepener {
                short_shift: 0.0020,
                long_shift: 0.0060,
            })
            .for_curve(2),
        ),
        ParStressScenarioSpec::new("xccy_basis_tightening_40bp").with_ir_shock(
            0,
            ParCurveStressEntry::absolute(ParCurveShock::Parallel(-0.0040)).for_curve(3),
        ),
        ParStressScenarioSpec::new("ois_fut_relative_20pct").with_ir_shock(
            0,
            ParCurveStressEntry::relative(ParCurveShock::Parallel(0.20)).for_curve(0),
        ),
    ];

    let mut dag = MultiCurvePortfolioDag::new();
    for spec in &scenarios {
        let rep = conv.convert_scenario(spec).unwrap();
        let res = &rep.ir_conversions[&0];
        assert!(
            res.exact_max_par_error < 1e-11,
            "{}: exact_max_par_error={:e}",
            spec.name,
            res.exact_max_par_error
        );

        // Verify exact DAG curves reprice futures prices, tenor basis spreads, and xccy spreads.
        dag.evaluate_portfolio(&[], &rep.exact.snapshot).unwrap();
        let exact_curves = &dag.cached_curve_group(0).unwrap().system.curves;
        let p_1m = h_fut_1m
            .implied_price(&exact_curves[0], h_fut_1m.convexity())
            .unwrap();
        let p_3m = h_fut_3m
            .implied_price(&exact_curves[0], h_fut_3m.convexity())
            .unwrap();
        assert!(
            (p_1m - 100.0 * (1.0 - res.target_par_quotes[0])).abs() < 1e-9,
            "{}: 1M future price {p_1m} vs target {}",
            spec.name,
            100.0 * (1.0 - res.target_par_quotes[0])
        );
        assert!(
            (p_3m - 100.0 * (1.0 - res.target_par_quotes[1])).abs() < 1e-9,
            "{}: 3M future price {p_3m} vs target {}",
            spec.name,
            100.0 * (1.0 - res.target_par_quotes[1])
        );
    }

    // Confirm negative-rate stress drives futures rates negative (implied price > 100).
    let neg_rep = conv.convert_scenario(&scenarios[1]).unwrap();
    assert!(neg_rep.ir_conversions[&0].target_par_quotes[0] < 0.0);
    assert!(neg_rep.ir_conversions[&0].target_par_quotes[1] < 0.0);
    // Confirm targeted curve-2 shock leaves curves 0, 1, 3 par shifts strictly zero.
    let tb_rep = conv.convert_scenario(&scenarios[2]).unwrap();
    let tb_shifts = &tb_rep.ir_conversions[&0].par_shifts;
    assert!(tb_shifts[..8].iter().all(|&s| s == 0.0));
    assert!(tb_shifts[8..11].iter().all(|&s| s > 0.001));
    assert!(tb_shifts[11..].iter().all(|&s| s == 0.0));

    // Portfolio stress P&L & par Taylor (with -100 * par_shift conversion for OvernightFuture):
    // Swaps referencing curves 0 (OIS/futures), 1 (3M), 2 (6M TenorBasis), and 3 (XccyBasisFloat).
    let trades = vec![
        MultiCurveTrade::MultiCurveIrsSwap {
            id: 101,
            curve_group: 0,
            disc_curve_idx: 0,
            proj_curve_idx: 2, // 6M curve calibrated via TenorBasis
            fx_index: None,
            notional: 10_000_000.0,
            fixed_rate: 0.0470,
            start: as_of,
            end: as_of.add_period(Period::Years(5), false),
            fixed_frequency: Frequency::Annual,
            float_frequency: Frequency::Semiannual,
            fixed_dc: dc.clone(),
            float_dc: dc.clone(),
            curve_dc: dc.clone(),
            swap_type: SwapType::Payer,
        },
        MultiCurveTrade::MultiCurveIrsSwap {
            id: 102,
            curve_group: 0,
            disc_curve_idx: 3, // CSA discount curve calibrated via XccyBasisFloat
            proj_curve_idx: 1,
            fx_index: None,
            notional: 8_000_000.0,
            fixed_rate: 0.0455,
            start: as_of,
            end: as_of.add_period(Period::Years(4), false),
            fixed_frequency: Frequency::Annual,
            float_frequency: Frequency::Quarterly,
            fixed_dc: dc.clone(),
            float_dc: dc.clone(),
            curve_dc: dc,
            swap_type: SwapType::Receiver,
        },
    ];

    // 1 bp parallel shock: exact, linearized, and par Taylor agree tightly!
    let spec_1bp = ParStressScenarioSpec::new("nv_1bp").with_ir_parallel(0, 1e-4);
    let rep_1bp = conv
        .evaluate_stress_pnl(&mut dag, &trades, &spec_1bp)
        .unwrap();
    assert!(
        rep_1bp.linearized_vs_exact_rel_diff.unwrap() < 1e-3,
        "1bp lin vs exact rel diff = {:?}",
        rep_1bp.linearized_vs_exact_rel_diff
    );
    assert!(
        rep_1bp.taylor_vs_exact_rel_diff.unwrap() < 1e-4,
        "1bp taylor vs exact rel diff = {:?}",
        rep_1bp.taylor_vs_exact_rel_diff
    );

    // 1 bp OIS+futures-only shock specifically verifies -100 * par_shift sign & scale!
    let spec_fut_1bp = ParStressScenarioSpec::new("fut_1bp").with_ir_shock(
        0,
        ParCurveStressEntry::absolute(ParCurveShock::Parallel(1e-4)).for_curve(0),
    );
    let rep_fut_1bp = conv
        .evaluate_stress_pnl(&mut dag, &trades, &spec_fut_1bp)
        .unwrap();
    assert!(
        rep_fut_1bp.taylor_vs_exact_rel_diff.unwrap() < 1e-4,
        "futures-curve 1bp taylor vs exact rel diff = {:?}",
        rep_fut_1bp.taylor_vs_exact_rel_diff
    );

    // 50 bp vs 200 bp stress: par Taylor sharply beats Delta-only and scales O(dc^3).
    let spec_50bp = ParStressScenarioSpec::new("nv_50bp").with_ir_parallel(0, 0.0050);
    let spec_200bp = ParStressScenarioSpec::new("nv_200bp").with_ir_parallel(0, 0.0200);
    let batch = conv
        .evaluate_stress_scenarios(&mut dag, &trades, &[spec_50bp, spec_200bp])
        .unwrap();
    let (r50, r200) = (&batch[0], &batch[1]);
    let delta_err_200 = (r200.exact_reval_pnl - r200.par_delta_pnl).abs();
    assert!(
        r200.exact_vs_taylor_error.abs() < 0.25 * delta_err_200,
        "200bp par Taylor err={} should sharply beat Delta-only err={delta_err_200}",
        r200.exact_vs_taylor_error.abs()
    );
    let cubic_ratio = r200.exact_vs_taylor_error.abs() / r50.exact_vs_taylor_error.abs();
    assert!(
        cubic_ratio > 35.0 && cubic_ratio < 95.0,
        "expected ~64x O(dc^3) Taylor error scaling (50bp->200bp), got {cubic_ratio}"
    );
}

#[test]
fn ewma_vol_scaled_returns_subnormal_underflow_regression_f64_dual_tapevar() {
    // 1. Tiny non-zero initial return 1e-170 followed by 0.01: slice-normalized burn-in RMS
    // computes exact vol0 = 1e-170 / sqrt(10) without underflowing to the full-window fallback.
    let rets = [1e-170, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.01];
    let lambda = 0.94;
    let (scaled_f64, cur_f64) = try_ewma_vol_scaled_returns(&rets, lambda).unwrap();
    let cur_expected = 0.01 * (1.0 - lambda).sqrt();
    let s0_expected = cur_expected * 10.0_f64.sqrt();
    assert!((cur_f64 - cur_expected).abs() < 1e-15 * cur_expected);
    assert!((scaled_f64[0] - s0_expected).abs() < 1e-14 * s0_expected);
    assert!(scaled_f64.iter().all(|v| v.is_finite()));

    // Wrt r[10] on [1e-170, 0..0, 0.01], all derivatives are finite; wrt r[0], d(scaled[10])/dr[0]
    // ~ -8.24e335 genuinely overflows f64::MAX and returns Err cleanly.
    let mut rets_d10: Vec<Dual<1>> = rets.iter().map(|&x| Dual::from_f64(x)).collect();
    rets_d10[10] = Dual::variable(rets[10], 0);
    let (sd10, cur_d10) = try_ewma_vol_scaled_returns(&rets_d10, lambda).unwrap();
    assert!(cur_d10.all_lanes_finite() && sd10.iter().all(|v| v.all_lanes_finite()));
    assert!((sd10[0].d[0] - (10.0 * (1.0 - lambda)).sqrt()).abs() < 1e-12);
    assert!((cur_d10.d[0] - (1.0 - lambda).sqrt()).abs() < 1e-12);

    // At [1e-100, 0..0, 0.01], both r[0] and r[10] derivatives (including d(scaled[10])/dr[0] ~ -8e195)
    // fit in IEEE-754 f64 and match between Dual<2> and TapeVar<f64>.
    let mut rets_ad = rets;
    rets_ad[0] = 1e-100;
    let mut rets_dual: Vec<Dual<2>> = rets_ad.iter().map(|&x| Dual::from_f64(x)).collect();
    rets_dual[0] = Dual::variable(rets_ad[0], 0);
    rets_dual[10] = Dual::variable(rets_ad[10], 1);
    let (scaled_d, cur_d) = try_ewma_vol_scaled_returns(&rets_dual, lambda).unwrap();
    assert!(cur_d.all_lanes_finite());
    assert!(scaled_d.iter().all(|v| v.all_lanes_finite()));
    assert!(scaled_d[0].d[0].abs() < 1e-15);
    assert!((scaled_d[0].d[1] - (10.0 * (1.0 - lambda)).sqrt()).abs() < 1e-12);
    assert!((cur_d.d[1] - (1.0 - lambda).sqrt()).abs() < 1e-12);

    // 2. True zero-prefix [0..0, 0.01]: cleanly falls back to full-window RMS in f64, Dual, TapeVar.
    let mut zero_prefix = rets;
    zero_prefix[0] = 0.0;
    let (scaled_zero, cur_zero) = try_ewma_vol_scaled_returns(&zero_prefix, lambda).unwrap();
    assert!(cur_zero.is_finite() && cur_zero > 0.0);
    assert!(scaled_zero.iter().all(|v| v.is_finite()));
    let var0_expected = (0.01_f64 * 0.01) / (zero_prefix.len() as f64);
    let ratio0_expected = cur_zero / var0_expected.sqrt();

    let mut zp_dual: Vec<Dual<2>> = zero_prefix.iter().map(|&x| Dual::from_f64(x)).collect();
    zp_dual[0] = Dual::variable(0.0, 0);
    zp_dual[10] = Dual::variable(zero_prefix[10], 1);
    let (zp_sd, zp_cur_d) = try_ewma_vol_scaled_returns(&zp_dual, lambda).unwrap();
    assert!(zp_cur_d.all_lanes_finite());
    assert!(zp_sd.iter().all(|v| v.all_lanes_finite()));
    assert!((zp_sd[0].d[0] - ratio0_expected).abs() < 1e-12);
    let h = 1e-6;
    let mut up = zero_prefix;
    let mut dn = zero_prefix;
    up[10] += h;
    dn[10] -= h;
    let (su, cu) = try_ewma_vol_scaled_returns(&up, lambda).unwrap();
    let (sd, cd) = try_ewma_vol_scaled_returns(&dn, lambda).unwrap();
    let fd_cur_10 = (cu - cd) / (2.0 * h);
    let fd_s10_10 = (su[10] - sd[10]) / (2.0 * h);
    assert!((zp_cur_d.d[1] - fd_cur_10).abs() < 1e-8);
    assert!((zp_sd[10].d[1] - fd_s10_10).abs() < 1e-8);

    // 3. Reverse-mode TapeVar<f64>: exact agreement with Dual<2> on primal & gradients.
    let guard = TapeScope::guard();
    let rv: Vec<TapeVar<f64>> = rets_ad
        .iter()
        .map(|&x| TapeScope::with_active(|t| t.input(x)))
        .collect();
    let (scaled_tv, cur_tv) = try_ewma_vol_scaled_returns(&rv, lambda).unwrap();
    assert!((cur_tv.val() - cur_f64).abs() < 1e-15);
    let obj = scaled_tv[0] + scaled_tv[10] * TapeVar::from_f64(0.5) + cur_tv;
    let grad = TapeScope::gradient_from(obj);
    let expected_g0 = scaled_d[0].d[0] + 0.5 * scaled_d[10].d[0] + cur_d.d[0];
    let expected_g10 = scaled_d[0].d[1] + 0.5 * scaled_d[10].d[1] + cur_d.d[1];
    assert!(grad.gradient(rv[0]).is_finite());
    assert!(grad.gradient(rv[10]).is_finite());
    assert!((grad.gradient(rv[0]) - expected_g0).abs() < 1e-12 * (1.0 + expected_g0.abs()));
    assert!((grad.gradient(rv[10]) - expected_g10).abs() < 1e-12 * (1.0 + expected_g10.abs()));

    let zp_tv: Vec<TapeVar<f64>> = zero_prefix
        .iter()
        .map(|&x| TapeScope::with_active(|t| t.input(x)))
        .collect();
    let (zp_stv, zp_ctv) = try_ewma_vol_scaled_returns(&zp_tv, lambda).unwrap();
    let zp_obj = zp_stv[0] + zp_stv[10] * TapeVar::from_f64(0.5) + zp_ctv;
    let zp_grad = TapeScope::gradient_from(zp_obj);
    assert!(
        (zp_grad.gradient(zp_tv[0]) - (zp_sd[0].d[0] + 0.5 * zp_sd[10].d[0] + zp_cur_d.d[0])).abs()
            < 1e-12
    );
    assert!(
        (zp_grad.gradient(zp_tv[10]) - (zp_sd[0].d[1] + 0.5 * zp_sd[10].d[1] + zp_cur_d.d[1]))
            .abs()
            < 1e-12
    );
    let rv_sub0 = TapeScope::with_active(|t| t.input(1e-170));
    let rv_sub1 = TapeScope::with_active(|t| t.input(0.0));

    // 4. Tiny non-zero returns ([1e-170, 0.0]) preserve exact degree-1 scale homogeneity
    // in f64, Dual, and TapeVar without underflow collapse; identically zero returns stay zero.
    let (unit_s, unit_c) = try_ewma_vol_scaled_returns(&[1.0_f64, 0.0], lambda).unwrap();
    let (unit_d_s, unit_d_c) =
        try_ewma_vol_scaled_returns(&[Dual::<1>::variable(1.0, 0), Dual::from_f64(0.0)], lambda)
            .unwrap();
    let sub_only_f64 = [1e-170, 0.0];
    let (z_s, z_c) = try_ewma_vol_scaled_returns(&sub_only_f64, lambda).unwrap();
    assert!((z_s[0] / 1e-170 - unit_s[0]).abs() < 1e-14);
    assert_eq!(z_s[1], 0.0);
    assert!((z_c / 1e-170 - unit_c).abs() < 1e-14);
    let sub_only_d = [Dual::<1>::variable(1e-170, 0), Dual::from_f64(0.0)];
    let (zd_s, zd_c) = try_ewma_vol_scaled_returns(&sub_only_d, lambda).unwrap();
    assert!(zd_c.all_lanes_finite() && zd_s.iter().all(|v| v.all_lanes_finite()));
    assert!((zd_s[0].d[0] - unit_d_s[0].d[0]).abs() < 1e-12);
    assert!((zd_c.d[0] - unit_d_c.d[0]).abs() < 1e-12);
    let sub_only_tv = [rv_sub0, rv_sub1];
    let (zt_s, zt_c) = try_ewma_vol_scaled_returns(&sub_only_tv, lambda).unwrap();
    assert!((zt_s[0].val() / 1e-170 - unit_s[0]).abs() < 1e-14);
    assert!((zt_c.val() / 1e-170 - unit_c).abs() < 1e-14);
    let grad_sub = TapeScope::gradient_from(zt_s[0]);
    assert!((grad_sub.gradient(rv_sub0) - unit_d_s[0].d[0]).abs() < 1e-12);
    let (zeros_s, zeros_c) = try_ewma_vol_scaled_returns(&[0.0_f64, 0.0], lambda).unwrap();
    assert_eq!(zeros_s, vec![0.0, 0.0]);
    assert_eq!(zeros_c, 0.0);

    // 5. Ultra-tiny non-zero return whose full-window average underflows (falls back to r_pos^2).
    let mut tiny_tail = vec![0.0_f64; 1002];
    tiny_tail[0] = 1e-170;
    tiny_tail[1001] = 1e-160;
    let (tt_s, tt_c) = try_ewma_vol_scaled_returns(&tiny_tail, lambda).unwrap();
    assert!(tt_c.is_finite() && tt_c > 0.0);
    assert!(tt_s.iter().all(|v| v.is_finite()));

    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}

/// Custom generic par-rate kernel for a compounded zero-coupon swap:
/// `(P(t_start) / P(t_end) - 1) / tau` where `tau = dc.year_fraction(start, end)` on `curve_idx`.
#[derive(Clone)]
struct CustomForwardZeroCouponRateKernel {
    curve_idx: usize,
    start: Date,
    end: Date,
    dc: DayCounter,
}

impl GenericParRateKernel for CustomForwardZeroCouponRateKernel {
    fn eval_par_rate<T: Real>(&self, curves: &[DiscountCurve<T>]) -> Result<T, String> {
        let c = curves
            .get(self.curve_idx)
            .ok_or_else(|| "custom kernel curve_idx out of range".to_string())?;
        let t0 = self
            .dc
            .year_fraction(c.reference_date, self.start, None, None);
        let t1 = self
            .dc
            .year_fraction(c.reference_date, self.end, None, None);
        let tau = self.dc.year_fraction(self.start, self.end, None, None);
        if tau <= 0.0 || t1 <= t0 {
            return Err("invalid custom forward-swap accrual".into());
        }
        let p0 = if t0 <= 0.0 {
            T::one()
        } else {
            c.discount_factor(t0)
        };
        let p1 = c.discount_factor(t1);
        Ok((p0 / p1 - T::one()) / T::from_f64(tau))
    }
}

/// Raw custom MultiCurveHelper using a bilinear swap-NPV residual `F(D, q) = q * A(D) - (1 - P(T))`
/// where `dF/dq = A(D) != -1`, exercising exact Tier-1 IFT par-rate recovery on raw `Custom { tag, builder }`.
struct BilinearSwapNpvCustomHelper {
    curve_idx: usize,
    end: Date,
    pay_dates: Vec<Date>,
    taus: Vec<f64>,
    dc: DayCounter,
    quote: f64,
}

impl BilinearSwapNpvCustomHelper {
    fn eval<T: Real>(&self, curves: &[DiscountCurve<T>], q: T) -> T {
        let Some(c) = curves.get(self.curve_idx) else {
            return T::from_f64(f64::NAN);
        };
        let mut annuity = T::zero();
        for (&dt, &tau) in self.pay_dates.iter().zip(&self.taus) {
            let t = self.dc.year_fraction(c.reference_date, dt, None, None);
            annuity += c.discount_factor(t) * T::from_f64(tau);
        }
        let t_end = self
            .dc
            .year_fraction(c.reference_date, self.end, None, None);
        q * annuity - (T::one() - c.discount_factor(t_end))
    }
}

impl MultiCurveHelper for BilinearSwapNpvCustomHelper {
    fn curve_index(&self) -> usize {
        self.curve_idx
    }
    fn pillar_time(&self, reference_date: Date) -> f64 {
        self.dc.year_fraction(reference_date, self.end, None, None)
    }
    fn quote_value(&self) -> f64 {
        self.quote
    }
    fn residual_curves(&self, curves: &[DiscountCurve<f64>]) -> f64 {
        self.eval(curves, self.quote)
    }
    fn residual_curves_dual(&self, curves: &[DiscountCurve<Dual<1>>]) -> Dual<1> {
        self.eval(curves, Dual::from_value(self.quote))
    }
    fn quote_derivative(&self, curves: &[DiscountCurve<f64>]) -> f64 {
        let Some(c) = curves.get(self.curve_idx) else {
            return f64::NAN;
        };
        self.pay_dates
            .iter()
            .zip(&self.taus)
            .map(|(&dt, &tau)| {
                let t = self.dc.year_fraction(c.reference_date, dt, None, None);
                c.discount_factor(t) * tau
            })
            .sum()
    }
    fn residual_curves_jet2(
        &self,
        curves: &[DiscountCurve<Dual2<2>>],
        quote: Dual2<2>,
    ) -> Option<Dual2<2>> {
        Some(self.eval(curves, quote))
    }
    fn boxed_multicurve_jet2(&self) -> Option<MultiCurveJet2Evaluator> {
        let curve_idx = self.curve_idx;
        let end = self.end;
        let pay_dates = self.pay_dates.clone();
        let taus = self.taus.clone();
        let dc = self.dc.clone();
        Some(Arc::new(move |curves, q| {
            let helper = BilinearSwapNpvCustomHelper {
                curve_idx,
                end,
                pay_dates: pay_dates.clone(),
                taus: taus.clone(),
                dc: dc.clone(),
                quote: q.val,
            };
            helper.eval(curves, q)
        }))
    }
}

#[test]
fn custom_multicurve_instrument_par_stress_roundtrip_ad_and_rebootstrap() {
    let as_of = d(2026, 3, 2);
    let dc = DayCounter::Act365Fixed;
    let m6 = as_of.add_period(Period::Months(6), false);
    let y1 = as_of.add_period(Period::Years(1), false);
    let y2 = as_of.add_period(Period::Years(2), false);
    let y3 = as_of.add_period(Period::Years(3), false);

    // 1. Direct ParCurveInstrument::from_generic_kernel AD verification (f64, Dual<4>, Dual2<4>, TapeVar<f64>)
    // + rollback_on_err hygiene on invalid curve index.
    let base_times = vec![0.5, 1.0, 2.0, 3.0];
    let base_dfs: Vec<f64> = base_times
        .iter()
        .enumerate()
        .map(|(i, &t)| (-(0.032 + 0.004 * (i as f64)) * t).exp())
        .collect();
    let base_curve = DiscountCurve::try_new(as_of, base_times.clone(), base_dfs.clone()).unwrap();
    let custom_kernel = CustomForwardZeroCouponRateKernel {
        curve_idx: 0,
        start: m6,
        end: y2,
        dc: dc.clone(),
    };
    let custom_par_inst =
        ParCurveInstrument::from_generic_kernel(0xC057_0001, 0, custom_kernel.clone());

    let r_f64 = custom_par_inst
        .try_par_rate(std::slice::from_ref(&base_curve))
        .unwrap();
    let dfs_d1: Vec<Dual<4>> = base_dfs
        .iter()
        .enumerate()
        .map(|(i, &p)| Dual::variable(p, i))
        .collect();
    let curve_d1 = base_curve.to_ad_curve(&dfs_d1);
    let r_d1 = custom_par_inst
        .try_par_rate(std::slice::from_ref(&curve_d1))
        .unwrap();

    let dfs_d2: Vec<Dual2<4>> = base_dfs
        .iter()
        .enumerate()
        .map(|(i, &p)| Dual2::variable(p, i))
        .collect();
    let curve_d2 = base_curve.to_ad_curve(&dfs_d2);
    let r_d2 = custom_par_inst
        .try_par_rate(std::slice::from_ref(&curve_d2))
        .unwrap();

    let guard = TapeScope::guard_with_hessian();
    let dfs_tv: Vec<TapeVar<f64>> = base_dfs
        .iter()
        .map(|&p| TapeScope::with_active(|t| t.input(p)))
        .collect();
    let curve_tv = base_curve.to_ad_curve(&dfs_tv);
    let nodes_before_err = TapeScope::with_active(|t| t.len());
    let bad_custom = ParCurveInstrument::from_generic_kernel(
        0xC057_0099,
        9,
        CustomForwardZeroCouponRateKernel {
            curve_idx: 9,
            start: m6,
            end: y2,
            dc: dc.clone(),
        },
    );
    assert!(
        bad_custom
            .try_par_rate(std::slice::from_ref(&curve_tv))
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), nodes_before_err);

    let r_tv = custom_par_inst
        .try_par_rate(std::slice::from_ref(&curve_tv))
        .unwrap();
    let mut tape = guard.stop().expect("active hessian tape");
    let (tv_val, tv_grad, tv_hess) = tape.value_grad_and_hessian(&r_tv, &dfs_tv);
    tape.clear();

    assert!((r_d1.val - r_f64).abs() < 1e-14);
    assert!((r_d2.val - r_f64).abs() < 1e-14);
    assert!((tv_val - r_f64).abs() < 1e-14);

    let h = 1e-6;
    let h2 = 1e-4;
    let eval_df = |dfs: &[f64]| -> f64 {
        let c = DiscountCurve::try_new(as_of, base_times.clone(), dfs.to_vec()).unwrap();
        custom_par_inst.try_par_rate(&[c]).unwrap()
    };
    for i in 0..4 {
        let mut up = base_dfs.clone();
        let mut dn = base_dfs.clone();
        up[i] += h;
        dn[i] -= h;
        let fd1 = (eval_df(&up) - eval_df(&dn)) / (2.0 * h);
        assert!((r_d1.d[i] - fd1).abs() < 1e-8);
        assert!((r_d2.d1[i] - fd1).abs() < 1e-8);
        assert!((tv_grad[i] - fd1).abs() < 1e-8);
        for j in 0..4 {
            let fd2 = if i == j {
                let mut u = base_dfs.clone();
                let mut d_ = base_dfs.clone();
                u[i] += h2;
                d_[i] -= h2;
                (eval_df(&u) - 2.0 * r_f64 + eval_df(&d_)) / (h2 * h2)
            } else {
                let mut pp = base_dfs.clone();
                let mut pm = base_dfs.clone();
                let mut mp = base_dfs.clone();
                let mut mm = base_dfs.clone();
                pp[i] += h2;
                pp[j] += h2;
                pm[i] += h2;
                pm[j] -= h2;
                mp[i] -= h2;
                mp[j] += h2;
                mm[i] -= h2;
                mm[j] -= h2;
                (eval_df(&pp) - eval_df(&pm) - eval_df(&mp) + eval_df(&mm)) / (4.0 * h2 * h2)
            };
            assert!(
                (r_d2.d2[i][j] - fd2).abs() < 1e-6,
                "Dual2 Hessian ({i},{j}): got {}, fd {fd2}",
                r_d2.d2[i][j]
            );
            assert!(
                (tv_hess[i][j] - fd2).abs() < 1e-6,
                "TapeVar Hessian ({i},{j}): got {}, fd {fd2}",
                tv_hess[i][j]
            );
        }
    }

    // 2. Tier-1 Automatic ParStressScenarioConverter::from_snapshot on mixed built-in +
    // custom_from_par_kernel + raw bilinear-NPV MultiCurveInstrument::Custom { tag, builder }!
    let bilinear_pay_dates = vec![y1, y2, y3];
    let bilinear_taus = vec![
        dc.year_fraction(as_of, y1, None, None),
        dc.year_fraction(y1, y2, None, None),
        dc.year_fraction(y2, y3, None, None),
    ];
    let dc_clone = dc.clone();
    let bilinear_builder: CustomMultiCurveHelperBuilder = Arc::new(move |quote| {
        if !quote.is_finite() {
            return Err("non-finite bilinear swap quote".into());
        }
        Ok(Arc::new(BilinearSwapNpvCustomHelper {
            curve_idx: 0,
            end: y3,
            pay_dates: bilinear_pay_dates.clone(),
            taus: bilinear_taus.clone(),
            dc: dc_clone.clone(),
            quote,
        }))
    });

    let custom_group = MultiCurveGroupSpec::new("CUSTOM_USD", 1)
        .with_instrument(
            MultiCurveInstrument::Deposit {
                curve_idx: 0,
                start: as_of,
                end: m6,
                day_counter: dc.clone(),
            },
            0.0340,
        )
        .with_instrument(
            MultiCurveInstrument::custom_from_par_kernel(
                1001,
                0,
                y1,
                dc.clone(),
                CustomForwardZeroCouponRateKernel {
                    curve_idx: 0,
                    start: m6,
                    end: y1,
                    dc: dc.clone(),
                },
            ),
            0.0365,
        )
        .with_instrument(
            MultiCurveInstrument::custom_from_par_kernel(
                1002,
                0,
                y2,
                dc.clone(),
                CustomForwardZeroCouponRateKernel {
                    curve_idx: 0,
                    start: as_of,
                    end: y2,
                    dc: dc.clone(),
                },
            ),
            0.0395,
        )
        .with_instrument(
            // Unmodified raw struct-literal constructor (100% backward compatible)!
            MultiCurveInstrument::Custom {
                tag: 1003,
                builder: bilinear_builder,
            },
            0.0410,
        )
        .with_options(tight_opts());

    let snap = MultiCurveMarketSnapshot {
        ref_date: as_of,
        curve_groups: vec![custom_group],
        fx_spots: vec![],
        ir_lgm_alphas: vec![0.01],
        ir_lgm_reversions: vec![0.03],
        fx_vols: vec![],
        correlations: vec![],
        eq_spots: vec![],
        eq_vols: vec![],
    };
    let conv = ParStressScenarioConverter::from_snapshot(
        snap.clone(),
        vec![],
        ParStressConversionConfig::default(),
    )
    .expect("ParStressScenarioConverter must support MultiCurveInstrument::Custom");

    // Verify base par rates round-trip to original market quotes and Jacobian matches central FD.
    let ir_conv = conv.ir_converter(0).unwrap();
    for (&base_par, &mkt_q) in ir_conv
        .base_par_rates()
        .iter()
        .zip(&snap.curve_groups[0].quotes)
    {
        assert!((base_par - mkt_q).abs() < 1e-12);
    }

    // Verify Parallel (+100bp), Steepener (-25bp/+125bp), and Butterfly exact re-bootstrap & Taylor P&L.
    let mut dag = MultiCurvePortfolioDag::new();
    let trade = MultiCurveTrade::MultiCurveIrsSwap {
        id: 701,
        curve_group: 0,
        disc_curve_idx: 0,
        proj_curve_idx: 0,
        fx_index: None,
        notional: 5_000_000.0,
        fixed_rate: 0.0390,
        start: as_of,
        end: y3,
        fixed_frequency: Frequency::Annual,
        float_frequency: Frequency::Semiannual,
        fixed_dc: dc.clone(),
        float_dc: dc.clone(),
        curve_dc: dc.clone(),
        swap_type: SwapType::Payer,
    };
    let scenarios = [
        ParStressScenarioSpec::new("custom_par_100bp").with_ir_parallel(0, 0.0100),
        ParStressScenarioSpec::new("custom_steepener").with_ir_shock(
            0,
            ParCurveStressEntry::absolute(ParCurveShock::Steepener {
                short_shift: -0.0025,
                long_shift: 0.0125,
            }),
        ),
        ParStressScenarioSpec::new("custom_butterfly").with_ir_shock(
            0,
            ParCurveStressEntry::absolute(ParCurveShock::Butterfly {
                wing_shift: -0.0030,
                belly_shift: 0.0070,
                belly_years: 1.5,
            }),
        ),
    ];
    for sc in &scenarios {
        let rep = conv
            .evaluate_stress_pnl(&mut dag, std::slice::from_ref(&trade), sc)
            .unwrap();
        let ir = &rep.conversion.ir_conversions[&0];
        assert!(
            ir.exact_max_par_error < 1e-12,
            "{}: exact_max_par_error = {:e}",
            sc.name,
            ir.exact_max_par_error
        );
        let delta_err = (rep.exact_reval_pnl - rep.par_delta_pnl).abs();
        assert!(
            rep.exact_vs_taylor_error.abs() < 0.1 * delta_err + 1e-6,
            "{}: Taylor error {} should beat Delta error {delta_err}",
            sc.name,
            rep.exact_vs_taylor_error.abs()
        );
    }

    // Roundtrip: feeding base_zero_snapshot (which consists 100% of ZeroRatePillarHelper Custom
    // instruments!) back into ParStressScenarioConverter yields exact identity Jacobian J = I.
    let zero_conv = ParStressScenarioConverter::from_snapshot(
        conv.base_zero_snapshot().clone(),
        vec![],
        ParStressConversionConfig::default(),
    )
    .expect("zero-rate Custom snapshot roundtrip must succeed");
    let j_zero = zero_conv.ir_converter(0).unwrap().jacobian();
    for r in 0..4 {
        for c in 0..4 {
            let target = if r == c { 1.0 } else { 0.0 };
            assert!(
                (j_zero[(r, c)] - target).abs() < 1e-12,
                "zero-rate Custom roundtrip J[{r},{c}] = {} vs {target}",
                j_zero[(r, c)]
            );
        }
    }

    // 3. Tier-2 Explicit CustomParStressDescriptor with price-quoted custom helper:
    // quote = 100 * (1 - par_rate) via quote_scale = -100.0, quote_offset = 100.0.
    let fut_kernel = CustomForwardZeroCouponRateKernel {
        curve_idx: 0,
        start: m6,
        end: y1,
        dc: dc.clone(),
    };
    let price_group = MultiCurveGroupSpec::new("CUSTOM_PRICE_QUOTED", 1)
        .with_instrument(
            MultiCurveInstrument::Deposit {
                curve_idx: 0,
                start: as_of,
                end: m6,
                day_counter: dc.clone(),
            },
            0.0350,
        )
        .with_instrument(
            MultiCurveInstrument::custom_from_par_kernel_with_quote_transform(
                2001,
                0,
                y1,
                dc.clone(),
                fut_kernel.clone(),
                -100.0,
                100.0,
            ),
            96.20, // implies 3.80% par forward rate
        )
        .with_instrument(
            MultiCurveInstrument::OisSwap {
                curve_idx: 0,
                start: as_of,
                end: y2,
                frequency: Frequency::Annual,
                day_counter: dc.clone(),
            },
            0.0400,
        )
        .with_options(tight_opts());
    let price_snap = MultiCurveMarketSnapshot {
        ref_date: as_of,
        curve_groups: vec![price_group],
        fx_spots: vec![],
        ir_lgm_alphas: vec![0.01],
        ir_lgm_reversions: vec![0.03],
        fx_vols: vec![],
        correlations: vec![],
        eq_spots: vec![],
        eq_vols: vec![],
    };
    let mut descs = BTreeMap::new();
    descs.insert(
        2001,
        CustomParStressDescriptor::from_kernel(0, y1, dc.clone(), fut_kernel.clone())
            .with_linear_quote_transform(-100.0, 100.0),
    );
    let price_conv = ParStressScenarioConverter::from_snapshot_with_custom_descriptors(
        price_snap,
        vec![],
        descs,
        ParStressConversionConfig::default(),
    )
    .expect("explicit CustomParStressDescriptor converter must succeed");
    assert!((price_conv.ir_converter(0).unwrap().base_par_rates()[1] - 0.0380).abs() < 1e-12);
    assert!((price_conv.par_base_snapshot().curve_groups[0].quotes[1] - 96.20).abs() < 1e-10);

    let price_rep = price_conv
        .evaluate_stress_pnl(
            &mut dag,
            &[MultiCurveTrade::MultiCurveIrsSwap {
                id: 702,
                curve_group: 0,
                disc_curve_idx: 0,
                proj_curve_idx: 0,
                fx_index: None,
                notional: 5_000_000.0,
                fixed_rate: 0.0385,
                start: as_of,
                end: y2,
                fixed_frequency: Frequency::Annual,
                float_frequency: Frequency::Semiannual,
                fixed_dc: dc.clone(),
                float_dc: dc.clone(),
                curve_dc: dc,
                swap_type: SwapType::Payer,
            }],
            &ParStressScenarioSpec::new("custom_price_1bp").with_ir_parallel(0, 1e-4),
        )
        .unwrap();
    assert!(price_rep.conversion.ir_conversions[&0].exact_max_par_error < 1e-12);
    assert!(
        price_rep.taylor_vs_exact_rel_diff.unwrap() < 1e-4,
        "price-quoted custom descriptor 1bp Taylor rel diff = {:?}",
        price_rep.taylor_vs_exact_rel_diff
    );
    // +100 bp shock on custom price-quoted pillar drives implied par rate to 4.80% (price 95.20).
    let up_100 = price_conv
        .convert_scenario(&ParStressScenarioSpec::new("p100").with_ir_parallel(0, 0.0100))
        .unwrap();
    let implied_after = fut_kernel
        .eval_par_rate(&up_100.exact.ir_curves[&0])
        .unwrap();
    assert!((implied_after - 0.0480).abs() < 1e-12);
    assert!((100.0 * (1.0 - implied_after) - 95.20).abs() < 1e-10);
}

#[test]
fn custom_quote_transform_preserves_par_rates_and_shocks_in_from_snapshot() {
    let as_of = d(2026, 3, 2);
    let m6 = as_of.add_period(Period::Months(6), false);
    let y1 = as_of.add_period(Period::Years(1), false);
    let y2 = as_of.add_period(Period::Years(2), false);
    let dc = DayCounter::Act365Fixed;

    let fut_kernel = CustomForwardZeroCouponRateKernel {
        curve_idx: 0,
        start: m6,
        end: y1,
        dc: dc.clone(),
    };
    let custom_fut_inst = MultiCurveInstrument::custom_from_par_kernel_with_quote_transform(
        2001,
        0,
        y1,
        dc.clone(),
        fut_kernel.clone(),
        -100.0,
        100.0,
    );
    assert_eq!(custom_fut_inst.quote_transform(), (-100.0, 100.0));

    let build_snap = |mid_inst: MultiCurveInstrument| MultiCurveMarketSnapshot {
        ref_date: as_of,
        curve_groups: vec![
            MultiCurveGroupSpec::new("PRICE_QUOTED_AUTO", 1)
                .with_instrument(
                    MultiCurveInstrument::Deposit {
                        curve_idx: 0,
                        start: as_of,
                        end: m6,
                        day_counter: dc.clone(),
                    },
                    0.0350,
                )
                .with_instrument(mid_inst, 96.20)
                .with_instrument(
                    MultiCurveInstrument::OisSwap {
                        curve_idx: 0,
                        start: as_of,
                        end: y2,
                        frequency: Frequency::Annual,
                        day_counter: dc.clone(),
                    },
                    0.0400,
                )
                .with_options(tight_opts()),
        ],
        fx_spots: vec![],
        ir_lgm_alphas: vec![0.01],
        ir_lgm_reversions: vec![0.03],
        fx_vols: vec![],
        correlations: vec![],
        eq_spots: vec![],
        eq_vols: vec![],
    };

    // Also build a raw helper wrapped with `custom_with_quote_transform` so the automatic
    // HelperParRateEvaluator IFT path is tested directly with non-identity (-100, 100) transform.
    struct RawPriceQuotedFwdHelper {
        kernel: CustomForwardZeroCouponRateKernel,
        end: Date,
        dc: DayCounter,
        quote: f64,
    }
    impl RawPriceQuotedFwdHelper {
        fn eval_res<T: Real>(&self, curves: &[DiscountCurve<T>], q: T) -> T {
            match self.kernel.eval_par_rate(curves) {
                Ok(par) => T::from_f64(100.0) - par * 100.0 - q,
                Err(_) => T::from_f64(f64::NAN),
            }
        }
    }
    impl MultiCurveHelper for RawPriceQuotedFwdHelper {
        fn curve_index(&self) -> usize {
            0
        }
        fn pillar_time(&self, reference_date: Date) -> f64 {
            self.dc.year_fraction(reference_date, self.end, None, None)
        }
        fn quote_value(&self) -> f64 {
            self.quote
        }
        fn residual_curves(&self, curves: &[DiscountCurve<f64>]) -> f64 {
            self.eval_res(curves, self.quote)
        }
        fn residual_curves_dual(&self, curves: &[DiscountCurve<Dual<1>>]) -> Dual<1> {
            self.eval_res(curves, Dual::from_value(self.quote))
        }
        fn residual_curves_jet2(
            &self,
            curves: &[DiscountCurve<Dual2<2>>],
            quote: Dual2<2>,
        ) -> Option<Dual2<2>> {
            Some(self.eval_res(curves, quote))
        }
        fn boxed_multicurve_jet2(&self) -> Option<MultiCurveJet2Evaluator> {
            let k = self.kernel.clone();
            Some(Arc::new(move |curves, q| match k.eval_par_rate(curves) {
                Ok(par) => Dual2::from_f64(100.0) - par * 100.0 - q,
                Err(_) => Dual2::from_f64(f64::NAN),
            }))
        }
    }
    let fk_raw = fut_kernel.clone();
    let dc_raw = dc.clone();
    let raw_builder: CustomMultiCurveHelperBuilder = Arc::new(move |quote| {
        if !quote.is_finite() {
            return Err("non-finite quote".into());
        }
        Ok(Arc::new(RawPriceQuotedFwdHelper {
            kernel: fk_raw.clone(),
            end: y1,
            dc: dc_raw.clone(),
            quote,
        }))
    });
    let raw_price_inst =
        MultiCurveInstrument::custom_with_quote_transform(2002, raw_builder, -100.0, 100.0);
    assert_eq!(raw_price_inst.quote_transform(), (-100.0, 100.0));

    let trade = MultiCurveTrade::MultiCurveIrsSwap {
        id: 705,
        curve_group: 0,
        disc_curve_idx: 0,
        proj_curve_idx: 0,
        fx_index: None,
        notional: 5_000_000.0,
        fixed_rate: 0.0385,
        start: as_of,
        end: y2,
        fixed_frequency: Frequency::Annual,
        float_frequency: Frequency::Semiannual,
        fixed_dc: dc.clone(),
        float_dc: dc.clone(),
        curve_dc: dc.clone(),
        swap_type: SwapType::Payer,
    };

    // Reference explicit descriptor converter for exact parity check.
    let mut descs = BTreeMap::new();
    descs.insert(
        2001,
        CustomParStressDescriptor::from_kernel(0, y1, dc.clone(), fut_kernel.clone())
            .with_linear_quote_transform(-100.0, 100.0),
    );
    let ref_conv = ParStressScenarioConverter::from_snapshot_with_custom_descriptors(
        build_snap(custom_fut_inst.clone()),
        vec![],
        descs,
        ParStressConversionConfig::default(),
    )
    .unwrap();
    let mut dag = MultiCurvePortfolioDag::new();
    let ref_pnl_100 = ref_conv
        .evaluate_stress_pnl(
            &mut dag,
            std::slice::from_ref(&trade),
            &ParStressScenarioSpec::new("ref_p100").with_ir_parallel(0, 0.0100),
        )
        .unwrap();

    for (label, inst) in [
        (
            "custom_from_par_kernel_with_quote_transform",
            custom_fut_inst,
        ),
        ("custom_with_quote_transform", raw_price_inst),
    ] {
        // Automatic Tier-1 conversion via `from_snapshot` (no explicit CustomParStressDescriptor).
        let conv = ParStressScenarioConverter::from_snapshot(
            build_snap(inst),
            vec![],
            ParStressConversionConfig::default(),
        )
        .unwrap_or_else(|e| panic!("{label}: from_snapshot failed: {e}"));

        let base_pars = conv.ir_converter(0).unwrap().base_par_rates();
        assert!((base_pars[0] - 0.0350).abs() < 1e-12, "{label}: base[0]");
        assert!(
            (base_pars[1] - 0.0380).abs() < 1e-12,
            "{label}: expected base_par_rates[1]=0.038, got {}",
            base_pars[1]
        );
        assert!((base_pars[2] - 0.0400).abs() < 1e-12, "{label}: base[2]");
        assert!(
            (conv.par_base_snapshot().curve_groups[0].quotes[1] - 96.20).abs() < 1e-10,
            "{label}: par_base_snapshot quote must round-trip to 96.20"
        );

        // +100 bp parallel shock -> 0.0380 moves to 0.0480 (futures price 95.20).
        let up_100 = conv
            .evaluate_stress_pnl(
                &mut dag,
                std::slice::from_ref(&trade),
                &ParStressScenarioSpec::new("p100").with_ir_parallel(0, 0.0100),
            )
            .unwrap();
        let implied_100 = fut_kernel
            .eval_par_rate(&up_100.conversion.exact.ir_curves[&0])
            .unwrap();
        assert!(
            (implied_100 - 0.0480).abs() < 1e-12,
            "{label}: +100bp implied par rate got {implied_100}, expected 0.0480"
        );
        assert!(up_100.conversion.ir_conversions[&0].exact_max_par_error < 1e-12);
        assert!(
            (up_100.exact_reval_pnl - ref_pnl_100.exact_reval_pnl).abs() < 1e-8,
            "{label}: exact PnL must match explicit descriptor"
        );
        assert!(
            (up_100.par_taylor_pnl - ref_pnl_100.par_taylor_pnl).abs() < 1e-8,
            "{label}: Taylor PnL must match explicit descriptor"
        );

        // +20% relative shock -> 0.0380 * 1.20 = 0.0456 (futures price 95.44).
        let rel_20 = conv
            .evaluate_stress_pnl(
                &mut dag,
                std::slice::from_ref(&trade),
                &ParStressScenarioSpec::new("rel20").with_ir_shock(
                    0,
                    ParCurveStressEntry::relative(ParCurveShock::Parallel(0.20)),
                ),
            )
            .unwrap();
        let implied_rel = fut_kernel
            .eval_par_rate(&rel_20.conversion.exact.ir_curves[&0])
            .unwrap();
        assert!(
            (implied_rel - 0.0456).abs() < 1e-12,
            "{label}: +20% relative implied par rate got {implied_rel}, expected 0.0456"
        );
        assert!(rel_20.conversion.ir_conversions[&0].exact_max_par_error < 1e-12);
        let delta_err = (rel_20.exact_reval_pnl - rel_20.par_delta_pnl).abs();
        assert!(
            rel_20.exact_vs_taylor_error.abs() < 0.1 * delta_err + 1e-6,
            "{label}: +20% relative Taylor error {} must beat Delta error {delta_err}",
            rel_20.exact_vs_taylor_error.abs()
        );
    }
}

#[test]
fn ewma_vol_scaled_returns_calm_window_and_scale_homogeneity() {
    // 1. Long calm zero window (m = 1100, lambda = 0.5) between nonzero returns:
    // variance space would underflow to 0 before the trailing spike, while scale-normalized
    // volatility space remains finite and returns Ok in f64, Dual, and TapeVar.
    let m = 1100;
    let mut calm_rets = vec![0.0_f64; m];
    calm_rets[0] = 0.01;
    calm_rets[m - 1] = 0.01;
    let (calm_s, calm_cur) = try_ewma_vol_scaled_returns(&calm_rets, 0.5)
        .expect("calm window followed by nonzero return must succeed");
    assert!((calm_cur - 0.01 * 0.5_f64.sqrt()).abs() < 1e-15);
    assert!(calm_s.iter().all(|v| v.is_finite()));
    assert!(calm_s[1..m - 1].iter().all(|&v| v == 0.0));
    assert!(calm_s[0] > 0.0 && calm_s[m - 1] > 0.0);

    let mut calm_dual: Vec<Dual<1>> = calm_rets.iter().map(|&x| Dual::from_f64(x)).collect();
    calm_dual[0] = Dual::variable(0.01, 0);
    let (calm_sd, calm_cur_d) =
        try_ewma_vol_scaled_returns(&calm_dual, 0.5).expect("calm window Dual must succeed");
    assert!(calm_cur_d.all_lanes_finite());
    assert!(calm_sd.iter().all(|v| v.all_lanes_finite()));

    // Ultra-long calm window ending in zeros cleanly returns all-zero scaled returns and cur=0.
    let mut ultra_calm_zero_tail = vec![0.0_f64; 2500];
    ultra_calm_zero_tail[0] = 0.01;
    let (uz_s, uz_c) = try_ewma_vol_scaled_returns(&ultra_calm_zero_tail, 0.5).unwrap();
    assert_eq!(uz_c, 0.0);
    assert!(uz_s.iter().all(|&v| v == 0.0));

    // Genuine IEEE-754 overflow after an extreme 2500-step zero window with lambda = 0.5 returns
    // Err and rolls back the ArenaTape cleanly without leaking nodes.
    let guard_err = TapeScope::guard();
    let mut ultra_calm_tv: Vec<TapeVar<f64>> = (0..2500)
        .map(|i| {
            let v = if i == 0 || i == 2499 { 0.01 } else { 0.0 };
            TapeScope::with_active(|t| t.input(v))
        })
        .collect();
    let nodes_before = TapeScope::with_active(|t| t.len());
    let err_res = try_ewma_vol_scaled_returns(&ultra_calm_tv, 0.5);
    assert!(matches!(err_res, Err(ScenarioStressError::InvalidInput(_))));
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        nodes_before,
        "try_ewma_vol_scaled_returns must roll back tape on Err"
    );
    ultra_calm_tv.clear();
    if let Some(mut tape) = guard_err.stop() {
        tape.clear();
    }

    // 2. Exact degree-1 scale homogeneity f(c * r) = c * f(r) and scale-invariant AD derivatives
    // across c in {1.0, 1e-100, 1e-200, 1e100, 1e200} in f64, Dual<1>, and TapeVar<f64>.
    let lambda = 0.94;
    let unit_d = [
        Dual::<1>::variable(1.0, 0),
        Dual::from_f64(2.0),
        Dual::from_f64(-1.0),
    ];
    let (ref_s, ref_cur) = try_ewma_vol_scaled_returns(&unit_d, lambda).unwrap();
    assert!(
        (ref_s[0].d[0] - 0.998236).abs() < 1e-5,
        "expected reference derivative ~0.998236, got {}",
        ref_s[0].d[0]
    );

    for &c in &[1.0_f64, 1e-100, 1e-200, 1e100, 1e200] {
        let rd = [
            Dual::<1>::variable(c, 0),
            Dual::from_f64(2.0 * c),
            Dual::from_f64(-c),
        ];
        let (sd, cur_d) = try_ewma_vol_scaled_returns(&rd, lambda)
            .unwrap_or_else(|e| panic!("scale {c:e} Dual failed: {e}"));
        assert!(cur_d.all_lanes_finite());
        assert!(sd.iter().all(|v| v.all_lanes_finite()));
        for t in 0..3 {
            assert!(
                (sd[t].val / c - ref_s[t].val).abs() < 1e-14,
                "scale {c:e} primal scaled[{t}] drift"
            );
            assert!(
                (sd[t].d[0] - ref_s[t].d[0]).abs() < 1e-12,
                "scale {c:e} Dual d(scaled[{t}])/dr0={} vs ref={}",
                sd[t].d[0],
                ref_s[t].d[0]
            );
        }
        assert!((cur_d.val / c - ref_cur.val).abs() < 1e-14);
        assert!((cur_d.d[0] - ref_cur.d[0]).abs() < 1e-12);

        let guard = TapeScope::guard();
        let tv = [
            TapeScope::with_active(|t| t.input(c)),
            TapeScope::with_active(|t| t.input(2.0 * c)),
            TapeScope::with_active(|t| t.input(-c)),
        ];
        let (st, cur_t) = try_ewma_vol_scaled_returns(&tv, lambda)
            .unwrap_or_else(|e| panic!("scale {c:e} TapeVar failed: {e}"));
        assert!((st[0].val() / c - ref_s[0].val).abs() < 1e-14);
        assert!((cur_t.val() / c - ref_cur.val).abs() < 1e-14);
        let grad_s0 = TapeScope::gradient_from(st[0]);
        assert!(
            (grad_s0.gradient(tv[0]) - ref_s[0].d[0]).abs() < 1e-12,
            "scale {c:e} TapeVar d(scaled[0])/dr0={} vs ref={}",
            grad_s0.gradient(tv[0]),
            ref_s[0].d[0]
        );
        if let Some(mut tape) = guard.stop() {
            tape.clear();
        }
    }
}

#[test]
fn ewma_calm_window_tapevar_speed_subnormal_dual_extreme_dual2_and_burnin_slice() {
    // 1. m = 1100, lambda = 0.5 calm window in 1st-order TapeVar (must complete in milliseconds!)
    // and Dual2 (r[0] and r[1099] active on spike window; r[1050] active on zero-tail & m=650).
    let m = 1100;
    let mut calm_rets = vec![0.0_f64; m];
    calm_rets[0] = 0.01;
    calm_rets[m - 1] = 0.01;

    let t0 = std::time::Instant::now();
    let guard = TapeScope::guard();
    let calm_tv: Vec<TapeVar<f64>> = calm_rets
        .iter()
        .map(|&x| TapeScope::with_active(|t| t.input(x)))
        .collect();
    let (calm_s_tv, calm_cur_tv) = try_ewma_vol_scaled_returns(&calm_tv, 0.5)
        .expect("m=1100 TapeVar must succeed without WideVal hang");
    let grad_cur = TapeScope::gradient_from(calm_cur_tv);
    let grad_last = TapeScope::gradient_from(calm_s_tv[m - 1]);
    let elapsed = t0.elapsed();
    assert!(
        elapsed.as_secs_f64() < 1.0,
        "m=1100 1st-order TapeVar took {elapsed:?}, expected milliseconds"
    );
    assert!((grad_cur.gradient(calm_tv[m - 1]) - 0.5_f64.sqrt()).abs() < 1e-12);
    assert!(grad_cur.gradient(calm_tv[1050]).abs() < 1e-15);

    let mut calm_d2_0: Vec<Dual2<1>> = calm_rets.iter().map(|&x| Dual2::from_f64(x)).collect();
    calm_d2_0[0] = Dual2::variable(0.01, 0);
    let (s_d2_0, cur_d2_0) =
        try_ewma_vol_scaled_returns(&calm_d2_0, 0.5).expect("m=1100 Dual2 r[0] must succeed");
    assert!(cur_d2_0.all_lanes_finite());
    assert!(s_d2_0.iter().all(|v| v.all_lanes_finite()));
    assert!(
        (grad_last.gradient(calm_tv[0]) - s_d2_0[m - 1].d1[0]).abs()
            < 1e-10 * s_d2_0[m - 1].d1[0].abs()
    );
    // Exact analytical 2nd derivative: scaled[1099] = C / r[0] => d2/dr0^2 = 2 * scaled[1099] / r0^2.
    let expected_d2_last_r0 = 2.0 * s_d2_0[m - 1].val / (0.01 * 0.01);
    assert!(
        (s_d2_0[m - 1].d2[0][0] - expected_d2_last_r0).abs() < 1e-10 * expected_d2_last_r0.abs()
    );

    let mut calm_d2_end: Vec<Dual2<1>> = calm_rets.iter().map(|&x| Dual2::from_f64(x)).collect();
    calm_d2_end[m - 1] = Dual2::variable(0.01, 0);
    let (s_d2_end, cur_d2_end) =
        try_ewma_vol_scaled_returns(&calm_d2_end, 0.5).expect("m=1100 Dual2 r[1099] must succeed");
    assert!(cur_d2_end.all_lanes_finite());
    assert!(s_d2_end.iter().all(|v| v.all_lanes_finite()));
    assert!(
        (grad_last.gradient(calm_tv[m - 1]) - s_d2_end[m - 1].d1[0]).abs()
            < 1e-10 * s_d2_end[m - 1].d1[0].abs()
    );

    // Active r[1050] = 0.0 in Dual2 on m=1100 zero-tail (no overflow in hypot_ad).
    let mut zero_tail_d2: Vec<Dual2<1>> = vec![Dual2::zero(); m];
    zero_tail_d2[0] = Dual2::from_f64(0.01);
    zero_tail_d2[1050] = Dual2::variable(0.0, 0);
    let (zt_s, zt_cur) = try_ewma_vol_scaled_returns(&zero_tail_d2, 0.5)
        .expect("m=1100 zero-tail Dual2 active r[1050] must succeed");
    assert!(zt_cur.all_lanes_finite() && zt_s.iter().all(|v| v.all_lanes_finite()));
    assert!(zt_cur.d2[0][0] > 0.0 && zt_cur.d2[0][0].is_finite());

    // Active calm zero step r[600] on m=650 spike window where true d2(scaled[649]) < f64::MAX.
    let mut calm650: Vec<Dual2<1>> = vec![Dual2::zero(); 650];
    calm650[0] = Dual2::from_f64(0.01);
    calm650[600] = Dual2::variable(0.0, 0);
    calm650[649] = Dual2::from_f64(0.01);
    let (s650, cur650) = try_ewma_vol_scaled_returns(&calm650, 0.5)
        .expect("m=650 spike window Dual2 active r[600] must succeed");
    assert!(cur650.all_lanes_finite() && s650.iter().all(|v| v.all_lanes_finite()));
    let expected_cur650_d2 = 0.5_f64.powi(49) / (2.0 * 0.01 * 0.5_f64.sqrt());
    assert!(
        (cur650.d2[0][0] - expected_cur650_d2).abs() < 1e-12 * expected_cur650_d2,
        "cur650.d2={} vs exact={expected_cur650_d2}",
        cur650.d2[0][0]
    );
    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }

    // 2. Subnormal calm tail m = 2135..=2142 in Dual<1> with active zero r[m-2].
    for len in 2135..=2142 {
        let mut r_f64 = vec![0.0_f64; len];
        r_f64[0] = 0.01;
        let (sf, cf) = try_ewma_vol_scaled_returns(&r_f64, 0.5).unwrap();

        let mut r_d: Vec<Dual<1>> = r_f64.iter().map(|&x| Dual::from_f64(x)).collect();
        r_d[len - 2] = Dual::variable(0.0, 0);
        let (sd, cd) = try_ewma_vol_scaled_returns(&r_d, 0.5)
            .unwrap_or_else(|e| panic!("subnormal calm tail m={len} Dual<1> failed: {e}"));
        assert!(cd.all_lanes_finite() && sd.iter().all(|v| v.all_lanes_finite()));
        assert_eq!(cd.val, cf, "m={len} Dual primal mismatch vs f64");
        assert_eq!(sd[0].val, sf[0]);
    }

    // 3. Dual2 exact Hessian homogeneity across c in {1.0, 1e-200, 1e200} on [1, -0.5, 2, 0, -1.2]*c.
    let base_r = [1.0, -0.5, 2.0, 0.0, -1.2];
    let lambda = 0.94;
    let build_d2 = |c: f64| -> Vec<Dual2<2>> {
        let mut v: Vec<Dual2<2>> = base_r.iter().map(|&x| Dual2::from_f64(x * c)).collect();
        v[0] = Dual2::variable(base_r[0] * c, 0);
        v[3] = Dual2::variable(base_r[3] * c, 1);
        v
    };
    let (ref_s, ref_cur) = try_ewma_vol_scaled_returns(&build_d2(1.0), lambda).unwrap();
    let ref_obj = ref_s[0] + ref_s[3] * 0.7;

    // Cross-check c = 1.0 Dual2 Hessian against central finite differences.
    let eval_unit = |x0: f64, x3: f64| -> (f64, f64) {
        let mut r = base_r;
        r[0] = x0;
        r[3] = x3;
        let (s, c) = try_ewma_vol_scaled_returns(&r, lambda).unwrap();
        (c, s[0] + 0.7 * s[3])
    };
    let h = 1e-4;
    let (c0, o0) = eval_unit(base_r[0], base_r[3]);
    let (cp0, op0) = eval_unit(base_r[0] + h, base_r[3]);
    let (cm0, om0) = eval_unit(base_r[0] - h, base_r[3]);
    let (cp3, op3) = eval_unit(base_r[0], base_r[3] + h);
    let (cm3, om3) = eval_unit(base_r[0], base_r[3] - h);
    let (cpp, opp) = eval_unit(base_r[0] + h, base_r[3] + h);
    let (cpm, opm) = eval_unit(base_r[0] + h, base_r[3] - h);
    let (cmp, omp) = eval_unit(base_r[0] - h, base_r[3] + h);
    let (cmm, omm) = eval_unit(base_r[0] - h, base_r[3] - h);
    let fd_cur_h = [
        [
            (cp0 - 2.0 * c0 + cm0) / (h * h),
            (cpp - cpm - cmp + cmm) / (4.0 * h * h),
        ],
        [
            (cpp - cpm - cmp + cmm) / (4.0 * h * h),
            (cp3 - 2.0 * c0 + cm3) / (h * h),
        ],
    ];
    let fd_obj_h = [
        [
            (op0 - 2.0 * o0 + om0) / (h * h),
            (opp - opm - omp + omm) / (4.0 * h * h),
        ],
        [
            (opp - opm - omp + omm) / (4.0 * h * h),
            (op3 - 2.0 * o0 + om3) / (h * h),
        ],
    ];
    for a in 0..2 {
        for b in 0..2 {
            assert!(
                (ref_cur.d2[a][b] - fd_cur_h[a][b]).abs() < 1e-6,
                "cur.d2[{a}][{b}]={} vs fd={}",
                ref_cur.d2[a][b],
                fd_cur_h[a][b]
            );
            assert!(
                (ref_obj.d2[a][b] - fd_obj_h[a][b]).abs() < 1e-6,
                "obj.d2[{a}][{b}]={} vs fd={}",
                ref_obj.d2[a][b],
                fd_obj_h[a][b]
            );
        }
    }

    for &c in &[1e-200_f64, 1e-100, 1e100, 1e200] {
        let (sc, cur_c) = try_ewma_vol_scaled_returns(&build_d2(c), lambda)
            .unwrap_or_else(|e| panic!("Dual2 scale {c:e} failed: {e}"));
        let obj_c = sc[0] + sc[3] * 0.7;
        assert!(cur_c.all_lanes_finite() && obj_c.all_lanes_finite());
        assert!((cur_c.val / c - ref_cur.val).abs() < 1e-14);
        assert!((obj_c.val / c - ref_obj.val).abs() < 1e-14);
        for a in 0..2 {
            assert!((cur_c.d1[a] - ref_cur.d1[a]).abs() < 1e-12);
            assert!((obj_c.d1[a] - ref_obj.d1[a]).abs() < 1e-12);
            for b in 0..2 {
                assert!(
                    (c * cur_c.d2[a][b] - ref_cur.d2[a][b]).abs() < 1e-11,
                    "scale {c:e} c*cur.d2[{a}][{b}]={} vs ref={}",
                    c * cur_c.d2[a][b],
                    ref_cur.d2[a][b]
                );
                assert!(
                    (c * obj_c.d2[a][b] - ref_obj.d2[a][b]).abs() < 1e-11,
                    "scale {c:e} c*obj.d2[{a}][{b}]={} vs ref={}",
                    c * obj_c.d2[a][b],
                    ref_obj.d2[a][b]
                );
            }
        }

        // Also check 2nd-order TapeVar Hessian at extreme scales.
        let h_guard = TapeScope::guard_with_hessian();
        let tv_in: Vec<TapeVar<f64>> = base_r
            .iter()
            .map(|&x| TapeScope::with_active(|t| t.input(x * c)))
            .collect();
        let (st, ct) = try_ewma_vol_scaled_returns(&tv_in, lambda).unwrap();
        let ot = st[0] + st[3] * 0.7;
        let mut tape = h_guard.stop().expect("active hessian tape");
        let (_, _, hc) = tape.value_grad_and_hessian(&ct, &[tv_in[0], tv_in[3]]);
        let (_, _, ho) = tape.value_grad_and_hessian(&ot, &[tv_in[0], tv_in[3]]);
        tape.clear();
        for a in 0..2 {
            for b in 0..2 {
                assert!((c * hc[a][b] - ref_cur.d2[a][b]).abs() < 1e-11);
                assert!((c * ho[a][b] - ref_obj.d2[a][b]).abs() < 1e-11);
            }
        }
    }

    // 4. Burn-in vol0 slice normalization: r = [1e-270, 0..0, 1e-100] and r[0] = 6e-262.
    let mut burn_r = [0.0_f64; 11];
    burn_r[0] = 1e-270;
    burn_r[10] = 1e-100;
    let expected_s0 = (10.0 * (1.0 - lambda)).sqrt() * 1e-100;
    let expected_cur = (1.0 - lambda).sqrt() * 1e-100;
    let (bs, bc) = try_ewma_vol_scaled_returns(&burn_r, lambda).unwrap();
    assert!(
        (bs[0] - expected_s0).abs() < 1e-14 * expected_s0,
        "burn-in scaled[0]={:e} vs exact={expected_s0:e}",
        bs[0]
    );
    assert!((bc - expected_cur).abs() < 1e-14 * expected_cur);

    let mut burn_sub = burn_r;
    burn_sub[0] = 6e-262;
    let (bs_sub, bc_sub) = try_ewma_vol_scaled_returns(&burn_sub, lambda).unwrap();
    assert!((bs_sub[0] - expected_s0).abs() < 1e-14 * expected_s0);
    assert!((bc_sub - expected_cur).abs() < 1e-14 * expected_cur);

    let mut burn_d10: Vec<Dual2<1>> = burn_r.iter().map(|&x| Dual2::from_f64(x)).collect();
    burn_d10[10] = Dual2::variable(burn_r[10], 0);
    let (bsd10, bcd10) = try_ewma_vol_scaled_returns(&burn_d10, lambda).unwrap();
    assert!(bcd10.all_lanes_finite() && bsd10.iter().all(|v| v.all_lanes_finite()));
    assert!((bsd10[0].val - expected_s0).abs() < 1e-14 * expected_s0);
    assert!((bsd10[0].d1[0] - (10.0 * (1.0 - lambda)).sqrt()).abs() < 1e-12);

    // At [1e-160, 0..0, 1e-100], both r[0] and r[10] 1st & 2nd derivatives fit in IEEE-754 f64.
    let mut burn_ad = burn_r;
    burn_ad[0] = 1e-160;
    let mut burn_d2: Vec<Dual2<2>> = burn_ad.iter().map(|&x| Dual2::from_f64(x)).collect();
    burn_d2[0] = Dual2::variable(burn_ad[0], 0);
    burn_d2[10] = Dual2::variable(burn_ad[10], 1);
    let (bsd2, bcd2) = try_ewma_vol_scaled_returns(&burn_d2, lambda).unwrap();
    assert!(bcd2.all_lanes_finite() && bsd2.iter().all(|v| v.all_lanes_finite()));
    assert!((bsd2[0].val - expected_s0).abs() < 1e-14 * expected_s0);
    assert!(bsd2[0].d1[0].abs() < 1e-15);
    assert!((bsd2[0].d1[1] - (10.0 * (1.0 - lambda)).sqrt()).abs() < 1e-12);
}

#[test]
fn bps_npv_custom_helper_par_stress_converges_without_newton_stall() {
    let as_of = d(2026, 3, 2);
    let m6 = as_of.add_period(Period::Months(6), false);
    let y1 = as_of.add_period(Period::Years(1), false);
    let y2 = as_of.add_period(Period::Years(2), false);
    let dc = DayCounter::Act365Fixed;

    // Bps-quoted custom swap helper whose residual is in decimal NPV units:
    // F(D, q) = (1 - P(T)) - (q * 1e-4) * annuity(D), so |dF/dq| ~ 1e-4.
    struct BpsSwapNpvCustomHelper {
        end: Date,
        pay_dates: Vec<Date>,
        taus: Vec<f64>,
        dc: DayCounter,
        quote_bps: f64,
    }
    impl BpsSwapNpvCustomHelper {
        fn eval<T: Real>(&self, curves: &[DiscountCurve<T>], q_bps: T) -> T {
            let Some(c) = curves.first() else {
                return T::from_f64(f64::NAN);
            };
            let mut annuity = T::zero();
            for (&dt, &tau) in self.pay_dates.iter().zip(&self.taus) {
                let t = self.dc.year_fraction(c.reference_date, dt, None, None);
                annuity += c.discount_factor(t) * T::from_f64(tau);
            }
            let t_end = self
                .dc
                .year_fraction(c.reference_date, self.end, None, None);
            (T::one() - c.discount_factor(t_end)) - (q_bps * 1e-4) * annuity
        }
        fn exact_par_rate(&self, curves: &[DiscountCurve<f64>]) -> f64 {
            let c = &curves[0];
            let annuity: f64 = self
                .pay_dates
                .iter()
                .zip(&self.taus)
                .map(|(&dt, &tau)| {
                    let t = self.dc.year_fraction(c.reference_date, dt, None, None);
                    c.discount_factor(t) * tau
                })
                .sum();
            let t_end = self
                .dc
                .year_fraction(c.reference_date, self.end, None, None);
            (1.0 - c.discount_factor(t_end)) / annuity
        }
    }
    impl MultiCurveHelper for BpsSwapNpvCustomHelper {
        fn curve_index(&self) -> usize {
            0
        }
        fn pillar_time(&self, reference_date: Date) -> f64 {
            self.dc.year_fraction(reference_date, self.end, None, None)
        }
        fn quote_value(&self) -> f64 {
            self.quote_bps
        }
        fn residual_curves(&self, curves: &[DiscountCurve<f64>]) -> f64 {
            self.eval(curves, self.quote_bps)
        }
        fn residual_curves_dual(&self, curves: &[DiscountCurve<Dual<1>>]) -> Dual<1> {
            self.eval(curves, Dual::from_value(self.quote_bps))
        }
        fn residual_curves_jet2(
            &self,
            curves: &[DiscountCurve<Dual2<2>>],
            quote: Dual2<2>,
        ) -> Option<Dual2<2>> {
            Some(self.eval(curves, quote))
        }
        fn boxed_multicurve_jet2(&self) -> Option<MultiCurveJet2Evaluator> {
            let end = self.end;
            let pay_dates = self.pay_dates.clone();
            let taus = self.taus.clone();
            let dc = self.dc.clone();
            Some(Arc::new(move |curves, q| {
                let h = BpsSwapNpvCustomHelper {
                    end,
                    pay_dates: pay_dates.clone(),
                    taus: taus.clone(),
                    dc: dc.clone(),
                    quote_bps: q.val,
                };
                h.eval(curves, q)
            }))
        }
    }

    let pay_dates = vec![m6, y1];
    let taus = vec![
        dc.year_fraction(as_of, m6, None, None),
        dc.year_fraction(m6, y1, None, None),
    ];
    let probe_helper = BpsSwapNpvCustomHelper {
        end: y1,
        pay_dates: pay_dates.clone(),
        taus: taus.clone(),
        dc: dc.clone(),
        quote_bps: 380.0,
    };
    let dc_b = dc.clone();
    let builder: CustomMultiCurveHelperBuilder = Arc::new(move |q| {
        if !q.is_finite() {
            return Err("non-finite bps quote".into());
        }
        Ok(Arc::new(BpsSwapNpvCustomHelper {
            end: y1,
            pay_dates: pay_dates.clone(),
            taus: taus.clone(),
            dc: dc_b.clone(),
            quote_bps: q,
        }))
    });

    let snap = MultiCurveMarketSnapshot {
        ref_date: as_of,
        curve_groups: vec![
            MultiCurveGroupSpec::new("BPS_NPV_CUSTOM", 1)
                .with_instrument(
                    MultiCurveInstrument::Deposit {
                        curve_idx: 0,
                        start: as_of,
                        end: m6,
                        day_counter: dc.clone(),
                    },
                    0.0350,
                )
                .with_instrument(
                    MultiCurveInstrument::custom_with_quote_transform(3001, builder, 10_000.0, 0.0),
                    380.0,
                )
                .with_instrument(
                    MultiCurveInstrument::OisSwap {
                        curve_idx: 0,
                        start: as_of,
                        end: y2,
                        frequency: Frequency::Annual,
                        day_counter: dc,
                    },
                    0.0400,
                )
                .with_options(tight_opts()),
        ],
        fx_spots: vec![],
        ir_lgm_alphas: vec![0.01],
        ir_lgm_reversions: vec![0.03],
        fx_vols: vec![],
        correlations: vec![],
        eq_spots: vec![],
        eq_vols: vec![],
    };

    let conv = ParStressScenarioConverter::from_snapshot(
        snap,
        vec![],
        ParStressConversionConfig::default(),
    )
    .expect("from_snapshot must support bps-NPV custom helper");

    let scenarios = [
        ParStressScenarioSpec::new("twist_near_1y").with_ir_shock(
            0,
            ParCurveStressEntry::absolute(ParCurveShock::Twist {
                magnitude: 0.0100,
                pivot_years: 1.0000001,
            }),
        ),
        ParStressScenarioSpec::new("tiny_custom_mid").with_ir_shock(
            0,
            ParCurveStressEntry::absolute(ParCurveShock::Custom(vec![0.01, 5e-10, 0.01])),
        ),
        ParStressScenarioSpec::new("twist_exact_1y").with_ir_shock(
            0,
            ParCurveStressEntry::absolute(ParCurveShock::Twist {
                magnitude: 0.0200,
                pivot_years: 1.0,
            }),
        ),
    ];

    for spec in &scenarios {
        let rep = conv
            .convert_scenario(spec)
            .unwrap_or_else(|e| panic!("{} failed: {e}", spec.name));
        let ir = &rep.ir_conversions[&0];
        assert!(
            ir.exact_max_par_error < 1e-13,
            "{}: reported exact_max_par_error={:e}",
            spec.name,
            ir.exact_max_par_error
        );
        let actual_1y_par = probe_helper.exact_par_rate(&rep.exact.ir_curves[&0]);
        let true_err = (actual_1y_par - ir.target_par_quotes[1]).abs();
        assert!(
            true_err < 1e-13,
            "{}: true 1Y swap par error={true_err:e} (got {actual_1y_par}, target {})",
            spec.name,
            ir.target_par_quotes[1]
        );
    }
}

#[test]
fn small_quote_scale_custom_helper_par_stress_has_no_deadband() {
    let as_of = d(2026, 3, 2);
    let m6 = as_of.add_period(Period::Months(6), false);
    let y1 = as_of.add_period(Period::Years(1), false);
    let y2 = as_of.add_period(Period::Years(2), false);
    let dc = DayCounter::Act365Fixed;

    // Custom swap helper with quote_scale = 1e-4, quote_offset = 0.0 (q = 1e-4 * par_rate),
    // tested under both NPV-scaled and quote-scaled residual formulations.
    struct ScaledSwapCustomHelper {
        end: Date,
        pay_dates: Vec<Date>,
        taus: Vec<f64>,
        dc: DayCounter,
        quote: f64,
        quote_scale: f64,
        quote_residual: bool,
    }
    impl ScaledSwapCustomHelper {
        fn eval<T: Real>(&self, curves: &[DiscountCurve<T>], q: T) -> T {
            let Some(c) = curves.first() else {
                return T::from_f64(f64::NAN);
            };
            let mut annuity = T::zero();
            for (&dt, &tau) in self.pay_dates.iter().zip(&self.taus) {
                let t = self.dc.year_fraction(c.reference_date, dt, None, None);
                annuity += c.discount_factor(t) * T::from_f64(tau);
            }
            let t_end = self
                .dc
                .year_fraction(c.reference_date, self.end, None, None);
            let float_leg = T::one() - c.discount_factor(t_end);
            if self.quote_residual {
                (float_leg / annuity) * self.quote_scale - q
            } else {
                float_leg - (q / self.quote_scale) * annuity
            }
        }
        fn exact_par_rate(&self, curves: &[DiscountCurve<f64>]) -> f64 {
            let c = &curves[0];
            let annuity: f64 = self
                .pay_dates
                .iter()
                .zip(&self.taus)
                .map(|(&dt, &tau)| {
                    let t = self.dc.year_fraction(c.reference_date, dt, None, None);
                    c.discount_factor(t) * tau
                })
                .sum();
            let t_end = self
                .dc
                .year_fraction(c.reference_date, self.end, None, None);
            (1.0 - c.discount_factor(t_end)) / annuity
        }
    }
    impl MultiCurveHelper for ScaledSwapCustomHelper {
        fn curve_index(&self) -> usize {
            0
        }
        fn pillar_time(&self, reference_date: Date) -> f64 {
            self.dc.year_fraction(reference_date, self.end, None, None)
        }
        fn quote_value(&self) -> f64 {
            self.quote
        }
        fn residual_curves(&self, curves: &[DiscountCurve<f64>]) -> f64 {
            self.eval(curves, self.quote)
        }
        fn residual_curves_dual(&self, curves: &[DiscountCurve<Dual<1>>]) -> Dual<1> {
            self.eval(curves, Dual::from_value(self.quote))
        }
        fn residual_curves_jet2(
            &self,
            curves: &[DiscountCurve<Dual2<2>>],
            quote: Dual2<2>,
        ) -> Option<Dual2<2>> {
            Some(self.eval(curves, quote))
        }
        fn boxed_multicurve_jet2(&self) -> Option<MultiCurveJet2Evaluator> {
            let end = self.end;
            let pay_dates = self.pay_dates.clone();
            let taus = self.taus.clone();
            let dc = self.dc.clone();
            let quote_scale = self.quote_scale;
            let quote_residual = self.quote_residual;
            Some(Arc::new(move |curves, q| {
                let h = ScaledSwapCustomHelper {
                    end,
                    pay_dates: pay_dates.clone(),
                    taus: taus.clone(),
                    dc: dc.clone(),
                    quote: q.val,
                    quote_scale,
                    quote_residual,
                };
                h.eval(curves, q)
            }))
        }
    }

    let pay_dates = vec![m6, y1];
    let taus = vec![
        dc.year_fraction(as_of, m6, None, None),
        dc.year_fraction(m6, y1, None, None),
    ];
    let quote_scale = 1e-4;
    let base_quote = 0.0380 * quote_scale;
    let probe = ScaledSwapCustomHelper {
        end: y1,
        pay_dates: pay_dates.clone(),
        taus: taus.clone(),
        dc: dc.clone(),
        quote: base_quote,
        quote_scale,
        quote_residual: false,
    };

    for (label, quote_residual, tag) in [
        ("small_scale_npv_res", false, 3101_u64),
        ("small_scale_quote_res", true, 3102_u64),
    ] {
        let pay_b = pay_dates.clone();
        let taus_b = taus.clone();
        let dc_b = dc.clone();
        let builder: CustomMultiCurveHelperBuilder = Arc::new(move |q| {
            if !q.is_finite() {
                return Err("non-finite quote".into());
            }
            Ok(Arc::new(ScaledSwapCustomHelper {
                end: y1,
                pay_dates: pay_b.clone(),
                taus: taus_b.clone(),
                dc: dc_b.clone(),
                quote: q,
                quote_scale,
                quote_residual,
            }))
        });
        let snap = MultiCurveMarketSnapshot {
            ref_date: as_of,
            curve_groups: vec![
                MultiCurveGroupSpec::new(label, 1)
                    .with_instrument(
                        MultiCurveInstrument::Deposit {
                            curve_idx: 0,
                            start: as_of,
                            end: m6,
                            day_counter: dc.clone(),
                        },
                        0.0350,
                    )
                    .with_instrument(
                        MultiCurveInstrument::custom_with_quote_transform(
                            tag,
                            builder,
                            quote_scale,
                            0.0,
                        ),
                        base_quote,
                    )
                    .with_instrument(
                        MultiCurveInstrument::OisSwap {
                            curve_idx: 0,
                            start: as_of,
                            end: y2,
                            frequency: Frequency::Annual,
                            day_counter: dc.clone(),
                        },
                        0.0400,
                    )
                    .with_options(tight_opts()),
            ],
            fx_spots: vec![],
            ir_lgm_alphas: vec![0.01],
            ir_lgm_reversions: vec![0.03],
            fx_vols: vec![],
            correlations: vec![],
            eq_spots: vec![],
            eq_vols: vec![],
        };
        let cfg = ParStressConversionConfig {
            bootstrap_tolerance: 1e-13,
            ..Default::default()
        };
        let conv = ParStressScenarioConverter::from_snapshot(snap, vec![], cfg)
            .unwrap_or_else(|e| panic!("{label}: from_snapshot failed: {e}"));

        let scenarios = [
            ParStressScenarioSpec::new("tiny_custom_5e-11").with_ir_shock(
                0,
                ParCurveStressEntry::absolute(ParCurveShock::Custom(vec![0.0, 5e-11, 0.0])),
            ),
            ParStressScenarioSpec::new("twist_200bp_at_1y").with_ir_shock(
                0,
                ParCurveStressEntry::absolute(ParCurveShock::Twist {
                    magnitude: 0.0200,
                    pivot_years: 1.0,
                }),
            ),
        ];

        for spec in &scenarios {
            let rep = conv
                .convert_scenario(spec)
                .unwrap_or_else(|e| panic!("{label}/{}: failed: {e}", spec.name));
            let ir = &rep.ir_conversions[&0];
            assert!(
                ir.exact_max_par_error <= 1e-13,
                "{label}/{}: exact_max_par_error={:e}",
                spec.name,
                ir.exact_max_par_error
            );
            let actual_1y_par = probe.exact_par_rate(&rep.exact.ir_curves[&0]);
            let true_1y_err = (actual_1y_par - ir.target_par_quotes[1]).abs();
            assert!(
                true_1y_err <= 1e-13,
                "{label}/{}: true_1y_err={true_1y_err:e} (got {actual_1y_par}, target {})",
                spec.name,
                ir.target_par_quotes[1]
            );
        }
    }
}

#[test]
fn ewma_extreme_scale_directional_dual2_large_jumps_and_burnin_slice() {
    // 1. Directional, composed, and mixed Dual2 EWMA at c = 1e-200 and c = 1e200
    //    matching 2nd-order TapeVar and central finite differences.
    let base_r = [1.0, -0.5, 2.0, 0.0, -1.2];
    let lambda = 0.94;
    let eval_dir_unit = |th0: f64, th1: f64| -> (f64, f64) {
        let mut r = base_r;
        r[0] += th0;
        r[3] += th1;
        let (s, cur) = try_ewma_vol_scaled_returns(&r, lambda).unwrap();
        (cur, s[0] + 0.7 * s[3])
    };
    let h = 1e-4;
    let (c0, o0) = eval_dir_unit(0.0, 0.0);
    let (cp0, op0) = eval_dir_unit(h, 0.0);
    let (cm0, om0) = eval_dir_unit(-h, 0.0);
    let (cp1, op1) = eval_dir_unit(0.0, h);
    let (cm1, om1) = eval_dir_unit(0.0, -h);
    let (cpp, opp) = eval_dir_unit(h, h);
    let (cpm, opm) = eval_dir_unit(h, -h);
    let (cmp, omp) = eval_dir_unit(-h, h);
    let (cmm, omm) = eval_dir_unit(-h, -h);
    let fd_cur_h = [
        [
            (cp0 - 2.0 * c0 + cm0) / (h * h),
            (cpp - cpm - cmp + cmm) / (4.0 * h * h),
        ],
        [
            (cpp - cpm - cmp + cmm) / (4.0 * h * h),
            (cp1 - 2.0 * c0 + cm1) / (h * h),
        ],
    ];
    let fd_obj_h = [
        [
            (op0 - 2.0 * o0 + om0) / (h * h),
            (opp - opm - omp + omm) / (4.0 * h * h),
        ],
        [
            (opp - opm - omp + omm) / (4.0 * h * h),
            (op1 - 2.0 * o0 + om1) / (h * h),
        ],
    ];

    for &c in &[1e-200_f64, 1.0, 1e200] {
        // Linear directional seed: r_i(th) = c * base_r[i] + th0 * c * e_0[i] + th1 * c * e_3[i].
        let th0 = Dual2::<2>::variable(0.0, 0);
        let th1 = Dual2::<2>::variable(0.0, 1);
        let mut dir_in: Vec<Dual2<2>> = base_r.iter().map(|&x| Dual2::from_f64(c * x)).collect();
        dir_in[0] += th0 * c;
        dir_in[3] += th1 * c;
        let (sd, cd) = try_ewma_vol_scaled_returns(&dir_in, lambda)
            .unwrap_or_else(|e| panic!("directional Dual2 at c={c:e} failed: {e}"));
        let od = sd[0] + sd[3] * 0.7;
        assert!(cd.all_lanes_finite() && od.all_lanes_finite());

        // Cross-check against 2nd-order TapeVar directional composition.
        let h_guard = TapeScope::guard_with_hessian();
        let t_th0 = TapeScope::with_active(|t| t.input(0.0));
        let t_th1 = TapeScope::with_active(|t| t.input(0.0));
        let mut tv_dir: Vec<TapeVar<f64>> =
            base_r.iter().map(|&x| TapeVar::from_f64(c * x)).collect();
        tv_dir[0] = TapeVar::from_f64(c * base_r[0]) + t_th0 * c;
        tv_dir[3] = TapeVar::from_f64(c * base_r[3]) + t_th1 * c;
        let (st, ct) = try_ewma_vol_scaled_returns(&tv_dir, lambda).unwrap();
        let ot = st[0] + st[3] * 0.7;
        let mut tape = h_guard.stop().expect("active hessian tape");
        let (_, gc, hc) = tape.value_grad_and_hessian(&ct, &[t_th0, t_th1]);
        let (_, go, ho) = tape.value_grad_and_hessian(&ot, &[t_th0, t_th1]);
        tape.clear();

        assert!((cd.val / c - c0).abs() < 1e-14);
        assert!((od.val / c - o0).abs() < 1e-14);
        for a in 0..2 {
            assert!((cd.d1[a] / c - gc[a] / c).abs() < 1e-12);
            assert!((od.d1[a] / c - go[a] / c).abs() < 1e-12);
            for b in 0..2 {
                assert!(
                    (cd.d2[a][b] / c - hc[a][b] / c).abs() < 1e-11,
                    "c={c:e} dir cur.d2[{a}][{b}]/c={} vs tape={}",
                    cd.d2[a][b] / c,
                    hc[a][b] / c
                );
                assert!(
                    (od.d2[a][b] / c - ho[a][b] / c).abs() < 1e-11,
                    "c={c:e} dir obj.d2[{a}][{b}]/c={} vs tape={}",
                    od.d2[a][b] / c,
                    ho[a][b] / c
                );
                assert!(
                    (cd.d2[a][b] / c - fd_cur_h[a][b]).abs() < 1e-6,
                    "c={c:e} dir cur.d2[{a}][{b}]/c={} vs fd={}",
                    cd.d2[a][b] / c,
                    fd_cur_h[a][b]
                );
                assert!(
                    (od.d2[a][b] / c - fd_obj_h[a][b]).abs() < 1e-6,
                    "c={c:e} dir obj.d2[{a}][{b}]/c={} vs fd={}",
                    od.d2[a][b] / c,
                    fd_obj_h[a][b]
                );
            }
        }

        // Composed nonlinear seed: r_0(th) = c * exp(th0), r_3(th) = c * sinh(th1).
        let mut comp_in: Vec<Dual2<2>> = base_r.iter().map(|&x| Dual2::from_f64(c * x)).collect();
        comp_in[0] = th0.exp() * c;
        comp_in[3] = th1.sinh() * c;
        let (sc, cc) = try_ewma_vol_scaled_returns(&comp_in, lambda)
            .unwrap_or_else(|e| panic!("composed Dual2 at c={c:e} failed: {e}"));
        let oc = sc[0] + sc[3] * 0.7;
        assert!(cc.all_lanes_finite() && oc.all_lanes_finite());

        let h_guard2 = TapeScope::guard_with_hessian();
        let t0 = TapeScope::with_active(|t| t.input(0.0));
        let t1 = TapeScope::with_active(|t| t.input(0.0));
        let mut tv_comp: Vec<TapeVar<f64>> =
            base_r.iter().map(|&x| TapeVar::from_f64(c * x)).collect();
        tv_comp[0] = t0.exp() * c;
        tv_comp[3] = t1.sinh() * c;
        let (stc, ctc) = try_ewma_vol_scaled_returns(&tv_comp, lambda).unwrap();
        let otc = stc[0] + stc[3] * 0.7;
        let mut tape2 = h_guard2.stop().expect("active hessian tape");
        let (_, gcc, hcc) = tape2.value_grad_and_hessian(&ctc, &[t0, t1]);
        let (_, goc, hoc) = tape2.value_grad_and_hessian(&otc, &[t0, t1]);
        tape2.clear();

        // Central FD for composed seed at unit scale (exact by degree-1 homogeneity).
        let eval_comp_unit = |u0: f64, u1: f64| -> (f64, f64) {
            let mut r = base_r;
            r[0] = u0.exp();
            r[3] = u1.sinh();
            let (s, cur) = try_ewma_vol_scaled_returns(&r, lambda).unwrap();
            (cur, s[0] + 0.7 * s[3])
        };
        let (cc0, oc0) = eval_comp_unit(0.0, 0.0);
        let (ccp0, ocp0) = eval_comp_unit(h, 0.0);
        let (ccm0, ocm0) = eval_comp_unit(-h, 0.0);
        let (ccp1, ocp1) = eval_comp_unit(0.0, h);
        let (ccm1, ocm1) = eval_comp_unit(0.0, -h);
        let (ccpp, ocpp) = eval_comp_unit(h, h);
        let (ccpm, ocpm) = eval_comp_unit(h, -h);
        let (ccmp, ocmp) = eval_comp_unit(-h, h);
        let (ccmm, ocmm) = eval_comp_unit(-h, -h);
        let fd_cc_h = [
            [
                (ccp0 - 2.0 * cc0 + ccm0) / (h * h),
                (ccpp - ccpm - ccmp + ccmm) / (4.0 * h * h),
            ],
            [
                (ccpp - ccpm - ccmp + ccmm) / (4.0 * h * h),
                (ccp1 - 2.0 * cc0 + ccm1) / (h * h),
            ],
        ];
        let fd_oc_h = [
            [
                (ocp0 - 2.0 * oc0 + ocm0) / (h * h),
                (ocpp - ocpm - ocmp + ocmm) / (4.0 * h * h),
            ],
            [
                (ocpp - ocpm - ocmp + ocmm) / (4.0 * h * h),
                (ocp1 - 2.0 * oc0 + ocm1) / (h * h),
            ],
        ];

        for a in 0..2 {
            assert!((cc.d1[a] / c - gcc[a] / c).abs() < 1e-12);
            assert!((oc.d1[a] / c - goc[a] / c).abs() < 1e-12);
            for b in 0..2 {
                assert!((cc.d2[a][b] / c - hcc[a][b] / c).abs() < 1e-11);
                assert!((oc.d2[a][b] / c - hoc[a][b] / c).abs() < 1e-11);
                assert!((cc.d2[a][b] / c - fd_cc_h[a][b]).abs() < 1e-6);
                assert!((oc.d2[a][b] / c - fd_oc_h[a][b]).abs() < 1e-6);
            }
        }

        // Mixed coordinate (lane 0: O(1)) + directional (lane 1: O(c)) Dual2 seed.
        let mut mix_in: Vec<Dual2<2>> = base_r.iter().map(|&x| Dual2::from_f64(c * x)).collect();
        mix_in[0] += th0;
        mix_in[3] += th1 * c;
        let (sm, cm) = try_ewma_vol_scaled_returns(&mix_in, lambda)
            .unwrap_or_else(|e| panic!("mixed Dual2 at c={c:e} failed: {e}"));
        let om = sm[0] + sm[3] * 0.7;
        assert!(cm.all_lanes_finite() && om.all_lanes_finite());
        assert!((cm.d2[0][1] - fd_cur_h[0][1]).abs() < 1e-6);
        assert!((om.d2[0][1] - fd_obj_h[0][1]).abs() < 1e-6);
        assert!((c * cm.d2[0][0] - fd_cur_h[0][0]).abs() < 1e-6);
        assert!((cm.d2[1][1] / c - fd_cur_h[1][1]).abs() < 1e-6);
    }

    // 2. >154-decade jumps in Dual<1>, Dual2<1>, and TapeVar<f64>.
    //    (a) m = 260, lambda = 0.5, r[0] in {6e-262, 1e-270}, r[10] = 1e-100:
    //        all outputs and 1st derivatives are finite normal f64.
    for &r0_val in &[6e-262_f64, 1e-270_f64] {
        let m = 260;
        let r10_val = 1e-100_f64;
        let mut r_f64 = vec![0.0_f64; m];
        r_f64[0] = r0_val;
        r_f64[10] = r10_val;
        // Exact analytical d(scaled[0])/dr[0] for single-spike r[0] followed by r[10]:
        // scaled[0] = sqrt(10) * sigma_m, sigma_10^2 = 0.55 * 0.5^9 * r[0]^2,
        // sigma_11 = sqrt(0.5 * sigma_10^2 + 0.5 * r[10]^2), sigma_m = 0.5^((m-11)/2) * sigma_11.
        let exact_d1 = 10.0_f64.sqrt() * 0.5_f64.powi(134) * 0.55 * (r0_val / r10_val);

        let mut r_d1: Vec<Dual<1>> = r_f64.iter().map(|&x| Dual::from_f64(x)).collect();
        r_d1[0] = Dual::variable(r0_val, 0);
        let (sd1, cd1) = try_ewma_vol_scaled_returns(&r_d1, 0.5)
            .unwrap_or_else(|e| panic!("m=260 r0={r0_val:e} Dual<1> failed: {e}"));
        assert!(cd1.all_lanes_finite() && sd1.iter().all(|v| v.all_lanes_finite()));
        assert!(
            (sd1[0].d[0] - exact_d1).abs() < 1e-12 * exact_d1,
            "m=260 r0={r0_val:e} Dual<1> d1={:e} vs exact={exact_d1:e}",
            sd1[0].d[0]
        );

        let guard = TapeScope::guard();
        let r_tv: Vec<TapeVar<f64>> = r_f64
            .iter()
            .map(|&x| TapeScope::with_active(|t| t.input(x)))
            .collect();
        let (stv, ctv) = try_ewma_vol_scaled_returns(&r_tv, 0.5)
            .unwrap_or_else(|e| panic!("m=260 r0={r0_val:e} TapeVar failed: {e}"));
        assert!(ctv.val().is_finite() && stv.iter().all(|v| v.val().is_finite()));
        let grad_s0 = TapeScope::gradient_from(stv[0]);
        let tv_d1 = grad_s0.gradient(r_tv[0]);
        if let Some(mut tape) = guard.stop() {
            tape.clear();
        }
        assert!(
            (tv_d1 - exact_d1).abs() < 1e-12 * exact_d1,
            "m=260 r0={r0_val:e} TapeVar d1={tv_d1:e} vs exact={exact_d1:e}"
        );
    }

    //    (b) m = 250, lambda = 0.5, r[0] = 1.0, r[10] = 1e162:
    //        all outputs, 1st, and 2nd derivatives are finite normal f64.
    {
        let m = 250;
        let mut r_f64 = vec![0.0_f64; m];
        r_f64[0] = 1.0;
        r_f64[10] = 1e162;

        let mut r_d2: Vec<Dual2<1>> = r_f64.iter().map(|&x| Dual2::from_f64(x)).collect();
        r_d2[0] = Dual2::variable(1.0, 0);
        let (sd2, cd2) = try_ewma_vol_scaled_returns(&r_d2, 0.5).expect("m=250 Dual2 must succeed");
        assert!(cd2.all_lanes_finite() && sd2.iter().all(|v| v.all_lanes_finite()));
        let ref_d1 = sd2[0].d1[0];
        let exact_d1 = 10.0_f64.sqrt() * 0.5_f64.powi(129) * 0.55 * (1.0 / 1e162);
        assert!(
            (ref_d1 - exact_d1).abs() < 1e-12 * exact_d1,
            "m=250 Dual2 d1={ref_d1:e} vs exact={exact_d1:e}"
        );

        let mut r_d1: Vec<Dual<1>> = r_f64.iter().map(|&x| Dual::from_f64(x)).collect();
        r_d1[0] = Dual::variable(1.0, 0);
        let (sd1, cd1) =
            try_ewma_vol_scaled_returns(&r_d1, 0.5).expect("m=250 Dual<1> must succeed");
        assert!(cd1.all_lanes_finite() && sd1.iter().all(|v| v.all_lanes_finite()));
        assert!(
            (sd1[0].d[0] - ref_d1).abs() < 1e-12 * ref_d1,
            "m=250 Dual<1> d1={:e} vs Dual2={ref_d1:e}",
            sd1[0].d[0]
        );

        let guard = TapeScope::guard();
        let r_tv: Vec<TapeVar<f64>> = r_f64
            .iter()
            .map(|&x| TapeScope::with_active(|t| t.input(x)))
            .collect();
        let (stv, ctv) =
            try_ewma_vol_scaled_returns(&r_tv, 0.5).expect("m=250 1st-order TapeVar must succeed");
        assert!(ctv.val().is_finite());
        let tv_d1 = TapeScope::gradient_from(stv[0]).gradient(r_tv[0]);
        if let Some(mut tape) = guard.stop() {
            tape.clear();
        }
        assert!(
            (tv_d1 - ref_d1).abs() < 1e-12 * ref_d1,
            "m=250 TapeVar d1={tv_d1:e} vs Dual2={ref_d1:e}"
        );

        let h_guard = TapeScope::guard_with_hessian();
        let r_htv: Vec<TapeVar<f64>> = r_f64
            .iter()
            .enumerate()
            .map(|(i, &x)| {
                if i == 0 {
                    TapeScope::with_active(|t| t.input(x))
                } else {
                    TapeVar::from_f64(x)
                }
            })
            .collect();
        let (shtv, _) =
            try_ewma_vol_scaled_returns(&r_htv, 0.5).expect("m=250 2nd-order TapeVar must succeed");
        let mut h_tape = h_guard.stop().expect("active hessian tape");
        let (_, g_htv, h_htv) = h_tape.value_grad_and_hessian(&shtv[0], &[r_htv[0]]);
        h_tape.clear();
        assert!((g_htv[0] - ref_d1).abs() < 1e-12 * ref_d1);
        assert!((h_htv[0][0] - sd2[0].d2[0][0]).abs() < 1e-12 * sd2[0].d2[0][0].abs());
    }

    // 3. 325-decade burn-in slice normalization without global rv/scale underflow:
    //    (a) m = 940, lambda = 0.5, r[0] = 1e-205, r[10] = 1e120 -> exact finite primal & AD.
    {
        let m = 940;
        let mut r_f64 = vec![0.0_f64; m];
        r_f64[0] = 1e-205;
        r_f64[10] = 1e120;
        let (s940, c940) = try_ewma_vol_scaled_returns(&r_f64, 0.5)
            .expect("325-decade burn-in m=940 must succeed");
        let expected_cur = 1e120_f64 * 0.5_f64.powi(465);
        let expected_s0 = 10.0_f64.sqrt() * expected_cur;
        // sigma_10 = sqrt(0.55) * 0.5^4.5 * 1e-205; scaled[10] = 1e120 * expected_cur / sigma_10.
        let expected_s10 = (1e120_f64 * 0.5_f64.powi(465) / (0.55_f64.sqrt() * 0.5_f64.powf(4.5)))
            / 1e-205_f64
            * 1e120_f64;
        assert!(
            (c940 - expected_cur).abs() < 1e-13 * expected_cur,
            "m=940 cur={c940:e} vs exact={expected_cur:e}"
        );
        assert!(
            (s940[0] - expected_s0).abs() < 1e-13 * expected_s0,
            "m=940 scaled[0]={:e} vs exact={expected_s0:e}",
            s940[0]
        );
        assert!(
            (s940[10] - expected_s10).abs() < 1e-13 * expected_s10,
            "m=940 scaled[10]={:e} vs exact={expected_s10:e}",
            s940[10]
        );

        let mut r_d2: Vec<Dual2<1>> = r_f64.iter().map(|&x| Dual2::from_f64(x)).collect();
        r_d2[10] = Dual2::variable(1e120, 0);
        let (sd2, cd2) =
            try_ewma_vol_scaled_returns(&r_d2, 0.5).expect("m=940 Dual2 active r[10] must succeed");
        assert!(cd2.all_lanes_finite() && sd2.iter().all(|v| v.all_lanes_finite()));
        assert!((sd2[10].d1[0] - 2.0 * expected_s10 / 1e120).abs() < 1e-12 * sd2[10].d1[0].abs());
        assert!(
            (sd2[10].d2[0][0] - 2.0 * expected_s10 / (1e120 * 1e120)).abs()
                < 1e-12 * sd2[10].d2[0][0].abs()
        );
    }

    //    (b) m = 11, lambda = 0.94, r = [1e-210, 0..0, 1e115] -> true scaled[10] ~ 1e440 > f64::MAX
    //        must return Err (and roll back TapeScope cleanly) instead of silently routing to fallback.
    {
        let mut r_ovf = [0.0_f64; 11];
        r_ovf[0] = 1e-210;
        r_ovf[10] = 1e115;
        assert!(matches!(
            try_ewma_vol_scaled_returns(&r_ovf, 0.94),
            Err(ScenarioStressError::InvalidInput(_))
        ));

        let mut r_ovf_d1: Vec<Dual<1>> = r_ovf.iter().map(|&x| Dual::from_f64(x)).collect();
        r_ovf_d1[0] = Dual::variable(1e-210, 0);
        assert!(matches!(
            try_ewma_vol_scaled_returns(&r_ovf_d1, 0.94),
            Err(ScenarioStressError::InvalidInput(_))
        ));

        let mut r_ovf_d2: Vec<Dual2<1>> = r_ovf.iter().map(|&x| Dual2::from_f64(x)).collect();
        r_ovf_d2[0] = Dual2::variable(1e-210, 0);
        assert!(matches!(
            try_ewma_vol_scaled_returns(&r_ovf_d2, 0.94),
            Err(ScenarioStressError::InvalidInput(_))
        ));

        let guard = TapeScope::guard();
        let r_ovf_tv: Vec<TapeVar<f64>> = r_ovf
            .iter()
            .map(|&x| TapeScope::with_active(|t| t.input(x)))
            .collect();
        let before = TapeScope::with_active(|t| t.len());
        assert!(matches!(
            try_ewma_vol_scaled_returns(&r_ovf_tv, 0.94),
            Err(ScenarioStressError::InvalidInput(_))
        ));
        assert_eq!(
            TapeScope::with_active(|t| t.len()),
            before,
            "325-decade burn-in overflow must roll back tape with 0 leaked nodes"
        );
        if let Some(mut tape) = guard.stop() {
            tape.clear();
        }
    }
}

#[test]
fn unchanged_large_swap_does_not_mask_historical_or_stressed_fx_pnl() {
    let date = d(2026, 3, 2);
    let base = build_multi_ccy_snapshot(date, 0., 0., 1.125);
    let mut target = base.clone();
    target.fx_spots[0] += 0.125;
    let history = [
        DatedMarketSnapshot {
            date,
            snapshot: base.clone(),
        },
        DatedMarketSnapshot {
            date: d(2026, 3, 3),
            snapshot: target,
        },
    ];
    let genr = HistoricalScenarioGenerator::try_new(
        base.clone(),
        &history,
        HistoricalScenarioConfig {
            return_config: ScenarioReturnConfig::uniform(ScenarioReturnKind::Absolute),
            ..Default::default()
        },
    )
    .unwrap();
    let conv = ParStressScenarioConverter::from_snapshot(base, vec![], Default::default()).unwrap();
    let specs = [
        ParStressScenarioSpec::new("up").with_fx_shock(0, ParSpotShock::Absolute(0.125)),
        ParStressScenarioSpec::new("down").with_fx_shock(0, ParSpotShock::Absolute(-0.125)),
        ParStressScenarioSpec::new("flat"),
    ];
    let mut book = build_multi_ccy_portfolio(date);
    if let MultiCurveTrade::MultiCurveIrsSwap { notional, .. } = &mut book[0] {
        *notional = 1e30;
    }
    let mut dag = MultiCurvePortfolioDag::new();
    let alone = conv
        .evaluate_stress_scenarios(&mut dag, &book[2..3], &specs)
        .unwrap();
    let hs = genr
        .evaluate_portfolio_pnl(&mut dag, &book[2..3], 0.99, 1)
        .unwrap();
    assert!(alone[0].exact_reval_pnl > 1e5 && hs.scenarios[0].full_reval_pnl > 1e5);
    for trades in [
        [book[0].clone(), book[2].clone()],
        [book[2].clone(), book[0].clone()],
    ] {
        let full = conv
            .evaluate_stress_scenarios(&mut dag, &trades, &specs)
            .unwrap();
        for (u, v) in full.iter().zip(&alone) {
            assert_eq!(u.exact_reval_pnl, v.exact_reval_pnl);
            assert_eq!(u.linearized_reval_pnl, v.linearized_reval_pnl);
            assert_eq!(u.exact_vs_taylor_error, v.exact_vs_taylor_error);
        }
        let hist = genr
            .evaluate_portfolio_pnl(&mut dag, &trades, 0.99, 1)
            .unwrap();
        assert_eq!(
            hist.scenarios[0].full_reval_pnl,
            hs.scenarios[0].full_reval_pnl
        );
        assert_eq!(hist.hs_es, hs.hs_es);
    }
}

#[test]
fn par_bootstrap_line_search_is_invariant_to_deposit_units() {
    struct DepositQuote(f64);
    impl GenericParRateKernel for DepositQuote {
        fn eval_par_rate<T: Real>(&self, curves: &[DiscountCurve<T>]) -> Result<T, String> {
            Ok((T::one() / curves[0].discounts[0] - T::one()) * self.0)
        }
    }
    let as_of = d(2026, 3, 2);
    let end = as_of.add_period(Period::Years(1), false);
    for s in [1., 1e-180, 1e-250] {
        let i = MultiCurveInstrument::custom_from_par_kernel_with_quote_transform(
            7,
            0,
            end,
            DayCounter::Act365Fixed,
            DepositQuote(s),
            1. / s,
            0.,
        );
        let m = MultiCurveMarketSnapshot {
            ref_date: as_of,
            curve_groups: vec![MultiCurveGroupSpec::new("deposit", 1).with_instrument(i, 0.04)],
            fx_spots: vec![],
            ir_lgm_alphas: vec![0.01],
            ir_lgm_reversions: vec![0.03],
            fx_vols: vec![],
            correlations: vec![],
            eq_spots: vec![],
            eq_vols: vec![],
        };
        let cfg = ParStressConversionConfig {
            bootstrap_tolerance: 1e-14 * s,
            regularization: ParJacobianRegularization::None,
            ..ParStressConversionConfig::default()
        };
        let rep = ParStressScenarioConverter::from_snapshot(m, vec![], cfg)
            .unwrap()
            .convert_scenario(&ParStressScenarioSpec::new("shock").with_ir_parallel(0, 0.1 * s))
            .unwrap();
        let ir = &rep.ir_conversions[&0];
        assert!((ir.delta_zero_exact[0] - (1.14_f64 / 1.04).ln()).abs() < 1e-14);
        assert!((ir.exact_implied_par[0] / s - 0.14).abs() < 1e-14);
    }
}
