use ql_ad::{Dual, Real, TapeScope, TapeVar};
use ql_credit::{
    CalibratedCreditCurve, CdsQuote, CreditDefaultSwap, IsdaCdsEngine, ProtectionSide,
};
use ql_curves::{DiscountCurve, FixingPolicy, GlobalBootstrapOptions, IndexFixings, RateIndex};
use ql_instruments::{
    DatedOvernightFuture, DatedOvernightFutureRateHelper, OvernightFutureConvexity,
    SofrFutureTenor, SwapType,
};
use ql_portfolio::{
    ConvertedStressMarket, CreditDiscountLink, CreditZeroPillarKind, DatedMarketSnapshot,
    HistoricalScenarioConfig, HistoricalScenarioGenerator, MultiCurveGroupSpec,
    MultiCurveInstrument, MultiCurveMarketSnapshot, MultiCurvePortfolioDag, MultiCurveTrade,
    ParCdsInstrument, ParCreditCurveSpec, ParCurveInstrument, ParCurveShock, ParCurveStressEntry,
    ParJacobianRegularization, ParShiftKind, ParSpotShock, ParStressConversionConfig,
    ParStressScenarioConverter, ParStressScenarioSpec, ScenarioReturnConfig, ScenarioReturnKind,
    ScenarioStressError, WindowOverlapMode, XccyLegKind, XccyLegSpec, ZeroToParConverter,
    apply_zero_shifts_to_curves, snapshot_factor_vector, try_apply_historical_return,
    try_ewma_vol_scaled_returns, try_historical_return, try_par_curve_shock_vector,
};
use ql_time::{Date, DayCounter, Frequency, Period};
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

    // mpor_steps == 0, insufficient history, invalid lambda, invalid confidence, layout mismatch.
    assert!(matches!(
        HistoricalScenarioGenerator::try_new(
            base.clone(),
            &dated,
            HistoricalScenarioConfig {
                mpor_steps: 0,
                ..Default::default()
            }
        ),
        Err(ScenarioStressError::InvalidInput(_))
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
    assert!(rep.hs_es >= rep.hs_var - 1e-10);
    assert!(rep.taylor_es >= rep.taylor_var - 1e-10);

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

    // Custom opaque helper must still be cleanly rejected.
    let custom_bad = ParStressScenarioConverter::from_snapshot(
        conv.base_zero_snapshot().clone(),
        vec![],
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
