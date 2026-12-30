//! Integration tests for `DatedCmsMarket` and `CmsMarketCalibration`.

mod common;

use common::Curve;
use ql_curves::{IndexFixings, RateIndex, TodayFixing, YieldTermStructure};
use ql_instruments::{IborCouponForecast, IndexMarket};
use ql_rates::{
    CmsBidAskSpread, CmsCalibrationConfig, CmsCalibrationType, CmsCapFloorQuote, CmsHaganCurveMode,
    CmsMarketError, CmsMarketPricer, CmsOptimizerMethod, CmsParamSpec, CmsRateBounds,
    CmsSwapLegConvention, CmsTenorSabrSpec, CmsWingPolicy, DatedCapFloorStrike, DatedCmsMarket,
    DatedSwapIndex, DatedSwapIndexMarket, DatedSwapIndexTerms, DatedSwaptionSmileCube,
    DatedSwaptionVolMatrix, HaganReplication, OptionletModel, SabrCubeFit, SwaptionMatrixRegime,
    calibrate_cms_cube_beta, calibrate_cms_sabr_and_reversion, cms_beta_transform_direct,
    cms_beta_transform_inverse, cms_reversion_transform_direct, cms_reversion_transform_inverse,
    solve_sabr_alpha_from_atm,
};
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DayCounter, Period, Thirty360Convention,
};
use ql_vol::AdSabrSmile;
use std::sync::Arc;

fn make_eur_swap_index(
    tenor_years: i32,
    cal: &Arc<BitsetCalendar>,
    ibor6m: &Arc<RateIndex>,
) -> DatedSwapIndex {
    DatedSwapIndex::new(
        DatedSwapIndexTerms {
            family_name: "EuriborSwapIsdaFixA".to_string(),
            tenor: Period::Years(tenor_years),
            fixing_days: 2,
            fixing_calendar: cal.clone(),
            fixed_leg_tenor: Period::Years(1),
            fixed_leg_convention: BusinessDayConvention::ModifiedFollowing,
            fixed_leg_clock: DayCounter::Thirty360(Thirty360Convention::BondBasis),
            ibor_index: ibor6m.clone(),
            forecast: IborCouponForecast::AtPar,
        },
        vec![],
    )
    .unwrap()
}

fn build_atm_matrix(as_of: Date, cal: &BitsetCalendar) -> DatedSwaptionVolMatrix<f64> {
    let opt_tenors = [
        Period::Months(1),
        Period::Months(6),
        Period::Years(1),
        Period::Years(5),
        Period::Years(10),
        Period::Years(30),
    ];
    let swap_tenors = vec![
        Period::Years(1),
        Period::Years(5),
        Period::Years(10),
        Period::Years(30),
    ];
    let vols = vec![
        vec![0.1300, 0.1560, 0.1390, 0.1220],
        vec![0.1440, 0.1580, 0.1460, 0.1260],
        vec![0.1600, 0.1590, 0.1470, 0.1290],
        vec![0.1640, 0.1470, 0.1370, 0.1220],
        vec![0.1400, 0.1300, 0.1250, 0.1100],
        vec![0.1130, 0.1090, 0.1070, 0.0930],
    ];
    DatedSwaptionVolMatrix::from_tenors(
        as_of,
        DayCounter::Act365Fixed,
        cal,
        BusinessDayConvention::Following,
        &opt_tenors,
        swap_tenors,
        vols,
        SwaptionMatrixRegime::ShiftedLognormal {
            shifts: vec![vec![0.0; 4]; 6],
        },
        true,
    )
    .unwrap()
}

#[test]
fn parameter_transforms_and_spot_forward_cms_market_telescoping_invariants() {
    // QuantLib `testCmsMarketCalibration` transform checks.
    assert!((cms_beta_transform_direct(cms_beta_transform_inverse(0.5)) - 0.5).abs() < 1e-13);
    assert_eq!(cms_beta_transform_direct(20.0), 1e-6);
    assert_eq!(cms_beta_transform_direct(-20.0), 1e-6);
    assert!(
        (cms_reversion_transform_direct(cms_reversion_transform_inverse(0.01)) - 0.01).abs()
            < 1e-15
    );

    let as_of = Date::from_ymd(2024, 5, 15).unwrap();
    let cal = Arc::new(BitsetCalendar::target());
    let curve = Curve::flat(as_of, 0.045);
    let ibor6m = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let fixings = IndexFixings::empty(&ibor6m);
    let atm = build_atm_matrix(as_of, &cal);

    let idx_2y = make_eur_swap_index(2, &cal, &ibor6m);
    let idx_10y = make_eur_swap_index(10, &cal, &ibor6m);

    let lengths = vec![Period::Years(1), Period::Years(3), Period::Years(5)];
    let spreads = vec![
        vec![
            CmsBidAskSpread::new(0.0005, 0.0009).unwrap(),
            CmsBidAskSpread::new(0.0010, 0.0014).unwrap(),
        ],
        vec![
            CmsBidAskSpread::new(0.0012, 0.0016).unwrap(),
            CmsBidAskSpread::new(0.0022, 0.0026).unwrap(),
        ],
        vec![
            CmsBidAskSpread::new(0.0018, 0.0022).unwrap(),
            CmsBidAskSpread::new(0.0032, 0.0036).unwrap(),
        ],
    ];
    let conv = CmsSwapLegConvention {
        cms_tenor: Period::Months(6),
        ..Default::default()
    };
    let mkt = DatedCmsMarket::new(
        as_of,
        lengths.clone(),
        vec![idx_2y, idx_10y],
        ibor6m,
        spreads,
        vec![],
        conv,
    )
    .unwrap();

    let ibor_mkt = IndexMarket {
        as_of,
        history: &fixings,
        policy: Default::default(),
        forward: &curve,
        curve_clock: &DayCounter::Act365Fixed,
    };
    let swap_mkts = mkt.single_curve_swap_markets(
        &fixings,
        &curve,
        &DayCounter::Act365Fixed,
        TodayFixing::UseIfKnown,
    );

    let pricer_tsr = CmsMarketPricer::LinearTsr {
        vol_reference: as_of,
        vol_clock: DayCounter::Act365Fixed,
        bounds: CmsRateBounds {
            lower: 1e-4,
            upper: 0.50,
            outside: CmsWingPolicy::QuantLibRateBound,
        },
        quadrature_order: 32,
    };
    let pricer_hagan = CmsMarketPricer::Hagan {
        vol_reference: as_of,
        vol_clock: DayCounter::Act365Fixed,
        yield_curve: CmsHaganCurveMode::NonParallelShifts,
        replication: HaganReplication::Analytic,
    };

    let sheet_tsr = mkt
        .evaluate(
            &ibor_mkt,
            &swap_mkts,
            &curve,
            &DayCounter::Act365Fixed,
            &pricer_tsr,
            0.03,
            |_col, q| {
                Ok(atm
                    .quote(q.exercise, q.swap_length, q.strike, true)
                    .unwrap())
            },
        )
        .unwrap();
    let sheet_hagan = mkt
        .evaluate(
            &ibor_mkt,
            &swap_mkts,
            &curve,
            &DayCounter::Act365Fixed,
            &pricer_hagan,
            0.03,
            |_col, q| {
                Ok(atm
                    .quote(q.exercise, q.swap_length, q.strike, true)
                    .unwrap())
            },
        )
        .unwrap();

    // Check telescoping of forward & spot CMS leg PVs, equilibrium spreads, and browse table.
    for j in 0..2 {
        let mut acc = 0.;
        for i in 0..3 {
            acc += sheet_tsr.mdl_fwd_cms_leg_npv[i][j];
            assert!((acc - sheet_tsr.mdl_spot_cms_leg_npv[i][j]).abs() < 1e-14);
            // LinearTsr and Hagan NonParallelShifts agree closely on flat-smile swaps (`< 2 bps`).
            assert!((sheet_tsr.mdl_spreads[i][j] - sheet_hagan.mdl_spreads[i][j]).abs() < 2e-4);
        }
    }
    let browse = sheet_tsr.browse(mkt.swap_tenors(), &lengths);
    assert_eq!(browse.len(), 6);
    let w = vec![vec![1.0; 2]; 3];
    assert!(sheet_tsr.weighted_spread_error(&w).unwrap().is_finite());
    assert!(sheet_tsr.weighted_spot_npv_error(&w).unwrap().is_finite());
    assert!(sheet_tsr.weighted_fwd_npv_error(&w).unwrap().is_finite());
}

#[test]
fn calibrate_cms_sabr_and_reversion_recovers_planted_parameters_and_rejects_rank_deficiency() {
    let as_of = Date::from_ymd(2024, 5, 15).unwrap();
    let cal = Arc::new(BitsetCalendar::target());
    let curve = Curve::flat(as_of, 0.04);
    let ibor6m = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let fixings = IndexFixings::empty(&ibor6m);
    let atm = build_atm_matrix(as_of, &cal);

    let idx_10y = make_eur_swap_index(10, &cal, &ibor6m);
    let lengths = vec![Period::Years(2), Period::Years(5), Period::Years(10)];
    let conv = CmsSwapLegConvention {
        cms_tenor: Period::Years(1),
        ..Default::default()
    };

    // Planted parameters: mean_reversion = 0.04, beta = 0.55, nu = 0.42, rho = -0.28.
    let true_rev = 0.04;
    let true_beta = 0.55;
    let true_nu = 0.42;
    let true_rho = -0.28;

    let pricer = CmsMarketPricer::Hagan {
        vol_reference: as_of,
        vol_clock: DayCounter::Act365Fixed,
        yield_curve: CmsHaganCurveMode::NonParallelShifts,
        replication: HaganReplication::Analytic,
    };

    // Generate planted CMS swap spreads and CMS cap/floor quotes across OTM/ATM/ITM strikes!
    let cap_strikes = [0.028, 0.040, 0.055];
    let dummy_cf: Vec<CmsCapFloorQuote> = [0usize, 1, 2]
        .iter()
        .flat_map(|&li| {
            [
                CmsCapFloorQuote {
                    length_index: li,
                    swap_index_col: 0,
                    strikes: DatedCapFloorStrike::Floor(cap_strikes[0]),
                    market_price: 0.0,
                    weight: 1.0,
                },
                CmsCapFloorQuote {
                    length_index: li,
                    swap_index_col: 0,
                    strikes: DatedCapFloorStrike::Cap(cap_strikes[1]),
                    market_price: 0.0,
                    weight: 1.0,
                },
                CmsCapFloorQuote {
                    length_index: li,
                    swap_index_col: 0,
                    strikes: DatedCapFloorStrike::Cap(cap_strikes[2]),
                    market_price: 0.0,
                    weight: 1.0,
                },
            ]
        })
        .collect();

    let template_mkt = DatedCmsMarket::new(
        as_of,
        lengths.clone(),
        vec![idx_10y.clone()],
        ibor6m.clone(),
        vec![vec![CmsBidAskSpread::mid_only(0.0).unwrap()]; 3],
        dummy_cf.clone(),
        conv.clone(),
    )
    .unwrap();

    let ibor_mkt = IndexMarket {
        as_of,
        history: &fixings,
        policy: Default::default(),
        forward: &curve,
        curve_clock: &DayCounter::Act365Fixed,
    };
    let swap_mkts = template_mkt.single_curve_swap_markets(
        &fixings,
        &curve,
        &DayCounter::Act365Fixed,
        TodayFixing::UseIfKnown,
    );

    let planted_sheet = template_mkt
        .evaluate(
            &ibor_mkt,
            &swap_mkts,
            &curve,
            &DayCounter::Act365Fixed,
            &pricer,
            true_rev,
            |_col, q| {
                let atm_q = atm.quote(q.exercise, q.swap_length, 0., true).unwrap();
                let t = DayCounter::Act365Fixed.year_fraction(as_of, q.exercise, None, None);
                let alpha = solve_sabr_alpha_from_atm(
                    false,
                    q.forward,
                    t,
                    atm_q.volatility,
                    true_beta,
                    true_nu,
                    true_rho,
                )
                .unwrap();
                let vol = AdSabrSmile {
                    forward: q.forward,
                    expiry: t,
                    alpha,
                    beta: true_beta,
                    rho: true_rho,
                    nu: true_nu,
                }
                .vol(q.strike);
                Ok(ql_rates::SwaptionVolQuote {
                    model: OptionletModel::ShiftedLognormal { shift: 0.0 },
                    volatility: vol,
                })
            },
        )
        .unwrap();

    let planted_spreads: Vec<Vec<CmsBidAskSpread>> = planted_sheet
        .mdl_spreads
        .iter()
        .map(|r| vec![CmsBidAskSpread::mid_only(r[0]).unwrap()])
        .collect();
    let planted_cfs: Vec<CmsCapFloorQuote> = dummy_cf
        .into_iter()
        .zip(&planted_sheet.cap_floor_mdl_prices)
        .map(|(mut q, &p)| {
            q.market_price = p;
            q
        })
        .collect();

    let target_mkt = DatedCmsMarket::new(
        as_of,
        lengths,
        vec![idx_10y],
        ibor6m,
        planted_spreads,
        planted_cfs,
        conv,
    )
    .unwrap();

    let weights = vec![vec![1.0]; 3];
    let dyn_curve: &dyn YieldTermStructure<f64> = &curve;
    let act365 = DayCounter::Act365Fixed;

    let run = |target: &DatedCmsMarket, calibration_type, max_iterations| {
        calibrate_cms_sabr_and_reversion(
            target,
            &atm,
            &fixings,
            &curve,
            &act365,
            &[&fixings],
            &[dyn_curve],
            &[&act365],
            &curve,
            &act365,
            &pricer,
            &weights,
            CmsParamSpec::Free {
                initial: 0.015,
                lower: 0.0,
                upper: 0.50,
            },
            &[CmsTenorSabrSpec {
                beta: CmsParamSpec::Free {
                    initial: 0.35,
                    lower: 0.05,
                    upper: 0.95,
                },
                nu: CmsParamSpec::Free {
                    initial: 0.25,
                    lower: 0.05,
                    upper: 1.50,
                },
                rho: CmsParamSpec::Free {
                    initial: -0.05,
                    lower: -0.90,
                    upper: 0.90,
                },
            }],
            &CmsCalibrationConfig {
                calibration_type,
                method: CmsOptimizerMethod::HybridLbfgsbLm,
                max_iterations,
                tolerance: 1e-12,
                rank_tolerance: 1e-6,
            },
        )
        .unwrap()
    };

    let check = |fit: &ql_rates::CmsSabrCalibrationResult, unit: f64| {
        assert!(fit.converged);
        assert!(
            fit.weighted_error / unit < 1e-11,
            "err={}",
            fit.weighted_error
        );
        assert!((fit.mean_reversion - true_rev).abs() < 1e-6);
        assert!((fit.tenor_sabr[0].beta - true_beta).abs() < 1e-5);
        assert!((fit.tenor_sabr[0].nu - true_nu).abs() < 1e-5);
        assert!((fit.tenor_sabr[0].rho - true_rho).abs() < 1e-5);
        assert_eq!(fit.singular_values.len(), 4);
    };
    check(
        &run(&target_mkt, CmsCalibrationType::OnSpreadAndCapFloor, 200),
        1.,
    );
    // A common cash denomination must affect neither the fit nor the
    // full-rank decision. Reconstruct the residuals from reported prices.
    for notional in [1e-200, 1e160] {
        let market = DatedCmsMarket::new(
            as_of,
            target_mkt.swap_lengths().to_vec(),
            target_mkt.swap_indices().to_vec(),
            target_mkt.ibor_index().clone(),
            target_mkt.spread_quotes().to_vec(),
            target_mkt
                .cap_floor_quotes()
                .iter()
                .map(|q| CmsCapFloorQuote {
                    market_price: q.market_price * notional,
                    ..*q
                })
                .collect(),
            CmsSwapLegConvention {
                notional,
                cms_tenor: Period::Years(1),
                ..Default::default()
            },
        )
        .unwrap();
        for budget in [1, 200] {
            let fit = run(&market, CmsCalibrationType::OnPriceAndCapFloor, budget);
            let mut rows = fit.sheet.weighted_spot_npv_errors(&weights).unwrap();
            rows.extend(&fit.sheet.cap_floor_errors);
            assert_eq!(fit.residuals, rows);
            let rms = rows
                .iter()
                .fold(0.0_f64, |norm, &v| norm.hypot(v / notional))
                / (rows.len() as f64).sqrt();
            assert!((fit.weighted_error / notional - rms).abs() < 2e-15 * rms.max(1e-300));
            if budget == 1 {
                assert!(!fit.converged && rms > 1e-6);
            } else {
                check(&fit, notional);
            }
        }
    }

    // Falsifier 1: Free mean reversion under `CmsHaganCurveMode::Standard` (where mean
    // reversion does NOT enter the G-function!) must be rejected as `RankDeficient`!
    let pricer_std = CmsMarketPricer::Hagan {
        vol_reference: as_of,
        vol_clock: DayCounter::Act365Fixed,
        yield_curve: CmsHaganCurveMode::Standard,
        replication: HaganReplication::Analytic,
    };
    assert!(matches!(
        calibrate_cms_sabr_and_reversion(
            &target_mkt,
            &atm,
            &fixings,
            &curve,
            &act365,
            &[&fixings],
            &[dyn_curve],
            &[&act365],
            &curve,
            &act365,
            &pricer_std,
            &weights,
            CmsParamSpec::Free {
                initial: 0.02,
                lower: 0.0,
                upper: 0.50,
            },
            &[CmsTenorSabrSpec::default()],
            &CmsCalibrationConfig::default(),
        ),
        Err(CmsMarketError::RankDeficient)
    ));

    // Falsifier 2: Zero weights on all observations -> `RankDeficient`!
    let zero_weights = vec![vec![0.0]; 3];
    assert!(matches!(
        calibrate_cms_sabr_and_reversion(
            &target_mkt,
            &atm,
            &fixings,
            &curve,
            &act365,
            &[&fixings],
            &[dyn_curve],
            &[&act365],
            &curve,
            &act365,
            &pricer,
            &zero_weights,
            CmsParamSpec::Fixed(0.03),
            &[CmsTenorSabrSpec::default()],
            &CmsCalibrationConfig::default(),
        ),
        Err(CmsMarketError::RankDeficient)
    ));
}

#[test]
fn calibrate_cms_cube_beta_against_swaption_smile_cube_on_spread_price_and_fwd_price() {
    let as_of = Date::from_ymd(2024, 5, 15).unwrap();
    let cal = Arc::new(BitsetCalendar::target());
    let curve = Curve::flat(as_of, 0.05);
    let ibor6m = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let fixings = IndexFixings::empty(&ibor6m);
    let atm = build_atm_matrix(as_of, &cal);

    let short_ix = make_eur_swap_index(2, &cal, &ibor6m);
    let long_ix = make_eur_swap_index(10, &cal, &ibor6m);

    let cube_expiries: Vec<Date> = [Period::Years(1), Period::Years(10), Period::Years(30)]
        .iter()
        .map(|&p| {
            cal.try_advance(as_of, p, BusinessDayConvention::Following, false)
                .unwrap()
        })
        .collect();
    let cube_tenors = vec![Period::Years(2), Period::Years(10), Period::Years(30)];
    let offsets = vec![-0.020, -0.005, 0.000, 0.005, 0.020];
    // Spread planes `[offset][expiry][tenor]` from QuantLib `cms.cpp` `CommonVars`.
    let rows_9x5 = [
        [0.0599, 0.0049, 0.0000, -0.0001, 0.0127],
        [0.0729, 0.0086, 0.0000, -0.0024, 0.0098],
        [0.0738, 0.0102, 0.0000, -0.0039, 0.0065],
        [0.0465, 0.0063, 0.0000, -0.0032, -0.0010],
        [0.0558, 0.0084, 0.0000, -0.0050, -0.0057],
        [0.0576, 0.0083, 0.0000, -0.0043, -0.0014],
        [0.0437, 0.0059, 0.0000, -0.0030, -0.0006],
        [0.0533, 0.0078, 0.0000, -0.0045, -0.0046],
        [0.0545, 0.0079, 0.0000, -0.0042, -0.0020],
    ];
    let mut spreads = vec![vec![vec![0.0; 3]; 3]; 5];
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..5 {
                spreads[k][i][j] = rows_9x5[i * 3 + j][k];
            }
        }
    }
    let smile_cube =
        DatedSwaptionSmileCube::new(atm, cube_expiries, cube_tenors, offsets, spreads).unwrap();

    let act365 = DayCounter::Act365Fixed;
    let short_mkt = DatedSwapIndexMarket {
        index: &short_ix,
        ibor: IndexMarket {
            as_of,
            history: &fixings,
            policy: Default::default(),
            forward: &curve,
            curve_clock: &act365,
        },
        discount: &curve,
        discount_clock: &act365,
        today: TodayFixing::UseIfKnown,
    };
    let long_mkt = DatedSwapIndexMarket {
        index: &long_ix,
        ibor: IndexMarket {
            as_of,
            history: &fixings,
            policy: Default::default(),
            forward: &curve,
            curve_clock: &act365,
        },
        discount: &curve,
        discount_clock: &act365,
        today: TodayFixing::UseIfKnown,
    };

    let fit_template = SabrCubeFit {
        beta: 0.5,
        max_quote_error: 5e-2,
        ..Default::default()
    };

    // Planted cube with beta = 0.60, mean_reversion = 0.025 under `LinearTsr`.
    let mut planted_cfg = fit_template.clone();
    planted_cfg.beta = 0.60;
    let planted_cube =
        ql_rates::DatedSabrSwaptionCube::fit(&smile_cube, &short_mkt, &long_mkt, &planted_cfg)
            .unwrap();

    let pricer = CmsMarketPricer::LinearTsr {
        vol_reference: as_of,
        vol_clock: DayCounter::Act365Fixed,
        bounds: CmsRateBounds {
            lower: 1e-4,
            upper: 0.50,
            outside: CmsWingPolicy::QuantLibRateBound,
        },
        quadrature_order: 24,
    };
    let lengths = vec![Period::Years(2), Period::Years(5), Period::Years(10)];
    let conv = CmsSwapLegConvention {
        cms_tenor: Period::Years(1),
        ..Default::default()
    };
    let base_cms = DatedCmsMarket::new(
        as_of,
        lengths.clone(),
        vec![short_ix.clone()],
        ibor6m.clone(),
        vec![vec![CmsBidAskSpread::mid_only(0.0).unwrap()]; 3],
        vec![],
        conv.clone(),
    )
    .unwrap();
    let ibor_mkt = IndexMarket {
        as_of,
        history: &fixings,
        policy: Default::default(),
        forward: &curve,
        curve_clock: &act365,
    };
    let swap_mkts =
        base_cms.single_curve_swap_markets(&fixings, &curve, &act365, TodayFixing::UseIfKnown);
    let planted_sheet = base_cms
        .evaluate(
            &ibor_mkt,
            &swap_mkts,
            &curve,
            &act365,
            &pricer,
            0.025,
            |_c, q| Ok(planted_cube.quote_for_swaption(q, true).unwrap()),
        )
        .unwrap();

    let cms_mkt = DatedCmsMarket::new(
        as_of,
        lengths,
        vec![short_ix.clone()],
        ibor6m,
        planted_sheet
            .mdl_spreads
            .iter()
            .map(|r| vec![CmsBidAskSpread::mid_only(r[0]).unwrap()])
            .collect(),
        vec![],
        conv,
    )
    .unwrap();
    let swap_mkts_cal =
        cms_mkt.single_curve_swap_markets(&fixings, &curve, &act365, TodayFixing::UseIfKnown);
    let weights = vec![vec![1.0]; 3];

    let fit = |cal_type, method, max_iterations| {
        calibrate_cms_cube_beta(
            &cms_mkt,
            &smile_cube,
            &short_mkt,
            &long_mkt,
            &fit_template,
            &ibor_mkt,
            &swap_mkts_cal,
            &curve,
            &act365,
            &pricer,
            &weights,
            &[CmsParamSpec::Free {
                initial: 0.45,
                lower: 0.15,
                upper: 0.90,
            }],
            CmsParamSpec::Free {
                initial: 0.01,
                lower: 0.0,
                upper: 0.25,
            },
            &CmsCalibrationConfig {
                calibration_type: cal_type,
                method,
                max_iterations,
                tolerance: 1e-8,
                rank_tolerance: 1e-6,
            },
        )
    };
    assert!(matches!(
        fit(
            CmsCalibrationType::OnSpread,
            CmsOptimizerMethod::LevenbergMarquardt,
            1
        ),
        Err(CmsMarketError::NoConvergence)
    ));
    for cal_type in [
        CmsCalibrationType::OnSpread,
        CmsCalibrationType::OnPrice,
        CmsCalibrationType::OnForwardCmsPrice,
    ] {
        let res = fit(cal_type, CmsOptimizerMethod::HybridLbfgsbLm, 60).unwrap();
        assert!(res.betas[0] > 0.15 && res.betas[0] < 0.90);
        assert!(
            res.weighted_error < 1e-6,
            "{cal_type:?}: err={}",
            res.weighted_error
        );
        assert!((res.betas[0] - 0.60).abs() < 1e-2);
        assert!((res.mean_reversion - 0.025).abs() < 5e-3);
    }
}

#[test]
fn normal_sabr_beta_zero_admits_negative_rates_strikes_and_rolls_back_tape() {
    use ql_ad::{Dual2, Real, TapeScope, TapeVar};
    use ql_vol::normal_sabr_vol;

    // 1. Direct solve_sabr_alpha_from_atm exact linear inversion for F <= 0 under Normal beta = 0.
    let t = 3.0;
    let atm_vol = 0.0065;
    let nu = 0.45;
    let rho = -0.25;
    let expected_alpha = atm_vol / (1.0 + t * (2.0 - 3.0 * rho * rho) * nu * nu / 24.0);
    for f in [-0.015, -0.005, 0.0, 0.02] {
        let a = solve_sabr_alpha_from_atm(true, f, t, atm_vol, 0.0, nu, rho).unwrap();
        assert!(
            (a - expected_alpha).abs() < 1e-15,
            "f={f}: a={a} expected={expected_alpha}"
        );
        let roundtrip = normal_sabr_vol(f, f, t, a, 0.0, rho, nu);
        assert!((roundtrip - atm_vol).abs() < 1e-15);
    }

    // 2. Dual2 exact AD sensitivities wrt (atm_vol, nu, rho) with negative forward and passive beta=0.
    let a_d2 = solve_sabr_alpha_from_atm(
        true,
        Dual2::<3>::from_value(-0.0075),
        t,
        Dual2::variable(atm_vol, 0),
        Dual2::from_value(0.0),
        Dual2::variable(nu, 1),
        Dual2::variable(rho, 2),
    )
    .unwrap();
    let h = 1e-6;
    let fd_v = (solve_sabr_alpha_from_atm(true, -0.0075, t, atm_vol + h, 0.0, nu, rho).unwrap()
        - solve_sabr_alpha_from_atm(true, -0.0075, t, atm_vol - h, 0.0, nu, rho).unwrap())
        / (2.0 * h);
    let fd_n = (solve_sabr_alpha_from_atm(true, -0.0075, t, atm_vol, 0.0, nu + h, rho).unwrap()
        - solve_sabr_alpha_from_atm(true, -0.0075, t, atm_vol, 0.0, nu - h, rho).unwrap())
        / (2.0 * h);
    let fd_r = (solve_sabr_alpha_from_atm(true, -0.0075, t, atm_vol, 0.0, nu, rho + h).unwrap()
        - solve_sabr_alpha_from_atm(true, -0.0075, t, atm_vol, 0.0, nu, rho - h).unwrap())
        / (2.0 * h);
    assert!((a_d2.d1[0] - fd_v).abs() < 1e-9);
    assert!((a_d2.d1[1] - fd_n).abs() < 1e-9);
    assert!((a_d2.d1[2] - fd_r).abs() < 1e-9);

    // 3. TapeScope rollback on error (e.g., positive beta with negative forward, or rho = 1).
    let guard = TapeScope::guard();
    let v_tv = TapeScope::with_active(|tp| tp.input(atm_vol));
    let n_tv = TapeScope::with_active(|tp| tp.input(nu));
    let r_tv = TapeScope::with_active(|tp| tp.input(rho));
    let a_tv = solve_sabr_alpha_from_atm(
        true,
        TapeVar::from_f64(-0.005),
        t,
        v_tv,
        TapeVar::from_f64(0.0),
        n_tv,
        r_tv,
    )
    .unwrap();
    let grad = TapeScope::gradient_from(a_tv);
    assert!((grad.gradient(v_tv) - fd_v).abs() < 1e-9);
    assert!((grad.gradient(n_tv) - fd_n).abs() < 1e-9);
    assert!((grad.gradient(r_tv) - fd_r).abs() < 1e-9);

    let before = TapeScope::with_active(|tp| tp.len());
    // Force failure inside c0 <= 0 branch after allocating tape ops on nu/rho.
    let huge_nu = TapeScope::with_active(|tp| tp.input(100.0));
    let near_one_rho = TapeScope::with_active(|tp| tp.input(0.95));
    let before_err = TapeScope::with_active(|tp| tp.len());
    assert!(
        solve_sabr_alpha_from_atm(
            true,
            TapeVar::from_f64(-0.005),
            10.0,
            v_tv,
            TapeVar::from_f64(0.0),
            huge_nu,
            near_one_rho,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|tp| tp.len()), before_err);
    assert!(before_err >= before);
    let _ = guard.stop();

    // 4. End-to-end negative-rate & negative-strike Normal CMS calibration with fixed beta = 0.
    let as_of = Date::from_ymd(2025, 1, 2).unwrap();
    let cal = Arc::new(BitsetCalendar::target());
    let curve = Curve::flat(as_of, -0.005); // -50 bps negative curve
    let ibor6m = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let fixings = IndexFixings::empty(&ibor6m);
    let idx_10y = make_eur_swap_index(10, &cal, &ibor6m);
    let atm = DatedSwaptionVolMatrix::from_tenors(
        as_of,
        DayCounter::Act365Fixed,
        &cal,
        BusinessDayConvention::Following,
        &[Period::Years(1), Period::Years(3), Period::Years(7)],
        vec![Period::Years(5), Period::Years(10)],
        vec![
            vec![0.0060, 0.0058],
            vec![0.0062, 0.0060],
            vec![0.0064, 0.0062],
        ],
        SwaptionMatrixRegime::Normal,
        true,
    )
    .unwrap();

    let true_rev = 0.04;
    let true_nu = 0.42;
    let true_rho = -0.22;
    let conv = CmsSwapLegConvention {
        cms_tenor: Period::Years(1),
        ..Default::default()
    };
    let pricer = CmsMarketPricer::LinearTsr {
        vol_reference: as_of,
        vol_clock: DayCounter::Act365Fixed,
        bounds: CmsRateBounds {
            lower: -0.08,
            upper: 0.10,
            outside: CmsWingPolicy::QuantLibRateBound,
        },
        quadrature_order: 24,
    };
    let lengths = vec![Period::Years(2), Period::Years(4), Period::Years(6)];
    let strikes = [-0.010, -0.005, 0.000];
    let dummy_cf: Vec<CmsCapFloorQuote> = (0..lengths.len())
        .flat_map(|li| {
            strikes.into_iter().map(move |k| CmsCapFloorQuote {
                length_index: li,
                swap_index_col: 0,
                strikes: DatedCapFloorStrike::Cap(k),
                market_price: 0.0,
                weight: 1.0,
            })
        })
        .collect();
    let template = DatedCmsMarket::new(
        as_of,
        lengths.clone(),
        vec![idx_10y.clone()],
        ibor6m.clone(),
        vec![vec![CmsBidAskSpread::mid_only(0.0).unwrap()]; 3],
        dummy_cf.clone(),
        conv.clone(),
    )
    .unwrap();
    let ibor_mkt = IndexMarket {
        as_of,
        history: &fixings,
        policy: Default::default(),
        forward: &curve,
        curve_clock: &DayCounter::Act365Fixed,
    };
    let swap_mkts = template.single_curve_swap_markets(
        &fixings,
        &curve,
        &DayCounter::Act365Fixed,
        TodayFixing::UseIfKnown,
    );
    let planted = template
        .evaluate(
            &ibor_mkt,
            &swap_mkts,
            &curve,
            &DayCounter::Act365Fixed,
            &pricer,
            true_rev,
            |_col, q| {
                let atm_q = atm.quote(q.exercise, q.swap_length, 0., true).unwrap();
                let exp_t = DayCounter::Act365Fixed.year_fraction(as_of, q.exercise, None, None);
                let alpha = solve_sabr_alpha_from_atm(
                    true,
                    q.forward,
                    exp_t,
                    atm_q.volatility,
                    0.0,
                    true_nu,
                    true_rho,
                )
                .unwrap();
                let vol =
                    normal_sabr_vol(q.forward, q.strike, exp_t, alpha, 0.0, true_rho, true_nu);
                Ok(ql_rates::SwaptionVolQuote {
                    model: OptionletModel::Normal,
                    volatility: vol,
                })
            },
        )
        .unwrap();
    let target_mkt = DatedCmsMarket::new(
        as_of,
        lengths,
        vec![idx_10y],
        ibor6m,
        planted
            .mdl_spreads
            .iter()
            .map(|r| vec![CmsBidAskSpread::mid_only(r[0]).unwrap()])
            .collect(),
        dummy_cf
            .into_iter()
            .zip(&planted.cap_floor_mdl_prices)
            .map(|(mut q, &p)| {
                q.market_price = p;
                q
            })
            .collect(),
        conv,
    )
    .unwrap();

    let res = calibrate_cms_sabr_and_reversion(
        &target_mkt,
        &atm,
        &fixings,
        &curve,
        &DayCounter::Act365Fixed,
        &[&fixings],
        &[&curve],
        &[&DayCounter::Act365Fixed],
        &curve,
        &DayCounter::Act365Fixed,
        &pricer,
        &vec![vec![1.0]; 3],
        CmsParamSpec::Free {
            initial: 0.02,
            lower: 0.0,
            upper: 0.25,
        },
        &[CmsTenorSabrSpec {
            beta: CmsParamSpec::Fixed(0.0),
            nu: CmsParamSpec::Free {
                initial: 0.30,
                lower: 0.05,
                upper: 1.5,
            },
            rho: CmsParamSpec::Free {
                initial: -0.05,
                lower: -0.90,
                upper: 0.90,
            },
        }],
        &CmsCalibrationConfig {
            calibration_type: CmsCalibrationType::OnSpreadAndCapFloor,
            method: CmsOptimizerMethod::HybridLbfgsbLm,
            max_iterations: 150,
            tolerance: 1e-10,
            rank_tolerance: 1e-6,
        },
    )
    .unwrap();
    assert!(res.weighted_error < 1e-6, "err={}", res.weighted_error);
    assert!((res.mean_reversion - true_rev).abs() < 2e-3);
    assert!((res.tenor_sabr[0].nu - true_nu).abs() < 2e-3);
    assert!((res.tenor_sabr[0].rho - true_rho).abs() < 2e-3);
    assert_eq!(res.tenor_sabr[0].beta, 0.0);
}

#[test]
fn cms_currency_date_signed_collar_and_checked_market_inputs() {
    let today = Date::from_ymd(2024, 5, 15).unwrap();
    let cal = Arc::new(BitsetCalendar::target());
    let index = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let fixings = IndexFixings::empty(&index);
    let curve = Curve::flat(today, 0.045);
    let clock = DayCounter::Act365Fixed;
    let atm = build_atm_matrix(today, &cal);
    let strike = DatedCapFloorStrike::Collar {
        cap: 0.06,
        floor: 0.06,
    };
    let mid = CmsBidAskSpread::mid_only(0.).unwrap();
    let market = |spread, strikes, market_price| {
        DatedCmsMarket::new(
            today,
            vec![Period::Years(1)],
            vec![make_eur_swap_index(10, &cal, &index)],
            index.clone(),
            vec![vec![spread]],
            vec![CmsCapFloorQuote {
                length_index: 0,
                swap_index_col: 0,
                strikes,
                market_price,
                weight: 1.,
            }],
            CmsSwapLegConvention {
                cms_tenor: Period::Months(6),
                ..Default::default()
            },
        )
    };
    let mkt = market(mid, strike, 0.).unwrap();
    let ibor = IndexMarket {
        as_of: today,
        history: &fixings,
        policy: Default::default(),
        forward: &curve,
        curve_clock: &clock,
    };
    let swaps = mkt.single_curve_swap_markets(&fixings, &curve, &clock, TodayFixing::UseIfKnown);
    let pricer = CmsMarketPricer::LinearTsr {
        vol_reference: today,
        vol_clock: clock.clone(),
        bounds: CmsRateBounds {
            lower: 1e-4,
            upper: 0.5,
            outside: CmsWingPolicy::QuantLibRateBound,
        },
        quadrature_order: 128,
    };
    let eval = |disc: &Curve| {
        mkt.evaluate(&ibor, &swaps, disc, &clock, &pricer, 0.03, |_, q| {
            Ok(atm
                .quote(q.exercise, q.swap_length, q.strike, true)
                .unwrap())
        })
        .unwrap()
    };
    let now = eval(&curve);
    let prior = eval(&Curve::flat(today.add_days(-365), 0.045));
    let df = (-0.045_f64).exp();
    assert!((prior.mdl_spreads[0][0] - now.mdl_spreads[0][0]).abs() < 1e-14);
    for (a, b) in [
        (now.spot_float_leg_npv[0], prior.spot_float_leg_npv[0]),
        (now.spot_float_leg_bps[0], prior.spot_float_leg_bps[0]),
        (
            now.mdl_spot_cms_leg_npv[0][0],
            prior.mdl_spot_cms_leg_npv[0][0],
        ),
        (now.cap_floor_mdl_prices[0], prior.cap_floor_mdl_prices[0]),
    ] {
        assert!((b - df * a).abs() < 2e-15);
    }
    // Equal-strike naked collar is the long CMS rate less the fixed strike.
    let collar = now.cap_floor_mdl_prices[0];
    assert!(collar < 0.);
    assert!(
        (collar + now.mdl_spot_cms_leg_npv[0][0] + 600. * now.spot_float_leg_bps[0]).abs() < 5e-14
    );
    market(mid, strike, collar).unwrap();
    assert!(matches!(
        market(mid, DatedCapFloorStrike::Cap(0.06), collar),
        Err(CmsMarketError::InvalidCapFloorQuote(0))
    ));
    for bid in [0.02, f64::NAN, f64::NEG_INFINITY] {
        assert!(matches!(
            market(CmsBidAskSpread { bid, ask: 0.01 }, strike, 0.),
            Err(CmsMarketError::InvalidMarket)
        ));
    }
    assert_eq!(CmsBidAskSpread::mid_only(f64::MAX).unwrap().mid(), f64::MAX);

    // Rebase at the first coupon date. A settlement-day coupon belongs to neither remaining leg.
    let pay = |m| {
        cal.try_adjust(
            mkt.spot_date().add_months(m, false),
            BusinessDayConvention::ModifiedFollowing,
        )
        .unwrap()
    };
    let settle = pay(6);
    let shifted = eval(&Curve::flat(settle, 0.045));
    let end = pay(12);
    let dt = clock.year_fraction(settle, end, None, None);
    assert!((shifted.spot_float_leg_npv[0] + (-0.045 * dt).exp_m1()).abs() < 2e-15);
    assert!(
        (shifted.cap_floor_mdl_prices[0]
            + shifted.mdl_spot_cms_leg_npv[0][0]
            + 600. * shifted.spot_float_leg_bps[0])
            .abs()
            < 5e-14
    );

    let mut sheet = now;
    sheet.err_spreads.clear();
    sheet.err_spot_cms_leg_npv[0].clear();
    sheet.err_fwd_cms_leg_npv[0][0] = f64::NAN;
    let w = [vec![1.]];
    assert!(matches!(
        sheet.weighted_spread_error(&w),
        Err(CmsMarketError::InvalidMarket)
    ));
    assert!(matches!(
        sheet.weighted_spot_npv_errors(&w),
        Err(CmsMarketError::InvalidMarket)
    ));
    assert!(matches!(
        sheet.weighted_fwd_npv_error(&w),
        Err(CmsMarketError::InvalidMarket)
    ));
    for e in [1.5e170, -1.5e-170] {
        sheet.err_spreads = vec![vec![e]];
        assert_eq!(sheet.weighted_spread_error(&w).unwrap(), e.abs());
    }
}

#[test]
fn atm_hagan_inverse_recovers_the_rising_branch_and_all_quote_jets() {
    use ql_ad::{Dual2, Jet1, Real, TapeScope, TapeVar};
    use ql_rates::SwaptionSabrCube;
    // The target can exceed the first turning point in alpha. A negative-vega
    // root of the same cubic is not a continuous calibration from zero.
    for (normal, f, expiry, beta, rho, nu, x) in [
        (false, 0.02_f64, 20., 1., -0.4, 1.2, 0.5),
        (true, 0.02, 20., 1., 0.8, 1.2, 1.),
        (true, 0.02, 0.5, 0.2, 0.1, 0.5, 1e-16),
        (false, 0.02, 1., 0.5, 0., 0., 1e-19),
        (false, 1e-14, 2., 0.5, -0.2, 0.2, 0.01),
    ] {
        let c0 = 1. + expiry * (2. - 3. * rho * rho) * nu * nu / 24.;
        let c1 = expiry * beta * rho * nu / 4.;
        let c2 = expiry
            * (if normal {
                beta * (beta - 2.)
            } else {
                (1. - beta) * (1. - beta)
            })
            / 24.;
        let scale = if normal { f } else { 1. };
        let m = f.powf(1. - beta);
        let target = scale * x * (c0 + x * (c1 + c2 * x));
        let slope = c0 + 2. * c1 * x + 3. * c2 * x * x;
        let alpha = m * x;
        let grad = m / (scale * slope);
        let gamma = -2. * m * (c1 + 3. * c2 * x) / (scale * scale * slope * slope * slope);
        let c = Dual2::<1>::from_value;
        let active = Dual2::variable(target, 0);
        let result =
            solve_sabr_alpha_from_atm(normal, c(f), expiry, active, c(beta), c(nu), c(rho))
                .unwrap();
        let cube =
            SwaptionSabrCube::alpha_from_atm_vol(c(f), expiry, active, beta, c(rho), c(nu), normal);
        let close =
            |z: f64, a: f64| assert!((z - a).abs() <= 2e-12 * a.abs(), "{z:.16e} vs {a:.16e}");
        let passive = solve_sabr_alpha_from_atm(normal, f, expiry, target, beta, nu, rho).unwrap();
        close(passive, alpha);
        for z in [result, cube] {
            close(z.val, alpha);
            close(z.d1[0], grad);
            close(z.d2[0][0], gamma);
        }
        // Differentiate the inverse cubic on the same rising branch.
        type J = Jet1<Jet1<Dual2<1>>>;
        let quote = J::variable(Jet1::variable(active));
        let c = J::from_f64;
        let nested =
            solve_sabr_alpha_from_atm(normal, c(f), expiry, quote, c(beta), c(nu), c(rho)).unwrap();
        let u = 2. * c1 + 6. * c2 * x;
        let third = m * (3. * u * u - 6. * c2 * slope) / (scale.powi(3) * slope.powi(5));
        let fourth = m * u * (60. * c2 * slope - 15. * u * u) / (scale.powi(4) * slope.powi(7));
        close(nested.dv.dv.d1[0], third);
        close(nested.dv.dv.d2[0][0], fourth);
        let guard = TapeScope::guard_with_hessian();
        let v = TapeScope::with_active(|t| t.input(target));
        let c = TapeVar::from_f64;
        let output =
            solve_sabr_alpha_from_atm(normal, c(f), expiry, v, c(beta), c(nu), c(rho)).unwrap();
        let (value, g, h) = guard.stop().unwrap().value_grad_and_hessian(&output, &[v]);
        close(value, alpha);
        close(g[0], grad);
        close(h[0][0], gamma);
    }
    let guard = TapeScope::guard();
    let c = TapeVar::from_f64;
    let target = TapeScope::with_active(|t| t.input(0.05));
    let before = TapeScope::with_active(|t| t.len());
    // Normal beta=1, F=.02, T=8 and nu=0 gives x−x³/3, maximum 2/3.
    assert!(solve_sabr_alpha_from_atm(true, c(0.02), 8., target, c(1.), c(0.), c(0.)).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    guard.stop();
}
