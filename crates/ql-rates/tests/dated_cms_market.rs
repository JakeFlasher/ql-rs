//! Integration tests for `DatedCmsMarket` and `CmsMarketCalibration`.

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

#[derive(Clone, Copy)]
struct FlatCurve {
    ref_date: Date,
    rate: f64,
}

impl YieldTermStructure<f64> for FlatCurve {
    fn reference_date(&self) -> Date {
        self.ref_date
    }
    fn discount_factor(&self, t: f64) -> f64 {
        (-self.rate * t).exp()
    }
    fn zero_rate(&self, _t: f64) -> f64 {
        self.rate
    }
    fn instantaneous_forward(&self, _t: f64) -> f64 {
        self.rate
    }
}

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
    let curve = FlatCurve {
        ref_date: as_of,
        rate: 0.045,
    };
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
    let curve = FlatCurve {
        ref_date: as_of,
        rate: 0.04,
    };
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

    let fit = calibrate_cms_sabr_and_reversion(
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
            calibration_type: CmsCalibrationType::OnSpreadAndCapFloor,
            method: CmsOptimizerMethod::HybridLbfgsbLm,
            max_iterations: 200,
            tolerance: 1e-12,
            rank_tolerance: 1e-6,
        },
    )
    .unwrap();

    assert!(fit.weighted_error < 1e-11, "err={}", fit.weighted_error);
    assert!((fit.mean_reversion - true_rev).abs() < 1e-6);
    assert!((fit.tenor_sabr[0].beta - true_beta).abs() < 1e-5);
    assert!((fit.tenor_sabr[0].nu - true_nu).abs() < 1e-5);
    assert!((fit.tenor_sabr[0].rho - true_rho).abs() < 1e-5);
    assert_eq!(fit.singular_values.len(), 4);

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
    let curve = FlatCurve {
        ref_date: as_of,
        rate: 0.05,
    };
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

    for cal_type in [
        CmsCalibrationType::OnSpread,
        CmsCalibrationType::OnPrice,
        CmsCalibrationType::OnForwardCmsPrice,
    ] {
        let res = calibrate_cms_cube_beta(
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
                method: CmsOptimizerMethod::HybridLbfgsbLm,
                max_iterations: 60,
                tolerance: 1e-8,
                rank_tolerance: 1e-6,
            },
        )
        .unwrap();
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
