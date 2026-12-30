use ql_ad::{Dual, Real, SimdTapeScope, TapeScope, TapeVar};
use ql_curves::{DiscountedIrsMultiHelper, IrsSwapInstrument, MultiCurveSystem};
use ql_time::{Date, DayCounter, Frequency};
use ql_xva::{
    BermudanSettlement, CamAmcBasisKind, CamBermudanSwaption, CamConstNotionalXccyFixedFloat,
    CamFxForward, CamFxOption, CamFxResetSwap, CamSingleNameCds, CamVanillaSwap,
    CamZeroCouponInflationSwap, CgXvaConfig, CgXvaCreditFactorSpec, CgXvaCsaSpec,
    CgXvaEnhancedOptions, CgXvaHazardCurveSpec, CgXvaInflationFactorSpec, CgXvaKvaSpec,
    CgXvaMarketExtensions, CgXvaMarketInputs, CgXvaParPullback, CgXvaTradeSpec, CgXvaWwrSpec,
    CgXvaZeroCurveSpec, DifferentialSurrogateConfig, DynamicCapitalKvaError,
    DynamicCapitalKvaOptions, DynamicCapitalKvaSpec, DynamicCvaCapitalMethod, DynamicCvaHedgeSpec,
    DynamicInfJyOverlay, DynamicInfJyZciisTrade, DynamicInternalModelRwaSpec,
    DynamicLeverageExposureMode, MvaDimMode, SaCvaHedgeKindV16, SaCvaHedgeRecognitionV16,
    SaCvaHedgeV16, SaCvaInputV16, SaCvaRiskClassV16, SaCvaSpecV16, SaCvaTenorV16,
    SaCvaWorkspaceV16, SmoothClampMode, SurrogateAdjointMode, XccyLegKind, build_t0_ba_cva_spec,
    build_t0_sa_ccr_netting_set, build_t0_sa_ccr_netting_set_with_bermudan_marks,
    prepare_sa_cva_v16, try_compute_ba_cva_capital_with_hedge_rw,
    try_compute_cg_xva_enhanced_simd_aad_greeks, try_compute_dynamic_capital_kva_simd_aad,
    try_compute_sa_ccr_ead, try_evaluate_basel_endgame, try_evaluate_cg_xva_enhanced,
    try_evaluate_dynamic_capital_kva, try_evaluate_sa_cva_v16, try_fit_differential_cva_surrogate,
};

fn assert_close(actual: f64, expected: f64, rel_tol: f64, abs_tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    let bound = abs_tol.max(rel_tol * expected.abs().max(actual.abs()));
    assert!(
        diff <= bound,
        "{label}: actual={actual:.15e}, expected={expected:.15e}, diff={diff:.3e}, bound={bound:.3e}"
    );
}

fn usd_eur_market() -> CgXvaMarketInputs<f64> {
    CgXvaMarketInputs {
        reference_date: Date::from_ymd(2025, 1, 2).unwrap(),
        zero_curves: vec![
            CgXvaZeroCurveSpec {
                ccy: "USD".into(),
                pillar_times: vec![0.5, 1.0, 2.0, 5.0, 10.0],
                zero_rates: vec![0.043, 0.041, 0.039, 0.038, 0.037],
            },
            CgXvaZeroCurveSpec {
                ccy: "EUR".into(),
                pillar_times: vec![0.5, 1.0, 2.0, 5.0, 10.0],
                zero_rates: vec![0.028, 0.027, 0.026, 0.025, 0.024],
            },
        ],
        ir_reversions: vec![0.05, 0.04],
        ir_vols: vec![0.012, 0.009],
        fx_spots: vec![1.10],
        fx_vols: vec![0.10],
        correlation: vec![
            vec![1.0, 0.40, -0.20],
            vec![0.40, 1.0, 0.25],
            vec![-0.20, 0.25, 1.0],
        ],
        cpty_hazard: CgXvaHazardCurveSpec {
            pillar_times: vec![1.0, 3.0, 5.0],
            hazard_rates: vec![0.018, 0.022, 0.026],
        },
        own_hazard: CgXvaHazardCurveSpec {
            pillar_times: vec![1.0, 3.0, 5.0],
            hazard_rates: vec![0.008, 0.010, 0.012],
        },
        lgd_counterparty: 0.60,
        lgd_own: 0.60,
        funding_borrow_spread: 0.006,
        funding_lend_spread: 0.003,
        im_funding_spread: 0.005,
        csa_threshold: None,
    }
}

fn wwr_extensions(
    cpty_vol: f64,
    own_vol: f64,
    rho_ir0_cpty: f64,
    rho_ir0_own: f64,
) -> CgXvaMarketExtensions<f64> {
    let cr_factors = vec![
        CgXvaCreditFactorSpec {
            ccy_idx: 0,
            reversion: 0.06,
            vol: cpty_vol,
            hazard_curve: CgXvaHazardCurveSpec {
                pillar_times: vec![1.0, 3.0, 5.0],
                hazard_rates: vec![0.018, 0.022, 0.026],
            },
        },
        CgXvaCreditFactorSpec {
            ccy_idx: 0,
            reversion: 0.05,
            vol: own_vol,
            hazard_curve: CgXvaHazardCurveSpec {
                pillar_times: vec![1.0, 3.0, 5.0],
                hazard_rates: vec![0.008, 0.010, 0.012],
            },
        },
    ];
    let full_corr = vec![
        vec![1.00, 0.40, -0.20, rho_ir0_cpty, rho_ir0_own],
        vec![0.40, 1.00, 0.25, 0.15 * rho_ir0_cpty, 0.10 * rho_ir0_own],
        vec![-0.20, 0.25, 1.00, -0.15 * rho_ir0_cpty, -0.10 * rho_ir0_own],
        vec![
            rho_ir0_cpty,
            0.15 * rho_ir0_cpty,
            -0.15 * rho_ir0_cpty,
            1.00,
            0.20,
        ],
        vec![
            rho_ir0_own,
            0.10 * rho_ir0_own,
            -0.10 * rho_ir0_own,
            0.20,
            1.00,
        ],
    ];
    CgXvaMarketExtensions::default()
        .with_credit_factors(cr_factors)
        .with_full_correlation(full_corr)
}

fn usd_swap(notional: f64, fixed_rate: f64, end_years: usize, is_payer: bool) -> CgXvaTradeSpec {
    let payment_times: Vec<f64> = (1..=end_years).map(|k| k as f64).collect();
    let accruals = vec![1.0; end_years];
    CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
        ccy_idx: 0,
        notional,
        fixed_rate,
        start_time: 0.0,
        payment_times,
        accruals,
        is_payer,
    })
}

fn eur_swap(notional: f64, fixed_rate: f64, is_payer: bool) -> CgXvaTradeSpec {
    CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
        ccy_idx: 1,
        notional,
        fixed_rate,
        start_time: 0.5,
        payment_times: vec![1.5, 2.5, 3.5],
        accruals: vec![1.0, 1.0, 1.0],
        is_payer,
    })
}

fn multiccy_capital_portfolio() -> Vec<CgXvaTradeSpec> {
    vec![
        usd_swap(6_000_000.0, 0.036, 4, true),
        eur_swap(3_500_000.0, 0.025, false),
        CgXvaTradeSpec::FxForward(CamFxForward::from_strike(1, 2_500_000.0, 1.11, 2.0, true)),
        CgXvaTradeSpec::FxOption(CamFxOption::call(1, 2_000_000.0, 1.12, 2.0, true)),
        CgXvaTradeSpec::ConstNotionalXccy(CamConstNotionalXccyFixedFloat {
            foreign_ccy_idx: 1,
            domestic_notional: 3_100_000.0,
            foreign_notional: 3_000_000.0,
            start_time: 0.5,
            payment_times: vec![1.5, 2.5, 3.5],
            accruals: vec![1.0, 1.0, 1.0],
            domestic_leg: XccyLegKind::Floating { spread: 0.001 },
            foreign_leg: XccyLegKind::Fixed { rate: 0.027 },
            receive_foreign_leg: true,
            exchange_initial_notional: true,
            exchange_final_notional: true,
        }),
    ]
}

fn scale_trades(trades: &[CgXvaTradeSpec], lambda: f64) -> Vec<CgXvaTradeSpec> {
    trades
        .iter()
        .map(|tr| match tr {
            CgXvaTradeSpec::VanillaSwap(s) => {
                let mut c = s.clone();
                c.notional *= lambda;
                CgXvaTradeSpec::VanillaSwap(c)
            }
            CgXvaTradeSpec::FxForward(f) => {
                let mut c = f.clone();
                c.foreign_notional *= lambda;
                c.domestic_notional *= lambda;
                CgXvaTradeSpec::FxForward(c)
            }
            CgXvaTradeSpec::FxOption(o) => {
                let mut c = o.clone();
                c.foreign_notional *= lambda;
                CgXvaTradeSpec::FxOption(c)
            }
            CgXvaTradeSpec::ConstNotionalXccy(x) => {
                let mut c = x.clone();
                c.domestic_notional *= lambda;
                c.foreign_notional *= lambda;
                CgXvaTradeSpec::ConstNotionalXccy(c)
            }
            CgXvaTradeSpec::BermudanSwaption(b) => {
                let mut c = b.clone();
                c.notional *= lambda;
                CgXvaTradeSpec::BermudanSwaption(c)
            }
            CgXvaTradeSpec::MtmResetXccy(x) => {
                let mut c = x.clone();
                c.foreign_notional *= lambda;
                CgXvaTradeSpec::MtmResetXccy(c)
            }
            CgXvaTradeSpec::Zciis(z) => {
                let mut c = z.clone();
                c.notional *= lambda;
                CgXvaTradeSpec::Zciis(c)
            }
            CgXvaTradeSpec::Cds(cds) => {
                let mut c = cds.clone();
                c.notional *= lambda;
                CgXvaTradeSpec::Cds(c)
            }
        })
        .collect()
}

fn lift_market<const N: usize>(m: &CgXvaMarketInputs<f64>) -> CgXvaMarketInputs<Dual<N>> {
    constant_market(m)
}

fn constant_market<T: Real>(m: &CgXvaMarketInputs<f64>) -> CgXvaMarketInputs<T> {
    let lv = |v: &[f64]| v.iter().map(|&x| T::from_f64(x)).collect();
    CgXvaMarketInputs {
        reference_date: m.reference_date,
        zero_curves: m
            .zero_curves
            .iter()
            .map(|c| CgXvaZeroCurveSpec {
                ccy: c.ccy.clone(),
                pillar_times: c.pillar_times.clone(),
                zero_rates: lv(&c.zero_rates),
            })
            .collect(),
        ir_reversions: m.ir_reversions.clone(),
        ir_vols: m.ir_vols.clone(),
        fx_spots: lv(&m.fx_spots),
        fx_vols: m.fx_vols.clone(),
        correlation: m.correlation.clone(),
        cpty_hazard: CgXvaHazardCurveSpec {
            pillar_times: m.cpty_hazard.pillar_times.clone(),
            hazard_rates: lv(&m.cpty_hazard.hazard_rates),
        },
        own_hazard: CgXvaHazardCurveSpec {
            pillar_times: m.own_hazard.pillar_times.clone(),
            hazard_rates: lv(&m.own_hazard.hazard_rates),
        },
        lgd_counterparty: T::from_f64(m.lgd_counterparty),
        lgd_own: T::from_f64(m.lgd_own),
        funding_borrow_spread: T::from_f64(m.funding_borrow_spread),
        funding_lend_spread: T::from_f64(m.funding_lend_spread),
        im_funding_spread: T::from_f64(m.im_funding_spread),
        csa_threshold: m.csa_threshold.map(T::from_f64),
    }
}

fn lift_ext<const N: usize>(e: &CgXvaMarketExtensions<f64>) -> CgXvaMarketExtensions<Dual<N>> {
    let lv = |v: &[f64]| v.iter().map(|&x| Dual::<N>::from_value(x)).collect();
    CgXvaMarketExtensions {
        ir_lgm_grids: e.ir_lgm_grids.clone(),
        inflation_factors: Vec::new(),
        credit_factors: e
            .credit_factors
            .iter()
            .map(|c| CgXvaCreditFactorSpec {
                ccy_idx: c.ccy_idx,
                reversion: c.reversion,
                vol: c.vol,
                hazard_curve: CgXvaHazardCurveSpec {
                    pillar_times: c.hazard_curve.pillar_times.clone(),
                    hazard_rates: lv(&c.hazard_curve.hazard_rates),
                },
            })
            .collect(),
        full_correlation: e.full_correlation.clone(),
        swaption_vega_par_specs: e.swaption_vega_par_specs.clone(),
    }
}

fn lift_csa<const N: usize>(c: &CgXvaCsaSpec<f64>) -> CgXvaCsaSpec<Dual<N>> {
    CgXvaCsaSpec {
        mpor_steps: c.mpor_steps,
        threshold_call: Dual::from_value(c.threshold_call),
        threshold_post: Dual::from_value(c.threshold_post),
        mta_call: Dual::from_value(c.mta_call),
        mta_post: Dual::from_value(c.mta_post),
        independent_amount: Dual::from_value(c.independent_amount),
        csa_spread: Dual::from_value(c.csa_spread),
        mta_smooth_eps: c.mta_smooth_eps,
        include_mpor_cashflow_gap: c.include_mpor_cashflow_gap,
    }
}

fn lift_cap<const N: usize>(s: &DynamicCapitalKvaSpec<f64>) -> DynamicCapitalKvaSpec<Dual<N>> {
    let im = match s.internal_model_rwa {
        DynamicInternalModelRwaSpec::StandardizedOnly => {
            DynamicInternalModelRwaSpec::StandardizedOnly
        }
        DynamicInternalModelRwaSpec::ExplicitRiskWeight {
            ccr_rw_model,
            cva_rwa_scale,
        } => DynamicInternalModelRwaSpec::ExplicitRiskWeight {
            ccr_rw_model: Dual::from_value(ccr_rw_model),
            cva_rwa_scale: Dual::from_value(cva_rwa_scale),
        },
        DynamicInternalModelRwaSpec::IrbVasicek {
            pd,
            lgd,
            ead_imm_scale,
            include_cva_rwa,
        } => DynamicInternalModelRwaSpec::IrbVasicek {
            pd: Dual::from_value(pd),
            lgd: Dual::from_value(lgd),
            ead_imm_scale: Dual::from_value(ead_imm_scale),
            include_cva_rwa,
        },
    };
    let hedges = s
        .cva_hedges
        .iter()
        .map(|h| match h {
            DynamicCvaHedgeSpec::SingleNameCdsDeltaRatio {
                ratio,
                ba_cva_hedge_correlation,
            } => DynamicCvaHedgeSpec::SingleNameCdsDeltaRatio {
                ratio: Dual::from_value(*ratio),
                ba_cva_hedge_correlation: *ba_cva_hedge_correlation,
            },
            DynamicCvaHedgeSpec::SingleNameCdsFixed {
                notional,
                maturity,
                recovery_rate,
                tenor,
                reference_rw,
                ba_cva_hedge_correlation,
            } => DynamicCvaHedgeSpec::SingleNameCdsFixed {
                notional: Dual::from_value(*notional),
                maturity: *maturity,
                recovery_rate: *recovery_rate,
                tenor: *tenor,
                reference_rw: Dual::from_value(*reference_rw),
                ba_cva_hedge_correlation: *ba_cva_hedge_correlation,
            },
            DynamicCvaHedgeSpec::InterestRateDeltaRatio { ccy_idx, ratio } => {
                DynamicCvaHedgeSpec::InterestRateDeltaRatio {
                    ccy_idx: *ccy_idx,
                    ratio: Dual::from_value(*ratio),
                }
            }
            DynamicCvaHedgeSpec::FxDeltaRatio {
                foreign_ccy_idx,
                ratio,
            } => DynamicCvaHedgeSpec::FxDeltaRatio {
                foreign_ccy_idx: *foreign_ccy_idx,
                ratio: Dual::from_value(*ratio),
            },
        })
        .collect();
    DynamicCapitalKvaSpec {
        hurdle_rate: Dual::from_value(s.hurdle_rate),
        capital_funding_spread: Dual::from_value(s.capital_funding_spread),
        cet1_plus_buffers_ratio: Dual::from_value(s.cet1_plus_buffers_ratio),
        output_floor_ratio: Dual::from_value(s.output_floor_ratio),
        leverage_ratio_min: Dual::from_value(s.leverage_ratio_min),
        ccr_sa_risk_weight: Dual::from_value(s.ccr_sa_risk_weight),
        cva_sa_sector: s.cva_sa_sector,
        cva_sa_quality: s.cva_sa_quality,
        cva_ba_risk_weight: Dual::from_value(s.cva_ba_risk_weight),
        cva_static_risk_weight: Dual::from_value(s.cva_static_risk_weight),
        sa_cva_m_cva: s.sa_cva_m_cva,
        saccr_alpha: s.saccr_alpha,
        saccr_ir_option_shift: s.saccr_ir_option_shift,
        saccr_credit_sf: s.saccr_credit_sf,
        saccr_nica: Dual::from_value(s.saccr_nica),
        saccr_mode: s.saccr_mode,
        cva_capital_method: s.cva_capital_method,
        internal_model_rwa: im,
        leverage_exposure_mode: s.leverage_exposure_mode,
        smooth_mode: s.smooth_mode,
        surrogate: s.surrogate.clone(),
        fungible_reserve_fraction: Dual::from_value(s.fungible_reserve_fraction),
        fca_cva_deduction_weight: Dual::from_value(s.fca_cva_deduction_weight),
        fca_kva_deduction_weight: Dual::from_value(s.fca_kva_deduction_weight),
        cva_hedges: hedges,
        legacy_trade_addons: s.legacy_trade_addons.clone(),
    }
}

fn bootstrap_usd_eur_system(
    ref_date: Date,
    usd_quotes: &[f64; 4],
    eur_quotes: &[f64; 4],
) -> MultiCurveSystem {
    let tenors_years = [1, 2, 3, 5];
    let dc = DayCounter::Act365Fixed;
    let mut helpers = Vec::with_capacity(8);
    for (i, &yrs) in tenors_years.iter().enumerate() {
        let end = Date::from_ymd(2025 + yrs, 1, 2).unwrap();
        helpers.push(DiscountedIrsMultiHelper::new(
            0,
            0,
            IrsSwapInstrument {
                start: ref_date,
                end,
                fixed_rate: usd_quotes[i],
                frequency: Frequency::Annual,
                day_counter: dc.clone(),
            },
        ));
    }
    for (i, &yrs) in tenors_years.iter().enumerate() {
        let end = Date::from_ymd(2025 + yrs, 1, 2).unwrap();
        helpers.push(DiscountedIrsMultiHelper::new(
            1,
            1,
            IrsSwapInstrument {
                start: ref_date,
                end,
                fixed_rate: eur_quotes[i],
                frequency: Frequency::Annual,
                day_counter: dc.clone(),
            },
        ));
    }
    MultiCurveSystem::from_helpers(ref_date, 2, &helpers)
        .expect("bootstrap USD/EUR MultiCurveSystem")
}

fn market_from_multicurve(ref_date: Date, sys: &MultiCurveSystem) -> CgXvaMarketInputs<f64> {
    let to_spec = |ccy: &str, idx: usize| {
        let c = &sys.curves[idx];
        let zero_rates: Vec<f64> = c
            .times
            .iter()
            .zip(&c.discounts)
            .map(|(&t, &df)| -df.ln() / t)
            .collect();
        CgXvaZeroCurveSpec {
            ccy: ccy.into(),
            pillar_times: c.times.clone(),
            zero_rates,
        }
    };
    let mut m = usd_eur_market();
    m.reference_date = ref_date;
    m.zero_curves = vec![to_spec("USD", 0), to_spec("EUR", 1)];
    m
}

// ===========================================================================
// Exact t=0 Regulatory Snapshot Parity + Differential-Surrogate
// CVA Sensitivities vs CgXvaEngine AAD
// ===========================================================================

#[test]
fn cre31_dynamic_risk_weight_uses_current_irb_on_every_exposure_date() {
    let evaluate = |pd, lgd| {
        let mut cap = DynamicCapitalKvaSpec::basel_endgame_default(0.10);
        cap.cva_capital_method = DynamicCvaCapitalMethod::BaCva;
        cap.internal_model_rwa = DynamicInternalModelRwaSpec::IrbVasicek {
            pd,
            lgd,
            ead_imm_scale: 1.,
            include_cva_rwa: false,
        };
        try_evaluate_dynamic_capital_kva(
            &CgXvaConfig::default().with_paths(16),
            &usd_eur_market(),
            &CgXvaMarketExtensions::default(),
            &DynamicCapitalKvaOptions::new(cap),
            &[usd_swap(1e6, 0.03, 3, true)],
            &[0., 2.],
        )
    };
    let r = evaluate(0.01, 0.45).unwrap();
    let snap = r.t0_snapshot.unwrap();
    // Independent CRE31.5 values at M = 3 and M = 1.
    let weights = [0.9866294131213846, 0.7327838163179017];
    assert_close(
        snap.rwa_model / snap.sa_ccr.ead,
        weights[0],
        5e-14,
        0.,
        "t0 IRB",
    );
    for (i, rw) in weights.into_iter().enumerate() {
        assert_close(
            r.expected_rwa_model_profile[i] / r.expected_ead_profile[i],
            rw,
            5e-14,
            0.,
            "path IRB",
        );
    }
    assert_eq!(
        evaluate(0.01, 0.).unwrap().expected_rwa_model_profile,
        [0., 0.]
    );
    assert!(matches!(
        evaluate(1e-12, 0.45),
        Err(DynamicCapitalKvaError::InvalidConfig(_))
    ));
}

#[test]
fn cre52_fx_option_delta_is_invariant_to_the_foreign_currency_unit() {
    let cfg = CgXvaConfig::default().with_paths(16);
    let ext = CgXvaMarketExtensions::default();
    let opt = DynamicCapitalKvaOptions::new(DynamicCapitalKvaSpec::basel_endgame_default(0.10));
    for scale in [1., 1e-14] {
        let mut market = usd_eur_market();
        market.fx_spots[0] *= scale;
        let trades = [CgXvaTradeSpec::FxOption(CamFxOption::call(
            1,
            1_000_000. / scale,
            1.24 * scale,
            2.,
            true,
        ))];
        let ns = build_t0_sa_ccr_netting_set(&market, &ext, &opt, &trades, cfg.mpor_years).unwrap();
        let reference = try_compute_sa_ccr_ead(&ns).unwrap();
        let r = try_evaluate_dynamic_capital_kva(&cfg, &market, &ext, &opt, &trades, &[0., 0.25])
            .unwrap();
        assert_close(
            r.t0_snapshot.unwrap().sa_ccr.add_on_fx,
            reference.add_on_fx,
            5e-14,
            0.,
            "FX option",
        );
    }
}

#[test]
fn cre52_signed_swaps_and_forward_cds_preserve_risk() {
    let market = usd_eur_market();
    let ext = wwr_extensions(0.01, 0.008, 0.25, -0.15);
    let cfg = CgXvaConfig::default().with_paths(32);
    let cap = DynamicCapitalKvaSpec::basel_endgame_default(0.10);
    let sf = cap.saccr_credit_sf;
    let opt = DynamicCapitalKvaOptions::new(cap);
    let evaluate = |notional| {
        let trades = [
            usd_swap(1_000_000., 0.04, 3, true),
            usd_swap(-1_000_000., 0.04, 3, true),
            CgXvaTradeSpec::Cds(CamSingleNameCds {
                cr_idx: 0,
                ccy_idx: 0,
                notional,
                spread: 0.012,
                recovery_rate: 0.40,
                start_time: 1.,
                payment_times: vec![2., 3.],
                accruals: vec![1., 1.],
                buy_protection: true,
            }),
        ];
        let ns = build_t0_sa_ccr_netting_set(&market, &ext, &opt, &trades, cfg.mpor_years).unwrap();
        let standalone = try_compute_sa_ccr_ead(&ns).unwrap();
        let result = try_evaluate_dynamic_capital_kva(
            &cfg,
            &market,
            &ext,
            &opt,
            &trades,
            &[0.5, 1., 2., 3.],
        )
        .unwrap();
        let dynamic = result.t0_snapshot.unwrap().sa_ccr;
        for r in [standalone, dynamic] {
            assert_eq!(r.add_on_ir, 0.);
            let sd = ((-0.05_f64).exp() - (-0.15_f64).exp()) / 0.05;
            assert_close(
                r.add_on_credit,
                sf * notional * sd,
                1e-14,
                0.,
                "forward CDS",
            );
        }
        let sd = ((-0.025_f64).exp() - (-0.125_f64).exp()) / 0.05;
        assert_close(
            result.expected_addon_profile[0],
            sf * notional * sd,
            1e-14,
            0.,
            "CDS before start",
        );
        [standalone.add_on_credit, dynamic.add_on_credit]
    };
    evaluate(1e-200);
    let plus = evaluate(1_000_100.);
    let minus = evaluate(999_900.);
    for (p, m) in plus.into_iter().zip(minus) {
        let unit = sf * ((-0.05_f64).exp() - (-0.15_f64).exp()) / 0.05;
        assert_close(
            (p - m) / 200.,
            unit,
            1e-11,
            1e-14,
            "true CDS notional sensitivity",
        );
    }
}

#[test]
fn cre52_cap_preserves_actual_lev30_and_reverse_sensitivities() {
    let market = usd_eur_market();
    let ext = CgXvaMarketExtensions::default();
    let cfg = CgXvaConfig::default().with_paths(16).with_mpor_years(0.04);
    let trades = [
        CgXvaTradeSpec::FxForward(CamFxForward::from_strike(1, 1_000_000., 1.05, 2., true)),
        CgXvaTradeSpec::FxOption(CamFxOption::call(1, 500_000., 1.12, 2., true)),
    ];
    let times = [0.25, 0.5, 1., 1.5];
    let csa = CgXvaCsaSpec::zero_threshold(0).with_thresholds(1e9, 1e9);
    for (leverage, lr_min) in [
        (DynamicLeverageExposureMode::default(), 0.),
        (DynamicLeverageExposureMode::default(), 0.35),
        (DynamicLeverageExposureMode::DirectRcPlusPfe, 0.35),
    ] {
        let mut cap = DynamicCapitalKvaSpec::basel_endgame_default(0.10);
        cap.cva_capital_method = DynamicCvaCapitalMethod::BaCva;
        cap.saccr_nica = 2_500.;
        cap.leverage_exposure_mode = leverage;
        cap.leverage_ratio_min = lr_min;
        let opt = DynamicCapitalKvaOptions::new(cap.clone()).with_csa(csa.clone());
        let aad = try_compute_dynamic_capital_kva_simd_aad(
            &cfg, &market, &ext, &opt, &trades, &times, None,
        )
        .unwrap();
        let t0 = aad.valuation.t0_snapshot.as_ref().unwrap();
        let mut unmargined =
            build_t0_sa_ccr_netting_set(&market, &ext, &opt, &trades, cfg.mpor_years).unwrap();
        unmargined.is_margined = false;
        unmargined.collateral = cap.saccr_nica;
        let reference = try_compute_sa_ccr_ead(&unmargined).unwrap();
        assert_close(t0.sa_ccr.ead, reference.ead, 1e-13, 1e-9, "capped EAD");
        assert_close(t0.sa_ccr.rc, reference.rc, 1e-13, 1e-9, "capped RC");
        let lr = match leverage {
            DynamicLeverageExposureMode::DirectRcPlusPfe => reference.rc + reference.pfe,
            _ => 1.4 * (aad.valuation.t0_mtm.max(0.) + 0.3 * reference.add_on_fx),
        };
        assert_close(t0.leverage_exposure, lr, 1e-13, 1e-9, "leverage basis");
        let mut m = lift_market::<3>(&market);
        m.fx_spots[0] = Dual::variable(market.fx_spots[0], 0);
        m.zero_curves[0].zero_rates[2] = Dual::variable(market.zero_curves[0].zero_rates[2], 1);
        let mut d = lift_cap::<3>(&cap);
        d.saccr_nica = Dual::variable(cap.saccr_nica, 2);
        let dual = try_evaluate_dynamic_capital_kva(
            &cfg,
            &m,
            &lift_ext(&ext),
            &DynamicCapitalKvaOptions::new(d).with_csa(lift_csa(&csa)),
            &trades,
            &times,
        )
        .unwrap();
        let g = &aad.kva_gradients;
        let slopes = [
            g.ext.base.d_fx_spots[0],
            g.ext.base.d_zero_rates[0][2],
            g.capital.d_saccr_nica,
        ];
        for (slope, expected) in slopes.into_iter().zip(dual.kva.d) {
            assert_close(slope, expected, 1e-9, 1e-8, "binding KVA SIMD vs Dual");
        }
    }
}

#[test]
fn cre52_offsetting_ir_buckets_preserve_static_and_dynamic_addons_across_scales() {
    let market = usd_eur_market();
    let cfg = CgXvaConfig::default().with_paths(16).with_mpor_years(0.04);
    let ext = CgXvaMarketExtensions::default();
    let mut cap = DynamicCapitalKvaSpec::basel_endgame_default(0.10);
    cap.cva_capital_method = DynamicCvaCapitalMethod::BaCva;
    cap.smooth_mode = SmoothClampMode::Exact;
    for margined in [true, false] {
        let mut opt = DynamicCapitalKvaOptions::new(cap.clone()).with_euler_allocation(true);
        if margined {
            opt = opt.with_csa(CgXvaCsaSpec::zero_threshold(0));
        }
        let bucket =
            |e: f64| -(-0.05 * e).exp_m1() / 0.05 * if margined { 0.3 } else { e.min(1.).sqrt() };
        let a = bucket(0.5);
        let b = bucket(2.);
        let unit = 0.005 * (a * a + b * b - 1.4 * a * b).sqrt();
        let mut baseline = None;
        for notional in [1., 1e-200, 1e155, 1e200] {
            let trades = [(0.5, true), (2., false)].map(|(e, is_payer)| {
                CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
                    ccy_idx: 0,
                    notional,
                    fixed_rate: 0.03,
                    start_time: 0.,
                    payment_times: vec![e],
                    accruals: vec![e],
                    is_payer,
                })
            });
            let ns =
                build_t0_sa_ccr_netting_set(&market, &ext, &opt, &trades, cfg.mpor_years).unwrap();
            let standalone = ql_xva::try_compute_sa_ccr_ead_v16(&ns)
                .unwrap()
                .report
                .add_on_ir;
            let aad = try_compute_dynamic_capital_kva_simd_aad(
                &cfg,
                &market,
                &ext,
                &opt,
                &trades,
                &[0., 0.25],
                None,
            )
            .unwrap();
            let dynamic = &aad.valuation;
            let unit_totals = [
                dynamic.mva / notional,
                dynamic.kva / notional,
                dynamic
                    .trade_allocations
                    .iter()
                    .map(|t| t.mva / notional)
                    .sum::<f64>(),
                dynamic
                    .trade_allocations
                    .iter()
                    .map(|t| t.kva / notional)
                    .sum::<f64>(),
                aad.total_xva_gradients.ext.base.d_im_funding_spread / notional,
                aad.total_xva_gradients.ext.base.d_zero_rates[0][0] / notional,
                aad.kva_gradients.ext.base.d_zero_rates[0][0] / notional,
            ];
            let reference = baseline.get_or_insert(unit_totals);
            assert!(reference[0] > 0.);
            assert_close(unit_totals[2], unit_totals[0], 1e-12, 0., "Euler MVA");
            assert_close(unit_totals[3], unit_totals[1], 1e-12, 0., "Euler KVA");
            for (v, &expected) in unit_totals.iter().zip(reference.iter()) {
                assert_close(*v, expected, 1e-12, 0., "per-unit value and adjoint");
            }
            let snap = dynamic.t0_snapshot.as_ref().unwrap();
            let scva = cap.cva_ba_risk_weight
                * (-(-0.05_f64 * 1.25).exp_m1() / 0.05)
                * (snap.sa_ccr.ead / 1.4);
            for capital in [snap.ba_cva_capital, dynamic.expected_ba_cva_profile[0]] {
                assert_close(
                    capital / notional,
                    0.65 * scva / notional,
                    1e-13,
                    0.,
                    "unhedged BA-CVA per unit",
                );
            }
            for addon in [
                standalone,
                snap.sa_ccr.add_on_ir,
                dynamic.expected_addon_profile[0],
            ] {
                assert_close(
                    addon / notional,
                    unit,
                    1e-13,
                    0.,
                    "CRE52.57 per-unit IR add-on",
                );
            }
        }
    }
}

#[test]
fn dynamic_hedged_cva_preserves_scale_and_risk_in_the_capital_consumer() {
    let market = usd_eur_market();
    let ext = CgXvaMarketExtensions::default();
    let cfg = CgXvaConfig::default().with_paths(16);
    let times = [0., 0.25, 1.];
    for mode in [
        SmoothClampMode::Exact,
        SmoothClampMode::HomogeneousSmoothC2 { rel_eps: 0.005 },
        SmoothClampMode::SmoothC2 { eps: 0.01 },
    ] {
        let mut baseline = None;
        for n in [1., 1e-300, 1e-200, 1e200, 1e300] {
            let trades = [usd_swap(n, 0.03, 2, true)];
            let mut cap = DynamicCapitalKvaSpec::basel_endgame_default(0.10);
            cap.smooth_mode = mode;
            cap.cva_hedges = vec![
                DynamicCvaHedgeSpec::SingleNameCdsDeltaRatio {
                    ratio: 0.35,
                    ba_cva_hedge_correlation: 0.8,
                },
                DynamicCvaHedgeSpec::SingleNameCdsFixed {
                    notional: n * 0.02,
                    maturity: 3.,
                    recovery_rate: 0.4,
                    tenor: SaCvaTenorV16::Y3,
                    reference_rw: 0.02,
                    ba_cva_hedge_correlation: 0.6,
                },
            ];
            let opt = DynamicCapitalKvaOptions::new(cap.clone());
            let aad = try_compute_dynamic_capital_kva_simd_aad(
                &cfg, &market, &ext, &opt, &trades, &times, None,
            )
            .unwrap();
            let r = &aad.valuation;
            let snap = r.t0_snapshot.as_ref().unwrap();
            let mut dm = lift_market::<1>(&market);
            dm.zero_curves[0].zero_rates[0] =
                Dual::variable(market.zero_curves[0].zero_rates[0], 0);
            let dual = try_evaluate_dynamic_capital_kva(
                &cfg,
                &dm,
                &lift_ext(&ext),
                &DynamicCapitalKvaOptions::new(lift_cap(&cap)),
                &trades,
                &times,
            )
            .unwrap();
            let adj = aad.kva_gradients.ext.base.d_zero_rates[0][0];
            assert_close(
                adj,
                dual.kva.d[0],
                1e-8,
                1e-13 * n,
                "scaled SA-CVA KVA adjoint",
            );
            let values = [
                snap.sa_cva_capital,
                r.expected_sa_cva_profile[0],
                snap.ba_cva_capital,
                r.kva,
                adj,
            ];
            assert!(values.iter().all(|v| v.is_finite()));
            if !matches!(mode, SmoothClampMode::SmoothC2 { .. }) {
                let reference = baseline.get_or_insert(values);
                for (v, &expected) in values.iter().zip(reference.iter()) {
                    assert_close(*v / n, expected, 1e-10, 1e-15, "degree-one capital scaling");
                }
                let ref_spec = build_t0_ba_cva_spec(&cap, snap.sa_ccr.ead, 2., 0.02);
                let ba = try_compute_ba_cva_capital_with_hedge_rw(&ref_spec).unwrap();
                assert_close(
                    snap.ba_cva_capital,
                    ba.report.capital_charge,
                    1e-13,
                    0.,
                    "hedged BA-CVA",
                );
                assert!(snap.sa_cva_capital > 0.);
            }
        }
    }
}

#[test]
fn requesting_euler_keeps_fixed_cds_hedge_risk_across_cash_units() {
    type D = ql_ad::Dual2<1>;
    let market = constant_market::<D>(&usd_eur_market());
    let cfg = CgXvaConfig::default().with_paths(8);
    for n in [2_f64.powi(-450), 1., 2_f64.powi(450)] {
        let mut cap = DynamicCapitalKvaSpec::basel_endgame_default(D::from_value(0.1));
        cap.cva_hedges
            .push(DynamicCvaHedgeSpec::SingleNameCdsFixed {
                notional: D::variable(n * 0.02, 0),
                maturity: 3.,
                recovery_rate: 0.4,
                tenor: SaCvaTenorV16::Y3,
                reference_rw: D::from_value(0.02),
                ba_cva_hedge_correlation: 0.6,
            });
        let value = |euler| {
            try_evaluate_dynamic_capital_kva(
                &cfg,
                &market,
                &Default::default(),
                &DynamicCapitalKvaOptions::new(cap.clone())
                    .with_euler_allocation(euler)
                    .with_record_t0_snapshot(false),
                &[usd_swap(n, 0.03, 2, true)],
                &[0., 0.25, 1.],
            )
            .unwrap()
        };
        let price = value(false);
        let attributed = value(true);
        for (x, y) in [
            (
                attributed.expected_sa_cva_profile[0],
                price.expected_sa_cva_profile[0],
            ),
            (attributed.kva, price.kva),
            (attributed.trade_allocations[0].kva, price.kva),
        ] {
            assert_close(x.val / n, y.val / n, 1e-12, 0., "price per unit");
            assert_close(x.d1[0], y.d1[0], 1e-12, 0., "hedge delta");
            assert_close(
                x.d2[0][0] * n,
                y.d2[0][0] * n,
                1e-11,
                0.,
                "normalized gamma",
            );
        }
    }
}

#[test]
fn cre52_kva_allocation_conserves_nica_risk_at_zero_balance() {
    let market = usd_eur_market();
    let cfg = CgXvaConfig::default().with_paths(16).with_mpor_years(0.04);
    let ext = CgXvaMarketExtensions::default();
    let trades = [CgXvaTradeSpec::FxForward(CamFxForward::from_strike(
        1, 1_000_000., 0.8, 2., true,
    ))];
    let times = [0.25, 0.5, 1.0, 1.5];
    let mut cap = DynamicCapitalKvaSpec::basel_endgame_default(0.10);
    cap.cva_capital_method = DynamicCvaCapitalMethod::StaticRiskWeightOnEad;
    cap.smooth_mode = SmoothClampMode::Exact;
    cap.leverage_ratio_min = 0.;
    cap.leverage_exposure_mode = DynamicLeverageExposureMode::DirectRcPlusPfe;
    let csa = CgXvaCsaSpec::zero_threshold(0).with_thresholds(1e9, 1e9);
    let price = |nica| {
        let mut s = cap.clone();
        s.saccr_nica = nica;
        let opt = DynamicCapitalKvaOptions::new(s).with_csa(csa.clone());
        try_evaluate_dynamic_capital_kva(&cfg, &market, &ext, &opt, &trades, &times)
            .unwrap()
            .kva
    };
    let fd = 0.5 * (price(1.) - price(-1.));
    let mut s = lift_cap::<1>(&cap);
    s.saccr_nica = Dual::variable(0., 0);
    let opt = DynamicCapitalKvaOptions::new(s)
        .with_csa(lift_csa(&csa))
        .with_euler_allocation(true);
    let y = try_evaluate_dynamic_capital_kva(
        &cfg,
        &lift_market(&market),
        &lift_ext(&ext),
        &opt,
        &trades,
        &times,
    )
    .unwrap();
    assert_close(y.kva.d[0], fd, 1e-8, 1e-12, "portfolio KVA NICA risk vs FD");
    assert_close(
        y.trade_allocations[0].kva.d[0],
        y.kva.d[0],
        1e-13,
        1e-14,
        "one-trade KVA NICA risk",
    );
    assert_close(
        y.trade_allocations[0].total_xva.d[0],
        y.total_xva.d[0],
        1e-13,
        1e-14,
        "one-trade XVA NICA risk",
    );
}

fn deterministic_vm_market() -> CgXvaMarketInputs<f64> {
    let mut m = usd_eur_market();
    for curve in &mut m.zero_curves {
        curve.zero_rates.fill(0.);
    }
    m.ir_vols.fill(0.);
    m.fx_vols.fill(0.);
    m
}

#[test]
fn smooth_margin_release_keeps_its_value_and_risk_across_cash_units() {
    type D = ql_ad::Dual2<1>;
    let m = D::variable(2.0, 0);
    // At expiry, the forward's opening collateral of 2.5 is returned
    // through the smooth posting gate. Evaluate it in unit cash.
    let u = (D::from_value(2.5) - m) * (D::one() + D::one() / (m * m * 16.0)).sqrt();
    let expected = (D::one() - u * u * u * (D::from_value(10.0) - u * 15.0 + u * u * 6.0)) * 2.5;
    let cfg = CgXvaConfig::default().with_paths(8).with_mpor_years(0.0);
    let market = deterministic_vm_market();
    let dual_market = constant_market::<D>(&market);
    for scale in [1.0, 1e104, 1e-115, 1e160, 1e-180] {
        let book = [CgXvaTradeSpec::FxForward(CamFxForward::from_strike(
            1,
            10.0 * scale,
            0.85,
            1.0,
            true,
        ))];
        let csa = CgXvaCsaSpec::zero_threshold(0)
            .with_mpor_cashflow_gap(false)
            .with_mtas(D::zero(), D::variable(2.0 * scale, 0))
            .with_mta_smooth_eps(scale);
        let value = try_evaluate_cg_xva_enhanced(
            &cfg,
            &dual_market,
            &CgXvaMarketExtensions::default(),
            &CgXvaEnhancedOptions::default().with_csa(csa),
            &book,
            &[1.0],
        )
        .unwrap();
        let vm = value.expected_collateral[0];
        assert_close(vm.val / scale, expected.val, 1e-12, 0.0, "balance");
        assert_close(vm.d1[0], expected.d1[0], 1e-12, 0.0, "posting delta");
        assert_close(
            vm.d2[0][0] * scale,
            expected.d2[0][0],
            1e-11,
            0.0,
            "posting gamma",
        );
        let csa = CgXvaCsaSpec::zero_threshold(0)
            .with_mpor_cashflow_gap(false)
            .with_mtas(0.0, 2.0 * scale)
            .with_mta_smooth_eps(scale);
        let adjoint = try_compute_cg_xva_enhanced_simd_aad_greeks(
            &cfg,
            &market,
            &CgXvaMarketExtensions::default(),
            &CgXvaEnhancedOptions::default().with_csa(csa),
            &book,
            &[1.0],
            None,
        )
        .unwrap();
        assert_close(
            adjoint.total_xva_gradients.csa.d_mta_post,
            value.total_xva.d1[0],
            1e-12,
            0.0,
            "SIMD posting risk",
        );
    }
}

#[test]
fn opening_margin_threshold_preserves_transfer_amount_against_offsetting_nica() {
    let cfg = CgXvaConfig::default().with_paths(16).with_mpor_years(0.04);
    let ext = CgXvaMarketExtensions::default();
    let market = deterministic_vm_market();
    let trades = [CgXvaTradeSpec::FxForward(CamFxForward::from_strike(
        1, 1e16, 0.1, 2., true,
    ))];
    let mut cap = DynamicCapitalKvaSpec::basel_endgame_default(0.10);
    cap.saccr_nica = 1e16;
    cap.smooth_mode = SmoothClampMode::Exact;
    cap.cva_capital_method = DynamicCvaCapitalMethod::StaticRiskWeightOnEad;
    let csa = CgXvaCsaSpec::zero_threshold(0)
        .with_thresholds(1e16, 1e16)
        .with_mtas(1., 1.);
    let opt = DynamicCapitalKvaOptions::new(cap).with_csa(csa);
    let ns = build_t0_sa_ccr_netting_set(&market, &ext, &opt, &trades, cfg.mpor_years).unwrap();
    let r =
        try_evaluate_dynamic_capital_kva(&cfg, &market, &ext, &opt, &trades, &[0., 1.]).unwrap();
    // The mark equals NICA and the threshold. Only MTA enters RC.
    assert_eq!(r.t0_mtm, 1e16);
    assert_eq!(try_compute_sa_ccr_ead(&ns).unwrap().rc, 1.);
    assert_eq!(r.t0_snapshot.unwrap().sa_ccr.rc, 1.);
}

#[test]
fn lev30_uses_transferred_cash_vm_while_cre52_uses_signed_nica() {
    let cfg = CgXvaConfig::default().with_paths(16).with_mpor_years(0.04);
    let ext = CgXvaMarketExtensions::default();
    let mut cap = DynamicCapitalKvaSpec::basel_endgame_default(0.10);
    cap.smooth_mode = SmoothClampMode::Exact;
    cap.cva_capital_method = DynamicCvaCapitalMethod::StaticRiskWeightOnEad;
    // Flat zero curves give a mark of 1m x (1.1 - strike).
    for (strike, ia, nica, cash, vm) in [
        (0.8, 50_000., 50_000., 250_000., 200_000.),
        (0.8, -50_000., -50_000., 150_000., 200_000.),
        (0.8, 50_000., 0., 250_000., 200_000.),
        (0.8, -50_000., 25_000., 150_000., 200_000.),
        (0.975, -50_000., 0., 0., 0.),
        (1.05, 49_000., 0., 0., 0.),
        (1.05, 80_000., 0., 30_000., 0.),
    ] {
        let market = deterministic_vm_market();
        let trades = [CgXvaTradeSpec::FxForward(CamFxForward::from_strike(
            1, 1_000_000., strike, 2., true,
        ))];
        cap.saccr_nica = nica;
        let csa = CgXvaCsaSpec::zero_threshold(0)
            .with_thresholds(100_000., 100_000.)
            .with_independent_amount(ia);
        let opt = DynamicCapitalKvaOptions::new(cap.clone()).with_csa(csa);
        let ns = build_t0_sa_ccr_netting_set(&market, &ext, &opt, &trades, cfg.mpor_years).unwrap();
        let standalone = try_compute_sa_ccr_ead(&ns).unwrap();
        let r = try_evaluate_dynamic_capital_kva(&cfg, &market, &ext, &opt, &trades, &[0., 1.])
            .unwrap();
        let t0 = r.t0_snapshot.unwrap();
        assert_close(
            r.expected_collateral[0],
            cash,
            1e-14,
            1e-9,
            "actual cash balance",
        );
        assert_close(ns.collateral, vm + nica, 1e-14, 1e-9, "CRE52 collateral");
        let v = r.t0_mtm;
        let lev = 1.4 * ((v - vm).max(0.) + 13_200.);
        for exposure in [t0.leverage_exposure, r.expected_em_lr_profile[0]] {
            assert_close(exposure, lev, 1e-14, 1e-9, "eligible VM");
        }
        let expected =
            1.4 * ((v - vm - nica).max(100_000. - nica) + 13_200.).min(v - nica + 44_000.);
        for ead in [t0.sa_ccr.ead, standalone.ead, r.expected_ead_profile[0]] {
            assert_close(ead, expected, 1e-14, 1e-9, "CRE52 EAD");
        }
    }
}

#[test]
fn nica_with_simple_threshold_or_no_csa_is_independent_of_cash_vm_recognition() {
    let mut market = deterministic_vm_market();
    let ext = CgXvaMarketExtensions::default();
    let cfg = CgXvaConfig::default().with_paths(16).with_mpor_years(0.04);
    let trades = [CgXvaTradeSpec::FxForward(CamFxForward::from_strike(
        1, 1_000_000., 0.8, 2., true,
    ))];
    for (threshold, vm, addon) in [(None, 0., 44_000.), (Some(100_000.), 200_000., 13_200.)] {
        market.csa_threshold = threshold;
        for recognize_cash_vm in [true, false] {
            for nica in [-50_000., 50_000.] {
                let mut cap = DynamicCapitalKvaSpec::basel_endgame_default(0.10);
                cap.smooth_mode = SmoothClampMode::Exact;
                cap.cva_capital_method = DynamicCvaCapitalMethod::StaticRiskWeightOnEad;
                cap.saccr_nica = nica;
                cap.leverage_exposure_mode = DynamicLeverageExposureMode::Lev30SaCcr {
                    alpha: 1.4,
                    recognize_cash_vm,
                };
                let opt = DynamicCapitalKvaOptions::new(cap);
                let ns = build_t0_sa_ccr_netting_set(&market, &ext, &opt, &trades, cfg.mpor_years)
                    .unwrap();
                let val =
                    try_evaluate_dynamic_capital_kva(&cfg, &market, &ext, &opt, &trades, &[0., 1.])
                        .unwrap();
                let snap = val.t0_snapshot.unwrap();
                assert_close(ns.collateral, vm + nica, 1e-14, 1e-9, "prudential C");
                assert_close(val.expected_collateral[0], vm, 1e-14, 1e-9, "economic cash");
                let expected = 1.4 * (300_000. - vm - nica + addon);
                let lr = 1.4 * (300_000. - if recognize_cash_vm { vm } else { 0. } + addon);
                assert_close(snap.sa_ccr.ead, expected, 1e-14, 1e-9, "EAD");
                assert_close(snap.leverage_exposure, lr, 1e-14, 1e-9, "leverage");
                assert_close(
                    val.expected_ead_profile[0],
                    expected,
                    1e-14,
                    1e-9,
                    "path EAD",
                );
                assert_close(
                    val.expected_em_lr_profile[0],
                    lr,
                    1e-14,
                    1e-9,
                    "path leverage",
                );
            }
        }
    }
}

#[test]
fn lev30_vm_tracks_lagged_partial_transfers_independently_of_the_unpaid_gap() {
    let market = deterministic_vm_market();
    let ext = CgXvaMarketExtensions::default();
    let cfg = CgXvaConfig::default().with_paths(16).with_mpor_years(0.04);
    let times = [0., 1., 2., 3.];
    let trades = [CgXvaTradeSpec::FxForward(CamFxForward::from_strike(
        1, 1_000_000., 1.4, 2., true,
    ))];
    let mut cap = DynamicCapitalKvaSpec::basel_endgame_default(0.10);
    cap.cva_capital_method = DynamicCvaCapitalMethod::StaticRiskWeightOnEad;
    cap.smooth_mode = SmoothClampMode::Exact;
    cap.leverage_ratio_min = 0.35;
    for lag in [0, 1] {
        for transfer in [0., 200_000., 300_000.] {
            let price = |gap| {
                let csa = CgXvaCsaSpec::zero_threshold(lag)
                    .with_thresholds(100_000., 100_000.)
                    .with_independent_amount(-50_000.)
                    .with_mtas(transfer, transfer)
                    .with_mta_smooth_eps(100_000.)
                    .with_mpor_cashflow_gap(gap)
                    .with_csa_spread(0.002);
                let options = DynamicCapitalKvaOptions::new(cap.clone())
                    .with_csa(csa)
                    .with_euler_allocation(true);
                try_evaluate_dynamic_capital_kva(&cfg, &market, &ext, &options, &trades, &times)
                    .unwrap()
            };
            let r = price(true);
            let no_gap = price(false);
            assert_eq!(r.expected_em_lr_profile, no_gap.expected_em_lr_profile);
            assert_eq!(r.expected_ead_profile, no_gap.expected_ead_profile);
            assert_ne!(r.discounted_ene[2], no_gap.discounted_ene[2]);
            assert_eq!(r.expected_collateral, no_gap.expected_collateral);
            assert_eq!(r.colva, no_gap.colva);
            // The forward has matured. An outstanding posting started as
            // 200k of cash VM and 50k of IA, released by the same fraction.
            for k in 2..4 {
                let cash = r.expected_collateral[k];
                let vm = cash * (200_000. / 250_000.);
                assert_close(
                    r.expected_em_lr_profile[k],
                    -1.4 * vm,
                    1e-13,
                    1e-10,
                    "unreturned cash VM",
                );
            }
            if lag == 1 {
                assert_eq!(r.expected_collateral[2], -250_000.);
            }
            let returned = r.expected_collateral[2 + lag];
            if transfer == 0. {
                assert_eq!(returned, 0.);
            } else if transfer == 300_000. {
                assert_eq!(returned, -250_000.);
            } else {
                assert!((-250_000.0..0.).contains(&returned));
            }
        }
    }
}

#[test]
fn lev30_smoothed_vm_release_and_nica_risk_match_simd_dual_and_fd() {
    let market = deterministic_vm_market();
    let ext = CgXvaMarketExtensions::default();
    let cfg = CgXvaConfig::default().with_paths(16).with_mpor_years(0.04);
    let times = [0., 1., 2., 3.];
    let trades = [CgXvaTradeSpec::FxForward(CamFxForward::from_strike(
        1, 1_000_000., 1.4, 2., true,
    ))];
    let mut cap = DynamicCapitalKvaSpec::basel_endgame_default(0.10);
    cap.cva_capital_method = DynamicCvaCapitalMethod::StaticRiskWeightOnEad;
    cap.smooth_mode = SmoothClampMode::Exact;
    let csa = CgXvaCsaSpec::zero_threshold(1)
        .with_thresholds(100_000., 100_000.)
        .with_independent_amount(-50_000.)
        .with_mtas(200_000., 200_000.)
        .with_mta_smooth_eps(100_000.);
    for lr in [0., 0.35] {
        cap.leverage_ratio_min = lr;
        cap.saccr_nica = 10_000.;
        let opt = DynamicCapitalKvaOptions::new(cap.clone()).with_csa(csa.clone());
        let aad = try_compute_dynamic_capital_kva_simd_aad(
            &cfg, &market, &ext, &opt, &trades, &times, None,
        )
        .unwrap();
        let mut d = lift_cap::<5>(&cap);
        let mut a = lift_csa::<5>(&csa);
        let mut m = lift_market::<5>(&market);
        a.independent_amount = Dual::variable(csa.independent_amount, 0);
        a.mta_call = Dual::variable(csa.mta_call, 1);
        a.threshold_post = Dual::variable(csa.threshold_post, 2);
        d.saccr_nica = Dual::variable(cap.saccr_nica, 3);
        m.fx_spots[0] = Dual::variable(market.fx_spots[0], 4);
        let opts = DynamicCapitalKvaOptions::new(d)
            .with_csa(a)
            .with_euler_allocation(true);
        let y = try_evaluate_dynamic_capital_kva(&cfg, &m, &lift_ext(&ext), &opts, &trades, &times)
            .unwrap();
        let grad = &aad.kva_gradients;
        let slopes = [
            grad.csa.d_independent_amount,
            grad.csa.d_mta_call,
            grad.csa.d_threshold_post,
            grad.capital.d_saccr_nica,
            grad.ext.base.d_fx_spots[0],
        ];
        for (i, slope) in slopes.into_iter().enumerate() {
            let price = |bump| {
                let mut o = opt.clone();
                let mut m = market.clone();
                let c = o.csa.as_mut().unwrap();
                match i {
                    0 => c.independent_amount += bump,
                    1 => c.mta_call += bump,
                    2 => c.threshold_post += bump,
                    3 => o.capital.saccr_nica += bump,
                    _ => m.fx_spots[0] += bump,
                }
                try_evaluate_dynamic_capital_kva(&cfg, &m, &ext, &o, &trades, &times)
                    .unwrap()
                    .kva
            };
            let h = if i == 4 { 1e-7 } else { 0.1 };
            let fd = (price(h) - price(-h)) / (2. * h);
            assert_close(y.kva.d[i], fd, 1e-7, 1e-8, "Dual KVA vs FD");
            assert_close(slope, y.kva.d[i], 1e-9, 1e-8, "SIMD KVA vs Dual");
            assert_close(
                y.trade_allocations[0].kva.d[i],
                slope,
                1e-9,
                1e-8,
                "Euler KVA vs SIMD",
            );
        }
        if lr > 0. {
            assert!(slopes[0].abs() > 1e-4);
            assert!(slopes[1].abs() > 1e-4);
            assert_eq!(slopes[3], 0.);
        }
    }
}

#[test]
fn pathwise_saccr_applies_duration_floor_only_while_active() {
    let market = usd_eur_market();
    let ext = CgXvaMarketExtensions::default();
    let cfg = CgXvaConfig::default().with_paths(32);
    let mut cap = DynamicCapitalKvaSpec::basel_endgame_default(0.10);
    cap.smooth_mode = SmoothClampMode::Exact;
    let result = try_evaluate_dynamic_capital_kva(
        &cfg,
        &market,
        &ext,
        &DynamicCapitalKvaOptions::new(cap),
        &[usd_swap(1_000_000., 0.04, 1, true)],
        &[0.96, 0.996, 1.0],
    )
    .unwrap();
    for (&actual, expected) in result.expected_addon_profile.iter().zip([40., 40., 0.]) {
        assert_close(actual, expected, 1e-14, 1e-12, "near-maturity IR add-on");
    }
}

#[test]
fn t0_regulatory_snapshot_exact_parity_saccr_sacva_bacva_basel_endgame() {
    let market = usd_eur_market();
    let ext = wwr_extensions(0.010, 0.008, 0.25, -0.15);
    // All 3 CRE52 IR buckets (<1y, 1-5y, >5y) + FX Forward + FX Option + Xccy + CDS + Bermudan.
    let trades = vec![
        CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
            ccy_idx: 0,
            notional: 4_000_000.0,
            fixed_rate: 0.041,
            start_time: 0.0,
            payment_times: vec![0.5, 0.9],
            accruals: vec![0.5, 0.4],
            is_payer: true,
        }),
        usd_swap(6_000_000.0, 0.036, 4, true),
        usd_swap(5_000_000.0, 0.039, 7, false),
        eur_swap(3_500_000.0, 0.025, false),
        CgXvaTradeSpec::FxForward(CamFxForward::from_strike(1, 2_500_000.0, 1.11, 2.0, true)),
        CgXvaTradeSpec::FxOption(CamFxOption::call(1, 2_000_000.0, 1.12, 2.0, true)),
        CgXvaTradeSpec::ConstNotionalXccy(CamConstNotionalXccyFixedFloat {
            foreign_ccy_idx: 1,
            domestic_notional: 3_100_000.0,
            foreign_notional: 3_000_000.0,
            start_time: 0.5,
            payment_times: vec![1.5, 2.5, 3.5],
            accruals: vec![1.0, 1.0, 1.0],
            domestic_leg: XccyLegKind::Floating { spread: 0.001 },
            foreign_leg: XccyLegKind::Fixed { rate: 0.027 },
            receive_foreign_leg: true,
            exchange_initial_notional: true,
            exchange_final_notional: true,
        }),
        CgXvaTradeSpec::Cds(CamSingleNameCds {
            cr_idx: 0,
            ccy_idx: 0,
            notional: 3_000_000.0,
            spread: 0.012,
            recovery_rate: 0.40,
            start_time: 0.0,
            payment_times: vec![1.0, 2.0, 3.0, 4.0],
            accruals: vec![1.0, 1.0, 1.0, 1.0],
            buy_protection: true,
        }),
        CgXvaTradeSpec::BermudanSwaption(
            CamBermudanSwaption::new(
                0,
                4_000_000.0,
                0.038,
                vec![1.0, 2.0, 3.0],
                vec![2.0, 3.0, 4.0],
                vec![1.0, 1.0, 1.0],
                true,
                BermudanSettlement::Physical,
            )
            .with_regression(CamAmcBasisKind::Chebyshev, 2, 1e-8),
        ),
    ];
    let config = CgXvaConfig::default().with_paths(128).with_seed(0x5501_u64);
    let times = vec![0.5, 1.0, 2.0, 3.0, 4.0];

    // Check BOTH unmargined (output-floor binding) AND margined CSA (internal-model & LR regimes).
    for (label, margined, ccr_rw_model, lr_min) in [
        ("unmargined_floor_binding", false, 0.25, 0.03),
        ("margined_model_binding", true, 0.90, 0.03),
        ("unmargined_lr_binding", false, 0.50, 0.12),
    ] {
        let mut cap = DynamicCapitalKvaSpec::basel_endgame_default(0.10);
        cap.smooth_mode = SmoothClampMode::Exact;
        cap.cet1_plus_buffers_ratio = 0.08;
        cap.output_floor_ratio = 0.725;
        cap.leverage_ratio_min = lr_min;
        cap.ccr_sa_risk_weight = 0.60;
        cap.internal_model_rwa = DynamicInternalModelRwaSpec::ExplicitRiskWeight {
            ccr_rw_model,
            cva_rwa_scale: 0.70,
        };
        cap.cva_hedges = vec![
            DynamicCvaHedgeSpec::SingleNameCdsDeltaRatio {
                ratio: 0.40,
                ba_cva_hedge_correlation: 1.0,
            },
            DynamicCvaHedgeSpec::InterestRateDeltaRatio {
                ccy_idx: 0,
                ratio: 0.30,
            },
        ];
        let mut opt = DynamicCapitalKvaOptions::new(cap).with_euler_allocation(true);
        if margined {
            opt = opt.with_csa(
                CgXvaCsaSpec::zero_threshold(1)
                    .with_thresholds(50_000.0, 50_000.0)
                    .with_mtas(10_000.0, 10_000.0),
            );
        }

        let val = try_evaluate_dynamic_capital_kva(&config, &market, &ext, &opt, &trades, &times)
            .expect("evaluate dynamic capital KVA");
        let snap = val.t0_snapshot.as_ref().expect("t0 snapshot recorded");

        // 1a. Exact CRE52 SA-CCR parity vs ql_xva::saccr::try_compute_sa_ccr_ead (< 1e-12).
        let last = trades.len() - 1;
        let ns_ref = build_t0_sa_ccr_netting_set_with_bermudan_marks(
            &market,
            &ext,
            &opt,
            &trades,
            config.mpor_years,
            &[(last, val.trade_allocations[last].t0_mtm)],
        )
        .unwrap();
        let saccr_ref = try_compute_sa_ccr_ead(&ns_ref).expect("reference SA-CCR");
        assert_close(
            snap.sa_ccr.rc,
            saccr_ref.rc,
            1e-12,
            1e-12,
            &format!("{label} SA-CCR RC"),
        );
        assert_close(
            snap.sa_ccr.add_on_ir,
            saccr_ref.add_on_ir,
            1e-12,
            1e-12,
            &format!("{label} SA-CCR IR add-on"),
        );
        assert_close(
            snap.sa_ccr.add_on_fx,
            saccr_ref.add_on_fx,
            1e-12,
            1e-12,
            &format!("{label} SA-CCR FX add-on"),
        );
        assert_close(
            snap.sa_ccr.add_on_credit,
            saccr_ref.add_on_credit,
            1e-12,
            1e-12,
            &format!("{label} SA-CCR Credit add-on"),
        );
        assert_close(
            snap.sa_ccr.multiplier,
            saccr_ref.multiplier,
            1e-12,
            1e-12,
            &format!("{label} SA-CCR multiplier"),
        );
        assert_close(
            snap.sa_ccr.pfe,
            saccr_ref.pfe,
            1e-12,
            1e-12,
            &format!("{label} SA-CCR PFE"),
        );
        assert_close(
            snap.sa_ccr.ead,
            saccr_ref.ead,
            1e-12,
            1e-12,
            &format!("{label} SA-CCR EAD"),
        );

        // 1b. Exact MAR50 SA-CVA parity vs ql_xva::sa_cva::try_evaluate_sa_cva_v16 (< 1e-12).
        let n_fac = snap.sa_cva_factors.len();
        let sa_cva_spec = SaCvaSpecV16 {
            reporting_currency: "USD".into(),
            m_cva: opt.capital.sa_cva_m_cva,
            factors: snap.sa_cva_factors.clone(),
            hedges: vec![
                SaCvaHedgeV16 {
                    trade_id: "H_CDS".into(),
                    kind: SaCvaHedgeKindV16::SingleNameCds,
                    recognition: SaCvaHedgeRecognitionV16::EligibleExternalWhole,
                    credit_designation: Some(SaCvaRiskClassV16::CounterpartyCredit),
                },
                SaCvaHedgeV16 {
                    trade_id: "H_MKT".into(),
                    kind: SaCvaHedgeKindV16::MarketRisk,
                    recognition: SaCvaHedgeRecognitionV16::EligibleExternalWhole,
                    credit_designation: None,
                },
            ],
        };
        let prepared = prepare_sa_cva_v16(&sa_cva_spec).expect("prepare reference SA-CVA");
        let mut h_mat = vec![0.0; 2 * n_fac];
        for (k, f) in snap.sa_cva_factors.iter().enumerate() {
            if f.risk_class == SaCvaRiskClassV16::CounterpartyCredit {
                h_mat[k] = snap.sa_cva_hedge_sensis[k];
            } else {
                h_mat[n_fac + k] = snap.sa_cva_hedge_sensis[k];
            }
        }
        let mut ws = SaCvaWorkspaceV16::new(&prepared);
        let sa_cva_ref = try_evaluate_sa_cva_v16(
            &prepared,
            SaCvaInputV16 {
                cva: &snap.sa_cva_cva_sensis,
                hedges: &h_mat,
            },
            &mut ws,
        )
        .expect("reference SA-CVA");
        assert_close(
            snap.sa_cva_capital,
            sa_cva_ref.total,
            1e-12,
            1e-12,
            &format!("{label} SA-CVA capital"),
        );
        assert_close(
            snap.sa_cva_rwa,
            sa_cva_ref.rwa,
            1e-12,
            1e-12,
            &format!("{label} SA-CVA RWA"),
        );

        // 1c. Exact MAR50 BA-CVA parity vs ql_xva::saccr::try_compute_ba_cva_capital_with_hedge_rw (< 1e-12).
        let (mut m_num, mut m_den) = (0.0, 0.0);
        for tr in &trades {
            let (mat, n) = match tr {
                CgXvaTradeSpec::VanillaSwap(s) => (*s.payment_times.last().unwrap(), s.notional),
                CgXvaTradeSpec::FxForward(f) => (f.maturity, f.foreign_notional),
                CgXvaTradeSpec::FxOption(o) => (o.expiry, o.foreign_notional),
                CgXvaTradeSpec::ConstNotionalXccy(x) => {
                    (*x.payment_times.last().unwrap(), x.foreign_notional)
                }
                CgXvaTradeSpec::Cds(c) => (*c.payment_times.last().unwrap(), c.notional),
                CgXvaTradeSpec::BermudanSwaption(b) => {
                    (*b.payment_times.last().unwrap(), b.notional)
                }
                _ => (1.0, 0.0),
            };
            m_num += n * mat;
            m_den += n;
        }
        let m_eff_t0 = (m_num / m_den).max(1.0);
        let ba_spec = build_t0_ba_cva_spec(&opt.capital, snap.sa_ccr.ead, m_eff_t0, 0.04);
        let ba_ref = try_compute_ba_cva_capital_with_hedge_rw(&ba_spec).expect("reference BA-CVA");
        assert_close(
            snap.ba_cva_capital,
            ba_ref.report.capital_charge,
            1e-12,
            1e-12,
            &format!("{label} BA-CVA capital"),
        );

        // 1d. Exact Basel Endgame 72.5% Output-Floor & Leverage Ratio parity vs basel_endgame (< 1e-12).
        let tier1 = snap.k_req_rwa;
        let be_spec = snap.to_basel_endgame_spec(tier1, 0.725, lr_min);
        let be_ref = try_evaluate_basel_endgame(&be_spec).expect("reference basel_endgame");
        assert_close(
            snap.rwa_effective,
            be_ref.rwa_floor,
            1e-12,
            1e-12,
            &format!("{label} Basel Endgame rwa_floor"),
        );
        assert_eq!(
            snap.output_floor_binding, be_ref.output_floor_binding,
            "{label} output_floor_binding mismatch"
        );
        // When cet1_plus_buffers_ratio = 0.08 and tier1 = 0.08 * rwa_floor,
        // basel_endgame.capital_requirement = 0.08 * rwa_floor + (lr_min * em - 0.08 * rwa_floor)_+
        // == max(0.08 * rwa_floor, lr_min * em) == snap.k_req!
        assert_close(
            snap.k_req,
            be_ref.capital_requirement,
            1e-12,
            1e-12,
            &format!("{label} Basel Endgame K_req = max(0.08*RWA_floor, LR*EM)"),
        );
    }
}

#[test]
fn differential_surrogate_preserves_large_intercepts_and_gradients() {
    let cfg = DifferentialSurrogateConfig::default();
    let gradients = [1e308, -1e308].repeat(4);
    let fit =
        try_fit_differential_cva_surrogate(&[0.; 8], 4, 2, &[1e308; 4], &gradients, &cfg).unwrap();
    assert_eq!(fit.predicted_values, vec![1e308; 4]);
    assert_eq!(fit.predicted_gradients, gradients);
    let active =
        try_fit_differential_cva_surrogate(&[-1., 1.], 2, 1, &[1e308; 2], &[0.; 2], &cfg).unwrap();
    for v in active.predicted_values {
        assert_close(v / 1e308, 1., 1e-13, 0., "large intercept");
    }
}

#[test]
fn differential_surrogate_counts_only_active_coordinates_and_checks_dense_storage() {
    let cfg = DifferentialSurrogateConfig {
        degree: 1,
        lambda_diff: 0.0,
        ..Default::default()
    };
    let dim = 50_000;
    let mut states = vec![0.0; 2 * dim];
    states[0] = -1e160;
    states[dim] = 1e160;
    let fit = try_fit_differential_cva_surrogate(
        &states,
        2,
        dim,
        &[-1.0, 1.0],
        &vec![0.0; states.len()],
        &cfg,
    )
    .unwrap();
    assert_eq!(fit.multi_indices.len(), 2);
    assert_eq!(fit.multi_indices[1][0], 1);
    assert_eq!(fit.stds[0], 1e160);
    assert_close(
        fit.predicted_values[1],
        1.0 / (1.0 + cfg.ridge_nu),
        1e-14,
        0.,
        "unit scaling",
    );

    let _guard = TapeScope::guard();
    let x = TapeScope::with_active(|t| t.input(1.0));
    let mut states = [TapeVar::zero(); 256];
    states[128..].fill(x);
    let before = TapeScope::with_active(|t| (t.len(), t.mark()));
    assert!(matches!(
        try_fit_differential_cva_surrogate(
            &states,
            2,
            128,
            &[x; 2],
            &[TapeVar::zero(); 256],
            &DifferentialSurrogateConfig { degree: 6, ..cfg },
        ),
        Err(DynamicCapitalKvaError::Cube(
            ql_xva::CubeError::DimensionOverflow
        ))
    ));
    assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), before);
}

#[test]
fn differential_surrogate_rejects_overflow_and_restores_the_tape() {
    let cfg = DifferentialSurrogateConfig {
        lambda_diff: 0.,
        degree: 1,
        ..Default::default()
    };
    assert!(matches!(
        try_fit_differential_cva_surrogate::<f64>(&[], usize::MAX, 2, &[], &[], &cfg),
        Err(DynamicCapitalKvaError::InvalidInput(_))
    ));
    let _guard = TapeScope::guard();
    let x = TapeScope::with_active(|t| t.input(1e-6));
    let states = [-x, x];
    let targets = [-1e307, 1e307].map(TapeVar::from_f64);
    let before = TapeScope::with_active(|t| (t.ops.len(), t.mark()));
    assert!(matches!(
        try_fit_differential_cva_surrogate(&states, 2, 1, &targets, &[TapeVar::zero(); 2], &cfg),
        Err(DynamicCapitalKvaError::NonFinite(_))
    ));
    assert_eq!(before, TapeScope::with_active(|t| (t.ops.len(), t.mark())));
}

#[test]
fn conditional_profiles_ignore_prior_default_odds_but_kva_includes_them() {
    let cfg = CgXvaConfig::default().with_paths(9);
    let mut cap = DynamicCapitalKvaSpec::basel_endgame_default(0.11);
    cap.fungible_reserve_fraction = 0.8;
    let opt = DynamicCapitalKvaOptions::new(cap).with_euler_allocation(true);
    let trades = [CgXvaTradeSpec::FxForward(CamFxForward::from_strike(
        1, 1e6, 0.9, 1.8, true,
    ))];
    let price = |hazard: f64| {
        let mut m = deterministic_vm_market();
        m.cpty_hazard.hazard_rates = vec![hazard, 50., 50.];
        m.own_hazard.hazard_rates.fill(0.);
        let r = try_compute_dynamic_capital_kva_simd_aad(
            &cfg,
            &m,
            &Default::default(),
            &opt,
            &trades,
            &[1., 1.02, 1.04],
            None,
        )
        .unwrap();
        let v = r.valuation;
        let g = r.kva_gradients.ext.base;
        let survival = (-hazard).exp();
        [
            v.expected_sa_cva_profile[0],
            v.expected_kva_reserve_profile[0],
            v.kva / survival,
            v.trade_allocations[0].kva / survival,
            g.d_fx_spots[0] / survival,
            g.d_cpty_hazard_rates[1] / survival,
        ]
    };
    let reference = price(0.02);
    assert!(reference[0] > 0.);
    assert_close(
        reference[1],
        reference[2],
        1e-12,
        0.,
        "deterministic reserve",
    );
    for hazard in [50., 700.] {
        for (x, y) in price(hazard).into_iter().zip(reference) {
            assert_close(x, y, 1e-10, 0., "survival scaling");
        }
    }
}

#[test]
fn deterministic_credit_projections_are_independent_of_path_count() {
    let mut m = usd_eur_market();
    m.ir_vols.fill(0.);
    m.zero_curves[0].zero_rates.fill(1.);
    let mut cap = DynamicCapitalKvaSpec::basel_endgame_default(0.10);
    cap.cva_capital_method = DynamicCvaCapitalMethod::BaCva;
    cap.saccr_mode = ql_xva::DynamicSaCcrMode::StaticAddonLegacy;
    let opt = DynamicCapitalKvaOptions::new(cap);
    let tr = [usd_swap(1e307, 0., 4, true)];
    let price = |n| {
        try_evaluate_dynamic_capital_kva(
            &CgXvaConfig::default().with_paths(n).with_mpor_years(0.),
            &m,
            &Default::default(),
            &opt,
            &tr,
            &[0., 0.5],
        )
        .unwrap()
    };
    let small = price(8);
    let large = price(128);
    assert_close(
        large.expected_sa_cva_profile[0],
        small.expected_sa_cva_profile[0],
        1e-13,
        0.,
        "credit projection",
    );
    assert_close(large.kva, small.kva, 1e-13, 0., "KVA");
}

#[test]
fn t0_cva_labels_include_settlement_growth_and_opening_collateral() {
    let mut market = usd_eur_market();
    market.ir_reversions.fill(1e-7);
    let cfg = CgXvaConfig::default().with_paths(17).with_seed(0x5506);
    let times = [0.5, 1., 1.5, 2.];
    for (lag, gap, threshold, maturity) in [
        (0, true, 1e8, 1.),
        (1, true, 1e8, 1.25),
        (2, true, 1e8, 1.25),
        (1, false, 0., 1.),
    ] {
        let csa = CgXvaCsaSpec::zero_threshold(lag)
            .with_thresholds(threshold, threshold)
            .with_mpor_cashflow_gap(gap);
        let options =
            DynamicCapitalKvaOptions::new(DynamicCapitalKvaSpec::basel_endgame_default(0.11))
                .with_csa(csa);
        let trades = [CgXvaTradeSpec::FxForward(CamFxForward::from_strike(
            1, 1e6, 0.9, maturity, true,
        ))];
        let r = try_compute_dynamic_capital_kva_simd_aad(
            &cfg,
            &market,
            &Default::default(),
            &options,
            &trades,
            &times,
            None,
        )
        .unwrap();
        let g = r.cva_gradients.ext.base;
        let snap = r.valuation.t0_snapshot.unwrap();
        assert_close(
            snap.cva_fx_deltas_cash_per_spot[0],
            g.d_fx_spots[0],
            1e-11,
            1e-9,
            "opening FX",
        );
        for (z, rates) in snap.cva_ir_parallel_dv01_raw.iter().zip(g.d_zero_rates) {
            assert_close(*z, rates.iter().sum(), 1e-5, 1e-6, "opening IR");
        }
    }
}

#[test]
fn t0_differential_surrogate_cva_sensitivities_vs_cg_xva_aad() {
    // 1. Compare t=0 Differential-Surrogate CVA sensitivities vs CgXvaEngine SIMD AAD.
    let mut market = usd_eur_market();
    // Near-Ho-Lee mean reversion tests exact IR parallel zero-rate parity as well as FX & Credit.
    market.ir_reversions = vec![1e-6, 1e-6];
    let ext = CgXvaMarketExtensions::default();
    let trades = vec![
        usd_swap(6_000_000.0, 0.036, 4, true),
        eur_swap(3_500_000.0, 0.025, false),
        CgXvaTradeSpec::FxForward(CamFxForward::from_strike(1, 2_500_000.0, 1.11, 2.0, true)),
        CgXvaTradeSpec::FxOption(CamFxOption::call(1, 2_000_000.0, 1.12, 2.0, true)),
    ];
    let config = CgXvaConfig::default().with_paths(256).with_seed(0x5502_u64);
    let times = vec![0.5, 1.0, 2.0, 3.0, 4.0];

    let cap = DynamicCapitalKvaSpec::basel_endgame_default(0.10);
    let dyn_opt = DynamicCapitalKvaOptions::new(cap);
    let dyn_val =
        try_evaluate_dynamic_capital_kva(&config, &market, &ext, &dyn_opt, &trades, &times)
            .expect("dynamic valuation");
    let snap = dyn_val.t0_snapshot.as_ref().unwrap();

    let cg_opt = CgXvaEnhancedOptions::default();
    let cg_aad = try_compute_cg_xva_enhanced_simd_aad_greeks(
        &config, &market, &ext, &cg_opt, &trades, &times, None,
    )
    .expect("CgXvaEngine AAD");

    // Exact FX spot delta parity (< 1e-11).
    assert_close(
        snap.cva_fx_deltas_cash_per_spot[0],
        cg_aad.cva_gradients.ext.base.d_fx_spots[0],
        1e-11,
        1e-9,
        "t=0 Differential-Surrogate FX CVA delta vs CgXvaEngine AAD",
    );
    // Exact Counterparty Credit parallel hazard sensitivity parity (< 1e-11).
    let cg_haz_sum: f64 = cg_aad
        .cva_gradients
        .ext
        .base
        .d_cpty_hazard_rates
        .iter()
        .sum();
    assert_close(
        snap.cva_hazard_parallel_sensi,
        cg_haz_sum,
        1e-11,
        1e-9,
        "t=0 Differential-Surrogate Cpty Credit CVA sensitivity vs CgXvaEngine AAD",
    );
    // Exact Ho-Lee parallel IR sensitivity parity (< 1e-4 relative; differences only O(kappa*T) ~ 4e-6).
    for c in 0..2 {
        let cg_ir_par: f64 = cg_aad.cva_gradients.ext.base.d_zero_rates[c].iter().sum();
        assert_close(
            snap.cva_ir_parallel_dv01_raw[c],
            cg_ir_par,
            1e-4,
            1e-6,
            &format!("t=0 Differential-Surrogate IR ccy {c} CVA delta vs CgXvaEngine AAD"),
        );
    }

    // 2. Standalone Differential Ridge Surrogate accuracy (Hermite & Chebyshev) + Dual/TapeVar AD.
    let n = 64;
    let dim = 2;
    let mut states = Vec::with_capacity(n * dim);
    let mut y_vals = Vec::with_capacity(n);
    let mut z_vals = Vec::with_capacity(n * dim);
    for i in 0..n {
        let x0 = -1.5 + 3.0 * (i as f64 / (n - 1) as f64);
        let x1 = ((i * 7 % 19) as f64 - 9.0) * 0.15;
        states.push(x0);
        states.push(x1);
        // Exact quadratic + small noise on values, clean exact derivatives.
        let y_clean = 1.5 + 0.8 * x0 - 0.6 * x1 + 0.4 * x0 * x0 - 0.3 * x0 * x1 + 0.25 * x1 * x1;
        let noise = 0.08 * ((i as f64 * 1.73).sin());
        y_vals.push(y_clean + noise);
        z_vals.push(0.8 + 0.8 * x0 - 0.3 * x1);
        z_vals.push(-0.6 - 0.3 * x0 + 0.5 * x1);
    }
    for kind in [CamAmcBasisKind::Hermite, CamAmcBasisKind::Chebyshev] {
        let cfg_diff = DifferentialSurrogateConfig {
            basis_kind: kind,
            degree: 2,
            lambda_diff: 2.0,
            ridge_nu: 1e-8,
            coord_weights: None,
            use_standardized_diff_weights: true,
        };
        let cfg_primal = DifferentialSurrogateConfig {
            lambda_diff: 0.0,
            ..cfg_diff.clone()
        };
        let fit_d =
            try_fit_differential_cva_surrogate(&states, n, dim, &y_vals, &z_vals, &cfg_diff)
                .unwrap();
        let fit_p =
            try_fit_differential_cva_surrogate(&states, n, dim, &y_vals, &z_vals, &cfg_primal)
                .unwrap();
        let grad_err = |g: &[f64]| -> f64 {
            g.iter()
                .zip(&z_vals)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                .sqrt()
        };
        assert!(
            grad_err(&fit_d.predicted_gradients) < 0.25 * grad_err(&fit_p.predicted_gradients),
            "{kind:?}: differential surrogate should sharply reduce gradient RMSE vs primal-only"
        );
    }

    // Verify Dual<1> & TapeVar derivatives of standalone Differential Surrogate match central FD.
    let cfg = DifferentialSurrogateConfig::default();
    let s_d: Vec<Dual<1>> = states
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            if i == 4 {
                Dual::variable(v, 0)
            } else {
                Dual::from_value(v)
            }
        })
        .collect();
    let y_d: Vec<Dual<1>> = y_vals.iter().map(|&v| Dual::from_value(v)).collect();
    let z_d: Vec<Dual<1>> = z_vals.iter().map(|&v| Dual::from_value(v)).collect();
    let res_d = try_fit_differential_cva_surrogate(&s_d, n, dim, &y_d, &z_d, &cfg).unwrap();
    let sum_g_dual: Dual<1> = res_d
        .predicted_gradients
        .iter()
        .copied()
        .fold(Dual::zero(), |a, x| a + x);

    let eps = 1e-6;
    let mut s_p = states.clone();
    s_p[4] += eps;
    let mut s_m = states.clone();
    s_m[4] -= eps;
    let rp = try_fit_differential_cva_surrogate(&s_p, n, dim, &y_vals, &z_vals, &cfg).unwrap();
    let rm = try_fit_differential_cva_surrogate(&s_m, n, dim, &y_vals, &z_vals, &cfg).unwrap();
    let fd = (rp.predicted_gradients.iter().sum::<f64>()
        - rm.predicted_gradients.iter().sum::<f64>())
        / (2.0 * eps);
    assert_close(
        sum_g_dual.d[0],
        fd,
        1e-7,
        1e-8,
        "standalone differential surrogate Dual vs central FD",
    );

    let guard = TapeScope::guard();
    let (s_tv, y_tv, z_tv) = TapeScope::with_active(|t| {
        let sv: Vec<TapeVar<f64>> = states.iter().map(|&v| t.input(v)).collect();
        let yv: Vec<TapeVar<f64>> = y_vals.iter().map(|&v| t.input(v)).collect();
        let zv: Vec<TapeVar<f64>> = z_vals.iter().map(|&v| t.input(v)).collect();
        (sv, yv, zv)
    });
    let res_tv = try_fit_differential_cva_surrogate(&s_tv, n, dim, &y_tv, &z_tv, &cfg).unwrap();
    let sum_g_tv: TapeVar<f64> = res_tv
        .predicted_gradients
        .iter()
        .copied()
        .fold(TapeVar::zero(), |a, x| a + x);
    let adj = TapeScope::gradient_from(sum_g_tv);
    assert_close(
        adj.gradient(s_tv[4]),
        sum_g_dual.d[0],
        1e-11,
        1e-11,
        "standalone differential surrogate TapeVar vs Dual",
    );
    drop(guard.stop());
}

// ===========================================================================
// Static-Addon / Zero-Offset Reduction Parity vs
// cg_xva_csa_wwr_predeal::try_evaluate_cg_xva_enhanced (< 1e-12)
// ===========================================================================

#[test]
fn static_addon_zero_offset_reduction_parity_vs_cg_xva_enhanced() {
    let market = usd_eur_market();
    let ext = wwr_extensions(0.012, 0.009, 0.30, -0.20);
    let trades = multiccy_capital_portfolio();
    let times = vec![0.5, 1.0, 2.0, 3.0, 4.0];

    let kva_legacy = CgXvaKvaSpec::new(0.10, 0.105, 0.50, 0.18).with_capital_funding_spread(0.004);
    let csa_spec = CgXvaCsaSpec::zero_threshold(1)
        .with_thresholds(80_000.0, 80_000.0)
        .with_mtas(15_000.0, 15_000.0)
        .with_csa_spread(0.002)
        .with_mta_smooth_eps(1_000.0);

    for (label, with_csa, with_wwr, cond_dim) in [
        ("uncollateralized", false, false, false),
        ("mpor_csa_wwr_cond_dim", true, true, true),
    ] {
        let mut cfg = CgXvaConfig::default().with_paths(128).with_seed(0x5503_u64);
        if cond_dim {
            cfg = cfg.with_dim_mode(MvaDimMode::conditional_regression());
        }
        let mut enh_opt = CgXvaEnhancedOptions::default()
            .with_kva(kva_legacy.clone())
            .with_euler_allocation(true);
        let cap_spec = DynamicCapitalKvaSpec::from_legacy_kva_spec(&kva_legacy);
        let mut dyn_opt = DynamicCapitalKvaOptions::new(cap_spec)
            .with_euler_allocation(true)
            .with_record_t0_snapshot(false);
        if with_csa {
            enh_opt = enh_opt.with_csa(csa_spec.clone());
            dyn_opt = dyn_opt.with_csa(csa_spec.clone());
        }
        if with_wwr {
            enh_opt = enh_opt.with_wwr(CgXvaWwrSpec::bilateral(0, 1));
            dyn_opt = dyn_opt.with_wwr(CgXvaWwrSpec::bilateral(0, 1));
        }

        let enh = try_evaluate_cg_xva_enhanced(&cfg, &market, &ext, &enh_opt, &trades, &times)
            .expect("enhanced CG-XVA");
        let dyn_v =
            try_evaluate_dynamic_capital_kva(&cfg, &market, &ext, &dyn_opt, &trades, &times)
                .expect("dynamic capital KVA legacy reduction");

        assert_close(
            dyn_v.t0_mtm,
            enh.t0_mtm,
            1e-12,
            1e-12,
            &format!("{label} t0_mtm"),
        );
        assert_close(dyn_v.cva, enh.cva, 1e-12, 1e-12, &format!("{label} cva"));
        assert_close(dyn_v.dva, enh.dva, 1e-12, 1e-12, &format!("{label} dva"));
        assert_close(dyn_v.fca, enh.fca, 1e-12, 1e-12, &format!("{label} fca"));
        assert_close(dyn_v.fba, enh.fba, 1e-12, 1e-12, &format!("{label} fba"));
        assert_close(
            dyn_v.colva,
            enh.colva,
            1e-12,
            1e-12,
            &format!("{label} colva"),
        );
        assert_close(dyn_v.mva, enh.mva, 1e-12, 1e-12, &format!("{label} mva"));
        assert_close(dyn_v.kva, enh.kva, 1e-12, 1e-12, &format!("{label} kva"));
        assert_close(
            dyn_v.total_xva,
            enh.total_xva,
            1e-12,
            1e-12,
            &format!("{label} total_xva"),
        );
        for m in 0..times.len() {
            assert_close(
                dyn_v.expected_rwa_effective_profile[m],
                enh.expected_rwa_profile[m],
                1e-12,
                1e-12,
                &format!("{label} expected_rwa[{m}]"),
            );
        }
        for (a, b) in dyn_v.trade_allocations.iter().zip(&enh.trade_allocations) {
            assert_close(
                a.kva,
                b.kva,
                1e-12,
                1e-12,
                &format!("{label} trade {} kva", a.trade_index),
            );
            assert_close(
                a.total_xva,
                b.total_xva,
                1e-12,
                1e-12,
                &format!("{label} trade {} total_xva", a.trade_index),
            );
        }
    }
}

#[test]
fn albanese_crepey_fungible_reserve_fca_coupling_and_inf_jy_overlay() {
    let market = usd_eur_market();
    let ext = wwr_extensions(0.010, 0.008, 0.25, -0.15);
    let trades = multiccy_capital_portfolio();
    let cfg = CgXvaConfig::default().with_paths(128).with_seed(0x5504_u64);
    let times = vec![0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0];

    // 1. Albanese-Crepey fungible capital-at-risk offset strictly reduces KVA.
    let mut kvas = Vec::new();
    for fung in [0.0, 0.5, 1.0] {
        let mut cap = DynamicCapitalKvaSpec::basel_endgame_default(0.12);
        cap.fungible_reserve_fraction = fung;
        let opt = DynamicCapitalKvaOptions::new(cap);
        let v = try_evaluate_dynamic_capital_kva(&cfg, &market, &ext, &opt, &trades, &times)
            .expect("fungible reserve eval");
        kvas.push(v.kva);
    }
    assert!(
        kvas[2] > 0.0 && kvas[2] < kvas[1] && kvas[1] < kvas[0],
        "expected strict fungible-reserve KVA reduction: {kvas:?}"
    );

    // 2. FCA reserve-deduction coupling (E - C - CVA_t - KVA_t)_+ strictly reduces FCA while
    // leaving CVA, DVA, FBA, ColVA, MVA invariant.
    let mut cap_unc = DynamicCapitalKvaSpec::basel_endgame_default(0.12);
    cap_unc.fungible_reserve_fraction = 1.0;
    let mut cap_cpl = cap_unc.clone();
    cap_cpl.fca_cva_deduction_weight = 1.0;
    cap_cpl.fca_kva_deduction_weight = 1.0;
    let v_unc = try_evaluate_dynamic_capital_kva(
        &cfg,
        &market,
        &ext,
        &DynamicCapitalKvaOptions::new(cap_unc),
        &trades,
        &times,
    )
    .unwrap();
    let v_cpl = try_evaluate_dynamic_capital_kva(
        &cfg,
        &market,
        &ext,
        &DynamicCapitalKvaOptions::new(cap_cpl),
        &trades,
        &times,
    )
    .unwrap();
    assert!(
        v_cpl.fca >= 0.0 && v_cpl.fca < v_unc.fca,
        "coupled FCA ({}) must be strictly smaller than uncoupled FCA ({})",
        v_cpl.fca,
        v_unc.fca
    );
    assert_close(
        v_cpl.cva,
        v_unc.cva,
        1e-13,
        1e-13,
        "CVA invariant under FCA coupling",
    );
    assert_close(
        v_cpl.kva,
        v_unc.kva,
        1e-13,
        1e-13,
        "KVA invariant under FCA coupling",
    );

    // 3. Multi-asset IrLgm1f + FxBs + InfJy + CrLgm1f overlay with Euler conservation.
    let jy_overlay = DynamicInfJyOverlay {
        real_zero_curve: CgXvaZeroCurveSpec {
            ccy: "USD".into(),
            pillar_times: vec![0.5, 1.0, 2.0, 5.0],
            zero_rates: vec![0.015, 0.014, 0.013, 0.012],
        },
        real_reversion: 0.04,
        real_vol: 0.008,
        base_cpi: 100.0,
        cpi_vol: 0.018,
        rho_nom_real: 0.60,
        rho_nom_cpi: 0.15,
        rho_real_cpi: -0.10,
        trades: vec![DynamicInfJyZciisTrade {
            notional: 4_000_000.0,
            fixed_rate: 0.024,
            maturity: 3.0,
            receive_inflation: true,
        }],
    };
    let mut cap_jy = DynamicCapitalKvaSpec::basel_endgame_default(0.10);
    cap_jy.fungible_reserve_fraction = 1.0;
    cap_jy.fca_cva_deduction_weight = 1.0;
    cap_jy.fca_kva_deduction_weight = 1.0;
    let opt_jy = DynamicCapitalKvaOptions::new(cap_jy)
        .with_wwr(CgXvaWwrSpec::counterparty_only(0))
        .with_inf_jy(jy_overlay)
        .with_euler_allocation(true);
    let v_jy = try_evaluate_dynamic_capital_kva(&cfg, &market, &ext, &opt_jy, &trades, &times)
        .expect("IrLgm1f + FxBs + InfJy + CrLgm1f evaluation");
    assert_eq!(v_jy.trade_allocations.len(), trades.len() + 1);
    let sum_kva: f64 = v_jy.trade_allocations.iter().map(|a| a.kva).sum();
    let sum_tot: f64 = v_jy.trade_allocations.iter().map(|a| a.total_xva).sum();
    assert_close(sum_kva, v_jy.kva, 1e-11, 1e-11, "InfJy Euler sum KVA");
    assert_close(
        sum_tot,
        v_jy.total_xva,
        1e-11,
        1e-11,
        "InfJy Euler sum TotalXVA",
    );
    let snap = v_jy.t0_snapshot.as_ref().unwrap();
    assert!(
        snap.sa_cva_factors
            .iter()
            .any(|f| f.factor_id == "INF_USD_Parallel"),
        "MAR50 SA-CVA layout should include INF_USD_Parallel when InfJy overlay is active"
    );
}

// ===========================================================================
// Exact Euler Homogeneity in RWA-Binding, Output-Floor-Binding,
// and Leverage-Ratio-Binding Regimes + Monotonic SA-CVA KVA Reduction from Hedges
// ===========================================================================

#[test]
fn collateralized_euler_keeps_trade_amounts_and_spot_risk_across_cash_units() {
    let mut market = lift_market::<1>(&usd_eur_market());
    market.fx_spots[0] = Dual::variable(market.fx_spots[0].val, 0);
    let cfg = CgXvaConfig::default().with_paths(17).with_seed(0x5506);
    let trades = multiccy_capital_portfolio();
    let value = |s: f64| {
        let csa = CgXvaCsaSpec::zero_threshold(1)
            .with_thresholds(20_000. * s, 12_000. * s)
            .with_mtas(60_000. * s, 30_000. * s)
            .with_mta_smooth_eps(12_000. * s)
            .with_csa_spread(0.002)
            .with_independent_amount(10_000. * s);
        let mut cap = DynamicCapitalKvaSpec::basel_endgame_default(0.11);
        cap.saccr_nica = -3_500. * s;
        cap.smooth_mode = SmoothClampMode::HomogeneousSmoothC2 { rel_eps: 0.1 };
        let opt = DynamicCapitalKvaOptions::new(lift_cap(&cap))
            .with_csa(lift_csa(&csa))
            .with_euler_allocation(true);
        try_evaluate_dynamic_capital_kva(
            &cfg,
            &market,
            &CgXvaMarketExtensions::default(),
            &opt,
            &scale_trades(&trades, s),
            &[0.5, 1., 2., 3.],
        )
        .unwrap()
    };
    let base = value(1.);
    for s in [1e-120, 1e120] {
        let scaled = value(s);
        for (x, y) in scaled.trade_allocations.iter().zip(&base.trade_allocations) {
            for (v, expected) in [
                (x.colva, y.colva),
                (x.cva, y.cva),
                (x.kva, y.kva),
                (x.total_xva, y.total_xva),
            ] {
                assert_close(v.val / s, expected.val, 1e-10, 1e-8, "amount");
                assert_close(v.d[0] / s, expected.d[0], 1e-9, 1e-7, "spot risk");
            }
        }
    }
}

#[test]
fn euler_homogeneity_rwa_floor_lr_regimes_and_cva_hedge_monotonicity() {
    let market = usd_eur_market();
    let ext = CgXvaMarketExtensions::default();
    let trades = multiccy_capital_portfolio();
    let cfg = CgXvaConfig::default().with_paths(128).with_seed(0x5505_u64);
    let times = vec![0.5, 1.0, 2.0, 3.0, 4.0];

    let regimes = [
        (
            "rwa_model_binding",
            DynamicInternalModelRwaSpec::ExplicitRiskWeight {
                ccr_rw_model: 0.90,
                cva_rwa_scale: 1.0,
            },
            0.03,
            SmoothClampMode::Exact,
        ),
        (
            "output_floor_725_binding_hom_smooth",
            DynamicInternalModelRwaSpec::ExplicitRiskWeight {
                ccr_rw_model: 0.25,
                cva_rwa_scale: 0.50,
            },
            // Under Basel LEV30.15, LR PFE omits the SA-CCR multiplier m in [0.05, 1.0],
            // so keep lr_min low to isolate the pure 72.5% RWA output-floor-binding regime.
            0.001,
            SmoothClampMode::HomogeneousSmoothC2 { rel_eps: 0.02 },
        ),
        (
            "irb_vasicek_rwa_binding",
            DynamicInternalModelRwaSpec::IrbVasicek {
                pd: 0.015,
                lgd: 0.45,
                ead_imm_scale: 0.85,
                include_cva_rwa: true,
            },
            0.02,
            SmoothClampMode::Exact,
        ),
        (
            "leverage_ratio_lev30_binding",
            DynamicInternalModelRwaSpec::StandardizedOnly,
            0.20,
            SmoothClampMode::HomogeneousSmoothC2 { rel_eps: 0.02 },
        ),
    ];

    for (label, im_spec, lr_min, smooth) in regimes {
        let mut cap = DynamicCapitalKvaSpec::basel_endgame_default(0.11);
        cap.internal_model_rwa = im_spec;
        cap.leverage_ratio_min = lr_min;
        cap.smooth_mode = smooth;
        cap.fungible_reserve_fraction = 1.0;
        cap.fca_cva_deduction_weight = 1.0;
        cap.fca_kva_deduction_weight = 1.0;

        let opt = DynamicCapitalKvaOptions::new(cap.clone()).with_euler_allocation(true);
        let val = try_evaluate_dynamic_capital_kva(&cfg, &market, &ext, &opt, &trades, &times)
            .expect(label);

        if label == "output_floor_725_binding_hom_smooth" {
            // Exclude the final step t = 4.0 where all portfolio trades have matured (RWA = 0).
            assert!(
                val.output_floor_binding_prob[..times.len() - 1]
                    .iter()
                    .all(|&p| p > 0.99),
                "{label}: expected 72.5% output floor binding on active dates, got {:?}",
                val.output_floor_binding_prob
            );
            assert!(
                val.leverage_ratio_binding_prob.iter().all(|&p| p < 0.01),
                "{label}: expected RWA (not LR) binding"
            );
        } else if label == "leverage_ratio_lev30_binding" {
            assert!(
                val.leverage_ratio_binding_prob[..times.len() - 1]
                    .iter()
                    .all(|&p| p > 0.99),
                "{label}: expected LEV30 leverage ratio binding on active dates, got {:?}",
                val.leverage_ratio_binding_prob
            );
        }

        // Exact Euler conservation across every single XVA component (< 1e-11).
        let sum_cva: f64 = val.trade_allocations.iter().map(|a| a.cva).sum();
        let sum_dva: f64 = val.trade_allocations.iter().map(|a| a.dva).sum();
        let sum_fca: f64 = val.trade_allocations.iter().map(|a| a.fca).sum();
        let sum_fba: f64 = val.trade_allocations.iter().map(|a| a.fba).sum();
        let sum_col: f64 = val.trade_allocations.iter().map(|a| a.colva).sum();
        let sum_mva: f64 = val.trade_allocations.iter().map(|a| a.mva).sum();
        let sum_kva: f64 = val.trade_allocations.iter().map(|a| a.kva).sum();
        let sum_tot: f64 = val.trade_allocations.iter().map(|a| a.total_xva).sum();

        assert_close(sum_cva, val.cva, 1e-11, 1e-11, &format!("{label} sum CVA"));
        assert_close(sum_dva, val.dva, 1e-11, 1e-11, &format!("{label} sum DVA"));
        assert_close(sum_fca, val.fca, 1e-11, 1e-11, &format!("{label} sum FCA"));
        assert_close(sum_fba, val.fba, 1e-11, 1e-11, &format!("{label} sum FBA"));
        assert_close(
            sum_col,
            val.colva,
            1e-11,
            1e-11,
            &format!("{label} sum ColVA"),
        );
        assert_close(sum_mva, val.mva, 1e-11, 1e-11, &format!("{label} sum MVA"));
        assert_close(sum_kva, val.kva, 1e-11, 1e-11, &format!("{label} sum KVA"));
        assert_close(
            sum_tot,
            val.total_xva,
            1e-11,
            1e-11,
            &format!("{label} sum TotalXVA"),
        );

        // Degree-1 positive homogeneity check: scaling all trade notionals by lambda = 2.5
        // scales KVA and TotalXVA by exact lambda = 2.5 (< 1e-11).
        let lambda = 2.5;
        let scaled = scale_trades(&trades, lambda);
        let val_scaled =
            try_evaluate_dynamic_capital_kva(&cfg, &market, &ext, &opt, &scaled, &times)
                .expect("scaled homogeneity eval");
        assert_close(
            val_scaled.kva,
            lambda * val.kva,
            1e-11,
            1e-10,
            &format!("{label} degree-1 homogeneity KVA"),
        );
        assert_close(
            val_scaled.total_xva,
            lambda * val.total_xva,
            1e-11,
            1e-10,
            &format!("{label} degree-1 homogeneity TotalXVA"),
        );
    }

    // Monotonic SA-CVA KVA reduction from dynamic CVA CDS, IRS, and FX hedges.
    let mut prev_sacva = f64::INFINITY;
    let mut prev_kva = f64::INFINITY;
    for ratio in [0.0, 0.25, 0.50, 0.75, 0.90] {
        let mut cap = DynamicCapitalKvaSpec::basel_endgame_default(0.11);
        cap.ccr_sa_risk_weight = 0.20;
        cap.leverage_ratio_min = 0.01;
        cap.cva_hedges = vec![DynamicCvaHedgeSpec::SingleNameCdsDeltaRatio {
            ratio,
            ba_cva_hedge_correlation: 1.0,
        }];
        let opt = DynamicCapitalKvaOptions::new(cap);
        let v = try_evaluate_dynamic_capital_kva(&cfg, &market, &ext, &opt, &trades, &times)
            .expect("hedged SA-CVA eval");
        let avg_sacva: f64 = v.expected_sa_cva_profile.iter().sum::<f64>() / times.len() as f64;
        assert!(
            avg_sacva < prev_sacva && v.kva < prev_kva,
            "CDS hedge ratio={ratio}: expected strict reduction (sa_cva {avg_sacva} < {prev_sacva}, kva {} < {prev_kva})",
            v.kva
        );
        prev_sacva = avg_sacva;
        prev_kva = v.kva;
    }

    // Adding IR + FX market-risk CVA hedges reduces SA-CVA & KVA strictly further.
    let mut cap_all_h = DynamicCapitalKvaSpec::basel_endgame_default(0.11);
    cap_all_h.ccr_sa_risk_weight = 0.20;
    cap_all_h.leverage_ratio_min = 0.01;
    cap_all_h.cva_hedges = vec![
        DynamicCvaHedgeSpec::SingleNameCdsDeltaRatio {
            ratio: 0.90,
            ba_cva_hedge_correlation: 1.0,
        },
        DynamicCvaHedgeSpec::InterestRateDeltaRatio {
            ccy_idx: 0,
            ratio: 0.70,
        },
        DynamicCvaHedgeSpec::FxDeltaRatio {
            foreign_ccy_idx: 1,
            ratio: 0.70,
        },
    ];
    let v_all_h = try_evaluate_dynamic_capital_kva(
        &cfg,
        &market,
        &ext,
        &DynamicCapitalKvaOptions::new(cap_all_h),
        &trades,
        &times,
    )
    .expect("CDS + IR + FX hedged SA-CVA");
    let avg_sacva_all: f64 =
        v_all_h.expected_sa_cva_profile.iter().sum::<f64>() / times.len() as f64;
    assert!(
        avg_sacva_all < prev_sacva && v_all_h.kva < prev_kva,
        "IR+FX hedges must reduce SA-CVA ({avg_sacva_all} < {prev_sacva}) and KVA ({} < {prev_kva})",
        v_all_h.kva
    );

    // Fixed-notional CDS hedge with Euler conservation check.
    let mut cap_fix = DynamicCapitalKvaSpec::basel_endgame_default(0.11);
    cap_fix.cva_hedges = vec![DynamicCvaHedgeSpec::SingleNameCdsFixed {
        notional: 500_000.0,
        maturity: 3.0,
        recovery_rate: 0.40,
        tenor: SaCvaTenorV16::Y3,
        reference_rw: 0.05,
        ba_cva_hedge_correlation: 0.80,
    }];
    let v_fix = try_evaluate_dynamic_capital_kva(
        &cfg,
        &market,
        &ext,
        &DynamicCapitalKvaOptions::new(cap_fix).with_euler_allocation(true),
        &trades,
        &times,
    )
    .expect("fixed CDS hedge");
    let sum_kva_fix: f64 = v_fix.trade_allocations.iter().map(|a| a.kva).sum();
    assert_close(
        sum_kva_fix,
        v_fix.kva,
        1e-11,
        1e-11,
        "fixed CDS hedge Euler KVA",
    );
}

// ===========================================================================
// 8-Lane ArenaTape<F64x8> SIMD AAD vs Dual vs Central FD
// Parity (FullRegressionVjp & FrozenSurrogate) + O(1-Chunk) Tape Memory
// ===========================================================================

#[test]
fn simd_aad_8lane_vs_dual_vs_central_fd_full_and_frozen_surrogate() {
    let market = usd_eur_market();
    let ext = wwr_extensions(0.010, 0.008, 0.25, -0.15);
    let trades = vec![
        usd_swap(5_000_000.0, 0.036, 4, true),
        eur_swap(3_000_000.0, 0.025, false),
        CgXvaTradeSpec::FxForward(CamFxForward::from_strike(1, 2_000_000.0, 1.11, 2.0, true)),
        CgXvaTradeSpec::FxOption(CamFxOption::call(1, 1_500_000.0, 1.12, 2.0, true)),
    ];
    let cfg = CgXvaConfig::default().with_paths(32).with_seed(0x5506_u64);
    let times = vec![0.5, 1.0, 2.0, 3.0];

    let mut cap = DynamicCapitalKvaSpec::basel_endgame_default(0.11);
    cap.capital_funding_spread = 0.003;
    cap.cet1_plus_buffers_ratio = 0.105;
    cap.output_floor_ratio = 0.725;
    cap.leverage_ratio_min = 0.03;
    cap.ccr_sa_risk_weight = 0.65;
    cap.internal_model_rwa = DynamicInternalModelRwaSpec::ExplicitRiskWeight {
        ccr_rw_model: 0.35,
        cva_rwa_scale: 0.70,
    };
    cap.smooth_mode = SmoothClampMode::SmoothC2 { eps: 1e-2 };
    cap.fungible_reserve_fraction = 0.80;
    cap.fca_cva_deduction_weight = 0.75;
    cap.fca_kva_deduction_weight = 0.75;
    cap.cva_hedges = vec![
        DynamicCvaHedgeSpec::SingleNameCdsDeltaRatio {
            ratio: 0.35,
            ba_cva_hedge_correlation: 1.0,
        },
        DynamicCvaHedgeSpec::InterestRateDeltaRatio {
            ccy_idx: 0,
            ratio: 0.25,
        },
    ];
    let csa = CgXvaCsaSpec::zero_threshold(1)
        .with_thresholds(120_000.0, 120_000.0)
        .with_mtas(15_000.0, 15_000.0)
        .with_independent_amount(25_000.0)
        .with_csa_spread(0.002)
        .with_mta_smooth_eps(2_000.0);

    let opt = DynamicCapitalKvaOptions::new(cap.clone())
        .with_csa(csa.clone())
        .with_wwr(CgXvaWwrSpec::bilateral(0, 1))
        .with_surrogate_adjoint_mode(SurrogateAdjointMode::FullRegressionVjp);

    let aad =
        try_compute_dynamic_capital_kva_simd_aad(&cfg, &market, &ext, &opt, &trades, &times, None)
            .expect("8-lane SIMD AAD FullRegressionVjp");

    // 1. Compare 8-lane SIMD AAD vs Dual<8> forward AD across market, CSA, and capital parameters!
    // Batch 1: USD z[1], USD z[3], EUR z[2], FX spot[0], cpty_haz[0], cpty_haz[1], own_haz[1], borrow_spread.
    let mut m_d = lift_market::<8>(&market);
    let e_d = lift_ext::<8>(&ext);
    m_d.zero_curves[0].zero_rates[1] = Dual::variable(market.zero_curves[0].zero_rates[1], 0);
    m_d.zero_curves[0].zero_rates[3] = Dual::variable(market.zero_curves[0].zero_rates[3], 1);
    m_d.zero_curves[1].zero_rates[2] = Dual::variable(market.zero_curves[1].zero_rates[2], 2);
    m_d.fx_spots[0] = Dual::variable(market.fx_spots[0], 3);
    m_d.cpty_hazard.hazard_rates[0] = Dual::variable(market.cpty_hazard.hazard_rates[0], 4);
    m_d.cpty_hazard.hazard_rates[1] = Dual::variable(market.cpty_hazard.hazard_rates[1], 5);
    m_d.own_hazard.hazard_rates[1] = Dual::variable(market.own_hazard.hazard_rates[1], 6);
    m_d.funding_borrow_spread = Dual::variable(market.funding_borrow_spread, 7);
    let opt_d1 = DynamicCapitalKvaOptions::new(lift_cap::<8>(&cap))
        .with_csa(lift_csa::<8>(&csa))
        .with_wwr(CgXvaWwrSpec::bilateral(0, 1))
        .with_record_t0_snapshot(false);
    let val_d1 = try_evaluate_dynamic_capital_kva(&cfg, &m_d, &e_d, &opt_d1, &trades, &times)
        .expect("Dual<8> batch 1");

    let pairs_b1 = [
        (
            "usd_z1",
            aad.cva_gradients.ext.base.d_zero_rates[0][1],
            aad.kva_gradients.ext.base.d_zero_rates[0][1],
            aad.total_xva_gradients.ext.base.d_zero_rates[0][1],
        ),
        (
            "usd_z3",
            aad.cva_gradients.ext.base.d_zero_rates[0][3],
            aad.kva_gradients.ext.base.d_zero_rates[0][3],
            aad.total_xva_gradients.ext.base.d_zero_rates[0][3],
        ),
        (
            "eur_z2",
            aad.cva_gradients.ext.base.d_zero_rates[1][2],
            aad.kva_gradients.ext.base.d_zero_rates[1][2],
            aad.total_xva_gradients.ext.base.d_zero_rates[1][2],
        ),
        (
            "fx_spot",
            aad.cva_gradients.ext.base.d_fx_spots[0],
            aad.kva_gradients.ext.base.d_fx_spots[0],
            aad.total_xva_gradients.ext.base.d_fx_spots[0],
        ),
        (
            "cpty_h0",
            aad.cva_gradients.ext.base.d_cpty_hazard_rates[0],
            aad.kva_gradients.ext.base.d_cpty_hazard_rates[0],
            aad.total_xva_gradients.ext.base.d_cpty_hazard_rates[0],
        ),
        (
            "cpty_h1",
            aad.cva_gradients.ext.base.d_cpty_hazard_rates[1],
            aad.kva_gradients.ext.base.d_cpty_hazard_rates[1],
            aad.total_xva_gradients.ext.base.d_cpty_hazard_rates[1],
        ),
        (
            "own_h1",
            aad.cva_gradients.ext.base.d_own_hazard_rates[1],
            aad.kva_gradients.ext.base.d_own_hazard_rates[1],
            aad.total_xva_gradients.ext.base.d_own_hazard_rates[1],
        ),
        (
            "borrow_sp",
            aad.cva_gradients.ext.base.d_funding_borrow_spread,
            aad.kva_gradients.ext.base.d_funding_borrow_spread,
            aad.total_xva_gradients.ext.base.d_funding_borrow_spread,
        ),
    ];
    for (l, &(name, gc, gk, gt)) in pairs_b1.iter().enumerate() {
        assert_close(
            gc,
            val_d1.cva.d[l],
            1e-8,
            1e-7,
            &format!("SIMD vs Dual CVA {name}"),
        );
        assert_close(
            gk,
            val_d1.kva.d[l],
            1e-8,
            1e-7,
            &format!("SIMD vs Dual KVA {name}"),
        );
        assert_close(
            gt,
            val_d1.total_xva.d[l],
            1e-8,
            1e-7,
            &format!("SIMD vs Dual TotalXVA {name}"),
        );
    }

    // Batch 2: Capital & CSA parameters in Dual<8>.
    let m_d2 = lift_market::<8>(&market);
    let mut cap_d2 = lift_cap::<8>(&cap);
    let mut csa_d2 = lift_csa::<8>(&csa);
    cap_d2.hurdle_rate = Dual::variable(cap.hurdle_rate, 0);
    cap_d2.cet1_plus_buffers_ratio = Dual::variable(cap.cet1_plus_buffers_ratio, 1);
    cap_d2.output_floor_ratio = Dual::variable(cap.output_floor_ratio, 2);
    cap_d2.ccr_sa_risk_weight = Dual::variable(cap.ccr_sa_risk_weight, 3);
    cap_d2.fungible_reserve_fraction = Dual::variable(cap.fungible_reserve_fraction, 4);
    cap_d2.fca_cva_deduction_weight = Dual::variable(cap.fca_cva_deduction_weight, 5);
    cap_d2.fca_kva_deduction_weight = Dual::variable(cap.fca_kva_deduction_weight, 6);
    csa_d2.threshold_call = Dual::variable(csa.threshold_call, 7);
    let opt_d2 = DynamicCapitalKvaOptions::new(cap_d2)
        .with_csa(csa_d2)
        .with_wwr(CgXvaWwrSpec::bilateral(0, 1))
        .with_record_t0_snapshot(false);
    let val_d2 = try_evaluate_dynamic_capital_kva(&cfg, &m_d2, &e_d, &opt_d2, &trades, &times)
        .expect("Dual<8> batch 2");

    let pairs_b2 = [
        (
            "hurdle",
            aad.kva_gradients.capital.d_hurdle_rate,
            aad.total_xva_gradients.capital.d_hurdle_rate,
        ),
        (
            "cet1",
            aad.kva_gradients.capital.d_cet1_plus_buffers_ratio,
            aad.total_xva_gradients.capital.d_cet1_plus_buffers_ratio,
        ),
        (
            "floor",
            aad.kva_gradients.capital.d_output_floor_ratio,
            aad.total_xva_gradients.capital.d_output_floor_ratio,
        ),
        (
            "ccr_rw",
            aad.kva_gradients.capital.d_ccr_sa_risk_weight,
            aad.total_xva_gradients.capital.d_ccr_sa_risk_weight,
        ),
        (
            "fung",
            aad.kva_gradients.capital.d_fungible_reserve_fraction,
            aad.total_xva_gradients.capital.d_fungible_reserve_fraction,
        ),
        (
            "fca_cva",
            aad.kva_gradients.capital.d_fca_cva_deduction_weight,
            aad.total_xva_gradients.capital.d_fca_cva_deduction_weight,
        ),
        (
            "fca_kva",
            aad.kva_gradients.capital.d_fca_kva_deduction_weight,
            aad.total_xva_gradients.capital.d_fca_kva_deduction_weight,
        ),
        (
            "th_call",
            aad.kva_gradients.csa.d_threshold_call,
            aad.total_xva_gradients.csa.d_threshold_call,
        ),
    ];
    for (l, &(name, gk, gt)) in pairs_b2.iter().enumerate() {
        assert_close(
            gk,
            val_d2.kva.d[l],
            1e-8,
            1e-7,
            &format!("SIMD vs Dual KVA {name}"),
        );
        assert_close(
            gt,
            val_d2.total_xva.d[l],
            1e-8,
            1e-7,
            &format!("SIMD vs Dual TotalXVA {name}"),
        );
    }

    // 1b. Scalar ArenaTape<f64> (`TapeVar`) reverse-mode AD parity vs Dual<8> and 8-lane SIMD AAD.
    {
        let guard = TapeScope::guard();
        let (m_tv, e_tv, cap_tv, csa_tv, fx_tv, hurdle_tv) = TapeScope::with_active(|t| {
            let lv = |v: &[f64]| v.iter().map(|&x| TapeVar::from_f64(x)).collect();
            let fx0 = t.input(market.fx_spots[0]);
            let hurdle = t.input(cap.hurdle_rate);
            let m_tv = CgXvaMarketInputs {
                reference_date: market.reference_date,
                zero_curves: market
                    .zero_curves
                    .iter()
                    .map(|c| CgXvaZeroCurveSpec {
                        ccy: c.ccy.clone(),
                        pillar_times: c.pillar_times.clone(),
                        zero_rates: lv(&c.zero_rates),
                    })
                    .collect(),
                ir_reversions: market.ir_reversions.clone(),
                ir_vols: market.ir_vols.clone(),
                fx_spots: vec![fx0],
                fx_vols: market.fx_vols.clone(),
                correlation: market.correlation.clone(),
                cpty_hazard: CgXvaHazardCurveSpec {
                    pillar_times: market.cpty_hazard.pillar_times.clone(),
                    hazard_rates: lv(&market.cpty_hazard.hazard_rates),
                },
                own_hazard: CgXvaHazardCurveSpec {
                    pillar_times: market.own_hazard.pillar_times.clone(),
                    hazard_rates: lv(&market.own_hazard.hazard_rates),
                },
                lgd_counterparty: TapeVar::from_f64(market.lgd_counterparty),
                lgd_own: TapeVar::from_f64(market.lgd_own),
                funding_borrow_spread: TapeVar::from_f64(market.funding_borrow_spread),
                funding_lend_spread: TapeVar::from_f64(market.funding_lend_spread),
                im_funding_spread: TapeVar::from_f64(market.im_funding_spread),
                csa_threshold: None,
            };
            let e_tv = CgXvaMarketExtensions {
                ir_lgm_grids: ext.ir_lgm_grids.clone(),
                inflation_factors: Vec::new(),
                credit_factors: ext
                    .credit_factors
                    .iter()
                    .map(|c| CgXvaCreditFactorSpec {
                        ccy_idx: c.ccy_idx,
                        reversion: c.reversion,
                        vol: c.vol,
                        hazard_curve: CgXvaHazardCurveSpec {
                            pillar_times: c.hazard_curve.pillar_times.clone(),
                            hazard_rates: lv(&c.hazard_curve.hazard_rates),
                        },
                    })
                    .collect(),
                full_correlation: ext.full_correlation.clone(),
                swaption_vega_par_specs: Vec::new(),
            };
            let mut cap_tv = DynamicCapitalKvaSpec::basel_endgame_default(hurdle);
            cap_tv.capital_funding_spread = TapeVar::from_f64(cap.capital_funding_spread);
            cap_tv.cet1_plus_buffers_ratio = TapeVar::from_f64(cap.cet1_plus_buffers_ratio);
            cap_tv.output_floor_ratio = TapeVar::from_f64(cap.output_floor_ratio);
            cap_tv.leverage_ratio_min = TapeVar::from_f64(cap.leverage_ratio_min);
            cap_tv.ccr_sa_risk_weight = TapeVar::from_f64(cap.ccr_sa_risk_weight);
            cap_tv.internal_model_rwa = DynamicInternalModelRwaSpec::ExplicitRiskWeight {
                ccr_rw_model: TapeVar::from_f64(0.35),
                cva_rwa_scale: TapeVar::from_f64(0.70),
            };
            cap_tv.smooth_mode = cap.smooth_mode;
            cap_tv.fungible_reserve_fraction = TapeVar::from_f64(cap.fungible_reserve_fraction);
            cap_tv.fca_cva_deduction_weight = TapeVar::from_f64(cap.fca_cva_deduction_weight);
            cap_tv.fca_kva_deduction_weight = TapeVar::from_f64(cap.fca_kva_deduction_weight);
            cap_tv.cva_hedges = vec![
                DynamicCvaHedgeSpec::SingleNameCdsDeltaRatio {
                    ratio: TapeVar::from_f64(0.35),
                    ba_cva_hedge_correlation: 1.0,
                },
                DynamicCvaHedgeSpec::InterestRateDeltaRatio {
                    ccy_idx: 0,
                    ratio: TapeVar::from_f64(0.25),
                },
            ];
            let csa_tv = CgXvaCsaSpec {
                mpor_steps: csa.mpor_steps,
                threshold_call: TapeVar::from_f64(csa.threshold_call),
                threshold_post: TapeVar::from_f64(csa.threshold_post),
                mta_call: TapeVar::from_f64(csa.mta_call),
                mta_post: TapeVar::from_f64(csa.mta_post),
                independent_amount: TapeVar::from_f64(csa.independent_amount),
                csa_spread: TapeVar::from_f64(csa.csa_spread),
                mta_smooth_eps: csa.mta_smooth_eps,
                include_mpor_cashflow_gap: csa.include_mpor_cashflow_gap,
            };
            (m_tv, e_tv, cap_tv, csa_tv, fx0, hurdle)
        });
        let opt_tv = DynamicCapitalKvaOptions::new(cap_tv)
            .with_csa(csa_tv)
            .with_wwr(CgXvaWwrSpec::bilateral(0, 1))
            .with_record_t0_snapshot(false);
        let val_tv = try_evaluate_dynamic_capital_kva(&cfg, &m_tv, &e_tv, &opt_tv, &trades, &times)
            .expect("TapeVar<f64> evaluation");
        let adj_kva = TapeScope::gradient_from(val_tv.kva);
        assert_close(
            adj_kva.gradient(fx_tv),
            aad.kva_gradients.ext.base.d_fx_spots[0],
            1e-10,
            1e-9,
            "TapeVar vs 8-lane SIMD AAD KVA fx_spot",
        );
        assert_close(
            adj_kva.gradient(hurdle_tv),
            aad.kva_gradients.capital.d_hurdle_rate,
            1e-10,
            1e-9,
            "TapeVar vs 8-lane SIMD AAD KVA hurdle_rate",
        );
        drop(guard.stop());
    }

    // 2. Central finite-difference verification for IR vol, FX vol, and WWR correlation!
    let bump = 1e-6;
    let fd_eval = |m: &CgXvaMarketInputs<f64>, e: &CgXvaMarketExtensions<f64>| {
        try_evaluate_dynamic_capital_kva(&cfg, m, e, &opt, &trades, &times).unwrap()
    };
    // Uncollateralized high-precision ir_vol[0] check (< 1e-7 relative).
    {
        let opt_nocsa = DynamicCapitalKvaOptions::new(cap.clone())
            .with_wwr(CgXvaWwrSpec::bilateral(0, 1))
            .with_surrogate_adjoint_mode(SurrogateAdjointMode::FullRegressionVjp);
        let aad_nc = try_compute_dynamic_capital_kva_simd_aad(
            &cfg, &market, &ext, &opt_nocsa, &trades, &times, None,
        )
        .unwrap();
        let (mut mp, mut mm) = (market.clone(), market.clone());
        mp.ir_vols[0] += bump;
        mm.ir_vols[0] -= bump;
        let vp_nc =
            try_evaluate_dynamic_capital_kva(&cfg, &mp, &ext, &opt_nocsa, &trades, &times).unwrap();
        let vm_nc =
            try_evaluate_dynamic_capital_kva(&cfg, &mm, &ext, &opt_nocsa, &trades, &times).unwrap();
        assert_close(
            aad_nc.kva_gradients.ext.base.d_ir_vols[0],
            (vp_nc.kva - vm_nc.kva) / (2.0 * bump),
            1e-7,
            1e-6,
            "SIMD vs FD uncollateralized KVA ir_vol[0]",
        );
    }
    // IR vol[0]
    let (mut mp, mut mm) = (market.clone(), market.clone());
    mp.ir_vols[0] += bump;
    mm.ir_vols[0] -= bump;
    let (vp, vm) = (fd_eval(&mp, &ext), fd_eval(&mm, &ext));
    assert_close(
        aad.kva_gradients.ext.base.d_ir_vols[0],
        (vp.kva - vm.kva) / (2.0 * bump),
        1e-4,
        1e-4,
        "SIMD vs FD KVA ir_vol[0]",
    );
    assert_close(
        aad.total_xva_gradients.ext.base.d_ir_vols[0],
        (vp.total_xva - vm.total_xva) / (2.0 * bump),
        1e-4,
        1e-4,
        "SIMD vs FD TotalXVA ir_vol[0]",
    );
    // FX vol[0]
    let (mut mp, mut mm) = (market.clone(), market.clone());
    mp.fx_vols[0] += bump;
    mm.fx_vols[0] -= bump;
    let (vp, vm) = (fd_eval(&mp, &ext), fd_eval(&mm, &ext));
    assert_close(
        aad.kva_gradients.ext.base.d_fx_vols[0],
        (vp.kva - vm.kva) / (2.0 * bump),
        1e-4,
        1e-4,
        "SIMD vs FD KVA fx_vol[0]",
    );
    // WWR correlation (ir0, cr_cpty) = (0, 3)
    let (mut ep, mut em) = (ext.clone(), ext.clone());
    ep.full_correlation.as_mut().unwrap()[0][3] += bump;
    ep.full_correlation.as_mut().unwrap()[3][0] += bump;
    em.full_correlation.as_mut().unwrap()[0][3] -= bump;
    em.full_correlation.as_mut().unwrap()[3][0] -= bump;
    let (vp, vm) = (fd_eval(&market, &ep), fd_eval(&market, &em));
    assert_close(
        aad.kva_gradients.d_correlation[0][3],
        (vp.kva - vm.kva) / (2.0 * bump),
        1e-4,
        1e-4,
        "SIMD vs FD KVA WWR corr(0,3)",
    );
    assert_close(
        aad.total_xva_gradients.d_correlation[0][3],
        (vp.total_xva - vm.total_xva) / (2.0 * bump),
        1e-4,
        1e-4,
        "SIMD vs FD TotalXVA WWR corr(0,3)",
    );

    // 3. FrozenSurrogate mode sanity + O(1-chunk) peak SIMD tape memory invariant!
    let opt_frozen = opt
        .clone()
        .with_surrogate_adjoint_mode(SurrogateAdjointMode::FrozenSurrogate);
    let aad_f = try_compute_dynamic_capital_kva_simd_aad(
        &cfg,
        &market,
        &ext,
        &opt_frozen,
        &trades,
        &times,
        None,
    )
    .expect("FrozenSurrogate SIMD AAD");
    assert_close(
        aad_f.valuation.kva,
        aad.valuation.kva,
        1e-14,
        1e-14,
        "FrozenSurrogate primal parity",
    );
    assert!(
        aad_f.diagnostics.peak_tape_ops <= aad.diagnostics.peak_tape_ops,
        "FrozenSurrogate peak tape ops ({}) should be <= FullRegressionVjp ({})",
        aad_f.diagnostics.peak_tape_ops,
        aad.diagnostics.peak_tape_ops
    );
    assert!(
        aad_f.kva_gradients.ext.base.d_fx_spots[0].is_finite()
            && aad_f.kva_gradients.capital.d_hurdle_rate.is_finite()
    );

    // Verify O(1-chunk) peak tape memory: n_paths=16 vs n_paths=64 have identical peak_tape_ops!
    let cfg_16 = cfg.clone().with_paths(16);
    let cfg_64 = cfg.clone().with_paths(64);
    let rep_16 = try_compute_dynamic_capital_kva_simd_aad(
        &cfg_16, &market, &ext, &opt, &trades, &times, None,
    )
    .unwrap();
    let rep_64 = try_compute_dynamic_capital_kva_simd_aad(
        &cfg_64, &market, &ext, &opt, &trades, &times, None,
    )
    .unwrap();
    assert_eq!(rep_16.diagnostics.simd_lanes, 8);
    assert_eq!(rep_16.diagnostics.n_simd_chunks, 2);
    assert_eq!(rep_64.diagnostics.n_simd_chunks, 8);
    assert_eq!(
        rep_16.diagnostics.prefix_tape_ops, rep_64.diagnostics.prefix_tape_ops,
        "prefix tape ops must be independent of n_paths"
    );
    assert_eq!(
        rep_16.diagnostics.peak_tape_ops, rep_64.diagnostics.peak_tape_ops,
        "peak SIMD tape ops must be O(1-chunk), strictly independent of n_paths"
    );
}

// ===========================================================================
// Par-Quote IFT Pullback P&L Invariance
// ===========================================================================

#[test]
fn par_quote_ift_pullback_pnl_invariance() {
    let ref_date = Date::from_ymd(2025, 1, 2).unwrap();
    let usd_q = [0.042, 0.040, 0.039, 0.038];
    let eur_q = [0.028, 0.027, 0.026, 0.025];
    let sys_base = bootstrap_usd_eur_system(ref_date, &usd_q, &eur_q);
    let ift = &sys_base.sensitivity;
    let mkt_base = market_from_multicurve(ref_date, &sys_base);
    let ext = CgXvaMarketExtensions::default();
    let trades = vec![
        usd_swap(5_000_000.0, 0.037, 4, true),
        eur_swap(3_000_000.0, 0.025, false),
        CgXvaTradeSpec::FxForward(CamFxForward::from_strike(1, 2_000_000.0, 1.11, 2.0, true)),
    ];
    let cfg = CgXvaConfig::default().with_paths(48).with_seed(0x5507_u64);
    let times = vec![0.5, 1.0, 2.0, 3.0];

    let mut cap = DynamicCapitalKvaSpec::basel_endgame_default(0.11);
    cap.smooth_mode = SmoothClampMode::SmoothC2 { eps: 1e-2 };
    cap.fungible_reserve_fraction = 1.0;
    cap.fca_cva_deduction_weight = 1.0;
    cap.fca_kva_deduction_weight = 1.0;
    let opt = DynamicCapitalKvaOptions::new(cap);

    let aad = try_compute_dynamic_capital_kva_simd_aad(
        &cfg,
        &mkt_base,
        &ext,
        &opt,
        &trades,
        &times,
        Some(CgXvaParPullback::discount_factors(ift)),
    )
    .expect("SIMD AAD with IFT par pullback");
    let par = aad
        .par_quote_sensitivities
        .as_ref()
        .expect("par quote sensitivities present");
    assert_eq!(par.d_kva_d_par_quotes.len(), 8);

    // 1. Exact first-order zero-to-par invariance: delta_zero^T * dz == delta_par^T * dc_par (< 1e-12).
    let all_times: Vec<f64> = mkt_base
        .zero_curves
        .iter()
        .flat_map(|c| c.pillar_times.iter().copied())
        .collect();
    let all_dfs = &sys_base.parameters;
    let dc_par = vec![
        1.0e-4, 1.5e-4, -0.8e-4, 2.2e-4, -1.1e-4, 0.6e-4, 1.8e-4, -0.5e-4,
    ];
    let d_df = sys_base.jvp(&dc_par);
    let dz: Vec<f64> = d_df
        .iter()
        .zip(&all_times)
        .zip(all_dfs)
        .map(|((&ddf, &t), &df)| -ddf / (t * df))
        .collect();
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let flat_z = |g: &ql_xva::DynamicCapitalGradientBundle| -> Vec<f64> {
        g.ext.base.d_zero_rates.iter().flatten().copied().collect()
    };
    assert_close(
        dot(&flat_z(&aad.t0_mtm_gradients), &dz),
        dot(&par.d_t0_mtm_d_par_quotes, &dc_par),
        1e-12,
        1e-12,
        "exact zero-to-par IFT invariance t0_mtm",
    );
    assert_close(
        dot(&flat_z(&aad.cva_gradients), &dz),
        dot(&par.d_cva_d_par_quotes, &dc_par),
        1e-12,
        1e-12,
        "exact zero-to-par IFT invariance CVA",
    );
    assert_close(
        dot(&flat_z(&aad.kva_gradients), &dz),
        dot(&par.d_kva_d_par_quotes, &dc_par),
        1e-12,
        1e-12,
        "exact zero-to-par IFT invariance KVA",
    );
    assert_close(
        dot(&flat_z(&aad.total_xva_gradients), &dz),
        dot(&par.d_total_xva_d_par_quotes, &dc_par),
        1e-12,
        1e-12,
        "exact zero-to-par IFT invariance TotalXVA",
    );

    // 2. End-to-end re-bootstrapped central FD P&L invariance under simultaneous multi-pillar bump.
    let dq = [
        1.0e-6, 0.8e-6, -0.5e-6, 1.2e-6, -0.7e-6, 0.9e-6, 0.6e-6, -1.0e-6,
    ];
    let usd_p = [
        usd_q[0] + dq[0],
        usd_q[1] + dq[1],
        usd_q[2] + dq[2],
        usd_q[3] + dq[3],
    ];
    let eur_p = [
        eur_q[0] + dq[4],
        eur_q[1] + dq[5],
        eur_q[2] + dq[6],
        eur_q[3] + dq[7],
    ];
    let usd_m = [
        usd_q[0] - dq[0],
        usd_q[1] - dq[1],
        usd_q[2] - dq[2],
        usd_q[3] - dq[3],
    ];
    let eur_m = [
        eur_q[0] - dq[4],
        eur_q[1] - dq[5],
        eur_q[2] - dq[6],
        eur_q[3] - dq[7],
    ];
    let mkt_p = market_from_multicurve(
        ref_date,
        &bootstrap_usd_eur_system(ref_date, &usd_p, &eur_p),
    );
    let mkt_m = market_from_multicurve(
        ref_date,
        &bootstrap_usd_eur_system(ref_date, &usd_m, &eur_m),
    );
    let val_p =
        try_evaluate_dynamic_capital_kva(&cfg, &mkt_p, &ext, &opt, &trades, &times).unwrap();
    let val_m =
        try_evaluate_dynamic_capital_kva(&cfg, &mkt_m, &ext, &opt, &trades, &times).unwrap();

    let dot_dq = |g: &[f64]| g.iter().zip(&dq).map(|(a, b)| a * b).sum::<f64>();
    assert_close(
        dot_dq(&par.d_t0_mtm_d_par_quotes),
        0.5 * (val_p.t0_mtm - val_m.t0_mtm),
        1e-4,
        1e-4,
        "par-quote IFT P&L invariance t0_mtm",
    );
    assert_close(
        dot_dq(&par.d_cva_d_par_quotes),
        0.5 * (val_p.cva - val_m.cva),
        1e-4,
        1e-4,
        "par-quote IFT P&L invariance CVA",
    );
    assert_close(
        dot_dq(&par.d_kva_d_par_quotes),
        0.5 * (val_p.kva - val_m.kva),
        1e-4,
        1e-4,
        "par-quote IFT P&L invariance KVA",
    );
    assert_close(
        dot_dq(&par.d_total_xva_d_par_quotes),
        0.5 * (val_p.total_xva - val_m.total_xva),
        1e-4,
        1e-4,
        "par-quote IFT P&L invariance TotalXVA",
    );
}

// ===========================================================================
// Error Contracts & Zero Tape Leaks (TapeScope & SimdTapeScope)
// ===========================================================================

#[test]
fn error_contracts_and_zero_tape_leaks() {
    let market = usd_eur_market();
    let ext = CgXvaMarketExtensions::default();
    let trades = vec![usd_swap(2_000_000.0, 0.036, 3, true)];
    let cfg = CgXvaConfig::default().with_paths(16).with_seed(0x5508_u64);
    let times = vec![0.5, 1.0, 2.0];

    let bad_specs: Vec<(&str, DynamicCapitalKvaSpec<f64>)> = vec![
        ("nan_hurdle", {
            let mut s = DynamicCapitalKvaSpec::basel_endgame_default(f64::NAN);
            s.hurdle_rate = f64::NAN;
            s
        }),
        ("neg_cet1", {
            let mut s = DynamicCapitalKvaSpec::basel_endgame_default(0.10);
            s.cet1_plus_buffers_ratio = -0.01;
            s
        }),
        ("floor_gt_1", {
            let mut s = DynamicCapitalKvaSpec::basel_endgame_default(0.10);
            s.output_floor_ratio = 1.2;
            s
        }),
        ("bad_sector", {
            let mut s = DynamicCapitalKvaSpec::basel_endgame_default(0.10);
            s.cva_sa_sector = 9;
            s
        }),
        ("bad_m_cva", {
            let mut s = DynamicCapitalKvaSpec::basel_endgame_default(0.10);
            s.sa_cva_m_cva = 0.5;
            s
        }),
        ("zero_smooth_eps", {
            let mut s = DynamicCapitalKvaSpec::basel_endgame_default(0.10);
            s.smooth_mode = SmoothClampMode::SmoothC2 { eps: 0.0 };
            s
        }),
        ("bad_hom_rel_eps", {
            let mut s = DynamicCapitalKvaSpec::basel_endgame_default(0.10);
            s.smooth_mode = SmoothClampMode::HomogeneousSmoothC2 { rel_eps: 0.6 };
            s
        }),
        ("bad_irb_pd", {
            let mut s = DynamicCapitalKvaSpec::basel_endgame_default(0.10);
            s.internal_model_rwa = DynamicInternalModelRwaSpec::IrbVasicek {
                pd: 1.0,
                lgd: 0.45,
                ead_imm_scale: 1.0,
                include_cva_rwa: true,
            };
            s
        }),
        ("bad_hedge_ratio", {
            let mut s = DynamicCapitalKvaSpec::basel_endgame_default(0.10);
            s.cva_hedges = vec![DynamicCvaHedgeSpec::SingleNameCdsDeltaRatio {
                ratio: 1.5,
                ba_cva_hedge_correlation: 1.0,
            }];
            s
        }),
        ("bad_surrogate_degree", {
            let mut s = DynamicCapitalKvaSpec::basel_endgame_default(0.10);
            s.surrogate.degree = 99;
            s
        }),
    ];

    for (name, bad) in bad_specs {
        let opt = DynamicCapitalKvaOptions::new(bad);
        let res = try_evaluate_dynamic_capital_kva(&cfg, &market, &ext, &opt, &trades, &times);
        assert!(res.is_err(), "{name} should return typed error");
        let simd_res = try_compute_dynamic_capital_kva_simd_aad(
            &cfg, &market, &ext, &opt, &trades, &times, None,
        );
        assert!(
            simd_res.is_err(),
            "{name} SIMD AAD should return typed error"
        );
    }

    // Zero scalar TapeScope leaks on error rollback!
    let guard = TapeScope::guard();
    let anchor = TapeScope::with_active(|t| t.input(1.234));
    let len_before = TapeScope::with_active(|t| t.len());
    let mut bad_cap = DynamicCapitalKvaSpec::basel_endgame_default(TapeVar::from_f64(0.10));
    bad_cap.output_floor_ratio = TapeVar::from_f64(1.5);
    let m_tv = constant_market::<TapeVar<f64>>(&market);
    let e_tv = CgXvaMarketExtensions::<TapeVar<f64>>::default();
    let bad_opt_tv = DynamicCapitalKvaOptions::new(bad_cap);
    let err_tv = try_evaluate_dynamic_capital_kva(&cfg, &m_tv, &e_tv, &bad_opt_tv, &trades, &times);
    assert!(matches!(
        err_tv,
        Err(DynamicCapitalKvaError::InvalidConfig(_))
    ));
    let len_after = TapeScope::with_active(|t| t.len());
    assert_eq!(
        len_after, len_before,
        "scalar TapeScope must roll back cleanly on error (anchor={anchor:?})"
    );
    drop(guard.stop());

    // Zero SimdTapeScope leaks on BOTH success AND error!
    assert!(
        SimdTapeScope::try_with_active(|_| ()).is_none(),
        "no active SIMD tape before calls"
    );
    let ok_opt = DynamicCapitalKvaOptions::new(DynamicCapitalKvaSpec::basel_endgame_default(0.10));
    let _ = try_compute_dynamic_capital_kva_simd_aad(
        &cfg, &market, &ext, &ok_opt, &trades, &times, None,
    )
    .expect("valid SIMD AAD call");
    assert!(
        SimdTapeScope::try_with_active(|_| ()).is_none(),
        "SIMD tape must be cleanly closed after success"
    );
    let mut bad_simd = DynamicCapitalKvaSpec::basel_endgame_default(0.10);
    bad_simd.cva_sa_sector = 0;
    let _ = try_compute_dynamic_capital_kva_simd_aad(
        &cfg,
        &market,
        &ext,
        &DynamicCapitalKvaOptions::new(bad_simd),
        &trades,
        &times,
        None,
    )
    .unwrap_err();
    assert!(
        SimdTapeScope::try_with_active(|_| ()).is_none(),
        "SIMD tape must be cleanly closed after error"
    );
    // Reject DynamicInfJyOverlay cleanly in SIMD AAD without tape leaks.
    let jy_opt = DynamicCapitalKvaOptions::new(DynamicCapitalKvaSpec::basel_endgame_default(0.10))
        .with_inf_jy(DynamicInfJyOverlay {
            real_zero_curve: CgXvaZeroCurveSpec {
                ccy: "USD".into(),
                pillar_times: vec![1.0, 3.0],
                zero_rates: vec![0.015, 0.014],
            },
            real_reversion: 0.04,
            real_vol: 0.008,
            base_cpi: 100.0,
            cpi_vol: 0.018,
            rho_nom_real: 0.5,
            rho_nom_cpi: 0.1,
            rho_real_cpi: -0.1,
            trades: vec![DynamicInfJyZciisTrade {
                notional: 1_000_000.0,
                fixed_rate: 0.02,
                maturity: 2.0,
                receive_inflation: true,
            }],
        });
    assert!(matches!(
        try_compute_dynamic_capital_kva_simd_aad(
            &cfg, &market, &ext, &jy_opt, &trades, &times, None
        ),
        Err(DynamicCapitalKvaError::InvalidConfig(_))
    ));
    assert!(SimdTapeScope::try_with_active(|_| ()).is_none());
}

// ===========================================================================
// Targeted Adversarial Audit Regression Tests
// ===========================================================================

fn deterministic_jy<T: Real>(notional: T) -> DynamicInfJyOverlay<T> {
    DynamicInfJyOverlay {
        real_zero_curve: CgXvaZeroCurveSpec {
            ccy: "USD".into(),
            pillar_times: vec![0.5, 2.],
            zero_rates: vec![T::from_f64(0.005); 2],
        },
        real_reversion: 1e-7,
        real_vol: 0.,
        base_cpi: 100.,
        cpi_vol: 0.,
        rho_nom_real: 0.,
        rho_nom_cpi: 0.,
        rho_real_cpi: 0.,
        trades: vec![DynamicInfJyZciisTrade {
            notional,
            fixed_rate: T::zero(),
            maturity: 1.75,
            receive_inflation: true,
        }],
    }
}

#[test]
fn legacy_addons_validate_terms_and_include_the_overlay_notional_risk() {
    let mut cap =
        DynamicCapitalKvaSpec::from_legacy_kva_spec(&CgXvaKvaSpec::new(0.1, 0.1, 0.5, 0.2));
    let addon = ql_xva::CgXvaKvaTradeAddonSpec {
        maturity: 3.,
        effective_notional: 1000.,
        supervisory_factor: 0.01,
        use_supervisory_duration: false,
    };
    cap.legacy_trade_addons = vec![addon.clone()];
    let options = DynamicCapitalKvaOptions::new(lift_cap::<1>(&cap))
        .with_inf_jy(deterministic_jy(Dual::variable(1e6, 0)))
        .with_record_t0_snapshot(false)
        .with_euler_allocation(true);
    let value = try_evaluate_dynamic_capital_kva(
        &CgXvaConfig::default().with_paths(9),
        &lift_market(&deterministic_vm_market()),
        &Default::default(),
        &options,
        &[usd_swap(1000., 0.02, 3, true)],
        &[0.5, 1.75],
    )
    .unwrap();
    let unit = -(-0.05_f64 * 1.25).exp_m1() / 0.05 * 0.005;
    let active = value.expected_addon_profile[0];
    assert_close(
        active.val,
        10. + 1e6 * unit,
        1e-13,
        0.,
        "base plus inflation",
    );
    assert_close(active.d[0], unit, 1e-13, 0., "inflation notional");
    assert_eq!(
        value.expected_addon_profile[1].into_parts(),
        Dual::from_value(10.).into_parts()
    );
    for bad in [
        ql_xva::CgXvaKvaTradeAddonSpec {
            maturity: -1.,
            ..addon.clone()
        },
        ql_xva::CgXvaKvaTradeAddonSpec {
            effective_notional: f64::NAN,
            ..addon.clone()
        },
        ql_xva::CgXvaKvaTradeAddonSpec {
            supervisory_factor: -0.02,
            ..addon
        },
    ] {
        cap.legacy_trade_addons[0] = bad;
        assert!(cap.validate(2, 1).is_err());
    }
}

#[test]
fn overlay_settlements_and_trade_resets_share_one_grid() {
    let market = usd_eur_market();
    let mut jy = deterministic_jy(1e5);
    jy.trades[0].maturity = 0.5 - 1.25e-12;
    let options = DynamicCapitalKvaOptions::new(DynamicCapitalKvaSpec::basel_endgame_default(0.10))
        .with_inf_jy(jy);
    let cfg = CgXvaConfig::default().with_paths(17).with_seed(42);
    let swap = |start_time, notional| {
        CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
            ccy_idx: 0,
            notional,
            start_time,
            payment_times: vec![1., 2., 3.],
            accruals: vec![0.5, 1., 1.],
            fixed_rate: 0.036,
            is_payer: true,
        })
    };
    let trades = [swap(0.5 + 1.25e-12, 1e6), swap(0.5 - 1.25e-12, 0.)];
    let price = |n| {
        try_evaluate_dynamic_capital_kva(
            &cfg,
            &market,
            &Default::default(),
            &options,
            &trades[..n],
            &[0.5, 1., 1.5, 2., 2.5],
        )
        .unwrap()
    };
    // The second swap only repeats dates already required by the book.
    assert_eq!(price(1).discounted_epe, price(2).discounted_epe);
}

#[test]
fn inf_jy_small_cpi_diffusion_keeps_the_linear_payoff_limit() {
    // At zero nominal and real rates, a unit-year payment on a 1/sigma
    // notional converges pathwise to the same standard normal draw.
    let price = |sigma: f64| {
        let mut jy = deterministic_jy(1. / sigma);
        jy.cpi_vol = sigma;
        jy.real_zero_curve.zero_rates.fill(0.);
        jy.trades[0].maturity = 1.;
        let options =
            DynamicCapitalKvaOptions::new(DynamicCapitalKvaSpec::basel_endgame_default(0.1))
                .with_inf_jy(jy)
                .with_csa(CgXvaCsaSpec::zero_threshold(1).with_thresholds(1e150, 1e150));
        try_evaluate_dynamic_capital_kva(
            &CgXvaConfig::default().with_paths(17),
            &deterministic_vm_market(),
            &Default::default(),
            &options,
            &[],
            &[0.5, 1.],
        )
        .unwrap()
    };
    let reference = price(1e-8);
    assert!(reference.cva > 0.);
    for sigma in [1e-14, 1e-30, 1e-150] {
        let v = price(sigma);
        assert_close(v.cva, reference.cva, 1e-7, 0., "CPI CVA limit");
        for (x, y) in v.discounted_epe.iter().zip(&reference.discounted_epe) {
            assert_close(*x, *y, 1e-7, 0., "CPI exposure limit");
        }
    }
}

#[test]
fn inf_jy_cva_labels_follow_margin_and_unpaid_inflation_settlement() {
    let mut market = deterministic_vm_market();
    market.zero_curves[0].zero_rates.fill(0.03);
    market.ir_reversions[0] = 1e-7;
    let mut m = lift_market::<2>(&market);
    m.zero_curves[0].zero_rates.fill(Dual::variable(0.03, 0));
    let mut jy = deterministic_jy(Dual::from_value(1e6));
    jy.real_zero_curve.zero_rates.fill(Dual::variable(0.005, 1));
    for (lag, threshold, times) in [
        (1, 1e8, [0.5, 1., 2.]),
        (0, 0., [0.5, 1., 1.75]),
        (1, 0., [0.5, 1., 2.]),
    ] {
        let csa = CgXvaCsaSpec::zero_threshold(lag).with_thresholds(threshold, threshold);
        let options = DynamicCapitalKvaOptions::new(DynamicCapitalKvaSpec::basel_endgame_default(
            Dual::from_value(0.11),
        ))
        .with_inf_jy(jy.clone())
        .with_csa(lift_csa(&csa))
        .with_euler_allocation(true);
        let val = try_evaluate_dynamic_capital_kva(
            &CgXvaConfig::default().with_paths(9),
            &m,
            &Default::default(),
            &options,
            &[],
            &times,
        )
        .unwrap();
        let snap = val.t0_snapshot.unwrap();
        let inf = snap
            .sa_cva_factors
            .iter()
            .position(|f| f.factor_id == "INF_USD_Parallel")
            .unwrap();
        assert_close(
            snap.cva_ir_parallel_dv01_raw[0].val,
            val.cva.d[0],
            1e-5,
            1e-6,
            "nominal rate",
        );
        assert_close(
            snap.sa_cva_cva_sensis[inf].val,
            -val.cva.d[1],
            1e-5,
            1e-6,
            "minus real rate",
        );
        assert_close(
            val.trade_allocations[0].kva.val,
            val.kva.val,
            1e-12,
            1e-10,
            "inflation KVA",
        );
    }
}

#[test]
fn inf_jy_joint_law_martingale_off_grid_saccr_and_euler_parity() {
    let mut market = usd_eur_market();
    market.ir_vols = vec![0.010, 0.008];
    market.ir_reversions = vec![1e-6, 1e-6];
    let ext = CgXvaMarketExtensions::default();
    let cfg = CgXvaConfig::default()
        .with_paths(2048)
        .with_seed(0x5510_u64);
    let times = vec![0.5, 1.0, 2.0, 3.0];

    let mk_jy = |rho_nom_cpi: f64, maturity: f64, fixed_rate: f64, notional: f64| {
        DynamicInfJyOverlay {
            real_zero_curve: CgXvaZeroCurveSpec {
                ccy: "USD".into(),
                pillar_times: vec![0.5, 1.0, 2.0, 5.0],
                zero_rates: vec![0.015, 0.014, 0.013, 0.012],
            },
            real_reversion: 1e-6,
            real_vol: 0.007,
            base_cpi: 100.0,
            cpi_vol: 0.025, // strictly > ir_vol[0] = 0.010 (triggers pivoted Cholesky row swap)
            rho_nom_real: 0.55,
            rho_nom_cpi,
            rho_real_cpi: -0.15,
            trades: vec![DynamicInfJyZciisTrade {
                notional,
                fixed_rate,
                maturity,
                receive_inflation: true,
            }],
        }
    };

    // CRE52.57 keeps inflation and nominal rate derivatives in separate hedging sets.
    let mut cap = DynamicCapitalKvaSpec::basel_endgame_default(0.10);
    cap.smooth_mode = SmoothClampMode::Exact;
    let opt = DynamicCapitalKvaOptions::new(cap).with_inf_jy(mk_jy(0., 3., 0.02, 1_000_000.));
    let swaps = [usd_swap(1_000_000., 0.04, 3, false)];
    let ns = build_t0_sa_ccr_netting_set(&market, &ext, &opt, &swaps, cfg.mpor_years).unwrap();
    let static_ir = try_compute_sa_ccr_ead(&ns).unwrap().add_on_ir;
    let dynamic = try_evaluate_dynamic_capital_kva(
        &cfg.clone().with_paths(32),
        &market,
        &ext,
        &opt,
        &swaps,
        &times,
    )
    .unwrap();
    let expected = 2. * 1_000_000. * 0.005 * (-(-0.15_f64).exp_m1() / 0.05);
    for actual in [static_ir, dynamic.t0_snapshot.unwrap().sa_ccr.add_on_ir] {
        assert_close(actual, expected, 1e-14, 1e-12, "USD inflation and rates");
    }

    // 1. Exact Q^{N_0} martingale conservation & variance scale for BOTH rho_nom_cpi = 0.0 and 0.15,
    //    plus off-grid maturity cashflow capture at maturity = 1.75 inside (1.0, 2.0].
    for rho_nc in [0.0, 0.15] {
        let jy = mk_jy(rho_nc, 1.75, 0.005, 5_000_000.0);
        let cap = DynamicCapitalKvaSpec::basel_endgame_default(0.10);
        // Zero-collateral MPoR cashflow-gap CSA (huge threshold) exposes unpaid off-grid maturity CF at t=2.0.
        let csa = CgXvaCsaSpec::zero_threshold(1)
            .with_thresholds(1e12, 1e12)
            .with_mpor_cashflow_gap(true);
        let opt = DynamicCapitalKvaOptions::new(cap)
            .with_csa(csa)
            .with_inf_jy(jy.clone());
        let val = try_evaluate_dynamic_capital_kva(&cfg, &market, &ext, &opt, &[], &times)
            .expect("InfJy martingale evaluation");
        assert!(
            val.t0_mtm.abs() > 100_000.0,
            "off-market ZCIIS should have large non-zero t0_mtm, got {}",
            val.t0_mtm
        );
        // Pre-maturity dates t=0.5, 1.0: E[V(t)/N_0(t)] == discounted_epe - discounted_ene == t0_mtm.
        for m in [0usize, 1] {
            let mart = val.discounted_epe[m] - val.discounted_ene[m];
            assert_close(
                mart,
                val.t0_mtm,
                2.5e-2,
                5_000.0,
                &format!("InfJy rho_nc={rho_nc} martingale t={}", times[m]),
            );
        }
        // Check L1 dispersion at t=1.0 is consistent with cpi_vol=0.025 (not inflated by 1/rho_nc!).
        let l1_at_1 = val.discounted_epe[1] + val.discounted_ene[1];
        assert!(
            l1_at_1 < 350_000.0,
            "InfJy rho_nc={rho_nc}: L1 dispersion {l1_at_1} exploded (pivoted Cholesky regression)"
        );
        // Post-maturity t=2.0 captures off-grid maturity=1.75 cashflow: E[cf(1.75)/N_0(1.75)] == t0_mtm!
        let cf_mart = val.discounted_epe[2] - val.discounted_ene[2];
        assert_close(
            cf_mart,
            val.t0_mtm,
            2.5e-2,
            5_000.0,
            &format!("InfJy rho_nc={rho_nc} off-grid maturity=1.75 cashflow capture"),
        );

        // 2. Exact t=0 SA-CCR parity vs build_t0_sa_ccr_netting_set (< 1e-12).
        let snap = val.t0_snapshot.as_ref().unwrap();
        let ns_t0 = build_t0_sa_ccr_netting_set(&market, &ext, &opt, &[], cfg.mpor_years)
            .expect("build_t0_sa_ccr_netting_set with InfJy");
        let saccr_ref = try_compute_sa_ccr_ead(&ns_t0).expect("reference SA-CCR");
        assert_close(
            snap.sa_ccr.ead,
            saccr_ref.ead,
            1e-12,
            1e-12,
            &format!("InfJy rho_nc={rho_nc} t=0 SA-CCR EAD parity"),
        );
        assert_close(
            snap.sa_ccr.add_on_ir,
            saccr_ref.add_on_ir,
            1e-12,
            1e-12,
            &format!("InfJy rho_nc={rho_nc} t=0 SA-CCR IR add-on parity"),
        );
    }

    // 3. Dual<1> AD lanes preserved on InfJy tr.notional in BOTH SA-CCR and full valuation.
    let cfg_s = CgXvaConfig::default().with_paths(64).with_seed(0x5511_u64);
    let jy_f = mk_jy(0.15, 2.5, 0.020, 4_000_000.0);
    let cap_f = DynamicCapitalKvaSpec::basel_endgame_default(0.10);
    let m_d = lift_market::<1>(&market);
    let e_d = lift_ext::<1>(&ext);
    let jy_d = DynamicInfJyOverlay {
        real_zero_curve: CgXvaZeroCurveSpec {
            ccy: "USD".into(),
            pillar_times: jy_f.real_zero_curve.pillar_times.clone(),
            zero_rates: jy_f
                .real_zero_curve
                .zero_rates
                .iter()
                .map(|&r| Dual::<1>::from_value(r))
                .collect(),
        },
        real_reversion: jy_f.real_reversion,
        real_vol: jy_f.real_vol,
        base_cpi: jy_f.base_cpi,
        cpi_vol: jy_f.cpi_vol,
        rho_nom_real: jy_f.rho_nom_real,
        rho_nom_cpi: jy_f.rho_nom_cpi,
        rho_real_cpi: jy_f.rho_real_cpi,
        trades: vec![DynamicInfJyZciisTrade {
            notional: Dual::variable(4_000_000.0, 0),
            fixed_rate: Dual::from_value(0.020),
            maturity: 2.5,
            receive_inflation: true,
        }],
    };
    let opt_d = DynamicCapitalKvaOptions::new(lift_cap::<1>(&cap_f)).with_inf_jy(jy_d);
    let val_d = try_evaluate_dynamic_capital_kva(&cfg_s, &m_d, &e_d, &opt_d, &[], &times)
        .expect("InfJy Dual<1> notional eval");
    let ns_d = build_t0_sa_ccr_netting_set(&m_d, &e_d, &opt_d, &[], cfg_s.mpor_years).unwrap();
    let ead_d = try_compute_sa_ccr_ead(&ns_d).unwrap().ead;

    let dn = 10.0;
    let opt_p = DynamicCapitalKvaOptions::new(cap_f.clone()).with_inf_jy(mk_jy(
        0.15,
        2.5,
        0.020,
        4_000_000.0 + dn,
    ));
    let opt_m = DynamicCapitalKvaOptions::new(cap_f.clone()).with_inf_jy(mk_jy(
        0.15,
        2.5,
        0.020,
        4_000_000.0 - dn,
    ));
    let vp = try_evaluate_dynamic_capital_kva(&cfg_s, &market, &ext, &opt_p, &[], &times).unwrap();
    let vm = try_evaluate_dynamic_capital_kva(&cfg_s, &market, &ext, &opt_m, &[], &times).unwrap();
    assert_close(
        val_d.kva.d[0],
        (vp.kva - vm.kva) / (2.0 * dn),
        1e-7,
        1e-9,
        "InfJy Dual<1> dKVA/d(notional) vs central FD",
    );
    assert_close(
        ead_d.d[0],
        (vp.t0_snapshot.as_ref().unwrap().sa_ccr.ead - vm.t0_snapshot.as_ref().unwrap().sa_ccr.ead)
            / (2.0 * dn),
        1e-8,
        1e-9,
        "InfJy build_t0_sa_ccr_netting_set Dual<1> dEAD/d(notional) vs FD",
    );

    // 4. MAR50 INF_USD_Parallel annualized inflation-rate sensitivity parity vs -dCVA/d(r_real)
    //    and Euler attribution isolating InfJy SA-CVA capital without smearing onto non-inf trades.
    let mut cap_sacva = DynamicCapitalKvaSpec::basel_endgame_default(0.10);
    cap_sacva.ccr_sa_risk_weight = 0.0;
    cap_sacva.leverage_ratio_min = 0.0;
    let zero_swap = usd_swap(0.0, 0.038, 3, true);
    let opt_eu = DynamicCapitalKvaOptions::new(cap_sacva.clone())
        .with_inf_jy(jy_f.clone())
        .with_euler_allocation(true);
    let v_eu =
        try_evaluate_dynamic_capital_kva(&cfg_s, &market, &ext, &opt_eu, &[zero_swap], &times)
            .unwrap();
    let snap = v_eu.t0_snapshot.as_ref().unwrap();
    let inf_pos = snap
        .sa_cva_factors
        .iter()
        .position(|f| f.factor_id == "INF_USD_Parallel")
        .expect("INF_USD_Parallel factor");
    let dr = 1e-5;
    let mut jy_rp = jy_f.clone();
    let mut jy_rm = jy_f.clone();
    for r in &mut jy_rp.real_zero_curve.zero_rates {
        *r += dr;
    }
    for r in &mut jy_rm.real_zero_curve.zero_rates {
        *r -= dr;
    }
    let vp_r = try_evaluate_dynamic_capital_kva(
        &cfg_s,
        &market,
        &ext,
        &DynamicCapitalKvaOptions::new(cap_sacva.clone()).with_inf_jy(jy_rp),
        &[],
        &times,
    )
    .unwrap();
    let vm_r = try_evaluate_dynamic_capital_kva(
        &cfg_s,
        &market,
        &ext,
        &DynamicCapitalKvaOptions::new(cap_sacva).with_inf_jy(jy_rm),
        &[],
        &times,
    )
    .unwrap();
    let fd_d_cva_d_inf = -(vp_r.cva - vm_r.cva) / (2.0 * dr);
    assert_close(
        snap.sa_cva_cva_sensis[inf_pos],
        fd_d_cva_d_inf,
        1e-4,
        1e-2,
        "MAR50 INF_USD_Parallel annualized inflation-rate sensitivity vs -dCVA/d(r_real)",
    );
    assert_eq!(v_eu.trade_allocations.len(), 2);
    assert_close(
        v_eu.trade_allocations[0].kva,
        0.0,
        1e-12,
        1e-11,
        "zero-notional non-inflation swap must receive 0 InfJy SA-CVA KVA (no smearing)",
    );
    assert_close(
        v_eu.trade_allocations[1].kva,
        v_eu.kva,
        1e-11,
        1e-11,
        "InfJy ZCIIS receives 100% of inflation SA-CVA KVA",
    );

    // 5. Invalid real_zero_curve pillars must return typed InvalidConfig without panicking.
    for bad_pillars in [vec![2.0, 1.0], vec![0.0, 1.0], vec![f64::NAN, 1.0]] {
        let mut bad_jy = jy_f.clone();
        bad_jy.real_zero_curve.pillar_times = bad_pillars;
        bad_jy.real_zero_curve.zero_rates = vec![0.015, 0.014];
        let bad_opt = DynamicCapitalKvaOptions::new(cap_f.clone()).with_inf_jy(bad_jy);
        assert!(matches!(
            try_evaluate_dynamic_capital_kva(&cfg_s, &market, &ext, &bad_opt, &[], &times),
            Err(DynamicCapitalKvaError::InvalidConfig(_))
        ));
        assert!(matches!(
            build_t0_sa_ccr_netting_set(&market, &ext, &bad_opt, &[], cfg_s.mpor_years),
            Err(DynamicCapitalKvaError::InvalidConfig(_))
        ));
    }
}

#[test]
fn foreign_bermudan_projects_exercise_delta_through_the_frozen_policy() {
    let mut m = usd_eur_market();
    m.ir_reversions.fill(1e-7);
    let cfg = CgXvaConfig::default().with_paths(17).with_seed(0x5506);
    let times = [0.5, 1., 1.5, 2., 2.5, 3.];
    let cap = DynamicCapitalKvaSpec::basel_endgame_default(0.11);
    let csa = CgXvaCsaSpec::zero_threshold(1);
    let options = DynamicCapitalKvaOptions::new(cap.clone()).with_csa(csa.clone());
    let mut active = lift_market::<2>(&m);
    active.fx_spots[0] = Dual::variable(m.fx_spots[0], 0);
    for r in &mut active.zero_curves[1].zero_rates {
        *r = Dual::variable(r.val, 1);
    }
    for settlement in [
        BermudanSettlement::Physical,
        BermudanSettlement::CashSettled,
    ] {
        let trades = [CgXvaTradeSpec::BermudanSwaption(CamBermudanSwaption::new(
            1,
            5e6,
            0.022,
            vec![1., 2.],
            vec![2., 3., 4.],
            vec![1.; 3],
            true,
            settlement,
        ))];
        let aad = try_compute_dynamic_capital_kva_simd_aad(
            &cfg,
            &m,
            &Default::default(),
            &options,
            &trades,
            &times,
            None,
        )
        .unwrap();
        let dual = try_evaluate_dynamic_capital_kva(
            &cfg,
            &active,
            &Default::default(),
            &DynamicCapitalKvaOptions::new(lift_cap(&cap)).with_csa(lift_csa(&csa)),
            &trades,
            &times,
        )
        .unwrap();
        let s = aad.valuation.t0_snapshot.unwrap();
        assert_close(
            s.cva_fx_deltas_cash_per_spot[0],
            dual.cva.d[0],
            1e-9,
            1e-7,
            "FX continuation delta",
        );
        assert_close(
            s.cva_ir_parallel_dv01_raw[1],
            dual.cva.d[1],
            1e-5,
            1e-5,
            "IR continuation delta",
        );
        let g = aad.kva_gradients.ext.base;
        assert_close(g.d_fx_spots[0], dual.kva.d[0], 1e-8, 1e-7, "FX KVA");
        assert_close(
            g.d_zero_rates[1].iter().sum(),
            dual.kva.d[1],
            1e-8,
            1e-7,
            "IR KVA",
        );
    }
}

#[test]
fn bermudan_swaption_full_regression_vjp_simd_aad_vs_fd_and_dual() {
    let market = usd_eur_market();
    let ext = CgXvaMarketExtensions::default();
    // Physical Bermudan swaption (ATM so paths diverge across exercise dates [1.0, 2.0, 3.0])
    // paired with a VanillaSwap and MtmResetXccy so deterministic non-Bermudan resets AND
    // path-dependent Bermudan post-exercise/pre-exercise gradients are all active together.
    let trades = vec![
        CgXvaTradeSpec::BermudanSwaption(
            CamBermudanSwaption::new(
                0,
                5_000_000.0,
                0.0375,
                vec![1.0, 2.0, 3.0],
                vec![2.0, 3.0, 4.0],
                vec![1.0, 1.0, 1.0],
                true,
                BermudanSettlement::Physical,
            )
            .with_regression(CamAmcBasisKind::Chebyshev, 2, 1e-8),
        ),
        usd_swap(3_000_000.0, 0.037, 4, false),
        CgXvaTradeSpec::MtmResetXccy(CamFxResetSwap {
            foreign_ccy_idx: 1,
            foreign_notional: 2_000_000.0,
            start_time: 0.0,
            payment_times: vec![1.0, 2.0, 3.0],
            accruals: vec![1.0, 1.0, 1.0],
            domestic_leg: XccyLegKind::Floating { spread: 0.001 },
            foreign_leg: XccyLegKind::Floating { spread: 0.0 },
            receive_foreign_leg: true,
            exchange_initial_notional: false,
            exchange_final_notional: true,
        }),
    ];
    // Include intra-coupon exposure dates (0.5, 1.5, 2.5, 3.5) so post-exercise Bermudan swaps
    // and deterministic non-Bermudan trades BOTH produce active past-reset derivatives!
    let times = vec![0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5];
    let cfg = CgXvaConfig::default().with_paths(32).with_seed(0x5512_u64);

    let mut cap = DynamicCapitalKvaSpec::basel_endgame_default(0.11);
    cap.smooth_mode = SmoothClampMode::SmoothC2 { eps: 1e-2 };
    cap.fungible_reserve_fraction = 0.75;
    cap.fca_cva_deduction_weight = 0.60;
    cap.fca_kva_deduction_weight = 0.60;
    let opt = DynamicCapitalKvaOptions::new(cap.clone())
        .with_surrogate_adjoint_mode(SurrogateAdjointMode::FullRegressionVjp);

    let aad =
        try_compute_dynamic_capital_kva_simd_aad(&cfg, &market, &ext, &opt, &trades, &times, None)
            .expect("Bermudan FullRegressionVjp SIMD AAD");

    // 1. Exact parity vs Dual<6> across USD/EUR zero rates, FX spot, and cpty hazard rates.
    let mut m_d = lift_market::<6>(&market);
    let e_d = lift_ext::<6>(&ext);
    m_d.zero_curves[0].zero_rates[1] = Dual::variable(market.zero_curves[0].zero_rates[1], 0);
    m_d.zero_curves[0].zero_rates[3] = Dual::variable(market.zero_curves[0].zero_rates[3], 1);
    m_d.zero_curves[1].zero_rates[2] = Dual::variable(market.zero_curves[1].zero_rates[2], 2);
    m_d.fx_spots[0] = Dual::variable(market.fx_spots[0], 3);
    m_d.cpty_hazard.hazard_rates[0] = Dual::variable(market.cpty_hazard.hazard_rates[0], 4);
    m_d.cpty_hazard.hazard_rates[1] = Dual::variable(market.cpty_hazard.hazard_rates[1], 5);
    let opt_d = DynamicCapitalKvaOptions::new(lift_cap::<6>(&cap)).with_record_t0_snapshot(false);
    let val_d = try_evaluate_dynamic_capital_kva(&cfg, &m_d, &e_d, &opt_d, &trades, &times)
        .expect("Bermudan Dual<6>");

    let checks = [
        (
            "usd_z1",
            aad.cva_gradients.ext.base.d_zero_rates[0][1],
            aad.kva_gradients.ext.base.d_zero_rates[0][1],
            aad.total_xva_gradients.ext.base.d_zero_rates[0][1],
        ),
        (
            "usd_z3",
            aad.cva_gradients.ext.base.d_zero_rates[0][3],
            aad.kva_gradients.ext.base.d_zero_rates[0][3],
            aad.total_xva_gradients.ext.base.d_zero_rates[0][3],
        ),
        (
            "eur_z2",
            aad.cva_gradients.ext.base.d_zero_rates[1][2],
            aad.kva_gradients.ext.base.d_zero_rates[1][2],
            aad.total_xva_gradients.ext.base.d_zero_rates[1][2],
        ),
        (
            "fx_spot",
            aad.cva_gradients.ext.base.d_fx_spots[0],
            aad.kva_gradients.ext.base.d_fx_spots[0],
            aad.total_xva_gradients.ext.base.d_fx_spots[0],
        ),
        (
            "cpty_h0",
            aad.cva_gradients.ext.base.d_cpty_hazard_rates[0],
            aad.kva_gradients.ext.base.d_cpty_hazard_rates[0],
            aad.total_xva_gradients.ext.base.d_cpty_hazard_rates[0],
        ),
        (
            "cpty_h1",
            aad.cva_gradients.ext.base.d_cpty_hazard_rates[1],
            aad.kva_gradients.ext.base.d_cpty_hazard_rates[1],
            aad.total_xva_gradients.ext.base.d_cpty_hazard_rates[1],
        ),
    ];
    for (l, &(name, gc, gk, gt)) in checks.iter().enumerate() {
        assert_close(
            gc,
            val_d.cva.d[l],
            1e-8,
            1e-7,
            &format!("Bermudan SIMD vs Dual CVA {name}"),
        );
        assert_close(
            gk,
            val_d.kva.d[l],
            1e-8,
            1e-7,
            &format!("Bermudan SIMD vs Dual KVA {name}"),
        );
        assert_close(
            gt,
            val_d.total_xva.d[l],
            1e-8,
            1e-7,
            &format!("Bermudan SIMD vs Dual TotalXVA {name}"),
        );
    }

    // 2. Central FD verification on USD zero rate (where Bermudan exercise/continuation sensitivity
    //    lives) and IR vol[0].
    let bump = 1e-6;
    let (mut mp, mut mm) = (market.clone(), market.clone());
    mp.zero_curves[0].zero_rates[3] += bump;
    mm.zero_curves[0].zero_rates[3] -= bump;
    let vp = try_evaluate_dynamic_capital_kva(&cfg, &mp, &ext, &opt, &trades, &times).unwrap();
    let vm = try_evaluate_dynamic_capital_kva(&cfg, &mm, &ext, &opt, &trades, &times).unwrap();
    assert_close(
        aad.kva_gradients.ext.base.d_zero_rates[0][3],
        (vp.kva - vm.kva) / (2.0 * bump),
        2e-4,
        1e-2,
        "Bermudan SIMD vs central FD KVA usd_z3",
    );
    assert_close(
        aad.total_xva_gradients.ext.base.d_zero_rates[0][3],
        (vp.total_xva - vm.total_xva) / (2.0 * bump),
        2e-4,
        1e-2,
        "Bermudan SIMD vs central FD TotalXVA usd_z3",
    );

    // 3. Also test a second seed where path 0 vs path 1 exercise divergence is reversed
    //    (using ITM receiver Bermudan) to ensure reset_slots never drops deterministic resets.
    let trades_div = vec![
        CgXvaTradeSpec::BermudanSwaption(
            CamBermudanSwaption::new(
                0,
                5_000_000.0,
                0.041,
                vec![1.0, 2.0, 3.0],
                vec![2.0, 3.0, 4.0],
                vec![1.0, 1.0, 1.0],
                false,
                BermudanSettlement::Physical,
            )
            .with_regression(CamAmcBasisKind::Chebyshev, 2, 1e-8),
        ),
        usd_swap(4_000_000.0, 0.036, 4, true),
    ];
    let cfg_div = CgXvaConfig::default().with_paths(16).with_seed(0x5513_u64);
    let aad_div = try_compute_dynamic_capital_kva_simd_aad(
        &cfg_div,
        &market,
        &ext,
        &opt,
        &trades_div,
        &times,
        None,
    )
    .expect("Bermudan divergent path-0/path-1 SIMD AAD");
    let val_d_div =
        try_evaluate_dynamic_capital_kva(&cfg_div, &m_d, &e_d, &opt_d, &trades_div, &times)
            .unwrap();
    assert_close(
        aad_div.kva_gradients.ext.base.d_zero_rates[0][1],
        val_d_div.kva.d[0],
        1e-8,
        1e-7,
        "Bermudan path-0/path-1 divergence SIMD vs Dual KVA usd_z1",
    );
    assert_close(
        aad_div.kva_gradients.ext.base.d_zero_rates[0][3],
        val_d_div.kva.d[1],
        1e-8,
        1e-7,
        "Bermudan path-0/path-1 divergence SIMD vs Dual KVA usd_z3",
    );
}

#[test]
fn small_volatility_fx_option_cva_labels_match_revalued_delta() {
    let mut market = usd_eur_market();
    market.ir_vols.fill(0.);
    market.fx_spots[0] = 1.;
    for c in &mut market.zero_curves {
        c.zero_rates.fill(0.);
    }
    let cfg = CgXvaConfig::default().with_paths(17).with_mpor_years(0.);
    let ext = CgXvaMarketExtensions::default();
    let opt = DynamicCapitalKvaOptions::new(DynamicCapitalKvaSpec::basel_endgame_default(0.1));
    for vol in [1e-13, 5e-5] {
        market.fx_vols[0] = vol;
        for call in [true, false] {
            let tr = [CgXvaTradeSpec::FxOption(CamFxOption::new(
                1, 1e6, 1., 1., call, true,
            ))];
            let v = try_compute_dynamic_capital_kva_simd_aad(
                &cfg,
                &market,
                &ext,
                &opt,
                &tr,
                &[0.5],
                None,
            )
            .unwrap();
            let snap = v.valuation.t0_snapshot.unwrap();
            let delta = v.cva_gradients.ext.base.d_fx_spots[0];
            assert_ne!(delta, 0.);
            assert_close(
                snap.cva_fx_deltas_cash_per_spot[0],
                delta,
                1e-10,
                0.,
                "FX option CVA label",
            );
        }
    }
}

#[test]
fn signed_trade_prefixes_keep_the_same_dynamic_capital_and_allocations() {
    let market = deterministic_vm_market();
    let cfg = CgXvaConfig::default().with_paths(9).with_mpor_years(0.);
    let ext = CgXvaMarketExtensions::default();
    let mut cap = DynamicCapitalKvaSpec::basel_endgame_default(0.11);
    cap.cva_capital_method = DynamicCvaCapitalMethod::BaCva;
    let opt = DynamicCapitalKvaOptions::new(cap).with_euler_allocation(true);
    let value = |book: &[CgXvaTradeSpec]| {
        try_evaluate_dynamic_capital_kva(&cfg, &market, &ext, &opt, book, &[0.5]).unwrap()
    };
    let base = value(&[usd_swap(1., -0.95, 1, true)]);
    let n = 1e308;
    for signs in [[1., 1., -1.], [1., -1., 1.]] {
        let trades = signs.map(|sign| usd_swap(sign * n, -0.95, 1, true));
        let r = value(&trades);
        let simd = try_compute_dynamic_capital_kva_simd_aad(
            &cfg,
            &market,
            &ext,
            &opt,
            &trades,
            &[0.5],
            None,
        )
        .unwrap();
        assert_eq!(r.kva, simd.valuation.kva);
        assert_close(r.t0_mtm / n, 0.95, 1e-14, 0., "opening mark");
        assert_close(
            simd.t0_mtm_gradients.ext.base.d_zero_rates[0][1] / n,
            0.05,
            1e-14,
            0.,
            "opening rate derivative",
        );
        assert_close(r.discounted_epe[0] / n, 0.95, 1e-14, 0., "net EPE");
        assert_close(
            r.expected_ead_profile[0] / n,
            base.expected_ead_profile[0],
            1e-14,
            0.,
            "net EAD",
        );
        assert_close(r.kva / n, base.kva, 1e-14, 0., "net KVA");
        for (trade, sign) in r.trade_allocations.iter().zip(signs) {
            assert_close(
                trade.allocated_epe[0] / n,
                sign * 0.95,
                1e-14,
                0.,
                "signed EPE",
            );
            assert_close(
                trade.total_xva / n,
                sign * base.total_xva,
                1e-14,
                0.,
                "signed XVA",
            );
        }
        let ns = build_t0_sa_ccr_netting_set(&market, &ext, &opt, &trades, 0.).unwrap();
        let static_ead = try_compute_sa_ccr_ead(&ns).unwrap();
        let duration = -(-0.05_f64).exp_m1() / 0.05;
        assert_close(
            static_ead.ead / n,
            1.4 * (0.95 + 0.005 * duration),
            1e-14,
            0.,
            "opening EAD",
        );
    }

    let trades = [1e26, 1., -1e26].map(|n| usd_swap(n, -0.95, 1, true));
    let residual = value(&trades);
    assert_close(
        residual.expected_ead_profile[0],
        base.expected_ead_profile[0],
        1e-14,
        0.,
        "residual EAD",
    );
}

#[test]
fn fixed_ba_hedge_keeps_euler_allocation_even_when_capital_over_ead_overflows() {
    let market = deterministic_vm_market();
    let cfg = CgXvaConfig::default().with_paths(9).with_mpor_years(0.);
    let ext = CgXvaMarketExtensions::default();
    let mut cap = DynamicCapitalKvaSpec::basel_endgame_default(0.11);
    cap.cva_capital_method = DynamicCvaCapitalMethod::BaCva;
    cap.cva_hedges = vec![DynamicCvaHedgeSpec::SingleNameCdsFixed {
        notional: 4e5,
        maturity: 1.5,
        recovery_rate: 0.4,
        tenor: SaCvaTenorV16::Y1,
        reference_rw: 0.065,
        ba_cva_hedge_correlation: 0.7,
    }];
    let opt = DynamicCapitalKvaOptions::new(cap)
        .with_euler_allocation(true)
        .with_record_t0_snapshot(false);
    let r = try_evaluate_dynamic_capital_kva(
        &cfg,
        &market,
        &ext,
        &opt,
        &[usd_swap(1e-305, -0.95, 1, true)],
        &[0.5],
    )
    .unwrap();
    // With vanishing exposure, the hedge's systematic and idiosyncratic
    // contributions recombine to its full discounted amount.
    let hedge = 4e5 * 0.065 * -(-0.05_f64).exp_m1() / 0.05;
    assert_close(
        r.expected_ba_cva_profile[0],
        0.65 * 0.75 * hedge,
        1e-14,
        0.,
        "overhedge",
    );
    assert_close(
        r.trade_allocations[0].kva,
        r.kva,
        1e-14,
        0.,
        "allocated KVA",
    );
}

#[test]
fn capital_profiles_and_ba_cva_survive_large_path_sums() {
    let mut m = usd_eur_market();
    m.ir_vols.fill(0.);
    m.zero_curves[0].zero_rates.fill(0.03);
    let cfg = CgXvaConfig::default().with_paths(128).with_mpor_years(0.);
    let mut cap = DynamicCapitalKvaSpec::basel_endgame_default(0.10);
    cap.cva_capital_method = DynamicCvaCapitalMethod::BaCva;
    cap.saccr_mode = ql_xva::DynamicSaCcrMode::StaticAddonLegacy;
    let opt = DynamicCapitalKvaOptions::new(cap)
        .with_record_t0_snapshot(false)
        .with_euler_allocation(true);
    let value = |n, rate| {
        try_evaluate_dynamic_capital_kva(
            &cfg,
            &m,
            &Default::default(),
            &opt,
            &[usd_swap(n, rate, 4, true)],
            &[0., 0.5],
        )
    };
    let base = value(1., 0.).unwrap();
    let ba_per_ead = 0.65 * -(-0.05_f64 * 3.5).exp_m1() / 1.4;
    for n in [1e-310, 1e307, 1e308] {
        let r = value(n, 0.).unwrap();
        assert_eq!(r.expected_sa_cva_profile, [0., 0.]);
        let tol = if n < f64::MIN_POSITIVE { 1e-8 } else { 1e-12 };
        assert_close(
            r.discounted_epe[0] / n,
            1. - (-0.12_f64).exp(),
            tol,
            0.,
            "opening EPE",
        );
        assert_close(
            r.trade_allocations[0].allocated_epe[0] / n,
            base.discounted_epe[0],
            tol,
            0.,
            "allocated EPE",
        );
        assert_close(
            r.expected_ba_cva_profile[1] / r.expected_ead_profile[1],
            ba_per_ead,
            tol,
            0.,
            "BA-CVA/EAD",
        );
        assert_close(
            r.expected_k_req_profile[1] / n,
            base.expected_k_req_profile[1],
            tol,
            0.,
            "capital",
        );
        assert_close(r.kva / n, base.kva, tol, 0., "KVA");
        assert_close(
            r.trade_allocations[0].total_xva / n,
            base.total_xva,
            tol,
            0.,
            "Euler XVA",
        );
    }
    assert!(matches!(
        value(1e308, -20.),
        Err(DynamicCapitalKvaError::NonFinite(_))
    ));
}

#[test]
fn tenor_normalization_preserves_large_and_small_cash_weights() {
    let mut market = usd_eur_market();
    market.ir_vols.fill(0.);
    market.zero_curves[0].zero_rates.fill(0.03);
    let cfg = CgXvaConfig::default().with_paths(9).with_mpor_years(0.);
    let opts = DynamicCapitalKvaOptions::new(DynamicCapitalKvaSpec::basel_endgame_default(0.1));
    let value = |n| {
        try_evaluate_dynamic_capital_kva(
            &cfg,
            &market,
            &Default::default(),
            &opts,
            &[usd_swap(n, 0., 4, true)],
            &[0.5],
        )
        .unwrap()
        .t0_snapshot
        .unwrap()
    };
    let base = value(1.);
    for n in [1e-310, 1e307] {
        let s = value(n);
        let tol = if n < f64::MIN_POSITIVE { 1e-8 } else { 1e-12 };
        let expected = 0.05 * 3. / -(-0.05_f64 * 3.).exp_m1();
        assert_close(
            s.cva_ir_parallel_dv01_raw[0] / s.cva_ir_lgm_state_sensi[0],
            expected,
            tol,
            0.,
            "IR tenor Jacobian",
        );
        for (&risk, &unit) in s.sa_cva_cva_sensis.iter().zip(&base.sa_cva_cva_sensis) {
            assert_close(risk / n, unit, tol, 1e-11, "normalized SA-CVA");
        }
    }
}

#[test]
fn zero_vol_fx_option_simd_aad_no_nan_and_parity() {
    let mut market = usd_eur_market();
    market.ir_vols = vec![0.0, 0.0];
    market.fx_vols = vec![0.0];
    let ext = CgXvaMarketExtensions::default();
    let trades = vec![
        // ITM call (fwd ~ 1.13 > 1.05) and OTM put (fwd ~ 1.13 > 1.02) + ITM put (fwd < 1.25)
        CgXvaTradeSpec::FxOption(CamFxOption::call(1, 3_000_000.0, 1.05, 2.0, true)),
        CgXvaTradeSpec::FxOption(CamFxOption::put(1, 2_000_000.0, 1.25, 2.5, true)),
        CgXvaTradeSpec::FxOption(CamFxOption::call(1, 1_500_000.0, 1.35, 2.0, false)),
    ];
    let cfg = CgXvaConfig::default().with_paths(16).with_seed(0x5514_u64);
    let times = vec![0.5, 1.0, 1.5, 2.0, 2.5];
    let mut cap = DynamicCapitalKvaSpec::basel_endgame_default(0.10);
    cap.smooth_mode = SmoothClampMode::SmoothC2 { eps: 1e-2 };
    let opt = DynamicCapitalKvaOptions::new(cap.clone())
        .with_surrogate_adjoint_mode(SurrogateAdjointMode::FullRegressionVjp);

    let aad =
        try_compute_dynamic_capital_kva_simd_aad(&cfg, &market, &ext, &opt, &trades, &times, None)
            .expect("zero-vol FxOption SIMD AAD must not produce NaN");
    assert!(aad.valuation.kva.is_finite() && aad.valuation.kva > 0.0);
    assert!(aad.kva_gradients.ext.base.d_fx_spots[0].is_finite());

    let mut m_d = lift_market::<3>(&market);
    let e_d = lift_ext::<3>(&ext);
    m_d.fx_spots[0] = Dual::variable(market.fx_spots[0], 0);
    m_d.zero_curves[0].zero_rates[2] = Dual::variable(market.zero_curves[0].zero_rates[2], 1);
    m_d.zero_curves[1].zero_rates[2] = Dual::variable(market.zero_curves[1].zero_rates[2], 2);
    let opt_d = DynamicCapitalKvaOptions::new(lift_cap::<3>(&cap)).with_record_t0_snapshot(false);
    let val_d = try_evaluate_dynamic_capital_kva(&cfg, &m_d, &e_d, &opt_d, &trades, &times)
        .expect("zero-vol FxOption Dual<3>");

    assert_close(
        aad.kva_gradients.ext.base.d_fx_spots[0],
        val_d.kva.d[0],
        1e-9,
        1e-8,
        "zero-vol FxOption SIMD vs Dual KVA fx_spot",
    );
    assert_close(
        aad.kva_gradients.ext.base.d_zero_rates[0][2],
        val_d.kva.d[1],
        1e-9,
        1e-8,
        "zero-vol FxOption SIMD vs Dual KVA usd_z2",
    );
    assert_close(
        aad.kva_gradients.ext.base.d_zero_rates[1][2],
        val_d.kva.d[2],
        1e-9,
        1e-8,
        "zero-vol FxOption SIMD vs Dual KVA eur_z2",
    );
    assert_close(
        aad.total_xva_gradients.ext.base.d_fx_spots[0],
        val_d.total_xva.d[0],
        1e-9,
        1e-8,
        "zero-vol FxOption SIMD vs Dual TotalXVA fx_spot",
    );
}

#[test]
fn zero_fungible_reserve_and_fca_deduction_boundary_right_derivatives() {
    let market = usd_eur_market();
    let ext = CgXvaMarketExtensions::default();
    let trades = multiccy_capital_portfolio();
    let cfg = CgXvaConfig::default().with_paths(32).with_seed(0x5515_u64);
    let times = vec![0.5, 1.0, 2.0, 3.0];

    for (label, smooth, cva_method) in [
        (
            "exact_sacva",
            SmoothClampMode::Exact,
            DynamicCvaCapitalMethod::SaCva,
        ),
        (
            "smooth_c2_sacva",
            SmoothClampMode::SmoothC2 { eps: 1e-2 },
            DynamicCvaCapitalMethod::SaCva,
        ),
        (
            "exact_bacva_no_t0",
            SmoothClampMode::Exact,
            DynamicCvaCapitalMethod::BaCva,
        ),
    ] {
        let mut cap = DynamicCapitalKvaSpec::basel_endgame_default(0.11);
        cap.smooth_mode = smooth;
        cap.cva_capital_method = cva_method;
        cap.fungible_reserve_fraction = 0.0;
        cap.fca_cva_deduction_weight = 0.0;
        cap.fca_kva_deduction_weight = 0.0;
        let opt = DynamicCapitalKvaOptions::new(cap.clone())
            .with_record_t0_snapshot(label != "exact_bacva_no_t0");

        let aad = try_compute_dynamic_capital_kva_simd_aad(
            &cfg, &market, &ext, &opt, &trades, &times, None,
        )
        .expect(label);

        if !opt.record_t0_snapshot {
            let scalar =
                try_evaluate_dynamic_capital_kva(&cfg, &market, &ext, &opt, &trades, &times)
                    .unwrap();
            assert!(scalar.expected_sa_cva_profile.iter().all(|&x| x == 0.));
            assert_eq!(
                aad.valuation.expected_sa_cva_profile,
                scalar.expected_sa_cva_profile
            );
        }
        // 1. Continuation KVA reserve profile must be populated and continuous as gamma -> 0+.
        assert!(
            aad.valuation.expected_kva_reserve_profile[0]
                > aad.valuation.expected_kva_reserve_profile[times.len() - 1],
            "{label}: expected_kva_reserve_profile should include continuation reserve at gamma=0"
        );
        let h = 1e-6;
        let mut cap_g = cap.clone();
        cap_g.fungible_reserve_fraction = h;
        let v_g = try_evaluate_dynamic_capital_kva(
            &cfg,
            &market,
            &ext,
            &DynamicCapitalKvaOptions::new(cap_g).with_record_t0_snapshot(false),
            &trades,
            &times,
        )
        .unwrap();
        assert_close(
            aad.valuation.expected_kva_reserve_profile[0],
            v_g.expected_kva_reserve_profile[0],
            1e-4,
            1e-2,
            &format!("{label} expected_kva_reserve_profile continuity as gamma -> 0+"),
        );

        // 2. Dual<3> seeded at 0.0 for (fungible_reserve_fraction, fca_cva_deduction, fca_kva_deduction)
        //    must match f64 primal AND SIMD AAD AND right-sided FD!
        let m_d = lift_market::<3>(&market);
        let e_d = lift_ext::<3>(&ext);
        let mut cap_d = lift_cap::<3>(&cap);
        cap_d.fungible_reserve_fraction = Dual::variable(0.0, 0);
        cap_d.fca_cva_deduction_weight = Dual::variable(0.0, 1);
        cap_d.fca_kva_deduction_weight = Dual::variable(0.0, 2);
        let opt_d = DynamicCapitalKvaOptions::new(cap_d).with_record_t0_snapshot(false);
        let val_d =
            try_evaluate_dynamic_capital_kva(&cfg, &m_d, &e_d, &opt_d, &trades, &times).unwrap();

        if !opt.record_t0_snapshot {
            assert!(val_d.expected_sa_cva_profile.iter().all(|x| x.val == 0.));
        }
        assert_close(
            val_d.kva.val(),
            aad.valuation.kva,
            1e-13,
            1e-13,
            &format!("{label} Dual::val() == f64 primal at gamma=0"),
        );
        assert!(
            aad.kva_gradients.capital.d_fungible_reserve_fraction < -10.0,
            "{label}: expected strictly negative right-derivative at gamma=0, got {}",
            aad.kva_gradients.capital.d_fungible_reserve_fraction
        );
        assert_close(
            aad.kva_gradients.capital.d_fungible_reserve_fraction,
            val_d.kva.d[0],
            1e-9,
            1e-8,
            &format!("{label} SIMD vs Dual dKVA/d(fungible_reserve_fraction) at 0.0"),
        );
        assert_close(
            aad.kva_gradients.capital.d_fungible_reserve_fraction,
            (v_g.kva - aad.valuation.kva) / h,
            1e-3,
            1e-2,
            &format!("{label} SIMD vs right-FD dKVA/d(fungible_reserve_fraction) at 0.0"),
        );

        assert!(
            aad.total_xva_gradients.capital.d_fca_cva_deduction_weight < -1.0,
            "{label}: expected strictly negative dTotalXVA/d(fca_cva_deduction_weight) at 0.0"
        );
        assert!(
            aad.total_xva_gradients.capital.d_fca_kva_deduction_weight < -1.0,
            "{label}: expected strictly negative dTotalXVA/d(fca_kva_deduction_weight) at 0.0"
        );
        assert_close(
            aad.total_xva_gradients.capital.d_fca_cva_deduction_weight,
            val_d.total_xva.d[1],
            1e-9,
            1e-8,
            &format!("{label} SIMD vs Dual dTotalXVA/d(fca_cva_deduction) at 0.0"),
        );
        assert_close(
            aad.total_xva_gradients.capital.d_fca_kva_deduction_weight,
            val_d.total_xva.d[2],
            1e-9,
            1e-8,
            &format!("{label} SIMD vs Dual dTotalXVA/d(fca_kva_deduction) at 0.0"),
        );
    }
}

#[test]
fn smooth_c2_zero_portfolio_sa_cva_is_zero_and_odd_symmetric() {
    let mut market = usd_eur_market();
    market.ir_vols = vec![0.0, 0.0];
    market.fx_vols = vec![0.0];
    let ext = CgXvaMarketExtensions::default();
    let cfg = CgXvaConfig::default().with_paths(32).with_seed(0x5516_u64);
    let times = vec![0.5, 1.0, 2.0, 3.0];

    let mut cap = DynamicCapitalKvaSpec::basel_endgame_default(0.10);
    // Large SmoothC2 eps amplifies any violation of S_b(0, 0) == 0 across multi-currency buckets!
    cap.smooth_mode = SmoothClampMode::SmoothC2 { eps: 5.0 };
    let opt = DynamicCapitalKvaOptions::new(cap.clone());

    // 1. Deeply negative-MtM multi-currency portfolio has exp_net < -eps everywhere so all CVA
    //    sensitivities are identically 0.0; odd-symmetric SmoothC2 capped sum must yield SA-CVA == 0.0!
    let deep_neg_trades = vec![
        usd_swap(2_000_000.0, 0.15, 3, true), // deeply negative payer MtM (~ -600k < -5.0)
        eur_swap(1_000_000.0, 0.15, true),    // deeply negative EUR payer MtM
    ];
    let v_neg =
        try_evaluate_dynamic_capital_kva(&cfg, &market, &ext, &opt, &deep_neg_trades, &times)
            .unwrap();
    let snap_neg = v_neg.t0_snapshot.as_ref().unwrap();
    assert!(
        snap_neg.sa_cva_cva_sensis.iter().all(|&s| s == 0.0),
        "deeply negative deterministic portfolio should have zero CVA sensitivities"
    );
    assert_eq!(
        snap_neg.sa_cva_capital, 0.0,
        "SmoothC2 zero-sensitivity multi-currency t=0 SA-CVA must be identically 0.0"
    );
    for (m, &k_sa) in v_neg.expected_sa_cva_profile.iter().enumerate() {
        assert_eq!(
            k_sa, 0.0,
            "SmoothC2 zero-sensitivity expected_sa_cva_profile[{m}] must be identically 0.0"
        );
    }

    // 2. Matured terminal date on a zero-notional multi-currency portfolio has zero future CVA
    //    labels, so expected_sa_cva_profile[nt - 1] must be identically 0.0 even under large eps.
    let zero_trades = vec![usd_swap(0.0, 0.038, 3, true), eur_swap(0.0, 0.025, false)];
    let v_zero =
        try_evaluate_dynamic_capital_kva(&cfg, &market, &ext, &opt, &zero_trades, &times).unwrap();
    assert_eq!(
        *v_zero.expected_sa_cva_profile.last().unwrap(),
        0.0,
        "SmoothC2 terminal date SA-CVA must be identically 0.0"
    );

    // 3. Single-currency non-zero sensitivity inside a multi-currency (USD + EUR) layout under
    //    large SmoothC2 eps: the empty USD IR bucket has K_USD == 0 => S_USD == 0 identically
    //    (cannot leak +0.08963*eps into the cross-bucket quadratic form with negative S_EUR!).
    let mut cap_big_eps = DynamicCapitalKvaSpec::basel_endgame_default(0.10);
    cap_big_eps.smooth_mode = SmoothClampMode::SmoothC2 { eps: 5_000.0 };
    let eur_only = vec![eur_swap(500_000.0, 0.005, true)]; // positive MtM -> negative EUR IR delta
    let v_big = try_evaluate_dynamic_capital_kva(
        &cfg,
        &market,
        &ext,
        &DynamicCapitalKvaOptions::new(cap_big_eps),
        &eur_only,
        &times,
    )
    .unwrap();
    let mut cap_exact = DynamicCapitalKvaSpec::basel_endgame_default(0.10);
    cap_exact.smooth_mode = SmoothClampMode::Exact;
    let v_exact = try_evaluate_dynamic_capital_kva(
        &cfg,
        &market,
        &ext,
        &DynamicCapitalKvaOptions::new(cap_exact),
        &eur_only,
        &times,
    )
    .unwrap();
    // With S_USD == 0 guaranteed by odd symmetry, USD IR bucket contributes zero cross-term!
    let s_big = v_big.t0_snapshot.as_ref().unwrap();
    let s_ex = v_exact.t0_snapshot.as_ref().unwrap();
    assert!(
        s_big.sa_cva_capital > 0.0 && s_big.sa_cva_capital.is_finite(),
        "large-eps SmoothC2 SA-CVA must remain strictly positive and finite"
    );
    assert_close(
        s_big.sa_cva_capital,
        s_ex.sa_cva_capital,
        5e-2,
        10.0,
        "odd-symmetric SmoothC2 avoids spurious empty-bucket cross-terms vs Exact",
    );
}

#[test]
fn direct_rc_plus_pfe_leverage_ratio_rc_floor_simd_aad_vs_fd() {
    let market = usd_eur_market();
    let ext = CgXvaMarketExtensions::default();
    let trades = vec![
        usd_swap(5_000_000.0, 0.037, 4, true),
        eur_swap(3_000_000.0, 0.026, false),
    ];
    let cfg = CgXvaConfig::default().with_paths(32).with_seed(0x5517_u64);
    let times = vec![0.5, 1.0, 2.0, 3.0];

    let mut cap = DynamicCapitalKvaSpec::basel_endgame_default(0.11);
    cap.smooth_mode = SmoothClampMode::SmoothC2 { eps: 1e-2 };
    cap.leverage_exposure_mode = DynamicLeverageExposureMode::DirectRcPlusPfe;
    cap.leverage_ratio_min = 0.25; // forces DirectRcPlusPfe leverage ratio to bind 100%
    cap.ccr_sa_risk_weight = 0.20;
    cap.saccr_nica = 40_000.0;
    let csa = CgXvaCsaSpec::zero_threshold(1)
        .with_thresholds(250_000.0, 250_000.0)
        .with_mtas(60_000.0, 60_000.0)
        .with_mta_smooth_eps(2_000.0);
    let opt = DynamicCapitalKvaOptions::new(cap.clone()).with_csa(csa.clone());

    let aad =
        try_compute_dynamic_capital_kva_simd_aad(&cfg, &market, &ext, &opt, &trades, &times, None)
            .expect("DirectRcPlusPfe SIMD AAD");
    assert!(
        aad.valuation.leverage_ratio_binding_prob[..times.len() - 1]
            .iter()
            .all(|&p| p > 0.99),
        "expected DirectRcPlusPfe leverage ratio to bind on active dates: {:?}",
        aad.valuation.leverage_ratio_binding_prob
    );
    assert!(
        aad.kva_gradients.capital.d_saccr_nica < -1e-4,
        "expected strictly negative d_saccr_nica under binding DirectRcPlusPfe LR, got {}",
        aad.kva_gradients.capital.d_saccr_nica
    );

    // 1. Exact Dual<3> parity for (saccr_nica, threshold_call, mta_call).
    let m_d = lift_market::<3>(&market);
    let e_d = lift_ext::<3>(&ext);
    let mut cap_d = lift_cap::<3>(&cap);
    let mut csa_d = lift_csa::<3>(&csa);
    cap_d.saccr_nica = Dual::variable(cap.saccr_nica, 0);
    csa_d.threshold_call = Dual::variable(csa.threshold_call, 1);
    csa_d.mta_call = Dual::variable(csa.mta_call, 2);
    let opt_d = DynamicCapitalKvaOptions::new(cap_d)
        .with_csa(csa_d)
        .with_record_t0_snapshot(false);
    let val_d =
        try_evaluate_dynamic_capital_kva(&cfg, &m_d, &e_d, &opt_d, &trades, &times).unwrap();

    assert_close(
        aad.kva_gradients.capital.d_saccr_nica,
        val_d.kva.d[0],
        1e-9,
        1e-8,
        "DirectRcPlusPfe SIMD vs Dual KVA d_saccr_nica",
    );
    assert_close(
        aad.kva_gradients.csa.d_threshold_call,
        val_d.kva.d[1],
        1e-9,
        1e-8,
        "DirectRcPlusPfe SIMD vs Dual KVA d_threshold_call",
    );
    assert_close(
        aad.kva_gradients.csa.d_mta_call,
        val_d.kva.d[2],
        1e-9,
        1e-8,
        "DirectRcPlusPfe SIMD vs Dual KVA d_mta_call",
    );

    // 2. Central FD cross-check for d_saccr_nica and d_threshold_call.
    let bump = 10.0;
    let (mut cp, mut cm) = (cap.clone(), cap.clone());
    cp.saccr_nica += bump;
    cm.saccr_nica -= bump;
    let vp = try_evaluate_dynamic_capital_kva(
        &cfg,
        &market,
        &ext,
        &DynamicCapitalKvaOptions::new(cp).with_csa(csa.clone()),
        &trades,
        &times,
    )
    .unwrap();
    let vm = try_evaluate_dynamic_capital_kva(
        &cfg,
        &market,
        &ext,
        &DynamicCapitalKvaOptions::new(cm).with_csa(csa.clone()),
        &trades,
        &times,
    )
    .unwrap();
    assert_close(
        aad.kva_gradients.capital.d_saccr_nica,
        (vp.kva - vm.kva) / (2.0 * bump),
        1e-5,
        1e-6,
        "DirectRcPlusPfe SIMD vs central FD KVA d_saccr_nica",
    );

    let (mut csap, mut csam) = (csa.clone(), csa.clone());
    csap.threshold_call += bump;
    csam.threshold_call -= bump;
    let vp2 = try_evaluate_dynamic_capital_kva(
        &cfg,
        &market,
        &ext,
        &DynamicCapitalKvaOptions::new(cap.clone()).with_csa(csap),
        &trades,
        &times,
    )
    .unwrap();
    let vm2 = try_evaluate_dynamic_capital_kva(
        &cfg,
        &market,
        &ext,
        &DynamicCapitalKvaOptions::new(cap).with_csa(csam),
        &trades,
        &times,
    )
    .unwrap();
    assert_close(
        aad.kva_gradients.csa.d_threshold_call,
        (vp2.kva - vm2.kva) / (2.0 * bump),
        1e-5,
        1e-6,
        "DirectRcPlusPfe SIMD vs central FD KVA d_threshold_call",
    );
}

#[test]
fn surrogate_coord_weights_validation_mtm_reset_xccy_and_foreign_zciis() {
    // 1. try_fit_differential_cva_surrogate validates coord_weights (len, negative, NaN/Inf)
    //    with zero scalar TapeScope leaks.
    let states = vec![-1.0, 0.5, 0.0, -0.5, 1.0, 0.25, 0.5, -0.25];
    let y = vec![1.0, 2.0, 3.0, 2.5];
    let z = vec![0.5, -0.2, 0.4, -0.1, 0.6, 0.0, 0.5, -0.1];
    for bad_w in [
        vec![1.0],
        vec![1.0, -0.1],
        vec![1.0, f64::NAN],
        vec![f64::INFINITY, 1.0],
    ] {
        let cfg_bad = DifferentialSurrogateConfig {
            coord_weights: Some(bad_w),
            ..DifferentialSurrogateConfig::default()
        };
        assert!(matches!(
            try_fit_differential_cva_surrogate(&states, 4, 2, &y, &z, &cfg_bad),
            Err(DynamicCapitalKvaError::InvalidConfig(_))
        ));
    }
    let guard = TapeScope::guard();
    let (s_tv, y_tv, z_tv) = TapeScope::with_active(|t| {
        (
            states.iter().map(|&v| t.input(v)).collect::<Vec<_>>(),
            y.iter().map(|&v| t.input(v)).collect::<Vec<_>>(),
            z.iter().map(|&v| t.input(v)).collect::<Vec<_>>(),
        )
    });
    let len_before = TapeScope::with_active(|t| t.len());
    let cfg_neg = DifferentialSurrogateConfig {
        coord_weights: Some(vec![1.0, -1.0]),
        ..DifferentialSurrogateConfig::default()
    };
    assert!(matches!(
        try_fit_differential_cva_surrogate(&s_tv, 4, 2, &y_tv, &z_tv, &cfg_neg),
        Err(DynamicCapitalKvaError::InvalidConfig(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);
    drop(guard.stop());

    // 2. MtmResetXccy intermediate FX-reset off-diagonal CAM transition terms:
    //    t=0 Differential-Surrogate IR sensitivity matches CgXvaEngine AAD AND SIMD AAD matches Dual.
    let mut market = usd_eur_market();
    market.ir_reversions = vec![1e-6, 1e-6];
    let ext = CgXvaMarketExtensions::default();
    let trades_mtm = vec![CgXvaTradeSpec::MtmResetXccy(CamFxResetSwap {
        foreign_ccy_idx: 1,
        foreign_notional: 4_000_000.0,
        start_time: 0.0,
        payment_times: vec![1.0, 2.0, 3.0],
        accruals: vec![1.0, 1.0, 1.0],
        domestic_leg: XccyLegKind::Fixed { rate: 0.039 },
        foreign_leg: XccyLegKind::Floating { spread: 0.0 },
        receive_foreign_leg: true,
        exchange_initial_notional: false,
        exchange_final_notional: true,
    })];
    let cfg = CgXvaConfig::default().with_paths(128).with_seed(0x5518_u64);
    // Exposure times 0.5, 1.5, 2.5 sit strictly after FX resets s_j = 0.0, 1.0, 2.0!
    let times = vec![0.5, 1.5, 2.5];
    let mut cap = DynamicCapitalKvaSpec::basel_endgame_default(0.10);
    cap.smooth_mode = SmoothClampMode::SmoothC2 { eps: 1e-2 };
    let opt = DynamicCapitalKvaOptions::new(cap.clone());
    let dyn_aad = try_compute_dynamic_capital_kva_simd_aad(
        &cfg,
        &market,
        &ext,
        &opt,
        &trades_mtm,
        &times,
        None,
    )
    .expect("MtmResetXccy SIMD AAD");
    let cg_aad = try_compute_cg_xva_enhanced_simd_aad_greeks(
        &cfg,
        &market,
        &ext,
        &CgXvaEnhancedOptions::default(),
        &trades_mtm,
        &times,
        None,
    )
    .expect("MtmResetXccy CgXvaEngine AAD");
    let snap = dyn_aad.valuation.t0_snapshot.as_ref().unwrap();
    for c in 0..2 {
        let cg_ir: f64 = cg_aad.cva_gradients.ext.base.d_zero_rates[c].iter().sum();
        assert_close(
            snap.cva_ir_parallel_dv01_raw[c],
            cg_ir,
            5e-3,
            1e-2,
            &format!("MtmResetXccy t=0 IR ccy {c} CVA delta with FX-reset off-diagonal terms"),
        );
    }
    let mut m_d = lift_market::<3>(&market);
    let e_d = lift_ext::<3>(&ext);
    m_d.zero_curves[0].zero_rates[2] = Dual::variable(market.zero_curves[0].zero_rates[2], 0);
    m_d.zero_curves[1].zero_rates[2] = Dual::variable(market.zero_curves[1].zero_rates[2], 1);
    m_d.fx_spots[0] = Dual::variable(market.fx_spots[0], 2);
    let val_d = try_evaluate_dynamic_capital_kva(
        &cfg,
        &m_d,
        &e_d,
        &DynamicCapitalKvaOptions::new(lift_cap::<3>(&cap)).with_record_t0_snapshot(false),
        &trades_mtm,
        &times,
    )
    .unwrap();
    assert_close(
        dyn_aad.kva_gradients.ext.base.d_zero_rates[0][2],
        val_d.kva.d[0],
        1e-8,
        1e-7,
        "MtmResetXccy SIMD vs Dual KVA usd_z2",
    );
    assert_close(
        dyn_aad.kva_gradients.ext.base.d_zero_rates[1][2],
        val_d.kva.d[1],
        1e-8,
        1e-7,
        "MtmResetXccy SIMD vs Dual KVA eur_z2",
    );
    assert_close(
        dyn_aad.kva_gradients.ext.base.d_fx_spots[0],
        val_d.kva.d[2],
        1e-8,
        1e-7,
        "MtmResetXccy SIMD vs Dual KVA fx_spot",
    );

    // 3. Foreign-currency (EUR, ccy_idx = 1) ZCIIS maps to EUR IR & INF_EUR_Parallel cleanly.
    let ext_inf = CgXvaMarketExtensions::default()
        .with_inflation_factors(vec![CgXvaInflationFactorSpec {
            ccy_idx: 1,
            base_cpi: 100.0,
            reversion: 0.04,
            vol: 0.012,
            zero_curve: CgXvaZeroCurveSpec {
                ccy: "EUR".into(),
                pillar_times: vec![1.0, 3.0, 5.0],
                zero_rates: vec![0.020, 0.021, 0.022],
            },
        }])
        .with_full_correlation(vec![
            vec![1.0, 0.40, -0.20, 0.15],
            vec![0.40, 1.0, 0.25, 0.30],
            vec![-0.20, 0.25, 1.0, -0.10],
            vec![0.15, 0.30, -0.10, 1.0],
        ]);
    let trades_inf = vec![CgXvaTradeSpec::Zciis(CamZeroCouponInflationSwap {
        inf_idx: 0,
        notional: 3_000_000.0,
        fixed_rate: 0.020,
        maturity: 3.0,
        fixed_term_years: 3.0,
        receive_inflation: true,
    })];
    let rep_inf = try_compute_dynamic_capital_kva_simd_aad(
        &CgXvaConfig::default().with_paths(32).with_seed(0x5519_u64),
        &market,
        &ext_inf,
        &opt,
        &trades_inf,
        &[0.5, 1.0, 2.0, 3.0],
        None,
    )
    .expect("foreign EUR ZCIIS SIMD AAD");
    let mut mixed = trades_inf.clone();
    let mut nominal = usd_swap(3_000_000., 0.025, 3, false);
    if let CgXvaTradeSpec::VanillaSwap(s) = &mut nominal {
        s.ccy_idx = 1;
    }
    mixed.push(nominal);
    let mixed_ns =
        build_t0_sa_ccr_netting_set(&market, &ext_inf, &opt, &mixed, cfg.mpor_years).unwrap();
    let mixed_ir = try_compute_sa_ccr_ead(&mixed_ns).unwrap().add_on_ir;
    let expected = 2. * 3_000_000. * market.fx_spots[0] * 0.005 * (-(-0.15_f64).exp_m1() / 0.05);
    assert_close(mixed_ir, expected, 1e-14, 1e-12, "EUR inflation and rates");
    assert!(rep_inf.valuation.kva > 0.0 && rep_inf.valuation.kva.is_finite());
    assert!(
        rep_inf
            .valuation
            .t0_snapshot
            .as_ref()
            .unwrap()
            .sa_cva_factors
            .iter()
            .any(|f| f.factor_id == "INF_EUR_Parallel"),
        "foreign EUR ZCIIS should populate INF_EUR_Parallel"
    );

    // 4. Direct `build_t0_sa_ccr_netting_set` rejects malformed market/trades/options/mpor without panicking.
    let mut empty_market = market.clone();
    empty_market.zero_curves.clear();
    assert!(
        build_t0_sa_ccr_netting_set(&empty_market, &ext, &opt, &trades_inf, 10.0 / 250.0).is_err()
    );
    assert!(build_t0_sa_ccr_netting_set(&market, &ext_inf, &opt, &trades_inf, f64::NAN).is_err());
    assert!(build_t0_sa_ccr_netting_set(&market, &ext_inf, &opt, &trades_inf, -0.01).is_err());
    let mut bad_opt = opt.clone();
    bad_opt.capital.saccr_nica = f64::NAN;
    assert!(
        build_t0_sa_ccr_netting_set(&market, &ext_inf, &bad_opt, &trades_inf, 10.0 / 250.0)
            .is_err()
    );
    let bad_fx_opt = vec![CgXvaTradeSpec::FxOption(CamFxOption {
        foreign_ccy_idx: 0,
        foreign_notional: 1_000_000.0,
        strike: 1.1,
        expiry: 1.0,
        is_call: true,
        is_long: true,
    })];
    assert!(build_t0_sa_ccr_netting_set(&market, &ext, &opt, &bad_fx_opt, 10.0 / 250.0).is_err());
}

#[test]
fn t0_builder_requires_signed_bermudan_marks_before_computing_collateral() {
    let market = deterministic_vm_market();
    let ext = CgXvaMarketExtensions::default();
    let trade = |ccy| {
        CgXvaTradeSpec::BermudanSwaption(CamBermudanSwaption::new(
            ccy,
            5_000_000.,
            0.04,
            vec![1., 2.],
            vec![2., 3., 4.],
            vec![1.; 3],
            true,
            BermudanSettlement::Physical,
        ))
    };
    let trades = [trade(1), usd_swap(1e6, 0., 3, true), trade(0)];
    let opt = DynamicCapitalKvaOptions::new(DynamicCapitalKvaSpec::basel_endgame_default(0.1));
    assert!(matches!(
        build_t0_sa_ccr_netting_set(&market, &ext, &opt, &trades, 0.04),
        Err(DynamicCapitalKvaError::InvalidInput(_))
    ));
    let build = |marks: &[(usize, f64)]| {
        build_t0_sa_ccr_netting_set_with_bermudan_marks(&market, &ext, &opt, &trades, 0.04, marks)
    };
    for invalid in [
        &[][..],
        &[(0, 1.)],
        &[(2, 1.), (0, 2.)],
        &[(0, 1.), (0, 2.)],
        &[(0, 1.), (1, 2.)],
        &[(0, 1.), (2, 2.), (3, 3.)],
    ] {
        assert!(matches!(
            build(invalid),
            Err(DynamicCapitalKvaError::InvalidInput(_))
        ));
    }
    assert!(matches!(
        build(&[(0, 0.), (2, f64::INFINITY)]),
        Err(DynamicCapitalKvaError::NonFinite(_))
    ));
    assert_eq!(build(&[(0, 0.), (2, 0.)]).unwrap().trades[0].mtm, 0.);
    // At a zero forward the regulatory displacement must be strictly positive.
    let mut unshifted = opt.clone();
    unshifted.capital.saccr_ir_option_shift = 0.;
    assert!(matches!(
        build_t0_sa_ccr_netting_set_with_bermudan_marks(
            &market,
            &ext,
            &unshifted,
            &trades,
            0.04,
            &[(0, 0.), (2, 0.)],
        ),
        Err(DynamicCapitalKvaError::InvalidInput(_))
    ));
    assert!(matches!(
        try_evaluate_dynamic_capital_kva(
            &CgXvaConfig::default().with_paths(32),
            &market,
            &ext,
            &unshifted,
            &trades,
            &[0.5, 1.],
        ),
        Err(DynamicCapitalKvaError::InvalidInput(_))
    ));

    let m = lift_market::<2>(&market);
    let e = lift_ext::<2>(&ext);
    let mut cap = lift_cap::<2>(&opt.capital);
    cap.saccr_nica = Dual::from_value(20_000.);
    let marks = [
        (0, Dual::variable(180_000., 0)),
        (2, Dual::variable(-30_000., 1)),
    ];
    let mut bad = marks;
    bad[1].1.d[1] = f64::NAN;
    let mut options = DynamicCapitalKvaOptions::new(cap);
    assert!(matches!(
        build_t0_sa_ccr_netting_set_with_bermudan_marks(&m, &e, &options, &trades, 0.04, &bad),
        Err(DynamicCapitalKvaError::NonFinite(_))
    ));
    let raw =
        build_t0_sa_ccr_netting_set_with_bermudan_marks(&m, &e, &options, &trades, 0.04, &marks)
            .unwrap();
    // Supplied marks are already in the reporting currency, including the EUR option.
    assert_eq!(raw.trades[0].mtm.into_parts(), marks[0].1.into_parts());
    assert_eq!(raw.trades[2].mtm.into_parts(), marks[1].1.into_parts());
    let ead = try_compute_sa_ccr_ead(&raw).unwrap().ead;
    assert_eq!(ead.d, [1.4; 2]);
    options = options.with_csa(lift_csa(
        &CgXvaCsaSpec::zero_threshold(0)
            .with_thresholds(100_000., 100_000.)
            .with_independent_amount(30_000.),
    ));
    let ns =
        build_t0_sa_ccr_netting_set_with_bermudan_marks(&m, &e, &options, &trades, 0.04, &marks)
            .unwrap();
    assert_eq!(ns.collateral.val, 70_000.);
    assert_eq!(ns.collateral.d, [1.; 2]);
    let r = try_compute_sa_ccr_ead(&ns).unwrap();
    assert_eq!(r.rc.val, 80_000.);
    assert_eq!(r.ead.d, [0.; 2]);

    let _guard = TapeScope::guard_with_hessian();
    let mut market = constant_market::<TapeVar<f64>>(&market);
    let rate = TapeScope::with_active(|t| t.input(0.));
    market.zero_curves[0].zero_rates[0] = rate;
    let ext = CgXvaMarketExtensions::default();
    let opt = DynamicCapitalKvaOptions::new(DynamicCapitalKvaSpec::basel_endgame_default(
        TapeVar::from_f64(0.1),
    ));
    let first = TapeScope::with_active(|t| t.input(180_000.));
    let huge = TapeScope::with_active(|t| t.input(f64::MAX));
    let before = TapeScope::with_active(|t| t.len());
    let run = |marks: &[(usize, TapeVar<f64>)]| {
        build_t0_sa_ccr_netting_set_with_bermudan_marks(&market, &ext, &opt, &trades, 0.04, marks)
    };
    assert!(run(&[(0, first)]).is_err());
    assert!(matches!(
        run(&[(0, huge), (2, huge)]),
        Err(DynamicCapitalKvaError::NonFinite(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let ns = run(&[(0, first), (2, TapeVar::from_f64(-30_000.))]).unwrap();
    let ead = try_compute_sa_ccr_ead(&ns).unwrap().ead;
    assert_eq!(TapeScope::gradient_from(ead).gradient(first), 1.4);
}

#[test]
fn cre52_uses_the_discounted_swap_annuity_even_when_it_is_small() {
    let mut m = lift_market::<1>(&deterministic_vm_market());
    m.zero_curves[0].zero_rates.fill(Dual::variable(15., 0));
    let options = DynamicCapitalKvaOptions::new(DynamicCapitalKvaSpec::basel_endgame_default(
        Dual::from_value(0.1),
    ));
    let trades = [CgXvaTradeSpec::BermudanSwaption(CamBermudanSwaption::new(
        0,
        100.,
        0.03,
        vec![1.],
        vec![2.],
        vec![1.],
        true,
        BermudanSettlement::Physical,
    ))];
    let net = build_t0_sa_ccr_netting_set_with_bermudan_marks(
        &m,
        &Default::default(),
        &options,
        &trades,
        0.04,
        &[(0, Dual::from_value(0.))],
    )
    .unwrap();
    // At a flat r, (P(1) - P(2)) / P(2) = exp(r) - 1.
    let f = net.trades[0].option_spec.unwrap().underlying_price;
    assert_close(f.val, 15_f64.exp_m1(), 1e-14, 0., "one-period forward");
    assert_close(f.d[0], 15_f64.exp(), 1e-13, 0., "forward rate derivative");
}

#[test]
fn bermudan_swap_start_gt_exercise_time_t0_saccr_exact_parity_and_ad() {
    let market = usd_eur_market();
    let ext = CgXvaMarketExtensions::default();
    let mut berm = CamBermudanSwaption::new(
        0,
        5_000_000.0,
        0.036,
        vec![1.0, 2.0],
        vec![2.0, 2.5, 3.0, 3.5, 4.0],
        vec![0.5; 5],
        true,
        BermudanSettlement::Physical,
    )
    .with_regression(CamAmcBasisKind::Chebyshev, 2, 1e-8);
    // Underlying swap starts 0.5y after each exercise date.
    berm.swap_start_times = Some(vec![1.5, 2.5]);
    let trades = vec![CgXvaTradeSpec::BermudanSwaption(berm)];
    let cfg = CgXvaConfig::default().with_paths(32).with_seed(0x5520_u64);
    let times = vec![0.5, 1.0, 1.25, 2.0, 3.0];

    let mut cap = DynamicCapitalKvaSpec::basel_endgame_default(0.10);
    cap.smooth_mode = SmoothClampMode::Exact;
    let opt = DynamicCapitalKvaOptions::new(cap.clone());

    let val = try_evaluate_dynamic_capital_kva(&cfg, &market, &ext, &opt, &trades, &times)
        .expect("Bermudan swap_start > exercise_time evaluation");
    let snap = val.t0_snapshot.as_ref().expect("t0 snapshot");

    let ns_ref = build_t0_sa_ccr_netting_set_with_bermudan_marks(
        &market,
        &ext,
        &opt,
        &trades,
        cfg.mpor_years,
        &[(0, val.t0_mtm)],
    )
    .unwrap();
    match &ns_ref.trades[0].asset_class {
        ql_xva::SaCcrAssetClass::InterestRate { start_time, .. } => {
            assert_close(
                *start_time,
                1.0,
                1e-14,
                1e-14,
                "CRE52.42 S_i is the earliest exercise",
            );
        }
        other => panic!("expected InterestRate SA-CCR trade, got {other:?}"),
    }
    let option = ns_ref.trades[0].option_spec.unwrap();
    assert_eq!(option.expiry, 2., "CRE52.42 T_i is the latest exercise");
    assert_eq!(ns_ref.trades[0].mtm, val.t0_mtm);
    let rep_ref = try_compute_sa_ccr_ead(&ns_ref).unwrap();

    assert_close(
        snap.sa_ccr.rc,
        rep_ref.rc,
        1e-12,
        1e-12,
        "Bermudan t0 SA-CCR RC",
    );
    assert_close(
        snap.sa_ccr.add_on_aggregate,
        rep_ref.add_on_aggregate,
        1e-12,
        1e-12,
        "Bermudan t0 SA-CCR add-on",
    );
    assert_close(
        snap.sa_ccr.multiplier,
        rep_ref.multiplier,
        1e-12,
        1e-12,
        "Bermudan t0 SA-CCR multiplier",
    );
    assert_close(
        snap.sa_ccr.pfe,
        rep_ref.pfe,
        1e-12,
        1e-12,
        "Bermudan t0 SA-CCR PFE",
    );
    assert_close(
        snap.sa_ccr.ead,
        rep_ref.ead,
        1e-12,
        1e-12,
        "Bermudan t0 SA-CCR EAD",
    );

    // Smooth pathwise AD parity (Dual vs 8-lane SIMD AAD) including post-exercise physical swap
    // at t = 1.25 where swap_start(0) = 1.5 > t_m > exercise_time[0] = 1.0.
    let mut cap_sm = cap;
    cap_sm.smooth_mode = SmoothClampMode::SmoothC2 { eps: 1e-2 };
    let opt_sm = DynamicCapitalKvaOptions::new(cap_sm.clone());
    let aad = try_compute_dynamic_capital_kva_simd_aad(
        &cfg, &market, &ext, &opt_sm, &trades, &times, None,
    )
    .expect("Bermudan swap_start > ex_time SIMD AAD");
    let mut m_d = lift_market::<2>(&market);
    let e_d = lift_ext::<2>(&ext);
    m_d.zero_curves[0].zero_rates[2] = Dual::variable(market.zero_curves[0].zero_rates[2], 0);
    m_d.zero_curves[0].zero_rates[3] = Dual::variable(market.zero_curves[0].zero_rates[3], 1);
    let val_d = try_evaluate_dynamic_capital_kva(
        &cfg,
        &m_d,
        &e_d,
        &DynamicCapitalKvaOptions::new(lift_cap::<2>(&cap_sm)).with_record_t0_snapshot(false),
        &trades,
        &times,
    )
    .expect("Bermudan swap_start > ex_time Dual");
    assert_close(
        aad.kva_gradients.ext.base.d_zero_rates[0][2],
        val_d.kva.d[0],
        1e-8,
        1e-7,
        "Bermudan swap_start > ex_time SIMD vs Dual KVA z2",
    );
    assert_close(
        aad.kva_gradients.ext.base.d_zero_rates[0][3],
        val_d.kva.d[1],
        1e-8,
        1e-7,
        "Bermudan swap_start > ex_time SIMD vs Dual KVA z3",
    );
}

#[test]
fn collateralized_wwr_euler_zero_notional_and_matured_trades_stay_zero() {
    let market = usd_eur_market();
    let ext = wwr_extensions(0.015, 0.010, 0.35, -0.25);
    let cfg = CgXvaConfig::default().with_paths(64).with_seed(0x5521_u64);
    let times = vec![1.0, 2.0, 3.0];

    let live_trades = vec![
        usd_swap(5_000_000.0, 0.036, 4, true),
        eur_swap(3_000_000.0, 0.025, false),
    ];
    let mut trades_with_zero = live_trades.clone();
    // Trade 2: zero-notional swap (shares live_trades's simulation grid).
    trades_with_zero.push(usd_swap(0.0, 0.036, 4, true));
    // Trade 3: zero-notional FX forward (shares live_trades's simulation grid).
    trades_with_zero.push(CgXvaTradeSpec::FxForward(CamFxForward {
        foreign_ccy_idx: 1,
        foreign_notional: 0.0,
        domestic_notional: 0.0,
        maturity: 2.0,
        receive_foreign: true,
    }));
    let mut trades_with_dummies = trades_with_zero.clone();
    // Trade 4: already matured prior to every positive exposure date t_m >= 1.0.
    trades_with_dummies.push(CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
        ccy_idx: 0,
        notional: 4_000_000.0,
        fixed_rate: 0.040,
        start_time: 0.0,
        payment_times: vec![0.5],
        accruals: vec![0.5],
        is_payer: true,
    }));

    let mut cap = DynamicCapitalKvaSpec::basel_endgame_default(0.11);
    cap.cva_capital_method = DynamicCvaCapitalMethod::SaCva;
    cap.smooth_mode = SmoothClampMode::HomogeneousSmoothC2 { rel_eps: 0.02 };
    cap.surrogate.lambda_diff = 0.25;
    cap.fungible_reserve_fraction = 1.0;
    cap.fca_cva_deduction_weight = 1.0;
    cap.fca_kva_deduction_weight = 1.0;

    // Check BOTH instantaneous CSA (mpor_steps = 0, where even an off-market trade matured
    // before times[0] = 1.0 has zero collateral and zero exposure) AND 1-step MPoR lag
    // (mpor_steps = 1, where zero-notional trades must stay identically 0.0).
    for (label, mpor_steps, check_matured_zero) in [
        ("mpor0_csa_wwr", 0usize, true),
        ("mpor1_csa_wwr", 1usize, false),
    ] {
        let csa = CgXvaCsaSpec::zero_threshold(mpor_steps)
            .with_thresholds(50_000.0, 50_000.0)
            .with_mtas(10_000.0, 10_000.0)
            .with_mta_smooth_eps(2_000.0)
            .with_csa_spread(0.002);

        let opt = DynamicCapitalKvaOptions::new(cap.clone())
            .with_csa(csa)
            .with_wwr(CgXvaWwrSpec::bilateral(0, 1))
            .with_euler_allocation(true);

        let val_live =
            try_evaluate_dynamic_capital_kva(&cfg, &market, &ext, &opt, &live_trades, &times)
                .unwrap_or_else(|e| panic!("{label}: live-only CSA+WWR Euler eval failed: {e}"));
        let val_zero =
            try_evaluate_dynamic_capital_kva(&cfg, &market, &ext, &opt, &trades_with_zero, &times)
                .unwrap_or_else(|e| {
                    panic!("{label}: zero-notional CSA+WWR Euler eval failed: {e}")
                });
        let val_full = try_evaluate_dynamic_capital_kva(
            &cfg,
            &market,
            &ext,
            &opt,
            &trades_with_dummies,
            &times,
        )
        .unwrap_or_else(|e| panic!("{label}: full CSA+WWR Euler eval failed: {e}"));

        assert!(val_full.kva > 0.0 && val_full.cva > 0.0);
        assert_eq!(val_full.trade_allocations.len(), 5);

        // Zero-notional trades (idx 2, 3) MUST receive identically 0.0 across every XVA &
        // SA-CVA-driven KVA allocation component under both mpor_steps = 0 and mpor_steps = 1.
        for idx in [2usize, 3] {
            for a in [
                &val_zero.trade_allocations[idx],
                &val_full.trade_allocations[idx],
            ] {
                assert_eq!(
                    a.cva, 0.0,
                    "{label} trade {idx} CVA must be identically 0.0"
                );
                assert_eq!(
                    a.dva, 0.0,
                    "{label} trade {idx} DVA must be identically 0.0"
                );
                assert_eq!(
                    a.fca, 0.0,
                    "{label} trade {idx} FCA must be identically 0.0"
                );
                assert_eq!(
                    a.fba, 0.0,
                    "{label} trade {idx} FBA must be identically 0.0"
                );
                assert_eq!(
                    a.colva, 0.0,
                    "{label} trade {idx} ColVA must be identically 0.0"
                );
                assert_eq!(
                    a.mva, 0.0,
                    "{label} trade {idx} MVA must be identically 0.0"
                );
                assert_eq!(
                    a.kva, 0.0,
                    "{label} trade {idx} KVA must be identically 0.0"
                );
                assert_eq!(
                    a.total_xva, 0.0,
                    "{label} trade {idx} TotalXVA must be identically 0.0"
                );
            }
        }
        // Trade 4 (matured at t = 0.5 < times[0] = 1.0): under mpor_steps = 0 it has zero
        // exposure, zero collateral, zero SA-CVA, and identically 0.0 CVA/DVA/FCA/FBA/ColVA/KVA
        // (its live cashflow at t=0.5 only enters the first-interval DIM/MVA when mpor_years > 0).
        if check_matured_zero {
            let a4 = &val_full.trade_allocations[4];
            assert_eq!(a4.cva, 0.0, "{label} matured trade 4 CVA must be 0.0");
            assert_eq!(a4.dva, 0.0, "{label} matured trade 4 DVA must be 0.0");
            assert_eq!(a4.fca, 0.0, "{label} matured trade 4 FCA must be 0.0");
            assert_eq!(a4.fba, 0.0, "{label} matured trade 4 FBA must be 0.0");
            assert_eq!(a4.colva, 0.0, "{label} matured trade 4 ColVA must be 0.0");
            assert_eq!(a4.kva, 0.0, "{label} matured trade 4 KVA must be 0.0");
            assert!(
                a4.allocated_epe.iter().all(|&x| x == 0.0)
                    && a4.allocated_ene.iter().all(|&x| x == 0.0),
                "{label} matured trade 4 EPE/ENE must be identically 0.0"
            );
        }

        // Exact Euler sum conservation across the portfolio.
        let sum_cva: f64 = val_full.trade_allocations.iter().map(|a| a.cva).sum();
        let sum_kva: f64 = val_full.trade_allocations.iter().map(|a| a.kva).sum();
        let sum_tot: f64 = val_full.trade_allocations.iter().map(|a| a.total_xva).sum();
        assert_close(
            sum_cva,
            val_full.cva,
            1e-11,
            1e-11,
            &format!("{label} CSA+WWR Euler sum CVA"),
        );
        assert_close(
            sum_kva,
            val_full.kva,
            1e-11,
            1e-11,
            &format!("{label} CSA+WWR Euler sum KVA"),
        );
        assert_close(
            sum_tot,
            val_full.total_xva,
            1e-11,
            1e-11,
            &format!("{label} CSA+WWR Euler sum TotalXVA"),
        );

        // Live trade allocations must be strictly invariant to adding zero-notional trades
        // under BOTH mpor_steps = 0 and mpor_steps = 1.
        for idx in [0usize, 1] {
            assert_close(
                val_zero.trade_allocations[idx].cva,
                val_live.trade_allocations[idx].cva,
                1e-11,
                1e-11,
                &format!("{label} live trade {idx} CVA invariance vs zero-notional"),
            );
            assert_close(
                val_zero.trade_allocations[idx].kva,
                val_live.trade_allocations[idx].kva,
                1e-11,
                1e-11,
                &format!("{label} live trade {idx} KVA invariance vs zero-notional"),
            );
            assert_close(
                val_zero.trade_allocations[idx].total_xva,
                val_live.trade_allocations[idx].total_xva,
                1e-11,
                1e-11,
                &format!("{label} live trade {idx} TotalXVA invariance vs zero-notional"),
            );
        }
    }

    // Trigger A: Post-maturity sticky MTA & non-zero independent_amount on extended times
    // [1.0, 2.0, 3.0, 4.0, 5.0] past live swaps' 4.0Y maturity must carry collateral on the
    // trades that generated it (never smearing onto zero-notional or t=0.5-matured trades).
    let ext_times = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let mut csa_ia = CgXvaCsaSpec::zero_threshold(0)
        .with_thresholds(50_000.0, 50_000.0)
        .with_mtas(10_000.0, 10_000.0)
        .with_mta_smooth_eps(2_000.0)
        .with_csa_spread(0.002);
    csa_ia.independent_amount = 25_000.0;
    let opt_post = DynamicCapitalKvaOptions::new(cap.clone())
        .with_csa(csa_ia)
        .with_wwr(CgXvaWwrSpec::bilateral(0, 1))
        .with_euler_allocation(true);
    let val_post_live =
        try_evaluate_dynamic_capital_kva(&cfg, &market, &ext, &opt_post, &live_trades, &ext_times)
            .expect("post-maturity sticky-MTA+IA live eval");
    let val_post_zero = try_evaluate_dynamic_capital_kva(
        &cfg,
        &market,
        &ext,
        &opt_post,
        &trades_with_zero,
        &ext_times,
    )
    .expect("post-maturity sticky-MTA+IA zero-notional eval");
    let val_post_full = try_evaluate_dynamic_capital_kva(
        &cfg,
        &market,
        &ext,
        &opt_post,
        &trades_with_dummies,
        &ext_times,
    )
    .expect("post-maturity sticky-MTA+IA full eval");
    for idx in [2usize, 3] {
        for a in [
            &val_post_zero.trade_allocations[idx],
            &val_post_full.trade_allocations[idx],
        ] {
            assert_eq!(a.cva, 0.0, "post-maturity trade {idx} CVA must be 0.0");
            assert_eq!(a.dva, 0.0, "post-maturity trade {idx} DVA must be 0.0");
            assert_eq!(a.fca, 0.0, "post-maturity trade {idx} FCA must be 0.0");
            assert_eq!(a.fba, 0.0, "post-maturity trade {idx} FBA must be 0.0");
            assert_eq!(a.colva, 0.0, "post-maturity trade {idx} ColVA must be 0.0");
            assert_eq!(a.mva, 0.0, "post-maturity trade {idx} MVA must be 0.0");
            assert_eq!(a.kva, 0.0, "post-maturity trade {idx} KVA must be 0.0");
            assert_eq!(
                a.total_xva, 0.0,
                "post-maturity trade {idx} TotalXVA must be 0.0"
            );
        }
    }
    let a4_post = &val_post_full.trade_allocations[4];
    assert_eq!(a4_post.cva, 0.0, "post-maturity trade 4 CVA must be 0.0");
    assert_eq!(a4_post.dva, 0.0, "post-maturity trade 4 DVA must be 0.0");
    assert_eq!(a4_post.fca, 0.0, "post-maturity trade 4 FCA must be 0.0");
    assert_eq!(a4_post.fba, 0.0, "post-maturity trade 4 FBA must be 0.0");
    assert_eq!(
        a4_post.colva, 0.0,
        "post-maturity trade 4 ColVA must be 0.0"
    );
    assert_eq!(a4_post.kva, 0.0, "post-maturity trade 4 KVA must be 0.0");
    assert!(
        a4_post.allocated_epe.iter().all(|&x| x == 0.0)
            && a4_post.allocated_ene.iter().all(|&x| x == 0.0),
        "post-maturity trade 4 EPE/ENE must stay identically 0.0 across [1..5]"
    );
    let sum_post_tot: f64 = val_post_full
        .trade_allocations
        .iter()
        .map(|a| a.total_xva)
        .sum();
    assert_close(
        sum_post_tot,
        val_post_full.total_xva,
        1e-11,
        1e-11,
        "post-maturity sticky-MTA+IA Euler sum TotalXVA",
    );
    for idx in [0usize, 1] {
        assert_close(
            val_post_zero.trade_allocations[idx].total_xva,
            val_post_live.trade_allocations[idx].total_xva,
            1e-11,
            1e-11,
            &format!("post-maturity live trade {idx} TotalXVA invariance vs zero-notional"),
        );
    }

    // Trigger B: SmoothC2 residual + CVA hedge outliving a 2Y swap must never smear capital
    // onto zero-notional trades via enforce_euler_sum.
    let mut cap_hedge = DynamicCapitalKvaSpec::basel_endgame_default(0.11);
    cap_hedge.cva_capital_method = DynamicCvaCapitalMethod::SaCva;
    cap_hedge.smooth_mode = SmoothClampMode::SmoothC2 { eps: 5_000.0 };
    cap_hedge.cva_hedges = vec![DynamicCvaHedgeSpec::SingleNameCdsFixed {
        notional: 2_000_000.0,
        maturity: 5.0,
        recovery_rate: 0.4,
        tenor: ql_xva::SaCvaTenor::Y5,
        reference_rw: 0.05,
        ba_cva_hedge_correlation: 1.0,
    }];
    let hedge_trades = vec![
        usd_swap(5_000_000.0, 0.036, 2, true),
        usd_swap(0.0, 0.036, 2, true),
    ];
    let opt_hedge = DynamicCapitalKvaOptions::new(cap_hedge)
        .with_csa(CgXvaCsaSpec::zero_threshold(0).with_thresholds(50_000.0, 50_000.0))
        .with_euler_allocation(true);
    let val_hedge = try_evaluate_dynamic_capital_kva(
        &cfg,
        &market,
        &CgXvaMarketExtensions::default(),
        &opt_hedge,
        &hedge_trades,
        &[1.0, 2.0, 3.0],
    )
    .expect("SmoothC2 + outliving CVA hedge Euler eval");
    let a_zero = &val_hedge.trade_allocations[1];
    assert_eq!(a_zero.cva, 0.0, "SmoothC2+hedge zero-notional CVA == 0.0");
    assert_eq!(a_zero.kva, 0.0, "SmoothC2+hedge zero-notional KVA == 0.0");
    assert_eq!(
        a_zero.total_xva, 0.0,
        "SmoothC2+hedge zero-notional TotalXVA == 0.0"
    );
    assert_close(
        val_hedge.trade_allocations[0].total_xva,
        val_hedge.total_xva,
        1e-11,
        1e-11,
        "SmoothC2+hedge live trade absorbs 100% of TotalXVA",
    );
}

#[test]
fn unchanged_marks_and_settled_collateral_preserve_small_fx_risk() {
    let mut m = deterministic_vm_market();
    m.fx_vols[0] = 0.1;
    let ext = CgXvaMarketExtensions::default();
    let cfg = CgXvaConfig::default().with_paths(17).with_seed(42);
    let cash = |maturity| {
        CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
            ccy_idx: 0,
            notional: 1e16,
            fixed_rate: 1.,
            start_time: 0.,
            payment_times: vec![maturity],
            accruals: vec![1.],
            is_payer: false,
        })
    };
    let fwd = |date| CgXvaTradeSpec::FxForward(CamFxForward::from_strike(1, 1., 1.1, date, true));
    let cap = DynamicCapitalKvaOptions::new(DynamicCapitalKvaSpec::basel_endgame_default(0.1));
    let opt = CgXvaEnhancedOptions::default();
    // A fixed mark unchanged between dates contributes no clean P&L.
    let reference =
        ql_xva::try_compute_cg_xva_simd_aad_greeks(&cfg, &m, &[fwd(1.)], &[1.]).unwrap();
    let book = [cash(2.), fwd(1.)];
    let mono = ql_xva::try_evaluate_cg_xva(&cfg, &m, &book, &[1.]).unwrap();
    let cp = ql_xva::try_compute_cg_xva_checkpointed_aad_greeks(&cfg, &m, &book, &[1.]).unwrap();
    let cg = try_evaluate_cg_xva_enhanced(&cfg, &m, &ext, &opt, &book, &[1.]).unwrap();
    let dynval = try_evaluate_dynamic_capital_kva(&cfg, &m, &ext, &cap, &book, &[1.]).unwrap();
    assert!(reference.valuation.mva > 0.);
    for (profile, mv) in [
        (mono.dynamic_im_profile, mono.mva),
        (cp.valuation.dynamic_im_profile, cp.valuation.mva),
        (cg.dynamic_im_profile, cg.mva),
        (dynval.dynamic_im_profile, dynval.mva),
    ] {
        assert_eq!(profile, reference.valuation.dynamic_im_profile);
        assert_close(mv, reference.valuation.mva, 2e-15, 0., "unchanged cash MVA");
    }
    // When the cash settles against prior VM, the residual is the live forward.
    let csa = CgXvaCsaSpec::zero_threshold(1);
    let opt = opt.with_csa(csa.clone());
    let run = |trades: &[CgXvaTradeSpec]| {
        try_compute_cg_xva_enhanced_simd_aad_greeks(&cfg, &m, &ext, &opt, trades, &[1.], None)
            .unwrap()
    };
    let reference = run(&[fwd(2.)]);
    let book = [cash(1.), fwd(2.)];
    let cg = run(&book);
    let dynval =
        try_evaluate_dynamic_capital_kva(&cfg, &m, &ext, &cap.with_csa(csa), &book, &[1.]).unwrap();
    assert!(reference.valuation.cva > 0. && reference.valuation.dva > 0.);
    for (cva, dva) in [
        (cg.valuation.cva, cg.valuation.dva),
        (dynval.cva, dynval.dva),
    ] {
        assert_close(cva, reference.valuation.cva, 1e-12, 1e-15, "CVA");
        assert_close(dva, reference.valuation.dva, 1e-12, 1e-15, "DVA");
    }
    assert_eq!(
        cg.cva_gradients.ext.base.d_fx_vols,
        reference.cva_gradients.ext.base.d_fx_vols
    );
}

#[test]
fn unpaid_fx_reset_enters_economic_exposure_once_and_stays_out_of_vm() {
    let mut m = deterministic_vm_market();
    m.zero_curves[0].zero_rates.fill(0.05);
    m.zero_curves[1].zero_rates.fill(0.01);
    let cfg = CgXvaConfig::default().with_paths(9);
    let book = [CgXvaTradeSpec::MtmResetXccy(CamFxResetSwap {
        foreign_ccy_idx: 1,
        foreign_notional: 1e6,
        start_time: 0.,
        payment_times: vec![1., 2.],
        accruals: vec![1., 1.],
        domestic_leg: XccyLegKind::Fixed { rate: 0. },
        foreign_leg: XccyLegKind::Fixed { rate: 0. },
        receive_foreign_leg: true,
        exchange_initial_notional: false,
        exchange_final_notional: false,
    })];
    // This two-period contract has exactly one settlement N*(S1-S0) at t=1.
    let pv = 1.1e6 * ((-0.01_f64).exp() - (-0.05_f64).exp());
    let mut active = lift_market::<1>(&m);
    active.fx_spots[0] = Dual::variable(m.fx_spots[0], 0);
    for (lag, threshold, date, expected) in
        [(0, 0., 1., pv), (0, 0., 1. + 1e-11, 0.), (1, 1e9, 1.5, pv)]
    {
        let dates = [0.5, date, 2.];
        let csa = CgXvaCsaSpec::zero_threshold(lag).with_thresholds(threshold, threshold);
        let cap = DynamicCapitalKvaSpec::basel_endgame_default(0.10);
        let options = DynamicCapitalKvaOptions::new(cap.clone())
            .with_surrogate_adjoint_mode(SurrogateAdjointMode::FullRegressionVjp)
            .with_csa(csa.clone());
        let aad = try_compute_dynamic_capital_kva_simd_aad(
            &cfg,
            &m,
            &Default::default(),
            &options,
            &book,
            &dates,
            None,
        )
        .unwrap();
        let v = aad.valuation;
        assert_close(v.t0_mtm, pv, 1e-13, 1e-9, "FX reset mark");
        assert_close(v.discounted_epe[1], expected, 1e-13, 1e-9, "FX reset cash");
        assert_eq!(v.discounted_epe[2], 0.);
        let clean = try_evaluate_dynamic_capital_kva(
            &cfg,
            &m,
            &Default::default(),
            &options.with_csa(csa.clone().with_mpor_cashflow_gap(false)),
            &book,
            &dates,
        )
        .unwrap();
        assert_eq!(clean.discounted_epe[1], 0.);
        assert_eq!(v.expected_collateral, clean.expected_collateral);
        assert_eq!(v.expected_em_lr_profile, clean.expected_em_lr_profile);
        assert_eq!(v.expected_ead_profile, clean.expected_ead_profile);
        let dual = try_evaluate_dynamic_capital_kva(
            &cfg,
            &active,
            &Default::default(),
            &DynamicCapitalKvaOptions::new(lift_cap(&cap)).with_csa(lift_csa(&csa)),
            &book,
            &dates,
        )
        .unwrap();
        let delta = v.cva / m.fx_spots[0];
        assert_close(dual.cva.d[0], delta, 1e-10, 1e-8, "forward CVA delta");
        assert_close(
            aad.cva_gradients.ext.base.d_fx_spots[0],
            delta,
            1e-10,
            1e-8,
            "SIMD CVA delta",
        );
        assert_close(
            v.t0_snapshot.unwrap().cva_fx_deltas_cash_per_spot[0],
            delta,
            1e-10,
            1e-8,
            "CVA state label",
        );
        assert_close(
            aad.kva_gradients.ext.base.d_fx_spots[0],
            dual.kva.d[0],
            1e-8,
            1e-7,
            "SIMD KVA delta",
        );
    }
}

#[test]
fn mtm_reset_xccy_floating_domestic_simd_aad_including_zero_h_diff_reset() {
    let ext = CgXvaMarketExtensions::default();
    let trades = vec![CgXvaTradeSpec::MtmResetXccy(CamFxResetSwap {
        foreign_ccy_idx: 1,
        foreign_notional: 3_000_000.0,
        start_time: 0.0,
        payment_times: vec![1.0, 2.0, 3.0],
        accruals: vec![1.0, 1.0, 1.0],
        domestic_leg: XccyLegKind::Floating { spread: 0.002 },
        foreign_leg: XccyLegKind::Floating { spread: 0.001 },
        receive_foreign_leg: true,
        exchange_initial_notional: true,
        exchange_final_notional: true,
    })];
    let cfg = CgXvaConfig::default().with_paths(32).with_seed(0x5522_u64);
    // Mid-period evaluation times hit in-progress domestic floating resets for s_j in {0.0, 1.0, 2.0}.
    let times = vec![0.5, 1.5, 2.5, 3.0];

    let mut cap = DynamicCapitalKvaSpec::basel_endgame_default(0.10);
    cap.smooth_mode = SmoothClampMode::SmoothC2 { eps: 1e-2 };
    cap.surrogate.lambda_diff = 0.25;
    let opt = DynamicCapitalKvaOptions::new(cap.clone())
        .with_surrogate_adjoint_mode(SurrogateAdjointMode::FullRegressionVjp);

    // Case 1: regular domestic mean reversion (all reset intervals have h(t_j) != h(s_j)).
    // Case 2: large domestic mean reversion a_0 = 20.0 with domestic vol = 1e-25 so
    //         zeta(3.0) = vol^2 * exp(120) / 40 ~ 3.25 stays O(1) while
    //         h(2.0) == h(3.0) == 0.05 bitwise (zero-length H reset interval at t_m = 2.5)
    //         and h(1.0) - h(0.0) = 0.05 != 0 at t_m = 0.5.
    for (label, a0, vol0) in [
        ("regular_reversion", 0.05, 0.012),
        ("saturated_h_equal_reset", 20.0, 1e-25),
    ] {
        let mut market = usd_eur_market();
        market.ir_reversions[0] = a0;
        market.ir_vols[0] = vol0;
        if label == "saturated_h_equal_reset" {
            let h2 = (1.0 - (-a0 * 2.0_f64).exp()) / a0;
            let h3 = (1.0 - (-a0 * 3.0_f64).exp()) / a0;
            assert_eq!(h3 - h2, 0.0, "expected bitwise h(3.0) == h(2.0)");
        }

        let aad = try_compute_dynamic_capital_kva_simd_aad(
            &cfg, &market, &ext, &opt, &trades, &times, None,
        )
        .unwrap_or_else(|e| panic!("{label}: SIMD AAD failed: {e}"));

        let mut m_d = lift_market::<3>(&market);
        let e_d = lift_ext::<3>(&ext);
        m_d.zero_curves[0].zero_rates[1] = Dual::variable(market.zero_curves[0].zero_rates[1], 0);
        m_d.zero_curves[1].zero_rates[1] = Dual::variable(market.zero_curves[1].zero_rates[1], 1);
        m_d.fx_spots[0] = Dual::variable(market.fx_spots[0], 2);
        let val_d = try_evaluate_dynamic_capital_kva(
            &cfg,
            &m_d,
            &e_d,
            &DynamicCapitalKvaOptions::new(lift_cap::<3>(&cap)).with_record_t0_snapshot(false),
            &trades,
            &times,
        )
        .expect("MtmResetXccy Dual");

        assert_close(
            aad.kva_gradients.ext.base.d_zero_rates[0][1],
            val_d.kva.d[0],
            1e-8,
            1e-7,
            &format!("{label} SIMD vs Dual KVA usd_z1"),
        );
        assert_close(
            aad.kva_gradients.ext.base.d_zero_rates[1][1],
            val_d.kva.d[1],
            1e-8,
            1e-7,
            &format!("{label} SIMD vs Dual KVA eur_z1"),
        );
        assert_close(
            aad.kva_gradients.ext.base.d_fx_spots[0],
            val_d.kva.d[2],
            1e-8,
            1e-7,
            &format!("{label} SIMD vs Dual KVA fx_spot"),
        );

        // Independent central FD verification against SIMD AAD.
        let h_r = 1e-6;
        let mut mp = market.clone();
        let mut mm = market.clone();
        mp.zero_curves[0].zero_rates[1] += h_r;
        mm.zero_curves[0].zero_rates[1] -= h_r;
        let vp = try_evaluate_dynamic_capital_kva(&cfg, &mp, &ext, &opt, &trades, &times).unwrap();
        let vm = try_evaluate_dynamic_capital_kva(&cfg, &mm, &ext, &opt, &trades, &times).unwrap();
        let fd_usd_z1 = (vp.kva - vm.kva) / (2.0 * h_r);
        assert_close(
            aad.kva_gradients.ext.base.d_zero_rates[0][1],
            fd_usd_z1,
            1e-4,
            1e-4,
            &format!("{label} SIMD vs central FD KVA usd_z1"),
        );

        let h_fx = 1e-6;
        let mut fp = market.clone();
        let mut fm = market.clone();
        fp.fx_spots[0] += h_fx;
        fm.fx_spots[0] -= h_fx;
        let vfp = try_evaluate_dynamic_capital_kva(&cfg, &fp, &ext, &opt, &trades, &times).unwrap();
        let vfm = try_evaluate_dynamic_capital_kva(&cfg, &fm, &ext, &opt, &trades, &times).unwrap();
        let fd_fx = (vfp.kva - vfm.kva) / (2.0 * h_fx);
        assert_close(
            aad.kva_gradients.ext.base.d_fx_spots[0],
            fd_fx,
            1e-4,
            1e-4,
            &format!("{label} SIMD vs central FD KVA fx_spot"),
        );
    }
}

#[test]
fn single_name_cds_fixed_hedge_tenor_validation_and_tape_rollback() {
    let market = usd_eur_market();
    let ext = CgXvaMarketExtensions::default();
    let trades = vec![usd_swap(3_000_000.0, 0.036, 3, true)];
    let cfg = CgXvaConfig::default().with_paths(16).with_seed(0x5523_u64);
    let times = vec![0.5, 1.0, 2.0];

    let mk_opt = |tenor: SaCvaTenorV16| {
        let mut cap = DynamicCapitalKvaSpec::basel_endgame_default(0.10);
        cap.cva_hedges = vec![DynamicCvaHedgeSpec::SingleNameCdsFixed {
            notional: 500_000.0,
            maturity: 3.0,
            recovery_rate: 0.40,
            tenor,
            reference_rw: 0.05,
            ba_cva_hedge_correlation: 0.80,
        }];
        DynamicCapitalKvaOptions::new(cap)
    };

    // Every non-MAR50 credit tenor must fail with InvalidConfig (no silent fallback to Y3)
    // and leave zero TapeScope / SimdTapeScope leaks.
    for bad_tenor in [
        SaCvaTenorV16::Y2,
        SaCvaTenorV16::Y30,
        SaCvaTenorV16::Parallel,
        SaCvaTenorV16::None,
    ] {
        let opt = mk_opt(bad_tenor);
        let err_eval = try_evaluate_dynamic_capital_kva(&cfg, &market, &ext, &opt, &trades, &times);
        assert!(
            matches!(err_eval, Err(DynamicCapitalKvaError::InvalidConfig(_))),
            "tenor {bad_tenor:?} must be rejected with InvalidConfig, got {err_eval:?}"
        );
        let err_simd = try_compute_dynamic_capital_kva_simd_aad(
            &cfg, &market, &ext, &opt, &trades, &times, None,
        );
        assert!(
            matches!(err_simd, Err(DynamicCapitalKvaError::InvalidConfig(_))),
            "SIMD AAD tenor {bad_tenor:?} must be rejected with InvalidConfig"
        );
        assert!(SimdTapeScope::try_with_active(|_| ()).is_none());
    }

    // All 5 MAR50 credit tenors (M6, Y1, Y3, Y5, Y10) must be accepted cleanly.
    for good_tenor in [
        SaCvaTenorV16::M6,
        SaCvaTenorV16::Y1,
        SaCvaTenorV16::Y3,
        SaCvaTenorV16::Y5,
        SaCvaTenorV16::Y10,
    ] {
        let opt = mk_opt(good_tenor);
        let rep = try_evaluate_dynamic_capital_kva(&cfg, &market, &ext, &opt, &trades, &times)
            .unwrap_or_else(|e| panic!("valid MAR50 credit tenor {good_tenor:?} failed: {e}"));
        assert!(rep.kva.is_finite() && rep.kva >= 0.0);
    }
}

#[test]
fn smooth_mta_differential_label_ad_vs_dual_tapevar_simd_and_fd_parity() {
    let market = usd_eur_market();
    let ext = CgXvaMarketExtensions::default();
    let trades = vec![
        usd_swap(5_000_000.0, 0.036, 4, true),
        CgXvaTradeSpec::FxForward(CamFxForward::from_strike(1, 2_000_000.0, 1.11, 2.0, true)),
    ];
    let cfg = CgXvaConfig::default().with_paths(32).with_seed(0x5524_u64);
    let times = vec![0.5, 1.0, 2.0, 3.0];

    let mut cap = DynamicCapitalKvaSpec::basel_endgame_default(0.11);
    cap.cva_capital_method = DynamicCvaCapitalMethod::SaCva;
    cap.smooth_mode = SmoothClampMode::SmoothC2 { eps: 1e-2 };
    cap.surrogate.lambda_diff = 0.50;
    cap.fungible_reserve_fraction = 1.0;
    cap.fca_cva_deduction_weight = 1.0;
    cap.fca_kva_deduction_weight = 1.0;

    // Wide smooth MTA transition band so many paths land strictly inside 0 < u < 1
    // where d(csa_th)/dd != 0 and d(csa_th)/dmta != 0.
    let csa = CgXvaCsaSpec::zero_threshold(1)
        .with_thresholds(20_000.0, 20_000.0)
        .with_mtas(60_000.0, 60_000.0)
        .with_mta_smooth_eps(40_000.0)
        .with_csa_spread(0.002);

    let opt = DynamicCapitalKvaOptions::new(cap.clone())
        .with_csa(csa.clone())
        .with_surrogate_adjoint_mode(SurrogateAdjointMode::FullRegressionVjp);

    let aad =
        try_compute_dynamic_capital_kva_simd_aad(&cfg, &market, &ext, &opt, &trades, &times, None)
            .expect("smooth-MTA SIMD AAD");

    // Verify paths actually exercise the smooth MTA transition band.
    assert!(
        aad.kva_gradients.csa.d_mta_call.abs() > 1e-6
            || aad.kva_gradients.csa.d_mta_post.abs() > 1e-6,
        "expected non-zero smooth-MTA KVA sensitivity (call={}, post={})",
        aad.kva_gradients.csa.d_mta_call,
        aad.kva_gradients.csa.d_mta_post
    );

    // 1. Forward AD (`Dual<5>`): usd_z2, fx_spot, mta_call, mta_post, threshold_call.
    let mut m_d = lift_market::<5>(&market);
    let e_d = lift_ext::<5>(&ext);
    let mut csa_d = lift_csa::<5>(&csa);
    m_d.zero_curves[0].zero_rates[2] = Dual::variable(market.zero_curves[0].zero_rates[2], 0);
    m_d.fx_spots[0] = Dual::variable(market.fx_spots[0], 1);
    csa_d.mta_call = Dual::variable(csa.mta_call, 2);
    csa_d.mta_post = Dual::variable(csa.mta_post, 3);
    csa_d.threshold_call = Dual::variable(csa.threshold_call, 4);
    let opt_d = DynamicCapitalKvaOptions::new(lift_cap::<5>(&cap))
        .with_csa(csa_d)
        .with_record_t0_snapshot(false);
    let val_d = try_evaluate_dynamic_capital_kva(&cfg, &m_d, &e_d, &opt_d, &trades, &times)
        .expect("smooth-MTA Dual<5>");

    let simd_kva = [
        ("usd_z2", aad.kva_gradients.ext.base.d_zero_rates[0][2]),
        ("fx_spot", aad.kva_gradients.ext.base.d_fx_spots[0]),
        ("mta_call", aad.kva_gradients.csa.d_mta_call),
        ("mta_post", aad.kva_gradients.csa.d_mta_post),
        ("th_call", aad.kva_gradients.csa.d_threshold_call),
    ];
    let simd_tot = [
        aad.total_xva_gradients.ext.base.d_zero_rates[0][2],
        aad.total_xva_gradients.ext.base.d_fx_spots[0],
        aad.total_xva_gradients.csa.d_mta_call,
        aad.total_xva_gradients.csa.d_mta_post,
        aad.total_xva_gradients.csa.d_threshold_call,
    ];
    for (i, &(label, gk)) in simd_kva.iter().enumerate() {
        assert_close(
            gk,
            val_d.kva.d[i],
            1e-8,
            1e-8,
            &format!("smooth-MTA SIMD vs Dual KVA {label}"),
        );
        assert_close(
            simd_tot[i],
            val_d.total_xva.d[i],
            1e-8,
            1e-8,
            &format!("smooth-MTA SIMD vs Dual TotalXVA {label}"),
        );
    }

    // 2. Scalar reverse-mode `TapeVar<f64>` parity vs Dual & SIMD AAD.
    {
        let guard = TapeScope::guard();
        let (m_tv, e_tv, opt_tv, z2_tv, mta_call_tv, th_call_tv) = TapeScope::with_active(|t| {
            let lv = |v: &[f64]| v.iter().map(|&x| TapeVar::from_f64(x)).collect();
            let z2 = t.input(market.zero_curves[0].zero_rates[2]);
            let mta_c = t.input(csa.mta_call);
            let th_c = t.input(csa.threshold_call);
            let mut usd_z: Vec<TapeVar<f64>> = lv(&market.zero_curves[0].zero_rates);
            usd_z[2] = z2;
            let m_tv = CgXvaMarketInputs {
                reference_date: market.reference_date,
                zero_curves: vec![
                    CgXvaZeroCurveSpec {
                        ccy: market.zero_curves[0].ccy.clone(),
                        pillar_times: market.zero_curves[0].pillar_times.clone(),
                        zero_rates: usd_z,
                    },
                    CgXvaZeroCurveSpec {
                        ccy: market.zero_curves[1].ccy.clone(),
                        pillar_times: market.zero_curves[1].pillar_times.clone(),
                        zero_rates: lv(&market.zero_curves[1].zero_rates),
                    },
                ],
                ir_reversions: market.ir_reversions.clone(),
                ir_vols: market.ir_vols.clone(),
                fx_spots: lv(&market.fx_spots),
                fx_vols: market.fx_vols.clone(),
                correlation: market.correlation.clone(),
                cpty_hazard: CgXvaHazardCurveSpec {
                    pillar_times: market.cpty_hazard.pillar_times.clone(),
                    hazard_rates: lv(&market.cpty_hazard.hazard_rates),
                },
                own_hazard: CgXvaHazardCurveSpec {
                    pillar_times: market.own_hazard.pillar_times.clone(),
                    hazard_rates: lv(&market.own_hazard.hazard_rates),
                },
                lgd_counterparty: TapeVar::from_f64(market.lgd_counterparty),
                lgd_own: TapeVar::from_f64(market.lgd_own),
                funding_borrow_spread: TapeVar::from_f64(market.funding_borrow_spread),
                funding_lend_spread: TapeVar::from_f64(market.funding_lend_spread),
                im_funding_spread: TapeVar::from_f64(market.im_funding_spread),
                csa_threshold: None,
            };
            let e_tv = CgXvaMarketExtensions::<TapeVar<f64>>::default();
            let mut cap_tv =
                DynamicCapitalKvaSpec::basel_endgame_default(TapeVar::from_f64(cap.hurdle_rate));
            cap_tv.cva_capital_method = cap.cva_capital_method;
            cap_tv.smooth_mode = cap.smooth_mode;
            cap_tv.surrogate = cap.surrogate.clone();
            cap_tv.fungible_reserve_fraction = TapeVar::from_f64(cap.fungible_reserve_fraction);
            cap_tv.fca_cva_deduction_weight = TapeVar::from_f64(cap.fca_cva_deduction_weight);
            cap_tv.fca_kva_deduction_weight = TapeVar::from_f64(cap.fca_kva_deduction_weight);
            let csa_tv = CgXvaCsaSpec {
                mpor_steps: csa.mpor_steps,
                threshold_call: th_c,
                threshold_post: TapeVar::from_f64(csa.threshold_post),
                mta_call: mta_c,
                mta_post: TapeVar::from_f64(csa.mta_post),
                independent_amount: TapeVar::from_f64(csa.independent_amount),
                csa_spread: TapeVar::from_f64(csa.csa_spread),
                mta_smooth_eps: csa.mta_smooth_eps,
                include_mpor_cashflow_gap: csa.include_mpor_cashflow_gap,
            };
            let opt_tv = DynamicCapitalKvaOptions::new(cap_tv)
                .with_csa(csa_tv)
                .with_record_t0_snapshot(false);
            (m_tv, e_tv, opt_tv, z2, mta_c, th_c)
        });
        let val_tv = try_evaluate_dynamic_capital_kva(&cfg, &m_tv, &e_tv, &opt_tv, &trades, &times)
            .expect("smooth-MTA TapeVar");
        let adj = TapeScope::gradient_from(val_tv.kva);
        assert_close(
            adj.gradient(z2_tv),
            val_d.kva.d[0],
            1e-9,
            1e-9,
            "smooth-MTA TapeVar vs Dual KVA usd_z2",
        );
        assert_close(
            adj.gradient(mta_call_tv),
            val_d.kva.d[2],
            1e-9,
            1e-9,
            "smooth-MTA TapeVar vs Dual KVA mta_call",
        );
        assert_close(
            adj.gradient(th_call_tv),
            val_d.kva.d[4],
            1e-9,
            1e-9,
            "smooth-MTA TapeVar vs Dual KVA th_call",
        );
        drop(guard.stop());
    }

    // 3. Central FD verification for usd_z2, mta_call, mta_post, and threshold_call.
    let eval_f64 = |m: &CgXvaMarketInputs<f64>, c: &CgXvaCsaSpec<f64>| {
        let o = DynamicCapitalKvaOptions::new(cap.clone())
            .with_csa(c.clone())
            .with_record_t0_snapshot(false);
        try_evaluate_dynamic_capital_kva(&cfg, m, &ext, &o, &trades, &times).unwrap()
    };

    let h_z = 1e-6;
    let mut mp = market.clone();
    let mut mm = market.clone();
    mp.zero_curves[0].zero_rates[2] += h_z;
    mm.zero_curves[0].zero_rates[2] -= h_z;
    let vp = eval_f64(&mp, &csa);
    let vm = eval_f64(&mm, &csa);
    assert_close(
        aad.kva_gradients.ext.base.d_zero_rates[0][2],
        (vp.kva - vm.kva) / (2.0 * h_z),
        1e-4,
        1e-4,
        "smooth-MTA SIMD vs central FD KVA usd_z2",
    );

    let h_c = 1.0;
    let mut cp = csa.clone();
    let mut cm = csa.clone();
    cp.mta_call += h_c;
    cm.mta_call -= h_c;
    let vp = eval_f64(&market, &cp);
    let vm = eval_f64(&market, &cm);
    assert_close(
        aad.kva_gradients.csa.d_mta_call,
        (vp.kva - vm.kva) / (2.0 * h_c),
        1e-4,
        1e-5,
        "smooth-MTA SIMD vs central FD KVA mta_call",
    );
    assert_close(
        aad.total_xva_gradients.csa.d_mta_call,
        (vp.total_xva - vm.total_xva) / (2.0 * h_c),
        1e-4,
        1e-5,
        "smooth-MTA SIMD vs central FD TotalXVA mta_call",
    );

    let mut pp = csa.clone();
    let mut pm = csa.clone();
    pp.mta_post += h_c;
    pm.mta_post -= h_c;
    let vp = eval_f64(&market, &pp);
    let vm = eval_f64(&market, &pm);
    assert_close(
        aad.kva_gradients.csa.d_mta_post,
        (vp.kva - vm.kva) / (2.0 * h_c),
        1e-4,
        1e-5,
        "smooth-MTA SIMD vs central FD KVA mta_post",
    );

    let mut tp = csa.clone();
    let mut tm = csa.clone();
    tp.threshold_call += h_c;
    tm.threshold_call -= h_c;
    let vp = eval_f64(&market, &tp);
    let vm = eval_f64(&market, &tm);
    assert_close(
        aad.kva_gradients.csa.d_threshold_call,
        (vp.kva - vm.kva) / (2.0 * h_c),
        1e-4,
        1e-5,
        "smooth-MTA SIMD vs central FD KVA threshold_call",
    );
}

#[test]
fn foreign_floating_cva_and_fx_label_retain_sub_ulp_coupon_before_and_at_payment() {
    let mut m = deterministic_vm_market();
    m.zero_curves[1].zero_rates.fill(1e-20);
    let cfg = CgXvaConfig::default().with_paths(9);
    let tr = [CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
        ccy_idx: 1,
        notional: 1e20,
        fixed_rate: 0.,
        start_time: 0.,
        payment_times: vec![1.],
        accruals: vec![1.],
        is_payer: true,
    })];
    for t in [0.25, 1.] {
        let csa = CgXvaCsaSpec::zero_threshold(0)
            .with_thresholds(100., 100.)
            .with_mpor_cashflow_gap(true);
        let options =
            DynamicCapitalKvaOptions::new(DynamicCapitalKvaSpec::basel_endgame_default(0.11))
                .with_csa(csa);
        let r = try_compute_dynamic_capital_kva_simd_aad(
            &cfg,
            &m,
            &Default::default(),
            &options,
            &tr,
            &[t],
            None,
        )
        .unwrap();
        let delta = m.lgd_counterparty * (-(-m.cpty_hazard.hazard_rates[0] * t).exp_m1());
        assert_close(
            r.valuation.cva,
            m.fx_spots[0] * delta,
            1e-12,
            1e-15,
            "single signed coupon CVA",
        );
        assert_close(
            r.cva_gradients.ext.base.d_fx_spots[0],
            delta,
            1e-12,
            1e-15,
            "market FX delta",
        );
        let s = r.valuation.t0_snapshot.unwrap();
        assert_close(
            s.cva_fx_deltas_cash_per_spot[0],
            delta,
            1e-12,
            1e-15,
            "regression label",
        );
    }
}
