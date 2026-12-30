use ql_ad::{Dual, Real, SimdTapeScope, TapeScope, TapeVar};
use ql_curves::{DiscountedIrsMultiHelper, IrsSwapInstrument, MultiCurveSystem};
use ql_models::{LgmSwaptionPillar, SwaptionImpliedVolKind};
use ql_time::{Date, DayCounter, Frequency};
use ql_xva::{
    BermudanSettlement, CamAmcBasisKind, CamAmcCubeError, CamBermudanSwaption,
    CamConstNotionalXccyFixedFloat, CamFxForward, CamFxOption, CamVanillaSwap,
    CamZeroCouponInflationSwap, CgXvaBaseNettingCache, CgXvaCompressionKktSpec, CgXvaConfig,
    CgXvaCreditFactorSpec, CgXvaCsaGradients, CgXvaCsaSpec, CgXvaEngine,
    CgXvaEnhancedGradientBundle, CgXvaEnhancedOptions, CgXvaEnhancedValuation,
    CgXvaHazardCurveSpec, CgXvaInflationFactorSpec, CgXvaIrLgmGridSpec, CgXvaKvaGradients,
    CgXvaKvaSpec, CgXvaKvaTradeAddonSpec, CgXvaMarketExtensions, CgXvaMarketInputs,
    CgXvaParPullback, CgXvaSwaptionVegaParCurrencySpec, CgXvaTradeSpec, CgXvaWwrSpec,
    CgXvaZeroCurveSpec, MvaDimMode, XccyLegKind, try_build_cg_xva_compression_spec,
    try_compute_cg_xva_enhanced_simd_aad_greeks,
    try_compute_cg_xva_simd_aad_greeks_with_extensions, try_evaluate_cg_xva_enhanced,
    try_evaluate_cg_xva_with_extensions, try_optimize_cg_xva_compression_kkt,
};

fn assert_close(actual: f64, expected: f64, rel_tol: f64, abs_tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    let bound = abs_tol.max(rel_tol * expected.abs().max(actual.abs()));
    assert!(
        diff.is_finite() && diff <= bound,
        "{label}: actual={actual:.15e}, expected={expected:.15e}, diff={diff:.3e}, bound={bound:.3e}"
    );
}

fn usd_eur_market() -> CgXvaMarketInputs<f64> {
    CgXvaMarketInputs {
        reference_date: Date::from_ymd(2025, 1, 2).unwrap(),
        zero_curves: vec![
            CgXvaZeroCurveSpec {
                ccy: "USD".into(),
                pillar_times: vec![0.5, 1.0, 2.0, 5.0],
                zero_rates: vec![0.043, 0.041, 0.039, 0.038],
            },
            CgXvaZeroCurveSpec {
                ccy: "EUR".into(),
                pillar_times: vec![0.5, 1.0, 2.0, 5.0],
                zero_rates: vec![0.028, 0.027, 0.026, 0.025],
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
    // 5x5 SPD correlation in [ir0, ir1, fx0, cr_cpty, cr_own] order.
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

fn usd_payer_swap(notional: f64, fixed_rate: f64) -> CgXvaTradeSpec {
    CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
        ccy_idx: 0,
        notional,
        fixed_rate,
        start_time: 0.0,
        payment_times: vec![1.0, 2.0, 3.0, 4.0],
        accruals: vec![1.0, 1.0, 1.0, 1.0],
        is_payer: true,
    })
}

fn eur_receiver_swap(notional: f64, fixed_rate: f64) -> CgXvaTradeSpec {
    CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
        ccy_idx: 1,
        notional,
        fixed_rate,
        start_time: 0.5,
        payment_times: vec![1.5, 2.5, 3.5],
        accruals: vec![1.0, 1.0, 1.0],
        is_payer: false,
    })
}

fn multiccy_portfolio_with_bermudan() -> Vec<CgXvaTradeSpec> {
    vec![
        usd_payer_swap(8_000_000.0, 0.036),
        eur_receiver_swap(4_000_000.0, 0.025),
        CgXvaTradeSpec::FxForward(CamFxForward::from_strike(1, 2_500_000.0, 1.11, 2.0, true)),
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
        CgXvaTradeSpec::FxOption(CamFxOption::call(1, 2_000_000.0, 1.12, 2.0, true)),
        CgXvaTradeSpec::BermudanSwaption(
            CamBermudanSwaption::new(
                0,
                5_000_000.0,
                0.037,
                vec![1.0, 2.0, 3.0],
                vec![2.0, 3.0, 4.0],
                vec![1.0, 1.0, 1.0],
                true,
                BermudanSettlement::Physical,
            )
            .with_regression(CamAmcBasisKind::Chebyshev, 3, 1e-8),
        ),
    ]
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

fn lift_market<const N: usize>(m: &CgXvaMarketInputs<f64>) -> CgXvaMarketInputs<Dual<N>> {
    let lv = |v: &[f64]| v.iter().map(|&x| Dual::<N>::from_value(x)).collect();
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
        lgd_counterparty: Dual::from_value(m.lgd_counterparty),
        lgd_own: Dual::from_value(m.lgd_own),
        funding_borrow_spread: Dual::from_value(m.funding_borrow_spread),
        funding_lend_spread: Dual::from_value(m.funding_lend_spread),
        im_funding_spread: Dual::from_value(m.im_funding_spread),
        csa_threshold: m.csa_threshold.map(Dual::from_value),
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
            .map(|cr| CgXvaCreditFactorSpec {
                ccy_idx: cr.ccy_idx,
                reversion: cr.reversion,
                vol: cr.vol,
                hazard_curve: CgXvaHazardCurveSpec {
                    pillar_times: cr.hazard_curve.pillar_times.clone(),
                    hazard_rates: lv(&cr.hazard_curve.hazard_rates),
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

fn lift_kva<const N: usize>(k: &CgXvaKvaSpec<f64>) -> CgXvaKvaSpec<Dual<N>> {
    CgXvaKvaSpec {
        hurdle_rate: Dual::from_value(k.hurdle_rate),
        capital_ratio: Dual::from_value(k.capital_ratio),
        ccr_risk_weight: Dual::from_value(k.ccr_risk_weight),
        cva_risk_weight: Dual::from_value(k.cva_risk_weight),
        alpha: k.alpha,
        trade_addons: k.trade_addons.clone(),
        capital_funding_spread: Dual::from_value(k.capital_funding_spread),
    }
}

fn assert_csa_grads_close(
    a: &CgXvaCsaGradients,
    b: &CgXvaCsaGradients,
    rel: f64,
    abs: f64,
    tag: &str,
) {
    assert_close(
        a.d_threshold_call,
        b.d_threshold_call,
        rel,
        abs,
        &format!("{tag} d_hc"),
    );
    assert_close(
        a.d_threshold_post,
        b.d_threshold_post,
        rel,
        abs,
        &format!("{tag} d_hp"),
    );
    assert_close(a.d_mta_call, b.d_mta_call, rel, abs, &format!("{tag} d_mc"));
    assert_close(a.d_mta_post, b.d_mta_post, rel, abs, &format!("{tag} d_mp"));
    assert_close(
        a.d_independent_amount,
        b.d_independent_amount,
        rel,
        abs,
        &format!("{tag} d_ia"),
    );
    assert_close(
        a.d_csa_spread,
        b.d_csa_spread,
        rel,
        abs,
        &format!("{tag} d_sp"),
    );
}

fn assert_kva_grads_close(
    a: &CgXvaKvaGradients,
    b: &CgXvaKvaGradients,
    rel: f64,
    abs: f64,
    tag: &str,
) {
    assert_close(
        a.d_hurdle_rate,
        b.d_hurdle_rate,
        rel,
        abs,
        &format!("{tag} d_hurdle"),
    );
    assert_close(
        a.d_capital_ratio,
        b.d_capital_ratio,
        rel,
        abs,
        &format!("{tag} d_cap_ratio"),
    );
    assert_close(
        a.d_ccr_risk_weight,
        b.d_ccr_risk_weight,
        rel,
        abs,
        &format!("{tag} d_ccr_rw"),
    );
    assert_close(
        a.d_cva_risk_weight,
        b.d_cva_risk_weight,
        rel,
        abs,
        &format!("{tag} d_cva_rw"),
    );
    assert_close(
        a.d_capital_funding_spread,
        b.d_capital_funding_spread,
        rel,
        abs,
        &format!("{tag} d_cap_sp"),
    );
}

fn assert_enhanced_grads_diff_match(
    delta: &CgXvaEnhancedGradientBundle,
    comb: &CgXvaEnhancedGradientBundle,
    base: &CgXvaEnhancedGradientBundle,
    rel: f64,
    abs: f64,
    tag: &str,
) {
    let z_scale = comb
        .ext
        .base
        .d_zero_rates
        .iter()
        .flatten()
        .fold(0.0_f64, |m, &x| m.max(x.abs()));
    let z_abs = abs.max(rel * z_scale);
    for c in 0..delta.ext.base.d_zero_rates.len() {
        for j in 0..delta.ext.base.d_zero_rates[c].len() {
            assert_close(
                delta.ext.base.d_zero_rates[c][j],
                comb.ext.base.d_zero_rates[c][j] - base.ext.base.d_zero_rates[c][j],
                rel,
                z_abs,
                &format!("{tag} dz[{c}][{j}]"),
            );
        }
        assert_close(
            delta.ext.base.d_ir_vols[c],
            comb.ext.base.d_ir_vols[c] - base.ext.base.d_ir_vols[c],
            rel,
            z_abs,
            &format!("{tag} dir_vol[{c}]"),
        );
        for k in 0..delta.ext.d_ir_lgm_alphas[c].len() {
            assert_close(
                delta.ext.d_ir_lgm_alphas[c][k],
                comb.ext.d_ir_lgm_alphas[c][k] - base.ext.d_ir_lgm_alphas[c][k],
                rel,
                z_abs,
                &format!("{tag} dalpha[{c}][{k}]"),
            );
        }
    }
    for f in 0..delta.ext.base.d_fx_spots.len() {
        assert_close(
            delta.ext.base.d_fx_spots[f],
            comb.ext.base.d_fx_spots[f] - base.ext.base.d_fx_spots[f],
            rel,
            z_abs,
            &format!("{tag} dfx[{f}]"),
        );
        assert_close(
            delta.ext.base.d_fx_vols[f],
            comb.ext.base.d_fx_vols[f] - base.ext.base.d_fx_vols[f],
            rel,
            z_abs,
            &format!("{tag} dfxv[{f}]"),
        );
    }
    for j in 0..delta.ext.base.d_cpty_hazard_rates.len() {
        assert_close(
            delta.ext.base.d_cpty_hazard_rates[j],
            comb.ext.base.d_cpty_hazard_rates[j] - base.ext.base.d_cpty_hazard_rates[j],
            rel,
            z_abs,
            &format!("{tag} dh_cpty[{j}]"),
        );
    }
    for j in 0..delta.ext.base.d_own_hazard_rates.len() {
        assert_close(
            delta.ext.base.d_own_hazard_rates[j],
            comb.ext.base.d_own_hazard_rates[j] - base.ext.base.d_own_hazard_rates[j],
            rel,
            z_abs,
            &format!("{tag} dh_own[{j}]"),
        );
    }
    for k in 0..delta.ext.d_cr_vols.len() {
        assert_close(
            delta.ext.d_cr_vols[k],
            comb.ext.d_cr_vols[k] - base.ext.d_cr_vols[k],
            rel,
            z_abs,
            &format!("{tag} d_cr_vol[{k}]"),
        );
    }
    assert_eq!(delta.d_correlation.len(), comb.d_correlation.len());
    for i in 0..delta.d_correlation.len() {
        for j in 0..delta.d_correlation[i].len() {
            assert_close(
                delta.d_correlation[i][j],
                comb.d_correlation[i][j] - base.d_correlation[i][j],
                rel,
                z_abs,
                &format!("{tag} dcorr[{i}][{j}]"),
            );
        }
    }
    assert_close(
        delta.ext.base.d_funding_borrow_spread,
        comb.ext.base.d_funding_borrow_spread - base.ext.base.d_funding_borrow_spread,
        rel,
        z_abs,
        &format!("{tag} d_borrow"),
    );
    assert_close(
        delta.ext.base.d_funding_lend_spread,
        comb.ext.base.d_funding_lend_spread - base.ext.base.d_funding_lend_spread,
        rel,
        z_abs,
        &format!("{tag} d_lend"),
    );
    assert_close(
        delta.ext.base.d_im_funding_spread,
        comb.ext.base.d_im_funding_spread - base.ext.base.d_im_funding_spread,
        rel,
        z_abs,
        &format!("{tag} d_im"),
    );
    let csa_diff = CgXvaCsaGradients {
        d_threshold_call: comb.csa.d_threshold_call - base.csa.d_threshold_call,
        d_threshold_post: comb.csa.d_threshold_post - base.csa.d_threshold_post,
        d_mta_call: comb.csa.d_mta_call - base.csa.d_mta_call,
        d_mta_post: comb.csa.d_mta_post - base.csa.d_mta_post,
        d_independent_amount: comb.csa.d_independent_amount - base.csa.d_independent_amount,
        d_csa_spread: comb.csa.d_csa_spread - base.csa.d_csa_spread,
    };
    let kva_diff = CgXvaKvaGradients {
        d_hurdle_rate: comb.kva.d_hurdle_rate - base.kva.d_hurdle_rate,
        d_capital_ratio: comb.kva.d_capital_ratio - base.kva.d_capital_ratio,
        d_ccr_risk_weight: comb.kva.d_ccr_risk_weight - base.kva.d_ccr_risk_weight,
        d_cva_risk_weight: comb.kva.d_cva_risk_weight - base.kva.d_cva_risk_weight,
        d_capital_funding_spread: comb.kva.d_capital_funding_spread
            - base.kva.d_capital_funding_spread,
    };
    assert_csa_grads_close(&delta.csa, &csa_diff, rel, z_abs, tag);
    assert_kva_grads_close(&delta.kva, &kva_diff, rel, z_abs, tag);
}

fn assert_euler_conservation(val: &CgXvaEnhancedValuation<f64>, tol: f64, label: &str) {
    assert!(!val.trade_allocations.is_empty(), "{label}: empty allocs");
    let sum = |f: fn(&ql_xva::CgXvaTradeEulerAllocation<f64>) -> f64| -> f64 {
        val.trade_allocations.iter().map(f).sum()
    };
    assert_close(
        sum(|a| a.t0_mtm),
        val.t0_mtm,
        tol,
        tol,
        &format!("{label} t0_mtm"),
    );
    assert_close(sum(|a| a.cva), val.cva, tol, tol, &format!("{label} cva"));
    assert_close(sum(|a| a.dva), val.dva, tol, tol, &format!("{label} dva"));
    assert_close(sum(|a| a.fca), val.fca, tol, tol, &format!("{label} fca"));
    assert_close(sum(|a| a.fba), val.fba, tol, tol, &format!("{label} fba"));
    assert_close(
        sum(|a| a.colva),
        val.colva,
        tol,
        tol,
        &format!("{label} colva"),
    );
    assert_close(sum(|a| a.mva), val.mva, tol, tol, &format!("{label} mva"));
    assert_close(sum(|a| a.kva), val.kva, tol, tol, &format!("{label} kva"));
    assert_close(
        sum(|a| a.total_xva),
        val.total_xva,
        tol,
        tol,
        &format!("{label} total_xva"),
    );
    for m in 0..val.exposure_times.len() {
        let epe_sum: f64 = val
            .trade_allocations
            .iter()
            .map(|a| a.allocated_epe[m])
            .sum();
        let ene_sum: f64 = val
            .trade_allocations
            .iter()
            .map(|a| a.allocated_ene[m])
            .sum();
        assert_close(
            epe_sum,
            val.discounted_epe[m],
            tol,
            tol,
            &format!("{label} epe[{m}]"),
        );
        assert_close(
            ene_sum,
            val.discounted_ene[m],
            tol,
            tol,
            &format!("{label} ene[{m}]"),
        );
    }
}

// ---------------------------------------------------------------------------
// Test 1: CrLgm1f Stochastic-Credit WWR/RWR + Zero Credit-Vol Limit (< 1e-12)
//         + 8-Lane SIMD AAD Gradients vs Central FD (< 1e-6)
// ---------------------------------------------------------------------------

#[test]
fn zero_vol_wwr_preserves_small_default_masses_and_market_risk() {
    let mut m = usd_eur_market();
    m.cpty_hazard.hazard_rates.fill(1e-20);
    m.own_hazard.hazard_rates.fill(2e-20);
    let cfg = CgXvaConfig::default().with_paths(17).with_seed(42);
    let ext = wwr_extensions(0., 0., 0.2, 0.3);
    let tr = [usd_payer_swap(1e6, 0.035)];
    let times = [0.25, 0.5, 1., 1.5, 2., 2.5];
    let price = |wwr| {
        try_compute_cg_xva_enhanced_simd_aad_greeks(
            &cfg,
            &m,
            &ext,
            &CgXvaEnhancedOptions::default().with_wwr(wwr),
            &tr,
            &times,
            None,
        )
        .unwrap()
    };
    let base = price(CgXvaWwrSpec::none());
    assert!(base.valuation.cva > 0. && base.valuation.dva > 0.);
    for spec in [
        CgXvaWwrSpec::counterparty_only(0),
        CgXvaWwrSpec::bilateral(0, 1),
    ] {
        let w = price(spec);
        assert_close(w.valuation.cva, base.valuation.cva, 1e-13, 0., "WWR CVA");
        assert_close(w.valuation.dva, base.valuation.dva, 1e-13, 0., "WWR DVA");
        assert_close(
            w.cva_gradients.ext.base.d_ir_vols[0],
            base.cva_gradients.ext.base.d_ir_vols[0],
            1e-12,
            0.,
            "WWR CVA vega",
        );
    }
}

#[test]
fn test1_crlgm1f_wwr_zero_vol_limit_monotonicity_and_simd_aad() {
    let market = usd_eur_market();
    let exposure_times = vec![0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5];
    let trades = vec![
        usd_payer_swap(10_000_000.0, 0.038),
        eur_receiver_swap(3_000_000.0, 0.026),
        CgXvaTradeSpec::FxForward(CamFxForward::from_strike(1, 2_000_000.0, 1.11, 2.0, true)),
    ];

    // 1A. Zero credit-vol limit of bilateral CrLgm1f WWR must match independent cg_xva_extensions to < 1e-12.
    let ext_zero_vol = wwr_extensions(0.0, 0.0, 0.55, -0.35);
    let opt_wwr = CgXvaEnhancedOptions::default().with_wwr(CgXvaWwrSpec::bilateral(0, 1));
    for &(dim_mode, label) in &[
        (MvaDimMode::UnconditionalGaussian, "uncond"),
        (
            MvaDimMode::ConditionalRegression {
                regression_degree: 2,
                basis_kind: CamAmcBasisKind::Chebyshev,
                ridge_lambda: 1e-6,
            },
            "cond_reg",
        ),
    ] {
        let cfg = CgXvaConfig::default()
            .with_paths(27)
            .with_seed(2026_0901)
            .with_dim_mode(dim_mode);
        let ref_val = try_evaluate_cg_xva_with_extensions(
            &cfg,
            &market,
            &ext_zero_vol,
            &trades,
            &exposure_times,
        )
        .unwrap();
        let enh_val = try_evaluate_cg_xva_enhanced(
            &cfg,
            &market,
            &ext_zero_vol,
            &opt_wwr,
            &trades,
            &exposure_times,
        )
        .unwrap();

        assert_close(
            enh_val.t0_mtm,
            ref_val.t0_mtm,
            1e-12,
            1e-12,
            &format!("{label} t0_mtm"),
        );
        assert_close(
            enh_val.cva,
            ref_val.cva,
            1e-12,
            1e-12,
            &format!("{label} cva"),
        );
        assert_close(
            enh_val.dva,
            ref_val.dva,
            1e-12,
            1e-12,
            &format!("{label} dva"),
        );
        assert_close(
            enh_val.fca,
            ref_val.fca,
            1e-12,
            1e-12,
            &format!("{label} fca"),
        );
        assert_close(
            enh_val.fba,
            ref_val.fba,
            1e-12,
            1e-12,
            &format!("{label} fba"),
        );
        assert_close(
            enh_val.mva,
            ref_val.mva,
            1e-12,
            1e-12,
            &format!("{label} mva"),
        );
        assert_close(enh_val.colva, 0.0, 1e-14, 1e-14, &format!("{label} colva"));
        assert_close(enh_val.kva, 0.0, 1e-14, 1e-14, &format!("{label} kva"));
        assert_close(
            enh_val.total_xva,
            ref_val.total_xva,
            1e-12,
            1e-12,
            &format!("{label} total_xva"),
        );

        let ref_simd = try_compute_cg_xva_simd_aad_greeks_with_extensions(
            &cfg,
            &market,
            &ext_zero_vol,
            &trades,
            &exposure_times,
            None,
        )
        .unwrap();
        let enh_simd = try_compute_cg_xva_enhanced_simd_aad_greeks(
            &cfg,
            &market,
            &ext_zero_vol,
            &opt_wwr,
            &trades,
            &exposure_times,
            None,
        )
        .unwrap();
        for c in 0..market.zero_curves.len() {
            for j in 0..market.zero_curves[c].zero_rates.len() {
                assert_close(
                    enh_simd.total_xva_gradients.ext.base.d_zero_rates[c][j],
                    ref_simd.total_xva_gradients.base.d_zero_rates[c][j],
                    1e-12,
                    1e-10,
                    &format!("{label} zero_vol dz[{c}][{j}]"),
                );
            }
            assert_close(
                enh_simd.total_xva_gradients.ext.base.d_ir_vols[c],
                ref_simd.total_xva_gradients.base.d_ir_vols[c],
                1e-12,
                1e-10,
                &format!("{label} zero_vol dir_vol[{c}]"),
            );
        }
        for j in 0..market.cpty_hazard.hazard_rates.len() {
            assert_close(
                enh_simd.cva_gradients.ext.base.d_cpty_hazard_rates[j],
                ref_simd.cva_gradients.base.d_cpty_hazard_rates[j],
                1e-12,
                1e-10,
                &format!("{label} zero_vol dh_cpty[{j}]"),
            );
        }
    }

    // 1B. Positive IR-credit correlation strictly increases payer-swap CVA (WWR)
    //     and negative correlation strictly reduces it (RWR).
    let payer_only = vec![usd_payer_swap(10_000_000.0, 0.0385)];
    let cfg_wwr = CgXvaConfig::default().with_paths(256).with_seed(2026_0902);
    let opt_cpty_wwr = CgXvaEnhancedOptions::default().with_wwr(CgXvaWwrSpec::counterparty_only(0));
    let val_rwr = try_evaluate_cg_xva_enhanced(
        &cfg_wwr,
        &market,
        &wwr_extensions(0.018, 0.012, -0.70, 0.0),
        &opt_cpty_wwr,
        &payer_only,
        &exposure_times,
    )
    .unwrap();
    let val_indep = try_evaluate_cg_xva_enhanced(
        &cfg_wwr,
        &market,
        &wwr_extensions(0.018, 0.012, 0.0, 0.0),
        &opt_cpty_wwr,
        &payer_only,
        &exposure_times,
    )
    .unwrap();
    let val_wwr = try_evaluate_cg_xva_enhanced(
        &cfg_wwr,
        &market,
        &wwr_extensions(0.018, 0.012, 0.70, 0.0),
        &opt_cpty_wwr,
        &payer_only,
        &exposure_times,
    )
    .unwrap();
    assert!(
        val_wwr.cva > val_indep.cva && val_indep.cva > val_rwr.cva,
        "expected WWR > indep > RWR CVA: wwr={}, indep={}, rwr={}",
        val_wwr.cva,
        val_indep.cva,
        val_rwr.cva
    );

    // 1C. 8-lane SIMD AAD gradients (credit vols, IR-credit correlation, zero rates, hazards)
    //     vs central FD (< 1e-6) with zero leaked SimdTapeScope ops!
    let cfg_fd = CgXvaConfig::default().with_paths(19).with_seed(2026_0903);
    let ext_wwr = wwr_extensions(0.016, 0.011, 0.55, -0.35);
    let guard = SimdTapeScope::guard();
    let seed_x = SimdTapeScope::input_splat(2.0);
    let _seed_y = seed_x * seed_x;
    let ops_before = SimdTapeScope::with_active(|t| t.len());
    let rep = try_compute_cg_xva_enhanced_simd_aad_greeks(
        &cfg_fd,
        &market,
        &ext_wwr,
        &opt_wwr,
        &trades,
        &exposure_times,
        None,
    )
    .unwrap();
    assert_eq!(
        SimdTapeScope::with_active(|t| t.len()),
        ops_before,
        "outer SimdTapeScope must have zero leaked ops"
    );
    drop(guard);

    assert!(
        rep.cva_gradients.d_correlation[0][3] > 0.0,
        "payer-heavy book d(CVA)/d(rho_ir0_cr_cpty) should be positive, got {}",
        rep.cva_gradients.d_correlation[0][3]
    );

    let h = 1e-6;
    // Credit vol FD (cpty & own)
    for cr_i in 0..2 {
        let (mut e_up, mut e_dn) = (ext_wwr.clone(), ext_wwr.clone());
        e_up.credit_factors[cr_i].vol += h;
        e_dn.credit_factors[cr_i].vol -= h;
        let v_up = try_evaluate_cg_xva_enhanced(
            &cfg_fd,
            &market,
            &e_up,
            &opt_wwr,
            &trades,
            &exposure_times,
        )
        .unwrap();
        let v_dn = try_evaluate_cg_xva_enhanced(
            &cfg_fd,
            &market,
            &e_dn,
            &opt_wwr,
            &trades,
            &exposure_times,
        )
        .unwrap();
        assert_close(
            rep.cva_gradients.ext.d_cr_vols[cr_i],
            (v_up.cva - v_dn.cva) / (2.0 * h),
            1e-6,
            1e-4,
            &format!("WWR FD d(CVA)/d(cr_vol[{cr_i}])"),
        );
        assert_close(
            rep.total_xva_gradients.ext.d_cr_vols[cr_i],
            (v_up.total_xva - v_dn.total_xva) / (2.0 * h),
            1e-6,
            1e-4,
            &format!("WWR FD d(Tot)/d(cr_vol[{cr_i}])"),
        );
    }
    // Correlation FD: (ir0, cr_cpty) = (0, 3) and (ir0, cr_own) = (0, 4) and (fx0, cr_cpty) = (2, 3)
    for &(i, j) in &[(0, 3), (0, 4), (2, 3)] {
        let (mut e_up, mut e_dn) = (ext_wwr.clone(), ext_wwr.clone());
        let cu = e_up.full_correlation.as_mut().unwrap();
        cu[i][j] += h;
        cu[j][i] += h;
        let cd = e_dn.full_correlation.as_mut().unwrap();
        cd[i][j] -= h;
        cd[j][i] -= h;
        let v_up = try_evaluate_cg_xva_enhanced(
            &cfg_fd,
            &market,
            &e_up,
            &opt_wwr,
            &trades,
            &exposure_times,
        )
        .unwrap();
        let v_dn = try_evaluate_cg_xva_enhanced(
            &cfg_fd,
            &market,
            &e_dn,
            &opt_wwr,
            &trades,
            &exposure_times,
        )
        .unwrap();
        assert_close(
            rep.cva_gradients.d_correlation[i][j],
            (v_up.cva - v_dn.cva) / (2.0 * h),
            1e-6,
            1e-4,
            &format!("WWR FD d(CVA)/d(corr[{i},{j}])"),
        );
        assert_close(
            rep.total_xva_gradients.d_correlation[i][j],
            (v_up.total_xva - v_dn.total_xva) / (2.0 * h),
            1e-6,
            1e-4,
            &format!("WWR FD d(Tot)/d(corr[{i},{j}])"),
        );
    }
    // Zero rate & cpty hazard FD
    {
        let (mut m_up, mut m_dn) = (market.clone(), market.clone());
        m_up.zero_curves[0].zero_rates[2] += h;
        m_dn.zero_curves[0].zero_rates[2] -= h;
        let v_up = try_evaluate_cg_xva_enhanced(
            &cfg_fd,
            &m_up,
            &ext_wwr,
            &opt_wwr,
            &trades,
            &exposure_times,
        )
        .unwrap();
        let v_dn = try_evaluate_cg_xva_enhanced(
            &cfg_fd,
            &m_dn,
            &ext_wwr,
            &opt_wwr,
            &trades,
            &exposure_times,
        )
        .unwrap();
        assert_close(
            rep.total_xva_gradients.ext.base.d_zero_rates[0][2],
            (v_up.total_xva - v_dn.total_xva) / (2.0 * h),
            1e-6,
            1e-3,
            "WWR FD d(Tot)/d(z0[2])",
        );
    }
    {
        let (mut m_up, mut m_dn) = (market.clone(), market.clone());
        m_up.cpty_hazard.hazard_rates[1] += h;
        m_dn.cpty_hazard.hazard_rates[1] -= h;
        let v_up = try_evaluate_cg_xva_enhanced(
            &cfg_fd,
            &m_up,
            &ext_wwr,
            &opt_wwr,
            &trades,
            &exposure_times,
        )
        .unwrap();
        let v_dn = try_evaluate_cg_xva_enhanced(
            &cfg_fd,
            &m_dn,
            &ext_wwr,
            &opt_wwr,
            &trades,
            &exposure_times,
        )
        .unwrap();
        assert_close(
            rep.cva_gradients.ext.base.d_cpty_hazard_rates[1],
            (v_up.cva - v_dn.cva) / (2.0 * h),
            1e-6,
            1e-3,
            "WWR FD d(CVA)/d(h_cpty[1])",
        );
    }
}

// ---------------------------------------------------------------------------
// Test 2: MPoR-CSA & ColVA (Zero-Lag Cashflow Gap, MPoR Lag Monotonicity,
//         ColVA Sign & Exact Spread Identity, Smooth MTA AAD vs Dual & FD)
// ---------------------------------------------------------------------------

#[test]
fn test2_mpor_csa_cashflow_gap_lag_colva_identity_and_smooth_aad() {
    let market = usd_eur_market();
    let ext = CgXvaMarketExtensions::default();
    let exposure_times = vec![0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0];
    let cfg = CgXvaConfig::default().with_paths(32).with_seed(2026_0910);

    // Swap pays at t = 1.0, 2.0, 3.0, 4.0 (indices 1, 3, 5, 7 in exposure_times).
    let itm_payer = vec![usd_payer_swap(10_000_000.0, 0.025)];
    let otm_payer = vec![usd_payer_swap(10_000_000.0, 0.055)];

    // 2A. Zero lag/threshold/MTA without cashflow gap => identically zero residual exposure & CVA/DVA/FCA/FBA.
    let csa_no_gap = CgXvaCsaSpec::zero_threshold(0)
        .with_mpor_cashflow_gap(false)
        .with_csa_spread(0.0025);
    let opt_no_gap = CgXvaEnhancedOptions::default().with_csa(csa_no_gap);
    let val_no_gap = try_evaluate_cg_xva_enhanced(
        &cfg,
        &market,
        &ext,
        &opt_no_gap,
        &itm_payer,
        &exposure_times,
    )
    .unwrap();
    for (m, (&epe, &ene)) in val_no_gap
        .discounted_epe
        .iter()
        .zip(&val_no_gap.discounted_ene)
        .enumerate()
    {
        assert_close(epe, 0.0, 1e-14, 1e-14, &format!("zero_csa no_gap epe[{m}]"));
        assert_close(ene, 0.0, 1e-14, 1e-14, &format!("zero_csa no_gap ene[{m}]"));
    }
    assert_close(val_no_gap.cva, 0.0, 1e-14, 1e-14, "zero_csa no_gap cva");
    assert_close(val_no_gap.dva, 0.0, 1e-14, 1e-14, "zero_csa no_gap dva");
    assert_close(val_no_gap.fca, 0.0, 1e-14, 1e-14, "zero_csa no_gap fca");
    assert_close(val_no_gap.fba, 0.0, 1e-14, 1e-14, "zero_csa no_gap fba");

    // 2B. Zero lag/threshold/MTA WITH cashflow gap => exposure is ONLY unpaid cashflows on payment dates!
    let csa_gap = CgXvaCsaSpec::zero_threshold(0)
        .with_mpor_cashflow_gap(true)
        .with_csa_spread(0.0025);
    let val_gap = try_evaluate_cg_xva_enhanced(
        &cfg,
        &market,
        &ext,
        &CgXvaEnhancedOptions::default().with_csa(csa_gap),
        &itm_payer,
        &exposure_times,
    )
    .unwrap();
    for (m, &t_m) in exposure_times.iter().enumerate() {
        let is_pay = [1.0, 2.0, 3.0, 4.0]
            .iter()
            .any(|&tp| (t_m - tp).abs() < 1e-12);
        if is_pay {
            assert!(
                val_gap.discounted_epe[m] > 1_000.0,
                "payment date t={t_m} should carry positive unpaid cashflow EPE, got {}",
                val_gap.discounted_epe[m]
            );
        } else {
            assert_close(
                val_gap.discounted_epe[m],
                0.0,
                1e-12,
                1e-12,
                &format!("non-payment date t={t_m} zero_lag EPE"),
            );
            assert_close(
                val_gap.discounted_ene[m],
                0.0,
                1e-12,
                1e-12,
                &format!("non-payment date t={t_m} zero_lag ENE"),
            );
        }
    }
    assert!(
        val_gap.cva > 0.0,
        "unpaid cashflow gap produces positive CVA"
    );

    // 2C. Nonzero MPoR lag strictly increases residual EPE & CVA.
    let val_lag1 = try_evaluate_cg_xva_enhanced(
        &cfg,
        &market,
        &ext,
        &CgXvaEnhancedOptions::default().with_csa(CgXvaCsaSpec::zero_threshold(1)),
        &itm_payer,
        &exposure_times,
    )
    .unwrap();
    let val_lag2 = try_evaluate_cg_xva_enhanced(
        &cfg,
        &market,
        &ext,
        &CgXvaEnhancedOptions::default().with_csa(CgXvaCsaSpec::zero_threshold(2)),
        &itm_payer,
        &exposure_times,
    )
    .unwrap();
    let sum_epe = |v: &CgXvaEnhancedValuation<f64>| v.discounted_epe.iter().sum::<f64>();
    assert!(
        sum_epe(&val_lag2) > sum_epe(&val_lag1) && sum_epe(&val_lag1) > sum_epe(&val_no_gap),
        "MPoR lag should increase residual EPE: lag2={}, lag1={}, lag0={}",
        sum_epe(&val_lag2),
        sum_epe(&val_lag1),
        sum_epe(&val_no_gap)
    );
    assert!(
        val_lag2.cva > val_lag1.cva && val_lag1.cva > val_no_gap.cva,
        "MPoR lag should increase CVA: lag2={}, lag1={}, lag0={}",
        val_lag2.cva,
        val_lag1.cva,
        val_no_gap.cva
    );

    // 2D. ColVA sign (positive when holding collateral, negative when posting) & exact d(ColVA)/d(csa_spread) identity.
    let spread = 0.0025;
    let rep_itm = try_compute_cg_xva_enhanced_simd_aad_greeks(
        &cfg,
        &market,
        &ext,
        &opt_no_gap,
        &itm_payer,
        &exposure_times,
        None,
    )
    .unwrap();
    let rep_otm = try_compute_cg_xva_enhanced_simd_aad_greeks(
        &cfg,
        &market,
        &ext,
        &opt_no_gap,
        &otm_payer,
        &exposure_times,
        None,
    )
    .unwrap();
    assert!(
        rep_itm.valuation.colva > 0.0,
        "ITM held collateral => positive ColVA"
    );
    assert!(
        rep_otm.valuation.colva < 0.0,
        "OTM posted collateral => negative ColVA"
    );
    assert_close(
        rep_itm.total_xva_gradients.csa.d_csa_spread,
        rep_itm.valuation.colva / spread,
        1e-12,
        1e-10,
        "exact ITM d(ColVA)/d(csa_spread) == ColVA/s",
    );
    assert_close(
        rep_otm.total_xva_gradients.csa.d_csa_spread,
        rep_otm.valuation.colva / spread,
        1e-12,
        1e-10,
        "exact OTM d(ColVA)/d(csa_spread) == ColVA/s",
    );

    // 2E. Asymmetric MPoR-CSA with smooth C^2 MTA gate: 8-lane SIMD AAD vs Dual<6> (< 1e-11) & central FD (< 1e-6).
    let asym_csa = CgXvaCsaSpec::zero_threshold(1)
        .with_thresholds(80_000.0, 50_000.0)
        .with_mtas(30_000.0, 20_000.0)
        .with_independent_amount(15_000.0)
        .with_csa_spread(0.003)
        .with_mta_smooth_eps(25_000.0)
        .with_mpor_cashflow_gap(true);
    let trades_csa = vec![
        usd_payer_swap(10_000_000.0, 0.037),
        eur_receiver_swap(4_000_000.0, 0.025),
    ];
    let cfg_csa = CgXvaConfig::default().with_paths(21).with_seed(2026_0911);
    let opt_asym = CgXvaEnhancedOptions::default().with_csa(asym_csa.clone());
    let rep_asym = try_compute_cg_xva_enhanced_simd_aad_greeks(
        &cfg_csa,
        &market,
        &ext,
        &opt_asym,
        &trades_csa,
        &exposure_times,
        None,
    )
    .unwrap();

    // Forward Dual<6> wrt all 6 CSA parameters simultaneously!
    let mut csa_d = lift_csa::<6>(&asym_csa);
    csa_d.threshold_call = Dual::variable(asym_csa.threshold_call, 0);
    csa_d.threshold_post = Dual::variable(asym_csa.threshold_post, 1);
    csa_d.mta_call = Dual::variable(asym_csa.mta_call, 2);
    csa_d.mta_post = Dual::variable(asym_csa.mta_post, 3);
    csa_d.independent_amount = Dual::variable(asym_csa.independent_amount, 4);
    csa_d.csa_spread = Dual::variable(asym_csa.csa_spread, 5);
    let val_d = try_evaluate_cg_xva_enhanced(
        &cfg_csa,
        &lift_market::<6>(&market),
        &lift_ext::<6>(&ext),
        &CgXvaEnhancedOptions::default().with_csa(csa_d),
        &trades_csa,
        &exposure_times,
    )
    .unwrap();
    let dual_cva_csa = CgXvaCsaGradients {
        d_threshold_call: val_d.cva.d[0],
        d_threshold_post: val_d.cva.d[1],
        d_mta_call: val_d.cva.d[2],
        d_mta_post: val_d.cva.d[3],
        d_independent_amount: val_d.cva.d[4],
        d_csa_spread: val_d.cva.d[5],
    };
    let dual_tot_csa = CgXvaCsaGradients {
        d_threshold_call: val_d.total_xva.d[0],
        d_threshold_post: val_d.total_xva.d[1],
        d_mta_call: val_d.total_xva.d[2],
        d_mta_post: val_d.total_xva.d[3],
        d_independent_amount: val_d.total_xva.d[4],
        d_csa_spread: val_d.total_xva.d[5],
    };
    assert_csa_grads_close(
        &rep_asym.cva_gradients.csa,
        &dual_cva_csa,
        1e-11,
        1e-11,
        "CSA Dual6 CVA",
    );
    assert_csa_grads_close(
        &rep_asym.total_xva_gradients.csa,
        &dual_tot_csa,
        1e-11,
        1e-11,
        "CSA Dual6 Tot",
    );

    // Exact Dual<1> check + central FD on zero rate, smooth MTA call, and independent amount
    let mut m_dz = lift_market::<1>(&market);
    m_dz.zero_curves[0].zero_rates[1] = Dual::variable(market.zero_curves[0].zero_rates[1], 0);
    let v_dz = try_evaluate_cg_xva_enhanced(
        &cfg_csa,
        &m_dz,
        &lift_ext::<1>(&ext),
        &CgXvaEnhancedOptions::default().with_csa(lift_csa::<1>(&asym_csa)),
        &trades_csa,
        &exposure_times,
    )
    .unwrap();
    assert_close(
        rep_asym.cva_gradients.ext.base.d_zero_rates[0][1],
        v_dz.cva.d[0],
        1e-11,
        1e-10,
        "Asym CSA Dual1 d(CVA)/d(z0[1])",
    );
    assert_close(
        rep_asym.total_xva_gradients.ext.base.d_zero_rates[0][1],
        v_dz.total_xva.d[0],
        1e-11,
        1e-10,
        "Asym CSA Dual1 d(Tot)/d(z0[1])",
    );

    let h_r = 1e-7;
    let (mut m_up, mut m_dn) = (market.clone(), market.clone());
    m_up.zero_curves[0].zero_rates[1] += h_r;
    m_dn.zero_curves[0].zero_rates[1] -= h_r;
    let v_up = try_evaluate_cg_xva_enhanced(
        &cfg_csa,
        &m_up,
        &ext,
        &opt_asym,
        &trades_csa,
        &exposure_times,
    )
    .unwrap();
    let v_dn = try_evaluate_cg_xva_enhanced(
        &cfg_csa,
        &m_dn,
        &ext,
        &opt_asym,
        &trades_csa,
        &exposure_times,
    )
    .unwrap();
    assert_close(
        rep_asym.cva_gradients.ext.base.d_zero_rates[0][1],
        (v_up.cva - v_dn.cva) / (2.0 * h_r),
        1e-6,
        1e-3,
        "Asym CSA FD d(CVA)/d(z0[1])",
    );
    assert_close(
        rep_asym.total_xva_gradients.ext.base.d_zero_rates[0][1],
        (v_up.total_xva - v_dn.total_xva) / (2.0 * h_r),
        1e-6,
        1e-3,
        "Asym CSA FD d(Tot)/d(z0[1])",
    );

    let h_c = 1.0;
    let mut c_up = asym_csa.clone();
    let mut c_dn = asym_csa.clone();
    c_up.mta_call += h_c;
    c_dn.mta_call -= h_c;
    let vc_up = try_evaluate_cg_xva_enhanced(
        &cfg_csa,
        &market,
        &ext,
        &CgXvaEnhancedOptions::default().with_csa(c_up),
        &trades_csa,
        &exposure_times,
    )
    .unwrap();
    let vc_dn = try_evaluate_cg_xva_enhanced(
        &cfg_csa,
        &market,
        &ext,
        &CgXvaEnhancedOptions::default().with_csa(c_dn),
        &trades_csa,
        &exposure_times,
    )
    .unwrap();
    assert_close(
        rep_asym.total_xva_gradients.csa.d_mta_call,
        (vc_up.total_xva - vc_dn.total_xva) / (2.0 * h_c),
        1e-6,
        1e-6,
        "Asym CSA FD d(Tot)/d(mta_call)",
    );
}

// ---------------------------------------------------------------------------
// Test 3: Pathwise SA-CCR KVA & Single-Pass Pykhtin–Rosen Euler Conservation (< 1e-11)
// ---------------------------------------------------------------------------

#[test]
fn test3_saccr_kva_and_pykhtin_rosen_euler_exact_conservation() {
    let market = usd_eur_market();
    let ext = wwr_extensions(0.015, 0.010, 0.45, -0.25);
    let trades = multiccy_portfolio_with_bermudan();
    let exposure_times = vec![0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5];

    let csa = CgXvaCsaSpec::zero_threshold(1)
        .with_thresholds(100_000.0, 75_000.0)
        .with_mtas(25_000.0, 20_000.0)
        .with_independent_amount(10_000.0)
        .with_csa_spread(0.002)
        .with_mta_smooth_eps(15_000.0);
    let kva = CgXvaKvaSpec::new(0.10, 0.08, 0.50, 0.25)
        .with_alpha(1.4)
        .with_capital_funding_spread(0.005);
    let opt = CgXvaEnhancedOptions::default()
        .with_csa(csa)
        .with_wwr(CgXvaWwrSpec::bilateral(0, 1))
        .with_kva(kva.clone())
        .with_euler_allocation(true);

    // Check exact Pykhtin–Rosen conservation in BOTH UnconditionalGaussian & ConditionalRegression DIM modes,
    // and across BOTH generic valuation and 8-lane SIMD AAD entry points.
    for &(dim_mode, label) in &[
        (MvaDimMode::UnconditionalGaussian, "uncond"),
        (
            MvaDimMode::ConditionalRegression {
                regression_degree: 2,
                basis_kind: CamAmcBasisKind::Chebyshev,
                ridge_lambda: 1e-6,
            },
            "cond_reg",
        ),
    ] {
        let cfg = CgXvaConfig::default()
            .with_paths(29)
            .with_seed(2026_0920)
            .with_dim_mode(dim_mode);
        let engine = CgXvaEngine::new(cfg.clone());
        let val = engine
            .try_evaluate_cg_xva_enhanced(&market, &ext, &opt, &trades, &exposure_times)
            .unwrap();
        let rep = engine
            .try_compute_cg_xva_enhanced_simd_aad_greeks(
                &market,
                &ext,
                &opt,
                &trades,
                &exposure_times,
                None,
            )
            .unwrap();

        assert_eq!(val.trade_allocations.len(), trades.len());
        assert!(val.kva > 0.0, "{label}: expected positive KVA");
        assert!(val.cva > 0.0, "{label}: expected positive CVA");
        assert!(val.mva > 0.0, "{label}: expected positive MVA");
        assert_euler_conservation(&val, 1e-11, &format!("{label} generic"));
        assert_euler_conservation(&rep.valuation, 1e-11, &format!("{label} simd"));

        // Exact KVA algebraic identities
        assert_close(
            rep.total_xva_gradients.kva.d_hurdle_rate,
            -rep.total_xva_gradients.kva.d_capital_funding_spread,
            1e-12,
            1e-12,
            &format!("{label} dKVA/dhurdle == -dKVA/dcap_spread"),
        );
        assert_close(
            rep.total_xva_gradients.kva.d_ccr_risk_weight,
            rep.total_xva_gradients.kva.d_cva_risk_weight,
            1e-12,
            1e-12,
            &format!("{label} dKVA/dccr_rw == dKVA/dcva_rw"),
        );
        assert_close(
            rep.total_xva_gradients.kva.d_capital_ratio,
            rep.valuation.kva / kva.capital_ratio,
            1e-12,
            1e-10,
            &format!("{label} dKVA/dcap_ratio == KVA/c_K"),
        );
    }

    // Verify KVA + market gradients against Dual<5> (< 1e-11) and central FD (< 1e-6) on smooth analytical book.
    let analyt_trades = trades[..5].to_vec();
    let cfg_fd = CgXvaConfig::default().with_paths(19).with_seed(2026_0921);
    let rep_fd = try_compute_cg_xva_enhanced_simd_aad_greeks(
        &cfg_fd,
        &market,
        &ext,
        &opt,
        &analyt_trades,
        &exposure_times,
        None,
    )
    .unwrap();
    let mut kva_d = lift_kva::<5>(&kva);
    kva_d.hurdle_rate = Dual::variable(kva.hurdle_rate, 0);
    kva_d.capital_ratio = Dual::variable(kva.capital_ratio, 1);
    kva_d.ccr_risk_weight = Dual::variable(kva.ccr_risk_weight, 2);
    kva_d.cva_risk_weight = Dual::variable(kva.cva_risk_weight, 3);
    kva_d.capital_funding_spread = Dual::variable(kva.capital_funding_spread, 4);
    let opt_d = CgXvaEnhancedOptions::default()
        .with_csa(lift_csa::<5>(opt.csa.as_ref().unwrap()))
        .with_wwr(opt.wwr)
        .with_kva(kva_d);
    let val_d = try_evaluate_cg_xva_enhanced(
        &cfg_fd,
        &lift_market::<5>(&market),
        &lift_ext::<5>(&ext),
        &opt_d,
        &analyt_trades,
        &exposure_times,
    )
    .unwrap();
    let kva_dual_g = CgXvaKvaGradients {
        d_hurdle_rate: val_d.total_xva.d[0],
        d_capital_ratio: val_d.total_xva.d[1],
        d_ccr_risk_weight: val_d.total_xva.d[2],
        d_cva_risk_weight: val_d.total_xva.d[3],
        d_capital_funding_spread: val_d.total_xva.d[4],
    };
    assert_kva_grads_close(
        &rep_fd.total_xva_gradients.kva,
        &kva_dual_g,
        1e-11,
        1e-11,
        "KVA Dual5",
    );

    let mut m_fx = lift_market::<1>(&market);
    m_fx.fx_spots[0] = Dual::variable(market.fx_spots[0], 0);
    let v_fx = try_evaluate_cg_xva_enhanced(
        &cfg_fd,
        &m_fx,
        &lift_ext::<1>(&ext),
        &CgXvaEnhancedOptions::default()
            .with_csa(lift_csa::<1>(opt.csa.as_ref().unwrap()))
            .with_wwr(opt.wwr)
            .with_kva(lift_kva::<1>(&kva)),
        &analyt_trades,
        &exposure_times,
    )
    .unwrap();
    assert_close(
        rep_fd.total_xva_gradients.ext.base.d_fx_spots[0],
        v_fx.total_xva.d[0],
        1e-11,
        1e-9,
        "CSA+WWR+KVA Dual1 d(Tot)/d(fx0)",
    );

    let h = 1e-6;
    let (mut m_up, mut m_dn) = (market.clone(), market.clone());
    m_up.fx_spots[0] += h;
    m_dn.fx_spots[0] -= h;
    let v_up =
        try_evaluate_cg_xva_enhanced(&cfg_fd, &m_up, &ext, &opt, &analyt_trades, &exposure_times)
            .unwrap();
    let v_dn =
        try_evaluate_cg_xva_enhanced(&cfg_fd, &m_dn, &ext, &opt, &analyt_trades, &exposure_times)
            .unwrap();
    assert_close(
        rep_fd.total_xva_gradients.ext.base.d_fx_spots[0],
        (v_up.total_xva - v_dn.total_xva) / (2.0 * h),
        1e-6,
        1e-3,
        "CSA+WWR+KVA FD d(Tot)/d(fx0)",
    );
}

#[test]
fn cached_and_fresh_exposure_means_agree_when_the_path_sum_overflows() {
    let cfg = CgXvaConfig::default().with_paths(16).with_mpor_years(0.);
    let mut market = usd_eur_market();
    market.zero_curves[0].zero_rates.fill(1.);
    let ext = CgXvaMarketExtensions::default();
    let opt = CgXvaEnhancedOptions::default();
    let half = usd_payer_swap(5e307, 0.);
    let pair = [half.clone(), half.clone()];
    let cache = CgXvaBaseNettingCache::try_build(
        &cfg,
        &market,
        &ext,
        &opt,
        std::slice::from_ref(&half),
        &[0.],
    )
    .unwrap();
    let combined = cache
        .try_evaluate_incremental_xva(&[half], None)
        .unwrap()
        .combined;
    let fresh = try_evaluate_cg_xva_enhanced(&cfg, &market, &ext, &opt, &pair, &[0.]).unwrap();
    assert_eq!(combined, fresh);
    assert_close(
        fresh.discounted_epe[0],
        1e308 * (1. - (-4_f64).exp()),
        1e-14,
        0.,
        "EPE",
    );
    let euler = opt.clone().with_euler_allocation(true);
    let allocated =
        try_evaluate_cg_xva_enhanced(&cfg, &market, &ext, &euler, &pair, &[0.]).unwrap();
    assert_eq!(allocated.trade_allocations.len(), 2);
    for a in allocated.trade_allocations {
        assert_close(
            a.allocated_epe[0],
            fresh.t0_mtm * 0.5,
            1e-14,
            0.,
            "allocated EPE",
        );
    }
    let csa = opt.with_csa(CgXvaCsaSpec::zero_threshold(0));
    let collateralized =
        try_evaluate_cg_xva_enhanced(&cfg, &market, &ext, &csa, &pair, &[0.]).unwrap();
    assert_close(
        collateralized.expected_collateral[0],
        fresh.t0_mtm,
        1e-14,
        0.,
        "expected collateral",
    );
}

#[test]
fn euler_mva_scales_with_the_trade_on_both_dim_estimators() {
    let mut market = usd_eur_market();
    market.ir_vols[0] = 0.06;
    let opt = CgXvaEnhancedOptions::default().with_euler_allocation(true);
    for mode in [
        MvaDimMode::UnconditionalGaussian,
        MvaDimMode::conditional_regression(),
    ] {
        let cfg = CgXvaConfig::default()
            .with_paths(257)
            .with_seed(42)
            .with_dim_mode(mode);
        let value = |n| {
            try_evaluate_cg_xva_enhanced(
                &cfg,
                &market,
                &Default::default(),
                &opt,
                &[usd_payer_swap(n, 0.035)],
                &[0.25, 0.5, 1.],
            )
            .unwrap()
        };
        let base = value(1.).mva;
        for n in [1e-180, 1e308] {
            let v = value(n);
            assert_close(v.mva / n, base, 1e-11, 0., "MVA");
            assert_close(
                v.trade_allocations[0].mva / n,
                base,
                1e-11,
                0.,
                "single-trade Euler MVA",
            );
        }
    }
}

#[test]
fn cached_resets_must_share_a_canonical_simulation_date() {
    let cfg = CgXvaConfig::default().with_paths(17).with_seed(42);
    let market = usd_eur_market();
    let ext = CgXvaMarketExtensions::default();
    let opt = CgXvaEnhancedOptions::default();
    let times = [0.5, 1., 1.5, 2., 2.5];
    // A base reset and deal reset may each match the exposure date
    // while needing separate steps when both are in the same grid.
    for (base_reset, reset, changes_grid) in [
        (0., 0.5, false),
        (0., 0.5 + 5e-14, false),
        (0., 0.5 + 5e-12, true),
        (0.5 - 1.25e-12, 0.5 + 1.25e-12, true),
        (0.5 + 1.25e-12, 0.5 - 1.25e-12, true),
    ] {
        let mut base = usd_payer_swap(1e6, 0.035);
        if let CgXvaTradeSpec::VanillaSwap(s) = &mut base {
            s.start_time = base_reset;
        }
        let cache = |extra: &[f64]| {
            CgXvaBaseNettingCache::try_build_with_extra_sim_times(
                &cfg,
                &market,
                &ext,
                &opt,
                std::slice::from_ref(&base),
                &times,
                extra,
            )
            .unwrap()
        };
        let initial = cache(&[]);
        let deal = CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
            ccy_idx: 0,
            notional: 1e6,
            fixed_rate: 0.035,
            start_time: reset,
            payment_times: vec![1., 2., 3.],
            accruals: vec![0.5, 1., 1.],
            is_payer: true,
        });
        let deal_slice = std::slice::from_ref(&deal);
        let rebuilt;
        let active = if changes_grid {
            assert!(matches!(
                initial.try_evaluate_incremental_xva(deal_slice, None),
                Err(CamAmcCubeError::InvalidConfiguration(_))
            ));
            assert!(matches!(
                initial.try_compute_incremental_xva_simd_aad(deal_slice, None, None),
                Err(CamAmcCubeError::InvalidConfiguration(_))
            ));
            rebuilt = cache(&[reset]);
            &rebuilt
        } else {
            &initial
        };
        let report = active
            .try_compute_incremental_xva_simd_aad(deal_slice, None, None)
            .unwrap();
        let fresh = try_compute_cg_xva_enhanced_simd_aad_greeks(
            &cfg,
            &market,
            &ext,
            &opt,
            &[base.clone(), deal.clone()],
            &times,
            None,
        )
        .unwrap();
        assert_eq!(report.incremental.combined, fresh.valuation);
        assert_eq!(
            active
                .try_evaluate_incremental_xva(&[deal], None)
                .unwrap()
                .combined,
            fresh.valuation
        );
        assert_close(
            report.delta_total_xva_gradients.ext.base.d_ir_vols[0]
                + active.base_total_xva_gradients().ext.base.d_ir_vols[0],
            fresh.total_xva_gradients.ext.base.d_ir_vols[0],
            1e-12,
            1e-9,
            "incremental vega",
        );
    }
}

// ---------------------------------------------------------------------------
// Test 4: CgXvaBaseNettingCache Pre-Deal Incremental Delta-XVA + 8-Lane SIMD AAD
//         + Par-Quote DV01 & Par-Swaption Vega Pullbacks + Zero Tape Leaks
// ---------------------------------------------------------------------------

#[test]
fn test4_base_netting_cache_incremental_xva_simd_aad_and_par_pullbacks() {
    let ref_date = Date::from_ymd(2025, 1, 2).unwrap();
    let usd_quotes = [0.0420, 0.0405, 0.0390, 0.0380];
    let eur_quotes = [0.0285, 0.0275, 0.0265, 0.0260];
    let sys = bootstrap_usd_eur_system(ref_date, &usd_quotes, &eur_quotes);
    let market = market_from_multicurve(ref_date, &sys);

    let pillars = LgmSwaptionPillar::coterminal_atm_strip(&[1.0, 2.0], 5.0, 0.5);
    let ext = wwr_extensions(0.015, 0.010, 0.45, -0.30)
        .with_ir_lgm_grids(vec![
            Some(CgXvaIrLgmGridSpec::new(
                vec![],
                vec![0.05],
                vec![1.0],
                vec![0.011, 0.013],
            )),
            None,
        ])
        .with_swaption_vega_par_specs(vec![CgXvaSwaptionVegaParCurrencySpec {
            ccy_idx: 0,
            pillars,
            vol_kind: SwaptionImpliedVolKind::Normal,
        }]);

    let csa = CgXvaCsaSpec::zero_threshold(1)
        .with_thresholds(75_000.0, 60_000.0)
        .with_mtas(20_000.0, 15_000.0)
        .with_independent_amount(10_000.0)
        .with_csa_spread(0.002)
        .with_mta_smooth_eps(20_000.0);
    let kva = CgXvaKvaSpec::new(0.10, 0.08, 0.50, 0.25).with_capital_funding_spread(0.004);
    let opt = CgXvaEnhancedOptions::default()
        .with_csa(csa)
        .with_wwr(CgXvaWwrSpec::bilateral(0, 1))
        .with_kva(kva);

    let exposure_times = vec![0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5];
    let base_trades = vec![
        usd_payer_swap(7_000_000.0, 0.037),
        eur_receiver_swap(3_500_000.0, 0.025),
        CgXvaTradeSpec::FxForward(CamFxForward::from_strike(1, 2_000_000.0, 1.11, 2.0, true)),
        CgXvaTradeSpec::BermudanSwaption(
            CamBermudanSwaption::new(
                0,
                4_000_000.0,
                0.038,
                vec![1.0, 2.0],
                vec![2.0, 3.0, 4.0],
                vec![1.0, 1.0, 1.0],
                true,
                BermudanSettlement::Physical,
            )
            .with_regression(CamAmcBasisKind::Chebyshev, 3, 1e-8),
        ),
    ];
    let deal_trades = vec![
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
        CgXvaTradeSpec::FxOption(CamFxOption::call(1, 1_500_000.0, 1.12, 2.0, true)),
    ];
    let mut combined_trades = base_trades.clone();
    combined_trades.extend(deal_trades.iter().cloned());

    let cfg = CgXvaConfig::default().with_paths(19).with_seed(2026_0930);
    let pb = Some(CgXvaParPullback::discount_factors(&sys.sensitivity));

    // Verify zero leaked ops on an active outer SimdTapeScope across cache build & incremental eval!
    let guard = SimdTapeScope::guard();
    let s0 = SimdTapeScope::input_splat(1.5);
    let _s1 = s0 + s0;
    let ops_before = SimdTapeScope::with_active(|t| t.len());

    let cache =
        CgXvaBaseNettingCache::try_build(&cfg, &market, &ext, &opt, &base_trades, &exposure_times)
            .unwrap();
    assert_eq!(cache.base_trade_count(), base_trades.len());
    assert_eq!(cache.n_paths(), 19);
    assert_eq!(cache.v_base().len(), exposure_times.len() * 19);
    assert_eq!(cache.cf_base().len(), exposure_times.len() * 19);
    assert_eq!(cache.n0().len(), exposure_times.len() * 19);
    assert_eq!(cache.s_c().len(), exposure_times.len() * 19);
    assert_eq!(cache.s_b().len(), exposure_times.len() * 19);
    assert_eq!(cache.c_base().len(), exposure_times.len() * 19);

    let inc_val = cache
        .try_evaluate_incremental_xva(&deal_trades, None)
        .unwrap();
    let inc_rep = cache
        .try_compute_incremental_xva_simd_aad(&deal_trades, None, pb)
        .unwrap();
    assert_eq!(
        SimdTapeScope::with_active(|t| t.len()),
        ops_before,
        "cache build + incremental SIMD AAD leaked ops"
    );

    let full_base = try_compute_cg_xva_enhanced_simd_aad_greeks(
        &cfg,
        &market,
        &ext,
        &opt,
        &base_trades,
        &exposure_times,
        pb,
    )
    .unwrap();
    let full_comb = try_compute_cg_xva_enhanced_simd_aad_greeks(
        &cfg,
        &market,
        &ext,
        &opt,
        &combined_trades,
        &exposure_times,
        pb,
    )
    .unwrap();

    // 4A. Exact incremental valuation parity (< 1e-12)
    assert_eq!(inc_rep.deal_trade_count, deal_trades.len());
    assert_eq!(inc_rep.base_trade_count, base_trades.len());
    assert_close(
        inc_val.delta_t0_mtm,
        full_comb.valuation.t0_mtm - full_base.valuation.t0_mtm,
        1e-12,
        1e-12,
        "inc delta_t0_mtm",
    );
    assert_close(
        inc_val.delta_cva,
        full_comb.valuation.cva - full_base.valuation.cva,
        1e-12,
        1e-12,
        "inc delta_cva",
    );
    assert_close(
        inc_val.delta_dva,
        full_comb.valuation.dva - full_base.valuation.dva,
        1e-12,
        1e-12,
        "inc delta_dva",
    );
    assert_close(
        inc_val.delta_fca,
        full_comb.valuation.fca - full_base.valuation.fca,
        1e-12,
        1e-12,
        "inc delta_fca",
    );
    assert_close(
        inc_val.delta_fba,
        full_comb.valuation.fba - full_base.valuation.fba,
        1e-12,
        1e-12,
        "inc delta_fba",
    );
    assert_close(
        inc_val.delta_colva,
        full_comb.valuation.colva - full_base.valuation.colva,
        1e-12,
        1e-12,
        "inc delta_colva",
    );
    assert_close(
        inc_val.delta_mva,
        full_comb.valuation.mva - full_base.valuation.mva,
        1e-12,
        1e-12,
        "inc delta_mva",
    );
    assert_close(
        inc_val.delta_kva,
        full_comb.valuation.kva - full_base.valuation.kva,
        1e-12,
        1e-12,
        "inc delta_kva",
    );
    assert_close(
        inc_val.delta_total_xva,
        full_comb.valuation.total_xva - full_base.valuation.total_xva,
        1e-12,
        1e-12,
        "inc delta_total_xva",
    );

    // 4B. Exact incremental 8-lane SIMD AAD gradients vs full(base + deal) - full(base) (< 1e-11)
    assert_enhanced_grads_diff_match(
        &inc_rep.delta_cva_gradients,
        &full_comb.cva_gradients,
        &full_base.cva_gradients,
        1e-11,
        1e-10,
        "inc delta_cva",
    );
    assert_enhanced_grads_diff_match(
        &inc_rep.delta_total_xva_gradients,
        &full_comb.total_xva_gradients,
        &full_base.total_xva_gradients,
        1e-11,
        1e-10,
        "inc delta_tot",
    );
    assert_enhanced_grads_diff_match(
        &inc_rep.delta_t0_mtm_gradients,
        &full_comb.t0_mtm_gradients,
        &full_base.t0_mtm_gradients,
        1e-11,
        1e-10,
        "inc delta_t0",
    );

    // Par-quote DV01 pullback parity
    let p_inc = inc_rep.par_quote_sensitivities.as_ref().unwrap();
    let p_comb = full_comb.par_quote_sensitivities.as_ref().unwrap();
    let p_base = full_base.par_quote_sensitivities.as_ref().unwrap();
    for q in 0..8 {
        assert_close(
            p_inc.d_total_xva_d_par_quotes[q],
            p_comb.d_total_xva_d_par_quotes[q] - p_base.d_total_xva_d_par_quotes[q],
            1e-11,
            1e-9,
            &format!("inc par_quote[{q}] tot"),
        );
        assert_close(
            p_inc.d_cva_d_par_quotes[q],
            p_comb.d_cva_d_par_quotes[q] - p_base.d_cva_d_par_quotes[q],
            1e-11,
            1e-9,
            &format!("inc par_quote[{q}] cva"),
        );
    }

    // Par-swaption vega parity
    let v_inc = inc_rep
        .par_swaption_vegas
        .as_ref()
        .unwrap()
        .currency(0)
        .unwrap();
    let v_comb = full_comb
        .par_swaption_vegas
        .as_ref()
        .unwrap()
        .currency(0)
        .unwrap();
    let v_base = full_base
        .par_swaption_vegas
        .as_ref()
        .unwrap()
        .currency(0)
        .unwrap();
    for k in 0..v_inc.total_xva_par_vega.len() {
        assert_close(
            v_inc.total_xva_par_vega[k],
            v_comb.total_xva_par_vega[k] - v_base.total_xva_par_vega[k],
            1e-11,
            1e-9,
            &format!("inc par_swaption_vega[{k}] tot"),
        );
    }

    // 4C. Central FD check on analytical base + deal (no Bermudan re-fit jitter) vs cached incremental SIMD AAD (< 1e-6)
    let analyt_base = base_trades[..3].to_vec();
    let analyt_comb = [analyt_base.clone(), deal_trades.clone()].concat();
    let cache_a =
        CgXvaBaseNettingCache::try_build(&cfg, &market, &ext, &opt, &analyt_base, &exposure_times)
            .unwrap();
    let inc_a = cache_a
        .try_compute_incremental_xva_simd_aad(&deal_trades, None, pb)
        .unwrap();
    let h = 1e-6;
    // Bump USD par quote 1 (re-bootstrapped MultiCurveSystem FD!)
    let (mut u_up, mut u_dn) = (usd_quotes, usd_quotes);
    u_up[1] += h;
    u_dn[1] -= h;
    let m_up = market_from_multicurve(
        ref_date,
        &bootstrap_usd_eur_system(ref_date, &u_up, &eur_quotes),
    );
    let m_dn = market_from_multicurve(
        ref_date,
        &bootstrap_usd_eur_system(ref_date, &u_dn, &eur_quotes),
    );
    let d_up = try_evaluate_cg_xva_enhanced(&cfg, &m_up, &ext, &opt, &analyt_comb, &exposure_times)
        .unwrap()
        .total_xva
        - try_evaluate_cg_xva_enhanced(&cfg, &m_up, &ext, &opt, &analyt_base, &exposure_times)
            .unwrap()
            .total_xva;
    let d_dn = try_evaluate_cg_xva_enhanced(&cfg, &m_dn, &ext, &opt, &analyt_comb, &exposure_times)
        .unwrap()
        .total_xva
        - try_evaluate_cg_xva_enhanced(&cfg, &m_dn, &ext, &opt, &analyt_base, &exposure_times)
            .unwrap()
            .total_xva;
    assert_close(
        inc_a
            .par_quote_sensitivities
            .as_ref()
            .unwrap()
            .d_total_xva_d_par_quotes[1],
        (d_up - d_dn) / (2.0 * h),
        1e-6,
        1e-2,
        "inc par_quote[1] re-bootstrapped central FD",
    );

    // Bump IR-credit correlation (0, 3) central FD
    let (mut e_up, mut e_dn) = (ext.clone(), ext.clone());
    let cu = e_up.full_correlation.as_mut().unwrap();
    cu[0][3] += h;
    cu[3][0] += h;
    let cd = e_dn.full_correlation.as_mut().unwrap();
    cd[0][3] -= h;
    cd[3][0] -= h;
    let dc_up =
        try_evaluate_cg_xva_enhanced(&cfg, &market, &e_up, &opt, &analyt_comb, &exposure_times)
            .unwrap()
            .total_xva
            - try_evaluate_cg_xva_enhanced(
                &cfg,
                &market,
                &e_up,
                &opt,
                &analyt_base,
                &exposure_times,
            )
            .unwrap()
            .total_xva;
    let dc_dn =
        try_evaluate_cg_xva_enhanced(&cfg, &market, &e_dn, &opt, &analyt_comb, &exposure_times)
            .unwrap()
            .total_xva
            - try_evaluate_cg_xva_enhanced(
                &cfg,
                &market,
                &e_dn,
                &opt,
                &analyt_base,
                &exposure_times,
            )
            .unwrap()
            .total_xva;
    assert_close(
        inc_a.delta_total_xva_gradients.d_correlation[0][3],
        (dc_up - dc_dn) / (2.0 * h),
        1e-6,
        1e-3,
        "inc d(DeltaTot)/d(corr[0,3]) central FD",
    );

    // Bump FX spot central FD (verifies cached incremental KVA auto-addon FX derivative too!)
    let (mut mf_up, mut mf_dn) = (market.clone(), market.clone());
    mf_up.fx_spots[0] += h;
    mf_dn.fx_spots[0] -= h;
    let df_up =
        try_evaluate_cg_xva_enhanced(&cfg, &mf_up, &ext, &opt, &analyt_comb, &exposure_times)
            .unwrap()
            .total_xva
            - try_evaluate_cg_xva_enhanced(&cfg, &mf_up, &ext, &opt, &analyt_base, &exposure_times)
                .unwrap()
                .total_xva;
    let df_dn =
        try_evaluate_cg_xva_enhanced(&cfg, &mf_dn, &ext, &opt, &analyt_comb, &exposure_times)
            .unwrap()
            .total_xva
            - try_evaluate_cg_xva_enhanced(&cfg, &mf_dn, &ext, &opt, &analyt_base, &exposure_times)
                .unwrap()
                .total_xva;
    assert_close(
        inc_a.delta_total_xva_gradients.ext.base.d_fx_spots[0],
        (df_up - df_dn) / (2.0 * h),
        1e-6,
        1e-3,
        "inc d(DeltaTot)/d(fx0) central FD",
    );

    // 4D. Failure contracts + zero leaked SimdTapeScope ops on error!
    let bad_time_deal = vec![CgXvaTradeSpec::FxForward(CamFxForward::from_strike(
        1,
        1_000_000.0,
        1.10,
        1.37,
        true,
    ))];
    assert!(matches!(
        cache.try_compute_incremental_xva_simd_aad(&bad_time_deal, None, None),
        Err(CamAmcCubeError::InvalidConfiguration(_))
    ));
    assert!(matches!(
        cache.try_compute_incremental_xva_simd_aad(
            &deal_trades,
            Some(&[CgXvaKvaTradeAddonSpec::from_trade(&deal_trades[0], &market)]),
            None,
        ),
        Err(CamAmcCubeError::InvalidConfiguration(_))
    ));
    assert_eq!(
        SimdTapeScope::with_active(|t| t.len()),
        ops_before,
        "error paths must roll back SimdTapeScope cleanly"
    );
    drop(guard);
}

// ---------------------------------------------------------------------------
// Test 5: KKT-IFT Portfolio Compression (DV01/FX Neutrality, Objective Reduction,
//         Dual & TapeVar IFT Sensitivities vs Central FD, TapeScope Rollback)
// ---------------------------------------------------------------------------

fn one_trade_compression<T: Real>(
    weight: T,
    gradient: T,
    curvature: f64,
) -> CgXvaCompressionKktSpec<T> {
    CgXvaCompressionKktSpec {
        baseline_xva: T::zero(),
        initial_weights: vec![weight],
        xva_gradient: vec![gradient],
        xva_hessian: vec![vec![T::from_f64(curvature)]],
        im_penalty_weight: T::zero(),
        im_covariance: vec![vec![T::zero()]],
        transaction_costs: vec![T::zero()],
        neutrality_matrix: vec![],
        neutrality_rhs: vec![],
        lower_bounds: vec![None],
        upper_bounds: vec![None],
    }
}

#[test]
fn compression_checks_post_trade_weights_and_rolls_back() {
    let v = Dual::<1>::variable(0., 0) * 1e308;
    assert!(matches!(
        try_optimize_cg_xva_compression_kkt(&one_trade_compression(v, -v, 1.)),
        Err(CamAmcCubeError::NonFiniteValue(_))
    ));
    let _guard = TapeScope::guard_with_hessian();
    let w = TapeScope::with_active(|t| t.input(1e308));
    let spec = one_trade_compression(w, TapeVar::from_f64(-1.), 1.2e-308);
    TapeScope::set_mark();
    let state = || TapeScope::with_active(|t| (t.len(), t.mark()));
    let before = state();
    assert!(matches!(
        try_optimize_cg_xva_compression_kkt(&spec),
        Err(CamAmcCubeError::NonFiniteValue(_))
    ));
    assert_eq!(state(), before);
}

#[test]
fn compression_penalty_remains_finite_in_the_callers_units() {
    for (weight, penalty, variance) in [(700, -1000, 0), (700, -1000, -1000), (600, -750, -750)] {
        let w = 2f64.powi(weight);
        let slope = 2f64.powi(weight + penalty + variance);
        let mut spec =
            one_trade_compression(Dual::<1>::variable(w, 0), Dual::from_value(-slope), 1.);
        spec.im_covariance[0][0] = Dual::from_value(2f64.powi(variance));
        spec.im_penalty_weight = Dual::from_value(2f64.powi(penalty));
        let r = try_optimize_cg_xva_compression_kkt(&spec).unwrap();
        let base = 2f64.powi(2 * weight + penalty + variance - 1);
        for value in [r.baseline_objective, r.optimized_objective] {
            assert_eq!(value.val, base);
            assert_eq!(value.d, [slope]);
        }
    }
}

#[test]
fn compression_reports_the_actual_absolute_equality_residual() {
    let s = CgXvaCompressionKktSpec {
        baseline_xva: 0.,
        initial_weights: vec![0.; 2],
        xva_gradient: vec![0.; 2],
        xva_hessian: vec![vec![0.; 2]; 2],
        im_penalty_weight: 0.,
        im_covariance: vec![vec![0.; 2]; 2],
        transaction_costs: vec![0.; 2],
        neutrality_matrix: vec![vec![1e308, 1e308], vec![0., 1.]],
        neutrality_rhs: vec![1e292, -2.],
        lower_bounds: vec![None; 2],
        upper_bounds: vec![None; 2],
    };
    let r = try_optimize_cg_xva_compression_kkt(&s).unwrap();
    assert_eq!(r.notional_adjustments, [2., -2.]);
    assert_eq!(r.max_equality_residual, s.neutrality_rhs[0]);
}

#[test]
fn test5_kkt_ift_compression_neutrality_sensitivities_and_tape_rollback() {
    let market = usd_eur_market();
    let ext = wwr_extensions(0.014, 0.010, 0.40, -0.20);
    let exposure_times = vec![0.5, 1.0, 1.5, 2.0, 2.5, 3.0];
    let cfg = CgXvaConfig::default().with_paths(32).with_seed(2026_0940);
    let opt = CgXvaEnhancedOptions::default()
        .with_csa(CgXvaCsaSpec::zero_threshold(1).with_csa_spread(0.002))
        .with_wwr(CgXvaWwrSpec::counterparty_only(0))
        .with_kva(CgXvaKvaSpec::new(0.10, 0.08, 0.50, 0.25))
        .with_euler_allocation(true);

    // 5-trade USD/EUR portfolio (> 3 neutrality rows: USD DV01, EUR DV01, FX delta) so
    // non-trivial DV01/FX-neutral compression degrees of freedom exist.
    let trades = vec![
        usd_payer_swap(6_000_000.0, 0.035),
        usd_payer_swap(5_000_000.0, 0.043),
        eur_receiver_swap(4_000_000.0, 0.023),
        eur_receiver_swap(3_500_000.0, 0.030),
        CgXvaTradeSpec::FxForward(CamFxForward::from_strike(1, 3_000_000.0, 1.11, 2.0, true)),
    ];
    let spec_f64 = try_build_cg_xva_compression_spec(
        &cfg,
        &market,
        &ext,
        &opt,
        &trades,
        &exposure_times,
        1e-7,
        vec![250.0; trades.len()],
        vec![Some(-0.6); trades.len()],
        vec![Some(0.6); trades.len()],
    )
    .unwrap();
    assert_eq!(
        spec_f64.neutrality_matrix.len(),
        3,
        "USD DV01, EUR DV01, FX delta"
    );

    let rep = try_optimize_cg_xva_compression_kkt(&spec_f64).unwrap();
    assert!(
        rep.max_equality_residual < 1e-11,
        "DV01/FX equality neutrality violated: {}",
        rep.max_equality_residual
    );
    assert!(
        rep.kkt_max_error < 1e-11,
        "KKT error too large: {}",
        rep.kkt_max_error
    );
    assert!(
        rep.objective_reduction > 0.0 && rep.optimized_objective < rep.baseline_objective,
        "compression should strictly reduce XVA+IM objective: red={}",
        rep.objective_reduction
    );
    for (i, &dw) in rep.notional_adjustments.iter().enumerate() {
        assert!(
            (-0.6 - 1e-11..=0.6 + 1e-11).contains(&dw),
            "box bound violated at {i}: dw={dw}"
        );
        assert_close(
            rep.post_compression_weights[i],
            1.0 + dw,
            1e-14,
            1e-14,
            &format!("post_w[{i}]"),
        );
    }

    // 5B. Exact Dual<5> and TapeVar KKT-IFT sensitivities vs central FD (< 1e-6)
    //     on a 4-trade DV01/FX-neutral problem with BOTH active equality constraints AND an active lower bound!
    let base_qp = CgXvaCompressionKktSpec {
        baseline_xva: 120.0,
        initial_weights: vec![1.0, 1.0, 1.0, 1.0],
        xva_gradient: vec![28.0, -10.0, 14.0, -6.0],
        xva_hessian: vec![
            vec![12.0, 1.5, 0.5, 0.0],
            vec![1.5, 10.0, 0.2, 0.4],
            vec![0.5, 0.2, 9.0, 1.0],
            vec![0.0, 0.4, 1.0, 11.0],
        ],
        im_penalty_weight: 2.0,
        im_covariance: vec![
            vec![4.0, 1.2, 0.3, -0.2],
            vec![1.2, 3.5, 0.1, 0.5],
            vec![0.3, 0.1, 2.8, 0.6],
            vec![-0.2, 0.5, 0.6, 3.2],
        ],
        transaction_costs: vec![1.5, 1.2, 1.0, 1.4],
        neutrality_matrix: vec![vec![1.0, 1.0, 0.5, 0.5], vec![0.0, 0.5, 1.0, -0.5]],
        neutrality_rhs: vec![0.0, 0.0],
        lower_bounds: vec![Some(-0.45), Some(-0.8), Some(-0.8), Some(-0.8)],
        upper_bounds: vec![Some(0.8), Some(0.8), Some(0.8), Some(0.8)],
    };
    let qp_f = try_optimize_cg_xva_compression_kkt(&base_qp).unwrap();
    assert!(
        qp_f.active_lower[0],
        "trade 0 lower bound should be active for active-set IFT test"
    );
    assert!(qp_f.max_equality_residual < 1e-12);
    assert!(qp_f.kkt_max_error < 1e-12);

    // Parameterize 5 inputs: [xva_gradient[1], im_penalty_weight, transaction_costs[2], neutrality_matrix[0][1], lower_bounds[0]]
    let build_spec_t = |p: [f64; 5],
                        map: &mut dyn FnMut(usize, f64) -> Dual<5>|
     -> CgXvaCompressionKktSpec<Dual<5>> {
        let mut s = CgXvaCompressionKktSpec {
            baseline_xva: Dual::from_value(base_qp.baseline_xva),
            initial_weights: base_qp
                .initial_weights
                .iter()
                .map(|&v| Dual::from_value(v))
                .collect(),
            xva_gradient: base_qp
                .xva_gradient
                .iter()
                .map(|&v| Dual::from_value(v))
                .collect(),
            xva_hessian: base_qp
                .xva_hessian
                .iter()
                .map(|r| r.iter().map(|&v| Dual::from_value(v)).collect())
                .collect(),
            im_penalty_weight: Dual::from_value(base_qp.im_penalty_weight),
            im_covariance: base_qp
                .im_covariance
                .iter()
                .map(|r| r.iter().map(|&v| Dual::from_value(v)).collect())
                .collect(),
            transaction_costs: base_qp
                .transaction_costs
                .iter()
                .map(|&v| Dual::from_value(v))
                .collect(),
            neutrality_matrix: base_qp
                .neutrality_matrix
                .iter()
                .map(|r| r.iter().map(|&v| Dual::from_value(v)).collect())
                .collect(),
            neutrality_rhs: base_qp
                .neutrality_rhs
                .iter()
                .map(|&v| Dual::from_value(v))
                .collect(),
            lower_bounds: base_qp
                .lower_bounds
                .iter()
                .map(|o| o.map(Dual::from_value))
                .collect(),
            upper_bounds: base_qp
                .upper_bounds
                .iter()
                .map(|o| o.map(Dual::from_value))
                .collect(),
        };
        s.xva_gradient[1] = map(0, p[0]);
        s.im_penalty_weight = map(1, p[1]);
        s.transaction_costs[2] = map(2, p[2]);
        s.neutrality_matrix[0][1] = map(3, p[3]);
        s.lower_bounds[0] = Some(map(4, p[4]));
        s
    };
    let p0 = [
        base_qp.xva_gradient[1],
        base_qp.im_penalty_weight,
        base_qp.transaction_costs[2],
        base_qp.neutrality_matrix[0][1],
        base_qp.lower_bounds[0].unwrap(),
    ];
    let spec_dual = build_spec_t(p0, &mut |i, v| Dual::variable(v, i));
    let rep_dual = try_optimize_cg_xva_compression_kkt(&spec_dual).unwrap();

    // Reverse-mode TapeVar sensitivities
    let tape_grad = {
        let guard = TapeScope::guard();
        let tv = |v: f64| TapeVar::from_f64(v);
        let p_vars: Vec<TapeVar<f64>> = p0
            .iter()
            .map(|&v| TapeScope::with_active(|t| t.input(v)))
            .collect();
        let mut s = CgXvaCompressionKktSpec {
            baseline_xva: tv(base_qp.baseline_xva),
            initial_weights: base_qp.initial_weights.iter().map(|&v| tv(v)).collect(),
            xva_gradient: base_qp.xva_gradient.iter().map(|&v| tv(v)).collect(),
            xva_hessian: base_qp
                .xva_hessian
                .iter()
                .map(|r| r.iter().map(|&v| tv(v)).collect())
                .collect(),
            im_penalty_weight: tv(base_qp.im_penalty_weight),
            im_covariance: base_qp
                .im_covariance
                .iter()
                .map(|r| r.iter().map(|&v| tv(v)).collect())
                .collect(),
            transaction_costs: base_qp.transaction_costs.iter().map(|&v| tv(v)).collect(),
            neutrality_matrix: base_qp
                .neutrality_matrix
                .iter()
                .map(|r| r.iter().map(|&v| tv(v)).collect())
                .collect(),
            neutrality_rhs: base_qp.neutrality_rhs.iter().map(|&v| tv(v)).collect(),
            lower_bounds: base_qp.lower_bounds.iter().map(|o| o.map(tv)).collect(),
            upper_bounds: base_qp.upper_bounds.iter().map(|o| o.map(tv)).collect(),
        };
        s.xva_gradient[1] = p_vars[0];
        s.im_penalty_weight = p_vars[1];
        s.transaction_costs[2] = p_vars[2];
        s.neutrality_matrix[0][1] = p_vars[3];
        s.lower_bounds[0] = Some(p_vars[4]);
        let r_tv = try_optimize_cg_xva_compression_kkt(&s).unwrap();
        let adj_obj = TapeScope::gradient_from(r_tv.optimized_objective);
        let adj_w1 = TapeScope::gradient_from(r_tv.notional_adjustments[1]);
        let out: Vec<(f64, f64)> = p_vars
            .iter()
            .map(|&v| (adj_obj.gradient(v), adj_w1.gradient(v)))
            .collect();
        drop(guard);
        out
    };

    let h = 1e-6;
    for k in 0..5 {
        // Dual == TapeVar to < 1e-12
        assert_close(
            rep_dual.optimized_objective.d[k],
            tape_grad[k].0,
            1e-12,
            1e-12,
            &format!("KKT-IFT Dual vs TapeVar obj[{k}]"),
        );
        assert_close(
            rep_dual.notional_adjustments[1].d[k],
            tape_grad[k].1,
            1e-12,
            1e-12,
            &format!("KKT-IFT Dual vs TapeVar dw1[{k}]"),
        );
        // Central FD match to < 1e-6
        let (mut p_up, mut p_dn) = (p0, p0);
        p_up[k] += h;
        p_dn[k] -= h;
        let eval_f = |p: [f64; 5]| {
            let mut s = base_qp.clone();
            s.xva_gradient[1] = p[0];
            s.im_penalty_weight = p[1];
            s.transaction_costs[2] = p[2];
            s.neutrality_matrix[0][1] = p[3];
            s.lower_bounds[0] = Some(p[4]);
            try_optimize_cg_xva_compression_kkt(&s).unwrap()
        };
        let (r_up, r_dn) = (eval_f(p_up), eval_f(p_dn));
        assert_close(
            rep_dual.optimized_objective.d[k],
            (r_up.optimized_objective - r_dn.optimized_objective) / (2.0 * h),
            1e-6,
            1e-6,
            &format!("KKT-IFT FD obj[{k}]"),
        );
        assert_close(
            rep_dual.notional_adjustments[1].d[k],
            (r_up.notional_adjustments[1] - r_dn.notional_adjustments[1]) / (2.0 * h),
            1e-6,
            1e-6,
            &format!("KKT-IFT FD dw1[{k}]"),
        );
    }

    // 5C. TapeScope::rollback_on_err & SimdTapeScope::rollback_on_err hygiene on invalid inputs!
    {
        let guard = TapeScope::guard();
        let x = TapeScope::with_active(|t| t.input(4.0));
        let _y = x * x + x;
        let len_before = TapeScope::with_active(|t| t.len());

        // Non-finite compression spec
        let mut bad_nf = CgXvaCompressionKktSpec {
            baseline_xva: TapeVar::from_f64(10.0),
            initial_weights: vec![x, TapeVar::from_f64(1.0)],
            xva_gradient: vec![TapeVar::from_f64(1.0), TapeVar::from_f64(f64::NAN)],
            xva_hessian: vec![vec![TapeVar::from_f64(1.0); 2]; 2],
            im_penalty_weight: TapeVar::from_f64(1.0),
            im_covariance: vec![vec![TapeVar::from_f64(1.0); 2]; 2],
            transaction_costs: vec![TapeVar::from_f64(1.0); 2],
            neutrality_matrix: Vec::new(),
            neutrality_rhs: Vec::new(),
            lower_bounds: vec![None, None],
            upper_bounds: vec![None, None],
        };
        assert!(matches!(
            try_optimize_cg_xva_compression_kkt(&bad_nf),
            Err(CamAmcCubeError::NonFiniteValue(_))
        ));
        assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

        // Infeasible box bounds (lower > upper)
        bad_nf.xva_gradient[1] = TapeVar::from_f64(2.0);
        bad_nf.lower_bounds = vec![Some(TapeVar::from_f64(2.0)), None];
        bad_nf.upper_bounds = vec![Some(TapeVar::from_f64(1.0)), None];
        assert!(matches!(
            try_optimize_cg_xva_compression_kkt(&bad_nf),
            Err(CamAmcCubeError::InvalidConfiguration(_))
        ));
        assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

        // Invalid WWR credit index in try_evaluate_cg_xva_enhanced::<TapeVar<f64>>
        let bad_opt = CgXvaEnhancedOptions::<TapeVar<f64>>::default()
            .with_wwr(CgXvaWwrSpec::counterparty_only(99));
        let m_tv = CgXvaMarketInputs {
            reference_date: market.reference_date,
            zero_curves: market
                .zero_curves
                .iter()
                .map(|c| CgXvaZeroCurveSpec {
                    ccy: c.ccy.clone(),
                    pillar_times: c.pillar_times.clone(),
                    zero_rates: c.zero_rates.iter().map(|&r| TapeVar::from_f64(r)).collect(),
                })
                .collect(),
            ir_reversions: market.ir_reversions.clone(),
            ir_vols: market.ir_vols.clone(),
            fx_spots: market
                .fx_spots
                .iter()
                .map(|&s| TapeVar::from_f64(s))
                .collect(),
            fx_vols: market.fx_vols.clone(),
            correlation: market.correlation.clone(),
            cpty_hazard: CgXvaHazardCurveSpec {
                pillar_times: market.cpty_hazard.pillar_times.clone(),
                hazard_rates: market
                    .cpty_hazard
                    .hazard_rates
                    .iter()
                    .map(|&r| TapeVar::from_f64(r))
                    .collect(),
            },
            own_hazard: CgXvaHazardCurveSpec {
                pillar_times: market.own_hazard.pillar_times.clone(),
                hazard_rates: market
                    .own_hazard
                    .hazard_rates
                    .iter()
                    .map(|&r| TapeVar::from_f64(r))
                    .collect(),
            },
            lgd_counterparty: TapeVar::from_f64(market.lgd_counterparty),
            lgd_own: TapeVar::from_f64(market.lgd_own),
            funding_borrow_spread: TapeVar::from_f64(market.funding_borrow_spread),
            funding_lend_spread: TapeVar::from_f64(market.funding_lend_spread),
            im_funding_spread: TapeVar::from_f64(market.im_funding_spread),
            csa_threshold: None,
        };
        assert!(matches!(
            try_evaluate_cg_xva_enhanced(
                &cfg,
                &m_tv,
                &CgXvaMarketExtensions::<TapeVar<f64>>::default(),
                &bad_opt,
                &trades[..1],
                &exposure_times,
            ),
            Err(CamAmcCubeError::InvalidConfiguration(_))
        ));
        assert_eq!(TapeScope::with_active(|t| t.len()), len_before);
        drop(guard);
    }
    {
        let guard = SimdTapeScope::guard();
        let x = SimdTapeScope::input_splat(2.0);
        let _y = x * x;
        let len_before = SimdTapeScope::with_active(|t| t.len());
        let bad_csa = CgXvaCsaSpec::zero_threshold(1).with_thresholds(-10.0, 0.0);
        assert!(matches!(
            try_compute_cg_xva_enhanced_simd_aad_greeks(
                &cfg,
                &market,
                &ext,
                &CgXvaEnhancedOptions::default().with_csa(bad_csa),
                &trades[..1],
                &exposure_times,
                None,
            ),
            Err(CamAmcCubeError::InvalidConfiguration(_))
        ));
        assert_eq!(SimdTapeScope::with_active(|t| t.len()), len_before);
        drop(guard);
    }
}

#[test]
fn test6_adversarial_regressions_bermudan_kkt_rank_extra_times_mta_zero_zciis_fx_cov_and_guards() {
    let market = usd_eur_market();
    let ext = wwr_extensions(0.010, 0.007, 0.35, 0.15);
    let cfg = CgXvaConfig::default().with_paths(48);
    let opt = CgXvaEnhancedOptions::default()
        .with_csa(
            CgXvaCsaSpec::zero_threshold(1)
                .with_thresholds(50_000.0, 50_000.0)
                .with_mtas(15_000.0, 15_000.0)
                .with_csa_spread(0.002)
                .with_mta_smooth_eps(5_000.0),
        )
        .with_wwr(CgXvaWwrSpec::bilateral(0, 1))
        .with_kva(CgXvaKvaSpec::new(0.10, 0.08, 0.50, 0.50))
        .with_euler_allocation(true);
    let exposure_times = vec![0.5, 1.0, 1.5, 2.0, 2.5, 3.0];

    // 1. BermudanSwaption has non-zero t=0 DV01 in try_build_cg_xva_compression_spec.
    let berm = CgXvaTradeSpec::BermudanSwaption(
        CamBermudanSwaption::new(
            0,
            5_000_000.0,
            0.037,
            vec![1.0, 2.0, 3.0],
            vec![2.0, 3.0, 4.0],
            vec![1.0, 1.0, 1.0],
            true,
            BermudanSettlement::Physical,
        )
        .with_regression(CamAmcBasisKind::Chebyshev, 3, 1e-8),
    );
    let berm_book = vec![usd_payer_swap(6_000_000.0, 0.036), berm.clone()];
    let berm_spec = try_build_cg_xva_compression_spec(
        &cfg,
        &market,
        &ext,
        &opt,
        &berm_book,
        &exposure_times,
        1e-10,
        vec![200.0; 2],
        vec![Some(-0.4); 2],
        vec![Some(0.4); 2],
    )
    .expect("Bermudan compression spec must build");
    assert_eq!(berm_spec.neutrality_matrix.len(), 1);
    assert!(
        berm_spec.neutrality_matrix[0][1].abs() > 1e-3,
        "BermudanSwaption DV01 column must be non-zero, got {:?}",
        berm_spec.neutrality_matrix
    );
    let berm_kkt = try_optimize_cg_xva_compression_kkt(&berm_spec)
        .expect("Bermudan KKT compression must converge");
    assert!(berm_kkt.max_equality_residual < 1e-12);

    // 2. Colinear 3-trade USD/EUR book and 2-trade multi-ccy book produce orthonormal
    // full-row-rank neutrality matrices and solve cleanly; bad lengths/weights rejected upfront.
    let colinear_book = vec![
        usd_payer_swap(6_000_000.0, 0.036),
        usd_payer_swap(4_000_000.0, 0.042),
        eur_receiver_swap(3_000_000.0, 0.025),
    ];
    let col_spec = try_build_cg_xva_compression_spec(
        &cfg,
        &market,
        &ext,
        &opt,
        &colinear_book,
        &exposure_times,
        1e-10,
        vec![200.0; 3],
        vec![Some(-0.4); 3],
        vec![Some(0.4); 3],
    )
    .expect("colinear multi-ccy book must orthonormalize cleanly");
    assert_eq!(col_spec.neutrality_matrix.len(), 2);
    // Verify E E^T = I_2:
    for r1 in 0..2 {
        for r2 in 0..2 {
            let dot: f64 = col_spec.neutrality_matrix[r1]
                .iter()
                .zip(&col_spec.neutrality_matrix[r2])
                .map(|(&a, &b)| a * b)
                .sum();
            let target = if r1 == r2 { 1.0 } else { 0.0 };
            assert!(
                (dot - target).abs() < 1e-12,
                "orthonormality ({r1},{r2})={dot}"
            );
        }
    }
    let col_kkt =
        try_optimize_cg_xva_compression_kkt(&col_spec).expect("colinear book KKT must solve");
    assert!(col_kkt.max_equality_residual < 1e-12);
    assert!(col_kkt.objective_reduction >= -1e-9);

    let two_trade_multi = vec![
        usd_payer_swap(6_000_000.0, 0.036),
        eur_receiver_swap(3_000_000.0, 0.025),
    ];
    let spec2 = try_build_cg_xva_compression_spec(
        &cfg,
        &market,
        &ext,
        &opt,
        &two_trade_multi,
        &exposure_times,
        1e-10,
        vec![200.0; 2],
        vec![Some(-0.4); 2],
        vec![Some(0.4); 2],
    )
    .expect("2-trade multi-ccy spec must prune rank <= 2");
    assert!(spec2.neutrality_matrix.len() <= 2);
    let rep2 = try_optimize_cg_xva_compression_kkt(&spec2).expect("2-trade KKT must solve");
    assert!(rep2.max_equality_residual < 1e-12);

    assert!(
        try_build_cg_xva_compression_spec(
            &cfg,
            &market,
            &ext,
            &opt,
            &two_trade_multi,
            &exposure_times,
            -1.0,
            vec![200.0; 2],
            vec![Some(-0.4); 2],
            vec![Some(0.4); 2],
        )
        .is_err()
    );
    assert!(
        try_build_cg_xva_compression_spec(
            &cfg,
            &market,
            &ext,
            &opt,
            &two_trade_multi,
            &exposure_times,
            1e-10,
            vec![200.0; 1],
            vec![Some(-0.4); 2],
            vec![Some(0.4); 2],
        )
        .is_err()
    );

    // 3. Cache try_build_with_extra_sim_times preserves extra_times > max(exposure_times)
    // so a pre-deal BermudanSwaption with post-horizon exercise dates evaluates & matches full scratch.
    let short_exp = vec![0.5, 1.0, 1.5, 2.0];
    let base_only = vec![usd_payer_swap(5_000_000.0, 0.037)];
    let post_horizon_berm = vec![berm.clone()];
    let cache_post = CgXvaBaseNettingCache::try_build_with_extra_sim_times(
        &cfg,
        &market,
        &ext,
        &opt,
        &base_only,
        &short_exp,
        &[3.0],
    )
    .expect("cache with post-horizon extra_sim_times must build");
    assert!(
        cache_post
            .sim_grid()
            .iter()
            .any(|&t| (t - 3.0).abs() < 1e-9),
        "extra_sim_times > max(exposure_times) must be retained in cache.sim_grid()"
    );
    let inc_post = cache_post
        .try_compute_incremental_xva_simd_aad(&post_horizon_berm, None, None)
        .expect("post-horizon Bermudan incremental SIMD AAD must succeed");
    let mut comb_post = base_only.clone();
    comb_post.extend_from_slice(&post_horizon_berm);
    let full_comb = try_compute_cg_xva_enhanced_simd_aad_greeks(
        &cfg, &market, &ext, &opt, &comb_post, &short_exp, None,
    )
    .unwrap();
    let full_base = try_compute_cg_xva_enhanced_simd_aad_greeks(
        &cfg, &market, &ext, &opt, &base_only, &short_exp, None,
    )
    .unwrap();
    assert_close(
        inc_post.incremental.delta_total_xva,
        full_comb.valuation.total_xva - full_base.valuation.total_xva,
        1e-11,
        1e-9,
        "post-horizon Bermudan delta_total_xva",
    );
    assert_close(
        inc_post.delta_total_xva_gradients.ext.base.d_zero_rates[0][2],
        full_comb.total_xva_gradients.ext.base.d_zero_rates[0][2]
            - full_base.total_xva_gradients.ext.base.d_zero_rates[0][2],
        1e-10,
        1e-8,
        "post-horizon Bermudan cached vs full SIMD AAD",
    );

    // 4. Continuous mta -> 0+ limit with mta_smooth_eps > 0 AND exact Dual<1>/SIMD/FD
    // parity wrt mta_call & mta_post under eps_eff(m) = m*eps / sqrt(m^2 + eps^2).
    let eval_at_mta = |mc: f64, mp: f64| -> f64 {
        let o = CgXvaEnhancedOptions::default().with_csa(
            CgXvaCsaSpec::zero_threshold(1)
                .with_thresholds(10_000.0, 10_000.0)
                .with_mtas(mc, mp)
                .with_csa_spread(0.002)
                .with_mta_smooth_eps(10_000.0),
        );
        try_evaluate_cg_xva_enhanced(&cfg, &market, &ext, &o, &colinear_book, &exposure_times)
            .unwrap()
            .total_xva
    };
    let v_mta0 = eval_at_mta(0.0, 0.0);
    let v_mta_eps = eval_at_mta(1e-5, 1e-5);
    assert_close(
        v_mta_eps,
        v_mta0,
        1e-8,
        1e-6,
        "mta -> 0+ continuity with mta_smooth_eps > 0",
    );
    let opt_mta = CgXvaEnhancedOptions::default().with_csa(
        CgXvaCsaSpec::zero_threshold(1)
            .with_thresholds(10_000.0, 10_000.0)
            .with_mtas(20_000.0, 18_000.0)
            .with_csa_spread(0.002)
            .with_mta_smooth_eps(10_000.0),
    );
    let rep_mta = try_compute_cg_xva_enhanced_simd_aad_greeks(
        &cfg,
        &market,
        &ext,
        &opt_mta,
        &colinear_book,
        &exposure_times,
        None,
    )
    .unwrap();
    let h_mta = 1.0e-1;
    let fd_mc = (eval_at_mta(20_000.0 + h_mta, 18_000.0) - eval_at_mta(20_000.0 - h_mta, 18_000.0))
        / (2.0 * h_mta);
    let fd_mp = (eval_at_mta(20_000.0, 18_000.0 + h_mta) - eval_at_mta(20_000.0, 18_000.0 - h_mta))
        / (2.0 * h_mta);
    assert_close(
        rep_mta.total_xva_gradients.csa.d_mta_call,
        fd_mc,
        1e-5,
        1e-7,
        "d_mta_call under continuous eps_eff(m)",
    );
    assert_close(
        rep_mta.total_xva_gradients.csa.d_mta_post,
        fd_mp,
        1e-5,
        1e-7,
        "d_mta_post under continuous eps_eff(m)",
    );

    // 5. Foreign-ccy Zciis SA-CCR KVA add-on converts notional by FX spot & populates
    // d_fx_spots; legacy csa_threshold triggers margined MF; CRE52.48 10/252 floor on tau.
    let ext_zciis =
        CgXvaMarketExtensions::default().with_inflation_factors(vec![CgXvaInflationFactorSpec {
            ccy_idx: 1,
            base_cpi: 100.0,
            reversion: 0.04,
            vol: 0.015,
            zero_curve: CgXvaZeroCurveSpec {
                ccy: "EUR-CPI".into(),
                pillar_times: vec![1.0, 3.0, 5.0],
                zero_rates: vec![0.022, 0.023, 0.024],
            },
        }]);
    let zciis_tr = vec![CgXvaTradeSpec::Zciis(CamZeroCouponInflationSwap {
        inf_idx: 0,
        notional: 4_000_000.0,
        fixed_rate: 0.022,
        maturity: 3.0,
        fixed_term_years: 3.0,
        receive_inflation: true,
    })];
    let addon_z =
        CgXvaKvaTradeAddonSpec::from_trade_with_extensions(&zciis_tr[0], &market, &ext_zciis);
    assert_close(
        addon_z.effective_notional,
        4_000_000.0 * market.fx_spots[0],
        1e-12,
        1e-6,
        "EUR Zciis effective_notional converted by EUR/USD FX spot",
    );
    let opt_kva_only =
        CgXvaEnhancedOptions::default().with_kva(CgXvaKvaSpec::new(0.10, 0.08, 0.50, 0.50));
    let rep_z = try_compute_cg_xva_enhanced_simd_aad_greeks(
        &cfg,
        &market,
        &ext_zciis,
        &opt_kva_only,
        &zciis_tr,
        &exposure_times,
        None,
    )
    .unwrap();
    let h_fx = 1e-5;
    let (mut mp_fx, mut mm_fx) = (market.clone(), market.clone());
    mp_fx.fx_spots[0] += h_fx;
    mm_fx.fx_spots[0] -= h_fx;
    let fd_z_fx = (try_evaluate_cg_xva_enhanced(
        &cfg,
        &mp_fx,
        &ext_zciis,
        &opt_kva_only,
        &zciis_tr,
        &exposure_times,
    )
    .unwrap()
    .total_xva
        - try_evaluate_cg_xva_enhanced(
            &cfg,
            &mm_fx,
            &ext_zciis,
            &opt_kva_only,
            &zciis_tr,
            &exposure_times,
        )
        .unwrap()
        .total_xva)
        / (2.0 * h_fx);
    assert_close(
        rep_z.total_xva_gradients.ext.base.d_fx_spots[0],
        fd_z_fx,
        1e-6,
        1e-5,
        "EUR Zciis KVA + MTM d_fx_spots SIMD AAD vs central FD",
    );
    // Legacy market.csa_threshold = Some(...) triggers margined SA-CCR MF (lower RWA than unmargined):
    let mut mkt_legacy_csa = market.clone();
    mkt_legacy_csa.csa_threshold = Some(50_000.0);
    let val_unmarg = try_evaluate_cg_xva_enhanced(
        &cfg,
        &market,
        &ext_zciis,
        &opt_kva_only,
        &zciis_tr,
        &exposure_times,
    )
    .unwrap();
    let val_leg_csa = try_evaluate_cg_xva_enhanced(
        &cfg,
        &mkt_legacy_csa,
        &ext_zciis,
        &opt_kva_only,
        &zciis_tr,
        &exposure_times,
    )
    .unwrap();
    assert!(
        val_leg_csa.kva < val_unmarg.kva,
        "legacy market.csa_threshold must reduce KVA via margined SA-CCR MF"
    );

    // 6. im_covariance in try_build_cg_xva_compression_spec is grid-refinement consistent
    // (does not halve when exposure grid is refined 2x).
    let coarse_t = vec![0.5, 1.0, 1.5, 2.0, 2.5, 3.0];
    let fine_t = vec![
        0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0,
    ];
    let spec_c = try_build_cg_xva_compression_spec(
        &cfg,
        &market,
        &ext,
        &opt,
        &colinear_book,
        &coarse_t,
        1e-10,
        vec![200.0; 3],
        vec![Some(-0.4); 3],
        vec![Some(0.4); 3],
    )
    .unwrap();
    let spec_f = try_build_cg_xva_compression_spec(
        &cfg,
        &market,
        &ext,
        &opt,
        &colinear_book,
        &fine_t,
        1e-10,
        vec![200.0; 3],
        vec![Some(-0.4); 3],
        vec![Some(0.4); 3],
    )
    .unwrap();
    let ratio = spec_f.im_covariance[0][0] / spec_c.im_covariance[0][0];
    assert!(
        (0.70..=1.35).contains(&ratio),
        "im_covariance should remain O(1) across 2x grid refinement, got ratio={ratio:.4}"
    );

    // 7. Duplicate WWR credit factor index rejected cleanly with zero tape leak.
    let bad_wwr = CgXvaEnhancedOptions::default().with_wwr(CgXvaWwrSpec::bilateral(0, 0));
    let guard = SimdTapeScope::guard();
    let len0 = SimdTapeScope::with_active(|t| t.len());
    assert!(matches!(
        try_compute_cg_xva_enhanced_simd_aad_greeks(
            &cfg,
            &market,
            &ext,
            &bad_wwr,
            &base_only,
            &exposure_times,
            None,
        ),
        Err(CamAmcCubeError::InvalidConfiguration(_))
    ));
    assert_eq!(SimdTapeScope::with_active(|t| t.len()), len0);
    drop(guard);
}

#[test]
fn bermudan_path_means_and_constant_continuations_keep_finite_values() {
    let mut m = usd_eur_market();
    m.ir_vols.fill(0.);
    m.fx_vols.fill(0.);
    m.zero_curves[0].zero_rates.fill(0.05);
    let cfg = CgXvaConfig::default().with_paths(64).with_mpor_years(0.);
    let dates = [0., 0.5, 1., 2.];
    let price = (-0.05_f64).exp() - 0.5 * (-0.10_f64).exp();
    let loss = 0.60 * -(-0.009_f64).exp_m1();
    let make = |n, strike| {
        [CgXvaTradeSpec::BermudanSwaption(CamBermudanSwaption::new(
            0,
            n,
            strike,
            vec![1.],
            vec![2.],
            vec![1.],
            true,
            BermudanSettlement::CashSettled,
        ))]
    };
    for n in [1., 1e307] {
        let book = make(n, -0.5);
        let price_path = ql_xva::try_evaluate_cg_xva(&cfg, &m, &book, &dates).unwrap();
        let checkpoint =
            ql_xva::try_compute_cg_xva_checkpointed_aad_greeks(&cfg, &m, &book, &dates).unwrap();
        let simd = ql_xva::try_compute_cg_xva_simd_aad_greeks(&cfg, &m, &book, &dates).unwrap();
        for v in [&price_path, &checkpoint.valuation, &simd.valuation] {
            assert_close(v.t0_mtm / n, price, 1e-13, 0., "opening mark");
            assert_close(v.discounted_epe[1] / n, price, 1e-13, 0., "continuation");
            assert_close(v.cva / n, price * loss, 1e-13, 0., "cash-settled CVA");
        }
        for g in [checkpoint.cva_gradients, simd.cva_gradients] {
            assert_close(
                g.d_zero_rates[0][1] / n,
                -loss * (-0.05_f64).exp(),
                1e-13,
                0.,
                "exercise discount risk",
            );
        }
    }
}

#[test]
fn reject_nonfinite_intrinsic_before_exercise_decisions() {
    let m = usd_eur_market();
    let cfg = CgXvaConfig::default().with_paths(8);
    let book = [CgXvaTradeSpec::BermudanSwaption(CamBermudanSwaption::new(
        0,
        1e308,
        3.,
        vec![1.],
        vec![2.],
        vec![1.],
        true,
        BermudanSettlement::CashSettled,
    ))];
    assert!(matches!(
        ql_xva::try_fit_frozen_bermudan_policy(&cfg, &m, &book, &[1.]),
        Err(CamAmcCubeError::NonFiniteValue(_))
    ));
}

#[test]
fn zero_lag_includes_cash_only_on_the_matching_settlement_date() {
    let mut m = usd_eur_market();
    m.ir_vols.fill(0.);
    m.fx_vols.fill(0.);
    let cfg = CgXvaConfig::default().with_paths(9);
    let ext = CgXvaMarketExtensions::default();
    let opt = CgXvaEnhancedOptions::default().with_csa(CgXvaCsaSpec::zero_threshold(0));
    let fwd = CgXvaTradeSpec::FxForward(CamFxForward::from_strike(1, 1e6, 0.9, 1., true));
    let berm = CgXvaTradeSpec::BermudanSwaption(CamBermudanSwaption::new(
        0,
        1e6,
        0.01,
        vec![1.],
        vec![2.],
        vec![1.],
        true,
        BermudanSettlement::CashSettled,
    ));
    for trade in [fwd, berm] {
        let book = [trade];
        for (dt, due) in [(0., true), (1e-12, true), (3e-12, false), (1e-11, false)] {
            let times = [0.5, 1. + dt, 2.];
            let aad = try_compute_cg_xva_enhanced_simd_aad_greeks(
                &cfg, &m, &ext, &opt, &book, &times, None,
            )
            .unwrap();
            let v = aad.valuation;
            let expected = if due { v.t0_mtm } else { 0. };
            assert!(v.t0_mtm > 0.);
            assert_close(v.discounted_epe[1], expected, 1e-11, 1e-9, "same-date cash");
            assert_eq!(v.cva > 0., due);
            assert_eq!(v.fca > 0., due);
            if !due {
                assert!(
                    aad.cva_gradients
                        .ext
                        .base
                        .d_zero_rates
                        .iter()
                        .flatten()
                        .all(|&x| x == 0.)
                );
            }
        }
    }
}

#[test]
fn cash_settled_bermudan_mpor0_closely_spaced_exposure_times_simd_aad_vs_fd() {
    // The following observation is close enough to expose double-counting
    // of the exercise payment in a separate SIMD cashflow sweep.
    let market = usd_eur_market();
    let ext = CgXvaMarketExtensions::default();
    let cfg = CgXvaConfig::default().with_paths(256).with_seed(2026);
    let berm = CgXvaTradeSpec::BermudanSwaption(
        CamBermudanSwaption::new(
            0,
            10_000_000.0,
            0.028, // strongly ITM payer so cash-settled exercise at t_ex = 1.0 fires
            vec![1.0, 2.0],
            vec![1.5, 2.0, 2.5, 3.0],
            vec![0.5; 4],
            true,
            BermudanSettlement::CashSettled,
        )
        .with_regression(CamAmcBasisKind::Monomial, 2, 1e-8),
    );
    let trades = vec![berm];
    let exposure_times = vec![0.5, 1.0, 1.0 + 1.0e-11, 2.0, 3.0];
    let opt = CgXvaEnhancedOptions::default().with_csa(
        CgXvaCsaSpec::zero_threshold(0)
            .with_mpor_cashflow_gap(true)
            .with_csa_spread(0.002),
    );

    let rep = try_compute_cg_xva_enhanced_simd_aad_greeks(
        &cfg,
        &market,
        &ext,
        &opt,
        &trades,
        &exposure_times,
        None,
    )
    .unwrap();

    // Verify SIMD AAD CVA & total_xva USD zero-rate deltas match central FD across all pillars!
    let h = 1e-6;
    for k in 0..market.zero_curves[0].zero_rates.len() {
        let (mut mp, mut mm) = (market.clone(), market.clone());
        mp.zero_curves[0].zero_rates[k] += h;
        mm.zero_curves[0].zero_rates[k] -= h;
        let vp =
            try_evaluate_cg_xva_enhanced(&cfg, &mp, &ext, &opt, &trades, &exposure_times).unwrap();
        let vm =
            try_evaluate_cg_xva_enhanced(&cfg, &mm, &ext, &opt, &trades, &exposure_times).unwrap();
        let fd_cva = (vp.cva - vm.cva) / (2.0 * h);
        let fd_tot = (vp.total_xva - vm.total_xva) / (2.0 * h);
        assert_close(
            rep.cva_gradients.ext.base.d_zero_rates[0][k],
            fd_cva,
            5e-5,
            1e-4,
            &format!("LOW-5 CashSettled Bermudan mpor=0 CVA d_zero_rates[0][{k}]"),
        );
        assert_close(
            rep.total_xva_gradients.ext.base.d_zero_rates[0][k],
            fd_tot,
            5e-5,
            1e-4,
            &format!("LOW-5 CashSettled Bermudan mpor=0 total_xva d_zero_rates[0][{k}]"),
        );
    }
}

#[test]
fn cached_opposite_swaps_keep_residual_cash_on_both_sides_of_the_cut() {
    let market = usd_eur_market();
    let ext = wwr_extensions(0.012, 0.010, 0.2, 0.3);
    let times = [0., 0.5, 1., 1.5, 2., 2.5, 3., 4.];
    let cfg = CgXvaConfig::default().with_paths(17).with_seed(42);
    let big = usd_payer_swap(1e17, 0.035);
    let unit = usd_payer_swap(1., 0.035);
    let mut opposite = big.clone();
    if let CgXvaTradeSpec::VanillaSwap(s) = &mut opposite {
        s.is_payer = false;
    }
    let legs = [big, unit.clone(), opposite];
    for opt in [
        CgXvaEnhancedOptions::default(),
        CgXvaEnhancedOptions::default()
            .with_csa(CgXvaCsaSpec::zero_threshold(0))
            .with_wwr(CgXvaWwrSpec::bilateral(0, 1)),
    ] {
        let run = |xs: &[CgXvaTradeSpec]| {
            try_compute_cg_xva_enhanced_simd_aad_greeks(&cfg, &market, &ext, &opt, xs, &times, None)
                .unwrap()
        };
        let direct = run(std::slice::from_ref(&unit));
        let full = run(&legs);
        assert_eq!(full.valuation, direct.valuation);
        assert_eq!(full.total_xva_gradients, direct.total_xva_gradients);
        for cut in [1, 2] {
            let cache =
                CgXvaBaseNettingCache::try_build(&cfg, &market, &ext, &opt, &legs[..cut], &times)
                    .unwrap();
            let update = cache
                .try_evaluate_incremental_xva(&legs[cut..], None)
                .unwrap();
            let aad = cache
                .try_compute_incremental_xva_simd_aad(&legs[cut..], None, None)
                .unwrap();
            assert_eq!(update.combined, direct.valuation);
            assert_eq!(aad.incremental.combined, direct.valuation);
            assert_enhanced_grads_diff_match(
                &aad.delta_total_xva_gradients,
                &direct.total_xva_gradients,
                cache.base_total_xva_gradients(),
                1e-11,
                1e-13,
                "residual update",
            );
        }
    }
    let mut opt = CgXvaEnhancedOptions::default().with_kva(CgXvaKvaSpec::new(0.1, 0.08, 0.5, 0.5));
    opt.compute_euler_allocation = true;
    let v = try_evaluate_cg_xva_enhanced(&cfg, &market, &ext, &opt, &legs, &times).unwrap();
    let a = &v.trade_allocations;
    assert_eq!(a.len(), 3);
    assert_eq!(a[0].t0_mtm, -a[2].t0_mtm);
    assert_eq!(a[1].t0_mtm, v.t0_mtm);
    // Both four-year gross add-ons survive. Euler contributions include
    // signed replacement cost, which can outweigh a hedge's own add-on.
    let gross = 2e17 * 0.005 * (-(-0.2_f64).exp_m1()) / 0.05;
    assert_close(
        v.expected_rwa_profile[0],
        1.4 * (v.t0_mtm + gross),
        1e-14,
        0.,
        "gross IR add-ons",
    );
    assert!(a[0].kva > 0. && a[2].kva < 0.);
    assert_close(
        a.iter().map(|x| x.kva).sum(),
        v.kva,
        1e-14,
        0.,
        "signed KVA",
    );
}
