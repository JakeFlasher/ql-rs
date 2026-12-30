//! Extended statistical timing and hard numerical-parity benchmark suites
//! covering SIMD, checkpointed AAD, optimal transport, rough/signature volatility,
//! dynamic contagion, SV-Cheyette, central-bank spike-hike, factor-Lévy Fourier spreads,
//! MLMC discontinuous Greeks, path-signature hedging, and queue-reactive LOB engines.
//!
//! Registered in [`crate::extended_parity_suite_registry`] separately from the
//! frozen 210-suite [`crate::benchmark_suite_registry`].

use std::hint::black_box;

use crate::harness::{
    BenchConfig, ComparisonRow, checked_max_error, def_ordered_forwarders, max_abs_diff,
    patch_row_parity, run_comparison_ordered, zero_sample_row,
};
use ql_ad::{Dual, Dual2, Real};
use ql_credit::{
    HawkesContagionParams, HawkesFourierConfig, HawkesJumpDistribution, PiecewiseBaselineIntensity,
    hawkes_analytical_moments, hawkes_expected_tranche_losses_batch,
};
use ql_curves::{DiscountedIrsMultiHelper, FlatForwardCurve, IrsSwapInstrument, MultiCurveSystem};
use ql_dml::{
    IftPayoffKind, IftRiskKind, IndifferenceBaselineMode, OceRiskMeasure, ProportionalCostBasis,
    SignatureHedgingBasis, SignatureHedgingConfig, SignatureHedgingEngine, SignatureHedgingIftSpec,
    SignaturePolicyMode, compute_leland_benchmark, simulate_gbm_hedging_paths,
    try_solve_signature_hedging_ift,
};
use ql_instruments::OptionType;
use ql_levy::{
    FactorLevyProcess2D, GridInterpolation, HurdZhouFftConfig, HurdZhouQuadConfig,
    MertonJumpDiffusion, SpreadOptionSpec, price_exchange_levy_margrabe, price_spread_hurd_zhou,
    price_spread_hurd_zhou_fft_grid,
};
use ql_math::PhiloxRng;
use ql_mc::{
    AutocallPayoffKind, AutocallUnderlyingKind, GbmBasketMlmcSpec, GbmScheme, KnockInPutSpec,
    LsmcAdMode, MlmcConfig, MlmcDiscontinuousMethod, MlmcFixedAllocation, MlmcPayoff,
    SimdAutocallableSpec, SimdBasketBermudanSpec, SimdBasketPayoff, SimdLsmcBasisKind,
    SimdMultiAssetGreeks, SimdMultiAssetMarket, SimdPathGenerator, try_price_and_greeks_gbm_mlmc,
    try_price_gbm_mlmc_real, try_price_scalar_aad_autocallable,
    try_price_scalar_aad_basket_bermudan, try_price_simd_aad_autocallable,
    try_price_simd_aad_basket_bermudan,
};
use ql_models::{
    ControlVariateAdMode, ForwardVarianceCurve, PureOuPolynomialVolModel, RbergomiTurboConfig,
    SignaturePathBank, SignatureVolModel, TurboRoughBergomiParams, try_price_rbergomi_turbo_strip,
    try_price_spx_strip, try_price_vix_strip, try_volterra_far_field_direct_convolve,
    try_volterra_far_field_fft_convolve,
};
use ql_portfolio::{
    QueueLevelIntensities, QueueReactiveModelI, try_mid_price_move_analytics_model_i,
    try_stationary_distribution_model_i,
};
use ql_rates::rfr_spike_hike::{MeetingJump, SpikeHikeModel};
use ql_rates::{
    SvCheyetteAdiConfig, SvCheyetteCmsSpec, SvCheyetteModel, price_sv_cheyette_cms_and_spread,
    price_sv_cheyette_european_swaption_strip,
};
use ql_time::{Date, DayCounter, Frequency};
use ql_vol::{
    BassCalibrationConfig, BassLocalVolSurface, BassMarginalSlice, DiscreteMarginal,
    JointSpxVixBridgeSpec, JointSpxVixMarginals, JointSpxVixPrior, MultiPeriodMotPayoff,
    MultiPeriodMotSpec, TwoRegimeSpxVixSpec, black76_undiscounted,
    build_two_regime_spx_vix_marginals, solve_joint_spx_vix_schrodinger_bridge,
    solve_multiperiod_mot_bounds,
};
use ql_xva::{
    AnticipatedBsdeXvaSpec, ApcTool, CamConstNotionalXccyFixedFloat, CamFxForward, CamVanillaSwap,
    CgXvaConfig, CgXvaGradientBundle, CgXvaHazardCurveSpec, CgXvaMarketInputs, CgXvaParPullback,
    CgXvaTradeSpec, CgXvaZeroCurveSpec, FhsCcpMarginConfig, FhsCcpMarginModel, MarginMeasure,
    QuantileMethod, SimmMvaSensitivitySpec, SimmRiskClassBucketSpec, SimmRiskClassConfig,
    VolFilterSpec, XccyLegKind, ZeroToParJacobian, compute_simm_mva_from_sensitivities,
    solve_anticipated_bsde_xva, solve_picard_reference_bsde_xva, try_compute_cg_xva_aad_greeks,
    try_compute_cg_xva_checkpointed_aad_greeks_with_ift,
    try_compute_cg_xva_simd_aad_greeks_with_ift,
};

fn rel_diff(a: f64, b: f64) -> f64 {
    (a - b).abs() / a.abs().max(b.abs()).max(1.0)
}

fn central_fd(f: impl Fn(f64) -> f64, x: f64, h: f64) -> f64 {
    (f(x + h) - f(x - h)) / (2.0 * h)
}

// ============================================================================
// Monolithic vs Checkpointed vs 8-Lane SIMD CG-XVA AAD + IFT
// ============================================================================

fn build_r14_cg_xva_system(
    ref_date: Date,
    usd_quotes: &[f64; 4],
    eur_quotes: &[f64; 4],
) -> (MultiCurveSystem, CgXvaMarketInputs<f64>) {
    let dc = DayCounter::Act365Fixed;
    let pillars_years = [1_i32, 2, 3, 5];
    let mut helpers: Vec<Box<dyn ql_curves::MultiCurveHelper>> = Vec::with_capacity(8);
    for (i, &yrs) in pillars_years.iter().enumerate() {
        let end = ref_date.add_months(yrs * 12, false);
        helpers.push(Box::new(DiscountedIrsMultiHelper::new(
            0,
            0,
            IrsSwapInstrument {
                start: ref_date,
                end,
                fixed_rate: usd_quotes[i],
                frequency: Frequency::Annual,
                day_counter: dc.clone(),
            },
        )));
    }
    for (i, &yrs) in pillars_years.iter().enumerate() {
        let end = ref_date.add_months(yrs * 12, false);
        helpers.push(Box::new(DiscountedIrsMultiHelper::new(
            1,
            1,
            IrsSwapInstrument {
                start: ref_date,
                end,
                fixed_rate: eur_quotes[i],
                frequency: Frequency::Annual,
                day_counter: dc.clone(),
            },
        )));
    }
    let sys = MultiCurveSystem::from_helpers(ref_date, 2, &helpers)
        .expect("bootstrap USD/EUR MultiCurveSystem");
    let to_zero = |ccy: &str, idx: usize| {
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
    let market = CgXvaMarketInputs {
        reference_date: ref_date,
        zero_curves: vec![to_zero("USD", 0), to_zero("EUR", 1)],
        ir_reversions: vec![0.05, 0.04],
        ir_vols: vec![0.011, 0.009],
        fx_spots: vec![1.10],
        fx_vols: vec![0.10],
        correlation: vec![
            vec![1.0, 0.35, -0.20],
            vec![0.35, 1.0, 0.25],
            vec![-0.20, 0.25, 1.0],
        ],
        cpty_hazard: CgXvaHazardCurveSpec {
            pillar_times: vec![1.0, 3.0, 5.0],
            hazard_rates: vec![0.018, 0.021, 0.024],
        },
        own_hazard: CgXvaHazardCurveSpec {
            pillar_times: vec![1.0, 3.0, 5.0],
            hazard_rates: vec![0.010, 0.012, 0.014],
        },
        lgd_counterparty: 0.60,
        lgd_own: 0.60,
        funding_borrow_spread: 0.0085,
        funding_lend_spread: 0.0025,
        im_funding_spread: 0.0040,
        csa_threshold: None,
    };
    (sys, market)
}

fn compare_slice(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "component count");
    checked_max_error(
        "relative difference",
        a.iter().zip(b).map(|(&x, &y)| rel_diff(x, y)),
    )
}

fn gradient_bundle_max_rel_diff(a: &CgXvaGradientBundle, b: &CgXvaGradientBundle) -> f64 {
    assert_eq!(
        a.d_zero_rates.len(),
        b.d_zero_rates.len(),
        "CG-XVA curve count"
    );
    let rates = a
        .d_zero_rates
        .iter()
        .zip(&b.d_zero_rates)
        .map(|(x, y)| compare_slice(x, y));
    let other = [
        compare_slice(&a.d_fx_spots, &b.d_fx_spots),
        compare_slice(&a.d_ir_vols, &b.d_ir_vols),
        compare_slice(&a.d_fx_vols, &b.d_fx_vols),
        compare_slice(&a.d_cpty_hazard_rates, &b.d_cpty_hazard_rates),
        compare_slice(&a.d_own_hazard_rates, &b.d_own_hazard_rates),
        rel_diff(a.d_funding_borrow_spread, b.d_funding_borrow_spread),
        rel_diff(a.d_funding_lend_spread, b.d_funding_lend_spread),
        rel_diff(a.d_im_funding_spread, b.d_im_funding_spread),
    ];
    checked_max_error("CG-XVA gradients", rates.chain(other))
}

fn valuation_max_rel_diff(a: &ql_xva::CgXvaValuation, b: &ql_xva::CgXvaValuation) -> f64 {
    assert_eq!(a.exposure_times, b.exposure_times);
    let cash =
        |v: &ql_xva::CgXvaValuation| [v.t0_mtm, v.cva, v.dva, v.fca, v.fba, v.mva, v.total_xva];
    compare_slice(&cash(a), &cash(b))
        .max(compare_slice(&a.discounted_epe, &b.discounted_epe))
        .max(compare_slice(&a.discounted_ene, &b.discounted_ene))
        .max(compare_slice(&a.dynamic_im_profile, &b.dynamic_im_profile))
}

pub fn benchmark_cg_xva_simd_checkpoint_ift_parity_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    const ID: &str = "r14_01_cg_xva_simd_checkpoint_ift_parity";
    const DESC: &str = "CG-XVA AAD: Monolithic Full-Tape vs 8-Lane SIMD Checkpointed + IFT";
    const TOL: f64 = 1e-8;
    let cfg = BenchConfig::one_per_sample(1, 5);
    if cfg.samples == 0 {
        return zero_sample_row(ID, DESC, TOL);
    }

    let ref_date = Date::from_ymd(2025, 1, 2).expect("valid date");
    let usd_quotes = [0.0420, 0.0405, 0.0390, 0.0380];
    let eur_quotes = [0.0285, 0.0275, 0.0265, 0.0260];
    let (sys, market) = build_r14_cg_xva_system(ref_date, &usd_quotes, &eur_quotes);
    let trades = vec![
        CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
            ccy_idx: 0,
            notional: 1_000_000.0,
            fixed_rate: 0.034,
            start_time: 0.0,
            payment_times: vec![0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
            accruals: vec![0.5; 6],
            is_payer: true,
        }),
        CgXvaTradeSpec::FxForward(CamFxForward::from_strike(1, 750_000.0, 1.06, 2.0, true)),
        CgXvaTradeSpec::ConstNotionalXccy(CamConstNotionalXccyFixedFloat {
            foreign_ccy_idx: 1,
            domestic_notional: 600_000.0,
            foreign_notional: 545_000.0,
            domestic_leg: XccyLegKind::Fixed { rate: 0.033 },
            foreign_leg: XccyLegKind::Floating { spread: 0.001 },
            start_time: 0.0,
            payment_times: vec![0.5, 1.0, 1.5, 2.0],
            accruals: vec![0.5; 4],
            receive_foreign_leg: true,
            exchange_initial_notional: true,
            exchange_final_notional: true,
        }),
    ];
    let exposure_times = vec![0.5, 1.0, 1.5, 2.0, 2.5];
    let n_paths = 32 * scale.clamp(1, 4);
    let cg_cfg = CgXvaConfig::default()
        .with_paths(n_paths)
        .with_seed(2026_1401);
    let pb = Some(CgXvaParPullback::discount_factors(&sys.sensitivity));

    let mut row = run_comparison_ordered(
        ID,
        DESC,
        cfg,
        TOL,
        reversed,
        || {
            let r = try_compute_cg_xva_aad_greeks(&cg_cfg, &market, &trades, &exposure_times)
                .expect("monolithic CG-XVA");
            black_box(r.valuation.total_xva)
        },
        || {
            let r = try_compute_cg_xva_simd_aad_greeks_with_ift(
                &cg_cfg,
                &market,
                &trades,
                &exposure_times,
                pb,
            )
            .expect("SIMD CG-XVA + IFT");
            black_box(r.valuation.total_xva)
        },
    );

    // Exhaustive 3-way parity: Monolithic vs Prefix-Checkpointed vs 8-Lane SIMD + IFT.
    let mono = try_compute_cg_xva_aad_greeks(&cg_cfg, &market, &trades, &exposure_times)
        .expect("monolithic parity");
    let ckpt = try_compute_cg_xva_checkpointed_aad_greeks_with_ift(
        &cg_cfg,
        &market,
        &trades,
        &exposure_times,
        pb,
    )
    .expect("checkpointed parity");
    let simd =
        try_compute_cg_xva_simd_aad_greeks_with_ift(&cg_cfg, &market, &trades, &exposure_times, pb)
            .expect("SIMD parity");

    assert!(
        simd.diagnostics.peak_tape_ops < mono.tape_ops,
        "8-lane SIMD peak tape ops ({}) must beat monolithic full tape ({})",
        simd.diagnostics.peak_tape_ops,
        mono.tape_ops
    );

    let p_ckpt = ckpt.par_quote_sensitivities.as_ref().expect("ckpt IFT");
    let p_simd = simd.par_quote_sensitivities.as_ref().expect("simd IFT");
    let n_quotes = usd_quotes.len() + eur_quotes.len();
    let mut errs = vec![
        valuation_max_rel_diff(&mono.valuation, &simd.valuation),
        valuation_max_rel_diff(&ckpt.valuation, &simd.valuation),
        gradient_bundle_max_rel_diff(&mono.cva_gradients, &simd.cva_gradients),
        gradient_bundle_max_rel_diff(&ckpt.cva_gradients, &simd.cva_gradients),
        gradient_bundle_max_rel_diff(&mono.total_xva_gradients, &simd.total_xva_gradients),
        gradient_bundle_max_rel_diff(&ckpt.total_xva_gradients, &simd.total_xva_gradients),
        gradient_bundle_max_rel_diff(&ckpt.t0_mtm_gradients, &simd.t0_mtm_gradients),
    ];
    for (a, b) in [
        (&p_ckpt.d_cva_d_par_quotes, &p_simd.d_cva_d_par_quotes),
        (
            &p_ckpt.d_total_xva_d_par_quotes,
            &p_simd.d_total_xva_d_par_quotes,
        ),
        (&p_ckpt.d_t0_mtm_d_par_quotes, &p_simd.d_t0_mtm_d_par_quotes),
    ] {
        assert_eq!(a.len(), n_quotes, "CG-XVA IFT quote count");
        errs.push(compare_slice(a, b));
    }

    // Independent re-bootstrapped central FD check on USD 2Y par quote.
    let h_q = 1e-6;
    let (mut u_up, mut u_dn) = (usd_quotes, usd_quotes);
    u_up[1] += h_q;
    u_dn[1] -= h_q;
    let (_, m_up) = build_r14_cg_xva_system(ref_date, &u_up, &eur_quotes);
    let (_, m_dn) = build_r14_cg_xva_system(ref_date, &u_dn, &eur_quotes);
    let v_up = ql_xva::try_evaluate_cg_xva(&cg_cfg, &m_up, &trades, &exposure_times)
        .expect("up")
        .total_xva;
    let v_dn = ql_xva::try_evaluate_cg_xva(&cg_cfg, &m_dn, &trades, &exposure_times)
        .expect("dn")
        .total_xva;
    let fd_par = (v_up - v_dn) / (2.0 * h_q);
    assert!(
        rel_diff(p_simd.d_total_xva_d_par_quotes[1], fd_par) < 1e-4,
        "IFT par quote pullback {} vs re-bootstrapped FD {fd_par}",
        p_simd.d_total_xva_d_par_quotes[1]
    );

    patch_row_parity(&mut row, checked_max_error(ID, errs.into_iter()));
    row
}

// ============================================================================
// FHS CCP Margin (EMIR APC) & ABSDE XVA + Dynamic SIMM MVA
// ============================================================================

fn build_r14_absde_spec(n_paths: usize) -> AnticipatedBsdeXvaSpec {
    let n_steps = 8_usize;
    let nt = n_steps + 1;
    let state_dim = 2_usize;
    let dt = 0.25_f64;
    let times: Vec<f64> = (0..nt).map(|k| k as f64 * dt).collect();
    let rng = PhiloxRng::new(0x1402_BEEF);
    let mut states = vec![0.0; nt * n_paths * state_dim];
    let mut clean_mtm = vec![0.0; nt * n_paths];
    let mut collateral = vec![0.0; nt * n_paths];
    let mut initial_margin = vec![0.0; nt * n_paths];
    let mut short_rates = vec![0.03; nt * n_paths];
    let bank_hazard_rates = vec![0.012; nt * n_paths];
    let mut cpty_hazard_rates = vec![0.022; nt * n_paths];

    for p in 0..n_paths {
        let (mut x1, mut x2) = (0.0_f64, 0.0_f64);
        for (k, &t) in times.iter().enumerate() {
            let rem = (2.0 - t).max(0.0);
            let idx = k * n_paths + p;
            states[idx * state_dim] = x1;
            states[idx * state_dim + 1] = x2;
            let v = rem * (4.0 + 160.0 * x1 + 12.0 * x2);
            clean_mtm[idx] = v;
            collateral[idx] = if v > 7.0 {
                v - 7.0
            } else if v < -7.0 {
                v + 7.0
            } else {
                0.0
            };
            initial_margin[idx] = 3.0 * rem.sqrt() * (1.0 + 0.2 * x2.abs());
            short_rates[idx] = (0.03 + 0.4 * x1).max(0.001);
            cpty_hazard_rates[idx] = (0.022 + 0.007 * x2.max(-1.5)).max(0.002);
            if k < n_steps {
                let z = rng.normal4(p as u64, k as u32);
                x1 = x1 * (-0.25 * dt).exp() + 0.012 * dt.sqrt() * z[0];
                x2 = x2 * (-0.60 * dt).exp()
                    + 0.25 * dt.sqrt() * (0.35 * z[0] + 0.9367496997597597 * z[1]);
            }
        }
    }
    AnticipatedBsdeXvaSpec {
        times,
        n_paths,
        state_dim,
        states,
        clean_mtm,
        collateral,
        initial_margin,
        short_rates,
        bank_hazard_rates,
        cpty_hazard_rates,
        bank_lgd: 0.60,
        cpty_lgd: 0.60,
        bilateral_default: false,
        borrowing_spread: 0.015,
        lending_spread: 0.004,
        im_funding_spread: 0.0085,
        hurdle_rate: 0.10,
        kva_confidence_alpha: 0.975,
        lookahead_steps_1y: 4,
        fungible_capital_offset: true,
        unhedged_clean_fraction: 0.10,
        polynomial_degree: 2,
        ridge_lambda: 1e-8,
        huber_epsilon: 1e-4,
        default_jump_seed: 0x1402_CAFE,
    }
}

fn build_r14_fhs_returns(n_obs: usize) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let rng = PhiloxRng::new(0x1402_F450);
    let mut live = Vec::with_capacity(n_obs);
    let mut stressed = Vec::with_capacity(40);
    for t in 0..n_obs {
        let z = rng.normal4(t as u64, 0);
        let r0 = 0.011 * z[0];
        let r1 = 0.009 * (0.45 * z[0] + 0.893_028_554_974_587_6 * z[1]);
        live.push(vec![r0, r1]);
    }
    for t in 0..40 {
        let z = rng.normal4((1000 + t) as u64, 1);
        stressed.push(vec![0.028 * z[0], 0.022 * (0.6 * z[0] + 0.8 * z[1])]);
    }
    (live, stressed)
}

fn build_r14_simm_configs() -> ([SimmRiskClassConfig; 6], ZeroToParJacobian) {
    let tenors = [0.5, 1.0, 2.0, 5.0];
    let zeros = [0.030, 0.032, 0.034, 0.037];
    let jac = ZeroToParJacobian::from_par_swap_zero_pillars(&tenors, &zeros, 2)
        .expect("IR zero-to-par Jacobian");
    let mut ir_intra = vec![vec![1.0; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            if i != j {
                ir_intra[i][j] = (-0.12 * (tenors[i] - tenors[j]).abs()).exp().max(0.40);
            }
        }
    }
    let single = |rw: f64, thr: f64| SimmRiskClassConfig {
        buckets: vec![SimmRiskClassBucketSpec {
            risk_weights: vec![rw],
            concentration_threshold: thr,
            intra_corr: vec![vec![1.0]],
        }],
        inter_bucket_corr: vec![vec![1.0]],
    };
    (
        [
            SimmRiskClassConfig {
                buckets: vec![SimmRiskClassBucketSpec {
                    risk_weights: vec![50.0; 4],
                    concentration_threshold: 250.0,
                    intra_corr: ir_intra,
                }],
                inter_bucket_corr: vec![vec![1.0]],
            },
            single(85.0, 50.0),
            single(140.0, 25.0),
            single(22.0, 120.0),
            single(18.0, 80.0),
            single(7.5, 400.0),
        ],
        jac,
    )
}

fn fhs_margin<T: Real>(
    live: &[Vec<f64>],
    stressed: &[Vec<f64>],
    weights: [T; 2],
) -> ql_xva::FhsMarginReport<T> {
    FhsCcpMarginModel::new(
        FhsCcpMarginConfig::default()
            .with_filter(VolFilterSpec::default())
            .with_quantile_method(QuantileMethod::HarrellDavis)
            .with_measure(MarginMeasure::ExpectedShortfall)
            .with_apc_tool(ApcTool::stressed_weight(
                T::from_f64(0.25),
                stressed.to_vec(),
            )),
        live.to_vec(),
    )
    .expect("FHS model")
    .evaluate(&weights)
    .expect("FHS eval")
}

fn simm_mva<T: Real>(
    risk_classes: &[SimmRiskClassConfig; 6],
    ir_jac: &ZeroToParJacobian,
    ir: impl Fn(f64, f64) -> T,
    fx_sens: T,
) -> T {
    let c = T::from_f64;
    let times = vec![0.25, 0.50, 1.00];
    let slice_sensitivities = times
        .iter()
        .enumerate()
        .map(|(i, _)| {
            let d = 1.0 - 0.15 * i as f64;
            [
                vec![ir(d, 4.), ir(d, 7.), ir(d, 10.), ir(d, 12.)],
                vec![c(1.5 * d)],
                vec![c(0.6 * d)],
                vec![c(3.2 * d)],
                vec![c(1.9 * d)],
                vec![fx_sens * d],
            ]
        })
        .collect();
    compute_simm_mva_from_sensitivities(&SimmMvaSensitivitySpec {
        ir_zero_to_par_jacobians: Some(vec![ir_jac.clone(); times.len()]),
        times,
        risk_classes: risk_classes.clone(),
        slice_sensitivities,
        risk_free_rate: c(0.03),
        cpty_hazard_rate: c(0.02),
        bank_hazard_rate: c(0.01),
        im_funding_spread: c(0.009),
    })
    .expect("SIMM MVA")
    .mva
}

pub fn benchmark_fhs_ccp_margin_and_absde_simm_mva_parity_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    const ID: &str = "r14_02_fhs_ccp_margin_and_absde_simm_mva_parity";
    const DESC: &str =
        "FHS CCP Margin (EMIR APC) + ABSDE XVA & Dynamic SIMM MVA: Picard/FD vs Single-Sweep/AD";
    const TOL: f64 = 1e-4;
    let cfg = BenchConfig::one_per_sample(1, 5);
    if cfg.samples == 0 {
        return zero_sample_row(ID, DESC, TOL);
    }

    let absde_spec = build_r14_absde_spec(256 * scale.clamp(1, 2));
    let (live_ret, stressed_ret) = build_r14_fhs_returns(120);
    let (simm_cfgs, ir_jac) = build_r14_simm_configs();

    let eval_fhs = |w0, w1| fhs_margin(&live_ret, &stressed_ret, [w0, w1]).apc_initial_margin;
    let eval_fhs_dual = || {
        fhs_margin(
            &live_ret,
            &stressed_ret,
            [Dual::<2>::variable(100., 0), Dual::variable(60., 1)],
        )
        .apc_initial_margin
    };
    // Keep the original grouping of scalar products and precomputed dual coefficients.
    let eval_simm_mva = |ir_scale: f64, fx_sens: f64| {
        simm_mva(
            &simm_cfgs,
            &ir_jac,
            |d, weight| ir_scale * d * weight,
            fx_sens,
        )
    };
    let eval_simm_mva_dual2 = || {
        let scale = Dual2::<2>::variable(1.25, 0);
        simm_mva(
            &simm_cfgs,
            &ir_jac,
            |d, weight| scale * (d * weight),
            Dual2::variable(11., 1),
        )
    };

    let h = 1e-4;
    let mut row = run_comparison_ordered(
        ID,
        DESC,
        cfg,
        TOL,
        reversed,
        || {
            let picard = solve_picard_reference_bsde_xva(&absde_spec, 8, 1e-10).expect("Picard");
            let fhs_val = eval_fhs(100.0, 60.0);
            let fhs_d0 = central_fd(|w| eval_fhs(w, 60.0), 100.0, h);
            let fhs_d1 = central_fd(|w| eval_fhs(100.0, w), 60.0, h);
            let mva_val = eval_simm_mva(1.25, 11.0);
            let mva_d0 = central_fd(|x| eval_simm_mva(x, 11.0), 1.25, h);
            let mva_d1 = central_fd(|y| eval_simm_mva(1.25, y), 11.0, h);
            black_box(picard.total_xva_t0 + fhs_val + fhs_d0 + fhs_d1 + mva_val + mva_d0 + mva_d1)
        },
        || {
            let absde = solve_anticipated_bsde_xva(&absde_spec).expect("ABSDE");
            let fhs_d = eval_fhs_dual();
            let mva_d = eval_simm_mva_dual2();
            black_box(
                absde.total_xva_t0
                    + fhs_d.val
                    + fhs_d.d[0]
                    + fhs_d.d[1]
                    + mva_d.val
                    + mva_d.d1[0]
                    + mva_d.d1[1],
            )
        },
    );

    // Hard componentwise parity checks.
    let picard = solve_picard_reference_bsde_xva(&absde_spec, 8, 1e-10).expect("Picard");
    let absde = solve_anticipated_bsde_xva(&absde_spec).expect("ABSDE");
    let ca_decomp = absde.cva_t0 - absde.dva_t0 + absde.fca_t0 - absde.fba_t0 + absde.mva_t0;
    let fhs_rep = fhs_margin(&live_ret, &stressed_ret, [100., 60.]);
    let euler_sum: f64 = fhs_rep.euler_allocations.iter().sum();
    let fhs_d = eval_fhs_dual();
    let mva_d = eval_simm_mva_dual2();
    let fhs_fd0 = central_fd(|w| eval_fhs(w, 60.0), 100.0, h);
    let fhs_fd1 = central_fd(|w| eval_fhs(100.0, w), 60.0, h);
    let mva_fd0 = central_fd(|x| eval_simm_mva(x, 11.0), 1.25, h);
    let mva_fd1 = central_fd(|y| eval_simm_mva(1.25, y), 11.0, h);
    let h2 = 5e-3;
    let mva_0 = eval_simm_mva(1.25, 11.0);
    let mva_fd_d00 =
        (eval_simm_mva(1.25 + h2, 11.0) - 2.0 * mva_0 + eval_simm_mva(1.25 - h2, 11.0)) / (h2 * h2);

    let mva_fd_d11 =
        (eval_simm_mva(1.25, 11. + h2) - 2. * mva_0 + eval_simm_mva(1.25, 11. - h2)) / (h2 * h2);
    let mva_fd_d01 = (eval_simm_mva(1.25 + h2, 11. + h2)
        - eval_simm_mva(1.25 + h2, 11. - h2)
        - eval_simm_mva(1.25 - h2, 11. + h2)
        + eval_simm_mva(1.25 - h2, 11. - h2))
        / (4. * h2 * h2);
    let components = |r: &ql_xva::AnticipatedBsdeXvaReport| {
        [
            r.cva_t0, r.dva_t0, r.fca_t0, r.fba_t0, r.fva_t0, r.mva_t0, r.ec_t0,
        ]
    };
    let errs = [
        compare_slice(&components(&absde), &components(&picard)),
        compare_slice(&absde.mean_ca_profile, &picard.mean_ca_profile),
        compare_slice(&absde.mean_kva_profile, &picard.mean_kva_profile),
        compare_slice(&absde.mean_ec_profile, &picard.mean_ec_profile),
        rel_diff(absde.ca_t0, picard.ca_t0),
        rel_diff(absde.kva_t0, picard.kva_t0),
        rel_diff(absde.total_xva_t0, picard.total_xva_t0),
        rel_diff(absde.ca_t0, ca_decomp),
        rel_diff(euler_sum, fhs_rep.apc_initial_margin),
        rel_diff(fhs_d.val, fhs_rep.apc_initial_margin),
        compare_slice(&fhs_rep.marginal_im, &fhs_d.d),
        compare_slice(
            &fhs_rep.euler_allocations,
            &[100. * fhs_d.d[0], 60. * fhs_d.d[1]],
        ),
        rel_diff(mva_d.val, mva_0),
        rel_diff(fhs_d.d[0], fhs_fd0),
        rel_diff(fhs_d.d[1], fhs_fd1),
        rel_diff(mva_d.d1[0], mva_fd0),
        rel_diff(mva_d.d1[1], mva_fd1),
        rel_diff(mva_d.d2[0][0], mva_fd_d00),
        rel_diff(mva_d.d2[0][1], mva_fd_d01),
        rel_diff(mva_d.d2[1][0], mva_fd_d01),
        rel_diff(mva_d.d2[1][1], mva_fd_d11),
    ];
    patch_row_parity(&mut row, checked_max_error(ID, errs.into_iter()));
    row
}

// ============================================================================
// rBergomi Turbo, SigVol, Bass LV & Multi-Period / SPX-VIX MOT
// ============================================================================

fn lift_joint_marginals<T: Real>(m: &JointSpxVixMarginals<f64>, tau: T) -> JointSpxVixMarginals<T> {
    let c = T::from_f64;
    JointSpxVixMarginals {
        spx_t1: DiscreteMarginal {
            support: m.spx_t1.support.iter().copied().map(c).collect(),
            probabilities: m.spx_t1.probabilities.iter().copied().map(c).collect(),
        },
        vix_t1: DiscreteMarginal {
            support: m.vix_t1.support.iter().copied().map(c).collect(),
            probabilities: m.vix_t1.probabilities.iter().copied().map(c).collect(),
        },
        spx_t2: DiscreteMarginal {
            support: m.spx_t2.support.iter().copied().map(c).collect(),
            probabilities: m.spx_t2.probabilities.iter().copied().map(c).collect(),
        },
        tau,
        carry_factor: c(m.carry_factor),
    }
}

fn rbergomi_strip<T: Real>(hurst: T, eta: T, cfg: &RbergomiTurboConfig) -> T {
    let c = T::from_f64;
    let params = TurboRoughBergomiParams {
        xi0_curve: ForwardVarianceCurve::try_piecewise(vec![0.25, 0.5], vec![c(0.036), c(0.044)])
            .expect("xi0 curve"),
        eta,
        rho: c(-0.75),
        hurst,
    };
    let res = try_price_rbergomi_turbo_strip(
        c(100.0),
        &[c(95.0), c(100.0), c(105.0)],
        c(0.5),
        c(0.03),
        c(0.01),
        &params,
        true,
        cfg,
    )
    .expect("rBergomi strip");
    res.prices.into_iter().fold(T::zero(), |a, b| a + b)
}

fn sigvol_strip<T: Real>(c0: T, c1: T) -> T {
    let c = T::from_f64;
    let pure = PureOuPolynomialVolModel {
        coeffs: vec![c0, c1, c(0.02)],
        lambda: c(2.0),
        eta: c(0.45),
        rho: c(-0.70),
    };
    let res = pure
        .try_price_vix_strip_gauss_hermite(
            c(0.25),
            c(1.0 / 12.0),
            &[c(0.18), c(0.22), c(0.26)],
            c((-0.03 * 0.25_f64).exp()),
            1.0,
            1e-3,
        )
        .expect("SigVol GH VIX");
    res.vix_future + res.call_prices.into_iter().fold(T::zero(), |a, b| a + b)
}

fn bridge_value<T: Real>(marginals: JointSpxVixMarginals<T>, epsilon: T) -> T {
    solve_joint_spx_vix_schrodinger_bridge(&JointSpxVixBridgeSpec {
        marginals,
        prior: JointSpxVixPrior::LognormalTransition,
        epsilon,
        max_iterations: 150,
        tolerance: 1e-11,
    })
    .expect("SPX-VIX bridge")
    .objective_value
}

fn bass_marks<T: Real>(cfg: &BassCalibrationConfig, vol_a: T, vol_b: T) -> (T, T) {
    let c = T::from_f64;
    let slices = [
        BassMarginalSlice::FlatVol {
            expiry: c(0.25),
            vol: vol_a,
        },
        BassMarginalSlice::FlatVol {
            expiry: c(0.50),
            vol: vol_b,
        },
    ];
    let surf = BassLocalVolSurface::calibrate(c(100.), &slices, cfg).expect("Bass LV");
    (
        surf.local_vol(c(0.37), c(100.)).expect("local vol"),
        surf.price_forward_start_call(0, 1, T::one())
            .expect("fwd start"),
    )
}

pub fn benchmark_rbergomi_sigvol_bass_and_spx_vix_mot_parity_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    const ID: &str = "r14_03_rbergomi_sigvol_bass_and_spx_vix_mot_parity";
    const DESC: &str = "rBergomi FFT/AD + SigVol + Bass LV + SPX-VIX MOT: Direct/FD vs FFT/IFT-AD";
    const TOL: f64 = 1e-4;
    let cfg = BenchConfig::one_per_sample(1, 5);
    if cfg.samples == 0 {
        return zero_sample_row(ID, DESC, TOL);
    }

    // 1. Volterra FFT vs Direct convolution + rBergomi Turbo Hurst AD.
    let n_volt = 512 * scale.clamp(1, 2);
    let shocks: Vec<f64> = (0..n_volt)
        .map(|i| (i as f64 * 0.37 + 0.5).sin() * 1.3)
        .collect();
    let rb_cfg = RbergomiTurboConfig {
        n_steps: 16,
        n_paths: 64,
        seed: 1403,
        ad_mode: ControlVariateAdMode::DifferentiableAlpha,
        compute_implied_vols: false,
    };
    let eval_rbergomi = |h: f64, e: f64| rbergomi_strip(h, e, &rb_cfg);
    let eval_rbergomi_dual = || {
        rbergomi_strip(
            Dual::<2>::variable(0.10, 0),
            Dual::variable(1.6, 1),
            &rb_cfg,
        )
    };

    // 2. Signature-based stochastic vol with Gauss-Hermite integration.
    let eval_sigvol_gh = sigvol_strip::<f64>;
    let eval_sigvol_gh_dual =
        || sigvol_strip(Dual::<2>::variable(0.18, 0), Dual::variable(0.14, 1));

    // 3. Bass Local Vol surface calibration + forward-start pricing + Dual<2> AD.
    let bass_cfg = BassCalibrationConfig::default();
    let eval_bass = |s0: f64, s1: f64| {
        let (lv, call) = bass_marks(&bass_cfg, s0, s1);
        lv + call
    };
    let eval_bass_dual = || {
        bass_marks(
            &bass_cfg,
            Dual::<2>::variable(0.24, 0),
            Dual::variable(0.24, 1),
        )
    };

    // 4. Joint SPX-VIX Schrödinger bridge + IFT AD wrt `epsilon`.
    let (joint_marg, _) = build_two_regime_spx_vix_marginals(&TwoRegimeSpxVixSpec {
        forward_t1: 100.0,
        t1: 0.25,
        tau: 30.0 / 365.0,
        carry_factor: 1.0,
        spx_t1_vol: 0.18,
        n_spx_t1: 4,
        vix_levels: vec![0.15, 0.23, 0.33],
        spot_vol_leverage: -0.9,
        n_spx_t2: 9,
        spx_t2_z_max: 4.2,
    })
    .expect("two-regime SPX-VIX marginals");
    let eval_spx_vix = |eps| bridge_value(joint_marg.clone(), eps);
    let eval_spx_vix_dual = || {
        bridge_value(
            lift_joint_marginals(&joint_marg, Dual::from_value(joint_marg.tau)),
            Dual::<1>::variable(1., 0),
        )
    };

    let h = 1e-5;
    let mut row = run_comparison_ordered(
        ID,
        DESC,
        cfg,
        TOL,
        reversed,
        || {
            let direct = try_volterra_far_field_direct_convolve(0.10, &shocks).expect("direct");
            let rb_d0 = central_fd(|hh| eval_rbergomi(hh, 1.6), 0.10, h);
            let rb_d1 = central_fd(|ee| eval_rbergomi(0.10, ee), 1.6, h);
            let sv_d0 = central_fd(|c0| eval_sigvol_gh(c0, 0.14), 0.18, h);
            let sv_d1 = central_fd(|c1| eval_sigvol_gh(0.18, c1), 0.14, h);
            let bl_d0 = central_fd(|s0| eval_bass(s0, 0.24), 0.24, h);
            let bl_d1 = central_fd(|s1| eval_bass(0.24, s1), 0.24, h);
            let mot_d0 = central_fd(eval_spx_vix, 1.0, h);
            black_box(
                direct.iter().sum::<f64>() + rb_d0 + rb_d1 + sv_d0 + sv_d1 + bl_d0 + bl_d1 + mot_d0,
            )
        },
        || {
            let fft = try_volterra_far_field_fft_convolve(0.10, &shocks).expect("FFT");
            let rb = eval_rbergomi_dual();
            let sv = eval_sigvol_gh_dual();
            let (lv, call) = eval_bass_dual();
            let bl = lv + call;
            let mot = eval_spx_vix_dual();
            black_box(
                fft.iter().sum::<f64>()
                    + rb.d[0]
                    + rb.d[1]
                    + sv.d[0]
                    + sv.d[1]
                    + bl.d[0]
                    + bl.d[1]
                    + mot.d[0],
            )
        },
    );

    // Independent mathematical & multi-period MOT parity checks.
    let direct = try_volterra_far_field_direct_convolve(0.10, &shocks).expect("direct");
    let fft = try_volterra_far_field_fft_convolve(0.10, &shocks).expect("FFT");
    let volt_err = max_abs_diff("volterra_fft", &direct, &fft);
    let rb = eval_rbergomi_dual();
    let sv = eval_sigvol_gh_dual();
    let (lv, call) = eval_bass_dual();
    let bl = lv + call;
    let mot = eval_spx_vix_dual();

    // Exercise SignaturePathBank + SignatureVolModel SPX & VIX strip evaluation too.
    let bank = SignaturePathBank::try_simulate_uniform(2.0, 0.45, 0.25, 16, 64, 1, 1403)
        .expect("sig path bank");
    let pure_f64 = PureOuPolynomialVolModel {
        coeffs: vec![0.18, 0.14],
        lambda: 2.0,
        eta: 0.45,
        rho: -0.70,
    };
    let sig_mdl = SignatureVolModel {
        ell: pure_f64.to_signature_ell(1).expect("ell"),
        rho: -0.70,
        lambda: 2.0,
        eta: 0.45,
        level: 1,
    };
    let spx_rt = try_price_spx_strip(&sig_mdl, &bank, 100.0, 0.03, 0.01, 0.25, &[95.0, 105.0])
        .expect("SigVol SPX");
    let vix_mc = try_price_vix_strip(
        &sig_mdl,
        &bank,
        0.25,
        1.0 / 12.0,
        &[0.18, 0.22],
        (-0.03 * 0.25_f64).exp(),
        1.0,
        0.0,
    )
    .expect("SigVol VIX MC");
    assert!(spx_rt.call_prices.iter().all(|v| v.is_finite() && *v > 0.0));
    assert!(vix_mc.vix_future.is_finite() && vix_mc.vix_future > 0.0);

    // Check Bass flat-vol recovery vs Black-76 and 2-period MOT LP certification.
    let bs_fs = black76_undiscounted(1.0, 1.0, 0.24, 0.25, true);
    // sigma_fwd^2 = 2 sigma_b^2 - sigma_a^2. The normalized ATM
    // Black call has forward vega sqrt(dt) phi(sigma_fwd sqrt(dt) / 2).
    let vega = 0.5 * (0.24_f64 * 0.5 / 2.).norm_pdf();
    let bass_fs_err = ((bl.val - 0.24) - bs_fs).abs();
    let m1 = DiscreteMarginal {
        support: vec![90.0, 100.0, 110.0],
        probabilities: vec![0.25, 0.50, 0.25],
    };
    let m2 = DiscreteMarginal {
        support: vec![75.0, 90.0, 100.0, 110.0, 125.0],
        probabilities: vec![0.12, 0.23, 0.30, 0.23, 0.12],
    };
    let mot_bounds = solve_multiperiod_mot_bounds(
        &MultiPeriodMotSpec {
            marginals: vec![m1, m2],
            epsilon: 0.5,
            max_iterations: 150,
            tolerance: 1e-10,
            certify_lp: true,
        },
        &MultiPeriodMotPayoff::ForwardStartCall {
            start_period: 0,
            end_period: 1,
            rel_strike: 1.0,
        },
    )
    .expect("2-period MOT bounds");
    assert!(mot_bounds.entropic_lower_bound <= mot_bounds.entropic_upper_bound + 1e-9);
    let lp = mot_bounds.lp_certification.expect("LP certification");
    assert!(lp.exact_lower_bound <= lp.exact_upper_bound + 1e-9);

    let errs = [
        volt_err,
        bass_fs_err,
        // Exact extrema of (S2/S1 - 1)+ by enumerating the 9-column bases
        // of the 3x5 transport constraints (marginals and row means).
        (lp.exact_lower_bound - 193. / 6600.).abs(),
        (lp.exact_upper_bound - 481. / 8250.).abs(),
        // Zero extra payoff makes the objective epsilon * min(KL).
        rel_diff(mot.val, mot.d[0]),
        (lv.val - 0.24).abs(),
        (call.val - bs_fs).abs(),
        compare_slice(&lv.d, &[-1., 2.]),
        compare_slice(&call.d, &[-vega, 2. * vega]),
        rel_diff(rb.val, eval_rbergomi(0.10, 1.6)),
        rel_diff(sv.val, eval_sigvol_gh(0.18, 0.14)),
        rel_diff(mot.val, eval_spx_vix(1.0)),
        rel_diff(rb.d[0], central_fd(|hh| eval_rbergomi(hh, 1.6), 0.10, h)),
        rel_diff(rb.d[1], central_fd(|ee| eval_rbergomi(0.10, ee), 1.6, h)),
        rel_diff(sv.d[0], central_fd(|c0| eval_sigvol_gh(c0, 0.14), 0.18, h)),
        rel_diff(sv.d[1], central_fd(|c1| eval_sigvol_gh(0.18, c1), 0.14, h)),
        rel_diff(bl.d[0], central_fd(|s0| eval_bass(s0, 0.24), 0.24, h)),
        rel_diff(bl.d[1], central_fd(|s1| eval_bass(0.24, s1), 0.24, h)),
        rel_diff(mot.d[0], central_fd(eval_spx_vix, 1.0, h)),
    ];
    patch_row_parity(&mut row, checked_max_error(ID, errs.into_iter()));
    row
}

// ============================================================================
// Hawkes Contagion, SV-Cheyette, RFR Spike-Hike & Factor Lévy
// ============================================================================

pub fn benchmark_hawkes_sv_cheyette_spike_hike_and_factor_levy_parity_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    const ID: &str = "r14_04_hawkes_sv_cheyette_spike_hike_and_factor_levy_parity";
    const DESC: &str =
        "Hawkes CDO + SV-Cheyette + RFR Spike-Hike + Factor-Levy Spread: GL/FD vs FFT/Mix/AD";
    const TOL: f64 = 1e-4;
    let cfg = BenchConfig::one_per_sample(1, 5);
    if cfg.samples == 0 {
        return zero_sample_row(ID, DESC, TOL);
    }

    // 1. Self-exciting Hawkes + macro dynamic contagion expected tranche losses.
    fn hawkes<T: Real>(initial_intensity: T, self_excitation: T) -> HawkesContagionParams<T> {
        let c = T::from_f64;
        HawkesContagionParams {
            initial_intensity,
            mean_reversion: c(1.4),
            baseline: PiecewiseBaselineIntensity::constant(c(1.2)),
            self_excitation,
            loss_distribution: HawkesJumpDistribution::Exponential { mean: c(0.012) },
            ext_arrival_rate: c(0.25),
            ext_excitation: c(0.30),
            ext_shock_distribution: HawkesJumpDistribution::Fixed { loss: c(1.0) },
        }
    }
    let hawkes_cfg = HawkesFourierConfig::default();
    let tranches = [(0.0, 0.03), (0.03, 0.07)];
    let eval_hawkes = |lam0: f64, delta_self: f64| -> f64 {
        hawkes_expected_tranche_losses_batch(&hawkes(lam0, delta_self), 3.0, &tranches, hawkes_cfg)
            .expect("Hawkes tranches")
            .into_iter()
            .sum()
    };
    let eval_hawkes_dual = || -> Dual<2> {
        let c = Dual::from_value;
        hawkes_expected_tranche_losses_batch(
            &hawkes(Dual::variable(1.5, 0), Dual::variable(0.45, 1)),
            3.0,
            &tranches.map(|(a, d)| (c(a), c(d))),
            hawkes_cfg,
        )
        .expect("Hawkes Dual tranches")
        .into_iter()
        .fold(Dual::zero(), |a, b| a + b)
    };

    // 2. Displaced-skew SV-Cheyette European swaption strip + AD.
    let ref_date = Date::from_ymd(2025, 1, 2).expect("date");
    let flat_f64 = FlatForwardCurve::new(ref_date, 0.035);
    let swap_times: Vec<f64> = (0..=4).map(|i| 1.0 + i as f64).collect();
    let strikes = [0.030, 0.035, 0.040];
    let cheyette_strip = |sig_r, eps_v, payer| {
        let mdl = SvCheyetteModel::new_constant(0.04, sig_r, 15.0, 1.2, eps_v, -0.45, 10.0);
        price_sv_cheyette_european_swaption_strip(
            &mdl,
            &flat_f64,
            1_000.0,
            1.0,
            &swap_times,
            &strikes,
            payer,
        )
        .expect("SV-Cheyette strip")
    };
    let eval_cheyette = |sig_r, eps_v| {
        cheyette_strip(sig_r, eps_v, true)
            .1
            .into_iter()
            .sum::<f64>()
    };
    let eval_cheyette_dual = || -> Dual<2> {
        let c = Dual::from_value;
        let flat_d = FlatForwardCurve::new(ref_date, c(0.035));
        let mdl = SvCheyetteModel::new_constant(
            c(0.04),
            Dual::variable(0.0085, 0),
            c(15.0),
            c(1.2),
            Dual::variable(0.55, 1),
            c(-0.45),
            10.0,
        );
        let (_, payers) = price_sv_cheyette_european_swaption_strip(
            &mdl,
            &flat_d,
            c(1_000.0),
            1.0,
            &swap_times,
            &strikes.map(c),
            true,
        )
        .expect("SV-Cheyette Dual strip");
        payers.into_iter().fold(Dual::zero(), |a, b| a + b)
    };

    // 3. Multi-meeting RFR Spike-Hike compounded caplet strip (Mixture vs Fourier + AD).
    let sh_strikes = [0.030, 0.035, 0.040, 0.045];
    fn spike_model<T: Real>(sigma: T) -> SpikeHikeModel<T> {
        let c = T::from_f64;
        let meetings = vec![
            MeetingJump::new(0.15, vec![(c(0.35), c(0.0)), (c(0.65), c(0.0025))])
                .expect("meeting 1"),
            MeetingJump::new(0.40, vec![(c(0.55), c(0.0)), (c(0.45), c(0.0025))])
                .expect("meeting 2"),
        ];
        SpikeHikeModel::new(c(0.25), sigma, c(0.035), meetings, vec![], None).expect("SpikeHike")
    }
    let eval_spike_mix = |sigma: f64| -> f64 {
        spike_model(sigma)
            .price_compounded_caplet_strip_fitted(
                &flat_f64,
                0.50,
                0.75,
                &sh_strikes,
                10_000.0,
                true,
            )
            .expect("SpikeHike mix")
            .into_iter()
            .sum()
    };
    let eval_spike_fourier = |sigma: f64| -> f64 {
        let mdl = spike_model(sigma);
        sh_strikes
            .iter()
            .map(|&k| {
                mdl.price_compounded_caplet_fourier_fitted(&flat_f64, 0.50, 0.75, k, 10_000.0, true)
                    .expect("SpikeHike Fourier")
            })
            .sum()
    };
    let eval_spike_dual = || -> Dual<1> {
        let c = Dual::from_value;
        let flat_d = FlatForwardCurve::new(ref_date, c(0.035));
        let mdl = spike_model(Dual::variable(0.011, 0));
        mdl.price_compounded_caplet_strip_fitted(
            &flat_d,
            0.50,
            0.75,
            &sh_strikes.map(c),
            c(10_000.0),
            true,
        )
        .expect("SpikeHike Dual mix")
        .into_iter()
        .fold(Dual::zero(), |a, b| a + b)
    };

    // 4. Factor-Lévy Hurd-Zhou 2D-FFT grid vs 2D Gauss-Legendre spread pricing + Margrabe AD.
    let merton_z = MertonJumpDiffusion {
        sigma: 0.16,
        lambda_j: 0.6,
        mu_j: -0.05,
        delta_j: 0.12,
    };
    let merton_y1 = MertonJumpDiffusion {
        sigma: 0.14,
        lambda_j: 0.3,
        mu_j: -0.03,
        delta_j: 0.10,
    };
    let merton_y2 = MertonJumpDiffusion {
        sigma: 0.15,
        lambda_j: 0.3,
        mu_j: -0.04,
        delta_j: 0.10,
    };
    let levy_2d = FactorLevyProcess2D::single_factor(
        merton_z,
        [0.85, 0.75],
        [merton_y1, merton_y2],
        0.03,
        [0.01, 0.01],
    )
    .expect("FactorLevy2D");
    let quad_cfg = HurdZhouQuadConfig {
        min_panels: 4,
        max_panels: 16,
        tail_tol: 1e-12,
        ..HurdZhouQuadConfig::default()
    };
    let u_max = 48.0_f64;
    let dx_fft = std::f64::consts::PI / u_max;
    let center_x = [(112.0_f64 / 15.0).ln(), (100.0_f64 / 15.0).ln()];
    let fft_cfg = HurdZhouFftConfig {
        fft_power_of_two: 8,
        u_max,
        center_x,
        dx: None,
        ..HurdZhouFftConfig::default()
    };
    let spreads: Vec<_> = (0..(4 + 2 * scale.min(3)))
        .map(|i| SpreadOptionSpec {
            spot1: 15.0 * (center_x[0] + (i as f64 - 2.0) * dx_fft).exp(),
            spot2: 100.0,
            weight1: 1.0,
            weight2: 1.0,
            strike: 15.0,
            expiry: 0.75,
            option_type: OptionType::Call,
        })
        .collect();
    let quadrature =
        |spec: &SpreadOptionSpec| price_spread_hurd_zhou(&levy_2d, spec, &quad_cfg).expect("HZ GL");

    let h = 1e-5;
    let h_sig = 1e-6;
    let mut row = run_comparison_ordered(
        ID,
        DESC,
        cfg,
        TOL,
        reversed,
        || {
            let hk_d0 = central_fd(|l| eval_hawkes(l, 0.45), 1.5, h);
            let hk_d1 = central_fd(|d| eval_hawkes(1.5, d), 0.45, h);
            let ch_d0 = 1e-4 * central_fd(|s| eval_cheyette(s, 0.55), 0.0085, h_sig);
            let ch_d1 = 1e-2 * central_fd(|e| eval_cheyette(0.0085, e), 0.55, h);
            let sh_val = 1e-2 * eval_spike_fourier(0.011);
            let sh_d0 = 1e-4 * central_fd(eval_spike_mix, 0.011, h_sig);
            let hz_sum: f64 = 1e-2 * spreads.iter().map(quadrature).sum::<f64>();
            black_box(hk_d0 + hk_d1 + ch_d0 + ch_d1 + sh_val + sh_d0 + hz_sum)
        },
        || {
            let hk = eval_hawkes_dual();
            let ch = eval_cheyette_dual();
            let sh = eval_spike_dual();
            let grid = price_spread_hurd_zhou_fft_grid(&levy_2d, 0.75, &fft_cfg).expect("HZ FFT");
            let hz_sum: f64 = 1e-2
                * spreads
                    .iter()
                    .map(|spec| {
                        grid.price_spread(spec, GridInterpolation::Bicubic)
                            .expect("HZ FFT interp")
                    })
                    .sum::<f64>();
            black_box(
                hk.d[0]
                    + hk.d[1]
                    + 1e-4 * ch.d[0]
                    + 1e-2 * ch.d[1]
                    + 1e-2 * sh.val
                    + 1e-4 * sh.d[0]
                    + hz_sum,
            )
        },
    );

    // Componentwise parity checks across all 4 engines.
    let hk = eval_hawkes_dual();
    let ch = eval_cheyette_dual();
    let sh = eval_spike_dual();
    let sh_fourier = eval_spike_fourier(0.011);

    // Check Hawkes analytical moments and SV-Cheyette put-call parity + CMS evaluation.
    let mom = hawkes_analytical_moments(&hawkes(1.5, 0.45), 3.0).expect("Hawkes moments");
    assert!(mom.expected_cumulative_loss.is_finite() && mom.expected_cumulative_loss > 0.0);
    assert!(mom.variance_cumulative_loss.is_finite() && mom.variance_cumulative_loss > 0.0);

    let (_, receivers) = cheyette_strip(0.0085, 0.55, false);
    let (proj, payers) = cheyette_strip(0.0085, 0.55, true);
    assert_eq!(payers.len(), strikes.len());
    assert_eq!(receivers.len(), strikes.len());
    let pcp_err = checked_max_error(
        ID,
        strikes.iter().enumerate().map(|(i, &k)| {
            ((payers[i] - receivers[i]) - 1_000.0 * proj.annuity * (proj.forward_swap_rate - k))
                .abs()
                / 1_000.0
        }),
    );
    let mdl_ch = SvCheyetteModel::new_constant(0.04, 0.0085, 15.0, 1.2, 0.55, -0.45, 10.0);
    let cms_rep = price_sv_cheyette_cms_and_spread(
        &mdl_ch,
        &flat_f64,
        &SvCheyetteCmsSpec::single_rate(1_000.0, 1.0, 1.5, 0.5, swap_times.clone(), 0.035, true),
        &SvCheyetteAdiConfig {
            n_x: 25,
            n_v: 9,
            time_steps_per_year: 8,
            ..SvCheyetteAdiConfig::default()
        },
    )
    .expect("SV-Cheyette CMS");
    assert!(
        cms_rep.cms_coupon_pv.is_finite()
            && cms_rep.option_pv.is_finite()
            && cms_rep.option_pv > 0.0
    );

    let grid = price_spread_hurd_zhou_fft_grid(&levy_2d, 0.75, &fft_cfg).expect("HZ FFT");
    let hz_err = checked_max_error(
        ID,
        spreads.iter().map(|spec| {
            let fft = grid
                .price_spread(spec, GridInterpolation::Bicubic)
                .expect("HZ FFT");
            rel_diff(quadrature(spec), fft)
        }),
    );
    let exch =
        price_exchange_levy_margrabe(&levy_2d, 105.0, 100.0, 1.0, 1.0, 0.75, OptionType::Call)
            .expect("Margrabe exchange");
    assert!(exch.is_finite() && exch > 0.0);

    let errs = [
        rel_diff(hk.val, eval_hawkes(1.5, 0.45)),
        rel_diff(ch.val, payers.iter().sum()),
        rel_diff(hk.d[0], central_fd(|l| eval_hawkes(l, 0.45), 1.5, h)),
        rel_diff(hk.d[1], central_fd(|d| eval_hawkes(1.5, d), 0.45, h)),
        rel_diff(
            ch.d[0],
            central_fd(|s| eval_cheyette(s, 0.55), 0.0085, h_sig),
        ),
        rel_diff(ch.d[1], central_fd(|e| eval_cheyette(0.0085, e), 0.55, h)),
        pcp_err,
        rel_diff(sh.val, sh_fourier),
        rel_diff(sh.d[0], central_fd(eval_spike_mix, 0.011, h_sig)),
        hz_err,
    ];
    patch_row_parity(&mut row, checked_max_error(ID, errs.into_iter()));
    row
}

// ============================================================================
// 8-Lane SIMD LSMC/Autocall, MLMC Greeks, Sig-Hedging & Queue LOB
// ============================================================================

fn mlmc_call<T: Real>(spot: T, vol: T, allocation: &MlmcFixedAllocation) -> T {
    let c = T::from_f64;
    let sp = GbmBasketMlmcSpec::single_asset(
        spot,
        vol,
        c(0.01),
        c(0.04),
        c(0.5),
        4,
        GbmScheme::AntitheticMilstein,
    );
    try_price_gbm_mlmc_real(
        &sp,
        &MlmcPayoff::EuropeanCall { strike: c(100.) },
        MlmcDiscontinuousMethod::PathwiseAndFirstStepLrm,
        allocation,
    )
    .expect("MLMC")
}

fn eval_sig_ift<T: Real>(spot: T, cost: T) -> T {
    let c = T::from_f64;
    let spec = SignatureHedgingIftSpec {
        spot,
        vol: c(0.22),
        rate: c(0.02),
        dividend: c(0.0),
        maturity: c(0.25),
        strike: c(100.0),
        proportional_cost: cost,
        quadratic_impact: c(0.01),
        risk_aversion: c(0.35),
        payoff_kind: IftPayoffKind::EuropeanCall,
        risk_kind: IftRiskKind::Entropic,
        cost_basis: ProportionalCostBasis::Notional,
        terminal_liquidation: true,
        smoothing_eps: 0.02,
        payoff_smoothing_eps: 0.25,
        basis: SignatureHedgingBasis::TruncatedSignature,
        truncation_level: 2,
        policy_mode: SignaturePolicyMode::SharedWeights,
        recurrent_inertia: 0.0,
        baseline_mode: IndifferenceBaselineMode::ZeroHedge,
        ridge_lambda: 1e-4,
        grad_tol: 1e-10,
        max_newton_iters: 40,
        svd_rel_tol: 1e-12,
        n_steps: 4,
        n_paths: 96,
        antithetic: true,
        seed: 140_504,
    };
    try_solve_signature_hedging_ift(&spec)
        .expect("signature IFT")
        .indifference_price
}

fn queue_model<T: Real>(bid_arrival: T, ask_market: T) -> QueueReactiveModelI<T> {
    let c = T::from_f64;
    QueueReactiveModelI::constant_rates(
        6,
        QueueLevelIntensities::new(bid_arrival, c(0.9), c(1.1)),
        QueueLevelIntensities::new(c(1.2), c(0.8), ask_market),
    )
    .expect("LOB model")
}

fn lob_marks<T: Real>(bid_arrival: T, ask_market: T) -> [T; 2] {
    let model = queue_model(bid_arrival, ask_market);
    let mv = try_mid_price_move_analytics_model_i(&model).expect("LOB move");
    [
        mv.up_move_probability(3, 3).expect("u(3,3)"),
        mv.expected_time_to_move(3, 3).expect("t(3,3)"),
    ]
}

fn compare_market_greeks(a: &SimdMultiAssetGreeks, b: &SimdMultiAssetGreeks) -> f64 {
    let mut errors = vec![
        compare_slice(&a.deltas, &b.deltas),
        compare_slice(&a.total_vegas, &b.total_vegas),
        compare_slice(&a.bucketed_rhos, &b.bucketed_rhos),
        rel_diff(a.total_rho, b.total_rho),
        compare_slice(&a.dividend_sensitivities, &b.dividend_sensitivities),
        compare_slice(&a.cegas, &b.cegas),
    ];
    for g in [a, b] {
        assert_eq!(g.deltas.len(), 3);
        assert_eq!(g.dividend_sensitivities.len(), 3);
        assert_eq!(g.bucketed_rhos.len(), 4);
        assert_eq!(g.bucketed_vegas.len(), 4);
        assert!(g.bucketed_vegas.iter().all(|v| v.len() == 3));
        assert_eq!(g.total_vegas.len(), 3);
        errors.push(rel_diff(g.total_rho, g.bucketed_rhos.iter().sum()));
        for (i, total) in g.total_vegas.iter().enumerate() {
            errors.push(rel_diff(
                *total,
                g.bucketed_vegas.iter().map(|row| row[i]).sum(),
            ));
        }
        let &[xy, xz, yz] = g.cegas.as_slice() else {
            panic!("three asset pairs")
        };
        assert_eq!(g.cega_matrix, [[0., xy, xz], [xy, 0., yz], [xz, yz, 0.]]);
    }
    for (u, v) in a.bucketed_vegas.iter().zip(&b.bucketed_vegas) {
        errors.push(compare_slice(u, v));
    }
    checked_max_error("market greeks", errors.into_iter())
}

pub fn benchmark_simd_lsmc_mlmc_sig_hedging_and_queue_lob_parity_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    const ID: &str = "r14_05_simd_lsmc_mlmc_sig_hedging_and_queue_lob_parity";
    const DESC: &str =
        "8-Lane SIMD LSMC/Autocall + MLMC + Sig-Hedging + Queue LOB: Scalar/FD vs SIMD/IFT-AD";
    const TOL: f64 = 1e-4;
    let cfg = BenchConfig::one_per_sample(1, 5);
    if cfg.samples == 0 {
        return zero_sample_row(ID, DESC, TOL);
    }

    // 1. 3D Basket Bermudan LSMC + Phoenix Autocallable: Scalar AAD vs 8-Lane SIMD AAD.
    let market = SimdMultiAssetMarket::flat(
        vec![100.0, 96.0, 104.0],
        vec![0.22, 0.25, 0.20],
        vec![0.01, 0.02, 0.015],
        0.04,
        vec![
            vec![1.0, 0.50, 0.30],
            vec![0.50, 1.0, 0.40],
            vec![0.30, 0.40, 1.0],
        ],
        vec![0.25, 0.50, 0.75, 1.00],
    );
    let berm_spec = SimdBasketBermudanSpec {
        payoff: SimdBasketPayoff::WeightedPut {
            weights: vec![0.4, 0.35, 0.25],
            strike: 100.0,
        },
        n_training_paths: 128 * scale.clamp(1, 2),
        n_eval_paths: 256 * scale.clamp(1, 2),
        basis_kind: SimdLsmcBasisKind::Laguerre,
        basis_degree: 2,
        include_payoff_basis: true,
        ridge_lambda: 1e-6,
        use_itm_weighting: true,
        exercise_smoothing_eps: 0.0,
        ad_mode: LsmcAdMode::FrozenPolicyDanskin,
        generator: SimdPathGenerator::PhiloxAntithetic { seed: 140_501 },
        basis_scale: None,
    };
    let autocall_spec = SimdAutocallableSpec {
        notional: 100.0,
        initial_fixings: vec![100.0, 96.0, 104.0],
        underlying: AutocallUnderlyingKind::WorstOf,
        payoff: AutocallPayoffKind::PhoenixMemory {
            autocall_barriers: vec![1.05, 1.02, 1.00, 0.98],
            coupon_barriers: vec![0.75; 4],
            coupon_rate: 0.025,
        },
        knock_in: Some(KnockInPutSpec {
            barrier: 0.65,
            put_strike: 1.0,
            monitor_all_dates: true,
            floor: 0.0,
        }),
        barrier_smoothing_eps: 0.02,
        n_paths: 256 * scale.clamp(1, 2),
        generator: SimdPathGenerator::PhiloxAntithetic { seed: 140_502 },
    };

    // 2. MLMC fixed-allocation generic `<T: Real>` pathwise AD vs FD.
    let mlmc_alloc = MlmcFixedAllocation {
        samples_per_level: vec![64, 32, 16],
        seed: 140_503,
    };
    let eval_mlmc = |s: f64, v: f64| mlmc_call(s, v, &mlmc_alloc);
    let eval_mlmc_dual = || {
        mlmc_call(
            Dual::<2>::variable(100., 0),
            Dual::variable(0.24, 1),
            &mlmc_alloc,
        )
    };
    let eval_sig_ift_dual = || eval_sig_ift(Dual::<2>::variable(100., 0), Dual::variable(0.005, 1));
    let eval_lob = |l: f64, m: f64| {
        let [up, time] = lob_marks(l, m);
        up + time
    };
    let eval_lob_dual = || lob_marks(Dual::<2>::variable(1.3, 0), Dual::variable(1.4, 1));

    let h = 1e-5;
    let mut row = run_comparison_ordered(
        ID,
        DESC,
        cfg,
        TOL,
        reversed,
        || {
            let b = try_price_scalar_aad_basket_bermudan(&market, &berm_spec).expect("scalar berm");
            let a =
                try_price_scalar_aad_autocallable(&market, &autocall_spec).expect("scalar auto");
            let ml_d0 = central_fd(|s| eval_mlmc(s, 0.24), 100.0, h);
            let ml_d1 = central_fd(|v| eval_mlmc(100.0, v), 0.24, h);
            let sh_d0 = central_fd(|s| eval_sig_ift(s, 0.005), 100.0, h);
            let sh_d1 = central_fd(|cc| eval_sig_ift(100.0, cc), 0.005, h);
            let lb_d0 = central_fd(|l| eval_lob(l, 1.4), 1.3, h);
            let lb_d1 = central_fd(|m| eval_lob(1.3, m), 1.4, h);
            black_box(
                b.price
                    + a.price
                    + b.greeks.deltas[0]
                    + a.greeks.deltas[0]
                    + ml_d0
                    + ml_d1
                    + sh_d0
                    + sh_d1
                    + lb_d0
                    + lb_d1,
            )
        },
        || {
            let b = try_price_simd_aad_basket_bermudan(&market, &berm_spec).expect("SIMD berm");
            let a = try_price_simd_aad_autocallable(&market, &autocall_spec).expect("SIMD auto");
            let ml = eval_mlmc_dual();
            let sh = eval_sig_ift_dual();
            let [up, time] = eval_lob_dual();
            let lb = up + time;
            black_box(
                b.price
                    + a.price
                    + b.greeks.deltas[0]
                    + a.greeks.deltas[0]
                    + ml.d[0]
                    + ml.d[1]
                    + sh.d[0]
                    + sh.d[1]
                    + lb.d[0]
                    + lb.d[1],
            )
        },
    );

    // Exhaustive componentwise parity checks.
    let b_sc = try_price_scalar_aad_basket_bermudan(&market, &berm_spec).expect("scalar berm");
    let b_sm = try_price_simd_aad_basket_bermudan(&market, &berm_spec).expect("SIMD berm");
    let a_sc = try_price_scalar_aad_autocallable(&market, &autocall_spec).expect("scalar auto");
    let a_sm = try_price_simd_aad_autocallable(&market, &autocall_spec).expect("SIMD auto");
    let ml = eval_mlmc_dual();
    let sh = eval_sig_ift_dual();
    let lb = eval_lob_dual();
    let lb_base = lob_marks(1.3, 1.4);

    // Exercise Vibrato MLMC discontinuous Greeks, SignatureHedgingEngine + Leland benchmark,
    // and QueueReactiveModelI stationary distribution conservation.
    let dig_res = try_price_and_greeks_gbm_mlmc(
        &GbmBasketMlmcSpec::single_asset(
            100.0,
            0.25,
            0.01,
            0.04,
            0.5,
            4,
            GbmScheme::AntitheticMilstein,
        ),
        &MlmcPayoff::DigitalCall {
            strike: 98.0,
            payout: 10.0,
        },
        MlmcDiscontinuousMethod::VibratoSplit,
        &MlmcConfig {
            tolerance: 0.08,
            max_level: 3,
            min_samples: 64,
            seed: 140_505,
        },
    )
    .expect("Vibrato MLMC");
    assert!(dig_res.price.value.is_finite() && dig_res.delta.value.is_finite());

    let gbm_h = ql_dml::GbmMarketSpec::single_asset(100.0, 0.22, 0.02, 0.0, 0.25, 4);
    let tr_h = simulate_gbm_hedging_paths(&gbm_h, 128, true, 140_506).expect("train paths");
    let ev_h = simulate_gbm_hedging_paths(&gbm_h, 128, true, 140_507).expect("eval paths");
    let mut hedge_cfg = SignatureHedgingConfig::default_for_assets(
        1,
        OceRiskMeasure::QuadraticMse {
            variance_weight: 0.5,
        },
    );
    hedge_cfg.truncation_level = 2;
    let (h_mdl, h_rep) = SignatureHedgingEngine::fit_and_evaluate(
        &tr_h,
        &ev_h,
        &ql_dml::HedgingPayoff::EuropeanCall {
            strike: 100.0,
            asset_index: 0,
        },
        &hedge_cfg,
    )
    .expect("Sig hedging fit");
    assert!(h_mdl.train_converged && h_rep.indifference_price.is_finite());
    let leland = compute_leland_benchmark(100.0, 100.0, 0.02, 0.0, 0.22, 0.25, 4, true, 0.005, 1.0)
        .expect("Leland benchmark");
    assert!(leland.leland_price.is_finite() && leland.whalley_wilmott_band_half_width > 0.0);

    let stat = try_stationary_distribution_model_i(&queue_model(1.3, 1.4)).expect("LOB stationary");
    for b in [&b_sc, &b_sm] {
        assert!((0.0..=1.0).contains(&b.early_exercise_probability));
    }
    for a in [&a_sc, &a_sm] {
        // Knock-in here includes survival to maturity.
        assert!(a.autocall_probability >= 0.0 && a.knock_in_probability >= 0.0);
        assert!(a.autocall_probability + a.knock_in_probability <= 1.0 + TOL);
    }
    let mut errs = vec![
        rel_diff(b_sc.price, b_sm.price),
        rel_diff(a_sc.price, a_sm.price),
        rel_diff(b_sc.std_error, b_sm.std_error),
        rel_diff(a_sc.std_error, a_sm.std_error),
        rel_diff(
            b_sc.early_exercise_probability,
            b_sm.early_exercise_probability,
        ),
        rel_diff(a_sc.autocall_probability, a_sm.autocall_probability),
        rel_diff(a_sc.knock_in_probability, a_sm.knock_in_probability),
        compare_market_greeks(&a_sc.greeks, &a_sm.greeks),
        compare_market_greeks(&b_sc.greeks, &b_sm.greeks),
        rel_diff(ml.val, eval_mlmc(100., 0.24)),
        rel_diff(sh.val, eval_sig_ift(100., 0.005)),
        rel_diff(ml.d[0], central_fd(|s| eval_mlmc(s, 0.24), 100.0, h)),
        rel_diff(ml.d[1], central_fd(|v| eval_mlmc(100.0, v), 0.24, h)),
        rel_diff(sh.d[0], central_fd(|s| eval_sig_ift(s, 0.005), 100.0, h)),
        rel_diff(sh.d[1], central_fd(|cc| eval_sig_ift(100.0, cc), 0.005, h)),
    ];
    // Keep probability and waiting time separate in the AD/FD comparison.
    errs.push(compare_slice(&lb.map(|x| x.val), &lb_base));
    for (i, (dl, dm)) in [(h, 0.), (0., h)].into_iter().enumerate() {
        let pos = lob_marks(1.3 + dl, 1.4 + dm);
        let neg = lob_marks(1.3 - dl, 1.4 - dm);
        let fd = [0, 1].map(|j| (pos[j] - neg[j]) / (2. * h));
        errs.push(compare_slice(&lb.map(|x| x.d[i]), &fd));
        errs.push(rel_diff(
            lb[0].d[i] + lb[1].d[i],
            ((pos[0] + pos[1]) - (neg[0] + neg[1])) / (2. * h),
        ));
    }
    // Independent birth/death balance on each side of the book, including q=0.
    for (pi, arrival, depletion) in [(&stat.bid, 1.3, 0.9 + 1.1), (&stat.ask, 1.2, 0.8 + 1.4)] {
        assert_eq!(pi.len(), 7);
        assert!(pi.iter().all(|p| *p >= 0.));
        errs.push((pi.iter().sum::<f64>() - 1.).abs());
        errs.extend(
            pi.windows(2)
                .map(|w| rel_diff(arrival * w[0], depletion * w[1])),
        );
    }
    patch_row_parity(&mut row, checked_max_error(ID, errs.into_iter()));
    row
}

def_ordered_forwarders! {
    benchmark_cg_xva_simd_checkpoint_ift_parity => benchmark_cg_xva_simd_checkpoint_ift_parity_ordered,
    benchmark_fhs_ccp_margin_and_absde_simm_mva_parity => benchmark_fhs_ccp_margin_and_absde_simm_mva_parity_ordered,
    benchmark_rbergomi_sigvol_bass_and_spx_vix_mot_parity => benchmark_rbergomi_sigvol_bass_and_spx_vix_mot_parity_ordered,
    benchmark_hawkes_sv_cheyette_spike_hike_and_factor_levy_parity => benchmark_hawkes_sv_cheyette_spike_hike_and_factor_levy_parity_ordered,
    benchmark_simd_lsmc_mlmc_sig_hedging_and_queue_lob_parity => benchmark_simd_lsmc_mlmc_sig_hedging_and_queue_lob_parity_ordered,
}
