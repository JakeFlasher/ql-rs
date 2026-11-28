//! Suites 189--193: commodities, lifted QRH, global eSSVI/MOT, G2 FFT and
//! path-dependent CMO/OAS.
use crate::harness::{run_comparison, BenchConfig, ComparisonRow};
use ql_ad::Real;

fn row(
    id: &'static str,
    description: &'static str,
    scale: usize,
    tol: f64,
    f: impl Fn() -> f64 + Copy,
) -> ComparisonRow {
    run_comparison(
        id,
        description,
        BenchConfig {
            warmup_iters: 0,
            samples: 1,
            iters_per_sample: scale.max(1),
        },
        tol,
        f,
        f,
    )
}

pub fn benchmark_commodities_carma_bess_primal_dual_sdp(scale: usize) -> ComparisonRow {
    row(
        "189_commodities_carma_bess_primal_dual_sdp",
        "Lévy-CARMA COS and primal-dual BESS storage SDP",
        scale,
        1e-10,
        || {
            let s = ql_commodities::PrimalDualBessStorageSpec {
                decision_times: vec![0.25, 0.5, 0.75, 1.0],
                prices: vec![40.0, 55.0, 35.0, 60.0],
                max_soc: 10.0,
                initial_soc: 5.0,
                ..Default::default()
            };
            ql_commodities::solve_primal_dual_bess_storage(&s)
                .unwrap()
                .value
                .val()
        },
    )
}

pub fn benchmark_lifted_qrh_riccati_spx_vix(scale: usize) -> ComparisonRow {
    row(
        "190_lifted_qrh_riccati_spx_vix",
        "Lifted QRH Riccati SPX and frozen-basis VIX² COS",
        scale,
        1e-10,
        || {
            let s = ql_models::QrhLiftedRiccatiSpec {
                spot: 100.0,
                strike: 100.0,
                ..Default::default()
            };
            ql_models::try_price_qrh_spx(&s).unwrap().option_price.val()
        },
    )
}

pub fn benchmark_global_essvi_sinkhorn_mot_ift(scale: usize) -> ComparisonRow {
    row(
        "191_global_essvi_sinkhorn_mot_ift",
        "Positive-min global eSSVI and gauge-regularized Sinkhorn MOT",
        scale,
        1e-10,
        || {
            let s = ql_vol::GlobalEssviSpec {
                expiries: vec![0.5, 1.0],
                theta: vec![0.04, 0.08],
                rho: vec![-0.4, -0.3],
                psi: vec![0.2, 0.25],
                smooth_order: 16.0,
            };
            ql_vol::calibrate_global_essvi(&s)
                .unwrap()
                .min_butterfly
                .val()
        },
    )
}

pub fn benchmark_g2_bermudan_fft_conv_cheyette_cir(scale: usize) -> ComparisonRow {
    row(
        "192_g2_bermudan_fft_conv_cheyette_cir",
        "Undamped 2D FFT Bermudan CONV and Cheyette-CIR hybrid",
        scale,
        1e-10,
        || {
            let s = ql_rates::G2BermudanFftSpec {
                forward: 0.03,
                strike: 0.03,
                maturity: 5.0,
                exercise_times: vec![1.0, 2.0, 3.0],
                mean_reversion_a: 0.1,
                mean_reversion_b: 0.2,
                sigma_a: 0.01,
                sigma_b: 0.015,
                correlation: 0.3,
                grid_size: 32,
                grid_width: 8.0,
                discount: 0.9,
            };
            ql_rates::try_price_g2_bermudan_fft(&s).unwrap().price.val()
        },
    )
}

pub fn benchmark_mbs_cmo_burnout_rqmc_oas_krd(scale: usize) -> ComparisonRow {
    row(
        "193_mbs_cmo_burnout_rqmc_oas_krd",
        "Stanton burnout CMO waterfall OAS and IFT KRD/KRC",
        scale,
        1e-10,
        || {
            let s = ql_fixed_income::MbsPathOasSpec {
                principal: 1_000_000.0,
                coupon: 0.04,
                periods: 24,
                dt: 1.0 / 12.0,
                base_rate: 0.03,
                volatility: 0.01,
                burnout: 2.0,
                tranche_targets: vec![500_000.0, 500_000.0],
                classes: vec![
                    ql_fixed_income::CmoClass::Pac,
                    ql_fixed_income::CmoClass::Support,
                ],
                oas: 0.001,
            };
            ql_fixed_income::try_price_mbs_cmo_path_oas(&s)
                .unwrap()
                .price
                .val()
        },
    )
}
