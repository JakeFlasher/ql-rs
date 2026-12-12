//! Suites 189--193: commodities, lifted QRH, global eSSVI/MOT, G2 FFT and
//! path-dependent CMO/OAS.
use crate::harness::{ComparisonRow, run_single_sample_row as row};
use ql_ad::Real;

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
    // At each expiry, match the forward and one off-ATM call on three atoms.
    fn price<T: Real>(psi: T) -> T {
        let c = T::from_f64;
        let s = ql_vol::calibrate_global_essvi(&ql_vol::GlobalEssviSpec {
            expiries: vec![c(0.5), T::one()],
            theta: vec![c(0.04), c(0.08)],
            rho: vec![c(-0.4), c(-0.3)],
            psi: vec![psi, c(0.25)],
            smooth_order: 16.,
        })
        .unwrap();
        let k = c(1.05);
        let law = |i: usize, d: f64| {
            let stddev = ql_vol::evaluate_essvi_slice(&s.slices[i], k.ln()).sqrt();
            let d1 = stddev * 0.5 - k.ln() / stddev;
            let call = d1.norm_cdf() - k * (d1 - stddev).norm_cdf();
            let up = call / (T::one() + d - k);
            let down = (k - 1. + call) / (k - (1. - d));
            (
                vec![c(1. - d), k, c(1. + d)],
                vec![down, T::one() - down - up, up],
            )
        };
        let (x, source) = law(0, 0.3);
        let (y, target) = law(1, 0.5);
        let r = ql_vol::solve_sinkhorn_mot(&ql_vol::SinkhornMotSpec {
            x,
            y,
            source,
            target,
            epsilon: T::one(),
            gauge_penalty: T::zero(),
            iterations: 60,
        })
        .unwrap();
        // Forward-start call (Y-X)+.
        r.coupling[0][1] * 0.35
            + r.coupling[0][2] * 0.8
            + r.coupling[1][2] * 0.45
            + r.coupling[2][2] * 0.2
    }
    let h = 1e-5;
    crate::harness::run_single_sample_pair(
        "191_global_essvi_sinkhorn_mot_ift",
        "eSSVI forward-start risk via centered differences and entropy transport IFT",
        scale,
        1e-10,
        || (price(0.2 + h) - price(0.2 - h)) / (2. * h),
        || price(ql_ad::Dual::<1>::variable(0.2, 0)).d[0],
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
