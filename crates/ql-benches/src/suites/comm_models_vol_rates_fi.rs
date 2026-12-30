use std::hint::black_box;

use crate::harness::{ComparisonRow, batched_config, light_config, run_dual_fd_comparison};
use ql_ad::{Dual, Real};

pub fn benchmark_commodities_carma_bess_primal_dual_sdp(scale: usize) -> ComparisonRow {
    fn eval<T: Real>(x: [T; 6]) -> [T; 2] {
        let c = T::from_f64;
        let spec = ql_commodities::LevyCarmaCosSpec {
            spot: x[0],
            strike: c(50.0),
            maturity: c(1.0),
            rate: x[1],
            convenience_yield: c(0.01),
            mean_reversion: x[2],
            long_run_mean: c(50.0_f64.ln()),
            volatility: x[3],
            jump_intensity: x[4],
            jump_mean: c(0.05),
            jump_volatility: x[5],
            is_call: true,
            cos_terms: 96,
            truncation_width: c(10.0),
        };
        let r = ql_commodities::try_price_levy_carma_cos(&spec).unwrap();
        [r.price, r.forward]
    }
    let x0 = [52.0, 0.03, 1.2, 0.25, 2.0, 0.15];
    let h = [1e-3, 1e-5, 1e-5, 1e-5, 1e-4, 1e-5];
    run_dual_fd_comparison(
        "189_commodities_carma_bess_primal_dual_sdp",
        "Levy-OU jump COS option pricing 6-param central FD vs single-pass Dual<6> AD",
        batched_config(scale),
        1e-6,
        x0,
        h,
        eval::<f64>,
        eval::<Dual<6>>,
    )
}

pub fn benchmark_lifted_qrh_riccati_spx_vix(scale: usize) -> ComparisonRow {
    fn eval<T: Real>(x: [T; 6]) -> [T; 2] {
        let c = T::from_f64;
        let spec = ql_models::QrhMatrixRiccatiSpec {
            a: x[0],
            b: x[1],
            c: x[2],
            lambda: x[3],
            theta0: c(0.0),
            eta: x[4],
            rho: c(-0.85),
            ..Default::default()
        };
        let strikes = [c(95.0), c(100.0)];
        let spx = ql_models::try_price_qrh_matrix_riccati_spx(
            &spec,
            x[5],
            &strikes,
            c(0.02),
            c(0.01),
            c(0.25),
            true,
            None,
        )
        .unwrap();
        [spx.option_prices[0], spx.option_prices[1]]
    }
    let x0 = [0.45, -0.08, 0.015, 1.2, 0.35, 100.0];
    let h = [1e-5, 1e-5, 1e-5, 1e-5, 1e-5, 1e-3];
    run_dual_fd_comparison(
        "190_lifted_qrh_riccati_spx_vix",
        "Lifted QRH matrix-Riccati SPX strip 6-param central FD vs single-pass Dual<6> AD",
        light_config(scale),
        1e-5,
        x0,
        h,
        eval::<f64>,
        eval::<Dual<6>>,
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
    let psi0 = 0.2_f64;
    let h = 1e-5_f64;
    crate::harness::run_single_sample_pair(
        "191_global_essvi_sinkhorn_mot_ift",
        "eSSVI forward-start risk via centered differences and entropy transport IFT",
        scale,
        1e-10,
        || {
            let p = black_box(psi0);
            let step = black_box(h);
            (price(p + step) - price(p - step)) / (2. * step)
        },
        || price(ql_ad::Dual::<1>::variable(black_box(psi0), 0)).d[0],
    )
}

pub fn benchmark_g2_bermudan_fft_conv_cheyette_cir(scale: usize) -> ComparisonRow {
    fn eval<T: Real>(x: [T; 7]) -> [T; 3] {
        let c = T::from_f64;
        let mut g2 = ql_rates::G2BermudanFftSpec {
            forward: x[0],
            strike: c(0.03),
            maturity: c(4.0),
            exercise_times: vec![c(1.0), c(2.0)],
            mean_reversion_a: x[1],
            mean_reversion_b: c(0.2),
            sigma_a: x[2],
            sigma_b: x[3],
            correlation: x[4],
            grid_size: 16,
            grid_width: c(7.0),
            discount: c(0.92),
        };
        // Retain the two-date conditional price and exercise a full FFT step.
        let two = ql_rates::try_price_g2_bermudan_fft(&g2).unwrap().price;
        g2.exercise_times.push(c(3.0));
        let cir = ql_rates::CheyetteCirSmileSpec {
            forward: x[0],
            strike: c(0.032),
            maturity: c(2.0),
            rate_vol: x[5],
            variance_mean_reversion: c(1.2),
            variance_long_run: c(1.0),
            variance_vol_of_vol: x[6],
            correlation: c(-0.35),
        };
        [
            two,
            ql_rates::try_price_g2_bermudan_fft(&g2).unwrap().price,
            ql_rates::try_price_cheyette_cir_smile(&cir).unwrap().price,
        ]
    }
    let x0 = [0.031, 0.10, 0.01, 0.015, 0.30, 0.22, 0.35];
    let h = [1e-5; 7];
    run_dual_fd_comparison(
        "192_g2_bermudan_fft_conv_cheyette_cir",
        "Two- and three-date G2++ Bermudan FFT & Cheyette-CIR COS 7-param central FD vs single-pass Dual<7> AD",
        light_config(scale),
        1e-6,
        x0,
        h,
        eval::<f64>,
        eval::<Dual<7>>,
    )
}

pub fn benchmark_mbs_cmo_burnout_rqmc_oas_krd(scale: usize) -> ComparisonRow {
    fn eval<T: Real>(x: [T; 4]) -> [T; 3] {
        let c = T::from_f64;
        let spec = ql_fixed_income::StochasticMbsCmoSpec {
            initial_principal: c(100.0),
            wac: c(0.060),
            pass_through_coupon: c(0.055),
            maturity_months: 36,
            wala_months: 0,
            curve_pillar_times: vec![1.0, 2.0, 3.0],
            curve_zero_rates: vec![x[0], x[1], x[1] + c(0.002)],
            hw_mean_reversion: c(0.05),
            hw_short_rate_vol: x[2],
            mortgage_spread: c(0.012),
            base_cpr: c(0.06),
            max_refi_cpr: c(0.28),
            refi_steepness: c(120.0),
            refi_threshold: c(0.005),
            burnout_rate: c(0.35),
            burnout_floor: c(0.45),
            pool_oas: x[3],
            num_paths: 32,
            krd_bump_bps: 10.0,
            tranches: vec![
                ql_fixed_income::StochasticCmoTrancheSpec {
                    name: "SEQ-A".into(),
                    kind: ql_fixed_income::StochasticCmoTrancheKind::Sequential,
                    initial_balance: c(60.0),
                    coupon_rate: c(0.055),
                    priority: 0,
                },
                ql_fixed_income::StochasticCmoTrancheSpec {
                    name: "SEQ-B".into(),
                    kind: ql_fixed_income::StochasticCmoTrancheKind::Sequential,
                    initial_balance: c(40.0),
                    coupon_rate: c(0.055),
                    priority: 1,
                },
            ],
        };
        let r = ql_fixed_income::try_price_stochastic_cmo_waterfall(&spec).unwrap();
        [r.pool_price, r.tranches[0].price, r.tranches[1].price]
    }
    let x0 = [0.032, 0.036, 0.009, 0.004];
    let h = [1e-5; 4];
    run_dual_fd_comparison(
        "193_mbs_cmo_burnout_rqmc_oas_krd",
        "Stochastic Hull-White Agency MBS/CMO waterfall 4-param central FD vs single-pass Dual<4> AD",
        light_config(scale),
        1e-4,
        x0,
        h,
        eval::<f64>,
        eval::<Dual<4>>,
    )
}
