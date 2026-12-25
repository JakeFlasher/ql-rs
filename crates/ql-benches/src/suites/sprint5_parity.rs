//! Extended statistical timing and hard AD/IFT parity suites (`ext_31`..`ext_36`) covering
//! 2F-SV-Cheyette, SV-JY inflation, LSC dispersion, FX triangle local correlation, 2D Markovian
//! BSLP credit, systemic clearing, dynamic capital KVA, MLQMC, time-changed/Sato Lévy,
//! nonlinear FBSDEs, SIMD Dual arithmetic, and QRH/Student-t kernels.
//!
//! Each suite times a single-pass derivative engine (forward-mode `Dual`, SIMD-AAD,
//! discrete adjoint or implicit-function-theorem sensitivities) against central
//! bump-and-reprice finite differences on the same pricer, and checks every
//! primal and partial componentwise.
//!
//! Registered in [`crate::extended_parity_suite_registry`] separately from the
//! frozen 210-suite [`crate::benchmark_suite_registry`].

use std::hint::black_box;

use super::sprint3_sprint4_parity::{
    bench_parity_pair, central_fd_clone, central_fd_vec, dual_unpack_vec, ymd,
};
use crate::harness::{ComparisonRow, configured_counts, def_ordered_forwarders, zero_sample_row};

// ==== ext_31 ====

use ql_ad::Real;
use ql_curves::FlatForwardCurve;
use ql_inflation::{SvJyCorrelation, SvJyFactorVol, SvJyFourierConfig, SvJyModel, SvJyParams};
use ql_rates::{
    Qg2fSvEuropeanSwaptionSpec, Qg2fSvModel, price_qg2f_sv_cms_spread_riccati,
    price_qg2f_sv_european_swaption,
};

/// 2F-SV-Cheyette European payer swaption (2Y into 5Y) and 10Y-2Y CMS-spread caplet
/// on `xs = [sigma_1, rho_12, epsilon_v, r_ois]`, both via Riccati-Lewis quadrature.
fn eval_qg2f_sv<T: Real>(xs: [T; 4]) -> [T; 2] {
    let c = T::from_f64;
    let model = Qg2fSvModel::new_constant(
        c(0.035),
        c(0.42),
        xs[0],
        c(0.0094),
        c(4.5),
        T::zero(),
        T::zero(),
        c(2.5),
        c(0.85),
        xs[2],
        xs[1],
        c(-0.25),
        c(-0.15),
        12.0,
    );
    let as_of = ymd(2025, 1, 2);
    let ois = FlatForwardCurve::new(as_of, xs[3]);
    let fwd = FlatForwardCurve::new(as_of, xs[3] + c(0.003));
    let annual = |start: f64, n: usize| (0..=n).map(|k| start + k as f64).collect::<Vec<_>>();
    let spec = Qg2fSvEuropeanSwaptionSpec {
        notional: c(100.0),
        expiry: 2.0,
        swap_times: annual(2.0, 5),
        strike: c(0.032),
        is_payer: true,
    };
    let swaption = price_qg2f_sv_european_swaption(&model, &ois, &fwd, &spec)
        .expect("2F-SV European swaption")
        .price;
    let cms = price_qg2f_sv_cms_spread_riccati(
        &model,
        &ois,
        &fwd,
        c(100.0),
        2.0,
        2.0,
        1.0,
        &annual(2.0, 10),
        &annual(2.0, 2),
        T::one(),
        T::one(),
        T::zero(),
        c(0.001),
        true,
    )
    .expect("2F-SV CMS-spread caplet")
    .option_pv;
    [swaption, cms]
}

/// SV-JY 4Y ZC CPI cap (K = 1.10) and 0% deflation floor on
/// `xs = [xi_v, rho_iv, r_nom, r_real]` via CF4 Riccati + Fang-Oosterlee COS.
fn eval_sv_jy<T: Real>(cfg: SvJyFourierConfig, xs: [T; 4]) -> [T; 2] {
    let c = T::from_f64;
    let model = SvJyModel::new(SvJyParams::continuous(
        c(0.05),
        c(0.04),
        SvJyFactorVol::piecewise(vec![2.0], vec![c(0.008), c(0.010)]),
        SvJyFactorVol::constant(c(0.006)),
        SvJyFactorVol::piecewise(vec![2.0], vec![c(0.022), c(0.028)]),
        c(1.2),
        T::one(),
        xs[0],
        T::one(),
        SvJyCorrelation {
            rho_nr: c(0.55),
            rho_ni: c(-0.20),
            rho_nv: c(-0.15),
            rho_ri: c(0.25),
            rho_rv: c(-0.10),
            rho_iv: xs[1],
        },
    ))
    .expect("SV-JY model");
    let t = 4.0;
    let df = (-(xs[2] * t)).exp();
    let fwd = ((xs[2] - xs[3]) * t).exp();
    let cap = model
        .price_zc_cpi_option(c(100.0), df, t, t, fwd, c(1.10), true, cfg)
        .expect("SV-JY ZC CPI cap")
        .npv;
    let floor = model
        .price_deflation_floor(c(100.0), df, t, t, fwd, T::one(), cfg)
        .expect("SV-JY deflation floor")
        .npv;
    [cap, floor]
}

pub fn benchmark_qg2f_sv_cms_and_sv_jy_inflation_parity_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    let id = "ext_31_sprint5_qg2f_sv_cms_and_sv_jy_inflation_parity";
    let desc = "Single-pass Dual<4> 2F-SV-Cheyette Riccati-Lewis swaption + CMS-spread caplet and SV-JY Riccati-COS ZC CPI cap/deflation floor vs 16x central bump-and-reprice FD";
    let tol = 5.0e-4;
    if configured_counts(1, 5).1 == 0 {
        return zero_sample_row(id, desc, tol);
    }
    let cos_cfg = SvJyFourierConfig::cos(if scale >= 5 { 256 } else { 160 }, 12.0);
    let x_qg = [0.0082_f64, -0.55, 0.42, 0.024];
    let h_qg = [1e-6, 1e-5, 1e-5, 1e-6];
    let x_jy = [0.55_f64, -0.45, 0.035, 0.012];
    let h_jy = [1e-5, 1e-5, 1e-6, 1e-6];
    const WEIGHTS: [f64; 20] = [
        1.0, 1.0, // 2F-SV swaption + CMS-spread caplet primals
        1e-3, 1e-3, 1e-1, 1e-1, 1e-1, 1e-1, 1e-3, 1e-3, // sigma_1/rho_12/eps_v/r partials
        1.0, 1.0, // SV-JY cap + floor primals
        1e-1, 1e-1, 1e-1, 1e-1, 1e-3, 1e-3, 1e-3, 1e-3, // xi_v/rho_iv/r_nom/r_real partials
    ];
    bench_parity_pair(
        id,
        desc,
        tol,
        "ext_31",
        reversed,
        &WEIGHTS,
        || {
            let mut out = Vec::with_capacity(20);
            central_fd_vec(&mut out, x_qg, h_qg, eval_qg2f_sv);
            central_fd_vec(&mut out, x_jy, h_jy, |x| eval_sv_jy(cos_cfg, x));
            out
        },
        || {
            let mut out = Vec::with_capacity(20);
            dual_unpack_vec(&mut out, x_qg, eval_qg2f_sv);
            dual_unpack_vec(&mut out, x_jy, |x| eval_sv_jy(cos_cfg, x));
            out
        },
    )
}

// ==== ext_32 ====

use ql_exotics::{
    LscAutocallStyle, LscCalibratedModel, LscDispersionMetric, LscDispersionOptionSpec,
    LscExoticPayoff, LscJacobiParams, LscLocalCorrelationGrid, LscMarketSpec, LscMcConfig,
    LscPathGenerator, LscPayoffPosition, LscRateSchedule, LscSmileSurface, LscWorstOfAutocallSpec,
    try_price_lsc_exotic_primal_simd, try_price_lsc_exotic_simd_aad,
};
use ql_fx::{
    FxSmileQuote, FxTriangleAdiConfig, FxTriangleCalibrationConfig, FxTriangleNinePillarQuotes,
    FxTrianglePayoff, FxTriangleSmileBackend, RainbowKind,
    try_calibrate_and_price_triangle_from_quotes,
};

/// Three-asset skewed LSC market with a non-flat PCHIP local-correlation grid and an
/// active stochastic Jacobi correlation factor.
fn lsc_bench_model() -> LscCalibratedModel<f64> {
    let smile = |atm_vol, skew, convexity| LscSmileSurface::ParametricSmile {
        atm_vol,
        skew,
        convexity,
        wing_scale: 0.55,
    };
    let market = LscMarketSpec {
        spots: vec![100.0, 96.0, 104.0],
        index_weights: vec![0.4, 0.35, 0.25],
        rate: LscRateSchedule::Flat(0.03),
        div_yields: vec![0.01, 0.015, 0.005],
        constituent_surfaces: vec![
            smile(0.24, -0.04, 0.02),
            smile(0.27, -0.045, 0.025),
            smile(0.22, -0.035, 0.018),
        ],
        base_correlation: vec![
            vec![1.0, 0.25, 0.20],
            vec![0.25, 1.0, 0.30],
            vec![0.20, 0.30, 1.0],
        ],
        lambda_max: 0.90,
        jacobi: LscJacobiParams::stochastic(0.10, 1.2, 0.05, 0.35, -0.50, 0.20),
    };
    let strikes = vec![80.0, 95.0, 105.0, 120.0];
    let lc = LscLocalCorrelationGrid::try_new(
        vec![0.0, 0.5],
        vec![strikes.clone(), strikes],
        vec![vec![0.55, 0.42, 0.32, 0.22], vec![0.52, 0.40, 0.30, 0.20]],
        0.90,
    )
    .expect("LSC local-correlation grid");
    LscCalibratedModel::try_new(market, lc).expect("LSC model")
}

fn lsc_bench_payoffs() -> [LscExoticPayoff; 2] {
    let obs = vec![0.25, 0.5, 0.75, 1.0];
    [
        LscExoticPayoff::WorstOfAutocall(LscWorstOfAutocallSpec {
            notional: 100.0,
            initial_fixings: vec![100.0, 96.0, 104.0],
            observation_times: obs.clone(),
            style: LscAutocallStyle::PhoenixMemory {
                autocall_barriers: vec![1.05, 1.00, 0.95, 0.90],
                redemption_bonuses: vec![0.01; 4],
                coupon_barriers: vec![0.80; 4],
                coupon_rates: vec![0.025; 4],
                memory_coupon: true,
            },
            knock_in_barrier: 0.70,
            put_strike: 1.0,
            observe_ki_all_dates: true,
            barrier_smoothing_eps: 0.03,
            smooth_min_temp: 0.02,
        }),
        LscExoticPayoff::Dispersion(LscDispersionOptionSpec {
            metric: LscDispersionMetric::CorridorVolatility {
                lower_index: 82.0,
                upper_index: 120.0,
                corridor_smoothing_eps: 2.0,
            },
            position: LscPayoffPosition::Call,
            constituent_weights: vec![0.4, 0.35, 0.25],
            strike: 0.03,
            notional: 100.0,
            observation_times: obs,
            annualization_factor: None,
        }),
    ]
}

type LscBump = (f64, fn(&mut LscCalibratedModel<f64>, f64));

/// Bumps matching the SIMD-AAD Greeks unpacked in the fast path, in the same order.
const LSC_BUMPS: [LscBump; 8] = [
    (1e-3, |m, h| m.market.spots[0] += h),
    (1e-3, |m, h| m.market.spots[1] += h),
    (1e-5, |m, h| {
        if let LscRateSchedule::Flat(r) = &mut m.market.rate {
            *r += h;
        }
    }),
    (1e-5, |m, h| {
        if let LscSmileSurface::ParametricSmile { atm_vol, .. } =
            &mut m.market.constituent_surfaces[0]
        {
            *atm_vol += h;
        }
    }),
    (1e-5, |m, h| {
        m.market.base_correlation[1][0] += h;
        m.market.base_correlation[0][1] += h;
    }),
    (1e-5, |m, h| m.local_correlation.lambda_shift += h),
    (1e-5, |m, h| m.market.jacobi.xi_rho += h),
    (1e-5, |m, h| m.market.jacobi.eta_rho_index += h),
];

/// Best-of dual-currency rainbow call priced by calibrating the EURJPY/USDJPY/EURUSD
/// local-correlation triangle to nine Vanna-Volga smile pillars and rolling back 2D HV-ADI.
fn fx_triangle_price<T: Real>(
    x: [T; 9],
    cal_cfg: &FxTriangleCalibrationConfig,
    adi_cfg: &FxTriangleAdiConfig,
) -> [T; 1] {
    let c = T::from_f64;
    let q = |k: usize| FxSmileQuote {
        atm_vol: x[k],
        rr_25d: x[k + 1],
        bf_25d: x[k + 2],
    };
    let quotes = FxTriangleNinePillarQuotes {
        leg_x: q(0),
        leg_y: q(3),
        cross_z: q(6),
    };
    let payoff = FxTrianglePayoff::DualCurrencyRainbow {
        kind: RainbowKind::BestOf,
        is_call: true,
        scale_x: c(1.0 / 162.0),
        scale_y: c(1.0 / 150.0),
        strike: c(1.02),
        notional: c(100.0),
    };
    let (_, rep) = try_calibrate_and_price_triangle_from_quotes(
        c(162.0),
        c(150.0),
        c(0.005),
        c(0.030),
        c(0.048),
        0.75,
        &quotes,
        FxTriangleSmileBackend::VannaVolga,
        &payoff,
        cal_cfg,
        adi_cfg,
    )
    .expect("FX triangle calibrate + ADI price");
    [rep.price]
}

pub fn benchmark_lsc_dispersion_and_fx_triangle_local_corr_parity_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    let id = "ext_32_sprint5_lsc_dispersion_and_fx_triangle_local_corr_parity";
    let desc = "8-lane SIMD-AAD LSC worst-of Phoenix autocall + corridor-vol dispersion and Dual<9> 9-pillar EURJPY/USDJPY/EURUSD local-corr cross-vega vs central bump-and-reprice FD";
    let tol = 5.0e-4;
    if configured_counts(1, 5).1 == 0 {
        return zero_sample_row(id, desc, tol);
    }
    let model = lsc_bench_model();
    let payoffs = lsc_bench_payoffs();
    let mc = LscMcConfig {
        n_paths: if scale >= 5 { 256 } else { 64 },
        substeps_per_obs: 2,
        generator: LscPathGenerator::PhiloxAntithetic { seed: 31_415 },
    };

    let (n, nt) = if scale >= 5 { (29, 14) } else { (23, 10) };
    let cal_cfg = FxTriangleCalibrationConfig {
        nx: n,
        ny: n,
        nz: n,
        nt,
        rannacher_substeps: 3,
        predictor_corrector_steps: 2,
        // Frozen mesh so bumped recalibrations share one grid.
        fixed_half_widths: Some((0.60, 0.55, 0.45)),
        ..Default::default()
    };
    let adi_cfg = FxTriangleAdiConfig {
        nx: n,
        ny: n,
        nt,
        rannacher_steps: 2,
        ..Default::default()
    };
    // [ATM, RR25, BF25] for EURJPY, USDJPY and the EURUSD cross.
    let x_fx = [
        0.110, -0.015, 0.0038, 0.100, -0.010, 0.0032, 0.078, -0.006, 0.0024,
    ];
    const WEIGHTS: [f64; 28] = [
        1.0, 1e-1, 1e-1, 1e-2, 1e-2, 1e-2, 1e-2, 1e-2, 1e-2, // autocall primal + 8 Greeks
        1.0, 1e-1, 1e-1, 1e-2, 1e-2, 1e-2, 1e-2, 1e-2, 1e-2, // dispersion primal + 8 Greeks
        1.0, 1e-2, 1e-2, 1e-2, 1e-2, 1e-2, 1e-2, 1e-2, 1e-2, 1e-2, // FX price + 9 vegas
    ];
    bench_parity_pair(
        id,
        desc,
        tol,
        "ext_32",
        reversed,
        &WEIGHTS,
        || {
            let model = black_box(&model);
            let mut out = Vec::with_capacity(28);
            for payoff in &payoffs {
                let price = |m: &LscCalibratedModel<f64>| {
                    try_price_lsc_exotic_primal_simd(m, payoff, &mc)
                        .expect("LSC primal SIMD")
                        .0
                };
                out.push(price(model));
                for (h, bump) in LSC_BUMPS {
                    out.push(central_fd_clone(model, h, bump, price));
                }
            }
            central_fd_vec(&mut out, x_fx, [1e-5; 9], |x| {
                fx_triangle_price(x, &cal_cfg, &adi_cfg)
            });
            out
        },
        || {
            let model = black_box(&model);
            let mut out = Vec::with_capacity(28);
            for payoff in &payoffs {
                let r = try_price_lsc_exotic_simd_aad(model, payoff, &mc).expect("LSC SIMD-AAD");
                let g = &r.greeks;
                out.extend_from_slice(&[
                    r.price,
                    g.spot_deltas[0],
                    g.spot_deltas[1],
                    g.rate_rho,
                    g.constituent_vol_vegas[0][0],
                    g.corr_cega[1][0],
                    g.lambda_parallel_sensitivity,
                    g.jacobi_xi_rho_sens,
                    g.jacobi_eta_sens,
                ]);
            }
            dual_unpack_vec(&mut out, x_fx, |x| fx_triangle_price(x, &cal_cfg, &adi_cfg));
            out
        },
    )
}

// ==== ext_33 ====
// Extended Suite 33: 2D Markov BSLP CDX smile + tranche swaption and systemic
// clearing / fire-sale equilibrium sensitivities.

use ql_credit::{
    DownturnLgdSpec, ForwardTrancheConvention, LocalIntensitySlice, MarkovCdxOptionSmileSpec,
    MarkovDiscountCurve, MarkovLossSmileModel, MarkovLossSolverConfig, MarkovOptionSide,
    MarkovTrancheSwaptionSpec, SpreadFactorLink, SpreadFactorParams, price_markov_cdx_option_smile,
    price_markov_tranche_swaption,
};
use ql_portfolio::{
    CcpWaterfallSpec, ClearingEquilibriumBranch, PriceImpactModel, SystemicClearingConfig,
    SystemicClearingSpec, VmghPlacement, try_solve_systemic_clearing_branch,
};

/// Inputs `x = [sigma_X, gamma_J, beta_n, r]`; outputs CDX payer price, its Black
/// implied vol (1D IFT inversion) and a discrete-adjoint European tranche swaption NPV.
fn eval_markov_smile<T: Real>(cfg: &MarkovLossSolverConfig, pool: usize, x: [T; 4]) -> [T; 3] {
    let c = T::from_f64;
    let slice = |maturity: f64, a: f64, b: f64| LocalIntensitySlice {
        maturity,
        rates_by_default_count: (0..pool)
            .map(|n| c(a * (1.0 + b * n as f64 / pool as f64)))
            .collect(),
    };
    let model = MarkovLossSmileModel {
        pool_size: pool,
        spread_factor: SpreadFactorParams {
            mean_reversion: c(0.45),
            volatility: x[0],
            default_jump: x[1],
            initial_factor: T::zero(),
            link: SpreadFactorLink::Exponential,
        },
        downturn_lgd: DownturnLgdSpec {
            r_min: c(0.15),
            r_max: c(0.55),
            alpha_r: c(0.50),
            beta_n: x[2],
        },
        slices: vec![slice(2.0, 0.011, 1.8), slice(5.0, 0.014, 2.4)],
    };
    let disc = MarkovDiscountCurve::Flat { rate: x[3] };
    let expiry = 1.0;
    let payments: Vec<f64> = (1..=12).map(|k| expiry + 0.25 * k as f64).collect();
    let smile = price_markov_cdx_option_smile(
        &model,
        &MarkovCdxOptionSmileSpec {
            expiry,
            payment_times: payments.clone(),
            accrual_fractions: Vec::new(),
            strikes: vec![c(0.0135)],
            notional: c(100.0),
            include_fep: true,
            settles_accrual: true,
        },
        &disc,
        cfg,
    )
    .expect("Markov CDX option smile");
    let swaption = price_markov_tranche_swaption(
        &model,
        &MarkovTrancheSwaptionSpec {
            side: MarkovOptionSide::Payer,
            notional: c(100.0),
            attachment: c(0.04),
            detachment: c(0.12),
            forward_convention: ForwardTrancheConvention::SpotAttachmentForwardWindow,
            exercise_times: vec![expiry],
            payment_times: payments,
            accrual_fractions: Vec::new(),
            strike_spread: c(0.030),
            strike_upfront_fraction: T::zero(),
            settles_accrual: true,
        },
        &disc,
        cfg,
    )
    .expect("Markov tranche swaption");
    let point = smile.points[0];
    [
        point.payer_price,
        point.black_implied_vol.expect("CDX Black implied vol"),
        swaption.npv,
    ]
}

/// 5-bank, 2-asset network with a defaulter, cash- and leverage-driven partial
/// liquidators, a full liquidator and a cash-rich bank, coupled to a CCP waterfall.
/// Inputs `x = [e_1, L_02, X_20, S_0, gamma_0, alpha_0, IM_0, DF_1]`; outputs the
/// greatest-equilibrium systemic loss, defaulter payment and fire-sale price.
fn eval_systemic_firesale<T: Real>(cfg: &SystemicClearingConfig, x: [T; 8]) -> [T; 3] {
    let c = T::from_f64;
    let row = |r: &[f64]| r.iter().copied().map(c).collect::<Vec<T>>();
    let mut liabilities: Vec<Vec<T>> = [
        [0.0, 25.0, 20.0, 15.0, 10.0],
        [5.0, 0.0, 30.0, 10.0, 15.0],
        [0.0, 15.0, 0.0, 40.0, 20.0],
        [0.0, 10.0, 50.0, 0.0, 15.0],
        [0.0, 20.0, 35.0, 55.0, 0.0],
    ]
    .iter()
    .map(|r| row(r))
    .collect();
    liabilities[0][2] = x[1];
    let mut holdings: Vec<Vec<T>> = [[2.0, 1.5], [3.0, 2.0], [2.5, 2.0], [1.5, 1.0], [2.0, 1.0]]
        .iter()
        .map(|r| row(r))
        .collect();
    holdings[2][0] = x[2];
    let spec = SystemicClearingSpec {
        liquid_buffers: vec![c(10.0), x[0], c(42.0), c(25.0), c(140.0)],
        illiquid_holdings: holdings,
        initial_prices: vec![x[3], c(10.0)],
        interbank_liabilities: liabilities,
        external_liabilities: row(&[50.0, 40.0, 25.0, 20.0, 10.0]),
        liquid_recovery_alpha: vec![x[5], c(0.90), c(0.85), c(0.88), c(0.95)],
        illiquid_recovery_beta: row(&[0.75, 0.85, 0.80, 0.82, 0.90]),
        liquidation_weights: [[1.0, 1.0], [0.9, 0.8], [1.0, 0.85], [0.95, 1.0], [1.0, 1.0]]
            .iter()
            .map(|r| row(r))
            .collect(),
        leverage_caps: vec![None, None, Some(c(1.60)), Some(c(1.30)), Some(c(10.0))],
        interbank_risk_weight: T::one(),
        impact_model: PriceImpactModel::Exponential,
        impact_gamma: vec![x[4], c(0.030)],
        linear_price_floor_fraction: T::zero(),
        ccp_waterfall: Some(CcpWaterfallSpec {
            member_default_loss: row(&[85.0, 20.0, 15.0, 15.0, 10.0]),
            initial_margin: vec![x[6], c(15.0), c(12.0), c(12.0), c(10.0)],
            default_fund: vec![c(12.0), x[7], c(5.0), c(5.0), c(4.0)],
            vmgh_eligible_gains: row(&[5.0, 4.0, 3.0, 2.0, 2.0]),
            vmgh_haircut_cap: c(0.75),
            skin_in_the_game: c(8.0),
            assessment_caps: row(&[10.0, 5.0, 4.0, 4.0, 3.0]),
            vmgh_placement: VmghPlacement::AfterDefaulterIm,
        }),
    };
    let eq = try_solve_systemic_clearing_branch(&spec, ClearingEquilibriumBranch::Greatest, cfg)
        .expect("systemic clearing equilibrium");
    [
        eq.total_systemic_loss,
        eq.payments[0],
        eq.clearing_prices[0],
    ]
}

pub fn benchmark_markov_loss_smile_and_systemic_firesale_parity_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    let id = "ext_33_sprint5_markov_loss_smile_and_systemic_firesale_parity";
    let desc = "Single-pass Dual<4> 2D Markov BSLP CDX smile (1D-IFT Black vol) + discrete-adjoint tranche swaption and Dual<8> active-regime Newton-IFT systemic clearing/fire-sale vs central bump-and-reprice FD";
    let tol = 5.0e-4;
    if configured_counts(1, 5).1 == 0 {
        return zero_sample_row(id, desc, tol);
    }
    let markov_cfg = MarkovLossSolverConfig {
        x_grid_points: if scale >= 5 { 21 } else { 17 },
        time_steps_per_year: if scale >= 5 { 24 } else { 20 },
        positivity_cfl_cap: None,
        ..MarkovLossSolverConfig::default()
    };
    let pool = if scale >= 5 { 40 } else { 30 };
    let sys_cfg = SystemicClearingConfig::default();
    let x_markov = [0.42_f64, 0.14, 3.5, 0.03];
    let h_markov = [1e-5; 4];
    let x_sys = [30.0_f64, 20.0, 2.5, 10.0, 0.025, 0.80, 25.0, 6.0];
    let h_sys = [1e-4, 1e-4, 1e-4, 1e-4, 1e-5, 1e-4, 1e-4, 1e-4];
    // 3 Markov primals + 4x3 partials, then 3 clearing primals + 8x3 partials.
    const WEIGHTS: [f64; 42] = [1.0; 42];

    bench_parity_pair(
        id,
        desc,
        tol,
        "ext_33",
        reversed,
        &WEIGHTS,
        || {
            let mut out = Vec::with_capacity(42);
            central_fd_vec(&mut out, x_markov, h_markov, |x| {
                eval_markov_smile(&markov_cfg, pool, x)
            });
            central_fd_vec(&mut out, x_sys, h_sys, |x| {
                eval_systemic_firesale(&sys_cfg, x)
            });
            out
        },
        || {
            let mut out = Vec::with_capacity(42);
            dual_unpack_vec(&mut out, x_markov, |x| {
                eval_markov_smile(&markov_cfg, pool, x)
            });
            dual_unpack_vec(&mut out, x_sys, |x| eval_systemic_firesale(&sys_cfg, x));
            out
        },
    )
}

// ==== ext_34 ====
// Extended Suite 34: dynamic SA-CCR / SA-CVA / Endgame KVA and hierarchical MLQMC
// basket Greeks, both through 8-lane `TapeVar8` SIMD AAD.

use ql_mc::{
    GbmLocalVolMlqmcSpec, MlqmcFixedAllocation, MlqmcGbmScheme, MlqmcLocalVol, MlqmcPayoff,
    MlqmcScrambleMode, SobolFamily, try_price_and_greeks_gbm_mlqmc_simd_aad,
    try_price_gbm_mlqmc_real,
};
use ql_xva::{
    CamFxForward, CamFxOption, CamVanillaSwap, CgXvaConfig, CgXvaCreditFactorSpec,
    CgXvaHazardCurveSpec, CgXvaMarketExtensions, CgXvaMarketInputs, CgXvaTradeSpec, CgXvaWwrSpec,
    CgXvaZeroCurveSpec, DynamicCapitalGradientBundle, DynamicCapitalKvaOptions,
    DynamicCapitalKvaSpec, DynamicCvaHedgeSpec, DynamicInternalModelRwaSpec, SmoothClampMode,
    SurrogateAdjointMode, try_compute_dynamic_capital_kva_simd_aad,
    try_evaluate_dynamic_capital_kva,
};

fn kva_hazard(rates: [f64; 3]) -> CgXvaHazardCurveSpec {
    CgXvaHazardCurveSpec {
        pillar_times: vec![1.0, 3.0, 5.0],
        hazard_rates: rates.to_vec(),
    }
}

fn kva_market() -> (CgXvaMarketInputs<f64>, CgXvaMarketExtensions<f64>) {
    let curve = |ccy: &str, rates: [f64; 5]| CgXvaZeroCurveSpec {
        ccy: ccy.into(),
        pillar_times: vec![0.5, 1.0, 2.0, 5.0, 10.0],
        zero_rates: rates.to_vec(),
    };
    let market = CgXvaMarketInputs {
        reference_date: ymd(2025, 1, 2),
        zero_curves: vec![
            curve("USD", [0.043, 0.041, 0.039, 0.038, 0.037]),
            curve("EUR", [0.028, 0.027, 0.026, 0.025, 0.024]),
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
        cpty_hazard: kva_hazard([0.018, 0.022, 0.026]),
        own_hazard: kva_hazard([0.008, 0.010, 0.012]),
        lgd_counterparty: 0.60,
        lgd_own: 0.60,
        funding_borrow_spread: 0.006,
        funding_lend_spread: 0.003,
        im_funding_spread: 0.005,
        csa_threshold: None,
    };
    // Bilateral wrong-way risk: CrLgm1f counterparty/own credit factors correlated with USD rates.
    let ext = CgXvaMarketExtensions::default()
        .with_credit_factors(vec![
            CgXvaCreditFactorSpec {
                ccy_idx: 0,
                reversion: 0.06,
                vol: 0.010,
                hazard_curve: kva_hazard([0.018, 0.022, 0.026]),
            },
            CgXvaCreditFactorSpec {
                ccy_idx: 0,
                reversion: 0.05,
                vol: 0.008,
                hazard_curve: kva_hazard([0.008, 0.010, 0.012]),
            },
        ])
        .with_full_correlation(vec![
            vec![1.00, 0.40, -0.20, 0.25, -0.15],
            vec![0.40, 1.00, 0.25, 0.0375, -0.015],
            vec![-0.20, 0.25, 1.00, -0.0375, 0.015],
            vec![0.25, 0.0375, -0.0375, 1.00, 0.20],
            vec![-0.15, -0.015, 0.015, 0.20, 1.00],
        ]);
    (market, ext)
}

fn kva_options() -> DynamicCapitalKvaOptions<f64> {
    let mut cap = DynamicCapitalKvaSpec::basel_endgame_default(0.11);
    cap.capital_funding_spread = 0.003;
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
    DynamicCapitalKvaOptions::new(cap)
        .with_wwr(CgXvaWwrSpec::bilateral(0, 1))
        .with_surrogate_adjoint_mode(SurrogateAdjointMode::FullRegressionVjp)
        .with_record_t0_snapshot(false)
}

fn kva_trades() -> Vec<CgXvaTradeSpec> {
    let swap = |ccy_idx, notional, fixed_rate, start_time, payment_times: Vec<f64>, is_payer| {
        CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
            ccy_idx,
            notional,
            fixed_rate,
            start_time,
            accruals: vec![1.0; payment_times.len()],
            payment_times,
            is_payer,
        })
    };
    vec![
        swap(0, 5_000_000.0, 0.036, 0.0, vec![1.0, 2.0, 3.0, 4.0], true),
        swap(1, 3_000_000.0, 0.025, 0.5, vec![1.5, 2.5, 3.5], false),
        CgXvaTradeSpec::FxForward(CamFxForward::from_strike(1, 2_000_000.0, 1.11, 2.0, true)),
        CgXvaTradeSpec::FxOption(CamFxOption::call(1, 1_500_000.0, 1.12, 2.0, true)),
    ]
}

/// Bumped inputs `x = [z_USD(1y), FX spot, h_cpty(1y), sigma_IR(USD), hurdle, output floor]`.
fn kva_bump(
    market: &CgXvaMarketInputs<f64>,
    opt: &DynamicCapitalKvaOptions<f64>,
    x: [f64; 6],
) -> (CgXvaMarketInputs<f64>, DynamicCapitalKvaOptions<f64>) {
    let (mut m, mut o) = (market.clone(), opt.clone());
    m.zero_curves[0].zero_rates[1] = x[0];
    m.fx_spots[0] = x[1];
    m.cpty_hazard.hazard_rates[0] = x[2];
    m.ir_vols[0] = x[3];
    o.capital.hurdle_rate = x[4];
    o.capital.output_floor_ratio = x[5];
    (m, o)
}

fn kva_grads(g: &DynamicCapitalGradientBundle) -> [f64; 6] {
    let b = &g.ext.base;
    [
        b.d_zero_rates[0][1],
        b.d_fx_spots[0],
        b.d_cpty_hazard_rates[0],
        b.d_ir_vols[0],
        g.capital.d_hurdle_rate,
        g.capital.d_output_floor_ratio,
    ]
}

/// 3-asset smile-local-vol basket call; `x = [S_0..2, sigma_0..2, rho_10, rho_20, rho_21, r, T]`.
fn mlqmc_basket_spec(x: [f64; 11]) -> GbmLocalVolMlqmcSpec<f64> {
    GbmLocalVolMlqmcSpec {
        spots: x[0..3].to_vec(),
        vols: x[3..6].to_vec(),
        dividends: vec![0.01, 0.02, 0.015],
        weights: vec![0.4, 0.35, 0.25],
        corr: GbmLocalVolMlqmcSpec::correlation_matrix_from_lower(3, &x[6..9])
            .expect("MLQMC correlation"),
        rate: x[9],
        maturity: x[10],
        base_steps: 2,
        scheme: MlqmcGbmScheme::AntitheticMilstein,
        local_vol: MlqmcLocalVol::ParametricSmile {
            skew: -0.15,
            convexity: 0.06,
            basket_coupling: 0.08,
        },
        pre_integrate: true,
    }
}

pub fn benchmark_dynamic_capital_kva_and_mlqmc_simd_aad_parity_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    let id = "ext_34_sprint5_dynamic_capital_kva_and_mlqmc_simd_aad_parity";
    let desc = "8-lane TapeVar8 SIMD AAD dynamic SA-CCR/SA-CVA/Endgame-floor KVA (full-regression VJP) + hierarchical MLQMC basket Greeks vs central bump-and-reprice FD";
    let tol = 5.0e-4;
    if configured_counts(1, 5).1 == 0 {
        return zero_sample_row(id, desc, tol);
    }
    let cfg = CgXvaConfig::default()
        .with_paths(if scale >= 5 { 64 } else { 32 })
        .with_seed(0x5506);
    let times = [0.5, 1.0, 2.0, 3.0];
    let (market, ext) = kva_market();
    let opt = kva_options();
    let trades = kva_trades();
    let x_kva = [0.041_f64, 1.10, 0.018, 0.012, 0.11, 0.725];
    let h_kva = [1e-6, 1e-5, 1e-6, 1e-6, 1e-6, 1e-6];

    let alloc = MlqmcFixedAllocation {
        log2_points_per_level: if scale >= 5 {
            vec![6, 5, 3]
        } else {
            vec![5, 4, 2]
        },
        replicates: 8,
        seed: 808,
        sobol_family: SobolFamily::JoeKuoD6,
        direction_seed: 1,
        scramble_mode: MlqmcScrambleMode::OwenDigitalNet,
    };
    let payoff = MlqmcPayoff::BasketCall { strike: 100.0 };
    let x_mc = [
        100.0_f64, 104.0, 96.0, 0.22, 0.27, 0.24, 0.50, -0.25, 0.35, 0.04, 1.0,
    ];
    let h_mc = [
        1e-3, 1e-3, 1e-3, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4,
    ];
    // KVA + total XVA primals and 6x2 partials, then MLQMC price and 11 Greeks.
    const WEIGHTS: [f64; 26] = [
        1e-4, 1e-4, // KVA, total XVA (notionals in millions)
        1e-6, 1e-6, 1e-6, 1e-6, 1e-6, 1e-6, // rate, FX, hazard partials
        1e-6, 1e-6, 1e-6, 1e-6, 1e-6, 1e-6, // IR vol, hurdle, output-floor partials
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, // MLQMC price + Greeks
    ];

    bench_parity_pair(
        id,
        desc,
        tol,
        "ext_34",
        reversed,
        &WEIGHTS,
        || {
            let mut out = Vec::with_capacity(26);
            central_fd_vec(&mut out, x_kva, h_kva, |x| {
                let (m, o) = kva_bump(&market, &opt, x);
                let v = try_evaluate_dynamic_capital_kva(&cfg, &m, &ext, &o, &trades, &times)
                    .expect("dynamic capital KVA");
                [v.kva, v.total_xva]
            });
            central_fd_vec(&mut out, x_mc, h_mc, |x| {
                [
                    try_price_gbm_mlqmc_real(&mlqmc_basket_spec(x), &payoff, &alloc)
                        .expect("MLQMC basket price"),
                ]
            });
            out
        },
        || {
            let mut out = Vec::with_capacity(26);
            let (m, o) = kva_bump(&market, &opt, black_box(x_kva));
            let rep =
                try_compute_dynamic_capital_kva_simd_aad(&cfg, &m, &ext, &o, &trades, &times, None)
                    .expect("dynamic capital KVA SIMD AAD");
            out.extend([rep.valuation.kva, rep.valuation.total_xva]);
            let (gk, gt) = (
                kva_grads(&rep.kva_gradients),
                kva_grads(&rep.total_xva_gradients),
            );
            for j in 0..6 {
                out.extend([gk[j], gt[j]]);
            }
            let mc = try_price_and_greeks_gbm_mlqmc_simd_aad(
                &mlqmc_basket_spec(black_box(x_mc)),
                &payoff,
                &alloc,
            )
            .expect("MLQMC SIMD AAD");
            out.push(mc.price);
            out.extend_from_slice(&mc.deltas);
            out.extend_from_slice(&mc.vegas);
            out.extend_from_slice(&mc.corr_lower_sensitivities);
            out.extend([mc.rate_sensitivity, mc.maturity_sensitivity]);
            out
        },
    )
}

// ==== ext_35 ====

use ql_dml::nonlinear_fbsde::{
    DbdpConfig, DbdpSolution, FbsdeBasisKind, FbsdeDriverReal, FbsdeDriverSpec, FbsdeObstacleSpec,
    FbsdePayoffKind, FbsdeSimd8Config, ForwardSdeSpec, NonlinearFbsdeIftSpec,
    NonlinearFbsdeProblem, try_compute_fbsde_simd8_sensitivities,
    try_eval_fbsde_frozen_policy_primal, try_solve_dbdp, try_solve_dbdp_ift,
};
use ql_instruments::OptionType;
use ql_levy::{
    CirClockParams, MomentCertifiedCosConfig, NigSato, NormalInverseGaussian, OptionSurfaceSlice,
    SatoCalibrationFamily, SatoProcess, SurfaceCalibrationConfig, TimeChangedLevy,
    calibrate_sato_surface_ift, try_cos_sato_price_strip_simd, try_cos_tclp_price_strip,
};
use ql_vol::implied_black_vol;

/// NIG-CIR TCLP certified-COS call strip; `x = [spot, nig_delta, cir_kappa, cir_xi]`.
fn eval_tclp_strip<T: Real>(cfg: &MomentCertifiedCosConfig, x: [T; 4]) -> [T; 3] {
    let c = T::from_f64;
    let model = TimeChangedLevy::unleveraged(
        NormalInverseGaussian::pure_jump(c(15.0), c(-3.5), x[1]),
        CirClockParams::new(T::one(), x[2], c(1.15), x[3]),
    );
    let strikes = [90.0, 100.0, 110.0].map(c);
    let p = try_cos_tclp_price_strip(
        &model,
        x[0],
        &strikes,
        c(0.03),
        c(0.01),
        c(0.75),
        OptionType::Call,
        cfg,
    )
    .expect("TCLP certified COS")
    .prices;
    [p[0], p[1], p[2]]
}

/// Two-slice NIG-Sato implied-vol surface with deterministic noise (overdetermined fit).
fn sato_noisy_surface(
    spot: f64,
    truth: &NigSato,
    cos: &MomentCertifiedCosConfig,
) -> Vec<OptionSurfaceSlice> {
    let (r, q) = (0.03, 0.01);
    let noise = [0.004, -0.003, 0.002, -0.004];
    [
        (0.5, [88.0, 96.0, 104.0, 112.0]),
        (1.5, [82.0, 94.0, 106.0, 118.0]),
    ]
    .iter()
    .enumerate()
    .map(|(s, &(t, ks))| {
        let fwd = spot * ((r - q) * t).exp();
        let ots: Vec<OptionType> = ks
            .iter()
            .map(|&k| {
                if k >= fwd {
                    OptionType::Call
                } else {
                    OptionType::Put
                }
            })
            .collect();
        let px = try_cos_sato_price_strip_simd(truth, spot, &ks, &ots, r, q, t, cos)
            .expect("Sato COS")
            .0;
        let sign = if s == 0 { 1.0 } else { -1.0 };
        let ivs = (0..ks.len())
            .map(|j| {
                implied_black_vol(fwd, ks[j], t, px[j] * (r * t).exp(), ots[j].is_call())
                    .expect("Sato IV")
                    + sign * noise[j]
            })
            .collect();
        OptionSurfaceSlice {
            expiry: t,
            rate: r,
            div_yield: q,
            strikes: ks.to_vec(),
            implied_vols: ivs,
            option_types: ots,
            weights: None,
        }
    })
    .collect()
}

/// Bergman two-rate 2D basket call DBDP stepwise-IFT spec; `x = [s0_0, vol_0, r_l, r_b]`.
fn fbsde_ift_spec<T: Real>(n_paths: usize, x: [T; 4]) -> NonlinearFbsdeIftSpec<T> {
    let c = T::from_f64;
    let rho = c(0.35);
    let payoff = FbsdePayoffKind::ArithmeticBasketCall {
        strike: 100.0,
        weights: vec![0.5, 0.5],
    };
    NonlinearFbsdeIftSpec {
        spots: vec![x[0], c(102.0)],
        drifts: vec![x[2], x[2]],
        dividends: vec![c(0.03), c(0.03)],
        vols: vec![x[1], c(0.22)],
        corr: vec![vec![T::one(), rho], vec![rho, T::one()]],
        maturity: c(0.5),
        driver: FbsdeDriverReal::Bergman {
            lending_rate: x[2],
            borrowing_rate: x[3],
            ref_rate: x[2],
            smoothing_eps: 0.25,
        },
        terminal_payoff: payoff,
        obstacle: FbsdeObstacleSpec::Unreflected,
        basis: FbsdeBasisKind::HermitePolynomial { degree: 2 },
        n_steps: 4,
        n_paths,
        ridge_lambda: 1e-4,
        newton_tol: 1e-12,
        max_newton_iters: 30,
        svd_rel_tol: 1e-12,
        payoff_smoothing_eps: 0.5,
        obstacle_smoothing_eps: 0.0,
        antithetic: true,
        seed: 1234,
    }
}

/// Primal scalar `DBDP` counterpart to [`fbsde_ift_spec`] for fair scalar central-FD timing.
fn fbsde_ift_primal_y0(n_paths: usize, x: [f64; 4]) -> f64 {
    let prob = NonlinearFbsdeProblem {
        forward_sde: ForwardSdeSpec::GbmLogNormal {
            spots: vec![x[0], 102.0],
            drifts: vec![x[2], x[2]],
            dividends: vec![0.03, 0.03],
            vols: vec![x[1], 0.22],
            corr: vec![vec![1.0, 0.35], vec![0.35, 1.0]],
        },
        driver: FbsdeDriverSpec::Bergman {
            lending_rate: x[2],
            borrowing_rate: x[3],
            ref_rate: x[2],
            smoothing_eps: 0.25,
        },
        terminal_payoff: FbsdePayoffKind::ArithmeticBasketCall {
            strike: 100.0,
            weights: vec![0.5, 0.5],
        },
        obstacle: FbsdeObstacleSpec::Unreflected,
        maturity: 0.5,
        n_steps: 4,
    };
    let cfg = DbdpConfig {
        basis: FbsdeBasisKind::HermitePolynomial { degree: 2 },
        n_paths,
        ridge_lambda: 1e-4,
        newton_tol: 1e-12,
        max_newton_iters: 30,
        antithetic: true,
        seed: 1234,
        payoff_smoothing_eps: 0.5,
        obstacle_smoothing_eps: 0.0,
    };
    try_solve_dbdp(&prob, &cfg).expect("DBDP primal f64").y0
}

/// 3D Bergman Bermudan basket call with a frozen DBDP policy for SIMD-AAD vs FD.
fn fbsde_bermudan_fixture(scale: usize) -> (NonlinearFbsdeProblem, DbdpSolution) {
    let payoff = FbsdePayoffKind::ArithmeticBasketCall {
        strike: 100.0,
        weights: vec![0.4, 0.35, 0.25],
    };
    let prob = NonlinearFbsdeProblem {
        forward_sde: ForwardSdeSpec::gbm_equicorrelated(3, 100.0, 0.01, 0.04, 0.22, 0.35),
        driver: FbsdeDriverSpec::Bergman {
            lending_rate: 0.01,
            borrowing_rate: 0.06,
            ref_rate: 0.01,
            smoothing_eps: 0.05,
        },
        terminal_payoff: payoff.clone(),
        obstacle: FbsdeObstacleSpec::SinglyReflected {
            lower_payoff: payoff,
            exercise_mask: None,
        },
        maturity: 0.5,
        n_steps: if scale >= 5 { 8 } else { 6 },
    };
    let cfg = DbdpConfig {
        basis: FbsdeBasisKind::HermitePolynomial { degree: 2 },
        n_paths: 1024,
        ridge_lambda: 1e-5,
        seed: 313,
        ..DbdpConfig::default()
    };
    let policy = try_solve_dbdp(&prob, &cfg).expect("Bergman 3D DBDP policy");
    (prob, policy)
}

fn bump_gbm(
    p: &mut NonlinearFbsdeProblem,
    f: impl FnOnce(&mut [f64], &mut [f64], &mut [Vec<f64>]),
) {
    let ForwardSdeSpec::GbmLogNormal {
        spots, vols, corr, ..
    } = &mut p.forward_sde
    else {
        unreachable!("GBM fixture")
    };
    f(spots, vols, corr);
}

fn bump_bergman(p: &mut NonlinearFbsdeProblem, d_lend: f64, d_borrow: f64) {
    let FbsdeDriverSpec::Bergman {
        lending_rate,
        borrowing_rate,
        ..
    } = &mut p.driver
    else {
        unreachable!("Bergman fixture")
    };
    *lending_rate += d_lend;
    *borrowing_rate += d_borrow;
}

pub fn benchmark_tclp_sato_and_nonlinear_fbsde_simd_aad_parity_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    let id = "ext_35_sprint5_tclp_sato_and_nonlinear_fbsde_simd_aad_parity";
    let desc = "Dual<4> NIG-CIR TCLP certified COS + NIG-Sato surface 2nd-order IFT + Dual<4> DBDP stepwise IFT + 8-lane TapeVar8 frozen-policy FBSDE SIMD-AAD vs central bump/recalibrate FD";
    let tol = 5.0e-4;
    if configured_counts(1, 5).1 == 0 {
        return zero_sample_row(id, desc, tol);
    }

    let cos_cfg = MomentCertifiedCosConfig {
        fixed_terms: Some(if scale >= 5 { 256 } else { 192 }),
        ..MomentCertifiedCosConfig::default()
    };
    let x_tclp = [100.0_f64, 0.45, 2.0, 0.70];
    let h_tclp = [1e-2, 1e-5, 1e-5, 1e-5];

    let spot = 100.0;
    let cal_cfg = SurfaceCalibrationConfig::default();
    let truth = SatoProcess::new(NormalInverseGaussian::pure_jump(14.5, -3.4, 0.44), 0.62);
    let slices = sato_noisy_surface(spot, &truth, &cal_cfg.cos_config);
    let n_quotes = slices.iter().map(|s| s.strikes.len()).sum::<usize>();
    let quotes = [(0usize, 1usize), (1, 2)];
    let h_sig = 2e-5;
    let calibrate = |s: &[OptionSurfaceSlice], init| {
        calibrate_sato_surface_ift(spot, s, &SatoCalibrationFamily::NigSato(init), &cal_cfg)
            .expect("NIG-Sato surface calibration")
    };

    let ift_paths = if scale >= 5 { 384 } else { 256 };
    let x_ift = [100.0_f64, 0.20, 0.015, 0.065];
    let h_ift = [1e-4, 1e-5, 1e-5, 1e-5];

    let (prob, policy) = fbsde_bermudan_fixture(scale);
    let simd_cfg = FbsdeSimd8Config {
        n_eval_paths: if scale >= 5 { 1024 } else { 512 },
        seed: 7777,
        payoff_smoothing_eps: 0.05,
        obstacle_smoothing_eps: 0.25,
        ..FbsdeSimd8Config::default()
    };
    let primal = |p: &NonlinearFbsdeProblem| {
        try_eval_fbsde_frozen_policy_primal(p, &policy, &simd_cfg)
            .expect("frozen-policy primal")
            .0
    };

    let weights: Vec<f64> = (0..38)
        .map(|i| if i % 7 == 0 { 1.0 } else { 1e-2 })
        .collect();
    bench_parity_pair(
        id,
        desc,
        tol,
        "ext_35",
        reversed,
        &weights,
        || {
            let mut out = Vec::with_capacity(38);
            central_fd_vec(&mut out, x_tclp, h_tclp, |x| eval_tclp_strip(&cos_cfg, x));
            let base = calibrate(black_box(&slices), truth);
            let SatoCalibrationFamily::NigSato(star) = base.calibrated else {
                unreachable!("NIG-Sato family")
            };
            out.extend_from_slice(&base.ift.params);
            for &(s, j) in &quotes {
                let (mut up, mut dn) = (slices.clone(), slices.clone());
                up[s].implied_vols[j] += h_sig;
                dn[s].implied_vols[j] -= h_sig;
                let (pu, pd) = (
                    calibrate(&up, star).ift.params,
                    calibrate(&dn, star).ift.params,
                );
                out.extend((0..4).map(|p| (pu[p] - pd[p]) / (2.0 * h_sig)));
            }
            central_fd_vec(&mut out, x_ift, h_ift, |x| {
                [fbsde_ift_primal_y0(ift_paths, x)]
            });
            let p0 = black_box(&prob);
            out.push(primal(p0));
            out.push(central_fd_clone(
                p0,
                1e-3,
                |p, d| bump_gbm(p, |s, _, _| s[0] += d),
                primal,
            ));
            out.push(central_fd_clone(
                p0,
                1e-4,
                |p, d| bump_gbm(p, |_, v, _| v[1] += d),
                primal,
            ));
            out.push(central_fd_clone(
                p0,
                1e-4,
                |p, d| {
                    bump_gbm(p, |_, _, c| {
                        c[0][2] += d;
                        c[2][0] += d;
                    })
                },
                primal,
            ));
            out.push(central_fd_clone(
                p0,
                1e-4,
                |p, d| bump_bergman(p, 0.0, d),
                primal,
            ));
            out.push(central_fd_clone(
                p0,
                1e-4,
                |p, d| bump_bergman(p, d, 0.0),
                primal,
            ));
            out
        },
        || {
            let mut out = Vec::with_capacity(38);
            dual_unpack_vec(&mut out, x_tclp, |x| eval_tclp_strip(&cos_cfg, x));
            let rep = calibrate(black_box(&slices), truth);
            out.extend_from_slice(&rep.ift.params);
            for &(s, j) in &quotes {
                let q = slices[..s].iter().map(|sl| sl.strikes.len()).sum::<usize>() + j;
                out.extend((0..4).map(|p| rep.ift.dtheta_dsigma[p * n_quotes + q]));
            }
            dual_unpack_vec(&mut out, x_ift, |x| {
                [try_solve_dbdp_ift(&fbsde_ift_spec(ift_paths, x))
                    .expect("DBDP IFT Dual<4>")
                    .y0]
            });
            let g = try_compute_fbsde_simd8_sensitivities(black_box(&prob), &policy, &simd_cfg)
                .expect("FBSDE SIMD8 AAD");
            out.extend_from_slice(&[
                g.eval_y0,
                g.d_spots[0],
                g.d_vols[1],
                g.d_corr[0][2],
                g.d_r_b,
                g.d_r_l,
            ]);
            out
        },
    )
}

// ==== ext_36 ====

use ql_ad::{Dual, Dual2};
use ql_math::bivariate_student_t_cdf;
use ql_models::{CertifiedCosConfig, QrhMatrixRiccatiSpec, try_price_qrh_matrix_riccati_spx};

/// Moment-matched lognormal two-asset basket call;
/// `x = [s1, s2, vol1, vol2, rho, rate, expiry, strike]`.
fn basket_call_mm<T: Real>(x: [T; 8]) -> T {
    let [s1, s2, v1, v2, rho, r, t, k] = x;
    let (w1, w2) = (0.6, 0.4);
    let g = (r * t).exp();
    let fwd = (s1 * w1 + s2 * w2) * g;
    let m2 = (s1 * s1 * (w1 * w1) * (v1 * v1 * t).exp()
        + s2 * s2 * (w2 * w2) * (v2 * v2 * t).exp()
        + s1 * s2 * (2.0 * w1 * w2) * (rho * v1 * v2 * t).exp())
        * g
        * g;
    let sd = (m2 / (fwd * fwd)).ln().sqrt();
    let d1 = (fwd / k).ln() / sd + sd * 0.5;
    (fwd * d1.norm_cdf() - k * (d1 - sd).norm_cdf()) / g
}

/// Value, gradient and upper-triangular Hessian by scalar central differences.
fn fd_jet<const N: usize>(
    out: &mut Vec<f64>,
    x0: [f64; N],
    h: [f64; N],
    f: impl Fn([f64; N]) -> f64,
) {
    let (x0, h) = (black_box(x0), black_box(h));
    let f0 = f(x0);
    let shifted = |i: usize, si: f64, j: usize, sj: f64| {
        let mut x = x0;
        x[i] += si * h[i];
        x[j] += sj * h[j];
        f(x)
    };
    let fp: [f64; N] = std::array::from_fn(|i| shifted(i, 1.0, i, 0.0));
    let fm: [f64; N] = std::array::from_fn(|i| shifted(i, -1.0, i, 0.0));
    out.push(f0);
    out.extend((0..N).map(|i| (fp[i] - fm[i]) / (2.0 * h[i])));
    for i in 0..N {
        out.push((fp[i] - 2.0 * f0 + fm[i]) / (h[i] * h[i]));
        for j in i + 1..N {
            let cross =
                shifted(i, 1.0, j, 1.0) - shifted(i, 1.0, j, -1.0) - shifted(i, -1.0, j, 1.0)
                    + shifted(i, -1.0, j, -1.0);
            out.push(cross / (4.0 * h[i] * h[j]));
        }
    }
}

/// Value, gradient and upper-triangular Hessian from one `Dual2<N>` pass.
fn dual2_jet<const N: usize>(
    out: &mut Vec<f64>,
    x0: [f64; N],
    f: impl Fn([Dual2<N>; N]) -> Dual2<N>,
) {
    let x0 = black_box(x0);
    let v = f(std::array::from_fn(|i| Dual2::variable(x0[i], i)));
    out.push(v.val);
    out.extend_from_slice(&v.d1);
    for i in 0..N {
        out.extend_from_slice(&v.d2[i][i..]);
    }
}

/// QRH Matrix-Riccati certified-COS SPX call strip;
/// `x = [a, b, c, lambda, eta, rho]`.
fn eval_qrh_strip<T: Real>(cfg: &CertifiedCosConfig, x: [T; 6]) -> [T; 3] {
    let c = T::from_f64;
    let spec = QrhMatrixRiccatiSpec {
        a: x[0],
        b: x[1],
        c: x[2],
        lambda: x[3],
        theta0: c(0.01),
        eta: x[4],
        rho: x[5],
        factor_weights: vec![c(0.55), c(0.45)],
        factor_mean_reversions: vec![c(0.5), c(6.0)],
        initial_factors: vec![c(0.02), c(-0.01)],
    };
    let strikes = [90.0, 100.0, 110.0].map(c);
    let p = try_price_qrh_matrix_riccati_spx(
        &spec,
        c(100.0),
        &strikes,
        c(0.02),
        c(0.0),
        c(0.5),
        true,
        Some(cfg),
    )
    .expect("QRH Matrix-Riccati SPX strip")
    .option_prices;
    [p[0], p[1], p[2]]
}

pub fn benchmark_dual_simd_and_qrh_turbo_parity_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    let id = "ext_36_sprint5_dual_simd_and_qrh_turbo_parity";
    let desc = "SIMD Dual<8>/Dual2<8> basket jet + bivariate Student-t analytical Dual2<3> jet + Dual<6> QRH Matrix-Riccati SDA holomorphic-adjoint COS vs scalar central FD";
    let tol = 5.0e-4;
    if configured_counts(1, 5).1 == 0 {
        return zero_sample_row(id, desc, tol);
    }

    let x_bkt = [100.0_f64, 95.0, 0.25, 0.30, 0.40, 0.03, 1.5, 100.0];
    let h_bkt = [1e-2, 1e-2, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-2];
    let mut x_bkt_otm = x_bkt;
    x_bkt_otm[7] = 115.0;
    let t_pts = [(0.3_f64, -0.4, 0.35, 5.0), (-1.1, 0.7, -0.5, 3.5)];
    let h_t = [1e-3; 3];
    let qrh_cfg = CertifiedCosConfig {
        eps_trunc: if scale >= 5 { 1e-9 } else { 1e-8 },
        eps_series: if scale >= 5 { 1e-9 } else { 1e-8 },
        moment_order: 8,
        smoothness_order_s: 8,
        max_terms: 4096,
    };
    let x_qrh = [0.45_f64, -0.08, 0.015, 1.2, 0.45, -0.85];
    let h_qrh = [1e-5; 6];

    // 45 basket jet + 9 Dual<8> + 2 x 10 Student-t jets + 21 QRH.
    let weights: Vec<f64> = (0..95)
        .map(|i| if i % 5 == 0 { 1.0 } else { 1e-2 })
        .collect();
    bench_parity_pair(
        id,
        desc,
        tol,
        "ext_36",
        reversed,
        &weights,
        || {
            let mut out = Vec::with_capacity(95);
            fd_jet(&mut out, x_bkt, h_bkt, basket_call_mm);
            central_fd_vec(&mut out, x_bkt_otm, h_bkt, |x| [basket_call_mm(x)]);
            for &(h, k, rho, nu) in &t_pts {
                fd_jet(&mut out, [h, k, rho], h_t, |x| {
                    bivariate_student_t_cdf(x[0], x[1], x[2], nu).expect("bivariate t")
                });
            }
            central_fd_vec(&mut out, x_qrh, h_qrh, |x| eval_qrh_strip(&qrh_cfg, x));
            out
        },
        || {
            let mut out = Vec::with_capacity(95);
            dual2_jet(&mut out, x_bkt, basket_call_mm);
            dual_unpack_vec(&mut out, x_bkt_otm, |x: [Dual<8>; 8]| [basket_call_mm(x)]);
            for &(h, k, rho, nu) in &t_pts {
                dual2_jet(&mut out, [h, k, rho], |x| {
                    bivariate_student_t_cdf(x[0], x[1], x[2], nu).expect("bivariate t jet")
                });
            }
            dual_unpack_vec(&mut out, x_qrh, |x| eval_qrh_strip(&qrh_cfg, x));
            out
        },
    )
}

def_ordered_forwarders! {
    benchmark_qg2f_sv_cms_and_sv_jy_inflation_parity => benchmark_qg2f_sv_cms_and_sv_jy_inflation_parity_ordered,
    benchmark_lsc_dispersion_and_fx_triangle_local_corr_parity => benchmark_lsc_dispersion_and_fx_triangle_local_corr_parity_ordered,
    benchmark_markov_loss_smile_and_systemic_firesale_parity => benchmark_markov_loss_smile_and_systemic_firesale_parity_ordered,
    benchmark_dynamic_capital_kva_and_mlqmc_simd_aad_parity => benchmark_dynamic_capital_kva_and_mlqmc_simd_aad_parity_ordered,
    benchmark_tclp_sato_and_nonlinear_fbsde_simd_aad_parity => benchmark_tclp_sato_and_nonlinear_fbsde_simd_aad_parity_ordered,
    benchmark_dual_simd_and_qrh_turbo_parity => benchmark_dual_simd_and_qrh_turbo_parity_ordered,
}
