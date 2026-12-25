//! Extended statistical timing and hard numerical/AD parity benchmark suites covering
//! FX Heston-SLV TARF ADI (`fx_slv_tarf_adi`), multi-curve RFR SV FMM (`fmm_rfr_sv`),
//! dated 3F Jarrow-Yildirim inflation (`dated_jy3f`), multi-currency CAM Heston SV
//! (`cross_asset_model::heston_sv`), 2D Bates/Kou SVJ ADI-PIDE (`svj_pide`), 3F hybrid
//! XCCY PRDC/Bermudan (`xccy_prdc_3f`), 2F SSRD callable bond
//! (`stochastic_credit_callable_bond`), 2F seasonal gas storage/swing
//! (`schwartz_smith_storage_swing_2f`), and enhanced MPoR-CSA/WWR/KVA/pre-deal/KKT XVA
//! (`cg_xva_csa_wwr_predeal`).
//!
//! Registered in [`crate::extended_parity_suite_registry`] separately from the
//! frozen 210-suite [`crate::benchmark_suite_registry`].

use std::hint::black_box;
use std::sync::Arc;

use crate::harness::{
    BenchConfig, ComparisonRow, configured_counts, def_ordered_forwarders, patch_row_parity,
    run_comparison_ordered, zero_sample_row,
};
use ql_ad::{Dual, Real};
use ql_commodities::{
    CommodityFuturesCurve, Pde2fConfig, SchwartzSmith2fParams, SeasonalParams, Storage2fSpec,
    Swing2fSpec, SwingStrike, TakeOrPayPenalty, TerminalInventoryRule, price_storage_2f_pde,
    price_swing_2f_pde,
};
use ql_curves::{FlatForwardCurve, SwapPayment, SwapValuationDates};
use ql_fixed_income::{
    BondCreditCurve, LgmCallPutPriceQuote, SsrdRateCreditModel, StochasticCreditCallPutEvent,
    StochasticCreditCallableBondEngine, StochasticCreditCallableBondSpec,
    StochasticCreditPdeConfig, StochasticCreditRecoveryMode, solve_stochastic_credit_bond_oas,
};
use ql_fx::{
    Adi3dConfig, CallableTarnPrdcSpec, FxSkewSpec, FxSlvAdiCalibrationConfig, FxSlvHestonParams,
    FxSlvTarfAdiConfig, FxSlvTarfSpec, FxTarfDirection, PrdcFundingLeg, TargetRedemptionStyle,
    XccyHybrid3fModel, XccyMarketCurves, try_calibrate_fx_slv_adi,
    try_price_callable_tarn_prdc_adi_3d, try_price_fx_slv_tarf_adi_at,
};
use ql_inflation::{
    AnalyticJy3fEngine, CpiInterpolation, DatedJy3fModel, DatedLpiSwap, DatedLpiSwapKind,
    DatedLpiSwapTerms, DatedMultiplicativeSeasonality, InflationSwapSide, JarrowYildirimParams,
    Jy3fMarket, Jy3fParams, MonthlyCpiHistory, MonthlyCpiIndex, MonthlyZeroCurve,
    MonthlyZeroExtrapolation, MonthlyZeroTerms, cpi_month_offset,
};
use ql_instruments::OptionType;
use ql_models::cross_asset_model::{
    AnalyticCcLgmFxHestonEngine, CamHestonCalibrationConfig, CamHestonSmileQuote,
    FxHestonComponent, IrLgm1fParametrization, calibrate_cam_fx_heston_smile,
};
use ql_models::{BatesParams, CertifiedCosConfig, CosHestonEngine, HestonParams};
use ql_pde::{AdiScheme, SvjAdiConfig, SvjExerciseStyle, SvjPideEngine, SvjPideParams};
use ql_rates::{
    FmmCapletKind, FmmCapletSpec, FmmRfrSvModel, FmmSvDynamics, FmmSwaptionKind, FmmSwaptionSpec,
    RfrRateType, build_fmm_correlation_matrix, try_price_fmm_caplet, try_price_fmm_swaption,
};
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DateGenerationRule, DayCounter, Frequency, Period,
    ScheduleBuilder,
};
use ql_xva::{
    CamAmcBasisKind, CamFxForward, CamVanillaSwap, CgXvaBaseNettingCache, CgXvaCompressionKktSpec,
    CgXvaConfig, CgXvaCreditFactorSpec, CgXvaCsaSpec, CgXvaEnhancedOptions, CgXvaHazardCurveSpec,
    CgXvaKvaSpec, CgXvaMarketExtensions, CgXvaMarketInputs, CgXvaTradeSpec, CgXvaWwrSpec,
    CgXvaZeroCurveSpec, MvaDimMode, try_build_cg_xva_compression_spec,
    try_evaluate_cg_xva_enhanced, try_optimize_cg_xva_compression_kkt,
};

pub(super) fn ymd(y: i32, m: u8, d: u8) -> Date {
    Date::from_ymd(y, m, d).expect("valid date")
}

#[allow(clippy::too_many_arguments)]
pub(super) fn bench_parity_pair(
    id: &'static str,
    desc: &'static str,
    tol: f64,
    tag: &str,
    rev: bool,
    weights: &[f64],
    base: impl Fn() -> Vec<f64>,
    sota: impl Fn() -> Vec<f64>,
) -> ComparisonRow {
    let cfg = BenchConfig::one_per_sample(1, 5);
    if cfg.samples == 0 {
        return zero_sample_row(id, desc, tol);
    }
    let (mut lb, mut ls) = (None, None);
    let mut row = run_comparison_ordered(
        id,
        desc,
        cfg,
        tol,
        rev,
        || {
            let out = base();
            let s = weighted_checksum(&out, weights);
            lb = Some(out);
            s
        },
        || {
            let out = sota();
            let s = weighted_checksum(&out, weights);
            ls = Some(out);
            s
        },
    );
    let (Some(b), Some(s)) = (lb, ls) else {
        return zero_sample_row(id, desc, tol);
    };
    assert_eq!(b.len(), weights.len(), "{tag} weights length mismatch");
    let md = max_rel_diff(&s, &b, tol, tag);
    patch_row_parity(&mut row, md);
    row
}

fn weighted_checksum(out: &[f64], weights: &[f64]) -> f64 {
    debug_assert_eq!(out.len(), weights.len());
    out.iter().zip(weights).map(|(&v, &w)| v * w).sum::<f64>() / out.len() as f64
}

pub(super) fn central_fd_vec<const N: usize, const M: usize>(
    out: &mut Vec<f64>,
    x0: [f64; N],
    h: [f64; N],
    mut f: impl FnMut([f64; N]) -> [f64; M],
) {
    let x0 = black_box(x0);
    let h = black_box(h);
    out.extend_from_slice(&f(x0));
    for j in 0..N {
        let (mut up, mut dn) = (x0, x0);
        up[j] += h[j];
        dn[j] -= h[j];
        let (vp, vm) = (f(up), f(dn));
        let inv = 0.5 / h[j];
        for k in 0..M {
            out.push((vp[k] - vm[k]) * inv);
        }
    }
}

pub(super) fn dual_unpack_vec<const N: usize, const M: usize>(
    out: &mut Vec<f64>,
    x0: [f64; N],
    mut f: impl FnMut([Dual<N>; N]) -> [Dual<N>; M],
) {
    let x0 = black_box(x0);
    let d: [Dual<N>; N] = std::array::from_fn(|i| Dual::variable(x0[i], i));
    let vs = f(d);
    for v in vs {
        out.push(v.val);
    }
    for j in 0..N {
        for v in vs {
            out.push(v.d[j]);
        }
    }
}

pub(super) fn central_fd_clone<S: Clone>(
    s: &S,
    h: f64,
    mut bump: impl FnMut(&mut S, f64),
    mut f: impl FnMut(&S) -> f64,
) -> f64 {
    let (mut up, mut dn) = (s.clone(), s.clone());
    bump(&mut up, h);
    bump(&mut dn, -h);
    (f(&up) - f(&dn)) / (2.0 * h)
}

fn max_rel_diff(sota: &[f64], base: &[f64], lim: f64, tag: &str) -> f64 {
    assert_eq!(sota.len(), base.len(), "{tag} length mismatch");
    let mut md = 0.0_f64;
    for (i, (&s, &b)) in sota.iter().zip(base).enumerate() {
        let rel = (s - b).abs() / b.abs().max(1.0);
        assert!(
            rel < lim,
            "{tag}[{i}] sota={s:.8e} base={b:.8e} rel={rel:.3e} >= {lim:.3e}"
        );
        md = md.max(rel);
    }
    md
}

// ============================================================================
// Extended Suite 26: FX Heston-SLV TARF ADI + FMM RFR SV + Dated JY 3F
// ============================================================================

fn lift_slv_cal<T: Real>(
    base: &ql_fx::FxSlvAdiCalibration<f64>,
    r_dom: T,
) -> ql_fx::FxSlvAdiCalibration<T> {
    let f = |v: f64| T::from_f64(v);
    ql_fx::FxSlvAdiCalibration {
        params: FxSlvHestonParams {
            spot: f(base.params.spot),
            r_dom,
            r_for: f(base.params.r_for),
            v0: f(base.params.v0),
            kappa: f(base.params.kappa),
            theta: f(base.params.theta),
            vol_of_vol: f(base.params.vol_of_vol),
            rho: f(base.params.rho),
            mixing_factor: f(base.params.mixing_factor),
        },
        expiry: base.expiry,
        times: base.times.clone(),
        log_spot_grid: base.log_spot_grid.clone(),
        spot_grid: base.spot_grid.clone(),
        dx: base.dx.clone(),
        z_grid: base.z_grid.clone(),
        dz: base.dz.clone(),
        v_grid: base.v_grid.clone(),
        leverage_slices: base
            .leverage_slices
            .iter()
            .map(|r| r.iter().copied().map(f).collect())
            .collect(),
        terminal_density_xz: base.terminal_density_xz.iter().copied().map(f).collect(),
        marginal_log_spot_density: base
            .marginal_log_spot_density
            .iter()
            .copied()
            .map(f)
            .collect(),
        conditional_variance_terminal: base
            .conditional_variance_terminal
            .iter()
            .copied()
            .map(f)
            .collect(),
        slice_masses: base.slice_masses.iter().copied().map(f).collect(),
        slice_variance_means: base.slice_variance_means.iter().copied().map(f).collect(),
        slice_cir_means: base.slice_cir_means.iter().copied().map(f).collect(),
        total_mass: f(base.total_mass),
    }
}

fn eval_sprint3_tarf<T: Real>(
    base_cal: &ql_fx::FxSlvAdiCalibration<f64>,
    tarf_cfg: &FxSlvTarfAdiConfig,
    spot: T,
    v0: T,
    r_dom: T,
) -> T {
    let cal_t = lift_slv_cal(base_cal, r_dom);
    let spec = FxSlvTarfSpec {
        notional: T::one(),
        strike: T::from_f64(1.105),
        target_cap: T::from_f64(0.085),
        initial_accumulated_gain: T::zero(),
        direction: FxTarfDirection::Bullish,
        upside_leverage: T::one(),
        downside_leverage: T::from_f64(2.0),
        fixing_cap: None,
        fixing_floor: None,
        spot_barrier: None,
        fixing_times: vec![0.25, 0.50, 0.75],
        settlement_times: vec![0.27, 0.52, 0.77],
        redemption_style: TargetRedemptionStyle::ExactCap,
        smoothing_eps: 1e-4,
    };
    try_price_fx_slv_tarf_adi_at(&cal_t, spot, v0, &spec, tarf_cfg)
        .expect("FX SLV TARF ADI")
        .npv
}

fn eval_sprint3_fmm<T: Real>(ois_r: T, ibor_r: T, vol_scale: T) -> T {
    let as_of = ymd(2026, 1, 2);
    let tenors = vec![0.0, 0.5, 1.0, 1.5, 2.0, 2.5];
    let m = tenors.len() - 1;
    let ois_c = FlatForwardCurve::new(as_of, ois_r);
    let ibor_c = FlatForwardCurve::new(as_of, ibor_r);
    let rho_v = vec![T::from_f64(-0.35); m];
    let corr =
        build_fmm_correlation_matrix(&tenors, 0.12, 0.45, 0.85, &rho_v, &rho_v).expect("FMM corr");
    let model = FmmRfrSvModel::from_curves(
        tenors,
        &ois_c,
        &ibor_c,
        vec![T::from_f64(0.02); m],
        vec![T::from_f64(0.02); m],
        vec![vol_scale * 0.22; m],
        vec![vol_scale * 0.24; m],
        vec![1.0; m],
        FmmSvDynamics::HestonCir {
            v0: T::one(),
            kappa_v: T::from_f64(1.5),
            theta_v: T::one(),
            xi_v: T::from_f64(0.30),
        },
        corr,
    )
    .expect("FMM model");
    let cap = try_price_fmm_caplet(
        &model,
        &FmmCapletSpec {
            period_idx: 2,
            kind: FmmCapletKind::Ois(RfrRateType::BackwardLooking),
            notional: T::from_f64(100.0),
            strike: T::from_f64(0.036),
            is_caplet: true,
        },
    )
    .expect("FMM caplet")
    .price;
    let swp = try_price_fmm_swaption(
        &model,
        &FmmSwaptionSpec {
            start_idx: 1,
            end_idx: 5,
            exercise_time: 0.5,
            kind: FmmSwaptionKind::Ois(RfrRateType::BackwardLooking),
            notional: T::from_f64(100.0),
            strike: T::from_f64(0.036),
            is_payer: true,
        },
    )
    .expect("FMM swaption")
    .price;
    cap + swp
}

struct Jy3fBenchCtx {
    as_of: Date,
    idx: MonthlyCpiIndex,
    history: MonthlyCpiHistory,
    seasonality: DatedMultiplicativeSeasonality,
    dc: DayCounter,
    cal: Arc<BitsetCalendar>,
    base_m: Date,
    base_cpi: f64,
    pillars: Vec<Date>,
}

impl Jy3fBenchCtx {
    fn new() -> Self {
        let as_of = ymd(2025, 4, 15);
        let idx = MonthlyCpiIndex::eu_hicpxt();
        let dc = DayCounter::Act365Fixed;
        let base_m = cpi_month_offset(as_of, -3).unwrap();
        let avail_m = idx.availability_month(as_of).unwrap();
        let mut rows = Vec::new();
        let mut base_cpi = 100.0;
        for k in -24..=0 {
            let m = cpi_month_offset(avail_m, k).unwrap();
            let lvl = 100.0 * (1.022_f64).powf((k + 24) as f64 / 12.0);
            if m == base_m {
                base_cpi = lvl;
            }
            rows.push((m, lvl));
        }
        let history = MonthlyCpiHistory::try_new(&idx, rows).unwrap();
        let seasonality = DatedMultiplicativeSeasonality::from_unnormalized(
            ymd(2020, 1, 1),
            [
                0.996, 1.001, 1.006, 1.004, 1.002, 1.000, 0.995, 0.997, 1.001, 1.003, 1.000, 0.995,
            ],
        )
        .unwrap();
        let pillars = [0, 12, 24, 60]
            .into_iter()
            .map(|k| cpi_month_offset(base_m, k).unwrap())
            .collect();
        Self {
            as_of,
            idx,
            history,
            seasonality,
            dc,
            cal: Arc::new(BitsetCalendar::null_calendar()),
            base_m,
            base_cpi,
            pillars,
        }
    }

    fn eval_lpi<T: Real>(&self, z_shift: T, disc_r: T, sig_cpi: T) -> T {
        let rates = [0.022, 0.0235, 0.025, 0.0265]
            .into_iter()
            .map(|r| T::from_f64(r) + z_shift)
            .collect();
        let terms = MonthlyZeroTerms {
            reference_date: self.as_of,
            base_month: self.base_m,
            base_cpi: self.base_cpi,
            clock: self.dc.clone(),
            seasonality: None,
            extrapolation: MonthlyZeroExtrapolation::Flat,
        };
        let zc = MonthlyZeroCurve::new(terms, self.pillars.clone(), rates).unwrap();
        let disc = FlatForwardCurve::new(self.as_of, disc_r);
        let mkt = Jy3fMarket {
            as_of: self.as_of,
            zero_curve: &zc,
            seasonality: Some(&self.seasonality),
            discount: &disc,
            discount_clock: &self.dc,
            dates: SwapValuationDates::at(self.as_of),
        };
        let model = DatedJy3fModel::new(Jy3fParams::from_constant(
            self.as_of,
            self.dc.clone(),
            JarrowYildirimParams {
                a_nom: T::from_f64(0.05),
                sigma_nom: T::from_f64(0.0085),
                a_real: T::from_f64(0.035),
                sigma_real: T::from_f64(0.0065),
                sigma_cpi: sig_cpi,
                rho_nom_real: T::from_f64(0.55),
                rho_nom_cpi: T::from_f64(-0.20),
                rho_real_cpi: T::from_f64(0.25),
            },
        ))
        .unwrap();
        let sched = ScheduleBuilder::new(
            self.as_of,
            ymd(2028, 4, 15),
            Period::from(Frequency::Annual),
            self.cal.clone(),
        )
        .convention(BusinessDayConvention::Unadjusted)
        .termination_convention(BusinessDayConvention::Unadjusted)
        .rule(DateGenerationRule::Forward)
        .try_build()
        .unwrap();
        let pay = SwapPayment {
            calendar: self.cal.as_ref(),
            convention: BusinessDayConvention::Unadjusted,
            lag_business_days: 0,
        };
        let lpi = DatedLpiSwap::from_schedule(
            &sched,
            DatedLpiSwapTerms {
                index: self.idx.clone(),
                side: InflationSwapSide::PayFixed,
                kind: DatedLpiSwapKind::PeriodicCompounded,
                notional: T::from_f64(100.0),
                tenor: Period::from(Frequency::Annual),
                day_counter: self.dc.clone(),
                lpi_payment: pay,
                fixed_payment: pay,
                observation_lag_months: 3,
                interpolation: CpiInterpolation::Linear,
                floor_rate: T::zero(),
                cap_rate: T::from_f64(0.05),
            },
        )
        .unwrap();
        AnalyticJy3fEngine::new(&model)
            .price_lpi_swap_analytic(&lpi, &self.history, &mkt, T::from_f64(0.024))
            .unwrap()
            .npv
    }
}

fn eval_ext_26<T: Real>(
    base_cal: &ql_fx::FxSlvAdiCalibration<f64>,
    tarf_cfg: &FxSlvTarfAdiConfig,
    jy: &Jy3fBenchCtx,
    xs: [T; 3],
) -> [T; 3] {
    let c = T::from_f64;
    [
        eval_sprint3_tarf(base_cal, tarf_cfg, xs[0], xs[1], xs[2]),
        eval_sprint3_fmm(
            c(0.032) + xs[2] - c(0.03),
            c(0.036) + xs[2] - c(0.03),
            T::one() + xs[1] - c(0.025),
        ),
        jy.eval_lpi(xs[2] - c(0.03), xs[2], c(0.022) + (xs[1] - c(0.025)) * 0.2),
    ]
}

pub fn benchmark_sprint3_fx_slv_fmm_rfr_sv_and_jy3f_parity_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    let id = "ext_26_sprint3_fx_slv_tarf_fmm_rfr_sv_and_jy3f_parity";
    let desc = "Single-pass Dual<3> FX Heston-SLV TARF 3D ADI + multi-curve FMM RFR SV + Dated JY 3F LPI vs central bump-and-reprice FD";
    let tol = 5.0e-4;
    if configured_counts(1, 5).1 == 0 {
        return zero_sample_row(id, desc, tol);
    }
    let p_slv = FxSlvHestonParams {
        spot: 1.10,
        r_dom: 0.03,
        r_for: 0.01,
        v0: 0.025,
        kappa: 2.0,
        theta: 0.022,
        vol_of_vol: 0.25,
        rho: -0.40,
        mixing_factor: 0.85,
    };
    let cal_cfg = FxSlvAdiCalibrationConfig {
        nx: if scale >= 5 { 41 } else { 31 },
        nv: if scale >= 5 { 21 } else { 15 },
        nt: if scale >= 5 { 24 } else { 18 },
        rannacher_steps: 2,
        predictor_corrector_steps: 2,
        leverage_prob_eps: 1e-4,
    };
    let flat_lv = |_t: f64, _s: f64| Ok(0.14);
    let base_cal = try_calibrate_fx_slv_adi(&p_slv, 0.80, &flat_lv, &cal_cfg).expect("SLV cal");
    let tarf_cfg = FxSlvTarfAdiConfig {
        nx: if scale >= 5 { 31 } else { 25 },
        nv: if scale >= 5 { 13 } else { 11 },
        na: if scale >= 5 { 11 } else { 9 },
        steps_per_fixing: 6,
        rannacher_steps: 2,
    };
    let jy = Jy3fBenchCtx::new();
    let base_x = [1.10_f64, 0.025, 0.03];
    let h = [1e-4, 1e-5, 1e-5];
    const WEIGHTS: [f64; 12] = [
        1.0, 1.0, 1.0, // primals
        1e-2, 1e-2, 1e-2, // spot partials
        1e-4, 1e-4, 1e-4, // variance/vol partials
        1e-4, 1e-4, 1e-4, // rate partials
    ];

    bench_parity_pair(
        id,
        desc,
        tol,
        "ext_26",
        reversed,
        &WEIGHTS,
        || {
            let mut out = Vec::with_capacity(12);
            central_fd_vec(&mut out, base_x, h, |xs| {
                eval_ext_26(&base_cal, &tarf_cfg, &jy, xs)
            });
            out
        },
        || {
            let mut out = Vec::with_capacity(12);
            dual_unpack_vec(&mut out, base_x, |xs| {
                eval_ext_26(&base_cal, &tarf_cfg, &jy, xs)
            });
            out
        },
    )
}

// ============================================================================
// Extended Suite 27: Multi-Currency CAM Heston SV COS + Optimality IFT Calib
// ============================================================================

fn run_cam_fx_cal<T: Real>(
    base_quotes: &[(f64, f64, bool, f64)],
    cal_cfg: &CamHestonCalibrationConfig,
    bumps: [T; 4],
) -> [T; 4] {
    let c = T::from_f64;
    let dc = FlatForwardCurve::new(Date(0), c(0.035));
    let fc = FlatForwardCurve::new(Date(0), c(0.015));
    let ir_d = IrLgm1fParametrization::from_lgm_constant(c(0.04), c(0.010)).unwrap();
    let ir_f = IrLgm1fParametrization::from_lgm_constant(c(0.03), c(0.008)).unwrap();
    let init_fx = FxHestonComponent::try_new(c(1.20), c(0.032), c(1.8), c(0.024), c(0.28)).unwrap();
    let qs: Vec<CamHestonSmileQuote<T>> = base_quotes
        .iter()
        .enumerate()
        .map(|(i, &(e, k, is_call, p))| {
            let bp = if i < 4 { c(p) + bumps[i] } else { c(p) };
            CamHestonSmileQuote::price(e, c(k), is_call, bp)
        })
        .collect();
    let res = calibrate_cam_fx_heston_smile(
        &ir_d,
        &ir_f,
        &dc,
        &fc,
        &init_fx,
        c(0.25),
        c(-0.20),
        c(0.15),
        c(-0.30),
        c(0.08),
        c(-0.05),
        &qs,
        cal_cfg,
    )
    .expect("CAM FX Heston calib");
    [
        res.fx.v0(),
        res.fx.theta(),
        res.fx.sigma_v(),
        res.rho_fx_var,
    ]
}

pub fn benchmark_cam_heston_sv_cos_and_ift_calib_parity_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    let id = "ext_27_sprint4_cam_heston_sv_cos_and_ift_calib_parity";
    let desc = "Single-pass Dual<4> CAM FX-Heston certified-COS optimality IFT calibration vs 8x central bump-and-reprice LM recalibration";
    let tol = 5.0e-4;
    if configured_counts(1, 5).1 == 0 {
        return zero_sample_row(id, desc, tol);
    }

    let cos_cfg = CertifiedCosConfig {
        eps_trunc: if scale >= 5 { 1e-10 } else { 1e-9 },
        eps_series: if scale >= 5 { 1e-10 } else { 1e-9 },
        moment_order: 6,
        smoothness_order_s: 8,
        max_terms: 512,
    };
    let cal_cfg = CamHestonCalibrationConfig {
        tol: 1e-10,
        calibrate_kappa: false,
        cos_config: cos_cfg,
        ..CamHestonCalibrationConfig::default()
    };

    let dc = FlatForwardCurve::new(Date(0), 0.035);
    let fc = FlatForwardCurve::new(Date(0), 0.015);
    let ir_d = IrLgm1fParametrization::from_lgm_constant(0.04, 0.010).unwrap();
    let ir_f = IrLgm1fParametrization::from_lgm_constant(0.03, 0.008).unwrap();
    let true_fx = FxHestonComponent::try_new(1.20, 0.025, 1.8, 0.030, 0.35).unwrap();
    let true_eng = AnalyticCcLgmFxHestonEngine::try_new(
        &ir_d, &ir_f, &true_fx, 0.25, -0.20, 0.15, -0.45, 0.08, -0.05,
    )
    .unwrap()
    .with_cos_config(cos_cfg);

    let mut base_quotes = Vec::new();
    for &exp in &[0.5_f64, 1.5] {
        let fwd = true_fx.fx_forward(&dc, &fc, exp);
        for &m in &[0.90_f64, 1.00, 1.10] {
            let k = fwd * m;
            let px = true_eng.price(&dc, &fc, exp, k, m >= 1.0).unwrap();
            base_quotes.push((exp, k, m >= 1.0, px));
        }
    }
    let h = [1e-5_f64; 4];
    const WEIGHTS: [f64; 20] = [
        1.0, 1.0, 1.0, 1.0, // calibrated parameters
        1e-2, 1e-2, 1e-2, 1e-2, // quote-price partials
        1e-2, 1e-2, 1e-2, 1e-2, 1e-2, 1e-2, 1e-2, 1e-2, 1e-2, 1e-2, 1e-2, 1e-2,
    ];

    bench_parity_pair(
        id,
        desc,
        tol,
        "ext_27",
        reversed,
        &WEIGHTS,
        || {
            let mut out = Vec::with_capacity(20);
            central_fd_vec(&mut out, [0.0; 4], h, |b| {
                run_cam_fx_cal(&base_quotes, &cal_cfg, b)
            });
            out
        },
        || {
            let mut out = Vec::with_capacity(20);
            dual_unpack_vec(&mut out, [0.0; 4], |b| {
                run_cam_fx_cal(&base_quotes, &cal_cfg, b)
            });
            out
        },
    )
}

// ============================================================================
// Extended Suite 28: 2D Bates SVJ ADI-PIDE American LCP + 3F XCCY PRDC
// ============================================================================

fn eval_svj_american_put<T: Real>(eng: &SvjPideEngine, spot: T, r: T, v0: T, sigma_v: T) -> T {
    let bates = BatesParams {
        heston: HestonParams {
            v0,
            kappa: T::from_f64(1.5),
            theta: T::from_f64(0.04),
            sigma_v,
            rho: T::from_f64(-0.60),
        },
        lambda: T::from_f64(0.5),
        mu_j: T::from_f64(-0.06),
        sigma_j: T::from_f64(0.14),
    };
    let params = SvjPideParams::from_bates_params(&bates, spot, r, T::from_f64(0.01));
    eng.price_vanilla(
        &params,
        T::from_f64(100.0),
        T::from_f64(1.0),
        false,
        SvjExerciseStyle::American,
        &[],
    )
    .expect("SVJ American LCP")
    .price
}

fn eval_prdc_3f<T: Real>(adi_cfg: &Adi3dConfig, spot: T, r_dom: T, r_for: T) -> T {
    let today = ymd(2026, 1, 2);
    let c_dom = FlatForwardCurve::new(today, r_dom);
    let c_for = FlatForwardCurve::new(today, r_for);
    let curves = XccyMarketCurves::single_foreign_curve(&c_dom, &c_for);
    let model = XccyHybrid3fModel::constant_vol(
        spot,
        T::from_f64(0.05),
        T::from_f64(0.008),
        T::from_f64(0.06),
        T::from_f64(0.011),
        T::from_f64(0.11),
        T::from_f64(0.35),
        T::from_f64(0.25),
        T::from_f64(-0.30),
        FxSkewSpec::FlatLognormal,
    );
    let spec = CallableTarnPrdcSpec::uniform(
        T::from_f64(100.0),
        &[1.0, 2.0, 3.0],
        T::from_f64(0.12),
        T::from_f64(0.06),
        T::zero(),
        T::from_f64(0.10),
        None,
        T::one(),
        None,
        PrdcFundingLeg::OutrightNote {
            include_principal: true,
        },
        None,
    );
    try_price_callable_tarn_prdc_adi_3d(&model, &curves, &spec, adi_cfg)
        .expect("3F PRDC ADI")
        .npv
}

pub fn benchmark_svj_pide_lcp_and_xccy_prdc_3f_adi_parity_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    let id = "ext_28_sprint4_svj_pide_lcp_and_xccy_prdc_3f_adi_parity";
    let desc = "Single-pass Dual<4> 2D Bates SVJ ADI-PIDE American LCP + Dual<3> 3F Hybrid PRDC 3D HV-ADI vs bump-and-reprice FD + Fourier";
    let tol = 5.0e-4;
    if configured_counts(1, 5).1 == 0 {
        return zero_sample_row(id, desc, tol);
    }

    let svj_eng = SvjPideEngine::new(SvjAdiConfig {
        nx: if scale >= 5 { 61 } else { 45 },
        nv: if scale >= 5 { 21 } else { 15 },
        nt: if scale >= 5 { 30 } else { 20 },
        scheme: AdiScheme::HundsdorferVerwer,
        ..SvjAdiConfig::default()
    })
    .unwrap();
    let adi_cfg = Adi3dConfig {
        n_dom: if scale >= 5 { 11 } else { 9 },
        n_for: if scale >= 5 { 11 } else { 9 },
        n_fx: if scale >= 5 { 35 } else { 27 },
        steps_per_period: 5,
        rannacher_steps: 2,
        ..Default::default()
    };

    // Quick Fourier check on European Bates parity:
    let bates_ref = BatesParams {
        heston: HestonParams {
            v0: 0.04,
            kappa: 1.5,
            theta: 0.04,
            sigma_v: 0.30,
            rho: -0.60,
        },
        lambda: 0.5,
        mu_j: -0.06,
        sigma_j: 0.14,
    };
    let euro_pide = svj_eng
        .price_vanilla(
            &SvjPideParams::from_bates_params(&bates_ref, 100.0, 0.04, 0.01),
            100.0,
            1.0,
            false,
            SvjExerciseStyle::European,
            &[],
        )
        .unwrap()
        .price;
    let euro_cos =
        CosHestonEngine::default().price_bates(&bates_ref, 100.0, 100.0, 0.04, 0.01, 1.0, false);
    assert!(
        (euro_pide - euro_cos).abs() < 0.05,
        "SVJ European Bates PIDE ({euro_pide}) vs COS ({euro_cos})"
    );

    let x_svj = [100.0_f64, 0.04, 0.04, 0.30];
    let h_svj = [1e-2, 1e-4, 1e-4, 1e-4];
    let x_prdc = [145.0_f64, 0.015, 0.045];
    let h_prdc = [1e-2, 1e-4, 1e-4];
    const WEIGHTS: [f64; 9] = [
        1.0, 1e-2, 1e-4, 1e-4, 1e-4, // SVJ primal + spot/rate/vol partials
        1.0, 1e-2, 1e-4, 1e-4, // PRDC primal + spot/rate partials
    ];

    bench_parity_pair(
        id,
        desc,
        tol,
        "ext_28",
        reversed,
        &WEIGHTS,
        || {
            let mut out = Vec::with_capacity(9);
            central_fd_vec(&mut out, x_svj, h_svj, |x| {
                [eval_svj_american_put(&svj_eng, x[0], x[1], x[2], x[3])]
            });
            central_fd_vec(&mut out, x_prdc, h_prdc, |x| {
                [eval_prdc_3f(&adi_cfg, x[0], x[1], x[2])]
            });
            out
        },
        || {
            let mut out = Vec::with_capacity(9);
            dual_unpack_vec(&mut out, x_svj, |x| {
                [eval_svj_american_put(&svj_eng, x[0], x[1], x[2], x[3])]
            });
            dual_unpack_vec(&mut out, x_prdc, |x| {
                [eval_prdc_3f(&adi_cfg, x[0], x[1], x[2])]
            });
            out
        },
    )
}

// ============================================================================
// Extended Suite 29: 2F SSRD Callable Bond + 2F Gas Storage/Swing HV-ADI
// ============================================================================

fn eval_ssrd_oas<T: Real>(
    cfg: StochasticCreditPdeConfig,
    r_rf: T,
    h: T,
    sig_l: T,
    target_clean: T,
) -> T {
    let as_of = ymd(2025, 1, 2);
    let mat = ymd(2028, 1, 2);
    let dc = DayCounter::Act365Fixed;
    let rf = FlatForwardCurve::with_day_counter(as_of, r_rf, dc.clone());
    let cc = BondCreditCurve::FlatHazardRate {
        reference_date: as_of,
        hazard_rate: h,
        day_counter: dc.clone(),
    };
    let model = SsrdRateCreditModel::new_constant(
        T::from_f64(0.05),
        T::from_f64(0.012),
        T::from_f64(0.35),
        T::from_f64(0.025),
        sig_l,
        T::from_f64(0.025),
        T::from_f64(-0.25),
    )
    .unwrap();
    let bond = StochasticCreditCallableBondSpec::from_fixed_schedule(
        as_of,
        mat,
        T::from_f64(100.0),
        T::from_f64(0.055),
        Frequency::Semiannual,
        Arc::new(BitsetCalendar::null_calendar()),
        BusinessDayConvention::Unadjusted,
        dc.clone(),
        vec![StochasticCreditCallPutEvent::bermudan_call(
            ymd(2026, 7, 2),
            LgmCallPutPriceQuote::Clean(T::from_f64(100.5)),
        )],
    )
    .unwrap();
    let eng = StochasticCreditCallableBondEngine::new(model, cfg).unwrap();
    solve_stochastic_credit_bond_oas(
        &eng,
        &bond,
        as_of,
        &rf,
        &dc,
        Some(&cc),
        T::from_f64(0.40),
        LgmCallPutPriceQuote::Clean(target_clean),
        (-0.05, 0.20),
    )
    .unwrap()
    .oas
}

fn eval_storage_and_swing_2f<T: Real>(pde_cfg: &Pde2fConfig, pillars: [T; 4]) -> T {
    let times = [0.25, 0.50, 0.75, 1.00].map(T::from_f64).to_vec();
    let curve = CommodityFuturesCurve::from_futures_pillars(
        times,
        &pillars,
        SeasonalParams {
            a1: T::from_f64(0.18),
            b1: T::from_f64(-0.06),
            a2: T::from_f64(0.03),
            b2: T::from_f64(0.01),
        },
    );
    let model = SchwartzSmith2fParams {
        kappa_chi: T::from_f64(1.65),
        sigma_chi: T::from_f64(0.40),
        mu_xi_star: T::from_f64(0.06),
        sigma_xi: T::from_f64(0.18),
        rho: T::from_f64(0.35),
    };
    let decision_times: Vec<f64> = (1..=6).map(|m| m as f64 / 6.0).collect();
    let st_spec = Storage2fSpec {
        decision_times: decision_times.clone(),
        max_capacity: 3.0,
        initial_inventory: 1.0,
        max_injection: 1.0,
        max_withdrawal: 1.0,
        ratchets: None,
        injection_loss: T::from_f64(0.01),
        withdrawal_loss: T::from_f64(0.01),
        injection_fee: T::from_f64(0.04),
        withdrawal_fee: T::from_f64(0.04),
        discount_rate: T::from_f64(0.03),
        terminal_rule: TerminalInventoryRule::ZeroSalvage,
    };
    let sw_spec = Swing2fSpec {
        decision_times,
        q_min: 0.0,
        q_max: 1.0,
        v_min: 1.0,
        v_max: 4.0,
        strike: SwingStrike::Fixed(T::from_f64(3.25)),
        option_type: OptionType::Call,
        discount_rate: T::from_f64(0.03),
        take_or_pay_penalty: TakeOrPayPenalty::HardConstraint,
    };
    let v_st = price_storage_2f_pde(&model, &curve, &st_spec, pde_cfg)
        .unwrap()
        .total_value;
    let v_sw = price_swing_2f_pde(&model, &curve, &sw_spec, pde_cfg)
        .unwrap()
        .total_value;
    v_st + v_sw
}

pub fn benchmark_ssrd_callable_bond_and_storage_swing_2f_parity_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    let id = "ext_29_sprint4_ssrd_callable_bond_and_storage_swing_2f_parity";
    let desc = "Single-pass Dual<4> 2F SSRD Callable Bond IFT OAS + 2F Seasonal Gas Storage/Swing HV-ADI vs 8x central bump-and-reprice FD";
    let tol = 5.0e-4;
    if configured_counts(1, 5).1 == 0 {
        return zero_sample_row(id, desc, tol);
    }

    let ssrd_cfg = StochasticCreditPdeConfig {
        nx: if scale >= 5 { 29 } else { 23 },
        ny: if scale >= 5 { 23 } else { 19 },
        steps_per_year: if scale >= 5 { 12 } else { 8 },
        recovery_mode: StochasticCreditRecoveryMode::RecoveryOfPar,
        smooth_exercise_eps: Some(0.15),
        ..StochasticCreditPdeConfig::default()
    };
    let comm_cfg = Pde2fConfig {
        n_chi: if scale >= 5 { 31 } else { 23 },
        n_xi: if scale >= 5 { 21 } else { 15 },
        steps_per_interval: 3,
        inventory_grid_points: 13,
        ..Pde2fConfig::default()
    };

    let x_ssrd = [0.04_f64, 0.020, 0.12, 99.2];
    let h_ssrd = [1e-4, 1e-4, 1e-4, 1e-2];
    let x_comm = [3.10_f64, 2.75, 3.30, 4.15];
    let h_comm = [1e-3, 1e-3, 1e-3, 1e-3];
    const WEIGHTS: [f64; 10] = [
        1.0, 1e-4, 1e-4, 1e-4, 1e-2, // SSRD OAS primal + rate/hazard/vol/clean-price partials
        1.0, 1e-2, 1e-2, 1e-2, 1e-2, // Storage+Swing primal + 4 futures-quote partials
    ];

    bench_parity_pair(
        id,
        desc,
        tol,
        "ext_29",
        reversed,
        &WEIGHTS,
        || {
            let mut out = Vec::with_capacity(10);
            central_fd_vec(&mut out, x_ssrd, h_ssrd, |x| {
                [eval_ssrd_oas(ssrd_cfg, x[0], x[1], x[2], x[3])]
            });
            central_fd_vec(&mut out, x_comm, h_comm, |x| {
                [eval_storage_and_swing_2f(&comm_cfg, x)]
            });
            out
        },
        || {
            let mut out = Vec::with_capacity(10);
            dual_unpack_vec(&mut out, x_ssrd, |x| {
                [eval_ssrd_oas(ssrd_cfg, x[0], x[1], x[2], x[3])]
            });
            dual_unpack_vec(&mut out, x_comm, |x| {
                [eval_storage_and_swing_2f(&comm_cfg, x)]
            });
            out
        },
    )
}

// ============================================================================
// Extended Suite 30: MPoR-CSA ColVA + CrLgm1f WWR + SA-CCR KVA + Cached
// Pre-Deal SIMD AAD + KKT-IFT Portfolio Compression
// ============================================================================

type XvaPillar6Fixture = (
    CgXvaConfig,
    CgXvaMarketInputs<f64>,
    CgXvaMarketExtensions<f64>,
    CgXvaEnhancedOptions<f64>,
    Vec<CgXvaTradeSpec>,
    Vec<CgXvaTradeSpec>,
    Vec<f64>,
);

fn build_xva_pillar6_fixture(scale: usize) -> XvaPillar6Fixture {
    let mkt = CgXvaMarketInputs {
        reference_date: ymd(2026, 2, 2),
        zero_curves: vec![
            CgXvaZeroCurveSpec {
                ccy: "USD".into(),
                pillar_times: vec![0.5, 1.0, 2.0, 4.0],
                zero_rates: vec![0.043, 0.041, 0.039, 0.038],
            },
            CgXvaZeroCurveSpec {
                ccy: "EUR".into(),
                pillar_times: vec![0.5, 1.0, 2.0, 4.0],
                zero_rates: vec![0.028, 0.027, 0.026, 0.025],
            },
        ],
        ir_reversions: vec![0.05, 0.04],
        ir_vols: vec![0.012, 0.009],
        fx_spots: vec![1.12],
        fx_vols: vec![0.10],
        correlation: vec![
            vec![1.0, 0.40, -0.20],
            vec![0.40, 1.0, 0.25],
            vec![-0.20, 0.25, 1.0],
        ],
        cpty_hazard: CgXvaHazardCurveSpec {
            pillar_times: vec![1.0, 2.0, 4.0],
            hazard_rates: vec![0.018, 0.022, 0.026],
        },
        own_hazard: CgXvaHazardCurveSpec {
            pillar_times: vec![1.0, 2.0, 4.0],
            hazard_rates: vec![0.008, 0.010, 0.012],
        },
        lgd_counterparty: 0.60,
        lgd_own: 0.60,
        funding_borrow_spread: 0.006,
        funding_lend_spread: 0.003,
        im_funding_spread: 0.005,
        csa_threshold: None,
    };
    let ext = CgXvaMarketExtensions::default()
        .with_credit_factors(vec![
            CgXvaCreditFactorSpec {
                ccy_idx: 0,
                reversion: 0.06,
                vol: 0.008,
                hazard_curve: mkt.cpty_hazard.clone(),
            },
            CgXvaCreditFactorSpec {
                ccy_idx: 0,
                reversion: 0.05,
                vol: 0.006,
                hazard_curve: mkt.own_hazard.clone(),
            },
        ])
        .with_full_correlation(vec![
            vec![1.00, 0.40, -0.20, 0.30, 0.15],
            vec![0.40, 1.00, 0.25, 0.06, 0.03],
            vec![-0.20, 0.25, 1.00, -0.06, -0.03],
            vec![0.30, 0.06, -0.06, 1.00, 0.20],
            vec![0.15, 0.03, -0.03, 0.20, 1.00],
        ]);
    let cfg = CgXvaConfig::default()
        .with_paths(if scale >= 5 { 96 } else { 48 })
        .with_dim_mode(MvaDimMode::ConditionalRegression {
            regression_degree: 2,
            basis_kind: CamAmcBasisKind::Monomial,
            ridge_lambda: 1e-4,
        });
    let opt = CgXvaEnhancedOptions::default()
        .with_csa(
            CgXvaCsaSpec::zero_threshold(1)
                .with_thresholds(1.0, 1.0)
                .with_mtas(0.15, 0.15)
                .with_csa_spread(0.0015)
                .with_mta_smooth_eps(0.05),
        )
        .with_wwr(CgXvaWwrSpec::bilateral(0, 1))
        .with_kva(CgXvaKvaSpec::new(0.10, 0.08, 0.50, 0.50))
        .with_euler_allocation(true);
    let base_trades = vec![
        CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
            ccy_idx: 0,
            notional: 50.0,
            fixed_rate: 0.038,
            start_time: 0.0,
            payment_times: vec![1.0, 2.0, 3.0],
            accruals: vec![1.0, 1.0, 1.0],
            is_payer: true,
        }),
        CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
            ccy_idx: 1,
            notional: 30.0,
            fixed_rate: 0.025,
            start_time: 0.0,
            payment_times: vec![1.0, 2.0, 3.0],
            accruals: vec![1.0, 1.0, 1.0],
            is_payer: false,
        }),
        CgXvaTradeSpec::FxForward(CamFxForward::from_strike(1, 20.0, 1.13, 2.0, true)),
        CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
            ccy_idx: 0,
            notional: 22.0,
            fixed_rate: 0.042,
            start_time: 0.0,
            payment_times: vec![1.0, 2.0, 3.0],
            accruals: vec![1.0, 1.0, 1.0],
            is_payer: false,
        }),
    ];
    let deal_trades = vec![CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
        ccy_idx: 0,
        notional: 20.0,
        fixed_rate: 0.039,
        start_time: 0.0,
        payment_times: vec![1.0, 2.0, 3.0],
        accruals: vec![1.0, 1.0, 1.0],
        is_payer: true,
    })];
    let times = vec![0.5, 1.0, 1.5, 2.0, 2.5, 3.0];
    (cfg, mkt, ext, opt, base_trades, deal_trades, times)
}

fn eval_kkt_compression_obj<T: Real>(
    base_spec: &CgXvaCompressionKktSpec<f64>,
    grad_shifts: [T; 4],
) -> T {
    let n = base_spec.initial_weights.len();
    let lifted = CgXvaCompressionKktSpec {
        baseline_xva: T::from_f64(base_spec.baseline_xva),
        initial_weights: base_spec
            .initial_weights
            .iter()
            .map(|&v| T::from_f64(v))
            .collect(),
        xva_gradient: (0..n)
            .map(|i| T::from_f64(base_spec.xva_gradient[i]) + grad_shifts[i])
            .collect(),
        xva_hessian: base_spec
            .xva_hessian
            .iter()
            .map(|r| r.iter().map(|&v| T::from_f64(v)).collect())
            .collect(),
        im_penalty_weight: T::from_f64(base_spec.im_penalty_weight),
        im_covariance: base_spec
            .im_covariance
            .iter()
            .map(|r| r.iter().map(|&v| T::from_f64(v)).collect())
            .collect(),
        transaction_costs: base_spec
            .transaction_costs
            .iter()
            .map(|&v| T::from_f64(v))
            .collect(),
        neutrality_matrix: base_spec
            .neutrality_matrix
            .iter()
            .map(|r| r.iter().map(|&v| T::from_f64(v)).collect())
            .collect(),
        neutrality_rhs: base_spec
            .neutrality_rhs
            .iter()
            .map(|&v| T::from_f64(v))
            .collect(),
        lower_bounds: base_spec
            .lower_bounds
            .iter()
            .map(|o| o.map(T::from_f64))
            .collect(),
        upper_bounds: base_spec
            .upper_bounds
            .iter()
            .map(|o| o.map(T::from_f64))
            .collect(),
    };
    try_optimize_cg_xva_compression_kkt(&lifted)
        .unwrap()
        .objective_reduction
}

pub fn benchmark_cg_xva_csa_wwr_predeal_and_kkt_parity_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    let id = "ext_30_sprint4_cg_xva_csa_wwr_predeal_simd_aad_and_kkt_parity";
    let desc = "Cached O(N_deal) 8-lane SIMD AAD incremental XVA (MPoR-CSA/WWR/KVA) + Dual<4> KKT-IFT compression vs full scratch bump-and-reprice FD";
    let tol = 5.0e-4;
    if configured_counts(1, 5).1 == 0 {
        return zero_sample_row(id, desc, tol);
    }

    let (cfg, mkt, ext, opt, base_trades, deal_trades, times) = build_xva_pillar6_fixture(scale);
    let cache =
        CgXvaBaseNettingCache::try_build(&cfg, &mkt, &ext, &opt, &base_trades, &times).unwrap();
    let mut combined_trades = base_trades.clone();
    combined_trades.extend_from_slice(&deal_trades);
    let kkt_spec = try_build_cg_xva_compression_spec(
        &cfg,
        &mkt,
        &ext,
        &opt,
        &base_trades,
        &times,
        0.05,
        vec![0.05; base_trades.len()],
        vec![Some(-0.45); base_trades.len()],
        vec![Some(0.45); base_trades.len()],
    )
    .unwrap();

    let eval_delta_total = |m: &CgXvaMarketInputs<f64>, o: &CgXvaEnhancedOptions<f64>| -> f64 {
        let vc = try_evaluate_cg_xva_enhanced(&cfg, m, &ext, o, &combined_trades, &times)
            .unwrap()
            .total_xva;
        let vb = try_evaluate_cg_xva_enhanced(&cfg, m, &ext, o, &base_trades, &times)
            .unwrap()
            .total_xva;
        vc - vb
    };

    const WEIGHTS: [f64; 13] = [
        1.0, // delta_total_xva primal
        1e-4, 1e-4, 1e-4, 1e-4, // 4 USD zero-rate partials
        1e-2, // FX spot partial
        1e-4, 1e-4, // CSA spread + KVA hurdle rate partials
        1.0,  // KKT objective reduction primal
        1e-2, 1e-2, 1e-2, 1e-2, // 4 KKT gradient-shift partials
    ];

    // 1e-7 step keeps central-FD O(h^2) truncation error well below tol across the
    // C^2 MTA smoothstep width (mta_smooth_eps = 0.05) at wide path counts.
    let (h_r, h_fx, h_c, h_k) = (1e-7, 1e-7, 1e-6, 1e-6);
    bench_parity_pair(
        id,
        desc,
        tol,
        "ext_30",
        reversed,
        &WEIGHTS,
        || {
            let (mkt_b, opt_b) = (black_box(&mkt), black_box(&opt));
            let mut out = Vec::with_capacity(13);
            out.push(eval_delta_total(mkt_b, opt_b));
            for p in 0..4 {
                out.push(central_fd_clone(
                    mkt_b,
                    h_r,
                    |m, d| m.zero_curves[0].zero_rates[p] += d,
                    |m| eval_delta_total(m, opt_b),
                ));
            }
            out.push(central_fd_clone(
                mkt_b,
                h_fx,
                |m, d| m.fx_spots[0] += d,
                |m| eval_delta_total(m, opt_b),
            ));
            out.push(central_fd_clone(
                opt_b,
                h_c,
                |o, d| o.csa.as_mut().unwrap().csa_spread += d,
                |o| eval_delta_total(mkt_b, o),
            ));
            out.push(central_fd_clone(
                opt_b,
                h_k,
                |o, d| o.kva.as_mut().unwrap().hurdle_rate += d,
                |o| eval_delta_total(mkt_b, o),
            ));
            central_fd_vec(&mut out, [0.0; 4], [1e-4; 4], |g| {
                [eval_kkt_compression_obj(&kkt_spec, g)]
            });
            out
        },
        || {
            let rep = cache
                .try_compute_incremental_xva_simd_aad(black_box(&deal_trades), None, None)
                .unwrap();
            let g = &rep.delta_total_xva_gradients;
            let mut out = Vec::with_capacity(13);
            out.push(rep.incremental.delta_total_xva);
            out.extend_from_slice(&g.ext.base.d_zero_rates[0]);
            out.push(g.ext.base.d_fx_spots[0]);
            out.push(g.csa.d_csa_spread);
            out.push(g.kva.d_hurdle_rate);
            dual_unpack_vec(&mut out, [0.0; 4], |s| {
                [eval_kkt_compression_obj(&kkt_spec, s)]
            });
            out
        },
    )
}

def_ordered_forwarders! {
    benchmark_sprint3_fx_slv_fmm_rfr_sv_and_jy3f_parity => benchmark_sprint3_fx_slv_fmm_rfr_sv_and_jy3f_parity_ordered,
    benchmark_cam_heston_sv_cos_and_ift_calib_parity => benchmark_cam_heston_sv_cos_and_ift_calib_parity_ordered,
    benchmark_svj_pide_lcp_and_xccy_prdc_3f_adi_parity => benchmark_svj_pide_lcp_and_xccy_prdc_3f_adi_parity_ordered,
    benchmark_ssrd_callable_bond_and_storage_swing_2f_parity => benchmark_ssrd_callable_bond_and_storage_swing_2f_parity_ordered,
    benchmark_cg_xva_csa_wwr_predeal_and_kkt_parity => benchmark_cg_xva_csa_wwr_predeal_and_kkt_parity_ordered,
}
