//! Multi-asset exotics, hybrid rates/FX/credit/commodities & XVA institutional desk.
//!
//! Synthesizes live FX Heston-SLV TARF ADI (`fx_slv_tarf_adi`), multi-curve RFR SV FMM
//! (`fmm_rfr_sv`), dated 3F Jarrow-Yildirim inflation (`dated_jy3f`), multi-currency CAM
//! Heston SV (`cross_asset_model::heston_sv`), 2D Bates/Kou SVJ ADI-PIDE (`svj_pide`),
//! 3F hybrid XCCY PRDC/Bermudan (`xccy_prdc_3f`), 2F SSRD callable bond
//! (`stochastic_credit_callable_bond`), 2F seasonal Schwartz-Smith gas storage/swing
//! (`schwartz_smith_storage_swing_2f`), and enhanced MPoR-CSA/WWR/KVA/pre-deal/KKT XVA
//! (`cg_xva_csa_wwr_predeal`) pipelines into a deterministic, scenario-sensitive,
//! headless-printable workstation ([`SotaCrossAssetDesk`] / [`SotaCrossAssetSnapshot`])
//! powering Tab `#154` and `--desk sota-cross-asset`.

use crate::prelude::*;
use crate::{ScenarioKind, finite_clamp};
use std::error::Error;
use std::fmt::{self, Write as _};
use std::sync::Arc;

/// Default valuation date `2026-02-02`.
const DEFAULT_REF_DATE: Date = Date::from_days(20_486);

/// Error type for [`SotaCrossAssetDesk`] and [`SotaCrossAssetSnapshot`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SotaCrossAssetDeskError(pub String);

impl SotaCrossAssetDeskError {
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }

    pub fn message(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for SotaCrossAssetDeskError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl Error for SotaCrossAssetDeskError {}

macro_rules! impl_sota_from_err {
    ($($ty:ty);* $(;)?) => {
        $(impl From<$ty> for SotaCrossAssetDeskError {
            fn from(e: $ty) -> Self { Self(e.to_string()) }
        })*
    };
}

impl_sota_from_err!(
    String; &'static str; CrossAssetError; SvjPideError; XccyPrdc3fError;
    StochasticCreditBondError; StorageSwing2fError; FxSlvAdiError;
    RatesError; Jy3fError; DatedCpiError; MonthlyZeroError; CamAmcCubeError; TimeError; MathError;
);

type DeskResult<T> = Result<T, SotaCrossAssetDeskError>;

fn ensure(ok: bool, msg: &'static str) -> DeskResult<()> {
    if ok { Ok(()) } else { Err(msg.into()) }
}

/// Pipeline 1: Multi-currency CAM Heston SV (`FxHestonComponent` & `EqHestonComponent`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CamHestonSvSummary {
    pub fx_heston_call_1y: f64,
    pub fx_heston_iv_atm_1y: f64,
    pub eq_native_call_1y: f64,
    pub eq_composite_call_1y: f64,
    pub eq_quanto_call_1y: f64,
    pub eq_quanto_adj: f64,
}

/// Pipeline 2: 2D Bates/Kou SVJ ADI-PIDE American LCP & Jump-Overshoot Barrier.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SvjPideSummary {
    pub bates_euro_put: f64,
    pub bates_amer_put: f64,
    pub early_exercise_premium: f64,
    pub kou_down_out_call: f64,
}

/// Pipeline 3: 3F Cross-Currency Hybrid Callable PRDC & FX Heston-SLV TARF.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HybridFxPrdcSlvSummary {
    pub prdc_3f_adi_npv: f64,
    pub xccy_bermudan_npv: f64,
    pub fx_slv_tarf_npv: f64,
    pub fx_slv_mass_err: f64,
}

/// Pipeline 4: 2F SSRD Correlated Rate-Credit Callable/Make-Whole Bond, FMM RFR SV & JY 3F LPI.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SsrdFmmInflationSummary {
    pub ssrd_callable_dirty: f64,
    pub ssrd_call_option_val: f64,
    pub ssrd_oas_bps: f64,
    pub ssrd_oad: f64,
    pub fmm_rfr_caplet: f64,
    pub fmm_rfr_swaption: f64,
    pub jy3f_lpi_npv: f64,
}

/// Pipeline 5: 2F Seasonal Schwartz-Smith Gas Storage & Swing HV-ADI.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StorageSwing2fSummary {
    pub storage_2f_total: f64,
    pub storage_2f_extrinsic: f64,
    pub swing_2f_total: f64,
}

/// Pipeline 6: Collateralized MPoR-CSA (`ColVA`), `CrLgm1f` WWR, SA-CCR `KVA`,
/// Euler Allocation, Pre-Deal Incremental XVA, and KKT-IFT Compression.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct XvaCsaWwrPredealSummary {
    pub total_xva: f64,
    pub cva_wwr: f64,
    pub colva: f64,
    pub kva_saccr: f64,
    pub predeal_delta_xva: f64,
    pub kkt_compression_savings: f64,
    pub euler_conservation_err: f64,
}

/// Immutable evaluation snapshot for [`SotaCrossAssetDesk`] (Tab `#154`).
#[derive(Clone, Debug, PartialEq)]
pub struct SotaCrossAssetSnapshot {
    pub ref_date: Date,
    pub scenario: ScenarioKind,
    pub cam_heston_sv: CamHestonSvSummary,
    pub svj_pide: SvjPideSummary,
    pub hybrid_fx_prdc_slv: HybridFxPrdcSlvSummary,
    pub ssrd_fmm_inflation: SsrdFmmInflationSummary,
    pub storage_swing_2f: StorageSwing2fSummary,
    pub xva_csa_wwr_predeal: XvaCsaWwrPredealSummary,
    pub composite_live_metric: f64,
}

impl SotaCrossAssetSnapshot {
    /// Validate numerical finiteness and core no-arbitrage / structural invariants.
    pub fn validate(&self) -> DeskResult<()> {
        let p1 = self.cam_heston_sv;
        let p2 = self.svj_pide;
        let p3 = self.hybrid_fx_prdc_slv;
        let p4 = self.ssrd_fmm_inflation;
        let p5 = self.storage_swing_2f;
        let p6 = self.xva_csa_wwr_predeal;
        let vals = [
            p1.fx_heston_call_1y,
            p1.fx_heston_iv_atm_1y,
            p1.eq_native_call_1y,
            p1.eq_composite_call_1y,
            p1.eq_quanto_call_1y,
            p1.eq_quanto_adj,
            p2.bates_euro_put,
            p2.bates_amer_put,
            p2.early_exercise_premium,
            p2.kou_down_out_call,
            p3.prdc_3f_adi_npv,
            p3.xccy_bermudan_npv,
            p3.fx_slv_tarf_npv,
            p3.fx_slv_mass_err,
            p4.ssrd_callable_dirty,
            p4.ssrd_call_option_val,
            p4.ssrd_oas_bps,
            p4.ssrd_oad,
            p4.fmm_rfr_caplet,
            p4.fmm_rfr_swaption,
            p4.jy3f_lpi_npv,
            p5.storage_2f_total,
            p5.storage_2f_extrinsic,
            p5.swing_2f_total,
            p6.total_xva,
            p6.cva_wwr,
            p6.colva,
            p6.kva_saccr,
            p6.predeal_delta_xva,
            p6.kkt_compression_savings,
            p6.euler_conservation_err,
            self.composite_live_metric,
        ];
        ensure(vals.iter().all(|v| v.is_finite()), "non-finite desk metric")?;
        ensure(
            p2.bates_amer_put + 1e-6 >= p2.bates_euro_put,
            "American put fell below European put",
        )?;
        ensure(
            p3.fx_slv_mass_err < 1e-8,
            "FX SLV Fokker-Planck mass conservation violated",
        )?;
        ensure(
            p5.storage_2f_total >= 0.0 && p5.swing_2f_total >= 0.0,
            "negative 2F storage/swing value",
        )?;
        ensure(
            p6.euler_conservation_err < 1e-9,
            "Pykhtin-Rosen Euler XVA conservation violated",
        )?;
        ensure(
            p6.kkt_compression_savings >= -1e-9,
            "KKT compression failed to improve or preserve objective",
        )?;
        Ok(())
    }

    /// Composite scenario-sensitive live metric surfaced on Workstation Tab `#154`.
    #[inline]
    pub fn composite_live_metric(&self) -> f64 {
        self.composite_live_metric
    }

    /// Render a deterministic, box-aligned, strictly plain-ASCII institutional desk frame.
    pub fn render_frame(&self) -> DeskResult<String> {
        self.validate()?;
        const W: usize = 96;
        let (mut out, mut buf) = (String::with_capacity(2200), String::with_capacity(W));
        fn sep(out: &mut String, ch: char) {
            out.push('+');
            out.extend(std::iter::repeat_n(ch, W - 2));
            out.push_str("+\n");
        }
        fn put(out: &mut String, buf: &mut String, args: fmt::Arguments<'_>) {
            buf.clear();
            let _ = buf.write_fmt(args);
            debug_assert!(
                buf.len() <= W - 4,
                "desk row exceeded {} inner columns ({} chars): {buf}",
                W - 4,
                buf.len()
            );
            let s: String = buf.chars().take(W - 4).collect();
            out.push_str("| ");
            out.push_str(&s);
            out.extend(std::iter::repeat_n(' ', (W - 4).saturating_sub(s.len())));
            out.push_str(" |\n");
        }
        macro_rules! r { ($f:literal $(; $a:expr)* $(;)?) => { put(&mut out, &mut buf, format_args!($f $(, $a)*)); }; }
        let (y, m, d) = self.ref_date.ymd();
        let p1 = self.cam_heston_sv;
        let p2 = self.svj_pide;
        let p3 = self.hybrid_fx_prdc_slv;
        let p4 = self.ssrd_fmm_inflation;
        let p5 = self.storage_swing_2f;
        let p6 = self.xva_csa_wwr_predeal;

        sep(&mut out, '=');
        r!("SOTA CROSS-ASSET DESK: CAM-SV / SVJ-PIDE / 3F-PRDC / SSRD-FMM / 2F-GAS / XVA | {:04}-{:02}-{:02}"; y; m; d);
        r!("SCENARIO: {:<22} |  TAB #154 LIVE METRIC: {:>+12.4}"; self.scenario.label(); self.composite_live_metric);
        sep(&mut out, '=');
        r!("[1] MULTI-CURRENCY CAM HESTON SV (GO AFFINE-RICCATI + CERTIFIED COS)");
        r!("  FX & EQ Heston  | Fx1Y:{:>7.4} (IV:{:>5.2}%) | Nat:{:>6.2} Cmp:{:>6.2} Qnt:{:>6.2} QAdj:{:>6.4}";
            p1.fx_heston_call_1y; p1.fx_heston_iv_atm_1y * 100.0; p1.eq_native_call_1y;
            p1.eq_composite_call_1y; p1.eq_quanto_call_1y; p1.eq_quanto_adj);
        sep(&mut out, '-');
        r!("[2] 2D BATES/KOU SVJ ADI-PIDE (SALMI-TOIVANEN LCP & JUMP-OVERSHOOT BARRIERS)");
        r!("  Bates & Kou SVJ | EuroPut:{:>6.3} AmerPut:{:>6.3} EEP:{:>6.3} | KouDOCall:{:>6.3}";
            p2.bates_euro_put; p2.bates_amer_put; p2.early_exercise_premium; p2.kou_down_out_call);
        sep(&mut out, '-');
        r!("[3] 3F HYBRID XCCY CALLABLE PRDC / XCCY BERMUDAN / 3D FX HESTON-SLV TARF");
        r!("  3F Hybrid & SLV | PRDC:{:>7.3} XccyBerm:{:>7.3} | SlvTarf:{:>+7.4} FpMassErr:{:>7.1e}";
            p3.prdc_3f_adi_npv; p3.xccy_bermudan_npv; p3.fx_slv_tarf_npv; p3.fx_slv_mass_err);
        sep(&mut out, '-');
        r!("[4] 2F SSRD CALLABLE BOND (IFT OAS) / MULTI-CURVE FMM RFR SV / DATED JY 3F LPI");
        r!("  SSRD Bond & OAS | Dirty:{:>7.3} CallVal:{:>6.3} OAS:{:>+6.1}bp OAD:{:>5.2}";
            p4.ssrd_callable_dirty; p4.ssrd_call_option_val; p4.ssrd_oas_bps; p4.ssrd_oad);
        r!("  FMM SV & JY 3F  | RfrCap:{:>6.3} RfrSwp:{:>6.3} | Jy3fLpiNpv:{:>+7.3}";
            p4.fmm_rfr_caplet; p4.fmm_rfr_swaption; p4.jy3f_lpi_npv);
        sep(&mut out, '-');
        r!("[5] 2F SEASONAL SCHWARTZ-SMITH GAS STORAGE & MULTI-EXERCISE SWING HV-ADI");
        r!("  2F Gas & Swing  | Storage:{:>6.3} (Extrinsic:{:>6.3}) | SwingCall:{:>6.3}";
            p5.storage_2f_total; p5.storage_2f_extrinsic; p5.swing_2f_total);
        sep(&mut out, '-');
        r!("[6] MPoR-CSA ColVA / CrLGM1F WWR / SA-CCR KVA / PRE-DEAL XVA & KKT COMPRESSION");
        r!("  XVA & Pre-Deal  | TotXVA:{:>+7.3} CVA:{:>6.3} ColVA:{:>+6.3} KVA:{:>6.3} dXVA:{:>+6.3}";
            p6.total_xva; p6.cva_wwr; p6.colva; p6.kva_saccr; p6.predeal_delta_xva);
        r!("  Euler & KKT-IFT | KktSave:{:>6.3} | EulerConsErr:{:>7.1e}";
            p6.kkt_compression_savings; p6.euler_conservation_err);
        sep(&mut out, '=');
        Ok(out)
    }
}

#[derive(Clone, Copy, Debug)]
struct DeskInputs {
    ref_date: Date,
    r_dom: f64,
    r_for: f64,
    eq_spot: f64,
    eq_vol: f64,
    fx_spot: f64,
    fx_vol: f64,
    credit_hazard: f64,
    infl_rate: f64,
    gas_level: f64,
    fast_mode: bool,
}

impl DeskInputs {
    fn from_scenario(ref_date: Date, scenario: ScenarioKind, fast_mode: bool) -> Self {
        let (dr, df, eq_s, eq_v, fx_s, fx_v, haz, inf, gas) = match scenario {
            ScenarioKind::Normal => (0.042, 0.022, 100.0, 0.20, 1.15, 0.12, 0.018, 0.024, 3.20),
            ScenarioKind::RatesPlus50Bp => {
                (0.047, 0.025, 99.0, 0.21, 1.16, 0.125, 0.019, 0.026, 3.25)
            }
            ScenarioKind::CurveInversion => {
                (0.052, 0.030, 96.0, 0.23, 1.13, 0.135, 0.024, 0.021, 3.05)
            }
            ScenarioKind::EquityCrashMinus15Pct => {
                (0.038, 0.020, 85.0, 0.32, 1.09, 0.165, 0.030, 0.020, 2.95)
            }
            ScenarioKind::CreditWideningPlus100Bp => {
                (0.041, 0.021, 93.0, 0.26, 1.12, 0.145, 0.032, 0.023, 3.10)
            }
            ScenarioKind::StagflationPlus150Bp => {
                (0.057, 0.031, 90.0, 0.28, 1.18, 0.155, 0.027, 0.039, 3.85)
            }
        };
        Self {
            ref_date,
            r_dom: dr,
            r_for: df,
            eq_spot: eq_s,
            eq_vol: eq_v,
            fx_spot: fx_s,
            fx_vol: fx_v,
            credit_hazard: haz,
            infl_rate: inf,
            gas_level: gas,
            fast_mode,
        }
    }
}

/// Live multi-asset, exotics, hybrid rates/FX/credit/commodities & XVA workstation
/// (Tab `#154`, `--desk sota-cross-asset`).
#[derive(Clone, Debug)]
pub struct SotaCrossAssetDesk {
    ref_date: Date,
    scenario: ScenarioKind,
}

impl Default for SotaCrossAssetDesk {
    fn default() -> Self {
        Self::new()
    }
}

impl SotaCrossAssetDesk {
    pub fn new() -> Self {
        Self {
            ref_date: DEFAULT_REF_DATE,
            scenario: ScenarioKind::Normal,
        }
    }

    pub fn with_scenario(scenario: ScenarioKind) -> Self {
        Self {
            ref_date: DEFAULT_REF_DATE,
            scenario,
        }
    }

    pub fn with_ref_date(mut self, ref_date: Date) -> Self {
        self.ref_date = ref_date;
        self
    }

    pub fn set_scenario(&mut self, scenario: ScenarioKind) {
        self.scenario = scenario;
    }

    pub fn scenario(&self) -> ScenarioKind {
        self.scenario
    }

    pub fn evaluate(&self) -> DeskResult<SotaCrossAssetSnapshot> {
        let inp = DeskInputs::from_scenario(self.ref_date, self.scenario, false);
        eval_sota_desk(self.scenario, &inp)
    }

    pub fn render_frame(&self) -> DeskResult<String> {
        self.evaluate()?.render_frame()
    }
}

fn eval_sota_desk(scenario: ScenarioKind, inp: &DeskInputs) -> DeskResult<SotaCrossAssetSnapshot> {
    let as_of = inp.ref_date;
    let dc = DayCounter::Act365Fixed;
    let cal = Arc::new(BitsetCalendar::null_calendar());
    let c_dom = FlatForwardCurve::with_day_counter(as_of, inp.r_dom, dc.clone());
    let c_for = FlatForwardCurve::with_day_counter(as_of, inp.r_for, dc.clone());
    let fx_v0 = (inp.fx_vol * inp.fx_vol).max(1e-4);
    let eq_v0 = (inp.eq_vol * inp.eq_vol).max(1e-4);

    // 1. CAM Heston SV (FX + Equity Native/Composite/Quanto):
    let cam_heston_sv = {
        let ir_d = IrLgm1fParametrization::from_lgm_constant(0.04, 0.009)?;
        let ir_f = IrLgm1fParametrization::from_lgm_constant(0.03, 0.007)?;
        let fx_h = FxHestonComponent::try_new(inp.fx_spot, fx_v0, 1.8, fx_v0 * 1.1, 0.30)?;
        let fx_fwd = fx_h.fx_forward(&c_dom, &c_for, 1.0);
        let eq_h =
            EqHestonComponent::try_new(1, inp.eq_spot, 0.01, eq_v0, 1.6, eq_v0 * 1.05, 0.35)?;
        let mut corr = CrossAssetHestonModel::<f64>::identity_correlation(6);
        CrossAssetHestonModel::set_corr(&mut corr, 0, 1, 0.25);
        CrossAssetHestonModel::set_corr(&mut corr, 2, 3, -0.40);
        CrossAssetHestonModel::set_corr(&mut corr, 2, 4, -0.30);
        CrossAssetHestonModel::set_corr(&mut corr, 4, 5, -0.55);
        let cam = CrossAssetHestonModel::try_new(
            vec![ir_d, ir_f],
            vec![CamFxComponent::Heston(fx_h)],
            vec![CamEqComponent::Heston(eq_h)],
            corr,
        )?;
        let curves = [&c_dom, &c_for];
        let cos_cfg = CertifiedCosConfig {
            eps_trunc: 1e-8,
            eps_series: 1e-8,
            moment_order: 6,
            smoothness_order_s: 8,
            max_terms: 512,
        };
        let fx_eng = AnalyticCcLgmFxHestonEngine::from_model(&cam, 0)?.with_cos_config(cos_cfg);
        let fx_call = fx_eng.price(&c_dom, &c_for, 1.0, fx_fwd, true)?;
        let fx_smile = CamImpliedFxHestonSmile::try_from_state(&cam, 0, 0.0, &cam.initial_state())?
            .with_cos_config(cos_cfg);
        let fx_iv = fx_smile.implied_vol(&c_dom, &c_for, 1.0, fx_fwd)?;

        let eq_eng =
            AnalyticCrossAssetLgmEqHestonEngine::try_new(&cam, 0, 0)?.with_cos_config(cos_cfg);
        let nat = eq_eng.valuation(&curves, 1.0, 100.0, true, CrossAssetLgmEqPayoffMode::Native)?;
        let cmp = eq_eng.valuation(
            &curves,
            1.0,
            115.0,
            true,
            CrossAssetLgmEqPayoffMode::Composite,
        )?;
        let qnt = eq_eng.valuation(
            &curves,
            1.0,
            100.0,
            true,
            CrossAssetLgmEqPayoffMode::Quanto {
                fx_conversion_rate: inp.fx_spot,
            },
        )?;
        CamHestonSvSummary {
            fx_heston_call_1y: fx_call,
            fx_heston_iv_atm_1y: fx_iv,
            eq_native_call_1y: nat.price,
            eq_composite_call_1y: cmp.price,
            eq_quanto_call_1y: qnt.price,
            eq_quanto_adj: qnt.quanto_adjustment,
        }
    };

    // 2. 2D Bates/Kou SVJ ADI-PIDE American LCP & Jump-Overshoot Barrier:
    let svj_pide = {
        let bates = BatesParams {
            heston: HestonParams {
                v0: eq_v0,
                kappa: 1.5,
                theta: eq_v0,
                sigma_v: 0.30,
                rho: -0.60,
            },
            lambda: 0.5,
            mu_j: -0.06,
            sigma_j: 0.14,
        };
        let p_bates = SvjPideParams::from_bates_params(&bates, inp.eq_spot, inp.r_dom, 0.01);
        let svj_eng = SvjPideEngine::new(SvjAdiConfig {
            nx: if inp.fast_mode { 35 } else { 49 },
            nv: if inp.fast_mode { 13 } else { 17 },
            nt: if inp.fast_mode { 14 } else { 22 },
            scheme: AdiScheme::HundsdorferVerwer,
            ..SvjAdiConfig::default()
        })?;
        let euro =
            svj_eng.price_vanilla(&p_bates, 100.0, 1.0, false, SvjExerciseStyle::European, &[])?;
        let amer =
            svj_eng.price_vanilla(&p_bates, 100.0, 1.0, false, SvjExerciseStyle::American, &[])?;
        let p_kou = SvjPideParams {
            spot: inp.eq_spot,
            r: inp.r_dom,
            q: 0.01,
            v0: eq_v0,
            kappa: 1.5,
            theta: eq_v0,
            sigma_v: 0.30,
            rho: -0.60,
            jump_law: SvjJumpLaw::KouDoubleExp {
                p_up: 0.35,
                eta_up: 10.0,
                eta_down: 5.0,
            },
            intensity: SvjJumpIntensity::Constant(0.4),
        };
        let bar = svj_eng.price_barrier(
            &p_kou,
            &SvjBarrierSpec::single(
                SvjBarrierKind::DownOut,
                100.0,
                1.0,
                true,
                75.0,
                0.0,
                SvjRebateTiming::RebateAtHit,
            )?,
        )?;
        SvjPideSummary {
            bates_euro_put: euro.price,
            bates_amer_put: amer.price,
            early_exercise_premium: (amer.price - euro.price).max(0.0),
            kou_down_out_call: bar.price,
        }
    };

    // 3. 3F Hybrid XCCY Callable PRDC / Bermudan + FX Heston-SLV TARF:
    let hybrid_fx_prdc_slv = {
        let curves = XccyMarketCurves::single_foreign_curve(&c_dom, &c_for);
        let m3 = XccyHybrid3fModel::constant_vol(
            inp.fx_spot * 100.0,
            0.05,
            0.008,
            0.06,
            0.010,
            inp.fx_vol,
            0.30,
            0.20,
            -0.25,
            FxSkewSpec::FlatLognormal,
        );
        let adi_cfg = Adi3dConfig {
            n_dom: if inp.fast_mode { 7 } else { 9 },
            n_for: if inp.fast_mode { 7 } else { 9 },
            n_fx: if inp.fast_mode { 21 } else { 27 },
            steps_per_period: if inp.fast_mode { 3 } else { 4 },
            rannacher_steps: 2,
            ..Default::default()
        };
        let prdc_spec = CallableTarnPrdcSpec::uniform(
            100.0,
            &[1.0, 2.0, 3.0],
            0.10,
            0.05,
            0.0,
            0.09,
            None,
            1.0,
            None,
            PrdcFundingLeg::OutrightNote {
                include_principal: true,
            },
            None,
        );
        let prdc_rep = try_price_callable_tarn_prdc_adi_3d(&m3, &curves, &prdc_spec, &adi_cfg)?;
        let berm_spec = XccyBermudanSwaptionSpec::uniform(
            XccyNotionalSpec::Constant {
                domestic_notional: 100.0,
                foreign_notional: 100.0 / (inp.fx_spot * 100.0),
            },
            XccySwapLeg::Fixed { rate: inp.r_dom },
            XccySwapLeg::Fixed { rate: inp.r_for },
            XccySwaptionDirection::ReceiveDomesticPayForeign,
            1.0,
            1.0,
            2,
            vec![0, 1],
            true,
            false,
            true,
        );
        let berm_rep = try_price_xccy_bermudan_swaption_adi_3d(&m3, &curves, &berm_spec, &adi_cfg)?;

        let slv_p = FxSlvHestonParams {
            spot: inp.fx_spot,
            r_dom: inp.r_dom,
            r_for: inp.r_for,
            v0: fx_v0,
            kappa: 2.0,
            theta: fx_v0,
            vol_of_vol: 0.25,
            rho: -0.40,
            mixing_factor: 0.85,
        };
        let flat_lv = |_t: f64, _s: f64| Ok(inp.fx_vol);
        let slv_cal = try_calibrate_fx_slv_adi(
            &slv_p,
            0.80,
            &flat_lv,
            &FxSlvAdiCalibrationConfig {
                nx: if inp.fast_mode { 25 } else { 31 },
                nv: if inp.fast_mode { 11 } else { 15 },
                nt: if inp.fast_mode { 12 } else { 18 },
                rannacher_steps: 2,
                predictor_corrector_steps: 2,
                leverage_prob_eps: 1e-4,
            },
        )?;
        let tarf_rep = try_price_fx_slv_tarf_adi(
            &slv_cal,
            &FxSlvTarfSpec {
                notional: 1.0,
                strike: inp.fx_spot * 1.005,
                target_cap: 0.08,
                initial_accumulated_gain: 0.0,
                direction: FxTarfDirection::Bullish,
                upside_leverage: 1.0,
                downside_leverage: 2.0,
                fixing_cap: None,
                fixing_floor: None,
                spot_barrier: None,
                fixing_times: vec![0.25, 0.50, 0.75],
                settlement_times: vec![0.27, 0.52, 0.77],
                redemption_style: TargetRedemptionStyle::ExactCap,
                smoothing_eps: 1e-4,
            },
            &FxSlvTarfAdiConfig {
                nx: if inp.fast_mode { 21 } else { 25 },
                nv: if inp.fast_mode { 9 } else { 11 },
                na: if inp.fast_mode { 7 } else { 9 },
                steps_per_fixing: 4,
                rannacher_steps: 2,
            },
        )?;
        HybridFxPrdcSlvSummary {
            prdc_3f_adi_npv: prdc_rep.npv,
            xccy_bermudan_npv: berm_rep.npv,
            fx_slv_tarf_npv: tarf_rep.npv,
            fx_slv_mass_err: (slv_cal.total_mass - 1.0).abs(),
        }
    };

    // 4. 2F SSRD Callable Bond + OAS, Multi-Curve FMM RFR SV & Dated JY 3F LPI:
    let ssrd_fmm_inflation = {
        let mat = Date::from_days(as_of.days() + 3 * 365);
        let call_dt = Date::from_days(as_of.days() + 548);
        let cc = BondCreditCurve::FlatHazardRate {
            reference_date: as_of,
            hazard_rate: inp.credit_hazard,
            day_counter: dc.clone(),
        };
        let ssrd_m = SsrdRateCreditModel::new_constant(
            0.05,
            0.012,
            0.35,
            inp.credit_hazard,
            0.12,
            inp.credit_hazard,
            -0.25,
        )?;
        let bond = StochasticCreditCallableBondSpec::from_fixed_schedule(
            as_of,
            mat,
            100.0,
            0.058,
            Frequency::Semiannual,
            cal.clone(),
            BusinessDayConvention::Unadjusted,
            dc.clone(),
            vec![StochasticCreditCallPutEvent::bermudan_call(
                call_dt,
                LgmCallPutPriceQuote::Clean(100.5),
            )],
        )?;
        let ssrd_eng = StochasticCreditCallableBondEngine::new(
            ssrd_m,
            StochasticCreditPdeConfig {
                nx: if inp.fast_mode { 19 } else { 25 },
                ny: if inp.fast_mode { 15 } else { 21 },
                steps_per_year: if inp.fast_mode { 8 } else { 12 },
                recovery_mode: StochasticCreditRecoveryMode::RecoveryOfPar,
                ..StochasticCreditPdeConfig::default()
            },
        )?;
        let val = ssrd_eng.price(&bond, as_of, &c_dom, &dc, 0.0040, Some(&cc), 0.40)?;
        const SSRD_OAS_TARGET_CLEAN: f64 = 100.0;
        let (ssrd_oas_bps, ssrd_oad) = if inp.fast_mode {
            (0.0, 0.0)
        } else {
            let oas_rep = solve_stochastic_credit_bond_oas(
                &ssrd_eng,
                &bond,
                as_of,
                &c_dom,
                &dc,
                Some(&cc),
                0.40,
                LgmCallPutPriceQuote::Clean(SSRD_OAS_TARGET_CLEAN),
                (-0.05, 0.20),
            )?;
            (oas_rep.oas * 1e4, oas_rep.oad)
        };

        let tenors = vec![0.0, 0.5, 1.0, 1.5, 2.0, 2.5];
        let m = tenors.len() - 1;
        let ibor_c = FlatForwardCurve::new(as_of, inp.r_dom + 0.003);
        let rho_v = vec![-0.35; m];
        let fmm_corr = build_fmm_correlation_matrix(&tenors, 0.12, 0.45, 0.85, &rho_v, &rho_v)?;
        let fmm = FmmRfrSvModel::from_curves(
            tenors,
            &c_dom,
            &ibor_c,
            vec![0.02; m],
            vec![0.02; m],
            vec![0.22; m],
            vec![0.24; m],
            vec![1.0; m],
            FmmSvDynamics::HestonCir {
                v0: 1.0,
                kappa_v: 1.5,
                theta_v: 1.0,
                xi_v: 0.30,
            },
            fmm_corr,
        )?;
        let fmm_cap = try_price_fmm_caplet(
            &fmm,
            &FmmCapletSpec {
                period_idx: 2,
                kind: FmmCapletKind::Ois(RfrRateType::BackwardLooking),
                notional: 100.0,
                strike: inp.r_dom,
                is_caplet: true,
            },
        )?
        .price;
        let fmm_swp = try_price_fmm_swaption(
            &fmm,
            &FmmSwaptionSpec {
                start_idx: 1,
                end_idx: 5,
                exercise_time: 0.5,
                kind: FmmSwaptionKind::Ois(RfrRateType::BackwardLooking),
                notional: 100.0,
                strike: inp.r_dom,
                is_payer: true,
            },
        )?
        .price;

        let idx = MonthlyCpiIndex::eu_hicpxt();
        let base_m = cpi_month_offset(as_of, -3)?;
        let avail_m = idx.availability_month(as_of)?;
        let mut hist_rows = Vec::new();
        let mut base_cpi = 100.0;
        for k in -24..=0 {
            let mo = cpi_month_offset(avail_m, k)?;
            let lvl = 100.0 * (1.0 + inp.infl_rate).powf((k + 24) as f64 / 12.0);
            if mo == base_m {
                base_cpi = lvl;
            }
            hist_rows.push((mo, lvl));
        }
        let history = MonthlyCpiHistory::try_new(&idx, hist_rows)?;
        let pillars = [0, 12, 24, 60]
            .into_iter()
            .map(|k| cpi_month_offset(base_m, k))
            .collect::<Result<Vec<_>, _>>()?;
        let zc = MonthlyZeroCurve::new(
            MonthlyZeroTerms {
                reference_date: as_of,
                base_month: base_m,
                base_cpi,
                clock: dc.clone(),
                seasonality: None,
                extrapolation: MonthlyZeroExtrapolation::Flat,
            },
            pillars,
            vec![
                inp.infl_rate,
                inp.infl_rate + 0.001,
                inp.infl_rate + 0.002,
                inp.infl_rate + 0.003,
            ],
        )?;
        let jy_mkt = Jy3fMarket {
            as_of,
            zero_curve: &zc,
            seasonality: None,
            discount: &c_dom,
            discount_clock: &dc,
            dates: SwapValuationDates::at(as_of),
        };
        let jy_m = DatedJy3fModel::new(Jy3fParams::from_constant(
            as_of,
            dc.clone(),
            JarrowYildirimParams {
                a_nom: 0.05,
                sigma_nom: 0.0085,
                a_real: 0.035,
                sigma_real: 0.0065,
                sigma_cpi: 0.022,
                rho_nom_real: 0.55,
                rho_nom_cpi: -0.20,
                rho_real_cpi: 0.25,
            },
        ))?;
        let lpi_sched = ScheduleBuilder::new(
            as_of,
            Date::from_days(as_of.days() + 3 * 365),
            Period::from(Frequency::Annual),
            cal,
        )
        .convention(BusinessDayConvention::Unadjusted)
        .termination_convention(BusinessDayConvention::Unadjusted)
        .rule(DateGenerationRule::Forward)
        .try_build()?;
        let pay = SwapPayment {
            calendar: &lpi_sched.calendar,
            convention: BusinessDayConvention::Unadjusted,
            lag_business_days: 0,
        };
        let lpi = DatedLpiSwap::from_schedule(
            &lpi_sched,
            DatedLpiSwapTerms {
                index: idx,
                side: InflationSwapSide::PayFixed,
                kind: DatedLpiSwapKind::PeriodicCompounded,
                notional: 100.0,
                tenor: Period::from(Frequency::Annual),
                day_counter: dc.clone(),
                lpi_payment: pay,
                fixed_payment: pay,
                observation_lag_months: 3,
                interpolation: CpiInterpolation::Linear,
                floor_rate: 0.0,
                cap_rate: 0.05,
            },
        )?;
        let lpi_npv = AnalyticJy3fEngine::new(&jy_m)
            .price_lpi_swap_analytic(&lpi, &history, &jy_mkt, 0.024)?
            .npv;

        SsrdFmmInflationSummary {
            ssrd_callable_dirty: val.dirty_npv,
            ssrd_call_option_val: val.call_option_value,
            ssrd_oas_bps,
            ssrd_oad,
            fmm_rfr_caplet: fmm_cap,
            fmm_rfr_swaption: fmm_swp,
            jy3f_lpi_npv: lpi_npv,
        }
    };

    // 5. 2F Seasonal Schwartz-Smith Gas Storage & Swing HV-ADI:
    let storage_swing_2f = {
        let g = inp.gas_level;
        let curve = CommodityFuturesCurve::from_futures_pillars(
            vec![0.25, 0.50, 0.75, 1.00],
            &[g * 0.96, g * 0.86, g * 1.03, g * 1.28],
            SeasonalParams {
                a1: 0.18,
                b1: -0.06,
                a2: 0.03,
                b2: 0.01,
            },
        );
        let ss_m = SchwartzSmith2fParams {
            kappa_chi: 1.65,
            sigma_chi: 0.40,
            mu_xi_star: 0.06,
            sigma_xi: 0.18,
            rho: 0.35,
        };
        let decision_times: Vec<f64> = (1..=6).map(|m| m as f64 / 6.0).collect();
        let cfg = Pde2fConfig {
            n_chi: if inp.fast_mode { 21 } else { 29 },
            n_xi: if inp.fast_mode { 13 } else { 19 },
            steps_per_interval: 3,
            inventory_grid_points: 13,
            ..Pde2fConfig::default()
        };
        let st = price_storage_2f_pde(
            &ss_m,
            &curve,
            &Storage2fSpec {
                decision_times: decision_times.clone(),
                max_capacity: 3.0,
                initial_inventory: 1.0,
                max_injection: 1.0,
                max_withdrawal: 1.0,
                ratchets: None,
                injection_loss: 0.01,
                withdrawal_loss: 0.01,
                injection_fee: 0.04,
                withdrawal_fee: 0.04,
                discount_rate: inp.r_dom,
                terminal_rule: TerminalInventoryRule::ZeroSalvage,
            },
            &cfg,
        )?;
        let sw = price_swing_2f_pde(
            &ss_m,
            &curve,
            &Swing2fSpec {
                decision_times,
                q_min: 0.0,
                q_max: 1.0,
                v_min: 1.0,
                v_max: 4.0,
                strike: SwingStrike::Fixed(3.25),
                option_type: OptionType::Call,
                discount_rate: inp.r_dom,
                take_or_pay_penalty: TakeOrPayPenalty::HardConstraint,
            },
            &cfg,
        )?;
        StorageSwing2fSummary {
            storage_2f_total: st.total_value,
            storage_2f_extrinsic: st.extrinsic_value,
            swing_2f_total: sw.total_value,
        }
    };

    // 6. Collateralized MPoR-CSA ColVA / CrLgm1f WWR / SA-CCR KVA / Pre-Deal & KKT Compression:
    let xva_csa_wwr_predeal = {
        let h_c = inp.credit_hazard;
        let h_b = (0.45 * inp.credit_hazard).max(0.004);
        let xva_mkt = CgXvaMarketInputs {
            reference_date: as_of,
            zero_curves: vec![
                CgXvaZeroCurveSpec {
                    ccy: "USD".into(),
                    pillar_times: vec![0.5, 1.0, 2.0, 4.0],
                    zero_rates: vec![inp.r_dom, inp.r_dom, inp.r_dom, inp.r_dom],
                },
                CgXvaZeroCurveSpec {
                    ccy: "EUR".into(),
                    pillar_times: vec![0.5, 1.0, 2.0, 4.0],
                    zero_rates: vec![inp.r_for, inp.r_for, inp.r_for, inp.r_for],
                },
            ],
            ir_reversions: vec![0.05, 0.04],
            ir_vols: vec![0.011, 0.009],
            fx_spots: vec![inp.fx_spot],
            fx_vols: vec![inp.fx_vol],
            correlation: vec![
                vec![1.0, 0.35, -0.20],
                vec![0.35, 1.0, 0.20],
                vec![-0.20, 0.20, 1.0],
            ],
            cpty_hazard: CgXvaHazardCurveSpec {
                pillar_times: vec![1.0, 2.0, 4.0],
                hazard_rates: vec![h_c, h_c * 1.1, h_c * 1.2],
            },
            own_hazard: CgXvaHazardCurveSpec {
                pillar_times: vec![1.0, 2.0, 4.0],
                hazard_rates: vec![h_b, h_b * 1.1, h_b * 1.2],
            },
            lgd_counterparty: 0.60,
            lgd_own: 0.60,
            funding_borrow_spread: 0.006,
            funding_lend_spread: 0.003,
            im_funding_spread: 0.005,
            csa_threshold: None,
        };
        let xva_ext = CgXvaMarketExtensions::default()
            .with_credit_factors(vec![
                CgXvaCreditFactorSpec {
                    ccy_idx: 0,
                    reversion: 0.06,
                    vol: 0.008,
                    hazard_curve: xva_mkt.cpty_hazard.clone(),
                },
                CgXvaCreditFactorSpec {
                    ccy_idx: 0,
                    reversion: 0.05,
                    vol: 0.006,
                    hazard_curve: xva_mkt.own_hazard.clone(),
                },
            ])
            .with_full_correlation(vec![
                vec![1.00, 0.35, -0.20, 0.30, 0.15],
                vec![0.35, 1.00, 0.20, 0.05, 0.03],
                vec![-0.20, 0.20, 1.00, -0.05, -0.03],
                vec![0.30, 0.05, -0.05, 1.00, 0.20],
                vec![0.15, 0.03, -0.03, 0.20, 1.00],
            ]);
        let xva_cfg = CgXvaConfig::default()
            .with_paths(if inp.fast_mode { 24 } else { 48 })
            .with_dim_mode(MvaDimMode::ConditionalRegression {
                regression_degree: 2,
                basis_kind: CamAmcBasisKind::Monomial,
                ridge_lambda: 1e-4,
            });
        let xva_opt = CgXvaEnhancedOptions::default()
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
                notional: 100.0,
                fixed_rate: 0.038,
                start_time: 0.0,
                payment_times: vec![1.0, 2.0, 3.0],
                accruals: vec![1.0, 1.0, 1.0],
                is_payer: true,
            }),
            CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
                ccy_idx: 1,
                notional: 60.0,
                fixed_rate: 0.024,
                start_time: 0.0,
                payment_times: vec![1.0, 2.0, 3.0],
                accruals: vec![1.0, 1.0, 1.0],
                is_payer: false,
            }),
            CgXvaTradeSpec::FxForward(CamFxForward::from_strike(1, 50.0, 1.15, 2.0, true)),
            CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
                ccy_idx: 0,
                notional: 45.0,
                fixed_rate: 0.044,
                start_time: 0.0,
                payment_times: vec![1.0, 2.0, 3.0],
                accruals: vec![1.0, 1.0, 1.0],
                is_payer: false,
            }),
        ];
        let new_deal = vec![CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
            ccy_idx: 0,
            notional: 40.0,
            fixed_rate: 0.040,
            start_time: 0.0,
            payment_times: vec![1.0, 2.0, 3.0],
            accruals: vec![1.0, 1.0, 1.0],
            is_payer: true,
        })];
        let exp_times = vec![0.5, 1.0, 1.5, 2.0, 2.5, 3.0];
        let cache = CgXvaBaseNettingCache::try_build(
            &xva_cfg,
            &xva_mkt,
            &xva_ext,
            &xva_opt,
            &base_trades,
            &exp_times,
        )?;
        let base_val = cache.base_valuation();
        let alloc_sum: f64 = base_val.trade_allocations.iter().map(|a| a.total_xva).sum();
        let euler_err = (alloc_sum - base_val.total_xva).abs();
        let inc = cache.try_evaluate_incremental_xva(&new_deal, None)?;
        let kkt_compression_savings = if inp.fast_mode {
            0.0
        } else {
            let kkt_spec = try_build_cg_xva_compression_spec(
                &xva_cfg,
                &xva_mkt,
                &xva_ext,
                &xva_opt,
                &base_trades,
                &exp_times,
                0.02,
                vec![0.05; base_trades.len()],
                vec![Some(-0.4); base_trades.len()],
                vec![Some(0.4); base_trades.len()],
            )?;
            try_optimize_cg_xva_compression_kkt(&kkt_spec)?.objective_reduction
        };
        XvaCsaWwrPredealSummary {
            total_xva: base_val.total_xva,
            cva_wwr: base_val.cva,
            colva: base_val.colva,
            kva_saccr: base_val.kva,
            predeal_delta_xva: inc.delta_total_xva,
            kkt_compression_savings,
            euler_conservation_err: euler_err,
        }
    };

    let composite_live_metric = cam_heston_sv.eq_quanto_call_1y
        + svj_pide.bates_amer_put
        + 0.1 * hybrid_fx_prdc_slv.prdc_3f_adi_npv
        + 10.0 * hybrid_fx_prdc_slv.fx_slv_tarf_npv
        + 0.1 * ssrd_fmm_inflation.ssrd_callable_dirty
        + ssrd_fmm_inflation.fmm_rfr_swaption
        + ssrd_fmm_inflation.jy3f_lpi_npv
        + storage_swing_2f.storage_2f_total
        + storage_swing_2f.swing_2f_total
        + 0.5 * xva_csa_wwr_predeal.total_xva
        + 0.5 * xva_csa_wwr_predeal.predeal_delta_xva;

    let snap = SotaCrossAssetSnapshot {
        ref_date: as_of,
        scenario,
        cam_heston_sv,
        svj_pide,
        hybrid_fx_prdc_slv,
        ssrd_fmm_inflation,
        storage_swing_2f,
        xva_csa_wwr_predeal,
        composite_live_metric,
    };
    snap.validate()?;
    Ok(snap)
}

/// Fast, deterministic live-metric evaluator for Workstation Tab `#154`.
pub fn sota_cross_asset_desk_live_metric(market: &MarketSnapshot, credit_bump: f64) -> f64 {
    let fc = finite_clamp;
    let ref_date = match (Date::from_ymd(1975, 1, 1), Date::from_ymd(2140, 1, 1)) {
        (Ok(lo), Ok(hi)) if (lo..=hi).contains(&market.ref_date) => market.ref_date,
        _ => DEFAULT_REF_DATE,
    };
    let ois0 = fc(market.ois_quotes[0], 0.005, 0.18, 0.020);
    let ois1 = fc(market.ois_quotes[1], 0.005, 0.18, 0.021);
    let ois2 = fc(market.ois_quotes[2], 0.005, 0.18, 0.022);
    let fwd0 = fc(market.fwd_quotes[0], 0.005, 0.18, 0.025);
    let r_dom = (0.45 * ois0 + 0.35 * ois1 + 0.20 * ois2).clamp(0.005, 0.18);
    let curve_slope = ois2 - ois0;
    let basis = (fwd0 - ois0).clamp(-0.02, 0.05);
    let r_for = (0.60 * r_dom + 0.35 * curve_slope - 0.25 * basis).clamp(0.003, 0.15);
    let eq_spot = fc(market.eq_spot, 20.0, 5_000.0, 100.0);
    let eq_vol_spot = fc(market.eq_vol, 0.06, 0.80, 0.20);
    let heston_vol = fc(
        market.heston_params.v0,
        1e-4,
        0.64,
        eq_vol_spot * eq_vol_spot,
    )
    .sqrt();
    let eq_vol = (0.5 * eq_vol_spot + 0.5 * heston_vol).clamp(0.06, 0.80);
    let cb = fc(credit_bump, -0.010, 0.15, 0.0);
    let infl_rate = market
        .inflation_quotes
        .first()
        .map_or(0.024, |&(_, q)| fc(q, 0.004, 0.10, 0.024));
    let inp = DeskInputs {
        ref_date,
        r_dom,
        r_for,
        eq_spot,
        eq_vol,
        fx_spot: (1.15 + 0.001 * (eq_spot - 100.0)).clamp(0.6, 2.2),
        fx_vol: (0.12 + 0.15 * (eq_vol - 0.20) + 0.30 * cb.max(0.0)).clamp(0.05, 0.45),
        credit_hazard: (0.018 + cb).clamp(0.003, 0.18),
        infl_rate,
        gas_level: (3.20 * (1.0 + 8.0 * (infl_rate - 0.024))).clamp(1.5, 8.0),
        fast_mode: true,
    };
    eval_sota_desk(ScenarioKind::Normal, &inp).map_or(0.0, |s| s.composite_live_metric)
}
