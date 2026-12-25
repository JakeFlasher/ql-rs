//! Sprint 5 frontier multi-asset, stochastic-volatility, systemic-risk, dynamic-capital,
//! MLQMC/Lévy, and nonlinear-FBSDE institutional desk.
//!
//! Synthesizes live 2F-SV-Cheyette (`qg2f_sv_cms_bermudan`), SV-JY inflation
//! (`sv_jy_inflation`), multi-asset LSC dispersion & worst-of Phoenix autocallable
//! (`lsc_dispersion_and_autocall`), 3-currency FX triangle local-correlation
//! (`fx_triangle_local_corr`), 2D Markovian BSLP CDO loss smile (`markov_loss_smile`),
//! systemic interbank clearing & fire-sale contagion (`systemic_clearing_firesale`),
//! dynamic SA-CCR/SA-CVA/Endgame-floor & fungible-reserve KVA (`dynamic_capital_kva`),
//! hierarchical Brownian-bridge MLQMC (`mlqmc`), time-changed Lévy / Sato COS
//! (`time_changed_and_sato`), and high-dimensional coupled nonlinear / doubly-reflected
//! FBSDE (`nonlinear_fbsde`) pipelines into a deterministic, scenario-sensitive,
//! headless-printable workstation ([`Sprint5FrontierDesk`] / [`Sprint5FrontierSnapshot`])
//! powering Tab `#155` and `--desk sprint5-frontier`.

use crate::prelude::*;
use crate::{ScenarioKind, finite_clamp};
use std::error::Error;
use std::fmt::{self, Write as _};

/// Default valuation date `2026-02-02`.
const DEFAULT_REF_DATE: Date = Date::from_days(20_486);

/// Error type for [`Sprint5FrontierDesk`] and [`Sprint5FrontierSnapshot`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sprint5FrontierDeskError(pub String);

impl Sprint5FrontierDeskError {
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }

    pub fn message(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for Sprint5FrontierDeskError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl Error for Sprint5FrontierDeskError {}

impl From<String> for Sprint5FrontierDeskError {
    fn from(s: String) -> Self {
        Self(s)
    }
}

impl From<&'static str> for Sprint5FrontierDeskError {
    fn from(s: &'static str) -> Self {
        Self(s.to_owned())
    }
}

type DeskResult<T> = Result<T, Sprint5FrontierDeskError>;

fn ensure(ok: bool, msg: &'static str) -> DeskResult<()> {
    if ok { Ok(()) } else { Err(msg.into()) }
}

/// Pipeline 1: 2F-SV-Cheyette (`qg2f_sv_cms_bermudan`) & SV-JY inflation (`sv_jy_inflation`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RatesInflationSvSummary {
    pub swpn_payer_pv: f64,
    pub swpn_vega_1pct: f64,
    pub swpn_parity_err: f64,
    pub cms_spread_caplet_pv: f64,
    pub infl_zc_cap_pv: f64,
    pub infl_cap_ie01: f64,
    pub infl_parity_err: f64,
    pub zciis_swpn_pv: f64,
}

/// Pipeline 2: Multi-asset LSC dispersion/autocall & 3-currency FX triangle local correlation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LscFxTriangleSummary {
    pub autocall_pv: f64,
    pub autocall_delta: f64,
    pub autocall_corr_cega: f64,
    pub autocall_prob: f64,
    pub dispersion_swap_pv: f64,
    pub dispersion_parity_err: f64,
    pub fx_cross_ko_pv: f64,
    pub fx_cross_vanilla_pv: f64,
    pub fx_margrabe_err: f64,
    pub fx_ko_delta_x: f64,
    pub fx_local_corr_atm: f64,
    pub fx_cosine_law_err: f64,
}

/// Pipeline 3: 2D Markovian BSLP CDO loss smile & systemic clearing / fire-sale contagion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CreditSystemicSummary {
    pub index_fair_spread_bp: f64,
    pub equity_upfront: f64,
    pub mezz_fair_spread_bp: f64,
    pub index_cs01: f64,
    pub fp_mass_error: f64,
    pub systemic_loss: f64,
    pub fire_sale_loss: f64,
    pub default_count: f64,
    pub dloss_dbuffer: f64,
    pub multiplicity_gap: f64,
    pub flow_residual: f64,
}

/// Pipeline 4: Dynamic CRE52 SA-CCR / MAR50 SA-CVA / Endgame output floor & fungible-reserve KVA.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DynamicCapitalKvaSummary {
    pub kva: f64,
    pub cva: f64,
    pub total_xva: f64,
    pub ead_t0: f64,
    pub sa_cva_capital_t0: f64,
    pub euler_kva_residual: f64,
}

/// Pipeline 5: Hierarchical Brownian-bridge MLQMC & TCLP/Sato certified COS.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MlqmcLevySummary {
    pub mlqmc_basket_call: f64,
    pub mlqmc_eq_delta: f64,
    pub mlqmc_std_err: f64,
    pub mlqmc_bs_abs_err: f64,
    pub tclp_heston_call: f64,
    pub tclp_heston_delta: f64,
    pub sato_nig_put: f64,
    pub cos_parity_err: f64,
}

/// Pipeline 6: High-dimensional coupled nonlinear & doubly-reflected FBSDE (Dynkin + XVA).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NonlinearFbsdeSummary {
    pub dynkin_y0: f64,
    pub dynkin_basket_delta: f64,
    pub xva_call_y0: f64,
    pub dynkin_duality_gap: f64,
    pub max_stationarity_residual: f64,
}

/// Complete validated snapshot of the Sprint 5 frontier multi-asset desk.
#[derive(Clone, Debug, PartialEq)]
pub struct Sprint5FrontierSnapshot {
    pub ref_date: Date,
    pub scenario: ScenarioKind,
    pub rates_inflation_sv: RatesInflationSvSummary,
    pub lsc_fx_triangle: LscFxTriangleSummary,
    pub credit_systemic: CreditSystemicSummary,
    pub dynamic_capital_kva: DynamicCapitalKvaSummary,
    pub mlqmc_levy: MlqmcLevySummary,
    pub nonlinear_fbsde: NonlinearFbsdeSummary,
    pub composite_live_metric: f64,
}

impl Sprint5FrontierSnapshot {
    /// Validate finiteness and hard mathematical/conservation invariants across all 6 pipelines.
    pub fn validate(&self) -> DeskResult<()> {
        let p1 = self.rates_inflation_sv;
        let p2 = self.lsc_fx_triangle;
        let p3 = self.credit_systemic;
        let p4 = self.dynamic_capital_kva;
        let p5 = self.mlqmc_levy;
        let p6 = self.nonlinear_fbsde;
        let vals = [
            p1.swpn_payer_pv,
            p1.swpn_vega_1pct,
            p1.swpn_parity_err,
            p1.cms_spread_caplet_pv,
            p1.infl_zc_cap_pv,
            p1.infl_cap_ie01,
            p1.infl_parity_err,
            p1.zciis_swpn_pv,
            p2.autocall_pv,
            p2.autocall_delta,
            p2.autocall_corr_cega,
            p2.autocall_prob,
            p2.dispersion_swap_pv,
            p2.dispersion_parity_err,
            p2.fx_cross_ko_pv,
            p2.fx_cross_vanilla_pv,
            p2.fx_margrabe_err,
            p2.fx_ko_delta_x,
            p2.fx_local_corr_atm,
            p2.fx_cosine_law_err,
            p3.index_fair_spread_bp,
            p3.equity_upfront,
            p3.mezz_fair_spread_bp,
            p3.index_cs01,
            p3.fp_mass_error,
            p3.systemic_loss,
            p3.fire_sale_loss,
            p3.default_count,
            p3.dloss_dbuffer,
            p3.multiplicity_gap,
            p3.flow_residual,
            p4.kva,
            p4.cva,
            p4.total_xva,
            p4.ead_t0,
            p4.sa_cva_capital_t0,
            p4.euler_kva_residual,
            p5.mlqmc_basket_call,
            p5.mlqmc_eq_delta,
            p5.mlqmc_std_err,
            p5.mlqmc_bs_abs_err,
            p5.tclp_heston_call,
            p5.tclp_heston_delta,
            p5.sato_nig_put,
            p5.cos_parity_err,
            p6.dynkin_y0,
            p6.dynkin_basket_delta,
            p6.xva_call_y0,
            p6.dynkin_duality_gap,
            p6.max_stationarity_residual,
            self.composite_live_metric,
        ];
        ensure(vals.iter().all(|v| v.is_finite()), "non-finite desk metric")?;
        ensure(
            p1.swpn_parity_err.abs() < 1e-6 && p1.infl_parity_err.abs() < 1e-6,
            "rates/inflation put-call parity violated",
        )?;
        ensure(
            p2.dispersion_parity_err < 1e-10 && p2.fx_cosine_law_err < 1e-10,
            "LSC dispersion parity or FX triangle cosine law violated",
        )?;
        ensure(
            p3.fp_mass_error < 1e-10 && p3.flow_residual < 1e-9,
            "Markov FP mass or systemic clearing flow conservation violated",
        )?;
        ensure(
            p4.euler_kva_residual <= 1e-9 * (1.0 + p4.kva.abs()),
            "dynamic KVA Euler allocation conservation violated",
        )?;
        ensure(
            p5.cos_parity_err < 1e-8,
            "TCLP/Sato certified COS put-call parity violated",
        )?;
        ensure(
            p6.max_stationarity_residual < 1e-6,
            "nonlinear FBSDE DBDP stationarity residual exceeded tolerance",
        )?;
        Ok(())
    }

    /// Composite scenario-sensitive live metric surfaced on Workstation Tab `#155`.
    #[inline]
    pub fn composite_live_metric(&self) -> f64 {
        self.composite_live_metric
    }

    /// Render a deterministic, box-aligned, strictly plain-ASCII institutional desk frame.
    pub fn render_frame(&self) -> DeskResult<String> {
        self.validate()?;
        const W: usize = 96;
        let (mut out, mut buf) = (String::with_capacity(2400), String::with_capacity(W));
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
        let p1 = self.rates_inflation_sv;
        let p2 = self.lsc_fx_triangle;
        let p3 = self.credit_systemic;
        let p4 = self.dynamic_capital_kva;
        let p5 = self.mlqmc_levy;
        let p6 = self.nonlinear_fbsde;

        sep(&mut out, '=');
        r!("FRONTIER DESK: 2F-SV / SV-JY / LSC-FX-TRI / BSLP-SYS / DYN-KVA / MLQMC-FBSDE | {:04}-{:02}-{:02}"; y; m; d);
        r!("SCENARIO: {:<22} |  TAB #155 LIVE METRIC: {:>+12.4}"; self.scenario.label(); self.composite_live_metric);
        sep(&mut out, '=');
        r!("[1] 2F-SV-CHEYETTE (RICCATI-LEWIS) & SV-JY INFLATION (CF4 RICCATI-COS)");
        r!("  2F-SV & SV-JY   | Swp2x10:{:>6.2} Vega1%:{:>5.2} CMS:{:>5.2} | ZcCap:{:>6.1} ZciisSwp:{:>6.1}";
            p1.swpn_payer_pv; p1.swpn_vega_1pct; p1.cms_spread_caplet_pv; p1.infl_zc_cap_pv; p1.zciis_swpn_pv);
        sep(&mut out, '-');
        r!(
            "[2] MULTI-ASSET LSC AUTOCALL/DISPERSION (SIMD-AAD) & 3-CCY FX TRIANGLE LOCAL CORR (ADI)"
        );
        r!("  LSC & FX Tri    | Auto:{:>6.2} Pr:{:>5.1}% Disp:{:>+6.2} | FxKO:{:>5.2} Rho:{:>5.3} Err:{:>7.1e}";
            p2.autocall_pv; p2.autocall_prob * 100.0; p2.dispersion_swap_pv; p2.fx_cross_ko_pv; p2.fx_local_corr_atm; p2.fx_cosine_law_err);
        sep(&mut out, '-');
        r!("[3] 2D MARKOVIAN BSLP CDO SMILE & SYSTEMIC INTERBANK CLEARING / FIRE-SALE CONTAGION");
        r!("  BSLP & Systemic | Idx:{:>5.1}bp EqUpf:{:>5.1}% Mz:{:>5.1}bp | SysL:{:>6.1} FS:{:>5.1} Def:{:>2.0}";
            p3.index_fair_spread_bp; p3.equity_upfront * 100.0; p3.mezz_fair_spread_bp; p3.systemic_loss; p3.fire_sale_loss; p3.default_count);
        sep(&mut out, '-');
        r!("[4] DYNAMIC CRE52 SA-CCR / MAR50 SA-CVA / ENDGAME OUTPUT FLOOR & FUNGIBLE-RESERVE KVA");
        r!("  Dynamic KVA     | KVA:{:>8.1} CVA:{:>8.1} XVA:{:>8.1} | EAD:{:>8.0} Euler:{:>7.1e}";
            p4.kva; p4.cva; p4.total_xva; p4.ead_t0; p4.euler_kva_residual);
        sep(&mut out, '-');
        r!("[5] HIERARCHICAL MLQMC (SIMD-AAD) & TIME-CHANGED LEVY / SATO CERTIFIED COS");
        r!("  MLQMC & TCLP    | Bkt:{:>6.3} Del:{:>5.3} SE:{:>5.3} | Hest:{:>6.3} Sato:{:>6.3} Par:{:>7.1e}";
            p5.mlqmc_basket_call; p5.mlqmc_eq_delta; p5.mlqmc_std_err; p5.tclp_heston_call; p5.sato_nig_put; p5.cos_parity_err);
        sep(&mut out, '-');
        r!("[6] HIGH-DIMENSIONAL COUPLED NONLINEAR & DOUBLY-REFLECTED FBSDE (DBDP + PRIMAL-DUAL)");
        r!("  Nonlinear FBSDE | DynkinY0:{:>6.3} Del:{:>+6.3} XvaCall:{:>6.3} | Gap:{:>5.3} Res:{:>7.1e}";
            p6.dynkin_y0; p6.dynkin_basket_delta; p6.xva_call_y0; p6.dynkin_duality_gap; p6.max_stationarity_residual);
        sep(&mut out, '=');
        Ok(out)
    }
}

/// Standalone institutional desk orchestrating all 6 Sprint 5 frontier pipelines.
#[derive(Clone, Debug)]
pub struct Sprint5FrontierDesk {
    ref_date: Date,
    scenario: ScenarioKind,
}

impl Default for Sprint5FrontierDesk {
    fn default() -> Self {
        Self::new()
    }
}

impl Sprint5FrontierDesk {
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

    pub fn scenario(&self) -> ScenarioKind {
        self.scenario
    }

    pub fn set_scenario(&mut self, scenario: ScenarioKind) {
        self.scenario = scenario;
    }

    pub fn evaluate(&self) -> DeskResult<Sprint5FrontierSnapshot> {
        let inp = DeskInputs::from_scenario(self.ref_date, self.scenario);
        eval_frontier_desk(self.scenario, &inp)
    }

    pub fn render_frame(&self) -> DeskResult<String> {
        self.evaluate()?.render_frame()
    }
}

#[derive(Clone, Copy, Debug)]
struct DeskInputs {
    ref_date: Date,
    r_dom: f64,
    r_for: f64,
    slope: f64,
    eq_spot: f64,
    eq_vol: f64,
    fx_spot: f64,
    fx_vol: f64,
    credit_hazard: f64,
    infl_rate: f64,
    corr: f64,
}

impl DeskInputs {
    fn from_scenario(ref_date: Date, scenario: ScenarioKind) -> Self {
        let (r_dom, r_for, slope, eq_spot, eq_vol, fx_spot, fx_vol, credit_hazard, infl_rate, corr) =
            match scenario {
                ScenarioKind::Normal => (
                    0.042, 0.022, 0.006, 100.0, 0.20, 1.15, 0.12, 0.018, 0.024, 0.35,
                ),
                ScenarioKind::RatesPlus50Bp => (
                    0.047, 0.025, 0.006, 99.0, 0.21, 1.16, 0.125, 0.019, 0.026, 0.37,
                ),
                ScenarioKind::CurveInversion => (
                    0.052, 0.030, -0.008, 96.0, 0.23, 1.13, 0.135, 0.024, 0.021, 0.42,
                ),
                ScenarioKind::EquityCrashMinus15Pct => (
                    0.038, 0.020, 0.009, 85.0, 0.32, 1.09, 0.165, 0.030, 0.020, 0.60,
                ),
                ScenarioKind::CreditWideningPlus100Bp => (
                    0.041, 0.021, 0.007, 93.0, 0.26, 1.12, 0.145, 0.032, 0.023, 0.55,
                ),
                ScenarioKind::StagflationPlus150Bp => (
                    0.057, 0.031, 0.002, 90.0, 0.28, 1.18, 0.155, 0.027, 0.039, 0.50,
                ),
            };
        Self {
            ref_date,
            r_dom,
            r_for,
            slope,
            eq_spot,
            eq_vol,
            fx_spot,
            fx_vol,
            credit_hazard,
            infl_rate,
            corr,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct SlopedZeroCurve {
    ref_date: Date,
    r_short: f64,
    slope: f64,
    spread: f64,
}

impl SlopedZeroCurve {
    fn zero(&self, t: f64) -> f64 {
        self.r_short + self.spread + self.slope * t.clamp(0.0, 10.0) / 10.0
    }
}

impl<T: Real> YieldTermStructure<T> for SlopedZeroCurve {
    fn reference_date(&self) -> Date {
        self.ref_date
    }
    fn discount_factor(&self, t: f64) -> T {
        T::from_f64((-self.zero(t.max(0.0)) * t.max(0.0)).exp())
    }
    fn zero_rate(&self, t: f64) -> T {
        T::from_f64(self.zero(t))
    }
    fn instantaneous_forward(&self, t: f64) -> T {
        let t = t.max(0.0);
        let dz = if t < 10.0 { self.slope / 10.0 } else { 0.0 };
        T::from_f64(self.zero(t) + t * dz)
    }
}

fn eval_pipeline_1(inp: &DeskInputs) -> DeskResult<RatesInflationSvSummary> {
    const NOTIONAL: f64 = 10_000.0;
    let ois = SlopedZeroCurve {
        ref_date: inp.ref_date,
        r_short: inp.r_dom,
        slope: inp.slope,
        spread: 0.0,
    };
    let fwd = SlopedZeroCurve {
        spread: 0.0010,
        ..ois
    };
    let qg_model = |vol_scale: f64| -> Qg2fSvModel<f64> {
        let s1 = 0.0060 * (0.75 + 1.25 * inp.eq_vol);
        let s2 = 0.0045 * (0.75 + 1.25 * inp.eq_vol);
        let rho_12 = (-0.30 - 0.50 * (inp.corr - 0.35)).clamp(-0.85, 0.85);
        Qg2fSvModel::new_constant(
            0.03,
            0.50,
            vol_scale * s1,
            vol_scale * s2,
            2.0,
            0.0,
            0.0,
            2.0,
            0.90,
            0.30 + 0.50 * inp.corr,
            rho_12,
            -0.30,
            -0.20,
            15.0,
        )
    };
    let qg_model_d = |vol_scale: Dual<1>| -> Qg2fSvModel<Dual<1>> {
        let s1 = 0.0060 * (0.75 + 1.25 * inp.eq_vol);
        let s2 = 0.0045 * (0.75 + 1.25 * inp.eq_vol);
        let rho_12 = (-0.30 - 0.50 * (inp.corr - 0.35)).clamp(-0.85, 0.85);
        Qg2fSvModel::new_constant(
            Dual::from_value(0.03),
            Dual::from_value(0.50),
            vol_scale * s1,
            vol_scale * s2,
            Dual::from_value(2.0),
            Dual::zero(),
            Dual::zero(),
            Dual::from_value(2.0),
            Dual::from_value(0.90),
            Dual::from_value(0.30 + 0.50 * inp.corr),
            Dual::from_value(rho_12),
            Dual::from_value(-0.30),
            Dual::from_value(-0.20),
            15.0,
        )
    };

    let expiry = 2.0;
    let swap_10y: Vec<f64> = (0..=10).map(|k| expiry + k as f64).collect();
    let swap_2y: Vec<f64> = (0..=2).map(|k| expiry + k as f64).collect();
    let m = qg_model(1.0);
    let proj =
        project_qg2f_sv_swaption(&m, &ois, &fwd, expiry, &swap_10y).map_err(|e| e.to_string())?;
    let strike = proj.forward_swap_rate + 0.0025;

    let m_d = qg_model_d(Dual::variable(1.0, 0));
    let (_, payer_d) = price_qg2f_sv_european_swaption_strip(
        &m_d,
        &ois,
        &fwd,
        Dual::from_value(NOTIONAL),
        expiry,
        &swap_10y,
        &[Dual::from_value(strike)],
        true,
    )
    .map_err(|e| e.to_string())?;
    let (_, recv) = price_qg2f_sv_european_swaption_strip(
        &m,
        &ois,
        &fwd,
        NOTIONAL,
        expiry,
        &swap_10y,
        &[strike],
        false,
    )
    .map_err(|e| e.to_string())?;
    let payer = payer_d[0].val;
    let parity = payer - recv[0] - NOTIONAL * proj.annuity * (proj.forward_swap_rate - strike);

    let atm_cms = project_qg2f_sv_cms_spread(
        &m, &ois, &fwd, expiry, expiry, &swap_10y, &swap_2y, 1.0, 1.0, 0.0,
    )
    .map_err(|e| e.to_string())?
    .forward_spread;
    let cms = price_qg2f_sv_cms_spread_riccati(
        &m, &ois, &fwd, NOTIONAL, expiry, expiry, 1.0, &swap_10y, &swap_2y, 1.0, 1.0, 0.0, atm_cms,
        true,
    )
    .map_err(|e| e.to_string())?;

    let mut p = SvJyParams::continuous(
        0.05,
        0.04,
        SvJyFactorVol::constant(0.0060 * (0.75 + 1.25 * inp.eq_vol)),
        SvJyFactorVol::constant(0.0060),
        SvJyFactorVol::constant(0.010 + 0.40 * (inp.infl_rate - 0.02).abs()),
        1.2,
        1.0,
        0.30 + inp.corr,
        1.0,
        SvJyCorrelation {
            rho_nr: 0.55,
            rho_ni: -0.20,
            rho_nv: -0.15,
            rho_ri: 0.25,
            rho_rv: -0.10,
            rho_iv: (-inp.corr).clamp(-0.75, 0.75),
        },
    );
    p.reference_date = inp.ref_date;
    let jy = SvJyModel::new(p).map_err(|e| e.to_string())?;
    let cfg = SvJyFourierConfig::cos(96, 10.0);
    let t_m = 5.0;
    let df5: f64 = YieldTermStructure::<f64>::discount_factor(&ois, t_m);
    let fwd_ratio = (inp.infl_rate * t_m).exp();
    let k_cap = 1.02_f64.powf(t_m);
    let jy_d = jy.map_scalars(Dual::<1>::from_value);
    let cap_d = jy_d
        .price_zc_cpi_option(
            Dual::from_value(NOTIONAL),
            Dual::from_value(df5),
            t_m,
            t_m,
            Dual::variable(fwd_ratio, 0),
            Dual::from_value(k_cap),
            true,
            cfg,
        )
        .map_err(|e| e.to_string())?;
    let floor = jy
        .price_zc_cpi_option(NOTIONAL, df5, t_m, t_m, fwd_ratio, k_cap, false, cfg)
        .map_err(|e| e.to_string())?;
    let cap_pv = cap_d.npv.val;
    let infl_parity =
        cap_pv - floor.npv - NOTIONAL * df5 * (cap_d.adjusted_forward_ratio.val - k_cap);
    let ie01 = cap_d.npv.d[0] * t_m * fwd_ratio * 1e-4;
    let zciis = jy
        .price_european_zciis_swaption(
            NOTIONAL,
            df5,
            2.0,
            t_m,
            fwd_ratio,
            1.025_f64.powf(t_m),
            true,
            cfg,
        )
        .map_err(|e| e.to_string())?;

    Ok(RatesInflationSvSummary {
        swpn_payer_pv: payer,
        swpn_vega_1pct: payer_d[0].d[0] * 0.01,
        swpn_parity_err: parity,
        cms_spread_caplet_pv: cms.caplet_pv,
        infl_zc_cap_pv: cap_pv,
        infl_cap_ie01: ie01,
        infl_parity_err: infl_parity,
        zciis_swpn_pv: zciis.npv,
    })
}

fn eval_pipeline_2(inp: &DeskInputs) -> DeskResult<LscFxTriangleSummary> {
    let fixings = [100.0, 102.0, 97.0];
    let spots: Vec<f64> = fixings.iter().map(|f| f * inp.eq_spot / 100.0).collect();
    let vol_scale = [1.0, 1.1, 0.9];
    let rho = inp.corr.clamp(-0.4, 0.85);
    let market = LscMarketSpec {
        spots,
        index_weights: vec![1.0 / 3.0; 3],
        rate: LscRateSchedule::PiecewiseConstant {
            times: vec![0.5, 1.0],
            rates: vec![inp.r_dom, inp.r_dom + inp.slope],
        },
        div_yields: vec![0.01, 0.015, 0.005],
        constituent_surfaces: vol_scale
            .iter()
            .map(|s| LscSmileSurface::Flat(inp.eq_vol * s))
            .collect(),
        base_correlation: (0..3)
            .map(|i| (0..3).map(|j| if i == j { 1.0 } else { rho }).collect())
            .collect(),
        lambda_max: 0.95,
        jacobi: LscJacobiParams::deterministic(),
    };
    let lc = LscLocalCorrelationGrid::flat(0.15, 0.95).map_err(|e| e.to_string())?;
    let model = LscCalibratedModel::try_new(market, lc).map_err(|e| e.to_string())?;

    let autocall = LscExoticPayoff::WorstOfAutocall(LscWorstOfAutocallSpec {
        notional: 100.0,
        initial_fixings: fixings.to_vec(),
        observation_times: vec![0.25, 0.5, 0.75, 1.0],
        style: LscAutocallStyle::PhoenixMemory {
            autocall_barriers: vec![1.0, 1.0, 0.95, 0.95],
            redemption_bonuses: vec![0.0; 4],
            coupon_barriers: vec![0.75; 4],
            coupon_rates: vec![0.02; 4],
            memory_coupon: true,
        },
        knock_in_barrier: 0.65,
        put_strike: 1.0,
        observe_ki_all_dates: true,
        barrier_smoothing_eps: 0.02,
        smooth_min_temp: 0.01,
    });
    let mc_ac = LscMcConfig {
        n_paths: 2_048,
        substeps_per_obs: 1,
        generator: LscPathGenerator::PhiloxAntithetic { seed: 2026 },
    };
    let ac = try_price_lsc_exotic_simd_aad(&model, &autocall, &mc_ac).map_err(|e| e.to_string())?;
    let corr_cega: f64 = (0..3)
        .flat_map(|i| (0..i).map(move |j| (i, j)))
        .map(|(i, j)| ac.greeks.corr_cega[i][j])
        .sum();

    let mk_disp = |position| {
        LscExoticPayoff::Dispersion(LscDispersionOptionSpec {
            metric: LscDispersionMetric::Variance,
            position,
            constituent_weights: vec![1.0 / 3.0; 3],
            strike: 0.02,
            notional: 1_000.0,
            observation_times: (1..=6).map(|k| k as f64 / 6.0).collect(),
            annualization_factor: None,
        })
    };
    let mc_disp = LscMcConfig {
        n_paths: 1_024,
        substeps_per_obs: 1,
        generator: LscPathGenerator::PhiloxAntithetic { seed: 555 },
    };
    let px = |pos| {
        try_price_lsc_exotic_primal_simd(&model, &mk_disp(pos), &mc_disp)
            .map(|r| r.0)
            .map_err(|e| e.to_string())
    };
    let call = px(LscPayoffPosition::Call)?;
    let put = px(LscPayoffPosition::Put)?;
    let swap = px(LscPayoffPosition::Swap)?;

    let spot_y = 150.0;
    let spot_x = inp.fx_spot * spot_y;
    let tri_mkt =
        FxTriangleMarket::try_from_flat_rates(spot_x, spot_y, 0.005, inp.r_for, inp.r_dom)
            .map_err(|e| e.to_string())?;
    let sig_z = inp.fx_vol;
    let sig_y = (0.10 + 0.5 * (inp.fx_vol - 0.12)).clamp(0.03, 0.90 * sig_z);
    let rho_xy = (0.35 + 0.5 * inp.corr).clamp(-0.90, 0.90);
    let disc = sig_z * sig_z - sig_y * sig_y * (1.0 - rho_xy * rho_xy);
    ensure(disc > 0.0, "FX triangle inputs violate triangle inequality")?;
    let sig_x = rho_xy * sig_y + disc.sqrt();
    let expiry = 1.0;
    let lv_x = ConstantFxLocalVol::try_new(sig_x).map_err(|e| e.to_string())?;
    let lv_y = ConstantFxLocalVol::try_new(sig_y).map_err(|e| e.to_string())?;
    let lv_z = ConstantFxLocalVol::try_new(sig_z).map_err(|e| e.to_string())?;
    let cal_cfg = FxTriangleCalibrationConfig {
        nx: 21,
        ny: 21,
        nz: 21,
        nt: 8,
        ..Default::default()
    };
    let cal = try_calibrate_fx_triangle_local_corr(&tri_mkt, expiry, &lv_x, &lv_y, &lv_z, &cal_cfg)
        .map_err(|e| e.to_string())?;
    let cosine_law_err = cal
        .rho_loc_slices
        .iter()
        .flatten()
        .fold(0.0_f64, |m, r| m.max((r - rho_xy).abs()));

    let adi_cfg = FxTriangleAdiConfig {
        nx: 41,
        ny: 41,
        nt: 24,
        rannacher_steps: 2,
        ..Default::default()
    };
    let strike_z = 1.15;
    let ko = try_price_fx_triangle_exotic_adi(
        &cal,
        &FxTrianglePayoff::CrossPairKnockOut {
            strike_z,
            is_call: true,
            barrier_y: 170.0,
            barrier_dir: FxTriangleKnockOutDirection::UpAndOut,
            monitoring: TriangleBarrierMonitoring::Continuous,
            settle_in_pivot_c2: true,
            notional: 100.0,
        },
        &adi_cfg,
    )
    .map_err(|e| e.to_string())?;
    let van = try_price_fx_triangle_exotic_adi(
        &cal,
        &FxTrianglePayoff::CrossPairVanilla {
            strike_z,
            is_call: true,
            settle_in_pivot_c2: true,
        },
        &adi_cfg,
    )
    .map_err(|e| e.to_string())?;
    let margrabe =
        try_price_margrabe_closed_form(&tri_mkt, expiry, sig_x, sig_y, rho_xy, 1.0, strike_z)
            .map_err(|e| e.to_string())?;

    Ok(LscFxTriangleSummary {
        autocall_pv: ac.price,
        autocall_delta: ac.greeks.spot_deltas.iter().sum(),
        autocall_corr_cega: corr_cega,
        autocall_prob: ac.diagnostics.autocall_probability.unwrap_or(f64::NAN),
        dispersion_swap_pv: swap,
        dispersion_parity_err: (call - put - swap).abs(),
        fx_cross_ko_pv: ko.price,
        fx_cross_vanilla_pv: van.price,
        fx_margrabe_err: van.price - margrabe / spot_y,
        fx_ko_delta_x: ko.delta_x,
        fx_local_corr_atm: cal.local_corr(0.5 * expiry, 0.0),
        fx_cosine_law_err: cosine_law_err,
    })
}

fn eval_pipeline_3(inp: &DeskInputs) -> DeskResult<CreditSystemicSummary> {
    const POOL: usize = 50;
    const MATURITY: f64 = 3.0;
    let mk_markov = |bump: f64| -> MarkovLossSmileModel<f64> {
        let contagion = 1.5 * inp.corr;
        let rates = |h: f64| -> Vec<f64> {
            (0..POOL)
                .map(|n| (h + bump) * (1.0 + contagion * n as f64 / POOL as f64))
                .collect()
        };
        MarkovLossSmileModel {
            pool_size: POOL,
            spread_factor: SpreadFactorParams {
                mean_reversion: 0.5,
                volatility: 0.10 + 0.30 * inp.corr,
                default_jump: 0.10 * inp.corr,
                initial_factor: 0.0,
                link: SpreadFactorLink::Exponential,
            },
            downturn_lgd: DownturnLgdSpec {
                r_min: 0.25,
                r_max: 0.45,
                alpha_r: 0.5,
                beta_n: 4.0,
            },
            slices: vec![
                LocalIntensitySlice {
                    maturity: 1.0,
                    rates_by_default_count: rates(inp.credit_hazard),
                },
                LocalIntensitySlice {
                    maturity: MATURITY,
                    rates_by_default_count: rates(inp.credit_hazard * 1.15),
                },
            ],
        }
    };
    let model = mk_markov(0.0);
    let discount = MarkovDiscountCurve::PiecewiseZero {
        pillar_times: vec![0.25, MATURITY],
        zero_rates: vec![inp.r_dom, inp.r_dom + inp.slope],
    };
    let cfg = MarkovLossSolverConfig {
        x_grid_points: 9,
        time_steps_per_year: 12,
        ..Default::default()
    };
    let n_q = (MATURITY * 4.0).round() as usize;
    let pay: Vec<f64> = (1..=n_q).map(|k| 0.25 * k as f64).collect();
    let acc = vec![0.25; n_q];
    let index_spec = MarkovIndexCdsSpec {
        side: ProtectionSide::Buyer,
        notional: 1.0,
        start_time: 0.0,
        payment_times: pay.clone(),
        accrual_fractions: acc.clone(),
        running_spread: 0.01,
        settles_accrual: true,
    };
    let tranche = |a: f64, d: f64, running: f64| MarkovCdoTrancheSpec {
        side: ProtectionSide::Buyer,
        notional: 1.0,
        attachment: a,
        detachment: d,
        start_time: 0.0,
        forward_convention: ForwardTrancheConvention::SpotAttachmentForwardWindow,
        payment_times: pay.clone(),
        accrual_fractions: acc.clone(),
        running_spread: running,
        upfront_fraction: 0.0,
        settles_accrual: true,
    };
    let idx =
        price_markov_index_cds(&model, &index_spec, &discount, &cfg).map_err(|e| e.to_string())?;
    let eq = price_markov_cdo_tranche(&model, &tranche(0.0, 0.07, 0.05), &discount, &cfg)
        .map_err(|e| e.to_string())?;
    let mezz = price_markov_cdo_tranche(&model, &tranche(0.07, 0.15, 0.0), &discount, &cfg)
        .map_err(|e| e.to_string())?;
    let bumped = mk_markov(1e-4);
    let idx_up =
        price_markov_index_cds(&bumped, &index_spec, &discount, &cfg).map_err(|e| e.to_string())?;
    let snap = solve_markov_loss_distribution(&model, MATURITY, &cfg).map_err(|e| e.to_string())?;

    let eq_px = (10.0 * inp.eq_spot / 100.0).max(0.5);
    let bond_px =
        10.0 * (-5.0 * 0.6 * (inp.credit_hazard - 0.018) - 4.0 * (inp.r_dom - 0.042)).exp();
    let drain = (1.0 - 3.0 * (inp.credit_hazard - 0.018) - 0.5 * (inp.eq_vol - 0.20)).max(0.25);
    let impact = (0.025 * (1.0 + inp.corr) / 1.35).max(1e-4);
    let ccp_scale = (inp.eq_vol / 0.20).max(0.2);
    let spec = SystemicClearingSpec {
        liquid_buffers: [10.0, 30.0, 42.0, 25.0, 140.0]
            .iter()
            .map(|e| e * drain)
            .collect(),
        illiquid_holdings: vec![
            vec![2.0, 1.5],
            vec![3.0, 2.0],
            vec![2.5, 2.0],
            vec![1.5, 1.0],
            vec![2.0, 1.0],
        ],
        initial_prices: vec![eq_px, bond_px],
        interbank_liabilities: vec![
            vec![0.0, 25.0, 20.0, 15.0, 10.0],
            vec![5.0, 0.0, 30.0, 10.0, 15.0],
            vec![0.0, 15.0, 0.0, 40.0, 20.0],
            vec![0.0, 10.0, 50.0, 0.0, 15.0],
            vec![0.0, 20.0, 35.0, 55.0, 0.0],
        ],
        external_liabilities: vec![50.0, 40.0, 25.0, 20.0, 10.0],
        liquid_recovery_alpha: vec![0.80, 0.90, 0.85, 0.88, 0.95],
        illiquid_recovery_beta: vec![0.75, 0.85, 0.80, 0.82, 0.90],
        liquidation_weights: vec![
            vec![1.0, 1.0],
            vec![0.9, 0.8],
            vec![1.0, 0.85],
            vec![0.95, 1.0],
            vec![1.0, 1.0],
        ],
        leverage_caps: vec![None, None, Some(1.60), Some(1.30), Some(10.0)],
        interbank_risk_weight: 1.0,
        impact_model: PriceImpactModel::Exponential,
        impact_gamma: vec![impact, impact * 1.2],
        linear_price_floor_fraction: 0.0,
        ccp_waterfall: Some(CcpWaterfallSpec {
            member_default_loss: [85.0, 20.0, 15.0, 15.0, 10.0]
                .iter()
                .map(|c| c * ccp_scale)
                .collect(),
            initial_margin: vec![25.0, 15.0, 12.0, 12.0, 10.0],
            default_fund: vec![12.0, 6.0, 5.0, 5.0, 4.0],
            vmgh_eligible_gains: vec![5.0, 4.0, 3.0, 2.0, 2.0],
            vmgh_haircut_cap: 0.75,
            skin_in_the_game: 8.0,
            assessment_caps: vec![30.0, 20.0, 20.0, 20.0, 20.0],
            vmgh_placement: VmghPlacement::AfterDefaulterIm,
        }),
    };
    let sys_cfg = SystemicClearingConfig::default();
    let rep = try_solve_systemic_clearing_firesale(&spec, &sys_cfg).map_err(|e| e.to_string())?;
    let eq_sys = &rep.greatest;
    let defaults = eq_sys
        .regimes
        .iter()
        .filter(|r| **r == NodeRegime::Defaulting)
        .count() as f64;
    let h = 1e-3;
    let loss_at = |shift: f64| -> DeskResult<f64> {
        let mut s = spec.clone();
        s.liquid_buffers.iter_mut().for_each(|e| *e += shift);
        try_solve_systemic_clearing_branch(&s, ClearingEquilibriumBranch::Greatest, &sys_cfg)
            .map(|q| q.total_systemic_loss)
            .map_err(|e| e.to_string().into())
    };
    let dloss = (loss_at(h)? - loss_at(-h)?) / (2.0 * h);

    Ok(CreditSystemicSummary {
        index_fair_spread_bp: idx.fair_spread * 1e4,
        equity_upfront: eq.fair_upfront_fraction,
        mezz_fair_spread_bp: mezz.fair_running_spread * 1e4,
        index_cs01: idx_up.npv - idx.npv,
        fp_mass_error: (snap.total_mass - 1.0).abs(),
        systemic_loss: eq_sys.total_systemic_loss,
        fire_sale_loss: eq_sys.fire_sale_mtm_loss,
        default_count: defaults,
        dloss_dbuffer: dloss,
        multiplicity_gap: rep.multiplicity_gap_l1.abs(),
        flow_residual: eq_sys.flow_of_funds_residual.abs(),
    })
}

fn eval_pipeline_4(inp: &DeskInputs) -> DeskResult<DynamicCapitalKvaSummary> {
    let pillars = vec![0.5, 1.0, 2.0, 5.0];
    let curve = |ccy: &str, r0: f64, slope: f64| CgXvaZeroCurveSpec {
        ccy: ccy.into(),
        pillar_times: pillars.clone(),
        zero_rates: pillars.iter().map(|t| r0 + slope * t / 5.0).collect(),
    };
    let h = inp.credit_hazard;
    let c = inp.corr.clamp(-0.6, 0.75);
    let market = CgXvaMarketInputs {
        reference_date: inp.ref_date,
        zero_curves: vec![
            curve("USD", inp.r_dom, inp.slope),
            curve("EUR", inp.r_for, 0.5 * inp.slope),
        ],
        ir_reversions: vec![0.05, 0.04],
        ir_vols: vec![0.010, 0.008],
        fx_spots: vec![inp.fx_spot],
        fx_vols: vec![inp.fx_vol],
        correlation: vec![
            vec![1.0, c, -0.3 * c],
            vec![c, 1.0, 0.3 * c],
            vec![-0.3 * c, 0.3 * c, 1.0],
        ],
        cpty_hazard: CgXvaHazardCurveSpec {
            pillar_times: vec![1.0, 3.0, 5.0],
            hazard_rates: vec![h, 1.1 * h, 1.2 * h],
        },
        own_hazard: CgXvaHazardCurveSpec {
            pillar_times: vec![1.0, 3.0, 5.0],
            hazard_rates: vec![0.008, 0.010, 0.012],
        },
        lgd_counterparty: 0.60,
        lgd_own: 0.60,
        funding_borrow_spread: 0.004 + 0.3 * h,
        funding_lend_spread: 0.003,
        im_funding_spread: 0.005,
        csa_threshold: None,
    };
    let trades = vec![
        CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
            ccy_idx: 0,
            notional: 10_000_000.0,
            fixed_rate: 0.040,
            start_time: 0.0,
            payment_times: vec![1.0, 2.0, 3.0],
            accruals: vec![1.0, 1.0, 1.0],
            is_payer: true,
        }),
        CgXvaTradeSpec::FxForward(CamFxForward::from_strike(1, 4_000_000.0, 1.15, 2.0, true)),
        CgXvaTradeSpec::FxOption(CamFxOption::call(1, 3_000_000.0, 1.15, 2.0, true)),
    ];
    let times = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0];
    let cfg = CgXvaConfig::default().with_paths(64).with_seed(0x5504);
    let mut cap = DynamicCapitalKvaSpec::basel_endgame_default(0.10);
    cap.fungible_reserve_fraction = 0.5;
    let opt = DynamicCapitalKvaOptions::new(cap).with_euler_allocation(true);
    let v = try_evaluate_dynamic_capital_kva(
        &cfg,
        &market,
        &CgXvaMarketExtensions::default(),
        &opt,
        &trades,
        &times,
    )
    .map_err(|e| e.to_string())?;
    let snap = v.t0_snapshot.as_ref().ok_or("missing t0 snapshot")?;
    let sum_kva: f64 = v.trade_allocations.iter().map(|a| a.kva).sum();
    Ok(DynamicCapitalKvaSummary {
        kva: v.kva,
        cva: v.cva,
        total_xva: v.total_xva,
        ead_t0: snap.sa_ccr.ead,
        sa_cva_capital_t0: snap.sa_cva_capital,
        euler_kva_residual: (sum_kva - v.kva).abs(),
    })
}

fn eval_pipeline_5(inp: &DeskInputs) -> DeskResult<MlqmcLevySummary> {
    let t = 1.0;
    let q_eq = 0.015;
    let fx_rebased = 100.0 * inp.fx_spot / 1.15;
    let alloc = MlqmcFixedAllocation {
        log2_points_per_level: vec![6, 4, 2],
        replicates: 8,
        seed: 20_486,
        sobol_family: SobolFamily::JoeKuoD6,
        direction_seed: 1,
        scramble_mode: MlqmcScrambleMode::OwenDigitalNet,
    };
    let basket = GbmLocalVolMlqmcSpec {
        spots: vec![inp.eq_spot, fx_rebased],
        vols: vec![inp.eq_vol, inp.fx_vol],
        dividends: vec![q_eq, inp.r_for],
        weights: vec![0.5, 0.5],
        corr: vec![1.0, inp.corr, inp.corr, 1.0],
        rate: inp.r_dom,
        maturity: t,
        base_steps: 2,
        scheme: MlqmcGbmScheme::AntitheticLogMilstein,
        local_vol: MlqmcLocalVol::Constant,
        pre_integrate: true,
    };
    let rep = try_price_and_greeks_gbm_mlqmc_simd_aad(
        &basket,
        &MlqmcPayoff::BasketCall { strike: 100.0 },
        &alloc,
    )
    .map_err(|e| e.to_string())?;

    let single = GbmLocalVolMlqmcSpec {
        spots: vec![inp.eq_spot],
        vols: vec![inp.eq_vol],
        dividends: vec![q_eq],
        weights: vec![1.0],
        corr: vec![1.0],
        ..basket.clone()
    };
    let k_eq = inp.eq_spot;
    let mlqmc_call =
        try_price_gbm_mlqmc_real(&single, &MlqmcPayoff::EuropeanCall { strike: k_eq }, &alloc)
            .map_err(|e| e.to_string())?;
    let bs_call = black_scholes_price(inp.eq_spot, k_eq, inp.eq_vol, t, inp.r_dom, q_eq, true);

    let cfg = MomentCertifiedCosConfig::default();
    let strikes = [0.9 * inp.eq_spot, inp.eq_spot];
    let v0 = inp.eq_vol * inp.eq_vol;
    let heston = TimeChangedLevy::heston(v0, 1.5, 1.1 * v0, 0.5, -inp.corr);
    let h_call = try_cos_tclp_price_strip(
        &heston,
        inp.eq_spot,
        &strikes,
        inp.r_dom,
        q_eq,
        t,
        OptionType::Call,
        &cfg,
    )
    .map_err(|e| e.to_string())?;
    let h_put = try_cos_tclp_price_strip(
        &heston,
        inp.eq_spot,
        &strikes,
        inp.r_dom,
        q_eq,
        t,
        OptionType::Put,
        &cfg,
    )
    .map_err(|e| e.to_string())?;

    let d = Dual::<1>::from_value;
    let heston_d = TimeChangedLevy::heston(d(v0), d(1.5), d(1.1 * v0), d(0.5), d(-inp.corr));
    let h_call_d = try_cos_tclp_price_strip(
        &heston_d,
        Dual::<1>::variable(inp.eq_spot, 0),
        &[d(inp.eq_spot)],
        d(inp.r_dom),
        d(q_eq),
        d(t),
        OptionType::Call,
        &cfg,
    )
    .map_err(|e| e.to_string())?;

    let nig = NormalInverseGaussian::pure_jump(14.0, -3.2 * (1.0 + inp.corr), 2.1 * inp.eq_vol);
    let sato = SatoProcess::new(nig, 0.5);
    let s_call = try_cos_sato_price_strip(
        &sato,
        inp.eq_spot,
        &strikes,
        inp.r_dom,
        q_eq,
        t,
        OptionType::Call,
        &cfg,
    )
    .map_err(|e| e.to_string())?;
    let s_put = try_cos_sato_price_strip(
        &sato,
        inp.eq_spot,
        &strikes,
        inp.r_dom,
        q_eq,
        t,
        OptionType::Put,
        &cfg,
    )
    .map_err(|e| e.to_string())?;

    let mut parity = 0.0_f64;
    for (j, &k) in strikes.iter().enumerate() {
        let fwd = inp.eq_spot * (-q_eq * t).exp() - k * (-inp.r_dom * t).exp();
        parity = parity.max((h_call.prices[j] - h_put.prices[j] - fwd).abs());
        parity = parity.max((s_call.prices[j] - s_put.prices[j] - fwd).abs());
    }

    Ok(MlqmcLevySummary {
        mlqmc_basket_call: rep.price,
        mlqmc_eq_delta: rep.deltas[0],
        mlqmc_std_err: rep.standard_error,
        mlqmc_bs_abs_err: (mlqmc_call - bs_call).abs(),
        tclp_heston_call: h_call.prices[1],
        tclp_heston_delta: h_call_d.prices[0].d[0],
        sato_nig_put: s_put.prices[0],
        cos_parity_err: parity,
    })
}

fn eval_pipeline_6(inp: &DeskInputs) -> DeskResult<NonlinearFbsdeSummary> {
    const D: usize = 3;
    let s0 = inp.eq_spot;
    let w = vec![1.0 / D as f64; D];
    let cfg = DbdpConfig {
        basis: FbsdeBasisKind::HermitePolynomial { degree: 2 },
        n_paths: 256,
        seed: 707,
        ..DbdpConfig::default()
    };
    let lower = FbsdePayoffKind::ArithmeticBasketPut {
        strike: 100.0,
        weights: w.clone(),
    };
    let dynkin = NonlinearFbsdeProblem {
        forward_sde: ForwardSdeSpec::gbm_equicorrelated(
            D, s0, inp.r_dom, 0.01, inp.eq_vol, inp.corr,
        ),
        driver: FbsdeDriverSpec::Bergman {
            lending_rate: inp.r_dom,
            borrowing_rate: inp.r_dom + inp.slope.abs() + 2.0 * inp.credit_hazard,
            ref_rate: inp.r_dom,
            smoothing_eps: 0.0,
        },
        terminal_payoff: lower.clone(),
        obstacle: FbsdeObstacleSpec::DoublyReflected {
            lower_payoff: lower.clone(),
            upper_payoff: FbsdePayoffKind::PlusSpread {
                base: Box::new(lower),
                spread: 4.0,
            },
            exercise_mask: None,
            cancel_mask: None,
        },
        maturity: 0.5,
        n_steps: 4,
    };
    let sol = try_solve_dbdp(&dynkin, &cfg).map_err(|e| e.to_string())?;
    let pd = try_certify_fbsde_primal_dual(
        &dynkin,
        &sol,
        &FbsdePrimalDualConfig {
            n_eval_paths: 256,
            antithetic: true,
            seed: 8080,
            payoff_smoothing_eps: 0.0,
        },
    )
    .map_err(|e| e.to_string())?;
    let (s, z) = (&sol.sigma0, &sol.z0);
    let mut g = [0.0_f64; D];
    for i in (0..D).rev() {
        let acc: f64 = (i + 1..D).map(|j| s[j][i] * g[j]).sum();
        g[i] = (z[i] - acc) / s[i][i];
    }
    let delta = g.iter().sum::<f64>() / s0;

    let xva = NonlinearFbsdeProblem {
        forward_sde: ForwardSdeSpec::gbm_equicorrelated(
            D, s0, inp.r_dom, 0.01, inp.eq_vol, inp.corr,
        ),
        driver: FbsdeDriverSpec::EndogenousImXva {
            risk_free_rate: inp.r_dom,
            funding_spread_pos: 0.01 + 0.5 * inp.credit_hazard,
            funding_spread_neg: 0.005,
            counterparty_hazard: inp.credit_hazard,
            counterparty_recovery: 0.4,
            own_hazard: 0.01,
            own_recovery: 0.4,
            collateral_ratio: 0.5,
            collateral_const: 0.0,
            im_confidence: 0.99,
            mpor: 10.0 / 252.0,
            im_funding_spread: 0.015,
            smoothing_eps: 1e-4,
            convention: FbsdeXvaSignConvention::ValuationAdjustment,
        },
        terminal_payoff: FbsdePayoffKind::ArithmeticBasketCall {
            strike: 100.0,
            weights: w,
        },
        obstacle: FbsdeObstacleSpec::Unreflected,
        maturity: 1.0,
        n_steps: 4,
    };
    let sol_x = try_solve_dbdp(&xva, &cfg).map_err(|e| e.to_string())?;
    Ok(NonlinearFbsdeSummary {
        dynkin_y0: sol.y0,
        dynkin_basket_delta: delta,
        xva_call_y0: sol_x.y0,
        dynkin_duality_gap: pd.duality_gap,
        max_stationarity_residual: sol
            .max_stationarity_residual
            .max(sol_x.max_stationarity_residual),
    })
}

fn eval_frontier_desk(
    scenario: ScenarioKind,
    inp: &DeskInputs,
) -> DeskResult<Sprint5FrontierSnapshot> {
    let p1 = eval_pipeline_1(inp)?;
    let p2 = eval_pipeline_2(inp)?;
    let p3 = eval_pipeline_3(inp)?;
    let p4 = eval_pipeline_4(inp)?;
    let p5 = eval_pipeline_5(inp)?;
    let p6 = eval_pipeline_6(inp)?;

    let composite_live_metric = 0.1 * p1.swpn_payer_pv
        + 0.05 * p1.infl_zc_cap_pv
        + 0.25 * p2.autocall_pv
        + p2.fx_cross_ko_pv
        + 0.05 * p3.index_fair_spread_bp
        + 0.1 * p3.systemic_loss
        + 1e-3 * p4.kva
        + p5.mlqmc_basket_call
        + p5.tclp_heston_call
        + p6.dynkin_y0
        + p6.xva_call_y0;

    let snap = Sprint5FrontierSnapshot {
        ref_date: inp.ref_date,
        scenario,
        rates_inflation_sv: p1,
        lsc_fx_triangle: p2,
        credit_systemic: p3,
        dynamic_capital_kva: p4,
        mlqmc_levy: p5,
        nonlinear_fbsde: p6,
        composite_live_metric,
    };
    snap.validate()?;
    Ok(snap)
}

/// Fast, deterministic live-metric evaluator for Workstation Tab `#155`.
pub fn sprint5_frontier_desk_live_metric(market: &MarketSnapshot, credit_bump: f64) -> f64 {
    let fc = finite_clamp;
    let ref_date = match (Date::from_ymd(1975, 1, 1), Date::from_ymd(2140, 1, 1)) {
        (Ok(lo), Ok(hi)) if (lo..=hi).contains(&market.ref_date) => market.ref_date,
        _ => DEFAULT_REF_DATE,
    };
    let ois0 = fc(market.ois_quotes[0], 0.005, 0.18, 0.042);
    let ois1 = fc(market.ois_quotes[1], 0.005, 0.18, 0.045);
    let ois2 = fc(market.ois_quotes[2], 0.005, 0.18, 0.048);
    let fwd0 = fc(market.fwd_quotes[0], 0.005, 0.18, 0.046);
    let r_dom = (0.45 * ois0 + 0.35 * ois1 + 0.20 * ois2).clamp(0.005, 0.18);
    let slope = (ois2 - ois0).clamp(-0.04, 0.04);
    let basis = (fwd0 - ois0).clamp(-0.02, 0.05);
    let r_for = (0.60 * r_dom + 0.35 * slope - 0.25 * basis).clamp(0.003, 0.15);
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
    let corr = (0.35 + 1.2 * (eq_vol - 0.20) + 4.0 * cb.max(0.0)).clamp(0.15, 0.72);
    let inp = DeskInputs {
        ref_date,
        r_dom,
        r_for,
        slope,
        eq_spot,
        eq_vol,
        fx_spot: (1.15 + 0.001 * (eq_spot - 100.0)).clamp(0.6, 2.2),
        fx_vol: (0.12 + 0.15 * (eq_vol - 0.20) + 0.30 * cb.max(0.0)).clamp(0.05, 0.45),
        credit_hazard: (0.018 + cb).clamp(0.003, 0.18),
        infl_rate,
        corr,
    };
    eval_frontier_desk(ScenarioKind::Normal, &inp).map_or(0.0, |s| s.composite_live_metric)
}
