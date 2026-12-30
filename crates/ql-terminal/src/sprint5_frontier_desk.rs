//! Multi-asset stochastic-volatility, local-correlation, systemic-risk, dynamic-capital,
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

use crate::ScenarioKind;
use crate::desk_frame::{CrossAssetDeskInputs, DEFAULT_REF_DATE, DeskBoxFrame, ensure};
use crate::prelude::*;
use std::error::Error;
use std::fmt;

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

/// Pipeline 1: 2F-SV-Cheyette (`qg2f_sv_cms_bermudan`) & SV-JY inflation (`sv_jy_inflation`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RatesInflationSvSummary {
    pub swpn_payer_pv: f64,
    /// 1% relative factor-volatility scale sensitivity.
    pub swpn_vega_1pct: f64,
    pub swpn_parity_err: f64,
    pub cms_spread_caplet_pv: f64,
    pub infl_zc_cap_pv: f64,
    /// PV change for a one basis point increase in the annual CPI quote,
    /// holding the volatility parameters and the discount curve fixed.
    pub infl_cap_ie01: f64,
    pub infl_parity_err: f64,
    pub zciis_swpn_pv: f64,
}

/// Pipeline 2: Multi-asset LSC dispersion/autocall & 3-currency FX triangle local correlation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LscFxTriangleSummary {
    pub autocall_pv: f64,
    /// Change per point of the common equity quote. Initial fixings stay fixed.
    pub autocall_delta: f64,
    /// Parallel shift of the three off-diagonal correlations, each pair counted once.
    pub autocall_corr_cega: f64,
    pub autocall_prob: f64,
    pub dispersion_swap_pv: f64,
    pub dispersion_parity_err: f64,
    /// EUR/USD knock-out PV in USD for 100 EUR.
    pub fx_cross_ko_pv: f64,
    /// Matching vanilla PV in USD for 100 EUR.
    pub fx_cross_vanilla_pv: f64,
    /// ADI vanilla minus Margrabe closed-form error (notional = 100).
    pub fx_margrabe_err: f64,
    /// USD PV change per unit of EUR/JPY with USD/JPY fixed.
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
    /// 1 bp parallel base local-intensity shift sensitivity per unit notional.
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
    /// Partial spot delta of the equity leg with the rebased FX leg held fixed.
    pub mlqmc_eq_delta: f64,
    pub mlqmc_std_err: f64,
    pub mlqmc_bs_abs_err: f64,
    pub tclp_heston_call: f64,
    /// Spot delta at the original ATM strike.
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
    /// Signed difference of out-of-sample estimates on the selected time grid.
    pub dynkin_duality_gap: f64,
    pub max_stationarity_residual: f64,
}

/// Validated snapshot of the multi-asset hybrid, systemic-risk, and dynamic-capital desk.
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
    /// Score at evaluation. The method recomputes it after edits to the public components.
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
            self.composite_live_metric(),
        ];
        ensure(vals.iter().all(|v| v.is_finite()), "non-finite desk metric")?;
        ensure(
            p1.swpn_payer_pv >= 0.0
                && p1.cms_spread_caplet_pv >= 0.0
                && p1.infl_zc_cap_pv >= 0.0
                && p1.zciis_swpn_pv >= 0.0,
            "negative rates or inflation option price",
        )?;
        ensure(
            p1.swpn_parity_err.abs() < 1e-6 && p1.infl_parity_err.abs() < 1e-6,
            "rates/inflation put-call parity violated",
        )?;
        ensure(
            p2.autocall_pv >= 0.0 && (0.0..=1.0).contains(&p2.autocall_prob),
            "invalid LSC autocall price or probability",
        )?;
        ensure(
            (0.0..1e-10).contains(&p2.dispersion_parity_err)
                && (0.0..1e-10).contains(&p2.fx_cosine_law_err)
                && (-1.0..=1.0).contains(&p2.fx_local_corr_atm),
            "LSC dispersion parity or FX triangle cosine law violated",
        )?;
        ensure(
            0.0 <= p2.fx_cross_ko_pv
                && 0.0 <= p2.fx_cross_vanilla_pv
                && p2.fx_cross_ko_pv <= p2.fx_cross_vanilla_pv + 1e-4
                && p2.fx_margrabe_err.abs() < 0.5,
            "FX triangle knock-out/vanilla bound or Margrabe parity violated",
        )?;
        ensure(
            (0.0..1e-10).contains(&p3.fp_mass_error)
                && (0.0..1e-9).contains(&p3.flow_residual)
                && p3.index_fair_spread_bp >= 0.0
                && p3.mezz_fair_spread_bp >= 0.0
                && (0.0..=SYSTEMIC_BUFFERS.len() as f64).contains(&p3.default_count)
                && p3.default_count.fract() == 0.0
                && p3.fire_sale_loss >= 0.0
                && p3.systemic_loss + 1e-9 >= p3.fire_sale_loss
                && (100.0 * p3.equity_upfront).is_finite()
                && p3.multiplicity_gap >= 0.0,
            "Markov FP mass, default count, or systemic clearing conservation violated",
        )?;
        ensure(
            p4.ead_t0 >= 0.0 && p4.sa_cva_capital_t0 >= 0.0 && p4.cva >= 0.0 && p4.kva >= 0.0,
            "negative exposure at default, SA-CVA capital, CVA or KVA",
        )?;
        ensure(
            p4.euler_kva_residual >= 0.0 && p4.euler_kva_residual <= 1e-9 * (1.0 + p4.kva.abs()),
            "dynamic KVA Euler allocation conservation violated",
        )?;
        ensure(
            p5.mlqmc_std_err >= 0.0
                && p5.mlqmc_bs_abs_err >= 0.0
                && p5.tclp_heston_call >= 0.0
                && p5.sato_nig_put >= 0.0
                && (0.0..1e-8).contains(&p5.cos_parity_err),
            "invalid MLQMC error, TCLP/Sato option price or COS parity residual",
        )?;
        ensure(
            (0.0..1e-6).contains(&p6.max_stationarity_residual),
            "nonlinear FBSDE DBDP stationarity residual exceeded tolerance",
        )?;
        Ok(())
    }

    /// Composite scenario-sensitive live metric surfaced on Workstation Tab `#155`.
    #[inline]
    pub fn composite_live_metric(&self) -> f64 {
        0.1 * self.rates_inflation_sv.swpn_payer_pv
            + 0.05 * self.rates_inflation_sv.infl_zc_cap_pv
            + 0.25 * self.lsc_fx_triangle.autocall_pv
            + self.lsc_fx_triangle.fx_cross_ko_pv
            + 0.05 * self.credit_systemic.index_fair_spread_bp
            + 0.1 * self.credit_systemic.systemic_loss
            + 1e-3 * self.dynamic_capital_kva.kva
            + self.mlqmc_levy.mlqmc_basket_call
            + self.mlqmc_levy.tclp_heston_call
            + self.nonlinear_fbsde.dynkin_y0
            + self.nonlinear_fbsde.xva_call_y0
    }

    /// Render a deterministic, box-aligned, strictly plain-ASCII institutional desk frame.
    pub fn render_frame(&self) -> DeskResult<String> {
        self.validate()?;
        let mut frame = DeskBoxFrame::with_capacity(2400);
        macro_rules! r { ($f:literal $(; $a:expr)* $(;)?) => { frame.put(format_args!($f $(, $a)*)); }; }
        let (y, m, d) = self.ref_date.ymd();
        let p1 = self.rates_inflation_sv;
        let p2 = self.lsc_fx_triangle;
        let p3 = self.credit_systemic;
        let p4 = self.dynamic_capital_kva;
        let p5 = self.mlqmc_levy;
        let p6 = self.nonlinear_fbsde;

        frame.sep('=');
        r!("FRONTIER DESK: 2F-SV / SV-JY / LSC-FX-TRI / BSLP-SYS / DYN-KVA / MLQMC-FBSDE | {:04}-{:02}-{:02}"; y; m; d);
        frame.metric(self.scenario, 155, self.composite_live_metric());
        frame.sep('=');
        r!("[1] 2F-SV-CHEYETTE (RICCATI-LEWIS) & SV-JY INFLATION (CF4 RICCATI-COS)");
        r!("  2F-SV & SV-JY   | Swp2x10:{:>6.2} Vega1%rel:{:>5.2} CMS:{:>5.2} | ZcCap:{:>6.1} ZciisSwp:{:>6.1}";
            p1.swpn_payer_pv; p1.swpn_vega_1pct; p1.cms_spread_caplet_pv; p1.infl_zc_cap_pv; p1.zciis_swpn_pv);
        frame.sep('-');
        r!(
            "[2] MULTI-ASSET LSC AUTOCALL/DISPERSION (SIMD-AAD) & 3-CCY FX TRIANGLE LOCAL CORR (ADI)"
        );
        r!("  LSC & FX Tri    | Auto:{:>6.2} Pr:{:>5.1}% Disp:{:>+6.2} | FxKO:{:>5.2} Rho:{:>5.3} Err:{:>7.1e}";
            p2.autocall_pv; p2.autocall_prob * 100.0; p2.dispersion_swap_pv; p2.fx_cross_ko_pv; p2.fx_local_corr_atm; p2.fx_cosine_law_err);
        frame.sep('-');
        r!("[3] 2D MARKOVIAN BSLP CDO SMILE & SYSTEMIC INTERBANK CLEARING / FIRE-SALE CONTAGION");
        r!("  BSLP & Systemic | Idx:{:>5.1}bp EqUpf:{:>5.1}% Mz:{:>5.1}bp | SysL:{:>6.1} FS:{:>5.1} Def:{:>2.0}";
            p3.index_fair_spread_bp; p3.equity_upfront * 100.0; p3.mezz_fair_spread_bp; p3.systemic_loss; p3.fire_sale_loss; p3.default_count);
        frame.sep('-');
        r!("[4] DYNAMIC CRE52 SA-CCR / MAR50 SA-CVA / ENDGAME OUTPUT FLOOR & FUNGIBLE-RESERVE KVA");
        r!("  Dynamic KVA     | KVA:{:>8.1} CVA:{:>8.1} XVA:{:>8.1} | EAD:{:>8.0} Euler:{:>7.1e}";
            p4.kva; p4.cva; p4.total_xva; p4.ead_t0; p4.euler_kva_residual);
        frame.sep('-');
        r!("[5] HIERARCHICAL MLQMC (SIMD-AAD) & TIME-CHANGED LEVY / SATO CERTIFIED COS");
        r!("  MLQMC & TCLP    | Bkt:{:>6.3} Del:{:>5.3} SE:{:>5.3} | Hest:{:>6.3} Sato:{:>6.3} Par:{:>7.1e}";
            p5.mlqmc_basket_call; p5.mlqmc_eq_delta; p5.mlqmc_std_err; p5.tclp_heston_call; p5.sato_nig_put; p5.cos_parity_err);
        frame.sep('-');
        r!("[6] HIGH-DIMENSIONAL COUPLED NONLINEAR & DOUBLY-REFLECTED FBSDE (DBDP + PRIMAL-DUAL)");
        r!("  Nonlinear FBSDE | DynkinY0:{:>6.3} Del:{:>+6.3} XvaCall:{:>6.3} | EstGap:{:>+6.3} Res:{:>7.1e}";
            p6.dynkin_y0; p6.dynkin_basket_delta; p6.xva_call_y0; p6.dynkin_duality_gap; p6.max_stationarity_residual);
        frame.sep('=');
        frame.finish()
    }
}

/// Standalone institutional desk orchestrating the six hybrid-SV, local-correlation,
/// systemic-clearing, dynamic-KVA, MLQMC/Lévy, and nonlinear-FBSDE pipelines.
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

    pub fn with_ref_date(mut self, ref_date: Date) -> Self {
        self.ref_date = ref_date;
        self
    }

    pub fn scenario(&self) -> ScenarioKind {
        self.scenario
    }

    pub fn set_scenario(&mut self, scenario: ScenarioKind) {
        self.scenario = scenario;
    }

    pub fn evaluate(&self) -> DeskResult<Sprint5FrontierSnapshot> {
        let inp = CrossAssetDeskInputs::from_scenario(self.ref_date, self.scenario, false);
        eval_frontier_desk(self.scenario, &inp)
    }

    /// Evaluate an explicit live [`MarketSnapshot`] and parallel credit bump through all six
    /// desk pipelines. The demo bounds finite quotes to its model ranges and
    /// retains the explicit reference date.
    pub fn evaluate_market(
        &self,
        market: &MarketSnapshot,
        credit_bump: f64,
    ) -> DeskResult<Sprint5FrontierSnapshot> {
        crate::frtb_quote_common::validate_market(market)?;
        ensure(credit_bump.is_finite(), "non-finite credit bump")?;
        eval_frontier_market(self.scenario, market, credit_bump, false)
    }

    pub fn render_frame(&self) -> DeskResult<String> {
        self.evaluate()?.render_frame()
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

fn build_qg_model<T: Real>(inp: &CrossAssetDeskInputs, vol_scale: T) -> Qg2fSvModel<T> {
    let c = T::from_f64;
    let s1 = 0.0060 * (0.75 + 1.25 * inp.eq_vol);
    let s2 = 0.0045 * (0.75 + 1.25 * inp.eq_vol);
    let rho_12 = (-0.30 - 0.50 * (inp.corr - 0.35)).clamp(-0.85, 0.85);
    Qg2fSvModel::new_constant(
        c(0.03),
        c(0.50),
        vol_scale * c(s1),
        vol_scale * c(s2),
        c(2.0),
        T::zero(),
        T::zero(),
        c(2.0),
        c(0.90),
        c(0.30 + 0.50 * inp.corr),
        c(rho_12),
        c(-0.30),
        c(-0.20),
        15.0,
    )
}

fn eval_pipeline_1(inp: &CrossAssetDeskInputs) -> DeskResult<RatesInflationSvSummary> {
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
    let expiry = 2.0;
    let swap_10y: Vec<f64> = (0..=10).map(|k| expiry + k as f64).collect();
    let m = build_qg_model(inp, 1.0_f64);
    let proj =
        project_qg2f_sv_swaption(&m, &ois, &fwd, expiry, &swap_10y).map_err(|e| e.to_string())?;
    let strike = proj.forward_swap_rate + 0.0025;

    let (payer, swpn_vega_1pct, swpn_parity_err, cms_spread_caplet_pv) = if inp.fast_mode {
        let (_, payer_px) = price_qg2f_sv_european_swaption_strip(
            &m,
            &ois,
            &fwd,
            NOTIONAL,
            expiry,
            &swap_10y,
            &[strike],
            true,
        )
        .map_err(|e| e.to_string())?;
        (payer_px[0], 0.0, 0.0, 0.0)
    } else {
        let swap_2y: Vec<f64> = (0..=2).map(|k| expiry + k as f64).collect();
        let m_d = build_qg_model(inp, Dual::<1>::variable(1.0, 0));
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
            &m, &ois, &fwd, NOTIONAL, expiry, expiry, 1.0, &swap_10y, &swap_2y, 1.0, 1.0, 0.0,
            atm_cms, true,
        )
        .map_err(|e| e.to_string())?;
        (payer, payer_d[0].d[0] * 0.01, parity, cms.caplet_pv)
    };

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
    let fwd_ratio = (1.0 + inp.infl_rate).powf(t_m);
    let k_cap = 1.02_f64.powf(t_m);
    let (cap_pv, ie01, infl_parity, zciis_swpn_pv) = if inp.fast_mode {
        let cap = jy
            .price_zc_cpi_option(NOTIONAL, df5, t_m, t_m, fwd_ratio, k_cap, true, cfg)
            .map_err(|e| e.to_string())?;
        (cap.npv, 0.0, 0.0, 0.0)
    } else {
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
        let ie01 = cap_d.npv.d[0] * t_m * fwd_ratio / (1.0 + inp.infl_rate) * 1e-4;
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
        (cap_pv, ie01, infl_parity, zciis.npv)
    };

    Ok(RatesInflationSvSummary {
        swpn_payer_pv: payer,
        swpn_vega_1pct,
        swpn_parity_err,
        cms_spread_caplet_pv,
        infl_zc_cap_pv: cap_pv,
        infl_cap_ie01: ie01,
        infl_parity_err: infl_parity,
        zciis_swpn_pv,
    })
}

fn eval_pipeline_2(inp: &CrossAssetDeskInputs) -> DeskResult<LscFxTriangleSummary> {
    const FX_NOTIONAL: f64 = 100.0;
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
    let (autocall_pv, autocall_delta, autocall_corr_cega, autocall_prob, swap, disp_parity_err) =
        if inp.fast_mode {
            let (pv, _, _) = try_price_lsc_exotic_primal_simd(&model, &autocall, &mc_ac)
                .map_err(|e| e.to_string())?;
            (pv, 0.0, 0.0, 0.0, 0.0, 0.0)
        } else {
            let ac = try_price_lsc_exotic_simd_aad(&model, &autocall, &mc_ac)
                .map_err(|e| e.to_string())?;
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
            (
                ac.price,
                ac.greeks
                    .spot_deltas
                    .iter()
                    .zip(fixings)
                    .map(|(delta, fixing)| delta * (fixing / 100.0))
                    .sum(),
                corr_cega,
                ac.diagnostics.autocall_probability.unwrap_or(f64::NAN),
                swap,
                (call - put - swap).abs(),
            )
        };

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
            notional: FX_NOTIONAL,
        },
        &adi_cfg,
    )
    .map_err(|e| e.to_string())?;
    // Both paths check the knock-out against a vanilla in the same currency.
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
        autocall_pv,
        autocall_delta,
        autocall_corr_cega,
        autocall_prob,
        dispersion_swap_pv: swap,
        dispersion_parity_err: disp_parity_err,
        fx_cross_ko_pv: ko.price,
        fx_cross_vanilla_pv: FX_NOTIONAL * van.price,
        fx_margrabe_err: FX_NOTIONAL * (van.price - margrabe / spot_y),
        fx_ko_delta_x: ko.delta_x,
        fx_local_corr_atm: cal.local_corr(0.5 * expiry, 0.0),
        fx_cosine_law_err: cosine_law_err,
    })
}

fn build_markov_model<T: Real>(
    inp: &CrossAssetDeskInputs,
    pool: usize,
    maturity: f64,
    bump: T,
) -> MarkovLossSmileModel<T> {
    let c = T::from_f64;
    let contagion = 1.5 * inp.corr;
    let rates = |h: f64| -> Vec<T> {
        (0..pool)
            .map(|n| (c(h) + bump) * c(1.0 + contagion * n as f64 / pool as f64))
            .collect()
    };
    MarkovLossSmileModel {
        pool_size: pool,
        spread_factor: SpreadFactorParams {
            mean_reversion: c(0.5),
            volatility: c(0.10 + 0.30 * inp.corr),
            default_jump: c(0.10 * inp.corr),
            initial_factor: T::zero(),
            link: SpreadFactorLink::Exponential,
        },
        downturn_lgd: DownturnLgdSpec {
            r_min: c(0.25),
            r_max: c(0.45),
            alpha_r: c(0.5),
            beta_n: c(4.0),
        },
        slices: vec![
            LocalIntensitySlice {
                maturity: 1.0,
                rates_by_default_count: rates(inp.credit_hazard),
            },
            LocalIntensitySlice {
                maturity,
                rates_by_default_count: rates(inp.credit_hazard * 1.15),
            },
        ],
    }
}

fn build_markov_discount<T: Real>(
    inp: &CrossAssetDeskInputs,
    maturity: f64,
) -> MarkovDiscountCurve<T> {
    MarkovDiscountCurve::PiecewiseZero {
        pillar_times: vec![0.25, maturity],
        zero_rates: vec![T::from_f64(inp.r_dom), T::from_f64(inp.r_dom + inp.slope)],
    }
}

const SYSTEMIC_BUFFERS: [f64; 5] = [10.0, 30.0, 42.0, 25.0, 140.0];

fn build_systemic_spec<T: Real>(
    inp: &CrossAssetDeskInputs,
    buffer_shift: T,
) -> SystemicClearingSpec<T> {
    let c = T::from_f64;
    let row = |vals: &[f64]| vals.iter().copied().map(c).collect::<Vec<T>>();
    let eq_px = (10.0 * inp.eq_spot / 100.0).max(0.5);
    let bond_px =
        10.0 * (-5.0 * 0.6 * (inp.credit_hazard - 0.018) - 4.0 * (inp.r_dom - 0.042)).exp();
    let drain = (1.0 - 3.0 * (inp.credit_hazard - 0.018) - 0.5 * (inp.eq_vol - 0.20)).max(0.25);
    let impact = (0.025 * (1.0 + inp.corr) / 1.35).max(1e-4);
    let ccp_scale = (inp.eq_vol / 0.20).max(0.2);
    SystemicClearingSpec {
        liquid_buffers: SYSTEMIC_BUFFERS
            .iter()
            .map(|e| c(e * drain) + buffer_shift)
            .collect(),
        illiquid_holdings: [[2.0, 1.5], [3.0, 2.0], [2.5, 2.0], [1.5, 1.0], [2.0, 1.0]]
            .iter()
            .map(|r| row(r))
            .collect(),
        initial_prices: vec![c(eq_px), c(bond_px)],
        interbank_liabilities: [
            [0.0, 25.0, 20.0, 15.0, 10.0],
            [5.0, 0.0, 30.0, 10.0, 15.0],
            [0.0, 15.0, 0.0, 40.0, 20.0],
            [0.0, 10.0, 50.0, 0.0, 15.0],
            [0.0, 20.0, 35.0, 55.0, 0.0],
        ]
        .iter()
        .map(|r| row(r))
        .collect(),
        external_liabilities: row(&[50.0, 40.0, 25.0, 20.0, 10.0]),
        liquid_recovery_alpha: row(&[0.80, 0.90, 0.85, 0.88, 0.95]),
        illiquid_recovery_beta: row(&[0.75, 0.85, 0.80, 0.82, 0.90]),
        liquidation_weights: [[1.0, 1.0], [0.9, 0.8], [1.0, 0.85], [0.95, 1.0], [1.0, 1.0]]
            .iter()
            .map(|r| row(r))
            .collect(),
        leverage_caps: vec![None, None, Some(c(1.60)), Some(c(1.30)), Some(c(10.0))],
        interbank_risk_weight: T::one(),
        impact_model: PriceImpactModel::Exponential,
        impact_gamma: vec![c(impact), c(impact * 1.2)],
        linear_price_floor_fraction: T::zero(),
        ccp_waterfall: Some(CcpWaterfallSpec {
            member_default_loss: [85.0, 20.0, 15.0, 15.0, 10.0]
                .iter()
                .map(|v| c(v * ccp_scale))
                .collect(),
            initial_margin: row(&[25.0, 15.0, 12.0, 12.0, 10.0]),
            default_fund: row(&[12.0, 6.0, 5.0, 5.0, 4.0]),
            vmgh_eligible_gains: row(&[5.0, 4.0, 3.0, 2.0, 2.0]),
            vmgh_haircut_cap: c(0.75),
            skin_in_the_game: c(8.0),
            assessment_caps: row(&[30.0, 20.0, 20.0, 20.0, 20.0]),
            vmgh_placement: VmghPlacement::AfterDefaulterIm,
        }),
    }
}

fn eval_pipeline_3(inp: &CrossAssetDeskInputs) -> DeskResult<CreditSystemicSummary> {
    const POOL: usize = 50;
    const MATURITY: f64 = 3.0;
    fn index<T: Real>(pay: Vec<f64>, acc: Vec<f64>) -> MarkovIndexCdsSpec<T> {
        MarkovIndexCdsSpec {
            side: ProtectionSide::Buyer,
            notional: T::one(),
            start_time: 0.0,
            payment_times: pay,
            accrual_fractions: acc,
            running_spread: T::from_f64(0.01),
            settles_accrual: true,
        }
    }

    let cfg = MarkovLossSolverConfig {
        x_grid_points: 9,
        time_steps_per_year: 12,
        ..Default::default()
    };
    let n_q = (MATURITY * 4.0).round() as usize;
    let pay: Vec<f64> = (1..=n_q).map(|k| 0.25 * k as f64).collect();
    let acc = vec![0.25; n_q];
    let model = build_markov_model(inp, POOL, MATURITY, 0.0_f64);
    let discount = build_markov_discount::<f64>(inp, MATURITY);

    let (index_fair_spread_bp, equity_upfront, mezz_fair_spread_bp, index_cs01, fp_mass_error) =
        if inp.fast_mode {
            let idx = price_markov_index_cds(&model, &index(pay, acc), &discount, &cfg)
                .map_err(|e| e.to_string())?;
            (idx.fair_spread * 1e4, 0.0, 0.0, 0.0, 0.0)
        } else {
            let model_d = build_markov_model(inp, POOL, MATURITY, Dual::<1>::variable(0.0, 0));
            let discount_d = build_markov_discount::<Dual<1>>(inp, MATURITY);
            let index_spec_d = index(pay.clone(), acc.clone());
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
            let idx_d = price_markov_index_cds(&model_d, &index_spec_d, &discount_d, &cfg)
                .map_err(|e| e.to_string())?;
            let eq = price_markov_cdo_tranche(&model, &tranche(0.0, 0.07, 0.05), &discount, &cfg)
                .map_err(|e| e.to_string())?;
            let mezz = price_markov_cdo_tranche(&model, &tranche(0.07, 0.15, 0.0), &discount, &cfg)
                .map_err(|e| e.to_string())?;
            let snap = solve_markov_loss_distribution(&model, MATURITY, &cfg)
                .map_err(|e| e.to_string())?;
            (
                idx_d.fair_spread.val * 1e4,
                eq.fair_upfront_fraction,
                mezz.fair_running_spread * 1e4,
                idx_d.npv.d[0] * 1e-4,
                (snap.total_mass - 1.0).abs(),
            )
        };

    let sys_cfg = SystemicClearingConfig::default();
    let spec = build_systemic_spec(inp, 0.0_f64);
    let (eq_sys, dloss_dbuffer, multiplicity_gap) = if inp.fast_mode {
        let eq_sys = try_solve_systemic_clearing_branch(
            &spec,
            ClearingEquilibriumBranch::Greatest,
            &sys_cfg,
        )
        .map_err(|e| e.to_string())?;
        (eq_sys, 0.0, 0.0)
    } else {
        let rep =
            try_solve_systemic_clearing_firesale(&spec, &sys_cfg).map_err(|e| e.to_string())?;
        let spec_d = build_systemic_spec(inp, Dual::<1>::variable(0.0, 0));
        let dloss = match try_solve_systemic_clearing_branch(
            &spec_d,
            ClearingEquilibriumBranch::Greatest,
            &sys_cfg,
        ) {
            Ok(eq_d) => eq_d.total_systemic_loss.d[0],
            Err(SystemicClearingError::DegenerateRegimeBoundary { .. }) => {
                let h = 1e-3;
                let loss = |shift| {
                    try_solve_systemic_clearing_branch(
                        &build_systemic_spec(inp, shift),
                        ClearingEquilibriumBranch::Greatest,
                        &sys_cfg,
                    )
                    .map(|s| s.total_systemic_loss)
                    .map_err(|e| e.to_string())
                };
                (loss(h)? - loss(-h)?) / (2.0 * h)
            }
            Err(e) => return Err(e.to_string().into()),
        };
        (rep.greatest, dloss, rep.multiplicity_gap_l1.abs())
    };

    Ok(CreditSystemicSummary {
        index_fair_spread_bp,
        equity_upfront,
        mezz_fair_spread_bp,
        index_cs01,
        fp_mass_error,
        systemic_loss: eq_sys.total_systemic_loss,
        fire_sale_loss: eq_sys.fire_sale_mtm_loss,
        default_count: eq_sys
            .regimes
            .iter()
            .filter(|r| **r == NodeRegime::Defaulting)
            .count() as f64,
        dloss_dbuffer,
        multiplicity_gap,
        flow_residual: eq_sys.flow_of_funds_residual.abs(),
    })
}

fn eval_pipeline_4(inp: &CrossAssetDeskInputs) -> DeskResult<DynamicCapitalKvaSummary> {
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
    let opt = DynamicCapitalKvaOptions::new(cap)
        .with_euler_allocation(!inp.fast_mode)
        .with_record_t0_snapshot(!inp.fast_mode);
    let v = try_evaluate_dynamic_capital_kva(
        &cfg,
        &market,
        &CgXvaMarketExtensions::default(),
        &opt,
        &trades,
        &times,
    )
    .map_err(|e| e.to_string())?;
    let (ead_t0, sa_cva_capital_t0, euler_kva_residual) = if inp.fast_mode {
        (0.0, 0.0, 0.0)
    } else {
        let snap = v.t0_snapshot.as_ref().ok_or("missing t0 snapshot")?;
        let sum_kva: f64 = v.trade_allocations.iter().map(|a| a.kva).sum();
        (
            snap.sa_ccr.ead,
            snap.sa_cva_capital,
            (sum_kva - v.kva).abs(),
        )
    };
    Ok(DynamicCapitalKvaSummary {
        kva: v.kva,
        cva: v.cva,
        total_xva: v.total_xva,
        ead_t0,
        sa_cva_capital_t0,
        euler_kva_residual,
    })
}

fn eval_pipeline_5(inp: &CrossAssetDeskInputs) -> DeskResult<MlqmcLevySummary> {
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
    let (mlqmc_basket_call, mlqmc_eq_delta, mlqmc_std_err, mlqmc_bs_abs_err) = if inp.fast_mode {
        let price =
            try_price_gbm_mlqmc_real(&basket, &MlqmcPayoff::BasketCall { strike: 100.0 }, &alloc)
                .map_err(|e| e.to_string())?;
        (price, 0.0, 0.0, 0.0)
    } else {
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
            rate: basket.rate,
            maturity: basket.maturity,
            base_steps: basket.base_steps,
            scheme: basket.scheme,
            local_vol: basket.local_vol,
            pre_integrate: basket.pre_integrate,
        };
        let k_eq = inp.eq_spot;
        let mlqmc_call =
            try_price_gbm_mlqmc_real(&single, &MlqmcPayoff::EuropeanCall { strike: k_eq }, &alloc)
                .map_err(|e| e.to_string())?;
        let bs_call = black_scholes_price(inp.eq_spot, k_eq, inp.eq_vol, t, inp.r_dom, q_eq, true);
        (
            rep.price,
            rep.deltas[0],
            rep.standard_error,
            (mlqmc_call - bs_call).abs(),
        )
    };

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

    let (tclp_heston_delta, sato_nig_put, cos_parity_err) = if inp.fast_mode {
        (0.0, 0.0, 0.0)
    } else {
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
        (h_call_d.prices[0].d[0], s_put.prices[0], parity)
    };

    Ok(MlqmcLevySummary {
        mlqmc_basket_call,
        mlqmc_eq_delta,
        mlqmc_std_err,
        mlqmc_bs_abs_err,
        tclp_heston_call: h_call.prices[1],
        tclp_heston_delta,
        sato_nig_put,
        cos_parity_err,
    })
}

fn eval_pipeline_6(inp: &CrossAssetDeskInputs) -> DeskResult<NonlinearFbsdeSummary> {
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
            smoothing_eps: 1e-4,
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
    let (delta, dynkin_duality_gap) = if inp.fast_mode {
        (0.0, 0.0)
    } else {
        let pd = try_evaluate_fbsde_primal_dual(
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
        let lo0 = (100.0 - s0).max(0.0);
        let hi0 = lo0 + 4.0;
        let delta = if sol.continuation_y0 <= lo0 || sol.continuation_y0 >= hi0 {
            if s0 < 100.0 {
                -1.0
            } else if s0 > 100.0 {
                0.0
            } else {
                -0.5
            }
        } else {
            let (s, z) = (&sol.sigma0, &sol.z0);
            let mut g = [0.0_f64; D];
            for i in (0..D).rev() {
                let acc: f64 = (i + 1..D).map(|j| s[j][i] * g[j]).sum();
                g[i] = (z[i] - acc) / s[i][i];
            }
            g.iter().sum::<f64>() / s0
        };
        (delta, pd.duality_gap)
    };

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
        dynkin_duality_gap,
        max_stationarity_residual: sol
            .max_stationarity_residual
            .max(sol_x.max_stationarity_residual),
    })
}

fn eval_frontier_desk(
    scenario: ScenarioKind,
    inp: &CrossAssetDeskInputs,
) -> DeskResult<Sprint5FrontierSnapshot> {
    let p1 = eval_pipeline_1(inp)?;
    let p2 = eval_pipeline_2(inp)?;
    let p3 = eval_pipeline_3(inp)?;
    let p4 = eval_pipeline_4(inp)?;
    let p5 = eval_pipeline_5(inp)?;
    let p6 = eval_pipeline_6(inp)?;

    let mut snap = Sprint5FrontierSnapshot {
        ref_date: inp.ref_date,
        scenario,
        rates_inflation_sv: p1,
        lsc_fx_triangle: p2,
        credit_systemic: p3,
        dynamic_capital_kva: p4,
        mlqmc_levy: p5,
        nonlinear_fbsde: p6,
        composite_live_metric: 0.,
    };
    snap.composite_live_metric = snap.composite_live_metric();
    snap.validate()?;
    Ok(snap)
}

fn eval_frontier_market(
    scenario: ScenarioKind,
    market: &MarketSnapshot,
    credit_bump: f64,
    fast_mode: bool,
) -> DeskResult<Sprint5FrontierSnapshot> {
    let inp = CrossAssetDeskInputs::from_live_market(
        market,
        credit_bump,
        [0.042, 0.045, 0.048, 0.046],
        true,
        fast_mode,
    );
    eval_frontier_desk(scenario, &inp)
}

/// Fast, deterministic live-metric evaluator for Workstation Tab `#155`.
/// Uses bounded demo inputs and skips diagnostics outside the composite.
/// A pricing or validation failure returns NaN for an unavailable mark.
pub fn sprint5_frontier_desk_live_metric(market: &MarketSnapshot, credit_bump: f64) -> f64 {
    eval_frontier_market(ScenarioKind::Normal, market, credit_bump, true)
        .map_or(f64::NAN, |s| s.composite_live_metric)
}
