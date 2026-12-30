//! Cross-Asset JY/CIR++ CAM, KLS-SABR Carr-Madan, Regression/Delta-Gamma DIM,
//! Stochastic-Credit WWR XVA, Credit Migration, Historical/Par-Stress & Structured Desk.
//!
//! Synthesizes all five institutional pipelines into a deterministic, fast,
//! headless-printable workstation ([`CrossAssetDimTarfDesk`] / [`CrossAssetDimTarfSnapshot`]):
//! 1. Jarrow-Yildirim 2F inflation (`InfJyComponent`), shifted CIR++ credit (`CrCirppComponent`),
//!    and projected cross-asset covariance (`ProjectedCrossAssetModel`).
//! 2. KLS shifted-SABR PDE density (`KlsSabrPdeDensity`) and Carr-Madan arbitrage-free surface
//!    validation (`CarrMadanSurface`).
//! 3. Regression DIM (`RegressionDimCalculator`) vs Delta-Gamma VaR DIM
//!    (`DynamicDeltaVarDimCalculator`) MVA, stochastic-credit WWR XVA
//!    (`DynamicCreditXvaCalculator`), and multi-rating credit migration (`CreditMigrationCalculator`).
//! 4. EWMA historical scenarios (`HistoricalScenarioGenerator`) and par-to-zero stress conversion
//!    (`ParStressScenarioConverter`: exact re-bootstrap vs linearized Jacobian P&L).
//! 5. Live structured quotes: [`DatedCommodityApo`] + [`DatedCommoditySwaption`] Jamshidian,
//!    [`DatedAccumulator`] + [`DatedTarf`] 2D Markov grid, [`DatedIndexCdsOption`] FEP +
//!    [`decompose_credit_index_sensitivities`], and [`DatedAverageOis`] + [`DatedFixedBmaSwap`].

use crate::desk_frame::{DEFAULT_REF_DATE, DeskBoxFrame, ensure};
use crate::prelude::*;
use crate::{ScenarioKind, finite_clamp};
use std::error::Error;
use std::fmt;
use std::sync::Arc;

const FUNDING_LEND_SPREAD: f64 = 0.0030;

/// Error type for [`CrossAssetDimTarfDesk`] and [`CrossAssetDimTarfSnapshot`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CrossAssetDimTarfError(pub String);

impl CrossAssetDimTarfError {
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
    pub fn message(&self) -> &str {
        &self.0
    }
}
impl fmt::Display for CrossAssetDimTarfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl Error for CrossAssetDimTarfError {}
impl From<String> for CrossAssetDimTarfError {
    fn from(v: String) -> Self {
        Self(v)
    }
}
impl From<&'static str> for CrossAssetDimTarfError {
    fn from(v: &'static str) -> Self {
        Self(v.to_owned())
    }
}

macro_rules! impl_from_err {
    ($($ty:ty);* $(;)?) => {
        $(impl From<$ty> for CrossAssetDimTarfError {
            fn from(e: $ty) -> Self { Self(e.to_string()) }
        })*
    };
}
impl_from_err!(
    CrossAssetError; KlsSabrError; CarrMadanError; DimDynamicCreditError; ScenarioStressError;
    MultiCurvePortfolioError; ParSensitivityError; CommodityOptionError; AccumulatorTarfError;
    DatedEquityMarketError; IndexCdsError; AverageOisBmaError; ql_credit::CreditError; TimeError; VolError;
);

fn peak(xs: &[f64]) -> f64 {
    xs.iter().copied().fold(0.0, f64::max)
}
macro_rules! all_ok { ($($c:expr);+ $(;)?) => { true $(&& ($c))+ }; }
macro_rules! all_fin { ($($x:expr);+ $(;)?) => { true $(&& $x.is_finite())+ }; }
macro_rules! all_nn { ($($x:expr);+ $(;)?) => { true $(&& $x.is_finite() && $x >= 0.0)+ }; }

/// Summary of Jarrow-Yildirim 2F inflation, shifted CIR++ credit, and projected CAM checks.
#[derive(Clone, Debug, PartialEq)]
pub struct JyCirppCamSummary {
    pub zciis_fair_rate_2y: f64,
    pub zciis_caplet_2y: f64,
    pub yoy_convexity_exponent_1y2y: f64,
    pub yoy_forward_ratio_1y2y: f64,
    pub yoy_caplet_1y2y: f64,
    pub jy_step_cov_trace: f64,
    pub cirpp_cds: CirppCdsValuation<f64>,
    pub cirpp_cds_option_payer_fep: f64,
    pub cirpp_cds_option_payer_ko: f64,
    pub cirpp_cds_implied_vol: f64,
    pub cirpp_feller_satisfied: bool,
    pub cirpp_survival_fit_error: f64,
    pub full_cam_state_dim: usize,
    pub projected_cam_state_dim: usize,
    pub projected_step_cov_trace: f64,
    pub projection_cov_max_diff: f64,
}

/// Summary of KLS shifted-SABR 1D PDE density and multi-expiry Carr-Madan surface validation.
#[derive(Clone, Debug, PartialEq)]
pub struct KlsSabrSurfaceSummary {
    pub shift: f64,
    pub forward_1y: f64,
    pub numerical_forward_1y: f64,
    pub total_probability_1y: f64,
    pub martingale_error_1y: f64,
    pub boundary_prob_left_1y: f64,
    pub boundary_prob_right_1y: f64,
    pub atm_shifted_black_vol_1y: f64,
    pub atm_bachelier_vol_1y: f64,
    /// Shifted Black volatility at F − 25 bp minus that at F + 25 bp.
    pub skew_25bp_1y: f64,
    pub atm_density_1y: f64,
    pub expiries: Vec<f64>,
    pub num_strikes: usize,
    pub surface_arbitrage_free: bool,
    pub has_calendar_arbitrage: bool,
    pub arbitrage_summary: String,
}

/// Summary of Regression vs Delta-Gamma VaR DIM MVA, stochastic-credit WWR XVA, and credit migration.
#[derive(Clone, Debug, PartialEq)]
pub struct DimWwrCreditMigrationSummary {
    pub exposure_times: Vec<f64>,
    pub regression_dim: RegressionDimReport<f64>,
    pub delta_gamma_dim: DeltaVarDimReport<f64>,
    pub regression_mva: f64,
    pub delta_gamma_mva: f64,
    pub dim_adjusted_peak_epe: f64,
    pub unadjusted_peak_epe: f64,
    pub wwr_xva: DynamicCreditXvaReport<f64>,
    pub credit_migration: CreditMigrationReport,
}

/// Summary of EWMA historical simulation and par-to-zero stress scenario conversion.
#[derive(Clone, Debug, PartialEq)]
pub struct HistoricalParStressSummary {
    pub historical_report: HistoricalSimulationReport,
    pub par_stress_scenario_name: String,
    pub par_stress_base_npv: f64,
    pub par_stress_exact_npv: f64,
    pub par_stress_exact_pnl: f64,
    pub par_stress_linearized_npv: f64,
    pub par_stress_linearized_pnl: f64,
    pub par_stress_taylor_pnl: f64,
    pub par_to_zero_convexity_pnl: f64,
    pub exact_vs_taylor_error: f64,
    pub ir_linearized_max_par_error: f64,
    pub ir_exact_max_par_error: f64,
    pub ir_exact_iterations: usize,
    pub credit_linearized_max_par_error: f64,
    pub credit_exact_max_par_error: f64,
    pub credit_exact_iterations: usize,
}

/// Live structured product quotes bundled in [`CrossAssetDimTarfSnapshot`].
#[derive(Clone, Debug, PartialEq)]
pub struct CrossAssetStructuredQuotes {
    pub commodity_apo: DatedCommodityApoValuation<f64>,
    pub commodity_swaption: DatedCommoditySwaptionValuation<f64>,
    pub commodity_swaption_gh_npv: f64,
    pub commodity_swaption_jam_gh_diff: f64,
    pub accumulator_grid_npv: f64,
    pub accumulator_no_ko_npv: f64,
    pub tarf_grid_npv: f64,
    pub tarf_uncapped_npv: f64,
    pub index_cds_intrinsic: DatedIndexCdsValuation<f64>,
    pub index_cds_basis_multiplier: f64,
    pub index_cds_basis_spread: f64,
    pub index_cds_option: DatedIndexCdsOptionValuation<f64>,
    pub index_cds_decomposition: CreditIndexSensitivityDecomposition,
    pub average_ois: AverageOisValuation<f64>,
    pub fixed_bma_swap: FixedBmaSwapValuation<f64>,
}

/// Immutable, validated snapshot of the [`CrossAssetDimTarfDesk`] evaluation pipeline.
#[derive(Clone, Debug, PartialEq)]
pub struct CrossAssetDimTarfSnapshot {
    ref_date: Date,
    scenario: ScenarioKind,
    jy_cirpp_cam: JyCirppCamSummary,
    kls_sabr_surface: KlsSabrSurfaceSummary,
    dim_wwr_migration: DimWwrCreditMigrationSummary,
    historical_par_stress: HistoricalParStressSummary,
    structured_quotes: CrossAssetStructuredQuotes,
    composite_live_metric: f64,
}

macro_rules! getters {
    (copy: [$($cn:ident : $ct:ty);* $(;)?], ref: [$($rn:ident : $rt:ty);* $(;)?]) => {
        $(pub fn $cn(&self) -> $ct { self.$cn })*
        $(pub fn $rn(&self) -> &$rt { &self.$rn })*
    };
}

impl CrossAssetDimTarfSnapshot {
    getters!(
        copy: [ref_date: Date; scenario: ScenarioKind; composite_live_metric: f64],
        ref: [
            jy_cirpp_cam: JyCirppCamSummary; kls_sabr_surface: KlsSabrSurfaceSummary;
            dim_wwr_migration: DimWwrCreditMigrationSummary;
            historical_par_stress: HistoricalParStressSummary;
            structured_quotes: CrossAssetStructuredQuotes;
        ]
    );

    /// Verify all numerical, martingale, conservation, and arbitrage-free invariants.
    pub fn validate(&self) -> Result<(), CrossAssetDimTarfError> {
        let jc = &self.jy_cirpp_cam;
        ensure(
            all_ok!(
                all_fin!(jc.zciis_fair_rate_2y; jc.yoy_convexity_exponent_1y2y; jc.yoy_forward_ratio_1y2y;
                    jc.cirpp_cds.fair_spread; jc.cirpp_cds.risky_pv01; jc.cirpp_cds.npv;
                    jc.cirpp_cds_implied_vol; jc.cirpp_survival_fit_error; jc.projection_cov_max_diff);
                all_nn!(jc.zciis_caplet_2y; jc.yoy_caplet_1y2y; jc.jy_step_cov_trace;
                    jc.cirpp_cds_option_payer_fep; jc.cirpp_cds_option_payer_ko; jc.projected_step_cov_trace);
                jc.cirpp_feller_satisfied; jc.cirpp_cds.fair_spread > 0.0; jc.cirpp_cds_implied_vol > 0.0;
                jc.cirpp_survival_fit_error <= 1e-10; jc.projection_cov_max_diff <= 1e-10;
                jc.cirpp_cds_option_payer_fep + 1e-10 >= jc.cirpp_cds_option_payer_ko;
                (1..jc.full_cam_state_dim).contains(&jc.projected_cam_state_dim);
            ),
            "JY / CIR++ / Projected CAM invariants failed",
        )?;

        let ks = &self.kls_sabr_surface;
        ensure(
            all_ok!(
                all_fin!(ks.shift; ks.forward_1y; ks.numerical_forward_1y; ks.total_probability_1y;
                    ks.martingale_error_1y; ks.atm_shifted_black_vol_1y; ks.atm_bachelier_vol_1y; ks.skew_25bp_1y);
                all_nn!(ks.boundary_prob_left_1y; ks.boundary_prob_right_1y; ks.atm_density_1y);
                (ks.total_probability_1y - 1.0).abs() <= 1e-8; ks.martingale_error_1y <= 1e-8;
                ks.atm_shifted_black_vol_1y > 0.0; ks.atm_bachelier_vol_1y > 0.0;
                ks.expiries.len() >= 2; ks.num_strikes >= 3; ks.surface_arbitrage_free; !ks.has_calendar_arbitrage;
            ),
            "KLS shifted-SABR PDE or Carr-Madan surface invariants failed",
        )?;

        let dm = &self.dim_wwr_migration;
        let (wx, cm) = (&dm.wwr_xva, &dm.credit_migration);
        ensure(
            all_ok!(
                !dm.exposure_times.is_empty(); dm.exposure_times.windows(2).all(|w| w[1] > w[0]);
                dm.regression_dim.expected_dim.len() == dm.exposure_times.len();
                dm.delta_gamma_dim.expected_dim.len() == dm.exposure_times.len();
                all_nn!(dm.regression_mva; dm.delta_gamma_mva; dm.dim_adjusted_peak_epe;
                    dm.unadjusted_peak_epe; wx.cva; wx.independent_cva; wx.mva; cm.empirical_default_rate);
                all_fin!(wx.dva; wx.fca; wx.fba; wx.total_xva; wx.cva_wwr_uplift;
                    cm.credit_var; cm.credit_es; cm.unexpected_loss_var; cm.default_only_credit_var;
                    cm.migration_only_credit_var; cm.expected_mtm_migration_pnl; cm.expected_default_only_pnl);
                dm.regression_mva > 0.0; dm.delta_gamma_mva > 0.0; wx.cva_wwr_uplift > 0.0;
                dm.dim_adjusted_peak_epe <= dm.unadjusted_peak_epe + 1e-10; cm.credit_es + 1e-10 >= cm.credit_var;
            ),
            "Regression/Delta-Gamma DIM, WWR XVA, or Credit Migration invariants failed",
        )?;

        let (hp, hr) = (
            &self.historical_par_stress,
            &self.historical_par_stress.historical_report,
        );
        let conv_diff = (hp.par_to_zero_convexity_pnl
            - (hp.par_stress_exact_pnl - hp.par_stress_linearized_pnl))
            .abs();
        ensure(
            all_ok!(
                !hr.scenarios.is_empty();
                all_fin!(hr.base_npv; hr.hs_var; hr.hs_es; hr.taylor_var; hr.taylor_es; hr.diagnostics.rmse;
                    hp.par_stress_base_npv; hp.par_stress_exact_npv; hp.par_stress_exact_pnl;
                    hp.par_stress_linearized_npv; hp.par_stress_linearized_pnl; hp.par_stress_taylor_pnl;
                    hp.par_to_zero_convexity_pnl; hp.exact_vs_taylor_error; hp.ir_linearized_max_par_error;
                    hp.ir_exact_max_par_error; hp.credit_linearized_max_par_error; hp.credit_exact_max_par_error);
                hr.hs_es + 1e-10 >= hr.hs_var; hp.ir_exact_max_par_error <= 1e-10;
                hp.credit_exact_max_par_error <= 1e-10; conv_diff <= 1e-8 * (1.0 + hp.par_stress_exact_pnl.abs());
            ),
            "Historical simulation or Par-Stress conversion invariants failed",
        )?;

        let (sq, dec) = (
            &self.structured_quotes,
            &self.structured_quotes.index_cds_decomposition,
        );
        ensure(
            all_ok!(
                all_fin!(sq.commodity_apo.expected_average; sq.commodity_swaption_gh_npv;
                    sq.commodity_swaption_jam_gh_diff; sq.accumulator_grid_npv; sq.accumulator_no_ko_npv;
                    sq.tarf_grid_npv; sq.tarf_uncapped_npv; sq.index_cds_intrinsic.npv;
                    sq.index_cds_basis_multiplier; sq.index_cds_basis_spread; sq.index_cds_option.forward_spread;
                    sq.index_cds_option.fep_adjusted_forward_spread; dec.total_index_cs01;
                    dec.cs01_conservation_error; dec.total_jump_to_default; sq.average_ois.npv;
                    sq.average_ois.convexity_adjustment_npv; sq.fixed_bma_swap.npv; self.composite_live_metric);
                all_nn!(sq.commodity_apo.npv; sq.commodity_swaption.npv; sq.index_cds_option.npv; sq.index_cds_option.fep_pv);
                sq.commodity_swaption_jam_gh_diff <= 1e-8 * (1.0 + sq.commodity_swaption.npv.abs());
                sq.index_cds_basis_multiplier > 0.0; !dec.constituents.is_empty();
                dec.cs01_conservation_error <= 1e-8 * (1.0 + dec.total_index_cs01.abs());
                sq.average_ois.fair_fixed_rate.is_some_and(f64::is_finite);
                sq.fixed_bma_swap.implied_bma_ratio.is_some_and(|r| r.is_finite() && r > 0.0 && r < 1.5);
            ),
            "structured quotes invariants failed",
        )?;
        Ok(())
    }

    /// Render a deterministic, box-aligned, strictly plain-ASCII institutional report.
    pub fn render_frame(&self) -> Result<String, CrossAssetDimTarfError> {
        self.validate()?;
        let mut frame = DeskBoxFrame::with_capacity(3000);
        macro_rules! r { ($f:literal $(; $a:expr)* $(;)?) => { frame.put(format_args!($f $(, $a)*)); }; }

        let (y, m, d) = self.ref_date.ymd();
        let (jc, ks) = (&self.jy_cirpp_cam, &self.kls_sabr_surface);
        let (dm, hp, sq) = (
            &self.dim_wwr_migration,
            &self.historical_par_stress,
            &self.structured_quotes,
        );
        let (wx, cm, hr) = (&dm.wwr_xva, &dm.credit_migration, &hp.historical_report);

        frame.sep('=');
        r!("CROSS-ASSET JY/CIR++ / KLS-SABR / DIM-WWR / PAR-STRESS / TARF DESK  |  {:04}-{:02}-{:02}"; y; m; d);
        frame.metric(self.scenario, 152, self.composite_live_metric());
        frame.sep('=');
        r!("[1] JY 2F INFLATION / SHIFTED CIR++ CREDIT / PROJECTED CROSS-ASSET MODEL");
        r!("  JY 2F Infl      | ZCIIS 2Y:{:>6.3}% Cap:{:>8.2} | YoY Cvx:{:>+7.3}bp Cap:{:>8.2}";
            jc.zciis_fair_rate_2y * 100.0; jc.zciis_caplet_2y; jc.yoy_convexity_exponent_1y2y * 1e4; jc.yoy_caplet_1y2y);
        r!("  CIR++ Credit    | FairSpd:{:>6.2}bp OptFEP:{:>8.2} OptKO:{:>8.2} IV:{:>5.2}% Fel:{}";
            jc.cirpp_cds.fair_spread * 1e4; jc.cirpp_cds_option_payer_fep; jc.cirpp_cds_option_payer_ko; jc.cirpp_cds_implied_vol * 100.0;
            if jc.cirpp_feller_satisfied { "OK" } else { "BREACH" });
        r!("  Projected CAM   | Dim: {}->{} | StepCovTr:{:>9.6} | ProjCovErr:{:>7.1e} FitErr:{:>7.1e}";
            jc.full_cam_state_dim; jc.projected_cam_state_dim; jc.projected_step_cov_trace; jc.projection_cov_max_diff; jc.cirpp_survival_fit_error);
        frame.sep('-');
        r!("[2] KLS SHIFTED-SABR PDE DENSITY & CARR-MADAN SURFACE ARBITRAGE CHECK");
        r!("  KLS 1Y (s={:.1}%) | Fwd:{:>6.3}% MartErr:{:>7.1e} Mass:{:>9.7} BndL/R:{:>5.1e}/{:>5.1e}";
            ks.shift * 100.0; ks.forward_1y * 100.0; ks.martingale_error_1y; ks.total_probability_1y; ks.boundary_prob_left_1y; ks.boundary_prob_right_1y);
        r!("  Smile & Surface | BlkVol:{:>5.2}% NormVol:{:>6.2}bp Skew:{:>+6.2}% | CM({}x{}): {}";
            ks.atm_shifted_black_vol_1y * 100.0; ks.atm_bachelier_vol_1y * 1e4; ks.skew_25bp_1y * 100.0; ks.expiries.len(); ks.num_strikes;
            if ks.surface_arbitrage_free { "ARB-FREE" } else { "VIOLATION" });
        frame.sep('-');
        r!("[3] REGRESSION vs DELTA-GAMMA DIM MVA / WWR DYNAMIC CREDIT XVA / MIGRATION");
        r!("  DIM & MVA (99%) | RegPeak:{:>9.2} MVA:{:>7.2} | DGPeak:{:>9.2} MVA:{:>7.2}";
            peak(&dm.regression_dim.expected_dim); dm.regression_mva; peak(&dm.delta_gamma_dim.expected_dim); dm.delta_gamma_mva);
        r!("  WWR Dynamic XVA | CVA:{:>8.2} IndCVA:{:>8.2} Uplift:{:>+7.2} DVA:{:>7.2} Tot:{:>+9.2}";
            wx.cva; wx.independent_cva; wx.cva_wwr_uplift; wx.dva; wx.total_xva);
        r!("  Credit Migration| VaR99:{:>6.1}k ES99:{:>6.1}k DefVaR:{:>6.1}k MigVaR:{:>5.1}k Def:{:>4.2}%";
            cm.credit_var * 1e-3; cm.credit_es * 1e-3; cm.default_only_credit_var * 1e-3;
            cm.migration_only_credit_var * 1e-3; cm.empirical_default_rate * 100.0);
        frame.sep('-');
        r!("[4] HISTORICAL EWMA SCENARIOS & PAR-STRESS CONVERSION (EXACT vs LINEARIZED)");
        r!("  Hist Sim ({:>2}d)  | HS-VaR95:{:>9.2} ES95:{:>9.2} TayVaR:{:>9.2} RMSE:{:>7.2}";
            hr.scenarios.len(); hr.hs_var; hr.hs_es; hr.taylor_var; hr.diagnostics.rmse);
        r!("  Par-Stress PnL  | Exact:{:>+10.2} Lin:{:>+10.2} CvxDiff:{:>+8.2} TayErr:{:>+7.2}";
            hp.par_stress_exact_pnl; hp.par_stress_linearized_pnl; hp.par_to_zero_convexity_pnl; hp.exact_vs_taylor_error);
        r!("  Re-Bootstrap Err| IR Lin:{:>7.1e} Ex:{:>7.1e} ({}it) | Cr Lin:{:>7.1e} Ex:{:>7.1e} ({}it)";
            hp.ir_linearized_max_par_error; hp.ir_exact_max_par_error; hp.ir_exact_iterations;
            hp.credit_linearized_max_par_error; hp.credit_exact_max_par_error; hp.credit_exact_iterations);
        frame.sep('-');
        r!("[5] LIVE STRUCTURED QUOTES (APO / SWPN / ACC / TARF / INDEX-CDS-FEP / OIS-BMA)");
        r!("  Commodity APO/Sw| APO NPV:{:>9.2} Avg:{:>6.2} | Swpn Jam:{:>9.2} Jam-GH:{:>7.1e}";
            sq.commodity_apo.npv; sq.commodity_apo.expected_average; sq.commodity_swaption.npv; sq.commodity_swaption_jam_gh_diff);
        r!("  Exotics Grid    | AccGrid:{:>+10.2} NoKO:{:>+10.2} | Tarf2D:{:>+10.2} Uncap:{:>+10.2}";
            sq.accumulator_grid_npv; sq.accumulator_no_ko_npv; sq.tarf_grid_npv; sq.tarf_uncapped_npv);
        r!("  Idx CDS Opt FEP | Opt:{:>9.2} FEP:{:>8.2} Bas:{:>+5.2}bp CS01:{:>+8.2} Err:{:>7.1e}";
            sq.index_cds_option.npv; sq.index_cds_option.fep_pv; sq.index_cds_basis_spread * 1e4;
            sq.index_cds_decomposition.total_index_cs01; sq.index_cds_decomposition.cs01_conservation_error);
        let percent = |value: Option<f64>, digits| {
            value
                .map(|v| v * 100.)
                .filter(|v| v.is_finite())
                .map_or_else(|| "n/a".to_owned(), |v| format!("{v:.digits$}%"))
        };
        r!("  AvgOIS / BMA    | OIS Par:{:>7} Cvx:{:>+7.2} | BMA Par:{:>7} Ratio:{:>6}";
            percent(sq.average_ois.fair_fixed_rate, 3); sq.average_ois.convexity_adjustment_npv;
            percent(sq.fixed_bma_swap.fair_fixed_rate, 3); percent(sq.fixed_bma_swap.implied_bma_ratio, 1));
        frame.sep('=');
        frame.finish()
    }
}

/// Scenario-dependent non-curve risk parameters grouped by asset/engine family.
#[derive(Clone, Copy, Debug)]
struct DeskScenarioParams {
    infl: [f64; 2],    // [breakeven_inflation, cpi_vol]
    credit: [f64; 3],  // [cpty_hazard, own_hazard, wwr_rho]
    sabr: [f64; 3],    // [atm_vol, rho, nu]
    comm: [f64; 2],    // [spot, vol]
    stress: [f64; 4],  // [ir_short, ir_long, credit_bp, fx_rel]
    risk: [f64; 2],    // [hist_vol_scale, migration_stress]
    funding: [f64; 2], // [borrow_spread, im_spread]
}

#[derive(Clone, Debug)]
struct DeskEvalConfig {
    exposure_times: Vec<f64>,
    kls_grid_config: KlsSabrGridConfig,
    dim_paths: usize,
    migration_paths: usize,
    hist_days: usize,
    accumulator_grid: AccumulatorGridConfig,
    tarf_grid: TarfGridConfig,
}

impl DeskEvalConfig {
    fn preset(fast: bool) -> Self {
        let n = if fast {
            [28, 8, 24, 96, 5, 24, 8, 18, 8, 8]
        } else {
            [56, 18, 96, 512, 12, 44, 12, 24, 12, 10]
        };
        let sd = if fast {
            [4.5, 6.0, 6.0]
        } else {
            [5.0, 7.0, 6.5]
        };
        let exposure_times = if fast {
            vec![0.5, 1.0, 1.5, 2.0]
        } else {
            (1..=8).map(|i| 0.25 * i as f64).collect()
        };
        Self {
            exposure_times,
            kls_grid_config: KlsSabrGridConfig {
                z_steps: n[0],
                t_steps: n[1],
                n_std_dev: sd[0],
            },
            dim_paths: n[2],
            migration_paths: n[3],
            hist_days: n[4],
            accumulator_grid: AccumulatorGridConfig {
                num_spot_nodes: n[5],
                quad_points: n[6],
                num_std_devs: sd[1],
            },
            tarf_grid: TarfGridConfig {
                num_spot_nodes: n[7],
                num_accrual_nodes: n[8],
                quad_points: n[9],
                num_std_devs: sd[2],
            },
        }
    }
}

/// Headless & interactive Cross-Asset / KLS-SABR / DIM-WWR / Par-Stress / TARF workstation.
pub struct CrossAssetDimTarfDesk {
    dag: MultiCurvePortfolioDag,
    base_market: MultiCurveMarketSnapshot,
    expected_layout: RiskFactorLayout,
    trades: Vec<MultiCurveTrade>,
    scenario: ScenarioKind,
    cfg: DeskEvalConfig,
    last_snapshot: Option<CrossAssetDimTarfSnapshot>,
}

impl Default for CrossAssetDimTarfDesk {
    fn default() -> Self {
        Self::new()
    }
}

macro_rules! cfg_builders {
    ($($fn_name:ident ($field:ident : $ty:ty));* $(;)?) => {
        $(pub fn $fn_name(mut self, v: $ty) -> Self { self.cfg.$field = v; self.last_snapshot = None; self })*
    };
}

impl CrossAssetDimTarfDesk {
    /// Construct the default USD/EUR Cross-Asset / DIM / TARF institutional workstation.
    pub fn new() -> Self {
        let base_market = build_default_market(DEFAULT_REF_DATE);
        let expected_layout = base_market.risk_factor_layout();
        Self {
            dag: MultiCurvePortfolioDag::new(),
            base_market,
            expected_layout,
            trades: build_default_portfolio(DEFAULT_REF_DATE),
            scenario: ScenarioKind::Normal,
            cfg: DeskEvalConfig::preset(false),
            last_snapshot: None,
        }
    }

    pub fn with_scenario(scenario: ScenarioKind) -> Self {
        let mut d = Self::new();
        d.set_scenario(scenario);
        d
    }

    cfg_builders!(
        with_kls_grid_config(kls_grid_config: KlsSabrGridConfig);
        with_dim_paths(dim_paths: usize);
        with_migration_paths(migration_paths: usize);
        with_accumulator_grid_config(accumulator_grid: AccumulatorGridConfig);
        with_tarf_grid_config(tarf_grid: TarfGridConfig);
    );

    getters!(
        copy: [scenario: ScenarioKind],
        ref: [base_market: MultiCurveMarketSnapshot; trades: [MultiCurveTrade]]
    );

    pub fn set_scenario(&mut self, scenario: ScenarioKind) {
        if self.scenario != scenario {
            self.scenario = scenario;
            self.last_snapshot = None;
        }
    }
    pub fn base_market_mut(&mut self) -> &mut MultiCurveMarketSnapshot {
        self.last_snapshot = None;
        &mut self.base_market
    }
    pub fn snapshot(&self) -> Option<&CrossAssetDimTarfSnapshot> {
        self.last_snapshot.as_ref()
    }
    pub fn scenario_market(&self) -> MultiCurveMarketSnapshot {
        DeskShocks::DimTarf.apply(&self.base_market, self.scenario)
    }

    /// Evaluate the active scenario and cache the validated [`CrossAssetDimTarfSnapshot`].
    pub fn evaluate(&mut self) -> Result<CrossAssetDimTarfSnapshot, CrossAssetDimTarfError> {
        let snap = self.evaluate_market(&self.scenario_market())?;
        self.last_snapshot = Some(snap.clone());
        Ok(snap)
    }

    /// Evaluate an explicit [`MultiCurveMarketSnapshot`] through all five desk engines.
    pub fn evaluate_market(
        &mut self,
        market: &MultiCurveMarketSnapshot,
    ) -> Result<CrossAssetDimTarfSnapshot, CrossAssetDimTarfError> {
        self.validate_layout(market)?;
        eval_pipeline(
            &mut self.dag,
            market,
            &self.trades,
            self.scenario,
            &self.cfg,
            scenario_params_for(self.scenario),
        )
    }

    fn validate_layout(
        &self,
        market: &MultiCurveMarketSnapshot,
    ) -> Result<(), CrossAssetDimTarfError> {
        ensure(
            market.risk_factor_layout() == self.expected_layout,
            "market layout mismatch",
        )?;
        Ok(())
    }

    /// Render a deterministic plain-ASCII workstation frame without mutating state.
    pub fn render_frame(&self) -> Result<String, CrossAssetDimTarfError> {
        if let Some(snap) = &self.last_snapshot {
            return snap.render_frame();
        }
        let market = self.scenario_market();
        self.validate_layout(&market)?;
        eval_pipeline(
            &mut MultiCurvePortfolioDag::new(),
            &market,
            &self.trades,
            self.scenario,
            &self.cfg,
            scenario_params_for(self.scenario),
        )?
        .render_frame()
    }
}

fn eval_pipeline(
    dag: &mut MultiCurvePortfolioDag,
    market: &MultiCurveMarketSnapshot,
    trades: &[MultiCurveTrade],
    scenario: ScenarioKind,
    cfg: &DeskEvalConfig,
    sp: DeskScenarioParams,
) -> Result<CrossAssetDimTarfSnapshot, CrossAssetDimTarfError> {
    ensure(
        valid_usd_eur_parameters(market),
        "market snapshot missing or invalid USD/EUR/FX/EQ parameters",
    )?;
    ensure(
        cfg.dim_paths >= 16 && cfg.migration_paths >= 32,
        "dim_paths >= 16 and migration_paths >= 32 required",
    )?;

    let _ = dag.evaluate_portfolio(trades, market)?;
    let curve0 = |g: usize, msg: &'static str| {
        dag.cached_curve_group(g)
            .and_then(|c| c.system.curves.first())
            .ok_or_else(|| CrossAssetDimTarfError::from(msg))
    };
    let (usd_disc, eur_disc) = (
        curve0(0, "missing USD OIS curve")?,
        curve0(1, "missing EUR OIS curve")?,
    );

    let jy_cirpp_cam = evaluate_jy_cirpp_and_projection(market, usd_disc, eur_disc, sp)?;
    let kls_sabr_surface = evaluate_kls_sabr_and_carr_madan(usd_disc, sp, cfg.kls_grid_config)?;
    let dim_wwr_migration = evaluate_dim_wwr_and_migration(market, usd_disc, cfg, sp)?;
    let structured_quotes = evaluate_structured_quotes(market, usd_disc, cfg, sp)?;
    let historical_par_stress =
        evaluate_historical_and_par_stress(dag, trades, market, cfg.hist_days, sp)?;
    let composite_live_metric = compute_composite_metric(
        &jy_cirpp_cam,
        &kls_sabr_surface,
        &dim_wwr_migration,
        &historical_par_stress,
        &structured_quotes,
    );
    let snapshot = CrossAssetDimTarfSnapshot {
        ref_date: market.ref_date,
        scenario,
        jy_cirpp_cam,
        kls_sabr_surface,
        dim_wwr_migration,
        historical_par_stress,
        structured_quotes,
        composite_live_metric,
    };
    snapshot.validate()?;
    Ok(snapshot)
}

// Both live desks use all contractual USD maturities. EUR has no live quotes,
// so retain the two-point proxy. FX volatility and credit differ by desk.
pub(super) fn live_usd_eur_market(
    market: &MarketSnapshot,
    credit_bump: f64,
) -> (MultiCurveMarketSnapshot, f64, f64) {
    let as_of = market.ref_date;
    let r_ois_1y = finite_clamp(market.ois_quotes[0], 0.002, 0.20, 0.0445);
    let r_ois_2y = finite_clamp(market.ois_quotes[1], 0.002, 0.20, 0.0430);
    let r_ois_5y = finite_clamp(market.ois_quotes[2], 0.002, 0.20, r_ois_2y);
    let r_fwd_1y = finite_clamp(market.fwd_quotes[0], 0.003, 0.22, r_ois_1y + 0.0025);
    let r_fwd_2y = finite_clamp(market.fwd_quotes[1], 0.003, 0.22, r_ois_2y + 0.0025);
    let r_fwd_5y = finite_clamp(market.fwd_quotes[2], 0.003, 0.22, r_ois_5y + 0.0025);
    let eq_spot = finite_clamp(market.eq_spot, 15.0, 10_000.0, 100.0);
    let hvol = finite_clamp(market.heston_params.v0.max(0.0).sqrt(), 0.05, 0.90, 0.20);
    let eq_vol = finite_clamp(market.eq_vol, 0.05, 0.90, 0.20).max(hvol);
    let be_inf = market
        .inflation_quotes
        .first()
        .map_or(0.023, |&(_, q)| finite_clamp(q, 0.002, 0.12, 0.023));
    let cb = finite_clamp(credit_bump, -0.015, 0.20, 0.0);

    let mut mc = build_usd_eur_market(
        as_of,
        &[
            (1, r_ois_1y, r_fwd_1y),
            (2, r_ois_2y, r_fwd_2y),
            (5, r_ois_5y, r_fwd_5y),
        ],
        [
            (r_ois_1y - 0.0155).clamp(0.002, 0.20),
            (r_ois_2y - 0.0150).clamp(0.002, 0.20),
        ],
    );
    mc.fx_spots[0] = (1.085 + 0.0012 * (eq_spot - 100.0)).clamp(0.5, 2.5);
    (mc.eq_spots[0], mc.eq_vols[0]) = (eq_spot, eq_vol);
    (mc, be_inf, cb)
}

/// Fast, deterministic live-metric evaluator for Workstation Tab `#152`.
/// Uses USD 1Y/2Y/5Y quotes and the larger of equity IV and initial Heston
/// volatility. The standalone scenario fixture has two USD maturities.
/// Returns NaN for an unavailable mark, including an inversion producing
/// negative Jamshidian weights in the CDS option decomposition.
pub fn cross_asset_jy_cirpp_kls_dim_tarf_desk_live_metric(
    market: &MarketSnapshot,
    credit_bump: f64,
) -> f64 {
    let (mut mc, be_inf, cb) = live_usd_eur_market(market, credit_bump);
    let (as_of, r_ois_1y, eq_spot, eq_vol) = (
        mc.ref_date,
        mc.curve_groups[0].quotes[0],
        mc.eq_spots[0],
        mc.eq_vols[0],
    );
    mc.fx_vols[0] = (0.105 + 0.10 * (eq_vol - 0.20)).clamp(0.04, 0.50);

    let (vr, inf_s, cbp) = ((eq_vol / 0.20 - 1.0).max(0.0), be_inf - 0.023, cb.max(0.0));
    let sp = DeskScenarioParams {
        infl: [
            be_inf,
            (0.018 + 0.4 * inf_s.abs() + 0.01 * vr).clamp(0.01, 0.08),
        ],
        credit: [
            (0.020 + cb).clamp(0.003, 0.30),
            (0.012 + 0.5 * cbp).clamp(0.002, 0.20),
            (0.55 + 8.0 * cbp + 0.15 * vr).clamp(0.20, 0.85),
        ],
        sabr: [
            (0.24 + 0.12 * vr + 1.5 * cbp).clamp(0.10, 0.65),
            (-0.25 - 0.15 * vr).clamp(-0.75, 0.25),
            (0.45 + 0.15 * vr).clamp(0.15, 1.0),
        ],
        comm: [
            (74.0 * (1.0 + 10.0 * inf_s) * (eq_spot / 100.0).powf(0.35)).clamp(30.0, 160.0),
            (0.28 + 0.12 * vr + 2.0 * inf_s.max(0.0)).clamp(0.12, 0.70),
        ],
        stress: [
            0.0050 + 0.25 * (r_ois_1y - 0.0445).abs(),
            0.0125 + 0.50 * inf_s.max(0.0),
            0.0050 + 0.50 * cbp,
            -0.04 - 0.05 * vr,
        ],
        risk: [
            (1.0 + 0.8 * vr + 20.0 * cbp).clamp(0.6, 2.5),
            (1.0 + 35.0 * cbp + 0.4 * vr).clamp(0.8, 1.8),
        ],
        funding: [0.0080 + 0.4 * cbp, 0.0040 + 0.2 * cbp],
    };
    let (mut dag, tr, cfg) = (
        MultiCurvePortfolioDag::new(),
        build_default_portfolio(as_of),
        DeskEvalConfig::preset(true),
    );
    eval_pipeline(&mut dag, &mc, &tr, ScenarioKind::Normal, &cfg, sp)
        .map_or(f64::NAN, |snap| snap.composite_live_metric())
}

// A display score, in particular both the total and its WWR/FEP diagnostics
// receive weight. It is not a sum of independent cash flows.
fn compute_composite_metric(
    jc: &JyCirppCamSummary,
    ks: &KlsSabrSurfaceSummary,
    dm: &DimWwrCreditMigrationSummary,
    hp: &HistoricalParStressSummary,
    sq: &CrossAssetStructuredQuotes,
) -> f64 {
    100.0 * jc.zciis_fair_rate_2y
        + 1e-3 * (jc.zciis_caplet_2y + jc.yoy_caplet_1y2y + jc.cirpp_cds_option_payer_fep)
        + 10.0 * ks.atm_shifted_black_vol_1y
        + 1e-2 * (dm.regression_mva + dm.delta_gamma_mva)
        + 1e-3 * (dm.wwr_xva.cva + dm.wwr_xva.cva_wwr_uplift)
        + 1e-4
            * (dm.credit_migration.credit_var
                + hp.historical_report.hs_var
                + hp.par_stress_exact_pnl)
        + 1e-3
            * (sq.commodity_apo.npv
                + sq.commodity_swaption.npv
                + sq.accumulator_grid_npv
                + sq.tarf_grid_npv)
        + 1e-3 * (sq.index_cds_option.npv + sq.index_cds_option.fep_pv)
        + 50.0 * sq.average_ois.fair_fixed_rate.unwrap_or(f64::NAN)
        + 25.0 * sq.fixed_bma_swap.implied_bma_ratio.unwrap_or(f64::NAN)
}

fn evaluate_jy_cirpp_and_projection(
    m: &MultiCurveMarketSnapshot,
    d: &DiscountCurve<f64>,
    eur_d: &DiscountCurve<f64>,
    sp: DeskScenarioParams,
) -> Result<JyCirppCamSummary, CrossAssetDimTarfError> {
    let lgm = IrLgm1fParametrization::from_lgm_constant;
    let nom_ir = lgm(m.ir_lgm_reversions[0], m.ir_lgm_alphas[0])?;
    let eur_ir = lgm(m.ir_lgm_reversions[1], m.ir_lgm_alphas[1])?;
    let real_ir = lgm(0.04, (m.ir_lgm_alphas[0] * 0.72).max(0.002))?;
    let r_nom_2y = (-d.discount_factor(2.0).ln() / 2.0).clamp(0.003, 0.20);
    let rc = FlatForwardCurve::new(m.ref_date, (r_nom_2y - sp.infl[0]).clamp(-0.02, 0.15));

    let jy = InfJyComponent::constant_cpi_vol(
        nom_ir.clone(),
        real_ir,
        100.0,
        sp.infl[1],
        0.45,
        -0.15,
        -0.25,
    )?;
    let zciis_fair_rate_2y = jy.zciis_fair_rate(d, &rc, 0.0, 2.0, [0.0; 3])?;
    let zciis_caplet_2y = jy.zciis_option_price(d, &rc, 2.0, 0.025, 1e6, true)?;
    let yoy_convexity_exponent_1y2y = jy.yoy_convexity_exponent(0.0, 1.0, 2.0)?;
    let yoy_forward_ratio_1y2y = jy.yoy_forward_ratio(d, &rc, 0.0, 1.0, 2.0, [0.0; 2])?;
    let yoy_caplet_1y2y = jy.yoy_option_price(d, &rc, 1.0, 2.0, 1.0, 0.025, 1e6, true)?;
    let jcov = jy.step_kernel(d, &rc, 0.0, 1.0)?.covariance;
    let jy_step_cov_trace = jcov[0][0] + jcov[1][1] + jcov[2][2];

    let h0 = sp.credit[0];
    let (kappa, theta, y0) = (0.45, h0, h0 * 0.95);
    let sigma = (0.075 * (h0 / 0.02).sqrt()).min((1.8 * kappa * theta).sqrt());
    let pillars = vec![1.0, 2.0, 3.0, 5.0];
    let survs = pillars
        .iter()
        .map(|&t| (-(h0 * (1.0 + 0.03 * t)) * t).exp())
        .collect();
    let cirpp = CrCirppComponent::try_new(kappa, theta, sigma, y0, pillars, survs)?;
    let cds = CdsContract {
        start_time: 1.0,
        payment_times: &[1.5, 2.0, 2.5, 3.0, 3.5, 4.0],
        accruals: &[0.5; 6],
        spread: 0.0125,
        recovery_rate: 0.40,
        notional: 1e6,
    };
    let cirpp_cds = cirpp.cds_valuation(d, &cds, 0.0, y0, true)?;
    let cirpp_cds_option_payer_fep = cirpp.cds_option_price(d, &cds, true, false)?;
    // The Black spread quote excludes front-end protection. Reuse the
    // knockout premium per unit notional and the same risky annuity.
    let unit_ko = cirpp.cds_option_price(
        d,
        &CdsContract {
            notional: 1.0,
            ..cds
        },
        true,
        true,
    )?;
    let cirpp_cds_option_payer_ko = cds.notional * unit_ko;
    let cirpp_cds_implied_vol = implied_black_vol(
        cirpp_cds.fair_spread,
        cds.spread,
        cds.start_time,
        unit_ko / cirpp_cds.risky_pv01,
        true,
    )?;
    let cirpp_survival_fit_error =
        (cirpp.survival_probability(0.0, 2.0, y0)? - cirpp.market_survival_probability(2.0)?).abs();

    let (c, mut corr) = (
        &m.correlations,
        CrossAssetModel::<f64>::identity_correlation(7),
    );
    for (i, j, rho) in [
        (0, 1, c[0]),
        (0, 2, c[1]),
        (1, 2, c[2]),
        (0, 3, 0.25),
        (0, 4, -0.12),
        (0, 5, 0.10),
        (2, 5, 0.22),
        (3, 6, 0.28),
        (5, 6, 0.18),
    ] {
        (corr[i][j], corr[j][i]) = (rho, rho);
    }
    let fx = vec![FxBsComponent::constant(m.fx_spots[0], m.fx_vols[0])?];
    let inf = vec![InfDkComponent::from_hull_white_constant(
        0, 100.0, 0.04, 0.008,
    )?];
    let cr = vec![CrLgm1fComponent::from_hull_white_constant(0, 0.25, 0.012)?];
    let eq = vec![EqBsComponent::constant(
        0,
        m.eq_spots[0],
        0.015,
        m.eq_vols[0],
    )?];
    let com = vec![ComSchwartzComponent::constant(0, 0.85, sp.comm[1])?];
    let full_cam = CrossAssetModel::try_new(vec![nom_ir, eur_ir], fx, inf, cr, eq, com, corr)?;
    let spec = CrossAssetProjectionSpec {
        currencies: vec![0, 1],
        fx: vec![0],
        eq: vec![0],
        ..CrossAssetProjectionSpec::default()
    };
    let projected = ProjectedCrossAssetModel::try_new(&full_cam, &spec)?;
    let curves = CrossAssetCurves::new(vec![d, eur_d]);
    let grid = [0.0, 0.5, 1.0];
    let fs0 = CrossAssetStepPropagator::new(&full_cam, &curves, &grid)?
        .step(0)
        .clone();
    let ps0 = projected.step_propagator(&curves, &grid)?.step(0).clone();
    let (_, ext_cov) = projected.project_mean_and_covariance(&fs0.drift, &fs0.covariance)?;
    let projection_cov_max_diff = ps0
        .covariance
        .iter()
        .zip(&ext_cov)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let projected_step_cov_trace = (0..ps0.state_dim)
        .map(|i| ps0.covariance[i * ps0.state_dim + i])
        .sum();

    Ok(JyCirppCamSummary {
        zciis_fair_rate_2y,
        zciis_caplet_2y,
        yoy_convexity_exponent_1y2y,
        yoy_forward_ratio_1y2y,
        yoy_caplet_1y2y,
        jy_step_cov_trace,
        cirpp_cds,
        cirpp_cds_option_payer_fep,
        cirpp_cds_option_payer_ko,
        cirpp_cds_implied_vol,
        cirpp_feller_satisfied: cirpp.feller_satisfied(),
        cirpp_survival_fit_error,
        full_cam_state_dim: full_cam.state_dim(),
        projected_cam_state_dim: projected.model.state_dim(),
        projected_step_cov_trace,
        projection_cov_max_diff,
    })
}

fn evaluate_kls_sabr_and_carr_madan(
    usd_disc: &DiscountCurve<f64>,
    sp: DeskScenarioParams,
    grid_cfg: KlsSabrGridConfig,
) -> Result<KlsSabrSurfaceSummary, CrossAssetDimTarfError> {
    let (shift, beta, expiries) = (0.02, 0.50, vec![0.5, 1.0, 2.0]);
    let moneyness = vec![0.65, 0.80, 0.90, 1.00, 1.10, 1.25, 1.40];
    let forwards: Vec<f64> = expiries
        .iter()
        .map(|&t| {
            ((usd_disc.discount_factor(t) / usd_disc.discount_factor(t + 1.0)) - 1.0)
                .clamp(0.005, 0.20)
        })
        .collect();

    let (mut densities, mut calls) = (Vec::with_capacity(3), Vec::with_capacity(3));
    for (&expiry, &forward) in expiries.iter().zip(&forwards) {
        let pde = KlsSabrPdeDensity::try_new(
            KlsSabrParams {
                forward,
                expiry,
                alpha: sp.sabr[0] * (forward + shift).powf(1.0 - beta),
                beta,
                rho: sp.sabr[1],
                nu: sp.sabr[2],
                shift,
            },
            grid_cfg,
        )?;
        calls.push(
            moneyness
                .iter()
                .map(|&m| pde.call_price(m * (forward + shift) - shift, 1.0))
                .collect(),
        );
        densities.push(pde);
    }

    let surface = CarrMadanSurface::from_moneyness_call_prices(
        expiries.clone(),
        forwards.clone(),
        moneyness.clone(),
        calls,
        CarrMadanVolQuoteKind::shifted_lognormal(shift),
    )?;
    let (pde_1y, f1) = (&densities[1], forwards[1]);
    let (p_left, p_right) = pde_1y.boundary_probs();
    let wing = 25e-4;
    let v_lo = pde_1y.implied_shifted_black_vol(f1 - wing)?;
    let v_hi = pde_1y.implied_shifted_black_vol(f1 + wing)?;
    let numerical_forward_1y = pde_1y.numerical_forward();

    Ok(KlsSabrSurfaceSummary {
        shift,
        forward_1y: f1,
        numerical_forward_1y,
        total_probability_1y: pde_1y.total_probability(),
        martingale_error_1y: (numerical_forward_1y - f1).abs(),
        boundary_prob_left_1y: p_left,
        boundary_prob_right_1y: p_right,
        atm_shifted_black_vol_1y: pde_1y.implied_shifted_black_vol(f1)?,
        atm_bachelier_vol_1y: pde_1y.implied_bachelier_vol(f1)?,
        skew_25bp_1y: v_lo - v_hi,
        atm_density_1y: pde_1y.density(f1),
        expiries,
        num_strikes: moneyness.len(),
        surface_arbitrage_free: surface.surface_arbitrage_free(),
        has_calendar_arbitrage: surface.has_calendar_arbitrage(),
        arbitrage_summary: surface.arbitrage_summary().trim_end().to_owned(),
    })
}

fn evaluate_dim_wwr_and_migration(
    market: &MultiCurveMarketSnapshot,
    usd_disc: &DiscountCurve<f64>,
    cfg: &DeskEvalConfig,
    sp: DeskScenarioParams,
) -> Result<DimWwrCreditMigrationSummary, CrossAssetDimTarfError> {
    let (times, dim_paths, migration_paths) = (
        cfg.exposure_times.as_slice(),
        cfg.dim_paths,
        cfg.migration_paths,
    );
    let nt = times.len();
    let r_1y = (-usd_disc.discount_factor(1.0).ln()).clamp(0.002, 0.20);
    let init_mtm = 18_000.0 + 420_000.0 * (r_1y - 0.0445) + 450.0 * (market.eq_spots[0] - 100.0);
    let exp_vol = (95_000.0 * (market.ir_lgm_alphas[0] / 0.0085) * (market.fx_vols[0] / 0.105))
        .clamp(25_000.0, 350_000.0);

    let cir_hz = |y, kappa, sigma| HazardIntensityModel::CirPlusPlus {
        initial_y: y,
        kappa,
        theta: y,
        sigma,
        deterministic_shift: vec![0.0; nt],
    };
    let cpty_s = (0.08 * (sp.credit[0] / 0.02).sqrt()).min(0.25);
    let (cpty_m, own_m) = (
        cir_hz(sp.credit[0], 0.45, cpty_s),
        cir_hz(sp.credit[1], 0.40, 0.05),
    );
    let own = Some((&own_m, -0.25));
    let joint = simulate_joint_gaussian_exposure_and_credit(
        times,
        init_mtm,
        exp_vol,
        Some(2.5),
        &cpty_m,
        sp.credit[2],
        own,
        dim_paths,
        4,
        0x2026_1520,
    )?;

    let (mpor_sqrt, rng) = ((10.0_f64 / 252.0).sqrt(), PhiloxRng::new(0x2026_1521));
    let (mut delta_npv, mut reg_1d) = (Vec::with_capacity(nt), Vec::with_capacity(nt));
    let (mut deltas, mut gammas, mut covs) = (vec![], vec![], vec![]);
    for (k, &tk) in times.iter().enumerate() {
        let sx = exp_vol * mpor_sqrt * (1.0 - tk / 2.5).max(0.15);
        let vx = sx * sx;
        let (mut dv, mut rg, mut dl, mut gm) = (vec![], vec![], vec![], vec![]);
        for (p, &v_p) in joint.exposure_cube.time_slice(0, k).iter().enumerate() {
            let st = (v_p - init_mtm) / exp_vol.max(1.0);
            let (d1, g1) = (1.0 + 0.22 * st.clamp(-2.5, 2.5), 0.08 / sx.max(1.0));
            let dx = sx * rng.normal4(p as u64, (k as u32).wrapping_mul(2))[0];
            dv.push(d1 * dx + 0.5 * g1 * (dx * dx - vx));
            rg.push(st);
            dl.push(vec![d1]);
            gm.push(vec![vec![g1]]);
        }
        delta_npv.push(dv);
        reg_1d.push(rg);
        deltas.push(dl);
        gammas.push(gm);
        covs.push(vec![vec![vx]]);
    }

    let regression_dim = RegressionDimCalculator::new(RegressionDimConfig {
        confidence: 0.99,
        confidence_mode: DimConfidenceMode::NormalParametric,
        max_poly_order: 2,
        ridge_lambda: 1e-4,
        ..RegressionDimConfig::default()
    })?
    .compute_1d(times, &delta_npv, &reg_1d)?;
    let delta_gamma_dim = DynamicDeltaVarDimCalculator::new(DynamicDeltaVarDimConfig {
        confidence: 0.99,
        method: DeltaVarMethod::DeltaGammaNormal,
        ..DynamicDeltaVarDimConfig::default()
    })?
    .compute(times, &deltas, Some(&gammas), &covs)?;

    let dfs: Vec<f64> = times.iter().map(|&t| usd_disc.discount_factor(t)).collect();
    let im_sp = vec![sp.funding[1]; nt];
    let avg_s = Some(joint.cpty_hazard.average_survival.as_slice());
    let mva = |p: &[f64]| {
        compute_mva_from_dim_profile(
            times,
            p,
            &dfs,
            &im_sp,
            avg_s,
            MvaIntegrationRule::Trapezoidal,
        )
    };
    let (regression_mva, delta_gamma_mva) = (
        mva(&regression_dim.expected_dim)?,
        mva(&delta_gamma_dim.expected_dim)?,
    );
    let dim_red =
        apply_dim_exposure_reduction(&joint.exposure_cube, 0, &regression_dim.dim_cube, true)?;
    let dim_adjusted_peak_epe = peak(&dim_red.expected_positive_exposure);

    let wwr_xva = DynamicCreditXvaCalculator::new(DynamicCreditXvaConfig {
        cpty_lgd: 0.60,
        own_lgd: 0.60,
        funding_borrow_spread: sp.funding[0],
        funding_lend_spread: FUNDING_LEND_SPREAD,
        im_funding_spread: sp.funding[1],
        bilateral: true,
        apply_dim_to_exposure: false,
        bilateral_im_reduction: false,
    })?
    .calculate(&DynamicCreditXvaInput {
        exposure_cube: &joint.exposure_cube,
        netting_set_idx: 0,
        discount_factors: &dfs,
        stochastic_discount_cube: None,
        cpty_survival_cube: &joint.cpty_hazard.survival_cube,
        own_survival_cube: joint.own_hazard.as_ref().map(|h| &h.survival_cube),
        dim_cube: Some(&regression_dim.dim_cube),
        funding_borrow_spreads: None,
        funding_lend_spreads: None,
        im_funding_spreads: None,
    })?;
    let unadjusted_peak_epe = peak(&wwr_xva.expected_positive_exposure);

    let s = sp.risk[1];
    let trans = vec![
        vec![1.0 - 0.070 * s, 0.060 * s, 0.008 * s, 0.002 * s],
        vec![0.025, 1.0 - 0.025 - 0.080 * s, 0.065 * s, 0.015 * s],
        vec![0.005, 0.040, 1.0 - 0.045 - 0.065 * s, 0.065 * s],
        vec![0.0, 0.0, 0.0, 1.0],
    ];
    let ms = [
        [1.025, 0.995, 0.920, 0.420],
        [1.045, 1.018, 0.935, 0.400],
        [1.073, 1.047, 1.013, 0.400],
    ];
    let obligors: Vec<_> = [
        ("CORP_AA_1", 0, 1e6),
        ("CORP_AA_2", 0, 8e5),
        ("CORP_BBB_1", 1, 1e6),
        ("CORP_BBB_2", 1, 9e5),
        ("CORP_BB_1", 2, 7.5e5),
        ("CORP_BB_2", 2, 6.5e5),
    ]
    .into_iter()
    .map(|(n, r, v)| CreditMigrationObligor {
        name: n.into(),
        initial_rating: r,
        current_value: v,
        state_horizon_values: ms[r].iter().map(|m| m * v).collect(),
    })
    .collect();
    let credit_migration = CreditMigrationCalculator::new(CreditMigrationConfig {
        transition_matrix: trans,
        horizon_scaling: TransitionHorizonScaling::ContinuousGenerator { horizon_years: 1.0 },
        copula: CreditCopulaSpec::homogeneous_single_factor(6, (0.20 * s).clamp(0.10, 0.45))?,
        confidence: 0.99,
        n_paths: migration_paths,
        seed: 0x2026_1522,
        antithetic: true,
    })?
    .evaluate(&obligors)?;

    Ok(DimWwrCreditMigrationSummary {
        exposure_times: times.to_vec(),
        regression_dim,
        delta_gamma_dim,
        regression_mva,
        delta_gamma_mva,
        dim_adjusted_peak_epe,
        unadjusted_peak_epe,
        wwr_xva,
        credit_migration,
    })
}

fn evaluate_historical_and_par_stress(
    dag: &mut MultiCurvePortfolioDag,
    trades: &[MultiCurveTrade],
    market: &MultiCurveMarketSnapshot,
    hist_days: usize,
    sp: DeskScenarioParams,
) -> Result<HistoricalParStressSummary, CrossAssetDimTarfError> {
    let (rng, hv) = (PhiloxRng::new(0x2026_1523), sp.risk[0]);
    let (mut dated, mut cur) = (Vec::with_capacity(hist_days + 1), market.clone());
    let start_date = market.ref_date.add_days(-(hist_days as i32));
    for t in 0..=hist_days {
        dated.push(DatedMarketSnapshot {
            date: start_date.add_days(t as i32),
            snapshot: cur.clone(),
        });
        let z = rng.normal4(t as u64, 0);
        let (ir_sh, eur_sh) = (0.0005 * hv * z[0], 0.0004 * hv * (0.6 * z[0] + 0.8 * z[1]));
        for q in &mut cur.curve_groups[0].quotes {
            *q = (*q + ir_sh).clamp(0.003, 0.25);
        }
        for q in &mut cur.curve_groups[1].quotes {
            *q = (*q + eur_sh).clamp(0.002, 0.20);
        }
        cur.fx_spots[0] =
            (cur.fx_spots[0] * (1.0 + (0.0045 * hv * z[2]).clamp(-0.08, 0.08))).clamp(0.5, 2.5);
        cur.eq_spots[0] =
            (cur.eq_spots[0] * (1.0 + (0.0110 * hv * z[3]).clamp(-0.12, 0.12))).clamp(15.0, 500.0);
    }

    let hist_cfg = HistoricalScenarioConfig {
        mpor_steps: 1,
        overlap_mode: WindowOverlapMode::Overlapping,
        return_config: ScenarioReturnConfig::default(),
        ewma_lambda: Some(0.94),
        clamp_correlations: true,
    };
    let historical_report = HistoricalScenarioGenerator::try_new(market.clone(), &dated, hist_cfg)?
        .evaluate_portfolio_pnl(dag, trades, 0.95, 3)?;

    let h0 = sp.credit[0];
    let base_curve =
        SurvivalProbabilityCurve::try_new(market.ref_date, vec![1.0, 2.0], vec![h0, h0 * 1.08])?;
    let credit_spec = ParCreditCurveSpec {
        name: "CORP_IG".into(),
        base_curve,
        discount_link: CreditDiscountLink::SnapshotCurve {
            curve_group: 0,
            disc_curve_idx: 0,
        },
        instruments: vec![
            ParCdsInstrument::quarterly(1.0, 0.40)?,
            ParCdsInstrument::quarterly(2.0, 0.40)?,
        ],
        pillar_kind: CreditZeroPillarKind::PiecewiseHazardRate,
    };
    let steep = ParCurveShock::Steepener {
        short_shift: sp.stress[0],
        long_shift: sp.stress[1],
    };
    let stress_spec = ParStressScenarioSpec::new("STEEPENER_CREDIT_FX")
        .with_ir_shock(0, ParCurveStressEntry::absolute(steep))
        .with_ir_parallel(1, sp.stress[0] * 0.75)
        .with_credit_parallel("CORP_IG", sp.stress[2])
        .with_fx_shock(0, ParSpotShock::Relative(sp.stress[3]));
    let cc = ParStressConversionConfig::default();
    let sr = ParStressScenarioConverter::from_snapshot(market.clone(), vec![credit_spec], cc)?
        .evaluate_stress_pnl(dag, trades, &stress_spec)?;
    let ir0 = sr
        .conversion
        .ir_conversions
        .get(&0)
        .ok_or("missing USD IR conversion")?;
    let cr0 = sr
        .conversion
        .credit_conversions
        .get("CORP_IG")
        .ok_or("missing CORP_IG conversion")?;

    Ok(HistoricalParStressSummary {
        historical_report,
        par_stress_scenario_name: sr.scenario_name,
        par_stress_base_npv: sr.base_npv,
        par_stress_exact_npv: sr.exact_reval_npv,
        par_stress_exact_pnl: sr.exact_reval_pnl,
        par_stress_linearized_npv: sr.linearized_reval_npv,
        par_stress_linearized_pnl: sr.linearized_reval_pnl,
        par_stress_taylor_pnl: sr.par_taylor_pnl,
        par_to_zero_convexity_pnl: sr.par_to_zero_convexity_pnl,
        exact_vs_taylor_error: sr.exact_vs_taylor_error,
        ir_linearized_max_par_error: ir0.linearized_max_par_error,
        ir_exact_max_par_error: ir0.exact_max_par_error,
        ir_exact_iterations: ir0.exact_iterations,
        credit_linearized_max_par_error: cr0.linearized_max_par_error,
        credit_exact_max_par_error: cr0.exact_max_par_error,
        credit_exact_iterations: cr0.exact_iterations,
    })
}

fn evaluate_structured_quotes(
    market: &MultiCurveMarketSnapshot,
    d: &DiscountCurve<f64>,
    cfg: &DeskEvalConfig,
    sp: DeskScenarioParams,
) -> Result<CrossAssetStructuredQuotes, CrossAssetDimTarfError> {
    use AccumulatorKind::Accumulator;
    use AccumulatorPosition::Long as AccLong;
    use IndexCdsOptionVolModel::BlackLognormal;
    use KnockOutSettlementTiming::PeriodEnd;
    use OptionType::Call;
    use ProtectionSide::Buyer;
    use SwapType::Payer;
    use TarfDirection::Buy;
    use TarfPosition::Long as TarfLong;
    use TargetRedemptionCapMode::ExactCap;
    let (as_of, dc, cal) = (
        market.ref_date,
        DayCounter::Act365Fixed,
        Arc::new(BitsetCalendar::null_calendar()),
    );
    let (u, c) = (BusinessDayConvention::Unadjusted, cal.as_ref());
    let add_m = |n: i32| as_of.add_period(Period::Months(n), false);

    // 5a. DatedCommodityApo + DatedCommoditySwaption (Schwartz 1F Jamshidian + GH check)
    let (cs, cv, m6) = (sp.comm[0], sp.comm[1], add_m(6));
    let schwartz = Schwartz1FParams::new(0.85, cv)?;
    let fix = [
        (-1, 1, 0.99, Some(73.0)),
        (2, 3, 1.005, None),
        (4, 5, 1.012, None),
        (6, 7, 1.018, None),
    ]
    .into_iter()
    .map(|(fm, mm, mult, real)| {
        let f = CommodityApoFixing::future(add_m(fm), add_m(mm), 0.25, cs * mult, Some(cv));
        real.map_or(f, |r| f.with_realized(r))
    })
    .collect();
    let apo = DatedCommodityApo::new(fix, 1.0, 0.0, 72.0, 1e3, Call, m6, Default::default(), None)?;
    let commodity_apo =
        apo.price_turnbull_wakeman(as_of, &dc, d, &CommodityApoModel::Schwartz1F(schwartz))?;

    let swpn_periods = [9, 12, 15, 18]
        .into_iter()
        .enumerate()
        .map(|(i, m)| CommoditySwaptionPeriod {
            notional: 250.0,
            futures_maturity: add_m(m),
            payment_date: add_m(m),
            forward_price: cs * (1.01 + 0.006 * i as f64),
            fixed_price: 73.0,
        })
        .collect();
    let swpn = DatedCommoditySwaption::new(m6, Payer, swpn_periods)?;
    let commodity_swaption = swpn.price_jamshidian(as_of, &dc, d, &schwartz)?;
    let commodity_swaption_gh_npv = swpn.price_gauss_hermite(as_of, &dc, d, &schwartz, 32)?;
    let commodity_swaption_jam_gh_diff = (commodity_swaption.npv - commodity_swaption_gh_npv).abs();

    // 5b. DatedAccumulator + DatedTarf (2D Markov grid)
    let (eq_spot, eq_vol) = (market.eq_spots[0], market.eq_vols[0]);
    let eq_mkt = build_dated_equity_market(as_of, d, &dc, 0.015, eq_vol)?;
    let acc_s: Vec<_> = (1..=6).map(|k| (add_m(k), add_m(k).add_days(2))).collect();
    let ko = Some(112.0);
    let acc = DatedAccumulator::uniform(
        Accumulator,
        AccLong,
        &acc_s,
        95.0,
        100.0,
        200.0,
        ko,
        1,
        PeriodEnd,
    )?;
    let accumulator_grid_npv =
        acc.price_markov_grid(as_of, eq_spot, &[], &eq_mkt, &cfg.accumulator_grid)?;
    let accumulator_no_ko_npv = acc.price_no_knockout_strip(as_of, eq_spot, &[], &eq_mkt)?;

    let tarf_s: Vec<_> = [3, 6, 9, 12]
        .into_iter()
        .map(|m| (add_m(m), add_m(m).add_days(2)))
        .collect();
    let tarf = DatedTarf::uniform(
        Buy, TarfLong, &tarf_s, 96.0, 100.0, 1.0, 2.0, 1500.0, ExactCap,
    )?;
    let tarf_grid_npv = tarf.price_markov_grid(as_of, eq_spot, &[], &eq_mkt, &cfg.tarf_grid)?;
    let tarf_uncapped_npv = tarf.price_uncapped_strip(as_of, eq_spot, &[], &eq_mkt)?;

    // 5c. DatedIndexCdsOption FEP + Constituent CS01/JTD Decomposition
    let sched = |ten| {
        ScheduleBuilder::from_tenor(as_of, ten, Period::Months(3), cal.clone())?
            .convention(u)
            .try_build()
    };
    let (mut cons, mut const_curves) = (Vec::with_capacity(5), Vec::with_capacity(5));
    for (name, w, rec, hm) in [
        ("IG_FIN", 0.20, 0.40, 0.85),
        ("IG_IND", 0.20, 0.40, 0.95),
        ("IG_TECH", 0.20, 0.42, 1.00),
        ("IG_ENER", 0.20, 0.38, 1.15),
        ("IG_CONS", 0.20, 0.40, 1.05),
    ] {
        cons.push(IndexCdsConstituent::new(name, w, rec, false)?);
        let h = sp.credit[0] * hm;
        let t3 = vec![1.0, 3.0, 5.0];
        let sc = SurvivalProbabilityCurve::try_new(as_of, t3, vec![h, h * 1.05, h * 1.10])?;
        const_curves.push(sc);
    }
    let cs3 = sched(Period::Years(3))?;
    let idx_cds =
        DatedIndexCds::from_schedule(Buyer, 10e6, 0.01, &cs3, c, u, &dc, as_of, cons, true, true)?;
    let index_cds_intrinsic = idx_cds.price_intrinsic(as_of, d, &const_curves, &dc)?;
    let intr_spd = index_cds_intrinsic
        .fair_spread
        .ok_or("missing intrinsic index CDS fair spread")?;
    let target = IndexBasisTarget::MarketSpread(intr_spd + 0.0004);
    let basis_cal = idx_cds.calibrate_basis_to_target(as_of, d, &const_curves, &dc, target)?;
    let idx_opt = DatedIndexCdsOption::new(IndexCdsOptionType::Payer, m6, 0.0125, idx_cds, true)?;
    let opt_vol = (0.45 + 5.0 * (sp.credit[0] - 0.020).max(0.0)).clamp(0.25, 0.95);
    let adj = &basis_cal.adjusted_curves;
    let index_cds_option = idx_opt.price(as_of, d, adj, opt_vol, BlackLognormal, &dc)?;
    let tr = CreditIndexTrade::IndexCdsOption {
        option: &idx_opt,
        volatility: opt_vol,
        vol_model: BlackLognormal,
    };
    let meth = CreditIndexDecompositionMethod::ExactConstituentAd;
    let index_cds_decomposition =
        decompose_credit_index_sensitivities(tr, as_of, d, adj, None, meth, &dc)?;

    // 5d. DatedAverageOis (LGM1F timing convexity) + DatedFixedBmaSwap
    let r_on = (-d.discount_factor(0.5).ln() / 0.5).clamp(0.002, 0.20);
    let s = &sched(Period::Months(6))?;
    let (d2, d3) = (dc.clone(), dc.clone());
    let ir_lgm = IrLgm1fParametrization::from_lgm_constant(
        market.ir_lgm_reversions[0],
        market.ir_lgm_alphas[0],
    )?;
    let avg_ois = DatedAverageOis::from_schedules(
        Payer, 1e6, s, 0.0445, &dc, c, u, s, &dc, d2, c, u, 2, 1.0, 0.0,
    )?;
    let cvx = AverageOisConvexityModel::Lgm1F(ir_lgm);
    let average_ois = avg_ois.evaluate(as_of, c, d, d, &dc, Some(&cvx), |dt| {
        (dt <= as_of).then_some(r_on)
    })?;

    let bma_r = (r_on * 0.72).clamp(0.001, 0.15);
    let bma_c = FlatForwardCurve::new(as_of, bma_r);
    let bma_sw = DatedFixedBmaSwap::from_schedules(
        Payer, 1e6, s, 0.032, &dc, c, u, s, &dc, d3, c, u, 1.0, 0.0,
    )?;
    let fixed_bma_swap = bma_sw.evaluate(as_of, c, &bma_c, d, &dc, |dt| {
        (dt <= as_of).then_some(bma_r)
    })?;

    Ok(CrossAssetStructuredQuotes {
        commodity_apo,
        commodity_swaption,
        commodity_swaption_gh_npv,
        commodity_swaption_jam_gh_diff,
        accumulator_grid_npv,
        accumulator_no_ko_npv,
        tarf_grid_npv,
        tarf_uncapped_npv,
        index_cds_intrinsic,
        index_cds_basis_multiplier: basis_cal.hazard_multiplier,
        index_cds_basis_spread: basis_cal.basis_spread,
        index_cds_option,
        index_cds_decomposition,
        average_ois,
        fixed_bma_swap,
    })
}

pub(super) fn build_dated_equity_market(
    as_of: Date,
    disc: &DiscountCurve<f64>,
    dc: &DayCounter,
    div_yield: f64,
    vol: f64,
) -> Result<DatedEquityMarket<f64>, DatedEquityMarketError> {
    let (mut rf, mut carry, mut var) = (
        Vec::with_capacity(4),
        Vec::with_capacity(4),
        Vec::with_capacity(4),
    );
    for m in [3, 6, 12, 24] {
        let d = as_of.add_period(Period::Months(m), false);
        let t = dc.year_fraction(as_of, d, None, None);
        rf.push((d, disc.discount_factor(t)));
        carry.push((d, (-div_yield * t).exp()));
        var.push((d, vol * vol * t));
    }
    Ok(DatedEquityMarket {
        risk_free: EquityDiscountCurve::new(as_of, dc.clone(), rf)?,
        carry: EquityDiscountCurve::new(as_of, dc.clone(), carry)?,
        variance: EquityVarianceCurve::new(as_of, dc.clone(), var)?,
    })
}

fn scenario_params_for(s: ScenarioKind) -> DeskScenarioParams {
    let v = match s {
        ScenarioKind::Normal => [
            0.0230, 0.018, 0.0200, 0.0120, 0.55, 0.24, -0.25, 0.45, 74.0, 0.28, 1.00, 0.0050,
            0.0125, 0.0050, -0.04, 1.00, 0.0080, 0.0040,
        ],
        ScenarioKind::RatesPlus50Bp => [
            0.0245, 0.020, 0.0210, 0.0125, 0.58, 0.26, -0.22, 0.48, 75.5, 0.29, 1.15, 0.0075,
            0.0160, 0.0060, -0.05, 1.08, 0.0085, 0.0042,
        ],
        ScenarioKind::CurveInversion => [
            0.0235, 0.021, 0.0225, 0.0132, 0.60, 0.27, -0.26, 0.50, 72.5, 0.30, 1.22, 0.0060,
            0.0145, 0.0070, -0.055, 1.16, 0.0092, 0.0045,
        ],
        ScenarioKind::EquityCrashMinus15Pct => [
            0.0195, 0.022, 0.0245, 0.0140, 0.65, 0.30, -0.35, 0.55, 66.0, 0.36, 1.40, -0.0040,
            0.0080, 0.0085, -0.08, 1.35, 0.0100, 0.0048,
        ],
        ScenarioKind::CreditWideningPlus100Bp => [
            0.0220, 0.021, 0.0300, 0.0170, 0.72, 0.27, -0.30, 0.52, 71.0, 0.31, 1.30, 0.0030,
            0.0110, 0.0125, -0.06, 1.55, 0.0130, 0.0055,
        ],
        ScenarioKind::StagflationPlus150Bp => [
            0.0380, 0.028, 0.0275, 0.0155, 0.68, 0.32, -0.20, 0.58, 88.0, 0.38, 1.55, 0.0100,
            0.0220, 0.0100, -0.07, 1.45, 0.0115, 0.0052,
        ],
    };
    DeskScenarioParams {
        infl: [v[0], v[1]],
        credit: [v[2], v[3], v[4]],
        sabr: [v[5], v[6], v[7]],
        comm: [v[8], v[9]],
        stress: [v[11], v[12], v[13], v[14]],
        risk: [v[10], v[15]],
        funding: [v[16], v[17]],
    }
}

pub(super) fn valid_usd_eur_parameters(m: &MultiCurveMarketSnapshot) -> bool {
    let pos = |xs: &[f64]| !xs.is_empty() && xs.iter().all(|&x| x.is_finite() && x > 0.0);
    all_ok!(
            m.curve_groups.len() >= 2; m.ir_lgm_reversions.len() >= 2;
            m.ir_lgm_alphas.len() >= 2; m.correlations.len() >= 3;
            pos(&m.fx_spots); pos(&m.fx_vols); pos(&m.eq_spots); pos(&m.eq_vols);
            pos(&m.ir_lgm_alphas); m.ir_lgm_reversions.iter().all(|x| x.is_finite());
            m.correlations.iter().all(|c| c.is_finite() && c.abs() < 1.0);
    )
}

pub(super) fn shift_curve_quotes(
    market: &mut MultiCurveMarketSnapshot,
    rate_shift: f64,
    basis_shift: f64,
    inversion: bool,
) {
    use MultiCurveInstrument as I;
    if !inversion && rate_shift == 0.0 && basis_shift == 0.0 {
        return;
    }
    // The scenario clock is ACT/365F to maturity, regardless of coupon accrual.
    let rate_at = |end: Date| {
        if !inversion {
            return rate_shift;
        }
        let years = DayCounter::Act365Fixed.year_fraction(market.ref_date, end, None, None);
        if years <= 1.25 {
            0.0100
        } else if years <= 2.5 {
            0.0040
        } else {
            -0.0025
        }
    };
    for g in &mut market.curve_groups {
        for (inst, q) in g.instruments.iter().zip(&mut g.quotes) {
            let shift = match inst {
                I::Deposit { end, .. }
                | I::Fra {
                    fixing_end: end, ..
                }
                | I::OisSwap { end, .. }
                | I::DiscountedIrs { end, .. } => rate_at(*end),
                I::OvernightFuture { helper, .. } => rate_at(helper.future().maturity_date()),
                I::XccyBasisFloat { .. } | I::TenorBasis { .. } => basis_shift,
                I::Custom { .. } => continue,
            };
            if shift != 0.0 {
                *q += inst.quote_transform().0 * shift;
            }
        }
    }
}

pub(super) enum DeskShocks {
    OreaXva,
    DimTarf,
    CamSimm,
}

impl DeskShocks {
    pub(super) fn apply(
        self,
        base: &MultiCurveMarketSnapshot,
        scenario: ScenarioKind,
    ) -> MultiCurveMarketSnapshot {
        use ScenarioKind::*;
        let mut m = base.clone();
        let rate = match scenario {
            Normal => return m,
            RatesPlus50Bp => 0.005,
            StagflationPlus150Bp => 0.01,
            _ => 0.,
        };
        let basis = match (&self, scenario) {
            (Self::OreaXva, CreditWideningPlus100Bp) => -0.001,
            (Self::OreaXva, StagflationPlus150Bp) => -0.0008,
            _ => 0.,
        };
        shift_curve_quotes(&mut m, rate, basis, scenario == CurveInversion);
        let (eq_s, eq_v, fx_s, fx_v, ir_a) = match (self, scenario) {
            (Self::OreaXva, CurveInversion) => return m,
            (_, CurveInversion) => (0.98, 1.08, 1.01, 1.06, 1.08),
            (Self::CamSimm, EquityCrashMinus15Pct) => (0.85, 1.35, 0.97, 1.22, 1.15),
            (_, EquityCrashMinus15Pct) => (0.85, 1.35, 0.97, 1.20, 1.15),
            (Self::CamSimm, CreditWideningPlus100Bp) => (0.97, 1.10, 0.99, 1.08, 1.06),
            (_, CreditWideningPlus100Bp) => (1., 1., 1., 1., 1.),
            (Self::CamSimm, StagflationPlus150Bp) => (0.92, 1.25, 0.94, 1.25, 1.20),
            (_, StagflationPlus150Bp) => (0.92, 1.25, 1., 1.15, 1.20),
            (_, Normal | RatesPlus50Bp) => return m,
        };
        for (values, scale) in [
            (&mut m.eq_spots, eq_s),
            (&mut m.eq_vols, eq_v),
            (&mut m.fx_spots, fx_s),
            (&mut m.fx_vols, fx_v),
            (&mut m.ir_lgm_alphas, ir_a),
        ] {
            values.iter_mut().for_each(|x| *x *= scale);
        }
        if scenario == CreditWideningPlus100Bp {
            m.fx_vols.iter_mut().for_each(|x| *x += 0.015);
        }
        m
    }
}

pub(super) fn build_default_market(as_of: Date) -> MultiCurveMarketSnapshot {
    build_usd_eur_market(
        as_of,
        &[(1, 0.0445, 0.0470), (2, 0.0430, 0.0455)],
        [0.0285, 0.0275],
    )
}

fn build_usd_eur_market(
    as_of: Date,
    usd_quotes: &[(i32, f64, f64)],
    eur_ois: [f64; 2],
) -> MultiCurveMarketSnapshot {
    let dc = DayCounter::Act365Fixed;
    let opts = GlobalBootstrapOptions {
        accuracy: 1e-13,
        ..GlobalBootstrapOptions::default()
    };
    let y = |n| as_of.add_period(Period::Years(n), false);
    let ois = |n| MultiCurveInstrument::OisSwap {
        curve_idx: 0,
        start: as_of,
        end: y(n),
        frequency: Frequency::Annual,
        day_counter: dc.clone(),
    };
    let irs = |n| MultiCurveInstrument::DiscountedIrs {
        proj_idx: 1,
        disc_idx: 0,
        pillar_curve_idx: 1,
        start: as_of,
        end: y(n),
        fixed_frequency: Frequency::Annual,
        fixed_day_counter: dc.clone(),
        float_frequency: Some(Frequency::Quarterly),
        float_day_counter: Some(dc.clone()),
        curve_day_counter: Some(dc.clone()),
    };
    let mut usd = MultiCurveGroupSpec::new("USD_SOFR_3M", 2).with_options(opts.clone());
    for &(years, rate, _) in usd_quotes {
        usd = usd.with_instrument(ois(years), rate);
    }
    for &(years, _, rate) in usd_quotes {
        usd = usd.with_instrument(irs(years), rate);
    }
    let eur = MultiCurveGroupSpec::new("EUR_ESTR", 1)
        .with_options(opts)
        .with_instrument(ois(1), eur_ois[0])
        .with_instrument(ois(2), eur_ois[1]);
    MultiCurveMarketSnapshot {
        ref_date: as_of,
        curve_groups: vec![usd, eur],
        fx_spots: vec![1.085],
        ir_lgm_alphas: vec![0.0085, 0.0075],
        ir_lgm_reversions: vec![0.03, 0.025],
        fx_vols: vec![0.105],
        correlations: vec![0.35, -0.18, 0.22],
        eq_spots: vec![100.0],
        eq_vols: vec![0.20],
    }
}

fn build_default_portfolio(as_of: Date) -> Vec<MultiCurveTrade> {
    use Frequency::{Annual, Quarterly, Semiannual};
    use SwapType::{Payer, Receiver};
    let dc = DayCounter::Act365Fixed;
    let m18 = as_of.add_period(Period::Months(18), false);
    let irs = |id, cg, pj, fx, notl, rate, flt, st| MultiCurveTrade::MultiCurveIrsSwap {
        id,
        curve_group: cg,
        disc_curve_idx: 0,
        proj_curve_idx: pj,
        fx_index: fx,
        notional: notl,
        fixed_rate: rate,
        start: as_of,
        end: m18,
        fixed_frequency: Annual,
        float_frequency: flt,
        fixed_dc: dc.clone(),
        float_dc: dc.clone(),
        curve_dc: dc.clone(),
        swap_type: st,
    };
    vec![
        irs(1, 0, 1, None, 1e6, 0.0450, Quarterly, Payer),
        irs(2, 1, 0, Some(0), 9e5, 0.0295, Semiannual, Receiver),
        MultiCurveTrade::FxForward {
            id: 3,
            dom_curve_group: 0,
            dom_disc_curve_idx: 0,
            for_curve_group: 1,
            for_disc_curve_idx: 0,
            fx_index: 0,
            foreign_notional: 8e5,
            strike_rate: 1.095,
            maturity_date: m18,
            curve_dc: dc,
            long_foreign: true,
        },
    ]
}
