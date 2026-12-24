//! Institutional OREA Risk, XVA, Margin, P&L Explain, Backtest & Structured Desk.
//!
//! Integrates five institutional analytics pipelines into a deterministic, headless-printable
//! workstation ([`InstitutionalOreaDesk`] / [`InstitutionalOreaSnapshot`]):
//! 1. ISDA CRIF SIMM (`SimmVersion::V2_8`) vs BCBS-IOSCO regulatory IM Schedule comparison.
//! 2. Pathwise CSA collateral account simulation (`simulate_collateral_account_from_trade_cubes`)
//!    and Pykhtin-Rosen Euler netting-set XVA allocation (`try_allocate_netting_set_xva`).
//! 3. 8-lane SIMD prefix-checkpointed computation-graph reverse-mode AAD XVA Greeks
//!    (`CgXvaEngine::try_compute_cg_xva_simd_aad_greeks`).
//! 4. Multi-curve portfolio DAG (`MultiCurvePortfolioDag`), full-reval vs second-order Taylor
//!    P&L Explain (`PnlExplainEngine::explain_clean`), exact zero-to-par conversion
//!    (`ZeroToParConverter`), and Basel/Kupiec/Christoffersen/Acerbi-Szekely market-risk
//!    backtesting (`MarketRiskBacktester`).
//! 5. Live structured quotes: [`DeliverableSwapFuture`], [`RiskParticipationAgreement`],
//!    [`DatedBondRepo`] (with `implied_repo_rate` and OIS specialness), and
//!    [`DatedPairwiseVarianceSwap`].

use crate::ScenarioKind;
use crate::prelude::*;
use std::collections::BTreeMap;
use std::error::Error;
use std::fmt::{self, Write as _};
use std::sync::Arc;

/// Default valuation date `2026-02-02` (infallible epoch day count).
const DEFAULT_REF_DATE: Date = Date::from_days(20_486);
const BACKTEST_DAYS: usize = 250;

/// Error type for [`InstitutionalOreaDesk`] and [`InstitutionalOreaSnapshot`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstitutionalOreaError(pub String);

impl InstitutionalOreaError {
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
    pub fn message(&self) -> &str {
        &self.0
    }
}
impl fmt::Display for InstitutionalOreaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl Error for InstitutionalOreaError {}
impl From<String> for InstitutionalOreaError {
    fn from(v: String) -> Self {
        Self(v)
    }
}
impl From<&'static str> for InstitutionalOreaError {
    fn from(v: &'static str) -> Self {
        Self(v.to_owned())
    }
}

macro_rules! impl_from_err {
    ($($ty:ty),* $(,)?) => {
        $(impl From<$ty> for InstitutionalOreaError {
            fn from(e: $ty) -> Self { Self(e.to_string()) }
        })*
    };
}
impl_from_err!(
    CrifSimmError,
    CollateralAllocationError,
    CamAmcCubeError,
    MultiCurvePortfolioError,
    PnlExplainError,
    ParSensitivityError,
    MarketRiskBacktestError,
    CrossAssetError,
    DsfCdiCmsError,
    StructuredCreditError,
    DatedBondTrsRepoError,
    PairwiseVarOutperformanceError,
    ql_credit::CreditError,
);

fn ensure(ok: bool, msg: &'static str) -> Result<(), InstitutionalOreaError> {
    if ok { Ok(()) } else { Err(msg.into()) }
}
fn fin(xs: &[f64]) -> bool {
    xs.iter().all(|x| x.is_finite())
}
fn nonneg(xs: &[f64]) -> bool {
    xs.iter().all(|x| x.is_finite() && *x >= 0.0)
}

/// Exact zero-to-par sensitivity conversion summary for the calibrated USD curve system.
#[derive(Clone, Debug, PartialEq)]
pub struct OreaZeroToParSummary {
    pub dim: usize,
    pub condition_number_inf: f64,
    pub base_par_rates: Vec<f64>,
    pub zero_dv01_1bp: Vec<f64>,
    pub par_dv01_1bp: Vec<f64>,
    pub round_trip_max_error: f64,
}

/// Additive trade-to-netting-set Euler XVA conservation diagnostics.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OreaXvaConservationCheck {
    pub cva_diff: f64,
    pub dva_diff: f64,
    pub fca_diff: f64,
    pub fba_diff: f64,
    pub max_abs_diff: f64,
}

/// Live structured product desk quotes bundled in [`InstitutionalOreaSnapshot`].
#[derive(Clone, Debug, PartialEq)]
pub struct OreaStructuredQuotes {
    pub dsf_discounting: DsfPriceResult<f64>,
    pub dsf_lgm: DsfPriceResult<f64>,
    pub rpa_valuation: RpaValuation<f64>,
    pub bond_repo_discounting: DatedBondRepoValuation<f64>,
    pub bond_repo_accrual: DatedBondRepoValuation<f64>,
    pub pairwise_variance_swap: PairwiseVarianceSwapValuation<f64>,
}

/// Immutable, validated snapshot of the [`InstitutionalOreaDesk`] evaluation pipeline.
#[derive(Clone, Debug, PartialEq)]
pub struct InstitutionalOreaSnapshot {
    ref_date: Date,
    scenario: ScenarioKind,
    crif_record_count: usize,
    simm_report: CrifSimmPortfolioReport<f64>,
    im_schedule_report: ImScheduleReport<f64>,
    simm_vs_schedule: SimmVsScheduleComparison<f64>,
    exposure_times: Vec<f64>,
    trade_labels: Vec<String>,
    expected_collateral_balance: Vec<f64>,
    collateralized_epe: Vec<f64>,
    collateralized_ene: Vec<f64>,
    xva_allocation: NettingSetXvaAllocationReport<f64>,
    xva_conservation: OreaXvaConservationCheck,
    cg_xva_report: CgXvaSensitivityReport,
    dag_total_npv: f64,
    dag_curve_groups_rebuilt: usize,
    dag_trades_recomputed: usize,
    pnl_explain: PnlExplainReport,
    zero_to_par: OreaZeroToParSummary,
    var_es_backtest: MarketRiskBacktestReport,
    bilateral_simm_backtest: BilateralSimmBacktestSummary,
    benchmark_var_99: f64,
    benchmark_es_99: f64,
    structured_quotes: OreaStructuredQuotes,
}

macro_rules! getters {
    (copy: [$($cn:ident : $ct:ty),* $(,)?], ref: [$($rn:ident : $rt:ty),* $(,)?]) => {
        $(pub fn $cn(&self) -> $ct { self.$cn })*
        $(pub fn $rn(&self) -> &$rt { &self.$rn })*
    };
}

fn check_cg_grads(g: &CgXvaGradientBundle) -> bool {
    !g.d_zero_rates.is_empty()
        && !g.d_fx_spots.is_empty()
        && !g.d_cpty_hazard_rates.is_empty()
        && g.d_zero_rates.iter().flatten().all(|x| x.is_finite())
        && fin(&g.d_fx_spots)
        && fin(&g.d_cpty_hazard_rates)
        && fin(&g.d_own_hazard_rates)
        && fin(&[
            g.d_funding_borrow_spread,
            g.d_funding_lend_spread,
            g.d_im_funding_spread,
        ])
}

impl InstitutionalOreaSnapshot {
    getters!(
        copy: [
            ref_date: Date, scenario: ScenarioKind, crif_record_count: usize,
            simm_vs_schedule: SimmVsScheduleComparison<f64>,
            xva_conservation: OreaXvaConservationCheck, dag_total_npv: f64,
            dag_curve_groups_rebuilt: usize, dag_trades_recomputed: usize,
            benchmark_var_99: f64, benchmark_es_99: f64,
        ],
        ref: [
            simm_report: CrifSimmPortfolioReport<f64>, im_schedule_report: ImScheduleReport<f64>,
            exposure_times: [f64], trade_labels: [String], expected_collateral_balance: [f64],
            collateralized_epe: [f64], collateralized_ene: [f64],
            xva_allocation: NettingSetXvaAllocationReport<f64>,
            cg_xva_report: CgXvaSensitivityReport, pnl_explain: PnlExplainReport,
            zero_to_par: OreaZeroToParSummary, var_es_backtest: MarketRiskBacktestReport,
            bilateral_simm_backtest: BilateralSimmBacktestSummary,
            structured_quotes: OreaStructuredQuotes,
        ]
    );

    /// Aggregate 1bp IR DV01 of `total_xva` per currency (`[USD, EUR]`).
    pub fn cg_total_ir_dv01_1bp(&self) -> Vec<f64> {
        let g = &self.cg_xva_report.total_xva_gradients;
        g.dv01_1bp()
            .into_iter()
            .map(|r| r.into_iter().sum())
            .collect()
    }
    /// Reverse-mode AAD FX spot delta (`d total_xva / d FX`) for EUR/USD.
    pub fn cg_fx_delta(&self) -> f64 {
        let g = &self.cg_xva_report.total_xva_gradients;
        g.d_fx_spots.first().copied().unwrap_or(0.0)
    }
    /// Aggregate 1bp counterparty CS01 of `total_xva`.
    pub fn cg_cpty_cs01_1bp(&self) -> f64 {
        let g = &self.cg_xva_report.total_xva_gradients;
        g.cpty_cs01_1bp().into_iter().sum()
    }
    /// Reverse-mode AAD funding-borrow spread sensitivity of `total_xva` (per 1bp).
    pub fn cg_funding_borrow_1bp(&self) -> f64 {
        self.cg_xva_report
            .total_xva_gradients
            .d_funding_borrow_spread
            * 1e-4
    }
    /// Reverse-mode AAD funding-lend spread sensitivity of `total_xva` (per 1bp).
    pub fn cg_funding_lend_1bp(&self) -> f64 {
        self.cg_xva_report.total_xva_gradients.d_funding_lend_spread * 1e-4
    }
    /// Reverse-mode AAD IM funding spread sensitivity of `total_xva` (per 1bp).
    pub fn cg_im_funding_1bp(&self) -> f64 {
        self.cg_xva_report.total_xva_gradients.d_im_funding_spread * 1e-4
    }

    /// Verify all numerical, structural, and additive conservation invariants.
    pub fn validate(&self) -> Result<(), InstitutionalOreaError> {
        let (sc, sp) = (
            self.simm_report.call.total_im,
            self.simm_report.post.total_im,
        );
        let (ic, ip) = (
            self.im_schedule_report.call.schedule_im,
            self.im_schedule_report.post.schedule_im,
        );
        let (c, tol) = (self.simm_vs_schedule, 1e-8 * (1.0 + sc.abs() + ic.abs()));
        ensure(
            self.simm_report.version == SimmVersion::V2_8
                && self.crif_record_count > 0
                && nonneg(&[sc, sp, ic, ip])
                && (c.call_simm_minus_schedule - (sc - ic)).abs() <= tol
                && (c.post_simm_minus_schedule - (sp - ip)).abs() <= tol,
            "CRIF SIMM v2.8 / IM Schedule invariant check failed",
        )?;

        let (nt, ns) = (
            self.exposure_times.len(),
            self.xva_allocation.netting_set_xva,
        );
        let xs = 1.0 + ns.cva.abs() + ns.dva.abs() + ns.fca.abs() + ns.fba.abs();
        ensure(
            nt > 0
                && self
                    .exposure_times
                    .iter()
                    .all(|t| t.is_finite() && *t > 0.0)
                && self.exposure_times.windows(2).all(|w| w[1] > w[0])
                && self.expected_collateral_balance.len() == nt
                && self.collateralized_epe.len() == nt
                && self.collateralized_ene.len() == nt
                && fin(&self.expected_collateral_balance)
                && nonneg(&self.collateralized_epe)
                && nonneg(&self.collateralized_ene)
                && self.xva_allocation.method == XvaAllocationMethod::MarginalPykhtinRosen
                && !self.trade_labels.is_empty()
                && self.xva_allocation.trade_allocations.len() == self.trade_labels.len()
                && self.xva_conservation.max_abs_diff.is_finite()
                && self.xva_conservation.max_abs_diff <= 1e-8 * xs,
            "CSA collateral or Pykhtin-Rosen Euler XVA conservation check failed",
        )?;

        let v = &self.cg_xva_report.valuation;
        ensure(
            self.cg_xva_report.tape_ops > 0
                && fin(&[v.t0_mtm, v.cva, v.dva, v.fca, v.fba, v.mva, v.total_xva])
                && check_cg_grads(&self.cg_xva_report.cva_gradients)
                && check_cg_grads(&self.cg_xva_report.total_xva_gradients),
            "CG-XVA AAD valuation or gradients failed validation",
        )?;

        let (p, z, bt) = (
            &self.pnl_explain.portfolio,
            &self.zero_to_par,
            &self.var_es_backtest,
        );
        let max_z = z.zero_dv01_1bp.iter().fold(0.0_f64, |a, &x| a.max(x.abs()));
        let z2 = bt
            .acerbi_szekely
            .ok_or("missing Acerbi-Szekely ES backtest")?
            .z2;
        ensure(
            fin(&[
                self.dag_total_npv,
                p.full_reval_clean_pnl,
                p.first_order_delta_pnl,
                p.second_order_gamma_pnl,
                p.taylor_explained_pnl,
                p.unexplained_pnl,
                self.benchmark_var_99,
                self.benchmark_es_99,
                z.condition_number_inf,
                z.round_trip_max_error,
                bt.kupiec.lr_uc,
                bt.christoffersen.lr_cc,
                z2,
            ]) && z.dim > 0
                && z.condition_number_inf > 0.0
                && z.zero_dv01_1bp.len() == z.dim
                && z.par_dv01_1bp.len() == z.dim
                && z.base_par_rates.len() == z.dim
                && z.round_trip_max_error <= 1e-8 * (1.0 + max_z)
                && bt.observations == BACKTEST_DAYS
                && self.bilateral_simm_backtest.observations == BACKTEST_DAYS
                && (3.0..=4.0).contains(&bt.basel.capital_multiplier),
            "P&L Explain, Zero-to-Par, or MarketRiskBacktester validation failed",
        )?;

        let sq = &self.structured_quotes;
        let (rpa, br, pv) = (
            &sq.rpa_valuation,
            &sq.bond_repo_discounting,
            &sq.pairwise_variance_swap,
        );
        ensure(
            fin(&[
                sq.dsf_discounting.quoted_price,
                sq.dsf_lgm.quoted_price,
                sq.dsf_lgm.convexity_adjustment,
                rpa.npv,
                rpa.protection_leg_npv,
                rpa.fee_leg_npv,
                br.net_npv,
                br.forward_bond_clean_price,
                sq.bond_repo_accrual.net_npv,
                pv.npv,
                pv.fair_basket_strike,
                pv.implied_pairwise_correlation,
            ]) && rpa.fair_fee_rate.is_some_and(f64::is_finite)
                && br.implied_repo_rate.is_some_and(f64::is_finite)
                && br.specialness_spread_over_ois.is_some_and(f64::is_finite)
                && pv.fair_basket_strike > 0.0
                && pv.implied_pairwise_correlation.abs() <= 1.0 + 1e-8,
            "structured product quotes failed validation",
        )
    }

    /// Render a deterministic, box-aligned, strictly plain-ASCII institutional report.
    pub fn render_frame(&self) -> Result<String, InstitutionalOreaError> {
        self.validate()?;
        const W: usize = 96;
        let (mut out, mut line) = (String::with_capacity(2800), String::with_capacity(W));
        fn sep(out: &mut String, ch: char) {
            out.push('+');
            out.extend(std::iter::repeat_n(ch, W - 2));
            out.push_str("+\n");
        }
        fn put(out: &mut String, line: &mut String, args: fmt::Arguments<'_>) {
            line.clear();
            let _ = line.write_fmt(args);
            let s: String = line.chars().take(W - 4).collect();
            out.push_str("| ");
            out.push_str(&s);
            out.extend(std::iter::repeat_n(' ', (W - 4).saturating_sub(s.len())));
            out.push_str(" |\n");
        }
        let (y, m, d) = self.ref_date.ymd();
        let (c, ns, cg) = (
            self.simm_vs_schedule,
            self.xva_allocation.netting_set_xva,
            &self.cg_xva_report.valuation,
        );
        let tag = |b: bool| if b { "SIMM<SCHED" } else { "SCHED<=SIMM" };
        let pe = self.collateralized_epe.iter().copied().fold(0.0, f64::max);
        let ne = self.collateralized_ene.iter().copied().fold(0.0, f64::max);
        let dv = self.cg_total_ir_dv01_1bp();
        let (p, z, bt, sb, sq) = (
            &self.pnl_explain.portfolio,
            &self.zero_to_par,
            &self.var_es_backtest,
            &self.bilateral_simm_backtest,
            &self.structured_quotes,
        );
        let (z_sum, p_sum): (f64, f64) =
            (z.zero_dv01_1bp.iter().sum(), z.par_dv01_1bp.iter().sum());
        let (rpa, br, pv) = (
            &sq.rpa_valuation,
            &sq.bond_repo_discounting,
            &sq.pairwise_variance_swap,
        );
        sep(&mut out, '=');
        put(
            &mut out,
            &mut line,
            format_args!(
                "INSTITUTIONAL OREA DESK  |  AS-OF {y:04}-{m:02}-{d:02}  |  SCENARIO: {}",
                self.scenario.label()
            ),
        );
        sep(&mut out, '=');
        put(
            &mut out,
            &mut line,
            format_args!("[1] ISDA CRIF SIMM v2.8 vs BCBS-IOSCO IM SCHEDULE (USD)"),
        );
        put(
            &mut out,
            &mut line,
            format_args!(
                "  CRIF Rows: {:>2}  | Call SIMM: {:>10.2}  Schedule: {:>10.2}  Diff: {:>+10.2} ({})",
                self.crif_record_count,
                c.call_simm_im,
                c.call_schedule_im,
                c.call_simm_minus_schedule,
                tag(c.call_simm_is_lower)
            ),
        );
        put(
            &mut out,
            &mut line,
            format_args!(
                "  NGR: {:>6.3}    | Post SIMM: {:>10.2}  Schedule: {:>10.2}  Diff: {:>+10.2} ({})",
                self.im_schedule_report.ngr,
                c.post_simm_im,
                c.post_schedule_im,
                c.post_simm_minus_schedule,
                tag(c.post_simm_is_lower)
            ),
        );
        sep(&mut out, '-');
        put(
            &mut out,
            &mut line,
            format_args!("[2] CSA COLLATERAL ACCOUNT & PYKHTIN-ROSEN EULER XVA ALLOCATION"),
        );
        put(
            &mut out,
            &mut line,
            format_args!(
                "  Netting Set XVA | CVA:{:>8.2} DVA:{:>8.2} FCA:{:>7.2} FBA:{:>7.2} Tot:{:>+9.2}",
                ns.cva, ns.dva, ns.fca, ns.fba, ns.total_xva
            ),
        );
        put(
            &mut out,
            &mut line,
            format_args!(
                "  Collateralized  | Peak EPE:{pe:>10.2}  Peak ENE:{ne:>10.2}  MaxAllocErr:{:>8.2e}",
                self.xva_conservation.max_abs_diff
            ),
        );
        for (l, a) in self
            .trade_labels
            .iter()
            .zip(&self.xva_allocation.trade_allocations)
        {
            put(
                &mut out,
                &mut line,
                format_args!(
                    "    {l:<20} CVA:{:>+8.2} DVA:{:>+8.2} FCA:{:>+7.2} FBA:{:>+7.2} Tot:{:>+8.2}",
                    a.cva, a.dva, a.fca, a.fba, a.total_xva
                ),
            );
        }
        sep(&mut out, '-');
        put(
            &mut out,
            &mut line,
            format_args!("[3] COMPUTATION-GRAPH REVERSE-MODE AAD XVA GREEKS (CgXvaEngine)"),
        );
        put(
            &mut out,
            &mut line,
            format_args!(
                "  CG Valuation    | CVA:{:>8.2} DVA:{:>8.2} FCA:{:>7.2} MVA:{:>7.2} Tot:{:>+9.2}",
                cg.cva, cg.dva, cg.fca, cg.mva, cg.total_xva
            ),
        );
        put(
            &mut out,
            &mut line,
            format_args!(
                "  IR Delta (1bp)  | USD:{:>+9.2} EUR:{:>+9.2} | FX Delta:{:>+10.2} | TapeOps:{}",
                dv.first().copied().unwrap_or(0.0),
                dv.get(1).copied().unwrap_or(0.0),
                self.cg_fx_delta(),
                self.cg_xva_report.tape_ops
            ),
        );
        put(
            &mut out,
            &mut line,
            format_args!(
                "  Credit/Funding  | Cpty CS01:{:>+8.2} | FundBorr(1bp):{:>+7.2} Lend:{:>+7.2} IM:{:>+6.2}",
                self.cg_cpty_cs01_1bp(),
                self.cg_funding_borrow_1bp(),
                self.cg_funding_lend_1bp(),
                self.cg_im_funding_1bp()
            ),
        );
        sep(&mut out, '-');
        put(
            &mut out,
            &mut line,
            format_args!("[4] MULTICURVE DAG / P&L EXPLAIN / ZERO-TO-PAR / MARKET RISK BACKTEST"),
        );
        put(
            &mut out,
            &mut line,
            format_args!(
                "  DAG NPV:{:>+11.2} | CleanPnL:{:>+10.2} Delta:{:>+10.2} Gamma:{:>+9.2} Unexp:{:>+8.2}",
                self.dag_total_npv,
                p.full_reval_clean_pnl,
                p.first_order_delta_pnl,
                p.second_order_gamma_pnl,
                p.unexplained_pnl
            ),
        );
        put(
            &mut out,
            &mut line,
            format_args!(
                "  Zero->Par ({}p)  | CondInf:{:>6.2} ZeroDV01:{z_sum:>+9.2} ParDV01:{p_sum:>+9.2} RTErr:{:>7.1e}",
                z.dim, z.condition_number_inf, z.round_trip_max_error
            ),
        );
        put(
            &mut out,
            &mut line,
            format_args!(
                "  VaR/ES Backtest | Zone:{:<5?} Mult:{:.2}x Exc:{:>2}/{} Kupiec p:{:.3} CC p:{:.3} Z2:{:>+6.3}",
                bt.basel.zone,
                bt.basel.capital_multiplier,
                bt.exceptions,
                bt.observations,
                bt.kupiec.p_value,
                bt.christoffersen.p_value_cc,
                bt.acerbi_szekely.map_or(0.0, |a| a.z2)
            ),
        );
        put(
            &mut out,
            &mut line,
            format_args!(
                "  SIMM Backtest   | CallExc:{:>2}/{} PostExc:{:>2}/{} | VaR99:{:>9.2} ES99:{:>9.2}",
                sb.call_exceptions,
                sb.observations,
                sb.post_exceptions,
                sb.observations,
                self.benchmark_var_99,
                self.benchmark_es_99
            ),
        );
        sep(&mut out, '-');
        put(
            &mut out,
            &mut line,
            format_args!(
                "[5] LIVE STRUCTURED DESK QUOTES (DSF / RPA / DATED BOND REPO / PAIRWISE VARSWAP)"
            ),
        );
        put(
            &mut out,
            &mut line,
            format_args!(
                "  DSF 2Y Recv     | DiscPx:{:>8.4} LgmPx:{:>8.4} CvxAdj:{:>+8.5} SwapPV:{:>+9.2}",
                sq.dsf_discounting.quoted_price,
                sq.dsf_lgm.quoted_price,
                sq.dsf_lgm.convexity_adjustment * 100.0,
                sq.dsf_lgm.swap_pv
            ),
        );
        put(
            &mut out,
            &mut line,
            format_args!(
                "  RPA 2Y Swap     | NPV:{:>+10.2} ProtPV:{:>9.2} FeePV:{:>9.2} FairFee:{:>6.2}bp",
                rpa.npv,
                rpa.protection_leg_npv,
                rpa.fee_leg_npv,
                rpa.fair_fee_rate.unwrap_or(0.0) * 1e4
            ),
        );
        put(
            &mut out,
            &mut line,
            format_args!(
                "  Bond Repo 3M    | DiscNPV:{:>+9.2} FwdClean:{:>7.3} ImpRepo:{:>6.3}% Spec:{:>+6.2}bp",
                br.net_npv,
                br.forward_bond_clean_price,
                br.implied_repo_rate.unwrap_or(0.0) * 100.0,
                br.specialness_spread_over_ois.unwrap_or(0.0) * 1e4
            ),
        );
        put(
            &mut out,
            &mut line,
            format_args!(
                "  Pairwise VarSwp | NPV:{:>+10.2} FairK:{:>6.2}% ImpRho:{:>+6.3} Obs:{}/{}",
                pv.npv,
                pv.fair_basket_strike * 100.0,
                pv.implied_pairwise_correlation,
                pv.realized_observations,
                pv.total_observations
            ),
        );
        sep(&mut out, '=');
        ensure(
            out.is_ascii(),
            "rendered frame must be strictly plain ASCII",
        )?;
        Ok(out)
    }
}

/// Headless & interactive institutional OREA risk/XVA/margin/structured workstation.
pub struct InstitutionalOreaDesk {
    dag: MultiCurvePortfolioDag,
    base_market: MultiCurveMarketSnapshot,
    expected_layout: RiskFactorLayout,
    trades: Vec<MultiCurveTrade>,
    scenario: ScenarioKind,
    amc_config: CamAmcCubeConfig,
    cg_config: CgXvaConfig,
    exposure_times: Vec<f64>,
    collateral_config: CollateralAccountConfig<f64>,
    base_cpty_hazard: f64,
    base_own_hazard: f64,
    funding_spec: BilateralFundingSpec<f64>,
    im_funding_spread: f64,
    last_snapshot: Option<InstitutionalOreaSnapshot>,
}

impl Default for InstitutionalOreaDesk {
    fn default() -> Self {
        Self::new()
    }
}

impl InstitutionalOreaDesk {
    /// Construct the default USD/EUR Institutional OREA workstation.
    pub fn new() -> Self {
        let base_market = build_default_orea_market(DEFAULT_REF_DATE);
        let expected_layout = base_market.risk_factor_layout();
        Self {
            dag: MultiCurvePortfolioDag::new(),
            base_market,
            expected_layout,
            trades: build_default_orea_portfolio(DEFAULT_REF_DATE),
            scenario: ScenarioKind::Normal,
            amc_config: CamAmcCubeConfig::default()
                .with_paths(64, 32)
                .with_seeds(0x2026_1510, 0x2026_1511)
                .with_path_generator(CamPathGenerator::PhiloxAntithetic)
                .with_value_mode(CamCubeValueMode::UndiscountedDomesticMtm)
                .with_regression(CamAmcBasisKind::Chebyshev, 2, 1e-6),
            cg_config: CgXvaConfig::default()
                .with_paths(64)
                .with_seed(0x2026_1512)
                .with_path_generator(CamPathGenerator::PhiloxAntithetic)
                .with_mpor_years(10.0 / 252.0),
            exposure_times: vec![0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 2.00],
            collateral_config: CollateralAccountConfig::zero_threshold(10.0 / 252.0)
                .with_thresholds(25_000.0, 25_000.0)
                .with_mtas(5_000.0, 5_000.0)
                .with_accrual_rate(0.0445),
            base_cpty_hazard: 0.020,
            base_own_hazard: 0.012,
            funding_spec: BilateralFundingSpec {
                lgd_counterparty: 0.60,
                lgd_own: 0.60,
                funding_borrow_spread: 0.0080,
                funding_lend_spread: 0.0030,
                collateral_pay_spread: 0.0015,
                collateral_rec_spread: 0.0010,
                close_out: XvaCloseOutConvention::RiskFree,
            },
            im_funding_spread: 0.0040,
            last_snapshot: None,
        }
    }

    pub fn with_scenario(scenario: ScenarioKind) -> Self {
        let mut d = Self::new();
        d.set_scenario(scenario);
        d
    }
    pub fn with_amc_config(mut self, cfg: CamAmcCubeConfig) -> Self {
        self.amc_config = cfg;
        self.last_snapshot = None;
        self
    }
    pub fn with_cg_config(mut self, cfg: CgXvaConfig) -> Self {
        self.cg_config = cfg;
        self.last_snapshot = None;
        self
    }
    pub fn with_collateral_config(mut self, cfg: CollateralAccountConfig<f64>) -> Self {
        self.collateral_config = cfg;
        self.last_snapshot = None;
        self
    }
    pub fn scenario(&self) -> ScenarioKind {
        self.scenario
    }
    pub fn set_scenario(&mut self, scenario: ScenarioKind) {
        if self.scenario != scenario {
            self.scenario = scenario;
            self.last_snapshot = None;
        }
    }
    pub fn base_market(&self) -> &MultiCurveMarketSnapshot {
        &self.base_market
    }
    pub fn base_market_mut(&mut self) -> &mut MultiCurveMarketSnapshot {
        self.last_snapshot = None;
        &mut self.base_market
    }
    pub fn trades(&self) -> &[MultiCurveTrade] {
        &self.trades
    }
    pub fn snapshot(&self) -> Option<&InstitutionalOreaSnapshot> {
        self.last_snapshot.as_ref()
    }
    pub fn scenario_market(&self) -> MultiCurveMarketSnapshot {
        apply_scenario_shock(&self.base_market, self.scenario)
    }

    /// Evaluate the active scenario and cache the validated [`InstitutionalOreaSnapshot`].
    pub fn evaluate(&mut self) -> Result<InstitutionalOreaSnapshot, InstitutionalOreaError> {
        let snap = self.evaluate_market(&self.scenario_market())?;
        self.last_snapshot = Some(snap.clone());
        Ok(snap)
    }
    /// Evaluate an explicit [`MultiCurveMarketSnapshot`] through all five desk engines.
    pub fn evaluate_market(
        &mut self,
        market: &MultiCurveMarketSnapshot,
    ) -> Result<InstitutionalOreaSnapshot, InstitutionalOreaError> {
        let mut dag = std::mem::take(&mut self.dag);
        let res = self.eval_with_dag(&mut dag, market);
        self.dag = dag;
        res
    }
    /// Render a deterministic plain-ASCII workstation frame without mutating state.
    pub fn render_frame(&self) -> Result<String, InstitutionalOreaError> {
        if let Some(snap) = &self.last_snapshot {
            return snap.render_frame();
        }
        let mut scratch = MultiCurvePortfolioDag::new();
        self.eval_with_dag(&mut scratch, &self.scenario_market())?
            .render_frame()
    }

    fn eval_with_dag(
        &self,
        dag: &mut MultiCurvePortfolioDag,
        market: &MultiCurveMarketSnapshot,
    ) -> Result<InstitutionalOreaSnapshot, InstitutionalOreaError> {
        ensure(
            market.risk_factor_layout() == self.expected_layout,
            "market layout mismatch",
        )?;
        validate_market_parameters(market)?;

        let (cpty_h, own_h, fspec, stress_mult) = self.scenario_risk_params();
        let same = snapshot_factor_vector(market) == snapshot_factor_vector(&self.base_market);
        let pnl_base = if self.scenario == ScenarioKind::Normal || same {
            apply_daily_rewind(market)
        } else {
            self.base_market.clone()
        };

        let pnl_explain =
            PnlExplainEngine::new().explain_clean(dag, &self.trades, &pnl_base, market)?;
        let target = dag.evaluate_with_quote_hessian(&self.trades, market)?;
        let usd_grp = dag.cached_curve_group(0).ok_or("missing USD curve group")?;
        let eur_grp = dag.cached_curve_group(1).ok_or("missing EUR curve group")?;
        let usd_disc = usd_grp
            .system
            .curves
            .first()
            .ok_or("missing USD OIS curve")?;
        let usd_proj = usd_grp.system.curves.get(1).unwrap_or(usd_disc);
        let eur_disc = eur_grp
            .system
            .curves
            .get(1)
            .or_else(|| eur_grp.system.curves.first())
            .ok_or("missing EUR curve")?;
        let zero_to_par = build_zero_to_par_summary(
            market.ref_date,
            &usd_grp.system,
            &target.quote_deltas,
            &target.layout,
        )?;

        let (d_rev, d_alp) = (market.ir_lgm_reversions[0], market.ir_lgm_alphas[0]);
        let (f_rev, f_alp) = (market.ir_lgm_reversions[1], market.ir_lgm_alphas[1]);
        let (fx_spot, fx_vol) = (market.fx_spots[0], market.fx_vols[0]);
        let (eq_spot, eq_vol) = (market.eq_spots[0], market.eq_vols[0]);
        let corr = vec![
            vec![1.0, market.correlations[0], market.correlations[1]],
            vec![market.correlations[0], 1.0, market.correlations[2]],
            vec![market.correlations[1], market.correlations[2], 1.0],
        ];
        let ir_usd = IrLgm1fParametrization::from_lgm_constant(d_rev, d_alp)?;
        let ir_eur = IrLgm1fParametrization::from_lgm_constant(f_rev, f_alp)?;
        let fx_comp = FxBsComponent::constant(fx_spot, fx_vol)?;
        let cam =
            CrossAssetModel::try_ir_fx(vec![ir_usd.clone(), ir_eur], vec![fx_comp], corr.clone())?;

        let (trade_labels, cam_trades, cg_trades) = build_shared_netting_set_trades();
        let sets: Vec<_> = cam_trades.into_iter().map(|t| vec![t]).collect();
        let cam_mkt = CamMarketData::from_ir_curves(vec![usd_disc, eur_disc]);
        let amc = CrossAssetAmcCubeEngine::new(self.amc_config.clone()).simulate_cube(
            &cam,
            &cam_mkt,
            &sets,
            &self.exposure_times,
        )?;
        let undisc_owned;
        let undisc = match amc.value_mode {
            CamCubeValueMode::UndiscountedDomesticMtm => &amc.cube,
            CamCubeValueMode::NumeraireDeflatedDomestic => {
                undisc_owned = amc.undiscounted_cube();
                &undisc_owned
            }
        };
        let trade_cubes = split_single_slice_trade_cubes(undisc)?;
        let mut col_cfg = self.collateral_config.clone();
        col_cfg.accrual_rate = (-usd_disc.discount_factor(1.0).ln()).clamp(0.0, 0.25);
        let col_sim = simulate_collateral_account_from_trade_cubes(&trade_cubes, &col_cfg)?;
        let dfs: Vec<f64> = self
            .exposure_times
            .iter()
            .map(|&t| usd_disc.discount_factor(t))
            .collect();
        let decay = |h: f64| -> Vec<f64> {
            self.exposure_times
                .iter()
                .map(|&t| (-h * t).exp())
                .collect()
        };
        let xva_allocation = try_allocate_netting_set_xva(
            &trade_cubes,
            Some(&col_sim.collateral_cube),
            &dfs,
            &decay(cpty_h),
            &decay(own_h),
            1.0 - fspec.lgd_counterparty,
            1.0 - fspec.lgd_own,
            &fspec,
            XvaAllocationMethod::MarginalPykhtinRosen,
        )?;
        let xva_conservation = check_xva_conservation(&xva_allocation);

        let cg_mkt = build_cg_market(
            market.ref_date,
            usd_disc,
            eur_disc,
            (d_rev, d_alp, f_rev, f_alp),
            (fx_spot, fx_vol),
            corr,
            (cpty_h, own_h),
            &fspec,
            self.im_funding_spread,
            col_cfg.threshold_call,
        );
        let cg_simd = CgXvaEngine::new(self.cg_config.clone()).try_compute_cg_xva_simd_aad_greeks(
            &cg_mkt,
            &cg_trades,
            &self.exposure_times,
        )?;
        let cg_xva_report = CgXvaSensitivityReport {
            valuation: cg_simd.valuation,
            cva_gradients: cg_simd.cva_gradients,
            total_xva_gradients: cg_simd.total_xva_gradients,
            tape_ops: cg_simd.diagnostics.peak_tape_ops,
        };

        let structured_quotes = evaluate_structured_quotes(
            market.ref_date,
            usd_disc,
            usd_proj,
            &ir_usd,
            (d_rev, d_alp),
            cpty_h,
            (eq_spot, eq_vol, market.correlations[0]),
        )?;
        let crif = build_crif_records(
            &target.quote_deltas,
            &target.layout,
            (fx_spot, eq_spot, eq_vol, cpty_h),
            structured_quotes.rpa_valuation.protection_leg_npv,
        );
        let fx_map = BTreeMap::from([("USD".into(), 1.0), ("EUR".into(), fx_spot)]);
        let simm_report =
            try_evaluate_crif_simm_portfolio(&crif, SimmVersion::V2_8, "USD", &fx_map)?;
        let sched = build_im_schedule_trades(
            &pnl_explain.trades,
            fx_spot,
            structured_quotes.rpa_valuation.npv,
            structured_quotes.pairwise_variance_swap.npv,
        );
        let im_schedule_report = try_evaluate_im_schedule(&sched)?;
        let simm_vs_schedule = compare_simm_and_schedule(&simm_report, &im_schedule_report);
        let (benchmark_var_99, benchmark_es_99, var_es_backtest, bilateral_simm_backtest) =
            run_market_risk_backtest(
                &target.quote_deltas,
                &target.layout,
                fx_spot,
                stress_mult,
                simm_report.call.total_im,
                simm_report.post.total_im,
            )?;

        let first = |v: Vec<Vec<f64>>| v.into_iter().next().unwrap_or_default();
        let snapshot = InstitutionalOreaSnapshot {
            ref_date: market.ref_date,
            scenario: self.scenario,
            crif_record_count: crif.len(),
            simm_report,
            im_schedule_report,
            simm_vs_schedule,
            exposure_times: self.exposure_times.clone(),
            trade_labels,
            expected_collateral_balance: first(col_sim.expected_collateral_balance),
            collateralized_epe: first(col_sim.expected_positive_exposure),
            collateralized_ene: first(col_sim.expected_negative_exposure),
            xva_allocation,
            xva_conservation,
            cg_xva_report,
            dag_total_npv: target.total_npv,
            dag_curve_groups_rebuilt: target.last_curve_groups_rebuilt,
            dag_trades_recomputed: target.last_trades_recomputed,
            pnl_explain,
            zero_to_par,
            var_es_backtest,
            bilateral_simm_backtest,
            benchmark_var_99,
            benchmark_es_99,
            structured_quotes,
        };
        snapshot.validate()?;
        Ok(snapshot)
    }

    fn scenario_risk_params(&self) -> (f64, f64, BilateralFundingSpec<f64>, f64) {
        let mut spec = self.funding_spec;
        let (cb, ob, fb, mult) = match self.scenario {
            ScenarioKind::Normal => (0.0, 0.0, 0.0, 1.00),
            ScenarioKind::RatesPlus50Bp => (0.0010, 0.0005, 0.0005, 1.25),
            ScenarioKind::CurveInversion => (0.0020, 0.0010, 0.0010, 1.30),
            ScenarioKind::EquityCrashMinus15Pct => (0.0040, 0.0020, 0.0020, 1.55),
            ScenarioKind::CreditWideningPlus100Bp => (0.0100, 0.0050, 0.0050, 1.40),
            ScenarioKind::StagflationPlus150Bp => (0.0075, 0.0035, 0.0035, 1.75),
        };
        spec.funding_borrow_spread += fb;
        (
            self.base_cpty_hazard + cb,
            self.base_own_hazard + ob,
            spec,
            mult,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn build_cg_market(
    as_of: Date,
    usd_disc: &dyn YieldTermStructure<f64>,
    eur_disc: &dyn YieldTermStructure<f64>,
    (d_rev, d_alp, f_rev, f_alp): (f64, f64, f64, f64),
    (fx_spot, fx_vol): (f64, f64),
    corr: Vec<Vec<f64>>,
    (cpty_h, own_h): (f64, f64),
    fspec: &BilateralFundingSpec<f64>,
    im_spread: f64,
    csa_threshold: f64,
) -> CgXvaMarketInputs<f64> {
    let ps = vec![0.5, 1.0, 2.0];
    let zc = |ccy: &str, c: &dyn YieldTermStructure<f64>| CgXvaZeroCurveSpec {
        ccy: ccy.into(),
        pillar_times: ps.clone(),
        zero_rates: ps.iter().map(|&t| -c.discount_factor(t).ln() / t).collect(),
    };
    let hc = |r: f64, mult: f64| CgXvaHazardCurveSpec {
        pillar_times: vec![1.0, 2.0],
        hazard_rates: vec![r, r * mult],
    };
    CgXvaMarketInputs {
        reference_date: as_of,
        zero_curves: vec![zc("USD", usd_disc), zc("EUR", eur_disc)],
        ir_reversions: vec![d_rev, f_rev],
        ir_vols: vec![d_alp, f_alp],
        fx_spots: vec![fx_spot],
        fx_vols: vec![fx_vol],
        correlation: corr,
        cpty_hazard: hc(cpty_h, 1.08),
        own_hazard: hc(own_h, 1.05),
        lgd_counterparty: fspec.lgd_counterparty,
        lgd_own: fspec.lgd_own,
        funding_borrow_spread: fspec.funding_borrow_spread,
        funding_lend_spread: fspec.funding_lend_spread,
        im_funding_spread: im_spread,
        csa_threshold: Some(csa_threshold),
    }
}

fn validate_market_parameters(m: &MultiCurveMarketSnapshot) -> Result<(), InstitutionalOreaError> {
    ensure(
        m.curve_groups.len() >= 2
            && m.ir_lgm_reversions.len() >= 2
            && m.ir_lgm_alphas.len() >= 2
            && !m.fx_spots.is_empty()
            && !m.fx_vols.is_empty()
            && !m.eq_spots.is_empty()
            && !m.eq_vols.is_empty()
            && m.correlations.len() >= 3,
        "market snapshot missing required USD/EUR/FX/EQ parameters",
    )?;
    ensure(
        fin(&[m.fx_spots[0], m.fx_vols[0], m.eq_spots[0], m.eq_vols[0]])
            && m.fx_spots[0] > 0.0
            && m.fx_vols[0] > 0.0
            && m.eq_spots[0] > 0.0
            && m.eq_vols[0] > 0.0
            && m.correlations
                .iter()
                .all(|c| c.is_finite() && c.abs() < 1.0),
        "market snapshot contains invalid or non-finite parameters",
    )
}

fn split_single_slice_trade_cubes(
    c: &NpvCube<f64>,
) -> Result<Vec<NpvCube<f64>>, InstitutionalOreaError> {
    let sl = c
        .times
        .len()
        .checked_mul(c.n_paths)
        .ok_or("NpvCube slice overflow")?;
    (0..c.n_netting_sets)
        .map(|ns| {
            let data = c
                .data
                .get(ns * sl..(ns + 1) * sl)
                .ok_or("NpvCube slice out of bounds")?
                .to_vec();
            Ok(NpvCube {
                n_netting_sets: 1,
                times: c.times.clone(),
                n_paths: c.n_paths,
                data,
            })
        })
        .collect()
}

fn check_xva_conservation(a: &NettingSetXvaAllocationReport<f64>) -> OreaXvaConservationCheck {
    let s = |f: fn(&TradeXvaAllocation<f64>) -> f64| a.trade_allocations.iter().map(f).sum::<f64>();
    let (cva_diff, dva_diff) = (
        s(|t| t.cva) - a.netting_set_xva.cva,
        s(|t| t.dva) - a.netting_set_xva.dva,
    );
    let (fca_diff, fba_diff) = (
        s(|t| t.fca) - a.netting_set_xva.fca,
        s(|t| t.fba) - a.netting_set_xva.fba,
    );
    let max_abs_diff = cva_diff
        .abs()
        .max(dva_diff.abs())
        .max(fca_diff.abs())
        .max(fba_diff.abs());
    OreaXvaConservationCheck {
        cva_diff,
        dva_diff,
        fca_diff,
        fba_diff,
        max_abs_diff,
    }
}

fn build_zero_to_par_summary(
    as_of: Date,
    usd: &MultiCurveSystem,
    qd: &[f64],
    layout: &RiskFactorLayout,
) -> Result<OreaZeroToParSummary, InstitutionalOreaError> {
    let dc = DayCounter::Act365Fixed;
    let (y1, y2) = (
        as_of.add_period(Period::Years(1), false),
        as_of.add_period(Period::Years(2), false),
    );
    let ois = |e| ParCurveInstrument::ois(0, as_of, e, Frequency::Annual, dc.clone());
    let irs = |e| {
        ParCurveInstrument::dual_curve_irs(
            1,
            0,
            as_of,
            e,
            Frequency::Annual,
            dc.clone(),
            Frequency::Quarterly,
            dc.clone(),
            dc.clone(),
        )
    };
    let conv = ZeroToParConverter::from_multicurve_system(
        usd,
        &[ois(y1), ois(y2), irs(y1), irs(y2)],
        ParJacobianRegularization::default(),
    )?;
    let par_ref: Vec<f64> = qd
        .get(layout.curve_quote_range(0))
        .ok_or("missing USD deltas")?
        .iter()
        .map(|&d| d * 1e-4)
        .collect();
    let zero_dv01_1bp = conv.convert_par_to_zero(&par_ref)?;
    let par_dv01_1bp = conv.convert_zero_to_par(&zero_dv01_1bp)?;
    let round_trip_max_error = par_dv01_1bp
        .iter()
        .zip(&par_ref)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    Ok(OreaZeroToParSummary {
        dim: conv.dim(),
        condition_number_inf: conv.condition_number_inf(),
        base_par_rates: conv.base_par_rates().to_vec(),
        zero_dv01_1bp,
        par_dv01_1bp,
        round_trip_max_error,
    })
}

fn evaluate_structured_quotes(
    as_of: Date,
    usd_disc: &dyn YieldTermStructure<f64>,
    usd_proj: &dyn YieldTermStructure<f64>,
    ir_usd: &IrLgm1fParametrization<f64>,
    (dom_rev, dom_alpha): (f64, f64),
    cpty_hazard: f64,
    (eq_spot, eq_vol, corr_hint): (f64, f64, f64),
) -> Result<OreaStructuredQuotes, InstitutionalOreaError> {
    let dc = DayCounter::Act365Fixed;
    let cal = BitsetCalendar::null_calendar();
    let bdc = BusinessDayConvention::Unadjusted;
    let add_m = |n: i32| as_of.add_period(Period::Months(n), false);

    let dd = add_m(3);
    let dsf = DeliverableSwapFuture::from_vanilla_terms(
        dd,
        dd.add_period(Period::Years(2), false),
        Some(dd.add_days(-2)),
        100_000.0,
        100_000.0,
        0.0450,
        Period::Months(6),
        Period::Months(3),
        &dc,
        &dc,
        &cal,
        bdc,
        0.0,
        true,
    )?;
    let dsf_discounting = dsf.price_discounting(as_of, usd_disc, usd_proj, &dc)?;
    let dsf_lgm = dsf.price_with_lgm(as_of, usd_disc, usd_proj, &dc, ir_usd)?;

    let rpa_fix: Vec<Date> = (0..=4).map(|k| add_m(6 * k)).collect();
    let rpa_flt: Vec<Date> = (0..=8).map(|k| add_m(3 * k)).collect();
    let rpa = RiskParticipationAgreement::vanilla_swap(
        &rpa_fix,
        &rpa_flt,
        &rpa_flt,
        1_000_000.0,
        0.0450,
        0.0,
        true,
        0.0025,
        true,
        0.50,
        0.40,
        as_of,
        add_m(24),
        true,
        dc.clone(),
    )?;
    let cred = SurvivalProbabilityCurve::try_new(
        as_of,
        vec![1.0, 2.0, 5.0],
        vec![cpty_hazard, cpty_hazard * 1.05, cpty_hazard * 1.10],
    )?;
    let rpa_m = RpaModel::HullWhite1F {
        mean_reversion: dom_rev,
        volatility: dom_alpha,
    };
    let rpa_valuation = try_price_rpa(
        &rpa,
        usd_disc,
        usd_proj,
        &cred,
        &rpa_m,
        &RpaEngineConfig::default(),
    )?;

    let bond = DatedFixedBondSpec::from(FixedRateBondSpec::new(
        as_of,
        as_of.add_period(Period::Years(5), false),
        0.0450,
        Frequency::Semiannual,
        100.0,
        Arc::new(cal),
        bdc,
        dc.clone(),
    ));
    let repo_rate = ((-usd_disc.discount_factor(1.0).ln()).clamp(0.002, 0.25) - 0.0015).max(0.001);
    let repo_curve = FlatForwardCurve::new(as_of, repo_rate);
    let pc = RepoPurchaseCash::FromCollateralAndHaircut {
        haircut: 0.0,
        historical_start_dirty_price: None,
    };
    let repo = DatedBondRepo::try_from_spec(
        &bond,
        as_of,
        add_m(3),
        10_000.0,
        pc,
        BondRepoRate::Fixed(repo_rate),
        dc.clone(),
        true,
    )?;
    let empty = BTreeMap::new();
    let rmkt = BondRepoMarket {
        bond_discount_curve: usd_disc,
        bond_curve_dc: &dc,
        repo_discount_curve: &repo_curve,
        repo_curve_dc: &dc,
        ois_discount_curve: Some((usd_disc, &dc)),
        floating_projection_curve: None,
        historical_rate_fixings: &empty,
    };
    let bond_repo_discounting = repo.price_discounting(&rmkt)?;
    let bond_repo_accrual = repo.price_accrual(&rmkt)?;

    let d_prev = as_of.add_days(-30);
    let val_s: Vec<Date> = std::iter::once(d_prev).chain((0..5).map(add_m)).collect();
    let lag_s: Vec<Date> = (0..6).map(add_m).collect();
    let settle = *lag_s.last().ok_or("empty pairwise schedule")?;
    let pv_swap = DatedPairwiseVarianceSwap::new(
        PairwisePosition::Long,
        0.20,
        0.22,
        0.185,
        25_000.0,
        25_000.0,
        50_000.0,
        val_s,
        lag_s,
        settle,
    )?;
    let fix1 = [(d_prev, eq_spot * 0.985), (as_of, eq_spot)];
    let fix2 = [(d_prev, eq_spot * 1.012), (as_of, eq_spot * 1.020)];
    let pv_mkt = PairwiseVarianceSwapMarket {
        forward_vol_1: PairwiseForwardVolSource::ConstantVol(eq_vol),
        forward_vol_2: PairwiseForwardVolSource::ConstantVol((eq_vol * 1.12).clamp(0.05, 1.5)),
        basket_forward_vol: None,
        correlation: (0.45 + 0.25 * corr_hint).clamp(-0.95, 0.95),
        fixings_1: &fix1,
        fixings_2: &fix2,
        spot_1: Some(eq_spot),
        spot_2: Some(eq_spot * 1.020),
    };
    let pairwise_variance_swap = pv_swap.price_details(as_of, usd_disc, &dc, &pv_mkt)?;
    Ok(OreaStructuredQuotes {
        dsf_discounting,
        dsf_lgm,
        rpa_valuation,
        bond_repo_discounting,
        bond_repo_accrual,
        pairwise_variance_swap,
    })
}

fn build_crif_records(
    qd: &[f64],
    l: &RiskFactorLayout,
    (fx, eq, vol, hz): (f64, f64, f64, f64),
    rpa_pv: f64,
) -> Vec<CrifRecord<f64>> {
    use CrifRiskType as R;
    use SimmProductClass as P;
    let q = |i: usize| qd.get(i).copied().unwrap_or(0.0);
    let c = |g, k| q(l.curve_quote_index(g, k)) * 1e-4;
    let (e0, e1, xccy) = (c(1, 0) / fx, c(1, 1) / fx, c(1, 2) + c(1, 3));
    let (fxd, fxv) = (
        q(l.fx_spot_index(0)) * fx * 0.01,
        q(l.fx_vol_index(0)) * 0.01,
    );
    let (cs01, eqd, eqv) = (
        (rpa_pv / hz.max(0.002)) * 1e-4,
        450.0 * (eq / 100.0),
        12_500.0 * (vol / 0.20),
    );
    #[rustfmt::skip]
    let rows = [
        ("T_USD_IRS", P::RatesFx, R::IRCurve,   "USD",     "1",  "1y", "OIS",     "USD", c(0, 0)),
        ("T_USD_IRS", P::RatesFx, R::IRCurve,   "USD",     "1",  "2y", "OIS",     "USD", c(0, 1)),
        ("T_USD_IRS", P::RatesFx, R::IRCurve,   "USD",     "1",  "1y", "Libor3m", "USD", c(0, 2)),
        ("T_USD_IRS", P::RatesFx, R::IRCurve,   "USD",     "1",  "2y", "Libor3m", "USD", c(0, 3)),
        ("T_EUR_IRS", P::RatesFx, R::IRCurve,   "EUR",     "1",  "1y", "OIS",     "EUR", e0),
        ("T_EUR_IRS", P::RatesFx, R::IRCurve,   "EUR",     "1",  "2y", "OIS",     "EUR", e1),
        ("T_XCCY",    P::RatesFx, R::XCcyBasis, "EUR",     "",   "",   "",        "USD", xccy),
        ("T_FX_FWD",  P::RatesFx, R::FX,        "EUR",     "",   "",   "",        "USD", fxd),
        ("T_FX_OPT",  P::RatesFx, R::FXVol,     "EURUSD",  "",   "1y", "",        "USD", fxv),
        ("T_RPA",     P::Credit,  R::CreditQ,   "CORP_IG", "2",  "2y", "",        "USD", cs01),
        ("T_EQ_VAR",  P::Equity,  R::Equity,    "SPX_EQ",  "11", "",   "",        "USD", eqd),
        ("T_EQ_VAR",  P::Equity,  R::EquityVol, "SPX_EQ",  "11", "1y", "",        "USD", eqv),
    ];
    rows.into_iter()
        .map(|(t, pc, rt, qu, b, l1, l2, cc, a)| CrifRecord::new(t, pc, rt, qu, b, l1, l2, cc, a))
        .collect()
}

fn build_im_schedule_trades(
    rows: &[TradePnlExplainRow],
    fx: f64,
    rpa_npv: f64,
    pvar_npv: f64,
) -> Vec<ImScheduleTrade<f64>> {
    use ImScheduleAssetClass as A;
    let pv = |i: usize| rows.get(i).map_or(0.0, |r| r.attribution.target_clean_npv);
    #[rustfmt::skip]
    let specs = [
        ("T_USD_IRS", A::Rates,  1_000_000.0,      pv(0),    1.5),
        ("T_EUR_IRS", A::Rates,    900_000.0 * fx, pv(1),    1.5),
        ("T_FX_FWD",  A::Fx,       800_000.0 * fx, pv(2),    1.5),
        ("T_FX_OPT",  A::Fx,     1_000_000.0,      pv(3),    1.5),
        ("T_RPA",     A::Credit,   500_000.0,      rpa_npv,  2.0),
        ("T_EQ_VAR",  A::Equity,   250_000.0,      pvar_npv, 0.5),
    ];
    specs
        .into_iter()
        .map(
            |(id, asset_class, notional, present_value, maturity_years)| ImScheduleTrade {
                trade_id: id.into(),
                asset_class,
                notional,
                present_value,
                maturity_years,
            },
        )
        .collect()
}

fn sample_normals(seed: u64, n: usize, scale: f64) -> Vec<f64> {
    let rng = PhiloxRng::new(seed);
    (0..n.div_ceil(4))
        .flat_map(|b| rng.normal4(b as u64, 0).map(|z| scale * z))
        .take(n)
        .collect()
}

fn run_market_risk_backtest(
    qd: &[f64],
    l: &RiskFactorLayout,
    fx_spot: f64,
    stress_mult: f64,
    call_simm: f64,
    post_simm: f64,
) -> Result<
    (
        f64,
        f64,
        MarketRiskBacktestReport,
        BilateralSimmBacktestSummary,
    ),
    InstitutionalOreaError,
> {
    let ir_dv01: f64 = qd
        .iter()
        .take(l.total_curve_quotes)
        .map(|&d| (d * 1e-4).abs())
        .sum();
    let fx_1pct = qd.get(l.fx_spot_index(0)).copied().unwrap_or(0.0).abs() * fx_spot * 0.01;
    let sigma = ((ir_dv01 * 5.0).hypot(fx_1pct * 0.65)).max(1_000.0);
    let base = sample_normals(0x2026_2500, BACKTEST_DAYS, sigma);
    let real = sample_normals(0x2026_2501, BACKTEST_DAYS, sigma * stress_mult);
    let bt = MarketRiskBacktester::new(0.99, 0.0)?;
    let (v99, e99) = bt.benchmark_var_and_es(&base, BacktestBenchmarkKind::HistoricalSimulation)?;
    let var_es = bt.backtest_var_and_es_scalar(
        &real,
        v99,
        e99,
        BacktestBenchmarkKind::HistoricalSimulation,
    )?;
    let ten_day: Vec<f64> = real.iter().map(|&p| p * 10.0_f64.sqrt()).collect();
    let simm_bt = bt.backtest_bilateral_simm_scalar(&ten_day, call_simm, post_simm)?;
    Ok((v99, e99, var_es, simm_bt))
}

fn shift_quotes(m: &mut MultiCurveMarketSnapshot, rate_shift: f64, basis_shift: f64) {
    for g in &mut m.curve_groups {
        for (inst, q) in g.instruments.iter().zip(g.quotes.iter_mut()) {
            match inst {
                MultiCurveInstrument::Deposit { .. }
                | MultiCurveInstrument::Fra { .. }
                | MultiCurveInstrument::OisSwap { .. }
                | MultiCurveInstrument::DiscountedIrs { .. } => *q += rate_shift,
                MultiCurveInstrument::OvernightFuture { .. } => *q -= rate_shift * 100.0,
                MultiCurveInstrument::XccyBasisFloat { .. }
                | MultiCurveInstrument::TenorBasis { .. } => *q += basis_shift,
                MultiCurveInstrument::Custom { .. } => {}
            }
        }
    }
}

fn twist_quotes(m: &mut MultiCurveMarketSnapshot) {
    let as_of = m.ref_date;
    for g in &mut m.curve_groups {
        for (inst, q) in g.instruments.iter().zip(g.quotes.iter_mut()) {
            let tenor_shift = |end: Date| {
                let yrs = (end - as_of) as f64 / 365.0;
                if yrs <= 1.25 {
                    0.0100
                } else if yrs <= 2.5 {
                    0.0040
                } else {
                    -0.0025
                }
            };
            match inst {
                MultiCurveInstrument::Deposit { end, .. }
                | MultiCurveInstrument::Fra {
                    fixing_end: end, ..
                }
                | MultiCurveInstrument::OisSwap { end, .. }
                | MultiCurveInstrument::DiscountedIrs { end, .. } => *q += tenor_shift(*end),
                MultiCurveInstrument::OvernightFuture { .. } => *q -= 1.0,
                MultiCurveInstrument::XccyBasisFloat { .. }
                | MultiCurveInstrument::TenorBasis { .. }
                | MultiCurveInstrument::Custom { .. } => {}
            }
        }
    }
}

fn apply_scenario_shock(
    base: &MultiCurveMarketSnapshot,
    s: ScenarioKind,
) -> MultiCurveMarketSnapshot {
    let mut m = base.clone();
    match s {
        ScenarioKind::Normal => {}
        ScenarioKind::RatesPlus50Bp => shift_quotes(&mut m, 0.0050, 0.0),
        ScenarioKind::CurveInversion => twist_quotes(&mut m),
        ScenarioKind::EquityCrashMinus15Pct => {
            m.eq_spots.iter_mut().for_each(|x| *x *= 0.85);
            m.eq_vols.iter_mut().for_each(|x| *x *= 1.35);
            m.fx_spots.iter_mut().for_each(|x| *x *= 0.97);
            m.fx_vols.iter_mut().for_each(|x| *x *= 1.20);
            m.ir_lgm_alphas.iter_mut().for_each(|x| *x *= 1.15);
        }
        ScenarioKind::CreditWideningPlus100Bp => {
            shift_quotes(&mut m, 0.0, -0.0010);
            m.fx_vols.iter_mut().for_each(|x| *x += 0.015);
        }
        ScenarioKind::StagflationPlus150Bp => {
            shift_quotes(&mut m, 0.0100, -0.0008);
            m.eq_spots.iter_mut().for_each(|x| *x *= 0.92);
            m.eq_vols.iter_mut().for_each(|x| *x *= 1.25);
            m.fx_vols.iter_mut().for_each(|x| *x *= 1.15);
            m.ir_lgm_alphas.iter_mut().for_each(|x| *x *= 1.20);
        }
    }
    m
}

fn apply_daily_rewind(market: &MultiCurveMarketSnapshot) -> MultiCurveMarketSnapshot {
    let mut prev = market.clone();
    shift_quotes(&mut prev, -0.0002, 0.00005);
    prev.fx_spots.iter_mut().for_each(|x| *x *= 0.998);
    prev.eq_spots.iter_mut().for_each(|x| *x *= 0.995);
    prev.fx_vols
        .iter_mut()
        .for_each(|v| *v = (*v - 0.0015).max(0.01));
    prev.eq_vols
        .iter_mut()
        .for_each(|v| *v = (*v - 0.0025).max(0.02));
    prev
}

fn build_default_orea_market(as_of: Date) -> MultiCurveMarketSnapshot {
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
    let xccy = |n| MultiCurveInstrument::XccyBasisFloat {
        pillar_curve_idx: 1,
        proj_curve_idx: 0,
        start: as_of,
        end: y(n),
        frequency: Frequency::Semiannual,
        accrual_dc: dc.clone(),
        curve_dc: dc.clone(),
    };
    let usd = MultiCurveGroupSpec::new("USD_SOFR_3M", 2)
        .with_options(opts.clone())
        .with_instrument(ois(1), 0.0445)
        .with_instrument(ois(2), 0.0430)
        .with_instrument(irs(1), 0.0470)
        .with_instrument(irs(2), 0.0455);
    let eur = MultiCurveGroupSpec::new("EUR_ESTR_XCCY", 2)
        .with_options(opts)
        .with_instrument(ois(1), 0.0285)
        .with_instrument(ois(2), 0.0275)
        .with_instrument(xccy(1), -0.0022)
        .with_instrument(xccy(2), -0.0028);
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

fn build_default_orea_portfolio(as_of: Date) -> Vec<MultiCurveTrade> {
    let dc = DayCounter::Act365Fixed;
    let m18 = as_of.add_period(Period::Months(18), false);
    let irs = |id, cg, disc, proj, fx_i, n, r, ff, st| MultiCurveTrade::MultiCurveIrsSwap {
        id,
        curve_group: cg,
        disc_curve_idx: disc,
        proj_curve_idx: proj,
        fx_index: fx_i,
        notional: n,
        fixed_rate: r,
        start: as_of,
        end: m18,
        fixed_frequency: Frequency::Annual,
        float_frequency: ff,
        fixed_dc: dc.clone(),
        float_dc: dc.clone(),
        curve_dc: dc.clone(),
        swap_type: st,
    };
    vec![
        irs(
            1,
            0,
            0,
            1,
            None,
            1_000_000.0,
            0.0450,
            Frequency::Quarterly,
            SwapType::Payer,
        ),
        irs(
            2,
            1,
            1,
            0,
            Some(0),
            900_000.0,
            0.0295,
            Frequency::Semiannual,
            SwapType::Receiver,
        ),
        MultiCurveTrade::FxForward {
            id: 3,
            dom_curve_group: 0,
            dom_disc_curve_idx: 0,
            for_curve_group: 1,
            for_disc_curve_idx: 1,
            fx_index: 0,
            foreign_notional: 800_000.0,
            strike_rate: 1.095,
            maturity_date: m18,
            curve_dc: dc,
            long_foreign: true,
        },
        MultiCurveTrade::CcLgmFxOption {
            id: 4,
            dom_curve_group: 0,
            dom_disc_curve_idx: 0,
            for_curve_group: 1,
            for_disc_curve_idx: 1,
            fx_index: 0,
            dom_lgm_idx: 0,
            for_lgm_idx: 1,
            fx_vol_idx: 0,
            corr_dom_for_idx: 0,
            corr_dom_fx_idx: 1,
            corr_for_fx_idx: 2,
            notional: 1_000_000.0,
            strike: 1.090,
            expiry: 1.5,
            is_call: true,
        },
    ]
}

fn build_shared_netting_set_trades() -> (Vec<String>, Vec<CamNettingTrade<f64>>, Vec<CgXvaTradeSpec>)
{
    let (t, a) = (vec![0.5, 1.0, 1.5, 2.0], vec![0.5; 4]);
    let sw = |ccy_idx, notional, fixed_rate, is_payer| CamVanillaSwap {
        ccy_idx,
        notional,
        fixed_rate,
        start_time: 0.0,
        payment_times: t.clone(),
        accruals: a.clone(),
        is_payer,
    };
    let (usd, eur) = (
        sw(0, 1_000_000.0, 0.0445, true),
        sw(1, 900_000.0, 0.0295, false),
    );
    let fx = CamFxForward::from_strike(1, 800_000.0, 1.095, 1.5, true);
    (
        vec![
            "USD 2Y Payer IRS".into(),
            "EUR/USD 18M FX Fwd".into(),
            "EUR 2Y Receiver IRS".into(),
        ],
        vec![
            CamNettingTrade::VanillaSwap(usd.clone()),
            CamNettingTrade::FxForward(fx.clone()),
            CamNettingTrade::VanillaSwap(eur.clone()),
        ],
        vec![
            CgXvaTradeSpec::VanillaSwap(usd),
            CgXvaTradeSpec::FxForward(fx),
            CgXvaTradeSpec::VanillaSwap(eur),
        ],
    )
}
