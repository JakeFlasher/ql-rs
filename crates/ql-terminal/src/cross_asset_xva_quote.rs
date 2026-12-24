//! Owned 2-currency (USD/EUR) Cross-Asset XVA & Multi-Curve Quote-Hessian workstation.
//!
//! Pairs an incremental [`MultiCurvePortfolioDag`] (`evaluate_with_quote_hessian` producing
//! exact IFT first-order quote deltas and `Dual2` second-order cross-currency Hessians) with
//! a 2-currency [`CrossAssetAmcCubeEngine`] (`simulate_single_netting_set`,
//! [`compute_bilateral_xva`], and [`compute_cam_numeraire_xva`]) and a `BrailleCanvas`
//! terminal frame renderer for EPE/ENE exposure envelopes and multi-currency risk ladders.

use crate::ScenarioKind;
use crate::canvas::{BrailleCanvas, pad_visible, render_diverging_bar};
use crate::live_metrics::range3;
use ql_curves::{GlobalBootstrapOptions, YieldTermStructure};
use ql_instruments::SwapType;
use ql_models::{CrossAssetModel, FxBsComponent, IrLgm1fParametrization};
use ql_portfolio::{
    DslScenarioSpec, MultiCurveGroupSpec, MultiCurveInstrument, MultiCurveMarketSnapshot,
    MultiCurvePortfolioDag, MultiCurveTrade, RiskFactorLayout, XccyLegKind as PortfolioXccyLegKind,
    XccyLegSpec,
};
use ql_scripting::{HistoricalFixings, compile_dsl_fuzzy, parse_script_dsl};
use ql_time::{Date, DayCounter, Frequency, Period};
use ql_xva::{
    BermudanSettlement, BilateralFundingSpec, BilateralXvaReport, CamAmcBasisKind,
    CamAmcBermudanSwaption, CamAmcCubeConfig, CamConstNotionalXccyFixedFloat, CamCubeValueMode,
    CamFxForward, CamMarketData, CamNettingTrade, CamPathGenerator, CamVanillaSwap,
    CrossAssetAmcCubeEngine, CsaTerms, XccyLegKind as CamXccyLegKind, XvaCloseOutConvention,
    compute_bilateral_xva, compute_cam_numeraire_xva, expected_positive_exposure,
};
use std::error::Error;
use std::fmt::{self, Write as FmtWrite};
use std::sync::Arc;

/// Error type for [`CrossAssetXvaQuoteSnapshot`] and [`CrossAssetXvaWorkstation`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CrossAssetXvaQuoteError(pub String);

impl CrossAssetXvaQuoteError {
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }

    pub fn message(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for CrossAssetXvaQuoteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl Error for CrossAssetXvaQuoteError {}

impl From<String> for CrossAssetXvaQuoteError {
    fn from(value: String) -> Self {
        Self(value)
    }
}

impl From<&'static str> for CrossAssetXvaQuoteError {
    fn from(value: &'static str) -> Self {
        Self(value.to_owned())
    }
}

/// Owned `'static` scalar-output quote jet carrying exact quote deltas (`gradient`)
/// and exact `Dual2` quote + cross-currency second derivatives (`hessian`).
#[derive(Clone, Debug, PartialEq)]
pub struct CrossAssetOutputJet {
    id: &'static str,
    unit: String,
    value: f64,
    gradient: Vec<f64>,
    hessian: Vec<Vec<f64>>,
    factor_labels: Arc<[String]>,
}

impl CrossAssetOutputJet {
    pub fn try_new(
        id: &'static str,
        unit: impl Into<String>,
        value: f64,
        gradient: Vec<f64>,
        hessian: Vec<Vec<f64>>,
        factor_labels: Arc<[String]>,
    ) -> Result<Self, CrossAssetXvaQuoteError> {
        let jet = Self {
            id,
            unit: unit.into(),
            value,
            gradient,
            hessian,
            factor_labels,
        };
        jet.validate()?;
        Ok(jet)
    }

    pub fn validate(&self) -> Result<(), CrossAssetXvaQuoteError> {
        let n = self.factor_labels.len();
        if n == 0 {
            return Err("cross-asset quote jet must have at least one risk factor".into());
        }
        if !self.value.is_finite() {
            return Err("cross-asset quote jet value is non-finite".into());
        }
        if self.gradient.len() != n || self.hessian.len() != n {
            return Err("cross-asset quote jet gradient/hessian dimensions mismatch".into());
        }
        if self.gradient.iter().any(|x| !x.is_finite()) {
            return Err("cross-asset quote jet gradient contains non-finite entry".into());
        }
        for row in &self.hessian {
            if row.len() != n || row.iter().any(|x| !x.is_finite()) {
                return Err("cross-asset quote jet hessian row invalid or non-finite".into());
            }
        }
        for i in 0..n {
            for j in (i + 1)..n {
                let a = self.hessian[i][j];
                let b = self.hessian[j][i];
                let tol = 1e-8 * (1.0 + a.abs().max(b.abs()));
                if (a - b).abs() > tol {
                    return Err("cross-asset quote jet hessian is not symmetric".into());
                }
            }
        }
        Ok(())
    }

    pub fn id(&self) -> &'static str {
        self.id
    }

    pub fn unit(&self) -> &str {
        &self.unit
    }

    pub fn value(&self) -> f64 {
        self.value
    }

    pub fn gradient(&self) -> &[f64] {
        &self.gradient
    }

    pub fn hessian(&self) -> &[Vec<f64>] {
        &self.hessian
    }

    pub fn factor_labels(&self) -> &[String] {
        &self.factor_labels
    }

    pub fn diagonal_gamma(&self) -> Vec<f64> {
        (0..self.hessian.len())
            .map(|i| self.hessian[i][i])
            .collect()
    }

    pub fn cross_gamma(&self, i: usize, j: usize) -> Option<f64> {
        self.hessian.get(i).and_then(|row| row.get(j).copied())
    }
}

/// Owned snapshot of a 2-currency (USD/EUR) multi-curve quote-Hessian valuation paired with
/// a Cross-Asset AMC exposure cube and bilateral XVA decomposition.
#[derive(Clone, Debug, PartialEq)]
pub struct CrossAssetXvaQuoteSnapshot {
    ref_date: Date,
    scenario: ScenarioKind,
    factor_labels: Arc<[String]>,
    factor_scales: Vec<f64>,
    layout: RiskFactorLayout,
    outputs: Vec<CrossAssetOutputJet>,
    exposure_times: Vec<f64>,
    epe: Vec<f64>,
    ene: Vec<f64>,
    discounted_epe: Vec<f64>,
    discounted_ene: Vec<f64>,
    gross_epe: Vec<f64>,
    gross_ene: Vec<f64>,
    bilateral_xva: BilateralXvaReport<f64>,
    numeraire_xva: BilateralXvaReport<f64>,
    cam_t0_netting_set_value: f64,
    dag_curve_groups_rebuilt: usize,
    dag_trades_recomputed: usize,
    n_paths: usize,
    n_train_paths: usize,
}

impl CrossAssetXvaQuoteSnapshot {
    pub fn validate(&self) -> Result<(), CrossAssetXvaQuoteError> {
        let n = self.factor_labels.len();
        if n == 0 || self.layout.total_factors != n || self.factor_scales.len() != n {
            return Err("cross-asset snapshot risk-factor layout mismatch".into());
        }
        if self
            .factor_scales
            .iter()
            .any(|x| !x.is_finite() || *x <= 0.0)
        {
            return Err(
                "cross-asset snapshot factor display scales must be finite positive".into(),
            );
        }
        if self.outputs.is_empty() {
            return Err("cross-asset snapshot must expose at least one output quote jet".into());
        }
        for jet in &self.outputs {
            jet.validate()?;
            if jet.factor_labels() != self.factor_labels.as_ref() {
                return Err("output quote jet factor labels mismatch snapshot".into());
            }
        }
        let nt = self.exposure_times.len();
        if nt == 0
            || self.epe.len() != nt
            || self.ene.len() != nt
            || self.discounted_epe.len() != nt
            || self.discounted_ene.len() != nt
            || self.gross_epe.len() != nt
            || self.gross_ene.len() != nt
        {
            return Err("cross-asset snapshot exposure profile length mismatch".into());
        }
        if self
            .exposure_times
            .iter()
            .any(|t| !t.is_finite() || *t <= 0.0)
            || self.exposure_times.windows(2).any(|w| w[1] <= w[0])
        {
            return Err("cross-asset snapshot exposure_times must be finite strictly positive and increasing".into());
        }
        for profile in [
            &self.epe,
            &self.ene,
            &self.discounted_epe,
            &self.discounted_ene,
            &self.gross_epe,
            &self.gross_ene,
        ] {
            if profile.iter().any(|x| !x.is_finite() || *x < 0.0) {
                return Err(
                    "cross-asset exposure profile contains negative or non-finite value".into(),
                );
            }
        }
        for report in [self.bilateral_xva, self.numeraire_xva] {
            let vals = [
                report.cva,
                report.dva,
                report.fca,
                report.fba,
                report.colva,
                report.total_xva,
            ];
            if vals.iter().any(|x| !x.is_finite()) {
                return Err("bilateral XVA report contains non-finite value".into());
            }
            let expected = report.cva - report.dva + report.fca - report.fba + report.colva;
            let tol = 1e-8 * (1.0 + expected.abs().max(report.total_xva.abs()));
            if (report.total_xva - expected).abs() > tol {
                return Err("bilateral XVA total_xva aggregation identity failed".into());
            }
        }
        if self.n_paths == 0 {
            return Err("cross-asset snapshot n_paths must be positive".into());
        }
        if !self.cam_t0_netting_set_value.is_finite() || !self.all_in_value().is_finite() {
            return Err("cross-asset snapshot CAM t0 or all-in value is non-finite".into());
        }
        Ok(())
    }

    pub fn ref_date(&self) -> Date {
        self.ref_date
    }

    pub fn scenario(&self) -> ScenarioKind {
        self.scenario
    }

    pub fn factor_labels(&self) -> &[String] {
        &self.factor_labels
    }

    pub fn factor_scales(&self) -> &[f64] {
        &self.factor_scales
    }

    pub fn layout(&self) -> &RiskFactorLayout {
        &self.layout
    }

    pub fn outputs(&self) -> &[CrossAssetOutputJet] {
        &self.outputs
    }

    pub fn output(&self, id: &str) -> Option<&CrossAssetOutputJet> {
        self.outputs.iter().find(|jet| jet.id == id)
    }

    pub fn portfolio_jet(&self) -> &CrossAssetOutputJet {
        &self.outputs[0]
    }

    pub fn value(&self) -> f64 {
        self.portfolio_jet().value()
    }

    pub fn gradient(&self) -> &[f64] {
        self.portfolio_jet().gradient()
    }

    pub fn hessian(&self) -> &[Vec<f64>] {
        self.portfolio_jet().hessian()
    }

    pub fn exposure_times(&self) -> &[f64] {
        &self.exposure_times
    }

    pub fn epe(&self) -> &[f64] {
        &self.epe
    }

    pub fn ene(&self) -> &[f64] {
        &self.ene
    }

    pub fn discounted_epe(&self) -> &[f64] {
        &self.discounted_epe
    }

    pub fn discounted_ene(&self) -> &[f64] {
        &self.discounted_ene
    }

    pub fn gross_epe(&self) -> &[f64] {
        &self.gross_epe
    }

    pub fn gross_ene(&self) -> &[f64] {
        &self.gross_ene
    }

    pub fn bilateral_xva(&self) -> BilateralXvaReport<f64> {
        self.bilateral_xva
    }

    pub fn numeraire_xva(&self) -> BilateralXvaReport<f64> {
        self.numeraire_xva
    }

    pub fn cva(&self) -> f64 {
        self.bilateral_xva.cva
    }

    pub fn dva(&self) -> f64 {
        self.bilateral_xva.dva
    }

    pub fn fca(&self) -> f64 {
        self.bilateral_xva.fca
    }

    pub fn fba(&self) -> f64 {
        self.bilateral_xva.fba
    }

    pub fn colva(&self) -> f64 {
        self.bilateral_xva.colva
    }

    pub fn total_xva(&self) -> f64 {
        self.bilateral_xva.total_xva
    }

    pub fn all_in_value(&self) -> f64 {
        self.value() - self.bilateral_xva.total_xva
    }

    pub fn cam_t0_netting_set_value(&self) -> f64 {
        self.cam_t0_netting_set_value
    }

    pub fn dag_curve_groups_rebuilt(&self) -> usize {
        self.dag_curve_groups_rebuilt
    }

    pub fn dag_trades_recomputed(&self) -> usize {
        self.dag_trades_recomputed
    }

    pub fn n_paths(&self) -> usize {
        self.n_paths
    }

    pub fn n_train_paths(&self) -> usize {
        self.n_train_paths
    }

    /// Render a terminal workstation frame plotting the cross-asset `+EPE / -ENE` exposure
    /// envelope on a [`BrailleCanvas`] paired with the multi-currency quote-delta and
    /// `Dual2` cross-gamma ladders.
    ///
    /// Pass `plain = true` to omit all ANSI color escape sequences; pass `plain = false` for
    /// 24-bit truecolor terminal output.
    pub fn render_frame(&self, plain: bool) -> String {
        const LEFT: usize = 58;
        const RIGHT: usize = 58;
        let ansi_color = !plain;

        let mut canvas = BrailleCanvas::new(RIGHT, 10);
        let neg_ene: Vec<f64> = self.ene.iter().map(|&v| -v).collect();
        let zeros = vec![0.0; self.exposure_times.len()];
        let (lo, hi) = range3(&self.epe, &neg_ene, &zeros);
        canvas.plot_series(&self.exposure_times, &zeros, lo, hi, [120, 125, 140]);
        canvas.plot_series(&self.exposure_times, &self.epe, lo, hi, [0, 230, 140]);
        canvas.plot_series(&self.exposure_times, &neg_ene, lo, hi, [255, 90, 90]);
        let right_top = canvas.render_lines(ansi_color);

        let peak_epe = self.epe.iter().copied().fold(0.0_f64, f64::max);
        let peak_ene = self.ene.iter().copied().fold(0.0_f64, f64::max);
        let peak_gross_epe = self.gross_epe.iter().copied().fold(0.0_f64, f64::max);
        let left_top = vec![
            format!(
                "Scenario: {:<22} AsOf: {}",
                self.scenario.label(),
                self.ref_date
            ),
            format!("Portfolio Clean NPV (USD): {:>16.2}", self.value()),
            format!("All-In Value (NPV - XVA):  {:>16.2}", self.all_in_value()),
            format!("CVA: {:>11.2}   DVA: {:>11.2}", self.cva(), self.dva()),
            format!("FCA: {:>11.2}   FBA: {:>11.2}", self.fca(), self.fba()),
            format!(
                "ColVA: {:>9.2}   Total XVA: {:>11.2}",
                self.colva(),
                self.total_xva()
            ),
            format!(
                "Numeraire XVA (Q^N0):      {:>16.2}",
                self.numeraire_xva.total_xva
            ),
            format!("Peak EPE / ENE: {:>10.2} / {:>10.2}", peak_epe, peak_ene),
            format!(
                "Gross Peak EPE / CAM t0: {:>9.2} / {:>10.2}",
                peak_gross_epe, self.cam_t0_netting_set_value
            ),
            format!(
                "DAG grp={} trd={} | AMC paths={}/{}",
                self.dag_curve_groups_rebuilt,
                self.dag_trades_recomputed,
                self.n_paths,
                self.n_train_paths
            ),
        ];

        // Multi-currency quote-delta ladder scaled to desk bump units (1bp / 1% FX / 1pt).
        let jet = self.portfolio_jet();
        let scaled_deltas: Vec<(String, f64)> = self
            .factor_labels
            .iter()
            .zip(jet.gradient().iter().zip(&self.factor_scales))
            .map(|(label, (&d, &scale))| (label.clone(), d * scale))
            .collect();
        let max_delta = scaled_deltas
            .iter()
            .map(|(_, v)| v.abs())
            .fold(0.0_f64, f64::max);
        let left_bottom: Vec<String> = scaled_deltas
            .iter()
            .map(|(label, val)| {
                let short = truncate_label(label, 17);
                format!(
                    " {short:<17} {:>+10.2} {}",
                    val,
                    render_diverging_bar(*val, max_delta, 10, ansi_color)
                )
            })
            .collect();

        // Exact Dual2 cross-gamma & diagonal convexity ladder (ranked by scaled impact).
        let n = self.factor_labels.len();
        let h = jet.hessian();
        let mut cross_terms: Vec<(String, f64)> = Vec::new();
        for i in 0..n {
            for j in i..n {
                let scaled = h[i][j] * self.factor_scales[i] * self.factor_scales[j];
                if scaled.abs() > 1e-12 {
                    let tag = if i == j {
                        format!("Γ {}", compact_factor_code(&self.factor_labels[i]))
                    } else {
                        format!(
                            "{}×{}",
                            compact_factor_code(&self.factor_labels[i]),
                            compact_factor_code(&self.factor_labels[j])
                        )
                    };
                    cross_terms.push((tag, scaled));
                }
            }
        }
        cross_terms.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()).then_with(|| a.0.cmp(&b.0)));
        cross_terms.truncate(left_bottom.len().max(12));
        let max_gamma = cross_terms
            .iter()
            .map(|(_, v)| v.abs())
            .fold(0.0_f64, f64::max);
        let right_bottom: Vec<String> = cross_terms
            .iter()
            .map(|(tag, val)| {
                let short = truncate_label(tag, 19);
                format!(
                    " {short:<19} {:>+9.4} {}",
                    val,
                    render_diverging_bar(*val, max_gamma, 9, ansi_color)
                )
            })
            .collect();

        let bottom_rows = left_bottom.len().max(right_bottom.len());
        let mut out = String::with_capacity((16 + bottom_rows) * (LEFT + RIGHT + 24));
        let top_left = pad_visible("─ 1. CROSS-ASSET USD/EUR XVA & QUOTE JET ", LEFT);
        let top_right = pad_visible("─ 2. BRAILLE CANVAS: EPE(+) / ENE(-) ENVELOPE ", RIGHT);
        let _ = writeln!(out, "╭{}┬{}╮", top_left, top_right);
        for i in 0..10 {
            let l = left_top.get(i).map_or("", String::as_str);
            let r = right_top.get(i).map_or("", String::as_str);
            let _ = writeln!(out, "│{}│{}│", pad_visible(l, LEFT), pad_visible(r, RIGHT));
        }
        let _ = writeln!(
            out,
            "├{}┼{}┤",
            pad_visible(
                " 3. MULTI-CURRENCY QUOTE-DELTA LADDER (1bp / 1%FX / 1pt)",
                LEFT
            ),
            pad_visible(" 4. EXACT DUAL2 CROSS-GAMMA & CONVEXITY LADDER", RIGHT)
        );
        for i in 0..bottom_rows {
            let l = left_bottom.get(i).map_or("", String::as_str);
            let r = right_bottom.get(i).map_or("", String::as_str);
            let _ = writeln!(out, "│{}│{}│", pad_visible(l, LEFT), pad_visible(r, RIGHT));
        }
        out.push('╰');
        out.extend(std::iter::repeat_n('─', LEFT));
        out.push('┴');
        out.extend(std::iter::repeat_n('─', RIGHT));
        out.push_str("╯\n");
        out
    }
}

/// Interactive 2-currency (USD/EUR) Cross-Asset XVA & Multi-Curve Quote-Hessian workstation.
pub struct CrossAssetXvaWorkstation {
    dag: MultiCurvePortfolioDag,
    base_market: MultiCurveMarketSnapshot,
    expected_layout: RiskFactorLayout,
    factor_labels: Arc<[String]>,
    factor_scales: Vec<f64>,
    trades: Vec<MultiCurveTrade>,
    scenario: ScenarioKind,
    cube_config: CamAmcCubeConfig,
    exposure_times: Vec<f64>,
    csa: Option<CsaTerms<f64>>,
    base_cpty_hazard: f64,
    base_own_hazard: f64,
    funding_spec: BilateralFundingSpec<f64>,
    last_snapshot: Option<CrossAssetXvaQuoteSnapshot>,
}

impl Default for CrossAssetXvaWorkstation {
    fn default() -> Self {
        Self::new()
    }
}

impl CrossAssetXvaWorkstation {
    /// Construct the default 2-currency (USD/EUR) cross-asset multi-curve + AMC XVA workstation.
    pub fn new() -> Self {
        let as_of = Date::from_ymd(2026, 2, 2).expect("valid reference date");
        let (base_market, factor_labels, factor_scales) = build_default_usd_eur_market(as_of);
        let expected_layout = base_market.risk_factor_layout();
        let trades = build_default_usd_eur_portfolio(as_of);
        Self {
            dag: MultiCurvePortfolioDag::new(),
            base_market,
            expected_layout,
            factor_labels: factor_labels.into(),
            factor_scales,
            trades,
            scenario: ScenarioKind::Normal,
            cube_config: CamAmcCubeConfig::default()
                .with_paths(128, 64)
                .with_seeds(0x2026_0510, 0x2026_0511)
                .with_path_generator(CamPathGenerator::PhiloxAntithetic)
                .with_value_mode(CamCubeValueMode::UndiscountedDomesticMtm)
                .with_regression(CamAmcBasisKind::Chebyshev, 2, 1e-6),
            exposure_times: vec![0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 2.00],
            csa: Some(CsaTerms {
                collateral: 0.0,
                threshold: 40_000.0,
            }),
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
            last_snapshot: None,
        }
    }

    pub fn with_scenario(scenario: ScenarioKind) -> Self {
        let mut ws = Self::new();
        ws.set_scenario(scenario);
        ws
    }

    pub fn with_cube_config(mut self, cube_config: CamAmcCubeConfig) -> Self {
        self.cube_config = cube_config;
        self.last_snapshot = None;
        self
    }

    pub fn with_csa(mut self, csa: Option<CsaTerms<f64>>) -> Self {
        self.csa = csa;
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

    pub fn factor_labels(&self) -> &[String] {
        &self.factor_labels
    }

    pub fn snapshot(&self) -> Option<&CrossAssetXvaQuoteSnapshot> {
        self.last_snapshot.as_ref()
    }

    /// Build the shocked [`MultiCurveMarketSnapshot`] corresponding to the active [`ScenarioKind`].
    pub fn scenario_market(&self) -> MultiCurveMarketSnapshot {
        let mut m = self.base_market.clone();
        match self.scenario {
            ScenarioKind::Normal => {}
            ScenarioKind::RatesPlus50Bp => {
                shift_curve_quotes(&mut m, 0.0050, 0.0);
            }
            ScenarioKind::CurveInversion => {
                let as_of = m.ref_date;
                for g in &mut m.curve_groups {
                    for (inst, q) in g.instruments.iter().zip(g.quotes.iter_mut()) {
                        let shift = |end: Date| {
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
                            | MultiCurveInstrument::DiscountedIrs { end, .. } => *q += shift(*end),
                            MultiCurveInstrument::OvernightFuture { .. } => *q -= 1.0,
                            MultiCurveInstrument::XccyBasisFloat { .. }
                            | MultiCurveInstrument::TenorBasis { .. }
                            | MultiCurveInstrument::Custom { .. } => {}
                        }
                    }
                }
            }
            ScenarioKind::EquityCrashMinus15Pct => {
                for s in &mut m.eq_spots {
                    *s *= 0.85;
                }
                for v in &mut m.eq_vols {
                    *v *= 1.35;
                }
                for fx in &mut m.fx_spots {
                    *fx *= 0.97;
                }
                for v in &mut m.fx_vols {
                    *v *= 1.20;
                }
                for a in &mut m.ir_lgm_alphas {
                    *a *= 1.15;
                }
            }
            ScenarioKind::CreditWideningPlus100Bp => {
                shift_curve_quotes(&mut m, 0.0, -0.0010);
                for v in &mut m.fx_vols {
                    *v += 0.015;
                }
            }
            ScenarioKind::StagflationPlus150Bp => {
                shift_curve_quotes(&mut m, 0.0100, -0.0008);
                for s in &mut m.eq_spots {
                    *s *= 0.92;
                }
                for v in &mut m.eq_vols {
                    *v *= 1.25;
                }
                for v in &mut m.fx_vols {
                    *v *= 1.15;
                }
                for a in &mut m.ir_lgm_alphas {
                    *a *= 1.20;
                }
            }
        }
        m
    }

    /// Evaluate the active scenario's 2-currency portfolio quote-Hessian and CAM AMC XVA cube,
    /// caching the resulting [`CrossAssetXvaQuoteSnapshot`] inside the workstation.
    pub fn evaluate(&mut self) -> Result<CrossAssetXvaQuoteSnapshot, CrossAssetXvaQuoteError> {
        let market = self.scenario_market();
        let snap = self.evaluate_market(&market)?;
        self.last_snapshot = Some(snap.clone());
        Ok(snap)
    }

    /// Evaluate an explicit [`MultiCurveMarketSnapshot`] through the workstation's incremental
    /// [`MultiCurvePortfolioDag`] and paired 2-currency [`CrossAssetAmcCubeEngine`].
    pub fn evaluate_market(
        &mut self,
        market: &MultiCurveMarketSnapshot,
    ) -> Result<CrossAssetXvaQuoteSnapshot, CrossAssetXvaQuoteError> {
        let (cpty_hazard, own_hazard, funding_spec) = self.scenario_xva_params();
        evaluate_with_dag(
            &mut self.dag,
            market,
            &self.expected_layout,
            &self.trades,
            self.scenario,
            Arc::clone(&self.factor_labels),
            &self.factor_scales,
            &self.cube_config,
            &self.exposure_times,
            self.csa,
            cpty_hazard,
            own_hazard,
            funding_spec,
        )
    }

    /// Render the workstation's Braille exposure envelope and quote-delta / cross-gamma frame.
    ///
    /// Uses the cached snapshot when available; otherwise evaluates the active scenario once
    /// without mutating workstation state.
    pub fn render_frame(&self, plain: bool) -> String {
        if let Some(snap) = &self.last_snapshot {
            return snap.render_frame(plain);
        }
        let market = self.scenario_market();
        let (cpty_hazard, own_hazard, funding_spec) = self.scenario_xva_params();
        let mut scratch_dag = MultiCurvePortfolioDag::new();
        match evaluate_with_dag(
            &mut scratch_dag,
            &market,
            &self.expected_layout,
            &self.trades,
            self.scenario,
            Arc::clone(&self.factor_labels),
            &self.factor_scales,
            &self.cube_config,
            &self.exposure_times,
            self.csa,
            cpty_hazard,
            own_hazard,
            funding_spec,
        ) {
            Ok(snap) => snap.render_frame(plain),
            Err(err) => format!("CrossAssetXvaWorkstation unavailable: {err}\n"),
        }
    }

    fn scenario_xva_params(&self) -> (f64, f64, BilateralFundingSpec<f64>) {
        let mut spec = self.funding_spec;
        let (cpty_bump, own_bump, fund_bump) = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => (0.0100, 0.0050, 0.0050),
            ScenarioKind::StagflationPlus150Bp => (0.0050, 0.0025, 0.0025),
            _ => (0.0, 0.0, 0.0),
        };
        spec.funding_borrow_spread += fund_bump;
        (
            self.base_cpty_hazard + cpty_bump,
            self.base_own_hazard + own_bump,
            spec,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_with_dag(
    dag: &mut MultiCurvePortfolioDag,
    market: &MultiCurveMarketSnapshot,
    expected_layout: &RiskFactorLayout,
    trades: &[MultiCurveTrade],
    scenario: ScenarioKind,
    factor_labels: Arc<[String]>,
    factor_scales: &[f64],
    cube_config: &CamAmcCubeConfig,
    exposure_times: &[f64],
    csa: Option<CsaTerms<f64>>,
    cpty_hazard: f64,
    own_hazard: f64,
    funding_spec: BilateralFundingSpec<f64>,
) -> Result<CrossAssetXvaQuoteSnapshot, CrossAssetXvaQuoteError> {
    let summary = dag
        .evaluate_with_quote_hessian(trades, market)
        .map_err(|e| {
            CrossAssetXvaQuoteError::new(format!("multi-curve DAG evaluation failed: {e}"))
        })?;
    let n = summary.layout.total_factors;
    if summary.layout != *expected_layout || factor_labels.len() != n || factor_scales.len() != n {
        return Err("factor labels/scales or block layout mismatch with RiskFactorLayout".into());
    }
    let hessian: Vec<Vec<f64>> = (0..n)
        .map(|i| (0..n).map(|j| summary.quote_hessian[(i, j)]).collect())
        .collect();
    let portfolio_jet = CrossAssetOutputJet::try_new(
        "portfolio_npv",
        "USD PV",
        summary.total_npv,
        summary.quote_deltas,
        hessian,
        Arc::clone(&factor_labels),
    )?;

    let usd_group = dag
        .cached_curve_group(0)
        .ok_or_else(|| CrossAssetXvaQuoteError::new("missing calibrated USD curve group"))?;
    let eur_group = dag
        .cached_curve_group(1)
        .ok_or_else(|| CrossAssetXvaQuoteError::new("missing calibrated EUR curve group"))?;
    let usd_disc = usd_group
        .system
        .curves
        .first()
        .ok_or_else(|| CrossAssetXvaQuoteError::new("missing USD OIS curve"))?;
    let eur_disc = eur_group
        .system
        .curves
        .get(2)
        .or_else(|| eur_group.system.curves.first())
        .ok_or_else(|| CrossAssetXvaQuoteError::new("missing EUR discount curve"))?;

    let dom_rev = *market
        .ir_lgm_reversions
        .first()
        .ok_or_else(|| CrossAssetXvaQuoteError::new("missing domestic LGM1F mean reversion"))?;
    let dom_alpha = *market
        .ir_lgm_alphas
        .first()
        .ok_or_else(|| CrossAssetXvaQuoteError::new("missing domestic LGM1F alpha"))?;
    let for_rev = *market
        .ir_lgm_reversions
        .get(1)
        .ok_or_else(|| CrossAssetXvaQuoteError::new("missing foreign LGM1F mean reversion"))?;
    let for_alpha = *market
        .ir_lgm_alphas
        .get(1)
        .ok_or_else(|| CrossAssetXvaQuoteError::new("missing foreign LGM1F alpha"))?;
    let fx_spot = *market
        .fx_spots
        .first()
        .ok_or_else(|| CrossAssetXvaQuoteError::new("missing EUR/USD FX spot"))?;
    let fx_vol = *market
        .fx_vols
        .first()
        .ok_or_else(|| CrossAssetXvaQuoteError::new("missing EUR/USD FX volatility"))?;
    if market.correlations.len() < 3 {
        return Err("missing 3-factor USD/EUR/FX correlation entries".into());
    }

    let ir_usd = IrLgm1fParametrization::from_lgm_constant(dom_rev, dom_alpha)
        .map_err(|e| CrossAssetXvaQuoteError::new(format!("USD LGM1F error: {e}")))?;
    let ir_eur = IrLgm1fParametrization::from_lgm_constant(for_rev, for_alpha)
        .map_err(|e| CrossAssetXvaQuoteError::new(format!("EUR LGM1F error: {e}")))?;
    let fx_eurusd = FxBsComponent::constant(fx_spot, fx_vol)
        .map_err(|e| CrossAssetXvaQuoteError::new(format!("EUR/USD FX component error: {e}")))?;
    let rho_df = market.correlations[0];
    let rho_dx = market.correlations[1];
    let rho_fx = market.correlations[2];
    let corr = vec![
        vec![1.0, rho_df, rho_dx],
        vec![rho_df, 1.0, rho_fx],
        vec![rho_dx, rho_fx, 1.0],
    ];
    let cam = CrossAssetModel::try_ir_fx(vec![ir_usd, ir_eur], vec![fx_eurusd], corr)
        .map_err(|e| CrossAssetXvaQuoteError::new(format!("CrossAssetModel error: {e}")))?;
    let cam_market = CamMarketData::from_ir_curves(vec![usd_disc, eur_disc]);
    let cam_trades = build_default_cam_netting_trades();

    let engine = CrossAssetAmcCubeEngine::new(cube_config.clone());
    let cube_out = engine
        .simulate_single_netting_set(&cam, &cam_market, &cam_trades, exposure_times)
        .map_err(|e| {
            CrossAssetXvaQuoteError::new(format!("CAM AMC cube simulation failed: {e}"))
        })?;

    let ois_dfs: Vec<f64> = exposure_times
        .iter()
        .map(|&t| usd_disc.discount_factor(t))
        .collect();
    let cpty_surv: Vec<f64> = exposure_times
        .iter()
        .map(|&t| (-cpty_hazard * t).exp())
        .collect();
    let own_surv: Vec<f64> = exposure_times
        .iter()
        .map(|&t| (-own_hazard * t).exp())
        .collect();

    let undisc_cube_owned;
    let undisc_cube = match cube_out.value_mode {
        CamCubeValueMode::UndiscountedDomesticMtm => &cube_out.cube,
        CamCubeValueMode::NumeraireDeflatedDomestic => {
            undisc_cube_owned = cube_out.undiscounted_cube();
            &undisc_cube_owned
        }
    };

    let bilateral_xva = compute_bilateral_xva(
        undisc_cube,
        csa.as_ref(),
        &ois_dfs,
        &cpty_surv,
        &own_surv,
        &funding_spec,
    );
    let numeraire_report = compute_cam_numeraire_xva(
        &cube_out,
        csa.as_ref(),
        &cpty_surv,
        &own_surv,
        &funding_spec,
    )
    .map_err(|e| CrossAssetXvaQuoteError::new(format!("numeraire XVA failed: {e}")))?;

    let gross_epe = expected_positive_exposure(undisc_cube);
    let gross_ene = expected_negative_exposure(undisc_cube);
    let cam_t0_netting_set_value = cube_out
        .t0_netting_set_values
        .first()
        .copied()
        .unwrap_or(0.0);

    let snapshot = CrossAssetXvaQuoteSnapshot {
        ref_date: market.ref_date,
        scenario,
        factor_labels,
        factor_scales: factor_scales.to_vec(),
        layout: summary.layout,
        outputs: vec![portfolio_jet],
        exposure_times: exposure_times.to_vec(),
        epe: numeraire_report.undiscounted_epe_profile,
        ene: numeraire_report.undiscounted_ene_profile,
        discounted_epe: numeraire_report.discounted_epe_profile,
        discounted_ene: numeraire_report.discounted_ene_profile,
        gross_epe,
        gross_ene,
        bilateral_xva,
        numeraire_xva: numeraire_report.bilateral,
        cam_t0_netting_set_value,
        dag_curve_groups_rebuilt: summary.last_curve_groups_rebuilt,
        dag_trades_recomputed: summary.last_trades_recomputed,
        n_paths: cube_config.n_paths,
        n_train_paths: cube_config.n_train_paths,
    };
    snapshot.validate()?;
    Ok(snapshot)
}

fn expected_negative_exposure(cube: &ql_xva::NpvCube<f64>) -> Vec<f64> {
    let n_times = cube.times.len();
    let paths = cube.n_paths;
    let mut profile = Vec::with_capacity(n_times);
    let mut by_path = vec![0.0; paths];
    for k in 0..n_times {
        by_path.fill(0.0);
        for ns_block in cube.data.chunks_exact(n_times * paths) {
            let slice = &ns_block[k * paths..(k + 1) * paths];
            for (total, &value) in by_path.iter_mut().zip(slice) {
                *total += (-value).max(0.0);
            }
        }
        profile.push(by_path.iter().sum::<f64>() / paths.max(1) as f64);
    }
    profile
}

fn shift_curve_quotes(market: &mut MultiCurveMarketSnapshot, rate_shift: f64, basis_shift: f64) {
    for group in &mut market.curve_groups {
        for (inst, quote) in group.instruments.iter().zip(group.quotes.iter_mut()) {
            match inst {
                MultiCurveInstrument::Deposit { .. }
                | MultiCurveInstrument::Fra { .. }
                | MultiCurveInstrument::OisSwap { .. }
                | MultiCurveInstrument::DiscountedIrs { .. } => {
                    *quote += rate_shift;
                }
                MultiCurveInstrument::OvernightFuture { .. } => {
                    *quote -= rate_shift * 100.0;
                }
                MultiCurveInstrument::XccyBasisFloat { .. }
                | MultiCurveInstrument::TenorBasis { .. } => {
                    *quote += basis_shift;
                }
                MultiCurveInstrument::Custom { .. } => {}
            }
        }
    }
}

fn build_default_usd_eur_market(as_of: Date) -> (MultiCurveMarketSnapshot, Vec<String>, Vec<f64>) {
    let dc = DayCounter::Act365Fixed;
    let opts = GlobalBootstrapOptions {
        accuracy: 1e-13,
        ..GlobalBootstrapOptions::default()
    };

    let usd_group = MultiCurveGroupSpec::new("USD_SOFR_3M", 2)
        .with_options(opts.clone())
        .with_instrument(
            MultiCurveInstrument::OisSwap {
                curve_idx: 0,
                start: as_of,
                end: as_of.add_period(Period::Years(1), false),
                frequency: Frequency::Annual,
                day_counter: dc.clone(),
            },
            0.0445,
        )
        .with_instrument(
            MultiCurveInstrument::OisSwap {
                curve_idx: 0,
                start: as_of,
                end: as_of.add_period(Period::Years(2), false),
                frequency: Frequency::Annual,
                day_counter: dc.clone(),
            },
            0.0430,
        )
        .with_instrument(
            MultiCurveInstrument::DiscountedIrs {
                proj_idx: 1,
                disc_idx: 0,
                pillar_curve_idx: 1,
                start: as_of,
                end: as_of.add_period(Period::Years(1), false),
                fixed_frequency: Frequency::Annual,
                fixed_day_counter: dc.clone(),
                float_frequency: Some(Frequency::Quarterly),
                float_day_counter: Some(dc.clone()),
                curve_day_counter: Some(dc.clone()),
            },
            0.0470,
        )
        .with_instrument(
            MultiCurveInstrument::DiscountedIrs {
                proj_idx: 1,
                disc_idx: 0,
                pillar_curve_idx: 1,
                start: as_of,
                end: as_of.add_period(Period::Years(2), false),
                fixed_frequency: Frequency::Annual,
                fixed_day_counter: dc.clone(),
                float_frequency: Some(Frequency::Quarterly),
                float_day_counter: Some(dc.clone()),
                curve_day_counter: Some(dc.clone()),
            },
            0.0455,
        );

    let eur_group = MultiCurveGroupSpec::new("EUR_ESTR_6M_XCCY", 3)
        .with_options(opts)
        .with_instrument(
            MultiCurveInstrument::OisSwap {
                curve_idx: 0,
                start: as_of,
                end: as_of.add_period(Period::Years(1), false),
                frequency: Frequency::Annual,
                day_counter: dc.clone(),
            },
            0.0285,
        )
        .with_instrument(
            MultiCurveInstrument::OisSwap {
                curve_idx: 0,
                start: as_of,
                end: as_of.add_period(Period::Years(2), false),
                frequency: Frequency::Annual,
                day_counter: dc.clone(),
            },
            0.0275,
        )
        .with_instrument(
            MultiCurveInstrument::DiscountedIrs {
                proj_idx: 1,
                disc_idx: 0,
                pillar_curve_idx: 1,
                start: as_of,
                end: as_of.add_period(Period::Years(1), false),
                fixed_frequency: Frequency::Annual,
                fixed_day_counter: dc.clone(),
                float_frequency: Some(Frequency::Semiannual),
                float_day_counter: Some(dc.clone()),
                curve_day_counter: Some(dc.clone()),
            },
            0.0315,
        )
        .with_instrument(
            MultiCurveInstrument::DiscountedIrs {
                proj_idx: 1,
                disc_idx: 0,
                pillar_curve_idx: 1,
                start: as_of,
                end: as_of.add_period(Period::Years(2), false),
                fixed_frequency: Frequency::Annual,
                fixed_day_counter: dc.clone(),
                float_frequency: Some(Frequency::Semiannual),
                float_day_counter: Some(dc.clone()),
                curve_day_counter: Some(dc.clone()),
            },
            0.0305,
        )
        .with_instrument(
            MultiCurveInstrument::XccyBasisFloat {
                pillar_curve_idx: 2,
                proj_curve_idx: 1,
                start: as_of,
                end: as_of.add_period(Period::Years(1), false),
                frequency: Frequency::Semiannual,
                accrual_dc: dc.clone(),
                curve_dc: dc.clone(),
            },
            -0.0022,
        )
        .with_instrument(
            MultiCurveInstrument::XccyBasisFloat {
                pillar_curve_idx: 2,
                proj_curve_idx: 1,
                start: as_of,
                end: as_of.add_period(Period::Years(2), false),
                frequency: Frequency::Semiannual,
                accrual_dc: dc.clone(),
                curve_dc: dc,
            },
            -0.0028,
        );

    let market = MultiCurveMarketSnapshot {
        ref_date: as_of,
        curve_groups: vec![usd_group, eur_group],
        fx_spots: vec![1.085],
        ir_lgm_alphas: vec![0.0085, 0.0075],
        ir_lgm_reversions: vec![0.03, 0.025],
        fx_vols: vec![0.105],
        correlations: vec![0.35, -0.18, 0.22],
        eq_spots: vec![100.0],
        eq_vols: vec![0.20],
    };

    let labels = vec![
        "USD OIS 1Y".to_string(),
        "USD OIS 2Y".to_string(),
        "USD 3M IRS 1Y".to_string(),
        "USD 3M IRS 2Y".to_string(),
        "EUR OIS 1Y".to_string(),
        "EUR OIS 2Y".to_string(),
        "EUR 6M IRS 1Y".to_string(),
        "EUR 6M IRS 2Y".to_string(),
        "EUR/USD XCCY 1Y".to_string(),
        "EUR/USD XCCY 2Y".to_string(),
        "EUR/USD FX Spot".to_string(),
        "USD Eq Spot".to_string(),
        "USD LGM Alpha".to_string(),
        "EUR LGM Alpha".to_string(),
        "EUR/USD FX Vol".to_string(),
        "USD Eq Vol".to_string(),
        "Corr USD-EUR".to_string(),
        "Corr USD-FX".to_string(),
        "Corr EUR-FX".to_string(),
    ];
    let scales = vec![
        1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 0.01, 1.0, 1e-4, 1e-4, 0.01,
        0.01, 0.01, 0.01, 0.01,
    ];
    (market, labels, scales)
}

fn build_default_usd_eur_portfolio(as_of: Date) -> Vec<MultiCurveTrade> {
    let dc = DayCounter::Act365Fixed;
    let xccy_dsl_src = r#"
        event 1.0 {
            if (spot(0) >= 98.0) {
                pay_ccy(0.55 + 0.006 * (spot(0) - 92.0), 1, 1.0);
            } else {
                pay_ccy(0.25, 1, 1.0);
            }
            pay_ccy(0.45 + 0.005 * (spot(0) - 90.0) * smooth_step(spot(0), 95.0, 10.0), 0, 1.0);
        }
    "#;
    let xccy_dsl = compile_dsl_fuzzy(
        &parse_script_dsl(xccy_dsl_src).expect("valid cross-currency DSL"),
        8.0,
        HistoricalFixings::default(),
    )
    .expect("valid compiled DSL");

    vec![
        MultiCurveTrade::MultiCurveIrsSwap {
            id: 1,
            curve_group: 0,
            disc_curve_idx: 0,
            proj_curve_idx: 1,
            fx_index: None,
            notional: 1_000_000.0,
            fixed_rate: 0.0450,
            start: as_of,
            end: as_of.add_period(Period::Months(18), false),
            fixed_frequency: Frequency::Annual,
            float_frequency: Frequency::Quarterly,
            fixed_dc: dc.clone(),
            float_dc: dc.clone(),
            curve_dc: dc.clone(),
            swap_type: SwapType::Payer,
        },
        MultiCurveTrade::MultiCurveIrsSwap {
            id: 2,
            curve_group: 1,
            disc_curve_idx: 2,
            proj_curve_idx: 1,
            fx_index: Some(0),
            notional: 900_000.0,
            fixed_rate: 0.0295,
            start: as_of,
            end: as_of.add_period(Period::Months(18), false),
            fixed_frequency: Frequency::Annual,
            float_frequency: Frequency::Semiannual,
            fixed_dc: dc.clone(),
            float_dc: dc.clone(),
            curve_dc: dc.clone(),
            swap_type: SwapType::Receiver,
        },
        MultiCurveTrade::ConstNotionalXccyFixedFloat {
            id: 3,
            domestic_leg: XccyLegSpec {
                curve_group: 0,
                disc_curve_idx: 0,
                notional: 1_000_000.0,
                kind: PortfolioXccyLegKind::Floating {
                    proj_curve_idx: 1,
                    spread: 0.0,
                },
                frequency: Frequency::Semiannual,
                accrual_dc: dc.clone(),
                curve_dc: dc.clone(),
                exchange_notionals: true,
            },
            foreign_leg: XccyLegSpec {
                curve_group: 1,
                disc_curve_idx: 2,
                notional: 920_000.0,
                kind: PortfolioXccyLegKind::Floating {
                    proj_curve_idx: 1,
                    spread: -0.0020,
                },
                frequency: Frequency::Semiannual,
                accrual_dc: dc.clone(),
                curve_dc: dc.clone(),
                exchange_notionals: true,
            },
            fx_index: 0,
            start: as_of,
            end: as_of.add_period(Period::Years(2), false),
            receive_foreign: true,
        },
        MultiCurveTrade::FxForward {
            id: 4,
            dom_curve_group: 0,
            dom_disc_curve_idx: 0,
            for_curve_group: 1,
            for_disc_curve_idx: 2,
            fx_index: 0,
            foreign_notional: 800_000.0,
            strike_rate: 1.095,
            maturity_date: as_of.add_period(Period::Months(18), false),
            curve_dc: dc,
            long_foreign: true,
        },
        MultiCurveTrade::CcLgmFxOption {
            id: 5,
            dom_curve_group: 0,
            dom_disc_curve_idx: 0,
            for_curve_group: 1,
            for_disc_curve_idx: 2,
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
        MultiCurveTrade::SavineDslNote {
            id: 6,
            compiled: xccy_dsl,
            currency_curves: vec![(0, 0), (1, 2)],
            currency_fx_indices: vec![None, Some(0)],
            horizon_override: Some(1.0),
            notional: 250_000.0,
            scenario: DslScenarioSpec::GbmMonteCarlo {
                n_paths: 8,
                seed: 2026,
                eq_indices: vec![0],
                asset_currencies: vec![0],
                dividend_yields: vec![0.01],
            },
        },
    ]
}

fn build_default_cam_netting_trades() -> Vec<CamNettingTrade<f64>> {
    let semi_times = vec![0.5, 1.0, 1.5, 2.0];
    let semi_accruals = vec![0.5; 4];
    vec![
        CamNettingTrade::VanillaSwap(CamVanillaSwap {
            ccy_idx: 0,
            notional: 1_000_000.0,
            fixed_rate: 0.0450,
            start_time: 0.0,
            payment_times: semi_times.clone(),
            accruals: semi_accruals.clone(),
            is_payer: true,
        }),
        CamNettingTrade::VanillaSwap(CamVanillaSwap {
            ccy_idx: 1,
            notional: 900_000.0,
            fixed_rate: 0.0295,
            start_time: 0.0,
            payment_times: semi_times.clone(),
            accruals: semi_accruals.clone(),
            is_payer: false,
        }),
        CamNettingTrade::ConstNotionalXccy(CamConstNotionalXccyFixedFloat {
            foreign_ccy_idx: 1,
            domestic_notional: 1_000_000.0,
            foreign_notional: 920_000.0,
            start_time: 0.0,
            payment_times: semi_times,
            accruals: semi_accruals,
            domestic_leg: CamXccyLegKind::Floating { spread: 0.0 },
            foreign_leg: CamXccyLegKind::Floating { spread: -0.0020 },
            receive_foreign_leg: true,
            exchange_initial_notional: false,
            exchange_final_notional: true,
        }),
        CamNettingTrade::FxForward(CamFxForward::from_strike(1, 800_000.0, 1.095, 1.5, true)),
        CamNettingTrade::AmcBermudanSwaption(CamAmcBermudanSwaption {
            ccy_idx: 0,
            notional: 500_000.0,
            fixed_rate: 0.0440,
            exercise_times: vec![0.5, 1.0, 1.5],
            swap_start_times: None,
            payment_times: vec![1.0, 1.5, 2.0],
            accruals: vec![0.5, 0.5, 0.5],
            is_payer: true,
            settlement: BermudanSettlement::Physical,
            exercise_half_width: 0.0,
        }),
    ]
}

fn truncate_label(label: &str, max_chars: usize) -> String {
    let count = label.chars().count();
    if count <= max_chars {
        label.to_owned()
    } else {
        label.chars().take(max_chars).collect()
    }
}

fn compact_factor_code(label: &str) -> &str {
    match label {
        "USD OIS 1Y" => "US.O1",
        "USD OIS 2Y" => "US.O2",
        "USD 3M IRS 1Y" => "US.3M1",
        "USD 3M IRS 2Y" => "US.3M2",
        "EUR OIS 1Y" => "EU.O1",
        "EUR OIS 2Y" => "EU.O2",
        "EUR 6M IRS 1Y" => "EU.6M1",
        "EUR 6M IRS 2Y" => "EU.6M2",
        "EUR/USD XCCY 1Y" => "XC.1Y",
        "EUR/USD XCCY 2Y" => "XC.2Y",
        "EUR/USD FX Spot" => "FX.S",
        "USD Eq Spot" => "EQ.S",
        "USD LGM Alpha" => "US.α",
        "EUR LGM Alpha" => "EU.α",
        "EUR/USD FX Vol" => "FX.σ",
        "USD Eq Vol" => "EQ.σ",
        "Corr USD-EUR" => "ρ.IR",
        "Corr USD-FX" => "ρ.UF",
        "Corr EUR-FX" => "ρ.EF",
        other => other,
    }
}
