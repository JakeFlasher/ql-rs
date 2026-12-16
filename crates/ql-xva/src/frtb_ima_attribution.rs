//! Single-reverse-pass `FRTB-IMA` DAG capital attribution, Bland-Simplex Clarke subdifferential
//! vertex filtering, Scaringi–Bianchetti stratified antithetic Shapley desk allocation, and
//! outward-rounded selective interval Expected Shortfall repricing (`Sui, arXiv:2609.32238`).

use crate::frtb_ima::{
    BaselFrtbImaError, IMA_DENOMINATOR_FLOOR, Ima90BlockScenarioSet, ImaLiquidityHorizon,
    ImaPeriodSet, ImaRiskClass, ImaScope, NmrfSesReport, NmrfStressBucket, PlatZone,
    basel_backtesting_multiplier, compute_empirical_es_acerbi_tasche, compute_imcc_90_blocks,
    compute_nmrf_ses_report, exact_tail_parameters,
};
use std::collections::{BTreeMap, BTreeSet};

/// Trade-level stressed loss vector across `M` trades for a single `NMRF` bucket (`MAR33.16–17`).
#[derive(Clone, Debug, PartialEq)]
pub enum TradeNmrfContribution {
    /// Zero-correlation idiosyncratic credit spread NMRF (`ISES_{CSR,i} = sum_m w_m s_{i,m}`).
    IdiosyncraticCsr(Vec<f64>),
    /// Zero-correlation idiosyncratic equity NMRF (`ISES_{EQ,j} = sum_m w_m s_{j,m}`).
    IdiosyncraticEquity(Vec<f64>),
    /// Systematic / non-idiosyncratic NMRF (`SSES_l = sum_m w_m s_{l,m}`, `rho_SES = 0.6`).
    NonIdiosyncratic(Vec<f64>),
}

impl TradeNmrfContribution {
    #[inline]
    fn trade_slice(&self) -> &[f64] {
        match self {
            Self::IdiosyncraticCsr(v)
            | Self::IdiosyncraticEquity(v)
            | Self::NonIdiosyncratic(v) => v,
        }
    }
}

/// Trading desk `MAR32` eligibility classification used in DAG trade attribution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImaDeskClassification {
    pub desk_id: String,
    pub zone: PlatZone,
}

/// Live historical day `(IMCC, SES)` trade-level tensor record when attributing all 60 rolling days.
#[derive(Clone, Debug, PartialEq)]
pub struct ImaLiveHistoricalDay {
    /// `[risk_class 0..5][horizon 0..5][period 0..3]` matrices of shape `[scenario s][trade m]`.
    pub risk_class_blocks: [[[Vec<Vec<f64>>; 3]; 5]; 5],
    /// Optional explicit unconstrained `All` scope `[horizon 0..5][period 0..3]` matrices;
    /// when `None`, `All` scope scenario-trade losses equal `sum_{k=0}^4 L_{k,j,p}[s][m]`.
    pub all_scope_blocks: Option<[[Vec<Vec<f64>>; 3]; 5]>,
    /// Trade-level `NMRF` stressed loss vectors for that historical day.
    pub nmrf_buckets: Vec<TradeNmrfContribution>,
}

/// Treatment of the prior 59 trading days in the `MAR33.41` 60-day rolling `ACR` window.
#[derive(Clone, Debug, PartialEq)]
pub enum ImaRollingHistoryMode {
    /// Stationary window where all 60 days replicate the current live day (`R^{frozen} = 0`).
    StationaryCurrentDay,
    /// Prior 59 days are frozen historical `(IMCC_{t-1-u}, SES_{t-1-u})` scalars (`u = 1..=59`).
    FrozenPrior59Days(Vec<(f64, f64)>),
    /// Prior 59 days carry live trade-level scenario & NMRF tensors (`R^{frozen} = 0`).
    LivePrior59Days(Vec<ImaLiveHistoricalDay>),
}

/// Complete `(date, trade)` scenario book for single-reverse-pass `FRTB-IMA` `ACR` attribution.
#[derive(Clone, Debug, PartialEq)]
pub struct ImaDagScenarioBook {
    /// Number of live trades `M >= 1`.
    pub num_trades: usize,
    /// Optional trade weights `w_0..w_{M-1}` (defaults to unit weights `1.0`).
    pub trade_weights: Option<Vec<f64>>,
    /// `[risk_class 0..5][horizon 0..5][period 0..3]` matrices of shape `[scenario s][trade m]`.
    pub risk_class_blocks: [[[Vec<Vec<f64>>; 3]; 5]; 5],
    /// Optional explicit unconstrained `All` scope `[horizon 0..5][period 0..3]` matrices;
    /// when `None`, `All` scope scenario-trade losses equal `sum_{k=0}^4 L_{k,j,p}[s][m]`.
    pub all_scope_blocks: Option<[[Vec<Vec<f64>>; 3]; 5]>,
    /// Trade-level `NMRF` stressed loss contributions.
    pub nmrf_buckets: Vec<TradeNmrfContribution>,
    /// Desk traffic-light classifications (`Green`, `Amber`, `Red`, `BacktestDisqualified`).
    pub desks: Vec<ImaDeskClassification>,
    /// `[trade m][desk d]` standalone `SA` capital contributions (`SA_d = sum_m w_m sa_{m,d}`).
    pub trade_desk_sa: Vec<Vec<f64>>,
    /// `[trade m]` `DRC_IMA` capital contributions (`DRC_IMA = sum_m w_m drc_m`).
    pub trade_drc_ima: Vec<f64>,
    /// Bank-wide 250-day `99%` VaR exception count determining `m_c in [1.5, 2.0]`.
    pub bank_wide_var_99_exceptions: usize,
    /// 60-day rolling window specification.
    pub rolling_history: ImaRollingHistoryMode,
    /// Expected Shortfall confidence level (`0.975` per `MAR33.3`).
    pub confidence: f64,
    /// `IMCC` unconstrained-vs-constrained weight (`0.5` per `MAR33.15`).
    pub rho_imcc: f64,
    /// Non-idiosyncratic `NMRF` correlation (`0.6` per `MAR33.17`).
    pub rho_ses: f64,
    /// Whether to enforce the `MAR33.12` `75%` `ES_RC(All) / ES_FC(All)` gate on current day.
    pub enforce_75pct_gate: bool,
}

/// Output of single-reverse-pass `(date, trade)` `FRTB-IMA` `ACR` attribution.
#[derive(Clone, Debug, PartialEq)]
pub struct ImaDagAttributionReport {
    pub acr_total: f64,
    pub c_a: f64,
    pub imcc_current: f64,
    pub ses_current: f64,
    pub amber_plat_surcharge_h: f64,
    pub drc_ima: f64,
    pub sa_fallback: f64,
    pub rolling_branch_active: bool,
    /// Euler/Clarke `ACR` attribution `A_m^{ACR} = w_m * d(ACR)/d(w_m)` for each live trade `m`.
    pub trade_acr_attributions: Vec<f64>,
    /// Current-day `IMCC_{t-1}` Euler attribution per trade `m`.
    pub trade_imcc_current_attributions: Vec<f64>,
    /// Current-day `SES_{t-1}` Euler attribution per trade `m`.
    pub trade_ses_current_attributions: Vec<f64>,
    /// Frozen prior 59-day `ACR` component `R^{frozen}` (`0.0` unless frozen 60d branch is active).
    pub frozen_prior_history_acr: f64,
    /// `sum_{m=0}^{M-1} A_m^{ACR} + R^{frozen}`.
    pub euler_reconstruction_sum: f64,
    /// `|sum_{m=0}^{M-1} A_m^{ACR} + R^{frozen} - ACR|`.
    pub euler_conservation_residual: f64,
    /// Per-scope indirect stress-ratio trade attributions `a_m^{ratio}(c)` (`sum_m a_m^{ratio}(c) == 0`).
    pub scope_ratio_trade_attributions: [Vec<f64>; 6],
    /// `|sum_{m=0}^{M-1} a_m^{ratio}(c)|` for each scope `c in 0..6`.
    pub scope_ratio_cancellation_residuals: [f64; 6],
    /// Scenario-date adjoints `d(ACR)/d(L_{c,j,p}[s])` for the current day across all 90 blocks.
    pub scenario_date_adjoints: [[[Vec<f64>; 3]; 5]; 6],
}

struct RecordedBlockTail {
    num_scenarios: usize,
    es: f64,
    active_tail: Vec<(usize, f64)>,
}

struct RecordedDayForward {
    all_scope_synthesized: Option<[[Vec<Vec<f64>>; 3]; 5]>,
    blocks: [[[RecordedBlockTail; 3]; 5]; 6],
    cascade_es: [[f64; 3]; 6],
    stress_ratios: [f64; 6],
    ratio_strictly_active: [bool; 6],
    imcc_total: f64,
    nmrf_totals: Vec<f64>,
    ses_report: NmrfSesReport<f64>,
    non_id_sum: f64,
}

fn validate_matrix(
    mat: &[Vec<f64>],
    num_trades: usize,
    label: &str,
) -> Result<(), BaselFrtbImaError> {
    if mat.len() < 20 {
        return Err(BaselFrtbImaError::InsufficientScenarios {
            scope: label.to_owned(),
            count: mat.len(),
            min_required: 20,
        });
    }
    for row in mat {
        if row.len() != num_trades {
            return Err(BaselFrtbImaError::InvalidDimension(format!(
                "{label} row length {} != num_trades {num_trades}",
                row.len()
            )));
        }
        if row.iter().any(|v| !v.is_finite()) {
            return Err(BaselFrtbImaError::NonFiniteInput(label.to_owned()));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn forward_record_day(
    num_trades: usize,
    weights: &[f64],
    risk_class_blocks: &[[[Vec<Vec<f64>>; 3]; 5]; 5],
    all_scope_blocks: Option<&[[Vec<Vec<f64>>; 3]; 5]>,
    nmrf_buckets: &[TradeNmrfContribution],
    confidence: f64,
    rho_imcc: f64,
    rho_ses: f64,
    enforce_75pct_gate: bool,
) -> Result<RecordedDayForward, BaselFrtbImaError> {
    for rc in ImaRiskClass::ALL {
        let k = rc.index();
        for horizon in ImaLiquidityHorizon::ALL {
            let j = horizon.index();
            for period in ImaPeriodSet::ALL {
                let p = period.index();
                validate_matrix(
                    &risk_class_blocks[k][j][p],
                    num_trades,
                    &format!("{}:{}:{}d", rc.label(), period.label(), horizon.days()),
                )?;
            }
        }
    }

    let synthesized = if let Some(explicit_all) = all_scope_blocks {
        for horizon in ImaLiquidityHorizon::ALL {
            let j = horizon.index();
            for period in ImaPeriodSet::ALL {
                let p = period.index();
                validate_matrix(
                    &explicit_all[j][p],
                    num_trades,
                    &format!("All:{}:{}d", period.label(), horizon.days()),
                )?;
            }
        }
        None
    } else {
        let mut syn: [[Vec<Vec<f64>>; 3]; 5] =
            std::array::from_fn(|_| std::array::from_fn(|_| Vec::new()));
        for horizon in ImaLiquidityHorizon::ALL {
            let j = horizon.index();
            for period in ImaPeriodSet::ALL {
                let p = period.index();
                let s_len = risk_class_blocks[0][j][p].len();
                for rc in &ImaRiskClass::ALL[1..] {
                    if risk_class_blocks[rc.index()][j][p].len() != s_len {
                        return Err(BaselFrtbImaError::InvalidDimension(format!(
                            "scenario count mismatch across risk classes at {}:{}d",
                            period.label(),
                            horizon.days()
                        )));
                    }
                }
                let mut combined = vec![vec![0.0_f64; num_trades]; s_len];
                for rc in ImaRiskClass::ALL {
                    let src = &risk_class_blocks[rc.index()][j][p];
                    for s in 0..s_len {
                        for m in 0..num_trades {
                            combined[s][m] += src[s][m];
                        }
                    }
                }
                syn[j][p] = combined;
            }
        }
        Some(syn)
    };

    let all_ref = all_scope_blocks.unwrap_or_else(|| synthesized.as_ref().expect("synthesized"));

    let mut cascade_es = [[0.0_f64; 3]; 6];
    let mut blocks_opt: [[[Option<RecordedBlockTail>; 3]; 5]; 6] =
        std::array::from_fn(|_| std::array::from_fn(|_| std::array::from_fn(|_| None)));

    let mut port_losses = Vec::new();
    for scope in ImaScope::ALL {
        let c = scope.index();
        for period in ImaPeriodSet::ALL {
            let p = period.index();
            let mut sum_sq = 0.0_f64;
            for horizon in ImaLiquidityHorizon::ALL {
                let j = horizon.index();
                let mat = match scope {
                    ImaScope::All => &all_ref[j][p],
                    ImaScope::RiskClass(rc) => &risk_class_blocks[rc.index()][j][p],
                };
                port_losses.clear();
                port_losses.reserve(mat.len().saturating_sub(port_losses.capacity()));
                for row in mat {
                    let mut loss = 0.0_f64;
                    for m in 0..num_trades {
                        loss += weights[m] * row[m];
                    }
                    port_losses.push(loss);
                }
                let es_res = compute_empirical_es_acerbi_tasche(&port_losses, confidence)?;
                let (tail_mass, k_tail, theta) = exact_tail_parameters(mat.len(), confidence)?;
                let inv_mass = 1.0 / tail_mass;
                let mut active_tail =
                    Vec::with_capacity(k_tail + usize::from(theta > 0.0 && k_tail < mat.len()));
                for &idx in es_res.sorted_scenario_indices.iter().take(k_tail) {
                    active_tail.push((idx, inv_mass));
                }
                if theta > 0.0 && k_tail < mat.len() {
                    active_tail.push((es_res.sorted_scenario_indices[k_tail], theta * inv_mass));
                }
                let w = horizon.cascade_weight();
                let scaled = w * es_res.es;
                sum_sq += scaled * scaled;
                blocks_opt[c][j][p] = Some(RecordedBlockTail {
                    num_scenarios: mat.len(),
                    es: es_res.es,
                    active_tail,
                });
            }
            cascade_es[c][p] = sum_sq.sqrt();
        }
    }

    let es_fc_all = cascade_es[0][ImaPeriodSet::FullCurrent.index()];
    let es_rc_all = cascade_es[0][ImaPeriodSet::ReducedCurrent.index()];
    if enforce_75pct_gate && es_fc_all > 0.0 && (es_rc_all / es_fc_all) < 0.75 {
        return Err(BaselFrtbImaError::InsufficientReducedSetCoverage {
            ratio: es_rc_all / es_fc_all,
        });
    }

    let mut stress_ratios = [1.0_f64; 6];
    let mut ratio_strictly_active = [false; 6];
    let mut scope_imcc = [0.0_f64; 6];
    for c in 0..6 {
        let fc = cascade_es[c][ImaPeriodSet::FullCurrent.index()];
        let rc = cascade_es[c][ImaPeriodSet::ReducedCurrent.index()];
        let rs = cascade_es[c][ImaPeriodSet::ReducedStressed.index()];
        if rc > IMA_DENOMINATOR_FLOOR && fc > rc {
            stress_ratios[c] = fc / rc;
            ratio_strictly_active[c] = true;
        } else {
            stress_ratios[c] = 1.0;
            ratio_strictly_active[c] = false;
        }
        scope_imcc[c] = rs * stress_ratios[c];
    }
    let constrained_sum: f64 = scope_imcc[1..6].iter().sum();
    let imcc_total = rho_imcc * scope_imcc[0] + (1.0 - rho_imcc) * constrained_sum;

    let mut nmrf_totals = Vec::with_capacity(nmrf_buckets.len());
    let mut scalar_buckets = Vec::with_capacity(nmrf_buckets.len());
    let mut non_id_sum = 0.0_f64;
    for b in nmrf_buckets {
        let row = b.trade_slice();
        if row.len() != num_trades {
            return Err(BaselFrtbImaError::InvalidDimension(
                "TradeNmrfContribution length mismatch".to_owned(),
            ));
        }
        if row.iter().any(|v| !v.is_finite()) {
            return Err(BaselFrtbImaError::NonFiniteInput(
                "TradeNmrfContribution".to_owned(),
            ));
        }
        let mut tot = 0.0_f64;
        for m in 0..num_trades {
            tot += weights[m] * row[m];
        }
        if tot < -1e-13 {
            return Err(BaselFrtbImaError::InvalidParameter(
                "portfolio NMRF bucket stressed ES cannot be negative".to_owned(),
            ));
        }
        let tot_clamped = tot.max(0.0);
        nmrf_totals.push(tot_clamped);
        match b {
            TradeNmrfContribution::IdiosyncraticCsr(_) => {
                scalar_buckets.push(NmrfStressBucket::IdiosyncraticCsr(tot_clamped));
            }
            TradeNmrfContribution::IdiosyncraticEquity(_) => {
                scalar_buckets.push(NmrfStressBucket::IdiosyncraticEquity(tot_clamped));
            }
            TradeNmrfContribution::NonIdiosyncratic(_) => {
                non_id_sum += tot_clamped;
                scalar_buckets.push(NmrfStressBucket::NonIdiosyncratic(tot_clamped));
            }
        }
    }
    let ses_report = compute_nmrf_ses_report(&scalar_buckets, rho_ses);

    let blocks = blocks_opt
        .map(|by_h| by_h.map(|by_p| by_p.map(|opt| opt.expect("initialized recorded block"))));

    Ok(RecordedDayForward {
        all_scope_synthesized: synthesized,
        blocks,
        cascade_es,
        stress_ratios,
        ratio_strictly_active,
        imcc_total,
        nmrf_totals,
        ses_report,
        non_id_sum,
    })
}

#[allow(clippy::too_many_arguments)]
fn reverse_accumulate_day(
    num_trades: usize,
    weights: &[f64],
    risk_class_blocks: &[[[Vec<Vec<f64>>; 3]; 5]; 5],
    all_scope_blocks: Option<&[[Vec<Vec<f64>>; 3]; 5]>,
    nmrf_buckets: &[TradeNmrfContribution],
    recorded: &RecordedDayForward,
    rho_imcc: f64,
    rho_ses: f64,
    bar_imcc: f64,
    bar_ses: f64,
    trade_acr_out: &mut [f64],
    mut unit_imcc_out: Option<&mut [f64]>,
    mut unit_ses_out: Option<&mut [f64]>,
    mut ratio_diag_out: Option<&mut [Vec<f64>; 6]>,
    mut scenario_adjoints_out: Option<&mut [[[Vec<f64>; 3]; 5]; 6]>,
) {
    let all_ref = all_scope_blocks.unwrap_or_else(|| {
        recorded
            .all_scope_synthesized
            .as_ref()
            .expect("synthesized")
    });

    for scope in ImaScope::ALL {
        let c = scope.index();
        let scope_weight = if c == 0 { rho_imcc } else { 1.0 - rho_imcc };
        let fc = recorded.cascade_es[c][ImaPeriodSet::FullCurrent.index()];
        let rc = recorded.cascade_es[c][ImaPeriodSet::ReducedCurrent.index()];
        let rs = recorded.cascade_es[c][ImaPeriodSet::ReducedStressed.index()];

        let (d_imcc_c_d_fc, d_imcc_c_d_rc) = if recorded.ratio_strictly_active[c] {
            (rs / rc, -rs * fc / (rc * rc))
        } else {
            (0.0, 0.0)
        };
        let d_imcc_c_d_rs = recorded.stress_ratios[c];
        let d_imcc_c_d_p = [d_imcc_c_d_fc, d_imcc_c_d_rc, d_imcc_c_d_rs];

        for period in ImaPeriodSet::ALL {
            let p = period.index();
            let casc = recorded.cascade_es[c][p];
            let d_scope_imcc = d_imcc_c_d_p[p];
            let unit_bar_casc = scope_weight * d_scope_imcc;
            let acr_bar_casc = bar_imcc * unit_bar_casc;

            for horizon in ImaLiquidityHorizon::ALL {
                let j = horizon.index();
                let blk = &recorded.blocks[c][j][p];
                if let Some(scen_adj) = scenario_adjoints_out.as_deref_mut() {
                    scen_adj[c][j][p].resize(blk.num_scenarios, 0.0);
                }
                if casc <= IMA_DENOMINATOR_FLOOR {
                    continue;
                }
                let w = horizon.cascade_weight();
                let d_casc_d_es = (w * w * blk.es) / casc;
                let unit_bar_es = unit_bar_casc * d_casc_d_es;
                let acr_bar_es = acr_bar_casc * d_casc_d_es;
                let ratio_bar_es = if p < 2 && recorded.ratio_strictly_active[c] {
                    d_scope_imcc * d_casc_d_es
                } else {
                    0.0
                };

                if acr_bar_es == 0.0
                    && unit_imcc_out.is_none()
                    && (ratio_bar_es == 0.0 || ratio_diag_out.is_none())
                {
                    continue;
                }

                let mat = match scope {
                    ImaScope::All => &all_ref[j][p],
                    ImaScope::RiskClass(rc_enum) => &risk_class_blocks[rc_enum.index()][j][p],
                };

                for &(s_idx, tail_w) in &blk.active_tail {
                    let row = &mat[s_idx];
                    let scen_acr_adj = acr_bar_es * tail_w;
                    if let Some(scen_adj) = scenario_adjoints_out.as_deref_mut() {
                        scen_adj[c][j][p][s_idx] = scen_acr_adj;
                    }
                    let scen_unit_adj = unit_bar_es * tail_w;
                    let scen_ratio_adj = ratio_bar_es * tail_w;

                    for m in 0..num_trades {
                        let wm_loss = weights[m] * row[m];
                        trade_acr_out[m] += scen_acr_adj * wm_loss;
                        if let Some(u_imcc) = unit_imcc_out.as_deref_mut() {
                            u_imcc[m] += scen_unit_adj * wm_loss;
                        }
                        if scen_ratio_adj != 0.0
                            && let Some(r_diag) = ratio_diag_out.as_deref_mut()
                        {
                            r_diag[c][m] += scen_ratio_adj * wm_loss;
                        }
                    }
                }
            }
        }
    }

    let rho_sq = rho_ses * rho_ses;
    for (b_idx, bucket) in nmrf_buckets.iter().enumerate() {
        let tot = recorded.nmrf_totals[b_idx];
        let unit_bar_bucket = match bucket {
            TradeNmrfContribution::IdiosyncraticCsr(_) => {
                if recorded.ses_report.idiosyncratic_csr_ses > IMA_DENOMINATOR_FLOOR {
                    tot / recorded.ses_report.idiosyncratic_csr_ses
                } else {
                    0.0
                }
            }
            TradeNmrfContribution::IdiosyncraticEquity(_) => {
                if recorded.ses_report.idiosyncratic_equity_ses > IMA_DENOMINATOR_FLOOR {
                    tot / recorded.ses_report.idiosyncratic_equity_ses
                } else {
                    0.0
                }
            }
            TradeNmrfContribution::NonIdiosyncratic(_) => {
                if recorded.ses_report.non_idiosyncratic_ses > IMA_DENOMINATOR_FLOOR {
                    (rho_sq * recorded.non_id_sum + (1.0 - rho_sq) * tot)
                        / recorded.ses_report.non_idiosyncratic_ses
                } else {
                    0.0
                }
            }
        };
        if unit_bar_bucket == 0.0 {
            continue;
        }
        let acr_bar_bucket = bar_ses * unit_bar_bucket;
        let row = bucket.trade_slice();
        for m in 0..num_trades {
            let wm_s = weights[m] * row[m];
            trade_acr_out[m] += acr_bar_bucket * wm_s;
            if let Some(u_ses) = unit_ses_out.as_deref_mut() {
                u_ses[m] += unit_bar_bucket * wm_s;
            }
        }
    }
}

/// Evaluate exact `ACR` from an [`ImaDagScenarioBook`] (forward pass only).
pub fn evaluate_frtb_ima_acr_from_dag_book(
    book: &ImaDagScenarioBook,
) -> Result<f64, BaselFrtbImaError> {
    Ok(attribute_frtb_ima_acr_dag(book)?.acr_total)
}

/// Propagate exact Euler/Clarke adjoints in a single reverse pass from `ACR` down to every
/// live trade `m` and scenario date `s` across the 90-block `FRTB-IMA` computation DAG.
pub fn attribute_frtb_ima_acr_dag(
    book: &ImaDagScenarioBook,
) -> Result<ImaDagAttributionReport, BaselFrtbImaError> {
    let m_trades = book.num_trades;
    if m_trades == 0 {
        return Err(BaselFrtbImaError::InvalidDimension(
            "num_trades must be >= 1".to_owned(),
        ));
    }
    if book.desks.is_empty() {
        return Err(BaselFrtbImaError::InvalidDimension(
            "desks must be non-empty".to_owned(),
        ));
    }
    if !book.rho_imcc.is_finite() || !(0.0..=1.0).contains(&book.rho_imcc) {
        return Err(BaselFrtbImaError::InvalidParameter(
            "rho_imcc must lie in [0, 1]".to_owned(),
        ));
    }
    if !book.rho_ses.is_finite() || !(0.0..=1.0).contains(&book.rho_ses) {
        return Err(BaselFrtbImaError::InvalidParameter(
            "rho_ses must lie in [0, 1]".to_owned(),
        ));
    }

    let unit_weights;
    let weights: &[f64] = if let Some(w) = &book.trade_weights {
        if w.len() != m_trades {
            return Err(BaselFrtbImaError::InvalidDimension(
                "trade_weights length != num_trades".to_owned(),
            ));
        }
        if w.iter().any(|x| !x.is_finite()) {
            return Err(BaselFrtbImaError::NonFiniteInput(
                "trade_weights".to_owned(),
            ));
        }
        w
    } else {
        unit_weights = vec![1.0_f64; m_trades];
        &unit_weights
    };

    let d_desks = book.desks.len();
    let mut seen_desks = BTreeSet::new();
    for desk in &book.desks {
        if desk.desk_id.trim().is_empty() || !seen_desks.insert(desk.desk_id.as_str()) {
            return Err(BaselFrtbImaError::DuplicateDeskId(desk.desk_id.clone()));
        }
    }
    if book.trade_desk_sa.len() != m_trades
        || book.trade_desk_sa.iter().any(|r| r.len() != d_desks)
        || book.trade_drc_ima.len() != m_trades
    {
        return Err(BaselFrtbImaError::InvalidDimension(
            "trade_desk_sa / trade_drc_ima dimension mismatch".to_owned(),
        ));
    }
    if book
        .trade_desk_sa
        .iter()
        .flatten()
        .chain(book.trade_drc_ima.iter())
        .any(|v| !v.is_finite())
    {
        return Err(BaselFrtbImaError::NonFiniteInput(
            "trade SA or DRC inputs".to_owned(),
        ));
    }

    let mut desk_sa = vec![0.0_f64; d_desks];
    for m in 0..m_trades {
        for d in 0..d_desks {
            desk_sa[d] += weights[m] * book.trade_desk_sa[m][d];
        }
    }
    if desk_sa.iter().any(|&sa| sa < -1e-13) {
        return Err(BaselFrtbImaError::InvalidParameter(
            "aggregated desk SA cannot be negative".to_owned(),
        ));
    }

    let mut raw_drc = 0.0_f64;
    for m in 0..m_trades {
        raw_drc += weights[m] * book.trade_drc_ima[m];
    }
    if raw_drc < -1e-13 {
        return Err(BaselFrtbImaError::InvalidParameter(
            "aggregated DRC_IMA cannot be negative".to_owned(),
        ));
    }

    let has_eligible_desks = book.desks.iter().any(|d| d.zone.is_ima_eligible());

    let day0 = forward_record_day(
        m_trades,
        weights,
        &book.risk_class_blocks,
        book.all_scope_blocks.as_ref(),
        &book.nmrf_buckets,
        book.confidence,
        book.rho_imcc,
        book.rho_ses,
        book.enforce_75pct_gate && has_eligible_desks,
    )?;

    let live_prior_recorded = match &book.rolling_history {
        ImaRollingHistoryMode::StationaryCurrentDay => Vec::new(),
        ImaRollingHistoryMode::FrozenPrior59Days(prior) => {
            if prior.len() != 59 {
                return Err(BaselFrtbImaError::InvalidDimension(format!(
                    "FrozenPrior59Days requires 59 entries, got {}",
                    prior.len()
                )));
            }
            if prior.iter().any(|(imcc, ses)| {
                !imcc.is_finite() || *imcc < 0.0 || !ses.is_finite() || *ses < 0.0
            }) {
                return Err(BaselFrtbImaError::InvalidParameter(
                    "FrozenPrior59Days entries must be finite and non-negative".to_owned(),
                ));
            }
            Vec::new()
        }
        ImaRollingHistoryMode::LivePrior59Days(days) => {
            if days.len() != 59 {
                return Err(BaselFrtbImaError::InvalidDimension(format!(
                    "LivePrior59Days requires 59 entries, got {}",
                    days.len()
                )));
            }
            let mut rec = Vec::with_capacity(59);
            for day in days {
                rec.push(forward_record_day(
                    m_trades,
                    weights,
                    &day.risk_class_blocks,
                    day.all_scope_blocks.as_ref(),
                    &day.nmrf_buckets,
                    book.confidence,
                    book.rho_imcc,
                    book.rho_ses,
                    false,
                )?);
            }
            rec
        }
    };

    let imcc_current = if has_eligible_desks {
        day0.imcc_total
    } else {
        0.0
    };
    let ses_current = if has_eligible_desks {
        day0.ses_report.total_ses
    } else {
        0.0
    };
    let drc_ima = if has_eligible_desks {
        raw_drc.max(0.0)
    } else {
        0.0
    };

    let m_c = basel_backtesting_multiplier(book.bank_wide_var_99_exceptions);
    let (avg_imcc, avg_ses) = if !has_eligible_desks {
        (0.0, 0.0)
    } else {
        match &book.rolling_history {
            ImaRollingHistoryMode::StationaryCurrentDay => (imcc_current, ses_current),
            ImaRollingHistoryMode::FrozenPrior59Days(prior) => {
                let s_i = imcc_current + prior.iter().map(|(x, _)| *x).sum::<f64>();
                let s_s = ses_current + prior.iter().map(|(_, y)| *y).sum::<f64>();
                (s_i / 60.0, s_s / 60.0)
            }
            ImaRollingHistoryMode::LivePrior59Days(_) => {
                let s_i = imcc_current
                    + live_prior_recorded
                        .iter()
                        .map(|r| r.imcc_total)
                        .sum::<f64>();
                let s_s = ses_current
                    + live_prior_recorded
                        .iter()
                        .map(|r| r.ses_report.total_ses)
                        .sum::<f64>();
                (s_i / 60.0, s_s / 60.0)
            }
        }
    };

    let current_branch = imcc_current + ses_current;
    let rolling_branch = m_c * avg_imcc + avg_ses;
    let rolling_branch_active = rolling_branch > current_branch;
    let c_a = if rolling_branch_active {
        rolling_branch
    } else {
        current_branch
    };

    let mut sa_green = 0.0_f64;
    let mut sa_amber = 0.0_f64;
    let mut sa_fallback = 0.0_f64;
    for (d, desk) in book.desks.iter().enumerate() {
        let sa_d = desk_sa[d].max(0.0);
        match desk.zone {
            PlatZone::Green => sa_green += sa_d,
            PlatZone::Amber => sa_amber += sa_d,
            PlatZone::Red | PlatZone::BacktestDisqualified => sa_fallback += sa_d,
        }
    }
    let sa_elig = sa_green + sa_amber;
    let x_amber = if sa_amber > 0.0 && sa_elig > IMA_DENOMINATOR_FLOOR {
        sa_amber / sa_elig
    } else {
        0.0
    };
    let surcharge_active = has_eligible_desks && x_amber > 0.0 && sa_elig > c_a;
    let amber_plat_surcharge_h = if surcharge_active {
        0.5 * x_amber * (sa_elig - c_a)
    } else {
        0.0
    };
    let acr_total = c_a + amber_plat_surcharge_h + drc_ima + sa_fallback;

    // Single reverse pass from bar_acr = 1.0
    let mut bar_c_a = 1.0_f64;
    let bar_h = 1.0_f64;
    let bar_drc = if has_eligible_desks && raw_drc > 0.0 {
        1.0
    } else {
        0.0
    };
    let mut bar_desk_sa = vec![0.0_f64; d_desks];

    if surcharge_active {
        let gap = sa_elig - c_a;
        let bar_x_amber = 0.5 * gap * bar_h;
        let bar_sa_elig = 0.5 * x_amber * bar_h;
        bar_c_a -= 0.5 * x_amber * bar_h;
        let d_x_d_green = -sa_amber / (sa_elig * sa_elig);
        let d_x_d_amber = sa_green / (sa_elig * sa_elig);
        for (d, desk) in book.desks.iter().enumerate() {
            match desk.zone {
                PlatZone::Green => {
                    bar_desk_sa[d] += bar_sa_elig + bar_x_amber * d_x_d_green;
                }
                PlatZone::Amber => {
                    bar_desk_sa[d] += bar_sa_elig + bar_x_amber * d_x_d_amber;
                }
                PlatZone::Red | PlatZone::BacktestDisqualified => {}
            }
        }
    }
    for (d, desk) in book.desks.iter().enumerate() {
        if !desk.zone.is_ima_eligible() {
            bar_desk_sa[d] += 1.0;
        }
    }

    let mut trade_acr_attributions = vec![0.0_f64; m_trades];
    for m in 0..m_trades {
        let mut sa_contrib = 0.0_f64;
        for d in 0..d_desks {
            sa_contrib += bar_desk_sa[d] * book.trade_desk_sa[m][d];
        }
        trade_acr_attributions[m] += weights[m] * (bar_drc * book.trade_drc_ima[m] + sa_contrib);
    }

    let mut frozen_prior_history_acr = 0.0_f64;
    let (bar_imcc_0, bar_ses_0) = if !has_eligible_desks {
        (0.0, 0.0)
    } else if !rolling_branch_active {
        (bar_c_a, bar_c_a)
    } else {
        match &book.rolling_history {
            ImaRollingHistoryMode::StationaryCurrentDay => (bar_c_a * m_c, bar_c_a),
            ImaRollingHistoryMode::FrozenPrior59Days(prior) => {
                let frozen_c_a: f64 = prior
                    .iter()
                    .map(|(imcc_u, ses_u)| (m_c / 60.0) * *imcc_u + (*ses_u / 60.0))
                    .sum();
                frozen_prior_history_acr = bar_c_a * frozen_c_a;
                (bar_c_a * (m_c / 60.0), bar_c_a / 60.0)
            }
            ImaRollingHistoryMode::LivePrior59Days(days) => {
                let bar_imcc_u = bar_c_a * (m_c / 60.0);
                let bar_ses_u = bar_c_a / 60.0;
                let mut prior_sum = vec![0.0_f64; m_trades];
                let mut prior_comp = vec![0.0_f64; m_trades];
                let mut day_buf = vec![0.0_f64; m_trades];
                for (day_spec, rec_u) in days.iter().zip(live_prior_recorded.iter()) {
                    day_buf.fill(0.0);
                    reverse_accumulate_day(
                        m_trades,
                        weights,
                        &day_spec.risk_class_blocks,
                        day_spec.all_scope_blocks.as_ref(),
                        &day_spec.nmrf_buckets,
                        rec_u,
                        book.rho_imcc,
                        book.rho_ses,
                        bar_imcc_u,
                        bar_ses_u,
                        &mut day_buf,
                        None,
                        None,
                        None,
                        None,
                    );
                    for m in 0..m_trades {
                        let y = day_buf[m] - prior_comp[m];
                        let t = prior_sum[m] + y;
                        prior_comp[m] = (t - prior_sum[m]) - y;
                        prior_sum[m] = t;
                    }
                }
                for m in 0..m_trades {
                    trade_acr_attributions[m] += prior_sum[m];
                }
                (bar_imcc_u, bar_ses_u)
            }
        }
    };

    let mut trade_imcc_current_attributions = vec![0.0_f64; m_trades];
    let mut trade_ses_current_attributions = vec![0.0_f64; m_trades];
    let mut scope_ratio_trade_attributions: [Vec<f64>; 6] =
        std::array::from_fn(|_| vec![0.0_f64; m_trades]);
    let mut scenario_date_adjoints: [[[Vec<f64>; 3]; 5]; 6] =
        std::array::from_fn(|_| std::array::from_fn(|_| std::array::from_fn(|_| Vec::new())));

    if has_eligible_desks {
        reverse_accumulate_day(
            m_trades,
            weights,
            &book.risk_class_blocks,
            book.all_scope_blocks.as_ref(),
            &book.nmrf_buckets,
            &day0,
            book.rho_imcc,
            book.rho_ses,
            bar_imcc_0,
            bar_ses_0,
            &mut trade_acr_attributions,
            Some(&mut trade_imcc_current_attributions),
            Some(&mut trade_ses_current_attributions),
            Some(&mut scope_ratio_trade_attributions),
            Some(&mut scenario_date_adjoints),
        );
    } else {
        for c in 0..6 {
            for j in 0..5 {
                for p in 0..3 {
                    scenario_date_adjoints[c][j][p] = vec![0.0; day0.blocks[c][j][p].num_scenarios];
                }
            }
        }
    }

    let scope_ratio_cancellation_residuals: [f64; 6] =
        std::array::from_fn(|c| scope_ratio_trade_attributions[c].iter().sum::<f64>().abs());
    let euler_reconstruction_sum =
        trade_acr_attributions.iter().sum::<f64>() + frozen_prior_history_acr;
    let euler_conservation_residual = (euler_reconstruction_sum - acr_total).abs();

    Ok(ImaDagAttributionReport {
        acr_total,
        c_a,
        imcc_current,
        ses_current,
        amber_plat_surcharge_h,
        drc_ima,
        sa_fallback,
        rolling_branch_active,
        trade_acr_attributions,
        trade_imcc_current_attributions,
        trade_ses_current_attributions,
        frozen_prior_history_acr,
        euler_reconstruction_sum,
        euler_conservation_residual,
        scope_ratio_trade_attributions,
        scope_ratio_cancellation_residuals,
        scenario_date_adjoints,
    })
}

/// Termination status of the self-contained Two-Phase Bland's-rule Simplex LP solver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlandSimplexStatus {
    Optimal,
    Infeasible,
    Unbounded,
}

/// Solution returned by [`solve_lp_two_phase_bland`].
#[derive(Clone, Debug, PartialEq)]
pub struct BlandSimplexSolution {
    pub status: BlandSimplexStatus,
    pub primal: Vec<f64>,
    pub objective: f64,
    pub phase1_pivots: usize,
    pub phase2_pivots: usize,
}

fn run_bland_simplex_phase(
    tableau: &mut [Vec<f64>],
    rhs: &mut [f64],
    basis: &mut [usize],
    costs: &[f64],
    active_vars: usize,
    max_pivots: usize,
) -> Result<(BlandSimplexStatus, usize), BaselFrtbImaError> {
    let m = tableau.len();
    let mut pivots = 0_usize;
    let mut in_basis = vec![false; active_vars];
    let mut rc = vec![0.0_f64; active_vars];

    loop {
        in_basis.fill(false);
        for &b in basis.iter() {
            if b < active_vars {
                in_basis[b] = true;
            }
        }
        for j in 0..active_vars {
            if in_basis[j] {
                rc[j] = 0.0;
            } else {
                let mut z_j = 0.0_f64;
                for i in 0..m {
                    let cb = costs[basis[i]];
                    if cb != 0.0 {
                        z_j += cb * tableau[i][j];
                    }
                }
                rc[j] = costs[j] - z_j;
            }
        }

        // Bland's rule (entering): smallest variable index with positive reduced cost.
        let Some(enter) = (0..active_vars).find(|&j| !in_basis[j] && rc[j] > 1e-11) else {
            return Ok((BlandSimplexStatus::Optimal, pivots));
        };

        // Bland's rule (leaving): minimum non-negative ratio rhs[i] / T[i][enter],
        // breaking ties by smallest basic variable index basis[i].
        let mut best_row: Option<usize> = None;
        let mut best_ratio = f64::INFINITY;
        for i in 0..m {
            let a_ie = tableau[i][enter];
            if a_ie > 1e-11 {
                let ratio = rhs[i].max(0.0) / a_ie;
                let tol = 1e-12 * (1.0 + best_ratio.min(ratio));
                match best_row {
                    None => {
                        best_row = Some(i);
                        best_ratio = ratio;
                    }
                    Some(prev_r) => {
                        if ratio + tol < best_ratio {
                            best_row = Some(i);
                            best_ratio = ratio;
                        } else if (ratio - best_ratio).abs() <= tol && basis[i] < basis[prev_r] {
                            best_row = Some(i);
                            best_ratio = best_ratio.min(ratio);
                        }
                    }
                }
            }
        }

        let Some(leave_row) = best_row else {
            return Ok((BlandSimplexStatus::Unbounded, pivots));
        };

        if pivots >= max_pivots {
            return Err(BaselFrtbImaError::LpSolverFailure(format!(
                "Bland Simplex exceeded max_pivots={max_pivots}"
            )));
        }

        pivot_gauss_jordan(tableau, rhs, basis, leave_row, enter, active_vars);
        pivots += 1;
    }
}

fn pivot_gauss_jordan(
    tableau: &mut [Vec<f64>],
    rhs: &mut [f64],
    basis: &mut [usize],
    leave_row: usize,
    enter_col: usize,
    active_vars: usize,
) {
    let piv = tableau[leave_row][enter_col];
    let inv_piv = 1.0 / piv;
    for val in tableau[leave_row].iter_mut().take(active_vars) {
        *val *= inv_piv;
    }
    tableau[leave_row][enter_col] = 1.0;
    rhs[leave_row] = (rhs[leave_row] * inv_piv).max(0.0);

    let pivot_row_copy: Vec<f64> = tableau[leave_row][..active_vars].to_vec();
    let pivot_rhs = rhs[leave_row];

    for i in 0..tableau.len() {
        if i == leave_row {
            continue;
        }
        let factor = tableau[i][enter_col];
        if factor == 0.0 {
            continue;
        }
        for (cell, &p_val) in tableau[i][..active_vars]
            .iter_mut()
            .zip(pivot_row_copy.iter())
        {
            *cell -= factor * p_val;
        }
        tableau[i][enter_col] = 0.0;
        let updated_rhs = rhs[i] - factor * pivot_rhs;
        rhs[i] = if updated_rhs > -1e-13 && updated_rhs < 0.0 {
            0.0
        } else {
            updated_rhs
        };
    }
    basis[leave_row] = enter_col;
}

/// Self-contained Two-Phase Simplex LP solver with Bland's anti-cycling rule for
/// `max c^T x` subject to `A_ub x <= b_ub` and `x >= 0`.
pub fn solve_lp_two_phase_bland(
    a_ub: &[Vec<f64>],
    b_ub: &[f64],
    c_max: &[f64],
    max_pivots: usize,
) -> Result<BlandSimplexSolution, BaselFrtbImaError> {
    let n = c_max.len();
    let m = a_ub.len();
    if b_ub.len() != m || a_ub.iter().any(|r| r.len() != n) {
        return Err(BaselFrtbImaError::InvalidDimension(
            "LP matrix/vector dimension mismatch".to_owned(),
        ));
    }
    if c_max
        .iter()
        .chain(b_ub.iter())
        .chain(a_ub.iter().flatten())
        .any(|v| !v.is_finite())
    {
        return Err(BaselFrtbImaError::NonFiniteInput("LP inputs".to_owned()));
    }

    if m == 0 {
        if c_max.iter().any(|&c| c > 1e-12) {
            return Ok(BlandSimplexSolution {
                status: BlandSimplexStatus::Unbounded,
                primal: vec![0.0; n],
                objective: f64::INFINITY,
                phase1_pivots: 0,
                phase2_pivots: 0,
            });
        }
        return Ok(BlandSimplexSolution {
            status: BlandSimplexStatus::Optimal,
            primal: vec![0.0; n],
            objective: 0.0,
            phase1_pivots: 0,
            phase2_pivots: 0,
        });
    }

    let neg_rows: Vec<usize> = (0..m).filter(|&i| b_ub[i] < -1e-13).collect();
    let n_art = neg_rows.len();
    let total_vars = n + m + n_art;

    let mut tableau = vec![vec![0.0_f64; total_vars]; m];
    let mut rhs = vec![0.0_f64; m];
    let mut basis = vec![0_usize; m];
    let mut art_counter = 0_usize;

    for i in 0..m {
        if b_ub[i] < -1e-13 {
            for j in 0..n {
                tableau[i][j] = -a_ub[i][j];
            }
            tableau[i][n + i] = -1.0;
            let art_col = n + m + art_counter;
            tableau[i][art_col] = 1.0;
            rhs[i] = -b_ub[i];
            basis[i] = art_col;
            art_counter += 1;
        } else {
            tableau[i][..n].copy_from_slice(&a_ub[i]);
            tableau[i][n + i] = 1.0;
            rhs[i] = b_ub[i].max(0.0);
            basis[i] = n + i;
        }
    }

    let mut phase1_pivots = 0_usize;
    if n_art > 0 {
        let mut p1_costs = vec![0.0_f64; total_vars];
        for col in p1_costs.iter_mut().skip(n + m) {
            *col = -1.0;
        }
        let (p1_status, p1_piv) = run_bland_simplex_phase(
            &mut tableau,
            &mut rhs,
            &mut basis,
            &p1_costs,
            total_vars,
            max_pivots,
        )?;
        phase1_pivots = p1_piv;
        if p1_status != BlandSimplexStatus::Optimal {
            return Ok(BlandSimplexSolution {
                status: BlandSimplexStatus::Infeasible,
                primal: vec![0.0; n],
                objective: f64::NEG_INFINITY,
                phase1_pivots,
                phase2_pivots: 0,
            });
        }
        let mut art_sum = 0.0_f64;
        for i in 0..m {
            if basis[i] >= n + m {
                art_sum += rhs[i];
            }
        }
        if art_sum > 1e-8 {
            return Ok(BlandSimplexSolution {
                status: BlandSimplexStatus::Infeasible,
                primal: vec![0.0; n],
                objective: f64::NEG_INFINITY,
                phase1_pivots,
                phase2_pivots: 0,
            });
        }
        // Pivot any degenerate zero-level artificial variables out of the basis.
        let mut keep_rows = vec![true; m];
        for i in 0..m {
            if basis[i] >= n + m {
                if let Some(col) = (0..(n + m)).find(|&j| tableau[i][j].abs() > 1e-11) {
                    pivot_gauss_jordan(&mut tableau, &mut rhs, &mut basis, i, col, total_vars);
                    phase1_pivots += 1;
                } else {
                    keep_rows[i] = false;
                }
            }
        }
        if keep_rows.iter().any(|&k| !k) {
            let mut new_tab = Vec::new();
            let mut new_rhs = Vec::new();
            let mut new_basis = Vec::new();
            for i in 0..m {
                if keep_rows[i] {
                    new_tab.push(tableau[i][..(n + m)].to_vec());
                    new_rhs.push(rhs[i]);
                    new_basis.push(basis[i]);
                }
            }
            tableau = new_tab;
            rhs = new_rhs;
            basis = new_basis;
        }
    }

    let phase2_vars = n + m;
    let mut p2_costs = vec![0.0_f64; phase2_vars];
    p2_costs[..n].copy_from_slice(c_max);

    let (p2_status, phase2_pivots) = run_bland_simplex_phase(
        &mut tableau,
        &mut rhs,
        &mut basis,
        &p2_costs,
        phase2_vars,
        max_pivots,
    )?;

    if p2_status != BlandSimplexStatus::Optimal {
        return Ok(BlandSimplexSolution {
            status: p2_status,
            primal: vec![0.0; n],
            objective: f64::INFINITY,
            phase1_pivots,
            phase2_pivots,
        });
    }

    let mut primal = vec![0.0_f64; n];
    for (i, &b_col) in basis.iter().enumerate() {
        if b_col < n {
            primal[b_col] = rhs[i].max(0.0);
        }
    }
    let objective: f64 = primal.iter().zip(c_max.iter()).map(|(x, c)| x * c).sum();

    Ok(BlandSimplexSolution {
        status: BlandSimplexStatus::Optimal,
        primal,
        objective,
        phase1_pivots,
        phase2_pivots,
    })
}

/// Solve the strict directional realizability LP:
/// `max mu` s.t. `-1 <= d_m <= 1`, `mu >= 0`, and `diff_rows[k] . d - mu >= 0` for all `k`.
fn solve_directional_realizability_lp(
    num_trades: usize,
    diff_rows: &[Vec<f64>],
) -> Result<(f64, Vec<f64>, usize), BaselFrtbImaError> {
    if diff_rows.is_empty() {
        return Ok((1.0, vec![0.0; num_trades], 0));
    }
    // Substitute u_m = d_m + 1 in [0, 2], x = (u_0, ..., u_{M-1}, mu) >= 0:
    // 1) u_m <= 2 for m = 0..M
    // 2) -diff_rows[k] . u + mu <= -sum_m diff_rows[k][m]
    let n_vars = num_trades + 1;
    let n_rows = num_trades + diff_rows.len();
    let mut a_ub = Vec::with_capacity(n_rows);
    let mut b_ub = Vec::with_capacity(n_rows);

    for m in 0..num_trades {
        let mut row = vec![0.0_f64; n_vars];
        row[m] = 1.0;
        a_ub.push(row);
        b_ub.push(2.0);
    }
    for diff in diff_rows {
        let mut row = vec![0.0_f64; n_vars];
        let mut sum_diff = 0.0_f64;
        for m in 0..num_trades {
            row[m] = -diff[m];
            sum_diff += diff[m];
        }
        row[num_trades] = 1.0;
        a_ub.push(row);
        b_ub.push(-sum_diff);
    }

    let mut c_max = vec![0.0_f64; n_vars];
    c_max[num_trades] = 1.0;

    let sol = solve_lp_two_phase_bland(&a_ub, &b_ub, &c_max, 10_000)?;
    if sol.status != BlandSimplexStatus::Optimal {
        return Err(BaselFrtbImaError::LpSolverFailure(format!(
            "unexpected realizability LP status: {:?}",
            sol.status
        )));
    }
    let mu = sol.objective.max(0.0);
    let d: Vec<f64> = (0..num_trades).map(|m| sol.primal[m] - 1.0).collect();
    Ok((mu, d, sol.phase1_pivots + sol.phase2_pivots))
}

/// Candidate algebraic vertex of the Expected Shortfall Clarke subdifferential at a VaR tie.
#[derive(Clone, Debug, PartialEq)]
pub struct ClarkeCandidateVertex {
    /// Scenario indices selected from `tied_scenarios` into the active tail.
    pub selected_tied_scenarios: Vec<usize>,
    /// Trade-weight subgradient `g^{(v)} in R^M`.
    pub subgradient: Vec<f64>,
    /// Maximum strict separation margin `mu* >= 0` on `||d||_inf <= 1`.
    pub realizability_margin: f64,
    /// Perturbation witness `d* in [-1, 1]^M` achieving `mu*`.
    pub witness_direction: Vec<f64>,
    /// True iff `mu* > 1e-9` (geometrically realizable under a trade-weight perturbation).
    pub is_realizable: bool,
    /// Total Phase-I + Phase-II Bland Simplex pivots used to test this candidate.
    pub simplex_pivots: usize,
}

/// Full Clarke subdifferential analysis of empirical Expected Shortfall at trade weights `w_0`.
#[derive(Clone, Debug, PartialEq)]
pub struct ClarkeSubdiffAnalysis {
    pub es_value: f64,
    pub var_cutoff: f64,
    pub sure_tail_scenarios: Vec<usize>,
    pub tied_scenarios: Vec<usize>,
    pub tail_slots_from_tied: usize,
    pub total_algebraic_candidates: usize,
    pub candidate_vertices: Vec<ClarkeCandidateVertex>,
    pub realizable_vertices: Vec<Vec<f64>>,
    pub realizable_subsets: Vec<Vec<usize>>,
    pub is_differentiable: bool,
}

impl ClarkeSubdiffAnalysis {
    /// Compute the exact directional derivative `D^+ ES(w_0; delta_w) = max_{v in V_real} g^{(v)T} delta_w`.
    pub fn directional_derivative(&self, delta_w: &[f64]) -> Result<f64, BaselFrtbImaError> {
        let Some(first) = self.realizable_vertices.first() else {
            return Err(BaselFrtbImaError::LpSolverFailure(
                "empty realizable Clarke subdifferential".to_owned(),
            ));
        };
        if delta_w.len() != first.len() {
            return Err(BaselFrtbImaError::InvalidDimension(
                "delta_w length mismatch".to_owned(),
            ));
        }
        if delta_w.iter().any(|x| !x.is_finite()) {
            return Err(BaselFrtbImaError::NonFiniteInput("delta_w".to_owned()));
        }
        let mut best = f64::NEG_INFINITY;
        for g in &self.realizable_vertices {
            let dir_val: f64 = g.iter().zip(delta_w.iter()).map(|(gi, di)| gi * di).sum();
            if dir_val > best {
                best = dir_val;
            }
        }
        Ok(best)
    }
}

fn generate_combinations(
    n: usize,
    k: usize,
    max_count: usize,
) -> Result<Vec<Vec<usize>>, BaselFrtbImaError> {
    if k == 0 {
        return Ok(vec![Vec::new()]);
    }
    if k > n {
        return Ok(Vec::new());
    }
    let mut results = Vec::new();
    let mut current = Vec::with_capacity(k);

    fn backtrack(
        start: usize,
        n: usize,
        k: usize,
        max_count: usize,
        current: &mut Vec<usize>,
        results: &mut Vec<Vec<usize>>,
    ) -> Result<(), BaselFrtbImaError> {
        if current.len() == k {
            if results.len() >= max_count {
                return Err(BaselFrtbImaError::InvalidParameter(format!(
                    "tie combination count exceeds limit {max_count}"
                )));
            }
            results.push(current.clone());
            return Ok(());
        }
        let needed = k - current.len();
        for idx in start..=(n - needed) {
            current.push(idx);
            backtrack(idx + 1, n, k, max_count, current, results)?;
            current.pop();
        }
        Ok(())
    }

    backtrack(0, n, k, max_count, &mut current, &mut results)?;
    Ok(results)
}

/// Analyze the Clarke subdifferential `partial_C ES_alpha(w_0)` of empirical Expected Shortfall
/// and filter all algebraic tie combinations down to strictly LP-realizable extreme vertices.
pub fn analyze_es_clarke_subdifferential(
    scenario_trade_losses: &[Vec<f64>],
    weights: &[f64],
    alpha: f64,
    tie_tol: f64,
) -> Result<ClarkeSubdiffAnalysis, BaselFrtbImaError> {
    let s_count = scenario_trade_losses.len();
    let m_trades = weights.len();
    if s_count < 2 || m_trades == 0 {
        return Err(BaselFrtbImaError::InvalidDimension(
            "require >= 2 scenarios and >= 1 trade for Clarke ES analysis".to_owned(),
        ));
    }
    if !tie_tol.is_finite() || tie_tol < 0.0 {
        return Err(BaselFrtbImaError::InvalidParameter(
            "tie_tol must be finite and >= 0".to_owned(),
        ));
    }
    if weights.iter().any(|w| !w.is_finite()) {
        return Err(BaselFrtbImaError::NonFiniteInput("weights".to_owned()));
    }
    for row in scenario_trade_losses {
        if row.len() != m_trades {
            return Err(BaselFrtbImaError::InvalidDimension(
                "scenario_trade_losses row length != weights length".to_owned(),
            ));
        }
        if row.iter().any(|x| !x.is_finite()) {
            return Err(BaselFrtbImaError::NonFiniteInput(
                "scenario_trade_losses".to_owned(),
            ));
        }
    }

    let (tail_mass, k_tail, theta) = exact_tail_parameters(s_count, alpha)?;
    if k_tail == 0 && theta <= 0.0 {
        return Err(BaselFrtbImaError::InvalidParameter(
            "empty tail in Clarke ES analysis".to_owned(),
        ));
    }

    let mut losses = vec![0.0_f64; s_count];
    for s in 0..s_count {
        losses[s] = scenario_trade_losses[s]
            .iter()
            .zip(weights.iter())
            .map(|(l, w)| l * w)
            .sum();
    }
    let mut order: Vec<usize> = (0..s_count).collect();
    order.sort_by(|&a, &b| losses[b].total_cmp(&losses[a]).then_with(|| a.cmp(&b)));

    let mut weighted_sum = 0.0_f64;
    for &idx in order.iter().take(k_tail) {
        weighted_sum += losses[idx];
    }
    if theta > 0.0 && k_tail < s_count {
        weighted_sum += theta * losses[order[k_tail]];
    }
    let es_value = weighted_sum / tail_mass;

    let cutoff_rank = if theta > 0.0 && k_tail < s_count {
        k_tail
    } else {
        k_tail - 1
    };
    let var_cutoff = losses[order[cutoff_rank]];

    let mut sure_tail_scenarios = Vec::new();
    let mut tied_scenarios = Vec::new();
    for (s, &loss_s) in losses.iter().enumerate() {
        if loss_s > var_cutoff + tie_tol {
            sure_tail_scenarios.push(s);
        } else if (loss_s - var_cutoff).abs() <= tie_tol {
            tied_scenarios.push(s);
        }
    }

    let mut base_grad = vec![0.0_f64; m_trades];
    for &s in &sure_tail_scenarios {
        for m in 0..m_trades {
            base_grad[m] += scenario_trade_losses[s][m];
        }
    }

    let p = sure_tail_scenarios.len();
    let q = tied_scenarios.len();
    let inv_mass = 1.0 / tail_mass;

    let max_abs_loss = scenario_trade_losses
        .iter()
        .flat_map(|row| row.iter())
        .map(|x| x.abs())
        .fold(0.0_f64, f64::max);
    let loss_scale = max_abs_loss.max(f64::MIN_POSITIVE);
    let row_equiv_tol = 1e-13 * loss_scale;
    let dedup_tol = 1e-12 * loss_scale;

    let normalize_diff_rows = |raw_rows: Vec<Vec<f64>>| -> Vec<Vec<f64>> {
        let mut out = Vec::with_capacity(raw_rows.len());
        for row in raw_rows {
            let max_abs = row.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
            if max_abs <= row_equiv_tol {
                continue;
            }
            let unit_norm = row
                .iter()
                .map(|&x| {
                    let u = x / max_abs;
                    u * u
                })
                .sum::<f64>()
                .sqrt();
            if unit_norm > 0.0 && unit_norm.is_finite() {
                out.push(row.into_iter().map(|x| (x / max_abs) / unit_norm).collect());
            }
        }
        out
    };

    // Partition tied scenarios into equivalence classes of identical trade-loss vectors
    // (`||L_a - L_b||_inf <= 1e-13 * loss_scale`) so duplicate rows never inject zero
    // constraints into the directional separation LP.
    let mut class_of_pos = vec![0_usize; q];
    let mut class_rep_rows: Vec<&[f64]> = Vec::new();
    let mut class_sizes: Vec<usize> = Vec::new();
    for (pos, &scen_idx) in tied_scenarios.iter().enumerate() {
        let row = &scenario_trade_losses[scen_idx];
        if let Some(cid) = class_rep_rows.iter().position(|rep| {
            rep.iter()
                .zip(row.iter())
                .all(|(a, b)| (a - b).abs() <= row_equiv_tol)
        }) {
            class_of_pos[pos] = cid;
            class_sizes[cid] += 1;
        } else {
            let cid = class_rep_rows.len();
            class_rep_rows.push(row.as_slice());
            class_sizes.push(1);
            class_of_pos[pos] = cid;
        }
    }
    let num_classes = class_rep_rows.len();

    let mut candidate_vertices = Vec::new();
    let mut class_consistent = Vec::new();
    let tail_slots_from_tied: usize;

    let build_candidate_vertex = |selected: Vec<usize>,
                                  subgradient: Vec<f64>,
                                  diff_rows: Option<Vec<Vec<f64>>>|
     -> Result<ClarkeCandidateVertex, BaselFrtbImaError> {
        let (margin, witness, pivots, is_realizable) = match diff_rows {
            None => (0.0, vec![0.0; m_trades], 0, false),
            Some(rows) => {
                let norm_rows = normalize_diff_rows(rows);
                if norm_rows.is_empty() {
                    (1.0, vec![0.0; m_trades], 0, true)
                } else {
                    let (m, w, pv) = solve_directional_realizability_lp(m_trades, &norm_rows)?;
                    (m, w, pv, m > 1e-9)
                }
            }
        };
        Ok(ClarkeCandidateVertex {
            selected_tied_scenarios: selected,
            subgradient,
            realizability_margin: margin,
            witness_direction: witness,
            is_realizable,
            simplex_pivots: pivots,
        })
    };

    if theta == 0.0 {
        let r = k_tail.saturating_sub(p);
        tail_slots_from_tied = r;
        if r == 0 || r >= q {
            let mut g = base_grad.clone();
            for &s in tied_scenarios.iter().take(r) {
                for m in 0..m_trades {
                    g[m] += scenario_trade_losses[s][m];
                }
            }
            for gm in &mut g {
                *gm *= inv_mass;
            }
            candidate_vertices.push(ClarkeCandidateVertex {
                selected_tied_scenarios: tied_scenarios.iter().copied().take(r).collect(),
                subgradient: g.clone(),
                realizability_margin: 1.0,
                witness_direction: vec![0.0; m_trades],
                is_realizable: true,
                simplex_pivots: 0,
            });
            class_consistent.push(true);
        } else {
            let combos = generate_combinations(q, r, 4096)?;
            for combo in combos {
                let mut sel_count = vec![0_usize; num_classes];
                for &c_idx in &combo {
                    sel_count[class_of_pos[c_idx]] += 1;
                }
                let selected: Vec<usize> =
                    combo.iter().map(|&c_idx| tied_scenarios[c_idx]).collect();

                let mut g = base_grad.clone();
                for &s_in in &selected {
                    for m in 0..m_trades {
                        g[m] += scenario_trade_losses[s_in][m];
                    }
                }
                for gm in &mut g {
                    *gm *= inv_mass;
                }

                let mut full_classes = Vec::new();
                let mut partial_classes = Vec::new();
                let mut empty_classes = Vec::new();
                for cid in 0..num_classes {
                    if sel_count[cid] == class_sizes[cid] {
                        full_classes.push(cid);
                    } else if sel_count[cid] == 0 {
                        empty_classes.push(cid);
                    } else {
                        partial_classes.push(cid);
                    }
                }

                let is_consistent = partial_classes.len() <= 1;
                let diff_rows = is_consistent.then(|| {
                    let mut rows = Vec::new();
                    if let Some(&c_part) = partial_classes.first() {
                        for &c_in in &full_classes {
                            rows.push(
                                (0..m_trades)
                                    .map(|m| class_rep_rows[c_in][m] - class_rep_rows[c_part][m])
                                    .collect::<Vec<f64>>(),
                            );
                        }
                        for &c_out in &empty_classes {
                            rows.push(
                                (0..m_trades)
                                    .map(|m| class_rep_rows[c_part][m] - class_rep_rows[c_out][m])
                                    .collect::<Vec<f64>>(),
                            );
                        }
                    } else {
                        for &c_in in &full_classes {
                            for &c_out in &empty_classes {
                                rows.push(
                                    (0..m_trades)
                                        .map(|m| class_rep_rows[c_in][m] - class_rep_rows[c_out][m])
                                        .collect::<Vec<f64>>(),
                                );
                            }
                        }
                    }
                    rows
                });
                candidate_vertices.push(build_candidate_vertex(selected, g, diff_rows)?);
                class_consistent.push(is_consistent);
            }
        }
    } else {
        let r_full = k_tail.saturating_sub(p);
        tail_slots_from_tied = r_full + 1;
        if q <= 1 {
            let mut g = base_grad.clone();
            if let Some(&s_frac) = tied_scenarios.first() {
                for m in 0..m_trades {
                    g[m] += theta * scenario_trade_losses[s_frac][m];
                }
            }
            for gm in &mut g {
                *gm *= inv_mass;
            }
            candidate_vertices.push(ClarkeCandidateVertex {
                selected_tied_scenarios: tied_scenarios.clone(),
                subgradient: g,
                realizability_margin: 1.0,
                witness_direction: vec![0.0; m_trades],
                is_realizable: true,
                simplex_pivots: 0,
            });
            class_consistent.push(true);
        } else {
            let full_combos = generate_combinations(q, r_full, 4096)?;
            for combo in full_combos {
                let mut is_full = vec![false; q];
                let mut full_count = vec![0_usize; num_classes];
                for &idx in &combo {
                    is_full[idx] = true;
                    full_count[class_of_pos[idx]] += 1;
                }
                let full_scens: Vec<usize> = combo.iter().map(|&idx| tied_scenarios[idx]).collect();
                let rem_positions: Vec<usize> = (0..q).filter(|&idx| !is_full[idx]).collect();

                // When rem_positions.len() == 1, the unique remaining scenario gets theta automatically.
                for &frac_pos in &rem_positions {
                    let s_frac = tied_scenarios[frac_pos];
                    let c_frac = class_of_pos[frac_pos];
                    let mut zero_count = vec![0_usize; num_classes];
                    for &pos in &rem_positions {
                        if pos != frac_pos {
                            zero_count[class_of_pos[pos]] += 1;
                        }
                    }

                    let mut g = base_grad.clone();
                    for &s_in in &full_scens {
                        for m in 0..m_trades {
                            g[m] += scenario_trade_losses[s_in][m];
                        }
                    }
                    for m in 0..m_trades {
                        g[m] += theta * scenario_trade_losses[s_frac][m];
                    }
                    for gm in &mut g {
                        *gm *= inv_mass;
                    }

                    let split_other_class = (0..num_classes)
                        .any(|cid| cid != c_frac && full_count[cid] > 0 && zero_count[cid] > 0);
                    let is_consistent = !split_other_class;
                    let diff_rows = is_consistent.then(|| {
                        let mut rows = Vec::new();
                        for cid in 0..num_classes {
                            if cid == c_frac {
                                continue;
                            }
                            if full_count[cid] > 0 {
                                rows.push(
                                    (0..m_trades)
                                        .map(|m| class_rep_rows[cid][m] - class_rep_rows[c_frac][m])
                                        .collect::<Vec<f64>>(),
                                );
                            } else if zero_count[cid] > 0 {
                                rows.push(
                                    (0..m_trades)
                                        .map(|m| class_rep_rows[c_frac][m] - class_rep_rows[cid][m])
                                        .collect::<Vec<f64>>(),
                                );
                            }
                        }
                        rows
                    });
                    let mut selected = full_scens.clone();
                    selected.push(s_frac);
                    candidate_vertices.push(build_candidate_vertex(selected, g, diff_rows)?);
                    class_consistent.push(is_consistent);
                }
            }
        }
    }

    // If no candidate passed strict positive margin, promote only the best class-consistent
    // candidate (never a candidate disqualified by `split_other_class` or `partial_classes > 1`).
    if candidate_vertices.iter().all(|v| !v.is_realizable)
        && let Some((best_idx, _)) = candidate_vertices
            .iter()
            .enumerate()
            .filter(|(idx, _)| class_consistent[*idx])
            .max_by(|(_, a), (_, b)| a.realizability_margin.total_cmp(&b.realizability_margin))
    {
        candidate_vertices[best_idx].is_realizable = true;
    }

    let total_algebraic_candidates = candidate_vertices.len();
    let mut realizable_vertices: Vec<Vec<f64>> = Vec::new();
    let mut realizable_subsets: Vec<Vec<usize>> = Vec::new();
    for v in &candidate_vertices {
        if v.is_realizable {
            let is_dup = realizable_vertices.iter().any(|existing| {
                existing
                    .iter()
                    .zip(v.subgradient.iter())
                    .all(|(a, b)| (a - b).abs() <= dedup_tol)
            });
            if !is_dup {
                realizable_vertices.push(v.subgradient.clone());
                realizable_subsets.push(v.selected_tied_scenarios.clone());
            }
        }
    }

    let is_differentiable = realizable_vertices.len() == 1
        || realizable_vertices.windows(2).all(|w| {
            w[0].iter()
                .zip(w[1].iter())
                .all(|(a, b)| (a - b).abs() <= dedup_tol)
        });

    Ok(ClarkeSubdiffAnalysis {
        es_value,
        var_cutoff,
        sure_tail_scenarios,
        tied_scenarios,
        tail_slots_from_tied,
        total_algebraic_candidates,
        candidate_vertices,
        realizable_vertices,
        realizable_subsets,
        is_differentiable,
    })
}

/// Return only the strictly LP-realizable Clarke extreme vertices at `weights`,
/// deduplicated by subgradient within `1e-12 * max |L_{s,m}|`.
pub fn filter_realizable_clarke_es_vertices(
    scenario_trade_losses: &[Vec<f64>],
    weights: &[f64],
    alpha: f64,
    tie_tol: f64,
) -> Result<Vec<ClarkeCandidateVertex>, BaselFrtbImaError> {
    let analysis =
        analyze_es_clarke_subdifferential(scenario_trade_losses, weights, alpha, tie_tol)?;
    let max_abs_loss = scenario_trade_losses
        .iter()
        .flat_map(|row| row.iter())
        .map(|x| x.abs())
        .fold(0.0_f64, f64::max);
    let dedup_tol = 1e-12 * max_abs_loss.max(f64::MIN_POSITIVE);
    let mut unique: Vec<ClarkeCandidateVertex> = Vec::new();
    for v in analysis.candidate_vertices {
        if !v.is_realizable {
            continue;
        }
        let is_dup = unique.iter().any(|existing| {
            existing
                .subgradient
                .iter()
                .zip(v.subgradient.iter())
                .all(|(a, b)| (a - b).abs() <= dedup_tol)
        });
        if !is_dup {
            unique.push(v);
        }
    }
    Ok(unique)
}

/// Desk-level slice of a multi-desk `FRTB-IMA` book for coalition Shapley capital allocation.
#[derive(Clone, Debug, PartialEq)]
pub struct ImaDeskCoalitionSlice {
    pub desk_id: String,
    pub zone: PlatZone,
    pub standalone_sa_capital: f64,
    pub drc_ima_contribution: f64,
    pub imcc_scenarios: Ima90BlockScenarioSet,
    pub nmrf_buckets: Vec<NmrfStressBucket<f64>>,
}

/// Multi-desk `FRTB-IMA` book supporting arbitrary desk-coalition `ACR(S)` evaluation.
#[derive(Clone, Debug, PartialEq)]
pub struct ImaMultiDeskBook {
    pub desks: Vec<ImaDeskCoalitionSlice>,
    pub bank_wide_var_99_exceptions: usize,
    pub confidence: f64,
    pub rho_imcc: f64,
    pub rho_ses: f64,
}

/// Coalition sampling mode for [`allocate_frtb_ima_shapley_stratified`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShapleyAllocationMode {
    /// Exact `2^D` bitmask enumeration across all coalitions (`1 <= D <= 10`).
    ExactBitmask,
    /// Castro–Gómez–Tejada stratified coalition-size sampling paired with complementary
    /// antithetic coalitions `N \ (S U {d})` and exact zero-bias additive efficiency bridge.
    StratifiedAntithetic {
        strata_samples_per_size: usize,
        seed: u64,
    },
    /// Unstratified random permutation Monte Carlo baseline for variance comparison.
    NaivePermutationMc { num_permutations: usize, seed: u64 },
}

/// Output report of `FRTB-IMA` Shapley desk capital allocation.
#[derive(Clone, Debug, PartialEq)]
pub struct ShapleyDeskReport {
    pub desk_ids: Vec<String>,
    pub shapley_allocations: Vec<f64>,
    pub raw_unbridged_allocations: Vec<f64>,
    pub grand_coalition_acr: f64,
    pub empty_coalition_acr: f64,
    pub efficiency_residual: f64,
    pub unique_coalitions_evaluated: usize,
    pub marginal_evaluations: usize,
}

#[derive(Clone, Copy)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    const fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut z = self.state;
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn gen_index(&mut self, upper_exclusive: usize) -> usize {
        (self.next_u64() % (upper_exclusive as u64)) as usize
    }

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.gen_index(i + 1);
            slice.swap(i, j);
        }
    }
}

/// Evaluate stationary `MAR30–MAR33` `ACR(S)` for a desk subset bitmask `coalition_mask`.
pub fn evaluate_desk_coalition_acr(
    book: &ImaMultiDeskBook,
    coalition_mask: u64,
) -> Result<f64, BaselFrtbImaError> {
    if coalition_mask == 0 {
        return Ok(0.0);
    }
    let d_count = book.desks.len();
    let mut sa_green = 0.0_f64;
    let mut sa_amber = 0.0_f64;
    let mut sa_fallback = 0.0_f64;
    let mut drc_ima = 0.0_f64;
    let mut eligible_indices = Vec::new();

    for (d, desk) in book.desks.iter().enumerate().take(d_count) {
        if ((coalition_mask >> d) & 1) == 0 {
            continue;
        }
        match desk.zone {
            PlatZone::Green => {
                sa_green += desk.standalone_sa_capital;
                drc_ima += desk.drc_ima_contribution;
                eligible_indices.push(d);
            }
            PlatZone::Amber => {
                sa_amber += desk.standalone_sa_capital;
                drc_ima += desk.drc_ima_contribution;
                eligible_indices.push(d);
            }
            PlatZone::Red | PlatZone::BacktestDisqualified => {
                sa_fallback += desk.standalone_sa_capital;
            }
        }
    }

    if eligible_indices.is_empty() {
        return Ok(sa_fallback);
    }

    let first_d = eligible_indices[0];
    let mut pooled_scenarios = book.desks[first_d].imcc_scenarios.clone();
    for &d in &eligible_indices[1..] {
        let other = &book.desks[d].imcc_scenarios;
        for c in 0..6 {
            for j in 0..5 {
                for p in 0..3 {
                    let dst = &mut pooled_scenarios.blocks[c][j][p];
                    let src = &other.blocks[c][j][p];
                    if dst.len() != src.len() {
                        return Err(BaselFrtbImaError::InvalidDimension(
                            "desk scenario block length mismatch in coalition".to_owned(),
                        ));
                    }
                    for s in 0..dst.len() {
                        dst[s] += src[s];
                    }
                }
            }
        }
    }

    let mut pooled_nmrf = Vec::new();
    for &d in &eligible_indices {
        pooled_nmrf.extend_from_slice(&book.desks[d].nmrf_buckets);
    }

    let imcc = compute_imcc_90_blocks(&pooled_scenarios, book.confidence, book.rho_imcc, false)?
        .imcc_total;
    let ses = compute_nmrf_ses_report(&pooled_nmrf, book.rho_ses).total_ses;
    let m_c = basel_backtesting_multiplier(book.bank_wide_var_99_exceptions);
    let c_a = (imcc + ses).max(m_c * imcc + ses);

    let sa_elig = sa_green + sa_amber;
    let x_amber = if sa_amber > 0.0 && sa_elig > IMA_DENOMINATOR_FLOOR {
        sa_amber / sa_elig
    } else {
        0.0
    };
    let h = if x_amber > 0.0 && sa_elig > c_a {
        0.5 * x_amber * (sa_elig - c_a)
    } else {
        0.0
    };

    Ok(c_a + h + drc_ima + sa_fallback)
}

fn validate_multi_desk_book(book: &ImaMultiDeskBook) -> Result<(), BaselFrtbImaError> {
    if book.desks.is_empty() || book.desks.len() > 60 {
        return Err(BaselFrtbImaError::InvalidDimension(
            "ImaMultiDeskBook requires 1..=60 desks".to_owned(),
        ));
    }
    if !book.rho_imcc.is_finite() || !(0.0..=1.0).contains(&book.rho_imcc) {
        return Err(BaselFrtbImaError::InvalidParameter(
            "rho_imcc must lie in [0, 1]".to_owned(),
        ));
    }
    if !book.rho_ses.is_finite() || !(0.0..=1.0).contains(&book.rho_ses) {
        return Err(BaselFrtbImaError::InvalidParameter(
            "rho_ses must lie in [0, 1]".to_owned(),
        ));
    }
    let mut ids = BTreeSet::new();
    for desk in &book.desks {
        if desk.desk_id.trim().is_empty() || !ids.insert(desk.desk_id.as_str()) {
            return Err(BaselFrtbImaError::DuplicateDeskId(desk.desk_id.clone()));
        }
        if !desk.standalone_sa_capital.is_finite()
            || desk.standalone_sa_capital < 0.0
            || !desk.drc_ima_contribution.is_finite()
            || desk.drc_ima_contribution < 0.0
        {
            return Err(BaselFrtbImaError::InvalidParameter(format!(
                "desk {} negative or non-finite SA/DRC",
                desk.desk_id
            )));
        }
    }
    Ok(())
}

/// Allocate `FRTB-IMA` `ACR` across trading desks via exact bitmask Shapley or
/// Scaringi–Bianchetti / Castro–Gómez–Tejada stratified antithetic coalition sampling.
pub fn allocate_frtb_ima_shapley_stratified(
    book: &ImaMultiDeskBook,
    mode: ShapleyAllocationMode,
) -> Result<ShapleyDeskReport, BaselFrtbImaError> {
    validate_multi_desk_book(book)?;
    let d_count = book.desks.len();
    let full_mask: u64 = (1_u64 << d_count) - 1;

    let mut cache: BTreeMap<u64, f64> = BTreeMap::new();
    let mut eval_mask = |mask: u64| -> Result<f64, BaselFrtbImaError> {
        if let Some(&v) = cache.get(&mask) {
            return Ok(v);
        }
        let v = evaluate_desk_coalition_acr(book, mask)?;
        cache.insert(mask, v);
        Ok(v)
    };

    let empty_acr = eval_mask(0)?;
    let grand_acr = eval_mask(full_mask)?;
    let total_gain = grand_acr - empty_acr;

    let mut raw_phi = vec![0.0_f64; d_count];
    let mut shapley_allocations = vec![0.0_f64; d_count];
    let mut marginal_evaluations = 0_usize;

    match mode {
        ShapleyAllocationMode::ExactBitmask => {
            if d_count > 10 {
                return Err(BaselFrtbImaError::InvalidDimension(format!(
                    "ExactBitmask supports at most 10 desks, got {d_count}"
                )));
            }
            for mask in 0..=full_mask {
                eval_mask(mask)?;
            }
            let mut binom = vec![vec![0_u64; d_count]; d_count];
            for n in 0..d_count {
                binom[n][0] = 1;
                binom[n][n] = 1;
                for k in 1..n {
                    binom[n][k] = binom[n - 1][k - 1] + binom[n - 1][k];
                }
            }
            for (d, phi_d) in raw_phi.iter_mut().enumerate() {
                let d_bit = 1_u64 << d;
                let mut strata_sums = vec![0.0_f64; d_count];
                for mask in 0..=full_mask {
                    if (mask & d_bit) != 0 {
                        continue;
                    }
                    let k = mask.count_ones() as usize;
                    let v_with = cache[&(mask | d_bit)];
                    let v_without = cache[&mask];
                    strata_sums[k] += v_with - v_without;
                    marginal_evaluations += 1;
                }
                let mut sum_strata = 0.0_f64;
                for k in 0..d_count {
                    sum_strata += strata_sums[k] / (binom[d_count - 1][k] as f64);
                }
                *phi_d = sum_strata / (d_count as f64);
            }
            shapley_allocations.copy_from_slice(&raw_phi);
        }
        ShapleyAllocationMode::StratifiedAntithetic {
            strata_samples_per_size,
            seed,
        } => {
            if strata_samples_per_size == 0 {
                return Err(BaselFrtbImaError::InvalidParameter(
                    "strata_samples_per_size must be >= 1".to_owned(),
                ));
            }
            let mut rng = SplitMix64::new(seed);
            if d_count == 1 {
                raw_phi[0] = total_gain;
                shapley_allocations[0] = total_gain;
                marginal_evaluations = 1;
            } else {
                for (d, phi_d) in raw_phi.iter_mut().enumerate() {
                    let d_bit = 1_u64 << d;
                    let others_mask = full_mask ^ d_bit;
                    let mut others: Vec<usize> = (0..d_count).filter(|&j| j != d).collect();
                    let mut strata_means = vec![0.0_f64; d_count];

                    // Exact boundary strata k = 0 (S = empty) and k = D - 1 (S = N \ {d}).
                    strata_means[0] = eval_mask(d_bit)? - empty_acr;
                    strata_means[d_count - 1] = grand_acr - eval_mask(others_mask)?;
                    marginal_evaluations += 2;

                    // Interior strata paired with exact antithetic complement S^c = (N \ {d}) \ S.
                    let max_pair_k = (d_count - 1) / 2;
                    for k in 1..=max_pair_k {
                        let k_comp = (d_count - 1) - k;
                        if k == k_comp {
                            let mut acc = 0.0_f64;
                            for _ in 0..strata_samples_per_size {
                                rng.shuffle(&mut others);
                                let mut s_mask = 0_u64;
                                for &idx in others.iter().take(k) {
                                    s_mask |= 1_u64 << idx;
                                }
                                let sc_mask = others_mask ^ s_mask;
                                let m1 = eval_mask(s_mask | d_bit)? - eval_mask(s_mask)?;
                                let m2 = eval_mask(sc_mask | d_bit)? - eval_mask(sc_mask)?;
                                acc += 0.5 * (m1 + m2);
                                marginal_evaluations += 2;
                            }
                            strata_means[k] = acc / (strata_samples_per_size as f64);
                        } else {
                            let mut acc_k = 0.0_f64;
                            let mut acc_comp = 0.0_f64;
                            for _ in 0..strata_samples_per_size {
                                rng.shuffle(&mut others);
                                let mut s_mask = 0_u64;
                                for &idx in others.iter().take(k) {
                                    s_mask |= 1_u64 << idx;
                                }
                                let sc_mask = others_mask ^ s_mask;
                                acc_k += eval_mask(s_mask | d_bit)? - eval_mask(s_mask)?;
                                acc_comp += eval_mask(sc_mask | d_bit)? - eval_mask(sc_mask)?;
                                marginal_evaluations += 2;
                            }
                            strata_means[k] = acc_k / (strata_samples_per_size as f64);
                            strata_means[k_comp] = acc_comp / (strata_samples_per_size as f64);
                        }
                    }

                    *phi_d = strata_means.iter().sum::<f64>() / (d_count as f64);
                }

                // Unbiased additive Ruiz–Valenciano–Zarzuelo efficiency bridge:
                let raw_sum: f64 = raw_phi.iter().sum();
                let shift = (total_gain - raw_sum) / (d_count as f64);
                for d in 0..d_count {
                    shapley_allocations[d] = raw_phi[d] + shift;
                }
            }
        }
        ShapleyAllocationMode::NaivePermutationMc {
            num_permutations,
            seed,
        } => {
            if num_permutations == 0 {
                return Err(BaselFrtbImaError::InvalidParameter(
                    "num_permutations must be >= 1".to_owned(),
                ));
            }
            let mut rng = SplitMix64::new(seed);
            let mut perm: Vec<usize> = (0..d_count).collect();
            for _ in 0..num_permutations {
                rng.shuffle(&mut perm);
                let mut cur_mask = 0_u64;
                let mut prev_val = empty_acr;
                for &d in &perm {
                    cur_mask |= 1_u64 << d;
                    let next_val = eval_mask(cur_mask)?;
                    raw_phi[d] += next_val - prev_val;
                    prev_val = next_val;
                    marginal_evaluations += 1;
                }
            }
            let inv_perm = 1.0 / (num_permutations as f64);
            for v in &mut raw_phi {
                *v *= inv_perm;
            }
            shapley_allocations.copy_from_slice(&raw_phi);
        }
    }

    let allocated_sum: f64 = shapley_allocations.iter().sum();
    let efficiency_residual = (allocated_sum - total_gain).abs();

    Ok(ShapleyDeskReport {
        desk_ids: book.desks.iter().map(|d| d.desk_id.clone()).collect(),
        shapley_allocations,
        raw_unbridged_allocations: raw_phi,
        grand_coalition_acr: grand_acr,
        empty_coalition_acr: empty_acr,
        efficiency_residual,
        unique_coalitions_evaluated: cache.len(),
        marginal_evaluations,
    })
}

/// Outward-rounded IEEE-754 Expected Shortfall interval enclosure and selective tail partition.
#[derive(Clone, Debug, PartialEq)]
pub struct SelectiveIntervalEsEnclosure {
    /// Outward-rounded lower bound `ES_alpha(L) >= es_lo` across all `L in [L^{lo}, L^{hi}]`.
    pub es_lo: f64,
    /// Outward-rounded upper bound `ES_alpha(L) <= es_hi` across all `L in [L^{lo}, L^{hi}]`.
    pub es_hi: f64,
    /// Lower endpoint `q_alpha^{lo}` of the empirical VaR cutoff band.
    pub var_quantile_lo: f64,
    /// Upper endpoint `q_alpha^{hi}` of the empirical VaR cutoff band.
    pub var_quantile_hi: f64,
    /// Scenarios strictly inside the top full-weight tail for every state (`L_s^{lo} > q_alpha^{hi}`).
    pub sure_tail_indices: Vec<usize>,
    /// Scenarios whose intervals `[L_s^{lo}, L_s^{hi}]` intersect `[q_alpha^{lo}, q_alpha^{hi}]`.
    pub straddling_scenario_indices: Vec<usize>,
    /// Count of strictly safe bulk scenarios (`L_s^{hi} < q_alpha^{lo}`) that never enter the tail.
    pub strictly_safe_bulk_count: usize,
    pub total_scenarios: usize,
    pub confidence: f64,
    pub tail_full_count: usize,
    pub tail_fractional_weight: f64,
}

impl SelectiveIntervalEsEnclosure {
    /// Reprice exact empirical `ES_alpha` at an interior portfolio state by invoking
    /// `reprice_scenario(s)` ONLY on `sure_tail_indices` and `straddling_scenario_indices`,
    /// never touching any strictly safe bulk scenario (`O(|sure_tail| + |straddle| log |straddle|)`).
    pub fn reprice_exact_es_selectively(
        &self,
        mut reprice_scenario: impl FnMut(usize) -> f64,
    ) -> Result<f64, BaselFrtbImaError> {
        let (tail_mass, k_tail, theta) =
            exact_tail_parameters(self.total_scenarios, self.confidence)?;
        let mut weighted_sum = 0.0_f64;
        for &s in &self.sure_tail_indices {
            weighted_sum += reprice_scenario(s);
        }

        let rem_full = k_tail.saturating_sub(self.sure_tail_indices.len());
        let mut straddle_vals: Vec<(usize, f64)> = self
            .straddling_scenario_indices
            .iter()
            .map(|&s| (s, reprice_scenario(s)))
            .collect();
        straddle_vals.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        for &(_, loss) in straddle_vals.iter().take(rem_full) {
            weighted_sum += loss;
        }
        if theta > 0.0 && rem_full < straddle_vals.len() {
            weighted_sum += theta * straddle_vals[rem_full].1;
        }
        Ok(weighted_sum / tail_mass)
    }
}

#[inline]
fn add_down(a: f64, b: f64) -> f64 {
    (a + b).next_down()
}

#[inline]
fn add_up(a: f64, b: f64) -> f64 {
    (a + b).next_up()
}

#[inline]
fn mul_nonneg_down(w_lo: f64, w_hi: f64, x: f64) -> f64 {
    if x >= 0.0 {
        (w_lo * x).next_down()
    } else {
        (w_hi * x).next_down()
    }
}

#[inline]
fn mul_nonneg_up(w_lo: f64, w_hi: f64, x: f64) -> f64 {
    if x >= 0.0 {
        (w_hi * x).next_up()
    } else {
        (w_lo * x).next_up()
    }
}

#[inline]
fn div_pos_down(num: f64, den_lo: f64, den_hi: f64) -> f64 {
    if num >= 0.0 {
        (num / den_hi).next_down()
    } else {
        (num / den_lo).next_down()
    }
}

#[inline]
fn div_pos_up(num: f64, den_lo: f64, den_hi: f64) -> f64 {
    if num >= 0.0 {
        (num / den_lo).next_up()
    } else {
        (num / den_hi).next_up()
    }
}

/// Compute outward-rounded IEEE-754 interval bounds `[ES^{lo}, ES^{hi}]` and identify
/// `sure_tail_indices` and `straddling_scenario_indices` in `O(S log S)`.
pub fn enclose_es_selective_interval(
    loss_intervals: &[(f64, f64)],
    alpha: f64,
) -> Result<SelectiveIntervalEsEnclosure, BaselFrtbImaError> {
    let s_count = loss_intervals.len();
    if s_count < 2 {
        return Err(BaselFrtbImaError::InvalidDimension(
            "enclose_es_selective_interval requires >= 2 scenario intervals".to_owned(),
        ));
    }
    for (idx, &(lo, hi)) in loss_intervals.iter().enumerate() {
        if !lo.is_finite() || !hi.is_finite() {
            return Err(BaselFrtbImaError::NonFiniteInput(format!(
                "scenario interval {idx}"
            )));
        }
        if lo > hi {
            return Err(BaselFrtbImaError::InvalidParameter(format!(
                "inverted scenario interval at {idx}: lo={lo} > hi={hi}"
            )));
        }
    }

    let (tail_mass, k_tail, theta) = exact_tail_parameters(s_count, alpha)?;
    if k_tail == 0 && theta <= 0.0 {
        return Err(BaselFrtbImaError::InvalidParameter(
            "empty tail in enclose_es_selective_interval".to_owned(),
        ));
    }

    let mut lo_sorted: Vec<f64> = loss_intervals.iter().map(|&(lo, _)| lo).collect();
    let mut hi_sorted: Vec<f64> = loss_intervals.iter().map(|&(_, hi)| hi).collect();
    lo_sorted.sort_by(|a, b| b.total_cmp(a));
    hi_sorted.sort_by(|a, b| b.total_cmp(a));

    let cutoff_rank = if theta > 0.0 && k_tail < s_count {
        k_tail
    } else {
        k_tail - 1
    };
    let var_quantile_lo = lo_sorted[cutoff_rank];
    let var_quantile_hi = hi_sorted[cutoff_rank];

    let tau_lo = tail_mass.next_down().max(f64::MIN_POSITIVE);
    let tau_hi = tail_mass.next_up();
    let theta_lo = (theta.next_down()).max(0.0);
    let theta_hi = theta.next_up();

    let mut sum_lo = 0.0_f64;
    let mut sum_hi = 0.0_f64;
    for i in 0..k_tail {
        sum_lo = add_down(sum_lo, lo_sorted[i]);
        sum_hi = add_up(sum_hi, hi_sorted[i]);
    }
    if theta > 0.0 && k_tail < s_count {
        let frac_lo = mul_nonneg_down(theta_lo, theta_hi, lo_sorted[k_tail]);
        let frac_hi = mul_nonneg_up(theta_lo, theta_hi, hi_sorted[k_tail]);
        sum_lo = add_down(sum_lo, frac_lo);
        sum_hi = add_up(sum_hi, frac_hi);
    }

    let es_lo = div_pos_down(sum_lo, tau_lo, tau_hi).next_down();
    let es_hi = div_pos_up(sum_hi, tau_lo, tau_hi).next_up();

    let mut sure_tail_indices = Vec::new();
    let mut straddling_scenario_indices = Vec::new();
    let mut strictly_safe_bulk_count = 0_usize;

    for (s, &(lo, hi)) in loss_intervals.iter().enumerate() {
        if lo > var_quantile_hi {
            sure_tail_indices.push(s);
        } else if hi >= var_quantile_lo && lo <= var_quantile_hi {
            straddling_scenario_indices.push(s);
        } else {
            strictly_safe_bulk_count += 1;
        }
    }

    Ok(SelectiveIntervalEsEnclosure {
        es_lo,
        es_hi,
        var_quantile_lo,
        var_quantile_hi,
        sure_tail_indices,
        straddling_scenario_indices,
        strictly_safe_bulk_count,
        total_scenarios: s_count,
        confidence: alpha,
        tail_full_count: k_tail,
        tail_fractional_weight: theta,
    })
}
