//! Single-reverse-pass `FRTB-IMA` DAG capital attribution, Bland-Simplex Clarke subdifferential
//! vertex filtering, Scaringi–Bianchetti stratified antithetic Shapley desk allocation, and
//! outward-rounded selective interval Expected Shortfall repricing (`Sui, arXiv:2609.32238`).
//! DAG and coalition books supply standalone desk charges and use additive SA across desks.

use crate::frtb_ima::{
    BaselFrtbImaError, Ima90BlockScenarioSet, ImaLiquidityHorizon, ImaPeriodSet, ImaRiskClass,
    ImaScope, Imcc90BlockReport, MIN_IMA_SCENARIOS, NmrfStressBucket, PlatZone,
    aggregate_ima_capital, aggregate_imcc, compute_empirical_es_acerbi_tasche,
    compute_imcc_90_blocks, empirical_tail_mean, exact_tail_parameters, ima_averages,
    try_basel_backtesting_multiplier, try_compute_nmrf_ses,
};
use crate::metrics::ExposureSum;
use crate::saccr::signed_sum;
use ql_math::sample_moments::OrderedSum;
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
    /// `[trade m]` `DRC_IMA` contributions. The aggregate must be nonnegative.
    /// The linear allocation `w_m drc_m` includes offsets at a zero net charge.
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
    /// Check current group coverage against [`crate::frtb_ima::DEFAULT_REDUCED_SET_MIN_RATIO`].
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
    /// `|sum_{m=0}^{M-1} A_m^{ACR} + R^{frozen} - ACR|` from the
    /// reported binary64 allocations. A residual smaller than the spacing
    /// of offsetting trade amounts can survive in the portfolio charge.
    pub euler_conservation_residual: f64,
    /// Per-scope indirect stress-ratio trade attributions `a_m^{ratio}(c)` (`sum_m a_m^{ratio}(c) == 0`).
    pub scope_ratio_trade_attributions: [Vec<f64>; 6],
    /// `|sum_{m=0}^{M-1} a_m^{ratio}(c)|` for each scope `c in 0..6`.
    pub scope_ratio_cancellation_residuals: [f64; 6],
    /// Scenario-date adjoints `d(ACR)/d(L_{c,j,p}[s])` for the current day across all 90 blocks.
    pub scenario_date_adjoints: [[[Vec<f64>; 3]; 5]; 6],
}

#[derive(Default)]
struct RecordedBlockTail {
    num_scenarios: usize,
    active_tail: Vec<(usize, f64)>,
}

struct RecordedDayForward {
    blocks: [[[RecordedBlockTail; 3]; 5]; 6],
    imcc: Imcc90BlockReport,
    nmrf_slopes: Vec<f64>,
    total_ses: f64,
}

// A synthesized All scope consumes the original class rows. Rounding
// each trade's cross-class subtotal first can erase an offsetting loss.
fn scope_matrices<'a>(
    scope: ImaScope,
    classes: &'a [[[Vec<Vec<f64>>; 3]; 5]; 5],
    all: Option<&'a [[Vec<Vec<f64>>; 3]; 5]>,
    j: usize,
    p: usize,
) -> impl Iterator<Item = &'a Vec<Vec<f64>>> + Clone {
    let single = match scope {
        ImaScope::All => all.map(|m| &m[j][p]),
        ImaScope::RiskClass(rc) => Some(&classes[rc.index()][j][p]),
    };
    let extra = if single.is_some() {
        &classes[..0]
    } else {
        &classes[..]
    };
    single
        .into_iter()
        .chain(extra.iter().map(move |rc| &rc[j][p]))
}

fn validate_matrix(
    mat: &[Vec<f64>],
    num_trades: usize,
    label: &str,
) -> Result<(), BaselFrtbImaError> {
    if mat.len() < MIN_IMA_SCENARIOS {
        return Err(BaselFrtbImaError::InsufficientScenarios {
            scope: label.to_owned(),
            count: mat.len(),
            min_required: MIN_IMA_SCENARIOS,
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

fn nonnegative_charge(value: f64, label: &str) -> Result<f64, BaselFrtbImaError> {
    if !value.is_finite() {
        Err(BaselFrtbImaError::NonFiniteInput(label.into()))
    } else if value < 0. {
        Err(BaselFrtbImaError::InvalidParameter(format!(
            "{label} cannot be negative"
        )))
    } else {
        Ok(value)
    }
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
    record: bool,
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

    if let Some(explicit_all) = all_scope_blocks {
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
    } else {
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
            }
        }
    }

    let mut block_es = [[[0.0; 3]; 5]; 6];
    let mut blocks: [[[RecordedBlockTail; 3]; 5]; 6] = Default::default();

    let mut port_losses = Vec::new();
    for scope in ImaScope::ALL {
        let c = scope.index();
        for period in ImaPeriodSet::ALL {
            let p = period.index();
            for horizon in ImaLiquidityHorizon::ALL {
                let j = horizon.index();
                let matrices = scope_matrices(scope, risk_class_blocks, all_scope_blocks, j, p);
                let count = matrices.clone().next().unwrap().len();
                port_losses.clear();
                port_losses.reserve(count);
                port_losses.extend((0..count).map(|s| {
                    dot_pairs(
                        matrices
                            .clone()
                            .flat_map(|m| weights.iter().copied().zip(m[s].iter().copied())),
                    )
                }));
                let es = compute_empirical_es_acerbi_tasche(&port_losses, confidence)?;
                block_es[c][j][p] = es.es;
                let block = &mut blocks[c][j][p];
                block.num_scenarios = count;
                if record {
                    let k = es.tail_full_count;
                    let fraction = es.tail_fractional_weight;
                    let mass = k as f64 + fraction;
                    block.active_tail.extend(
                        es.sorted_scenario_indices[..k]
                            .iter()
                            .map(|&idx| (idx, 1. / mass)),
                    );
                    if fraction > 0. {
                        block
                            .active_tail
                            .push((es.sorted_scenario_indices[k], fraction / mass));
                    }
                }
            }
        }
    }
    let imcc = aggregate_imcc(block_es, rho_imcc, enforce_75pct_gate)?;

    let mut scalar_buckets = Vec::with_capacity(nmrf_buckets.len());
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
        let tot_clamped =
            nonnegative_charge(dot(weights, row), "portfolio NMRF bucket stressed ES")?;
        scalar_buckets.push(match b {
            TradeNmrfContribution::IdiosyncraticCsr(_) => {
                NmrfStressBucket::IdiosyncraticCsr(tot_clamped)
            }
            TradeNmrfContribution::IdiosyncraticEquity(_) => {
                NmrfStressBucket::IdiosyncraticEquity(tot_clamped)
            }
            TradeNmrfContribution::NonIdiosyncratic(_) => {
                NmrfStressBucket::NonIdiosyncratic(tot_clamped)
            }
        });
    }
    let report = try_compute_nmrf_ses(&scalar_buckets, rho_ses)?;
    if !record {
        return Ok(RecordedDayForward {
            blocks,
            imcc,
            nmrf_slopes: Vec::new(),
            total_ses: report.total_ses,
        });
    }
    let normalize = |x, norm| if norm > 0.0 { x / norm } else { 0.0 };
    // Differentiate the correlated norm in units of SES. The unscaled
    // sum of systematic stresses may exceed the floating-point range.
    let systematic = |x| normalize(x, report.non_idiosyncratic_ses);
    let common = rho_ses
        * rho_ses
        * scalar_buckets
            .iter()
            .filter_map(|&b| match b {
                NmrfStressBucket::NonIdiosyncratic(x) => Some(systematic(x)),
                _ => None,
            })
            .sum::<f64>();
    let nmrf_slopes = scalar_buckets
        .into_iter()
        .map(|b| match b {
            NmrfStressBucket::IdiosyncraticCsr(x) => normalize(x, report.idiosyncratic_csr_ses),
            NmrfStressBucket::IdiosyncraticEquity(x) => {
                normalize(x, report.idiosyncratic_equity_ses)
            }
            NmrfStressBucket::NonIdiosyncratic(x) => {
                common + (1. - rho_ses * rho_ses) * systematic(x)
            }
        })
        .collect();

    Ok(RecordedDayForward {
        blocks,
        imcc,
        nmrf_slopes,
        total_ses: report.total_ses,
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
    bar_imcc: f64,
    bar_ses: f64,
    trade_acr_out: &mut [OrderedSum<f64>],
    mut unit_imcc_out: Option<&mut [OrderedSum<f64>]>,
    mut unit_ses_out: Option<&mut [OrderedSum<f64>]>,
    mut ratio_diag_out: Option<&mut [Vec<OrderedSum<f64>>; 6]>,
    mut scenario_adjoints_out: Option<&mut [[[Vec<f64>; 3]; 5]; 6]>,
) {
    for scope in ImaScope::ALL {
        let c = scope.index();
        let scope_weight = if c == 0 { rho_imcc } else { 1.0 - rho_imcc };
        let ratio = recorded.imcc.stress_ratios[c];
        let rc = recorded.imcc.cascade_es[c][ImaPeriodSet::ReducedCurrent.index()];
        let rs = recorded.imcc.cascade_es[c][ImaPeriodSet::ReducedStressed.index()];

        let (d_imcc_c_d_fc, d_imcc_c_d_rc) = if ratio > 1.0 {
            (rs / rc, -recorded.imcc.scope_imcc[c] / rc)
        } else {
            (0.0, 0.0)
        };
        let d_imcc_c_d_p = [d_imcc_c_d_fc, d_imcc_c_d_rc, ratio];

        for period in ImaPeriodSet::ALL {
            let p = period.index();
            let casc = recorded.imcc.cascade_es[c][p];
            let d_scope_imcc = d_imcc_c_d_p[p];
            let unit_bar_casc = scope_weight * d_scope_imcc;
            let acr_bar_casc = bar_imcc * unit_bar_casc;

            for horizon in ImaLiquidityHorizon::ALL {
                let j = horizon.index();
                let blk = &recorded.blocks[c][j][p];
                if let Some(scen_adj) = scenario_adjoints_out.as_deref_mut() {
                    scen_adj[c][j][p].resize(blk.num_scenarios, 0.0);
                }
                if casc == 0.0 {
                    continue;
                }
                let w = horizon.cascade_weight();
                let d_casc_d_es = (w * w) * (recorded.imcc.block_es[c][j][p] / casc);
                let unit_bar_es = unit_bar_casc * d_casc_d_es;
                let acr_bar_es = acr_bar_casc * d_casc_d_es;
                let ratio_bar_es = if p < 2 && ratio > 1.0 {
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

                let matrices = scope_matrices(scope, risk_class_blocks, all_scope_blocks, j, p);
                for &(s_idx, tail_w) in &blk.active_tail {
                    let scen_acr_adj = acr_bar_es * tail_w;
                    if let Some(scen_adj) = scenario_adjoints_out.as_deref_mut() {
                        scen_adj[c][j][p][s_idx] = scen_acr_adj;
                    }
                    let scen_unit_adj = unit_bar_es * tail_w;
                    let scen_ratio_adj = ratio_bar_es * tail_w;

                    for matrix in matrices.clone() {
                        let row = &matrix[s_idx];
                        for m in 0..num_trades {
                            let contribution = |adj| weighted_loss(adj, weights[m], row[m]);
                            trade_acr_out[m].add(contribution(scen_acr_adj));
                            if let Some(u_imcc) = unit_imcc_out.as_deref_mut() {
                                u_imcc[m].add(contribution(scen_unit_adj));
                            }
                            if scen_ratio_adj != 0.0
                                && let Some(r_diag) = ratio_diag_out.as_deref_mut()
                            {
                                r_diag[c][m].add(contribution(scen_ratio_adj));
                            }
                        }
                    }
                }
            }
        }
    }

    for (bucket, &unit_bar_bucket) in nmrf_buckets.iter().zip(&recorded.nmrf_slopes) {
        if unit_bar_bucket == 0.0 {
            continue;
        }
        let acr_bar_bucket = bar_ses * unit_bar_bucket;
        let row = bucket.trade_slice();
        for m in 0..num_trades {
            trade_acr_out[m].add(weighted_loss(acr_bar_bucket, weights[m], row[m]));
            if let Some(u_ses) = unit_ses_out.as_deref_mut() {
                u_ses[m].add(weighted_loss(unit_bar_bucket, weights[m], row[m]));
            }
        }
    }
}

fn weighted_loss(adjoint: f64, weight: f64, loss: f64) -> f64 {
    let amount = weight * loss;
    if amount.is_normal() || loss == 0. || weight == 0. {
        adjoint * amount
    } else {
        (ql_ad::ScaledJetCoeff::from_f64(weight) * loss * adjoint).to_f64()
    }
}

/// Evaluate exact `ACR` from an [`ImaDagScenarioBook`] (forward pass only).
pub fn evaluate_frtb_ima_acr_from_dag_book(
    book: &ImaDagScenarioBook,
) -> Result<f64, BaselFrtbImaError> {
    Ok(forward_dag(book, false)?.capital.total)
}

struct DagForward<'a> {
    weights: std::borrow::Cow<'a, [f64]>,
    day0: RecordedDayForward,
    live_prior_recorded: Vec<RecordedDayForward>,
    capital: crate::frtb_ima::ImaCapital,
    c_a: f64,
    imcc_current: f64,
    ses_current: f64,
    drc_ima: f64,
    sa_elig: f64,
    sa_fallback: f64,
    rolling_branch_active: bool,
    has_eligible_desks: bool,
    m_c: f64,
}

fn forward_dag(
    book: &ImaDagScenarioBook,
    record: bool,
) -> Result<DagForward<'_>, BaselFrtbImaError> {
    let m_c = try_basel_backtesting_multiplier(book.bank_wide_var_99_exceptions)?;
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

    let owned_or_borrowed = if let Some(w) = &book.trade_weights {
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
        std::borrow::Cow::Borrowed(w.as_slice())
    } else {
        std::borrow::Cow::Owned(vec![1.0_f64; m_trades])
    };
    let weights = owned_or_borrowed.as_ref();

    let mut desk_sa = Vec::with_capacity(d_desks);
    for d in 0..d_desks {
        let amount = dot_pairs(
            weights
                .iter()
                .copied()
                .zip(book.trade_desk_sa.iter().map(|row| row[d])),
        );
        desk_sa.push(nonnegative_charge(amount, "aggregated desk SA")?);
    }
    let raw_drc = nonnegative_charge(dot(weights, &book.trade_drc_ima), "aggregated DRC_IMA")?;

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
        record && has_eligible_desks,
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
                    record && has_eligible_desks,
                )?);
            }
            rec
        }
    };

    let imcc_current = if has_eligible_desks {
        day0.imcc.imcc_total
    } else {
        0.0
    };
    let ses_current = if has_eligible_desks {
        day0.total_ses
    } else {
        0.0
    };
    let drc_ima = if has_eligible_desks { raw_drc } else { 0.0 };

    let (avg_imcc, avg_ses) = if !has_eligible_desks {
        (0.0, 0.0)
    } else {
        match &book.rolling_history {
            ImaRollingHistoryMode::StationaryCurrentDay => (imcc_current, ses_current),
            ImaRollingHistoryMode::FrozenPrior59Days(prior) => {
                ima_averages((imcc_current, ses_current), prior.iter().copied())
            }
            ImaRollingHistoryMode::LivePrior59Days(_) => ima_averages(
                (imcc_current, ses_current),
                live_prior_recorded
                    .iter()
                    .map(|r| (r.imcc.imcc_total, r.total_ses)),
            ),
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
        let sa_d = desk_sa[d];
        match desk.zone {
            PlatZone::Green => sa_green += sa_d,
            PlatZone::Amber => sa_amber += sa_d,
            PlatZone::Red | PlatZone::BacktestDisqualified => sa_fallback += sa_d,
        }
    }
    let sa_elig = sa_green + sa_amber;
    let ima = c_a + drc_ima;
    let capital = aggregate_ima_capital(ima, sa_elig, sa_amber, sa_elig, sa_fallback, None)?;
    Ok(DagForward {
        weights: owned_or_borrowed,
        day0,
        live_prior_recorded,
        capital,
        c_a,
        imcc_current,
        ses_current,
        drc_ima,
        sa_elig,
        sa_fallback,
        rolling_branch_active,
        has_eligible_desks,
        m_c,
    })
}

/// Propagate exact Euler/Clarke adjoints in a single reverse pass from `ACR` down to every
/// live trade `m` and scenario date `s` across the 90-block `FRTB-IMA` computation DAG.
pub fn attribute_frtb_ima_acr_dag(
    book: &ImaDagScenarioBook,
) -> Result<ImaDagAttributionReport, BaselFrtbImaError> {
    let DagForward {
        weights,
        day0,
        live_prior_recorded,
        capital,
        c_a,
        imcc_current,
        ses_current,
        drc_ima,
        sa_elig,
        sa_fallback,
        rolling_branch_active,
        has_eligible_desks,
        m_c,
    } = forward_dag(book, true)?;
    let weights = weights.as_ref();
    let m_trades = book.num_trades;
    let d_desks = book.desks.len();
    let ima = c_a + drc_ima;
    let amber_plat_surcharge_h = capital.surcharge;
    let acr_total = capital.total;

    // DRC and C_A have identical adjoints inside the eligible charge.
    let active = capital.x_amber > 0.0 && sa_elig > ima;
    let half_share = if active { 0.5 * capital.x_amber } else { 0.0 };
    let half_relative_gap = if active {
        0.5 * ((sa_elig - ima) / sa_elig)
    } else {
        0.0
    };
    let bar_c_a = 1.0 - half_share;
    let bar_drc = if has_eligible_desks { bar_c_a } else { 0.0 };
    let green_slope = if active {
        half_share * (ima / sa_elig)
    } else {
        0.
    };
    let mut bar_desk_sa = vec![0.0; d_desks];
    for (d, desk) in book.desks.iter().enumerate() {
        bar_desk_sa[d] = match desk.zone {
            PlatZone::Green => green_slope,
            PlatZone::Amber => green_slope + half_relative_gap,
            PlatZone::Red | PlatZone::BacktestDisqualified => 1.0,
        };
    }

    let sums = || vec![OrderedSum::<f64>::default(); m_trades];
    let mut trade_acr_attributions = sums();
    for m in 0..m_trades {
        let contribution = &mut trade_acr_attributions[m];
        contribution.add(weighted_loss(bar_drc, weights[m], book.trade_drc_ima[m]));
        for (&adj, &sa) in bar_desk_sa.iter().zip(&book.trade_desk_sa[m]) {
            contribution.add(weighted_loss(adj, weights[m], sa));
        }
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
                let (prior_i, prior_s) = ima_averages((0., 0.), prior.iter().copied());
                let frozen_c_a = m_c * prior_i + prior_s;
                frozen_prior_history_acr = bar_c_a * frozen_c_a;
                (bar_c_a * (m_c / 60.0), bar_c_a / 60.0)
            }
            ImaRollingHistoryMode::LivePrior59Days(days) => {
                let bar_imcc_u = bar_c_a * (m_c / 60.0);
                let bar_ses_u = bar_c_a / 60.0;
                for (day_spec, rec_u) in days.iter().zip(live_prior_recorded.iter()) {
                    reverse_accumulate_day(
                        m_trades,
                        weights,
                        &day_spec.risk_class_blocks,
                        day_spec.all_scope_blocks.as_ref(),
                        &day_spec.nmrf_buckets,
                        rec_u,
                        book.rho_imcc,
                        bar_imcc_u,
                        bar_ses_u,
                        &mut trade_acr_attributions,
                        None,
                        None,
                        None,
                        None,
                    );
                }
                (bar_imcc_u, bar_ses_u)
            }
        }
    };

    let mut trade_imcc_current_attributions = sums();
    let mut trade_ses_current_attributions = sums();
    let mut scope_ratio_trade_attributions = std::array::from_fn(|_| sums());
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

    // Keep the low part even for well-conditioned totals. A live history
    // can accumulate many thousands of contributions to a single trade.
    let values = |xs: Vec<OrderedSum<f64>>| {
        xs.into_iter()
            .map(|sum| {
                let (high, low) = sum.split_value();
                if high.is_finite() && low.is_finite() {
                    high + low
                } else {
                    sum.value()
                }
            })
            .collect::<Vec<_>>()
    };
    let trade_acr_attributions = values(trade_acr_attributions);
    let trade_imcc_current_attributions = values(trade_imcc_current_attributions);
    let trade_ses_current_attributions = values(trade_ses_current_attributions);
    let scope_ratio_trade_attributions = scope_ratio_trade_attributions.map(values);
    let scope_ratio_cancellation_residuals: [f64; 6] = std::array::from_fn(|c| {
        signed_sum(scope_ratio_trade_attributions[c].iter().copied()).abs()
    });
    let euler_reconstruction_sum = signed_sum(
        trade_acr_attributions
            .iter()
            .copied()
            .chain(std::iter::once(frozen_prior_history_acr)),
    );
    let euler_conservation_residual = (euler_reconstruction_sum - acr_total).abs();

    if !euler_conservation_residual.is_finite()
        || trade_imcc_current_attributions
            .iter()
            .chain(trade_ses_current_attributions.iter())
            .chain(scope_ratio_cancellation_residuals.iter())
            .chain(scenario_date_adjoints.iter().flatten().flatten().flatten())
            .any(|v| !v.is_finite())
    {
        return Err(BaselFrtbImaError::NonFiniteInput(
            "FRTB-IMA attribution overflow".into(),
        ));
    }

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
                let mut scale = costs[j].abs();
                for i in 0..m {
                    let cb = costs[basis[i]];
                    if cb != 0.0 {
                        let term = cb * tableau[i][j];
                        z_j += term;
                        scale += term.abs();
                    }
                }
                if !scale.is_finite() {
                    return Err(BaselFrtbImaError::LpSolverFailure(
                        "reduced cost range".into(),
                    ));
                }
                rc[j] = if scale > 0. {
                    (costs[j] - z_j) / scale
                } else {
                    0.
                };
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
                let tol = 1e-12 * best_ratio.min(ratio);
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

fn dot(x: &[f64], y: &[f64]) -> f64 {
    dot_pairs(x.iter().copied().zip(y.iter().copied()))
}

fn dot_pairs(pairs: impl Iterator<Item = (f64, f64)> + Clone) -> f64 {
    // A close offset can be lost when each weight times loss is
    // rounded separately, changing both the tail and its adjoints.
    let mut peak = 0_f64;
    let mut tiny = false;
    let v = signed_sum(pairs.clone().map(|(a, b)| {
        let term = a * b;
        tiny |= term.abs() < f64::MIN_POSITIVE && a != 0. && b != 0.;
        peak = peak.max(term.abs());
        term
    }));
    if !tiny && v.is_finite() && (peak == 0. || v.abs() > f64::EPSILON.sqrt() * peak) {
        return v;
    }
    let one = ql_ad::ScaledJetCoeff::from_f64(1.);
    let terms: Vec<_> = pairs.map(|(a, b)| (one, [a, b])).collect();
    ql_ad::sum_products(&terms)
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
        if c_max.iter().any(|&c| c > 0.) {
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

    let n_art = b_ub.iter().filter(|&&b| b < 0.).count();
    let total_vars = n + m + n_art;

    let mut tableau = vec![vec![0.0_f64; total_vars]; m];
    let mut rhs = vec![0.0_f64; m];
    let mut basis = vec![0_usize; m];
    let mut artificial_rhs = Vec::with_capacity(n_art);

    // In x_j = 2^e_j y_j, a nonzero RHS suggests the unit |b_i / A_ij|.
    // Take exponents before dividing, then equilibrate rows and costs in
    // these same units. This preserves the variable order in Bland's rule.
    use ql_math::scaled_math::{frexp, scalbn};
    let units: Vec<_> = (0..n)
        .map(|j| {
            a_ub.iter()
                .zip(b_ub)
                .filter(|(row, b)| row[j] != 0. && **b != 0.)
                .map(|(row, &b)| frexp(b).1 - frexp(row[j]).1)
                .min()
                .unwrap_or_else(|| {
                    // A variable can be restricted only by homogeneous rows (b_i = 0).
                    a_ub.iter()
                        .filter(|row| row[j] != 0.)
                        .map(|row| {
                            let peak = row.iter().map(|x| x.abs()).fold(0., f64::max);
                            frexp(peak).1 - frexp(row[j]).1
                        })
                        .min()
                        .unwrap_or(0)
                })
        })
        .collect();
    let normalize = |row: &[f64], out: &mut [f64]| {
        let exponent = row
            .iter()
            .zip(&units)
            .filter(|(x, _)| **x != 0.)
            .map(|(&x, &unit)| frexp(x).1 + unit)
            .max()?;
        for ((target, &x), &unit) in out.iter_mut().zip(row).zip(&units) {
            *target = scalbn(x, unit - exponent);
        }
        Some(exponent)
    };
    for i in 0..m {
        let negative = b_ub[i] < 0.;
        let sign = if negative { -1. } else { 1. };
        if let Some(exponent) = normalize(&a_ub[i], &mut tableau[i]) {
            if negative {
                for x in &mut tableau[i][..n] {
                    *x = -*x;
                }
            }
            rhs[i] = scalbn(b_ub[i].abs(), -exponent);
            if !rhs[i].is_finite() || (rhs[i] == 0. && b_ub[i] != 0.) {
                return Err(BaselFrtbImaError::LpSolverFailure(
                    "constraint range".into(),
                ));
            }
        } else {
            rhs[i] = if b_ub[i] == 0. { 0. } else { 1. };
        }
        tableau[i][n + i] = sign;
        if negative {
            let art_col = n + m + artificial_rhs.len();
            tableau[i][art_col] = 1.;
            basis[i] = art_col;
            artificial_rhs.push(rhs[i]);
        } else {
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
        if rhs.iter().any(|x| !x.is_finite()) {
            return Err(BaselFrtbImaError::LpSolverFailure(
                "phase one overflow".into(),
            ));
        }
        // A slack on an unrelated constraint cannot explain a nonzero artificial variable.
        if basis
            .iter()
            .zip(&rhs)
            .any(|(&j, &x)| j >= n + m && x > 1e-10 * artificial_rhs[j - n - m])
        {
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
    normalize(c_max, &mut p2_costs);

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
            primal[b_col] = scalbn(rhs[i].max(0.0), units[b_col]);
        }
    }
    let objective = dot(&primal, c_max);
    if !objective.is_finite() || primal.iter().any(|x| !x.is_finite()) {
        return Err(BaselFrtbImaError::LpSolverFailure(
            "non-finite optimum".into(),
        ));
    }

    for (row, &bound) in a_ub.iter().zip(b_ub) {
        let used = dot(row, &primal);
        let scale = row
            .iter()
            .zip(&primal)
            .fold(bound.abs(), |s, (&a, &x)| s.max((a * x).abs()));
        if !used.is_finite() || used - bound > 1e-9 * scale {
            return Err(BaselFrtbImaError::LpSolverFailure(
                "constraint residual".into(),
            ));
        }
    }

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
            if g.len() != delta_w.len() {
                return Err(BaselFrtbImaError::InvalidDimension(
                    "vertex length mismatch".into(),
                ));
            }
            let dir_val = dot(g, delta_w);
            if !dir_val.is_finite() {
                return Err(BaselFrtbImaError::NonFiniteInput(
                    "Clarke directional derivative".into(),
                ));
            }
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
    // A nontrivial binomial coefficient is at least n. Avoid recursion
    // proportional to the number of selected tied scenarios.
    let too_many = || {
        BaselFrtbImaError::InvalidParameter(format!(
            "tie combination count exceeds limit {max_count}"
        ))
    };
    if k < n && n > max_count {
        return Err(too_many());
    }
    let mut current: Vec<_> = (0..k).collect();
    let mut results = Vec::new();
    loop {
        if results.len() >= max_count {
            return Err(too_many());
        }
        results.push(current.clone());
        let Some(i) = (0..k).rev().find(|&i| current[i] < n - k + i) else {
            break;
        };
        current[i] += 1;
        for j in i + 1..k {
            current[j] = current[j - 1] + 1;
        }
    }
    Ok(results)
}

// Compare rows on their own scale. Unrelated bulk losses must not
// collapse distinct vertices on the active face.
fn same_direction(a: &[f64], b: &[f64], weights: &[f64], tie_tol: f64, relative: f64) -> bool {
    let peak = a.iter().chain(b).map(|x| x.abs()).fold(0., f64::max);
    a.iter().zip(b).zip(weights).all(|((&x, &y), &w)| {
        let diff = (x - y).abs();
        // Preserve the supplied cash tie tolerance for roundoff on held
        // trades. A zero holding can still carry a new directional exposure.
        diff <= relative * x.abs().max(y.abs())
            || (w != 0. && tie_tol > 0. && diff <= relative * peak && diff * w.abs() <= tie_tol)
    })
}

// Positive rescaling leaves the strict separating directions unchanged.
fn separating_normal(a: &[f64], b: &[f64]) -> Vec<f64> {
    let half = a.iter().zip(b).any(|(&x, &y)| !(x - y).is_finite());
    let mut row: Vec<_> = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| if half { x * 0.5 - y * 0.5 } else { x - y })
        .collect();
    let scale = row.iter().map(|x| x.abs()).fold(0., f64::max);
    let norm = row.iter().map(|&x| (x / scale).powi(2)).sum::<f64>().sqrt();
    for x in &mut row {
        *x = (*x / scale) / norm;
    }
    row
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

    let losses: Vec<_> = scenario_trade_losses
        .iter()
        .map(|row| dot(row, weights))
        .collect();
    let es = crate::frtb_ima::empirical_es(&losses, alpha)?;
    let es_value = es.es;
    let var_cutoff = es.var_quantile;
    let k_tail = es.tail_full_count;
    let theta = es.tail_fractional_weight;
    let tail_mass = k_tail as f64 + theta;

    let mut sure_tail_scenarios = Vec::new();
    let mut tied_scenarios = Vec::new();
    for (s, &loss_s) in losses.iter().enumerate() {
        if loss_s > var_cutoff + tie_tol {
            sure_tail_scenarios.push(s);
        } else if (loss_s - var_cutoff).abs() <= tie_tol {
            tied_scenarios.push(s);
        }
    }

    // Only one equivalence class can straddle the cutoff. With a
    // fractional slot its class must be that boundary class.
    let q = tied_scenarios.len();
    let full_count = k_tail - sure_tail_scenarios.len();
    let tail_slots_from_tied = full_count + usize::from(theta > 0.);
    let mut classes: Vec<&[f64]> = Vec::new();
    let mut sizes = Vec::new();
    let mut class = Vec::with_capacity(q);
    for &idx in &tied_scenarios {
        let row = &scenario_trade_losses[idx];
        let id = classes
            .iter()
            .position(|v| same_direction(row, v, weights, tie_tol, 1e-13))
            .unwrap_or_else(|| {
                classes.push(row);
                sizes.push(0usize);
                sizes.len() - 1
            });
        class.push(id);
        sizes[id] += 1;
    }

    let mut candidate_vertices = Vec::new();
    let mut realizable_vertices: Vec<Vec<f64>> = Vec::new();
    let mut realizable_subsets = Vec::new();
    for combo in generate_combinations(q, full_count, 4096)? {
        let mut full = vec![0usize; sizes.len()];
        let mut selected = Vec::with_capacity(tail_slots_from_tied);
        for &idx in &combo {
            full[class[idx]] += 1;
            selected.push(tied_scenarios[idx]);
        }
        let choices = if theta > 0. { 0..q } else { q..q + 1 };
        for pos in choices {
            if combo.binary_search(&pos).is_ok() {
                continue;
            }
            let fraction = tied_scenarios.get(pos).copied();
            let mut boundary = class.get(pos).copied();
            let mut consistent = true;
            for (i, &n) in full.iter().enumerate() {
                if n > 0 && n < sizes[i] && *boundary.get_or_insert(i) != i {
                    consistent = false;
                    break;
                }
            }

            let mut candidate = selected.clone();
            candidate.extend(fraction);
            let subgradient: Vec<_> = (0..m_trades)
                .map(|m| {
                    let loss = |&idx: &usize| scenario_trade_losses[idx][m];
                    empirical_tail_mean(
                        sure_tail_scenarios.iter().chain(&selected).map(loss),
                        fraction.as_ref().map(|idx| (theta, loss(idx))),
                        tail_mass,
                    )
                })
                .collect();
            let (margin, witness, pivots) = if consistent {
                let mut rows = Vec::new();
                if let Some(mid) = boundary {
                    for (i, &n) in full.iter().enumerate() {
                        if i == mid {
                            continue;
                        }
                        let (hi, lo) = if n > 0 { (i, mid) } else { (mid, i) };
                        rows.push(separating_normal(classes[hi], classes[lo]));
                    }
                } else {
                    for (i, &n) in full.iter().enumerate() {
                        if n == 0 {
                            continue;
                        }
                        for (j, &k) in full.iter().enumerate() {
                            if k == 0 {
                                rows.push(separating_normal(classes[i], classes[j]));
                            }
                        }
                    }
                }
                solve_directional_realizability_lp(m_trades, &rows)?
            } else {
                (0., vec![0.; m_trades], 0)
            };
            let is_realizable = margin > 1e-9;
            if is_realizable
                && !realizable_vertices
                    .iter()
                    .any(|g| same_direction(g, &subgradient, weights, tie_tol, 1e-12))
            {
                realizable_vertices.push(subgradient.clone());
                realizable_subsets.push(candidate.clone());
            }
            candidate_vertices.push(ClarkeCandidateVertex {
                selected_tied_scenarios: candidate,
                subgradient,
                realizability_margin: margin,
                witness_direction: witness,
                is_realizable,
                simplex_pivots: pivots,
            });
        }
    }
    if realizable_vertices.is_empty() {
        return Err(BaselFrtbImaError::LpSolverFailure(
            "no strictly separated ES vertex".into(),
        ));
    }
    let total_algebraic_candidates = candidate_vertices.len();
    let is_differentiable = realizable_vertices.len() == 1;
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
/// deduplicated to relative tolerance 1e−12 per coordinate. Held positions
/// within the supplied cash tie tolerance also allow relative row roundoff.
pub fn filter_realizable_clarke_es_vertices(
    scenario_trade_losses: &[Vec<f64>],
    weights: &[f64],
    alpha: f64,
    tie_tol: f64,
) -> Result<Vec<ClarkeCandidateVertex>, BaselFrtbImaError> {
    let analysis =
        analyze_es_clarke_subdifferential(scenario_trade_losses, weights, alpha, tie_tol)?;
    let mut selected = analysis.realizable_subsets.into_iter().peekable();
    Ok(analysis
        .candidate_vertices
        .into_iter()
        .filter(|v| {
            v.is_realizable
                && selected
                    .next_if(|s| *s == v.selected_tied_scenarios)
                    .is_some()
        })
        .collect())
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
    /// Bank-wide exception count in the 250-day 99% VaR backtest.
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
    let m_c = validate_multi_desk_book(book)?;
    if coalition_mask >> book.desks.len() != 0 {
        return Err(BaselFrtbImaError::InvalidDimension(
            "coalition mask references an unknown desk".into(),
        ));
    }
    Ok(coalition_acr(book, coalition_mask, m_c)?.total)
}

#[derive(Clone, Copy, Default)]
struct CoalitionCapital {
    total: f64,
    market: f64,
    ses: f64,
    surcharge: f64,
}

impl CoalitionCapital {
    fn marginal(self, without: Self, desk: &ImaDeskCoalitionSlice) -> f64 {
        let delta = self.total - without.total;
        if delta.abs() > f64::EPSILON.sqrt() * self.total.max(without.total) {
            return delta;
        }
        // An additive desk can be smaller than one ulp of the coalition.
        // Recover its own charge before combining the non-additive changes.
        if !desk.zone.is_ima_eligible() {
            return desk.standalone_sa_capital;
        }
        signed_sum(
            [
                self.market,
                -without.market,
                self.ses,
                -without.ses,
                self.surcharge,
                -without.surcharge,
                desk.drc_ima_contribution,
            ]
            .into_iter(),
        )
    }
}

fn coalition_acr(
    book: &ImaMultiDeskBook,
    coalition_mask: u64,
    m_c: f64,
) -> Result<CoalitionCapital, BaselFrtbImaError> {
    if coalition_mask == 0 {
        return Ok(CoalitionCapital::default());
    }
    let mut sa_green = 0.0_f64;
    let mut sa_amber = 0.0_f64;
    let mut sa_fallback = 0.0_f64;
    let mut drc_ima = 0.0_f64;
    let mut eligible_indices = Vec::new();

    for (d, desk) in book.desks.iter().enumerate() {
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
        return Ok(CoalitionCapital {
            total: nonnegative_charge(sa_fallback, "fallback SA")?,
            ..Default::default()
        });
    }

    let first_d = eligible_indices[0];
    let mut pooled_scenarios = std::borrow::Cow::Borrowed(&book.desks[first_d].imcc_scenarios);
    if eligible_indices.len() > 1 {
        let pooled = pooled_scenarios.to_mut();
        for c in 0..6 {
            for j in 0..5 {
                for p in 0..3 {
                    let dst = &mut pooled.blocks[c][j][p];
                    let block = |d: usize| &book.desks[d].imcc_scenarios.blocks[c][j][p];
                    if eligible_indices
                        .iter()
                        .any(|&d| block(d).len() != dst.len())
                    {
                        return Err(BaselFrtbImaError::InvalidDimension(
                            "desk scenario block length mismatch in coalition".to_owned(),
                        ));
                    }
                    for (s, x) in dst.iter_mut().enumerate() {
                        *x = signed_sum(eligible_indices.iter().map(|&d| block(d)[s]));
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
    let ses = try_compute_nmrf_ses(&pooled_nmrf, book.rho_ses)?.total_ses;
    let market = m_c * imcc;
    let sa_elig = sa_green + sa_amber;
    let capital = aggregate_ima_capital(
        market + ses + drc_ima,
        sa_elig,
        sa_amber,
        sa_elig,
        sa_fallback,
        None,
    )?;
    Ok(CoalitionCapital {
        total: capital.total,
        market,
        ses,
        surcharge: capital.surcharge,
    })
}

// The same backtesting multiplier applies to every coalition.
fn validate_multi_desk_book(book: &ImaMultiDeskBook) -> Result<f64, BaselFrtbImaError> {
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
    exact_tail_parameters(1, book.confidence)?;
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
    try_basel_backtesting_multiplier(book.bank_wide_var_99_exceptions)
}

/// Allocate `FRTB-IMA` `ACR` across trading desks via exact bitmask Shapley or
/// Scaringi–Bianchetti / Castro–Gómez–Tejada stratified antithetic coalition sampling.
pub fn allocate_frtb_ima_shapley_stratified(
    book: &ImaMultiDeskBook,
    mode: ShapleyAllocationMode,
) -> Result<ShapleyDeskReport, BaselFrtbImaError> {
    let m_c = validate_multi_desk_book(book)?;
    let d_count = book.desks.len();
    let full_mask: u64 = (1_u64 << d_count) - 1;

    let sample_count = match mode {
        ShapleyAllocationMode::StratifiedAntithetic {
            strata_samples_per_size: n,
            ..
        } if d_count > 1 => n
            .checked_mul(2 * ((d_count - 1) / 2))
            .and_then(|x| x.checked_add(2)),
        ShapleyAllocationMode::NaivePermutationMc {
            num_permutations: n,
            ..
        } => Some(n),
        _ => Some(1),
    };
    if sample_count.and_then(|n| n.checked_mul(d_count)).is_none() {
        return Err(BaselFrtbImaError::InvalidDimension(
            "Shapley marginal count overflow".into(),
        ));
    }

    let mut cache: BTreeMap<u64, CoalitionCapital> = BTreeMap::new();
    let mut eval_mask = |mask: u64| -> Result<CoalitionCapital, BaselFrtbImaError> {
        if let Some(&v) = cache.get(&mask) {
            return Ok(v);
        }
        let v = coalition_acr(book, mask, m_c)?;
        cache.insert(mask, v);
        Ok(v)
    };

    let empty = eval_mask(0)?;
    let grand = eval_mask(full_mask)?;
    let total_gain = grand.total - empty.total;

    let means = || vec![ExposureSum::new(); d_count];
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
            for (d, phi_d) in raw_phi.iter_mut().enumerate() {
                let d_bit = 1_u64 << d;
                let mut strata = means();
                for mask in 0..=full_mask {
                    if (mask & d_bit) != 0 {
                        continue;
                    }
                    let k = mask.count_ones() as usize;
                    let v_with = cache[&(mask | d_bit)];
                    let v_without = cache[&mask];
                    strata[k].push(v_with.marginal(v_without, &book.desks[d]));
                    marginal_evaluations += 1;
                }
                let mut all = ExposureSum::new();
                for samples in strata {
                    all.push(samples.mean());
                }
                *phi_d = all.mean();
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
                    let desk = &book.desks[d];
                    strata_means[0] = eval_mask(d_bit)?.marginal(empty, desk);
                    strata_means[d_count - 1] = grand.marginal(eval_mask(others_mask)?, desk);
                    marginal_evaluations += 2;

                    // Interior strata paired with exact antithetic complement S^c = (N \ {d}) \ S.
                    let max_pair_k = (d_count - 1) / 2;
                    for k in 1..=max_pair_k {
                        let k_comp = (d_count - 1) - k;
                        let mut first = ExposureSum::new();
                        let mut second = ExposureSum::new();
                        for _ in 0..strata_samples_per_size {
                            rng.shuffle(&mut others);
                            let mut s_mask = 0_u64;
                            for &idx in others.iter().take(k) {
                                s_mask |= 1_u64 << idx;
                            }
                            let sc_mask = others_mask ^ s_mask;
                            let m1 = eval_mask(s_mask | d_bit)?.marginal(eval_mask(s_mask)?, desk);
                            let m2 =
                                eval_mask(sc_mask | d_bit)?.marginal(eval_mask(sc_mask)?, desk);
                            if k == k_comp {
                                let pair = m1 + m2;
                                first.push(if pair.is_finite() {
                                    pair * 0.5
                                } else {
                                    m1 * 0.5 + m2 * 0.5
                                });
                            } else {
                                first.push(m1);
                                second.push(m2);
                            }
                            marginal_evaluations += 2;
                        }
                        strata_means[k] = first.mean();
                        if k != k_comp {
                            strata_means[k_comp] = second.mean();
                        }
                    }
                    *phi_d = crate::metrics::exposure_mean(&strata_means);
                }

                // Unbiased additive Ruiz–Valenciano–Zarzuelo efficiency bridge:
                let raw_sum = signed_sum(raw_phi.iter().copied());
                let gap = total_gain - raw_sum;
                let shift = if gap.is_finite() {
                    gap / d_count as f64
                } else {
                    total_gain / d_count as f64 - crate::metrics::exposure_mean(&raw_phi)
                };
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
            let mut samples = means();
            for _ in 0..num_permutations {
                rng.shuffle(&mut perm);
                let mut cur_mask = 0_u64;
                let mut prev_val = empty;
                for &d in &perm {
                    cur_mask |= 1_u64 << d;
                    let next_val = eval_mask(cur_mask)?;
                    samples[d].push(next_val.marginal(prev_val, &book.desks[d]));
                    prev_val = next_val;
                    marginal_evaluations += 1;
                }
            }
            for (v, mean) in raw_phi.iter_mut().zip(samples) {
                *v = mean.per_path_with_zeros(1. / num_permutations as f64);
            }
            shapley_allocations.copy_from_slice(&raw_phi);
        }
    }

    let allocated_sum = signed_sum(shapley_allocations.iter().copied());
    let efficiency_residual = (allocated_sum - total_gain).abs();
    if !efficiency_residual.is_finite()
        || raw_phi
            .iter()
            .chain(&shapley_allocations)
            .any(|x| !x.is_finite())
    {
        return Err(BaselFrtbImaError::NonFiniteInput(
            "Shapley allocation".into(),
        ));
    }

    Ok(ShapleyDeskReport {
        desk_ids: book.desks.iter().map(|d| d.desk_id.clone()).collect(),
        shapley_allocations,
        raw_unbridged_allocations: raw_phi,
        grand_coalition_acr: grand.total,
        empty_coalition_acr: empty.total,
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
    /// skipping every strictly safe bulk scenario. Validate the public partition first.
    pub fn reprice_exact_es_selectively(
        &self,
        mut reprice_scenario: impl FnMut(usize) -> f64,
    ) -> Result<f64, BaselFrtbImaError> {
        let (tail_mass, k_tail, theta) =
            exact_tail_parameters(self.total_scenarios, self.confidence)?;
        let sure = self.sure_tail_indices.len();
        let indices = self
            .sure_tail_indices
            .iter()
            .chain(&self.straddling_scenario_indices);
        let count = sure + self.straddling_scenario_indices.len();
        let mut seen = BTreeSet::new();
        if self.total_scenarios < 2
            || sure > k_tail
            || count < k_tail + usize::from(theta > 0.0)
            || count.checked_add(self.strictly_safe_bulk_count) != Some(self.total_scenarios)
            || k_tail != self.tail_full_count
            || theta != self.tail_fractional_weight
            || indices
                .clone()
                .any(|&i| i >= self.total_scenarios || !seen.insert(i))
        {
            return Err(BaselFrtbImaError::InvalidDimension(
                "inconsistent selective tail".into(),
            ));
        }
        let mut tail: Vec<_> = indices.map(|&s| (s, reprice_scenario(s))).collect();
        if tail.iter().any(|(_, x)| !x.is_finite()) {
            return Err(BaselFrtbImaError::NonFiniteInput(
                "selective ES loss".into(),
            ));
        }
        tail[sure..].sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let fractional = (theta > 0.0).then(|| (theta, tail[k_tail].1));
        Ok(empirical_tail_mean(
            tail[..k_tail].iter().map(|&(_, x)| x),
            fractional,
            tail_mass,
        ))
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

    // A convex tail average lies between the cutoff and largest loss
    // even if an outward-rounded endpoint sum exceeds f64 range.
    let es_lo = div_pos_down(sum_lo, tau_lo, tau_hi)
        .next_down()
        .max(var_quantile_lo);
    let es_hi = div_pos_up(sum_hi, tau_lo, tau_hi)
        .next_up()
        .min(hi_sorted[0]);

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
