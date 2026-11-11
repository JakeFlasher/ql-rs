//! Event-book structural overlays, quoted per contract unit (not per issue).
//!
//! Dilution, price-limit and BPS overlays use positive, spot-linear interpolation
//! and TF cash/equity discounting; pledge/notice kernels use bounded exact paths
//! and step-end cash recovery. Comparisons use matched discretizations.
//! Short rolling windows and consecutive triggers are exact; general windows
//! longer than six closes use an exchangeable-oldest-observation count closure.
//! That closure is an approximation to rolling N-of-M, not an exact history DFA.

use crate::contract::{
    CorporateAction, InstrumentClass, MissingObservationPolicy, ResetRule, TriggerRule,
};
use crate::errors::{CbMarketError, CbPricingError};
use crate::events::{EventKind, ExerciseConflictPriority};
use crate::market::ConvertibleMarketSnapshot;
use crate::resolve::{ResolvedConvertibleBond, conversion_terms_at, corporate_action_spot};
use crate::state::{TriggerStateSpace, apply_corporate_action_terms};
use ql_math::{brent_solve, norm_cdf};
use ql_time::{BusinessDayConvention, Date};

/// Structural-engine spelling of the crate's typed pricing error.
pub type CbError = CbPricingError;

#[derive(Clone, Debug, PartialEq)]
pub struct DilutionSmallBalanceConfig {
    /// Original float excluding shares issued through bond conversion.
    pub existing_shares: f64,
    pub issue_notional: f64,
    pub current_remaining_notional: f64,
    pub small_balance_threshold: f64,
    /// Annual conversion attrition, applied only while diluted parity exceeds par.
    pub attrition_intensity: f64,
    /// Balance nodes, augmented by the exact small-call threshold when interior.
    pub balance_buckets: usize,
    /// Target time intervals; mandatory events/trigger observations take precedence.
    /// The recombining spot mesh uses 2 * tree_steps + 1 nodes, bounded to 81..501.
    pub tree_steps: usize,
    pub supply_impact_bps_per_pct_float: f64,
}

impl Default for DilutionSmallBalanceConfig {
    fn default() -> Self {
        Self {
            existing_shares: 1_000_000_000.0,
            issue_notional: 1_000_000_000.0,
            current_remaining_notional: 1_000_000_000.0,
            small_balance_threshold: 30_000_000.0,
            attrition_intensity: 1.0,
            balance_buckets: 41,
            tree_steps: 252,
            supply_impact_bps_per_pct_float: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DilutionSmallBalanceResult {
    pub diluted_cb_price: f64,
    /// Neither dilution nor the additional small-balance call, with ordinary calls retained.
    pub undiluted_cb_price: f64,
    pub dilution_haircut: f64,
    pub small_balance_call_haircut: f64,
    /// Historical shares / original float, anchored at the resolved valuation strike.
    pub effective_dilution_ratio: f64,
    /// Balance threshold met AND a resolved, unprotected call opportunity exists today.
    pub small_balance_already_active: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BoardPriceLimit {
    MainBoard10Pct,
    StarChiNext20Pct,
    StBoard5Pct,
    Custom { down_limit: f64, up_limit: f64 },
}

impl BoardPriceLimit {
    fn bounds(self) -> Result<(f64, f64), CbError> {
        let (down, up) = match self {
            Self::MainBoard10Pct => (0.1, 0.1),
            Self::StarChiNext20Pct => (0.2, 0.2),
            Self::StBoard5Pct => (0.05, 0.05),
            Self::Custom {
                down_limit,
                up_limit,
            } => (down_limit, up_limit),
        };
        if !down.is_finite()
            || !up.is_finite()
            || !(0.0..1.0).contains(&down)
            || down == 0.0
            || up <= 0.0
            || !(1.0 + up).is_finite()
            || 1.0 - down == 1.0
            || 1.0 + up == 1.0
        {
            return Err(invalid(
                "price limits require 0 < down < 1 and finite up > 0",
            ));
        }
        Ok((1.0 - down, 1.0 + up))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TruncatedDriftPolicy {
    /// Clamp GBM with latent drift (r - q - sigma²/2) dt, without re-centering.
    ClampedPhysicalCarry,
    RiskNeutralMartingaleAdjusted,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PriceLimitCbConfig {
    pub board_limit: BoardPriceLimit,
    pub drift_policy: TruncatedDriftPolicy,
    pub spot_nodes: usize,
    pub quadrature_nodes: usize,
    /// Haircut to conversion proceeds on a locked close, not to cash redemption.
    pub limit_lock_haircut_bps: f64,
}

impl Default for PriceLimitCbConfig {
    fn default() -> Self {
        Self {
            board_limit: BoardPriceLimit::MainBoard10Pct,
            drift_policy: TruncatedDriftPolicy::RiskNeutralMartingaleAdjusted,
            spot_nodes: 241,
            quadrature_nodes: 21,
            limit_lock_haircut_bps: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PriceLimitCbResult {
    pub clamped_cb_price: f64,
    pub unbounded_cb_price: f64,
    /// Clamped minus unbounded; not forced to be negative for callable bonds.
    pub price_limit_basis: f64,
    /// Analytic tail masses for the first future exchange-close interval.
    pub daily_limit_up_prob: f64,
    pub daily_limit_down_prob: f64,
    /// Probability of at least one eligible soft-call trigger before maturity,
    /// ignoring voluntary exercise/default, under the documented counter model.
    pub expected_call_trigger_prob: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PriceLimitOutcome {
    pub gross_return: f64,
    pub probability: f64,
    pub limit_locked: bool,
}

/// The actual positive quadrature used by the grid, including both tail atoms.
#[derive(Clone, Debug, PartialEq)]
pub struct PriceLimitStep {
    pub latent_log_shift: f64,
    pub outcomes: Vec<PriceLimitOutcome>,
    pub limit_up_probability: f64,
    pub limit_down_probability: f64,
}

impl PriceLimitStep {
    pub fn expected_gross_return(&self) -> f64 {
        self.outcomes
            .iter()
            .map(|x| x.gross_return * x.probability)
            .sum()
    }
}

impl PriceLimitCbConfig {
    /// `q` is dividend-plus-borrow carry; `dt` is ACT/365 elapsed close-to-close time.
    /// The analytic law AND its quadrature have the calibrated first moment.
    pub fn one_step_transition(
        &self,
        r: f64,
        q: f64,
        sigma: f64,
        dt: f64,
    ) -> Result<PriceLimitStep, CbError> {
        self.validate()?;
        if [r, q, sigma, dt].iter().any(|x| !x.is_finite()) || sigma < 0.0 || dt <= 0.0 {
            return Err(invalid("invalid one-step rate, carry, volatility or time"));
        }
        limited_step(
            r - q,
            sigma,
            dt,
            self,
            &normal_quadrature(self.quadrature_nodes)?,
        )
    }

    fn validate(&self) -> Result<(), CbError> {
        self.board_limit.bounds()?;
        if !(9..=2001).contains(&self.spot_nodes)
            || !(3..=64).contains(&self.quadrature_nodes)
            || !self.limit_lock_haircut_bps.is_finite()
            || !(0.0..=10_000.0).contains(&self.limit_lock_haircut_bps)
        {
            return Err(invalid(
                "invalid spot/quadrature grid or limit-lock haircut",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct BpsResetTrapConfig {
    pub audited_bps_per_share: f64,
    pub share_par_value: f64,
    pub bps_equity_beta: f64,
    pub annual_impairment_drag: f64,
    /// Cost hurdle for an approved, holder-value-improving reset, in bps of par.
    /// This issuer cost is not deducted from the holder's cashflows.
    pub issuer_reset_cost_bps: f64,
    pub spot_nodes: usize,
    pub steps_per_year: usize,
}

impl Default for BpsResetTrapConfig {
    fn default() -> Self {
        Self {
            audited_bps_per_share: 1.0,
            share_par_value: 1.0,
            bps_equity_beta: 0.0,
            annual_impairment_drag: 0.0,
            issuer_reset_cost_bps: 0.0,
            spot_nodes: 201,
            steps_per_year: 252,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BpsResetTrapResult {
    pub bps_constrained_price: f64,
    pub unconstrained_reset_price: f64,
    pub no_reset_price: f64,
    pub reset_trap_value_loss: f64,
    pub put_exercise_indicator_at_spot: bool,
    pub effective_reset_floor: f64,
    pub is_currently_broken_bps: bool,
}

fn invalid(message: &str) -> CbError {
    CbError::InvalidInput(message.into())
}

fn finite(values: &[f64]) -> Result<(), CbError> {
    if values.iter().any(|x| !x.is_finite()) {
        Err(CbError::NonFiniteResult)
    } else {
        Ok(())
    }
}

// Normal Gauss-Hermite: orthonormal physicists' recurrence, then z = sqrt(2) x.
fn normal_quadrature(n: usize) -> Result<Vec<(f64, f64)>, CbError> {
    let mut roots = Vec::with_capacity(n.div_ceil(2));
    let mut nodes = Vec::with_capacity(n);
    let mut z = 0.0;
    for i in 0..n.div_ceil(2) {
        z = match i {
            0 => (2.0 * n as f64 + 1.0).sqrt() - 1.85575 * (2.0 * n as f64 + 1.0).powf(-1.0 / 6.0),
            1 => z - 1.14 * (n as f64).powf(0.426) / z,
            2 => 1.86 * z - 0.86 * roots[0],
            3 => 1.91 * z - 0.91 * roots[1],
            _ => 2.0 * z - roots[i - 2],
        };
        let mut derivative = 0.0;
        let mut converged = false;
        for _ in 0..40 {
            let mut p = std::f64::consts::PI.powf(-0.25);
            let mut prev = 0.0;
            for j in 1..=n {
                let next =
                    (2.0 / j as f64).sqrt() * z * p - ((j - 1) as f64 / j as f64).sqrt() * prev;
                prev = p;
                p = next;
            }
            derivative = (2.0 * n as f64).sqrt() * prev;
            let change = p / derivative;
            z -= change;
            if change.abs() < 2e-14 {
                converged = true;
                break;
            }
        }
        if !converged {
            return Err(CbError::Solver("Gauss-Hermite root failed".into()));
        }
        roots.push(z);
        let weight = 2.0 / (derivative * derivative * std::f64::consts::PI.sqrt());
        nodes.push((std::f64::consts::SQRT_2 * z, weight));
        if 2 * i + 1 < n {
            nodes.push((-std::f64::consts::SQRT_2 * z, weight));
        }
    }
    nodes.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mass: f64 = nodes.iter().map(|x| x.1).sum();
    for (_, w) in &mut nodes {
        *w /= mass;
    }
    Ok(nodes)
}

fn clamped_moments(m: f64, v: f64, low: f64, high: f64) -> (f64, f64, f64) {
    if v == 0.0 {
        let gross = m.exp();
        return (
            gross.clamp(low, high),
            f64::from(gross <= low),
            f64::from(gross >= high),
        );
    }
    let a = (low.ln() - m) / v;
    let b = (high.ln() - m) / v;
    let down = norm_cdf(a);
    let up = norm_cdf(-b);
    let middle = (m + 0.5 * v * v).exp() * (norm_cdf(b - v) - norm_cdf(a - v));
    (low * down + middle + high * up, down, up)
}

fn limited_step(
    carry: f64,
    sigma: f64,
    dt: f64,
    config: &PriceLimitCbConfig,
    gh: &[(f64, f64)],
) -> Result<PriceLimitStep, CbError> {
    let (low, high) = config.board_limit.bounds()?;
    let v = sigma * dt.sqrt();
    let target = (carry * dt).exp();
    if !target.is_finite() || !v.is_finite() || v > 8.0 {
        return Err(invalid(
            "one-step carry/variance is outside numerical range",
        ));
    }
    let mut m = carry * dt - 0.5 * v * v;
    if config.drift_policy == TruncatedDriftPolicy::RiskNeutralMartingaleAdjusted {
        if !(low < target && target < high) {
            return Err(invalid(
                "risk-neutral gross carry must lie strictly inside price limits",
            ));
        }
        m = if v == 0.0 {
            target.ln()
        } else {
            brent_solve(
                |shift| clamped_moments(shift, v, low, high).0 - target,
                low.ln() - 12.0 * v - v * v,
                high.ln() + 12.0 * v,
                2e-14,
                200,
            )
            .map_err(|e| CbError::Solver(format!("clamped drift: {e}")))?
        };
    }
    let (mean, down, up) = clamped_moments(m, v, low, high);
    finite(&[m, mean, down, up])?;
    let mut outcomes = Vec::with_capacity(gh.len() + 2);
    if down > 0.0 {
        outcomes.push(PriceLimitOutcome {
            gross_return: low,
            probability: down,
            limit_locked: true,
        });
    }
    if up > 0.0 {
        outcomes.push(PriceLimitOutcome {
            gross_return: high,
            probability: up,
            limit_locked: true,
        });
    }
    let interior_mass = (1.0 - down - up).max(0.0);
    if interior_mass > 1e-15 {
        let interior_mean = ((mean - low * down - high * up) / interior_mass).clamp(low, high);
        let start = outcomes.len();
        for &(z, w) in gh {
            let gross_return = (m + v * z).exp();
            if gross_return > low && gross_return < high {
                outcomes.push(PriceLimitOutcome {
                    gross_return,
                    probability: w,
                    limit_locked: false,
                });
            }
        }
        if outcomes.len() == start {
            outcomes.push(PriceLimitOutcome {
                gross_return: interior_mean,
                probability: interior_mass,
                limit_locked: false,
            });
        } else {
            let mass: f64 = outcomes[start..].iter().map(|x| x.probability).sum();
            let discrete_mean: f64 = outcomes[start..]
                .iter()
                .map(|x| x.gross_return * x.probability)
                .sum::<f64>()
                / mass;
            // A positive affine contraction toward an endpoint preserves both
            // exact tail atoms and the analytic interior first moment.
            for x in &mut outcomes[start..] {
                x.probability *= interior_mass / mass;
                x.gross_return = if discrete_mean < interior_mean {
                    x.gross_return
                        + (high - x.gross_return) * (interior_mean - discrete_mean)
                            / (high - discrete_mean)
                } else if discrete_mean > interior_mean {
                    low + (x.gross_return - low) * (interior_mean - low) / (discrete_mean - low)
                } else {
                    x.gross_return
                };
            }
        }
    }
    if outcomes.is_empty() {
        return Err(CbError::NonFiniteResult);
    }
    Ok(PriceLimitStep {
        latent_log_shift: m,
        outcomes,
        limit_up_probability: up,
        limit_down_probability: down,
    })
}

fn unbounded_step(
    carry: f64,
    sigma: f64,
    dt: f64,
    gh: &[(f64, f64)],
) -> Result<Vec<PriceLimitOutcome>, CbError> {
    let mut nodes: Vec<_> = gh
        .iter()
        .map(|&(z, probability)| PriceLimitOutcome {
            gross_return: ((carry - 0.5 * sigma * sigma) * dt + sigma * dt.sqrt() * z).exp(),
            probability,
            limit_locked: false,
        })
        .collect();
    let mean: f64 = nodes.iter().map(|x| x.probability * x.gross_return).sum();
    let correction = (carry * dt).exp() / mean;
    finite(&[mean, correction])?;
    for node in &mut nodes {
        node.gross_return *= correction;
    }
    Ok(nodes)
}

#[derive(Clone, Copy)]
enum CounterKind {
    Exact(TriggerStateSpace),
    Run,
    Count,
}

struct Counter {
    rule: TriggerRule,
    kind: CounterKind,
    size: usize,
    seed: usize,
    seen: usize,
    clause_kind: u8,
    windows: Vec<(Date, Date)>,
    waivers: Vec<(Date, Date)>,
}

impl Counter {
    fn new(
        rule: TriggerRule,
        contract: &ResolvedConvertibleBond,
        clause_kind: u8,
    ) -> Result<Self, CbError> {
        if rule.window_days == 0
            || rule.window_days > 252
            || rule.required_days == 0
            || rule.required_days > rule.window_days
            || !rule.threshold.is_finite()
            || rule.threshold <= 0.0
        {
            return Err(invalid("invalid structural trigger window"));
        }
        let history = contract
            .state
            .trigger_counters
            .iter()
            .find(|x| x.rule == rule);
        let observations: Vec<_> = history
            .into_iter()
            .flat_map(|x| &x.window_qualifying_mask)
            .filter(|&&code| code != 0 || rule.missing_policy != MissingObservationPolicy::Skip)
            .map(|&code| code == 3)
            .collect();
        if history.is_some_and(|x| x.window_observations > 0 && x.window_qualifying_mask.is_empty())
            || observations.len() > rule.window_days
            || history.is_some_and(|x| x.window_qualifying_mask.iter().any(|&code| code > 3))
        {
            return Err(invalid(
                "historical trigger observations are missing or exceed their window",
            ));
        }
        let seen = observations.len();
        let (kind, size, seed) = if rule.required_days == rule.window_days {
            let seed = observations.iter().rev().take_while(|&&hit| hit).count();
            (
                CounterKind::Run,
                rule.window_days + 1,
                seed.min(rule.window_days),
            )
        } else if rule.window_days <= 6 {
            let space = TriggerStateSpace::new(rule, 64)?;
            (
                CounterKind::Exact(space),
                space.state_count,
                space.seed_state(history),
            )
        } else {
            (
                CounterKind::Count,
                rule.window_days + 1,
                observations.iter().filter(|&&hit| hit).count(),
            )
        };
        let mut windows: Vec<_> = match clause_kind {
            0 => contract
                .spec
                .spec
                .issuer_calls
                .iter()
                .filter(|c| c.trigger == Some(rule))
                .map(|c| (c.start_date, c.end_date))
                .collect(),
            1 => contract
                .spec
                .spec
                .holder_puts
                .iter()
                .filter(|p| p.trigger == Some(rule))
                .map(|p| (p.start_date, p.end_date))
                .collect(),
            _ => vec![(
                contract.spec.spec.issue_date,
                contract.spec.spec.maturity_date,
            )],
        };
        if windows.is_empty() {
            return Err(invalid("trigger has no contractual observation window"));
        }
        windows.sort_unstable();
        windows.dedup();
        if windows.len() > 1 {
            return Err(CbError::UnsupportedClause("identical trigger rules across distinct observation windows require separate histories".into()));
        }
        let waivers = if clause_kind == 0 {
            contract
                .spec
                .spec
                .issuer_calls
                .iter()
                .filter(|c| c.trigger == Some(rule))
                .flat_map(|c| c.call_waivers.iter().map(|w| (w.start_date, w.end_date)))
                .collect()
        } else {
            Vec::new()
        };
        let mut counter = Self {
            rule,
            kind,
            size,
            seed,
            seen,
            clause_kind,
            windows,
            waivers,
        };
        if !counter.observes(contract.valuation_date) {
            counter.seed = 0;
            counter.seen = 0;
        }
        Ok(counter)
    }

    fn observes(&self, date: Date) -> bool {
        self.windows
            .iter()
            .any(|&(start, end)| start <= date && date <= end)
            && !self
                .waivers
                .iter()
                .any(|&(start, end)| start <= date && date <= end)
    }

    fn active(&self, state: usize) -> bool {
        match self.kind {
            CounterKind::Exact(space) => space.active(state),
            _ => state >= self.rule.required_days,
        }
    }

    fn advance(&self, state: usize, hit: bool, seen: usize) -> [(usize, f64); 2] {
        let h = usize::from(hit);
        match self.kind {
            CounterKind::Exact(space) => [(space.transition(state, hit), 1.0), (0, 0.0)],
            CounterKind::Run => [
                (
                    if hit {
                        (state + 1).min(self.rule.window_days)
                    } else {
                        0
                    },
                    1.0,
                ),
                (0, 0.0),
            ],
            CounterKind::Count => {
                if seen < self.rule.window_days {
                    [((state + h).min(self.rule.window_days), 1.0), (0, 0.0)]
                } else {
                    // Exchangeable count closure: the expired observation is
                    // qualifying with probability count / window, not 1/window.
                    let expires = state as f64 / self.rule.window_days as f64;
                    [
                        ((state + h).min(self.rule.window_days), 1.0 - expires),
                        (state.saturating_sub(1) + h, expires),
                    ]
                }
            }
        }
    }
}

struct Counters {
    entries: Vec<Counter>,
    size: usize,
    seed: usize,
}

#[derive(Clone, Copy)]
struct Branches {
    entries: [(usize, f64); 8],
    len: usize,
}

impl Counters {
    fn new(contract: &ResolvedConvertibleBond) -> Result<Self, CbError> {
        let mut entries: Vec<Counter> = Vec::new();
        for event in &contract.event_book.events {
            if event.date < contract.valuation_date {
                continue;
            }
            let (rule, kind) = match event.kind {
                EventKind::IssuerCall { trigger, .. } => (trigger, 0),
                EventKind::HolderPut { trigger, .. } => (trigger, 1),
                EventKind::Reset { trigger, .. } => (trigger, 2),
                _ => (None, 0),
            };
            if let Some(rule) = rule {
                if entries
                    .iter()
                    .any(|c| c.rule == rule && c.clause_kind != kind)
                {
                    return Err(CbError::UnsupportedClause("identical trigger rules with distinct clause histories need separate resolved counters".into()));
                }
                if !entries.iter().any(|c| c.rule == rule) {
                    if entries.len() == 3 {
                        return Err(CbError::ResourceLimit(
                            "joint trigger grid exceeds three distinct rules".into(),
                        ));
                    }
                    entries.push(Counter::new(rule, contract, kind)?);
                }
            }
        }
        let mut size = 1usize;
        let mut seed = 0usize;
        let limit = || CbError::ResourceLimit("joint trigger grid exceeds 4096 states".into());
        for c in &entries {
            let next_size = size
                .checked_mul(c.size)
                .filter(|n| *n <= 4096)
                .ok_or_else(limit)?;
            seed = c
                .seed
                .checked_mul(size)
                .and_then(|n| seed.checked_add(n))
                .ok_or_else(limit)?;
            size = next_size;
        }
        Ok(Self {
            entries,
            size,
            seed,
        })
    }

    fn active(&self, rule: Option<TriggerRule>, mut state: usize) -> bool {
        let Some(rule) = rule else {
            return true;
        };
        for c in &self.entries {
            if c.rule == rule {
                return c.active(state % c.size);
            }
            state /= c.size;
        }
        false
    }

    fn hits(&self, spot: f64, strike: f64) -> usize {
        self.entries.iter().enumerate().fold(0, |mask, (i, c)| {
            mask | (usize::from(c.rule.qualifies(spot, strike)) << i)
        })
    }

    fn transitions(&self, next_date: Date, seen: &[usize]) -> Vec<Branches> {
        let patterns = 1 << self.entries.len();
        let mut table = Vec::with_capacity(self.size * patterns);
        for state in 0..self.size {
            for hits in 0..patterns {
                let mut branches = Branches {
                    entries: [(0, 0.0); 8],
                    len: 1,
                };
                branches.entries[0] = (0, 1.0);
                let mut remainder = state;
                let mut stride = 1;
                for (i, c) in self.entries.iter().enumerate() {
                    let choices = if c.observes(next_date) {
                        c.advance(remainder % c.size, hits & (1 << i) != 0, seen[i])
                    } else {
                        [(0, 1.0), (0, 0.0)]
                    };
                    remainder /= c.size;
                    let mut next = Branches {
                        entries: [(0, 0.0); 8],
                        len: 0,
                    };
                    for &(prefix, p) in &branches.entries[..branches.len] {
                        for &(suffix, q) in &choices {
                            if q > 0.0 {
                                next.entries[next.len] = (prefix + stride * suffix, p * q);
                                next.len += 1;
                            }
                        }
                    }
                    stride *= c.size;
                    branches = next;
                }
                table.push(branches);
            }
        }
        table
    }
}

#[derive(Clone, Copy, Default)]
struct Value {
    cash: f64,
    equity: f64,
    hit: f64,
}

impl Value {
    fn total(self) -> f64 {
        self.cash + self.equity
    }
    fn add(&mut self, other: Self, weight: f64) {
        self.cash += weight * other.cash;
        self.equity += weight * other.equity;
        self.hit += weight * other.hit;
    }
    fn cash(amount: f64, hit: f64) -> Self {
        Self {
            cash: amount,
            equity: 0.0,
            hit,
        }
    }
    fn shares(amount: f64, hit: f64) -> Self {
        Self {
            cash: 0.0,
            equity: amount,
            hit,
        }
    }
    fn max(self, other: Self) -> Self {
        if other.total() > self.total() {
            other
        } else {
            self
        }
    }
    fn min(self, other: Self) -> Self {
        if other.total() < self.total() {
            other
        } else {
            self
        }
    }
}

struct Point {
    date: Date,
    time: f64,
    strike: f64,
    principal: f64,
    shares_scale: f64,
}

struct Grid<'a> {
    contract: &'a ResolvedConvertibleBond,
    market: &'a ConvertibleMarketSnapshot,
    points: Vec<Point>,
    spots: Vec<f64>,
    counters: Counters,
    observation_counts: Vec<Vec<usize>>,
    corporate_actions: Vec<(Vec<CorporateAction>, Vec<f64>)>,
    sigma: f64,
    ratio_scale: f64,
}

impl<'a> Grid<'a> {
    fn new(
        contract: &'a ResolvedConvertibleBond,
        market: &'a ConvertibleMarketSnapshot,
        nodes: usize,
        requested_steps: Option<usize>,
    ) -> Result<Self, CbError> {
        market.validate_for_pricing()?;
        if market.valuation_date != contract.valuation_date
            || market.venue != contract.spec.spec.venue
            || market.currency != contract.spec.spec.currency
        {
            return Err(invalid("market identity must match resolved contract"));
        }
        if !matches!(
            contract.spec.spec.instrument_class,
            InstrumentClass::PublicOffering | InstrumentClass::PrivatePlacement
        ) || market.cross_currency.is_some()
            || market.equity_smile.is_some()
            || contract.spec.spec.make_whole.is_some()
            || !contract
                .spec
                .spec
                .default_terms
                .policy
                .deterministic_supported()
        {
            return Err(CbError::UnsupportedClause("structural grids require ordinary single-currency, flat-volatility CBs without make-whole".into()));
        }
        if contract
            .exercise_schedules
            .iter()
            .any(|s| s.decision_date >= contract.valuation_date && s.notice_days != 0)
            || contract.spec.spec.conversion_settlement.settlement_lag_days != 0
            || contract.spec.spec.conversion.settlement_lag_days != 0
        {
            return Err(CbError::UnsupportedClause("structural grids require immediate exercise/conversion settlement; notice-period states are not approximated".into()));
        }
        let surface = market
            .equity_surface
            .as_ref()
            .ok_or_else(|| CbMarketError::MissingMarketInput("equity volatility".into()))?;
        let end = contract
            .event_book
            .events
            .iter()
            .map(|e| e.date)
            .max()
            .unwrap_or(contract.spec.spec.maturity_date)
            .max(contract.spec.spec.maturity_date);
        let horizon = (end - contract.valuation_date) as f64 / 365.0;
        if horizon < 0.0 || horizon > surface.max_time || horizon < surface.min_time {
            return Err(CbMarketError::OutOfDomain.into());
        }
        let counters = Counters::new(contract)?;
        let mut business_dates = vec![contract.valuation_date];
        let mut date = contract.valuation_date.add_days(1);
        while date <= end {
            if contract.calendar.is_business_day(date)? {
                business_dates.push(date);
            }
            date = date.add_days(1);
        }
        let mut dates = business_dates.clone();
        if let Some(steps) = requested_steps
            && counters.entries.is_empty()
            && steps + 1 < dates.len()
        {
            dates = (0..=steps)
                .map(|i| business_dates[i * (business_dates.len() - 1) / steps])
                .collect();
        }
        dates.extend(
            contract
                .event_book
                .events
                .iter()
                .filter(|e| e.date >= contract.valuation_date)
                .map(|e| e.date),
        );
        for d in [
            contract.spec.spec.conversion.window_start,
            contract.spec.spec.conversion.window_end,
        ] {
            if d >= contract.valuation_date && d <= end {
                for convention in [
                    BusinessDayConvention::Preceding,
                    BusinessDayConvention::Following,
                ] {
                    let adjusted = contract.calendar.adjust(d, convention)?;
                    if adjusted >= contract.valuation_date && adjusted <= end {
                        dates.push(adjusted);
                    }
                }
            }
        }
        for w in &contract.spec.spec.conversion.suspension_windows {
            for d in [w.start_date, w.end_date.add_days(1)] {
                if d >= contract.valuation_date && d <= end {
                    dates.push(
                        contract
                            .calendar
                            .adjust(d, BusinessDayConvention::Following)?
                            .min(end),
                    );
                }
            }
        }
        for d in &market.dividends {
            if d.date <= end {
                dates.push(
                    contract
                        .calendar
                        .adjust(d.date, BusinessDayConvention::Following)?,
                );
            }
        }
        dates.push(end);
        dates.sort_unstable();
        dates.dedup();
        if dates.len() > 10_000 {
            return Err(CbError::ResourceLimit(
                "structural grid exceeds 10000 dates".into(),
            ));
        }
        let recovery = market
            .credit_recovery
            .unwrap_or(contract.spec.spec.default_terms.recovery_rate);
        if !recovery.is_finite() || !(0.0..=1.0).contains(&recovery) {
            return Err(invalid("invalid credit recovery"));
        }
        let mut points = Vec::with_capacity(dates.len());
        let mut principal = contract.state.outstanding_principal;
        let mut shares_scale = 1.0;
        let mut path_spot = market.spot;
        let mut low = market.spot;
        let mut high = market.spot;
        let mut previous_date = contract.valuation_date;
        // Resolution may have been performed without historical replay on a
        // reset decision date. Carry an unconditional root reset forward too.
        let mut anchored = contract.clone();
        for event in contract.events_on(contract.valuation_date) {
            if let EventKind::Reset {
                price,
                trigger: None,
                ..
            } = event.kind
            {
                anchored.state.conversion_price = anchored.state.conversion_price.min(price);
            }
        }
        anchored.state.conversion_ratio *=
            contract.state.conversion_price / anchored.state.conversion_price;
        for date in dates {
            for event in &contract.event_book.events {
                if event.date <= previous_date || event.date > date {
                    continue;
                }
                if let EventKind::CorporateAction(action) = &event.kind {
                    path_spot = corporate_action_spot(path_spot, action);
                    shares_scale *= match action {
                        CorporateAction::BonusOrSplit { factor, .. }
                        | CorporateAction::CapitalReduction { factor, .. } => *factor,
                        CorporateAction::EquityDistribution {
                            bonus_share_rate,
                            new_share_rate,
                            ..
                        } => 1.0 + bonus_share_rate + new_share_rate,
                        CorporateAction::RightsIssue { rights_ratio, .. } => 1.0 + rights_ratio,
                        CorporateAction::AdditionalIssue {
                            additional_ratio, ..
                        } => 1.0 + additional_ratio,
                        _ => 1.0,
                    };
                }
            }
            for action in &contract.spec.spec.corporate_actions {
                if let CorporateAction::PartialRedemption { fraction, .. } = action {
                    let d = contract
                        .calendar
                        .adjust(action.date(), BusinessDayConvention::Following)?;
                    if d > previous_date && d <= date {
                        principal *= 1.0 - fraction;
                    }
                }
            }
            low = low.min(path_spot.max(market.spot * 1e-6));
            high = high.max(path_spot);
            let time = (date - contract.valuation_date) as f64 / 365.0;
            let strike = conversion_terms_at(&anchored, Some(date), true).0;
            finite(&[
                strike,
                principal,
                shares_scale,
                market.discount_factor(time),
                market.borrow_rate(time)?,
            ])?;
            if strike <= 0.0 || principal < 0.0 || shares_scale <= 0.0 {
                return Err(invalid("invalid resolved conversion/principal terms"));
            }
            points.push(Point {
                date,
                time,
                strike,
                principal,
                shares_scale,
            });
            previous_date = date;
        }
        let mut seen: Vec<_> = counters.entries.iter().map(|c| c.seen).collect();
        let mut observation_counts = vec![seen.clone()];
        for point in points.iter().skip(1) {
            for (count, counter) in seen.iter_mut().zip(&counters.entries) {
                *count = if counter.observes(point.date) {
                    (*count + 1).min(counter.rule.window_days)
                } else {
                    0
                };
            }
            observation_counts.push(seen.clone());
        }
        let mut carry_min = 0.0_f64;
        let mut carry_max = 0.0_f64;
        let mut accumulated_borrow = 0.0;
        for pair in points.windows(2) {
            accumulated_borrow += interval_borrow_rate(market, pair[0].time, pair[1].time)?
                * (pair[1].time - pair[0].time);
            let drift = -market.discount_factor(pair[1].time).ln() - accumulated_borrow;
            carry_min = carry_min.min(drift);
            carry_max = carry_max.max(drift);
        }
        let width = (6.0 * surface.flat_volatility * horizon.sqrt() + 0.35).max(0.5);
        if !width.is_finite() || width + carry_max - carry_min > 60.0 {
            return Err(invalid("spot grid range is too large"));
        }
        let log_low = low.ln() + carry_min - width;
        let log_high = high.ln() + carry_max + width;
        let mut spots: Vec<_> = (0..nodes)
            .map(|i| (log_low + (log_high - log_low) * i as f64 / (nodes - 1) as f64).exp())
            .collect();
        spots.push(market.spot);
        spots.push(0.0); // Absorbing zero-equity boundary, including large cash dividends.
        spots.sort_by(f64::total_cmp);
        spots.dedup_by(|a, b| (*a - *b).abs() <= 1e-13 * market.spot);
        let ratio_scale = contract.state.conversion_ratio * contract.state.conversion_price
            / contract.state.outstanding_principal;
        finite(&[ratio_scale, *spots.last().unwrap_or(&0.0)])?;
        if ratio_scale <= 0.0 {
            return Err(invalid("positive resolved conversion ratio required"));
        }
        let corporate_actions = points
            .iter()
            .map(|point| {
                let mut actions = Vec::new();
                let mut has_dividend = false;
                for event in contract.events_on(point.date) {
                    let action = match &event.kind {
                        EventKind::CorporateAction(action) => Some(action.clone()),
                        EventKind::Dividend => Some(CorporateAction::Dividend {
                            ex_date: point.date,
                            amount_per_share: event.cash_amount,
                            source_id: event.source_id.clone(),
                        }),
                        _ => None,
                    };
                    if let Some(action) = action {
                        has_dividend |= matches!(
                            action,
                            CorporateAction::Dividend { .. }
                                | CorporateAction::EquityDistribution { .. }
                        );
                        actions.push(action);
                    }
                }
                let mut cash_dividends = Vec::new();
                if !has_dividend {
                    for dividend in &market.dividends {
                        if contract
                            .calendar
                            .adjust(dividend.date, BusinessDayConvention::Following)
                            .ok()
                            == Some(point.date)
                        {
                            cash_dividends.push(dividend.amount);
                        }
                    }
                }
                (actions, cash_dividends)
            })
            .collect::<Vec<_>>();
        Ok(Self {
            contract,
            market,
            points,
            spots,
            counters,
            observation_counts,
            corporate_actions,
            sigma: surface.flat_volatility,
            ratio_scale,
        })
    }

    fn corporate_transition(&self, index: usize, mut spot: f64, mut strike: f64) -> (f64, f64) {
        let mut ratio = self.contract.spec.spec.face_per_unit / strike;
        let (actions, dividends) = &self.corporate_actions[index];
        for action in actions {
            spot = corporate_action_spot(spot, action);
            apply_corporate_action_terms(&self.contract.spec, &mut strike, &mut ratio, action);
        }
        for amount in dividends {
            spot = (spot - amount).max(0.0);
        }
        (spot, strike)
    }
}

enum Axis {
    Single,
    Balance(Vec<f64>),
    Strike(Vec<f64>),
}

impl Axis {
    fn nodes(&self) -> &[f64] {
        match self {
            Self::Single => &[0.0],
            Self::Balance(x) | Self::Strike(x) => x,
        }
    }

    fn bracket(&self, x: f64) -> Interp {
        let nodes = self.nodes();
        let mut interpolation = bracket(nodes, x);
        if matches!(self, Self::Strike(_)) && interpolation.lower != interpolation.upper {
            // Interpolate in conversion shares, preserving affine parity exactly.
            let low = 1.0 / nodes[interpolation.lower];
            let high = 1.0 / nodes[interpolation.upper];
            interpolation.weight = (low - 1.0 / x) / (low - high);
        }
        interpolation
    }
}

#[derive(Clone, Copy)]
enum ResetMode<'a> {
    Contractual,
    Disabled,
    Bps(&'a BpsResetTrapConfig, bool),
}

struct Scenario<'a> {
    axis: &'a Axis,
    balance: Option<&'a DilutionSmallBalanceConfig>,
    dilute: bool,
    historical_shares_ratio: f64,
    small_call: bool,
    limits: Option<&'a PriceLimitCbConfig>,
    reset: ResetMode<'a>,
}

#[derive(Clone, Copy)]
struct Interp {
    lower: usize,
    upper: usize,
    weight: f64,
}

fn bracket(nodes: &[f64], x: f64) -> Interp {
    let upper = nodes.partition_point(|v| *v <= x);
    if upper == 0 {
        return Interp {
            lower: 0,
            upper: 0,
            weight: 0.0,
        };
    }
    if upper == nodes.len() {
        return Interp {
            lower: upper - 1,
            upper: upper - 1,
            weight: 0.0,
        };
    }
    let lower = upper - 1;
    Interp {
        lower,
        upper,
        weight: (x - nodes[lower]) / (nodes[upper] - nodes[lower]),
    }
}

struct Layout {
    spots: usize,
    counters: usize,
    locks: usize,
}

impl Layout {
    fn index(&self, feature: usize, counter: usize, spot: usize, lock: usize) -> usize {
        ((feature * self.counters + counter) * self.spots + spot) * self.locks + lock
    }

    fn sample(
        &self,
        values: &[Value],
        feature: Interp,
        counter: usize,
        spot: Interp,
        lock: usize,
    ) -> Value {
        let mut v = Value::default();
        for (f, fw) in [
            (feature.lower, 1.0 - feature.weight),
            (feature.upper, feature.weight),
        ] {
            for (s, sw) in [(spot.lower, 1.0 - spot.weight), (spot.upper, spot.weight)] {
                let weight = fw * sw;
                if weight > 0.0 {
                    v.add(values[self.index(f, counter, s, lock)], weight);
                }
            }
        }
        v
    }
}

struct Jump {
    feature: Interp,
    spot: Interp,
    hits: usize,
    probability: f64,
    lock: usize,
}

impl Scenario<'_> {
    fn strike(&self, point: &Point, feature: f64) -> f64 {
        if matches!(self.axis, Axis::Strike(_)) {
            feature
        } else {
            point.strike
        }
    }

    fn effective_spot(&self, point: &Point, spot: f64, remaining: f64) -> f64 {
        if self.dilute
            && let Some(config) = self.balance
        {
            // Historical shares (and their split-adjusted fraction of float)
            // never depend on a later conversion-price reset.
            let converted_shares_ratio = self.historical_shares_ratio
                + ((config.current_remaining_notional - remaining) / point.strike)
                    / config.existing_shares
                    / point.shares_scale;
            // One percent of float is 0.01 shares/existing-shares; bps -> fraction.
            spot / (1.0 + converted_shares_ratio)
                * (-config.supply_impact_bps_per_pct_float * converted_shares_ratio / 100.0).exp()
        } else {
            spot
        }
    }

    fn conversion_capital_per_share(&self, point: &Point, remaining: f64, next: f64) -> f64 {
        self.balance.filter(|_| self.dilute).map_or(0.0, |c| {
            (remaining - next) / (c.existing_shares * point.shares_scale)
        })
    }

    fn conversion(
        &self,
        grid: &Grid<'_>,
        point: &Point,
        spot: f64,
        feature: f64,
        lock: usize,
        hit: f64,
    ) -> Value {
        let haircut = if lock == 1 {
            self.limits
                .map_or(0.0, |c| c.limit_lock_haircut_bps / 10_000.0)
        } else {
            0.0
        };
        let parity = grid.ratio_scale * point.principal / self.strike(point, feature)
            * self.effective_spot(point, spot, feature)
            * (1.0 - haircut);
        let mut v = Value::shares(parity, hit);
        if grid.contract.spec.spec.conversion.accrued_interest
            || grid
                .contract
                .spec
                .spec
                .conversion_settlement
                .accrued_interest_on_conversion
        {
            v.cash = crate::cashflows::exercise_accrued_amount(
                &grid.contract.coupons,
                point.date,
                grid.contract.spec.spec.face_per_unit,
            );
        }
        v
    }
}

fn apply_exercise(
    grid: &Grid<'_>,
    scenario: &Scenario<'_>,
    point: &Point,
    mut v: Value,
    spot: f64,
    feature: f64,
    counter: usize,
    lock: usize,
) -> Value {
    let events = grid.contract.events_on(point.date);
    let small = scenario.small_call
        && scenario.balance.is_some_and(|c| {
            c.small_balance_threshold > 0.0 && feature < c.small_balance_threshold
        });
    let conversion = scenario.conversion(grid, point, spot, feature, lock, v.hit);
    let is_partial = |e: &crate::events::ResolvedEvent| {
        matches!(e.kind, EventKind::Redemption)
            && grid.contract.spec.spec.corporate_actions.iter().any(|a| {
                a.source_id() == e.source_id
                    && matches!(a, CorporateAction::PartialRedemption { .. })
            })
    };
    let step_cash = events
        .iter()
        .filter(|e| matches!(e.kind, EventKind::Coupon) || is_partial(e))
        .map(|e| e.cash_amount)
        .sum::<f64>();
    let principal_scale = grid
        .contract
        .spec
        .spec
        .corporate_actions
        .iter()
        .filter_map(|a| match a {
            CorporateAction::PartialRedemption {
                effective_date,
                fraction,
                ..
            } if *effective_date == point.date => Some(1.0 - fraction),
            _ => None,
        })
        .product::<f64>();
    for e in events {
        if let EventKind::IssuerCall {
            trigger: Some(rule),
            ..
        } = e.kind
            && grid.counters.active(Some(rule), counter)
        {
            v.hit = 1.0;
        }
        if matches!(e.kind, EventKind::Redemption) && !is_partial(e) {
            v.cash += e.cash_amount;
        }
    }
    if let Some(e) = events.iter().find(|e| matches!(e.kind, EventKind::Default)) {
        return Value::cash(
            crate::resolve::default_settlement(grid.contract, point.date, e.cash_amount),
            v.hit,
        );
    }
    let conversion = Value {
        hit: v.hit,
        ..conversion
    };
    let available = grid.contract.conversion_is_available(point.date);
    if available {
        v = v.max(conversion);
    }
    // Apply lower-priority rights first, so the published conflict policy is
    // authoritative even when an issuer cap and holder floor overlap.
    for priority in grid
        .contract
        .event_book
        .conflict_policy
        .priority
        .iter()
        .rev()
    {
        for event in events {
            match (&event.kind, priority) {
                (
                    EventKind::IssuerCall { price, trigger, .. },
                    ExerciseConflictPriority::IssuerCall,
                ) if small || grid.counters.active(*trigger, counter) => {
                    let mut ceiling = Value::cash(*price * principal_scale, v.hit);
                    if available {
                        ceiling = ceiling.max(conversion);
                    }
                    v = v.min(ceiling);
                }
                (
                    EventKind::HolderPut { price, trigger, .. },
                    ExerciseConflictPriority::HolderPut,
                ) if grid.counters.active(*trigger, counter) => {
                    v = v.max(Value::cash(*price * principal_scale, v.hit));
                }
                (EventKind::MandatoryConversion, ExerciseConflictPriority::MandatoryConversion) => {
                    v = conversion;
                }
                _ => {}
            }
        }
    }
    v.cash += step_cash;
    v
}

pub(crate) fn interval_borrow_rate(
    market: &ConvertibleMarketSnapshot,
    left: f64,
    right: f64,
) -> Result<f64, CbError> {
    let rate = market.average_borrow_rate(left, right);
    if !rate.is_finite() {
        return Err(CbMarketError::OutOfDomain.into());
    }
    Ok(rate)
}

pub(crate) fn legal_reset_tick(raw: f64, decimals: u8) -> Result<f64, CbError> {
    let (q, r, _) = crate::state::tick_quotient(raw, decimals)
        .ok_or_else(|| invalid("reset floor exceeds exact tick domain"))?;
    let ticks = q
        .checked_add(u128::from(r != 0))
        .ok_or_else(|| invalid("reset floor overflow"))?;
    let projected = ticks as f64 / 10.0_f64.powi(i32::from(decimals));
    finite(&[projected])?;
    Ok(projected)
}

fn reset_floor(
    config: &BpsResetTrapConfig,
    constrained: bool,
    grid: &Grid<'_>,
    point: &Point,
    spot: f64,
    rule: Option<&ResetRule>,
) -> Result<f64, CbError> {
    let legal = rule.and_then(|r| r.statutory_floor);
    let mut floor = config
        .share_par_value
        .max(legal.and_then(|f| f.avg_20d_spot).unwrap_or(spot))
        .max(legal.and_then(|f| f.prev_1d_spot).unwrap_or(spot));
    if constrained {
        let audited = config.audited_bps_per_share.max(
            rule.and_then(|r| r.statutory_floor)
                .and_then(|f| f.audited_bps)
                .unwrap_or(0.0),
        );
        let bps = audited / point.shares_scale
            * (spot * point.shares_scale / grid.market.spot).powf(config.bps_equity_beta)
            * (-config.annual_impairment_drag * point.time).exp();
        floor = floor.max(bps);
    }
    if let Some(rule) = rule {
        floor = floor.max(rule.reset_price).max(rule.lower_bound).max(
            rule.floor_ratio.unwrap_or(0.0) * grid.contract.spec.spec.conversion.initial_price,
        );
        if let Some(legal) = rule.statutory_floor {
            floor = floor.max(legal.par_floor.unwrap_or(0.0));
        }
    }
    legal_reset_tick(
        floor,
        grid.contract.spec.spec.conversion_settlement.price_decimals,
    )
}

fn apply_resets(
    grid: &Grid<'_>,
    scenario: &Scenario<'_>,
    point: &Point,
    layout: &Layout,
    values: &mut [Value],
    before: &mut [Value],
) -> Result<(), CbError> {
    let Axis::Strike(strikes) = scenario.axis else {
        return Ok(());
    };
    if matches!(scenario.reset, ResetMode::Disabled) {
        return Ok(());
    }
    for event in grid.contract.events_on(point.date).iter().rev() {
        let EventKind::Reset { price, trigger, .. } = event.kind else {
            continue;
        };
        let rule = grid
            .contract
            .spec
            .spec
            .resets
            .iter()
            .find(|r| r.source_id == event.source_id)
            .or_else(|| {
                grid.contract.spec.spec.resets.iter().find(|r| {
                    grid.contract
                        .calendar
                        .adjust(r.effective_date, BusinessDayConvention::Following)
                        .ok()
                        == Some(point.date)
                })
            });
        before.copy_from_slice(values);
        for (f, &strike) in strikes.iter().enumerate() {
            for counter in 0..grid.counters.size {
                if !grid.counters.active(trigger, counter) {
                    continue;
                }
                for (s, &spot) in grid.spots.iter().enumerate() {
                    let (lower, upper, hurdle) = match scenario.reset {
                        ResetMode::Bps(config, constrained) => {
                            let rule = rule.ok_or_else(|| {
                                invalid("resolved reset is missing its prospectus terms")
                            })?;
                            (
                                reset_floor(config, constrained, grid, point, spot, Some(rule))?,
                                rule.upper_bound.unwrap_or(strike).min(strike),
                                point.principal * config.issuer_reset_cost_bps / 10_000.0,
                            )
                        }
                        _ => (price.min(strike), price.min(strike), 0.0),
                    };
                    finite(&[lower, upper, hurdle])?;
                    if lower > upper || lower >= strike {
                        continue;
                    }
                    for lock in 0..layout.locks {
                        let index = layout.index(f, counter, s, lock);
                        let spot_index = Interp {
                            lower: s,
                            upper: s,
                            weight: 0.0,
                        };
                        let mut reset = layout.sample(
                            before,
                            scenario.axis.bracket(lower),
                            counter,
                            spot_index,
                            lock,
                        );
                        if matches!(scenario.reset, ResetMode::Bps(..)) {
                            // A less restrictive floor offers every partial reset
                            // available under a higher floor, not just one strike.
                            for k in strikes.partition_point(|x| *x < lower)
                                ..strikes.partition_point(|x| *x <= upper)
                            {
                                let candidate = legal_reset_tick(
                                    strikes[k],
                                    grid.contract.spec.spec.conversion_settlement.price_decimals,
                                )?;
                                if candidate <= upper && candidate < strike {
                                    reset = reset.max(layout.sample(
                                        before,
                                        scenario.axis.bracket(candidate),
                                        counter,
                                        spot_index,
                                        lock,
                                    ));
                                }
                            }
                            if reset.total() > before[index].total() + hurdle {
                                values[index] = reset;
                            }
                        } else {
                            values[index] = reset;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

fn rollback(
    grid: &Grid<'_>,
    scenario: &Scenario<'_>,
    quadrature_nodes: usize,
) -> Result<Value, CbError> {
    let feature_nodes = scenario.axis.nodes();
    let layout = Layout {
        spots: grid.spots.len(),
        counters: grid.counters.size,
        locks: if scenario
            .limits
            .is_some_and(|c| c.limit_lock_haircut_bps > 0.0)
        {
            2
        } else {
            1
        },
    };
    let cells = feature_nodes
        .len()
        .checked_mul(layout.spots)
        .and_then(|n| n.checked_mul(layout.counters))
        .and_then(|n| n.checked_mul(layout.locks))
        .ok_or_else(|| invalid("grid dimension overflow"))?;
    let work = (cells as u128) * (grid.points.len() as u128) * (quadrature_nodes as u128 + 2);
    if cells > 2_000_000 || work > 800_000_000 {
        return Err(CbError::ResourceLimit(
            "structural state grid is too large; reduce nodes or separate distinct trigger clauses"
                .into(),
        ));
    }
    let gh = normal_quadrature(quadrature_nodes)?;
    let patterns = 1 << grid.counters.entries.len();
    let recovery = grid
        .market
        .credit_recovery
        .unwrap_or(grid.contract.spec.spec.default_terms.recovery_rate);
    let mut next = vec![Value::default(); cells];
    let mut current = next.clone();
    let mut reset_scratch = if matches!(scenario.axis, Axis::Strike(_)) {
        vec![Value::default(); cells]
    } else {
        Vec::new()
    };
    let mut jumps = Vec::with_capacity(quadrature_nodes + 2);
    for i in (0..grid.points.len()).rev() {
        let point = &grid.points[i];
        current.fill(Value::default());
        if let Some(future) = grid.points.get(i + 1) {
            let dt = future.time - point.time;
            let discount =
                grid.market.discount_factor(future.time) / grid.market.discount_factor(point.time);
            let r = -discount.ln() / dt;
            let borrow = interval_borrow_rate(grid.market, point.time, future.time)?;
            let carry = r - borrow;
            let survival = grid.market.survival_probability(future.time)
                / grid.market.survival_probability(point.time);
            let cash_discount = discount * survival.powf(1.0 - recovery);
            finite(&[discount, cash_discount, carry])?;
            let outcomes = if let Some(config) = scenario.limits {
                limited_step(carry, grid.sigma, dt, config, &gh)?.outcomes
            } else {
                unbounded_step(carry, grid.sigma, dt, &gh)?
            };
            let transitions = grid
                .counters
                .transitions(future.date, &grid.observation_counts[i]);
            for (f, &feature) in feature_nodes.iter().enumerate() {
                let strike = scenario.strike(point, feature);
                for (s, &spot) in grid.spots.iter().enumerate() {
                    let next_feature = if let Some(config) = scenario.balance {
                        let parity = grid.ratio_scale * point.principal / strike
                            * scenario.effective_spot(point, spot, feature);
                        if parity > point.principal
                            && grid.contract.conversion_is_available(point.date)
                        {
                            feature * (-config.attrition_intensity * dt).exp()
                        } else {
                            feature
                        }
                    } else {
                        feature
                    };
                    // The latent spot is equity capital per original share.
                    // Conversion extinguishes debt once; issued shares dilute
                    // the resulting capital separately in effective_spot.
                    let capital_per_share =
                        scenario.conversion_capital_per_share(point, feature, next_feature);
                    let reference = grid.corporate_transition(i + 1, spot, strike).0;
                    let expected = grid
                        .corporate_transition(
                            i + 1,
                            spot * (carry * dt).exp() + capital_per_share,
                            strike,
                        )
                        .0;
                    let limited = if let Some(config) = scenario.limits {
                        if reference > 0.0 && expected > 0.0 {
                            Some(
                                limited_step(
                                    (expected / reference).ln() / dt,
                                    grid.sigma,
                                    dt,
                                    config,
                                    &gh,
                                )?
                                .outcomes,
                            )
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    let node_outcomes = limited.as_ref().unwrap_or(&outcomes);
                    jumps.clear();
                    jumps.extend(node_outcomes.iter().map(|outcome| {
                        let (mut next_spot, next_strike) = grid.corporate_transition(
                            i + 1,
                            spot * outcome.gross_return + capital_per_share,
                            strike,
                        );
                        if limited.is_some() {
                            next_spot = reference * outcome.gross_return;
                        }
                        let (target, trigger_strike) = if matches!(scenario.axis, Axis::Strike(_)) {
                            (next_strike, next_strike)
                        } else {
                            (next_feature, future.strike)
                        };
                        let observed_spot = scenario.effective_spot(future, next_spot, target);
                        Jump {
                            feature: scenario.axis.bracket(target),
                            spot: bracket(&grid.spots, next_spot),
                            hits: grid.counters.hits(observed_spot, trigger_strike),
                            probability: outcome.probability,
                            lock: usize::from(outcome.limit_locked && layout.locks == 2),
                        }
                    }));
                    for counter in 0..layout.counters {
                        let mut continuation = Value::default();
                        for jump in &jumps {
                            let branches = transitions[counter * patterns + jump.hits];
                            for &(target, probability) in &branches.entries[..branches.len] {
                                continuation.add(
                                    layout.sample(
                                        &next,
                                        jump.feature,
                                        target,
                                        jump.spot,
                                        jump.lock,
                                    ),
                                    jump.probability * probability,
                                );
                            }
                        }
                        continuation.cash *= cash_discount;
                        continuation.equity *= discount;
                        for lock in 0..layout.locks {
                            current[layout.index(f, counter, s, lock)] = continuation;
                        }
                    }
                }
            }
        }
        for (f, &feature) in feature_nodes.iter().enumerate() {
            for counter in 0..layout.counters {
                for (s, &spot) in grid.spots.iter().enumerate() {
                    for lock in 0..layout.locks {
                        let index = layout.index(f, counter, s, lock);
                        current[index] = apply_exercise(
                            grid,
                            scenario,
                            point,
                            current[index],
                            spot,
                            feature,
                            counter,
                            lock,
                        );
                    }
                }
            }
        }
        apply_resets(
            grid,
            scenario,
            point,
            &layout,
            &mut current,
            &mut reset_scratch,
        )?;
        std::mem::swap(&mut current, &mut next);
    }
    let initial_feature = match scenario.axis {
        Axis::Strike(_) => grid.contract.state.conversion_price,
        Axis::Balance(_) => scenario
            .balance
            .map_or(0.0, |c| c.current_remaining_notional),
        Axis::Single => 0.0,
    };
    let value = layout.sample(
        &next,
        scenario.axis.bracket(initial_feature),
        grid.counters.seed,
        bracket(&grid.spots, grid.market.spot),
        0,
    );
    finite(&[value.cash, value.equity, value.hit])?;
    Ok(value)
}

fn strike_axis(grid: &Grid<'_>, bps: Option<&BpsResetTrapConfig>) -> Axis {
    if !grid.contract.event_book.events.iter().any(|e| {
        e.date >= grid.contract.valuation_date && matches!(e.kind, EventKind::Reset { .. })
    }) {
        return Axis::Single;
    }
    let mut strikes: Vec<_> = grid.points.iter().map(|p| p.strike).collect();
    strikes.push(grid.contract.state.conversion_price);
    // The no-reset path can exceed the resolved reset path after a capital
    // reduction or rights issue. Retain its strikes instead of clipping K.
    let mut no_reset_strike = grid.contract.state.conversion_price;
    let mut no_reset_ratio = grid.contract.state.conversion_ratio;
    for event in &grid.contract.event_book.events {
        if event.date <= grid.contract.valuation_date {
            continue;
        }
        let action = match &event.kind {
            EventKind::CorporateAction(action) => Some(action.clone()),
            EventKind::Dividend => Some(CorporateAction::Dividend {
                ex_date: event.date,
                amount_per_share: event.cash_amount,
                source_id: event.source_id.clone(),
            }),
            _ => None,
        };
        if let Some(action) = action {
            apply_corporate_action_terms(
                &grid.contract.spec,
                &mut no_reset_strike,
                &mut no_reset_ratio,
                &action,
            );
            strikes.push(no_reset_strike);
        }
    }
    for event in &grid.contract.event_book.events {
        if let EventKind::Reset { price, .. } = event.kind {
            strikes.push(price);
        }
    }
    for rule in &grid.contract.spec.spec.resets {
        strikes.push(
            rule.reset_price
                .max(rule.lower_bound)
                .max(f64::MIN_POSITIVE),
        );
        if let Some(floor) = rule.statutory_floor {
            for x in [
                floor.audited_bps,
                floor.par_floor,
                floor.avg_20d_spot,
                floor.prev_1d_spot,
            ]
            .into_iter()
            .flatten()
            {
                if x > 0.0 {
                    strikes.push(x);
                }
            }
        }
    }
    if let Some(config) = bps {
        strikes.push(config.share_par_value);
        if config.audited_bps_per_share >= config.share_par_value {
            strikes.push(config.audited_bps_per_share);
        }
        strikes.push(grid.market.spot);
    }
    let low = strikes.iter().copied().fold(f64::INFINITY, f64::min);
    let high = strikes.iter().copied().fold(0.0, f64::max);
    let n = (grid.spots.len() / 2).clamp(17, 129);
    strikes.extend(
        (0..n).map(|i| (low.ln() + (high.ln() - low.ln()) * i as f64 / (n - 1) as f64).exp()),
    );
    strikes.sort_by(f64::total_cmp);
    strikes.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
    Axis::Strike(strikes)
}

/// Recombining spot/balance dynamic program. Calls use the resolved call quote
/// (already including accrued when clean), window, waiver and hard protection.
/// No small-balance call is invented if the contract has no issuer call terms.
/// Historical issuance is anchored at the valuation strike; subsequent debt
/// conversion adds capital once. Attrition across future strike resets needs a
/// cumulative-share state and is rejected by this balance-only grid.
pub fn price_cb_with_dilution_and_small_balance_call(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &DilutionSmallBalanceConfig,
) -> Result<DilutionSmallBalanceResult, CbError> {
    if [
        config.existing_shares,
        config.issue_notional,
        config.current_remaining_notional,
        config.small_balance_threshold,
        config.attrition_intensity,
        config.supply_impact_bps_per_pct_float,
    ]
    .iter()
    .any(|x| !x.is_finite() || *x < 0.0)
        || config.existing_shares == 0.0
        || config.issue_notional == 0.0
        || config.current_remaining_notional == 0.0
        || config.current_remaining_notional > config.issue_notional
        || !(2..=501).contains(&config.balance_buckets)
        || !(1..=5000).contains(&config.tree_steps)
    {
        return Err(invalid(
            "invalid dilution, issue balance, attrition or tree grid",
        ));
    }
    if contract.event_book.events.iter().any(|e| {
        e.date >= contract.valuation_date
            && matches!(
                e.kind,
                EventKind::Reset {
                    trigger: Some(_),
                    ..
                }
            )
    }) || contract.spec.spec.corporate_actions.iter().any(|a| {
        a.date() > contract.valuation_date && matches!(a, CorporateAction::PartialRedemption { .. })
    }) {
        return Err(CbError::UnsupportedClause("balance grid cannot also carry conditional-reset strikes or distinguish redeemed from converted issue balance".into()));
    }
    let grid = Grid::new(
        contract,
        market,
        (2 * config.tree_steps + 1).clamp(81, 501),
        Some(config.tree_steps),
    )?;
    // Balance alone identifies incremental issued shares only while the
    // split-normalized strike is constant. Future resets with attrition need
    // a separate cumulative-share state, rather than retrospectively reissuing.
    let issuance_strike = grid.points[0].strike * grid.points[0].shares_scale;
    if config.attrition_intensity > 0.0
        && grid.points.iter().any(|point| {
            (point.strike * point.shares_scale - issuance_strike).abs() > 1e-10 * issuance_strike
        })
    {
        return Err(CbError::UnsupportedClause(
            "conversion attrition across changing issuance prices requires cumulative-share state"
                .into(),
        ));
    }
    for point in &grid.points {
        finite(&[config.issue_notional
            / point.strike
            / config.existing_shares
            / point.shares_scale])?;
    }
    let mut balances: Vec<_> = (0..config.balance_buckets)
        .map(|i| config.current_remaining_notional * i as f64 / (config.balance_buckets - 1) as f64)
        .collect();
    if config.small_balance_threshold > 0.0
        && config.small_balance_threshold <= config.current_remaining_notional
    {
        // Adjacent representable balances keep interpolation on each side of
        // the strict call boundary; no convex blend across its discontinuity.
        balances.push(config.small_balance_threshold.next_down());
        balances.push(config.small_balance_threshold);
    }
    balances.sort_by(f64::total_cmp);
    balances.dedup();
    let axis = Axis::Balance(balances);
    let mut scenario = Scenario {
        axis: &axis,
        balance: Some(config),
        dilute: false,
        historical_shares_ratio: (config.issue_notional - config.current_remaining_notional)
            / contract.state.conversion_price
            / config.existing_shares,
        small_call: false,
        limits: None,
        reset: ResetMode::Contractual,
    };
    let undiluted = rollback(&grid, &scenario, 9)?.total();
    scenario.dilute = true;
    let diluted = rollback(&grid, &scenario, 9)?.total();
    scenario.small_call = true;
    let called = rollback(&grid, &scenario, 9)?.total();
    let effective_dilution_ratio = ((config.issue_notional - config.current_remaining_notional)
        / contract.state.conversion_price)
        / config.existing_shares;
    finite(&[effective_dilution_ratio])?;
    Ok(DilutionSmallBalanceResult {
        diluted_cb_price: called,
        undiluted_cb_price: undiluted,
        dilution_haircut: undiluted - diluted,
        small_balance_call_haircut: diluted - called,
        effective_dilution_ratio,
        small_balance_already_active: config.small_balance_threshold > 0.0
            && config.current_remaining_notional < config.small_balance_threshold
            && contract
                .events_on(contract.valuation_date)
                .iter()
                .any(|e| matches!(e.kind, EventKind::IssuerCall { .. })),
    })
}

/// Daily exchange-close Markov grid with exact tail masses and martingale first
/// moment. Weekend/holiday carry accrues over actual elapsed calendar time, but
/// neither trigger counters nor daily price limits are applied on closed days.
pub fn price_cb_with_daily_price_limits(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &PriceLimitCbConfig,
) -> Result<PriceLimitCbResult, CbError> {
    config.validate()?;
    let grid = Grid::new(contract, market, config.spot_nodes, None)?;
    let axis = strike_axis(&grid, None);
    let mut scenario = Scenario {
        axis: &axis,
        balance: None,
        dilute: false,
        historical_shares_ratio: 0.0,
        small_call: false,
        limits: Some(config),
        reset: ResetMode::Contractual,
    };
    let clamped = rollback(&grid, &scenario, config.quadrature_nodes)?;
    scenario.limits = None;
    let unbounded = rollback(&grid, &scenario, config.quadrature_nodes)?;
    let (up, down) = if let Some(next) = grid.points.get(1) {
        let dt = next.time;
        let r = -(market.discount_factor(dt) / market.discount_factor(0.0)).ln() / dt;
        let borrow = interval_borrow_rate(market, 0.0, dt)?;
        let step = config.one_step_transition(r, borrow, grid.sigma, dt)?;
        (step.limit_up_probability, step.limit_down_probability)
    } else {
        (0.0, 0.0)
    };
    Ok(PriceLimitCbResult {
        clamped_cb_price: clamped.total(),
        unbounded_cb_price: unbounded.total(),
        price_limit_basis: clamped.total() - unbounded.total(),
        daily_limit_up_prob: up,
        daily_limit_down_prob: down,
        expected_call_trigger_prob: clamped.hit.clamp(0.0, 1.0),
    })
}

/// Values the holder-uplift option at resolved reset dates, with persistent K
/// state and a nested set of permitted partial resets. It is not an issuer
/// minimax/approval-probability model. Missing MA20 observations use spot as a
/// proxy; supplied prospectus MA20/previous-close references are always honored.
pub fn evaluate_cb_bps_reset_trap(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &BpsResetTrapConfig,
) -> Result<BpsResetTrapResult, CbError> {
    if [
        config.audited_bps_per_share,
        config.share_par_value,
        config.bps_equity_beta,
        config.annual_impairment_drag,
        config.issuer_reset_cost_bps,
    ]
    .iter()
    .any(|x| !x.is_finite() || *x < 0.0)
        || config.share_par_value == 0.0
        || config.bps_equity_beta > 1.0
        || !(9..=1001).contains(&config.spot_nodes)
        || !(1..=5000).contains(&config.steps_per_year)
    {
        return Err(invalid(
            "invalid audited BPS, par, beta, impairment, reset cost or grid",
        ));
    }
    let horizon =
        (contract.spec.spec.maturity_date - contract.valuation_date).max(0) as f64 / 365.0;
    let steps = (horizon * config.steps_per_year as f64).ceil().max(1.0) as usize;
    let grid = Grid::new(contract, market, config.spot_nodes, Some(steps))?;
    let axis = strike_axis(&grid, Some(config));
    let mut scenario = Scenario {
        axis: &axis,
        balance: None,
        dilute: false,
        historical_shares_ratio: 0.0,
        small_call: false,
        limits: None,
        reset: ResetMode::Disabled,
    };
    let no_reset = rollback(&grid, &scenario, 9)?.total();
    scenario.reset = ResetMode::Bps(config, false);
    let unconstrained = rollback(&grid, &scenario, 9)?.total();
    scenario.reset = ResetMode::Bps(config, true);
    let constrained = rollback(&grid, &scenario, 9)?.total();
    let point = &grid.points[0];
    let mut floor = reset_floor(config, true, &grid, point, market.spot, None)?;
    let mut rules = contract
        .spec
        .spec
        .resets
        .iter()
        .filter(|rule| rule.effective_date >= contract.valuation_date);
    if let Some(rule) = rules.next() {
        floor = reset_floor(config, true, &grid, point, market.spot, Some(rule))?;
        for rule in rules {
            floor = floor.max(reset_floor(
                config,
                true,
                &grid,
                point,
                market.spot,
                Some(rule),
            )?);
        }
    }
    let put = contract
        .events_on(contract.valuation_date)
        .iter()
        .any(|e| match e.kind {
            EventKind::HolderPut { price, trigger, .. } => {
                grid.counters.active(trigger, grid.counters.seed)
                    && (constrained - price).abs() < 1e-8
            }
            _ => false,
        });
    finite(&[floor, constrained, unconstrained, no_reset])?;
    Ok(BpsResetTrapResult {
        bps_constrained_price: constrained,
        unconstrained_reset_price: unconstrained,
        no_reset_price: no_reset,
        reset_trap_value_loss: unconstrained - constrained,
        put_exercise_indicator_at_spot: put,
        effective_reset_floor: floor,
        is_currently_broken_bps: market.spot < config.audited_bps_per_share,
    })
}

/// Single-lot entitlement conventions; combined dividend entitlements are not modeled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EbDividendPassThroughMode {
    ConversionPriceAdjust,
    EscrowInCollateral,
    PassThroughToHolder,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EbPledgeLockupConfig {
    /// All quantities are per contract unit, NOT issue totals.
    pub unrestricted_pledged_shares: f64,
    pub restricted_pledged_shares: f64,
    pub restricted_unlock_date: Option<Date>,
    pub restricted_covenant_weight: f64,
    /// Non-interest-bearing cash escrow.
    pub collateral_cash: f64,
    /// Earmarked capacities: depleted by cure, never automatically replenished.
    pub sponsor_free_shares: f64,
    pub sponsor_free_cash: f64,
    pub maintenance_ratio_trigger: f64,
    pub topup_target_ratio: f64,
    pub cure_sessions: usize,
    pub liquidation_haircut: f64,
    /// Standalone sponsor intensity, in addition to market issuer intensity.
    pub sponsor_hazard_rate: f64,
    pub equity_drop_on_sponsor_default: f64,
    pub dividend_mode: EbDividendPassThroughMode,
    pub lattice_steps: usize,
}

impl Default for EbPledgeLockupConfig {
    fn default() -> Self {
        Self {
            unrestricted_pledged_shares: 13.0,
            restricted_pledged_shares: 0.0,
            restricted_unlock_date: None,
            restricted_covenant_weight: 0.5,
            collateral_cash: 0.0,
            sponsor_free_shares: 0.0,
            sponsor_free_cash: 0.0,
            maintenance_ratio_trigger: 1.1,
            topup_target_ratio: 1.3,
            cure_sessions: 3,
            liquidation_haircut: 0.1,
            sponsor_hazard_rate: 0.0,
            equity_drop_on_sponsor_default: 0.0,
            dividend_mode: EbDividendPassThroughMode::ConversionPriceAdjust,
            lattice_steps: 8,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EbPledgeLockupReport {
    pub pledge_protected_price: f64,
    pub unsecured_eb_price: f64,
    pub no_topup_eb_price: f64,
    pub collateral_protection_uplift: f64,
    pub lockup_illiquidity_discount: f64,
    /// Discounted sponsor assets transferred on the optimal surviving holder policy.
    pub expected_cure_topup_value: f64,
    /// Pricing-measure probability of covenant liquidation, excluding sponsor default.
    pub liquidation_breach_probability: f64,
    /// Expected recovery / expected secured claim at default or liquidation; zero if none.
    pub effective_recovery_rate: f64,
}

// Exact path states, bounded rather than silently merging distinct cure histories.
const MICRO_MAX_NODES: usize = 250_000;
const MICRO_MAX_STEPS: usize = 512;

#[derive(Clone, Copy)]
struct MicroPoint {
    time: f64,
    date: Option<Date>,
    session: usize,
}

struct MicroGrid<'a> {
    contract: &'a ResolvedConvertibleBond,
    market: &'a ConvertibleMarketSnapshot,
    points: Vec<MicroPoint>,
    sigma: f64,
}

impl<'a> MicroGrid<'a> {
    fn new(
        contract: &'a ResolvedConvertibleBond,
        market: &'a ConvertibleMarketSnapshot,
        end: Date,
        steps: usize,
    ) -> Result<Self, CbError> {
        market.validate()?;
        if !(1..=MICRO_MAX_STEPS).contains(&steps)
            || end < contract.valuation_date
            || market.valuation_date != contract.valuation_date
            || market.venue != contract.spec.spec.venue
            || market.currency != contract.spec.spec.currency
            || contract.state.outstanding_principal <= 0.0
            || !contract.state.outstanding_principal.is_finite()
            || !contract.state.conversion_price.is_finite()
            || contract.state.conversion_price <= 0.0
            || !contract.state.conversion_ratio.is_finite()
            || contract.state.conversion_ratio <= 0.0
        {
            return Err(invalid(
                "invalid microstructure grid, state or market identity",
            ));
        }
        if market.cross_currency.is_some()
            || market.equity_smile.is_some()
            || contract.spec.spec.make_whole.is_some()
            || contract.spec.spec.credit_support.guarantor.is_some()
            || !contract
                .spec
                .spec
                .default_terms
                .policy
                .deterministic_supported()
        {
            return Err(CbError::UnsupportedClause("microstructure reference requires flat-vol single-currency cash recovery without make-whole/guarantee".into()));
        }
        let vol = market
            .equity_surface
            .as_ref()
            .ok_or_else(|| invalid("volatility required"))?;
        let horizon = (end - contract.valuation_date) as f64 / 365.0;
        if horizon > vol.max_time || horizon < vol.min_time {
            return Err(invalid("microstructure horizon outside volatility domain"));
        }
        let mut dates = vec![contract.valuation_date, end];
        let mut date = contract.valuation_date.add_days(1);
        while date <= end {
            if contract.calendar.is_business_day(date)? {
                dates.push(date);
            }
            date = date.add_days(1);
            if dates.len() > MICRO_MAX_STEPS {
                return Err(CbError::ResourceLimit(
                    "microstructure session grid exceeds 512 steps".into(),
                ));
            }
        }
        dates.extend(
            contract
                .event_grid
                .dates
                .iter()
                .copied()
                .filter(|d| *d > contract.valuation_date && *d < end),
        );
        dates.extend(
            market
                .dividends
                .iter()
                .map(|d| d.date)
                .filter(|d| *d > contract.valuation_date && *d < end),
        );
        dates.sort();
        dates.dedup();
        let parts = steps.div_ceil(dates.len().saturating_sub(1).max(1));
        if dates.len().saturating_sub(1) * parts > MICRO_MAX_STEPS {
            return Err(CbError::ResourceLimit(
                "enriched microstructure grid exceeds 512 steps".into(),
            ));
        }
        let mut session = 0;
        let mut points = vec![MicroPoint {
            time: 0.0,
            date: Some(contract.valuation_date),
            session,
        }];
        for pair in dates.windows(2) {
            let left = (pair[0] - contract.valuation_date) as f64 / 365.0;
            let right = (pair[1] - contract.valuation_date) as f64 / 365.0;
            for part in 1..=parts {
                let is_close = part == parts;
                if is_close && contract.calendar.is_business_day(pair[1])? {
                    session += 1;
                }
                points.push(MicroPoint {
                    time: if is_close {
                        right
                    } else {
                        left + (right - left) * part as f64 / parts as f64
                    },
                    date: is_close.then_some(pair[1]),
                    session,
                });
            }
        }
        Ok(Self {
            contract,
            market,
            points,
            sigma: vol.flat_volatility,
        })
    }

    fn discount(&self, left: f64, right: f64) -> Result<f64, CbError> {
        let d = self.market.discount_factor(right) / self.market.discount_factor(left);
        if !d.is_finite() || d <= 0.0 {
            return Err(CbError::NonFiniteResult);
        }
        Ok(d)
    }

    fn cash_discount(&self, left: f64, right: f64, rate: Option<f64>) -> Result<f64, CbError> {
        let Some(rate) = rate else {
            return self.discount(left, right);
        };
        let discount = (rate * (left - right)).exp();
        if !discount.is_finite() || discount <= 0.0 {
            return Err(CbError::NonFiniteResult);
        }
        Ok(discount)
    }

    fn survival(&self, left: f64, right: f64, extra_hazard: f64) -> Result<f64, CbError> {
        // Integrate the right-pillar constant curve without survival underflow.
        let mut mass = extra_hazard * (right - left);
        if let Some(curve) = &self.market.credit_curve {
            let mut start: f64 = 0.0;
            for (&end, &h) in curve.pillar_times.iter().zip(&curve.hazard_rates) {
                mass += h * (right.min(end) - left.max(start)).max(0.0);
                start = end;
            }
            if let Some(&h) = curve.hazard_rates.last() {
                mass += h * (right - left.max(start)).max(0.0);
            }
        }
        finite(&[mass])?;
        Ok((-mass).exp())
    }

    fn borrow_integral(&self, left: f64, right: f64) -> Result<f64, CbError> {
        let mut knots = vec![left, right];
        if let Some(curve) = &self.market.borrow_curve {
            knots.extend(
                curve
                    .times
                    .iter()
                    .copied()
                    .filter(|t| *t > left && *t < right),
            );
        }
        knots.sort_by(f64::total_cmp);
        let mut total = 0.0;
        for w in knots.windows(2) {
            total += (w[1] - w[0]) * self.market.borrow_rate((w[0] + w[1]) / 2.0)?;
        }
        Ok(total)
    }

    fn branches(&self, step: usize, spot: f64) -> Result<Vec<(f64, f64)>, CbError> {
        let l = self.points[step].time;
        let r = self.points[step + 1].time;
        let forward = spot / self.discount(l, r)? * (-self.borrow_integral(l, r)?).exp();
        let jump = self.sigma * (r - l).sqrt();
        let branches = if jump == 0.0 || spot == 0.0 {
            vec![(forward, 1.0)]
        } else {
            // Positive binomial law with exact ex-dividend forward first moment.
            let up = jump.exp();
            let down = (-jump).exp();
            let p_up = 1.0 / (1.0 + up);
            vec![(forward * down, 1.0 - p_up), (forward * up, p_up)]
        };
        for &(s, p) in &branches {
            finite(&[s, p])?;
        }
        Ok(branches)
    }

    fn dividends(&self, date: Date) -> Result<Vec<f64>, CbError> {
        let contractual: Vec<f64> = self
            .contract
            .events_on(date)
            .iter()
            .filter(|e| matches!(e.kind, EventKind::Dividend))
            .map(|e| e.cash_amount)
            .collect();
        let total: f64 = contractual.iter().sum();
        let market: f64 = self
            .market
            .dividends
            .iter()
            .filter(|d| d.date == date)
            .map(|d| d.amount)
            .sum();
        finite(&[total, market])?;
        if !contractual.is_empty() && market > 0.0 && (total - market).abs() > 1e-10 {
            return Err(invalid("contract and market dividend amounts disagree"));
        }
        // Contractual actions retain their individual rounding and source order.
        Ok(if contractual.is_empty() {
            vec![market]
        } else {
            contractual
        })
    }

    fn recovery(&self) -> f64 {
        self.market
            .credit_recovery
            .unwrap_or(self.contract.spec.spec.default_terms.recovery_rate)
    }

    fn accrued(&self, time: f64, before_payment: bool) -> f64 {
        let at = |date: Date| (date - self.contract.valuation_date) as f64 / 365.0;
        self.contract
            .coupons
            .iter()
            .filter(|coupon| {
                time > at(coupon.accrual_start)
                    && (time < at(coupon.payment_date)
                        || (before_payment && time == at(coupon.payment_date)))
                    && coupon.ex_coupon_date.is_none_or(|date| time < at(date))
            })
            .map(|coupon| {
                // Resolved amounts already carry their scheduled principal scaling.
                let fraction = ((time - at(coupon.accrual_start))
                    / (at(coupon.accrual_end) - at(coupon.accrual_start)))
                .clamp(0.0, 1.0);
                coupon.amount.unwrap_or(0.0) * fraction
            })
            .sum()
    }
}

#[derive(Clone, Copy)]
struct PledgeState {
    shares: f64,
    cash: f64,
    free_shares: f64,
    free_cash: f64,
    strike: f64,
    deadline: Option<usize>,
}

#[derive(Clone, Copy, Default)]
struct PledgeValue {
    price: f64,
    transfers: f64,
    breach: f64,
    recovery: f64,
    claim: f64,
}

struct PledgeTree<'a, 'b> {
    grid: &'a MicroGrid<'b>,
    config: &'a EbPledgeLockupConfig,
    secured: bool,
    unlocked: bool,
    nodes: usize,
}

impl PledgeTree<'_, '_> {
    fn unlocked_at(&self, time: f64) -> bool {
        self.unlocked
            || self
                .config
                .restricted_unlock_date
                .is_some_and(|d| (d - self.grid.contract.valuation_date) as f64 / 365.0 <= time)
    }

    fn claim(&self, time: f64) -> f64 {
        let principal = self
            .grid
            .contract
            .outstanding_principal_after_events_at(time);
        principal + self.grid.accrued(time, false)
    }

    fn recovery(&self, state: PledgeState, time: f64, spot: f64, claim: f64) -> f64 {
        let available = if self.secured {
            // Locked shares have covenant value, but cannot be sold or delivered.
            state.cash
                + (state.shares
                    + if self.unlocked_at(time) {
                        self.config.restricted_pledged_shares
                    } else {
                        0.0
                    })
                    * spot
                    * (1.0 - self.config.liquidation_haircut)
        } else {
            0.0
        };
        claim.min(available + self.grid.recovery() * (claim - available).max(0.0))
    }

    fn value(
        &mut self,
        step: usize,
        mut spot: f64,
        mut state: PledgeState,
    ) -> Result<PledgeValue, CbError> {
        self.nodes += 1;
        if self.nodes > MICRO_MAX_NODES {
            return Err(CbError::ResourceLimit(
                "exact pledge histories exceed 250000 nodes; shorten horizon/grid".into(),
            ));
        }
        let point = self.grid.points[step];
        let contract = self.grid.contract;
        let date = point.date.unwrap_or_else(|| {
            contract
                .valuation_date
                .add_days((point.time * 365.0).floor() as i32)
        });
        let mut distribution = 0.0;
        if step > 0 && point.date.is_some() {
            for dividend in self.grid.dividends(date)?.into_iter().filter(|d| *d > 0.0) {
                match self.config.dividend_mode {
                    EbDividendPassThroughMode::ConversionPriceAdjust => {
                        let mut ratio = contract.state.conversion_ratio;
                        crate::state::try_apply_corporate_action_to_terms(
                            &contract.spec,
                            &mut state.strike,
                            &mut ratio,
                            &CorporateAction::Dividend {
                                ex_date: date,
                                amount_per_share: dividend,
                                source_id: "microstructure-dividend".into(),
                            },
                            Some(spot),
                        )
                        .map_err(|e| invalid(&e.to_string()))?;
                    }
                    EbDividendPassThroughMode::EscrowInCollateral => {
                        state.cash +=
                            dividend * (state.shares + self.config.restricted_pledged_shares)
                    }
                    EbDividendPassThroughMode::PassThroughToHolder => {
                        distribution +=
                            dividend * (state.shares + self.config.restricted_pledged_shares)
                    }
                }
                spot = (spot - dividend).max(0.0);
            }
        }
        let event_cash = if point.date.is_some() {
            contract
                .events_on(date)
                .iter()
                .filter(|e| {
                    matches!(e.kind, EventKind::Coupon)
                        || (matches!(e.kind, EventKind::Redemption)
                            && contract
                                .state
                                .principal_schedule
                                .iter()
                                .any(|(d, _)| *d == date))
                })
                .map(|e| e.cash_amount)
                .sum::<f64>()
        } else {
            0.0
        };
        let claim = self.claim(point.time);
        finite(&[
            spot,
            state.strike,
            state.cash,
            claim,
            spot * (state.shares + self.config.restricted_pledged_shares),
            distribution,
            event_cash,
            self.config.maintenance_ratio_trigger * claim,
            self.config.topup_target_ratio * claim,
        ])?;
        let mut transfer = 0.0;
        if point.date.is_some() && contract.calendar.is_business_day(date)? {
            let weight = if self.unlocked_at(point.time) {
                1.0
            } else {
                self.config.restricted_covenant_weight
            };
            let mut collateral =
                state.cash + spot * (state.shares + weight * self.config.restricted_pledged_shares);
            if collateral + 1e-12 * claim < self.config.maintenance_ratio_trigger * claim
                && state.deadline.is_none()
            {
                state.deadline = Some(point.session + self.config.cure_sessions);
            }
            if state.deadline.is_some() {
                let need = (self.config.topup_target_ratio * claim - collateral).max(0.0);
                let cash = need.min(state.free_cash);
                state.cash += cash;
                state.free_cash -= cash;
                let shares = if spot > 0.0 {
                    ((need - cash) / spot).min(state.free_shares)
                } else {
                    0.0
                };
                state.shares += shares;
                state.free_shares -= shares;
                transfer = cash + shares * spot;
                collateral += transfer;
                if collateral + 1e-12 >= self.config.topup_target_ratio * claim {
                    state.deadline = None;
                }
                if state
                    .deadline
                    .is_some_and(|deadline| point.session >= deadline)
                {
                    if collateral + 1e-12 * claim < self.config.maintenance_ratio_trigger * claim {
                        // Liquidation enforces the contractual recovery claim;
                        // maintenance and cure above retain principal + accrued.
                        let default_claim = contract
                            .outstanding_principal_after_events_at(point.time)
                            + if contract.spec.spec.default_terms.accrued_coupon {
                                self.grid.accrued(point.time, false)
                            } else {
                                0.0
                            };
                        let recovery = self.recovery(state, point.time, spot, default_claim);
                        return Ok(PledgeValue {
                            price: recovery + distribution + event_cash,
                            transfers: transfer,
                            breach: 1.0,
                            recovery,
                            claim: default_claim,
                        });
                    }
                    state.deadline = None;
                }
            }
        }
        let mut hold = PledgeValue::default();
        if step + 1 == self.grid.points.len() {
            hold.price = contract
                .events_on(date)
                .iter()
                .filter(|e| matches!(e.kind, EventKind::Redemption) && e.source_id == "redemption")
                .map(|e| e.cash_amount)
                .sum();
        } else {
            let next = self.grid.points[step + 1];
            let discount = self.grid.discount(point.time, next.time)?;
            let survival =
                self.grid
                    .survival(point.time, next.time, self.config.sponsor_hazard_rate)?;
            let default_claim = contract.outstanding_principal_after_events_at(point.time)
                + if contract.spec.spec.default_terms.accrued_coupon {
                    self.grid.accrued(next.time, true)
                } else {
                    0.0
                };
            finite(&[default_claim])?;
            // Compensate the discrete step-end default jump: the survival/default
            // stock mixture, not just the survivor stock, has the quoted forward.
            let stock_mass =
                survival + (1.0 - survival) * (1.0 - self.config.equity_drop_on_sponsor_default);
            for (s, p) in self.grid.branches(step, spot / stock_mass)? {
                let child = self.value(step + 1, s, state)?;
                // Default precedes right-end amortization/dividend cash. Stock survives sponsor default.
                let recovery = self.recovery(
                    state,
                    next.time,
                    s * (1.0 - self.config.equity_drop_on_sponsor_default),
                    default_claim,
                );
                hold.price += p * discount * (survival * child.price + (1.0 - survival) * recovery);
                hold.transfers += p * discount * survival * child.transfers;
                hold.breach += p * survival * child.breach;
                hold.recovery += p * (survival * child.recovery + (1.0 - survival) * recovery);
                hold.claim += p * (survival * child.claim + (1.0 - survival) * default_claim);
            }
        }
        if point.date.is_some() {
            let ratio = contract.state.conversion_ratio * contract.state.conversion_price
                / state.strike
                * contract.outstanding_principal_after_events_at(point.time)
                / contract.state.outstanding_principal;
            finite(&[ratio])?;
            let deliverable = state.shares
                + if self.unlocked_at(point.time) {
                    self.config.restricted_pledged_shares
                } else {
                    0.0
                };
            let accrued = if contract.spec.spec.conversion.accrued_interest
                || contract
                    .spec
                    .spec
                    .conversion_settlement
                    .accrued_interest_on_conversion
            {
                claim - contract.outstanding_principal_after_events_at(point.time)
            } else {
                0.0
            };
            if contract.calendar.is_business_day(date)?
                && contract.conversion_is_available(date)
                && deliverable + 1e-12 >= ratio
                && ratio * spot + accrued > hold.price
            {
                hold = PledgeValue {
                    price: ratio * spot + accrued,
                    ..Default::default()
                };
            }
        }
        hold.price += distribution + event_cash;
        hold.transfers += transfer;
        finite(&[hold.price, hold.transfers, hold.recovery, hold.claim])?;
        Ok(hold)
    }
}

/// Bounded exact-path single-lot reference: spot maintenance at exchange closes,
/// mandatory cash-first cure, immediate fire sale at an uncured deadline. Locked
/// stock is excluded from sale recovery until unlock. Market credit intensity is
/// sponsor credit, not underlying-company default; the supplied standalone
/// sponsor intensity is additive. The unsecured baseline switches off ONLY
/// waterfall security (not covenants, cure or share-delivery constraints); the
/// no-top-up baseline sets sponsor capacities to zero. The unlock comparison
/// makes the single restricted lot immediately deliverable and liquidatable.
/// No legacy secured-recovery uplift is used. General rolling covenants and
/// strategic sponsor abandonment require additional state and are unsupported.
pub fn price_eb_with_pledge_and_lockup(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &EbPledgeLockupConfig,
) -> Result<EbPledgeLockupReport, CbError> {
    if [
        config.unrestricted_pledged_shares,
        config.restricted_pledged_shares,
        config.collateral_cash,
        config.sponsor_free_shares,
        config.sponsor_free_cash,
        config.sponsor_hazard_rate,
        config.maintenance_ratio_trigger,
        config.topup_target_ratio,
    ]
    .iter()
    .any(|x| !x.is_finite() || *x < 0.0)
        || [
            config.restricted_covenant_weight,
            config.liquidation_haircut,
            config.equity_drop_on_sponsor_default,
        ]
        .iter()
        .any(|x| !x.is_finite() || !(0.0..=1.0).contains(x))
        || config.maintenance_ratio_trigger < 1.0
        || config.topup_target_ratio < config.maintenance_ratio_trigger
        || config.cure_sessions > MICRO_MAX_STEPS
    {
        return Err(invalid(
            "invalid pledge capacities, ratios, haircut or cure sessions",
        ));
    }
    if contract.spec.spec.instrument_class != InstrumentClass::Exchangeable
        || !contract.spec.spec.issuer_calls.is_empty()
        || !contract.spec.spec.holder_puts.is_empty()
        || !contract.spec.spec.resets.is_empty()
        || contract.spec.spec.default_terms.default_date.is_some()
        || contract
            .spec
            .spec
            .conversion
            .mandatory_conversion_date
            .is_some()
        || contract.spec.spec.conversion_settlement.settlement_lag_days != 0
        || contract.spec.spec.conversion.settlement_lag_days != 0
        || contract.event_book.events.iter().any(|e| {
            e.date > contract.valuation_date
                && matches!(
                    e.kind,
                    EventKind::CorporateAction(_) | EventKind::Reset { .. }
                )
        })
    {
        return Err(CbError::UnsupportedClause("pledge reference supports EB voluntary exchange, dividends and amortization, without calls/puts/resets/dated default or delayed conversion".into()));
    }
    let end = contract.calendar.adjust(
        contract.spec.spec.maturity_date,
        BusinessDayConvention::Following,
    )?;
    if contract.event_book.events.iter().any(|e| e.date > end)
        || contract
            .state
            .principal_schedule
            .iter()
            .any(|(date, _)| *date >= end)
    {
        return Err(CbError::UnsupportedClause("pledge reference excludes post-maturity receivables and amortization at final redemption".into()));
    }
    let grid = MicroGrid::new(contract, market, end, config.lattice_steps)?;
    let run = |secured, topup, unlocked| {
        let state = PledgeState {
            shares: config.unrestricted_pledged_shares,
            cash: config.collateral_cash,
            free_shares: if topup {
                config.sponsor_free_shares
            } else {
                0.0
            },
            free_cash: if topup { config.sponsor_free_cash } else { 0.0 },
            strike: contract.state.conversion_price,
            deadline: None,
        };
        PledgeTree {
            grid: &grid,
            config,
            secured,
            unlocked,
            nodes: 0,
        }
        .value(0, market.spot, state)
    };
    let protected = run(true, true, false)?;
    let unsecured = run(false, true, false)?;
    let no_topup = run(true, false, false)?;
    let unlocked = run(true, true, true)?;
    let report = EbPledgeLockupReport {
        pledge_protected_price: protected.price,
        unsecured_eb_price: unsecured.price,
        no_topup_eb_price: no_topup.price,
        collateral_protection_uplift: protected.price - unsecured.price,
        lockup_illiquidity_discount: unlocked.price - protected.price,
        expected_cure_topup_value: protected.transfers,
        liquidation_breach_probability: protected.breach,
        effective_recovery_rate: if protected.claim > 0.0 {
            protected.recovery / protected.claim
        } else {
            0.0
        },
    };
    finite(&[
        report.pledge_protected_price,
        report.unsecured_eb_price,
        report.no_topup_eb_price,
        report.collateral_protection_uplift,
        report.lockup_illiquidity_discount,
        report.expected_cure_topup_value,
        report.liquidation_breach_probability,
        report.effective_recovery_rate,
    ])?;
    Ok(report)
}

#[derive(Clone, Debug, PartialEq)]
pub struct RedemptionNoticeWindowConfig {
    pub notice_trade_sessions: usize,
    pub notice_conversion_sessions: usize,
    /// Exchange sessions AFTER last conversion until the cash payment.
    pub payment_settlement_sessions: usize,
    pub already_announced: bool,
    /// Per-unit cash quote, excluding separately paid coupons through last conversion.
    pub redemption_cash_override: Option<f64>,
    /// Explicit delivery scenario, replacing the contract's ordinary conversion lag.
    pub t1_delivery_lag_sessions: usize,
    /// Exogenous execution-price reduction; not an endogenous issuance equilibrium.
    pub conversion_supply_impact_bps: f64,
    pub lattice_steps_per_session: usize,
}

impl Default for RedemptionNoticeWindowConfig {
    fn default() -> Self {
        Self {
            notice_trade_sessions: 5,
            notice_conversion_sessions: 7,
            payment_settlement_sessions: 2,
            already_announced: true,
            redemption_cash_override: None,
            t1_delivery_lag_sessions: 1,
            conversion_supply_impact_bps: 0.0,
            lattice_steps_per_session: 1,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RedemptionNoticeWindowReport {
    pub irrevocable_notice_price: f64,
    /// European risk-free cash-plus-BS-call proxy; excludes coupons/term changes.
    pub bs_notice_proxy_price: f64,
    pub notice_path_dependency_gap: f64,
    /// Lagged minus immediate-delivery price, before supply impact (signed).
    pub t1_delivery_execution_value: f64,
    pub supply_impact_haircut: f64,
    /// Unconditional Q election probability; default can make the sum below one.
    pub forced_conversion_probability: f64,
    pub redemption_cash_probability: f64,
}

#[derive(Clone, Copy, Default)]
struct NoticeValue {
    price: f64,
    conversion: f64,
    cash: f64,
}

struct NoticeTree<'a, 'b> {
    grid: &'a MicroGrid<'b>,
    last_conversion: Date,
    cash: f64,
    lag: usize,
    impact: f64,
    cash_rate: Option<f64>,
    nodes: usize,
}

impl NoticeTree<'_, '_> {
    fn delivery(&self, date: Date, time: f64, parity: f64) -> Result<f64, CbError> {
        let delivery = self
            .grid
            .contract
            .calendar
            .advance_business_days(date, self.lag as u32)?;
        let t = (delivery - self.grid.contract.valuation_date) as f64 / 365.0;
        let survival = self.grid.survival(time, t, 0.0)?;
        // A pending stock receivable is retained through delivery. Default pays
        // unsecured recovery of that receivable at delivery (independent credit).
        Ok(parity
            * (-self.grid.borrow_integral(time, t)?).exp()
            * (self.grid.cash_discount(time, t, self.cash_rate)? / self.grid.discount(time, t)?)
            * (survival + self.grid.recovery() * (1.0 - survival))
            * (1.0 - self.impact))
    }

    fn value(
        &mut self,
        step: usize,
        mut spot: f64,
        mut strike: f64,
    ) -> Result<NoticeValue, CbError> {
        self.nodes += 1;
        if self.nodes > MICRO_MAX_NODES {
            return Err(CbError::ResourceLimit(
                "exact notice histories exceed 250000 nodes; shorten horizon/grid".into(),
            ));
        }
        let point = self.grid.points[step];
        let contract = self.grid.contract;
        if step > 0
            && let Some(date) = point.date
        {
            for dividend in self.grid.dividends(date)?.into_iter().filter(|d| *d > 0.0) {
                let mut ratio = contract.state.conversion_ratio;
                crate::state::try_apply_corporate_action_to_terms(
                    &contract.spec,
                    &mut strike,
                    &mut ratio,
                    &CorporateAction::Dividend {
                        ex_date: date,
                        amount_per_share: dividend,
                        source_id: "microstructure-dividend".into(),
                    },
                    Some(spot),
                )
                .map_err(|e| invalid(&e.to_string()))?;
                spot = (spot - dividend).max(0.0);
            }
            for event in contract.events_on(date) {
                if let EventKind::Reset { price, .. } = event.kind {
                    strike = strike.min(price);
                }
            }
        }
        let mut hold = NoticeValue::default();
        if step + 1 == self.grid.points.len() {
            hold.price = self.cash;
            hold.cash = 1.0;
        } else {
            let next = self.grid.points[step + 1];
            let discount = self
                .grid
                .cash_discount(point.time, next.time, self.cash_rate)?;
            let survival = self.grid.survival(point.time, next.time, 0.0)?;
            for (s, p) in self.grid.branches(step, spot)? {
                let child = self.value(step + 1, s, strike)?;
                hold.price += p
                    * discount
                    * (survival * child.price
                        + (1.0 - survival) * self.grid.recovery() * self.cash);
                hold.conversion += p * survival * child.conversion;
                hold.cash += p * survival * child.cash;
            }
        }
        if let Some(date) = point.date {
            // Last trade is NOT an exercise cutoff: OTC liquidity is not a holder payoff.
            if date <= self.last_conversion
                && contract.calendar.is_business_day(date)?
                && contract.conversion_is_available(date)
            {
                let parity = contract.state.conversion_ratio
                    * (contract.state.conversion_price / strike)
                    * spot;
                let accrued = if contract.spec.spec.conversion.accrued_interest
                    || contract
                        .spec
                        .spec
                        .conversion_settlement
                        .accrued_interest_on_conversion
                {
                    self.grid.accrued(point.time, false)
                } else {
                    0.0
                };
                let converted = self.delivery(date, point.time, parity)? + accrued;
                if converted > hold.price {
                    hold = NoticeValue {
                        price: converted,
                        conversion: 1.0,
                        cash: 0.0,
                    };
                }
            }
            let priority = &contract.event_book.conflict_policy.priority;
            let put_over_call = priority
                .iter()
                .position(|p| *p == ExerciseConflictPriority::HolderPut)
                < priority
                    .iter()
                    .position(|p| *p == ExerciseConflictPriority::IssuerCall);
            if date <= self.last_conversion && put_over_call {
                for event in contract.events_on(date) {
                    if let EventKind::HolderPut { price, .. } = event.kind
                        && price > hold.price
                    {
                        hold = NoticeValue {
                            price,
                            cash: 1.0,
                            conversion: 0.0,
                        };
                    }
                }
            }
            if date <= self.last_conversion {
                hold.price += contract
                    .events_on(date)
                    .iter()
                    .filter(|e| matches!(e.kind, EventKind::Coupon))
                    .map(|e| e.cash_amount)
                    .sum::<f64>();
            }
        }
        finite(&[hold.price, hold.conversion, hold.cash])?;
        Ok(hold)
    }
}

/// Value a committed announcement, or an eligible board announcement TODAY.
/// The latter is a notice-branch value, not an optimized pre-announcement game.
/// Once entered, the call cannot be revoked by subsequent failed trigger closes.
/// Exchange-session cutoffs are inclusive; default cash is paid at step end.
/// Pending conversion shares survive CB termination until their delivery date.
/// The bounded reference rejects conditional resets/puts and overlapping pending
/// settlements rather than replacing their ordered histories with spot barriers.
pub fn evaluate_cb_redemption_notice_window(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &RedemptionNoticeWindowConfig,
) -> Result<RedemptionNoticeWindowReport, CbError> {
    notice_window_with_cash_rate(contract, market, config, None)
}

// Same stock/default law, but cash discounted at the execution account rate.
// This lets the tail analyzer compare all action cashflows on one funded basis.
pub(crate) fn notice_window_with_cash_rate(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &RedemptionNoticeWindowConfig,
    cash_rate: Option<f64>,
) -> Result<RedemptionNoticeWindowReport, CbError> {
    if cash_rate.is_some_and(|rate| !rate.is_finite()) {
        return Err(CbError::NonFiniteResult);
    }
    let sessions = config
        .notice_conversion_sessions
        .checked_add(config.payment_settlement_sessions)
        .ok_or_else(|| invalid("notice session overflow"))?;
    if config.notice_trade_sessions > config.notice_conversion_sessions
        || sessions > MICRO_MAX_STEPS
        || config.t1_delivery_lag_sessions > MICRO_MAX_STEPS
        || !(1..=32).contains(&config.lattice_steps_per_session)
        || !config.conversion_supply_impact_bps.is_finite()
        || !(0.0..=10000.0).contains(&config.conversion_supply_impact_bps)
        || config
            .redemption_cash_override
            .is_some_and(|x| !x.is_finite() || x <= 0.0)
    {
        return Err(invalid(
            "invalid notice cutoffs, delivery, impact or cash quote",
        ));
    }
    let eligible = contract
        .events_on(contract.valuation_date)
        .iter()
        .find_map(|e| match e.kind {
            EventKind::IssuerCall { price, trigger, .. }
                if trigger.is_none() || contract.state.soft_call_active =>
            {
                Some(price)
            }
            _ => None,
        });
    if !config.already_announced && eligible.is_none() {
        return Err(CbError::UnsupportedClause("no eligible initial board announcement; use the governance game for pre-announcement decisions".into()));
    }
    let cash = config.redemption_cash_override.or(eligible)
        .ok_or_else(|| invalid("an announced notice requires an explicit cash quote when no current call quote exists"))?;
    let last_conversion = contract.calendar.advance_business_days(
        contract.valuation_date,
        config.notice_conversion_sessions as u32,
    )?;
    let end = contract
        .calendar
        .advance_business_days(last_conversion, config.payment_settlement_sessions as u32)?;
    if end > contract.spec.spec.maturity_date {
        return Err(invalid(
            "notice payment extends beyond contractual maturity",
        ));
    }
    if !matches!(
        contract.spec.spec.instrument_class,
        InstrumentClass::PublicOffering
            | InstrumentClass::PrivatePlacement
            | InstrumentClass::Exchangeable
    ) || contract.spec.spec.credit_support.secured
        || contract.spec.spec.default_terms.default_date.is_some()
        || contract
            .spec
            .spec
            .conversion
            .mandatory_conversion_date
            .is_some()
        || contract
            .spec
            .spec
            .holder_puts
            .iter()
            .any(|p| p.trigger.is_some() || p.notice_days > 0)
        || contract.event_book.events.iter().any(|e| {
            e.date > contract.valuation_date
                && e.date <= end
                && matches!(
                    e.kind,
                    EventKind::CorporateAction(_)
                        | EventKind::Redemption
                        | EventKind::Reset {
                            trigger: Some(_),
                            ..
                        }
                )
        })
    {
        return Err(CbError::UnsupportedClause("notice reference requires ordinary CB/EB cash recovery without security, amortization, capital actions, maturity collision, dated default or conditional/pending puts/resets".into()));
    }
    let steps = sessions
        .max(1)
        .checked_mul(config.lattice_steps_per_session)
        .ok_or_else(|| invalid("notice grid overflow"))?;
    let grid = MicroGrid::new(contract, market, end, steps)?;
    // Reject dividend entitlement changes during pending share delivery: these
    // require a separately specified share/receivable record-date convention.
    let latest_delivery = contract
        .calendar
        .advance_business_days(last_conversion, config.t1_delivery_lag_sessions as u32)?;
    if config.t1_delivery_lag_sessions > 0
        && (market
            .dividends
            .iter()
            .any(|d| d.date > contract.valuation_date && d.date <= latest_delivery)
            || contract.event_book.events.iter().any(|e| {
                e.date > contract.valuation_date
                    && e.date <= latest_delivery
                    && matches!(e.kind, EventKind::Dividend | EventKind::CorporateAction(_))
            }))
    {
        return Err(CbError::UnsupportedClause(
            "dividends during possible pending share delivery need an entitlement convention"
                .into(),
        ));
    }
    let root_strike = contract.events_on(contract.valuation_date).iter().fold(
        contract.state.conversion_price,
        |strike, event| match event.kind {
            EventKind::Reset {
                price,
                trigger: None,
                ..
            } => strike.min(price),
            _ => strike,
        },
    );
    let run = |lag, impact| {
        NoticeTree {
            grid: &grid,
            last_conversion,
            cash,
            lag,
            impact,
            cash_rate,
            nodes: 0,
        }
        .value(0, market.spot, root_strike)
    };
    let immediate = run(0, 0.0)?;
    let lagged = run(config.t1_delivery_lag_sessions, 0.0)?;
    let impacted = run(
        config.t1_delivery_lag_sessions,
        config.conversion_supply_impact_bps / 10000.0,
    )?;
    let t = (last_conversion - contract.valuation_date) as f64 / 365.0;
    let payment = (end - contract.valuation_date) as f64 / 365.0;
    let bond = cash * grid.cash_discount(0.0, payment, cash_rate)?;
    let prepaid = contract.state.conversion_ratio
        * (contract.state.conversion_price / root_strike)
        * market.spot
        * (-grid.borrow_integral(0.0, t)?).exp()
        * (grid.cash_discount(0.0, t, cash_rate)? / grid.discount(0.0, t)?);
    let sd = grid.sigma * t.sqrt();
    let option = if sd == 0.0 {
        (prepaid - bond).max(0.0)
    } else {
        let d1 = (prepaid / bond).ln() / sd + sd / 2.0;
        prepaid * norm_cdf(d1) - bond * norm_cdf(d1 - sd)
    };
    let proxy = bond + option;
    finite(&[bond, prepaid, proxy])?;
    Ok(RedemptionNoticeWindowReport {
        irrevocable_notice_price: impacted.price,
        bs_notice_proxy_price: proxy,
        notice_path_dependency_gap: impacted.price - proxy,
        t1_delivery_execution_value: lagged.price - immediate.price,
        supply_impact_haircut: lagged.price - impacted.price,
        forced_conversion_probability: impacted.conversion,
        redemption_cash_probability: impacted.cash,
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct EbTrancheTerms {
    pub id: String,
    pub units: u64,
    pub principal_minor_units: u128,
    pub exchange_price_minor_units: u64,
    pub conversion_start: Date,
    pub conversion_end: Date,
    pub maturity_date: Date,
    pub delivery_lag_sessions: u32,
    pub waterfall_rank: u16,
}

/// Restriction, judicial freeze and covenant weighting are independent predicates.
#[derive(Clone, Debug, PartialEq)]
pub struct EbShareLot {
    pub id: String,
    pub pledged_shares: u64,
    pub reserved_shares: u64,
    pub unlock_date: Option<Date>,
    pub judicially_frozen: bool,
    pub freeze_release_date: Option<Date>,
    pub covenant_weight: f64,
}

impl EbShareLot {
    pub fn deliverable_on(&self, date: Date) -> bool {
        !self.judicially_frozen && self.unlock_date.is_none_or(|d| date >= d)
    }
    pub fn saleable_on(&self, date: Date) -> bool {
        self.deliverable_on(date)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum EbAllocationRule {
    TranchePriority(Vec<usize>),
    ProRata {
        remainder_priority: Vec<usize>,
    },
    /// Sequence-ordered accepted counts; same-account/tranche aggregation, then
    /// stable tranche-ID/lot-ID reservations (the legacy allocation contract).
    SubmissionFifo,
    /// Same-account aggregation is retained, but incremental share entitlements
    /// reserve lots in submission sequence, including interleaved accounts.
    SubmissionSequenceReservations,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EbExchangeSubmission {
    pub date: Date,
    pub sequence: u64,
    pub tranche: usize,
    pub units: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EbPendingDelivery {
    pub tranche: usize,
    pub units: u64,
    pub lot_shares: Vec<(usize, u64)>,
    pub delivery_date: Date,
    pub residual_minor_units: u128,
    pub residual_payment_date: Date,
    pub shares_delivered: bool,
    pub residual_paid: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum EbLegalEvent {
    Freeze { date: Date, lot: usize },
    ReleaseFreeze { date: Date, lot: usize },
    Unlock { date: Date, lot: usize },
    SuspendExchange { first: Date, last: Date },
    StartLiquidation { date: Date },
}

#[derive(Clone, Debug, PartialEq)]
pub struct EbPledgePoolState {
    pub lots: Vec<EbShareLot>,
    pub active_units: Vec<u64>,
    pub collateral_cash_minor_units: u128,
    pub sponsor_free_shares: u64,
    pub sponsor_free_cash_minor_units: u128,
    pub cure_deadline: Option<Date>,
    pub pending_deliveries: Vec<EbPendingDelivery>,
    pub liquidation_started: bool,
    pub underlying_defaulted: bool,
    /// Remaining active-debt claims after liquidation starts. The compatibility
    /// API protects pending property; the atomic game restores provisional debt.
    pub liquidation_claims_minor_units: Vec<u128>,
    /// Each session is transactional and may be advanced only once.
    pub last_session: Option<Date>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EbPoolSession {
    pub date: Date,
    /// Ex-distribution stock mark, supplied by the common scenario law.
    pub stock_price: f64,
    pub max_sale_shares: u64,
    pub liquidation_haircut: f64,
    pub impact_per_float: f64,
    pub free_float_shares: u64,
    pub dividend_minor_units_per_share: u128,
    /// External issuer cash, not another estimate of collateral recovery.
    pub unsecured_cash_minor_units: u128,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EbPoolTransition {
    pub state: EbPledgePoolState,
    pub cash_paid_by_tranche: Vec<f64>,
    /// Exact settlement ledger; float values above are reporting only.
    pub cash_paid_minor_units_by_tranche: Vec<u128>,
    pub shares_delivered_by_tranche: Vec<u64>,
    pub newly_reserved_shares_by_tranche: Vec<u64>,
    pub rejected_units_by_tranche: Vec<u64>,
    pub sponsor_cash_topup: f64,
    pub sponsor_share_topup: u64,
    pub sold_shares: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EbPledgePoolConfig {
    pub tranches: Vec<EbTrancheTerms>,
    pub initial: EbPledgePoolState,
    pub legal_events: Vec<EbLegalEvent>,
    pub allocation: EbAllocationRule,
    pub maintenance_ratio: f64,
    pub liquidation_ratio: f64,
    pub topup_target_ratio: f64,
    pub cure_sessions: u32,
    pub topup_lot: usize,
    /// Reserved shares remain protected delivery property in liquidation.
    /// Their residual cash claim has this explicit waterfall rank.
    pub pending_exchange_rank: u16,
    pub include_reserved_in_coverage: bool,
    pub pass_reserved_dividends_to_holders: bool,
    pub max_joint_states: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EbPoolScenarioNode {
    pub session: EbPoolSession,
    pub submissions: Vec<EbExchangeSubmission>,
    pub issuer_default: bool,
    pub underlying_default: bool,
    pub successors: Vec<(usize, f64)>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EbPledgePoolReport {
    pub price_per_unit_by_tranche: Vec<f64>,
    pub total_active_and_pending_value: f64,
    pub expected_sponsor_topup_value: f64,
    pub exchange_shortfall_probability: f64,
    /// PV of share deliveries delayed beyond their scheduled delivery date.
    pub delayed_frozen_recovery_value: f64,
    pub joint_state_count: usize,
}

fn eb_add(a: u128, b: u128) -> Result<u128, CbPricingError> {
    a.checked_add(b)
        .ok_or_else(|| invalid("EB monetary overflow"))
}
fn eb_mul(a: u128, b: u128) -> Result<u128, CbPricingError> {
    a.checked_mul(b)
        .ok_or_else(|| invalid("EB monetary product overflow"))
}
fn eb_entitlement(terms: &EbTrancheTerms, units: u64) -> Result<(u64, u128), CbPricingError> {
    let amount = eb_mul(u128::from(units), terms.principal_minor_units)?;
    let strike = u128::from(terms.exchange_price_minor_units);
    if strike == 0 {
        return Err(invalid("zero EB exchange price"));
    }
    Ok((
        u64::try_from(amount / strike).map_err(|_| invalid("EB share entitlement overflow"))?,
        amount % strike,
    ))
}
fn eb_validate(
    config: &EbPledgePoolConfig,
    state: &EbPledgePoolState,
) -> Result<(), CbPricingError> {
    eb_validate_frozen(config, state, &[])
}
fn eb_validate_frozen(
    config: &EbPledgePoolConfig,
    state: &EbPledgePoolState,
    frozen: &[EbFrozenExchangeEntitlement],
) -> Result<(), CbPricingError> {
    let n = config.tranches.len();
    if n == 0
        || n > 256
        || state.lots.is_empty()
        || state.lots.len() > 4096
        || state.active_units.len() != n
        || state.liquidation_claims_minor_units.len() != n
        || config.topup_lot >= state.lots.len()
        || config.max_joint_states == 0
        || state.pending_deliveries.len() > config.max_joint_states.min(100_000)
    {
        return Err(invalid("invalid EB pool dimensions"));
    }
    finite(&[
        config.maintenance_ratio,
        config.liquidation_ratio,
        config.topup_target_ratio,
    ])?;
    if config.liquidation_ratio < 0.0
        || config.maintenance_ratio <= 0.0
        || config.liquidation_ratio > config.maintenance_ratio
        || config.topup_target_ratio < config.maintenance_ratio
    {
        return Err(invalid("issue-supplied EB covenant ratios are not ordered"));
    }
    let mut ids = std::collections::BTreeSet::new();
    for (i, t) in config.tranches.iter().enumerate() {
        if t.id.is_empty()
            || !ids.insert(&t.id)
            || t.units == 0
            || state.active_units[i] > t.units
            || t.principal_minor_units == 0
            || t.exchange_price_minor_units == 0
            || t.conversion_start > t.conversion_end
            || t.conversion_end > t.maturity_date
        {
            return Err(invalid("invalid EB tranche terms"));
        }
        let original = eb_mul(u128::from(t.units), t.principal_minor_units)?;
        if state.liquidation_claims_minor_units[i] > original
            || (!state.liquidation_started && state.liquidation_claims_minor_units[i] > 0)
            || (state.active_units[i] > 0 && state.liquidation_claims_minor_units[i] > 0)
        {
            return Err(invalid("duplicate active/liquidation EB claims"));
        }
    }
    ids.clear();
    for lot in &state.lots {
        if lot.id.is_empty()
            || !ids.insert(&lot.id)
            || lot.reserved_shares > lot.pledged_shares
            || !lot.covenant_weight.is_finite()
            || !(0.0..=1.0).contains(&lot.covenant_weight)
        {
            return Err(invalid("invalid EB lot/reservation"));
        }
    }
    let mut reserved = vec![0u64; state.lots.len()];
    let mut claim_units = state.active_units.clone();
    for claim in &state.pending_deliveries {
        if claim.tranche >= n || claim.units == 0 {
            return Err(invalid("invalid pending exchange claim"));
        }
        claim_units[claim.tranche] = claim_units[claim.tranche]
            .checked_add(claim.units)
            .ok_or_else(|| invalid("pending unit overflow"))?;
        if claim_units[claim.tranche] > config.tranches[claim.tranche].units {
            return Err(invalid("duplicated active/pending tranche units"));
        }
        let mut lots = std::collections::BTreeSet::new();
        for &(lot, shares) in &claim.lot_shares {
            if lot >= reserved.len() || !lots.insert(lot) {
                return Err(invalid("invalid pending lot index"));
            }
            if !claim.shares_delivered {
                reserved[lot] = reserved[lot]
                    .checked_add(shares)
                    .ok_or_else(|| invalid("reserved shares overflow"))?;
            }
        }
        let (entitled, original_residual) =
            if let Some(f) = frozen.iter().find(|f| f.matches(claim)) {
                let mut t = config.tranches[claim.tranche].clone();
                t.exchange_price_minor_units = f.exchange_price_minor_units;
                let pair = eb_entitlement(&t, claim.units)?;
                if pair != (f.original_shares, f.original_residual_minor_units) {
                    return Err(invalid("fabricated frozen EB entitlement"));
                }
                pair
            } else {
                eb_entitlement(&config.tranches[claim.tranche], claim.units)?
            };
        if claim.residual_minor_units > original_residual
            || claim.residual_paid != (claim.residual_minor_units == 0)
        {
            return Err(invalid("invalid remaining EB residual/paid flag"));
        }
        if claim
            .lot_shares
            .iter()
            .try_fold(0u64, |a, (_, q)| a.checked_add(*q))
            != Some(entitled)
        {
            return Err(invalid(
                "pending exchange reservation differs from entitlement",
            ));
        }
    }
    for (i, t) in config.tranches.iter().enumerate() {
        let accounted = eb_add(
            eb_mul(u128::from(claim_units[i]), t.principal_minor_units)?,
            state.liquidation_claims_minor_units[i],
        )?;
        if accounted > eb_mul(u128::from(t.units), t.principal_minor_units)? {
            return Err(invalid(
                "active/pending/liquidation EB balances exceed original issue",
            ));
        }
    }
    if reserved
        .iter()
        .zip(&state.lots)
        .any(|(r, l)| *r != l.reserved_shares)
    {
        return Err(invalid("pending/live reservation mismatch"));
    }
    if let EbAllocationRule::TranchePriority(order)
    | EbAllocationRule::ProRata {
        remainder_priority: order,
    } = &config.allocation
    {
        let unique = order
            .iter()
            .copied()
            .collect::<std::collections::BTreeSet<_>>();
        if order.len() != n || unique.len() != n || order.iter().any(|i| *i >= n) {
            return Err(invalid("allocation priority must name each tranche once"));
        }
    }
    for event in &config.legal_events {
        match event {
            EbLegalEvent::Freeze { lot, .. }
            | EbLegalEvent::ReleaseFreeze { lot, .. }
            | EbLegalEvent::Unlock { lot, .. }
                if *lot >= state.lots.len() =>
            {
                return Err(invalid("legal event lot index"));
            }
            EbLegalEvent::SuspendExchange { first, last } if last < first => {
                return Err(invalid("suspension chronology"));
            }
            _ => {}
        }
    }
    Ok(())
}

fn eb_coverage(
    config: &EbPledgePoolConfig,
    state: &EbPledgePoolState,
    spot: f64,
    frozen: &[EbFrozenExchangeEntitlement],
    provisional: &[EbFrozenExchangeEntitlement],
) -> Result<(f64, f64), CbPricingError> {
    let mut liability = 0u128;
    for (i, t) in config.tranches.iter().enumerate() {
        liability = eb_add(
            liability,
            eb_mul(u128::from(state.active_units[i]), t.principal_minor_units)?,
        )?;
        liability = eb_add(liability, state.liquidation_claims_minor_units[i])?;
    }
    for p in &state.pending_deliveries {
        if !config.include_reserved_in_coverage && !provisional.iter().any(|f| f.matches(p)) {
            continue;
        }
        let shares = if p.shares_delivered {
            0
        } else {
            p.lot_shares
                .iter()
                .try_fold(0u64, |a, (_, q)| a.checked_add(*q))
                .ok_or_else(|| invalid("EB pending share overflow"))?
        };
        liability = eb_add(
            liability,
            eb_mul(
                u128::from(shares),
                u128::from(
                    frozen
                        .iter()
                        .find(|f| f.matches(p))
                        .map_or(config.tranches[p.tranche].exchange_price_minor_units, |f| {
                            f.exchange_price_minor_units
                        }),
                ),
            )?,
        )?;
        if !p.residual_paid {
            liability = eb_add(liability, p.residual_minor_units)?;
        }
    }
    let cash = if config.include_reserved_in_coverage {
        state.collateral_cash_minor_units
    } else {
        state.collateral_cash_minor_units.saturating_sub(
            state
                .pending_deliveries
                .iter()
                .filter(|p| !p.shares_delivered && !provisional.iter().any(|f| f.matches(p)))
                .try_fold(0, |a, p| eb_add(a, p.residual_minor_units))?,
        )
    };
    let value = cash as f64 / 100.0
        + spot
            * state
                .lots
                .iter()
                .enumerate()
                .map(|(index, lot)| {
                    let q = if config.include_reserved_in_coverage {
                        lot.pledged_shares
                    } else {
                        lot.pledged_shares - lot.reserved_shares
                            + state
                                .pending_deliveries
                                .iter()
                                .filter(|p| {
                                    !p.shares_delivered && provisional.iter().any(|f| f.matches(p))
                                })
                                .flat_map(|p| &p.lot_shares)
                                .filter(|(i, _)| *i == index)
                                .map(|(_, q)| *q)
                                .sum::<u64>()
                    };
                    lot.covenant_weight * q as f64
                })
                .sum::<f64>();
    let debt = liability as f64 / 100.0;
    finite(&[value, debt])?;
    Ok((value, debt))
}

fn eb_reserved_cash(state: &EbPledgePoolState) -> Result<u128, CbPricingError> {
    state
        .pending_deliveries
        .iter()
        .filter(|p| !p.shares_delivered)
        .try_fold(0, |a, p| eb_add(a, p.residual_minor_units))
}

/// Claim-capped exact-fen waterfall. Equal ranks share pro rata, with rounding
/// remainders in explicit stable ID order, never physical vector order.
fn eb_waterfall(
    config: &EbPledgePoolConfig,
    state: &mut EbPledgePoolState,
    paid: &mut [u128],
    date: Date,
) -> Result<(), CbPricingError> {
    let protected = eb_reserved_cash(state)?.min(state.collateral_cash_minor_units);
    state.collateral_cash_minor_units -= protected;
    let mut groups =
        std::collections::BTreeMap::<u16, Vec<(String, usize, Option<usize>, u128)>>::new();
    for (i, t) in config.tranches.iter().enumerate() {
        if state.liquidation_claims_minor_units[i] > 0 {
            groups.entry(t.waterfall_rank).or_default().push((
                t.id.clone(),
                i,
                None,
                state.liquidation_claims_minor_units[i],
            ));
        }
    }
    for (i, p) in state.pending_deliveries.iter().enumerate() {
        if !p.residual_paid && p.shares_delivered && p.residual_payment_date <= date {
            groups
                .entry(config.pending_exchange_rank)
                .or_default()
                .push((
                    format!(
                        "{}:{:020}:{}",
                        config.tranches[p.tranche].id,
                        p.delivery_date.days(),
                        i
                    ),
                    p.tranche,
                    Some(i),
                    p.residual_minor_units,
                ));
        }
    }
    for group in groups.values_mut() {
        group.sort_by(|a, b| a.0.cmp(&b.0));
        let total = group.iter().try_fold(0u128, |a, c| eb_add(a, c.3))?;
        if total == 0 {
            continue;
        }
        let available = state.collateral_cash_minor_units.min(total);
        let mut allocations = group
            .iter()
            .map(|c| {
                crate::state::rational_product_floor(&[available, c.3], &[total])
                    .ok_or_else(|| invalid("waterfall allocation overflow"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut remainder = available - allocations.iter().sum::<u128>();
        for (a, c) in allocations.iter_mut().zip(group.iter()) {
            if remainder > 0 && *a < c.3 {
                *a += 1;
                remainder -= 1;
            }
        }
        for ((_, tranche, pending, _), amount) in group.iter().zip(allocations) {
            paid[*tranche] = eb_add(paid[*tranche], amount)?;
            if let Some(index) = pending {
                let p = &mut state.pending_deliveries[*index];
                p.residual_minor_units -= amount;
                p.residual_paid = p.residual_minor_units == 0;
            } else {
                state.liquidation_claims_minor_units[*tranche] -= amount;
            }
        }
        state.collateral_cash_minor_units -= available;
    }
    state.collateral_cash_minor_units = eb_add(state.collateral_cash_minor_units, protected)?;
    Ok(())
}

/// Shared transactional resource transition. Frozen reservations survive until
/// actual release/delivery. Unaccepted elections are rejected, never reinstated twice.
pub fn advance_eb_pledge_pool(
    terms: &EbPledgePoolConfig,
    input: &EbPledgePoolState,
    session: &EbPoolSession,
    submissions: &[EbExchangeSubmission],
    calendar: &crate::ChinaExchangeCalendar,
) -> Result<EbPoolTransition, CbPricingError> {
    advance_eb_pool_core(
        terms,
        input,
        session,
        submissions,
        calendar,
        true,
        &[],
        &[],
        false,
    )
    .map(|(transition, _)| transition)
}

// The compatibility profile confirms protected exchange property at election.
// The game wrapper below also supports provisional, atomic processing at delivery.
fn advance_eb_pool_core(
    terms: &EbPledgePoolConfig,
    input: &EbPledgePoolState,
    session: &EbPoolSession,
    submissions: &[EbExchangeSubmission],
    calendar: &crate::ChinaExchangeCalendar,
    automatic_cure: bool,
    frozen: &[EbFrozenExchangeEntitlement],
    incoming_provisional: &[EbFrozenExchangeEntitlement],
    atomic_new: bool,
) -> Result<(EbPoolTransition, Vec<u64>), CbPricingError> {
    eb_validate_frozen(terms, input, frozen)?;
    finite(&[
        session.stock_price,
        session.liquidation_haircut,
        session.impact_per_float,
    ])?;
    if session.stock_price < 0.0
        || !(0.0..=1.0).contains(&session.liquidation_haircut)
        || session.impact_per_float < 0.0
        || (session.impact_per_float > 0.0 && session.free_float_shares == 0)
        || input.last_session.is_some_and(|d| session.date <= d)
        || !calendar.is_business_day(session.date)?
    {
        return Err(invalid("invalid or repeated EB session"));
    }
    if input.underlying_defaulted && session.stock_price != 0.0 {
        return Err(invalid("defaulted underlying is absorbing"));
    }
    eb_check_cure_edge(input, session.date)?;
    if let Some(previous) = input.last_session {
        if terms.tranches.iter().enumerate().any(|(i, t)| {
            input.active_units[i] > 0
                && previous < t.maturity_date
                && t.maturity_date < session.date
        }) || input.pending_deliveries.iter().any(|p| {
            [p.delivery_date, p.residual_payment_date]
                .into_iter()
                .any(|d| previous < d && d < session.date)
        }) {
            return Err(invalid("EB scenario skips a live maturity/settlement date"));
        }
        if terms.legal_events.iter().any(|e| {
            let date = match e {
                EbLegalEvent::Freeze { date, .. }
                | EbLegalEvent::ReleaseFreeze { date, .. }
                | EbLegalEvent::Unlock { date, .. }
                | EbLegalEvent::StartLiquidation { date } => *date,
                EbLegalEvent::SuspendExchange { first, .. } => *first,
            };
            date > previous && date < session.date
        }) {
            return Err(invalid("EB scenario skips a mandatory legal event date"));
        }
    }
    let n = terms.tranches.len();
    let mut state = input.clone();
    let mut provisional = incoming_provisional.to_vec();
    state.last_session = Some(session.date);
    let mut paid = vec![0u128; n];
    let mut delivered = vec![0u64; n];
    let mut overdue = vec![0u64; n];
    let mut reserved = vec![0u64; n];
    let mut rejected = vec![0u64; n];
    let mut topup_cash = 0u128;
    let mut topup_shares = 0u64;
    for lot in &mut state.lots {
        if lot.freeze_release_date.is_some_and(|d| session.date >= d) {
            lot.judicially_frozen = false;
            lot.freeze_release_date = None;
        }
    }
    // Explicit release precedes a same-day new freeze; vector order has no effect.
    for event in &terms.legal_events {
        match event {
            EbLegalEvent::ReleaseFreeze { date, lot } if *date == session.date => {
                state.lots[*lot].judicially_frozen = false
            }
            EbLegalEvent::Unlock { date, lot } if *date == session.date => {
                state.lots[*lot].unlock_date = None
            }
            EbLegalEvent::StartLiquidation { date } if *date == session.date => {
                state.liquidation_started = true
            }
            _ => {}
        }
    }
    for event in &terms.legal_events {
        if let EbLegalEvent::Freeze { date, lot } = event
            && *date == session.date
        {
            if state.lots[*lot].judicially_frozen {
                return Err(invalid(
                    "overlapping unnamed freezes require identified W9-K3B judicial orders",
                ));
            }
            state.lots[*lot].judicially_frozen = true;
            state.lots[*lot].freeze_release_date = None;
        }
    }
    let total_shares = state
        .lots
        .iter()
        .try_fold(0u128, |a, l| eb_add(a, u128::from(l.pledged_shares)))?;
    let mut pool_dividend = eb_mul(total_shares, session.dividend_minor_units_per_share)?;
    if terms.pass_reserved_dividends_to_holders {
        for p in &state.pending_deliveries {
            if !p.shares_delivered {
                let q = p
                    .lot_shares
                    .iter()
                    .try_fold(0u64, |a, (_, q)| a.checked_add(*q))
                    .ok_or_else(|| invalid("EB dividend share overflow"))?;
                let amount = eb_mul(u128::from(q), session.dividend_minor_units_per_share)?;
                paid[p.tranche] = eb_add(paid[p.tranche], amount)?;
                pool_dividend -= amount;
            }
        }
    }
    state.collateral_cash_minor_units = eb_add(state.collateral_cash_minor_units, pool_dividend)?;
    state.collateral_cash_minor_units = eb_add(
        state.collateral_cash_minor_units,
        session.unsecured_cash_minor_units,
    )?;
    let settle_shares = |state: &mut EbPledgePoolState,
                         delivered: &mut [u64],
                         paid: &mut [u128],
                         overdue: &mut [u64],
                         excluded: &[EbFrozenExchangeEntitlement]|
     -> Result<(), CbPricingError> {
        for p in &mut state.pending_deliveries {
            if !p.shares_delivered
                && !excluded.iter().any(|f| f.matches(p))
                && p.delivery_date <= session.date
                && (p.residual_paid || p.residual_payment_date <= session.date)
                && p.residual_minor_units <= state.collateral_cash_minor_units
                && p.lot_shares
                    .iter()
                    .all(|(lot, _)| state.lots[*lot].deliverable_on(session.date))
            {
                for &(lot, q) in &p.lot_shares {
                    state.lots[lot].reserved_shares -= q;
                    state.lots[lot].pledged_shares -= q;
                    if p.delivery_date < session.date {
                        overdue[p.tranche] = overdue[p.tranche]
                            .checked_add(q)
                            .ok_or_else(|| invalid("overdue delivery overflow"))?;
                    }
                    delivered[p.tranche] = delivered[p.tranche]
                        .checked_add(q)
                        .ok_or_else(|| invalid("delivery overflow"))?;
                }
                state.collateral_cash_minor_units -= p.residual_minor_units;
                paid[p.tranche] = eb_add(paid[p.tranche], p.residual_minor_units)?;
                p.residual_minor_units = 0;
                p.residual_paid = true;
                p.shares_delivered = true;
            }
        }
        Ok(())
    };
    settle_shares(
        &mut state,
        &mut delivered,
        &mut paid,
        &mut overdue,
        &provisional,
    )?;
    let suspended = state.liquidation_started || terms.legal_events.iter().any(|e| matches!(e,
        EbLegalEvent::SuspendExchange { first, last } if session.date >= *first && session.date <= *last));
    let mut order = submissions.iter().collect::<Vec<_>>();
    let mut sequences = std::collections::BTreeSet::new();
    let mut request = vec![0u64; n];
    for submission in &order {
        if submission.date != session.date
            || submission.tranche >= n
            || !sequences.insert(submission.sequence)
        {
            return Err(invalid("invalid/duplicate EB submission sequence"));
        }
        request[submission.tranche] = request[submission.tranche]
            .checked_add(submission.units)
            .ok_or_else(|| invalid("submission overflow"))?;
    }
    let mut available = state
        .lots
        .iter()
        .filter(|l| l.deliverable_on(session.date))
        .try_fold(0u64, |a, l| {
            a.checked_add(l.pledged_shares - l.reserved_shares)
        })
        .ok_or_else(|| invalid("pool share overflow"))?;
    let mut accepted = vec![0u64; n];
    let eligible = |i: usize| {
        !suspended
            && session.date >= terms.tranches[i].conversion_start
            && session.date <= terms.tranches[i].conversion_end
    };
    match &terms.allocation {
        EbAllocationRule::ProRata { remainder_priority } => {
            let demands = (0..n)
                .map(|i| {
                    if eligible(i) {
                        request[i].min(state.active_units[i])
                    } else {
                        0
                    }
                })
                .collect::<Vec<_>>();
            let shares = demands
                .iter()
                .enumerate()
                .map(|(i, q)| eb_entitlement(&terms.tranches[i], *q).map(|x| u128::from(x.0)))
                .collect::<Result<Vec<_>, _>>()?;
            let total = shares.iter().try_fold(0u128, |a, q| eb_add(a, *q))?;
            if total <= u128::from(available) {
                accepted.clone_from(&demands);
            } else {
                for i in 0..n {
                    accepted[i] = u64::try_from(
                        eb_mul(u128::from(demands[i]), u128::from(available))? / total,
                    )
                    .map_err(|_| invalid("pro-rata overflow"))?;
                }
                let used = accepted.iter().enumerate().try_fold(0u64, |a, (i, q)| {
                    a.checked_add(eb_entitlement(&terms.tranches[i], *q)?.0)
                        .ok_or_else(|| invalid("share allocation overflow"))
                })?;
                let mut left = available - used;
                let mut work = 0usize;
                loop {
                    let mut changed = false;
                    for &i in remainder_priority {
                        if accepted[i] >= demands[i] {
                            continue;
                        }
                        let extra = eb_entitlement(&terms.tranches[i], accepted[i] + 1)?.0
                            - eb_entitlement(&terms.tranches[i], accepted[i])?.0;
                        if extra <= left {
                            accepted[i] += 1;
                            left -= extra;
                            changed = true;
                        }
                        work += 1;
                        if work > terms.max_joint_states {
                            return Err(CbPricingError::ResourceLimit(
                                "pro-rata whole-unit remainder budget".into(),
                            ));
                        }
                    }
                    if !changed {
                        break;
                    }
                }
            }
        }
        rule => {
            order.sort_by_key(|s| match rule {
                EbAllocationRule::TranchePriority(priority) => (
                    priority.iter().position(|i| *i == s.tranche).unwrap_or(n),
                    s.sequence,
                ),
                _ => (0, s.sequence),
            });
            for submission in order {
                let i = submission.tranche;
                if !eligible(i) {
                    continue;
                }
                let requested = submission.units.min(state.active_units[i] - accepted[i]);
                // Largest whole-unit election fitting the exact share quotient.
                let mut low = 0u64;
                let mut high = requested;
                while low < high {
                    let mid = low + (high - low).div_ceil(2);
                    if eb_entitlement(&terms.tranches[i], mid)?.0 <= available {
                        low = mid;
                    } else {
                        high = mid - 1;
                    }
                }
                // Aggregate each tranche into one submission entitlement.
                let before = eb_entitlement(&terms.tranches[i], accepted[i])?.0;
                let mut units = low;
                while units > 0
                    && eb_entitlement(&terms.tranches[i], accepted[i] + units)?.0 - before
                        > available
                {
                    units -= 1;
                }
                available -= eb_entitlement(&terms.tranches[i], accepted[i] + units)?.0 - before;
                accepted[i] += units;
            }
        }
    }
    let mut lot_order = (0..state.lots.len()).collect::<Vec<_>>();
    lot_order.sort_by(|a, b| state.lots[*a].id.cmp(&state.lots[*b].id));
    let mut tranche_order = (0..n).collect::<Vec<_>>();
    tranche_order.sort_by(|a, b| terms.tranches[*a].id.cmp(&terms.tranches[*b].id));
    if terms.allocation == EbAllocationRule::SubmissionSequenceReservations {
        tranche_order.sort_by_key(|i| {
            submissions
                .iter()
                .filter(|s| s.tranche == *i)
                .map(|s| s.sequence)
                .min()
        });
    }
    // Fund the aggregate account remainder before any reservation or cancellation.
    let mut cash_available = state
        .collateral_cash_minor_units
        .saturating_sub(eb_reserved_cash(&state)?);
    for &i in &tranche_order {
        let residual = eb_entitlement(&terms.tranches[i], accepted[i])?.1;
        let needed = residual.saturating_sub(cash_available);
        if needed > state.sponsor_free_cash_minor_units {
            accepted[i] = 0;
        } else {
            state.sponsor_free_cash_minor_units -= needed;
            state.collateral_cash_minor_units = eb_add(state.collateral_cash_minor_units, needed)?;
            topup_cash = eb_add(topup_cash, needed)?;
            cash_available = eb_add(cash_available, needed)? - residual;
        }
    }
    let mut reservations = vec![Vec::<(usize, u64)>::new(); n];
    let mut plan = Vec::new();
    if terms.allocation == EbAllocationRule::SubmissionSequenceReservations {
        let mut sequence = submissions.iter().collect::<Vec<_>>();
        sequence.sort_by_key(|s| s.sequence);
        let mut used = vec![0; n];
        for sub in sequence {
            let i = sub.tranche;
            let units = sub.units.min(accepted[i] - used[i]);
            let before = eb_entitlement(&terms.tranches[i], used[i])?.0;
            used[i] += units;
            plan.push((i, eb_entitlement(&terms.tranches[i], used[i])?.0 - before));
        }
    } else {
        for &i in &tranche_order {
            plan.push((i, eb_entitlement(&terms.tranches[i], accepted[i])?.0));
        }
    }
    for (i, mut remaining) in plan {
        for &lot in &lot_order {
            let l = &mut state.lots[lot];
            if !l.deliverable_on(session.date) {
                continue;
            }
            let take = remaining.min(l.pledged_shares - l.reserved_shares);
            if take > 0 {
                l.reserved_shares += take;
                remaining -= take;
                if let Some((_, q)) = reservations[i].iter_mut().find(|(index, _)| *index == lot) {
                    *q += take;
                } else {
                    reservations[i].push((lot, take));
                }
            }
        }
        if remaining != 0 {
            return Err(invalid("exchange allocation exceeds shared pool"));
        }
    }
    for i in tranche_order {
        rejected[i] = request[i] - accepted[i];
        if accepted[i] == 0 {
            continue;
        }
        let (shares, residual) = eb_entitlement(&terms.tranches[i], accepted[i])?;
        let lots = std::mem::take(&mut reservations[i]);
        state.active_units[i] -= accepted[i];
        reserved[i] = shares;
        let delivery = calendar
            .advance_business_days(session.date, terms.tranches[i].delivery_lag_sessions)?;
        if atomic_new {
            provisional.push(EbFrozenExchangeEntitlement {
                tranche: i,
                units: accepted[i],
                lot_shares: lots.clone(),
                delivery_date: delivery,
                exchange_price_minor_units: terms.tranches[i].exchange_price_minor_units,
                original_shares: shares,
                original_residual_minor_units: residual,
            });
        }
        state.pending_deliveries.push(EbPendingDelivery {
            tranche: i,
            units: accepted[i],
            lot_shares: lots,
            delivery_date: delivery,
            residual_minor_units: residual,
            residual_payment_date: delivery,
            shares_delivered: false,
            residual_paid: residual == 0,
        });
    }
    // Preflight every same-close obligation before paying any rank. In default,
    // the ordinary claim-ranked waterfall, not tranche IDs, decides payments.
    let mut maturity_due = vec![0; n];
    let mut due_by_rank = std::collections::BTreeMap::<u16, u128>::new();
    if !state.liquidation_started {
        for (i, t) in terms.tranches.iter().enumerate() {
            if session.date >= t.maturity_date {
                maturity_due[i] =
                    eb_mul(u128::from(state.active_units[i]), t.principal_minor_units)?;
                let rank = due_by_rank.entry(t.waterfall_rank).or_default();
                *rank = eb_add(*rank, maturity_due[i])?;
            }
        }
        if maturity_due.iter().any(|due| *due > 0) {
            for p in &state.pending_deliveries {
                if p.shares_delivered && !p.residual_paid && p.residual_payment_date <= session.date
                {
                    let rank = due_by_rank.entry(terms.pending_exchange_rank).or_default();
                    *rank = eb_add(*rank, p.residual_minor_units)?;
                }
            }
        }
        let due = due_by_rank.values().try_fold(0, |a, x| eb_add(a, *x))?;
        let free = state
            .collateral_cash_minor_units
            .saturating_sub(eb_reserved_cash(&state)?);
        let transfer = due.saturating_sub(free).min(if automatic_cure {
            state.sponsor_free_cash_minor_units
        } else {
            0
        });
        state.sponsor_free_cash_minor_units -= transfer;
        state.collateral_cash_minor_units = eb_add(state.collateral_cash_minor_units, transfer)?;
        topup_cash = eb_add(topup_cash, transfer)?;
        let mut available = eb_add(free, transfer)?;
        for rank_due in due_by_rank.values() {
            if available < *rank_due {
                state.liquidation_started = true;
                break;
            }
            available -= *rank_due;
        }
    }
    let (value, debt) = eb_coverage(terms, &state, session.stock_price, frozen, &provisional)?;
    if automatic_cure
        && !state.liquidation_started
        && debt > 0.0
        && (value < terms.maintenance_ratio * debt || state.cure_deadline.is_some())
    {
        if state.cure_deadline.is_none() {
            state.cure_deadline =
                Some(calendar.advance_business_days(session.date, terms.cure_sessions)?);
        }
        let deficit = (terms.topup_target_ratio * debt - value).max(0.0);
        let (q, r, _) = crate::state::tick_quotient(deficit, 2)
            .ok_or_else(|| invalid("cure amount overflow"))?;
        let cure_cash = eb_add(q, u128::from(r != 0))?.min(state.sponsor_free_cash_minor_units);
        topup_cash = eb_add(topup_cash, cure_cash)?;
        state.sponsor_free_cash_minor_units -= cure_cash;
        state.collateral_cash_minor_units = eb_add(state.collateral_cash_minor_units, cure_cash)?;
        let weight = state.lots[terms.topup_lot].covenant_weight;
        if session.stock_price > 0.0 && weight > 0.0 {
            let needed = ((deficit - cure_cash as f64 / 100.0).max(0.0)
                / (session.stock_price * weight))
                .ceil();
            finite(&[needed])?;
            topup_shares = (needed as u64).min(state.sponsor_free_shares);
            state.sponsor_free_shares -= topup_shares;
            state.lots[terms.topup_lot].pledged_shares = state.lots[terms.topup_lot]
                .pledged_shares
                .checked_add(topup_shares)
                .ok_or_else(|| invalid("top-up share overflow"))?;
        }
    }
    let (value, debt) = eb_coverage(terms, &state, session.stock_price, frozen, &provisional)?;
    if debt == 0.0
        || value
            >= (if state.cure_deadline.is_some() {
                terms.topup_target_ratio
            } else {
                terms.maintenance_ratio
            }) * debt
    {
        state.cure_deadline = None;
    }
    if debt > 0.0
        && (value < terms.liquidation_ratio * debt
            || state.cure_deadline.is_some_and(|d| session.date >= d))
    {
        state.liquidation_started = true;
    }
    // Atomic settlement barrier: all ingress, including late-discovered default,
    // restores old AND this-close applications before any atomic title transfer.
    if state.liquidation_started {
        for f in &provisional {
            let index = state
                .pending_deliveries
                .iter()
                .position(|p| f.matches(p))
                .ok_or_else(|| invalid("lost provisional reservation"))?;
            let claim = state.pending_deliveries.remove(index);
            if claim.shares_delivered {
                return Err(invalid("cannot restore completed delivery"));
            }
            for (lot, q) in claim.lot_shares {
                state.lots[lot].reserved_shares -= q;
            }
            state.active_units[f.tranche] = state.active_units[f.tranche]
                .checked_add(f.units)
                .ok_or_else(|| invalid("provisional unit overflow"))?;
        }
    } else {
        for (i, due) in maturity_due.into_iter().enumerate() {
            state.collateral_cash_minor_units -= due;
            paid[i] = eb_add(paid[i], due)?;
            if due > 0 {
                state.active_units[i] = 0;
            }
        }
    }
    settle_shares(&mut state, &mut delivered, &mut paid, &mut overdue, &[])?;
    let mut sold = 0u64;
    if state.liquidation_started {
        for (i, t) in terms.tranches.iter().enumerate() {
            state.liquidation_claims_minor_units[i] = eb_add(
                state.liquidation_claims_minor_units[i],
                eb_mul(u128::from(state.active_units[i]), t.principal_minor_units)?,
            )?;
            state.active_units[i] = 0;
        }
        let mut depth = session.max_sale_shares;
        for &i in &lot_order {
            let lot = &mut state.lots[i];
            if !lot.saleable_on(session.date) {
                continue;
            }
            let quantity = depth.min(lot.pledged_shares - lot.reserved_shares);
            lot.pledged_shares -= quantity;
            depth -= quantity;
            sold += quantity;
        }
        let impact = if session.impact_per_float == 0.0 {
            1.0
        } else {
            (-session.impact_per_float * sold as f64 / session.free_float_shares as f64).exp()
        };
        // Impact is the sole transcendental rounding boundary: canonicalize its
        // resulting unit quote, then multiply quantity/haircut exactly in fen.
        let price = if session.impact_per_float == 0.0 {
            session.stock_price
        } else {
            session.stock_price * impact
        };
        let fen = crate::state::cash_proceeds_fen(sold, price, session.liquidation_haircut)
            .ok_or_else(|| invalid("liquidation cash overflow"))?;
        state.collateral_cash_minor_units = eb_add(state.collateral_cash_minor_units, fen)?;
    }
    eb_waterfall(terms, &mut state, &mut paid, session.date)?;
    state
        .pending_deliveries
        .retain(|p| !p.shares_delivered || !p.residual_paid);
    if eb_coverage(terms, &state, session.stock_price, frozen, &provisional)?.1 == 0.0 {
        state.cure_deadline = None;
    }
    eb_validate_frozen(terms, &state, frozen)?;
    Ok((
        EbPoolTransition {
            state,
            cash_paid_by_tranche: paid.iter().map(|x| *x as f64 / 100.0).collect(),
            cash_paid_minor_units_by_tranche: paid,
            shares_delivered_by_tranche: delivered,
            newly_reserved_shares_by_tranche: reserved,
            rejected_units_by_tranche: rejected,
            sponsor_cash_topup: topup_cash as f64 / 100.0,
            sponsor_share_topup: topup_shares,
            sold_shares: sold,
        },
        overdue,
    ))
}

struct EbPoolPricer<'a> {
    config: &'a EbPledgePoolConfig,
    nodes: &'a [EbPoolScenarioNode],
    market: &'a ConvertibleMarketSnapshot,
    calendar: &'a crate::ChinaExchangeCalendar,
    count: usize,
}

impl EbPoolPricer<'_> {
    fn value(
        &mut self,
        index: usize,
        mut state: EbPledgePoolState,
        depth: usize,
    ) -> Result<(Vec<f64>, f64, f64, f64), CbPricingError> {
        self.count += 1;
        if self.count > self.config.max_joint_states || depth > 128 {
            return Err(CbPricingError::ResourceLimit(
                "EB scenario state/depth budget".into(),
            ));
        }
        let node = &self.nodes[index];
        let mut session = node.session.clone();
        state.underlying_defaulted |= node.underlying_default;
        if state.underlying_defaulted {
            session.stock_price = 0.0;
        }
        state.liquidation_started |= node.issuer_default;
        let (transition, overdue) = advance_eb_pool_core(
            self.config,
            &state,
            &session,
            &node.submissions,
            self.calendar,
            true,
            &[],
            &[],
            false,
        )?;
        let mut values = transition
            .cash_paid_by_tranche
            .iter()
            .zip(&transition.shares_delivered_by_tranche)
            .map(|(c, q)| c + *q as f64 * session.stock_price)
            .collect::<Vec<_>>();
        let mut topup = transition.sponsor_cash_topup
            + transition.sponsor_share_topup as f64 * session.stock_price;
        let short = transition.rejected_units_by_tranche.iter().any(|q| *q > 0);
        let mut shortfall = f64::from(short);
        let mut frozen = overdue
            .iter()
            .map(|q| *q as f64 * session.stock_price)
            .sum::<f64>();
        if node.successors.is_empty() {
            let remaining = &transition.state;
            if remaining.active_units.iter().any(|n| *n != 0)
                || !remaining.pending_deliveries.is_empty()
                || (remaining
                    .liquidation_claims_minor_units
                    .iter()
                    .any(|c| *c > 0)
                    && ((!remaining.underlying_defaulted
                        && remaining.lots.iter().any(|l| l.pledged_shares > 0))
                        || remaining.collateral_cash_minor_units > 0))
            {
                return Err(CbPricingError::UnsupportedClause("EB scenario ends with unrealized collateral or pending claims; extend the legal realization tail".into()));
            }
        }
        for &(next, probability) in &node.successors {
            if probability == 0.0 {
                continue;
            }
            let df = self.market.discount_factor(
                (self.nodes[next].session.date - self.market.valuation_date) as f64 / 365.0,
            ) / self
                .market
                .discount_factor((session.date - self.market.valuation_date) as f64 / 365.0);
            let (child, cure, missed, delay) =
                self.value(next, transition.state.clone(), depth + 1)?;
            for (v, c) in values.iter_mut().zip(child) {
                *v += probability * df * c;
            }
            topup += probability * df * cure;
            if !short {
                shortfall += probability * missed;
            }
            frozen += probability * df * delay;
        }
        Ok((values, topup, shortfall, frozen))
    }
}

/// Conditional prices under supplied submissions, mandatory cure and one common
/// issuer/stock scenario law. This is not independent optimal tranche exercise.
pub fn price_eb_multi_tranche_pledge_pool(
    contracts: &[ResolvedConvertibleBond],
    market: &ConvertibleMarketSnapshot,
    config: &EbPledgePoolConfig,
    scenario_nodes: &[EbPoolScenarioNode],
) -> Result<EbPledgePoolReport, CbPricingError> {
    eb_validate_pricing(contracts, market, config, scenario_nodes)?;
    let mut pricer = EbPoolPricer {
        config,
        nodes: scenario_nodes,
        market,
        calendar: &contracts[0].calendar,
        count: 0,
    };
    let (values, topup, shortfall, frozen) = pricer.value(0, config.initial.clone(), 0)?;
    let total = values.iter().sum();
    let prices = values
        .iter()
        .zip(&config.tranches)
        .map(|(v, t)| v / t.units as f64)
        .collect::<Vec<_>>();
    finite(&[total, topup, shortfall, frozen])?;
    finite(&prices)?;
    Ok(EbPledgePoolReport {
        price_per_unit_by_tranche: prices,
        total_active_and_pending_value: total,
        expected_sponsor_topup_value: topup,
        exchange_shortfall_probability: shortfall,
        delayed_frozen_recovery_value: frozen,
        joint_state_count: pricer.count,
    })
}

fn eb_validate_pricing(
    contracts: &[ResolvedConvertibleBond],
    market: &ConvertibleMarketSnapshot,
    config: &EbPledgePoolConfig,
    scenario_nodes: &[EbPoolScenarioNode],
) -> Result<(), CbPricingError> {
    market.validate_for_pricing()?;
    eb_validate(config, &config.initial)?;
    if contracts.len() != config.tranches.len()
        || scenario_nodes.is_empty()
        || scenario_nodes.len() > 4096
        || scenario_nodes[0].session.date != market.valuation_date
    {
        return Err(invalid("EB contracts/scenario dimensions or root date"));
    }
    for (contract, terms) in contracts.iter().zip(&config.tranches) {
        if contract.spec.spec.instrument_class != InstrumentClass::Exchangeable
            || contract.valuation_date != market.valuation_date
            || contract.spec.spec.currency != contracts[0].spec.spec.currency
            || contract.spec.spec.currency != market.currency
            || contract.spec.spec.venue != market.venue
            || contract.calendar.version.venue != market.venue
            || contract.spec.spec.id.as_str() != terms.id
            || contract.spec.spec.conversion.window_start != terms.conversion_start
            || contract.spec.spec.conversion.window_end != terms.conversion_end
            || contract.effective_conversion_settlement_lag()? != terms.delivery_lag_sessions
            || contract.calendar != contracts[0].calendar
            || contract.spec.spec.maturity_date != terms.maturity_date
            || contract.spec.spec.maturity_redemption_pct != 100.0
            || contract.state.outstanding_principal != terms.principal_minor_units as f64 / 100.0
            || contract.state.conversion_price != terms.exchange_price_minor_units as f64 / 100.0
            || (contract.state.conversion_ratio * contract.state.conversion_price
                - contract.state.outstanding_principal)
                .abs()
                > 1e-10
        {
            return Err(invalid(
                "inconsistent EB common stock/calendar/tranche identity",
            ));
        }
        if !contract.spec.spec.coupons.is_empty()
            || !contract.spec.spec.corporate_actions.is_empty()
            || !contract.spec.spec.resets.is_empty()
            || !market.dividends.is_empty()
            || !contract.spec.spec.issuer_calls.is_empty()
            || !contract.spec.spec.holder_puts.is_empty()
            || contract.spec.spec.make_whole.is_some()
            || contract
                .spec
                .spec
                .conversion
                .mandatory_conversion_date
                .is_some()
            || !contract.spec.spec.conversion.suspension_windows.is_empty()
            || contract.spec.spec.transfer_restrictions.restricted
            || contract
                .spec
                .spec
                .transfer_restrictions
                .conversion_lockup_until
                .is_some()
            || contract.spec.spec.conversion.minimum_units != 1.0
            || contract.spec.spec.conversion_settlement.minimum_units != 1.0
            || !contract.spec.spec.conversion.fractional_cash_in_lieu
            || !contract
                .spec
                .spec
                .conversion_settlement
                .fractional_cash_in_lieu
            || contract.spec.spec.conversion.accrued_interest
            || contract
                .spec
                .spec
                .conversion_settlement
                .accrued_interest_on_conversion
            || !contract
                .spec
                .spec
                .default_terms
                .policy
                .deterministic_supported()
            || contract.spec.spec.default_terms.default_date.is_some()
            || contract.spec.spec.default_terms.accrued_coupon
            || market.cross_currency.is_some()
            || contract
                .event_book
                .events
                .iter()
                .any(|e| !matches!(e.kind, EventKind::Redemption))
        {
            return Err(CbPricingError::UnsupportedClause("resolve EB distributions into session fen inputs; corporate price/share adjustments require a normalized pool".into()));
        }
    }
    for node in scenario_nodes {
        if !node.successors.is_empty()
            && (node.successors.iter().map(|(_, p)| p).sum::<f64>() - 1.0).abs() > 1e-12
        {
            return Err(invalid("EB scenario probabilities must sum to one"));
        }
        for &(i, p) in &node.successors {
            if !p.is_finite()
                || p < 0.0
                || scenario_nodes
                    .get(i)
                    .is_none_or(|n| n.session.date <= node.session.date)
            {
                return Err(invalid("EB scenarios must be date-ordered and acyclic"));
            }
        }
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EbGameDividendRule {
    FullPassThrough,
    /// Only the newly accrued excess over this cumulative per-share threshold.
    CumulativeExcess {
        threshold_minor_units_per_share: u128,
    },
    /// Additive K := K - dividend; requires the corresponding contract convention.
    ConversionPriceAdjust,
    EscrowRetention,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EbSponsorCureAction {
    Defer,
    StrategicDefault,
    TopUp {
        cash_minor_units: u128,
        /// Stable source IDs; transfer preserves restrictions and judicial status.
        share_lots: Vec<(String, u64)>,
        fee_minor_units: u128,
    },
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EbGameSettlementConvention {
    /// Expressly admitted protected-property convention of the compatibility API.
    ConfirmedProtectedAtElection,
    /// Until atomic delivery/cancellation, provisional units remain debt on default.
    AtomicAtDelivery,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EbGameSecurityConvention {
    /// Nonpayment and authorized covenant default accelerate the common pool.
    SharedCrossDefault,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EbGameDividendEvent {
    pub record_date: Date,
    pub ex_date: Date,
    pub payment_date: Date,
    pub minor_units_per_share: u128,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EbGameDividendReceivable {
    pub event_index: usize,
    pub pool_source_minor_units: u128,
    pub sponsor_source_minor_units: u128,
    pub funded_shortfall_minor_units: u128,
    pub holder_cash_minor_units: Vec<u128>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EbFrozenExchangeEntitlement {
    pub tranche: usize,
    pub units: u64,
    pub lot_shares: Vec<(usize, u64)>,
    pub delivery_date: Date,
    pub exchange_price_minor_units: u64,
    pub original_shares: u64,
    pub original_residual_minor_units: u128,
}
impl EbFrozenExchangeEntitlement {
    fn matches(&self, p: &EbPendingDelivery) -> bool {
        self.tranche == p.tranche
            && self.units == p.units
            && self.lot_shares == p.lot_shares
            && self.delivery_date == p.delivery_date
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct EbGamePoolState {
    pub pool: EbPledgePoolState,
    pub unpledged_lots: Vec<EbShareLot>,
    pub exchange_prices_minor_units: Vec<u64>,
    pub frozen_entitlements: Vec<EbFrozenExchangeEntitlement>,
    /// These pending reservations are debt, not protected beneficial ownership.
    /// They are disjoint from pool.active_units and restored once on default.
    pub provisional_exchanges: Vec<EbFrozenExchangeEntitlement>,
    pub reserved_cash_minor_units: u128,
    pub dividend_receivables: Vec<EbGameDividendReceivable>,
    pub cumulative_dividends_minor_units_per_share: Vec<u128>,
    pub covenant_history: Vec<bool>,
    pub cure_notice_date: Option<Date>,
}
impl EbGamePoolState {
    pub fn from_pool(
        pool: &EbPledgePoolConfig,
        unpledged_lots: Vec<EbShareLot>,
    ) -> Result<Self, CbPricingError> {
        eb_validate(pool, &pool.initial)?;
        let mut frozen = Vec::new();
        for p in &pool.initial.pending_deliveries {
            let (shares, residual) = eb_entitlement(&pool.tranches[p.tranche], p.units)?;
            frozen.push(EbFrozenExchangeEntitlement {
                tranche: p.tranche,
                units: p.units,
                lot_shares: p.lot_shares.clone(),
                delivery_date: p.delivery_date,
                exchange_price_minor_units: pool.tranches[p.tranche].exchange_price_minor_units,
                original_shares: shares,
                original_residual_minor_units: residual,
            });
        }
        Ok(Self {
            pool: pool.initial.clone(),
            unpledged_lots,
            exchange_prices_minor_units: pool
                .tranches
                .iter()
                .map(|t| t.exchange_price_minor_units)
                .collect(),
            frozen_entitlements: frozen,
            provisional_exchanges: vec![],
            reserved_cash_minor_units: eb_reserved_cash(&pool.initial)?,
            dividend_receivables: vec![],
            cumulative_dividends_minor_units_per_share: vec![0; pool.tranches.len()],
            covenant_history: vec![],
            cure_notice_date: None,
        })
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct EbTopupDividendGameConfig {
    pub pool: EbPledgePoolConfig,
    pub initial: EbGamePoolState,
    pub settlement: EbGameSettlementConvention,
    pub security: EbGameSecurityConvention,
    pub allow_strategic_default: bool,
    pub sponsor_actions: Vec<EbSponsorCureAction>,
    /// Empty uses supplied submissions. Otherwise one finite grid per tranche,
    /// with the following explicit sequential move order (0 means wait).
    pub holder_submission_choices: Vec<Vec<u64>>,
    pub holder_move_order: Vec<usize>,
    pub dividend_rules: Vec<EbGameDividendRule>,
    pub dividends: Vec<EbGameDividendEvent>,
    pub fund_dividend_shortfall_from_sponsor: bool,
    pub breach_window_sessions: usize,
    pub breach_required_sessions: usize,
    pub max_joint_states: usize,
}
#[derive(Clone, Debug, PartialEq)]
pub struct EbGamePoolTransition {
    pub state: EbGamePoolState,
    pub pool_transition: EbPoolTransition,
    pub dividend_cash_by_tranche_minor_units: Vec<u128>,
    pub dividend_source_minor_units: u128,
    pub overdue_shares_delivered_by_tranche: Vec<u64>,
    pub sponsor_fee_minor_units: u128,
    pub sponsor_cash_transferred_minor_units: u128,
    pub sponsor_shares_transferred: u64,
}
#[derive(Clone, Debug, PartialEq)]
pub struct EbTopupDividendGameReport {
    pub price_per_unit_by_tranche: Vec<f64>,
    pub sponsor_wealth: f64,
    pub initial_sponsor_action: EbSponsorCureAction,
    pub initial_holder_submissions: Vec<EbExchangeSubmission>,
    pub expected_topup_value: f64,
    pub delayed_frozen_recovery_value: f64,
    pub exchange_shortfall_probability: f64,
    pub joint_state_count: usize,
    pub maximum_unilateral_deviation_residual: f64,
}

fn eb_game_terms(
    config: &EbTopupDividendGameConfig,
    state: &EbGamePoolState,
) -> Result<EbPledgePoolConfig, CbPricingError> {
    let n = config.pool.tranches.len();
    if state.exchange_prices_minor_units.len() != n
        || state.exchange_prices_minor_units.contains(&0)
        || config.dividend_rules.len() != n
        || state.cumulative_dividends_minor_units_per_share.len() != n
        || state.reserved_cash_minor_units != eb_reserved_cash(&state.pool)?
        || state.pool.collateral_cash_minor_units < state.reserved_cash_minor_units
        || state.pool.sponsor_free_shares != 0
        || config.breach_window_sessions == 0
        || config.breach_window_sessions > 128
        || config.breach_required_sessions == 0
        || config.breach_required_sessions > config.breach_window_sessions
        || state.covenant_history.len() > config.breach_window_sessions
        || config.sponsor_actions.is_empty()
        || config.sponsor_actions.len() > 128
        || config.max_joint_states == 0
    {
        return Err(invalid(
            "invalid EB game accounts/dimensions; sponsor shares must be identified lots",
        ));
    }
    let mut ids = std::collections::BTreeSet::new();
    for l in &state.unpledged_lots {
        if l.id.is_empty()
            || !ids.insert(&l.id)
            || l.reserved_shares != 0
            || !l.covenant_weight.is_finite()
            || !(0.0..=1.0).contains(&l.covenant_weight)
        {
            return Err(invalid("invalid identified unpledged lot"));
        }
    }
    for e in &config.dividends {
        if e.ex_date < e.record_date || e.payment_date < e.ex_date {
            return Err(invalid("EB dividend chronology"));
        }
    }
    let mut seen = std::collections::BTreeSet::new();
    for r in &state.dividend_receivables {
        if r.event_index >= config.dividends.len()
            || !seen.insert(r.event_index)
            || r.holder_cash_minor_units.len() != n
            || r.holder_cash_minor_units
                .iter()
                .try_fold(0, |a, x| eb_add(a, *x))?
                > eb_add(r.pool_source_minor_units, r.funded_shortfall_minor_units)?
        {
            return Err(invalid("unfunded or duplicated EB dividend receivable"));
        }
    }
    if state.frozen_entitlements.len() != state.pool.pending_deliveries.len()
        || state.frozen_entitlements.iter().any(|f| {
            state
                .pool
                .pending_deliveries
                .iter()
                .filter(|p| f.matches(p))
                .count()
                != 1
        })
    {
        return Err(invalid(
            "frozen EB entitlements must identify each pending claim once",
        ));
    }
    for f in &state.provisional_exchanges {
        if config.settlement != EbGameSettlementConvention::AtomicAtDelivery
            || !state
                .pool
                .pending_deliveries
                .iter()
                .any(|p| f.matches(p) && !p.shares_delivered)
            || !state.frozen_entitlements.contains(f)
        {
            return Err(invalid("invalid provisional EB liability"));
        }
    }
    let mut terms = config.pool.clone();
    for (t, k) in terms
        .tranches
        .iter_mut()
        .zip(&state.exchange_prices_minor_units)
    {
        t.exchange_price_minor_units = *k;
    }
    // Dividends are funded once by the wrapper, not again by the legacy flag.
    terms.pass_reserved_dividends_to_holders = false;
    eb_validate_frozen(&terms, &state.pool, &state.frozen_entitlements)?;
    Ok(terms)
}

/// Transactional sponsor action followed by holder processing. No-cure is never
/// followed by the compatibility adapter's automatic cash-first top-up.
pub fn advance_eb_pool_with_action(
    terms: &EbTopupDividendGameConfig,
    input: &EbGamePoolState,
    node: &EbPoolScenarioNode,
    action: &EbSponsorCureAction,
    calendar: &crate::ChinaExchangeCalendar,
) -> Result<EbGamePoolTransition, CbPricingError> {
    eb_check_cure_edge(&input.pool, node.session.date)?;
    let mut pool_terms = eb_game_terms(terms, input)?;
    let mut state = input.clone();
    let date = node.session.date;
    if node.session.dividend_minor_units_per_share != 0 {
        return Err(invalid(
            "EB game dividends require record/ex/pay events, not duplicate session cash",
        ));
    }
    if let Some(last) = state.pool.last_session {
        if terms.dividends.iter().any(|e| {
            [e.record_date, e.ex_date, e.payment_date]
                .iter()
                .any(|d| last < *d && *d < date)
        }) {
            return Err(invalid("EB game skips a dividend phase date"));
        }
    }
    if state.pool.last_session.is_none()
        && terms.dividends.iter().enumerate().any(|(i, e)| {
            e.record_date < date
                && e.payment_date >= date
                && !state
                    .dividend_receivables
                    .iter()
                    .any(|r| r.event_index == i)
        })
    {
        return Err(invalid(
            "past dividend record date requires a seeded receivable",
        ));
    }
    for lot in &mut state.unpledged_lots {
        if lot.freeze_release_date.is_some_and(|d| date >= d) {
            lot.judicially_frozen = false;
            lot.freeze_release_date = None;
        }
    }
    let n = pool_terms.tranches.len();
    let mut dividend_paid = vec![0u128; n];
    let mut sources = 0u128;
    for (index, e) in terms.dividends.iter().enumerate() {
        if e.record_date == date {
            let pool_shares = state
                .pool
                .lots
                .iter()
                .try_fold(0u128, |a, l| eb_add(a, u128::from(l.pledged_shares)))?;
            let sponsor_shares = state
                .unpledged_lots
                .iter()
                .try_fold(0u128, |a, l| eb_add(a, u128::from(l.pledged_shares)))?;
            let pool_source = eb_mul(pool_shares, e.minor_units_per_share)?;
            let sponsor_source = eb_mul(sponsor_shares, e.minor_units_per_share)?;
            let mut payouts = vec![0; n];
            for i in 0..n {
                let active = eb_entitlement(&pool_terms.tranches[i], state.pool.active_units[i])?.0;
                let pending = state
                    .pool
                    .pending_deliveries
                    .iter()
                    .filter(|p| p.tranche == i && !p.shares_delivered)
                    .try_fold(0u128, |a, p| {
                        p.lot_shares
                            .iter()
                            .try_fold(a, |a, (_, q)| eb_add(a, u128::from(*q)))
                    })?;
                let previous = state.cumulative_dividends_minor_units_per_share[i];
                let cumulative = eb_add(previous, e.minor_units_per_share)?;
                let pass = match terms.dividend_rules[i] {
                    EbGameDividendRule::FullPassThrough => e.minor_units_per_share,
                    EbGameDividendRule::CumulativeExcess {
                        threshold_minor_units_per_share: h,
                    } => cumulative.saturating_sub(h) - previous.saturating_sub(h),
                    _ => 0,
                };
                payouts[i] = eb_mul(eb_add(u128::from(active), pending)?, pass)?;
                state.cumulative_dividends_minor_units_per_share[i] = cumulative;
            }
            let payout = payouts.iter().try_fold(0, |a, x| eb_add(a, *x))?;
            let short = payout.saturating_sub(pool_source);
            if short > 0
                && (!terms.fund_dividend_shortfall_from_sponsor
                    || short > state.pool.sponsor_free_cash_minor_units)
            {
                return Err(invalid("EB dividend entitlement lacks authorized funding"));
            }
            state.pool.sponsor_free_cash_minor_units -= short;
            state.dividend_receivables.push(EbGameDividendReceivable {
                event_index: index,
                pool_source_minor_units: pool_source,
                sponsor_source_minor_units: sponsor_source,
                funded_shortfall_minor_units: short,
                holder_cash_minor_units: payouts,
            });
        }
        if e.ex_date == date {
            for (i, rule) in terms.dividend_rules.iter().enumerate() {
                if *rule == EbGameDividendRule::ConversionPriceAdjust {
                    let amount = u64::try_from(e.minor_units_per_share)
                        .map_err(|_| invalid("EB strike adjustment overflow"))?;
                    state.exchange_prices_minor_units[i] = state.exchange_prices_minor_units[i]
                        .checked_sub(amount)
                        .filter(|k| *k > 0)
                        .ok_or_else(|| invalid("EB dividend exhausts conversion price"))?;
                    pool_terms.tranches[i].exchange_price_minor_units =
                        state.exchange_prices_minor_units[i];
                }
            }
        }
    }
    let mut remaining = Vec::new();
    for r in state.dividend_receivables.drain(..) {
        if terms.dividends[r.event_index].payment_date == date {
            let source = eb_add(r.pool_source_minor_units, r.funded_shortfall_minor_units)?;
            sources = eb_add(
                sources,
                eb_add(r.pool_source_minor_units, r.sponsor_source_minor_units)?,
            )?;
            let payout = r
                .holder_cash_minor_units
                .iter()
                .try_fold(0, |a, x| eb_add(a, *x))?;
            state.pool.collateral_cash_minor_units =
                eb_add(state.pool.collateral_cash_minor_units, source - payout)?;
            state.pool.sponsor_free_cash_minor_units = eb_add(
                state.pool.sponsor_free_cash_minor_units,
                r.sponsor_source_minor_units,
            )?;
            for (paid, p) in dividend_paid.iter_mut().zip(r.holder_cash_minor_units) {
                *paid = eb_add(*paid, p)?;
            }
        } else {
            remaining.push(r);
        }
    }
    state.dividend_receivables = remaining;
    let mut session = node.session.clone();
    state.pool.underlying_defaulted |= node.underlying_default;
    if state.pool.underlying_defaulted {
        session.stock_price = 0.0;
    }
    // Covenant history observes once, before discretionary replenishment.
    let (value, debt) = eb_coverage(
        &pool_terms,
        &state.pool,
        session.stock_price,
        &state.frozen_entitlements,
        &state.provisional_exchanges,
    )?;
    state
        .covenant_history
        .push(debt > 0.0 && value < pool_terms.maintenance_ratio * debt);
    if state.covenant_history.len() > terms.breach_window_sessions {
        state.covenant_history.remove(0);
    }
    let breach =
        state.covenant_history.iter().filter(|b| **b).count() >= terms.breach_required_sessions;
    if !state.pool.liquidation_started && breach && state.pool.cure_deadline.is_none() {
        state.pool.cure_deadline =
            Some(calendar.advance_business_days(date, pool_terms.cure_sessions)?);
        state.cure_notice_date = Some(date);
    }
    let mut cash_transfer = 0u128;
    let mut shares_transfer = 0u64;
    let mut fee = 0u128;
    match action {
        EbSponsorCureAction::Defer => {}
        EbSponsorCureAction::StrategicDefault => {
            if !terms.allow_strategic_default
                || debt == 0.0
                || !(breach || state.pool.cure_deadline.is_some() || node.issuer_default)
            {
                return Err(invalid("strategic default is not legally available"));
            }
            state.pool.liquidation_started = true;
        }
        EbSponsorCureAction::TopUp {
            cash_minor_units,
            share_lots,
            fee_minor_units,
        } => {
            let total = eb_add(*cash_minor_units, *fee_minor_units)?;
            if state.pool.liquidation_started
                || node.issuer_default
                || total > state.pool.sponsor_free_cash_minor_units
            {
                return Err(invalid("infeasible sponsor cash plan"));
            }
            let mut seen = std::collections::BTreeSet::new();
            for (id, q) in share_lots {
                if !seen.insert(id) {
                    return Err(invalid("duplicate sponsor source lot"));
                }
                let source = state
                    .unpledged_lots
                    .iter_mut()
                    .find(|l| l.id == *id)
                    .ok_or_else(|| invalid("unknown sponsor source lot"))?;
                if source.judicially_frozen
                    || !source.deliverable_on(date)
                    || *q > source.pledged_shares
                {
                    return Err(invalid("ineligible or insufficient sponsor source lot"));
                }
                let mut transfer = source.clone();
                transfer.pledged_shares = *q;
                source.pledged_shares -= *q;
                if let Some(target) = state.pool.lots.iter_mut().find(|l| l.id == *id) {
                    if target.unlock_date != transfer.unlock_date
                        || target.judicially_frozen != transfer.judicially_frozen
                        || target.covenant_weight != transfer.covenant_weight
                        || target.freeze_release_date != transfer.freeze_release_date
                    {
                        return Err(invalid("source/pledged lot attributes differ"));
                    }
                    target.pledged_shares = target
                        .pledged_shares
                        .checked_add(*q)
                        .ok_or_else(|| invalid("pledged share overflow"))?;
                } else {
                    state.pool.lots.push(transfer);
                }
                shares_transfer = shares_transfer
                    .checked_add(*q)
                    .ok_or_else(|| invalid("share topup overflow"))?;
            }
            state.pool.sponsor_free_cash_minor_units -= total;
            state.pool.collateral_cash_minor_units =
                eb_add(state.pool.collateral_cash_minor_units, *cash_minor_units)?;
            cash_transfer = *cash_minor_units;
            fee = *fee_minor_units;
        }
    }
    state.pool.liquidation_started |= node.issuer_default;
    let (value, debt) = eb_coverage(
        &pool_terms,
        &state.pool,
        session.stock_price,
        &state.frozen_entitlements,
        &state.provisional_exchanges,
    )?;
    if debt == 0.0 || value >= pool_terms.topup_target_ratio * debt {
        state.pool.cure_deadline = None;
        state.cure_notice_date = None;
    }
    if debt > 0.0
        && (value < pool_terms.liquidation_ratio * debt
            || state.pool.cure_deadline.is_some_and(|d| date >= d))
    {
        state.pool.liquidation_started = true;
    }
    let before = state.pool.clone();
    let (transition, overdue) = advance_eb_pool_core(
        &pool_terms,
        &state.pool,
        &session,
        &node.submissions,
        calendar,
        false,
        &state.frozen_entitlements,
        &state.provisional_exchanges,
        terms.settlement == EbGameSettlementConvention::AtomicAtDelivery,
    )?;
    for p in &transition.state.pending_deliveries {
        if !state.frozen_entitlements.iter().any(|f| f.matches(p)) {
            let (q, r) = eb_entitlement(&pool_terms.tranches[p.tranche], p.units)?;
            let f = EbFrozenExchangeEntitlement {
                tranche: p.tranche,
                units: p.units,
                lot_shares: p.lot_shares.clone(),
                delivery_date: p.delivery_date,
                exchange_price_minor_units: pool_terms.tranches[p.tranche]
                    .exchange_price_minor_units,
                original_shares: q,
                original_residual_minor_units: r,
            };
            if terms.settlement == EbGameSettlementConvention::AtomicAtDelivery
                && !p.shares_delivered
            {
                state.provisional_exchanges.push(f.clone());
            }
            state.frozen_entitlements.push(f);
        }
    }
    state.pool = transition.state.clone();
    state
        .frozen_entitlements
        .retain(|f| state.pool.pending_deliveries.iter().any(|p| f.matches(p)));
    state.provisional_exchanges.retain(|f| {
        state
            .pool
            .pending_deliveries
            .iter()
            .any(|p| f.matches(p) && !p.shares_delivered)
    });
    state.reserved_cash_minor_units = eb_reserved_cash(&state.pool)?;
    if state.pool.cure_deadline.is_none() {
        state.cure_notice_date = None;
    }
    // The common core may fund new residuals from explicitly debited free cash.
    let core_transfer =
        before.sponsor_free_cash_minor_units - state.pool.sponsor_free_cash_minor_units;
    cash_transfer = eb_add(cash_transfer, core_transfer)?;
    eb_game_terms(terms, &state)?;
    Ok(EbGamePoolTransition {
        state,
        pool_transition: transition,
        dividend_cash_by_tranche_minor_units: dividend_paid,
        dividend_source_minor_units: sources,
        overdue_shares_delivered_by_tranche: overdue,
        sponsor_fee_minor_units: fee,
        sponsor_cash_transferred_minor_units: cash_transfer,
        sponsor_shares_transferred: shares_transfer,
    })
}

#[derive(Clone)]
struct EbGameValue {
    holders: Vec<f64>,
    sponsor: f64,
    topup: f64,
    delayed: f64,
    shortfall: f64,
    action: EbSponsorCureAction,
    submissions: Vec<EbExchangeSubmission>,
}
struct EbGameSolver<'a> {
    config: &'a EbTopupDividendGameConfig,
    nodes: &'a [EbPoolScenarioNode],
    market: &'a ConvertibleMarketSnapshot,
    calendar: &'a crate::ChinaExchangeCalendar,
    count: usize,
    residual: f64,
}
impl EbGameSolver<'_> {
    fn tick(&mut self) -> Result<(), CbPricingError> {
        self.count += 1;
        if self.count > self.config.max_joint_states {
            return Err(CbPricingError::ResourceLimit(
                "EB finite game budget".into(),
            ));
        }
        Ok(())
    }
    fn finish(
        &mut self,
        index: usize,
        state: &EbGamePoolState,
        action: &EbSponsorCureAction,
        submissions: Vec<EbExchangeSubmission>,
        depth: usize,
    ) -> Result<EbGameValue, CbPricingError> {
        self.tick()?;
        let mut node = self.nodes[index].clone();
        node.submissions = submissions.clone();
        let transition =
            advance_eb_pool_with_action(self.config, state, &node, action, self.calendar)?;
        let stock = if transition.state.pool.underlying_defaulted {
            0.0
        } else {
            node.session.stock_price
        };
        let mut value = EbGameValue {
            holders: transition
                .pool_transition
                .cash_paid_by_tranche
                .iter()
                .zip(&transition.pool_transition.shares_delivered_by_tranche)
                .zip(&transition.dividend_cash_by_tranche_minor_units)
                .map(|((c, q), d)| c + *q as f64 * stock + *d as f64 / 100.0)
                .collect(),
            sponsor: 0.0,
            topup: transition.sponsor_cash_transferred_minor_units as f64 / 100.0
                + transition.sponsor_shares_transferred as f64 * stock,
            delayed: transition
                .overdue_shares_delivered_by_tranche
                .iter()
                .map(|q| *q as f64 * stock)
                .sum(),
            shortfall: f64::from(
                transition
                    .pool_transition
                    .rejected_units_by_tranche
                    .iter()
                    .any(|q| *q > 0),
            ),
            action: action.clone(),
            submissions,
        };
        if node.successors.is_empty() {
            let st = &transition.state;
            let pool = &st.pool;
            if pool.active_units.iter().any(|u| *u > 0)
                || !pool.pending_deliveries.is_empty()
                || !st.dividend_receivables.is_empty()
                || pool.lots.iter().any(|l| {
                    l.pledged_shares > 0 && !l.saleable_on(node.session.date) && stock > 0.0
                })
                || pool.liquidation_claims_minor_units.iter().any(|c| *c > 0)
                    && (pool.collateral_cash_minor_units > 0
                        || pool
                            .lots
                            .iter()
                            .any(|l| l.pledged_shares > 0 && stock > 0.0))
            {
                return Err(CbPricingError::UnsupportedClause(
                    "EB game needs the full realization/dividend tail".into(),
                ));
            }
            value.sponsor = pool.sponsor_free_cash_minor_units as f64 / 100.0
                + st.unpledged_lots
                    .iter()
                    .map(|l| l.pledged_shares as f64 * stock)
                    .sum::<f64>()
                + pool.collateral_cash_minor_units as f64 / 100.0
                + pool
                    .lots
                    .iter()
                    .map(|l| l.pledged_shares as f64 * stock)
                    .sum::<f64>();
        }
        for (next, p) in node.successors {
            if p == 0.0 {
                continue;
            }
            let df = self.market.discount_factor(
                (self.nodes[next].session.date - self.market.valuation_date) as f64 / 365.0,
            ) / self
                .market
                .discount_factor((node.session.date - self.market.valuation_date) as f64 / 365.0);
            let child = self.visit(next, &transition.state, depth + 1)?;
            for (v, c) in value.holders.iter_mut().zip(child.holders) {
                *v += p * df * c;
            }
            value.sponsor += p * df * child.sponsor;
            value.topup += p * df * child.topup;
            value.delayed += p * df * child.delayed;
            if value.shortfall != 1.0 {
                value.shortfall += p * child.shortfall;
            }
        }
        Ok(value)
    }
    fn holders(
        &mut self,
        index: usize,
        state: &EbGamePoolState,
        action: &EbSponsorCureAction,
        rank: usize,
        submissions: Vec<EbExchangeSubmission>,
        depth: usize,
    ) -> Result<EbGameValue, CbPricingError> {
        self.tick()?;
        if self.config.holder_submission_choices.is_empty() {
            return self.finish(
                index,
                state,
                action,
                self.nodes[index].submissions.clone(),
                depth,
            );
        }
        if rank == self.config.holder_move_order.len() {
            return self.finish(index, state, action, submissions, depth);
        }
        let i = self.config.holder_move_order[rank];
        let mut values = Vec::new();
        for units in self.config.holder_submission_choices[i].clone() {
            if units > state.pool.active_units[i] {
                continue;
            }
            let mut subs = submissions.clone();
            if units > 0 {
                subs.push(EbExchangeSubmission {
                    date: self.nodes[index].session.date,
                    sequence: rank as u64,
                    tranche: i,
                    units,
                });
            }
            values.push(self.holders(index, state, action, rank + 1, subs, depth)?);
        }
        let best = values
            .iter()
            .enumerate()
            .max_by(|(ia, a), (ib, b)| {
                a.holders[i]
                    .total_cmp(&b.holders[i])
                    .then_with(|| ib.cmp(ia))
            })
            .map(|(i, _)| i)
            .ok_or_else(|| invalid("empty EB holder feasible grid"))?;
        for v in &values {
            self.residual = self
                .residual
                .max((v.holders[i] - values[best].holders[i]).max(0.0));
        }
        Ok(values.swap_remove(best))
    }
    fn visit(
        &mut self,
        index: usize,
        state: &EbGamePoolState,
        depth: usize,
    ) -> Result<EbGameValue, CbPricingError> {
        self.tick()?;
        if depth > 128 {
            return Err(CbPricingError::ResourceLimit("EB finite game depth".into()));
        }
        let mut common = self.nodes[index].clone();
        common.submissions.clear();
        advance_eb_pool_with_action(
            self.config,
            state,
            &common,
            &EbSponsorCureAction::Defer,
            self.calendar,
        )?;
        let mut values = Vec::new();
        for action in self.config.sponsor_actions.clone() {
            // Probe feasibility only, not continuation errors. A missing tail is
            // an invalid game, not a strategy that may be silently discarded.
            let mut probe = self.nodes[index].clone();
            probe.submissions.clear();
            match advance_eb_pool_with_action(self.config, state, &probe, &action, self.calendar) {
                Ok(_) => values.push(self.holders(index, state, &action, 0, vec![], depth)?),
                Err(CbPricingError::InvalidInput(_)) => continue,
                Err(e) => return Err(e),
            }
        }
        let best = values
            .iter()
            .enumerate()
            .max_by(|(ia, a), (ib, b)| a.sponsor.total_cmp(&b.sponsor).then_with(|| ib.cmp(ia)))
            .map(|(i, _)| i)
            .ok_or_else(|| invalid("no feasible EB sponsor action"))?;
        for v in &values {
            self.residual = self
                .residual
                .max((v.sponsor - values[best].sponsor).max(0.0));
        }
        Ok(values.swap_remove(best))
    }
}

/// Finite sequential sponsor/holder game on a common branching conditional law.
/// Fees are debited once; top-ups are wealth transfers, not an additional expense.
pub fn solve_eb_topup_dividend_game(
    contracts: &[ResolvedConvertibleBond],
    market: &ConvertibleMarketSnapshot,
    config: &EbTopupDividendGameConfig,
    scenario_nodes: &[EbPoolScenarioNode],
) -> Result<EbTopupDividendGameReport, CbPricingError> {
    eb_validate_pricing(contracts, market, &config.pool, scenario_nodes)?;
    eb_game_terms(config, &config.initial)?;
    for (c, rule) in contracts.iter().zip(&config.dividend_rules) {
        if *rule == EbGameDividendRule::ConversionPriceAdjust
            && !config.dividends.is_empty()
            && c.spec.spec.conversion.exchangeable_dividend_rule
                != crate::ExchangeableDividendRule::AdditiveConversionPrice
        {
            return Err(invalid(
                "EB game additive dividend adjustment must match the contract",
            ));
        }
    }
    let n = config.pool.tranches.len();
    if !config.holder_submission_choices.is_empty() {
        let unique = config
            .holder_move_order
            .iter()
            .copied()
            .collect::<std::collections::BTreeSet<_>>();
        if config.holder_submission_choices.len() != n
            || config
                .holder_submission_choices
                .iter()
                .any(|v| v.is_empty() || v.len() > 64 || !v.contains(&0))
            || config.holder_move_order.len() != n
            || unique.len() != n
            || config.holder_move_order.iter().any(|i| *i >= n)
        {
            return Err(invalid("invalid EB sequential holder grids/ranks"));
        }
    }
    let mut solver = EbGameSolver {
        config,
        nodes: scenario_nodes,
        market,
        calendar: &contracts[0].calendar,
        count: 0,
        residual: 0.0,
    };
    let value = solver.visit(0, &config.initial, 0)?;
    finite(&value.holders)?;
    finite(&[value.sponsor, value.topup, value.delayed, value.shortfall])?;
    Ok(EbTopupDividendGameReport {
        price_per_unit_by_tranche: value
            .holders
            .iter()
            .zip(&config.pool.tranches)
            .map(|(v, t)| v / t.units as f64)
            .collect(),
        sponsor_wealth: value.sponsor,
        initial_sponsor_action: value.action,
        initial_holder_submissions: value.submissions,
        expected_topup_value: value.topup,
        delayed_frozen_recovery_value: value.delayed,
        exchange_shortfall_probability: value.shortfall,
        joint_state_count: solver.count,
        maximum_unilateral_deviation_residual: solver.residual,
    })
}

fn eb_check_cure_edge(state: &EbPledgePoolState, next: Date) -> Result<(), CbPricingError> {
    if let (Some(previous), Some(deadline)) = (state.last_session, state.cure_deadline)
        && previous < deadline
        && deadline < next
        && (!state.pending_deliveries.is_empty() || state.active_units.iter().any(|q| *q > 0))
    {
        return Err(invalid("EB scenario skips a live cure deadline"));
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EbShareSlice {
    pub slice_id: String,
    pub lot_id: String,
    pub share_start: i64,
    pub share_end: i64,
    pub restricted_until: Option<Date>,
    pub pledge_registration_rank: u32,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EbJudicialOrderKind {
    EffectiveFreeze,
    WaitingFreeze { queue_order: u32 },
    JudicialMark { disposal_authorized: bool },
    SalePermittedWithControlledProceeds,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EbJudicialExpiryRule {
    Never,
    Through(Date),
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EbJudicialOrder {
    pub order_id: String,
    pub slice_id: String,
    pub share_range: (i64, i64),
    pub creditor_id: String,
    pub kind: EbJudicialOrderKind,
    pub claim_cap_fen: u128,
    pub freezes_fruits: bool,
    pub pledgee_priority_recognized: bool,
    pub expiry: EbJudicialExpiryRule,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EbJudicialLegalEvent {
    Issue(EbJudicialOrder),
    Release {
        order_id: String,
        share_range: (i64, i64),
    },
    Renew {
        order_id: String,
        expiry: EbJudicialExpiryRule,
    },
    AuthorizeDisposal {
        order_id: String,
        pledgee_priority_recognized: bool,
    },
    ReleaseControlledCash {
        cash_id: String,
    },
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EbCourtControlledCash {
    pub cash_id: String,
    pub order_id: String,
    pub controlled_proceeds_fen: u128,
    /// Earliest court-authorized release; an explicit release instruction is required.
    pub settlement_date: Date,
    pub creditor_id: String,
    pub claim_cap_fen: u128,
    pub pledgee_priority_recognized: bool,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EbJudicialAuctionBid {
    pub bidder_id: String,
    pub quantity: u64,
    pub price_fen: u128,
    pub funded_cash_fen: u128,
    pub pays_on_settlement: bool,
}
/// Atomic auction batch: title/cash settle only if every winning bid pays.
/// A failed batch leaves property in the pool for a later executable auction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EbJudicialAuctionReceivable {
    pub auction_id: String,
    pub slice_id: String,
    pub quantity: u64,
    pub gross_fen: u128,
    pub cost_fen: u128,
    pub settlement_date: Date,
    pub court_release_date: Date,
    pub will_settle: bool,
    pub controlling_order: Option<EbJudicialOrder>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EbRolloverFacilityKind {
    Rollover,
    Refinancing,
}
#[derive(Clone, Debug, PartialEq)]
pub struct EbRolloverFacilityOffer {
    pub offer_id: String,
    pub lender_id: String,
    pub tranche: usize,
    pub kind: EbRolloverFacilityKind,
    pub advance_fen: u128,
    pub repayment_fen: u128,
    /// External arrangement expense, not an additional lender repayment.
    pub fee_fen: u128,
    pub max_ltv: f64,
    pub spread_bps: u32,
    pub new_maturity: Date,
    pub waterfall_rank: u16,
}
#[derive(Clone, Debug, PartialEq)]
pub struct EbJudicialFreezeRolloverState {
    pub pool: EbGamePoolState,
    pub tranches: Vec<EbTrancheTerms>,
    /// One slice per pool lot, in the same order. Zero-length consumed slices remain
    /// as stable references; orders on them cannot create physical inventory.
    pub slices: Vec<EbShareSlice>,
    pub orders: Vec<EbJudicialOrder>,
    pub court_cash: Vec<EbCourtControlledCash>,
    pub auction_receivables: Vec<EbJudicialAuctionReceivable>,
    pub lender_cash_fen: std::collections::BTreeMap<String, u128>,
    pub refinancing_lenders: std::collections::BTreeMap<usize, String>,
    pub competing_creditor_recoveries_fen: std::collections::BTreeMap<String, u128>,
    pub order_recoveries_fen: std::collections::BTreeMap<String, u128>,
    pub paid_by_tranche_fen: Vec<u128>,
    pub rolls: usize,
}
impl EbJudicialFreezeRolloverState {
    pub fn from_pool(config: &EbTopupDividendGameConfig) -> Result<Self, CbPricingError> {
        let mut slices = Vec::new();
        for l in &config.initial.pool.lots {
            if l.judicially_frozen {
                return Err(invalid(
                    "identified judicial state requires orders, not an ambiguous initial freeze bit",
                ));
            }
            slices.push(EbShareSlice {
                slice_id: l.id.clone(),
                lot_id: l.id.clone(),
                share_start: 0,
                share_end: i64::try_from(l.pledged_shares)
                    .map_err(|_| invalid("judicial range overflow"))?,
                restricted_until: l.unlock_date,
                pledge_registration_rank: 0,
            });
        }
        Ok(Self {
            pool: config.initial.clone(),
            tranches: config.pool.tranches.clone(),
            slices,
            orders: Vec::new(),
            court_cash: Vec::new(),
            auction_receivables: Vec::new(),
            lender_cash_fen: Default::default(),
            refinancing_lenders: Default::default(),
            competing_creditor_recoveries_fen: Default::default(),
            order_recoveries_fen: Default::default(),
            paid_by_tranche_fen: vec![0; config.pool.tranches.len()],
            rolls: 0,
        })
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct EbJudicialFreezeRolloverTerms {
    pub pool: EbTopupDividendGameConfig,
    pub max_slices: usize,
    pub max_rolls: usize,
    pub max_explored_states: usize,
}
#[derive(Clone, Debug, PartialEq)]
pub struct EbJudicialFreezeRolloverNode {
    pub pool_node: EbPoolScenarioNode,
    pub legal_events: Vec<EbJudicialLegalEvent>,
    pub auction_bids: Vec<EbJudicialAuctionBid>,
    pub auction_settlement_date: Date,
    pub court_release_date: Date,
    pub authorized_disposal_cost_fen: u128,
    pub rollover_market_open: bool,
    pub facility_offers: Vec<EbRolloverFacilityOffer>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct EbJudicialFreezeRolloverAction {
    pub action_id: String,
    pub cure: EbSponsorCureAction,
    /// One authorized uniform-price auction per close; zero means no disposal.
    pub disposal_slice_id: Option<String>,
    pub disposal_quantity: u64,
    pub reserve_price_fen: u128,
    pub facility_offer_id: Option<String>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct EbJudicialFreezeRolloverTransition {
    pub state: EbJudicialFreezeRolloverState,
    pub pool_transition: EbGamePoolTransition,
    pub auction_fills: Vec<(String, u64)>,
    pub settled_auction_fen: u128,
    pub auction_costs_fen: u128,
    pub refinanced_principal_fen: u128,
    pub financing_fees_fen: u128,
    pub promoted_shares: u64,
    pub cash_conservation_residual_fen: i128,
    pub share_conservation_residual: i128,
    pub debt_conservation_residual_fen: i128,
}
fn judicial_total_cash(s: &EbJudicialFreezeRolloverState) -> Result<u128, CbPricingError> {
    let mut cash = eb_add(
        s.pool.pool.collateral_cash_minor_units,
        s.pool.pool.sponsor_free_cash_minor_units,
    )?;
    for c in &s.court_cash {
        cash = eb_add(cash, c.controlled_proceeds_fen)?;
    }
    for c in s
        .lender_cash_fen
        .values()
        .chain(s.competing_creditor_recoveries_fen.values())
        .chain(&s.paid_by_tranche_fen)
    {
        cash = eb_add(cash, *c)?;
    }
    // Record-date dividend prefunding remains an asset until the payment phase.
    for r in &s.pool.dividend_receivables {
        cash = eb_add(cash, r.funded_shortfall_minor_units)?;
    }
    Ok(cash)
}
fn judicial_claims(s: &EbJudicialFreezeRolloverState) -> Result<u128, CbPricingError> {
    let mut total = 0;
    for (i, t) in s.tranches.iter().enumerate() {
        total = eb_add(
            total,
            eb_add(
                eb_mul(
                    u128::from(s.pool.pool.active_units[i]),
                    t.principal_minor_units,
                )?,
                s.pool.pool.liquidation_claims_minor_units[i],
            )?,
        )?;
    }
    for p in &s.pool.pool.pending_deliveries {
        if !p.shares_delivered {
            let f = s
                .pool
                .frozen_entitlements
                .iter()
                .find(|f| f.matches(p))
                .ok_or_else(|| invalid("missing frozen claim basis"))?;
            let shares = p
                .lot_shares
                .iter()
                .try_fold(0, |a, (_, q)| eb_add(a, u128::from(*q)))?;
            total = eb_add(
                total,
                eb_mul(shares, u128::from(f.exchange_price_minor_units))?,
            )?;
        }
        if !p.residual_paid {
            total = eb_add(total, p.residual_minor_units)?;
        }
    }
    Ok(total)
}
fn judicial_validate(s: &EbJudicialFreezeRolloverState, max: usize) -> Result<(), CbPricingError> {
    if s.slices.len() != s.pool.pool.lots.len()
        || s.slices.len() > max
        || s.pool.pool.active_units.len() != s.tranches.len()
        || s.pool.pool.liquidation_claims_minor_units.len() != s.tranches.len()
        || s.pool.exchange_prices_minor_units.len() != s.tranches.len()
        || s.paid_by_tranche_fen.len() != s.tranches.len()
    {
        return Err(invalid("judicial slice/claim shape"));
    }
    let mut ids = std::collections::BTreeSet::new();
    for (i, slice) in s.slices.iter().enumerate() {
        if slice.slice_id.is_empty()
            || !ids.insert(&slice.slice_id)
            || slice.share_start < 0
            || slice.share_end < slice.share_start
            || (slice.share_end - slice.share_start) as u64 != s.pool.pool.lots[i].pledged_shares
            || s.slices[..i].iter().any(|p| {
                p.lot_id == slice.lot_id
                    && p.share_start < slice.share_end
                    && slice.share_start < p.share_end
            })
        {
            return Err(invalid("invalid/overlapping judicial property ranges"));
        }
    }
    for (i, o) in s.orders.iter().enumerate() {
        if o.order_id.is_empty()
            || o.creditor_id.is_empty()
            || o.share_range.0 < 0
            || o.share_range.0 >= o.share_range.1
            || !s.slices.iter().any(|p| {
                p.slice_id == o.slice_id
                    && p.share_start <= o.share_range.0
                    && p.share_end >= o.share_range.1
            })
            || s.orders[..i].iter().any(|p| {
                p.order_id == o.order_id
                    && p.slice_id == o.slice_id
                    && p.share_range.0 < o.share_range.1
                    && o.share_range.0 < p.share_range.1
            })
        {
            return Err(invalid("invalid/duplicate judicial order scope"));
        }
    }
    Ok(())
}
// Split physical property and remap every pending/frozen/provisional claim in the
// same transaction. Waiting quantities are attributes, never extra shares.
fn judicial_split(
    s: &mut EbJudicialFreezeRolloverState,
    slice_id: &str,
    cuts: &[i64],
    max: usize,
) -> Result<(), CbPricingError> {
    let index = s
        .slices
        .iter()
        .position(|x| x.slice_id == slice_id)
        .ok_or_else(|| invalid("unknown judicial slice"))?;
    let original = s.slices[index].clone();
    let mut bounds = vec![original.share_start, original.share_end];
    bounds.extend(
        cuts.iter()
            .copied()
            .filter(|x| *x > original.share_start && *x < original.share_end),
    );
    bounds.sort_unstable();
    bounds.dedup();
    if bounds.len() <= 2 {
        return Ok(());
    }
    if s.auction_receivables.iter().any(|a| a.slice_id == slice_id) {
        return Err(invalid(
            "cannot repartition property awaiting auction title settlement",
        ));
    }
    let count = bounds.len() - 1;
    if s.slices.len() + count - 1 > max {
        return Err(CbPricingError::ResourceLimit(
            "judicial slice budget".into(),
        ));
    }
    let old_pending = s.pool.pool.pending_deliveries.clone();
    let mut fragments = Vec::new();
    let mut lots = Vec::new();
    for w in bounds.windows(2) {
        let mut f = original.clone();
        f.share_start = w[0];
        f.share_end = w[1];
        f.slice_id = format!("{}@{}:{}", original.lot_id, w[0], w[1]);
        let mut lot = s.pool.pool.lots[index].clone();
        lot.id = f.slice_id.clone();
        lot.pledged_shares = (w[1] - w[0]) as u64;
        lot.reserved_shares = 0;
        fragments.push(f);
        lots.push(lot);
    }
    let mut free = lots.iter().map(|l| l.pledged_shares).collect::<Vec<_>>();
    for p in &mut s.pool.pool.pending_deliveries {
        let mut mapped = Vec::new();
        for &(old, q) in &p.lot_shares {
            if old < index {
                mapped.push((old, q));
            } else if old > index {
                mapped.push((old + count - 1, q));
            } else if p.shares_delivered {
                mapped.push((index, q)); // Historical title is not a fresh physical reservation.
            } else {
                let mut left = q;
                for (k, available) in free.iter_mut().enumerate() {
                    let take = left.min(*available);
                    left -= take;
                    *available -= take;
                    if take > 0 {
                        mapped.push((index + k, take));
                        lots[k].reserved_shares += take;
                    }
                }
                if left != 0 {
                    return Err(invalid("judicial reservation partition overflow"));
                }
            }
        }
        p.lot_shares = mapped;
    }
    for f in s
        .pool
        .frozen_entitlements
        .iter_mut()
        .chain(&mut s.pool.provisional_exchanges)
    {
        let i = old_pending
            .iter()
            .position(|p| f.matches(p))
            .ok_or_else(|| invalid("lost judicial pending claim"))?;
        f.lot_shares = s.pool.pool.pending_deliveries[i].lot_shares.clone();
    }
    let mut orders = Vec::new();
    for o in s.orders.drain(..) {
        if o.slice_id != slice_id {
            orders.push(o);
            continue;
        }
        for f in &fragments {
            let start = o.share_range.0.max(f.share_start);
            let end = o.share_range.1.min(f.share_end);
            if start < end {
                let mut part = o.clone();
                part.slice_id = f.slice_id.clone();
                part.share_range = (start, end);
                orders.push(part);
            }
        }
    }
    s.orders = orders;
    s.slices.splice(index..=index, fragments);
    s.pool.pool.lots.splice(index..=index, lots);
    Ok(())
}
fn judicial_promote(s: &mut EbJudicialFreezeRolloverState) -> Result<u64, CbPricingError> {
    let mut promoted = 0u64;
    for slice in &s.slices {
        let active = s
            .orders
            .iter()
            .filter(|o| {
                o.slice_id == slice.slice_id && o.kind == EbJudicialOrderKind::EffectiveFreeze
            })
            .count();
        if active > 1 {
            return Err(invalid(
                "multiple effective freezes on one property interval",
            ));
        }
        if active == 0 {
            let first = s
                .orders
                .iter()
                .enumerate()
                .filter_map(|(i, o)| {
                    if o.slice_id != slice.slice_id {
                        return None;
                    }
                    if let EbJudicialOrderKind::WaitingFreeze { queue_order } = o.kind {
                        Some((queue_order, o.order_id.clone(), i))
                    } else {
                        None
                    }
                })
                .min();
            if let Some((_, _, i)) = first {
                s.orders[i].kind = EbJudicialOrderKind::EffectiveFreeze;
                promoted = promoted
                    .checked_add((slice.share_end - slice.share_start) as u64)
                    .ok_or_else(|| invalid("promotion overflow"))?;
            }
        }
    }
    Ok(promoted)
}
fn judicial_settle_auctions(
    s: &mut EbJudicialFreezeRolloverState,
    date: Date,
) -> Result<(u128, u128, u64), CbPricingError> {
    let mut proceeds = 0;
    let mut costs = 0;
    let mut shares = 0u64;
    let pending = std::mem::take(&mut s.auction_receivables);
    for a in pending {
        if a.settlement_date > date {
            s.auction_receivables.push(a);
            continue;
        }
        if !a.will_settle {
            continue;
        }
        let i = s
            .slices
            .iter()
            .position(|p| p.slice_id == a.slice_id)
            .ok_or_else(|| invalid("auction lost property"))?;
        if a.quantity > s.pool.pool.lots[i].pledged_shares - s.pool.pool.lots[i].reserved_shares {
            return Err(invalid("auction overlaps protected property"));
        }
        s.pool.pool.lots[i].pledged_shares -= a.quantity;
        s.slices[i].share_end -= a.quantity as i64;
        for o in &mut s.orders {
            if o.slice_id == a.slice_id {
                o.share_range.1 = o.share_range.1.min(s.slices[i].share_end);
            }
        }
        s.orders.retain(|o| o.share_range.0 < o.share_range.1);
        shares = shares
            .checked_add(a.quantity)
            .ok_or_else(|| invalid("auction shares overflow"))?;
        proceeds = eb_add(proceeds, a.gross_fen)?;
        costs = eb_add(costs, a.cost_fen)?;
        let net = a.gross_fen - a.cost_fen;
        if let Some(o) = a.controlling_order {
            s.court_cash.push(EbCourtControlledCash {
                cash_id: a.auction_id,
                order_id: o.order_id,
                controlled_proceeds_fen: net,
                settlement_date: a.court_release_date,
                creditor_id: o.creditor_id,
                claim_cap_fen: o.claim_cap_fen,
                pledgee_priority_recognized: o.pledgee_priority_recognized,
            });
        } else {
            s.pool.pool.collateral_cash_minor_units =
                eb_add(s.pool.pool.collateral_cash_minor_units, net)?;
        }
    }
    Ok((proceeds, costs, shares))
}
fn judicial_terms(
    terms: &EbJudicialFreezeRolloverTerms,
    s: &EbJudicialFreezeRolloverState,
) -> EbTopupDividendGameConfig {
    let mut cfg = terms.pool.clone();
    cfg.pool.tranches = s.tranches.clone();
    cfg.dividend_rules
        .resize(s.tranches.len(), EbGameDividendRule::EscrowRetention);
    cfg
}
/// Identified legal instructions precede promotion, funding, reservations and the
/// common EB atomic-settlement barrier. Auctions create receivables, not cash.
pub fn advance_eb_judicial_freeze_rollover_state(
    terms: &EbJudicialFreezeRolloverTerms,
    input: &EbJudicialFreezeRolloverState,
    node: &EbJudicialFreezeRolloverNode,
    action: &EbJudicialFreezeRolloverAction,
    calendar: &crate::ChinaExchangeCalendar,
) -> Result<EbJudicialFreezeRolloverTransition, CbPricingError> {
    judicial_validate(input, terms.max_slices)?;
    eb_game_terms(&judicial_terms(terms, input), &input.pool)?;
    let date = node.pool_node.session.date;
    eb_check_cure_edge(&input.pool.pool, date)?;
    if !terms.pool.pool.legal_events.is_empty() {
        return Err(invalid(
            "identified judicial kernel does not mix unnamed legal freezes",
        ));
    }
    if let EbSponsorCureAction::TopUp { share_lots, .. } = &action.cure
        && !share_lots.is_empty()
    {
        return Err(invalid(
            "judicial share topups require pre-identified property slices",
        ));
    }
    if let Some(last) = input.pool.pool.last_session {
        if date <= last
            || input
                .auction_receivables
                .iter()
                .any(|a| last < a.settlement_date && a.settlement_date < date)
            || input.orders.iter().any(|o| match o.expiry {
                EbJudicialExpiryRule::Never => false,
                EbJudicialExpiryRule::Through(d) => calendar
                    .advance_business_days(d, 1)
                    .is_ok_and(|e| last < e && e < date),
            })
        {
            return Err(invalid(
                "judicial scenario skips an expiry/auction settlement",
            ));
        }
    }
    let mut state = input.clone();
    let scopes = state
        .slices
        .iter()
        .map(|slice| {
            let cuts = state
                .orders
                .iter()
                .filter(|o| o.slice_id == slice.slice_id)
                .flat_map(|o| [o.share_range.0, o.share_range.1])
                .collect::<Vec<_>>();
            (slice.slice_id.clone(), cuts)
        })
        .collect::<Vec<_>>();
    for (id, cuts) in scopes {
        if !cuts.is_empty() {
            judicial_split(&mut state, &id, &cuts, terms.max_slices)?;
        }
    }
    let cash_before = judicial_total_cash(&state)?;
    let debt_before = judicial_claims(&state)?;
    let shares_before = state
        .pool
        .pool
        .lots
        .iter()
        .try_fold(0u128, |a, l| eb_add(a, u128::from(l.pledged_shares)))?;
    // Renewals are effective court instructions, never sponsor choices.
    for e in &node.legal_events {
        if let EbJudicialLegalEvent::Renew { order_id, expiry } = e {
            let mut found = false;
            for o in &mut state.orders {
                if o.order_id == *order_id {
                    o.expiry = *expiry;
                    found = true;
                }
            }
            if !found {
                return Err(invalid("renewal names unknown order"));
            }
        }
    }
    state.orders.retain(|o| match o.expiry {
        EbJudicialExpiryRule::Never => true,
        EbJudicialExpiryRule::Through(d) => date <= d,
    });
    for event in &node.legal_events {
        match event {
            EbJudicialLegalEvent::Issue(order) => {
                if state.orders.iter().any(|o| o.order_id == order.order_id) {
                    return Err(invalid("duplicate issued judicial order identity"));
                }
                let lot_id = state
                    .slices
                    .iter()
                    .find(|s| s.slice_id == order.slice_id)
                    .map(|s| s.lot_id.clone())
                    .or_else(|| {
                        state
                            .slices
                            .iter()
                            .find(|s| s.lot_id == order.slice_id)
                            .map(|s| s.lot_id.clone())
                    })
                    .ok_or_else(|| invalid("order names unknown slice/physical lot"))?;
                let targets = state
                    .slices
                    .iter()
                    .filter(|s| {
                        s.lot_id == lot_id
                            && s.share_start < order.share_range.1
                            && order.share_range.0 < s.share_end
                    })
                    .map(|s| s.slice_id.clone())
                    .collect::<Vec<_>>();
                let covered = state
                    .slices
                    .iter()
                    .filter(|s| targets.contains(&s.slice_id))
                    .map(|s| {
                        s.share_end.min(order.share_range.1)
                            - s.share_start.max(order.share_range.0)
                    })
                    .sum::<i64>();
                if order.share_range.0 < 0
                    || order.share_range.1 <= order.share_range.0
                    || covered != order.share_range.1 - order.share_range.0
                {
                    return Err(invalid(
                        "judicial order exceeds remaining physical property",
                    ));
                }
                for id in targets {
                    judicial_split(
                        &mut state,
                        &id,
                        &[order.share_range.0, order.share_range.1],
                        terms.max_slices,
                    )?;
                }
                for s in &state.slices {
                    if s.lot_id == lot_id
                        && s.share_start >= order.share_range.0
                        && s.share_end <= order.share_range.1
                        && s.share_end > s.share_start
                    {
                        let mut part = order.clone();
                        part.slice_id = s.slice_id.clone();
                        part.share_range = (s.share_start, s.share_end);
                        state.orders.push(part);
                    }
                }
            }
            EbJudicialLegalEvent::Release {
                order_id,
                share_range,
            } => {
                if share_range.0 >= share_range.1 {
                    return Err(invalid("empty judicial release scope"));
                }
                let scopes = state
                    .orders
                    .iter()
                    .filter(|o| {
                        o.order_id == *order_id
                            && o.share_range.0 < share_range.1
                            && share_range.0 < o.share_range.1
                    })
                    .map(|o| o.slice_id.clone())
                    .collect::<Vec<_>>();
                if scopes.is_empty() {
                    return Err(invalid("release names no live order scope"));
                }
                for id in scopes {
                    judicial_split(
                        &mut state,
                        &id,
                        &[share_range.0, share_range.1],
                        terms.max_slices,
                    )?;
                }
                state.orders.retain(|o| {
                    !(o.order_id == *order_id
                        && o.share_range.0 >= share_range.0
                        && o.share_range.1 <= share_range.1)
                });
            }
            EbJudicialLegalEvent::AuthorizeDisposal {
                order_id,
                pledgee_priority_recognized,
            } => {
                let mut found = false;
                for o in &mut state.orders {
                    if o.order_id == *order_id {
                        found = true;
                        o.kind = EbJudicialOrderKind::SalePermittedWithControlledProceeds;
                        o.pledgee_priority_recognized = *pledgee_priority_recognized;
                    }
                }
                if !found {
                    return Err(invalid("disposal authorization names unknown order"));
                }
            }
            _ => {}
        }
    }
    let promoted = judicial_promote(&mut state)?;
    let (mut proceeds, mut costs, mut auctioned) = judicial_settle_auctions(&mut state, date)?;
    let mut fills = Vec::new();
    if action.disposal_quantity > 0 {
        let id = action
            .disposal_slice_id
            .as_ref()
            .ok_or_else(|| invalid("disposal needs identified property"))?;
        let i = state
            .slices
            .iter()
            .position(|s| s.slice_id == *id)
            .ok_or_else(|| invalid("unknown disposal slice"))?;
        let slice = &state.slices[i];
        let lot = &state.pool.pool.lots[i];
        if slice.restricted_until.is_some_and(|d| date < d)
            || action.disposal_quantity > lot.pledged_shares - lot.reserved_shares
            || state.auction_receivables.iter().any(|a| a.slice_id == *id)
            || node.auction_settlement_date < date
            || node.court_release_date < node.auction_settlement_date
        {
            return Err(invalid(
                "disposal is restricted, reserved or has invalid settlement clocks",
            ));
        }
        let controls = state
            .orders
            .iter()
            .filter(|o| o.slice_id == *id)
            .collect::<Vec<_>>();
        if controls.iter().any(|o| {
            matches!(
                o.kind,
                EbJudicialOrderKind::EffectiveFreeze
                    | EbJudicialOrderKind::JudicialMark {
                        disposal_authorized: false
                    }
            )
        }) {
            return Err(invalid(
                "court has not authorized disposal of this interval",
            ));
        }
        let authorized = controls
            .iter()
            .filter(|o| {
                matches!(
                    o.kind,
                    EbJudicialOrderKind::SalePermittedWithControlledProceeds
                        | EbJudicialOrderKind::JudicialMark {
                            disposal_authorized: true
                        }
                )
            })
            .collect::<Vec<_>>();
        if authorized.len() > 1 || (!controls.is_empty() && authorized.is_empty()) {
            return Err(invalid(
                "disposal requires one resolved controlling-proceeds instruction",
            ));
        }
        let controlling = authorized.first().map(|o| (**o).clone());
        let mut bids = node.auction_bids.clone();
        bids.sort_by(|a, b| {
            b.price_fen
                .cmp(&a.price_fen)
                .then_with(|| a.bidder_id.cmp(&b.bidder_id))
        });
        let mut ids = std::collections::BTreeSet::new();
        let mut left = action.disposal_quantity;
        let mut clearing = 0;
        let mut will_settle = true;
        for bid in bids {
            if bid.bidder_id.is_empty() || !ids.insert(bid.bidder_id.clone()) || bid.price_fen == 0
            {
                return Err(invalid("invalid/duplicate auction bid"));
            }
            if bid.price_fen < action.reserve_price_fen || left == 0 {
                continue;
            }
            let funded = (bid.funded_cash_fen / bid.price_fen).min(u128::from(u64::MAX)) as u64;
            let q = left.min(bid.quantity).min(funded);
            if q > 0 {
                left -= q;
                clearing = bid.price_fen;
                fills.push((bid.bidder_id, q));
                will_settle &= bid.pays_on_settlement;
            }
        }
        let quantity = action.disposal_quantity - left;
        if quantity > 0 {
            let gross = eb_mul(u128::from(quantity), clearing)?;
            if node.authorized_disposal_cost_fen > gross {
                return Err(invalid("auction costs exceed funded receipts"));
            }
            state.auction_receivables.push(EbJudicialAuctionReceivable {
                auction_id: format!("{}:{}", id, date.days()),
                slice_id: id.clone(),
                quantity,
                gross_fen: gross,
                cost_fen: node.authorized_disposal_cost_fen,
                settlement_date: node.auction_settlement_date,
                court_release_date: node.court_release_date,
                will_settle,
                controlling_order: controlling,
            });
            let (p, c, q) = judicial_settle_auctions(&mut state, date)?;
            proceeds = eb_add(proceeds, p)?;
            costs = eb_add(costs, c)?;
            auctioned = auctioned
                .checked_add(q)
                .ok_or_else(|| invalid("auction quantity overflow"))?;
        }
    }
    for e in &node.legal_events {
        if let EbJudicialLegalEvent::ReleaseControlledCash { cash_id } = e {
            let i = state
                .court_cash
                .iter()
                .position(|c| c.cash_id == *cash_id)
                .ok_or_else(|| invalid("unknown controlled cash release"))?;
            let cash = state.court_cash.remove(i);
            if date < cash.settlement_date {
                return Err(invalid("court cash is not yet releasable"));
            }
            let debt = state.tranches.iter().enumerate().try_fold(0, |a, (i, t)| {
                eb_add(
                    a,
                    eb_add(
                        eb_mul(
                            u128::from(state.pool.pool.active_units[i]),
                            t.principal_minor_units,
                        )?,
                        state.pool.pool.liquidation_claims_minor_units[i],
                    )?,
                )
            })?;
            let debt = state
                .pool
                .provisional_exchanges
                .iter()
                .try_fold(debt, |a, f| {
                    eb_add(
                        a,
                        eb_mul(
                            u128::from(f.units),
                            state.tranches[f.tranche].principal_minor_units,
                        )?,
                    )
                })?;
            let secured = if cash.pledgee_priority_recognized {
                cash.controlled_proceeds_fen
                    .min(debt.saturating_sub(state.pool.pool.collateral_cash_minor_units))
            } else {
                0
            };
            let creditor = (cash.controlled_proceeds_fen - secured).min(
                cash.claim_cap_fen
                    .saturating_sub(*state.order_recoveries_fen.get(&cash.order_id).unwrap_or(&0)),
            );
            let order_paid = state.order_recoveries_fen.entry(cash.order_id).or_default();
            *order_paid = eb_add(*order_paid, creditor)?;
            let recovery = state
                .competing_creditor_recoveries_fen
                .entry(cash.creditor_id)
                .or_default();
            *recovery = eb_add(*recovery, creditor)?;
            state.pool.pool.collateral_cash_minor_units = eb_add(
                state.pool.pool.collateral_cash_minor_units,
                cash.controlled_proceeds_fen - creditor,
            )?;
        }
    }
    let mut refinanced = 0;
    let mut financing_fees = 0;
    let mut promised_increment = 0;
    if let Some(id) = &action.facility_offer_id {
        let offer = node
            .facility_offers
            .iter()
            .find(|o| o.offer_id == *id)
            .ok_or_else(|| invalid("unknown funded facility offer"))?;
        if !node.rollover_market_open
            || state.rolls >= terms.max_rolls
            || offer.tranche >= state.tranches.len()
            || !offer.max_ltv.is_finite()
            || !(0.0..=1.0).contains(&offer.max_ltv)
            || offer.new_maturity <= date
            || !calendar.is_business_day(offer.new_maturity)?
            || state.pool.pool.liquidation_started
            || node.pool_node.issuer_default
            || state
                .pool
                .pool
                .pending_deliveries
                .iter()
                .any(|p| p.tranche == offer.tranche)
        {
            return Err(invalid(
                "unavailable rollover/financing terms or pending tranche",
            ));
        }
        let index = offer.tranche;
        let units = state.pool.pool.active_units[index];
        let due = eb_mul(
            u128::from(units),
            state.tranches[index].principal_minor_units,
        )?;
        if units == 0 || state.tranches[index].maturity_date > date {
            return Err(invalid("facility must refinance a due live claim"));
        }
        let mut eligible = 0u64;
        for (i, s) in state.slices.iter().enumerate() {
            if s.restricted_until.is_none_or(|d| d <= date)
                && !state
                    .auction_receivables
                    .iter()
                    .any(|a| a.slice_id == s.slice_id)
                && !state
                    .orders
                    .iter()
                    .any(|o| o.slice_id == s.slice_id && !o.pledgee_priority_recognized)
            {
                eligible = eligible
                    .checked_add(
                        state.pool.pool.lots[i].pledged_shares
                            - state.pool.pool.lots[i].reserved_shares,
                    )
                    .ok_or_else(|| invalid("LTV share overflow"))?;
            }
        }
        let collateral_spot =
            if state.pool.pool.underlying_defaulted || node.pool_node.underlying_default {
                0.0
            } else {
                node.pool_node.session.stock_price
            };
        let collateral = crate::state::cash_proceeds_fen(eligible, collateral_spot, 0.0)
            .ok_or_else(|| invalid("LTV collateral overflow"))?;
        let (ln, ld) =
            crate::state::decimal_ratio(offer.max_ltv).ok_or_else(|| invalid("LTV ratio"))?;
        let cap = crate::state::rational_product_floor(&[collateral, ln], &[ld])
            .ok_or_else(|| invalid("LTV overflow"))?;
        let other_debt = state
            .tranches
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != index)
            .try_fold(0, |a, (i, t)| {
                eb_add(
                    a,
                    eb_add(
                        eb_mul(
                            u128::from(state.pool.pool.active_units[i]),
                            t.principal_minor_units,
                        )?,
                        state.pool.pool.liquidation_claims_minor_units[i],
                    )?,
                )
            })?;
        let cap = cap.saturating_sub(other_debt);
        if offer.waterfall_rank != state.tranches[index].waterfall_rank {
            return Err(invalid(
                "refinancing may not change other creditors' secured priority without consent",
            ));
        }
        let promise_base = if offer.kind == EbRolloverFacilityKind::Rollover {
            due
        } else {
            offer.advance_fen
        };
        let spread = crate::state::rational_product_floor(
            &[
                promise_base,
                u128::from(offer.spread_bps),
                (offer.new_maturity - date) as u128,
            ],
            &[3_650_000],
        )
        .ok_or_else(|| invalid("facility spread overflow"))?;
        if offer.repayment_fen < eb_add(promise_base, spread)?
            || promise_base > cap
            || offer.fee_fen > state.pool.pool.sponsor_free_cash_minor_units
        {
            return Err(invalid(
                "unfunded fee, spread or insufficient unencumbered LTV",
            ));
        }
        state.pool.pool.sponsor_free_cash_minor_units -= offer.fee_fen;
        financing_fees = offer.fee_fen;
        promised_increment = if offer.kind == EbRolloverFacilityKind::Refinancing {
            offer.repayment_fen
        } else {
            offer.repayment_fen - promise_base
        };
        match offer.kind {
            EbRolloverFacilityKind::Rollover => {
                if offer.advance_fen != 0
                    || offer.repayment_fen % u128::from(units) != 0
                    || offer.waterfall_rank != state.tranches[index].waterfall_rank
                {
                    return Err(invalid(
                        "rollover is an exact amendment, not new cash or unilateral rank change",
                    ));
                }
                state.tranches[index].principal_minor_units =
                    offer.repayment_fen / u128::from(units);
                state.tranches[index].maturity_date = offer.new_maturity;
            }
            EbRolloverFacilityKind::Refinancing => {
                let funds = state
                    .lender_cash_fen
                    .get_mut(&offer.lender_id)
                    .ok_or_else(|| invalid("facility lacks identified lender cash"))?;
                if offer.advance_fen != due || *funds < due {
                    return Err(invalid("refinancing must actually fund old principal"));
                }
                *funds -= due;
                if let Some(lender) = state.refinancing_lenders.get(&index) {
                    let cash = state.lender_cash_fen.entry(lender.clone()).or_default();
                    *cash = eb_add(*cash, due)?;
                } else {
                    state.paid_by_tranche_fen[index] =
                        eb_add(state.paid_by_tranche_fen[index], due)?;
                }
                state.pool.pool.active_units[index] = 0;
                refinanced = due;
                let new = state.tranches.len();
                state
                    .refinancing_lenders
                    .insert(new, offer.lender_id.clone());
                state.tranches.push(EbTrancheTerms {
                    id: format!("facility:{}", offer.offer_id),
                    units: 1,
                    principal_minor_units: offer.repayment_fen,
                    exchange_price_minor_units: u64::MAX,
                    conversion_start: offer.new_maturity,
                    conversion_end: offer.new_maturity,
                    maturity_date: offer.new_maturity,
                    delivery_lag_sessions: 0,
                    waterfall_rank: offer.waterfall_rank,
                });
                state.pool.pool.active_units.push(1);
                state.pool.pool.liquidation_claims_minor_units.push(0);
                state.pool.exchange_prices_minor_units.push(u64::MAX);
                state
                    .pool
                    .cumulative_dividends_minor_units_per_share
                    .push(0);
                for r in &mut state.pool.dividend_receivables {
                    r.holder_cash_minor_units.push(0);
                }
                state.paid_by_tranche_fen.push(0);
            }
        }
        state.rolls += 1;
    }
    // Marks and waiting restraints never authorize exchange. Authorized auction
    // property also remains unavailable until title/cash settlement completes.
    for (i, slice) in state.slices.iter().enumerate() {
        state.pool.pool.lots[i].judicially_frozen =
            state.orders.iter().any(|o| o.slice_id == slice.slice_id)
                || state
                    .auction_receivables
                    .iter()
                    .any(|a| a.slice_id == slice.slice_id);
        state.pool.pool.lots[i].freeze_release_date = None;
        state.pool.pool.lots[i].unlock_date = slice.restricted_until;
    }
    // Frozen fruits are tracked as court cash, not usable covenant/maturity cash.
    let mut pool_node = node.pool_node.clone();
    if !terms.pool.dividends.is_empty() && state.orders.iter().any(|o| o.freezes_fruits) {
        return Err(CbPricingError::UnsupportedClause("judicial frozen fruits require session cash dividends, not overlapping record/pay events".into()));
    }
    let dividend = pool_node.session.dividend_minor_units_per_share;
    let mut dividend_sources = 0;
    if dividend > 0 {
        for (i, slice) in state.slices.iter().enumerate() {
            let cash = eb_mul(u128::from(state.pool.pool.lots[i].pledged_shares), dividend)?;
            dividend_sources = eb_add(dividend_sources, cash)?;
            if let Some(o) = state
                .orders
                .iter()
                .find(|o| o.slice_id == slice.slice_id && o.freezes_fruits)
            {
                state.court_cash.push(EbCourtControlledCash {
                    cash_id: format!("fruit:{}:{}", slice.slice_id, date.days()),
                    order_id: o.order_id.clone(),
                    controlled_proceeds_fen: cash,
                    settlement_date: date,
                    creditor_id: o.creditor_id.clone(),
                    claim_cap_fen: o.claim_cap_fen,
                    pledgee_priority_recognized: o.pledgee_priority_recognized,
                });
            } else {
                state.pool.pool.collateral_cash_minor_units =
                    eb_add(state.pool.pool.collateral_cash_minor_units, cash)?;
            }
        }
        pool_node.session.dividend_minor_units_per_share = 0;
    }
    pool_node.session.max_sale_shares = 0; // Only the explicit executable auction sells.
    let cfg = judicial_terms(terms, &state);
    let transition =
        advance_eb_pool_with_action(&cfg, &state.pool, &pool_node, &action.cure, calendar)?;
    let before_lots = state.pool.pool.lots.clone();
    let before_pool = state.pool.clone();
    state.pool = transition.state.clone();
    let mut delivered = 0u128;
    for (i, slice) in state.slices.iter_mut().enumerate() {
        let removed = before_lots[i].pledged_shares - state.pool.pool.lots[i].pledged_shares;
        slice.share_end -= removed as i64;
        delivered = eb_add(delivered, u128::from(removed))?;
    }
    for o in &mut state.orders {
        let slice = state
            .slices
            .iter()
            .find(|s| s.slice_id == o.slice_id)
            .ok_or_else(|| invalid("order lost slice"))?;
        o.share_range.1 = o.share_range.1.min(slice.share_end);
    }
    state.orders.retain(|o| o.share_range.0 < o.share_range.1);
    for i in 0..state.tranches.len() {
        let paid = transition.pool_transition.cash_paid_minor_units_by_tranche[i];
        let paid = eb_add(paid, transition.dividend_cash_by_tranche_minor_units[i])?;
        if let Some(lender) = state.refinancing_lenders.get(&i) {
            let cash = state.lender_cash_fen.entry(lender.clone()).or_default();
            *cash = eb_add(*cash, paid)?;
        } else {
            state.paid_by_tranche_fen[i] = eb_add(state.paid_by_tranche_fen[i], paid)?;
        }
    }
    let cash_after = judicial_total_cash(&state)?;
    let external_sources = eb_add(
        eb_add(proceeds, dividend_sources)?,
        eb_add(
            transition.dividend_source_minor_units,
            pool_node.session.unsecured_cash_minor_units,
        )?,
    )?;
    let external_costs = eb_add(
        eb_add(costs, financing_fees)?,
        transition.sponsor_fee_minor_units,
    )?;
    let cash_residual = crate::state::exact_balance_residual(
        &[cash_after, external_costs],
        &[cash_before, external_sources],
    )
    .ok_or_else(|| invalid("judicial cash balance overflow"))?;
    let shares_after = state
        .pool
        .pool
        .lots
        .iter()
        .try_fold(0u128, |a, l| eb_add(a, u128::from(l.pledged_shares)))?;
    let share_residual = crate::state::exact_balance_residual(
        &[shares_after, delivered, u128::from(auctioned)],
        &[shares_before],
    )
    .ok_or_else(|| invalid("judicial share balance overflow"))?;
    let mut delivery_principal = 0;
    let mut old_delivered = vec![0u64; state.tranches.len()];
    for p in before_pool
        .pool
        .pending_deliveries
        .iter()
        .filter(|p| !p.shares_delivered)
    {
        let f = before_pool
            .frozen_entitlements
            .iter()
            .find(|f| f.matches(p))
            .ok_or_else(|| invalid("missing delivery basis"))?;
        let restored = state.pool.pool.liquidation_started
            && before_pool
                .provisional_exchanges
                .iter()
                .any(|f| f.matches(p));
        let still_pending = state
            .pool
            .pool
            .pending_deliveries
            .iter()
            .any(|q| f.matches(q) && !q.shares_delivered);
        if !restored && !still_pending {
            old_delivered[p.tranche] = old_delivered[p.tranche]
                .checked_add(f.original_shares)
                .ok_or_else(|| invalid("delivery count overflow"))?;
            delivery_principal = eb_add(
                delivery_principal,
                eb_mul(
                    u128::from(f.original_shares),
                    u128::from(f.exchange_price_minor_units),
                )?,
            )?;
        }
    }
    for (i, &q) in transition
        .pool_transition
        .shares_delivered_by_tranche
        .iter()
        .enumerate()
    {
        let newly_delivered = q
            .checked_sub(old_delivered[i])
            .ok_or_else(|| invalid("duplicate delivered title"))?;
        delivery_principal = eb_add(
            delivery_principal,
            eb_mul(
                u128::from(newly_delivered),
                u128::from(state.pool.exchange_prices_minor_units[i]),
            )?,
        )?;
    }
    let debt_cash = transition
        .pool_transition
        .cash_paid_minor_units_by_tranche
        .iter()
        .try_fold(refinanced, |a, p| eb_add(a, *p))?;
    let debt_residual = crate::state::exact_balance_residual(
        &[judicial_claims(&state)?, debt_cash, delivery_principal],
        &[debt_before, promised_increment],
    )
    .ok_or_else(|| invalid("judicial debt balance overflow"))?;
    if cash_residual != 0 || share_residual != 0 || debt_residual != 0 {
        return Err(invalid("judicial cash/title/debt conservation failure"));
    }
    judicial_validate(&state, terms.max_slices)?;
    Ok(EbJudicialFreezeRolloverTransition {
        state,
        pool_transition: transition,
        auction_fills: fills,
        settled_auction_fen: proceeds,
        auction_costs_fen: costs,
        refinanced_principal_fen: refinanced,
        financing_fees_fen: financing_fees,
        promoted_shares: promoted,
        cash_conservation_residual_fen: cash_residual,
        share_conservation_residual: share_residual,
        debt_conservation_residual_fen: debt_residual,
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct EbJudicialFreezeRolloverGameConfig {
    pub terms: EbJudicialFreezeRolloverTerms,
    pub initial: EbJudicialFreezeRolloverState,
    pub sponsor_actions: Vec<Vec<EbJudicialFreezeRolloverAction>>,
    pub max_actions_per_state: usize,
    pub max_depth: usize,
}
#[derive(Clone, Debug, PartialEq)]
pub struct EbJudicialFreezeRolloverPolicyEntry {
    pub node: usize,
    pub state: EbJudicialFreezeRolloverState,
    pub action: EbJudicialFreezeRolloverAction,
    pub facility_accepted: bool,
    pub holder_submissions: Vec<EbExchangeSubmission>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct EbJudicialFreezeRolloverGameReport {
    pub value_by_tranche: Vec<f64>,
    pub sponsor_wealth: f64,
    pub lender_wealth: std::collections::BTreeMap<String, f64>,
    pub policy: Vec<EbJudicialFreezeRolloverPolicyEntry>,
    pub explored_states: usize,
    pub independent_deviation_residual: Option<f64>,
}
#[derive(Clone)]
struct JudicialGameValue {
    holders: Vec<f64>,
    sponsor: f64,
    lenders: std::collections::BTreeMap<String, f64>,
    action: EbJudicialFreezeRolloverAction,
    submissions: Vec<EbExchangeSubmission>,
    accepted: bool,
}
/// Bounded sponsor proposal -> creditor/lender consent -> sequential holder game.
/// Auction demand is executable input, not a claim of strategic bidder equilibrium.
pub fn solve_eb_judicial_freeze_disposal_and_rollover_game(
    contracts: &[ResolvedConvertibleBond],
    market: &ConvertibleMarketSnapshot,
    config: &EbJudicialFreezeRolloverGameConfig,
    nodes: &[EbJudicialFreezeRolloverNode],
) -> Result<EbJudicialFreezeRolloverGameReport, CbPricingError> {
    if nodes.is_empty()
        || config.sponsor_actions.len() != nodes.len()
        || contracts.len() != config.terms.pool.pool.tranches.len()
        || contracts.is_empty()
        || config.max_depth == 0
        || config.max_depth > 128
        || config.terms.max_explored_states == 0
        || nodes[0].pool_node.session.date != market.valuation_date
    {
        return Err(invalid("invalid judicial game shape/market anchor"));
    }
    // Reuse the existing contract/tranche/calendar and joint-law admission checks.
    let base_nodes = nodes
        .iter()
        .map(|n| n.pool_node.clone())
        .collect::<Vec<_>>();
    eb_validate_pricing(contracts, market, &config.terms.pool.pool, &base_nodes)?;
    let horizon = nodes
        .iter()
        .map(|n| n.pool_node.session.date)
        .max()
        .ok_or_else(|| invalid("empty judicial horizon"))?;
    for (i, node) in nodes.iter().enumerate() {
        if config.sponsor_actions[i].is_empty()
            || config.sponsor_actions[i].len() > config.max_actions_per_state
            || node
                .facility_offers
                .iter()
                .any(|o| o.new_maturity > horizon)
        {
            return Err(invalid(
                "judicial finite menu or unvalued refinancing maturity",
            ));
        }
        let mut ids = std::collections::BTreeSet::new();
        if config.sponsor_actions[i]
            .iter()
            .any(|a| a.action_id.is_empty() || !ids.insert(&a.action_id))
        {
            return Err(invalid("duplicate sponsor action ID"));
        }
    }
    let choices = &config.terms.pool.holder_submission_choices;
    let order = &config.terms.pool.holder_move_order;
    if !choices.is_empty()
        && (choices.len() != contracts.len()
            || order.len() != contracts.len()
            || order
                .iter()
                .copied()
                .collect::<std::collections::BTreeSet<_>>()
                .len()
                != contracts.len()
            || order.iter().any(|i| *i >= contracts.len())
            || choices
                .iter()
                .any(|v| v.is_empty() || v.len() > config.max_actions_per_state))
    {
        return Err(invalid("invalid sequential judicial holder menus"));
    }
    struct Game<'a> {
        config: &'a EbJudicialFreezeRolloverGameConfig,
        nodes: &'a [EbJudicialFreezeRolloverNode],
        market: &'a ConvertibleMarketSnapshot,
        calendar: &'a crate::ChinaExchangeCalendar,
        count: usize,
        policy: Vec<EbJudicialFreezeRolloverPolicyEntry>,
    }
    impl Game<'_> {
        fn holders(
            &mut self,
            i: usize,
            s: &EbJudicialFreezeRolloverState,
            a: &EbJudicialFreezeRolloverAction,
            node: EbJudicialFreezeRolloverNode,
            rank: usize,
            depth: usize,
        ) -> Result<JudicialGameValue, CbPricingError> {
            self.count += 1;
            if self.count > self.config.terms.max_explored_states || depth > self.config.max_depth {
                return Err(CbPricingError::ResourceLimit(
                    "judicial extensive-form state/depth budget".into(),
                ));
            }
            let cfg = &self.config.terms.pool;
            if !cfg.holder_submission_choices.is_empty() && rank < cfg.holder_move_order.len() {
                let tranche = cfg.holder_move_order[rank];
                let mut best: Option<JudicialGameValue> = None;
                for &units in &cfg.holder_submission_choices[tranche] {
                    if units > s.pool.pool.active_units[tranche] {
                        continue;
                    }
                    let mut next = node.clone();
                    if units > 0 {
                        next.pool_node.submissions.push(EbExchangeSubmission {
                            date: node.pool_node.session.date,
                            sequence: rank as u64,
                            tranche,
                            units,
                        });
                    }
                    let value = self.holders(i, s, a, next, rank + 1, depth)?;
                    if best
                        .as_ref()
                        .is_none_or(|v| value.holders[tranche] > v.holders[tranche])
                    {
                        best = Some(value);
                    }
                }
                return best.ok_or_else(|| invalid("no lawful judicial holder election"));
            }
            let t = advance_eb_judicial_freeze_rollover_state(
                &self.config.terms,
                s,
                &node,
                a,
                self.calendar,
            )?;
            let next = t.state;
            let n = self.config.terms.pool.pool.tranches.len();
            let mut v = JudicialGameValue {
                holders: vec![0.0; n],
                sponsor: 0.0,
                lenders: Default::default(),
                action: a.clone(),
                submissions: node.pool_node.submissions.clone(),
                accepted: a.facility_offer_id.is_some(),
            };
            if node.pool_node.successors.is_empty() {
                let valuable = !next.pool.pool.underlying_defaulted
                    && next.slices.iter().any(|s| s.share_end > s.share_start);
                if next.pool.pool.active_units.iter().any(|q| *q > 0)
                    || !next.pool.pool.pending_deliveries.is_empty()
                    || !next.pool.dividend_receivables.is_empty()
                    || !next.court_cash.is_empty()
                    || !next.auction_receivables.is_empty()
                    || (next
                        .pool
                        .pool
                        .liquidation_claims_minor_units
                        .iter()
                        .any(|q| *q > 0)
                        && (valuable || next.pool.pool.collateral_cash_minor_units > 0))
                {
                    return Err(CbPricingError::UnsupportedClause(
                        "judicial horizon contains a valuable realization/financing tail".into(),
                    ));
                }
                for (h, p) in v.holders.iter_mut().zip(&next.paid_by_tranche_fen) {
                    *h = *p as f64 / 100.0;
                }
                let stock = if next.pool.pool.underlying_defaulted {
                    0.0
                } else {
                    node.pool_node.session.stock_price
                };
                let shares = next
                    .pool
                    .pool
                    .lots
                    .iter()
                    .chain(&next.pool.unpledged_lots)
                    .map(|l| l.pledged_shares as f64)
                    .sum::<f64>();
                v.sponsor = (next.pool.pool.sponsor_free_cash_minor_units as f64
                    + next.pool.pool.collateral_cash_minor_units as f64)
                    / 100.0
                    + shares * stock;
                v.lenders = next
                    .lender_cash_fen
                    .iter()
                    .map(|(k, c)| (k.clone(), *c as f64 / 100.0))
                    .collect();
            } else {
                for &(j, p) in &node.pool_node.successors {
                    if p == 0.0 {
                        continue;
                    }
                    let child = self.value(j, &next, depth + 1)?;
                    let df = self.market.discount_factor(
                        (self.nodes[j].pool_node.session.date - self.market.valuation_date) as f64
                            / 365.0,
                    ) / self.market.discount_factor(
                        (node.pool_node.session.date - self.market.valuation_date) as f64 / 365.0,
                    );
                    // Paid cash is carried in state. Discount only incremental future
                    // receipts, not money already paid at this node.
                    for k in 0..n {
                        let now = next.paid_by_tranche_fen[k] as f64 / 100.0;
                        v.holders[k] += p * (now + df * (child.holders[k] - now));
                    }
                    v.sponsor += p * df * child.sponsor;
                    for (k, c) in child.lenders {
                        *v.lenders.entry(k).or_default() += p * df * c;
                    }
                }
            }
            // Physical share transfers are terminal holder wealth as well as cash.
            // Add this node's deliveries once; descendants retain only residual pool property.
            for (i, q) in t
                .pool_transition
                .pool_transition
                .shares_delivered_by_tranche
                .iter()
                .take(n)
                .enumerate()
            {
                v.holders[i] += *q as f64 * node.pool_node.session.stock_price;
            }
            finite(&[v.sponsor])?;
            finite(&v.holders)?;
            Ok(v)
        }
        fn value(
            &mut self,
            i: usize,
            s: &EbJudicialFreezeRolloverState,
            depth: usize,
        ) -> Result<JudicialGameValue, CbPricingError> {
            let mut actions = self.config.sponsor_actions[i].clone();
            actions.sort_by(|a, b| a.action_id.cmp(&b.action_id));
            let mut best: Option<JudicialGameValue> = None;
            for a in actions {
                let mut node = self.nodes[i].clone();
                if !self.config.terms.pool.holder_submission_choices.is_empty() {
                    node.pool_node.submissions.clear();
                }
                let accepted = self.holders(i, s, &a, node.clone(), 0, depth);
                let mut value = match accepted {
                    Ok(v) => v,
                    Err(CbPricingError::InvalidInput(_)) => continue,
                    Err(e) => return Err(e),
                };
                if let Some(id) = &a.facility_offer_id {
                    let offer = self.nodes[i]
                        .facility_offers
                        .iter()
                        .find(|o| o.offer_id == *id)
                        .ok_or_else(|| invalid("missing facility"))?;
                    let mut reject = a.clone();
                    reject.facility_offer_id = None;
                    let outside = self.holders(i, s, &reject, node, 0, depth)?;
                    let (accept_value, reject_value) = if offer.kind
                        == EbRolloverFacilityKind::Rollover
                        && offer.tranche < value.holders.len()
                    {
                        (value.holders[offer.tranche], outside.holders[offer.tranche])
                    } else if offer.kind == EbRolloverFacilityKind::Rollover {
                        let lender = s
                            .refinancing_lenders
                            .get(&offer.tranche)
                            .ok_or_else(|| invalid("unknown rollover creditor"))?;
                        (
                            *value.lenders.get(lender).unwrap_or(&0.0),
                            *outside.lenders.get(lender).unwrap_or(&0.0),
                        )
                    } else {
                        (
                            *value.lenders.get(&offer.lender_id).unwrap_or(&0.0),
                            *outside.lenders.get(&offer.lender_id).unwrap_or(&0.0),
                        )
                    };
                    if accept_value < reject_value {
                        value = outside;
                        value.accepted = false;
                    }
                }
                if best.as_ref().is_none_or(|v| value.sponsor > v.sponsor) {
                    best = Some(value);
                }
            }
            let best = best.ok_or_else(|| invalid("no lawful funded judicial sponsor action"))?;
            self.policy.push(EbJudicialFreezeRolloverPolicyEntry {
                node: i,
                state: s.clone(),
                action: best.action.clone(),
                facility_accepted: best.accepted,
                holder_submissions: best.submissions.clone(),
            });
            Ok(best)
        }
    }
    let mut game = Game {
        config,
        nodes,
        market,
        calendar: &contracts[0].calendar,
        count: 0,
        policy: Vec::new(),
    };
    let value = game.value(0, &config.initial, 0)?;
    Ok(EbJudicialFreezeRolloverGameReport {
        value_by_tranche: value.holders,
        sponsor_wealth: value.sponsor,
        lender_wealth: value.lenders,
        policy: game.policy,
        explored_states: game.count,
        independent_deviation_residual: None,
    })
}
