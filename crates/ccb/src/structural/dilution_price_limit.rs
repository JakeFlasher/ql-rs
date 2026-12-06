use super::*;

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

#[allow(clippy::too_many_arguments)]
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
                            let lower_index = strikes.partition_point(|x| *x < lower);
                            let upper_index = strikes.partition_point(|x| *x <= upper);
                            for &candidate_strike in &strikes[lower_index..upper_index] {
                                let candidate = legal_reset_tick(
                                    candidate_strike,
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
