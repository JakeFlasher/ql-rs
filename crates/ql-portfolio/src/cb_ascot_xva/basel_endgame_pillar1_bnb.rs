//! Certified four-branch Basel Endgame minimax branch-and-bound search with outward-rounded
//! [`EndgameInterval`] pruning and exact [`Dual2`] winner risk lifting.
use ql_ad::{Dual2, Real};
use ql_xva::{BaselEndgameBranch, BaselEndgameSpec, try_evaluate_basel_endgame};
use std::fmt;

#[derive(Clone, Debug, PartialEq)]
pub enum BaselEndgameBnbError {
    InvalidInput(&'static str),
    NoFeasibleWinner,
}
impl fmt::Display for BaselEndgameBnbError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for BaselEndgameBnbError {}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EndgameInterval {
    pub lo: f64,
    pub hi: f64,
}
impl EndgameInterval {
    pub fn point(x: f64) -> Self {
        Self { lo: x, hi: x }
    }
    pub fn new(lo: f64, hi: f64) -> Option<Self> {
        if lo.is_finite() && hi.is_finite() && lo <= hi {
            Some(Self { lo, hi })
        } else {
            None
        }
    }
    pub fn width(self) -> f64 {
        self.hi - self.lo
    }
    pub fn midpoint(self) -> f64 {
        (self.lo + self.hi) * 0.5
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct BaselEndgamePillar1Spec {
    pub candidates: Vec<BaselEndgameSpec<f64>>,
    pub capital_cap: f64,
    pub reversed: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BaselEndgameWinner<const Q: usize> {
    pub candidate_index: usize,
    pub capital_requirement: Dual2<Q>,
    pub hqla: Dual2<Q>,
    pub lcr: Dual2<Q>,
    pub nsfr: Dual2<Q>,
    pub branch: BaselEndgameBranch,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BaselEndgameBnbReport<const Q: usize> {
    pub winner: Option<Box<BaselEndgameWinner<Q>>>,
    pub nodes_visited: usize,
    pub certified_lower: f64,
    pub certified_upper: f64,
}

pub type BaselEndgamePillar1BnbSpec = BaselEndgamePillar1Spec;
pub type BaselEndgamePillar1BnbReport<const Q: usize> = BaselEndgameBnbReport<Q>;

#[derive(Clone, Debug)]
struct IntervalTreeNode {
    start: usize,
    end: usize,
    bounds: EndgameInterval,
    left: Option<usize>,
    right: Option<usize>,
}

/// Precomputed outward-rounded interval branch-and-bound tree over validated Basel Endgame candidates.
#[derive(Clone, Debug)]
pub struct PreparedBaselEndgamePillar1Bnb {
    spec: BaselEndgamePillar1Spec,
    nodes: Vec<IntervalTreeNode>,
    root: usize,
}

impl PreparedBaselEndgamePillar1Bnb {
    pub fn spec(&self) -> &BaselEndgamePillar1Spec {
        &self.spec
    }
    pub fn root_bounds(&self) -> EndgameInterval {
        self.nodes[self.root].bounds
    }
}

const LEAF_BLOCK_SIZE: usize = 8;

fn validate_candidate_fields(c: &BaselEndgameSpec<f64>) -> Result<(), BaselEndgameBnbError> {
    let all = [
        c.rwa_standard,
        c.rwa_model,
        c.tier1_capital,
        c.total_exposure,
        c.hqla_level1,
        c.hqla_level2a,
        c.hqla_level2b,
        c.outflows,
        c.inflows,
        c.asf,
        c.rsf,
        c.derivative_liability,
        c.derivative_asset,
        c.collateral_vm,
        c.pfe,
        c.floor,
        c.leverage_min,
    ];
    if all.iter().any(|x| !x.is_finite()) {
        return Err(BaselEndgameBnbError::InvalidInput("invalid candidate"));
    }
    let non_neg = [
        c.rwa_standard,
        c.rwa_model,
        c.tier1_capital,
        c.total_exposure,
        c.hqla_level1,
        c.hqla_level2a,
        c.hqla_level2b,
        c.outflows,
        c.inflows,
        c.asf,
        c.rsf,
        c.derivative_liability,
        c.derivative_asset,
        c.pfe,
        c.floor,
        c.leverage_min,
    ];
    if non_neg.iter().any(|&x| x < 0.0) {
        return Err(BaselEndgameBnbError::InvalidInput("invalid candidate"));
    }
    Ok(())
}

/// Outward-rounded interval enclosure `[lo, hi]` for `capital_requirement(c)` over `slice`,
/// exploiting exact monotonicity of `0.08 * max(rwa_model, rwa_standard * clamp(floor,0,1)) +
/// max(leverage_min * (total_exposure + pfe + max(deriv_liab - deriv_asset, 0)) - tier1, 0)`.
fn block_capital_interval(
    slice: &[BaselEndgameSpec<f64>],
) -> Result<EndgameInterval, BaselEndgameBnbError> {
    let (mut std_lo, mut std_hi) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut mod_lo, mut mod_hi) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut flr_lo, mut flr_hi) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut exp_lo, mut exp_hi) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut pfe_lo, mut pfe_hi) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut dl_lo, mut dl_hi) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut da_lo, mut da_hi) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut lmin_lo, mut lmin_hi) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut t1_lo, mut t1_hi) = (f64::INFINITY, f64::NEG_INFINITY);

    for c in slice {
        validate_candidate_fields(c)?;
        std_lo = std_lo.min(c.rwa_standard);
        std_hi = std_hi.max(c.rwa_standard);
        mod_lo = mod_lo.min(c.rwa_model);
        mod_hi = mod_hi.max(c.rwa_model);
        let flr = c.floor.clamp(0.0, 1.0);
        flr_lo = flr_lo.min(flr);
        flr_hi = flr_hi.max(flr);
        exp_lo = exp_lo.min(c.total_exposure);
        exp_hi = exp_hi.max(c.total_exposure);
        pfe_lo = pfe_lo.min(c.pfe);
        pfe_hi = pfe_hi.max(c.pfe);
        dl_lo = dl_lo.min(c.derivative_liability);
        dl_hi = dl_hi.max(c.derivative_liability);
        da_lo = da_lo.min(c.derivative_asset);
        da_hi = da_hi.max(c.derivative_asset);
        lmin_lo = lmin_lo.min(c.leverage_min);
        lmin_hi = lmin_hi.max(c.leverage_min);
        t1_lo = t1_lo.min(c.tier1_capital);
        t1_hi = t1_hi.max(c.tier1_capital);
    }

    let rwa_lo = mod_lo.max(std_lo * flr_lo);
    let rwa_hi = mod_hi.max(std_hi * flr_hi);
    let tot_exp_lo = exp_lo + pfe_lo + (dl_lo - da_hi).max(0.0);
    let tot_exp_hi = exp_hi + pfe_hi + (dl_hi - da_lo).max(0.0);
    let def_lo = (lmin_lo * tot_exp_lo - t1_hi).max(0.0);
    let def_hi = (lmin_hi * tot_exp_hi - t1_lo).max(0.0);
    let raw_lo = rwa_lo * 0.08 + def_lo;
    let raw_hi = rwa_hi * 0.08 + def_hi;
    if !raw_lo.is_finite() || !raw_hi.is_finite() {
        return Err(BaselEndgameBnbError::InvalidInput("invalid candidate"));
    }
    // Outward-round by 32 ULPs so certified lower/upper bounds are mathematically sound.
    let lo = (raw_lo * (1.0 - 32.0 * f64::EPSILON)).max(0.0);
    let hi = raw_hi * (1.0 + 32.0 * f64::EPSILON);
    EndgameInterval::new(lo, hi.max(lo))
        .ok_or(BaselEndgameBnbError::InvalidInput("invalid candidate"))
}

fn build_interval_tree(
    cands: &[BaselEndgameSpec<f64>],
    start: usize,
    end: usize,
    nodes: &mut Vec<IntervalTreeNode>,
) -> Result<usize, BaselEndgameBnbError> {
    if end - start <= LEAF_BLOCK_SIZE {
        let bounds = block_capital_interval(&cands[start..end])?;
        let id = nodes.len();
        nodes.push(IntervalTreeNode {
            start,
            end,
            bounds,
            left: None,
            right: None,
        });
        return Ok(id);
    }
    let mid = start + (end - start) / 2;
    let left = build_interval_tree(cands, start, mid, nodes)?;
    let right = build_interval_tree(cands, mid, end, nodes)?;
    let bl = nodes[left].bounds;
    let br = nodes[right].bounds;
    let bounds = EndgameInterval {
        lo: bl.lo.min(br.lo),
        hi: bl.hi.max(br.hi),
    };
    let id = nodes.len();
    nodes.push(IntervalTreeNode {
        start,
        end,
        bounds,
        left: Some(left),
        right: Some(right),
    });
    Ok(id)
}

#[inline]
fn seed_dual2<const Q: usize>(val: f64, lane: usize) -> Dual2<Q> {
    if lane < Q {
        Dual2::<Q>::variable(val, lane)
    } else {
        Dual2::<Q>::from_value(val)
    }
}

/// Exact `Dual2<Q>` evaluation of the winning Basel Endgame candidate, seeding up to `Q.min(17)`
/// continuous spec coordinates in canonical struct-field order.
fn evaluate_winner_dual2<const Q: usize>(
    candidate_index: usize,
    c: &BaselEndgameSpec<f64>,
) -> Result<Box<BaselEndgameWinner<Q>>, BaselEndgameBnbError> {
    // Heap-allocate spec & report to remain safe on 2 MB worker stacks for Q = 24.
    let spec_d2 = Box::new(BaselEndgameSpec::<Dual2<Q>> {
        rwa_standard: seed_dual2(c.rwa_standard, 0),
        rwa_model: seed_dual2(c.rwa_model, 1),
        tier1_capital: seed_dual2(c.tier1_capital, 2),
        total_exposure: seed_dual2(c.total_exposure, 3),
        hqla_level1: seed_dual2(c.hqla_level1, 4),
        hqla_level2a: seed_dual2(c.hqla_level2a, 5),
        hqla_level2b: seed_dual2(c.hqla_level2b, 6),
        outflows: seed_dual2(c.outflows, 7),
        inflows: seed_dual2(c.inflows, 8),
        asf: seed_dual2(c.asf, 9),
        rsf: seed_dual2(c.rsf, 10),
        derivative_liability: seed_dual2(c.derivative_liability, 11),
        derivative_asset: seed_dual2(c.derivative_asset, 12),
        collateral_vm: seed_dual2(c.collateral_vm, 13),
        pfe: seed_dual2(c.pfe, 14),
        ccp_client_cleared: c.ccp_client_cleared,
        floor: seed_dual2(c.floor, 15),
        leverage_min: seed_dual2(c.leverage_min, 16),
    });
    let r = Box::new(
        try_evaluate_basel_endgame(&spec_d2)
            .map_err(|_| BaselEndgameBnbError::InvalidInput("invalid candidate"))?,
    );
    Ok(Box::new(BaselEndgameWinner {
        candidate_index,
        capital_requirement: r.capital_requirement,
        hqla: r.hqla,
        lcr: r.lcr,
        nsfr: r.nsfr,
        branch: r.branch,
    }))
}

#[inline]
fn is_strictly_better(val: f64, idx: usize, best: Option<(usize, f64)>, reversed: bool) -> bool {
    match best {
        None => true,
        Some((b_idx, b_val)) => {
            if val < b_val {
                true
            } else if val == b_val {
                if reversed { idx > b_idx } else { idx < b_idx }
            } else {
                false
            }
        }
    }
}

/// Build the outward-rounded interval branch-and-bound tree over `spec`.
pub fn prepare_basel_endgame_pillar1_bnb(
    s: &BaselEndgamePillar1Spec,
) -> Result<PreparedBaselEndgamePillar1Bnb, BaselEndgameBnbError> {
    if !s.capital_cap.is_finite() || s.capital_cap < 0.0 {
        return Err(BaselEndgameBnbError::InvalidInput("invalid capital_cap"));
    }
    if s.candidates.is_empty() {
        return Err(BaselEndgameBnbError::NoFeasibleWinner);
    }
    let mut nodes = Vec::with_capacity((s.candidates.len() / LEAF_BLOCK_SIZE + 1) * 2);
    let root = build_interval_tree(&s.candidates, 0, s.candidates.len(), &mut nodes)?;
    Ok(PreparedBaselEndgamePillar1Bnb {
        spec: s.clone(),
        nodes,
        root,
    })
}

/// Solve a prepared Basel Endgame Pillar 1 problem via certified interval branch-and-bound
/// pruning and lift the optimal candidate into exact [`Dual2`] sensitivities.
pub fn solve_prepared_basel_endgame_pillar1_bnb<const Q: usize>(
    prepared: &PreparedBaselEndgamePillar1Bnb,
) -> Result<BaselEndgameBnbReport<Q>, BaselEndgameBnbError> {
    let s = &prepared.spec;
    let root_bounds = prepared.nodes[prepared.root].bounds;
    let mut best: Option<(usize, f64)> = None;
    let mut nodes_visited = 0usize;
    let mut stack = Vec::with_capacity(64);
    stack.push(prepared.root);

    while let Some(node_id) = stack.pop() {
        let node = &prepared.nodes[node_id];
        let cutoff = match best {
            Some((_, b_val)) => b_val.min(s.capital_cap),
            None => s.capital_cap,
        };
        // Strict > guarantees no better or tying candidate exists inside this subtree.
        if node.bounds.lo > cutoff {
            continue;
        }
        match (node.left, node.right) {
            (Some(l_id), Some(r_id)) => {
                // Visit the child with the smaller lower bound first to tighten the incumbent early.
                let l_lo = prepared.nodes[l_id].bounds.lo;
                let r_lo = prepared.nodes[r_id].bounds.lo;
                let visit_left_first = if l_lo < r_lo {
                    true
                } else if r_lo < l_lo {
                    false
                } else {
                    !s.reversed
                };
                if visit_left_first {
                    stack.push(r_id);
                    stack.push(l_id);
                } else {
                    stack.push(l_id);
                    stack.push(r_id);
                }
            }
            _ => {
                let len = node.end - node.start;
                for step in 0..len {
                    let i = if s.reversed {
                        node.end - 1 - step
                    } else {
                        node.start + step
                    };
                    let r = try_evaluate_basel_endgame(&s.candidates[i])
                        .map_err(|_| BaselEndgameBnbError::InvalidInput("invalid candidate"))?;
                    nodes_visited += 1;
                    let val = r.capital_requirement.val();
                    if val <= s.capital_cap && is_strictly_better(val, i, best, s.reversed) {
                        best = Some((i, val));
                    }
                }
            }
        }
    }

    let winner = match best {
        Some((idx, _)) => Some(evaluate_winner_dual2::<Q>(idx, &s.candidates[idx])?),
        None => None,
    };
    Ok(BaselEndgameBnbReport {
        winner,
        nodes_visited,
        certified_lower: root_bounds.lo,
        certified_upper: root_bounds.hi,
    })
}

pub fn solve_basel_endgame_pillar1_bnb<const Q: usize>(
    s: &BaselEndgamePillar1Spec,
) -> Result<BaselEndgameBnbReport<Q>, BaselEndgameBnbError> {
    let prepared = prepare_basel_endgame_pillar1_bnb(s)?;
    solve_prepared_basel_endgame_pillar1_bnb(&prepared)
}

/// Exhaustive unpruned reference oracle evaluating every candidate in order and lifting the
/// winning candidate into exact [`Dual2`] sensitivities.
pub fn solve_basel_endgame_pillar1_exhaustive<const Q: usize>(
    s: &BaselEndgamePillar1Spec,
) -> Result<BaselEndgameBnbReport<Q>, BaselEndgameBnbError> {
    if !s.capital_cap.is_finite() || s.capital_cap < 0.0 {
        return Err(BaselEndgameBnbError::InvalidInput("invalid capital_cap"));
    }
    if s.candidates.is_empty() {
        return Err(BaselEndgameBnbError::NoFeasibleWinner);
    }
    let mut best: Option<(usize, f64)> = None;
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    let n = s.candidates.len();
    for step in 0..n {
        let i = if s.reversed { n - 1 - step } else { step };
        let r = try_evaluate_basel_endgame(&s.candidates[i])
            .map_err(|_| BaselEndgameBnbError::InvalidInput("invalid candidate"))?;
        let val = r.capital_requirement.val();
        lo = lo.min(val);
        hi = hi.max(val);
        if val <= s.capital_cap && is_strictly_better(val, i, best, s.reversed) {
            best = Some((i, val));
        }
    }
    let winner = match best {
        Some((idx, _)) => Some(evaluate_winner_dual2::<Q>(idx, &s.candidates[idx])?),
        None => None,
    };
    Ok(BaselEndgameBnbReport {
        winner,
        nodes_visited: n,
        certified_lower: lo,
        certified_upper: hi,
    })
}
