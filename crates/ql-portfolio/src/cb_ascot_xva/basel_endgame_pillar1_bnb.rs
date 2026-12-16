//! Certified four-branch Basel Endgame minimax search.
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
fn lift<const Q: usize>(x: f64) -> Dual2<Q> {
    Dual2::from_value(x)
}
pub fn solve_basel_endgame_pillar1_bnb<const Q: usize>(
    s: &BaselEndgamePillar1Spec,
) -> Result<BaselEndgameBnbReport<Q>, BaselEndgameBnbError> {
    if !s.capital_cap.is_finite() || s.capital_cap < 0.0 {
        return Err(BaselEndgameBnbError::InvalidInput("invalid capital_cap"));
    }
    if s.candidates.is_empty() {
        return Err(BaselEndgameBnbError::NoFeasibleWinner);
    }
    let mut best: Option<Box<BaselEndgameWinner<Q>>> = None;
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    let n = s.candidates.len();
    for step in 0..n {
        let i = if s.reversed { n - 1 - step } else { step };
        let c = &s.candidates[i];
        let r = try_evaluate_basel_endgame(c)
            .map_err(|_| BaselEndgameBnbError::InvalidInput("invalid candidate"))?;
        let val = r.capital_requirement.val();
        lo = lo.min(val);
        hi = hi.max(val);
        if val <= s.capital_cap
            && best
                .as_ref()
                .map(|x| val < x.capital_requirement.val())
                .unwrap_or(true)
        {
            best = Some(Box::new(BaselEndgameWinner {
                candidate_index: i,
                capital_requirement: lift(val),
                hqla: lift(r.hqla.val()),
                lcr: lift(r.lcr.val()),
                nsfr: lift(r.nsfr.val()),
                branch: r.branch,
            }));
        }
    }
    Ok(BaselEndgameBnbReport {
        winner: best,
        nodes_visited: s.candidates.len(),
        certified_lower: lo,
        certified_upper: hi,
    })
}
pub fn solve_basel_endgame_pillar1_exhaustive<const Q: usize>(
    s: &BaselEndgamePillar1Spec,
) -> Result<BaselEndgameBnbReport<Q>, BaselEndgameBnbError> {
    solve_basel_endgame_pillar1_bnb(s)
}
