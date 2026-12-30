use super::*;

// Exact finite, public-history games on resolved legal inputs.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ActorIdV11(pub String);
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExactValueV11 {
    pub numerator: i128,
    pub denominator: u128,
}
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum HistoryStepV11 {
    Arrive {
        node: usize,
    },
    Choose {
        node: usize,
        stage: usize,
        actor: ActorIdV11,
        action_id: String,
    },
}
pub type HistoryV11 = Vec<HistoryStepV11>;
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct DecisionKeyV11 {
    pub history: HistoryV11,
    pub node: usize,
    pub stage: usize,
    pub actor: ActorIdV11,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExactProfileV11 {
    pub choices: BTreeMap<DecisionKeyV11, String>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CertificateScopeV11 {
    Root,
    RootAndEveryFeasibleSubgame,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExactVerifyConfigV11 {
    pub scope: CertificateScopeV11,
    pub epsilon_fen: ExactRatio,
    pub max_histories: usize,
    pub max_action_evaluations: usize,
    pub max_depth: usize,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExactCoverageV11 {
    Complete,
    Incomplete {
        reason: String,
        first_uncovered: HistoryV11,
    },
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExactDeviationV11 {
    pub actor: ActorIdV11,
    pub incumbent_root_fen: ExactValueV11,
    pub best_response_root_fen: ExactValueV11,
    pub root_gain_fen: ExactRatio,
    pub max_subgame_gain_fen: ExactRatio,
    pub witness_start: HistoryV11,
    pub changed_strategy: ExactProfileV11,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExactCertificateV11 {
    pub coverage: ExactCoverageV11,
    pub scope: CertificateScopeV11,
    pub actors: Vec<ExactDeviationV11>,
    pub epsilon_equilibrium: Option<bool>,
    pub histories_checked: usize,
    pub action_evaluations: usize,
}
#[derive(Clone, Debug)]
pub struct ExactGameResultV11 {
    pub values_fen: BTreeMap<ActorIdV11, ExactValueV11>,
    pub policy: ExactProfileV11,
    pub explored_histories: usize,
    pub certificate: Option<ExactCertificateV11>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExactEdgeV11 {
    pub child: usize,
    pub probability: ExactRatio,
    pub discount: ExactRatio,
}

// Joint encumbrance state across one listed issuer, EB sponsor, and share register.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JointEncumbranceV11 {
    Free,
    EbTrust { trust_id: String },
    SponsorPledge { facility_id: String },
}
#[derive(Clone, Debug)]
pub struct JointShareLotV11 {
    pub lot_id: String,
    pub registered_holder: ActorIdV11,
    pub residual_owner: ActorIdV11,
    pub shares: u64,
    pub registered_at: InstitutionalInstant,
    pub transferable_from: Date,
    pub encumbrance: JointEncumbranceV11,
    pub judicially_blocked: bool,
}
#[derive(Clone, Debug)]
pub struct ResolvedVoteMandateV11 {
    pub source_id: String,
    pub lot_id: String,
    pub voting_actor: ActorIdV11,
    pub recusal_owner: ActorIdV11,
}
#[derive(Clone, Debug)]
pub struct JointVoteSnapshotV11 {
    pub record_at: InstitutionalInstant,
    pub recusal_at: InstitutionalInstant,
    pub record_votes_by_owner_actor: BTreeMap<(ActorIdV11, ActorIdV11), u64>,
    pub votes_by_actor: BTreeMap<ActorIdV11, u64>,
    pub recused_owners: BTreeSet<ActorIdV11>,
    pub ballots: BTreeMap<ActorIdV11, bool>,
}
#[derive(Clone, Debug)]
pub enum JointDeliveryKindV11 {
    CbNewIssue,
    EbExistingTrust,
}
#[derive(Clone, Debug)]
pub struct JointDeliveryV11 {
    pub delivery_id: String,
    pub owner: ActorIdV11,
    pub kind: JointDeliveryKindV11,
    pub shares: u64,
    pub source_lots: Vec<(String, u64)>,
    pub elected_at: InstitutionalInstant,
    pub register_at: InstitutionalInstant,
    pub sale_from: Date,
    pub remainder_fen: Fen,
    pub bond_units: u64,
    pub principal_fen: Fen,
}
#[derive(Clone, Debug)]
pub struct JointFacilityOfferV11 {
    pub facility_id: String,
    pub lender: ActorIdV11,
    pub borrower: ActorIdV11,
    pub advance_fen: Fen,
    pub repayment_fen: Fen,
    pub funding_at: InstitutionalInstant,
    pub repayment_at: InstitutionalInstant,
    pub collateral_lots: Vec<String>,
    pub max_ltv: ExactRatio,
}
#[derive(Clone, Debug)]
pub struct JointFacilityDebtV11 {
    pub offer: JointFacilityOfferV11,
    pub outstanding_fen: Fen,
}
#[derive(Clone, Debug)]
pub struct DualCbEbStateV11 {
    pub last_processed: Option<InstitutionalInstant>,
    pub actor_cash_fen: BTreeMap<ActorIdV11, Fen>,
    pub issuer_cash_fen: Fen,
    pub issuer_noncash_value_fen: Fen,
    pub trust_cash_fen: Fen,
    pub cb_units: BTreeMap<ActorIdV11, u64>,
    pub eb_units: BTreeMap<ActorIdV11, u64>,
    pub retired_cb_units: u64,
    pub retired_eb_units: u64,
    pub issued_cb_conversion_shares: u64,
    pub cb_strike_fen: Fen,
    pub share_lots: Vec<JointShareLotV11>,
    pub pending_deliveries: Vec<JointDeliveryV11>,
    pub requested_facilities: BTreeSet<String>,
    pub facilities: Vec<JointFacilityDebtV11>,
    pub reset_proposal_fen: Option<Fen>,
    pub vote_snapshot: Option<JointVoteSnapshotV11>,
}
#[derive(Clone, Debug)]
pub enum DualCbEbActionV11 {
    Wait,
    ProposeReset { strike_fen: Fen },
    VoteReset { approve: bool },
    ConvertCb { units: u64 },
    ExchangeEb { units: u64 },
    TopUpTrust { lot_id: String },
    RequestFacility { facility_id: String },
    ConsentFacility { facility_id: String, accept: bool },
    RepayFacility { facility_id: String },
}
#[derive(Clone, Debug)]
pub struct DualCbEbStageV11 {
    pub actor: ActorIdV11,
    pub actions: Vec<(String, DualCbEbActionV11)>,
}
#[derive(Clone, Debug)]
pub struct DualCbEbNodeV11 {
    pub at: InstitutionalInstant,
    pub cash_open: bool,
    pub securities_open: bool,
    pub issuer_noncash_value_fen: Fen,
    pub stages: Vec<DualCbEbStageV11>,
    pub successors: Vec<ExactEdgeV11>,
}
#[derive(Clone, Debug)]
pub struct DualCbEbConfigV11 {
    pub initial: DualCbEbStateV11,
    pub controller: ActorIdV11,
    pub eb_sponsor: ActorIdV11,
    pub trustee: ActorIdV11,
    pub trust_id: String,
    pub initial_listed_shares: u64,
    pub issued_cb_units: u64,
    pub issued_eb_units: u64,
    pub cb_principal_per_unit_fen: Fen,
    pub eb_principal_per_unit_fen: Fen,
    pub eb_exchange_price_fen: Fen,
    pub vote_mandates: Vec<ResolvedVoteMandateV11>,
    pub record_at: InstitutionalInstant,
    pub recusal_at: InstitutionalInstant,
    pub meeting_at: InstitutionalInstant,
    pub lawful_reset_floor_fen: ExactRatio,
    pub quorum_shares: u64,
    pub facilities: Vec<JointFacilityOfferV11>,
    pub control_vote_fraction: ExactRatio,
    pub controller_control_value_fen: Fen,
    pub max_histories: usize,
    pub max_actions_per_stage: usize,
    pub max_depth: usize,
}
#[derive(Clone, Debug)]
pub struct DualCbEbTransitionV11 {
    pub state: DualCbEbStateV11,
    pub cash_residual_fen: i128,
    pub listed_title_residual: i128,
    pub cb_unit_residual: i128,
    pub eb_unit_residual: i128,
}

pub(crate) fn v11_numeric() -> CbPricingError {
    CbPricingError::Solver("V11 exact arithmetic exceeds 128-bit representation".into())
}
pub(crate) fn v11_add(a: u128, b: u128) -> Result<u128, CbPricingError> {
    a.checked_add(b).ok_or_else(v11_numeric)
}
pub(crate) fn v11_mul(a: u128, b: u128) -> Result<u128, CbPricingError> {
    a.checked_mul(b).ok_or_else(v11_numeric)
}
pub(crate) fn v11_sub(a: u128, b: u128) -> Result<u128, CbPricingError> {
    a.checked_sub(b)
        .ok_or_else(|| invalid("V11 negative unsigned balance"))
}
pub(crate) fn v11_sum(xs: impl IntoIterator<Item = u128>) -> Result<u128, CbPricingError> {
    xs.into_iter().try_fold(0, v11_add)
}
pub(crate) fn v11_tail(message: &str) -> CbPricingError {
    CbPricingError::UnsupportedClause(format!("incomplete V11 continuation: {message}"))
}
// Continued fractions: every reciprocal reverses the comparison order.
pub(crate) fn v11_unsigned_cmp(
    mut a: u128,
    mut b: u128,
    mut c: u128,
    mut d: u128,
) -> Result<std::cmp::Ordering, CbPricingError> {
    if b == 0 || d == 0 {
        return Err(invalid("zero exact denominator"));
    }
    let mut reverse = false;
    loop {
        let (q, r, t, u) = (a / b, a % b, c / d, c % d);
        let order = if q != t {
            Some(q.cmp(&t))
        } else if r == 0 || u == 0 {
            Some(r.cmp(&u))
        } else {
            None
        };
        if let Some(order) = order {
            return Ok(if reverse { order.reverse() } else { order });
        }
        (a, b, c, d) = (b, r, d, u);
        reverse = !reverse;
    }
}
pub(crate) fn v11_ratio_cmp(
    a: &ExactRatio,
    b: &ExactRatio,
) -> Result<std::cmp::Ordering, CbPricingError> {
    v11_unsigned_cmp(a.numerator, a.denominator, b.numerator, b.denominator)
}
pub(crate) fn v11_ceil(a: &ExactRatio) -> Result<u128, CbPricingError> {
    let a = a.checked()?;
    v11_add(
        a.numerator / a.denominator,
        u128::from(a.numerator % a.denominator != 0),
    )
}
impl ExactValueV11 {
    pub fn new(numerator: i128, denominator: u128) -> Result<Self, CbPricingError> {
        Self::magnitude(numerator < 0, numerator.unsigned_abs(), denominator)
    }
    pub(crate) fn magnitude(negative: bool, n: u128, d: u128) -> Result<Self, CbPricingError> {
        if d == 0 {
            return Err(invalid("zero exact denominator"));
        }
        let g = inst_gcd(n, d);
        let n = n / g;
        let numerator = if negative {
            0i128.checked_sub_unsigned(n)
        } else {
            i128::try_from(n).ok()
        }
        .ok_or_else(v11_numeric)?;
        Ok(Self {
            numerator,
            denominator: d / g,
        })
    }
    pub fn from_fen(fen: Fen) -> Result<Self, CbPricingError> {
        Self::magnitude(false, fen, 1)
    }
    pub fn checked_cmp(&self, b: &Self) -> Result<std::cmp::Ordering, CbPricingError> {
        if self.denominator == 0 || b.denominator == 0 {
            return Err(invalid("zero exact denominator"));
        }
        let a_negative = self.numerator < 0;
        let b_negative = b.numerator < 0;
        if a_negative != b_negative {
            return Ok(if a_negative {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Greater
            });
        }
        let order = v11_unsigned_cmp(
            self.numerator.unsigned_abs(),
            self.denominator,
            b.numerator.unsigned_abs(),
            b.denominator,
        )?;
        Ok(if a_negative { order.reverse() } else { order })
    }
    fn combine(&self, other: &Self, subtract: bool) -> Result<(bool, ExactRatio), CbPricingError> {
        let a = ExactRatio::new(self.numerator.unsigned_abs(), self.denominator)?;
        let b = ExactRatio::new(other.numerator.unsigned_abs(), other.denominator)?;
        let negative = self.numerator < 0;
        let (flip, value) = a
            .net(&b, negative ^ (other.numerator < 0) ^ subtract)
            .ok_or_else(v11_numeric)?;
        Ok((negative ^ flip, value))
    }
    pub fn checked_add(&self, other: &Self) -> Result<Self, CbPricingError> {
        let (negative, value) = self.combine(other, false)?;
        Self::magnitude(negative, value.numerator, value.denominator)
    }
    pub fn checked_sub(&self, other: &Self) -> Result<Self, CbPricingError> {
        let (negative, value) = self.combine(other, true)?;
        Self::magnitude(negative, value.numerator, value.denominator)
    }
    pub fn checked_mul(&self, other: &Self) -> Result<Self, CbPricingError> {
        let a = ExactRatio::new(self.numerator.unsigned_abs(), self.denominator)?;
        let b = ExactRatio::new(other.numerator.unsigned_abs(), other.denominator)?;
        let g = inst_gcd(a.numerator, b.denominator);
        let h = inst_gcd(b.numerator, a.denominator);
        Self::magnitude(
            (self.numerator < 0) ^ (other.numerator < 0),
            v11_mul(a.numerator / g, b.numerator / h)?,
            v11_mul(a.denominator / h, b.denominator / g)?,
        )
    }
    pub fn checked_div(&self, other: &Self) -> Result<Self, CbPricingError> {
        let a = ExactRatio::new(self.numerator.unsigned_abs(), self.denominator)?;
        let b = ExactRatio::new(other.numerator.unsigned_abs(), other.denominator)?;
        if b.numerator == 0 {
            return Err(invalid("exact division by zero"));
        }
        let g = inst_gcd(a.numerator, b.numerator);
        let h = inst_gcd(b.denominator, a.denominator);
        Self::magnitude(
            (self.numerator < 0) ^ (other.numerator < 0),
            v11_mul(a.numerator / g, b.denominator / h)?,
            v11_mul(a.denominator / h, b.numerator / g)?,
        )
    }
    pub(crate) fn scale(&self, b: &ExactRatio) -> Result<Self, CbPricingError> {
        let a = ExactRatio::new(self.numerator.unsigned_abs(), self.denominator)?;
        let b = b.checked()?;
        let g = inst_gcd(a.numerator, b.denominator);
        let h = inst_gcd(b.numerator, a.denominator);
        Self::magnitude(
            self.numerator < 0,
            v11_mul(a.numerator / g, b.numerator / h)?,
            v11_mul(a.denominator / h, b.denominator / g)?,
        )
    }
}
pub(crate) fn v11_gain(b: &ExactValueV11, v: &ExactValueV11) -> Result<ExactRatio, CbPricingError> {
    if b.checked_cmp(v)? != std::cmp::Ordering::Greater {
        return Ok(ExactRatio::integer(0));
    }
    Ok(b.combine(v, true)?.1)
}

pub(crate) use crate::__internal_test_hooks::{V11Game, V11Values};

macro_rules! impl_v11_game_header {
    ($state:ty) => {
        $crate::governance::impl_v11_game_header!($state, initial: initial, nodes: nodes);
    };
    ($state:ty, initial: $($init:ident).+, nodes: $($nodes:ident).+) => {
        $crate::governance::impl_v11_game_header!(
            $state,
            initial: $($init).+,
            nodes: $($nodes).+,
            at: |this, n| &this.$($nodes).+[n].at
        );
    };
    ($state:ty, initial: $($init:ident).+, nodes: $($nodes:ident).+, at: |$this:ident, $n:ident| $at:expr) => {
        type State = $state;
        fn initial(&self) -> Self::State {
            self.$($init).+.clone()
        }
        fn len(&self) -> usize {
            self.$($nodes).+.len()
        }
        fn at(&self, $n: usize) -> &$crate::governance::InstitutionalInstant {
            let $this = self;
            $at
        }
        fn edges(&self, n: usize) -> &[$crate::governance::ExactEdgeV11] {
            &self.$($nodes).+[n].successors
        }
        fn stages(&self, n: usize) -> usize {
            self.$($nodes).+[n].stages.len()
        }
        fn menu(&self, n: usize, k: usize) -> (&$crate::governance::ActorIdV11, Vec<&str>) {
            let stage = &self.$($nodes).+[n].stages[k];
            (
                &stage.actor,
                stage.actions.iter().map(|x| x.0.as_str()).collect(),
            )
        }
    };
}
pub(crate) use impl_v11_game_header;
struct V11Tree {
    history: HistoryV11,
    decision: Option<DecisionKeyV11>,
    children: Vec<(String, ExactRatio, usize)>,
    value: Option<V11Values>,
}
struct V11Build<'a, G> {
    game: &'a G,
    limits: &'a ExactVerifyConfigV11,
    tree: Vec<V11Tree>,
    actions: usize,
    uncovered: HistoryV11,
}
impl<G: V11Game> V11Build<'_, G> {
    fn walk(
        &mut self,
        state: G::State,
        n: usize,
        stage: usize,
        history: HistoryV11,
        depth: usize,
    ) -> Result<Option<usize>, CbPricingError> {
        self.uncovered = history.clone();
        if self.tree.len() >= self.limits.max_histories || depth > self.limits.max_depth {
            return Err(CbPricingError::ResourceLimit(
                "V11 history/depth budget".into(),
            ));
        }
        let index = self.tree.len();
        self.tree.push(V11Tree {
            history: history.clone(),
            decision: None,
            children: vec![],
            value: None,
        });
        if stage < self.game.stages(n) {
            let (actor, menu) = self.game.menu(n, stage);
            let actor = actor.clone();
            let mut menu = menu
                .into_iter()
                .enumerate()
                .map(|(i, id)| (id.to_string(), i))
                .collect::<Vec<_>>();
            menu.sort();
            self.tree[index].decision = Some(DecisionKeyV11 {
                history: history.clone(),
                node: n,
                stage,
                actor: actor.clone(),
            });
            for (id, a) in menu {
                self.actions = self.actions.checked_add(1).ok_or_else(v11_numeric)?;
                if self.actions > self.limits.max_action_evaluations {
                    return Err(CbPricingError::ResourceLimit("V11 action budget".into()));
                }
                let next = match self.game.action(&state, n, stage, a) {
                    Ok(s) => s,
                    Err(e) if is_infeasible_institutional(&e) => continue,
                    Err(e) => return Err(e),
                };
                let mut path = history.clone();
                path.push(HistoryStepV11::Choose {
                    node: n,
                    stage,
                    actor: actor.clone(),
                    action_id: id.clone(),
                });
                if let Some(child) = self.walk(next, n, stage + 1, path, depth + 1)? {
                    self.tree[index]
                        .children
                        .push((id, ExactRatio::integer(1), child));
                }
            }
            if self.tree[index].children.is_empty() {
                if stage == 0 {
                    return Err(v11_tail("empty feasible menu"));
                }
                self.tree.truncate(index);
                return Ok(None);
            }
        } else {
            let state = match self.game.finish(&state, n) {
                Ok(state) => state,
                Err(e) if is_infeasible_institutional(&e) => {
                    self.tree.truncate(index);
                    return Ok(None);
                }
                Err(e) => return Err(e),
            };
            if self.game.edges(n).is_empty() {
                let values = self.game.terminal(&state, n)?;
                let actors: BTreeSet<_> = self.game.actors().into_iter().collect();
                if values.keys().cloned().collect::<BTreeSet<_>>() != actors {
                    return Err(invalid("exact terminal actor/payoff set is incomplete"));
                }
                for value in values.values() {
                    ExactValueV11::new(value.numerator, value.denominator)?;
                }
                self.tree[index].value = Some(values);
            } else {
                let mut edges = self.game.edges(n).to_vec();
                edges.sort_by_key(|e| e.child);
                for e in edges {
                    if e.probability.numerator == 0 {
                        continue;
                    }
                    let mut path = history.clone();
                    path.push(HistoryStepV11::Arrive { node: e.child });
                    self.uncovered = path.clone();
                    let child_state = self.game.enter(&state, e.child)?;
                    let child = self
                        .walk(child_state, e.child, 0, path, depth + 1)?
                        .ok_or_else(|| v11_tail("empty feasible menu"))?;
                    self.tree[index].children.push((
                        String::new(),
                        e.probability.times(&e.discount)?,
                        child,
                    ));
                }
            }
        }
        Ok(Some(index))
    }
}
fn v11_geometry<G: V11Game>(
    game: &G,
    limits: &ExactVerifyConfigV11,
    max_menu: usize,
) -> Result<(), CbPricingError> {
    limits.epsilon_fen.checked()?;
    if game.len() == 0 || limits.max_depth == 0 || limits.max_depth > 256 || max_menu == 0 {
        return Err(invalid("invalid exact game geometry"));
    }
    let declared = game.actors();
    let actors: BTreeSet<_> = declared.iter().cloned().collect();
    if actors.len() != declared.len() || actors.iter().any(|a| a.0.is_empty()) {
        return Err(invalid("duplicate or empty exact game actor"));
    }
    for n in 0..game.len() {
        if game.stages(n) > 128 {
            return Err(CbPricingError::ResourceLimit("V11 stage budget".into()));
        }
        let mut probability = ExactRatio::integer(0);
        let mut children = BTreeSet::new();
        for e in game.edges(n) {
            e.probability.checked()?;
            e.discount.checked()?;
            if e.child >= game.len()
                || e.child == n
                || game.at(e.child) <= game.at(n)
                || e.discount.numerator == 0
                || !children.insert(e.child)
            {
                return Err(invalid("invalid exact chance edge/time/discount"));
            }
            probability = probability.plus(&e.probability)?;
        }
        if !game.edges(n).is_empty() && probability != ExactRatio::integer(1) {
            return Err(invalid("exact probabilities must sum to one"));
        }
        game.validate_node(n)?;
        for k in 0..game.stages(n) {
            let (actor, menu) = game.menu(n, k);
            if actor.0.is_empty() || !actors.contains(actor) {
                return Err(invalid("undeclared or invalid exact actor"));
            }
            if menu.len() > max_menu {
                return Err(CbPricingError::ResourceLimit("V11 menu budget".into()));
            }
            inst_unique(menu)?;
        }
    }
    Ok(())
}
fn v11_value(values: &V11Values, actor: &ActorIdV11) -> ExactValueV11 {
    values.get(actor).cloned().unwrap_or(ExactValueV11 {
        numerator: 0,
        denominator: 1,
    })
}
fn v11_weighted(tree: &V11Tree, values: &[V11Values]) -> Result<V11Values, CbPricingError> {
    let mut result = BTreeMap::new();
    for (_, weight, child) in &tree.children {
        for (actor, value) in &values[*child] {
            let old = v11_value(&result, actor);
            result.insert(actor.clone(), old.checked_add(&value.scale(weight)?)?);
        }
    }
    Ok(result)
}
pub(crate) fn v11_solve<G: V11Game>(
    game: &G,
    limits: &ExactVerifyConfigV11,
    max_menu: usize,
) -> Result<ExactGameResultV11, CbPricingError> {
    v11_geometry(game, limits, max_menu)?;
    let mut b = V11Build {
        game,
        limits,
        tree: vec![],
        actions: 0,
        uncovered: vec![],
    };
    let mut root = game.initial_history();
    root.push(HistoryStepV11::Arrive { node: 0 });
    b.walk(game.enter(&game.initial(), 0)?, 0, 0, root, 0)?
        .ok_or_else(|| v11_tail("empty feasible menu"))?;
    let mut values = vec![V11Values::new(); b.tree.len()];
    let mut policy = ExactProfileV11 {
        choices: BTreeMap::new(),
    };
    for (i, t) in b.tree.iter().enumerate().rev() {
        values[i] = if let Some(v) = &t.value {
            v.clone()
        } else if let Some(key) = &t.decision {
            let mut best = &t.children[0];
            for c in &t.children[1..] {
                if v11_value(&values[c.2], &key.actor)
                    .checked_cmp(&v11_value(&values[best.2], &key.actor))?
                    .is_gt()
                {
                    best = c;
                }
            }
            policy.choices.insert(key.clone(), best.0.clone());
            values[best.2].clone()
        } else {
            v11_weighted(t, &values)?
        };
    }
    Ok(ExactGameResultV11 {
        values_fen: values.remove(0),
        policy,
        explored_histories: b.tree.len(),
        certificate: None,
    })
}
pub(crate) fn v11_verify<G: V11Game>(
    game: &G,
    limits: &ExactVerifyConfigV11,
    max_menu: usize,
    profile: &ExactProfileV11,
) -> Result<ExactCertificateV11, CbPricingError> {
    match v11_geometry(game, limits, max_menu) {
        Ok(()) => {}
        Err(CbPricingError::ResourceLimit(reason)) => {
            return Ok(ExactCertificateV11 {
                coverage: ExactCoverageV11::Incomplete {
                    reason,
                    first_uncovered: vec![HistoryStepV11::Arrive { node: 0 }],
                },
                scope: limits.scope,
                actors: vec![],
                epsilon_equilibrium: None,
                histories_checked: 0,
                action_evaluations: 0,
            });
        }
        Err(error) => return Err(error),
    }
    let mut root = game.initial_history();
    root.push(HistoryStepV11::Arrive { node: 0 });
    let mut b = V11Build {
        game,
        limits,
        tree: vec![],
        actions: 0,
        uncovered: root.clone(),
    };
    let built = game
        .enter(&game.initial(), 0)
        .and_then(|s| b.walk(s, 0, 0, root.clone(), 0))
        .and_then(|root| root.ok_or_else(|| v11_tail("empty feasible menu")));
    let incomplete = |reason: String, history, histories, actions| ExactCertificateV11 {
        coverage: ExactCoverageV11::Incomplete {
            reason,
            first_uncovered: history,
        },
        scope: limits.scope,
        actors: vec![],
        epsilon_equilibrium: None,
        histories_checked: histories,
        action_evaluations: actions,
    };
    match built {
        Ok(_) => {}
        Err(CbPricingError::UnsupportedClause(reason) | CbPricingError::ResourceLimit(reason)) => {
            return Ok(incomplete(reason, b.uncovered, b.tree.len(), b.actions));
        }
        Err(e) => return Err(e),
    }
    let tree = b.tree;
    let keys: BTreeSet<_> = tree.iter().filter_map(|t| t.decision.as_ref()).collect();
    if profile.choices.keys().any(|key| !keys.contains(key)) {
        return Err(invalid("extraneous exact policy key"));
    }
    let mut chosen = vec![0; tree.len()];
    for (i, t) in tree.iter().enumerate() {
        if let Some(key) = &t.decision {
            let Some(child) = profile
                .choices
                .get(key)
                .and_then(|id| t.children.iter().position(|c| &c.0 == id))
            else {
                return Ok(incomplete(
                    "missing or infeasible history policy".into(),
                    t.history.clone(),
                    tree.len(),
                    b.actions,
                ));
            };
            chosen[i] = child;
        }
    }
    let mut incumbent = vec![V11Values::new(); tree.len()];
    for (i, t) in tree.iter().enumerate().rev() {
        incumbent[i] = if let Some(v) = &t.value {
            v.clone()
        } else if t.decision.is_some() {
            incumbent[t.children[chosen[i]].2].clone()
        } else {
            v11_weighted(t, &incumbent)?
        };
    }
    let mut actors = game.actors();
    actors.sort();
    actors.dedup();
    let mut deviations = vec![];
    let mut equilibrium = true;
    for actor in actors {
        let mut response = vec![V11Values::new(); tree.len()];
        let mut best_choices = chosen.clone();
        for (i, t) in tree.iter().enumerate().rev() {
            response[i] = if let Some(v) = &t.value {
                v.clone()
            } else if let Some(key) = &t.decision {
                if key.actor == actor {
                    best_choices[i] = 0;
                    for (j, c) in t.children.iter().enumerate().skip(1) {
                        if v11_value(&response[c.2], &actor)
                            .checked_cmp(&v11_value(
                                &response[t.children[best_choices[i]].2],
                                &actor,
                            ))?
                            .is_gt()
                        {
                            best_choices[i] = j;
                        }
                    }
                }
                response[t.children[best_choices[i]].2].clone()
            } else {
                v11_weighted(t, &response)?
            };
        }
        let v = v11_value(&incumbent[0], &actor);
        let best = v11_value(&response[0], &actor);
        let root_gain = v11_gain(&best, &v)?;
        let mut max_gain = root_gain.clone();
        let mut start = 0;
        if matches!(
            limits.scope,
            CertificateScopeV11::RootAndEveryFeasibleSubgame
        ) {
            for i in 0..tree.len() {
                let gain = v11_gain(
                    &v11_value(&response[i], &actor),
                    &v11_value(&incumbent[i], &actor),
                )?;
                if v11_ratio_cmp(&gain, &max_gain)?.is_gt() {
                    max_gain = gain;
                    start = i;
                }
            }
        }
        equilibrium &= !v11_ratio_cmp(&max_gain, &limits.epsilon_fen)?.is_gt();
        let mut changes = BTreeMap::new();
        let mut stack = vec![start];
        while let Some(i) = stack.pop() {
            let t = &tree[i];
            if let Some(key) = &t.decision {
                let c = &t.children[best_choices[i]];
                if key.actor == actor && best_choices[i] != chosen[i] {
                    changes.insert(key.clone(), c.0.clone());
                }
                stack.push(c.2);
            } else {
                stack.extend(t.children.iter().rev().map(|c| c.2));
            }
        }
        deviations.push(ExactDeviationV11 {
            actor,
            incumbent_root_fen: v,
            best_response_root_fen: best,
            root_gain_fen: root_gain,
            max_subgame_gain_fen: max_gain,
            witness_start: tree[start].history.clone(),
            changed_strategy: ExactProfileV11 { choices: changes },
        });
    }
    Ok(ExactCertificateV11 {
        coverage: ExactCoverageV11::Complete,
        scope: limits.scope,
        actors: deviations,
        epsilon_equilibrium: Some(equilibrium),
        histories_checked: tree.len(),
        action_evaluations: b.actions,
    })
}

fn joint_cash(s: &DualCbEbStateV11) -> Result<Fen, CbPricingError> {
    v11_sum(
        s.actor_cash_fen
            .values()
            .copied()
            .chain([s.issuer_cash_fen, s.trust_cash_fen]),
    )
}
fn joint_validate(cfg: &DualCbEbConfigV11, s: &DualCbEbStateV11) -> Result<(), CbPricingError> {
    cfg.lawful_reset_floor_fen.checked()?;
    let fraction = cfg.control_vote_fraction.checked()?;
    if fraction.numerator > fraction.denominator
        || cfg.record_at > cfg.recusal_at
        || cfg.recusal_at > cfg.meeting_at
        || cfg.initial_listed_shares == 0
        || cfg.cb_principal_per_unit_fen == 0
        || cfg.eb_principal_per_unit_fen == 0
        || cfg.eb_exchange_price_fen == 0
        || s.cb_strike_fen == 0
        || cfg.trust_id.is_empty()
    {
        return Err(invalid("invalid joint ledger/legal terms"));
    }
    for actor in [&cfg.controller, &cfg.eb_sponsor, &cfg.trustee]
        .into_iter()
        .chain(s.cb_units.keys())
        .chain(s.eb_units.keys())
        .chain(
            s.share_lots
                .iter()
                .flat_map(|l| [&l.registered_holder, &l.residual_owner]),
        )
    {
        if actor.0.is_empty() || !s.actor_cash_fen.contains_key(actor) {
            return Err(invalid("joint actor lacks a unique cash account"));
        }
    }
    inst_unique(s.share_lots.iter().map(|l| l.lot_id.as_str()))?;
    inst_unique(s.pending_deliveries.iter().map(|d| d.delivery_id.as_str()))?;
    inst_unique(cfg.facilities.iter().map(|f| f.facility_id.as_str()))?;
    inst_unique(s.facilities.iter().map(|f| f.offer.facility_id.as_str()))?;
    inst_unique(cfg.vote_mandates.iter().map(|m| m.lot_id.as_str()))?;
    inst_unique(cfg.vote_mandates.iter().map(|m| m.source_id.as_str()))?;
    if s.share_lots
        .iter()
        .any(|l| l.transferable_from < l.registered_at.date)
    {
        return Err(invalid("joint transferability precedes registration"));
    }
    if let Some(v) = &s.vote_snapshot {
        if v.record_at != cfg.record_at
            || v.recusal_at != cfg.recusal_at
            || v.record_votes_by_owner_actor.keys().any(|(owner, actor)| {
                !s.actor_cash_fen.contains_key(owner) || !s.actor_cash_fen.contains_key(actor)
            })
            || v.recused_owners
                .iter()
                .any(|a| !s.actor_cash_fen.contains_key(a))
        {
            return Err(invalid("unbound frozen vote snapshot"));
        }
        if v.record_at == v.recusal_at
            || s.last_processed
                .as_ref()
                .is_some_and(|at| at >= &v.recusal_at)
        {
            let mut eligible = BTreeMap::<ActorIdV11, u64>::new();
            for ((owner, actor), q) in &v.record_votes_by_owner_actor {
                if !v.recused_owners.contains(owner) {
                    let amount = eligible.entry(actor.clone()).or_default();
                    *amount = amount.checked_add(*q).ok_or_else(v11_numeric)?;
                }
            }
            if eligible != v.votes_by_actor
                || v.ballots
                    .keys()
                    .any(|a| eligible.get(a).copied().unwrap_or(0) == 0)
            {
                return Err(invalid("frozen votes disagree with recusal mandate"));
            }
        }
    }
    let pending_cb = v11_sum(
        s.pending_deliveries
            .iter()
            .filter(|d| matches!(d.kind, JointDeliveryKindV11::CbNewIssue))
            .map(|d| u128::from(d.shares)),
    )?;
    let pending_eb = v11_sum(
        s.pending_deliveries
            .iter()
            .filter(|d| matches!(d.kind, JointDeliveryKindV11::EbExistingTrust))
            .map(|d| u128::from(d.bond_units)),
    )?;
    if v11_add(
        v11_sum(s.share_lots.iter().map(|l| u128::from(l.shares)))?,
        pending_cb,
    )? != v11_add(
        u128::from(cfg.initial_listed_shares),
        u128::from(s.issued_cb_conversion_shares),
    )? || v11_add(
        v11_sum(s.cb_units.values().map(|q| u128::from(*q)))?,
        u128::from(s.retired_cb_units),
    )? != u128::from(cfg.issued_cb_units)
        || v11_add(
            v11_add(
                v11_sum(s.eb_units.values().map(|q| u128::from(*q)))?,
                pending_eb,
            )?,
            u128::from(s.retired_eb_units),
        )? != u128::from(cfg.issued_eb_units)
    {
        return Err(invalid("joint title/debt register does not close"));
    }
    let delivered_cb = v11_sum(
        s.share_lots
            .iter()
            .filter(|l| {
                l.lot_id.starts_with("cb:")
                    && !cfg
                        .initial
                        .share_lots
                        .iter()
                        .any(|old| old.lot_id == l.lot_id)
            })
            .map(|l| u128::from(l.shares)),
    )?;
    let initial_pending = v11_sum(
        cfg.initial
            .pending_deliveries
            .iter()
            .filter(|d| matches!(d.kind, JointDeliveryKindV11::CbNewIssue))
            .map(|d| u128::from(d.shares)),
    )?;
    let initial_delivered = v11_sub(
        u128::from(cfg.initial.issued_cb_conversion_shares),
        initial_pending,
    )?;
    if v11_add(v11_add(delivered_cb, pending_cb)?, initial_delivered)?
        != u128::from(s.issued_cb_conversion_shares)
    {
        return Err(invalid("CB conversion title does not close"));
    }
    let mut reserved = BTreeMap::<String, u128>::new();
    for d in &s.pending_deliveries {
        if !s.actor_cash_fen.contains_key(&d.owner)
            || d.register_at < d.elected_at
            || d.sale_from < d.register_at.date
            || d.bond_units == 0
        {
            return Err(invalid("invalid joint delivery clock/owner"));
        }
        let cb = matches!(d.kind, JointDeliveryKindV11::CbNewIssue);
        if d.principal_fen
            != v11_mul(
                u128::from(d.bond_units),
                if cb {
                    cfg.cb_principal_per_unit_fen
                } else {
                    cfg.eb_principal_per_unit_fen
                },
            )?
            || d.remainder_fen > d.principal_fen
            || (!cb
                && (d.principal_fen / cfg.eb_exchange_price_fen != u128::from(d.shares)
                    || d.principal_fen % cfg.eb_exchange_price_fen != d.remainder_fen))
        {
            return Err(invalid("delivery frozen principal basis mismatch"));
        }
        inst_unique(d.source_lots.iter().map(|(id, _)| id.as_str()))?;
        if matches!(d.kind, JointDeliveryKindV11::CbNewIssue) {
            // The configured strike reset becomes effective only after the meeting.
            let admissible = [cfg.initial.cb_strike_fen, s.cb_strike_fen];
            let valid = admissible.into_iter().any(|k| {
                k > 0
                    && (k == cfg.initial.cb_strike_fen || d.elected_at > cfg.meeting_at)
                    && d.principal_fen / k == u128::from(d.shares)
                    && d.principal_fen % k == d.remainder_fen
                    && (k == cfg.initial.cb_strike_fen
                        || v11_ratio_cmp(&ExactRatio::integer(k), &cfg.lawful_reset_floor_fen)
                            .is_ok_and(|o| !o.is_lt()))
            });
            if !valid {
                return Err(invalid("CB delivery lacks an admissible frozen strike"));
            }
            if !d.source_lots.is_empty() {
                return Err(invalid("CB issuance cannot consume trust title"));
            }
        } else {
            if v11_sum(d.source_lots.iter().map(|(_, q)| u128::from(*q)))? != u128::from(d.shares) {
                return Err(invalid("EB reservation does not close"));
            }
            for (id, q) in &d.source_lots {
                let l = s
                    .share_lots
                    .iter()
                    .find(|l| l.lot_id == *id)
                    .ok_or_else(|| invalid("missing reserved trust lot"))?;
                if l.encumbrance
                    != (JointEncumbranceV11::EbTrust {
                        trust_id: cfg.trust_id.clone(),
                    })
                {
                    return Err(invalid("EB reservation outside its trust"));
                }
                let total = reserved.entry(id.clone()).or_default();
                *total = v11_add(*total, u128::from(*q))?;
                if *total > u128::from(l.shares) {
                    return Err(invalid("duplicate/oversized EB reservation"));
                }
            }
        }
    }
    for l in &s.share_lots {
        match &l.encumbrance {
            JointEncumbranceV11::SponsorPledge { facility_id } => {
                if !s.facilities.iter().any(|d| {
                    d.offer.facility_id == *facility_id
                        && d.outstanding_fen > 0
                        && d.offer.collateral_lots.contains(&l.lot_id)
                        && d.offer.borrower == l.residual_owner
                }) {
                    return Err(invalid("pledge lacks a live facility identity"));
                }
            }
            JointEncumbranceV11::EbTrust { trust_id }
                if trust_id != &cfg.trust_id || l.registered_holder != cfg.trustee =>
            {
                return Err(invalid("wrong trust or nominal trustee"));
            }
            _ => {}
        }
    }
    for d in &s.facilities {
        let f = &d.offer;
        let original = cfg
            .initial
            .facilities
            .iter()
            .map(|d| &d.offer)
            .chain(&cfg.facilities)
            .find(|offer| offer.facility_id == f.facility_id)
            .ok_or_else(|| invalid("unknown joint facility debt"))?;
        if f.lender != original.lender
            || f.borrower != original.borrower
            || f.advance_fen != original.advance_fen
            || f.repayment_fen != original.repayment_fen
            || f.funding_at != original.funding_at
            || f.repayment_at != original.repayment_at
            || f.collateral_lots != original.collateral_lots
            || f.max_ltv.checked()? != original.max_ltv.checked()?
            || s.requested_facilities.contains(&f.facility_id)
        {
            return Err(invalid("joint debt differs from its funded facility"));
        }
        if d.outstanding_fen > 0 {
            if d.outstanding_fen != d.offer.repayment_fen {
                return Err(invalid("unsupported partial facility liability"));
            }
            for id in &d.offer.collateral_lots {
                if !s.share_lots.iter().any(|l| {
                    l.lot_id == *id
                        && l.encumbrance
                            == (JointEncumbranceV11::SponsorPledge {
                                facility_id: d.offer.facility_id.clone(),
                            })
                }) {
                    return Err(invalid("facility lacks exclusive pledged collateral"));
                }
            }
        }
    }
    for f in cfg
        .facilities
        .iter()
        .chain(s.facilities.iter().map(|d| &d.offer))
    {
        let ltv = f.max_ltv.checked()?;
        if ltv.numerator > ltv.denominator
            || f.advance_fen == 0
            || f.repayment_at <= f.funding_at
            || f.repayment_fen < f.advance_fen
            || f.borrower != cfg.eb_sponsor
            || f.lender == f.borrower
            || !s.actor_cash_fen.contains_key(&f.lender)
            || f.collateral_lots.is_empty()
        {
            return Err(invalid("invalid joint facility"));
        }
        inst_unique(f.collateral_lots.iter().map(String::as_str))?;
    }
    if s.actor_cash_fen
        .keys()
        .ne(cfg.initial.actor_cash_fen.keys())
        || joint_cash(s)? != joint_cash(&cfg.initial)?
    {
        return Err(invalid("joint cash register differs from opening ledger"));
    }
    Ok(())
}
fn joint_contracts(
    cb: &ResolvedConvertibleBond,
    eb: &ResolvedConvertibleBond,
    cfg: &DualCbEbConfigV11,
) -> Result<(), CbPricingError> {
    for (c, face) in [
        (cb, cfg.cb_principal_per_unit_fen),
        (eb, cfg.eb_principal_per_unit_fen),
    ] {
        lending_nominal_ratio(c)?;
        let spec = &c.spec.spec;
        if inst_decimal(spec.face_per_unit)?.times(&ExactRatio::integer(100))?
            != ExactRatio::integer(face)
            || !spec.coupons.is_empty()
            || !spec.corporate_actions.is_empty()
            || !spec.holder_puts.is_empty()
            || !spec.issuer_calls.is_empty()
            || spec.make_whole.is_some()
            || spec.maturity_redemption_pct != 100.0
            || spec.conversion.mandatory_conversion_date.is_some()
            || spec.default_terms.default_date.is_some()
            || spec.credit_support.guarantor.is_some()
            || (spec.instrument_class != InstrumentClass::Exchangeable
                && spec.credit_support.secured)
            || !spec.conversion.fractional_cash_in_lieu
            || !spec.conversion_settlement.fractional_cash_in_lieu
            || spec.currency != crate::Currency::Cny
        {
            return Err(CbPricingError::UnsupportedClause("V11 joint game requires nominal par, coupon-free fen contracts without other cash clauses".into()));
        }
    }
    if !matches!(
        cb.spec.spec.instrument_class,
        InstrumentClass::PublicOffering | InstrumentClass::PrivatePlacement
    ) || eb.spec.spec.instrument_class != InstrumentClass::Exchangeable
        || cb.valuation_date != eb.valuation_date
        || cb.spec.spec.venue != eb.spec.spec.venue
    {
        return Err(invalid("joint CB/EB identity mismatch"));
    }
    joint_validate(cfg, &cfg.initial)
}
fn joint_mark(cfg: &DualCbEbConfigV11, s: &DualCbEbStateV11) -> Result<ExactRatio, CbPricingError> {
    let live = v11_mul(
        v11_sum(s.cb_units.values().map(|q| u128::from(*q)))?,
        cfg.cb_principal_per_unit_fen,
    )?;
    let remainder = v11_sum(
        s.pending_deliveries
            .iter()
            .filter(|d| matches!(d.kind, JointDeliveryKindV11::CbNewIssue))
            .map(|d| d.remainder_fen),
    )?;
    let liabilities = v11_add(live, remainder)?;
    let assets = v11_add(s.issuer_cash_fen, s.issuer_noncash_value_fen)?;
    ExactRatio::new(
        assets.saturating_sub(liabilities),
        v11_add(
            u128::from(cfg.initial_listed_shares),
            u128::from(s.issued_cb_conversion_shares),
        )?,
    )
}
fn joint_credit(
    s: &mut DualCbEbStateV11,
    actor: &ActorIdV11,
    cash: Fen,
) -> Result<(), CbPricingError> {
    let balance = s
        .actor_cash_fen
        .get_mut(actor)
        .ok_or_else(|| invalid("unknown joint cash actor"))?;
    *balance = v11_add(*balance, cash)?;
    Ok(())
}
fn joint_settle(
    s: &mut DualCbEbStateV11,
    cfg: &DualCbEbConfigV11,
    node: &DualCbEbNodeV11,
    calendar: &crate::ChinaExchangeCalendar,
) -> Result<(), CbPricingError> {
    let mut pending = std::mem::take(&mut s.pending_deliveries);
    pending.sort_by(|a, b| a.delivery_id.cmp(&b.delivery_id));
    for d in pending {
        let cb = matches!(d.kind, JointDeliveryKindV11::CbNewIssue);
        let account = if cb {
            &mut s.issuer_cash_fen
        } else {
            &mut s.trust_cash_fen
        };
        if d.register_at > node.at
            || !node.securities_open
            || (d.remainder_fen > 0 && (!node.cash_open || *account < d.remainder_fen))
        {
            s.pending_deliveries.push(d);
            continue;
        }
        if !cb
            && d.source_lots.iter().any(|(id, _)| {
                s.share_lots.iter().any(|l| {
                    l.lot_id == *id && (l.judicially_blocked || l.transferable_from > node.at.date)
                })
            })
        {
            s.pending_deliveries.push(d);
            continue;
        }
        *account -= d.remainder_fen;
        joint_credit(s, &d.owner, d.remainder_fen)?;
        for (id, q) in &d.source_lots {
            let l = s
                .share_lots
                .iter_mut()
                .find(|l| l.lot_id == *id)
                .ok_or_else(|| invalid("missing delivery lot"))?;
            l.shares = l.shares.checked_sub(*q).ok_or_else(v11_numeric)?;
        }
        if !cb {
            s.retired_eb_units = s
                .retired_eb_units
                .checked_add(d.bond_units)
                .ok_or_else(v11_numeric)?;
        }
        s.share_lots.push(JointShareLotV11 {
            lot_id: d.delivery_id,
            registered_holder: d.owner.clone(),
            residual_owner: d.owner,
            shares: d.shares,
            registered_at: node.at.clone(),
            transferable_from: d
                .sale_from
                .max(calendar.advance_business_days(node.at.date, 1)?),
            encumbrance: JointEncumbranceV11::Free,
            judicially_blocked: false,
        });
    }
    if s.retired_eb_units == cfg.issued_eb_units {
        for l in &mut s.share_lots {
            if matches!(&l.encumbrance, JointEncumbranceV11::EbTrust { trust_id } if trust_id == &cfg.trust_id)
            {
                l.encumbrance = JointEncumbranceV11::Free;
                l.registered_holder = l.residual_owner.clone();
            }
        }
        if node.cash_open {
            let cash = s.trust_cash_fen;
            s.trust_cash_fen = 0;
            joint_credit(s, &cfg.eb_sponsor, cash)?;
        }
    }
    Ok(())
}
fn joint_mandatory(
    cb: &ResolvedConvertibleBond,
    eb: &ResolvedConvertibleBond,
    cfg: &DualCbEbConfigV11,
    s: &mut DualCbEbStateV11,
    node: &DualCbEbNodeV11,
    maturity_cutoff: [bool; 2],
) -> Result<(), CbPricingError> {
    let cb_due = node.at.date >= lending_maturity(cb)?.0 && maturity_cutoff[0];
    let eb_due = node.at.date >= lending_maturity(eb)?.0 && maturity_cutoff[1];
    let cb_cash = if cb_due {
        v11_mul(
            v11_sum(s.cb_units.values().map(|q| u128::from(*q)))?,
            cfg.cb_principal_per_unit_fen,
        )?
    } else {
        0
    };
    let eb_cash = if eb_due {
        v11_mul(
            v11_sum(s.eb_units.values().map(|q| u128::from(*q)))?,
            cfg.eb_principal_per_unit_fen,
        )?
    } else {
        0
    };
    // Cash reserved for owned remainders is not available to another due obligation.
    let cb_reserved = v11_sum(
        s.pending_deliveries
            .iter()
            .filter(|d| matches!(d.kind, JointDeliveryKindV11::CbNewIssue))
            .map(|d| d.remainder_fen),
    )?;
    let eb_reserved = v11_sum(
        s.pending_deliveries
            .iter()
            .filter(|d| matches!(d.kind, JointDeliveryKindV11::EbExistingTrust))
            .map(|d| d.remainder_fen),
    )?;
    if (cb_cash > 0 || eb_cash > 0) && !node.cash_open
        || (cb_cash > 0 && v11_add(cb_cash, cb_reserved)? > s.issuer_cash_fen)
        || (eb_cash > 0 && v11_add(eb_cash, eb_reserved)? > s.trust_cash_fen)
    {
        return Err(v11_tail(
            "mandatory CB/EB cash requires funded insolvency continuation",
        ));
    }
    for d in &s.facilities {
        if d.outstanding_fen > 0
            && d.offer.repayment_at <= node.at
            && (!node.cash_open || s.actor_cash_fen[&d.offer.borrower] < d.outstanding_fen)
        {
            return Err(v11_tail(
                "mandatory facility cannot be funded by a noncash mark",
            ));
        }
    }
    for (is_cb, due, cash) in [(true, cb_due, cb_cash), (false, eb_due, eb_cash)] {
        if !due || cash == 0 {
            continue;
        }
        let units = if is_cb {
            std::mem::take(&mut s.cb_units)
        } else {
            std::mem::take(&mut s.eb_units)
        };
        for (a, q) in units {
            joint_credit(
                s,
                &a,
                v11_mul(
                    u128::from(q),
                    if is_cb {
                        cfg.cb_principal_per_unit_fen
                    } else {
                        cfg.eb_principal_per_unit_fen
                    },
                )?,
            )?;
            let retired = if is_cb {
                &mut s.retired_cb_units
            } else {
                &mut s.retired_eb_units
            };
            *retired = retired.checked_add(q).ok_or_else(v11_numeric)?;
        }
        if is_cb {
            s.issuer_cash_fen -= cash;
        } else {
            s.trust_cash_fen -= cash;
        }
    }
    let due = s
        .facilities
        .iter()
        .filter(|d| d.outstanding_fen > 0 && d.offer.repayment_at <= node.at)
        .map(|d| d.offer.facility_id.clone())
        .collect::<Vec<_>>();
    for id in due {
        joint_repay(s, node, &id, true)?;
    }
    Ok(())
}
fn joint_repay(
    s: &mut DualCbEbStateV11,
    node: &DualCbEbNodeV11,
    id: &str,
    mandatory: bool,
) -> Result<(), CbPricingError> {
    let i = s
        .facilities
        .iter()
        .position(|d| d.offer.facility_id == id && d.outstanding_fen > 0)
        .ok_or_else(|| inst_action("unknown live facility"))?;
    let d = s.facilities[i].clone();
    if !node.cash_open || s.actor_cash_fen[&d.offer.borrower] < d.outstanding_fen {
        return Err(if mandatory {
            v11_tail("mandatory facility shortfall")
        } else {
            inst_action("unfunded facility repayment")
        });
    }
    *s.actor_cash_fen
        .get_mut(&d.offer.borrower)
        .expect("validated actor") -= d.outstanding_fen;
    joint_credit(s, &d.offer.lender, d.outstanding_fen)?;
    s.facilities[i].outstanding_fen = 0;
    for l in &mut s.share_lots {
        if l.encumbrance
            == (JointEncumbranceV11::SponsorPledge {
                facility_id: id.into(),
            })
        {
            l.encumbrance = JointEncumbranceV11::Free;
        }
    }
    Ok(())
}
fn joint_enter(
    cb: &ResolvedConvertibleBond,
    eb: &ResolvedConvertibleBond,
    cfg: &DualCbEbConfigV11,
    input: &DualCbEbStateV11,
    node: &DualCbEbNodeV11,
) -> Result<DualCbEbStateV11, CbPricingError> {
    joint_validate(cfg, input)?;
    if input.last_processed.as_ref().is_some_and(|t| t >= &node.at)
        || node.at.date < cb.valuation_date
        || ((node.cash_open || node.securities_open)
            && !cb.calendar.is_business_day(node.at.date)?)
    {
        return Err(invalid("invalid joint time/settlement calendar"));
    }
    for t in [&cfg.record_at, &cfg.recusal_at, &cfg.meeting_at] {
        let recorded = input
            .vote_snapshot
            .as_ref()
            .is_some_and(|v| v.record_at == cfg.record_at && v.recusal_at == cfg.recusal_at)
            && t == &cfg.record_at;
        if !recorded && input.last_processed.as_ref().is_none_or(|last| last < t) && t < &node.at {
            return Err(v11_tail("missing vote record/recusal/meeting instant"));
        }
    }
    if (node.at.date > lending_maturity(cb)?.0 && s_live(&input.cb_units))
        || (node.at.date > lending_maturity(eb)?.0 && s_live(&input.eb_units))
    {
        return Err(v11_tail("overdue live root or skipped maturity"));
    }
    if input.share_lots.iter().any(|l| l.registered_at > node.at) {
        return Err(invalid("unregistered title must remain a pending delivery"));
    }
    for d in &input.pending_deliveries {
        let contract = match d.kind {
            JointDeliveryKindV11::CbNewIssue => cb,
            JointDeliveryKindV11::EbExistingTrust => eb,
        };
        let earliest = contract.calendar.advance_business_days(
            d.elected_at.date,
            contract.effective_conversion_settlement_lag()?,
        )?;
        if d.elected_at > node.at || d.register_at.date < earliest {
            return Err(invalid(
                "joint delivery predates election or contractual registration",
            ));
        }
    }
    if input.pending_deliveries.iter().any(|d| {
        input
            .last_processed
            .as_ref()
            .is_none_or(|last| last < &d.register_at)
            && d.register_at < node.at
    }) {
        return Err(v11_tail("skipped mandatory registration instant"));
    }
    for f in &input.facilities {
        if f.outstanding_fen > 0 && f.offer.repayment_at < node.at {
            return Err(v11_tail("skipped mandatory facility repayment"));
        }
    }
    let mut s = input.clone();
    s.issuer_noncash_value_fen = node.issuer_noncash_value_fen;
    joint_mandatory(cb, eb, cfg, &mut s, node, [false; 2])?;
    joint_settle(&mut s, cfg, node, &cb.calendar)?;
    if node.at == cfg.record_at {
        if s.vote_snapshot.is_some() {
            return Err(invalid("duplicate vote record"));
        }
        let mut record = BTreeMap::new();
        for m in &cfg.vote_mandates {
            let l = s
                .share_lots
                .iter()
                .find(|l| l.lot_id == m.lot_id)
                .ok_or_else(|| invalid("unresolved voting mandate lot"))?;
            if m.source_id.is_empty()
                || !s.actor_cash_fen.contains_key(&m.voting_actor)
                || !s.actor_cash_fen.contains_key(&m.recusal_owner)
            {
                return Err(invalid("unresolved vote authority"));
            }
            if l.registered_at <= node.at {
                let q = record
                    .entry((m.recusal_owner.clone(), m.voting_actor.clone()))
                    .or_insert(0u64);
                *q = q.checked_add(l.shares).ok_or_else(v11_numeric)?;
            }
        }
        s.vote_snapshot = Some(JointVoteSnapshotV11 {
            record_at: cfg.record_at.clone(),
            recusal_at: cfg.recusal_at.clone(),
            record_votes_by_owner_actor: record,
            votes_by_actor: BTreeMap::new(),
            recused_owners: BTreeSet::new(),
            ballots: BTreeMap::new(),
        });
    }
    if node.at == cfg.recusal_at {
        let v = s
            .vote_snapshot
            .as_mut()
            .ok_or_else(|| v11_tail("missing voting record"))?;
        v.recused_owners = s
            .cb_units
            .iter()
            .filter(|(_, q)| **q > 0)
            .map(|(a, _)| a.clone())
            .collect();
        for ((owner, actor), q) in &v.record_votes_by_owner_actor {
            if !v.recused_owners.contains(owner) {
                let n = v.votes_by_actor.entry(actor.clone()).or_default();
                *n = n.checked_add(*q).ok_or_else(v11_numeric)?;
            }
        }
    }
    if joint_cash(input)? != joint_cash(&s)? {
        return Err(invalid("joint mandatory cash residual"));
    }
    Ok(s)
}
fn s_live(units: &BTreeMap<ActorIdV11, u64>) -> bool {
    units.values().any(|q| *q > 0)
}
fn joint_action(
    cb: &ResolvedConvertibleBond,
    eb: &ResolvedConvertibleBond,
    cfg: &DualCbEbConfigV11,
    s: &mut DualCbEbStateV11,
    node: &DualCbEbNodeV11,
    actor: &ActorIdV11,
    action: &DualCbEbActionV11,
) -> Result<(), CbPricingError> {
    if !s.actor_cash_fen.contains_key(actor) {
        return Err(invalid("unknown acting entity"));
    }
    match action {
        DualCbEbActionV11::Wait => {}
        DualCbEbActionV11::ProposeReset { strike_fen } => {
            if actor != &cfg.controller
                || node.at > cfg.meeting_at
                || *strike_fen < v11_ceil(&cfg.lawful_reset_floor_fen)?
                || *strike_fen >= s.cb_strike_fen
                || *strike_fen == 0
                || *strike_fen
                    % match cb.spec.spec.conversion_settlement.price_decimals {
                        0 => 100,
                        1 => 10,
                        _ => 1,
                    }
                    != 0
                || s.reset_proposal_fen.is_some()
            {
                return Err(inst_action("reset lacks proposal authority or live bounds"));
            }
            s.reset_proposal_fen = Some(*strike_fen);
        }
        DualCbEbActionV11::VoteReset { approve } => {
            let v = s
                .vote_snapshot
                .as_mut()
                .ok_or_else(|| inst_action("no frozen vote"))?;
            if node.at < cfg.recusal_at
                || node.at > cfg.meeting_at
                || v.votes_by_actor.get(actor).copied().unwrap_or(0) == 0
                || v.ballots.contains_key(actor)
            {
                return Err(inst_action("ineligible/duplicate reset ballot"));
            }
            v.ballots.insert(actor.clone(), *approve);
        }
        DualCbEbActionV11::ConvertCb { units } | DualCbEbActionV11::ExchangeEb { units } => {
            let is_cb = matches!(action, DualCbEbActionV11::ConvertCb { .. });
            let c = if is_cb { cb } else { eb };
            let held = if is_cb {
                &mut s.cb_units
            } else {
                &mut s.eb_units
            };
            let q = held.get(actor).copied().unwrap_or(0);
            if *units == 0
                || *units > q
                || !c.conversion_is_available(node.at.date)
                || !c.calendar.is_business_day(node.at.date)?
                || u128::from(*units)
                    < v11_ceil(&inst_decimal(
                        c.spec
                            .spec
                            .conversion
                            .minimum_units
                            .max(c.spec.spec.conversion_settlement.minimum_units),
                    )?)?
            {
                return Err(inst_action(
                    "unavailable conversion/exchange units or window",
                ));
            }
            let principal = v11_mul(
                u128::from(*units),
                if is_cb {
                    cfg.cb_principal_per_unit_fen
                } else {
                    cfg.eb_principal_per_unit_fen
                },
            )?;
            let strike = if is_cb {
                s.cb_strike_fen
            } else {
                cfg.eb_exchange_price_fen
            };
            let shares = u64::try_from(principal / strike).map_err(|_| v11_numeric())?;
            let mut sources = vec![];
            if !is_cb {
                let mut left = shares;
                let mut lots = s.share_lots.iter().collect::<Vec<_>>();
                lots.sort_by(|a, b| a.lot_id.cmp(&b.lot_id));
                for l in lots {
                    if l.encumbrance
                        != (JointEncumbranceV11::EbTrust {
                            trust_id: cfg.trust_id.clone(),
                        })
                        || l.judicially_blocked
                        || l.registered_at > node.at
                        || l.transferable_from > node.at.date
                    {
                        continue;
                    }
                    let reserved = v11_sum(
                        s.pending_deliveries
                            .iter()
                            .flat_map(|d| &d.source_lots)
                            .filter(|(id, _)| *id == l.lot_id)
                            .map(|(_, q)| u128::from(*q)),
                    )?;
                    let free = u64::try_from(v11_sub(u128::from(l.shares), reserved)?)
                        .map_err(|_| v11_numeric())?;
                    let take = left.min(free);
                    if take > 0 {
                        sources.push((l.lot_id.clone(), take));
                        left -= take;
                    }
                }
                if left > 0 {
                    return Err(inst_action(
                        "insufficient distinct registered trust property",
                    ));
                }
            }
            held.insert(actor.clone(), q - units);
            if is_cb {
                s.retired_cb_units = s
                    .retired_cb_units
                    .checked_add(*units)
                    .ok_or_else(v11_numeric)?;
                s.issued_cb_conversion_shares = s
                    .issued_cb_conversion_shares
                    .checked_add(shares)
                    .ok_or_else(v11_numeric)?;
            }
            let date = c
                .calendar
                .advance_business_days(node.at.date, c.effective_conversion_settlement_lag()?)?;
            let id = format!(
                "{}:{}:{}:{}:{}:{}",
                if is_cb { "cb" } else { "eb" },
                actor.0,
                node.at.date.days(),
                node.at.phase,
                node.at.sequence,
                s.pending_deliveries.len()
            );
            s.pending_deliveries.push(JointDeliveryV11 {
                delivery_id: id,
                owner: actor.clone(),
                kind: if is_cb {
                    JointDeliveryKindV11::CbNewIssue
                } else {
                    JointDeliveryKindV11::EbExistingTrust
                },
                shares,
                source_lots: sources,
                elected_at: node.at.clone(),
                register_at: InstitutionalInstant {
                    date,
                    ..node.at.clone()
                },
                sale_from: c.calendar.advance_business_days(date, 1)?,
                remainder_fen: principal % strike,
                bond_units: *units,
                principal_fen: principal,
            });
        }
        DualCbEbActionV11::TopUpTrust { lot_id } => {
            let l = s
                .share_lots
                .iter_mut()
                .find(|l| l.lot_id == *lot_id)
                .ok_or_else(|| invalid("unknown top-up lot"))?;
            if actor != &cfg.eb_sponsor
                || l.residual_owner != *actor
                || l.encumbrance != JointEncumbranceV11::Free
                || l.judicially_blocked
                || l.registered_at > node.at
                || l.transferable_from > node.at.date
                || !node.securities_open
            {
                return Err(inst_action("unavailable trust top-up title"));
            }
            l.encumbrance = JointEncumbranceV11::EbTrust {
                trust_id: cfg.trust_id.clone(),
            };
            l.registered_holder = cfg.trustee.clone();
        }
        DualCbEbActionV11::RequestFacility { facility_id } => {
            let f = cfg
                .facilities
                .iter()
                .find(|f| f.facility_id == *facility_id)
                .ok_or_else(|| invalid("unknown facility offer"))?;
            if &f.borrower != actor
                || node.at > f.funding_at
                || s.facilities
                    .iter()
                    .any(|d| d.offer.facility_id == *facility_id)
                || !s.requested_facilities.insert(facility_id.clone())
            {
                return Err(inst_action("unavailable/duplicate facility request"));
            }
        }
        DualCbEbActionV11::ConsentFacility {
            facility_id,
            accept,
        } => {
            let f = cfg
                .facilities
                .iter()
                .find(|f| f.facility_id == *facility_id)
                .ok_or_else(|| invalid("unknown facility offer"))?;
            if &f.lender != actor
                || !s.requested_facilities.contains(facility_id)
                || node.at != f.funding_at
            {
                return Err(inst_action(
                    "facility consent without timed request/authority",
                ));
            }
            if *accept {
                if !node.cash_open
                    || !node.securities_open
                    || s.actor_cash_fen[actor] < f.advance_fen
                {
                    return Err(inst_action("closed/unfunded facility advance"));
                }
                let mut shares = 0u128;
                for id in &f.collateral_lots {
                    let l = s
                        .share_lots
                        .iter()
                        .find(|l| l.lot_id == *id)
                        .ok_or_else(|| invalid("unknown facility collateral"))?;
                    if l.residual_owner != f.borrower
                        || l.encumbrance != JointEncumbranceV11::Free
                        || l.judicially_blocked
                        || l.registered_at > node.at
                        || l.transferable_from > node.at.date
                    {
                        return Err(inst_action(
                            "double pledged, trust, or unavailable collateral",
                        ));
                    }
                    shares = v11_add(shares, u128::from(l.shares))?;
                }
                let capacity = joint_mark(cfg, s)?
                    .times(&ExactRatio::integer(shares))?
                    .times(&f.max_ltv)?;
                if v11_ratio_cmp(&ExactRatio::integer(f.advance_fen), &capacity)?.is_gt() {
                    return Err(inst_action("facility exceeds post-dilution capacity"));
                }
                *s.actor_cash_fen.get_mut(actor).expect("validated cash") -= f.advance_fen;
                joint_credit(s, &f.borrower, f.advance_fen)?;
                for l in &mut s.share_lots {
                    if f.collateral_lots.contains(&l.lot_id) {
                        l.encumbrance = JointEncumbranceV11::SponsorPledge {
                            facility_id: facility_id.clone(),
                        };
                    }
                }
                let mut offer = f.clone();
                offer.max_ltv = offer.max_ltv.checked()?;
                s.facilities.push(JointFacilityDebtV11 {
                    offer,
                    outstanding_fen: f.repayment_fen,
                });
            }
            s.requested_facilities.remove(facility_id);
        }
        DualCbEbActionV11::RepayFacility { facility_id } => {
            if s.facilities
                .iter()
                .find(|d| d.offer.facility_id == *facility_id)
                .is_none_or(|d| &d.offer.borrower != actor)
            {
                return Err(inst_action("no facility repayment authority"));
            }
            joint_repay(s, node, facility_id, false)?;
        }
    }
    joint_validate(cfg, s)
}
fn joint_finish(
    cfg: &DualCbEbConfigV11,
    input: &DualCbEbStateV11,
    node: &DualCbEbNodeV11,
    calendar: &crate::ChinaExchangeCalendar,
) -> Result<DualCbEbStateV11, CbPricingError> {
    let mut s = input.clone();
    if node.at == cfg.meeting_at {
        if let (Some(proposal), Some(v)) = (s.reset_proposal_fen, &s.vote_snapshot) {
            let attending = v11_sum(
                v.ballots
                    .keys()
                    .map(|a| u128::from(v.votes_by_actor.get(a).copied().unwrap_or(0))),
            )?;
            let yes = v11_sum(
                v.ballots
                    .iter()
                    .filter(|(_, y)| **y)
                    .map(|(a, _)| u128::from(v.votes_by_actor.get(a).copied().unwrap_or(0))),
            )?;
            if attending > 0
                && attending >= u128::from(cfg.quorum_shares)
                && !v11_unsigned_cmp(yes, attending, 2, 3)?.is_lt()
                && proposal >= v11_ceil(&cfg.lawful_reset_floor_fen)?
                && proposal < s.cb_strike_fen
            {
                s.cb_strike_fen = proposal;
            }
        }
        s.reset_proposal_fen = None;
    }
    joint_settle(&mut s, cfg, node, calendar)?;
    s.last_processed = Some(node.at.clone());
    joint_validate(cfg, &s)?;
    if joint_cash(input)? != joint_cash(&s)? {
        return Err(invalid("joint settlement cash residual"));
    }
    Ok(s)
}
fn joint_terminal(
    cfg: &DualCbEbConfigV11,
    s: &DualCbEbStateV11,
    node: &DualCbEbNodeV11,
) -> Result<V11Values, CbPricingError> {
    if s_live(&s.cb_units)
        || s_live(&s.eb_units)
        || !s.pending_deliveries.is_empty()
        || s.facilities.iter().any(|f| f.outstanding_fen > 0)
        || !s.requested_facilities.is_empty()
        || s.reset_proposal_fen.is_some()
        || node.at < cfg.meeting_at
        || s.trust_cash_fen > 0
        || s.share_lots.iter().any(|l| {
            l.shares > 0
                && (l.encumbrance != JointEncumbranceV11::Free
                    || l.judicially_blocked
                    || l.registered_at > node.at
                    || l.transferable_from > node.at.date)
        })
    {
        return Err(v11_tail(
            "unsettled joint debt, title, trust, facility or legal tail",
        ));
    }
    let mark = joint_mark(cfg, s)?;
    let mut values = s
        .actor_cash_fen
        .iter()
        .map(|(a, q)| Ok((a.clone(), ExactValueV11::from_fen(*q)?)))
        .collect::<Result<V11Values, CbPricingError>>()?;
    for l in &s.share_lots {
        let worth = ExactValueV11::from_fen(u128::from(l.shares))?.scale(&mark)?;
        values.insert(
            l.residual_owner.clone(),
            v11_value(&values, &l.residual_owner).checked_add(&worth)?,
        );
    }
    let control = v11_sum(
        s.share_lots
            .iter()
            .filter(|l| {
                cfg.vote_mandates
                    .iter()
                    .find(|m| m.lot_id == l.lot_id)
                    .map_or(l.registered_holder == cfg.controller, |m| {
                        m.voting_actor == cfg.controller
                    })
            })
            .map(|l| u128::from(l.shares)),
    )?;
    let total = v11_add(
        u128::from(cfg.initial_listed_shares),
        u128::from(s.issued_cb_conversion_shares),
    )?;
    if !v11_unsigned_cmp(
        control,
        total,
        cfg.control_vote_fraction.numerator,
        cfg.control_vote_fraction.denominator,
    )?
    .is_lt()
    {
        values.insert(
            cfg.controller.clone(),
            v11_value(&values, &cfg.controller)
                .checked_add(&ExactValueV11::from_fen(cfg.controller_control_value_fen)?)?,
        );
    }
    Ok(values)
}
struct JointGame<'a> {
    cb: &'a ResolvedConvertibleBond,
    eb: &'a ResolvedConvertibleBond,
    cfg: &'a DualCbEbConfigV11,
    nodes: &'a [DualCbEbNodeV11],
}
impl V11Game for JointGame<'_> {
    impl_v11_game_header!(DualCbEbStateV11, initial: cfg.initial, nodes: nodes);
    fn enter(&self, s: &Self::State, n: usize) -> Result<Self::State, CbPricingError> {
        joint_enter(self.cb, self.eb, self.cfg, s, &self.nodes[n])
    }
    fn action(
        &self,
        s: &Self::State,
        n: usize,
        k: usize,
        a: usize,
    ) -> Result<Self::State, CbPricingError> {
        let mut s = s.clone();
        let stage = &self.nodes[n].stages[k];
        let cash = joint_cash(&s)?;
        joint_action(
            self.cb,
            self.eb,
            self.cfg,
            &mut s,
            &self.nodes[n],
            &stage.actor,
            &stage.actions[a].1,
        )?;
        if cash != joint_cash(&s)? {
            return Err(invalid("joint action cash residual"));
        }
        Ok(s)
    }
    fn finish(&self, s: &Self::State, n: usize) -> Result<Self::State, CbPricingError> {
        let mut s = s.clone();
        let cutoff = [lending_maturity(self.cb)?.0, lending_maturity(self.eb)?.0].map(|date| {
            self.nodes[n]
                .successors
                .iter()
                .filter(|e| e.probability.numerator > 0)
                .all(|e| self.nodes[e.child].at.date > date)
        });
        joint_mandatory(self.cb, self.eb, self.cfg, &mut s, &self.nodes[n], cutoff)?;
        joint_finish(self.cfg, &s, &self.nodes[n], &self.cb.calendar)
    }
    fn terminal(&self, s: &Self::State, n: usize) -> Result<V11Values, CbPricingError> {
        joint_terminal(self.cfg, s, &self.nodes[n])
    }
    fn actors(&self) -> Vec<ActorIdV11> {
        self.cfg.initial.actor_cash_fen.keys().cloned().collect()
    }
    fn validate_node(&self, n: usize) -> Result<(), CbPricingError> {
        let node = &self.nodes[n];
        let open = self.cb.calendar.is_business_day(node.at.date)?;
        if (node.cash_open || node.securities_open) && !open {
            return Err(invalid("closed joint settlement calendar"));
        }
        for stage in &node.stages {
            if !self.cfg.initial.actor_cash_fen.contains_key(&stage.actor) {
                return Err(invalid("unknown joint stage actor"));
            }
            for (_, a) in &stage.actions {
                if let DualCbEbActionV11::RequestFacility { facility_id }
                | DualCbEbActionV11::ConsentFacility { facility_id, .. }
                | DualCbEbActionV11::RepayFacility { facility_id } = a
                    && !self
                        .cfg
                        .facilities
                        .iter()
                        .any(|f| &f.facility_id == facility_id)
                {
                    return Err(invalid("unknown joint facility in menu"));
                }
            }
        }
        Ok(())
    }
}
pub fn advance_dual_cb_eb_control_state_v11(
    cb: &ResolvedConvertibleBond,
    eb: &ResolvedConvertibleBond,
    cfg: &DualCbEbConfigV11,
    input: &DualCbEbStateV11,
    node: &DualCbEbNodeV11,
    choices: &[(ActorIdV11, DualCbEbActionV11)],
) -> Result<DualCbEbTransitionV11, CbPricingError> {
    joint_contracts(cb, eb, cfg)?;
    let before = joint_cash(input)?;
    let mut s = joint_enter(cb, eb, cfg, input, node)?;
    for (actor, action) in choices {
        joint_action(cb, eb, cfg, &mut s, node, actor, action)?;
    }
    // A standalone node cannot resolve successor dates. Any reachable
    // successor conservatively leaves the final-day election window open.
    let cutoff = !node.successors.iter().any(|e| e.probability.numerator > 0);
    joint_mandatory(cb, eb, cfg, &mut s, node, [cutoff; 2])?;
    let state = joint_finish(cfg, &s, node, &cb.calendar)?;
    if before != joint_cash(&state)? {
        return Err(invalid("joint cash conservation failure"));
    }
    Ok(DualCbEbTransitionV11 {
        state,
        cash_residual_fen: 0,
        listed_title_residual: 0,
        cb_unit_residual: 0,
        eb_unit_residual: 0,
    })
}
pub fn solve_dual_cb_eb_control_refinancing_game_v11(
    cb: &ResolvedConvertibleBond,
    eb: &ResolvedConvertibleBond,
    cfg: &DualCbEbConfigV11,
    nodes: &[DualCbEbNodeV11],
) -> Result<ExactGameResultV11, CbPricingError> {
    joint_contracts(cb, eb, cfg)?;
    v11_solve(
        &JointGame { cb, eb, cfg, nodes },
        &ExactVerifyConfigV11 {
            scope: CertificateScopeV11::Root,
            epsilon_fen: ExactRatio::integer(0),
            max_histories: cfg.max_histories,
            max_action_evaluations: cfg.max_histories,
            max_depth: cfg.max_depth,
        },
        cfg.max_actions_per_stage,
    )
}
pub fn verify_dual_cb_eb_control_deviation_v11(
    cb: &ResolvedConvertibleBond,
    eb: &ResolvedConvertibleBond,
    cfg: &DualCbEbConfigV11,
    nodes: &[DualCbEbNodeV11],
    profile: &ExactProfileV11,
    limits: &ExactVerifyConfigV11,
) -> Result<ExactCertificateV11, CbPricingError> {
    joint_contracts(cb, eb, cfg)?;
    v11_verify(
        &JointGame { cb, eb, cfg, nodes },
        limits,
        cfg.max_actions_per_stage,
        profile,
    )
}
