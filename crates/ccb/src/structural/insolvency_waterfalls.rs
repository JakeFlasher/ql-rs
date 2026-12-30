use super::*;

/// One exact largest-remainder allocator for every structural waterfall.  It
/// deliberately works on rational demands so a fractional entitlement remains
/// a signed `ExactValueV11` ledger rather than being discarded at a Fen cast.
pub type ExactFenAllocationV15 = (BTreeMap<String, Fen>, BTreeMap<String, ExactValueV11>);

pub(crate) fn exact_largest_remainder(
    budget_fen: Fen,
    demands: &BTreeMap<String, ExactRatio>,
) -> Result<ExactFenAllocationV15, CbError> {
    allocate_exact_fen(budget_fen, demands, true)
}

// Ownership weights are not monetary caps; all available surplus is apportioned.
pub(crate) fn exact_weight_apportionment(
    budget_fen: Fen,
    weights: &BTreeMap<String, ExactRatio>,
) -> Result<ExactFenAllocationV15, CbError> {
    allocate_exact_fen(budget_fen, weights, false)
}

fn allocate_exact_fen(
    budget_fen: Fen,
    demands: &BTreeMap<String, ExactRatio>,
    hard_caps: bool,
) -> Result<ExactFenAllocationV15, CbError> {
    if demands.keys().any(String::is_empty) {
        return Err(invalid("empty claim/actor id in rank allocator"));
    }
    apportion_rank(budget_fen, demands, hard_caps)
}

type RankAllocation<K> = (BTreeMap<K, Fen>, BTreeMap<K, ExactValueV11>);

pub(super) fn apportion_rank<K: Ord + Clone>(
    budget: Fen,
    demands: &BTreeMap<K, ExactRatio>,
    hard_caps: bool,
) -> Result<RankAllocation<K>, CbError> {
    use num_rational::BigRational;
    use num_traits::ToPrimitive;
    if demands.values().any(|d| d.denominator == 0) {
        return Err(invalid("zero rational denominator"));
    }
    // The usual case is a book of whole-fen claims. For rational claims
    // or an overflowing sum, narrow only each paid quota and its residual.
    let integer_total = if budget == 0 {
        Some(0)
    } else {
        demands.values().try_fold(0u128, |t, d| {
            (d.denominator == 1).then_some(())?;
            t.checked_add(d.numerator)
        })
    };
    let total = integer_total
        .is_none()
        .then(|| demands.values().map(ExactRatio::wide).sum::<BigRational>());
    let cap = integer_total
        .or_else(|| total.as_ref()?.to_u128())
        .unwrap_or(Fen::MAX);
    let available = if hard_caps { budget.min(cap) } else { budget };
    let mut rows = Vec::with_capacity(demands.len());
    let mut remainder = available;
    for (id, demand) in demands {
        let (whole, numerator, denominator) = if available == 0 || demand.numerator == 0 {
            (0, 0, 1)
        } else if let Some(t) = integer_total
            && let Some(n) = available.checked_mul(demand.numerator)
        {
            (n / t, n % t, t)
        } else {
            // This branch has a positive demand, hence a positive rank total.
            let weighted = demand.wide() * BigRational::from_integer(available.into());
            let amount = match &total {
                Some(sum) => weighted / sum,
                None => weighted / BigRational::from_integer(cap.into()),
            };
            let fraction = amount.fract();
            (
                amount.to_u128().ok_or_else(v11_numeric)?,
                fraction.numer().to_u128().ok_or_else(v11_numeric)?,
                fraction.denom().to_u128().ok_or_else(v11_numeric)?,
            )
        };
        remainder = v11_sub(remainder, whole)?;
        let can_round = numerator != 0 && (!hard_caps || whole < demand.floor()?);
        rows.push((
            id,
            whole,
            ExactRatio::new(numerator, denominator)?,
            can_round,
        ));
    }
    rows.sort_by(|a, b| {
        v11_ratio_cmp(&b.2, &a.2)
            .expect("validated positive denominators")
            .then_with(|| a.0.cmp(b.0))
    });
    let mut paid = BTreeMap::new();
    let mut residual = BTreeMap::new();
    for (id, whole, fraction, can_round) in rows {
        let up = can_round && remainder != 0;
        remainder -= u128::from(up);
        paid.insert(id.clone(), v11_add(whole, up.into())?);
        // Only the reduced, signed rounding error has to fit in i128.
        let magnitude = if up {
            fraction.denominator - fraction.numerator
        } else {
            fraction.numerator
        };
        residual.insert(
            id.clone(),
            ExactValueV11::magnitude(up, magnitude, fraction.denominator)?,
        );
    }
    // Hard-cap tails remain original debt, not an additional compensation claim.
    if !hard_caps && remainder != 0 {
        return Err(invalid("weight allocation has no positive owner"));
    }
    Ok((paid, residual))
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum PropertyDomainV11 {
    DebtorEstate(String),
    EbTrust(String),
}
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ReorgClassV11 {
    Secured(String),
    Employee,
    NonVotingSocialInsurance,
    Tax,
    Ordinary,
    SmallOrdinary(String),
    Equity,
}
#[derive(Clone, Debug)]
pub struct ReorgClaimV11 {
    pub claim_id: String,
    pub creditor: ActorIdV11,
    pub debtor_id: String,
    pub class: ReorgClassV11,
    pub admitted_fen: Fen,
    pub collateral_asset_ids: Vec<String>,
    pub prior_recovered_fen: Fen,
    pub deficiency_to_ordinary: bool,
    pub voting_eligible: bool,
}
#[derive(Clone, Debug)]
pub struct ReorgAssetV11 {
    pub asset_id: String,
    pub domain: PropertyDomainV11,
    pub cash_realization_fen: Fen,
    pub disposal_cost_fen: Fen,
    pub beneficiary_claim_ids: Vec<String>,
    pub resolved_rank_groups: Vec<Vec<String>>,
    pub statutory_exception_authority: Option<String>,
}
#[derive(Clone, Debug)]
pub struct ReorgDistributionV11 {
    pub claim_id: String,
    pub cash_fen: Fen,
    pub new_equity_units: u64,
    pub debt_extinguished_fen: Fen,
}
#[derive(Clone, Debug)]
pub struct ReorgPlanV11 {
    pub plan_id: String,
    pub debtor_id: String,
    pub investor: ActorIdV11,
    pub new_money_fen: Fen,
    pub investor_equity_units: u64,
    pub retained_equity_units: u64,
    pub post_plan_equity_value_fen: ExactRatio,
    pub distributions: Vec<ReorgDistributionV11>,
    pub administrative_cost_fen: Fen,
}
#[derive(Clone, Debug)]
pub enum ReorgPhaseV11 {
    PreReorganization,
    FirstBallot,
    SecondBallot,
    CourtDecision,
    Execution,
}
#[derive(Clone, Debug)]
pub struct ResolvedCourtAssessmentV11 {
    pub authority_id: String,
    pub plan_id: String,
    pub at: InstitutionalInstant,
    pub approves: bool,
    pub business_feasible: bool,
    pub equity_adjustment_fair: bool,
    pub security_unimpaired: BTreeMap<String, bool>,
    pub secured_delay_compensation_fen: BTreeMap<String, Fen>,
    pub refused_second_vote: BTreeSet<ReorgClassV11>,
}
#[derive(Clone, Debug)]
pub struct ReorgBallotV11 {
    pub plan_id: String,
    pub round: u8,
    pub class: ReorgClassV11,
    pub creditor: ActorIdV11,
    pub attends: bool,
    pub yes: bool,
}
#[derive(Clone, Debug)]
pub struct ReorgStateV11 {
    pub last_processed: Option<InstitutionalInstant>,
    pub phase: ReorgPhaseV11,
    pub domain_cash_fen: BTreeMap<PropertyDomainV11, Fen>,
    pub actor_cash_fen: BTreeMap<ActorIdV11, Fen>,
    pub claims: Vec<ReorgClaimV11>,
    pub asset_realized: BTreeSet<String>,
    pub selected_plan_id: Option<String>,
    pub ballots: Vec<ReorgBallotV11>,
    pub voting_claims_fen: BTreeMap<(String, u8, ReorgClassV11, ActorIdV11), Fen>,
    pub investment_escrow_fen: BTreeMap<(String, ActorIdV11), Fen>,
    pub confirmed_plan_id: Option<String>,
    pub issued_equity_units: BTreeMap<ActorIdV11, u64>,
    /// Noncash retirement/write-off; cash recovery is in each claim's prior_recovered_fen.
    pub extinguished_fen_by_claim: BTreeMap<String, Fen>,
}
#[derive(Clone, Debug)]
pub enum ReorgActionV11 {
    Wait,
    Propose {
        plan_id: String,
    },
    Vote {
        class: ReorgClassV11,
        attends: bool,
        yes: bool,
    },
    CommitInvestment {
        plan_id: String,
        accept: bool,
    },
}
#[derive(Clone, Debug)]
pub struct ReorgStageV11 {
    pub actor: ActorIdV11,
    pub actions: Vec<(String, ReorgActionV11)>,
}
#[derive(Clone, Debug)]
pub struct ReorgNodeV11 {
    pub at: InstitutionalInstant,
    pub phase: ReorgPhaseV11,
    pub cash_open: bool,
    pub securities_open: bool,
    pub realize_assets: Vec<String>,
    pub court: Option<ResolvedCourtAssessmentV11>,
    pub stages: Vec<ReorgStageV11>,
    pub successors: Vec<ExactEdgeV11>,
}
#[derive(Clone, Debug)]
pub struct ReorgConfigV11 {
    pub initial: ReorgStateV11,
    pub assets: Vec<ReorgAssetV11>,
    pub plans: Vec<ReorgPlanV11>,
    pub debtor_id: String,
    pub proposer: ActorIdV11,
    pub ballot_record_at: BTreeMap<(String, u8), InstitutionalInstant>,
    pub trust_residual_owner: BTreeMap<String, ActorIdV11>,
    pub old_equity_votes: BTreeMap<ActorIdV11, u64>,
    pub equity_pass_fraction: ExactRatio,
    pub liquidation_estate_cost_fen: Fen,
    pub same_class_discrimination_authority: BTreeMap<String, String>,
    pub max_histories: usize,
    pub max_actions_per_stage: usize,
    pub max_depth: usize,
}
#[derive(Clone, Debug)]
pub struct ReorgWaterfallV11 {
    pub paid_fen_by_claim: BTreeMap<String, Fen>,
    pub ordinary_deficiency_fen: BTreeMap<String, Fen>,
    pub remaining_domain_cash_fen: BTreeMap<PropertyDomainV11, Fen>,
    pub cash_residual_fen: i128,
    pub recovery_cap_residual_fen: i128,
}
#[derive(Clone, Debug)]
pub struct ReorgTransitionV11 {
    pub state: ReorgStateV11,
    pub class_passes: BTreeMap<ReorgClassV11, bool>,
    pub cramdown_eligible: bool,
    pub cash_residual_fen: i128,
    pub debt_residual_fen: i128,
    pub equity_residual: i128,
}

fn reorg_remaining(s: &ReorgStateV11, c: &ReorgClaimV11) -> Result<Fen, CbPricingError> {
    v11_sub(
        v11_sub(c.admitted_fen, c.prior_recovered_fen)?,
        s.extinguished_fen_by_claim
            .get(&c.claim_id)
            .copied()
            .unwrap_or(0),
    )
}
fn reorg_cash(s: &ReorgStateV11) -> Result<Fen, CbPricingError> {
    v11_sum(
        s.domain_cash_fen
            .values()
            .copied()
            .chain(s.actor_cash_fen.values().copied())
            .chain(s.investment_escrow_fen.values().copied()),
    )
}
fn reorg_debt(s: &ReorgStateV11) -> Result<Fen, CbPricingError> {
    s.claims
        .iter()
        .try_fold(0, |a, c| v11_add(a, reorg_remaining(s, c)?))
}
pub(super) fn reorg_validate(
    cfg: &ReorgConfigV11,
    s: &ReorgStateV11,
) -> Result<(), CbPricingError> {
    let equity = cfg.equity_pass_fraction.checked()?;
    if cfg.debtor_id.is_empty()
        || equity.numerator > equity.denominator
        || !s.actor_cash_fen.contains_key(&cfg.proposer)
    {
        return Err(invalid("invalid reorganization identity/equity threshold"));
    }
    inst_unique(cfg.assets.iter().map(|a| a.asset_id.as_str()))?;
    inst_unique(cfg.plans.iter().map(|p| p.plan_id.as_str()))?;
    inst_unique(s.claims.iter().map(|c| c.claim_id.as_str()))?;
    if s.claims.len() != cfg.initial.claims.len()
        || s.claims.iter().any(|c| {
            cfg.initial
                .claims
                .iter()
                .find(|old| old.claim_id == c.claim_id)
                .is_none_or(|old| {
                    old.creditor != c.creditor
                        || old.debtor_id != c.debtor_id
                        || old.admitted_fen != c.admitted_fen
                        || old.prior_recovered_fen > c.prior_recovered_fen
                        || old.class != c.class
                        || old.collateral_asset_ids != c.collateral_asset_ids
                        || old.deficiency_to_ordinary != c.deficiency_to_ordinary
                        || old.voting_eligible != c.voting_eligible
                })
        })
    {
        return Err(invalid(
            "global claim identity cannot change across estate/trust distributions",
        ));
    }
    if s.selected_plan_id
        .iter()
        .chain(&s.confirmed_plan_id)
        .any(|id| !cfg.plans.iter().any(|p| &p.plan_id == id))
        || matches!((&s.selected_plan_id,&s.confirmed_plan_id),(Some(x),Some(y)) if x!=y)
    {
        return Err(invalid("unbound reorganization plan version"));
    }
    for c in &s.claims {
        if c.debtor_id != cfg.debtor_id || !s.actor_cash_fen.contains_key(&c.creditor) {
            return Err(invalid("claim belongs to another estate/unknown creditor"));
        }
        reorg_remaining(s, c)?;
        inst_unique(c.collateral_asset_ids.iter().map(String::as_str))?;
        for id in &c.collateral_asset_ids {
            if !cfg
                .assets
                .iter()
                .any(|a| &a.asset_id == id && a.beneficiary_claim_ids.contains(&c.claim_id))
            {
                return Err(invalid("unresolved collateral claim identity"));
            }
        }
    }
    for a in &cfg.assets {
        if a.disposal_cost_fen > a.cash_realization_fen {
            return Err(invalid("asset disposal cost exceeds proceeds"));
        }
        match &a.domain {
            PropertyDomainV11::DebtorEstate(id) if id != &cfg.debtor_id => {
                return Err(invalid("implicit estate consolidation forbidden"));
            }
            PropertyDomainV11::EbTrust(id) if !cfg.trust_residual_owner.contains_key(id) => {
                return Err(invalid("unresolved trust residual owner"));
            }
            _ => {}
        }
        inst_unique(a.beneficiary_claim_ids.iter().map(String::as_str))?;
        inst_unique(a.resolved_rank_groups.iter().flatten().map(String::as_str))?;
        if a.resolved_rank_groups.iter().any(Vec::is_empty) {
            return Err(invalid("empty resolved priority group"));
        }
        let ranked = a
            .resolved_rank_groups
            .iter()
            .flatten()
            .collect::<BTreeSet<_>>();
        if a.beneficiary_claim_ids.iter().collect::<BTreeSet<_>>() != ranked {
            return Err(invalid(
                "asset beneficiaries require explicit complete rank groups",
            ));
        }
        for id in &a.beneficiary_claim_ids {
            let c = s
                .claims
                .iter()
                .find(|c| &c.claim_id == id)
                .ok_or_else(|| invalid("unknown asset beneficiary"))?;
            if !c.collateral_asset_ids.contains(&a.asset_id)
                && a.statutory_exception_authority
                    .as_ref()
                    .is_none_or(String::is_empty)
            {
                return Err(invalid(
                    "trust/secured property lacks resolved beneficiary authority",
                ));
            }
        }
    }
    for owner in cfg
        .trust_residual_owner
        .values()
        .chain(cfg.old_equity_votes.keys())
    {
        if !s.actor_cash_fen.contains_key(owner) {
            return Err(invalid("unresolved surplus/equity owner"));
        }
    }
    for ((id, actor), cash) in &s.investment_escrow_fen {
        if cfg
            .plans
            .iter()
            .find(|p| &p.plan_id == id)
            .is_none_or(|p| p.investor != *actor || p.new_money_fen != *cash)
        {
            return Err(invalid("escrow does not match funded plan commitment"));
        }
    }
    for p in &cfg.plans {
        p.post_plan_equity_value_fen.checked()?;
        if p.debtor_id != cfg.debtor_id || !s.actor_cash_fen.contains_key(&p.investor) {
            return Err(invalid("plan identity/investor mismatch"));
        }
        inst_unique(p.distributions.iter().map(|d| d.claim_id.as_str()))?;
        for d in &p.distributions {
            if !s.claims.iter().any(|c| c.claim_id == d.claim_id)
                || d.cash_fen > d.debt_extinguished_fen
            {
                return Err(invalid("invalid plan debt allocation"));
            }
        }
        reorg_units(p)?;
    }
    if s.asset_realized
        .iter()
        .any(|id| !cfg.assets.iter().any(|a| &a.asset_id == id))
        || s.extinguished_fen_by_claim
            .keys()
            .any(|id| !s.claims.iter().any(|c| &c.claim_id == id))
    {
        return Err(invalid("unknown realized asset or retired claim"));
    }
    for (domain, cash) in &s.domain_cash_fen {
        if *cash > 0
            && !cfg.assets.iter().any(|a| &a.domain == domain)
            && domain != &PropertyDomainV11::DebtorEstate(cfg.debtor_id.clone())
        {
            return Err(invalid("unknown segregated cash domain"));
        }
    }
    reorg_cash(s)?;
    reorg_debt(s)?;
    Ok(())
}
fn reorg_units(p: &ReorgPlanV11) -> Result<u128, CbPricingError> {
    v11_sum(
        p.distributions
            .iter()
            .map(|d| u128::from(d.new_equity_units))
            .chain([
                u128::from(p.investor_equity_units),
                u128::from(p.retained_equity_units),
            ]),
    )
}
fn reorg_credit(
    s: &mut ReorgStateV11,
    actor: &ActorIdV11,
    amount: Fen,
) -> Result<(), CbPricingError> {
    let cash = s
        .actor_cash_fen
        .get_mut(actor)
        .ok_or_else(|| invalid("unknown creditor/investor cash account"))?;
    *cash = v11_add(*cash, amount)?;
    Ok(())
}
fn reorg_realize(s: &mut ReorgStateV11, a: &ReorgAssetV11) -> Result<(), CbPricingError> {
    if !s.asset_realized.insert(a.asset_id.clone()) {
        return Err(invalid("duplicate funded asset realization"));
    }
    let cash = s.domain_cash_fen.entry(a.domain.clone()).or_default();
    *cash = v11_add(*cash, v11_sub(a.cash_realization_fen, a.disposal_cost_fen)?)?;
    Ok(())
}
// Floor pro rata, then at most one fen per claimant in stable claim-ID order.
pub(super) fn reorg_allocate(
    s: &mut ReorgStateV11,
    domain: &PropertyDomainV11,
    ids: &[String],
    cap: Fen,
    paid: &mut BTreeMap<String, Fen>,
) -> Result<Fen, CbPricingError> {
    let index = s
        .claims
        .iter()
        .enumerate()
        .map(|(i, c)| (c.claim_id.as_str(), i))
        .collect::<BTreeMap<_, _>>();
    let mut demands = BTreeMap::new();
    for id in ids {
        let i = *index
            .get(id.as_str())
            .ok_or_else(|| invalid("unknown ranked claim"))?;
        let amount = ExactRatio::integer(reorg_remaining(s, &s.claims[i])?);
        if demands.insert((id, i), amount).is_some() {
            return Err(invalid("duplicate ranked claim"));
        }
    }
    let budget = s.domain_cash_fen.get(domain).copied().unwrap_or(0).min(cap);
    if budget == 0 || demands.values().all(|d| d.numerator == 0) {
        return Ok(0);
    }
    let (amounts, _) = apportion_rank(budget, &demands, true)?;
    let cash = v11_sum(amounts.values().copied())?;
    *s.domain_cash_fen.entry(domain.clone()).or_default() -= cash;
    for ((id, i), q) in amounts {
        s.claims[i].prior_recovered_fen = v11_add(s.claims[i].prior_recovered_fen, q)?;
        reorg_credit(s, &s.claims[i].creditor.clone(), q)?;
        let p = paid.entry(id.clone()).or_default();
        *p = v11_add(*p, q)?;
    }
    Ok(cash)
}
fn reorg_asset_distribution(
    s: &mut ReorgStateV11,
    a: &ReorgAssetV11,
    paid: &mut BTreeMap<String, Fen>,
) -> Result<(), CbPricingError> {
    let mut cap = v11_sub(a.cash_realization_fen, a.disposal_cost_fen)?;
    for group in &a.resolved_rank_groups {
        cap = v11_sub(cap, reorg_allocate(s, &a.domain, group, cap, paid)?)?;
    }
    Ok(())
}
fn reorg_liquidation(
    cfg: &ReorgConfigV11,
    state: &ReorgStateV11,
) -> Result<(ReorgStateV11, ReorgWaterfallV11), CbPricingError> {
    reorg_validate(cfg, state)?;
    let mut s = state.clone();
    let before = reorg_cash(&s)?;
    let mut sources = 0;
    let mut costs = 0;
    let mut paid = BTreeMap::new();
    let mut assets = cfg.assets.iter().collect::<Vec<_>>();
    assets.sort_by(|a, b| a.asset_id.cmp(&b.asset_id));
    for a in assets {
        if !s.asset_realized.contains(&a.asset_id) {
            reorg_realize(&mut s, a)?;
            sources = v11_add(sources, a.cash_realization_fen)?;
            costs = v11_add(costs, a.disposal_cost_fen)?;
            reorg_asset_distribution(&mut s, a, &mut paid)?;
        }
    }
    let mut deficiency = BTreeMap::new();
    for c in &s.claims {
        if !c.collateral_asset_ids.is_empty() && c.deficiency_to_ordinary {
            deficiency.insert(c.claim_id.clone(), reorg_remaining(&s, c)?);
        }
    }
    let estate = PropertyDomainV11::DebtorEstate(cfg.debtor_id.clone());
    let cash = s.domain_cash_fen.entry(estate.clone()).or_default();
    if *cash < cfg.liquidation_estate_cost_fen {
        return Err(v11_tail("unfunded liquidation expenses"));
    }
    *cash -= cfg.liquidation_estate_cost_fen;
    costs = v11_add(costs, cfg.liquidation_estate_cost_fen)?;
    for tier in 0..3 {
        let ids = s
            .claims
            .iter()
            .filter(|c| match tier {
                0 => c.class == ReorgClassV11::Employee,
                1 => matches!(
                    c.class,
                    ReorgClassV11::NonVotingSocialInsurance | ReorgClassV11::Tax
                ),
                _ => {
                    (matches!(
                        c.class,
                        ReorgClassV11::Ordinary | ReorgClassV11::SmallOrdinary(_)
                    ) && c.collateral_asset_ids.is_empty())
                        || (!c.collateral_asset_ids.is_empty() && c.deficiency_to_ordinary)
                }
            })
            .map(|c| c.claim_id.clone())
            .collect::<Vec<_>>();
        reorg_allocate(&mut s, &estate, &ids, u128::MAX, &mut paid)?;
    }
    if v11_add(reorg_cash(&s)?, costs)? != v11_add(before, sources)? {
        return Err(invalid("segregated waterfall cash residual"));
    }
    let waterfall = ReorgWaterfallV11 {
        paid_fen_by_claim: paid,
        ordinary_deficiency_fen: deficiency,
        remaining_domain_cash_fen: s.domain_cash_fen.clone(),
        cash_residual_fen: 0,
        recovery_cap_residual_fen: 0,
    };
    Ok((s, waterfall))
}
pub fn liquidate_segregated_reorg_estate_v11(
    cfg: &ReorgConfigV11,
    state: &ReorgStateV11,
) -> Result<ReorgWaterfallV11, CbPricingError> {
    Ok(reorg_liquidation(cfg, state)?.1)
}
fn reorg_round(phase: &ReorgPhaseV11) -> Option<u8> {
    match phase {
        ReorgPhaseV11::FirstBallot => Some(1),
        ReorgPhaseV11::SecondBallot => Some(2),
        _ => None,
    }
}
fn reorg_class(s: &ReorgStateV11, c: &ReorgClaimV11) -> ReorgClassV11 {
    if c.deficiency_to_ordinary
        && !c.collateral_asset_ids.is_empty()
        && c.collateral_asset_ids
            .iter()
            .all(|id| s.asset_realized.contains(id))
    {
        ReorgClassV11::Ordinary
    } else {
        c.class.clone()
    }
}
pub(super) fn reorg_votes(
    cfg: &ReorgConfigV11,
    s: &ReorgStateV11,
    plan: &str,
) -> Result<BTreeMap<ReorgClassV11, bool>, CbPricingError> {
    let mut groups = BTreeMap::<(ReorgClassV11, u8), BTreeMap<ActorIdV11, Fen>>::new();
    for ((p, r, class, actor), q) in &s.voting_claims_fen {
        if p == plan && *q > 0 {
            let revotes = s
                .ballots
                .iter()
                .any(|b| b.plan_id == plan && b.round == 2 && &b.class == class);
            let round = if revotes { 2 } else { 1 };
            if *r == round {
                groups
                    .entry((class.clone(), round))
                    .or_default()
                    .insert(actor.clone(), *q);
            }
        }
    }
    let mut result = BTreeMap::new();
    for ((class, round), claims) in groups {
        let total = v11_sum(claims.values().copied())?;
        let mut yes = 0;
        let mut attending = 0u128;
        let mut heads = 0u128;
        let mut yes_heads = 0u128;
        for (a, q) in claims {
            let ballots = s
                .ballots
                .iter()
                .filter(|b| {
                    b.plan_id == plan && b.round == round && b.class == class && b.creditor == a
                })
                .collect::<Vec<_>>();
            if ballots.len() > 1 {
                return Err(invalid("duplicate legal creditor ballot"));
            }
            if let Some(b) = ballots.first() {
                if b.yes && !b.attends {
                    return Err(invalid("nonattending yes ballot"));
                }
                if b.attends {
                    heads = v11_add(heads, 1)?;
                    attending = v11_add(attending, q)?;
                }
                if b.yes {
                    yes_heads = v11_add(yes_heads, 1)?;
                    yes = v11_add(yes, q)?;
                }
            }
        }
        let pass = if class == ReorgClassV11::Equity {
            attending > 0
                && !v11_unsigned_cmp(
                    yes,
                    attending,
                    cfg.equity_pass_fraction.numerator,
                    cfg.equity_pass_fraction.denominator,
                )?
                .is_lt()
        } else {
            heads > 0
                && v11_unsigned_cmp(yes_heads, heads, 1, 2)?.is_gt()
                && !v11_unsigned_cmp(yes, total, 2, 3)?.is_lt()
        };
        result.insert(class, pass);
    }
    Ok(result)
}
fn reorg_plan_value(
    p: &ReorgPlanV11,
    d: &ReorgDistributionV11,
) -> Result<ExactRatio, CbPricingError> {
    let total = reorg_units(p)?;
    let equity = if total == 0 {
        if p.post_plan_equity_value_fen.numerator > 0 {
            return Err(invalid("equity value without issued units"));
        }
        ExactRatio::integer(0)
    } else {
        p.post_plan_equity_value_fen
            .times(&ExactRatio::new(u128::from(d.new_equity_units), total)?)?
    };
    ExactRatio::integer(d.cash_fen).plus(&equity)
}
fn matches_claim(d: Option<&ReorgDistributionV11>, remaining: Fen) -> bool {
    match d {
        None => remaining == 0,
        Some(d) => {
            d.debt_extinguished_fen == remaining
                && d.cash_fen <= remaining
                && (remaining > 0 || d.new_equity_units == 0)
        }
    }
}

pub(super) fn reorg_protections(
    cfg: &ReorgConfigV11,
    s: &ReorgStateV11,
    p: &ReorgPlanV11,
    court: &ResolvedCourtAssessmentV11,
    passes: &BTreeMap<ReorgClassV11, bool>,
) -> Result<bool, CbPricingError> {
    if !court.approves || !court.business_feasible {
        return Ok(false);
    }
    let creditors = expected_voting_classes(cfg, s)
        .into_iter()
        .filter(|c| *c != ReorgClassV11::Equity)
        .collect::<BTreeSet<_>>();
    let cramdown = !s.ballots.is_empty() && passes.values().any(|passed| !passed);
    if cramdown && !creditors.is_empty() && !creditors.iter().any(|c| passes.get(c) == Some(&true))
    {
        return Ok(false);
    }
    let liquidation = liquidate_segregated_reorg_estate_v11(cfg, s)?;
    let mut treatments = BTreeMap::<ReorgClassV11, ExactRatio>::new();
    for c in &s.claims {
        let remaining = reorg_remaining(s, c)?;
        let d = p.distributions.iter().find(|d| d.claim_id == c.claim_id);
        if !matches_claim(d, remaining) {
            return Ok(false);
        }
        if remaining == 0 {
            continue;
        }
        let class = reorg_class(s, c);
        let value = d
            .map(|d| reorg_plan_value(p, d))
            .transpose()?
            .unwrap_or(ExactRatio::integer(0));
        let rate = value.times(&ExactRatio::new(1, remaining)?)?;
        if cfg
            .same_class_discrimination_authority
            .get(&p.plan_id)
            .is_none_or(String::is_empty)
            && let Some(prior) = treatments.insert(class.clone(), rate.clone())
            && v11_ratio_cmp(&prior, &rate)?.is_ne()
        {
            return Ok(false);
        }
        let approved = passes.get(&class).copied().unwrap_or(false);
        if class == ReorgClassV11::NonVotingSocialInsurance {
            if d.is_none_or(|d| d.cash_fen != remaining) {
                return Ok(false);
            }
        } else if !approved {
            let floor = match &class {
                ReorgClassV11::Secured(id) => {
                    if !court.security_unimpaired.get(id).copied().unwrap_or(false) {
                        return Ok(false);
                    }
                    v11_add(
                        remaining,
                        *court
                            .secured_delay_compensation_fen
                            .get(&c.claim_id)
                            .ok_or_else(|| v11_tail("unresolved secured delay compensation"))?,
                    )?
                }
                ReorgClassV11::Employee | ReorgClassV11::Tax => remaining,
                ReorgClassV11::Ordinary | ReorgClassV11::SmallOrdinary(_) => liquidation
                    .paid_fen_by_claim
                    .get(&c.claim_id)
                    .copied()
                    .unwrap_or(0),
                ReorgClassV11::Equity => 0,
                ReorgClassV11::NonVotingSocialInsurance => unreachable!(),
            };
            if v11_ratio_cmp(&value, &ExactRatio::integer(floor))?.is_lt() {
                return Ok(false);
            }
            let round2 = s
                .voting_claims_fen
                .keys()
                .any(|(id, r, g, _)| id == &p.plan_id && *r == 2 && g == &class);
            if !round2 && !court.refused_second_vote.contains(&class) {
                return Err(v11_tail(
                    "failed class lacks second vote or resolved refusal",
                ));
            }
        }
    }
    Ok(
        court.equity_adjustment_fair
            || passes.get(&ReorgClassV11::Equity).copied().unwrap_or(false),
    )
}
fn reorg_refund(s: &mut ReorgStateV11, except: Option<&str>) -> Result<(), CbPricingError> {
    for ((plan, actor), cash) in std::mem::take(&mut s.investment_escrow_fen) {
        if Some(plan.as_str()) == except {
            s.investment_escrow_fen.insert((plan, actor), cash);
        } else {
            reorg_credit(s, &actor, cash)?;
        }
    }
    Ok(())
}
fn expected_voting_classes(cfg: &ReorgConfigV11, s: &ReorgStateV11) -> BTreeSet<ReorgClassV11> {
    let mut classes = s
        .claims
        .iter()
        .filter(|c| c.voting_eligible && c.class != ReorgClassV11::NonVotingSocialInsurance)
        .map(|c| reorg_class(s, c))
        .collect::<BTreeSet<_>>();
    if !cfg.old_equity_votes.is_empty() {
        classes.insert(ReorgClassV11::Equity);
    }
    classes
}
type ClassRegister = BTreeMap<(ReorgClassV11, ActorIdV11), Fen>;

fn class_register(
    cfg: &ReorgConfigV11,
    s: &ReorgStateV11,
) -> Result<ClassRegister, CbPricingError> {
    let mut register = ClassRegister::new();
    for c in &s.claims {
        if c.voting_eligible && c.class != ReorgClassV11::NonVotingSocialInsurance {
            let entry = register
                .entry((reorg_class(s, c), c.creditor.clone()))
                .or_default();
            *entry = v11_add(*entry, reorg_remaining(s, c)?)?;
        }
    }
    for (a, q) in &cfg.old_equity_votes {
        register.insert((ReorgClassV11::Equity, a.clone()), u128::from(*q));
    }
    Ok(register)
}

// Article 84 counts each legal creditor once per class. Later receipts can
// lower the live debt without reducing the earlier, frozen vote weight.
fn validate_votes(cfg: &ReorgConfigV11, s: &ReorgStateV11) -> Result<(), CbPricingError> {
    let mut ballots = BTreeSet::new();
    for b in &s.ballots {
        let key = (
            b.plan_id.clone(),
            b.round,
            b.class.clone(),
            b.creditor.clone(),
        );
        if (b.yes && !b.attends)
            || s.voting_claims_fen.get(&key).is_none_or(|q| *q == 0)
            || !ballots.insert(key)
        {
            return Err(invalid("unbound or duplicate reorganization ballot"));
        }
    }
    if cfg
        .initial
        .voting_claims_fen
        .iter()
        .any(|(key, q)| s.voting_claims_fen.get(key) != Some(q))
    {
        return Err(invalid("mutated opening ballot register"));
    }
    if s.voting_claims_fen.is_empty() {
        return Ok(());
    }
    let mut registers = BTreeMap::<_, ClassRegister>::new();
    for (key @ (plan, round, class, actor), q) in &s.voting_claims_fen {
        let version = (plan.clone(), *round);
        if !matches!(round, 1 | 2)
            || !cfg.plans.iter().any(|p| &p.plan_id == plan)
            || cfg.ballot_record_at.get(&version).map_or_else(
                || !cfg.initial.voting_claims_fen.contains_key(key),
                |at| s.last_processed.as_ref().is_none_or(|last| last < at),
            )
        {
            return Err(invalid("unbound or premature ballot register"));
        }
        registers
            .entry(version)
            .or_default()
            .insert((class.clone(), actor.clone()), *q);
    }
    let current = class_register(cfg, s)?;
    for (version, register) in registers {
        if !matches!(s.phase, ReorgPhaseV11::Execution)
            && (s.asset_realized.is_empty()
                || cfg.ballot_record_at.get(&version) == s.last_processed.as_ref())
        {
            if current != register {
                return Err(invalid("incomplete or altered class register"));
            }
            continue;
        }
        // V11 records no realization instants. Bound an older register by
        // today’s unpaid balance and the admitted debt for each creditor.
        let mut totals = BTreeMap::new();
        for ((class, actor), q) in &register {
            if *class == ReorgClassV11::Equity {
                if current.get(&(class.clone(), actor.clone())) != Some(q) {
                    return Err(invalid("mutated equity register"));
                }
            } else {
                if !s.claims.iter().any(|c| {
                    c.voting_eligible
                        && c.class != ReorgClassV11::NonVotingSocialInsurance
                        && &c.creditor == actor
                        && (&c.class == class || &reorg_class(s, c) == class)
                }) {
                    return Err(invalid("unknown ballot creditor or class"));
                }
                let entry = totals.entry(actor).or_insert(0);
                *entry = v11_add(*entry, *q)?;
            }
        }
        let mut bounds = BTreeMap::new();
        for c in &s.claims {
            if c.voting_eligible && c.class != ReorgClassV11::NonVotingSocialInsurance {
                let (min, max) = bounds.entry(&c.creditor).or_insert((0, 0));
                *min = v11_add(*min, reorg_remaining(s, c)?)?;
                *max = v11_add(*max, c.admitted_fen)?;
            }
        }
        if bounds
            .iter()
            .any(|(actor, (min, max))| totals.get(*actor).is_none_or(|q| q < min || q > max))
            || cfg
                .old_equity_votes
                .keys()
                .any(|a| !register.contains_key(&(ReorgClassV11::Equity, a.clone())))
        {
            return Err(invalid("missing or out-of-range ballot weights"));
        }
    }
    Ok(())
}

fn reorg_enter(
    cfg: &ReorgConfigV11,
    input: &ReorgStateV11,
    node: &ReorgNodeV11,
    calendar: &ChinaExchangeCalendar,
) -> Result<ReorgStateV11, CbPricingError> {
    reorg_validate(cfg, input)?;
    validate_votes(cfg, input)?;
    if input.last_processed.as_ref().is_some_and(|t| t >= &node.at)
        || ((node.cash_open || node.securities_open) && !calendar.is_business_day(node.at.date)?)
    {
        return Err(invalid(
            "invalid reorganization clock/settlement capability",
        ));
    }
    let rank = |p: &ReorgPhaseV11| match p {
        ReorgPhaseV11::PreReorganization => 0,
        ReorgPhaseV11::FirstBallot => 1,
        ReorgPhaseV11::SecondBallot => 2,
        ReorgPhaseV11::CourtDecision => 3,
        ReorgPhaseV11::Execution => 4,
    };
    if rank(&node.phase) < rank(&input.phase) {
        return Err(invalid("reorganization phase reversal"));
    }
    let mut s = input.clone();
    inst_unique(node.realize_assets.iter().map(String::as_str))?;
    let mut ids = node.realize_assets.clone();
    ids.sort();
    for id in ids {
        let a = cfg
            .assets
            .iter()
            .find(|a| a.asset_id == id)
            .ok_or_else(|| invalid("unknown realization"))?;
        if !node.cash_open && a.cash_realization_fen > 0 {
            return Err(invalid("funded realization requires cash settlement"));
        }
        reorg_realize(&mut s, a)?;
        reorg_asset_distribution(&mut s, a, &mut BTreeMap::new())?;
    }
    for ((plan, round), at) in &cfg.ballot_record_at {
        if *round != 1 && *round != 2 || !cfg.plans.iter().any(|p| &p.plan_id == plan) {
            return Err(invalid("invalid ballot record identity"));
        }
        let recorded = s
            .voting_claims_fen
            .keys()
            .any(|(p, r, _, _)| p == plan && r == round);
        let recorded = recorded
            || (expected_voting_classes(cfg, &s).is_empty()
                && input.last_processed.as_ref().is_some_and(|last| last >= at)
                && rank(&input.phase) >= *round);
        if at < &node.at && !recorded {
            return Err(v11_tail("missing frozen class vote record"));
        }
        if at == &node.at && !recorded {
            for ((class, actor), amount) in class_register(cfg, &s)? {
                s.voting_claims_fen
                    .insert((plan.clone(), *round, class, actor), amount);
            }
        }
    }
    reorg_accounts(cfg, input, &s, false)?;
    Ok(s)
}
fn reorg_action(
    cfg: &ReorgConfigV11,
    s: &mut ReorgStateV11,
    node: &ReorgNodeV11,
    actor: &ActorIdV11,
    action: &ReorgActionV11,
) -> Result<(), CbPricingError> {
    if !s.actor_cash_fen.contains_key(actor) {
        return Err(invalid("unknown reorganization actor"));
    }
    match action {
        ReorgActionV11::Wait => {}
        ReorgActionV11::Propose { plan_id } => {
            if !cfg.plans.iter().any(|p| p.plan_id == *plan_id) {
                return Err(invalid("unknown proposal"));
            }
            if actor != &cfg.proposer || !matches!(node.phase, ReorgPhaseV11::PreReorganization) {
                return Err(inst_action("proposal outside authority/phase"));
            }
            s.selected_plan_id = Some(plan_id.clone());
        }
        ReorgActionV11::Vote {
            class,
            attends,
            yes,
        } => {
            let round = reorg_round(&node.phase)
                .ok_or_else(|| inst_action("ballot outside formal round"))?;
            let plan = s
                .selected_plan_id
                .clone()
                .ok_or_else(|| inst_action("no selected plan"))?;
            if *yes && !*attends
                || s.voting_claims_fen
                    .get(&(plan.clone(), round, class.clone(), actor.clone()))
                    .copied()
                    .unwrap_or(0)
                    == 0
                || s.ballots.iter().any(|b| {
                    b.plan_id == plan
                        && b.round == round
                        && b.class == *class
                        && b.creditor == *actor
                })
            {
                return Err(inst_action("ineligible/duplicate/nonattending ballot"));
            }
            s.ballots.push(ReorgBallotV11 {
                plan_id: plan,
                round,
                class: class.clone(),
                creditor: actor.clone(),
                attends: *attends,
                yes: *yes,
            });
        }
        ReorgActionV11::CommitInvestment { plan_id, accept } => {
            let p = cfg
                .plans
                .iter()
                .find(|p| p.plan_id == *plan_id)
                .ok_or_else(|| invalid("unknown investment plan"))?;
            if &p.investor != actor
                || matches!(node.phase, ReorgPhaseV11::Execution)
                || s.investment_escrow_fen
                    .contains_key(&(plan_id.clone(), actor.clone()))
            {
                return Err(inst_action("duplicate/unauthorized investment commitment"));
            }
            if *accept {
                if p.new_money_fen > 0
                    && (!node.cash_open || s.actor_cash_fen[actor] < p.new_money_fen)
                {
                    return Err(inst_action("unfunded/closed investment escrow"));
                }
                *s.actor_cash_fen.get_mut(actor).expect("validated actor") -= p.new_money_fen;
                s.investment_escrow_fen
                    .insert((plan_id.clone(), actor.clone()), p.new_money_fen);
            }
        }
    }
    reorg_validate(cfg, s)
}
fn reorg_cap_table(
    cfg: &ReorgConfigV11,
    s: &ReorgStateV11,
    p: &ReorgPlanV11,
) -> Result<BTreeMap<ActorIdV11, u64>, CbPricingError> {
    let mut units = BTreeMap::<ActorIdV11, u64>::new();
    for d in &p.distributions {
        let actor = &s
            .claims
            .iter()
            .find(|c| c.claim_id == d.claim_id)
            .ok_or_else(|| invalid("unknown D2E creditor"))?
            .creditor;
        let q = units.entry(actor.clone()).or_default();
        *q = q.checked_add(d.new_equity_units).ok_or_else(v11_numeric)?;
    }
    let q = units.entry(p.investor.clone()).or_default();
    *q = q
        .checked_add(p.investor_equity_units)
        .ok_or_else(v11_numeric)?;
    if p.retained_equity_units > 0 {
        let total = v11_sum(cfg.old_equity_votes.values().map(|q| u128::from(*q)))?;
        if total == 0 {
            return Err(v11_tail(
                "retained title requires a resolved old-equity register",
            ));
        }
        for (actor, old) in &cfg.old_equity_votes {
            // Whole equity units are the declared grid: no silent fractional truncation.
            let allocation = ExactRatio::new(u128::from(*old), total)?
                .times(&ExactRatio::integer(u128::from(p.retained_equity_units)))?
                .whole()?;
            let q = units.entry(actor.clone()).or_default();
            *q = q.checked_add(allocation).ok_or_else(v11_numeric)?;
        }
    }
    units.retain(|_, q| *q > 0);
    Ok(units)
}
fn reorg_equity_surplus(
    cfg: &ReorgConfigV11,
    s: &mut ReorgStateV11,
    cash: Fen,
) -> Result<(), CbPricingError> {
    if cash == 0 {
        return Ok(());
    }
    if cfg.old_equity_votes.values().all(|&votes| votes == 0) {
        return Err(v11_tail("estate surplus lacks a resolved old-equity owner"));
    }
    let weights = cfg
        .old_equity_votes
        .iter()
        .map(|(actor, votes)| (actor.0.clone(), ExactRatio::integer(u128::from(*votes))))
        .collect();
    let (amounts, _) = exact_weight_apportionment(cash, &weights)?;
    for (owner, amount) in amounts {
        reorg_credit(s, &ActorIdV11(owner), amount)?;
    }
    Ok(())
}
fn reorg_execute(
    cfg: &ReorgConfigV11,
    s: &mut ReorgStateV11,
    node: &ReorgNodeV11,
) -> Result<(), CbPricingError> {
    if !node.cash_open && s.investment_escrow_fen.values().any(|q| *q > 0) {
        return Err(v11_tail(
            "escrow transfer/refund requires open cash settlement",
        ));
    }
    if let Some(id) = s.confirmed_plan_id.clone() {
        if !s.issued_equity_units.is_empty() || reorg_debt(s)? == 0 {
            return Err(invalid("duplicate plan execution"));
        }
        let p = cfg
            .plans
            .iter()
            .find(|p| p.plan_id == id)
            .ok_or_else(|| invalid("unknown confirmed plan"))?;
        let equity = reorg_units(p)?;
        let cap_table = reorg_cap_table(cfg, s, p)?;
        let estate = PropertyDomainV11::DebtorEstate(cfg.debtor_id.clone());
        let escrow = s
            .investment_escrow_fen
            .get(&(id.clone(), p.investor.clone()))
            .copied()
            .unwrap_or(0);
        let cash = s.domain_cash_fen.get(&estate).copied().unwrap_or(0);
        let due = v11_add(
            v11_sum(p.distributions.iter().map(|d| d.cash_fen))?,
            p.administrative_cost_fen,
        )?;
        if escrow != p.new_money_fen
            || v11_add(cash, escrow)? < due
            || (!node.cash_open
                && (due > 0
                    || (equity == 0 && cash > 0)
                    || s.domain_cash_fen
                        .iter()
                        .any(|(d, q)| *q > 0 && matches!(d, PropertyDomainV11::EbTrust(_)))))
            || (equity > 0 && !node.securities_open)
            || cfg
                .assets
                .iter()
                .any(|a| !s.asset_realized.contains(&a.asset_id))
        {
            return Err(v11_tail("unfunded or unsettled plan execution"));
        }
        for c in &s.claims {
            let remaining = reorg_remaining(s, c)?;
            let d = p.distributions.iter().find(|d| d.claim_id == c.claim_id);
            if !matches_claim(d, remaining) {
                return Err(v11_tail("deferred/unvalued debt in plan"));
            }
        }
        // All funding, title and retirement checks precede the first mutation.
        reorg_refund(s, Some(&id))?;
        s.investment_escrow_fen
            .remove(&(id.clone(), p.investor.clone()));
        s.domain_cash_fen
            .insert(estate, v11_sub(v11_add(cash, escrow)?, due)?);
        for d in &p.distributions {
            let i = s
                .claims
                .iter()
                .position(|c| c.claim_id == d.claim_id)
                .ok_or_else(|| invalid("unknown allocation"))?;
            let actor = s.claims[i].creditor.clone();
            s.claims[i].prior_recovered_fen = v11_add(s.claims[i].prior_recovered_fen, d.cash_fen)?;
            let retired = s
                .extinguished_fen_by_claim
                .entry(d.claim_id.clone())
                .or_default();
            *retired = v11_add(*retired, v11_sub(d.debt_extinguished_fen, d.cash_fen)?)?;
            reorg_credit(s, &actor, d.cash_fen)?;
        }
        s.issued_equity_units = cap_table;
        if equity == 0 {
            let domain = PropertyDomainV11::DebtorEstate(cfg.debtor_id.clone());
            let surplus = s.domain_cash_fen.remove(&domain).unwrap_or(0);
            reorg_equity_surplus(cfg, s, surplus)?;
        }
        let surplus = s
            .domain_cash_fen
            .iter()
            .filter_map(|(d, q)| match d {
                PropertyDomainV11::EbTrust(id) if *q > 0 => Some((id.clone(), *q)),
                _ => None,
            })
            .collect::<Vec<_>>();
        for (id, q) in surplus {
            let owner = cfg
                .trust_residual_owner
                .get(&id)
                .ok_or_else(|| invalid("unknown trust surplus mandate"))?;
            s.domain_cash_fen.insert(PropertyDomainV11::EbTrust(id), 0);
            reorg_credit(s, owner, q)?;
        }
        if v11_sum(s.issued_equity_units.values().map(|q| u128::from(*q)))? != equity {
            return Err(invalid("approved cap table does not close"));
        }
    } else {
        reorg_refund(s, None)?;
        if !node.cash_open {
            return Err(v11_tail("liquidation requires funded open settlement"));
        }
        *s = reorg_liquidation(cfg, s)?.0;
        for c in s.claims.clone() {
            let remaining = reorg_remaining(s, &c)?;
            let written_off = s.extinguished_fen_by_claim.entry(c.claim_id).or_default();
            *written_off = v11_add(*written_off, remaining)?;
        }
        for (domain, cash) in std::mem::take(&mut s.domain_cash_fen) {
            let owner = match domain {
                PropertyDomainV11::DebtorEstate(_) => {
                    reorg_equity_surplus(cfg, s, cash)?;
                    continue;
                }
                PropertyDomainV11::EbTrust(id) => cfg
                    .trust_residual_owner
                    .get(&id)
                    .ok_or_else(|| invalid("unknown trust surplus owner"))?,
            };
            reorg_credit(s, owner, cash)?;
        }
    }
    Ok(())
}
fn reorg_accounts(
    cfg: &ReorgConfigV11,
    before: &ReorgStateV11,
    after: &ReorgStateV11,
    execution: bool,
) -> Result<(), CbPricingError> {
    let realized = cfg
        .assets
        .iter()
        .filter(|a| {
            !before.asset_realized.contains(&a.asset_id)
                && after.asset_realized.contains(&a.asset_id)
        })
        .collect::<Vec<_>>();
    let sources = v11_sum(realized.iter().map(|a| a.cash_realization_fen))?;
    let mut costs = v11_sum(realized.iter().map(|a| a.disposal_cost_fen))?;
    if execution {
        costs = v11_add(
            costs,
            if let Some(id) = &after.confirmed_plan_id {
                cfg.plans
                    .iter()
                    .find(|p| &p.plan_id == id)
                    .ok_or_else(|| invalid("unknown execution plan"))?
                    .administrative_cost_fen
            } else {
                cfg.liquidation_estate_cost_fen
            },
        )?;
    }
    if v11_add(reorg_cash(after)?, costs)? != v11_add(reorg_cash(before)?, sources)? {
        return Err(invalid("reorganization cash conservation failure"));
    }
    let retirement = after.claims.iter().try_fold(0, |sum, c| {
        let old = before
            .claims
            .iter()
            .find(|old| old.claim_id == c.claim_id)
            .ok_or_else(|| invalid("lost global claim"))?;
        v11_add(
            sum,
            v11_add(
                v11_sub(c.prior_recovered_fen, old.prior_recovered_fen)?,
                v11_sub(
                    after
                        .extinguished_fen_by_claim
                        .get(&c.claim_id)
                        .copied()
                        .unwrap_or(0),
                    before
                        .extinguished_fen_by_claim
                        .get(&c.claim_id)
                        .copied()
                        .unwrap_or(0),
                )?,
            )?,
        )
    })?;
    if v11_add(reorg_debt(after)?, retirement)? != reorg_debt(before)? {
        return Err(invalid("reorganization debt retirement residual"));
    }
    Ok(())
}
fn reorg_will_execute(
    cfg: &ReorgConfigV11,
    input: &ReorgStateV11,
    node: &ReorgNodeV11,
) -> Result<bool, CbPricingError> {
    if !matches!(node.phase, ReorgPhaseV11::Execution) {
        return Ok(false);
    }
    if matches!(input.phase, ReorgPhaseV11::Execution)
        && input.last_processed.is_some()
        && reorg_debt(input)? == 0
    {
        reorg_terminal(cfg, input)?;
        return Ok(false);
    }
    Ok(true)
}
fn reorg_finish(
    cfg: &ReorgConfigV11,
    input: &ReorgStateV11,
    node: &ReorgNodeV11,
) -> Result<(ReorgStateV11, BTreeMap<ReorgClassV11, bool>, bool), CbPricingError> {
    let mut s = input.clone();
    let passes = s
        .selected_plan_id
        .as_ref()
        .map(|id| reorg_votes(cfg, &s, id))
        .transpose()?
        .unwrap_or_default();
    let mut eligible = false;
    if let Some(court) = &node.court {
        if !matches!(node.phase, ReorgPhaseV11::CourtDecision)
            || court.at != node.at
            || court.authority_id.is_empty()
            || s.selected_plan_id.as_ref() != Some(&court.plan_id)
        {
            return Err(invalid("unbound court assessment"));
        }
        let p = cfg
            .plans
            .iter()
            .find(|p| p.plan_id == court.plan_id)
            .ok_or_else(|| invalid("unknown court plan"))?;
        eligible = reorg_protections(cfg, &s, p, court, &passes)?;
        if eligible {
            s.confirmed_plan_id = Some(p.plan_id.clone());
        } else {
            s.selected_plan_id = None;
            s.confirmed_plan_id = None;
        }
    } else if matches!(node.phase, ReorgPhaseV11::CourtDecision) {
        return Err(v11_tail("unresolved court decision"));
    }
    let executing = reorg_will_execute(cfg, input, node)?;
    if executing {
        if s.confirmed_plan_id.is_none() && s.selected_plan_id.is_some() {
            return Err(v11_tail("execution without a court resolution"));
        }
        reorg_execute(cfg, &mut s, node)?;
    }
    s.phase = node.phase.clone();
    s.last_processed = Some(node.at.clone());
    reorg_validate(cfg, &s)?;
    reorg_accounts(cfg, input, &s, executing)?;
    Ok((s, passes, eligible))
}
fn reorg_terminal(cfg: &ReorgConfigV11, s: &ReorgStateV11) -> Result<V11Values, CbPricingError> {
    if !matches!(s.phase, ReorgPhaseV11::Execution)
        || reorg_debt(s)? > 0
        || !s.investment_escrow_fen.is_empty()
        || cfg
            .assets
            .iter()
            .any(|a| !s.asset_realized.contains(&a.asset_id))
        || s.domain_cash_fen
            .iter()
            .any(|(d, q)| *q > 0 && matches!(d, PropertyDomainV11::EbTrust(_)))
    {
        return Err(v11_tail(
            "pending court, escrow, realization or debt execution",
        ));
    }
    if let Some(id) = &s.confirmed_plan_id {
        let p = cfg
            .plans
            .iter()
            .find(|p| &p.plan_id == id)
            .ok_or_else(|| invalid("unknown approved plan"))?;
        let mut issued = s.issued_equity_units.clone();
        issued.retain(|_, q| *q > 0);
        if issued != reorg_cap_table(cfg, s, p)? {
            return Err(v11_tail("approved equity issuance not completed"));
        }
    } else if s.issued_equity_units.values().any(|q| *q > 0) {
        return Err(invalid("liquidation cannot invent plan equity"));
    }
    let mut values = s
        .actor_cash_fen
        .iter()
        .map(|(a, q)| Ok((a.clone(), ExactValueV11::from_fen(*q)?)))
        .collect::<Result<V11Values, CbPricingError>>()?;
    if s.confirmed_plan_id.is_none() && s.domain_cash_fen.values().any(|q| *q > 0) {
        return Err(v11_tail("unallocated liquidation surplus"));
    }
    if let Some(id) = &s.confirmed_plan_id {
        let p = cfg
            .plans
            .iter()
            .find(|p| &p.plan_id == id)
            .ok_or_else(|| invalid("unknown terminal cap table"))?;
        let units = reorg_units(p)?;
        if s.domain_cash_fen.values().any(|q| *q > 0) {
            return Err(v11_tail(
                "estate residual cash lacks a lawful terminal equity owner",
            ));
        }
        if units > 0 {
            for (actor, q) in &s.issued_equity_units {
                let equity = ExactValueV11::new(i128::from(*q), units)?
                    .scale(&p.post_plan_equity_value_fen)?;
                let cash = values
                    .get(actor)
                    .ok_or_else(|| invalid("unknown equity owner"))?;
                values.insert(actor.clone(), cash.checked_add(&equity)?);
            }
        }
    }
    Ok(values)
}
struct ReorgGame<'a> {
    cfg: &'a ReorgConfigV11,
    nodes: &'a [ReorgNodeV11],
    calendar: &'a ChinaExchangeCalendar,
}
impl V11Game for ReorgGame<'_> {
    crate::governance::impl_v11_game_header!(ReorgStateV11, initial: cfg.initial, nodes: nodes);
    fn enter(&self, s: &Self::State, n: usize) -> Result<Self::State, CbPricingError> {
        reorg_enter(self.cfg, s, &self.nodes[n], self.calendar)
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
        reorg_action(
            self.cfg,
            &mut s,
            &self.nodes[n],
            &stage.actor,
            &stage.actions[a].1,
        )?;
        Ok(s)
    }
    fn finish(&self, s: &Self::State, n: usize) -> Result<Self::State, CbPricingError> {
        Ok(reorg_finish(self.cfg, s, &self.nodes[n])?.0)
    }
    fn terminal(&self, s: &Self::State, _: usize) -> Result<V11Values, CbPricingError> {
        reorg_terminal(self.cfg, s)
    }
    fn actors(&self) -> Vec<ActorIdV11> {
        self.cfg.initial.actor_cash_fen.keys().cloned().collect()
    }
    fn validate_node(&self, n: usize) -> Result<(), CbPricingError> {
        let node = &self.nodes[n];
        let open = self.calendar.is_business_day(node.at.date)?;
        if (node.cash_open || node.securities_open) && !open {
            return Err(invalid("closed reorganization settlement calendar"));
        }
        inst_unique(node.realize_assets.iter().map(String::as_str))?;
        if node
            .realize_assets
            .iter()
            .any(|id| !self.cfg.assets.iter().any(|a| &a.asset_id == id))
        {
            return Err(invalid("unknown asset in realization menu"));
        }
        if let Some(court) = &node.court
            && (court.at != node.at
                || court.authority_id.is_empty()
                || !matches!(node.phase, ReorgPhaseV11::CourtDecision)
                || !self.cfg.plans.iter().any(|p| p.plan_id == court.plan_id))
        {
            return Err(invalid("invalid exogenous court assessment"));
        }
        for stage in &node.stages {
            if !self.cfg.initial.actor_cash_fen.contains_key(&stage.actor) {
                return Err(invalid("unknown reorganization stage actor"));
            }
            for (_, a) in &stage.actions {
                if let ReorgActionV11::Propose { plan_id }
                | ReorgActionV11::CommitInvestment { plan_id, .. } = a
                    && !self.cfg.plans.iter().any(|p| &p.plan_id == plan_id)
                {
                    return Err(invalid("unknown plan in action menu"));
                }
            }
        }
        Ok(())
    }
}
pub fn advance_cb_eb_reorganization_state_v11(
    cfg: &ReorgConfigV11,
    input: &ReorgStateV11,
    node: &ReorgNodeV11,
    choices: &[(ActorIdV11, ReorgActionV11)],
    calendar: &ChinaExchangeCalendar,
) -> Result<ReorgTransitionV11, CbPricingError> {
    let mut s = reorg_enter(cfg, input, node, calendar)?;
    for (actor, action) in choices {
        reorg_action(cfg, &mut s, node, actor, action)?;
    }
    let (state, class_passes, cramdown_eligible) = reorg_finish(cfg, &s, node)?;
    reorg_accounts(cfg, input, &state, reorg_will_execute(cfg, input, node)?)?;
    Ok(ReorgTransitionV11 {
        state,
        class_passes,
        cramdown_eligible,
        cash_residual_fen: 0,
        debt_residual_fen: 0,
        equity_residual: 0,
    })
}
pub fn solve_cb_eb_reorganization_game_v11(
    cfg: &ReorgConfigV11,
    nodes: &[ReorgNodeV11],
    calendar: &ChinaExchangeCalendar,
) -> Result<ExactGameResultV11, CbPricingError> {
    reorg_validate(cfg, &cfg.initial)?;
    v11_solve(
        &ReorgGame {
            cfg,
            nodes,
            calendar,
        },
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
pub fn verify_cb_eb_reorganization_deviation_v11(
    cfg: &ReorgConfigV11,
    nodes: &[ReorgNodeV11],
    calendar: &ChinaExchangeCalendar,
    profile: &ExactProfileV11,
    limits: &ExactVerifyConfigV11,
) -> Result<ExactCertificateV11, CbPricingError> {
    reorg_validate(cfg, &cfg.initial)?;
    v11_verify(
        &ReorgGame {
            cfg,
            nodes,
            calendar,
        },
        limits,
        cfg.max_actions_per_stage,
        profile,
    )
}
