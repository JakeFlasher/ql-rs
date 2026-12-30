//! CSRC Order 180 bondholder-meeting, conversion, and trustee-enforcement game.
//! Legal inputs are supplied facts; the kernel deliberately does not infer a
//! meeting coalition or a statutory threshold omitted by the contract.
//! Self-convening uses only the acting holder's registered par. Terminal
//! marks are per remaining bond. Shares and unsettled share entitlements
//! use share par, puts and conversion tails carry their stated cash value.
//! Enforcement receipts replace the defaulted principal in terminal wealth.
use super::{
    CertificateScopeV11, ExactCoverageV11, ExactProfileV11, HistoryStepV11, V11Game, V11Values,
    v11_solve, v11_verify,
};
use crate::{
    ActorIdV11, CbPricingError, ChinaExchangeCalendar, ExactCertificateV11, ExactEdgeV11,
    ExactGameResultV11, ExactRatio, ExactValueV11, ExactVerifyConfigV11, HistoryV11,
    InstitutionalInstant, Venue,
};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BondSeriesIdV17(pub String);
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BondMeetingIdV17(pub String);
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BondGuaranteeIdV17(pub String);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum W17K3aResolutionKindV17 {
    Ordinary,
    MaturityExtension,
    PutReschedule,
    GuaranteeSubstitution,
    Enforcement,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum W17K3aThresholdBaseV17 {
    EligibleOutstanding,
    Attending,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum W17K3aNodeKindV17 {
    Notice,
    Record,
    Vote,
    Resolution,
    Default,
    Enforcement,
    Settlement,
    Terminal,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum W17K3aClaimPriorityV17 {
    PariPassu,
    EnforcementCost,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum W17K3aActionV17 {
    Wait,
    CallMeeting {
        meeting_id: BondMeetingIdV17,
    },
    SelfConvene {
        meeting_id: BondMeetingIdV17,
        caller_par: ExactRatio,
    },
    Attend {
        meeting_id: BondMeetingIdV17,
        lot_id: String,
    },
    Vote {
        meeting_id: BondMeetingIdV17,
        lot_id: String,
        yes: bool,
    },
    CloseMeeting {
        meeting_id: BondMeetingIdV17,
    },
    DeclareDefault {
        default_id: String,
    },
    TrusteeEnforce {
        default_id: String,
    },
    Pay {
        claim_id: String,
        fen: ExactRatio,
    },
    OfferGuarantee {
        guarantee_id: BondGuaranteeIdV17,
    },
    AcceptGuarantee {
        guarantee_id: BondGuaranteeIdV17,
    },
    ElectConversion {
        series_id: BondSeriesIdV17,
        units: u64,
    },
    ElectPut {
        series_id: BondSeriesIdV17,
        units: u64,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct W17K3aBondLotV17 {
    pub lot_id: String,
    pub series_id: BondSeriesIdV17,
    pub holder: ActorIdV11,
    pub units: u64,
    pub registered_at: InstitutionalInstant,
    pub issuer_or_affiliate: bool,
    pub issuer_treasury: bool,
    pub related_party: bool,
    pub guarantor_or_credit_provider: bool,
    pub debt_successor: bool,
    pub trustee_conflicted: bool,
    pub other_conflict: bool,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct W17K3aTermsV17 {
    pub series_id: BondSeriesIdV17,
    pub issue_end: InstitutionalInstant,
    pub principal_per_unit_fen: ExactRatio,
    pub conversion_from: InstitutionalInstant,
    pub conversion_through: InstitutionalInstant,
    pub maturity_at: InstitutionalInstant,
    pub put_from: InstitutionalInstant,
    pub put_through: InstitutionalInstant,
    pub put_reschedule_floor: InstitutionalInstant,
    pub settlement_at: InstitutionalInstant,
    pub conversion_price_fen: ExactRatio,
    pub share_par_fen: ExactRatio,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct W17K3aMeetingV17 {
    pub meeting_id: BondMeetingIdV17,
    pub series_id: BondSeriesIdV17,
    pub notice_at: InstitutionalInstant,
    pub record_at: InstitutionalInstant,
    pub vote_open_at: InstitutionalInstant,
    pub vote_close_at: InstitutionalInstant,
    pub effective_at: InstitutionalInstant,
    pub proposer: ActorIdV11,
    pub resolution: W17K3aResolutionKindV17,
    pub threshold: ExactRatio,
    pub threshold_base: W17K3aThresholdBaseV17,
    pub quorum: ExactRatio,
    pub source: String,
    pub emergency_notice_source: Option<String>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct W17K3aGuaranteeV17 {
    pub guarantee_id: BondGuaranteeIdV17,
    pub guarantor: ActorIdV11,
    pub cap_fen: ExactRatio,
    pub security_fen: ExactRatio,
    pub effective_at: InstitutionalInstant,
    pub source: String,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct W17K3aDefaultFactV17 {
    pub default_id: String,
    pub at: InstitutionalInstant,
    pub evidence: String,
    pub mandate: String,
    pub claim_ids: Vec<String>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct W17K3aClaimV17 {
    pub claim_id: String,
    pub holder: ActorIdV11,
    pub series_id: BondSeriesIdV17,
    pub principal_fen: ExactRatio,
    pub interest_fen: ExactRatio,
    pub admitted_fen: ExactRatio,
    pub priority: W17K3aClaimPriorityV17,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct W17K3aBallotV17 {
    pub meeting_id: BondMeetingIdV17,
    pub lot_id: String,
    pub attends: bool,
    pub yes: bool,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct W17K3aResolutionResultV17 {
    pub meeting_id: BondMeetingIdV17,
    pub passed: bool,
    pub binding: bool,
    pub eligible_units: u128,
    pub attending_units: u128,
    pub yes_units: u128,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct W17K3aStageV17 {
    pub actor: ActorIdV11,
    pub actions: Vec<(String, W17K3aActionV17)>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct W17K3aChoiceV17 {
    pub stage: usize,
    pub action_id: String,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct W17K3aNodeV17 {
    pub index: usize,
    pub kind: W17K3aNodeKindV17,
    pub at: InstitutionalInstant,
    pub stages: Vec<W17K3aStageV17>,
    pub successors: Vec<ExactEdgeV11>,
    pub terminal_cash_fen: BTreeMap<ActorIdV11, ExactRatio>,
    pub terminal_marks_fen: BTreeMap<BondSeriesIdV17, ExactRatio>,
    pub terminal: bool,
}
#[derive(Clone, Debug)]
pub struct W17K3aConfigV17 {
    pub issuer: ActorIdV11,
    pub trustee: ActorIdV11,
    pub guarantors: BTreeSet<ActorIdV11>,
    pub credit_providers: BTreeSet<ActorIdV11>,
    pub affiliates: BTreeSet<ActorIdV11>,
    pub related_parties: BTreeSet<ActorIdV11>,
    pub debt_successors: BTreeSet<ActorIdV11>,
    pub venue: Venue,
    pub calendar: ChinaExchangeCalendar,
    pub terms: Vec<W17K3aTermsV17>,
    pub lots: Vec<W17K3aBondLotV17>,
    pub meetings: Vec<W17K3aMeetingV17>,
    pub guarantees: Vec<W17K3aGuaranteeV17>,
    pub defaults: Vec<W17K3aDefaultFactV17>,
    pub opening_cash_fen: BTreeMap<ActorIdV11, ExactRatio>,
    pub opening_claims: Vec<W17K3aClaimV17>,
    pub terminal_marks_fen: BTreeMap<BondSeriesIdV17, ExactRatio>,
    pub limits: ExactVerifyConfigV11,
    pub max_actions_per_stage: usize,
    pub opening_shares: BTreeMap<(BondSeriesIdV17, ActorIdV11), u64>,
    pub external_enforcement_funding_fen: BTreeMap<String, ExactRatio>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct W17K3aStateV17 {
    pub last_at: Option<InstitutionalInstant>,
    pub cash_fen: BTreeMap<ActorIdV11, ExactRatio>,
    pub bond_lots: Vec<W17K3aBondLotV17>,
    pub frozen_record_lots: BTreeMap<BondMeetingIdV17, BTreeMap<String, u64>>,
    pub ballots: BTreeMap<(BondMeetingIdV17, String), W17K3aBallotV17>,
    pub resolutions: BTreeMap<BondMeetingIdV17, W17K3aResolutionResultV17>,
    pub conversion_claims: BTreeMap<(BondSeriesIdV17, ActorIdV11), ExactRatio>,
    pub put_claims: BTreeMap<(BondSeriesIdV17, ActorIdV11), ExactRatio>,
    pub active_guarantees: BTreeSet<BondGuaranteeIdV17>,
    pub defaulted: BTreeSet<String>,
    pub enforced: BTreeSet<String>,
    pub trustee_escrow_fen: ExactRatio,
    pub trustee_cost_fen: ExactRatio,
    pub recovery_fen: ExactRatio,
    pub holder_recoveries_fen: BTreeMap<ActorIdV11, ExactRatio>,
    pub residual_cash_fen: ExactRatio,
    /// One-shot notices, ballots, guarantee offers, claim receipts and
    /// dated lot elections. Preserve these records when resuming a game.
    pub processed_ids: BTreeSet<String>,
    pub history: HistoryV11,
    pub registered_shares: BTreeMap<(BondSeriesIdV17, ActorIdV11), u64>,
    pub pending_share_entitlements:
        BTreeMap<(BondSeriesIdV17, ActorIdV11), (InstitutionalInstant, u64)>,
    pub conversion_cash_tails_fen: BTreeMap<(BondSeriesIdV17, ActorIdV11), ExactRatio>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct W17K3aTransitionV17 {
    pub state: W17K3aStateV17,
    pub currency_residual: ExactValueV11,
    pub bond_residual_units: BTreeMap<BondSeriesIdV17, i128>,
    pub share_entitlement_residual: ExactValueV11,
    pub claim_residual_fen: ExactValueV11,
    pub guarantee_residual_fen: ExactValueV11,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct W17K3aDeviationReportV17 {
    pub certificate: ExactCertificateV11,
    pub max_unilateral_deviation_fen: Option<ExactRatio>,
}

fn bad(s: impl Into<String>) -> CbPricingError {
    CbPricingError::InvalidInput(s.into())
}
fn z() -> ExactRatio {
    ExactRatio::integer(0)
}
fn one() -> ExactRatio {
    ExactRatio::integer(1)
}
fn valid_ratio(r: &ExactRatio) -> bool {
    r.denominator != 0
}
fn positive(r: &ExactRatio) -> bool {
    valid_ratio(r) && r.numerator != 0
}
fn at_le(a: &ExactRatio, b: &ExactRatio) -> Result<bool, CbPricingError> {
    Ok(a.checked_cmp(b)? != Ordering::Greater)
}
fn at_ge(a: &ExactRatio, b: &ExactRatio) -> Result<bool, CbPricingError> {
    Ok(a.checked_cmp(b)? != Ordering::Less)
}
fn div(a: &ExactRatio, b: &ExactRatio) -> Result<ExactRatio, CbPricingError> {
    if b.numerator == 0 {
        return Err(bad("exact division by zero"));
    }
    a.times(&ExactRatio::new(b.denominator, b.numerator)?)
}
fn q(n: u128) -> ExactRatio {
    ExactRatio::integer(n)
}
fn zero_value() -> ExactValueV11 {
    ExactValueV11::from_fen(0).expect("zero exact value")
}

fn unique<T: Ord>(it: impl IntoIterator<Item = T>) -> bool {
    let mut set = BTreeSet::new();
    it.into_iter().all(|x| set.insert(x))
}
fn term<'a>(
    c: &'a W17K3aConfigV17,
    id: &BondSeriesIdV17,
) -> Result<&'a W17K3aTermsV17, CbPricingError> {
    c.terms
        .iter()
        .find(|t| &t.series_id == id)
        .ok_or_else(|| bad("unknown bond series"))
}
fn meeting<'a>(
    c: &'a W17K3aConfigV17,
    id: &BondMeetingIdV17,
) -> Result<&'a W17K3aMeetingV17, CbPricingError> {
    c.meetings
        .iter()
        .find(|m| &m.meeting_id == id)
        .ok_or_else(|| bad("unknown meeting"))
}
fn lot<'a>(c: &'a W17K3aConfigV17, id: &str) -> Result<&'a W17K3aBondLotV17, CbPricingError> {
    c.lots
        .iter()
        .find(|l| l.lot_id == id)
        .ok_or_else(|| bad("unknown bond lot"))
}
fn is_recused(l: &W17K3aBondLotV17) -> bool {
    l.issuer_or_affiliate
        || l.issuer_treasury
        || l.related_party
        || l.guarantor_or_credit_provider
        || l.debt_successor
        || l.trustee_conflicted
        || l.other_conflict
}
fn exact_from_ratio(r: &ExactRatio) -> Result<ExactValueV11, CbPricingError> {
    ExactValueV11::magnitude(false, r.numerator, r.denominator)
}

pub fn validate_w17_k3a_config_v17(c: &W17K3aConfigV17) -> Result<(), CbPricingError> {
    if c.issuer.0.is_empty() || c.trustee.0.is_empty() {
        return Err(bad("issuer/trustee IDs must be nonempty"));
    }
    if c.guarantors
        .iter()
        .chain(&c.credit_providers)
        .chain(&c.affiliates)
        .chain(&c.related_parties)
        .chain(&c.debt_successors)
        .any(|a| a.0.is_empty())
    {
        return Err(bad("configured actor ID is empty"));
    }
    if c.calendar.version.venue != c.venue {
        return Err(bad("calendar venue does not match configured venue"));
    }
    if c.trustee == c.issuer
        || c.guarantors.contains(&c.trustee)
        || c.credit_providers.contains(&c.trustee)
        || c.affiliates.contains(&c.trustee)
        || c.related_parties.contains(&c.trustee)
        || c.debt_successors.contains(&c.trustee)
    {
        return Err(bad("trustee has an issuer/credit conflict"));
    }
    if c.max_actions_per_stage == 0
        || c.limits.max_depth == 0
        || c.limits.max_depth > 256
        || c.limits.max_histories == 0
        || c.limits.max_action_evaluations == 0
    {
        return Err(bad("invalid meeting-game resource limits"));
    }
    if c.terms.is_empty() || !unique(c.terms.iter().map(|x| x.series_id.clone())) {
        return Err(bad("series IDs must be nonempty and unique"));
    }
    for t in &c.terms {
        if t.series_id.0.is_empty()
            || !positive(&t.principal_per_unit_fen)
            || !positive(&t.conversion_price_fen)
            || !positive(&t.share_par_fen)
        {
            return Err(bad("invalid bond terms"));
        }
        if !(t.issue_end < t.conversion_from
            && t.conversion_from <= t.conversion_through
            && t.conversion_through < t.maturity_at
            && t.issue_end <= t.put_from
            && t.put_from <= t.put_through
            && t.put_through < t.put_reschedule_floor
            && t.maturity_at <= t.settlement_at
            && t.put_reschedule_floor <= t.settlement_at)
        {
            return Err(bad("bond clocks are not strictly ordered"));
        }
        if t.conversion_from.date < c.calendar.advance_months(t.issue_end.date, 6)? {
            return Err(bad("conversion starts before the six-month Art. 8 floor"));
        }
        for x in [
            &t.issue_end,
            &t.conversion_from,
            &t.conversion_through,
            &t.maturity_at,
            &t.put_from,
            &t.put_through,
            &t.put_reschedule_floor,
            &t.settlement_at,
        ] {
            if !c.calendar.is_business_day(x.date)? {
                return Err(bad("mandatory instant is not an exchange session"));
            }
        }
    }
    if !unique(c.lots.iter().map(|x| x.lot_id.clone()))
        || c.lots.iter().any(|l| l.lot_id.is_empty() || l.units == 0)
    {
        return Err(bad("lot IDs/units are invalid"));
    }
    for l in &c.lots {
        let t = term(c, &l.series_id)?;
        if l.registered_at > t.settlement_at {
            return Err(bad("lot registration follows settlement"));
        }
        let holder_conflict = l.holder == c.issuer
            || c.guarantors.contains(&l.holder)
            || c.credit_providers.contains(&l.holder)
            || c.affiliates.contains(&l.holder)
            || c.related_parties.contains(&l.holder)
            || c.debt_successors.contains(&l.holder)
            || l.holder == c.trustee;
        if holder_conflict && !is_recused(l) {
            return Err(bad("conflicted lot is mislabeled as eligible"));
        }
        if l.holder.0.is_empty() {
            return Err(bad("lot holder ID is empty"));
        }
        if !c.calendar.is_business_day(l.registered_at.date)? {
            return Err(bad("lot registration is not an exchange session"));
        }
    }
    if !unique(c.meetings.iter().map(|x| x.meeting_id.clone())) {
        return Err(bad("meeting IDs must be unique"));
    }
    for m in &c.meetings {
        term(c, &m.series_id)?;
        if m.meeting_id.0.is_empty()
            || m.source.is_empty()
            || m.proposer.0.is_empty()
            || !(m.notice_at < m.record_at
                && m.record_at < m.vote_open_at
                && m.vote_open_at < m.vote_close_at
                && m.vote_close_at < m.effective_at)
        {
            return Err(bad("meeting clocks/source are invalid"));
        }
        for x in [
            &m.notice_at,
            &m.record_at,
            &m.vote_open_at,
            &m.vote_close_at,
            &m.effective_at,
        ] {
            if !c.calendar.is_business_day(x.date)? {
                return Err(bad("meeting instant is not an exchange session"));
            }
        }
        if !valid_ratio(&m.threshold)
            || !valid_ratio(&m.quorum)
            || !positive(&m.threshold)
            || !positive(&m.quorum)
            || !at_le(&m.threshold, &one())?
            || !at_le(&m.quorum, &one())?
        {
            return Err(bad("meeting ratios must lie in (0,1]"));
        }
        if m.emergency_notice_source
            .as_ref()
            .is_some_and(String::is_empty)
        {
            return Err(bad("emergency notice source is empty"));
        }
        if matches!(
            m.resolution,
            W17K3aResolutionKindV17::MaturityExtension
                | W17K3aResolutionKindV17::PutReschedule
                | W17K3aResolutionKindV17::GuaranteeSubstitution
                | W17K3aResolutionKindV17::Enforcement
        ) && !at_ge(&m.threshold, &ExactRatio::new(2, 3)?)?
        {
            return Err(bad("material resolution requires a two-thirds threshold"));
        }
    }
    if !unique(c.guarantees.iter().map(|x| x.guarantee_id.clone())) {
        return Err(bad("guarantee IDs must be unique"));
    }
    for g in &c.guarantees {
        if g.guarantee_id.0.is_empty()
            || !positive(&g.cap_fen)
            || !positive(&g.security_fen)
            || g.source.is_empty()
            || (!c.guarantors.contains(&g.guarantor) && !c.credit_providers.contains(&g.guarantor))
            || g.guarantor == c.issuer
            || g.guarantor == c.trustee
            || c.affiliates.contains(&g.guarantor)
            || g.guarantor.0.is_empty()
        {
            return Err(bad("invalid/conflicted guarantee"));
        }
    }
    if !unique(c.defaults.iter().map(|x| x.default_id.clone())) {
        return Err(bad("default IDs must be unique"));
    }
    if !unique(c.opening_claims.iter().map(|x| x.claim_id.clone())) {
        return Err(bad("claim IDs must be unique"));
    }
    for x in &c.opening_claims {
        term(c, &x.series_id)?;
        if x.holder.0.is_empty()
            || x.claim_id.is_empty()
            || !positive(&x.principal_fen)
            || !valid_ratio(&x.interest_fen)
            || !positive(&x.admitted_fen)
        {
            return Err(bad("invalid claim"));
        }
        let total = x.principal_fen.plus(&x.interest_fen)?;
        if !at_le(&x.admitted_fen, &total)? {
            return Err(bad("claim exceeds principal and interest"));
        }
    }
    for d in &c.defaults {
        if d.default_id.is_empty() || d.evidence.is_empty() || d.mandate.is_empty() {
            return Err(bad("default fact is incomplete"));
        }
        if !unique(d.claim_ids.iter().cloned()) {
            return Err(bad("default claim IDs are duplicated"));
        }
        if d.claim_ids
            .iter()
            .any(|id| !c.opening_claims.iter().any(|claim| &claim.claim_id == id))
        {
            return Err(bad("default references unknown claim"));
        }
    }
    c.limits.epsilon_fen.checked()?;
    validate_marks(c, &c.terminal_marks_fen)?;
    for (id, owner) in c.opening_shares.keys() {
        term(c, id)?;
        if owner.0.is_empty() {
            return Err(bad("empty opening share owner"));
        }
    }
    for (k, v) in &c.opening_cash_fen {
        if k.0.is_empty() || !valid_ratio(v) {
            return Err(bad("invalid opening cash"));
        }
    }
    for v in c.external_enforcement_funding_fen.values() {
        if !valid_ratio(v) {
            return Err(bad("invalid external funding"));
        }
    }
    if c.external_enforcement_funding_fen
        .keys()
        .any(|id| !c.defaults.iter().any(|d| &d.default_id == id))
    {
        return Err(bad("external funding references unknown default"));
    }
    Ok(())
}

pub fn initialize_w17_k3a_v17(c: &W17K3aConfigV17) -> Result<W17K3aStateV17, CbPricingError> {
    validate_w17_k3a_config_v17(c)?;
    Ok(W17K3aStateV17 {
        last_at: None,
        cash_fen: c.opening_cash_fen.clone(),
        bond_lots: c.lots.clone(),
        frozen_record_lots: BTreeMap::new(),
        ballots: BTreeMap::new(),
        resolutions: BTreeMap::new(),
        conversion_claims: BTreeMap::new(),
        put_claims: BTreeMap::new(),
        active_guarantees: BTreeSet::new(),
        defaulted: BTreeSet::new(),
        enforced: BTreeSet::new(),
        trustee_escrow_fen: z(),
        trustee_cost_fen: z(),
        recovery_fen: z(),
        holder_recoveries_fen: BTreeMap::new(),
        residual_cash_fen: z(),
        processed_ids: BTreeSet::new(),
        history: Vec::new(),
        registered_shares: c.opening_shares.clone(),
        pending_share_entitlements: BTreeMap::new(),
        conversion_cash_tails_fen: BTreeMap::new(),
    })
}

fn process_pending(
    s: &mut W17K3aStateV17,
    at: &InstitutionalInstant,
) -> Result<(), CbPricingError> {
    let keys = s
        .pending_share_entitlements
        .iter()
        .filter(|(_, (when, _))| when <= at)
        .map(|(k, _)| k.clone())
        .collect::<Vec<_>>();
    for key in keys {
        let (_, units) = s
            .pending_share_entitlements
            .remove(&key)
            .ok_or_else(|| bad("pending entitlement disappeared"))?;
        let old = s.registered_shares.get(&key).copied().unwrap_or(0);
        s.registered_shares.insert(
            key,
            old.checked_add(units)
                .ok_or_else(|| bad("share overflow"))?,
        );
    }
    Ok(())
}
fn freeze_records(c: &W17K3aConfigV17, s: &mut W17K3aStateV17, at: &InstitutionalInstant) {
    for m in &c.meetings {
        if m.record_at == *at
            && s.processed_ids
                .contains(&format!("meeting:{}", m.meeting_id.0))
        {
            let mut map = BTreeMap::new();
            for l in &s.bond_lots {
                if l.series_id == m.series_id && l.registered_at <= m.record_at {
                    map.insert(l.lot_id.clone(), l.units);
                }
            }
            s.frozen_record_lots.insert(m.meeting_id.clone(), map);
        }
    }
}
fn find_stage_action(
    n: &W17K3aNodeV17,
    stage: usize,
    id: &str,
) -> Result<(ActorIdV11, W17K3aActionV17), CbPricingError> {
    let st = n.stages.get(stage).ok_or_else(|| bad("unknown stage"))?;
    st.actions
        .iter()
        .find(|(x, _)| x == id)
        .cloned()
        .map(|(_, a)| (st.actor.clone(), a))
        .ok_or_else(|| bad("unknown action ID"))
}

// Keep one amount per exercised lot and instant. The lot ID is the entire
// suffix, so punctuation in a supplied ID cannot change the numeric fields.
struct Election<'a> {
    put: bool,
    when: InstitutionalInstant,
    units: u64,
    lot_id: &'a str,
}
impl Election<'_> {
    fn id(&self) -> String {
        let kind = if self.put { "put" } else { "convert" };
        format!(
            "{kind}:{}:{}:{}:{}:{}",
            self.when.date.days(),
            self.when.phase,
            self.when.sequence,
            self.units,
            self.lot_id
        )
    }
}
fn election(id: &str) -> Result<Option<Election<'_>>, CbPricingError> {
    let mut parts = id.splitn(6, ':');
    let put = match parts.next() {
        Some("put") => true,
        Some("convert") => false,
        _ => return Ok(None),
    };
    let invalid = || bad("invalid lot election record");
    let e = Election {
        put,
        when: InstitutionalInstant {
            date: crate::Date::from_days(
                parts
                    .next()
                    .and_then(|x| x.parse().ok())
                    .ok_or_else(invalid)?,
            ),
            phase: parts
                .next()
                .and_then(|x| x.parse().ok())
                .ok_or_else(invalid)?,
            sequence: parts
                .next()
                .and_then(|x| x.parse().ok())
                .ok_or_else(invalid)?,
        },
        units: parts
            .next()
            .and_then(|x| x.parse().ok())
            .ok_or_else(invalid)?,
        lot_id: parts.next().ok_or_else(invalid)?,
    };
    if e.units == 0 || e.id() != id {
        return Err(invalid());
    }
    Ok(Some(e))
}

type Position = (BondSeriesIdV17, ActorIdV11);
#[derive(Default)]
struct Titles {
    conversions: BTreeMap<Position, ExactRatio>,
    puts: BTreeMap<Position, ExactRatio>,
    tails: BTreeMap<Position, ExactRatio>,
    shares: BTreeMap<Position, u64>,
    pending: BTreeMap<Position, (InstitutionalInstant, u64)>,
}

fn increase<K: Ord>(
    map: &mut BTreeMap<K, ExactRatio>,
    key: K,
    amount: &ExactRatio,
) -> Result<(), CbPricingError> {
    let balance = map.entry(key).or_insert_with(z);
    *balance = balance.plus(amount)?;
    Ok(())
}

fn in_window(t: &W17K3aTermsV17, at: &InstitutionalInstant, put: bool) -> bool {
    if put {
        t.put_from <= *at && *at <= t.put_through
    } else {
        t.conversion_from <= *at && *at <= t.conversion_through
    }
}

// Derive legal title and principal from each registered lot. Intraday
// conversions pool by holder and series before rounding to whole shares.
fn titles(c: &W17K3aConfigV17, s: &W17K3aStateV17) -> Result<Titles, CbPricingError> {
    let mut out = Titles {
        shares: c.opening_shares.clone(),
        ..Titles::default()
    };
    if !s
        .processed_ids
        .iter()
        .any(|id| id.starts_with("put:") || id.starts_with("convert:"))
    {
        if c.lots != s.bond_lots {
            return Err(bad("bond lot title conservation mismatch"));
        }
        return Ok(out);
    }
    let mut days = BTreeMap::new();
    let mut lots = c.lots.clone();
    let by_id: BTreeMap<_, _> = c
        .lots
        .iter()
        .enumerate()
        .map(|(i, l)| (l.lot_id.as_str(), i))
        .collect();
    let mut events = BTreeMap::new();
    for id in &s.processed_ids {
        let Some(e) = election(id)? else { continue };
        let index = *by_id
            .get(e.lot_id)
            .ok_or_else(|| bad("unknown elected lot"))?;
        if events.insert((e.when, index, e.put), e.units).is_some() {
            return Err(bad("duplicate registered lot election"));
        }
    }
    // Replay in chronological order. Within an instant, a pooled election
    // consumes the earliest available lot in the caller's original order.
    let mut registrations: Vec<_> = c
        .lots
        .iter()
        .enumerate()
        .filter(|(_, l)| l.holder != c.issuer && !l.issuer_treasury)
        .collect();
    registrations.sort_unstable_by_key(|(_, l)| &l.registered_at);
    let mut pending = registrations.into_iter().peekable();
    let mut available: BTreeMap<_, BTreeSet<usize>> = BTreeMap::new();
    for ((when, index, put), units) in events {
        while let Some((i, l)) = pending.next_if(|(_, l)| l.registered_at <= when) {
            available
                .entry((&l.series_id, &l.holder))
                .or_default()
                .insert(i);
        }
        let origin = &c.lots[index];
        let eligible = available
            .get_mut(&(&origin.series_id, &origin.holder))
            .ok_or_else(|| bad("invalid election holding"))?;
        let l = &mut lots[index];
        let t = term(c, &l.series_id)?;
        if eligible.first() != Some(&index)
            || s.last_at.as_ref().is_none_or(|last| last < &when)
            || !in_window(t, &when, put)
            || !c.calendar.is_business_day(when.date)?
        {
            return Err(bad("invalid registered lot election"));
        }
        l.units = l
            .units
            .checked_sub(units)
            .ok_or_else(|| bad("election exceeds lot"))?;
        if l.units == 0 {
            eligible.remove(&index);
        }
        let key = (l.series_id.clone(), l.holder.clone());
        let par = t.principal_per_unit_fen.times(&q(units.into()))?;
        if put {
            increase(&mut out.puts, key, &par)?;
        } else {
            increase(&mut out.conversions, key.clone(), &par)?;
            increase(&mut days, (key, when.date), &par)?;
        }
    }
    if lots != s.bond_lots {
        return Err(bad("bond lot title conservation mismatch"));
    }
    for ((key, day), principal) in days {
        let strike = &term(c, &key.0)?.conversion_price_fen;
        let whole = div(&principal, strike)?.floor()?;
        let remainder = principal.minus(&strike.times(&q(whole))?)?;
        increase(&mut out.tails, key.clone(), &remainder)?;
        let units = u64::try_from(whole).map_err(|_| bad("share overflow"))?;
        let when = InstitutionalInstant {
            date: c.calendar.advance_business_days(day, 1)?,
            phase: 0,
            sequence: 0,
        };
        if s.last_at.as_ref().is_some_and(|last| last >= &when) {
            let settled = out.shares.entry(key).or_default();
            *settled = settled
                .checked_add(units)
                .ok_or_else(|| bad("share overflow"))?;
        } else {
            if out
                .shares
                .get(&key)
                .copied()
                .unwrap_or(0)
                .checked_add(units)
                .is_none()
            {
                return Err(bad("pending share overflow"));
            }
            out.pending.insert(key, (when, units));
        }
    }
    Ok(out)
}

fn elect(
    c: &W17K3aConfigV17,
    s: &mut W17K3aStateV17,
    actor: &ActorIdV11,
    series: &BondSeriesIdV17,
    units: u64,
    put: bool,
) -> Result<(), CbPricingError> {
    let t = term(c, series)?;
    let when = s
        .last_at
        .as_ref()
        .ok_or_else(|| super::inst_action("missing election clock"))?;
    if units == 0 || !in_window(t, when, put) || actor == &c.issuer {
        return Err(super::inst_action(
            "conversion or put outside election domain",
        ));
    }
    if c.opening_claims.iter().any(|claim| {
        &claim.series_id == series && &claim.holder == actor && replaces_bonds(c, s, claim)
    }) {
        return Err(super::inst_action(
            "election after replacement by default claim",
        ));
    }
    let mut earlier = BTreeMap::new();
    for marker in &s.processed_ids {
        if let Some(e) = election(marker)?
            && e.put == put
            && e.when == *when
        {
            earlier.insert(e.lot_id.to_owned(), e.units);
        }
    }
    let mut left = units;
    for l in &mut s.bond_lots {
        if left == 0 {
            break;
        }
        if &l.holder != actor
            || &l.series_id != series
            || l.registered_at > *when
            || l.issuer_treasury
            || l.units == 0
        {
            continue;
        }
        let take = left.min(l.units);
        let mut current = Election {
            put,
            when: when.clone(),
            units: take,
            lot_id: &l.lot_id,
        };
        if let Some(prior) = earlier.remove(&l.lot_id) {
            current.units = prior;
            s.processed_ids.remove(&current.id());
            current.units = prior.checked_add(take).ok_or_else(super::v11_numeric)?;
        }
        s.processed_ids.insert(current.id());
        l.units -= take;
        left -= take;
    }
    if left != 0 {
        return Err(super::inst_action("election exceeds registered live bonds"));
    }
    let ledger = titles(c, s)?;
    s.conversion_claims = ledger.conversions;
    s.put_claims = ledger.puts;
    s.registered_shares = ledger.shares;
    s.pending_share_entitlements = ledger.pending;
    s.conversion_cash_tails_fen = ledger.tails;
    Ok(())
}
fn covers(d: &W17K3aDefaultFactV17, id: &str) -> bool {
    d.claim_ids.is_empty() || d.claim_ids.iter().any(|x| x == id)
}
fn replaces_bonds(c: &W17K3aConfigV17, s: &W17K3aStateV17, claim: &W17K3aClaimV17) -> bool {
    claim.priority == W17K3aClaimPriorityV17::PariPassu
        && c.defaults
            .iter()
            .any(|d| s.defaulted.contains(&d.default_id) && covers(d, &claim.claim_id))
}

// One canonical cumulative payment for each claim. IDs can include ':'.
fn receipt(id: &str, paid: &ExactRatio) -> String {
    format!("paid:{}:{}:{id}", paid.numerator, paid.denominator)
}
fn payments(s: &W17K3aStateV17) -> Result<BTreeMap<&str, ExactRatio>, CbPricingError> {
    let mut result = BTreeMap::new();
    for marker in &s.processed_ids {
        let Some(body) = marker.strip_prefix("paid:") else {
            continue;
        };
        let invalid = || bad("invalid claim payment record");
        let mut parts = body.splitn(3, ':');
        let mut number = || {
            parts
                .next()
                .and_then(|x| x.parse().ok())
                .ok_or_else(invalid)
        };
        let paid = ExactRatio::new(number()?, number()?)?;
        let id = parts.next().ok_or_else(invalid)?;
        if paid.numerator == 0 || marker != &receipt(id, &paid) || result.insert(id, paid).is_some()
        {
            return Err(invalid());
        }
    }
    Ok(result)
}
fn enforced_for<'a>(
    c: &'a W17K3aConfigV17,
    s: &W17K3aStateV17,
    id: &str,
) -> Result<&'a W17K3aDefaultFactV17, CbPricingError> {
    let mut matches = c
        .defaults
        .iter()
        .filter(|d| s.enforced.contains(&d.default_id) && covers(d, id));
    let d = matches
        .next()
        .ok_or_else(|| super::inst_action("claim is outside the enforced default mandate"))?;
    if matches.next().is_some() {
        return Err(CbPricingError::UnsupportedClause(
            "payment source ambiguous across enforced mandates".into(),
        ));
    }
    Ok(d)
}

// An explicit mandate can describe claims outside the bond register.
// Where title is present, only its unexercised principal may be replaced.
fn validate_replacements(c: &W17K3aConfigV17, s: &W17K3aStateV17) -> Result<(), CbPricingError> {
    if s.defaulted.is_empty() {
        return Ok(());
    }
    let mut principal = BTreeMap::new();
    for claim in c
        .opening_claims
        .iter()
        .filter(|claim| replaces_bonds(c, s, claim))
    {
        increase(
            &mut principal,
            (&claim.series_id, &claim.holder),
            &claim.principal_fen,
        )?;
    }
    for ((id, holder), covered) in principal {
        let mut lots = s
            .bond_lots
            .iter()
            .filter(|l| &l.holder == holder && &l.series_id == id)
            .peekable();
        if lots.peek().is_none() {
            continue;
        }
        let units = super::v11_sum(
            lots.filter(|l| {
                l.holder != c.issuer
                    && !l.issuer_treasury
                    && s.last_at
                        .as_ref()
                        .is_some_and(|last| l.registered_at <= *last)
            })
            .map(|l| u128::from(l.units)),
        )?;
        let face = term(c, id)?.principal_per_unit_fen.times(&q(units))?;
        if covered.checked_cmp(&face)?.is_gt() {
            return Err(super::inst_action(
                "default claim exceeds remaining registered principal",
            ));
        }
    }
    Ok(())
}

fn validate_recoveries(c: &W17K3aConfigV17, s: &W17K3aStateV17) -> Result<(), CbPricingError> {
    if s.cash_fen != c.opening_cash_fen || s.recovery_fen != z() {
        return Err(bad("unsupported unfunded cash or recovery"));
    }
    let mut amounts = payments(s)?;
    let mut holders = BTreeMap::new();
    let mut costs = z();
    let mut escrow = z();
    for d in c
        .defaults
        .iter()
        .filter(|d| s.enforced.contains(&d.default_id))
    {
        let mut balance = c
            .external_enforcement_funding_fen
            .get(&d.default_id)
            .cloned()
            .unwrap_or_else(z);
        let mut cost_due = false;
        let mut junior_paid = false;
        for claim in c.opening_claims.iter().filter(|x| covers(d, &x.claim_id)) {
            let paid = amounts.remove(claim.claim_id.as_str()).unwrap_or_else(z);
            let ordering = paid.checked_cmp(&claim.admitted_fen)?;
            if ordering.is_gt() {
                return Err(bad("payment exceeds admitted claim"));
            }
            if claim.priority == W17K3aClaimPriorityV17::EnforcementCost {
                costs = costs.plus(&paid)?;
                cost_due |= ordering.is_lt();
            } else {
                junior_paid |= paid.numerator > 0;
            }
            if paid.numerator > 0 {
                enforced_for(c, s, &claim.claim_id)?;
                increase(&mut holders, claim.holder.clone(), &paid)?;
                if paid.checked_cmp(&balance)?.is_gt() {
                    return Err(super::inst_action("payment exceeds mandate funding"));
                }
                balance = balance.minus(&paid)?;
            }
        }
        if junior_paid && cost_due {
            return Err(super::inst_action("enforcement costs must be paid first"));
        }
        escrow = escrow.plus(&balance)?;
    }
    if !amounts.is_empty()
        || holders != s.holder_recoveries_fen
        || costs != s.trustee_cost_fen
        || escrow != s.trustee_escrow_fen
        || escrow != s.residual_cash_fen
    {
        return Err(bad(
            "claim, recovery and trustee escrow conservation mismatch",
        ));
    }
    Ok(())
}

fn pay(
    c: &W17K3aConfigV17,
    s: &mut W17K3aStateV17,
    actor: &ActorIdV11,
    id: &str,
    amount: &ExactRatio,
) -> Result<(), CbPricingError> {
    if actor != &c.trustee || !positive(amount) {
        return Err(super::inst_action(
            "payment must be positive and authorized",
        ));
    }
    let claim = c
        .opening_claims
        .iter()
        .find(|cl| cl.claim_id == id)
        .ok_or_else(|| super::inst_action("unknown claim"))?;
    enforced_for(c, s, id)?;
    let old = payments(s)?.remove(id).unwrap_or_else(z);
    let next = old.plus(amount)?;
    if next.checked_cmp(&claim.admitted_fen)?.is_gt()
        || amount.checked_cmp(&s.trustee_escrow_fen)?.is_gt()
    {
        return Err(super::inst_action(
            "payment exceeds admitted claim or recovery",
        ));
    }
    s.processed_ids.remove(&receipt(id, &old));
    s.processed_ids.insert(receipt(id, &next));
    s.trustee_escrow_fen = s.trustee_escrow_fen.minus(amount)?;
    s.residual_cash_fen = s.trustee_escrow_fen.clone();
    if claim.priority == W17K3aClaimPriorityV17::EnforcementCost {
        s.trustee_cost_fen = s.trustee_cost_fen.plus(amount)?;
    }
    increase(&mut s.holder_recoveries_fen, claim.holder.clone(), amount)?;
    validate_recoveries(c, s)
}
fn self_convene(
    c: &W17K3aConfigV17,
    s: &W17K3aStateV17,
    m: &W17K3aMeetingV17,
    actor: &ActorIdV11,
    caller_par: &ExactRatio,
) -> Result<(), CbPricingError> {
    if m.emergency_notice_source
        .as_ref()
        .is_none_or(String::is_empty)
        || !positive(caller_par)
    {
        return Err(super::inst_action(
            "self-convening lacks trustee-failure or par facts",
        ));
    }
    let t = term(c, &m.series_id)?;
    let units = div(caller_par, &t.principal_per_unit_fen)?;
    let mut total = 0_u128;
    let mut held = 0_u128;
    for l in &s.bond_lots {
        if l.series_id != m.series_id
            || l.registered_at > m.notice_at
            || l.issuer_treasury
            || l.holder == c.issuer
        {
            continue;
        }
        total = super::v11_add(total, l.units.into())?;
        if &l.holder == actor && !is_recused(l) {
            held = super::v11_add(held, l.units.into())?;
        }
    }
    // A group cannot be inferred. Only the caller's own registered,
    // unconflicted holdings count against the outstanding series.
    if units.denominator != 1
        || units.numerator > held
        || total == 0
        || !at_ge(
            &ExactRatio::new(units.numerator, total)?,
            &ExactRatio::new(1, 10)?,
        )?
    {
        return Err(super::inst_action(
            "invalid self-convening holding or ten percent threshold",
        ));
    }
    Ok(())
}

fn action_allowed(kind: W17K3aNodeKindV17, a: &W17K3aActionV17) -> bool {
    use W17K3aActionV17 as A;
    use W17K3aNodeKindV17 as N;
    match a {
        A::Wait => true,
        A::CallMeeting { .. } | A::SelfConvene { .. } => kind == N::Notice,
        A::Attend { .. } | A::Vote { .. } => kind == N::Vote,
        A::CloseMeeting { .. } => kind == N::Resolution,
        A::DeclareDefault { .. } => kind == N::Default,
        A::TrusteeEnforce { .. } => kind == N::Enforcement,
        A::Pay { .. } => matches!(kind, N::Enforcement | N::Settlement),
        A::OfferGuarantee { .. } | A::AcceptGuarantee { .. } => {
            matches!(kind, N::Resolution | N::Settlement)
        }
        A::ElectConversion { .. } | A::ElectPut { .. } => kind == N::Settlement,
    }
}

fn outstanding_claim(
    c: &W17K3aConfigV17,
    s: &W17K3aStateV17,
) -> Result<ExactRatio, CbPricingError> {
    let paid = payments(s)?;
    let mut total = z();
    let mut uncovered = BTreeMap::new();
    for l in &s.bond_lots {
        if !l.issuer_treasury
            && l.holder != c.issuer
            && s.last_at
                .as_ref()
                .is_some_and(|last| last >= &l.registered_at)
        {
            let face = term(c, &l.series_id)?
                .principal_per_unit_fen
                .times(&q(l.units.into()))?;
            increase(&mut uncovered, (&l.series_id, &l.holder), &face)?;
        }
    }
    for claim in &c.opening_claims {
        let amount = paid.get(claim.claim_id.as_str()).cloned().unwrap_or_else(z);
        total = total.plus(&claim.admitted_fen.minus(&amount)?)?;
        if claim.priority == W17K3aClaimPriorityV17::PariPassu
            && let Some(face) = uncovered.get_mut(&(&claim.series_id, &claim.holder))
        {
            *face = if face.checked_cmp(&claim.principal_fen)?.is_gt() {
                face.minus(&claim.principal_fen)?
            } else {
                z()
            };
        }
    }
    for cash in uncovered
        .values()
        .chain(s.put_claims.values())
        .chain(s.conversion_cash_tails_fen.values())
    {
        total = total.plus(cash)?;
    }
    Ok(total)
}
fn meeting_result(
    c: &W17K3aConfigV17,
    s: &W17K3aStateV17,
    m: &W17K3aMeetingV17,
) -> Result<W17K3aResolutionResultV17, CbPricingError> {
    let frozen = s
        .frozen_record_lots
        .get(&m.meeting_id)
        .ok_or_else(|| bad("record snapshot missing"))?;
    let mut eligible = 0u128;
    let mut attending = 0u128;
    let mut yes = 0u128;
    for (id, units) in frozen {
        let l = lot(c, id)?;
        if is_recused(l) {
            continue;
        }
        eligible = eligible
            .checked_add(u128::from(*units))
            .ok_or_else(|| bad("eligible overflow"))?;
        if let Some(b) = s.ballots.get(&(m.meeting_id.clone(), id.clone())) {
            if b.attends {
                attending = attending
                    .checked_add(u128::from(*units))
                    .ok_or_else(|| bad("attendance overflow"))?;
            }
            if b.attends && b.yes {
                yes = yes
                    .checked_add(u128::from(*units))
                    .ok_or_else(|| bad("yes overflow"))?;
            }
        }
    }
    let base = match m.threshold_base {
        W17K3aThresholdBaseV17::EligibleOutstanding => eligible,
        W17K3aThresholdBaseV17::Attending => attending,
    };
    let passed = eligible > 0
        && attending > 0
        && yes > 0
        && at_ge(&ExactRatio::new(attending, eligible)?, &m.quorum)?
        && at_ge(&ExactRatio::new(yes, base)?, &m.threshold)?;
    Ok(W17K3aResolutionResultV17 {
        meeting_id: m.meeting_id.clone(),
        passed,
        binding: passed,
        eligible_units: eligible,
        attending_units: attending,
        yes_units: yes,
    })
}
fn apply_action(
    c: &W17K3aConfigV17,
    s: &mut W17K3aStateV17,
    n: &W17K3aNodeV17,
    actor: &ActorIdV11,
    a: &W17K3aActionV17,
) -> Result<(), CbPricingError> {
    if !action_allowed(n.kind, a) {
        return Err(super::inst_action("action is invalid at this meeting node"));
    }
    match a {
        W17K3aActionV17::Wait => Ok(()),
        W17K3aActionV17::CallMeeting { meeting_id }
        | W17K3aActionV17::SelfConvene { meeting_id, .. } => {
            let m = meeting(c, meeting_id)?;
            if n.at != m.notice_at {
                return Err(super::inst_action("invalid meeting notice time"));
            }
            if let W17K3aActionV17::SelfConvene { caller_par, .. } = a {
                self_convene(c, s, m, actor, caller_par)?;
            } else if actor != &m.proposer {
                return Err(super::inst_action("unauthorized meeting call"));
            }
            if !s.processed_ids.insert(format!("meeting:{}", meeting_id.0)) {
                return Err(super::inst_action("duplicate meeting call"));
            }
            Ok(())
        }
        W17K3aActionV17::Attend { meeting_id, lot_id } => {
            let m = meeting(c, meeting_id)?;
            let l = lot(c, lot_id)?;
            s.frozen_record_lots
                .get(meeting_id)
                .and_then(|x| x.get(lot_id))
                .copied()
                .filter(|x| *x > 0)
                .ok_or_else(|| super::inst_action("lot is not in record snapshot"))?;
            if &l.holder != actor
                || s.resolutions.contains_key(meeting_id)
                || is_recused(l)
                || n.at < m.vote_open_at
                || n.at > m.vote_close_at
            {
                return Err(super::inst_action("invalid attendance"));
            }
            let key = (meeting_id.clone(), lot_id.clone());
            if s.ballots.contains_key(&key) {
                return Err(super::inst_action("duplicate ballot"));
            }
            s.ballots.insert(
                key,
                W17K3aBallotV17 {
                    meeting_id: meeting_id.clone(),
                    lot_id: lot_id.clone(),
                    attends: true,
                    yes: false,
                },
            );
            Ok(())
        }
        W17K3aActionV17::Vote {
            meeting_id,
            lot_id,
            yes,
        } => {
            let m = meeting(c, meeting_id)?;
            let l = lot(c, lot_id)?;
            if &l.holder != actor
                || s.resolutions.contains_key(meeting_id)
                || is_recused(l)
                || n.at < m.vote_open_at
                || n.at > m.vote_close_at
            {
                return Err(super::inst_action("invalid vote clock/holder"));
            }
            let vote_key = ballot_id(meeting_id, lot_id, *yes);
            if s.processed_ids
                .contains(&ballot_id(meeting_id, lot_id, !*yes))
                || !s.processed_ids.insert(vote_key)
            {
                return Err(super::inst_action("duplicate ballot"));
            }
            let b = s
                .ballots
                .get_mut(&(meeting_id.clone(), lot_id.clone()))
                .ok_or_else(|| super::inst_action("vote requires attendance"))?;
            if *yes && !b.attends {
                return Err(super::inst_action("yes vote without attendance"));
            }
            b.yes = *yes;
            Ok(())
        }
        W17K3aActionV17::CloseMeeting { meeting_id } => {
            let m = meeting(c, meeting_id)?;
            if n.at < m.vote_close_at
                || n.at > m.effective_at
                || !s.frozen_record_lots.contains_key(meeting_id)
                || s.resolutions.contains_key(meeting_id)
                || (actor != &m.proposer
                    && actor != &c.trustee
                    && !s.ballots.keys().any(|(mid, id)| {
                        mid == meeting_id && lot(c, id).is_ok_and(|l| &l.holder == actor)
                    }))
            {
                return Err(super::inst_action("meeting cannot be closed"));
            }
            s.resolutions
                .insert(meeting_id.clone(), meeting_result(c, s, m)?);
            Ok(())
        }
        W17K3aActionV17::DeclareDefault { default_id } => {
            let d = c
                .defaults
                .iter()
                .find(|x| &x.default_id == default_id)
                .ok_or_else(|| super::inst_action("unknown default"))?;
            let claimant = c
                .opening_claims
                .iter()
                .any(|claim| &claim.holder == actor && covers(d, &claim.claim_id));
            if (actor != &c.issuer && actor != &c.trustee && !claimant)
                || n.at < d.at
                || d.evidence.is_empty()
                || d.mandate.is_empty()
            {
                return Err(super::inst_action("invalid default declaration"));
            }
            if !s.defaulted.insert(default_id.clone()) {
                return Err(super::inst_action("duplicate default declaration"));
            }
            Ok(())
        }
        W17K3aActionV17::TrusteeEnforce { default_id } => {
            let d = c
                .defaults
                .iter()
                .find(|x| &x.default_id == default_id)
                .ok_or_else(|| super::inst_action("unknown default"))?;
            if actor != &c.trustee
                || !s.defaulted.contains(default_id)
                || d.mandate.is_empty()
                || s.enforced.contains(default_id)
            {
                return Err(super::inst_action(
                    "trustee enforcement mandate/default missing",
                ));
            }
            let funding = c
                .external_enforcement_funding_fen
                .get(default_id)
                .cloned()
                .unwrap_or_else(z);
            s.trustee_escrow_fen = s.trustee_escrow_fen.plus(&funding)?;
            s.residual_cash_fen = s.trustee_escrow_fen.clone();
            s.enforced.insert(default_id.clone());
            Ok(())
        }
        W17K3aActionV17::Pay { claim_id, fen } => pay(c, s, actor, claim_id, fen),
        W17K3aActionV17::OfferGuarantee { guarantee_id } => {
            let g = c
                .guarantees
                .iter()
                .find(|x| &x.guarantee_id == guarantee_id)
                .ok_or_else(|| super::inst_action("unknown guarantee"))?;
            if &g.guarantor != actor
                || g.effective_at < n.at
                || !s.processed_ids.insert(format!("offer:{}", guarantee_id.0))
            {
                return Err(super::inst_action("invalid guarantee offer"));
            }
            Ok(())
        }
        W17K3aActionV17::AcceptGuarantee { guarantee_id } => {
            let g = c
                .guarantees
                .iter()
                .find(|x| &x.guarantee_id == guarantee_id)
                .ok_or_else(|| super::inst_action("unknown guarantee"))?;
            if actor != &c.trustee || g.effective_at > n.at {
                return Err(super::inst_action("invalid guarantee acceptance"));
            }
            let passed = c.meetings.iter().any(|m| {
                m.effective_at <= n.at
                    && m.resolution == W17K3aResolutionKindV17::GuaranteeSubstitution
                    && s.resolutions.get(&m.meeting_id).is_some_and(|r| r.binding)
            });
            if !passed {
                return Err(super::inst_action(
                    "guarantee substitution lacks binding resolution",
                ));
            }
            let required = outstanding_claim(c, s)?;
            if g.cap_fen.checked_cmp(&required)?.is_lt()
                || g.security_fen.checked_cmp(&required)?.is_lt()
            {
                return Err(super::inst_action(
                    "guarantee cap/security is below outstanding claim",
                ));
            }
            if !s
                .processed_ids
                .contains(&format!("offer:{}", guarantee_id.0))
                || !s.active_guarantees.insert(guarantee_id.clone())
            {
                return Err(super::inst_action("guarantee lacks an unaccepted offer"));
            }
            Ok(())
        }
        W17K3aActionV17::ElectConversion { series_id, units } => {
            elect(c, s, actor, series_id, *units, false)
        }
        W17K3aActionV17::ElectPut { series_id, units } => {
            elect(c, s, actor, series_id, *units, true)
        }
    }
}
fn ballot_id(mid: &BondMeetingIdV17, id: &str, yes: bool) -> String {
    format!("ballot:{yes}:{}:{}:{}", mid.0.len(), mid.0, id)
}

fn validate_state(c: &W17K3aConfigV17, s: &W17K3aStateV17) -> Result<(), CbPricingError> {
    if let Some(last) = &s.last_at
        && !c.calendar.is_business_day(last.date)?
    {
        return Err(bad("state is not dated on an exchange session"));
    }
    let reached = |when: &InstitutionalInstant| s.last_at.as_ref().is_some_and(|last| last >= when);
    let ledger = titles(c, s)?;
    if ledger.conversions != s.conversion_claims
        || ledger.puts != s.put_claims
        || ledger.tails != s.conversion_cash_tails_fen
        || ledger.shares != s.registered_shares
        || ledger.pending != s.pending_share_entitlements
    {
        return Err(bad(
            "exercise principal, share entitlement or tail conservation mismatch",
        ));
    }
    if !s.enforced.is_subset(&s.defaulted)
        || s.defaulted.iter().any(|id| {
            !c.defaults
                .iter()
                .any(|d| &d.default_id == id && reached(&d.at))
        })
    {
        return Err(bad("invalid default/enforcement state"));
    }
    validate_replacements(c, s)?;
    validate_recoveries(c, s)?;
    for marker in &s.processed_ids {
        let known = if let Some(id) = marker.strip_prefix("meeting:") {
            c.meetings
                .iter()
                .any(|m| m.meeting_id.0 == id && reached(&m.notice_at))
        } else if let Some(id) = marker.strip_prefix("offer:") {
            c.guarantees.iter().any(|g| g.guarantee_id.0 == id) && s.last_at.is_some()
        } else if marker.starts_with("ballot:") {
            s.ballots
                .iter()
                .any(|((m, id), b)| ballot_id(m, id, b.yes) == *marker)
        } else {
            marker.starts_with("paid:")
                || marker.starts_with("convert:")
                || marker.starts_with("put:")
        };
        if !known {
            return Err(bad("unknown processed action"));
        }
    }
    for id in &s.active_guarantees {
        let g = c
            .guarantees
            .iter()
            .find(|g| &g.guarantee_id == id)
            .ok_or_else(|| bad("unknown active guarantee"))?;
        let amount = outstanding_claim(c, s)?;
        if !reached(&g.effective_at)
            || g.cap_fen.checked_cmp(&amount)?.is_lt()
            || g.security_fen.checked_cmp(&amount)?.is_lt()
            || !s.processed_ids.contains(&format!("offer:{}", id.0))
            || !c.meetings.iter().any(|m| {
                m.resolution == W17K3aResolutionKindV17::GuaranteeSubstitution
                    && reached(&m.effective_at)
                    && s.resolutions.get(&m.meeting_id).is_some_and(|r| r.binding)
            })
        {
            return Err(bad("invalid active guarantee"));
        }
    }
    for mid in s.frozen_record_lots.keys().chain(s.resolutions.keys()) {
        meeting(c, mid)?;
    }
    for m in &c.meetings {
        let id = &m.meeting_id;
        let called = s.processed_ids.contains(&format!("meeting:{}", id.0));
        if reached(&m.record_at) && called {
            let mut lots: BTreeMap<_, _> = c
                .lots
                .iter()
                .filter(|l| l.series_id == m.series_id && l.registered_at <= m.record_at)
                .map(|l| (l.lot_id.clone(), l.units))
                .collect();
            for record in &s.processed_ids {
                if let Some(e) = election(record)?
                    && e.when < m.record_at
                    && let Some(units) = lots.get_mut(e.lot_id)
                {
                    *units = units
                        .checked_sub(e.units)
                        .ok_or_else(|| bad("invalid record-date ownership"))?;
                }
            }
            if s.frozen_record_lots.get(id) != Some(&lots) {
                return Err(bad("invalid frozen record snapshot"));
            }
        } else if s.frozen_record_lots.contains_key(id) {
            return Err(bad("record before meeting notice or record time"));
        }
        if let Some(result) = s.resolutions.get(id)
            && (!reached(&m.vote_close_at) || result != &meeting_result(c, s, m)?)
        {
            return Err(bad("resolution disagrees with recorded ballots"));
        }
    }
    for ((mid, id), b) in &s.ballots {
        let m = meeting(c, mid)?;
        if &b.meeting_id != mid
            || &b.lot_id != id
            || !b.attends
            || is_recused(lot(c, id)?)
            || !reached(&m.vote_open_at)
            || (b.yes && !s.processed_ids.contains(&ballot_id(mid, id, true)))
            || s.frozen_record_lots
                .get(mid)
                .and_then(|lots| lots.get(id))
                .is_none_or(|units| *units == 0)
        {
            return Err(bad("invalid ballot or record-date holding"));
        }
    }
    Ok(())
}

pub fn validate_w17_k3a_state_v17(
    c: &W17K3aConfigV17,
    s: &W17K3aStateV17,
) -> Result<(), CbPricingError> {
    validate_w17_k3a_config_v17(c)?;
    validate_state(c, s)
}

fn validate_marks(
    c: &W17K3aConfigV17,
    marks: &BTreeMap<BondSeriesIdV17, ExactRatio>,
) -> Result<(), CbPricingError> {
    for (id, value) in marks {
        term(c, id)?;
        value.checked()?;
    }
    Ok(())
}

fn validate_node(c: &W17K3aConfigV17, n: &W17K3aNodeV17) -> Result<(), CbPricingError> {
    if !c.calendar.is_business_day(n.at.date)? || n.index == usize::MAX {
        return Err(bad("invalid node session/index"));
    }
    if n.terminal != (n.kind == W17K3aNodeKindV17::Terminal)
        || n.terminal && !n.successors.is_empty()
    {
        return Err(bad("inconsistent meeting terminal node"));
    }
    if n.stages.len() > 128 {
        return Err(CbPricingError::ResourceLimit("V11 stage budget".into()));
    }
    for st in &n.stages {
        if st.actions.len() > c.max_actions_per_stage {
            return Err(CbPricingError::ResourceLimit(
                "bondholder-meeting stage action bound".into(),
            ));
        }
        if st.actor.0.is_empty() || st.actions.is_empty() {
            return Err(bad("empty meeting stage"));
        }
        super::inst_unique(st.actions.iter().map(|(id, _)| id.as_str()))?;
    }
    validate_marks(c, &n.terminal_marks_fen)?;
    if n.terminal_cash_fen
        .iter()
        .any(|(a, v)| a.0.is_empty() || !valid_ratio(v))
    {
        return Err(bad("invalid terminal cash"));
    }
    Ok(())
}

fn enter_node(
    c: &W17K3aConfigV17,
    input: &W17K3aStateV17,
    n: &W17K3aNodeV17,
) -> Result<W17K3aStateV17, CbPricingError> {
    if let Some(last) = &input.last_at {
        if last > &n.at {
            return Err(bad("node clock moved backwards"));
        }
        // Resuming within an instant must preserve the pre-action record.
        if last == &n.at {
            return Ok(input.clone());
        }
    }
    let mandatory = c.meetings.iter().flat_map(|m| {
        [
            &m.notice_at,
            &m.record_at,
            &m.vote_open_at,
            &m.vote_close_at,
            &m.effective_at,
        ]
    });
    if mandatory
        .chain(c.terms.iter().map(|t| &t.settlement_at))
        .any(|at| at < &n.at && input.last_at.as_ref().is_none_or(|last| last < at))
    {
        return Err(bad("skipped mandatory event clock"));
    }
    let mut s = input.clone();
    s.last_at = Some(n.at.clone());
    process_pending(&mut s, &n.at)?;
    freeze_records(c, &mut s, &n.at);
    Ok(s)
}
pub fn advance_w17_k3a_v17(
    c: &W17K3aConfigV17,
    input: &W17K3aStateV17,
    n: &W17K3aNodeV17,
    choices: &[W17K3aChoiceV17],
) -> Result<W17K3aTransitionV17, CbPricingError> {
    validate_w17_k3a_state_v17(c, input)?;
    validate_node(c, n)?;
    if choices.len() != n.stages.len() {
        return Err(bad("missing or extra stage choice"));
    }
    let mut s = enter_node(c, input, n)?;
    s.history.push(HistoryStepV11::Arrive { node: n.index });
    for (i, ch) in choices.iter().enumerate() {
        if ch.stage != i {
            return Err(bad("meeting choices must follow stage order"));
        }
        let (actor, a) = find_stage_action(n, ch.stage, &ch.action_id)?;
        apply_action(c, &mut s, n, &actor, &a)?;
        s.history.push(HistoryStepV11::Choose {
            node: n.index,
            stage: ch.stage,
            actor,
            action_id: ch.action_id.clone(),
        });
    }
    validate_state(c, &s)?;
    let mut bond_residual_units = BTreeMap::new();
    for t in &c.terms {
        bond_residual_units.insert(t.series_id.clone(), 0);
    }
    Ok(W17K3aTransitionV17 {
        state: s,
        currency_residual: zero_value(),
        bond_residual_units,
        share_entitlement_residual: zero_value(),
        claim_residual_fen: zero_value(),
        guarantee_residual_fen: zero_value(),
    })
}

fn marked_wealth(
    c: &W17K3aConfigV17,
    s: &W17K3aStateV17,
    n: &W17K3aNodeV17,
    actor: &ActorIdV11,
) -> Result<ExactValueV11, CbPricingError> {
    // Cash overrides replace the wallet only. Settled recoveries are held
    // separately, and the trustee never owns the undisbursed escrow.
    let mut wealth = n
        .terminal_cash_fen
        .get(actor)
        .or_else(|| s.cash_fen.get(actor))
        .cloned()
        .unwrap_or_else(z);
    if let Some(recovery) = s.holder_recoveries_fen.get(actor) {
        wealth = wealth.plus(recovery)?;
    }
    for t in &c.terms {
        let id = &t.series_id;
        let key = (id.clone(), actor.clone());
        let shares = s.registered_shares.get(&key).copied().unwrap_or(0);
        let pending = s.pending_share_entitlements.get(&key).map_or(0, |p| p.1);
        let equity = t
            .share_par_fen
            .times(&q(u128::from(shares) + u128::from(pending)))?;
        wealth = wealth.plus(&equity)?;
        for cash in [
            s.put_claims.get(&key),
            s.conversion_cash_tails_fen.get(&key),
        ]
        .into_iter()
        .flatten()
        {
            wealth = wealth.plus(cash)?;
        }
        let units = super::v11_sum(
            s.bond_lots
                .iter()
                .filter(|l| {
                    &l.holder == actor
                        && &l.series_id == id
                        && l.registered_at <= n.at
                        && !l.issuer_treasury
                        && l.holder != c.issuer
                })
                .map(|l| u128::from(l.units)),
        )?;
        if units == 0 {
            continue;
        }
        // A declared pari-passu claim replaces the registered debt. Payment
        // changes realized recovery, never the number of marked bonds.
        let replaced = c
            .opening_claims
            .iter()
            .filter(|claim| {
                &claim.series_id == id && &claim.holder == actor && replaces_bonds(c, s, claim)
            })
            .try_fold(z(), |total, claim| total.plus(&claim.principal_fen))?;
        let amount = div(&replaced, &t.principal_per_unit_fen)?;
        if amount.denominator != 1 || amount.numerator > units {
            return Err(CbPricingError::UnsupportedClause(
                "default principal is not allocated to whole live bonds".into(),
            ));
        }
        let remaining = units - amount.numerator;
        if remaining > 0 {
            let mark = n
                .terminal_marks_fen
                .get(id)
                .or_else(|| c.terminal_marks_fen.get(id))
                .or_else(|| (n.at >= t.settlement_at).then_some(&t.principal_per_unit_fen))
                .ok_or_else(|| {
                    CbPricingError::UnsupportedClause(
                        "remaining live bonds need a terminal mark".into(),
                    )
                })?;
            wealth = wealth.plus(&mark.times(&q(remaining))?)?;
        }
    }
    exact_from_ratio(&wealth)
}

struct W17K3aGame<'a> {
    c: &'a W17K3aConfigV17,
    initial: W17K3aStateV17,
    nodes: &'a [W17K3aNodeV17],
    actors: Vec<ActorIdV11>,
}
impl<'a> W17K3aGame<'a> {
    fn node(&self, n: usize) -> Result<&W17K3aNodeV17, CbPricingError> {
        self.nodes.get(n).ok_or_else(|| bad("unknown game node"))
    }
    fn chosen(
        &self,
        state: &W17K3aStateV17,
        n: usize,
        k: usize,
        a: usize,
    ) -> Result<W17K3aStateV17, CbPricingError> {
        let node = self.node(n)?;
        let st = node
            .stages
            .get(k)
            .ok_or_else(|| bad("unknown game stage"))?;
        let (_, act) = st.actions.get(a).ok_or_else(|| bad("unknown action"))?;
        let mut s = state.clone();
        apply_action(self.c, &mut s, node, &st.actor, act)?;
        Ok(s)
    }
}
impl V11Game for W17K3aGame<'_> {
    crate::governance::impl_v11_game_header!(W17K3aStateV17);
    fn enter(&self, state: &Self::State, n: usize) -> Result<Self::State, CbPricingError> {
        enter_node(self.c, state, self.node(n)?)
    }
    fn action(
        &self,
        state: &Self::State,
        n: usize,
        k: usize,
        a: usize,
    ) -> Result<Self::State, CbPricingError> {
        self.chosen(state, n, k, a)
    }
    fn finish(&self, state: &Self::State, _n: usize) -> Result<Self::State, CbPricingError> {
        validate_state(self.c, state)?;
        Ok(state.clone())
    }
    fn terminal(&self, state: &Self::State, n: usize) -> Result<V11Values, CbPricingError> {
        let node = self.node(n)?;
        if !node.terminal {
            return Err(bad("nonterminal node"));
        }
        self.actors
            .iter()
            .map(|actor| Ok((actor.clone(), marked_wealth(self.c, state, node, actor)?)))
            .collect()
    }
    fn actors(&self) -> Vec<ActorIdV11> {
        self.actors.clone()
    }
    fn validate_node(&self, n: usize) -> Result<(), CbPricingError> {
        let node = self.node(n)?;
        if node.index != n {
            return Err(bad("node index mismatch"));
        }
        if node.terminal != node.successors.is_empty() {
            return Err(bad("meeting terminal status disagrees with game edges"));
        }
        validate_node(self.c, node)
    }
}
fn make_game<'a>(
    c: &'a W17K3aConfigV17,
    initial: &W17K3aStateV17,
    nodes: &'a [W17K3aNodeV17],
) -> W17K3aGame<'a> {
    let mut a = BTreeSet::new();
    a.insert(c.issuer.clone());
    a.insert(c.trustee.clone());
    for x in c
        .guarantors
        .iter()
        .chain(&c.credit_providers)
        .chain(&c.affiliates)
        .chain(&c.related_parties)
        .chain(&c.debt_successors)
    {
        a.insert(x.clone());
    }
    for l in &c.lots {
        a.insert(l.holder.clone());
    }
    for m in &c.meetings {
        a.insert(m.proposer.clone());
    }
    a.extend(c.opening_cash_fen.keys().cloned());
    a.extend(c.opening_shares.keys().map(|(_, a)| a.clone()));
    a.extend(c.opening_claims.iter().map(|cl| cl.holder.clone()));
    for n in nodes {
        a.extend(n.terminal_cash_fen.keys().cloned());
        for st in &n.stages {
            a.insert(st.actor.clone());
        }
    }
    W17K3aGame {
        c,
        initial: initial.clone(),
        nodes,
        actors: a.into_iter().collect(),
    }
}
pub fn solve_w17_k3a_game_v17(
    c: &W17K3aConfigV17,
    initial: &W17K3aStateV17,
    nodes: &[W17K3aNodeV17],
) -> Result<ExactGameResultV11, CbPricingError> {
    validate_w17_k3a_state_v17(c, initial)?;
    if nodes.is_empty() {
        return Err(bad("empty game"));
    }
    let mut limits = c.limits.clone();
    limits.scope = CertificateScopeV11::RootAndEveryFeasibleSubgame;
    limits.epsilon_fen = z();
    let g = make_game(c, initial, nodes);
    v11_solve(&g, &limits, c.max_actions_per_stage)
}
pub fn verify_w17_k3a_deviation_v17(
    c: &W17K3aConfigV17,
    initial: &W17K3aStateV17,
    nodes: &[W17K3aNodeV17],
    profile: &ExactProfileV11,
) -> Result<W17K3aDeviationReportV17, CbPricingError> {
    validate_w17_k3a_state_v17(c, initial)?;
    if nodes.is_empty() {
        return Err(bad("empty game"));
    }
    let mut limits = c.limits.clone();
    limits.scope = CertificateScopeV11::RootAndEveryFeasibleSubgame;
    limits.epsilon_fen = z();
    let g = make_game(c, initial, nodes);
    let certificate = v11_verify(&g, &limits, c.max_actions_per_stage, profile)?;
    let max = if !matches!(certificate.coverage, ExactCoverageV11::Complete) {
        None
    } else {
        let mut m = z();
        for a in &certificate.actors {
            if a.max_subgame_gain_fen.checked_cmp(&m)?.is_gt() {
                m = a.max_subgame_gain_fen.clone();
            }
        }
        for a in &certificate.actors {
            if a.root_gain_fen.checked_cmp(&z())?.is_gt()
                || a.max_subgame_gain_fen.checked_cmp(&z())?.is_gt()
            {
                return Err(bad("nonzero unilateral deviation"));
            }
        }
        Some(m)
    };
    Ok(W17K3aDeviationReportV17 {
        certificate,
        max_unilateral_deviation_fen: max,
    })
}

pub use self::BondGuaranteeIdV17 as BondGuaranteeId;
pub use self::BondMeetingIdV17 as BondMeetingId;
pub use self::BondSeriesIdV17 as BondSeriesId;
pub type BondholderMeetingResolutionKind = W17K3aResolutionKindV17;
pub type BondholderMeetingThresholdBase = W17K3aThresholdBaseV17;
pub type BondholderMeetingNodeKind = W17K3aNodeKindV17;
pub type BondholderMeetingClaimPriority = W17K3aClaimPriorityV17;
pub type BondholderMeetingAction = W17K3aActionV17;
pub type BondholderMeetingBondLot = W17K3aBondLotV17;
pub type BondholderMeetingTerms = W17K3aTermsV17;
pub type BondholderMeetingSpec = W17K3aMeetingV17;
pub type BondholderMeetingGuarantee = W17K3aGuaranteeV17;
pub type BondholderMeetingDefaultFact = W17K3aDefaultFactV17;
pub type BondholderMeetingClaim = W17K3aClaimV17;
pub type BondholderMeetingBallot = W17K3aBallotV17;
pub type BondholderMeetingResolutionResult = W17K3aResolutionResultV17;
pub type BondholderMeetingStage = W17K3aStageV17;
pub type BondholderMeetingChoice = W17K3aChoiceV17;
pub type BondholderMeetingNode = W17K3aNodeV17;
pub type BondholderMeetingCsrc180Config = W17K3aConfigV17;
pub type BondholderMeetingCsrc180State = W17K3aStateV17;
pub type BondholderMeetingCsrc180Transition = W17K3aTransitionV17;
pub type BondholderMeetingCsrc180DeviationReport = W17K3aDeviationReportV17;

pub use self::advance_w17_k3a_v17 as advance_bondholder_meeting_csrc180;
pub use self::initialize_w17_k3a_v17 as initialize_bondholder_meeting_csrc180;
pub use self::solve_w17_k3a_game_v17 as solve_bondholder_meeting_csrc180_game;
pub use self::validate_w17_k3a_config_v17 as validate_bondholder_meeting_csrc180_config;
pub use self::validate_w17_k3a_state_v17 as validate_bondholder_meeting_csrc180_state;
pub use self::verify_w17_k3a_deviation_v17 as verify_bondholder_meeting_csrc180_deviation;
