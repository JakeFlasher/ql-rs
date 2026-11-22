//! CSRC Order 180 bondholder-meeting, conversion, and trustee-enforcement game.
//! Legal inputs are supplied facts; the kernel deliberately does not infer a
//! meeting coalition or a statutory threshold omitted by the contract.
use super::{
    CertificateScopeV11, ExactCoverageV11, ExactProfileV11, HistoryStepV11, V11Game, V11Values,
    v11_mul, v11_solve, v11_verify,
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
fn add(a: &ExactRatio, b: &ExactRatio) -> Result<ExactRatio, CbPricingError> {
    a.plus(b)
}
fn mul(a: &ExactRatio, b: &ExactRatio) -> Result<ExactRatio, CbPricingError> {
    a.times(b)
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
    ExactValueV11::new(
        i128::try_from(r.numerator).map_err(|_| bad("exact value overflow"))?,
        r.denominator,
    )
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
    {
        return Err(bad("trustee has an issuer/credit conflict"));
    }
    if c.max_actions_per_stage == 0 {
        return Err(bad("max_actions_per_stage must be positive"));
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
        term(c, &l.series_id)?;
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
        if x.claim_id.is_empty()
            || !positive(&x.principal_fen)
            || !valid_ratio(&x.interest_fen)
            || !positive(&x.admitted_fen)
        {
            return Err(bad("invalid claim"));
        }
        let total = add(&x.principal_fen, &x.interest_fen)?;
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
    for (k, v) in &c.opening_cash_fen {
        let _ = k;
        if !valid_ratio(v) {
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
    let mut registered_shares = BTreeMap::new();
    for (k, v) in &c.opening_shares {
        registered_shares.insert(k.clone(), *v);
    }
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
        registered_shares,
        pending_share_entitlements: BTreeMap::new(),
        conversion_cash_tails_fen: BTreeMap::new(),
    })
}

fn process_pending(
    c: &W17K3aConfigV17,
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
    let _ = c;
    Ok(())
}
fn freeze_records(
    c: &W17K3aConfigV17,
    s: &mut W17K3aStateV17,
    at: &InstitutionalInstant,
) -> Result<(), CbPricingError> {
    for m in &c.meetings {
        if m.record_at == *at && !s.frozen_record_lots.contains_key(&m.meeting_id) {
            let mut map = BTreeMap::new();
            for l in &s.bond_lots {
                if l.series_id == m.series_id && l.registered_at <= m.record_at {
                    map.insert(l.lot_id.clone(), l.units);
                }
            }
            s.frozen_record_lots.insert(m.meeting_id.clone(), map);
        }
    }
    Ok(())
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

fn outstanding_claim(
    c: &W17K3aConfigV17,
    s: &W17K3aStateV17,
    series: &BondSeriesIdV17,
) -> Result<ExactRatio, CbPricingError> {
    let mut total = z();
    for cl in c.opening_claims.iter().filter(|x| &x.series_id == series) {
        let paid = s
            .holder_recoveries_fen
            .get(&cl.holder)
            .cloned()
            .unwrap_or_else(z);
        if cl.admitted_fen.checked_cmp(&paid)?.is_gt() {
            total = add(&total, &cl.admitted_fen.minus(&paid)?)?;
        }
    }
    if total.numerator == 0 {
        for l in &s.bond_lots {
            if &l.series_id == series && !is_recused(l) {
                total = add(
                    &total,
                    &mul(
                        &term(c, series)?.principal_per_unit_fen,
                        &q(u128::from(l.units)),
                    )?,
                )?;
            }
        }
    }
    Ok(total)
}
fn available_lot_units(s: &W17K3aStateV17, actor: &ActorIdV11, series: &BondSeriesIdV17) -> u64 {
    s.bond_lots
        .iter()
        .filter(|l| &l.holder == actor && &l.series_id == series)
        .map(|l| l.units)
        .sum()
}
fn close_meeting(
    c: &W17K3aConfigV17,
    s: &mut W17K3aStateV17,
    m: &W17K3aMeetingV17,
    at: &InstitutionalInstant,
) -> Result<(), CbPricingError> {
    if s.resolutions.contains_key(&m.meeting_id) || *at < m.vote_open_at || *at > m.effective_at {
        return Err(bad("meeting cannot be closed"));
    }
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
    let qok = eligible != 0
        && attending != 0
        && v11_mul(attending, m.quorum.denominator)? >= v11_mul(eligible, m.quorum.numerator)?;
    let base = if matches!(
        m.threshold_base,
        W17K3aThresholdBaseV17::EligibleOutstanding
    ) {
        eligible
    } else {
        attending
    };
    let tok = base != 0
        && yes != 0
        && v11_mul(yes, m.threshold.denominator)? >= v11_mul(base, m.threshold.numerator)?;
    s.resolutions.insert(
        m.meeting_id.clone(),
        W17K3aResolutionResultV17 {
            meeting_id: m.meeting_id.clone(),
            passed: qok && tok,
            binding: qok && tok,
            eligible_units: eligible,
            attending_units: attending,
            yes_units: yes,
        },
    );
    Ok(())
}
fn apply_action(
    c: &W17K3aConfigV17,
    s: &mut W17K3aStateV17,
    n: &W17K3aNodeV17,
    actor: &ActorIdV11,
    a: &W17K3aActionV17,
) -> Result<(), CbPricingError> {
    match a {
        W17K3aActionV17::Wait => Ok(()),
        W17K3aActionV17::CallMeeting { meeting_id } => {
            let m = meeting(c, meeting_id)?;
            if actor != &m.proposer || n.at != m.notice_at {
                return Err(bad("unauthorized meeting call"));
            }
            Ok(())
        }
        W17K3aActionV17::SelfConvene {
            meeting_id,
            caller_par,
        } => {
            let m = meeting(c, meeting_id)?;
            let represented = c.lots.iter().any(|l| &l.holder == actor && !is_recused(l));
            if actor != &c.issuer && actor != &c.trustee && !represented
                || m.emergency_notice_source
                    .as_ref()
                    .is_none_or(String::is_empty)
            {
                return Err(bad("self-convening lacks trustee-failure/notice facts"));
            }
            let outstanding = c
                .lots
                .iter()
                .filter(|l| l.series_id == m.series_id && !is_recused(l))
                .try_fold(z(), |x, l| {
                    add(
                        &x,
                        &mul(
                            &term(c, &l.series_id)?.principal_per_unit_fen,
                            &q(u128::from(l.units)),
                        )?,
                    )
                })?;
            if mul(caller_par, &q(10))?.checked_cmp(&outstanding)? == Ordering::Less {
                return Err(bad("self-convening holder group is below ten percent"));
            }
            Ok(())
        }
        W17K3aActionV17::Attend { meeting_id, lot_id } => {
            let m = meeting(c, meeting_id)?;
            let l = lot(c, lot_id)?;
            let frozen = s
                .frozen_record_lots
                .get(meeting_id)
                .and_then(|x| x.get(lot_id))
                .copied()
                .filter(|x| *x > 0)
                .ok_or_else(|| bad("lot is not in record snapshot"))?;
            let _ = frozen;
            if &l.holder != actor
                || is_recused(l)
                || n.at < m.vote_open_at
                || n.at > m.vote_close_at
            {
                return Err(bad("invalid attendance"));
            }
            let key = (meeting_id.clone(), lot_id.clone());
            if s.ballots.contains_key(&key) {
                return Err(bad("duplicate ballot"));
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
                || is_recused(l)
                || n.at < m.vote_open_at
                || n.at > m.vote_close_at
            {
                return Err(bad("invalid vote clock/holder"));
            }
            let vote_key = format!(
                "ballot:{}:{}:{}:{}",
                meeting_id.0.len(),
                meeting_id.0,
                lot_id.len(),
                lot_id
            );
            if !s
                .ballots
                .contains_key(&(meeting_id.clone(), lot_id.clone()))
            {
                return Err(bad("vote requires attendance"));
            }
            if !s.processed_ids.insert(vote_key) {
                return Err(bad("duplicate ballot"));
            }
            let b = s
                .ballots
                .get_mut(&(meeting_id.clone(), lot_id.clone()))
                .ok_or_else(|| bad("vote requires attendance"))?;
            if *yes && !b.attends {
                return Err(bad("yes vote without attendance"));
            }
            b.yes = *yes;
            Ok(())
        }
        W17K3aActionV17::CloseMeeting { meeting_id } => {
            let m = meeting(c, meeting_id)?;
            close_meeting(c, s, m, &n.at)
        }
        W17K3aActionV17::DeclareDefault { default_id } => {
            let d = c
                .defaults
                .iter()
                .find(|x| &x.default_id == default_id)
                .ok_or_else(|| bad("unknown default"))?;
            let claimant = c.opening_claims.iter().any(|claim| &claim.holder == actor);
            if (actor != &c.issuer && actor != &c.trustee && !claimant)
                || n.at < d.at
                || d.evidence.is_empty()
                || d.mandate.is_empty()
            {
                return Err(bad("invalid default declaration"));
            }
            s.defaulted.insert(default_id.clone());
            Ok(())
        }
        W17K3aActionV17::TrusteeEnforce { default_id } => {
            let d = c
                .defaults
                .iter()
                .find(|x| &x.default_id == default_id)
                .ok_or_else(|| bad("unknown default"))?;
            if actor != &c.trustee
                || !s.defaulted.contains(default_id)
                || d.mandate.is_empty()
                || s.enforced.contains(default_id)
            {
                return Err(bad("trustee enforcement mandate/default missing"));
            }
            let funding = c
                .external_enforcement_funding_fen
                .get(default_id)
                .cloned()
                .unwrap_or_else(z);
            s.trustee_escrow_fen = add(&s.trustee_escrow_fen, &funding)?;
            s.trustee_escrow_fen = add(&s.trustee_escrow_fen, &s.recovery_fen)?;
            s.residual_cash_fen = add(&s.residual_cash_fen, &funding)?;
            s.residual_cash_fen = add(&s.residual_cash_fen, &s.recovery_fen)?;
            s.recovery_fen = z();
            s.enforced.insert(default_id.clone());
            Ok(())
        }
        W17K3aActionV17::Pay { claim_id, fen } => {
            let cl = c
                .opening_claims
                .iter()
                .find(|x| &x.claim_id == claim_id)
                .ok_or_else(|| bad("unknown claim"))?;
            if !c
                .defaults
                .iter()
                .filter(|d| s.defaulted.contains(&d.default_id))
                .any(|d| d.claim_ids.is_empty() || d.claim_ids.iter().any(|id| id == claim_id))
            {
                return Err(bad("claim is outside the declared default mandate"));
            }
            if actor != &c.trustee || s.enforced.is_empty() || !positive(fen) {
                return Err(bad("payment must be positive"));
            }
            let old = s
                .holder_recoveries_fen
                .get(&cl.holder)
                .cloned()
                .unwrap_or_else(z);
            let remaining = cl.admitted_fen.minus(&old)?;
            if fen.checked_cmp(&remaining)? == Ordering::Greater
                || fen.checked_cmp(&s.trustee_escrow_fen)? == Ordering::Greater
            {
                return Err(bad("payment exceeds admitted claim or recovery"));
            }
            if matches!(cl.priority, W17K3aClaimPriorityV17::PariPassu) {
                for cost in c
                    .opening_claims
                    .iter()
                    .filter(|x| matches!(x.priority, W17K3aClaimPriorityV17::EnforcementCost))
                {
                    let paid = s
                        .holder_recoveries_fen
                        .get(&cost.holder)
                        .cloned()
                        .unwrap_or_else(z);
                    if paid.checked_cmp(&cost.admitted_fen)?.is_lt() {
                        return Err(bad("enforcement costs must be paid first"));
                    }
                }
            }
            s.trustee_escrow_fen = s.trustee_escrow_fen.minus(fen)?;
            s.residual_cash_fen = s.residual_cash_fen.minus(fen)?;
            if matches!(cl.priority, W17K3aClaimPriorityV17::EnforcementCost) {
                s.trustee_cost_fen = add(&s.trustee_cost_fen, fen)?;
            }
            s.holder_recoveries_fen
                .insert(cl.holder.clone(), add(&old, fen)?);
            Ok(())
        }
        W17K3aActionV17::OfferGuarantee { guarantee_id } => {
            let g = c
                .guarantees
                .iter()
                .find(|x| &x.guarantee_id == guarantee_id)
                .ok_or_else(|| bad("unknown guarantee"))?;
            if &g.guarantor != actor || g.effective_at < n.at {
                return Err(bad("invalid guarantee offer"));
            }
            Ok(())
        }
        W17K3aActionV17::AcceptGuarantee { guarantee_id } => {
            let g = c
                .guarantees
                .iter()
                .find(|x| &x.guarantee_id == guarantee_id)
                .ok_or_else(|| bad("unknown guarantee"))?;
            if actor != &c.trustee || g.effective_at > n.at {
                return Err(bad("invalid guarantee acceptance"));
            }
            let passed = c.meetings.iter().any(|m| {
                m.effective_at <= n.at
                    && m.resolution == W17K3aResolutionKindV17::GuaranteeSubstitution
                    && s.resolutions.get(&m.meeting_id).is_some_and(|r| r.binding)
            });
            if !passed {
                return Err(bad("guarantee substitution lacks binding resolution"));
            }
            let required = c
                .terms
                .iter()
                .try_fold(z(), |a, t| add(&a, &outstanding_claim(c, s, &t.series_id)?))?;
            if g.cap_fen.checked_cmp(&required)?.is_lt()
                || g.security_fen.checked_cmp(&required)?.is_lt()
            {
                return Err(bad("guarantee cap/security is below outstanding claim"));
            }
            s.active_guarantees.insert(guarantee_id.clone());
            Ok(())
        }
        W17K3aActionV17::ElectConversion { series_id, units } => {
            if *units == 0 {
                return Err(bad("zero conversion"));
            }
            let t = term(c, series_id)?;
            if n.at < t.conversion_from || n.at > t.conversion_through {
                return Err(bad("conversion outside inclusive window"));
            }
            let available = available_lot_units(s, actor, series_id);
            if available < *units {
                return Err(bad("conversion exceeds live bonds"));
            }
            let principal = mul(&t.principal_per_unit_fen, &q(u128::from(*units)))?;
            let whole = mul(
                &principal,
                &ExactRatio::new(
                    t.conversion_price_fen.denominator,
                    t.conversion_price_fen.numerator,
                )?,
            )?
            .floor()?;
            let whole_u = u64::try_from(whole).map_err(|_| bad("share overflow"))?;
            let tail = principal.minus(&mul(&q(whole), &t.conversion_price_fen)?)?;
            let mut left = *units;
            for l in &mut s.bond_lots {
                if &l.holder == actor && &l.series_id == series_id && left > 0 {
                    let take = left.min(l.units);
                    l.units -= take;
                    left -= take;
                }
            }
            let key = (series_id.clone(), actor.clone());
            s.conversion_claims.insert(
                key.clone(),
                add(s.conversion_claims.get(&key).unwrap_or(&z()), &principal)?,
            );
            let old = s
                .conversion_cash_tails_fen
                .get(&key)
                .cloned()
                .unwrap_or_else(z);
            s.conversion_cash_tails_fen
                .insert(key.clone(), add(&old, &tail)?);
            let date = c.calendar.advance_business_days(n.at.date, 1)?;
            let pk = s
                .pending_share_entitlements
                .get(&key)
                .map(|(_, x)| *x)
                .unwrap_or(0);
            s.pending_share_entitlements.insert(
                key,
                (
                    InstitutionalInstant {
                        date,
                        phase: 0,
                        sequence: 0,
                    },
                    pk.checked_add(whole_u)
                        .ok_or_else(|| bad("share overflow"))?,
                ),
            );
            Ok(())
        }
        W17K3aActionV17::ElectPut { series_id, units } => {
            if *units == 0 {
                return Err(bad("zero put"));
            }
            let t = term(c, series_id)?;
            if n.at < t.put_from
                || n.at > t.put_through
                || s.conversion_claims
                    .keys()
                    .any(|(sid, a)| sid == series_id && a == actor)
            {
                return Err(bad(
                    "put outside window or conversion claim already elected",
                ));
            }
            if available_lot_units(s, actor, series_id) < *units {
                return Err(bad("put exceeds live bonds"));
            }
            let mut left = *units;
            for l in &mut s.bond_lots {
                if &l.holder == actor && &l.series_id == series_id && left > 0 {
                    let take = left.min(l.units);
                    l.units -= take;
                    left -= take;
                }
            }
            let key = (series_id.clone(), actor.clone());
            let amount = mul(&t.principal_per_unit_fen, &q(u128::from(*units)))?;
            s.put_claims.insert(
                key,
                add(
                    s.put_claims
                        .get(&(series_id.clone(), actor.clone()))
                        .unwrap_or(&z()),
                    &amount,
                )?,
            );
            Ok(())
        }
    }
}

pub fn validate_w17_k3a_state_v17(
    c: &W17K3aConfigV17,
    s: &W17K3aStateV17,
) -> Result<(), CbPricingError> {
    validate_w17_k3a_config_v17(c)?;
    if !unique(s.bond_lots.iter().map(|x| x.lot_id.clone())) {
        return Err(bad("duplicate live lot IDs"));
    }
    for x in s
        .cash_fen
        .values()
        .chain(std::iter::once(&s.trustee_escrow_fen))
        .chain(std::iter::once(&s.recovery_fen))
        .chain(std::iter::once(&s.residual_cash_fen))
    {
        if !valid_ratio(x) {
            return Err(bad("invalid state cash ratio"));
        }
    }
    if s.residual_cash_fen
        .checked_cmp(&s.trustee_escrow_fen)?
        .is_ne()
    {
        return Err(bad("trustee escrow/residual cash mismatch"));
    }
    for (holder, paid) in &s.holder_recoveries_fen {
        let admitted = c
            .opening_claims
            .iter()
            .filter(|claim| &claim.holder == holder)
            .try_fold(z(), |a, claim| add(&a, &claim.admitted_fen))?;
        if paid.checked_cmp(&admitted)?.is_gt() {
            return Err(bad("holder recovery exceeds admitted claims"));
        }
    }
    for (mid, lots) in &s.frozen_record_lots {
        let m = meeting(c, mid)?;
        if lots.keys().any(|id| lot(c, id).is_err())
            || m.record_at > s.last_at.clone().unwrap_or(m.record_at.clone())
        {
            return Err(bad("invalid frozen record snapshot"));
        }
    }
    if s.enforced.iter().any(|id| !s.defaulted.contains(id))
        || s.defaulted
            .iter()
            .any(|id| !c.defaults.iter().any(|d| &d.default_id == id))
        || s.enforced
            .iter()
            .any(|id| !c.defaults.iter().any(|d| &d.default_id == id))
        || s.active_guarantees
            .iter()
            .any(|id| !c.guarantees.iter().any(|g| &g.guarantee_id == id))
    {
        return Err(bad("invalid default/enforcement/guarantee state"));
    }
    for ((mid, id), b) in &s.ballots {
        if &b.meeting_id != mid || &b.lot_id != id {
            return Err(bad("ballot key mismatch"));
        }
        if is_recused(lot(c, id)?) {
            return Err(bad("recused lot has ballot"));
        }
        if b.yes && !b.attends {
            return Err(bad("yes ballot does not attend"));
        }
        if !s
            .frozen_record_lots
            .get(mid)
            .is_some_and(|record| record.contains_key(id))
        {
            return Err(bad("ballot is not for a record-date lot"));
        }
    }
    for t in &c.terms {
        let issued = c
            .lots
            .iter()
            .filter(|l| l.series_id == t.series_id)
            .try_fold(0u128, |a, l| {
                a.checked_add(u128::from(l.units))
                    .ok_or_else(|| bad("bond quantity overflow"))
            })?;
        let live = s
            .bond_lots
            .iter()
            .filter(|l| l.series_id == t.series_id)
            .try_fold(0u128, |a, l| {
                a.checked_add(u128::from(l.units))
                    .ok_or_else(|| bad("bond quantity overflow"))
            })?;
        let converted = s
            .conversion_claims
            .iter()
            .filter(|((series, _), _)| series == &t.series_id)
            .try_fold(0u128, |a, (_, principal)| {
                a.checked_add(div(principal, &t.principal_per_unit_fen)?.whole()? as u128)
                    .ok_or_else(|| bad("bond quantity overflow"))
            })?;
        let puts = s
            .put_claims
            .iter()
            .filter(|((series, _), _)| series == &t.series_id)
            .try_fold(0u128, |a, (_, principal)| {
                a.checked_add(div(principal, &t.principal_per_unit_fen)?.whole()? as u128)
                    .ok_or_else(|| bad("bond quantity overflow"))
            })?;
        if issued
            != live
                .checked_add(converted)
                .and_then(|x| x.checked_add(puts))
                .ok_or_else(|| bad("bond quantity overflow"))?
        {
            return Err(bad("bond conservation mismatch"));
        }
    }
    let mut keys = BTreeSet::new();
    keys.extend(c.opening_shares.keys().cloned());
    keys.extend(s.registered_shares.keys().cloned());
    keys.extend(s.pending_share_entitlements.keys().cloned());
    keys.extend(s.conversion_claims.keys().cloned());
    for (series, actor) in keys {
        let opening = *c
            .opening_shares
            .get(&(series.clone(), actor.clone()))
            .unwrap_or(&0);
        let converted =
            if let Some(principal) = s.conversion_claims.get(&(series.clone(), actor.clone())) {
                div(principal, &term(c, &series)?.conversion_price_fen)?.floor()?
            } else {
                0
            };
        let registered = u128::from(
            *s.registered_shares
                .get(&(series.clone(), actor.clone()))
                .unwrap_or(&0),
        );
        let pending = u128::from(
            s.pending_share_entitlements
                .get(&(series.clone(), actor.clone()))
                .map(|(_, x)| *x)
                .unwrap_or(0),
        );
        let lhs = u128::from(opening)
            .checked_add(converted)
            .ok_or_else(|| bad("share conservation overflow"))?;
        let rhs = registered
            .checked_add(pending)
            .ok_or_else(|| bad("share conservation overflow"))?;
        if lhs != rhs {
            return Err(bad("share entitlement conservation mismatch"));
        }
        if let Some(tail) = s
            .conversion_cash_tails_fen
            .get(&(series.clone(), actor.clone()))
        {
            let principal = s
                .conversion_claims
                .get(&(series.clone(), actor.clone()))
                .cloned()
                .unwrap_or_else(z);
            let whole = div(&principal, &term(c, &series)?.conversion_price_fen)?.floor()?;
            let expected =
                principal.minus(&mul(&q(whole), &term(c, &series)?.conversion_price_fen)?)?;
            if tail.checked_cmp(&expected)?.is_ne() {
                return Err(bad("conversion cash tail conservation mismatch"));
            }
        }
    }
    Ok(())
}

pub fn advance_w17_k3a_v17(
    c: &W17K3aConfigV17,
    input: &W17K3aStateV17,
    n: &W17K3aNodeV17,
    choices: &[W17K3aChoiceV17],
) -> Result<W17K3aTransitionV17, CbPricingError> {
    validate_w17_k3a_config_v17(c)?;
    validate_w17_k3a_state_v17(c, input)?;
    if !c.calendar.is_business_day(n.at.date)? {
        return Err(bad("node instant is not an exchange session"));
    }
    if n.index == usize::MAX || input.last_at.as_ref().is_some_and(|x| *x > n.at) {
        return Err(bad("node clock moved backwards"));
    }
    let mut mandatory = Vec::new();
    mandatory.extend(c.meetings.iter().flat_map(|m| {
        [
            &m.notice_at,
            &m.record_at,
            &m.vote_open_at,
            &m.vote_close_at,
            &m.effective_at,
        ]
    }));
    mandatory.extend(c.terms.iter().map(|t| &t.settlement_at));
    if mandatory
        .iter()
        .any(|at| **at < n.at && input.last_at.as_ref().is_none_or(|last| last < *at))
    {
        return Err(bad("skipped mandatory event clock"));
    }
    let mut s = input.clone();
    process_pending(c, &mut s, &n.at)?;
    freeze_records(c, &mut s, &n.at)?;
    if choices.len() > c.max_actions_per_stage {
        return Err(CbPricingError::ResourceLimit(
            "bondholder-meeting stage action bound".into(),
        ));
    }
    let mut seen = BTreeSet::new();
    for ch in choices {
        if !seen.insert(ch.stage) {
            return Err(bad("duplicate stage choice"));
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
    s.last_at = Some(n.at.clone());
    s.history.push(HistoryStepV11::Arrive { node: n.index });
    validate_w17_k3a_state_v17(c, &s)?;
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
        let (_, act) = st
            .actions
            .get(a)
            .cloned()
            .ok_or_else(|| bad("unknown action"))?;
        let mut s = state.clone();
        apply_action(self.c, &mut s, node, &st.actor, &act).map_err(|error| match error {
            CbPricingError::InvalidInput(message) => {
                CbPricingError::InvalidInput(format!("infeasible institutional action: {message}"))
            }
            other => other,
        })?;
        Ok(s)
    }
}
impl V11Game for W17K3aGame<'_> {
    type State = W17K3aStateV17;
    fn initial(&self) -> Self::State {
        self.initial.clone()
    }
    fn len(&self) -> usize {
        self.nodes.len()
    }
    fn at(&self, n: usize) -> &InstitutionalInstant {
        &self.nodes[n].at
    }
    fn edges(&self, n: usize) -> &[ExactEdgeV11] {
        &self.nodes[n].successors
    }
    fn stages(&self, n: usize) -> usize {
        self.nodes[n].stages.len()
    }
    fn menu(&self, n: usize, k: usize) -> (&ActorIdV11, Vec<&str>) {
        let st = &self.nodes[n].stages[k];
        (
            &st.actor,
            st.actions.iter().map(|(id, _)| id.as_str()).collect(),
        )
    }
    fn enter(&self, state: &Self::State, n: usize) -> Result<Self::State, CbPricingError> {
        if n >= self.nodes.len() {
            return Err(bad("unknown node"));
        }
        if !self.c.calendar.is_business_day(self.nodes[n].at.date)? {
            return Err(bad("node instant is not an exchange session"));
        }
        let mut s = state.clone();
        if s.last_at
            .as_ref()
            .is_some_and(|last| *last > self.nodes[n].at)
        {
            return Err(bad("game node clock moved backwards"));
        }
        process_pending(self.c, &mut s, &self.nodes[n].at)?;
        freeze_records(self.c, &mut s, &self.nodes[n].at)?;
        s.last_at = Some(self.nodes[n].at.clone());
        Ok(s)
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
        validate_w17_k3a_state_v17(self.c, state)?;
        Ok(state.clone())
    }
    fn terminal(&self, state: &Self::State, n: usize) -> Result<V11Values, CbPricingError> {
        let node = self.node(n)?;
        if !node.terminal {
            return Err(bad("nonterminal node"));
        }
        let mut out = BTreeMap::new();
        for actor in &self.actors {
            let r = node
                .terminal_cash_fen
                .get(actor)
                .or_else(|| state.cash_fen.get(actor))
                .cloned()
                .unwrap_or_else(z);
            out.insert(actor.clone(), exact_from_ratio(&r)?);
        }
        Ok(out)
    }
    fn actors(&self) -> Vec<ActorIdV11> {
        self.actors.clone()
    }
    fn validate_node(&self, n: usize) -> Result<(), CbPricingError> {
        let node = self.node(n)?;
        if node.index != n {
            return Err(bad("node index mismatch"));
        }
        Ok(())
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
    for n in nodes {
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
    validate_w17_k3a_config_v17(c)?;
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
    validate_w17_k3a_config_v17(c)?;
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
