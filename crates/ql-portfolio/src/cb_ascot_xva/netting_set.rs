use super::*;

#[derive(Clone, Debug, PartialEq)]
pub enum ConvertibleExposurePayoff {
    CbLinkedClaim,
    Ascot {
        strike_convention: AscotStrikeConvention,
        recall_penalty_bps: f64,
    },
}

#[derive(Clone, Debug)]
pub struct ConvertibleNettingSetTradeSpec<'a> {
    pub trade_id: &'a str,
    pub issuer_id: &'a str,
    pub equity_id: &'a str,
    pub signed_face_notional: f64,
    pub prepared: &'a PreparedHybridCbModel,
    pub surface: &'a HybridCbChebyshevSurface,
    pub payoff: ConvertibleExposurePayoff,
}

#[derive(Clone, Debug)]
pub struct ConvertibleNettingSetCsaConfig<'a> {
    pub netting_set_id: &'a str,
    pub counterparty_id: &'a str,
    pub own_entity_id: &'a str,
    pub currency: &'a ccb::Currency,
    pub vm_enabled: bool,
    pub threshold_receive: f64,
    pub threshold_post: f64,
    pub mta_receive: f64,
    pub mta_post: f64,
    pub coverage_receive: f64,
    pub coverage_post: f64,
    pub margin_period_of_risk_steps: usize,
    /// Signed cash: positive received, negative posted; remunerated at domestic overnight.
    /// With VM disabled this balance is retained through the configured close-out horizon.
    pub opening_vm_received: f64,
    pub initial_margin_received: f64,
    pub initial_margin_posted: f64,
    pub received_vm_reusable: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleNettingFactorConfig {
    pub rate_loadings: Vec<f64>,
    pub equity_loadings: std::collections::BTreeMap<String, Vec<f64>>,
    pub issuer_loadings: std::collections::BTreeMap<String, Vec<f64>>,
    pub counterparty_loadings: Vec<f64>,
    pub counterparty_base_hazard: f64,
    pub counterparty_mean_reversion: f64,
    pub counterparty_log_volatility: f64,
    pub counterparty_recovery: f64,
    pub own_hazard_rate: f64,
    pub own_recovery: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvertibleNettingMarkMode {
    SurfaceOnly,
    DirectConditionalAmc,
    SurfaceWithConditionalFallback,
}

#[derive(Clone, Debug)]
pub struct ConvertibleNettingSetXvaConfig<'a> {
    pub csa: ConvertibleNettingSetCsaConfig<'a>,
    pub factors: &'a ConvertibleNettingFactorConfig,
    /// Includes zero and all reporting/forward-MPOR dates. ASCOT schedules use these indices.
    pub horizon_times: &'a [f64],
    pub exposure_horizon_count: usize,
    pub training_paths: usize,
    pub evaluation_paths: usize,
    pub seed: u64,
    pub mark_mode: ConvertibleNettingMarkMode,
    pub conditional_lsmc: ccb::LsmcConfig,
    pub domain_policy: HybridAscotDomainPolicy,
    pub funding_borrow_spread: f64,
    pub funding_lend_spread: f64,
    pub im_funding_spread: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct NettingTradeCvaContribution {
    pub trade_id: String,
    pub signed_face_notional: f64,
    pub euler_cva: Option<f64>,
    pub marginal_cva_per_face: f64,
    pub removal_cva: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleNettingSetXvaReport {
    pub as_of: ccb::Date,
    pub currency: ccb::Currency,
    pub netting_set_id: String,
    pub counterparty_id: String,
    pub own_entity_id: String,
    pub net_face_notional: f64,
    pub gross_face_notional: f64,
    pub horizon_times: Vec<f64>,
    pub expected_exposure: Vec<f64>,
    pub expected_negative_exposure: Vec<f64>,
    pub pfe_95: Vec<f64>,
    pub cva: f64,
    pub dva: f64,
    pub fca: f64,
    pub fba: f64,
    pub im_funding_cost: f64,
    /// FCA - FBA + posted-IM funding. Received segregated IM is never reusable.
    pub fva: f64,
    pub standalone_cva: f64,
    pub uncollateralized_netting_cva: f64,
    pub cva_netting_benefit_ratio: Option<f64>,
    pub uncollateralized_netting_ratio: Option<f64>,
    pub trade_cva_contributions: Vec<NettingTradeCvaContribution>,
    /// Evaluation work only; preparation/training is outside these counters.
    pub surface_queries: usize,
    pub conditional_amc_calls: usize,
    pub out_of_domain_count: usize,
    pub cva_standard_error: Option<f64>,
}

/// Cash-component derivative per unit of the labelled risk factor (or signed face).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ConvertibleTradeXvaGreeks {
    pub cva: f64,
    pub dva: f64,
    pub fca: f64,
    pub fba: f64,
    pub im_funding_cost: f64,
    pub fva: f64,
}
pub type NettingXvaComponents = ConvertibleTradeXvaGreeks;
impl ConvertibleTradeXvaGreeks {
    pub fn components(self) -> [f64; 6] {
        [
            self.cva,
            self.dva,
            self.fca,
            self.fba,
            self.im_funding_cost,
            self.fva,
        ]
    }
    pub(super) fn from_components(x: [f64; 6]) -> Self {
        Self {
            cva: x[0],
            dva: x[1],
            fca: x[2],
            fba: x[3],
            im_funding_cost: x[4],
            fva: x[5],
        }
    }
    pub(super) fn combine(self, rhs: Self, f: impl Fn(f64, f64) -> f64) -> Self {
        let a = self.components();
        let b = rhs.components();
        Self::from_components(std::array::from_fn(|i| f(a[i], b[i])))
    }
    pub fn scaled(self, scale: f64) -> Self {
        Self::from_components(self.components().map(|x| x * scale))
    }
    pub(super) fn finite(self) -> bool {
        self.components().iter().all(|x| x.is_finite())
    }
    pub(super) fn valid_identity(self) -> bool {
        self.finite() && netting_identity(self.fva, &[self.fca, -self.fba, self.im_funding_cost])
    }
    pub(super) fn finish(&mut self) {
        self.fva = self.fca - self.fba + self.im_funding_cost;
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NettingXvaRiskFactor {
    LogSpot { equity_id: String },
    EquityFlatVolatility { equity_id: String },
    DomesticParallelZeroRate,
    IssuerParallelHazard { issuer_id: String },
    CounterpartyBaseHazard,
    OwnHazardRate,
    BorrowFundingSpread,
    LendFundingSpread,
    ImFundingSpread,
    CapitalCostRate,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NettingXvaRiskScope {
    ConditionalUnitClaims,
    FrozenSurfacePathLaw,
    RecalibratedModel,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NettingXvaDerivativeStatus {
    Smooth,
    BranchLocalMta,
    AtKink,
    OneSided,
    Unavailable,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NettingXvaExerciseSemantics {
    FrozenActions,
}
#[derive(Clone, Debug)]
pub struct NettingXvaRiskConfig {
    pub factors: Vec<NettingXvaRiskFactor>,
    pub scope: NettingXvaRiskScope,
    pub include_trade_marginals: bool,
    pub include_removals: bool,
}
#[derive(Clone, Debug, PartialEq)]
pub struct NettingXvaSensitivity {
    pub factor: NettingXvaRiskFactor,
    pub derivative: Option<NettingXvaComponents>,
    /// Conditional on the prepared fit; whole-component antithetic-cluster SEs.
    pub standard_error: Option<NettingXvaComponents>,
    pub status: NettingXvaDerivativeStatus,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleTradeXvaAllocation {
    pub trade_id: String,
    pub signed_face_notional: f64,
    pub marginal_per_face: ConvertibleTradeXvaGreeks,
    pub euler: Option<NettingXvaComponents>,
    pub removal: Option<NettingXvaComponents>,
    pub status: NettingXvaDerivativeStatus,
}
pub type NettingTradeXvaAllocation = ConvertibleTradeXvaAllocation;
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NettingXvaRiskWork {
    pub value_gradient_queries: usize,
    pub direct_fallback_calls: usize,
    pub ledger_sweeps: usize,
    pub bumped_full_evaluations: usize,
    pub out_of_domain_queries: usize,
}
/// Typed financial binding, independent of display labels and aggregate notionals.
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleNettingTradeBinding {
    pub trade_id: String,
    pub issuer_id: String,
    pub equity_id: String,
    pub signed_face_notional: f64,
    pub contract: ccb::ResolvedConvertibleBond,
    pub market: ccb::ConvertibleMarketSnapshot,
    pub model: ccb::HwHazardCbModel,
    pub payoff: ConvertibleExposurePayoff,
}
impl ConvertibleNettingSetTradeSpec<'_> {
    /// Net and gross signed-face book totals, before scaling any unit claims.
    pub fn face_totals(trades: &[Self]) -> Result<(f64, f64), AscotXvaError> {
        let (net, gross) = crate::convertible::face_totals(trades.iter().map(|t| t.signed_face_notional));
        if !net.is_finite() || !gross.is_finite() {
            return Err(netting_input("net/gross face notional overflow"));
        }
        Ok((net, gross))
    }

    pub(super) fn binding(&self, signed_face_notional: f64) -> ConvertibleNettingTradeBinding {
        ConvertibleNettingTradeBinding {
            trade_id: self.trade_id.into(),
            issuer_id: self.issuer_id.into(),
            equity_id: self.equity_id.into(),
            signed_face_notional,
            contract: self.prepared.contract().clone(),
            market: self.prepared.market().clone(),
            model: *self.prepared.model(),
            payoff: self.payoff.clone(),
        }
    }
}

impl From<&ConvertibleNettingSetTradeSpec<'_>> for ConvertibleNettingTradeBinding {
    fn from(t: &ConvertibleNettingSetTradeSpec<'_>) -> Self {
        t.binding(t.signed_face_notional)
    }
}

impl ConvertibleNettingTradeBinding {
    pub(super) fn matches_trade(&self, t: &ConvertibleNettingSetTradeSpec<'_>) -> bool {
        self.trade_id == t.trade_id
            && self.issuer_id == t.issuer_id
            && self.equity_id == t.equity_id
            && self.signed_face_notional.to_bits() == t.signed_face_notional.to_bits()
            && &self.contract == t.prepared.contract()
            && &self.market == t.prepared.market()
            && &self.model == t.prepared.model()
            && self.payoff == t.payoff
    }

    pub(super) fn same_claim(&self, other: &Self) -> bool {
        self.issuer_id == other.issuer_id
            && self.equity_id == other.equity_id
            && self.contract == other.contract
            && self.market == other.market
            && self.model == other.model
            && self.payoff == other.payoff
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleNettingSetXvaRiskReport {
    pub base: ConvertibleNettingSetXvaReport,
    pub scope: NettingXvaRiskScope,
    pub exercise_semantics: NettingXvaExerciseSemantics,
    pub sensitivities: Vec<NettingXvaSensitivity>,
    pub allocations: Vec<ConvertibleTradeXvaAllocation>,
    pub euler_residual: Option<NettingXvaComponents>,
    pub clean_value: f64,
    pub bilateral_xva: f64,
    pub total_xva: f64,
    pub all_in_value: f64,
    pub work: NettingXvaRiskWork,
    pub trade_bindings: Vec<ConvertibleNettingTradeBinding>,
}

impl ConvertibleNettingSetXvaReport {
    pub fn components(&self) -> NettingXvaComponents {
        NettingXvaComponents {
            cva: self.cva,
            dva: self.dva,
            fca: self.fca,
            fba: self.fba,
            im_funding_cost: self.im_funding_cost,
            fva: self.fva,
        }
    }
    pub fn total_xva(&self) -> f64 {
        self.cva - self.dva + self.fva
    }
    /// Checked at producer and desk boundaries, including derived totals and aligned profiles.
    pub fn validate(&self) -> Result<(), AscotXvaError> {
        let n = self.horizon_times.len();
        if n == 0
            || self.horizon_times[0] != 0.0
            || self
                .horizon_times
                .iter()
                .any(|t| !t.is_finite() || *t < 0.0)
            || self.horizon_times.windows(2).any(|w| w[0] >= w[1])
            || !valid_nonnegative_profiles(
                &[
                    &self.expected_exposure,
                    &self.expected_negative_exposure,
                    &self.pfe_95,
                ],
                n,
            )
            || [
                &self.netting_set_id,
                &self.counterparty_id,
                &self.own_entity_id,
            ]
            .iter()
            .any(|s| s.trim().is_empty())
            || self.counterparty_id == self.own_entity_id
            || !self.components().finite()
            || !self.total_xva().is_finite()
            || !(self.cva - self.dva).is_finite()
            || !self.components().valid_identity()
            || !self.net_face_notional.is_finite()
            || !nonnegative(self.gross_face_notional)
            || self.gross_face_notional < self.net_face_notional.abs()
            || [
                self.cva,
                self.dva,
                self.fca,
                self.fba,
                self.im_funding_cost,
                self.standalone_cva,
                self.uncollateralized_netting_cva,
            ]
            .iter()
            .any(|x| !nonnegative(*x))
            || [
                self.cva_netting_benefit_ratio,
                self.uncollateralized_netting_ratio,
                self.cva_standard_error,
            ]
            .into_iter()
            .flatten()
            .any(|x| !x.is_finite())
            || self.cva_standard_error.is_some_and(|x| x < 0.0)
        {
            return Err(AscotXvaError::Numerical(
                "invalid netting report totals/profiles",
            ));
        }
        let mut ids = std::collections::BTreeSet::new();
        for t in &self.trade_cva_contributions {
            if t.trade_id.trim().is_empty()
                || !ids.insert(&t.trade_id)
                || [
                    t.signed_face_notional,
                    t.marginal_cva_per_face,
                    t.removal_cva,
                ]
                .iter()
                .any(|x| !x.is_finite())
                || t.euler_cva.is_some_and(|x| !x.is_finite())
            {
                return Err(AscotXvaError::Numerical("invalid trade XVA contribution"));
            }
        }
        if !self.trade_cva_contributions.is_empty()
            && !notionals_match(
                self.trade_cva_contributions
                    .iter()
                    .map(|t| t.signed_face_notional),
                self.net_face_notional,
                self.gross_face_notional,
            )
        {
            return Err(netting_input("contribution/book notional mismatch"));
        }
        Ok(())
    }
}

impl ConvertibleNettingSetXvaRiskReport {
    pub fn validate(&self) -> Result<(), AscotXvaError> {
        self.base.validate()?;
        if [
            self.clean_value,
            self.bilateral_xva,
            self.total_xva,
            self.all_in_value,
        ]
        .iter()
        .any(|x| !x.is_finite())
            || !netting_near(self.bilateral_xva, self.base.cva - self.base.dva)
            || !netting_near(self.total_xva, self.base.total_xva())
            || !netting_near(self.all_in_value, self.clean_value - self.total_xva)
            || self.euler_residual.is_some_and(|x| !x.finite())
        {
            return Err(AscotXvaError::Numerical("invalid derived XVA risk totals"));
        }
        if self.trade_bindings.is_empty()
            || (!self.base.trade_cva_contributions.is_empty()
                && self.trade_bindings.len() != self.base.trade_cva_contributions.len())
            || (!self.allocations.is_empty() && self.allocations.len() != self.trade_bindings.len())
        {
            return Err(netting_input("risk trade identity lengths differ"));
        }
        let mut ids = std::collections::BTreeSet::new();
        for (i, t) in self.trade_bindings.iter().enumerate() {
            if t.trade_id.trim().is_empty()
                || !ids.insert(&t.trade_id)
                || !t.signed_face_notional.is_finite()
                || self.base.trade_cva_contributions.get(i).is_some_and(|c| {
                    t.trade_id != c.trade_id || t.signed_face_notional != c.signed_face_notional
                })
                || t.contract.valuation_date != self.base.as_of
                || t.market.valuation_date != self.base.as_of
                || t.market.currency != self.base.currency
                || t.contract.spec.spec.currency != self.base.currency
            {
                return Err(netting_input("risk trade financial binding mismatch"));
            }
            if let Some(a) = self.allocations.get(i) {
                if a.trade_id != t.trade_id
                    || a.signed_face_notional != t.signed_face_notional
                    || !a.marginal_per_face.valid_identity()
                    || a.status == NettingXvaDerivativeStatus::Unavailable
                    || a.euler.is_some_and(|x| !x.valid_identity())
                    || a.removal.is_some_and(|x| !x.valid_identity())
                {
                    return Err(netting_input("invalid risk allocation"));
                }
                if let Some(euler) = a.euler
                    && !valid_euler_scaling(
                        euler.components(),
                        a.marginal_per_face
                            .scaled(a.signed_face_notional)
                            .components(),
                    )
                {
                    return Err(netting_input(
                        "Euler differs from signed face times marginal",
                    ));
                }
                if let Some(c) = self.base.trade_cva_contributions.get(i)
                    && (match (c.euler_cva, a.euler) {
                        (Some(x), Some(y)) => !netting_identity(x, &[y.cva]),
                        (None, None) => false,
                        _ => true,
                    } || !netting_identity(c.marginal_cva_per_face, &[a.marginal_per_face.cva])
                        || a.removal
                            .is_none_or(|x| !netting_identity(c.removal_cva, &[x.cva])))
                {
                    return Err(netting_input("duplicated CVA contributions differ"));
                }
            }
        }
        let euler_available =
            !self.allocations.is_empty() && self.allocations.iter().all(|a| a.euler.is_some());
        if self.allocations.iter().any(|a| a.removal.is_some())
            != (!self.allocations.is_empty()
                && self.allocations.iter().all(|a| a.removal.is_some()))
            || self.euler_residual.is_some() != euler_available
            || self.allocations.iter().any(|a| a.euler.is_some()) != euler_available
            || (!self.base.trade_cva_contributions.is_empty() && self.allocations.is_empty())
        {
            return Err(netting_input("inconsistent optional allocation channels"));
        }
        if let Some(residual) = self.euler_residual
            && !residual.components().into_iter()
                .zip(euler_residual(&self.allocations, self.base.components()).components())
                .all(|(a,b)| netting_near(a,b))
        {
            return Err(netting_input(
                "Euler residual differs from contributions minus base",
            ));
        }
        if !notionals_match(
            self.trade_bindings.iter().map(|t| t.signed_face_notional),
            self.base.net_face_notional,
            self.base.gross_face_notional,
        ) {
            return Err(netting_input("risk binding/book notionals differ"));
        }
        for (i, s) in self.sensitivities.iter().enumerate() {
            if self.sensitivities[..i].iter().any(|x| x.factor == s.factor)
                || (self.scope == NettingXvaRiskScope::RecalibratedModel && s.derivative.is_some())
                || (self.scope == NettingXvaRiskScope::ConditionalUnitClaims
                    && s.derivative.is_some()
                    && matches!(
                        s.factor,
                        NettingXvaRiskFactor::LogSpot { .. }
                            | NettingXvaRiskFactor::DomesticParallelZeroRate
                            | NettingXvaRiskFactor::IssuerParallelHazard { .. }
                    ))
                || s.derivative.is_some_and(|x| !x.valid_identity())
                || s.standard_error
                    .is_some_and(|x| !x.finite() || x.components().iter().any(|v| *v < 0.0))
                || (s.status == NettingXvaDerivativeStatus::Unavailable) != s.derivative.is_none()
                || (s.derivative.is_none() && s.standard_error.is_some())
            {
                return Err(netting_input("invalid risk sensitivity/status"));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum NettingAction {
    Live,
    Conversion,
    Recall,
    Settled,
}

#[derive(Clone, Debug)]
pub(super) struct NettingUnitNode {
    pub(super) discount: f64,
    pub(super) value: f64,
    pub(super) paid_pv: f64,
    pub(super) intrinsic: f64,
    pub(super) basis: AscotBasis,
    pub(super) action: NettingAction,
    pub(super) payments: Vec<NettingPayment>,
}

#[derive(Clone, Debug)]
pub(super) struct NettingPayment {
    pub(super) sim: usize,
    pub(super) amount: f64,
    pub(super) exercise: bool,
    pub(super) terminal: bool,
}

pub(super) struct NettingTradeView<'p, 'a> {
    pub(super) trade: &'p ConvertibleNettingSetTradeSpec<'a>,
    pub(super) contexts: &'p [Option<ccb::ResolvedConvertibleBond>],
    pub(super) equity: usize,
    pub(super) issuer: usize,
    pub(super) seed_index: usize,
    pub(super) policy_identified: Option<&'p [[bool; 3]]>,
    pub(super) risk_patch_id: &'p str,
}

#[derive(Clone, Debug, Default)]
pub(super) struct NettingQueries {
    pub(super) surface: usize,
    pub(super) conditional: usize,
    pub(super) outside: usize,
}

/// Shared outer states/defaults and frozen exercise policy. Re-evaluation changes only
/// the conditional mark evaluator; pure-notional risks replay the CSA on cached unit claims.
/// Captured surfaces restrict support to deterministic legal state and immediate settlement.
#[derive(Clone, Debug)]
pub struct PreparedConvertibleNettingSetXva<'a> {
    pub(super) trades: Vec<ConvertibleNettingSetTradeSpec<'a>>,
    pub(super) config: ConvertibleNettingSetXvaConfig<'a>,
    pub(super) times: Vec<f64>,
    pub(super) mark_indices: Vec<usize>,
    pub(super) report_indices: Vec<usize>,
    pub(super) equity_indices: Vec<usize>,
    pub(super) issuer_indices: Vec<usize>,
    pub(super) trade_seed_indices: Vec<usize>,
    pub(super) contexts: Vec<Vec<Option<ccb::ResolvedConvertibleBond>>>,
    pub(super) paths: Vec<Vec<ccb::hybrid_amc::HybridCbJointPoint>>,
    pub(super) sampler: ccb::hybrid_amc::HybridCbJointSampler<'a>,
    pub(super) training_outer: Vec<Vec<ccb::hybrid_amc::HybridCbJointPoint>>,
    pub(super) cp_path_tangents: Vec<Vec<f64>>,
    pub(super) policy: Vec<Vec<AscotBasis>>,
    pub(super) policy_identified: Vec<Vec<[bool; 3]>>,
    pub(super) actions: Vec<Vec<Vec<NettingAction>>>,
    pub(super) credit_history: Option<CreditThresholdHistory>,
}

pub(super) fn netting_identity(value: f64, terms: &[f64]) -> bool {
    let sum: f64 = terms.iter().sum();
    let gross: f64 = terms.iter().map(|x| x.abs()).sum();
    value.is_finite()
        && sum.is_finite()
        && gross.is_finite()
        && (value - sum).abs() <= 1e-12 * gross.max(value.abs()).max(1.0)
}

pub(super) fn netting_near(a: f64, b: f64) -> bool {
    a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-12 * a.abs().max(b.abs()).max(1.0)
}

pub(super) fn valid_nonnegative_profiles(profiles: &[&[f64]], n: usize) -> bool {
    profiles
        .iter()
        .all(|xs| xs.len() == n && xs.iter().all(|x| nonnegative(*x)))
}

pub(super) fn valid_profile_changes(pairs: &[(&[f64], &[f64])]) -> bool {
    pairs.iter().all(|(d, b)| {
        d.len() == b.len()
            && d.iter()
                .zip(*b)
                .all(|(d, b)| d.is_finite() && (*d + *b).is_finite() && *d + *b >= -1e-10)
    })
}

pub(super) fn valid_euler_scaling<const N: usize>(
    euler: [f64; N],
    scaled_marginal: [f64; N],
) -> bool {
    euler
        .into_iter()
        .zip(scaled_marginal)
        .all(|(x, y)| netting_identity(x, &[y]))
}

pub(super) fn notionals_match(
    faces: impl Iterator<Item = f64> + Clone,
    expected_net: f64,
    expected_gross: f64,
) -> bool {
    let (net, gross) = crate::convertible::face_totals(faces);
    let matches = |a: f64, b: f64| {
        a.is_finite() && b.is_finite() && (a-b).abs() <= 16. * f64::EPSILON * a.abs().max(b.abs())
    };
    matches(net, expected_net) && matches(gross, expected_gross)
}

pub(super) fn resolve_rolled_contract(
    contract: &ccb::ResolvedConvertibleBond,
    time: f64,
) -> Result<ccb::ResolvedConvertibleBond, AscotXvaError> {
    Ok(ccb::resolve_contract(
        contract.spec.clone(),
        &contract.calendar,
        contract
            .valuation_date
            .add_days((time * 365.0 + 1e-10).floor() as i32),
        None,
    )?)
}

pub(super) fn resolve_trade_mark_contexts(
    trade: &ConvertibleNettingSetTradeSpec<'_>,
    marks: &[f64],
    require_slice: Option<&'static str>,
    check_floor: bool,
    state_err: &'static str,
    strike_config: Option<&ConvertibleNettingSetXvaConfig<'_>>,
) -> Result<Vec<Option<ccb::ResolvedConvertibleBond>>, AscotXvaError> {
    let maturity = *trade.prepared.times().last().unwrap();
    marks
        .iter()
        .map(|&time| {
            if time >= maturity {
                return Ok(None);
            }
            let rolled = resolve_rolled_contract(trade.prepared.contract(), time)?;
            let key = rolled.event_state_key(&rolled.calendar);
            let slice = trade
                .surface
                .slices()
                .iter()
                .find(|s| s.value.horizon_time() == time);
            if let Some(missing_err) = require_slice
                && slice.is_none()
            {
                return Err(netting_input(missing_err));
            }
            if let Some(slice) = slice
                && (slice.value.event_state_key() != &key
                    || (check_floor && slice.floor.event_state_key() != &key))
            {
                return Err(netting_input(state_err));
            }
            if let Some(cfg) = strike_config {
                netting_strike(trade, cfg, time, 0.0)?;
            }
            Ok(Some(rolled))
        })
        .collect()
}

pub(super) fn netting_input(message: &'static str) -> AscotXvaError {
    AscotXvaError::InvalidInput(message)
}

pub(super) fn netting_strike(
    trade: &ConvertibleNettingSetTradeSpec<'_>,
    config: &ConvertibleNettingSetXvaConfig<'_>,
    time: f64,
    floor: f64,
) -> Result<f64, AscotXvaError> {
    let ConvertibleExposurePayoff::Ascot {
        strike_convention,
        recall_penalty_bps,
    } = &trade.payoff
    else {
        return Ok(0.0);
    };
    let face = trade.prepared.contract().spec.spec.face_per_unit;
    let maturity = *trade.prepared.times().last().unwrap();
    let strike = match strike_convention {
        AscotStrikeConvention::ModeledFloorPlusFee => floor + face * recall_penalty_bps * 1e-4,
        _ => {
            let index = config
                .horizon_times
                .binary_search_by(|t| t.total_cmp(&time))
                .map_err(|_| {
                    netting_input(
                        "contractual ASCOT schedule must include every exercise/cash horizon",
                    )
                })?;
            strike_convention
                .contractual_strike_at(index, (maturity - time).max(0.0), face)
                .unwrap()
        }
    };
    if !nonnegative(strike) {
        return Err(netting_input("invalid netting ASCOT strike"));
    }
    Ok(strike)
}

/// Prepare once for surface/direct comparisons. Entity IDs define RNG ordering; same
/// issuer means one Cox threshold. Issuer/CP/own overlaps are explicitly unsupported.
pub fn prepare_convertible_netting_set_xva<'a>(
    trades: &[ConvertibleNettingSetTradeSpec<'a>],
    config: &ConvertibleNettingSetXvaConfig<'a>,
) -> Result<PreparedConvertibleNettingSetXva<'a>, AscotXvaError> {
    use ccb::hybrid_amc::{
        HybridCbJointCounterparty, HybridCbJointEquity, HybridCbJointIssuer, HybridCbJointSampler,
    };
    use std::collections::{BTreeMap, BTreeSet};
    let first = trades.first().ok_or(netting_input("empty netting set"))?;
    let csa = &config.csa;
    let f = config.factors;
    if [csa.netting_set_id, csa.counterparty_id, csa.own_entity_id]
        .iter()
        .any(|s| s.trim().is_empty())
        || csa.counterparty_id == csa.own_entity_id
    {
        return Err(netting_input("invalid/overlapping netting entity IDs"));
    }
    if ![
        csa.threshold_receive,
        csa.threshold_post,
        csa.mta_receive,
        csa.mta_post,
        csa.initial_margin_received,
        csa.initial_margin_posted,
        f.counterparty_base_hazard,
        f.counterparty_mean_reversion,
        f.counterparty_log_volatility,
        f.own_hazard_rate,
        config.funding_borrow_spread,
        config.funding_lend_spread,
        config.im_funding_spread,
    ]
    .into_iter()
    .all(nonnegative)
        || !csa.opening_vm_received.is_finite()
        || [
            csa.coverage_receive,
            csa.coverage_post,
            f.counterparty_recovery,
            f.own_recovery,
        ]
        .iter()
        .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
    {
        return Err(netting_input("invalid CSA/funding/hazard inputs"));
    }
    let n = config.horizon_times.len();
    if n < 2
        || config.horizon_times[0] != 0.0
        || !ordered_positive(&config.horizon_times[1..])
        || config.exposure_horizon_count == 0
        || config.exposure_horizon_count > n
        || config
            .exposure_horizon_count
            .checked_add(csa.margin_period_of_risk_steps)
            .is_none_or(|x| x > n)
        || config.training_paths < 32
        || config.evaluation_paths < 2
        || config.training_paths % 2 != 0
        || config.evaluation_paths % 2 != 0
        || config.conditional_lsmc.num_paths == 0
        || trades.len() > 64
    {
        return Err(netting_input(
            "invalid netting horizons, MPOR extension or path counts",
        ));
    }
    ConvertibleNettingSetTradeSpec::face_totals(trades)?;
    let last = config.horizon_times[n - 1];
    let base = first.prepared;
    let mut trade_ids = BTreeSet::new();
    let mut issuers: BTreeMap<&str, usize> = BTreeMap::new();
    let mut equities: BTreeMap<&str, usize> = BTreeMap::new();
    let mut times = config.horizon_times.to_vec();
    let mut marks = config.horizon_times.to_vec();
    for (i, t) in trades.iter().enumerate() {
        let p = t.prepared;
        let m = p.market();
        let terms = &p.contract().spec.spec;
        if [t.trade_id, t.issuer_id, t.equity_id]
            .iter()
            .any(|s| s.trim().is_empty())
            || !trade_ids.insert(t.trade_id)
            || t.issuer_id == csa.counterparty_id
            || t.issuer_id == csa.own_entity_id
        {
            return Err(netting_input(
                "duplicate/empty trade IDs or unsupported issuer/counterparty/own overlap",
            ));
        }
        if !t.signed_face_notional.is_finite()
            || !terms.face_per_unit.is_finite()
            || terms.face_per_unit <= 0.0
            || !(t.signed_face_notional / terms.face_per_unit).is_finite()
            || &m.currency != csa.currency
            || m.currency != base.market().currency
            || m.valuation_date != base.market().valuation_date
            || p.contract().valuation_date != base.contract().valuation_date
            || m.discount_curve != base.market().discount_curve
            || m.discount_curve.reference_date != m.valuation_date
            || m.credit_curve
                .as_ref()
                .is_some_and(|c| c.reference_date != m.valuation_date)
            || !netting_near(
                p.model().rate_mean_reversion,
                base.model().rate_mean_reversion,
            )
            || !netting_near(p.model().rate_volatility, base.model().rate_volatility)
        {
            return Err(netting_input(
                "incompatible notional/currency/as-of/domestic calibration",
            ));
        }
        if trades[..i].iter().any(|u| {
            u.prepared.contract().spec.spec.id == terms.id
                && (u.issuer_id != t.issuer_id || u.equity_id != t.equity_id)
        }) {
            return Err(netting_input(
                "one instrument cannot be relabelled as independent entities",
            ));
        }
        let conditional = &config.conditional_lsmc;
        if conditional.steps_per_year != p.steps_per_year()
            || conditional.basis_degree > 12
            || conditional.sampling_method != ccb::LsmcSamplingMethod::PhiloxAntithetic
            || conditional.enable_auto_downward_reset
            || conditional.endogenous_reset.is_some()
            || conditional.face_value_delisting.is_some()
            || conditional.daily_suspension_probability.is_some()
            || conditional.dilution.is_some()
            || conditional.mandatory_terms.is_some()
            || conditional.jdcev.is_some()
            || conditional.daily_stock_price_limit_pct.is_some()
        {
            return Err(netting_input(
                "conditional mark config changes the supported surface dynamics/legal law",
            ));
        }
        t.surface
            .validate_prepared_model(p)
            .map_err(|_| netting_input("surface financial provenance mismatch"))?;
        if let Some(&other) = issuers.get(t.issuer_id) {
            let q: &PreparedHybridCbModel = trades[other].prepared;
            p.validate_issuer_compatibility(q).map_err(|_| {
                netting_input("conflicting same-issuer intensity law/calibration/recovery")
            })?;
            if p.times().last() > q.times().last() {
                issuers.insert(t.issuer_id, i);
            }
        } else {
            issuers.insert(t.issuer_id, i);
        }
        if let Some(&other) = equities.get(t.equity_id) {
            let u: &ConvertibleNettingSetTradeSpec<'_> = &trades[other];
            let q = u.prepared.market();
            if t.issuer_id != u.issuer_id
                || m.spot != q.spot
                || m.equity_surface != q.equity_surface
                || m.dividends != q.dividends
                || m.borrow_curve != q.borrow_curve
                || p.model().default_stock_jump_fraction
                    != u.prepared.model().default_stock_jump_fraction
            {
                return Err(netting_input(
                    "conflicting same-equity law or issuer-specific default jump",
                ));
            }
            if p.times().last() > u.prepared.times().last() {
                equities.insert(t.equity_id, i);
            }
        } else {
            equities.insert(t.equity_id, i);
        }
        let eq = f
            .equity_loadings
            .get(t.equity_id)
            .ok_or(netting_input("missing equity loadings"))?;
        let issuer = f
            .issuer_loadings
            .get(t.issuer_id)
            .ok_or(netting_input("missing issuer loadings"))?;
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        if !netting_near(dot(eq, &f.rate_loadings), p.model().equity_rate_correlation)
            || !netting_near(
                dot(issuer, &f.rate_loadings),
                p.model().rate_hazard_correlation,
            )
            || !netting_near(dot(eq, issuer), p.model().equity_hazard_correlation)
        {
            return Err(netting_input(
                "factor loadings do not reproduce a trade's hybrid correlations",
            ));
        }
        times.extend(p.times().iter().copied().filter(|x| *x <= last));
        for &time in p.times().iter().filter(|x| **x <= last) {
            let date = p
                .contract()
                .valuation_date
                .add_days((time * 365.0 + 1e-10).floor() as i32);
            let cash = p.contract().event_book.events.iter().any(|e| {
                e.cash_amount != 0.0
                    && (e.date - p.contract().valuation_date) as f64 / 365.0 == time
            });
            if cash || p.contract().conversion_is_available(date) {
                marks.push(time);
            }
        }
        if let ConvertibleExposurePayoff::Ascot {
            strike_convention,
            recall_penalty_bps,
        } = &t.payoff
        {
            if !nonnegative(*recall_penalty_bps) || last < *p.times().last().unwrap() {
                return Err(netting_input(
                    "ASCOT requires nonnegative fee and a complete exercise horizon",
                ));
            }
            strike_convention.validate_horizon_schedule(
                n,
                *recall_penalty_bps,
                "invalid netting dirty strike schedule",
                "invalid netting accrual schedule",
            )?;
        }
    }
    times.sort_by(f64::total_cmp);
    times.dedup();
    marks.sort_by(f64::total_cmp);
    marks.dedup();
    if config
        .training_paths
        .checked_add(config.evaluation_paths)
        .and_then(|count| count.checked_mul(times.len()))
        .and_then(|x| x.checked_mul(trades.len()))
        .is_none_or(|x| x > 4_000_000)
    {
        return Err(netting_input("netting path storage bound exceeded"));
    }
    if f.issuer_loadings.len() != issuers.len() || f.equity_loadings.len() != equities.len() {
        return Err(netting_input(
            "factor IDs must exactly cover the netting entities",
        ));
    }
    let issuer_names: Vec<_> = issuers.keys().copied().collect();
    let equity_names: Vec<_> = equities.keys().copied().collect();
    let issuer_indices: Vec<_> = trades
        .iter()
        .map(|t| issuer_names.binary_search(&t.issuer_id).unwrap())
        .collect();
    let equity_indices: Vec<_> = trades
        .iter()
        .map(|t| equity_names.binary_search(&t.equity_id).unwrap())
        .collect();
    let issuer_inputs = issuers
        .iter()
        .map(|(id, &i)| {
            Ok(HybridCbJointIssuer {
                prepared: trades[i].prepared,
                loadings: f
                    .issuer_loadings
                    .get(*id)
                    .ok_or(netting_input("missing issuer loading"))?
                    .clone(),
            })
        })
        .collect::<Result<Vec<_>, AscotXvaError>>()?;
    let equity_inputs = equities
        .iter()
        .map(|(id, &i)| {
            Ok(HybridCbJointEquity {
                prepared: trades[i].prepared,
                issuer_index: issuer_indices[i],
                loadings: f
                    .equity_loadings
                    .get(*id)
                    .ok_or(netting_input("missing equity loading"))?
                    .clone(),
            })
        })
        .collect::<Result<Vec<_>, AscotXvaError>>()?;
    let sampler = HybridCbJointSampler::new(
        &times,
        &f.rate_loadings,
        issuer_inputs,
        equity_inputs,
        HybridCbJointCounterparty {
            base_hazard: f.counterparty_base_hazard,
            mean_reversion: f.counterparty_mean_reversion,
            log_volatility: f.counterparty_log_volatility,
            loadings: f.counterparty_loadings.clone(),
        },
        config.seed,
    )
    .map_err(|_| netting_input("incompatible joint factors or prepared time grids"))?;
    let mark_indices: Vec<_> = marks
        .iter()
        .map(|t| times.binary_search_by(|x| x.total_cmp(t)).unwrap())
        .collect();
    let report_indices: Vec<_> = config
        .horizon_times
        .iter()
        .map(|t| marks.binary_search_by(|x| x.total_cmp(t)).unwrap())
        .collect();
    let contexts = trades
        .iter()
        .map(|t| {
            resolve_trade_mark_contexts(
                t,
                &marks,
                None,
                true,
                "surface live legal-state mismatch",
                Some(config),
            )
        })
        .collect::<Result<Vec<_>, AscotXvaError>>()?;
    // Identical legal claims share inner CRNs as well as outer states, so an
    // offsetting pair cancels even with finite conditional-MC budgets.
    let trade_seed_indices = trades
        .iter()
        .map(|t| {
            let id = trades
                .iter()
                .filter(|u| {
                    u.issuer_id == t.issuer_id
                        && u.equity_id == t.equity_id
                        && u.prepared.contract() == t.prepared.contract()
                        && u.prepared.market() == t.prepared.market()
                        && u.prepared.model() == t.prepared.model()
                        && u.payoff == t.payoff
                })
                .map(|u| u.trade_id)
                .min()
                .unwrap();
            trade_ids
                .iter()
                .position(|candidate| *candidate == id)
                .unwrap()
        })
        .collect();
    let mut prepared = PreparedConvertibleNettingSetXva {
        trades: trades.to_vec(),
        config: config.clone(),
        times,
        mark_indices,
        report_indices,
        equity_indices,
        issuer_indices,
        trade_seed_indices,
        contexts,
        paths: Vec::new(),
        sampler: sampler.clone(),
        training_outer: (0..config.training_paths)
            .map(|p| sampler.sample_path(config.seed ^ 0x5452_4149_4e49_4e47, p))
            .collect::<Result<Vec<_>, _>>()?,
        cp_path_tangents: Vec::new(),
        policy: vec![vec![AscotBasis::zeros(); marks.len()]; trades.len()],
        policy_identified: vec![vec![[false; 3]; marks.len()]; trades.len()],
        actions: Vec::new(),
        credit_history: None,
    };
    let mut training = Vec::with_capacity(config.training_paths);
    let has_ascot = trades
        .iter()
        .any(|t| matches!(t.payoff, ConvertibleExposurePayoff::Ascot { .. }));
    if has_ascot {
        for p in 0..config.training_paths {
            let outer = &prepared.training_outer[p];
            let rows = (0..trades.len())
                .map(|i| {
                    prepared.trade_path(
                        outer,
                        i,
                        p,
                        config.mark_mode,
                        NettingPolicySelection {
                            policy: None,
                            frozen: None,
                        },
                        &mut NettingQueries::default(),
                    )
                })
                .collect::<Result<Vec<_>, _>>()?;
            training.push(rows);
        }
        for (i, t) in trades.iter().enumerate() {
            if !matches!(t.payoff, ConvertibleExposurePayoff::Ascot { .. }) {
                continue;
            }
            let rows: Vec<_> = training.iter().map(|p| p[i].as_slice()).collect();
            (prepared.policy[i], prepared.policy_identified[i]) = fit_netting_policy(&rows)?;
        }
    }
    let evaluation_seed = config.seed ^ 0x4556_414c_5541_5445;
    for p in 0..config.evaluation_paths {
        let sampled = sampler.sample_path_with_tangents(
            evaluation_seed,
            p,
            &[ccb::HybridCbRiskDirection::CounterpartyBaseHazard],
        )?;
        prepared.cp_path_tangents.push(
            sampled
                .tangents
                .iter()
                .map(|node| node[0].counterparty_hazard_integral)
                .collect(),
        );
        let outer = sampled.points;
        let mut actions = Vec::new();
        for i in 0..trades.len() {
            let nodes = prepared.trade_path(
                &outer,
                i,
                p,
                config.mark_mode,
                NettingPolicySelection {
                    policy: Some(&prepared.policy[i]),
                    frozen: None,
                },
                &mut NettingQueries::default(),
            )?;
            actions.push(nodes.iter().map(|n| n.action).collect());
        }
        prepared.paths.push(outer);
        prepared.actions.push(actions);
    }
    Ok(prepared)
}

impl PreparedConvertibleNettingSetXva<'_> {
    pub(super) fn mark(
        &self,
        view: &NettingTradeView<'_, '_>,
        k: usize,
        path: usize,
        mut state: HybridCbConditionalState,
        mode: ConvertibleNettingMarkMode,
        counts: &mut NettingQueries,
    ) -> Result<(f64, f64), AscotXvaError> {
        let t = view.trade;
        let contract = view.contexts[k]
            .as_ref()
            .ok_or(netting_input("query after settlement"))?;
        let key = contract.event_state_key(&contract.calendar);
        let slice = t
            .surface
            .slices()
            .iter()
            .find(|s| s.value.horizon_time() == state.horizon_time);
        let outside = slice.is_some_and(|s| {
            !s.value
                .tensor()
                .contains(state.log_spot, state.rate_z, state.hazard_y)
        });
        if outside {
            counts.outside += 1;
        }
        let direct = mode == ConvertibleNettingMarkMode::DirectConditionalAmc
            || (mode == ConvertibleNettingMarkMode::SurfaceWithConditionalFallback
                && (outside || slice.is_none()));
        if direct {
            let mut lsmc = self.config.conditional_lsmc;
            lsmc.seed = self.config.seed
                ^ 0x494e_4e45_525f_4352
                ^ (view.seed_index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                ^ (path as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
                ^ (self.mark_indices[k] as u64).wrapping_mul(0x94d0_49bb_1331_11eb);
            counts.conditional += 1;
            let r = ccb::price_hybrid_amc_cb_conditioned(contract, t.prepared, state, None, &lsmc)?;
            return Ok((r.total_price, r.bond_floor));
        }
        let slice = slice.ok_or(netting_input("missing live surface horizon"))?;
        if outside {
            if self.config.domain_policy == HybridAscotDomainPolicy::Reject {
                return Err(netting_input("netting path left surface domain"));
            }
            let bounds = slice.value.tensor().bounds();
            state.log_spot = state.log_spot.clamp(bounds[0].0, bounds[0].1);
            state.rate_z = state.rate_z.clamp(bounds[1].0, bounds[1].1);
            state.hazard_y = state.hazard_y.clamp(bounds[2].0, bounds[2].1);
        }
        counts.surface += 1;
        if slice.event_side != HybridCbEventSide::PostEvent {
            return Err(netting_input("surface only supports post-event queries"));
        }
        Ok((
            slice.value.eval_value(state, &key)?,
            slice.floor.eval_value(state, &key)?,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn trade_path_for(
        &self,
        outer: &[ccb::hybrid_amc::HybridCbJointPoint],
        view: &NettingTradeView<'_, '_>,
        path: usize,
        mode: ConvertibleNettingMarkMode,
        policy: Option<&[AscotBasis]>,
        frozen: Option<&[NettingAction]>,
        counts: &mut NettingQueries,
    ) -> Result<Vec<NettingUnitNode>, AscotXvaError> {
        self.trade_path_for_with(
            outer,
            view,
            path,
            mode,
            NettingPolicySelection { policy, frozen },
            counts,
        )
    }

    pub(super) fn trade_path_for_with(
        &self,
        outer: &[ccb::hybrid_amc::HybridCbJointPoint],
        view: &NettingTradeView<'_, '_>,
        path: usize,
        mode: ConvertibleNettingMarkMode,
        context: NettingPolicySelection<'_>,
        counts: &mut NettingQueries,
    ) -> Result<Vec<NettingUnitNode>, AscotXvaError> {
        let NettingPolicySelection { policy, frozen } = context;
        let t = view.trade;
        let c = t.prepared.contract();
        let maturity = *t.prepared.times().last().unwrap();
        let ascot = matches!(t.payoff, ConvertibleExposurePayoff::Ascot { .. });
        let issuer = view.issuer;
        let equity = view.equity;
        let mut alive = true;
        let mut paid_pv = 0.0;
        let mut payments = Vec::new();
        let mut nodes = Vec::with_capacity(self.mark_indices.len());
        let empty_cash = std::iter::empty::<f64>().sum::<f64>();
        let mut event_cash = std::collections::BTreeMap::<u64, f64>::new();
        for event in &c.event_book.events {
            if event.date > c.valuation_date {
                let time = (event.date - c.valuation_date) as f64 / 365.0;
                *event_cash.entry(time.to_bits()).or_insert(empty_cash) += event.cash_amount;
            }
        }
        let mut k = 0;
        for (j, point) in outer.iter().enumerate() {
            let time = self.times[j];
            let state = point.equity_states[equity];
            let mut settlement = 0.0;
            let mut forced = false;
            if alive && point.issuer_defaulted[issuer] {
                if !ascot {
                    let principal = c.outstanding_principal_after_events_at(if j == 0 {
                        0.0
                    } else {
                        self.times[j - 1]
                    });
                    let recovery = t
                        .prepared
                        .market()
                        .credit_recovery
                        .unwrap_or(c.spec.spec.default_terms.recovery_rate);
                    paid_pv += point.discount * principal * recovery;
                    payments.push(NettingPayment {
                        sim: j,
                        amount: principal * recovery,
                        exercise: false,
                        terminal: false,
                    });
                }
                alive = false;
            }
            let cash = if alive {
                event_cash
                    .get(&time.to_bits())
                    .copied()
                    .unwrap_or(empty_cash)
            } else {
                0.0
            };
            let date = c
                .valuation_date
                .add_days((time * 365.0 + 1e-10).floor() as i32);
            let conversion = if alive && c.conversion_is_available(date) {
                c.outstanding_principal_after_events_at(time) / c.current_conversion_price_on(date)
                    * state.log_spot.exp()
            } else {
                0.0
            };
            if alive && time >= maturity {
                let payoff = cash.max(conversion);
                settlement = if ascot {
                    (payoff - netting_strike(t, &self.config, time, cash)?).max(0.0)
                } else {
                    payoff
                };
                paid_pv += point.discount * settlement;
                payments.push(NettingPayment {
                    sim: j,
                    amount: settlement,
                    exercise: conversion > cash,
                    terminal: true,
                });
                alive = false;
                forced = true;
            } else if alive && !ascot {
                paid_pv += point.discount * cash;
                if cash != 0.0 {
                    payments.push(NettingPayment {
                        sim: j,
                        amount: cash,
                        exercise: false,
                        terminal: false,
                    });
                }
            }
            if k >= self.mark_indices.len() || j != self.mark_indices[k] {
                continue;
            }
            let [x, z, y] = [
                state.log_spot - t.prepared.market().spot.ln(),
                state.rate_z * 10.0,
                state.hazard_y,
            ];
            let basis = AscotBasis::from_row_slice(&[
                1.0,
                x,
                z,
                y,
                x * x,
                z * z,
                y * y,
                x * z,
                x * y,
                z * y,
            ]);
            let mut value = 0.0;
            let mut intrinsic = settlement;
            let mut action = NettingAction::Settled;
            if alive {
                let preset = frozen.map(|f| f[k]);
                let (cb, floor) = if preset == Some(NettingAction::Conversion) {
                    // The matched comparison freezes the underlying exercise decision too.
                    if ascot {
                        self.mark(view, k, path, state, mode, counts)?
                    } else {
                        (conversion, 0.0)
                    }
                } else {
                    self.mark(view, k, path, state, mode, counts)?
                };
                let cb = cb.max(conversion);
                intrinsic = if ascot {
                    (cb - netting_strike(t, &self.config, time, floor)?).max(0.0)
                } else {
                    0.0
                };
                let convert =
                    conversion > 0.0 && cb <= conversion + 64.0 * f64::EPSILON * cb.abs().max(1.0);
                action = preset.unwrap_or(if convert {
                    NettingAction::Conversion
                } else {
                    NettingAction::Live
                });
                if ascot && action == NettingAction::Live {
                    let continuation = if let Some(p) = policy {
                        hybrid_continuation(&p[k], &basis)?
                    } else {
                        intrinsic
                    };
                    if preset.is_none()
                        && policy.is_some()
                        && intrinsic > continuation + 64.0 * f64::EPSILON * intrinsic.max(1.0)
                    {
                        action = NettingAction::Recall;
                    }
                    value = continuation;
                } else if !ascot {
                    value = cb;
                }
                if action != NettingAction::Live {
                    settlement = if ascot { intrinsic } else { conversion };
                    paid_pv += point.discount * settlement;
                    payments.push(NettingPayment {
                        sim: j,
                        amount: settlement,
                        exercise: true,
                        terminal: false,
                    });
                    intrinsic = settlement;
                    value = 0.0;
                    alive = false;
                    forced = true;
                }
            }
            if !alive && !forced {
                intrinsic = 0.0;
            }
            if [value, paid_pv, intrinsic]
                .iter()
                .chain(basis.iter())
                .any(|v| !v.is_finite())
            {
                return Err(AscotXvaError::Numerical("netting unit claim overflow"));
            }
            nodes.push(NettingUnitNode {
                discount: point.discount,
                value,
                paid_pv,
                intrinsic,
                basis,
                action,
                payments: std::mem::take(&mut payments),
            });
            k += 1;
        }
        Ok(nodes)
    }

    pub(super) fn trade_view(&self, i: usize) -> NettingTradeView<'_, '_> {
        NettingTradeView {
            trade: &self.trades[i],
            contexts: &self.contexts[i],
            equity: self.equity_indices[i],
            issuer: self.issuer_indices[i],
            seed_index: self.trade_seed_indices[i],
            policy_identified: Some(&self.policy_identified[i]),
            risk_patch_id: self.trades[i].trade_id,
        }
    }

    pub(super) fn trade_path(
        &self,
        outer: &[ccb::hybrid_amc::HybridCbJointPoint],
        trade: usize,
        path: usize,
        mode: ConvertibleNettingMarkMode,
        context: NettingPolicySelection<'_>,
        counts: &mut NettingQueries,
    ) -> Result<Vec<NettingUnitNode>, AscotXvaError> {
        let NettingPolicySelection { policy, frozen } = context;
        self.trade_path_for(
            outer,
            &self.trade_view(trade),
            path,
            mode,
            policy,
            frozen,
            counts,
        )
    }

    /// Reuses the same unit paths and frozen actions for every ledger scenario.
    pub fn prepare_unit_claims(
        &self,
        mode: ConvertibleNettingMarkMode,
    ) -> Result<PreparedConvertibleXvaLedger<'_, '_>, AscotXvaError> {
        let mut counts = NettingQueries::default();
        let units = self
            .paths
            .iter()
            .enumerate()
            .map(|(p, outer)| {
                (0..self.trades.len())
                    .map(|i| {
                        self.trade_path(
                            outer,
                            i,
                            p,
                            mode,
                            NettingPolicySelection {
                                policy: Some(&self.policy[i]),
                                frozen: Some(&self.actions[p][i]),
                            },
                            &mut counts,
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(PreparedConvertibleXvaLedger {
            prepared: self,
            units,
            counts,
        })
    }

    pub fn evaluate(
        &self,
        mode: ConvertibleNettingMarkMode,
    ) -> Result<ConvertibleNettingSetXvaReport, AscotXvaError> {
        Ok(self
            .evaluate_risk(
                mode,
                &NettingXvaRiskConfig {
                    factors: Vec::new(),
                    scope: NettingXvaRiskScope::ConditionalUnitClaims,
                    include_trade_marginals: true,
                    include_removals: true,
                },
            )?
            .base)
    }

    pub fn evaluate_risk(
        &self,
        mode: ConvertibleNettingMarkMode,
        risk: &NettingXvaRiskConfig,
    ) -> Result<ConvertibleNettingSetXvaRiskReport, AscotXvaError> {
        self.prepare_unit_claims(mode)?.evaluate_risk(risk)
    }
}

/// Ephemeral unit-claim workspace. Notional bumps replay only the CSA, not pricing/training.
pub struct PreparedConvertibleXvaLedger<'p, 'a> {
    pub(super) prepared: &'p PreparedConvertibleNettingSetXva<'a>,
    pub(super) units: Vec<Vec<Vec<NettingUnitNode>>>,
    pub(super) counts: NettingQueries,
}
#[derive(Clone, Copy, Default)]
struct NetCash {
    value: f64,
    paid_pv: f64,
}

// Each slot is one cash amount or risk lane in traversal order. Retain
// only nonzero rounding errors so a later offset can reveal a smaller lot.
#[derive(Clone, Default)]
pub(super) struct CashRemainders(Vec<(usize, f64)>);

pub(super) struct CashSweep<'a> {
    previous: &'a [(usize, f64)],
    next: CashRemainders,
    slot: usize,
    units: f64,
    low: f64,
    tiny: Option<ql_ad::ScaledJetCoeff>,
    keep: bool,
}

impl CashRemainders {
    pub(super) fn sweep(&self, face: f64, par: f64, keep: bool) -> CashSweep<'_> {
        let units = face / par;
        CashSweep {
            previous: &self.0,
            next: Self::default(),
            slot: 0,
            units,
            low: (-units).mul_add(par, face) / par,
            tiny: (face != 0. && !units.is_normal()).then(|| ql_ad::ScaledJetCoeff::from_f64(face) / par),
            keep,
        }
    }
}

impl CashSweep<'_> {
    pub(super) fn active(&self) -> bool {
        self.units != 0. || self.tiny.is_some()
    }

    // Grow a nonoverlapping expansion using FastTwoSum (larger operand first).
    fn insert(&mut self, start: usize, mut x: f64) {
        if x == 0. {
            return;
        }
        let terms = &mut self.next.0;
        let mut end = start;
        for i in start..terms.len() {
            let mut y = terms[i].1;
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let hi = x + y;
            let lo = y - (hi - x);
            if lo != 0. {
                terms[end] = (self.slot, lo);
                end += 1;
            }
            x = hi;
        }
        terms.truncate(end);
        if x != 0. {
            terms.push((self.slot, x));
        }
    }

    pub(super) fn add(&mut self, total: &mut f64, unit: f64) {
        self.slot += 1;
        let start = self.next.0.len();
        let old = *total;
        let amount = self.tiny.map_or_else(|| unit * self.units, |w| (w * unit).to_f64());
        *total += amount;
        let cancel = old != 0. && total.abs() <= 1e-8 * old.abs();
        while let Some(&(slot, x)) = self.previous.first() && slot == self.slot {
            if self.keep || cancel {
                self.next.0.push((slot, x));
            }
            self.previous = &self.previous[1..];
        }
        if !(self.keep || cancel) || amount == 0. || !total.is_finite() {
            return;
        }
        let rounded = *total - old;
        self.insert(start, (old - (*total - rounded)) + (amount - rounded));
        if self.tiny.is_none() {
            self.insert(start, unit.mul_add(self.units, -amount));
            if self.low != 0. {
                let extra = unit * self.low;
                self.insert(start, extra);
                self.insert(start, unit.mul_add(self.low, -extra));
            }
        }
        // Keep ordinary caller-order rounding until the leading digits cancel.
        if cancel && self.next.0.len() > start {
            self.insert(start, *total);
            *total = crate::convertible::exact_cash_sum(self.next.0[start..].iter().map(|x| x.1));
            if self.keep {
                self.insert(start, -*total);
            } else {
                self.next.0.truncate(start);
            }
        }
    }

    pub(super) fn finish(self) -> CashRemainders {
        debug_assert!(self.previous.is_empty());
        self.next
    }
}

pub(super) fn euler_residual(
    allocations: &[ConvertibleTradeXvaAllocation],
    base: NettingXvaComponents,
) -> NettingXvaComponents {
    let mut total = [0.; 6];
    let mut remainders = CashRemainders::default();
    for row in allocations {
        let mut sweep = remainders.sweep(row.signed_face_notional, 1., true);
        for (sum, marginal) in total.iter_mut().zip(row.marginal_per_face.components()) {
            sweep.add(sum, marginal);
        }
        remainders = sweep.finish();
    }
    NettingXvaComponents::from_components(total).combine(base, |a,b| a - b)
}

struct NetCashPath {
    marks: Vec<NetCash>,
    remainders: CashRemainders,
}
impl CashSweep<'_> {
    fn add_marks(&mut self, marks: &mut [NetCash], units: &[NettingUnitNode]) {
        for (mark, u) in marks.iter_mut().zip(units) {
            self.add(&mut mark.value, u.value);
            self.add(&mut mark.paid_pv, u.paid_pv);
        }
    }
}
#[derive(Clone)]
pub(super) enum LedgerDirection {
    Face(usize),
    Factor(NettingXvaRiskFactor),
}
#[derive(Default)]
pub(super) struct NettingLedgerResult {
    pub(super) epe: Vec<f64>,
    pub(super) ene: Vec<f64>,
    pub(super) pfe: Vec<f64>,
    pub(super) path_components: Vec<NettingXvaComponents>,
    pub(super) components: NettingXvaComponents,
    pub(super) derivatives: Vec<NettingXvaComponents>,
    pub(super) derivative_se: Vec<Option<NettingXvaComponents>>,
    pub(super) kink: Vec<bool>,
    pub(super) standalone: f64,
    pub(super) unsecured: f64,
    pub(super) net_epe_time: f64,
    pub(super) gross_epe_time: f64,
}

pub(super) fn annuity_derivative(rate: f64, dt: f64) -> f64 {
    let x = rate * dt;
    if x > 700.0 {
        -1.0 / rate / rate
    } else if x.abs() < 1e-3 {
        dt * dt * (-0.5 + x / 3.0 - x * x / 8.0 + x.powi(3) / 30.0 - x.powi(4) / 144.0)
    } else {
        ((1.0 + x) * (-x).exp() - 1.0) / rate / rate
    }
}
pub(super) fn component_se(paths: &[NettingXvaComponents]) -> Option<NettingXvaComponents> {
    if paths.len() < 4 || paths.len() % 2 != 0 {
        return None;
    }
    let mut moments = [PairMoments::default(); 6];
    for pair in paths.as_chunks::<2>().0 {
        for (m, value) in moments.iter_mut().zip(
            pair[0]
                .scaled(0.5)
                .combine(pair[1].scaled(0.5), |a, b| a + b)
                .components(),
        ) {
            m.push(value);
        }
    }
    Some(NettingXvaComponents::from_components(
        moments.map(|m| m.mean_se().1),
    ))
}

impl PreparedConvertibleXvaLedger<'_, '_> {
    pub(super) fn notionals(&self) -> Vec<f64> {
        self.prepared
            .trades
            .iter()
            .map(|t| t.signed_face_notional)
            .collect()
    }
    fn net_cash(&self, notionals: &[f64], removals: bool) -> Result<Vec<NetCashPath>, AscotXvaError> {
        if notionals.len() != self.prepared.trades.len() || notionals.iter().any(|x| !x.is_finite())
        {
            return Err(netting_input("invalid ledger signed-face vector"));
        }
        self.units
            .iter()
            .map(|path| {
                let mut marks = vec![NetCash::default(); path[0].len()];
                let mut remainders = CashRemainders::default();
                for (i, units) in path.iter().enumerate() {
                    let par = self.prepared.trades[i].prepared.contract().spec.spec.face_per_unit;
                    let mut sweep = remainders.sweep(notionals[i], par, removals || i + 1 < path.len());
                    sweep.add_marks(&mut marks, units);
                    remainders = sweep.finish();
                }
                if marks.iter().any(|m| !m.value.is_finite() || !m.paid_pv.is_finite()) {
                    return Err(AscotXvaError::Numerical("netted unit claim overflow"));
                }
                Ok(NetCashPath { marks, remainders })
            })
            .collect()
    }

    /// Strong cached-unit finite-difference baseline, with the complete collateral replay.
    pub fn evaluate_components_with_notionals(
        &self,
        notionals: &[f64],
    ) -> Result<NettingXvaComponents, AscotXvaError> {
        Ok(self
            .ledger(&self.net_cash(notionals, false)?, notionals, None, &[], false)?
            .components)
    }

    pub fn evaluate_risk(
        &self,
        risk: &NettingXvaRiskConfig,
    ) -> Result<ConvertibleNettingSetXvaRiskReport, AscotXvaError> {
        use NettingXvaRiskFactor as F;
        let p = self.prepared;
        if risk.factors.len() > 256 {
            return Err(netting_input("too many netting risk directions"));
        }
        for f in &risk.factors {
            if match f {
                F::LogSpot { equity_id } => !p.trades.iter().any(|t| t.equity_id == equity_id),
                F::EquityFlatVolatility { equity_id } => {
                    !p.trades.iter().any(|t| t.equity_id == equity_id)
                }
                F::IssuerParallelHazard { issuer_id } => {
                    !p.trades.iter().any(|t| t.issuer_id == issuer_id)
                }
                _ => false,
            } {
                return Err(netting_input("unknown risk entity ID"));
            }
        }
        let supported = |f: &F| {
            risk.scope != NettingXvaRiskScope::RecalibratedModel
                && matches!(
                    f,
                    F::CounterpartyBaseHazard
                        | F::OwnHazardRate
                        | F::BorrowFundingSpread
                        | F::LendFundingSpread
                        | F::ImFundingSpread
                )
        };
        // Spatial-only derivatives cannot identify root/fit/policy market risk; keep those unavailable.
        let include_allocations = risk.include_trade_marginals || risk.include_removals;
        let mut directions: Vec<_> = if include_allocations {
            (0..p.trades.len()).map(LedgerDirection::Face).collect()
        } else {
            Vec::new()
        };
        let offset = directions.len();
        directions.extend(
            risk.factors
                .iter()
                .filter(|f| supported(f))
                .cloned()
                .map(LedgerDirection::Factor),
        );
        if self
            .units
            .len()
            .checked_mul(directions.len())
            .is_none_or(|n| n > 2_000_000)
        {
            return Err(netting_input(
                "netting tangent workspace exceeds resource bound",
            ));
        }
        let notionals = self.notionals();
        let cash = self.net_cash(&notionals, risk.include_removals)?;
        let result = self.ledger(&cash, &notionals, None, &directions, true)?;
        let c = &p.config.csa;
        let homogeneous = [
            c.threshold_receive,
            c.threshold_post,
            c.mta_receive,
            c.mta_post,
            c.opening_vm_received,
            c.initial_margin_received,
            c.initial_margin_posted,
        ]
        .iter()
        .all(|x| *x == 0.0);
        let status = |kink: bool| {
            if kink {
                NettingXvaDerivativeStatus::AtKink
            } else if c.mta_receive > 0.0 || c.mta_post > 0.0 {
                NettingXvaDerivativeStatus::BranchLocalMta
            } else {
                NettingXvaDerivativeStatus::Smooth
            }
        };
        let mut allocations = Vec::new();
        let mut contributions = Vec::new();
        for (i, t) in p.trades.iter().enumerate() {
            let derivative = if include_allocations {
                result.derivatives[i]
            } else {
                NettingXvaComponents::default()
            };
            let euler =
                (include_allocations && homogeneous).then(|| derivative.scaled(notionals[i]));
            let removal = if risk.include_removals {
                Some(
                    result.components.combine(
                        self.ledger(&cash, &notionals, Some(i), &[], false)?
                            .components,
                        |a, b| a - b,
                    ),
                )
            } else {
                None
            };
            if include_allocations {
                allocations.push(ConvertibleTradeXvaAllocation {
                    trade_id: t.trade_id.into(),
                    signed_face_notional: notionals[i],
                    marginal_per_face: derivative,
                    euler,
                    removal,
                    status: status(result.kink[i]),
                });
            }
            // The legacy contribution has no optional removal field: only populate complete rows.
            if risk.include_removals {
                contributions.push(NettingTradeCvaContribution {
                    trade_id: t.trade_id.into(),
                    signed_face_notional: notionals[i],
                    euler_cva: euler.map(|x| x.cva),
                    marginal_cva_per_face: derivative.cva,
                    removal_cva: removal.unwrap().cva,
                });
            }
        }
        let mut sensitivities = Vec::new();
        let mut d = offset;
        for f in &risk.factors {
            let (derivative, standard_error, mut derivative_status) = if supported(f) {
                let out = (
                    Some(result.derivatives[d]),
                    result.derivative_se[d],
                    status(result.kink[d]),
                );
                d += 1;
                out
            } else {
                (None, None, NettingXvaDerivativeStatus::Unavailable)
            };
            if derivative_status == NettingXvaDerivativeStatus::Smooth
                && match f {
                    F::CounterpartyBaseHazard => p.config.factors.counterparty_base_hazard == 0.0,
                    F::OwnHazardRate => p.config.factors.own_hazard_rate == 0.0,
                    F::BorrowFundingSpread => p.config.funding_borrow_spread == 0.0,
                    F::LendFundingSpread => p.config.funding_lend_spread == 0.0,
                    F::ImFundingSpread => p.config.im_funding_spread == 0.0,
                    _ => false,
                }
            {
                derivative_status = NettingXvaDerivativeStatus::OneSided;
            }
            sensitivities.push(NettingXvaSensitivity {
                factor: f.clone(),
                derivative,
                standard_error,
                status: derivative_status,
            });
        }
        let clean_value = cash
            .iter()
            .map(|path| (path.marks[0].value + path.marks[0].paid_pv) / cash.len() as f64)
            .sum();
        let x = result.components;
        let (net_face_notional, gross_face_notional) = ConvertibleNettingSetTradeSpec::face_totals(&p.trades)?;
        let base = ConvertibleNettingSetXvaReport {
            as_of: p.trades[0].prepared.contract().valuation_date,
            currency: c.currency.clone(),
            netting_set_id: c.netting_set_id.into(),
            counterparty_id: c.counterparty_id.into(),
            own_entity_id: c.own_entity_id.into(),
            net_face_notional,
            gross_face_notional,
            horizon_times: p.config.horizon_times[..p.config.exposure_horizon_count].to_vec(),
            expected_exposure: result.epe,
            expected_negative_exposure: result.ene,
            pfe_95: result.pfe,
            cva: x.cva,
            dva: x.dva,
            fca: x.fca,
            fba: x.fba,
            im_funding_cost: x.im_funding_cost,
            fva: x.fva,
            standalone_cva: result.standalone,
            uncollateralized_netting_cva: result.unsecured,
            cva_netting_benefit_ratio: (result.standalone > 0.0)
                .then(|| 1.0 - result.unsecured / result.standalone),
            uncollateralized_netting_ratio: (result.gross_epe_time > 0.0)
                .then(|| result.net_epe_time / result.gross_epe_time),
            trade_cva_contributions: contributions,
            surface_queries: self.counts.surface,
            conditional_amc_calls: self.counts.conditional,
            out_of_domain_count: self.counts.outside,
            cva_standard_error: component_se(&result.path_components).map(|x| x.cva),
        };
        let report = ConvertibleNettingSetXvaRiskReport {
            bilateral_xva: x.cva - x.dva,
            total_xva: base.total_xva(),
            all_in_value: clean_value - base.total_xva(),
            clean_value,
            base,
            scope: risk.scope,
            exercise_semantics: NettingXvaExerciseSemantics::FrozenActions,
            sensitivities,
            euler_residual: (homogeneous && include_allocations)
                .then(|| euler_residual(&allocations, x)),
            allocations,
            work: NettingXvaRiskWork {
                ledger_sweeps: 1 + if risk.include_removals {
                    p.trades.len()
                } else {
                    0
                },
                direct_fallback_calls: self.counts.conditional,
                out_of_domain_queries: self.counts.outside,
                ..Default::default()
            },
            trade_bindings: p.trades.iter().map(Into::into).collect(),
        };
        report.validate()?;
        Ok(report)
    }

    // One primal VM history; every tangent follows precisely the same chosen branches.
    fn ledger(
        &self,
        cash: &[NetCashPath],
        notionals: &[f64],
        removed: Option<usize>,
        directions: &[LedgerDirection],
        diagnostics: bool,
    ) -> Result<NettingLedgerResult, AscotXvaError> {
        use NettingXvaRiskFactor as F;
        let p = self.prepared;
        let c = &p.config.csa;
        let f = p.config.factors;
        let n = p.config.exposure_horizon_count;
        let np = self.units.len() as f64;
        let mut r = NettingLedgerResult {
            epe: vec![0.0; n],
            ene: vec![0.0; n],
            pfe: vec![0.0; n],
            derivatives: vec![NettingXvaComponents::default(); directions.len()],
            kink: vec![false; directions.len()],
            ..Default::default()
        };
        let mut distributions = vec![Vec::new(); n];
        let mut derivative_paths = vec![Vec::with_capacity(self.units.len()); directions.len()];
        for (path_index, trades) in self.units.iter().enumerate() {
            let outer = &p.paths[path_index];
            let path_cash = &cash[path_index];
            let mut adjusted;
            let marks = if let Some(t) = removed {
                let par = p.trades[t].prepared.contract().spec.spec.face_per_unit;
                let mut sweep = path_cash.remainders.sweep(-notionals[t], par, false);
                adjusted = path_cash.marks.clone();
                sweep.add_marks(&mut adjusted, &trades[t]);
                &adjusted
            } else {
                &path_cash.marks
            };
            let mut collateral = c.opening_vm_received;
            let mut dcollateral = vec![0.0; directions.len()];
            let mut hazard_tangent = vec![0.0; directions.len()];
            let mut previous_discount = 1.0;
            let mut alive = 1.0;
            let mut path = NettingXvaComponents::default();
            let mut tangents = vec![NettingXvaComponents::default(); directions.len()];
            let mut dv = vec![0.0; directions.len()];
            for k in 0..n {
                let i = p.report_indices[k];
                let sim = p.mark_indices[i];
                let df = outer[sim].discount;
                let value = marks[i].value;
                collateral *= previous_discount / df;
                for d in &mut dcollateral {
                    *d *= previous_discount / df;
                }
                previous_discount = df;
                let target = c.coverage_receive * (value - c.threshold_receive).max(0.0)
                    - c.coverage_post * (-value - c.threshold_post).max(0.0);
                let transfer = target - collateral;
                let transfer_active = c.vm_enabled
                    && ((transfer > 0.0 && transfer >= c.mta_receive)
                        || (transfer < 0.0 && -transfer >= c.mta_post));
                // With zero directional MTAs the equality map is continuous: differentiate its target.
                let continuous_tie =
                    c.vm_enabled && transfer == 0.0 && c.mta_receive == 0.0 && c.mta_post == 0.0;
                if transfer_active {
                    collateral = target;
                }
                if diagnostics {
                    let positive = (value - collateral - c.initial_margin_received).max(0.0);
                    let negative = (-value + collateral - c.initial_margin_posted).max(0.0);
                    r.epe[k] += positive / np;
                    r.ene[k] += negative / np;
                    distributions[k].push(positive);
                }
                for (d, direction) in directions.iter().enumerate() {
                    dv[d] = match direction {
                        LedgerDirection::Face(t) => {
                            trades[*t][i].value
                                / p.trades[*t].prepared.contract().spec.spec.face_per_unit
                        }
                        _ => 0.0,
                    };
                }
                for (d, derivative) in dv.iter().enumerate() {
                    let dtar = (if value > c.threshold_receive {
                        c.coverage_receive
                    } else {
                        0.0
                    } + if value < -c.threshold_post {
                        c.coverage_post
                    } else {
                        0.0
                    }) * derivative;
                    if c.vm_enabled
                        && ((value == c.threshold_receive || value == -c.threshold_post)
                            && *derivative != 0.0
                            || ((transfer == c.mta_receive && c.mta_receive > 0.0)
                                || (-transfer == c.mta_post && c.mta_post > 0.0))
                                && dtar != dcollateral[d])
                    {
                        r.kink[d] = true;
                    }
                    if transfer_active || continuous_tie {
                        dcollateral[d] = dtar;
                    }
                }
                if k + 1 >= p.config.horizon_times.len() {
                    continue;
                }
                let end = p.mark_indices[p.report_indices[k + 1]];
                let dt = p.config.horizon_times[k + 1] - p.config.horizon_times[k];
                let rate = -(outer[end].discount / df).ln() / dt;
                let cp = outer[sim + 1..=end]
                    .iter()
                    .map(|p| p.counterparty_hazard_integral)
                    .sum::<f64>()
                    / dt;
                let cp_tangent = p.cp_path_tangents[path_index][sim + 1..=end]
                    .iter()
                    .sum::<f64>()
                    / dt;
                let gamma = cp + f.own_hazard_rate;
                let funding_annuity = annuity(rate + gamma, dt);
                let credit_rate = if c.margin_period_of_risk_steps > 0 {
                    gamma
                } else {
                    rate + gamma
                };
                let credit_annuity = annuity(credit_rate, dt);
                let j = p.report_indices[k + c.margin_period_of_risk_steps];
                let close_df = outer[p.mark_indices[j]].discount;
                // Discounted closeout conserves coupons/default/redemption paid inside MPoR.
                let close = close_df * marks[j].value + (marks[j].paid_pv - marks[i].paid_pv);
                let bplus = close - collateral * df - close_df * c.initial_margin_received;
                let bminus = -close + collateral * df - close_df * c.initial_margin_posted;
                let eplus = bplus.max(0.0);
                let eminus = bminus.max(0.0);
                let credit_weight = alive * credit_annuity;
                let cp_weight = credit_weight * cp * (1.0 - f.counterparty_recovery);
                let own_weight = credit_weight * f.own_hazard_rate * (1.0 - f.own_recovery);
                path.cva += cp_weight * eplus;
                path.dva += own_weight * eminus;
                let reusable = collateral < 0.0 || c.received_vm_reusable;
                let funding = value - if reusable { collateral } else { 0.0 };
                let funding_weight = df * alive * funding_annuity;
                path.fca += funding_weight * funding.max(0.0) * p.config.funding_borrow_spread;
                path.fba += funding_weight * (-funding).max(0.0) * p.config.funding_lend_spread;
                path.im_funding_cost +=
                    funding_weight * c.initial_margin_posted * p.config.im_funding_spread;
                if diagnostics {
                    r.unsecured += cp_weight * close.max(0.0) / np;
                    for (t, notional) in trades.iter().zip(notionals).enumerate() {
                        let (nodes, face) = notional;
                        let w = face / p.trades[t].prepared.contract().spec.spec.face_per_unit;
                        r.standalone += cp_weight
                            * (w * (close_df * nodes[j].value + nodes[j].paid_pv
                                - nodes[i].paid_pv))
                                .max(0.0)
                            / np;
                        r.gross_epe_time += dt * (w * nodes[i].value).max(0.0) / np;
                    }
                    r.net_epe_time += dt * value.max(0.0) / np;
                }
                for (d, direction) in directions.iter().enumerate() {
                    let is = |f: F| matches!(direction, LedgerDirection::Factor(x) if *x == f);
                    let dcp = if is(F::CounterpartyBaseHazard) {
                        cp_tangent
                    } else {
                        0.0
                    };
                    let down = if is(F::OwnHazardRate) { 1.0 } else { 0.0 };
                    let dgamma = dcp + down;
                    let dweight = alive
                        * (annuity_derivative(credit_rate, dt) * dgamma
                            - credit_annuity * hazard_tangent[d]);
                    let dcp_weight =
                        (1.0 - f.counterparty_recovery) * (cp * dweight + credit_weight * dcp);
                    let down_weight = (1.0 - f.own_recovery)
                        * (f.own_hazard_rate * dweight + credit_weight * down);
                    let dclose = match direction {
                        LedgerDirection::Face(t) => {
                            (close_df * trades[*t][j].value
                                + (trades[*t][j].paid_pv - trades[*t][i].paid_pv))
                                / p.trades[*t].prepared.contract().spec.spec.face_per_unit
                        }
                        _ => 0.0,
                    };
                    let db = dclose - df * dcollateral[d];
                    let dfunding = dv[d] - if reusable { dcollateral[d] } else { 0.0 };
                    r.kink[d] |= ((bplus == 0.0 || bminus == 0.0) && db != 0.0)
                        || (funding == 0.0 && dfunding != 0.0)
                        || (!c.received_vm_reusable && collateral == 0.0 && dcollateral[d] != 0.0);
                    let dw = df
                        * alive
                        * (annuity_derivative(rate + gamma, dt) * dgamma
                            - funding_annuity * hazard_tangent[d]);
                    let x = &mut tangents[d];
                    x.cva += dcp_weight * eplus + cp_weight * if bplus > 0.0 { db } else { 0.0 };
                    x.dva +=
                        down_weight * eminus + own_weight * if bminus > 0.0 { -db } else { 0.0 };
                    x.fca += p.config.funding_borrow_spread
                        * (dw * funding.max(0.0)
                            + funding_weight * if funding > 0.0 { dfunding } else { 0.0 })
                        + if is(F::BorrowFundingSpread) {
                            funding_weight * funding.max(0.0)
                        } else {
                            0.0
                        };
                    x.fba += p.config.funding_lend_spread
                        * (dw * (-funding).max(0.0)
                            + funding_weight * if funding < 0.0 { -dfunding } else { 0.0 })
                        + if is(F::LendFundingSpread) {
                            funding_weight * (-funding).max(0.0)
                        } else {
                            0.0
                        };
                    x.im_funding_cost += c.initial_margin_posted
                        * (dw * p.config.im_funding_spread
                            + if is(F::ImFundingSpread) {
                                funding_weight
                            } else {
                                0.0
                            });
                    hazard_tangent[d] += dgamma * dt;
                }
                alive *= (-gamma * dt).exp();
                if [
                    collateral,
                    value,
                    cp,
                    rate,
                    credit_weight,
                    funding_weight,
                    eplus,
                    eminus,
                ]
                .iter()
                .any(|v| !v.is_finite())
                {
                    return Err(AscotXvaError::Numerical("netting ledger overflow"));
                }
            }
            path.finish();
            if !path.finite() {
                return Err(AscotXvaError::Numerical("netting path total overflow"));
            }
            r.components = r.components.combine(path.scaled(1.0 / np), |a, b| a + b);
            r.path_components.push(path);
            for (d, mut tangent) in tangents.into_iter().enumerate() {
                tangent.finish();
                if !tangent.finite() {
                    return Err(AscotXvaError::Numerical("netting derivative overflow"));
                }
                r.derivatives[d] = r.derivatives[d].combine(tangent.scaled(1.0 / np), |a, b| a + b);
                derivative_paths[d].push(tangent);
            }
        }
        // Derive totals after averaging, while retaining whole-path combinations for SEs.
        r.components.finish();
        for x in &mut r.derivatives {
            x.finish();
        }
        r.derivative_se = derivative_paths
            .iter()
            .map(|paths| component_se(paths))
            .collect();
        if diagnostics {
            for (k, samples) in distributions.iter_mut().enumerate() {
                samples.sort_by(f64::total_cmp);
                r.pfe[k] = samples[((0.95 * np).ceil() as usize)
                    .saturating_sub(1)
                    .min(samples.len() - 1)];
            }
        }
        if !r.components.finite()
            || !(r.components.cva - r.components.dva + r.components.fva).is_finite()
            || r.derivatives.iter().any(|x| !x.finite())
            || r.derivative_se.iter().flatten().any(|x| !x.finite())
            || [r.standalone, r.unsecured, r.net_epe_time, r.gross_epe_time]
                .iter()
                .chain(&r.epe)
                .chain(&r.ene)
                .chain(&r.pfe)
                .any(|v| !v.is_finite())
        {
            return Err(AscotXvaError::Numerical("netting report overflow"));
        }
        Ok(r)
    }
}

pub fn evaluate_convertible_netting_set_xva(
    trades: &[ConvertibleNettingSetTradeSpec<'_>],
    config: &ConvertibleNettingSetXvaConfig<'_>,
) -> Result<ConvertibleNettingSetXvaReport, AscotXvaError> {
    prepare_convertible_netting_set_xva(trades, config)?.evaluate(config.mark_mode)
}

pub(super) struct NettingPolicySelection<'a> {
    pub(super) policy: Option<&'a [AscotBasis]>,
    pub(super) frozen: Option<&'a [NettingAction]>,
}
