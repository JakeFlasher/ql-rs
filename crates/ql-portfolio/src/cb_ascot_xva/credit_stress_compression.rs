use super::*;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConvertibleCreditParty {
    Own,
    Counterparty(String),
}
#[derive(Clone, Debug)]
pub enum ConvertibleCreditGradeLaw<'a> {
    Constant(u8),
    // Explicit observation grid, path-major; grades are not interpolated.
    External { grades_by_path: &'a [Vec<u8>] },
    // Proxy grade is count of cutoffs <= current observed intensity.
    IntensityBands { cutoffs: &'a [f64] },
}
#[derive(Clone, Debug)]
pub struct ConvertibleCreditDriver<'a> {
    pub party: ConvertibleCreditParty,
    pub grade_law: ConvertibleCreditGradeLaw<'a>,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ConvertibleCsaCreditTrigger {
    RatingAtOrWorse(u8),
    IntensityAtOrAbove(f64),
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleCsaThresholdStage {
    pub trigger: ConvertibleCsaCreditTrigger,
    pub threshold: f64,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleCsaThresholdSchedule {
    pub party: ConvertibleCreditParty,
    pub notice_lag_years: f64,
    pub stages: Vec<ConvertibleCsaThresholdStage>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleCsaStepDown {
    pub netting_set_id: String,
    pub receive: Option<ConvertibleCsaThresholdSchedule>,
    pub post: Option<ConvertibleCsaThresholdSchedule>,
}
pub struct ConvertibleCreditStressScenario<'a> {
    /// Observations refine simulation only, never calls or exercise rights.
    pub observation_times: &'a [f64],
    pub scenario_id: &'a str,
    pub toggle_mask: u8,
    // Matching explicit set order; includes factors, funding and native CSA grid.
    pub netting_configs: &'a [ConvertibleNettingSetXvaConfig<'a>],
    pub margin_terms: &'a [ConvertibleMarginCapitalConfig<'a>],
    pub credit_drivers: &'a [ConvertibleCreditDriver<'a>],
    pub step_downs: &'a [ConvertibleCsaStepDown],
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleCreditSetProfile {
    pub netting_set_id: String,
    pub times: Vec<f64>,
    pub expected_receive_threshold: Vec<f64>,
    pub expected_post_threshold: Vec<f64>,
    /// Signed VM (negative means posted).
    pub expected_vm_received: Vec<f64>,
    pub expected_vm_transfer: Vec<f64>,
    pub expected_negative_exposure: Vec<f64>,
    pub expected_posted_im: Vec<f64>,
    pub expected_received_im: Vec<f64>,
    pub expected_capital: Vec<f64>,
    pub expected_positive_exposure: Vec<f64>,
    // Stage-major, then native node; events are latched probabilities.
    pub receive_stage_probability: Vec<Vec<f64>>,
    pub post_stage_probability: Vec<Vec<f64>>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvertibleCreditGradeSource {
    Constant,
    External,
    IntensityProxy,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleCreditScenarioReport {
    pub scenario_id: String,
    pub toggle_mask: u8,
    pub grade_sources: Vec<(ConvertibleCreditParty, ConvertibleCreditGradeSource)>,
    pub step_downs: Vec<ConvertibleCsaStepDown>,
    pub baseline: ConvertibleMarginRiskValues,
    pub proposed: ConvertibleMarginRiskValues,
    pub incremental: ConvertibleMarginRiskValues,
    pub baseline_profiles: Vec<ConvertibleCreditSetProfile>,
    pub proposed_profiles: Vec<ConvertibleCreditSetProfile>,
    pub incremental_standard_error: Option<[f64; 10]>,
    // Each channel is incremental spot gamma, cash / spot-unit^2.
    pub incremental_spot_gammas: Vec<(String, ConvertibleRiskChannel)>,
    pub gamma_standard_errors: Vec<(String, Option<[f64; 10]>)>,
    pub selected_equities: Vec<(String, String)>,
    pub proposed_set_values: Vec<(String, ConvertibleMarginRiskValues)>,
    pub proposed_spot_gammas: Vec<(String, ConvertibleRiskChannel)>,
    pub proposed_sensitivities: Vec<(String, Vec<ConvertibleMarginSensitivity>)>,
    pub parameter_response_sources: Vec<(String, Vec<ParameterResponseSource>)>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvertibleStressSwitch {
    WrongWayRisk,
    CsaStepDown,
    InitialMargin,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleStressAttribution {
    pub switch: ConvertibleStressSwitch,
    pub baseline: ConvertibleMarginRiskValues,
    pub proposed: ConvertibleMarginRiskValues,
    pub incremental: ConvertibleMarginRiskValues,
    pub incremental_standard_error: Option<[f64; 10]>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleCreditStressReport {
    // Mask-zero legal books for atomic desk and original-capacity validation.
    pub bases: Vec<std::sync::Arc<ConvertibleNettingSetMarginRiskReport>>,
    pub scenarios: Vec<ConvertibleCreditScenarioReport>,
    pub attributions: Vec<ConvertibleStressAttribution>,
    pub baseline_stress_change: ConvertibleMarginRiskValues,
    pub proposed_stress_change: ConvertibleMarginRiskValues,
    pub incremental_stress_change: ConvertibleMarginRiskValues,
    pub work: ConvertibleMarginWork,
    pub unwinds: Vec<ConvertibleUnwindInstruction>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleUnwindInstruction {
    pub netting_set_id: String,
    pub trade_id: String,
    // Same sign as original held face; resulting movement is its negative.
    pub signed_face_removed: f64,
    // Signed immediate cash received; positive means received by the desk.
    pub settlement_cash: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ConvertibleStressLimitMetric {
    TotalXvaCost,
    PostedIm { time: f64 },
    SpotGammaTotalXva { equity_id: String },
    GrossFace,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleStressLimit {
    pub id: String,
    pub scenario_id: String,
    // None means portfolio; profile times must be explicitly available.
    pub netting_set_id: Option<String>,
    pub metric: ConvertibleStressLimitMetric,
    pub lower: Option<f64>,
    pub upper: Option<f64>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleCompressionLeg {
    pub netting_set_id: String,
    pub trade_id: String,
    pub face_per_lot: f64,
    pub max_removed_lots: u64,
    // Cash per positive face; multiply by signed removed face for settlement.
    pub cash_price_per_face: f64,
    pub execution: ConvertibleHedgeExecutionCost,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleCompressionGroup {
    pub id: String,
    pub leg_indices: Vec<usize>,
    // Enforce exactly matched signed net removals for equivalent claims.
    pub preserve_net_claim: bool,
}
pub struct ConvertibleCompressionRequest<'a> {
    pub legs: &'a [ConvertibleCompressionLeg],
    pub groups: &'a [ConvertibleCompressionGroup],
    pub limits: &'a [ConvertibleStressLimit],
    pub scenario_weights: &'a [(String, f64)],
    pub max_evaluations: usize,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleCompressionReport {
    pub legs: Vec<ConvertibleCompressionLeg>,
    pub groups: Vec<ConvertibleCompressionGroup>,
    pub requested_limits: Vec<ConvertibleStressLimit>,
    pub scenario_weights: Vec<(String, f64)>,
    pub max_evaluations: usize,
    pub status: HedgeSearchStatus,
    pub selected_removed_lots: Option<Vec<u64>>,
    pub selected_unwinds: Vec<ConvertibleUnwindInstruction>,
    pub selected_stress: Option<ConvertibleCreditStressReport>,
    pub execution_cost: Option<f64>,
    pub settlement_cash: Option<f64>,
    pub objective: Option<f64>,
    pub capacity_slack_by_leg: Vec<f64>,
    pub limits: Vec<ConvertiblePreDealLimitResult>,
    pub evaluated_points: usize,
    pub feasible_points: usize,
    pub total_points: usize,
    pub work: ConvertibleMarginWork,
}

#[derive(Clone, Debug)]
pub(super) struct CreditThresholdHistory {
    pub(super) thresholds: Vec<Vec<[f64; 2]>>,
    pub(super) stages: Vec<Vec<[usize; 2]>>,
    pub(super) kink: Vec<bool>,
}
pub(super) struct CreditScene<'a> {
    pub(super) id: String,
    pub(super) mask: u8,
    pub(super) request_index: usize,
    pub(super) universe: PreparedConvertibleXvaRoutingUniverse<'a>,
    pub(super) margins: Vec<ConvertibleMarginCapitalConfig<'a>>,
    pub(super) sources: Vec<(ConvertibleCreditParty, ConvertibleCreditGradeSource)>,
    pub(super) step_downs: Vec<ConvertibleCsaStepDown>,
}
pub struct PreparedConvertibleCreditStressUniverse<'a> {
    pub(super) scenes: Vec<CreditScene<'a>>,
}
impl<'a> PreparedConvertibleCreditStressUniverse<'a> {
    pub fn simulation_times(&self) -> &[f64] {
        &self.scenes[0].universe.sets[0].times
    }
    pub fn netting_set(
        &self,
        toggle_mask: u8,
        netting_set_id: &str,
    ) -> Option<&PreparedConvertibleNettingSetXva<'a>> {
        self.scenes
            .iter()
            .find(|s| s.mask == toggle_mask)?
            .universe
            .sets
            .iter()
            .find(|s| s.config.csa.netting_set_id == netting_set_id)
    }
}
fn credit_schedule_valid(s: &ConvertibleCsaThresholdSchedule, initial: f64) -> bool {
    let mut threshold = initial;
    nonnegative(s.notice_lag_years)
        && s.stages
            .windows(2)
            .all(|w| match (w[0].trigger, w[1].trigger) {
                (
                    ConvertibleCsaCreditTrigger::RatingAtOrWorse(a),
                    ConvertibleCsaCreditTrigger::RatingAtOrWorse(b),
                ) => a < b,
                (
                    ConvertibleCsaCreditTrigger::IntensityAtOrAbove(a),
                    ConvertibleCsaCreditTrigger::IntensityAtOrAbove(b),
                ) => a < b,
                _ => false,
            })
        && s.stages.iter().all(|x| {
            let valid = nonnegative(x.threshold)
                && x.threshold <= threshold
                && match x.trigger {
                    ConvertibleCsaCreditTrigger::RatingAtOrWorse(_) => true,
                    ConvertibleCsaCreditTrigger::IntensityAtOrAbove(v) => nonnegative(v),
                };
            threshold = x.threshold;
            valid
        })
}
fn same_csa(
    a: &ConvertibleNettingSetCsaConfig<'_>,
    b: &ConvertibleNettingSetCsaConfig<'_>,
) -> bool {
    a.netting_set_id == b.netting_set_id
        && a.counterparty_id == b.counterparty_id
        && a.own_entity_id == b.own_entity_id
        && a.currency == b.currency
        && a.vm_enabled == b.vm_enabled
        && a.received_vm_reusable == b.received_vm_reusable
        && a.margin_period_of_risk_steps == b.margin_period_of_risk_steps
        && [
            a.threshold_receive,
            a.threshold_post,
            a.mta_receive,
            a.mta_post,
            a.coverage_receive,
            a.coverage_post,
            a.opening_vm_received,
            a.initial_margin_received,
            a.initial_margin_posted,
        ] == [
            b.threshold_receive,
            b.threshold_post,
            b.mta_receive,
            b.mta_post,
            b.coverage_receive,
            b.coverage_post,
            b.opening_vm_received,
            b.initial_margin_received,
            b.initial_margin_posted,
        ]
}
fn same_im_terms(a: &ConvertibleImAccountTerms<'_>, b: &ConvertibleImAccountTerms<'_>) -> bool {
    [
        a.opening_balance,
        a.multiplier,
        a.threshold,
        a.addon,
        a.minimum_transfer,
        a.release_time,
    ] == [
        b.opening_balance,
        b.multiplier,
        b.threshold,
        b.addon,
        b.minimum_transfer,
        b.release_time,
    ] && a.call_times == b.call_times
}
fn same_credit_drivers(
    a: &[ConvertibleCreditDriver<'_>],
    b: &[ConvertibleCreditDriver<'_>],
) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(a, b)| {
            a.party == b.party
                && match (&a.grade_law, &b.grade_law) {
                    (
                        ConvertibleCreditGradeLaw::Constant(a),
                        ConvertibleCreditGradeLaw::Constant(b),
                    ) => a == b,
                    (
                        ConvertibleCreditGradeLaw::External { grades_by_path: a },
                        ConvertibleCreditGradeLaw::External { grades_by_path: b },
                    ) => a == b,
                    (
                        ConvertibleCreditGradeLaw::IntensityBands { cutoffs: a },
                        ConvertibleCreditGradeLaw::IntensityBands { cutoffs: b },
                    ) => a == b,
                    _ => false,
                }
        })
}
fn same_margin(
    a: &ConvertibleMarginCapitalConfig<'_>,
    b: &ConvertibleMarginCapitalConfig<'_>,
    allow_im: bool,
) -> bool {
    let capital = match (&a.capital, &b.capital) {
        (
            ConvertibleCapitalRule::ExposureProxy {
                exposure_multiplier: x,
                posted_im_multiplier: y,
                floor: z,
            },
            ConvertibleCapitalRule::ExposureProxy {
                exposure_multiplier: u,
                posted_im_multiplier: v,
                floor: w,
            },
        ) => [x, y, z] == [u, v, w],
        (ConvertibleCapitalRule::Profile(x), ConvertibleCapitalRule::Profile(y)) => x == y,
        _ => false,
    };
    capital
        && a.capital_cost_rate == b.capital_cost_rate
        && a.im_funding_spread == b.im_funding_spread
        && a.factor_mapping == b.factor_mapping
        && a.ascot_risk_patches.len() == b.ascot_risk_patches.len()
        && a.ascot_risk_patches
            .iter()
            .zip(b.ascot_risk_patches)
            .all(|(x, y)| x.trade_id == y.trade_id && std::ptr::eq(x.slice, y.slice))
        && (allow_im
            || (a.im_model == b.im_model
                && same_im_terms(&a.posted, &b.posted)
                && same_im_terms(&a.received, &b.received)
                && a.funding_convention == b.funding_convention))
}
pub fn prepare_convertible_credit_stress_universe<'a>(
    books: &[Vec<ConvertibleNettingSetTradeSpec<'a>>],
    scenarios: &[ConvertibleCreditStressScenario<'a>],
) -> Result<PreparedConvertibleCreditStressUniverse<'a>, AscotXvaError> {
    use std::collections::BTreeSet;
    if books.is_empty() || books.len() > 32 || scenarios.len() != 8 {
        return Err(netting_input(
            "stress requires nonempty legal books and eight masks",
        ));
    }
    let mut ids = BTreeSet::new();
    let mut masks = BTreeSet::new();
    for s in scenarios {
        if s.scenario_id.trim().is_empty()
            || !ids.insert(s.scenario_id)
            || s.toggle_mask > 7
            || !masks.insert(s.toggle_mask)
            || s.netting_configs.len() != books.len()
            || s.margin_terms.len() != books.len()
            || s.observation_times.iter().any(|x| !nonnegative(*x))
            || s.observation_times.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(netting_input(
                "invalid stress identities/masks/grid/dimensions",
            ));
        }
    }
    let mut ordered: Vec<_> = scenarios.iter().collect();
    ordered.sort_by_key(|s| s.toggle_mask);
    let base = ordered[0];
    for s in &ordered {
        if !same_credit_drivers(s.credit_drivers, base.credit_drivers)
            || s.observation_times != base.observation_times
            || (s.toggle_mask & 2 == 0 && !s.step_downs.is_empty())
            || (s.toggle_mask & 2 != 0 && s.step_downs != ordered[2].step_downs)
        {
            return Err(netting_input(
                "inconsistent CSA switch or observation clock",
            ));
        }
        for (j, c) in s.netting_configs.iter().enumerate() {
            if s.toggle_mask & 1 == 0
                && c.factors
                    .equity_loadings
                    .values()
                    .chain(std::iter::once(&c.factors.rate_loadings))
                    .chain(c.factors.issuer_loadings.values())
                    .any(|l| {
                        l.iter()
                            .zip(&c.factors.counterparty_loadings)
                            .map(|(a, b)| a * b)
                            .sum::<f64>()
                            .abs()
                            > 1e-12
                    })
            {
                return Err(netting_input(
                    "mask-zero W law requires zero market/credit cross dependence",
                ));
            }
            let b = &base.netting_configs[j];
            let mut f = c.factors.clone();
            f.counterparty_loadings = b.factors.counterparty_loadings.clone();
            if !same_csa(&c.csa, &b.csa)
                || f != *b.factors
                || c.horizon_times != b.horizon_times
                || c.exposure_horizon_count != b.exposure_horizon_count
                || c.seed != b.seed
                || c.evaluation_paths != b.evaluation_paths
                || c.training_paths != b.training_paths
                || c.mark_mode != b.mark_mode
                || c.domain_policy != b.domain_policy
                || [
                    c.funding_borrow_spread,
                    c.funding_lend_spread,
                    c.im_funding_spread,
                ] != [
                    b.funding_borrow_spread,
                    b.funding_lend_spread,
                    b.im_funding_spread,
                ]
                || c.factors.counterparty_loadings
                    != ordered[(s.toggle_mask & 1) as usize].netting_configs[j]
                        .factors
                        .counterparty_loadings
                || !same_margin(
                    &s.margin_terms[j],
                    &ordered[(s.toggle_mask & 4) as usize].margin_terms[j],
                    false,
                )
                || !same_margin(&s.margin_terms[j], &base.margin_terms[j], true)
            {
                return Err(netting_input(
                    "non-toggled economics or marginal credit laws differ",
                ));
            }
        }
    }
    let mut common_observations = base.observation_times.to_vec();
    let last = base
        .netting_configs
        .iter()
        .flat_map(|c| c.horizon_times)
        .copied()
        .fold(0.0, f64::max);
    for scene in &ordered {
        for step in scene.step_downs {
            for schedule in [&step.receive, &step.post].into_iter().flatten() {
                common_observations.extend(
                    base.observation_times
                        .iter()
                        .map(|t| t + schedule.notice_lag_years)
                        .filter(|t| *t <= last || same_timestamp(*t, last)),
                );
            }
        }
    }
    let mut scenes = Vec::new();
    for s in ordered {
        let mut extra = common_observations.clone();
        let last = s
            .netting_configs
            .iter()
            .flat_map(|c| c.horizon_times)
            .copied()
            .fold(0.0, f64::max);
        if extra.iter().any(|t| *t > last && !same_timestamp(*t, last)) {
            return Err(netting_input("credit observation beyond prepared horizon"));
        }
        let mut set_ids = BTreeSet::new();
        for step in s.step_downs {
            let j = s
                .netting_configs
                .iter()
                .position(|c| c.csa.netting_set_id == step.netting_set_id)
                .ok_or(netting_input("unknown step-down set"))?;
            if !set_ids.insert(&step.netting_set_id) {
                return Err(netting_input("duplicate step-down set"));
            }
            let c = &s.netting_configs[j].csa;
            for (schedule, initial) in [
                (&step.receive, c.threshold_receive),
                (&step.post, c.threshold_post),
            ] {
                if let Some(schedule) = schedule {
                    if !credit_schedule_valid(schedule, initial) {
                        return Err(netting_input("invalid downgrade stages"));
                    }
                    extra.extend(
                        s.observation_times
                            .iter()
                            .map(|t| t + schedule.notice_lag_years)
                            .filter(|t| *t <= last || same_timestamp(*t, last)),
                    );
                }
            }
        }
        let sets = books
            .iter()
            .zip(s.netting_configs)
            .map(|(t, c)| prepare_convertible_netting_set_xva(t, c))
            .collect::<Result<Vec<_>, _>>()?;
        let mut universe = PreparedConvertibleXvaRoutingUniverse::with_observations(sets, &extra)?;
        let mut cp_ids: Vec<_> = universe
            .sets
            .iter()
            .map(|x| x.config.csa.counterparty_id)
            .collect();
        cp_ids.sort_unstable();
        cp_ids.dedup();
        let np = universe.sets[0].paths.len();
        let mut sources = Vec::new();
        for driver in s.credit_drivers {
            if sources.iter().any(|(p, _)| p == &driver.party)
                || matches!(&driver.party,ConvertibleCreditParty::Counterparty(id) if !cp_ids.contains(&id.as_str()))
            {
                return Err(netting_input("duplicate/unknown credit driver"));
            }
            let source = match &driver.grade_law {
                ConvertibleCreditGradeLaw::Constant(_) => ConvertibleCreditGradeSource::Constant,
                ConvertibleCreditGradeLaw::External { grades_by_path } => {
                    if grades_by_path.len() != np
                        || grades_by_path
                            .iter()
                            .any(|p| p.len() != s.observation_times.len())
                    {
                        return Err(netting_input(
                            "external grades require path-major explicit observation grid",
                        ));
                    }
                    ConvertibleCreditGradeSource::External
                }
                ConvertibleCreditGradeLaw::IntensityBands { cutoffs } => {
                    if cutoffs.len() > 255
                        || cutoffs.iter().any(|x| !nonnegative(*x))
                        || cutoffs.windows(2).any(|w| w[0] >= w[1])
                    {
                        return Err(netting_input("invalid intensity grade bands"));
                    }
                    ConvertibleCreditGradeSource::IntensityProxy
                }
            };
            sources.push((driver.party.clone(), source));
        }
        let credit = (0..np)
            .map(|p| {
                universe.sets[0]
                    .sampler
                    .sample_path_with_credit_states(
                        universe.sets[0].config.seed ^ 0x4556_414c_5541_5445,
                        p,
                        &[],
                    )
                    .map(|p| p.credit)
            })
            .collect::<Result<Vec<_>, _>>()?;
        for set in &mut universe.sets {
            let n = set.config.exposure_horizon_count;
            let c = &set.config.csa;
            let step = s
                .step_downs
                .iter()
                .find(|x| x.netting_set_id == c.netting_set_id);
            let mut history = CreditThresholdHistory {
                thresholds: vec![vec![[c.threshold_receive, c.threshold_post]; n]; np],
                stages: vec![vec![[0; 2]; n]; np],
                kink: vec![false; np],
            };
            for (side, schedule) in [
                step.and_then(|s| s.receive.as_ref()),
                step.and_then(|s| s.post.as_ref()),
            ]
            .into_iter()
            .enumerate()
            {
                let Some(schedule) = schedule else { continue };
                let driver = s
                    .credit_drivers
                    .iter()
                    .find(|d| d.party == schedule.party)
                    .ok_or(netting_input("schedule requires explicit credit driver"))?;
                for p in 0..np {
                    let mut eligibility = vec![usize::MAX; schedule.stages.len()];
                    for (o, &time) in s.observation_times.iter().enumerate() {
                        let sim = universe.time_aliases[&time.to_bits()];
                        let intensity = match &schedule.party {
                            ConvertibleCreditParty::Own => set.config.factors.own_hazard_rate,
                            ConvertibleCreditParty::Counterparty(id) => {
                                credit[p][sim].counterparty_intensities[cp_ids
                                    .binary_search(&id.as_str())
                                    .map_err(|_| netting_input("unknown credit party"))?]
                            }
                        };
                        let grade = match &driver.grade_law {
                            ConvertibleCreditGradeLaw::Constant(g) => *g,
                            ConvertibleCreditGradeLaw::External { grades_by_path } => {
                                grades_by_path[p][o]
                            }
                            ConvertibleCreditGradeLaw::IntensityBands { cutoffs } => {
                                cutoffs.partition_point(|x| *x <= intensity) as u8
                            }
                        };
                        for (j, stage) in schedule.stages.iter().enumerate() {
                            let triggered = match stage.trigger {
                                ConvertibleCsaCreditTrigger::RatingAtOrWorse(g) => grade >= g,
                                ConvertibleCsaCreditTrigger::IntensityAtOrAbove(h) => {
                                    history.kink[p] |= intensity == h;
                                    intensity >= h
                                }
                            };
                            if triggered {
                                let expiry = time + schedule.notice_lag_years;
                                let index = universe
                                    .time_aliases
                                    .get(&expiry.to_bits())
                                    .copied()
                                    .unwrap_or(usize::MAX);
                                eligibility[j] = eligibility[j].min(index);
                            }
                        }
                    }
                    for k in 0..n {
                        let stage = eligibility
                            .iter()
                            .enumerate()
                            .filter(|(_, t)| {
                                **t <= universe.time_aliases[&set.config.horizon_times[k].to_bits()]
                            })
                            .map(|(j, _)| j + 1)
                            .max()
                            .unwrap_or(0);
                        history.stages[p][k][side] = stage;
                        if stage > 0 {
                            history.thresholds[p][k][side] = schedule.stages[stage - 1].threshold;
                        }
                    }
                }
            }
            set.credit_history = Some(history);
        }
        scenes.push(CreditScene {
            id: s.scenario_id.into(),
            mask: s.toggle_mask,
            request_index: scenarios
                .iter()
                .position(|x| x.toggle_mask == s.toggle_mask)
                .unwrap(),
            universe,
            margins: s.margin_terms.to_vec(),
            sources,
            step_downs: s.step_downs.to_vec(),
        });
    }
    Ok(PreparedConvertibleCreditStressUniverse { scenes })
}

pub(super) type StressDual = ql_ad::Dual2<4>;
// Four first lanes and the selected spot second lane; no unused mixed Hessians.
pub(super) type PositionTape<T> = Vec<Vec<LedgerNode<T>>>;
pub(super) type StressTape = PositionTape<MarginDual<5>>;
pub(super) struct StressSetCache {
    pub(super) config: OwnedMarginConfig,
    pub(super) risk: NettingXvaRiskConfig,
    pub(super) laws: Vec<MarginPathLaw>,
    pub(super) slots: Vec<Option<usize>>,
    pub(super) units: Vec<std::sync::Arc<StressTape>>,
    pub(super) baseline: std::sync::Arc<LedgerRun<StressDual>>,
    pub(super) report: std::sync::Arc<ConvertibleNettingSetMarginRiskReport>,
    pub(super) equity: String,
    pub(super) spot: f64,
    pub(super) supported: Vec<bool>,
    pub(super) sources: Vec<ParameterResponseSource>,
}
pub struct PreparedConvertibleCreditStressCache<'u, 'a> {
    pub(super) universe: &'u PreparedConvertibleCreditStressUniverse<'a>,
    pub(super) sets: Vec<Vec<StressSetCache>>,
}
pub(super) fn same_unit_responses(cfg: &OwnedMarginConfig, a: &str, b: &str) -> bool {
    !cfg.settlement_cash
        .iter()
        .any(|c| c.binding.trade_id == a || c.binding.trade_id == b)
        && cfg.responses.iter().filter(|r| r.trade_id == a).count()
            == cfg.responses.iter().filter(|r| r.trade_id == b).count()
        && cfg.responses.iter().filter(|r| r.trade_id == a).all(|r| {
            cfg.responses.iter().any(|s| {
                s.trade_id == b && r.factor == s.factor && r.lane == s.lane && r.patch == s.patch
            })
        })
}
fn compact_stress(tape: &[Vec<MarginNode<MARGIN_LANES>>]) -> StressTape {
    tape.iter()
        .map(|p| {
            p.iter()
                .map(|n| {
                    let lift = |x: MarginDual<MARGIN_LANES>, second: f64| {
                        MarginDual::<5>::jet(
                            x.val,
                            |d| if d == 4 { second } else { x.d[d] },
                            |_, _| 0.0,
                        )
                    };
                    LedgerNode {
                        value: lift(n.value, n.cash_second.first().map_or(0.0, |s| s[0])),
                        paid: lift(n.paid, n.cash_second.first().map_or(0.0, |s| s[1])),
                        factors: n
                            .factors
                            .iter()
                            .enumerate()
                            .map(|(i, x)| lift(*x, n.factor_second.first().map_or(0.0, |s| s[i])))
                            .collect(),
                        cash_second: Vec::new(),
                        factor_second: Vec::new(),
                        kink: n.kink,
                    }
                })
                .collect()
        })
        .collect()
}
// Separate first-order replay from the one admitted market curvature. This
// avoids calculating fifteen unused mixed Hessians at every norm/account node.
fn run_stress(
    owner: &PreparedConvertibleNettingSetXva<'_>,
    tape: &StressTape,
    cfg: &OwnedMarginConfig,
    risk: &NettingXvaRiskConfig,
    laws: &[MarginPathLaw],
    slots: &[Option<usize>],
) -> Result<LedgerRun<StressDual>, AscotXvaError> {
    let first_tape: Vec<Vec<LedgerNode<MarginDual<4>>>> = tape
        .iter()
        .map(|p| {
            p.iter()
                .map(|n| {
                    let lift =
                        |x: MarginDual<5>| MarginDual::<4>::jet(x.val, |d| x.d[d], |_, _| 0.0);
                    LedgerNode {
                        value: lift(n.value),
                        paid: lift(n.paid),
                        factors: n.factors.iter().map(|x| lift(*x)).collect(),
                        cash_second: Vec::new(),
                        factor_second: Vec::new(),
                        kink: n.kink,
                    }
                })
                .collect()
        })
        .collect();
    let first = owner.run_margin(&first_tape, cfg, risk, laws, slots, true)?;
    let gamma_tape: Vec<Vec<LedgerNode<ql_ad::Dual2<1>>>> = tape
        .iter()
        .map(|p| {
            p.iter()
                .map(|n| {
                    let lift =
                        |x: MarginDual<5>| ql_ad::Dual2::<1>::jet(x.val, |_| x.d[0], |_, _| x.d[4]);
                    LedgerNode {
                        value: lift(n.value),
                        paid: lift(n.paid),
                        factors: n.factors.iter().map(|x| lift(*x)).collect(),
                        cash_second: Vec::new(),
                        factor_second: Vec::new(),
                        kink: n.kink,
                    }
                })
                .collect()
        })
        .collect();
    let gamma_risk = NettingXvaRiskConfig {
        factors: vec![risk.factors[0].clone()],
        scope: risk.scope,
        include_trade_marginals: false,
        include_removals: false,
    };
    let gamma = owner.run_margin(&gamma_tape, cfg, &gamma_risk, laws, &slots[..1], false)?;
    let mut paths = Vec::with_capacity(first.paths.len());
    for (a, b) in first.paths.iter().zip(&gamma.paths) {
        if a.iter().zip(b).any(|(a, b)| !netting_near(a.val, b.val)) {
            return Err(AscotXvaError::Numerical(
                "stress first/second primal replay mismatch",
            ));
        }
        paths.push(std::array::from_fn(|i| {
            StressDual::jet(
                a[i].val,
                |d| a[i].d[d],
                |j, k| if j == 0 && k == 0 { b[i].d2[0][0] } else { 0.0 },
            )
        }));
    }
    Ok(LedgerRun {
        paths,
        profiles: first.profiles,
        pfe: first.pfe,
        vm: first.vm,
        vm_transfer: first.vm_transfer,
        kink: first.kink || gamma.kink,
    })
}
pub fn prepare_convertible_credit_stress_cache<'u, 'a>(
    universe: &'u PreparedConvertibleCreditStressUniverse<'a>,
    greek_requests: &[Vec<ConvertibleGreekPreparationOrder3<'_>>],
) -> Result<PreparedConvertibleCreditStressCache<'u, 'a>, AscotXvaError> {
    if greek_requests.len() != 8 {
        return Err(netting_input(
            "stress Greek requests follow the input scenario order",
        ));
    }
    let mut scenes = Vec::new();
    let mut storage = 0usize;
    for scene in &universe.scenes {
        let requests = &greek_requests[scene.request_index];
        if requests.len() != scene.universe.sets.len() {
            return Err(netting_input("stress Greek set dimension mismatch"));
        }
        let mut sets = Vec::new();
        for (j, owner) in scene.universe.sets.iter().enumerate() {
            let r = &requests[j];
            let g = &r.first_order;
            if g.scope != ConvertibleGreekScope::FrozenSurrogatePathLaw
                && g.responses
                    .iter()
                    .any(|r| matches!(r.factor, NettingXvaRiskFactor::LogSpot { .. }))
            {
                return Err(netting_input("stress requires frozen initial-spot map"));
            }
            let risk = NettingXvaRiskConfig {
                factors: vec![
                    NettingXvaRiskFactor::LogSpot {
                        equity_id: g.equity_id.into(),
                    },
                    NettingXvaRiskFactor::EquityFlatVolatility {
                        equity_id: g.equity_id.into(),
                    },
                    NettingXvaRiskFactor::DomesticParallelZeroRate,
                    NettingXvaRiskFactor::IssuerParallelHazard {
                        issuer_id: g.issuer_id.into(),
                    },
                ],
                scope: NettingXvaRiskScope::FrozenSurfacePathLaw,
                include_trade_marginals: false,
                include_removals: false,
            };
            let base = owner.prepare_margin_cache(&scene.margins[j], &risk)?;
            let greek = prepare_convertible_xva_greek_cache_order3(&base, r)?;
            let data = greek.data;
            let tape = compact_stress(&data.tape);
            let baseline = run_stress(owner, &tape, &data.config, &risk, &data.laws, &data.slots)?;
            let mut units: Vec<std::sync::Arc<StressTape>> = Vec::new();
            for (i, t) in owner.trades.iter().enumerate() {
                if let Some(old) = owner.trades[..i].iter().position(|u| {
                    u.issuer_id == t.issuer_id
                        && u.equity_id == t.equity_id
                        && u.prepared.contract() == t.prepared.contract()
                        && u.payoff == t.payoff
                        && std::ptr::eq(u.surface, t.surface)
                        && same_unit_responses(&data.config, t.trade_id, u.trade_id)
                        && !matches!(t.payoff, ConvertibleExposurePayoff::Ascot { .. })
                }) {
                    units.push(units[old].clone());
                    continue;
                }
                storage = storage
                    .checked_add(
                        owner.paths.len()
                            * owner.mark_indices.len()
                            * (data.config.mapping.len() + 2)
                            * 6,
                    )
                    .ok_or(netting_input("stress unit workspace overflow"))?;
                if storage > 32_000_000 {
                    return Err(netting_input("stress unit workspace exceeds bound"));
                }
                let unit = (0..owner.paths.len())
                    .map(|p| {
                        owner.margin_unit_path(
                            &owner.trade_view(i),
                            p,
                            &owner.policy[i],
                            Some(&owner.actions[p][i]),
                            &data.config,
                            MarginPathRisk {
                                law: &data.laws[p],
                                slots: &data.slots,
                                work: &mut ConvertibleMarginWork::default(),
                            },
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                units.push(std::sync::Arc::new(compact_stress(&unit)));
            }
            let sources = if g.scope == ConvertibleGreekScope::FrozenSurrogatePathLaw {
                vec![ParameterResponseSource::FrozenSurfaceMap]
            } else {
                data.config
                    .responses
                    .iter()
                    .map(|r| r.patch.source)
                    .chain(
                        data.config
                            .settlement_cash
                            .iter()
                            .flat_map(|c| c.paths.iter().flatten())
                            .flat_map(|r| &r.parameter_tangents)
                            .map(|t| t.source),
                    )
                    .fold(Vec::new(), |mut v, x| {
                        if !v.contains(&x) {
                            v.push(x)
                        }
                        v
                    })
            };
            sets.push(StressSetCache {
                config: data.config,
                risk,
                laws: data.laws,
                slots: data.slots,
                units,
                baseline: std::sync::Arc::new(baseline),
                report: data.report,
                equity: g.equity_id.into(),
                spot: greek.spot,
                supported: data.supported,
                sources,
            });
        }
        scenes.push(sets);
    }
    Ok(PreparedConvertibleCreditStressCache {
        universe,
        sets: scenes,
    })
}
fn credit_profile(
    owner: &PreparedConvertibleNettingSetXva<'_>,
    scene: &CreditScene<'_>,
    run: &LedgerRun<StressDual>,
) -> ConvertibleCreditSetProfile {
    let c = &owner.config.csa;
    let n = owner.config.exposure_horizon_count;
    let h = owner.credit_history.as_ref().unwrap();
    let np = h.thresholds.len() as f64;
    let step = scene
        .step_downs
        .iter()
        .find(|s| s.netting_set_id == c.netting_set_id);
    let probabilities = |side: usize, count: usize| {
        (0..count)
            .map(|j| {
                (0..n)
                    .map(|k| h.stages.iter().filter(|p| p[k][side] > j).count() as f64 / np)
                    .collect()
            })
            .collect()
    };
    ConvertibleCreditSetProfile {
        netting_set_id: c.netting_set_id.into(),
        times: owner.config.horizon_times[..n].to_vec(),
        expected_receive_threshold: (0..n)
            .map(|k| h.thresholds.iter().map(|p| p[k][0] / np).sum())
            .collect(),
        expected_post_threshold: (0..n)
            .map(|k| h.thresholds.iter().map(|p| p[k][1] / np).sum())
            .collect(),
        expected_vm_received: run.vm.clone(),
        expected_vm_transfer: run.vm_transfer.clone(),
        expected_posted_im: run.profiles[0].clone(),
        expected_received_im: run.profiles[1].clone(),
        expected_capital: run.profiles[2].clone(),
        expected_positive_exposure: run.profiles[3].clone(),
        expected_negative_exposure: run.profiles[4].clone(),
        receive_stage_probability: probabilities(
            0,
            step.and_then(|s| s.receive.as_ref())
                .map_or(0, |s| s.stages.len()),
        ),
        post_stage_probability: probabilities(
            1,
            step.and_then(|s| s.post.as_ref())
                .map_or(0, |s| s.stages.len()),
        ),
    }
}
pub(super) fn stress_status(
    owner: &PreparedConvertibleNettingSetXva<'_>,
    c: &OwnedMarginConfig,
    kink: bool,
) -> RiskChannelStatus {
    if kink {
        RiskChannelStatus::AtKink
    } else if owner.config.csa.mta_receive > 0.0
        || owner.config.csa.mta_post > 0.0
        || c.posted.mta > 0.0
        || c.received.mta > 0.0
    {
        RiskChannelStatus::BranchLocalMta
    } else {
        RiskChannelStatus::Smooth
    }
}
pub(super) fn sum_values(
    values: impl IntoIterator<Item = ConvertibleMarginRiskValues>,
) -> ConvertibleMarginRiskValues {
    let mut out = [0.0; 10];
    for v in values {
        for (a, b) in out.iter_mut().zip(v.components()) {
            *a += b;
        }
    }
    ConvertibleMarginRiskValues::from_array(out)
}
// Keep each split until subtracting the original source. Even a rounded
// sum equal to the face can leave a balance or exceed capacity.
#[derive(Clone, Default)]
pub(super) struct FaceOrders {
    pub(super) total: f64,
    splits: Vec<f64>,
}
impl FaceOrders {
    pub(super) fn add(&mut self, face: f64) {
        if face == 0. {
            return;
        }
        if self.total != 0. || !self.splits.is_empty() {
            if self.splits.is_empty() {
                self.splits.push(self.total);
            }
            self.splits.push(face);
        }
        self.total += face;
    }
    pub(super) fn remaining(&self, original: f64, receipts: &[f64]) -> f64 {
        if self.splits.is_empty() && receipts.is_empty() {
            return original - self.total;
        }
        let removed = if self.splits.is_empty() {
            std::slice::from_ref(&self.total)
        } else {
            &self.splits
        };
        face_sum(
            std::iter::once(original)
                .chain(removed.iter().map(|f| -f))
                .chain(receipts.iter().copied()),
        )
    }
    fn fits(&self, original: f64) -> bool {
        // Retain first-error ordering without resumming a long prefix
        // that is well within capacity. All orders have the same sign.
        let margin = original.abs() - self.total.abs();
        if self.splits.is_empty()
            || margin.abs() > original.abs() * (self.splits.len() as f64 * f64::EPSILON)
        {
            margin >= 0.
        } else {
            self.remaining(original, &[]) * original.signum() >= 0.
        }
    }
}

pub(super) fn empty_orders(original: &[Vec<f64>]) -> Vec<Vec<FaceOrders>> {
    original
        .iter()
        .map(|r| vec![FaceOrders::default(); r.len()])
        .collect()
}

pub(super) fn retained_positions(
    orders: &[Vec<FaceOrders>],
    original: &[Vec<f64>],
) -> (Vec<Vec<f64>>, bool) {
    let mut feasible = true;
    let remaining = orders
        .iter()
        .zip(original)
        .map(|(row, base)| {
            row.iter()
                .zip(base)
                .map(|(orders, &face)| {
                    let left = orders.remaining(face, &[]);
                    feasible &= left * face.signum() >= 0.;
                    left
                })
                .collect()
        })
        .collect();
    (remaining, feasible)
}

pub(super) fn stress_remaining(
    bases: &[std::sync::Arc<ConvertibleNettingSetMarginRiskReport>],
    unwinds: &[ConvertibleUnwindInstruction],
) -> Result<Vec<Vec<f64>>, AscotXvaError> {
    let original = bases
        .iter()
        .map(|b| {
            b.xva_risk
                .trade_bindings
                .iter()
                .map(|t| t.signed_face_notional)
                .collect()
        })
        .collect::<Vec<_>>();
    let mut orders = empty_orders(&original);
    for u in unwinds {
        let j = bases
            .iter()
            .position(|b| b.xva_risk.base.netting_set_id == u.netting_set_id)
            .ok_or(netting_input("unknown unwind set"))?;
        let i = bases[j]
            .xva_risk
            .trade_bindings
            .iter()
            .position(|t| t.trade_id == u.trade_id)
            .ok_or(netting_input("unknown unwind source"))?;
        let original = original[j][i];
        if !u.signed_face_removed.is_finite()
            || !u.settlement_cash.is_finite()
            || (u.signed_face_removed != 0.0 && u.signed_face_removed.signum() != original.signum())
            || (u.signed_face_removed == 0.0 && u.settlement_cash != 0.0)
        {
            return Err(netting_input("invalid signed unwind cash/face"));
        }
        let source = &mut orders[j][i];
        source.add(u.signed_face_removed);
        if !source.fits(original) {
            return Err(netting_input("original source capacity exceeded"));
        }
    }
    Ok(retained_positions(&orders, &original).0)
}

pub(super) fn positions_unchanged(
    owner: &PreparedConvertibleNettingSetXva<'_>,
    remaining: &[f64],
) -> bool {
    owner
        .trades
        .iter()
        .zip(remaining)
        .all(|(t, &q)| t.signed_face_notional == q)
}

// Rebuild changed rows in the original trade order. Subtracting from an
// aggregated tape can lose the remaining cash and keep a closed trade's kink.
pub(super) fn position_tape<T: SensitivityImScalar>(
    owner: &PreparedConvertibleNettingSetXva<'_>,
    factors: usize,
    units: &[std::sync::Arc<PositionTape<T>>],
    remaining: impl Iterator<Item = f64>,
) -> PositionTape<T> {
    let mut tape =
        vec![vec![LedgerNode::zero(factors); owner.mark_indices.len()]; owner.paths.len()];
    for ((trade, unit), face) in owner.trades.iter().zip(units).zip(remaining) {
        let w = T::from_f64(face / trade.prepared.contract().spec.spec.face_per_unit);
        for (p, u) in tape.iter_mut().zip(unit.iter()) {
            for (a, u) in p.iter_mut().zip(u) {
                a.add_scaled(u, w);
            }
        }
    }
    tape
}

type StressMemo =
    std::collections::BTreeMap<(usize, usize, Vec<u64>), std::sync::Arc<LedgerRun<StressDual>>>;
fn stress_run(
    cache: &PreparedConvertibleCreditStressCache<'_, '_>,
    s: usize,
    j: usize,
    remaining: &[f64],
    mut memo: Option<&mut StressMemo>,
    work: &mut ConvertibleMarginWork,
) -> Result<std::sync::Arc<LedgerRun<StressDual>>, AscotXvaError> {
    let node = &cache.sets[s][j];
    let owner = &cache.universe.scenes[s].universe.sets[j];
    let np = node.baseline.paths.len();
    let key = (s, j, remaining.iter().map(|f| f.to_bits()).collect());
    let cached = memo.as_ref().and_then(|m| m.get(&key)).cloned();
    let run = if let Some(hit) = cached {
        hit
    } else if positions_unchanged(owner, remaining) {
        node.baseline.clone()
    } else {
        let tape = position_tape(
            owner,
            node.config.mapping.len(),
            &node.units,
            remaining.iter().copied(),
        );
        work.ledger_sweeps += 2;
        let run = std::sync::Arc::new(run_stress(
            owner,
            &tape,
            &node.config,
            &node.risk,
            &node.laws,
            &node.slots,
        )?);
        if let Some(m) = memo.as_mut()
            && (m.len() + 1).saturating_mul(np).saturating_mul(210) < 32_000_000
        {
            m.insert(key, run.clone());
        }
        run
    };
    Ok(run)
}
pub fn evaluate_convertible_credit_stress_attribution(
    cache: &PreparedConvertibleCreditStressCache<'_, '_>,
    unwinds: &[ConvertibleUnwindInstruction],
) -> Result<ConvertibleCreditStressReport, AscotXvaError> {
    evaluate_stress(cache, unwinds, None)
}
type StressPath = [[f64; 10]; 2];
type StressStatistics = ([ConvertibleMarginRiskValues; 3], Option<[f64; 10]>);

// Baseline, proposed and pathwise difference use the same path order.
// The standard error comes from paired differences.
fn stress_statistics(n: usize, mut path: impl FnMut(usize) -> StressPath) -> StressStatistics {
    let mut means = [[-0.; 10]; 2];
    let (change, se) = row_statistics(n, |p| {
        let row = path(p);
        for (mean, values) in means.iter_mut().zip(row) {
            for (dst, x) in mean.iter_mut().zip(values) {
                *dst += x / n as f64;
            }
        }
        std::array::from_fn(|k| row[1][k] - row[0][k])
    });
    let [base, proposed] = means.map(ConvertibleMarginRiskValues::from_array);
    ([base, proposed, change], se)
}

fn stress_gammas(node: &StressSetCache, run: &LedgerRun<StressDual>) -> StressStatistics {
    stress_statistics(run.paths.len(), |p| {
        [&*node.baseline, run]
            .map(|r| r.paths[p].map(|x| (x.d2[0][0] - x.d1[0]) / node.spot / node.spot))
    })
}

// For three switches, each predecessor set of size j receives j!(2−j)!/3!.
fn shapley_edges(bit: usize) -> impl Iterator<Item = (usize, usize, f64)> {
    let toggle = 1 << bit;
    (0..8usize).filter(move |m| m & toggle == 0).map(move |m| {
        let w = if m.count_ones() == 1 {
            1. / 6.
        } else {
            1. / 3.
        };
        (m, m | toggle, w)
    })
}

fn shapley_statistics(bit: usize, paths: &[Vec<StressPath>]) -> StressStatistics {
    stress_statistics(paths[0].len(), |p| {
        let mut row = [[0.; 10]; 2];
        for (a, b, w) in shapley_edges(bit) {
            for (side, dst) in row.iter_mut().enumerate() {
                for (k, v) in dst.iter_mut().enumerate() {
                    *v += w * (paths[b][p][side][k] - paths[a][p][side][k]);
                }
            }
        }
        row
    })
}

fn expected_shapley(
    bit: usize,
    value: impl Fn(usize) -> ConvertibleMarginRiskValues,
) -> ConvertibleMarginRiskValues {
    sum_values(shapley_edges(bit).map(|(a, b, w)| value(b).difference(value(a)).scaled(w)))
}

fn evaluate_stress(
    cache: &PreparedConvertibleCreditStressCache<'_, '_>,
    unwinds: &[ConvertibleUnwindInstruction],
    mut memo: Option<&mut StressMemo>,
) -> Result<ConvertibleCreditStressReport, AscotXvaError> {
    let bases: Vec<_> = cache.sets[0].iter().map(|s| s.report.clone()).collect();
    let remaining = stress_remaining(&bases, unwinds)?;
    let np = cache.sets[0][0].baseline.paths.len();
    let mut scenarios = Vec::new();
    let mut path_cells = Vec::new();
    let mut work = ConvertibleMarginWork::default();
    for (s, scene) in cache.universe.scenes.iter().enumerate() {
        let mut baseline_profiles = Vec::new();
        let mut proposed_profiles = Vec::new();
        let mut gammas = Vec::new();
        let mut gamma_se = Vec::new();
        let mut proposed_gammas = Vec::new();
        let mut values = Vec::new();
        let mut risks = Vec::new();
        let mut sources = Vec::new();
        let mut equities = Vec::new();
        let mut paths = vec![[[0.0; 10]; 2]; np];
        for (j, node) in cache.sets[s].iter().enumerate() {
            let owner = &scene.universe.sets[j];
            let id = owner.config.csa.netting_set_id.to_owned();
            let run = stress_run(cache, s, j, &remaining[j], memo.as_deref_mut(), &mut work)?;
            for ((out, a), b) in paths.iter_mut().zip(&node.baseline.paths).zip(&run.paths) {
                for k in 0..10 {
                    out[0][k] += a[k].val;
                    out[1][k] += b[k].val;
                }
            }
            let ([_, proposed_gamma, delta_gamma], gamma_error) = stress_gammas(node, &run);
            let status = stress_status(owner, &node.config, run.kink || node.baseline.kink);
            gammas.push((
                id.clone(),
                ConvertibleRiskChannel {
                    derivative: node.supported[0].then_some(delta_gamma),
                    status: if node.supported[0] {
                        status
                    } else {
                        RiskChannelStatus::Unavailable
                    },
                },
            ));
            proposed_gammas.push((
                id.clone(),
                ConvertibleRiskChannel {
                    derivative: node.supported[0].then_some(proposed_gamma),
                    status: if node.supported[0] {
                        stress_status(owner, &node.config, run.kink)
                    } else {
                        RiskChannelStatus::Unavailable
                    },
                },
            ));
            gamma_se.push((
                id.clone(),
                if node.supported[0] { gamma_error } else { None },
            ));
            risks.push((
                id.clone(),
                node.risk
                    .factors
                    .iter()
                    .enumerate()
                    .map(|(d, f)| ConvertibleMarginSensitivity {
                        factor: f.clone(),
                        derivative: node.supported[d].then(|| run.derivative(d)),
                        standard_error: if node.supported[d] {
                            run.se(Some(d))
                        } else {
                            None
                        },
                        status: if node.supported[d] {
                            stress_status(owner, &node.config, run.kink)
                        } else {
                            RiskChannelStatus::Unavailable
                        },
                    })
                    .collect(),
            ));
            values.push((id.clone(), run.mean()));
            equities.push((id.clone(), node.equity.clone()));
            sources.push((id, node.sources.clone()));
            baseline_profiles.push(credit_profile(owner, scene, &node.baseline));
            proposed_profiles.push(credit_profile(owner, scene, &run));
        }
        let ([baseline, proposed, incremental], incremental_standard_error) =
            stress_statistics(np, |p| paths[p]);
        scenarios.push(ConvertibleCreditScenarioReport {
            scenario_id: scene.id.clone(),
            toggle_mask: scene.mask,
            grade_sources: scene.sources.clone(),
            step_downs: scene.step_downs.clone(),
            baseline,
            proposed,
            incremental,
            baseline_profiles,
            proposed_profiles,
            incremental_standard_error,
            incremental_spot_gammas: gammas,
            gamma_standard_errors: gamma_se,
            selected_equities: equities,
            proposed_set_values: values,
            proposed_spot_gammas: proposed_gammas,
            proposed_sensitivities: risks,
            parameter_response_sources: sources,
        });
        path_cells.push(paths);
    }
    let mut attributions = Vec::new();
    for (bit, switch) in [
        ConvertibleStressSwitch::WrongWayRisk,
        ConvertibleStressSwitch::CsaStepDown,
        ConvertibleStressSwitch::InitialMargin,
    ]
    .into_iter()
    .enumerate()
    {
        let ([baseline, proposed, incremental], incremental_standard_error) =
            shapley_statistics(bit, &path_cells);
        attributions.push(ConvertibleStressAttribution {
            switch,
            baseline,
            proposed,
            incremental,
            incremental_standard_error,
        });
    }
    let report = ConvertibleCreditStressReport {
        bases,
        baseline_stress_change: scenarios[7].baseline.difference(scenarios[0].baseline),
        proposed_stress_change: scenarios[7].proposed.difference(scenarios[0].proposed),
        incremental_stress_change: scenarios[7]
            .incremental
            .difference(scenarios[0].incremental),
        scenarios,
        attributions,
        work,
        unwinds: unwinds.to_vec(),
    };
    report.validate()?;
    Ok(report)
}

pub(super) fn same_values(a: ConvertibleMarginRiskValues, b: ConvertibleMarginRiskValues) -> bool {
    a.components()
        .into_iter()
        .zip(b.components())
        .all(|(x, y)| netting_identity(x, &[y]))
}
pub(super) fn valid_se(s: Option<[f64; 10]>) -> bool {
    s.is_none_or(|s| s.into_iter().all(nonnegative))
}
fn validate_credit_profile(
    profile: &ConvertibleCreditSetProfile,
    original: &ConvertibleCreditSetProfile,
    b: &ConvertibleNettingSetMarginRiskReport,
    step: Option<&ConvertibleCsaStepDown>,
) -> Result<(), AscotXvaError> {
    let id = &b.xva_risk.base.netting_set_id;
    let len = b.xva_risk.base.horizon_times.len();
    for (side, stages, thresholds) in [
        (
            0,
            &profile.receive_stage_probability,
            &profile.expected_receive_threshold,
        ),
        (
            1,
            &profile.post_stage_probability,
            &profile.expected_post_threshold,
        ),
    ] {
        let schedule = if side == 0 {
            step.and_then(|s| s.receive.as_ref())
        } else {
            step.and_then(|s| s.post.as_ref())
        };
        let initial = if side == 0 {
            original.expected_receive_threshold.first()
        } else {
            original.expected_post_threshold.first()
        }
        .copied()
        .ok_or(netting_input("empty credit threshold grid"))?;
        if stages.len() != schedule.map_or(0, |s| s.stages.len())
            || schedule.is_some_and(|s| !credit_schedule_valid(s, initial))
            || stages.iter().any(|p| p.len() != len)
            || thresholds.len() != len
        {
            return Err(netting_input("invalid credit stage dimensions/contract"));
        }
        if let Some(schedule) = schedule {
            for k in 0..len {
                let mut threshold = initial;
                let mut previous = initial;
                for (stage, probability) in schedule.stages.iter().zip(stages) {
                    threshold += (stage.threshold - previous) * probability[k];
                    previous = stage.threshold;
                }
                if !netting_near(threshold, thresholds[k]) {
                    return Err(netting_input(
                        "effective thresholds disagree with latched stages",
                    ));
                }
            }
        }
    }
    if &profile.netting_set_id != id
        || profile.times != b.xva_risk.base.horizon_times
        || [&profile.expected_vm_received, &profile.expected_vm_transfer]
            .iter()
            .any(|p| p.len() != len || p.iter().any(|v| !v.is_finite()))
        || !valid_nonnegative_profiles(
            &[
                &profile.expected_receive_threshold,
                &profile.expected_post_threshold,
                &profile.expected_posted_im,
                &profile.expected_received_im,
                &profile.expected_capital,
                &profile.expected_positive_exposure,
                &profile.expected_negative_exposure,
            ],
            len,
        )
        || profile
            .receive_stage_probability
            .iter()
            .chain(&profile.post_stage_probability)
            .any(|p| {
                p.len() != len
                    || p.iter().any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
                    || p.windows(2).any(|w| w[0] > w[1])
            })
    {
        return Err(netting_input("invalid credit account profile"));
    }
    Ok(())
}
impl ConvertibleCreditStressReport {
    pub fn validate(&self) -> Result<(), AscotXvaError> {
        if self.bases.is_empty()
            || self.scenarios.len() != 8
            || self.attributions.len() != 3
            || !self.baseline_stress_change.valid()
            || !self.proposed_stress_change.valid()
            || !self.incremental_stress_change.valid()
        {
            return Err(netting_input("invalid credit stress dimensions/totals"));
        }
        let mut ids = std::collections::BTreeSet::new();
        for b in &self.bases {
            b.validate()?;
            if !ids.insert(&b.xva_risk.base.netting_set_id) {
                return Err(netting_input("duplicate baseline legal set"));
            }
        }
        stress_remaining(&self.bases, &self.unwinds)?;
        let mut scenario_ids = std::collections::BTreeSet::new();
        for (mask, s) in self.scenarios.iter().enumerate() {
            let n = self.bases.len();
            if s.toggle_mask as usize != mask
                || s.scenario_id.trim().is_empty()
                || !scenario_ids.insert(&s.scenario_id)
                || !s.baseline.valid()
                || !s.proposed.valid()
                || !s.incremental.valid()
                || !same_values(s.proposed.difference(s.baseline), s.incremental)
                || !valid_se(s.incremental_standard_error)
                || [
                    s.baseline_profiles.len(),
                    s.proposed_profiles.len(),
                    s.incremental_spot_gammas.len(),
                    s.proposed_spot_gammas.len(),
                    s.gamma_standard_errors.len(),
                    s.proposed_set_values.len(),
                    s.proposed_sensitivities.len(),
                    s.parameter_response_sources.len(),
                    s.selected_equities.len(),
                ]
                .iter()
                .any(|x| *x != n)
                || !same_values(
                    sum_values(s.proposed_set_values.iter().map(|x| x.1)),
                    s.proposed,
                )
            {
                return Err(netting_input(
                    "invalid stress cell/profile dimensions or financial identities",
                ));
            }
            for (j, b) in self.bases.iter().enumerate() {
                let id = &b.xva_risk.base.netting_set_id;
                for profile in [&s.baseline_profiles[j], &s.proposed_profiles[j]] {
                    validate_credit_profile(
                        profile,
                        &self.scenarios[0].baseline_profiles[j],
                        b,
                        s.step_downs.iter().find(|step| &step.netting_set_id == id),
                    )?;
                }
                for (key, g) in [&s.incremental_spot_gammas[j], &s.proposed_spot_gammas[j]] {
                    if key != id || !valid_risk_channel_status(g.derivative, g.status) {
                        return Err(netting_input("invalid stress gamma"));
                    }
                }
                if &s.gamma_standard_errors[j].0 != id
                    || !valid_se(s.gamma_standard_errors[j].1)
                    || &s.proposed_set_values[j].0 != id
                    || !s.proposed_set_values[j].1.valid()
                    || &s.proposed_sensitivities[j].0 != id
                    || &s.parameter_response_sources[j].0 != id
                    || s.parameter_response_sources[j].1.is_empty()
                    || &s.selected_equities[j].0 != id
                    || !b
                        .xva_risk
                        .trade_bindings
                        .iter()
                        .any(|t| t.equity_id == s.selected_equities[j].1)
                {
                    return Err(netting_input("invalid stress set risk binding"));
                }
                if s.proposed_sensitivities[j].1.len() != 4
                    || s.proposed_sensitivities[j]
                        .1
                        .iter()
                        .enumerate()
                        .any(|(i, r)| {
                            s.proposed_sensitivities[j].1[..i]
                                .iter()
                                .any(|a| a.factor == r.factor)
                        })
                {
                    return Err(netting_input("incomplete/duplicate proposed risk factors"));
                }
                for r in &s.proposed_sensitivities[j].1 {
                    if !valid_risk_channel_status(r.derivative, r.status)
                        || !valid_se(r.standard_error)
                    {
                        return Err(netting_input("invalid proposed first risk"));
                    }
                }
            }
        }
        if !same_values(
            sum_values(self.bases.iter().map(|b| b.values())),
            self.scenarios[0].baseline,
        ) {
            return Err(netting_input("mask-zero baseline binding mismatch"));
        }
        for (bit, a) in self.attributions.iter().enumerate() {
            if a.switch
                != [
                    ConvertibleStressSwitch::WrongWayRisk,
                    ConvertibleStressSwitch::CsaStepDown,
                    ConvertibleStressSwitch::InitialMargin,
                ][bit]
                || !a.baseline.valid()
                || !a.proposed.valid()
                || !a.incremental.valid()
                || !valid_se(a.incremental_standard_error)
            {
                return Err(netting_input("invalid Shapley channels"));
            }
            for side in 0..3 {
                let value = |s: &ConvertibleCreditScenarioReport| {
                    [s.baseline, s.proposed, s.incremental][side]
                };
                let expected = expected_shapley(bit, |m| value(&self.scenarios[m]));
                if !same_values(expected, [a.baseline, a.proposed, a.incremental][side]) {
                    return Err(netting_input("Shapley attribution mismatch"));
                }
            }
        }
        for side in 0..3 {
            let get =
                |s: &ConvertibleCreditScenarioReport| [s.baseline, s.proposed, s.incremental][side];
            let change = [
                self.baseline_stress_change,
                self.proposed_stress_change,
                self.incremental_stress_change,
            ][side];
            if !same_values(
                change,
                get(&self.scenarios[7]).difference(get(&self.scenarios[0])),
            ) || !same_values(
                change,
                sum_values(
                    self.attributions
                        .iter()
                        .map(|a| [a.baseline, a.proposed, a.incremental][side]),
                ),
            ) {
                return Err(netting_input("stress efficiency identity failed"));
            }
        }
        Ok(())
    }
}
pub(super) struct CompressionSetView<'a> {
    pub(super) value: ConvertibleMarginRiskValues,
    pub(super) posted: &'a [f64],
    pub(super) equity: &'a str,
    pub(super) gamma: ConvertibleRiskChannel,
}
pub(super) struct CompressionSceneView<'a> {
    pub(super) scenario_id: &'a str,
    pub(super) sets: Vec<CompressionSetView<'a>>,
}
fn compression_limits(
    report: &ConvertibleCreditStressReport,
    limits: &[ConvertibleStressLimit],
) -> Result<Vec<ConvertiblePreDealLimitResult>, AscotXvaError> {
    let remaining = stress_remaining(&report.bases, &report.unwinds)?;
    let scenes: Vec<_> = report
        .scenarios
        .iter()
        .map(|s| CompressionSceneView {
            scenario_id: &s.scenario_id,
            sets: (0..report.bases.len())
                .map(|j| CompressionSetView {
                    value: s.proposed_set_values[j].1,
                    posted: &s.proposed_profiles[j].expected_posted_im,
                    equity: &s.selected_equities[j].1,
                    gamma: s.proposed_spot_gammas[j].1.clone(),
                })
                .collect(),
        })
        .collect();
    compression_limits_view(&report.bases, &remaining, &scenes, limits)
}
fn compression_limits_view(
    bases: &[std::sync::Arc<ConvertibleNettingSetMarginRiskReport>],
    remaining: &[Vec<f64>],
    scenes: &[CompressionSceneView<'_>],
    limits: &[ConvertibleStressLimit],
) -> Result<Vec<ConvertiblePreDealLimitResult>, AscotXvaError> {
    limits
        .iter()
        .map(|l| {
            let s = scenes
                .iter()
                .find(|s| s.scenario_id == l.scenario_id)
                .ok_or(netting_input("unknown stress limit scenario"))?;
            let sets: Vec<_> = bases
                .iter()
                .enumerate()
                .filter(|(_, b)| {
                    l.netting_set_id
                        .as_ref()
                        .is_none_or(|id| id == &b.xva_risk.base.netting_set_id)
                })
                .map(|(j, _)| j)
                .collect();
            if sets.is_empty() {
                return Err(netting_input("unknown stress limit set"));
            }
            let value = match &l.metric {
                ConvertibleStressLimitMetric::TotalXvaCost => {
                    Some(sets.iter().map(|&j| s.sets[j].value.total_cost()).sum())
                }
                ConvertibleStressLimitMetric::PostedIm { time } => {
                    let mut v = 0.0;
                    for &j in &sets {
                        let p = &s.sets[j];
                        let k = bases[j]
                            .xva_risk
                            .base
                            .horizon_times
                            .iter()
                            .position(|t| t == time)
                            .ok_or(netting_input(
                                "IM limit requires matching explicit native calendar observations",
                            ))?;
                        v += p.posted[k];
                    }
                    Some(v)
                }
                ConvertibleStressLimitMetric::GrossFace => Some(
                    sets.iter()
                        .map(|&j| remaining[j].iter().map(|q| q.abs()).sum::<f64>())
                        .sum(),
                ),
                ConvertibleStressLimitMetric::SpotGammaTotalXva { equity_id } => {
                    if !bases
                        .iter()
                        .flat_map(|b| &b.xva_risk.trade_bindings)
                        .any(|t| &t.equity_id == equity_id)
                    {
                        return Err(netting_input("unknown gamma-limit equity"));
                    }
                    let mut v = Some(0.0);
                    for &j in &sets {
                        // Other equities do not acquire a fabricated zero gamma.
                        if bases[j]
                            .xva_risk
                            .trade_bindings
                            .iter()
                            .any(|t| &t.equity_id == equity_id)
                        {
                            if s.sets[j].equity != equity_id {
                                return Err(netting_input(
                                    "gamma limit selects an unprepared equity",
                                ));
                            }
                            let g = &s.sets[j].gamma;
                            v = v
                                .zip(
                                    g.derivative
                                        .filter(|_| g.status == RiskChannelStatus::Smooth),
                                )
                                .map(|(v, g)| v + g.total_cost());
                        }
                    }
                    v
                }
            };
            let lower_slack = value.zip(l.lower).map(|(v, l)| v - l);
            let upper_slack = value.zip(l.upper).map(|(v, u)| u - v);
            let status = if value.is_none() {
                ConvertiblePreDealLimitStatus::Unavailable
            } else if lower_slack.into_iter().chain(upper_slack).any(|s| s < 0.0) {
                ConvertiblePreDealLimitStatus::Breached
            } else {
                ConvertiblePreDealLimitStatus::Satisfied
            };
            Ok(ConvertiblePreDealLimitResult {
                id: l.id.clone(),
                baseline: None,
                augmented: value,
                incremental: value,
                lower_slack,
                upper_slack,
                status,
            })
        })
        .collect()
}
pub(super) fn compression_inputs(
    legs: &[ConvertibleCompressionLeg],
    groups: &[ConvertibleCompressionGroup],
    limits: &[ConvertibleStressLimit],
    weights: &[(String, f64)],
    budget: usize,
    scene_ids: &[String],
) -> Result<usize, AscotXvaError> {
    if legs.len() > 32 || budget == 0 || budget > 1_000_000 || weights.is_empty() {
        return Err(netting_input("invalid compression dimensions/budget"));
    }
    let mut total = 1usize;
    for l in legs {
        if l.netting_set_id.trim().is_empty()
            || l.trade_id.trim().is_empty()
            || !l.face_per_lot.is_finite()
            || l.face_per_lot <= 0.0
            || l.max_removed_lots > (1u64 << 53)
            || !l.cash_price_per_face.is_finite()
            || !l.execution.validate()
        {
            return Err(netting_input("invalid compression lot/fee"));
        }
        total = total
            .checked_mul(
                usize::try_from(l.max_removed_lots)
                    .ok()
                    .and_then(|n| n.checked_add(1))
                    .ok_or(netting_input("lot cardinality overflow"))?,
            )
            .ok_or(netting_input("lot cardinality overflow"))?;
    }
    let mut ids = std::collections::BTreeSet::new();
    for g in groups {
        if g.id.trim().is_empty()
            || !ids.insert(&g.id)
            || g.leg_indices.is_empty()
            || g.leg_indices
                .iter()
                .enumerate()
                .any(|(i, j)| *j >= legs.len() || g.leg_indices[..i].contains(j))
        {
            return Err(netting_input("invalid compression group"));
        }
    }
    ids.clear();
    for l in limits {
        if l.id.trim().is_empty()
            || !ids.insert(&l.id)
            || !scene_ids.contains(&l.scenario_id)
            || (l.lower.is_none() && l.upper.is_none())
            || l.lower.into_iter().chain(l.upper).any(|x| !x.is_finite())
            || l.lower.zip(l.upper).is_some_and(|(a, b)| a > b)
        {
            return Err(netting_input("invalid stress limit"));
        }
    }
    ids.clear();
    for (id, w) in weights {
        if !scene_ids.contains(id) || !ids.insert(id) || !nonnegative(*w) {
            return Err(netting_input("invalid objective scenario weights"));
        }
    }
    if !netting_identity(weights.iter().map(|x| x.1).sum(), &[1.0]) {
        return Err(netting_input("objective weights must sum to one"));
    }
    Ok(total)
}
// A sum of binary64 face amounts is an integer multiple of the smallest
// subnormal. Thus the exact expansion's final rounding cannot hide its sign.
fn face_sum(values: impl Iterator<Item = f64>) -> f64 {
    let one = ql_ad::ScaledJetCoeff::from_f64(1.);
    let terms = values.map(|v| (one, [v])).collect::<Vec<_>>();
    ql_ad::sum_products(&terms)
}

pub(super) fn preserves_claim(
    group: &ConvertibleCompressionGroup,
    unwinds: &[ConvertibleUnwindInstruction],
) -> bool {
    !group.preserve_net_claim
        || face_sum(
            group
                .leg_indices
                .iter()
                .map(|&i| unwinds[i].signed_face_removed),
        ) == 0.
}

fn compression_objective(
    r: &ConvertibleCreditStressReport,
    weights: &[(String, f64)],
    cash: f64,
    fees: f64,
) -> f64 {
    weights
        .iter()
        .map(|(id, w)| {
            let v = r
                .scenarios
                .iter()
                .find(|s| &s.scenario_id == id)
                .unwrap()
                .incremental;
            w * (v.total_cost() - v.clean_value)
        })
        .sum::<f64>()
        - cash
        + fees
}
pub struct PreparedConvertibleCompressionGrid<'c, 'u, 'a> {
    pub(super) cache: &'c PreparedConvertibleCreditStressCache<'u, 'a>,
    pub(super) legs: Vec<ConvertibleCompressionLeg>,
    pub(super) groups: Vec<ConvertibleCompressionGroup>,
    pub(super) limits: Vec<ConvertibleStressLimit>,
    pub(super) scenario_weights: Vec<(String, f64)>,
    pub(super) max_evaluations: usize,
    pub(super) total_points: usize,
}
pub fn prepare_convertible_compression_grid<'c, 'u, 'a>(
    cache: &'c PreparedConvertibleCreditStressCache<'u, 'a>,
    request: &ConvertibleCompressionRequest<'_>,
) -> Result<PreparedConvertibleCompressionGrid<'c, 'u, 'a>, AscotXvaError> {
    let bases: Vec<_> = cache.sets[0].iter().map(|n| n.report.clone()).collect();
    let scene_ids: Vec<_> = cache.universe.scenes.iter().map(|s| s.id.clone()).collect();
    let total = compression_inputs(
        request.legs,
        request.groups,
        request.limits,
        request.scenario_weights,
        request.max_evaluations,
        &scene_ids,
    )?;
    let bindings = request
        .legs
        .iter()
        .map(|l| {
            let b = bases
                .iter()
                .find(|b| b.xva_risk.base.netting_set_id == l.netting_set_id)
                .ok_or(netting_input("unknown compression set"))?;
            b.xva_risk
                .trade_bindings
                .iter()
                .find(|t| t.trade_id == l.trade_id)
                .ok_or(netting_input("unknown compression source"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    for g in request.groups.iter().filter(|g| g.preserve_net_claim) {
        let a = bindings[g.leg_indices[0]];
        if g.leg_indices.iter().any(|&i| {
            let b = bindings[i];
            a.contract != b.contract
                || a.market != b.market
                || a.model != b.model
                || a.payoff != b.payoff
                || a.issuer_id != b.issuer_id
                || a.equity_id != b.equity_id
        }) {
            return Err(netting_input(
                "compression group requires equivalent typed claims",
            ));
        }
    }
    Ok(PreparedConvertibleCompressionGrid {
        cache,
        legs: request.legs.to_vec(),
        groups: request.groups.to_vec(),
        limits: request.limits.to_vec(),
        scenario_weights: request.scenario_weights.to_vec(),
        max_evaluations: request.max_evaluations,
        total_points: total,
    })
}
pub fn solve_convertible_portfolio_compression_and_unwind(
    cache: &PreparedConvertibleCreditStressCache<'_, '_>,
    request: &ConvertibleCompressionRequest<'_>,
) -> Result<ConvertibleCompressionReport, AscotXvaError> {
    solve_compression(
        &prepare_convertible_compression_grid(cache, request)?,
        false,
    )
}
pub fn solve_convertible_compression_grid_exact(
    grid: &PreparedConvertibleCompressionGrid<'_, '_, '_>,
) -> Result<ConvertibleCompressionReport, AscotXvaError> {
    solve_compression(grid, true)
}
fn solve_compression(
    grid: &PreparedConvertibleCompressionGrid<'_, '_, '_>,
    score_first: bool,
) -> Result<ConvertibleCompressionReport, AscotXvaError> {
    let cache = grid.cache;
    let request = ConvertibleCompressionRequest {
        legs: &grid.legs,
        groups: &grid.groups,
        limits: &grid.limits,
        scenario_weights: &grid.scenario_weights,
        max_evaluations: grid.max_evaluations,
    };
    let total = grid.total_points;
    let bases: Vec<_> = cache.sets[0].iter().map(|n| n.report.clone()).collect();
    let bindings: Vec<_> = request
        .legs
        .iter()
        .map(|l| {
            bases
                .iter()
                .find(|b| b.xva_risk.base.netting_set_id == l.netting_set_id)
                .unwrap()
                .xva_risk
                .trade_bindings
                .iter()
                .find(|t| t.trade_id == l.trade_id)
                .unwrap()
        })
        .collect();
    let mut out = ConvertibleCompressionReport {
        legs: request.legs.to_vec(),
        groups: request.groups.to_vec(),
        requested_limits: request.limits.to_vec(),
        scenario_weights: request.scenario_weights.to_vec(),
        max_evaluations: request.max_evaluations,
        status: HedgeSearchStatus::InfeasibleGrid,
        selected_removed_lots: None,
        selected_unwinds: Vec::new(),
        selected_stress: None,
        execution_cost: None,
        settlement_cash: None,
        objective: None,
        capacity_slack_by_leg: Vec::new(),
        limits: Vec::new(),
        evaluated_points: 0,
        feasible_points: 0,
        total_points: total,
        work: Default::default(),
    };
    let mut memo = StressMemo::new();
    let mut best_gross = 0.0;
    let mut scores = score_first.then(|| CompressionScores::new(cache));
    for index in 0..total.min(request.max_evaluations) {
        out.evaluated_points += 1;
        let mut index = index;
        let mut lots = vec![0u64; request.legs.len()];
        for j in (0..lots.len()).rev() {
            let n = request.legs[j].max_removed_lots + 1;
            lots[j] = index as u64 % n;
            index /= n as usize;
        }
        let mut cash = 0.0;
        let mut fees = 0.0;
        let mut gross = 0.0;
        let unwinds: Vec<_> = lots
            .iter()
            .zip(request.legs)
            .zip(&bindings)
            .map(|((&n, l), b)| {
                let face = n as f64 * l.face_per_lot * b.signed_face_notional.signum();
                let proceeds = face * l.cash_price_per_face;
                cash += proceeds;
                fees += l.execution.at(-face);
                gross += face.abs();
                ConvertibleUnwindInstruction {
                    netting_set_id: l.netting_set_id.clone(),
                    trade_id: l.trade_id.clone(),
                    signed_face_removed: face,
                    settlement_cash: proceeds,
                }
            })
            .collect();
        if [cash, fees, gross].iter().any(|v| !v.is_finite()) {
            return Err(netting_input("compression quantity/cash overflow"));
        }
        let Ok(remaining) = stress_remaining(&bases, &unwinds) else {
            continue;
        };
        if request.groups.iter().any(|g| !preserves_claim(g, &unwinds)) {
            continue;
        }
        let (stress, limits, incremental) = if score_first {
            let (limits, incremental) = scores.as_mut().unwrap().evaluate(
                cache,
                &bases,
                &remaining,
                request.limits,
                &mut memo,
                &mut out.work,
            )?;
            (None, limits, incremental)
        } else {
            let stress = evaluate_stress(cache, &unwinds, Some(&mut memo))?;
            out.work.ledger_sweeps += stress.work.ledger_sweeps;
            let limits = compression_limits(&stress, request.limits)?;
            let incremental = std::array::from_fn(|i| stress.scenarios[i].incremental);
            (Some(stress), limits, incremental)
        };
        if limits
            .iter()
            .any(|l| l.status != ConvertiblePreDealLimitStatus::Satisfied)
        {
            continue;
        }
        out.feasible_points += 1;
        let objective = request
            .scenario_weights
            .iter()
            .map(|(id, w)| {
                let i = cache
                    .universe
                    .scenes
                    .iter()
                    .position(|s| &s.id == id)
                    .unwrap();
                let v = incremental[i];
                w * (v.total_cost() - v.clean_value)
            })
            .sum::<f64>()
            - cash
            + fees;
        if !objective.is_finite() {
            return Err(netting_input("compression objective overflow"));
        }
        let better = out.objective.is_none_or(|v| {
            objective < v
                || (objective == v
                    && (gross > best_gross
                        || (gross == best_gross
                            && lots < *out.selected_removed_lots.as_ref().unwrap())))
        });
        if better {
            let slacks = request
                .legs
                .iter()
                .map(|l| {
                    let j = bases
                        .iter()
                        .position(|b| b.xva_risk.base.netting_set_id == l.netting_set_id)
                        .unwrap();
                    let i = bases[j]
                        .xva_risk
                        .trade_bindings
                        .iter()
                        .position(|t| t.trade_id == l.trade_id)
                        .unwrap();
                    remaining[j][i].abs()
                })
                .collect();
            out.selected_removed_lots = Some(lots);
            out.selected_unwinds = unwinds;
            out.selected_stress = stress;
            out.execution_cost = Some(fees);
            out.settlement_cash = Some(cash);
            out.objective = Some(objective);
            out.capacity_slack_by_leg = slacks;
            out.limits = limits;
            best_gross = gross;
        }
    }
    out.status = if out.evaluated_points < total {
        HedgeSearchStatus::BudgetLimitedBestFound
    } else if out.selected_removed_lots.is_some() {
        HedgeSearchStatus::GlobalGridOptimum
    } else {
        HedgeSearchStatus::InfeasibleGrid
    };
    if score_first && out.selected_removed_lots.is_some() {
        let stress = evaluate_stress(cache, &out.selected_unwinds, Some(&mut memo))?;
        out.work.ledger_sweeps += stress.work.ledger_sweeps;
        let objective = compression_objective(
            &stress,
            request.scenario_weights,
            out.settlement_cash.unwrap(),
            out.execution_cost.unwrap(),
        );
        if objective.to_bits() != out.objective.unwrap().to_bits()
            || compression_limits(&stress, request.limits)? != out.limits
        {
            return Err(AscotXvaError::Numerical(
                "compression score/materialization mismatch",
            ));
        }
        out.selected_stress = Some(stress);
    }
    out.validate()?;
    Ok(out)
}
impl ConvertibleCompressionReport {
    pub fn validate(&self) -> Result<(), AscotXvaError> {
        if self.evaluated_points != self.total_points.min(self.max_evaluations)
            || self.feasible_points > self.evaluated_points
            || self.total_points == 0
            || self.evaluated_points == 0
            || (self.status == HedgeSearchStatus::BudgetLimitedBestFound)
                != (self.evaluated_points < self.total_points)
        {
            return Err(netting_input("invalid compression completeness"));
        }
        let scene_ids: Vec<_> = self.selected_stress.as_ref().map_or_else(
            || {
                self.scenario_weights
                    .iter()
                    .map(|x| x.0.clone())
                    .chain(self.requested_limits.iter().map(|x| x.scenario_id.clone()))
                    .collect()
            },
            |r| r.scenarios.iter().map(|s| s.scenario_id.clone()).collect(),
        );
        if compression_inputs(
            &self.legs,
            &self.groups,
            &self.requested_limits,
            &self.scenario_weights,
            self.max_evaluations,
            &scene_ids,
        )? != self.total_points
        {
            return Err(netting_input("compression input cardinality mismatch"));
        }
        let Some(lots) = &self.selected_removed_lots else {
            if self.feasible_points != 0
                || self.status == HedgeSearchStatus::GlobalGridOptimum
                || !self.selected_unwinds.is_empty()
                || self.selected_stress.is_some()
                || self.execution_cost.is_some()
                || self.settlement_cash.is_some()
                || self.objective.is_some()
                || !self.capacity_slack_by_leg.is_empty()
                || !self.limits.is_empty()
            {
                return Err(netting_input(
                    "no-winner compression contains selected data",
                ));
            }
            return Ok(());
        };
        let r = self
            .selected_stress
            .as_ref()
            .ok_or(netting_input("compression lacks selected stress"))?;
        r.validate()?;
        if self.feasible_points == 0
            || self.status == HedgeSearchStatus::InfeasibleGrid
            || lots.len() != self.legs.len()
            || self.selected_unwinds.len() != lots.len()
            || self.capacity_slack_by_leg.len() != lots.len()
            || self.selected_unwinds != r.unwinds
        {
            return Err(netting_input("invalid selected compression dimensions"));
        }
        let remaining = stress_remaining(&r.bases, &r.unwinds)?;
        let locate_leg = |l: &ConvertibleCompressionLeg| -> Result<(usize, usize), AscotXvaError> {
            let j = r
                .bases
                .iter()
                .position(|b| b.xva_risk.base.netting_set_id == l.netting_set_id)
                .ok_or(netting_input("selected set mismatch"))?;
            let k = r.bases[j]
                .xva_risk
                .trade_bindings
                .iter()
                .position(|b| b.trade_id == l.trade_id)
                .ok_or(netting_input("selected source mismatch"))?;
            Ok((j, k))
        };
        let mut rank = 0usize;
        let mut cash = 0.0;
        let mut fees = 0.0;
        for (i, (l, u)) in self.legs.iter().zip(&self.selected_unwinds).enumerate() {
            let (j, k) = locate_leg(l)?;
            let original = r.bases[j].xva_risk.trade_bindings[k].signed_face_notional;
            if lots[i] > l.max_removed_lots
                || u.netting_set_id != l.netting_set_id
                || u.trade_id != l.trade_id
                || u.signed_face_removed != lots[i] as f64 * l.face_per_lot * original.signum()
                || !netting_identity(
                    u.settlement_cash,
                    &[u.signed_face_removed * l.cash_price_per_face],
                )
                || !netting_identity(self.capacity_slack_by_leg[i], &[remaining[j][k].abs()])
            {
                return Err(netting_input("selected lot/cash/capacity mismatch"));
            }
            // The product of these cardinalities was checked above.
            rank = rank * (l.max_removed_lots as usize + 1) + lots[i] as usize;
            cash += u.settlement_cash;
            fees += l.execution.at(-u.signed_face_removed);
        }
        if rank >= self.evaluated_points {
            return Err(netting_input(
                "selected lots outside evaluated compression prefix",
            ));
        }
        for group in self.groups.iter().filter(|g| g.preserve_net_claim) {
            let binding = |i: usize| {
                let (j, k) = locate_leg(&self.legs[i]).unwrap();
                &r.bases[j].xva_risk.trade_bindings[k]
            };
            let first = binding(group.leg_indices[0]);
            if group.leg_indices.iter().any(|&i| {
                let b = binding(i);
                b.contract != first.contract
                    || b.market != first.market
                    || b.model != first.model
                    || b.payoff != first.payoff
                    || b.issuer_id != first.issuer_id
                    || b.equity_id != first.equity_id
            }) || !preserves_claim(group, &self.selected_unwinds)
            {
                return Err(netting_input(
                    "selected compression violates claim preservation",
                ));
            }
        }
        let limits = compression_limits(r, &self.requested_limits)?;
        if limits != self.limits
            || limits
                .iter()
                .any(|l| l.status != ConvertiblePreDealLimitStatus::Satisfied)
            || self
                .settlement_cash
                .is_none_or(|x| !netting_identity(x, &[cash]))
            || self
                .execution_cost
                .is_none_or(|x| !netting_identity(x, &[fees]))
            || self.objective.is_none_or(|x| {
                !netting_identity(
                    x,
                    &[compression_objective(r, &self.scenario_weights, cash, fees)],
                )
            })
        {
            return Err(netting_input("compression economic/limit inconsistency"));
        }
        Ok(())
    }
}

// Numerical report checks without strings/profile copies. Reductions retain the
// reference's per-path divide-then-sum order and antithetic pair SE arithmetic.
pub(super) fn row_statistics(
    n: usize,
    mut row: impl FnMut(usize) -> [f64; 10],
) -> (ConvertibleMarginRiskValues, Option<[f64; 10]>) {
    let mut mean = [-0.0; 10];
    let mut moments = [PairMoments::default(); 10];
    let mut previous = [0.0; 10];
    for p in 0..n {
        let r = row(p);
        for k in 0..10 {
            mean[k] += r[k] / n as f64;
            if p % 2 == 1 {
                moments[k].push(0.5 * previous[k] + 0.5 * r[k]);
            }
        }
        previous = r;
    }
    (
        ConvertibleMarginRiskValues::from_array(mean),
        (n >= 4 && n % 2 == 0).then(|| moments.map(|m| m.mean_se().1)),
    )
}
pub(super) struct CompressionSetScore {
    pub(super) run: std::sync::Arc<LedgerRun<StressDual>>,
    pub(super) value: ConvertibleMarginRiskValues,
    pub(super) gamma: ConvertibleRiskChannel,
    pub(super) error: Option<AscotXvaError>,
}
fn compression_set_score(
    cache: &PreparedConvertibleCreditStressCache<'_, '_>,
    s: usize,
    j: usize,
    run: std::sync::Arc<LedgerRun<StressDual>>,
) -> CompressionSetScore {
    let node = &cache.sets[s][j];
    let owner = &cache.universe.scenes[s].universe.sets[j];
    let np = run.paths.len();
    let ([_, gamma, incremental], se) = stress_gammas(node, &run);
    let value = run.mean();
    let error = (|| {
        if run.profiles.iter().flatten().any(|x| !nonnegative(*x))
            || run
                .vm
                .iter()
                .chain(&run.vm_transfer)
                .any(|x| !x.is_finite())
        {
            return Err(netting_input("invalid credit account profile"));
        }
        if node.supported[0] && (!gamma.valid() || !incremental.valid()) {
            return Err(netting_input("invalid stress gamma"));
        }
        if (node.supported[0] && !valid_se(se)) || !value.valid() || node.sources.is_empty() {
            return Err(netting_input("invalid stress set risk binding"));
        }
        for d in 0..4 {
            if node.supported[d] {
                let (v, se) = row_statistics(np, |p| run.paths[p].map(|x| x.d1[d]));
                if !v.valid() || !valid_se(se) {
                    return Err(netting_input("invalid proposed first risk"));
                }
            }
        }
        Ok(())
    })()
    .err();
    CompressionSetScore {
        gamma: ConvertibleRiskChannel {
            derivative: node.supported[0].then_some(gamma),
            status: if node.supported[0] {
                stress_status(owner, &node.config, run.kink)
            } else {
                RiskChannelStatus::Unavailable
            },
        },
        run,
        value,
        error,
    }
}
pub(super) struct CompressionScores {
    pub(super) sets:
        std::collections::BTreeMap<(usize, usize, Vec<u64>), std::sync::Arc<CompressionSetScore>>,
    pub(super) paths: Vec<Vec<StressPath>>,
    pub(super) baseline_error: Option<AscotXvaError>,
    pub(super) profile_errors: Vec<Vec<Option<AscotXvaError>>>,
}
impl CompressionScores {
    pub(super) fn new(cache: &PreparedConvertibleCreditStressCache<'_, '_>) -> Self {
        let baseline_error = cache.sets[0].iter().find_map(|s| s.report.validate().err());
        let originals: Vec<_> = cache.sets[0]
            .iter()
            .enumerate()
            .map(|(j, n)| {
                credit_profile(
                    &cache.universe.scenes[0].universe.sets[j],
                    &cache.universe.scenes[0],
                    &n.baseline,
                )
            })
            .collect();
        let profile_errors = cache
            .universe
            .scenes
            .iter()
            .enumerate()
            .map(|(s, scene)| {
                cache.sets[s]
                    .iter()
                    .enumerate()
                    .map(|(j, n)| {
                        let b = &cache.sets[0][j].report;
                        let p = credit_profile(&scene.universe.sets[j], scene, &n.baseline);
                        validate_credit_profile(
                            &p,
                            &originals[j],
                            b,
                            scene
                                .step_downs
                                .iter()
                                .find(|step| step.netting_set_id == b.xva_risk.base.netting_set_id),
                        )
                        .err()
                    })
                    .collect()
            })
            .collect();
        Self {
            sets: Default::default(),
            paths: vec![vec![[[0.0; 10]; 2]; cache.sets[0][0].baseline.paths.len()]; 8],
            baseline_error,
            profile_errors,
        }
    }
    pub(super) fn evaluate(
        &mut self,
        cache: &PreparedConvertibleCreditStressCache<'_, '_>,
        bases: &[std::sync::Arc<ConvertibleNettingSetMarginRiskReport>],
        remaining: &[Vec<f64>],
        limits: &[ConvertibleStressLimit],
        memo: &mut StressMemo,
        work: &mut ConvertibleMarginWork,
    ) -> Result<
        (
            Vec<ConvertiblePreDealLimitResult>,
            [ConvertibleMarginRiskValues; 8],
        ),
        AscotXvaError,
    > {
        let np = self.paths[0].len();
        let mut cells = Vec::with_capacity(8);
        let mut values = [[ConvertibleMarginRiskValues::default(); 3]; 8];
        let mut errors = [None; 8];
        for (s, path) in self.paths.iter_mut().enumerate() {
            path.fill([[0.0; 10]; 2]);
            let mut sets = Vec::new();
            for (j, node) in cache.sets[s].iter().enumerate() {
                let key = (s, j, remaining[j].iter().map(|x| x.to_bits()).collect());
                let score = if let Some(hit) = self.sets.get(&key) {
                    hit.clone()
                } else {
                    let run = stress_run(cache, s, j, &remaining[j], Some(memo), work)?;
                    let score = std::sync::Arc::new(compression_set_score(cache, s, j, run));
                    if (self.sets.len() + 1).saturating_mul(np).saturating_mul(210) < 32_000_000 {
                        self.sets.insert(key, score.clone());
                    }
                    score
                };
                for ((out, a), b) in path
                    .iter_mut()
                    .zip(&node.baseline.paths)
                    .zip(&score.run.paths)
                {
                    for k in 0..10 {
                        out[0][k] += a[k].val;
                        out[1][k] += b[k].val;
                    }
                }
                sets.push(score);
            }
            let (stats, se) = stress_statistics(np, |p| path[p]);
            values[s] = stats;
            // Cache metadata is immutable and was constructed with checked bindings.
            if values[s].iter().any(|v| !v.valid())
                || !same_values(values[s][1].difference(values[s][0]), values[s][2])
                || !valid_se(se)
                || !same_values(sum_values(sets.iter().map(|s| s.value)), values[s][1])
            {
                errors[s] = Some("invalid stress cell/profile dimensions or financial identities");
            }
            cells.push(sets);
        }
        let changes: [_; 3] = std::array::from_fn(|i| values[7][i].difference(values[0][i]));
        if changes.iter().any(|v| !v.valid()) {
            return Err(netting_input("invalid credit stress dimensions/totals"));
        }
        if let Some(e) = &self.baseline_error {
            return Err(e.clone());
        }
        for s in 0..8 {
            if let Some(e) = errors[s] {
                return Err(netting_input(e));
            }
            for j in 0..cells[s].len() {
                if let Some(e) = &self.profile_errors[s][j] {
                    return Err(e.clone());
                }
                if let Some(e) = &cells[s][j].error {
                    return Err(e.clone());
                }
            }
        }
        if !same_values(sum_values(bases.iter().map(|b| b.values())), values[0][0]) {
            return Err(netting_input("mask-zero baseline binding mismatch"));
        }
        let mut attributions = [[ConvertibleMarginRiskValues::default(); 3]; 3];
        for (bit, result) in attributions.iter_mut().enumerate() {
            let (stats, se) = shapley_statistics(bit, &self.paths);
            *result = stats;
            if result.iter().any(|v| !v.valid()) || !valid_se(se) {
                return Err(netting_input("invalid Shapley channels"));
            }
            for side in 0..3 {
                let expected = expected_shapley(bit, |m| values[m][side]);
                if !same_values(expected, result[side]) {
                    return Err(netting_input("Shapley attribution mismatch"));
                }
            }
        }
        for side in 0..3 {
            if !same_values(
                changes[side],
                sum_values(attributions.iter().map(|a| a[side])),
            ) {
                return Err(netting_input("stress efficiency identity failed"));
            }
        }
        let views: Vec<_> = cells
            .iter()
            .enumerate()
            .map(|(s, cells)| CompressionSceneView {
                scenario_id: &cache.universe.scenes[s].id,
                sets: cells
                    .iter()
                    .enumerate()
                    .map(|(j, c)| CompressionSetView {
                        value: c.value,
                        posted: &c.run.profiles[0],
                        equity: &cache.sets[s][j].equity,
                        gamma: c.gamma.clone(),
                    })
                    .collect(),
            })
            .collect();
        Ok((
            compression_limits_view(bases, remaining, &views, limits)?,
            values.map(|v| v[2]),
        ))
    }
}
