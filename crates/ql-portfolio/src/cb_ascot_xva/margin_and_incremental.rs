use super::*;
use super::netting_set::{CashRemainders, CashSweep};

// Dynamic margin uses the same frozen actions, legal cash and aggregate CSA for
// base and candidate. Static close-out buffers above retain their legacy meaning.
pub(super) const MARGIN_LANES: usize = 80;
pub(super) type MarginDual<const N: usize> = ql_ad::Dual<N>;

/// Local-state proxy units, not tenor/quote/regulatory SIMM risk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConvertibleImFactor {
    EquityLogSpot(String),
    DomesticRateState,
    IssuerLogHazard(String),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvertibleImFundingConvention {
    LeftFrozenNominal,
    AccruingOisAccount,
}
#[derive(Clone, Debug)]
pub struct ConvertibleImAccountTerms<'a> {
    pub opening_balance: f64,
    pub multiplier: f64,
    pub threshold: f64,
    pub addon: f64,
    pub minimum_transfer: f64,
    pub call_times: &'a [f64],
    /// OIS remuneration until this explicit return node, including after maturity.
    pub release_time: f64,
}
#[derive(Clone, Debug)]
pub enum ConvertibleCapitalRule<'a> {
    /// Exogenous economic capital, not SA-CCR or a retained-earnings BSDE.
    ExposureProxy {
        exposure_multiplier: f64,
        posted_im_multiplier: f64,
        floor: f64,
    },
    Profile(&'a [f64]),
}
#[derive(Clone, Debug)]
pub struct ConvertibleAscotRiskPatch<'a> {
    pub trade_id: &'a str,
    /// Actual ASCOT continuation, not max(CB-floor,0). Must match its scalar mark.
    pub slice: &'a ccb::HybridCbChebyshevSlice3D,
}
#[derive(Clone, Debug)]
pub struct ConvertibleMarginCapitalConfig<'a> {
    pub im_model: &'a ccb::CheckedSensitivityImModel,
    /// Same order as im_model.factors(); shocks/MPoR are already in its weights.
    pub factor_mapping: &'a [ConvertibleImFactor],
    pub posted: ConvertibleImAccountTerms<'a>,
    pub received: ConvertibleImAccountTerms<'a>,
    pub funding_convention: ConvertibleImFundingConvention,
    /// Net of OIS account remuneration. Stops at first CP/own default.
    pub im_funding_spread: f64,
    pub capital: ConvertibleCapitalRule<'a>,
    pub capital_cost_rate: f64,
    pub ascot_risk_patches: &'a [ConvertibleAscotRiskPatch<'a>],
}
#[derive(Clone, Debug)]
pub(super) struct OwnedImTerms {
    pub(super) opening: f64,
    pub(super) multiplier: f64,
    pub(super) threshold: f64,
    pub(super) addon: f64,
    pub(super) mta: f64,
    pub(super) calls: Vec<bool>,
    pub(super) release: usize,
}
#[derive(Clone, Debug)]
pub(super) struct OwnedMarginConfig {
    pub(super) model: ccb::CheckedSensitivityImModel,
    pub(super) mapping: Vec<ConvertibleImFactor>,
    pub(super) posted: OwnedImTerms,
    pub(super) received: OwnedImTerms,
    pub(super) funding: ConvertibleImFundingConvention,
    pub(super) im_spread: f64,
    pub(super) capital_cost: f64,
    pub(super) capital_proxy: Option<[f64; 3]>,
    pub(super) capital_profile: Vec<f64>,
    pub(super) patches: Vec<(String, ccb::HybridCbChebyshevSlice3D)>,
    pub(super) state_fd_steps: Option<[f64; 3]>,
    pub(super) state_fd_hessian: bool,
    pub(super) responses: Vec<OwnedParameterResponse>,
    pub(super) order3: bool,
    pub(super) settlement_cash: Vec<OwnedSettlementCash>,
}
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ConvertibleMarginRiskValues {
    pub xva: NettingXvaComponents,
    pub kva: f64,
    pub clean_value: f64,
}
impl ConvertibleMarginRiskValues {
    pub fn total_cost(self) -> f64 {
        self.xva.cva - self.xva.dva + self.xva.fva + self.kva
    }
    pub fn all_in_value(self) -> f64 {
        self.clean_value - self.total_cost()
    }
    /// [CVA,DVA,FCA,FBA,MVA,FVA,KVA,clean,total cost,all-in].
    pub fn components(self) -> [f64; 10] {
        let c = self.xva.components();
        [
            c[0],
            c[1],
            c[2],
            c[3],
            c[4],
            c[5],
            self.kva,
            self.clean_value,
            self.total_cost(),
            self.all_in_value(),
        ]
    }
    pub(super) fn from_array(x: [f64; 10]) -> Self {
        Self {
            xva: NettingXvaComponents::from_components([x[0], x[1], x[2], x[3], x[4], x[5]]),
            kva: x[6],
            clean_value: x[7],
        }
    }
    pub(super) fn scaled(self, x: f64) -> Self {
        Self::from_array(self.components().map(|v| v * x))
    }
    pub(super) fn divided(self, x: f64) -> Self {
        Self::from_array(self.components().map(|v| v / x))
    }
    pub(super) fn difference(self, b: Self) -> Self {
        let a = self.components();
        let b = b.components();
        Self::from_array(std::array::from_fn(|i| a[i] - b[i]))
    }
    pub(super) fn valid(self) -> bool {
        self.xva.valid_identity() && self.components().iter().all(|x| x.is_finite())
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleMarginSensitivity {
    pub factor: NettingXvaRiskFactor,
    pub derivative: Option<ConvertibleMarginRiskValues>,
    /// Paired SE of each complete component, in `components()` order; not signed identities.
    pub standard_error: Option<[f64; 10]>,
    pub status: NettingXvaDerivativeStatus,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleMarginAllocation {
    pub trade_id: String,
    pub signed_face_notional: f64,
    pub marginal_per_face: ConvertibleMarginRiskValues,
    pub euler: Option<ConvertibleMarginRiskValues>,
    pub removal: Option<ConvertibleMarginRiskValues>,
    pub status: NettingXvaDerivativeStatus,
}
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ConvertibleMarginWork {
    pub value_gradient_hessian_queries: usize,
    pub scalar_queries: usize,
    pub new_outer_paths: usize,
    pub incumbent_queries: usize,
    pub ledger_sweeps: usize,
    pub bumped_full_evaluations: usize,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleNettingSetMarginRiskReport {
    pub xva_risk: ConvertibleNettingSetXvaRiskReport,
    pub mva: f64,
    pub kva: f64,
    pub total_cost: f64,
    pub all_in_value: f64,
    pub expected_posted_im: Vec<f64>,
    pub expected_received_im: Vec<f64>,
    pub expected_capital: Vec<f64>,
    pub sensitivities: Vec<ConvertibleMarginSensitivity>,
    pub allocations: Vec<ConvertibleMarginAllocation>,
    pub standard_error: Option<[f64; 10]>,
    pub work: ConvertibleMarginWork,
}
impl ConvertibleNettingSetMarginRiskReport {
    pub fn values(&self) -> ConvertibleMarginRiskValues {
        ConvertibleMarginRiskValues {
            xva: self.xva_risk.base.components(),
            kva: self.kva,
            clean_value: self.xva_risk.clean_value,
        }
    }
    pub fn validate(&self) -> Result<(), AscotXvaError> {
        self.xva_risk.validate()?;
        let n = self.xva_risk.base.horizon_times.len();
        if !self.values().valid()
            || !nonnegative(self.kva)
            || !netting_identity(self.mva, &[self.xva_risk.base.im_funding_cost])
            || !netting_identity(self.total_cost, &[self.xva_risk.total_xva, self.kva])
            || !netting_identity(
                self.all_in_value,
                &[self.xva_risk.clean_value, -self.total_cost],
            )
            || !valid_nonnegative_profiles(
                &[
                    &self.expected_posted_im,
                    &self.expected_received_im,
                    &self.expected_capital,
                ],
                n,
            )
            || self.sensitivities.len() != self.xva_risk.sensitivities.len()
            || self.allocations.len() != self.xva_risk.allocations.len()
            || !valid_se(self.standard_error)
        {
            return Err(netting_input("invalid dynamic margin/capital report"));
        }
        for (a, b) in self.sensitivities.iter().zip(&self.xva_risk.sensitivities) {
            if a.factor != b.factor
                || a.status != b.status
                || a.derivative.map(|d| d.xva) != b.derivative
                || a.standard_error.map(|e| {
                    NettingXvaComponents::from_components([e[0], e[1], e[2], e[3], e[4], e[5]])
                }) != b.standard_error
                || a.derivative.is_some_and(|v| !v.valid())
                || !valid_se(a.standard_error)
                || (a.derivative.is_none() && a.standard_error.is_some())
            {
                return Err(netting_input("inconsistent margin sensitivity channel"));
            }
        }
        for (a, b) in self.allocations.iter().zip(&self.xva_risk.allocations) {
            if a.trade_id != b.trade_id
                || a.signed_face_notional != b.signed_face_notional
                || a.status != b.status
                || a.marginal_per_face.xva != b.marginal_per_face
                || a.euler.map(|v| v.xva) != b.euler
                || a.removal.map(|v| v.xva) != b.removal
                || !a.marginal_per_face.valid()
                || a.euler.is_some_and(|v| !v.valid())
                || a.removal.is_some_and(|v| !v.valid())
            {
                return Err(netting_input("inconsistent margin allocation channel"));
            }
            if let Some(e) = a.euler
                && !valid_euler_scaling(
                    e.components(),
                    a.marginal_per_face
                        .scaled(a.signed_face_notional)
                        .components(),
                )
            {
                return Err(netting_input("invalid margin Euler identity"));
            }
        }
        Ok(())
    }
}

#[derive(Clone)]
pub(super) struct LedgerNode<T: SensitivityImScalar> {
    pub(super) value: T,
    pub(super) paid: T,
    pub(super) factors: Vec<T>,
    pub(super) cash_second: Vec<[f64; 2]>,
    pub(super) factor_second: Vec<Vec<f64>>,
    pub(super) kink: bool,
}
pub(super) type MarginNode<const N: usize> = LedgerNode<MarginDual<N>>;
impl<T: SensitivityImScalar> LedgerNode<T> {
    pub(super) fn zero(n: usize) -> Self {
        Self {
            value: T::zero(),
            paid: T::zero(),
            factors: vec![T::zero(); n],
            cash_second: Vec::new(),
            factor_second: Vec::new(),
            kink: false,
        }
    }
    fn amounts<'a>(&'a mut self, other: &'a Self) -> impl Iterator<Item = (&'a mut T, &'a T)> {
        [(&mut self.value, &other.value), (&mut self.paid, &other.paid)]
            .into_iter()
            .chain(self.factors.iter_mut().zip(&other.factors))
    }

    fn seconds<'a>(&'a mut self, other: &'a Self) -> impl Iterator<Item = (&'a mut f64, &'a f64)> {
        if self.cash_second.len() < other.cash_second.len() {
            self.cash_second.resize(other.cash_second.len(), [0.0; 2]);
        }
        if self.factor_second.len() < other.factor_second.len() {
            self.factor_second
                .resize(other.factor_second.len(), vec![0.0; self.factors.len()]);
        }
        self.cash_second
            .iter_mut()
            .flatten()
            .zip(other.cash_second.iter().flatten())
            .chain(self.factor_second.iter_mut().flatten().zip(other.factor_second.iter().flatten()))
    }

    pub(super) fn add_scaled(&mut self, other: &Self, weight: T) {
        self.kink |=
            other.kink && (weight.val() != 0.0 || (0..T::LANES).any(|i| weight.first(i) != 0.0));
        for (a, b) in self.seconds(other) {
            *a += b * weight.val();
        }
        for (a, b) in self.amounts(other) {
            *a += *b * weight;
        }
    }
}

impl CashSweep<'_> {
    pub(super) fn add_margin_path<const N: usize>(
        &mut self,
        path: &mut [MarginNode<N>],
        units: &[MarginNode<N>],
        risk_lanes: usize,
        allocation: Option<(usize, f64)>,
    ) {
        for (node, unit) in path.iter_mut().zip(units) {
            node.kink |= unit.kink && (self.active() || allocation.is_some());
            for (a, b) in node.amounts(unit) {
                self.add(&mut a.val, b.val);
                for d in 0..risk_lanes {
                    self.add(&mut a.d[d], b.d[d]);
                }
                // Each allocation lane belongs to one trade only.
                if let Some((lane, scale)) = allocation {
                    a.d[lane] += b.val * scale;
                }
            }
            for (a,b) in node.seconds(unit) {
                self.add(a, *b);
            }
        }
    }

    pub(super) fn add_margin_tape<const N: usize>(
        mut self,
        tape: &mut [Vec<MarginNode<N>>],
        units: &[Vec<MarginNode<N>>],
        risk_lanes: usize,
        allocation: Option<(usize, f64)>,
    ) -> CashRemainders {
        for (path, unit) in tape.iter_mut().zip(units) {
            self.add_margin_path(path, unit, risk_lanes, allocation);
        }
        self.finish()
    }
}
#[derive(Clone)]
pub(super) struct MarginPathLaw {
    pub(super) tangents: Vec<Vec<ccb::HybridCbPathTangents>>,
}
#[derive(Clone)]
pub(super) struct LedgerRun<T: SensitivityImScalar> {
    pub(super) paths: Vec<[T; 10]>,
    pub(super) profiles: [Vec<f64>; 5], // posted, received, capital, positive, negative
    pub(super) pfe: Vec<f64>,
    pub(super) vm: Vec<f64>,
    pub(super) vm_transfer: Vec<f64>,
    pub(super) kink: bool,
}
pub(super) type MarginRun<const N: usize> = LedgerRun<MarginDual<N>>;
impl<T: SensitivityImScalar> LedgerRun<T> {
    pub(super) fn mean(&self) -> ConvertibleMarginRiskValues {
        ConvertibleMarginRiskValues::from_array(std::array::from_fn(|i| {
            self.paths
                .iter()
                .map(|p| p[i].val() / self.paths.len() as f64)
                .sum()
        }))
    }
    pub(super) fn derivative(&self, lane: usize) -> ConvertibleMarginRiskValues {
        ConvertibleMarginRiskValues::from_array(std::array::from_fn(|i| {
            self.paths
                .iter()
                .map(|p| p[i].first(lane) / self.paths.len() as f64)
                .sum()
        }))
    }
    pub(super) fn se(&self, lane: Option<usize>) -> Option<[f64; 10]> {
        paired_margin_se(
            &self
                .paths
                .iter()
                .map(|p| p.map(|x| lane.map_or(x.val(), |d| x.first(d))))
                .collect::<Vec<_>>(),
        )
    }
}
pub(super) fn paired_margin_se(paths: &[[f64; 10]]) -> Option<[f64; 10]> {
    if paths.len() < 4 || paths.len() % 2 != 0 {
        return None;
    }
    let mut moments = [PairMoments::default(); 10];
    for pair in paths.as_chunks::<2>().0 {
        for i in 0..10 {
            moments[i].push(0.5 * pair[0][i] + 0.5 * pair[1][i]);
        }
    }
    Some(moments.map(|m| m.mean_se().1))
}
pub(super) fn margin_annuity<T: SensitivityImScalar>(x: T, dt: f64) -> T {
    let v = x.val();
    if T::ORDER == 0 {
        return T::from_f64(annuity(v, dt));
    }
    let slope = annuity_derivative(v, dt);
    let curvature = if (v * dt).abs() < 0.05 {
        let mut term = dt * dt * dt;
        let mut sum = term / 3.0;
        for k in 1..18 {
            term *= -v * dt / k as f64;
            sum += term / (k + 3) as f64;
        }
        sum
    } else {
        ((2.0 * annuity(v, dt) - 2.0 * dt * (-v * dt).exp()) / v - dt * dt * (-v * dt).exp()) / v
    };
    T::jet(
        annuity(v, dt),
        |i| slope * x.first(i),
        |i, j| slope * x.second(i, j) + curvature * x.first(i) * x.first(j),
    )
}
pub(super) fn margin_active<T: SensitivityImScalar>(x: T) -> bool {
    (0..T::LANES).any(|i| {
        x.first(i) != 0.0 || (T::ORDER == 2 && (0..T::LANES).any(|j| x.second(i, j) != 0.0))
    })
}
pub(super) fn margin_positive<T: SensitivityImScalar>(x: T, kink: &mut bool) -> T {
    if x.val() == 0.0 && margin_active(x) {
        *kink = true;
    }
    if x.val() > 0.0 { x } else { T::zero() }
}
pub(super) fn with_score<T: SensitivityImScalar>(
    value: T,
    law: &MarginPathLaw,
    node: usize,
    slots: &[Option<usize>],
) -> T {
    let score = |i: usize| {
        slots
            .get(i)
            .copied()
            .flatten()
            .map_or(0.0, |s| law.tangents[node][s].issuer_default_score)
    };
    T::jet(
        value.val(),
        |i| value.first(i) + value.val() * score(i),
        |i, j| value.second(i, j) + value.first(i) * score(j) + value.first(j) * score(i),
    )
}

impl OwnedMarginConfig {
    pub(super) fn new(
        p: &PreparedConvertibleNettingSetXva<'_>,
        c: &ConvertibleMarginCapitalConfig<'_>,
    ) -> Result<Self, AscotXvaError> {
        let times = p.config.horizon_times;
        if c.factor_mapping.len() != c.im_model.factors().len()
            || c.factor_mapping
                .iter()
                .enumerate()
                .any(|(i, f)| c.factor_mapping[..i].contains(f))
            || !nonnegative(c.im_funding_spread)
            || !nonnegative(c.capital_cost_rate)
            || p.config.mark_mode != ConvertibleNettingMarkMode::SurfaceOnly
            || p.config.domain_policy != HybridAscotDomainPolicy::Reject
        {
            return Err(netting_input(
                "dynamic IM requires unique mapped factors and unclamped surface marks",
            ));
        }
        for f in c.factor_mapping {
            if match f {
                ConvertibleImFactor::EquityLogSpot(id) => {
                    !p.trades.iter().any(|t| t.equity_id == id)
                }
                ConvertibleImFactor::IssuerLogHazard(id) => {
                    !p.trades.iter().any(|t| t.issuer_id == id)
                }
                ConvertibleImFactor::DomesticRateState => false,
            } {
                return Err(netting_input("unknown IM risk-factor entity"));
            }
        }
        let terms = |t: &ConvertibleImAccountTerms<'_>| -> Result<OwnedImTerms, AscotXvaError> {
            if [
                t.opening_balance,
                t.multiplier,
                t.threshold,
                t.addon,
                t.minimum_transfer,
            ]
            .iter()
            .any(|x| !nonnegative(*x))
                || t.call_times.windows(2).any(|w| w[0] >= w[1])
            {
                return Err(netting_input("invalid IM account terms"));
            }
            let release = times
                .iter()
                .position(|x| *x == t.release_time)
                .ok_or(netting_input(
                    "IM release requires a prepared reporting node",
                ))?;
            if release > p.config.exposure_horizon_count.min(times.len() - 1) {
                return Err(netting_input("IM release lies beyond the funded horizon"));
            }
            let mut calls = vec![false; times.len()];
            for time in t.call_times {
                let k = times
                    .iter()
                    .position(|x| x == time)
                    .ok_or(netting_input("IM call requires a prepared reporting node"))?;
                if k >= release {
                    return Err(netting_input("IM calls must precede release"));
                }
                calls[k] = true;
            }
            Ok(OwnedImTerms {
                opening: t.opening_balance,
                multiplier: t.multiplier,
                threshold: t.threshold,
                addon: t.addon,
                mta: t.minimum_transfer,
                calls,
                release,
            })
        };
        let (capital_proxy, capital_profile) = match &c.capital {
            ConvertibleCapitalRule::ExposureProxy {
                exposure_multiplier,
                posted_im_multiplier,
                floor,
            } => {
                let a = [*exposure_multiplier, *posted_im_multiplier, *floor];
                if a.iter().any(|x| !nonnegative(*x)) {
                    return Err(netting_input("invalid exogenous capital proxy"));
                }
                (Some(a), Vec::new())
            }
            ConvertibleCapitalRule::Profile(v) => {
                if v.len() != times.len() || v.iter().any(|x| !nonnegative(*x)) {
                    return Err(netting_input("invalid capital profile"));
                }
                (None, v.to_vec())
            }
        };
        let mut keys = std::collections::BTreeSet::new();
        for patch in c.ascot_risk_patches {
            if !p.trades.iter().any(|t| t.trade_id == patch.trade_id)
                || !keys.insert((patch.trade_id, patch.slice.horizon_time().to_bits()))
                || patch.slice.tensor().degrees().contains(&0)
            {
                return Err(netting_input("invalid ASCOT continuation risk patch"));
            }
        }
        Ok(Self {
            model: c.im_model.clone(),
            mapping: c.factor_mapping.to_vec(),
            posted: terms(&c.posted)?,
            received: terms(&c.received)?,
            funding: c.funding_convention,
            im_spread: c.im_funding_spread,
            capital_cost: c.capital_cost_rate,
            capital_proxy,
            capital_profile,
            state_fd_steps: None,
            state_fd_hessian: false,
            responses: Vec::new(),
            order3: false,
            settlement_cash: Vec::new(),
            patches: c
                .ascot_risk_patches
                .iter()
                .map(|p| (p.trade_id.to_owned(), p.slice.clone()))
                .collect(),
        })
    }
    pub(super) fn homogeneous(&self, c: &ConvertibleNettingSetCsaConfig<'_>) -> bool {
        self.model.is_homogeneous()
            && [&self.posted, &self.received].iter().all(|t| {
                [t.opening, t.threshold, t.addon, t.mta]
                    .iter()
                    .all(|x| *x == 0.0)
            })
            && self.capital_proxy.is_some_and(|x| x[2] == 0.0)
            && [
                c.threshold_receive,
                c.threshold_post,
                c.mta_receive,
                c.mta_post,
                c.opening_vm_received,
            ]
            .iter()
            .all(|x| *x == 0.0)
    }
}
pub(super) fn margin_parameter<T: SensitivityImScalar>(
    value: f64,
    risk: &NettingXvaRiskConfig,
    factor: NettingXvaRiskFactor,
) -> T {
    T::jet(
        value,
        |i| {
            if risk.scope != NettingXvaRiskScope::RecalibratedModel
                && risk.factors.get(i) == Some(&factor)
            {
                1.0
            } else {
                0.0
            }
        },
        |_, _| 0.0,
    )
}
pub(super) fn margin_account<T: SensitivityImScalar>(
    account: &mut T,
    terms: &OwnedImTerms,
    raw: T,
    k: usize,
    kink: &mut bool,
) {
    if k >= terms.release {
        *account = T::zero();
    } else if terms.calls[k] {
        let target = margin_positive(raw * terms.multiplier - terms.threshold, kink) + terms.addon;
        let transfer = target - *account;
        if transfer.val().abs() == terms.mta && terms.mta > 0.0 && margin_active(transfer) {
            *kink = true;
        }
        if transfer.val().abs() >= terms.mta {
            *account = target;
        }
    }
}
impl PreparedConvertibleNettingSetXva<'_> {
    pub(super) fn run_margin<T: SensitivityImScalar>(
        &self,
        tape: &[Vec<LedgerNode<T>>],
        cfg: &OwnedMarginConfig,
        risk: &NettingXvaRiskConfig,
        laws: &[MarginPathLaw],
        slots: &[Option<usize>],
        diagnostics: bool,
    ) -> Result<LedgerRun<T>, AscotXvaError> {
        self.run_margin_impl_with(
            tape,
            cfg,
            risk,
            laws,
            slots,
            MarginRunOptions {
                diagnostics,
                path_offset: 0,
                cross: None,
            },
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_margin_impl<T: SensitivityImScalar>(
        &self,
        tape: &[Vec<LedgerNode<T>>],
        cfg: &OwnedMarginConfig,
        risk: &NettingXvaRiskConfig,
        laws: &[MarginPathLaw],
        slots: &[Option<usize>],
        diagnostics: bool,
        path_offset: usize,
        cross: Option<&cross_factor::CrossFactorLedgerPath<T>>,
    ) -> Result<LedgerRun<T>, AscotXvaError> {
        self.run_margin_impl_with(
            tape,
            cfg,
            risk,
            laws,
            slots,
            MarginRunOptions {
                diagnostics,
                path_offset,
                cross,
            },
        )
    }

    pub(super) fn run_margin_impl_with<T: SensitivityImScalar>(
        &self,
        tape: &[Vec<LedgerNode<T>>],
        cfg: &OwnedMarginConfig,
        risk: &NettingXvaRiskConfig,
        laws: &[MarginPathLaw],
        slots: &[Option<usize>],
        context: MarginRunOptions<'_, T>,
    ) -> Result<LedgerRun<T>, AscotXvaError> {
        let MarginRunOptions {
            diagnostics,
            path_offset,
            cross,
        } = context;
        use NettingXvaRiskFactor as F;
        let c = &self.config.csa;
        let f = self.config.factors;
        let n = self.config.exposure_horizon_count;
        let np = tape.len() as f64;
        let mut out = LedgerRun {
            paths: Vec::with_capacity(tape.len()),
            profiles: std::array::from_fn(|_| vec![0.0; n]),
            pfe: vec![0.0; n],
            vm: vec![0.0; n],
            vm_transfer: vec![0.0; n],
            kink: false,
        };
        let mut distributions = vec![Vec::new(); n];
        let own: T = margin_parameter(f.own_hazard_rate, risk, F::OwnHazardRate);
        let borrow: T = margin_parameter(
            self.config.funding_borrow_spread,
            risk,
            F::BorrowFundingSpread,
        );
        let lend: T = margin_parameter(self.config.funding_lend_spread, risk, F::LendFundingSpread);
        let im_spread: T = margin_parameter(cfg.im_spread, risk, F::ImFundingSpread);
        let capital_cost: T = margin_parameter(cfg.capital_cost, risk, F::CapitalCostRate);
        for (p, tape) in tape.iter().enumerate() {
            out.kink |= tape.iter().any(|node| node.kink);
            let p = p + path_offset;
            let empty_law = MarginPathLaw {
                tangents: Vec::new(),
            };
            let law = laws.get(p).unwrap_or(&empty_law);
            let outer = &self.paths[p];
            let scored = |value: T, horizon: usize| {
                cross.map_or_else(
                    || with_score(value, law, horizon, slots),
                    |c| value * c.likelihood[horizon],
                )
            };
            let discount = |node: usize| {
                if let Some(c) = cross {
                    return c.discounts[node];
                }
                let slope = |i: usize| {
                    slots
                        .get(i)
                        .copied()
                        .flatten()
                        .map_or(0.0, |s| law.tangents[node][s].log_discount)
                };
                let v = outer[node].discount;
                T::jet(v, |i| v * slope(i), |i, j| v * slope(i) * slope(j))
            };
            let mut collateral = T::from_f64(c.opening_vm_received);
            let mut posted = T::from_f64(cfg.posted.opening);
            let mut received = T::from_f64(cfg.received.opening);
            let mut previous_discount = T::from_f64(1.0);
            let mut survival = T::from_f64(1.0);
            let mut totals = [T::zero(); 10];
            totals[7] = tape[0].value + tape[0].paid;
            for k in 0..n {
                let i = self.report_indices[k];
                let sim = self.mark_indices[i];
                let df = discount(sim);
                let growth = previous_discount / df;
                collateral *= growth;
                posted *= growth;
                received *= growth;
                previous_discount = df;
                let node = &tape[i];
                let thresholds = self
                    .credit_history
                    .as_ref()
                    .map_or([c.threshold_receive, c.threshold_post], |h| {
                        h.thresholds[p][k]
                    });
                out.kink |= self.credit_history.as_ref().is_some_and(|h| h.kink[p]);
                let target = margin_positive(node.value - thresholds[0], &mut out.kink)
                    * c.coverage_receive
                    - margin_positive(-node.value - thresholds[1], &mut out.kink) * c.coverage_post;
                let transfer = target - collateral;
                let before_call = collateral;
                if c.vm_enabled {
                    if ((transfer.val() == c.mta_receive && c.mta_receive > 0.0)
                        || (-transfer.val() == c.mta_post && c.mta_post > 0.0))
                        && margin_active(transfer)
                    {
                        out.kink = true;
                    }
                    if (transfer.val() > 0.0 && transfer.val() >= c.mta_receive)
                        || (transfer.val() < 0.0 && -transfer.val() >= c.mta_post)
                        || (transfer.val() == 0.0 && c.mta_receive == 0.0 && c.mta_post == 0.0)
                    {
                        collateral = target;
                    }
                }
                out.vm[k] += collateral.val() / np;
                out.vm_transfer[k] += (collateral.val() - before_call.val()) / np;
                let raw = cfg
                    .model
                    .evaluate_netted(&node.factors)
                    .map_err(netting_input)?;
                if raw.status == ccb::SensitivityImStatus::AtKink
                    && node.factors.iter().any(|x| margin_active(*x))
                {
                    out.kink = true;
                }
                margin_account(&mut posted, &cfg.posted, raw.margin, k, &mut out.kink);
                margin_account(&mut received, &cfg.received, raw.margin, k, &mut out.kink);
                let positive = margin_positive(node.value - collateral - received, &mut out.kink);
                let negative = margin_positive(-node.value + collateral - posted, &mut out.kink);
                let capital = if let Some(a) = cfg.capital_proxy {
                    positive * a[0] + posted * a[1] + a[2]
                } else {
                    T::from_f64(cfg.capital_profile[k])
                };
                for (j, x) in [posted, received, capital, positive, negative]
                    .into_iter()
                    .enumerate()
                {
                    out.profiles[j][k] += x.val() / np;
                }
                if diagnostics {
                    distributions[k].push(positive.val());
                }
                if k + 1 >= self.config.horizon_times.len() {
                    continue;
                }
                let end = self.mark_indices[self.report_indices[k + 1]];
                let dt = self.config.horizon_times[k + 1] - self.config.horizon_times[k];
                let rate = -(discount(end) / df).ln() / dt;
                let cp = T::jet(
                    outer[sim + 1..=end]
                        .iter()
                        .map(|x| x.counterparty_hazard_integral)
                        .sum::<f64>()
                        / dt,
                    |d| {
                        slots.get(d).copied().flatten().map_or(0.0, |slot| {
                            law.tangents[sim + 1..=end]
                                .iter()
                                .map(|x| x[slot].counterparty_hazard_integral)
                                .sum::<f64>()
                                / dt
                        })
                    },
                    |_, _| 0.0,
                );
                let gamma = cp + own;
                let j = self.report_indices[k + c.margin_period_of_risk_steps];
                let close_sim = self.mark_indices[j];
                let close = discount(close_sim) * tape[j].value + tape[j].paid - node.paid;
                // IM is frozen at default, OIS-remunerated to fixed close-out: D_j I_j = D_k I_k.
                let eplus = margin_positive(close - df * (collateral + received), &mut out.kink);
                let eminus = margin_positive(-close + df * (collateral - posted), &mut out.kink);
                let credit_rate = if c.margin_period_of_risk_steps > 0 {
                    gamma
                } else {
                    rate + gamma
                };
                let credit_weight = survival * margin_annuity(credit_rate, dt);
                let horizon = close_sim.max(end);
                totals[0] += scored(
                    credit_weight * cp * (1.0 - f.counterparty_recovery) * eplus,
                    horizon,
                );
                totals[1] += scored(
                    credit_weight * own * (1.0 - f.own_recovery) * eminus,
                    horizon,
                );
                let reusable = if collateral.val() < 0.0 || c.received_vm_reusable {
                    collateral
                } else {
                    T::zero()
                };
                let funding = node.value - reusable;
                let weight = df * survival * margin_annuity(rate + gamma, dt);
                totals[2] += scored(
                    weight * borrow * margin_positive(funding, &mut out.kink),
                    end,
                );
                totals[3] += scored(
                    weight * lend * margin_positive(-funding, &mut out.kink),
                    end,
                );
                let im_weight = if cfg.funding == ConvertibleImFundingConvention::AccruingOisAccount
                {
                    df * survival * margin_annuity(gamma, dt)
                } else {
                    weight
                };
                totals[4] += scored(im_weight * im_spread * posted, end);
                totals[6] += scored(weight * capital_cost * capital, end);
                survival *= (-gamma * dt).exp();
            }
            totals[5] = totals[2] - totals[3] + totals[4];
            totals[8] = totals[0] - totals[1] + totals[5] + totals[6];
            totals[9] = totals[7] - totals[8];
            if totals.iter().any(|x| !x.finite()) {
                return Err(AscotXvaError::Numerical("dynamic margin ledger overflow"));
            }
            out.paths.push(totals);
        }
        if diagnostics {
            for (k, x) in distributions.iter_mut().enumerate() {
                x.sort_by(f64::total_cmp);
                out.pfe[k] = x[((0.95 * np).ceil() as usize)
                    .saturating_sub(1)
                    .min(x.len() - 1)];
            }
        }
        if out.profiles.iter().flatten().any(|x| !nonnegative(*x)) {
            return Err(AscotXvaError::Numerical("dynamic margin profile overflow"));
        }
        Ok(out)
    }
}

pub(super) fn polynomial_ascot_jet(coeff: &AscotBasis, basis: &AscotBasis) -> ccb::ChebyshevJet3D {
    let v = coeff.dot(basis);
    if v < 0.0 {
        return ccb::ChebyshevJet3D::default();
    }
    let [x, z, y] = [basis[1], basis[2], basis[3]];
    ccb::ChebyshevJet3D {
        value: v,
        gradient: [
            coeff[1] + 2.0 * coeff[4] * x + coeff[7] * z + coeff[8] * y,
            10.0 * (coeff[2] + 2.0 * coeff[5] * z + coeff[7] * x + coeff[9] * y),
            coeff[3] + 2.0 * coeff[6] * y + coeff[8] * x + coeff[9] * z,
        ],
        hessian_upper: [
            2.0 * coeff[4],
            10.0 * coeff[7],
            coeff[8],
            200.0 * coeff[5],
            10.0 * coeff[9],
            2.0 * coeff[6],
        ],
    }
}
pub(super) fn checked_margin_jet(
    j: ccb::HybridCb3DValueGradientHessian,
    kink: &mut bool,
) -> Result<ccb::ChebyshevJet3D, AscotXvaError> {
    *kink |= j.branch == ccb::HybridCbGradientBranch::Tie;
    if j.identified_axes.contains(&false) {
        return Err(netting_input(
            "unidentified sensitivity axis: prepare a local conditioned/backend risk patch",
        ));
    }
    Ok(ccb::ChebyshevJet3D {
        value: j.value,
        gradient: j.gradient,
        hessian_upper: j.hessian_upper,
    })
}
impl PreparedConvertibleNettingSetXva<'_> {
    pub(super) fn margin_jet(
        &self,
        view: &NettingTradeView<'_, '_>,
        context: MarginQuery<'_>,
        policy: &[AscotBasis],
        cfg: &OwnedMarginConfig,
        work: &mut ConvertibleMarginWork,
        kink: &mut bool,
    ) -> Result<ccb::ChebyshevJet3D, AscotXvaError> {
        let MarginQuery { k, state, node } = context;
        if node.action != NettingAction::Live {
            return Ok(ccb::ChebyshevJet3D::default());
        }
        let key = view.contexts[k]
            .as_ref()
            .ok_or(netting_input("missing margin legal context"))?
            .event_state_key(&view.trade.prepared.contract().calendar);
        let ascot = matches!(view.trade.payoff, ConvertibleExposurePayoff::Ascot { .. });
        let has_patch = cfg
            .patches
            .iter()
            .any(|(id, s)| id == view.risk_patch_id && s.horizon_time() == state.horizon_time);
        if ascot
            && !has_patch
            && view
                .policy_identified
                .is_none_or(|axes| axes[k].contains(&false))
        {
            return Err(netting_input(
                "ASCOT continuation regression has unidentified axes; supply a checked backend patch",
            ));
        }
        if let Some(steps) = cfg.state_fd_steps {
            let mut evaluate = |q: [f64; 3]| -> Result<f64, AscotXvaError> {
                let state = HybridCbConditionalState {
                    log_spot: q[0],
                    rate_z: q[1],
                    hazard_y: q[2],
                    ..state
                };
                work.scalar_queries += 1;
                if matches!(view.trade.payoff, ConvertibleExposurePayoff::Ascot { .. }) {
                    if let Some((_, patch)) = cfg.patches.iter().find(|(id, s)| {
                        id == view.risk_patch_id && s.horizon_time() == state.horizon_time
                    }) {
                        return Ok(patch.eval_value(state, &key)?);
                    }
                    if state.horizon_time == 0.0 {
                        return Err(netting_input(
                            "ASCOT scalar FD requires a root pricing patch",
                        ));
                    }
                    let x = q[0] - view.trade.prepared.market().spot.ln();
                    let z = 10.0 * q[1];
                    let y = q[2];
                    return hybrid_continuation(
                        &policy[k],
                        &AscotBasis::from_row_slice(&[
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
                        ]),
                    );
                }
                let slice = view
                    .trade
                    .surface
                    .slices()
                    .iter()
                    .find(|s| s.value.horizon_time() == state.horizon_time)
                    .ok_or(netting_input("missing scalar FD horizon"))?;
                if slice.value.tensor().degrees().contains(&0) {
                    return Err(netting_input("scalar FD cannot identify collapsed axes"));
                }
                Ok(slice.value.eval_value(state, &key)?)
            };
            let q = [state.log_spot, state.rate_z, state.hazard_y];
            let value = evaluate(q)?;
            if has_patch && !netting_near(value, node.value) {
                return Err(netting_input(
                    "ASCOT risk patch differs from actual continuation mark",
                ));
            }
            let mut jet = ccb::ChebyshevJet3D {
                value,
                ..Default::default()
            };
            for a in 0..3 {
                let mut up = q;
                let mut dn = q;
                up[a] += steps[a];
                dn[a] -= steps[a];
                let u = evaluate(up)?;
                let d = evaluate(dn)?;
                jet.gradient[a] = (u - d) / (2.0 * steps[a]);
                jet.hessian_upper[[0, 3, 5][a]] = (u - 2.0 * value + d) / (steps[a] * steps[a]);
            }
            // Valuation/notional IM needs six shifted scalar queries, not the
            // twelve extra mixed-Hessian queries required by path-law Greeks.
            if cfg.state_fd_hessian {
                for (index, a, b) in [(1, 0, 1), (2, 0, 2), (4, 1, 2)] {
                    let mut sum = 0.0;
                    for sa in [-1.0, 1.0] {
                        for sb in [-1.0, 1.0] {
                            let mut p = q;
                            p[a] += sa * steps[a];
                            p[b] += sb * steps[b];
                            sum += sa * sb * evaluate(p)?;
                        }
                    }
                    jet.hessian_upper[index] = sum / (4.0 * steps[a] * steps[b]);
                }
            }
            return Ok(jet);
        }
        if matches!(view.trade.payoff, ConvertibleExposurePayoff::Ascot { .. }) {
            if let Some((_, patch)) = cfg
                .patches
                .iter()
                .find(|(id, s)| id == view.risk_patch_id && s.horizon_time() == state.horizon_time)
            {
                work.value_gradient_hessian_queries += 1;
                let jet =
                    checked_margin_jet(patch.eval_value_gradient_hessian(state, &key)?, kink)?;
                if !netting_near(jet.value, node.value) {
                    return Err(netting_input(
                        "ASCOT risk patch differs from actual continuation mark",
                    ));
                }
                return Ok(jet);
            }
            work.value_gradient_hessian_queries += 1;
            *kink |= policy[k].dot(&node.basis) == 0.0;
            return Ok(polynomial_ascot_jet(&policy[k], &node.basis));
        }
        let slice = view
            .trade
            .surface
            .slices()
            .iter()
            .find(|s| s.value.horizon_time() == state.horizon_time)
            .ok_or(netting_input("missing margin surface horizon"))?;
        work.value_gradient_hessian_queries += 1;
        checked_margin_jet(slice.value.eval_value_gradient_hessian(state, &key)?, kink)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn margin_spatial_jet(
        &self,
        view: &NettingTradeView<'_, '_>,
        k: usize,
        state: HybridCbConditionalState,
        node: &NettingUnitNode,
        policy: &[AscotBasis],
        cfg: &OwnedMarginConfig,
        work: &mut ConvertibleMarginWork,
        kink: &mut bool,
    ) -> Result<(ccb::ChebyshevJet3D, [f64; 10]), AscotXvaError> {
        self.margin_spatial_jet_with(
            view,
            MarginQuery { k, state, node },
            policy,
            cfg,
            work,
            kink,
        )
    }

    pub(super) fn margin_spatial_jet_with(
        &self,
        view: &NettingTradeView<'_, '_>,
        context: MarginQuery<'_>,
        policy: &[AscotBasis],
        cfg: &OwnedMarginConfig,
        work: &mut ConvertibleMarginWork,
        kink: &mut bool,
    ) -> Result<(ccb::ChebyshevJet3D, [f64; 10]), AscotXvaError> {
        let MarginQuery { k, state, node } = context;
        if cfg.order3 && node.action == NettingAction::Live {
            let ascot = matches!(view.trade.payoff, ConvertibleExposurePayoff::Ascot { .. });
            let patch = if ascot {
                cfg.patches
                    .iter()
                    .find(|(id, s)| {
                        id == view.risk_patch_id && s.horizon_time() == state.horizon_time
                    })
                    .map(|(_, s)| s)
            } else {
                view.trade
                    .surface
                    .slices()
                    .iter()
                    .find(|s| s.value.horizon_time() == state.horizon_time)
                    .map(|s| &s.value)
            };
            if let Some(patch) = patch {
                let key = view.contexts[k]
                    .as_ref()
                    .ok_or(netting_input("missing margin legal context"))?
                    .event_state_key(&view.trade.prepared.contract().calendar);
                let j = patch.eval_jet3_clenshaw(state, &key)?;
                work.value_gradient_hessian_queries += 1;
                let jet = checked_margin_jet(
                    ccb::HybridCb3DValueGradientHessian {
                        value: j.jet.value,
                        gradient: j.jet.gradient,
                        hessian_upper: j.jet.hessian_upper,
                        branch: j.branch,
                        identified_axes: j.identified_axes,
                    },
                    kink,
                )?;
                if ascot && !netting_near(jet.value, node.value) {
                    return Err(netting_input(
                        "ASCOT risk patch differs from actual continuation mark",
                    ));
                }
                return Ok((jet, j.jet.third_upper));
            }
        }
        Ok((
            self.margin_jet(
                view,
                MarginQuery { k, state, node },
                policy,
                cfg,
                work,
                kink,
            )?,
            [0.0; 10],
        ))
    }

    pub(super) fn margin_unit_path<const N: usize>(
        &self,
        view: &NettingTradeView<'_, '_>,
        p: usize,
        policy: &[AscotBasis],
        frozen: Option<&[NettingAction]>,
        cfg: &OwnedMarginConfig,
        context: MarginPathRisk<'_>,
    ) -> Result<Vec<MarginNode<N>>, AscotXvaError> {
        let MarginPathRisk { law, slots, work } = context;
        let mut queries = NettingQueries::default();
        let nodes = self.trade_path_for(
            &self.paths[p],
            view,
            p,
            ConvertibleNettingMarkMode::SurfaceOnly,
            Some(policy),
            frozen,
            &mut queries,
        )?;
        work.scalar_queries += queries.surface;
        if queries.outside != 0 || queries.conditional != 0 {
            return Err(netting_input(
                "dynamic margin does not admit clamped/direct risk fallbacks",
            ));
        }
        let mut result = Vec::with_capacity(nodes.len());
        let mut paid = MarginDual::<N>::default();
        let mut paid_second = vec![0.0; slots.len()];
        let supplied = cfg
            .settlement_cash
            .iter()
            .find(|t| t.binding.trade_id == view.trade.trade_id);
        let rows = supplied.map(|t| t.paths[p].as_slice()).unwrap_or(&[]);
        let mut payment_ordinal = 0;
        let mut consumed = 0;
        for (k, node) in nodes.iter().enumerate() {
            let sim = self.mark_indices[k];
            let state = self.paths[p][sim].equity_states[view.equity];
            let mut kink = slots
                .iter()
                .flatten()
                .any(|slot| law.tangents[sim][*slot].at_dividend_kink);
            let (jet, third) = self.margin_spatial_jet_with(
                view,
                MarginQuery { k, state, node },
                policy,
                cfg,
                work,
                &mut kink,
            )?;
            let mut gradient_second = vec![[0.0; 3]; slots.len()];
            let mut value = MarginDual::<N>::from_value(node.value);
            let mut cash_second = vec![[0.0; 2]; slots.len()];
            let mut grad = jet.gradient.map(MarginDual::<N>::from_value);
            let h = jet.hessian_upper;
            let matrix = [[h[0], h[1], h[2]], [h[1], h[3], h[4]], [h[2], h[4], h[5]]];
            for (d, slot) in slots.iter().enumerate() {
                if let Some(slot) = slot {
                    let q = law.tangents[sim][*slot].equity_coordinates[view.equity];
                    value.d[d] = (0..3).map(|a| jet.gradient[a] * q[a]).sum();
                    cash_second[d][0] = (0..3)
                        .map(|a| (0..3).map(|b| matrix[a][b] * q[a] * q[b]).sum::<f64>())
                        .sum::<f64>()
                        + jet.gradient[0]
                            * law.tangents[sim][*slot].equity_log_spot_second[view.equity];
                    for a in 0..3 {
                        grad[a].d[d] = (0..3).map(|b| matrix[a][b] * q[b]).sum();
                        if cfg.order3 {
                            gradient_second[d][a] = (0..3)
                                .map(|b| {
                                    (0..3)
                                        .map(|c| third_entry(third, a, b, c) * q[b] * q[c])
                                        .sum::<f64>()
                                })
                                .sum::<f64>()
                                + matrix[a][0]
                                    * law.tangents[sim][*slot].equity_log_spot_second[view.equity];
                        }
                    }
                }
            }
            for response in cfg.responses.iter().filter(|r| {
                r.trade_id == view.trade.trade_id && r.patch.horizon_time() == state.horizon_time
            }) {
                if node.action != NettingAction::Live {
                    continue;
                }
                let key = view.contexts[k]
                    .as_ref()
                    .ok_or(netting_input("response has no live legal context"))?
                    .event_state_key(&view.trade.prepared.contract().calendar);
                work.value_gradient_hessian_queries += 1;
                let r = response.patch.evaluate(state, &key)?;
                value.d[response.lane] += r.value;
                for a in 0..3 {
                    grad[a].d[response.lane] += r.gradient[a];
                }
            }
            for payment in &node.payments {
                kink |= payment.exercise && payment.amount == 0.0;
                let point = &self.paths[p][payment.sim];
                let state = point.equity_states[view.equity];
                let supplied_cash = rows.iter().find(|r| r.payment_ordinal == payment_ordinal);
                if let Some(row) = supplied_cash {
                    validate_cash_payment(view, payment, node.action, payment_ordinal, row)?;
                    consumed += 1;
                }
                payment_ordinal += 1;
                if payment.exercise
                    && !payment.terminal
                    && supplied_cash.is_none()
                    && cfg
                        .responses
                        .iter()
                        .any(|r| r.trade_id == view.trade.trade_id)
                {
                    return Err(netting_input(
                        "parameter-responsive early settlement requires checked cash responses",
                    ));
                }
                let mut gradient = [0.0; 3];
                let mut cash_hessian = [0.0; 6];
                if payment.exercise && payment.amount > 0.0 && supplied_cash.is_none() {
                    let c = view.trade.prepared.contract();
                    let date = c
                        .valuation_date
                        .add_days((state.horizon_time * 365.0 + 1e-10).floor() as i32);
                    let parity = c.outstanding_principal_after_events_at(state.horizon_time)
                        / c.current_conversion_price_on(date)
                        * state.log_spot.exp();
                    gradient[0] = parity;
                    cash_hessian[0] = parity;
                    if !payment.terminal
                        && matches!(view.trade.payoff, ConvertibleExposurePayoff::Ascot { .. })
                    {
                        let slice = view
                            .trade
                            .surface
                            .slices()
                            .iter()
                            .find(|s| s.value.horizon_time() == state.horizon_time)
                            .ok_or(netting_input("missing ASCOT settlement risk horizon"))?;
                        let key = view.contexts[k]
                            .as_ref()
                            .ok_or(netting_input("missing settlement context"))?
                            .event_state_key(&c.calendar);
                        work.value_gradient_hessian_queries += 1;
                        let cb = checked_margin_jet(
                            slice.value.eval_value_gradient_hessian(state, &key)?,
                            &mut kink,
                        )?;
                        if parity <= cb.value {
                            cash_hessian = cb.hessian_upper;
                        }
                        gradient = if parity > cb.value {
                            [parity, 0.0, 0.0]
                        } else {
                            cb.gradient
                        };
                        if let ConvertibleExposurePayoff::Ascot {
                            strike_convention: AscotStrikeConvention::ModeledFloorPlusFee,
                            ..
                        } = view.trade.payoff
                        {
                            work.value_gradient_hessian_queries += 1;
                            let floor = checked_margin_jet(
                                slice.floor.eval_value_gradient_hessian(state, &key)?,
                                &mut kink,
                            )?;
                            for a in 0..3 {
                                gradient[a] -= floor.gradient[a];
                            }
                            for a in 0..6 {
                                cash_hessian[a] -= floor.hessian_upper[a];
                            }
                        }
                    }
                }
                if let Some(row) = supplied_cash {
                    gradient = row.spatial_gradient;
                    cash_hessian = row.spatial_hessian_upper;
                    kink |= row.status != RiskChannelStatus::Smooth;
                }
                let mut cash = MarginDual::<N>::from_value(point.discount * payment.amount);
                for (d, slot) in slots.iter().enumerate() {
                    if let Some(slot) = slot {
                        let t = &law.tangents[payment.sim][*slot];
                        let q = t.equity_coordinates[view.equity];
                        let h = cash_hessian;
                        let h = [[h[0], h[1], h[2]], [h[1], h[3], h[4]], [h[2], h[4], h[5]]];
                        paid_second[d] += point.discount
                            * ((0..3)
                                .map(|a| (0..3).map(|b| h[a][b] * q[a] * q[b]).sum::<f64>())
                                .sum::<f64>()
                                + gradient[0] * t.equity_log_spot_second[view.equity]
                                + 2.0
                                    * t.log_discount
                                    * (0..3).map(|a| gradient[a] * q[a]).sum::<f64>()
                                + payment.amount * t.log_discount * t.log_discount);
                        cash.d[d] = point.discount
                            * ((0..3)
                                .map(|a| gradient[a] * t.equity_coordinates[view.equity][a])
                                .sum::<f64>()
                                + payment.amount * t.log_discount);
                    }
                }
                if let Some(row) = supplied_cash {
                    for t in &row.parameter_tangents {
                        let lane = cfg
                            .responses
                            .iter()
                            .find(|r| r.trade_id == view.trade.trade_id && r.factor == t.factor)
                            .map(|r| r.lane)
                            .ok_or(netting_input("cash factor has no requested response"))?;
                        cash.d[lane] += point.discount * t.fixed_state_partial;
                    }
                }
                paid += cash;
            }
            if !netting_near(paid.val, node.paid_pv) {
                return Err(AscotXvaError::Numerical(
                    "margin cash tape differs from legal settlement",
                ));
            }
            let factors = cfg
                .mapping
                .iter()
                .map(|f| match f {
                    ConvertibleImFactor::EquityLogSpot(id) if id == view.trade.equity_id => grad[0],
                    ConvertibleImFactor::DomesticRateState => grad[1],
                    ConvertibleImFactor::IssuerLogHazard(id) if id == view.trade.issuer_id => {
                        grad[2]
                    }
                    _ => MarginDual::<N>::default(),
                })
                .collect();
            let factor_second = if cfg.order3 {
                gradient_second
                    .iter()
                    .map(|g| {
                        cfg.mapping
                            .iter()
                            .map(|f| match f {
                                ConvertibleImFactor::EquityLogSpot(id)
                                    if id == view.trade.equity_id =>
                                {
                                    g[0]
                                }
                                ConvertibleImFactor::DomesticRateState => g[1],
                                ConvertibleImFactor::IssuerLogHazard(id)
                                    if id == view.trade.issuer_id =>
                                {
                                    g[2]
                                }
                                _ => 0.0,
                            })
                            .collect()
                    })
                    .collect()
            } else {
                Vec::new()
            };
            for (d, v) in paid_second.iter().enumerate() {
                cash_second[d][1] = *v;
            }
            result.push(MarginNode {
                value,
                paid,
                factors,
                cash_second,
                factor_second,
                kink,
            });
        }
        if consumed != rows.len() {
            return Err(netting_input("extra settlement cash rows"));
        }
        Ok(result)
    }
}

/// Immutable owner-bound cache. No incumbent unit tapes or collateral histories
/// are consulted by warm quotes: only aggregate cash/risk and original accounts.
pub struct PreparedConvertibleNettingSetMarginCache<'p, 'a> {
    pub(super) owner: &'p PreparedConvertibleNettingSetXva<'a>,
    pub(super) data: MarginCacheData,
}

// Value-only quotes retain the same ledger without eighty unused tangent lanes.
pub(super) enum MarginCacheData {
    ValueOnly(MarginCache<0>),
    Risk(MarginCache<MARGIN_LANES>),
}
pub(super) struct MarginCache<const N: usize> {
    pub(super) config: OwnedMarginConfig,
    pub(super) risk: NettingXvaRiskConfig,
    pub(super) laws: Vec<MarginPathLaw>,
    pub(super) slots: Vec<Option<usize>>,
    pub(super) supported: Vec<bool>,
    pub(super) tape: Vec<Vec<MarginNode<N>>>,
    pub(super) remainders: CashRemainders,
    pub(super) path_results: Vec<[MarginDual<N>; 10]>,
    pub(super) report: std::sync::Arc<ConvertibleNettingSetMarginRiskReport>,
}
impl PreparedConvertibleNettingSetMarginCache<'_, '_> {
    pub fn report(&self) -> &std::sync::Arc<ConvertibleNettingSetMarginRiskReport> {
        match &self.data {
            MarginCacheData::ValueOnly(cache) => &cache.report,
            MarginCacheData::Risk(cache) => &cache.report,
        }
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct IncrementalConvertibleTradeXvaReport {
    pub base: std::sync::Arc<ConvertibleNettingSetMarginRiskReport>,
    pub candidate_trade_id: String,
    /// This is an additive signed face, including existing-trade face changes/removals.
    pub candidate_signed_face: f64,
    pub augmented: ConvertibleMarginRiskValues,
    pub incremental: ConvertibleMarginRiskValues,
    pub expected_posted_im_change: Vec<f64>,
    pub expected_received_im_change: Vec<f64>,
    pub expected_capital_change: Vec<f64>,
    pub expected_exposure_change: Vec<f64>,
    pub expected_negative_exposure_change: Vec<f64>,
    pub standard_error: Option<[f64; 10]>,
    pub sensitivities: Vec<ConvertibleMarginSensitivity>,
    pub work: ConvertibleMarginWork,
}

impl<'a> PreparedConvertibleNettingSetXva<'a> {
    pub fn prepare_margin_cache<'p>(
        &'p self,
        margin_capital: &ConvertibleMarginCapitalConfig<'_>,
        risk: &NettingXvaRiskConfig,
    ) -> Result<PreparedConvertibleNettingSetMarginCache<'p, 'a>, AscotXvaError> {
        self.prepare_margin_cache_impl(margin_capital, risk, None)
    }

    /// Strong numerical oracle: same cached scenarios/policy, all live risk marks
    /// rebuilt from scalar state differences. Not a production market bump Greek.
    pub fn prepare_margin_cache_with_state_fd<'p>(
        &'p self,
        margin_capital: &ConvertibleMarginCapitalConfig<'_>,
        risk: &NettingXvaRiskConfig,
        steps: [f64; 3],
    ) -> Result<PreparedConvertibleNettingSetMarginCache<'p, 'a>, AscotXvaError> {
        if steps.iter().any(|x| !x.is_finite() || *x <= 0.0) {
            return Err(netting_input("invalid state FD steps"));
        }
        self.prepare_margin_cache_impl(margin_capital, risk, Some(steps))
    }

    pub(super) fn prepare_margin_cache_impl<'p>(
        &'p self,
        margin_capital: &ConvertibleMarginCapitalConfig<'_>,
        risk: &NettingXvaRiskConfig,
        state_fd_steps: Option<[f64; 3]>,
    ) -> Result<PreparedConvertibleNettingSetMarginCache<'p, 'a>, AscotXvaError> {
        let data =
            if risk.factors.is_empty() && !risk.include_trade_marginals && !risk.include_removals {
                MarginCacheData::ValueOnly(self.prepare_margin_cache_lanes(
                    margin_capital,
                    risk,
                    state_fd_steps,
                )?)
            } else {
                MarginCacheData::Risk(self.prepare_margin_cache_lanes(
                    margin_capital,
                    risk,
                    state_fd_steps,
                )?)
            };
        Ok(PreparedConvertibleNettingSetMarginCache { owner: self, data })
    }

    pub(super) fn prepare_margin_cache_lanes<const N: usize>(
        &self,
        margin_capital: &ConvertibleMarginCapitalConfig<'_>,
        risk: &NettingXvaRiskConfig,
        state_fd_steps: Option<[f64; 3]>,
    ) -> Result<MarginCache<N>, AscotXvaError> {
        use NettingXvaRiskFactor as F;
        use ccb::HybridCbRiskDirection as D;
        let mut cfg = OwnedMarginConfig::new(self, margin_capital)?;
        cfg.state_fd_steps = state_fd_steps;
        cfg.state_fd_hessian = risk.scope == NettingXvaRiskScope::FrozenSurfacePathLaw
            && risk.factors.iter().any(|f| {
                matches!(
                    f,
                    F::LogSpot { .. }
                        | F::EquityFlatVolatility { .. }
                        | F::DomesticParallelZeroRate
                        | F::IssuerParallelHazard { .. }
                )
            });
        let allocations = risk.include_trade_marginals || risk.include_removals;
        let nlanes = risk.factors.len() + if allocations { self.trades.len() } else { 0 };
        let storage = self
            .paths
            .len()
            .checked_mul(self.mark_indices.len())
            .and_then(|x| x.checked_mul(cfg.mapping.len() + 2))
            .and_then(|x| x.checked_mul(N + 1));
        let total_storage = storage.and_then(|n| {
            n.checked_mul(if risk.include_removals {
                self.trades.len() + 2
            } else {
                3
            })
        });
        if nlanes > N
            || total_storage.is_none_or(|x| x > 32_000_000)
            || risk
                .factors
                .iter()
                .enumerate()
                .any(|(i, f)| risk.factors[..i].contains(f))
        {
            return Err(netting_input(
                "margin risk workspace/unique direction limit exceeded",
            ));
        }
        let mut directions = Vec::new();
        let mut slots = Vec::new();
        let mut supported = Vec::new();
        for factor in &risk.factors {
            let mut available = risk.scope != NettingXvaRiskScope::RecalibratedModel;
            let direction = match factor {
                F::LogSpot { equity_id } => {
                    let i = self
                        .trades
                        .iter()
                        .position(|t| t.equity_id == equity_id)
                        .ok_or(netting_input("unknown equity risk ID"))?;
                    available &= risk.scope == NettingXvaRiskScope::FrozenSurfacePathLaw;
                    Some(D::InitialLogSpot {
                        equity_index: self.equity_indices[i],
                    })
                }
                F::EquityFlatVolatility { equity_id } => {
                    let i = self
                        .trades
                        .iter()
                        .position(|t| t.equity_id == equity_id)
                        .ok_or(netting_input("unknown equity volatility risk ID"))?;
                    available &= risk.scope == NettingXvaRiskScope::FrozenSurfacePathLaw;
                    Some(D::EquityFlatVolatility {
                        equity_index: self.equity_indices[i],
                    })
                }
                F::IssuerParallelHazard { issuer_id } => {
                    let i = self
                        .trades
                        .iter()
                        .position(|t| t.issuer_id == issuer_id)
                        .ok_or(netting_input("unknown issuer risk ID"))?;
                    available &= risk.scope == NettingXvaRiskScope::FrozenSurfacePathLaw
                        && !self.trades[i].prepared.survival_scales().contains(&0.0);
                    Some(D::IssuerParallelHazard {
                        issuer_index: self.issuer_indices[i],
                    })
                }
                F::DomesticParallelZeroRate => {
                    available &= risk.scope == NettingXvaRiskScope::FrozenSurfacePathLaw;
                    Some(D::DomesticParallelZeroRate)
                }
                F::CounterpartyBaseHazard => Some(D::CounterpartyBaseHazard),
                _ => None,
            };
            supported.push(available);
            slots.push(if available {
                direction.map(|d| {
                    let index = directions.len();
                    directions.push(d);
                    index
                })
            } else {
                None
            });
        }
        if self
            .paths
            .len()
            .checked_mul(self.times.len())
            .and_then(|x| x.checked_mul(directions.len()))
            .and_then(|x| x.checked_mul(self.config.factors.equity_loadings.len() * 3 + 5))
            .is_none_or(|x| x > 32_000_000)
        {
            return Err(netting_input(
                "margin path-law tangent workspace exceeds resource limit",
            ));
        }
        let mut work = ConvertibleMarginWork::default();
        let laws = if directions.is_empty() {
            (0..self.paths.len())
                .map(|_| MarginPathLaw {
                    tangents: Vec::new(),
                })
                .collect()
        } else {
            work.new_outer_paths = self.paths.len();
            (0..self.paths.len())
                .map(|p| {
                    self.sampler
                        .sample_path_with_tangents(
                            self.config.seed ^ 0x4556_414c_5541_5445,
                            p,
                            &directions,
                        )
                        .map(|s| MarginPathLaw {
                            tangents: s.tangents,
                        })
                        .map_err(AscotXvaError::from)
                })
                .collect::<Result<Vec<_>, _>>()?
        };
        let mut tape = vec![
            vec![MarginNode::<N>::zero(cfg.mapping.len()); self.mark_indices.len()];
            self.paths.len()
        ];
        let mut retained = Vec::new();
        let mut remainders = CashRemainders::default();
        let mut standalone = 0.0;
        for (i, t) in self.trades.iter().enumerate() {
            let par = t.prepared.contract().spec.spec.face_per_unit;
            let units = (0..self.paths.len())
                .map(|p| {
                    self.margin_unit_path(
                        &self.trade_view(i),
                        p,
                        &self.policy[i],
                        Some(&self.actions[p][i]),
                        &cfg,
                        MarginPathRisk {
                            law: &laws[p],
                            slots: &slots,
                            work: &mut work,
                        },
                    )
                })
                .collect::<Result<Vec<_>, _>>()?;
            standalone += self.unsecured_margin_cost(&units, t.signed_face_notional / par);
            remainders = remainders.sweep(t.signed_face_notional, par, true)
                .add_margin_tape(&mut tape, &units, slots.len(),
                    allocations.then(|| (slots.len() + i, 1. / par)));
            if risk.include_removals {
                retained.push(units);
            }
        }
        work.incumbent_queries = work.value_gradient_hessian_queries + work.scalar_queries;
        let run = self.run_margin(&tape, &cfg, risk, &laws, &slots, true)?;
        work.ledger_sweeps += 1;
        let mean = run.mean();
        let status = if run.kink {
            NettingXvaDerivativeStatus::AtKink
        } else if self.config.csa.mta_receive > 0.0
            || self.config.csa.mta_post > 0.0
            || cfg.posted.mta > 0.0
            || cfg.received.mta > 0.0
        {
            NettingXvaDerivativeStatus::BranchLocalMta
        } else {
            NettingXvaDerivativeStatus::Smooth
        };
        let homogeneous = cfg.homogeneous(&self.config.csa);
        let mut rows = Vec::new();
        let mut contributions = Vec::new();
        for (i, t) in self.trades.iter().enumerate() {
            if !allocations {
                break;
            }
            let marginal = run.derivative(risk.factors.len() + i);
            let removal = if risk.include_removals {
                let mut removed = tape.clone();
                let par = t.prepared.contract().spec.spec.face_per_unit;
                remainders.sweep(-t.signed_face_notional, par, false)
                    .add_margin_tape(&mut removed, &retained[i], slots.len(), None);
                let r = self.run_margin(&removed, &cfg, risk, &laws, &slots, false)?;
                work.ledger_sweeps += 1;
                Some(mean.difference(r.mean()))
            } else {
                None
            };
            let euler = homogeneous.then(|| marginal.scaled(t.signed_face_notional));
            rows.push(ConvertibleMarginAllocation {
                trade_id: t.trade_id.into(),
                signed_face_notional: t.signed_face_notional,
                marginal_per_face: marginal,
                euler,
                removal,
                status,
            });
            if let Some(removal) = removal {
                contributions.push(NettingTradeCvaContribution {
                    trade_id: t.trade_id.into(),
                    signed_face_notional: t.signed_face_notional,
                    marginal_cva_per_face: marginal.xva.cva,
                    euler_cva: euler.map(|x| x.xva.cva),
                    removal_cva: removal.xva.cva,
                });
            }
        }
        let sensitivities = risk
            .factors
            .iter()
            .enumerate()
            .map(|(d, f)| {
                let mut status = if supported[d] {
                    status
                } else {
                    NettingXvaDerivativeStatus::Unavailable
                };
                if status == NettingXvaDerivativeStatus::Smooth
                    && match f {
                        F::CounterpartyBaseHazard => {
                            self.config.factors.counterparty_base_hazard == 0.0
                        }
                        F::EquityFlatVolatility { equity_id } => self
                            .trades
                            .iter()
                            .find(|t| t.equity_id == equity_id)
                            .is_some_and(|t| {
                                t.prepared
                                    .market()
                                    .equity_surface
                                    .as_ref()
                                    .is_none_or(|s| s.flat_volatility == 0.0)
                            }),
                        F::OwnHazardRate => self.config.factors.own_hazard_rate == 0.0,
                        F::BorrowFundingSpread => self.config.funding_borrow_spread == 0.0,
                        F::LendFundingSpread => self.config.funding_lend_spread == 0.0,
                        F::ImFundingSpread => cfg.im_spread == 0.0,
                        F::CapitalCostRate => cfg.capital_cost == 0.0,
                        _ => false,
                    }
                {
                    status = NettingXvaDerivativeStatus::OneSided;
                }
                ConvertibleMarginSensitivity {
                    factor: f.clone(),
                    derivative: supported[d].then(|| run.derivative(d)),
                    standard_error: if supported[d] { run.se(Some(d)) } else { None },
                    status,
                }
            })
            .collect::<Vec<_>>();
        let x = mean.xva;
        let unsecured = self.unsecured_margin_cost(&tape, 1.0);
        let (net_face_notional, gross_face_notional) = ConvertibleNettingSetTradeSpec::face_totals(&self.trades)?;
        let base = ConvertibleNettingSetXvaReport {
            as_of: self.trades[0].prepared.contract().valuation_date,
            currency: self.config.csa.currency.clone(),
            netting_set_id: self.config.csa.netting_set_id.into(),
            counterparty_id: self.config.csa.counterparty_id.into(),
            own_entity_id: self.config.csa.own_entity_id.into(),
            net_face_notional,
            gross_face_notional,
            horizon_times: self.config.horizon_times[..self.config.exposure_horizon_count].to_vec(),
            expected_exposure: run.profiles[3].clone(),
            expected_negative_exposure: run.profiles[4].clone(),
            pfe_95: run.pfe.clone(),
            cva: x.cva,
            dva: x.dva,
            fca: x.fca,
            fba: x.fba,
            im_funding_cost: x.im_funding_cost,
            fva: x.fva,
            standalone_cva: standalone,
            uncollateralized_netting_cva: unsecured,
            cva_netting_benefit_ratio: (standalone > 0.0).then(|| 1.0 - unsecured / standalone),
            uncollateralized_netting_ratio: None,
            trade_cva_contributions: contributions,
            surface_queries: work.scalar_queries,
            conditional_amc_calls: 0,
            out_of_domain_count: 0,
            cva_standard_error: run.se(None).map(|x| x[0]),
        };
        let xva_allocations: Vec<_> = rows
            .iter()
            .map(|a| ConvertibleTradeXvaAllocation {
                trade_id: a.trade_id.clone(),
                signed_face_notional: a.signed_face_notional,
                marginal_per_face: a.marginal_per_face.xva,
                euler: a.euler.map(|e| e.xva),
                removal: a.removal.map(|r| r.xva),
                status: a.status,
            })
            .collect();
        let xva_risk = ConvertibleNettingSetXvaRiskReport {
            base,
            scope: risk.scope,
            exercise_semantics: NettingXvaExerciseSemantics::FrozenActions,
            sensitivities: sensitivities
                .iter()
                .map(|s| NettingXvaSensitivity {
                    factor: s.factor.clone(),
                    derivative: s.derivative.map(|d| d.xva),
                    standard_error: s.standard_error.map(|e| {
                        NettingXvaComponents::from_components([e[0], e[1], e[2], e[3], e[4], e[5]])
                    }),
                    status: s.status,
                })
                .collect(),
            euler_residual: (allocations && homogeneous)
                .then(|| super::netting_set::euler_residual(&xva_allocations, x)),
            allocations: xva_allocations,
            clean_value: mean.clean_value,
            bilateral_xva: x.cva - x.dva,
            total_xva: x.cva - x.dva + x.fva,
            all_in_value: mean.clean_value - (x.cva - x.dva + x.fva),
            work: NettingXvaRiskWork {
                value_gradient_queries: work.value_gradient_hessian_queries,
                ledger_sweeps: work.ledger_sweeps,
                ..Default::default()
            },
            trade_bindings: self.trades.iter().map(Into::into).collect(),
        };
        let report = ConvertibleNettingSetMarginRiskReport {
            xva_risk,
            mva: x.im_funding_cost,
            kva: mean.kva,
            total_cost: mean.total_cost(),
            all_in_value: mean.all_in_value(),
            expected_posted_im: run.profiles[0].clone(),
            expected_received_im: run.profiles[1].clone(),
            expected_capital: run.profiles[2].clone(),
            sensitivities,
            allocations: rows,
            standard_error: run.se(None),
            work,
        };
        report.validate()?;
        Ok(MarginCache {
            config: cfg,
            risk: risk.clone(),
            laws,
            slots,
            supported,
            tape,
            remainders,
            path_results: run.paths,
            report: std::sync::Arc::new(report),
        })
    }

    pub(super) fn unsecured_margin_cost<const N: usize>(
        &self,
        tape: &[Vec<MarginNode<N>>],
        weight: f64,
    ) -> f64 {
        let mut total = 0.0;
        for (p, tape) in tape.iter().enumerate() {
            let mut alive = 1.0;
            for k in 0..self
                .config
                .exposure_horizon_count
                .min(self.config.horizon_times.len() - 1)
            {
                let i = self.report_indices[k];
                let sim = self.mark_indices[i];
                let end = self.mark_indices[self.report_indices[k + 1]];
                let dt = self.config.horizon_times[k + 1] - self.config.horizon_times[k];
                let outer = &self.paths[p];
                let cp = outer[sim + 1..=end]
                    .iter()
                    .map(|p| p.counterparty_hazard_integral)
                    .sum::<f64>()
                    / dt;
                let gamma = cp + self.config.factors.own_hazard_rate;
                let r = if self.config.csa.margin_period_of_risk_steps > 0 {
                    0.0
                } else {
                    -(outer[end].discount / outer[sim].discount).ln() / dt
                };
                let j = self.report_indices[k + self.config.csa.margin_period_of_risk_steps];
                let close = outer[self.mark_indices[j]].discount * tape[j].value.val
                    + tape[j].paid.val
                    - tape[i].paid.val;
                total += alive
                    * annuity(r + gamma, dt)
                    * cp
                    * (1.0 - self.config.factors.counterparty_recovery)
                    * (weight * close).max(0.0)
                    / self.paths.len() as f64;
                alive *= (-gamma * dt).exp();
            }
        }
        total
    }
}

pub fn evaluate_convertible_netting_set_xva_with_mva_kva(
    trades: &[ConvertibleNettingSetTradeSpec<'_>],
    xva: &ConvertibleNettingSetXvaConfig<'_>,
    margin_capital: &ConvertibleMarginCapitalConfig<'_>,
    risk: &NettingXvaRiskConfig,
) -> Result<ConvertibleNettingSetMarginRiskReport, AscotXvaError> {
    let p = prepare_convertible_netting_set_xva(trades, xva)?;
    let cache = p.prepare_margin_cache(margin_capital, risk)?;
    Ok(cache.report().as_ref().clone())
}

pub(super) fn fit_netting_policy<T: AsRef<[NettingUnitNode]>>(
    training: &[T],
) -> Result<(Vec<AscotBasis>, Vec<[bool; 3]>), AscotXvaError> {
    let training: Vec<_> = training.iter().map(AsRef::as_ref).collect();
    let n = training[0].len();
    let mut policy = vec![AscotBasis::zeros(); n];
    let mut identified = vec![[false; 3]; n];
    let mut targets: Vec<_> = training
        .iter()
        .map(|p| p.last().unwrap().intrinsic)
        .collect();
    for k in (0..n - 1).rev() {
        let mut gram = nalgebra::SMatrix::<f64, 10, 10>::zeros();
        let mut rhs = AscotBasis::zeros();
        for (p, target) in training.iter().zip(&mut targets) {
            let node = &p[k];
            if node.action != NettingAction::Live {
                *target = node.intrinsic;
                continue;
            }
            *target *= p[k + 1].discount / node.discount;
            gram += node.basis * node.basis.transpose();
            rhs += node.basis * *target;
        }
        if gram[(0, 0)] > 0.0 {
            // Ridge regularization must not turn a missing state direction into
            // identified risk. Check the unregularized, column-scaled basis rank.
            let scales: [f64; 10] = std::array::from_fn(|i| gram[(i, i)].sqrt());
            if scales.iter().all(|x| *x > 0.0 && x.is_finite()) {
                let correlation = nalgebra::SMatrix::<f64, 10, 10>::from_fn(|i, j| {
                    gram[(i, j)] / scales[i] / scales[j]
                });
                let eigen = correlation.symmetric_eigen().eigenvalues;
                if eigen.iter().copied().fold(f64::INFINITY, f64::min) > 1e-10 {
                    identified[k] = [true; 3];
                }
            }
            for d in 1..10 {
                gram[(d, d)] += 1e-10 * gram[(0, 0)];
            }
            policy[k] = gram
                .cholesky()
                .ok_or(AscotXvaError::Numerical(
                    "candidate ASCOT regression failed",
                ))?
                .solve(&rhs);
        }
        for (p, target) in training.iter().zip(&mut targets) {
            let node = &p[k];
            let continuation = hybrid_continuation(&policy[k], &node.basis)?;
            if node.action != NettingAction::Live
                || node.intrinsic > continuation + 64.0 * f64::EPSILON * node.intrinsic.max(1.0)
            {
                *target = node.intrinsic;
            }
        }
    }
    Ok((policy, identified))
}
impl<'a> PreparedConvertibleNettingSetXva<'a> {
    pub fn evaluate_incremental_trade(
        &self,
        cache: &PreparedConvertibleNettingSetMarginCache<'_, 'a>,
        candidate: &ConvertibleNettingSetTradeSpec<'_>,
    ) -> Result<IncrementalConvertibleTradeXvaReport, AscotXvaError> {
        self.evaluate_incremental_trade_with_patches(cache, candidate, &[])
    }

    /// Candidate-local continuation maps never alter the incumbent patch registry.
    pub fn evaluate_incremental_trade_with_patches(
        &self,
        cache: &PreparedConvertibleNettingSetMarginCache<'_, 'a>,
        candidate: &ConvertibleNettingSetTradeSpec<'_>,
        patches: &[ConvertibleAscotRiskPatch<'_>],
    ) -> Result<IncrementalConvertibleTradeXvaReport, AscotXvaError> {
        if !std::ptr::eq(self, cache.owner) {
            return Err(netting_input(
                "margin cache belongs to a different prepared netting set",
            ));
        }
        match &cache.data {
            MarginCacheData::ValueOnly(cache) => {
                self.evaluate_incremental_trade_lanes(cache, candidate, patches)
            }
            MarginCacheData::Risk(cache) => {
                self.evaluate_incremental_trade_lanes(cache, candidate, patches)
            }
        }
    }

    pub(super) fn evaluate_incremental_trade_lanes<const N: usize>(
        &self,
        cache: &MarginCache<N>,
        candidate: &ConvertibleNettingSetTradeSpec<'_>,
        patches: &[ConvertibleAscotRiskPatch<'_>],
    ) -> Result<IncrementalConvertibleTradeXvaReport, AscotXvaError> {
        let (unit, mut work) =
            self.prepare_incremental_tape(cache, candidate, patches, &cache.config)?;
        let mut tape = cache.tape.clone();
        let par = candidate.prepared.contract().spec.spec.face_per_unit;
        cache.remainders.sweep(candidate.signed_face_notional, par, false)
            .add_margin_tape(&mut tape, &unit, cache.slots.len(), None);
        let run = self.run_margin(
            &tape,
            &cache.config,
            &cache.risk,
            &cache.laws,
            &cache.slots,
            false,
        )?;
        work.ledger_sweeps = 1;
        self.incremental_margin_report(
            cache,
            &run,
            candidate.trade_id,
            candidate.signed_face_notional,
            work,
        )
    }

    pub(super) fn matching_incumbent(
        &self,
        candidate: &ConvertibleNettingSetTradeSpec<'_>,
    ) -> Option<usize> {
        self.trades.iter().position(|t| {
            t.issuer_id == candidate.issuer_id
                && t.equity_id == candidate.equity_id
                && t.prepared.contract() == candidate.prepared.contract()
                && t.payoff == candidate.payoff
                && std::ptr::eq(t.surface, candidate.surface)
        })
    }

    pub(super) fn prepare_incremental_tape<const N: usize>(
        &self,
        cache: &MarginCache<N>,
        candidate: &ConvertibleNettingSetTradeSpec<'_>,
        patches: &[ConvertibleAscotRiskPatch<'_>],
        config: &OwnedMarginConfig,
    ) -> Result<(Vec<Vec<MarginNode<N>>>, ConvertibleMarginWork), AscotXvaError> {
        let p = candidate.prepared;
        let eq = self
            .trades
            .iter()
            .enumerate()
            .filter(|(_, t)| t.equity_id == candidate.equity_id)
            .max_by(|(_, a), (_, b)| {
                a.prepared
                    .times()
                    .last()
                    .unwrap()
                    .total_cmp(b.prepared.times().last().unwrap())
            })
            .ok_or(netting_input("new equity requires explicit reprepare"))?;
        let issuer = self
            .trades
            .iter()
            .enumerate()
            .filter(|(_, t)| t.issuer_id == candidate.issuer_id)
            .max_by(|(_, a), (_, b)| {
                a.prepared
                    .times()
                    .last()
                    .unwrap()
                    .total_cmp(b.prepared.times().last().unwrap())
            })
            .ok_or(netting_input("new issuer requires explicit reprepare"))?;
        p.validate_issuer_compatibility(issuer.1.prepared)?;
        candidate.surface.validate_prepared_model(p)?;
        let m = p.market();
        let base = eq.1.prepared.market();
        let face = p.contract().spec.spec.face_per_unit;
        if candidate.trade_id.trim().is_empty()
            || !candidate.signed_face_notional.is_finite()
            || !face.is_finite()
            || face <= 0.0
            || !(candidate.signed_face_notional / face).is_finite()
            || eq.1.issuer_id != candidate.issuer_id
            || m.currency != base.currency
            || m.valuation_date != base.valuation_date
            || m.discount_curve != base.discount_curve
            || m.spot != base.spot
            || m.equity_surface != base.equity_surface
            || m.dividends != base.dividends
            || m.borrow_curve != base.borrow_curve
            || p.model() != eq.1.prepared.model()
            || p.steps_per_year() != eq.1.prepared.steps_per_year()
            || p.times().last() > eq.1.prepared.times().last()
            || p.times().last() > issuer.1.prepared.times().last()
            || p.times()
                .iter()
                .any(|t| self.times.binary_search_by(|x| x.total_cmp(t)).is_err())
            || self.trades.iter().any(|t| {
                (t.trade_id == candidate.trade_id
                    || t.prepared.contract().spec.spec.id == p.contract().spec.spec.id)
                    && (t.prepared.contract() != p.contract()
                        || t.prepared.market() != m
                        || t.payoff != candidate.payoff
                        || t.issuer_id != candidate.issuer_id
                        || t.equity_id != candidate.equity_id)
            })
        {
            return Err(netting_input(
                "candidate changes a prepared law, identity, date or factor lifetime; reprepare required",
            ));
        }
        if let ConvertibleExposurePayoff::Ascot {
            recall_penalty_bps, ..
        } = &candidate.payoff
            && !nonnegative(*recall_penalty_bps)
        {
            return Err(netting_input("invalid candidate recall fee"));
        }
        for &time in p.times() {
            let date = p
                .contract()
                .valuation_date
                .add_days((time * 365.0 + 1e-10).floor() as i32);
            let needs_mark = p.contract().conversion_is_available(date)
                || p.contract().event_book.events.iter().any(|e| {
                    e.cash_amount != 0.0
                        && (e.date - p.contract().valuation_date) as f64 / 365.0 == time
                });
            if needs_mark
                && self
                    .times
                    .binary_search_by(|x| x.total_cmp(&time))
                    .ok()
                    .is_none_or(|i| self.mark_indices.binary_search(&i).is_err())
            {
                return Err(netting_input(
                    "candidate adds a cash/exercise date; reprepare required",
                ));
            }
        }
        let mark_times: Vec<f64> = self
            .mark_indices
            .iter()
            .map(|&sim| self.times[sim])
            .collect();
        let contexts = resolve_trade_mark_contexts(
            candidate,
            &mark_times,
            Some("candidate lacks a required live pricing/risk date"),
            false,
            "candidate legal state mismatch",
            Some(&self.config),
        )?;
        let mut candidate_cfg = config.clone();
        if !patches.is_empty() {
            if self.trades.iter().any(|t| t.trade_id == candidate.trade_id)
                || !matches!(candidate.payoff, ConvertibleExposurePayoff::Ascot { .. })
            {
                return Err(netting_input(
                    "candidate patches cannot replace incumbent patches",
                ));
            }
            let mut keys = std::collections::BTreeSet::new();
            for patch in patches {
                let k = self
                    .mark_indices
                    .iter()
                    .position(|&i| self.times[i] == patch.slice.horizon_time())
                    .ok_or(netting_input("candidate patch horizon is not prepared"))?;
                let context = contexts[k]
                    .as_ref()
                    .ok_or(netting_input("candidate patch is not live"))?;
                if patch.trade_id != candidate.trade_id
                    || !keys.insert(patch.slice.horizon_time().to_bits())
                    || patch.slice.tensor().degrees().contains(&0)
                    || patch.slice.event_state_key() != &context.event_state_key(&context.calendar)
                {
                    return Err(netting_input(
                        "invalid candidate ASCOT continuation risk patch",
                    ));
                }
                candidate_cfg
                    .patches
                    .push((candidate.trade_id.to_owned(), patch.slice.clone()));
            }
        }
        let view = NettingTradeView {
            trade: candidate,
            contexts: &contexts,
            equity: self.equity_indices[eq.0],
            issuer: self.issuer_indices[issuer.0],
            seed_index: 0,
            policy_identified: None,
            risk_patch_id: candidate.trade_id,
        };
        let mut work = ConvertibleMarginWork::default();
        let same = self.matching_incumbent(candidate);
        let (policy, identified) = if let Some(i) = same {
            (self.policy[i].clone(), self.policy_identified[i].clone())
        } else if matches!(candidate.payoff, ConvertibleExposurePayoff::Ascot { .. }) {
            let mut queries = NettingQueries::default();
            let training = self
                .training_outer
                .iter()
                .enumerate()
                .map(|(i, outer)| {
                    self.trade_path_for_with(
                        outer,
                        &view,
                        i,
                        ConvertibleNettingMarkMode::SurfaceOnly,
                        NettingPolicySelection {
                            policy: None,
                            frozen: None,
                        },
                        &mut queries,
                    )
                })
                .collect::<Result<Vec<_>, _>>()?;
            work.scalar_queries += queries.surface;
            if queries.outside != 0 {
                return Err(netting_input(
                    "candidate training leaves the surface domain",
                ));
            }
            fit_netting_policy(&training)?
        } else {
            (
                vec![AscotBasis::zeros(); self.mark_indices.len()],
                vec![[false; 3]; self.mark_indices.len()],
            )
        };
        let view = NettingTradeView {
            policy_identified: Some(&identified),
            risk_patch_id: if patches.is_empty() {
                same.map_or(candidate.trade_id, |i| self.trades[i].trade_id)
            } else {
                candidate.trade_id
            },
            ..view
        };
        let tape = (0..self.paths.len())
            .map(|path| {
                self.margin_unit_path(
                    &view,
                    path,
                    &policy,
                    same.map(|i| self.actions[path][i].as_slice()),
                    &candidate_cfg,
                    MarginPathRisk {
                        law: &cache.laws[path],
                        slots: &cache.slots,
                        work: &mut work,
                    },
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok((tape, work))
    }

    pub(super) fn incremental_margin_report<const N: usize>(
        &self,
        cache: &MarginCache<N>,
        run: &MarginRun<N>,
        candidate_trade_id: &str,
        candidate_signed_face: f64,
        work: ConvertibleMarginWork,
    ) -> Result<IncrementalConvertibleTradeXvaReport, AscotXvaError> {
        let base = &cache.report;
        let augmented = run.mean();
        let incremental = augmented.difference(base.values());
        let paired: Vec<_> = run
            .paths
            .iter()
            .zip(&cache.path_results)
            .map(|(a, b)| std::array::from_fn(|i| a[i].val - b[i].val))
            .collect();
        let profiles = [
            &base.expected_posted_im,
            &base.expected_received_im,
            &base.expected_capital,
            &base.xva_risk.base.expected_exposure,
            &base.xva_risk.base.expected_negative_exposure,
        ];
        let changes: [Vec<f64>; 5] = std::array::from_fn(|i| {
            run.profiles[i]
                .iter()
                .zip(profiles[i])
                .map(|(a, b)| a - b)
                .collect()
        });
        let status = if run.kink {
            NettingXvaDerivativeStatus::AtKink
        } else if self.config.csa.mta_receive > 0.0
            || self.config.csa.mta_post > 0.0
            || cache.config.posted.mta > 0.0
            || cache.config.received.mta > 0.0
        {
            NettingXvaDerivativeStatus::BranchLocalMta
        } else {
            NettingXvaDerivativeStatus::Smooth
        };
        let sensitivities: Vec<ConvertibleMarginSensitivity> = cache
            .risk
            .factors
            .iter()
            .enumerate()
            .map(|(d, f)| {
                let dp: Vec<_> = run
                    .paths
                    .iter()
                    .zip(&cache.path_results)
                    .map(|(a, b)| std::array::from_fn(|i| a[i].d[d] - b[i].d[d]))
                    .collect();
                ConvertibleMarginSensitivity {
                    factor: f.clone(),
                    derivative: cache.supported[d].then(|| {
                        run.derivative(d)
                            .difference(base.sensitivities[d].derivative.unwrap())
                    }),
                    standard_error: if cache.supported[d] {
                        paired_margin_se(&dp)
                    } else {
                        None
                    },
                    status: if !cache.supported[d] {
                        NettingXvaDerivativeStatus::Unavailable
                    } else if status == NettingXvaDerivativeStatus::AtKink
                        || base.sensitivities[d].status == NettingXvaDerivativeStatus::AtKink
                    {
                        NettingXvaDerivativeStatus::AtKink
                    } else if status == NettingXvaDerivativeStatus::Smooth {
                        base.sensitivities[d].status
                    } else {
                        status
                    },
                }
            })
            .collect();
        let standard_error = paired_margin_se(&paired);
        if !incremental.valid()
            || !augmented.valid()
            || paired.iter().flatten().any(|x| !x.is_finite())
            || !valid_se(standard_error)
            || sensitivities
                .iter()
                .any(|s| s.derivative.is_some_and(|d| !d.valid()) || !valid_se(s.standard_error))
        {
            return Err(AscotXvaError::Numerical(
                "incremental margin values overflow",
            ));
        }
        let [posted, received, capital, positive, negative] = changes;
        Ok(IncrementalConvertibleTradeXvaReport {
            base: base.clone(),
            candidate_trade_id: candidate_trade_id.into(),
            candidate_signed_face,
            augmented,
            incremental,
            expected_posted_im_change: posted,
            expected_received_im_change: received,
            expected_capital_change: capital,
            expected_exposure_change: positive,
            expected_negative_exposure_change: negative,
            standard_error,
            sensitivities,
            work,
        })
    }
}
pub fn evaluate_incremental_convertible_trade_xva(
    prepared: &PreparedConvertibleNettingSetXva<'_>,
    cache: &PreparedConvertibleNettingSetMarginCache<'_, '_>,
    candidate: &ConvertibleNettingSetTradeSpec<'_>,
) -> Result<IncrementalConvertibleTradeXvaReport, AscotXvaError> {
    prepared.evaluate_incremental_trade(cache, candidate)
}

pub(super) struct MarginRunOptions<'a, T: SensitivityImScalar> {
    pub(super) diagnostics: bool,
    pub(super) path_offset: usize,
    pub(super) cross: Option<&'a cross_factor::CrossFactorLedgerPath<T>>,
}
pub(super) struct MarginQuery<'a> {
    pub(super) k: usize,
    pub(super) state: HybridCbConditionalState,
    pub(super) node: &'a NettingUnitNode,
}
pub(super) struct MarginPathRisk<'a> {
    pub(super) law: &'a MarginPathLaw,
    pub(super) slots: &'a [Option<usize>],
    pub(super) work: &'a mut ConvertibleMarginWork,
}
