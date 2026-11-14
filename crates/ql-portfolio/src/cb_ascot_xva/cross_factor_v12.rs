//! Frozen-surrogate initial-state curvature and exact, proposal-only hedge grids.
use super::*;
use ql_ad::{Dual2, Real};
use ql_time::Date;
use std::collections::BTreeMap;
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConvertibleCrossFactor {
    EquitySpot { equity_id: String },
    DomesticShortRate,
    IssuerLogHazard { issuer_id: String },
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvertibleCrossFactorScope {
    FrozenSurrogatePathLaw,
}
/// Local risk units in the checked model's (class-major, for cross-class IM) order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConvertibleImFactorMapping {
    EquityLogSpot(String),
    EquitySpotDelta(String),
    DomesticRateState,
    IssuerLogHazard(String),
    IssuerHazardIntensity(String),
}
impl ConvertibleImFactorMapping {
    fn local(&self) -> ConvertibleImFactor {
        match self {
            Self::EquityLogSpot(id) | Self::EquitySpotDelta(id) => {
                ConvertibleImFactor::EquityLogSpot(id.clone())
            }
            Self::DomesticRateState => ConvertibleImFactor::DomesticRateState,
            Self::IssuerLogHazard(id) | Self::IssuerHazardIntensity(id) => {
                ConvertibleImFactor::IssuerLogHazard(id.clone())
            }
        }
    }
}
pub struct ConvertibleCrossFactorPreparation<'a, const F: usize> {
    pub factors: [ConvertibleCrossFactor; F],
    pub scope: ConvertibleCrossFactorScope,
    pub margin: ConvertibleMarginCapitalConfig<'a>,
    pub im_mapping: &'a [ConvertibleImFactorMapping],
    pub settlement_cash: &'a [ConvertibleSettlementCashTape<'a>],
}
#[derive(Clone)]
struct SpatialCash {
    sim: usize,
    jet: ccb::ChebyshevJet3DOrder3,
}
#[derive(Clone)]
struct SpatialNode {
    jet: ccb::ChebyshevJet3DOrder3,
    payments: Vec<SpatialCash>,
    kink: bool,
}
type SpatialTape = Vec<Vec<SpatialNode>>;
pub struct PreparedConvertibleCrossFactorCache<'a, const F: usize> {
    pub(super) owner: &'a PreparedConvertibleNettingSetXva<'a>,
    pub(super) factors: [ConvertibleCrossFactor; F],
    pub(super) mapping: Vec<ConvertibleImFactorMapping>,
    config: OwnedMarginConfig,
    units: Vec<Arc<SpatialTape>>,
    scalar_units: Vec<Arc<Vec<Vec<LedgerNode<f64>>>>>,
    scalar_laws: Vec<CrossFactorLedgerPath<f64>>,
    dividend_kinks: Vec<Vec<bool>>,
    workspace_bytes: usize,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleCrossFactorCurvatureReport<const F: usize> {
    pub netting_set_id: String,
    pub as_of: Date,
    pub currency: ccb::Currency,
    pub factors: [ConvertibleCrossFactor; F],
    pub scope: ConvertibleCrossFactorScope,
    /// [CVA, DVA, FCA, FBA, MVA, FVA, KVA, clean, total_cost, all_in].
    pub channels: [Dual2<F>; 10],
    pub standard_errors: Option<[f64; 10]>,
    pub gradient_standard_errors: [Option<[f64; 10]>; F],
    pub hessian_standard_errors: [[Option<[f64; 10]>; F]; F],
    pub status: RiskChannelStatus,
    pub expected_posted_im: Vec<f64>,
    pub times: Vec<f64>,
    pub workspace_bytes: usize,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleCrossFactorCurvatureSummary {
    pub netting_set_id: String,
    pub as_of: Date,
    pub currency: ccb::Currency,
    pub factors: Vec<ConvertibleCrossFactor>,
    pub scope: ConvertibleCrossFactorScope,
    pub values: [f64; 10],
    pub gradients: Vec<[f64; 10]>,
    pub hessians: Vec<Vec<[f64; 10]>>,
    pub standard_errors: Option<[f64; 10]>,
    pub gradient_standard_errors: Vec<Option<[f64; 10]>>,
    pub hessian_standard_errors: Vec<Vec<Option<[f64; 10]>>>,
    pub status: RiskChannelStatus,
    pub expected_posted_im: Vec<f64>,
    pub times: Vec<f64>,
    pub workspace_bytes: usize,
}
impl<const F: usize> ConvertibleCrossFactorCurvatureReport<F> {
    pub fn to_summary(&self) -> ConvertibleCrossFactorCurvatureSummary {
        ConvertibleCrossFactorCurvatureSummary {
            netting_set_id: self.netting_set_id.clone(),
            as_of: self.as_of,
            currency: self.currency.clone(),
            factors: self.factors.to_vec(),
            scope: self.scope,
            values: self.channels.map(|x| x.val),
            gradients: (0..F).map(|i| self.channels.map(|x| x.d1[i])).collect(),
            hessians: (0..F)
                .map(|i| (0..F).map(|j| self.channels.map(|x| x.d2[i][j])).collect())
                .collect(),
            standard_errors: self.standard_errors,
            gradient_standard_errors: self.gradient_standard_errors.to_vec(),
            hessian_standard_errors: self
                .hessian_standard_errors
                .iter()
                .map(|r| r.to_vec())
                .collect(),
            status: self.status,
            expected_posted_im: self.expected_posted_im.clone(),
            times: self.times.clone(),
            workspace_bytes: self.workspace_bytes,
        }
    }
}
fn identities<T: SensitivityImScalar>(v: &mut [T; 10]) {
    v[5] = v[2] - v[3] + v[4];
    v[8] = v[0] - v[1] + v[5] + v[6];
    v[9] = v[7] - v[8];
}
impl ConvertibleCrossFactorCurvatureSummary {
    pub fn validate(&self) -> Result<(), AscotXvaError> {
        let f = self.factors.len();
        let valid = |v: &[f64; 10]| {
            let mut expected = *v;
            identities(&mut expected);
            v.iter().all(|x| x.is_finite())
                && [5, 8, 9]
                    .into_iter()
                    .all(|k| netting_near(v[k], expected[k]))
        };
        if !(1..=12).contains(&f)
            || self.netting_set_id.trim().is_empty()
            || self
                .factors
                .iter()
                .enumerate()
                .any(|(i, x)| self.factors[..i].contains(x))
            || self.gradients.len() != f
            || self.hessians.len() != f
            || self.hessians.iter().any(|r| r.len() != f)
            || self.gradient_standard_errors.len() != f
            || self.hessian_standard_errors.len() != f
            || self.hessian_standard_errors.iter().any(|r| r.len() != f)
            || !valid(&self.values)
            || self
                .gradients
                .iter()
                .chain(self.hessians.iter().flatten())
                .any(|v| !valid(v))
            || !valid_se(self.standard_errors)
            || self
                .gradient_standard_errors
                .iter()
                .chain(self.hessian_standard_errors.iter().flatten())
                .any(|v| !valid_se(*v))
            || self.expected_posted_im.len() != self.times.len()
            || self.expected_posted_im.iter().any(|v| !nonnegative(*v))
            || self.times.iter().any(|x| !nonnegative(*x))
            || self.times.windows(2).any(|w| w[0] >= w[1])
            || self.workspace_bytes > MEMORY_LIMIT
        {
            return Err(netting_input("invalid cross-factor summary"));
        }
        for i in 0..f {
            for j in 0..f {
                if self.hessians[i][j] != self.hessians[j][i] {
                    return Err(netting_input("asymmetric cross-factor Hessian"));
                }
            }
        }
        Ok(())
    }
    /// Pure quadratic contribution, diagonal halves plus each mixed pair once.
    pub fn second_order_shock(&self, shocks: &[f64]) -> Result<[f64; 10], AscotXvaError> {
        self.validate()?;
        if shocks.len() != self.factors.len() || shocks.iter().any(|x| !x.is_finite()) {
            return Err(netting_input("invalid cross-factor shock"));
        }
        let mut out = [0.0; 10];
        for i in 0..shocks.len() {
            for j in i..shocks.len() {
                for (k, v) in out.iter_mut().enumerate() {
                    *v += self.hessians[i][j][k]
                        * shocks[i]
                        * shocks[j]
                        * if i == j { 0.5 } else { 1.0 };
                }
            }
        }
        identities(&mut out);
        if out.iter().any(|v| !v.is_finite()) {
            return Err(netting_input("shock attribution overflow"));
        }
        Ok(out)
    }
}
const MEMORY_LIMIT: usize = 64 * 1024 * 1024;

pub fn prepare_convertible_cross_factor_curvature<'a, const F: usize>(
    owner: &'a PreparedConvertibleNettingSetXva<'a>,
    request: &ConvertibleCrossFactorPreparation<'_, F>,
) -> Result<PreparedConvertibleCrossFactorCache<'a, F>, AscotXvaError> {
    if !(1..=12).contains(&F)
        || request
            .factors
            .iter()
            .enumerate()
            .any(|(i, f)| request.factors[..i].contains(f))
        || request.im_mapping.len() != request.margin.factor_mapping.len()
        || request
            .im_mapping
            .iter()
            .zip(request.margin.factor_mapping)
            .any(|(a, b)| a.local() != *b)
        || request
            .settlement_cash
            .iter()
            .flat_map(|t| t.paths.iter().flatten())
            .any(|r| !r.parameter_tangents.is_empty())
    {
        return Err(netting_input("invalid cross-factor preparation"));
    }
    for f in &request.factors {
        let known = match f {
            ConvertibleCrossFactor::DomesticShortRate => true,
            ConvertibleCrossFactor::EquitySpot { equity_id } => {
                owner.trades.iter().any(|t| t.equity_id == equity_id)
            }
            ConvertibleCrossFactor::IssuerLogHazard { issuer_id } => {
                owner.trades.iter().any(|t| t.issuer_id == issuer_id)
            }
        };
        if !known {
            return Err(netting_input("unknown cross-factor entity"));
        }
    }
    let mut config = OwnedMarginConfig::new(owner, &request.margin)?;
    config.order3 = true;
    install_cash_tapes(owner, &owner.trades, &mut config, request.settlement_cash)?;
    // Retained compact spatial jets plus a single path's full J/K, ledger, and paired output rows.
    let bytes = owner
        .paths
        .len()
        .checked_mul(owner.mark_indices.len())
        .and_then(|n| n.checked_mul(owner.trades.len()))
        .and_then(|n| {
            n.checked_mul(
                std::mem::size_of::<SpatialNode>()
                    + owner.times.len() * std::mem::size_of::<SpatialCash>(),
            )
        })
        .and_then(|n| {
            owner
                .times
                .len()
                .checked_mul(
                    (owner.equity_indices.iter().max().copied().unwrap_or(0) + 1) * 3
                        + config.mapping.len() * 2
                        + 32,
                )
                .and_then(|m| m.checked_mul(std::mem::size_of::<Dual2<F>>()))
                .and_then(|m| n.checked_add(m))
        })
        .and_then(|n| {
            owner
                .paths
                .len()
                .checked_mul(20 * std::mem::size_of::<Dual2<F>>())
                .and_then(|m| n.checked_add(m))
        })
        .ok_or(netting_input("cross-factor workspace overflow"))?;
    let scalar_bytes = owner
        .paths
        .len()
        .checked_mul(owner.mark_indices.len())
        .and_then(|n| {
            n.checked_mul(
                owner.trades.len()
                    * (std::mem::size_of::<LedgerNode<f64>>() + config.mapping.len() * 8),
            )
        })
        .and_then(|n| {
            owner
                .paths
                .len()
                .checked_mul(owner.times.len() * (16 + 24 * owner.trades.len()))
                .and_then(|m| n.checked_add(m))
        })
        .ok_or(netting_input("cross-factor scalar workspace overflow"))?;
    let bytes = bytes
        .checked_add(scalar_bytes)
        .ok_or(netting_input("cross-factor workspace overflow"))?;
    if bytes > MEMORY_LIMIT {
        return Err(netting_input("cross-factor workspace exceeds 64 MiB"));
    }
    let mut units: Vec<Arc<SpatialTape>> = Vec::new();
    for (i, t) in owner.trades.iter().enumerate() {
        let reused = owner.trades[..i].iter().position(|u| {
            u.equity_id == t.equity_id
                && u.issuer_id == t.issuer_id
                && u.prepared.contract() == t.prepared.contract()
                && u.payoff == t.payoff
                && std::ptr::eq(u.surface, t.surface)
                && same_unit_responses(&config, t.trade_id, u.trade_id)
                && !matches!(t.payoff, ConvertibleExposurePayoff::Ascot { .. })
        });
        if let Some(j) = reused {
            units.push(units[j].clone());
            continue;
        }
        let view = owner.trade_view(i);
        let paths = (0..owner.paths.len())
            .map(|p| {
                spatial_unit(
                    owner,
                    &view,
                    p,
                    &owner.policy[i],
                    &owner.actions[p][i],
                    &config,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        units.push(Arc::new(paths));
    }
    let dividend_kinks = (0..owner.paths.len())
        .map(|p| {
            let sampled = owner.sampler.sample_path_with_tangents(
                owner.config.seed ^ 0x4556_414c_5541_5445,
                p,
                &[ccb::HybridCbRiskDirection::InitialLogSpot { equity_index: 0 }],
            )?;
            Ok(sampled
                .tangents
                .iter()
                .map(|r| r[0].at_dividend_kink)
                .collect())
        })
        .collect::<Result<Vec<_>, AscotXvaError>>()?;
    let mut cache = PreparedConvertibleCrossFactorCache {
        owner,
        factors: request.factors.clone(),
        mapping: request.im_mapping.to_vec(),
        config,
        units,
        dividend_kinks,
        workspace_bytes: bytes,
        scalar_units: Vec::new(),
        scalar_laws: Vec::new(),
    };
    cache.scalar_laws = (0..owner.paths.len())
        .map(|p| cache.path(p))
        .collect::<Result<_, _>>()?;
    for i in 0..owner.trades.len() {
        if let Some(j) = cache.units[..i]
            .iter()
            .position(|u| Arc::ptr_eq(u, &cache.units[i]))
        {
            cache.scalar_units.push(cache.scalar_units[j].clone());
        } else {
            let unit = (0..owner.paths.len())
                .map(|p| cache.unit_tape(i, p, &cache.scalar_laws[p]))
                .collect::<Result<Vec<_>, _>>()?;
            cache.scalar_units.push(Arc::new(unit));
        }
    }
    Ok(cache)
}

fn spatial_unit(
    owner: &PreparedConvertibleNettingSetXva<'_>,
    view: &NettingTradeView<'_, '_>,
    p: usize,
    policy: &[AscotBasis],
    frozen: &[NettingAction],
    cfg: &OwnedMarginConfig,
) -> Result<Vec<SpatialNode>, AscotXvaError> {
    let mut queries = NettingQueries::default();
    let nodes = owner.trade_path_for(
        &owner.paths[p],
        view,
        p,
        ConvertibleNettingMarkMode::SurfaceOnly,
        Some(policy),
        Some(frozen),
        &mut queries,
    )?;
    if queries.outside != 0 {
        return Err(netting_input("cross-factor path left surface domain"));
    }
    let rows = cfg
        .settlement_cash
        .iter()
        .find(|t| t.binding.trade_id == view.trade.trade_id)
        .map_or(&[][..], |t| t.paths[p].as_slice());
    let mut ordinal = 0;
    let mut consumed = 0;
    let mut work = ConvertibleMarginWork::default();
    let mut out = Vec::new();
    for (k, node) in nodes.iter().enumerate() {
        let state = owner.paths[p][owner.mark_indices[k]].equity_states[view.equity];
        let mut kink = false;
        let (j, third) =
            owner.margin_spatial_jet(view, k, state, node, policy, cfg, &mut work, &mut kink)?;
        let jet = ccb::ChebyshevJet3DOrder3 {
            value: node.value,
            gradient: j.gradient,
            hessian_upper: j.hessian_upper,
            third_upper: third,
        };
        let mut payments = Vec::new();
        for payment in &node.payments {
            let mut cash = ccb::ChebyshevJet3DOrder3 {
                value: payment.amount,
                ..Default::default()
            };
            let state = owner.paths[p][payment.sim].equity_states[view.equity];
            let supplied = rows.iter().find(|r| r.payment_ordinal == ordinal);
            if let Some(r) = supplied {
                validate_cash_payment(view, payment, node.action, ordinal, r)?;
                cash.gradient = r.spatial_gradient;
                cash.hessian_upper = r.spatial_hessian_upper;
                kink |= r.status != RiskChannelStatus::Smooth;
                consumed += 1;
            } else if payment.exercise && payment.amount > 0.0 {
                let c = view.trade.prepared.contract();
                let date = c
                    .valuation_date
                    .add_days((state.horizon_time * 365.0 + 1e-10).floor() as i32);
                let parity = c.outstanding_principal_after_events_at(state.horizon_time)
                    / c.current_conversion_price_on(date)
                    * state.log_spot.exp();
                cash.gradient[0] = parity;
                cash.hessian_upper[0] = parity;
                if !payment.terminal
                    && matches!(view.trade.payoff, ConvertibleExposurePayoff::Ascot { .. })
                {
                    let slice = view
                        .trade
                        .surface
                        .slices()
                        .iter()
                        .find(|s| s.value.horizon_time() == state.horizon_time)
                        .ok_or(netting_input("missing settlement slice"))?;
                    let key = view.contexts[k]
                        .as_ref()
                        .ok_or(netting_input("missing settlement context"))?
                        .event_state_key(&c.calendar);
                    let cb = checked_margin_jet(
                        slice.value.eval_value_gradient_hessian(state, &key)?,
                        &mut kink,
                    )?;
                    if parity <= cb.value {
                        cash.gradient = cb.gradient;
                        cash.hessian_upper = cb.hessian_upper;
                    }
                    if matches!(
                        view.trade.payoff,
                        ConvertibleExposurePayoff::Ascot {
                            strike_convention: AscotStrikeConvention::ModeledFloorPlusFee,
                            ..
                        }
                    ) {
                        let floor = checked_margin_jet(
                            slice.floor.eval_value_gradient_hessian(state, &key)?,
                            &mut kink,
                        )?;
                        for a in 0..3 {
                            cash.gradient[a] -= floor.gradient[a];
                        }
                        for a in 0..6 {
                            cash.hessian_upper[a] -= floor.hessian_upper[a];
                        }
                    }
                }
            }
            kink |= payment.exercise && payment.amount == 0.0;
            payments.push(SpatialCash {
                sim: payment.sim,
                jet: cash,
            });
            ordinal += 1;
        }
        out.push(SpatialNode {
            jet,
            payments,
            kink,
        });
    }
    if consumed != rows.len() {
        return Err(netting_input("extra settlement cash rows"));
    }
    Ok(out)
}

pub(super) struct CrossFactorLedgerPath<T: SensitivityImScalar> {
    pub(super) discounts: Vec<T>,
    pub(super) likelihood: Vec<T>,
    pub(super) states: Vec<Vec<[T; 3]>>,
}
fn recenter<T: SensitivityImScalar>(x: T, value: f64) -> T {
    T::jet(value, |i| x.first(i), |i, j| x.second(i, j))
}
fn matrix(h: [f64; 6]) -> [[f64; 3]; 3] {
    [[h[0], h[1], h[2]], [h[1], h[3], h[4]], [h[2], h[4], h[5]]]
}
/// Full spatial J/K contraction; gradient jets include all ten third derivatives.
fn contract<T: SensitivityImScalar>(jet: ccb::ChebyshevJet3DOrder3, q: [T; 3]) -> (T, [T; 3]) {
    let h = matrix(jet.hessian_upper);
    let value = T::jet(
        jet.value,
        |i| (0..3).map(|a| jet.gradient[a] * q[a].first(i)).sum(),
        |i, j| {
            (0..3)
                .map(|a| {
                    jet.gradient[a] * q[a].second(i, j)
                        + (0..3)
                            .map(|b| h[a][b] * q[a].first(i) * q[b].first(j))
                            .sum::<f64>()
                })
                .sum()
        },
    );
    let gradient = std::array::from_fn(|a| {
        T::jet(
            jet.gradient[a],
            |i| (0..3).map(|b| h[a][b] * q[b].first(i)).sum(),
            |i, j| {
                (0..3)
                    .map(|b| {
                        h[a][b] * q[b].second(i, j)
                            + (0..3)
                                .map(|c| {
                                    third_entry(jet.third_upper, a, b, c)
                                        * q[b].first(i)
                                        * q[c].first(j)
                                })
                                .sum::<f64>()
                    })
                    .sum()
            },
        )
    });
    (value, gradient)
}
impl<const F: usize> PreparedConvertibleCrossFactorCache<'_, F> {
    fn path<T: SensitivityImScalar>(
        &self,
        p: usize,
    ) -> Result<CrossFactorLedgerPath<T>, AscotXvaError> {
        let o = self.owner;
        let outer = &o.paths[p];
        let a = o.trades[0].prepared.model().rate_mean_reversion;
        let ne = outer[0].equity_states.len();
        let ni = outer[0].issuer_defaulted.len();
        let equities: Vec<_> = (0..ne)
            .map(|e| {
                o.trades
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| o.equity_indices[*i] == e)
                    .reduce(|a, b| {
                        if b.1.prepared.times().last() > a.1.prepared.times().last() {
                            b
                        } else {
                            a
                        }
                    })
                    .unwrap()
                    .0
            })
            .collect();
        let issuers: Vec<_> = (0..ni)
            .map(|m| {
                o.trades
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| o.issuer_indices[*i] == m)
                    .max_by(|(_, a), (_, b)| {
                        a.prepared
                            .times()
                            .last()
                            .unwrap()
                            .total_cmp(b.prepared.times().last().unwrap())
                    })
                    .unwrap()
                    .0
            })
            .collect();
        let state = |k: usize, e: usize, axis: usize| {
            let t = o.trades[equities[e]].prepared;
            let time = o.times[k];
            let q = outer[k].equity_states[e];
            let v = [q.log_spot, q.rate_z, q.hazard_y][axis];
            T::jet(
                v,
                |i| match &self.factors[i] {
                    ConvertibleCrossFactor::EquitySpot { equity_id }
                        if axis == 0 && equity_id == o.trades[equities[e]].equity_id =>
                    {
                        1.0 / t.market().spot
                    }
                    ConvertibleCrossFactor::DomesticShortRate if axis == 1 => (-a * time).exp(),
                    ConvertibleCrossFactor::IssuerLogHazard { issuer_id }
                        if axis == 2 && issuer_id == o.trades[equities[e]].issuer_id =>
                    {
                        (-t.model().hazard_mean_reversion * time).exp()
                    }
                    _ => 0.0,
                },
                |i, j| {
                    if axis == 0
                        && i == j
                        && self.factors[i]
                            == (ConvertibleCrossFactor::EquitySpot {
                                equity_id: o.trades[equities[e]].equity_id.into(),
                            })
                    {
                        -1.0 / t.market().spot.powi(2)
                    } else {
                        0.0
                    }
                },
            )
        };
        let mut states = vec![
            (0..ne)
                .map(|e| std::array::from_fn(|axis| state(0, e, axis)))
                .collect::<Vec<_>>(),
        ];
        let mut discounts = vec![T::from_f64(outer[0].discount)];
        let mut likelihood = vec![T::one()];
        let mut score = T::zero();
        for k in 1..outer.len() {
            let left = o.times[k - 1];
            let right = o.times[k];
            let dt = right - left;
            let mut masses = Vec::with_capacity(ni);
            for (m, &trade) in issuers.iter().enumerate() {
                let e = o.equity_indices[trade];
                let prep = o.trades[trade].prepared;
                let h = (state(k - 1, e, 2).exp() + state(k, e, 2).exp())
                    * (0.5 * dt * prep.hazard_scale_at(left));
                if !outer[k - 1].issuer_defaulted[m] {
                    let log = if outer[k].issuer_defaulted[m] {
                        if h.val() <= 0.0 {
                            return Err(netting_input("default with zero hazard mass"));
                        }
                        let r = (-h.val()).exp() / -(-h.val()).exp_m1();
                        T::jet(
                            0.0,
                            |i| r * h.first(i),
                            |i, j| r * h.second(i, j) - r * (1.0 + r) * h.first(i) * h.first(j),
                        )
                    } else {
                        recenter(-h, 0.0)
                    };
                    score += log;
                }
                masses.push(h);
            }
            likelihood.push(T::jet(
                1.0,
                |i| score.first(i),
                |i, j| score.second(i, j) + score.first(i) * score.first(j),
            ));
            let b = ccb::hybrid_amc::hw_b_kernel(a, right);
            let slope = |i| {
                if self.factors[i] == ConvertibleCrossFactor::DomesticShortRate {
                    -b
                } else {
                    0.0
                }
            };
            discounts.push(T::jet(
                outer[k].discount,
                |i| outer[k].discount * slope(i),
                |i, j| outer[k].discount * slope(i) * slope(j),
            ));
            let mut row = Vec::with_capacity(ne);
            for (e, &trade) in equities.iter().enumerate() {
                let prep = o.trades[trade].prepared;
                let m = o.issuer_indices[trade];
                let mut x = states[k - 1][e][0];
                if !outer[k].issuer_defaulted[m] && left < *prep.times().last().unwrap() {
                    let dr = ccb::hybrid_amc::hw_b_kernel(a, dt) * (-a * left).exp();
                    x += T::jet(
                        0.0,
                        |i| {
                            if self.factors[i] == ConvertibleCrossFactor::DomesticShortRate {
                                dr
                            } else {
                                0.0
                            }
                        },
                        |_, _| 0.0,
                    );
                    let eta = prep.model().default_stock_jump_fraction;
                    let h = masses[m];
                    let q = (-h.val()).exp();
                    let gp = if eta == 1.0 {
                        1.0
                    } else {
                        eta * q / (1.0 - eta + eta * q)
                    };
                    x += T::jet(
                        0.0,
                        |i| gp * h.first(i),
                        |i, j| gp * h.second(i, j) - gp * (1.0 - gp) * h.first(i) * h.first(j),
                    );
                    let dividends: Vec<_> = prep
                        .market()
                        .dividends
                        .iter()
                        .filter(|d| {
                            let t = (d.date - prep.market().valuation_date) as f64 / 365.0;
                            t > left + 1e-12 && t <= right + 1e-12
                        })
                        .collect();
                    let final_x = outer[k].equity_states[e].log_spot;
                    if !dividends.is_empty() && final_x <= 1e-12_f64.ln() {
                        x = T::zero();
                    } else {
                        let mut after = final_x.exp();
                        let mut ratios = Vec::new();
                        for d in dividends.iter().rev() {
                            let before = after + d.amount;
                            ratios.push(before / after);
                            after = before;
                        }
                        for ratio in ratios.into_iter().rev() {
                            x = T::jet(
                                x.val(),
                                |i| ratio * x.first(i),
                                |i, j| {
                                    ratio * x.second(i, j)
                                        + ratio * (1.0 - ratio) * x.first(i) * x.first(j)
                                },
                            );
                        }
                    }
                }
                row.push([
                    recenter(x, outer[k].equity_states[e].log_spot),
                    state(k, e, 1),
                    state(k, e, 2),
                ]);
            }
            states.push(row);
        }
        if discounts
            .iter()
            .chain(&likelihood)
            .chain(states.iter().flatten().flatten())
            .any(|x| !x.finite())
        {
            return Err(AscotXvaError::Numerical("cross-factor path jet overflow"));
        }
        Ok(CrossFactorLedgerPath {
            discounts,
            likelihood,
            states,
        })
    }
    fn unit_tape<T: SensitivityImScalar>(
        &self,
        i: usize,
        p: usize,
        law: &CrossFactorLedgerPath<T>,
    ) -> Result<Vec<LedgerNode<T>>, AscotXvaError> {
        let o = self.owner;
        let t = &o.trades[i];
        let mut tape = Vec::with_capacity(o.mark_indices.len());
        let e = o.equity_indices[i];
        let mut paid = T::zero();
        for (k, node) in self.units[i][p].iter().enumerate() {
            let sim = o.mark_indices[k];
            let q = law.states[sim][e];
            let (value, grad) = contract(node.jet, q);
            for cash in &node.payments {
                paid += contract(cash.jet, law.states[cash.sim][e]).0 * law.discounts[cash.sim];
            }
            let factors = self
                .mapping
                .iter()
                .map(|f| match f {
                    ConvertibleImFactorMapping::EquityLogSpot(id) if id == t.equity_id => grad[0],
                    ConvertibleImFactorMapping::EquitySpotDelta(id) if id == t.equity_id => {
                        grad[0] / q[0].exp()
                    }
                    ConvertibleImFactorMapping::DomesticRateState => grad[1],
                    ConvertibleImFactorMapping::IssuerLogHazard(id) if id == t.issuer_id => grad[2],
                    ConvertibleImFactorMapping::IssuerHazardIntensity(id) if id == t.issuer_id => {
                        let scale = t.prepared.hazard_scale_at(o.times[sim]);
                        if scale == 0.0 && !margin_active(grad[2]) && grad[2].val() == 0.0 {
                            T::zero()
                        } else {
                            grad[2] / (q[2].exp() * scale)
                        }
                    }
                    _ => T::zero(),
                })
                .collect();
            let unit = LedgerNode {
                value,
                paid,
                factors,
                cash_second: Vec::new(),
                factor_second: Vec::new(),
                kink: node.kink || self.dividend_kinks[p][sim],
            };
            tape.push(unit);
        }
        if tape
            .iter()
            .any(|n| !n.value.finite() || !n.paid.finite() || n.factors.iter().any(|x| !x.finite()))
        {
            return Err(AscotXvaError::Numerical("cross-factor unit overflow"));
        }
        Ok(tape)
    }
    fn tape<T: SensitivityImScalar>(
        &self,
        p: usize,
        law: &CrossFactorLedgerPath<T>,
        remaining: &[f64],
    ) -> Result<Vec<LedgerNode<T>>, AscotXvaError> {
        let mut tape = vec![LedgerNode::zero(self.mapping.len()); self.owner.mark_indices.len()];
        for (i, t) in self.owner.trades.iter().enumerate() {
            let quantity =
                T::from_f64(remaining[i] / t.prepared.contract().spec.spec.face_per_unit);
            for (node, unit) in tape.iter_mut().zip(self.unit_tape(i, p, law)?) {
                node.add_scaled(&unit, quantity);
            }
        }
        if tape
            .iter()
            .any(|n| !n.value.finite() || !n.paid.finite() || n.factors.iter().any(|x| !x.finite()))
        {
            return Err(AscotXvaError::Numerical(
                "cross-factor unit aggregation overflow",
            ));
        }
        Ok(tape)
    }
}

fn cross_risk() -> NettingXvaRiskConfig {
    NettingXvaRiskConfig {
        factors: Vec::new(),
        scope: NettingXvaRiskScope::FrozenSurfacePathLaw,
        include_trade_marginals: false,
        include_removals: false,
    }
}
impl<const F: usize> PreparedConvertibleCrossFactorCache<'_, F> {
    fn run_augmented<T: SensitivityImScalar>(
        &self,
        remaining: &[f64],
        hedges: &[(&ConvertibleHedgeInstrumentSpec, f64)],
        extra: &impl Fn(
            &mut [LedgerNode<T>],
            &CrossFactorLedgerPath<T>,
            usize,
        ) -> Result<(), AscotXvaError>,
    ) -> Result<LedgerRun<T>, AscotXvaError> {
        if remaining.len() != self.owner.trades.len() || remaining.iter().any(|q| !q.is_finite()) {
            return Err(netting_input("invalid remaining source quantities"));
        }
        let n = self.owner.config.exposure_horizon_count;
        let np = self.owner.paths.len();
        let mut out = LedgerRun {
            paths: Vec::with_capacity(np),
            profiles: std::array::from_fn(|_| vec![0.0; n]),
            pfe: Vec::new(),
            vm: vec![0.0; n],
            vm_transfer: vec![0.0; n],
            kink: false,
        };
        for p in 0..np {
            let law = self.path::<T>(p)?;
            let mut tape = self.tape(p, &law, remaining)?;
            for &(spec, quantity) in hedges {
                self.add_hedge(&mut tape, &law, p, spec, quantity)?;
            }
            extra(&mut tape, &law, p)?;
            let run = self.owner.run_margin_impl(
                &[tape],
                &self.config,
                &cross_risk(),
                &[],
                &[],
                false,
                p,
                Some(&law),
            )?;
            out.kink |= run.kink;
            out.paths.push(run.paths[0]);
            for j in 0..5 {
                for k in 0..n {
                    out.profiles[j][k] += run.profiles[j][k] / np as f64;
                }
            }
            for k in 0..n {
                out.vm[k] += run.vm[k] / np as f64;
                out.vm_transfer[k] += run.vm_transfer[k] / np as f64;
            }
        }
        if out.profiles.iter().flatten().any(|x| !nonnegative(*x)) {
            return Err(AscotXvaError::Numerical("cross-factor profile overflow"));
        }
        Ok(out)
    }
    fn run_scalar(
        &self,
        remaining: &[f64],
        hedges: &[(&ConvertibleHedgeInstrumentSpec, f64)],
    ) -> Result<LedgerRun<f64>, AscotXvaError> {
        self.run_scalar_augmented(remaining, hedges, &|_, _, _| Ok(()))
    }
    pub(super) fn run_scalar_augmented(
        &self,
        remaining: &[f64],
        hedges: &[(&ConvertibleHedgeInstrumentSpec, f64)],
        extra: &impl Fn(
            &mut [LedgerNode<f64>],
            &CrossFactorLedgerPath<f64>,
            usize,
        ) -> Result<(), AscotXvaError>,
    ) -> Result<LedgerRun<f64>, AscotXvaError> {
        if remaining.len() != self.owner.trades.len() || remaining.iter().any(|q| !q.is_finite()) {
            return Err(netting_input("invalid remaining source quantities"));
        }
        let n = self.owner.config.exposure_horizon_count;
        let np = self.owner.paths.len();
        let mut out = LedgerRun {
            paths: Vec::with_capacity(np),
            profiles: std::array::from_fn(|_| vec![0.0; n]),
            pfe: Vec::new(),
            vm: vec![0.0; n],
            vm_transfer: vec![0.0; n],
            kink: false,
        };
        for p in 0..np {
            let law = &self.scalar_laws[p];
            let mut tape =
                vec![LedgerNode::zero(self.mapping.len()); self.owner.mark_indices.len()];
            for (i, t) in self.owner.trades.iter().enumerate() {
                let quantity = remaining[i] / t.prepared.contract().spec.spec.face_per_unit;
                for (node, unit) in tape.iter_mut().zip(&self.scalar_units[i][p]) {
                    node.add_scaled(unit, quantity);
                }
            }
            for &(spec, quantity) in hedges {
                self.add_hedge(&mut tape, law, p, spec, quantity)?;
            }
            extra(&mut tape, law, p)?;
            let run = self.owner.run_margin_impl(
                &[tape],
                &self.config,
                &cross_risk(),
                &[],
                &[],
                false,
                p,
                Some(law),
            )?;
            out.kink |= run.kink;
            out.paths.push(run.paths[0]);
            for j in 0..5 {
                for k in 0..n {
                    out.profiles[j][k] += run.profiles[j][k] / np as f64;
                }
            }
            for k in 0..n {
                out.vm[k] += run.vm[k] / np as f64;
                out.vm_transfer[k] += run.vm_transfer[k] / np as f64;
            }
        }
        if out.profiles.iter().flatten().any(|x| !nonnegative(*x)) {
            return Err(AscotXvaError::Numerical("cross-factor profile overflow"));
        }
        Ok(out)
    }
    fn report(
        &self,
        remaining: &[f64],
        hedges: &[(&ConvertibleHedgeInstrumentSpec, f64)],
    ) -> Result<ConvertibleCrossFactorCurvatureReport<F>, AscotXvaError> {
        self.report_augmented(remaining, hedges, &|_, _, _| Ok(()))
    }
    pub(super) fn report_augmented(
        &self,
        remaining: &[f64],
        hedges: &[(&ConvertibleHedgeInstrumentSpec, f64)],
        extra: &impl Fn(
            &mut [LedgerNode<Dual2<F>>],
            &CrossFactorLedgerPath<Dual2<F>>,
            usize,
        ) -> Result<(), AscotXvaError>,
    ) -> Result<ConvertibleCrossFactorCurvatureReport<F>, AscotXvaError> {
        let run = self.run_augmented::<Dual2<F>>(remaining, hedges, extra)?;
        let mut channels = [Dual2::zero(); 10];
        for row in &run.paths {
            for k in 0..10 {
                channels[k] += row[k] / run.paths.len() as f64;
            }
        }
        identities(&mut channels);
        // Algebraically symmetric contractions are stored in a single canonical triangle.
        for x in &mut channels {
            for i in 0..F {
                for j in 0..i {
                    x.d2[i][j] = x.d2[j][i];
                }
            }
        }
        let se = |lane: Option<usize>, second: Option<usize>| {
            paired_margin_se(
                &run.paths
                    .iter()
                    .map(|r| {
                        r.map(|x| match (lane, second) {
                            (Some(i), Some(j)) => x.d2[i][j],
                            (Some(i), None) => x.d1[i],
                            _ => x.val,
                        })
                    })
                    .collect::<Vec<_>>(),
            )
        };
        let report = ConvertibleCrossFactorCurvatureReport {
            netting_set_id: self.owner.config.csa.netting_set_id.into(),
            as_of: self.owner.trades[0].prepared.contract().valuation_date,
            currency: self.owner.config.csa.currency.clone(),
            factors: self.factors.clone(),
            scope: ConvertibleCrossFactorScope::FrozenSurrogatePathLaw,
            channels,
            standard_errors: se(None, None),
            gradient_standard_errors: std::array::from_fn(|i| se(Some(i), None)),
            hessian_standard_errors: std::array::from_fn(|i| {
                std::array::from_fn(|j| se(Some(i), Some(j)))
            }),
            status: stress_status(self.owner, &self.config, run.kink),
            expected_posted_im: run.profiles[0].clone(),
            times: self.owner.config.horizon_times[..self.owner.config.exposure_horizon_count]
                .to_vec(),
            workspace_bytes: self.workspace_bytes,
        };
        report.to_summary().validate()?;
        Ok(report)
    }
}
pub fn evaluate_convertible_cross_factor_curvature<const F: usize>(
    cache: &PreparedConvertibleCrossFactorCache<'_, F>,
) -> Result<ConvertibleCrossFactorCurvatureReport<F>, AscotXvaError> {
    cache.report(
        &cache
            .owner
            .trades
            .iter()
            .map(|t| t.signed_face_notional)
            .collect::<Vec<_>>(),
        &[],
    )
}

#[derive(Clone, Debug, PartialEq)]
pub enum ConvertibleCrossFactorHedgeInstrument {
    EquitySpotUnit {
        equity_id: String,
    },
    EquityForwardProxy {
        equity_id: String,
        strike: f64,
    },
    /// Linear local-state swap proxy, not a calibrated tenor curve instrument.
    DomesticRateSwapProxy {
        fixed_rate: f64,
        dv01_scale: f64,
    },
    /// Local intensity CDS proxy, not quoted CDS calibration risk.
    IssuerHazardCdsProxy {
        issuer_id: String,
        strike_intensity: f64,
        loss_given_default: f64,
    },
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleHedgeInstrumentSpec {
    pub id: String,
    pub netting_set_id: String,
    pub instrument: ConvertibleCrossFactorHedgeInstrument,
    /// Positive cash paid per positive unit at inception.
    pub purchase_cash_per_unit: f64,
    pub execution: ConvertibleHedgeExecutionCost,
    pub maturity: f64,
    /// Payment times and accrual weights; final payment must be at maturity.
    pub payments: Vec<(f64, f64)>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleHedgeAxisSpec {
    pub hedge: ConvertibleHedgeInstrumentSpec,
    pub quantities: Vec<f64>,
}
impl<const F: usize> PreparedConvertibleCrossFactorCache<'_, F> {
    fn hedge_equity(&self, h: &ConvertibleHedgeInstrumentSpec) -> Result<usize, AscotXvaError> {
        let index = match &h.instrument {
            ConvertibleCrossFactorHedgeInstrument::EquitySpotUnit { equity_id }
            | ConvertibleCrossFactorHedgeInstrument::EquityForwardProxy { equity_id, .. } => self
                .owner
                .trades
                .iter()
                .position(|t| t.equity_id == equity_id),
            ConvertibleCrossFactorHedgeInstrument::IssuerHazardCdsProxy { issuer_id, .. } => self
                .owner
                .trades
                .iter()
                .position(|t| t.issuer_id == issuer_id),
            ConvertibleCrossFactorHedgeInstrument::DomesticRateSwapProxy { .. } => Some(0),
        }
        .ok_or(netting_input("unknown hedge entity"))?;
        Ok(index)
    }
    fn add_hedge<T: SensitivityImScalar>(
        &self,
        tape: &mut [LedgerNode<T>],
        law: &CrossFactorLedgerPath<T>,
        path: usize,
        h: &ConvertibleHedgeInstrumentSpec,
        quantity: f64,
    ) -> Result<(), AscotXvaError> {
        let i = self.hedge_equity(h)?;
        let e = self.owner.equity_indices[i];
        let t = &self.owner.trades[i];
        let retained = |sim: usize| {
            if self.owner.paths[path][sim].issuer_defaulted[self.owner.issuer_indices[i]] {
                1.0 - t.prepared.model().default_stock_jump_fraction
            } else {
                1.0
            }
        };
        let payoff = |sim: usize| {
            let q = law.states[sim][e];
            match h.instrument {
                ConvertibleCrossFactorHedgeInstrument::EquitySpotUnit { .. } => {
                    q[0].exp() * retained(sim)
                }
                ConvertibleCrossFactorHedgeInstrument::EquityForwardProxy { strike, .. } => {
                    q[0].exp() * retained(sim) - strike
                }
                ConvertibleCrossFactorHedgeInstrument::DomesticRateSwapProxy {
                    fixed_rate,
                    dv01_scale,
                } => (q[1] - fixed_rate) * dv01_scale,
                ConvertibleCrossFactorHedgeInstrument::IssuerHazardCdsProxy {
                    strike_intensity,
                    loss_given_default,
                    ..
                } => {
                    (q[2].exp()
                        * t.prepared
                            .hazard_scale_at(self.owner.times[sim].min(h.maturity - f64::EPSILON))
                        - strike_intensity)
                        * loss_given_default
                }
            }
        };
        let mut paid = T::zero();
        let mut previous = -1.0;
        for (k, node) in tape.iter_mut().enumerate() {
            let sim = self.owner.mark_indices[k];
            let time = self.owner.times[sim];
            let q = law.states[sim][e];
            for &(at, w) in &h.payments {
                if at > previous && at <= time {
                    let pay_sim =
                        self.owner
                            .times
                            .iter()
                            .position(|x| *x == at)
                            .ok_or(netting_input(
                                "hedge payment absent from native simulation grid",
                            ))?;
                    paid += payoff(pay_sim) * w * law.discounts[pay_sim];
                }
            }
            let remaining: f64 = h
                .payments
                .iter()
                .filter(|(at, _)| *at > time)
                .map(|(_, w)| w)
                .sum();
            let value = payoff(sim) * remaining;
            let native = match &h.instrument {
                ConvertibleCrossFactorHedgeInstrument::EquitySpotUnit { .. }
                | ConvertibleCrossFactorHedgeInstrument::EquityForwardProxy { .. } => [
                    q[0].exp() * (remaining * retained(sim)),
                    T::zero(),
                    T::zero(),
                ],
                ConvertibleCrossFactorHedgeInstrument::DomesticRateSwapProxy {
                    dv01_scale, ..
                } => [T::zero(), T::from_f64(dv01_scale * remaining), T::zero()],
                ConvertibleCrossFactorHedgeInstrument::IssuerHazardCdsProxy {
                    loss_given_default,
                    ..
                } => [
                    T::zero(),
                    T::zero(),
                    q[2].exp()
                        * (t.prepared.hazard_scale_at(time) * loss_given_default * remaining),
                ],
            };
            let factors = self
                .mapping
                .iter()
                .map(|f| match f {
                    ConvertibleImFactorMapping::EquityLogSpot(id) if id == t.equity_id => native[0],
                    ConvertibleImFactorMapping::EquitySpotDelta(id) if id == t.equity_id => {
                        native[0] / q[0].exp()
                    }
                    ConvertibleImFactorMapping::DomesticRateState => native[1],
                    ConvertibleImFactorMapping::IssuerLogHazard(id) if id == t.issuer_id => {
                        native[2]
                    }
                    ConvertibleImFactorMapping::IssuerHazardIntensity(id)
                        if id == t.issuer_id && remaining != 0.0 =>
                    {
                        native[2] / (q[2].exp() * t.prepared.hazard_scale_at(time))
                    }
                    _ => T::zero(),
                })
                .collect();
            node.add_scaled(
                &LedgerNode {
                    value,
                    paid,
                    factors,
                    cash_second: Vec::new(),
                    factor_second: Vec::new(),
                    kink: false,
                },
                T::from_f64(quantity),
            );
            previous = time;
        }
        Ok(())
    }
}
pub struct ConvertibleCompressionHedgeScenario<'a, const F: usize> {
    pub scenario_id: &'a str,
    pub sets: &'a [PreparedConvertibleCrossFactorCache<'a, F>],
}
pub struct ConvertibleCompressionHedgeRequest<'a> {
    pub compression: ConvertibleCompressionRequest<'a>,
    pub hedges: &'a [ConvertibleHedgeAxisSpec],
}
pub struct PreparedConvertibleCompressionHedgeGrid<'a, const F: usize = 5> {
    scenes: &'a [ConvertibleCompressionHedgeScenario<'a, F>],
    legs: Vec<ConvertibleCompressionLeg>,
    groups: Vec<ConvertibleCompressionGroup>,
    limits: Vec<ConvertibleStressLimit>,
    weights: Vec<(String, f64)>,
    hedges: Vec<ConvertibleHedgeAxisSpec>,
    bindings: Vec<(usize, usize)>,
    hedge_sets: Vec<usize>,
    total: usize,
    budget: usize,
}
/// Exact convex box-QP diagnostic on declared linearized sensitivities, not the nonlinear grid optimum.
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleQuadraticHedgeAdvisory {
    pub quantities: [f64; 3],
    pub objective: f64,
    /// -1 lower, 0 free, +1 upper.
    pub active_bounds: [i8; 3],
}
impl ConvertibleQuadraticHedgeAdvisory {
    pub fn solve(
        hessian: [[f64; 3]; 3],
        linear: [f64; 3],
        lower: [f64; 3],
        upper: [f64; 3],
    ) -> Result<Self, AscotXvaError> {
        if hessian
            .iter()
            .flatten()
            .chain(&linear)
            .chain(&lower)
            .chain(&upper)
            .any(|x| !x.is_finite())
            || (0..3).any(|i| lower[i] > upper[i])
        {
            return Err(netting_input("invalid quadratic hedge inputs"));
        }
        let scale = hessian
            .iter()
            .flatten()
            .fold(0.0_f64, |a, x| a.max(x.abs()));
        let h = nalgebra::Matrix3::from_fn(|i, j| hessian[i][j]);
        if (0..3).any(|i| (0..3).any(|j| (hessian[i][j] - hessian[j][i]).abs() > 1e-12 * scale))
            || (scale > 0.0
                && (h / scale)
                    .symmetric_eigen()
                    .eigenvalues
                    .iter()
                    .any(|x| *x < -1e-12))
        {
            return Err(netting_input(
                "quadratic hedge Hessian must be symmetric PSD",
            ));
        }
        let mut best: Option<Self> = None;
        for code in 0..27 {
            let mut code = code;
            let active = std::array::from_fn(|_| {
                let a = code % 3;
                code /= 3;
                a as i8 - 1
            });
            let mut a = h;
            let mut b = nalgebra::Vector3::from_fn(|i, _| -linear[i]);
            for i in 0..3 {
                if active[i] != 0 {
                    for j in 0..3 {
                        a[(i, j)] = if i == j { 1.0 } else { 0.0 };
                    }
                    b[i] = if active[i] < 0 { lower[i] } else { upper[i] };
                }
            }
            let Some(q) = a.lu().solve(&b) else { continue };
            if q.iter().any(|x| !x.is_finite())
                || (0..3).any(|i| q[i] < lower[i] || q[i] > upper[i])
            {
                continue;
            }
            let gradient = h * q + nalgebra::Vector3::from(linear);
            if (0..3).any(|i| {
                (active[i] < 0 && gradient[i] < -1e-10) || (active[i] > 0 && gradient[i] > 1e-10)
            }) {
                continue;
            }
            let objective = 0.5 * q.dot(&(h * q)) + nalgebra::Vector3::from(linear).dot(&q);
            if !objective.is_finite() {
                return Err(netting_input("quadratic hedge objective overflow"));
            }
            if best.as_ref().is_none_or(|v| objective < v.objective) {
                best = Some(Self {
                    quantities: q.into(),
                    objective,
                    active_bounds: active,
                });
            }
        }
        best.ok_or(netting_input(
            "quadratic hedge has no representable optimum",
        ))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleCompressionHedgeCandidate {
    pub removed_lots: Vec<u64>,
    pub hedge_indices: Vec<usize>,
    pub objective: f64,
    pub feasible: bool,
    pub scenario_values: Vec<[f64; 10]>,
    pub limits: Vec<f64>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleCompressionHedgeReport {
    pub legs: Vec<ConvertibleCompressionLeg>,
    pub hedges: Vec<ConvertibleHedgeAxisSpec>,
    pub selected_hedge_indices: Vec<usize>,
    pub status: HedgeSearchStatus,
    pub selected_removed_lots: Option<Vec<u64>>,
    pub selected_hedge_quantities: Vec<f64>,
    pub settlement_cash: Option<f64>,
    pub hedge_purchase_cash: Option<f64>,
    pub execution_fees: Option<f64>,
    pub objective: Option<f64>,
    pub evaluated_points: usize,
    pub feasible_points: usize,
    pub total_points: usize,
    pub local_set_evaluations: usize,
    pub quadratic_advisory: Option<ConvertibleQuadraticHedgeAdvisory>,
    pub candidates: Vec<ConvertibleCompressionHedgeCandidate>,
    /// Scenario-major then legal-set order. Each winner carries the full joint Hessian.
    pub winner: Vec<ConvertibleCrossFactorCurvatureSummary>,
}
impl ConvertibleCompressionHedgeReport {
    pub fn validate(&self) -> Result<(), AscotXvaError> {
        if self.evaluated_points > self.total_points
            || self.feasible_points > self.evaluated_points
            || self
                .selected_hedge_quantities
                .iter()
                .any(|x| !x.is_finite())
            || self
                .settlement_cash
                .into_iter()
                .chain(self.hedge_purchase_cash)
                .chain(self.execution_fees)
                .chain(self.objective)
                .any(|x| !x.is_finite())
            || self.selected_removed_lots.is_some() != self.objective.is_some()
            || self.selected_removed_lots.is_some() != !self.winner.is_empty()
            || self.candidates.iter().any(|c| {
                !c.objective.is_finite()
                    || c.scenario_values
                        .iter()
                        .flatten()
                        .chain(&c.limits)
                        .any(|x| !x.is_finite())
            })
        {
            return Err(netting_input("invalid compression/hedge report"));
        }
        if self.candidates.len() > self.evaluated_points
            || self.candidates.iter().filter(|c| c.feasible).count() != self.feasible_points
            || self.quadratic_advisory.as_ref().is_some_and(|a| {
                !a.objective.is_finite()
                    || a.quantities.iter().any(|q| !q.is_finite())
                    || a.active_bounds.iter().any(|v| !(-1..=1).contains(v))
            })
        {
            return Err(netting_input(
                "inconsistent co-optimization counts/advisory",
            ));
        }
        if let Some(lots) = &self.selected_removed_lots {
            if lots.len() != self.legs.len()
                || lots
                    .iter()
                    .zip(&self.legs)
                    .any(|(n, l)| *n > l.max_removed_lots)
                || self.selected_hedge_indices.len() != self.hedges.len()
                || self.selected_hedge_quantities.len() != self.hedges.len()
                || self
                    .selected_hedge_indices
                    .iter()
                    .enumerate()
                    .any(|(i, &j)| {
                        self.hedges[i].quantities.get(j).is_none_or(|q| {
                            q.to_bits() != self.selected_hedge_quantities[i].to_bits()
                        })
                    })
                || [
                    self.settlement_cash,
                    self.hedge_purchase_cash,
                    self.execution_fees,
                ]
                .iter()
                .any(Option::is_none)
                || !self.candidates.iter().any(|c| {
                    c.feasible
                        && c.removed_lots == *lots
                        && c.hedge_indices == self.selected_hedge_indices
                        && Some(c.objective.to_bits()) == self.objective.map(f64::to_bits)
                })
                || self
                    .candidates
                    .iter()
                    .any(|c| c.feasible && c.objective < self.objective.unwrap())
            {
                return Err(netting_input("inconsistent co-optimization selection"));
            }
        } else if self.feasible_points != 0
            || !self.selected_hedge_quantities.is_empty()
            || !self.selected_hedge_indices.is_empty()
            || [
                self.settlement_cash,
                self.hedge_purchase_cash,
                self.execution_fees,
            ]
            .iter()
            .any(Option::is_some)
        {
            return Err(netting_input("infeasible co-optimization has a selection"));
        }
        let expected_status = if self.evaluated_points < self.total_points {
            HedgeSearchStatus::BudgetLimitedBestFound
        } else if self.selected_removed_lots.is_some() {
            HedgeSearchStatus::GlobalGridOptimum
        } else {
            HedgeSearchStatus::InfeasibleGrid
        };
        if self.status != expected_status {
            return Err(netting_input("invalid co-optimization completeness status"));
        }
        for r in &self.winner {
            r.validate()?;
        }
        Ok(())
    }
    /// Work counters intentionally differ; all financial fields and every candidate are bit-exact.
    pub fn financial_bits_equal(&self, other: &Self) -> bool {
        let mut a = self.clone();
        let mut b = other.clone();
        a.local_set_evaluations = 0;
        b.local_set_evaluations = 0;
        let (a, b) = (format!("{a:?}"), format!("{b:?}"));
        if a != b {
            return false;
        }
        let split = |c: char| c.is_whitespace() || "[](),:{}".contains(c);
        a.split(split).zip(b.split(split)).all(|(a, b)| {
            match (a.parse::<f64>(), b.parse::<f64>()) {
                (Ok(a), Ok(b)) => a.is_finite() && b.is_finite() && a.to_bits() == b.to_bits(),
                _ => a == b,
            }
        })
    }
}

#[allow(clippy::collapsible_if)]
pub fn prepare_convertible_compression_and_hedge_grid<'a, const F: usize>(
    scenes: &'a [ConvertibleCompressionHedgeScenario<'a, F>],
    request: &ConvertibleCompressionHedgeRequest<'_>,
) -> Result<PreparedConvertibleCompressionHedgeGrid<'a, F>, AscotXvaError> {
    let c = &request.compression;
    if scenes.is_empty()
        || scenes[0].sets.is_empty()
        || scenes.iter().enumerate().any(|(i, s)| {
            s.scenario_id.trim().is_empty()
                || scenes[..i].iter().any(|p| p.scenario_id == s.scenario_id)
                || s.sets.len() != scenes[0].sets.len()
        })
    {
        return Err(netting_input("invalid co-optimization scenarios"));
    }
    let sets = scenes[0].sets;
    for scene in scenes {
        for (k, set) in scene.sets.iter().enumerate() {
            if set.owner.config.csa.currency != sets[0].owner.config.csa.currency
                || set.owner.trades[0].prepared.contract().valuation_date
                    != sets[0].owner.trades[0].prepared.contract().valuation_date
            {
                return Err(netting_input(
                    "co-optimization requires one currency and valuation date",
                ));
            }
            if set.owner.config.csa.netting_set_id != sets[k].owner.config.csa.netting_set_id
                || set.factors != sets[k].factors
                || set.owner.trades.len() != sets[k].owner.trades.len()
                || set
                    .owner
                    .trades
                    .iter()
                    .zip(&sets[k].owner.trades)
                    .any(|(a, b)| {
                        a.trade_id != b.trade_id
                            || a.signed_face_notional != b.signed_face_notional
                            || a.prepared.contract() != b.prepared.contract()
                    })
                || sets[..k].iter().any(|a| {
                    a.owner.config.csa.netting_set_id == set.owner.config.csa.netting_set_id
                })
            {
                return Err(netting_input("co-optimization scenario book mismatch"));
            }
        }
    }
    let scene_ids = scenes
        .iter()
        .map(|s| s.scenario_id.to_owned())
        .collect::<Vec<_>>();
    let mut total = compression_inputs(
        c.legs,
        c.groups,
        c.limits,
        c.scenario_weights,
        c.max_evaluations,
        &scene_ids,
    )?;
    let bindings = c
        .legs
        .iter()
        .map(|l| {
            let s = sets
                .iter()
                .position(|s| s.owner.config.csa.netting_set_id == l.netting_set_id)
                .ok_or(netting_input("unknown compression set"))?;
            let t = sets[s]
                .owner
                .trades
                .iter()
                .position(|t| t.trade_id == l.trade_id)
                .ok_or(netting_input("unknown compression source"))?;
            Ok((s, t))
        })
        .collect::<Result<Vec<_>, AscotXvaError>>()?;
    for g in c.groups.iter().filter(|g| g.preserve_net_claim) {
        let (s, t) = bindings[g.leg_indices[0]];
        let a = &sets[s].owner.trades[t];
        for &j in &g.leg_indices {
            let (s, t) = bindings[j];
            let b = &sets[s].owner.trades[t];
            if a.prepared.contract() != b.prepared.contract()
                || a.prepared.market() != b.prepared.market()
                || a.prepared.model() != b.prepared.model()
                || a.equity_id != b.equity_id
                || a.issuer_id != b.issuer_id
                || a.payoff != b.payoff
            {
                return Err(netting_input(
                    "compression group requires equivalent claims",
                ));
            }
        }
    }
    let mut hedge_sets = Vec::new();
    for (i, axis) in request.hedges.iter().enumerate() {
        let h = &axis.hedge;
        if h.id.trim().is_empty()
            || request.hedges[..i].iter().any(|a| a.hedge.id == h.id)
            || axis.quantities.is_empty()
            || axis.quantities.iter().any(|q| !q.is_finite())
            || axis
                .quantities
                .iter()
                .enumerate()
                .any(|(i, q)| axis.quantities[..i].contains(q))
            || !h.purchase_cash_per_unit.is_finite()
            || !h.execution.validate()
            || !h.maturity.is_finite()
            || h.maturity <= 0.0
            || h.payments.is_empty()
            || h.payments.last().unwrap().0 != h.maturity
            || h.payments
                .iter()
                .any(|(t, w)| !t.is_finite() || *t <= 0.0 || !w.is_finite() || *w <= 0.0)
            || h.payments.windows(2).any(|w| w[0].0 >= w[1].0)
        {
            return Err(netting_input("invalid hedge axis/payment terms"));
        }
        let numeric = match h.instrument {
            ConvertibleCrossFactorHedgeInstrument::EquitySpotUnit { .. } => true,
            ConvertibleCrossFactorHedgeInstrument::EquityForwardProxy { strike, .. } => {
                strike.is_finite()
            }
            ConvertibleCrossFactorHedgeInstrument::DomesticRateSwapProxy {
                fixed_rate,
                dv01_scale,
            } => fixed_rate.is_finite() && dv01_scale.is_finite(),
            ConvertibleCrossFactorHedgeInstrument::IssuerHazardCdsProxy {
                strike_intensity,
                loss_given_default,
                ..
            } => nonnegative(strike_intensity) && (0.0..=1.0).contains(&loss_given_default),
        };
        if !numeric {
            return Err(netting_input("invalid hedge proxy parameters"));
        }
        let s = sets
            .iter()
            .position(|s| s.owner.config.csa.netting_set_id == h.netting_set_id)
            .ok_or(netting_input("unknown hedge legal set"))?;
        for scene in scenes {
            let set = &scene.sets[s];
            set.hedge_equity(h)?;
            if h.payments.iter().any(|(t, _)| !set.owner.times.contains(t)) {
                return Err(netting_input(
                    "hedge payments require prepared native times",
                ));
            }
        }
        hedge_sets.push(s);
        total = total
            .checked_mul(axis.quantities.len())
            .ok_or(netting_input("hedge grid cardinality overflow"))?;
    }
    if request.hedges.len() > 12 {
        return Err(netting_input("too many hedge axes"));
    }
    // Reject unsupported/unbound limits before starting the first candidate.
    for l in c.limits {
        let scene = &scenes[scenes
            .iter()
            .position(|s| s.scenario_id == l.scenario_id)
            .unwrap()];
        let selected: Vec<_> = scene
            .sets
            .iter()
            .filter(|s| {
                l.netting_set_id
                    .as_ref()
                    .is_none_or(|id| id == s.owner.config.csa.netting_set_id)
            })
            .collect();
        if selected.is_empty() {
            return Err(netting_input("unknown co-optimization limit set"));
        }
        if matches!(
            l.metric,
            ConvertibleStressLimitMetric::SpotGammaTotalXva { .. }
        ) {
            return Err(netting_input(
                "nonlinear grid gamma constraints require explicit candidate curvature",
            ));
        }
        if let ConvertibleStressLimitMetric::PostedIm { time } = l.metric {
            if selected.iter().any(|s| {
                !s.owner.config.horizon_times[..s.owner.config.exposure_horizon_count]
                    .contains(&time)
            }) {
                return Err(netting_input(
                    "IM limit requires explicit native observation",
                ));
            }
        }
    }
    Ok(PreparedConvertibleCompressionHedgeGrid {
        scenes,
        legs: c.legs.to_vec(),
        groups: c.groups.to_vec(),
        limits: c.limits.to_vec(),
        weights: c.scenario_weights.to_vec(),
        hedges: request.hedges.to_vec(),
        bindings,
        hedge_sets,
        total,
        budget: c.max_evaluations,
    })
}
#[derive(Clone)]
struct LocalSetScoreProfile {
    values: [f64; 10],
    posted: Vec<f64>,
}
// Complete local state and native scene identity; errors are memoized, never skipped.
type LocalMemo =
    BTreeMap<(usize, usize, Vec<u64>, Vec<usize>), Result<LocalSetScoreProfile, AscotXvaError>>;
fn local_score<const F: usize>(
    set: &PreparedConvertibleCrossFactorCache<'_, F>,
    remaining: &[f64],
    hedges: &[(&ConvertibleHedgeInstrumentSpec, f64)],
) -> Result<LocalSetScoreProfile, AscotXvaError> {
    let run = set.run_scalar(remaining, hedges)?;
    let mut values = [0.0; 10];
    for p in &run.paths {
        for k in 0..10 {
            values[k] += p[k] / run.paths.len() as f64;
        }
    }
    identities(&mut values);
    if values.iter().any(|v| !v.is_finite()) {
        return Err(AscotXvaError::Numerical(
            "local co-optimization score overflow",
        ));
    }
    Ok(LocalSetScoreProfile {
        values,
        posted: run.profiles[0].clone(),
    })
}
pub fn solve_convertible_compression_and_hedge_exact<const F: usize>(
    grid: &PreparedConvertibleCompressionHedgeGrid<'_, F>,
) -> Result<ConvertibleCompressionHedgeReport, AscotXvaError> {
    solve_grid(grid, true)
}
pub fn solve_convertible_compression_and_hedge_exhaustive_reference<const F: usize>(
    grid: &PreparedConvertibleCompressionHedgeGrid<'_, F>,
) -> Result<ConvertibleCompressionHedgeReport, AscotXvaError> {
    solve_grid(grid, false)
}
fn solve_grid<const F: usize>(
    g: &PreparedConvertibleCompressionHedgeGrid<'_, F>,
    memoize: bool,
) -> Result<ConvertibleCompressionHedgeReport, AscotXvaError> {
    let mut memo = LocalMemo::new();
    let mut out = ConvertibleCompressionHedgeReport {
        legs: g.legs.clone(),
        hedges: g.hedges.clone(),
        selected_hedge_indices: Vec::new(),
        status: HedgeSearchStatus::InfeasibleGrid,
        selected_removed_lots: None,
        selected_hedge_quantities: Vec::new(),
        settlement_cash: None,
        hedge_purchase_cash: None,
        execution_fees: None,
        objective: None,
        evaluated_points: 0,
        feasible_points: 0,
        total_points: g.total,
        local_set_evaluations: 0,
        quadratic_advisory: None,
        candidates: Vec::new(),
        winner: Vec::new(),
    };
    let original: Vec<Vec<_>> = g.scenes[0]
        .sets
        .iter()
        .map(|s| {
            s.owner
                .trades
                .iter()
                .map(|t| t.signed_face_notional)
                .collect()
        })
        .collect();
    let mut best_remaining = Vec::new();
    let mut best_indices = Vec::new();
    let mut best_gross = 0.0;
    for index in 0..g.total.min(g.budget) {
        out.evaluated_points += 1;
        let mut index = index;
        let mut hedge_indices = vec![0; g.hedges.len()];
        let mut lots = vec![0; g.legs.len()];
        for j in (0..hedge_indices.len()).rev() {
            hedge_indices[j] = index % g.hedges[j].quantities.len();
            index /= g.hedges[j].quantities.len();
        }
        for j in (0..lots.len()).rev() {
            let n = (g.legs[j].max_removed_lots + 1) as usize;
            lots[j] = (index % n) as u64;
            index /= n;
        }
        let mut used = original
            .iter()
            .map(|r| vec![0.0; r.len()])
            .collect::<Vec<_>>();
        let (mut cash, mut fees, mut gross) = (0.0, 0.0, 0.0);
        let mut unwinds = Vec::new();
        for (i, l) in g.legs.iter().enumerate() {
            let (s, t) = g.bindings[i];
            let face = lots[i] as f64 * l.face_per_lot * original[s][t].signum();
            used[s][t] += face;
            let settlement = face * l.cash_price_per_face;
            cash += settlement;
            fees += l.execution.at(-face);
            gross += face.abs();
            unwinds.push(ConvertibleUnwindInstruction {
                netting_set_id: l.netting_set_id.clone(),
                trade_id: l.trade_id.clone(),
                signed_face_removed: face,
                settlement_cash: settlement,
            });
        }
        let mut purchase = 0.0;
        for (i, h) in g.hedges.iter().enumerate() {
            let q = h.quantities[hedge_indices[i]];
            purchase += q * h.hedge.purchase_cash_per_unit;
            fees += h.hedge.execution.at(q);
        }
        if [cash, fees, gross, purchase].iter().any(|x| !x.is_finite())
            || used.iter().flatten().any(|x| !x.is_finite())
        {
            return Err(netting_input("compression/hedge cash overflow"));
        }
        if used
            .iter()
            .zip(&original)
            .any(|(a, b)| a.iter().zip(b).any(|(u, q)| u.abs() > q.abs()))
            || g.groups.iter().any(|gr| !preserves_claim(gr, &unwinds))
        {
            continue;
        }
        let remaining: Vec<Vec<_>> = original
            .iter()
            .zip(&used)
            .map(|(r, u)| r.iter().zip(u).map(|(r, u)| r - u).collect())
            .collect();
        let mut profiles = Vec::new();
        let mut values = Vec::new();
        for (scenario_idx, scene) in g.scenes.iter().enumerate() {
            let mut local = Vec::new();
            let mut total = [0.0; 10];
            for (s, set) in scene.sets.iter().enumerate() {
                let indices = (0..g.hedges.len())
                    .filter(|i| g.hedge_sets[*i] == s)
                    .collect::<Vec<_>>();
                let hedges: Vec<_> = indices
                    .iter()
                    .map(|&i| (&g.hedges[i].hedge, g.hedges[i].quantities[hedge_indices[i]]))
                    .collect();
                let key = (
                    scenario_idx,
                    s,
                    remaining[s].iter().map(|x| x.to_bits()).collect(),
                    indices.iter().map(|&i| hedge_indices[i]).collect(),
                );
                let score = if memoize {
                    memo.entry(key)
                        .or_insert_with(|| {
                            out.local_set_evaluations += 1;
                            local_score(set, &remaining[s], &hedges)
                        })
                        .clone()?
                } else {
                    out.local_set_evaluations += 1;
                    local_score(set, &remaining[s], &hedges)?
                };
                for (v, x) in total.iter_mut().zip(score.values) {
                    *v += x;
                }
                local.push(score);
            }
            identities(&mut total);
            values.push(total);
            profiles.push(local);
        }
        let mut limit_values = Vec::new();
        let mut feasible = true;
        for l in &g.limits {
            let scene = g
                .scenes
                .iter()
                .position(|s| s.scenario_id == l.scenario_id)
                .unwrap();
            let mut v = 0.0;
            for (s, set) in g.scenes[scene].sets.iter().enumerate().filter(|(_, set)| {
                l.netting_set_id
                    .as_ref()
                    .is_none_or(|id| id == set.owner.config.csa.netting_set_id)
            }) {
                v += match l.metric {
                    ConvertibleStressLimitMetric::TotalXvaCost => profiles[scene][s].values[8],
                    ConvertibleStressLimitMetric::PostedIm { time } => {
                        let k = set
                            .owner
                            .config
                            .horizon_times
                            .iter()
                            .position(|x| *x == time)
                            .unwrap();
                        profiles[scene][s].posted[k]
                    }
                    ConvertibleStressLimitMetric::GrossFace => {
                        remaining[s].iter().map(|q| q.abs()).sum()
                    }
                    ConvertibleStressLimitMetric::SpotGammaTotalXva { .. } => {
                        unreachable!("checked at preparation")
                    }
                };
            }
            if !v.is_finite() {
                return Err(netting_input("co-optimization limit overflow"));
            }
            feasible &= l.lower.is_none_or(|b| v >= b) && l.upper.is_none_or(|b| v <= b);
            limit_values.push(v);
        }
        let objective = g
            .weights
            .iter()
            .map(|(id, w)| {
                let i = g.scenes.iter().position(|s| s.scenario_id == id).unwrap();
                w * (values[i][8] - values[i][7])
            })
            .sum::<f64>()
            - cash
            + purchase
            + fees;
        if !objective.is_finite() {
            return Err(netting_input("co-optimization objective overflow"));
        }
        out.candidates.push(ConvertibleCompressionHedgeCandidate {
            removed_lots: lots.clone(),
            hedge_indices: hedge_indices.clone(),
            objective,
            feasible,
            scenario_values: values,
            limits: limit_values,
        });
        if !feasible {
            continue;
        }
        out.feasible_points += 1;
        if out
            .objective
            .is_none_or(|v| objective < v || (objective == v && gross > best_gross))
        {
            out.selected_removed_lots = Some(lots);
            out.selected_hedge_quantities = g
                .hedges
                .iter()
                .zip(&hedge_indices)
                .map(|(h, &i)| h.quantities[i])
                .collect();
            out.objective = Some(objective);
            out.settlement_cash = Some(cash);
            out.hedge_purchase_cash = Some(purchase);
            out.execution_fees = Some(fees);
            best_remaining = remaining;
            out.selected_hedge_indices = hedge_indices.clone();
            best_indices = hedge_indices;
            best_gross = gross;
        }
    }
    out.status = if out.evaluated_points < g.total {
        HedgeSearchStatus::BudgetLimitedBestFound
    } else if out.objective.is_some() {
        HedgeSearchStatus::GlobalGridOptimum
    } else {
        HedgeSearchStatus::InfeasibleGrid
    };
    if out.objective.is_some() {
        for scene in g.scenes {
            for (s, set) in scene.sets.iter().enumerate() {
                let hedges = (0..g.hedges.len())
                    .filter(|i| g.hedge_sets[*i] == s)
                    .map(|i| (&g.hedges[i].hedge, g.hedges[i].quantities[best_indices[i]]))
                    .collect::<Vec<_>>();
                out.winner
                    .push(set.report(&best_remaining[s], &hedges)?.to_summary());
            }
        }
    }
    out.validate()?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn power<T: Real>(x: T, n: usize) -> T {
        (0..n).fold(T::one(), |v, _| v * x)
    }
    fn monomial<T: Real>(q: [T; 3], e: [usize; 3], d: [usize; 3]) -> T {
        let mut out = T::one();
        for a in 0..3 {
            if d[a] > e[a] {
                return T::zero();
            }
            for j in 0..d[a] {
                out = out * (e[a] - j) as f64;
            }
            out *= power(q[a], e[a] - d[a]);
        }
        out
    }
    #[test]
    fn w12_all_twenty_cubic_coefficients_full_pullback_and_mapping() {
        let theta = [
            Dual2::<3>::variable(90.0, 0),
            Dual2::variable(0.02, 1),
            Dual2::variable(0.1, 2),
        ];
        // All pairs move log-equity through the same cash-dividend pullback.
        let q = [
            (theta[0] * (theta[1] * 0.7 + theta[2].exp() * 0.03).exp() - 4.0).ln(),
            theta[1] * 0.8,
            theta[2] * 0.6,
        ];
        let base = q.map(|x| x.val);
        let pairs = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];
        let triples = [
            (0, 0, 0),
            (0, 0, 1),
            (0, 0, 2),
            (0, 1, 1),
            (0, 1, 2),
            (0, 2, 2),
            (1, 1, 1),
            (1, 1, 2),
            (1, 2, 2),
            (2, 2, 2),
        ];
        let mut residual = 0.0_f64;
        let mut count = 0;
        let mut compare = |a: Dual2<3>, b: Dual2<3>| {
            residual = residual.max((a.val - b.val).abs());
            for i in 0..3 {
                residual = residual.max((a.d1[i] - b.d1[i]).abs());
                for j in 0..3 {
                    residual = residual.max((a.d2[i][j] - b.d2[i][j]).abs());
                }
            }
        };
        for x in 0..=3 {
            for z in 0..=3 - x {
                for y in 0..=3 - x - z {
                    let e = [x, z, y];
                    count += 1;
                    let jet = ccb::ChebyshevJet3DOrder3 {
                        value: monomial(base, e, [0; 3]),
                        gradient: std::array::from_fn(|a| {
                            let mut d = [0; 3];
                            d[a] += 1;
                            monomial(base, e, d)
                        }),
                        hessian_upper: pairs.map(|(a, b)| {
                            let mut d = [0; 3];
                            d[a] += 1;
                            d[b] += 1;
                            monomial(base, e, d)
                        }),
                        third_upper: triples.map(|(a, b, c)| {
                            let mut d = [0; 3];
                            d[a] += 1;
                            d[b] += 1;
                            d[c] += 1;
                            monomial(base, e, d)
                        }),
                    };
                    let (v, g) = contract(jet, q);
                    compare(v, monomial(q, e, [0; 3]));
                    for a in 0..3 {
                        let mut d = [0; 3];
                        d[a] = 1;
                        let expected = monomial(q, e, d);
                        compare(g[a], expected);
                        let b = match a {
                            0 => q[0].exp(),
                            2 => q[2].exp() * 0.02,
                            _ => Dual2::one(),
                        };
                        compare(g[a] / b, expected / b);
                    }
                }
            }
        }
        assert_eq!(count, 20);
        eprintln!("W12 all-20 cubic J/K/B oracle max_abs={residual:.17e}");
        assert!(residual < 3e-12);
    }
    #[test]
    fn w12_stopped_default_score_second_order_and_bump_ladder() {
        let masses = [0.03, 0.04, 0.05];
        let decay = [0.9, 0.8, 0.7];
        for stop in [None, Some(1)] {
            let f = |theta: f64| {
                let mut likelihood = 1.0;
                for (k, (&h, &b)) in masses.iter().zip(&decay).enumerate() {
                    if stop.is_some_and(|s| k > s) {
                        break;
                    }
                    let mass = h * (b * theta).exp();
                    likelihood *= if stop == Some(k) {
                        -(-mass).exp_m1() / -(-h).exp_m1()
                    } else {
                        (h - mass).exp()
                    };
                }
                (2.0 + theta + theta * theta) * likelihood
            };
            let (mut s, mut ss) = (0.0, 0.0);
            for (k, (&h, &b)) in masses.iter().zip(&decay).enumerate() {
                if stop.is_some_and(|s| k > s) {
                    break;
                }
                let first = h * b;
                let second = h * b * b;
                if stop == Some(k) {
                    let r = (-h).exp() / -(-h).exp_m1();
                    s += r * first;
                    ss += r * second - r * (1.0 + r) * first * first;
                } else {
                    s -= first;
                    ss -= second;
                }
            }
            let expected = 2.0 + 2.0 * s + 2.0 * (ss + s * s);
            let mut errors = Vec::new();
            for bump in [0.01, 0.003, 0.001] {
                errors.push(((f(bump) - 2.0 * f(0.0) + f(-bump)) / (bump * bump) - expected).abs());
            }
            eprintln!("W12 stopped score default={stop:?} FD Hessian errors={errors:?}");
            assert!(errors[2] < errors[0] && errors[2] < 1e-5);
        }
    }
}
