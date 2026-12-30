//! Explicit collateral liquidation and marginal/joint credit/equity anchors.
use super::*;

#[derive(Clone, Debug)]
pub struct EbPledgeCloseoutTerms {
    pub live_coverage: f64,
    pub liquidation_haircut: f64,
    pub pending_segregated_fraction: f64,
    pub pending_unsecured_recovery: f64,
    pub pending_fixed_cash_recovery: f64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EbPledgeRiskParameter {
    LiveCoverage,
    LiquidationHaircut,
    PendingSegregatedFraction,
    PendingUnsecuredRecovery,
    PendingFixedCashRecovery,
}
#[derive(Clone, Debug)]
pub struct EbPledgeSensitivity {
    pub parameter: EbPledgeRiskParameter,
    pub price: Option<f64>,
    pub cash_component: Option<f64>,
    pub status: DeliveryDerivativeStatus,
}
#[derive(Clone, Debug)]
pub struct EbPledgedDeliveryReport {
    pub pricing: EbTwoNameDeliveryReport,
    pub pledge_sensitivities: Vec<EbPledgeSensitivity>,
}
impl EbPledgeCloseoutTerms {
    pub(crate) fn validate(
        &self,
        model: &EbTwoNameJumpModel,
        delivery: &EbTwoNameDeliveryPolicy,
    ) -> Result<(), CbPricingError> {
        if !matches!(
            model.live_default,
            EbLiveDefaultSettlement::CashFractionOfPrincipal { .. }
        ) || !matches!(
            delivery.issuer_default,
            EbPendingIssuerDefault::CashFractionOfFrozenElectionValue { recovery: 0.0 }
        ) || !nonnegative(self.live_coverage)
            || [
                self.liquidation_haircut,
                self.pending_segregated_fraction,
                self.pending_unsecured_recovery,
                self.pending_fixed_cash_recovery,
            ]
            .iter()
            .any(|x| !x.is_finite() || !(0.0..=1.0).contains(x))
        {
            return Err(invalid(
                "pledge requires cash live recovery, neutral pending recovery, and valid coverage/fractions",
            ));
        }
        Ok(())
    }
}
#[allow(clippy::too_many_arguments)]
pub fn price_eb_two_name_pledged_delivery_with_tangents(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    model: &EbTwoNameJumpModel,
    claim: EbTwoNameClaim<'_>,
    delivery: &EbTwoNameDeliveryPolicy,
    pledge: &EbPledgeCloseoutTerms,
    clauses: &DeliveryClauseConfig,
    spreads: DeliverySpreads,
    numerics: &EbTwoNamePideConfig,
    risk: &EbTwoNameTangentRequest<'_>,
    pledge_risk: &[EbPledgeRiskParameter],
) -> Result<EbPledgedDeliveryReport, CbPricingError> {
    eb_price(
        contract,
        market,
        model,
        claim,
        delivery,
        Some(pledge),
        clauses,
        spreads,
        numerics,
        risk,
        pledge_risk,
        None,
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EbCreditName {
    Issuer,
    Underlying,
}
#[derive(Clone, Copy, Debug)]
pub enum EbTwoNameAnchor {
    Survival {
        name: EbCreditName,
        time: f64,
    },
    JointSurvival {
        time: f64,
    },
    CreditZeroCoupon {
        name: EbCreditName,
        time: f64,
        recovery: f64,
    },
    EquityCall {
        time: f64,
        strike: f64,
    },
    EquityForward {
        time: f64,
    },
}

/// Invocation-local physical grid and a lower bound on the uniformization rate.
/// Calibrations freeze a box-wide rate. A zero bound uses the local generator.
pub(crate) struct EbPanelGeometry {
    pub spots: Vec<f64>,
    pub uniformization_rate: f64,
    pub jumps: PreparedJumpGeometry,
    pub coefficient_times: Vec<f64>,
}

fn empty_report(
    price: JumpJet,
    cash: JumpJet,
    parameters: &[EbTwoNameRiskParameter],
) -> EbTwoNameDeliveryReport {
    EbTwoNameDeliveryReport {
        dirty_value: price.val,
        cash_component: cash.val,
        sensitivities: parameters
            .iter()
            .enumerate()
            .map(|(j, &parameter)| EbTwoNameSensitivity {
                parameter,
                price: Some(price.d[j]),
                cash_component: Some(cash.d[j]),
                status: DeliveryDerivativeStatus::SmoothBranch,
            })
            .collect(),
        legal_states: 4,
        pending_cohorts: 0,
        transport_steps: 0,
        max_martingale_residual: 0.0,
        uniformization_tail_bound: 0.0,
        peak_working_cells: 0,
        refinement_price_change: None,
    }
}
pub fn price_eb_two_name_anchor_with_tangents(
    market: &ConvertibleMarketSnapshot,
    model: &EbTwoNameJumpModel,
    anchor: EbTwoNameAnchor,
    numerics: &EbTwoNamePideConfig,
    risk: &EbTwoNameTangentRequest<'_>,
) -> Result<EbTwoNameDeliveryReport, CbPricingError> {
    anchor_price(market, model, anchor, numerics, risk, None)
}

pub(crate) fn anchor_price(
    market: &ConvertibleMarketSnapshot,
    model: &EbTwoNameJumpModel,
    anchor: EbTwoNameAnchor,
    numerics: &EbTwoNamePideConfig,
    risk: &EbTwoNameTangentRequest<'_>,
    geometry: Option<&EbPanelGeometry>,
) -> Result<EbTwoNameDeliveryReport, CbPricingError> {
    let time = match anchor {
        EbTwoNameAnchor::Survival { time, .. }
        | EbTwoNameAnchor::JointSurvival { time }
        | EbTwoNameAnchor::CreditZeroCoupon { time, .. }
        | EbTwoNameAnchor::EquityCall { time, .. }
        | EbTwoNameAnchor::EquityForward { time } => time,
    };
    if time * 365.0 > i32::MAX as f64 / 2.0 {
        return Err(limit("EB anchor calendar horizon"));
    }
    let curve = &model.intensities;
    if !nonnegative(time) {
        return Err(invalid("invalid EB anchor horizon"));
    }
    curve.validate_directions(risk.parameters)?;
    if let EbTwoNameAnchor::CreditZeroCoupon { recovery, .. } = anchor
        && (!recovery.is_finite() || !(0.0..=1.0).contains(&recovery))
    {
        return Err(invalid("invalid anchor recovery"));
    }
    market.validate_for_pricing()?;
    if market.credit_curve.is_some()
        || market.credit_recovery.is_some()
        || market.cross_currency.is_some()
        || market.equity_smile.is_some()
    {
        return Err(invalid(
            "EB anchors require the explicit marked credit law and flat single-currency market",
        ));
    }
    if matches!(
        anchor,
        EbTwoNameAnchor::EquityCall { .. } | EbTwoNameAnchor::EquityForward { .. }
    ) {
        return equity_anchor(market, model, anchor, numerics, risk, geometry);
    }
    let mut times = vec![0.0, time];
    times.extend(curve.end_times.iter().copied().filter(|t| *t < time));
    times.extend(market.curve_knot_times(time));
    times.sort_by(f64::total_cmp);
    times.dedup();
    let mut value = jc(1.0);
    for w in times.windows(2).rev() {
        let [mut i, mut e, c] = curve.at_end(w[1], risk.parameters);
        match anchor {
            EbTwoNameAnchor::JointSurvival { .. } => {}
            EbTwoNameAnchor::Survival { name, .. }
            | EbTwoNameAnchor::CreditZeroCoupon { name, .. } => {
                if name == EbCreditName::Issuer {
                    e = jc(0.0)
                } else {
                    i = jc(0.0)
                }
            }
            _ => unreachable!(),
        }
        let (rate, recovery) = if let EbTwoNameAnchor::CreditZeroCoupon { recovery, .. } = anchor {
            (
                super::eb_two_name::eb_seed(
                    market.instantaneous_rate(w[0], w[1]),
                    EbTwoNameRiskParameter::ParallelRate,
                    risk.parameters,
                ),
                recovery,
            )
        } else {
            (jc(0.0), 0.0)
        };
        value = credit_step(value, [i, e, c], rate, recovery, w[1] - w[0]);
    }
    super::eb_two_name::checked_eb_value(value)?;
    Ok(empty_report(value, value, risk.parameters))
}
pub(super) use crate::afv::recovery_annuity as annuity;

/// One exact credit interval. Marginal claims zero out the unrelated mark.
pub(super) fn credit_step(
    value: JumpJet,
    hazards: [JumpJet; 3],
    rate: JumpJet,
    recovery: f64,
    dt: f64,
) -> JumpJet {
    let [i, e, c] = hazards;
    // Change time units before adding hazards that can overflow, or make
    // the annual recovery-annuity derivative smaller than a subnormal.
    let largest = i.val.max(e.val).max(c.val).max(rate.val.abs());
    let unit = if largest > f64::MAX.sqrt() / 4.0 {
        largest
    } else {
        1.0
    };
    let h = i / unit + e / unit + c / unit;
    let rate = rate / unit;
    let dt = dt * unit;
    let a = rate + h;
    let survival = if a.val * dt > 746.0 {
        jc(0.0)
    } else {
        (-a * dt).exp()
    };
    let recovered = if recovery == 0.0 {
        jc(0.0)
    } else if unit > 1.0 && a.val * dt > 1.0 {
        // Divide the smaller component directly, retaining both a tiny
        // recovery probability and a tiny effect of discounting near par.
        let share = if rate.val.abs() > h.val {
            h / a
        } else {
            jc(1.0) - rate / a
        };
        share * (jc(1.0) - survival) * recovery
    } else {
        h * recovery * annuity(a, dt)
    };
    value * survival + recovered
}

fn equity_anchor(
    m: &ConvertibleMarketSnapshot,
    model: &EbTwoNameJumpModel,
    anchor: EbTwoNameAnchor,
    n: &EbTwoNamePideConfig,
    risk: &EbTwoNameTangentRequest<'_>,
    geometry: Option<&EbPanelGeometry>,
) -> Result<EbTwoNameDeliveryReport, CbPricingError> {
    let (time, strike) = match anchor {
        EbTwoNameAnchor::EquityCall { time, strike } => (time, strike),
        EbTwoNameAnchor::EquityForward { time } => (time, 0.0),
        _ => unreachable!(),
    };
    if !nonnegative(strike)
        || !nonnegative(model.issuer_only_stock_loss)
        || model.issuer_only_stock_loss > 1.0
        || m.credit_curve.is_some()
        || m.cross_currency.is_some()
        || m.equity_smile.is_some()
    {
        return Err(invalid("invalid equity anchor inputs"));
    }
    n.validate_grid()?;
    let vol = m
        .equity_surface
        .ok_or_else(|| invalid("delivery volatility missing"))?
        .flat_volatility;
    if !nonnegative(vol) {
        return Err(invalid("invalid anchor volatility"));
    }
    let cfg = JumpAfvPideConfig {
        jump_nodes: n.jump_nodes,
        jump_tail_tolerance: n.jump_tail_tolerance,
        max_jump_work: n.max_transport_work,
        ..Default::default()
    };
    let law = model.jump_law(&cfg, m, risk.parameters, geometry)?;
    if time == 0.0 {
        let intrinsic = (m.spot - strike).max(0.0);
        let mut report = empty_report(jc(intrinsic), jc(0.0), risk.parameters);
        if let Some(s) = report
            .sensitivities
            .iter_mut()
            .find(|s| s.parameter == EbTwoNameRiskParameter::Spot)
        {
            if m.spot == strike {
                s.price = None;
                s.cash_component = None;
                s.status = DeliveryDerivativeStatus::InterpolationKnot;
            } else {
                s.price = Some(f64::from(m.spot > strike));
            }
        }
        return Ok(report);
    }
    let policy = EbTwoNameDeliveryPolicy {
        issuer_default: EbPendingIssuerDefault::SegregatedShares {
            fixed_cash_recovery: 0.0,
        },
        dividend_entitlement: PendingDividendEntitlement::NoneBeforeDelivery,
        adjust_elected_shares_for_corporate_actions: true,
    };
    let root = super::eb_two_name::eb_seed(m.spot, EbTwoNameRiskParameter::Spot, risk.parameters);
    // The width depends only on moneyness, including sub-unit cash strikes.
    let a = n.log_half_width;
    let b = 4.0_f64.ln();
    let d = if strike > 0.0 {
        jc(strike.ln() + b) - root.ln()
    } else {
        jc(f64::NEG_INFINITY)
    };
    let shift = a.max(b).max(d.val);
    let width = jc(shift) + (jc((a - shift).exp() + (b - shift).exp()) + (d - shift).exp()).ln();
    let coordinates = geometry.map_or_else(
        || {
            std::iter::once(jc(0.0))
                .chain((0..n.spot_nodes).map(|i| {
                    root * (width * (-1.0 + 2.0 * i as f64 / (n.spot_nodes - 1) as f64)).exp()
                }))
                .collect::<Vec<_>>()
        },
        |g| g.spots.iter().map(|s| jc(*s)).collect(),
    );
    if coordinates.iter().any(|x| !x.val.is_finite())
        || coordinates.windows(2).any(|w| w[1].val <= w[0].val)
    {
        return Err(invalid("EB stock grid overflow"));
    }
    let context = EbContext {
        contract: None,
        market: m,
        model,
        policy: &policy,
        spreads: DeliverySpreads::default(),
        numerics: n,
        risk: risk.parameters,
        pledge: None,
        pledge_risk: &[],
        collateral_shares: Default::default(),
        segregated_fraction: Default::default(),
        geometry,
        rolling_law: None,
        spots: coordinates.iter().map(|x| x.val).collect(),
        coordinates,
        jumps: law.tangent_bins,
        jump_rate: JumpJet {
            val: law.lambda,
            d: std::array::from_fn(|j| {
                f64::from(risk.parameters.get(j) == Some(&EbTwoNameRiskParameter::JumpIntensity))
            }),
        },
        left: std::cell::Cell::new(false),
        exercise_ties: std::cell::Cell::new([false; 32]),
        affine: Default::default(),
        work: Default::default(),
        steps: Default::default(),
        peak: Default::default(),
        tail: Default::default(),
        martingale: Default::default(),
        kinks: std::cell::Cell::new([false; 32]),
        cohorts: Default::default(),
    };
    context.reserve(1, 0)?;
    let mut times = n.clock(0.0, time)?;
    times.extend(m.curve_knot_times(time));
    context.append_times(m.valuation_date, time, &mut times);
    let dividends: Vec<_> = m
        .dividends
        .iter()
        .map(|d| ((d.date - m.valuation_date) as f64 / 365.0, d.amount))
        .filter(|(t, _)| *t > 0.0 && *t <= time)
        .collect();
    times.extend(dividends.iter().map(|(t, _)| *t));
    times.sort_by(f64::total_cmp);
    times.dedup();
    let run = || -> Result<JumpJet, CbPricingError> {
        let size = context.spots.len();
        let mut v: Vec<_> = (0..4 * size)
            .map(|i| {
                let s = if i / size < 2 {
                    context.stock(i % size)
                } else {
                    jc(0.0)
                };
                let diff = s - strike;
                let mut intrinsic = diff.max_val(jc(0.0));
                // At positive time the grid regards adjacent binary64 strikes
                // as one knot. Only the shadow slope changes, never the payoff.
                if s.val.to_bits().abs_diff(strike.to_bits()) <= 1
                    && diff.d.iter().any(|d| *d != 0.0)
                {
                    context.mark(diff);
                    if context.left.get() {
                        intrinsic.d = if diff.val < 0.0 { diff.d } else { [0.0; 32] };
                    }
                }
                intrinsic
            })
            .collect();
        for w in times.windows(2).rev() {
            for (_, amount) in dividends.iter().filter(|(t, _)| *t == w[1]) {
                let old = v.clone();
                for (i, x) in v.iter_mut().enumerate() {
                    let state = i / size;
                    let action = CorporateAction::Dividend {
                        ex_date: m.valuation_date,
                        amount_per_share: *amount,
                        source_id: String::new(),
                    };
                    let s = if state < 2 {
                        context.action_spot(context.stock(i % size), &action)
                    } else {
                        jc(0.0)
                    };
                    *x = context.interpolate(&old, state, s)?;
                }
            }
            v = context.evolve(&v, (0, 0), w[0], w[1], EbComponent::Equity, false)?;
        }
        context.interpolate(&v, 0, context.seed(m.spot, EbTwoNameRiskParameter::Spot))
    };
    let value = run()?;
    let mut report = empty_report(value, jc(0.0), risk.parameters);
    if context.kinks.get().iter().any(|b| *b) {
        context.left.set(true);
        context.affine.borrow_mut().clear();
        let other = run()?;
        for (j, s) in report.sensitivities.iter_mut().enumerate() {
            if context.slope_changed(&value, &other, j, m.spot) {
                s.price = None;
                s.cash_component = None;
                s.status = DeliveryDerivativeStatus::InterpolationKnot;
            }
        }
    }
    report.transport_steps = context.steps.get();
    report.peak_working_cells = context.peak.get();
    report.max_martingale_residual = context.martingale.get();
    report.uniformization_tail_bound = context.tail.get();
    Ok(report)
}
