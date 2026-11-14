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

/// Invocation-local physical grid and a box-wide dominating generator rate.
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
    let len = curve.end_times.len();
    if !nonnegative(time) || risk.parameters.len() > 32 || len == 0
        || curve.end_times.iter().any(|t| !positive(*t))
        || curve.end_times.windows(2).any(|w| w[0] >= w[1])
        || [&curve.issuer_only, &curve.underlying_only, &curve.common].iter().any(|v| v.len() != len || v.iter().any(|x| !nonnegative(*x)))
        || risk.parameters.iter().enumerate().any(|(i,p)| risk.parameters[..i].contains(p))
        || risk.parameters.iter().any(|p| matches!(p, EbTwoNameRiskParameter::IssuerIntensityPillar(k) | EbTwoNameRiskParameter::UnderlyingIntensityPillar(k) | EbTwoNameRiskParameter::CommonIntensityPillar(k) if *k >= len))
    { return Err(invalid("invalid EB anchor horizon, curves, or tangent lanes")); }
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
    let seed = |val, p| JumpJet {
        val,
        d: std::array::from_fn(|j| f64::from(risk.parameters.get(j) == Some(&p))),
    };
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
        let k = curve
            .end_times
            .partition_point(|t| *t < (w[0] + w[1]) * 0.5)
            .min(len - 1);
        let i = seed(
            curve.issuer_only[k],
            EbTwoNameRiskParameter::IssuerIntensityPillar(k),
        );
        let e = seed(
            curve.underlying_only[k],
            EbTwoNameRiskParameter::UnderlyingIntensityPillar(k),
        );
        let c = seed(
            curve.common[k],
            EbTwoNameRiskParameter::CommonIntensityPillar(k),
        );
        let h = match anchor {
            EbTwoNameAnchor::JointSurvival { .. } => i + e + c,
            EbTwoNameAnchor::Survival { name, .. }
            | EbTwoNameAnchor::CreditZeroCoupon { name, .. } => {
                if name == EbCreditName::Issuer {
                    i + c
                } else {
                    e + c
                }
            }
            _ => unreachable!(),
        };
        let dt = w[1] - w[0];
        if let EbTwoNameAnchor::CreditZeroCoupon { recovery, .. } = anchor {
            let rate = seed(
                market.instantaneous_rate(w[0], w[1]),
                EbTwoNameRiskParameter::ParallelRate,
            );
            let a = rate + h;
            value = value * (-a * dt).exp() + h * recovery * annuity(a, dt);
        } else {
            value *= (-h * dt).exp();
        }
    }
    Ok(empty_report(value, value, risk.parameters))
}
pub(super) fn annuity(rate: JumpJet, dt: f64) -> JumpJet {
    if (rate.val * dt).abs() < 1e-6 {
        let x = rate * dt;
        jc(dt) * (jc(1.0) - x * 0.5 + x * x / 6.0 - x * x * x / 24.0 + x * x * x * x / 120.0)
    } else {
        (jc(1.0) - (-rate * dt).exp()) / rate
    }
}

fn equity_anchor(
    m: &ConvertibleMarketSnapshot,
    model: &EbTwoNameJumpModel,
    anchor: EbTwoNameAnchor,
    n: &EbTwoNamePideConfig,
    risk: &EbTwoNameTangentRequest<'_>,
    geometry: Option<&EbPanelGeometry>,
) -> Result<EbTwoNameDeliveryReport, CbPricingError> {
    use crate::contract::*;
    let (time, strike) = match anchor {
        EbTwoNameAnchor::EquityCall { time, strike } => (time, strike),
        EbTwoNameAnchor::EquityForward { time } => (time, 0.0),
        _ => unreachable!(),
    };
    if !nonnegative(strike)
        || n.spot_nodes < 3
        || !positive(n.log_half_width)
        || n.time_steps_per_year == 0
        || !nonnegative(model.issuer_only_stock_loss)
        || model.issuer_only_stock_loss > 1.0
        || m.credit_curve.is_some()
        || m.cross_currency.is_some()
        || m.equity_smile.is_some()
    {
        return Err(invalid("invalid equity anchor inputs"));
    }
    n.spot_nodes
        .checked_add(1)
        .and_then(|size| size.checked_mul(4 * 33 * 48))
        .filter(|size| *size <= n.max_working_cells)
        .ok_or_else(|| limit("EB anchor grid budget"))?;
    let vol = m
        .equity_surface
        .ok_or_else(|| invalid("delivery volatility missing"))?
        .flat_volatility;
    if !nonnegative(vol) {
        return Err(invalid("invalid anchor volatility"));
    }
    let end = m
        .valuation_date
        .add_days((time * 365.0).ceil().max(1.0) as i32);
    let spec = ConvertibleBondSpec {
        schema_version: CbSchemaVersion::default(),
        id: InstrumentId::new("eb-anchor")?,
        venue: m.venue,
        currency: m.currency.clone(),
        instrument_class: InstrumentClass::PublicOffering,
        credit_support: CreditSupport::default(),
        transfer_restrictions: Default::default(),
        conversion_settlement: ConversionSettlementTerms::default(),
        face_per_unit: 100.0,
        issue_date: m.valuation_date.add_days(-1),
        accrual_start_date: None,
        listing_date: m.valuation_date,
        maturity_date: end,
        coupons: vec![],
        conversion: ConversionTerms {
            exchangeable_dividend_rule: Default::default(),
            window_start: end,
            window_end: end,
            initial_ratio: 1.0,
            initial_price: 100.0,
            minimum_units: 1.0,
            fractional_cash_in_lieu: true,
            settlement_lag_days: 0,
            accrued_interest: false,
            mandatory_conversion_date: None,
            suspension_windows: vec![],
        },
        issuer_calls: vec![],
        holder_puts: vec![],
        resets: vec![],
        make_whole: None,
        corporate_actions: vec![],
        default_terms: DefaultTerms::default(),
        maturity_redemption_pct: 100.0,
        final_coupon_included_in_redemption: false,
    };
    let calendar = crate::ChinaExchangeCalendar::from_version(crate::CalendarVersion {
        id: "eb-anchor".into(),
        venue: m.venue,
        valid_from: m.valuation_date.add_days(-10),
        valid_to: end.add_days(10),
        release_date: m.valuation_date,
        revision: 1,
        source: "model".into(),
    })?;
    let c = crate::resolve_contract(spec.validate()?, &calendar, m.valuation_date, None)?;
    let policy = EbTwoNameDeliveryPolicy {
        issuer_default: EbPendingIssuerDefault::SegregatedShares {
            fixed_cash_recovery: 0.0,
        },
        dividend_entitlement: PendingDividendEntitlement::NoneBeforeDelivery,
        adjust_elected_shares_for_corporate_actions: true,
    };
    let cfg = JumpAfvPideConfig {
        jump_nodes: n.jump_nodes,
        jump_tail_tolerance: n.jump_tail_tolerance,
        max_jump_work: n.max_transport_work,
        ..Default::default()
    };
    let jump = model.nondefault_jumps.unwrap_or(CcbJumpModel::Merton {
        lambda: 0.0,
        mu_j: 0.0,
        sigma_j: 0.0,
    });
    let mut law = JumpLaw::new(jump, &cfg)?;
    law.geometry = geometry.map(|g| g.jumps.clone());
    let dirs: Vec<_> = risk
        .parameters
        .iter()
        .enumerate()
        .filter_map(|(i, p)| {
            Some((
                i,
                match p {
                    EbTwoNameRiskParameter::JumpIntensity => JumpRiskParameter::JumpIntensity,
                    EbTwoNameRiskParameter::MertonMean => JumpRiskParameter::MertonMean,
                    EbTwoNameRiskParameter::MertonStdDev => JumpRiskParameter::MertonStdDev,
                    EbTwoNameRiskParameter::KouUpProbability => JumpRiskParameter::KouUpProbability,
                    EbTwoNameRiskParameter::KouUpDecay => JumpRiskParameter::KouUpDecay,
                    EbTwoNameRiskParameter::KouDownDecay => JumpRiskParameter::KouDownDecay,
                    _ => return None,
                },
            ))
        })
        .collect();
    law.prepare_tangents(
        jump,
        &cfg,
        m,
        &dirs.iter().map(|(_, p)| *p).collect::<Vec<_>>(),
    )?;
    for (x, p) in &mut law.tangent_bins {
        for v in [x, p] {
            let d = v.d;
            v.d = [0.0; 32];
            for (j, (lane, _)) in dirs.iter().enumerate() {
                v.d[*lane] = d[j];
            }
        }
    }
    let root = JumpJet {
        val: m.spot.max(1e-10),
        d: std::array::from_fn(|j| {
            f64::from(
                m.spot > 1e-10 && risk.parameters.get(j) == Some(&EbTwoNameRiskParameter::Spot),
            )
        }),
    };
    let a = n.log_half_width;
    let b = ((4.0 * strike.max(1.0)).ln() - root.ln()).val;
    let shift = a.max(b).max(4.0_f64.ln());
    let width = jc(shift)
        + (jc((a - shift).exp() + (4.0_f64.ln() - shift).exp())
            + (jc((4.0 * strike.max(1.0)).ln() - shift) - root.ln()).exp())
        .ln();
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
    let context = EbContext {
        contract: &c,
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
    let mut times = vec![0.0, time];
    times.extend(m.curve_knot_times(time));
    context.append_times(m.valuation_date, time, &mut times);
    let steps = (time * n.time_steps_per_year as f64).ceil().max(1.0) as usize;
    if steps > n.max_transport_work {
        return Err(limit("equity anchor clock"));
    }
    times.extend((1..steps).map(|j| time * j as f64 / steps as f64));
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
                if diff.val.abs() <= 1e-12 && diff.d.iter().any(|d| *d != 0.0) {
                    context.mark(diff);
                    if context.left.get() {
                        return diff;
                    }
                }
                diff.max_val(jc(0.0))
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
            if (value.d[j] - other.d[j]).abs()
                > 1e-10 * (1.0 + value.val.abs() + value.d[j].abs().max(other.d[j].abs()))
            {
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
