use super::*;

/// Single-lot entitlement conventions; combined dividend entitlements are not modeled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EbDividendPassThroughMode {
    ConversionPriceAdjust,
    EscrowInCollateral,
    PassThroughToHolder,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EbPledgeLockupConfig {
    /// All quantities are per contract unit, NOT issue totals.
    pub unrestricted_pledged_shares: f64,
    pub restricted_pledged_shares: f64,
    pub restricted_unlock_date: Option<Date>,
    pub restricted_covenant_weight: f64,
    /// Non-interest-bearing cash escrow.
    pub collateral_cash: f64,
    /// Earmarked capacities: depleted by cure, never automatically replenished.
    pub sponsor_free_shares: f64,
    pub sponsor_free_cash: f64,
    pub maintenance_ratio_trigger: f64,
    pub topup_target_ratio: f64,
    pub cure_sessions: usize,
    pub liquidation_haircut: f64,
    /// Standalone sponsor intensity, in addition to market issuer intensity.
    pub sponsor_hazard_rate: f64,
    pub equity_drop_on_sponsor_default: f64,
    pub dividend_mode: EbDividendPassThroughMode,
    pub lattice_steps: usize,
}

impl Default for EbPledgeLockupConfig {
    fn default() -> Self {
        Self {
            unrestricted_pledged_shares: 13.0,
            restricted_pledged_shares: 0.0,
            restricted_unlock_date: None,
            restricted_covenant_weight: 0.5,
            collateral_cash: 0.0,
            sponsor_free_shares: 0.0,
            sponsor_free_cash: 0.0,
            maintenance_ratio_trigger: 1.1,
            topup_target_ratio: 1.3,
            cure_sessions: 3,
            liquidation_haircut: 0.1,
            sponsor_hazard_rate: 0.0,
            equity_drop_on_sponsor_default: 0.0,
            dividend_mode: EbDividendPassThroughMode::ConversionPriceAdjust,
            lattice_steps: 8,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EbPledgeLockupReport {
    pub pledge_protected_price: f64,
    pub unsecured_eb_price: f64,
    pub no_topup_eb_price: f64,
    pub collateral_protection_uplift: f64,
    pub lockup_illiquidity_discount: f64,
    /// Discounted sponsor assets transferred on the optimal surviving holder policy.
    pub expected_cure_topup_value: f64,
    /// Pricing-measure probability of covenant liquidation, excluding sponsor default.
    pub liquidation_breach_probability: f64,
    /// Expected recovery / expected secured claim at default or liquidation; zero if none.
    pub effective_recovery_rate: f64,
}

// Exact path states, bounded rather than silently merging distinct cure histories.
const MICRO_MAX_NODES: usize = 250_000;
const MICRO_MAX_STEPS: usize = 512;

#[derive(Clone, Copy)]
struct MicroPoint {
    time: f64,
    date: Option<Date>,
    session: usize,
}

struct MicroGrid<'a> {
    contract: &'a ResolvedConvertibleBond,
    market: &'a ConvertibleMarketSnapshot,
    points: Vec<MicroPoint>,
    sigma: f64,
}

impl<'a> MicroGrid<'a> {
    fn new(
        contract: &'a ResolvedConvertibleBond,
        market: &'a ConvertibleMarketSnapshot,
        end: Date,
        steps: usize,
    ) -> Result<Self, CbError> {
        market.validate()?;
        if !(1..=MICRO_MAX_STEPS).contains(&steps)
            || end < contract.valuation_date
            || market.valuation_date != contract.valuation_date
            || market.venue != contract.spec.spec.venue
            || market.currency != contract.spec.spec.currency
            || contract.state.outstanding_principal <= 0.0
            || !contract.state.outstanding_principal.is_finite()
            || !contract.state.conversion_price.is_finite()
            || contract.state.conversion_price <= 0.0
            || !contract.state.conversion_ratio.is_finite()
            || contract.state.conversion_ratio <= 0.0
        {
            return Err(invalid(
                "invalid microstructure grid, state or market identity",
            ));
        }
        if market.cross_currency.is_some()
            || market.equity_smile.is_some()
            || contract.spec.spec.make_whole.is_some()
            || contract.spec.spec.credit_support.guarantor.is_some()
            || !contract
                .spec
                .spec
                .default_terms
                .policy
                .deterministic_supported()
        {
            return Err(CbError::UnsupportedClause("microstructure reference requires flat-vol single-currency cash recovery without make-whole/guarantee".into()));
        }
        let vol = market
            .equity_surface
            .as_ref()
            .ok_or_else(|| invalid("volatility required"))?;
        let horizon = (end - contract.valuation_date) as f64 / 365.0;
        if horizon > vol.max_time || horizon < vol.min_time {
            return Err(invalid("microstructure horizon outside volatility domain"));
        }
        let mut dates = vec![contract.valuation_date, end];
        let mut date = contract.valuation_date.add_days(1);
        while date <= end {
            if contract.calendar.is_business_day(date)? {
                dates.push(date);
            }
            date = date.add_days(1);
            if dates.len() > MICRO_MAX_STEPS {
                return Err(CbError::ResourceLimit(
                    "microstructure session grid exceeds 512 steps".into(),
                ));
            }
        }
        dates.extend(
            contract
                .event_grid
                .dates
                .iter()
                .copied()
                .filter(|d| *d > contract.valuation_date && *d < end),
        );
        dates.extend(
            market
                .dividends
                .iter()
                .map(|d| d.date)
                .filter(|d| *d > contract.valuation_date && *d < end),
        );
        dates.sort();
        dates.dedup();
        let parts = steps.div_ceil(dates.len().saturating_sub(1).max(1));
        if dates.len().saturating_sub(1) * parts > MICRO_MAX_STEPS {
            return Err(CbError::ResourceLimit(
                "enriched microstructure grid exceeds 512 steps".into(),
            ));
        }
        let mut session = 0;
        let mut points = vec![MicroPoint {
            time: 0.0,
            date: Some(contract.valuation_date),
            session,
        }];
        for pair in dates.windows(2) {
            let left = (pair[0] - contract.valuation_date) as f64 / 365.0;
            let right = (pair[1] - contract.valuation_date) as f64 / 365.0;
            for part in 1..=parts {
                let is_close = part == parts;
                if is_close && contract.calendar.is_business_day(pair[1])? {
                    session += 1;
                }
                points.push(MicroPoint {
                    time: if is_close {
                        right
                    } else {
                        left + (right - left) * part as f64 / parts as f64
                    },
                    date: is_close.then_some(pair[1]),
                    session,
                });
            }
        }
        Ok(Self {
            contract,
            market,
            points,
            sigma: vol.flat_volatility,
        })
    }

    fn discount(&self, left: f64, right: f64) -> Result<f64, CbError> {
        let d = self.market.discount_factor(right) / self.market.discount_factor(left);
        if !d.is_finite() || d <= 0.0 {
            return Err(CbError::NonFiniteResult);
        }
        Ok(d)
    }

    fn cash_discount(&self, left: f64, right: f64, rate: Option<f64>) -> Result<f64, CbError> {
        let Some(rate) = rate else {
            return self.discount(left, right);
        };
        let discount = (rate * (left - right)).exp();
        if !discount.is_finite() || discount <= 0.0 {
            return Err(CbError::NonFiniteResult);
        }
        Ok(discount)
    }

    fn survival(&self, left: f64, right: f64, extra_hazard: f64) -> Result<f64, CbError> {
        // Integrate the right-pillar constant curve without survival underflow.
        let mut mass = extra_hazard * (right - left);
        if let Some(curve) = &self.market.credit_curve {
            let mut start: f64 = 0.0;
            for (&end, &h) in curve.pillar_times.iter().zip(&curve.hazard_rates) {
                mass += h * (right.min(end) - left.max(start)).max(0.0);
                start = end;
            }
            if let Some(&h) = curve.hazard_rates.last() {
                mass += h * (right - left.max(start)).max(0.0);
            }
        }
        finite(&[mass])?;
        Ok((-mass).exp())
    }

    fn borrow_integral(&self, left: f64, right: f64) -> Result<f64, CbError> {
        let mut knots = vec![left, right];
        if let Some(curve) = &self.market.borrow_curve {
            knots.extend(
                curve
                    .times
                    .iter()
                    .copied()
                    .filter(|t| *t > left && *t < right),
            );
        }
        knots.sort_by(f64::total_cmp);
        let mut total = 0.0;
        for w in knots.windows(2) {
            total += (w[1] - w[0]) * self.market.borrow_rate((w[0] + w[1]) / 2.0)?;
        }
        Ok(total)
    }

    fn branches(&self, step: usize, spot: f64) -> Result<Vec<(f64, f64)>, CbError> {
        let l = self.points[step].time;
        let r = self.points[step + 1].time;
        let forward = spot / self.discount(l, r)? * (-self.borrow_integral(l, r)?).exp();
        let jump = self.sigma * (r - l).sqrt();
        let branches = if jump == 0.0 || spot == 0.0 {
            vec![(forward, 1.0)]
        } else {
            // Positive binomial law with exact ex-dividend forward first moment.
            let up = jump.exp();
            let down = (-jump).exp();
            let p_up = 1.0 / (1.0 + up);
            vec![(forward * down, 1.0 - p_up), (forward * up, p_up)]
        };
        for &(s, p) in &branches {
            finite(&[s, p])?;
        }
        Ok(branches)
    }

    fn dividends(&self, date: Date) -> Result<Vec<f64>, CbError> {
        let contractual: Vec<f64> = self
            .contract
            .events_on(date)
            .iter()
            .filter(|e| matches!(e.kind, EventKind::Dividend))
            .map(|e| e.cash_amount)
            .collect();
        let total: f64 = contractual.iter().sum();
        let market: f64 = self
            .market
            .dividends
            .iter()
            .filter(|d| d.date == date)
            .map(|d| d.amount)
            .sum();
        finite(&[total, market])?;
        if !contractual.is_empty() && market > 0.0 && (total - market).abs() > 1e-10 {
            return Err(invalid("contract and market dividend amounts disagree"));
        }
        // Contractual actions retain their individual rounding and source order.
        Ok(if contractual.is_empty() {
            vec![market]
        } else {
            contractual
        })
    }

    fn recovery(&self) -> f64 {
        self.market
            .credit_recovery
            .unwrap_or(self.contract.spec.spec.default_terms.recovery_rate)
    }

    fn accrued(&self, time: f64, before_payment: bool) -> f64 {
        let at = |date: Date| (date - self.contract.valuation_date) as f64 / 365.0;
        self.contract
            .coupons
            .iter()
            .filter(|coupon| {
                time > at(coupon.accrual_start)
                    && (time < at(coupon.payment_date)
                        || (before_payment && time == at(coupon.payment_date)))
                    && coupon.ex_coupon_date.is_none_or(|date| time < at(date))
            })
            .map(|coupon| {
                // Resolved amounts already carry their scheduled principal scaling.
                let fraction = ((time - at(coupon.accrual_start))
                    / (at(coupon.accrual_end) - at(coupon.accrual_start)))
                .clamp(0.0, 1.0);
                coupon.amount.unwrap_or(0.0) * fraction
            })
            .sum()
    }
}

#[derive(Clone, Copy)]
struct PledgeState {
    shares: f64,
    cash: f64,
    free_shares: f64,
    free_cash: f64,
    strike: f64,
    deadline: Option<usize>,
}

#[derive(Clone, Copy, Default)]
struct PledgeValue {
    price: f64,
    transfers: f64,
    breach: f64,
    recovery: f64,
    claim: f64,
}

struct PledgeTree<'a, 'b> {
    grid: &'a MicroGrid<'b>,
    config: &'a EbPledgeLockupConfig,
    secured: bool,
    unlocked: bool,
    nodes: usize,
}

impl PledgeTree<'_, '_> {
    fn unlocked_at(&self, time: f64) -> bool {
        self.unlocked
            || self
                .config
                .restricted_unlock_date
                .is_some_and(|d| (d - self.grid.contract.valuation_date) as f64 / 365.0 <= time)
    }

    fn claim(&self, time: f64) -> f64 {
        let principal = self
            .grid
            .contract
            .outstanding_principal_after_events_at(time);
        principal + self.grid.accrued(time, false)
    }

    fn recovery(&self, state: PledgeState, time: f64, spot: f64, claim: f64) -> f64 {
        let available = if self.secured {
            // Locked shares have covenant value, but cannot be sold or delivered.
            state.cash
                + (state.shares
                    + if self.unlocked_at(time) {
                        self.config.restricted_pledged_shares
                    } else {
                        0.0
                    })
                    * spot
                    * (1.0 - self.config.liquidation_haircut)
        } else {
            0.0
        };
        claim.min(available + self.grid.recovery() * (claim - available).max(0.0))
    }

    fn value(
        &mut self,
        step: usize,
        mut spot: f64,
        mut state: PledgeState,
    ) -> Result<PledgeValue, CbError> {
        self.nodes += 1;
        if self.nodes > MICRO_MAX_NODES {
            return Err(CbError::ResourceLimit(
                "exact pledge histories exceed 250000 nodes; shorten horizon/grid".into(),
            ));
        }
        let point = self.grid.points[step];
        let contract = self.grid.contract;
        let date = point.date.unwrap_or_else(|| {
            contract
                .valuation_date
                .add_days((point.time * 365.0).floor() as i32)
        });
        let mut distribution = 0.0;
        if step > 0 && point.date.is_some() {
            for dividend in self.grid.dividends(date)?.into_iter().filter(|d| *d > 0.0) {
                match self.config.dividend_mode {
                    EbDividendPassThroughMode::ConversionPriceAdjust => {
                        let mut ratio = contract.state.conversion_ratio;
                        crate::state::try_apply_corporate_action_to_terms(
                            &contract.spec,
                            &mut state.strike,
                            &mut ratio,
                            &CorporateAction::Dividend {
                                ex_date: date,
                                amount_per_share: dividend,
                                source_id: "microstructure-dividend".into(),
                            },
                            Some(spot),
                        )
                        .map_err(|e| invalid(&e.to_string()))?;
                    }
                    EbDividendPassThroughMode::EscrowInCollateral => {
                        state.cash +=
                            dividend * (state.shares + self.config.restricted_pledged_shares)
                    }
                    EbDividendPassThroughMode::PassThroughToHolder => {
                        distribution +=
                            dividend * (state.shares + self.config.restricted_pledged_shares)
                    }
                }
                spot = (spot - dividend).max(0.0);
            }
        }
        let event_cash = if point.date.is_some() {
            contract
                .events_on(date)
                .iter()
                .filter(|e| {
                    matches!(e.kind, EventKind::Coupon)
                        || (matches!(e.kind, EventKind::Redemption)
                            && contract
                                .state
                                .principal_schedule
                                .iter()
                                .any(|(d, _)| *d == date))
                })
                .map(|e| e.cash_amount)
                .sum::<f64>()
        } else {
            0.0
        };
        let claim = self.claim(point.time);
        finite(&[
            spot,
            state.strike,
            state.cash,
            claim,
            spot * (state.shares + self.config.restricted_pledged_shares),
            distribution,
            event_cash,
            self.config.maintenance_ratio_trigger * claim,
            self.config.topup_target_ratio * claim,
        ])?;
        let mut transfer = 0.0;
        if point.date.is_some() && contract.calendar.is_business_day(date)? {
            let weight = if self.unlocked_at(point.time) {
                1.0
            } else {
                self.config.restricted_covenant_weight
            };
            let mut collateral =
                state.cash + spot * (state.shares + weight * self.config.restricted_pledged_shares);
            if collateral + 1e-12 * claim < self.config.maintenance_ratio_trigger * claim
                && state.deadline.is_none()
            {
                state.deadline = Some(point.session + self.config.cure_sessions);
            }
            if state.deadline.is_some() {
                let need = (self.config.topup_target_ratio * claim - collateral).max(0.0);
                let cash = need.min(state.free_cash);
                state.cash += cash;
                state.free_cash -= cash;
                let shares = if spot > 0.0 {
                    ((need - cash) / spot).min(state.free_shares)
                } else {
                    0.0
                };
                state.shares += shares;
                state.free_shares -= shares;
                transfer = cash + shares * spot;
                collateral += transfer;
                if collateral + 1e-12 >= self.config.topup_target_ratio * claim {
                    state.deadline = None;
                }
                if state
                    .deadline
                    .is_some_and(|deadline| point.session >= deadline)
                {
                    if collateral + 1e-12 * claim < self.config.maintenance_ratio_trigger * claim {
                        // Liquidation enforces the contractual recovery claim;
                        // maintenance and cure above retain principal + accrued.
                        let default_claim = contract
                            .outstanding_principal_after_events_at(point.time)
                            + if contract.spec.spec.default_terms.accrued_coupon {
                                self.grid.accrued(point.time, false)
                            } else {
                                0.0
                            };
                        let recovery = self.recovery(state, point.time, spot, default_claim);
                        return Ok(PledgeValue {
                            price: recovery + distribution + event_cash,
                            transfers: transfer,
                            breach: 1.0,
                            recovery,
                            claim: default_claim,
                        });
                    }
                    state.deadline = None;
                }
            }
        }
        let mut hold = PledgeValue::default();
        if step + 1 == self.grid.points.len() {
            hold.price = contract
                .events_on(date)
                .iter()
                .filter(|e| matches!(e.kind, EventKind::Redemption) && e.source_id == "redemption")
                .map(|e| e.cash_amount)
                .sum();
        } else {
            let next = self.grid.points[step + 1];
            let discount = self.grid.discount(point.time, next.time)?;
            let survival =
                self.grid
                    .survival(point.time, next.time, self.config.sponsor_hazard_rate)?;
            let default_claim = contract.outstanding_principal_after_events_at(point.time)
                + if contract.spec.spec.default_terms.accrued_coupon {
                    self.grid.accrued(next.time, true)
                } else {
                    0.0
                };
            finite(&[default_claim])?;
            // Compensate the discrete step-end default jump: the survival/default
            // stock mixture, not just the survivor stock, has the quoted forward.
            let stock_mass =
                survival + (1.0 - survival) * (1.0 - self.config.equity_drop_on_sponsor_default);
            for (s, p) in self.grid.branches(step, spot / stock_mass)? {
                let child = self.value(step + 1, s, state)?;
                // Default precedes right-end amortization/dividend cash. Stock survives sponsor default.
                let recovery = self.recovery(
                    state,
                    next.time,
                    s * (1.0 - self.config.equity_drop_on_sponsor_default),
                    default_claim,
                );
                hold.price += p * discount * (survival * child.price + (1.0 - survival) * recovery);
                hold.transfers += p * discount * survival * child.transfers;
                hold.breach += p * survival * child.breach;
                hold.recovery += p * (survival * child.recovery + (1.0 - survival) * recovery);
                hold.claim += p * (survival * child.claim + (1.0 - survival) * default_claim);
            }
        }
        if point.date.is_some() {
            let ratio = contract.state.conversion_ratio * contract.state.conversion_price
                / state.strike
                * contract.outstanding_principal_after_events_at(point.time)
                / contract.state.outstanding_principal;
            finite(&[ratio])?;
            let deliverable = state.shares
                + if self.unlocked_at(point.time) {
                    self.config.restricted_pledged_shares
                } else {
                    0.0
                };
            let accrued = if contract.spec.spec.conversion.accrued_interest
                || contract
                    .spec
                    .spec
                    .conversion_settlement
                    .accrued_interest_on_conversion
            {
                claim - contract.outstanding_principal_after_events_at(point.time)
            } else {
                0.0
            };
            if contract.calendar.is_business_day(date)?
                && contract.conversion_is_available(date)
                && deliverable + 1e-12 >= ratio
                && ratio * spot + accrued > hold.price
            {
                hold = PledgeValue {
                    price: ratio * spot + accrued,
                    ..Default::default()
                };
            }
        }
        hold.price += distribution + event_cash;
        hold.transfers += transfer;
        finite(&[hold.price, hold.transfers, hold.recovery, hold.claim])?;
        Ok(hold)
    }
}

/// Bounded exact-path single-lot reference: spot maintenance at exchange closes,
/// mandatory cash-first cure, immediate fire sale at an uncured deadline. Locked
/// stock is excluded from sale recovery until unlock. Market credit intensity is
/// sponsor credit, not underlying-company default; the supplied standalone
/// sponsor intensity is additive. The unsecured baseline switches off ONLY
/// waterfall security (not covenants, cure or share-delivery constraints); the
/// no-top-up baseline sets sponsor capacities to zero. The unlock comparison
/// makes the single restricted lot immediately deliverable and liquidatable.
/// No legacy secured-recovery uplift is used. General rolling covenants and
/// strategic sponsor abandonment require additional state and are unsupported.
pub fn price_eb_with_pledge_and_lockup(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &EbPledgeLockupConfig,
) -> Result<EbPledgeLockupReport, CbError> {
    if [
        config.unrestricted_pledged_shares,
        config.restricted_pledged_shares,
        config.collateral_cash,
        config.sponsor_free_shares,
        config.sponsor_free_cash,
        config.sponsor_hazard_rate,
        config.maintenance_ratio_trigger,
        config.topup_target_ratio,
    ]
    .iter()
    .any(|x| !x.is_finite() || *x < 0.0)
        || [
            config.restricted_covenant_weight,
            config.liquidation_haircut,
            config.equity_drop_on_sponsor_default,
        ]
        .iter()
        .any(|x| !x.is_finite() || !(0.0..=1.0).contains(x))
        || config.maintenance_ratio_trigger < 1.0
        || config.topup_target_ratio < config.maintenance_ratio_trigger
        || config.cure_sessions > MICRO_MAX_STEPS
    {
        return Err(invalid(
            "invalid pledge capacities, ratios, haircut or cure sessions",
        ));
    }
    if contract.spec.spec.instrument_class != InstrumentClass::Exchangeable
        || !contract.spec.spec.issuer_calls.is_empty()
        || !contract.spec.spec.holder_puts.is_empty()
        || !contract.spec.spec.resets.is_empty()
        || contract.spec.spec.default_terms.default_date.is_some()
        || contract
            .spec
            .spec
            .conversion
            .mandatory_conversion_date
            .is_some()
        || contract.spec.spec.conversion_settlement.settlement_lag_days != 0
        || contract.spec.spec.conversion.settlement_lag_days != 0
        || contract.event_book.events.iter().any(|e| {
            e.date > contract.valuation_date
                && matches!(
                    e.kind,
                    EventKind::CorporateAction(_) | EventKind::Reset { .. }
                )
        })
    {
        return Err(CbError::UnsupportedClause("pledge reference supports EB voluntary exchange, dividends and amortization, without calls/puts/resets/dated default or delayed conversion".into()));
    }
    let end = contract.calendar.adjust(
        contract.spec.spec.maturity_date,
        BusinessDayConvention::Following,
    )?;
    if contract.event_book.events.iter().any(|e| e.date > end)
        || contract
            .state
            .principal_schedule
            .iter()
            .any(|(date, _)| *date >= end)
    {
        return Err(CbError::UnsupportedClause("pledge reference excludes post-maturity receivables and amortization at final redemption".into()));
    }
    let grid = MicroGrid::new(contract, market, end, config.lattice_steps)?;
    let run = |secured, topup, unlocked| {
        let state = PledgeState {
            shares: config.unrestricted_pledged_shares,
            cash: config.collateral_cash,
            free_shares: if topup {
                config.sponsor_free_shares
            } else {
                0.0
            },
            free_cash: if topup { config.sponsor_free_cash } else { 0.0 },
            strike: contract.state.conversion_price,
            deadline: None,
        };
        PledgeTree {
            grid: &grid,
            config,
            secured,
            unlocked,
            nodes: 0,
        }
        .value(0, market.spot, state)
    };
    let protected = run(true, true, false)?;
    let unsecured = run(false, true, false)?;
    let no_topup = run(true, false, false)?;
    let unlocked = run(true, true, true)?;
    let report = EbPledgeLockupReport {
        pledge_protected_price: protected.price,
        unsecured_eb_price: unsecured.price,
        no_topup_eb_price: no_topup.price,
        collateral_protection_uplift: protected.price - unsecured.price,
        lockup_illiquidity_discount: unlocked.price - protected.price,
        expected_cure_topup_value: protected.transfers,
        liquidation_breach_probability: protected.breach,
        effective_recovery_rate: if protected.claim > 0.0 {
            protected.recovery / protected.claim
        } else {
            0.0
        },
    };
    finite(&[
        report.pledge_protected_price,
        report.unsecured_eb_price,
        report.no_topup_eb_price,
        report.collateral_protection_uplift,
        report.lockup_illiquidity_discount,
        report.expected_cure_topup_value,
        report.liquidation_breach_probability,
        report.effective_recovery_rate,
    ])?;
    Ok(report)
}

#[derive(Clone, Debug, PartialEq)]
pub struct RedemptionNoticeWindowConfig {
    pub notice_trade_sessions: usize,
    pub notice_conversion_sessions: usize,
    /// Exchange sessions AFTER last conversion until the cash payment.
    pub payment_settlement_sessions: usize,
    pub already_announced: bool,
    /// Per-unit cash quote, excluding separately paid coupons through last conversion.
    pub redemption_cash_override: Option<f64>,
    /// Explicit delivery scenario, replacing the contract's ordinary conversion lag.
    pub t1_delivery_lag_sessions: usize,
    /// Exogenous execution-price reduction; not an endogenous issuance equilibrium.
    pub conversion_supply_impact_bps: f64,
    pub lattice_steps_per_session: usize,
}

impl Default for RedemptionNoticeWindowConfig {
    fn default() -> Self {
        Self {
            notice_trade_sessions: 5,
            notice_conversion_sessions: 7,
            payment_settlement_sessions: 2,
            already_announced: true,
            redemption_cash_override: None,
            t1_delivery_lag_sessions: 1,
            conversion_supply_impact_bps: 0.0,
            lattice_steps_per_session: 1,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RedemptionNoticeWindowReport {
    pub irrevocable_notice_price: f64,
    /// European risk-free cash-plus-BS-call proxy; excludes coupons/term changes.
    pub bs_notice_proxy_price: f64,
    pub notice_path_dependency_gap: f64,
    /// Lagged minus immediate-delivery price, before supply impact (signed).
    pub t1_delivery_execution_value: f64,
    pub supply_impact_haircut: f64,
    /// Unconditional Q election probability; default can make the sum below one.
    pub forced_conversion_probability: f64,
    pub redemption_cash_probability: f64,
}

#[derive(Clone, Copy, Default)]
struct NoticeValue {
    price: f64,
    conversion: f64,
    cash: f64,
}

struct NoticeTree<'a, 'b> {
    grid: &'a MicroGrid<'b>,
    last_conversion: Date,
    cash: f64,
    lag: usize,
    impact: f64,
    cash_rate: Option<f64>,
    nodes: usize,
}

impl NoticeTree<'_, '_> {
    fn delivery(&self, date: Date, time: f64, parity: f64) -> Result<f64, CbError> {
        let delivery = self
            .grid
            .contract
            .calendar
            .advance_business_days(date, self.lag as u32)?;
        let t = (delivery - self.grid.contract.valuation_date) as f64 / 365.0;
        let survival = self.grid.survival(time, t, 0.0)?;
        // A pending stock receivable is retained through delivery. Default pays
        // unsecured recovery of that receivable at delivery (independent credit).
        Ok(parity
            * (-self.grid.borrow_integral(time, t)?).exp()
            * (self.grid.cash_discount(time, t, self.cash_rate)? / self.grid.discount(time, t)?)
            * (survival + self.grid.recovery() * (1.0 - survival))
            * (1.0 - self.impact))
    }

    fn value(
        &mut self,
        step: usize,
        mut spot: f64,
        mut strike: f64,
    ) -> Result<NoticeValue, CbError> {
        self.nodes += 1;
        if self.nodes > MICRO_MAX_NODES {
            return Err(CbError::ResourceLimit(
                "exact notice histories exceed 250000 nodes; shorten horizon/grid".into(),
            ));
        }
        let point = self.grid.points[step];
        let contract = self.grid.contract;
        if step > 0
            && let Some(date) = point.date
        {
            for dividend in self.grid.dividends(date)?.into_iter().filter(|d| *d > 0.0) {
                let mut ratio = contract.state.conversion_ratio;
                crate::state::try_apply_corporate_action_to_terms(
                    &contract.spec,
                    &mut strike,
                    &mut ratio,
                    &CorporateAction::Dividend {
                        ex_date: date,
                        amount_per_share: dividend,
                        source_id: "microstructure-dividend".into(),
                    },
                    Some(spot),
                )
                .map_err(|e| invalid(&e.to_string()))?;
                spot = (spot - dividend).max(0.0);
            }
            for event in contract.events_on(date) {
                if let EventKind::Reset { price, .. } = event.kind {
                    strike = strike.min(price);
                }
            }
        }
        let mut hold = NoticeValue::default();
        if step + 1 == self.grid.points.len() {
            hold.price = self.cash;
            hold.cash = 1.0;
        } else {
            let next = self.grid.points[step + 1];
            let discount = self
                .grid
                .cash_discount(point.time, next.time, self.cash_rate)?;
            let survival = self.grid.survival(point.time, next.time, 0.0)?;
            for (s, p) in self.grid.branches(step, spot)? {
                let child = self.value(step + 1, s, strike)?;
                hold.price += p
                    * discount
                    * (survival * child.price
                        + (1.0 - survival) * self.grid.recovery() * self.cash);
                hold.conversion += p * survival * child.conversion;
                hold.cash += p * survival * child.cash;
            }
        }
        if let Some(date) = point.date {
            // Last trade is NOT an exercise cutoff: OTC liquidity is not a holder payoff.
            if date <= self.last_conversion
                && contract.calendar.is_business_day(date)?
                && contract.conversion_is_available(date)
            {
                let parity = contract.state.conversion_ratio
                    * (contract.state.conversion_price / strike)
                    * spot;
                let accrued = if contract.spec.spec.conversion.accrued_interest
                    || contract
                        .spec
                        .spec
                        .conversion_settlement
                        .accrued_interest_on_conversion
                {
                    self.grid.accrued(point.time, false)
                } else {
                    0.0
                };
                let converted = self.delivery(date, point.time, parity)? + accrued;
                if converted > hold.price {
                    hold = NoticeValue {
                        price: converted,
                        conversion: 1.0,
                        cash: 0.0,
                    };
                }
            }
            let priority = &contract.event_book.conflict_policy.priority;
            let put_over_call = priority
                .iter()
                .position(|p| *p == ExerciseConflictPriority::HolderPut)
                < priority
                    .iter()
                    .position(|p| *p == ExerciseConflictPriority::IssuerCall);
            if date <= self.last_conversion && put_over_call {
                for event in contract.events_on(date) {
                    if let EventKind::HolderPut { price, .. } = event.kind
                        && price > hold.price
                    {
                        hold = NoticeValue {
                            price,
                            cash: 1.0,
                            conversion: 0.0,
                        };
                    }
                }
            }
            if date <= self.last_conversion {
                hold.price += contract
                    .events_on(date)
                    .iter()
                    .filter(|e| matches!(e.kind, EventKind::Coupon))
                    .map(|e| e.cash_amount)
                    .sum::<f64>();
            }
        }
        finite(&[hold.price, hold.conversion, hold.cash])?;
        Ok(hold)
    }
}

/// Value a committed announcement, or an eligible board announcement TODAY.
/// The latter is a notice-branch value, not an optimized pre-announcement game.
/// Once entered, the call cannot be revoked by subsequent failed trigger closes.
/// Exchange-session cutoffs are inclusive; default cash is paid at step end.
/// Pending conversion shares survive CB termination until their delivery date.
/// The bounded reference rejects conditional resets/puts and overlapping pending
/// settlements rather than replacing their ordered histories with spot barriers.
pub fn evaluate_cb_redemption_notice_window(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &RedemptionNoticeWindowConfig,
) -> Result<RedemptionNoticeWindowReport, CbError> {
    notice_window_with_cash_rate(contract, market, config, None)
}

// Same stock/default law, but cash discounted at the execution account rate.
// This lets the tail analyzer compare all action cashflows on one funded basis.
pub(crate) fn notice_window_with_cash_rate(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &RedemptionNoticeWindowConfig,
    cash_rate: Option<f64>,
) -> Result<RedemptionNoticeWindowReport, CbError> {
    if cash_rate.is_some_and(|rate| !rate.is_finite()) {
        return Err(CbError::NonFiniteResult);
    }
    let sessions = config
        .notice_conversion_sessions
        .checked_add(config.payment_settlement_sessions)
        .ok_or_else(|| invalid("notice session overflow"))?;
    if config.notice_trade_sessions > config.notice_conversion_sessions
        || sessions > MICRO_MAX_STEPS
        || config.t1_delivery_lag_sessions > MICRO_MAX_STEPS
        || !(1..=32).contains(&config.lattice_steps_per_session)
        || !config.conversion_supply_impact_bps.is_finite()
        || !(0.0..=10000.0).contains(&config.conversion_supply_impact_bps)
        || config
            .redemption_cash_override
            .is_some_and(|x| !x.is_finite() || x <= 0.0)
    {
        return Err(invalid(
            "invalid notice cutoffs, delivery, impact or cash quote",
        ));
    }
    let eligible = contract
        .events_on(contract.valuation_date)
        .iter()
        .find_map(|e| match e.kind {
            EventKind::IssuerCall { price, trigger, .. }
                if trigger.is_none() || contract.state.soft_call_active =>
            {
                Some(price)
            }
            _ => None,
        });
    if !config.already_announced && eligible.is_none() {
        return Err(CbError::UnsupportedClause("no eligible initial board announcement; use the governance game for pre-announcement decisions".into()));
    }
    let cash = config.redemption_cash_override.or(eligible)
        .ok_or_else(|| invalid("an announced notice requires an explicit cash quote when no current call quote exists"))?;
    let last_conversion = contract.calendar.advance_business_days(
        contract.valuation_date,
        config.notice_conversion_sessions as u32,
    )?;
    let end = contract
        .calendar
        .advance_business_days(last_conversion, config.payment_settlement_sessions as u32)?;
    if end > contract.spec.spec.maturity_date {
        return Err(invalid(
            "notice payment extends beyond contractual maturity",
        ));
    }
    if !matches!(
        contract.spec.spec.instrument_class,
        InstrumentClass::PublicOffering
            | InstrumentClass::PrivatePlacement
            | InstrumentClass::Exchangeable
    ) || contract.spec.spec.credit_support.secured
        || contract.spec.spec.default_terms.default_date.is_some()
        || contract
            .spec
            .spec
            .conversion
            .mandatory_conversion_date
            .is_some()
        || contract
            .spec
            .spec
            .holder_puts
            .iter()
            .any(|p| p.trigger.is_some() || p.notice_days > 0)
        || contract.event_book.events.iter().any(|e| {
            e.date > contract.valuation_date
                && e.date <= end
                && matches!(
                    e.kind,
                    EventKind::CorporateAction(_)
                        | EventKind::Redemption
                        | EventKind::Reset {
                            trigger: Some(_),
                            ..
                        }
                )
        })
    {
        return Err(CbError::UnsupportedClause("notice reference requires ordinary CB/EB cash recovery without security, amortization, capital actions, maturity collision, dated default or conditional/pending puts/resets".into()));
    }
    let steps = sessions
        .max(1)
        .checked_mul(config.lattice_steps_per_session)
        .ok_or_else(|| invalid("notice grid overflow"))?;
    let grid = MicroGrid::new(contract, market, end, steps)?;
    // Reject dividend entitlement changes during pending share delivery: these
    // require a separately specified share/receivable record-date convention.
    let latest_delivery = contract
        .calendar
        .advance_business_days(last_conversion, config.t1_delivery_lag_sessions as u32)?;
    if config.t1_delivery_lag_sessions > 0
        && (market
            .dividends
            .iter()
            .any(|d| d.date > contract.valuation_date && d.date <= latest_delivery)
            || contract.event_book.events.iter().any(|e| {
                e.date > contract.valuation_date
                    && e.date <= latest_delivery
                    && matches!(e.kind, EventKind::Dividend | EventKind::CorporateAction(_))
            }))
    {
        return Err(CbError::UnsupportedClause(
            "dividends during possible pending share delivery need an entitlement convention"
                .into(),
        ));
    }
    let root_strike = contract.events_on(contract.valuation_date).iter().fold(
        contract.state.conversion_price,
        |strike, event| match event.kind {
            EventKind::Reset {
                price,
                trigger: None,
                ..
            } => strike.min(price),
            _ => strike,
        },
    );
    let run = |lag, impact| {
        NoticeTree {
            grid: &grid,
            last_conversion,
            cash,
            lag,
            impact,
            cash_rate,
            nodes: 0,
        }
        .value(0, market.spot, root_strike)
    };
    let immediate = run(0, 0.0)?;
    let lagged = run(config.t1_delivery_lag_sessions, 0.0)?;
    let impacted = run(
        config.t1_delivery_lag_sessions,
        config.conversion_supply_impact_bps / 10000.0,
    )?;
    let t = (last_conversion - contract.valuation_date) as f64 / 365.0;
    let payment = (end - contract.valuation_date) as f64 / 365.0;
    let bond = cash * grid.cash_discount(0.0, payment, cash_rate)?;
    let prepaid = contract.state.conversion_ratio
        * (contract.state.conversion_price / root_strike)
        * market.spot
        * (-grid.borrow_integral(0.0, t)?).exp()
        * (grid.cash_discount(0.0, t, cash_rate)? / grid.discount(0.0, t)?);
    let sd = grid.sigma * t.sqrt();
    let option = if sd == 0.0 {
        (prepaid - bond).max(0.0)
    } else {
        let d1 = (prepaid / bond).ln() / sd + sd / 2.0;
        prepaid * norm_cdf(d1) - bond * norm_cdf(d1 - sd)
    };
    let proxy = bond + option;
    finite(&[bond, prepaid, proxy])?;
    Ok(RedemptionNoticeWindowReport {
        irrevocable_notice_price: impacted.price,
        bs_notice_proxy_price: proxy,
        notice_path_dependency_gap: impacted.price - proxy,
        t1_delivery_execution_value: lagged.price - immediate.price,
        supply_impact_haircut: lagged.price - impacted.price,
        forced_conversion_probability: impacted.conversion,
        redemption_cash_probability: impacted.cash,
    })
}
