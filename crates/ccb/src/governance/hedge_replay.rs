use super::*;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CbHedgeInventoryState {
    pub cb_units: f64,
    pub sellable_shares: f64,
    pub locked_today_shares: f64,
    pub pending_conversion_shares: f64,
    pub short_borrowed_shares: f64,
    /// Gross loans opened this session; not returnable until the next session.
    pub same_day_borrowed_shares: f64,
    /// Total outstanding borrow ceiling, not unused capacity. Recall may leave
    /// outstanding borrow above this ceiling until a cover can actually fill.
    pub locate_capacity_shares: f64,
    pub cash: f64,
}

impl CbHedgeInventoryState {
    pub(super) fn validate(&self) -> Result<(), CbPricingError> {
        if [
            self.cb_units,
            self.sellable_shares,
            self.locked_today_shares,
            self.pending_conversion_shares,
            self.short_borrowed_shares,
            self.same_day_borrowed_shares,
            self.locate_capacity_shares,
        ]
        .iter()
        .any(|x| !x.is_finite() || *x < 0.0)
            || self.same_day_borrowed_shares > self.short_borrowed_shares
            || !self.cash.is_finite()
        {
            return Err(invalid(
                "inventory must be finite and non-negative except cash",
            ));
        }
        Ok(())
    }
    pub(super) fn net_shares(&self) -> f64 {
        self.sellable_shares + self.locked_today_shares + self.pending_conversion_shares
            - self.short_borrowed_shares
    }
    pub(super) fn wealth(&self, spot: f64, cb: f64) -> f64 {
        self.cash + self.net_shares() * spot + self.cb_units * cb
    }
    pub(super) fn next_session(&mut self) {
        self.sellable_shares += self.locked_today_shares + self.pending_conversion_shares;
        self.locked_today_shares = 0.0;
        self.pending_conversion_shares = 0.0;
        self.same_day_borrowed_shares = 0.0;
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CbMarketSessionBar {
    pub date: Date,
    pub stock_open: f64,
    pub stock_close: f64,
    pub cb_dirty_close: f64,
    /// Close delta, in shares per CB unit; never used to trade that day's open.
    pub cb_model_delta: f64,
    pub stock_dividend_per_share: f64,
    pub cb_coupon_per_unit: f64,
    /// Adverse-side zero depth: buys fail at limit-up, sells fail at limit-down.
    /// With no separate opening depth feed, the flag applies to both executions.
    pub limit_up_locked: bool,
    pub limit_down_locked: bool,
    pub borrow_recall_shares: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CbHedgeExecutionConfig {
    pub stock_commission_bps: f64,
    pub stock_stamp_duty_sell_bps: f64,
    pub cb_commission_bps: f64,
    pub annual_borrow_rate: f64,
    pub annual_cash_rate: f64,
}

impl Default for CbHedgeExecutionConfig {
    fn default() -> Self {
        Self {
            stock_commission_bps: 0.0,
            stock_stamp_duty_sell_bps: 5.0,
            cb_commission_bps: 0.0,
            annual_borrow_rate: 0.0,
            annual_cash_rate: 0.0,
        }
    }
}

impl CbHedgeExecutionConfig {
    pub(super) fn validate(&self) -> Result<(), CbPricingError> {
        if [
            self.stock_commission_bps,
            self.stock_stamp_duty_sell_bps,
            self.cb_commission_bps,
        ]
        .iter()
        .any(|x| !x.is_finite() || !(0.0..=10_000.0).contains(x))
            || self.stock_commission_bps + self.stock_stamp_duty_sell_bps > 10_000.0
            || !self.annual_borrow_rate.is_finite()
            || self.annual_borrow_rate < 0.0
            || !self.annual_cash_rate.is_finite()
        {
            return Err(invalid(
                "invalid hedge commissions, stamp duty or funding rates",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CbHedgeReplayReport {
    pub final_state: CbHedgeInventoryState,
    pub final_total_wealth: f64,
    pub total_net_pnl: f64,
    /// Stock-only close-to-open PnL: the feed has no CB opening quote.
    pub overnight_gap_pnl: f64,
    /// Signed cost of unfilled sales specifically attributable to T+1 locks,
    /// over the following observed price move (positive loss, negative benefit).
    pub unhedged_t1_lock_slippage: f64,
    /// Counts partially or wholly unfilled orders, including outstanding recalls.
    pub blocked_trade_count: usize,
    pub session_pnls: Vec<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CbHedgeOrder {
    /// Signed units, executed at the session's dirty CB close (0.001 tick).
    TradeCb { units: f64 },
    /// CB principal is removed now; the delivered shares become sellable next session.
    ConvertCb {
        units: f64,
        face_per_unit: f64,
        conversion_price: f64,
    },
    /// Signed shares; buys cover prior-session loans first, remaining buys lock T+1.
    TradeStock { shares: f64 },
}

#[derive(Clone, Debug, PartialEq)]
pub struct CbHedgeSessionOrders {
    pub date: Date,
    /// Executed in order, permitting CB T+0 round trips but not stock round trips.
    pub close_orders: Vec<CbHedgeOrder>,
}

#[derive(Clone, Copy, Default)]
pub(super) struct StockFill {
    pub(super) filled: f64,
    pub(super) blocked: bool,
    pub(super) locked_residual: f64,
}

pub(super) fn stock_trade(
    state: &mut CbHedgeInventoryState,
    shares: f64,
    price: f64,
    limits: (bool, bool),
    config: &CbHedgeExecutionConfig,
    relaxed: bool,
) -> StockFill {
    stock_trade_with_constraints(state, shares, price, limits, config, relaxed, relaxed)
}

fn stock_trade_with_constraints(
    state: &mut CbHedgeInventoryState,
    shares: f64,
    price: f64,
    limits: (bool, bool),
    config: &CbHedgeExecutionConfig,
    relax_t1: bool,
    relax_locate: bool,
) -> StockFill {
    if shares == 0.0 {
        return StockFill::default();
    }
    if (shares > 0.0 && limits.0) || (shares < 0.0 && limits.1) {
        return StockFill {
            blocked: true,
            ..StockFill::default()
        };
    }
    if shares > 0.0 {
        let prior = state.short_borrowed_shares - state.same_day_borrowed_shares;
        let cover = shares.min(if relax_t1 {
            state.short_borrowed_shares
        } else {
            prior
        });
        // Only the explicitly counterfactual relaxation can return today's loans.
        state.same_day_borrowed_shares -= (cover - prior).max(0.0);
        state.short_borrowed_shares -= cover;
        state.locked_today_shares += shares - cover;
        state.cash -= shares * price * (1.0 + config.stock_commission_bps / 10_000.0);
        StockFill {
            filled: shares,
            ..StockFill::default()
        }
    } else {
        let requested = -shares;
        let sell = requested.min(state.sellable_shares);
        state.sellable_shares -= sell;
        let mut delivered = sell;
        let mut remaining = requested - sell;
        if relax_t1 {
            let locked = remaining.min(state.locked_today_shares);
            state.locked_today_shares -= locked;
            remaining -= locked;
            let pending = remaining.min(state.pending_conversion_shares);
            state.pending_conversion_shares -= pending;
            remaining -= pending;
            delivered += locked + pending;
        }
        let borrow = if relax_locate {
            remaining
        } else {
            remaining.min((state.locate_capacity_shares - state.short_borrowed_shares).max(0.0))
        };
        state.short_borrowed_shares += borrow;
        state.same_day_borrowed_shares += borrow;
        remaining -= borrow;
        // A small partial fill can disappear when subtracted from a large order.
        let filled = if remaining > 0.0 {
            delivered + borrow
        } else {
            requested
        };
        state.cash += filled
            * price
            * (1.0 - (config.stock_commission_bps + config.stock_stamp_duty_sell_bps) / 10_000.0);
        StockFill {
            filled: -filled,
            blocked: remaining > 1e-12,
            locked_residual: remaining
                .min(state.locked_today_shares + state.pending_conversion_shares),
        }
    }
}

pub(super) fn cover_recall(
    state: &mut CbHedgeInventoryState,
    recall: &mut f64,
    price: f64,
    limits: (bool, bool),
    config: &CbHedgeExecutionConfig,
) -> StockFill {
    *recall = recall.min(state.short_borrowed_shares);
    let eligible = state.short_borrowed_shares - state.same_day_borrowed_shares;
    let in_kind = recall.min(state.sellable_shares).min(eligible);
    state.sellable_shares -= in_kind;
    state.short_borrowed_shares -= in_kind;
    *recall -= in_kind;
    let eligible = state.short_borrowed_shares - state.same_day_borrowed_shares;
    let mut fill = stock_trade(state, recall.min(eligible), price, limits, config, false);
    *recall = (*recall - fill.filled).max(0.0);
    fill.blocked |= *recall > 1e-12;
    fill
}

/// Causal delta replay of a fixed CB book. At each open retry the previous
/// close's target; at each close target -cb_units * cb_model_delta. The initial
/// state is measured at the first open; its existing locks do NOT release until
/// the second supplied exchange session. Initial CB marking uses first dirty close.
/// Sessions must be a complete ordered exchange-session tape (no calendar is supplied).
pub fn replay_cb_t0_t1_hedge_book(
    initial: &CbHedgeInventoryState,
    sessions: &[CbMarketSessionBar],
    config: &CbHedgeExecutionConfig,
) -> Result<CbHedgeReplayReport, CbPricingError> {
    replay_book(initial, sessions, None, config)
}

/// Explicit execution variant: replaces automatic delta orders, not financing,
/// distributions or mandatory recall handling. No order is silently reordered.
pub fn replay_cb_t0_t1_hedge_book_with_orders(
    initial: &CbHedgeInventoryState,
    sessions: &[CbMarketSessionBar],
    orders: &[CbHedgeSessionOrders],
    config: &CbHedgeExecutionConfig,
) -> Result<CbHedgeReplayReport, CbPricingError> {
    replay_book(initial, sessions, Some(orders), config)
}

pub(super) fn replay_book(
    initial: &CbHedgeInventoryState,
    sessions: &[CbMarketSessionBar],
    orders: Option<&[CbHedgeSessionOrders]>,
    config: &CbHedgeExecutionConfig,
) -> Result<CbHedgeReplayReport, CbPricingError> {
    initial.validate()?;
    config.validate()?;
    if sessions.is_empty() {
        return Err(invalid("replay requires at least one marked session"));
    }
    for (index, bar) in sessions.iter().enumerate() {
        if (index > 0 && bar.date <= sessions[index - 1].date)
            || [bar.stock_open, bar.stock_close, bar.cb_dirty_close]
                .iter()
                .any(|x| !x.is_finite() || *x <= 0.0)
            || [
                bar.stock_dividend_per_share,
                bar.cb_coupon_per_unit,
                bar.borrow_recall_shares,
            ]
            .iter()
            .any(|x| !x.is_finite() || *x < 0.0)
            || !cb_quote_on_tick(bar.cb_dirty_close)
            || !bar.cb_model_delta.is_finite()
            || (bar.limit_up_locked && bar.limit_down_locked)
        {
            return Err(invalid(
                "invalid/unsorted session bar or off-tick dirty CB price",
            ));
        }
    }
    if let Some(orders) = orders {
        if orders.windows(2).any(|w| w[0].date >= w[1].date)
            || orders
                .iter()
                .any(|o| sessions.binary_search_by_key(&o.date, |s| s.date).is_err())
        {
            return Err(invalid(
                "orders must be chronological and match supplied sessions",
            ));
        }
        for order in orders.iter().flat_map(|x| &x.close_orders) {
            let valid = match *order {
                CbHedgeOrder::TradeCb { units } => units.is_finite(),
                CbHedgeOrder::TradeStock { shares } => shares.is_finite(),
                CbHedgeOrder::ConvertCb {
                    units,
                    face_per_unit,
                    conversion_price,
                } => {
                    units.is_finite()
                        && units >= 0.0
                        && face_per_unit.is_finite()
                        && face_per_unit > 0.0
                        && conversion_price.is_finite()
                        && conversion_price > 0.0
                }
            };
            if !valid {
                return Err(invalid("invalid hedge execution instruction"));
            }
        }
    }
    let initial_wealth = initial.wealth(sessions[0].stock_open, sessions[0].cb_dirty_close);
    let mut state = *initial;
    let mut previous_wealth = initial_wealth;
    let mut gap = 0.0;
    let mut slippage = 0.0;
    let mut prior_locked_residual = 0.0;
    let mut blocked = 0;
    let mut pnls = Vec::with_capacity(sessions.len());
    let mut recall = (state.short_borrowed_shares - state.locate_capacity_shares).max(0.0);
    for (index, bar) in sessions.iter().enumerate() {
        if index > 0 {
            let prior = &sessions[index - 1];
            let dt = (bar.date - prior.date) as f64 / 365.0;
            gap += state.net_shares() * (bar.stock_open - prior.stock_close);
            slippage -= prior_locked_residual * (bar.stock_open - prior.stock_close);
            state.cash = state.cash * (config.annual_cash_rate * dt).exp()
                - state.short_borrowed_shares * prior.stock_close * config.annual_borrow_rate * dt;
            state.next_session();
        }
        // Cash distributions precede today's executions; short stock owes its dividend.
        state.cash += (state.sellable_shares + state.locked_today_shares
            - state.short_borrowed_shares)
            * bar.stock_dividend_per_share
            + state.cb_units * bar.cb_coupon_per_unit;
        state.locate_capacity_shares =
            (state.locate_capacity_shares - bar.borrow_recall_shares).max(0.0);
        recall = (recall + bar.borrow_recall_shares)
            .min(state.short_borrowed_shares)
            .max((state.short_borrowed_shares - state.locate_capacity_shares).max(0.0));
        let fill = cover_recall(
            &mut state,
            &mut recall,
            bar.stock_open,
            (bar.limit_up_locked, bar.limit_down_locked),
            config,
        );
        blocked += usize::from(fill.blocked);
        let mut opening_lock = 0.0;
        if orders.is_none() && index > 0 {
            let requested =
                -state.cb_units * sessions[index - 1].cb_model_delta - state.net_shares();
            finite(&[requested])?;
            let fill = stock_trade(
                &mut state,
                requested,
                bar.stock_open,
                (bar.limit_up_locked, bar.limit_down_locked),
                config,
                false,
            );
            blocked += usize::from(fill.blocked);
            opening_lock = fill.locked_residual;
        }
        slippage -= opening_lock * (bar.stock_close - bar.stock_open);
        let fill = cover_recall(
            &mut state,
            &mut recall,
            bar.stock_close,
            (bar.limit_up_locked, bar.limit_down_locked),
            config,
        );
        blocked += usize::from(fill.blocked);
        prior_locked_residual = 0.0;
        if let Some(tape) = orders {
            if let Ok(i) = tape.binary_search_by_key(&bar.date, |o| o.date) {
                for order in &tape[i].close_orders {
                    match *order {
                        CbHedgeOrder::TradeStock { shares } => {
                            let fill = stock_trade(
                                &mut state,
                                shares,
                                bar.stock_close,
                                (bar.limit_up_locked, bar.limit_down_locked),
                                config,
                                false,
                            );
                            blocked += usize::from(fill.blocked);
                            prior_locked_residual += fill.locked_residual;
                        }
                        CbHedgeOrder::TradeCb { units } => {
                            let filled = cb_trade(&mut state, units, bar.cb_dirty_close, config);
                            blocked += usize::from(filled != units);
                        }
                        CbHedgeOrder::ConvertCb {
                            units,
                            face_per_unit,
                            conversion_price,
                        } => {
                            let filled = units.min(state.cb_units);
                            blocked += usize::from(filled != units);
                            state.cb_units -= filled;
                            state.pending_conversion_shares +=
                                filled * face_per_unit / conversion_price;
                        }
                    }
                }
            }
        } else {
            let requested = -state.cb_units * bar.cb_model_delta - state.net_shares();
            finite(&[requested])?;
            let fill = stock_trade(
                &mut state,
                requested,
                bar.stock_close,
                (bar.limit_up_locked, bar.limit_down_locked),
                config,
                false,
            );
            blocked += usize::from(fill.blocked);
            prior_locked_residual = fill.locked_residual;
        }
        prior_locked_residual =
            prior_locked_residual.min(state.locked_today_shares + state.pending_conversion_shares);
        state.validate()?;
        let wealth = state.wealth(bar.stock_close, bar.cb_dirty_close);
        let pnl = wealth - previous_wealth;
        finite(&[wealth, gap, slippage, pnl])?;
        pnls.push(pnl);
        previous_wealth = wealth;
    }
    finite(&[initial_wealth, previous_wealth - initial_wealth])?;
    Ok(CbHedgeReplayReport {
        final_state: state,
        final_total_wealth: previous_wealth,
        total_net_pnl: previous_wealth - initial_wealth,
        overnight_gap_pnl: gap,
        unhedged_t1_lock_slippage: slippage,
        blocked_trade_count: blocked,
        session_pnls: pnls,
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct CbConstrainedHedgeGridConfig {
    pub initial_stock_price: f64,
    pub annual_stock_volatility: f64,
    /// Physical drift for the expectation, not necessarily risk neutral.
    pub annual_stock_drift: f64,
    pub horizon_sessions: usize,
    /// At least two permits an intraday T+1 constraint; one is a close-only model.
    pub periods_per_session: usize,
    pub trading_sessions_per_year: usize,
    /// Strictly ordered signed SHARE orders, containing zero. Partial fills are
    /// inadmissible DP actions; the relaxation contains every constrained action.
    pub stock_trade_sizes: Vec<f64>,
    pub max_states: usize,
    pub execution: CbHedgeExecutionConfig,
    /// Terminal CB payoff max(redemption, conversion_ratio * S); no early exercise.
    pub terminal_cb_redemption: f64,
    pub terminal_conversion_ratio: f64,
    /// V_T = target_cash + target_cb_units * terminal CB payoff.
    /// Zero target_cb_units hedges an owned CB to a cash target; a positive value
    /// can instead represent a CB liability to replicate from cash/stock.
    pub target_cash: f64,
    pub target_cb_units: f64,
}

impl Default for CbConstrainedHedgeGridConfig {
    fn default() -> Self {
        Self {
            initial_stock_price: 10.0,
            annual_stock_volatility: 0.3,
            annual_stock_drift: 0.0,
            horizon_sessions: 2,
            periods_per_session: 2,
            trading_sessions_per_year: 252,
            stock_trade_sizes: vec![-10.0, 0.0, 10.0],
            max_states: 250_000,
            execution: CbHedgeExecutionConfig::default(),
            terminal_cb_redemption: 100.0,
            terminal_conversion_ratio: 10.0,
            target_cash: 100.0,
            target_cb_units: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CbConstrainedHedgePolicyReport {
    pub min_expected_squared_hedging_error: f64,
    pub unconstrained_hedging_error: f64,
    /// Difference in MSE (includes bias), removing BOTH T+1 and locate constraints.
    pub t1_constraint_variance_penalty: f64,
    /// Shares bought positive / sold negative, selected at the initial node.
    pub optimal_initial_stock_trade: f64,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct HedgeKey {
    step: usize,
    spot: i32,
    inventory: [u64; 6],
}

struct HedgeDp<'a> {
    config: &'a CbConstrainedHedgeGridConfig,
    relaxed: bool,
    law: HedgeLaw,
    memo: BTreeMap<HedgeKey, (f64, f64)>,
    visited: usize,
}

impl HedgeDp<'_> {
    fn value(
        &mut self,
        step: usize,
        spot_index: i32,
        state: CbHedgeInventoryState,
    ) -> Result<(f64, f64), CbPricingError> {
        let key = HedgeKey {
            step,
            spot: spot_index,
            inventory: [
                state.sellable_shares,
                state.locked_today_shares,
                state.pending_conversion_shares,
                state.short_borrowed_shares,
                state.same_day_borrowed_shares,
                state.cash,
            ]
            .map(|x| if x == 0.0 { 0 } else { x.to_bits() }),
        };
        if let Some(value) = self.memo.get(&key) {
            return Ok(*value);
        }
        self.visited += 1;
        if self.visited > self.config.max_states {
            return Err(CbPricingError::ResourceLimit(
                "hedge DP exceeds max_states".into(),
            ));
        }
        let spot = policy_spot(self.config, self.law, step, spot_index);
        finite(&[spot])?;
        if spot <= 0.0 {
            return Err(CbPricingError::NonFiniteResult);
        }
        if step == self.law.steps {
            let cb = policy_payoff(self.config, spot);
            let target = self.config.target_cash + self.config.target_cb_units * cb;
            let error = (state.wealth(spot, cb) - target).powi(2);
            finite(&[error])?;
            self.memo.insert(key, (error, 0.0));
            return Ok((error, 0.0));
        }
        let mut best = (f64::INFINITY, 0.0);
        // Zero first gives a stable no-turnover tie break.
        for trade in std::iter::once(0.0).chain(
            self.config
                .stock_trade_sizes
                .iter()
                .copied()
                .filter(|x| *x != 0.0),
        ) {
            // Including the original execution transition in the relaxation is
            // essential: a clipped action grid or forced netting is NOT a superset.
            for relax_execution in [false, true]
                .into_iter()
                .take(if self.relaxed { 2 } else { 1 })
            {
                let mut after = state;
                let fill = stock_trade(
                    &mut after,
                    trade,
                    spot,
                    (false, false),
                    &self.config.execution,
                    relax_execution,
                );
                if fill.blocked || fill.filled != trade {
                    continue;
                }
                let after = advance_policy_state(after, spot, step, self.config, self.law)?;
                let error = if self.law.jump == 0.0 {
                    self.value(step + 1, spot_index, after)?.0
                } else {
                    let mut error = 0.0;
                    for (movement, probability) in [(-1, 1.0 - self.law.p_up), (1, self.law.p_up)] {
                        if probability > 0.0 {
                            error +=
                                probability * self.value(step + 1, spot_index + movement, after)?.0;
                        }
                    }
                    error
                };
                if error < best.0 {
                    best = (error, trade);
                }
            }
        }
        finite(&[best.0])?;
        self.memo.insert(key, best);
        Ok(best)
    }
}

/// Exact backward induction on a finite binomial/action grid, with inventory,
/// unsettled shares AND cash in the state. No continuous-hedge approximation or
/// fitted variance penalty. Both solves have the same cash/CB liability, fees and
/// action grid; only stock sellability/locate feasibility is relaxed.
pub fn solve_cb_t0_t1_constrained_hedge(
    initial: &CbHedgeInventoryState,
    config: &CbConstrainedHedgeGridConfig,
) -> Result<CbConstrainedHedgePolicyReport, CbPricingError> {
    let law = hedge_law(initial, config, false)?;
    let solve = |relaxed| {
        HedgeDp {
            config,
            relaxed,
            law,
            memo: BTreeMap::new(),
            visited: 0,
        }
        .value(0, 0, *initial)
    };
    let (error, trade) = solve(false)?;
    let unconstrained = solve(true)?.0;
    let penalty = error - unconstrained;
    if penalty < -1e-10 * (1.0 + error) {
        return Err(CbPricingError::Solver(
            "hedge relaxation did not contain constrained policies".into(),
        ));
    }
    Ok(CbConstrainedHedgePolicyReport {
        min_expected_squared_hedging_error: error,
        unconstrained_hedging_error: unconstrained,
        t1_constraint_variance_penalty: penalty.max(0.0),
        optimal_initial_stock_trade: trade,
    })
}

pub(super) fn cb_trade(
    state: &mut CbHedgeInventoryState,
    units: f64,
    price: f64,
    config: &CbHedgeExecutionConfig,
) -> f64 {
    let filled = units.max(-state.cb_units);
    state.cb_units += filled;
    state.cash -= filled * price + filled.abs() * price * config.cb_commission_bps / 10_000.0;
    filled
}

#[derive(Clone, Copy)]
struct HedgeLaw {
    steps: usize,
    dt: f64,
    jump: f64,
    p_up: f64,
}

fn hedge_law(
    initial: &CbHedgeInventoryState,
    config: &CbConstrainedHedgeGridConfig,
    allow_recall: bool,
) -> Result<HedgeLaw, CbPricingError> {
    initial.validate()?;
    config.execution.validate()?;
    if !config.initial_stock_price.is_finite()
        || config.initial_stock_price <= 0.0
        || !config.annual_stock_volatility.is_finite()
        || config.annual_stock_volatility < 0.0
        || !config.annual_stock_drift.is_finite()
        || !config.target_cash.is_finite()
        || [
            config.terminal_cb_redemption,
            config.terminal_conversion_ratio,
            config.target_cb_units,
        ]
        .iter()
        .any(|x| !x.is_finite() || *x < 0.0)
        || config.horizon_sessions == 0
        || config.periods_per_session == 0
        || config.trading_sessions_per_year == 0
        || config.max_states == 0
        || config.stock_trade_sizes.iter().any(|x| !x.is_finite())
        || config.stock_trade_sizes.windows(2).any(|w| w[0] >= w[1])
        || !config.stock_trade_sizes.contains(&0.0)
        || (!allow_recall && initial.short_borrowed_shares > initial.locate_capacity_shares)
    {
        return Err(invalid(
            "invalid hedge DP law, action grid, liability or inventory",
        ));
    }
    let steps = config
        .horizon_sessions
        .checked_mul(config.periods_per_session)
        .ok_or_else(|| CbPricingError::ResourceLimit("hedge horizon overflow".into()))?;
    if steps > 64 || config.stock_trade_sizes.len() > 101 || config.max_states > 2_000_000 {
        return Err(CbPricingError::ResourceLimit(
            "hedge DP grid exceeds resource bounds".into(),
        ));
    }
    let dt = 1.0 / config.trading_sessions_per_year as f64 / config.periods_per_session as f64;
    let jump = config.annual_stock_volatility * dt.sqrt();
    let drift = config.annual_stock_drift * dt;
    let p_up = if jump == 0.0 {
        0.5
    } else if jump < 1e-4 {
        // Factor exp(-jump) out of both differences near the deterministic limit.
        (drift + jump).exp_m1() / (2.0 * jump).exp_m1()
    } else {
        (drift.exp() - (-jump).exp()) / (jump.exp() - (-jump).exp())
    };
    if !p_up.is_finite() || !(0.0..=1.0).contains(&p_up) {
        return Err(invalid("hedge CRR drift outside branch bounds"));
    }
    Ok(HedgeLaw {
        steps,
        dt,
        jump,
        p_up,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct T0T1PolicyStateKey {
    pub step: usize,
    pub spot_node: i32,
    /// Pre-observation [CB, sellable, locked, pending, short, locate, cash, new loans].
    pub inventory_bits: [u64; 8],
}

impl T0T1PolicyStateKey {
    pub fn new(
        step: usize,
        spot_node: i32,
        state: &CbHedgeInventoryState,
    ) -> Result<Self, CbPricingError> {
        state.validate()?;
        Ok(Self {
            step,
            spot_node,
            inventory_bits: [
                state.cb_units,
                state.sellable_shares,
                state.locked_today_shares,
                state.pending_conversion_shares,
                state.short_borrowed_shares,
                state.locate_capacity_shares,
                state.cash,
                state.same_day_borrowed_shares,
            ]
            .map(|x| if x == 0.0 { 0 } else { x.to_bits() }),
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct T0T1HedgeAction {
    pub stock_shares: f64,
    pub cb_units: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct T0T1PolicyDecision {
    /// Index also selects execution: in world A the first action-grid half
    /// preserves T+1 financing, the second permits immediate unlocking.
    pub action_index: usize,
    pub expected_squared_error: f64,
    /// Same order as the exported actions; None is an infeasible complete fill.
    pub action_values: Vec<Option<f64>>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct T0T1NodeInput {
    pub cb_dirty_price: f64,
    pub cb_delta: f64,
    pub cb_gamma: f64,
    pub stock_dividend_per_share: f64,
    pub cb_coupon_per_unit: f64,
    /// Total available ceiling before this observation's recall.
    pub locate_capacity_shares: f64,
    pub borrow_recall_shares: f64,
    pub limit_up_locked: bool,
    pub limit_down_locked: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct T0T1PolicyConfig {
    /// Per world: grid.max_states and at most 20 million action-value cells.
    pub grid: CbConstrainedHedgeGridConfig,
    /// Strictly increasing signed CB orders containing zero; no CB shorting.
    pub cb_trade_sizes: Vec<f64>,
    /// Row k has k+1 nodes ordered down to up, including the terminal row.
    /// In the deterministic limit every entry describes the same spot.
    pub node_inputs: Vec<Vec<T0T1NodeInput>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct T0T1SolvedPolicy {
    pub initial: CbHedgeInventoryState,
    pub config: T0T1PolicyConfig,
    /// Two equal copies of the no-trade-first stock-major/CB-minor grid.
    /// In A these select constrained/unlocked execution respectively; in B/C
    /// the second copy is equivalent and deterministic ties select the first.
    pub actions: Vec<T0T1HedgeAction>,
    pub policy: BTreeMap<T0T1PolicyStateKey, T0T1PolicyDecision>,
    pub t1_relaxed_policy: BTreeMap<T0T1PolicyStateKey, T0T1PolicyDecision>,
    pub no_proxy_policy: BTreeMap<T0T1PolicyStateKey, T0T1PolicyDecision>,
    pub constrained_expected_squared_error: f64,
    pub t1_relaxed_expected_squared_error: f64,
    pub no_proxy_expected_squared_error: f64,
    /// A, B, C respectively, including terminal states.
    pub state_counts: [usize; 3],
    pub infeasible_action_counts: [usize; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum T0T1ReplayMode {
    OnGridExact,
    /// Spot-linear per-action values at identical inventory/cash and compatible
    /// node constraints/quotes. No cash/inventory extrapolation is supported.
    InterpolatedContinuation,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CbHedgeSessionBar {
    pub step: usize,
    pub session_index: usize,
    pub stock_price: f64,
    pub node: T0T1NodeInput,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum T0T1PolicyWorld {
    T1Relaxed,
    NoProxy,
    WithProxy,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct T0T1ReplayExecution {
    pub step: usize,
    pub session_index: usize,
    pub world: T0T1PolicyWorld,
    pub action: T0T1HedgeAction,
    pub recall_covered_shares: f64,
    pub blocked_recall_shares: f64,
    /// Mandatory recalls may be blocked; selected discretionary orders fill fully.
    pub blocked_fill_count: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct T0T1OptimalReplayReport {
    /// Worlds A (T+1 relaxed), B (no proxy), C (with proxy).
    pub final_inventories: [CbHedgeInventoryState; 3],
    pub final_wealth: [f64; 3],
    pub realized_squared_errors: [f64; 3],
    pub executions: Vec<T0T1ReplayExecution>,
    pub delta_hedge_pnl: f64,
    pub gamma_scalping_pnl: f64,
    pub carry_and_fees_pnl: f64,
    pub model_revaluation_residual_pnl: f64,
    pub t1_lockup_cost: f64,
    pub t0_proxy_alpha: f64,
    pub net_pnl: f64,
    pub interpolation_count: usize,
}

const POLICY_WORLDS: [T0T1PolicyWorld; 3] = [
    T0T1PolicyWorld::T1Relaxed,
    T0T1PolicyWorld::NoProxy,
    T0T1PolicyWorld::WithProxy,
];

fn policy_spot(grid: &CbConstrainedHedgeGridConfig, law: HedgeLaw, step: usize, node: i32) -> f64 {
    grid.initial_stock_price
        * if law.jump == 0.0 {
            (grid.annual_stock_drift * law.dt * step as f64).exp()
        } else {
            (law.jump * f64::from(node)).exp()
        }
}

fn policy_payoff(grid: &CbConstrainedHedgeGridConfig, spot: f64) -> f64 {
    grid.terminal_cb_redemption
        .max(grid.terminal_conversion_ratio * spot)
}

fn policy_close(a: f64, b: f64) -> bool {
    a.is_finite()
        && b.is_finite()
        && (a - b).abs() <= 32.0 * f64::EPSILON * a.abs().max(b.abs()).max(1.0)
}

fn cb_quote_on_tick(price: f64) -> bool {
    let ticks = price * 1000.0;
    ticks.is_finite() && ticks.round() >= 1.0 && (ticks - ticks.round()).abs() <= 1e-7
}

fn validate_policy_node(node: &T0T1NodeInput, terminal: bool) -> Result<(), CbPricingError> {
    finite(&[node.cb_delta, node.cb_gamma])?;
    if [
        node.cb_dirty_price,
        node.stock_dividend_per_share,
        node.cb_coupon_per_unit,
        node.locate_capacity_shares,
        node.borrow_recall_shares,
    ]
    .iter()
    .any(|x| !x.is_finite() || *x < 0.0)
        || (!terminal && !cb_quote_on_tick(node.cb_dirty_price))
        || (node.limit_up_locked && node.limit_down_locked)
    {
        return Err(invalid(
            "invalid policy quote, tick, distribution, locate or execution limits",
        ));
    }
    Ok(())
}

fn validate_policy(
    initial: &CbHedgeInventoryState,
    config: &T0T1PolicyConfig,
) -> Result<HedgeLaw, CbPricingError> {
    let law = hedge_law(initial, &config.grid, true)?;
    if config.cb_trade_sizes.len() > 101 {
        return Err(CbPricingError::ResourceLimit(
            "CB action grid exceeds 101 orders".into(),
        ));
    }
    if !config.cb_trade_sizes.contains(&0.0)
        || config.cb_trade_sizes.iter().any(|x| !x.is_finite())
        || config.cb_trade_sizes.windows(2).any(|w| w[0] >= w[1])
        || config.node_inputs.len() != law.steps + 1
    {
        return Err(invalid(
            "invalid CB action grid or triangular observation horizon",
        ));
    }
    for (step, row) in config.node_inputs.iter().enumerate() {
        if row.len() != step + 1 {
            return Err(invalid("policy node inputs must have triangular shape"));
        }
        for (i, node) in row.iter().enumerate() {
            validate_policy_node(node, step == law.steps)?;
            let spot = policy_spot(&config.grid, law, step, 2 * i as i32 - step as i32);
            if !spot.is_finite() || spot <= 0.0 {
                return Err(CbPricingError::NonFiniteResult);
            }
            if step == law.steps
                && !policy_close(node.cb_dirty_price, policy_payoff(&config.grid, spot))
            {
                return Err(invalid(
                    "terminal CB quote must equal the specified terminal payoff",
                ));
            }
            if law.jump == 0.0 && *node != row[0] {
                return Err(invalid(
                    "deterministic node inputs must agree across each row",
                ));
            }
        }
    }
    Ok(law)
}

fn policy_node(
    config: &T0T1PolicyConfig,
    law: HedgeLaw,
    step: usize,
    spot_node: i32,
) -> T0T1NodeInput {
    config.node_inputs[step][if law.jump == 0.0 {
        0
    } else {
        ((spot_node + step as i32) / 2) as usize
    }]
}

// Distributions precede orders. Recall obligations are carried independently of
// the total locate ceiling; a fresh quote cannot discharge a failed recall.
fn prepare_policy_node(
    mut state: CbHedgeInventoryState,
    node: T0T1NodeInput,
    spot: f64,
    execution: &CbHedgeExecutionConfig,
    pending_recall: f64,
) -> Result<(CbHedgeInventoryState, f64, f64), CbPricingError> {
    state.cash += (state.sellable_shares + state.locked_today_shares - state.short_borrowed_shares)
        * node.stock_dividend_per_share
        + state.cb_units * node.cb_coupon_per_unit;
    let old_short = state.short_borrowed_shares;
    state.locate_capacity_shares =
        (node.locate_capacity_shares - node.borrow_recall_shares).max(0.0);
    let mut recall = (pending_recall + node.borrow_recall_shares)
        .min(old_short)
        .max((old_short - state.locate_capacity_shares).max(0.0));
    cover_recall(
        &mut state,
        &mut recall,
        spot,
        (node.limit_up_locked, node.limit_down_locked),
        execution,
    );
    state.validate()?;
    Ok((state, old_short - state.short_borrowed_shares, recall))
}

// First half retains constrained financing; second half additionally unlocks stock.
fn policy_execution_world(world: T0T1PolicyWorld, index: usize, count: usize) -> T0T1PolicyWorld {
    if world == T0T1PolicyWorld::T1Relaxed && index < count / 2 {
        T0T1PolicyWorld::NoProxy
    } else {
        world
    }
}

fn execute_policy_action(
    state: CbHedgeInventoryState,
    action: T0T1HedgeAction,
    spot: f64,
    node: T0T1NodeInput,
    execution: &CbHedgeExecutionConfig,
    world: T0T1PolicyWorld,
    pending_recall: f64,
) -> Result<Option<(CbHedgeInventoryState, f64)>, CbPricingError> {
    if (world != T0T1PolicyWorld::WithProxy && action.cb_units != 0.0)
        || action.cb_units < -state.cb_units
    {
        return Ok(None);
    }
    let mut after = state;
    let mut remaining_recall = pending_recall;
    if world == T0T1PolicyWorld::T1Relaxed {
        after.next_session();
        cover_recall(
            &mut after,
            &mut remaining_recall,
            spot,
            (node.limit_up_locked, node.limit_down_locked),
            execution,
        );
    }
    let before_trade_short = after.short_borrowed_shares;
    let fill = stock_trade_with_constraints(
        &mut after,
        action.stock_shares,
        spot,
        (node.limit_up_locked, node.limit_down_locked),
        execution,
        world == T0T1PolicyWorld::T1Relaxed,
        false,
    );
    if fill.blocked || fill.filled != action.stock_shares {
        return Ok(None);
    }
    if cb_trade(&mut after, action.cb_units, node.cb_dirty_price, execution) != action.cb_units {
        return Ok(None);
    }
    if remaining_recall > 0.0 && after.short_borrowed_shares > before_trade_short {
        return Ok(None);
    }
    remaining_recall =
        (remaining_recall - (before_trade_short - after.short_borrowed_shares).max(0.0)).max(0.0);
    after.validate()?;
    Ok(Some((after, remaining_recall)))
}

fn advance_policy_state(
    mut state: CbHedgeInventoryState,
    spot: f64,
    step: usize,
    config: &CbConstrainedHedgeGridConfig,
    law: HedgeLaw,
) -> Result<CbHedgeInventoryState, CbPricingError> {
    state.cash = state.cash * (config.execution.annual_cash_rate * law.dt).exp()
        - state.short_borrowed_shares * spot * config.execution.annual_borrow_rate * law.dt;
    if (step + 1).is_multiple_of(config.periods_per_session) {
        state.next_session();
    }
    state.validate()?;
    Ok(state)
}

struct PolicyDp<'a> {
    config: &'a T0T1PolicyConfig,
    actions: &'a [T0T1HedgeAction],
    world: T0T1PolicyWorld,
    law: HedgeLaw,
    policy: BTreeMap<T0T1PolicyStateKey, T0T1PolicyDecision>,
    recall_obligations: BTreeMap<T0T1PolicyStateKey, f64>,
    visited: usize,
    infeasible: usize,
}

impl PolicyDp<'_> {
    fn value(
        &mut self,
        step: usize,
        spot_node: i32,
        state: CbHedgeInventoryState,
        pending_recall: f64,
    ) -> Result<f64, CbPricingError> {
        let key = T0T1PolicyStateKey::new(step, spot_node, &state)?;
        if self
            .recall_obligations
            .insert(key, pending_recall)
            .is_some_and(|old| old != pending_recall)
        {
            return Err(CbPricingError::UnsupportedClause(
                "legacy exported policy key aliases distinct pending-recall states".into(),
            ));
        }
        if let Some(decision) = self.policy.get(&key) {
            return Ok(decision.expected_squared_error);
        }
        self.visited += 1;
        if self.visited > self.config.grid.max_states
            || self.visited.saturating_mul(self.actions.len()) > 20_000_000
        {
            return Err(CbPricingError::ResourceLimit(
                "policy exceeds state/action-value budget".into(),
            ));
        }
        let spot = policy_spot(&self.config.grid, self.law, step, spot_node);
        let node = policy_node(self.config, self.law, step, spot_node);
        let (state, _, pending_recall) = prepare_policy_node(
            state,
            node,
            spot,
            &self.config.grid.execution,
            pending_recall,
        )?;
        let mut decision = T0T1PolicyDecision {
            action_index: 0,
            expected_squared_error: f64::INFINITY,
            action_values: vec![None; self.actions.len()],
        };
        if step == self.law.steps {
            let target = self.config.grid.target_cash
                + self.config.grid.target_cb_units * policy_payoff(&self.config.grid, spot);
            decision.expected_squared_error =
                (state.wealth(spot, node.cb_dirty_price) - target).powi(2);
            decision.action_values[0] = Some(decision.expected_squared_error);
        } else {
            for (i, &action) in self.actions.iter().enumerate() {
                let Some((after, remaining_recall)) = execute_policy_action(
                    state,
                    action,
                    spot,
                    node,
                    &self.config.grid.execution,
                    policy_execution_world(self.world, i, self.actions.len()),
                    pending_recall,
                )?
                else {
                    self.infeasible += 1;
                    continue;
                };
                let after = advance_policy_state(after, spot, step, &self.config.grid, self.law)?;
                let value = if self.law.jump == 0.0 {
                    self.value(step + 1, spot_node, after, remaining_recall)?
                } else {
                    let mut total = 0.0;
                    for (movement, p) in [(-1, 1.0 - self.law.p_up), (1, self.law.p_up)] {
                        if p > 0.0 {
                            total += p * self.value(
                                step + 1,
                                spot_node + movement,
                                after,
                                remaining_recall,
                            )?;
                        }
                    }
                    total
                };
                finite(&[value])?;
                decision.action_values[i] = Some(value);
                if value < decision.expected_squared_error {
                    decision.action_index = i;
                    decision.expected_squared_error = value;
                }
            }
        }
        finite(&[decision.expected_squared_error])?;
        let value = decision.expected_squared_error;
        self.policy.insert(key, decision);
        Ok(value)
    }
}

/// Three matched finite-state Bellman solves. A removes only T+1 locks, B keeps
/// T+1 without CB trades, C also admits T+0 CB trades. The legacy solver's
/// both-constraints-relaxed comparison is intentionally a different API.
pub fn solve_cb_t0_t1_constrained_hedge_with_policy(
    initial: &CbHedgeInventoryState,
    config: &T0T1PolicyConfig,
) -> Result<T0T1SolvedPolicy, CbPricingError> {
    let law = validate_policy(initial, config)?;
    let actions = policy_actions(config);
    let mut maps = Vec::with_capacity(3);
    let mut values = [0.0; 3];
    let mut state_counts = [0; 3];
    let mut infeasible_action_counts = [0; 3];
    for (i, world) in POLICY_WORLDS.into_iter().enumerate() {
        let mut dp = PolicyDp {
            config,
            actions: &actions,
            world,
            law,
            policy: BTreeMap::new(),
            recall_obligations: BTreeMap::new(),
            visited: 0,
            infeasible: 0,
        };
        values[i] = dp.value(
            0,
            0,
            *initial,
            (initial.short_borrowed_shares - initial.locate_capacity_shares).max(0.0),
        )?;
        state_counts[i] = dp.visited;
        infeasible_action_counts[i] = dp.infeasible;
        maps.push(dp.policy);
    }
    let policy = maps.pop().unwrap();
    let no_proxy_policy = maps.pop().unwrap();
    let t1_relaxed_policy = maps.pop().unwrap();
    Ok(T0T1SolvedPolicy {
        initial: *initial,
        config: config.clone(),
        actions,
        policy,
        t1_relaxed_policy,
        no_proxy_policy,
        constrained_expected_squared_error: values[2],
        t1_relaxed_expected_squared_error: values[0],
        no_proxy_expected_squared_error: values[1],
        state_counts,
        infeasible_action_counts,
    })
}

fn policy_actions(config: &T0T1PolicyConfig) -> Vec<T0T1HedgeAction> {
    let mut actions = vec![T0T1HedgeAction::default()];
    for &stock_shares in &config.grid.stock_trade_sizes {
        for &cb_units in &config.cb_trade_sizes {
            if stock_shares != 0.0 || cb_units != 0.0 {
                actions.push(T0T1HedgeAction {
                    stock_shares,
                    cb_units,
                });
            }
        }
    }
    actions.extend(actions.clone());
    actions
}

fn check_policy_decision(
    decision: &T0T1PolicyDecision,
    actions: usize,
) -> Result<(), CbPricingError> {
    if decision.action_values.len() != actions
        || decision.action_index >= actions
        || !decision.expected_squared_error.is_finite()
        || decision.expected_squared_error < 0.0
        || decision.action_values.iter().enumerate().any(|(i, value)| {
            value.is_some_and(|v| {
                !v.is_finite()
                    || v < decision.expected_squared_error
                    || (v == decision.expected_squared_error && i < decision.action_index)
            })
        })
        || decision.action_values[decision.action_index] != Some(decision.expected_squared_error)
    {
        return Err(invalid("invalid stored policy decision/action values"));
    }
    Ok(())
}

fn unsupported_policy_domain() -> CbPricingError {
    CbPricingError::UnsupportedClause(
        "policy continuation has no compatible spot/inventory/cash/constraint stencil".into(),
    )
}

fn same_policy_constraints(a: T0T1NodeInput, b: T0T1NodeInput) -> bool {
    a.stock_dividend_per_share == b.stock_dividend_per_share
        && a.cb_coupon_per_unit == b.cb_coupon_per_unit
        && a.locate_capacity_shares == b.locate_capacity_shares
        && a.borrow_recall_shares == b.borrow_recall_shares
        && a.limit_up_locked == b.limit_up_locked
        && a.limit_down_locked == b.limit_down_locked
}

#[allow(clippy::too_many_arguments)]
fn replay_decision(
    solved: &T0T1SolvedPolicy,
    map: &BTreeMap<T0T1PolicyStateKey, T0T1PolicyDecision>,
    before: CbHedgeInventoryState,
    prepared: CbHedgeInventoryState,
    bar: &CbHedgeSessionBar,
    law: HedgeLaw,
    world: T0T1PolicyWorld,
    exact_nodes: &[i32],
) -> Result<(usize, bool), CbPricingError> {
    if let Some((&node, rest)) = exact_nodes.split_first() {
        let decision = |node| {
            let key = T0T1PolicyStateKey::new(bar.step, node, &before)?;
            let value = map.get(&key).ok_or_else(|| {
                invalid("observation or full inventory state is absent from the exact policy")
            })?;
            check_policy_decision(value, solved.actions.len())?;
            Ok::<_, CbPricingError>(value.action_index)
        };
        let index = decision(node)?;
        for &other in rest {
            if decision(other)? != index {
                return Err(CbPricingError::UnsupportedClause(
                    "indistinguishable policy observations require different actions".into(),
                ));
            }
        }
        return Ok((index, false));
    }
    let bits = T0T1PolicyStateKey::new(bar.step, 0, &before)?.inventory_bits;
    let mut lower = None;
    let mut upper = None;
    // Scan only the current time row; the map is also the complete exported cache.
    let start = T0T1PolicyStateKey {
        step: bar.step,
        spot_node: i32::MIN,
        inventory_bits: [0; 8],
    };
    let end = T0T1PolicyStateKey {
        step: bar.step,
        spot_node: i32::MAX,
        inventory_bits: [u64::MAX; 8],
    };
    for (key, value) in map.range(start..=end) {
        if key.inventory_bits != bits {
            continue;
        }
        if (law.jump == 0.0 && key.spot_node != 0)
            || (law.jump != 0.0
                && (key.spot_node < -(bar.step as i32)
                    || key.spot_node > bar.step as i32
                    || (key.spot_node + bar.step as i32) % 2 != 0))
        {
            return Err(invalid("invalid stored policy spot node"));
        }
        check_policy_decision(value, solved.actions.len())?;
        let node = policy_node(&solved.config, law, bar.step, key.spot_node);
        let spot = policy_spot(&solved.config.grid, law, bar.step, key.spot_node);
        if policy_close(spot, bar.stock_price) && node == bar.node {
            return Ok((value.action_index, false));
        }
        if !same_policy_constraints(node, bar.node) {
            continue;
        }
        if spot < bar.stock_price && lower.is_none_or(|(s, _, _)| spot > s) {
            lower = Some((spot, node, value));
        }
        if spot > bar.stock_price && upper.is_none_or(|(s, _, _)| spot < s) {
            upper = Some((spot, node, value));
        }
    }
    let (lo, hi) = lower.zip(upper).ok_or_else(unsupported_policy_domain)?;
    let w = (bar.stock_price - lo.0) / (hi.0 - lo.0);
    if !policy_close(
        bar.node.cb_dirty_price,
        lo.1.cb_dirty_price * (1.0 - w) + hi.1.cb_dirty_price * w,
    ) {
        return Err(unsupported_policy_domain());
    }
    let mut best = (0, f64::INFINITY);
    for (i, &action) in solved.actions.iter().enumerate() {
        if execute_policy_action(
            prepared,
            action,
            bar.stock_price,
            bar.node,
            &solved.config.grid.execution,
            policy_execution_world(world, i, solved.actions.len()),
            0.0,
        )?
        .is_none()
        {
            continue;
        }
        let (a, b) =
            lo.2.action_values
                .get(i)
                .copied()
                .flatten()
                .zip(hi.2.action_values.get(i).copied().flatten())
                .ok_or_else(unsupported_policy_domain)?;
        let value = a * (1.0 - w) + b * w;
        finite(&[value])?;
        if value < best.1 {
            best = (i, value);
        }
    }
    if !best.1.is_finite() {
        return Err(unsupported_policy_domain());
    }
    Ok((best.0, true))
}

/// Observations, distributions and recalls are contemporaneous. Terminal marks
/// are post-distribution, with no terminal discretionary trade. Component P&L
/// uses A's prior-observation Greeks; B/C enter only through matched wealth gaps.
pub fn replay_cb_t0_t1_optimal_policy(
    solved: &T0T1SolvedPolicy,
    tape: &[CbHedgeSessionBar],
    mode: T0T1ReplayMode,
) -> Result<T0T1OptimalReplayReport, CbPricingError> {
    let law = validate_policy(&solved.initial, &solved.config)?;
    if mode == T0T1ReplayMode::InterpolatedContinuation
        && (solved.initial.short_borrowed_shares > solved.initial.locate_capacity_shares
            || solved
                .config
                .node_inputs
                .iter()
                .flatten()
                .any(|n| n.borrow_recall_shares > 0.0))
    {
        return Err(CbPricingError::UnsupportedClause(
            "pending recalls require exact policy replay".into(),
        ));
    }
    if tape.len() != law.steps + 1 || solved.actions != policy_actions(&solved.config) {
        return Err(invalid(
            "policy replay requires a complete horizon and the solved action grid",
        ));
    }
    let mut exact_nodes: Vec<Vec<i32>> = Vec::new();
    for (step, bar) in tape.iter().enumerate() {
        validate_policy_node(&bar.node, step == law.steps)?;
        if bar.step != step
            || bar.session_index != step / solved.config.grid.periods_per_session
            || !bar.stock_price.is_finite()
            || bar.stock_price <= 0.0
        {
            return Err(invalid(
                "unsorted policy observations or mismatched exchange sessions",
            ));
        }
        if step == law.steps
            && !policy_close(
                bar.node.cb_dirty_price,
                policy_payoff(&solved.config.grid, bar.stock_price),
            )
        {
            return Err(invalid("replay terminal mark differs from payoff"));
        }
        if mode == T0T1ReplayMode::OnGridExact {
            // Distinct reachable children can round to the same observation.
            // Retain every tie without looking ahead to the next bar.
            let parents = exact_nodes.last().map_or(&[0][..], Vec::as_slice);
            let moves = if step == 0 || law.jump == 0.0 {
                [(0, 1.0), (0, 0.0)]
            } else {
                [(-1, 1.0 - law.p_up), (1, law.p_up)]
            };
            let mut nearest = f64::INFINITY;
            let mut nodes = Vec::new();
            for parent in parents {
                for (movement, probability) in moves {
                    let node = parent + movement;
                    if probability == 0.0 || nodes.last() == Some(&node) {
                        continue;
                    }
                    let spot = policy_spot(&solved.config.grid, law, step, node);
                    let distance = (bar.stock_price - spot).abs();
                    if distance > nearest
                        || !policy_close(bar.stock_price, spot)
                        || bar.node != policy_node(&solved.config, law, step, node)
                    {
                        continue;
                    }
                    if distance < nearest {
                        nodes.clear();
                        nearest = distance;
                    }
                    nodes.push(node);
                }
            }
            if nodes.is_empty() {
                return Err(invalid(
                    "tape is not a reachable path of the solved observation law",
                ));
            }
            exact_nodes.push(nodes);
        } else {
            let low = policy_spot(&solved.config.grid, law, step, -(step as i32));
            let high = policy_spot(&solved.config.grid, law, step, step as i32);
            if (bar.stock_price < low && !policy_close(bar.stock_price, low))
                || (bar.stock_price > high && !policy_close(bar.stock_price, high))
            {
                return Err(unsupported_policy_domain());
            }
        }
    }
    let initial_wealth = solved
        .initial
        .wealth(tape[0].stock_price, tape[0].node.cb_dirty_price);
    let maps = [
        &solved.t1_relaxed_policy,
        &solved.no_proxy_policy,
        &solved.policy,
    ];
    let mut states = [solved.initial; 3];
    let mut recalls = [(solved.initial.short_borrowed_shares
        - solved.initial.locate_capacity_shares)
        .max(0.0); 3];
    let mut executions = Vec::with_capacity(tape.len() * 3);
    let mut delta = 0.0;
    let mut gamma = 0.0;
    let mut carry = 0.0;
    let mut residual = 0.0;
    let mut interpolation_count = 0;
    for (step, bar) in tape.iter().enumerate() {
        if step > 0 {
            let prior = &tape[step - 1];
            let ds = bar.stock_price - prior.stock_price;
            delta += (states[0].net_shares() + states[0].cb_units * prior.node.cb_delta) * ds;
            let g = 0.5 * states[0].cb_units * prior.node.cb_gamma * ds * ds;
            gamma += g;
            residual += states[0].cb_units
                * (bar.node.cb_dirty_price - prior.node.cb_dirty_price - prior.node.cb_delta * ds)
                - g;
            let cash = states[0].cash;
            for state in &mut states {
                *state = advance_policy_state(
                    *state,
                    prior.stock_price,
                    step - 1,
                    &solved.config.grid,
                    law,
                )?;
            }
            carry += states[0].cash - cash;
        }
        for (i, world) in POLICY_WORLDS.into_iter().enumerate() {
            let before = states[i];
            let (prepared, covered, blocked) = prepare_policy_node(
                before,
                bar.node,
                bar.stock_price,
                &solved.config.grid.execution,
                recalls[i],
            )?;
            let (index, interpolated) =
                if step == law.steps && mode == T0T1ReplayMode::InterpolatedContinuation {
                    (0, false) // Terminal payoff is known analytically, not fitted.
                } else {
                    replay_decision(
                        solved,
                        maps[i],
                        before,
                        prepared,
                        bar,
                        law,
                        world,
                        exact_nodes.get(step).map_or(&[], Vec::as_slice),
                    )?
                };
            interpolation_count += usize::from(interpolated);
            let action = *solved
                .actions
                .get(index)
                .ok_or_else(|| invalid("policy action index is out of range"))?;
            if step == law.steps && index != 0 {
                return Err(invalid("terminal policy must not trade"));
            }
            let (after, remaining_recall) = execute_policy_action(
                prepared,
                action,
                bar.stock_price,
                bar.node,
                &solved.config.grid.execution,
                policy_execution_world(world, index, solved.actions.len()),
                blocked,
            )?
            .ok_or_else(|| invalid("stored policy action is infeasible"))?;
            states[i] = after;
            recalls[i] = remaining_recall;
            if i == 0 {
                carry += states[i].wealth(bar.stock_price, bar.node.cb_dirty_price)
                    - before.wealth(bar.stock_price, bar.node.cb_dirty_price);
            }
            executions.push(T0T1ReplayExecution {
                step,
                session_index: bar.session_index,
                world,
                action,
                recall_covered_shares: covered + blocked - remaining_recall,
                blocked_recall_shares: remaining_recall,
                blocked_fill_count: usize::from(remaining_recall > 0.0),
            });
        }
    }
    let last = &tape[law.steps];
    let wealth = states.map(|s| s.wealth(last.stock_price, last.node.cb_dirty_price));
    let target = solved.config.grid.target_cash
        + solved.config.grid.target_cb_units * policy_payoff(&solved.config.grid, last.stock_price);
    let errors = wealth.map(|w| (w - target).powi(2));
    finite(&wealth)?;
    finite(&errors)?;
    finite(&[initial_wealth, delta, gamma, carry, residual])?;
    finite(&[
        wealth[0] - wealth[1],
        wealth[2] - wealth[1],
        wealth[2] - initial_wealth,
    ])?;
    Ok(T0T1OptimalReplayReport {
        final_inventories: states,
        final_wealth: wealth,
        realized_squared_errors: errors,
        executions,
        delta_hedge_pnl: delta,
        gamma_scalping_pnl: gamma,
        carry_and_fees_pnl: carry,
        model_revaluation_residual_pnl: residual,
        t1_lockup_cost: wealth[0] - wealth[1],
        t0_proxy_alpha: wealth[2] - wealth[1],
        net_pnl: wealth[2] - initial_wealth,
        interpolation_count,
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct ForcedRedemptionTailConfig {
    pub as_of: Date,
    pub last_trading_session: Date,
    pub last_conversion_session: Date,
    /// Listing of shares elected on as_of, not those elected at the cutoff.
    pub share_listing_session: Date,
    pub redemption_payment_session: Date,
    pub cb_units: f64,
    pub cb_dirty_bid: f64,
    pub stock_bid: f64,
    pub sellable_shares: f64,
    pub borrowed_shares: f64,
    pub locate_capacity_shares: f64,
    /// Conditional on delivery, before the notice supply-impact haircut.
    pub expected_unwind_stock_price: f64,
    pub stressed_unwind_stock_price: f64,
    /// Stress recall of newly located hedge shares before delivery. Existing
    /// borrow is an unchanged baseline liability, but consumes locate capacity.
    pub borrow_recall_shares: f64,
    /// No current sell depth; stress also leaves delivered shares unsold/marked.
    pub stock_limit_down_locked: bool,
    pub execution: CbHedgeExecutionConfig,
    pub notice: crate::RedemptionNoticeWindowConfig,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ForcedRedemptionTailAction {
    SellCbBeforeTradingStop,
    ConvertAndHedgeWithExistingOrLocate,
    ConvertUnhedgedNextDayUnwind,
    HoldInNoticeWindow,
    AcceptForcedRedemptionCash,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ForcedRedemptionTailActionValue {
    pub action: ForcedRedemptionTailAction,
    pub feasible: bool,
    pub reason: Option<String>,
    pub expected_net_pv: Option<f64>,
    pub stressed_pnl: Option<f64>,
    pub actually_hedged_shares: f64,
    pub residual_unhedged_shares: f64,
    pub stressed_unhedged_shares: f64,
    pub stressed_unwind_blocked: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ForcedRedemptionTailReport {
    pub integer_share_entitlement: u64,
    pub residual_cash_entitlement: f64,
    pub residual_cash_payment_date: Date,
    pub actions: Vec<ForcedRedemptionTailActionValue>,
    pub best_feasible_action: Option<ForcedRedemptionTailAction>,
    pub notice: crate::RedemptionNoticeWindowReport,
}

fn tail_sessions(
    contract: &ResolvedConvertibleBond,
    left: Date,
    right: Date,
) -> Result<usize, CbPricingError> {
    let mut date = left;
    let mut count = 0;
    while date < right {
        if count == 512 {
            return Err(CbPricingError::ResourceLimit(
                "tail session horizon exceeds 512".into(),
            ));
        }
        date = contract.calendar.advance_business_days(date, 1)?;
        count += 1;
    }
    if date != right {
        return Err(invalid("tail endpoint is not an exchange session"));
    }
    Ok(count)
}

fn tail_no_conversion_contract(contract: &ResolvedConvertibleBond) -> ResolvedConvertibleBond {
    let mut cash = contract.clone();
    cash.spec
        .spec
        .conversion
        .suspension_windows
        .push(crate::ConversionSuspension {
            start_date: cash.spec.spec.conversion.window_start,
            end_date: cash.spec.spec.conversion.window_end,
        });
    cash
}

fn tail_cash_contract(
    contract: &ResolvedConvertibleBond,
) -> Result<ResolvedConvertibleBond, CbPricingError> {
    let mut cash = tail_no_conversion_contract(contract);
    cash.spec.spec.holder_puts.clear();
    cash.event_book = crate::ResolvedEventBook::new(
        cash.event_book
            .events
            .into_iter()
            .filter(|e| !matches!(e.kind, EventKind::HolderPut { .. }))
            .collect(),
        cash.event_book.conflict_policy,
    )?;
    Ok(cash)
}

/// Cash-financed-lot PV, relative to leaving the existing stock/borrow book
/// unchanged. Realized cash accrues at the execution cash rate to the later of
/// listing/payment, then discounts on the market curve. Holding uses the same
/// stock/default law with cash discounted at that account rate, and continuous
/// entitlements (not a promise of executable liquidity). The attached notice
/// report retains ordinary market discounting.
/// Conversion alternatives use integer whole-lot shares; stock substitution
/// consumes delivered shares to restore existing inventory, never free stock.
/// Stress is a scenario P&L, not an arbitrage guarantee. A limit-down remainder
/// is marked, not falsely reported as a completed sale.
pub fn evaluate_cb_forced_redemption_tail_unwind(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &ForcedRedemptionTailConfig,
) -> Result<ForcedRedemptionTailReport, CbPricingError> {
    config.execution.validate()?;
    market.validate()?;
    if config.as_of != contract.valuation_date
        || config.as_of != market.valuation_date
        || config.last_trading_session < contract.spec.spec.listing_date
        || config.last_trading_session > config.last_conversion_session
        || config.last_conversion_session > config.redemption_payment_session
        || config.as_of > config.redemption_payment_session
        || config.share_listing_session <= config.as_of
        || config.borrowed_shares > config.locate_capacity_shares
        || !config.cb_units.is_finite()
        || config.cb_units <= 0.0
        || !cb_quote_on_tick(config.cb_dirty_bid)
        || !config.stock_bid.is_finite()
        || config.stock_bid <= 0.0
        || [
            config.sellable_shares,
            config.borrowed_shares,
            config.locate_capacity_shares,
            config.expected_unwind_stock_price,
            config.stressed_unwind_stock_price,
            config.borrow_recall_shares,
        ]
        .iter()
        .any(|x| !x.is_finite() || *x < 0.0)
    {
        return Err(invalid("invalid tail dates, lot, quotes or inventories"));
    }
    for date in [
        config.as_of,
        config.last_trading_session,
        config.last_conversion_session,
        config.share_listing_session,
        config.redemption_payment_session,
    ] {
        if !contract.calendar.is_business_day(date)? {
            return Err(invalid("tail dates must be resolved exchange sessions"));
        }
    }
    let election_end = config.last_conversion_session.max(config.as_of);
    let listing_lag = tail_sessions(contract, config.as_of, config.share_listing_session)?;
    if config.notice.notice_trade_sessions
        != tail_sessions(
            contract,
            config.as_of,
            config.last_trading_session.max(config.as_of),
        )?
        || config.notice.notice_conversion_sessions
            != tail_sessions(contract, config.as_of, election_end)?
        || config.notice.payment_settlement_sessions
            != tail_sessions(contract, election_end, config.redemption_payment_session)?
        || config.notice.t1_delivery_lag_sessions != listing_lag
        || listing_lag
            < contract
                .spec
                .spec
                .conversion
                .settlement_lag_days
                .max(contract.spec.spec.conversion_settlement.settlement_lag_days)
                as usize
    {
        return Err(invalid(
            "notice/listing dates disagree with supplied sessions or legal settlement lag",
        ));
    }
    let minimum = contract
        .spec
        .spec
        .conversion
        .minimum_units
        .max(contract.spec.spec.conversion_settlement.minimum_units);
    let may_convert = config.cb_units >= minimum
        && config.as_of <= config.last_conversion_session
        && contract.conversion_is_available(config.as_of);
    // Check the original support boundary before constructing any counterfactual.
    let original_notice =
        crate::evaluate_cb_redemption_notice_window(contract, market, &config.notice)?;
    let cash_contract = tail_cash_contract(contract)?;
    let no_conversion = tail_no_conversion_contract(contract);
    let held_contract = if config.cb_units < minimum {
        &no_conversion
    } else {
        contract
    };
    let cash_notice =
        crate::evaluate_cb_redemption_notice_window(&cash_contract, market, &config.notice)?;
    let funded_notice = |contract: &ResolvedConvertibleBond, market: &ConvertibleMarketSnapshot| {
        crate::structural::notice_window_with_cash_rate(
            contract,
            market,
            &config.notice,
            Some(config.execution.annual_cash_rate),
        )
    };
    let funded_hold = funded_notice(held_contract, market)?;
    let funded_cash = funded_notice(&cash_contract, market)?;
    let notice = if config.as_of > config.last_conversion_session {
        cash_notice
    } else if config.cb_units < minimum {
        crate::evaluate_cb_redemption_notice_window(held_contract, market, &config.notice)?
    } else {
        original_notice
    };
    let strike = contract.events_on(config.as_of).iter().fold(
        contract.state.conversion_price,
        |k, e| match e.kind {
            EventKind::Reset {
                price,
                trigger: None,
                ..
            } => k.min(price),
            _ => k,
        },
    );
    let principal = contract.state.outstanding_principal;
    let ratio = contract.state.conversion_ratio * (contract.state.conversion_price / strike);
    if !policy_close(ratio, principal / strike) {
        return Err(CbPricingError::UnsupportedClause("tail residual-principal cash formula requires the current principal/strike conversion ratio".into()));
    }
    let total_principal = config.cb_units * principal;
    let (whole, residual) =
        crate::state::whole_share_entitlement(config.cb_units, principal, strike)
            .ok_or_else(|| invalid("conversion amounts exceed exact decimal settlement domain"))?;
    if whole >= 1_u64 << 53 {
        return Err(CbPricingError::ResourceLimit(
            "integer share entitlement exceeds exact f64 range".into(),
        ));
    }
    let shares = whole as f64;
    finite(&[total_principal, residual])?;
    if residual > 0.0
        && !(contract.spec.spec.conversion.fractional_cash_in_lieu
            && contract
                .spec
                .spec
                .conversion_settlement
                .fractional_cash_in_lieu)
    {
        return Err(CbPricingError::UnsupportedClause(
            "fractional conversion without residual-principal cash settlement is not supported"
                .into(),
        ));
    }
    let t_listing = (config.share_listing_session - config.as_of) as f64 / 365.0;
    let t_payment = (config.redemption_payment_session - config.as_of) as f64 / 365.0;
    let horizon = t_listing.max(t_payment);
    let discount = market.discount_factor(horizon);
    let cash_pv = |cash: f64, t: f64| {
        cash * (config.execution.annual_cash_rate * (horizon - t)).exp() * discount
    };
    let initial_cost = cash_pv(config.cb_units * config.cb_dirty_bid, 0.0);
    let recovery = market
        .credit_recovery
        .unwrap_or(contract.spec.spec.default_terms.recovery_rate);
    let survival = |t: f64| market.survival_probability(t) / market.survival_probability(0.0);
    let delivery_survival = survival(t_listing);
    let residual_factor = survival(t_payment) + recovery * (1.0 - survival(t_payment));
    finite(&[discount, initial_cost, delivery_survival, residual_factor])?;
    if discount <= 0.0
        || !(0.0..=1.0).contains(&delivery_survival)
        || !(0.0..=1.0).contains(&residual_factor)
    {
        return Err(invalid("invalid tail discount/survival law"));
    }
    let accrued = contract.conversion_accrual(config.as_of) * config.cb_units;
    let today_coupon: f64 = contract
        .events_on(config.as_of)
        .iter()
        .filter(|e| matches!(e.kind, EventKind::Coupon))
        .map(|e| e.cash_amount * config.cb_units)
        .sum();
    let sell_fee = (config.execution.stock_commission_bps
        + config.execution.stock_stamp_duty_sell_bps)
        / 10_000.0;
    let buy_fee = config.execution.stock_commission_bps / 10_000.0;
    let capacity =
        config.sellable_shares + (config.locate_capacity_shares - config.borrowed_shares).max(0.0);
    finite(&[capacity, accrued, today_coupon])?;
    let hedge = shares.min(capacity);
    let convert_value = |hedged: f64, stress: bool| -> Result<(f64, f64), CbPricingError> {
        let borrowed = (hedged - config.sellable_shares).max(0.0);
        let recalled = if stress {
            config.borrow_recall_shares.min(borrowed)
        } else {
            0.0
        };
        let remaining_hedge = hedged - recalled;
        let unwind = if stress {
            config.stressed_unwind_stock_price
        } else {
            config.expected_unwind_stock_price
        };
        let locked = stress && config.stock_limit_down_locked;
        let mut book = CbHedgeInventoryState {
            sellable_shares: config.sellable_shares,
            short_borrowed_shares: config.borrowed_shares,
            locate_capacity_shares: config.locate_capacity_shares,
            ..Default::default()
        };
        let fill = stock_trade(
            &mut book,
            -hedged,
            config.stock_bid,
            (false, config.stock_limit_down_locked),
            &config.execution,
            false,
        );
        if fill.blocked || fill.filled != -hedged {
            return Err(invalid("tail hedge exceeds executable inventory/locate"));
        }
        // A stress purchase offsets new shorts but cannot return that vintage
        // today. Gross borrowing continues to accrue fees until lawful return.
        stock_trade(
            &mut book,
            recalled,
            config.stock_bid,
            (false, false),
            &config.execution,
            false,
        );
        let survivor = (shares - remaining_hedge)
            * unwind
            * (1.0 - config.notice.conversion_supply_impact_bps / 10_000.0)
            * if locked { 1.0 } else { 1.0 - sell_fee };
        // Pending share default follows the notice receivable convention. Any
        // hedged stock still has to be replaced, including substitution stock.
        let default_cash = recovery * shares * unwind - remaining_hedge * unwind * (1.0 + buy_fee);
        let delivery = delivery_survival * survivor + (1.0 - delivery_survival) * default_cash;
        let borrow_fee =
            borrowed * config.stock_bid * config.execution.annual_borrow_rate * t_listing;
        let pv = cash_pv(book.cash + accrued + today_coupon, 0.0)
            + cash_pv(delivery - borrow_fee, t_listing)
            + cash_pv(residual * residual_factor, t_payment)
            - initial_cost;
        finite(&[pv])?;
        Ok((pv, shares - remaining_hedge))
    };
    let mut stress_market = market.clone();
    // Zero spot is a supported liquidation scenario, but not a market snapshot.
    // At zero stock, suppress conversion but preserve any senior put rights.
    let stressed_notice = if config.stressed_unwind_stock_price == 0.0 {
        funded_notice(&no_conversion, market)?
    } else {
        stress_market.spot = config.stressed_unwind_stock_price;
        if let Some(surface) = &mut stress_market.equity_surface {
            surface.spot = stress_market.spot;
        }
        funded_notice(held_contract, &stress_market)?
    };
    let mut actions = Vec::with_capacity(5);
    for action in [
        ForcedRedemptionTailAction::SellCbBeforeTradingStop,
        ForcedRedemptionTailAction::ConvertAndHedgeWithExistingOrLocate,
        ForcedRedemptionTailAction::ConvertUnhedgedNextDayUnwind,
        ForcedRedemptionTailAction::HoldInNoticeWindow,
        ForcedRedemptionTailAction::AcceptForcedRedemptionCash,
    ] {
        let reason = match action {
            ForcedRedemptionTailAction::SellCbBeforeTradingStop
                if config.as_of > config.last_trading_session
                    || contract.spec.spec.transfer_restrictions.restricted =>
            {
                Some("CB trading has stopped or transfers are restricted")
            }
            ForcedRedemptionTailAction::ConvertAndHedgeWithExistingOrLocate
            | ForcedRedemptionTailAction::ConvertUnhedgedNextDayUnwind
                if !may_convert =>
            {
                Some("conversion cutoff, eligibility or minimum units prohibit this election")
            }
            ForcedRedemptionTailAction::ConvertAndHedgeWithExistingOrLocate
                if config.stock_limit_down_locked || hedge == 0.0 =>
            {
                Some("no executable stock sell depth or inventory/locate capacity")
            }
            ForcedRedemptionTailAction::HoldInNoticeWindow
                if config.as_of >= config.last_conversion_session =>
            {
                Some("no notice election sessions remain")
            }
            _ => None,
        };
        let mut row = ForcedRedemptionTailActionValue {
            action,
            feasible: reason.is_none(),
            reason: reason.map(str::to_owned),
            expected_net_pv: None,
            stressed_pnl: None,
            actually_hedged_shares: 0.0,
            residual_unhedged_shares: 0.0,
            stressed_unhedged_shares: 0.0,
            stressed_unwind_blocked: false,
        };
        if row.feasible {
            let (expected, stress) = match action {
                ForcedRedemptionTailAction::SellCbBeforeTradingStop => {
                    let mut book = CbHedgeInventoryState {
                        cb_units: config.cb_units,
                        ..Default::default()
                    };
                    cb_trade(
                        &mut book,
                        -config.cb_units,
                        config.cb_dirty_bid,
                        &config.execution,
                    );
                    let pv = cash_pv(book.cash, 0.0) - initial_cost;
                    (pv, pv)
                }
                ForcedRedemptionTailAction::ConvertAndHedgeWithExistingOrLocate
                | ForcedRedemptionTailAction::ConvertUnhedgedNextDayUnwind => {
                    let hedged = if action
                        == ForcedRedemptionTailAction::ConvertAndHedgeWithExistingOrLocate
                    {
                        hedge
                    } else {
                        0.0
                    };
                    let (expected, _) = convert_value(hedged, false)?;
                    let (stress, exposed) = convert_value(hedged, true)?;
                    row.actually_hedged_shares = hedged;
                    row.residual_unhedged_shares = shares - hedged;
                    row.stressed_unhedged_shares = exposed;
                    row.stressed_unwind_blocked = config.stock_limit_down_locked && exposed > 0.0;
                    (expected, stress)
                }
                ForcedRedemptionTailAction::HoldInNoticeWindow => (
                    cash_pv(config.cb_units * funded_hold.irrevocable_notice_price, 0.0)
                        - initial_cost,
                    cash_pv(
                        config.cb_units * stressed_notice.irrevocable_notice_price,
                        0.0,
                    ) - initial_cost,
                ),
                ForcedRedemptionTailAction::AcceptForcedRedemptionCash => {
                    let pv = cash_pv(config.cb_units * funded_cash.irrevocable_notice_price, 0.0)
                        - initial_cost;
                    (pv, pv)
                }
            };
            finite(&[expected, stress])?;
            row.expected_net_pv = Some(expected);
            row.stressed_pnl = Some(stress);
        }
        actions.push(row);
    }
    actions.sort_by(|a, b| match (a.expected_net_pv, b.expected_net_pv) {
        (Some(x), Some(y)) if x == y => a.action.cmp(&b.action),
        (Some(x), Some(y)) => y.total_cmp(&x),
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (None, None) => a.action.cmp(&b.action),
    });
    Ok(ForcedRedemptionTailReport {
        integer_share_entitlement: shares as u64,
        residual_cash_entitlement: residual,
        residual_cash_payment_date: config.redemption_payment_session,
        best_feasible_action: actions.iter().find(|a| a.feasible).map(|a| a.action),
        actions,
        notice,
    })
}
