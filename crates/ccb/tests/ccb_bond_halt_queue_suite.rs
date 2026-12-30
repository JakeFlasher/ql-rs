mod common;

use ccb::*;
use common::{
    dynamics_market as market, dynamics_resolve as resolve, dynamics_spec as spec,
    dynamics_valuation as valuation,
};
use ql_ad::{ArenaTape, Dual, Dual2, Real};

fn at(second: u32) -> W16ExchangeInstant {
    W16ExchangeInstant {
        date: valuation(),
        second,
    }
}
fn profile(venue: W16Venue) -> W16DatedVenueProfile {
    W16DatedVenueProfile {
        venue,
        from: Date::from_ymd(2022, 8, 1).unwrap(),
        through: Date::from_ymd(2025, 3, 27).unwrap(),
        cb_version: W16CbRuleVersion::Rules20220801,
        stock_band_bps: 1000,
        stock_tick: W16PriceTick {
            numerator: 1,
            denominator: 100,
        },
        stock_sell_lot: 100,
        cb_sell_lot: 10,
        stock_odd_lot_final_sale: true,
        cb_odd_lot_final_sale: true,
    }
}
fn state() -> W16K2State<f64> {
    W16K2State {
        at: at(53700),
        stock_fundamental: 10.3,
        bond_fundamental: 100.3,
        conversion_price: 10.0,
        initial_conversion_price: 10.0,
        accumulators: [0.0; 4],
        stock_reference_ticks: 1000,
        bond_reference_ticks: 100000,
        stock_last_ticks: 1000,
        bond_last_ticks: 100000,
        cb_best_bid_ticks: None,
        cb_best_ask_ticks: None,
        stock_regime: W15SessionRegime::Open,
        bond_state: W16CbTradingState::Open,
        stock_phase: W16TradingPhase::ClosingAuction,
        bond_phase: W16TradingPhase::ContinuousAfternoon,
        crossings: W16FirstCrossings::default(),
        legal_state: 0,
        liquidity_state: 0,
        inventory: W16Inventory {
            live_bond_units: 1,
            sellable_shares: 0,
            pending: vec![],
        },
        queue: None,
        cb_trailing_matches: vec![],
    }
}
fn coefficients() -> W16K2Coefficients<f64> {
    W16K2Coefficients {
        stock_log_drift: 0.0,
        bond_log_drift: 0.0,
        stock_volatility: 0.1,
        bond_volatility: 0.1,
        correlation: 0.3,
        jump_intensity: 0.0,
        rate: 0.02,
        live_hazard: 0.03,
        pending_hazard: 0.04,
        delivered_equity_hazard: 0.0,
        live_recovery: W16K2Value {
            dirty: 40.0,
            cash: 40.0,
        },
        pending_recovery: W16K2Value {
            dirty: 20.0,
            cash: 20.0,
        },
        liquidity_spread: 0.0,
        pending_borrow: 0.0,
        stock_volume_rate: 0.0,
    }
}
fn atom() -> W16ExecutionAtom<f64> {
    W16ExecutionAtom {
        probability: 1.0,
        stock_price_ticks: None,
        bond_price_ticks: None,
        stock_contra_shares: 0,
        ahead_cancellations: 0,
        filled_bond_units: 0,
        stock_matched_volume: 0,
        bond_matched_units: 0,
        next_liquidity_state: 0,
        fee_cash: 0.0,
    }
}
fn law() -> W16DatedJointLaw {
    let a = atom();
    let mut sell = a.clone();
    sell.bond_price_ticks = Some(100000);
    sell.filled_bond_units = 1;
    W16DatedJointLaw {
        rows: vec![W16DatedJointRow {
            from: at(0),
            through: at(86399),
            regime: W15SessionRegime::Open,
            liquidity_state: 0,
            coefficients: coefficients(),
            jumps: vec![],
            executions: [vec![a.clone()], vec![sell], vec![a]],
        }],
        loadings: vec![
            W16LawLoading {
                column: 0,
                parameter: W16LawParameter::Rate,
                amount: 1.0,
            },
            W16LawLoading {
                column: 1,
                parameter: W16LawParameter::Spot,
                amount: 1.0,
            },
            W16LawLoading {
                column: 2,
                parameter: W16LawParameter::BondVolatility,
                amount: 1.0,
            },
        ],
        fundamental_bounds: [(9.0, 11.0), (90.0, 110.0)],
    }
}
fn numerics() -> W16K2Numerics {
    W16K2Numerics {
        stock_fundamental_nodes: vec![9.0, 10.0, 11.0],
        bond_fundamental_nodes: vec![90.0, 100.0, 110.0],
        strike_nodes: vec![10.0],
        accumulator_nodes: std::array::from_fn(|_| vec![0.0]),
        first_hit_step_seconds: 3600,
        uniformization_envelope: 10.0,
        poisson_tail_tolerance: 1e-12,
        moment_tolerance: 1e-10,
        max_uniformization_terms: 18,
        max_live_states: 2000,
        max_nonzeros: 20000,
        max_live_bytes: 16_000_000,
        max_transport_work: 10_000_000,
    }
}
fn coords() -> Vec<W16K2Coordinate> {
    ["rate", "spot", "bond_vol"]
        .into_iter()
        .map(|name| W16K2Coordinate {
            name: name.into(),
            value: 0.0,
            bounds: (-0.001, 0.001),
        })
        .collect()
}
fn close(a: f64, b: f64) {
    assert!(
        (a - b).abs() < 2e-11 * (1.0 + a.abs().max(b.abs())),
        "{a} != {b}"
    );
}

#[test]
fn dated_profiles_ticks_and_venue_phases() {
    assert_eq!(w16_daily_band(100000, true, None).unwrap(), [56700, 157300]);
    assert_eq!(
        w16_daily_band(100001, false, None).unwrap(),
        [80001, 120001]
    );
    for b in [500, 1000, 2000] {
        assert_eq!(
            w16_daily_band(10000, false, Some(b)).unwrap(),
            [10000 - b as i64, 10000 + b as i64]
        );
    }
    let p = profile(W16Venue::Sse);
    assert!(w16_profile(&[p], Date::from_ymd(2022, 7, 29).unwrap()).is_err());
    assert_eq!(
        w16_trading_phase(W16Venue::Sse, 53820, false),
        W16TradingPhase::ContinuousAfternoon
    );
    assert_eq!(
        w16_trading_phase(W16Venue::Szse, 53820, false),
        W16TradingPhase::ClosingAuction
    );
    assert_eq!(
        w16_trading_phase(W16Venue::Sse, 53820, true),
        W16TradingPhase::ClosingAuction
    );
    let mut s = state();
    s.cb_best_bid_ticks = Some(90000);
    s.cb_best_ask_ticks = Some(120000);
    assert!(w16_cb_order_valid(&s, &p, 100000, true, 125000).unwrap());
    assert!(!w16_cb_order_valid(&s, &profile(W16Venue::Szse), 100000, true, 125000).unwrap());
}
#[test]
fn bidirectional_halts_direct_thirty_lunch_recrossing_and_cutoff() {
    let mut flags = W16FirstCrossings::default();
    let halt = w16_matched_cb_halt(
        at(11 * 3600 + 20 * 60),
        100000,
        120000,
        true,
        &mut flags,
        W16CbTradingState::Open,
    )
    .unwrap();
    assert_eq!(
        halt,
        W16CbTradingState::Halt20 {
            resume: at(13 * 3600)
        }
    );
    assert_eq!(
        w16_matched_cb_halt(
            at(13 * 3600),
            100000,
            120000,
            true,
            &mut flags,
            W16CbTradingState::Open
        )
        .unwrap(),
        W16CbTradingState::Open
    );
    let down = w16_matched_cb_halt(
        at(13 * 3600),
        100000,
        70000,
        true,
        &mut flags,
        W16CbTradingState::Open,
    )
    .unwrap();
    assert_eq!(down, W16CbTradingState::Halt30 { resume: at(53820) });
    assert!(flags.down20 && flags.down30 && flags.up20 && !flags.up30);
    assert_eq!(
        w16_matched_cb_halt(
            at(53820),
            100000,
            130000,
            true,
            &mut flags,
            W16CbTradingState::Open
        )
        .unwrap(),
        W16CbTradingState::Open
    );
    assert_eq!(
        w16_matched_cb_halt(
            at(36000),
            100000,
            130000,
            false,
            &mut W16FirstCrossings::default(),
            W16CbTradingState::Open
        )
        .unwrap(),
        W16CbTradingState::Open
    );
}
#[test]
fn fifo_partial_fill_is_inventory_not_bernoulli() {
    let q = W16Queue {
        own_shares: 100,
        shares_ahead: 900,
        submitted_price_ticks: 900,
        submitted_at: at(53700),
        day_order: true,
    };
    for (capacity, fill) in [(899, 0), (900, 0), (950, 50), (1000, 100), (1100, 100)] {
        let (f, r, p) = w16_fifo_fill(q, capacity, 0, true).unwrap();
        assert_eq!(f, fill);
        assert_eq!(r.own_shares + f, 100);
        close(p, fill as f64 / 100.0);
    }
    assert!(w16_fifo_fill(q, 950, 1, true).is_err());
    assert!(w16_fifo_fill(q, 950, 901, false).is_err());
}
#[test]
fn close_uses_minute_ending_at_last_print() {
    let t = [
        W16MatchedTrade {
            at: at(14 * 3600 + 39 * 60),
            price_ticks: 90000,
            quantity: 100,
        },
        W16MatchedTrade {
            at: at(14 * 3600 + 39 * 60 + 30),
            price_ticks: 100000,
            quantity: 2,
        },
        W16MatchedTrade {
            at: at(14 * 3600 + 40 * 60),
            price_ticks: 110000,
            quantity: 1,
        },
    ];
    assert_eq!(w16_cb_fallback_close(&t, 80000).unwrap(), 103333);
    assert_eq!(w16_cb_fallback_close(&[], 80000).unwrap(), 80000);
}
fn one<T: Real>(rate: T, hazard: T) -> W16SparseGenerator<T> {
    W16SparseGenerator {
        off_diagonal: vec![vec![]],
        hazard: vec![hazard],
        discount_rate: vec![rate],
        recovery: vec![W16K2Value {
            dirty: T::from_f64(40.0),
            cash: T::from_f64(40.0),
        }],
    }
}
#[test]
fn probability_and_valuation_do_not_double_kill_and_recovery_is_continuous() {
    let g = one(0.1, 0.5);
    let v = w16_uniformized_value(
        &g,
        &[W16K2Value {
            dirty: 100.0,
            cash: 100.0,
        }],
        1.0,
        1.0,
        20,
    )
    .unwrap()[0];
    close(v.dirty, 100.0 * (-0.6_f64).exp() + 15.03961213019912);
    close(v.cash, v.dirty);
    let mass = w16_uniformized_forward(&g, &[1.0, 0.0], 1.0, 1.0, 20).unwrap();
    close(mass[0], (-0.5_f64).exp());
    close(mass.iter().sum(), 1.0);
    let mut zero = one(-0.5, 0.5);
    zero.recovery[0] = W16K2Value {
        dirty: 40.0,
        cash: 40.0,
    };
    close(
        w16_uniformized_value(
            &zero,
            &[W16K2Value {
                dirty: 100.0,
                cash: 100.0,
            }],
            1.0,
            1.0,
            20,
        )
        .unwrap()[0]
            .dirty,
        120.0,
    );
}
#[test]
fn generic_forward_dual2_curvature_and_reverse_gradients_at_zero_intensity() {
    fn g<T: Real>(q: T) -> W16SparseGenerator<T> {
        W16SparseGenerator {
            off_diagonal: vec![vec![(1, q)], vec![(0, q)]],
            hazard: vec![T::zero(); 2],
            discount_rate: vec![T::zero(); 2],
            recovery: vec![
                W16K2Value {
                    dirty: T::zero(),
                    cash: T::zero()
                };
                2
            ],
        }
    }
    fn v<T: Real>(q: T) -> T {
        w16_uniformized_value(
            &g(q),
            &[
                W16K2Value {
                    dirty: T::from_f64(1.0),
                    cash: T::zero(),
                },
                W16K2Value {
                    dirty: T::from_f64(3.0),
                    cash: T::zero(),
                },
            ],
            0.4,
            1.0,
            20,
        )
        .unwrap()[0]
            .dirty
    }
    let d = v(Dual::<1>::variable(0.0, 0));
    close(d.val, 1.0);
    close(d.d[0], 0.8);
    let sigma = Dual2::<1>::variable(0.0, 0);
    let curvature = v(sigma * sigma);
    close(curvature.d1[0], 0.0);
    close(curvature.d2[0][0], 1.6);
    let guard = ql_ad::TapeScope::guard();
    let q = ql_ad::TapeScope::with_active(|t| t.input(0.0));
    let out = v(q);
    let tape: ArenaTape = guard.stop().unwrap();
    close(tape.gradient_from(out).gradient(q), 0.8);
    let d3 = v(Dual::<3>::variable(0.0, 2));
    assert_eq!(d3.val.to_bits(), d.val.to_bits());
    close(d3.d[2], d.d[0]);
    let mass = w16_uniformized_forward(
        &g(Dual::<1>::variable(0.0, 0)),
        &[
            Dual::from_value(1.0),
            Dual::from_value(0.0),
            Dual::from_value(0.0),
        ],
        0.4,
        1.0,
        20,
    )
    .unwrap();
    close(mass.iter().map(|p| p.d[0]).sum(), 0.0);
    close((mass[0] + mass[1] * 3.0).d[0], d.d[0]);
}
#[test]
fn noncommuting_state_dependent_discount_matches_direct_taylor_oracle() {
    let g = W16SparseGenerator {
        off_diagonal: vec![vec![(1, 0.4)], vec![(0, 0.2)]],
        hazard: vec![0.1, 0.3],
        discount_rate: vec![-0.1, 0.2],
        recovery: vec![
            W16K2Value {
                dirty: 10.0,
                cash: 10.0,
            },
            W16K2Value {
                dirty: 20.0,
                cash: 20.0,
            },
        ],
    };
    let got = w16_uniformized_value(
        &g,
        &[
            W16K2Value {
                dirty: 80.0,
                cash: 40.0,
            },
            W16K2Value {
                dirty: 120.0,
                cash: 60.0,
            },
        ],
        0.7,
        1.0,
        22,
    )
    .unwrap();
    // Independently exponentiate the affine 3x3 generator using its Taylor recurrence.
    let mut power = [80.0, 120.0, 1.0];
    let mut sum = power;
    for k in 1..40 {
        power = [
            (-0.4 * power[0] + 0.4 * power[1] + power[2]) * 0.7 / k as f64,
            (0.2 * power[0] - 0.7 * power[1] + 6.0 * power[2]) * 0.7 / k as f64,
            0.0,
        ];
        for j in 0..3 {
            sum[j] += power[j];
        }
    }
    close(got[0].dirty, sum[0]);
    close(got[1].dirty, sum[1]);
    assert!(got.iter().all(|v| 0.0 <= v.cash && v.cash <= v.dirty));
}
#[test]
fn invalid_probability_envelope_and_cash_pairs_are_rejected() {
    let g = one(0.1, 0.5);
    assert!(w16_uniformized_forward(&g, &[1.0, 0.0], 2.0, 1.0, 20).is_err());
    assert!(
        w16_uniformized_value(
            &g,
            &[W16K2Value {
                dirty: 1.0,
                cash: 2.0
            }],
            0.1,
            1.0,
            20
        )
        .is_err()
    );
    assert!(w16_uniformized_forward(&g, &[1.0, 0.0], 0.1, 0.2, 20).is_err());
}
#[test]
fn coupled_price_forward_tangents_and_policy_share_one_frozen_chart() {
    let mut sp = spec(2);
    sp.listing_date = valuation().add_days(-1);
    let c = resolve(sp);
    let m = market(10.3, 0.1, 0.02, 0.0);
    let delivery = ConversionDeliveryPolicy {
        dividend_entitlement: PendingDividendEntitlement::NoneBeforeDelivery,
        default_settlement: PendingDefaultSettlement::Zero,
        adjust_elected_shares_for_corporate_actions: false,
    };
    let clauses = DeliveryClauseConfig::default();
    let base = CbVwapRollingResetProblem {
        contract: &c,
        market: &m,
        jumps: None,
        delivery: &delivery,
        clauses: &clauses,
        spreads: DeliverySpreads::default(),
        future_sessions: &[],
        fixings: &[],
    };
    let initial = state();
    let profiles = [profile(W16Venue::Sse)];
    let coordinates = coords();
    let law = law();
    let p = W16K2Problem {
        base: &base,
        profiles: &profiles,
        halt_overrides: &[],
        conversion_windows: &[],
        issue_price_per100: 100.0,
        issue_completion_date: valuation().add_days(-200),
        initial: &initial,
        coordinates: &coordinates,
        law: &law,
        mandate: W16LiquidationMandate::Liquidate {
            last_decision: at(54000),
            residual: W16ResidualMark::Fundamental,
        },
    };
    let prepared = prepare_w16_k2(&p, &numerics()).unwrap();
    let (ids, generator) =
        w16_k2_generator(&p, &prepared, &[0.0; 3], 0, &mut W16K2Work::default()).unwrap();
    let center = ids
        .iter()
        .position(|&i| {
            prepared.states()[i].stock_fundamental == 10.0
                && prepared.states()[i].bond_fundamental == 100.0
        })
        .unwrap();
    let f = |state: &W16K2State<f64>| {
        let a = state.stock_fundamental;
        let b = state.bond_fundamental;
        [a, b, a * a, b * b, a * b]
    };
    let source = f(&prepared.states()[ids[center]]);
    let mut moments = [0.0; 5];
    for &(j, q) in &generator.off_diagonal[center] {
        let target = f(&prepared.states()[ids[j]]);
        for k in 0..5 {
            moments[k] += q * (target[k] - source[k]);
        }
    }
    for (got, expected) in moments.into_iter().zip([0.0, 0.0, 1.0, 100.0, 3.0]) {
        close(got, expected);
    }

    let mut work = W16K2Work::default();
    let a = price_w16_k2_with_tangents(
        &p,
        &prepared,
        &W16K2TangentRequest {
            columns: &[2, 0, 1],
        },
        &mut work,
    )
    .unwrap();
    assert!(a.value.cash >= 0.0 && a.value.cash <= a.value.dirty);
    assert!(a.diagnostics.max_mass_error < 1e-12);
    assert!(a.diagnostics.adjoint_error < 1e-10);
    assert_eq!(a.diagnostics.tangent_mass_errors.len(), 3);
    assert!(
        a.diagnostics
            .tangent_adjoint_errors
            .iter()
            .all(|v| *v < 1e-9)
    );
    let b = price_w16_k2_with_tangents(
        &p,
        &prepared,
        &W16K2TangentRequest { columns: &[0] },
        &mut W16K2Work::default(),
    )
    .unwrap();
    assert_eq!(a.value.dirty.to_bits(), b.value.dirty.to_bits());
    assert_eq!(
        a.sensitivities[1].derivative.map(|v| v.dirty),
        b.sensitivities[0].derivative.map(|v| v.dirty)
    );
    let guard = ql_ad::TapeScope::guard();
    let rate = ql_ad::TapeScope::with_active(|t| t.input(0.0));
    let reverse = evaluate_w16_k2(
        &p,
        &prepared,
        &[
            rate,
            ql_ad::TapeVar::from_f64(0.0),
            ql_ad::TapeVar::from_f64(0.0),
        ],
        &mut W16K2Work::default(),
    )
    .unwrap();
    let tape = guard.stop().unwrap();
    close(reverse.value.dirty.val, a.value.dirty);
    close(
        tape.gradient_from(reverse.value.dirty).gradient(rate),
        b.sensitivities[0].derivative.unwrap().dirty,
    );
    let mut tiny = numerics();
    tiny.max_live_bytes = 1;
    assert!(matches!(
        prepare_w16_k2(&p, &tiny),
        Err(W16K2Error::ResourceLimit)
    ));
    assert!(work.started_slabs > 0 && work.sparse_products > 0 && work.peak_live_bytes > 0);
    assert_eq!(work.started_rollbacks, 1 + a.sensitivities.len() as u64);
}
#[test]
fn checked_willow_price_moments_do_not_replace_infeasible_variance() {
    let row = try_willow_price_moment_row(&[90.0, 100.0, 110.0], 100.0, 10050.0).unwrap();
    close(row.iter().map(|(_, p)| p).sum(), 1.0);
    close(
        row.iter().map(|(i, p)| p * [90.0, 100.0, 110.0][*i]).sum(),
        100.0,
    );
    close(
        row.iter()
            .map(|(i, p)| p * [8100.0, 10000.0, 12100.0][*i])
            .sum(),
        10050.0,
    );
    assert!(try_willow_price_moment_row(&[90.0, 100.0, 110.0], 101.0, 10201.0).is_err());
}

struct QueueLaw(W16DatedJointLaw);
impl W16K2Law for QueueLaw {
    fn inputs<T: Real>(
        &self,
        b: &CbVwapRollingResetProblem<'_>,
        s: &W16K2State<f64>,
        x: &[T],
    ) -> Result<(W16K2State<T>, Vec<W16K2FixingInputs<T>>), W16K2Error> {
        self.0.inputs(b, s, x)
    }
    fn validate(&self, d: &[W16K2Coordinate]) -> Result<(), W16K2Error> {
        self.0.validate(d)
    }
    fn coefficients<T: Real>(
        &self,
        s: &W16K2State<T>,
        x: &[T],
    ) -> Result<W16K2Coefficients<T>, W16K2Error> {
        self.0.coefficients(s, x)
    }
    fn jumps<T: Real>(
        &self,
        s: &W16K2State<T>,
        x: &[T],
    ) -> Result<Vec<W16K2JumpAtom<T>>, W16K2Error> {
        self.0.jumps(s, x)
    }
    fn executions<T: Real>(
        &self,
        s: &W16K2State<T>,
        x: &[T],
        a: W16ExecutionAction,
    ) -> Result<Vec<W16ExecutionAtom<T>>, W16K2Error> {
        self.0.executions(s, x, a)
    }
    fn stock_queue<T: Real>(
        &self,
        s: &W16K2State<T>,
        _: &[T],
    ) -> Result<Option<W16Queue>, W16K2Error> {
        Ok(s.queue.or(Some(W16Queue {
            own_shares: s.inventory.sellable_shares,
            shares_ahead: 900,
            submitted_price_ticks: 1000,
            submitted_at: s.at,
            day_order: true,
        })))
    }
}
#[test]
fn halted_bond_election_is_uncapped_and_t_plus_one_fifo_retains_unfilled_inventory() {
    let sale = W16ExchangeInstant {
        date: valuation().add_days(1),
        second: 34200,
    };
    let mut sp = spec(2);
    sp.issue_date = valuation().add_days(-200);
    sp.listing_date = valuation().add_days(-199);
    sp.conversion.window_start = valuation();
    sp.conversion.initial_price = 10.0;
    sp.conversion.initial_ratio = 10.0;
    let c = resolve(sp);
    let m = market(10.0, 0.0, 0.0, 0.0);
    let delivery = ConversionDeliveryPolicy {
        dividend_entitlement: PendingDividendEntitlement::NoneBeforeDelivery,
        default_settlement: PendingDefaultSettlement::Zero,
        adjust_elected_shares_for_corporate_actions: false,
    };
    let clauses = DeliveryClauseConfig::default();
    let base = CbVwapRollingResetProblem {
        contract: &c,
        market: &m,
        jumps: None,
        delivery: &delivery,
        clauses: &clauses,
        spreads: DeliverySpreads::default(),
        future_sessions: &[],
        fixings: &[],
    };
    let mut initial = state();
    initial.stock_fundamental = 10.0;
    initial.bond_fundamental = 50.0;
    initial.inventory.live_bond_units = 10;
    initial.bond_state = W16CbTradingState::Halt30 { resume: at(53820) };
    let mut model = law();
    model.loadings.clear();
    model.fundamental_bounds = [(9.0, 11.0), (40.0, 60.0)];
    model.rows[0].through = sale;
    let mut coefficient = coefficients();
    coefficient.stock_volatility = 0.0;
    coefficient.bond_volatility = 0.0;
    coefficient.rate = 0.0;
    coefficient.live_hazard = 0.0;
    coefficient.pending_hazard = 0.0;
    model.rows[0].coefficients = coefficient;
    let mut stock = atom();
    stock.stock_price_ticks = Some(1000);
    stock.stock_contra_shares = 950;
    model.rows[0].executions = [vec![atom()], vec![atom()], vec![stock]];
    let law = QueueLaw(model);
    let profiles = [profile(W16Venue::Sse)];
    let windows = [W16ConversionWindow {
        open: initial.at,
        cutoff: initial.at,
        delivery: sale,
        first_sale: sale,
        fractional_cash_date: sale,
        interest_cash_date: sale,
    }];
    let p = W16K2Problem {
        base: &base,
        profiles: &profiles,
        halt_overrides: &[],
        conversion_windows: &windows,
        issue_price_per100: 100.0,
        issue_completion_date: valuation().add_days(-200),
        initial: &initial,
        coordinates: &[],
        law: &law,
        mandate: W16LiquidationMandate::Liquidate {
            last_decision: sale,
            residual: W16ResidualMark::Fundamental,
        },
    };
    let mut n = numerics();
    n.stock_fundamental_nodes = vec![10.0];
    n.bond_fundamental_nodes = vec![50.0];
    n.first_hit_step_seconds = 86400;
    let prepared = prepare_w16_k2(&p, &n).unwrap();
    let result = evaluate_w16_k2(&p, &prepared, &[] as &[f64], &mut W16K2Work::default()).unwrap();
    close(result.value.dirty, 1000.0);
    close(result.value.cash, 500.0);
    let mut distribution = W16K2Distribution {
        state_indices: vec![prepared.initial_state_indices()[0]],
        masses: vec![1.0],
    };
    for slab in 0..prepared.clock().len() - 1 {
        distribution = forward_w16_k2(
            &p,
            &prepared,
            &[] as &[f64],
            &distribution,
            Some(&result.policy),
            slab,
            &mut W16K2Work::default(),
        )
        .unwrap();
        if prepared.clock()[slab + 1] < sale {
            for (&id, &mass) in distribution.state_indices.iter().zip(&distribution.masses) {
                if mass > 0.0 {
                    assert_eq!(prepared.states()[id].inventory.sellable_shares, 0);
                }
            }
        }
    }
    let carried: f64 = distribution
        .state_indices
        .iter()
        .zip(&distribution.masses)
        .map(|(&id, &mass)| mass * prepared.states()[id].inventory.sellable_shares as f64)
        .sum();
    close(carried, 50.0);
    close(distribution.masses.iter().sum(), 1.0);
    let same_day = [W16ConversionWindow {
        delivery: initial.at,
        first_sale: initial.at,
        ..windows[0]
    }];
    assert!(
        prepare_w16_k2(
            &W16K2Problem {
                conversion_windows: &same_day,
                ..p
            },
            &n
        )
        .is_err()
    );
    let mut slow = c.spec.spec.clone();
    slow.conversion.settlement_lag_days = 2;
    let slow = resolve(slow);
    let slow_base = CbVwapRollingResetProblem {
        contract: &slow,
        ..base
    };
    assert!(
        prepare_w16_k2(
            &W16K2Problem {
                base: &slow_base,
                ..p
            },
            &n
        )
        .is_err()
    );
    let mut small = c.spec.spec.clone();
    small.conversion.minimum_units = 11.0;
    let small = resolve(small);
    let small_base = CbVwapRollingResetProblem {
        contract: &small,
        ..base
    };
    let small_problem = W16K2Problem {
        base: &small_base,
        ..p
    };
    let prep = prepare_w16_k2(&small_problem, &n).unwrap();
    let below = evaluate_w16_k2(
        &small_problem,
        &prep,
        &[] as &[f64],
        &mut W16K2Work::default(),
    )
    .unwrap();
    close(below.value.dirty, 500.0);
    close(below.value.cash, 0.0);
}

#[test]
fn zero_intensity_tangent_includes_noncommuting_background_and_second_order_products() {
    let q = Dual2::<1>::variable(0.0, 0);
    let c = Dual2::<1>::from_value;
    let generator = W16SparseGenerator {
        off_diagonal: vec![vec![(1, q)], vec![(0, c(0.3))]],
        hazard: vec![c(0.2), c(0.4)],
        discount_rate: vec![c(0.1), c(-0.05)],
        recovery: vec![
            W16K2Value {
                dirty: c(0.0),
                cash: c(0.0)
            };
            2
        ],
    };
    let actual = w16_uniformized_value(
        &generator,
        &[
            W16K2Value {
                dirty: c(80.0),
                cash: c(0.0),
            },
            W16K2Value {
                dirty: c(120.0),
                cash: c(0.0),
            },
        ],
        0.7,
        1.0,
        22,
    )
    .unwrap();
    let mut term = [c(80.0), c(120.0)];
    let mut expected = term;
    for k in 1..45 {
        term = [
            (-(q + 0.3) * term[0] + q * term[1]) * (0.7 / k as f64),
            (term[0] * 0.3 - term[1] * 0.65) * (0.7 / k as f64),
        ];
        for j in 0..2 {
            expected[j] += term[j];
        }
    }
    for i in 0..2 {
        close(actual[i].dirty.val, expected[i].val);
        close(actual[i].dirty.d1[0], expected[i].d1[0]);
        close(actual[i].dirty.d2[0][0], expected[i].d2[0][0]);
    }
    assert!((actual[0].dirty.d1[0] - 0.7 * (120.0 - 80.0)).abs() > 1.0);
}

#[test]
fn w16_uniformized_value_rolls_back_tape_on_shape_error() {
    use ql_ad::{TapeScope, TapeVar};
    let guard = TapeScope::guard();
    let q = TapeScope::with_active(|t| t.input(0.3));
    let before = TapeScope::with_active(|t| t.len());
    let generator = W16SparseGenerator {
        off_diagonal: vec![vec![(1, q)], vec![(0, TapeVar::from_f64(0.2))]],
        hazard: vec![TapeVar::from_f64(0.1), TapeVar::from_f64(0.1)],
        discount_rate: vec![TapeVar::from_f64(0.02), TapeVar::from_f64(0.02)],
        recovery: vec![
            W16K2Value {
                dirty: TapeVar::from_f64(40.0),
                cash: TapeVar::from_f64(40.0),
            };
            2
        ],
    };
    // Mismatched terminal length triggers error after generator.validate(envelope) creates TapeVars.
    assert!(w16_uniformized_value(&generator, &[], 0.1, 1.0, 12).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let _ = guard.stop();
}

#[test]
fn first_day_order_cages_respect_missing_quotes_and_venue_caps() {
    let mut s = state();
    for version in [
        W16CbRuleVersion::Rules20220801,
        W16CbRuleVersion::Rules20250328,
    ] {
        let mut p = profile(W16Venue::Sse);
        p.cb_version = version;
        if version == W16CbRuleVersion::Rules20250328 {
            p.from = Date::from_ymd(2025, 3, 28).unwrap();
            p.through = Date::from_ymd(2025, 12, 31).unwrap();
        }
        s.at.date = p.from;
        w16_profile(std::slice::from_ref(&p), s.at.date).unwrap();
        // An absent bid uses min(ask,last), an absent ask max(bid,last).
        s.bond_last_ticks = 100000;
        s.cb_best_ask_ticks = Some(120000);
        s.cb_best_bid_ticks = None;
        assert!(w16_cb_order_valid(&s, &p, 100000, true, 90000).unwrap());
        assert!(!w16_cb_order_valid(&s, &p, 100000, true, 89999).unwrap());
        s.cb_best_ask_ticks = None;
        s.cb_best_bid_ticks = Some(80000);
        assert!(w16_cb_order_valid(&s, &p, 100000, true, 110000).unwrap());
        assert!(!w16_cb_order_valid(&s, &p, 100000, true, 110001).unwrap());
        s.cb_best_bid_ticks = None;
        s.bond_last_ticks = 150000;
        // SSE rounds its daily limit. SZSE imposes a hard order cap.
        assert!(w16_cb_order_valid(&s, &p, 100001, true, 157302).unwrap());
        p.venue = W16Venue::Szse;
        assert!(!w16_cb_order_valid(&s, &p, 100001, true, 157302).unwrap());
        assert!(w16_cb_order_valid(&s, &p, 100001, true, 157301).unwrap());
    }
}

#[test]
fn ordinary_daily_bands_move_by_at_least_one_tick_above_the_floor() {
    assert_eq!(w16_daily_band(1, false, None).unwrap(), [1, 2]);
    assert_eq!(w16_daily_band(2, false, None).unwrap(), [1, 3]);
    assert_eq!(w16_daily_band(10, false, Some(500)).unwrap(), [9, 11]);
}

// One-node liquidation has no interpolation or stochastic price moves.
fn one_node_execution(
    mut terms: ConvertibleBondSpec,
    initial: W16K2State<f64>,
    overrides: &[W16HaltOverride],
    mandate: W16LiquidationMandate,
    rate: f64,
) -> Result<(PreparedW16K2, W16K2Value<f64>), W16K2Error> {
    terms.listing_date = valuation().add_days(-1);
    let c = resolve(terms);
    let m = market(10.3, 0., rate, 0.);
    let delivery = ConversionDeliveryPolicy {
        dividend_entitlement: PendingDividendEntitlement::NoneBeforeDelivery,
        default_settlement: PendingDefaultSettlement::Zero,
        adjust_elected_shares_for_corporate_actions: false,
    };
    let base = CbVwapRollingResetProblem {
        contract: &c,
        market: &m,
        jumps: None,
        delivery: &delivery,
        clauses: &DeliveryClauseConfig::default(),
        spreads: DeliverySpreads::default(),
        future_sessions: &[],
        fixings: &[],
    };
    let mut model = law();
    model.loadings.clear();
    let row = &mut model.rows[0];
    row.through.date = valuation().add_days(2);
    row.coefficients.stock_volatility = 0.;
    row.coefficients.bond_volatility = 0.;
    row.coefficients.rate = rate;
    row.coefficients.live_hazard = 0.;
    row.coefficients.pending_hazard = 0.25;
    row.coefficients.pending_recovery = W16K2Value {
        dirty: 0.,
        cash: 0.,
    };
    row.executions[1][0].bond_price_ticks = Some(110000);
    let mut suspended = row.clone();
    suspended.regime = W15SessionRegime::Suspended;
    model.rows.push(suspended);
    let profiles = [profile(W16Venue::Sse)];
    let problem = W16K2Problem {
        base: &base,
        profiles: &profiles,
        halt_overrides: overrides,
        conversion_windows: &[],
        issue_price_per100: 100.,
        issue_completion_date: valuation().add_days(-200),
        initial: &initial,
        coordinates: &[],
        law: &model,
        mandate,
    };
    let mut n = numerics();
    n.stock_fundamental_nodes = vec![initial.stock_fundamental];
    n.bond_fundamental_nodes = vec![initial.bond_fundamental];
    let prepared = prepare_w16_k2(&problem, &n)?;
    let result = evaluate_w16_k2(
        &problem,
        &prepared,
        &[] as &[f64],
        &mut W16K2Work::default(),
    )?;
    Ok((prepared, result.value))
}

fn liquidate(second: u32) -> W16LiquidationMandate {
    W16LiquidationMandate::Liquidate {
        last_decision: at(second),
        residual: W16ResidualMark::Fundamental,
    }
}

#[test]
fn opening_pending_cash_and_credit_roll_off_at_each_actual_instant() {
    let mut s = state();
    s.inventory.live_bond_units = 0;
    s.inventory.pending.push(W16PendingLot {
        elected_at: at(53600),
        delivered_at: at(53710),
        first_sale: at(53720),
        whole_shares: 0,
        fractional_cash: 7.,
        interest_cash: 3.,
        fractional_cash_date: at(53730),
        interest_cash_date: at(53775),
    });
    let (prepared, v) = one_node_execution(spec(2), s.clone(), &[], liquidate(54000), 0.1).unwrap();
    let df = |seconds: f64| (-0.35 * seconds / (365. * 86400.)).exp();
    close(v.dirty, 7. * df(30.) + 3. * df(75.));
    close(v.cash, v.dirty);
    for boundary in [53710, 53720, 53730, 53775] {
        assert!(prepared.clock().contains(&at(boundary)));
    }
    s.inventory.pending[0].elected_at = at(53701);
    assert!(one_node_execution(spec(2), s, &[], liquidate(54000), 0.1).is_err());
}

#[test]
fn a_stock_only_halt_end_cannot_reopen_a_still_halted_bond() {
    let mut s = state();
    s.bond_state = W16CbTradingState::Halt20 { resume: at(53805) };
    let override_ = W16HaltOverride {
        scope: W16HaltScope::Stock,
        start: at(53701),
        resume: at(53730),
        administrative: false,
    };
    let (_, v) =
        one_node_execution(spec(2), s.clone(), &[override_], liquidate(53775), 0.).unwrap();
    close(v.dirty, 100.3);
    close(v.cash, 0.);
    let (prepared, v) = one_node_execution(spec(2), s, &[], liquidate(53815), 0.1).unwrap();
    close(v.dirty, 110. * (-0.1_f64 * 105. / (365. * 86400.)).exp());
    assert!(prepared.clock().contains(&at(53805)));
}

#[test]
fn scheduled_default_extinguishes_debt_and_unmodeled_delivery_never_pays_par() {
    let mut terms = spec(2);
    terms.default_terms.default_date = Some(valuation().add_days(1));
    let (_, v) = one_node_execution(
        terms,
        state(),
        &[],
        W16LiquidationMandate::HoldContractual,
        0.,
    )
    .unwrap();
    close(v.cash, 40.);
    close(v.dirty, 40.);
    let mut terms = spec(2);
    terms.conversion.mandatory_conversion_date = Some(terms.maturity_date);
    assert!(matches!(
        one_node_execution(
            terms,
            state(),
            &[],
            W16LiquidationMandate::HoldContractual,
            0.
        ),
        Err(W16K2Error::Unsupported(_))
    ));
}

#[test]
fn poisson_tail_reaches_the_last_state_without_subtracting_from_one() {
    // Each event advances the chain by one state. State n−1 is absorbing,
    // so its exact probability is P(Poisson(t) ≥ n−1). The same probability
    // prices a unit Arrow-Debreu claim on that state.
    for (t, n, expected) in [
        (1e-20, 2, 1e-20),
        (1e-20, 3, 5e-41),
        (0.01, 18, 2.7850299808749213e-49),
    ] {
        let cash = |x| W16K2Value { dirty: x, cash: x };
        let g = W16SparseGenerator {
            off_diagonal: (0..n)
                .map(|i| if i + 1 < n { vec![(i + 1, 1.)] } else { vec![] })
                .collect(),
            hazard: vec![0.; n],
            discount_rate: vec![0.; n],
            recovery: vec![cash(0.); n],
        };
        let mut mass = vec![0.; n + 1];
        mass[0] = 1.;
        let mut v = vec![cash(0.); n];
        v[n - 1] = cash(1.);
        let forward = w16_uniformized_forward(&g, &mass, t, 1., n).unwrap();
        let backward = w16_uniformized_value(&g, &v, t, 1., n).unwrap();
        assert!((forward[n - 1] / expected - 1.).abs() < 1e-13);
        assert!((backward[0].dirty / expected - 1.).abs() < 1e-13);
        assert!(forward.iter().all(|v| *v >= 0.));
        close(forward.iter().sum(), 1.);
    }
}

#[test]
fn dated_joint_law_direct_queries_reject_short_coordinate_vectors() {
    let mut model = law();
    model.rows[0].jumps.push(W16K2JumpAtom {
        probability: 1.0,
        stock_multiplier: 1.0,
        bond_multiplier: 1.0,
        stock_regime: W15SessionRegime::Open,
        next_liquidity_state: 0,
    });
    model.loadings.extend([
        W16LawLoading {
            column: 0,
            parameter: W16LawParameter::JumpWeight(0),
            amount: 1.0,
        },
        W16LawLoading {
            column: 0,
            parameter: W16LawParameter::ExecutionWeight(W16ExecutionAction::ObserveMarket, 0),
            amount: 1.0,
        },
    ]);
    model.validate(&coords()).unwrap();
    assert!(model.coefficients(&state(), &[]).is_err());
    assert!(model.jumps(&state(), &[]).is_err());
    assert!(
        model
            .executions(&state(), &[], W16ExecutionAction::ObserveMarket)
            .is_err()
    );
}

#[test]
fn initial_order_history_never_uses_future_matches_or_expired_priority() {
    let mut s = state();
    s.cb_trailing_matches.push(W16MatchedTrade {
        at: at(53999),
        price_ticks: 110000,
        quantity: 10,
    });
    assert!(one_node_execution(spec(2), s.clone(), &[], liquidate(54000), 0.0).is_err());
    s.cb_trailing_matches.clear();
    s.inventory.live_bond_units = 0;
    s.inventory.sellable_shares = 100;
    s.queue = Some(W16Queue {
        own_shares: 100,
        shares_ahead: 0,
        submitted_price_ticks: 1000,
        submitted_at: W16ExchangeInstant {
            date: valuation().add_days(-1),
            second: 53700,
        },
        day_order: true,
    });
    assert!(one_node_execution(spec(2), s, &[], liquidate(54000), 0.0).is_err());
}

#[test]
fn w16_preserves_a_rare_final_execution_and_its_tangent() {
    let mut spec = spec(2);
    spec.listing_date = valuation().add_days(-1);
    let c = resolve(spec);
    let m = market(10.3, 0.1, 0.02, 0.0);
    let base = CbVwapRollingResetProblem {
        contract: &c,
        market: &m,
        jumps: None,
        delivery: &ConversionDeliveryPolicy {
            dividend_entitlement: PendingDividendEntitlement::NoneBeforeDelivery,
            default_settlement: PendingDefaultSettlement::Zero,
            adjust_elected_shares_for_corporate_actions: false,
        },
        clauses: &DeliveryClauseConfig::default(),
        spreads: DeliverySpreads::default(),
        future_sessions: &[],
        fixings: &[],
    };
    let initial = state();
    let mut model = law();
    model.rows[0].executions[0].push(W16ExecutionAtom {
        probability: 1e-20,
        bond_price_ticks: Some(100001),
        bond_matched_units: 10,
        ..atom()
    });
    model.loadings = vec![W16LawLoading {
        column: 0,
        parameter: W16LawParameter::ExecutionWeight(W16ExecutionAction::ObserveMarket, 1),
        amount: 0.5,
    }];
    let coordinates = coords();
    let problem = W16K2Problem {
        base: &base,
        profiles: &[profile(W16Venue::Sse)],
        halt_overrides: &[],
        conversion_windows: &[],
        issue_price_per100: 100.0,
        issue_completion_date: valuation().add_days(-200),
        initial: &initial,
        coordinates: &coordinates,
        law: &model,
        mandate: liquidate(initial.at.second),
    };
    let prep = prepare_w16_k2(&problem, &numerics()).unwrap();
    let out = forward_w16_k2(
        &problem,
        &prep,
        &[Dual::<1>::variable(0.0, 0), Dual::zero(), Dual::zero()],
        &W16K2Distribution {
            state_indices: vec![prep.initial_state_indices()[0]],
            masses: vec![Dual::one()],
        },
        None,
        0,
        &mut W16K2Work::default(),
    )
    .unwrap();
    let p = out
        .state_indices
        .iter()
        .zip(out.masses)
        .filter(|(i, _)| prep.states()[**i].bond_last_ticks == 100001)
        .fold(Dual::<1>::zero(), |s, (_, m)| s + m);
    assert!((p.val / 1e-20 - 1.0).abs() < 2e-15, "{p:?}");
    close(p.d[0], 0.5);
    // A fee is paid only on the executed branch. The unsold branch retains
    // its mark. With normalised weights (0.25 + x, 0.75), dp/dx = 0.75.
    let mut model = law();
    model.rows[0].executions[1] = vec![
        W16ExecutionAtom {
            probability: 0.25,
            bond_price_ticks: Some(110000),
            filled_bond_units: 1,
            fee_cash: 2.0,
            ..atom()
        },
        W16ExecutionAtom {
            probability: 0.75,
            ..atom()
        },
    ];
    model.loadings = vec![W16LawLoading {
        column: 0,
        parameter: W16LawParameter::ExecutionWeight(W16ExecutionAction::SellBond, 0),
        amount: 1.0,
    }];
    let mut n = numerics();
    n.stock_fundamental_nodes = vec![initial.stock_fundamental];
    n.bond_fundamental_nodes = vec![initial.bond_fundamental];
    model.rows[0].coefficients.stock_volatility = 0.0;
    model.rows[0].coefficients.bond_volatility = 0.0;
    let problem = W16K2Problem {
        law: &model,
        ..problem
    };
    let prep = prepare_w16_k2(&problem, &n).unwrap();
    let report = price_w16_k2_with_tangents(
        &problem,
        &prep,
        &W16K2TangentRequest { columns: &[0] },
        &mut W16K2Work::default(),
    )
    .unwrap();
    close(report.value.dirty, 0.25 * 108.0 + 0.75 * 100.3);
    close(report.value.cash, 0.25 * 108.0);
    let tangent = report.sensitivities[0].derivative.unwrap();
    close(tangent.dirty, 0.75 * (108.0 - 100.3));
    close(tangent.cash, 0.75 * 108.0);
    close(report.diagnostics.cash_reward_error, 0.0);
    close(report.diagnostics.tangent_cash_reward_errors[0], 0.0);
    assert_eq!(report.diagnostics.poisson_tail_bound, 0.0);
}
