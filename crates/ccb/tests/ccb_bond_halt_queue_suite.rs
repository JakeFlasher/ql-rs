use ccb::*;
use ql_ad::{ArenaTape, Dual, Dual2, Real};

fn valuation() -> Date {
    Date::from_ymd(2024, 1, 3).unwrap()
}

fn spec(days: i32) -> ConvertibleBondSpec {
    let maturity = valuation().add_days(days);
    ConvertibleBondSpec {
        schema_version: CbSchemaVersion::default(),
        id: InstrumentId::new("wave2-dynamics").unwrap(),
        venue: Venue::Sse,
        currency: Currency::Cny,
        instrument_class: InstrumentClass::PublicOffering,
        credit_support: CreditSupport::default(),
        transfer_restrictions: Default::default(),
        conversion_settlement: ConversionSettlementTerms::default(),
        face_per_unit: 100.0,
        issue_date: valuation().add_days(-1),
        accrual_start_date: None,
        listing_date: valuation(),
        maturity_date: maturity,
        coupons: vec![],
        conversion: ConversionTerms {
            exchangeable_dividend_rule: Default::default(),
            window_start: maturity,
            window_end: maturity,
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
    }
}

fn resolve(spec: ConvertibleBondSpec) -> ResolvedConvertibleBond {
    let calendar = ChinaExchangeCalendar::from_version(CalendarVersion {
        id: "wave2-weekdays".into(),
        venue: Venue::Sse,
        valid_from: valuation().add_days(-365),
        valid_to: valuation().add_days(365 * 8),
        release_date: valuation(),
        revision: 1,
        source: "test".into(),
    })
    .unwrap();
    resolve_contract(spec.validate().unwrap(), &calendar, valuation(), None).unwrap()
}

fn market(spot: f64, sigma: f64, rate: f64, borrow: f64) -> ConvertibleMarketSnapshot {
    ConvertibleMarketSnapshot::try_new(
        valuation(),
        Venue::Sse,
        Currency::Cny,
        DiscountCurveSnapshot {
            reference_date: valuation(),
            times: vec![0.25, 1.0, 6.0, 8.0],
            discounts: [0.25, 1.0, 6.0, 8.0].map(|t| (-rate * t).exp()).to_vec(),
            extrapolation: CurveExtrapolation::FlatForward,
        },
        None,
        Some(EquityVolSnapshot {
            valuation_date: valuation(),
            spot,
            flat_volatility: sigma,
            min_time: 0.0,
            max_time: 8.0,
        }),
        spot,
        vec![],
        Some(CurveSnapshot {
            times: vec![8.0],
            values: vec![borrow],
            extrapolation: CurveExtrapolation::FlatForward,
        }),
        None,
    )
    .unwrap()
}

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
