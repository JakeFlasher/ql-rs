use ccb::*;
use ql_ad::{Dual, Dual2, Real};
use ql_time::Date;

fn sample_date() -> Date {
    Date::from_ymd(2025, 6, 16).expect("valid date")
}

fn sample_market(spot: f64, sigma: f64, rate: f64) -> ConvertibleMarketSnapshot {
    let d = sample_date();
    ConvertibleMarketSnapshot::try_new(
        d,
        Venue::Sse,
        Currency::Cny,
        DiscountCurveSnapshot {
            reference_date: d,
            times: vec![0.25, 1.0, 2.0],
            discounts: vec![(-rate * 0.25).exp(), (-rate).exp(), (-rate * 2.0).exp()],
            extrapolation: CurveExtrapolation::FlatForward,
        },
        None,
        Some(EquityVolSnapshot {
            valuation_date: d,
            spot,
            flat_volatility: sigma,
            min_time: 0.0,
            max_time: 5.0,
        }),
        spot,
        vec![],
        None,
        None,
    )
    .expect("valid market")
}

fn sample_initial() -> W17State<f64> {
    W17State {
        at: sample_date(),
        phase: W17AuctionPhase::Continuous,
        reference_ticks: 100_000,
        stock: 100.0,
        etf_nav: 100.0,
        bond: 100.0,
        maker_inventory: 0.0,
        bid_queue_ahead: 100.0,
        ask_queue_ahead: 100.0,
        creation_queue: 100.0,
        redemption_queue: 100.0,
        cash: 10.0,
        stock_units: 1.5,
        etf_units: 2.0,
        creation_unit_size: 100,
        lot_size_units: 100,
        cash_substitution_per_unit: 5.0,
    }
}

fn sample_numerics() -> W17Numerics {
    W17Numerics {
        stock_nodes: vec![95.0, 97.5, 100.0, 102.5, 105.0],
        etf_nodes: vec![96.0, 98.0, 100.0, 102.0, 104.0],
        inventory_nodes: vec![-100.0, 0.0, 100.0],
        queue_nodes: vec![0.0, 100.0, 200.0],
        first_hit_seconds: 14_400,
        uniformization_envelope: 80.0,
        poisson_tail_tolerance: 1e-10,
        moment_tolerance: 1e-9,
        max_uniformization_terms: 24,
        max_states: 1024,
        max_nonzeros: 16_384,
        max_work: 5_000_000,
    }
}

struct ParametricMicrostructureLaw {
    knots: Vec<Date>,
    base_cov: f64,
    jump_prob: f64,
    jump_stock_mult: Option<usize>,
    queue_cancel_col: Option<usize>,
    bad_lot: bool,
    active_lot_jet: bool,
}

impl Default for ParametricMicrostructureLaw {
    fn default() -> Self {
        Self {
            knots: Vec::new(),
            base_cov: 8.0,
            jump_prob: 0.0,
            jump_stock_mult: None,
            queue_cancel_col: None,
            bad_lot: false,
            active_lot_jet: false,
        }
    }
}

impl W17K2Law for ParametricMicrostructureLaw {
    fn coefficient_knots(&self) -> Vec<Date> {
        self.knots.clone()
    }

    fn validate(&self, _coordinates: &[W17Coordinate]) -> Result<(), CbPricingError> {
        Ok(())
    }

    fn coefficients<T: Real>(
        &self,
        state: &W17State<T>,
        x: &[T],
    ) -> Result<W17Coefficients<T>, CbPricingError> {
        let var_s = x.first().copied().unwrap_or_else(|| T::from_f64(25.0));
        let rate = x.get(1).copied().unwrap_or_else(|| T::from_f64(0.03));
        let cov = x
            .get(2)
            .copied()
            .unwrap_or_else(|| T::from_f64(self.base_cov));
        let create_int = x.get(3).copied().unwrap_or_else(|| T::from_f64(0.4));
        let slab_boost = if state.at > sample_date() { 1.25 } else { 1.0 };
        Ok(W17Coefficients {
            stock_drift: T::from_f64(1.2 * slab_boost),
            etf_drift: T::from_f64(0.8 * slab_boost),
            stock_variance: var_s,
            etf_variance: T::from_f64(16.0),
            stock_etf_covariance: cov,
            rate,
            liquidity_oas: T::from_f64(0.01),
            live_hazard: T::from_f64(0.05),
            creation_intensity: create_int * slab_boost,
            redemption_intensity: T::from_f64(0.3),
            bid_fill_intensity: T::from_f64(0.5),
            ask_fill_intensity: T::from_f64(0.4),
            cancel_intensity: T::from_f64(0.6),
            inventory_penalty: T::from_f64(1e-4),
            recovery: T::from_f64(0.40),
        })
    }

    fn jumps<T: Real>(
        &self,
        state: &W17State<T>,
        x: &[T],
    ) -> Result<Vec<W17JumpAtom<T>>, CbPricingError> {
        if self.jump_prob <= 0.0 && self.jump_stock_mult.is_none() {
            return Ok(Vec::new());
        }
        let mult = self
            .jump_stock_mult
            .and_then(|c| x.get(c).copied())
            .unwrap_or_else(|| T::from_f64(1.01));
        Ok(vec![W17JumpAtom {
            probability: T::from_f64(self.jump_prob.max(0.2)),
            stock_multiplier: mult,
            etf_multiplier: T::from_f64(1.005),
            next_phase: state.phase,
        }])
    }

    fn queue_atoms<T: Real>(
        &self,
        state: &W17State<T>,
        x: &[T],
    ) -> Result<Vec<W17QueueAtom<T>>, CbPricingError> {
        let lot = state.lot_size_units as f64;
        let filled = if self.bad_lot {
            T::from_f64(lot * 1.5)
        } else if self.active_lot_jet {
            x.first().copied().unwrap_or_else(|| T::from_f64(lot))
        } else {
            T::from_f64(lot)
        };
        let cancel = self
            .queue_cancel_col
            .and_then(|c| x.get(c).copied())
            .unwrap_or_else(|| T::from_f64(50.0));
        Ok(vec![
            W17QueueAtom {
                probability: T::from_f64(0.5),
                side: W17QueueSide::Creation,
                filled_units: filled,
                cancelled_ahead: cancel,
                next_creation_queue: T::from_f64(0.0),
                next_redemption_queue: T::from_f64(100.0),
                integer_lots: 1,
            },
            W17QueueAtom {
                probability: T::from_f64(0.5),
                side: W17QueueSide::Redemption,
                filled_units: T::from_f64(lot),
                cancelled_ahead: cancel,
                next_creation_queue: T::from_f64(100.0),
                next_redemption_queue: T::from_f64(0.0),
                integer_lots: 1,
            },
        ])
    }
}

#[test]
fn sse_szse_price_cage_and_side_benchmarks() {
    let r = W17PriceCageRule::default();
    let sse = w17_price_cage(W17Venue::Sse, r, 100_000).unwrap();
    let szse = w17_price_cage(W17Venue::Szse, r, 100_000).unwrap();
    assert_eq!(sse, szse);
    assert_eq!(
        sse,
        W17PriceCage {
            lower_ticks: 98_000,
            upper_ticks: 102_000,
        }
    );

    // Minimum-tick floor dominates when ceil(reference * 2%) <= 10.
    let min_floor = w17_price_cage(W17Venue::Sse, r, 400).unwrap();
    assert_eq!(
        min_floor,
        W17PriceCage {
            lower_ticks: 390,
            upper_ticks: 410,
        }
    );

    // Inward integer rounding: ceil(1001 * 0.98) = 981, floor(1001 * 1.02) = 1021.
    let inward = w17_price_cage(W17Venue::Szse, r, 1_001).unwrap();
    assert_eq!(
        inward,
        W17PriceCage {
            lower_ticks: 981,
            upper_ticks: 1_021,
        }
    );

    // SSE ETF continuous-auction price-cage exemption vs SZSE ETF +/-2% cage.
    let etf_rule = W17PriceCageRule {
        security_class: W17SecurityClass::Etf,
        ..r
    };
    let sse_etf = w17_price_cage(W17Venue::Sse, etf_rule, 100_000).unwrap();
    let szse_etf = w17_price_cage(W17Venue::Szse, etf_rule, 100_000).unwrap();
    assert_eq!(sse_etf.lower_ticks, 1);
    assert_eq!(sse_etf.upper_ticks, i64::MAX / 4);
    assert_eq!(szse_etf.lower_ticks, 98_000);
    assert_eq!(szse_etf.upper_ticks, 102_000);

    // Side-specific benchmark cascade: Buy -> ask -> bid -> last; Sell -> bid -> ask -> last.
    let book = W17BenchmarkQuoteTicks {
        best_bid_ticks: 100_000,
        best_ask_ticks: 100_050,
        last_trade_ticks: 100_020,
    };
    assert_eq!(
        w17_side_price_cage(W17Venue::Sse, r, W17OrderSide::Buy, book).unwrap(),
        w17_price_cage(W17Venue::Sse, r, 100_050).unwrap()
    );
    assert_eq!(
        w17_side_price_cage(W17Venue::Sse, r, W17OrderSide::Sell, book).unwrap(),
        w17_price_cage(W17Venue::Sse, r, 100_000).unwrap()
    );
    let no_ask_book = W17BenchmarkQuoteTicks {
        best_bid_ticks: 0,
        best_ask_ticks: 0,
        last_trade_ticks: 100_020,
    };
    assert_eq!(
        w17_side_price_cage(W17Venue::Szse, r, W17OrderSide::Buy, no_ask_book).unwrap(),
        w17_price_cage(W17Venue::Szse, r, 100_020).unwrap()
    );
    assert!(
        w17_side_price_cage(
            W17Venue::Sse,
            r,
            W17OrderSide::Buy,
            W17BenchmarkQuoteTicks {
                best_bid_ticks: 0,
                best_ask_ticks: 0,
                last_trade_ticks: 0,
            }
        )
        .is_err()
    );

    // Invalid rule, overflow, and nonpositive lower boundary rejected.
    assert!(w17_price_cage(W17Venue::Sse, r, 0).is_err());
    assert!(w17_price_cage(W17Venue::Sse, r, 8).is_err());
    assert!(w17_price_cage(W17Venue::Sse, r, i64::MAX).is_err());
    assert!(
        w17_price_cage(
            W17Venue::Sse,
            W17PriceCageRule {
                minimum_ticks: -1,
                ..r
            },
            100_000
        )
        .is_err()
    );
    assert!(
        w17_price_cage(
            W17Venue::Sse,
            W17PriceCageRule {
                percent_bps: 10_001,
                ..r
            },
            100_000
        )
        .is_err()
    );
}

#[test]
fn market_maker_quote_band_skew_clip_and_lane_specific_ties() {
    let rule = W17PriceCageRule::default();
    let params = W17MarketMakerParams {
        half_spread_ticks: 5.0,
        inventory_skew_ticks: -250.0,
        inventory_skew_size: 0.5,
        inventory_min: -12.0,
        inventory_max: 12.0,
        quote_size: 4.0,
        cancel_rate: 0.2,
        fill_rate: 0.3,
    };

    // Interior smooth quote with Dual lane 3 seeded: no ties.
    let inv_smooth = Dual::<32>::variable(2.0, 3);
    let smooth = w17_market_maker_quote_band(W17Venue::Sse, rule, 100_000, inv_smooth, params)
        .expect("smooth quote");
    assert!(!smooth.branch_tie);
    assert_eq!(smooth.tied_lanes, 0);
    assert!(smooth.tie_reasons.is_empty());
    assert!((smooth.bid_size.val() - 3.0).abs() < 1e-14);
    assert!((smooth.ask_size.val() - 5.0).abs() < 1e-14);
    assert!((smooth.bid_ticks.d[3] - (-250.0)).abs() < 1e-14);

    // Bid size hits zero at inventory = +8.0 on lane 5 -> lane-specific tied_lanes = 1 << 5.
    let inv_size_tie = Dual::<32>::variable(8.0, 5);
    let size_tie = w17_market_maker_quote_band(W17Venue::Sse, rule, 100_000, inv_size_tie, params)
        .expect("size tie quote");
    assert!(size_tie.branch_tie);
    assert_eq!(size_tie.tied_lanes, 1u64 << 5);
    assert!(
        size_tie
            .tie_reasons
            .contains(&W17DerivativeReason::QuoteTie)
    );
    assert_eq!(size_tie.bid_size.val(), 0.0);

    // Lower cage clip at inventory = +10.0 (mid = 97_500 < 98_000 lower cage) on lane 7.
    let inv_clip = Dual::<32>::variable(10.0, 7);
    let clipped = w17_market_maker_quote_band(W17Venue::Sse, rule, 100_000, inv_clip, params)
        .expect("clipped quote");
    assert_eq!(clipped.bid_ticks.val(), 98_000.0);
    assert_eq!(clipped.ask_ticks.val(), 98_000.0);
    assert!(clipped.branch_tie);
    assert_eq!(clipped.tied_lanes, 1u64 << 7);
    assert!(clipped.tie_reasons.contains(&W17DerivativeReason::CageTie));
    assert!(clipped.tie_reasons.contains(&W17DerivativeReason::QuoteTie));

    assert!(w17_market_maker_quote_band(W17Venue::Sse, rule, 100_000, 15.0_f64, params).is_err());
}

#[test]
fn integer_lot_creation_redemption_queue_validation_and_conservation() {
    let market = sample_market(100.0, 0.20, 0.03);
    let initial = sample_initial();
    let numerics = sample_numerics();
    let coords = vec![
        W17Coordinate {
            name: "var_s".into(),
            value: 25.0,
            bounds: (0.0, 100.0),
        },
        W17Coordinate {
            name: "cancel_ahead".into(),
            value: 100.0,
            bounds: (0.0, 200.0),
        },
    ];

    // Fractional lot is rejected.
    let bad_law = ParametricMicrostructureLaw {
        bad_lot: true,
        ..Default::default()
    };
    let bad_problem = W17K2Problem {
        market: &market,
        venue: W17Venue::Sse,
        rule: W17PriceCageRule::default(),
        initial: &initial,
        coordinates: &coords,
        numerics: &numerics,
        law: &bad_law,
    };
    assert!(matches!(
        prepare_w17_k2(&bad_problem),
        Err(CbPricingError::InvalidInput(_))
    ));

    // Active AD lane on discrete filled_units is rejected during tangent evaluation.
    let jet_lot_law = ParametricMicrostructureLaw {
        active_lot_jet: true,
        ..Default::default()
    };
    let jet_lot_coords = vec![W17Coordinate {
        name: "lot_units".into(),
        value: 100.0,
        bounds: (50.0, 150.0),
    }];
    let jet_lot_problem = W17K2Problem {
        market: &market,
        venue: W17Venue::Sse,
        rule: W17PriceCageRule::default(),
        initial: &initial,
        coordinates: &jet_lot_coords,
        numerics: &numerics,
        law: &jet_lot_law,
    };
    let prep_jet = prepare_w17_k2(&jet_lot_problem).unwrap();
    let mut work = W17Work::default();
    assert!(matches!(
        price_w17_k2_with_tangents(&jet_lot_problem, &prep_jet, &[0], &mut work),
        Err(CbPricingError::InvalidInput(_))
    ));

    // Valid integer-lot Creation + Redemption atoms conserve mass and detect QueueExhaustion at q == cancelled_ahead.
    let queue_law = ParametricMicrostructureLaw {
        queue_cancel_col: Some(1),
        ..Default::default()
    };
    let problem = W17K2Problem {
        market: &market,
        venue: W17Venue::Sse,
        rule: W17PriceCageRule::default(),
        initial: &initial,
        coordinates: &coords,
        numerics: &numerics,
        law: &queue_law,
    };
    let prepared = prepare_w17_k2(&problem).unwrap();
    let mut work = W17Work::default();
    let report = price_w17_k2_with_tangents(&problem, &prepared, &[0, 1], &mut work).unwrap();
    assert!(report.diagnostics.max_queue_mass_error < 1e-14);
    assert_eq!(
        report.sensitivities[0].reasons,
        vec![W17DerivativeReason::Smooth]
    );
    assert!(
        report.sensitivities[1]
            .reasons
            .contains(&W17DerivativeReason::QueueExhaustion)
    );
    assert!(report.sensitivities[1].derivative.is_none());
    assert!(report.sensitivities[1].left.is_some());
    assert!(report.sensitivities[1].right.is_some());
}

#[test]
fn forward_mass_and_joint_moments_conserved_without_discount() {
    let market = sample_market(100.0, 0.25, 0.03);
    let initial = sample_initial();
    let numerics = sample_numerics();
    let coords = vec![W17Coordinate {
        name: "var_s".into(),
        value: 25.0,
        bounds: (0.0, 100.0),
    }];
    let law = ParametricMicrostructureLaw::default();
    let problem = W17K2Problem {
        market: &market,
        venue: W17Venue::Sse,
        rule: W17PriceCageRule::default(),
        initial: &initial,
        coordinates: &coords,
        numerics: &numerics,
        law: &law,
    };
    let prepared = prepare_w17_k2(&problem).unwrap();
    let mut work = W17Work::default();
    let (_, mut g0) = w17_k2_generator(&problem, &prepared, &[25.0_f64], 0, &mut work).unwrap();

    // Forward step ignores discount_rate and recovery completely while conserving live + default mass == 1.
    let live = g0.off_diagonal.len();
    let center = (((2 * 5 + 2) * 3) + 1) * 3 + 1;
    let mut m0 = vec![0.0; live + 1];
    m0[center] = 1.0;
    g0.discount_rate.fill(0.0);
    g0.recovery.fill(0.0);
    let p_zero_disc = w17_probability_step(&g0, &m0, 1.0 / 252.0, 80.0, 24).unwrap();

    let mut g_high_disc = g0.clone();
    g_high_disc.discount_rate.fill(12.5);
    g_high_disc.recovery.fill(0.95);
    let p_high_disc = w17_probability_step(&g_high_disc, &m0, 1.0 / 252.0, 80.0, 24).unwrap();
    assert_eq!(p_zero_disc, p_high_disc);
    let total_mass: f64 = p_zero_disc.iter().sum();
    assert!((total_mass - 1.0).abs() < 1e-14);

    let report = price_w17_k2_with_tangents(&problem, &prepared, &[0], &mut work).unwrap();
    assert!(report.diagnostics.max_probability_mass_error < 1e-13);
    assert!(report.diagnostics.max_stock_moment_error < 1e-13);
    assert!(report.diagnostics.max_etf_moment_error < 1e-13);
    assert!(report.diagnostics.max_cross_moment_error < 1e-13);
}

#[test]
fn backward_constant_claim_recovery_series_and_kolmogorov_duality() {
    // 1. Constant-claim survival + continuous recovery oracle:
    //    exp(-0.17) + 0.04 * (1 - exp(-0.17)) / 0.17 = 0.8804495656325287...
    let g_const = W17SparseGenerator {
        off_diagonal: vec![
            vec![(1, 0.35), (2, 0.15)],
            vec![(2, 0.25)],
            vec![(0, 0.40), (1, 0.10)],
        ],
        default_hazard: vec![0.10, 0.10, 0.10],
        discount_rate: vec![0.05 + 0.02; 3],
        recovery: vec![0.40; 3],
    };
    let val_const = w17_valuation_step(&g_const, &[1.0, 1.0, 1.0], 1.0, 2.0, 40).unwrap();
    let oracle = 0.880_449_565_632_528_7_f64;
    for v in &val_const {
        assert!((v - oracle).abs() < 1e-14, "{v} != {oracle}");
    }

    // 2. Asymmetric-generator non-constant-claim Kolmogorov forward-backward duality:
    //    <mass_0_live, val_0> == <mass_dt_live, terminal> for hazard == 0 and hazard > 0.
    let terminal = [100.0, 130.0, 85.0];
    let mass_0 = [0.55, 0.30, 0.15, 0.0];
    for hazards in [[0.0, 0.0, 0.0], [0.12, 0.05, 0.20]] {
        let g = W17SparseGenerator {
            off_diagonal: vec![
                vec![(1, 0.35), (2, 0.15)],
                vec![(2, 0.25)],
                vec![(0, 0.40), (1, 0.10)],
            ],
            default_hazard: hazards.to_vec(),
            discount_rate: vec![0.0; 3],
            recovery: vec![0.0; 3],
        };
        let mass_dt = w17_probability_step(&g, &mass_0, 0.25, 2.0, 36).unwrap();
        let val_0 = w17_valuation_step(&g, &terminal, 0.25, 2.0, 36).unwrap();
        let lhs: f64 = mass_0[..3].iter().zip(&val_0).map(|(m, v)| m * v).sum();
        let rhs: f64 = mass_dt[..3].iter().zip(&terminal).map(|(m, v)| m * v).sum();
        assert!(
            (lhs - rhs).abs() < 1e-13,
            "duality mismatch: {lhs} != {rhs}"
        );
    }

    // 3. Dual2 second-order continuity and exactness across k = r + h == 0.
    let h = 0.10_f64;
    let rec = 0.40_f64;
    let dt = 1.0_f64;
    for delta in [0.0, 1e-7, -1e-7, 5e-4, -5e-4] {
        let r = Dual2::<1>::variable(-h + delta, 0);
        let g = W17SparseGenerator {
            off_diagonal: vec![vec![]],
            default_hazard: vec![Dual2::from_value(h)],
            discount_rate: vec![r],
            recovery: vec![Dual2::from_value(rec)],
        };
        let out = w17_valuation_step(&g, &[Dual2::one()], dt, 1.0, 32).unwrap()[0];
        // Survival over dt=1 with hazard h is exp(-h), multiplied by exp(-r) gives exp(-(r+h)) = exp(-delta).
        let mut i0 = 0.0;
        let mut i1 = 0.0;
        let mut i2 = 0.0;
        let mut p = 1.0;
        let mut fact = 1.0;
        for m in 0..=16 {
            fact *= (m + 1) as f64;
            let sign = if m % 2 == 0 { 1.0 } else { -1.0 };
            i0 += sign * p / fact;
            if m >= 1 {
                i1 += sign * f64::from(m) * delta.powi(m - 1) / fact;
            }
            if m >= 2 {
                i2 += sign * f64::from(m) * f64::from(m - 1) * delta.powi(m - 2) / fact;
            }
            p *= delta;
        }
        let surv_disc = (-delta).exp();
        let exact_v = surv_disc + h * rec * i0;
        let exact_d1 = -surv_disc + h * rec * i1;
        let exact_d2 = surv_disc + h * rec * i2;
        assert!((out.val - exact_v).abs() < 1e-14);
        assert!((out.d1[0] - exact_d1).abs() < 1e-14);
        assert!((out.d2[0][0] - exact_d2).abs() < 1e-14);
    }
}

#[test]
fn non_psd_and_infeasible_stencil_rejected_without_clipping_and_cage_flux() {
    let market = sample_market(100.0, 0.25, 0.03);
    let initial = sample_initial();
    let numerics = sample_numerics();

    // Non-PSD covariance (cov = 21 > sqrt(25 * 16) = 20) rejected with Solver.
    let non_psd_law = ParametricMicrostructureLaw {
        base_cov: 21.0,
        ..Default::default()
    };
    let non_psd_problem = W17K2Problem {
        market: &market,
        venue: W17Venue::Sse,
        rule: W17PriceCageRule::default(),
        initial: &initial,
        coordinates: &[],
        numerics: &numerics,
        law: &non_psd_law,
    };
    assert!(matches!(
        prepare_w17_k2(&non_psd_problem),
        Err(CbPricingError::Solver(_))
    ));

    // PSD covariance (cov = 19 <= 20) on coarse mismatched aspect-ratio grid where
    // 9-point diagonal variance exceeds stock_variance -> rejected without clipping!
    let coarse_numerics = W17Numerics {
        stock_nodes: vec![90.0, 100.0, 110.0],
        etf_nodes: vec![99.0, 100.0, 101.0],
        ..numerics.clone()
    };
    let high_corr_law = ParametricMicrostructureLaw {
        base_cov: 19.0,
        ..Default::default()
    };
    let infeasible_problem = W17K2Problem {
        market: &market,
        venue: W17Venue::Sse,
        rule: W17PriceCageRule::default(),
        initial: &initial,
        coordinates: &[],
        numerics: &coarse_numerics,
        law: &high_corr_law,
    };
    assert!(matches!(
        prepare_w17_k2(&infeasible_problem),
        Err(CbPricingError::Solver(_))
    ));

    // Jump exceeding +2% price cage projects to cage boundary and reports removed first-moment flux.
    let cage_jump_law = ParametricMicrostructureLaw {
        base_cov: 2.0,
        jump_prob: 0.4,
        jump_stock_mult: Some(1),
        ..Default::default()
    };
    let coords = vec![
        W17Coordinate {
            name: "var_s".into(),
            value: 25.0,
            bounds: (10.0, 60.0),
        },
        W17Coordinate {
            name: "jump_mult".into(),
            value: 1.04,
            bounds: (0.95, 1.06),
        },
    ];
    let cage_problem = W17K2Problem {
        market: &market,
        venue: W17Venue::Szse,
        rule: W17PriceCageRule::default(),
        initial: &initial,
        coordinates: &coords,
        numerics: &numerics,
        law: &cage_jump_law,
    };
    let prep_cage = prepare_w17_k2(&cage_problem).unwrap();
    let mut work = W17Work::default();
    let rep = price_w17_k2_with_tangents(&cage_problem, &prep_cage, &[1], &mut work).unwrap();
    assert!(rep.diagnostics.cage_effect > 0.5);
    assert!(
        rep.diagnostics
            .encountered_boundaries
            .contains(&W17DerivativeReason::CageTie)
    );

    // Negative initial stock/cash rejected.
    let mut neg_initial = initial;
    neg_initial.cash = -1.0;
    let neg_problem = W17K2Problem {
        market: &market,
        venue: W17Venue::Sse,
        rule: W17PriceCageRule::default(),
        initial: &neg_initial,
        coordinates: &coords,
        numerics: &numerics,
        law: &cage_jump_law,
    };
    assert!(prepare_w17_k2(&neg_problem).is_err());
}

#[test]
fn dual_tangents_and_dual2_hessian_match_central_fd_and_reject_ties() {
    let market = sample_market(100.0, 0.25, 0.03);
    let initial = sample_initial();
    let numerics = sample_numerics();
    let coords = vec![
        W17Coordinate {
            name: "var_s".into(),
            value: 25.0,
            bounds: (0.0, 60.0),
        },
        W17Coordinate {
            name: "rate".into(),
            value: 0.03,
            bounds: (-0.02, 0.15),
        },
        W17Coordinate {
            name: "cov".into(),
            value: 6.0,
            bounds: (0.0, 12.0),
        },
        W17Coordinate {
            name: "create_intensity".into(),
            value: 0.4,
            bounds: (0.0, 2.0),
        },
    ];
    let law = ParametricMicrostructureLaw::default();
    let problem = W17K2Problem {
        market: &market,
        venue: W17Venue::Sse,
        rule: W17PriceCageRule::default(),
        initial: &initial,
        coordinates: &coords,
        numerics: &numerics,
        law: &law,
    };
    let prepared = prepare_w17_k2(&problem).unwrap();
    let mut work = W17Work::default();
    let report = price_w17_k2_with_tangents(&problem, &prepared, &[0, 1, 2, 3], &mut work).unwrap();

    let x_d2 = [
        Dual2::<4>::variable(25.0, 0),
        Dual2::<4>::variable(0.03, 1),
        Dual2::<4>::variable(6.0, 2),
        Dual2::<4>::variable(0.4, 3),
    ];
    let jet2 = evaluate_w17_k2_second_order(&problem, &prepared, &x_d2, &mut work).unwrap();
    assert!((report.value - jet2.val).abs() < 1e-13);

    let eval_scalar = |vals: [f64; 4]| -> f64 {
        let x0 = vals.map(Dual2::<0>::from_value);
        let mut w = W17Work::default();
        evaluate_w17_k2_second_order(&problem, &prepared, &x0, &mut w)
            .unwrap()
            .val
    };
    let base = [25.0, 0.03, 6.0, 0.4];
    let steps1 = [1e-4, 1e-5, 1e-4, 1e-4];
    let steps2 = [1e-2, 1e-3, 1e-2, 1e-3];
    for i in 0..4 {
        let mut p1 = base;
        let mut m1 = base;
        p1[i] += steps1[i];
        m1[i] -= steps1[i];
        let fd1 = (eval_scalar(p1) - eval_scalar(m1)) / (2.0 * steps1[i]);
        let d_dual = report.sensitivities[i].derivative.unwrap();
        assert!((d_dual - jet2.d1[i]).abs() < 1e-13);
        assert!((d_dual - fd1).abs() < 1e-7, "col {i}: {d_dual} vs {fd1}");

        let mut p2 = base;
        let mut m2 = base;
        p2[i] += steps2[i];
        m2[i] -= steps2[i];
        let f0 = jet2.val;
        let fd2_ii = (eval_scalar(p2) - 2.0 * f0 + eval_scalar(m2)) / (steps2[i] * steps2[i]);
        assert!(
            (jet2.d2[i][i] - fd2_ii).abs() < 1e-6 * (1.0 + fd2_ii.abs()),
            "diag {i}: {} vs {fd2_ii}",
            jet2.d2[i][i]
        );
    }
    // Mixed partial d2[1][3] (rate x creation_intensity) vs 4-point central FD.
    {
        let (i, j) = (1, 3);
        let (hi, hj) = (steps2[i], steps2[j]);
        let mut pp = base;
        let mut pm = base;
        let mut mp = base;
        let mut mm = base;
        pp[i] += hi;
        pp[j] += hj;
        pm[i] += hi;
        pm[j] -= hj;
        mp[i] -= hi;
        mp[j] += hj;
        mm[i] -= hi;
        mm[j] -= hj;
        let fd_mix = (eval_scalar(pp) - eval_scalar(pm) - eval_scalar(mp) + eval_scalar(mm))
            / (4.0 * hi * hj);
        assert!((jet2.d2[i][j] - jet2.d2[j][i]).abs() < 1e-15);
        assert!((jet2.d2[i][j] - fd_mix).abs() < 1e-5);
    }

    // Zero-volatility and zero-intensity tangent evaluation remains finite and exact on frozen support.
    let zero_coords = vec![
        W17Coordinate {
            name: "var_s".into(),
            value: 0.0,
            bounds: (0.0, 60.0),
        },
        W17Coordinate {
            name: "rate".into(),
            value: 0.03,
            bounds: (-0.02, 0.15),
        },
        W17Coordinate {
            name: "cov".into(),
            value: 0.0,
            bounds: (0.0, 12.0),
        },
        W17Coordinate {
            name: "create_intensity".into(),
            value: 0.0,
            bounds: (0.0, 2.0),
        },
    ];
    let mut zero_drift_law = ParametricMicrostructureLaw {
        base_cov: 0.0,
        ..Default::default()
    };
    struct ZeroDriftLaw;
    impl W17K2Law for ZeroDriftLaw {
        fn validate(&self, _: &[W17Coordinate]) -> Result<(), CbPricingError> {
            Ok(())
        }
        fn coefficients<T: Real>(
            &self,
            _: &W17State<T>,
            x: &[T],
        ) -> Result<W17Coefficients<T>, CbPricingError> {
            Ok(W17Coefficients {
                stock_drift: T::zero(),
                etf_drift: T::zero(),
                stock_variance: x[0],
                etf_variance: T::from_f64(4.0),
                stock_etf_covariance: T::zero(),
                rate: x[1],
                liquidity_oas: T::zero(),
                live_hazard: T::from_f64(0.02),
                creation_intensity: x[3],
                redemption_intensity: T::zero(),
                bid_fill_intensity: T::zero(),
                ask_fill_intensity: T::zero(),
                cancel_intensity: T::zero(),
                inventory_penalty: T::zero(),
                recovery: T::from_f64(0.4),
            })
        }
        fn jumps<T: Real>(
            &self,
            _: &W17State<T>,
            _: &[T],
        ) -> Result<Vec<W17JumpAtom<T>>, CbPricingError> {
            Ok(Vec::new())
        }
        fn queue_atoms<T: Real>(
            &self,
            _: &W17State<T>,
            _: &[T],
        ) -> Result<Vec<W17QueueAtom<T>>, CbPricingError> {
            Ok(Vec::new())
        }
    }
    let _ = &mut zero_drift_law;
    let zero_problem = W17K2Problem {
        market: &market,
        venue: W17Venue::Sse,
        rule: W17PriceCageRule::default(),
        initial: &initial,
        coordinates: &zero_coords,
        numerics: &numerics,
        law: &ZeroDriftLaw,
    };
    let zero_prep = prepare_w17_k2(&zero_problem).unwrap();
    let zero_rep =
        price_w17_k2_with_tangents(&zero_problem, &zero_prep, &[0, 3], &mut work).unwrap();
    assert!(zero_rep.sensitivities[0].derivative.unwrap().is_finite());
    assert!(zero_rep.sensitivities[1].derivative.unwrap().is_finite());

    // Nonsmooth cage tie at stock_multiplier == 1.02 (100 * 1.02 == 102 upper cage) is rejected by Dual2.
    let tie_law = ParametricMicrostructureLaw {
        base_cov: 2.0,
        jump_prob: 0.3,
        jump_stock_mult: Some(1),
        ..Default::default()
    };
    let tie_coords = vec![
        W17Coordinate {
            name: "var_s".into(),
            value: 25.0,
            bounds: (10.0, 60.0),
        },
        W17Coordinate {
            name: "jump_mult".into(),
            value: 1.02,
            bounds: (0.98, 1.05),
        },
    ];
    let tie_problem = W17K2Problem {
        market: &market,
        venue: W17Venue::Szse,
        rule: W17PriceCageRule::default(),
        initial: &initial,
        coordinates: &tie_coords,
        numerics: &numerics,
        law: &tie_law,
    };
    let tie_prep = prepare_w17_k2(&tie_problem).unwrap();
    let tie_rep = price_w17_k2_with_tangents(&tie_problem, &tie_prep, &[1], &mut work).unwrap();
    assert!(tie_rep.sensitivities[0].derivative.is_none());
    assert!(tie_rep.sensitivities[0].left.unwrap() > tie_rep.sensitivities[0].right.unwrap());
    assert!(
        evaluate_w17_k2_second_order(
            &tie_problem,
            &tie_prep,
            &[Dual2::<1>::from_value(25.0), Dual2::<1>::variable(1.02, 0)],
            &mut work
        )
        .is_err()
    );
}

#[test]
fn frozen_topology_invariance_and_immutable_work_limits() {
    let market = sample_market(100.0, 0.25, 0.03);
    let initial = sample_initial();
    let numerics = sample_numerics();
    let coords = vec![
        W17Coordinate {
            name: "var_s".into(),
            value: 25.0,
            bounds: (10.0, 50.0),
        },
        W17Coordinate {
            name: "rate".into(),
            value: 0.03,
            bounds: (0.0, 0.10),
        },
        W17Coordinate {
            name: "cov".into(),
            value: 6.0,
            bounds: (-8.0, 8.0),
        },
        W17Coordinate {
            name: "create_intensity".into(),
            value: 0.4,
            bounds: (0.0, 2.0),
        },
    ];
    let law = ParametricMicrostructureLaw::default();
    let problem = W17K2Problem {
        market: &market,
        venue: W17Venue::Sse,
        rule: W17PriceCageRule::default(),
        initial: &initial,
        coordinates: &coords,
        numerics: &numerics,
        law: &law,
    };
    let prepared = prepare_w17_k2(&problem).unwrap();
    let mut work = W17Work::default();
    let (_, g_base) =
        w17_k2_generator(&problem, &prepared, &[25.0, 0.03, 6.0, 0.4], 0, &mut work).unwrap();
    let base_pattern: Vec<Vec<usize>> = g_base
        .off_diagonal
        .iter()
        .map(|r| r.iter().map(|&(j, _)| j).collect())
        .collect();

    for trial in [
        [10.0, 0.0, 0.0, 0.0],
        [45.0, 0.09, 8.0, 1.8],
        [30.0, 0.05, -6.0, 0.9],
    ] {
        let prev_slabs = work.slabs();
        let prev_products = work.sparse_products();
        let (_, g_trial) = w17_k2_generator(&problem, &prepared, &trial, 0, &mut work).unwrap();
        let pattern: Vec<Vec<usize>> = g_trial
            .off_diagonal
            .iter()
            .map(|r| r.iter().map(|&(j, _)| j).collect())
            .collect();
        assert_eq!(pattern, base_pattern);
        assert!(work.slabs() > prev_slabs);
        assert!(work.sparse_products() > prev_products);
        assert_eq!(work.peak_states(), 225);
    }

    // Resource limits deterministically reject oversized state, nonzero, envelope, and work budgets.
    let tiny_states = W17Numerics {
        max_states: 10,
        ..numerics.clone()
    };
    assert!(matches!(
        prepare_w17_k2(&W17K2Problem {
            numerics: &tiny_states,
            ..problem
        }),
        Err(CbPricingError::ResourceLimit(_))
    ));

    let tiny_nonzeros = W17Numerics {
        max_nonzeros: 5,
        ..numerics.clone()
    };
    assert!(matches!(
        prepare_w17_k2(&W17K2Problem {
            numerics: &tiny_nonzeros,
            ..problem
        }),
        Err(CbPricingError::ResourceLimit(_))
    ));

    let tiny_env = W17Numerics {
        uniformization_envelope: 0.5,
        ..numerics.clone()
    };
    assert!(matches!(
        prepare_w17_k2(&W17K2Problem {
            numerics: &tiny_env,
            ..problem
        }),
        Err(CbPricingError::ResourceLimit(_))
    ));

    let tiny_work_num = W17Numerics {
        max_work: 2,
        ..numerics.clone()
    };
    let tiny_work_prob = W17K2Problem {
        numerics: &tiny_work_num,
        ..problem
    };
    let prep_tiny = prepare_w17_k2(&tiny_work_prob).unwrap();
    let mut w_lim = W17Work::default();
    assert!(matches!(
        price_w17_k2_with_tangents(&tiny_work_prob, &prep_tiny, &[0], &mut w_lim),
        Err(CbPricingError::ResourceLimit(_))
    ));
    assert!(w_lim.slabs() >= 1);
}

#[test]
fn multi_slab_continuous_auction_mm_and_etf_arbitrage_session() {
    let market = sample_market(100.0, 0.22, 0.025);
    let mut initial = sample_initial();
    // Positive ETF NAV premium over constituent basket + cash substitution creates creation-arb uplift.
    initial.etf_nav = 101.0;
    initial.stock = 99.0;
    initial.maker_inventory = 0.0;

    let mut numerics = sample_numerics();
    numerics.first_hit_seconds = 28_800; // Two 4-hour trading sessions

    let second_session = Date::from_ymd(2025, 6, 17).unwrap();
    let law = ParametricMicrostructureLaw {
        knots: vec![second_session],
        jump_prob: 0.15,
        ..Default::default()
    };

    let low_arb_coords = vec![
        W17Coordinate {
            name: "var_s".into(),
            value: 25.0,
            bounds: (5.0, 60.0),
        },
        W17Coordinate {
            name: "rate".into(),
            value: 0.025,
            bounds: (0.0, 0.10),
        },
        W17Coordinate {
            name: "cov".into(),
            value: 6.0,
            bounds: (0.0, 12.0),
        },
        W17Coordinate {
            name: "create_intensity".into(),
            value: 0.1,
            bounds: (0.0, 3.0),
        },
    ];
    let mut high_arb_coords = low_arb_coords.clone();
    high_arb_coords[3].value = 1.8;

    let low_problem = W17K2Problem {
        market: &market,
        venue: W17Venue::Sse,
        rule: W17PriceCageRule::default(),
        initial: &initial,
        coordinates: &low_arb_coords,
        numerics: &numerics,
        law: &law,
    };
    let high_problem = W17K2Problem {
        coordinates: &high_arb_coords,
        ..low_problem
    };

    let prep_low = prepare_w17_k2(&low_problem).unwrap();
    let prep_high = prepare_w17_k2(&high_problem).unwrap();
    let mut work_low = W17Work::default();
    let mut work_high = W17Work::default();
    let rep_low =
        price_w17_k2_with_tangents(&low_problem, &prep_low, &[0, 1, 2, 3], &mut work_low).unwrap();
    let rep_high =
        price_w17_k2_with_tangents(&high_problem, &prep_high, &[0, 1, 2, 3], &mut work_high)
            .unwrap();

    assert_eq!(work_low.slabs(), 2);
    assert_eq!(work_high.slabs(), 2);
    assert!(rep_low.cash_component >= 0.0 && rep_low.cash_component <= rep_low.value);
    assert!(rep_low.diagnostics.max_probability_mass_error < 1e-13);
    assert!(rep_low.diagnostics.max_stock_moment_error < 1e-12);
    assert!(rep_low.diagnostics.max_etf_moment_error < 1e-12);
    assert!(rep_low.diagnostics.max_cross_moment_error < 1e-12);
    assert!(rep_low.diagnostics.poisson_tail_bound < numerics.poisson_tail_tolerance);
    // Higher creation intensity on a positive ETF premium state yields strictly higher portfolio value.
    assert!(rep_high.value > rep_low.value);
    assert!(rep_low.sensitivities[3].derivative.unwrap() > 0.0);
}

#[test]
fn inhomogeneous_feynman_kac_exact_and_poisson_tail_tolerance_enforced() {
    // Two-state chain with spatially varying r, h, R does not commute with L.
    // Exact ODE solution for q_{01}=2, h=[0, 0.5], r=[0.01, 0.20], R=[0, 0.80], dt=1.0:
    //   V1(tau) = V1(0)*e^{-0.7 tau} + (4/7)*(1 - e^{-0.7 tau})
    //   V0(1)   = V0(0)*e^{-2.01} + 2 * int_0^1 e^{-2.01(1-tau)} V1(tau) dtau
    let g = W17SparseGenerator {
        off_diagonal: vec![vec![(1, 2.0_f64)], vec![]],
        default_hazard: vec![0.0, 0.5],
        discount_rate: vec![0.01, 0.20],
        recovery: vec![0.0, 0.80],
    };
    let e0 = (-2.01_f64).exp();
    let e1 = (-0.7_f64).exp();
    let v1_zero = (4.0 / 7.0) * (1.0 - e1);
    let v0_zero = (8.0 / 7.0) * ((1.0 - e0) / 2.01 - (e1 - e0) / 1.31);
    let out_zero = w17_valuation_step(&g, &[0.0, 0.0], 1.0, 3.0, 32).unwrap();
    assert!(
        (out_zero[0] - v0_zero).abs() < 1e-12,
        "{} != {v0_zero}",
        out_zero[0]
    );
    assert!(
        (out_zero[1] - v1_zero).abs() < 1e-12,
        "{} != {v1_zero}",
        out_zero[1]
    );

    let v1_one = e1 + v1_zero;
    let v0_one = e0 + (8.0 / 7.0) * (1.0 - e0) / 2.01 + (6.0 / 7.0) * (e1 - e0) / 1.31;
    let out_one = w17_valuation_step(&g, &[1.0, 1.0], 1.0, 3.0, 32).unwrap();
    assert!(
        (out_one[0] - v0_one).abs() < 1e-12,
        "{} != {v0_one}",
        out_one[0]
    );
    assert!(
        (out_one[1] - v1_one).abs() < 1e-12,
        "{} != {v1_one}",
        out_one[1]
    );

    // Dual<1> sensitivity wrt state-1 recovery matches exact analytic derivative.
    let g_ad = W17SparseGenerator {
        off_diagonal: vec![vec![(1, Dual::<1>::from_value(2.0))], vec![]],
        default_hazard: vec![Dual::from_value(0.0), Dual::from_value(0.5)],
        discount_rate: vec![Dual::from_value(0.01), Dual::from_value(0.20)],
        recovery: vec![Dual::from_value(0.0), Dual::variable(0.80, 0)],
    };
    let out_ad = w17_valuation_step(&g_ad, &[Dual::zero(), Dual::zero()], 1.0, 3.0, 32).unwrap();
    assert!((out_ad[0].d[0] - v0_zero / 0.80).abs() < 1e-12);

    // poisson_tail_tolerance >= 1.0 is rejected and tail_bound > tolerance fails.
    let market = sample_market(100.0, 0.25, 0.03);
    let initial = sample_initial();
    let law = ParametricMicrostructureLaw::default();
    let coords = vec![W17Coordinate {
        name: "var_s".into(),
        value: 25.0,
        bounds: (0.0, 100.0),
    }];
    let bad_tol = W17Numerics {
        poisson_tail_tolerance: 1.0,
        ..sample_numerics()
    };
    assert!(matches!(
        prepare_w17_k2(&W17K2Problem {
            market: &market,
            venue: W17Venue::Sse,
            rule: W17PriceCageRule::default(),
            initial: &initial,
            coordinates: &coords,
            numerics: &bad_tol,
            law: &law,
        }),
        Err(CbPricingError::InvalidRequest(_))
    ));

    let tight_terms = W17Numerics {
        max_uniformization_terms: 2,
        poisson_tail_tolerance: 1e-6,
        ..sample_numerics()
    };
    assert!(matches!(
        prepare_w17_k2(&W17K2Problem {
            market: &market,
            venue: W17Venue::Sse,
            rule: W17PriceCageRule::default(),
            initial: &initial,
            coordinates: &coords,
            numerics: &tight_terms,
            law: &law,
        }),
        Err(CbPricingError::Solver(_))
    ));

    // Verify exact poisson_tail_bound matches 1 - (1 + lambda) * exp(-lambda) for terms == 2.
    let exact_terms_num = W17Numerics {
        max_uniformization_terms: 2,
        poisson_tail_tolerance: 0.2,
        ..sample_numerics()
    };
    let exact_prob = W17K2Problem {
        market: &market,
        venue: W17Venue::Sse,
        rule: W17PriceCageRule::default(),
        initial: &initial,
        coordinates: &coords,
        numerics: &exact_terms_num,
        law: &law,
    };
    let prep = prepare_w17_k2(&exact_prob).unwrap();
    let mut work = W17Work::default();
    let rep = price_w17_k2_with_tangents(&exact_prob, &prep, &[0], &mut work).unwrap();
    let lambda = exact_terms_num.uniformization_envelope * (1.0 / 252.0);
    let exact_tail = 1.0 - (1.0 + lambda) * (-lambda).exp();
    assert!(
        (rep.diagnostics.poisson_tail_bound - exact_tail).abs() < 1e-14,
        "poisson_tail_bound {} != exact {exact_tail}",
        rep.diagnostics.poisson_tail_bound
    );
}

#[test]
fn w17_poisson_probabilities_survive_underflow_and_resolve_tiny_final_mass() {
    // Every event changes parity. Large elapsed intensity is half even and half odd.
    let g = W17SparseGenerator {
        off_diagonal: vec![vec![(1, 1.0)], vec![(0, 1.0)]],
        default_hazard: vec![0.0; 2],
        discount_rate: vec![0.0; 2],
        recovery: vec![0.0; 2],
    };
    let mass = w17_probability_step(&g, &[1.0, 0.0, 0.0], 1000.0, 1.0, 1400).unwrap();
    assert!(
        (mass[0] - 0.5).abs() < 1e-13 && (mass[1] - 0.5).abs() < 1e-13,
        "{mass:?}"
    );
    assert_eq!(mass[2], 0.0);
    assert!(w17_probability_step(&g, &[1.0, 0.0, 0.0], f64::MAX, 2.0, 12).is_err());
}

#[test]
fn w17_final_markov_power_absorbs_all_later_poisson_terms() {
    let g = W17SparseGenerator {
        off_diagonal: (0..=6)
            .map(|i| if i == 6 { vec![] } else { vec![(i + 1, 1.0)] })
            .collect(),
        default_hazard: vec![0.0; 7],
        discount_rate: vec![0.0; 7],
        recovery: vec![0.0; 7],
    };
    let mut m = [0.0; 8];
    m[0] = 1.0;
    let dt = 1e-4_f64;
    let mass = w17_probability_step(&g, &m, dt, 1.0, 7).unwrap();
    let mut v = [0.0; 7];
    v[6] = 1.0;
    let value = w17_valuation_step(&g, &v, dt, 1.0, 7).unwrap();
    let mut term = (-dt).exp() * dt.powi(6) / 720.0;
    let mut expected = term;
    for k in 7..=13 {
        term *= dt / (k as f64);
        expected += term;
    }
    for p in [mass[6], value[0]] {
        assert!((p / expected - 1.0).abs() < 2e-14, "{p:e} vs {expected:e}");
    }
}

#[test]
fn w17_cash_claim_uses_the_same_credit_and_discount_operator() {
    let market = sample_market(100.0, 0.2, 0.03);
    let initial = W17State {
        bond: 0.0,
        stock_units: 0.0,
        etf_units: 0.0,
        ..sample_initial()
    };
    let law = ParametricMicrostructureLaw {
        base_cov: 0.0,
        ..Default::default()
    };
    let numerics = W17Numerics {
        stock_nodes: vec![100.0],
        etf_nodes: vec![100.0],
        inventory_nodes: vec![0.0],
        queue_nodes: vec![100.0],
        ..sample_numerics()
    };
    let problem = W17K2Problem {
        market: &market,
        venue: W17Venue::Sse,
        rule: W17PriceCageRule::default(),
        initial: &initial,
        coordinates: &[],
        numerics: &numerics,
        law: &law,
    };
    let prep = prepare_w17_k2(&problem).unwrap();
    let report = price_w17_k2_with_tangents(&problem, &prep, &[], &mut W17Work::default()).unwrap();
    let df = (-0.09_f64 / 252.0).exp();
    let expected = 10.0 * df + 0.05 * 0.4 * (1.0 - df) / 0.09;
    assert!((report.value - expected).abs() < 1e-13);
    assert!(
        (report.cash_component - expected).abs() < 1e-13,
        "{report:?}"
    );
}

#[test]
fn w17_frozen_grid_rejects_stale_geometry_and_unknown_slabs() {
    let market = sample_market(100.0, 0.2, 0.03);
    let initial = sample_initial();
    let law = ParametricMicrostructureLaw::default();
    let numerics = sample_numerics();
    let problem = W17K2Problem {
        market: &market,
        venue: W17Venue::Sse,
        rule: W17PriceCageRule::default(),
        initial: &initial,
        coordinates: &[],
        numerics: &numerics,
        law: &law,
    };
    let prepared = prepare_w17_k2(&problem).unwrap();
    for case in 0..4 {
        let mut num = numerics.clone();
        let mut state = initial;
        match case {
            0 => num.stock_nodes[0] -= 0.25,
            1 => num.first_hit_seconds *= 2,
            2 => state.reference_ticks += 1,
            _ => state.at = state.at.add_days(1),
        }
        let stale = W17K2Problem {
            numerics: &num,
            initial: &state,
            ..problem
        };
        let mut work = W17Work::default();
        assert!(price_w17_k2_with_tangents(&stale, &prepared, &[], &mut work).is_err());
        assert!(w17_k2_generator::<_, f64>(&stale, &prepared, &[], 0, &mut work).is_err());
        assert!(evaluate_w17_k2_second_order::<_, 0>(&stale, &prepared, &[], &mut work).is_err());
    }
    assert!(
        w17_k2_generator::<_, f64>(&problem, &prepared, &[], 1, &mut W17Work::default()).is_err()
    );
}

#[test]
fn w17_nonfinite_quote_size_fails_and_restores_the_callers_tape() {
    let params = W17MarketMakerParams {
        half_spread_ticks: 1.0,
        inventory_skew_ticks: 0.0,
        inventory_min: 0.0,
        inventory_max: 1e308,
        quote_size: 1.0,
        cancel_rate: 0.0,
        fill_rate: 0.0,
        inventory_skew_size: 2.0,
    };
    let guard = ql_ad::TapeScope::guard();
    let x = ql_ad::TapeScope::with_active(|t| t.input(1e308));
    let before = ql_ad::TapeScope::with_active(|t| t.len());
    let result = w17_market_maker_quote_band(
        W17Venue::Sse,
        W17PriceCageRule::default(),
        100_000,
        x,
        params,
    );
    assert!(matches!(result, Err(CbPricingError::NonFiniteResult)));
    assert_eq!(ql_ad::TapeScope::with_active(|t| t.len()), before);
    let _ = guard.stop();
}

#[test]
fn w17_shifted_valuation_controls_bound_the_actual_number_of_terms_and_products() {
    let market = sample_market(100.0, 0.2, 0.03);
    let initial = sample_initial();
    let law = ParametricMicrostructureLaw {
        base_cov: 0.0,
        ..Default::default()
    };
    let coords = [
        W17Coordinate {
            name: "var_s".into(),
            value: 25.0,
            bounds: (0.0, 50.0),
        },
        W17Coordinate {
            name: "rate".into(),
            value: 100.0,
            bounds: (0.0, 500.0),
        },
    ];
    let numerics = W17Numerics {
        stock_nodes: vec![100.0],
        etf_nodes: vec![100.0],
        inventory_nodes: vec![0.0],
        queue_nodes: vec![100.0],
        uniformization_envelope: 1.0,
        max_uniformization_terms: 4,
        poisson_tail_tolerance: 1e-8,
        ..sample_numerics()
    };
    let problem = W17K2Problem {
        market: &market,
        venue: W17Venue::Sse,
        rule: W17PriceCageRule::default(),
        initial: &initial,
        coordinates: &coords,
        numerics: &numerics,
        law: &law,
    };
    // A pure probability step passes the tolerance at mean 1/252.
    // Including discount raises the valuation mean to 100.06/252.
    assert!(matches!(
        prepare_w17_k2(&problem),
        Err(CbPricingError::Solver(_))
    ));
    let mut trial = coords.clone();
    trial[1].value = 300.0;
    let numerics = W17Numerics {
        max_uniformization_terms: 16,
        max_work: 105,
        ..numerics.clone()
    };
    let problem = W17K2Problem {
        coordinates: &trial,
        numerics: &numerics,
        ..problem
    };
    let prep = prepare_w17_k2(&problem).unwrap();
    let mut work = W17Work::default();
    let report = price_w17_k2_with_tangents(&problem, &prep, &[], &mut work).unwrap();
    // Two valuation passes with three substeps each and one forward pass.
    assert_eq!(work.sparse_products(), 7 * 15);
    let mean = 300.06_f64 / 252.0 / 3.0;
    let mut p = (-mean).exp();
    let mut tail = 0.0;
    for k in 1..=64 {
        p *= mean / k as f64;
        if k >= 16 {
            tail += p;
        }
    }
    assert!((report.diagnostics.poisson_tail_bound / (3.0 * tail) - 1.0).abs() < 2e-13);
    let limited = W17Numerics {
        max_work: 104,
        ..numerics.clone()
    };
    let problem = W17K2Problem {
        numerics: &limited,
        ..problem
    };
    let prep = prepare_w17_k2(&problem).unwrap();
    assert!(matches!(
        price_w17_k2_with_tangents(&problem, &prep, &[], &mut W17Work::default()),
        Err(CbPricingError::ResourceLimit(_))
    ));
}

#[test]
fn w17_zero_variance_cannot_have_a_nonzero_cross_moment() {
    let market = sample_market(100.0, 0.2, 0.03);
    let initial = sample_initial();
    let law = ParametricMicrostructureLaw {
        base_cov: 1e-13,
        ..Default::default()
    };
    let coords = [W17Coordinate {
        name: "var_s".into(),
        value: 0.0,
        bounds: (0.0, 50.0),
    }];
    let numerics = W17Numerics {
        stock_nodes: vec![100.0],
        etf_nodes: vec![100.0],
        inventory_nodes: vec![0.0],
        queue_nodes: vec![100.0],
        ..sample_numerics()
    };
    assert!(matches!(
        prepare_w17_k2(&W17K2Problem {
            market: &market,
            venue: W17Venue::Sse,
            rule: W17PriceCageRule::default(),
            initial: &initial,
            coordinates: &coords,
            numerics: &numerics,
            law: &law,
        }),
        Err(CbPricingError::Solver(_))
    ));
}
