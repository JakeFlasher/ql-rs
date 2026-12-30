use ccb::*;

fn base_spec() -> RegimeDelistingLendingPideSpec {
    RegimeDelistingLendingPideSpec {
        spot: 10.2,
        maturity: 0.75,
        par_value: 100.0,
        redemption_value: 106.0,
        initial_conversion_price: 10.0,
        coupon_rate: 0.015,
        coupon_schedule: vec![(0.5, 1.2)],
        risk_free_rate: 0.022,
        rate_curve_knots: Vec::new(),
        dividend_yield: 0.008,
        base_volatility: 0.30,
        jump_model: Some(CcbJumpModel::Merton {
            lambda: 1.5,
            mu_j: -0.02,
            sigma_j: 0.16,
        }),
        jump_quadrature_nodes: 31,
        initial_venue: ChinaVenueRegime::MainBoard,
        initial_rating: CreditSuitabilityTier::Aa,
        initial_parisian_days: 0,
        enable_all_ratings: false,
        soft_call_price: Some(100.5),
        soft_call_trigger_ratio: 1.30,
        soft_call_start_time: 0.35,
        conditional_put_price: Some(100.2),
        conditional_put_trigger_ratio: 0.70,
        conditional_put_start_time: 0.35,
        credit_reference_spot: None,
        credit: CreditSuitabilitySpec::default(),
        lending: SecuritiesLendingFrictionSpec {
            base_borrow_fee: 0.03,
            borrow_fee_knots: Vec::new(),
            venue_borrow_multipliers: [1.0; 5],
            margin_tier: ShortMarginTier::PrivateStrategy120Pct,
            enforce_post_july_2024_margin: true,
            funding_rebate_spread: 0.018,
            recall_hazard: 0.25,
            venue_buyin_slippage: [0.025, 0.03, 0.04, 0.05, 0.0],
            gap_risk_aversion: 6.0,
            settlement_lag_years: 1.0 / 252.0,
            unhedged_equity_risk_premium: 0.18,
        },
        lockup_ratchet: TargetedCbLockupRatchetSpec {
            lockup_end_time: 0.25,
            ..TargetedCbLockupRatchetSpec::default()
        },
        delisting: DelistingCascadeSpec::default(),
        solver_mode: NonlinearHjbSolverMode::HowardPolicyIteration,
        spot_grid_nodes: 101,
        trading_days: 63,
        rannacher_steps: 2,
        policy_tolerance: 1e-12,
        max_nonlinear_iterations: 450,
        compute_greeks: false,
    }
}

#[test]
fn howard_and_picard_parity_and_linear_solve_efficiency() {
    let mut howard_spec = base_spec();
    howard_spec.solver_mode = NonlinearHjbSolverMode::HowardPolicyIteration;
    let howard = solve_regime_delisting_lending_pide(&howard_spec).expect("Howard solve");

    let mut picard_spec = howard_spec.clone();
    picard_spec.solver_mode = NonlinearHjbSolverMode::PicardFixedPoint;
    let picard = solve_regime_delisting_lending_pide(&picard_spec).expect("Picard solve");

    let diff = (howard.value - picard.value).abs();
    assert!(
        diff < 1e-9,
        "Howard ({}) vs Picard ({}) differed by {diff:.3e}",
        howard.value,
        picard.value
    );
    for (c, (&vh, &vp)) in howard
        .parisian_clock_values
        .iter()
        .zip(picard.parisian_clock_values.iter())
        .enumerate()
    {
        let c_diff = (vh - vp).abs();
        assert!(
            c_diff < 1e-9,
            "Parisian state c={c} mismatch: Howard={vh}, Picard={vp}, diff={c_diff:.3e}"
        );
    }
    assert!(
        howard.total_linear_solves * 3 < picard.total_linear_solves,
        "Howard should use significantly fewer linear solves than Picard: howard={} vs picard={}",
        howard.total_linear_solves,
        picard.total_linear_solves
    );
    assert!(howard.max_complementarity_residual <= 1e-11);
    assert!(picard.max_complementarity_residual <= 1e-11);

    // Also verify Kou jump + coupled rating migration parity:
    let mut kou_howard = base_spec();
    kou_howard.initial_venue = ChinaVenueRegime::ChiNextStar;
    kou_howard.jump_model = Some(CcbJumpModel::Kou {
        lambda: 1.2,
        p_up: 0.45,
        eta_up: 8.0,
        eta_down: 6.0,
    });
    kou_howard.credit.rating_generator[2][2] = -0.15;
    kou_howard.credit.rating_generator[2][3] = 0.12;
    kou_howard.credit.rating_generator[2][1] = 0.03;
    kou_howard.trading_days = 40;
    kou_howard.spot_grid_nodes = 81;

    let mut kou_picard = kou_howard.clone();
    kou_picard.solver_mode = NonlinearHjbSolverMode::PicardFixedPoint;

    let r_kh = solve_regime_delisting_lending_pide(&kou_howard).expect("Kou Howard");
    let r_kp = solve_regime_delisting_lending_pide(&kou_picard).expect("Kou Picard");
    assert!(
        (r_kh.value - r_kp.value).abs() < 1e-9,
        "Kou coupled rating Howard vs Picard diff: {:.3e}",
        (r_kh.value - r_kp.value).abs()
    );
    assert!(r_kh.total_linear_solves * 3 < r_kp.total_linear_solves);
}

#[test]
fn positive_gamma_switch_keeps_one_drift_stencil_on_coarse_rating_grids() {
    let mut s = base_spec();
    s.spot = 8.35;
    s.trading_days = 2;
    s.spot_grid_nodes = 31;
    s.rannacher_steps = 1;
    s.delisting.max_consecutive_days = 2;
    s.delisting.st_transition_spot = Some(2.6);
    s.delisting.st_daily_transition_prob = 0.25;
    s.lending.venue_borrow_multipliers = [1., 1.1, 1.25, 1.5, 1.];
    s.soft_call_start_time = 0.25;
    s.conditional_put_start_time = 0.25;
    s.credit.spot_hazard_elasticity = 1.5;
    for k in 0..4 {
        s.credit.rating_generator[k][k] = -0.5;
        s.credit.rating_generator[k][k + 1] = 0.5;
    }
    s.jump_model = Some(CcbJumpModel::Kou {
        lambda: 1.2,
        p_up: 0.45,
        eta_up: 8.,
        eta_down: 6.,
    });
    s.jump_quadrature_nodes = 5;
    s.policy_tolerance = 1e-11;
    s.compute_greeks = true;
    let howard = solve_regime_delisting_lending_pide(&s).unwrap();
    s.solver_mode = NonlinearHjbSolverMode::PicardFixedPoint;
    s.compute_greeks = false;
    let picard = solve_regime_delisting_lending_pide(&s).unwrap();
    assert!(picard.max_complementarity_residual <= s.policy_tolerance);
    assert!(howard.max_complementarity_residual <= s.policy_tolerance);
    assert!((picard.value - howard.value).abs() < 1e-9);
    let price =
        |s: &RegimeDelistingLendingPideSpec| solve_regime_delisting_lending_pide(s).unwrap().value;
    let h = 1e-5;
    s.lending.base_borrow_fee += h;
    let up = price(&s);
    s.lending.base_borrow_fee -= 2. * h;
    let down = price(&s);
    assert!(((up - down) / (2. * h) - howard.greeks.borrow_fee_sensitivity()).abs() < 1e-6);
}

#[test]
fn zero_friction_limit_matches_defaultable_cb_bounds_and_lattice_reference() {
    let valuation = Date::from_ymd(2025, 1, 6).expect("valid date");
    let maturity_date = valuation.add_days(365);

    let mut pde_spec = RegimeDelistingLendingPideSpec {
        spot: 100.0,
        maturity: 1.0,
        par_value: 100.0,
        redemption_value: 100.0,
        initial_conversion_price: 100.0,
        coupon_rate: 0.0,
        coupon_schedule: Vec::new(),
        risk_free_rate: 0.03,
        rate_curve_knots: Vec::new(),
        dividend_yield: 0.0,
        base_volatility: 0.22,
        jump_model: None,
        jump_quadrature_nodes: 21,
        initial_venue: ChinaVenueRegime::Bse,
        initial_rating: CreditSuitabilityTier::Aaa,
        initial_parisian_days: 0,
        enable_all_ratings: false,
        soft_call_price: None,
        soft_call_trigger_ratio: 1.30,
        soft_call_start_time: 0.5,
        conditional_put_price: None,
        conditional_put_trigger_ratio: 0.70,
        conditional_put_start_time: 0.5,
        credit_reference_spot: Some(100.0),
        credit: CreditSuitabilitySpec {
            tier_hazard_rates: [0.015; 5],
            tier_suitability_spreads: [0.0; 5],
            spot_hazard_elasticity: 0.0,
            max_hazard_multiplier: 10.0,
            bond_recovery_rate: 0.40,
            equity_default_loss: 1.0,
            rating_generator: [[0.0; 5]; 5],
            downgrade_put: None,
        },
        lending: SecuritiesLendingFrictionSpec::zero_friction(),
        lockup_ratchet: TargetedCbLockupRatchetSpec {
            lockup_end_time: 1.0,
            ..TargetedCbLockupRatchetSpec::default()
        },
        delisting: DelistingCascadeSpec {
            face_value_threshold: 0.0,
            max_consecutive_days: 1,
            ..DelistingCascadeSpec::default()
        },
        solver_mode: NonlinearHjbSolverMode::HowardPolicyIteration,
        spot_grid_nodes: 401,
        trading_days: 252,
        rannacher_steps: 4,
        policy_tolerance: 1e-12,
        max_nonlinear_iterations: 200,
        compute_greeks: false,
    };

    let rep = solve_regime_delisting_lending_pide(&pde_spec).expect("zero-friction solve");
    // Exact analytical risky straight-bond floor for constant r=0.03, h=0.015, R=40, T=1:
    // B_0 = 100 * exp(-0.045) + 0.015 * 40 * (1 - exp(-0.045)) / 0.045
    let r_plus_h: f64 = 0.045;
    let exact_bond_floor =
        100.0 * (-r_plus_h).exp() + 0.015 * 40.0 * (1.0 - (-r_plus_h).exp()) / r_plus_h;
    assert!(
        (rep.straight_bond_floor - exact_bond_floor).abs() < 2e-3,
        "straight bond floor {} vs exact {}",
        rep.straight_bond_floor,
        exact_bond_floor
    );
    assert!(rep.value > rep.straight_bond_floor);
    assert!(rep.value > rep.parity_value);

    // Exact closed-form total-equity-loss defaultable CB value (pre-default Q-drift r + h = 0.045):
    let d1_jtd = (r_plus_h + 0.5 * 0.22_f64 * 0.22) / 0.22;
    let d2_jtd = d1_jtd - 0.22;
    let exact_jtd_cb = exact_bond_floor
        + (100.0 * ql_math::norm_cdf(d1_jtd)
            - 100.0 * (-r_plus_h).exp() * ql_math::norm_cdf(d2_jtd));
    assert!(
        (rep.value - exact_jtd_cb).abs() < 0.08,
        "zero-friction jump-to-default HJB-PIDE ({}) vs exact closed-form ({exact_jtd_cb})",
        rep.value
    );

    // Survival-weighted (no-equity-jump) mode matches Tsiveriotis-Fernandes / AFV PDE reference:
    let mut tf_pde_spec = pde_spec.clone();
    tf_pde_spec.credit.equity_default_loss = 0.0;
    let rep_tf_mode =
        solve_regime_delisting_lending_pide(&tf_pde_spec).expect("TF-mode zero-friction solve");

    // Compare against ccb's AFV defaultable convertible engine:
    let cb_spec = ConvertibleBondSpec {
        schema_version: CbSchemaVersion::default(),
        id: InstrumentId::new("cn-zero-friction-ref").expect("valid id"),
        venue: Venue::Sse,
        currency: Currency::Cny,
        instrument_class: InstrumentClass::PublicOffering,
        credit_support: CreditSupport {
            guarantor: None,
            secured: false,
            recovery_rate: 0.40,
        },
        transfer_restrictions: TransferRestrictions::default(),
        conversion_settlement: ConversionSettlementTerms::default(),
        face_per_unit: 100.0,
        issue_date: valuation.add_days(-1),
        accrual_start_date: None,
        listing_date: valuation,
        maturity_date,
        coupons: Vec::new(),
        conversion: ConversionTerms {
            window_start: maturity_date,
            window_end: maturity_date,
            initial_ratio: 1.0,
            initial_price: 100.0,
            minimum_units: 1.0,
            fractional_cash_in_lieu: true,
            settlement_lag_days: 0,
            accrued_interest: false,
            mandatory_conversion_date: None,
            suspension_windows: Vec::new(),
            exchangeable_dividend_rule: ExchangeableDividendRule::default(),
        },
        issuer_calls: Vec::new(),
        holder_puts: Vec::new(),
        resets: Vec::new(),
        make_whole: None,
        corporate_actions: Vec::new(),
        default_terms: DefaultTerms {
            policy: DefaultResolutionPolicy::BondRecovery,
            recovery_rate: 0.40,
            equity_loss: 1.0,
            accrued_coupon: false,
            default_date: None,
        },
        maturity_redemption_pct: 100.0,
        final_coupon_included_in_redemption: false,
    };
    let calendar = ChinaExchangeCalendar::from_version(CalendarVersion {
        id: "sse-weekdays-ref".into(),
        venue: Venue::Sse,
        valid_from: valuation.add_days(-365),
        valid_to: valuation.add_days(365 * 4),
        release_date: valuation,
        revision: 1,
        source: "test".into(),
    })
    .expect("valid SSE calendar");
    let resolved = resolve_contract(
        cb_spec.validate().expect("valid"),
        &calendar,
        valuation,
        None,
    )
    .expect("resolved");
    let mkt = ConvertibleMarketSnapshot::try_new(
        valuation,
        Venue::Sse,
        Currency::Cny,
        DiscountCurveSnapshot {
            reference_date: valuation,
            times: vec![0.5, 1.0, 2.0],
            discounts: [0.5, 1.0, 2.0].map(|t: f64| (-0.03 * t).exp()).to_vec(),
            extrapolation: CurveExtrapolation::FlatForward,
        },
        Some(CreditCurveSnapshot {
            reference_date: valuation,
            pillar_times: vec![1.0, 2.0],
            hazard_rates: vec![0.015, 0.015],
            recovery_rate: 0.40,
            extrapolation: CurveExtrapolation::FlatForward,
        }),
        Some(EquityVolSnapshot {
            valuation_date: valuation,
            spot: 100.0,
            flat_volatility: 0.22,
            min_time: 0.0,
            max_time: 2.0,
        }),
        100.0,
        Vec::new(),
        None,
        None,
    )
    .expect("valid market");
    let afv_ref = price_afv_pde(
        &resolved,
        &mkt,
        &AfvPdeConfig::default(),
        &DiagnosticsRequest::default(),
    )
    .expect("AFV reference");
    assert!(
        (rep_tf_mode.value - afv_ref.total_price).abs() < 0.12,
        "zero-friction HJB-PIDE ({}) should closely match AFV PDE ({})",
        rep_tf_mode.value,
        afv_ref.total_price
    );

    // American open conversion floor check (lockup_end_time = 0.0):
    pde_spec.lockup_ratchet.lockup_end_time = 0.0;
    pde_spec.spot = 125.0;
    let american_rep = solve_regime_delisting_lending_pide(&pde_spec).expect("American solve");
    assert!(american_rep.value >= american_rep.parity_value - 1e-9);
    assert!(american_rep.value >= american_rep.straight_bond_floor - 1e-9);
}

#[test]
fn strict_monotonicity_in_lending_frictions_margin_tiers_and_art41_shortfall() {
    let mut spec = base_spec();
    spec.soft_call_price = None;

    // 1. Borrow fee monotonicity:
    let mut prev = f64::INFINITY;
    for q_borrow in [0.0, 0.015, 0.04, 0.08] {
        spec.lending.base_borrow_fee = q_borrow;
        let v = solve_regime_delisting_lending_pide(&spec)
            .expect("borrow solve")
            .value;
        assert!(
            v < prev,
            "CB value must decrease as q_borrow increases: q={q_borrow}, v={v}, prev={prev}"
        );
        prev = v;
    }
    spec.lending.base_borrow_fee = 0.025;

    // 2. Post-July-2024 margin tier ordering: PublicFund100Pct >= PrivateStrategy120Pct >= UnhedgedLongOnly
    spec.lending.margin_tier = ShortMarginTier::PublicFund100Pct;
    let v_pub_100 = solve_regime_delisting_lending_pide(&spec)
        .expect("100% margin")
        .value;

    spec.lending.margin_tier = ShortMarginTier::PrivateStrategy120Pct;
    let v_priv_120 = solve_regime_delisting_lending_pide(&spec)
        .expect("120% margin")
        .value;

    spec.lending.margin_tier = ShortMarginTier::CustomRatio(1.50);
    let v_custom_150 = solve_regime_delisting_lending_pide(&spec)
        .expect("150% margin")
        .value;

    spec.lending.margin_tier = ShortMarginTier::UnhedgedLongOnly;
    let v_unhedged = solve_regime_delisting_lending_pide(&spec)
        .expect("unhedged")
        .value;

    assert!(
        v_pub_100 >= v_priv_120 && v_pub_100 > v_priv_120 - 1e-12,
        "PublicFund100Pct ({v_pub_100}) must be >= PrivateStrategy120Pct ({v_priv_120})"
    );
    assert!(v_pub_100 > v_priv_120);
    assert!(v_priv_120 > v_custom_150);
    assert!(
        v_priv_120 >= v_unhedged && v_custom_150 >= v_unhedged,
        "PrivateStrategy120Pct ({v_priv_120}) must be >= UnhedgedLongOnly ({v_unhedged})"
    );
    assert!(v_priv_120 > v_unhedged);
    spec.lending.margin_tier = ShortMarginTier::PublicFund100Pct;

    // 3. Recall hazard monotonicity:
    let mut prev_rec = f64::INFINITY;
    for lam_rec in [0.0, 0.20, 0.50, 1.00] {
        spec.lending.recall_hazard = lam_rec;
        let v = solve_regime_delisting_lending_pide(&spec)
            .expect("recall solve")
            .value;
        assert!(
            v < prev_rec,
            "CB value must decrease with recall_hazard: lam={lam_rec}, v={v}, prev={prev_rec}"
        );
        prev_rec = v;
    }
    spec.lending.recall_hazard = 0.20;

    // 4. T+1 settlement gamma gap penalty monotonicity:
    let mut prev_gap = f64::INFINITY;
    for gamma_gap in [0.0, 5.0, 15.0, 35.0] {
        spec.lending.gap_risk_aversion = gamma_gap;
        let v = solve_regime_delisting_lending_pide(&spec)
            .expect("gap solve")
            .value;
        assert!(
            v < prev_gap,
            "CB value must decrease with gap_risk_aversion: gamma={gamma_gap}, v={v}, prev={prev_gap}"
        );
        prev_gap = v;
    }
    spec.lending.gap_risk_aversion = 6.0;

    // 5. SZSE Art. 41 M&A performance-shortfall probability monotonicity:
    spec.lockup_ratchet.mna_shortfall_audit_times = vec![0.40, 0.70];
    spec.lockup_ratchet.mna_shortfall_cancel_fraction = 0.35;
    spec.lockup_ratchet.mna_lot_units = 5_000;
    let mut prev_mna = f64::INFINITY;
    for p_sf in [0.0, 0.10, 0.30, 0.60, 0.90] {
        spec.lockup_ratchet.mna_shortfall_probability = p_sf;
        let v = solve_regime_delisting_lending_pide(&spec)
            .expect("Art. 41 M&A solve")
            .value;
        assert!(
            v < prev_mna,
            "CB value must strictly decrease with Art. 41 shortfall probability: p={p_sf}, v={v}, prev={prev_mna}"
        );
        prev_mna = v;
    }
}

#[test]
fn exact_i128_fen_conservation_across_corporate_actions_resets_and_art41_repurchase() {
    // 1. Exhaustive odd-lot Fen conservation across prime/fractional conversion prices & bond counts:
    for bonds in [1_i128, 7, 13, 250, 100_000, 9_876_543] {
        for px_fen in [100_i128, 101, 337, 1_023, 1_999, 12_345] {
            let s = ExactConversionSettlement::from_bonds_fen(bonds, 10_000, px_fen)
                .expect("valid Fen settlement");
            assert!(s.is_conserved());
            assert_eq!(s.shares * s.conv_price_fen + s.odd_lot_fen, s.par_fen);
            assert!(s.odd_lot_fen >= 0 && s.odd_lot_fen < s.conv_price_fen);
        }
    }

    // 2. Corporate action chain + SOE BPS & 1.00 RMB par-floored reset conservation:
    let actions = [
        ExactCorporateActionFen::CashDividend { dividend_fen: 35 },
        ExactCorporateActionFen::BonusOrSplit {
            bonus_num: 3,
            bonus_den: 10,
        },
        ExactCorporateActionFen::NewShareIssue {
            rate_num: 1,
            rate_den: 5,
            issue_price_fen: 680,
        },
        ExactCorporateActionFen::SoeFlooredDownwardReset {
            proposed_price_fen: 410,
            vwap_20d_fen: 445,
            vwap_1d_fen: 430,
            audited_bps_fen: 488, // SOE BPS floor binds!
            par_floor_fen: 100,
        },
    ];
    let adjusted_px_fen = ExactConversionSettlement::apply_corporate_actions_fen(1_250, &actions)
        .expect("corporate action chain");
    assert_eq!(adjusted_px_fen, 488);

    // Par floor binding under deep cash dividend / reset:
    let par_floored_px = ExactConversionSettlement::apply_corporate_action_fen(
        120,
        ExactCorporateActionFen::CashDividend { dividend_fen: 50 },
    )
    .expect("par-floored dividend");
    assert_eq!(par_floored_px, 100);

    // 3. Modeled M&A performance-shortfall 1.00-RMB repurchase + odd-lot settlement:
    let art41 = ExactConversionSettlement::with_art41_shortfall_fen(
        10_000,          // 10,000 bonds (1,000,000 RMB face)
        10_000,          // 100.00 RMB par per bond = 10,000 Fen
        adjusted_px_fen, // 4.88 RMB conversion price
        5_000_000_000,   // 50M RMB promised cumulative profit
        3_700_000_000,   // 37M RMB actual audited profit (26% shortfall)
        100_000_000,     // 1M RMB M&A CB consideration
    )
    .expect("Art. 41 settlement");
    assert!(art41.is_conserved());
    assert_eq!(art41.repurchased_bonds, 2_600);
    assert_eq!(art41.surviving_bonds, 7_400);
    assert_eq!(art41.cancelled_par_fen + art41.par_fen, 10_000 * 10_000);
    assert_eq!(art41.nominal_repurchase_cash_fen, 100); // Exact 1.00 RMB = 100 Fen!
    assert_eq!(
        art41.shares * art41.conv_price_fen + art41.odd_lot_fen,
        art41.par_fen
    );

    // Full performance => zero repurchased bonds and zero nominal buyback cash:
    let full_perf = ExactConversionSettlement::with_art41_shortfall_fen(
        10_000,
        10_000,
        adjusted_px_fen,
        5_000_000_000,
        5_200_000_000,
        100_000_000,
    )
    .expect("full performance");
    assert_eq!(full_perf.repurchased_bonds, 0);
    assert_eq!(full_perf.nominal_repurchase_cash_fen, 0);
    assert!(full_perf.is_conserved());
}

#[test]
fn parisian_delisting_clock_monotonicity_neeq_terminal_match_and_venue_jump_clipping() {
    // 1. Parisian clock monotonicity for c_par in 0..=20 and exact NEEQ match at c_par = 20:
    let mut delist_spec = base_spec();
    delist_spec.spot = 0.92; // Sub-1.00 RMB distressed spot!
    delist_spec.initial_conversion_price = 4.00;
    delist_spec.maturity = 30.0 / 252.0;
    delist_spec.trading_days = 30;
    delist_spec.coupon_schedule.clear();
    delist_spec.lockup_ratchet.lockup_end_time = 0.0;
    delist_spec.soft_call_price = None;
    delist_spec.conditional_put_price = None;

    let report_0 = solve_regime_delisting_lending_pide(&delist_spec).expect("Parisian ladder");
    assert_eq!(report_0.parisian_clock_values.len(), 21);

    for c in 0..20 {
        let v_c = report_0.parisian_clock_values[c];
        let v_next = report_0.parisian_clock_values[c + 1];
        assert!(
            v_c > v_next,
            "Parisian value must strictly decrease near sub-par spot: c={c} ({v_c}) vs c={} ({v_next})",
            c + 1
        );
    }
    assert_eq!(
        report_0.parisian_clock_values[20],
        report_0.neeq_delisted_value
    );

    // Solving directly at initial_parisian_days = 20 and initial_venue = DelistedNeeq:
    delist_spec.initial_parisian_days = 20;
    let report_20 = solve_regime_delisting_lending_pide(&delist_spec).expect("c_par = 20");
    assert_eq!(report_20.value, report_0.neeq_delisted_value);

    delist_spec.initial_venue = ChinaVenueRegime::DelistedNeeq;
    delist_spec.initial_parisian_days = 0;
    let report_neeq = solve_regime_delisting_lending_pide(&delist_spec).expect("DelistedNeeq");
    assert_eq!(report_neeq.value, report_0.neeq_delisted_value);

    // 2. Venue jump-clipping & volatility truncation ordering:
    // RiskWarningSt (±5%) < MainBoard (±10%) < ChiNextStar (±20%) < Bse (±30%)
    let mut jump_spec = RegimeDelistingLendingPideSpec {
        spot: 10.0,
        maturity: 0.5,
        par_value: 100.0,
        redemption_value: 100.0,
        initial_conversion_price: 10.0,
        coupon_rate: 0.0,
        coupon_schedule: Vec::new(),
        risk_free_rate: 0.02,
        rate_curve_knots: Vec::new(),
        dividend_yield: 0.0,
        base_volatility: 0.45,
        jump_model: Some(CcbJumpModel::Merton {
            lambda: 3.0,
            mu_j: 0.0,
            sigma_j: 0.25,
        }),
        jump_quadrature_nodes: 41,
        initial_venue: ChinaVenueRegime::MainBoard,
        initial_rating: CreditSuitabilityTier::Aaa,
        initial_parisian_days: 0,
        enable_all_ratings: false,
        soft_call_price: None,
        soft_call_trigger_ratio: 1.30,
        soft_call_start_time: 0.5,
        conditional_put_price: None,
        conditional_put_trigger_ratio: 0.70,
        conditional_put_start_time: 0.5,
        credit_reference_spot: Some(10.0),
        credit: CreditSuitabilitySpec {
            tier_hazard_rates: [0.0; 5],
            tier_suitability_spreads: [0.0; 5],
            spot_hazard_elasticity: 0.0,
            ..CreditSuitabilitySpec::default()
        },
        lending: SecuritiesLendingFrictionSpec::zero_friction(),
        lockup_ratchet: TargetedCbLockupRatchetSpec {
            lockup_end_time: 0.5,
            ..TargetedCbLockupRatchetSpec::default()
        },
        delisting: DelistingCascadeSpec {
            face_value_threshold: 0.0,
            ..DelistingCascadeSpec::default()
        },
        solver_mode: NonlinearHjbSolverMode::HowardPolicyIteration,
        spot_grid_nodes: 121,
        trading_days: 63,
        rannacher_steps: 2,
        policy_tolerance: 1e-12,
        max_nonlinear_iterations: 200,
        compute_greeks: false,
    };

    let mut venue_vals = Vec::new();
    let mut venue_vols = Vec::new();
    for venue in [
        ChinaVenueRegime::RiskWarningSt,
        ChinaVenueRegime::MainBoard,
        ChinaVenueRegime::ChiNextStar,
        ChinaVenueRegime::Bse,
    ] {
        jump_spec.initial_venue = venue;
        let r = solve_regime_delisting_lending_pide(&jump_spec).expect("venue solve");
        venue_vals.push(r.value);
        venue_vols.push(r.effective_venue_volatility);
    }
    assert!(
        venue_vols[0] < venue_vols[1]
            && venue_vols[1] < venue_vols[2]
            && venue_vols[2] < venue_vols[3],
        "effective winsorized volatility must increase across ±5% < ±10% < ±20% < ±30%: {venue_vols:?}"
    );
    assert!(
        venue_vals[0] < venue_vals[1]
            && venue_vals[1] < venue_vals[2]
            && venue_vals[2] < venue_vals[3],
        "convex CB value under large jumps must increase across RiskWarningSt < MainBoard < ChiNextStar < Bse: {venue_vals:?}"
    );
}

#[test]
fn credit_suitability_cliff_downgrade_put_and_szse_freeze_windows() {
    let mut spec = base_spec();
    spec.soft_call_price = Some(100.5);
    spec.soft_call_start_time = 0.10;
    spec.spot = 13.8; // In soft-call trigger zone!

    // 1. Issuer non-call commitment protects option time value / upside:
    let unfreezed = solve_regime_delisting_lending_pide(&spec)
        .expect("unfreezed call")
        .value;
    spec.lockup_ratchet.call_freeze_windows = vec![(0.0, 0.75)];
    let freezed = solve_regime_delisting_lending_pide(&spec)
        .expect("call freeze")
        .value;
    assert!(
        freezed > unfreezed,
        "Issuer non-call commitment ({freezed}) should lift CB value above unfreezed call ({unfreezed})"
    );

    // 2. China Galaxy AA- suitability cliff ordering & optional downgrade put protection:
    spec.spot = 8.5;
    spec.soft_call_price = None;
    let mut tier_values = Vec::new();
    for tier in CreditSuitabilityTier::ALL {
        spec.initial_rating = tier;
        tier_values.push(
            solve_regime_delisting_lending_pide(&spec)
                .expect("tier solve")
                .value,
        );
    }
    for w in tier_values.windows(2) {
        assert!(
            w[0] > w[1],
            "credit & suitability cliff must order tiers strictly: {tier_values:?}"
        );
    }

    // Activate rating-downgrade put at AaMinus (104.5 cash put above distressed continuation):
    spec.initial_rating = CreditSuitabilityTier::SubInstitutional;
    let no_dg_put = tier_values[4];
    assert!(no_dg_put < 104.5);
    spec.credit.downgrade_put = Some(RatingDowngradePutSpec {
        trigger_tier: CreditSuitabilityTier::AaMinus,
        put_price: 104.5,
        start_time: 0.0,
        end_time: 0.75,
    });
    let with_dg_put = solve_regime_delisting_lending_pide(&spec)
        .expect("with downgrade put")
        .value;
    assert!(with_dg_put >= 104.5 - 1e-9 && with_dg_put > no_dg_put);

    // 3. Contractual downward reset with SOE BPS floor vs reset freeze window:
    let mut reset_spec = base_spec();
    reset_spec.spot = 6.8;
    reset_spec.soft_call_price = None;
    reset_spec.conditional_put_price = None;
    reset_spec.lockup_ratchet.soe_audited_bps = Some(7.20);
    reset_spec.lockup_ratchet.reset_observation_times = vec![0.30];
    reset_spec.lockup_ratchet.reset_propensity = 0.0;
    let no_reset = solve_regime_delisting_lending_pide(&reset_spec)
        .expect("no reset")
        .value;

    reset_spec.lockup_ratchet.reset_propensity = 0.85;
    let active_reset = solve_regime_delisting_lending_pide(&reset_spec)
        .expect("active SOE-floored reset")
        .value;
    assert!(active_reset > no_reset);

    reset_spec.lockup_ratchet.reset_freeze_windows = vec![(0.20, 0.40)];
    let frozen_reset = solve_regime_delisting_lending_pide(&reset_spec)
        .expect("frozen reset")
        .value;
    assert!((frozen_reset - no_reset).abs() < 1e-12);
}

#[test]
fn linearized_active_policy_greeks_match_central_finite_differences_and_statutory_guards() {
    let mut spec = base_spec();
    spec.spot = 10.35;
    spec.soft_call_price = None;
    spec.conditional_put_price = None;
    spec.lockup_ratchet.lockup_end_time = 0.50;
    spec.spot_grid_nodes = 121;
    spec.trading_days = 63;
    spec.compute_greeks = true;

    let base_rep = solve_regime_delisting_lending_pide(&spec).expect("primal + tangent Greeks");
    let g = base_rep.greeks;

    let mut fd_spec = spec.clone();
    fd_spec.compute_greeks = false;

    // 1. Delta & Gamma vs central spot finite differences:
    let eps_s = 1e-4 * spec.spot;
    fd_spec.spot = spec.spot + eps_s;
    let v_s_up = solve_regime_delisting_lending_pide(&fd_spec)
        .expect("spot up")
        .value;
    fd_spec.spot = spec.spot - eps_s;
    let v_s_dn = solve_regime_delisting_lending_pide(&fd_spec)
        .expect("spot dn")
        .value;
    fd_spec.spot = spec.spot;

    let fd_delta = (v_s_up - v_s_dn) / (2.0 * eps_s);
    let fd_gamma = (v_s_up - 2.0 * base_rep.value + v_s_dn) / (eps_s * eps_s);
    assert!(
        (g.delta - fd_delta).abs() < 1e-6,
        "delta {} vs FD {} (diff {:.3e})",
        g.delta,
        fd_delta,
        (g.delta - fd_delta).abs()
    );
    assert!(
        (g.gamma - fd_gamma).abs() < 1e-5,
        "gamma {} vs FD {} (diff {:.3e})",
        g.gamma,
        fd_gamma,
        (g.gamma - fd_gamma).abs()
    );
    assert!(g.delta > 0.0 && g.gamma > 0.0);

    // 2. Borrow fee DV01 vs central finite differences:
    let eps_q = 1e-5;
    fd_spec.lending.base_borrow_fee = spec.lending.base_borrow_fee + eps_q;
    let v_q_up = solve_regime_delisting_lending_pide(&fd_spec)
        .expect("q up")
        .value;
    fd_spec.lending.base_borrow_fee = spec.lending.base_borrow_fee - eps_q;
    let v_q_dn = solve_regime_delisting_lending_pide(&fd_spec)
        .expect("q dn")
        .value;
    fd_spec.lending.base_borrow_fee = spec.lending.base_borrow_fee;
    let fd_borrow_dv01 = (v_q_up - v_q_dn) / (2.0 * eps_q) * 1e-4;
    assert!(
        (g.borrow_fee_dv01 - fd_borrow_dv01).abs() < 1e-6,
        "borrow_fee_dv01 {} vs FD {}",
        g.borrow_fee_dv01,
        fd_borrow_dv01
    );
    assert!(g.borrow_fee_dv01 < 0.0);

    // 3. Recall hazard sensitivity vs central finite differences:
    let eps_rec = 1e-5;
    fd_spec.lending.recall_hazard = spec.lending.recall_hazard + eps_rec;
    let v_r_up = solve_regime_delisting_lending_pide(&fd_spec)
        .expect("rec up")
        .value;
    fd_spec.lending.recall_hazard = spec.lending.recall_hazard - eps_rec;
    let v_r_dn = solve_regime_delisting_lending_pide(&fd_spec)
        .expect("rec dn")
        .value;
    fd_spec.lending.recall_hazard = spec.lending.recall_hazard;
    let fd_recall_sens = (v_r_up - v_r_dn) / (2.0 * eps_rec);
    assert!(
        (g.recall_hazard_sensitivity - fd_recall_sens).abs() < 1e-5,
        "recall_hazard_sensitivity {} vs FD {}",
        g.recall_hazard_sensitivity,
        fd_recall_sens
    );
    assert!(g.recall_hazard_sensitivity < 0.0);

    // 4. Credit spread CS01 vs parallel credit-hazard shift central finite differences:
    // Use flat elasticity (0.0) so adding eps_h to tier_hazard_rates is an exact parallel hazard shift:
    let mut cs_spec = spec.clone();
    cs_spec.credit.spot_hazard_elasticity = 0.0;
    let cs_rep = solve_regime_delisting_lending_pide(&cs_spec).expect("cs01 base");

    let eps_h = 1e-5;
    let mut cs_fd = cs_spec.clone();
    cs_fd.compute_greeks = false;
    for h in &mut cs_fd.credit.tier_hazard_rates {
        *h += eps_h;
    }
    let v_h_up = solve_regime_delisting_lending_pide(&cs_fd)
        .expect("h up")
        .value;
    cs_fd.credit.tier_hazard_rates = cs_spec.credit.tier_hazard_rates;
    for h in &mut cs_fd.credit.tier_hazard_rates {
        *h -= eps_h;
    }
    let v_h_dn = solve_regime_delisting_lending_pide(&cs_fd)
        .expect("h dn")
        .value;
    let fd_cs01 = (v_h_up - v_h_dn) / (2.0 * eps_h) * 1e-4;
    assert!(
        (cs_rep.greeks.credit_spread_cs01 - fd_cs01).abs() < 1e-6,
        "credit_spread_cs01 {} vs FD {}",
        cs_rep.greeks.credit_spread_cs01,
        fd_cs01
    );
    assert!(cs_rep.greeks.credit_spread_cs01 < 0.0);

    // 5. Statutory rejection guards (CbPricingError::InvalidRequest):
    let mut bad_conv = spec.clone();
    bad_conv.initial_conversion_price = 0.99;
    assert!(matches!(
        solve_regime_delisting_lending_pide(&bad_conv),
        Err(CbPricingError::InvalidRequest(_))
    ));

    let mut bad_par_floor = spec.clone();
    bad_par_floor.lockup_ratchet.statutory_par_floor = 0.95;
    assert!(matches!(
        solve_regime_delisting_lending_pide(&bad_par_floor),
        Err(CbPricingError::InvalidRequest(_))
    ));

    assert!(matches!(
        ExactConversionSettlement::from_par_and_price_fen(10_000, 99),
        Err(CbPricingError::InvalidRequest(_))
    ));

    let mut bad_margin = spec.clone();
    bad_margin.lending.margin_tier = ShortMarginTier::CustomRatio(0.80);
    bad_margin.lending.enforce_post_july_2024_margin = true;
    assert!(matches!(
        solve_regime_delisting_lending_pide(&bad_margin),
        Err(CbPricingError::InvalidRequest(_))
    ));

    // Pre-July-2024 historical mode permits 80% margin when enforce_post_july_2024_margin is false:
    bad_margin.lending.enforce_post_july_2024_margin = false;
    assert!(solve_regime_delisting_lending_pide(&bad_margin).is_ok());

    let mut bad_lockup = spec.clone();
    bad_lockup.lockup_ratchet.lockup_end_time = spec.maturity + 0.1;
    assert!(matches!(
        solve_regime_delisting_lending_pide(&bad_lockup),
        Err(CbPricingError::InvalidRequest(_))
    ));
}

#[test]
fn neeq_t0_termination_applies_tier_haircut_to_straight_bond_floor() {
    // Regression for missing tier_haircut at t = 0 Parisian termination and DelistedNeeq:
    // spot = 0.20, SubInstitutional (haircut 0.72), initial_parisian_days = 20 (= d_max).
    let parisian_spec = RegimeDelistingLendingPideSpec {
        spot: 0.20,
        initial_rating: CreditSuitabilityTier::SubInstitutional,
        initial_parisian_days: 20,
        ..Default::default()
    };
    let rep_par = solve_regime_delisting_lending_pide(&parisian_spec).expect("t=0 parisian");
    let expected_floor = parisian_spec.delisting.neeq_recovery_value(
        parisian_spec.par_value,
        0.0,
        parisian_spec.spot,
        parisian_spec.initial_rating,
    );
    assert!(
        (rep_par.straight_bond_floor - expected_floor).abs() < 1e-12,
        "straight_bond_floor {} vs expected {expected_floor}",
        rep_par.straight_bond_floor
    );
    assert!(
        (rep_par.straight_bond_floor - 18.0).abs() < 1e-12,
        "SubInstitutional NEEQ floor should be 100 * 0.25 * 0.72 = 18.0, got {}",
        rep_par.straight_bond_floor
    );
    assert!(
        rep_par.value >= rep_par.straight_bond_floor,
        "convertible value {} must be >= straight_bond_floor {}",
        rep_par.value,
        rep_par.straight_bond_floor
    );

    // Verify all credit suitability tiers under BOTH DelistedNeeq venue and initial_parisian_days == d_max.
    for tier in [
        CreditSuitabilityTier::Aaa,
        CreditSuitabilityTier::AaPlus,
        CreditSuitabilityTier::Aa,
        CreditSuitabilityTier::AaMinus,
        CreditSuitabilityTier::SubInstitutional,
    ] {
        let mut s_delisted = parisian_spec.clone();
        s_delisted.initial_venue = ChinaVenueRegime::DelistedNeeq;
        s_delisted.initial_rating = tier;
        s_delisted.initial_parisian_days = 0;
        let r_del = solve_regime_delisting_lending_pide(&s_delisted).expect("delisted venue");

        let mut s_clock = parisian_spec.clone();
        s_clock.initial_venue = ChinaVenueRegime::MainBoard;
        s_clock.initial_rating = tier;
        s_clock.initial_parisian_days = s_clock.delisting.max_consecutive_days;
        let r_clk = solve_regime_delisting_lending_pide(&s_clock).expect("parisian d_max");

        let exp_floor = s_delisted.delisting.neeq_recovery_value(
            s_delisted.par_value,
            0.0,
            s_delisted.spot,
            tier,
        );
        assert!((r_del.straight_bond_floor - exp_floor).abs() < 1e-12);
        assert!((r_clk.straight_bond_floor - exp_floor).abs() < 1e-12);
        assert!(r_del.value >= r_del.straight_bond_floor);
        assert!(r_clk.value >= r_clk.straight_bond_floor);
        assert!((r_del.value - r_clk.value).abs() < 1e-12);
    }
}

fn two_close_spec() -> RegimeDelistingLendingPideSpec {
    let mut s = RegimeDelistingLendingPideSpec {
        maturity: 1.,
        spot: 1.,
        redemption_value: 100.,
        coupon_rate: 0.,
        dividend_yield: 0.,
        risk_free_rate: 0.,
        base_volatility: 0.01,
        spot_grid_nodes: 61,
        trading_days: 2,
        rannacher_steps: 0,
        lending: SecuritiesLendingFrictionSpec::zero_friction(),
        ..Default::default()
    };
    s.credit.tier_hazard_rates = [0.; 5];
    s.credit.tier_suitability_spreads = [0.; 5];
    s.credit.spot_hazard_elasticity = 0.;
    s.lockup_ratchet.lockup_end_time = 1.;
    s.delisting.face_value_threshold = 0.;
    s.delisting.max_consecutive_days = 2;
    s
}

#[test]
fn off_grid_cash_and_audits_keep_their_own_dates_and_two_closes() {
    let mut s = two_close_spec();
    s.coupon_schedule = vec![(0.01, 11.), (0.25, 3.), (0.25, 2.)];
    let r = solve_regime_delisting_lending_pide(&s).unwrap();
    assert!((r.straight_bond_floor - 116.).abs() < 1e-10);
    // Coupons add exposure to a parallel hazard shift only until payment.
    assert!((r.greeks.credit_spread_sensitivity() + 65. + 11. * 0.01 + 5. * 0.25).abs() < 1e-9);
    s.delisting.face_value_threshold = 1000.;
    s.delisting.neeq_equity_beta = 0.;
    let r = solve_regime_delisting_lending_pide(&s).unwrap();
    // Two closes, irrespective of how many coupon dates split the day.
    assert!((r.straight_bond_floor - (23. + 16.)).abs() < 1e-10);
    s.delisting.face_value_threshold = 0.;
    s.coupon_schedule.clear();
    s.lockup_ratchet.mna_shortfall_audit_times = vec![0.4, 0.5];
    s.lockup_ratchet.mna_shortfall_probability = 1.;
    s.lockup_ratchet.mna_shortfall_cancel_fraction = 0.5;
    s.lockup_ratchet.mna_lot_units = 10;
    let r = solve_regime_delisting_lending_pide(&s).unwrap();
    // A(v) = v/2 + 1/10. Each of the two audits settles once.
    assert!((r.value - 25.15).abs() < 1e-8);
    assert!((r.straight_bond_floor - 25.15).abs() < 1e-10);
    s.par_value *= 2.;
    s.redemption_value *= 2.;
    let doubled = solve_regime_delisting_lending_pide(&s).unwrap();
    assert!((doubled.value - 2. * r.value).abs() < 1e-10);
    assert!((doubled.straight_bond_floor - 2. * r.straight_bond_floor).abs() < 1e-10);
}

#[test]
fn subday_curve_knots_split_the_rollback_without_advancing_the_clock() {
    let mut s = two_close_spec();
    s.rate_curve_knots = vec![(0., 0.), (0.25, 0.1), (0.50, 0.)];
    let r = solve_regime_delisting_lending_pide(&s).unwrap();
    // Two quarter-year CN steps through a triangular short-rate pulse.
    let expected = 100. * (1. - 0.0125) / (1. + 0.0125);
    assert!((r.straight_bond_floor - expected).abs() < 1e-10);
    s.rannacher_steps = usize::MAX;
    let full = solve_regime_delisting_lending_pide(&s).unwrap();
    s.rannacher_steps = s.trading_days;
    assert_eq!(full, solve_regime_delisting_lending_pide(&s).unwrap());
}

#[test]
fn a_partial_picard_solution_does_not_certify_an_active_policy() {
    let mut s = two_close_spec();
    s.policy_tolerance = 1e-13;
    s.solver_mode = NonlinearHjbSolverMode::PicardFixedPoint;
    s.max_nonlinear_iterations = 15;
    s.risk_free_rate = 1e-5;
    assert!(matches!(
        solve_regime_delisting_lending_pide(&s),
        Err(CbPricingError::Solver(_))
    ));
    s.max_nonlinear_iterations = 100;
    let r = solve_regime_delisting_lending_pide(&s).unwrap();
    assert!(r.max_complementarity_residual < 1e-11);
}

#[test]
fn exercise_windows_and_terminal_resets_cannot_fall_between_day_closes() {
    let mut s = two_close_spec();
    s.credit.downgrade_put = Some(RatingDowngradePutSpec {
        trigger_tier: s.initial_rating,
        start_time: 0.25,
        end_time: 0.35,
        put_price: 180.,
    });
    let r = solve_regime_delisting_lending_pide(&s).unwrap();
    assert!((r.value - 180.).abs() < 1e-8);
    assert!((r.straight_bond_floor - 100.).abs() < 1e-10);
    s.credit.downgrade_put = None;
    s.conditional_put_price = Some(150.);
    s.conditional_put_trigger_ratio = 2.;
    s.soft_call_trigger_ratio = 0.01;
    s.soft_call_price = Some(90.);
    for t in [0., 1.] {
        s.conditional_put_start_time = t;
        s.soft_call_start_time = t;
        // The regime solver protects the holder floor on crossing obstacles.
        let r = solve_regime_delisting_lending_pide(&s).unwrap();
        assert!((r.value - 150.).abs() < 1e-8);
    }
    s.conditional_put_price = None;
    let r = solve_regime_delisting_lending_pide(&s).unwrap();
    assert!((r.value - 100.).abs() < 1e-8);
    s.soft_call_price = None;
    s.redemption_value = 5.;
    s.spot = 3.;
    s.lockup_ratchet.reset_propensity = 1.;
    for t in [0.01, 0.98, 1.] {
        s.lockup_ratchet.reset_observation_times = vec![t];
        // At vanishing volatility the active reset sets K=S.
        let r = solve_regime_delisting_lending_pide(&s).unwrap();
        assert!((r.value - 100.).abs() < 1e-3, "t={t} v={}", r.value);
    }
}

#[test]
fn projected_opening_conversion_has_the_parity_greeks() {
    let mut s = two_close_spec();
    s.spot = 13.7;
    s.soft_call_price = Some(100.);
    s.soft_call_trigger_ratio = 1.;
    s.soft_call_start_time = 0.;
    s.lockup_ratchet.lockup_end_time = 0.;
    let r = solve_regime_delisting_lending_pide(&s).unwrap();
    assert_eq!(r.value, r.parity_value);
    assert_eq!(r.greeks.delta, 10.);
    assert_eq!(r.greeks.gamma, 0.);
    assert_eq!(r.greeks.credit_spread_cs01, 0.);
}

#[test]
fn asymmetric_log_bands_use_centered_variance_in_ordinary_and_extreme_units() {
    let mut s = two_close_spec();
    s.trading_days = 1;
    s.initial_venue = ChinaVenueRegime::Bse;
    // Integrate x and x² against N(0,4) on [log(.7), log(1.3)]
    // and add the two clipped tails as point masses.
    s.base_volatility = 2.;
    let r = solve_regime_delisting_lending_pide(&s).unwrap();
    let mean: f64 = -0.041356269708916586;
    let second: f64 = 0.08961363200074708;
    assert!((r.effective_venue_volatility - (second - mean * mean).sqrt()).abs() < 2e-14);
    s.base_volatility = 1e200;
    let r = solve_regime_delisting_lending_pide(&s).unwrap();
    // Equal masses at the two ends of the interval.
    assert!((r.effective_venue_volatility - 0.5 * (1.3_f64 / 0.7).ln()).abs() < 2e-14);
}

#[test]
fn projected_fen_rounds_contract_decimals_and_rejects_saturation() {
    let mut s = two_close_spec();
    s.initial_venue = ChinaVenueRegime::DelistedNeeq;
    s.initial_conversion_price = 1.005;
    let r = solve_regime_delisting_lending_pide(&s).unwrap();
    assert_eq!(r.exact_initial_settlement.conv_price_fen, 101);
    s.par_value = 1e70;
    assert!(solve_regime_delisting_lending_pide(&s).is_err());
    assert!(ExactConversionSettlement::apply_corporate_actions_fen(99, &[]).is_err());
    let mut forged = r.exact_initial_settlement;
    forged.par_fen = -101;
    forged.odd_lot_fen = 0;
    forged.shares = -1;
    assert!(!forged.is_conserved());
}
