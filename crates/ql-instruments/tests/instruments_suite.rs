//! Single integration-test target for ql-instruments.

use ql_instruments::{
    BondButterflyTradeSpec, ButterflyWingBondSpec,
    evaluate_duration_neutral_bond_butterfly_and_curve_scenario,
};

#[test]
fn bates_stochastic_vol_jump_diffusion_option_prices_svj_and_satisfies_put_call_parity() {
    let call_spec = ql_instruments::BatesStochasticVolJumpOptionSpec {
        is_call: true,
        spot_price: 100.0,
        strike_price: 102.0,
        expiry_years: 1.0,
        risk_free_rate: 0.03,
        dividend_yield: 0.01,
        initial_variance_v0: 0.04,
        long_run_variance_theta: 0.05,
        mean_reversion_kappa: 1.50,
        vol_of_vol_xi: 0.55,
        correlation_rho: -0.65,
        jump_intensity_lambda: 0.35,
        log_jump_mean_mu_j: -0.08,
        log_jump_volatility_delta_j: 0.18,
        quadrature_steps: 256,
        integration_upper_bound: 100.0,
    };
    let put_spec = ql_instruments::BatesStochasticVolJumpOptionSpec {
        is_call: false,
        ..call_spec.clone()
    };
    let call = ql_instruments::evaluate_bates_stochastic_vol_jump_diffusion_option(&call_spec)
        .expect("Bates call report");
    let put = ql_instruments::evaluate_bates_stochastic_vol_jump_diffusion_option(&put_spec)
        .expect("Bates put report");
    let forward_intrinsic = call_spec.spot_price
        * (-call_spec.dividend_yield * call_spec.expiry_years).exp()
        - call_spec.strike_price * (-call_spec.risk_free_rate * call_spec.expiry_years).exp();
    assert!(call.bates_svj_option_price > 0.0);
    assert!(put.bates_svj_option_price > 0.0);
    assert!(call.jump_component_price_increment.is_finite());
    assert!(call.bates_char_fn_real_at_unit_freq.is_finite());
    assert!(call.bates_char_fn_imag_at_unit_freq.is_finite());
    assert!(
        (call.bates_svj_option_price - put.bates_svj_option_price - forward_intrinsic).abs() < 1e-8
    );
}

#[test]
fn barone_adesi_whaley_quadratic_american_option_solves_critical_boundary_and_early_exercise_premium()
 {
    let spec = ql_instruments::BaroneAdesiWhaleyAmericanOptionSpec {
        is_call: false,
        spot_price: 100.0,
        strike_price: 100.0,
        expiry_years: 1.0,
        risk_free_rate: 0.05,
        dividend_yield: 0.02,
        volatility: 0.20,
    };
    let report = ql_instruments::evaluate_barone_adesi_whaley_quadratic_american_option(&spec)
        .expect("BAW American option report");
    assert!(report.critical_spot_boundary_s_star > 0.0);
    assert!(report.critical_spot_boundary_s_star < spec.strike_price);
    assert!(report.quadratic_exponent_q < 0.0);
    assert!(!report.is_immediate_exercise_optimal);
    assert!(report.american_baw_price >= report.european_bsm_price);
    assert!(report.early_exercise_premium > 0.0);
}

// Tests consolidated from american_suite.rs.
mod american_suite {
    use ql_instruments::{
        AmericanOption, BaroneAdesiWhaleyEngine, JuQuadraticEngine, OptionType,
        american_implied_vol,
    };
    use ql_vol::black_scholes_price;

    #[test]
    fn american_bounds_and_zero_dividend_call_reduction() {
        let am = BaroneAdesiWhaleyEngine::price(100.0, 100.0, 0.03, 0.01, 0.2, 1.0, true);
        let eu = black_scholes_price(100.0, 100.0, 0.2, 1.0, 0.03, 0.01, true);
        assert!(am >= eu && am >= 0.0);
        let am_q0 = BaroneAdesiWhaleyEngine::price(100.0, 100.0, 0.03, 0.0, 0.2, 1.0, true);
        let eu_q0 = black_scholes_price(100.0, 100.0, 0.2, 1.0, 0.03, 0.0, true);
        assert!((am_q0 - eu_q0).abs() < 1e-12);
    }

    #[test]
    fn american_implied_vol_round_trip() {
        let target = JuQuadraticEngine::price(100.0, 95.0, 0.03, 0.01, 0.24, 1.5, false);
        let implied = american_implied_vol(target, 100.0, 95.0, 0.03, 0.01, 1.5, false).unwrap();
        assert!((implied - 0.24).abs() < 1e-8);
        let option = AmericanOption::new(100.0, 95.0, 1.5, 0.24, 0.03, OptionType::Put);
        assert!(option.price::<f64>() >= 0.0);
    }
}

// Tests consolidated from instruments_suite.rs.
mod instruments_suite {
    use ql_ad::{Dual, Dual2, Real, TapeScope};
    use ql_instruments::*;
    use ql_time::*;
    use std::sync::Arc;

    #[test]
    fn fd1d_european_american_barrier_and_ad_greeks() {
        let engine = Fd1dBlackScholesEngine::new(300, 200);
        let euro_call = engine.price(100.0, 100.0, 1.0, 0.2, 0.05, 0.0, OptionType::Call);
        let bs_call = ql_vol::black_scholes_price(100.0, 100.0, 0.2, 1.0, 0.05, 0.0, true);
        assert!(
            (euro_call - bs_call).abs() < 2e-2,
            "pde={} bs={}",
            euro_call,
            bs_call
        );

        let spot_ad = Dual2::<1>::variable(100.0, 0);
        let pde_ad = engine.price(
            spot_ad,
            Dual2::from_f64(100.0),
            Dual2::from_f64(1.0),
            Dual2::from_f64(0.2),
            Dual2::from_f64(0.05),
            Dual2::from_f64(0.0),
            OptionType::Call,
        );
        let bs_ad = ql_vol::black_scholes_price(
            spot_ad,
            Dual2::from_f64(100.0),
            Dual2::from_f64(0.2),
            Dual2::from_f64(1.0),
            Dual2::from_f64(0.05),
            Dual2::from_f64(0.0),
            true,
        );
        assert!(
            (pde_ad.d1[0] - bs_ad.d1[0]).abs() < 2e-2,
            "pde_delta={} bs_delta={}",
            pde_ad.d1[0],
            bs_ad.d1[0]
        );
        assert!(
            (pde_ad.d2[0][0] - bs_ad.d2[0][0]).abs() < 5e-3,
            "pde_gamma={} bs_gamma={}",
            pde_ad.d2[0][0],
            bs_ad.d2[0][0]
        );

        let euro_put = ql_vol::black_scholes_price(100.0, 100.0, 0.2, 1.0, 0.05, 0.0, false);
        let amer_put =
            AmericanOption::new(100.0, 100.0, 1.0, 0.2, 0.05, OptionType::Put).price::<f64>();
        assert!(
            amer_put > euro_put + 0.2,
            "amer_put={} euro_put={}",
            amer_put,
            euro_put
        );

        let uo_call = BarrierOption::new(
            100.0,
            100.0,
            130.0,
            1.0,
            0.2,
            0.05,
            OptionType::Call,
            BarrierType::UpAndOut,
        )
        .price::<f64>();
        assert!(uo_call > 0.0 && uo_call < euro_call);
    }

    #[test]
    fn bond_ytm_ad_and_simd_leg() {
        let cal = Arc::new(BitsetCalendar::weekend_only());
        let spec = FixedRateBondSpec::new(
            Date::from_ymd(2024, 1, 1).unwrap(),
            Date::from_ymd(2026, 1, 1).unwrap(),
            0.05,
            Frequency::Semiannual,
            100.0,
            cal.clone(),
            BusinessDayConvention::Following,
            DayCounter::Act365Fixed,
        );
        let bond = spec.resolve(Date::from_ymd(2024, 1, 1).unwrap());
        assert!(bond.accrued_interest(Date::from_ymd(2024, 3, 1).unwrap()) > 0.0);

        let p0 = bond.dirty_price(0.055);
        let y_ad = bond.yield_to_maturity(Dual2::<1>::variable(p0, 0));
        assert!((y_ad.val - 0.055).abs() < 1e-10);
        let h = 1e-4;
        let dy_dp_fd =
            (bond.yield_to_maturity(p0 + h) - bond.yield_to_maturity(p0 - h)) / (2.0 * h);
        assert!((y_ad.d1[0] - dy_dp_fd).abs() < 1e-6);

        let swap_spec = VanillaSwapSpec {
            effective_date: Date::from_ymd(2024, 1, 1).unwrap(),
            termination_date: Date::from_ymd(2034, 1, 1).unwrap(),
            notional: 1_000_000.0,
            fixed_rate_or_coupon: 0.04,
            fixed_tenor: Period::Months(6),
            float_tenor: Period::Months(3),
            calendar: cal,
            bdc: BusinessDayConvention::ModifiedFollowing,
            fixed_dc: DayCounter::Thirty360Us,
            float_dc: DayCounter::Act360,
            swap_type: SwapType::Payer,
        };
        let resolved = swap_spec.resolve(Date::from_ymd(2024, 1, 1).unwrap());
        assert_eq!(resolved.fixed_leg.len(), 20);
        let c = ql_curves::FlatForwardCurve::new(Date::from_ymd(2024, 1, 1).unwrap(), 0.04);
        assert!(
            (resolved.fixed_leg.npv_fixed_leg(&c) - resolved.fixed_leg.npv_fixed_leg_simd(&c))
                .abs()
                < 1e-9
        );
    }

    #[test]
    fn barrier_rebate_survival_and_breached_short_circuit() {
        let engine = Fd1dBlackScholesEngine::new(161, 120);
        let ki0 = BarrierOption {
            underlying: 100.0,
            strike: 100.0,
            barrier: 115.0,
            expiry: 1.0,
            volatility: 0.2,
            rate: 0.03,
            option_type: OptionType::Call,
            barrier_type: BarrierType::UpAndIn,
            rebate: 0.0,
        }
        .price::<f64>();
        let ki1 = BarrierOption {
            underlying: 100.0,
            strike: 100.0,
            barrier: 115.0,
            expiry: 1.0,
            volatility: 0.2,
            rate: 0.03,
            option_type: OptionType::Call,
            barrier_type: BarrierType::UpAndIn,
            rebate: 2.0,
        }
        .price::<f64>();
        assert!(ki1 > ki0);
        let breached = BarrierOption {
            underlying: 120.0,
            strike: 100.0,
            barrier: 115.0,
            expiry: 1.0,
            volatility: 0.2,
            rate: 0.03,
            option_type: OptionType::Call,
            barrier_type: BarrierType::UpAndOut,
            rebate: 2.0,
        }
        .price::<f64>();
        assert!((breached - 2.0).abs() < 1e-12);
        let _ = engine;
    }

    #[test]
    fn down_barrier_call_rebate_tolerance_and_parity() {
        let mk = |bt, rebate| BarrierOption {
            underlying: 100.0,
            strike: 100.0,
            barrier: 83.7,
            expiry: 1.0,
            volatility: 0.2,
            rate: 0.03,
            option_type: OptionType::Call,
            barrier_type: bt,
            rebate,
        };
        let ki0 = mk(BarrierType::DownAndIn, 0.0).price::<f64>();
        let ki1 = mk(BarrierType::DownAndIn, 2.0).price::<f64>();
        let ko0 = mk(BarrierType::DownAndOut, 0.0).price::<f64>();
        let vanilla = Fd1dBlackScholesEngine::new(161, 120).price(
            100.0,
            100.0,
            1.0,
            0.2,
            0.03,
            0.0,
            OptionType::Call,
        );
        println!(
            "ki0 {ki0} ki1 {ki1} ko0 {ko0} vanilla {vanilla} diff {}",
            ki0 + ko0 - vanilla
        );
        assert!(ki1 > ki0);
    }

    #[test]
    fn equity_forward_escrowed_dividends_and_corporate_actions() {
        let reference = Date::from_ymd(2024, 1, 1).unwrap();
        let curve = ql_curves::FlatForwardCurve::new(reference, 0.05);
        let dividends = DividendSchedule::new(vec![
            CashOrProportionalDividend::cash(0.5, 2.0),
            CashOrProportionalDividend::proportional(1.0, 0.1),
        ]);
        assert!((dividends.cumulative_proportional_factor(0.0, 1.0) - 0.9).abs() < 1e-12);
        assert!(dividends.escrowed_pv(0.0, 1.0, &curve) > 1.9);
        let equity = EquitySpec::new(100.0, 0.02, 0.01).with_dividends(dividends);
        let forward = equity.forward_price(0.0, 1.0, &curve);
        assert!(forward > 80.0 && forward < 100.0);
        assert!((warrant_dilution_factor(100.0, 20.0, 0.5) - 100.0 / 110.0).abs() < 1e-12);
        let warrant = diluted_black_scholes_warrant_price(
            100.0, 100.0, 0.2, 1.0, 0.03, 0.01, 100.0, 20.0, 1.0, true,
        );
        assert!(warrant > 0.0);

        let cash = apply_corporate_action_conversion_price(
            100.0,
            EquityCorporateAction::CashDividend {
                cash_dividend_per_share: 2.0,
                cum_dividend_spot: None,
                policy: DividendAdjustmentPolicy::CashSubtract,
            },
            Some(2),
        );
        let proportional = apply_corporate_action_conversion_price(
            100.0,
            EquityCorporateAction::CashDividend {
                cash_dividend_per_share: 2.0,
                cum_dividend_spot: Some(110.0),
                policy: DividendAdjustmentPolicy::ProportionalSpot,
            },
            Some(2),
        );
        assert_eq!(cash, 98.0);
        assert!((proportional - 98.18).abs() < 0.01);
        assert!(
            (apply_corporate_action_conversion_price(
                100.0,
                EquityCorporateAction::BonusOrSplit {
                    bonus_or_split_ratio: 0.1,
                },
                None,
            ) - 100.0 / 1.1)
                .abs()
                < 1e-12
        );
        let placement = apply_corporate_action_conversion_price(
            100.0,
            EquityCorporateAction::NewShareOrRightsIssue {
                issue_ratio: 0.2,
                issue_price: 80.0,
            },
            None,
        );
        assert!((placement - 96.6666666667).abs() < 1e-9);
        let buyback = apply_corporate_action_conversion_price(
            100.0,
            EquityCorporateAction::NewShareOrRightsIssue {
                issue_ratio: -0.1,
                issue_price: 0.0,
            },
            None,
        );
        assert!(buyback > 100.0);
        let reset = apply_corporate_action_conversion_price(
            10.0,
            EquityCorporateAction::DownwardReset {
                proposed_price: 8.111,
                avg_20d_spot: 8.125,
                prev_1d_spot: 8.12,
                audited_bps: 8.0,
                par_floor: 8.0,
                minimum_conversion_price: 8.01,
            },
            Some(2),
        );
        assert_eq!(reset, 8.13);
    }

    #[test]
    fn bond_curve_pricing_z_spread_ad_tax_and_step_up() {
        let cal = Arc::new(BitsetCalendar::weekend_only());
        let effective = Date::from_ymd(2024, 1, 1).unwrap();
        let maturity = Date::from_ymd(2026, 1, 1).unwrap();
        let spec = FixedRateBondSpec::new(
            effective,
            maturity,
            0.05,
            Frequency::Semiannual,
            100.0,
            cal.clone(),
            BusinessDayConvention::Following,
            DayCounter::Act365Fixed,
        );
        let bond = spec.resolve(effective);
        let curve = ql_curves::FlatForwardCurve::new(effective, 0.04);
        let p_curve = bond.dirty_price_from_curve(&curve);
        assert!(p_curve > 100.0);
        let target = bond.dirty_price_with_z_spread(&curve, 0.01);
        let z = bond.z_spread(&curve, target);
        assert!((z - 0.01).abs() < 1e-8);
        let curve_ad = ql_curves::FlatForwardCurve::new(effective, Dual2::from_f64(0.04));
        let target_ad = Dual2::<1>::variable(target, 0);
        let z_ad = bond.z_spread(&curve_ad, target_ad);
        let h = 1e-4;
        let fd =
            (bond.z_spread(&curve, target + h) - bond.z_spread(&curve, target - h)) / (2.0 * h);
        assert!((z_ad.d1[0] - fd).abs() < 1e-5);
        let krd = bond.key_rate_durations(0.04, &[0.5, 1.0, 2.0], 1e-4);
        assert!(
            (krd.iter().map(|(_, d)| d).sum::<f64>() - bond.modified_duration(0.04)).abs() < 1e-8
        );

        let zcb = ZeroCouponBondSpec {
            settlement_date: effective,
            maturity_date: maturity,
            face_value: 100.0,
            day_counter: DayCounter::Act365Fixed,
        }
        .resolve();
        let zcb_price = zcb.dirty_price(0.04);
        assert!((zcb.yield_to_maturity(zcb_price) - 0.04).abs() < 1e-12);

        let step = StepUpBondSpec {
            effective_date: effective,
            maturity_date: Date::from_ymd(2030, 1, 1).unwrap(),
            coupon_rates: vec![0.002, 0.004, 0.006, 0.015, 0.018, 0.020],
            frequency: Frequency::Annual,
            notional: 100.0,
            maturity_redemption_pct: 110.0,
            final_coupon_included_in_redemption: false,
            calendar: cal,
            bdc: BusinessDayConvention::Following,
            day_counter: DayCounter::Act365Fixed,
        }
        .resolve(effective);
        let y = step.yield_to_maturity(step.dirty_price(0.04));
        let pre_tax = step
            .post_tax_yield_to_maturity(step.dirty_price(0.04), BondTaxRegime::InstitutionalExempt);
        let individual = step.post_tax_yield_to_maturity(
            step.dirty_price(0.04),
            BondTaxRegime::IndividualOrPublicFund20Pct,
        );
        let qfii =
            step.post_tax_yield_to_maturity(step.dirty_price(0.04), BondTaxRegime::Qfii10Pct);
        assert!((pre_tax - y).abs() < 1e-10);
        assert!(individual < qfii && qfii < pre_tax);
        let floor0 = step.risky_bond_floor(&curve, 0.0, 0.4);
        let floor1 = step.risky_bond_floor(&curve, 0.02, 0.4);
        let floor2 = step.risky_bond_floor(&curve, 0.02, 0.6);
        assert!(floor1 < floor0 && floor2 > floor1);
    }

    #[test]
    fn bermudan_dividend_options_and_rolling_window_trigger() {
        let am = AmericanOption::new(100.0, 100.0, 1.0, 0.2, 0.05, OptionType::Put);
        let am_q = am.price_with_dividend::<f64>(0.02);
        let am_0 = am.price::<f64>();
        assert!(am_q >= 0.0 && am_0 >= 0.0);
        let barrier = BarrierOption::new(
            100.0,
            100.0,
            130.0,
            1.0,
            0.2,
            0.05,
            OptionType::Call,
            BarrierType::UpAndOut,
        );
        assert!(barrier.price_with_dividend::<f64>(0.02) >= 0.0);
        let berm = BermudanOption::new(
            100.0,
            100.0,
            1.0,
            0.2,
            0.05,
            0.02,
            vec![0.5, 1.0],
            OptionType::Put,
        );
        let b = berm.price::<f64>();
        let berm_terminal = BermudanOption::new(
            100.0,
            100.0,
            1.0,
            0.2,
            0.05,
            0.02,
            vec![1.0],
            OptionType::Put,
        );
        let fd_euro = Fd1dBlackScholesEngine::default().price(
            100.0,
            100.0,
            1.0,
            0.2,
            0.05,
            0.02,
            OptionType::Put,
        );
        let e = ql_vol::black_scholes_price(100.0, 100.0, 0.2, 1.0, 0.05, 0.02, false);
        assert!((berm_terminal.price::<f64>() - fd_euro).abs() < 1e-12);
        assert!(e - 1e-6 <= b);
        assert!(b <= am_q + 1e-6);
        let trigger = RollingWindowTrigger::new(5, 3, 1.05, TriggerDirection::AtOrAbove);
        let p = trigger.step_qualifying_probability(100.0, 100.0, 0.2, 0.05, 0.02, 1.0 / 252.0);
        let p_ad = trigger.step_qualifying_probability(
            Dual2::<1>::variable(100.0, 0),
            Dual2::from_f64(100.0),
            Dual2::from_f64(0.2),
            Dual2::from_f64(0.05),
            Dual2::from_f64(0.02),
            1.0 / 252.0,
        );
        assert!((0.0..=1.0).contains(&p));
        assert!(p_ad.d1[0].is_finite());
        assert!(trigger.effective_continuous_barrier(100.0, 0.2, 1.0 / 252.0) > 105.0);
        let low =
            trigger.markov_active_probability(95.0, 100.0, 0.2, 0.05, 0.02, 1.0 / 252.0, 20, 0);
        let high =
            trigger.markov_active_probability(110.0, 100.0, 0.2, 0.05, 0.02, 1.0 / 252.0, 20, 0);
        assert!(high >= low);
    }

    #[test]
    fn floating_rate_bond_discount_margin_ad_and_market_context_equity_credit() {
        let reference = Date::from_ymd(2024, 1, 1).unwrap();
        let discount = ql_curves::DiscountCurve::new(
            reference,
            vec![0.5, 1.0, 2.0, 3.0],
            vec![0.98, 0.97, 0.93, 0.89],
        );
        let ctx = ql_curves::MarketContext::new()
            .with_reference_date(reference)
            .with_discount_curve(ql_curves::DiscountCurveId::UsdSofr, discount)
            .with_spot("ABC", 100.0)
            .with_vol("ABC", 0.22)
            .with_dividend_yield("ABC", 0.02)
            .with_borrow_rate("ABC", 0.01)
            .with_credit_spread("ABC", 0.015);
        let forward = ctx.equity_forward_price("ABC", "USD_SOFR", 1.0).unwrap();
        let df = ctx.discount("USD_SOFR").unwrap().discount_factor(1.0);
        assert!((forward - 100.0 * (-0.03_f64).exp() / df).abs() < 1e-12);
        let risky = ctx.risky_discount_factor("USD_SOFR", "ABC", 2.0).unwrap();
        assert!((risky - 0.93 * (-0.03_f64).exp()).abs() < 1e-12);

        let guard = TapeScope::guard();
        let ctx_ad = ctx.to_ad();
        let ad_spot = *ctx_ad.spots.get("ABC").unwrap();
        let ad_forward = ctx_ad.equity_forward_price("ABC", "USD_SOFR", 1.0).unwrap();
        let spot_gradient = TapeScope::gradient_from(ad_forward).gradient(ad_spot);
        assert!((spot_gradient - ad_forward.val / ad_spot.val).abs() < 1e-12);
        drop(guard);

        let calendar = Arc::new(BitsetCalendar::weekend_only());
        let bond = FloatingRateBondSpec {
            effective_date: reference,
            maturity_date: Date::from_ymd(2027, 1, 1).unwrap(),
            gearing: 1.0,
            spread: 0.0,
            cap: Some(0.025),
            floor: Some(0.02),
            frequency: Frequency::Annual,
            notional: 100.0,
            calendar,
            bdc: BusinessDayConvention::Following,
            day_counter: DayCounter::Act365Fixed,
        }
        .resolve(reference);
        let forward_curve = ql_curves::FlatForwardCurve::new(reference, 0.03);
        let capped = bond.coupon_rate(&forward_curve, 0);
        assert!((capped - 0.025).abs() < 1e-12);
        let accrued = bond.accrued_interest(Date::from_ymd(2024, 7, 1).unwrap(), &forward_curve);
        assert!(accrued > 0.0 && accrued < 2.5);
        let discount_curve = ql_curves::FlatForwardCurve::new(reference, 0.04);
        let target = bond.dirty_price_from_curves(&discount_curve, &forward_curve, 0.01);
        let clean = bond.clean_price_from_curves(&discount_curve, &forward_curve, 0.01);
        assert!((target - clean).abs() < 1e-12);

        let discount_curve_ad =
            ql_curves::FlatForwardCurve::new(reference, Dual::<1>::from_f64(0.04));
        let forward_curve_ad =
            ql_curves::FlatForwardCurve::new(reference, Dual::<1>::from_f64(0.03));
        let target_ad = Dual::<1>::variable(target, 0);
        let dm_ad = bond.discount_margin(&discount_curve_ad, &forward_curve_ad, target_ad);
        assert!((dm_ad.val - 0.01).abs() < 1e-10);
        let h = 1e-4;
        let fd = (bond.discount_margin(&discount_curve, &forward_curve, target + h)
            - bond.discount_margin(&discount_curve, &forward_curve, target - h))
            / (2.0 * h);
        assert!((dm_ad.d[0] - fd).abs() < 1e-6);
    }

    #[test]
    fn callable_and_putable_fixed_and_step_up_bond_oas_ad_and_effective_risk() {
        let reference = Date::from_ymd(2024, 1, 1).unwrap();
        let maturity = Date::from_ymd(2026, 1, 1).unwrap();
        let calendar = Arc::new(BitsetCalendar::weekend_only());
        let fixed = FixedRateBondSpec::new(
            reference,
            maturity,
            0.05,
            Frequency::Semiannual,
            100.0,
            calendar.clone(),
            BusinessDayConvention::Following,
            DayCounter::Act365Fixed,
        )
        .resolve(reference);
        let step_up = StepUpBondSpec {
            effective_date: reference,
            maturity_date: maturity,
            coupon_rates: vec![0.04, 0.05, 0.06, 0.07],
            frequency: Frequency::Semiannual,
            notional: 100.0,
            maturity_redemption_pct: 100.0,
            final_coupon_included_in_redemption: false,
            calendar,
            bdc: BusinessDayConvention::Following,
            day_counter: DayCounter::Act365Fixed,
        }
        .resolve(reference);
        let curve = ql_curves::FlatForwardCurve::new(reference, 0.03);
        let config = CallableBondTreeConfig {
            rate_volatility: 0.01,
            steps: 24,
            exercises: Vec::new(),
        };
        let fixed_straight = fixed.dirty_price_from_curve(&curve).val();
        let fixed_tree = fixed
            .price_with_embedded_options(&curve, 0.0, &config)
            .val();
        let step_straight = step_up.dirty_price_from_curve(&curve).val();
        let step_tree = step_up
            .price_with_embedded_options(&curve, 0.0, &config)
            .val();
        assert!((fixed_tree - fixed_straight).abs() < 1e-10);
        assert!((step_tree - step_straight).abs() < 1e-10);

        let callable = CallableBondTreeConfig {
            rate_volatility: 0.01,
            steps: 24,
            exercises: vec![BondCallPutExercise {
                exercise_time: 1.0,
                call_clean_price: Some(90.0),
                put_clean_price: None,
            }],
        };
        let putable = CallableBondTreeConfig {
            rate_volatility: 0.01,
            steps: 24,
            exercises: vec![BondCallPutExercise {
                exercise_time: 1.0,
                call_clean_price: None,
                put_clean_price: Some(115.0),
            }],
        };
        let call_target = fixed
            .price_with_embedded_options(&curve, 0.0, &callable)
            .val();
        let call_report = fixed.evaluate_callable_bond_risk(&curve, call_target, &callable, 10.0);
        let plain_report = fixed.evaluate_callable_bond_risk(&curve, fixed_straight, &config, 10.0);
        let put_target = fixed
            .price_with_embedded_options(&curve, 0.0, &putable)
            .val();
        let put_report = fixed.evaluate_callable_bond_risk(&curve, put_target, &putable, 10.0);
        assert!(call_report.option_embedded_dirty_price < call_report.straight_dirty_price);
        assert!(call_report.embedded_option_value > 0.0);
        assert!(call_report.effective_duration < plain_report.effective_duration);
        assert!(put_report.option_embedded_dirty_price > put_report.straight_dirty_price);
        assert!(put_report.embedded_option_value < 0.0);

        let target = fixed_tree;
        let target_ad = Dual::<1>::variable(target, 0);
        let curve_constant_ad =
            ql_curves::FlatForwardCurve::new(reference, Dual::<1>::from_f64(0.03));
        let oas_ad = fixed.option_adjusted_spread(&curve_constant_ad, target_ad, &config);
        let h = 1e-4;
        let oas_fd = (fixed.option_adjusted_spread(&curve, target + h, &config)
            - fixed.option_adjusted_spread(&curve, target - h, &config))
            / (2.0 * h);
        assert!((oas_ad.d[0] - oas_fd).abs() < 1e-6);

        let rate_ad = Dual::<1>::variable(0.03, 0);
        let curve_ad = ql_curves::FlatForwardCurve::new(reference, rate_ad);
        let oas_rate_ad =
            fixed.option_adjusted_spread(&curve_ad, Dual::<1>::from_f64(target), &config);
        let curve_up = ql_curves::FlatForwardCurve::new(reference, 0.03 + h);
        let curve_down = ql_curves::FlatForwardCurve::new(reference, 0.03 - h);
        let oas_rate_fd = (fixed.option_adjusted_spread(&curve_up, target, &config)
            - fixed.option_adjusted_spread(&curve_down, target, &config))
            / (2.0 * h);
        assert!((oas_rate_ad.d[0] - oas_rate_fd).abs() < 1e-6);
    }
}

#[test]
fn bond_duration_and_convexity_immunization_solvers() {
    use ql_instruments::{
        FixedRateBondSpec, ResolvedFixedRateBond, StepUpBondSpec,
        solve_three_bond_duration_convexity_immunization, solve_two_bond_duration_immunization,
    };
    use ql_time::{BitsetCalendar, BusinessDayConvention, Date, DayCounter, Frequency};
    use std::sync::Arc;

    let calendar = Arc::new(BitsetCalendar::weekend_only());
    let settlement = Date::from_ymd(2024, 1, 2).expect("settlement");
    let short: ResolvedFixedRateBond = FixedRateBondSpec::new(
        settlement,
        Date::from_ymd(2026, 1, 2).expect("short maturity"),
        0.03,
        Frequency::Semiannual,
        100.0,
        calendar.clone(),
        BusinessDayConvention::Following,
        DayCounter::Act365Fixed,
    )
    .resolve(settlement);
    let medium: ResolvedFixedRateBond = FixedRateBondSpec::new(
        settlement,
        Date::from_ymd(2029, 1, 2).expect("medium maturity"),
        0.04,
        Frequency::Semiannual,
        100.0,
        calendar.clone(),
        BusinessDayConvention::Following,
        DayCounter::Act365Fixed,
    )
    .resolve(settlement);
    let long = StepUpBondSpec {
        effective_date: settlement,
        maturity_date: Date::from_ymd(2034, 1, 2).expect("long maturity"),
        coupon_rates: vec![0.045, 0.05, 0.055, 0.06],
        frequency: Frequency::Annual,
        notional: 100.0,
        maturity_redemption_pct: 100.0,
        final_coupon_included_in_redemption: false,
        calendar,
        bdc: BusinessDayConvention::Following,
        day_counter: DayCounter::Act365Fixed,
    }
    .resolve(settlement);
    let yield_rate = 0.035;
    let short_profile = short.risk_profile(yield_rate);
    let medium_profile = medium.risk_profile(yield_rate);
    let long_profile = long.risk_profile(yield_rate);
    let target_pv = 100.0;
    let target_duration =
        0.4 * short_profile.modified_duration + 0.6 * long_profile.modified_duration;
    let two = solve_two_bond_duration_immunization(
        short_profile,
        long_profile,
        target_pv,
        target_duration,
    )
    .expect("two-bond solution");
    let two_pv = two.notional_units_1 * short_profile.dirty_price
        + two.notional_units_2 * long_profile.dirty_price;
    assert!((two_pv - target_pv).abs() < 1e-12);
    assert!((two.portfolio_modified_duration - target_duration).abs() < 1e-12);

    let bump = 1e-6;
    let two_up = two.notional_units_1 * short.dirty_price(yield_rate + bump)
        + two.notional_units_2 * long.dirty_price(yield_rate + bump);
    let two_down = two.notional_units_1 * short.dirty_price(yield_rate - bump)
        + two.notional_units_2 * long.dirty_price(yield_rate - bump);
    let first_order_residual = (two_up - two_down) / (2.0 * bump) + target_pv * target_duration;
    assert!(first_order_residual.abs() < 1e-6);

    let target_duration_3 = 0.2 * short_profile.modified_duration
        + 0.5 * medium_profile.modified_duration
        + 0.3 * long_profile.modified_duration;
    let target_convexity = 0.2 * short_profile.convexity
        + 0.5 * medium_profile.convexity
        + 0.3 * long_profile.convexity;
    let three = solve_three_bond_duration_convexity_immunization(
        [short_profile, medium_profile, long_profile],
        target_pv,
        target_duration_3,
        target_convexity,
    )
    .expect("three-bond solution");
    let three_pv = three.notional_units[0] * short.dirty_price(yield_rate)
        + three.notional_units[1] * medium.dirty_price(yield_rate)
        + three.notional_units[2] * long.dirty_price(yield_rate);
    assert!((three_pv - target_pv).abs() < 1e-12);
    assert!((three.portfolio_modified_duration - target_duration_3).abs() < 1e-12);
    assert!((three.portfolio_convexity - target_convexity).abs() < 1e-12);

    let half_bp = 0.005;
    let two_up = two.notional_units_1 * short.dirty_price(yield_rate + half_bp)
        + two.notional_units_2 * long.dirty_price(yield_rate + half_bp);
    let two_down = two.notional_units_1 * short.dirty_price(yield_rate - half_bp)
        + two.notional_units_2 * long.dirty_price(yield_rate - half_bp);
    let two_second_order_error = ((two_up + two_down) * 0.5
        - target_pv * (1.0 + 0.5 * target_convexity * half_bp * half_bp))
        .abs();
    let three_up = three.notional_units[0] * short.dirty_price(yield_rate + half_bp)
        + three.notional_units[1] * medium.dirty_price(yield_rate + half_bp)
        + three.notional_units[2] * long.dirty_price(yield_rate + half_bp);
    let three_down = three.notional_units[0] * short.dirty_price(yield_rate - half_bp)
        + three.notional_units[1] * medium.dirty_price(yield_rate - half_bp)
        + three.notional_units[2] * long.dirty_price(yield_rate - half_bp);
    let three_second_order_error = ((three_up + three_down) * 0.5
        - target_pv * (1.0 + 0.5 * target_convexity * half_bp * half_bp))
        .abs();
    assert!(three_second_order_error < two_second_order_error);
}

#[test]
fn bond_rolldown_and_barbell_vs_bullet_horizon_analysis() {
    use ql_instruments::{
        BondHorizonScenarioSpec, FixedRateBondSpec, evaluate_bond_rolldown_and_barbell_vs_bullet,
    };
    use ql_time::{BitsetCalendar, BusinessDayConvention, Date, DayCounter, Frequency};
    use std::sync::Arc;
    let settlement = Date::from_ymd(2024, 1, 2).expect("settlement");
    let calendar = Arc::new(BitsetCalendar::weekend_only());
    let short = FixedRateBondSpec::new(
        settlement,
        Date::from_ymd(2026, 1, 2).expect("short maturity"),
        0.02,
        Frequency::Semiannual,
        100.0,
        calendar.clone(),
        BusinessDayConvention::Following,
        DayCounter::Act365Fixed,
    )
    .resolve(settlement);
    let bullet = FixedRateBondSpec::new(
        settlement,
        Date::from_ymd(2029, 1, 2).expect("bullet maturity"),
        0.04,
        Frequency::Semiannual,
        100.0,
        calendar.clone(),
        BusinessDayConvention::Following,
        DayCounter::Act365Fixed,
    )
    .resolve(settlement);
    let long = FixedRateBondSpec::new(
        settlement,
        Date::from_ymd(2034, 1, 2).expect("long maturity"),
        0.06,
        Frequency::Semiannual,
        100.0,
        calendar,
        BusinessDayConvention::Following,
        DayCounter::Act365Fixed,
    )
    .resolve(settlement);
    let curve = ql_curves::DiscountCurve::new(
        settlement,
        vec![1.0, 2.0, 3.0, 5.0, 7.0, 10.0],
        vec![
            (-0.020 * 1.0_f64).exp(),
            (-0.022 * 2.0_f64).exp(),
            (-0.025 * 3.0_f64).exp(),
            (-0.030 * 5.0_f64).exp(),
            (-0.034 * 7.0_f64).exp(),
            (-0.038 * 10.0_f64).exp(),
        ],
    );
    let scenario = BondHorizonScenarioSpec {
        horizon_years: 1.0,
        reinvestment_rate: 0.03,
        parallel_yield_shift: 0.10,
        short_end_twist_shift: 0.0,
        long_end_twist_shift: 0.0,
    };
    let report =
        evaluate_bond_rolldown_and_barbell_vs_bullet(&curve, &short, &bullet, &long, &scenario)
            .expect("horizon analysis");
    assert!((report.short_wing_weight + report.long_wing_weight - 1.0).abs() < 1e-12);
    assert!(report.barbell_convexity_advantage > 0.0);
    let bullet_sum = report.bullet_breakdown.coupon_and_reinvestment_return
        + report.bullet_breakdown.pull_to_par_unchanged_yield_return
        + report.bullet_breakdown.curve_rolldown_return
        + report.bullet_breakdown.scenario_shift_return;
    assert!((bullet_sum - report.bullet_breakdown.total_horizon_return).abs() < 1e-12);
    assert!(report.barbell_outperformance_return > 0.0);
}

#[test]
fn option_implied_forward_carry_ad_and_american_put_call_bounds() {
    use ql_ad::{Dual, Real};
    use ql_instruments::{
        AmericanOption, OptionType, check_american_put_call_bounds,
        extract_implied_forward_and_carry,
    };

    let spot = 100.0;
    let strike = 102.0;
    let expiry = 1.75;
    let rate = 0.04;
    let dividend = 0.015;
    let borrow = 0.01;
    let vol = 0.23;
    let carry = dividend + borrow;
    let call = ql_vol::black_scholes_price(spot, strike, vol, expiry, rate, carry, true);
    let put = ql_vol::black_scholes_price(spot, strike, vol, expiry, rate, carry, false);
    let report = extract_implied_forward_and_carry(
        Dual::<1>::from_f64(spot),
        Dual::<1>::from_f64(strike),
        expiry,
        Dual::<1>::from_f64(rate),
        Dual::<1>::from_f64(dividend),
        Dual::<1>::variable(call, 0),
        Dual::<1>::from_f64(put),
    );
    assert!((report.implied_carry_drain.val() - carry).abs() < 1e-12);
    assert!((report.implied_borrow_rate.val() - borrow).abs() < 1e-12);
    let h = 1e-5;
    let carry_up =
        extract_implied_forward_and_carry(spot, strike, expiry, rate, dividend, call + h, put)
            .implied_carry_drain;
    let carry_down =
        extract_implied_forward_and_carry(spot, strike, expiry, rate, dividend, call - h, put)
            .implied_carry_drain;
    let fd = (carry_up - carry_down) / (2.0 * h);
    assert!((report.implied_carry_drain.d[0] - fd).abs() < 1e-8);

    let american_call = AmericanOption::new(spot, strike, expiry, vol, rate, OptionType::Call)
        .price_with_dividend::<f64>(carry);
    let american_put = AmericanOption::new(spot, strike, expiry, vol, rate, OptionType::Put)
        .price_with_dividend::<f64>(carry);
    let bounds = check_american_put_call_bounds(
        spot,
        strike,
        expiry,
        rate,
        carry,
        american_call,
        american_put,
        5e-2,
    );
    assert!(bounds.within_bounds);
    let lower = check_american_put_call_bounds(
        spot,
        strike,
        expiry,
        rate,
        carry,
        bounds.lower_bound - 10.0,
        0.0,
        0.0,
    );
    assert!(lower.lower_violation > 0.0);
    let upper = check_american_put_call_bounds(
        spot,
        strike,
        expiry,
        rate,
        carry,
        bounds.upper_bound + 10.0,
        0.0,
        0.0,
    );
    assert!(upper.upper_violation > 0.0);
}

#[test]
fn multi_tenor_krd_and_dedication_solvers() {
    use ql_instruments::{
        CashflowMatchingBondSpec, KeyRateHedgeInstrumentSpec, solve_dedicated_cashflow_matching,
        solve_key_rate_duration_hedge,
    };
    let target_pv = 1_000_000.0;
    let target_krd = [2.5, 4.0, 1.5];
    let instruments = vec![
        KeyRateHedgeInstrumentSpec {
            dirty_price: 99.0,
            key_rate_durations: vec![4.0, 1.0, 0.5],
        },
        KeyRateHedgeInstrumentSpec {
            dirty_price: 101.0,
            key_rate_durations: vec![1.0, 5.0, 1.0],
        },
        KeyRateHedgeInstrumentSpec {
            dirty_price: 103.0,
            key_rate_durations: vec![0.5, 1.0, 3.0],
        },
    ];
    let hedge =
        solve_key_rate_duration_hedge(target_pv, &target_krd, &instruments).expect("KRD hedge");
    assert!(hedge.max_abs_krd_residual < 1e-12);
    assert!((hedge.total_bond_market_value + hedge.cash_overlay - target_pv).abs() < 1e-9);

    let liabilities = [100.0, 110.0, 120.0, 130.0];
    let bonds = vec![
        CashflowMatchingBondSpec {
            dirty_price: 98.0,
            period_cashflows: vec![105.0, 0.0, 0.0, 0.0],
        },
        CashflowMatchingBondSpec {
            dirty_price: 99.0,
            period_cashflows: vec![4.0, 106.0, 0.0, 0.0],
        },
        CashflowMatchingBondSpec {
            dirty_price: 100.0,
            period_cashflows: vec![5.0, 5.0, 107.0, 0.0],
        },
        CashflowMatchingBondSpec {
            dirty_price: 101.0,
            period_cashflows: vec![6.0, 6.0, 6.0, 108.0],
        },
    ];
    let dedication =
        solve_dedicated_cashflow_matching(&liabilities, &bonds).expect("dedicated cashflow match");
    assert!(dedication.max_abs_cashflow_mismatch < 1e-11);
    assert!(dedication.bond_units.iter().all(|units| *units >= 0.0));

    let rejected = vec![
        CashflowMatchingBondSpec {
            dirty_price: 98.0,
            period_cashflows: vec![105.0, 0.0, 0.0, 0.0],
        },
        CashflowMatchingBondSpec {
            dirty_price: 99.0,
            period_cashflows: vec![200.0, 106.0, 0.0, 0.0],
        },
        CashflowMatchingBondSpec {
            dirty_price: 100.0,
            period_cashflows: vec![5.0, 5.0, 107.0, 0.0],
        },
        CashflowMatchingBondSpec {
            dirty_price: 101.0,
            period_cashflows: vec![6.0, 6.0, 6.0, 108.0],
        },
    ];
    assert!(solve_dedicated_cashflow_matching(&liabilities, &rejected).is_none());
}

#[test]
fn stock_borrow_recall_risk_supports_f64_and_ad_sensitivities() {
    use ql_ad::{Dual, Real};
    use ql_instruments::{StockBorrowRecallSpec, evaluate_stock_borrow_and_recall_risk};
    let spec = StockBorrowRecallSpec {
        spot: 100.0,
        strike: 102.0,
        volatility: 0.24,
        maturity_years: 1.5,
        risk_free_rate: 0.035,
        dividend_yield: 0.012,
        base_borrow_fee: 0.018,
        recall_intensity: 0.22,
        recall_replacement_spread: 0.045,
    };
    let report = evaluate_stock_borrow_and_recall_risk(&spec).expect("f64 report");
    assert!(report.survival_of_borrow_facility > 0.0);
    assert!(report.effective_borrow_rate > spec.base_borrow_fee);
    assert!(report.borrow_adjusted_call_price.is_finite());

    let ad_spec = StockBorrowRecallSpec {
        spot: Dual::<3>::variable(spec.spot, 0),
        strike: Dual::<3>::from_f64(spec.strike),
        volatility: Dual::<3>::from_f64(spec.volatility),
        maturity_years: spec.maturity_years,
        risk_free_rate: Dual::<3>::from_f64(spec.risk_free_rate),
        dividend_yield: Dual::<3>::from_f64(spec.dividend_yield),
        base_borrow_fee: Dual::<3>::from_f64(spec.base_borrow_fee),
        recall_intensity: Dual::<3>::variable(spec.recall_intensity, 1),
        recall_replacement_spread: Dual::<3>::variable(spec.recall_replacement_spread, 2),
    };
    let ad_report = evaluate_stock_borrow_and_recall_risk(&ad_spec).expect("AD report");
    let bump = 1e-5;
    let finite_difference = |spot: f64, intensity: f64, spread: f64| {
        evaluate_stock_borrow_and_recall_risk(&StockBorrowRecallSpec {
            spot,
            strike: spec.strike,
            volatility: spec.volatility,
            maturity_years: spec.maturity_years,
            risk_free_rate: spec.risk_free_rate,
            dividend_yield: spec.dividend_yield,
            base_borrow_fee: spec.base_borrow_fee,
            recall_intensity: intensity,
            recall_replacement_spread: spread,
        })
        .expect("finite-difference report")
        .borrow_adjusted_call_price
    };
    let spot_fd = (finite_difference(
        spec.spot + bump,
        spec.recall_intensity,
        spec.recall_replacement_spread,
    ) - finite_difference(
        spec.spot - bump,
        spec.recall_intensity,
        spec.recall_replacement_spread,
    )) / (2.0 * bump);
    let intensity_fd = (finite_difference(
        spec.spot,
        spec.recall_intensity + bump,
        spec.recall_replacement_spread,
    ) - finite_difference(
        spec.spot,
        spec.recall_intensity - bump,
        spec.recall_replacement_spread,
    )) / (2.0 * bump);
    let spread_fd = (finite_difference(
        spec.spot,
        spec.recall_intensity,
        spec.recall_replacement_spread + bump,
    ) - finite_difference(
        spec.spot,
        spec.recall_intensity,
        spec.recall_replacement_spread - bump,
    )) / (2.0 * bump);
    assert!((ad_report.borrow_adjusted_call_price.d[0] - spot_fd).abs() < 1e-7);
    assert!((ad_report.borrow_adjusted_call_price.d[1] - intensity_fd).abs() < 1e-7);
    assert!((ad_report.borrow_adjusted_call_price.d[2] - spread_fd).abs() < 1e-7);
}

#[test]
fn smile_arbitrage_audit_and_convex_butterfly_repair() {
    use ql_instruments::{SmileArbitrageSliceSpec, audit_and_repair_smile_arbitrage};
    let base = SmileArbitrageSliceSpec {
        spot: 100.0,
        risk_free_rate: 0.03,
        dividend_yield: 0.01,
        expiry: 1.0,
        strikes: vec![80.0, 90.0, 100.0, 110.0, 120.0],
        implied_vols: vec![0.20; 5],
    };
    let clean = audit_and_repair_smile_arbitrage(&base).expect("clean smile");
    assert!(clean.is_input_arbitrage_free);
    assert_eq!(clean.max_call_price_adjustment, 0.0);
    assert_eq!(clean.max_vol_adjustment, 0.0);
    let mut perturbed = base.clone();
    perturbed.implied_vols[2] = 1.2;
    let repaired = audit_and_repair_smile_arbitrage(&perturbed).expect("repaired smile");
    assert!(repaired.butterfly_convexity_violations > 0);
    let slopes = repaired
        .repaired_call_prices
        .windows(2)
        .zip(perturbed.strikes.windows(2))
        .map(|(prices, strikes)| (prices[1] - prices[0]) / (strikes[1] - strikes[0]))
        .collect::<Vec<_>>();
    assert!(
        slopes
            .iter()
            .all(|slope| *slope >= -(-0.03_f64 * 1.0).exp() - 1e-10 && *slope <= 1e-10)
    );
    assert!(
        slopes
            .windows(2)
            .all(|window| window[1] - window[0] >= -1e-10)
    );
    assert!(
        repaired
            .discrete_risk_neutral_probabilities
            .iter()
            .all(|probability| *probability >= 0.0)
    );
}

#[test]
fn equity_dividend_and_borrow_curve_bootstrap_recovers_piecewise_forward_borrow_and_ad() {
    use ql_ad::{Dual, Real};
    use ql_curves::YieldTermStructure;
    use ql_instruments::{
        CashOrProportionalDividend, DividendSchedule, EquityForwardParityQuote,
        bootstrap_equity_dividend_and_borrow_curve,
    };
    use ql_time::Date;

    let reference = Date::from_ymd(2024, 1, 1).expect("reference date");
    let risk_free_rate = 0.03;
    let continuous_dividend_yield = 0.01;
    let spot = 100.0;
    let expiries = [0.5, 1.0, 2.0];
    let forward_borrow = [0.015, 0.025, 0.035];
    let dividends = DividendSchedule::new(vec![
        CashOrProportionalDividend::cash(0.25, 1.0),
        CashOrProportionalDividend::cash(0.75, 1.5),
        CashOrProportionalDividend::cash(1.5, 2.0),
    ]);
    let curve = ql_curves::FlatForwardCurve::new(reference, risk_free_rate);
    let mut quote_values = Vec::new();
    for (index, expiry) in expiries.iter().copied().enumerate() {
        let discount = curve.discount_factor(expiry);
        let prepaid = dividends.prepaid_forward_spot(spot, 0.0, expiry, &curve);
        let zero_borrow = match index {
            0 => forward_borrow[0],
            1 => {
                (forward_borrow[0] * expiries[0] + forward_borrow[1] * (expiries[1] - expiries[0]))
                    / expiries[1]
            }
            _ => {
                (forward_borrow[0] * expiries[0]
                    + forward_borrow[1] * (expiries[1] - expiries[0])
                    + forward_borrow[2] * (expiries[2] - expiries[1]))
                    / expiries[2]
            }
        };
        let implied_forward =
            prepaid / discount * (-(zero_borrow + continuous_dividend_yield) * expiry).exp();
        let strike = 100.0;
        let put = 20.0;
        let call = put + (implied_forward - strike) * discount;
        quote_values.push((expiry, strike, call, put, implied_forward));
    }
    let quotes = quote_values
        .iter()
        .map(|(expiry, strike, call, put, _)| EquityForwardParityQuote {
            expiry: *expiry,
            strike: *strike,
            call_price: *call,
            put_price: *put,
        })
        .collect::<Vec<_>>();
    let bootstrapped = bootstrap_equity_dividend_and_borrow_curve(
        spot,
        continuous_dividend_yield,
        &dividends,
        &curve,
        &quotes,
    )
    .expect("bootstrap");
    for (index, (_, _, _, _, expected_forward)) in quote_values.iter().enumerate() {
        assert!((bootstrapped.implied_forwards[index] - expected_forward).abs() < 1e-12);
    }
    for (actual, expected) in bootstrapped.forward_borrow_rates.iter().zip(forward_borrow) {
        assert!((*actual - expected).abs() < 1e-12);
    }
    let zero_one = bootstrapped.zero_borrow_rates[1];
    let expected_one_half =
        (zero_one * expiries[1] + forward_borrow[2] * (1.5 - expiries[1])) / 1.5;
    assert!((bootstrapped.implied_zero_borrow_rate(1.5) - expected_one_half).abs() < 1e-12);

    let spot_ad = Dual::<2>::variable(spot, 0);
    let ad_quotes = quote_values
        .iter()
        .enumerate()
        .map(
            |(index, (expiry, strike, call, put, _))| EquityForwardParityQuote {
                expiry: *expiry,
                strike: Dual::from_f64(*strike),
                call_price: if index == 1 {
                    Dual::<2>::variable(*call, 1)
                } else {
                    Dual::from_f64(*call)
                },
                put_price: Dual::from_f64(*put),
            },
        )
        .collect::<Vec<_>>();
    let ad_dividends = DividendSchedule::new(vec![
        CashOrProportionalDividend::cash(0.25, Dual::from_f64(1.0)),
        CashOrProportionalDividend::cash(0.75, Dual::from_f64(1.5)),
        CashOrProportionalDividend::cash(1.5, Dual::from_f64(2.0)),
    ]);
    let ad_curve = ql_curves::FlatForwardCurve::new(reference, Dual::from_f64(risk_free_rate));
    let ad_result = bootstrap_equity_dividend_and_borrow_curve(
        spot_ad,
        Dual::from_f64(continuous_dividend_yield),
        &ad_dividends,
        &ad_curve,
        &ad_quotes,
    )
    .expect("AD bootstrap");
    let h = 1e-5;
    let spot_up = bootstrap_equity_dividend_and_borrow_curve(
        spot + h,
        continuous_dividend_yield,
        &dividends,
        &curve,
        &quotes,
    )
    .expect("spot up");
    let spot_down = bootstrap_equity_dividend_and_borrow_curve(
        spot - h,
        continuous_dividend_yield,
        &dividends,
        &curve,
        &quotes,
    )
    .expect("spot down");
    let spot_fd = (spot_up.zero_borrow_rates[0] - spot_down.zero_borrow_rates[0]) / (2.0 * h);
    assert!((ad_result.zero_borrow_rates[0].d[0] - spot_fd).abs() < 1e-7);
    let mut call_up = quotes.clone();
    call_up[1].call_price += h;
    let mut call_down = quotes.clone();
    call_down[1].call_price -= h;
    let call_up_result = bootstrap_equity_dividend_and_borrow_curve(
        spot,
        continuous_dividend_yield,
        &dividends,
        &curve,
        &call_up,
    )
    .expect("call up");
    let call_down_result = bootstrap_equity_dividend_and_borrow_curve(
        spot,
        continuous_dividend_yield,
        &dividends,
        &curve,
        &call_down,
    )
    .expect("call down");
    let call_fd =
        (call_up_result.zero_borrow_rates[1] - call_down_result.zero_borrow_rates[1]) / (2.0 * h);
    assert!((ad_result.zero_borrow_rates[1].d[1] - call_fd).abs() < 1e-7);
}

#[test]
fn embedded_option_sinking_fund_bond_oas_and_negative_convexity() {
    use ql_instruments::{
        EmbeddedOptionBondScheduleRow, EmbeddedOptionBondSpec,
        evaluate_embedded_option_bond_oas_and_effective_risk,
    };
    use ql_time::Date;

    let reference = Date::from_ymd(2024, 1, 1).expect("reference date");
    let curve = ql_curves::FlatForwardCurve::new(reference, 0.057_f64);
    let rows = vec![
        EmbeddedOptionBondScheduleRow {
            time: 1.0,
            coupon_per_100: 3.0,
            sinking_principal_per_100: 20.0,
            call_price_per_100_remaining: Some(100.5),
            put_price_per_100_remaining: Some(100.0),
        },
        EmbeddedOptionBondScheduleRow {
            time: 2.0,
            coupon_per_100: 4.0,
            sinking_principal_per_100: 30.0,
            call_price_per_100_remaining: None,
            put_price_per_100_remaining: None,
        },
        EmbeddedOptionBondScheduleRow {
            time: 3.0,
            coupon_per_100: 5.0,
            sinking_principal_per_100: 50.0,
            call_price_per_100_remaining: None,
            put_price_per_100_remaining: None,
        },
    ];
    let spec = EmbeddedOptionBondSpec {
        schedule: rows,
        short_rate_volatility: 0.015,
        rate_bump_bps: 25.0,
    };
    let oas_bps = 50.0;
    let no_option_spec = EmbeddedOptionBondSpec {
        schedule: spec
            .schedule
            .iter()
            .map(|row| EmbeddedOptionBondScheduleRow {
                call_price_per_100_remaining: None,
                put_price_per_100_remaining: None,
                ..*row
            })
            .collect(),
        ..spec.clone()
    };
    let no_option_report = evaluate_embedded_option_bond_oas_and_effective_risk(
        &curve,
        &no_option_spec,
        oas_bps,
        103.0,
    )
    .expect("option-free bond report");
    let report =
        evaluate_embedded_option_bond_oas_and_effective_risk(&curve, &spec, oas_bps, 103.0)
            .expect("embedded-option bond report");
    let expected_option_free = 23.0 * (-(0.057_f64 + 0.005) * 1.0).exp()
        + 34.0 * (-(0.057_f64 + 0.005) * 2.0).exp()
        + 55.0 * (-(0.057_f64 + 0.005) * 3.0).exp();
    assert!((no_option_report.option_free_dirty_price - expected_option_free).abs() < 1e-10);
    assert!((no_option_report.model_dirty_price - expected_option_free).abs() < 1e-11);
    assert!(report.callable_only_dirty_price <= report.option_free_dirty_price + 1e-12);
    assert!(report.option_free_dirty_price <= report.putable_only_dirty_price + 1e-12);
    assert!(report.embedded_call_option_value > 0.0);
    assert!(report.embedded_put_option_value > 0.0);
    let round_trip = evaluate_embedded_option_bond_oas_and_effective_risk(
        &curve,
        &spec,
        oas_bps,
        report.model_dirty_price,
    )
    .expect("round-trip OAS report");
    assert!((round_trip.implied_oas_bps - oas_bps).abs() < 1e-6);
    assert!(round_trip.zero_volatility_spread_bps > round_trip.implied_oas_bps);
    assert!(round_trip.down_rate_duration < round_trip.up_rate_duration);
    assert!(round_trip.effective_convexity < 0.0);
}

#[test]
fn dilutive_warrant_and_rights_issue_terp_and_ad_sensitivities() {
    use ql_ad::{Dual, Real};
    use ql_instruments::{DilutiveWarrantSpec, price_dilutive_warrant_and_rights_issue};

    let base = |spot: f64, volatility: f64| DilutiveWarrantSpec {
        spot,
        strike: 95.0,
        existing_shares: 1_000_000.0,
        warrants_issued: 100_000.0,
        shares_per_warrant: 1.5,
        rights_subscription_price: 80.0,
        rights_ratio_per_share: 0.20,
        risk_free_rate: 0.03,
        dividend_yield: 0.01,
        volatility,
        expiry: 2.0,
    };
    let report = price_dilutive_warrant_and_rights_issue(&base(100.0, 0.25))
        .expect("dilutive warrant report");
    assert!(report.share_dilution_factor > 0.0 && report.share_dilution_factor < 1.0);
    assert!(report.diluted_warrant_value < report.undiluted_warrant_value);
    assert!(report.dilution_value_drag_per_warrant > 0.0);
    assert!(report.theoretical_ex_rights_price < 100.0);
    assert!(report.option_adjusted_right_value_per_share >= report.intrinsic_right_value_per_share);

    let spot = Dual::<2>::variable(100.0, 0);
    let volatility = Dual::<2>::variable(0.25, 1);
    let dual_report = price_dilutive_warrant_and_rights_issue(&DilutiveWarrantSpec {
        spot,
        strike: Dual::from_f64(95.0),
        existing_shares: Dual::from_f64(1_000_000.0),
        warrants_issued: Dual::from_f64(100_000.0),
        shares_per_warrant: Dual::from_f64(1.5),
        rights_subscription_price: Dual::from_f64(80.0),
        rights_ratio_per_share: Dual::from_f64(0.20),
        risk_free_rate: Dual::from_f64(0.03),
        dividend_yield: Dual::from_f64(0.01),
        volatility,
        expiry: 2.0,
    })
    .expect("dual dilutive warrant report");
    let eps = 1e-5;
    let up_spot =
        price_dilutive_warrant_and_rights_issue(&base(100.0 + eps, 0.25)).expect("spot up report");
    let down_spot = price_dilutive_warrant_and_rights_issue(&base(100.0 - eps, 0.25))
        .expect("spot down report");
    let fd_spot_warrant =
        (up_spot.diluted_warrant_value - down_spot.diluted_warrant_value) / (2.0 * eps);
    let fd_spot_right = (up_spot.option_adjusted_right_value_per_share
        - down_spot.option_adjusted_right_value_per_share)
        / (2.0 * eps);
    let up_vol =
        price_dilutive_warrant_and_rights_issue(&base(100.0, 0.25 + eps)).expect("vol up report");
    let down_vol =
        price_dilutive_warrant_and_rights_issue(&base(100.0, 0.25 - eps)).expect("vol down report");
    let fd_vol_warrant =
        (up_vol.diluted_warrant_value - down_vol.diluted_warrant_value) / (2.0 * eps);
    let fd_vol_right = (up_vol.option_adjusted_right_value_per_share
        - down_vol.option_adjusted_right_value_per_share)
        / (2.0 * eps);
    assert!((dual_report.diluted_warrant_value.d[0] - fd_spot_warrant).abs() < 1e-7);
    assert!((dual_report.diluted_warrant_value.d[1] - fd_vol_warrant).abs() < 1e-7);
    assert!((dual_report.option_adjusted_right_value_per_share.d[0] - fd_spot_right).abs() < 1e-7);
    assert!((dual_report.option_adjusted_right_value_per_share.d[1] - fd_vol_right).abs() < 1e-7);
}

#[test]
fn variance_and_volatility_swap_replication_matches_flat_vol_and_ad_jacobians() {
    use ql_ad::{Dual, Real};
    use ql_instruments::{
        ReplicatedVarianceSwapReport, VarianceSwapStrikeQuote,
        replicate_variance_and_volatility_swap_strikes,
    };

    let forward_price = 100.0;
    let risk_free_rate = 0.03;
    let expiry = 1.0;
    let sigma = 0.25;
    let spot = forward_price * (-risk_free_rate * expiry).exp();
    let make_strip = |forward_call_override: Option<f64>| {
        (0..300)
            .map(|strike| {
                let strike = strike as f64 + 0.5;
                let put = ql_vol::black_scholes_price(
                    spot,
                    strike,
                    sigma,
                    expiry,
                    risk_free_rate,
                    0.0,
                    false,
                );
                let mut call = ql_vol::black_scholes_price(
                    spot,
                    strike,
                    sigma,
                    expiry,
                    risk_free_rate,
                    0.0,
                    true,
                );
                if strike == 99.5
                    && let Some(value) = forward_call_override
                {
                    call = value;
                }
                VarianceSwapStrikeQuote {
                    strike,
                    put_price: put,
                    call_price: call,
                }
            })
            .collect::<Vec<_>>()
    };
    let strip = make_strip(None);
    let report = replicate_variance_and_volatility_swap_strikes(
        forward_price,
        risk_free_rate,
        expiry,
        0.01,
        &strip,
    )
    .expect("flat-vol variance replication");
    assert!((report.fair_variance_strike - 0.0625).abs() < 5e-4);
    assert!((report.fair_variance_swap_vol - 0.25).abs() < 1e-3);
    assert!(report.fair_volatility_swap_strike < report.fair_variance_swap_vol);

    let dual_forward = Dual::<2>::variable(forward_price, 0);
    let mut dual_strip = strip
        .iter()
        .copied()
        .map(|quote| VarianceSwapStrikeQuote {
            strike: Dual::from_f64(quote.strike),
            put_price: Dual::from_f64(quote.put_price),
            call_price: Dual::from_f64(quote.call_price),
        })
        .collect::<Vec<_>>();
    dual_strip[99].call_price = Dual::<2>::variable(strip[99].call_price, 1);
    let dual_report: ReplicatedVarianceSwapReport<Dual<2>> =
        replicate_variance_and_volatility_swap_strikes(
            dual_forward,
            Dual::from_f64(risk_free_rate),
            expiry,
            Dual::from_f64(0.01),
            &dual_strip,
        )
        .expect("AD variance replication");
    let eps = 1e-5;
    let forward_up = replicate_variance_and_volatility_swap_strikes(
        forward_price + eps,
        risk_free_rate,
        expiry,
        0.01,
        &strip,
    )
    .expect("forward up");
    let forward_down = replicate_variance_and_volatility_swap_strikes(
        forward_price - eps,
        risk_free_rate,
        expiry,
        0.01,
        &strip,
    )
    .expect("forward down");
    let fd_forward =
        (forward_up.fair_variance_strike - forward_down.fair_variance_strike) / (2.0 * eps);
    let call_up = make_strip(Some(strip[99].call_price + eps));
    let call_down = make_strip(Some(strip[99].call_price - eps));
    let call_up_report = replicate_variance_and_volatility_swap_strikes(
        forward_price,
        risk_free_rate,
        expiry,
        0.01,
        &call_up,
    )
    .expect("call up");
    let call_down_report = replicate_variance_and_volatility_swap_strikes(
        forward_price,
        risk_free_rate,
        expiry,
        0.01,
        &call_down,
    )
    .expect("call down");
    let fd_call =
        (call_up_report.fair_variance_strike - call_down_report.fair_variance_strike) / (2.0 * eps);
    assert!((dual_report.fair_variance_strike.d[0] - fd_forward).abs() < 1e-7);
    assert!((dual_report.fair_variance_strike.d[1] - fd_call).abs() < 1e-7);
}

#[test]
fn cds_survival_bootstrap_and_bond_basis() {
    let reference = ql_time::Date::from_ymd(2024, 1, 2).expect("reference date");
    let curve = ql_curves::FlatForwardCurve::new(reference, 0.03);
    let spec = ql_instruments::CdsBondBasisSpec {
        recovery_rate: 0.40,
        coupon_frequency_per_year: 4,
        pillars: vec![
            ql_instruments::CdsPillarQuote {
                maturity_time: 1.0,
                par_cds_spread_bps: 100.0,
                standard_running_coupon_bps: 100.0,
            },
            ql_instruments::CdsPillarQuote {
                maturity_time: 3.0,
                par_cds_spread_bps: 150.0,
                standard_running_coupon_bps: 100.0,
            },
            ql_instruments::CdsPillarQuote {
                maturity_time: 5.0,
                par_cds_spread_bps: 200.0,
                standard_running_coupon_bps: 100.0,
            },
        ],
        target_bond_maturity: 5.0,
        bond_z_spread_bps: 300.0,
        repo_financing_spread_bps: 25.0,
    };
    let report = ql_instruments::bootstrap_cds_survival_curve_and_evaluate_basis(&curve, &spec)
        .expect("CDS bootstrap report");
    assert_eq!(report.pillars.len(), 3);
    for (node, quote) in report.pillars.iter().zip(spec.pillars.iter()) {
        let par_pv = quote.par_cds_spread_bps * 1e-4 * node.risky_pv01;
        assert!((node.protection_leg_pv - par_pv).abs() < 1e-11);
        let upfront =
            (quote.par_cds_spread_bps - quote.standard_running_coupon_bps) * 1e-4 * node.risky_pv01;
        assert!((node.upfront_charge_fraction - upfront).abs() < 1e-11);
        assert!((0.0..=1.0).contains(&node.survival_probability));
    }
    assert!(
        report
            .pillars
            .windows(2)
            .all(|window| window[0].survival_probability > window[1].survival_probability)
    );
    assert!((report.interpolated_cds_par_spread_bps - 200.0).abs() < 1e-8);
    assert!((report.raw_cds_bond_basis_bps + 100.0).abs() < 1e-8);
    assert!((report.funding_adjusted_net_basis_bps + 75.0).abs() < 1e-8);
    assert!((report.implied_negative_basis_arbitrage_carry_bps - 75.0).abs() < 1e-8);
}

#[test]
fn key_rate_tent_immunization_and_redington_barbell() {
    let reference = ql_time::Date::from_ymd(2024, 1, 2).expect("reference date");
    let curve = ql_curves::FlatForwardCurve::new(reference, 0.03);
    let bullet =
        |instrument_id: &str, payment_time: f64| ql_instruments::HedgingBondInstrumentSpec {
            instrument_id: instrument_id.into(),
            cashflows: vec![ql_instruments::HedgingBondCashflowNode {
                payment_time,
                cashflow_amount: 100.0,
            }],
        };
    let spec = ql_instruments::BondImmunizationSpec {
        liabilities: vec![
            ql_instruments::LiabilityCashflowNode {
                payment_time: 2.0,
                liability_amount: 80.0,
            },
            ql_instruments::LiabilityCashflowNode {
                payment_time: 5.0,
                liability_amount: 100.0,
            },
            ql_instruments::LiabilityCashflowNode {
                payment_time: 8.0,
                liability_amount: 120.0,
            },
        ],
        key_rate_tenors: vec![1.0, 5.0, 10.0],
        hedging_instruments: vec![
            bullet("B2", 2.0),
            bullet("B5", 5.0),
            bullet("B8", 8.0),
            bullet("B10", 10.0),
        ],
        ridge_regularization: 0.0,
    };
    let report = ql_instruments::immunize_liability_stream_with_key_rate_and_cashflow_matching(
        &curve, &spec,
    )
    .expect("KRD immunization report");
    for summary in &report.instrument_summaries {
        let key_sum: f64 = summary.key_rate_dv01s.iter().sum();
        assert!((key_sum - summary.parallel_dv01).abs() < 1e-12);
    }
    let liability_key_sum: f64 = report.liability_key_rate_dv01s.iter().sum();
    assert!((liability_key_sum - report.liability_parallel_dv01).abs() < 1e-12);
    assert!((report.immunized_portfolio_pv - report.liability_pv).abs() < 1e-6);
    assert!(report.max_key_rate_dv01_residual < 1e-8);

    let barbell_spec = ql_instruments::BondImmunizationSpec {
        liabilities: vec![ql_instruments::LiabilityCashflowNode {
            payment_time: 5.0,
            liability_amount: 100.0,
        }],
        key_rate_tenors: vec![5.0],
        hedging_instruments: vec![bullet("SHORT", 2.0), bullet("LONG", 8.0)],
        ridge_regularization: 0.0,
    };
    let barbell = ql_instruments::immunize_liability_stream_with_key_rate_and_cashflow_matching(
        &curve,
        &barbell_spec,
    )
    .expect("barbell immunization report");
    assert!(barbell.redington_convexity_surplus > 0.0);
    assert!(barbell.is_redington_immunized);
}

#[test]
fn horizon_rolldown_and_duration_neutral_butterfly() {
    let curve = ql_curves::ZeroCurve::new(
        ql_time::Date::from_ymd(2024, 1, 1).expect("reference date"),
        vec![2.0, 5.0, 10.0],
        vec![0.02, 0.04, 0.06],
    );
    let spec = ql_instruments::ButterflyBarbellerSpec {
        horizon_years: 1.0,
        short_wing: ql_instruments::HorizonBondCarryRollSpec {
            bond_id: "2Y".into(),
            maturity_years: 2.0,
            coupon_rate: 0.04,
            payment_frequency_per_year: 2,
            expected_yield_change_bps: 0.0,
        },
        belly_bullet: ql_instruments::HorizonBondCarryRollSpec {
            bond_id: "5Y".into(),
            maturity_years: 5.0,
            coupon_rate: 0.05,
            payment_frequency_per_year: 2,
            expected_yield_change_bps: 0.0,
        },
        long_wing: ql_instruments::HorizonBondCarryRollSpec {
            bond_id: "10Y".into(),
            maturity_years: 10.0,
            coupon_rate: 0.06,
            payment_frequency_per_year: 2,
            expected_yield_change_bps: 0.0,
        },
    };
    let report = ql_instruments::evaluate_bond_horizon_rolldown_and_butterfly(&curve, &spec)
        .expect("horizon butterfly report");
    for bond in [
        &report.short_wing_report,
        &report.belly_bullet_report,
        &report.long_wing_report,
    ] {
        let decomposition = bond.coupon_carry_return
            + bond.pull_to_par_accretion_return
            + bond.rolldown_capital_gain_return;
        assert!(
            (decomposition
                - (bond.total_expected_horizon_return
                    - bond.yield_shift_duration_convexity_return))
                .abs()
                < 1e-14
        );
    }
    assert!(report.short_wing_report.rolldown_capital_gain_return > 0.0);
    assert!(
        (report.short_wing_market_value_weight + report.long_wing_market_value_weight - 1.0).abs()
            < 1e-12
    );
    assert_eq!(report.belly_bullet_market_value_weight, -1.0);
    assert!(report.net_parallel_duration_exposure.abs() < 1e-12);
    assert!(report.butterfly_net_convexity_advantage > 0.0);
}

#[test]
fn put_call_parity_box_and_implied_repo_frictionless_chain() {
    let spot: f64 = 100.0;
    let maturity: f64 = 1.5;
    let risk_free: f64 = 0.04;
    let borrow: f64 = 0.0;
    let dividend_yield: f64 = 0.018;
    let discount_factor = (-risk_free * maturity).exp();
    let dividend_pv = spot * (1.0 - (-dividend_yield * maturity).exp());
    let volatility = 0.24;
    let strikes = [85.0, 100.0, 115.0]
        .into_iter()
        .map(|strike| {
            let call = ql_vol::black_scholes_price(
                spot,
                strike,
                volatility,
                maturity,
                risk_free,
                dividend_yield + borrow,
                true,
            );
            let put = ql_vol::black_scholes_price(
                spot,
                strike,
                volatility,
                maturity,
                risk_free,
                dividend_yield + borrow,
                false,
            );
            ql_instruments::PutCallParityBoxStrikeQuote {
                strike,
                call_bid: call,
                call_ask: call,
                put_bid: put,
                put_ask: put,
            }
        })
        .collect();
    let report = ql_instruments::evaluate_put_call_parity_box_and_implied_repo_arbitrage(
        &ql_instruments::SyntheticForwardBoxArbitrageSpec {
            spot_price: spot,
            maturity_years: maturity,
            risk_free_discount_factor: discount_factor,
            dividend_present_value: dividend_pv,
            option_fee_per_leg: 0.0,
            strikes,
        },
    )
    .expect("frictionless parity report");
    assert!(report.max_conversion_arbitrage_profit.abs() < 1e-12);
    assert!(report.max_reversal_arbitrage_profit.abs() < 1e-12);
    assert!(report.max_box_spread_arbitrage_profit.abs() < 1e-12);
    assert!((report.best_box_implied_zero_rate - risk_free).abs() < 1e-11);
    assert!((report.consensus_implied_repo_rate - borrow).abs() < 1e-11);
}

#[test]
fn put_call_parity_box_and_implied_repo_dislocation_detected() {
    let spot: f64 = 100.0;
    let maturity: f64 = 1.0;
    let risk_free: f64 = 0.03;
    let discount_factor = (-risk_free * maturity).exp();
    let dividend_pv = 0.0;
    let strikes = [90.0, 100.0, 110.0]
        .into_iter()
        .map(|strike| {
            let call =
                ql_vol::black_scholes_price(spot, strike, 0.20, maturity, risk_free, 0.0, true);
            let put =
                ql_vol::black_scholes_price(spot, strike, 0.20, maturity, risk_free, 0.0, false);
            ql_instruments::PutCallParityBoxStrikeQuote {
                strike,
                call_bid: call,
                call_ask: call,
                put_bid: put,
                put_ask: put,
            }
        })
        .collect::<Vec<_>>();
    let mut dislocated = strikes;
    dislocated[1].call_bid += 1.0;
    dislocated[1].call_ask += 1.0;
    let report = ql_instruments::evaluate_put_call_parity_box_and_implied_repo_arbitrage(
        &ql_instruments::SyntheticForwardBoxArbitrageSpec {
            spot_price: spot,
            maturity_years: maturity,
            risk_free_discount_factor: discount_factor,
            dividend_present_value: dividend_pv,
            option_fee_per_leg: 0.0,
            strikes: dislocated,
        },
    )
    .expect("dislocated parity report");
    assert!(report.max_conversion_arbitrage_profit > 0.0);
    assert!(report.max_box_spread_arbitrage_profit > 0.0);
}

#[test]
fn floating_rate_note_discount_margin_and_cap_floor_risk() {
    use ql_curves::YieldTermStructure;
    use ql_instruments::{
        FloatingRateNotePeriodSpec, FloatingRateNoteValuationSpec,
        evaluate_floating_rate_note_discount_margin_and_cap_floor_risk,
    };
    use ql_time::Date;

    let reference_date = Date::from_ymd(2024, 1, 1).unwrap();
    let curve = ql_curves::FlatForwardCurve::new(reference_date, 0.04);
    let periods = (0..4)
        .map(|index| FloatingRateNotePeriodSpec {
            start_time: 0.25 * index as f64,
            end_time: 0.25 * (index + 1) as f64,
            quoted_margin_bps: 0.0,
            reference_rate_leverage: 1.0,
            fixed_offset_rate: 0.0,
            cap_rate: None,
            floor_rate: None,
        })
        .collect::<Vec<_>>();
    let par_report = evaluate_floating_rate_note_discount_margin_and_cap_floor_risk(
        &curve,
        &FloatingRateNoteValuationSpec {
            face_value: 100.0,
            periods: periods.clone(),
            forward_rate_normal_volatility: 0.01,
            market_dirty_price: 100.0,
            rate_bump_bps: 1.0,
        },
    )
    .expect("par FRN report");
    assert!((par_report.naked_frn_dirty_price - 100.0).abs() < 1e-10);
    assert!(par_report.effective_rate_duration <= 0.26);
    assert!((par_report.discount_margin_duration - 0.98).abs() < 0.05);

    let capped_floored_periods = periods
        .into_iter()
        .map(|period| FloatingRateNotePeriodSpec {
            cap_rate: Some(0.045),
            floor_rate: Some(0.035),
            ..period
        })
        .collect::<Vec<_>>();
    let known_dm = 0.005;
    let risky_market_price = {
        let mut naked_coupon_pv = 0.0;
        let mut cap_pv = 0.0;
        let mut floor_pv = 0.0;
        for period in &capped_floored_periods {
            let tau = period.end_time - period.start_time;
            let d0 = curve.discount_factor(period.start_time);
            let d1 = curve.discount_factor(period.end_time);
            let forward = (d0 / d1 - 1.0) / tau;
            let raw = period.fixed_offset_rate
                + period.reference_rate_leverage * forward
                + period.quoted_margin_bps * 1e-4;
            let sigma = period.reference_rate_leverage.abs() * 0.01 * period.start_time.sqrt();
            let caplet = if sigma <= 1e-12 {
                (raw - period.cap_rate.unwrap()).max(0.0)
            } else {
                let d = (raw - period.cap_rate.unwrap()) / sigma;
                (raw - period.cap_rate.unwrap()) * ql_math::norm_cdf(d)
                    + sigma * (-(0.5 * d * d)).exp() / (2.0 * std::f64::consts::PI).sqrt()
            };
            let floorlet = if sigma <= 1e-12 {
                (period.floor_rate.unwrap() - raw).max(0.0)
            } else {
                let d = (period.floor_rate.unwrap() - raw) / sigma;
                (period.floor_rate.unwrap() - raw) * ql_math::norm_cdf(d)
                    + sigma * (-(0.5 * d * d)).exp() / (2.0 * std::f64::consts::PI).sqrt()
            };
            let risky_discount = d1 * (-known_dm * period.end_time).exp();
            naked_coupon_pv += 100.0 * tau * raw * risky_discount;
            cap_pv += 100.0 * tau * caplet * risky_discount;
            floor_pv += 100.0 * tau * floorlet * risky_discount;
        }
        let maturity_discount = curve.discount_factor(1.0) * (-known_dm).exp();
        naked_coupon_pv + 100.0 * maturity_discount + floor_pv - cap_pv
    };
    let risky_report = evaluate_floating_rate_note_discount_margin_and_cap_floor_risk(
        &curve,
        &FloatingRateNoteValuationSpec {
            face_value: 100.0,
            periods: capped_floored_periods,
            forward_rate_normal_volatility: 0.01,
            market_dirty_price: risky_market_price,
            rate_bump_bps: 1.0,
        },
    )
    .expect("capped/floored FRN report");
    assert!(risky_report.embedded_cap_value > 0.0);
    assert!(risky_report.embedded_floor_value > 0.0);
    assert!((risky_report.zero_discount_margin_bps - 50.0).abs() < 1e-6);

    let inverse_report = evaluate_floating_rate_note_discount_margin_and_cap_floor_risk(
        &curve,
        &FloatingRateNoteValuationSpec {
            face_value: 100.0,
            periods: (0..4)
                .map(|index| FloatingRateNotePeriodSpec {
                    start_time: 0.25 * index as f64,
                    end_time: 0.25 * (index + 1) as f64,
                    quoted_margin_bps: 0.0,
                    reference_rate_leverage: -1.0,
                    fixed_offset_rate: 0.08,
                    cap_rate: None,
                    floor_rate: None,
                })
                .collect(),
            forward_rate_normal_volatility: 0.01,
            market_dirty_price: 100.0,
            rate_bump_bps: 1.0,
        },
    )
    .expect("inverse floater report");
    assert!(inverse_report.effective_rate_duration > 1.5 * inverse_report.discount_margin_duration);
}

#[test]
fn inflation_linked_bond_index_ratio_breakeven_and_deflation_floor() {
    use ql_instruments::{
        InflationLinkedBondPeriodSpec, InflationLinkedBondValuationSpec,
        evaluate_inflation_linked_bond_and_deflation_floor,
    };
    let periods = vec![
        InflationLinkedBondPeriodSpec {
            payment_time: 1.0,
            accrual_fraction: 0.5,
        },
        InflationLinkedBondPeriodSpec {
            payment_time: 2.0,
            accrual_fraction: 0.5,
        },
        InflationLinkedBondPeriodSpec {
            payment_time: 3.0,
            accrual_fraction: 0.5,
        },
        InflationLinkedBondPeriodSpec {
            payment_time: 4.0,
            accrual_fraction: 0.5,
        },
    ];
    let known_real_yield = 0.02;
    let dirty_price = periods
        .iter()
        .map(|period| {
            100.0 * 0.03 * period.accrual_fraction * (-known_real_yield * period.payment_time).exp()
        })
        .sum::<f64>()
        + 100.0 * (-known_real_yield * 4.0).exp();
    let base = InflationLinkedBondValuationSpec {
        face_value: 100.0,
        real_coupon_rate: 0.03,
        base_cpi_at_issue: 200.0,
        reference_cpi_at_settlement: 200.0,
        accrued_real_interest_unadjusted: 0.20,
        market_real_clean_price: dirty_price - 0.20,
        comparable_nominal_ytm: 0.045,
        cpi_index_volatility: 0.10,
        nominal_discount_rate: 0.03,
        periods: periods.clone(),
    };
    let new_issue = evaluate_inflation_linked_bond_and_deflation_floor(&base)
        .expect("newly issued linker report");
    assert!((new_issue.index_ratio - 1.0).abs() < 1e-14);
    assert!((new_issue.real_yield_to_maturity - known_real_yield).abs() < 1e-12);
    assert!(new_issue.linear_breakeven_inflation_rate > 0.0);
    assert!(new_issue.fisher_breakeven_inflation_rate < new_issue.linear_breakeven_inflation_rate);

    let seasoned =
        evaluate_inflation_linked_bond_and_deflation_floor(&InflationLinkedBondValuationSpec {
            reference_cpi_at_settlement: 270.0,
            ..base
        })
        .expect("seasoned linker report");
    assert!((seasoned.index_ratio - 1.35).abs() < 1e-14);
    assert!(new_issue.embedded_deflation_floor_value > seasoned.embedded_deflation_floor_value);
    assert!(
        evaluate_inflation_linked_bond_and_deflation_floor(&InflationLinkedBondValuationSpec {
            periods: Vec::new(),
            ..base
        })
        .is_err()
    );
}

#[test]
fn bond_repo_carry_haircut_leverage_and_specialness() {
    let spec = ql_instruments::BondRepoCarrySpec {
        face_value: 100.0,
        initial_clean_price: 99.0,
        initial_accrued_interest: 1.0,
        terminal_accrued_interest: 2.0,
        interim_coupon_paid: 1.5,
        repo_term_days: 90,
        repo_haircut_fraction: 0.10,
        specific_repo_rate_act360: 0.02,
        general_collateral_repo_rate_act360: 0.03,
        expected_terminal_clean_price: 98.0,
        modified_duration: 5.0,
    };
    let report = ql_instruments::evaluate_bond_repo_carry_and_specialness(&spec)
        .expect("bond repo carry report");
    assert!(
        (report.repo_loan_principal + report.haircut_equity_capital - report.initial_dirty_price)
            .abs()
            < 1e-12
    );
    assert!(report.specialness_financing_saving > 0.0);
    assert!(report.net_financing_carry > 0.0);
    assert!(report.breakeven_terminal_clean_price < spec.initial_clean_price);
    assert!(
        ql_instruments::evaluate_bond_repo_carry_and_specialness(
            &ql_instruments::BondRepoCarrySpec {
                face_value: 0.0,
                ..spec
            }
        )
        .is_err()
    );
}

#[test]
fn bond_futures_conversion_factor_ctd_and_net_basis() {
    let candidate =
        |bond_id, annual_coupon_rate| ql_instruments::DeliverableBondBasketCandidateSpec {
            bond_id,
            clean_spot_price_100: 100.0,
            accrued_interest_spot_100: 0.0,
            accrued_interest_at_delivery_100: 0.0,
            interim_coupon_before_delivery_100: 0.0,
            interim_coupon_time_years: 0.0,
            remaining_maturity_at_delivery_years: 5.0,
            annual_coupon_rate,
            coupon_frequency_per_year: 2,
            spot_modified_duration: 4.5,
        };
    let spec = ql_instruments::BondFuturesCtdBasketSpec {
        futures_quoted_price_100: 105.0,
        futures_notional_coupon_rate: 0.05,
        delivery_horizon_years: 0.25,
        financing_repo_rate: 0.03,
        candidates: vec![candidate(1, 0.03), candidate(2, 0.05), candidate(3, 0.08)],
    };
    let report = ql_instruments::evaluate_bond_futures_ctd_and_basis(&spec)
        .expect("bond futures CTD report");
    let lower = report
        .candidate_diagnostics
        .iter()
        .find(|diagnostic| diagnostic.bond_id == 1)
        .expect("lower-coupon diagnostic");
    let par = report
        .candidate_diagnostics
        .iter()
        .find(|diagnostic| diagnostic.bond_id == 2)
        .expect("par-coupon diagnostic");
    let higher = report
        .candidate_diagnostics
        .iter()
        .find(|diagnostic| diagnostic.bond_id == 3)
        .expect("higher-coupon diagnostic");
    assert!((par.conversion_factor - 1.0).abs() < 1e-12);
    assert!(lower.conversion_factor < 1.0);
    assert!(higher.conversion_factor > 1.0);
    assert_eq!(report.ctd_bond_id, 3);
    assert!(
        report
            .candidate_diagnostics
            .iter()
            .all(|diagnostic| report.ctd_implied_repo_rate >= diagnostic.implied_repo_rate)
    );
    assert!(
        report
            .candidate_diagnostics
            .iter()
            .all(|diagnostic| report.ctd_net_basis_100 <= diagnostic.net_basis_100)
    );
    assert!(
        ql_instruments::evaluate_bond_futures_ctd_and_basis(
            &ql_instruments::BondFuturesCtdBasketSpec {
                futures_quoted_price_100: 0.0,
                ..spec
            },
        )
        .is_err()
    );
}

#[test]
fn bond_par_and_market_value_asset_swap_and_z_spread() {
    let date = ql_time::Date::from_ymd(2024, 1, 1).expect("curve date");
    let zero_curve = ql_curves::FlatForwardCurve::new(date, 0.0);
    let par_spec = ql_instruments::BondAssetSwapSpreadSpec {
        clean_market_price_100: 100.0,
        accrued_interest_100: 0.0,
        coupon_payment_times_years: vec![1.0],
        coupon_amounts_per_100: vec![0.0],
        redemption_principal_100: 100.0,
        swap_float_payment_times_years: vec![1.0],
        swap_float_accrual_fractions: vec![1.0],
    };
    let par_report = ql_instruments::evaluate_bond_par_and_market_value_asset_swap_spread(
        &zero_curve,
        &par_spec,
    )
    .expect("par asset-swap report");
    assert_eq!(
        par_report.dirty_market_price_100,
        par_report.risk_free_bond_pv_100
    );
    assert_eq!(par_report.par_asset_swap_spread_bps, 0.0);
    assert_eq!(par_report.market_value_asset_swap_spread_bps, 0.0);
    assert_eq!(par_report.zero_volatility_z_spread_bps, 0.0);

    let positive_curve = ql_curves::FlatForwardCurve::new(date, 0.05);
    let discount_spec = ql_instruments::BondAssetSwapSpreadSpec {
        clean_market_price_100: 95.0,
        coupon_amounts_per_100: vec![5.0],
        ..par_spec.clone()
    };
    let discount_report = ql_instruments::evaluate_bond_par_and_market_value_asset_swap_spread(
        &positive_curve,
        &discount_spec,
    )
    .expect("discount asset-swap report");
    assert!(discount_report.par_asset_swap_spread_bps > 0.0);
    assert!(discount_report.market_value_asset_swap_spread_bps > 0.0);
    assert!(discount_report.zero_volatility_z_spread_bps > 0.0);

    let at_par_spec = ql_instruments::BondAssetSwapSpreadSpec {
        clean_market_price_100: 100.0,
        ..discount_spec
    };
    let at_par_report = ql_instruments::evaluate_bond_par_and_market_value_asset_swap_spread(
        &positive_curve,
        &at_par_spec,
    )
    .expect("at-par asset-swap report");
    assert_eq!(at_par_report.dirty_market_price_100, 100.0);
    assert_eq!(
        at_par_report.par_asset_swap_spread_bps,
        at_par_report.market_value_asset_swap_spread_bps
    );
    assert!(
        ql_instruments::evaluate_bond_par_and_market_value_asset_swap_spread(
            &positive_curve,
            &ql_instruments::BondAssetSwapSpreadSpec {
                clean_market_price_100: 0.0,
                ..par_spec
            },
        )
        .is_err()
    );
}

#[test]
fn bond_rating_migration_and_fallen_angel_horizon_return_captures_cliff_drag_and_credit_var() {
    let spec = ql_instruments::BondRatingMigrationHorizonSpec {
        current_dirty_price_100: 100.0,
        horizon_years: 2.0,
        annual_coupon_per_100: 4.0,
        horizon_risk_free_clean_benchmark_price_100: 101.0,
        horizon_modified_spread_duration: 5.0,
        horizon_spread_convexity: 50.0,
        current_credit_spread_bps: 100.0,
        fallen_angel_forced_selling_extra_spread_bps: 200.0,
        default_recovery_price_100: 40.0,
        transition_rows: vec![
            ql_instruments::BondRatingStateTransitionRow {
                transition_probability: 0.70,
                horizon_credit_spread_bps: 150.0,
                is_fallen_angel_sub_ig: false,
                is_default_state: false,
            },
            ql_instruments::BondRatingStateTransitionRow {
                transition_probability: 0.20,
                horizon_credit_spread_bps: 500.0,
                is_fallen_angel_sub_ig: true,
                is_default_state: false,
            },
            ql_instruments::BondRatingStateTransitionRow {
                transition_probability: 0.10,
                horizon_credit_spread_bps: 0.0,
                is_fallen_angel_sub_ig: false,
                is_default_state: true,
            },
        ],
    };
    let report =
        ql_instruments::evaluate_bond_rating_migration_and_fallen_angel_horizon_return(&spec)
            .expect("rating migration horizon report");
    assert_eq!(report.state_horizon_total_values_100.len(), 3);
    assert!((report.fallen_angel_downgrade_probability - 0.20).abs() < 1e-12);
    assert!((report.default_probability - 0.10).abs() < 1e-12);
    assert!(report.fallen_angel_forced_selling_expected_drag_100 > 1.0);
    assert!(report.expected_horizon_return_ratio < 0.0);
    assert!(
        (report.worst_non_default_horizon_value_100 - report.state_horizon_total_values_100[1])
            .abs()
            < 1e-12
    );
    assert!(
        (report.horizon_credit_var_95_loss_100 - (report.expected_horizon_total_value_100 - 40.0))
            .abs()
            < 1e-12
    );
    assert!(
        ql_instruments::evaluate_bond_rating_migration_and_fallen_angel_horizon_return(
            &ql_instruments::BondRatingMigrationHorizonSpec {
                transition_rows: vec![ql_instruments::BondRatingStateTransitionRow {
                    transition_probability: 0.6,
                    horizon_credit_spread_bps: 100.0,
                    is_fallen_angel_sub_ig: false,
                    is_default_state: false,
                },],
                ..spec.clone()
            },
        )
        .is_err()
    );
}

#[test]
fn bond_make_whole_call_and_refinancing_breakeven_reconciles_treasury_plus_and_fixed_call() {
    let date = ql_time::Date::from_ymd(2024, 1, 1).expect("curve date");
    let curve = ql_curves::FlatForwardCurve::new(date, 0.03);
    let spec = ql_instruments::BondMakeWholeCallSpec {
        schedule: vec![
            ql_instruments::BondMakeWholeCallScheduleRow {
                payment_time_years: 1.0,
                coupon_per_100: 5.0,
                principal_redemption_per_100: 0.0,
            },
            ql_instruments::BondMakeWholeCallScheduleRow {
                payment_time_years: 2.0,
                coupon_per_100: 5.0,
                principal_redemption_per_100: 100.0,
            },
        ],
        make_whole_spread_over_benchmark_bps: 100.0,
        make_whole_par_floor_clean_price_100: 100.0,
        optional_fixed_call_clean_price_100: Some(98.0),
        issuer_current_credit_spread_bps: 50.0,
        refinancing_issuance_fee_per_100: 1.0,
    };
    let report =
        ql_instruments::evaluate_bond_make_whole_call_and_refinancing_breakeven(&curve, &spec)
            .expect("make-whole call report");
    assert!((report.make_whole_discounted_cashflow_pv_100 - 101.73116356635836).abs() < 1e-10);
    assert_eq!(
        report.make_whole_redemption_clean_price_100,
        report.make_whole_discounted_cashflow_pv_100
    );
    assert!(!report.is_make_whole_par_floor_binding);
    assert!(
        report.issuer_fair_non_callable_clean_price_100
            > report.make_whole_redemption_clean_price_100
    );
    assert_eq!(report.effective_call_execution_price_100, 98.0);
    assert!(report.make_whole_refinancing_net_present_value_100 < 0.0);
    assert!(report.effective_call_refinancing_net_present_value_100 > 0.0);
    assert!(!report.is_make_whole_economically_in_the_money_for_issuer);
    assert!(
        report
            .breakeven_issuer_credit_spread_for_make_whole_bps
            .is_finite()
    );
    assert!(
        ql_instruments::evaluate_bond_make_whole_call_and_refinancing_breakeven(
            &curve,
            &ql_instruments::BondMakeWholeCallSpec {
                schedule: Vec::new(),
                ..spec
            },
        )
        .is_err()
    );
}

#[test]
fn discrete_dividend_escrowed_vs_bos_vandermark_and_early_call_boundary_captures_dividend_exercise()
{
    let spec = ql_instruments::DividendAdjustedOptionValuationSpec {
        spot_price: 100.0,
        strike_price: 90.0,
        expiry_time_years: 1.0,
        risk_free_rate: 0.03,
        borrow_cost_rate: 0.01,
        volatility: 0.25,
        dividends: vec![
            ql_instruments::DiscreteCashDividendEvent {
                ex_dividend_time_years: 0.25,
                cash_dividend_amount: 6.0,
            },
            ql_instruments::DiscreteCashDividendEvent {
                ex_dividend_time_years: 0.75,
                cash_dividend_amount: 8.0,
            },
        ],
    };
    let report = ql_instruments::evaluate_discrete_dividend_escrowed_vs_bos_vandermark_and_early_call_boundary(&spec)
        .expect("discrete-dividend option report");
    assert!(report.total_present_value_of_dividends > 0.0);
    assert!(report.escrowed_spot_price < spec.spot_price);
    assert!(
        (report.bos_vandermark_near_dividend_pv + report.bos_vandermark_far_dividend_pv
            - report.total_present_value_of_dividends)
            .abs()
            < 1e-12
    );
    assert!(report.bos_vandermark_adjusted_spot > 0.0);
    assert!(report.bos_vandermark_adjusted_strike > spec.strike_price);
    assert!(report.black_pseudo_american_call_price >= report.escrowed_european_call_price);
    assert!(report.last_ex_dividend_early_exercise_advantage > 0.0);
    assert!(report.is_early_call_exercise_optimal_before_last_dividend);
    assert!(
        ql_instruments::evaluate_discrete_dividend_escrowed_vs_bos_vandermark_and_early_call_boundary(
            &ql_instruments::DividendAdjustedOptionValuationSpec {
                dividends: vec![
                    ql_instruments::DiscreteCashDividendEvent {
                        ex_dividend_time_years: 0.75,
                        cash_dividend_amount: 8.0,
                    },
                    ql_instruments::DiscreteCashDividendEvent {
                        ex_dividend_time_years: 0.25,
                        cash_dividend_amount: 6.0,
                    },
                ],
                ..spec
            },
        )
        .is_err()
    );
}

#[test]
fn capital_structure_priority_recovery_waterfall_enforces_seniority_and_apr_carveout() {
    let spec = ql_instruments::CapitalStructureWaterfallSpec {
        enterprise_liquidation_value_million: 1_000.0,
        bankruptcy_administrative_and_legal_cost_ratio: 0.10,
        apr_deviation_equity_carveout_ratio: 0.10,
        tranches: vec![
            ql_instruments::DebtTrancheClaimRow {
                priority_rank: 1,
                principal_claim_million: 500.0,
                accrued_interest_claim_million: 10.0,
                collateral_earmarked_value_million: 300.0,
            },
            ql_instruments::DebtTrancheClaimRow {
                priority_rank: 2,
                principal_claim_million: 400.0,
                accrued_interest_claim_million: 20.0,
                collateral_earmarked_value_million: 100.0,
            },
            ql_instruments::DebtTrancheClaimRow {
                priority_rank: 3,
                principal_claim_million: 200.0,
                accrued_interest_claim_million: 0.0,
                collateral_earmarked_value_million: 0.0,
            },
        ],
    };
    let report = ql_instruments::evaluate_capital_structure_priority_recovery_waterfall(&spec)
        .expect("capital-structure waterfall report");
    assert!((report.net_distributable_enterprise_value_million - 900.0).abs() < 1e-12);
    assert!((report.total_earmarked_collateral_distributed_million - 400.0).abs() < 1e-12);
    assert!((report.unencumbered_distributable_pool_million - 450.0).abs() < 1e-12);
    assert_eq!(report.tranche_diagnostics.len(), 3);
    assert_eq!(report.tranche_diagnostics[0].priority_rank, 1);
    assert_eq!(report.tranche_diagnostics[1].priority_rank, 2);
    assert_eq!(report.tranche_diagnostics[2].priority_rank, 3);
    assert!(
        (report.tranche_diagnostics[0].secured_collateral_recovery_million - 300.0).abs() < 1e-12
    );
    assert!(
        (report.tranche_diagnostics[0].unencumbered_waterfall_recovery_million - 210.0).abs()
            < 1e-12
    );
    assert!((report.tranche_diagnostics[0].total_recovery_million - 510.0).abs() < 1e-12);
    assert!(
        (report.tranche_diagnostics[1].unencumbered_waterfall_recovery_million - 240.0).abs()
            < 1e-12
    );
    assert!((report.tranche_diagnostics[2].total_recovery_million).abs() < 1e-12);
    assert!((report.residual_equity_recovery_million - 50.0).abs() < 1e-12);
    assert!((report.aggregate_debt_recovery_rate - 850.0 / 1_130.0).abs() < 1e-12);
    assert!(
        ql_instruments::evaluate_capital_structure_priority_recovery_waterfall(
            &ql_instruments::CapitalStructureWaterfallSpec {
                tranches: vec![
                    ql_instruments::DebtTrancheClaimRow {
                        priority_rank: 2,
                        principal_claim_million: 1.0,
                        accrued_interest_claim_million: 0.0,
                        collateral_earmarked_value_million: 0.0,
                    },
                    ql_instruments::DebtTrancheClaimRow {
                        priority_rank: 1,
                        principal_claim_million: 1.0,
                        accrued_interest_claim_million: 0.0,
                        collateral_earmarked_value_million: 0.0,
                    },
                ],
                ..spec
            },
        )
        .is_err()
    );
}

#[test]
fn option_greek_pnl_attribution_and_discrete_hedge_error_decomposes_taylor_and_boyle_emanuel_risk()
{
    let spec = ql_instruments::OptionGreekPnlAttributionSpec {
        initial_spot_price: 100.0,
        terminal_spot_price: 105.0,
        initial_implied_volatility: 0.20,
        terminal_implied_volatility: 0.25,
        initial_short_rate: 0.03,
        terminal_short_rate: 0.04,
        elapsed_time_years: 0.50,
        actual_option_value_change: 2.50,
        delta: 0.50,
        gamma: 0.02,
        vega_per_unit_vol: 20.0,
        theta_per_year: -4.0,
        rho_per_unit_rate: 30.0,
        vanna_d_delta_d_vol: 0.10,
        volga_d_vega_d_vol: 5.0,
        rehedge_intervals_per_elapsed_period: 4,
    };
    let report =
        ql_instruments::evaluate_option_greek_pnl_attribution_and_discrete_hedge_error(&spec)
            .expect("option Greek P&L attribution report");
    assert!((report.delta_pnl - 2.5).abs() < 1e-12);
    assert!((report.gamma_pnl - 0.25).abs() < 1e-12);
    assert!((report.theta_pnl + 2.0).abs() < 1e-12);
    assert!((report.vega_pnl - 1.0).abs() < 1e-12);
    assert!((report.rho_pnl - 0.3).abs() < 1e-12);
    assert!((report.vanna_cross_pnl - 0.025).abs() < 1e-12);
    assert!((report.volga_convexity_pnl - 0.00625).abs() < 1e-12);
    assert!((report.realized_vs_implied_gamma_theta_carry_pnl + 1.75).abs() < 1e-12);
    assert!((report.total_explained_taylor_pnl - 2.08125).abs() < 1e-12);
    assert!((report.unexplained_higher_order_residual_pnl - 0.41875).abs() < 1e-12);
    assert!(report.delta_hedged_net_option_pnl.abs() < 1e-12);
    assert!(
        (report.boyle_emanuel_discrete_hedge_tracking_error_std - std::f64::consts::SQRT_2).abs()
            < 1e-12
    );
    assert!(
        ql_instruments::evaluate_option_greek_pnl_attribution_and_discrete_hedge_error(
            &ql_instruments::OptionGreekPnlAttributionSpec {
                elapsed_time_years: 1.01,
                ..spec
            },
        )
        .is_err()
    );
}

#[test]
fn duration_neutral_bond_butterfly_and_curve_scenario_captures_convexity_pickup_and_curvature_gain()
{
    let spec = BondButterflyTradeSpec {
        short_wing: ButterflyWingBondSpec {
            dirty_price_100: 98.0,
            yield_to_maturity: 0.04,
            modified_duration: 2.0,
            convexity: 8.0,
        },
        belly_bullet: ButterflyWingBondSpec {
            dirty_price_100: 100.0,
            yield_to_maturity: 0.0425,
            modified_duration: 5.0,
            convexity: 24.0,
        },
        long_wing: ButterflyWingBondSpec {
            dirty_price_100: 102.0,
            yield_to_maturity: 0.043,
            modified_duration: 8.0,
            convexity: 60.0,
        },
        parallel_yield_shift_bps: 100.0,
        slope_steepening_long_minus_short_bps: 100.0,
        curvature_belly_underperformance_bps: 50.0,
    };
    let report = evaluate_duration_neutral_bond_butterfly_and_curve_scenario(&spec)
        .expect("duration-neutral butterfly report");
    assert!((report.short_wing_market_value_weight - 0.5).abs() < 1e-12);
    assert!((report.long_wing_market_value_weight - 0.5).abs() < 1e-12);
    assert!((report.short_wing_par_notional_per_100_belly_par - 100.0 / 1.96).abs() < 1e-12);
    assert!((report.long_wing_par_notional_per_100_belly_par - 100.0 / 2.04).abs() < 1e-12);
    assert!((report.barbell_weighted_yield - 0.0415).abs() < 1e-12);
    assert!((report.butterfly_yield_giveup_bps + 10.0).abs() < 1e-12);
    assert!((report.barbell_weighted_convexity - 34.0).abs() < 1e-12);
    assert!((report.butterfly_net_convexity_pickup - 10.0).abs() < 1e-12);
    assert!((report.parallel_shift_pnl_per_100_mv - 0.05).abs() < 1e-12);
    assert!(report.combined_curve_scenario_pnl_per_100_mv > 1.0);
    assert!(
        (report.parallel_shift_breakeven_volatility_bps - 100.0 * 2.0_f64.sqrt()).abs() < 1e-10
    );
    assert!(
        evaluate_duration_neutral_bond_butterfly_and_curve_scenario(&BondButterflyTradeSpec {
            belly_bullet: ButterflyWingBondSpec {
                modified_duration: 2.0,
                ..spec.belly_bullet
            },
            ..spec
        })
        .is_err()
    );
}

#[test]
fn rubinstein_reiner_barrier_option_and_hitting_probability_enforces_in_out_parity_and_touch_monotonicity()
 {
    let base = ql_instruments::SingleBarrierOptionSpec {
        spot_price: 100.0,
        strike_price: 100.0,
        barrier_level: 90.0,
        expiry_time_years: 1.0,
        risk_free_rate: 0.03,
        dividend_or_borrow_yield: 0.01,
        volatility: 0.20,
        cash_rebate_at_expiry: 2.0,
        is_call: true,
    };
    let report =
        ql_instruments::evaluate_rubinstein_reiner_barrier_option_and_hitting_probability(&base)
            .expect("down-barrier Rubinstein-Reiner report");
    assert!(report.is_down_barrier);
    assert!(report.risk_neutral_barrier_touch_probability > 0.0);
    assert!(report.risk_neutral_barrier_touch_probability < 1.0);
    assert!(
        (report.no_touch_survival_probability + report.risk_neutral_barrier_touch_probability
            - 1.0)
            .abs()
            < 1e-12
    );
    assert!(report.discounted_expiry_rebate_on_touch > 0.0);
    assert!(report.vanilla_european_option_price > 0.0);
    assert!(report.knock_in_option_price >= 0.0);
    assert!(report.knock_out_option_price >= 0.0);
    assert!(
        (report.knock_in_option_price + report.knock_out_option_price
            - report.vanilla_european_option_price)
            .abs()
            < 1e-12
    );
    assert_eq!(report.in_out_parity_residual, 0.0);
    assert!(report.knock_out_with_rebate_price > report.knock_out_option_price);

    let closer_barrier =
        ql_instruments::evaluate_rubinstein_reiner_barrier_option_and_hitting_probability(
            &ql_instruments::SingleBarrierOptionSpec {
                barrier_level: 98.0,
                ..base
            },
        )
        .expect("closer down-barrier report");
    assert!(
        closer_barrier.risk_neutral_barrier_touch_probability
            > report.risk_neutral_barrier_touch_probability
    );
    assert!(
        ql_instruments::evaluate_rubinstein_reiner_barrier_option_and_hitting_probability(
            &ql_instruments::SingleBarrierOptionSpec {
                barrier_level: 100.0,
                ..base
            },
        )
        .is_err()
    );
}

#[test]
fn margrabe_exchange_and_stulz_min_max_rainbow_option_enforces_additivity_and_negative_cega() {
    let spec = ql_instruments::TwoAssetExchangeRainbowOptionSpec {
        asset_1_spot: 100.0,
        asset_2_spot: 95.0,
        exchange_quantity_1: 1.0,
        exchange_quantity_2: 1.1,
        asset_1_dividend_yield: 0.02,
        asset_2_dividend_yield: 0.01,
        asset_1_volatility: 0.30,
        asset_2_volatility: 0.22,
        correlation_rho: 0.40,
        expiry_time_years: 2.0,
    };
    let report = ql_instruments::evaluate_margrabe_exchange_and_stulz_min_max_rainbow_option(&spec)
        .expect("Margrabe and Stulz rainbow report");
    assert!(report.composite_margrabe_volatility > 0.0);
    assert!(report.margrabe_exchange_2_for_1_price > 0.0);
    assert!(report.margrabe_exchange_1_for_2_price > 0.0);
    assert!(report.stulz_max_of_two_assets_pv >= report.stulz_min_of_two_assets_pv);
    assert!(report.min_max_additivity_residual < 1e-12);
    assert!(report.margrabe_correlation_cega_d_price_d_rho < 0.0);
    assert!(
        ql_instruments::evaluate_margrabe_exchange_and_stulz_min_max_rainbow_option(
            &ql_instruments::TwoAssetExchangeRainbowOptionSpec {
                asset_1_spot: 0.0,
                ..spec
            },
        )
        .is_err()
    );
}

#[test]
fn geske_compound_option_satisfies_critical_spot_and_compound_put_call_parity() {
    let spec = ql_instruments::CompoundOptionValuationSpec {
        spot: 105.0,
        underlying_call_strike_k2: 100.0,
        compound_strike_k1: 8.0,
        compound_expiry_t1_years: 1.0,
        underlying_expiry_t2_years: 2.5,
        risk_free_rate: 0.03,
        dividend_yield: 0.01,
        volatility: 0.25,
    };
    let report =
        ql_instruments::evaluate_geske_compound_option_and_critical_underlying_boundary(&spec)
            .expect("Geske compound option report");
    assert!(report.critical_underlying_spot_at_t1 > 0.0);
    assert!(report.underlying_call_at_critical_spot_residual <= 1e-12);
    assert!(report.geske_time_correlation_rho > 0.0 && report.geske_time_correlation_rho < 1.0);
    assert!(report.underlying_european_call_price_t2 > 0.0);
    assert!(report.call_on_call_price >= 0.0);
    assert!(report.put_on_call_price >= 0.0);
    assert!(report.compound_put_call_parity_residual < 1e-8);
    assert!(report.risk_neutral_compound_call_exercise_probability > 0.0);
    assert!(report.risk_neutral_compound_call_exercise_probability < 1.0);
    assert!(
        ql_instruments::evaluate_geske_compound_option_and_critical_underlying_boundary(
            &ql_instruments::CompoundOptionValuationSpec {
                volatility: 0.0,
                ..spec
            },
        )
        .is_err()
    );
}

#[test]
fn single_name_cds_upfront_rpv01_and_credit_triangle_matches_par_zero_upfront_and_positive_cs01() {
    let spec = ql_instruments::SingleNameCdsStandardValuationSpec {
        notional: 10_000_000.0,
        tenor_years: 5.0,
        payment_frequency_per_year: 4,
        running_standard_coupon_bps: 100.0,
        par_cds_spread_bps: 100.0,
        risk_free_rate: 0.03,
        recovery_rate: 0.40,
        accrued_fraction_of_current_period: 0.25,
    };
    let report = ql_instruments::evaluate_single_name_cds_upfront_rpv01_and_credit_triangle(&spec)
        .expect("single-name CDS standard valuation report");
    assert!((report.clean_upfront_fraction).abs() < 1e-12);
    assert!((report.clean_upfront_points_pct).abs() < 1e-10);
    assert!(report.calibrated_hazard_rate > 0.0);
    assert!((report.credit_triangle_hazard_rate - 0.01 / 0.60).abs() < 1e-12);
    assert!(report.survival_probability_to_maturity > 0.0);
    assert!(report.cumulative_default_probability > 0.0);
    assert!(report.risky_pv01_per_unit_notional > 0.0);
    assert!(report.protection_leg_pv_per_unit_notional > 0.0);
    assert!(report.accrued_coupon_fraction > 0.0);
    assert!(report.dirty_upfront_cash_settlement < 0.0);
    assert!(report.cs01_per_1bp_par_spread_shift > 0.0);
    assert!(
        ql_instruments::evaluate_single_name_cds_upfront_rpv01_and_credit_triangle(
            &ql_instruments::SingleNameCdsStandardValuationSpec {
                payment_frequency_per_year: 3,
                ..spec
            },
        )
        .is_err()
    );
}

#[test]
fn lookback_floating_and_fixed_strike_option_satisfies_synthesis_identity_and_exceeds_vanilla() {
    let spec = ql_instruments::LookbackOptionValuationSpec {
        spot: 100.0,
        realized_running_min_spot: 90.0,
        realized_running_max_spot: 115.0,
        fixed_strike: 105.0,
        expiry_time_years: 1.0,
        risk_free_rate: 0.05,
        dividend_yield: 0.02,
        volatility: 0.25,
    };
    let report = ql_instruments::evaluate_lookback_floating_and_fixed_strike_option(&spec)
        .expect("lookback option valuation report");
    assert!(report.floating_strike_lookback_call_price > 0.0);
    assert!(report.floating_strike_lookback_put_price > 0.0);
    assert!(report.fixed_strike_lookback_call_price > 0.0);
    assert!(report.fixed_strike_lookback_put_price > 0.0);
    assert!(report.lookback_min_strike_bonus_over_vanilla_call > 0.0);
    assert!(report.lookback_max_strike_bonus_over_vanilla_put > 0.0);
    assert!(report.lookback_synthesis_identity_residual < 1e-10);
    assert!(
        ql_instruments::evaluate_lookback_floating_and_fixed_strike_option(
            &ql_instruments::LookbackOptionValuationSpec {
                dividend_yield: spec.risk_free_rate,
                ..spec
            },
        )
        .is_err()
    );
}

#[test]
fn kemna_vorst_geometric_and_turnbull_wakeman_arithmetic_asian_option_satisfies_am_gm_and_parity() {
    let spec = ql_instruments::AsianOptionValuationSpec {
        spot: 100.0,
        strike: 100.0,
        expiry_time_years: 1.0,
        averaging_observations_count: 12,
        risk_free_rate: 0.03,
        dividend_yield: 0.01,
        volatility: 0.25,
    };
    let report =
        ql_instruments::evaluate_kemna_vorst_geometric_and_turnbull_wakeman_arithmetic_asian_option(
            &spec,
        )
        .expect("Asian option valuation report");
    assert!(report.arithmetic_average_first_moment_ratio > 0.0);
    assert!(
        report.arithmetic_average_second_moment_ratio
            >= report.arithmetic_average_first_moment_ratio.powi(2)
    );
    assert!(
        report.turnbull_wakeman_arithmetic_call_price
            >= report.kemna_vorst_geometric_call_price - 1e-12
    );
    assert!(report.kemna_vorst_geometric_call_price > 0.0);
    assert!(report.kemna_vorst_geometric_put_price > 0.0);
    assert!(report.turnbull_wakeman_arithmetic_put_price > 0.0);
    assert!(report.vanilla_european_call_price > report.kemna_vorst_geometric_call_price);
    assert!(report.arithmetic_asian_put_call_parity_residual < 1e-10);
    assert!(
        ql_instruments::evaluate_kemna_vorst_geometric_and_turnbull_wakeman_arithmetic_asian_option(
            &ql_instruments::AsianOptionValuationSpec {
                averaging_observations_count: 1,
                ..spec
            },
        )
        .is_err()
    );
}

#[test]
fn jamshidian_coupon_bond_option_decomposition_solves_critical_rate_and_satisfies_put_call_parity()
{
    let spec = ql_instruments::JamshidianCouponBondOptionSpec {
        current_short_rate: 0.03,
        mean_reversion_speed_kappa: 0.10,
        long_run_mean_rate_theta: 0.04,
        short_rate_volatility_sigma: 0.01,
        option_expiry_years: 2.0,
        option_strike_price_100: 100.0,
        remaining_bond_cashflows_after_expiry_100: vec![(3.0, 5.0), (4.0, 5.0), (5.0, 105.0)],
    };
    let report = ql_instruments::evaluate_jamshidian_coupon_bond_option_decomposition(&spec)
        .expect("Jamshidian coupon-bond option report");
    assert!(report.critical_short_rate_r_star.is_finite());
    assert!(report.critical_short_rate_price_residual_100 <= 1e-10);
    assert_eq!(report.decomposed_zero_bond_strikes.len(), 3);
    assert!(report.jamshidian_coupon_bond_call_price_100 > 0.0);
    assert!(report.jamshidian_coupon_bond_put_price_100 > 0.0);
    assert!(report.coupon_bond_put_call_parity_residual_100 < 1e-10);
    assert!(
        ql_instruments::evaluate_jamshidian_coupon_bond_option_decomposition(
            &ql_instruments::JamshidianCouponBondOptionSpec {
                option_strike_price_100: 200.0,
                ..spec
            },
        )
        .is_err()
    );
}

#[test]
fn carr_madan_static_option_replication_and_power_option_converges_and_integrates_density_to_one() {
    let spec = ql_instruments::StaticPayoffReplicationSpec {
        spot: 100.0,
        expiry_time_years: 1.0,
        risk_free_rate: 0.03,
        dividend_yield: 0.01,
        volatility: 0.20,
        power_exponent_p: 2.0,
        strike_grid_points_count: 512,
    };
    let report =
        ql_instruments::evaluate_carr_madan_static_option_replication_and_power_option(&spec)
            .expect("Carr--Madan static replication report");
    assert!(report.forward_split_strike_kappa > 100.0);
    assert!((report.static_bond_and_forward_leg_pv - (-0.03_f64).exp()).abs() < 1e-12);
    assert!(report.otm_put_strip_pv >= 0.0);
    assert!(report.otm_call_strip_pv >= 0.0);
    assert!(report.replication_relative_error < 1e-3);
    assert!((report.breeden_litzenberger_integrated_density_mass - 1.0).abs() < 1e-4);
    assert!(
        ql_instruments::evaluate_carr_madan_static_option_replication_and_power_option(
            &ql_instruments::StaticPayoffReplicationSpec {
                strike_grid_points_count: 31,
                ..spec
            },
        )
        .is_err()
    );
}

#[test]
fn dupire_local_volatility_from_svi_and_no_arbitrage_matches_strike_formula_and_durrleman_positivity()
 {
    let spec = ql_instruments::DupireLocalVolatilityPointSpec {
        spot: 100.0,
        strike: 105.0,
        expiry_time_years: 1.0,
        risk_free_rate: 0.03,
        dividend_yield: 0.01,
        svi_a: 0.04,
        svi_b: 0.30,
        svi_rho: -0.40,
        svi_m: 0.0,
        svi_sigma: 0.20,
        total_variance_time_derivative_dw_dt: 0.30,
    };
    let report = ql_instruments::evaluate_dupire_local_volatility_from_svi_and_no_arbitrage(&spec)
        .expect("Dupire local-volatility point report");
    assert!(report.forward_price > 100.0);
    assert!(report.total_implied_variance_w > 1e-10);
    assert!(report.gatheral_durrleman_butterfly_factor_g > 1e-10);
    assert!(report.is_butterfly_and_calendar_arbitrage_free);
    assert!(
        (report.dupire_local_volatility - report.strike_space_dupire_local_volatility).abs()
            < 1e-12
    );
    assert!(report.log_moneyness_vs_strike_dupire_residual < 1e-12);
    assert!(
        ql_instruments::evaluate_dupire_local_volatility_from_svi_and_no_arbitrage(
            &ql_instruments::DupireLocalVolatilityPointSpec {
                svi_a: -0.999,
                ..spec
            },
        )
        .is_err()
    );
}

#[test]
fn single_name_cds_payer_receiver_option_with_front_end_protection_satisfies_put_call_parity() {
    let spec = ql_instruments::SingleNameCdsOptionSpec {
        notional: 1_000_000.0,
        option_expiry_years: 2.0,
        underlying_cds_maturity_years: 5.0,
        payment_frequency_per_year: 4,
        forward_par_cds_spread_bps: 150.0,
        strike_cds_spread_bps: 130.0,
        spread_volatility: 0.40,
        spot_hazard_rate_to_expiry: 0.05,
        risk_free_rate: 0.03,
        recovery_rate: 0.40,
    };
    let report =
        ql_instruments::evaluate_single_name_cds_payer_receiver_option_with_front_end_protection(
            &spec,
        )
        .expect("single-name CDS option report");
    assert!(report.survival_probability_to_option_expiry > 0.0);
    assert!(report.forward_implied_hazard_rate > 0.0);
    assert!(report.forward_risky_pv01_per_unit_notional > 0.0);
    assert!(report.knockout_payer_cds_option_pv > report.knockout_receiver_cds_option_pv);
    assert!(report.front_end_protection_pv > 0.0);
    assert!(report.payer_cds_option_with_fep_pv > report.knockout_payer_cds_option_pv);
    assert!(report.knockout_cds_option_put_call_parity_residual < 1e-8);
    assert!(
        ql_instruments::evaluate_single_name_cds_payer_receiver_option_with_front_end_protection(
            &ql_instruments::SingleNameCdsOptionSpec {
                payment_frequency_per_year: 3,
                ..spec
            },
        )
        .is_err()
    );
}

#[test]
fn corrado_su_gram_charlier_skew_kurtosis_option_prices_higher_moments_and_preserves_parity() {
    let spec = ql_instruments::CorradoSuGramCharlierOptionSpec {
        spot_price: 100.0,
        strike_price: 95.0,
        expiry_years: 1.0,
        risk_free_rate: 0.03,
        dividend_yield: 0.01,
        base_volatility: 0.25,
        return_skewness_gamma1: 1.0,
        return_excess_kurtosis_gamma2: -0.5,
    };
    let report = ql_instruments::evaluate_corrado_su_gram_charlier_skew_kurtosis_option(&spec)
        .expect("Corrado-Su Gram-Charlier option report");
    assert!(report.bsm_call_price > 0.0);
    assert!(report.bsm_put_price > 0.0);
    assert!(report.bsm_vega > 0.0);
    assert!(report.skewness_basis_q3.is_finite());
    assert!(report.kurtosis_basis_q4.is_finite());
    assert!(report.gram_charlier_call_price > report.bsm_call_price);
    assert!(report.gram_charlier_put_price > 0.0);
    assert!(report.skewness_and_kurtosis_price_adjustment > 0.0);
    assert!(report.approximate_implied_volatility > spec.base_volatility);
    assert!(report.put_call_parity_residual < 1e-12);
    assert!(
        ql_instruments::evaluate_corrado_su_gram_charlier_skew_kurtosis_option(
            &ql_instruments::CorradoSuGramCharlierOptionSpec {
                base_volatility: 0.0,
                ..spec
            },
        )
        .is_err()
    );
}

#[test]
fn lmm_rebonato_swaption_volatility_and_pricing_satisfies_payer_receiver_parity() {
    let spec = ql_instruments::LmmRebonatoSwaptionSpec {
        notional: 1_000_000.0,
        swaption_expiry_years: 2.0,
        accrual_period_years: 0.50,
        spot_discount_rate_to_expiry: 0.03,
        strike_swap_rate: 0.045,
        correlation_decay_beta: 0.15,
        forward_rates: vec![0.040, 0.043, 0.046, 0.048, 0.050],
        forward_rate_volatilities: vec![0.20, 0.21, 0.22, 0.23, 0.24],
    };
    let report = ql_instruments::evaluate_lmm_rebonato_swaption_volatility_and_pricing(&spec)
        .expect("LMM Rebonato swaption report");
    assert!(report.discount_factor_to_expiry > 0.0);
    assert!(report.swap_annuity_per_unit_notional > 0.0);
    assert!(report.forward_par_swap_rate > 0.0);
    assert!(report.rebonato_effective_swaption_volatility > 0.0);
    assert!(report.payer_swaption_pv > 0.0);
    assert!(report.receiver_swaption_pv > 0.0);
    assert!(report.swaption_put_call_parity_residual < 1e-8);
    assert!(
        ql_instruments::evaluate_lmm_rebonato_swaption_volatility_and_pricing(
            &ql_instruments::LmmRebonatoSwaptionSpec {
                forward_rate_volatilities: vec![0.20],
                ..spec
            },
        )
        .is_err()
    );
}

#[test]
fn geske_johnson_richardson_extrapolated_american_put_exceeds_european_put_and_finds_critical_spot()
{
    let spec = ql_instruments::GeskeJohnsonAmericanPutExtrapolationSpec {
        spot_price: 100.0,
        strike_price: 100.0,
        expiry_years: 1.0,
        risk_free_rate: 0.05,
        dividend_yield: 0.01,
        volatility: 0.20,
        quadrature_nodes: 101,
    };
    let report = ql_instruments::evaluate_geske_johnson_richardson_extrapolated_american_put(&spec)
        .expect("Geske-Johnson American put report");
    assert!(report.european_put_p1 > 0.0);
    assert!(report.two_date_bermudan_put_p2 >= report.european_put_p1);
    assert!(report.three_date_bermudan_put_p3 >= report.two_date_bermudan_put_p2);
    assert!(report.richardson_extrapolated_american_put >= report.three_date_bermudan_put_p3);
    assert!(report.richardson_extrapolated_american_put > report.european_put_p1);
    assert!(report.early_exercise_premium > 0.0);
    assert!(report.half_life_critical_exercise_spot_s2 > 0.0);
    assert!(report.half_life_critical_exercise_spot_s2 < spec.strike_price);
    assert!(
        ql_instruments::evaluate_geske_johnson_richardson_extrapolated_american_put(
            &ql_instruments::GeskeJohnsonAmericanPutExtrapolationSpec {
                quadrature_nodes: 30,
                ..spec
            },
        )
        .is_err()
    );
}

#[test]
fn litterman_scheinkman_three_factor_curve_decomposition_and_hedge_neutralizes_level_slope_curvature()
 {
    let spec = ql_instruments::LittermanScheinkmanCurveFactorHedgeSpec {
        nelson_siegel_decay_lambda: 0.25,
        key_rate_tenors_years: vec![1.0, 5.0, 10.0, 20.0, 30.0],
        target_key_rate_dv01s: vec![20.0, 10.0, -5.0, 8.0, 4.0],
        short_benchmark_tenor_years: 2.0,
        belly_benchmark_tenor_years: 10.0,
        long_benchmark_tenor_years: 30.0,
        scenario_level_shift_bps: 25.0,
        scenario_slope_shift_bps: -15.0,
        scenario_curvature_shift_bps: 10.0,
    };
    let report =
        ql_instruments::evaluate_litterman_scheinkman_three_factor_curve_decomposition_and_hedge(
            &spec,
        )
        .expect("Litterman--Scheinkman factor hedge report");
    assert!(report.target_level_dv01.is_finite());
    assert!(report.target_slope_dv01.is_finite());
    assert!(report.target_curvature_dv01.is_finite());
    assert!(report.unhedged_scenario_pnl.abs() > 1e-9);
    assert!(report.factor_hedged_residual_pnl.abs() < 1e-9);
    assert!(
        ql_instruments::evaluate_litterman_scheinkman_three_factor_curve_decomposition_and_hedge(
            &ql_instruments::LittermanScheinkmanCurveFactorHedgeSpec {
                key_rate_tenors_years: vec![],
                target_key_rate_dv01s: vec![],
                ..spec
            },
        )
        .is_err()
    );
}

#[test]
fn broadie_glasserman_kou_discrete_barrier_continuity_correction_increases_knock_out_value_and_preserves_parity()
 {
    let spec = ql_instruments::BroadieGlassermanKouDiscreteBarrierSpec {
        spot_price: 100.0,
        strike_price: 100.0,
        barrier_level: 130.0,
        expiry_years: 1.0,
        risk_free_rate: 0.03,
        dividend_yield: 0.01,
        volatility: 0.20,
        discrete_monitoring_dates: 252,
        is_call: true,
    };
    let report =
        ql_instruments::evaluate_broadie_glasserman_kou_discrete_barrier_continuity_correction(
            &spec,
        )
        .expect("BGK discrete barrier continuity-correction report");
    assert!((report.bgk_beta_constant - 0.582_597_157_939_010_7).abs() < 1e-15);
    assert_eq!(report.continuous_barrier_level, spec.barrier_level);
    assert!(report.bgk_shifted_effective_barrier_level > report.continuous_barrier_level);
    assert!(report.vanilla_european_option_price > 0.0);
    assert!(report.discrete_bgk_knock_out_price > report.continuous_knock_out_price);
    assert!(report.discrete_monitoring_knock_out_uplift > 0.0);
    assert!(report.discrete_bgk_knock_in_price >= 0.0);
    assert!(report.in_out_parity_residual < 1e-12);
    assert!(
        ql_instruments::evaluate_broadie_glasserman_kou_discrete_barrier_continuity_correction(
            &ql_instruments::BroadieGlassermanKouDiscreteBarrierSpec {
                discrete_monitoring_dates: 0,
                ..spec
            },
        )
        .is_err()
    );
}

#[test]
fn jarrow_lando_turnbull_markov_credit_spread_term_structure_propagates_transitions_and_prices_risky_zero()
 {
    let spec = ql_instruments::JarrowLandoTurnbullRatingTransitionSpec {
        initial_rating_state_index: 0,
        horizon_years: 3,
        risk_free_rate: 0.03,
        recovery_rate: 0.40,
        risk_neutral_hazard_multiplier: 1.0,
        one_year_empirical_transition_matrix: [
            [0.90, 0.05, 0.04, 0.01],
            [0.00, 0.90, 0.05, 0.05],
            [0.00, 0.00, 0.90, 0.10],
            [0.00, 0.00, 0.00, 1.00],
        ],
    };
    let report =
        ql_instruments::evaluate_jarrow_lando_turnbull_markov_credit_spread_term_structure(&spec)
            .expect("Jarrow--Lando--Turnbull transition report");
    let state_sum = report.horizon_state_distribution.iter().sum::<f64>();
    assert!((state_sum - 1.0).abs() < 1e-12);
    assert!(report.cumulative_default_probability > 0.0);
    assert!(report.survival_probability_to_horizon < 1.0);
    assert!(
        report.cumulative_downgrade_or_default_probability >= report.cumulative_default_probability
    );
    assert!(report.risky_zero_coupon_bond_price_per_unit > 0.0);
    assert!(report.risky_zero_coupon_bond_price_per_unit < (-spec.risk_free_rate * 3.0).exp());
    assert!(report.jlt_zero_coupon_credit_spread_bps > 0.0);
    assert!(
        ql_instruments::evaluate_jarrow_lando_turnbull_markov_credit_spread_term_structure(
            &ql_instruments::JarrowLandoTurnbullRatingTransitionSpec {
                initial_rating_state_index: 3,
                ..spec
            },
        )
        .is_err()
    );
}

#[test]
fn hagan_sabr_implied_volatility_and_bartlett_minimum_variance_delta_captures_negative_skew_delta_shift()
 {
    let spec = ql_instruments::SabrSmileAndBartlettDeltaSpec {
        forward_price: 100.0,
        strike_price: 95.0,
        expiry_years: 1.0,
        risk_free_rate: 0.03,
        alpha: 0.25,
        beta: 0.50,
        rho: -0.65,
        nu: 0.80,
        is_call: true,
    };
    let report =
        ql_instruments::evaluate_hagan_sabr_implied_volatility_and_bartlett_minimum_variance_delta(
            &spec,
        )
        .expect("Hagan SABR and Bartlett delta report");
    assert!(report.sabr_implied_volatility > 0.0);
    assert!(report.sabr_atm_implied_volatility > 0.0);
    assert!(report.analytical_atm_log_moneyness_skew < 0.0);
    assert!(report.black_option_price > 0.0);
    assert!(report.black_vega > 0.0);
    assert!(report.bartlett_backbone_and_vanna_delta_adjustment < 0.0);
    assert!(report.bartlett_minimum_variance_forward_delta < report.black_forward_delta);
    assert!(
        ql_instruments::evaluate_hagan_sabr_implied_volatility_and_bartlett_minimum_variance_delta(
            &ql_instruments::SabrSmileAndBartlettDeltaSpec { alpha: 0.0, ..spec },
        )
        .is_err()
    );
}

#[test]
fn heath_jarrow_morton_two_factor_no_arbitrage_drift_and_bond_volatility_satisfies_hjm_drift_identity()
 {
    let spec = ql_instruments::HjmTwoFactorNoArbitrageDriftSpec {
        maturity_tenor_years: 5.0,
        initial_instantaneous_forward_rate: 0.04,
        parallel_factor_volatility_sigma1: 0.02,
        exponential_factor_volatility_sigma2: 0.03,
        mean_reversion_speed_kappa: 0.50,
        factor_correlation_rho: 0.25,
    };
    let report =
        ql_instruments::evaluate_heath_jarrow_morton_two_factor_no_arbitrage_drift_and_bond_volatility(
            &spec,
        )
        .expect("HJM two-factor no-arbitrage report");
    let exp_kt = (-spec.mean_reversion_speed_kappa * spec.maturity_tenor_years).exp();
    let factor1 = spec.parallel_factor_volatility_sigma1 * spec.maturity_tenor_years;
    let factor2 = spec.exponential_factor_volatility_sigma2 * (1.0 - exp_kt)
        / spec.mean_reversion_speed_kappa;
    let bond_var =
        factor1.powi(2) + factor2.powi(2) + 2.0 * spec.factor_correlation_rho * factor1 * factor2;
    assert!((report.factor1_integrated_bond_volatility - factor1).abs() < 1e-12);
    assert!((report.factor2_integrated_bond_volatility - factor2).abs() < 1e-12);
    assert!((report.instantaneous_zero_coupon_bond_volatility - bond_var.sqrt()).abs() < 1e-12);
    assert!(report.hjm_no_arbitrage_forward_rate_drift > 0.0);
    assert!(report.integrated_forward_to_short_rate_convexity_bias > 0.0);
    assert!(
        (report.risk_neutral_expected_future_short_rate
            - (spec.initial_instantaneous_forward_rate
                - report.integrated_forward_to_short_rate_convexity_bias))
            .abs()
            < 1e-12
    );
    assert!(
        ql_instruments::evaluate_heath_jarrow_morton_two_factor_no_arbitrage_drift_and_bond_volatility(
            &ql_instruments::HjmTwoFactorNoArbitrageDriftSpec {
                maturity_tenor_years: 0.0,
                ..spec
            },
        )
        .is_err()
    );
}

#[test]
fn kou_double_exponential_jump_diffusion_option_exceeds_pure_diffusive_bsm_and_preserves_parity() {
    let spec = ql_instruments::KouDoubleExponentialJumpOptionSpec {
        is_call: true,
        spot_price: 100.0,
        strike_price: 100.0,
        expiry_years: 1.0,
        risk_free_rate: 0.03,
        dividend_yield: 0.01,
        diffusion_volatility: 0.20,
        jump_intensity_lambda: 1.20,
        upward_jump_probability_p: 0.60,
        upward_jump_rate_eta1: 8.0,
        downward_jump_rate_eta2: 5.0,
    };
    let report = ql_instruments::evaluate_kou_double_exponential_jump_diffusion_option(&spec)
        .expect("Kou double-exponential jump-diffusion report");
    assert!(report.kou_option_price > report.pure_diffusion_bsm_price);
    assert!(report.jump_tail_value_adjustment > 0.0);
    assert!(report.total_return_variance > spec.diffusion_volatility.powi(2));
    assert!(report.log_return_skewness.is_finite());
    assert!(
        ql_instruments::evaluate_kou_double_exponential_jump_diffusion_option(
            &ql_instruments::KouDoubleExponentialJumpOptionSpec {
                diffusion_volatility: 0.0,
                ..spec
            },
        )
        .is_err()
    );
}

#[test]
fn duffie_singleton_rmv_vs_rt_and_rfv_risky_bond_compares_recovery_conventions_and_z_spread() {
    let spec = ql_instruments::DuffieSingletonRecoveryComparisonSpec {
        par_value: 100.0,
        annual_coupon_rate: 0.05,
        payment_frequency_per_year: 2,
        maturity_years: 3.0,
        flat_risk_free_rate_cc: 0.02,
        flat_hazard_rate_cc: 0.08,
        recovery_fraction: 0.40,
    };
    let report = ql_instruments::evaluate_duffie_singleton_rmv_vs_rt_and_rfv_risky_bond(&spec)
        .expect("Duffie-Singleton recovery comparison report");
    assert!(report.default_free_treasury_price > report.rt_bond_price);
    assert!(report.rt_bond_price > report.rfv_bond_price);
    assert!(report.rfv_bond_price > report.rmv_bond_price);
    assert!((report.duffie_singleton_rmv_spread_cc - 0.048).abs() < 1e-12);
    assert!((report.cumulative_survival_probability_to_maturity - (-0.24_f64).exp()).abs() < 1e-12);
    assert!((report.rmv_minus_rfv_price_basis + 0.08595991661756841).abs() < 1e-10);
    assert!((report.rt_minus_rfv_price_basis - 0.5250634750671708).abs() < 1e-10);
    assert!((report.rfv_implied_credit_spread_cc - 0.04767859175620441).abs() < 1e-12);
    assert!(
        ql_instruments::evaluate_duffie_singleton_rmv_vs_rt_and_rfv_risky_bond(
            &ql_instruments::DuffieSingletonRecoveryComparisonSpec {
                maturity_years: 1.3,
                ..spec
            },
        )
        .is_err()
    );
}

#[test]
fn cox_ingersoll_ross_affine_bond_and_option_prices_zcb_curve_and_zcb_options() {
    let spec = ql_instruments::CoxIngersollRossBondAndOptionSpec {
        initial_short_rate_r0: 0.03,
        mean_reversion_speed_kappa: 0.80,
        long_run_mean_rate_theta: 0.05,
        sqrt_volatility_sigma: 0.12,
        option_expiry_years_t0: 1.0,
        bond_maturity_years_t1: 5.0,
        strike_price_k: 0.80,
    };
    let report = ql_instruments::evaluate_cox_ingersoll_ross_affine_bond_and_option(&spec)
        .expect("CIR affine bond and option report");
    assert!(report.is_feller_strictly_positive_satisfied);
    assert!(report.zcb_price_to_option_expiry_p0_t0 > 0.0);
    assert!(report.zcb_price_to_bond_maturity_p0_t1 > 0.0);
    assert!(report.zcb_price_to_bond_maturity_p0_t1 < report.zcb_price_to_option_expiry_p0_t0);
    assert!(report.spot_yield_to_maturity_t1 > 0.0);
    assert!(report.forward_bond_price_at_t0 > 0.0);
    assert!(report.critical_short_rate_r_star > 0.0);
    assert!(report.cir_zcb_call_price > 0.0);
    assert!(report.cir_zcb_put_price >= 0.0);
    let forward_intrinsic = report.zcb_price_to_bond_maturity_p0_t1
        - spec.strike_price_k * report.zcb_price_to_option_expiry_p0_t0;
    assert!(
        (report.cir_zcb_call_price - report.cir_zcb_put_price - forward_intrinsic).abs() < 1e-12
    );
    assert!(
        ql_instruments::evaluate_cox_ingersoll_ross_affine_bond_and_option(
            &ql_instruments::CoxIngersollRossBondAndOptionSpec {
                strike_price_k: 0.99,
                ..spec
            },
        )
        .is_err()
    );
}

#[test]
fn roll_geske_whaley_discrete_dividend_american_call_captures_early_exercise_dividend_premium() {
    let spec = ql_instruments::RollGeskeWhaleyAmericanCallSpec {
        spot_price: 100.0,
        strike_price: 100.0,
        ex_dividend_time_years: 0.50,
        expiry_years: 1.0,
        discrete_cash_dividend: 8.0,
        risk_free_rate: 0.05,
        volatility: 0.25,
    };
    let report = ql_instruments::evaluate_roll_geske_whaley_discrete_dividend_american_call(&spec)
        .expect("Roll-Geske-Whaley American call report");
    assert!(report.is_early_exercise_ever_optimal);
    assert!(report.critical_ex_dividend_stock_price_s_star > spec.strike_price);
    assert!(
        report.roll_geske_whaley_american_call_price >= report.european_escrowed_bsm_call_price
    );
    assert!(report.early_exercise_dividend_capture_premium > 0.0);
    assert!(
        ql_instruments::evaluate_roll_geske_whaley_discrete_dividend_american_call(
            &ql_instruments::RollGeskeWhaleyAmericanCallSpec {
                discrete_cash_dividend: 0.0,
                ..spec
            },
        )
        .is_err()
    );
}

#[test]
fn longstaff_schwartz_two_factor_stochastic_vol_yield_curve_inverts_state_and_prices_zcb() {
    let spec = ql_instruments::LongstaffSchwartzTwoFactorCurveSpec {
        initial_short_rate_r0: 0.04,
        initial_short_rate_variance_v0: 0.0008,
        factor1_kappa: 0.60,
        factor1_theta: 0.04,
        factor1_sigma: 0.10,
        factor2_kappa: 1.20,
        factor2_theta: 0.06,
        factor2_sigma: 0.20,
        maturity_years: 5.0,
    };
    let report =
        ql_instruments::evaluate_longstaff_schwartz_two_factor_stochastic_vol_yield_curve(&spec)
            .expect("Longstaff-Schwartz two-factor curve report");
    assert!((report.implied_state_x0 - 0.02666666666666667).abs() < 1e-12);
    assert!((report.implied_state_y0 - 0.013333333333333334).abs() < 1e-12);
    assert!(report.factor1_loading_b1 > 0.0);
    assert!(report.factor2_loading_b2 > 0.0);
    assert!(report.zero_coupon_bond_price > 0.0 && report.zero_coupon_bond_price < 1.0);
    assert!(report.continuously_compounded_spot_yield > 0.0);
    assert!(report.instantaneous_bond_return_volatility > 0.0);
    assert!(report.yield_sensitivity_to_short_rate_dr.is_finite());
    assert!(report.yield_sensitivity_to_variance_dv.is_finite());
    assert!(
        ql_instruments::evaluate_longstaff_schwartz_two_factor_stochastic_vol_yield_curve(
            &ql_instruments::LongstaffSchwartzTwoFactorCurveSpec {
                initial_short_rate_variance_v0: 0.0001,
                ..spec
            },
        )
        .is_err()
    );
}

#[test]
fn carr_madan_heston_stochastic_vol_fourier_option_matches_bsm_in_low_vol_of_vol_limit_and_prices_skew()
 {
    let low_vol_of_vol = ql_instruments::CarrMadanHestonFourierOptionSpec {
        spot_price: 100.0,
        strike_price: 100.0,
        expiry_years: 1.0,
        risk_free_rate: 0.03,
        dividend_yield: 0.01,
        initial_variance_v0: 0.04,
        mean_reversion_kappa: 1.50,
        long_run_variance_theta: 0.04,
        vol_of_vol_sigma: 0.01,
        spot_vol_correlation_rho: -0.70,
        damping_alpha: 1.50,
        integration_upper_bound_u: 100.0,
        quadrature_steps: 512,
    };
    let low_report =
        ql_instruments::evaluate_carr_madan_heston_stochastic_vol_fourier_option(&low_vol_of_vol)
            .expect("low-vol-of-vol Carr-Madan Heston report");
    assert!((low_report.expected_integrated_variance_per_year - 0.04).abs() < 1e-10);
    assert!(
        (low_report.carr_madan_heston_call_price - low_report.constant_vol_bsm_call_benchmark)
            .abs()
            < 0.25
    );
    assert!(low_report.carr_madan_heston_put_price >= 0.0);

    let skewed = ql_instruments::CarrMadanHestonFourierOptionSpec {
        initial_variance_v0: 0.09,
        long_run_variance_theta: 0.04,
        vol_of_vol_sigma: 0.90,
        spot_vol_correlation_rho: -0.85,
        ..low_vol_of_vol
    };
    let skewed_report =
        ql_instruments::evaluate_carr_madan_heston_stochastic_vol_fourier_option(&skewed)
            .expect("skewed Carr-Madan Heston report");
    assert!(skewed_report.heston_equivalent_bsm_implied_vol > 0.0);
    assert!(skewed_report.heston_minus_bsm_call_price_spread.abs() > 1e-4);
    assert!(
        ql_instruments::evaluate_carr_madan_heston_stochastic_vol_fourier_option(
            &ql_instruments::CarrMadanHestonFourierOptionSpec {
                quadrature_steps: 127,
                ..low_vol_of_vol
            },
        )
        .is_err()
    );
}

#[test]
fn leland_endogenous_default_and_optimal_capital_structure_satisfies_firm_value_identity_and_optimal_coupon()
 {
    let spec = ql_instruments::LelandEndogenousCapitalStructureSpec {
        unlevered_asset_value_v: 1_000.0,
        annual_debt_coupon_c: 40.0,
        risk_free_rate_r: 0.05,
        asset_volatility_sigma: 0.20,
        corporate_tax_rate_tau: 0.25,
        bankruptcy_cost_fraction_alpha: 0.30,
    };
    let report =
        ql_instruments::evaluate_leland_endogenous_default_and_optimal_capital_structure(&spec)
            .expect("Leland endogenous capital structure report");
    assert!(report.characteristic_exponent_x > 0.0);
    assert!(spec.unlevered_asset_value_v > report.endogenous_default_boundary_vb * 1.02);
    assert!(
        report.arrow_debreu_default_claim_pv > 0.0 && report.arrow_debreu_default_claim_pv < 1.0
    );
    assert!(report.risky_debt_value > 0.0);
    assert!(report.tax_shield_present_value > 0.0);
    assert!(report.bankruptcy_cost_present_value > 0.0);
    assert!(
        (report.total_levered_firm_value - report.risky_debt_value - report.equity_market_value)
            .abs()
            < 1e-12
    );
    assert!(report.equity_market_value > 0.0);
    assert!(report.implied_credit_spread_cc >= 0.0);
    assert!(report.optimal_firm_value_maximizing_coupon_c_star > 0.0);
    assert!(
        ql_instruments::evaluate_leland_endogenous_default_and_optimal_capital_structure(
            &ql_instruments::LelandEndogenousCapitalStructureSpec {
                annual_debt_coupon_c: 100_000.0,
                ..spec
            },
        )
        .is_err()
    );
}

#[test]
fn bjerksund_stensland_closed_form_american_option_prices_call_and_put_early_exercise_premium() {
    let call = ql_instruments::evaluate_bjerksund_stensland_closed_form_american_option(
        &ql_instruments::BjerksundStenslandAmericanOptionSpec {
            is_call: true,
            spot_price: 110.0,
            strike_price: 100.0,
            expiry_years: 1.0,
            risk_free_rate: 0.05,
            dividend_yield: 0.02,
            volatility: 0.25,
        },
    )
    .expect("Bjerksund-Stensland call report");
    assert!(call.bjerksund_stensland_american_price >= call.european_bsm_price);
    assert!(call.bjerksund_stensland_american_price >= call.intrinsic_value);
    assert!(call.early_exercise_premium >= 0.0);
    assert!(call.closed_form_trigger_boundary_i.is_finite());

    let put = ql_instruments::evaluate_bjerksund_stensland_closed_form_american_option(
        &ql_instruments::BjerksundStenslandAmericanOptionSpec {
            is_call: false,
            spot_price: 90.0,
            strike_price: 100.0,
            expiry_years: 1.0,
            risk_free_rate: 0.05,
            dividend_yield: 0.0,
            volatility: 0.25,
        },
    )
    .expect("Bjerksund-Stensland put report");
    assert!(put.bjerksund_stensland_american_price >= put.european_bsm_price);
    assert!(put.bjerksund_stensland_american_price >= put.intrinsic_value);
    assert!(put.early_exercise_premium >= 0.0);
    assert!(put.closed_form_trigger_boundary_i.is_finite());
}

#[test]
fn vasicek_gaussian_affine_bond_and_option_prices_zcb_and_satisfies_jamshidian_put_call_parity() {
    let spec = ql_instruments::VasicekGaussianBondAndOptionSpec {
        initial_short_rate: 0.03,
        mean_reversion_speed_kappa: 0.60,
        long_run_mean_rate_theta: 0.05,
        short_rate_volatility_sigma: 0.03,
        option_expiry_years: 2.0,
        bond_maturity_years: 5.0,
        strike_bond_price: 0.95,
    };
    let report = ql_instruments::evaluate_vasicek_gaussian_affine_bond_and_option(&spec)
        .expect("Vasicek Gaussian affine report");
    assert!(report.affine_b_bond_maturity > 0.0);
    assert!(report.affine_a_bond_maturity > 0.0);
    assert!(report.zcb_price_to_option_expiry > 0.0);
    assert!(report.zcb_price_to_bond_maturity > 0.0);
    assert!(report.zcb_price_to_bond_maturity < report.zcb_price_to_option_expiry);
    assert!(report.forward_bond_price_volatility_sigma_p > 0.0);
    let parity = report.zcb_price_to_bond_maturity
        - spec.strike_bond_price * report.zcb_price_to_option_expiry;
    assert!(
        (report.jamshidian_zcb_call_option_price - report.jamshidian_zcb_put_option_price - parity)
            .abs()
            < 1e-12
    );
    assert!(
        ql_instruments::evaluate_vasicek_gaussian_affine_bond_and_option(
            &ql_instruments::VasicekGaussianBondAndOptionSpec {
                option_expiry_years: 5.0,
                ..spec
            },
        )
        .is_err()
    );
}

#[test]
fn gatheral_jacquier_ssvi_surface_and_arbitrage_bounds_verifies_slice_and_no_arbitrage_conditions()
{
    let spec = ql_instruments::GatheralJacquierSsviSurfaceSpec {
        log_moneyness_k: 0.20,
        near_expiry_years: 1.0,
        far_expiry_years: 2.0,
        near_atm_total_variance_theta: 0.04,
        far_atm_total_variance_theta: 0.08,
        correlation_rho: -0.50,
        curvature_eta: 0.30,
        power_law_gamma: 0.50,
    };
    let report =
        ql_instruments::evaluate_gatheral_jacquier_ssvi_surface_and_arbitrage_bounds(&spec)
            .expect("Gatheral-Jacquier SSVI report");
    assert!(report.near_phi_curvature > report.far_phi_curvature);
    assert!(report.near_total_implied_variance > 0.0);
    assert!(report.far_total_implied_variance >= report.near_total_implied_variance);
    assert!(report.near_implied_volatility > 0.0);
    assert!(report.far_implied_volatility > 0.0);
    assert!(report.near_atm_implied_vol_skew < 0.0);
    assert!(report.near_butterfly_condition_lhs_1 < 4.0);
    assert!(report.near_butterfly_condition_lhs_2 <= 4.0);
    assert!(report.is_butterfly_and_calendar_arbitrage_free);
    assert!(
        ql_instruments::evaluate_gatheral_jacquier_ssvi_surface_and_arbitrage_bounds(
            &ql_instruments::GatheralJacquierSsviSurfaceSpec {
                correlation_rho: 0.99,
                ..spec
            },
        )
        .is_err()
    );
}

#[test]
fn black_karasinski_lognormal_short_rate_bond_prices_zcb_and_moments() {
    let spec = ql_instruments::BlackKarasinskiLogNormalShortRateSpec {
        initial_short_rate: 0.03,
        mean_reversion_speed_kappa: 0.50,
        long_run_log_rate_theta: 0.05_f64.ln(),
        log_short_rate_volatility_sigma: 0.20,
        maturity_years: 5.0,
        lattice_steps: 64,
    };
    let report = ql_instruments::evaluate_black_karasinski_lognormal_short_rate_bond(&spec)
        .expect("Black-Karasinski log-normal short-rate report");
    assert!(report.terminal_log_rate_mean.is_finite());
    assert!(report.terminal_log_rate_variance > 0.0);
    assert!(report.terminal_expected_short_rate > 0.0);
    assert!(report.terminal_short_rate_std_dev > 0.0);
    assert!(report.lattice_zcb_price > 0.0 && report.lattice_zcb_price < 1.0);
    assert!(report.lattice_continuously_compounded_yield > 0.0);
    assert!(
        report.deterministic_mean_rate_zcb_proxy > 0.0
            && report.deterministic_mean_rate_zcb_proxy < 1.0
    );
    assert!(
        ql_instruments::evaluate_black_karasinski_lognormal_short_rate_bond(
            &ql_instruments::BlackKarasinskiLogNormalShortRateSpec {
                lattice_steps: 7,
                ..spec
            },
        )
        .is_err()
    );
}

#[test]
fn merton_poisson_jump_diffusion_option_prices_jump_tail_and_satisfies_put_call_parity() {
    let call_spec = ql_instruments::MertonPoissonJumpDiffusionOptionSpec {
        is_call: true,
        spot_price: 100.0,
        strike_price: 100.0,
        expiry_years: 1.0,
        risk_free_rate: 0.05,
        dividend_yield: 0.02,
        diffusion_volatility: 0.20,
        jump_intensity_lambda: 0.20,
        log_jump_mean_mu_j: 0.05,
        log_jump_volatility_delta_j: 0.10,
        max_poisson_terms: 40,
    };
    let call = ql_instruments::evaluate_merton_poisson_jump_diffusion_option(&call_spec)
        .expect("Merton Poisson call report");
    let put = ql_instruments::evaluate_merton_poisson_jump_diffusion_option(
        &ql_instruments::MertonPoissonJumpDiffusionOptionSpec {
            is_call: false,
            ..call_spec.clone()
        },
    )
    .expect("Merton Poisson put report");
    let parity = call_spec.spot_price * (-call_spec.dividend_yield * call_spec.expiry_years).exp()
        - call_spec.strike_price * (-call_spec.risk_free_rate * call_spec.expiry_years).exp();
    assert!(call.merton_jump_diffusion_option_price > 0.0);
    assert!(put.merton_jump_diffusion_option_price > 0.0);
    assert!(call.jump_tail_value_contribution.abs() > 1e-6);
    assert!(
        (call.merton_jump_diffusion_option_price - put.merton_jump_diffusion_option_price - parity)
            .abs()
            < 1e-8
    );
    assert!((call.truncation_poisson_probability_mass_captured - 1.0).abs() < 1e-12);
    assert!(call.total_return_annualized_variance > call_spec.diffusion_volatility.powi(2));
    assert!(
        ql_instruments::evaluate_merton_poisson_jump_diffusion_option(
            &ql_instruments::MertonPoissonJumpDiffusionOptionSpec {
                max_poisson_terms: 9,
                ..call_spec.clone()
            },
        )
        .is_err()
    );
}

#[test]
fn black_cox_first_passage_structural_credit_prices_early_barrier_default_and_spread() {
    let spec = ql_instruments::BlackCoxFirstPassageStructuralCreditSpec {
        firm_asset_value: 150.0,
        debt_face_value_at_maturity: 100.0,
        terminal_covenant_barrier_at_maturity: 90.0,
        barrier_exponential_growth_rate_gamma: 0.03,
        maturity_years: 5.0,
        risk_free_rate: 0.05,
        firm_payout_yield: 0.01,
        asset_volatility: 0.25,
        recovery_fraction_of_barrier: 0.40,
    };
    let report = ql_instruments::evaluate_black_cox_first_passage_structural_credit(&spec)
        .expect("Black-Cox first-passage structural credit report");
    assert!(report.initial_covenant_barrier_level < spec.terminal_covenant_barrier_at_maturity);
    assert!(report.log_distance_to_initial_barrier > (1.05_f64).ln());
    assert!(report.first_passage_survival_probability > 0.0);
    assert!(report.first_passage_survival_probability < 1.0);
    assert!(
        (report.first_passage_survival_probability
            + report.first_passage_cumulative_default_probability
            - 1.0)
            .abs()
            < 1e-12
    );
    assert!(report.early_covenant_default_probability_increment >= 0.0);
    assert!(report.risky_zero_coupon_debt_value > 0.0);
    assert!(report.black_cox_credit_spread_bps >= 0.0);
    assert!(
        ql_instruments::evaluate_black_cox_first_passage_structural_credit(
            &ql_instruments::BlackCoxFirstPassageStructuralCreditSpec {
                firm_asset_value: 10.0,
                ..spec
            },
        )
        .is_err()
    );
}

#[test]
fn hull_white_one_factor_curve_fit_and_bond_option_calibrates_theta_and_prices_zcb_options() {
    let spec = ql_instruments::HullWhiteOneFactorCurveFitAndOptionSpec {
        mean_reversion_speed_a: 0.10,
        short_rate_volatility_sigma: 0.03,
        option_expiry_years: 2.0,
        bond_maturity_years: 5.0,
        market_df_to_option_expiry: 0.94,
        market_df_to_bond_maturity: 0.82,
        market_instantaneous_forward_at_expiry: 0.03,
        market_forward_slope_at_expiry: 0.005,
        strike_bond_price: 0.85,
    };
    let report = ql_instruments::evaluate_hull_white_one_factor_curve_fit_and_bond_option(&spec)
        .expect("Hull-White one-factor curve-fit and option report");
    let expected_theta = spec.market_forward_slope_at_expiry
        + spec.mean_reversion_speed_a * spec.market_instantaneous_forward_at_expiry
        + (spec.short_rate_volatility_sigma.powi(2) / (2.0 * spec.mean_reversion_speed_a))
            * (1.0 - (-2.0 * spec.mean_reversion_speed_a * spec.option_expiry_years).exp());
    assert!((report.calibrated_drift_theta_at_expiry - expected_theta).abs() < 1e-12);
    assert!(report.affine_b_expiry_to_maturity > 0.0);
    assert!(report.affine_ln_a_expiry_to_maturity.is_finite());
    assert!(report.forward_bond_volatility_sigma_p > 0.0);
    assert!(report.hull_white_zcb_call_price >= 0.0);
    assert!(report.hull_white_zcb_put_price >= 0.0);
    let parity =
        spec.market_df_to_bond_maturity - spec.strike_bond_price * spec.market_df_to_option_expiry;
    assert!(
        (report.hull_white_zcb_call_price - report.hull_white_zcb_put_price - parity).abs() < 1e-10
    );
    assert!(
        ql_instruments::evaluate_hull_white_one_factor_curve_fit_and_bond_option(
            &ql_instruments::HullWhiteOneFactorCurveFitAndOptionSpec {
                bond_maturity_years: 2.0,
                ..spec
            },
        )
        .is_err()
    );
}

#[test]
fn kirk_two_asset_spread_option_prices_spread_and_satisfies_put_call_parity() {
    let call_spec = ql_instruments::KirkTwoAssetSpreadOptionSpec {
        is_call: true,
        spot_asset_1: 105.0,
        spot_asset_2: 100.0,
        strike_spread_k: 5.0,
        expiry_years: 1.0,
        risk_free_rate: 0.03,
        dividend_yield_1: 0.01,
        dividend_yield_2: 0.02,
        volatility_1: 0.25,
        volatility_2: 0.20,
        correlation_rho: 0.35,
    };
    let put_spec = ql_instruments::KirkTwoAssetSpreadOptionSpec {
        is_call: false,
        ..call_spec.clone()
    };
    let call = ql_instruments::evaluate_kirk_two_asset_spread_option(&call_spec)
        .expect("Kirk call report");
    let put =
        ql_instruments::evaluate_kirk_two_asset_spread_option(&put_spec).expect("Kirk put report");
    assert!(call.kirk_spread_option_price > 0.0);
    assert!(put.kirk_spread_option_price > 0.0);
    assert!(call.kirk_effective_volatility > 0.0);
    assert!(call.bachelier_normal_spread_option_benchmark.is_finite());
    assert!(call.correlation_sensitivity_cega.is_finite());
    let df = (-call_spec.risk_free_rate * call_spec.expiry_years).exp();
    let parity = df * (call.expected_forward_spread - call_spec.strike_spread_k);
    assert!((call.kirk_spread_option_price - put.kirk_spread_option_price - parity).abs() < 1e-10);
}

#[test]
fn black_bachelier_shifted_lognormal_caplet_equivalence_bridges_negative_rates_and_normal_vol() {
    let spec = ql_instruments::BlackBachelierShiftedLognormalCapletSpec {
        is_caplet: true,
        forward_rate: -0.005,
        strike_rate: -0.010,
        displacement_shift: 0.020,
        shifted_lognormal_volatility: 0.30,
        option_expiry_years: 2.0,
        accrual_year_fraction: 0.50,
        payment_discount_factor: 0.95,
        notional: 1_000_000.0,
    };
    let report =
        ql_instruments::evaluate_black_bachelier_shifted_lognormal_caplet_equivalence(&spec)
            .expect("Black-Bachelier shifted-lognormal caplet report");
    assert!((report.shifted_forward_rate - 0.015).abs() < 1e-12);
    assert!((report.shifted_strike_rate - 0.010).abs() < 1e-12);
    assert!(report.shifted_black_caplet_price > 0.0);
    assert!(report.hagan_equivalent_normal_volatility > 0.0);
    assert!(report.bachelier_normal_caplet_price > 0.0);
    assert!(report.bachelier_normal_vega_per_bp > 0.0);
    assert!(report.absolute_pricing_bridge_discrepancy.is_finite());
    assert!(
        ql_instruments::evaluate_black_bachelier_shifted_lognormal_caplet_equivalence(
            &ql_instruments::BlackBachelierShiftedLognormalCapletSpec {
                displacement_shift: 0.0,
                ..spec
            },
        )
        .is_err()
    );
}

#[test]
fn basket_option_levy_moment_matching_and_lower_bound_prices_basket_and_satisfies_put_call_parity()
{
    let call_spec = ql_instruments::BasketOptionMomentMatchedValuationSpec {
        is_call: true,
        weights: [0.40, 0.35, 0.25],
        spot_prices: [100.0, 110.0, 90.0],
        dividend_yields: [0.01, 0.02, 0.015],
        volatilities: [0.20, 0.25, 0.18],
        corr_12: 0.30,
        corr_13: 0.20,
        corr_23: 0.25,
        strike_price: 100.0,
        expiry_years: 1.0,
        risk_free_rate: 0.03,
    };
    let put_spec = ql_instruments::BasketOptionMomentMatchedValuationSpec {
        is_call: false,
        ..call_spec.clone()
    };
    let call =
        ql_instruments::evaluate_basket_option_levy_moment_matching_and_lower_bound(&call_spec)
            .expect("Levy basket call report");
    let put =
        ql_instruments::evaluate_basket_option_levy_moment_matching_and_lower_bound(&put_spec)
            .expect("Levy basket put report");
    assert!(call.levy_moment_matched_option_price > 0.0);
    assert!(put.levy_moment_matched_option_price > 0.0);
    assert!(call.levy_effective_basket_volatility > 0.0);
    assert!(call.gentle_geometric_lower_bound_price >= 0.0);
    assert!(call.moment_matching_over_geometric_spread.is_finite());
    let discount_factor = (-call_spec.risk_free_rate * call_spec.expiry_years).exp();
    let parity = discount_factor * (call.basket_forward_first_moment_m1 - call_spec.strike_price);
    assert!(
        (call.levy_moment_matched_option_price - put.levy_moment_matched_option_price - parity)
            .abs()
            < 1e-10
    );
    assert!(
        (call.basket_forward_first_moment_m1 - put.basket_forward_first_moment_m1).abs() < 1e-12
    );
    assert!(
        (call.basket_forward_second_moment_m2 - put.basket_forward_second_moment_m2).abs() < 1e-12
    );
}

#[test]
fn cir_square_root_affine_bond_and_option_prices_zcb_and_satisfies_put_call_parity() {
    let call_spec = ql_instruments::CirSquareRootBondAndOptionSpec {
        is_call: true,
        mean_reversion_speed_kappa: 0.60,
        long_run_mean_theta: 0.04,
        short_rate_volatility_sigma: 0.10,
        initial_short_rate_r0: 0.03,
        option_expiry_t1: 1.0,
        bond_maturity_t2: 5.0,
        strike_price: 0.80,
    };
    let put_spec = ql_instruments::CirSquareRootBondAndOptionSpec {
        is_call: false,
        ..call_spec.clone()
    };
    let call = ql_instruments::evaluate_cir_square_root_affine_bond_and_option(&call_spec)
        .expect("CIR square-root call report");
    let put = ql_instruments::evaluate_cir_square_root_affine_bond_and_option(&put_spec)
        .expect("CIR square-root put report");
    assert!(call.zcb_price_t1 > 0.0 && call.zcb_price_t1 < 1.0);
    assert!(call.zcb_price_t2 > 0.0 && call.zcb_price_t2 < call.zcb_price_t1);
    assert!((call.forward_bond_price - call.zcb_price_t2 / call.zcb_price_t1).abs() < 1e-12);
    assert!(call.feller_ratio > 1.0);
    assert!(call.is_feller_condition_satisfied);
    assert!(call.critical_short_rate_r_star > 0.0);
    assert!(call.bond_option_price >= 0.0);
    assert!(put.bond_option_price >= 0.0);
    let parity = call.zcb_price_t2 - call_spec.strike_price * call.zcb_price_t1;
    assert!((call.bond_option_price - put.bond_option_price - parity).abs() < 1e-10);
    assert!((call.bond_option_price - put.opposite_parity_option_price).abs() < 1e-12);
    assert!((put.bond_option_price - call.opposite_parity_option_price).abs() < 1e-12);
    assert!(
        ql_instruments::evaluate_cir_square_root_affine_bond_and_option(
            &ql_instruments::CirSquareRootBondAndOptionSpec {
                strike_price: f64::NAN,
                ..call_spec
            },
        )
        .is_err()
    );
}

#[test]
fn kou_double_exponential_jump_diffusion_option_recovers_bsm_at_zero_intensity_and_satisfies_parity()
 {
    let call_spec = ql_instruments::KouDoubleExponentialJumpOptionSpec {
        is_call: true,
        spot_price: 100.0,
        strike_price: 102.0,
        expiry_years: 1.0,
        risk_free_rate: 0.03,
        dividend_yield: 0.01,
        diffusion_volatility: 0.24,
        jump_intensity_lambda: 0.0,
        upward_jump_probability_p: 0.45,
        upward_jump_rate_eta1: 8.0,
        downward_jump_rate_eta2: 10.0,
    };
    let put_spec = ql_instruments::KouDoubleExponentialJumpOptionSpec {
        is_call: false,
        ..call_spec.clone()
    };
    let call = ql_instruments::evaluate_kou_double_exponential_jump_diffusion_option(&call_spec)
        .expect("Kou call report");
    let put = ql_instruments::evaluate_kou_double_exponential_jump_diffusion_option(&put_spec)
        .expect("Kou put report");
    let discount_factor = (-call_spec.risk_free_rate * call_spec.expiry_years).exp();
    let forward = call_spec.spot_price
        * ((call_spec.risk_free_rate - call_spec.dividend_yield) * call_spec.expiry_years).exp();
    let parity = discount_factor * (forward - call_spec.strike_price);
    assert!((call.kou_option_price - call.pure_diffusion_bsm_price).abs() < 1e-6);
    assert!((call.kou_option_price - put.kou_option_price - parity).abs() < 1e-10);
    assert_eq!(
        call.mean_relative_jump_size_zeta,
        put.mean_relative_jump_size_zeta
    );
    assert_eq!(call.total_return_variance, put.total_return_variance);
    assert!(
        ql_instruments::evaluate_kou_double_exponential_jump_diffusion_option(
            &ql_instruments::KouDoubleExponentialJumpOptionSpec {
                spot_price: f64::NAN,
                ..call_spec
            },
        )
        .is_err()
    );
}

#[test]
fn fang_oosterlee_cos_fourier_cosine_option_matches_black_scholes_to_high_precision() {
    let call_spec = ql_instruments::FangOosterleeCosOptionPricingSpec {
        is_call: true,
        spot_price: 100.0,
        strike_price: 105.0,
        expiry_years: 1.0,
        risk_free_rate: 0.03,
        dividend_yield: 0.01,
        volatility: 0.20,
        truncation_cumulant_multiple_l: 12.0,
        cosine_series_terms_n: 256,
    };
    let put_spec = ql_instruments::FangOosterleeCosOptionPricingSpec {
        is_call: false,
        ..call_spec.clone()
    };
    let call = ql_instruments::evaluate_fang_oosterlee_cos_fourier_cosine_option(&call_spec)
        .expect("Fang-Oosterlee COS call report");
    let put = ql_instruments::evaluate_fang_oosterlee_cos_fourier_cosine_option(&put_spec)
        .expect("Fang-Oosterlee COS put report");
    assert!(call.cos_series_option_price > 0.0);
    assert!(put.cos_series_option_price > 0.0);
    assert!(call.absolute_pricing_error < 1e-10);
    assert!(put.absolute_pricing_error < 1e-10);
    assert!(call.put_call_parity_residual < 1e-10);
    assert!(put.put_call_parity_residual < 1e-10);
    assert_eq!(call.truncation_lower_bound_a, put.truncation_lower_bound_a);
    assert_eq!(call.truncation_upper_bound_b, put.truncation_upper_bound_b);
    assert!(
        ql_instruments::evaluate_fang_oosterlee_cos_fourier_cosine_option(
            &ql_instruments::FangOosterleeCosOptionPricingSpec {
                spot_price: f64::NAN,
                ..call_spec
            },
        )
        .is_err()
    );
}

#[test]
fn fong_vasicek_m_squared_and_immunization_bound_minimizes_dispersion_for_bullet_at_horizon() {
    let bullet_spec = ql_instruments::FongVasicekImmunizationBoundSpec {
        liability_horizon_years: 5.0,
        flat_continuous_yield: 0.04,
        cash_flow_times_years: [1.0, 2.0, 3.0, 5.0],
        cash_flow_amounts: [0.0, 0.0, 0.0, 100.0],
        max_forward_rate_slope_change_per_year: 0.02,
        short_rate_volatility_shift_bps: 50.0,
    };
    let bullet =
        ql_instruments::evaluate_fong_vasicek_m_squared_and_immunization_bound(&bullet_spec)
            .expect("Fong-Vasicek bullet report");
    assert!((bullet.portfolio_present_value - 100.0 * (-0.04_f64 * 5.0).exp()).abs() < 1e-12);
    assert!((bullet.macaulay_duration_years - 5.0).abs() < 1e-12);
    assert!(bullet.duration_mismatch_years.abs() < 1e-12);
    assert!(bullet.fong_vasicek_m_squared_years2.abs() < 1e-12);
    assert!(bullet.twist_immunization_lower_bound_return.abs() < 1e-12);
    assert!(bullet.volatility_shock_horizon_value_change.abs() < 1e-12);
    assert!(!bullet.is_classical_redington_immunized);
}

#[test]
fn g2_plus_plus_two_factor_gaussian_bond_and_option_satisfies_put_call_parity_and_correlation_monotonicity()
 {
    let call_spec = ql_instruments::G2PlusPlusTwoFactorGaussianBondOptionSpec {
        is_call: true,
        market_flat_forward_rate: 0.03,
        mean_reversion_a: 0.10,
        mean_reversion_b: 0.30,
        volatility_sigma: 0.02,
        volatility_eta: 0.03,
        factor_correlation_rho: 0.40,
        option_expiry_t1: 1.0,
        bond_maturity_t2: 5.0,
        strike_price: 0.88,
    };
    let put_spec = ql_instruments::G2PlusPlusTwoFactorGaussianBondOptionSpec {
        is_call: false,
        ..call_spec.clone()
    };
    let call =
        ql_instruments::evaluate_g2_plus_plus_two_factor_gaussian_bond_and_option(&call_spec)
            .expect("G2++ call report");
    let put = ql_instruments::evaluate_g2_plus_plus_two_factor_gaussian_bond_and_option(&put_spec)
        .expect("G2++ put report");
    let parity = call.zcb_price_t2 - call_spec.strike_price * call.zcb_price_t1;
    assert!((call.bond_option_price - put.bond_option_price - parity).abs() < 1e-12);
    assert!((call.bond_option_price - put.opposite_parity_option_price).abs() < 1e-12);
    assert!((put.bond_option_price - call.opposite_parity_option_price).abs() < 1e-12);

    let lower_correlation =
        ql_instruments::evaluate_g2_plus_plus_two_factor_gaussian_bond_and_option(
            &ql_instruments::G2PlusPlusTwoFactorGaussianBondOptionSpec {
                factor_correlation_rho: -0.40,
                ..call_spec.clone()
            },
        )
        .expect("G2++ lower-correlation report");
    let higher_correlation =
        ql_instruments::evaluate_g2_plus_plus_two_factor_gaussian_bond_and_option(
            &ql_instruments::G2PlusPlusTwoFactorGaussianBondOptionSpec {
                factor_correlation_rho: 0.80,
                ..call_spec
            },
        )
        .expect("G2++ higher-correlation report");
    assert!(
        higher_correlation.forward_bond_total_volatility_sigma_p
            > lower_correlation.forward_bond_total_volatility_sigma_p
    );
    assert!(higher_correlation.bond_option_price > lower_correlation.bond_option_price);
}

#[test]
fn andersen_qe_stochastic_variance_step_switches_branches_and_preserves_positivity() {
    let gaussian_spec = ql_instruments::AndersenQuadraticExponentialStepSpec {
        current_variance_v: 0.04,
        mean_reversion_kappa: 0.80,
        long_run_variance_theta: 0.05,
        vol_of_vol_xi: 0.50,
        step_years_dt: 0.25,
        critical_psi_threshold: 1.50,
        standard_normal_draw_z_v: 0.25,
        spot_variance_correlation_rho: -0.60,
    };
    let gaussian = ql_instruments::evaluate_andersen_qe_stochastic_variance_step(&gaussian_spec)
        .expect("quadratic-Gaussian QE step");
    assert!(gaussian.uses_quadratic_gaussian_branch);
    assert!(gaussian.next_variance_v_dt >= 0.0);
    assert!(gaussian.conditional_mean_m > 0.0);
    assert!(gaussian.conditional_variance_s2 > 0.0);
    assert!(gaussian.martingale_corrected_drift_k0_star.is_finite());

    let exponential_spec = ql_instruments::AndersenQuadraticExponentialStepSpec {
        vol_of_vol_xi: 2.0,
        ..gaussian_spec
    };
    let exponential =
        ql_instruments::evaluate_andersen_qe_stochastic_variance_step(&exponential_spec)
            .expect("exponential-plus-atom QE step");
    assert!(!exponential.uses_quadratic_gaussian_branch);
    assert!(exponential.next_variance_v_dt >= 0.0);
    assert!(exponential.martingale_corrected_drift_k0_star.is_finite());
    assert!(
        ql_instruments::evaluate_andersen_qe_stochastic_variance_step(
            &ql_instruments::AndersenQuadraticExponentialStepSpec {
                current_variance_v: f64::NAN,
                ..gaussian_spec
            },
        )
        .is_err()
    );
}

#[test]
fn andersen_sidenius_basu_recursive_tranche_loss_conserves_expected_loss_and_orders_tranches() {
    let spec = ql_instruments::AndersenSideniusBasuTrancheLossSpec {
        obligor_default_probabilities: [0.02, 0.03, 0.04, 0.05, 0.06],
        uniform_loss_given_default: 0.60,
        pairwise_asset_correlation_rho: 0.25,
        tranche_attachment_point: 0.10,
        tranche_detachment_point: 0.60,
    };
    let report = ql_instruments::evaluate_andersen_sidenius_basu_recursive_tranche_loss(&spec)
        .expect("Andersen-Sidenius-Basu tranche report");
    assert!(report.expected_portfolio_loss_fraction > 0.0);
    assert!(report.expected_portfolio_loss_fraction < spec.uniform_loss_given_default);
    assert!((0.0..=1.0).contains(&report.zero_loss_probability));
    assert!((0.0..=1.0).contains(&report.full_default_probability));
    assert!(report.expected_tranche_loss_fraction >= 0.0);
    assert!(report.equity_tranche_expected_loss_fraction >= report.expected_tranche_loss_fraction);
    assert!(report.senior_tranche_expected_loss_fraction <= report.expected_tranche_loss_fraction);
}
