mod common;

use ccb::*;

fn d(month: u8, day: u8) -> Date {
    Date::from_ymd(2024, month, day).unwrap()
}

fn spec(maturity: Date) -> ConvertibleBondSpec {
    common::base_cb_spec(
        "relative-value",
        Date::from_ymd(2023, 12, 29).unwrap(),
        d(1, 2),
        maturity,
        maturity,
        10.0,
        100.0,
    )
}

fn resolve(spec: ConvertibleBondSpec, valuation: Date) -> ResolvedConvertibleBond {
    common::resolve_with_calendar(
        spec,
        &ChinaExchangeCalendar::sse_2012_2026().unwrap(),
        valuation,
    )
}

fn market(valuation: Date, spot: f64, volatility: f64) -> ConvertibleMarketSnapshot {
    common::flat_market(valuation, vec![0.5, 2.0], 0.0, None, spot, volatility, None)
}

fn mandatory() -> MandatoryConvertibleSpec {
    MandatoryConvertibleSpec {
        maturity_years: 1.,
        spot: 1e20,
        volatility: 0.2,
        risk_free_rate: 0.,
        dividend_yield: 0.,
        credit_spread: 0.,
        coupon_schedule: vec![(0.5, 2.)],
        payoff: MandatoryConvertiblePayoffKind::Percs {
            conversion_ratio: 1.,
            cap_price: 100.,
        },
    }
}
fn firm() -> BrennanSchwartzFirmCbSpec {
    BrennanSchwartzFirmCbSpec {
        firm_value: 100.,
        asset_volatility: 0.2,
        asset_payout_yield: 0.,
        risk_free_rate: 0.0,
        maturity_years: 1.,
        initial_shares_outstanding: 100.,
        cb_bonds_outstanding: 1.,
        cb_par_per_bond: 100.,
        cb_annual_coupon_per_bond: 0.,
        conversion_ratio_per_bond: 1.,
        call_price_per_bond: None,
        senior_debt_total_face: 0.,
        bankruptcy_cost_fraction: 0.1,
        steps: 8,
    }
}
fn lyon() -> AccretingLyonSpec {
    AccretingLyonSpec {
        spot: 100.,
        conversion_ratio: 1.,
        issue_price: 90.,
        accreting_yield: 0.04,
        maturity_years: 2.,
        call_protection_years: 1.,
        call_premium_over_accreted_pct: 0.0,
        put_dates_years: [0.; 3],
        risk_free_rate: 0.03,
        credit_spread: 0.10,
        dividend_yield: 0.,
        volatility: 0.4,
        steps: 8,
    }
}

#[test]
fn capped_equity_and_coupon_survive_cancellation_in_mandatory_payoffs() {
    for sigma in [0., 0.2] {
        let mut m = mandatory();
        m.volatility = sigma;
        let capped = price_mandatory_convertible_decs_percs(&m).unwrap();
        assert_eq!(capped.total_price, 102.);
        assert_eq!(capped.delta, 0.);
        m.payoff = MandatoryConvertiblePayoffKind::Decs {
            par_amount: 100.,
            lower_conversion_price: 1e-10,
            upper_conversion_price: 1e15,
        };
        let shared = price_mandatory_convertible_decs_percs(&m).unwrap();
        assert!((shared.total_price - 10_000_002.).abs() < 1e-7);
        assert!((shared.delta / 1e-13 - 1.).abs() < 1e-12);
    }
    let mut m = mandatory();
    m.spot = 100.;
    m.coupon_schedule.clear();
    m.volatility = 30.;
    let high = price_mandatory_convertible_decs_percs(&m).unwrap();
    // E[min(S_T,K)] = 2 S N(-sigma sqrt(T)/2) at the forward strike.
    let tail = ql_ad::Real::norm_cdf(-15.0_f64);
    assert!((high.total_price / (200. * tail) - 1.).abs() < 1e-12);
    assert!((high.delta / tail - 1.).abs() < 1e-12);
    m.volatility = 0.;
    let tie = price_mandatory_convertible_decs_percs(&m).unwrap();
    assert_eq!((tie.total_price, tie.delta, tie.gamma), (100., 1., 0.));
    assert!((tie.vega + 100. / std::f64::consts::TAU.sqrt()).abs() < 1e-12);
}

#[test]
fn structural_median_survives_binomial_tail_underflow() {
    let mut s = firm();
    s.steps = 1999;
    let h = s.asset_volatility / (s.steps as f64).sqrt();
    // exp(r dt) = cosh(h) sets p=1/2. With odd n no mass is tied.
    s.risk_free_rate = (2. * (0.5 * h).sinh().powi(2)).ln_1p() * s.steps as f64;
    let r = price_brennan_schwartz_firm_value_cb(&s).unwrap();
    assert!((r.risk_neutral_bankruptcy_probability - 0.5).abs() < 2e-12);
}

#[test]
fn firm_claims_respect_resources_and_compare_identical_call_rights() {
    let high = BrennanSchwartzFirmCbSpec {
        cb_annual_coupon_per_bond: 100.,
        bankruptcy_cost_fraction: 0.,
        ..firm()
    };
    let (cb, senior, _) = eval_bs_firm_tree(high.firm_value, &high, true);
    assert!(cb + senior <= high.firm_value);
    assert!(price_brennan_schwartz_firm_value_cb(&high).is_err());
    let called = BrennanSchwartzFirmCbSpec {
        call_price_per_bond: Some(40.),
        ..firm()
    };
    let r = price_brennan_schwartz_firm_value_cb(&called).unwrap();
    assert_eq!(r.per_bond_cb_price, 40.);
    assert_eq!(r.straight_risky_cb_floor_per_bond, 40.);
    assert_eq!(r.conversion_option_value_per_bond, 0.);
    // The low-level false flag still suppresses both optional features.
    let (debt, _, _) = eval_bs_firm_tree(called.firm_value, &called, false);
    assert!(debt > r.per_bond_cb_price);
}

#[test]
fn structural_delta_follows_the_implied_share_price() {
    let s = BrennanSchwartzFirmCbSpec {
        initial_shares_outstanding: 1e15,
        bankruptcy_cost_fraction: 0.25,
        firm_value: 102.,
        ..firm()
    };
    let price = |x| {
        price_brennan_schwartz_firm_value_cb(&BrennanSchwartzFirmCbSpec { firm_value: x, ..s })
            .unwrap()
    };
    let r = price(s.firm_value);
    let hi = price(s.firm_value + 0.001);
    let lo = price(s.firm_value - 0.001);
    let fd = (hi.per_bond_cb_price - lo.per_bond_cb_price)
        / (hi.implied_stock_price_per_share - lo.implied_stock_price_per_share);
    assert!((r.implied_stock_delta_per_bond / fd - 1.).abs() < 1e-8);
}

#[test]
fn public_trees_handle_unrepresentable_dimensions_and_inadmissible_carry() {
    let f = BrennanSchwartzFirmCbSpec {
        steps: usize::MAX,
        ..firm()
    };
    let l = AccretingLyonSpec {
        steps: usize::MAX,
        ..lyon()
    };
    let (cb, debt, p) = eval_bs_firm_tree(100., &f, true);
    assert!(cb.is_nan() && debt.is_nan() && p.is_nan());
    assert!(eval_lyon_tree(100., 0.04, &l, true, true).is_nan());
    assert!(
        price_accreting_lyon_convertible(&AccretingLyonSpec {
            volatility: 0.0001,
            ..lyon()
        })
        .is_err()
    );
    assert!(
        price_brennan_schwartz_firm_value_cb(&BrennanSchwartzFirmCbSpec {
            asset_volatility: 0.0001,
            risk_free_rate: 0.02,
            ..firm()
        })
        .is_err()
    );
}
// Enumerate ordered histories. A cash call extinguishes all equity exposure.
fn lyon_path(s: &AccretingLyonSpec, level: usize, spot: f64) -> (f64, f64) {
    let dt = s.maturity_years / s.steps as f64;
    let t = dt * level as f64;
    let conversion = s.conversion_ratio * spot;
    let principal = s.issue_price * (s.accreting_yield * t).exp();
    if level == s.steps {
        return if conversion >= principal {
            (0., conversion)
        } else {
            (principal, 0.)
        };
    }
    let up = (s.volatility * dt.sqrt()).exp();
    let p = (((s.risk_free_rate - s.dividend_yield) * dt).exp() - 1. / up) / (up - 1. / up);
    let (cu, eu) = lyon_path(s, level + 1, spot * up);
    let (cd, ed) = lyon_path(s, level + 1, spot / up);
    let cash = (p * cu + (1. - p) * cd) * (-(s.risk_free_rate + s.credit_spread) * dt).exp();
    let eq = (p * eu + (1. - p) * ed) * (-s.risk_free_rate * dt).exp();
    let call = principal * (1. + s.call_premium_over_accreted_pct);
    if t >= s.call_protection_years && cash + eq > call && call > conversion {
        return (call, 0.);
    }
    if conversion >= cash + eq || (t >= s.call_protection_years && conversion >= call) {
        return (0., conversion);
    }
    (cash, eq)
}

#[test]
fn lyon_cash_call_has_no_post_exercise_equity_residual() {
    for spot in [55., 65., 75., 85., 95., 105.] {
        let s = AccretingLyonSpec { spot, ..lyon() };
        let r = price_accreting_lyon_convertible(&s).unwrap();
        let (cash, equity) = lyon_path(&s, 0, spot);
        assert!(
            (r.total_lyon_price - (cash + equity)).abs() < 1e-10,
            "spot={spot}, price={}, reference={}",
            r.total_lyon_price,
            cash + equity
        );
        assert!(
            (r.straight_accreting_bond_floor
                - s.issue_price
                    * ((s.accreting_yield - s.risk_free_rate - s.credit_spread)
                        * s.maturity_years)
                        .exp())
            .abs()
                < 1e-11
        );
    }
}

#[test]
fn garch_geometric_forecast_matches_explicit_daily_recursion_at_both_limits() {
    for (omega, alpha, beta, r) in [
        (1e-16, 1e-13, 0., 1e3),
        (1., 1. - f64::EPSILON, 0., 0.),
        (1., 1. - f64::EPSILON, 0., 1.),
        (1e-5, 0.12, 0.85, 0.05),
    ] {
        let g = Garch11VolForecastSpec {
            omega,
            alpha,
            beta,
            trading_days_per_year: 252.,
        };
        let h0 = omega / (1. - (alpha + beta));
        for n in [1, 2, 7, 252] {
            let out = forecast_garch11_annualized_vol(&g, &[r], n).unwrap();
            let mut h = omega + alpha * r * r + beta * h0;
            let mut sum = 0.;
            for _ in 0..n {
                sum += h;
                h = omega + (alpha + beta) * h;
            }
            let expected = (252. * sum / n as f64).sqrt();
            assert!(
                (out.horizon_annualized_vol / expected - 1.).abs() < 1e-12,
                "a={alpha:e} n={n}, expected {expected} got {}",
                out.horizon_annualized_vol
            );
        }
    }
}

#[test]
fn deviations_keep_their_z_score_at_small_and_large_scales() {
    for scale in [f64::EPSILON, 1e-12, 1e155] {
        let r = evaluate_cb_mispricing_deviation_series(&[1., 1., 1. + 2. * scale], &[1.; 3], 1.)
            .unwrap();
        assert!((r.z_score - 2. / 3.0_f64.sqrt()).abs() < 1e-12);
        assert_eq!(r.signal, CbMispricingSignal::UndervaluedBuy);
    }
    let flat = evaluate_cb_mispricing_deviation_series(&[101.; 3], &[100.; 3], 1.).unwrap();
    assert_eq!((flat.z_score, flat.half_life_days), (0., None));
}
fn observed_panel() -> Vec<CbPanelObservation> {
    (0..12)
        .map(|i| CbPanelObservation {
            bond_id: format!("bond{}", i % 3),
            date_index: i / 3,
            market_clean_price: 100.,
            lagged_market_clean_price: 100.,
            model_clean_price: 100.,
            lagged_model_clean_price: 100.,
            underlying_equity_return: 0.,
            conversion_value_parity: 100.,
            bond_floor: 100.,
            credit_spread_bps: 0.,
            equity_volatility: 0.1,
            has_clause_event: false,
        })
        .collect()
}

#[test]
fn panel_training_keeps_complete_cross_sections_and_moore_penrose_weights() {
    let mut observations = observed_panel();
    let evaluate =
        |o: &[CbPanelObservation]| evaluate_cb_panel_relative_value_baseline(o, 0.6, 0.0);
    let r = evaluate(&observations).unwrap();
    assert_eq!((r.train_count, r.test_count), (6, 6));
    // The rank-one repeated row is [1,100,0,0,0,0]. Minimum norm b=100 x/(x.x).
    assert!((r.factor_weights[0] - 100. / 10001.).abs() < 1e-12);
    assert!((r.factor_weights[1] - 10000. / 10001.).abs() < 1e-12);
    assert_eq!(r.ranked_signals.len(), 3);
    observations.reverse();
    assert_eq!(r, evaluate(&observations).unwrap());
    observations[0] = observations[1].clone();
    assert!(matches!(
        evaluate(&observations),
        Err(CbError::InvalidRequest(_))
    ));
    for (i, row) in observations.iter_mut().enumerate() {
        row.date_index = 0;
        row.bond_id = i.to_string();
    }
    assert!(evaluate(&observations).is_err());
}

#[test]
fn panel_test_prices_cannot_create_nonfinite_successful_reports() {
    let mut o = observed_panel();
    o[11].market_clean_price = 1e200;
    let r = evaluate_cb_panel_relative_value_baseline(&o, 0.6, 0.01).unwrap();
    let expected = 1e200 / 6.0_f64.sqrt();
    assert!((r.panel_factor_model_rmse / expected - 1.).abs() < 1e-12);
    assert_eq!(r.out_of_sample_r_squared_vs_persistence, 0.);
    assert!(r.information_ratio.is_finite());
    assert!(
        (r.ranked_signals.last().unwrap().residual_z_score - 2. / 3.0_f64.sqrt()).abs() < 1e-12
    );
}

#[test]
fn quoted_premiums_and_option_residuals_keep_the_engine_floor() {
    let today = d(1, 3);
    let mut s = spec(d(12, 31));
    s.face_per_unit = 200.;
    s.conversion.initial_ratio = 20.;
    let c = resolve(s, today);
    let m = market(today, 10., 0.2);
    let model = try_price_cb(
        &c,
        &m,
        &CbPricingRequest {
            model: CbModel::TfLattice(TfLatticeConfig {
                steps_per_year: 20,
                max_steps: 64,
                include_convergence: false,
                ..Default::default()
            }),
            ..Default::default()
        },
    )
    .unwrap();
    let ctx = CbAnalyticsContext {
        contract: &c,
        market: &m,
        valuation_report: Some(&model),
        market_dirty_price_per_100: Some(120.),
    };
    for dirty in [120., 135.] {
        let local = CbAnalyticsContext {
            market_dirty_price_per_100: Some(dirty),
            ..ctx
        };
        let b = evaluate_cb_unified_contract_analytics_bridge(&local).unwrap();
        assert_eq!(b.effective_dirty_price_per_100, dirty);
        assert_eq!(b.conversion_premium_rate, (dirty - 100.) / 100.);
        assert!((b.engine_bond_floor_per_100 - model.bond_floor * 0.5).abs() < 1e-12);
        assert_eq!(
            b.engine_equity_option_value_per_100,
            dirty - b.engine_bond_floor_per_100
        );
        let comparison = CbWarrantBondVsIntegratedCbComparisonSpec::try_from_context(
            &local, 100., 100., 20., 0.3, 0.5, 0.5, 0.,
        )
        .unwrap();
        assert_eq!(
            comparison.integrated_cb_embedded_option_per_100,
            dirty - b.engine_bond_floor_per_100
        );
    }
}

#[test]
fn direct_context_validation_respects_quote_precedence_and_fallback_discount_inputs() {
    let today = d(1, 3);
    let c = resolve(spec(d(12, 31)), today);
    let m = market(today, 10., 0.2);
    let ctx = CbAnalyticsContext {
        contract: &c,
        market: &m,
        valuation_report: None,
        market_dirty_price_per_100: Some(120.),
    };
    let mut malformed = m.clone();
    malformed.discount_curve.discounts.clear();
    let mut model = try_price_cb(&c, &m, &CbPricingRequest::default()).unwrap();
    model.model_price = f64::NAN;
    let quoted = CbAnalyticsContext {
        valuation_report: Some(&model),
        ..ctx
    };
    assert_eq!(
        evaluate_cb_unified_contract_analytics_bridge(&quoted)
            .unwrap()
            .effective_dirty_price_per_100,
        120.
    );
    let unquoted = CbAnalyticsContext {
        market_dirty_price_per_100: None,
        ..quoted
    };
    assert!(unquoted.validate().is_err());
    assert!(evaluate_cb_unified_contract_analytics_bridge(&unquoted).is_err());
    assert!(
        evaluate_cb_unified_contract_analytics_bridge(&CbAnalyticsContext {
            market: &malformed,
            ..ctx
        })
        .is_err()
    );
    let mut expired = c.clone();
    expired.valuation_date = d(12, 31).add_days(1);
    assert!(
        evaluate_cb_unified_contract_analytics_bridge(&CbAnalyticsContext {
            contract: &expired,
            ..ctx
        })
        .is_err()
    );
}

#[test]
fn notice_cash_uses_the_exercise_principal_and_accrual_in_boundary_reports() {
    let today = d(1, 3);
    let mut s = spec(d(12, 31));
    s.coupons.push(CouponPeriod {
        start_date: s.issue_date,
        end_date: s.maturity_date,
        payment_date: s.maturity_date,
        kind: CouponKind::Fixed { rate: 0.365 },
        day_count: DayCountConvention::Act365Fixed,
        ex_coupon_days: 0,
        fixing_date: None,
    });
    s.corporate_actions
        .push(CorporateAction::PartialRedemption {
            effective_date: d(1, 4),
            fraction: 0.25,
            source_id: "instalment".into(),
        });
    s.issuer_calls.push(IssuerCallWindow {
        notice_days: 2,
        ..common::issuer_call(today, today, 110., true, None)
    });
    s.holder_puts.push(HolderPutWindow {
        notice_days: 2,
        ..common::holder_put(today, today, 105., true, None)
    });
    let c = resolve(s, today);
    let m = market(today, 10., 0.2);
    let call = evaluate_call_redemption_risk(&c, &m, 120., 0).unwrap();
    let put = evaluate_cb_clause_lifecycle_boundaries(&c, &m, 8., 8., 5., 1., 0).unwrap();
    // Dec 29 to Jan 5 is seven days. The principal installment is separate.
    assert!(
        (call.effective_call_price_100 - 0.75 * (110. + 0.7)).abs() < 1e-12,
        "{call:?}"
    );
    assert!(
        (put.effective_put_price_100.unwrap() - 0.75 * (105. + 0.7)).abs() < 1e-12,
        "{put:?}"
    );
}

#[test]
fn retired_claims_have_no_yield_or_remaining_debt_strip() {
    let today = d(1, 3);
    let mut s = spec(d(12, 31));
    s.default_terms.default_date = Some(d(1, 4));
    let c = resolve(s, today);
    let roll = try_roll_cb_lifecycle(&c, 1, None).unwrap();
    let m = market(d(1, 4), 10., 0.2);
    assert_eq!(roll.contract.state.outstanding_principal, 0.);
    assert!(model_quote_value(&roll.contract, 90., QuoteConvention::Yield).is_nan());
    assert!(
        model_quote_value_with_market(&roll.contract, &m, 90., QuoteConvention::Yield).is_err()
    );
}

#[test]
fn solvent_asset_tie_is_excluded_from_the_structural_default_probability() {
    let s = BrennanSchwartzFirmCbSpec {
        maturity_years: 8.,
        asset_volatility: std::f64::consts::LN_2,
        risk_free_rate: 1.25_f64.ln(),
        ..firm()
    };
    // u=2, d=1/2, p=1/2. Of 256 ordered paths, only 0..=3 up moves default.
    let r = price_brennan_schwartz_firm_value_cb(&s).unwrap();
    assert!((r.risk_neutral_bankruptcy_probability - 93. / 256.).abs() < 1e-14);
}

#[test]
fn annual_ytm_distinguishes_all_in_redemption_from_separate_coupon_income() {
    let today = d(1, 3);
    let maturity = Date::from_ymd(2025, 1, 2).unwrap();
    let m = market(today, 10., 0.2);
    for redemption in [80., 100., 110.] {
        for included in [false, true] {
            let mut s = spec(maturity);
            s.maturity_redemption_pct = redemption + if included { 5. } else { 0. };
            s.final_coupon_included_in_redemption = included;
            s.coupons.push(CouponPeriod {
                start_date: today,
                end_date: maturity,
                payment_date: maturity,
                kind: CouponKind::Fixed { rate: 0.05 },
                day_count: DayCountConvention::Act365Fixed,
                ex_coupon_days: 0,
                fixing_date: None,
            });
            let c = resolve(s, today);
            let mut actual = c
                .event_book
                .events
                .iter()
                .filter(|e| e.date == maturity && e.cash_amount > 0.)
                .map(|e| e.cash_amount)
                .collect::<Vec<_>>();
            actual.sort_by(f64::total_cmp);
            assert_eq!(actual, [5., redemption]);
            for (tax, regime) in [
                (0.2, CbInvestorTaxRegime::IndividualOrPublicFund20Pct),
                (0.1, CbInvestorTaxRegime::Qfii10Pct),
                (0., CbInvestorTaxRegime::InstitutionalExempt),
            ] {
                let r = bond_yield_analytics_with_tax(&c, &m, 100., Some(0.), regime).unwrap();
                let gross = redemption + 5.;
                let income = if included {
                    (gross - 100.).max(0.)
                } else {
                    5. + (redemption - 100.).max(0.)
                };
                let net = gross - tax * income;
                assert_eq!(r.pure_bond_value_annual, gross);
                assert!(((1. + r.ytm_pre_tax.unwrap()) * 100. - gross).abs() < 1e-10);
                assert!(
                    ((1. + r.ytm_post_tax.unwrap()) * 100. - net).abs() < 1e-10,
                    "{r:?}, expected {net}"
                );
            }
        }
    }
}

#[test]
fn exercise_today_with_delayed_payment_provides_a_future_put_strip() {
    let today = d(1, 3);
    let mut s = spec(d(12, 31));
    s.holder_puts.push(HolderPutWindow {
        notice_days: 2,
        ..common::holder_put(today, today, 104., false, None)
    });
    s.corporate_actions
        .push(CorporateAction::PartialRedemption {
            effective_date: d(1, 4),
            fraction: 0.25,
            source_id: "principal".into(),
        });
    let c = resolve(s, today);
    let dirty = 25. * 1.03_f64.powf(-1. / 365.) + 78. * 1.03_f64.powf(-2. / 365.);
    let r = three_line_safety_report(
        &c,
        &market(today, 10., 0.2),
        dirty,
        Some(0.03),
        CbInvestorTaxRegime::InstitutionalExempt,
    )
    .unwrap();
    assert!((r.discounted_put_floor - dirty).abs() < 1e-12);
    assert!((r.put_ytm_pre_tax.unwrap() - 0.03).abs() < 1e-10);
}

#[test]
fn tiny_spread_losses_preserve_the_cash_duration_limit() {
    let report = evaluate_cb_bond_floor_and_credit_spread_cushion(
        &CbBondFloorCreditSpreadDecompositionSpec {
            cb_market_dirty_price_100: 100.,
            rating_credit_spread_bps: 100.,
            liquidity_illiquidity_discount_spread_bps: 0.,
            schedule: vec![CbBondFloorScheduleRow {
                payment_time_years: 1e-15,
                cashflow_per_100: 100.,
                benchmark_risk_free_zero_rate: 0.,
            }],
        },
    )
    .unwrap();
    assert!((report.credit_spread_valuation_haircut_100 / 1e-15 - 1.).abs() < 1e-14);
    assert!((report.bond_floor_50bps_spread_widening_loss_100 / 5e-16 - 1.).abs() < 1e-14);
    assert!((report.bond_floor_modified_duration / 1e-15 - 1.).abs() < 1e-14);
}

#[test]
fn coupon_capture_compares_concession_to_tax_and_cost_at_the_quoted_tick() {
    let s = CbCouponRecordDateTaxAvoidanceArbitrageSpec {
        pre_record_dirty_market_price_100: 100.,
        current_year_annual_coupon_per_100_par: 1.,
        retail_withholding_tax_rate: 0.20,
        institutional_effective_coupon_tax_rate: 0.20,
        retail_holder_selling_pressure_price_concession_100: 0.3,
        round_trip_transaction_cost_100: 0.1,
        holding_days_before_record_date: 1,
    };
    let f = evaluate_cb_coupon_record_date_tax_avoidance_and_ex_interest_gap;
    for (concession, expected) in [
        (0.3_f64.next_down(), -7e-17),
        (0.3, 0.),
        (0.3_f64.next_up(), 4e-17),
    ] {
        let r = f(&CbCouponRecordDateTaxAvoidanceArbitrageSpec {
            retail_holder_selling_pressure_price_concession_100: concession,
            ..s
        })
        .unwrap();
        assert_eq!(r.institutional_hold_through_record_net_pnl_100, expected);
        assert_eq!(
            r.is_institutional_record_date_capture_profitable,
            concession > 0.3
        );
    }
    let r = f(&CbCouponRecordDateTaxAvoidanceArbitrageSpec {
        current_year_annual_coupon_per_100_par: 3.,
        retail_withholding_tax_rate: 0.1,
        institutional_effective_coupon_tax_rate: 0.,
        round_trip_transaction_cost_100: 0.3,
        ..s
    })
    .unwrap();
    assert_eq!(r.retail_tax_avoidance_sell_then_rebuy_net_gain_100, 0.);
    assert!(!r.is_retail_tax_avoidance_exit_optimal);
}

#[test]
fn pure_debt_yield_ties_and_taxed_payments_use_annual_compounding() {
    let mut s = CbPureDebtSubstituteAllocationSpec {
        cb_dirty_price_100: 105.,
        remaining_coupon_cashflows_100: vec![(1., 5.)],
        maturity_principal_redemption_ex_last_coupon_100: 100.,
        coupon_income_tax_rate: 0.,
        redemption_premium_tax_rate: 0.,
        annualized_hazard_rate: 0.,
        recovery_rate_on_par: 0.,
        comparable_corporate_bond_after_tax_ytm: 0.,
        embedded_out_of_the_money_call_value_100: 0.,
    };
    let f = evaluate_cb_pure_debt_substitute_after_tax_carry_and_floor_value;
    let r = f(&s).unwrap();
    assert_eq!(r.pre_tax_ytm, 0.);
    assert!(r.qualifies_as_positive_carry_pure_debt_substitute);
    s.maturity_principal_redemption_ex_last_coupon_100 = 115.;
    s.cb_dirty_price_100 = 60.;
    s.coupon_income_tax_rate = 0.2;
    s.redemption_premium_tax_rate = 0.1;
    let r = f(&s).unwrap();
    assert_eq!(r.pre_tax_ytm, 1.);
    assert!((60. * (1. + r.after_tax_ytm) - 117.5).abs() < 1e-11);
    s.maturity_principal_redemption_ex_last_coupon_100 = 116.;
    assert!(matches!(f(&s), Err(CcbError::InvalidMarketData(_))));
}

#[test]
fn same_payment_date_can_have_two_distinct_coupon_entitlements() {
    let payment = d(1, 5);
    let mut s = spec(payment);
    for (start, end, ex_days) in [(s.issue_date, d(1, 2), 2), (d(1, 2), payment, 0)] {
        s.coupons.push(CouponPeriod {
            start_date: start,
            end_date: end,
            payment_date: payment,
            kind: CouponKind::Fixed { rate: 0.365 },
            day_count: DayCountConvention::Act365Fixed,
            ex_coupon_days: ex_days,
            fixing_date: None,
        });
    }
    s.holder_puts
        .push(common::holder_put(payment, payment, 101., false, None));
    // Four days at 10 cents detach on Jan 3. Three more days remain attached.
    for (today, earned) in [(d(1, 2), 0.7), (d(1, 3), 0.3), (d(1, 4), 0.3)] {
        let c = resolve(s.clone(), today);
        let m = market(today, 10., 0.2);
        assert_eq!(c.coupons[0].ex_coupon_date, Some(d(1, 3)));
        let ledger = c
            .event_book
            .events
            .iter()
            .filter(|e| e.date == payment)
            .map(|e| e.cash_amount)
            .sum::<f64>();
        assert!((ledger - 201.7).abs() < 1e-12);
        let t = (payment - today) as f64 / 365.;
        let dirty = (100. + earned) * 1.03_f64.powf(-t);
        let a = bond_yield_analytics(&c, &m, dirty, Some(0.)).unwrap();
        assert!((a.pure_bond_value_annual - (100. + earned)).abs() < 1e-12);
        let safety = three_line_safety_report(
            &c,
            &m,
            dirty,
            Some(0.),
            CbInvestorTaxRegime::IndividualOrPublicFund20Pct,
        )
        .unwrap();
        assert!((safety.discounted_put_floor - (101. + earned)).abs() < 1e-12);
        for y in [
            a.ytm_pre_tax.unwrap(),
            model_quote_value(&c, dirty, QuoteConvention::Yield),
            model_quote_value_with_market(&c, &m, dirty, QuoteConvention::Yield).unwrap(),
        ] {
            assert!((y - 0.03).abs() < 1e-10, "date {today:?}: {y:?}");
        }
        let net_put = 101. + 0.8 * earned;
        assert!((net_put * (1. + safety.put_ytm_post_tax.unwrap()).powf(-t) - dirty).abs() < 1e-10);
        assert!((a.modified_duration.unwrap() - t / 1.03).abs() < 1e-12);
    }
}

#[test]
fn tiny_quotes_retain_their_conversion_and_reset_scale() {
    let today = d(1, 3);
    let mut s = spec(d(12, 31));
    s.conversion.initial_price = 1e-14;
    s.conversion.initial_ratio = 1e16;
    s.holder_puts
        .push(common::holder_put(today, today, 100., false, None));
    let c = resolve(s, today);
    let m = market(today, 1e-14, 0.2);
    let a = evaluate_downward_reset_game(&c, &m, 0, 5e-15, 4e-15, 0., 0.).unwrap();
    assert_eq!(a.csrc_statutory_floor, 5e-15);
    assert!((a.current_parity_100 - 100.).abs() < 1e-12);
    assert!((a.max_post_reset_parity_100 - 200.).abs() < 1e-12);
    let b = evaluate_cb_clause_lifecycle_boundaries(&c, &m, 5e-15, 4e-15, 0., 0., 0).unwrap();
    assert_eq!(b.csrc_statutory_floor, 5e-15);
    assert_eq!(b.put_defense_feasible_above_csrc_floor, Some(true));
}

#[test]
fn warrant_dilution_depends_on_relative_share_count_even_when_the_sum_overflows() {
    for size in [1., 1e308] {
        let s = DetachableWarrantCbSpec {
            spot_price: 1.,
            warrant_exercise_price: 0.1,
            warrants_per_100_par_bond: 100.,
            shares_per_warrant: 1.,
            existing_shares_outstanding_million: size,
            total_bond_issue_par_million_cny: size,
            bond_maturity_years: 2.,
            warrant_expiry_years: 1.,
            bond_annual_coupon_rate: 0.,
            straight_bond_ytm: 0.04,
            risk_free_rate: 0.,
            dividend_yield: 0.,
            equity_volatility: 0.2,
            secondary_bond_market_price_100: 90.,
            secondary_single_warrant_market_price: 0.1,
        };
        let r = evaluate_detachable_warrant_cb_and_stripping_arbitrage(&s).unwrap();
        assert_eq!(r.galai_schneller_dilution_factor, 0.5);
        assert_eq!(
            r.dilution_adjusted_single_warrant_value,
            r.undiluted_single_warrant_bs_value * 0.5
        );
        assert!((r.gross_secondary_financing_cash_inflow_million_cny / size - 0.1).abs() < 1e-14);
    }
}

#[test]
fn reset_share_measures_the_actual_positive_tail_option_value() {
    let s = CbDeepOtmFourComponentDecompositionSpec {
        cb_market_price_100: 100.,
        pure_bond_floor_100: 100.,
        current_conversion_parity_100: 20.,
        post_reset_target_parity_100: 21.,
        remaining_maturity_years: 0.5,
        time_to_put_window_years: 0.4,
        put_execution_price_100: 100.,
        risk_free_rate: 0.,
        stock_volatility: 0.2,
        board_downward_reset_execution_probability: 1.,
        put_trigger_touch_probability: 0.,
    };
    let r = evaluate_cb_deep_otm_four_component_option_decomposition(&s).unwrap();
    let reset = r.post_reset_atm_call_value_100;
    assert!(reset > 0. && reset < 1e-12);
    let expected = 1. - r.unadjusted_deep_otm_call_value_100 / reset;
    assert!(expected > 0.9);
    assert!((r.reset_and_put_share_of_total_optionality_ratio - expected).abs() < 1e-12);
    assert!((r.theoretical_minus_market_mispricing_100 / reset - 1.).abs() < 1e-12);
}

#[test]
fn gamma_carry_is_continuous_across_equal_vols_and_wide_spot_strike_ratios() {
    let mut s = CbCrossMarketVolScissorsSpec {
        spot_price: 1e200,
        conversion_price: 1e-200,
        cb_credit_adjusted_implied_vol: 0.3,
        listed_option_atm_implied_vol: 0.3,
        listed_option_skew_slope_per_log_moneyness: 0.,
        listed_option_smile_curvature: 0.,
        realized_equity_volatility: 0.3,
        cb_vega_per_vol_point_100: 1.,
        cb_equity_gamma_100: 1.,
        daily_delta_hedge_turnover_cost_100: 0.,
    };
    let f = evaluate_cb_equity_option_vol_scissors_and_arb;
    let r = f(&s).unwrap();
    assert_eq!(r.expected_daily_gamma_scalping_pnl_100, 0.);
    assert!((r.log_strike_moneyness + 400. * std::f64::consts::LN_10).abs() < 1e-12);
    s.conversion_price = 10.;
    s.spot_price = 10.;
    s.realized_equity_volatility = 0.3_f64.next_up();
    let r = f(&s).unwrap();
    let slope = r.annualized_net_gamma_carry_100 / (s.realized_equity_volatility - 0.3);
    assert!((slope - 30.).abs() < 1e-12);
    s.cb_equity_gamma_100 = f64::MAX;
    s.realized_equity_volatility = 0.5;
    assert!(matches!(f(&s), Err(CcbError::InvalidRequest(_))));
}

#[test]
fn positive_call_protection_does_not_allow_a_time_zero_lyon_call() {
    // All nodes redeem in cash. With positive excess accretion the first
    // unprotected node is the least costly call available to the issuer.
    let s = AccretingLyonSpec {
        spot: 1.,
        accreting_yield: 0.20,
        credit_spread: 0.,
        ..lyon()
    };
    for (protection, first) in [
        (0., 0.),
        (f64::EPSILON, 0.25),
        (0.25, 0.25),
        (0.25_f64.next_up(), 0.5),
    ] {
        let q = AccretingLyonSpec {
            call_protection_years: protection,
            ..s
        };
        let r = price_accreting_lyon_convertible(&q).unwrap();
        let pv = s.issue_price * ((s.accreting_yield - s.risk_free_rate) * first).exp();
        assert!(
            (r.total_lyon_price - pv).abs() < 1e-10,
            "{r:?}, protection={protection}, expected {pv}"
        );
        assert!((r.accreting_yield_dv01 - 1e-4 * first * pv).abs() < 1e-12);
    }
}

#[test]
fn parity_erosion_and_delta_loss_retain_a_small_stock_impact() {
    let s = CbConversionSupplyShockSpiralSpec {
        converted_cb_par_batch_million_yuan: 100.,
        remaining_unconverted_cb_par_million_yuan: 500.,
        conversion_price: 10.,
        pre_shock_stock_price: 20.,
        pre_shock_free_float_shares_million: 1e18,
        stock_average_daily_volume_shares_million: 10.,
        immediate_t1_sell_fraction_of_new_shares: 0.,
        permanent_impact_gamma_per_float_fraction: 1.,
        temporary_impact_eta_per_adv_sqrt: 0.,
        remaining_cb_effective_delta: 0.5,
    };
    let r = evaluate_cb_conversion_share_supply_shock_and_feedback_spiral(&s).unwrap();
    // Ten million new shares dilute float by 1e-17. Parity is 200 per 100.
    assert!((r.parity_erosion_per_100_par / 2e-15 - 1.).abs() < 1e-14);
    assert!((r.remaining_cb_mark_to_market_spillover_loss_million_yuan / 5e-15 - 1.).abs() < 1e-14);
}

#[test]
fn positive_carry_accepts_flat_par_ties_but_rejects_the_next_higher_quote() {
    for years in [1, 3, 7, 10] {
        for coupon in [0.5, 1., 5., 7., 10.] {
            for (tax, loss, benchmark) in [(0., 0., coupon / 100.), (0.20, 0., coupon * 0.008)] {
                let s = CbPureDebtSubstituteAllocationSpec {
                    cb_dirty_price_100: 100.,
                    remaining_coupon_cashflows_100: (1..=years)
                        .map(|k| (f64::from(k), coupon))
                        .collect(),
                    maturity_principal_redemption_ex_last_coupon_100: 100.,
                    coupon_income_tax_rate: tax,
                    redemption_premium_tax_rate: 0.,
                    annualized_hazard_rate: loss,
                    recovery_rate_on_par: 0.,
                    comparable_corporate_bond_after_tax_ytm: benchmark,
                    embedded_out_of_the_money_call_value_100: 0.,
                };
                for price in [100_f64.next_down(), 100., 100_f64.next_up()] {
                    let r = evaluate_cb_pure_debt_substitute_after_tax_carry_and_floor_value(
                        &CbPureDebtSubstituteAllocationSpec {
                            cb_dirty_price_100: price,
                            ..s.clone()
                        },
                    )
                    .unwrap();
                    assert_eq!(
                        r.qualifies_as_positive_carry_pure_debt_substitute,
                        price <= 100.
                    );
                    assert_eq!(r.after_tax_pure_bond_floor_100, 100.);
                    assert_eq!(
                        r.effective_cost_paid_for_embedded_call_100,
                        (price - 100.).max(0.)
                    );
                    if price == 100. {
                        assert_eq!(r.after_tax_ytm, benchmark);
                        assert_eq!(r.pure_debt_pick_up_over_corporate_bond_bps, 0.);
                    }
                }
            }
        }
    }
}

#[test]
fn irregular_carry_schedule_matches_discounted_cash_and_hurdle_sign() {
    let y = 0.047_f64;
    let price =
        1.5 * 1.047_f64.powf(-0.2) + 2. * 1.047_f64.powf(-0.75) + 110. * 1.047_f64.powf(-2.2);
    let s = CbPureDebtSubstituteAllocationSpec {
        cb_dirty_price_100: price,
        remaining_coupon_cashflows_100: vec![(0.2, 1.5), (0.75, 2.), (2.2, 5.)],
        maturity_principal_redemption_ex_last_coupon_100: 105.,
        coupon_income_tax_rate: 0.2,
        redemption_premium_tax_rate: 0.1,
        annualized_hazard_rate: 0.01,
        recovery_rate_on_par: 0.5,
        comparable_corporate_bond_after_tax_ytm: 0.035,
        embedded_out_of_the_money_call_value_100: 20.,
    };
    let floor =
        1.2 * 1.04_f64.powf(-0.2) + 1.6 * 1.04_f64.powf(-0.75) + 108.5 * 1.04_f64.powf(-2.2);
    let r = evaluate_cb_pure_debt_substitute_after_tax_carry_and_floor_value(&s).unwrap();
    assert!((r.pre_tax_ytm - y).abs() < 1e-13);
    assert!((r.after_tax_pure_bond_floor_100 - floor).abs() < 1e-12);
    assert_eq!(
        r.qualifies_as_positive_carry_pure_debt_substitute,
        price <= floor
    );
    assert_eq!(
        r.pure_debt_pick_up_over_corporate_bond_bps >= 0.,
        price <= floor
    );
    let no_tax = CbPureDebtSubstituteAllocationSpec {
        cb_dirty_price_100: 0.48 * 1.007_f64.powf(-0.52)
            + 0.61 * 1.007_f64.powf(-1.04)
            + 100.94 * 1.007_f64.powf(-1.56),
        remaining_coupon_cashflows_100: vec![(0.52, 0.48), (1.04, 0.61), (1.56, 0.74)],
        maturity_principal_redemption_ex_last_coupon_100: 100.2,
        coupon_income_tax_rate: 0.,
        redemption_premium_tax_rate: 0.,
        ..s
    };
    let r = evaluate_cb_pure_debt_substitute_after_tax_carry_and_floor_value(&no_tax).unwrap();
    assert!((r.pre_tax_ytm - 0.007).abs() < 1e-13);
    assert_eq!(r.tax_drag_bps, 0.);
}
