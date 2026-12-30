mod common;

use common::{near, ymd};
use ql_ad::{Dual, Dual2};
use ql_curves::{
    FixingPolicy, FlatForwardCurve, IndexFixings, RateIndex, SwapValuationDates, TodayFixing,
};
use ql_instruments::{IborCoupon, IborCouponConvention, IborCouponForecast, IndexMarket};
use ql_rates::{
    CallSpreadKind, CallSpreadReplication, CmsHagan, CmsLinearTsr, CmsMarginalPricer, CmsPayoff,
    CmsRateBounds, CmsWingPolicy, DatedCapFloorStrike, DatedCmsCoupon, DatedCmsTerms,
    DatedDigitalCmsCoupon, DatedDigitalIborCoupon, DatedRangeAccrualCoupon, DatedSwapIndex,
    DatedSwapIndexMarket, DatedSwapIndexTerms, DigitalCouponSpec, DigitalOptionLeg,
    DigitalPayoffKind, DigitalPosition, DigitalValuationMethod, HaganRange, HaganReplication,
    HaganYieldCurve, OptionletError, OptionletModel, QuantoFxConvention, QuantoRateAdjustment,
    RangeAccrualPayoff, RangeObservationWindow, SwaptionVolQuote,
};
use ql_time::{
    BusinessDayConvention, Date, DateGenerationRule, DayCounter, Period, ScheduleBuilder,
    Thirty360Convention,
};
use std::sync::Arc;

#[test]
fn digital_ibor_coupon_matches_cpp_quantlib_oracle_parity_seasoned_and_ad() {
    let today = ymd(2025, 1, 15);
    let dc = DayCounter::Act365Fixed;
    let curve = FlatForwardCurve::new(today, 0.04_f64);
    let euribor6m = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let fixings = IndexFixings::empty(&euribor6m);
    let mkt = IndexMarket {
        as_of: today,
        history: &fixings,
        policy: FixingPolicy::default(),
        forward: &curve,
        curve_clock: &dc,
    };

    let start = ymd(2026, 1, 17);
    let end = ymd(2026, 7, 17);
    let ibor = IborCoupon::resolve(
        euribor6m.clone(),
        start,
        end,
        end,
        DayCounter::Act360,
        Some((start, end)),
        IborCouponConvention {
            fixing_days: Some(2),
            fixing_convention: BusinessDayConvention::Preceding,
            in_arrears: false,
            forecast: IborCouponForecast::AtPar,
        },
    )
    .unwrap();

    let model = OptionletModel::ShiftedLognormal { shift: 0.01 };

    // 1. Exact parity against compiled C++ QuantLib 2bcbddf `DigitalIborCoupon`:
    let collar_spec = DigitalCouponSpec {
        call: Some(DigitalOptionLeg {
            strike: 0.06,
            position: DigitalPosition::Long,
            include_atm: false,
            payoff: DigitalPayoffKind::CashOrNothing(0.02),
        }),
        put: Some(DigitalOptionLeg {
            strike: 0.05,
            position: DigitalPosition::Short,
            include_atm: false,
            payoff: DigitalPayoffKind::CashOrNothing(0.015),
        }),
        naked_option: false,
        method: DigitalValuationMethod::CallSpread(CallSpreadReplication::central(1e-4).unwrap()),
    };
    let cpn_collar =
        DatedDigitalIborCoupon::new(ibor.clone(), 1_000_000.0, 1.5, 0.005, None, collar_spec)
            .unwrap();
    let res_collar = cpn_collar
        .cash(&mkt, model, today, &dc, |_, _| Ok(0.25))
        .unwrap();
    near(res_collar.rate, 0.07248468262049546, 1e-14);

    let sub_spec = DigitalCouponSpec {
        call: Some(DigitalOptionLeg {
            strike: 0.06,
            position: DigitalPosition::Long,
            include_atm: false,
            payoff: DigitalPayoffKind::AssetOrNothing,
        }),
        put: None,
        naked_option: true,
        method: DigitalValuationMethod::CallSpread(CallSpreadReplication::sub(1e-4).unwrap()),
    };
    let super_spec = DigitalCouponSpec {
        method: DigitalValuationMethod::CallSpread(
            CallSpreadReplication::super_replication(1e-4).unwrap(),
        ),
        ..sub_spec
    };
    let exact_spec = DigitalCouponSpec {
        method: DigitalValuationMethod::ExactDensity,
        ..sub_spec
    };
    let left_spec = DigitalCouponSpec {
        method: DigitalValuationMethod::CallSpread(CallSpreadReplication::left(1e-4).unwrap()),
        ..sub_spec
    };
    let right_spec = DigitalCouponSpec {
        method: DigitalValuationMethod::CallSpread(CallSpreadReplication::right(1e-4).unwrap()),
        ..sub_spec
    };

    let r_sub = DatedDigitalIborCoupon::new(ibor.clone(), 1e6, 1.5, 0.005, None, sub_spec)
        .unwrap()
        .cash(&mkt, model, today, &dc, |_, _| Ok(0.25))
        .unwrap()
        .rate;
    let r_super = DatedDigitalIborCoupon::new(ibor.clone(), 1e6, 1.5, 0.005, None, super_spec)
        .unwrap()
        .cash(&mkt, model, today, &dc, |_, _| Ok(0.25))
        .unwrap()
        .rate;
    let r_exact = DatedDigitalIborCoupon::new(ibor.clone(), 1e6, 1.5, 0.005, None, exact_spec)
        .unwrap()
        .cash(&mkt, model, today, &dc, |_, _| Ok(0.25))
        .unwrap()
        .rate;
    let r_left = DatedDigitalIborCoupon::new(ibor.clone(), 1e6, 1.5, 0.005, None, left_spec)
        .unwrap()
        .cash(&mkt, model, today, &dc, |_, _| Ok(0.25))
        .unwrap()
        .rate;
    let r_right = DatedDigitalIborCoupon::new(ibor.clone(), 1e6, 1.5, 0.005, None, right_spec)
        .unwrap()
        .cash(&mkt, model, today, &dc, |_, _| Ok(0.25))
        .unwrap()
        .rate;

    near(r_sub, 0.04305968569006043, 1e-14);
    near(r_super, 0.04319516415059384, 1e-14);
    // For a long call, Left = Super and Right = Sub, with Sub < ExactDensity < Super:
    near(r_left, r_super, 1e-15);
    near(r_right, r_sub, 1e-15);
    assert!(r_sub < r_exact && r_exact < r_super);

    // Narrow central spread converges to ExactDensity for both ShiftedLognormal and Normal:
    let tight_spec = DigitalCouponSpec {
        method: DigitalValuationMethod::CallSpread(CallSpreadReplication::central(1e-7).unwrap()),
        ..sub_spec
    };
    let r_tight = DatedDigitalIborCoupon::new(ibor.clone(), 1e6, 1.5, 0.005, None, tight_spec)
        .unwrap()
        .cash(&mkt, model, today, &dc, |_, _| Ok(0.25))
        .unwrap()
        .rate;
    near(r_tight, r_exact, 1e-10);

    // 2. Exact Call-Put Parity for Cash-or-Nothing and Asset-or-Nothing (Normal & ShiftedLognormal):
    for m_type in [
        OptionletModel::Normal,
        OptionletModel::ShiftedLognormal { shift: 0.02 },
    ] {
        let vol_v = if matches!(m_type, OptionletModel::Normal) {
            0.009
        } else {
            0.22
        };
        for method in [
            DigitalValuationMethod::ExactDensity,
            DigitalValuationMethod::CallSpread(CallSpreadReplication::central(2e-4).unwrap()),
        ] {
            let asset_both = DigitalCouponSpec {
                call: Some(DigitalOptionLeg {
                    strike: 0.058,
                    position: DigitalPosition::Long,
                    include_atm: false,
                    payoff: DigitalPayoffKind::AssetOrNothing,
                }),
                put: Some(DigitalOptionLeg {
                    strike: 0.058,
                    position: DigitalPosition::Long,
                    include_atm: false,
                    payoff: DigitalPayoffKind::AssetOrNothing,
                }),
                naked_option: true,
                method,
            };
            let cash = DatedDigitalIborCoupon::new(ibor.clone(), 1e6, 1.5, 0.005, None, asset_both)
                .unwrap()
                .cash(&mkt, m_type, today, &dc, |_, _| Ok(vol_v))
                .unwrap();
            near(cash.rate, cash.underlying_rate, 1e-13);
        }
    }

    // 3. Seasoned historical fixing resolution (including include_atm toggle) without vol lookup:
    let fix_date = ibor.fixing_date();
    let hist = IndexFixings::try_new(&euribor6m, vec![(fix_date, 0.04)]).unwrap();
    let seasoned_as_of = ymd(2026, 2, 1);
    let seasoned_curve = FlatForwardCurve::new(seasoned_as_of, 0.035_f64);
    let seasoned_mkt = IndexMarket {
        as_of: seasoned_as_of,
        history: &hist,
        policy: FixingPolicy::default(),
        forward: &seasoned_curve,
        curve_clock: &dc,
    };
    // Realized coupon rate = 1.5 * 0.04 + 0.005 = 0.065 (exact ATM at K = 0.065!).
    for (include_atm, expected_rate) in [(false, 0.0), (true, 0.025)] {
        let atm_spec = DigitalCouponSpec {
            call: Some(DigitalOptionLeg {
                strike: 0.065,
                position: DigitalPosition::Long,
                include_atm,
                payoff: DigitalPayoffKind::CashOrNothing(0.025),
            }),
            put: None,
            naked_option: true,
            method: DigitalValuationMethod::ExactDensity,
        };
        let cpn =
            DatedDigitalIborCoupon::new(ibor.clone(), 1e6, 1.5, 0.005, None, atm_spec).unwrap();
        let val = cpn
            .price(
                &seasoned_mkt,
                &seasoned_curve,
                &dc,
                SwapValuationDates::at(seasoned_as_of),
                model,
                seasoned_as_of,
                &dc,
                |_, _| Err(OptionletError::InvalidInput), // must NOT be called!
            )
            .unwrap();
        let cash = val.cash.unwrap();
        assert!(cash.seasoned);
        near(cash.rate, expected_rate, 1e-15);
    }

    // 4. Dual AD sensitivities wrt curve rate & vol:
    let eval_dual = |[r, sig]: [Dual<2>; 2]| {
        let c_d = FlatForwardCurve::new(today, r);
        let mkt_d = IndexMarket {
            as_of: today,
            history: &fixings,
            policy: FixingPolicy::default(),
            forward: &c_d,
            curve_clock: &dc,
        };
        let spec_d = DigitalCouponSpec {
            call: Some(DigitalOptionLeg {
                strike: Dual::from_value(0.06),
                position: DigitalPosition::Long,
                include_atm: false,
                payoff: DigitalPayoffKind::AssetOrNothing,
            }),
            put: None,
            naked_option: false,
            method: DigitalValuationMethod::ExactDensity,
        };
        let cpn = DatedDigitalIborCoupon::new(
            ibor.clone(),
            1e6,
            Dual::from_value(1.5),
            Dual::from_value(0.005),
            None,
            spec_d,
        )
        .unwrap();
        cpn.price(
            &mkt_d,
            &c_d,
            &dc,
            SwapValuationDates::at(today),
            OptionletModel::ShiftedLognormal {
                shift: Dual::from_value(0.01),
            },
            today,
            &dc,
            |_, _| Ok(sig),
        )
        .unwrap()
        .npv
    };
    let ad = eval_dual([Dual::variable(0.04, 0), Dual::variable(0.25, 1)]);
    let eps = 1e-6;
    let r_p = eval_dual([Dual::from_value(0.04 + eps), Dual::from_value(0.25)]).val;
    let r_m = eval_dual([Dual::from_value(0.04 - eps), Dual::from_value(0.25)]).val;
    let v_p = eval_dual([Dual::from_value(0.04), Dual::from_value(0.25 + eps)]).val;
    let v_m = eval_dual([Dual::from_value(0.04), Dual::from_value(0.25 - eps)]).val;
    near(ad.d[0], (r_p - r_m) / (2.0 * eps), 1e-3);
    near(ad.d[1], (v_p - v_m) / (2.0 * eps), 1e-3);
}

#[test]
fn digital_cms_coupon_supports_tsr_and_hagan_call_put_parity_and_seasoned_fixings() {
    let today = ymd(2025, 1, 15);
    let dc = DayCounter::Act365Fixed;
    let yts_fwd = FlatForwardCurve::new(today, 0.032_f64);
    let yts_ois = FlatForwardCurve::new(today, 0.028_f64);
    let euribor6m = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let cal = Arc::new(euribor6m.fixing_calendar().clone());
    let fixings = IndexFixings::empty(&euribor6m);

    let swap_idx = DatedSwapIndex::new(
        DatedSwapIndexTerms {
            family_name: "EUR-CMS-10Y".to_string(),
            tenor: Period::Years(10),
            fixing_days: 2,
            fixing_calendar: cal.clone(),
            fixed_leg_tenor: Period::Years(1),
            fixed_leg_convention: BusinessDayConvention::ModifiedFollowing,
            fixed_leg_clock: DayCounter::Thirty360(Thirty360Convention::BondBasis),
            ibor_index: euribor6m.clone(),
            forecast: IborCouponForecast::Indexed,
        },
        vec![(Period::Years(10), ymd(2025, 1, 15), 0.0345)],
    )
    .unwrap();

    let swap_mkt = DatedSwapIndexMarket {
        index: &swap_idx,
        ibor: IndexMarket {
            as_of: today,
            history: &fixings,
            policy: FixingPolicy::default(),
            forward: &yts_fwd,
            curve_clock: &dc,
        },
        discount: &yts_ois,
        discount_clock: &dc,
        today: TodayFixing::UseIfKnown,
    };

    let tsr = CmsMarginalPricer::LinearTsr(CmsLinearTsr {
        vol_reference: today,
        vol_clock: &dc,
        mean_reversion: 0.02,
        smile_forward: None,
        bounds: CmsRateBounds {
            lower: -0.10,
            upper: 0.25,
            outside: CmsWingPolicy::QuantLibRateBound,
        },
        quadrature_order: 32,
    });
    let hagan = CmsMarginalPricer::Hagan(CmsHagan {
        yield_curve: HaganYieldCurve::Standard,
        replication: HaganReplication::Numerical {
            range: HaganRange::Rates {
                lower: 0.0005,
                upper: 0.25,
            },
            order: 32,
        },
        vol_reference: today,
        vol_clock: &dc,
    });

    fn cms_terms<T: ql_ad::Real, P>(gearing: T, spread: T, payoff: P) -> DatedCmsTerms<T, P> {
        DatedCmsTerms {
            start: ymd(2026, 1, 19),
            end: ymd(2027, 1, 19),
            payment: ymd(2027, 1, 19),
            reference_period: None,
            ex_coupon: None,
            day_counter: DayCounter::Thirty360(Thirty360Convention::BondBasis),
            fixing_days: 2,
            fixing_convention: BusinessDayConvention::Preceding,
            in_arrears: false,
            notional: 1_000_000.0,
            gearing,
            spread,
            payoff,
        }
    }
    for pricer in [tsr, hagan] {
        let make_cms = |method: DigitalValuationMethod,
                        call: Option<DigitalOptionLeg>,
                        put: Option<DigitalOptionLeg>| {
            DatedDigitalCmsCoupon::new(
                &swap_idx,
                cms_terms(
                    1.2,
                    0.002,
                    DigitalCouponSpec {
                        call,
                        put,
                        naked_option: true,
                        method,
                    },
                ),
            )
            .unwrap()
        };

        let call_leg = DigitalOptionLeg {
            strike: 0.042,
            position: DigitalPosition::Long,
            include_atm: false,
            payoff: DigitalPayoffKind::CashOrNothing(0.03),
        };
        let put_leg = DigitalOptionLeg {
            strike: 0.042,
            position: DigitalPosition::Long,
            include_atm: false,
            payoff: DigitalPayoffKind::CashOrNothing(0.03),
        };

        let rep = DigitalValuationMethod::CallSpread(CallSpreadReplication::central(1e-4).unwrap());
        let both = make_cms(rep, Some(call_leg), Some(put_leg))
            .cash(&swap_mkt, pricer, |_| {
                Ok(SwaptionVolQuote {
                    model: OptionletModel::Normal,
                    volatility: 0.0075,
                })
            })
            .unwrap();
        // Linear TSR normalizes E^pay[1] = 1 identically; Hagan conundrum mapping satisfies E^Hagan[1] = 1 + O(sigma^2 T):
        let parity_tol = match pricer {
            CmsMarginalPricer::LinearTsr(_) => 1e-12,
            CmsMarginalPricer::Hagan(_) => 1e-5,
        };
        near(both.rate, 0.03, parity_tol);

        let exact_call = make_cms(DigitalValuationMethod::ExactDensity, Some(call_leg), None)
            .cash(&swap_mkt, pricer, |_| {
                Ok(SwaptionVolQuote {
                    model: OptionletModel::Normal,
                    volatility: 0.0075,
                })
            })
            .unwrap();
        let spread_call = make_cms(rep, Some(call_leg), None)
            .cash(&swap_mkt, pricer, |_| {
                Ok(SwaptionVolQuote {
                    model: OptionletModel::Normal,
                    volatility: 0.0075,
                })
            })
            .unwrap();
        near(spread_call.rate, exact_call.rate, 5e-4);
        // A quanto drift changes the rate in the payoff. At zero drift the
        // full CMS marginal (including its convexity correction) must survive.
        let quote = |_| {
            Ok(SwaptionVolQuote {
                model: OptionletModel::Normal,
                volatility: 0.018,
            })
        };
        let templ = |g, s, p| DatedCmsCoupon::new(&swap_idx, cms_terms(g, s, p)).unwrap();
        let term = |g, s| CmsPayoff::Covered(DatedCapFloorStrike::Cap(g * 0.034 + s));
        for g in [1., -1.5] {
            for rho in [0., 0.4] {
                let s = 0.007;
                let drift = -rho * 0.12 * 0.018;
                let actual = templ(g, s + g * drift, term(g, s));
                let reference = match pricer {
                    CmsMarginalPricer::LinearTsr(k) => actual.cash(&swap_mkt, k, quote),
                    CmsMarginalPricer::Hagan(k) => actual.cash_hagan(&swap_mkt, k, quote),
                }
                .unwrap();
                // The explicit gearing, spread and face govern the payable coupon.
                for base in [0., 1.] {
                    let template = templ(base, 0., term(g, s));
                    let value = QuantoRateAdjustment::new(0.12, rho)
                        .unwrap()
                        .price_cms_coupon(
                            &template,
                            1e6,
                            g,
                            s,
                            &swap_mkt,
                            &yts_ois,
                            &dc,
                            SwapValuationDates::at(today),
                            pricer,
                            quote,
                        )
                        .unwrap();
                    near(value.rate.unwrap(), reference.rate, 3e-15);
                    near(value.amount.unwrap(), reference.amount, 3e-9);
                }
            }
        }
        let no_shift = QuantoRateAdjustment::new(0.12, 0.).unwrap();
        let digital = make_cms(rep, Some(call_leg), None);
        let reference = digital.cash(&swap_mkt, pricer, quote).unwrap();
        let same = digital
            .cash_with_quanto(&swap_mkt, pricer, Some(&no_shift), quote)
            .unwrap();
        near(same.rate, reference.rate, 1e-14);
        // A spread a few ulps wide must retain both tails. Under linear
        // TSR with a flat normal smile, the integrand is (1 + λ(S-F)) φ.
        let tiny =
            DigitalValuationMethod::CallSpread(CallSpreadReplication::central(1e-17).unwrap());
        let dual_cash = |strike, sigma| {
            let leg = DigitalOptionLeg {
                strike,
                payoff: DigitalPayoffKind::CashOrNothing(1.),
                ..call_leg
            };
            make_cms(tiny, Some(leg), Some(leg)).cash(&swap_mkt, pricer, |_| {
                Ok(SwaptionVolQuote {
                    model: OptionletModel::Normal,
                    volatility: sigma,
                })
            })
        };
        let fixed = dual_cash(0.01, 0.).unwrap();
        assert_eq!((fixed.call_option_rate, fixed.put_option_rate), (1., 0.));
        // A central spread across the deterministic rate straddles the
        // kink. Independent exact product and addition residuals locate it.
        let f = fixed.index_fixing;
        let product = 1.2 * f;
        let rate = product + 0.002;
        let residual = 1.2f64.mul_add(f, -product) + ((product - rate) + 0.002);
        let at_money = dual_cash(rate, 0.).unwrap();
        let lower = rate - 5e-18;
        let upper = rate + 5e-18;
        let target = ((rate - lower) + residual) / (upper - lower);
        near(at_money.call_option_rate, target, 1e-15);
        near(at_money.put_option_rate, 1. - target, 1e-15);
        let sigma = 0.008;
        let narrow = dual_cash(0.041, sigma);
        if matches!(pricer, CmsMarginalPricer::LinearTsr(_)) {
            let p = narrow.unwrap();
            let d = (p.index_fixing - (0.041 - 0.002) / 1.2) / sigma;
            let density = (-0.5 * d * d).exp() / std::f64::consts::TAU.sqrt();
            let target =
                ql_math::norm_cdf(d) + (p.adjusted_fixing - p.index_fixing) / sigma * density;
            near(p.call_option_rate, target, 2e-14);
            near(p.put_option_rate, 1. - target, 2e-14);
        } else {
            assert!(matches!(
                narrow,
                Err(ql_rates::StructuredCouponError::InvalidReplication)
            ));
        }
        let invalid = match pricer {
            CmsMarginalPricer::LinearTsr(mut cfg) => {
                cfg.vol_reference = digital.fixing_date().add_days(1);
                CmsMarginalPricer::LinearTsr(cfg)
            }
            CmsMarginalPricer::Hagan(mut cfg) => {
                cfg.vol_reference = digital.fixing_date().add_days(1);
                CmsMarginalPricer::Hagan(cfg)
            }
        };
        assert!(matches!(
            digital.cash(&swap_mkt, invalid, |_| panic!("expired smile")),
            Err(ql_rates::StructuredCouponError::Cms(
                ql_rates::CmsError::InvalidDates
            ))
        ));
    }

    // Seasoned CMS digital fixing on `today` (2025-01-15 -> 0.0345):
    let seasoned_cms = DatedDigitalCmsCoupon::new(
        &swap_idx,
        DatedCmsTerms {
            start: ymd(2025, 1, 17),
            end: ymd(2026, 1, 19),
            payment: ymd(2026, 1, 19),
            reference_period: None,
            ex_coupon: None,
            day_counter: DayCounter::Thirty360(Thirty360Convention::BondBasis),
            fixing_days: 2,
            fixing_convention: BusinessDayConvention::Preceding,
            in_arrears: false,
            notional: 1_000_000.0,
            gearing: 1.0,
            spread: 0.0,
            payoff: DigitalCouponSpec {
                call: Some(DigitalOptionLeg {
                    strike: 0.03,
                    position: DigitalPosition::Long,
                    include_atm: false,
                    payoff: DigitalPayoffKind::AssetOrNothing,
                }),
                put: None,
                naked_option: true,
                method: DigitalValuationMethod::ExactDensity,
            },
        },
    )
    .unwrap();
    let s_val = seasoned_cms
        .price(
            &swap_mkt,
            &yts_ois,
            &dc,
            SwapValuationDates::at(today),
            tsr,
            |_| Err(ql_rates::CmsError::InvalidSmile),
        )
        .unwrap();
    let s_cash = s_val.cash.unwrap();
    assert!(s_cash.seasoned);
    near(s_cash.rate, 0.0345, 1e-15);
    // Forecasting today's fixing leaves no variance, even with an older smile.
    let forecast = DatedSwapIndexMarket {
        today: TodayFixing::Forecast,
        ..swap_mkt
    };
    let CmsMarginalPricer::LinearTsr(cfg) = tsr else {
        unreachable!()
    };
    let old = CmsMarginalPricer::LinearTsr(CmsLinearTsr {
        vol_reference: today.add_days(-30),
        ..cfg
    });
    let cash = seasoned_cms
        .cash(&forecast, old, |_| panic!("same-day volatility"))
        .unwrap();
    assert!(cash.seasoned);
    near(
        cash.rate,
        forecast.rate(today, Period::Years(10)).unwrap(),
        1e-14,
    );

    // Explicit active zero gearing carries the adjusted forward and its FX sensitivity.
    type J = Dual2<2>;
    let c = J::from_value;
    let curve = FlatForwardCurve::new(today, c(0.032));
    let m = DatedSwapIndexMarket {
        index: &swap_idx,
        ibor: IndexMarket {
            as_of: today,
            history: &fixings,
            policy: Default::default(),
            forward: &curve,
            curve_clock: &dc,
        },
        discount: &curve,
        discount_clock: &dc,
        today: TodayFixing::UseIfKnown,
    };
    let template = DatedCmsCoupon::new(
        &swap_idx,
        cms_terms(
            c(0.),
            c(0.),
            CmsPayoff::Covered(DatedCapFloorStrike::Cap(c(0.04))),
        ),
    )
    .unwrap();
    let pricer = CmsMarginalPricer::LinearTsr(CmsLinearTsr {
        vol_reference: today,
        vol_clock: &dc,
        mean_reversion: c(0.02),
        smile_forward: None,
        bounds: cfg.bounds,
        quadrature_order: 32,
    });
    let value = QuantoRateAdjustment::new(c(0.12), J::new(0.4, 1))
        .unwrap()
        .price_cms_coupon(
            &template,
            1e6,
            J::new(0., 0),
            c(0.01),
            &m,
            &curve,
            &dc,
            SwapValuationDates::at(today),
            pricer,
            |_| {
                Ok(SwaptionVolQuote {
                    model: OptionletModel::Normal,
                    volatility: c(0.008),
                })
            },
        )
        .unwrap();
    let r = value.rate.unwrap();
    assert_eq!(r.val, 0.01);
    near(r.d1[0], value.quanto_forward.unwrap().val, 1e-15);
    near(r.d2[0][1], -0.12 * 0.008, 1e-16);
}

#[test]
fn cdi_range_uses_annual_yields_and_publication_status() {
    let today = ymd(2025, 1, 15);
    let index = Arc::new(RateIndex::cdi());
    let dc = index.day_counter();
    let curve = FlatForwardCurve::with_day_counter(today, 0.125_f64.ln_1p(), dc.clone());
    let history = IndexFixings::try_new(&index, vec![(today, 0.50)]).unwrap();
    let mut market = IndexMarket {
        as_of: today,
        history: &history,
        forward: &curve,
        curve_clock: dc,
        policy: FixingPolicy {
            basis: ql_curves::FixingBasis::PublicationDate,
            ..Default::default()
        },
    };
    let end = today.add_days(7);
    let coupon = DatedRangeAccrualCoupon::new(
        index.clone(),
        today,
        end,
        end,
        None,
        dc,
        1.,
        0,
        vec![ql_rates::RangeAccrualObservation {
            observation_date: today,
            fixing_date: today,
            weight: 1.,
        }],
        0.12,
        0.13,
        RangeAccrualPayoff::FloatingObservation {
            gearing: 1.,
            spread: 0.,
            base_spread: 0.,
        },
        DigitalValuationMethod::ExactDensity,
    )
    .unwrap();
    let price = |market: &IndexMarket<'_, FlatForwardCurve<f64>>| {
        coupon
            .cash(
                market,
                OptionletModel::Normal,
                today,
                dc,
                |_, _| unreachable!(),
            )
            .unwrap()
    };
    let pending = price(&market);
    near(pending.rate, 0.125, 1e-12);
    assert_eq!(
        (pending.known_observations, pending.future_observations),
        (0, 1)
    );
    assert!(!pending.observations[0].seasoned);
    market.as_of = index.publication_date(today).unwrap();
    let printed = price(&market);
    assert_eq!(printed.rate, 0.);
    assert_eq!(printed.known_observations, 1);
    assert!(printed.observations[0].seasoned);
}

#[test]
fn future_digital_keeps_the_unshifted_rate_gap_and_the_realized_spread_width() {
    let today = ymd(2025, 1, 15);
    let dc = DayCounter::Act365Fixed;
    let curve = FlatForwardCurve::new(today, 0.);
    let index = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let history = IndexFixings::empty(&index);
    let market = IndexMarket {
        as_of: today,
        history: &history,
        policy: Default::default(),
        forward: &curve,
        curve_clock: &dc,
    };
    let end = ymd(2026, 7, 15);
    let ibor = IborCoupon::resolve(
        index,
        ymd(2026, 1, 15),
        end,
        end,
        DayCounter::Act360,
        None,
        Default::default(),
    )
    .unwrap();
    let cash = |strike, spread, method, model, std_dev| {
        let spec = DigitalCouponSpec {
            call: Some(DigitalOptionLeg {
                strike,
                position: DigitalPosition::Long,
                include_atm: false,
                payoff: DigitalPayoffKind::CashOrNothing(1.),
            }),
            put: None,
            naked_option: true,
            method,
        };
        DatedDigitalIborCoupon::new(ibor.clone(), 1., 1., spread, None, spec)
            .unwrap()
            .cash(&market, model, today, &dc, |day, _| {
                Ok(std_dev / dc.year_fraction(today, day, None, None).sqrt())
            })
            .unwrap()
            .rate
    };
    let shifted = OptionletModel::ShiftedLognormal { shift: 1e16 };
    let p = cash(
        -1.,
        0.,
        DigitalValuationMethod::ExactDensity,
        shifted,
        1e-16,
    );
    near(p, 0.8413447460685429, 2e-15);
    let replication = CallSpreadReplication::central(3e-16).unwrap();
    let p = cash(
        1.,
        1_f64.next_up(),
        DigitalValuationMethod::CallSpread(replication),
        OptionletModel::Normal,
        0.,
    );
    assert_eq!(p, 1.);
}

#[test]
fn deterministic_digitals_respect_strike_inclusion_and_reject_collapsed_spreads() {
    let today = ymd(2025, 1, 15);
    let dc = DayCounter::Act365Fixed;
    let curve = FlatForwardCurve::new(today, 0.);
    let index = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let history = IndexFixings::empty(&index);
    let market = IndexMarket {
        as_of: today,
        history: &history,
        policy: Default::default(),
        forward: &curve,
        curve_clock: &dc,
    };
    let start = ymd(2026, 1, 15);
    let end = ymd(2026, 7, 15);
    let ibor = IborCoupon::resolve(
        index,
        start,
        end,
        end,
        DayCounter::Act360,
        None,
        Default::default(),
    )
    .unwrap();
    let cash = |include_atm, method| {
        let spec = DigitalCouponSpec {
            call: Some(DigitalOptionLeg {
                strike: 0.05,
                position: DigitalPosition::Long,
                include_atm,
                payoff: DigitalPayoffKind::CashOrNothing(0.02),
            }),
            put: None,
            naked_option: true,
            method,
        };
        DatedDigitalIborCoupon::new(ibor.clone(), 1., -1., 0.05, None, spec)
            .unwrap()
            .cash(&market, OptionletModel::Normal, today, &dc, |_, _| Ok(0.))
    };
    assert_eq!(
        cash(false, DigitalValuationMethod::ExactDensity)
            .unwrap()
            .rate,
        0.
    );
    assert_eq!(
        cash(true, DigitalValuationMethod::ExactDensity)
            .unwrap()
            .rate,
        0.02
    );
    assert!(matches!(
        cash(
            true,
            DigitalValuationMethod::CallSpread(CallSpreadReplication::central(1e-30).unwrap())
        ),
        Err(ql_rates::StructuredCouponError::InvalidReplication)
    ));
}

#[test]
fn range_accrual_coupon_handles_ibor_and_rfr_seasoned_fixings_partition_and_ad() {
    let as_of = ymd(2025, 4, 15);
    let dc = DayCounter::Act365Fixed;
    let curve = FlatForwardCurve::new(as_of, 0.035_f64);

    // 1. Seasoned + future observations on SOFR (overnight RFR index):
    let sofr = Arc::new(RateIndex::sofr());
    let cal = Arc::new(sofr.fixing_calendar().clone());
    let start = ymd(2025, 1, 15);
    let end = ymd(2025, 7, 15);
    let obs_sched = ScheduleBuilder::new(start, end, Period::Months(1), cal)
        .rule(DateGenerationRule::Forward)
        .convention(BusinessDayConvention::ModifiedFollowing)
        .termination_convention(BusinessDayConvention::ModifiedFollowing)
        .try_build()
        .unwrap();

    // Interior dates: Feb, Mar, Apr (<= as_of: 3 seasoned!) and May, Jun (> as_of: 2 future!)
    let probe = DatedRangeAccrualCoupon::from_schedule(
        sofr.clone(),
        start,
        end,
        end,
        None,
        &DayCounter::Act360,
        1_000_000.0,
        0,
        &obs_sched,
        RangeObservationWindow::InteriorOnly,
        0.025,
        0.045,
        RangeAccrualPayoff::FixedRate {
            accrual_rate: 0.05,
            spread: 0.002,
        },
        DigitalValuationMethod::CallSpread(
            CallSpreadReplication::new(CallSpreadKind::Central, 2e-4).unwrap(),
        ),
    )
    .unwrap();
    assert_eq!(probe.observations().len(), 5);

    // Populate historical fixings for the 3 past/today observations: 2 inside [2.5%, 4.5%], 1 outside (5.1%).
    let hist_pairs: Vec<(Date, f64)> = probe
        .observations()
        .iter()
        .filter(|o| o.fixing_date <= as_of)
        .enumerate()
        .map(|(i, o)| (o.fixing_date, if i == 1 { 0.051 } else { 0.034 }))
        .collect();
    assert_eq!(hist_pairs.len(), 3);
    let sofr_hist = IndexFixings::try_new(&sofr, hist_pairs).unwrap();
    let sofr_mkt = IndexMarket {
        as_of,
        history: &sofr_hist,
        policy: FixingPolicy::default(),
        forward: &curve,
        curve_clock: &dc,
    };

    // With smile skew sigma(K) = 0.008 - 0.05*(K - 0.035):
    let val = probe
        .price(
            &sofr_mkt,
            &curve,
            &dc,
            SwapValuationDates::at(as_of),
            OptionletModel::Normal,
            as_of,
            &dc,
            |_, k| Ok(0.008 - 0.05 * (k - 0.035)),
        )
        .unwrap();
    let cash = val.cash.unwrap();
    assert_eq!(cash.known_observations, 3);
    assert_eq!(cash.future_observations, 2);
    near(cash.observations[0].in_range_probability, 1.0, 1e-15);
    near(cash.observations[1].in_range_probability, 0.0, 1e-15);
    near(cash.observations[2].in_range_probability, 1.0, 1e-15);
    assert!(
        cash.observations[3].in_range_probability > 0.7
            && cash.observations[3].in_range_probability < 1.0
    );

    // 2. Partition additivity on future IBOR range accrual (`FloatingObservation` & `FixedRate`):
    let euribor3m = Arc::new(RateIndex::euribor(Period::Months(3)).unwrap());
    let e_cal = Arc::new(euribor3m.fixing_calendar().clone());
    let f_start = ymd(2026, 1, 15);
    let f_end = ymd(2026, 7, 15);
    let f_sched = ScheduleBuilder::new(f_start, f_end, Period::Months(1), e_cal)
        .rule(DateGenerationRule::Forward)
        .convention(BusinessDayConvention::ModifiedFollowing)
        .termination_convention(BusinessDayConvention::ModifiedFollowing)
        .try_build()
        .unwrap();
    let e_hist = IndexFixings::empty(&euribor3m);
    let e_mkt = IndexMarket {
        as_of,
        history: &e_hist,
        policy: FixingPolicy::default(),
        forward: &curve,
        curve_clock: &dc,
    };

    let make_corridor = |lo: f64, hi: f64| {
        DatedRangeAccrualCoupon::from_schedule(
            euribor3m.clone(),
            f_start,
            f_end,
            f_end,
            None,
            &DayCounter::Act360,
            1e6,
            2,
            &f_sched,
            RangeObservationWindow::StartToBeforeEnd,
            lo,
            hi,
            RangeAccrualPayoff::FloatingObservation {
                gearing: 1.2,
                spread: 0.003,
                base_spread: 0.0,
            },
            DigitalValuationMethod::ExactDensity,
        )
        .unwrap()
    };
    let c_left = make_corridor(0.015, 0.035)
        .cash(&e_mkt, OptionletModel::Normal, as_of, &dc, |_, _| Ok(0.009))
        .unwrap();
    let c_right = make_corridor(0.035, 0.055)
        .cash(&e_mkt, OptionletModel::Normal, as_of, &dc, |_, _| Ok(0.009))
        .unwrap();
    let c_union = make_corridor(0.015, 0.055)
        .cash(&e_mkt, OptionletModel::Normal, as_of, &dc, |_, _| Ok(0.009))
        .unwrap();
    near(
        c_left.expected_in_range_fraction + c_right.expected_in_range_fraction,
        c_union.expected_in_range_fraction,
        1e-14,
    );
    near(c_left.rate + c_right.rate, c_union.rate, 1e-14);

    // Both thresholds are above the forward. Inconsistent strike volatilities
    // cannot make the upper exceedance more probable than the lower one.
    let crossed =
        make_corridor(0.05, 0.06).cash(&e_mkt, OptionletModel::Normal, as_of, &dc, |_, k| {
            Ok(if k < 0.055 { 1e-4 } else { 0.20 })
        });
    assert!(matches!(
        crossed,
        Err(ql_rates::StructuredCouponError::InvalidReplication)
    ));
    // Ordered digital tails can still imply a conditional fixing outside the corridor.
    for (low, high) in [(0.04, 0.01), (0.01, 0.04)] {
        let out_of_bounds =
            make_corridor(0.025, 0.045).cash(&e_mkt, OptionletModel::Normal, as_of, &dc, |_, k| {
                Ok(if k < 0.035 { low } else { high })
            });
        assert!(matches!(
            out_of_bounds,
            Err(ql_rates::StructuredCouponError::InvalidReplication)
        ));
    }

    // Wide bounds [-0.5, +0.5] recover 100% accrual probability:
    let c_wide = make_corridor(-0.5, 0.5)
        .cash(&e_mkt, OptionletModel::Normal, as_of, &dc, |_, _| Ok(0.009))
        .unwrap();
    near(c_wide.expected_in_range_fraction, 1.0, 1e-14);

    // 3. Dual AD sensitivity wrt forward curve rate & vol:
    let eval_ra_dual = |[r, sig]: [Dual<2>; 2]| {
        let c_d = FlatForwardCurve::new(as_of, r);
        let m_d = IndexMarket {
            as_of,
            history: &e_hist,
            policy: FixingPolicy::default(),
            forward: &c_d,
            curve_clock: &dc,
        };
        let ra = DatedRangeAccrualCoupon::from_schedule(
            euribor3m.clone(),
            f_start,
            f_end,
            f_end,
            None,
            &DayCounter::Act360,
            1e6,
            2,
            &f_sched,
            RangeObservationWindow::StartToBeforeEnd,
            Dual::from_value(0.025),
            Dual::from_value(0.045),
            RangeAccrualPayoff::PeriodFloater {
                gearing: Dual::from_value(1.0),
                spread: Dual::from_value(0.001),
            },
            DigitalValuationMethod::CallSpread(CallSpreadReplication::central(2e-4).unwrap()),
        )
        .unwrap();
        ra.price(
            &m_d,
            &c_d,
            &dc,
            SwapValuationDates::at(as_of),
            OptionletModel::Normal,
            as_of,
            &dc,
            |_, _| Ok(sig),
        )
        .unwrap()
        .npv
    };
    let ra_ad = eval_ra_dual([Dual::variable(0.035, 0), Dual::variable(0.009, 1)]);
    let eps = 1e-7;
    let r_p = eval_ra_dual([Dual::from_value(0.035 + eps), Dual::from_value(0.009)]).val;
    let r_m = eval_ra_dual([Dual::from_value(0.035 - eps), Dual::from_value(0.009)]).val;
    let v_p = eval_ra_dual([Dual::from_value(0.035), Dual::from_value(0.009 + eps)]).val;
    let v_m = eval_ra_dual([Dual::from_value(0.035), Dual::from_value(0.009 - eps)]).val;
    near(ra_ad.d[0], (r_p - r_m) / (2.0 * eps), 1e-3);
    near(ra_ad.d[1], (v_p - v_m) / (2.0 * eps), 1e-3);
}

#[test]
fn quanto_rate_adjustment_matches_cpp_quantlib_oracle_sign_cms_and_dual2_ad() {
    let today = ymd(2025, 1, 15);
    let dc = DayCounter::Act365Fixed;
    let for_curve = FlatForwardCurve::new(today, 0.04_f64);
    let dom_curve = FlatForwardCurve::new(today, 0.025_f64);
    let euribor6m = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let fixings = IndexFixings::empty(&euribor6m);
    let for_mkt = IndexMarket {
        as_of: today,
        history: &fixings,
        policy: FixingPolicy::default(),
        forward: &for_curve,
        curve_clock: &dc,
    };

    let start = ymd(2026, 1, 17);
    let end = ymd(2026, 7, 17);
    let ibor = IborCoupon::resolve(
        euribor6m.clone(),
        start,
        end,
        end,
        DayCounter::Act360,
        Some((start, end)),
        IborCouponConvention {
            fixing_days: Some(2),
            fixing_convention: BusinessDayConvention::Preceding,
            in_arrears: false,
            forecast: IborCouponForecast::AtPar,
        },
    )
    .unwrap();
    let model = OptionletModel::ShiftedLognormal { shift: 0.01 };

    // 1. Exact 15-digit match against compiled C++ QuantLib 2bcbddf `BlackIborQuantoCouponPricer`
    // (which uses ForeignPerDomestic FX convention):
    let q_for_dom = QuantoRateAdjustment::new(0.12, 0.35)
        .unwrap()
        .with_fx_convention(QuantoFxConvention::ForeignPerDomestic);
    let ql_res = q_for_dom
        .price_ibor_coupon(
            &ibor,
            1_000_000.0,
            1.5,
            0.005,
            None,
            None,
            &for_mkt,
            &dom_curve,
            &dc,
            SwapValuationDates::at(today),
            model,
            today,
            &dc,
            |_, _| Ok(0.25),
        )
        .unwrap();
    near(ql_res.rate.unwrap(), 0.06555146798976964, 1e-14);
    near(ql_res.npv, 31743.70246675438, 1e-9);

    // 2. Standard DomesticPerForeign convention has negative drift -rho * sigma_fx * sigma_rate:
    let q_dom_for = QuantoRateAdjustment::new(0.12, 0.35).unwrap();
    near(q_dom_for.drift_rate(0.25), -0.35 * 0.12 * 0.25, 1e-16);
    let std_res = q_dom_for
        .price_ibor_coupon(
            &ibor,
            1_000_000.0,
            1.5,
            0.005,
            None,
            None,
            &for_mkt,
            &dom_curve,
            &dc,
            SwapValuationDates::at(today),
            model,
            today,
            &dc,
            |_, _| Ok(0.25),
        )
        .unwrap();
    assert!(std_res.quanto_forward.unwrap() < std_res.unadjusted_forward.unwrap());

    // Opposite-sign correlation under ForeignPerDomestic is identical to DomesticPerForeign:
    let q_neg = QuantoRateAdjustment::new(0.12, -0.35)
        .unwrap()
        .with_fx_convention(QuantoFxConvention::ForeignPerDomestic);
    let neg_res = q_neg
        .price_ibor_coupon(
            &ibor,
            1_000_000.0,
            1.5,
            0.005,
            None,
            None,
            &for_mkt,
            &dom_curve,
            &dc,
            SwapValuationDates::at(today),
            model,
            today,
            &dc,
            |_, _| Ok(0.25),
        )
        .unwrap();
    near(std_res.npv, neg_res.npv, 1e-12);

    // 3. Quanto CMS coupon in domestic currency:
    let cal = Arc::new(euribor6m.fixing_calendar().clone());
    let swap_idx = DatedSwapIndex::new(
        DatedSwapIndexTerms {
            family_name: "EUR-CMS-5Y".to_string(),
            tenor: Period::Years(5),
            fixing_days: 2,
            fixing_calendar: cal,
            fixed_leg_tenor: Period::Years(1),
            fixed_leg_convention: BusinessDayConvention::ModifiedFollowing,
            fixed_leg_clock: DayCounter::Thirty360(Thirty360Convention::BondBasis),
            ibor_index: euribor6m,
            forecast: IborCouponForecast::Indexed,
        },
        Vec::new(),
    )
    .unwrap();
    let cms_cpn = DatedCmsCoupon::new(
        &swap_idx,
        DatedCmsTerms {
            start: ymd(2026, 1, 19),
            end: ymd(2027, 1, 19),
            payment: ymd(2027, 1, 19),
            reference_period: None,
            ex_coupon: None,
            day_counter: DayCounter::Thirty360(Thirty360Convention::BondBasis),
            fixing_days: 2,
            fixing_convention: BusinessDayConvention::Preceding,
            in_arrears: false,
            notional: 1_000_000.0,
            gearing: 1.0,
            spread: 0.0,
            payoff: CmsPayoff::Covered(DatedCapFloorStrike::Cap(0.05)),
        },
    )
    .unwrap();
    let for_swap_mkt = DatedSwapIndexMarket {
        index: &swap_idx,
        ibor: IndexMarket {
            as_of: today,
            history: &fixings,
            policy: FixingPolicy::default(),
            forward: &for_curve,
            curve_clock: &dc,
        },
        discount: &for_curve,
        discount_clock: &dc,
        today: TodayFixing::UseIfKnown,
    };
    let tsr = CmsMarginalPricer::LinearTsr(CmsLinearTsr {
        vol_reference: today,
        vol_clock: &dc,
        mean_reversion: 0.02,
        smile_forward: None,
        bounds: CmsRateBounds {
            lower: 0.0005,
            upper: 0.25,
            outside: CmsWingPolicy::QuantLibRateBound,
        },
        quadrature_order: 24,
    });
    let quanto_cms = q_dom_for
        .price_cms_coupon(
            &cms_cpn,
            1_000_000.0,
            1.0,
            0.0,
            &for_swap_mkt,
            &dom_curve,
            &dc,
            SwapValuationDates::at(today),
            tsr,
            |_| {
                Ok(SwaptionVolQuote {
                    model: OptionletModel::Normal,
                    volatility: 0.0085,
                })
            },
        )
        .unwrap();
    assert!(quanto_cms.quanto_forward.unwrap() < quanto_cms.unadjusted_forward.unwrap());
    assert!(quanto_cms.npv > 0.0);

    // 4. Dual2 AD second-order sensitivities wrt (fx_vol, rho, rate_vol) on Bachelier & Black-76:
    let eval_quanto_d2 = |[fx_v, rho, rate_v]: [Dual2<3>; 3]| {
        let q = QuantoRateAdjustment::new(fx_v, rho).unwrap();
        let fc = FlatForwardCurve::new(today, Dual2::from_value(0.04));
        let domc = FlatForwardCurve::new(today, Dual2::from_value(0.025));
        let fm = IndexMarket {
            as_of: today,
            history: &fixings,
            policy: FixingPolicy::default(),
            forward: &fc,
            curve_clock: &dc,
        };
        q.price_ibor_coupon(
            &ibor,
            1e6,
            Dual2::from_value(1.5),
            Dual2::from_value(0.005),
            Some((DatedCapFloorStrike::Cap(Dual2::from_value(0.065)), true)),
            None,
            &fm,
            &domc,
            &dc,
            SwapValuationDates::at(today),
            OptionletModel::ShiftedLognormal {
                shift: Dual2::from_value(0.01),
            },
            today,
            &dc,
            |_, _| Ok(rate_v),
        )
        .unwrap()
        .npv
    };

    let base_params = [0.12, 0.35, 0.25];
    let d2 = eval_quanto_d2(std::array::from_fn(|i| Dual2::variable(base_params[i], i)));
    let h = 1e-5;
    for i in 0..3 {
        let mut p_up = base_params;
        let mut p_dn = base_params;
        p_up[i] += h;
        p_dn[i] -= h;
        let v_up = eval_quanto_d2(p_up.map(Dual2::from_value)).val;
        let v_dn = eval_quanto_d2(p_dn.map(Dual2::from_value)).val;
        near(d2.d1[i], (v_up - v_dn) / (2.0 * h), 1e-4);
        near(d2.d2[i][i], (v_up - 2.0 * d2.val + v_dn) / (h * h), 1e-1);
    }
}

fn future_range(
    bounds: [f64; 2],
    model: OptionletModel<Dual2<1>>,
    method: DigitalValuationMethod,
    lookup: impl FnMut(Date, Dual2<1>) -> Result<Dual2<1>, OptionletError>,
) -> Result<ql_rates::DatedRangeAccrualCash<Dual2<1>>, ql_rates::StructuredCouponError> {
    let c = Dual2::<1>::from_value;
    let today = ymd(2025, 1, 15);
    let fixing = ymd(2026, 1, 15);
    let end = ymd(2026, 7, 15);
    let index = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let history = IndexFixings::empty(&index);
    let dc = DayCounter::Act365Fixed;
    let curve = FlatForwardCurve::new(today, c(0.));
    let coupon = DatedRangeAccrualCoupon::new(
        index,
        fixing,
        end,
        end,
        None,
        &dc,
        1.,
        0,
        vec![ql_rates::RangeAccrualObservation {
            observation_date: fixing,
            fixing_date: fixing,
            weight: 1.,
        }],
        c(bounds[0]),
        c(bounds[1]),
        RangeAccrualPayoff::FloatingObservation {
            gearing: c(1.),
            spread: c(0.),
            base_spread: c(0.),
        },
        method,
    )?;
    coupon.cash(
        &IndexMarket {
            as_of: today,
            history: &history,
            forward: &curve,
            curve_clock: &dc,
            policy: FixingPolicy::default(),
        },
        model,
        today,
        &dc,
        lookup,
    )
}

#[test]
fn range_accrual_recovers_both_rare_tails_and_volatility_risk() {
    // 100-decimal Gaussian interval probabilities and first moments.
    let c = Dual2::<1>::from_value;
    let scale = Dual2::variable(1., 0);
    for (model, sigma) in [
        (OptionletModel::Normal, 1.),
        (OptionletModel::ShiftedLognormal { shift: c(1e16) }, 1e-16),
    ] {
        for sign in [-1., 1.] {
            let bounds = if sign < 0. { [-13., -12.] } else { [12., 13.] };
            let r = future_range(
                bounds,
                model,
                DigitalValuationMethod::ExactDensity,
                |_, _| Ok(scale * sigma),
            )
            .unwrap();
            let p = r.expected_in_range_fraction;
            let x = r.rate * sign;
            for (got, reference) in [
                (p.val, 1.7764759949132794e-33),
                (p.d1[0], 2.575_650_084_319_588e-31),
                (p.d2[0][0], 3.6574205201147944e-29),
                (x.val, 2.1463757368353033e-32),
                (x.d1[0], 3.1122428187042506e-30),
                (x.d2[0][0], 4.419810678205606e-28),
            ] {
                assert!(
                    (got / reference - 1.).abs() < 5e-12,
                    "{got:e} != {reference:e}"
                );
            }
        }
    }
}

#[test]
fn range_spread_keeps_quoted_strikes_in_order_when_using_put_parity() {
    let mut calls = Vec::new();
    let r = future_range(
        [-13., -12.],
        OptionletModel::Normal,
        DigitalValuationMethod::CallSpread(CallSpreadReplication::central(0.01).unwrap()),
        |_, k| {
            calls.push(k.val);
            Ok(Dual2::from_value(1.))
        },
    )
    .unwrap();
    assert_eq!(calls, [-13.005, -12.995, -12.005, -11.995, -13., -12.]);
    assert!((r.expected_in_range_fraction.val / 1.7775493716130012e-33 - 1.).abs() < 1e-11);
    assert!((r.rate.val / (-2.1476637884416097e-32) - 1.).abs() < 1e-11);
}

#[test]
fn narrow_corridors_retain_the_cash_and_the_signed_first_moment() {
    let c = Dual2::<1>::from_value;
    let width = 1e-20;
    let mass = width / std::f64::consts::TAU.sqrt();
    for (model, sigma) in [
        (OptionletModel::Normal, 1.),
        (OptionletModel::ShiftedLognormal { shift: c(1e16) }, 1e-16),
    ] {
        for bounds in [[0., width], [-width, 0.]] {
            let r = future_range(
                bounds,
                model,
                DigitalValuationMethod::ExactDensity,
                |_, _| Ok(Dual2::variable(1., 0) * sigma),
            )
            .unwrap();
            for (x, expected) in [
                (r.expected_in_range_fraction, mass),
                (r.rate, mass * (bounds[0] + bounds[1]) / 2.),
            ] {
                assert!((x.val / expected - 1.).abs() < 1e-13, "{x:?}");
                assert!((x.d1[0] / expected + 1.).abs() < 1e-13);
                assert!((x.d2[0][0] / expected - 2.).abs() < 1e-13);
            }
        }
    }
}

#[test]
fn narrow_corridor_has_independent_quote_sensitivities() {
    use ql_ad::Real;
    let bounds = [0.5, 0.50001];
    let c = Dual2::<1>::from_value;
    for model in [
        OptionletModel::Normal,
        OptionletModel::ShiftedLognormal { shift: c(1.) },
    ] {
        for slopes in [[1., 0.], [0., 1.], [1., -1.]] {
            let [sl, sh] = slopes.map(|d| c(1.) + Dual2::variable(0., 0) * d);
            let r = future_range(
                bounds,
                model,
                DigitalValuationMethod::ExactDensity,
                |_, k| Ok(if k.val == bounds[0] { sl } else { sh }),
            )
            .unwrap();
            // Write the asset digital directly in the shifted asset measure.
            let tails = |x: f64, s: Dual2<1>| match model {
                OptionletModel::Normal => {
                    let z = c(x) / s;
                    ((-z).norm_cdf(), s * z.norm_pdf())
                }
                OptionletModel::ShiftedLognormal { .. } => {
                    let z = c(x.ln_1p()) / s + s * 0.5;
                    let p = (-z).norm_cdf();
                    (p, (s - z).norm_cdf() - p)
                }
            };
            let (pl, al) = tails(bounds[0], sl);
            let (ph, ah) = tails(bounds[1], sh);
            for (v, w) in [(r.rate, al - ah), (r.expected_in_range_fraction, pl - ph)] {
                near(v.val, w.val, 1e-15);
                near(v.d1[0], w.d1[0], 1e-14);
                near(v.d2[0][0], w.d2[0][0], 1e-13);
            }
        }
    }
}

#[test]
fn floating_corridor_rejects_an_impossible_first_moment_even_in_the_wings() {
    // The upper digital is negligible, so the implied conditional mean is
    // phi(12) / Phi(-12) > 12.08, above the 12.01 upper strike.
    let result = future_range(
        [12., 12.01],
        OptionletModel::Normal,
        DigitalValuationMethod::ExactDensity,
        |_, k| Ok(Dual2::from_value(if k.val == 12. { 1. } else { 0.5 })),
    );
    assert!(matches!(
        result,
        Err(ql_rates::StructuredCouponError::InvalidReplication)
    ));
}

#[test]
fn narrow_in_the_money_digital_spreads_preserve_unit_cash_and_query_order() {
    let at = ymd(2025, 1, 1);
    let start = ymd(2025, 7, 1);
    let end = ymd(2026, 1, 1);
    let dc = DayCounter::Act365Fixed;
    let index = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let c = IborCoupon::resolve(
        index.clone(),
        start,
        end,
        end,
        DayCounter::Act360,
        None,
        Default::default(),
    )
    .unwrap();
    for (forward, expected) in [(0.03, 0.125), (0., 0.0625)] {
        let f = FlatForwardCurve::new(at, forward);
        let h = IndexFixings::empty(&index);
        let market = IndexMarket {
            as_of: at,
            policy: Default::default(),
            history: &h,
            forward: &f,
            curve_clock: &dc,
        };
        for call in [true, false] {
            let leg = DigitalOptionLeg {
                strike: 0.,
                position: DigitalPosition::Long,
                include_atm: false,
                payoff: DigitalPayoffKind::CashOrNothing(0.125),
            };
            let spec = DigitalCouponSpec {
                call: call.then_some(leg),
                put: (!call).then_some(leg),
                naked_option: true,
                method: DigitalValuationMethod::CallSpread(
                    CallSpreadReplication::central(2e-20).unwrap(),
                ),
            };
            let g = if call { 1. } else { -1. };
            let digital = DatedDigitalIborCoupon::new(c.clone(), 1., g, 0., None, spec).unwrap();
            let mut queries = vec![];
            let v = digital
                .cash(&market, OptionletModel::Normal, at, &dc, |_, k| {
                    queries.push(k);
                    Ok(1e-6)
                })
                .unwrap();
            assert_eq!(queries, vec![-1e-20, 1e-20]);
            assert_eq!(v.rate, expected);
        }
    }
}

#[test]
fn quanto_shifted_drift_preserves_the_unshifted_forward_and_correlation_risk() {
    type J = Dual2<1>;
    let c = J::from_value;
    let shift = 1e15;
    for rho in [0., 1e-14, -1e-14] {
        let q = QuantoRateAdjustment::new(c(0.1), J::new(rho, 0)).unwrap();
        let y = q
            .adjust_forward(
                c(0.03),
                c(0.02),
                0.5,
                OptionletModel::ShiftedLognormal { shift: c(shift) },
            )
            .unwrap();
        let d = -0.001 * rho;
        near(y.val, 0.03 + (0.03 + shift) * d.exp_m1(), 2e-17);
        near(y.d1[0], -0.001 * (0.03 + shift) * d.exp(), 1e-3);
        near(y.d2[0][0], 1e-6 * (0.03 + shift) * d.exp(), 1e-6);
    }
}

#[test]
fn quanto_covered_values_keep_small_fixed_bounds_on_both_gearing_signs() {
    let at = ymd(2025, 1, 1);
    let start = ymd(2025, 7, 1);
    let end = ymd(2026, 1, 1);
    let dc = DayCounter::Act365Fixed;
    let index = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let c = IborCoupon::resolve(
        index.clone(),
        start,
        end,
        end,
        DayCounter::Act360,
        None,
        Default::default(),
    )
    .unwrap();
    let f = FlatForwardCurve::new(at, 0.03);
    let h = IndexFixings::empty(&index);
    let m = IndexMarket {
        as_of: at,
        policy: Default::default(),
        history: &h,
        forward: &f,
        curve_clock: &dc,
    };
    let q = QuantoRateAdjustment::new(0.1, 0.).unwrap();
    for (gear, bounds) in [
        (1., DatedCapFloorStrike::Cap(1e-19)),
        (-1., DatedCapFloorStrike::Floor(-1e-19)),
    ] {
        let v = q
            .price_ibor_coupon(
                &c,
                1e18,
                gear,
                0.,
                Some((bounds, false)),
                None,
                &m,
                &f,
                &dc,
                SwapValuationDates::at(at),
                OptionletModel::Normal,
                at,
                &dc,
                |_, _| Ok(1e-8),
            )
            .unwrap();
        assert_eq!(v.rate, Some(gear * 1e-19));
        near(v.amount.unwrap(), gear * 0.1 * c.accrual_fraction(), 2e-17);
    }
    let flat = FlatForwardCurve::new(at, 0.);
    let v = q
        .price_ibor_coupon(
            &c,
            1e280,
            -1e50,
            1e-280,
            Some((DatedCapFloorStrike::Cap(0.), true)),
            None,
            &IndexMarket {
                forward: &flat,
                ..m
            },
            &flat,
            &dc,
            SwapValuationDates::at(at),
            OptionletModel::Normal,
            at,
            &dc,
            |_, _| Ok(0.),
        )
        .unwrap();
    near(v.amount.unwrap(), c.accrual_fraction(), 2e-16);
}

#[test]
fn a_large_digital_payment_retains_the_forty_sigma_normal_tail() {
    let start = ymd(2026, 7, 1);
    let end = ymd(2027, 1, 1);
    let dc = DayCounter::Act365Fixed;
    let index = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let c = IborCoupon::resolve(
        index.clone(),
        start,
        end,
        end,
        DayCounter::Act360,
        None,
        Default::default(),
    )
    .unwrap();
    let at = c.fixing_date().add_days(-365);
    let f = FlatForwardCurve::new(at, 0.);
    let h = IndexFixings::empty(&index);
    let m = IndexMarket {
        as_of: at,
        policy: Default::default(),
        history: &h,
        forward: &f,
        curve_clock: &dc,
    };
    for call in [true, false] {
        let leg = DigitalOptionLeg {
            strike: if call { 40. } else { -40. },
            position: DigitalPosition::Long,
            include_atm: false,
            payoff: DigitalPayoffKind::CashOrNothing(1e200),
        };
        let spec = DigitalCouponSpec {
            call: call.then_some(leg),
            put: (!call).then_some(leg),
            naked_option: true,
            method: DigitalValuationMethod::ExactDensity,
        };
        let rate = DatedDigitalIborCoupon::new(c.clone(), 1., 1., 0., None, spec)
            .unwrap()
            .cash(&m, OptionletModel::Normal, at, &dc, |_, _| Ok(1.))
            .unwrap()
            .rate;
        near(rate / 3.65589354091503e-150, 1., 2e-12);
    }
}

#[test]
fn tight_range_spreads_keep_the_probability_first_moment_and_volatility_risk() {
    let c = Dual2::<1>::from_value;
    for model in [
        OptionletModel::Normal,
        OptionletModel::ShiftedLognormal { shift: c(1.) },
    ] {
        for bounds in [[0., 0.001], [-0.001, -0.0005], [-0.0005, 0.001]] {
            let price = |method| {
                future_range(bounds, model, method, |_, _| Ok(Dual2::variable(0.01, 0))).unwrap()
            };
            let exact = price(DigitalValuationMethod::ExactDensity);
            let spread = price(DigitalValuationMethod::CallSpread(
                CallSpreadReplication::central(1e-18).unwrap(),
            ));
            for (v, w) in [
                (
                    spread.expected_in_range_fraction,
                    exact.expected_in_range_fraction,
                ),
                (spread.rate, exact.rate),
            ] {
                near(v.val, w.val, 1e-15);
                near(v.d1[0], w.d1[0], 1e-13);
                near(v.d2[0][0], w.d2[0][0], 2e-12);
            }
        }
    }
}

fn one_year_fixing() -> (IborCoupon, IndexFixings) {
    let index = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let history = IndexFixings::empty(&index);
    let end = ymd(2026, 7, 19);
    let coupon = IborCoupon::resolve(
        index,
        ymd(2026, 1, 19),
        end,
        end,
        DayCounter::Act360,
        None,
        Default::default(),
    )
    .unwrap();
    (coupon, history)
}

#[test]
fn crossed_smiles_reject_negative_and_oversized_digital_payments_and_restore_the_tape() {
    use ql_ad::{Real, TapeScope, TapeVar};
    let _guard = TapeScope::guard();
    let today = ymd(2025, 1, 15);
    let dc = DayCounter::Act365Fixed;
    let input = TapeScope::with_active(|t| t.input(0.032));
    let c = TapeVar::from_f64;
    let f = FlatForwardCurve::new(today, input);
    let (ibor, history) = one_year_fixing();
    let m = IndexMarket {
        as_of: today,
        history: &history,
        policy: Default::default(),
        forward: &f,
        curve_clock: &dc,
    };

    let spec = DigitalCouponSpec {
        call: Some(DigitalOptionLeg {
            strike: c(0.031),
            position: DigitalPosition::Long,
            include_atm: false,
            payoff: DigitalPayoffKind::CashOrNothing(c(0.03)),
        }),
        put: None,
        naked_option: true,
        method: DigitalValuationMethod::CallSpread(CallSpreadReplication::central(0.0001).unwrap()),
    };
    let digital = DatedDigitalIborCoupon::new(ibor, 1e6, c(1.), c(0.), None, spec).unwrap();
    for steep in [true, false] {
        let start = TapeScope::with_active(|t| t.len());
        let res = digital.cash(&m, OptionletModel::Normal, today, &dc, |_, k| {
            Ok(c(if (k.val() > 0.031) == steep {
                0.01
            } else {
                0.02
            }))
        });
        assert!(matches!(
            res,
            Err(ql_rates::StructuredCouponError::InvalidReplication)
        ));
        assert_eq!(start, TapeScope::with_active(|t| t.len()));
    }
}

#[test]
fn quanto_ibor_validates_collars_before_any_lookup() {
    let today = ymd(2025, 1, 15);
    let dc = DayCounter::Act365Fixed;
    let f = FlatForwardCurve::new(today, 0.032);
    let (ibor, history) = one_year_fixing();
    let m = IndexMarket {
        as_of: today,
        history: &history,
        policy: Default::default(),
        forward: &f,
        curve_clock: &dc,
    };

    let q = QuantoRateAdjustment::new(0.01, 0.2).unwrap();
    for (cap, floor) in [(0.01, 0.07), (f64::NAN, 0.), (0.04, f64::INFINITY)] {
        let res = q.price_ibor_coupon(
            &ibor,
            1e6,
            1.,
            0.,
            Some((DatedCapFloorStrike::Collar { cap, floor }, false)),
            None,
            &m,
            &f,
            &dc,
            SwapValuationDates::at(today),
            OptionletModel::Normal,
            today,
            &dc,
            |_, _| panic!("invalid terms"),
        );
        assert!(matches!(
            res,
            Err(ql_rates::StructuredCouponError::InvalidTerms)
        ));
    }
}
#[test]
fn geared_digitals_keep_the_signed_gap_when_both_index_strikes_round_to_the_fixing() {
    type J = Dual2<1>;
    let c = J::from_value;
    let today = ymd(2025, 1, 15);
    let dc = DayCounter::Act365Fixed;
    let curve = FlatForwardCurve::new(today, c(0.032));
    let (coupon, history) = one_year_fixing();
    let market = IndexMarket {
        as_of: today,
        history: &history,
        policy: Default::default(),
        forward: &curve,
        curve_clock: &dc,
    };

    let forward = coupon.value(&market, 1., c(1.), c(0.)).unwrap().fixing.val;
    let width = 1e-17;
    let exact = DigitalValuationMethod::ExactDensity;
    let central =
        DigitalValuationMethod::CallSpread(CallSpreadReplication::central(width).unwrap());
    for gear in [1., -1., 3., -3.] {
        let spread = -gear * forward;
        for call in [true, false] {
            let side = if call { 1. } else { -1. };
            let price = |method, vol, include_atm| {
                let leg = DigitalOptionLeg {
                    strike: c(0.),
                    position: DigitalPosition::Long,
                    include_atm,
                    payoff: DigitalPayoffKind::CashOrNothing(c(1.)),
                };
                let spec = DigitalCouponSpec {
                    call: call.then_some(leg),
                    put: (!call).then_some(leg),
                    naked_option: true,
                    method,
                };
                DatedDigitalIborCoupon::new(
                    coupon.clone(),
                    1.,
                    c(gear),
                    J::new(spread, 0),
                    None,
                    spec,
                )
                .unwrap()
                .cash(&market, OptionletModel::Normal, today, &dc, |_, _| {
                    Ok(c(vol))
                })
                .unwrap()
                .rate
            };
            let residual = gear.mul_add(forward, spread);
            if residual == 0. {
                for include in [true, false] {
                    assert_eq!(price(exact, 0., include).val, if include { 1. } else { 0. });
                }
                let p = price(central, 0., false);
                near(p.val, 0.5, 1e-15);
                near(p.d1[0] * width, side, 1e-15);
            }
            let scale = gear.abs() * width;
            let z = side * residual / scale;
            let p = price(exact, width, false);
            let density = (-z * z / 2.).exp() / std::f64::consts::TAU.sqrt();
            near(p.val, ql_math::norm_cdf(z), 2e-15);
            near(p.d1[0] * scale, side * density, 2e-15);
            near(p.d2[0][0] * scale * scale, -z * density, 3e-15);
        }
    }
}

#[test]
fn equal_strike_quanto_collar_keeps_the_unrounded_forward_gap() {
    let at = ymd(2025, 1, 15);
    let dc = DayCounter::Act365Fixed;
    let f = FlatForwardCurve::new(at, 0.032);
    let (coupon, h) = one_year_fixing();
    let m = IndexMarket {
        as_of: at,
        history: &h,
        policy: Default::default(),
        forward: &f,
        curve_clock: &dc,
    };
    let fwd = coupon.value(&m, 1., 1., 0.).unwrap().fixing;
    let q = QuantoRateAdjustment::new(0.1, 0.).unwrap();
    for g in [-1., 1.] {
        for sign in [-1., 1.] {
            let k = g * fwd;
            let v = q
                .price_ibor_coupon(
                    &coupon,
                    1e16,
                    g,
                    sign * 1e-18,
                    Some((DatedCapFloorStrike::Collar { cap: k, floor: k }, true)),
                    None,
                    &m,
                    &f,
                    &dc,
                    SwapValuationDates::at(at),
                    OptionletModel::Normal,
                    at,
                    &dc,
                    |_, _| Ok(0.01),
                )
                .unwrap();
            near(
                v.amount.unwrap(),
                sign * 0.01 * coupon.accrual_fraction(),
                2e-18,
            );
        }
    }
}

#[test]
fn quanto_ibor_known_shared_bound_skips_missing_fixings_only_for_covered_cash() {
    type J = Dual<2>;
    let c = J::from_value;
    let (coupon, h) = one_year_fixing();
    let at = coupon.fixing_date();
    let f = FlatForwardCurve::new(at, c(0.));
    let dc = DayCounter::Act365Fixed;
    let k = J::variable(0., 0);
    let q = QuantoRateAdjustment::new(c(0.1), c(0.)).unwrap();
    let price = |as_of, cap, naked| {
        let m = IndexMarket {
            as_of,
            history: &h,
            policy: Default::default(),
            forward: &f,
            curve_clock: &dc,
        };
        q.price_ibor_coupon(
            &coupon,
            1.,
            c(-1.5),
            J::variable(0., 1),
            Some((DatedCapFloorStrike::Collar { cap, floor: k }, naked)),
            None,
            &m,
            &f,
            &dc,
            SwapValuationDates::at(as_of),
            OptionletModel::Normal,
            at,
            &dc,
            |_, _| panic!("no remaining variance"),
        )
    };
    let late = at.add_days(1);
    let fixed = price(late, k, false).unwrap();
    assert!(fixed.unadjusted_forward.is_none() && fixed.quanto_forward.is_none());
    assert_eq!(fixed.rate.unwrap().d, [1., 0.]);
    assert!(price(late, k, true).is_err());
    assert!(price(late, c(0.), false).is_err());
    assert_eq!(price(at, k, true).unwrap().rate.unwrap().d, [-1., 1.]);
}
