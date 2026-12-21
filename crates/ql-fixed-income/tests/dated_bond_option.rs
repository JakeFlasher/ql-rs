use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_curves::{Compounding, DiscountCurve, FlatForwardCurve, InterestRate};
use ql_fixed_income::{
    BondFutureDeliverable, BondOptionStrikeType, BondOptionVolQuote, DatedBondFutureOption,
    DatedBondOption, DatedBondOptionError, DatedBondTerms, DatedFixedBondSpec,
};
use ql_instruments::{DatedFixedBond, DatedFixedCoupon, DatedPrincipal, FixedRateBondSpec};
use ql_time::{BitsetCalendar, BusinessDayConvention, Date, DayCounter, Frequency};
use std::sync::Arc;

fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).unwrap()
}

fn close(actual: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{label}: got {actual:.16e}, expected {expected:.16e} (diff {:.3e} > tol {tol:.3e})",
        (actual - expected).abs()
    );
}

fn sample_bond_spec() -> DatedFixedBondSpec {
    let cal = Arc::new(BitsetCalendar::us_government_bond());
    DatedFixedBondSpec::from(FixedRateBondSpec::new(
        d(2025, 8, 15),
        d(2031, 8, 15),
        0.045,
        Frequency::Semiannual,
        100.0,
        cal,
        BusinessDayConvention::Following,
        DayCounter::ActActIsda,
    ))
}

#[test]
fn dated_bond_option_put_call_parity_and_clean_dirty_strike_equivalence() {
    let as_of = d(2026, 2, 18);
    let expiry = d(2026, 11, 16);
    let settlement = d(2026, 11, 18); // mid-coupon so settlement accrued interest > 0
    let curve_dc = DayCounter::Act365Fixed;
    let curve = DiscountCurve::new(
        as_of,
        vec![0.25, 0.75, 1.5, 3.0, 6.0],
        vec![0.990, 0.969, 0.938, 0.879, 0.772],
    );
    let spec = sample_bond_spec();
    let repo_spread = 0.0015;

    let vol_quotes = [
        BondOptionVolQuote::ForwardPriceBlack {
            vol: 0.065,
            shift: 0.0,
        },
        BondOptionVolQuote::ForwardPriceBlack {
            vol: 0.055,
            shift: 20.0,
        },
        BondOptionVolQuote::ForwardPriceNormal { vol: 6.2 },
        BondOptionVolQuote::ForwardYieldBlack { yield_vol: 0.22 },
        BondOptionVolQuote::ForwardYieldNormal { yield_vol: 0.0095 },
    ];

    let probe = DatedBondOption::try_from_spec(
        &spec,
        expiry,
        settlement,
        99.50,
        BondOptionStrikeType::CleanPrice,
        true,
        100.0,
    )
    .unwrap()
    .price(&curve, &curve_dc, vol_quotes[0], repo_spread)
    .unwrap();
    assert!(probe.settlement_accrued_per_100 > 1.0);
    close(
        probe.forward_macaulay_duration,
        probe.forward_modified_duration * (1.0 + 0.5 * probe.forward_yield),
        1e-14,
        "Macaulay vs Modified duration",
    );

    let k_clean = 98.75;
    let k_dirty = k_clean + probe.settlement_accrued_per_100;

    for (idx, &vq) in vol_quotes.iter().enumerate() {
        for &(strike, st_type) in &[
            (k_clean, BondOptionStrikeType::CleanPrice),
            (k_dirty, BondOptionStrikeType::DirtyPrice),
        ] {
            let call = DatedBondOption::try_from_spec(
                &spec, expiry, settlement, strike, st_type, true, 100.0,
            )
            .unwrap()
            .price(&curve, &curve_dc, vq, repo_spread)
            .unwrap();
            let put = DatedBondOption::try_from_spec(
                &spec, expiry, settlement, strike, st_type, false, 100.0,
            )
            .unwrap()
            .price(&curve, &curve_dc, vq, repo_spread)
            .unwrap();

            let expected_parity =
                call.settlement_discount_factor * (call.forward_clean_price - call.clean_strike);
            close(
                call.npv - put.npv,
                expected_parity,
                1e-12,
                &format!("put-call parity vol mode {idx} ({st_type:?})"),
            );
        }

        // Exact economic invariance: CleanPrice(K_clean) == DirtyPrice(K_clean + AI_settlement)
        let c_clean = DatedBondOption::try_from_spec(
            &spec,
            expiry,
            settlement,
            k_clean,
            BondOptionStrikeType::CleanPrice,
            true,
            250_000.0,
        )
        .unwrap()
        .price(&curve, &curve_dc, vq, repo_spread)
        .unwrap();
        let c_dirty = DatedBondOption::try_from_spec(
            &spec,
            expiry,
            settlement,
            k_dirty,
            BondOptionStrikeType::DirtyPrice,
            true,
            250_000.0,
        )
        .unwrap()
        .price(&curve, &curve_dc, vq, repo_spread)
        .unwrap();
        close(
            c_clean.npv,
            c_dirty.npv,
            1e-10,
            &format!("clean vs dirty strike invariance mode {idx}"),
        );
    }

    // Explicit coupon schedule & DatedFixedBond conversion match DatedFixedBondSpec
    let explicit_sched = [
        (d(2026, 8, 17), d(2027, 2, 15), d(2027, 2, 15), 2.5),
        (d(2027, 2, 15), d(2027, 8, 16), d(2027, 8, 16), 2.5),
        (d(2027, 8, 16), d(2028, 2, 15), d(2028, 2, 15), 2.5),
    ];
    let sched_opt = DatedBondOption::try_from_schedule(
        &explicit_sched,
        d(2028, 2, 15),
        100.0,
        DayCounter::Act365Fixed,
        Compounding::Compounded(Frequency::Semiannual),
        expiry,
        settlement,
        99.0,
        BondOptionStrikeType::CleanPrice,
        true,
        100.0,
    )
    .unwrap();
    let v_sched = sched_opt
        .price(&curve, &curve_dc, vol_quotes[2], 0.0)
        .unwrap();

    let rate = InterestRate::try_new(0.05, DayCounter::Act365Fixed, Compounding::Simple).unwrap();
    let dfb_coupons: Vec<DatedFixedCoupon> = explicit_sched
        .iter()
        .map(|&(s, e, p, cpn)| {
            let yf = DayCounter::Act365Fixed.year_fraction(s, e, Some(s), Some(e));
            DatedFixedCoupon {
                accrual_start: s,
                accrual_end: e,
                reference_start: s,
                reference_end: e,
                payment_date: p,
                ex_coupon_date: None,
                notional: cpn / (0.05 * yf),
                rate: rate.clone(),
            }
        })
        .collect();
    let dfb = DatedFixedBond::try_new(
        d(2026, 2, 15),
        dfb_coupons,
        vec![DatedPrincipal {
            payment_date: d(2028, 2, 15),
            face_repaid: 100.0,
            amount: 100.0,
        }],
    )
    .unwrap();
    let terms_dfb = DatedBondTerms::try_from_dated_fixed_bond(
        &dfb,
        as_of,
        DayCounter::Act365Fixed,
        Compounding::Compounded(Frequency::Semiannual),
    )
    .unwrap();
    let v_dfb = DatedBondOption::try_new(
        terms_dfb,
        expiry,
        settlement,
        99.0,
        BondOptionStrikeType::CleanPrice,
        true,
        100.0,
    )
    .unwrap()
    .price(&curve, &curve_dc, vol_quotes[2], 0.0)
    .unwrap();
    close(
        v_sched.npv,
        v_dfb.npv,
        1e-13,
        "explicit schedule vs DatedFixedBond",
    );
}

#[test]
fn ex_coupon_delivery_keeps_principal_and_signed_accrual() {
    let (bond, terms, ex) = ex_coupon_bond();
    let dc = DayCounter::Act365Fixed;
    let curve = FlatForwardCurve::new(ex.add_days(-2), 0.0);
    let vol = BondOptionVolQuote::ForwardPriceNormal { vol: 0.0 };
    for (date, dirty) in [
        (ex.add_days(-1), 105.0),
        (ex, 100.0),
        (ex.add_days(1), 100.0),
    ] {
        let accrued = bond.accrued_per_100(date).unwrap();
        let option = DatedBondOption::try_new(
            terms.clone(),
            date,
            date,
            100.0,
            BondOptionStrikeType::DirtyPrice,
            true,
            100.0,
        )
        .unwrap()
        .price(&curve, &dc, vol, 0.0)
        .unwrap();
        assert_eq!(option.forward_dirty_price, dirty);
        close(
            option.settlement_accrued_per_100,
            accrued,
            1e-13,
            "option accrual",
        );
        assert_eq!(option.npv, dirty - 100.0);

        let entry = BondFutureDeliverable::try_new(1, terms.clone(), 1.0).unwrap();
        let future = DatedBondFutureOption::try_new(vec![entry], date, date, 100.0, true, 100.0)
            .unwrap()
            .price(&curve, &dc, vol, 0.0)
            .unwrap();
        assert_eq!(future.ctd_forward_dirty_price, dirty);
        close(
            future.ctd_delivery_accrued_per_100,
            accrued,
            1e-13,
            "futures accrual",
        );
    }
    // The LGM coupon representation has no detachment date.
    assert!(
        ql_fixed_income::LgmCallableBondSpec::from_dated_bond_terms(&terms, 100.0, vec![]).is_err()
    );
}

fn ex_coupon_bond() -> (DatedFixedBond, DatedBondTerms, Date) {
    let start = d(2025, 1, 1);
    let maturity = start.add_days(365);
    let ex = maturity.add_days(-5);
    let dc = DayCounter::Act365Fixed;
    let coupons = [start, maturity].map(|end| DatedFixedCoupon {
        accrual_start: end.add_days(-365),
        accrual_end: end,
        reference_start: end.add_days(-365),
        reference_end: end,
        payment_date: end,
        ex_coupon_date: (end == maturity).then_some(ex),
        notional: 200.0,
        rate: InterestRate::try_new(0.05, dc.clone(), Compounding::Simple).unwrap(),
    });
    let bond = DatedFixedBond::try_new(
        coupons[0].accrual_start,
        coupons.into(),
        vec![DatedPrincipal {
            payment_date: maturity,
            face_repaid: 200.0,
            amount: 200.0,
        }],
    )
    .unwrap();
    let terms =
        DatedBondTerms::try_from_dated_fixed_bond(&bond, start, dc, Compounding::Continuous)
            .unwrap();
    (bond, terms, ex)
}

#[test]
fn repo_and_trs_own_income_by_detachment_and_discount_at_payment() {
    use ql_fixed_income::{
        BondCreditParams, BondRepoMarket, BondRepoRate, BondTrsFundingLeg, BondTrsFundingNotional,
        BondTrsFundingRate, BondTrsMarket, BondTrsPriceConvention, DatedBondRepo, DatedBondTrs,
        RepoPurchaseCash,
    };
    let (_, terms, ex) = ex_coupon_bond();
    let maturity = terms.redemption_date();
    let dc = DayCounter::Act365Fixed;
    let history = std::collections::BTreeMap::new();
    for (start, as_of, end, coupon) in [
        (ex.add_days(-1), ex.add_days(-1), ex, 5.0),
        (ex, ex, maturity, 0.0),
        (ex.add_days(-1), ex, ex.add_days(2), 5.0),
        (ex.add_days(-1), ex, ex, 5.0),
    ] {
        let curve = FlatForwardCurve::new(as_of, 0.04);
        let df = (-0.04 * (maturity - as_of) as f64 / 365.0).exp();
        let repo = DatedBondRepo::try_new(
            terms.clone(),
            start,
            end,
            1.0,
            RepoPurchaseCash::Explicit(100.0),
            BondRepoRate::Fixed(0.03),
            dc.clone(),
            true,
        )
        .unwrap();
        let v = repo
            .price_discounting(&BondRepoMarket {
                bond_discount_curve: &curve,
                bond_curve_dc: &dc,
                repo_discount_curve: &curve,
                repo_curve_dc: &dc,
                ois_discount_curve: None,
                floating_projection_curve: None,
                historical_rate_fixings: &history,
            })
            .unwrap();
        close(
            v.manufactured_coupons_pv,
            coupon * df,
            1e-13,
            "retained coupon",
        );
        close(
            v.forward_bond_dirty_price,
            100.0 * (-0.04 * (maturity - end) as f64 / 365.0).exp(),
            1e-12,
            "delivery principal",
        );
        if as_of == end {
            close(
                v.net_npv,
                coupon * df,
                1e-13,
                "unpaid claim after repo return",
            );
        }

        let funding = BondTrsFundingLeg::from_valuation_schedule(
            &[start, end],
            &[end],
            BondTrsFundingRate::Fixed { fixed_rate: 0.0 },
            0.0,
            1.0,
            dc.clone(),
            BondTrsFundingNotional::Fixed(100.0),
        )
        .unwrap();
        let trs = DatedBondTrs::try_new(
            terms.clone(),
            Arc::new(BitsetCalendar::null_calendar()),
            100.0,
            Some(ql_fixed_income::BondTrsPriceQuote::Dirty(100.0)),
            BondTrsPriceConvention::Dirty,
            vec![start, end],
            vec![end],
            false,
            false,
            funding,
        )
        .unwrap();
        let v = trs
            .price(&BondTrsMarket {
                bond_discount_curve: &curve,
                bond_curve_dc: &dc,
                bond_income_curve: None,
                funding_discount_curve: &curve,
                funding_discount_dc: &dc,
                funding_projection_curve: None,
                credit: BondCreditParams::default_free(),
                fx: None,
                historical_bond_prices: &history,
                historical_funding_fixings: &history,
            })
            .unwrap();
        let redemption = if end == maturity { 100.0 } else { 0.0 };
        close(
            v.bond_cashflows_npv,
            (coupon + redemption) * df,
            1e-12,
            "TRS pass-through",
        );
    }
}

#[test]
fn yield_vol_and_price_vol_agree_in_small_volatility_limit() {
    let as_of = d(2026, 2, 18);
    let expiry = d(2027, 2, 18);
    let settlement = d(2027, 2, 22);
    let dc = DayCounter::Act365Fixed;
    let curve = FlatForwardCurve::with_day_counter(as_of, 0.042, dc.clone());
    let spec = sample_bond_spec();

    // Inspect ATM forward quantities
    let probe = DatedBondOption::try_from_spec(
        &spec,
        expiry,
        settlement,
        100.0,
        BondOptionStrikeType::CleanPrice,
        true,
        100.0,
    )
    .unwrap()
    .price(
        &curve,
        &dc,
        BondOptionVolQuote::ForwardYieldNormal { yield_vol: 1e-4 },
        0.0,
    )
    .unwrap();

    let b_dirty = probe.forward_dirty_price;
    let ai = probe.settlement_accrued_per_100;
    let y_fwd = probe.forward_yield;
    let d_mod = probe.forward_modified_duration;

    // Small Black yield vol sigma_y = 1e-3 (0.1% relative yield vol)
    let sigma_y_black = 1e-3;
    let sigma_y_normal = y_fwd * sigma_y_black;
    let sigma_p_normal = d_mod * b_dirty * sigma_y_normal;
    let sigma_p_black = d_mod * y_fwd * sigma_y_black;

    for offset in [-0.02, 0.0, 0.02] {
        let strike_clean = (b_dirty - ai) + offset;
        let opt = DatedBondOption::try_from_spec(
            &spec,
            expiry,
            settlement,
            strike_clean,
            BondOptionStrikeType::CleanPrice,
            true,
            100.0,
        )
        .unwrap();

        let p_yb = opt
            .price(
                &curve,
                &dc,
                BondOptionVolQuote::ForwardYieldBlack {
                    yield_vol: sigma_y_black,
                },
                0.0,
            )
            .unwrap()
            .npv;
        let p_yn = opt
            .price(
                &curve,
                &dc,
                BondOptionVolQuote::ForwardYieldNormal {
                    yield_vol: sigma_y_normal,
                },
                0.0,
            )
            .unwrap()
            .npv;
        let p_pn = opt
            .price(
                &curve,
                &dc,
                BondOptionVolQuote::ForwardPriceNormal {
                    vol: sigma_p_normal,
                },
                0.0,
            )
            .unwrap()
            .npv;
        let p_pb = opt
            .price(
                &curve,
                &dc,
                BondOptionVolQuote::ForwardPriceBlack {
                    vol: sigma_p_black,
                    shift: 0.0,
                },
                0.0,
            )
            .unwrap()
            .npv;

        // ForwardYieldNormal == ForwardPriceNormal and ForwardYieldBlack == ForwardPriceBlack(shift=0) identically
        close(
            p_yn,
            p_pn,
            1e-15,
            "ForwardYieldNormal == ForwardPriceNormal",
        );
        close(p_yb, p_pb, 1e-15, "ForwardYieldBlack == ForwardPriceBlack");
        // At ATM, Black and Normal agree to O(sigma^3) < 1e-11; off-ATM, Hagan geometric-mean normal vol agrees to < 1e-10
        if offset == 0.0 {
            close(p_yb, p_yn, 1e-11, "ATM Black vs Normal small-vol agreement");
        } else {
            let k_dirty = strike_clean + ai;
            let p_hagan = opt
                .price(
                    &curve,
                    &dc,
                    BondOptionVolQuote::ForwardPriceNormal {
                        vol: (b_dirty * k_dirty).sqrt() * sigma_p_black,
                    },
                    0.0,
                )
                .unwrap()
                .npv;
            close(
                p_yb,
                p_hagan,
                1e-10,
                "Off-ATM Black vs Hagan Normal small-vol agreement",
            );
        }
    }
}

#[test]
fn bond_future_option_ctd_selection_regime_switch_and_put_call_parity() {
    let as_of = d(2026, 3, 2);
    let expiry = d(2026, 8, 21);
    let delivery = d(2026, 9, 30);
    let cal = Arc::new(BitsetCalendar::us_government_bond());
    let dc = DayCounter::Act365Fixed;

    // 3 deliverable bonds against standard 6%-yield conversion factors:
    // Bond 1: low coupon, short maturity (2033)
    // Bond 2: mid coupon, medium maturity (2036)
    // Bond 3: higher coupon, long maturity (2042)
    let make_bond = |id: u32, mat_year: i32, cpn: f64, cf: f64| {
        let spec = DatedFixedBondSpec::new(
            d(2025, 9, 30),
            d(mat_year, 9, 30),
            cpn,
            Frequency::Semiannual,
            100.0,
            cal.clone(),
            BusinessDayConvention::Following,
            dc.clone(),
        );
        BondFutureDeliverable::try_from_spec(id, &spec, cf).unwrap()
    };

    // Standard 6% semiannual par-yield conversion factors at delivery (7y, 10y, 16y remaining)
    let cf_calc = |n_years: f64, cpn: f64| -> f64 {
        let m = 2.0 * n_years;
        let y_half = 0.03;
        let ann = (1.0 - (1.0 + y_half).powf(-m)) / y_half;
        (0.5 * cpn) * ann + (1.0 + y_half).powf(-m)
    };
    let basket = vec![
        make_bond(101, 2033, 0.035, cf_calc(7.0, 0.035)),
        make_bond(102, 2036, 0.045, cf_calc(10.0, 0.045)),
        make_bond(103, 2042, 0.050, cf_calc(16.0, 0.050)),
    ];

    // Low yield (2.5% < 6%): shortest-duration bond (101) is CTD!
    // High yield (8.5% > 6%): longest-duration bond (103) is CTD!
    let low_curve = FlatForwardCurve::with_day_counter(as_of, 0.025, dc.clone());
    let high_curve = FlatForwardCurve::with_day_counter(as_of, 0.085, dc.clone());

    let call_low =
        DatedBondFutureOption::try_new(basket.clone(), delivery, expiry, 118.0, true, 100_000.0)
            .unwrap()
            .price(
                &low_curve,
                &dc,
                BondOptionVolQuote::ForwardPriceBlack {
                    vol: 0.07,
                    shift: 0.0,
                },
                0.0,
            )
            .unwrap();
    assert_eq!(call_low.ctd_bond_id, 101);

    let call_high =
        DatedBondFutureOption::try_new(basket.clone(), delivery, expiry, 85.0, true, 100_000.0)
            .unwrap()
            .price(
                &high_curve,
                &dc,
                BondOptionVolQuote::ForwardPriceBlack {
                    vol: 0.07,
                    shift: 0.0,
                },
                0.0,
            )
            .unwrap();
    assert_eq!(call_high.ctd_bond_id, 103);

    // Put-call parity across all 4 vol quote modes on DatedBondFutureOption
    let mid_curve = FlatForwardCurve::with_day_counter(as_of, 0.038, dc.clone());
    let strike_fut = 108.5;
    for vq in [
        BondOptionVolQuote::ForwardPriceBlack {
            vol: 0.065,
            shift: 10.0,
        },
        BondOptionVolQuote::ForwardPriceNormal { vol: 7.1 },
        BondOptionVolQuote::ForwardYieldBlack { yield_vol: 0.18 },
        BondOptionVolQuote::ForwardYieldNormal { yield_vol: 0.0080 },
    ] {
        let c = DatedBondFutureOption::try_new(
            basket.clone(),
            delivery,
            expiry,
            strike_fut,
            true,
            100_000.0,
        )
        .unwrap()
        .with_option_settlement_date(delivery)
        .unwrap()
        .price(&mid_curve, &dc, vq, 0.001)
        .unwrap();
        let p = DatedBondFutureOption::try_new(
            basket.clone(),
            delivery,
            expiry,
            strike_fut,
            false,
            100_000.0,
        )
        .unwrap()
        .with_option_settlement_date(delivery)
        .unwrap()
        .price(&mid_curve, &dc, vq, 0.001)
        .unwrap();

        let expected = 1_000.0 * c.option_discount_factor * (c.futures_forward_price - strike_fut);
        close(
            c.npv - p.npv,
            expected,
            1e-9,
            "DatedBondFutureOption put-call parity",
        );
    }

    // Ambiguous CTD tie detection when two deliverables share identical adjusted forward quote
    let tie_basket = vec![
        make_bond(1, 2033, 0.04, 0.90),
        make_bond(2, 2033, 0.04, 0.90),
    ];
    let tie_err = DatedBondFutureOption::try_new(tie_basket, delivery, expiry, 100.0, true, 100.0)
        .unwrap()
        .price(
            &mid_curve,
            &dc,
            BondOptionVolQuote::ForwardPriceNormal { vol: 5.0 },
            0.0,
        )
        .unwrap_err();
    assert_eq!(tie_err, DatedBondOptionError::AmbiguousCtdTie);
}

#[test]
fn bond_option_and_bond_future_option_dual_dual2_and_tapevar_greeks_match_fd_and_rollback() {
    let as_of = d(2026, 2, 18);
    let expiry = d(2026, 11, 16);
    let settlement = d(2026, 11, 18);
    let dc = DayCounter::Act365Fixed;
    let spec = sample_bond_spec();
    let times = vec![0.5, 1.0, 3.0, 6.0];
    let dfs = vec![0.979, 0.958, 0.878, 0.770];

    let k0 = 99.25;
    let yv0 = 0.20;
    let repo0 = 0.0020;
    let notional0 = 100_000.0;

    // 1. DatedBondOption under ForwardYieldBlack (exercises IFT forward-yield & duration lift!)
    let eval_opt = |k: f64, yv: f64, repo: f64, df2: f64| -> f64 {
        let c = DiscountCurve::new(as_of, times.clone(), vec![dfs[0], dfs[1], df2, dfs[3]]);
        DatedBondOption::try_from_spec(
            &spec,
            expiry,
            settlement,
            k,
            BondOptionStrikeType::CleanPrice,
            true,
            notional0,
        )
        .unwrap()
        .price(
            &c,
            &dc,
            BondOptionVolQuote::ForwardYieldBlack { yield_vol: yv },
            repo,
        )
        .unwrap()
        .npv
    };

    // Dual<1> wrt strike
    let d1_opt = DatedBondOption::try_from_spec(
        &spec,
        expiry,
        settlement,
        Dual::<1>::variable(k0, 0),
        BondOptionStrikeType::CleanPrice,
        true,
        Dual::from_value(notional0),
    )
    .unwrap()
    .price(
        &DiscountCurve::new(
            as_of,
            times.clone(),
            dfs.iter().copied().map(Dual::from_value).collect(),
        ),
        &dc,
        BondOptionVolQuote::ForwardYieldBlack {
            yield_vol: Dual::from_value(yv0),
        },
        Dual::from_value(repo0),
    )
    .unwrap();

    // Dual2<2> wrt (strike, yield_vol) and wrt (repo_spread, df2)
    let j_opt_ky = DatedBondOption::try_from_spec(
        &spec,
        expiry,
        settlement,
        Dual2::<2>::variable(k0, 0),
        BondOptionStrikeType::CleanPrice,
        true,
        Dual2::from_value(notional0),
    )
    .unwrap()
    .price(
        &DiscountCurve::new(
            as_of,
            times.clone(),
            dfs.iter().copied().map(Dual2::from_value).collect(),
        ),
        &dc,
        BondOptionVolQuote::ForwardYieldBlack {
            yield_vol: Dual2::<2>::variable(yv0, 1),
        },
        Dual2::from_value(repo0),
    )
    .unwrap();

    let j_opt_rd = DatedBondOption::try_from_spec(
        &spec,
        expiry,
        settlement,
        Dual2::from_value(k0),
        BondOptionStrikeType::CleanPrice,
        true,
        Dual2::from_value(notional0),
    )
    .unwrap()
    .price(
        &DiscountCurve::new(
            as_of,
            times.clone(),
            vec![
                Dual2::from_value(dfs[0]),
                Dual2::from_value(dfs[1]),
                Dual2::<2>::variable(dfs[2], 1),
                Dual2::from_value(dfs[3]),
            ],
        ),
        &dc,
        BondOptionVolQuote::ForwardYieldBlack {
            yield_vol: Dual2::from_value(yv0),
        },
        Dual2::<2>::variable(repo0, 0),
    )
    .unwrap();

    // TapeVar<f64> full 4x4 gradient + Hessian wrt [k, yv, repo, df2]
    let guard = TapeScope::guard_with_hessian();
    let tk = TapeScope::with_active(|t| t.input(k0));
    let tyv = TapeScope::with_active(|t| t.input(yv0));
    let trepo = TapeScope::with_active(|t| t.input(repo0));
    let tdf2 = TapeScope::with_active(|t| t.input(dfs[2]));
    let tv_opt = DatedBondOption::try_from_spec(
        &spec,
        expiry,
        settlement,
        tk,
        BondOptionStrikeType::CleanPrice,
        true,
        TapeVar::from_f64(notional0),
    )
    .unwrap()
    .price(
        &DiscountCurve::new(
            as_of,
            times.clone(),
            vec![
                TapeVar::from_f64(dfs[0]),
                TapeVar::from_f64(dfs[1]),
                tdf2,
                TapeVar::from_f64(dfs[3]),
            ],
        ),
        &dc,
        BondOptionVolQuote::ForwardYieldBlack { yield_vol: tyv },
        trepo,
    )
    .unwrap();
    let mut tape = guard.stop().unwrap();
    let (tv_val, tv_grad, tv_hess) =
        tape.value_grad_and_hessian(&tv_opt.npv, &[tk, tyv, trepo, tdf2]);
    tape.clear();

    close(
        d1_opt.npv.d[0],
        j_opt_ky.npv.d1[0],
        1e-11,
        "Dual vs Dual2 d/dK",
    );
    close(tv_val, j_opt_ky.npv.val, 1e-11, "TapeVar vs Dual2 primal");
    close(
        tv_grad[0],
        j_opt_ky.npv.d1[0],
        1e-10,
        "TapeVar vs Dual2 d/dK",
    );
    close(
        tv_grad[1],
        j_opt_ky.npv.d1[1],
        1e-10,
        "TapeVar vs Dual2 d/dyv",
    );
    close(
        tv_grad[2],
        j_opt_rd.npv.d1[0],
        1e-9,
        "TapeVar vs Dual2 d/drepo",
    );
    close(
        tv_grad[3],
        j_opt_rd.npv.d1[1],
        1e-9,
        "TapeVar vs Dual2 d/ddf2",
    );
    close(
        tv_hess[0][0],
        j_opt_ky.npv.d2[0][0],
        1e-9,
        "TapeVar vs Dual2 H[K,K]",
    );
    close(
        tv_hess[0][1],
        j_opt_ky.npv.d2[0][1],
        1e-9,
        "TapeVar vs Dual2 H[K,yv]",
    );
    close(
        tv_hess[1][1],
        j_opt_ky.npv.d2[1][1],
        1e-9,
        "TapeVar vs Dual2 H[yv,yv]",
    );
    close(
        tv_hess[2][2],
        j_opt_rd.npv.d2[0][0],
        1e-7,
        "TapeVar vs Dual2 H[repo,repo]",
    );
    close(
        tv_hess[2][3],
        j_opt_rd.npv.d2[0][1],
        1e-7,
        "TapeVar vs Dual2 H[repo,df2]",
    );
    close(
        tv_hess[3][3],
        j_opt_rd.npv.d2[1][1],
        1e-7,
        "TapeVar vs Dual2 H[df2,df2]",
    );

    let hk = 1e-4;
    let hk2 = 1e-2;
    let hyv = 1e-5;
    let hr = 1e-5;
    let hdf = 1e-5;
    close(
        tv_grad[0],
        (eval_opt(k0 + hk, yv0, repo0, dfs[2]) - eval_opt(k0 - hk, yv0, repo0, dfs[2]))
            / (2.0 * hk),
        1e-4,
        "d/dK vs FD",
    );
    close(
        tv_grad[1],
        (eval_opt(k0, yv0 + hyv, repo0, dfs[2]) - eval_opt(k0, yv0 - hyv, repo0, dfs[2]))
            / (2.0 * hyv),
        1e-3,
        "d/dyv vs FD",
    );
    close(
        tv_grad[2],
        (eval_opt(k0, yv0, repo0 + hr, dfs[2]) - eval_opt(k0, yv0, repo0 - hr, dfs[2]))
            / (2.0 * hr),
        5e-3,
        "d/drepo vs FD",
    );
    close(
        tv_grad[3],
        (eval_opt(k0, yv0, repo0, dfs[2] + hdf) - eval_opt(k0, yv0, repo0, dfs[2] - hdf))
            / (2.0 * hdf),
        5e-3,
        "d/ddf2 vs FD",
    );
    close(
        tv_hess[0][0],
        (eval_opt(k0 + hk2, yv0, repo0, dfs[2]) + eval_opt(k0 - hk2, yv0, repo0, dfs[2])
            - 2.0 * tv_val)
            / (hk2 * hk2),
        1e-3,
        "H[K,K] vs FD",
    );
    close(
        tv_hess[2][2],
        (eval_opt(k0, yv0, repo0 + hr, dfs[2]) + eval_opt(k0, yv0, repo0 - hr, dfs[2])
            - 2.0 * tv_val)
            / (hr * hr),
        0.5,
        "H[repo,repo] vs FD",
    );

    // 2. DatedBondFutureOption Dual2 & TapeVar Greeks vs central FD
    let cal = Arc::new(BitsetCalendar::us_government_bond());
    let b1 = BondFutureDeliverable::try_from_spec(
        1,
        &DatedFixedBondSpec::new(
            d(2025, 8, 15),
            d(2031, 8, 15),
            0.045,
            Frequency::Semiannual,
            100.0,
            cal.clone(),
            BusinessDayConvention::Following,
            dc.clone(),
        ),
        0.93,
    )
    .unwrap();
    let b2 = BondFutureDeliverable::try_from_spec(
        2,
        &DatedFixedBondSpec::new(
            d(2025, 8, 15),
            d(2034, 8, 15),
            0.055,
            Frequency::Semiannual,
            100.0,
            cal,
            BusinessDayConvention::Following,
            dc.clone(),
        ),
        0.97,
    )
    .unwrap();
    let basket = vec![b1, b2];
    let fk0 = 107.0;
    let fv0 = 0.06;

    let eval_fut_opt = |fk: f64, fv: f64| -> f64 {
        let c = DiscountCurve::new(as_of, times.clone(), dfs.clone());
        DatedBondFutureOption::try_new(basket.clone(), settlement, expiry, fk, false, 100_000.0)
            .unwrap()
            .price(
                &c,
                &dc,
                BondOptionVolQuote::ForwardPriceBlack {
                    vol: fv,
                    shift: 5.0,
                },
                0.0,
            )
            .unwrap()
            .npv
    };

    let j_fut = DatedBondFutureOption::try_new(
        basket.clone(),
        settlement,
        expiry,
        Dual2::<2>::variable(fk0, 0),
        false,
        Dual2::from_value(100_000.0),
    )
    .unwrap()
    .price(
        &DiscountCurve::new(
            as_of,
            times.clone(),
            dfs.iter().copied().map(Dual2::from_value).collect(),
        ),
        &dc,
        BondOptionVolQuote::ForwardPriceBlack {
            vol: Dual2::<2>::variable(fv0, 1),
            shift: Dual2::from_value(5.0),
        },
        Dual2::zero(),
    )
    .unwrap();

    close(
        j_fut.npv.d1[0],
        (eval_fut_opt(fk0 + hk, fv0) - eval_fut_opt(fk0 - hk, fv0)) / (2.0 * hk),
        1e-4,
        "BondFutureOption d/dK vs FD",
    );
    close(
        j_fut.npv.d1[1],
        (eval_fut_opt(fk0, fv0 + hyv) - eval_fut_opt(fk0, fv0 - hyv)) / (2.0 * hyv),
        1e-3,
        "BondFutureOption Vega vs FD",
    );
    close(
        j_fut.npv.d2[0][0],
        (eval_fut_opt(fk0 + hk2, fv0) + eval_fut_opt(fk0 - hk2, fv0) - 2.0 * j_fut.npv.val)
            / (hk2 * hk2),
        1e-3,
        "BondFutureOption Gamma vs FD",
    );

    // 3. TapeScope::rollback_on_err across error paths
    let guard = TapeScope::guard();
    let v = TapeScope::with_active(|t| t.input(100.0));
    let strike_v = v * 0.99;
    let neg_vol = -(v * 0.05);
    let pos_vol = v * 0.001;
    let bad_shift = -(v * 2.0);
    let repo_v = v * 0.00001;
    let tv_curve = DiscountCurve::new(as_of, times, dfs.iter().map(|&x| v * (x * 0.01)).collect());
    let valid_tv_opt = DatedBondOption::try_from_spec(
        &spec,
        expiry,
        settlement,
        v,
        BondOptionStrikeType::CleanPrice,
        true,
        v,
    )
    .unwrap();
    let ops_before = TapeScope::with_active(|t| t.ops.len());

    // Invalid settlement < expiry
    assert_eq!(
        DatedBondOption::try_from_spec(
            &spec,
            d(2026, 12, 1),
            d(2026, 11, 15),
            strike_v,
            BondOptionStrikeType::CleanPrice,
            true,
            v,
        )
        .unwrap_err(),
        DatedBondOptionError::InvalidDates
    );
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops_before);

    // Negative volatility during pricing (rolls back intermediate forward bond + yield ops!)
    assert_eq!(
        valid_tv_opt
            .price(
                &tv_curve,
                &dc,
                BondOptionVolQuote::ForwardPriceNormal { vol: neg_vol },
                repo_v,
            )
            .unwrap_err(),
        DatedBondOptionError::InvalidVolatility
    );
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops_before);

    // Non-positive shifted strike (rolls back intermediate forward bond + yield ops!)
    assert_eq!(
        valid_tv_opt
            .price(
                &tv_curve,
                &dc,
                BondOptionVolQuote::ForwardPriceBlack {
                    vol: pos_vol,
                    shift: bad_shift,
                },
                repo_v,
            )
            .unwrap_err(),
        DatedBondOptionError::InvalidStrikeOrShift
    );
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops_before);

    let mut tape = guard.stop().unwrap();
    tape.clear();
}
