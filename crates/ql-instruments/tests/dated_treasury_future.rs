use ql_ad::{Dual2, Real};
use ql_curves::{Compounding, FlatForwardCurve, InterestRate};
use ql_instruments::{
    DatedBondPrice::{Clean, Dirty},
    DatedFixedBond, DatedFixedCoupon, DatedPrincipal, DatedTreasuryFuture, TreasuryBondFunding,
    TreasuryDeliverable, TreasuryFutureError, TreasurySpot,
};
use ql_time::{Date, DayCounter, Frequency};

fn d(days: i32) -> Date {
    Date::from_days(days)
}
const DC: DayCounter = DayCounter::Act365Fixed;
fn note(id: u32, n: f64, k: f64, cf: f64, dates: &[i32]) -> TreasuryDeliverable {
    let coupon = |a, b, ex: Option<i32>| DatedFixedCoupon {
        accrual_start: d(a),
        accrual_end: d(b),
        reference_start: d(a),
        reference_end: d(b),
        payment_date: d(b),
        ex_coupon_date: ex.map(d),
        notional: n,
        rate: InterestRate::try_new(k, DC, Compounding::Simple).unwrap(),
    };
    TreasuryDeliverable {
        bond_id: id,
        conversion_factor: cf,
        delivery_dates: dates.iter().copied().map(d).collect(),
        bond: DatedFixedBond::try_new(
            d(-79),
            vec![coupon(-79, 105, Some(99)), coupon(105, 286, None)],
            vec![DatedPrincipal {
                payment_date: d(286),
                face_repaid: n,
                amount: n,
            }],
        )
        .unwrap(),
    }
}
fn market<'a, T: Real>(
    id: u32,
    p: TreasurySpot<'a, T>,
    repo: &'a FlatForwardCurve<T>,
    income: &'a FlatForwardCurve<T>,
) -> TreasuryBondFunding<'a, T> {
    TreasuryBondFunding {
        bond_id: id,
        spot: p,
        repo,
        repo_clock: &DC,
        income,
        income_clock: &DC,
    }
}
fn flat<T: Real>(r: T) -> FlatForwardCurve<T> {
    FlatForwardCurve::new(d(0), r)
}
fn close(x: f64, y: f64, eps: f64) {
    assert!((x - y).abs() <= eps, "{x:.16e} != {y:.16e} ({eps:e})");
}

#[test]
fn later_delivery_error_discards_earlier_delivery_risk() {
    use ql_ad::{TapeScope, TapeVar};
    let _guard = TapeScope::guard();
    let contract = DatedTreasuryFuture::new(
        d(0),
        100_000.,
        vec![
            note(1, 100., 0.04, 1., &[30]),
            note(2, 100., 0.04, 1., &[60]),
        ],
    )
    .unwrap();
    let quote = TapeScope::with_active(|t| t.input(101.));
    let curve = flat(TapeVar::from_f64(0.03));
    let late = FlatForwardCurve::new(d(1), TapeVar::from_f64(0.03));
    let spot = TreasurySpot::Quote(Dirty(TapeVar::from_f64(100.)));
    let markets = [
        market(1, spot, &curve, &curve),
        market(2, spot, &late, &curve),
    ];
    let before = TapeScope::with_active(|t| t.len());
    assert!(
        contract
            .evaluate(
                &markets,
                quote,
                &curve,
                &DC,
                d(0),
                DC,
                Compounding::Continuous
            )
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}

#[test]
fn three_distinct_quality_criteria_and_their_break_even_cash() {
    let futures = DatedTreasuryFuture::new(
        d(0),
        100000.,
        vec![
            note(91, 100., 0., 0.75, &[180]),
            note(8, 240., 0., 1.2, &[180]),
            note(42, 300., 0., 0.88, &[180]),
        ],
    )
    .unwrap();
    let (a, b, c, common) = (flat(0.02), flat(0.025), flat(0.055), flat(0.03));
    let markets = [
        market(91, TreasurySpot::Quote(Clean(73.81832651294488)), &a, &b),
        market(8, TreasurySpot::Quote(Dirty(118.05551196931872)), &b, &b),
        market(42, TreasurySpot::Quote(Clean(86.07345575031924)), &c, &b),
    ];
    let run = |q| {
        futures
            .evaluate(&markets, q, &common, &DC, d(0), DC, Compounding::Continuous)
            .unwrap()
    };
    let v = run(101.);
    assert_eq!(
        &v.rows.iter().map(|r| r.bond_id).collect::<Vec<_>>(),
        &[91, 8, 42],
    );
    assert_eq!(v.fair_rows, [0]);
    assert_eq!(v.min_net_basis_rows, [1]);
    assert_eq!(v.best_seller_pv_rows, [1]);
    assert_eq!(v.max_implied_repo_rows, [2]);
    close(v.fair_quote_100, 99.4, 4e-14);
    close(v.rows[1].invoice_cash, 121200., 3e-11);
    close(v.rows[1].gross_basis_100, -3.1444880306812735, 3e-14);
    close(v.rows[1].net_basis_100, -1.68, 6e-14);
    close(v.rows[1].seller_surplus_pv, 1655.3281595132614, 3e-11);
    close(v.rows[2].implied_repo.unwrap(), 0.06506343394376113, 2e-15);
    let at_fair = run(v.fair_quote_100);
    assert_eq!(at_fair.best_seller_pv_rows, [0]);
    close(at_fair.rows[0].seller_surplus_pv, 0., 4e-11);
    assert!(at_fair.rows[1..].iter().all(|r| r.seller_surplus_pv < 0.));
}

#[test]
fn issuer_spot_last_delivery_convention_and_post_detachment_income() {
    let (a, b) = (
        note(4, 100000., 0.04, 0.95, &[119]),
        note(5, 100000., 0.055, 0.9854, &[119]),
    );
    let contract = DatedTreasuryFuture::new(d(0), 100000., vec![a, b]).unwrap();
    let (i1, i2, r1, r2, z) = (
        flat(0.041),
        flat(0.078),
        flat(0.0361),
        flat(0.029),
        flat(0.03),
    );
    let result = contract
        .evaluate(
            &[
                market(4, TreasurySpot::Curve(&i1, &DC), &r1, &i1),
                market(5, TreasurySpot::Curve(&i2, &DC), &r2, &i2),
            ],
            100.25,
            &z,
            &DC,
            d(0),
            DC,
            Compounding::Continuous,
        )
        .unwrap();
    // Strata's static last-delivery convention, with a decimal rather than per-100 price.
    close(result.fair_quote_100 / 100., 0.9878627346751192, 6e-16);
    assert_eq!(result.fair_rows, [1]);
    let c = &result.rows[1];
    close(c.spot_clean_100, 98.15760932454258, 6e-14);
    close(c.implied_repo.unwrap(), 0.07411342885737271, 4e-15);
    close(
        c.implied_repo_with_income.unwrap(),
        0.07401716611821474,
        4e-15,
    );

    let dates = [92, 101, 119];
    let cal = DatedTreasuryFuture::new(
        d(0),
        100000.,
        vec![
            note(2, 100., 0., 0.85, &dates),
            note(88, 240., 0., 0.93, &dates),
            note(3, 300., 0.056, 1.09, &dates),
        ],
    )
    .unwrap();
    let (ra, rb, rc, inc) = (flat(0.06), flat(0.01), flat(0.038), flat(0.015));
    let result = cal
        .evaluate(
            &[
                market(2, TreasurySpot::Quote(Clean(85.)), &ra, &inc),
                market(88, TreasurySpot::Quote(Clean(101.45 * 0.93)), &rb, &inc),
                market(3, TreasurySpot::Quote(Clean(111.768)), &rc, &inc),
            ],
            100.25,
            &z,
            &DC,
            d(0),
            DC,
            Compounding::Continuous,
        )
        .unwrap();
    assert_eq!(result.fair_rows, [0]); // A early, versus B if delivery were constrained to the last day.
    close(result.fair_quote_100, 101.52382232565938, 8e-14);
    assert!(result.rows[2].adjusted_quote_100 > result.rows[5].adjusted_quote_100);
    let ex = &result.rows[7];
    assert_eq!(result.rows[6].retained_income_100, 0.);
    close(ex.delivery_accrued_100, -0.061369863013698636, 1e-14);
    close(
        ex.retained_income_100,
        (8.469041095890413 / 3.) * (-0.015_f64 * 105. / 365.).exp(),
        3e-14,
    );
    close(ex.adjusted_quote_100, 102.19735301061074, 4e-14);
    close(
        ex.invoice_cash,
        1000. * (100.25 * 1.09 + ex.delivery_accrued_100),
        3e-11,
    );
}

#[test]
fn distinguish_common_reporting_value_from_profit_at_different_delivery_dates() {
    let fut =
        DatedTreasuryFuture::new(d(0), 100000., vec![note(1, 240., 0., 1., &[92, 119])]).unwrap();
    let (repo, common) = (flat(-0.00013655138176092786), flat(0.03));
    let ms = [market(
        1,
        TreasurySpot::Quote(Clean(99.00340748325644)),
        &repo,
        &repo,
    )];
    let eval = |report| {
        fut.evaluate(&ms, 100., &common, &DC, report, DC, Compounding::Continuous)
            .unwrap()
    };
    let r = eval(d(0));
    let n = eval(d(20));
    assert_eq!(r.min_net_basis_rows, [1]);
    assert_eq!(r.fair_rows, [1]);
    assert_eq!(r.best_seller_pv_rows, [0]); // more cash on day 119, but less purchasing power
    for (i, pv) in [992.4668734686425, 991.2571216100187]
        .into_iter()
        .enumerate()
    {
        close(r.rows[i].seller_surplus_pv, pv, 4e-11);
        close(
            n.rows[i].seller_surplus_pv,
            pv * (0.03_f64 * 20. / 365.).exp(),
            4e-11,
        );
        assert_eq!(n.rows[i].net_basis_100, r.rows[i].net_basis_100);
    }
}

#[test]
fn tied_rows_keep_original_order_and_separate_risk_lanes_no_price_sentinel() {
    type J = Dual2<2>;
    let fut = DatedTreasuryFuture::new(
        d(0),
        100000.,
        vec![
            note(73, 240., 0., 1., &[92, 101]),
            note(5, 100., 0., 1., &[92, 101]),
        ],
    )
    .unwrap();
    let z = flat(J::from_value(0.));
    let c = flat(J::from_value(0.03));
    let run = |a, b| {
        fut.evaluate(
            &[
                market(73, TreasurySpot::Quote(Clean(J::variable(a, 0))), &z, &z),
                market(5, TreasurySpot::Quote(Clean(J::variable(b, 1))), &z, &z),
            ],
            J::from_value(101.),
            &c,
            &DC,
            d(0),
            DC,
            Compounding::Continuous,
        )
        .unwrap()
    };
    let r = run(100., 100.);
    assert_eq!(r.fair_rows, [0, 1, 2, 3]);
    assert_eq!(r.min_net_basis_rows, [0, 1, 2, 3]);
    assert_eq!(r.best_seller_pv_rows, [0, 2]);
    assert_eq!(r.max_implied_repo_rows, [0, 2]);
    for (i, x) in r.rows.iter().enumerate() {
        assert_eq!(x.invoice_cash.val, 101000.);
        assert_eq!(x.seller_delivery_cash.val, 1000.);
        assert_eq!(
            x.adjusted_quote_100.d1,
            if i < 2 { [1., 0.] } else { [0., 1.] }
        );
    }
    let h = run(240., 210.); // both adjusted decimals exceed 2; no guessed maximum.
    assert_eq!(h.fair_rows, [2, 3]);
    assert_eq!(h.fair_quote_100, 210.);
}

#[test]
fn unavailable_repo_keeps_all_cash_and_bad_inputs_are_not_ignored() {
    let issue = note(51, 100., 0., 1., &[92]);
    let try_issue = |x| DatedTreasuryFuture::new(d(0), 100000., vec![x]);
    let f = try_issue(issue.clone()).unwrap();
    let z = flat(0.);
    let m = [market(51, TreasurySpot::Quote(Clean(100.)), &z, &z)];
    let price = |q, comp| f.evaluate(&m, q, &z, &DC, d(0), DC, comp);
    let neg = price(-1., Compounding::Continuous).unwrap();
    assert_eq!(neg.rows[0].invoice_cash, -1000.);
    assert_eq!(neg.fair_quote_100, 100.);
    assert_eq!(neg.rows[0].implied_repo, None);
    assert_eq!(neg.rows[0].implied_repo_with_income, None);
    assert!(neg.max_implied_repo_rows.is_empty());
    let no_representable_simple_rate = price(1e-280, Compounding::Simple).unwrap();
    assert!(
        no_representable_simple_rate
            .max_implied_repo_rows
            .is_empty()
    );
    assert_eq!(
        no_representable_simple_rate.rows[0].implied_repo_with_income,
        None
    );

    assert_eq!(
        price(f64::NAN, Compounding::Continuous),
        Err(TreasuryFutureError::NonFinite)
    );
    assert!(price(-1., Compounding::Compounded(Frequency::NoFrequency)).is_err());
    let wrong = [market(3, TreasurySpot::Quote(Clean(100.)), &z, &z)];
    assert_eq!(
        f.evaluate(&wrong, 100., &z, &DC, d(0), DC, Compounding::Continuous),
        Err(TreasuryFutureError::WrongMarket)
    );
    for ds in [
        vec![],
        vec![d(-1)],
        vec![d(92), d(92)],
        vec![d(101), d(92)],
        vec![d(286)],
    ] {
        assert!(
            try_issue(TreasuryDeliverable {
                delivery_dates: ds,
                ..issue.clone()
            })
            .is_err()
        );
    }
    assert!(
        try_issue(TreasuryDeliverable {
            conversion_factor: 0.,
            ..issue.clone()
        })
        .is_err()
    );
    assert!(DatedTreasuryFuture::new(d(0), 100., vec![issue.clone(), issue.clone()]).is_err());
    let amortizing = DatedFixedBond::try_new(
        d(-79),
        vec![],
        vec![
            DatedPrincipal {
                payment_date: d(90),
                face_repaid: 10.,
                amount: 10.,
            },
            DatedPrincipal {
                payment_date: d(286),
                face_repaid: 230.,
                amount: 230.,
            },
        ],
    )
    .unwrap();
    assert!(
        try_issue(TreasuryDeliverable {
            bond: amortizing,
            ..issue
        })
        .is_err()
    );
}

#[test]
fn same_day_eligible_and_zero_year_fraction_keep_cash_without_an_annualized_repo() {
    // January 30 to 31, 1970 is also zero under 30E/360.
    let f = DatedTreasuryFuture::new(d(29), 100000., vec![note(1, 240., 0.06, 0.9, &[29, 30])])
        .unwrap();
    let z = flat(0.);
    let r = f
        .evaluate(
            &[market(1, TreasurySpot::Quote(Clean(90.)), &z, &z)],
            101.,
            &z,
            &DC,
            d(0),
            DayCounter::Thirty360Euro,
            Compounding::Continuous,
        )
        .unwrap();
    assert_eq!(r.rows.len(), 2);
    assert!(r.max_implied_repo_rows.is_empty());
    assert!(r.rows.iter().all(|x| x.implied_repo_with_income.is_none()));
    let today = &r.rows[0];
    assert_eq!(today.retained_income_100, 0.);
    close(today.adjusted_quote_100, 100., 2e-14);
    close(today.seller_surplus_pv, 900., 3e-11);
    close(today.invoice_cash, 1000. * (90.9 + 6. * 108. / 365.), 3e-11);
}

#[test]
fn off_market_surplus_carries_distinct_financing_quote_and_reporting_risks() {
    type J = Dual2<3>;
    let f = DatedTreasuryFuture::new(d(0), 100000., vec![note(1, 240., 0., 0.9, &[92])]).unwrap();
    let repo = flat(J::variable(0.01, 0));
    let common = flat(J::variable(0.03, 1));
    let q = J::variable(101., 2);
    let r = f
        .evaluate(
            &[market(
                1,
                TreasurySpot::Quote(Clean(J::from_value(90.))),
                &repo,
                &repo,
            )],
            q,
            &common,
            &DC,
            d(20),
            DC,
            Compounding::Continuous,
        )
        .unwrap();
    let g = r.rows[0].seller_surplus_pv;
    let tau = 92_f64 / 365.;
    let rt = 72_f64 / 365.;
    let df = (-0.03 * rt).exp();
    let repo_cost = 90. * (0.01 * tau).exp();
    let pv = 1000. * (101. * 0.9 - repo_cost) * df;
    close(g.val, pv, 3e-11);
    close(g.d1[0], -1000. * repo_cost * tau * df, 3e-11);
    close(g.d1[1], -pv * rt, 8e-12);
    close(g.d1[2], 900. * df, 2e-12);
    close(g.d2[0][1], 1000. * repo_cost * tau * df * rt, 2e-11);
    close(g.d2[1][2], -900. * df * rt, 2e-12);
}

#[test]
fn sub_ulp_retained_income_is_cash_and_negative_coupon_has_separate_repo_diagnostics() {
    // The tiny detached coupon cannot perturb a rounded outright near par.
    let z = flat(0.);
    let run = |k, spot| {
        DatedTreasuryFuture::new(d(0), 100000., vec![note(1, 240., k, 1., &[101])])
            .unwrap()
            .evaluate(
                &[market(1, TreasurySpot::Quote(spot), &z, &z)],
                100.,
                &z,
                &DC,
                d(0),
                DC,
                Compounding::Continuous,
            )
            .unwrap()
    };
    let r = run(1e-20, Dirty(100.));
    let x = &r.rows[0];
    assert_eq!(x.forward_clean_100, 100.);
    assert!(x.seller_surplus_pv > 0.);
    // The tiny negative accrued and positive coupon both belong in the short's residual.
    close(
        x.seller_surplus_pv,
        1000. * 1e-18 * (184. - 4.) / 365.,
        1e-30,
    );
    close(x.implied_repo.unwrap(), 1e-20 * 180. / 101., 1e-33);
    close(
        x.implied_repo_with_income.unwrap(),
        1e-20 * 180. / 101.,
        1e-33,
    );
    let r = run(1e-20, Clean(100.));
    close(
        r.rows[0].seller_surplus_pv,
        1000. * 1e-18 * 101. / 365.,
        1e-30,
    );
    close(r.rows[0].implied_repo.unwrap(), 1e-20, 1e-33);
    close(r.rows[0].implied_repo_with_income.unwrap(), 1e-20, 1e-33);
    let r = run(-0.02, Dirty(100.));
    assert!(r.rows[0].implied_repo.is_none());
    assert!(r.rows[0].implied_repo_with_income.unwrap().is_finite());
}

#[test]
fn issuer_purchase_and_retained_coupon_cancel_in_basis_and_repo() {
    // At zero yields, buying at the issuer curve and collecting the coupon
    // leaves exactly 100 of delivered principal, including tiny coupons.
    let z = flat(0.);
    for rate in [1e-20, 0.05] {
        let mut issue = note(1, 100., rate, 1., &[105]);
        issue.bond = DatedFixedBond::try_new(
            d(-79),
            vec![issue.bond.fixed_coupons()[0].clone()],
            issue.bond.principal_payments().to_vec(),
        )
        .unwrap();
        let contract = DatedTreasuryFuture::new(d(0), 100000., vec![issue]).unwrap();
        let result = contract
            .evaluate(
                &[market(1, TreasurySpot::Curve(&z, &DC), &z, &z)],
                100.,
                &z,
                &DC,
                d(0),
                DC,
                Compounding::Continuous,
            )
            .unwrap();
        let row = &result.rows[0];
        assert!(row.retained_income_100 > 0.);
        assert_eq!(row.seller_delivery_cash, 0.);
        assert_eq!(row.net_basis_100, 0.);
        assert_eq!(row.implied_repo, Some(0.));
        assert_eq!(row.implied_repo_with_income, Some(0.));
    }
}

#[test]
fn matching_accruals_do_not_erase_a_small_coupon_or_reverse_the_ctd() {
    use ql_instruments::{
        BondFuturesCtdBasketSpec, DeliverableBondBasketCandidateSpec,
        evaluate_bond_futures_ctd_and_basis as analyze,
    };
    let mut spec = BondFuturesCtdBasketSpec {
        futures_quoted_price_100: 100.,
        futures_notional_coupon_rate: 0.06,
        delivery_horizon_years: 0.25,
        financing_repo_rate: 0.,
        candidates: vec![DeliverableBondBasketCandidateSpec {
            bond_id: 1,
            clean_spot_price_100: 99.,
            accrued_interest_spot_100: 1.,
            accrued_interest_at_delivery_100: 1.,
            interim_coupon_before_delivery_100: 0.,
            interim_coupon_time_years: 0.125,
            remaining_maturity_at_delivery_years: 5.,
            annual_coupon_rate: 0.06,
            coupon_frequency_per_year: 2,
            spot_modified_duration: 4.5,
        }],
    };
    let cf = analyze(&spec).unwrap().ctd_conversion_factor;
    let clean = 100. * cf;
    spec.candidates[0].clean_spot_price_100 = clean;
    let coupon = 1e-20;
    spec.candidates.push(DeliverableBondBasketCandidateSpec {
        bond_id: 2,
        interim_coupon_before_delivery_100: coupon,
        ..spec.candidates[0]
    });
    let r = analyze(&spec).unwrap();
    assert_eq!(r.ctd_bond_id, 2);
    assert_eq!(r.ctd_net_basis_100, -coupon);
    close(
        r.ctd_implied_repo_rate,
        coupon / ((clean + 1.) * 0.25),
        1e-35,
    );
    spec.financing_repo_rate = 0.03;
    let financed = analyze(&spec).unwrap();
    assert_eq!(financed.ctd_implied_repo_rate, r.ctd_implied_repo_rate);
    close(
        financed.ctd_net_basis_100,
        (clean + 1.) * 0.03 * 0.25,
        1e-14,
    );
}

#[test]
fn repo_savings_and_breakeven_are_independent_of_cash_units() {
    use ql_instruments::{BondRepoCarrySpec, evaluate_bond_repo_carry_and_specialness};
    let rate = 0.03_f64;
    let special = rate.next_up() - rate;
    for face in [100., 1e150, 1e308] {
        let v = evaluate_bond_repo_carry_and_specialness(&BondRepoCarrySpec {
            face_value: face,
            initial_clean_price: 0.99 * face,
            initial_accrued_interest: 0.01 * face,
            terminal_accrued_interest: 0.01 * face,
            interim_coupon_paid: 0.02 * face,
            repo_term_days: 90,
            repo_haircut_fraction: 0.1,
            specific_repo_rate_act360: rate,
            general_collateral_repo_rate_act360: rate.next_up(),
            expected_terminal_clean_price: 0.99 * face,
            modified_duration: 5.,
        })
        .unwrap();
        close(
            v.specialness_financing_saving / face,
            0.9 * special * 0.25,
            1e-32,
        );
        close(
            v.breakeven_yield_widening_bps,
            1e4 * (0.02 - 0.9 * rate * 0.25) / 5.,
            1e-13,
        );
    }
}

#[test]
fn income_curve_must_cover_spot_before_any_cash_is_marked() {
    use ql_instruments::{DatedBondForwardError, ProjectedBondForwardError};
    let future =
        DatedTreasuryFuture::new(d(0), 100., vec![note(1, 100., 0.05, 1., &[30])]).unwrap();
    let curve = flat(0.);
    let late = FlatForwardCurve::new(d(1), 0.);
    for spot in [
        TreasurySpot::Quote(Clean(100.)),
        TreasurySpot::Curve(&curve, &DC),
    ] {
        assert_eq!(
            future.evaluate(
                &[market(1, spot, &curve, &late)],
                100.,
                &curve,
                &DC,
                d(0),
                DC,
                Compounding::Simple
            ),
            Err(TreasuryFutureError::Forward(
                ProjectedBondForwardError::Forward(DatedBondForwardError::InvalidDates)
            ))
        );
    }
}
