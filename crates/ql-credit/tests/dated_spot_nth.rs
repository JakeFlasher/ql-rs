use ql_credit::{
    DatedNthDefault, DatedNthValue, DatedSpotLossPool as Pool, GaussianSpotRecovery as Model,
    ProtectionSide, RankCreditTerms, SpotRankMarket, SpotRankTie as Tie,
    SurvivalProbabilityCurve as Curve, TrancheNameStatus as Status, TranchePoolName as Name,
};
use ql_curves::{FlatForwardCurve, SwapPayment, SwapValuationDates};
use ql_time::{
    BitsetCalendar, BusinessDayConvention as B, Date, DayCounter as DC, Period, Schedule,
};
use std::sync::Arc;
fn day(n: i32) -> Date {
    Date::from_ymd(2025, 1, 2).unwrap().add_days(n)
}
fn pay(c: &BitsetCalendar, lag: u32) -> SwapPayment<'_> {
    SwapPayment {
        calendar: c,
        convention: B::Unadjusted,
        lag_business_days: lag,
    }
}
fn trade(c: &BitsetCalendar, days: &[i32], coupon_lag: u32, t: RankCreditTerms) -> DatedNthDefault {
    let s = Schedule {
        dates: days.iter().map(|&d| day(d)).collect(),
        is_regular: days.windows(2).map(|_| true).collect(),
        calendar: Arc::new(c.clone()),
        convention: B::Unadjusted,
        end_of_month: false,
    };
    DatedNthDefault::new(
        &s,
        Period::Months(3),
        DC::Act365Fixed,
        pay(c, coupon_lag),
        t,
    )
    .unwrap()
}
fn terms(k: usize) -> RankCreditTerms {
    RankCreditTerms {
        rank: k,
        side: ProtectionSide::Buyer,
        notional: 1000.,
        running_spread: 0.042,
        upfront_fraction: 0.017,
        upfront_date: day(1),
        accrual_on_default: true,
    }
}
fn market(c: &BitsetCalendar, lag: u32) -> SpotRankMarket<'_> {
    SpotRankMarket {
        dates: SwapValuationDates {
            settlement: day(0),
            npv_date: day(2),
            include_settlement_payments: true,
        },
        discount_clock: &DC::Act365Fixed,
        default_payment: pay(c, lag),
        tie: Tie::Uniform,
    }
}
fn live(c: &Curve, r: f64, face: f64) -> Name<'_> {
    Name {
        original_face: face,
        recovery: r,
        status: Status::Alive {
            curve: c,
            clock: &DC::Act365Fixed,
        },
    }
}
fn observed(event: i32, order: u32, settles: i32, r: f64) -> Name<'static> {
    Name {
        original_face: 1.,
        recovery: r,
        status: Status::Defaulted {
            event: day(event),
            order,
            settlement: day(settles),
        },
    }
}
fn id(r: f64) -> Model {
    Model::new(&[], &[], r, 1.).unwrap()
}
fn close(x: f64, y: f64) {
    assert!(
        (x - y).abs() < 2e-12 * x.abs().max(y.abs()).max(0.01),
        "{x:.17e} vs {y:.17e}"
    );
}
fn legs(v: DatedNthValue, p: f64, f: f64, a: f64, u: f64) {
    for (x, y) in [
        (v.protection, p),
        (v.scheduled_premium, f),
        (v.default_accrual, a),
        (v.upfront, u),
        (v.npv, p + f + a + u),
    ] {
        close(x, y);
    }
}

#[test]
fn conditional_trigger_earns_the_winner_mark_not_a_pool_write_down() {
    let c = BitsetCalendar::null_calendar();
    let h = Curve::new(day(0), vec![1.], vec![73.]);
    let names = [
        live(&h, 0.5, 1e-80),
        observed(-9, 0, -1, 0.7),
        live(&h, 0.5, 20.),
    ];
    let ids = [id(0.5), id(0.5)];
    let rows = [
        vec![-0.5, 1.2, 1., 0.],
        vec![1.5, 0.4, 0., -1.],
        vec![2., 2., 0., 0.],
    ];
    let pool = Pool::from_paths(day(0), &names, &ids, &rows).unwrap();
    let panel = pool.rank_panel(day(10)).unwrap();
    let d = FlatForwardCurve::new(day(0), -0.026);
    let df = |n: i32| (0.026 * f64::from(n - 2) / 365.).exp();
    let q = trade(&c, &[0, 5, 10], 2, terms(2));
    let price = |q: &DatedNthDefault| {
        q.price_spot(&panel, &[1.25, 9., 0.4], market(&c, 3), &d)
            .unwrap()
    };
    let v = price(&q);
    // Given B already defaulted, A triggers on day 2, C on day 6, or
    // neither triggers by maturity. Their fixed row LGDs are Φ(-1), Φ(1).
    let m = 0.15865525393145705;
    let p = 1000. / 3. * (1.25 * m * df(5) + 0.4 * (1. - m) * df(9));
    let f = -42. / 3. * 5. / 365. * (2. * df(7) + df(12));
    let a = -42. / 3. / 365. * (2. * df(5) + df(9));
    let u = -17. * df(1);
    legs(v, p, f, a, u);
    close(v.trigger_probability, 2. / 3.);
    let mut t = terms(2);
    t.side = ProtectionSide::Seller;
    legs(price(&trade(&c, &[0, 5, 10], 2, t)), -p, -f, -a, -u);
    t.side = ProtectionSide::Buyer;
    t.running_spread = v.fair_running_spread.unwrap();
    close(price(&trade(&c, &[0, 5, 10], 2, t)).npv, 0.);
    t = terms(2);
    t.upfront_fraction = v.fair_upfront.unwrap();
    close(price(&trade(&c, &[0, 5, 10], 2, t)).npv, 0.);
    let forward = price(&trade(&c, &[2, 5, 10], 2, terms(2)));
    legs(
        forward,
        1000. / 3. * 0.4 * (1. - m) * df(9),
        -42. / 3. / 365. * (6. * df(7) + 5. * df(12)),
        -42. / 3. / 365. * df(9),
        u,
    );
    assert!(
        q.price_spot(
            &pool.rank_panel(day(9)).unwrap(),
            &[1.; 3],
            market(&c, 0),
            &d
        )
        .is_err()
    );
    assert!(
        q.price_spot(&panel, &[-1., 0., 1.], market(&c, 0), &d)
            .is_err()
    );
    assert!(q.price_spot(&panel, &[1.; 2], market(&c, 0), &d).is_err());
}

#[test]
fn known_same_day_rank_uses_actual_pending_or_paid_cash_not_the_future_lag() {
    let c = BitsetCalendar::null_calendar();
    let qc = FlatForwardCurve::new(day(0), 0.065);
    // The earlier name in input has the later published order. No future
    // horizon is required after the contractual trigger was already fixed.
    let n = [observed(-1, 4, 3, 0.3), observed(-1, 2, -1, 0.8)];
    let v = Pool::from_paths(day(0), &n, &[], &[vec![]])
        .unwrap()
        .rank_panel(day(0))
        .unwrap();
    let df = (-(0.065_f64) / 365.).exp(); // cash day 3, NPV day 2
    let mut m = market(&c, 99);
    m.dates.settlement = day(3);
    let trade = trade(&c, &[-10, -2, 10, 20], 5, terms(2));
    let p = trade.price_spot(&v, &[1.2, 7.], m, &qc).unwrap();
    legs(p, 840. * df, -42. * 8. / 365. * df, -42. / 365. * df, 0.);
    assert_eq!(p.trigger_probability, 1.);
    m.dates.include_settlement_payments = false;
    let paid = trade.price_spot(&v, &[1.2, 7.], m, &qc).unwrap();
    legs(paid, 0., 0., 0., 0.);
    assert_eq!(paid.fair_running_spread, None);
    assert_eq!(paid.fair_upfront, None);
}

#[test]
fn simultaneous_winners_keep_fee_survival_even_when_the_selected_recovery_is_one() {
    let c = BitsetCalendar::null_calendar();
    let cv = Curve::new(day(0), vec![1.], vec![365.]);
    let names = [live(&cv, 1., 99.), live(&cv, 0., 0.01)];
    let models = [id(1.), id(0.)];
    let panel = Pool::from_paths(day(0), &names, &models, &[vec![0.; 4]])
        .unwrap()
        .rank_panel(day(2))
        .unwrap();
    let q = trade(&c, &[0, 1, 2], 0, terms(1));
    let df = FlatForwardCurve::new(day(0), 0.);
    let mut m = market(&c, 3);
    let eq = q.price_spot(&panel, &[1., 2.], m, &df).unwrap();
    legs(eq, 1000., 0., -42. / 365., -17.);
    m.tie = Tie::IssuerOrder;
    let first = q.price_spot(&panel, &[1., 2.], m, &df).unwrap();
    legs(first, 0., 0., -42. / 365., -17.);
    assert_eq!(first.trigger_probability, 1.);
    let t = RankCreditTerms {
        accrual_on_default: false,
        ..terms(1)
    };
    legs(
        trade(&c, &[0, 1, 2], 0, t)
            .price_spot(&panel, &[1., 2.], m, &df)
            .unwrap(),
        0.,
        0.,
        0.,
        -17.,
    );
}

#[test]
fn single_name_limiting_book_agrees_with_the_existing_analytic_contract() {
    use ql_credit::{FactorCopulaFamily, RankCreditMarket, RankName};
    let c = BitsetCalendar::null_calendar();
    let h = Curve::new(day(0), vec![1.], vec![std::f64::consts::LN_2]);
    let n = live(&h, 0.5, 50.);
    // The sample gives exactly the .5 one-year trigger mass, with a fixed
    // .5 recovery. With flat zero discount and no accrual this also fixes PV.
    let panel = Pool::from_paths(day(0), &[n], &[id(0.5)], &[vec![-1., 0.], vec![1., 0.]])
        .unwrap()
        .rank_panel(day(365))
        .unwrap();
    let t = RankCreditTerms {
        accrual_on_default: false,
        ..terms(1)
    };
    let q = trade(&c, &[0, 365], 0, t);
    let yc = FlatForwardCurve::new(day(0), 0.);
    let m = market(&c, 0);
    let v = q.price_spot(&panel, &[1.2], m, &yc).unwrap();
    let law = FactorCopulaFamily::Gaussian { loadings: vec![0.] };
    let a = q
        .price(
            &[RankName {
                status: n.status,
                recovery: n.recovery,
                claim_multiplier: 1.2,
            }],
            RankCreditMarket {
                as_of: day(0),
                dates: m.dates,
                discount_clock: m.discount_clock,
                surviving_copula: &law,
                max_step_days: 365,
                default_payment: m.default_payment,
            },
            &yc,
        )
        .unwrap();
    legs(
        v,
        a.protection,
        a.scheduled_premium,
        a.default_accrual,
        a.upfront,
    );
    close(v.trigger_probability, a.trigger_probability);
    close(v.risky_annuity, a.risky_annuity);
}

#[test]
fn the_cash_and_running_quote_need_not_round_through_the_reported_share() {
    let c = BitsetCalendar::null_calendar();
    let d = FlatForwardCurve::new(day(0), 0.);
    let m = SpotRankMarket {
        dates: SwapValuationDates {
            include_settlement_payments: true,
            ..SwapValuationDates::at(day(0))
        },
        ..market(&c, 0)
    };
    // One of two paths triggers with the smallest representable positive
    // stored LGD. Half that amount is not a representable reporting share.
    for h in [std::f64::consts::LN_2, 0.] {
        let cv = Curve::new(day(0), vec![1.], vec![h]);
        let panel = Pool::from_paths(
            day(0),
            &[live(&cv, 0.5, 1.)],
            &[id(0.5)],
            &[vec![-1., 38.47], vec![1., 0.]],
        )
        .unwrap()
        .rank_panel(day(365))
        .unwrap();
        let rank = panel.additional_rank(1, Tie::Uniform).unwrap();
        assert_eq!(rank.cumulative(day(365)).unwrap().winner_losses, [0.]);
        for (face, mult, side) in [
            (1e300, 1., ProtectionSide::Buyer),
            (1e150, 1e250, ProtectionSide::Seller),
        ] {
            let t = RankCreditTerms {
                notional: face,
                running_spread: 0.,
                upfront_fraction: 0.,
                accrual_on_default: false,
                side,
                ..terms(1)
            };
            let v = trade(&c, &[0, 365], 0, t)
                .price_spot(&panel, &[mult], m, &d)
                .unwrap();
            let sign = if side == ProtectionSide::Buyer {
                1.
            } else {
                -1.
            };
            let el = if h == 0. { 0. } else { f64::from_bits(1) };
            let expected = (face * 0.5) * (el * mult);
            assert!((v.protection - sign * expected).abs() <= 3e-15 * expected);
            assert_eq!(v.npv, v.protection);
            assert_eq!(v.fair_running_spread, Some(el * mult));
            assert_eq!(v.default_accrual, 0.);
        }
    }
}

#[test]
fn replaying_a_rank_event_preserves_open_left_closed_right_protection() {
    use ql_credit::{FactorCopulaFamily, RankCreditMarket, RankName, RankNameStatus};
    let c = BitsetCalendar::null_calendar();
    let d = FlatForwardCurve::new(day(0), 0.);
    let t = trade(
        &c,
        &[3, 5, 7],
        10,
        RankCreditTerms {
            upfront_fraction: 0.,
            ..terms(1)
        },
    );
    for event in 2..=8 {
        // A zero Gaussian draw crosses the median on the specified day.
        let h = std::f64::consts::LN_2 * 365. / (f64::from(event) - 0.5);
        let curve = Curve::new(day(0), vec![1.], vec![h]);
        let panel = Pool::from_paths(
            day(0),
            &[live(&curve, 0.5, 1.)],
            &[id(0.5)],
            &[vec![0., 0.]],
        )
        .unwrap()
        .rank_panel(day(8))
        .unwrap();
        let future = t.price_spot(&panel, &[1.], market(&c, 3), &d).unwrap();
        let as_of = day(event);
        let settlement = day(event + 3);
        let panel = Pool::from_paths(as_of, &[observed(event, 0, event + 3, 0.5)], &[], &[vec![]])
            .unwrap()
            .rank_panel(as_of)
            .unwrap();
        let dated = SpotRankMarket {
            dates: SwapValuationDates::at(as_of),
            ..market(&c, 3)
        };
        let sampled = t.price_spot(&panel, &[1.], dated, &d).unwrap();
        let realized = t
            .price(
                &[RankName {
                    status: RankNameStatus::Defaulted {
                        event: as_of,
                        order: 0,
                        settlement,
                    },
                    recovery: 0.5,
                    claim_multiplier: 1.,
                }],
                RankCreditMarket {
                    as_of,
                    dates: dated.dates,
                    discount_clock: dated.discount_clock,
                    surviving_copula: &FactorCopulaFamily::Gaussian { loadings: vec![] },
                    max_step_days: 0,
                    default_payment: dated.default_payment,
                },
                &d,
            )
            .unwrap();
        let protection = if (4..=7).contains(&event) { 500. } else { 0. };
        for v in [future, sampled, realized] {
            legs(
                v,
                protection,
                future.scheduled_premium,
                future.default_accrual,
                0.,
            );
            assert_eq!(v.trigger_probability, if event <= 7 { 1. } else { 0. });
        }
    }
}
