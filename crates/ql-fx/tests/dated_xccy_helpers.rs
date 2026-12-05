mod common;
use common::{d, near};
use ql_ad::Dual;
use ql_curves::{
    DiscountCurve, FlatForwardCurve, IndexFixings, RateIndex, SingleCurveHelper, SwapPayment,
    SwapValuationDates, YieldTermStructure, bootstrap_piecewise_curve_helpers,
};
use ql_fx::*;
use ql_instruments::IndexMarket;
use ql_time::{BitsetCalendar, BusinessDayConvention as B, Date, DayCounter as Dc, Period};
use std::sync::Arc;

fn today() -> Date {
    d(2024, 5, 15)
}
fn index(name: &str, n: i32, cal: &Arc<BitsetCalendar>) -> Arc<RateIndex> {
    Arc::new(
        RateIndex::ibor(
            name,
            Period::Months(n),
            cal.clone(),
            2,
            B::ModifiedFollowing,
            false,
            Dc::Act360,
        )
        .unwrap(),
    )
}
fn basis_book(
    kind: usize,
    csa: XccyLeg,
    basis: XccyLeg,
    quotes: [f64; 3],
) -> (Arc<XccyBasisMarket>, Vec<DatedXccyBasisHelper>) {
    let d = today();
    let cal = Arc::new(BitsetCalendar::target());
    let spot = cal
        .try_advance(d, Period::Days(2), B::Following, false)
        .unwrap();
    let (e, u) = (index("EUR3M", 3, &cal), index("USD6M", 6, &cal));
    let proj = |idx: &RateIndex, r| XccyProjection {
        forward: Arc::new(FlatForwardCurve::new(d, r)),
        clock: Dc::Act365Fixed,
        policy: Default::default(),
        history: IndexFixings::empty(idx),
    };
    let pair = FxPair::new("EUR", "USD").unwrap();
    let m = Arc::new(XccyBasisMarket {
        as_of: d,
        base: proj(&e, 0.029),
        quote: proj(&u, 0.052),
        collateral_leg: csa,
        collateral_curve: Arc::new(FlatForwardCurve::new(
            d,
            if csa == XccyLeg::Base { 0.017 } else { 0.043 },
        )),
        collateral_clock: Dc::Act365Fixed,
        trial_clock: Dc::Act365Fixed,
        spot: 1.,
        spot_date: if kind == 0 { d } else { spot },
        fx_history: FxFixings::new(pair.clone(), vec![]).unwrap(),
        fx_today: Default::default(),
    });
    let pay = SwapPayment {
        calendar: &cal,
        convention: B::ModifiedFollowing,
        lag_business_days: 0,
    };
    let terms = |i: &Arc<RateIndex>| DatedXccyLegTerms {
        index: i.clone(),
        tenor: i.tenor(),
        accrual_clock: Dc::Act360,
        coupon_convention: Default::default(),
        coupon_payment: pay,
        principal_payment: pay,
        gearing: 1.,
    };
    let mut helpers = Vec::new();
    for (y, q) in [1, 2, 4].into_iter().zip(quotes) {
        let schedule = XccyQuoteSchedule {
            calendar: cal.clone(),
            settlement_days: 2,
            convention: B::ModifiedFollowing,
            end_of_month: false,
        };
        let notionals = match kind {
            0 => XccyNotionals::Constant {
                base: 1.,
                quote: 1.,
            },
            1 | 2 => XccyNotionals::Reset {
                leg: if kind == 1 {
                    XccyLeg::Base
                } else {
                    XccyLeg::Quote
                },
                constant_notional: 1.,
                fixing_days: 2,
                fixing_calendar: &cal,
            },
            _ => unreachable!(),
        };
        helpers.push(
            DatedXccyBasisHelper::from_tenor(
                Period::Years(y),
                &schedule,
                DatedXccyTerms {
                    pair: pair.clone(),
                    receive: XccyLeg::Quote,
                    notionals,
                    base: terms(&e),
                    quote: terms(&u),
                },
                m.clone(),
                basis,
                q,
            )
            .unwrap(),
        );
    }
    (m, helpers)
}
fn fit(h: &[DatedXccyBasisHelper]) -> DiscountCurve<f64> {
    let refs = h
        .iter()
        .map(|h| h as &dyn SingleCurveHelper)
        .collect::<Vec<_>>();
    bootstrap_piecewise_curve_helpers(today(), &refs).unwrap()
}
fn standalone(
    m: &XccyBasisMarket,
    trial: &DiscountCurve<f64>,
    s: &DatedXccySwap,
    basis: XccyLeg,
    q: f64,
) -> DatedXccyValue<f64> {
    let (bd, qd): (&dyn YieldTermStructure<f64>, &dyn YieldTermStructure<f64>) =
        match m.collateral_leg {
            XccyLeg::Base => (m.collateral_curve.as_ref(), trial),
            XccyLeg::Quote => (trial, m.collateral_curve.as_ref()),
        };
    let base_rates = IndexMarket {
        as_of: m.as_of,
        policy: m.base.policy,
        forward: m.base.forward.as_ref(),
        curve_clock: &m.base.clock,
        history: &m.base.history,
    };
    let quote_rates = IndexMarket {
        as_of: m.as_of,
        policy: m.quote.policy,
        forward: m.quote.forward.as_ref(),
        curve_clock: &m.quote.clock,
        history: &m.quote.history,
    };
    let market = DatedXccyMarket {
        base_rates,
        quote_rates,
        base_discount: bd,
        quote_discount: qd,
        base_discount_clock: &Dc::Act365Fixed,
        quote_discount_clock: &Dc::Act365Fixed,
        spot: m.spot,
        spot_date: m.spot_date,
        fx_history: &m.fx_history,
        fx_today: m.fx_today,
    };
    s.price(
        &market,
        SwapValuationDates {
            include_settlement_payments: true,
            ..SwapValuationDates::at(m.as_of)
        },
        if basis == XccyLeg::Base { q } else { 0. },
        if basis == XccyLeg::Quote { q } else { 0. },
    )
    .unwrap()
}
#[test]
fn discount_basis_calibrates_each_reset_side_and_reprices_the_quoted_trade() {
    let expected = [
        [
            0.9811576224891677,
            0.9636896416089892,
            0.9295603330043412,
            0.9757975548032518,
        ],
        [
            0.9812397393644122,
            0.9640711446676299,
            0.9311216320134687,
            0.9759721078119601,
        ],
        [
            0.9812125418928132,
            0.9640047658285925,
            0.930963681140601,
            0.9759328136069935,
        ],
    ];
    for (kind, ds) in expected.into_iter().enumerate() {
        let qs = [-0.0012, -0.0017, -0.0021];
        let (m, h) = basis_book(kind, XccyLeg::Quote, XccyLeg::Base, qs);
        let c = fit(&h);
        near(c.discount_factor(480. / 365.), ds[3], 5e-12);
        for ((helper, q), df) in h.iter().zip(qs).zip(ds) {
            near(c.discount_factor(helper.pillar_time(today())), df, 5e-12);
            near(helper.implied_quote(&c).unwrap(), q, 1e-12);
            let v = standalone(&m, &c, helper.swap(), XccyLeg::Base, q);
            near(v.npv, 0., 1e-12);
            near(v.fair_base_spread.unwrap(), q, 1e-12);
        }
    }
}
#[test]
fn collateral_and_reset_exposures_flow_into_the_discount_quote_sensitivity() {
    let (_, h) = basis_book(
        1,
        XccyLeg::Base,
        XccyLeg::Quote,
        [-0.0012, -0.0017, -0.0021],
    );
    let c = fit(&h);
    for (helper, ex) in h.iter().zip([-0.0012, -0.0017, -0.0021]) {
        // Seed a shaped bump to *all* non-collateral DFs. Holding reset notionals
        // fixed gives a different derivative even if scalar quotes match.
        let slopes = [0.17, -0.43, 0.61];
        let ad = c.to_ad_curve(
            &c.discounts
                .iter()
                .zip(slopes)
                .map(|(&val, d)| Dual { val, d: [d] })
                .collect::<Vec<_>>(),
        );
        let v = helper.residual(&ad).unwrap();
        near(helper.implied_quote(&c).unwrap(), ex, 1e-12);
        let bumped = |e| {
            let x = DiscountCurve::new(
                today(),
                c.times.clone(),
                c.discounts
                    .iter()
                    .zip(slopes)
                    .map(|(&n, d)| n + e * d)
                    .collect(),
            );
            helper.residual(&x).unwrap()
        };
        near(v.d[0], (bumped(1e-5) - bumped(-1e-5)) / 2e-5, 4e-9);
    }
}

#[test]
fn mixed_tenor_quote_risk_matches_three_full_book_recalibrations() {
    use ql_curves::CalibratedCurveSystem;
    let qs = [-0.0012, -0.0017, -0.0021];
    let (_, hs) = basis_book(2, XccyLeg::Quote, XccyLeg::Base, qs);
    let refs = hs
        .iter()
        .map(|h| h as &dyn SingleCurveHelper)
        .collect::<Vec<_>>();
    let system = CalibratedCurveSystem::from_single_curve_helpers(today(), &refs).unwrap();
    let eps = 1e-6;
    for j in 0..3 {
        let mut dir = [0.; 3];
        dir[j] = 1.;
        let jac = system.jvp(&dir);
        let solve = |b: f64| {
            let mut bumped = qs;
            bumped[j] += b;
            fit(&basis_book(2, XccyLeg::Quote, XccyLeg::Base, bumped).1).discounts
        };
        let up = solve(eps);
        let dn = solve(-eps);
        for i in 0..3 {
            near(jac[i], (up[i] - dn[i]) / (2. * eps), 1e-6);
        }
    }
}

#[test]
fn fx_swap_and_xccy_basis_helpers_provide_exact_second_order_quote_hessians() {
    use ql_curves::CalibratedCurveSystem;

    // 1. DatedXccyBasisHelper 3-pillar book
    let qs = [-0.0012, -0.0017, -0.0021];
    let (_, hs) = basis_book(2, XccyLeg::Quote, XccyLeg::Base, qs);
    let refs = hs
        .iter()
        .map(|h| h as &dyn SingleCurveHelper)
        .collect::<Vec<_>>();
    let sys = CalibratedCurveSystem::from_single_curve_helpers(today(), &refs).unwrap();
    let times = sys.curves[0].times.clone();
    let pricer = |nodes: &[ql_ad::TapeVar<f64>]| {
        let c = DiscountCurve::new(today(), times.clone(), nodes.to_vec());
        c.discount_factor(2.75) * 1_000_000.0
    };
    let (v0, dv01, gamma) = sys.try_value_par_dv01_and_gamma(pricer).unwrap();
    let eval_xccy = |q: [f64; 3]| {
        fit(&basis_book(2, XccyLeg::Quote, XccyLeg::Base, q).1).discount_factor(2.75) * 1_000_000.0
    };
    let h = 1e-4;
    for i in 0..3 {
        let mut qp = qs;
        let mut qm = qs;
        qp[i] += h;
        qm[i] -= h;
        near(dv01[i], (eval_xccy(qp) - eval_xccy(qm)) / (2.0 * h), 5e-2);
        for j in i..3 {
            let fd = if i == j {
                (eval_xccy(qp) + eval_xccy(qm) - 2.0 * v0) / (h * h)
            } else {
                let (mut pp, mut pm, mut mp, mut mm) = (qs, qs, qs, qs);
                pp[i] += h;
                pp[j] += h;
                pm[i] += h;
                pm[j] -= h;
                mp[i] -= h;
                mp[j] += h;
                mm[i] -= h;
                mm[j] -= h;
                (eval_xccy(pp) - eval_xccy(pm) - eval_xccy(mp) + eval_xccy(mm)) / (4.0 * h * h)
            };
            assert!(
                (gamma[(i, j)] - fd).abs() < 2.0,
                "xccy gamma[({i},{j})]: {} vs {fd}",
                gamma[(i, j)]
            );
        }
    }

    // 2. DatedFxSwapHelper 2-pillar book
    let ref_date = today();
    let usd_coll: Arc<dyn YieldTermStructure<f64>> =
        Arc::new(FlatForwardCurve::new(ref_date, 0.05));
    let spot_fx = 1.08;
    let fwd_pts = [0.0085, 0.0195];
    let build_fx = |pts: [f64; 2]| {
        let h0 = DatedFxSwapHelper::new(
            ref_date.add_days(2),
            ref_date.add_days(92),
            pts[0],
            spot_fx,
            XccyLeg::Quote,
            usd_coll.clone(),
            Dc::Act365Fixed,
            Dc::Act365Fixed,
        )
        .unwrap();
        let h1 = DatedFxSwapHelper::new(
            ref_date.add_days(2),
            ref_date.add_days(184),
            pts[1],
            spot_fx,
            XccyLeg::Quote,
            usd_coll.clone(),
            Dc::Act365Fixed,
            Dc::Act365Fixed,
        )
        .unwrap();
        CalibratedCurveSystem::from_single_curve_helpers(ref_date, &[&h0, &h1]).unwrap()
    };
    let fx_sys = build_fx(fwd_pts);
    let fx_times = fx_sys.curves[0].times.clone();
    let fx_pricer = |nodes: &[ql_ad::TapeVar<f64>]| {
        let c = DiscountCurve::new(ref_date, fx_times.clone(), nodes.to_vec());
        c.discount_factor(0.38) * 2_000_000.0
    };
    let (fx_v, fx_dv, fx_gamma) = fx_sys.try_value_par_dv01_and_gamma(fx_pricer).unwrap();
    let eval_fx = |pts: [f64; 2]| build_fx(pts).curves[0].discount_factor(0.38) * 2_000_000.0;
    let b = 1e-4;
    for i in 0..2 {
        let mut qp = fwd_pts;
        let mut qm = fwd_pts;
        qp[i] += b;
        qm[i] -= b;
        near(fx_dv[i], (eval_fx(qp) - eval_fx(qm)) / (2.0 * b), 2e-2);
        for j in i..2 {
            let fd = if i == j {
                (eval_fx(qp) + eval_fx(qm) - 2.0 * fx_v) / (b * b)
            } else {
                let (mut pp, mut pm, mut mp, mut mm) = (fwd_pts, fwd_pts, fwd_pts, fwd_pts);
                pp[i] += b;
                pp[j] += b;
                pm[i] += b;
                pm[j] -= b;
                mp[i] -= b;
                mp[j] += b;
                mm[i] -= b;
                mm[j] -= b;
                (eval_fx(pp) - eval_fx(pm) - eval_fx(mp) + eval_fx(mm)) / (4.0 * b * b)
            };
            assert!(
                (fx_gamma[(i, j)] - fd).abs() < 5e-2,
                "fx gamma[({i},{j})]: {} vs {fd}",
                fx_gamma[(i, j)]
            );
        }
    }
}

#[test]
fn known_claims_paid_on_the_spot_value_date_do_not_identify_discount_factors() {
    let (m, h) = basis_book(0, XccyLeg::Quote, XccyLeg::Base, [0.; 3]);
    let swap = h[0].swap().clone();
    let pay = swap.last_payment_date();
    let cutoff = pay.add_days(-3);
    let mut m = (*m).clone();
    m.as_of = cutoff;
    m.spot_date = pay;
    m.spot = 1.25;
    for x in [&mut m.base, &mut m.quote] {
        let i = x.history.index();
        let data = (today().days()..cutoff.days())
            .map(Date::from_days)
            .filter(|&d| i.fixing_calendar().is_business_day(d))
            .map(|d| (d, 0.023))
            .collect();
        x.history = IndexFixings::try_new(i, data).unwrap();
    }
    let m = Arc::new(m);
    let helper = |q| DatedXccyBasisHelper::new(swap.clone(), m.clone(), XccyLeg::Base, q).unwrap();
    let model = helper(0.);
    let t = model.pillar_time(cutoff);
    let rate = |df| {
        model
            .implied_quote(&DiscountCurve::new(cutoff, vec![t], vec![df]))
            .unwrap()
    };
    let k = rate(1.);
    for df in [0.05, 0.7, 0.98, 1.1, 2.] {
        assert_eq!(rate(df), k);
    }
    for q in [k.next_down(), k, k.next_up()] {
        assert!(bootstrap_piecewise_curve_helpers(cutoff, &[&helper(q)]).is_err());
    }
}

#[test]
fn relative_market_maturity_uses_a_civil_tenor_after_business_day_settlement() {
    let sched = XccyQuoteSchedule {
        settlement_days: 2,
        calendar: Arc::new(BitsetCalendar::target()),
        convention: B::Following,
        end_of_month: false,
    };
    let a = sched.effective_date(today()).unwrap();
    assert_eq!(a, Date::from_ymd(2024, 5, 17).unwrap());
    let s = sched
        .leg(today(), Period::Days(3), Period::Days(3))
        .unwrap();
    assert_eq!(s.dates(), [a, Date::from_ymd(2024, 5, 20).unwrap()]);
    assert!(
        sched
            .leg(today(), Period::Years(i32::MAX), Period::Years(1))
            .is_err()
    );
}
