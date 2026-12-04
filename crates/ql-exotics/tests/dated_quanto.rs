use ql_exotics::{
    DatedQuanto, QuantoAmount as Amount, QuantoError, QuantoFxQuote as Quote, QuantoMarket,
    QuantoProjection, QuantoStrike as Strike,
};
use ql_instruments::{
    DatedEquityIndex as Index, EquityDiscountCurve as D, EquityFixings as Fix,
    EquityVarianceCurve as V,
    OptionType::{self, Call, Put},
};
use ql_mc::{EquityCovariance as Joint, EquityPathError, integrated_equity_covariance};
use ql_time::{BitsetCalendar, Date, DayCounter as DC};
use std::sync::Arc;

fn d(day: i32) -> Date {
    Date::from_ymd(2025, 1, 2).unwrap().add_days(day)
}
fn index() -> Index {
    Index::price_index("EUR price", Arc::new(BitsetCalendar::null_calendar())).unwrap()
}
fn var(dc: DC, knots: &[(i32, f64)]) -> V {
    V::new(d(0), dc, knots.iter().map(|&(i, v)| (d(i), v)).collect()).unwrap()
}
fn df(dc: DC, r: f64) -> D {
    let t = dc.year_fraction(d(0), d(414), None, None);
    D::from_log_discounts(d(0), dc, vec![(d(414), -r * t)]).unwrap()
}
fn mat(r: f64) -> Vec<Vec<f64>> {
    vec![vec![1., r], vec![r, 1.]]
}
fn shares(n: f64, fx: f64) -> Amount {
    Amount::FixedFxShares {
        shares: n,
        fixed_rate: fx,
        quote: Quote::DomesticPerForeign,
    }
}
fn ret(notional: f64) -> Amount {
    Amount::DomesticPerformance { notional }
}
fn reset(k: f64) -> Strike {
    Strike::Forward {
        reset: d(180),
        moneyness: k,
    }
}
fn trade(s: Strike, u: Amount, pay: i32, w: OptionType) -> DatedQuanto {
    DatedQuanto::new(index(), ("EUR", "USD"), s, (d(360), d(pay)), w, u).unwrap()
}
fn near(got: f64, want: f64, rtol: f64) {
    assert!(
        (got - want).abs() <= rtol * want.abs().max(1e-300),
        "{got:.17e} vs {want:.17e}"
    );
}
struct Book {
    dom: D,
    foreign: D,
    q: D,
    s: V,
    x: V,
}
impl Book {
    fn new(mode: i32) -> Self {
        let sk: &[(i32, f64)] = match mode {
            0 | 4 => &[(360, 0.09)],
            1 => &[(180, 0.09), (360, 0.09)],
            _ => &[(120, 0.06), (252, 0.061), (360, 0.09)],
        };
        let xk: &[(i32, f64)] = match mode {
            0 | 4 => &[(360, 0.1296), (367, 0.13212)],
            1 => &[(180, 0.), (360, 0.1296)],
            2 => &[(75, 0.0015), (220, 0.117), (360, 0.1296)],
            _ => &[(120, 0.0864), (252, 0.08784), (360, 0.1296)],
        };
        let dc = if mode == 4 {
            DC::Act365Fixed
        } else {
            DC::Act360
        };
        Self {
            dom: df(DC::Act360, 0.08),
            foreign: df(dc.clone(), 0.035),
            q: df(DC::Act360, 0.02),
            s: var(DC::Act360, sk),
            x: var(dc, xk),
        }
    }
    fn market<'a>(
        &'a self,
        spot: Option<f64>,
        quote: Quote,
        covariance: Joint<'a>,
    ) -> QuantoMarket<'a> {
        QuantoMarket {
            spot,
            domestic_discount: Some(&self.dom),
            projection: Some(QuantoProjection {
                foreign_funding: &self.foreign,
                foreign_dividends: &self.q,
                equity_variance: &self.s,
                fx_variance: &self.x,
                quote,
                covariance,
            }),
        }
    }
}

#[test]
fn proportional_source_prices_and_integrated_nonproportional_economic_prices() {
    // Linked QuantLib vanilla/forward/performance under proportional volatility and an independent
    // foreign-measure expectation under the nonproportional variance profiles.
    let cases = [
        (
            0,
            Call,
            [8.41190097958596, 6.3227709036299, 0.0649970990686946],
        ),
        (
            1,
            Call,
            [11.8012980999167, 0.700171671712497, 0.00694940027364269],
        ),
        (1, Put, [10.4061864008399, 0., 0.]),
        (
            2,
            Call,
            [9.77637505884094, 5.91957353185853, 0.0603230030745363],
        ),
        (
            2,
            Put,
            [12.0411415009225, 6.45929440386613, 0.0658229911473736],
        ),
        (
            4,
            Call,
            [8.39154612738823, 6.31099406500343, 0.0648915893422713],
        ),
    ];
    let history = Fix::empty(&index());
    for (mode, w, expected) in cases {
        let b = Book::new(mode);
        let corr = [(d(360), mat(0.65))];
        let market = b.market(
            Some(100.),
            Quote::DomesticPerForeign,
            Joint::CommonClock(&corr),
        );
        for ((s, u), target) in [
            (Strike::Fixed(100.), shares(1., 1.)),
            (reset(1.), shares(1., 1.)),
            (reset(1.), ret(1.)),
        ]
        .into_iter()
        .zip(expected)
        {
            let t = trade(s, u, 360, w);
            let mark = t.price(d(0), &market, &history, true).unwrap();
            near(mark.pv, target, 2e-13);
            if mode == 0 && s == Strike::Fixed(100.) {
                // Source qlambda: dPV/dρ = dPV/dC × ∫σ_s σ_x dt.
                near(
                    mark.risk.unwrap().residual_covariance_delta * 0.108,
                    -4.58918060419563,
                    2e-13,
                );
            }
        }
    }
}

#[test]
fn independent_rho_vol_spot_and_fixed_quote_bumps() {
    let history = Fix::empty(&index());
    for u in [shares(25., 1.37), ret(200.)] {
        let t = trade(reset(1.03), u, 414, Put);
        let value = |spot: f64, es: f64, ex: f64, r0: f64, r1: f64, quote: Quote| {
            let mut b = Book::new(0);
            b.s = var(DC::Act360, &[(360, es * es)]);
            b.x = var(DC::Act360, &[(360, ex * ex)]);
            let c = [(d(180), mat(r0)), (d(360), mat(r1))];
            t.price(
                d(0),
                &b.market(Some(spot), quote, Joint::CommonClock(&c)),
                &history,
                true,
            )
            .unwrap()
        };
        let (s, v, x, r0, r1) = (102.3, 0.3, 0.36, -0.4, 0.6);
        let direct = Quote::DomesticPerForeign;
        let v0 = value(s, v, x, r0, r1, direct);
        let g = v0.risk.unwrap();
        let bump = |f: &dyn Fn(f64) -> f64, h: f64| (f(h) - f(-h)) / (2. * h);
        near(
            bump(&|h| value(s + h, v, x, r0, r1, direct).pv, 0.01),
            g.spot_delta,
            5e-10,
        );
        near(
            bump(&|h| value(s, v, x, r0 + h, r1, direct).pv, 1e-4),
            g.pre_reset_covariance_delta * v * x * 0.5,
            2e-9,
        );
        near(
            bump(&|h| value(s, v, x, r0, r1 + h, direct).pv, 1e-4),
            g.residual_covariance_delta * v * x * 0.5,
            2e-9,
        );
        let d_c = 0.5 * (g.pre_reset_covariance_delta * r0 + g.residual_covariance_delta * r1);
        near(
            bump(&|h| value(s, v, x + h, r0, r1, direct).pv, 1e-5),
            v * d_c,
            5e-9,
        );
        near(
            bump(&|h| value(s, v + h, x, r0, r1, direct).pv, 1e-5),
            x * d_c + v * g.residual_variance_delta,
            5e-9,
        );
        let reverse = value(s, v, x, -r0, -r1, Quote::ForeignPerDomestic);
        near(reverse.pv, v0.pv, 3e-14);
        near(
            reverse.risk.unwrap().residual_covariance_delta,
            -g.residual_covariance_delta,
            3e-14,
        );
        if matches!(u, Amount::FixedFxShares { .. }) {
            let b = Book::new(0);
            let c = [(d(180), mat(-r0)), (d(360), mat(-r1))];
            let m = b.market(Some(s), Quote::ForeignPerDomestic, Joint::CommonClock(&c));
            let x0 = 1. / 1.37;
            let inverse = |x| {
                trade(
                    reset(1.03),
                    Amount::FixedFxShares {
                        shares: 25.,
                        fixed_rate: x,
                        quote: Quote::ForeignPerDomestic,
                    },
                    414,
                    Put,
                )
                .price(d(0), &m, &history, true)
                .unwrap()
            };
            near(inverse(x0).pv, v0.pv, 2e-14);
            near(
                bump(&|h| inverse(x0 + h).pv, 1e-6),
                inverse(x0).risk.unwrap().fixed_rate_delta,
                2e-9,
            );
        }
    }
}

#[test]
fn recorded_reset_today_locked_unpaid_and_settlement() {
    let b = Book::new(2);
    let c = [(d(360), mat(0.65))];
    let future = Fix::try_new(&index(), vec![(d(180), 94.2), (d(360), 107.3)]).unwrap();
    let empty = Fix::empty(&index());
    let live = b.market(
        Some(102.3),
        Quote::DomesticPerForeign,
        Joint::CommonClock(&c),
    );
    for (j, u) in [shares(25., 1.37), ret(200.)].into_iter().enumerate() {
        let t = trade(reset(1.03), u, 414, Call);
        assert_eq!(t.currencies(), ("EUR", "USD"));
        for (day, want) in [
            (0, [165.602393286393, 9.63280856131677]),
            (180, [305.273898890232, 18.9237930720617]),
            (243, [307.368501916137, 19.0536365810366]),
        ] {
            near(
                t.price(d(day), &live, &future, true).unwrap().pv,
                want[j],
                7e-14,
            );
        }
        let m = t.price(d(180), &live, &empty, true).unwrap();
        let bumped = QuantoMarket {
            spot: Some(110.),
            ..live
        };
        let other = t.price(d(180), &bumped, &empty, true).unwrap();
        near(
            other.pv,
            if j == 0 { m.pv * 110. / 102.3 } else { m.pv },
            1e-14,
        );
        near(
            m.risk.unwrap().spot_delta,
            if j == 0 { m.pv / 102.3 } else { 0. },
            1e-14,
        );
        assert!(
            matches!(t.price(d(243),&live,&empty,true),Err(QuantoError::MissingFixing(x)) if x==d(180))
        );
        let only_df = QuantoMarket {
            domestic_discount: Some(&b.dom),
            ..Default::default()
        };
        let known = t.price(d(370), &only_df, &future, true).unwrap();
        near(known.pv, [348.460617813428, 21.6009185496569][j], 1e-14);
        assert_eq!(known.risk.unwrap().spot_delta, 0.);
        near(
            t.price(d(414), &Default::default(), &future, true)
                .unwrap()
                .pv,
            [351.8845, 21.8131634819533][j],
            7e-15,
        );
        assert_eq!(
            t.price(d(414), &Default::default(), &empty, false)
                .unwrap()
                .pv,
            0.
        );
        assert_eq!(
            t.price(d(416), &Default::default(), &empty, true)
                .unwrap()
                .pv,
            0.
        );
    }
}

#[test]
fn clock_policy_and_integrated_quotes_are_interval_specific() {
    let mut b = Book::new(1);
    b.s = var(
        DC::Business252(Arc::new(BitsetCalendar::weekends_only())),
        &[(7, 0.04)],
    );
    b.x = var(DC::Act365Fixed, &[(7, 0.09)]);
    let id = index();
    let hist = Fix::empty(&id);
    let t = DatedQuanto::new(
        id,
        ("EUR", "USD"),
        Strike::Fixed(100.),
        (d(7), d(7)),
        Call,
        shares(1., 1.),
    )
    .unwrap();
    let c = [(d(7), mat(0.8))];
    let price = |cov| {
        t.price(
            d(0),
            &b.market(Some(100.), Quote::DomesticPerForeign, cov),
            &hist,
            true,
        )
    };
    assert!(matches!(
        price(Joint::CommonClock(&c)),
        Err(QuantoError::Joint(EquityPathError::Clock))
    ));
    assert!(matches!(
        price(Joint::CalendarDays {
            correlations: &c,
            max_days: 6
        }),
        Err(QuantoError::Joint(EquityPathError::Sampling))
    ));
    let raw = 0.8 * (5_f64 / 7.).sqrt() * 0.06;
    let quote = [(d(7), vec![vec![0.04, raw], vec![raw, 0.09]])];
    let daily = price(Joint::CalendarDays {
        correlations: &c,
        max_days: 7,
    })
    .unwrap();
    near(
        daily.pv,
        price(Joint::Integrated(&quote)).unwrap().pv,
        2e-14,
    );
    let bad = [(d(7), vec![vec![0.04, 0.061], vec![0.061, 0.09]])];
    assert!(price(Joint::Integrated(&bad)).is_err());

    let b = Book::new(0);
    let t = trade(reset(1.02), ret(100.), 360, Call);
    let terminal = [(d(360), vec![vec![0.09, 0.02], vec![0.02, 0.1296]])];
    assert!(matches!(
        t.price(
            d(0),
            &b.market(
                None,
                Quote::DomesticPerForeign,
                Joint::Integrated(&terminal)
            ),
            &hist,
            true
        ),
        Err(QuantoError::Joint(EquityPathError::Dates))
    ));
    for r in [-1., 1.] {
        let c = [(d(360), mat(r))];
        assert!(
            t.price(
                d(0),
                &b.market(None, Quote::DomesticPerForeign, Joint::CommonClock(&c)),
                &hist,
                true
            )
            .unwrap()
            .pv > 0.
        );
    }
    // A representable integrated covariance must not vanish when applying a
    // tiny correlation component to the smaller of two simulated loadings.
    let s = var(DC::Act360, &[(7, 2_f64.powi(1000))]);
    let x = var(DC::Act360, &[(7, 2_f64.powi(-1000))]);
    let rho = 2_f64.powi(-900);
    let c = [(d(7), mat(rho))];
    assert_eq!(
        integrated_equity_covariance(d(0), &[d(7)], &[&s, &x], Joint::CommonClock(&c)).unwrap()[0]
            [0][1],
        rho
    );
}

#[test]
fn same_day_performance_stable_scaled_cash_and_deterministic_kink() {
    let id = index();
    let t = trade(
        Strike::Forward {
            reset: d(360),
            moneyness: 1.04,
        },
        ret(50.),
        360,
        Put,
    );
    let mut b = Book::new(0);
    let m = QuantoMarket {
        domestic_discount: Some(&b.dom),
        ..Default::default()
    };
    near(
        t.price(d(0), &m, &Fix::empty(&id), true).unwrap().pv,
        50. * (1.04 - 1.) * (-0.08_f64).exp(),
        2e-15,
    );
    let anchor = f64::from_bits(1_f64.to_bits() + 1);
    let k = f64::from_bits(1_f64.to_bits() + 1);
    let exp = f64::from_bits(1_f64.to_bits() + 2);
    let known = Fix::try_new(&id, vec![(d(180), anchor), (d(360), exp)]).unwrap();
    let t = trade(reset(k), shares(2_f64.powi(104), 1.), 360, Put);
    assert_eq!(
        t.price(d(360), &Default::default(), &known, true)
            .unwrap()
            .pv,
        1.
    );
    b.dom = df(DC::Act360, 0.);
    b.foreign = df(DC::Act360, 0.);
    b.q = df(DC::Act360, 0.);
    b.s = var(DC::Act360, &[(360, 0.)]);
    let corr = [(d(360), mat(0.))];
    let t = trade(Strike::Fixed(1.), shares(2_f64.powi(100), 1.), 360, Call);
    let m = b.market(
        Some(1.),
        Quote::DomesticPerForeign,
        Joint::CommonClock(&corr),
    );
    let zero = t.price(d(0), &m, &Fix::empty(&id), true).unwrap();
    assert_eq!(zero.pv, 0.);
    assert!(zero.risk.is_none());
    b.foreign = df(DC::Act360, 2_f64.powi(-100));
    let m = b.market(
        Some(1.),
        Quote::DomesticPerForeign,
        Joint::CommonClock(&corr),
    );
    near(
        t.price(d(0), &m, &Fix::empty(&id), true).unwrap().pv,
        1.,
        2e-15,
    );
    assert!(
        DatedQuanto::new(
            id.clone(),
            ("USD", "usd"),
            reset(1.),
            (d(360), d(360)),
            Call,
            ret(1.)
        )
        .is_err()
    );
    assert!(
        DatedQuanto::new(
            id,
            ("EUR", "USD"),
            Strike::Fixed(1.),
            (d(360), d(360)),
            Call,
            ret(1.)
        )
        .is_err()
    );
}

#[test]
fn scaled_remote_cash_and_short_atm_time_value_are_not_rounded_away() {
    // At 40 standard deviations the marginal exercise probability is below
    // binary64's range; cash and sensitivities on the contractual shares are not.
    let mut b = Book::new(0);
    b.dom = df(DC::Act360, 0.);
    b.foreign = df(DC::Act360, 0.);
    b.q = df(DC::Act360, 0.);
    let c = [(d(360), mat(0.))];
    for (k, v, units, pv, delta, vega) in [
        (
            8.0_f64.exp(),
            0.04,
            1e250,
            9.918161730492287e-101,
            1.991066353836498e-98,
            1.9873346609152384e-96,
        ),
        (
            0.000004_f64.exp(),
            1e-14,
            1e250,
            9.128363245103e-109,
            3.655900963532823e-100,
            7.316366099427094e-92,
        ),
        (
            1.,
            1e-200,
            1e100,
            1. / std::f64::consts::TAU.sqrt(),
            5e99,
            1.9947114020071634e199,
        ),
    ] {
        b.s = var(DC::Act360, &[(360, v)]);
        let m = b.market(Some(1.), Quote::DomesticPerForeign, Joint::CommonClock(&c));
        let p = trade(Strike::Fixed(k), shares(units, 1.), 360, Call)
            .price(d(0), &m, &Fix::empty(&index()), true)
            .unwrap();
        near(p.pv, pv, 2e-11);
        let r = p.risk.unwrap();
        near(r.spot_delta, delta, 5e-12);
        near(r.residual_variance_delta, vega, 5e-12);
    }
}

#[test]
fn future_performance_does_not_need_pre_reset_variances_spot_or_carry() {
    let curve = |v| V::new(d(180), DC::Act360, vec![(d(360), v)]).unwrap();
    let mut b = Book::new(0);
    b.s = curve(0.045);
    b.x = curve(0.0648);
    b.foreign = D::from_log_discounts(d(180), DC::Act360, vec![(d(360), -0.0175)]).unwrap();
    b.q = D::from_log_discounts(d(180), DC::Act360, vec![(d(360), -0.01)]).unwrap();
    let c = [(d(360), mat(0.65))];
    let m = b.market(
        None,
        Quote::DomesticPerForeign,
        Joint::CalendarDays {
            correlations: &c,
            max_days: 180,
        },
    );
    let h = Fix::empty(&index());
    let p = trade(reset(1.), ret(1.), 360, Call)
        .price(d(0), &m, &h, true)
        .unwrap();
    near(p.pv, 0.06499709906869461, 4e-14);
    assert_eq!(p.risk.unwrap().pre_reset_covariance_delta, 0.);
    assert!(
        trade(reset(1.), shares(1., 1.), 360, Call)
            .price(d(0), &m, &h, true)
            .is_err()
    );
}

#[test]
fn zero_weight_on_seasoned_reset_needs_no_anchor_for_share_cash() {
    let b = Book::new(0);
    let c = [(d(360), mat(0.65))];
    let h = Fix::empty(&index());
    let m = b.market(
        Some(100.),
        Quote::DomesticPerForeign,
        Joint::CommonClock(&c),
    );
    for w in [Call, Put] {
        let s = shares(1., 1.);
        let p = trade(reset(0.), s, 360, w)
            .price(d(270), &m, &h, true)
            .unwrap();
        let k0 = trade(Strike::Fixed(0.), s, 360, w)
            .price(d(270), &m, &h, true)
            .unwrap();
        assert_eq!(p, k0);
        let expected = if w == Call {
            100. * (0.25 * (-0.08 + 0.035 - 0.02 - 0.65 * 0.3 * 0.36_f64)).exp()
        } else {
            0.
        };
        near(p.pv, expected, 2e-15);
        assert_eq!(p.risk.unwrap().residual_variance_delta, 0.);
    }
    assert!(
        matches!(trade(reset(0.),ret(1.),360,Call).price(d(270),&m,&h,true),Err(QuantoError::MissingFixing(x)) if x==d(180))
    );
}
