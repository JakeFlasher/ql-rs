use RealizedVariancePayoff::*;
use ql_ad::{Dual, Dual2, Real};
use ql_exotics::*;
use ql_instruments::{
    DatedEquityIndex, EquityDiscountCurve, EquityFixings, EquityVarianceCurve, SwapValuationDates,
};
use ql_models::{HestonParams, PiecewiseTimeDependentHestonModel, PtdHestonPiece};
use ql_time::{BitsetCalendar, Date, DayCounter};
use std::sync::Arc;
fn d(i: i32) -> Date {
    Date::from_ymd(2025, 1, 2).unwrap().add_days(i)
}
fn index() -> DatedEquityIndex {
    DatedEquityIndex::price_index("CLOSE", Arc::new(BitsetCalendar::null_calendar())).unwrap()
}
fn funding<T: Real>(at: i32, r: T) -> EquityDiscountCurve<T> {
    EquityDiscountCurve::from_log_discounts(
        d(at),
        DayCounter::Act365Fixed,
        vec![(d(at + 730), -r * 2.)],
    )
    .unwrap()
}
fn market<'a, T: Real>() -> VarianceSwapMarket<'a, T> {
    VarianceSwapMarket {
        spot: None,
        dynamics: None,
        history: VarianceHistory::None,
        todays_close: VarianceTodayClose::BookedOnly,
        dividend_yield: None,
        financing: None,
    }
}
fn cir<T: Real>(v: T, k: T, theta: T, sigma: T, rho: T) -> PiecewiseTimeDependentHestonModel<T> {
    PiecewiseTimeDependentHestonModel::new(
        v,
        vec![0., 3.],
        vec![PtdHestonPiece::from_heston(&HestonParams {
            v0: v,
            kappa: k,
            theta,
            sigma_v: sigma,
            rho,
        })],
    )
}
fn close(x: f64, y: f64, t: f64) {
    assert!(
        (x - y).abs() <= t,
        "{x:.16e} != {y:.16e}, error={:.2e}",
        (x - y).abs()
    )
}
fn ore(rho: f64, start: i32, end: i32, mode: usize) -> DatedNonlinearVarianceValue<f64> {
    let c = DayCounter::Act365Fixed;
    let i = index();
    let model = cir(0.025, 1.15, 0.065, 0.37, rho);
    let r = funding(0, 0.05);
    let op = DatedVarianceSwap::from_quote(
        i.clone(),
        VarianceObservations::Continuous {
            start: d(start),
            end: d(end),
        },
        d(end),
        VarianceAnnualization::Elapsed(DayCounter::ActActIsda),
        VarianceTradeQuote::VariancePoints {
            strike_points: 550.,
            signed_notional_per_point: 125.,
        },
    )
    .unwrap();
    let m = VarianceSwapMarket {
        history: if start < 0 {
            VarianceHistory::QuadraticVariation {
                index: &i,
                from: d(start),
                through: d(0),
                variation: 0.00112575391275177,
            }
        } else {
            VarianceHistory::None
        },
        dynamics: Some(VarianceDynamics::Heston {
            model: &model,
            origin: d(0),
            clock: &c,
            observed_variance: None,
        }),
        ..market()
    };
    let p = match mode {
        0 => CappedFlooredSwap {
            floor: None,
            cap: None,
        },
        1 => VolatilitySwap {
            strike_vol: 0.055_f64.sqrt(),
            signed_notional_per_decimal_vol: 12500.,
        },
        2 => Cap { level: 0.055 },
        3 => Floor { level: 0.055 },
        4 => Cap { level: 0.06875 },
        5 => Floor { level: 0.04125 },
        _ => CappedFlooredSwap {
            floor: Some(0.04125),
            cap: Some(0.06875),
        },
    };
    op.price_nonlinear(
        d(0),
        SwapValuationDates::at(d(0)),
        &r,
        &m,
        p,
        Default::default(),
    )
    .unwrap()
}
#[test]
fn forward_and_seasoned_actual_cir_payment() {
    // Linked ORE has a small Fourier error on the cap. These controls invert
    // the same true transform independently (55-digit de Hoog).
    for (start, end, vol, c, p) in [
        (
            0,
            365,
            0.19326823837377037,
            7233.159155762448,
            23605.19189683013,
        ),
        (
            180,
            365,
            0.2025319143425916,
            14449.28418355234,
            23000.62901105972,
        ),
        (
            -90,
            180,
            0.15057040138008625,
            550.5357755330993,
            37717.10787145468,
        ),
    ] {
        let v = ore(-0.8, start, end, 1);
        close(v.fair_volatility.unwrap(), vol, 3e-12);
        assert!(vol < v.fair_variance.unwrap().sqrt());
        close(ore(-0.8, start, end, 2).npv, c, 0.00001);
        close(ore(0.75, start, end, 3).npv, p, 0.00001);
    }
}
#[test]
fn frequency_and_observation_type_change_the_nonlinear_claim() {
    let pay = d(360);
    let r = funding(0, 0.02 * 365. / 360.);
    let c = DayCounter::Act360;
    let v = EquityVarianceCurve::new(d(0), c.clone(), vec![(pay, 0.04)]).unwrap();
    let m = VarianceSwapMarket {
        dynamics: Some(VarianceDynamics::Deterministic(&v)),
        financing: Some(&r),
        ..market()
    };
    for (n, price, vol) in [
        (0, 0., 0.2),
        (1, 0.01935765796153147, 0.1595769121605731),
        (4, 0.01082682265892902, 0.187997120597325),
        (12, 0.006424925641919201, 0.1958811208628435),
    ] {
        let o = if n == 0 {
            VarianceObservations::Continuous {
                start: d(0),
                end: pay,
            }
        } else {
            VarianceObservations::Sampled((0..=n).map(|k| d(360 * k / n)).collect())
        };
        let m = VarianceSwapMarket {
            spot: Some(100.),
            todays_close: VarianceTodayClose::SpotIfUnpublished,
            ..m
        };
        let tr = DatedVarianceSwap::new(
            index(),
            o,
            pay,
            VarianceAnnualization::Elapsed(c.clone()),
            0.04,
            1.,
        )
        .unwrap();
        let value = |p| {
            tr.price_nonlinear(
                d(0),
                SwapValuationDates::at(d(0)),
                &r,
                &m,
                p,
                Default::default(),
            )
            .unwrap()
        };
        close(value(Cap { level: 0.04 }).payment_amount, price, 3e-11);
        close(
            value(Floor { level: 0.04 }).floor_rate.unwrap(),
            price,
            3e-11,
        );
        close(
            value(VolatilitySwap {
                strike_vol: 0.,
                signed_notional_per_decimal_vol: 1.,
            })
            .payment_amount,
            vol,
            2e-12,
        );
    }
}

#[test]
fn forward_absorption_has_an_atom_and_partly_sampled_return_keeps_its_anchor() {
    let i = index();
    let dc = DayCounter::Act360;
    let r = funding(0, 0.03);
    let mdl = cir(0.04, 0., 0., 0.8, 0.99);
    let model = VarianceSwapMarket {
        dynamics: Some(VarianceDynamics::Heston {
            model: &mdl,
            origin: d(0),
            clock: &dc,
            observed_variance: None,
        }),
        ..market()
    };
    let c = DatedVarianceSwap::new(
        i.clone(),
        VarianceObservations::Continuous {
            start: d(270),
            end: d(360),
        },
        d(362),
        VarianceAnnualization::Elapsed(dc.clone()),
        0.04,
        1.,
    )
    .unwrap();
    // P(V_start=0)=.8464817248906141. An absorbing start pays the zero atom,
    // not the strictly positive integrated law obtained by restarting at E[V_start].
    for (p, e) in [
        (Cap { level: 0.04 }, 0.03474427884179529),
        (
            VolatilitySwap {
                strike_vol: 0.,
                signed_notional_per_decimal_vol: 1.,
            },
            0.06680911569705533,
        ),
    ] {
        let x = c
            .price_nonlinear(
                d(0),
                SwapValuationDates::at(d(0)),
                &r,
                &model,
                p,
                Default::default(),
            )
            .unwrap();
        close(x.payment_amount, e, 4e-11);
    }
    let h =
        EquityFixings::try_new(&i, vec![(d(-40), 100.), (d(-10), 104.), (d(13), 200.)]).unwrap();
    let v = EquityVarianceCurve::new(
        d(0),
        DayCounter::Act365Fixed,
        vec![(d(13), 0.013), (d(80), 0.042)],
    )
    .unwrap();
    let live = VarianceSwapMarket {
        history: VarianceHistory::Closes(&h),
        spot: Some(96.),
        financing: Some(&r),
        dynamics: Some(VarianceDynamics::Deterministic(&v)),
        ..market()
    };
    let c = DatedVarianceSwap::new(
        i,
        VarianceObservations::Sampled([-40, -10, 13, 80].map(d).to_vec()),
        d(90),
        VarianceAnnualization::Elapsed(dc.clone()),
        0.16,
        150.,
    )
    .unwrap();
    for (p, rate) in [
        (Cap { level: 0.18 }, 0.04473094625922835),
        (Floor { level: 0.18 }, 0.07195599891585147),
        (
            VolatilitySwap {
                strike_vol: 0.,
                signed_notional_per_decimal_vol: 150.,
            },
            0.3512090527249437,
        ),
    ] {
        let v = c
            .price_nonlinear(
                d(0),
                SwapValuationDates::at(d(0)),
                &r,
                &live,
                p,
                Default::default(),
            )
            .unwrap();
        close(v.fair_variance.unwrap(), 0.15277494734337688, 1e-15);
        close(v.payment_amount, 150. * rate, 1e-8);
        close(v.npv, 150. * rate * (-0.03_f64 * 90. / 365.).exp(), 1e-8)
    }
}
#[test]
fn cap_original_currency_risk_has_conditional_state_strike_and_cross_gamma() {
    type A = Dual2<2>;
    let a = A::from_f64;
    let c = DayCounter::Act365Fixed;
    let r = funding(0, a(0.05));
    let mdl = cir(A::variable(0.025, 0), a(1.15), a(0.065), a(0.37), a(-0.4));
    let m = VarianceSwapMarket {
        dynamics: Some(VarianceDynamics::Heston {
            model: &mdl,
            origin: d(0),
            clock: &c,
            observed_variance: None,
        }),
        ..market()
    };
    let tr = DatedVarianceSwap::new(
        index(),
        VarianceObservations::Continuous {
            start: d(180),
            end: d(365),
        },
        d(365),
        VarianceAnnualization::Elapsed(c.clone()),
        a(0.07),
        a(1_250_000.),
    )
    .unwrap();
    let p = tr
        .price_nonlinear(
            d(0),
            SwapValuationDates::at(d(0)),
            &r,
            &m,
            Cap {
                level: A::variable(0.055, 1),
            },
            Default::default(),
        )
        .unwrap()
        .npv;
    close(p.val, 14449.28418355234, 1e-5);
    close(p.d1[0], 305783.55663456, 0.05);
    close(p.d1[1], -378331.45584385, 0.05);
    close(p.d2[0][0], 1659200.52267, 1.);
    close(p.d2[1][1], 9508609.85889, 2.);
    close(p.d2[0][1], -5059490.63572, 1.);
    close(p.d2[1][0], p.d2[0][1], 1e-8);
}
#[test]
fn zero_diffusion_and_small_positive_risk_are_not_an_option_on_the_mean() {
    type A = Dual2<1>;
    let a = A::from_f64;
    let theta = a(0.04);
    let dc = DayCounter::Act360;
    let r = funding(0, a(0.));
    let c = DatedVarianceSwap::new(
        index(),
        VarianceObservations::Continuous {
            start: d(0),
            end: d(360),
        },
        d(360),
        VarianceAnnualization::Elapsed(dc.clone()),
        theta,
        a(1.),
    )
    .unwrap();
    let vol = VolatilitySwap {
        strike_vol: a(0.2),
        signed_notional_per_decimal_vol: a(1.),
    };
    let cap = Cap { level: theta };
    let price = |sigma: A, p| {
        let h = cir(theta, a(0.), theta, sigma, a(-0.7));
        c.price_nonlinear(
            d(0),
            SwapValuationDates::at(d(0)),
            &r,
            &VarianceSwapMarket {
                dynamics: Some(VarianceDynamics::Heston {
                    model: &h,
                    origin: d(0),
                    clock: &dc,
                    observed_variance: None,
                }),
                ..market()
            },
            p,
            Default::default(),
        )
    };
    let v = price(A::variable(0., 0), vol).unwrap().payment_amount;
    close(v.val, 0., 4e-17);
    close(v.d1[0], 0., 0.);
    close(v.d2[0][0], -1. / (12. * 0.2), 2e-15);
    assert!(matches!(
        price(A::variable(0., 0), cap),
        Err(NonlinearVarianceError::BoundaryRisk)
    ));
    // As xi→0, sd(I)=xi sqrt(v0/3) and the true ATM call/sd tends to phi(0).
    let s = 1e-10;
    let small = price(A::variable(s, 0), cap).unwrap().payment_amount;
    let slope = (0.04_f64 / (3. * 2. * std::f64::consts::PI)).sqrt();
    close(small.val / s, slope, 1e-8);
    close(small.d1[0], slope, 1e-7);
}
#[test]
fn conditional_observations_payable_lazy_and_finite_work() {
    let c = DayCounter::Act365Fixed;
    let r = funding(0, -0.01);
    let i = index();
    let tr = DatedVarianceSwap::new(
        i.clone(),
        VarianceObservations::Continuous {
            start: d(-185),
            end: d(180),
        },
        d(200),
        VarianceAnnualization::Elapsed(c.clone()),
        0.04,
        100.,
    )
    .unwrap();
    let cap = Cap { level: 0.012 };
    assert!(matches!(
        tr.price_nonlinear(
            d(0),
            SwapValuationDates::at(d(0)),
            &r,
            &market(),
            cap,
            Default::default()
        ),
        Err(NonlinearVarianceError::Trade(
            DatedVarianceSwapError::MissingVariation
        ))
    ));
    let mdl = cir(0.04, 0.4, 0.05, 0.6, 0.1);
    let m = VarianceSwapMarket {
        history: VarianceHistory::QuadraticVariation {
            index: &i,
            from: d(-185),
            through: d(0),
            variation: 0.017,
        },
        dynamics: Some(VarianceDynamics::Heston {
            model: &mdl,
            origin: d(0),
            clock: &c,
            observed_variance: None,
        }),
        ..market()
    };
    let b = VarianceTransformOptions {
        max_evaluations: 0,
        ..Default::default()
    };
    let y = tr
        .price_nonlinear(d(0), SwapValuationDates::at(d(0)), &r, &m, cap, b)
        .unwrap();
    close(
        y.payment_amount,
        100. * (y.fair_variance.unwrap() - 0.012),
        1e-15,
    );
    assert_eq!(y.evaluations, 0);
    assert!(matches!(
        tr.price_nonlinear(
            d(0),
            SwapValuationDates::at(d(0)),
            &r,
            &m,
            Cap { level: 0.04 },
            b
        ),
        Err(NonlinearVarianceError::WorkLimit)
    ));
    let booked = VarianceSwapMarket {
        history: VarianceHistory::QuadraticVariation {
            index: &i,
            from: d(-185),
            through: d(180),
            variation: 0.035,
        },
        ..market()
    };
    let due = SwapValuationDates {
        include_settlement_payments: true,
        ..SwapValuationDates::at(d(200))
    };
    let p = tr
        .price_nonlinear(
            d(200),
            due,
            &r,
            &booked,
            NakedCollar {
                floor: 0.04,
                cap: 0.05,
            },
            b,
        )
        .unwrap();
    close(p.npv, 0.5, 1e-15);
    let x = tr
        .price_nonlinear(
            d(200),
            SwapValuationDates::at(d(200)),
            &r,
            &market(),
            cap,
            b,
        )
        .unwrap();
    assert_eq!(x.fair_variance, None);
    assert_eq!(x.npv, 0.);
}
#[test]
fn stochastic_sample_law_is_not_manufactured_from_hestons_two_moments() {
    let r = funding(0, 0.02);
    let t = DayCounter::Act365Fixed;
    let c = DatedVarianceSwap::new(
        index(),
        VarianceObservations::Sampled([0, 365].map(d).to_vec()),
        d(368),
        VarianceAnnualization::Elapsed(t.clone()),
        0.03,
        1.,
    )
    .unwrap();
    let test = |sigma, p| {
        let h = cir(0.04, 0.7, 0.04, sigma, -0.75);
        let m = VarianceSwapMarket {
            spot: Some(110.),
            todays_close: VarianceTodayClose::SpotIfUnpublished,
            dynamics: Some(VarianceDynamics::Heston {
                model: &h,
                origin: d(0),
                clock: &t,
                observed_variance: None,
            }),
            financing: Some(&r),
            ..market()
        };
        c.price_nonlinear(
            d(0),
            SwapValuationDates::at(d(0)),
            &r,
            &m,
            p,
            Default::default(),
        )
    };
    close(
        test(0., Cap { level: 0.04 }).unwrap().payment_amount,
        0.01935765796153147,
        2e-15,
    );
    // One unfinished stochastic Heston return uses the true Heston return law
    // (0.02737962730221485, not the moment-matched Gaussian 0.02377729947874438).
    close(
        test(0.42, Cap { level: 0.04 }).unwrap().payment_amount,
        0.02737962730221485,
        3e-11,
    );
    // More than two unfinished stochastic returns use the CTMC approximation,
    // while the unbounded linear variance swap still prices exactly.
    let c3 = DatedVarianceSwap::new(
        index(),
        VarianceObservations::Sampled([0, 120, 240, 365].map(d).to_vec()),
        d(368),
        VarianceAnnualization::Elapsed(t.clone()),
        0.03,
        1.,
    )
    .unwrap();
    let test3 = |p| {
        let h = cir(0.04, 0.7, 0.04, 0.42, -0.75);
        let m = VarianceSwapMarket {
            spot: Some(110.),
            todays_close: VarianceTodayClose::SpotIfUnpublished,
            dynamics: Some(VarianceDynamics::Heston {
                model: &h,
                origin: d(0),
                clock: &t,
                observed_variance: None,
            }),
            financing: Some(&r),
            ..market()
        };
        c3.price_nonlinear(
            d(0),
            SwapValuationDates::at(d(0)),
            &r,
            &m,
            p,
            Default::default(),
        )
    };
    let cap3 = test3(Cap { level: 0.04 }).unwrap();
    assert!(cap3.evaluations > 0);
    let cap3_rate = cap3.cap_rate.unwrap();
    let fv3 = cap3.fair_variance.unwrap();
    assert!(cap3_rate.is_finite() && cap3_rate > 0.0 && cap3_rate < fv3);
    assert!(
        test3(CappedFlooredSwap {
            floor: None,
            cap: None
        })
        .is_ok()
    );
}
#[test]
fn tiny_nonzero_vol_of_vol_and_quoted_sqrt_keep_original_cash() {
    let t = DayCounter::Act360;
    let i = index();
    let r = funding(0, 0.);
    let c = DatedVarianceSwap::new(
        i.clone(),
        VarianceObservations::Continuous {
            start: d(0),
            end: d(360),
        },
        d(362),
        VarianceAnnualization::Elapsed(t.clone()),
        0.04,
        1e180,
    )
    .unwrap();
    let mdl = cir(0.04, 0., 0., 1e-175, 0.);
    let m = VarianceSwapMarket {
        dynamics: Some(VarianceDynamics::Heston {
            model: &mdl,
            origin: d(0),
            clock: &t,
            observed_variance: None,
        }),
        ..market()
    };
    let p = c
        .price_nonlinear(
            d(0),
            SwapValuationDates::at(d(0)),
            &r,
            &m,
            Cap { level: 0.04 },
            Default::default(),
        )
        .unwrap();
    close(
        p.payment_amount,
        1e5 * (0.04_f64 / (6. * std::f64::consts::PI)).sqrt(),
        2e-8,
    );
    let known = VarianceSwapMarket {
        history: VarianceHistory::QuadraticVariation {
            index: &i,
            from: d(0),
            through: d(360),
            variation: 0.04,
        },
        ..market()
    };
    let v = c
        .price_nonlinear(
            d(360),
            SwapValuationDates::at(d(360)),
            &r,
            &known,
            VolatilitySwap {
                strike_vol: 0.2,
                signed_notional_per_decimal_vol: 1e18,
            },
            Default::default(),
        )
        .unwrap();
    close(v.fair_volatility.unwrap(), 0.2, 0.);
    // sqrt(binary64(.04)) minus binary64(.2), in currency, not 0.
    close(v.payment_amount, -9.020562075079397, 1e-13);
}
#[test]
fn linked_quantlib_spot_integral_is_not_a_forward_start_pricer() {
    let t = DayCounter::Act360;
    let i = index();
    let r = funding(0, 0.035 * 365. / 360.);
    let h = cir(2., 2., 0.01, 0.1, -0.5);
    let obs = VarianceSwapMarket {
        dynamics: Some(VarianceDynamics::Heston {
            model: &h,
            origin: d(0),
            clock: &t,
            observed_variance: None,
        }),
        ..market()
    };
    let fix = |s, e| {
        let a = t.year_fraction(d(s), d(e), None, None);
        let tr = DatedVarianceSwap::new(
            i.clone(),
            VarianceObservations::Continuous {
                start: d(s),
                end: d(e),
            },
            d(e),
            VarianceAnnualization::Elapsed(t.clone()),
            0.,
            10000. * a,
        )
        .unwrap();
        tr.price_nonlinear(
            d(0),
            SwapValuationDates::at(d(0)),
            &r,
            &obs,
            Cap { level: 0.05 / a },
            Default::default(),
        )
    };
    close(fix(0, 540).unwrap().npv, 8638.95676634789, 2e-8);
    close(fix(270, 540).unwrap().npv, 1233.2864630798493, 2e-8);
    assert!(matches!(
        fix(-180, 540),
        Err(NonlinearVarianceError::Trade(
            DatedVarianceSwapError::MissingVariation
        ))
    ));
}
#[test]
fn positive_wing_cash_and_digital_density_risk_survive_put_parity_cancellation() {
    type A = Dual2<1>;
    let a = A::from_f64;
    let t = DayCounter::Act365Fixed;
    let r = funding(0, a(0.));
    let mdl = cir(a(0.04), a(1.3), a(0.04), a(0.04), a(-0.9));
    let m = VarianceSwapMarket {
        dynamics: Some(VarianceDynamics::Heston {
            model: &mdl,
            origin: d(0),
            clock: &t,
            observed_variance: None,
        }),
        ..market()
    };
    let c = DatedVarianceSwap::new(
        index(),
        VarianceObservations::Continuous {
            start: d(0),
            end: d(365),
        },
        d(365),
        VarianceAnnualization::Elapsed(t.clone()),
        a(0.055),
        a(1e20),
    )
    .unwrap();
    let x = c
        .price_nonlinear(
            d(0),
            SwapValuationDates::at(d(0)),
            &r,
            &m,
            Cap {
                level: A::variable(0.07, 0),
            },
            Default::default(),
        )
        .unwrap()
        .npv;
    // Independent 92-digit inversions of put, CDF and density in strike.
    close(x.val, 14.266645150508493, 3e-10);
    close(x.d1[0], -26607.936850152768, 1e-5);
    close(x.d2[0][0], 49171804.50697465, 0.01);
}
#[test]
fn small_explosion_radius_active_zero_variance_dual_and_deep_otm_centered_nonnegativity() {
    // (a) Continuous CIR cap with explosion threshold a_explosion < 1/3.
    let dc = DayCounter::Act360;
    let i = index();
    let r4 =
        EquityDiscountCurve::from_log_discounts(d(0), DayCounter::Act365Fixed, vec![(d(1600), 0.)])
            .unwrap();
    let mdl = cir(0.005, 0.2, 0.005, 2.0, -0.5);
    let m4 = VarianceSwapMarket {
        dynamics: Some(VarianceDynamics::Heston {
            model: &mdl,
            origin: d(0),
            clock: &dc,
            observed_variance: None,
        }),
        ..market()
    };
    let tr4 = DatedVarianceSwap::new(
        i.clone(),
        VarianceObservations::Continuous {
            start: d(0),
            end: d(1440),
        },
        d(1440),
        VarianceAnnualization::Elapsed(dc.clone()),
        0.005,
        1.,
    )
    .unwrap();
    let cap_val = tr4
        .price_nonlinear(
            d(0),
            SwapValuationDates::at(d(0)),
            &r4,
            &m4,
            Cap { level: 0.25 },
            Default::default(),
        )
        .unwrap();
    let floor_val = tr4
        .price_nonlinear(
            d(0),
            SwapValuationDates::at(d(0)),
            &r4,
            &m4,
            Floor { level: 0.25 },
            Default::default(),
        )
        .unwrap();
    let c_rate = cap_val.cap_rate.unwrap();
    let f_rate = floor_val.floor_rate.unwrap();
    assert!(c_rate > 0. && c_rate.is_finite());
    close(c_rate - f_rate, 0.005 - 0.25, 2e-10);

    // (b) Active zero-variance period in Dual<1> preserves complex phase derivatives.
    type D1 = Dual<1>;
    let v1 = D1::variable(0.0, 0);
    let v2 = D1::from_f64(0.04);
    let r_d = EquityDiscountCurve::from_log_discounts(
        d(0),
        dc.clone(),
        vec![(d(180), D1::from_f64(0.0)), (d(360), D1::from_f64(-0.02))],
    )
    .unwrap();
    let vc =
        EquityVarianceCurve::new(d(0), dc.clone(), vec![(d(180), v1), (d(360), v1 + v2)]).unwrap();
    let m_d = VarianceSwapMarket {
        spot: Some(D1::from_f64(100.0)),
        todays_close: VarianceTodayClose::SpotIfUnpublished,
        dynamics: Some(VarianceDynamics::Deterministic(&vc)),
        financing: Some(&r_d),
        ..market()
    };
    let tr_d = DatedVarianceSwap::new(
        i.clone(),
        VarianceObservations::Sampled(vec![d(0), d(180), d(360)]),
        d(360),
        VarianceAnnualization::Elapsed(dc.clone()),
        D1::from_f64(0.04),
        D1::from_f64(1.0),
    )
    .unwrap();
    let fl_d = tr_d
        .price_nonlinear(
            d(0),
            SwapValuationDates::at(d(0)),
            &r_d,
            &m_d,
            Floor {
                level: D1::from_f64(0.04),
            },
            Default::default(),
        )
        .unwrap()
        .floor_rate
        .unwrap();
    let cp_d = tr_d
        .price_nonlinear(
            d(0),
            SwapValuationDates::at(d(0)),
            &r_d,
            &m_d,
            Cap {
                level: D1::from_f64(0.04),
            },
            Default::default(),
        )
        .unwrap()
        .cap_rate
        .unwrap();
    let erf_inv_sqrt2 = 2.0 * 1.0_f64.norm_cdf() - 1.0;
    close(fl_d.d[0], -erf_inv_sqrt2, 1e-10);
    close(cp_d.d[0], 1.0 - erf_inv_sqrt2, 1e-10);

    // (c) Deep-OTM centered_option clamps sub-tolerance negative truncation noise to >= 0.0.
    let r1 = funding(0, 0.0);
    let mdl_c = cir(0.04, 1.0, 0.04, 0.01, 0.0);
    let m_c = VarianceSwapMarket {
        dynamics: Some(VarianceDynamics::Heston {
            model: &mdl_c,
            origin: d(0),
            clock: &dc,
            observed_variance: None,
        }),
        ..market()
    };
    let tr_c = DatedVarianceSwap::new(
        i,
        VarianceObservations::Continuous {
            start: d(0),
            end: d(360),
        },
        d(360),
        VarianceAnnualization::Elapsed(dc.clone()),
        0.04,
        1.0,
    )
    .unwrap();
    let sd_est = 0.01 * (0.04_f64 * (2.0 * (-1.0_f64).exp() + 2.0 * 1.0 - 2.0) / 1.0).sqrt();
    for mult in [9.5, 10.5, 11.2, 11.8] {
        let low_strike = 0.04 - mult * sd_est;
        let high_strike = 0.04 + mult * sd_est;
        let fl = tr_c
            .price_nonlinear(
                d(0),
                SwapValuationDates::at(d(0)),
                &r1,
                &m_c,
                Floor { level: low_strike },
                Default::default(),
            )
            .unwrap();
        let cp = tr_c
            .price_nonlinear(
                d(0),
                SwapValuationDates::at(d(0)),
                &r1,
                &m_c,
                Cap { level: high_strike },
                Default::default(),
            )
            .unwrap();
        assert!(fl.floor_rate.unwrap() >= 0.0 && fl.npv >= 0.0);
        assert!(cp.cap_rate.unwrap() >= 0.0 && cp.npv >= 0.0);
    }
}

#[test]
fn one_squared_return_keeps_small_floor_cash_and_density() {
    type D = Dual2<2>;
    let c = D::from_value;
    let dc = DayCounter::Act365Fixed;
    let variance = EquityVarianceCurve::new(d(0), dc.clone(), vec![(d(365), c(0.04))]).unwrap();
    let value = |drift, h, n| {
        let trade = DatedVarianceSwap::new(
            index(),
            VarianceObservations::Sampled(vec![d(0), d(365)]),
            d(365),
            VarianceAnnualization::Elapsed(dc.clone()),
            c(0.04),
            c(n),
        )
        .unwrap();
        let r = funding(0, D::variable(0.02 + drift, 1));
        trade
            .price_nonlinear(
                d(0),
                SwapValuationDates::at(d(0)),
                &funding(0, c(0.)),
                &VarianceSwapMarket {
                    spot: Some(c(100.)),
                    todays_close: VarianceTodayClose::SpotIfUnpublished,
                    financing: Some(&r),
                    dynamics: Some(VarianceDynamics::Deterministic(&variance)),
                    ..market()
                },
                Floor {
                    level: D::variable(h, 0),
                },
                Default::default(),
            )
            .unwrap()
    };

    // As h tends to zero, P(X² < h) ~ 2 sqrt(h) p_X(0) for X ~ N(mu, .04).
    for (h, n) in [
        (4e-22_f64, 1e100),
        (4e-122, 1e100),
        (4e-222, 1e100),
        (4e-310, 1e152),
        (f64::from_bits(1), 1e100),
    ] {
        let x = value(0., h, n);
        let density = 1. / (0.2 * std::f64::consts::TAU.sqrt());
        let delta = 2. * h.sqrt() * density;
        let floor = x.floor_rate.unwrap();
        close(floor.d1[0] / delta, 1., 1e-13);
        close(floor.d2[0][0] / (density / h.sqrt()), 1., 1e-13);
        let cash = h * n * delta * (2. / 3.);
        close(x.npv.val, cash, cash * 1e-13 + f64::from_bits(1));
        close(x.npv.d2[0][0] / (n * density / h.sqrt()), 1., 1e-13);
        assert_eq!(x.evaluations, 0);
    }

    // Independent integration of (h−x²) p_X(x) between its two roots.
    let f = value(0.1, 0.0016, 1.).floor_rate.unwrap();
    close(f.val, 0.00014976523403558087, 2e-18);
    close(f.d1[0], 0.14012492558797435, 2e-15);
    close(f.d1[1], -0.0003714322800897382, 1e-17);
    close(f.d2[0][0], 43.352609301705334, 5e-13);
    close(f.d2[0][1], -0.34566941046881414, 5e-15);
    close(f.d2[1][1], -0.002793151645034559, 5e-17);
}

#[test]
fn deterministic_variance_hurdles_preserve_the_linear_cash_units() {
    let c = DayCounter::Act365Fixed;
    let zero = funding(0, 0.);
    let curve =
        EquityVarianceCurve::new(d(0), c.clone(), vec![(d(365), f64::from_bits(1))]).unwrap();
    let model = cir(0.035, 800., 0., 0., 0.);
    let n = 1e300_f64;
    let dates = SwapValuationDates::at(d(0));
    for (a, b, law, expected) in [
        (
            0,
            1,
            VarianceDynamics::Deterministic(&curve),
            f64::from_bits(1) * n,
        ),
        (
            365,
            730,
            VarianceDynamics::Heston {
                model: &model,
                origin: d(0),
                clock: &c,
                observed_variance: None,
            },
            (n.ln() - 800.).exp() * 0.035 / 800.,
        ),
    ] {
        for sampled in [false, true] {
            let observations = if sampled {
                VarianceObservations::Sampled(vec![d(a), d(b)])
            } else {
                VarianceObservations::Continuous {
                    start: d(a),
                    end: d(b),
                }
            };
            let trade = DatedVarianceSwap::new(
                index(),
                observations,
                d(b),
                VarianceAnnualization::Elapsed(c.clone()),
                0.,
                n,
            )
            .unwrap();
            let m = VarianceSwapMarket {
                dynamics: Some(law),
                spot: Some(100.),
                todays_close: VarianceTodayClose::SpotIfUnpublished,
                financing: Some(&zero),
                ..market()
            };
            let linear = trade.price(d(0), dates, &zero, &m).unwrap();
            let value = |p| {
                trade
                    .price_nonlinear(d(0), dates, &zero, &m, p, Default::default())
                    .unwrap()
            };
            for p in [
                Cap { level: 0. },
                CappedFlooredSwap {
                    floor: Some(0.),
                    cap: Some(1.),
                },
            ] {
                let x = value(p);
                assert_eq!(x.fair_variance, linear.fair_variance);
                assert_eq!(x.payment_amount, linear.payment_amount);
                close(x.npv / expected, 1., 6e-14);
            }
            let v = value(VolatilitySwap {
                strike_vol: 0.,
                signed_notional_per_decimal_vol: 1e160,
            });
            // The sampled volatility is the absolute Gaussian move. Its
            // drift is negligible at these variance scales.
            let ratio = if sampled {
                (2. / std::f64::consts::PI).sqrt()
            } else {
                1.
            };
            close(v.npv / (expected.sqrt() * 1e10), ratio, 6e-14);
            if sampled && a == 0 {
                let at_money = value(Cap {
                    level: f64::from_bits(1),
                });
                // E[(Z²−1)+] = 2 phi(1), though even the rate rounds to zero.
                close(
                    at_money.payment_amount / expected,
                    2. * 1_f64.norm_pdf(),
                    1e-14,
                );
            }
        }
    }
}

#[test]
fn subnormal_gaussian_hurdles_keep_absolute_and_relative_strike_slopes() {
    use ql_ad::TapeScope;
    fn price<T: Real>(h: T, cap: bool) -> T {
        let c = T::from_f64;
        let dc = DayCounter::Act365Fixed;
        let curve = EquityVarianceCurve::new(d(0), dc.clone(), vec![(d(365), c(h.val()))]).unwrap();
        let t = DatedVarianceSwap::new(
            index(),
            VarianceObservations::Sampled(vec![d(0), d(1)]),
            d(1),
            VarianceAnnualization::Elapsed(dc),
            c(0.),
            c(1e300),
        )
        .unwrap();
        let zero = funding(0, c(0.));
        t.price_nonlinear(
            d(0),
            SwapValuationDates::at(d(0)),
            &zero,
            &VarianceSwapMarket {
                spot: Some(c(100.)),
                todays_close: VarianceTodayClose::SpotIfUnpublished,
                financing: Some(&zero),
                dynamics: Some(VarianceDynamics::Deterministic(&curve)),
                ..market()
            },
            if cap {
                Cap { level: h }
            } else {
                Floor { level: h }
            },
            Default::default(),
        )
        .unwrap()
        .npv
    }

    // At level h, RV/h tends to Z². The cap slope is −P(|Z|>1).
    for cap in [false, true] {
        let h = f64::from_bits(1);
        let x = price(Dual { val: h, d: [1., h] }, cap);
        let slope = if cap { 0. } else { 1. } - 2. * (-1_f64).norm_cdf();
        close(x.d[0] / 1e300, slope, 2e-15);
        close(x.d[1] / (h * 1e300), slope, 2e-15);
        let guard = TapeScope::guard();
        let k = TapeScope::with_active(|t| t.variable(h));
        let y = price(k, cap);
        let g = TapeScope::gradient_from(y);
        close(g.get(k.idx as usize) / 1e300, slope, 2e-15);
        drop(guard);
    }
}

#[test]
fn stiff_heston_reset_distinguishes_projected_and_observed_variance() {
    let c = DayCounter::Act365Fixed;
    let zero = funding(0, 0.);
    let r = funding(0, 0.02);
    let k = 1e20;
    // At rho=1 and sigma=2*k the log martingale loading reduces to
    // exp(−k(T−s)). The financing exactly offsets half the integrated mean.
    let model = cir(0.04, k, 0.04, 2. * k, 1.);
    let mark = |start, today, observed| {
        let t = DatedVarianceSwap::new(
            index(),
            VarianceObservations::Sampled(vec![d(start), d(start + 365)]),
            d(start + 365),
            VarianceAnnualization::Elapsed(c.clone()),
            0.,
            k,
        )
        .unwrap();
        let m = VarianceSwapMarket {
            spot: Some(100.),
            todays_close: VarianceTodayClose::SpotIfUnpublished,
            financing: Some(&r),
            dynamics: Some(VarianceDynamics::Heston {
                model: &model,
                origin: d(0),
                clock: &c,
                observed_variance: observed,
            }),
            ..market()
        };
        t.price(d(today), SwapValuationDates::at(d(today)), &zero, &m)
            .unwrap()
            .npv
    };
    close(mark(0, 0, None), 0.02, 1e-16);
    // The projected reset contributes Var(V_start)/(4*k²), doubling the
    // log-return variance. Observing the state removes that term.
    close(mark(365, 0, None), 0.04, 1e-16);
    close(mark(365, 365, Some(0.04)), 0.02, 1e-16);

    let frozen = PiecewiseTimeDependentHestonModel::new(
        0.04,
        vec![0., 1., 2.],
        vec![
            PtdHestonPiece {
                kappa: k,
                theta: 0.04,
                sigma_v: 0.5,
                rho: 0.,
            },
            PtdHestonPiece {
                kappa: 0.,
                theta: 0.,
                sigma_v: 0.,
                rho: 0.,
            },
        ],
    );
    let t = DatedVarianceSwap::new(
        index(),
        VarianceObservations::Continuous {
            start: d(365),
            end: d(730),
        },
        d(730),
        VarianceAnnualization::Elapsed(c.clone()),
        0.04,
        k.sqrt(),
    )
    .unwrap();
    let m = VarianceSwapMarket {
        dynamics: Some(VarianceDynamics::Heston {
            model: &frozen,
            origin: d(0),
            clock: &c,
            observed_variance: None,
        }),
        ..market()
    };
    let p = t
        .price_nonlinear(
            d(0),
            SwapValuationDates::at(d(0)),
            &zero,
            &m,
            Cap { level: 0.04 },
            Default::default(),
        )
        .unwrap();
    // Frozen I=V_start. For the stationary CIR gamma law the ATM call is
    // sd/sqrt(2*pi) up to relative O(1/k), where sd²=0.04*0.5²/(2*k).
    close(p.npv, (0.005 / std::f64::consts::TAU).sqrt(), 2e-15);
}

#[test]
fn nonlinear_wing_trials_restore_the_tape_and_preserve_the_strike_hessian() {
    use ql_ad::{TapeScope, TapeVar};
    let guard = TapeScope::guard_with_hessian();
    let [v, k] = TapeScope::with_active(|t| [t.input(0.04), t.input(0.07)]);
    let c = TapeVar::from_f64;
    let dc = DayCounter::Act365Fixed;
    let zero = funding(0, c(0.));
    let model = cir(v, c(1.3), c(0.04), c(0.04), c(-0.75));
    let m = VarianceSwapMarket {
        dynamics: Some(VarianceDynamics::Heston {
            model: &model,
            origin: d(0),
            clock: &dc,
            observed_variance: None,
        }),
        ..market()
    };
    let t = DatedVarianceSwap::new(
        index(),
        VarianceObservations::Continuous {
            start: d(0),
            end: d(365),
        },
        d(365),
        VarianceAnnualization::Elapsed(dc.clone()),
        c(0.04),
        c(1e20),
    )
    .unwrap();
    let price = |max_evaluations| {
        t.price_nonlinear(
            d(0),
            SwapValuationDates::at(d(0)),
            &zero,
            &m,
            Cap { level: k },
            VarianceTransformOptions {
                max_evaluations,
                ..Default::default()
            },
        )
    };
    TapeScope::set_mark();
    let before = TapeScope::with_active(|t| (t.len(), t.mark()));
    assert!(matches!(price(32), Err(NonlinearVarianceError::WorkLimit)));
    assert_eq!(before, TapeScope::with_active(|t| (t.len(), t.mark())));
    let p = price(4096).unwrap();
    let tape = guard.stop().unwrap();
    assert_eq!(tape.mark(), before.1);
    let (price, gradient, hessian) = tape.value_grad_and_hessian(&p.npv, &[v, k]);
    close(price, 14.266645150508493, 3e-10);
    close(gradient[1], -26607.936850152768, 1e-5);
    close(hessian[1][1], 49171804.50697465, 0.01);
}
