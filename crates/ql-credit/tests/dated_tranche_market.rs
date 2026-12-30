use ql_ad::{Dual2, Real};
use ql_credit::{
    DatedSyntheticTranche, DatedTrancheMarket, ProtectionSide, SyntheticTrancheTerms,
    TrancheCalibrationSettings, TrancheError, TrancheGrid, TrancheMarketError,
    TranchePremiumTiming, TrancheProtectionTiming, TrancheQuotePillar,
};
use ql_curves::{FixedCouponPeriod, FlatForwardCurve, SwapValuationDates};
use ql_time::{Date, DayCounter};

fn day(n: i32) -> Date {
    Date::from_ymd(2024, 4, 2).unwrap().add_days(n)
}
fn period(a: i32, b: i32, lag: i32) -> FixedCouponPeriod {
    FixedCouponPeriod {
        accrual_start: day(a),
        accrual_end: day(b),
        payment_date: day(b + lag),
        reference_start: day(a),
        reference_end: day(b),
        fraction: f64::from(b - a) / 365.,
    }
}
fn terms<T: Real>(a: f64, d: f64, end: i32, run: T, up: T) -> SyntheticTrancheTerms<T> {
    SyntheticTrancheTerms {
        attachment: T::from_f64(a),
        detachment: T::from_f64(d),
        participation: T::one(),
        side: ProtectionSide::Buyer,
        protection_start: day(0),
        protection_end: day(end),
        running_spread: run,
        upfront_fraction: up,
        upfront_date: day(0),
        accrual_on_default: false,
    }
}
fn dates() -> SwapValuationDates {
    SwapValuationDates {
        include_settlement_payments: true,
        ..SwapValuationDates::at(day(0))
    }
}
fn grid() -> TrancheGrid<'static> {
    TrancheGrid {
        protection: TrancheProtectionTiming::CellEnd,
        premium: TranchePremiumTiming::Scheduled,
        ..Default::default()
    }
}
fn close(x: f64, y: f64, t: f64) {
    assert!((x - y).abs() <= t, "{x:.17e} vs {y:.17e}, tol {t:e}");
}

fn commercial() -> DatedTrancheMarket {
    // QuantLib TARGET coupon rolls. Independent capped-loss mixture,
    // exp(-.021t) discounts, 500bp running, no accrued-on-default.
    let days = [
        0, 91, 183, 275, 365, 456, 548, 640, 730, 821, 913, 1007, 1095, 1186, 1280, 1371, 1462,
        1553, 1644, 1736, 1827,
    ];
    let ks = [0., 0.02, 0.06, 0.12, 0.3, 0.6];
    let up = [
        [
            0.614731967973749,
            -0.026374084647196844,
            -0.036744784193548964,
            -0.03674478419354894,
            -0.03674478419354897,
        ],
        [
            0.605236993929522,
            0.537282275511479,
            -0.10745091690806914,
            -0.1074509169080692,
            -0.10745091690806917,
        ],
        [
            0.5967264691995839,
            0.5315047029469093,
            0.2017230048183542,
            -0.17481202063647336,
            -0.1748120206364733,
        ],
    ];
    let mean = |n: i32| -0.6 * (-0.035 * f64::from(n) / 365.).exp_m1();
    let mut pillars = vec![];
    for (h, i) in [4, 12, 20].into_iter().enumerate() {
        let ps: Vec<_> = days[..=i]
            .windows(2)
            .map(|w| period(w[0], w[1], 0))
            .collect();
        let tranches = ks
            .windows(2)
            .enumerate()
            .map(|(j, w)| {
                let mut x = terms(w[0], w[1], days[i], 0.05, up[h][j]);
                // Same original commercial quote for the two sides, and fair
                // fractions do not depend on original pool participation.
                if (j + h) % 2 == 1 {
                    x.side = ProtectionSide::Seller;
                    x.participation = 3.;
                }
                DatedSyntheticTranche::from_periods(ps.clone(), DayCounter::Act365Fixed, x).unwrap()
            })
            .collect();
        pillars.push(TrancheQuotePillar {
            date: day(days[i]),
            index_loss: mean(days[i]),
            tranches,
        });
    }
    DatedTrancheMarket {
        reference_date: day(0),
        max_loss: 0.6,
        pillars,
        index_clock: days.iter().map(|&n| (day(n), mean(n))).collect(),
    }
}
#[test]
fn recover_fifteen_original_running_upfront_quotes_and_loss_marginals() {
    let m = commercial();
    let curve = FlatForwardCurve::new(day(0), 0.021);
    let fit = m
        .calibrate(
            &curve,
            &DayCounter::Act365Fixed,
            dates(),
            grid(),
            Default::default(),
        )
        .unwrap();
    assert_eq!(fit.trade_prices, 39);
    for (p, (loss, errors)) in m
        .pillars
        .iter()
        .zip(fit.layer_losses.iter().zip(&fit.upfront_residuals))
    {
        let prob = p.index_loss / 0.6;
        let equity = |k: f64| 0.64 * k.min(p.index_loss) + 0.36 * prob * k.min(0.6);
        for (t, (&x, &r)) in p.tranches.iter().zip(loss.iter().zip(errors)) {
            let (a, d) = (t.terms().attachment, t.terms().detachment);
            close(x, equity(d) - equity(a), 1.8e-16);
            close(r, 0., 4e-15);
        }
    }
    let settings = TrancheCalibrationSettings {
        max_trade_prices: 38,
        ..Default::default()
    };
    assert_eq!(
        m.calibrate(&curve, &DayCounter::Act365Fixed, dates(), grid(), settings)
            .unwrap_err(),
        TrancheMarketError::Budget
    );
}

fn one<T: Real>(m: T, u0: T, u1: T, r: T, lag: i32, up: i32) -> DatedTrancheMarket<T> {
    let tranches = [(0., 0.2, r, u0), (0.2, 0.6, T::from_f64(0.03), u1)]
        .map(|(a, d, r, q)| {
            let mut x = terms(a, d, 365, r, q);
            x.upfront_date = day(up);
            DatedSyntheticTranche::from_periods(
                vec![period(0, 365, lag)],
                DayCounter::Act365Fixed,
                x,
            )
            .unwrap()
        })
        .into();
    DatedTrancheMarket {
        reference_date: day(0),
        max_loss: 0.6,
        pillars: vec![TrancheQuotePillar {
            date: day(365),
            index_loss: m,
            tranches,
        }],
        index_clock: vec![],
    }
}
#[test]
fn lagged_cash_quote_risk_matches_closed_form_and_consistent_bump() {
    type J = Dual2<2>;
    let rate = 0.027;
    let df = |n: f64| (-rate * n / 365.).exp();
    let (de, dp, du) = (df(365.), df(377.), df(11.));
    let up = |x: f64, w: f64, r: f64| (de * x - dp * r * (w - x)) / (w * du);
    let (x, m, r) = (0.074, 0.11, 0.05);
    let q = up(x, 0.2, r);
    let senior = up(m - x, 0.4, 0.03);
    let j = one(
        J::from_value(m),
        J::variable(q, 0),
        J::from_value(senior),
        J::variable(r, 1),
        12,
        11,
    );
    let c = FlatForwardCurve::new(day(0), J::from_value(rate));
    let f = j
        .calibrate(
            &c,
            &DayCounter::Act365Fixed,
            dates(),
            grid(),
            Default::default(),
        )
        .unwrap();
    let out = f.layer_losses[0][0];
    let den = de + r * dp;
    let (dq, dr) = (0.2 * du / den, (0.2 - x) * dp / den);
    close(out.val, x, 2e-16);
    close(out.d1[0], dq, 1e-14);
    close(out.d1[1], dr, 1e-14);
    close(out.d2[0][1], -dq * dp / den, 1e-14);
    close(out.d2[1][1], -2. * dr * dp / den, 1e-14);
    // Off-manifold perturbations are visible in the redundant quote residual.
    close(
        f.upfront_residuals[0][1].d1[0],
        -dq * (de + 0.03 * dp) / (0.4 * du),
        1e-14,
    );
    let bumped = |q| {
        let v = 0.2 * (du * q + r * dp) / den;
        let m = one(m, q, up(m - v, 0.4, 0.03), r, 12, 11);
        m.calibrate(
            &FlatForwardCurve::new(day(0), rate),
            &DayCounter::Act365Fixed,
            dates(),
            grid(),
            Default::default(),
        )
        .unwrap()
        .layer_losses[0][0]
    };
    close((bumped(q + 1e-5) - bumped(q - 1e-5)) / 2e-5, dq, 1e-12);
}

#[test]
fn contradictory_senior_unidentified_and_infeasible_books_are_not_fits() {
    use TrancheMarketError as E;
    let c = FlatForwardCurve::new(day(0), 0.);
    let fit = |m: &DatedTrancheMarket<f64>| {
        m.calibrate(
            &c,
            &DayCounter::Act365Fixed,
            dates(),
            grid(),
            Default::default(),
        )
    };
    // Equity's -100% running exactly offsets its protection sensitivity.
    // The senior trade now identifies its own .04 loss; the index pins equity.
    let singular = one(0.12, 1., 0.073, -1., 0, 0);
    close(fit(&singular).unwrap().layer_losses[0][0], 0.08, 3e-16);
    let mut both = singular;
    let senior = &both.pillars[0].tranches[1];
    let mut terms = *senior.terms();
    terms.running_spread = -1.;
    terms.upfront_fraction = 1.;
    both.pillars[0].tranches[1] = DatedSyntheticTranche::from_periods(
        senior.periods().to_vec(),
        DayCounter::Act365Fixed,
        terms,
    )
    .unwrap();
    assert!(matches!(fit(&both), Err(E::Unidentified { pillar: 0, .. })));
    both.pillars[0].index_loss = 0.6;
    assert_eq!(fit(&both).unwrap().layer_losses[0], vec![0.2, 0.6 - 0.2]);
    assert_eq!(
        fit(&one(0.12, 0.98, 0.2, -1., 0, 0)).unwrap_err(),
        E::Unattainable {
            pillar: 0,
            layer: 0
        }
    );
    assert_eq!(
        fit(&one(0.12, 1.3, 0.2, 0., 0, 0)).unwrap_err(),
        E::Unattainable {
            pillar: 0,
            layer: 0
        }
    );
    // A positive but nonconcave pair: loss tails .1 then .25.
    assert_eq!(
        fit(&one(0.12, 0.1, 0.2275, 0., 0, 0)).unwrap_err(),
        E::Surface(TrancheError::InconsistentLoss)
    );
    // Equity alone fits: .08 below 20%, leaving .04 of the .12 index loss.
    assert_eq!(
        fit(&one(0.12, 0.4, 0.2, 0., 0, 0)).unwrap_err(),
        E::Repricing {
            pillar: 0,
            layer: 1
        }
    );
    let zero = fit(&one(0., 0., -0.03, 0., 0, 0)).unwrap();
    assert_eq!(zero.trade_prices, 2);
    assert_eq!(
        fit(&one(0., 0.01, -0.03, 0., 0, 0)).unwrap_err(),
        E::Repricing {
            pillar: 0,
            layer: 0
        }
    );
    let mut m = one(0.12, 0.4, 0.073, 0., 0, 0);
    m.pillars[0].tranches.swap(0, 1);
    assert!(matches!(
        fit(&m),
        Err(E::Input(TrancheError::Shape)) | Err(E::InvalidQuote { .. })
    ));
    let m = one(0.12, 0.4, 0.073, 0., 0, 0);
    assert!(matches!(
        m.calibrate(
            &c,
            &DayCounter::Act365Fixed,
            SwapValuationDates::at(day(0)),
            grid(),
            Default::default()
        ),
        Err(E::InvalidQuote { .. })
    ));
}

#[test]
fn loss_order_and_index_can_bind_across_singular_quote_equations() {
    // At 50% middle-layer loss, monotonicity pins BOTH insensitive deals if
    // the index equals either extreme: tails [.5,.5,0] or [1,.5,.5].
    let single = |mean| DatedTrancheMarket {
        reference_date: day(0),
        max_loss: 1.,
        index_clock: vec![],
        pillars: vec![TrancheQuotePillar {
            date: day(365),
            index_loss: mean,
            tranches: [
                (0., 0.25, -1., 1.),
                (0.25, 0.5, 0., 0.5),
                (0.5, 1., -1., 1.),
            ]
            .map(|(a, d, r, q)| {
                DatedSyntheticTranche::from_periods(
                    vec![period(0, 365, 0)],
                    DayCounter::Act365Fixed,
                    terms(a, d, 365, r, q),
                )
                .unwrap()
            })
            .into(),
        }],
    };
    let curve = FlatForwardCurve::new(day(0), 0.);
    let fit = |m: &DatedTrancheMarket| {
        m.calibrate(
            &curve,
            &DayCounter::Act365Fixed,
            dates(),
            grid(),
            Default::default(),
        )
    };
    assert_eq!(
        fit(&single(0.25)).unwrap().layer_losses[0],
        [0.125, 0.125, 0.]
    );
    assert_eq!(
        fit(&single(0.625)).unwrap().layer_losses[0],
        [0.25, 0.125, 0.25]
    );
    assert!(matches!(
        fit(&single(0.375)),
        Err(TrancheMarketError::Unidentified { .. })
    ));
    assert!(matches!(
        fit(&single(0.20)),
        Err(TrancheMarketError::Unattainable { .. })
    ));

    let mut growing = one(0.12, 0.4, 0.073, 0., 0, 0);
    growing.pillars.push(TrancheQuotePillar {
        date: day(730),
        index_loss: 0.135,
        tranches: [(0., 0.2, 0.525), (0.2, 0.6, 0.075)]
            .map(|(a, d, q)| {
                DatedSyntheticTranche::from_periods(
                    vec![period(0, 730, 0)],
                    DayCounter::Act365Fixed,
                    terms(a, d, 730, 0., q),
                )
                .unwrap()
            })
            .into(),
    });
    // Equity rises .08 -> .105 and index .12 -> .135, yet senior .04 -> .03.
    assert_eq!(
        fit(&growing).unwrap_err(),
        TrancheMarketError::Unattainable {
            pillar: 1,
            layer: 1
        }
    );

    type J = Dual2<1>;
    let m = one(
        J::new(0., 0),
        J::from_value(0.),
        J::from_value(-0.03),
        J::from_value(0.),
        0,
        0,
    );
    assert_eq!(
        m.calibrate(
            &FlatForwardCurve::new(day(0), J::from_value(0.)),
            &DayCounter::Act365Fixed,
            dates(),
            grid(),
            Default::default()
        )
        .unwrap_err(),
        TrancheMarketError::Input(TrancheError::UndefinedRisk)
    );
}

#[test]
fn no_independent_quote_risk_through_a_rank_deficient_boundary() {
    type J = Dual2<1>;
    let price = |mean, mid| {
        let c = J::from_value;
        let deals = [
            (0., 0.25, -1., c(1.)),
            (0.25, 0.5, 0., mid),
            (0.5, 1., -1., c(1.)),
        ]
        .map(|(a, d, r, q)| {
            DatedSyntheticTranche::from_periods(
                vec![period(0, 365, 0)],
                DayCounter::Act365Fixed,
                terms(a, d, 365, c(r), q),
            )
            .unwrap()
        })
        .into();
        DatedTrancheMarket {
            reference_date: day(0),
            max_loss: 1.,
            index_clock: vec![],
            pillars: vec![TrancheQuotePillar {
                date: day(365),
                index_loss: mean,
                tranches: deals,
            }],
        }
        .calibrate(
            &FlatForwardCurve::new(day(0), c(0.)),
            &DayCounter::Act365Fixed,
            dates(),
            grid(),
            Default::default(),
        )
    };
    assert_eq!(
        price(J::new(0.25, 0), J::from_value(0.5)).unwrap_err(),
        TrancheMarketError::Input(TrancheError::UndefinedRisk)
    );
    let q = J::new(0.5, 0);
    let tangent = price(q * 0.5, q).unwrap();
    assert_eq!(
        tangent.layer_losses[0]
            .iter()
            .map(|x| x.d1[0])
            .collect::<Vec<_>>(),
        [0.25, 0.25, 0.]
    );

    // TapeScope rollback on calibration failure in DatedTrancheMarket::calibrate.
    let guard = ql_ad::TapeScope::guard_with_capacity(8_192);
    let u_eq = ql_ad::TapeScope::with_active(|t| t.input(1.3));
    let u_sr = ql_ad::TapeScope::with_active(|t| t.input(0.2));
    let mean_tv = ql_ad::TapeScope::with_active(|t| t.input(0.12));
    let market_tv = DatedTrancheMarket {
        reference_date: day(0),
        max_loss: 0.6,
        index_clock: vec![],
        pillars: vec![TrancheQuotePillar {
            date: day(365),
            index_loss: mean_tv,
            tranches: [(0., 0.2, u_eq), (0.2, 0.6, u_sr)]
                .map(|(a, d, q)| {
                    DatedSyntheticTranche::from_periods(
                        vec![period(0, 365, 0)],
                        DayCounter::Act365Fixed,
                        terms(a, d, 365, ql_ad::TapeVar::from_f64(0.0), q),
                    )
                    .unwrap()
                })
                .into(),
        }],
    };
    let disc_tv = FlatForwardCurve::new(day(0), ql_ad::TapeVar::from_f64(0.0));
    let before = ql_ad::TapeScope::with_active(|t| t.len());
    assert!(
        market_tv
            .calibrate(
                &disc_tv,
                &DayCounter::Act365Fixed,
                dates(),
                grid(),
                Default::default(),
            )
            .is_err()
    );
    assert_eq!(ql_ad::TapeScope::with_active(|t| t.len()), before);
    let _ = guard.stop();
}

fn one_year_fit<T: Real>(
    quotes: &[(f64, T, T)],
    mean: T,
    clock_mark: Option<T>,
    budget: usize,
) -> Result<ql_credit::TrancheMarketFit<T>, TrancheMarketError> {
    let mut low = 0.;
    let tranches = quotes
        .iter()
        .map(|&(high, run, up)| {
            let deal = DatedSyntheticTranche::from_periods(
                vec![period(0, 365, 0)],
                DayCounter::Act365Fixed,
                terms(low, high, 365, run, up),
            )
            .unwrap();
            low = high;
            deal
        })
        .collect();
    DatedTrancheMarket {
        reference_date: day(0),
        max_loss: low,
        index_clock: clock_mark.into_iter().map(|m| (day(365), m)).collect(),
        pillars: vec![TrancheQuotePillar {
            date: day(365),
            index_loss: mean,
            tranches,
        }],
    }
    .calibrate(
        &FlatForwardCurve::new(day(0), T::zero()),
        &DayCounter::Act365Fixed,
        dates(),
        grid(),
        TrancheCalibrationSettings {
            max_trade_prices: budget,
            ..Default::default()
        },
    )
}

#[test]
fn adjacent_quoted_strikes_keep_their_own_loss_and_quote_risk() {
    let a = 0.5;
    let b = 0.5f64.next_up();
    let width = b - a;
    fn fit<T: Real>(
        a: f64,
        b: f64,
        q: T,
        r: T,
    ) -> Result<ql_credit::TrancheMarketFit<T>, TrancheMarketError> {
        let c = T::from_f64;
        one_year_fit(
            &[(a, c(0.), c(0.5)), (b, r, q), (1., c(0.), c(0.125))],
            c(0.3125),
            None,
            usize::MAX,
        )
    }
    // Each annual loss fraction solves x=(upfront+running)/(1+running).
    // Cumulative equity 0.25 plus this thin layer rounds back to 0.25.
    type J = Dual2<2>;
    for r in [0., 1e-16, 0.0625] {
        let q = 0.25 - 0.75 * r;
        let f = fit(a, b, J::variable(q, 0), J::variable(r, 1)).unwrap();
        let loss = f.layer_losses[0][1] / width;
        close(loss.val, 0.25, 2e-16);
        close(loss.d1[0], 1. / (1. + r), 3e-16);
        close(loss.d1[1], 0.75 / (1. + r), 3e-16);
        close(loss.d2[0][1], -1. / (1. + r).powi(2), 5e-16);
        for residual in &f.upfront_residuals[0] {
            close(residual.val, 0., 2e-16);
        }
        assert_eq!(f.trade_prices, 7);
    }
    assert!(matches!(
        fit(a, b, 0.75, 0.),
        Err(TrancheMarketError::Surface(TrancheError::InconsistentLoss))
    ));
    let _guard = ql_ad::TapeScope::guard_with_hessian();
    let q = ql_ad::TapeScope::with_active(|t| t.input(0.25));
    let f = fit(a, b, q, ql_ad::TapeVar::zero()).unwrap();
    let value = f.layer_losses[0][1];
    close(
        ql_ad::TapeScope::gradient_from(value).gradient(q),
        width,
        1e-31,
    );
}

#[test]
fn senior_roundoff_preserves_index_rounding_and_only_exposes_quote_residual_risk() {
    fn fit<T: Real>(
        mean: T,
        q: T,
        budget: usize,
    ) -> Result<ql_credit::TrancheMarketFit<T>, TrancheMarketError> {
        let c = T::from_f64;
        let b = 0.5f64.next_up();
        one_year_fit(&[(0.5, c(0.), c(0.5)), (b, c(0.), q)], mean, None, budget)
    }
    let width = 0.5f64.next_up() - 0.5;
    // At 0.25 the senior loss adds half an ulp to the even index.
    // The following quote moves the correctly rounded index up one bit.
    let f = fit(0.25, 0.25, 8).unwrap();
    assert_eq!(f.trade_prices, 8);
    assert_eq!(f.layer_losses[0], [0.25, 0.25 * width]);
    assert_eq!(f.upfront_residuals[0], [0., 0.]);
    assert_eq!(fit(0.25, 0.25, 7).unwrap_err(), TrancheMarketError::Budget);
    assert_eq!(
        fit(0.25, 0.25f64.next_up(), 8).unwrap_err(),
        TrancheMarketError::Repricing {
            pillar: 0,
            layer: 1
        }
    );
    type J = Dual2<2>;
    let f = fit(J::variable(0.25f64.next_up(), 0), J::variable(0.3, 1), 8).unwrap();
    let loss = f.layer_losses[0][1];
    assert_eq!(
        (loss.val, loss.d1, loss.d2),
        (width * 0.3, [1., 0.], [[0.; 2]; 2])
    );
    assert_eq!(f.upfront_residuals[0][1].d1, [1. / width, -1.]);
}

#[test]
fn repeated_reverse_index_marks_require_shared_risk() {
    use ql_ad::{TapeScope, TapeVar};
    let _guard = TapeScope::guard_with_hessian();
    let c = TapeVar::from_f64;
    let mean = TapeScope::with_active(|a| a.input(0.375));
    let independent = TapeScope::with_active(|a| a.input(0.375));
    let price = |mark| {
        one_year_fit(
            &[(0.5, c(0.), c(0.5)), (1., c(0.), c(0.25))],
            mean,
            Some(mark),
            4,
        )
    };
    let before = TapeScope::with_active(|a| a.len());
    assert_eq!(
        price(independent).unwrap_err(),
        TrancheMarketError::Input(TrancheError::UndefinedRisk)
    );
    assert_eq!(TapeScope::with_active(|a| a.len()), before);
    let fit = price(mean).unwrap();
    assert_eq!(
        TapeScope::gradient_from(fit.layer_losses[0][1]).gradient(mean),
        1.
    );
}
