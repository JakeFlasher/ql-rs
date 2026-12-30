use ql_ad::{Dual2, Real};
use ql_curves::{
    FixingPolicy, FlatForwardCurve, IndexFixings, RateIndex, SwapPayment, SwapValuationDates,
};
use ql_fixed_income::*;
use ql_inflation::{
    CpiInterpolation, DatedZciis, DatedZciisError, DatedZciisTerms, MonthlyCpiHistory,
    MonthlyCpiIndex, ZciisSide,
};
use ql_instruments::{IborCouponConvention, IborCouponForecast, IndexMarket};
use ql_time::{BitsetCalendar, BusinessDayConvention as B, Date, DayCounter, Period, Schedule};
use std::sync::Arc;

fn day(s: &str) -> Date {
    let mut v = s.split('-').map(|x| x.parse::<i32>().unwrap());
    Date::from_ymd(
        v.next().unwrap(),
        v.next().unwrap() as u8,
        v.next().unwrap() as u8,
    )
    .unwrap()
}
fn today() -> Date {
    day("2024-06-12")
}
fn settle(on: Date, include: bool) -> SwapValuationDates {
    SwapValuationDates {
        settlement: on,
        npv_date: today(),
        include_settlement_payments: include,
    }
}
fn schedule(ds: &[&str], cal: &Arc<BitsetCalendar>) -> Schedule {
    Schedule {
        dates: ds.iter().map(|&s| day(s)).collect(),
        is_regular: (1..ds.len()).map(|_| true).collect(),
        convention: B::Unadjusted,
        calendar: cal.clone(),
        end_of_month: false,
    }
}
fn close(x: f64, y: f64, t: f64) {
    assert!(
        (x - y).abs() <= t,
        "{x:.17e} vs {y:.17e}, tolerance {t:.3e}"
    );
}

struct Market {
    cpi: MonthlyCpiIndex,
    hist: MonthlyCpiHistory,
    ibor: Arc<RateIndex>,
    fixes: IndexFixings,
    cal: Arc<BitsetCalendar>,
}
impl Market {
    fn new(missing_month: bool, missing_fix: bool) -> Self {
        let cpi = MonthlyCpiIndex::new("dated RPI", 1).unwrap();
        let data = (0..=16)
            .filter(|&j| !missing_month || j != 14)
            .map(|j| {
                (
                    Date::from_ymd(2023 + j / 12, (1 + j % 12) as u8, 1).unwrap(),
                    180. + 0.7 * (j as f64) + 0.08 * ((j % 4) * (j % 4)) as f64,
                )
            })
            .collect();
        let hist = MonthlyCpiHistory::try_new(&cpi, data).unwrap();
        let ibor = Arc::new(RateIndex::euribor(Period::Months(3)).unwrap());
        let fixes = IndexFixings::try_new(
            &ibor,
            ["2023-12-14", "2024-03-14", "2024-06-10"]
                .into_iter()
                .filter(|s| !missing_fix || *s != "2024-06-10")
                .map(|s| {
                    let d = day(s);
                    (d, 0.024 + (d.days() - today().days()) as f64 * 0.000017)
                })
                .collect(),
        )
        .unwrap();
        Self {
            cpi,
            hist,
            ibor,
            fixes,
            cal: Arc::new(BitsetCalendar::target()),
        }
    }
    fn terms(&self, side: CpiSwapSide, p: CpiBondPrincipal, nf: f64, nc: f64) -> CpiSwapTerms {
        CpiSwapTerms {
            side,
            cpi_notional: nc,
            ibor_notional: nf,
            principal: p,
            index: self.cpi.clone(),
            observation_lag_months: 3,
            interpolation: CpiInterpolation::Linear,
        }
    }
    fn specs(&self) -> CpiSwapSchedules<'_> {
        let pay = SwapPayment {
            calendar: &self.cal,
            convention: B::Following,
            lag_business_days: 0,
        };
        CpiSwapSchedules {
            real_tenor: Period::Months(3),
            real_clock: DayCounter::Act365Fixed,
            real_payment: pay,
            ibor_tenor: Period::Months(3),
            ibor_clock: DayCounter::Act360,
            ibor_payment: pay,
            ibor_index: self.ibor.clone(),
            ibor_convention: IborCouponConvention {
                forecast: IborCouponForecast::Indexed,
                ..Default::default()
            },
        }
    }
    fn standard(&self, t: CpiSwapTerms) -> Result<DatedCpiSwap, DatedCpiSwapError> {
        let real = schedule(
            &[
                "2023-12-17",
                "2024-03-17",
                "2024-06-12",
                "2024-08-31",
                "2024-12-31",
                "2025-03-16",
            ],
            &self.cal,
        );
        let float = schedule(
            &[
                "2023-12-18",
                "2024-03-18",
                "2024-06-12",
                "2024-09-16",
                "2024-12-16",
                "2025-03-25",
            ],
            &self.cal,
        );
        DatedCpiSwap::from_schedules(t, &real, &float, self.specs())
    }
    fn value<T: Real>(
        &self,
        sw: &DatedCpiSwap,
        base: CpiSwapBase<T>,
        [real, spread, infl, disc, fwd]: [T; 5],
        dates: SwapValuationDates,
    ) -> Result<DatedCpiSwapValue<T>, DatedCpiSwapError> {
        let fc = FlatForwardCurve::new(today(), fwd);
        let dc = FlatForwardCurve::new(today(), disc);
        let ibor = IndexMarket {
            as_of: today(),
            history: &self.fixes,
            policy: FixingPolicy::default(),
            forward: &fc,
            curve_clock: &DayCounter::Act365Fixed,
        };
        sw.price(
            base,
            real,
            spread,
            &ibor,
            &self.hist,
            |m| {
                Ok(
                    (T::one() + infl).powf(f64::from(m.days() - day("2024-05-01").days()) / 365.)
                        * (180. + 0.7 * 16.),
                )
            },
            &dc,
            &DayCounter::Act365Fixed,
            dates,
        )
    }
}
const R: [f64; 5] = [0.0243, 0.0027, 0.034, 0.021, 0.031];

#[test]
fn signed_leg_cash_and_indexed_bps_match_actual_fair_quote_rebuilds() {
    let m = Market::new(false, false);
    let dates = settle(today(), true);
    for (side, sign) in [
        (CpiSwapSide::PayFloating, 1.),
        (CpiSwapSide::ReceiveFloating, -1.),
    ] {
        let s = m
            .standard(m.terms(side, CpiBondPrincipal::Full, 100., 100.))
            .unwrap();
        let value = |r| m.value(&s, CpiSwapBase::Level(153.2), r, dates).unwrap();
        let v = value(R);
        close(v.cpi_leg_npv, sign * 128.45369416502626, 5e-14);
        close(v.floating_leg_npv, sign * (-101.41487479034313), 5e-14);
        close(v.npv, sign * 27.038819374683115, 6e-14);
        close(v.real_annuity, 124.52751194916712, 6e-14);
        close(v.floating_annuity, 102.4671440204922, 7e-14);
        close(v.cpi_coupon_pv + v.cpi_principal_pv, v.cpi_leg_npv, 0.);
        close(
            v.floating_coupon_pv + v.floating_principal_pv,
            v.floating_leg_npv,
            0.,
        );
        let mut a = R;
        a[0] += 0.0001;
        close(value(a).npv - v.npv, v.cpi_leg_bps, 2e-14);
        let mut b = R;
        b[1] += 0.0001;
        close(value(b).npv - v.npv, v.floating_leg_bps, 2e-14);
        a[0] = v.fair_real_rate.unwrap();
        b[1] = v.fair_spread.unwrap();
        close(a[0], -0.19283129051932346, 6e-16);
        close(b[1], 0.2665779448100523, 7e-16);
        close(value(a).npv, 0., 1.5e-14);
        close(value(b).npv, 0., 1.5e-14);
        // Generic QL coupon BPS omits I/B; actual reprice at its reported fair real rate.
        a[0] = -0.24906619935997987;
        close(value(a).npv, -7.002793282615173 * sign, 5e-14);
        a[0] = 0.;
        a[1] = 0.;
        let zero = value(a);
        close(zero.real_annuity, v.real_annuity, 0.);
        assert!(zero.fair_real_rate.is_some() && zero.fair_spread.is_some());
    }
}

#[test]
fn one_date_growth_and_full_principals_are_not_a_zciis_with_the_wrong_sign() {
    let m = Market::new(false, false);
    let a = day("2023-12-17");
    let end = day("2025-03-16");
    let years = (end.days() - a.days()) as f64 / 365.;
    let q = 0.027f64;
    let nf = 100. + 100. * (q.ln_1p() * years).exp_m1();
    let dates = settle(today(), true);
    let params = m.terms(
        CpiSwapSide::PayFloating,
        CpiBondPrincipal::GrowthOnly,
        nf,
        100.,
    );
    let s = DatedCpiSwap::from_schedules(
        params,
        &schedule(&["2025-03-16"], &m.cal),
        &schedule(&["2025-03-25"], &m.cal),
        m.specs(),
    )
    .unwrap();
    let v = m.value(&s, CpiSwapBase::Observe(a), R, dates).unwrap();
    assert!(s.real_leg().is_empty() && s.floating_leg().is_empty());
    assert_eq!(v.fair_real_rate, None);
    assert_eq!(v.fair_spread, None);
    let z = DatedZciis::resolve(
        m.cpi.clone(),
        DatedZciisTerms {
            side: ZciisSide::PayFixed,
            notional: 100.,
            start: a,
            maturity: end,
            fixed_payment: s.principal_dates().ibor_payment,
            inflation_payment: s.principal_dates().cpi_payment,
            day_counter: DayCounter::Act365Fixed,
            observation_lag_months: 3,
            interpolation: CpiInterpolation::Linear,
        },
    )
    .unwrap();
    let zz = z
        .price(
            today(),
            &m.hist,
            &FlatForwardCurve::new(today(), R[3]),
            &DayCounter::Act365Fixed,
            dates,
            q,
            |d| {
                Ok::<_, DatedZciisError>(
                    (180. + 0.7 * 16.)
                        * 1.034f64.powf((d.days() - day("2024-05-01").days()) as f64 / 365.),
                )
            },
        )
        .unwrap();
    close(v.npv, zz.npv, 2e-14);
    close(v.floating_principal_pv, zz.fixed_leg_npv, 2e-14);
    close(v.cpi_principal_pv, zz.inflation_leg_npv, 1e-14);
    let other = m
        .standard(m.terms(
            CpiSwapSide::PayFloating,
            CpiBondPrincipal::GrowthOnly,
            100.000006,
            100.,
        ))
        .unwrap();
    let u = m
        .value(&other, CpiSwapBase::Level(153.2), R, dates)
        .unwrap();
    close(u.floating_principal_pv, -5.902079070197785e-6, 9e-15);
}

#[test]
fn lagged_base_observations_and_settlement_entitlement_are_coherent() {
    let m = Market::new(false, false);
    let t = m.terms(
        CpiSwapSide::PayFloating,
        CpiBondPrincipal::GrowthOnly,
        100.,
        100.,
    );
    let s = m.standard(t.clone()).unwrap();
    let inc = settle(today(), true);
    let v = m
        .value(&s, CpiSwapBase::Observe(day("2023-12-17")), R, inc)
        .unwrap();
    // The contractual Dec 17 fraction is 16/31 for BOTH coupon and capital,
    // not the lagged September fraction 16/30 on capital.
    let b = 185.6 + (186.38 - 185.6) * 16. / 31.;
    close(v.base_cpi.unwrap(), b, 3e-14);
    close(
        v.cpi_principal_pv,
        4.973457491946087
            * (-R[3] * ((day("2025-03-17").days() - today().days()) as f64) / 365.).exp(),
        3e-14,
    );
    close(
        m.value(&s, CpiSwapBase::Level(b), R, inc).unwrap().npv,
        v.npv,
        2e-14,
    );
    let missing = Market::new(true, false);
    assert!(matches!(
        missing.value(
            &s,
            CpiSwapBase::Level(153.2),
            [0., 0., R[2], R[3], R[4]],
            inc
        ),
        Err(DatedCpiSwapError::Cpi(_))
    ));
    assert!(
        missing
            .value(&s, CpiSwapBase::Level(153.2), R, settle(today(), false))
            .is_ok()
    );
    let missing = Market::new(false, true);
    assert!(matches!(
        missing.value(&s, CpiSwapBase::Level(153.2), R, inc),
        Err(DatedCpiSwapError::Coupon(_))
    ));
    let mut cutoff = settle(day("2024-09-16"), false);
    cutoff.npv_date = day("2024-06-17");
    assert!(
        missing
            .value(&s, CpiSwapBase::Level(153.2), R, cutoff)
            .is_ok()
    );
    let dead = Market::new(true, true);
    let done = dead
        .value(
            &s,
            CpiSwapBase::Observe(day("2019-10-10")),
            R,
            settle(day("2025-03-27"), false),
        )
        .unwrap();
    assert_eq!(done.npv, 0.);
    assert_eq!(done.base_cpi, None);
    assert_eq!(done.fair_real_rate, None);
    let mut early = t;
    early.observation_lag_months = 1;
    assert_eq!(
        m.standard(early).unwrap_err(),
        DatedCpiSwapError::UnpublishedAtPayment
    );
    assert!(m.value(&s, CpiSwapBase::Level(0.), R, inc).is_err());
    assert!(
        m.value(&s, CpiSwapBase::Observe(day("2025-02-01")), R, inc)
            .is_err()
    );
}

#[test]
fn real_spread_base_and_three_distinct_curves_have_consistent_joint_risk() {
    type J = Dual2<6>;
    let m = Market::new(false, false);
    let s = m
        .standard(m.terms(CpiSwapSide::PayFloating, CpiBondPrincipal::Full, 100., 100.))
        .unwrap();
    let dates = settle(today(), true);
    let z = m
        .value(
            &s,
            CpiSwapBase::Level(J::new(153.2, 5)),
            std::array::from_fn(|j| J::new(R[j], j)),
            dates,
        )
        .unwrap();
    close(z.npv.d1[0], z.real_annuity.val, 1e-13);
    close(z.npv.d1[1], -z.floating_annuity.val, 1e-13);
    close(z.npv.d1[5], -z.cpi_leg_npv.val / 153.2, 2e-14);
    close(z.npv.d2[0][2], z.real_annuity.d1[2], 2e-14);
    close(z.npv.d2[1][3], -z.floating_annuity.d1[3], 2e-14);
    for i in [2, 3, 4] {
        let v = |dx| {
            let mut r = R;
            r[i] += dx;
            m.value(&s, CpiSwapBase::Level(153.2), r, dates)
                .unwrap()
                .npv
        };
        close(z.npv.d1[i], (v(1e-5) - v(-1e-5)) / (2e-5), 2e-7);
    }
    let sr = m
        .standard(m.terms(
            CpiSwapSide::PayFloating,
            CpiBondPrincipal::GrowthOnly,
            83.,
            120.5,
        ))
        .unwrap();
    let mut r = [-0.02, -0.01, -0.034, -0.004, -0.012];
    let v = m.value(&sr, CpiSwapBase::Level(240.), r, dates).unwrap();
    assert!(v.cpi_principal_pv < 0. && v.floating_principal_pv > 0.);
    r[0] = v.fair_real_rate.unwrap();
    close(
        m.value(&sr, CpiSwapBase::Level(240.), r, dates)
            .unwrap()
            .npv,
        0.,
        2e-14,
    );
}

#[test]
fn one_ulp_index_growth_survives_two_large_full_principals() {
    let m = Market::new(false, false);
    let obs = day("2025-03-17");
    let s = DatedCpiSwap::from_legs(
        m.terms(CpiSwapSide::PayFloating, CpiBondPrincipal::Full, 1e16, 1e16),
        vec![],
        vec![],
        CpiSwapPrincipalDates {
            cpi_observation: obs,
            cpi_payment: obs,
            ibor_payment: obs,
        },
    )
    .unwrap();
    let b = 200f64;
    let v = b.next_up();
    let flat = FlatForwardCurve::new(today(), 0.);
    let f = IndexMarket {
        as_of: today(),
        history: &m.fixes,
        policy: FixingPolicy::default(),
        forward: &flat,
        curve_clock: &DayCounter::Act365Fixed,
    };
    let out = s
        .price(
            CpiSwapBase::Level(b),
            0.,
            0.,
            &f,
            &m.hist,
            |_| Ok::<_, DatedCpiSwapError>(v),
            &flat,
            &DayCounter::Act365Fixed,
            settle(today(), true),
        )
        .unwrap();
    assert_eq!(out.npv, ((v - b) / b) * 1e16);
    assert_ne!(out.npv, out.cpi_leg_npv + out.floating_leg_npv);
}

#[test]
fn a_partially_published_future_base_is_projected_once_with_joint_quote_risk() {
    type J = Dual2<2>;
    let m = Market::new(false, false);
    let end = day("2025-03-01");
    let s = DatedCpiSwap::from_legs(
        m.terms(
            CpiSwapSide::PayFloating,
            CpiBondPrincipal::GrowthOnly,
            100.,
            100.,
        ),
        vec![],
        vec![],
        CpiSwapPrincipalDates {
            cpi_observation: end,
            cpi_payment: day("2025-03-03"),
            ibor_payment: day("2025-03-03"),
        },
    )
    .unwrap();
    let flat = FlatForwardCurve::new(today(), J::from_value(0.));
    let i = IndexMarket {
        as_of: today(),
        history: &m.fixes,
        policy: FixingPolicy::default(),
        forward: &flat,
        curve_clock: &DayCounter::Act365Fixed,
    };
    let mut forecasted = vec![];
    let z = s
        .price(
            CpiSwapBase::Observe(day("2024-08-04")),
            J::from_value(0.),
            J::from_value(0.),
            &i,
            &m.hist,
            |d| {
                forecasted.push(d);
                Ok::<_, DatedCpiSwapError>(if d == day("2024-06-01") {
                    J::new(196., 0)
                } else {
                    assert_eq!(d, day("2024-12-01"));
                    J::new(205., 1)
                })
            },
            &flat,
            &DayCounter::Act365Fixed,
            settle(today(), true),
        )
        .unwrap();
    assert_eq!(forecasted, [day("2024-06-01"), day("2024-12-01")]);
    let w = 3. / 31.;
    let b = (1. - w) * 191.2 + w * 196.;
    close(z.base_cpi.unwrap().val, b, 3e-14);
    close(z.npv.val, 100. * (205. - b) / b, 3e-14);
    close(z.npv.d1[0], -100. * 205. * w / (b * b), 1e-14);
    close(z.npv.d1[1], 100. / b, 1e-14);
    close(z.npv.d2[0][1], -100. * w / (b * b), 1e-14);
}

#[test]
fn dated_cpi_swap_price_tape_rollback_on_err_zero_leak() {
    use ql_ad::{TapeScope, TapeVar};

    let guard = TapeScope::guard();
    let m = Market::new(false, false);
    let s = m
        .standard(m.terms(CpiSwapSide::PayFloating, CpiBondPrincipal::Full, 100., 100.))
        .unwrap();
    let r_tv = TapeScope::with_active(|t| t.input(0.03));
    let real_rate = TapeScope::with_active(|t| t.input(0.015));
    let spread = TapeScope::with_active(|t| t.input(0.002));
    let base_cpi = TapeScope::with_active(|t| t.input(195.0));
    let cpi_lvl = TapeScope::with_active(|t| t.input(200.0));
    let flat = FlatForwardCurve::new(today(), r_tv);
    let i = IndexMarket {
        as_of: today(),
        history: &m.fixes,
        policy: FixingPolicy::default(),
        forward: &flat,
        curve_clock: &DayCounter::Act365Fixed,
    };

    // Fail on the 2nd CPI forecast month after the 1st coupon records discount/ratio TapeVar ops.
    let mut calls = 0usize;
    let before = TapeScope::with_active(|t| t.len());
    assert!(
        s.price(
            CpiSwapBase::Level(base_cpi),
            real_rate,
            spread,
            &i,
            &m.hist,
            |_| {
                calls += 1;
                if calls >= 2 {
                    Err(DatedCpiSwapError::InvalidValue)
                } else {
                    Ok::<TapeVar<f64>, DatedCpiSwapError>(cpi_lvl * 1.01)
                }
            },
            &flat,
            &DayCounter::Act365Fixed,
            settle(today(), false),
        )
        .is_err()
    );
    assert!(calls >= 2);
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}

#[test]
fn interpolated_capital_nets_before_rounding_with_partial_and_known_cpi() {
    type J = Dual2<1>;
    let m = Market::new(false, false);
    let feb = day("2025-02-01");
    let mar = day("2025-03-01");
    let end = day("2025-05-31");
    let down = 100_f64.next_down();
    let expected = 1e18 * (down - 100.) / (31. * 100.);
    for (as_of, known) in [(day("2025-03-10"), false), (day("2025-05-28"), true)] {
        let prints = if known {
            vec![(feb, down), (mar, 100.)]
        } else {
            vec![(feb, down), (mar, 900.)]
        };
        let hist = MonthlyCpiHistory::try_new(&m.cpi, prints).unwrap();
        let zero = J::from_value(0.);
        let curve = FlatForwardCurve::new(as_of, zero);
        let rates = IndexMarket {
            as_of,
            history: &m.fixes,
            policy: FixingPolicy::default(),
            forward: &curve,
            curve_clock: &DayCounter::Act365Fixed,
        };
        for principal in [CpiBondPrincipal::Full, CpiBondPrincipal::GrowthOnly] {
            let swap = DatedCpiSwap::from_legs(
                m.terms(CpiSwapSide::PayFloating, principal, 1e18, 1e18),
                vec![],
                vec![],
                CpiSwapPrincipalDates {
                    cpi_observation: end,
                    cpi_payment: end,
                    ibor_payment: end,
                },
            )
            .unwrap();
            let mut reads = vec![];
            let v = swap
                .price(
                    CpiSwapBase::Level(J::from_value(100.)),
                    zero,
                    zero,
                    &rates,
                    &hist,
                    |month| {
                        reads.push(month);
                        Ok::<_, DatedCpiSwapError>(J::variable(100., 0))
                    },
                    &curve,
                    &DayCounter::Act365Fixed,
                    SwapValuationDates::at(as_of),
                )
                .unwrap();
            close(v.npv.val, expected, 1e-13);
            close(
                v.npv.d1[0] / 1e16,
                if known { 0. } else { 30. / 31. },
                1e-14,
            );
            assert_eq!(reads, if known { vec![] } else { vec![mar] });
        }
    }
}
