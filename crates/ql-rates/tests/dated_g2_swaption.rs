use ql_curves::{FixingPolicy, IndexFixings, RateIndex, YieldTermStructure};
use ql_instruments::{DatedIborSwap, DatedIborSwapTerms, IndexMarket, SwapPayment, SwapType};
use ql_models::HullWhite1F;
use ql_rates::{
    DatedBermudanSwaption, DatedG2SwaptionError, G2PlusPlus, G2SwaptionGrid, HwExerciseRight,
    HwSwaptionGrid,
};
use ql_time::{
    BitsetCalendar, BusinessDayConvention as Bdc, Date, DateGenerationRule::Backward,
    DayCounter as Dc, Period, ScheduleBuilder,
};
use std::sync::Arc;
fn d(y: i32, m: u8, j: u8) -> Date {
    Date::from_ymd(y, m, j).unwrap()
}
fn model() -> G2PlusPlus<f64> {
    G2PlusPlus {
        a: 0.08,
        sigma: 0.011,
        b: 0.26,
        eta: 0.006,
        rho: -0.6,
    }
}
fn grid(n: usize) -> G2SwaptionGrid {
    G2SwaptionGrid {
        x_points: n,
        y_points: n,
        std_devs: 7.5,
    }
}
fn close(x: f64, y: f64, t: f64) {
    assert!((x - y).abs() < t, "{x} vs {y} (tol {t})");
}
struct Curve(Date, f64);
impl YieldTermStructure for Curve {
    fn reference_date(&self) -> Date {
        self.0
    }
    fn discount_factor(&self, t: f64) -> f64 {
        (-(self.1 + 0.003 * t) * t).exp()
    }
    fn zero_rate(&self, t: f64) -> f64 {
        self.1 + 0.003 * t
    }
    fn instantaneous_forward(&self, t: f64) -> f64 {
        self.1 + 0.006 * t
    }
}
struct Case {
    opt: DatedBermudanSwaption,
    h: IndexFixings,
    ds: Curve,
    fw: Curve,
}
impl Case {
    fn market(&self) -> IndexMarket<'_, Curve> {
        IndexMarket {
            as_of: self.ds.0,
            history: &self.h,
            policy: FixingPolicy::default(),
            forward: &self.fw,
            curve_clock: &Dc::Act365Fixed,
        }
    }
    fn value(&self, m: &G2PlusPlus<f64>, g: G2SwaptionGrid) -> Result<f64, DatedG2SwaptionError> {
        self.opt.price_g2(
            m,
            &self.market(),
            &self.ds,
            &Dc::Act365Fixed,
            &Dc::Act365Fixed,
            g,
        )
    }
}
fn all_days() -> BitsetCalendar {
    let (a, b) = (d(2023, 1, 1), d(2032, 1, 1));
    BitsetCalendar::from_business_day_mask("all", a, b, &vec![true; (b - a + 1) as usize]).unwrap()
}
// Calendar case has a six-day first accrual and a seven-day underlying deposit.
fn case(calendar: bool, multi: bool, basis: f64, known: Option<f64>) -> Case {
    let now = if calendar {
        d(2024, 7, 8)
    } else {
        d(2024, 1, 15)
    };
    let cal = Arc::new(if calendar {
        BitsetCalendar::target()
    } else {
        all_days()
    });
    let float = if calendar {
        Period::Months(3)
    } else {
        Period::Years(1)
    };
    let index = Arc::new(if calendar {
        RateIndex::euribor(float).unwrap()
    } else {
        RateIndex::ibor(
            "G2",
            float,
            cal.clone(),
            if known.is_some() { 5 } else { 0 },
            Bdc::Unadjusted,
            false,
            Dc::Act365Fixed,
        )
        .unwrap()
    });
    let start = if calendar {
        d(2025, 6, 16)
    } else if known.is_some() {
        now.add_days(4)
    } else {
        d(2025, 1, 15)
    };
    let end = if calendar {
        d(2029, 9, 22)
    } else {
        start.add_period(Period::Years(if known.is_some() { 2 } else { 4 }), false)
    };
    let sch = |tenor| {
        ScheduleBuilder::new(start, end, tenor, cal.clone())
            .convention(Bdc::Unadjusted)
            .termination_convention(Bdc::Unadjusted)
            .rule(Backward)
            .try_build()
            .unwrap()
    };
    let fixed = sch(Period::Years(1));
    let pay = SwapPayment {
        calendar: &cal,
        convention: if calendar {
            Bdc::Following
        } else {
            Bdc::Unadjusted
        },
        lag_business_days: 0,
    };
    let swap = DatedIborSwap::from_schedules(
        &fixed,
        &sch(float),
        DatedIborSwapTerms {
            side: SwapType::Payer,
            notional: 1e6,
            index: index.clone(),
            fixed_tenor: Period::Years(1),
            float_tenor: float,
            fixed_clock: if calendar {
                Dc::Thirty360Us
            } else {
                Dc::Act365Fixed
            },
            float_clock: if calendar {
                Dc::Act360
            } else {
                Dc::Act365Fixed
            },
            fixed_payment: pay,
            float_payment: pay,
            coupon_convention: Default::default(),
        },
    )
    .unwrap();
    let count = if multi {
        if calendar { 3 } else { 4 }
    } else {
        1
    };
    let rights = fixed.dates()[..count]
        .iter()
        .map(|&effective| HwExerciseRight {
            effective,
            notice: if calendar {
                cal.try_advance(effective, Period::Days(-2), Bdc::Preceding, false)
                    .unwrap()
            } else if known.is_some() {
                effective.add_days(-1)
            } else {
                effective
            },
        })
        .collect();
    let h = IndexFixings::try_new(
        &index,
        known.map(|v| (start.add_days(-5), v)).into_iter().collect(),
    )
    .unwrap();
    Case {
        opt: DatedBermudanSwaption::new(swap, rights, 0.031, 1., if calendar { 0.002 } else { 0. })
            .unwrap(),
        h,
        ds: Curve(now, 0.012),
        fw: Curve(now, 0.012 + basis),
    }
}

#[test]
fn requested_resolution_moves_prices_toward_independent_g2_controls() {
    let m = model();
    let one = case(false, false, 0., None);
    let four = case(false, true, 0., None);
    let analytic = 10070.91189997488;
    let fd = 19498.37886836585;
    let p = one.value(&m, grid(41)).unwrap();
    let q = one.value(&m, grid(121)).unwrap();
    let b = four.value(&m, grid(41)).unwrap();
    let c = four.value(&m, grid(121)).unwrap();
    assert!((q - analytic).abs() < (p - analytic).abs() && (c - fd).abs() < (b - fd).abs());
    let skew = G2SwaptionGrid {
        x_points: 41,
        y_points: 83,
        std_devs: 7.5,
    };
    assert!((b - four.value(&m, skew).unwrap()).abs() > 1.);
    // Independent direct Gaussian-density integration used ordinary correlated axes
    // and a different quadrature: 19,631.18 (81x81) → 19,511.49 (257x257).
    close(c, 19511.4889349844, 30.);
    close(q, analytic, 35.);
    close(c, fd, 55.);
    assert!(c > q);
}
#[test]
fn independent_basis_and_actual_target_stubs_affect_early_exercise() {
    let m = model();
    let multi = case(false, true, 0.008, None).value(&m, grid(101)).unwrap();
    close(multi, 36386.35330667884, 90.);
    let mut discount_shift = case(false, true, 0., None);
    discount_shift.ds.1 += 0.004; // Forecast remains unchanged.
    let price = discount_shift.value(&m, grid(101)).unwrap();
    close(price, 19164.09739711643, 65.);
    let origin = discount_shift.ds.0.add_days(-30);
    let old_reference = Curve(origin, discount_shift.ds.1 - 0.006 * 30. / 365.);
    let same = discount_shift
        .opt
        .price_g2(
            &m,
            &discount_shift.market(),
            &old_reference,
            &Dc::Act365Fixed,
            &Dc::Act365Fixed,
            grid(101),
        )
        .unwrap();
    close(same, price, 1e-7); // Same relative discounts at the exercise valuation date.
    let target = case(true, true, 0.008, None).value(&m, grid(101)).unwrap();
    close(target, 44334.241974320605, 95.);
    // A published (pre-notice) fixing changes payoff, including with stochastic discounts.
    close(
        case(false, false, 0., Some(0.095))
            .value(&m, grid(47))
            .unwrap(),
        53856.1217749163,
        1.,
    );
    close(
        case(false, false, 0., Some(0.002))
            .value(&m, grid(47))
            .unwrap(),
        0.,
        1e-8,
    );
}
#[test]
fn one_factor_and_exact_offsetting_factors_reduce_to_dated_hull_white() {
    let c = case(false, true, 0., None);
    let g = grid(81);
    let m = model();
    for (a, sigma, b, eta, rho, speed, vol) in [
        (m.a, m.sigma, m.b, 0., -0.9, m.a, m.sigma),
        (m.a, 0., m.b, m.eta, 0.7, m.b, m.eta),
        (0.08, 0.011, 0.08, 0.006, -1., 0.08, 0.005),
        (0.08, 0.011, 0.08, 0.011, -1., 0.08, 0.),
        (0.08, 0., 0.26, 0., 0., 0.08, 0.),
    ] {
        let actual = c
            .value(
                &G2PlusPlus {
                    a,
                    sigma,
                    b,
                    eta,
                    rho,
                },
                g,
            )
            .unwrap();
        let expectation = c
            .opt
            .price(
                &HullWhite1F {
                    a: speed,
                    sigma: vol,
                },
                &c.market(),
                &c.ds,
                &Dc::Act365Fixed,
                &Dc::Act365Fixed,
                HwSwaptionGrid {
                    points: 81,
                    std_devs: 7.5,
                },
            )
            .unwrap();
        close(actual, expectation, 1e-9);
    }
    // Perfect instantaneous anticorrelation with different mean reversions still
    // leaves two time-integrated factors; independent ordinary-axis quadrature is nonzero.
    close(
        c.value(
            &G2PlusPlus {
                rho: -1.,
                ..model()
            },
            grid(101),
        )
        .unwrap(),
        15848.8954412651,
        60.,
    );
    assert!(matches!(
        c.value(
            &m,
            G2SwaptionGrid {
                x_points: usize::MAX,
                ..g
            }
        ),
        Err(DatedG2SwaptionError::InvalidGrid)
    ));
    assert!(matches!(
        c.value(
            &G2PlusPlus {
                rho: 1.01,
                ..model()
            },
            g
        ),
        Err(DatedG2SwaptionError::InvalidModel)
    ));
    assert!(matches!(
        c.value(&m, grid(2)),
        Err(DatedG2SwaptionError::InvalidGrid)
    ));
}

#[test]
fn payment_date_measure_adjustment_matches_independent_g2_bond_integration() {
    let now = d(2024, 1, 15);
    let start = d(2025, 1, 15);
    let end = d(2026, 1, 15);
    let cal = Arc::new(all_days());
    let tenor = Period::Years(1);
    let index = Arc::new(
        RateIndex::ibor(
            "deposit",
            tenor,
            cal.clone(),
            0,
            Bdc::Unadjusted,
            false,
            Dc::Act365Fixed,
        )
        .unwrap(),
    );
    let history = IndexFixings::empty(&index);
    let ds = Curve(now, 0.012);
    let f = Curve(now, 0.024);
    let market = IndexMarket {
        as_of: now,
        history: &history,
        policy: FixingPolicy::default(),
        forward: &f,
        curve_clock: &Dc::Act365Fixed,
    };
    for (short, lag, rho, future, golden) in [
        (false, 0, -0.25, false, 39818.73061672995),
        (false, 90, -0.25, false, 37787.38668068445),
        (false, 90, 0.6, false, 36399.91098301393),
        (false, 90, -0.25, true, 31757.34074982386),
        (false, 90, 0.6, true, 39602.23131373335),
        (true, 0, -0.25, false, 11454.18711703492),
        (true, 0, 0.6, false, 12659.41952812796),
    ] {
        // Short indexed coupon ends (and pays) Apr 15 while the observed deposit
        // runs until the following Jan 15; the delayed full-year coupon pays 90 days later.
        let sch = ScheduleBuilder::new(
            start,
            if short { start.add_days(90) } else { end },
            tenor,
            cal.clone(),
        )
        .convention(Bdc::Unadjusted)
        .termination_convention(Bdc::Unadjusted)
        .rule(Backward)
        .try_build()
        .unwrap();
        let pay = |n| SwapPayment {
            calendar: &cal,
            convention: Bdc::Unadjusted,
            lag_business_days: n,
        };
        let swap = DatedIborSwap::from_schedules(
            &sch,
            &sch,
            DatedIborSwapTerms {
                side: SwapType::Payer,
                notional: 1e6,
                index: index.clone(),
                fixed_tenor: tenor,
                float_tenor: tenor,
                fixed_clock: Dc::Act365Fixed,
                float_clock: Dc::Act365Fixed,
                fixed_payment: pay(0),
                float_payment: pay(lag),
                coupon_convention: ql_instruments::IborCouponConvention {
                    forecast: ql_instruments::IborCouponForecast::Indexed,
                    ..Default::default()
                },
            },
        )
        .unwrap();
        let opt = DatedBermudanSwaption::new(
            swap,
            vec![HwExerciseRight {
                notice: if future { now.add_days(182) } else { now },
                effective: start,
            }],
            if future { 0.028 } else { 0. },
            1.2,
            0.001,
        )
        .unwrap();
        let value = opt
            .price_g2(
                &G2PlusPlus {
                    a: 0.10,
                    sigma: 0.09,
                    b: 0.35,
                    eta: 0.055,
                    rho,
                },
                &market,
                &ds,
                &Dc::Act365Fixed,
                &Dc::Act365Fixed,
                grid(if future { 257 } else { 17 }),
            )
            .unwrap();
        close(value, golden, if future { 20. } else { 1e-5 });
    }
}
