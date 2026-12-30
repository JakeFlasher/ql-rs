use ql_ad::Dual2;
use ql_credit::{
    AffineCondition::{Alive, State},
    AffineSurvivalError as E, AffineTail, CirIntensity, DatedAffineSurvival,
    DefaultProbabilityTermStructure, SurvivalProbabilityCurve,
};
use ql_curves::{Compounding, InterestRate};
use ql_instruments::{DatedFixedBond, DatedFixedCoupon, DatedPrincipal};
use ql_time::{BitsetCalendar, Date, DayCounter};
use std::sync::Arc;
fn origin() -> Date {
    Date::from_ymd(2025, 1, 2).unwrap()
}
fn params() -> CirIntensity {
    CirIntensity {
        x0: 0.035,
        kappa: 0.65,
        theta: 0.06,
        sigma: 0.24,
    }
}
fn explicit() -> DatedAffineSurvival {
    let a = origin();
    DatedAffineSurvival::from_shift(
        a,
        DayCounter::Act365Fixed,
        params(),
        [0, 365, 913, 1825]
            .into_iter()
            .zip([0.008, 0.022, 0.012, 0.03])
            .map(|(n, r)| (a.add_days(n), r))
            .collect(),
        AffineTail::Flat,
    )
    .unwrap()
}
fn fit(
    p: CirIntensity,
    t: Vec<f64>,
    m: Vec<f64>,
    tail: AffineTail,
) -> Result<DatedAffineSurvival, E> {
    DatedAffineSurvival::fit_market(
        DayCounter::Act365Fixed,
        p,
        SurvivalProbabilityCurve::new(origin(), t, m),
        tail,
    )
}
fn close(x: f64, y: f64, tol: f64) {
    assert!((x - y).abs() <= tol, "{x:.17e} vs {y:.17e} ({tol:.2e})");
}
#[test]
fn flat_shift_third_derivatives_match_survival_density_and_weighted_interval_cash() {
    use ql_ad::{Jet1, Real};
    type J = Jet1<Dual2<1>>;
    let z = J::zero();
    let h = J::variable(Dual2::variable(0.02, 0));
    let model = DatedAffineSurvival::from_shift(
        origin(),
        DayCounter::Act365Fixed,
        CirIntensity {
            x0: z,
            kappa: z,
            theta: z,
            sigma: z,
        },
        vec![(origin(), h)],
        AffineTail::Flat,
    )
    .unwrap();
    let at = model.at_times(0., 3., Alive).unwrap();
    let s = (-0.06_f64).exp();
    close(at.survival.dv.d2[0][0], -27. * s, 2e-14);
    close(at.default_probability.dv.d2[0][0], 27. * s, 2e-14);
    close(at.default_density.dv.d2[0][0], 9. * (3. - 0.06) * s, 2e-14);
    let leg = model.interval_times(0., 1., 3., Alive).unwrap();
    let amount = leg.weighted_mass(J::from_f64(1e8)).unwrap();
    close(amount.dv.d2[0][0] / 1e8, 27. * s - (-0.02_f64).exp(), 2e-14);
}

#[test]
fn raw_state_survival_tower_spot_hazard_and_timed_cash() {
    let p = explicit();
    let a = origin();
    let end = a.add_days(730);
    let at = p.spot_at(end).unwrap();
    close(at.survival, 0.8830675150738231, 7e-15);
    close(at.hazard_rate, 0.06695291195257993, 2e-15);
    close(at.default_density, 0.05912394158492123, 3e-15);
    close(
        p.at_dates(a, end, State(0.)).unwrap().survival,
        0.9176328473302029,
        7e-15,
    );
    // Independent tilted-state Laplace ODE: the survivor distribution is NOT
    // the unweighted transition law of X_s. Conditioning on x=.12 differs again.
    let alive = p.at_times(1.5, 3.5, Alive).unwrap();
    close(alive.survival, 0.87241506007, 8e-12);
    close(
        p.survival_probability(1.5) * alive.survival,
        p.survival_probability(3.5),
        4e-15,
    );
    close(
        p.at_times(1.5, 3.5, State(0.12)).unwrap().survival,
        0.80665262550302,
        7e-15,
    );
    assert!((alive.survival - 0.87139276350).abs() > 1e-4);
    let same = p.at_times(1.5, 1.5, State(0.12)).unwrap();
    assert_eq!(same.survival, 1.);
    assert_eq!(same.default_probability, 0.);
    // Use real dated fixed-bond flows; match QL RiskyBondEngine's independent
    // discounting and midpoint-of-coupon-period recovery of face (not its faulty x0²).
    let dates = [0, 183, 365, 605, 870, 1095, 1460, 1825].map(|n| a.add_days(n));
    let rate = InterestRate::try_new(0.0575, DayCounter::Act365Fixed, Compounding::Simple).unwrap();
    let coupons = dates
        .windows(2)
        .map(|w| DatedFixedCoupon {
            accrual_start: w[0],
            accrual_end: w[1],
            reference_start: w[0],
            reference_end: w[1],
            payment_date: w[1],
            ex_coupon_date: None,
            notional: 100.,
            rate: rate.clone(),
        })
        .collect();
    let bond = DatedFixedBond::try_new(
        a,
        coupons,
        vec![DatedPrincipal {
            payment_date: dates[7],
            face_repaid: 100.,
            amount: 100.,
        }],
    )
    .unwrap();
    let df = |d: Date| (-0.025 * f64::from(d - a) / 365.).exp();
    let promised: f64 = bond
        .cashflows()
        .iter()
        .map(|cf| cf.amount * df(cf.payment_date) * p.spot_at(cf.payment_date).unwrap().survival)
        .sum();
    let recovery: f64 = dates
        .windows(2)
        .map(|w| {
            let mid = w[0].add_days((w[1] - w[0]) / 2);
            40. * df(mid)
                * p.spot_at(w[0]).unwrap().survival
                * p.at_dates(w[0], w[1], Alive).unwrap().default_probability
        })
        .sum();
    close(promised + recovery, 95.76579932128735, 5e-13);
    close(recovery * 1.5, 16.527_248_642_221_73, 3e-13);
}
#[test]
fn fitted_market_marginal_state_hump_and_tail_are_distinct() {
    let x = fit(
        params(),
        vec![1., 913. / 365., 5.],
        vec![0.07, 0.085, 0.078],
        AffineTail::Flat,
    )
    .unwrap();
    let m = x.fitted_market().unwrap();
    for (s, t) in [
        (0., 0.),
        (0., 2.),
        (1., 2.5),
        (1.5, 3.5),
        (4., 6.),
        (7., 8.),
    ] {
        let f = x.at_times(s, t, Alive).unwrap();
        close(f.log_survival, -m.integrated_hazard(s, t), 2e-16);
        close(
            f.default_probability,
            m.conditional_default_probability(s, t),
            2e-16,
        );
    }
    // Existing ISDA engine consumes the fitted marginal, not a fictional
    // bucket-constant interpolation of the state-conditioned nonlinear law.
    let a = origin();
    let cal = Arc::new(BitsetCalendar::weekend_only());
    use ql_credit::{DatedCds, IsdaDiscount, ProtectionSide, price_dated_isda_cds};
    use ql_time::{BusinessDayConvention::Unadjusted, DateGenerationRule, Period, ScheduleBuilder};
    let schedule = ScheduleBuilder::new(a, a.add_days(1825), Period::Months(3), cal.clone())
        .convention(Unadjusted)
        .rule(DateGenerationRule::Forward)
        .try_build()
        .unwrap();
    let trade = DatedCds::try_new(&schedule, &cal, Unadjusted, a, a, a, false, false).unwrap();
    let value = price_dated_isda_cds(
        &trade,
        ProtectionSide::Buyer,
        100.,
        0.019,
        0.,
        0.4,
        &IsdaDiscount::Flat(ql_curves::FlatForwardCurve::new(a, 0.025)),
        m,
    )
    .unwrap();
    close(value.npv, 10.860692119403595, 1e-12);
    assert_eq!(x.hazard_rate(1.), 0.07);
    assert_eq!(x.at_times(1., 1., Alive).unwrap().hazard_rate, 0.085);
    close(
        x.at_times(0., 2., State(0.)).unwrap().survival,
        0.8899372747794843,
        4e-15,
    );
    let p = CirIntensity {
        x0: 0.035,
        kappa: 0.2,
        theta: 0.045,
        sigma: 0.275,
    };
    // Both endpoints of the 5y bucket have positive shifts, but its interior
    // h_C maximum (.035755608... at .82624y) exceeds the market.
    assert!(matches!(
        fit(p, vec![5.], vec![0.0354], AffineTail::Reject),
        Err(E::NegativeShift)
    ));
    assert!(fit(p, vec![0.1], vec![0.0354], AffineTail::Reject).is_ok());
    assert!(matches!(
        fit(p, vec![0.1], vec![0.0354], AffineTail::Flat),
        Err(E::NegativeShift)
    ));
    // Two adjacent executable market quotes straddle the maximizer on
    // the *infinite* tail (ordinary rounded B∞ admits the smaller quote).
    let asym = CirIntensity {
        x0: 0.024924574995277605,
        kappa: 0.07671283256209732,
        theta: 0.4056311426649059,
        sigma: 0.48483921756038134,
    };
    let lo = 0.08117610040378422_f64;
    assert!(matches!(
        fit(asym, vec![1.6335364085593271], vec![lo], AffineTail::Flat),
        Err(E::NegativeShift)
    ));
    assert!(
        fit(
            asym,
            vec![1.6335364085593271],
            vec![lo.next_up()],
            AffineTail::Flat
        )
        .is_ok()
    );
    // A decreasing CIR marginal still strictly exceeds its limiting 5% at
    // every finite time, even where an exponential alone is unrepresentable.
    let falling = CirIntensity {
        x0: 0.1,
        kappa: 0.25,
        theta: 0.1,
        sigma: 0.5,
    };
    assert!(matches!(
        fit(
            falling,
            vec![2e6, 2e6 + 1.],
            vec![0.2, 0.05],
            AffineTail::Reject
        ),
        Err(E::NegativeShift)
    ));
    let q = fit(p, vec![5.], vec![0.036], AffineTail::Reject).unwrap();
    assert_eq!(q.at_times(0., 5.1, Alive), Err(E::Range));
    assert!(q.survival_probability(6.).is_nan());
}
#[test]
fn tiny_binding_shift_positive_pd_and_underflowed_survivors() {
    let p = params();
    let m = fit(p, vec![5.], vec![40.], AffineTail::Flat).unwrap();
    assert_eq!(m.survival_probability(20.), 0.);
    assert_eq!(m.at_times(0., 20., Alive).unwrap().log_survival, -800.);
    close(
        m.conditional_default_probability(20., 20.01),
        0.3296799539643607,
        9e-14,
    );
    close(
        m.at_times(20., 20.01, State(0.12)).unwrap().survival,
        0.6698950798350126,
        9e-14,
    );
    let dense = fit(params(), vec![1.], vec![1e308], AffineTail::Flat)
        .unwrap()
        .at_times(0., 7.6e-306, Alive)
        .unwrap();
    assert_eq!(dense.survival, 0.);
    close(
        dense.default_density,
        (1e308_f64.ln() + dense.log_survival).exp(),
        1e-32,
    );
    // Fitting the asymptotic mean is valid although the marginal forward
    // rounds to θ for decades; the zero-state shift still has an exponential tail.
    let ds = CirIntensity {
        x0: 0.01413017915633593,
        kappa: 0.30315774405836926,
        theta: 0.14414595699455832,
        sigma: 0.,
    };
    let q = fit(ds, vec![10.], vec![ds.theta], AffineTail::Flat)
        .unwrap()
        .at_times(1000., 1000., State(0.))
        .unwrap();
    let tail = (ds.theta - ds.x0) * (-1000. * ds.kappa).exp();
    close(q.hazard_rate, tail, tail * 3e-13);
    // A subnormal interpolated midpoint must not disappear before multiplying
    // by its span: a two-year linear ramp 0→minsub carries one minsub of hazard.
    let tiny = f64::from_bits(1);
    let a = origin();
    let ramp = DatedAffineSurvival::from_shift(
        a,
        DayCounter::Act365Fixed,
        CirIntensity {
            x0: 0.,
            kappa: 0.,
            theta: 0.,
            sigma: 0.,
        },
        vec![(a, 0.), (a.add_days(730), tiny)],
        AffineTail::Reject,
    )
    .unwrap();
    assert_eq!(
        ramp.spot_at(a.add_days(730)).unwrap().default_probability,
        tiny
    );
    // A vanishing B′ is not a vanishing hazard when multiplied by a large state.
    let a = origin();
    let pure = DatedAffineSurvival::from_shift(
        a,
        DayCounter::Act365Fixed,
        CirIntensity {
            x0: 1e300,
            kappa: 1.,
            theta: 0.,
            sigma: 0.,
        },
        vec![(a, 0.)],
        AffineTail::Flat,
    )
    .unwrap();
    let far = pure.at_times(0., 800., Alive).unwrap();
    close(far.hazard_rate, 3.667874584177687e-48, 2e-61);
    // Binding market h=x0 at t=0, zero current state. Preserve the leading
    // strictly positive terms even when Hmarket and K both round to x0·dt.
    let dt = 1e-20;
    for (kappa, sigma, h) in [
        (0.65, 0., 0.035 * 0.65 * dt * dt / 2.),
        (0., 0.24, 0.035 * 0.24 * 0.24 * dt * dt * dt / 6.),
    ] {
        let q = fit(
            CirIntensity {
                x0: 0.035,
                kappa,
                theta: 0.,
                sigma,
            },
            vec![1.],
            vec![0.035],
            AffineTail::Flat,
        )
        .unwrap();
        let point = q.at_times(0., dt, State(0.)).unwrap();
        close(point.default_probability, h, 2e-14 * h);
        assert_eq!(point.survival, 1.);
    }
}
#[test]
fn live_market_and_state_risk_zero_diffusion_domain_and_clock_plateau() {
    type J = Dual2<2>;
    let p = CirIntensity {
        x0: J::from_value(0.035),
        theta: J::from_value(0.06),
        kappa: J::from_value(0.65),
        sigma: J::from_value(0.),
    };
    let m = SurvivalProbabilityCurve::new(origin(), vec![5.], vec![J::variable(0.2, 0)]);
    let law =
        DatedAffineSurvival::fit_market(DayCounter::Act365Fixed, p, m, AffineTail::Flat).unwrap();
    let z = law.at_times(1.5, 3.5, State(J::variable(0.12, 1))).unwrap();
    let b = -(-0.65_f64 * 2.).exp_m1() / 0.65;
    let mu = 0.06 + (0.035 - 0.06) * (-0.65_f64 * 1.5).exp();
    let sv = (-0.4 - b * (0.12 - mu)).exp();
    close(z.survival.val, sv, 4e-15);
    close(z.survival.d1[0], -2. * sv, 4e-14);
    close(z.survival.d1[1], -b * sv, 4e-14);
    close(z.survival.d2[0][1], 2. * b * sv, 8e-14);
    let a = Date::from_ymd(2025, 1, 4).unwrap();
    let calendar = Arc::new(BitsetCalendar::weekend_only());
    let clock = DayCounter::Business252(calendar);
    let model = DatedAffineSurvival::from_shift(
        a,
        clock.clone(),
        params(),
        vec![(a, 0.02)],
        AffineTail::Flat,
    )
    .unwrap();
    assert_eq!(
        model.spot_at(a.add_days(2)).unwrap().default_probability,
        0.
    );
    assert!(
        DatedAffineSurvival::from_shift(
            a,
            clock,
            params(),
            vec![(a, 0.01), (a.add_days(1), 0.02)],
            AffineTail::Flat
        )
        .is_err()
    );
    assert!(model.at_dates(a.add_days(1), a, Alive).is_err());
    assert!(model.at_times(0., 1., State(-0.2)).is_err());
    assert!(
        DatedAffineSurvival::from_shift(
            a,
            DayCounter::Act360IncludeLast,
            params(),
            vec![(a, 0.)],
            AffineTail::Flat
        )
        .is_err()
    );
}

#[test]
fn underflowed_survival_transports_density_and_interval_mass_risk() {
    use ql_ad::{Real, TapeScope};

    fn law<T: Real>(rates: Vec<T>) -> DatedAffineSurvival<T> {
        let clocks = (1..=rates.len()).map(|i| i as f64).collect();
        let m = SurvivalProbabilityCurve::new(origin(), clocks, rates);
        DatedAffineSurvival::fit_market(
            DayCounter::Act365Fixed,
            CirIntensity {
                x0: T::zero(),
                kappa: T::zero(),
                theta: T::zero(),
                sigma: T::zero(),
            },
            m,
            AffineTail::Flat,
        )
        .unwrap()
    }
    fn outputs<T: Real>(y: T) -> [T; 5] {
        let at = law(vec![T::from_f64(800.) + y])
            .at_times(0., 1., Alive)
            .unwrap();
        let later = law(vec![T::from_f64(800.), T::one() + y]);
        [
            at.survival,
            at.default_probability,
            at.default_density,
            later.default_density(1.5),
            later.default_probability(1., 2.),
        ]
    }
    let g = 1e150;
    let scaled = |h: f64| {
        let half = (-0.5 * h).exp();
        ((half * g) * half, (half * g).powi(2))
    };
    let (a, b) = scaled(800.);
    let (c, d) = scaled(800.5);
    let (u, v) = scaled(801.);
    // The later density is exp(−800−(1+y)/2)*(1+y); its first
    // sensitivity is positive even though the survival sensitivity is negative.
    let reference = [
        (0., -a, b),
        (1., a, -b),
        (0., -799. * a, 798. * b),
        (0., 0.5 * c, -0.75 * d),
        (0., u, -v),
    ];
    let check = |i: usize, level, delta, gamma| {
        let (p, d, h) = reference[i];
        assert_eq!(level, p);
        close(delta, d, 2e-14 * d.abs());
        close(gamma, h, 2e-14 * h.abs());
    };
    for (i, w) in outputs(Dual2::<1>::variable(0., 0) * g).iter().enumerate() {
        check(i, w.val, w.d1[0], w.d2[0][0]);
    }
    TapeScope::start_recording_with_hessian();
    let x = TapeScope::with_active(|t| t.input(0.));
    let out = outputs(x * g);
    let tape = TapeScope::stop_recording().unwrap();
    for (i, w) in out.iter().enumerate() {
        let (p, d, h) = tape.value_grad_and_hessian(w, &[x]);
        check(i, p, d[0], h[0][0]);
    }

    // The conditional PD's *stand-alone* Hessian exceeds f64, but its
    // previously survived share of unconditional loss and risk is representable.
    let huge = 1e200;
    let later = law(vec![
        Dual2::<1>::from_value(800.),
        Dual2::from_value(1.) + Dual2::variable(0., 0) * huge,
    ]);
    let f = later.default_probability(1., 2.);
    let root = (-400.5_f64).exp() * huge;
    close(f.d2[0][0], -root * root, 2e-14 * root * root);
}

#[test]
fn adjacent_market_knots_do_not_change_width_after_conditioning() {
    type J = Dual2<1>;
    let c = J::from_value;
    let end = 1_f64;
    let knot = end.next_down();
    let rate = J::variable(1., 0) / (end - knot);
    let market = SurvivalProbabilityCurve::new(origin(), vec![knot, end], vec![c(0.), rate]);
    let p = CirIntensity {
        x0: c(0.),
        theta: c(0.),
        kappa: c(0.),
        sigma: c(0.),
    };
    let fit = DatedAffineSurvival::fit_market(
        DayCounter::Act365Fixed,
        p,
        market.clone(),
        AffineTail::Reject,
    )
    .unwrap();
    let tc = DatedAffineSurvival::time_changed_market(
        DayCounter::Act365Fixed,
        CirIntensity { x0: c(1.), ..p },
        market,
        AffineTail::Reject,
    )
    .unwrap();
    for start in [0., f64::EPSILON / 4., 0.5, knot] {
        assert_eq!(
            tc.operational_span(start, end).unwrap().into_parts(),
            J::variable(1., 0).into_parts()
        );
        for law in [&fit, &tc] {
            let at = law.at_times(start, end, Alive).unwrap();
            assert_eq!(
                at.log_survival.into_parts(),
                (-J::variable(1., 0)).into_parts()
            );
            let pd = law
                .interval_times(start, start, end, Alive)
                .unwrap()
                .mass()
                .unwrap();
            close(pd.val, -(-1_f64).exp_m1(), 1e-15);
            close(pd.d1[0], (-1_f64).exp(), 1e-15);
            close(pd.d2[0][0], -(-1_f64).exp(), 1e-15);
        }
    }
}

#[test]
fn failed_affine_fit_and_interval_preserve_the_callers_tape() {
    use ql_ad::{Real, TapeScope, TapeVar};
    let _guard = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|t| t.input(0.1));
    let c = TapeVar::from_f64;
    let p = CirIntensity {
        x0: c(0.),
        kappa: c(0.5),
        theta: c(0.04),
        sigma: c(0.25),
    };
    let market = SurvivalProbabilityCurve::new(origin(), vec![1., 2.], vec![x, c(0.)]);
    TapeScope::set_mark();
    let state = || TapeScope::with_active(|t| (t.len(), t.mark()));
    let before = state();
    assert!(matches!(
        DatedAffineSurvival::fit_market(DayCounter::Act365Fixed, p, market, AffineTail::Reject),
        Err(E::NegativeShift)
    ));
    assert_eq!(state(), before);
    let a = origin();
    let law = DatedAffineSurvival::from_shift(
        a,
        DayCounter::Act365Fixed,
        p,
        vec![(a, x), (a.add_days(365), c(0.05))],
        AffineTail::Reject,
    )
    .unwrap();
    let price = law.at_times(0., 1., Alive).unwrap().survival;
    let before = state();
    assert!(matches!(
        law.interval_times(0., 0.5, 2., Alive),
        Err(E::Range)
    ));
    assert_eq!(state(), before);
    assert!(matches!(
        law.interval_dates(a, a.add_days(180), a.add_days(366), Alive),
        Err(E::Range)
    ));
    assert_eq!(state(), before);
    assert!(law.default_probability(0.5, 2.).val().is_nan());
    assert_eq!(state(), before);
    let g = TapeScope::gradient_from(price);
    close(g.gradient(x), -0.5 * price.val(), 2e-15);
}
