use ql_ad::Dual2;
use ql_curves::{Compounding::*, InterestRate, InterestRateError::*};
use ql_time::{Date, DayCounter::*, Frequency::*};

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 2e-14 * expected.abs().max(1.),
        "{actual} != {expected}"
    );
}

#[test]
fn cpp_factors_discount_jets_and_equivalent_quotes() {
    // QuantLib deb55dc, r=-3.1%, 0%, 8%, t=0.875. Last column is a semiannual quote.
    for (c, r, [compound, discount, delta, gamma, equiv]) in [
        (
            Simple,
            -0.031,
            [
                0.972875,
                1.0278812797121932,
                -0.924472434534929,
                1.6629338408697167,
                -0.03118255397911729,
            ],
        ),
        (Simple, 0.0, [1.0, 1.0, -0.875, 1.53125, 0.0]),
        (
            Simple,
            0.08,
            [
                1.07,
                0.9345794392523364,
                -0.7642588872390602,
                1.249956123989117,
                0.07883837760069712,
            ],
        ),
        (
            Compounded(Quarterly),
            -0.031,
            [
                0.9731367561776224,
                1.0276047982483916,
                -0.9061770707657774,
                1.0274116448591581,
                -0.030879875000000112,
            ],
        ),
        (
            Compounded(Quarterly),
            0.0,
            [1.0, 1.0, -0.875, 0.984375, 0.0],
        ),
        (
            Compounded(Quarterly),
            0.08,
            [
                1.0717675436629344,
                0.9330381442437998,
                -0.8004003688365929,
                0.8827945244521246,
                0.08079999999999998,
            ],
        ),
        (
            Continuous,
            -0.031,
            [
                0.9732395789732141,
                1.0274962317654803,
                -0.8990592027947952,
                0.7866768024454459,
                -0.030760986496534137,
            ],
        ),
        (Continuous, 0.0, [1.0, 1.0, -0.875, 0.765625, 0.0]),
        (
            Continuous,
            0.08,
            [
                1.0725081812542165,
                0.9323938199059482,
                -0.8158445924177047,
                0.7138640183654915,
                0.08162154838477642,
            ],
        ),
    ] {
        let quote = InterestRate::try_new(Dual2::<1>::variable(r, 0), Act360, c).unwrap();
        let t = Dual2::from_value(0.875);
        let d = quote.discount_factor(t).unwrap();
        close(d.val, discount);
        close(d.d1[0], delta);
        close(d.d2[0][0], gamma);
        close(quote.compound_factor(t).unwrap().val, compound);
        close(
            quote
                .equivalent_rate(Compounded(Semiannual), t)
                .unwrap()
                .rate()
                .val,
            equiv,
        );
        close(
            InterestRate::implied_rate(compound, Act360, c, 0.875)
                .unwrap()
                .rate(),
            r,
        );
    }
}

#[test]
fn dated_conversion_uses_each_year_fraction_and_reference_coupon() {
    let a = Date::from_ymd(2024, 1, 1).unwrap();
    let b = Date::from_ymd(2024, 4, 1).unwrap();
    let reference = Some((a, Date::from_ymd(2024, 7, 1).unwrap()));
    let source = InterestRate::try_new(
        0.06,
        ActActIcma {
            frequency: Semiannual,
        },
        Simple,
    )
    .unwrap();
    let target = source
        .equivalent_rate_between(Act360, Continuous, a, b, reference)
        .unwrap();
    close(
        source.compound_factor_between(a, b, reference).unwrap(),
        1.015,
    );
    close(target.rate(), 1.015_f64.ln() * 360. / 91.);
    close(
        target.discount_factor_between(a, b, reference).unwrap(),
        1. / 1.015,
    );
    let implied = InterestRate::implied_rate_between(
        1.015,
        source.day_counter().clone(),
        Simple,
        a,
        b,
        reference,
    )
    .unwrap();
    close(implied.rate(), 0.06);
    assert_eq!(
        source.discount_factor_between(b, a, None),
        Err(InvalidPeriod)
    );
    assert_eq!(
        target.compound_factor_between(a, b, Some((a, a))),
        Err(InvalidPeriod)
    );
}

#[test]
fn unit_growth_keeps_inverse_jets_and_tiny_positive_rates_do_not_disappear() {
    let unit = Dual2::<1>::variable(1., 0);
    let r = InterestRate::implied_rate(unit, Act360, Compounded(Quarterly), Dual2::from_value(0.5))
        .unwrap()
        .rate();
    close(r.val, 0.0);
    close(r.d1[0], 2.);
    close(r.d2[0][0], -1.);
    // The year fraction can be so short that r*t rounds to zero. An equivalent
    // simple quote still tends to the instantaneous continuously compounded rate.
    let continuous = InterestRate::try_new(0.06, Act360, Continuous).unwrap();
    assert_eq!(
        continuous
            .equivalent_rate(Simple, f64::from_bits(1))
            .unwrap()
            .rate(),
        0.06
    );
    let subnormal = f64::from_bits(1);
    let periodic = InterestRate::try_new(subnormal, Act360, Compounded(Daily)).unwrap();
    assert_eq!(
        periodic.equivalent_rate(Continuous, 1.0).unwrap().rate(),
        subnormal
    );
    let t = 0.25;
    for source in [Simple, Continuous, Compounded(Monthly)] {
        let small = InterestRate::try_new(1e-22, Act365Fixed, source).unwrap();
        assert_eq!(small.compound_factor(t).unwrap(), 1.0);
        for target in [Simple, Continuous, Compounded(Semiannual)] {
            assert!((small.equivalent_rate(target, t).unwrap().rate() / 1e-22 - 1.).abs() < 1e-14);
        }
        assert_eq!(small.equivalent_rate(Simple, 0.).unwrap().rate(), 0.);
    }
}

#[test]
fn identity_quotes_preserve_jets_and_check_domains() {
    let start = Date::from_ymd(2025, 1, 1).unwrap();
    let end = start.add_days(36_000);
    for (r, source, target) in [
        (-0.009999999999999997, Simple, Simple),
        (-0.9999999999999994, Compounded(Annual), Compounded(Annual)),
        (
            -1.999999999999999,
            Compounded(Semiannual),
            Compounded(Biannual),
        ),
    ] {
        let rate = Dual2::<2>::variable(r, 0);
        let quote = InterestRate::try_new(rate, Act360, source).unwrap();
        let result = quote
            .equivalent_rate(target, Dual2::variable(100., 1))
            .unwrap();
        assert_eq!(result.rate().val, rate.val);
        assert_eq!(result.rate().d2, rate.d2);
        assert_eq!(result.rate().d1, rate.d1);
        assert_eq!(result.compounding(), target);
        let dated = quote
            .equivalent_rate_between(Act360, target, start, end, None)
            .unwrap();
        assert_eq!(dated, result);
        assert_eq!(dated.rate().d2, rate.d2);
        assert_eq!(dated.rate().d1, rate.d1);
    }

    let quote = InterestRate::try_new(0.06, Act360, Simple).unwrap();
    let dated = quote
        .equivalent_rate_between(Act365Fixed, Simple, start, start.add_days(1), None)
        .unwrap();
    close(dated.rate(), 0.06 * 365. / 360.);
    assert_eq!(quote.equivalent_rate(Simple, 0.).unwrap().rate(), 0.);
    assert_eq!(quote.equivalent_rate(Simple, -1.), Err(InvalidPeriod));
    assert_eq!(quote.equivalent_rate(Simple, f64::NAN), Err(NonFinite));
    let invalid = InterestRate::try_new(-0.02, Act360, Simple).unwrap();
    assert_eq!(invalid.equivalent_rate(Simple, 100.), Err(InvalidFactor));
    let mixed = InterestRate::try_new(0.06, Act360, SimpleThenCompounded(Annual)).unwrap();
    assert_eq!(
        mixed.equivalent_rate(mixed.compounding(), 1.),
        Err(MixedCompounding)
    );
    let annual = InterestRate::try_new(0.06, Act360, Compounded(Annual)).unwrap();
    assert_eq!(
        annual.equivalent_rate(Compounded(Once), 1.),
        Err(InvalidFrequency)
    );
}

#[test]
fn direct_operations_reject_both_mixed_conventions_and_bad_domains() {
    let base = InterestRate::try_new(0.05, Act365Fixed, Simple).unwrap();
    for c in [
        SimpleThenCompounded(Semiannual),
        CompoundedThenSimple(Annual),
    ] {
        let mixed = InterestRate::try_new(0.05, Act360, c).unwrap();
        assert_eq!(mixed.compound_factor(1.), Err(MixedCompounding));
        assert_eq!(mixed.discount_factor(0.), Err(MixedCompounding));
        assert_eq!(
            InterestRate::implied_rate(1., Act365Fixed, c, 1.),
            Err(MixedCompounding)
        );
        assert_eq!(base.equivalent_rate(c, 0.), Err(MixedCompounding));
    }
    for f in [Once, NoFrequency] {
        assert_eq!(
            InterestRate::try_new(0., Act360, Compounded(f)),
            Err(InvalidFrequency)
        );
    }
    assert_eq!(
        InterestRate::try_new(-2., Act360, Compounded(Semiannual)),
        Err(InvalidFactor)
    );
    assert_eq!(
        InterestRate::implied_rate(0.9, Act365Fixed, Continuous, 0.),
        Err(InvalidPeriod)
    );
    assert_eq!(
        InterestRate::implied_rate(0., Act365Fixed, Continuous, 1.),
        Err(InvalidFactor)
    );
    assert_eq!(base.discount_factor(-0.1), Err(InvalidPeriod));
    assert_eq!(
        InterestRate::try_new(-1., Act360, Simple)
            .unwrap()
            .compound_factor(1.),
        Err(InvalidFactor)
    );
    assert_eq!(
        InterestRate::try_new(800., Act360, Continuous)
            .unwrap()
            .compound_factor(1.),
        Err(NonFinite)
    );
    assert_eq!(
        InterestRate::implied_rate(1e-30, Act360, Simple, 1.),
        Err(InvalidFactor)
    );
    let poisoned = Dual2::<1> {
        val: 0.04,
        d1: [0.0],
        d2: [[f64::NAN]],
    };
    assert_eq!(
        InterestRate::try_new(poisoned, Act360, Simple),
        Err(NonFinite)
    );
    // Overflow failure rolls back ArenaTape nodes cleanly.
    let guard = ql_ad::TapeScope::guard();
    let r_tv = ql_ad::TapeScope::with_active(|t| t.input(0.05));
    let t_tv = ql_ad::TapeScope::with_active(|t| t.input(1e308));
    let ir_tv = InterestRate::try_new(r_tv, Act365Fixed, Continuous).unwrap();
    let len_before = ql_ad::TapeScope::with_active(|t| t.len());
    assert_eq!(ir_tv.compound_factor(t_tv), Err(NonFinite));
    assert_eq!(ql_ad::TapeScope::with_active(|t| t.len()), len_before);
    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}

#[test]
fn matching_simple_and_periodic_constants_are_linear_in_the_quote() {
    type D = Dual2<1>;
    for (f, n) in [(Annual, 1.), (Semiannual, 2.), (Quarterly, 4.)] {
        let t = D::from_value(1. / n);
        for (c1, c2) in [(Compounded(f), Simple), (Simple, Compounded(f))] {
            for raw in [-0.9999999999999994 * n, -0.999999 * n, 1e150] {
                let r = D::variable(raw, 0);
                let quote = InterestRate::try_new(r, Act360, c1).unwrap();
                let converted = quote.equivalent_rate(c2, t).unwrap().rate();
                assert_eq!(
                    (converted.val, converted.d1, converted.d2),
                    (r.val, r.d1, r.d2),
                    "{c1:?}, {c2:?}"
                );
            }
        }
        let c = D::variable(1e-10, 0);
        let implied = InterestRate::implied_rate(c, Act360, Compounded(f), t)
            .unwrap()
            .rate();
        assert_eq!((implied.d1, implied.d2), ([n], [[0.]]));
    }
}

#[test]
fn one_period_growth_is_linear_in_the_nominal_quote() {
    for (f, n) in [(Annual, 1.), (Semiannual, 2.), (Quarterly, 4.)] {
        let r = Dual2::<1>::variable(-0.9999999999999994 * n, 0);
        let quote = InterestRate::try_new(r, Act360, Compounded(f)).unwrap();
        let c = quote.compound_factor(Dual2::from_value(1. / n)).unwrap();
        assert_eq!((c.val, c.d1, c.d2), (1. + r.val / n, [1. / n], [[0.]]));
    }
}

#[test]
fn finite_simple_discount_and_force_are_independent_of_unquoted_growth_range() {
    let source = InterestRate::try_new(1e308, Act360, Simple).unwrap();
    assert_eq!(source.compound_factor(2.), Err(NonFinite));
    assert_eq!(source.discount_factor(2.).unwrap(), 5e-309);
    let force = source.equivalent_rate(Continuous, 2.).unwrap().rate();
    close(force, (1e308f64.ln() + 2f64.ln()) * 0.5);
    assert_eq!(
        source.equivalent_rate(Simple, 2.).unwrap().rate(),
        source.rate()
    );
}

#[test]
fn simple_conversion_scales_before_exponentiating_large_continuous_growth() {
    let quote = InterestRate::try_new(1., Act360, Continuous).unwrap();
    let simple = quote.equivalent_rate(Simple, 710.).unwrap();
    close(simple.rate(), (355f64.exp() / 710.) * 355f64.exp());
    close(simple.equivalent_rate(Continuous, 710.).unwrap().rate(), 1.);
}

#[test]
fn simple_day_count_conversion_is_linear_even_near_a_zero_factor() {
    let a = Date::from_ymd(2023, 1, 1).unwrap();
    let b = a.add_days(360);
    let r = Dual2::<1>::variable(-0.9999999999999994, 0);
    let src = InterestRate::try_new(r, Act360, Simple).unwrap();
    let v = src
        .equivalent_rate_between(Act365Fixed, Simple, a, b, None)
        .unwrap()
        .rate();
    assert_eq!(v.d2, [[0.]]);
    close(v.d1[0], 365. / 360.);
}

#[test]
fn an_active_coupon_period_keeps_the_time_loading_and_linear_nominal_quote() {
    type D = Dual2<2>;
    for (f, n) in [(Annual, 1.), (Quarterly, 4.)] {
        let t = D::variable(1. / n, 1);
        let r = D::variable(-0.9999999999999994 * n, 0);
        let quote = InterestRate::try_new(r, Act360, Compounded(f)).unwrap();
        let compound = quote.compound_factor(t).unwrap();
        let base = 1. + r.val / n;
        let force = n * base.ln();
        assert_eq!(compound.val, base);
        assert_eq!(compound.d1[0], 1. / n);
        close(compound.d1[1] / base, force);
        assert_eq!(compound.d2[0][0], 0.);
        close(compound.d2[0][1], 1. + base.ln());
        close(compound.d2[1][1] / base, force.powi(2));
        let simple = quote.equivalent_rate(Simple, t).unwrap().rate();
        assert_eq!(simple.val, r.val);
        assert_eq!(simple.d1[0], 1.);
        assert_eq!(simple.d2[0][0], 0.);
        close(simple.d1[1], n * (base * force - r.val));
        let inverse = InterestRate::implied_rate(D::variable(base, 0), Act360, Compounded(f), t)
            .unwrap()
            .rate();
        assert_eq!(inverse.d1[0], n);
        assert_eq!(inverse.d2[0][0], 0.);
        close(inverse.d1[1] / base, -n * force);
        let ann = InterestRate::try_new(r, Act360, Simple)
            .unwrap()
            .equivalent_rate(Compounded(f), t)
            .unwrap()
            .rate();
        assert_eq!((ann.val, ann.d1[0], ann.d2[0][0]), (r.val, 1., 0.));
        close(ann.d1[1], -simple.d1[1]);
    }
}

#[test]
fn active_tenor_and_rate_curvatures_survive_short_and_adjacent_periods() {
    type D = Dual2<2>;
    // Analytical second derivatives at the exact binary inputs.
    for (r, from, to, expect) in [
        (1.4, Compounded(Quarterly), Simple, 0.5766078538364441),
        (0.9, Simple, Compounded(Semiannual), 0.8908006002172981),
    ] {
        let q = InterestRate::try_new(D::variable(r, 0), Act360, from).unwrap();
        let v = q.equivalent_rate(to, D::variable(1e-5, 1)).unwrap().rate();
        assert!((v.d2[1][1] - expect).abs() < 2e-13, "{v:?}");
    }
    let r = D::variable(-0.9999999999999994, 0);
    let t = D::variable(1f64.next_up(), 1);
    let n = InterestRate::try_new(r, Act360, Compounded(Annual)).unwrap();
    close(n.compound_factor(t).unwrap().d2[0][0], 0.39999999999999697);
    close(
        n.equivalent_rate(Simple, t).unwrap().rate().d2[0][0],
        0.39999999999999686,
    );
    let s = InterestRate::try_new(r, Act360, Simple).unwrap();
    let inv = s.equivalent_rate(Compounded(Annual), t).unwrap().rate();
    close(inv.d2[0][0], -0.6666666666666717);
    close(inv.d2[0][1], 36.30485494767593);
    close(inv.d2[1][1], -69.94304322868472);
}
