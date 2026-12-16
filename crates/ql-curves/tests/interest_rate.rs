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
