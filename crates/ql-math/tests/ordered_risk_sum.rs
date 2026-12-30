use ql_ad::{Dual2, Real, TapeScope, TapeVar};
use ql_math::sample_moments::{OrderedRiskSum, OrderedSum};

fn net<T: Real>(terms: impl IntoIterator<Item = T>) -> T {
    let mut total = OrderedRiskSum::default();
    for x in terms {
        total.add(x);
    }
    total.value()
}

#[test]
fn scalar_and_constant_prices_retain_ordered_cash_bits() {
    let half = 0.5 * f64::EPSILON;
    for terms in [
        [1., half, half],
        [half, half, 1.],
        [1e17, 1., -1e17],
        [1e308, 1e308, -1e308],
    ] {
        let mut cash = OrderedSum::default();
        for x in terms {
            cash.add(x);
        }
        let expected = cash.value().to_bits();
        assert_eq!(net(terms).to_bits(), expected);
        assert_eq!(net(terms.map(Dual2::<2>::from_f64)).val.to_bits(), expected);
    }
    assert_ne!(net([1., half, half]), net([half, half, 1.]));
}

#[test]
fn ordinary_charge_totals_preserve_risk_and_caller_order_separately() {
    let x = Dual2::<1>::variable(0., 0);
    let risk = x * x + x;
    let large = risk * 1e17;
    let mut total = OrderedRiskSum::default();
    for charge in [large + 1., risk + 1., -large + 1.] {
        total.add(charge);
    }
    let out = total.uncompensated_value();
    assert_eq!(out.into_parts(), (3., [1.], [[2.]]));

    // A one-ulp spread about a common price activates the cash correction.
    let mut total = OrderedRiskSum::default();
    for charge in [1., 1_f64.next_up(), 1_f64.next_up()] {
        total.add(charge);
    }
    assert_eq!(total.uncompensated_value(), 3.);
    assert_eq!(total.value(), 3_f64.next_up());
}

#[test]
fn gradients_and_mixed_curvature_can_cancel_without_cash_cancellation() {
    let x = Dual2::<2>::variable(1., 0);
    let y = Dual2::variable(2., 1);
    let netted = x * x * y;
    let offset = (netted - 2.) * 1e17;
    let huge = (x - 1.) * 1e308;
    for total in [
        net([offset, netted, -offset]),
        net([huge, huge, netted, -huge, -huge]),
    ] {
        assert_eq!(total.val, netted.val);
        assert_eq!(total.d1, netted.d1);
        assert_eq!(total.d2, netted.d2);
    }
}

#[test]
fn constant_streams_leave_the_tape_untouched_and_live_terms_retain_their_gradient() {
    let _scope = TapeScope::guard();
    let before = TapeScope::with_active(|t| t.len());
    assert_eq!(net([1e17, 1., -1e17].map(TapeVar::from_f64)).val(), 1.);
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let x = TapeScope::with_active(|t| t.input(2.));
    let offset = (x - 2.) * 1e17;
    let y = net([offset, x * x, -offset]);
    assert_eq!(y.val(), 4.);
    assert_eq!(TapeScope::gradient_from(y).gradient(x), 4.);
}

#[test]
fn common_weight_is_applied_after_netting_and_before_restoring_units() {
    let c = Dual2::<1>::from_value;
    let x = Dual2::<1>::variable(0., 0);
    for (legs, weight, expected) in [
        ([1e16, -1e16 + 2.], 0.18, 0.36),
        ([1e308, 1e308], 0.25, 5e307),
    ] {
        let mut scalar = OrderedSum::default();
        let mut active = OrderedRiskSum::default();
        for value in legs {
            scalar.add(value);
            active.add(c(value) + (x + x * x * 0.5) * value);
        }
        assert_eq!(scalar.weighted_value(weight), expected);
        assert_eq!(
            active.weighted_value(weight).into_parts(),
            (expected, [expected], [[expected]])
        );
    }
    let _guard = TapeScope::guard();
    let x = TapeScope::with_active(|t| t.input(0.));
    let mut total = OrderedRiskSum::default();
    for scale in [1e30, 2., -1e30] {
        total.add(x * scale);
    }
    let y = total.weighted_value(0.18);
    assert_eq!(TapeScope::gradient_from(y).gradient(x), 0.36);
}
