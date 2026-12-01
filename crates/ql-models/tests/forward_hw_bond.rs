use ql_ad::{Dual, Dual2, Real};
use ql_models::{HullWhite1F, HwBondCashflow, HwBondOptionError};
fn close(a: f64, b: f64, t: f64) {
    assert!((a - b).abs() < t, "{a} vs {b}");
}
fn value<T: Real>(vol: T, rate: T, call: bool) -> T {
    let df = |t: f64| (-rate * t - 0.001 * t * t).exp();
    let flows = [(3., 0.0125), (4.5, 0.035), (8., 1.091)].map(|(t, c)| HwBondCashflow {
        payment_time: t,
        discount: df(t),
        amount: T::from_f64(c),
    });
    HullWhite1F {
        a: T::from_f64(0.12),
        sigma: vol,
    }
    .forward_coupon_bond_option(2., 2.5, df(2.5), &flows, T::one(), call)
    .unwrap()
}
#[test]
fn two_curve_directions_through_moving_exercise_boundary_match_direct_gaussian_integral() {
    for (call, p, dr) in [
        (false, 0.08149144553254173, 3.5593652909081395),
        (true, 0.005823301358282216, -0.7445934534335789),
    ] {
        let v = value(
            Dual2::<2>::variable(0.018, 0),
            Dual2::variable(0.03, 1),
            call,
        );
        close(v.val, p, 1e-13);
        close(v.d1[0], 0.962422178558, 2e-7);
        close(v.d1[1], dr, 2e-7);
        close(v.d2[0][1], -68.032893, 3e-5);
        close(v.d2[0][1], v.d2[1][0], 1e-12);
    }
}
#[test]
fn tiny_atm_forward_bond_vol_has_a_nonzero_price_and_vega() {
    let exp = 1.;
    let start = 1.5;
    let end = 4.;
    let a = 0.1;
    let load = ((-a * 0.5_f64).exp() * (-(-a * (end - start)).exp_m1()) / a)
        * (-(-2. * a).exp_m1() / (2. * a)).sqrt();
    let expected = load / std::f64::consts::TAU.sqrt();
    let b = [HwBondCashflow {
        payment_time: end,
        discount: Dual::<1>::from_value(0.95),
        amount: Dual::from_value(1.),
    }];
    for s in [0., 1e-16, 1e-22] {
        let hw = HullWhite1F {
            a: Dual::from_value(a),
            sigma: Dual::variable(s, 0),
        };
        let p = hw
            .forward_coupon_bond_option(
                exp,
                start,
                Dual::from_value(1.),
                &b,
                Dual::from_value(0.95),
                true,
            )
            .unwrap();
        assert!((p.val - 0.95 * expected * s).abs() <= 2e-14 * s);
        close(p.d[0], 0.95 * expected, 1e-12);
    }
}
#[test]
fn deterministic_start_cash_is_not_an_exercise_factor() {
    let hw = HullWhite1F { a: 0., sigma: 0.02 };
    let c = |t, p, x| HwBondCashflow {
        payment_time: t,
        discount: p,
        amount: x,
    };
    close(
        hw.forward_coupon_bond_option(
            1.,
            2.,
            0.97,
            &[c(2., 0.97, 1.), c(3., 0.95, 0.2)],
            0.8,
            true,
        )
        .unwrap(),
        0.2 * 0.97 + 0.2 * 0.95,
        1e-14,
    );
    assert_eq!(
        hw.forward_coupon_bond_option(1., 2., 0.97, &[c(2.5, 0.95, -0.2)], 1., true),
        Err(HwBondOptionError::InvalidTerms)
    );
}

#[test]
fn splitting_a_redemption_does_not_change_tiny_vol_moneyness_or_vega() {
    let tiny = 2f64.powi(-53);
    let k = 1. + 4. * tiny;
    let cash = |c| HwBondCashflow {
        payment_time: 2.,
        discount: Dual::<1>::from_value(1.),
        amount: Dual::from_value(c),
    };
    for sigma in [0., 1e-16, 1e-15] {
        let hw = HullWhite1F {
            a: Dual::from_value(0.),
            sigma: Dual::variable(sigma, 0),
        };
        let val = |cs: &[HwBondCashflow<Dual<1>>]| {
            hw.forward_coupon_bond_option(
                1.,
                1.,
                Dual::from_value(1.),
                cs,
                Dual::from_value(k),
                true,
            )
            .unwrap()
        };
        let whole = val(&[cash(k)]);
        for cs in [
            [cash(1.), cash(tiny), cash(tiny), cash(tiny), cash(tiny)],
            [cash(tiny), cash(tiny), cash(tiny), cash(tiny), cash(1.)],
        ] {
            let split = val(&cs);
            assert!((split.val - whole.val).abs() <= 1e-14 * sigma);
            close(split.d[0], k / std::f64::consts::TAU.sqrt(), 1e-14);
        }
    }
}
