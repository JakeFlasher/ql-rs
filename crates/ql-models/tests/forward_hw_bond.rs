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
fn atm_exercise_boundary_resolves_curvature_below_machine_precision() {
    use ql_models::hull_white::forward_bond_option::{GaussianTerm, gaussian_exposure_pair};
    let c = Dual2::<1>::from_value;
    for (maturities, curvature) in [([2., 2.], 0.25), ([2., 4.], 4.625)] {
        let flows = maturities.map(|payment_time| HwBondCashflow {
            payment_time,
            discount: c(1.),
            amount: c(0.5),
        });
        // For b_i=T_i-1 and L_j=mean(b_i^j), the ATM boundary starts
        // at -sigma L₂/(2L₁). The normalized curvature tends to
        // -(L₃ - 3L₂²/(4L₁)) times the density at zero.
        for sigma in [1e-12, 1e-16, 1e-200] {
            let hw = HullWhite1F {
                a: c(0.),
                sigma: Dual2::variable(sigma, 0),
            };
            let term = |amount, loading| GaussianTerm {
                pv: c(amount),
                vol: hw.sigma * loading,
            };
            let (positive, negative) = gaussian_exposure_pair(&[
                term(-1., 0.),
                term(0.5, 1.),
                term(0.5, maturities[1] - 1.),
            ])
            .unwrap();
            for call in [true, false] {
                let price = hw
                    .forward_coupon_bond_option(1., 1., c(1.), &flows, c(1.), call)
                    .unwrap();
                close(
                    price.d2[0][0] / sigma,
                    -curvature / std::f64::consts::TAU.sqrt(),
                    1e-12,
                );
                let side = if call { positive } else { negative };
                close(side.val / sigma, price.val / sigma, 1e-13);
                close(side.d2[0][0] / sigma, price.d2[0][0] / sigma, 1e-12);
            }
        }
    }
}

#[test]
fn lgm_discount_loading_retains_small_increments_and_volatilities() {
    use ql_curves::FlatForwardCurve;
    use ql_models::IrLgm1fParametrization;
    use ql_time::Date;
    let c = Dual::<1>::from_value;
    let curve = FlatForwardCurve::new(Date(0), c(0.));
    for (a, sigma, maturity) in [
        (50., 0.01, 2.),
        (0.25, 1e-200, 2.),
        (0.25, 0.01, 1_f64.next_up()),
    ] {
        let sigma = Dual::variable(sigma, 0);
        let model = IrLgm1fParametrization::from_hull_white_constant(c(a), sigma).unwrap();
        let hw = HullWhite1F { a: c(a), sigma };
        let expected = hw.zcb_call_put(&curve, 1., maturity, c(1.), true);
        assert!(expected.val > 0. && expected.d[0] > 0.);
        let price = model.zcb_option(&curve, 1., maturity, c(1.), true).unwrap();
        close(price.val / expected.val, 1., 1e-13);
        close(price.d[0] / expected.d[0], 1., 1e-13);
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

#[test]
fn shared_swaption_rejects_bad_loadings_without_publishing_a_trial() {
    use ql_ad::TapeScope;
    use ql_curves::FlatForwardCurve;
    use ql_models::hull_white::price_fixed_swaption;
    use ql_time::Date;

    let guard = TapeScope::guard_with_hessian();
    let input = TapeScope::with_active(|t| t.input(0.03));
    let curve = FlatForwardCurve::new(Date(0), input);
    let len = || TapeScope::with_active(|t| t.len());
    for (payments, fixed) in [([2., 2.], input), ([2., 3.], input), ([2., 3.], -input)] {
        let prefix = len();
        let result = price_fixed_swaption(&curve, 1., &payments, &[], fixed, true, |a, b| {
            assert!(a < b);
            input * (a - b)
        });
        assert_eq!(result.unwrap_err(), HwBondOptionError::InvalidTerms);
        assert_eq!(len(), prefix);
    }
    let out = input * input;
    assert_eq!(
        guard.stop().unwrap().gradient_from(out).gradient(input),
        0.06
    );
}

#[test]
fn swaption_rejects_invalid_schedules_and_volatility_before_pricing() {
    use ql_curves::FlatForwardCurve;
    use ql_time::Date;
    let curve = FlatForwardCurve::new(Date(0), 0.03);
    let price = |sigma, expiry, times: &[f64], accruals: &[f64]| {
        HullWhite1F { a: 0.03, sigma }
            .swaption_jamshidian(&curve, expiry, times, accruals, 0.04, true)
    };
    for (times, accruals) in [
        ([0.5, 0.8], [0.5, 0.3]),
        ([1., 2.], [1., 1.]),
        ([1.5, 1.2], [0.5, 0.3]),
        ([2., 2.], [1., 1.]),
        ([2., 3.], [1., -1.]),
    ] {
        assert!(price(0.02, 1., &times, &accruals).is_err());
    }
    assert!(price(-0.02, 1., &[2., 3.], &[]).is_err());
    assert!(price(0.02, -1., &[2., 3.], &[]).is_err());
    assert!(price(0.02, 1., &[2., 3.], &[1.; 3]).is_err());
    assert_eq!(
        price(0.02, 1., &[2., 3.], &[]),
        price(0.02, 1., &[2., 3.], &[1.; 2])
    );
}

#[test]
fn negative_fixed_swaption_matches_direct_gaussian_integration_and_boundary_vega() {
    use ql_curves::{DiscountCurve, FlatForwardCurve};
    use ql_time::Date;
    type D = Dual2<2>;
    // Direct integration under the expiry bond measure, with the original signed coupons.
    for (a, payer, pv, dk, dsdk) in [
        (
            0.03,
            true,
            0.03470989152336265,
            -2.6614638926396924,
            39.58817010827904,
        ),
        (
            0.03,
            false,
            0.013632849814233825,
            1.4917341740926284,
            39.58817010827904,
        ),
        (
            -0.05,
            true,
            0.039502034710327656,
            -2.5525861011743403,
            33.42416795855738,
        ),
        (
            -0.05,
            false,
            0.01842499300119883,
            1.6006119655579807,
            33.42416795855738,
        ),
    ] {
        let v = HullWhite1F {
            a: D::from_value(a),
            sigma: D::variable(0.015, 0),
        }
        .swaption_jamshidian(
            &FlatForwardCurve::new(Date(0), D::from_value(-0.01)),
            1.,
            &[2., 3., 5.],
            &[1., 1., 2.],
            D::variable(-0.015, 1),
            payer,
        )
        .unwrap();
        close(v.val, pv, 2e-14);
        close(v.d1[1], dk, 2e-12);
        close(v.d2[0][1], dsdk, 2e-10);
    }

    // ATM at 0.75 + 0.125 * 1 = 0.875 * 1. The positive half-normal
    // exposure is 2 * 0.875 - 0.125 in units of the rate volatility.
    let curve = DiscountCurve::new(
        Date(0),
        vec![1., 2., 3.],
        vec![D::from_value(0.75), D::one(), D::one()],
    );
    let right_vega = 1.625 / std::f64::consts::TAU.sqrt();
    for sigma in [0., 1e-22, 1e-14] {
        for payer in [true, false] {
            let lgm = ql_models::IrLgm1fParametrization::from_hull_white_constant(
                D::zero(),
                D::variable(sigma, 0),
            )
            .unwrap();
            let l = ql_models::price_lgm1f_european_swaption(
                &lgm,
                &curve,
                1.,
                1.,
                &[2., 3.],
                &[1., 1.],
                D::from_value(-0.125),
                payer,
            )
            .unwrap();
            let v = HullWhite1F {
                a: D::zero(),
                sigma: D::variable(sigma, 0),
            }
            .swaption_jamshidian(&curve, 1., &[2., 3.], &[], D::from_value(-0.125), payer)
            .unwrap();
            assert!((v.val - right_vega * sigma).abs() <= 1e-13 * sigma);
            close(v.d1[0], right_vega, 1e-13);
            assert!((l.val - right_vega * sigma).abs() <= 1e-13 * sigma);
            close(l.d1[0], right_vega, 1e-13);
        }
    }
}

#[test]
fn signed_gaussian_cashflows_resolve_two_adjacent_exercise_boundaries() {
    use ql_models::hull_white::forward_bond_option::{GaussianTerm, gaussian_exposure_pair};
    // A quadratic in exp(-0.2z) has two roots in [0.12, 0.17]. The
    // negative part is integrated independently at 100 decimal digits.
    let c = Dual2::<1>::from_value;
    let terms = [
        GaussianTerm {
            pv: Dual2::variable(0.9436499474367985, 0),
            vol: c(0.),
        },
        GaussianTerm {
            pv: c(-1.9821055336068534),
            vol: c(0.2),
        },
        GaussianTerm {
            pv: c(1.0832870676749586),
            vol: c(0.4),
        },
    ];
    let (positive, negative) = gaussian_exposure_pair(&terms).unwrap();
    close(negative.val, 3.1042121389461905e-7, 5e-16);
    close(negative.d1[0], -0.01973650565441948, 2e-12);
    close(negative.d2[0][0], 418.21201816746566, 2e-7);
    close((positive - negative).val, 0.04483148150490379, 3e-16);
    close((positive - negative).d1[0], 1., 1e-14);
    close((positive - negative).d2[0][0], 0., 1e-14);
}

#[test]
fn signed_gaussian_exposure_is_invariant_to_a_change_of_numeraire() {
    use ql_models::hull_white::forward_bond_option::{GaussianTerm, gaussian_exposure_pair};
    // A common tilt changes the Gaussian measure, leaving the exchange
    // option with volatility |b-a|. Split the two legs into signed cashflows.
    type D = Dual2<2>;
    let c = D::from_value;
    for (a, gap, f) in [(20., 0.02, 1.01), (20., 1e-12, 1.), (-10., 2., 1e17)] {
        let b = D::variable(a + gap, 1);
        let forward = D::variable(f, 0);
        let terms = [
            GaussianTerm {
                pv: forward * 0.75,
                vol: b,
            },
            GaussianTerm {
                pv: c(-1.),
                vol: c(a),
            },
            GaussianTerm {
                pv: forward * 0.25,
                vol: b,
            },
        ];
        let (call, put) = gaussian_exposure_pair(&terms).unwrap();
        let expected = ql_vol::black76_price(forward, c(1.), b - a, c(1.), c(1.), false);
        close(put.val / expected.val, 1., 1e-9);
        close(put.d1[0] / expected.d1[0], 1., 1e-9);
        close(put.d1[1] / expected.d1[1], 1., 1e-9);
        close(put.d2[0][0] / expected.d2[0][0], 1., 1e-9);
        close(put.d2[0][1] / expected.d2[0][1], 1., 1e-9);
        close(put.d2[1][1] / expected.d2[1][1], 1., 1e-9);
        close((call - put).val, f - 1., 1e-14);
    }
}

#[test]
fn nearly_offsetting_cashflows_retain_the_boundary_density() {
    use ql_models::hull_white::forward_bond_option::{GaussianTerm, gaussian_exposure_pair};
    // A degree-six polynomial in exp(-z/32). Integrate each region and
    // differentiate the first cashflow at 75 decimal digits.
    let amounts = [
        1.088745107541315,
        -6.456483788326676,
        15.955966396340408,
        -21.034190880453192,
        15.600426150079938,
        -6.172196479293672,
        1.017733529476957,
    ];
    let terms: [_; 7] = std::array::from_fn(|i| GaussianTerm {
        pv: if i == 0 {
            Dual2::<1>::variable(amounts[i], 0)
        } else {
            Dual2::from_value(amounts[i])
        },
        vol: Dual2::from_value(i as f64 / 32.),
    });
    let (call, put) = gaussian_exposure_pair(&terms).unwrap();
    close(call.val, 3.825874073517375e-8, 1e-14);
    close(put.val, 2.8936627579840645e-9, 1e-14);
    close(call.d1[0], 0.909934581005199, 1e-10);
    close(put.d1[0], -0.09006541899480101, 1e-10);
    close(call.d2[0][0] / 904974881.0062207, 1., 1e-9);
}

#[test]
fn signed_fixed_swaption_preserves_small_final_coupons_and_curve_carry() {
    use ql_curves::FlatForwardCurve;
    use ql_time::Date;
    type D = Dual2<2>;
    let c = D::from_value;
    let phi = (-0.32_f64).exp() / std::f64::consts::TAU.sqrt();
    for sd in [1e-18, 1e-100, 1e-200] {
        let hw = HullWhite1F {
            a: c(0.),
            sigma: D::variable(sd, 0),
        };
        for times in [&[2.][..], &[1.25, 1.5, 2.][..]] {
            let mut last = 1.;
            let fractions: Vec<_> = times
                .iter()
                .map(|&x| {
                    let a = x - last;
                    last = x;
                    a
                })
                .collect();
            for side in [-1., 1.] {
                for rate in [0., sd * 0.2] {
                    let k = D::variable(rate + sd * 0.8 * side, 1);
                    let curve = FlatForwardCurve::new(Date(0), c(rate));
                    let value = hw
                        .swaption_jamshidian(&curve, 1., times, &fractions, k, side > 0.)
                        .unwrap();
                    // In units of sd the payer/receiver becomes a call
                    // 0.8 normal standard deviations out of the money.
                    for (actual, expected) in [
                        (value.val / sd, 0.12020723389476538),
                        (value.d1[0], phi),
                        (value.d1[1], -side * 0.2118553985833967),
                        (value.d2[1][1] * sd, phi),
                        (value.d2[0][1] * sd, -side * 0.8 * phi),
                    ] {
                        assert!(
                            (actual - expected).abs() < 2e-12,
                            "{sd:e} {rate:e} {times:?} {k:?} {actual} vs {expected}"
                        );
                    }
                }
            }
        }
    }
}
