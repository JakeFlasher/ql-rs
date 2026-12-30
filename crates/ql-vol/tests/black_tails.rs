use ql_ad::{Dual2, Jet1, Real, TapeScope};
use ql_vol::{
    black_scholes_delta, black_scholes_price, black76_digital_with_difference, black76_greeks,
    black76_price, black76_with_difference, implied_black_vol, implied_black_with_difference,
};

fn near(got: f64, expected: f64) {
    if expected == 0. {
        assert_eq!(got, 0.);
    } else {
        assert!(
            (got / expected - 1.).abs() < 5e-12,
            "{got:e} vs {expected:e}"
        );
    }
}

#[test]
fn nested_black_volatility_risk_retains_the_quoted_gap() {
    let c = Jet1::<Dual2<1>>::from_f64;
    for (f, gap, v) in [
        (1.1_f64, 0.1_f64, 0.325_f64),
        (1., 0., 0.001),
        (0.25, -0.75, 0.14),
        (1., 0., 0.),
    ] {
        let call = gap <= 0.;
        let sigma = Jet1::variable(Dual2::variable(v, 0));
        let price = black76_with_difference(c(f), c(1.), c(gap), sigma, c(1.), call);
        // Differentiate F φ(d1) twice, using σ d1' = −d2 and σ d2' = −d1.
        let d1 = if gap == 0. {
            v / 2.
        } else {
            gap.ln_1p() / v + v / 2.
        };
        let d2 = d1 - v;
        let factor = if gap == 0. {
            v * v / 16. - 0.25
        } else {
            ((d1 * d2).powi(2) - d1 * d1 - d2 * d2 - d1 * d2) / v.powi(2)
        };
        near(price.dv.d2[0][0], f * d1.norm_pdf() * factor);
        let iv = implied_black_with_difference(c(f), c(1.), c(gap), c(1.), price, call).unwrap();
        near(iv.dv.val, 1.);
        assert!(iv.dv.d2[0][0].abs() < 5e-8, "{iv:?}");
    }
}

#[test]
fn nested_black_homogeneity_includes_motion_of_both_cash_legs() {
    let c = Jet1::<Dual2<1>>::from_f64;
    let z = Jet1::variable(Dual2::variable(0., 0));
    for (f, gap, v) in [(1.1, 0.1, 0.325), (1., 0., 0.001), (0.25, -0.75, 0.14)] {
        let price = |k| black76_with_difference(k * f, k, k * gap, z + v, c(1.), gap <= 0.);
        let scaled = price(z + 1.);
        let unit = price(c(1.));
        // P((1+z)F, (1+z)K, σ+z) = (1+z) P(F, K, σ+z).
        near(scaled.dv.d1[0], unit.dv.d1[0] + 2. * unit.dv.val);
        near(scaled.dv.d2[0][0], unit.dv.d2[0][0] + 3. * unit.dv.d1[0]);
    }
}

#[test]
fn nested_tail_greeks_follow_a_unit_shift_of_both_normal_arguments() {
    let c = Jet1::<Dual2<1>>::from_f64;
    let z = Jet1::variable(Dual2::variable(0., 0));
    let v = 0.125;
    let f = ((z - 10.) * v).exp();
    let (_, delta, gamma, vega, theta, _, vanna, volga) =
        black76_greeks(f, c(1.), c(v), c(1.), c(1.), true);
    let digital = black76_digital_with_difference(f, c(1.), f - 1., c(v), c(1.), true);
    // d1 = x + z, d2 = y + z. Differentiate φ(x+z) exp(±σz) at z=0.
    let (x, y) = (-10. + v * 0.5, -10. - v * 0.5);
    let third = |t: f64| t * (3. - t * t);
    near(delta.dv.d2[0][0], (x * x - 1.) * x.norm_pdf());
    near(digital.dv.d2[0][0], (y * y - 1.) * y.norm_pdf());
    near(gamma.dv.d2[0][0], gamma.val() * third(x + v));
    near(vega.dv.d2[0][0], vega.val() * third(y));
    near(theta.dv.d2[0][0], theta.val() * third(y));
    near(
        vanna.dv.d2[0][0],
        -(y * third(x) + 3. * (x * x - 1.)) * x.norm_pdf() / v,
    );
    near(
        volga.dv.d2[0][0],
        (x * y * third(y) + 3. * (x + y) * (y * y - 1.) - 6. * y) * vega.val() / v,
    );
}

#[test]
fn nested_inverse_prices_reproduce_scalar_volatilities_bit_for_bit() {
    let c = Jet1::<Dual2<1>>::from_f64;
    let time = 1. / (0.7 * 0.7);
    for (black, f, v) in [(true, 0.4065696597405991, 6.3), (false, 1.0000078, 7e-7)] {
        let call = f < 1.;
        let (p, scalar) = if black {
            let p = black76_price(f, 1., v, time, 1., call);
            (p, implied_black_vol(f, 1., time, p, call).unwrap())
        } else {
            let p = ql_vol::bachelier_price(f, 1., v, time, 1., call);
            (p, ql_vol::implied_normal_vol(f, 1., time, p, call).unwrap())
        };
        let paid = Jet1::variable(Dual2::variable(p, 0));
        let iv = if black {
            implied_black_vol(c(f), c(1.), c(time), paid, call)
        } else {
            ql_vol::implied_normal_vol(c(f), c(1.), c(time), paid, call)
        };
        assert_eq!(iv.unwrap().val().to_bits(), scalar.to_bits());
    }
}

#[test]
fn nested_black_inverse_matches_the_atm_quantile_through_order_four() {
    // At F = K = T = 1, σ = 2 Φ⁻¹((1 + premium)/2).
    let c = Jet1::<Jet1<Dual2<1>>>::from_f64;
    for sigma in [0., 0.001, 0.5, 2.] {
        let p = black76_price(1., 1., sigma, 1., 1., true);
        let premium = Jet1::variable(Jet1::variable(Dual2::variable(p, 0)));
        let iv = implied_black_vol(c(1.), c(1.), c(1.), premium, true).unwrap();
        let z = sigma * 0.5;
        let u = (2. * z.norm_pdf()).recip();
        near(iv.dv.v.d2[0][0], 2. * (1. + 2. * z * z) * u.powi(3));
        near(iv.dv.dv.d2[0][0], 2. * z * (7. + 6. * z * z) * u.powi(4));
    }
}

#[test]
fn finite_implied_volatility_keeps_scale_and_inverse_risk() {
    // At 100 digits, g = P / vega and h = −d1 d2 g² / σ. In row one,
    // rounding volga to binary64 first would lose three digits.
    #[rustfmt::skip]
    let rows = [
        (1., 1., 1e160, 1e-320, 0.382_922_962_801_725, 1.0876520132371878e160, 2.9574343298046015e159),
        (1e300, 1e300, 1e-300, 1e-100, 3.989_422_804_014_327e-51, 1e-300, 0.),
        (1e-200, 1e200, 45., 1., 9.777_763_234_166_851e-201, 19.339482296659547, 725.8777408658215),
        (1e308, 1.5e308, 0.01012, 1., 8.119_714_675_858_352e-47, 6.292521371343991e-6, -6.280798039134373e-6),
    ];
    for (f, k, v, t, p, g, h) in rows {
        for (f, k, call) in [(f, k, true), (k, f, false)] {
            near(implied_black_vol(f, k, t, p, call).unwrap(), v);
            let c = Dual2::<1>::from_value;
            let premium = Dual2::variable(1., 0) * p;
            let iv = implied_black_vol(c(f), c(k), c(t), premium, call).unwrap();
            near(iv.d1[0], g);
            near(iv.d2[0][0], h);
            let guard = TapeScope::guard_with_hessian();
            let x = TapeScope::with_active(|tape| tape.input(1.));
            let c = ql_ad::TapeVar::from_f64;
            let y = implied_black_vol(c(f), c(k), c(t), x * p, call).unwrap();
            let (_, grad, hess) = guard.stop().unwrap().value_grad_and_hessian(&y, &[x]);
            near(grad[0], g);
            near(hess[0][0], h);
        }
    }
}

#[test]
fn spot_carry_survives_rounding_and_unrepresentable_discount_factors() {
    // Independent 100-digit lognormal integrals, including the case where
    // S exp((r−q)T) rounds to S but the carry is a whole currency unit.
    let c = Dual2::<1>::from_value;
    #[rustfmt::skip]
    let cases = [
        (1e18, 1e-18, 1e-18, 0., true, 1.0833154705876864, 0.8413447460685429, 0.24197072451914334),
        (1., 1e-200, 1e-200, 0., true, 1.0833154705876864e-200, 0.8413447460685429, 2.4197072451914334e199),
        (1., 40., -800., 0., true, 0.4900326648116987, 0.5, 0.009973557010035817),
        (1., 39., 0., -800., false, 0.14960686797939823, -0.0059660824583071, 0.0061248385938116245),
        (1., 40., 0., -800., false, 0.4900326648116987, -0.00996733518830131, 0.009973557010035817),
    ];
    for (s, v, r, q, call, p, d, g) in cases {
        let x = Dual2::variable(s, 0);
        let price = black_scholes_price(x, c(s), c(v), c(1.), c(r), c(q), call);
        let delta = black_scholes_delta(x, c(s), c(v), c(1.), c(r), c(q), call);
        near(price.val, p);
        near(price.d1[0], d);
        near(price.d2[0][0], g);
        near(delta.val, d);
        near(delta.d1[0], g);
    }
    for v in [0., 0.001] {
        let price = |side| black_scholes_price(1e18, 1e18, v, 1., 1e-18, 0., side);
        assert_eq!(price(true) - price(false), 1.);
    }
    assert_eq!(black_scholes_delta(1e18, 1e18, 0., 1., 1e-18, 0., true), 1.);
    for (s, r) in [(1e200, 1e-200), (1e-120, 1e-20)] {
        near(black_scholes_price(s, s, 0., 1., r, 0., true), s * r);
        assert_eq!(black_scholes_delta(s, s, 0., 1., r, 0., true), 1.);
    }
}

#[test]
fn narrow_cash_digital_keeps_only_the_entitled_cash_risk() {
    let c = Dual2::<2>::from_value;
    let x = Dual2::variable(1., 0);
    let cash = x * x;
    for (f, call) in [(103., true), (97., false)] {
        let forward = Dual2::variable(f, 1);
        for side in [true, false] {
            let result = black76_digital_with_difference(
                forward,
                c(100.),
                forward - 100.,
                c(1e-8),
                cash,
                side,
            );
            let expected = if side == call { cash } else { c(0.) };
            assert_eq!(result.val, expected.val);
            assert_eq!(result.d1, expected.d1);
            assert_eq!(result.d2, expected.d2);
        }
    }
}

#[test]
fn cash_digital_keeps_active_shared_displacement_and_the_unrounded_gap() {
    let c = Dual2::<2>::from_value;
    for (shift, sd) in [(1e16, 1e-16), (1e160, 1e-160)] {
        let k = Dual2::variable(1., 0) * shift;
        let gap = Dual2::variable(1., 1);
        for call in [true, false] {
            let p = black76_digital_with_difference(k + gap, k, gap, c(sd), c(1.), call);
            // Limiting CDF ±Φ(y/x) in proportional shift x and rate gap y.
            let sign = if call { 1. } else { -1. };
            let slope = sign * 1_f64.norm_pdf();
            near(
                p.val,
                if call {
                    1_f64.norm_cdf()
                } else {
                    (-1_f64).norm_cdf()
                },
            );
            near(p.d1[0], -slope);
            near(p.d1[1], slope);
            near(p.d2[0][0], slope);
            near(p.d2[1][1], -slope);
            assert!(p.d2[0][1].abs() < 1e-15, "{p:?}");
        }
    }
}

#[test]
fn discounted_tail_delta_keeps_the_density_scale() {
    let c = Dual2::<1>::from_value;
    let s = Dual2::variable((-0.8_f64).exp(), 0);
    let price = black_scholes_price(s, c(1.), c(0.02), c(1.), c(-600.), c(-600.), true);
    let delta = black_scholes_delta(s, c(1.), c(0.02), c(1.), c(-600.), c(-600.), true);
    assert!(price.val > 0. && price.d1[0] > 0.);
    near(delta.val, price.d1[0]);
    near(delta.d1[0], price.d2[0][0]);
}

#[test]
fn narrow_options_resolve_the_value_and_the_zero_of_vanna() {
    // Independent 90-digit integrations at the former small-width cutoffs.
    for (f, s, call, price) in [
        (0.9999000048998433, 0.0001000001, true, 8.331138815930844e-6),
        (
            1.0161083711543168,
            0.002000001,
            false,
            1.652814788493641e-19,
        ),
    ] {
        near(black76_price(f, 1., s, 1., 1., call), price);
        near(black76_greeks(f, 1., s, 1., 1., call).0, price);
    }

    // These binary64 inputs nearly satisfy log(F/K) = s²/2. Rounding
    // the two terms separately erases the entire mixed sensitivity.
    let f = 1.0000000001;
    let s = 1.414213620844016e-5;
    let c = Dual2::<2>::from_value;
    let p = black76_price(
        Dual2::variable(f, 0),
        c(1.),
        Dual2::variable(s, 1),
        c(1.),
        c(1.),
        true,
    );
    let (_, _, _, _, _, _, vanna, volga) = black76_greeks(f, 1., s, 1., 1., true);
    near(vanna, 1.352283787293953e-17);
    near(volga, -1.912418151428882e-22);
    near(p.d2[0][1], vanna);
    near(p.d2[1][1], volga);
}

#[test]
fn atm_curvature_scales_the_seed_before_squaring() {
    let c = Dual2::<1>::from_value;
    for (f, seed) in [(1e70, 1e170), (1e-60, 1e-175)] {
        let x = Dual2 {
            val: f,
            d1: [seed],
            d2: [[0.]],
        };
        let y = black76_price(x, c(f), c(1e-4), c(1.), c(1.), true);
        near(y.d2[0][0], 5e-5_f64.norm_pdf() * (seed / f) * 1e4 * seed);
    }
}

#[test]
fn narrow_tail_uses_the_difference_of_the_gaussian_terms() {
    // At 20 standard deviations both discounted legs are much larger
    // than their difference. Values include 90-digit central differences.
    let variable = |val, seed| Dual2 {
        val,
        d1: [seed],
        d2: [[0.]],
    };
    let args = [
        variable(1.2969300866657718, 0.002887528442118639),
        variable(1., -0.00025986664992305443),
        variable(0.013, 0.0022947977461984627),
        variable(1., -0.7712061834719108),
        variable(1., -0.1729373292875782),
    ];
    let [f, k, v, t, d] = args;
    let price = black76_price(f, k, v, t, d, false);
    near(price.val, 2.028229212641664e-92);
    assert_eq!(
        price.val,
        black76_price(f.val, k.val, v.val, t.val, d.val, false)
    );
    near(price.d1[0], -1.7903633558253929e-90);
    near(price.d2[0][0], 1.5457866805103058e-88);
    near(black76_greeks(f, k, v, t, d, false).0.val, price.val);
}

#[test]
fn narrow_tail_scales_the_discount_before_rounding_the_premium() {
    let c = Dual2::<1>::from_value;
    let f = Dual2::variable(0.999_960_000_799_989_4, 0);
    let (price, delta, gamma, ..) = black76_greeks(f, c(1.), c(1e-6), c(1.), c(1e75), true);
    near(price.val, 9.12816217049483e-283);
    near(price.d1[0], 3.655966710223293e-275);
    near(price.d2[0][0], 1.4633580517128232e-267);
    near(delta.val, price.d1[0]);
    near(gamma.val, price.d2[0][0]);
}

#[test]
fn fixed_atm_inverse_avoids_multiplying_large_levels_and_times() {
    let c = Dual2::<1>::from_value;
    let price = Dual2::variable(0., 0) * 1e300;
    let iv = implied_black_vol(c(1e300), c(1e300), c(1e100), price, false).unwrap();
    near(iv.d1[0], std::f64::consts::TAU.sqrt() * 1e-50);
    assert_eq!(iv.d2[0][0], 0.);
    assert!(implied_black_vol(1e-200, 1e200, 1., 1e-200, true).is_err());
}

#[test]
fn price_and_risk_survive_extreme_cash_and_variance_scales() {
    // Independent high-precision Gaussian CDF and density, evaluated on
    // the binary64 inputs. Limit checks below cover infinite intermediates.
    for (f, k, v, t, df, want) in [
        (
            1e-200,
            1e200,
            45.,
            1.,
            1.,
            [
                9.777763234166851e-201,
                0.9789523589539164,
                1.1235234950599522e197,
                5.055855727769784e-202,
                -1.1375675387482015e-200,
                0.04827490931754772,
                -9.812246799838158e-202,
            ],
        ),
        (
            1e308,
            1.5e308,
            0.01012,
            1.,
            1.,
            [
                8.119714675858352e-47,
                0.,
                0.,
                1.290375383202568e-41,
                -6.529299439004995e-44,
                0.,
                2.0468287082852554e-36,
            ],
        ),
        (
            1e300,
            1e300,
            1e-300,
            1e-100,
            1.,
            [
                3.989422804014327e-51,
                0.5,
                3.9894228040143263e49,
                3.989422804014327e249,
                -1.9947114020071634e49,
                1.9947114020071635e-51,
                -9.973557010035818e-152,
            ],
        ),
        (
            1.,
            1.01,
            0.00027,
            1.,
            1e300,
            [
                0.009597464296888741,
                1311.9151634019545,
                179198074.65414548,
                48383.48015661928,
                -6.531769821143603,
                6604024677.145495,
                243377739938.46216,
            ],
        ),
    ] {
        let (p, delta, gamma, vega, theta, rho, vanna, volga) =
            black76_greeks(f, k, v, t, df, true);
        for (x, y) in [p, delta, gamma, vega, theta, vanna, volga]
            .into_iter()
            .zip(want)
        {
            near(x, y);
        }
        near(rho, -t * want[0]);
        near(black76_price(k, f, v, t, df, false), want[0]);
        let c = Dual2::<3>::from_value;
        let (x, sigma, expiry) = (
            Dual2::variable(f, 0),
            Dual2::variable(v, 1),
            Dual2::variable(t, 2),
        );
        let ad = black76_price(x, c(k), sigma, expiry, c(df), true);
        for (x, y) in [
            ad.val,
            ad.d1[0],
            ad.d2[0][0],
            ad.d1[1],
            -ad.d1[2],
            ad.d2[0][1],
            ad.d2[1][1],
        ]
        .into_iter()
        .zip(want)
        {
            near(x, y);
        }
        let (_, d, _, v, ..) = black76_greeks(x, c(k), sigma, expiry, c(df), true);
        near(d.d1[0], gamma);
        near(d.d1[1], vanna);
        near(v.d1[0], vanna);
        near(v.d1[1], volga);
    }
}

#[test]
fn total_deviation_and_discounted_notional_can_fit_when_their_factors_do_not() {
    near(
        black76_price(100., 100., 1e160, 1e-320, 1., true),
        38.2922962801725,
    );
    let g = black76_greeks(1e-200, 1e-200, 80.01, 1., 1., true);
    near(g.2, 1.497324558448311e-150);
    for spot in [1.72e308, f64::MAX] {
        assert_eq!(
            black_scholes_price(spot, 100., 0.3, 1., 0.1, 0., true),
            spot
        );
        assert_eq!(black_scholes_delta(spot, 100., 0.3, 1., 0.1, 0., true), 1.);
    }
}

#[test]
fn shifted_premiums_retain_the_economic_gap() {
    // At saturation the reported levels agree, but a gap of one makes
    // the true distance to the cap three price units instead of two.
    for (gap, call) in [(1., true), (-1., false)] {
        let iv =
            implied_black_with_difference(1e16, 1e16, gap, 1., 1e16_f64.next_down(), call).unwrap();
        near(iv, 16.346653538017012);
    }
    // The displaced levels coincide in binary64, while the actual spread is one.
    let price = |side| black76_with_difference(1e18, 1e18, 1., 0.001, 1., side);
    assert_eq!(price(true) - price(false), 1.);
    near(price(true), 398942263778838.8);
    // At vanishing log deviation, a one-standard-deviation premium tends
    // to the normal-option premium in undisplaced cash units.
    for (gap, call) in [(1e-50, false), (-1e-50, true)] {
        let p = black76_with_difference(1e300, 1e300, gap, 1e-300, 1e-100, call);
        near(p, 8.33154705876863e-52);
        near(
            implied_black_with_difference(1e300, 1e300, gap, 1e-100, p, call).unwrap(),
            1e-300,
        );
    }
}

#[test]
fn displaced_volatility_uses_the_unrounded_gap_and_rolls_back_bad_premiums() {
    let c = Dual2::<1>::from_value;
    for call in [true, false] {
        let sigma = Dual2::variable(1., 0) * 1e-18;
        let premium = black76_with_difference(c(1e18), c(1e18), c(1.), sigma, c(1.), call);
        let recovered =
            implied_black_with_difference(c(1e18), c(1e18), c(1.), c(1.), premium, call).unwrap();
        near(recovered.val, 1e-18);
        near(recovered.d1[0], 1e-18);
        assert!(recovered.d2[0][0].abs() < 1e-30);
    }

    let guard = TapeScope::guard_with_hessian();
    let price = TapeScope::with_active(|t| t.input(0.9));
    let c = ql_ad::TapeVar::from_f64;
    let mark = TapeScope::with_active(|t| t.len());
    assert!(implied_black_with_difference(c(1e18), c(1e18), c(1.), c(1.), price, true).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), mark);
    guard.stop().unwrap().clear();
}

#[test]
fn greeks_do_not_use_a_rounded_premium_or_rounded_logarithm() {
    let c = Dual2::<1>::from_value;
    let (price, _, _, _, _, rho, ..) = black76_greeks(
        c(1e-200),
        c(1e-200),
        Dual2::variable(1e-100, 0),
        c(1e200),
        c(1e-200),
        true,
    );
    assert_eq!(price.val, 0.);
    near(rho.val, -3.829_249_225_480_263e-201);
    near(rho.d1[0], -3.520653267642995e-101);
    // The nearest binary64 value to exp(2) has a log just above 2.
    let (_, _, _, _, _, _, vanna, volga) = black76_greeks(7.38905609893065, 1., 2., 1., 1., false);
    near(vanna, -3.2828252277448674e-19);
    near(volga, 4.851395954158323e-18);
}

#[test]
fn zero_volatility_limits_scale_before_rounding() {
    let c = Dual2::<1>::from_value;
    let phi = 1. / std::f64::consts::TAU.sqrt();
    for call in [true, false] {
        let (_, _, gamma, vega, ..) = black76_greeks(1., 1., 0., 4., 1e308, call);
        assert!(gamma.is_nan());
        near(vega, (2. * phi) * 1e308);
        let t = Dual2::variable(1e-300, 0);
        let (p, _, _, v, ..) = black76_greeks(c(1.), c(1.), c(0.), t, c(1e-300), call);
        assert_eq!(p.into_parts(), c(0.).into_parts());
        near(v.d1[0], 0.5 * phi * 1e-150);
        near(v.d2[0][0], -0.25 * phi * 1e150);
    }
    let (price, _, _, _, _, rho, ..) = black76_greeks(1e-200, 0., 0., 1e200, 1e-150, true);
    assert_eq!(price, 0.);
    near(rho, -1e-150);
}

#[test]
fn a_subnormal_tail_density_can_give_nonzero_currency_curvature() {
    let c = Dual2::<1>::from_value;
    let f = Dual2 {
        val: 1e-300,
        d1: [1e300],
        d2: [[0.]],
    };
    let k = f.val * 7.105_f64.exp();
    let p = black76_price(f, c(k), c(0.1), c(1.), c(1.), true);
    let d1 = ((f.val / k).ln() + 0.005) / 0.1;
    let log_gamma = -0.5 * (d1 * d1 + std::f64::consts::TAU.ln()) - (f.val * 0.1).ln();
    near(p.d2[0][0], (log_gamma + 2. * f.d1[0].ln()).exp());

    let guard = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|t| t.input(1e-200));
    let y = black76_price(
        x,
        x * 0. + 1e-200,
        x * 0. + 80.01,
        Real::one(),
        Real::one(),
        true,
    );
    let (_, _, h) = guard.stop().unwrap().value_grad_and_hessian(&y, &[x]);
    near(h[0][0], 1.497324558448311e-150);
}

#[test]
fn wide_black_prices_keep_the_small_independent_payment_slope() {
    // At F=K, total deviation 40 separates d1=20 and d2=-20.
    // The disappearing term still contributes to the price gradient.
    type D = Dual2<1>;
    let c = D::from_value;
    let tail = 2.7536241186062337e-89;
    for call in [true, false] {
        let price = |x| {
            let (f, k) = if call { (c(1.), x) } else { (x, c(1.)) };
            black76_price(f, k, c(40.), c(1.), c(1.), call)
        };
        let y = price(D::variable(1., 0));
        near(y.d1[0], -tail);
        near(y.d2[0][0], 1.3802370905399408e-89);

        let guard = TapeScope::guard_with_hessian();
        let k = TapeScope::with_active(|t| t.input(1.));
        let one = ql_ad::TapeVar::from_f64(1.);
        let (f, k0) = if call { (one, k) } else { (k, one) };
        let mark = black76_price(f, k0, one * 40., one, one, call);
        let (_, g, h) = guard.stop().unwrap().value_grad_and_hessian(&mark, &[k]);
        near(g[0], -tail);
        near(h[0][0], 1.3802370905399408e-89);
    }
}

#[test]
fn implied_black_payment_slope_is_the_mills_ratio_at_large_deviation() {
    type D = Dual2<1>;
    let c = D::from_value;
    let premium = black76_price(1., 1., 14., 1., 1., true);
    let vol = implied_black_vol(c(1.), D::variable(1., 0), c(1.), c(premium), true).unwrap();
    // At fixed premium, ∂σ/∂K = Φ(-σ/2)/φ(σ/2).
    assert!((vol.val - 14.).abs() < 0.0001);
    near(vol.d1[0], ql_math::normal_mills_ratio(0.5 * vol.val));
}
