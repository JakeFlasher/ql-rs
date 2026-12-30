use ql_ad::{Dual2, Jet1, Real, TapeScope, TapeVar};
use ql_vol::{
    TwoAssetError, TwoAssetIntegration, TwoAssetLaw, TwoAssetModel, lognormal_spread_price,
};

fn law<T: Real>(weights: [f64; 2], vols: [T; 2], rho: T) -> TwoAssetLaw<T> {
    TwoAssetLaw {
        means: [T::one(); 2],
        weights: weights.map(T::from_f64),
        annual_vols: vols,
        expiry: 1.,
        correlation: rho,
        spread: T::zero(),
        model: TwoAssetModel::ShiftedLognormal {
            shifts: [T::zero(); 2],
        },
    }
}

fn near(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol * b.abs().max(1e-8), "{a:e} vs {b:e}");
}

#[test]
fn lognormal_spread_correlation_limit_is_explicit_and_needs_simple_crossings() {
    type D = Dual2<1>;
    let c = D::from_value;
    let rho = D::variable(1., 0);
    for (f, g, v, w, k, slope, curvature) in [
        // Two separate crossings, equal loadings, and a narrow spread.
        (
            90.,
            80.,
            0.15,
            0.30,
            8.,
            -11.432_077_966_935_259,
            -28.288_808_535_966_104,
        ),
        (
            100.,
            90.,
            0.20,
            0.20,
            10.,
            -71.451_458_545_862_12,
            -5_464.607_549_587_535,
        ),
        (
            100.,
            100.,
            1.5e-7,
            1e-7,
            1e-6,
            -1.173_128_053_771_295e-5,
            -6.757_217_265_939_358e-5,
        ),
    ] {
        let vols = [c(v), c(w)];
        assert_eq!(
            law([f, -g], vols, rho).price(c(k), true, false, Default::default()),
            Err(TwoAssetError::UndefinedRisk)
        );
        for side in [true, false] {
            let p = lognormal_spread_price([c(f), c(g)], vols, rho, c(k), side).unwrap();
            near(p.d1[0], slope, 1e-11);
            near(p.d2[0][0], curvature, 1e-10);
        }
    }

    let guard = TapeScope::guard_with_capacity(128);
    let rho = TapeScope::with_active(|t| t.input(1.));
    let c = TapeVar::from_f64;
    let before = TapeScope::with_active(|t| t.len());
    for v in [0.2, 1e-7] {
        assert_eq!(
            lognormal_spread_price([c(100.); 2], [c(v); 2], rho, c(0.), true),
            Err(TwoAssetError::UndefinedRisk)
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);
    }
    let _ = guard.stop();
}

#[test]
fn lognormal_limit_contracts_volatility_and_tail_density_before_rounding() {
    type D = Dual2<1>;
    type J = Jet1<Jet1<D>>;
    let c = D::from_value;
    for scale in [1e-100, 1e-200, 1e-280] {
        let rho = D::variable(1., 0);
        let value = lognormal_spread_price(
            [c(100.); 2],
            [c(scale * 1.5), c(scale)],
            rho,
            c(10. * scale),
            true,
        )
        .unwrap();
        let higher = lognormal_spread_price(
            [J::from_f64(100.); 2],
            [J::from_f64(scale * 1.5), J::from_f64(scale)],
            Jet1::variable(Jet1::variable(rho)),
            J::from_f64(10. * scale),
            true,
        )
        .unwrap();
        // The small-loading limit is a normal call with width
        // 100 sqrt(3.25 - 3 rho) after removing the common scale.
        near(value.d1[0] / scale, -117.312_808_192_636_76, 1e-12);
        near(value.d2[0][0] / scale, -675.721_775_189_587_8, 1e-12);
        near(higher.dv.v.d2[0][0] / scale, -11_662.957_839_772_285, 1e-12);
        near(higher.dv.dv.d2[0][0] / scale, -335_088.806_584_256_1, 1e-12);
    }

    // At equal loadings and perfect correlation the common-shock crossing
    // is z = 39. The correlation slope is -2 sigma K phi(z).
    let fixed = Jet1::<D>::from_f64;
    let r = lognormal_spread_price(
        [fixed(2e150), fixed(1e150)],
        [fixed(0.2); 2],
        Jet1::variable(c(1.)),
        Jet1::constant(D::variable(1., 0) * 2.392_274_820_537_378e153),
        true,
    )
    .unwrap();
    let slope = -1.999_068_329_886_163_4e-178;
    near(r.dv.val / slope, 1., 2e-10);
    near(r.dv.d1[0] / slope, -194., 2e-10);
    near(r.dv.d2[0][0] / slope, 37_805., 2e-10);
}

#[test]
fn nested_normal_tail_asset_and_cash_digitals_replicate_the_option() {
    let c = Jet1::<Dual2<1>>::from_f64;
    let mut l = law([1., 0.], [c(1.), c(0.)], c(0.));
    l.model = TwoAssetModel::Normal;
    l.means[0] = Jet1::variable(Dual2::variable(-11., 0));
    let value = l.price(c(-1.), true, false, Default::default()).unwrap();
    let replicated = value.asset_digital + value.probability;
    let exact = 10. * (-10_f64).norm_pdf();
    for price in [value.option_rate, replicated] {
        assert!((price.dv.d2[0][0] / exact - 1.).abs() < 5e-12, "{price:?}");
    }
}

#[test]
fn normal_portfolio_weights_and_time_scaling_preserve_the_cash_width() {
    for (weight, vol, expiry) in [(1e200, 1e-200, 1e-300), (1e-200, 1e200, 1e300)] {
        let mut l = law([weight, -weight], [vol; 2], 0.);
        l.model = TwoAssetModel::Normal;
        l.expiry = expiry;
        let v = l.price(0., true, false, Default::default()).unwrap();
        near(
            v.option_rate / expiry.sqrt(),
            std::f64::consts::PI.sqrt().recip(),
            1e-14,
        );
        assert_eq!(v.asset_digital, v.option_rate);
        assert_eq!(v.probability, 0.5);
    }
    let mut l = law([1e308, -1e308], [1e-308; 2], 0.);
    l.model = TwoAssetModel::Normal;
    l.means = [2.; 2];
    l.spread = 1e-200;
    let v = l.price(0., false, false, Default::default()).unwrap();
    assert_eq!(v.mean, l.spread);
    near(v.option_rate, std::f64::consts::PI.sqrt().recip(), 1e-14);
}

#[test]
fn tail_asset_digital_survives_rounding_of_the_probability() {
    type D = Dual2<1>;
    let c = D::from_value;
    let scale = D::variable(1., 0);
    for sign in [1., -1.] {
        // For zero mean the truncated first moment is ±s φ(K/s).
        let mut l = law([sign, 0.], [scale * 1e200, D::zero()], D::zero());
        l.means = [D::zero(); 2];
        l.model = TwoAssetModel::Normal;
        let v = l
            .price(c(sign * 4e201), sign > 0., false, Default::default())
            .unwrap();
        let cash = sign * 1.463270250838144e-148;
        assert_eq!(v.probability.val, 0.);
        near(v.asset_digital.val / cash, 1., 3e-13);
        near(v.asset_digital.d1[0] / cash, 1601., 3e-13);
        near(v.asset_digital.d2[0][0] / cash, 1600. * 1599., 3e-13);
        let v = l
            .price(c(sign * 4e201), sign < 0., false, Default::default())
            .unwrap();
        near(v.asset_digital.val / cash, -1., 3e-13);
        near(v.asset_digital.d1[0] / cash, -1601., 3e-13);

        let mut l = law([sign, 0.], [0.2, 0.], 0.);
        l.means[0] = 1e200;
        let v = l
            .price(
                sign * 1e200 * 8_f64.exp(),
                sign > 0.,
                false,
                Default::default(),
            )
            .unwrap();
        // F Φ(−39.9) in the asset measure, where Φ(−40.1) rounds to zero.
        assert_eq!(v.probability, 0.);
        near(
            v.asset_digital / (sign * 1.9910663538366247e-148),
            1.,
            1e-12,
        );
    }
}

#[test]
fn single_lognormal_annualized_volatility_scales_digital_risk() {
    type D = Dual2<1>;
    let c = D::from_value;
    for sign in [1., -1.] {
        let mut l = law([sign, 0.], [D::variable(10., 0), D::zero()], D::zero());
        l.expiry = 4.;
        l.means[0] = c(1e200);
        // For an at-the-money put the two probabilities are Φ(±σ√T/2).
        let price = |l: &TwoAssetLaw<D>| {
            l.price(c(sign * 1e200), sign < 0., false, Default::default())
                .unwrap()
        };
        let v = price(&l);
        let p = 10_f64.norm_pdf();
        near(
            v.asset_digital.val / (sign * 1e200 * (-10_f64).norm_cdf()),
            1.,
            1e-13,
        );
        near(v.asset_digital.d1[0] / (sign * 1e200 * p), -1., 1e-13);
        near(v.asset_digital.d2[0][0] / (sign * 1e200 * p), 10., 1e-13);
        near(v.probability.d1[0] / p, 1., 1e-13);
        near(v.probability.d2[0][0] / p, -10., 1e-13);

        l.annual_vols[0] = D::variable(1e-200, 0);
        l.expiry = 1e-300;
        let v = price(&l);
        let phi = 0_f64.norm_pdf();
        near(v.option_rate.val / 1e-150, phi, 1e-14);
        near(v.option_rate.d1[0] / 1e50, phi, 1e-14);
        assert_eq!(v.probability.val, 0.5);
        near(v.probability.d1[0] / 1e-150, phi * 0.5, 1e-14);
        near(v.asset_digital.d1[0] / (sign * 1e50), -phi * 0.5, 1e-14);
    }
}

#[test]
fn distant_tilted_normals_keep_their_own_cash_and_moving_boundary() {
    type D = Dual2<1>;
    let c = D::from_value;
    for r in [-1., 0., 0.5, 1.] {
        // At these widths the 145-digit univariate truncated moments
        // suffice. Even under perfect correlation the other leg shifts
        // the nearer log crossing by less than 10^(-80).
        let mut l = law([1.; 2], [c(90.), c(85.5)], c(r));
        l.means = [c(1e200); 2];
        let strike = D::variable(2., 0) * 1e200;
        let call = l.price(strike, true, false, Default::default()).unwrap();
        let put = l.price(strike, false, false, Default::default()).unwrap();
        let gamma = 2.3293253028025073e-200;
        assert_eq!(call.probability.val, 0.);
        near(put.asset_digital.val / 1.8627951384744102e-199, 1., 1e-11);
        near(put.asset_digital.d1[0] / gamma, 2., 1e-11);
        near(call.option_rate.d1[0] / 9.310447665967628e-200, -1., 1e-11);
        near(call.option_rate.d2[0][0] / gamma, 1., 1e-11);
        near(put.option_rate.d2[0][0] / gamma, 1., 1e-11);
    }

    // The high-volatility leg tends to zero in probability. Its unit
    // mean survives in the call while the other leg sets the density.
    for vols in [[40., 0.2], [0.2, 40.]] {
        let l = law([1.; 2], vols.map(c), c(0.5));
        let v = l
            .price(D::variable(1., 0), true, false, Default::default())
            .unwrap();
        near(v.option_rate.val, 2. * 0.1_f64.norm_cdf(), 1e-11);
        near(v.probability.val, (-0.1_f64).norm_cdf(), 1e-11);
        near(v.option_rate.d2[0][0], 0.1_f64.norm_pdf() / 0.2, 1e-10);
        near(v.probability.d1[0], -v.option_rate.d2[0][0], 1e-10);
    }
}

#[test]
fn normal_spread_keeps_both_volatility_loadings_near_cancellation() {
    type D = Dual2<1>;
    let rho = 1.0_f64.next_down();
    let phi = 0_f64.norm_pdf();
    for sign in [1., -1.] {
        let mut l = law(
            [100., -sign * 100.],
            [D::variable(0.2, 0), D::from_value(0.2)],
            D::from_value(rho * sign),
        );
        l.means = [D::zero(); 2];
        l.model = TwoAssetModel::Normal;
        let v = l.price(D::zero(), true, false, Default::default()).unwrap();
        let d = (2. * (1. - rho)).sqrt();
        near(v.option_rate.val, 20. * d * phi, 1e-14);
        near(v.option_rate.d1[0], 50. * d * phi, 1e-12);
        near(
            v.option_rate.d2[0][0],
            500. * (1. + rho) * phi / (2. * d),
            1e-12,
        );
    }
}

#[test]
fn nearly_identical_exchange_and_nonzero_strike_retain_the_density() {
    type D = Dual2<1>;
    let c = D::from_value;
    let r = 1.0_f64.next_down();
    let l = law([100., -100.], [c(0.2); 2], c(r));
    // Independent 55-digit quadrature. Condition on the geometric mean G,
    // leaving a spread 2G sinh(dZ/2) with independent standard normal Z.
    for (k, value, prob, density, slope) in [
        (0., 1.1889406454605839e-7, 0.5, 1393258.6136110255, 0.),
        (
            5. * (2. * (1. - r)).sqrt(),
            8.548384911256539e-8,
            0.3974973327037832,
            1341249.9897070914,
            -1365220465416.201,
        ),
    ] {
        for call in [true, false] {
            let v = l
                .price(D::variable(k, 0), call, false, Default::default())
                .unwrap();
            let sign = if call { 1. } else { -1. };
            near(
                v.option_rate.val,
                if call { value } else { value + k },
                1e-10,
            );
            near(
                v.probability.val,
                if call { prob } else { 1. - prob },
                1e-10,
            );
            near(v.asset_digital.val, sign * (value + k * prob), 1e-10);
            near(v.option_rate.d1[0], -sign * v.probability.val, 1e-10);
            near(v.option_rate.d2[0][0], density, 1e-9);
            near(v.probability.d1[0], -sign * density, 1e-9);
            near(v.probability.d2[0][0], -sign * slope, 1e-8);
            near(v.asset_digital.d1[0], -sign * k * density, 1e-8);
        }
    }
}

#[test]
fn nested_spread_digitals_follow_the_same_exercise_boundary_as_the_price() {
    type D = Jet1<Jet1<Dual2<1>>>;
    // At rho=1 and sigma_1=2 sigma_2 the exercise boundary is a
    // quadratic in exp(sigma_2 Z), including the limit at zero strike.
    for (sigma, strike) in [(0.25, 0.), (0.25, 0.1), (0.00025, 0.0001)] {
        let u = D::from_f64(sigma);
        let k = D::variable(Jet1::variable(Dual2::variable(strike, 0)));
        let l = law([1., -1.], [u * 2., u], D::one());
        let a = (-u * u * 2.).exp();
        let b = (-u * u * 0.5).exp();
        let z = ((b + (b * b + a * k * 4.).sqrt()) / (a * 2.)).ln() / u;
        let prob = (-z).norm_cdf();
        let asset = (u * 2. - z).norm_cdf() - (u - z).norm_cdf();
        for call in [true, false] {
            let p = l.price(k, call, false, Default::default()).unwrap();
            let (digital, legs) = if call {
                (prob, asset)
            } else {
                (D::one() - prob, -asset)
            };
            let value = (legs - k * digital) * if call { 1. } else { -1. };
            for (actual, expected) in [
                (p.option_rate, value),
                (p.probability, digital),
                (p.asset_digital, legs),
            ] {
                near(actual.dv.v.d2[0][0], expected.dv.v.d2[0][0], 1e-9);
                near(actual.dv.dv.d2[0][0], expected.dv.dv.d2[0][0], 1e-9);
            }
        }
    }
}

#[test]
fn zero_effective_strike_exchange_has_active_strike_risk_and_cash_digital() {
    type D = Dual2<2>;
    let c = D::from_value;
    // Cash is also paid in the asset digital. Independent conditioning on
    // asset two gives C, P, f(0) and f'(0), including asymmetric log drifts.
    for swap in [false, true] {
        let mut l = law([1.1, -0.9], [c(0.35), c(0.25)], c(0.4));
        if swap {
            l.annual_vols.swap(0, 1);
            l.weights.swap(0, 1);
        }
        l.spread = D::variable(2.125, 1);
        let v = l
            .price(
                D::variable(2.125, 0),
                true,
                false,
                TwoAssetIntegration {
                    max_evaluations: 1,
                    ..Default::default()
                },
            )
            .unwrap();
        let (price, p, d, f) = (
            0.2572381422286604,
            0.692616436091275,
            1.1730267381820275,
            1.3510717247998034,
        );
        near(v.option_rate.val, price, 2e-13);
        near(v.asset_digital.val, price + 2.125 * p, 2e-13);
        near(v.probability.val, p, 2e-13);
        near(v.option_rate.d1[0], -p, 2e-13);
        near(v.option_rate.d2[0][0], d, 2e-13);
        near(v.option_rate.d2[0][1], -d, 2e-13);
        near(v.probability.d1[0], -d, 2e-13);
        near(v.probability.d2[0][0], -f, 2e-13);
        near(v.probability.d2[0][1], f, 2e-13);
        near(v.asset_digital.d2[0][0], -d - 2.125 * f, 2e-13);
    }
}

#[test]
fn near_unit_correlation_recovers_equal_basket_smooth_limits() {
    type D = Dual2<2>;
    // Conditioning on the average shock gives a Black forward times
    // exp(-u/2) cosh(sqrt(u)Z), u=s²(1-rho)/2. Its mean is one and
    // variance cosh(u)-1, which supplies the endpoint curvature.
    for s in [0.2_f64, 0.001, 0.0001, 1e-7] {
        let phi = (s * 0.5).norm_pdf();
        let v = law(
            [50., 50.],
            [D::from_value(s); 2],
            D::variable(1.0_f64.next_down(), 1),
        )
        .price(D::variable(100., 0), true, false, Default::default())
        .unwrap();
        near(v.option_rate.d2[0][0], phi / (100. * s), 1e-9);
        near(v.option_rate.d1[1], 100. * phi * s / 4., 1e-9);
        near(
            v.option_rate.d2[1][1],
            100. * phi * s * (7. * s * s - 4.) / 64.,
            1e-9,
        );
        near(v.option_rate.d2[0][1], phi * s / 8., 1e-9);
        near(v.probability.d2[0][0], 1.5 * phi / (10000. * s), 1e-9);
        near(v.probability.d1[1], -phi * s / 8., 1e-9);
        near(
            v.probability.d2[1][1],
            phi * s * (4. - 7. * s * s) / 128.,
            1e-9,
        );
    }
}

#[test]
fn nested_correlation_risk_at_both_smooth_one_factor_limits() {
    type D = Jet1<Jet1<Dual2<1>>>;
    // Independent 55-digit conditioning on the small shock. For a basket
    // the conditional forward contains cosh(t Z). For a spread the exercise
    // point contains asinh(K/(2 exp(t Z - s²/2))). Six Hermite nodes integrate
    // all powers through t^8, with t² = s²(1-|rho|)/2.
    for (s, sign, weights, strike, want) in [
        (
            0.2,
            1.,
            [50., 50.],
            100.,
            [
                0.3469489312620169,
                -0.42808593893056485,
                -0.001337792108833073,
                0.0010408711381415016,
            ],
        ),
        (
            0.001,
            -1.,
            [1., -1.],
            0.0005,
            [
                -3.176607058461737e-5,
                -3.699280570423528e-5,
                -0.021718237994743823,
                -0.03720145673235676,
            ],
        ),
    ] {
        let rho = D::variable(Jet1::variable(Dual2::variable(sign * 1_f64.next_down(), 0)));
        let l = law(weights, [D::from_f64(s); 2], rho);
        let k = D::from_f64(strike);
        let p = l.price(k, true, false, Default::default()).unwrap();
        for (price, expected) in [
            (p.option_rate, [want[0], want[1]]),
            (p.asset_digital - k * p.probability, [want[0], want[1]]),
            (p.probability, [want[2], want[3]]),
        ] {
            near(price.dv.v.d2[0][0], expected[0], 2e-10);
            near(price.dv.dv.d2[0][0], expected[1], 2e-10);
        }
    }
}

#[test]
fn invalid_shifts_are_rejected_even_for_atoms() {
    for shift in [-1., f64::NAN] {
        let mut l = law([1., -1.], [0.; 2], 0.2);
        l.model = TwoAssetModel::ShiftedLognormal { shifts: [shift; 2] };
        assert_eq!(
            l.price(0., true, true, Default::default()),
            Err(TwoAssetError::InvalidInput)
        );
    }
}

#[test]
fn failed_integration_restores_the_caller_tape() {
    let _guard = TapeScope::guard();
    let sigma = TapeScope::with_active(|t| t.input(0.3));
    let c = TapeVar::from_f64;
    let l = law([100., -90.], [sigma, c(0.22)], c(0.4));
    let before = TapeScope::with_active(|t| t.ops.len());
    let cfg = TwoAssetIntegration {
        max_evaluations: 24,
        ..Default::default()
    };
    assert_eq!(
        l.price(c(5.), true, false, cfg),
        Err(TwoAssetError::NoConvergence)
    );
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), before);
}

#[test]
fn nearly_deterministic_leg_does_not_destroy_the_other_density() {
    type D = Dual2<1>;
    let c = D::from_value;
    let phi = 0.1_f64.norm_pdf();
    for rho in [0., 0.4] {
        for s in [[1e-14, 0.2], [0.2, 1e-14]] {
            let v = law([50.; 2], s.map(c), c(rho))
                .price(D::variable(100., 0), true, false, Default::default())
                .unwrap();
            near(v.probability.d1[0], -phi / 10., 1e-10);
            near(v.probability.d2[0][0], 1.5 * phi / (50. * 50. * 0.2), 1e-10);
            near(v.option_rate.d2[0][0], phi / 10., 1e-10);
        }
    }
}

#[test]
fn nearly_certain_basket_digital_retains_complement_risk() {
    type D = Dual2<1>;
    let c = D::from_value;
    let rho = 1. - 1e-12;
    let l = law([50.; 2], [c(0.2); 2], c(rho));
    let k = D::variable(15., 0);
    let call = l.price(k, true, false, Default::default()).unwrap();
    let put = l.price(k, false, false, Default::default()).unwrap();
    assert_eq!(call.probability.val, 1.);
    let d = ((100_f64 / 15.).ln() / 0.2 - 0.1).norm_pdf() / (15. * 0.2);
    near(put.probability.d1[0] / d, 1., 1e-9);
    near(call.probability.d1[0] / d, -1., 1e-9);
    near(
        call.probability.d2[0][0] / put.probability.d2[0][0],
        -1.,
        1e-9,
    );
}

#[test]
fn two_exercise_regions_have_smooth_reverse_risk_near_anticorrelation() {
    let _guard = TapeScope::guard_with_hessian();
    let (k, r) = TapeScope::with_active(|t| (t.input(100.), t.input(-1.0_f64.next_down())));
    let l = law([50.; 2], [TapeVar::from_f64(0.2); 2], r);
    let v = l.price(k, true, false, Default::default()).unwrap();
    // With u=s²(1+rho)/2 the basket is
    // 100 exp(-s²/2 + sqrt(u) W) cosh(sqrt(s²-u) Z) for independent W,Z.
    // Differentiate the two exact truncated moments at u=0.
    let (_, g, h) = TapeScope::with_active(|t| t.value_grad_and_hessian(&v.probability, &[k, r]));
    near(g[0], -0.12178948517126087, 1e-9);
    near(g[1], 5.948760021942677, 1e-9);
    near(h[0][1], -4.526540784979309, 1e-9);
    near(h[1][1], 530.537700108364, 1e-9);
    let (_, g, h) = TapeScope::with_active(|t| t.value_grad_and_hessian(&v.option_rate, &[k, r]));
    near(g[1], 11.701405115234593, 1e-9);
    near(h[0][1], -5.948760021942677, 1e-9);
    near(h[1][1], 458.70029829780944, 1e-9);
}

#[test]
fn anticorrelated_basket_resolves_the_narrow_exercise_window_above_its_floor() {
    type D = Dual2<1>;
    let c = D::from_value;
    // At rho=-1 the basket is M cosh(s Z), M=100 exp(-s²/2).
    // High-precision integration on |Z| < acosh(K/M)/s.
    for (s, k, p, price) in [
        (
            0.002,
            99.99980000020001,
            5.990558857454019e-6,
            4.502562640353772e-20,
        ),
        (
            0.2,
            98.01986733067554,
            5.140555576686683e-8,
            2.7887070882021336e-22,
        ),
        (
            1.,
            60.65306597126335,
            1.4369299884749823e-8,
            9.422327752042382e-23,
        ),
    ] {
        let l = law([50.; 2], [c(s); 2], c(-1.));
        let v = l
            .price(D::variable(k, 0), false, false, Default::default())
            .unwrap();
        near(v.probability.val, p, 1e-9);
        near(v.option_rate.val / price, 1., 1e-9);
        near(v.option_rate.d1[0], p, 1e-9);
        near(v.option_rate.d2[0][0], v.probability.d1[0], 1e-9);
        let b = l
            .price(
                D::variable(k.next_down().next_down(), 0),
                false,
                false,
                Default::default(),
            )
            .unwrap();
        assert_eq!(b.probability.val, 0.);
        assert_eq!(b.option_rate.val, 0.);
    }
}

#[test]
fn rare_basket_put_does_not_depend_on_probability_truncation_at_eight_sigmas() {
    type D = Dual2<1>;
    let c = D::from_value;
    // Integrate over the difference shock Z. Conditional on it,
    // the forward is 100 exp(-s²/4) cosh(s Z/sqrt(2)), width s/sqrt(2).
    let v = law([50.; 2], [c(0.2); 2], c(0.))
        .price(D::variable(10., 0), false, false, Default::default())
        .unwrap();
    near(v.option_rate.val / 3.1540134118614545e-60, 1., 1e-8);
    near(v.probability.val / 3.663138228392758e-59, 1., 1e-8);
    near(v.probability.d1[0] / 4.202175120037285e-58, 1., 1e-8);
    near(v.probability.d2[0][0] / 4.760279959767853e-57, 1., 1e-8);
}

#[test]
fn signed_spread_preserves_the_nearby_crossing_when_the_other_is_remote() {
    type D = Dual2<1>;
    // Rotate into independent average and difference shocks. Differentiate
    // the truncated moments at zero variance of the difference shock.
    for (s, dc, ddc, dp, ddp) in [
        (
            0.2,
            -71.45145854586212,
            -5464.607549587535,
            3.572572927293106,
            2852.6280309849994,
        ),
        (
            0.201,
            -75.07322196743732,
            -6178.27222490245,
            4.527507513926433,
            3719.3695072784035,
        ),
        (
            0.202,
            -79.02747071040209,
            -6997.261061129033,
            5.726337787404304,
            4885.317897157795,
        ),
    ] {
        for swap in [false, true] {
            let mut l = law(
                [100., -90.],
                [0.2, s].map(D::from_value),
                D::variable(1.0_f64.next_down(), 0),
            );
            if swap {
                l.weights.swap(0, 1);
                l.annual_vols.swap(0, 1);
            }
            let v = l
                .price(D::from_value(10.), true, false, Default::default())
                .unwrap();
            near(v.option_rate.d1[0], dc, 1e-9);
            near(v.option_rate.d2[0][0], ddc, 1e-9);
            near(v.probability.d1[0], dp, 1e-9);
            near(v.probability.d2[0][0], ddp, 1e-9);
        }
    }
}

#[test]
fn nearly_equal_loadings() {
    type J = Dual2<1>;
    let c = J::from_value;
    let f = 1e20f64;
    let k = f.next_up() - f;
    // 75-digit Gaussian exercise integrals. The first call has one crossing,
    // the second has two. Strike curvature sums pdf(z) / |dSpread/dz|.
    for (v, w, expected, d1, d2) in [
        (
            1.,
            1f64.next_down(),
            10_394.800_094_511_911,
            -0.237_374_269_550_469_8,
            1.025_032_301_395_186_5e-5,
        ),
        (
            0.2,
            0.2f64.next_up(),
            233.095_905_829_045_76,
            -0.618_558_981_697_371_7,
            5.447_754_238_315_236e-4,
        ),
    ] {
        for call in [true, false] {
            let p = lognormal_spread_price(
                [c(f.next_up()), c(f)],
                [c(v), c(w)],
                c(1.),
                J::variable(k, 0),
                call,
            )
            .unwrap();
            let slope = if call { d1 } else { 1. + d1 };
            assert!((p.val - expected).abs() < 2e-10, "{p:?}");
            assert!((p.d1[0] - slope).abs() < 1e-12, "{p:?}");
            assert!((p.d2[0][0] / d2 - 1.).abs() < 1e-12, "{p:?}");
        }
    }
}

#[test]
fn nearly_equal_loading_cuts_handle_collapsed_slopes_and_wide_scales() {
    type J = Dual2<1>;
    let c = J::from_value;

    // Negative correlation produces conditional loadings [-5e-5, 1e-22] where
    // q == p in f64 (both equal 5e-5 relative to -5e-5) while dq = 1e-22 > 0.
    // Because sigma_2 = 1e-22, the second leg is deterministic -100 to O(1e-20),
    // reducing the spread option to a single-asset Black-76 option (F=100, K=99, sigma=10).
    let l = law([100., -100.], [c(10.), c(1e-22)], c(-5e-6));
    let call = l
        .price(J::variable(-1., 0), true, false, Default::default())
        .unwrap();
    let put = l
        .price(J::variable(-1., 0), false, false, Default::default())
        .unwrap();
    let exact_prob = 2.881_495_352_781_961e-7;
    let exact_gamma = 1.509_301_594_290_06e-9;
    near(call.option_rate.val, 99.999_942_957_084_3, 1e-11);
    near(put.option_rate.val, 98.999_942_957_084_3, 1e-11);
    near(call.probability.val / exact_prob, 1., 1e-10);
    near(put.probability.val, 1. - exact_prob, 1e-11);
    near(call.option_rate.d1[0] / (-exact_prob), 1., 1e-10);
    near(put.option_rate.d1[0], 1. - exact_prob, 1e-11);
    near(call.option_rate.d2[0][0] / exact_gamma, 1., 1e-9);
    near(put.option_rate.d2[0][0] / exact_gamma, 1., 1e-9);
    near(call.option_rate.val - put.option_rate.val, 1., 1e-11);
    near(call.probability.val + put.probability.val, 1., 1e-11);

    let guard = TapeScope::guard_with_capacity(256);
    let (ts0, tk) = TapeScope::with_active(|t| (t.input(10.), t.input(-1.)));
    let tc = TapeVar::from_f64;
    let t_law = law([100., -100.], [ts0, tc(1e-22)], tc(-5e-6));
    let t_call = t_law.price(tk, true, false, Default::default()).unwrap();
    let g1 = TapeScope::gradient_from(t_call.option_rate);
    near(g1.gradient(tk) / (-exact_prob), 1., 1e-10);
    near(g1.gradient(ts0) / 1.479_266_492_563_687e-4, 1., 1e-10);
    let _ = guard.stop();

    // Wide nearly-equal loadings with disparate forward and strike scales
    // exercise the 106-bit scaled parallel residual branch in cuts.
    let s = [30., 30. + 1e-8];
    let f = [1e150, 1e150];
    let k = 1e-200;
    let call = lognormal_spread_price(f, s, 1., k, true).unwrap();
    let put = lognormal_spread_price(f, s, 1., k, false).unwrap();
    assert!(call.is_finite() && put.is_finite());
    near(call, put + (f[0] - f[1] - k), 1e-12);
    near(call, f[0] * 0_f64.norm_pdf() * (s[1] - s[0]), 1e-10);

    // Crossing where relative_sum < 0 and c > 0 exercises the |x*e^e| > |c|
    // branch of the fast parallel residual normalization. Verified against
    // independent 120-digit 1D Gaussian root integration at z* = 1.0302346471425373.
    let k = J::variable(-1e-5, 0);
    let call =
        lognormal_spread_price([c(100.); 2], [c(0.2), c(0.2 + 1e-7)], c(1.), k, true).unwrap();
    let put =
        lognormal_spread_price([c(100.); 2], [c(0.2), c(0.2 + 1e-7)], c(1.), k, false).unwrap();
    near(call.val, 1.131_189_500_080_352e-5, 1e-11);
    near(put.val, 1.311_895_000_803_522e-6, 1e-11);
    near(call.d1[0], -0.848_550_065_470_266_6, 1e-11);
    near(put.d1[0], 0.151_449_934_529_733_4, 1e-11);
    near(call.d2[0][0], 16_707.765_400_055_257, 1e-10);
    near(put.d2[0][0], 16_707.765_400_055_257, 1e-10);
    near(call.val - put.val, 1e-5, 1e-11);
    near(call.d1[0] - put.d1[0], -1., 1e-11);
    near(call.d2[0][0], put.d2[0][0], 1e-11);

    let guard = TapeScope::guard_with_capacity(256);
    let (tf0, ts0, trho, tk) =
        TapeScope::with_active(|t| (t.input(100.), t.input(0.2), t.input(1.), t.input(-1e-5)));
    let tc = TapeVar::from_f64;
    let t_call =
        lognormal_spread_price([tf0, tc(100.)], [ts0, tc(0.2 + 1e-7)], trho, tk, true).unwrap();
    let g3 = TapeScope::gradient_from(t_call);
    near(t_call.val(), call.val, 1e-14);
    near(g3.gradient(tf0), 0.796_796_935_164_711_1, 1e-11);
    near(g3.gradient(ts0), -28.263_942_286_910_62, 1e-11);
    near(g3.gradient(trho), -9_695_649.845_376_456, 1e-10);
    near(g3.gradient(tk), -0.848_550_065_470_266_6, 1e-11);
    let _ = guard.stop();
}

#[test]
fn wide_parallel_cuts_preserve_dual2_and_tape_sensitivities() {
    use ql_ad::Dual;
    type J = Dual2<1>;
    let c = J::from_value;
    let s = [30., 30. + 1e-8];
    let f = [1e150, 1e150];
    let k = 1e-200;

    // 2-root wide case (r_1 = -11.373558, k_slope = -659; r_2 = 30.000000005, k_slope = +1121):
    // Dual2 wrt relative f[0], s[0], relative k, and transverse rho = 1.0:
    let call_f0 = lognormal_spread_price(
        [c(f[0]) * (c(1.) + J::variable(0., 0)), c(f[1])],
        s.map(c),
        c(1.),
        c(k),
        true,
    )
    .unwrap();
    near(call_f0.val, 3.989_423_134_100_65e141, 1e-11);
    near(call_f0.d1[0], 5.000_000_019_947_114e149, 1e-11);
    near(call_f0.d2[0][0], 3.989_422_473_899e157, 1e-10);

    let call_s0 =
        lognormal_spread_price(f.map(c), [J::variable(s[0], 0), c(s[1])], c(1.), c(k), true)
            .unwrap();
    assert_eq!(call_s0.val, call_f0.val);
    near(call_s0.d1[0], -3.989_422_804_014_327e149, 1e-11);
    near(call_s0.d2[0][0], -9.973_557_835_3e140, 1e-9);

    let call_rho =
        lognormal_spread_price(f.map(c), s.map(c), J::variable(1., 0), c(k), true).unwrap();
    assert_eq!(call_rho.val, call_f0.val);
    near(call_rho.d1[0], -3.590_480_227_732_055e160, 1e-11);
    near(call_rho.d2[0][0], -3.231_431_671_296_261e179, 1e-10);

    // Relative strike Dual2 at k = 1e-200 stays well-conditioned.
    let call_k_rel = lognormal_spread_price(
        f.map(c),
        s.map(c),
        c(1.),
        c(k) * (c(1.) + J::variable(0., 0)),
        true,
    )
    .unwrap();
    assert_eq!(call_k_rel.val, call_f0.val);
    near(call_k_rel.d1[0] / (-k), 1., 1e-12);
    near(call_k_rel.d2[0][0] / 1.082_540_602_505_514e-230, 1., 1e-10);

    // Unscaled unit Dual2::variable(1e-200, 0) has d^2 r_1 / dk^2 = -3.336e398 > f64::MAX
    // and cleanly rejects with UndefinedRisk; unscaled k = 1e-100 stays finite and
    // exercises k_slope = +1121 at r_2 directly.
    assert_eq!(
        lognormal_spread_price(f.map(c), s.map(c), c(1.), J::variable(k, 0), true),
        Err(TwoAssetError::UndefinedRisk)
    );
    let call_k100 =
        lognormal_spread_price(f.map(c), s.map(c), c(1.), J::variable(1e-100, 0), true).unwrap();
    near(call_k100.val, 3.989_423_134_100_65e141, 1e-11);
    near(call_k100.d1[0], -0.999_888_500_676_693_4, 1e-11);
    near(call_k100.d2[0][0], 1.462_956_782_274_672e95, 1e-10);

    // Unscaled strike Dual<1> & TapeVar gradient at k = 1e-200 + zero-leak TapeScope rollback:
    let call_k1 = lognormal_spread_price(
        f.map(Dual::<1>::from_value),
        s.map(Dual::<1>::from_value),
        Dual::from_value(1.),
        Dual::variable(k, 0),
        true,
    )
    .unwrap();
    assert_eq!(call_k1.val, call_f0.val);
    near(call_k1.d[0], -1., 1e-12);

    let guard = TapeScope::guard_with_capacity(256);
    let (tf0, ts0, trho, tk) =
        TapeScope::with_active(|t| (t.input(f[0]), t.input(s[0]), t.input(1.), t.input(k)));
    let tc = TapeVar::from_f64;
    let t_call = lognormal_spread_price([tf0, tc(f[1])], [ts0, tc(s[1])], trho, tk, true).unwrap();
    assert_eq!(t_call.val(), call_f0.val);
    let grad = TapeScope::gradient_from(t_call);
    near(grad.gradient(tf0) * f[0], call_f0.d1[0], 1e-11);
    near(grad.gradient(ts0), call_s0.d1[0], 1e-11);
    near(grad.gradient(trho), call_rho.d1[0], 1e-10);
    near(grad.gradient(tk), -1., 1e-12);

    // Failed wide-scale boundary evaluations preserve the caller's tape without leaking ops.
    let before = TapeScope::with_active(|t| t.len());
    assert_eq!(
        law([f[0], -f[1]], [ts0, tc(s[1])], trho).price(tk, true, false, Default::default()),
        Err(TwoAssetError::UndefinedRisk)
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    assert_eq!(
        lognormal_spread_price([tf0, tc(f[1])], [ts0, tc(s[0])], tc(1.), tc(0.), true),
        Err(TwoAssetError::UndefinedRisk)
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let _ = guard.stop();

    // 1-root wide variant f = [1e150 + 1e147, 1e150] & remote r_2 = 45 >= 36 correlation risk:
    let one_root = lognormal_spread_price(
        [c(1e150 + 1e147), c(1e150)],
        [J::variable(30., 0), c(30. + 1e-8)],
        c(1.),
        c(1e-200),
        true,
    )
    .unwrap();
    near(one_root.val, 1e147, 1e-12);
    near(one_root.d1[0] / 1.637_165_893_966_508e-227, 1., 1e-9);
    near(one_root.d2[0][0] / 9.457_853_862_247_09e-223, 1., 1e-8);

    let remote_rho = lognormal_spread_price(
        f.map(c),
        [c(45.), c(45. + 1e-8)],
        J::variable(1., 0),
        c(k),
        true,
    )
    .unwrap();
    near(remote_rho.d1[0], -8.078_580_511_499_503e160, 1e-11);
    near(remote_rho.d2[0][0], -1.635_912_283_230_196e180, 1e-10);
}

#[test]
fn shared_shocks_net_the_unrounded_displaced_cash_before_pricing() {
    type J = Dual2<3>;
    let c = J::from_value;
    let v = J::variable;
    let m = 0.539_827_837_277_029_f64;
    let density = 0.1_f64.norm_pdf();
    for shift in [0., 1e16, 1e20] {
        let width = v(0.2, 1);
        let mut book = law([1., -1.], [width; 2], c(1.));
        book.means = [v(2., 0), c(1.)];
        book.model = TwoAssetModel::ShiftedLognormal {
            shifts: [c(shift); 2],
        };
        for call in [true, false] {
            // The common displacement cancels. The spread itself is a
            // unit forward with log deviation 0.2 and unit strike.
            let (pay, tilted) = book
                .price_with_tilted_probabilities(c(1.), call, false, Default::default())
                .unwrap();
            let delta = if call { m } else { m - 1. };
            near(pay.option_rate.val, 2. * m - 1., 1e-14);
            near(pay.option_rate.d1[0], delta, 1e-13);
            near(pay.option_rate.d1[1], density, 1e-13);
            near(pay.option_rate.d2[0][0], 5. * density, 1e-13);
            near(pay.asset_digital.val, delta.abs(), 1e-13);
            for t in tilted {
                near(t.val, delta.abs(), 1e-13);
                near(t.d1[0], delta.signum() * 5. * density, 1e-13);
            }
            // Separate volatility seeds each retain their own leg vega.
            book.annual_vols[1] = v(0.2, 2);
            let (_, shifted) = book
                .price_with_tilted_probabilities(c(1.), call, false, Default::default())
                .unwrap();
            let independent = book.price(c(1.), call, false, Default::default()).unwrap();
            near(independent.option_rate.val, pay.option_rate.val, 1e-13);
            near(independent.option_rate.d1[1], (shift + 2.) * density, 1e-12);
            near(
                independent.option_rate.d1[2],
                -(shift + 1.) * density,
                1e-12,
            );
            near(shifted[0].val, delta.abs(), 1e-12);
            book.annual_vols[1] = width;
        }
    }
}

#[test]
fn shared_shocks_preserve_small_weighted_positions_in_any_units() {
    let edge = 1_f64.next_up();
    for f in [100., 1e20] {
        let k = f64::EPSILON * f;
        for sign in [1., -1.] {
            let mut l = law([sign * edge, -sign], [0.2; 2], 1.);
            l.means = [f; 2];
            let (call, m) = l
                .price_with_tilted_probabilities(k * sign, sign > 0., false, Default::default())
                .unwrap();
            near(call.option_rate / k, 0.079_655_674_554_057_96, 1e-13);
            near(
                call.asset_digital / (sign * k),
                0.539_827_837_277_029,
                1e-13,
            );
            near(m[0], 0.539_827_837_277_029, 1e-13);
            near(m[1], m[0], 1e-13);
        }
    }
}

#[test]
fn asset_tilts_integrate_over_the_original_nearly_parallel_roots() {
    type J = Dual2<2>;
    let f = 1e20_f64;
    let k = J::variable(f.next_up() - f, 1);
    // 100-digit Gaussian integrals over {S(z)>K}. For each tilted
    // mass use φ(z−σᵢ). Each moving endpoint contributes
    // −φ(z−σᵢ)/|dS/dz| to the strike slope.
    for (x, y, expected, slope) in [
        (
            1.,
            1_f64.next_down(),
            0.612_264_397_054_252_3,
            -1.270_611_640_895_408_6e-5,
        ),
        (
            0.2,
            0.2_f64.next_up(),
            0.684_156_434_128_704_7,
            -5.171_063_963_592_511e-4,
        ),
        (
            1e-4,
            1e-4_f64.next_up(),
            0.500_115_421_729_552_6,
            -1.408_956_539_568_383_4,
        ),
    ] {
        let mut l = law([1., -1.], [x, y].map(J::from_value), J::from_value(1.));
        l.means = [J::variable(f.next_up(), 0), J::from_value(f)];
        for call in [true, false] {
            let (pay, m) = l
                .price_with_tilted_probabilities(k, call, false, Default::default())
                .unwrap();
            let sign = if call { 1. } else { -1. };
            for mass in m {
                near(mass.val, if call { expected } else { 1. - expected }, 1e-12);
                near(mass.d1[1], sign * slope, 1e-12);
            }
            near(sign * m[0].val, pay.option_rate.d1[0], 1e-12);
            near(sign * m[0].d1[1], pay.option_rate.d2[0][1], 1e-12);
        }
    }
}

#[test]
fn nearly_parallel_volatility_cross_risk_only_comes_from_the_moving_boundary() {
    use ql_ad::{TapeScope, TapeVar};
    let f = 1e20_f64;
    let u = 0.001_f64;
    let v = u.next_up();
    let k = f.next_up() - f;
    // At the single root z, the mixed derivative is
    // φ(z) S_u(z) S_v(z) / |S'(z)| for the signed spread S.
    let z = 0.002_545_641_238_060_878_3;
    let x = f.next_up() * (u * (z - u / 2.)).exp();
    let y = f * (v * (z - v / 2.)).exp();
    let slope = x * (u - v) + k * v;
    let expected = -z.norm_pdf() * x * (z - u) * y * (z - v) / slope.abs();
    let guard = TapeScope::guard_with_hessian();
    let uv = TapeScope::with_active(|g| [g.input(u), g.input(v)]);
    let c = TapeVar::from_f64;
    let price = lognormal_spread_price([c(f.next_up()), c(f)], uv, c(1.), c(k), true).unwrap();
    let (_, _, h) = guard.stop().unwrap().value_grad_and_hessian(&price, &uv);
    near(h[0][1], expected, 1e-12);
}
