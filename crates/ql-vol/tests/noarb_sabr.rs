use ql_ad::{Dual2, Real, TapeScope, TapeVar};
use ql_vol::{NoArbSabrConfig, NoArbSabrParams, NoArbSabrSmile};

fn config() -> NoArbSabrConfig {
    NoArbSabrConfig {
        left_intervals: 20,
        right_intervals: 34,
        time_steps: 8,
    }
}

fn params<T: Real>(alpha: T, beta: f64) -> NoArbSabrParams<T> {
    let c = T::from_f64;
    NoArbSabrParams {
        forward: c(1.),
        expiry: c(1.),
        alpha,
        beta: c(beta),
        nu: c(0.35),
        rho: c(-0.5),
    }
}

#[test]
fn digital_distinguishes_negative_strikes_from_the_zero_atom() {
    let smile = NoArbSabrSmile::new(2., 0.02, 0.15, 0.5, 0., 0.).unwrap();
    assert!(smile.absorption_probability() > 0.3);
    assert_eq!(smile.digital_call_undiscounted(-1e-6), 1.);
    assert_eq!(smile.digital_option_price(-1e-6, false, 0.95), 0.);
    assert!(
        (smile.digital_call_undiscounted(0.) + smile.absorption_probability() - 1.).abs() < 1e-12
    );
}

#[test]
fn stretched_sabr_mesh_contributes_to_first_and_second_order_volatility_risk() {
    for beta in [0.5, 1. - f64::EPSILON] {
        let a = 0.2;
        let price = |x| {
            NoArbSabrSmile::with_config(params(x, beta), config())
                .unwrap()
                .call_price_undiscounted(1.05)
        };
        let ad = NoArbSabrSmile::with_config(params(Dual2::<1>::variable(a, 0), beta), config())
            .unwrap()
            .call_price_undiscounted(Dual2::from_f64(1.05));
        let h = 2e-5;
        let (up, mid, dn) = (price(a + h), price(a), price(a - h));
        let d1 = (up - dn) / (2. * h);
        let d2 = (up - 2. * mid + dn) / (h * h);
        assert!((ad.d1[0] - d1).abs() < 2e-7, "{ad:?}, fd={d1}");
        assert!((ad.d2[0][0] - d2).abs() < 3e-5, "{ad:?}, fd={d2}");
    }
}

#[test]
fn sabr_near_lognormal_cev_exponent_has_a_continuous_limit() {
    let price = |beta| {
        NoArbSabrSmile::with_config(params(0.2, beta), config())
            .unwrap()
            .call_price_undiscounted(1.05)
    };
    assert!((price(1. - f64::EPSILON) - price(1. - 1e-8)).abs() < 1e-9);
}

#[test]
fn failed_density_construction_preserves_the_outer_tape() {
    let _guard = TapeScope::guard();
    let a = TapeScope::with_active(|t| t.input(1e308));
    let mark = TapeScope::with_active(|t| t.len());
    assert!(NoArbSabrSmile::with_config(params(a, 0.5), config()).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), mark);
    assert_eq!(
        TapeScope::gradient_from(a * TapeVar::from_f64(0.5)).gradient(a),
        0.5
    );
}

#[test]
fn tiny_zero_atom_is_the_entire_zero_strike_digital_put() {
    let smile = NoArbSabrSmile::new(1., 0.5, 0.15, 0.5, 0., 0.).unwrap();
    let atom = smile.absorption_probability();
    assert!(atom > 0. && atom < 1e-12);
    assert_eq!(smile.digital_option_price(0., false, 1.), atom);
}

#[test]
fn sabr_oversized_grids_fail_before_allocation_or_time_stepping() {
    for cfg in [
        NoArbSabrConfig {
            left_intervals: usize::MAX,
            ..config()
        },
        NoArbSabrConfig {
            right_intervals: usize::MAX,
            ..config()
        },
        NoArbSabrConfig {
            time_steps: usize::MAX,
            ..config()
        },
    ] {
        assert!(NoArbSabrSmile::with_config(params(0.2, 0.5), cfg).is_err());
    }
}

#[test]
fn narrow_cev_distribution_approaches_the_small_time_gaussian_price() {
    // At F=1 the instantaneous normal volatility equals alpha for any beta.
    for a in [1e-3, 1e-6, 1e-10] {
        let smile = NoArbSabrSmile::new(1., 1., a, 0.5, 0., 0.).unwrap();
        let leading = a / std::f64::consts::TAU.sqrt();
        for p in [
            smile.call_price_undiscounted(1.),
            smile.put_price_undiscounted(1.),
        ] {
            assert!(
                (p / leading - 1.).abs() < 0.003,
                "alpha={a}, price={p}, leading={leading}"
            );
        }
    }
}

#[test]
fn sabr_grids_scale_in_forward_units_even_when_squared_prices_overflow() {
    use ql_vol::{KlsSabrParams, KlsSabrPdeDensity};
    let prices = |f: f64| {
        let alpha = 0.25 * f.sqrt();
        let nas = NoArbSabrSmile::new(1., f, alpha, 0.5, 0.5, -0.5).unwrap();
        let kls = KlsSabrPdeDensity::new(KlsSabrParams {
            forward: f,
            expiry: 1.,
            alpha,
            beta: 0.5,
            rho: -0.5,
            nu: 0.5,
            shift: 0.,
        })
        .unwrap();
        [
            nas.call_price_undiscounted(f) / f,
            kls.call_price(f, 1.) / f,
        ]
    };
    let expected = prices(1.);
    for f in [1e-180, 1e180] {
        for (price, reference) in prices(f).into_iter().zip(expected) {
            assert!((price - reference).abs() < 2e-14);
        }
    }
}

#[test]
fn lower_atom_vanilla_risk_uses_the_right_strike_limit() {
    type J = Dual2<1>;
    let c = J::from_value;
    let nas = NoArbSabrSmile::with_config(
        NoArbSabrParams {
            forward: c(0.02),
            expiry: c(2.),
            alpha: c(0.15),
            beta: c(0.5),
            nu: c(0.),
            rho: c(0.),
        },
        config(),
    )
    .unwrap();
    let atom = nas.absorption_probability().val;
    let k = J::variable(0., 0);
    let call = nas.call_price_undiscounted(k);
    let put = nas.put_price_undiscounted(k);
    assert!(atom > 0.3);
    assert!((call.d1[0] + nas.digital_call_undiscounted(k).val).abs() < 1e-13);
    assert!((put.d1[0] - atom).abs() < 1e-13);
    assert!((call.d1[0] - put.d1[0] + 1.).abs() < 1e-13);
    let h = 1e-8;
    let right = (nas.call_price_undiscounted(c(h)).val - call.val) / h;
    let left = (call.val - nas.call_price_undiscounted(c(-h)).val) / h;
    assert!((right - call.d1[0]).abs() < 1e-8);
    assert!((left + 1.).abs() < 1e-8);
}
