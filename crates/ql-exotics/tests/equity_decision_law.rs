use ql_ad::{Dual2, Real};
use ql_exotics::equity_decision_law::*;
fn van<T: Real>(call: bool, f: T, k: T, d: T, v: T) -> DecisionVanilla<T> {
    DecisionVanilla {
        is_call: call,
        forward: f,
        strike: k,
        discount: d,
        stddev: v,
    }
}
fn near(x: f64, y: f64, t: f64) {
    assert!((x - y).abs() <= t, "{x:.16e} vs {y:.16e} (tol {t:.3e})");
}
fn close(x: f64, y: f64, t: f64) {
    near(x / y, 1., t);
}
#[test]
fn normal_regions_can_include_two_disjoint_extension_rights() {
    let law = EquityDecisionLaw::HolderExtendible {
        initial: van(true, 100., 100., 1., 0.),
        extended: van(true, 120., 130., 1., 0.25),
        fee: 4.,
    };
    let v = law.expectation(0.45).unwrap();
    // Independent quadrature over lapse/extend/first/extend, separated at
    // z=-0.0033936908584, 0.4404206992878, 1.3580237986099.
    near(v.value, 18.81626172341643, 2e-12);
    near(v.first_probability, 0.24258815151700808, 2e-13);
    near(v.second_probability, 0.25876573265420083, 2e-13);
    near(v.lapse_probability, 0.4986461158287911, 2e-13);
}
#[test]
fn bounded_put_and_coincident_strikes_have_structural_regions() {
    let u = van(false, 78., 80., 0.95, 0.18);
    let call = EquityDecisionLaw::Compound {
        is_call: true,
        underlying: u,
        exercise_price: 76.,
    }
    .expectation(0.4)
    .unwrap();
    assert_eq!((call.value, call.lapse_probability), (0., 1.));
    let put = EquityDecisionLaw::Compound {
        is_call: false,
        underlying: u,
        exercise_price: 100.,
    }
    .expectation(0.4)
    .unwrap();
    assert_eq!(put.first_probability, 1.);
    near(
        put.value,
        100. - 0.95 * ql_vol::black76_undiscounted(78., 80., 0.4_f64.hypot(0.18), 1., false),
        1e-12,
    );
    // A strictly positive residual time premium (possibly < machine epsilon) still
    // makes extension optimal on both sides if forward and discount match.
    for call in [true, false] {
        let tr = EquityDecisionLaw::HolderExtendible {
            initial: van(call, 100., 100., 1., 0.),
            extended: van(call, 100., 100., 1., 1e-9),
            fee: 0.,
        };
        let v = tr.expectation(0.21).unwrap();
        assert_eq!(v.second_probability, 1.);
        assert_eq!(v.first_probability, 0.);
    }
    let v = EquityDecisionLaw::WriterExtendible {
        initial: van(false, 100., 100., 0.97, 0.),
        extended: van(false, 100., 110., 0.92, 0.15),
    }
    .expectation(0.)
    .unwrap();
    assert_eq!(v.second_probability, 1.);
    assert!(v.indifference_at_atom);
}
#[test]
fn both_wings_beyond_twelve_standard_deviations_are_not_an_empty_branch() {
    let s = 0.2;
    let k = 100. * (-12_f64 * s - 0.5_f64 * s * s).exp();
    let v = EquityDecisionLaw::WriterExtendible {
        initial: van(false, 100., k, 1., 0.),
        extended: van(false, 95., 0., 0.9, 0.01),
    }
    .expectation(s)
    .unwrap();
    close(v.first_probability, 1.776482112077653e-33, 4e-13);
    close(v.value, 2.5556841546548036e-34, 5e-12);
    // QL fixture C6: a comparison integrating only [-14,14] labels this zero.
    let t = 120. / 365.;
    let rd = (-0.035_f64 * t).exp();
    let df = (-0.035_f64).exp() / rd;
    let s = (0.002_f64.powi(2) * t).sqrt();
    let r = (0.29_f64.powi(2) - s * s).sqrt();
    let far = EquityDecisionLaw::Compound {
        is_call: false,
        underlying: van(false, 100. * (0.02_f64).exp(), 82., df, r),
        exercise_price: 3.,
    }
    .expectation(s)
    .unwrap();
    close(far.first_probability, 1.590637695410655e-70, 2e-11);
    close(far.value * rd, 1.711603870722942e-73, 2e-9);
}
fn marked<T: Real>(p: [T; 8], writer: bool) -> EquityDecisionExpectation<T> {
    let [spot, k1, k2, fee, s, tail, d1, d2] = p;
    let initial = van(true, spot, k1, d1, T::zero());
    let extended = van(true, spot * 1.04, k2, d2, tail);
    if writer {
        EquityDecisionLaw::WriterExtendible { initial, extended }
    } else {
        EquityDecisionLaw::HolderExtendible {
            initial,
            extended,
            fee,
        }
    }
    .expectation(s)
    .unwrap()
}
#[test]
fn moving_bounds_preserve_fee_strike_forward_discount_variance_and_mixed_greeks() {
    let p = [100., 97., 104., 2.5, 0.18, 0.24, 0.95, 0.90];
    for writer in [false, true] {
        let jet = marked(
            std::array::from_fn(|i| Dual2::<8>::variable(p[i], i)),
            writer,
        );
        let get = |x: [f64; 8]| marked(x, writer);
        for (i, h) in [0.005, 0.005, 0.005, 0.001, 1e-5, 1e-5, 1e-5, 1e-5]
            .into_iter()
            .enumerate()
        {
            let mut u = p;
            let mut d = p;
            u[i] += h;
            d[i] -= h;
            let up = get(u);
            let dn = get(d);
            near(jet.value.d1[i], (up.value - dn.value) / (2. * h), 3e-6);
            near(
                jet.second_probability.d1[i],
                (up.second_probability - dn.second_probability) / (2. * h),
                2e-7,
            );
            // Finite difference of the actual first derivative rather than subtraction
            // of almost equal option prices. Includes the writer cash jump at K1.
            let lift = |x: [f64; 8]| {
                std::array::from_fn(|j| {
                    if j == 0 {
                        Dual2::<1>::variable(x[j], 0)
                    } else {
                        Dual2::from_value(x[j])
                    }
                })
            };
            near(
                jet.value.d2[0][i],
                (marked(lift(u), writer).value.d1[0] - marked(lift(d), writer).value.d1[0])
                    / (2. * h),
                2e-6,
            );
        }
    }
}
#[test]
fn tiny_positive_first_time_is_not_a_deterministic_writer_election() {
    let s = 1e-15;
    let tr = EquityDecisionLaw::WriterExtendible {
        initial: van(true, 100., 100., 1., 0.),
        extended: van(true, 100., 1e4, 1., 0.),
    };
    let v = tr.expectation(s).unwrap();
    close(v.value, 100. * s / std::f64::consts::TAU.sqrt(), 8e-14);
    near(v.first_probability, 0.5, 1e-15);
    assert_eq!(tr.expectation(0.).unwrap().value, 0.);
    let v = EquityDecisionLaw::Chooser {
        call: van(true, 105., 110., 0.95, 0.),
        put: van(false, 101., 95., 0.98, 0.),
    }
    .expectation(0.3)
    .unwrap();
    assert_eq!(v.lapse_probability, 0.);
    assert!(v.indifference_at_atom);
    near(v.first_probability + v.second_probability, 1., 1e-15);
    let tied_ad = EquityDecisionLaw::Chooser {
        call: van(
            true,
            Dual2::<1>::from_value(100.),
            Dual2::from_value(100.),
            Dual2::one(),
            Dual2::from_value(0.2),
        ),
        put: van(
            false,
            Dual2::from_value(100.),
            Dual2::from_value(100.),
            Dual2::one(),
            Dual2::from_value(0.2),
        ),
    }
    .expectation(Dual2::variable(0., 0));
    assert_eq!(tied_ad.unwrap_err(), EquityDecisionError::Boundary);
    let atm_kink_ad = EquityDecisionLaw::Compound {
        is_call: false,
        underlying: van(
            true,
            Dual2::<1>::variable(100., 0),
            Dual2::from_value(100.),
            Dual2::one(),
            Dual2::zero(),
        ),
        exercise_price: Dual2::from_value(5.),
    }
    .expectation(Dual2::zero());
    assert_eq!(atm_kink_ad.unwrap_err(), EquityDecisionError::Boundary);
}
