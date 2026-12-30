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
fn holder_fee_smaller_than_one_strike_ulp_keeps_the_extension_decision() {
    use ql_ad::TapeScope;
    fn law<T: Real>(fee: T, s: f64, call: bool) -> EquityDecisionExpectation<T> {
        let c = T::from_f64;
        EquityDecisionLaw::HolderExtendible {
            initial: van(call, c(1.), c(1.), c(1.), c(0.)),
            extended: van(call, c(1.), c(1.), c(1.), c(s)),
            fee: fee * s,
        }
        .expectation(c(s))
        .unwrap()
    }
    // In the normal limit extension is optimal for |Z| < a, where
    // phi(a) − a Phi(−a) = 0.2. The fee slope is minus that probability.
    for s in [1e-12, 1e-20, 1e-100] {
        for call in [true, false] {
            let p = law(Dual2::<1>::variable(0.2, 0), s, call);
            near(p.second_probability.val, 0.377_907_797_867_350_2, 2e-11);
            near(p.value.val / s, 0.434_331_895_251_685_5, 2e-11);
            near(p.value.d1[0] / s, -p.second_probability.val, 2e-11);
            near(p.value.d2[0][0] / s, 2.271_757_660_240_504_5, 2e-10);
            let _guard = TapeScope::guard_with_capacity(131072);
            let x = TapeScope::with_active(|t| t.input(0.2));
            near(
                TapeScope::gradient_from(law(x, s, call).value).gradient(x) / s,
                p.value.d1[0] / s,
                2e-11,
            );
        }
    }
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
fn chooser_with_one_recorded_strike_reduces_to_a_straddle_at_expiry() {
    use ql_ad::{TapeScope, TapeVar};
    let guard = TapeScope::guard();
    let [f, k] = TapeScope::with_active(|t| [t.input(100.), t.input(100.)]);
    let c = TapeVar::from_f64;
    let choose = |call, put, s| {
        EquityDecisionLaw::Chooser {
            call: van(true, f, call, c(1.), c(0.)),
            put: van(false, f, put, c(1.), c(0.)),
        }
        .expectation(c(s))
    };
    let complex = |put| {
        ql_exotics::price_complex_chooser(&ql_exotics::ComplexChooserSpec {
            spot: f,
            strike_call: k,
            strike_put: put,
            choosing_time: c(1.),
            call_expiry: c(1.),
            put_expiry: c(1.),
            rate: c(0.),
            div_yield: c(0.),
            vol: c(0.2),
        })
    };
    let before = TapeScope::with_active(|t| t.len());
    assert!(complex(f).val().is_nan());
    assert!(matches!(
        choose(f, k, 0.2),
        Err(EquityDecisionError::Boundary)
    ));
    assert!(matches!(
        choose(k, k, 0.),
        Err(EquityDecisionError::Boundary)
    ));
    assert_eq!(before, TapeScope::with_active(|t| t.len()));
    let atom = choose(f, f, 0.).unwrap();
    assert!(atom.indifference_at_atom);
    assert_eq!((atom.first_probability.val(), atom.value.val()), (1., 0.));
    let values = [choose(k, k, 0.2).unwrap().value, complex(k)];
    let delta = 2. * ql_math::norm_cdf(0.1) - 1.;
    let tape = guard.stop().unwrap();
    for value in values {
        near(value.val(), 200. * delta, 1e-12);
        let adj = tape.gradient_from(value);
        near(adj.gradient(f), delta, 1e-13);
        near(adj.gradient(k), delta, 1e-13);
    }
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

#[test]
fn chooser_uses_relative_time_value_even_when_both_marks_underflow() {
    // At M=100/95 Black(95 M,120,call) equals Black(114 M,100,put) by
    // asset/strike symmetry. Every strictly positive residual gives the same cut.
    let s = 0.3;
    let z = (100_f64 / 95.).ln() / s + 0.5 * s;
    let c = Dual2::<1>::from_value;
    let f = Dual2::variable(1., 0);
    for v in [0.2, 0.008, 0.004, 0.003, 0.0001] {
        let q = EquityDecisionLaw::Chooser {
            call: van(true, f * 95., c(120.), c(1.), c(v)),
            put: van(false, f * 114., c(100.), c(1.), c(v)),
        };
        let observed = q.expectation(c(0.)).unwrap();
        assert_eq!(observed.second_probability.val, 1.);
        assert!(!observed.indifference_at_atom);
        let x = q.expectation(c(s)).unwrap();
        let p = x.first_probability;
        near(p.val, ql_math::norm_cdf(-z), 2e-13);
        near(p.d1[0], ql_math::norm_pdf(z) / s, 2e-9);
        near(p.d2[0][0], ql_math::norm_pdf(z) / s * (z / s - 1.), 3e-7);
        near(p.val + x.second_probability.val, 1., 2e-15);
        assert!(x.value.all_lanes_finite());
    }
}

#[test]
fn failed_law_does_not_leave_the_chosen_kink_on_the_tape() {
    use ql_ad::{TapeScope, TapeVar};
    let _guard = TapeScope::guard();
    let x = TapeScope::with_active(|t| t.input(100.));
    let c = TapeVar::from_f64;
    let law = EquityDecisionLaw::Compound {
        is_call: false,
        underlying: van(true, x, c(100.), c(1.), c(0.)),
        exercise_price: c(5.),
    };
    let before = TapeScope::with_active(|t| t.len());
    assert_eq!(
        law.expectation(c(0.)).unwrap_err(),
        EquityDecisionError::Boundary
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}
