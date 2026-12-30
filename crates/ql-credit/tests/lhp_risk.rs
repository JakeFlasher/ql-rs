use ql_credit::{
    GaussianLhpLossLaw,
    LossTail::{Inclusive, Strict},
    TrancheError,
};

fn close(x: f64, y: f64, t: f64) {
    assert!((x - y).abs() <= t, "{x:.17e} != {y:.17e}; tol {t:.3e}");
}

#[test]
fn clipped_uniform_law_has_both_atoms_and_fractional_var_mass() {
    // p=1/2 and rho=1/2 give L=g Phi(Z), uniform on [0,g].
    let g = 0.8;
    let law = GaussianLhpLossLaw::new(0.5, 1.0 - g, 0.5).unwrap();
    let (a, d) = (0.2, 0.6);
    let w = d - a;
    close(
        law.tail_probability(a, d, 0., Strict).unwrap(),
        1. - a / g,
        9e-16,
    );
    assert_eq!(law.tail_probability(a, d, 0., Inclusive).unwrap(), 1.);
    assert_eq!(law.tail_probability(a, d, w, Strict).unwrap(), 0.);
    close(
        law.tail_probability(a, d, w, Inclusive).unwrap(),
        1. - d / g,
        9e-16,
    );
    for u in [0., 0.13, 0.25, 0.60, 0.8, 1.] {
        let q = (g * u - a).clamp(0., w);
        let es = if u >= d / g {
            w
        } else {
            ((w - q) * (w + q) / (2. * g) + w * (1. - d / g)) / (1. - u)
        };
        close(law.quantile(a, d, u).unwrap(), q, 2e-15);
        close(law.expected_shortfall(a, d, u).unwrap(), es, 4e-15);
    }
}

#[test]
fn deterministic_and_perfectly_correlated_limits_use_generalized_inverse() {
    let (a, d) = (0.125, 0.5);
    let w = d - a;
    let bernoulli = GaussianLhpLossLaw::new(0.25, 0.25, 1.).unwrap();
    assert_eq!(bernoulli.quantile(a, d, 0.75).unwrap(), 0.);
    assert_eq!(bernoulli.quantile(a, d, 0.75_f64.next_up()).unwrap(), w);
    assert_eq!(bernoulli.expected_shortfall(a, d, 0.5).unwrap(), w * 0.5);
    assert_eq!(bernoulli.expected_shortfall(a, d, 1.).unwrap(), w);
    assert_eq!(
        bernoulli.tail_probability(a, d, w, Inclusive).unwrap(),
        0.25
    );
    for (p, r, rec, y) in [
        (0.01, 0.5, 1., 0.0),
        (0., 1., 0.4, 0.),
        (1., 0.45, 0.25, w),
        (0.5, 0., 0.25, 0.25),
    ] {
        let l = GaussianLhpLossLaw::new(p, rec, r).unwrap();
        assert_eq!(l.tail_probability(a, d, y, Strict).unwrap(), 0.);
        assert_eq!(l.tail_probability(a, d, y, Inclusive).unwrap(), 1.);
        for u in [0., 0.8, 1.] {
            assert_eq!(l.quantile(a, d, u).unwrap(), y);
            assert_eq!(l.expected_shortfall(a, d, u).unwrap(), y);
        }
    }
}

#[test]
fn adjacent_default_probabilities_can_move_a_near_perfect_pool_across_attachment() {
    let confidence = 0.9_f64;
    let rho = 1_f64.next_down();
    let p = 1. - confidence;
    for (pd, q, senior) in [
        (p, 0.4999999973064734, 0.),
        (p.next_up(), 0.5000000003004762, 3.004761794717123e-10),
    ] {
        let law = GaussianLhpLossLaw::new(pd, 0., rho).unwrap();
        close(law.quantile(0., 1., confidence).unwrap(), q, 1e-16);
        close(law.quantile(0.5, 1., confidence).unwrap(), senior, 5e-24);
        close(
            law.quantile(0.5, 0.5_f64.next_up(), confidence).unwrap(),
            senior.min(0.5_f64.next_up() - 0.5),
            1e-30,
        );
        assert!(law.expected_shortfall(0.5, 1., confidence).unwrap() >= senior);
    }
    // Keep the original pool strike when dividing by LGD would round its
    // displacement from the median before the quantile is clipped.
    let law = GaussianLhpLossLaw::new(0.51, 0.125, 0.99999999).unwrap();
    close(
        law.quantile(0.4374999, 0.4375099, 0.49).unwrap(),
        5.375458271667286e-7,
        2e-20,
    );
}

#[test]
fn near_deterministic_risk_resolves_offsets_inside_one_ulp_of_pool_loss() {
    // High-precision integration on the exact binary64 strikes.
    for (p, a, q, es, tail) in [
        (
            0.007,
            0.00525_f64,
            0.,
            5.732488151559877e-19,
            0.32812419875305626,
        ),
        (
            0.3,
            0.22499999999999998_f64,
            1.3877787807814456e-17,
            2.487678122237636e-17,
            0.5,
        ),
    ] {
        let d = a.next_up();
        let l = GaussianLhpLossLaw::new(p, 0.25, 1e-32).unwrap();
        close(l.quantile(a, d, 0.5).unwrap(), q, 3e-15 * (d - a));
        close(l.expected_shortfall(a, d, 0.5).unwrap(), es, 2e-13 * es);
        close(
            l.tail_probability(a, d, (d - a) * 0.5, Strict).unwrap(),
            tail,
            4e-15,
        );
    }
}

#[test]
fn expected_shortfall_does_not_divide_an_underflowed_unconditional_loss() {
    let a = 0.03_f64;
    let d = a.next_up();
    let u = 1.0_f64.next_down();
    for (rho, want) in [(1.0, 3.125e-312), (0.9999, 5.63045844985e-312), (0.94, 0.0)] {
        let l = GaussianLhpLossLaw::new(1e-310, 0.25, rho).unwrap();
        assert_eq!(l.expected_shortfall(a, d, 0.).unwrap(), 0.);
        close(l.expected_shortfall(a, d, u).unwrap(), want, 3e-323);
    }
    // Real QL GaussianLHPLossModel's public ES exceeds 12 at this case;
    // a layer cannot lose more than the maximum recoverable portfolio loss.
    let aggressive = GaussianLhpLossLaw::new(-(-0.9_f64).exp_m1(), 0.4, 0.81).unwrap();
    let es = aggressive.expected_shortfall(0., 0.75, 0.99999).unwrap();
    assert!((0.6 - 2e-12..=0.6).contains(&es));
    assert_eq!(aggressive.quantile(0., 0.75, 1.).unwrap(), 0.6);
}

#[test]
fn subnormal_strike_probability_is_not_rounded_to_a_different_probit() {
    let v = f64::from_bits(1);
    let law = GaussianLhpLossLaw::new(v, 0.25, 0.25).unwrap();
    // strike/g = 4/3 times the smallest positive f64; rounding first
    // would give minsub and change the strict tail by about 14 percent.
    close(
        law.tail_probability(v, 2. * v, 0., Strict).unwrap() / 2.853_536_540_008_447e-25,
        1.0,
        4e-12,
    );
    assert_eq!(
        law.expected_shortfall(v, 2. * v, 1.0_f64.next_down())
            .unwrap(),
        0.
    );
    let p = 1e-310;
    let a = 7.5e-311_f64;
    let narrow = GaussianLhpLossLaw::new(p, 0.25, 1e-32).unwrap();
    // Independent 82-digit EL=1.23516e-324 and worst 2^-53 tail mean=3.58925e-324.
    assert_eq!(narrow.expected_shortfall(a, a.next_up(), 0.).unwrap(), 0.);
    assert_eq!(
        narrow
            .expected_shortfall(a, a.next_up(), 1.0_f64.next_down())
            .unwrap(),
        v
    );
}

#[test]
fn domain_errors_and_zero_width_are_explicit() {
    for (p, r, rho) in [
        (f64::NAN, 0., 0.5),
        (1.2, 0., 1.),
        (0.5, -0.01, 0.3),
        (0.5, 0.4, 1.2),
    ] {
        assert!(matches!(
            GaussianLhpLossLaw::new(p, r, rho),
            Err(TrancheError::Domain)
        ));
    }
    let law = GaussianLhpLossLaw::new(0.3, 0.4, 0.65).unwrap();
    assert_eq!(law.expected_shortfall(0.4, 0.4, 1.).unwrap(), 0.);
    assert_eq!(law.quantile(0.7, 0.9, 1.).unwrap(), 0.);
    assert_eq!(
        law.expected_shortfall(0.5, 0.3, 0.9),
        Err(TrancheError::Domain)
    );
    assert_eq!(law.quantile(0., 1., f64::NAN), Err(TrancheError::Domain));
    assert_eq!(
        law.tail_probability(0., 1., f64::NAN, Inclusive),
        Err(TrancheError::Domain)
    );
}

#[test]
fn nearly_comonotonic_default_uses_a_finite_conditional_normal_range() {
    // Independent high-precision integration on the conditional PD probit.
    let law = GaussianLhpLossLaw::new(1e-9, 0., 1f64.next_down()).unwrap();
    for (a, d, alpha, expected) in [
        (0., 0.03, 0., 3.0000004413718756e-11),
        (0.05, 0.3, 0.99, 2.500000158638252e-8),
        (0.5, 1., 1. - 1e-9, 0.4999999858411366),
    ] {
        close(
            law.expected_shortfall(a, d, alpha).unwrap() / expected,
            1.,
            2e-13,
        );
    }
}
