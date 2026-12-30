use ql_math::{
    GaussianEnvelopeError as E, GaussianEnvelopeOptions as Opt, GaussianEnvelopeResult as Estimate,
    GaussianExponentialProfile as Profile, gaussian_lower_envelope as price,
};

fn profile(constant: f64, terms: &[(f64, f64)]) -> Profile {
    Profile {
        constant,
        terms: terms.to_vec(),
    }
}
fn opts(abs_tolerance: f64, max_intervals: usize) -> Opt {
    Opt {
        abs_tolerance,
        max_intervals,
    }
}
fn check(o: &Estimate, v: f64, q: f64, tol: f64) {
    assert!(o.error_bound >= 0. && o.error_bound <= tol);
    assert!(o.quality_discount >= 0.);
    for (got, want) in [(o.value, v), (o.quality_discount, q)] {
        let half = (want.abs().next_up() - want.abs()) * 0.5;
        assert!(
            (got - want).abs() <= o.error_bound + half,
            "{got:e} vs {want:e}, reported error {}",
            o.error_bound
        );
    }
}

#[test]
fn two_switch_henrard_profile_and_single_switch_bond_ratio() {
    // X1=exp(−.5−z), X2=4 exp(−.125−.5z)−2. Two genuine roots,
    // z=−3.2911033101 and .9048089490; the same issue wins both tails.
    let candidates = [profile(0., &[(1., 1.)]), profile(-2., &[(4., 0.5)])];
    let coarse = price(&candidates, opts(1e-4, 1200)).unwrap();
    let tight = price(&candidates, opts(1e-12, 1200)).unwrap();
    for (out, tol) in [(&coarse, 1e-4), (&tight, 1e-12)] {
        check(out, 0.9247161979859853, 0.07528380201401468, tol);
    }
    assert!(tight.intervals > coarse.intervals);
    assert_eq!(tight.means, [1., 2.]);
    let a = 0.13_f64;
    let sd = 0.027 * (-(-2. * a).exp_m1() / (2. * a)).sqrt();
    let h = |t: f64| sd * (-(-a * t).exp_m1()) / a;
    let zc = [
        profile(0., &[(100.03266735883558, h(1.))]),
        profile(0., &[(99.942_761_752_153_1, h(7.))]),
    ];
    check(
        &price(&zc, opts(1e-11, 1200)).unwrap(),
        96.29164781762849,
        3.651113934524621,
        1e-11,
    );
}

#[test]
fn a_narrow_interior_quality_window_cannot_be_ruled_out_by_equal_labels() {
    // A−B is a concave quadratic in exp(−.083 z); A wins outside
    // (0.3272972057,0.3322502141). Integrating a sampled winner misses it.
    let book = [
        profile(0., &[(1.9527145545027125, 0.083)]),
        profile(0.94672896, &[(1.013873354068173, 0.166)]),
    ];
    let out = price(&book, opts(2e-14, 1500)).unwrap();
    check(&out, 1.9527145544528088, 4.990369711220266e-11, 2e-14);
    assert!(out.quality_discount > 4.9e-11);
    assert_eq!(price(&book, opts(2e-14, 1)), Err(E::WorkLimit));
    let reversed = [book[1].clone(), book[0].clone()];
    let r = price(&reversed, opts(2e-14, 1500)).unwrap();
    check(&r, 1.9527145544528088, 4.990369711220266e-11, 2e-14);
    assert_eq!(r.means, [out.means[1], out.means[0]]);
}

#[test]
fn normal_moments_keep_remote_exercise_and_nearly_equal_loadings() {
    // At z=−46.1017 both ordinary normal probabilities round to zero, but
    // truncated cash at a 1e298 notional is material. The common −1e298
    // leaves price and quality discount on the small, actually relevant scale.
    let remote = [
        profile(-1e298, &[(1e298, 0.1)]),
        profile(-1e298, &[(1e300, 0.)]),
    ];
    let v = 5.704852282448279e-167;
    check(&price(&remote, opts(1e-172, 800)).unwrap(), -v, v, 1e-172);
    // Equal means ⇒ Q=erf(|h1−h2|/(2√2)), not a subtraction of near halves.
    let delta = 1.0_f64.next_up() - 1.;
    let close = [profile(-1., &[(1., 1.)]), profile(-1., &[(1., 1. + delta)])];
    let q = delta / std::f64::consts::TAU.sqrt();
    check(&price(&close, opts(2e-29, 1000)).unwrap(), -q, q, 2e-29);
}

#[test]
fn common_loading_does_not_move_a_switch_outside_the_resolution_of_the_mesh() {
    let b = 1e16;
    for (a, c, d, price_ref, discount_ref) in [
        (1., 1., 2., 0.3173105078629141, 0.6826894921370859),
        (0.6, 1.7, 6., 0.002692001911277265, 0.5973079980887227),
        (5., 0.04, 2., 0.038453176200097985, 0.0015468237999020158),
    ] {
        // Under the first term's measure, z* = log(c/a)/d - d/2.
        // E[min] = a Φ(z*) + c Φ(-z* - d).
        let rows = [profile(0., &[(a, b)]), profile(0., &[(c, b + d)])];
        let out = price(&rows, opts(1e-12, 1200)).unwrap();
        check(&out, price_ref, discount_ref, 1e-12);
        assert_eq!(out.means, [a, c]);
    }
    // Remove shared cash and zero terms before the change of measure.
    // The remaining crossings solve 2 exp(-4) x² - x + 1/2 = 0,
    // where x = exp(-2z - 2).
    let rows = [
        profile(-2., &[(2., 0.25), (1., b + 2.), (0., f64::MAX)]),
        profile(-2., &[(2., 0.25), (0.5, b), (2., b + 4.)]),
    ];
    check(
        &price(&rows, opts(1e-12, 1200)).unwrap(),
        0.6494356423901772,
        0.3505643576098228,
        1e-12,
    );
    let remote = [
        profile(0., &[(1., f64::MAX.next_down())]),
        profile(0., &[(1., f64::MAX)]),
    ];
    check(&price(&remote, opts(1e-20, 200)).unwrap(), 0., 1., 1e-20);
}

#[test]
fn common_cash_is_removed_before_rounding_and_zero_loads_can_be_signed() {
    let a = profile(
        -1e300,
        &[(1e300, 0.5), (-1e100, 0.), (1e100, 0.5), (1., 0.5)],
    );
    let b = profile(
        -1e300,
        &[(1., 0.), (1e100, 0.5), (-1e100, 0.), (1e300, 0.5)],
    );
    let out = price(&[a.clone(), b], opts(1e-12, 1000)).unwrap();
    let q = 0.19741265136584746;
    check(&out, 1. - q, q, 1e-12);
    assert_eq!(out.means, [1., 1.]);
    let out = price(&[a.clone(), a], opts(f64::from_bits(1), 1)).unwrap();
    assert_eq!(
        (
            out.value,
            out.quality_discount,
            out.error_bound,
            out.intervals
        ),
        (1., 0., 0., 1)
    );
    let p = profile(
        -f64::MAX,
        &[(f64::MAX, 0.), (f64::MAX, 0.), (-f64::MAX, 0.), (0.75, 0.)],
    );
    let out = price(&[p], opts(f64::from_bits(1), 1)).unwrap();
    assert_eq!(out.value, 0.75);
    // True mean = 1+half_ulp+minsub; f64 metadata is rounded ties-to-even
    // only after *all* terms are present. An unachievable amount tolerance is not reported as success.
    let p = profile(1., &[(2.0_f64.powi(-53), 0.), (f64::from_bits(1), 0.)]);
    let out = price(std::slice::from_ref(&p), opts(2e-16, 1)).unwrap();
    assert_eq!(out.means, [1.0_f64.next_up()]);
    assert_eq!(out.value, 1.0_f64.next_up());
    assert_eq!(price(&[p], opts(1e-30, 4)), Err(E::Numerical));
}

#[test]
fn domains_budget_and_deterministic_supremum() {
    for x in [
        profile(f64::INFINITY, &[]),
        profile(0., &[(-1., 0.1)]),
        profile(0., &[(1., -0.1)]),
        profile(0., &[(1., f64::NAN)]),
    ] {
        assert_eq!(price(&[x], opts(1e-12, 20)), Err(E::InvalidInput));
    }
    assert_eq!(price(&[], opts(1e-12, 5)), Err(E::InvalidInput));
    for o in [opts(0., 4), opts(f64::NAN, 1), opts(1., 0)] {
        assert_eq!(price(&[profile(0., &[])], o), Err(E::InvalidInput));
    }
    let dominated = [
        profile(-2., &[(1., 0.3)]),
        profile(1., &[(1., 0.3), (2., 0.4)]),
    ];
    let r = price(&dominated, opts(1e-20, 1)).unwrap();
    assert_eq!((r.value, r.quality_discount, r.intervals), (-1., 0., 1));
}
