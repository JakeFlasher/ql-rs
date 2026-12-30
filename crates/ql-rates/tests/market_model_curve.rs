mod common;
use common::near;
use ql_ad::Dual2;
use ql_rates::{MarketModelError as E, TenorCurve};

const TAU: [f64; 4] = [0.5, 0.25, 0.75, 0.25];
const F: [f64; 4] = [-0.0075, 0.021, 0.039, -0.00225];

#[test]
fn irregular_annuity_and_par_reprice_in_every_bond_unit() {
    let c = TenorCurve::from_forwards(&TAU, &F).unwrap();
    // Independently discount payments forward from bond zero.
    let mut p = [1.0; 5];
    for j in 0..4 {
        p[j + 1] = p[j] / (1.0 + F[j] * TAU[j]);
    }
    for (b, df) in p.into_iter().enumerate() {
        for (j, &pj) in p.iter().enumerate() {
            near(c.discount_ratio(j, b).unwrap(), pj / df, 5e-16);
        }
        for start in 0..4 {
            for end in start + 1..=4 {
                let a = (start..end).map(|j| p[j + 1] * TAU[j] / df).sum::<f64>();
                near(c.annuity(start, end, b).unwrap(), a, 8e-16);
                near(
                    c.swap_rate(start, end).unwrap() * a,
                    (p[start] - p[end]) / df,
                    5e-16,
                );
            }
        }
    }
    // Compiled QuantLib b6efb790: LMMCurveState / SwapForwardMappings.
    near(c.swap_rate(1, 4).unwrap(), 0.027110946000429254, 4e-16);
    near(c.annuity(1, 4, 2).unwrap(), 1.2217179539918215, 5e-16);
    let g = c.swap_forward_gradient(1, 4).unwrap();
    for (&x, y) in g.iter().zip([
        0.0,
        0.20462988137577418,
        0.595_532_458_111_198_8,
        0.20038744076120027,
    ]) {
        near(x, y, 4e-16);
    }
}

#[test]
fn coterminal_bootstrap_recovers_sub_epsilon_forwards_and_quote_risk() {
    let f = [3e-22, -9e-23, -7e-21, 2e-21];
    let c = TenorCurve::from_forwards(&TAU, &f).unwrap();
    let quotes: [f64; 4] = std::array::from_fn(|i| c.swap_rate(i, 4).unwrap());
    assert_eq!(c.discount_ratio(0, 4).unwrap(), 1.0);
    for (i, &s) in quotes.iter().enumerate() {
        let cash: f64 = (i..4).map(|j| f[j] * TAU[j]).sum();
        near(s, cash / TAU[i..].iter().sum::<f64>(), 2e-36);
    }
    type D = Dual2<4>;
    let seeded: [_; 4] = std::array::from_fn(|i| D::variable(quotes[i], i));
    let recovered = TenorCurve::from_coterminal(&TAU, &seeded).unwrap();
    for (i, &target) in f.iter().enumerate() {
        near(recovered.forwards()[i].val, target, 4e-36);
        let s = recovered.swap_rate(i, 4).unwrap();
        near(s.val, quotes[i], 4e-36);
        for j in 0..4 {
            near(s.d1[j], f64::from(i == j), 8e-16);
            for &h in &s.d2[j] {
                near(h, 0.0, 8e-16);
            }
        }
    }
}

#[test]
fn nested_par_risk_survives_cancellation_in_the_floating_leg() {
    use ql_ad::{Jet1, Real};
    use ql_rates::ForwardDynamics;
    type J = Jet1<Jet1<Dual2<1>>>;
    let c = J::from_f64;
    for x in [0.99, 1., 1.000001] {
        let z = J::variable(Jet1::variable(Dual2::variable(x, 0)));
        let curve = TenorCurve::from_forwards(&[1.; 2], &[c(-0.5), z]).unwrap();
        // S = (x−1)/(2(x+2)), including when both legs have zero PV.
        let den = x + 2.;
        let third = 9. / den.powi(4);
        let fourth = -36. / den.powi(5);
        for price in [
            curve.swap_rate(0, 2).unwrap(),
            curve.coterminal_swap_rates(0).unwrap()[0],
        ] {
            near(price.dv.v.d2[0][0], third, 2e-15);
            near(price.dv.dv.d2[0][0], fourth, 2e-15);
        }
        let mapped = curve
            .swap_factor_root(0, 2, 1, &[c(0.), c(1.)], &ForwardDynamics::Normal, None)
            .unwrap();
        for g in [curve.swap_forward_gradient(0, 2).unwrap()[1], mapped[0]] {
            near(g.dv.v.d2[0][0], fourth, 2e-15);
            near(g.dv.dv.d2[0][0], 180. / den.powi(6), 2e-15);
        }
    }
}

#[test]
fn nested_par_jacobian_preserves_the_small_coupon_in_disparate_units() {
    use ql_ad::{Jet1, Real};
    type J = Jet1<Dual2<1>>;
    let z = J::variable(Dual2::variable(0., 0));
    let (a, b) = (2_f64.powi(500), 2_f64.powi(920));
    let x = (z + 3.) / a;
    let y = (z - 0.75) / b;
    let curve = TenorCurve::from_forwards(&[a, b], &[x, y]).unwrap();
    let g = curve.swap_forward_gradient(0, 2).unwrap()[1];
    // dS/dy = (4 + z + a/b) / (1 + (0.25 + z)a/b)^2.
    let ratio = a / b;
    near(g.dv.d2[0][0] / (ratio * ratio), 18., 1e-13);
    assert_eq!(g.val(), 4.);
}

#[test]
fn swap_jacobian_and_mixed_hessian_match_repricing() {
    type D = Dual2<4>;
    let f: [_; 4] = std::array::from_fn(|i| D::variable(F[i], i));
    let c = TenorCurve::from_forwards(&TAU, &f).unwrap();
    let s = c.swap_rate(0, 3).unwrap();
    let g = c.swap_forward_gradient(0, 3).unwrap();
    for i in 0..4 {
        let at = |bump: f64| {
            let mut bumped = F;
            bumped[i] += bump;
            TenorCurve::from_forwards(&TAU, &bumped)
                .unwrap()
                .swap_rate(0, 3)
                .unwrap()
        };
        near(g[i].val, s.d1[i], 4e-16);
        near(g[i].val, (at(1e-6) - at(-1e-6)) / 2e-6, 8e-11);
        for j in 0..4 {
            near(g[i].d1[j], s.d2[i][j], 4e-16);
        }
    }
    assert_eq!(s.d1[3], 0.0);
    assert_eq!(g[3].d1, [0.0; 4]);
    assert_eq!(c.swap_rate(2, 3).unwrap().d1, f[2].d1);
}

#[test]
fn invalid_quote_states_numeraires_and_spans_fail() {
    for bad in [0.0, -0.1, f64::NAN, f64::INFINITY] {
        assert_eq!(
            TenorCurve::from_forwards(&[bad], &[0.0]).unwrap_err(),
            E::Domain
        );
    }
    let mut corrupt = Dual2::<1>::from_value(-0.02);
    corrupt.d2[0][0] = f64::NAN;
    assert_eq!(
        TenorCurve::from_forwards(&[0.5], &[corrupt]).unwrap_err(),
        E::Domain
    );
    assert_eq!(
        TenorCurve::from_coterminal(&[0.5], &[] as &[f64]).unwrap_err(),
        E::Shape
    );
    assert_eq!(
        TenorCurve::from_forwards(&[0.25], &[-4.0]).unwrap_err(),
        E::Domain
    );
    // Each quote alone is admissible, but their implied initial bond is negative.
    assert_eq!(
        TenorCurve::from_coterminal(&[1.0; 2], &[-0.7, 0.3]).unwrap_err(),
        E::Domain
    );
    // The representable -1/3 rate is just above the true lower bound.
    let f = -1.0_f64 / 3.0;
    let gross = 2.0_f64.powi(-54);
    assert_eq!(
        TenorCurve::from_forwards(&[3.0], &[f])
            .unwrap()
            .discount_ratio(0, 1)
            .unwrap(),
        gross
    );
    let at = TenorCurve::from_forwards(&[3.0], &[Dual2::<1>::variable(f, 0)])
        .unwrap()
        .discount_ratio(0, 1)
        .unwrap();
    assert_eq!((at.val, at.d1, at.d2), (gross, [3.0], [[0.0]]));

    let c = TenorCurve::from_forwards(&TAU, &F).unwrap();
    assert_eq!(c.discount_ratio(5, 5), Err(E::Index));
    assert_eq!(c.annuity(1, 2, 5), Err(E::Index));
    assert_eq!(c.swap_rate(2, 2), Err(E::Index));
    assert_eq!(c.swap_forward_gradient(2, 1), Err(E::Index));
}
