mod common;
use common::near;
use ql_rates::{
    CoterminalFitError, ForwardDynamics, HomogeneityError, HomogeneityPriority,
    MaxHomogeneityCalibration, TenorCurve,
};
fn cfg() -> MaxHomogeneityCalibration {
    MaxHomogeneityCalibration {
        displacement: 0.04,
        max_iterations: 80,
        vol_tolerance: 1e-10,
        geometry_tolerance: 1e-13,
        geometry_budget: 200_000,
    }
}
fn reprice(c: &TenorCurve<f64>, t: &[f64], roots: &[Vec<f64>]) -> (Vec<f64>, Vec<f64>) {
    let n = t.len();
    let k = roots[0].len() / n;
    let law = ForwardDynamics::DisplacedLognormal(vec![0.04; n]);
    let (mut cap, mut sw) = (vec![0.0_f64; n], vec![0.0_f64; n]);
    for (h, r) in roots.iter().enumerate() {
        let adj = c.forward_factor_root(h, k, r, &law, &law).unwrap();
        for j in h..n {
            for d in 0..k {
                cap[j] = cap[j].hypot(adj[j * k + d]);
                sw[j] = sw[j].hypot(r[j * k + d]);
            }
        }
    }
    for j in 0..n {
        cap[j] /= t[j].sqrt();
        sw[j] /= t[j].sqrt();
    }
    (cap, sw)
}
#[test]
fn positive_branch_preserves_signed_factor_correlation() {
    // Genuine QL case with two price roots: the negative lower scale flips rho.
    let f = [-0.005, 0.014];
    let t = [0.4_f64, 0.9];
    let c = TenorCurve::from_forwards(&[0.5, 0.45], &f).unwrap();
    let rho = 0.12_f64;
    let v = 0.207 * t[0].sqrt();
    let w = 0.221 * (t[1] - t[0]).sqrt();
    let roots = vec![
        vec![0.19 * t[0].sqrt(), 0., rho * v, (1. - rho * rho).sqrt() * v],
        vec![0., 0., w, 0.],
    ];
    let caps = [0.5299576406594831, 0.21489041134701348];
    let x = cfg().fit(&c, &t, &roots, &caps).unwrap();
    let r = &x.fit.swap_roots;
    let early = r[0][2].hypot(r[0][3]);
    near(early, 0.154662876682535, 2e-13);
    near(r[1][2], 0.13281375898710, 2e-13);
    near(r[0][2] / early, rho, 2e-15);
    let (market, _) = reprice(&c, &t, r);
    for (a, b) in market.iter().zip(caps) {
        near(*a, b, 2e-14);
    }
    near(x.squared_deformation, 0.001114028479665304, 5e-14);
    near(x.weighted_deformation, x.squared_deformation, 1e-16);
    let rotate = |xy: &mut [f64; 2]| {
        let [a, b] = *xy;
        *xy = [0.6 * a - 0.8 * b, 0.8 * a + 0.6 * b];
    };
    let mut turned = roots.clone();
    turned[0].as_chunks_mut::<2>().0.iter_mut().for_each(rotate);
    let other = cfg().fit(&c, &t, &turned, &caps).unwrap();
    let mut want = x.fit.swap_roots;
    want[0].as_chunks_mut::<2>().0.iter_mut().for_each(rotate);
    for (a, b) in want
        .iter()
        .flatten()
        .zip(other.fit.swap_roots.iter().flatten())
    {
        near(*a, *b, 2e-13);
    }
}
fn face_problem(zero_center: bool) -> (TenorCurve<f64>, Vec<Vec<f64>>, [f64; 3]) {
    let c = TenorCurve::from_forwards(&[0.5; 3], &[0.; 3]).unwrap();
    let mut r = vec![
        vec![0.18, 0., 0.25, 0., 0.03, 0.],
        vec![0., 0., 0.25, 0., 0., 0.25],
        vec![0., 0., 0., 0., 0.5, 0.],
    ];
    if zero_center {
        r[0].swap(4, 5);
    }
    let caps = [
        (3.0_f64 * 0.18 - 2. * 0.25).abs() / 0.5_f64.sqrt(),
        if zero_center {
            0.75_f64.sqrt()
        } else {
            (0.65_f64.powi(2) + 0.25).sqrt()
        },
        (0.3134_f64 / 1.5).sqrt(),
    ];
    (c, r, caps)
}
#[test]
fn global_closest_face_and_zero_center_reprice() {
    let t = [0.5, 1., 1.5];
    for zero in [false, true] {
        let (c, prior, target) = face_problem(zero);
        if !zero {
            let limited = MaxHomogeneityCalibration {
                geometry_budget: 1,
                ..cfg()
            };
            assert!(matches!(
                limited.fit(&c, &t, &prior, &target),
                Err(HomogeneityError::GeometryLimit { caplet: 1 })
            ));
        }
        let got = cfg().fit(&c, &t, &prior, &target).unwrap();
        let r = &got.fit.swap_roots;
        let s = |h: usize| r[h][4].hypot(r[h][5]);
        if zero {
            near(s(0) / s(1), 0.03 / 0.25, 2e-9);
            near(s(0).hypot(s(1)), 0.5, 1e-9);
        } else {
            near(s(0), 0., 1e-9);
            near(s(1), 0.415331193145904, 2e-9);
            near(s(2), 0.3753664875824691, 2e-9);
            near(got.squared_deformation, 0.04376791584458, 2e-10);
        }
        let (prices, _) = reprice(&c, &t, r);
        for (a, b) in prices.into_iter().zip(target) {
            near(a, b, 1e-10);
        }
    }
}
#[test]
fn unattainable_market_is_not_returned_as_a_fit() {
    let t = [0.5, 1., 1.5];
    let (c, pri, mut cap) = face_problem(false);
    cap[1] = (0.25_f64 + 0.8 * 0.8).sqrt();
    assert!(matches!(
        cfg().fit(&c, &t, &pri, &cap),
        Err(HomogeneityError::Infeasible { caplet: 1 })
    ));
    for mode in [HomogeneityPriority::Swaptions, HomogeneityPriority::Caplets] {
        let p = cfg().project(&c, &t, &pri, &cap, mode).unwrap();
        let (caps, sw) = reprice(&c, &t, &p.swap_roots);
        let max = caps
            .iter()
            .zip(cap)
            .fold(0.0_f64, |z, (a, b)| z.max((a - b).abs()));
        near(p.max_caplet_error, max, 2e-13);
        if mode == HomogeneityPriority::Swaptions {
            near(p.max_swaption_error, 0., 1e-12);
            near(caps[1], 0.8134_f64.sqrt(), 1e-10);
            assert!(p.max_caplet_error > 0.01);
        } else {
            near(caps[1], cap[1], 1e-10);
            near(sw[2], (0.39_f64 / 1.5).sqrt(), 1e-10);
            assert!(p.max_swaption_error > 0.02);
        }
    }
}
#[test]
fn locked_sphere_with_tiny_offset_has_an_ordered_projection_interval() {
    let c = [
        4.448699331009721e-21,
        3.272721683268892e-21,
        7.0193511893665e-21,
        1.1606819844074156e-21,
    ];
    // Both endpoints round to one, since the center lies less than half
    // an ULP from zero in units of the sphere radius.
    assert_eq!(
        ql_rates::profile_cylinder_range(&c, 1., false),
        Ok((1., 1.))
    );
    let curve = TenorCurve::from_forwards(&[0.5; 5], &[0.; 5]).unwrap();
    let t = [1., 2., 3., 4., 5.];
    let mut prior = vec![vec![0.; 5]; 5];
    for (row, x) in prior.iter_mut().zip(c) {
        row[3] = 0.5 * x;
        row[4] = 0.5;
    }
    let (mut caps, _) = reprice(&curve, &t, &prior);
    caps[3] = 0.1;
    let p = cfg()
        .project(&curve, &t, &prior, &caps, HomogeneityPriority::Swaptions)
        .unwrap();
    assert_eq!(p.swap_roots, prior);
    assert_eq!(p.caplet_vols[3], 0.5);
    assert_eq!(p.max_caplet_error, 0.4);
}

#[test]
fn nonflat_full_forward_market_needs_outer_iterations() {
    // C++ original quote book; the legacy constructor's repeated-index logged
    // deformation is not an independent objective or a pass criterion.
    let t = [0.4_f64, 0.9, 1.35, 1.95];
    let c = TenorCurve::from_forwards(&[0.5, 0.45, 0.60, 0.45], &[-0.005, 0.014, 0.028, 0.011])
        .unwrap();
    let mut roots = vec![vec![0.; 16]; 4];
    for h in 0..4 {
        let rho = [0.85_f64, 0.72, 0.81, 0.65][h];
        let dt = t[h] - if h == 0 { 0. } else { t[h - 1] };
        for i in h..4 {
            for j in 0..=i {
                roots[h][i * 4 + j] = dt.sqrt()
                    * (0.19 + 0.017 * i as f64 + 0.014 * h as f64)
                    * rho.powi((i - j) as i32)
                    * if j == 0 { 1. } else { (1. - rho * rho).sqrt() };
            }
        }
    }
    let caps = [
        0.5942057639634407,
        0.49499422707775087,
        0.2763637851344072,
        0.26444014397135324,
    ];
    let mut conf = cfg();
    let fit = conf.fit(&c, &t, &roots, &caps).unwrap();
    assert!(fit.fit.iterations > 1);
    let (actual, _) = reprice(&c, &t, &fit.fit.swap_roots);
    for (a, b) in actual.into_iter().zip(caps) {
        near(a, b, conf.vol_tolerance);
    }
    let mut d = 0.;
    let mut w = 0.;
    for (h, (a, b)) in roots.iter().zip(&fit.fit.swap_roots).enumerate() {
        for (j, (x, y)) in a.iter().zip(b).enumerate() {
            let v = (x - y).powi(2);
            d += v;
            w += if h == 3 && j / 4 == 3 { 0.5 * v } else { v };
        }
    }
    near(fit.squared_deformation, d, 1e-15);
    near(fit.weighted_deformation, w, 1e-15);
    conf.max_iterations = 1;
    assert!(matches!(
        conf.fit(&c, &t, &roots, &caps),
        Err(HomogeneityError::Calibration(
            CoterminalFitError::NotConverged { iterations: 1, .. }
        ))
    ));
    conf.geometry_budget = 0;
    assert!(conf.fit(&c, &t, &roots, &caps).is_err());
}

#[test]
fn same_direction_zero_cap_and_terminal_projection_respect_original_support() {
    // All first-slab shocks are exactly collinear, not merely almost unit-correlated.
    let c = TenorCurve::from_forwards(&[0.5; 2], &[0.; 2]).unwrap();
    let t = [0.5, 1.];
    let r = vec![vec![0.03, 0.04, 0.12, 0.16], vec![0., 0., 0., 0.125]];
    let swap = 0.20_f64.hypot(0.125);
    let p = cfg().fit(&c, &t, &r, &[0., swap]).unwrap();
    near(p.fit.caplet_vols[0], 0., 1e-13);
    near(p.fit.swap_roots[0][2], 0.06, 2e-13);
    near(p.fit.swap_roots[0][3], 0.08, 2e-13);
    let c = TenorCurve::from_forwards(&[0.5], &[0.01]).unwrap();
    let t = [0.25];
    let r = vec![vec![0.125]];
    let cap = [0.3];
    assert!(matches!(
        cfg().fit(&c, &t, &r, &cap),
        Err(HomogeneityError::Calibration(
            CoterminalFitError::Infeasible { caplet: 0 }
        ))
    ));
    for policy in [HomogeneityPriority::Swaptions, HomogeneityPriority::Caplets] {
        let p = cfg().project(&c, &t, &r, &cap, policy).unwrap();
        let wanted = if policy == HomogeneityPriority::Swaptions {
            0.25
        } else {
            0.3
        };
        near(p.caplet_vols[0], wanted, 1e-15);
        near(p.swaption_vols[0], wanted, 1e-15);
    }
}

#[test]
fn caplet_priority_cannot_spend_an_absent_final_slab() {
    // At fixed x there is only one possible caplet SD on this one-dimensional
    // shell. To attain 0.25, the positive early loading must grow to 0.40.
    let c = TenorCurve::from_forwards(&[0.5; 2], &[0.; 2]).unwrap();
    let t = [0.5_f64, 1.];
    let prior = vec![vec![0.075, 0.20], vec![0., 0.]];
    let q = [0.25 / t[0].sqrt(), 0.20];
    assert!(cfg().fit(&c, &t, &prior, &q).is_err());
    let p = cfg()
        .project(&c, &t, &prior, &q, HomogeneityPriority::Caplets)
        .unwrap();
    assert_eq!(p.swap_roots[1], vec![0., 0.]);
    near(p.swap_roots[0][1], 0.40, 2e-13);
    near(p.caplet_vols[0], q[0], 2e-13);
    near(p.max_swaption_error, 0.20, 2e-13);
    let s = cfg()
        .project(&c, &t, &prior, &q, HomogeneityPriority::Swaptions)
        .unwrap();
    near(s.max_swaption_error, 0., 2e-13);
    near(s.caplet_vols[0], 0.05 / t[0].sqrt(), 2e-13);
}

#[test]
fn irreducible_perpendicular_variance_is_visible_in_both_priority_reports() {
    let c = TenorCurve::from_forwards(&[0.5; 2], &[0.; 2]).unwrap();
    let t = [0.5_f64, 1.];
    let r = vec![vec![0.05, 0., 0., 0.12], vec![0., 0., 0.09, 0.]];
    let target = [0.04 / t[0].sqrt(), 0.15];
    assert!(matches!(
        cfg().fit(&c, &t, &r, &target),
        Err(HomogeneityError::Infeasible { caplet: 0 })
    ));
    for policy in [
        HomogeneityPriority::Swaptions,
        HomogeneityPriority::SwaptionWeight(0.3),
        HomogeneityPriority::SwaptionWeight(0.75),
        HomogeneityPriority::Caplets,
    ] {
        let p = cfg().project(&c, &t, &r, &target, policy).unwrap();
        assert_eq!(p.priority, policy);
        near(p.swap_roots[0][3], 0., 1e-14);
        near(p.caplet_vols[0], 0.1 / t[0].sqrt(), 2e-14);
        near(p.max_caplet_error, 0.06 / t[0].sqrt(), 2e-14);
    }
}

#[test]
fn long_rank_two_book_reconstructs_known_radial_solution() {
    // At a flat curve each frozen forward uses only the next two swaps.
    // Orthogonal adjacent directions make the last early norm identifiable.
    let n = 12;
    let c = TenorCurve::from_forwards(&[0.25; 12], &[0.; 12]).unwrap();
    let t: Vec<_> = (1..=n).map(|h| 0.25 * h as f64).collect();
    let mut r = vec![vec![0.; n * 2]; n];
    for (h, slab) in r.iter_mut().enumerate() {
        if h < n - 1 {
            slab[(n - 2) * 2] = 0.017 + 0.001 * h as f64;
        }
        slab[(n - 1) * 2 + 1] = if h == n - 1 {
            0.15
        } else {
            0.021 + 0.002 * h as f64
        };
    }
    let mut desired = r.clone();
    let last = n * 2 - 1;
    let early = r[..n - 1].iter().fold(0.0_f64, |z, v| z.hypot(v[last]));
    for v in &mut desired[..n - 1] {
        v[last] *= 1.1;
    }
    desired[n - 1][last] = (0.15_f64.powi(2) - (1.1_f64.powi(2) - 1.) * early.powi(2)).sqrt();
    let (caps, _) = reprice(&c, &t, &desired);
    let got = cfg().fit(&c, &t, &r, &caps).unwrap();
    for (x, y) in got
        .fit
        .swap_roots
        .iter()
        .flatten()
        .zip(desired.iter().flatten())
    {
        near(*x, *y, 1e-11);
    }
}

#[test]
fn intermediate_priority_blends_admissible_profiles_before_solving_the_next_row() {
    // At flat F the caplet SDs here are |.3−2x| and |2x−y|. With no
    // final directions each row has a single nonnegative magnitude.
    let c = TenorCurve::from_forwards(&[0.5; 3], &[0.; 3]).unwrap();
    let t = [0.5_f64, 1., 1.5];
    let prior = vec![vec![0.1, 0.1, 0.2], vec![0.; 3], vec![0.; 3]];
    let q = [0.5 / t[0].sqrt(), 0.4, 0.2 / t[2].sqrt()];
    for (w, x, y) in [
        (0., 0.4, 0.4),
        (0.3, 0.31, 0.214),
        (0.75, 0.175, 0.3375),
        (1., 0.1, 0.2),
    ] {
        let p = cfg()
            .project(&c, &t, &prior, &q, HomogeneityPriority::SwaptionWeight(w))
            .unwrap();
        near(p.swap_roots[0][1], x, 2e-14);
        near(p.swap_roots[0][2], y, 2e-14);
        assert!(p.swap_roots[1..].iter().flatten().all(|&z| z == 0.));
        near(p.caplet_vols[0], (0.3 - 2. * x).abs() / t[0].sqrt(), 2e-14);
        near(p.caplet_vols[1], (2. * x - y).abs(), 2e-14);
        near(p.caplet_vols[2], y / t[2].sqrt(), 2e-14);
        let (actual, implied) = reprice(&c, &t, &p.swap_roots);
        let (_, original) = reprice(&c, &t, &prior);
        let err = |u: &[f64], v: &[f64]| {
            u.iter()
                .zip(v)
                .map(|(a, b)| (a - b).abs())
                .fold(0., f64::max)
        };
        near(p.max_caplet_error, err(&actual, &q), 2e-14);
        near(p.max_swaption_error, err(&implied, &original), 2e-14);
        if w == 0. || w == 1. {
            let end = if w == 0. {
                HomogeneityPriority::Caplets
            } else {
                HomogeneityPriority::Swaptions
            };
            assert_eq!(
                cfg().project(&c, &t, &prior, &q, end).unwrap().swap_roots,
                p.swap_roots
            );
        }
    }
    let (unchanged, _) = reprice(&c, &t, &prior);
    for bad in [-0.01, 1.01, f64::NAN, f64::INFINITY] {
        assert!(
            cfg()
                .project(
                    &c,
                    &t,
                    &prior,
                    &unchanged,
                    HomogeneityPriority::SwaptionWeight(bad)
                )
                .is_err()
        );
    }
}

#[test]
fn the_smallest_caplet_on_opposed_loadings_uses_no_early_variance() {
    let curve = TenorCurve::from_forwards(&[0.5; 2], &[0.; 2]).unwrap();
    let t = [1_f64, 2.];
    for target in [0.2, 0.3, 0.42, 0.5] {
        let prior = [vec![target / 2., -0.3], vec![0., 0.4]];
        // With shifted-log Jacobian [2, -1], any nonzero negative
        // early loading would raise caplet zero above its target.
        let caps = [target, 0.5 / t[1].sqrt()];
        let got = cfg().fit(&curve, &t, &prior, &caps).unwrap();
        assert_eq!(got.fit.swap_roots[0], [target / 2., 0.]);
        assert_eq!(got.fit.swap_roots[1], [0., 0.5]);
        assert_eq!(got.fit.caplet_vols, caps);
    }
}
