use ql_xva::{
    CvaDependenceBounds, DynamicCreditXvaCalculator, DynamicCreditXvaConfig, DynamicCreditXvaInput,
    HazardIntensityModel, NpvCube, simulate_joint_gaussian_exposure_and_credit,
};

fn cube<const N: usize>(slices: &[[f64; N]]) -> NpvCube {
    let times = (1..=slices.len()).map(|i| i as f64).collect();
    let mut c = NpvCube::try_new(1, times, N).unwrap();
    c.data.copy_from_slice(slices.as_flattened());
    c
}

fn input<'a>(exp: &'a NpvCube, surv: &'a NpvCube, dfs: &'a [f64]) -> DynamicCreditXvaInput<'a> {
    DynamicCreditXvaInput {
        exposure_cube: exp,
        netting_set_idx: 0,
        discount_factors: dfs,
        stochastic_discount_cube: None,
        cpty_survival_cube: surv,
        own_survival_cube: None,
        dim_cube: None,
        funding_borrow_spreads: None,
        funding_lend_spreads: None,
        im_funding_spreads: None,
    }
}

fn calculator(cpty_lgd: f64) -> DynamicCreditXvaCalculator {
    DynamicCreditXvaCalculator::new(DynamicCreditXvaConfig {
        cpty_lgd,
        apply_dim_to_exposure: true,
        ..Default::default()
    })
    .unwrap()
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-10, "{a} vs {b}");
}

fn check_plans<const M: usize>(r: &CvaDependenceBounds, losses: &[[f64; M]]) {
    check_couplings(
        &r.default_time_mass,
        losses,
        [&r.bounds.lower, &r.bounds.upper].map(|plan| (plan.value, plan.coupling.as_slice())),
    );
}

fn check_couplings<const M: usize>(
    buckets: &[f64],
    losses: &[[f64; M]],
    plans: [(f64, &[Vec<f64>]); 2],
) {
    assert_eq!(buckets.len(), M);
    for (price, coupling) in plans {
        assert_eq!(coupling.len(), losses.len());
        let mut cols = [0.0; M];
        let mut value = 0.0;
        for (row, loss) in coupling.iter().zip(losses) {
            assert_eq!(row.len(), M);
            close(row.iter().sum(), 1.0 / losses.len() as f64);
            for (j, &mass) in row.iter().enumerate() {
                assert!(mass >= 0.0);
                cols[j] += mass;
                value += mass * loss[j];
            }
        }
        close(price, value);
        for (actual, &expected) in cols.into_iter().zip(buckets) {
            close(actual, expected);
        }
    }
}

#[test]
fn causal_bounds_tighten_as_less_path_information_is_revealed() {
    let e = cube(&[[1., 1.], [0., 4.]]);
    // The observed assignment knows at date one which path has the later loss.
    let s = cube(&[[0., 1.], [0., 0.25]]);
    let i = input(&e, &s, &[1., 1.]);
    let calc = calculator(1.);
    let free = calc.unilateral_cva_bounds(&i).unwrap();
    close(free.bounds.lower.value, 0.5);
    close(free.bounds.upper.value, 2.);
    close(free.observed_cva, 2.);
    // A common first node leaves 1/4 per path. Of the 3/8 defaulting
    // at date two, between 1/8 and 1/4 can incur the loss of four.
    for (nodes, lo, hi) in [
        ([vec![8, 3], vec![3, 8]], 0.5, 2.),
        ([vec![8, 8], vec![3, 8]], 1., 1.5),
        ([vec![8, 8], vec![3, 3]], 1.25, 1.25),
    ] {
        let r = calc.causal_unilateral_cva_bounds(&i, &nodes).unwrap();
        close(r.lower, lo);
        close(r.upper, hi);
        close(r.independent_cva, 1.25);
        close(r.independent_cva, free.independent_cva);
        assert_eq!(r.default_time_mass, [0.5, 0.375, 0.125]);
        check_couplings(
            &r.default_time_mass,
            &[[1., 0., 0.], [1., 4., 0.]],
            [(r.lower, &r.lower_coupling), (r.upper, &r.upper_coupling)],
        );
        if nodes[0][0] == nodes[0][1] {
            for plan in [&r.lower_coupling, &r.upper_coupling] {
                close(plan[0][0], 0.25);
            }
        }
    }
    for bad in [
        vec![vec![1, 2], vec![7, 7]],
        vec![vec![1, 1], vec![7]],
        vec![vec![1, 1]],
        vec![vec![1, 1]; 3],
    ] {
        assert!(calc.causal_unilateral_cva_bounds(&i, &bad).is_err());
    }
}

#[test]
fn causal_default_mass_is_shared_per_path_within_unequal_nodes() {
    let e = cube(&[[1e200; 4], [1., 1., 1., 2.], [0., 0., 6., 0.]]);
    let s = cube(&[[1.; 4], [0.5; 4], [0.; 4]]);
    let nodes = [vec![7; 4], vec![9, 9, 9, 7], vec![7, 8, 2, 9]];
    let r = calculator(1.)
        .causal_unilateral_cva_bounds(&input(&e, &s, &[1.; 3]), &nodes)
        .unwrap();
    // For singleton mass z at date two, each other path contributes
    // (1/2-z)/3 there. The total loss is 1+3z, with 0 <= z <= 1/4.
    close(r.lower, 1.);
    close(r.upper, 1.75);
    close(r.independent_cva, 1.375);
    assert_eq!(r.default_time_mass, [0., 0.5, 0.5, 0.]);
    for (plan, z) in [(&r.lower_coupling, 0.), (&r.upper_coupling, 0.25)] {
        assert_eq!(plan.len(), 4);
        for (path, row) in plan.iter().enumerate() {
            assert_eq!(row.len(), 4);
            assert_eq!((row[0], row[3]), (0., 0.));
            close(row[1], if path == 3 { z } else { (0.5 - z) / 3. });
            close(row[1] + row[2], 0.25);
        }
    }
}

#[test]
fn causal_fixed_node_loss_does_not_mask_later_choices() {
    let d = 2_f64.powi(-40);
    let e = cube(&[[0., 0., 0., 4. / d], [1., 1., 7., 7.]]);
    let s = cube(&[[1. - d; 4], [0.5; 4]]);
    let nodes = [vec![0; 4], vec![0, 0, 1, 1]];
    let r = calculator(1.)
        .causal_unilateral_cva_bounds(&input(&e, &s, &[1.; 2]), &nodes)
        .unwrap();
    // The common node costs exactly one. All later defaults fit in either half.
    let q = 0.5 - d;
    assert_eq!((r.lower, r.upper), (1. + q, 1. + 7. * q));
    for plan in [&r.lower_coupling, &r.upper_coupling] {
        for row in plan {
            close(row[0] / d, 0.25);
        }
    }
}

#[test]
fn causal_rare_middle_loss_preserves_later_choices_in_both_path_orders() {
    let d = 2_f64.powi(-40);
    let s = cube(&[[0.75; 2], [0.75 - d; 2], [0.5; 2]]);
    for order in [[0, 1], [1, 0]] {
        let e = cube(&[
            [0.; 2],
            order.map(|i| [1. / d, 7. / d][i]),
            order.map(|i| [1., 5.][i]),
        ]);
        let nodes = [vec![0, 0], order.to_vec(), order.to_vec()];
        let r = calculator(1.)
            .causal_unilateral_cva_bounds(&input(&e, &s, &[1.; 3]), &nodes)
            .unwrap();
        // Either branch has 3/8 left after the common node. All 1/4 of
        // subsequent defaults can go to the cheaper or the dearer branch.
        let q = 0.25 - d;
        close(r.lower, 1. + q);
        close(r.upper, 7. + 5. * q);
    }
}

#[test]
fn causal_tiny_survival_is_shared_before_the_terminal_split() {
    let d = 2_f64.powi(-50);
    let e = cube(&[[0.; 4], [1., 7., 2., 10.]]);
    let s = cube(&[[d; 4], [0.; 4]]);
    let nodes = [vec![0, 0, 1, 1], vec![0, 1, 2, 3]];
    let r = calculator(1.)
        .causal_unilateral_cva_bounds(&input(&e, &s, &[1.; 2]), &nodes)
        .unwrap();
    // All survivors default at date two. Each pair pays its mean loss, 4 or 6.
    close(r.lower / d, 4.);
    close(r.upper / d, 6.);
    for (plan, pair) in [(&r.lower_coupling, 0), (&r.upper_coupling, 1)] {
        for (i, row) in plan.iter().enumerate() {
            let share = if i / 2 == pair { 0.5 } else { 0. };
            close((0.25 - row[0]) / d, share);
            close(row[1] / d, share);
            assert_eq!(row[2], 0.);
        }
    }
}

#[test]
fn one_path_cannot_be_used_for_default_twice() {
    let e = cube(&[[10., 8., 0.], [9., 0., 1.]]);
    let s = cube(&[[0., 1., 1.], [0., 0., 1.]]);
    let r = calculator(1.)
        .unilateral_cva_bounds(&input(&e, &s, &[1., 1.]))
        .unwrap();
    // With equal path and bucket masses the vertices are permutations.
    let loss = [[10., 9., 0.], [8., 0., 0.], [0., 1., 0.]];
    let mut totals = Vec::new();
    for i in 0..3 {
        for j in 0..3 {
            if i != j {
                totals.push((loss[i][0] + loss[j][1]) / 3.);
            }
        }
    }
    totals.sort_by(f64::total_cmp);
    close(r.bounds.lower.value, totals[0]);
    close(r.bounds.upper.value, totals[5]);
    close(r.observed_cva, 10. / 3.);
    close(r.independent_cva, 28. / 9.);
    check_plans(&r, &loss);
}

#[test]
fn fractional_tail_and_discount_scaling() {
    let s = cube(&[[0.625; 4]]);
    for a in [1e-120, 1., 1e120] {
        let e = cube(&[[-a, 2. * a, 4. * a, 10. * a]]);
        let i = input(&e, &s, &[0.5]);
        let r = calculator(1.).unilateral_cva_bounds(&i).unwrap();
        // Allocate one whole path and half the next to the 37.5% default bucket.
        close(r.bounds.lower.value / a, 0.125);
        close(r.bounds.upper.value / a, 1.5);
        close(r.observed_cva / a, 0.75);
        close(r.independent_cva / a, 0.75);
        let b = calculator(1.).unilateral_cva_enclosure(&i, 2).unwrap();
        close(b.lower_inner / a, 0.1875);
        close(b.upper_inner / a, 1.3125);
        assert!(b.lower_outer / a <= 0.125 && b.upper_outer / a >= 1.5);
    }
}

#[test]
fn rare_default_preserves_both_positive_tail_losses() {
    let e = cube(&[[1., 2., 4., 10.]]);
    let survival = 1. - 1e-12;
    let s = cube(&[[survival; 4]]);
    let i = input(&e, &s, &[1.]);
    let r = calculator(1.).unilateral_cva_bounds(&i).unwrap();
    let pd = 1. - survival;
    close(r.bounds.lower.value / pd, 1.);
    close(r.bounds.upper.value / pd, 10.);
    let causal = calculator(1.)
        .causal_unilateral_cva_bounds(&i, &[vec![0, 0, 1, 1]])
        .unwrap();
    close(causal.lower / pd, 1.5);
    close(causal.upper / pd, 7.);
    let b = calculator(1.).unilateral_cva_enclosure(&i, 4).unwrap();
    close(b.lower_outer / pd, 1.);
    close(b.upper_outer / pd, 10.);
}

#[test]
fn conditional_law_matches_unilateral_component_with_pathwise_discount_and_dim() {
    let mut e = cube(&[[10., 3.], [2., 12.]]);
    e.n_netting_sets = 2;
    e.data.splice(0..0, [100.; 4]);
    let s = cube(&[[0.8, 0.6], [0.4, 0.4]]);
    let own = cube(&[[0., 0.], [0., 0.]]);
    let dim = cube(&[[2., 1.], [4., 2.]]);
    let df = cube(&[[0.75, 0.5], [0.5, 0.9]]);
    let i = DynamicCreditXvaInput {
        netting_set_idx: 1,
        stochastic_discount_cube: Some(&df),
        own_survival_cube: Some(&own),
        dim_cube: Some(&dim),
        ..input(&e, &s, &[])
    };
    let calc = calculator(0.5);
    let r = calc.unilateral_cva_bounds(&i).unwrap();
    let report = calc.calculate(&i).unwrap();
    close(r.observed_cva, report.unilateral_cva);
    close(r.observed_cva, 0.85);
    close(r.independent_cva, 1.2);
    close(r.bounds.lower.value, 0.15);
    close(r.bounds.upper.value, 2.25);
    check_plans(&r, &[[3., 0., 0.], [0.5, 4.5, 0.]]);
}

#[test]
fn degenerate_laws_and_inactive_buckets() {
    for (lgd, surv, loss, expected) in [
        (1., 1., [1., 4.], 0.),
        (1., 0., [1., 4.], 2.5),
        (0., 0.5, [1., 4.], 0.),
        (1., 0.5, [4., 4.], 2.),
    ] {
        let e = cube(&[[1e200; 2], loss]);
        let s = cube(&[[1.; 2], [surv; 2]]);
        let r = calculator(lgd)
            .unilateral_cva_bounds(&input(&e, &s, &[1., 1.]))
            .unwrap();
        close(r.bounds.lower.value, expected);
        close(r.bounds.upper.value, expected);
        check_plans(&r, &loss.map(|x| [0., lgd * x, 0.]));
    }
    let e = cube(&[[8.], [10.]]);
    let s = cube(&[[0.75], [0.25]]);
    let r = calculator(1.)
        .unilateral_cva_bounds(&input(&e, &s, &[1., 1.]))
        .unwrap();
    close(r.bounds.lower.value, 7.);
    close(r.bounds.upper.value, 7.);
}

#[test]
fn repeated_probabilities_keep_unit_mass_on_large_cubes() {
    let mut e = NpvCube::new(1, vec![1.], 120_000);
    e.data.fill(4.);
    let mut s = e.clone();
    s.data.fill(0.9);
    let b = calculator(1.)
        .unilateral_cva_enclosure(&input(&e, &s, &[1.]), 16)
        .unwrap();
    close(b.lower_outer, 0.4);
    close(b.upper_outer, 0.4);
    assert!((b.observed_cva - 0.4).abs() < 1e-15);
    assert!((b.independent_cva - 0.4).abs() < 1e-15);
}

#[test]
fn reject_invalid_conditional_mass_even_when_the_average_curve_is_valid() {
    let calc = calculator(1.);
    let e = cube(&[[10., 1.], [1., 3.]]);
    for (a, b) in [
        (1. + 1e-13, 0.8),
        (0.6, 0.6 + 1e-13),
        (0.6, -0.01),
        (0.6, f64::NAN),
    ] {
        let s = cube(&[[a, 0.7], [b, 0.4]]);
        assert!(
            calc.unilateral_cva_bounds(&input(&e, &s, &[1., 1.]))
                .is_err()
        );
    }
    let mut e = e;
    let mut s = cube(&[[0.9, 0.8], [0.7, 0.6]]);
    e.times[0] = 0.;
    s.times[0] = 0.;
    assert!(
        calc.unilateral_cva_bounds(&input(&e, &s, &[1., 1.]))
            .is_err()
    );
    s.data[0..2].fill(1.);
    let mut i = input(&e, &s, &[1., 1.]);
    i.discount_factors = &[1., f64::MAX];
    assert!(calc.unilateral_cva_bounds(&i).is_err());
    i.discount_factors = &[1.];
    assert!(calc.unilateral_cva_bounds(&i).is_err());
}

#[test]
fn grouped_enclosures_cover_full_grid_on_joint_credit_paths() {
    let model = HazardIntensityModel::CirPlusPlus {
        initial_y: 0.015,
        kappa: 0.4,
        theta: 0.025,
        sigma: 0.14,
        deterministic_shift: vec![0.005; 6],
    };
    let times = [0.25, 0.5, 0.75, 1., 1.5, 2.];
    let calc = calculator(0.6);
    for n in [19, 4096] {
        let sim = simulate_joint_gaussian_exposure_and_credit(
            &times,
            1.5,
            1.,
            Some(3.),
            &model,
            0.8,
            None,
            n,
            4,
            786,
        )
        .unwrap();
        let i = input(&sim.exposure_cube, &sim.cpty_hazard.survival_cube, &[1.; 6]);
        let report = calc.calculate(&i).unwrap();
        let b = calc.unilateral_cva_enclosure(&i, 8).unwrap();
        close(b.observed_cva, report.unilateral_cva);
        close(b.independent_cva, report.independent_cva);
        assert!(b.upper_inner > b.lower_inner);
        if n == 19 {
            let exact = calc.unilateral_cva_bounds(&i).unwrap().bounds;
            for g in [1, 3, 8, 19, 25] {
                let b = calc.unilateral_cva_enclosure(&i, g).unwrap();
                let tol = b.numerical_tolerance;
                assert!(b.lower_outer <= exact.lower.value + tol);
                assert!(b.lower_inner >= exact.lower.value - tol);
                assert!(b.upper_inner <= exact.upper.value + tol);
                assert!(b.upper_outer >= exact.upper.value - tol);
                if g >= n {
                    assert!(b.lower_inner - b.lower_outer <= tol);
                    assert!(b.upper_outer - b.upper_inner <= tol);
                }
            }
            assert!(calc.unilateral_cva_enclosure(&i, 0).is_err());
        }
    }
}

#[test]
fn tempered_logistic_law_and_cva_are_scale_invariant() {
    // Equal row and column masses force a symmetric 2×2 table. Its odds
    // ratio is exp(theta * loss), hence the half-logit in the conditional law.
    let s = cube(&[[0.5, 0.5]]);
    let calc = calculator(1.);
    for scale in [1e-120, 1., 1e120] {
        let e = cube(&[[0., 2. * scale]]);
        let i = input(&e, &s, &[1.]);
        for tilt in [-3.0_f64, 0., 1., 3., 400.] {
            let r = calc.tempered_unilateral_cva(&i, tilt / scale, 100).unwrap();
            let d = 1. / (1. + (-tilt).exp());
            close(r.cva / scale, d);
            close(r.independent_cva / scale, 0.5);
            close(r.coupling[1][0], 0.5 * d);
            close(r.coupling[0][0], 0.5 * (1. - d));
            let entropy = [d, 1. - d]
                .into_iter()
                .filter(|&x| x > 0.)
                .map(|x| x * (2. * x).ln())
                .sum();
            close(r.kl_to_independence, entropy);
            assert!(r.max_relative_marginal_error <= 1e-12);
            if tilt == 0. {
                assert_eq!(r.iterations, 0);
                assert_eq!(r.cva, r.independent_cva);
                assert_eq!(r.kl_to_independence, 0.);
            }
        }
    }
}

#[test]
fn tempered_cva_varies_monotonically_inside_the_transport_bounds() {
    let e = cube(&[[10., 8., 0.], [9., 0., 1.]]);
    let s = cube(&[[0.9, 0.6, 0.75], [0.4, 0.4, 0.55]]);
    let i = input(&e, &s, &[1., 0.95]);
    let calc = calculator(0.6);
    let exact = calc.unilateral_cva_bounds(&i).unwrap();
    let mut previous = exact.bounds.lower.value;
    for theta in [-1., -0.1, 0., 0.1, 1.] {
        let r = calc.tempered_unilateral_cva(&i, theta, 1000).unwrap();
        assert!(r.cva > previous && r.cva < exact.bounds.upper.value);
        previous = r.cva;
        for row in &r.coupling {
            close(row.iter().sum(), 1. / 3.);
        }
        for (j, &expected) in exact.default_time_mass.iter().enumerate() {
            close(r.coupling.iter().map(|row| row[j]).sum(), expected);
        }
    }
    for (theta, n) in [(1., 0), (1., 1), (f64::NAN, 10), (f64::MAX, 10)] {
        assert!(calc.tempered_unilateral_cva(&i, theta, n).is_err());
    }
}

#[test]
fn tempered_cva_preserves_inactive_and_rare_buckets() {
    let e = cube(&[[1e200; 2], [1., 2.]]);
    let calc = calculator(1.);
    for survival in [1., 1. - 1e-12, 0.] {
        let s = cube(&[[1.; 2], [survival; 2]]);
        let i = input(&e, &s, &[1., 1.]);
        let r = calc.tempered_unilateral_cva(&i, 1., 100).unwrap();
        assert!(r.coupling.iter().all(|row| row[0] == 0.));
        if survival > 0. && survival < 1. {
            let pd = 1. - survival;
            close((r.coupling[0][1] + r.coupling[1][1]) / pd, 1.);
            assert!(r.cva > 1.5 * pd && r.kl_to_independence > 0.);
        } else {
            assert_eq!(r.cva, r.independent_cva);
            assert_eq!(r.kl_to_independence, 0.);
        }
    }
    // A fixed loss in the second bucket cannot change the optimal coupling.
    let e = cube(&[[0., 2.], [1e30; 2]]);
    let s = cube(&[[0.5; 2], [0.; 2]]);
    let r = calc
        .tempered_unilateral_cva(&input(&e, &s, &[1., 1.]), 1., 10)
        .unwrap();
    close(r.coupling[1][0], 0.5 / (1. + (-1_f64).exp()));
}
