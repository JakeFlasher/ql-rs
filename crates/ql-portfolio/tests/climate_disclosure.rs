use ql_portfolio::{
    ClimateDisclosureError, ClimateDisclosureExposure, ClimateDisclosureSpec,
    try_evaluate_climate_disclosure,
};

fn exposure(sector: &str, amount: f64) -> ClimateDisclosureExposure {
    ClimateDisclosureExposure {
        sector: sector.into(),
        exposure: amount,
        enterprise_value: Some(200.0),
        scope1_emissions: Some(20.0),
        scope2_emissions: Some(10.0),
        scope3_emissions: Some(30.0),
        revenue: Some(100.0),
        physical_risk_score: 0.4,
        transition_risk_score: 0.6,
    }
}

#[test]
fn computes_financed_emissions_coverage_and_sorted_sectors() {
    let mut uncovered = exposure("utilities", 50.0);
    uncovered.enterprise_value = None;
    uncovered.scope1_emissions = None;
    uncovered.scope2_emissions = None;
    uncovered.scope3_emissions = None;
    uncovered.revenue = None;
    let report = try_evaluate_climate_disclosure(&ClimateDisclosureSpec {
        exposures: vec![exposure("energy", 100.0), uncovered],
    })
    .unwrap();
    assert_eq!(report.total_exposure, 150.0);
    assert_eq!(report.emissions_coverage_ratio, 100.0 / 150.0);
    assert_eq!(report.financed_scope1_emissions, 10.0);
    assert_eq!(report.financed_scope2_emissions, 5.0);
    assert_eq!(report.financed_scope3_emissions, 15.0);
    assert_eq!(report.weighted_average_carbon_intensity, 0.2);
    assert_eq!(report.sectors[0].0, "energy");
    assert_eq!(report.sectors[1].0, "utilities");
    assert_eq!(report.largest_sector_index, 0);
}

#[test]
fn weighted_risk_scores_are_exposure_weighted() {
    let mut low = exposure("a", 25.0);
    low.physical_risk_score = 0.0;
    low.transition_risk_score = 0.2;
    let mut high = exposure("b", 75.0);
    high.physical_risk_score = 1.0;
    high.transition_risk_score = 0.8;
    let report = try_evaluate_climate_disclosure(&ClimateDisclosureSpec {
        exposures: vec![low, high],
    })
    .unwrap();
    assert_eq!(report.weighted_physical_risk, 0.75);
    assert_eq!(report.weighted_transition_risk, 0.65);
}

#[test]
fn rejects_partial_data_and_invalid_scores() {
    let mut partial = exposure("a", 1.0);
    partial.revenue = None;
    assert_eq!(
        try_evaluate_climate_disclosure(&ClimateDisclosureSpec {
            exposures: vec![partial],
        }),
        Err(ClimateDisclosureError::IncompleteEmissionsData)
    );
    let mut invalid = exposure("a", 1.0);
    invalid.transition_risk_score = 1.1;
    assert_eq!(
        try_evaluate_climate_disclosure(&ClimateDisclosureSpec {
            exposures: vec![invalid],
        }),
        Err(ClimateDisclosureError::InvalidRiskScore(
            "transition_risk_score"
        ))
    );
}

#[test]
fn disclosure_is_invariant_to_finite_changes_of_units() {
    for e in [f64::from_bits(1), 1e-310, 1., 1e308] {
        let mut row = exposure("a", e);
        row.enterprise_value = Some(e);
        row.revenue = Some(3.);
        row.scope1_emissions = Some(2.);
        row.scope2_emissions = Some(1.);
        row.physical_risk_score = 0.75;
        let r = try_evaluate_climate_disclosure(&ClimateDisclosureSpec {
            exposures: vec![exposure("empty", 0.), row],
        })
        .unwrap();
        assert_eq!(r.sectors[1].1.physical_risk, 0.);
        assert_eq!(r.sectors[0].1.physical_risk, 0.75);
        assert_eq!(r.weighted_physical_risk, 0.75);
        assert_eq!(r.weighted_average_carbon_intensity, 1.);
        assert_eq!(r.financed_emissions, 33.);
    }
    let mut row = exposure("s", 1e-200);
    row.enterprise_value = Some(1e200);
    row.revenue = Some(1e308);
    row.scope1_emissions = Some(1e308);
    row.scope2_emissions = Some(1e308);
    let r = try_evaluate_climate_disclosure(&ClimateDisclosureSpec {
        exposures: vec![row],
    })
    .unwrap();
    assert_eq!(r.weighted_average_carbon_intensity, 2.);
    assert!((r.financed_emissions / 2e-92 - 1.).abs() < 1e-15);
}

#[test]
fn intensity_and_attribution_retain_cross_derivatives_over_wide_units() {
    use ql_ad::Dual2;
    type D = Dual2<2>;
    let scale = D::from_value(1e-300);
    let r = try_evaluate_climate_disclosure(&ClimateDisclosureSpec {
        exposures: vec![ClimateDisclosureExposure {
            sector: "a".into(),
            exposure: scale,
            enterprise_value: Some(D::from_value(1e100)),
            scope1_emissions: Some(D::variable(2., 0) * 1e-300),
            scope2_emissions: Some(D::from_value(0.)),
            scope3_emissions: Some(D::variable(3., 0) * 1e100),
            revenue: Some(D::variable(2., 1) * 1e-300),
            physical_risk_score: D::from_value(1.),
            transition_risk_score: D::from_value(1.),
        }],
    })
    .unwrap();
    let w = r.weighted_average_carbon_intensity;
    assert!((w.val - 1.).abs() < 1e-15);
    assert!((w.d1[0] - 0.5).abs() < 1e-15);
    assert!((w.d1[1] + 0.5).abs() < 1e-15);
    assert!((w.d2[0][1] + 0.25).abs() < 1e-15);
    assert!((w.d2[1][1] - 0.5).abs() < 1e-15);
    assert!((r.financed_scope3_emissions.d1[0] / 1e-300 - 1.).abs() < 1e-15);
}

fn covered<T: ql_ad::Real>(
    amount: T,
    scope1: T,
    revenue: T,
    score: T,
) -> ClimateDisclosureExposure<T> {
    ClimateDisclosureExposure {
        sector: "A".into(),
        exposure: amount,
        enterprise_value: Some(T::from_f64(150.)),
        scope1_emissions: Some(scope1),
        scope2_emissions: Some(T::one()),
        scope3_emissions: Some(T::from_f64(4.)),
        revenue: Some(revenue),
        physical_risk_score: score,
        transition_risk_score: T::from_f64(0.3),
    }
}

#[test]
fn homogeneous_scores_cancel_exposure_risk_but_keep_mixed_derivatives() {
    use ql_ad::Dual2;
    type D = Dual2<2>;
    let c = D::from_value;
    for (unit, other) in [(1e-10, 0.), (1e-10, 3.), (1e-200, 3.), (1e-310, 0.)] {
        let mut exposures = vec![covered(
            D::variable(unit, 0),
            D::variable(2., 1),
            c(7.),
            D::variable(0.7, 1),
        )];
        if other > 0. {
            exposures.push(covered(c(other * unit), c(2.), c(7.), c(0.7)));
        }
        let report = try_evaluate_climate_disclosure(&ClimateDisclosureSpec { exposures }).unwrap();
        let sector = report.sectors[0].1;
        let weight = 1. / (1. + other);
        for (x, value, sensitivity) in [
            (report.weighted_physical_risk, 0.7, 1.),
            (report.weighted_transition_risk, 0.3, 0.),
            (sector.physical_risk, 0.7, 1.),
            (sector.transition_risk, 0.3, 0.),
            (report.weighted_average_carbon_intensity, 3. / 7., 1. / 7.),
        ] {
            assert_eq!(x.val, value);
            assert_eq!(x.d1[0], 0.);
            assert_eq!(x.d2[0][0], 0.);
            assert!((x.d1[1] - weight * sensitivity).abs() < 1e-15);
            let mixed = weight * (1. - weight) * sensitivity;
            if mixed == 0. {
                assert_eq!(x.d2[0][1], 0.);
            } else {
                assert!((x.d2[0][1] * unit - mixed).abs() < 1e-15);
            }
        }
    }
}

#[test]
fn nested_revenue_risk_is_independent_of_exposure_units() {
    use ql_ad::{Dual2, Jet1, Real};
    type J = Jet1<Dual2<1>>;
    let c = J::from_f64;
    let revenue = J::variable(Dual2::variable(2., 0));
    for e in [1., 1e-100, 1e-310] {
        let report = try_evaluate_climate_disclosure(&ClimateDisclosureSpec {
            exposures: vec![covered(c(e), c(2.), revenue, c(0.7))],
        })
        .unwrap();
        // Intensity is 3/R, with third derivative -18/R^4.
        let w = report.weighted_average_carbon_intensity;
        assert_eq!(w.v.val, 1.5);
        assert_eq!(w.dv.val, -0.75);
        assert_eq!(w.dv.d1[0], 0.75);
        assert_eq!(w.dv.d2[0][0], -1.125);
    }
}

#[test]
fn subnormal_contributions_reach_the_sector_and_portfolio_totals() {
    let unit = f64::from_bits(1);
    let mut row = exposure("A", unit);
    row.enterprise_value = Some(1.);
    row.scope1_emissions = Some(0.25);
    row.scope2_emissions = Some(0.25);
    row.scope3_emissions = Some(0.25);
    row.physical_risk_score = unit;
    let mut exposures = vec![row; 4];
    exposures[3].physical_risk_score = 0.;
    let report = try_evaluate_climate_disclosure(&ClimateDisclosureSpec { exposures }).unwrap();
    let sector = report.sectors[0].1;
    assert_eq!(report.financed_scope1_emissions, unit);
    assert_eq!(report.financed_scope2_emissions, unit);
    assert_eq!(report.financed_scope3_emissions, unit);
    assert_eq!(report.financed_emissions, 3. * unit);
    assert_eq!(sector.financed_emissions, 3. * unit);
    assert_eq!(report.weighted_physical_risk, unit);
    assert_eq!(sector.physical_risk, unit);
}

#[test]
fn forward_seeds_do_not_reverse_the_intensity_sensitivity() {
    use ql_ad::Dual;
    type D = Dual<1>;
    let c = D::from_value;
    for (seed, s) in [(0., 1.), (1., 1.), (1e-300, 1e-40), (1e300, 1e40)] {
        let amount = D::variable(0., 0) * seed + 1.;
        let mut row = covered(amount, c(s), c(s), c(0.7));
        row.enterprise_value = Some(c(s));
        row.scope2_emissions = Some(c(0.));
        row.scope3_emissions = Some(c(0.));
        let uncovered = ClimateDisclosureExposure {
            exposure: c(1.),
            enterprise_value: None,
            revenue: None,
            scope1_emissions: None,
            scope2_emissions: None,
            scope3_emissions: None,
            ..row.clone()
        };
        let report = try_evaluate_climate_disclosure(&ClimateDisclosureSpec {
            exposures: vec![row, uncovered],
        })
        .unwrap();
        // Intensity equals amount / (1 + amount), exactly the coverage.
        let w = report.weighted_average_carbon_intensity;
        assert_eq!(w.val, 0.5);
        assert_eq!(w.d, report.emissions_coverage_ratio.d);
        assert_eq!(w.d[0], seed / 4.);
        assert_eq!(report.financed_emissions.d[0], seed);
    }
}
#[test]
fn proportional_exposures_preserve_mixed_scores_coverage_and_real_emissions_risk() {
    use ql_ad::Dual2;
    type D = Dual2<2>;
    let c = D::from_value;
    for unit in [1., 1e-10, 1e-80, 1e-300] {
        let x = D::variable(unit, 0);
        let score = D::variable(0.2, 1);
        let a = covered(x, score, c(1.), score);
        let mut b = covered(x * 2., c(0.7), c(1.), c(0.7));
        b.sector = "B".into();
        for mut rows in [vec![a.clone(), b.clone()], vec![b.clone(), a.clone()]] {
            let r = try_evaluate_climate_disclosure(&ClimateDisclosureSpec {
                exposures: rows.clone(),
            })
            .unwrap();
            assert_eq!(r.sectors[r.largest_sector_index].0, "B");
            for (metric, value) in [
                (r.weighted_physical_risk, 1.6 / 3.),
                (r.weighted_average_carbon_intensity, 4.6 / 3.),
            ] {
                assert!((metric.val - value).abs() < 1e-15);
                assert_eq!(metric.d1[0], 0.);
                assert_eq!(metric.d2[0], [0., 0.]);
                assert!((metric.d1[1] - 1. / 3.).abs() < 1e-15);
            }
            // Financed emissions still depend on dollar amounts.
            assert!((r.financed_scope1_emissions.d1[0] - 1.6 / 150.).abs() < 1e-16);
            assert!((r.financed_scope1_emissions.d2[0][1] - 1. / 150.).abs() < 1e-16);
            let uncovered = rows.iter_mut().find(|row| row.sector == "B").unwrap();
            uncovered.enterprise_value = None;
            uncovered.scope1_emissions = None;
            uncovered.scope2_emissions = None;
            uncovered.scope3_emissions = None;
            uncovered.revenue = None;
            let r = try_evaluate_climate_disclosure(&ClimateDisclosureSpec { exposures: rows })
                .unwrap();
            for w in [r.emissions_coverage_ratio, r.sectors[0].1.exposure_share] {
                assert!((w.val - 1. / 3.).abs() < 1e-15);
                assert_eq!(w.d1, [0.; 2]);
                assert_eq!(w.d2, [[0.; 2]; 2]);
            }
        }
    }
}

#[test]
fn common_scale_cancels_but_relative_amount_moves_sector_and_portfolio_risk() {
    use ql_ad::Dual2;
    type D = Dual2<2>;
    let c = D::from_value;
    let x = D::variable(1e-10, 0);
    let z = D::variable(2., 1);
    let r = try_evaluate_climate_disclosure(&ClimateDisclosureSpec {
        exposures: vec![
            covered(x, c(0.), c(1.), c(0.)),
            covered(x * z, c(1.), c(1.), c(1.)),
        ],
    })
    .unwrap();
    // Weighted risk is z/(1+z) for every positive common scale x.
    for w in [r.weighted_physical_risk, r.sectors[0].1.physical_risk] {
        assert!((w.val - 2. / 3.).abs() < 1e-15);
        assert_eq!(w.d1[0], 0.);
        assert_eq!(w.d2[0], [0., 0.]);
        assert!((w.d1[1] - 1. / 9.).abs() < 1e-15);
        assert!((w.d2[1][1] + 2. / 27.).abs() < 1e-15);
    }
}

#[test]
fn financed_total_rounds_after_combining_all_scopes() {
    let unit = f64::from_bits(1);
    let mut row = exposure("a", unit);
    row.enterprise_value = Some(3.);
    row.scope1_emissions = Some(1.);
    row.scope2_emissions = Some(1.);
    row.scope3_emissions = Some(1.);
    let r = try_evaluate_climate_disclosure(&ClimateDisclosureSpec {
        exposures: vec![row],
    })
    .unwrap();
    assert_eq!(r.financed_emissions, unit);
    assert_eq!(r.sectors[0].1.financed_emissions, unit);
}

#[test]
fn proportional_emissions_and_revenue_leave_intensity_independent_of_reporting_unit() {
    use ql_ad::{Dual2, Jet1, Real};
    type J = Jet1<Dual2<1>>;
    let c = J::from_f64;
    for unit in [1., 1e-10, 1e-80, 1e-300, 1e100] {
        let x = J::variable(Dual2::variable(unit, 0));
        let mut a = covered(c(0.3), x * 2., x, c(0.2));
        let mut b = covered(c(0.6), x, x, c(0.7));
        a.scope2_emissions = Some(c(0.));
        b.scope2_emissions = Some(c(0.));
        let r = try_evaluate_climate_disclosure(&ClimateDisclosureSpec {
            exposures: vec![a, b],
        })
        .unwrap();
        let w = r.weighted_average_carbon_intensity;
        assert!((w.val() - 4. / 3.).abs() < 1e-15);
        assert_eq!(w.dv.val, 0.);
        assert_eq!(w.dv.d1[0], 0.);
        assert_eq!(w.dv.d2[0][0], 0.);
        assert!((r.financed_scope1_emissions.dv.val - 1.2 / 150.).abs() < 1e-15);
    }
}

#[test]
fn disclosure_reverse_risk_ignores_common_scale_and_preserves_a_failed_callers_tape() {
    use ql_ad::{Real, TapeScope, TapeVar};
    let c = TapeVar::<f64>::from_f64;
    let guard = TapeScope::guard_with_hessian();
    let [unit, relative] = TapeScope::with_active(|t| [1e-80, 2.].map(|v| t.input(v)));
    let mut spec = ClimateDisclosureSpec {
        exposures: vec![
            covered(unit, c(0.), c(1.), c(0.)),
            covered(unit * relative, c(1.), c(1.), c(1.)),
        ],
    };
    let w = try_evaluate_climate_disclosure(&spec)
        .unwrap()
        .weighted_physical_risk;
    spec.exposures[1].enterprise_value = Some(c(1e-300));
    spec.exposures[1].scope1_emissions = Some(c(1e300));
    let before = TapeScope::with_active(|t| t.ops.len());
    assert_eq!(
        try_evaluate_climate_disclosure(&spec),
        Err(ClimateDisclosureError::NonFiniteResult)
    );
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), before);
    let tape = guard.stop().unwrap();
    let (_, gradient, hessian) = tape.value_grad_and_hessian(&w, &[unit, relative]);
    assert_eq!(gradient[0], 0.);
    assert_eq!(hessian[0], [0., 0.]);
    assert!((gradient[1] - 1. / 9.).abs() < 1e-15);
    assert!((hessian[1][1] + 2. / 27.).abs() < 1e-15);
}

#[test]
fn proportional_changes_in_one_sector_keep_its_score_and_move_the_portfolio() {
    use ql_ad::Dual2;
    type D = Dual2<1>;
    let c = D::from_value;
    for unit in [1e-10, 1e-80, 1e-300] {
        let x = D::variable(unit, 0);
        let mut other = covered(c(1.), c(0.), c(1.), c(0.3));
        other.sector = "B".into();
        let data = ClimateDisclosureSpec {
            exposures: vec![
                covered(x, c(0.), c(1.), c(0.2)),
                covered(x * 2., c(0.), c(1.), c(0.7)),
                other,
            ],
        };
        let r = try_evaluate_climate_disclosure(&data).unwrap();
        let local = r.sectors[0].1.physical_risk;
        assert_eq!(local.d1, [0.]);
        assert_eq!(local.d2, [[0.]]);
        // Portfolio risk is (1.6 x + 0.3)/(3 x + 1).
        let d = 3. * unit + 1.;
        let score = r.weighted_physical_risk;
        assert!((score.d1[0] - 0.7 / d.powi(2)).abs() < 1e-14);
        assert!((score.d2[0][0] + 4.2 / d.powi(3)).abs() < 1e-13);
        assert!((r.sectors[0].1.exposure_share.d1[0] - 3. / d.powi(2)).abs() < 1e-14);
    }
}

#[test]
fn tiny_reallocation_keeps_intensity_risk_after_changing_exposure_units() {
    use ql_ad::Dual;
    type D = Dual<1>;
    let c = D::from_value;
    for (unit, seed) in [(1e300, 1e-100), (1e40, 1e-300)] {
        let shift = D::variable(0., 0) * seed;
        let row = |amount, scope| ClimateDisclosureExposure {
            enterprise_value: Some(c(unit)),
            scope2_emissions: Some(c(0.)),
            ..covered(amount, c(scope), c(1.), c(0.4))
        };
        // Portfolio exposure stays at 2*unit. The first issuer's
        // intensity is unit and the second issuer's is zero.
        let report = try_evaluate_climate_disclosure(&ClimateDisclosureSpec {
            exposures: vec![row(shift + unit, unit), row(-shift + unit, 0.)],
        })
        .unwrap();
        let risk = report.weighted_average_carbon_intensity.d[0];
        assert!((risk / seed - 0.5).abs() < 1e-15);
    }
}
