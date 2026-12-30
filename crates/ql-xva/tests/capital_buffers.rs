use ql_xva::{CapitalBufferError, CapitalBufferSpec, try_evaluate_capital_buffers};

fn spec() -> CapitalBufferSpec {
    CapitalBufferSpec {
        cet1_capital: 7.0,
        tier1_capital: 8.0,
        total_capital: 10.0,
        risk_weighted_assets: 100.0,
        leverage_exposure: 250.0,
        distributable_earnings: 4.0,
        ..CapitalBufferSpec::default()
    }
}

#[test]
fn basel_ccob_quartiles_and_distribution_cap() {
    let report = try_evaluate_capital_buffers(&spec()).unwrap();
    assert_eq!(report.cet1_ratio, 0.07);
    assert_eq!(report.bank_specific_buffer, 0.025);
    assert_eq!(report.conservation_ratio, 0.4);
    assert!((report.maximum_distribution_ratio - 0.6).abs() < 1e-12);
    assert!((report.maximum_distribution - 2.4).abs() < 1e-12);
    assert!(!report.minimum_capital_breached);
    // Both Tier 1 and total capital leave just 2% of RWA for the buffer.
    assert!(report.cet1_buffer_breached);
    assert!((report.cet1_shortfall - 0.005).abs() < 1e-15);
}

#[test]
fn cet1_used_to_meet_other_minima_is_unavailable_for_the_buffer() {
    let mut s = spec();
    s.cet1_capital = 7.0000001;
    assert_eq!(
        try_evaluate_capital_buffers(&s).unwrap().conservation_ratio,
        0.4
    );

    // RBC30.4 example with no AT1 or Tier 2.
    s.cet1_capital = 8.;
    s.total_capital = 8.;
    let r = try_evaluate_capital_buffers(&s).unwrap();
    assert_eq!(r.cet1_ratio, 0.08);
    assert!(!r.minimum_capital_breached);
    assert!(r.cet1_buffer_breached);
    assert!((r.cet1_shortfall - 0.025).abs() < 1e-15);
    assert_eq!(r.conservation_ratio, 1.);
    assert_eq!(r.maximum_distribution, 0.);
}

#[test]
fn quartile_boundaries_are_inclusive_only_from_below() {
    // Set the relevant denominator to one so both adjacent floats reach
    // the comparison unchanged. Earlier tiers never bind in later columns.
    let rows: [([f64; 4], f64, f64); 5] = [
        ([0.045, 0.06, 0.08, 0.03], 1., 1.),
        ([0.05125, 0.06625, 0.08625, 0.03125], 1., 0.8),
        ([0.0575, 0.0725, 0.0925, 0.0325], 0.8, 0.6),
        ([0.06375, 0.07875, 0.09875, 0.03375], 0.6, 0.4),
        ([0.07, 0.085, 0.105, 0.035], 0.4, 0.),
    ];
    for (limits, at, above) in rows {
        for (binding, limit) in limits.into_iter().enumerate() {
            for (ratio, expected) in [
                (limit.next_down(), at),
                (limit, at),
                (limit.next_up(), above),
            ] {
                let mut s = CapitalBufferSpec {
                    cet1_capital: ratio,
                    tier1_capital: if binding == 0 { 0.09 } else { ratio },
                    total_capital: if binding == 2 { ratio } else { 0.11 },
                    risk_weighted_assets: 1.,
                    leverage_exposure: 1.,
                    ..spec()
                };
                if binding == 3 {
                    // LEV40.5 first G-SIB bucket with ample risk-based capital.
                    s.risk_weighted_assets = 0.20;
                    s.gsib_buffer = 0.01;
                }
                let r = try_evaluate_capital_buffers(&s).unwrap();
                assert_eq!(
                    r.conservation_ratio, expected,
                    "constraint {binding} at {ratio:?}"
                );
                assert_eq!(
                    r.maximum_distribution,
                    s.distributable_earnings * (1. - expected)
                );
                assert_eq!(r.minimum_capital_breached, ratio < rows[0].0[binding]);
                let breach = ratio < rows[4].0[binding];
                assert_eq!(r.cet1_buffer_breached, binding != 3 && breach);
                assert_eq!(r.leverage_buffer_breached, binding == 3 && breach);
                assert_eq!(r.cet1_buffer_breached, r.cet1_shortfall > 0.);
                assert_eq!(r.leverage_buffer_breached, r.leverage_shortfall > 0.);
            }
        }
    }
}

#[test]
fn gsib_and_dsib_surcharges_on_the_same_group_do_not_stack() {
    for (gsib, dsib, required) in [(0.01, 0.02, 0.02), (0.02, 0.01, 0.02), (0.01, 0.01, 0.01)] {
        let r = try_evaluate_capital_buffers(&CapitalBufferSpec {
            gsib_buffer: gsib,
            dsib_buffer: dsib,
            ..spec()
        })
        .unwrap();
        assert_eq!(r.bank_specific_buffer, 0.025 + required);
        assert!((r.cet1_buffer_requirement - 0.07 - required).abs() < 1e-15);
        assert!((r.leverage_buffer_requirement - 0.03 - 0.5 * gsib).abs() < 1e-15);
    }
}

#[test]
fn gsib_and_countercyclical_risk_quartiles_match_published_tables() {
    // LEV40.5 first G-SIB bucket and RBC30.18 full countercyclical buffer.
    for (gsib, countercyclical, limits) in [
        (0.01, 0., [0.05375_f64, 0.0625, 0.07125, 0.08]),
        (0., 0.025, [0.0575, 0.07, 0.0825, 0.095]),
        (0.02, 0.025, [0.0625, 0.08, 0.0975, 0.115]),
        // A bank-specific CCyB can be a fractional basis point (RBC30.13).
        (0., 0.00001, [0.0512525, 0.057505, 0.0637575, 0.07001]),
    ] {
        let ratios = [1., 0.8, 0.6, 0.4, 0.];
        for (i, limit) in limits.into_iter().enumerate() {
            for cet1 in [limit.next_down(), limit, limit.next_up()] {
                let r = try_evaluate_capital_buffers(&CapitalBufferSpec {
                    cet1_capital: cet1,
                    tier1_capital: 0.14,
                    total_capital: 0.16,
                    risk_weighted_assets: 1.,
                    leverage_exposure: 1.,
                    gsib_buffer: gsib,
                    countercyclical_buffer: countercyclical,
                    ..spec()
                })
                .unwrap();
                assert_eq!(r.conservation_ratio, ratios[i + usize::from(cet1 > limit)]);
                assert_eq!(r.cet1_buffer_breached, cet1 < limits[3]);
            }
        }
    }
}

#[test]
fn exposure_weighted_buffer_quartiles_round_only_after_addition() {
    // One third of the book is subject to a 2.5% countercyclical rate.
    // The first CET1 endpoint is 4.5% + (2.5% + 2.5% / 3) / 4 = 4/75.
    let cut = 4_f64 / 75.;
    for cet1 in [cut.next_down(), cut, cut.next_up()] {
        let r = try_evaluate_capital_buffers(&CapitalBufferSpec {
            cet1_capital: cet1,
            tier1_capital: 0.15,
            total_capital: 0.25,
            risk_weighted_assets: 1.,
            leverage_exposure: 1.,
            countercyclical_buffer: 0.025 / 3.,
            ..spec()
        })
        .unwrap();
        assert_eq!(r.conservation_ratio, if cet1 <= cut { 1. } else { 0.8 });
    }
}

#[test]
fn fractional_leverage_endpoint_preserves_the_systemic_buffer_tie() {
    use ql_ad::Dual;
    let c = Dual::<2>::from_value;
    let rate = 0.03 / 7.;
    // 3% plus one half of the supplied rate is 9/280.
    let top = 9_f64 / 280.;
    for tier1 in [top.next_down(), top, top.next_up()] {
        let r = try_evaluate_capital_buffers(&CapitalBufferSpec {
            cet1_capital: c(tier1),
            tier1_capital: c(tier1),
            total_capital: c(tier1),
            risk_weighted_assets: c(0.2),
            leverage_exposure: c(1.),
            gsib_buffer: Dual::variable(rate, 0),
            dsib_buffer: Dual::variable(rate, 1),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(r.bank_specific_buffer.d, [1., 0.]);
        assert_eq!(r.leverage_buffer_requirement.val, top);
        assert_eq!(r.leverage_buffer_requirement.d, [0.5, 0.]);
        assert_eq!(r.leverage_buffer_breached, tier1 < top);
        assert_eq!(
            r.conservation_ratio.val,
            if tier1 <= top { 0.4 } else { 0. }
        );
    }
}

#[test]
fn opposing_buffer_changes_preserve_the_other_rates_and_shortfall() {
    use ql_ad::Dual2;
    let x = Dual2::<1>::variable(0., 0);
    let c = Dual2::<1>::from_value;
    let r = try_evaluate_capital_buffers(&CapitalBufferSpec {
        cet1_capital: c(0.05),
        tier1_capital: c(0.15),
        total_capital: c(0.25),
        risk_weighted_assets: c(1.),
        leverage_exposure: c(1.),
        capital_conservation_buffer: x * 1e16 + 0.025,
        countercyclical_buffer: x + 0.01,
        gsib_buffer: x * -1e16 + 0.02,
        pillar2_buffer: x + 0.001,
        ..Default::default()
    })
    .unwrap();
    assert_eq!(r.bank_specific_buffer.d1, [2.]);
    assert_eq!(r.cet1_buffer_requirement.d1, [2.]);
    assert_eq!(r.cet1_shortfall.d1, [2.]);
}

#[test]
fn minimum_breaches_are_reported_separately_from_zero_width_buffers() {
    let mut s = CapitalBufferSpec {
        cet1_capital: 8.,
        tier1_capital: 9.,
        total_capital: 11.,
        leverage_exposure: 400.,
        ..spec()
    };
    let r = try_evaluate_capital_buffers(&s).unwrap();
    assert!(r.minimum_capital_breached && r.leverage_buffer_breached);
    assert!(r.leverage_shortfall > 0.);
    assert!(!r.cet1_buffer_breached);
    assert_eq!(r.conservation_ratio, 0.);

    s.leverage_exposure = 200.;
    s.capital_conservation_buffer = 0.;
    s.cet1_capital = 4.;
    let r = try_evaluate_capital_buffers(&s).unwrap();
    assert!(r.minimum_capital_breached && r.cet1_buffer_breached);
    assert!(r.cet1_shortfall > 0.);
    assert!(!r.leverage_buffer_breached);
    assert_eq!(r.conservation_ratio, 0.);
}

#[test]
fn dual_uses_the_same_conservation_range_as_scalar_division() {
    use ql_ad::Dual;
    let c = Dual::<1>::from_value;
    for (capital, expected) in [(5.125, 1.), (5.125_f64.next_up(), 0.8)] {
        let r = try_evaluate_capital_buffers(&CapitalBufferSpec {
            cet1_capital: Dual::variable(capital, 0),
            tier1_capital: c(9.),
            total_capital: c(11.),
            risk_weighted_assets: c(100.),
            leverage_exposure: c(200.),
            ..CapitalBufferSpec::default()
        })
        .unwrap();
        assert_eq!(r.conservation_ratio.val, expected);
        assert_eq!(r.cet1_ratio.val, capital / 100.);
        assert_eq!(r.cet1_ratio.d, [0.01]);
    }
}

#[test]
fn tier1_binding_shortfall_tracks_only_tier1_capital() {
    use ql_ad::Dual;
    let s = CapitalBufferSpec {
        cet1_capital: Dual::<3>::variable(7., 0),
        tier1_capital: Dual::variable(7.5, 1),
        total_capital: Dual::variable(11., 2),
        risk_weighted_assets: Dual::from_value(100.),
        leverage_exposure: Dual::from_value(200.),
        ..CapitalBufferSpec::default()
    };
    let r = try_evaluate_capital_buffers(&s).unwrap();
    assert_eq!(r.conservation_ratio.val, 0.6);
    assert!((r.cet1_shortfall.val - 0.01).abs() < 1e-15);
    assert_eq!(r.cet1_shortfall.d, [0., -0.01, 0.]);
}

#[test]
fn additional_buffers_shift_ranges_and_leverage_buffer() {
    let mut s = spec();
    s.cet1_capital = 7.5;
    s.countercyclical_buffer = 0.025;
    s.gsib_buffer = 0.02;
    let r = try_evaluate_capital_buffers(&s).unwrap();
    assert_eq!(r.bank_specific_buffer, 0.07);
    assert_eq!(r.leverage_buffer_requirement, 0.04);
    assert_eq!(r.conservation_ratio, 1.);
    assert_eq!(r.maximum_distribution_ratio, 0.);
    assert!(r.leverage_buffer_breached);
    // Raising leverage headroom leaves the second risk-based quartile binding.
    s.leverage_exposure = 180.;
    let r = try_evaluate_capital_buffers(&s).unwrap();
    assert_eq!(r.conservation_ratio, 0.8);
    assert!((r.maximum_distribution_ratio - 0.2).abs() < 1e-12);
    assert!(!r.leverage_buffer_breached);
}

#[test]
fn nonbinding_other_minima_preserve_cet1_boundary() {
    let mut s = CapitalBufferSpec {
        tier1_capital: 9.,
        total_capital: 11.,
        ..spec()
    };
    let r = try_evaluate_capital_buffers(&s).unwrap();
    assert_eq!(r.conservation_ratio, 0.4);
    s.cet1_capital = 7.0000001;
    assert_eq!(
        try_evaluate_capital_buffers(&s).unwrap().conservation_ratio,
        0.
    );
}

#[test]
fn validates_denominators_buffers_and_inputs() {
    let mut s = spec();
    s.risk_weighted_assets = 0.0;
    assert_eq!(
        try_evaluate_capital_buffers(&s),
        Err(CapitalBufferError::ZeroDenominator("risk_weighted_assets"))
    );
    s.risk_weighted_assets = 100.0;
    s.countercyclical_buffer = 1.1;
    assert_eq!(
        try_evaluate_capital_buffers(&s),
        Err(CapitalBufferError::InvalidBuffer("countercyclical_buffer"))
    );
    s.countercyclical_buffer = 0.0;
    s.cet1_capital = -1.0;
    assert_eq!(
        try_evaluate_capital_buffers(&s),
        Err(CapitalBufferError::InvalidInput("cet1_capital"))
    );
}

#[test]
fn detects_minimum_shortfalls() {
    let mut s = spec();
    s.cet1_capital = 4.0;
    s.tier1_capital = 5.0;
    s.total_capital = 7.0;
    s.leverage_exposure = 300.0;
    let r = try_evaluate_capital_buffers(&s).unwrap();
    assert!(r.minimum_capital_breached);
    assert!(r.cet1_buffer_breached);
    assert!(r.leverage_buffer_breached);
    assert_eq!(r.conservation_ratio, 1.0);
    assert_eq!(r.maximum_distribution_ratio, 0.0);
}
