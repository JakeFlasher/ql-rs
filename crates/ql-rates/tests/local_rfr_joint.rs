mod common;

use common::close;
use ql_rates::{
    LocalRfrExposure, LocalRfrFixing, LocalRfrJointError, LocalRfrJointModel, OptionletModel,
    local_rfr_joint_excess,
};
use ql_time::Date;

const WEIGHTS: [f64; 3] = [1. / 360., 3. / 360., 1. / 360.];
fn model(normal: bool, correlation: f64) -> LocalRfrJointModel {
    LocalRfrJointModel {
        marginal: if normal {
            OptionletModel::Normal
        } else {
            OptionletModel::ShiftedLognormal { shift: 0.03 }
        },
        floor: 0.021,
        cap: 0.049,
        correlation,
    }
}
fn date(i: usize) -> Date {
    Date::from_ymd(2024, 7, [11, 12, 15, 16][i]).unwrap()
}
fn fixing(i: usize, normal: bool) -> LocalRfrFixing {
    LocalRfrFixing::Future {
        mean: [0.032, 0.054, 0.006][i],
        total_std_dev: if normal {
            [0.031, 0.025, 0.036][i]
        } else {
            [0.50, 0.35, 0.69][i]
        },
    }
}
fn days(seq: &[usize], normal: bool) -> Vec<LocalRfrExposure> {
    seq.iter()
        .enumerate()
        .map(|(j, &i)| LocalRfrExposure {
            fixing_date: date(i),
            weight: WEIGHTS[j],
            fixing: fixing(i, normal),
        })
        .collect()
}
fn pv(excess: f64, weight: f64) -> f64 {
    1e8 * 0.982 * (1.25 * excess + 0.0015 * weight)
}
#[test]
fn joint_values_match_independent_direct_joint_gaussian_and_shifted_lognormal_path_integrals() {
    // Act/360, 1/3/1-day weights, 1.25 gearing + 15bp outside, PV at DF 0.982.
    // Independent triangular Cholesky path integration; the final case reuses one draw.
    for (seq, normal_pv, shifted_pv) in [
        (&[0, 1][..], 56609.39938432545, 54105.57041993783),
        (&[0, 0, 0][..], 59945.01180157406, 55748.66335059548),
        (&[0, 1, 0][..], 68602.16442580508, 65258.692359935034),
        (&[0, 1, 2][..], 66245.49257181688, 62833.00951040765),
        (&[0, 1, 1][..], 71488.83166107516, 68429.72379215297),
    ] {
        for (normal, expected) in [(true, normal_pv), (false, shifted_pv)] {
            let resets = days(seq, normal);
            let excess = local_rfr_joint_excess(&resets, model(normal, 0.65)).unwrap();
            close(
                pv(excess, WEIGHTS[..seq.len()].iter().sum()),
                expected,
                1e-7,
            );
        }
    }
}
#[test]
fn independence_only_applies_to_distinct_anchors_and_perfect_correlation_is_a_limit() {
    for (normal, rho, seq, expected) in [
        (true, 0., [0, 1, 2], 66245.1767621631),
        (true, 1., [0, 1, 2], 66245.6177419365),
        (false, 0., [0, 1, 2], 62832.7324662622),
        (false, 1., [0, 1, 2], 62833.1120198046),
        (true, 0., [0, 1, 1], 71488.6144597529),
    ] {
        let e = local_rfr_joint_excess(&days(&seq, normal), model(normal, rho)).unwrap();
        close(pv(e, WEIGHTS.iter().sum()), expected, 1e-7);
    }
    // E[(1+w1 X)(1+w2 X)] involves E[X²] even when the separate anchor correlations are zero.
    let draws: Vec<_> = days(&[0, 1, 1], true)
        .iter()
        .map(|r| local_rfr_joint_excess(&[*r], model(true, 0.)).unwrap())
        .collect();
    let independent = draws.into_iter().fold(0., |p, q| p + q + p * q);
    close(pv(independent, WEIGHTS.iter().sum()), 71488.336509944, 1e-7);
}
#[test]
fn fixed_joint_collar_follows_compound_contract_not_two_one_sided_adjustments() {
    use LocalRfrFixing::Known;
    let mut r = days(&[0, 1, 2], true);
    for (reset, x) in r.iter_mut().zip([0.095, -0.025, 0.037]) {
        reset.fixing = Known(x);
    }
    let e = local_rfr_joint_excess(&r, model(true, 0.65)).unwrap();
    close(pv(e, WEIGHTS.iter().sum()), 52857.5435508912, 1e-7);
    // QuantLib deb55dc cap+floor-plain is 52,863.556646, not the jointly clipped product.
    r[0].fixing = Known(0.014);
    r[1].fixing = Known(0.080);
    r[2].fixing_date = r[1].fixing_date;
    r[2].fixing = Known(0.080);
    close(
        pv(
            local_rfr_joint_excess(&r, model(false, 1.)).unwrap(),
            WEIGHTS.iter().sum(),
        ),
        76047.5266884759,
        1e-7,
    );
    r[0].fixing = LocalRfrFixing::Future {
        mean: 0.014,
        total_std_dev: 0.,
    };
    assert_eq!(
        local_rfr_joint_excess(&r, model(false, 0.)),
        local_rfr_joint_excess(&r, model(false, 1.))
    );
}

#[test]
fn fixed_data_bound_support_and_unsupported_dimension_have_checked_failures() {
    use LocalRfrJointError::{ConflictingFixing, InvalidInput, SizeLimit};
    let m = model(true, 0.65);
    let r = days(&[0, 1, 2], true);
    for invalid in [
        LocalRfrJointModel {
            correlation: 1.01,
            ..m
        },
        LocalRfrJointModel { floor: 0.1, ..m },
        LocalRfrJointModel { floor: -360., ..m },
        LocalRfrJointModel {
            cap: f64::INFINITY,
            ..m
        },
    ] {
        assert_eq!(local_rfr_joint_excess(&r, invalid), Err(InvalidInput));
    }
    let mut alias = r.clone();
    alias[2].fixing_date = alias[1].fixing_date;
    assert_eq!(local_rfr_joint_excess(&alias, m), Err(ConflictingFixing));
    let mut four = r.clone();
    four.push(LocalRfrExposure {
        fixing_date: date(3),
        ..r[2]
    });
    assert!(local_rfr_joint_excess(&four, m).is_ok());
    assert_eq!(local_rfr_joint_excess(&[r[0]; 4], m), Err(SizeLimit));
    let below_support = LocalRfrJointModel {
        floor: -0.06,
        cap: -0.04,
        ..model(false, 0.5)
    };
    let gain = local_rfr_joint_excess(&[r[0]], below_support).unwrap();
    close(gain, WEIGHTS[0] * -0.04, 1e-16);
}

#[test]
fn practical_tenors_match_independent_joint_path_integration() {
    // Distinct dates, common marginal law; a 3-day accrual every fifth fixing.
    // Control integrates the clipped daily rate over the idiosyncratic Gaussian numerically;
    // conditional independence gives the power of each distinct-weight expected factor.
    #[rustfmt::skip]
    let cases: [(bool,usize,[f64;4]);4]=[
        (true, 63, [0.008239122386410311, 0.00824145493051779, 0.00824341544019927, 0.00824341544980019]),
        (true, 250, [0.03356092391519847, 0.03360025582956346, 0.033633324057168644, 0.03363332421911452]),
        (false, 63, [0.0076398202816924665, 0.007642001250688401, 0.007643891965107116, 0.007643891974643225]),
        (false, 250, [0.03109161309440383, 0.03112834985718746, 0.031160230976062322, 0.031160231136980406]),
    ];
    for (normal, n, expected) in cases {
        let r: Vec<_> = (0..n)
            .map(|i| LocalRfrExposure {
                fixing_date: Date::from_days(date(0).days() + i as i32),
                fixing: fixing(0, normal),
                weight: if i % 5 == 4 { 3. / 360. } else { 1. / 360. },
            })
            .collect();
        for (rho, e) in [0., 0.65, 0.999999, 1.].into_iter().zip(expected) {
            close(
                local_rfr_joint_excess(&r, model(normal, rho)).unwrap(),
                e,
                2e-14,
            );
        }
    }
    // With perfect correlation the 250 heterogeneous fixings depend on one scalar.
    // Direct path integration split at 500 distinct bounds (not a product of marginal means).
    let heterogeneous: Vec<_> = (0..250)
        .map(|i| LocalRfrExposure {
            fixing_date: Date::from_days(date(0).days() + i),
            fixing: LocalRfrFixing::Future {
                mean: 0.005 + 0.045 * f64::from(i) / 249.,
                total_std_dev: 0.012 + 0.028 * f64::from(7 * i % 250) / 249.,
            },
            weight: if i % 5 == 4 { 3. / 360. } else { 1. / 360. },
        })
        .collect();
    close(
        local_rfr_joint_excess(&heterogeneous, model(true, 1.)).unwrap(),
        0.031_714_728_778_643_77,
        2e-14,
    );
}

#[test]
fn common_tail_outside_twelve_sigmas_is_not_a_zero_payoff() {
    let r: Vec<_> = (0..2)
        .map(|i| LocalRfrExposure {
            fixing_date: date(i),
            weight: 1. / 360.,
            fixing: LocalRfrFixing::Future {
                mean: -20.,
                total_std_dev: 1.,
            },
        })
        .collect();
    let m = LocalRfrJointModel {
        floor: 0.,
        cap: 1.,
        ..model(true, 1.)
    };
    // Integrate ((1+(z-20)/360)^2-1)phi(z) on [20,21] + the capped analytic tail.
    let v = local_rfr_joint_excess(&r, m).unwrap();
    close(v / 7.612229833134511e-93, 1., 1e-12);
}

#[test]
fn reciprocal_known_factors_retain_a_small_intervening_reset() {
    // Gross factors 2 and 0.5 cancel exactly on either side of the small factor.
    let resets = [1., 1e-18, -0.5]
        .into_iter()
        .enumerate()
        .map(|(i, x)| LocalRfrExposure {
            fixing_date: date(i),
            weight: 1.,
            fixing: LocalRfrFixing::Known(x),
        })
        .collect::<Vec<_>>();
    let m = LocalRfrJointModel {
        floor: -0.75,
        cap: 1.,
        ..model(true, 0.5)
    };
    assert_eq!(local_rfr_joint_excess(&resets, m).unwrap(), 1e-18);
}

#[test]
fn shifted_clipping_respects_the_floor_and_costs_the_upper_tail() {
    let r = LocalRfrExposure {
        fixing_date: date(0),
        weight: 1. / 360.,
        fixing: LocalRfrFixing::Future {
            mean: 0.,
            total_std_dev: 0.92,
        },
    };
    let m = LocalRfrJointModel {
        floor: 0.,
        cap: 1e-17,
        ..model(false, 0.5)
    };
    // On a thin interval only the capped atom contributes at leading order.
    use ql_ad::Real;
    let e = local_rfr_joint_excess(&[r], m).unwrap();
    close(e / (m.cap * r.weight), (-0.46f64).norm_cdf(), 1e-15);

    let r = LocalRfrExposure {
        fixing: LocalRfrFixing::Future {
            mean: 0.,
            total_std_dev: 0.5,
        },
        ..r
    };
    let m = LocalRfrJointModel {
        floor: -0.05,
        cap: 5.,
        marginal: OptionletModel::ShiftedLognormal { shift: 0.05 },
        ..m
    };
    let e = local_rfr_joint_excess(&[r], m).unwrap();
    // Floor at the support minimum. Only the cap can change the mean.
    let upper = m.marginal.unit_price(0., m.cap, 1., 0.5, true).unwrap();
    close(e / (-r.weight * upper), 1., 1e-12);
}
