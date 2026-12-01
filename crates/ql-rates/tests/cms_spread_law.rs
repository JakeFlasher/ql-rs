use ql_ad::{Dual, Real};
use ql_rates::{
    CmsSpreadError as E, CmsSpreadIntegration as I, CmsSpreadLaw as Law, CmsSpreadModel as Model,
};
fn near(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} vs {b}")
}
fn base<T: Real>(rho: T) -> Law<T> {
    Law {
        means: [
            T::from_f64(0.04957629427107088),
            T::from_f64(0.03600025597358884),
        ],
        annual_vols: [T::from_f64(0.27), T::from_f64(0.22)],
        weights: [T::from_f64(1.15 * 1.1), T::from_f64(-1.15 * 1.2)],
        spread: T::from_f64(0.0015),
        expiry: 363. / 360.,
        correlation: rho,
        model: Model::ShiftedLognormal {
            shifts: [T::from_f64(0.025), T::from_f64(0.012)],
        },
    }
}
#[test]
fn full_rank_conditional_law_and_revaluation_risk() {
    let l = base(0.41);
    let call = l.price(0.01, true, false, I::default()).unwrap();
    let put = l.price(0.01, false, true, I::default()).unwrap();
    near(call.option_rate, 0.011700218831326334, 3e-12);
    near(call.probability, 0.5407927256411948, 3e-11);
    near(call.mean - 0.01, call.option_rate - put.option_rate, 2e-12);
    near(call.probability + put.probability, 1., 2e-12);
    near(call.asset_digital + put.asset_digital, call.mean, 2e-12);
    let shock = base(Dual::<1>::variable(0.41, 0))
        .price(Dual::from_value(0.01), true, false, I::default())
        .unwrap();
    let up = base(0.410001)
        .price(0.01, true, false, I::default())
        .unwrap();
    let down = base(0.409999)
        .price(0.01, true, false, I::default())
        .unwrap();
    near(
        shock.option_rate.d[0],
        (up.option_rate - down.option_rate) / 2e-6,
        1e-9,
    );
    near(
        shock.probability.d[0],
        (up.probability - down.probability) / 2e-6,
        2e-9,
    );
}

#[test]
fn true_rank_one_two_exercise_regions_and_moving_digital_boundaries() {
    let l = Law {
        means: [0.04 / 1.1, 0.08 / 1.2],
        weights: [1.1, -1.2],
        annual_vols: [0.4, 0.2],
        correlation: 1.,
        expiry: 1.,
        spread: 0.0015,
        model: Model::ShiftedLognormal { shifts: [0.; 2] },
    };
    // Closed truncated Gaussian moments at roots -2.6167265973 and 2.1300565209.
    let c = l.price(-0.032, true, false, I::default()).unwrap();
    near(c.option_rate, 0.000089699502327119, 2e-13);
    near(c.probability, 0.021022344542850256, 1e-12);
    let q = |k| l.price(k, true, false, I::default()).unwrap();
    let ad = Law {
        means: l.means.map(Dual::<1>::from_value),
        weights: l.weights.map(Dual::from_value),
        annual_vols: l.annual_vols.map(Dual::from_value),
        correlation: Dual::from_value(1.),
        expiry: l.expiry,
        spread: Dual::from_value(l.spread),
        model: Model::ShiftedLognormal {
            shifts: [Dual::from_value(0.); 2],
        },
    };
    let v = ad
        .price(Dual::variable(-0.032, 0), true, false, I::default())
        .unwrap();
    let h = 1e-7;
    near(v.option_rate.d[0], -c.probability, 1e-12);
    near(
        v.probability.d[0],
        (q(-0.032 + h).probability - q(-0.032 - h).probability) / (2. * h),
        3e-7,
    );
    assert_eq!(
        Law {
            correlation: Dual::variable(1., 0),
            ..ad
        }
        .price(Dual::from_value(-0.032), true, false, I::default()),
        Err(E::UndefinedRisk)
    );
    for (rho, expected) in [(-1., 0.018176018326283377), (1., 0.006702792792653872)] {
        near(
            base(rho)
                .price(0.01, true, false, I::default())
                .unwrap()
                .option_rate,
            expected,
            3e-12,
        );
        // A nonzero orthogonal shock is not thrown away.
        near(
            base(rho * (1. - 1e-10))
                .price(0.01, true, false, I::default())
                .unwrap()
                .option_rate,
            expected,
            2e-10,
        );
    }
}
#[test]
fn exact_atom_single_marginal_and_signed_normal() {
    let mut l = Law {
        means: [0.052, 0.052],
        weights: [1.3, -1.3],
        annual_vols: [0.22, 0.22],
        correlation: 1.,
        expiry: 1.,
        spread: 0.002,
        model: Model::ShiftedLognormal { shifts: [0.025; 2] },
    };
    for model in [
        Model::Normal,
        Model::ShiftedLognormal { shifts: [0.025; 2] },
    ] {
        l.model = model;
        for call in [true, false] {
            for inc in [true, false] {
                let p = l.price(l.spread, call, inc, I::default()).unwrap();
                assert_eq!(p.option_rate, 0.);
                assert_eq!(p.probability, f64::from(inc));
                assert_eq!(p.asset_digital, if inc { l.spread } else { 0. });
            }
        }
    }
    l.means = [-0.08, 0.033];
    l.annual_vols = [0., 0.20];
    l.weights = [-0.25, 1.1];
    l.spread = -0.07;
    l.correlation = 0.3;
    let a = l.price(-0.012, true, false, I::default()).unwrap();
    let f = 1.1 * (0.033 + 0.025);
    let k = -0.012 - (-0.25 * -0.08 - 0.07 - 1.1 * 0.025);
    near(
        a.option_rate,
        ql_vol::black76_undiscounted(f, k, 0.2, 1., true),
        2e-15,
    );
    assert!(a.asset_digital < 0.);
    let n = Law {
        model: Model::Normal,
        means: [0.03, 0.02],
        weights: [-1.2, 1.1],
        annual_vols: [0.008, 0.014],
        correlation: -0.75,
        spread: 0.003,
        expiry: 1.2,
    };
    let sd: f64 = ((1.2 * 0.008f64).powi(2)
        + (1.1 * 0.014f64).powi(2)
        + 2. * 0.75 * 1.2 * 0.008 * 1.1 * 0.014)
        .sqrt()
        * 1.2f64.sqrt();
    near(
        n.price(-0.014, false, false, I::default())
            .unwrap()
            .option_rate,
        ql_vol::bachelier_price(n.mean(), -0.014, sd, 1., 1., false),
        1e-15,
    );
    assert!(
        base(1.00001)
            .price(0.01, true, false, I::default())
            .is_err()
    );
    assert_eq!(
        base(0.3).price(
            0.01,
            true,
            false,
            I {
                max_evaluations: 24,
                ..Default::default()
            }
        ),
        Err(E::NoConvergence)
    );
}

#[test]
fn deep_in_the_money_asset_digital_is_not_a_difference_of_large_strike_cashflows() {
    for vols in [[0., 0.], [0.3, 0.], [0.3, 0.2]] {
        for model in [Model::Normal, Model::ShiftedLognormal { shifts: [0.; 2] }] {
            let l = Law {
                means: [2e-8, 1e-8],
                annual_vols: vols,
                weights: [1., -1.],
                spread: 0.,
                expiry: 1.,
                correlation: 0.6,
                model,
            };
            let v = l.price(1e10, false, false, I::default()).unwrap();
            near(v.asset_digital, l.mean(), 2e-16);
        }
    }
}
