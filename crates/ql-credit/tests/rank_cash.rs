use ql_ad::{Dual2, Real};
use ql_credit::*;
use ql_curves::FlatForwardCurve;
use ql_time::Date;
fn close(a: f64, b: f64, t: f64) {
    assert!((a - b).abs() < t, "{a} vs {b} (tol {t})")
}
fn value<T: Real>(
    hazards: [T; 2],
    recoveries: [T; 2],
    beta: T,
    k: usize,
    n: usize,
) -> InhomogeneousKthToDefaultValuation<T> {
    let times: Vec<_> = (1..=n).map(|i| i as f64 / n as f64).collect();
    let names = [0, 1].map(|i| {
        InhomogeneousIssuerSpec::from_horizon_probs(
            T::one(),
            recoveries[i],
            times.iter().map(|&t| -(-hazards[i] * t).exp_m1()).collect(),
        )
    });
    price_inhomogeneous_kth_to_default(
        &InhomogeneousKthToDefaultSpec {
            side: ProtectionSide::Buyer,
            k,
            notional: T::one(),
            running_spread: T::from_f64(0.01),
            payment_times: times,
            accrual_fractions: vec![],
            settles_accrual: true,
        },
        &names,
        &FactorCopulaFamily::Gaussian {
            loadings: vec![beta; 2],
        },
        &FlatForwardCurve::new(Date::from_ymd(2026, 5, 15).unwrap(), T::zero()),
    )
    .unwrap()
}
#[test]
fn each_rank_loss_tracks_correlated_events_not_just_the_sum() {
    // Independent bivariate-normal CDF, two 1y exposures with .22/.41 hazards.
    for (beta, first, second) in [
        (0., 0.2804449193533, 0.0398536517874),
        (0.8, 0.2353012727193, 0.0849972984215),
        (0.95, 0.2094961071670, 0.1108024639737),
    ] {
        for n in [1, 7] {
            for (k, expected) in [(1, first), (2, second)] {
                let v = value([0.22, 0.41], [0.4; 2], beta, k, n);
                close(v.protection_leg_npv, expected, 3e-9);
                close(
                    v.protection_leg_npv,
                    0.6 * v.maturity_kth_default_prob,
                    3e-15,
                );
            }
        }
    }
}
#[test]
fn name_specific_rank_loss_converges_to_independent_continuous_hazard_integral() {
    // Beta=.8: integrate each issuer default density times the conditional
    // bivariate probability of the other issuer not yet (or already) defaulting.
    for (k, target) in [(1, 0.15815623860796024), (2, 0.08684679319854526)] {
        let coarse = value([0.22, 0.41], [0.1, 0.8], 0.8, k, 1).protection_leg_npv;
        let fine = value([0.22, 0.41], [0.1, 0.8], 0.8, k, 2048).protection_leg_npv;
        assert!((fine - target).abs() < (coarse - target).abs() * 0.002);
        close(fine, target, 8e-7);
    }
}
#[test]
fn recovery_and_factor_mixed_risk_follows_actual_name_crossing() {
    let d = Dual2::<2>::variable;
    let v = value(
        [Dual2::from_value(0.22), Dual2::from_value(0.41)],
        [d(0.1, 0), Dual2::from_value(0.8)],
        d(0.8, 1),
        1,
        6,
    )
    .protection_leg_npv;
    let f = |r, b| value([0.22, 0.41], [r, 0.8], b, 1, 6).protection_leg_npv;
    let h = 2e-5;
    close(
        v.d1[0],
        (f(0.1 + h, 0.8) - f(0.1 - h, 0.8)) / (2. * h),
        3e-9,
    );
    close(
        v.d1[1],
        (f(0.1, 0.8 + h) - f(0.1, 0.8 - h)) / (2. * h),
        3e-8,
    );
    close(
        v.d2[0][1],
        (f(0.1 + h, 0.8 + h) - f(0.1 + h, 0.8 - h) - f(0.1 - h, 0.8 + h) + f(0.1 - h, 0.8 - h))
            / (4. * h * h),
        2e-7,
    );
    assert!(v.d2[0][1].abs() > 0.01);
}
#[test]
fn rare_survival_annuity_and_nonmonotone_default_inputs() {
    let names = vec![InhomogeneousIssuerSpec::from_single_horizon_prob(1., 0.4, 0.999); 8];
    let mut s = InhomogeneousKthToDefaultSpec {
        side: ProtectionSide::Buyer,
        k: 1,
        notional: 1.,
        running_spread: 0.01,
        payment_times: vec![1.],
        accrual_fractions: vec![],
        settles_accrual: false,
    };
    let independent = FactorCopulaFamily::Clayton { theta: 0. };
    let rate = FlatForwardCurve::new(Date::from_ymd(2026, 5, 15).unwrap(), 0.);
    let v = price_inhomogeneous_kth_to_default(&s, &names, &independent, &rate).unwrap();
    close(v.risky_annuity / 1e-24, 1., 2e-12);
    close(v.fair_spread * v.risky_annuity, 0.6, 2e-14);
    s.payment_times.push(2.);
    let bad = [InhomogeneousIssuerSpec::from_horizon_probs(
        1.,
        0.4,
        vec![0.27, 0.22],
    )];
    assert!(price_inhomogeneous_kth_to_default(&s, &bad, &independent, &rate).is_err());
}

#[test]
fn almost_shared_factor_keeps_two_distinct_name_thresholds() {
    let b = 0.99999999;
    for (q, target) in [
        (0.2, 0.1999776622706),
        (0.20001, 0.1999823066371),
        (0.63, 0.2),
    ] {
        let names = [0.2, q].map(|p| InhomogeneousIssuerSpec::from_single_horizon_prob(1., 0.4, p));
        let law = FactorCopulaFamily::Gaussian {
            loadings: vec![b, b],
        };
        let prob = inhomogeneous_kth_to_default_probabilities(&names, &law, 1.).unwrap();
        // Independent Plackett integral. Fixed normal nodes made all three
        // ranks equal to 0.20130296, larger than the smaller marginal.
        close(prob[1], target, 3e-12);
        assert!(prob[1] <= 0.2 + 2e-14);
    }
}
#[test]
fn curve_knots_move_name_attribution_without_moving_contractual_coupons() {
    use ql_credit::{MoRankSettlement, RankDefaultModel, RankMarginalPath};
    let e = Date::from_ymd(2026, 5, 15).unwrap();
    let flat = FlatForwardCurve::new(e, 0.);
    let hazards = SurvivalProbabilityCurve::new(e, vec![0.17, 2.], vec![0.8, 0.06]);
    let law = FactorCopulaFamily::Gaussian {
        loadings: vec![0.83, 0.67],
    };
    let solve = |end: Vec<f64>, explicit: Vec<f64>, k| {
        let names = [
            InhomogeneousIssuerSpec::from_survival_curve(1., 0.12, hazards.clone()),
            InhomogeneousIssuerSpec::from_horizon_probs(1., 0.75, explicit),
        ];
        let s = InhomogeneousKthToDefaultSpec {
            side: ProtectionSide::Buyer,
            k,
            notional: 1e6,
            running_spread: 0.,
            payment_times: end,
            accrual_fractions: vec![],
            settles_accrual: false,
        };
        price_inhomogeneous_kth_to_default_with_model(
            &s,
            &names,
            &law,
            &flat,
            RankDefaultModel {
                continuous: RankMarginalPath::LogSurvival,
                mo_settlement: MoRankSettlement::UniformTie,
            },
        )
        .unwrap()
        .protection_leg_npv
    };
    let q = |t: f64| -(-0.55 * t).exp_m1();
    let mut total = 0.;
    for k in [1, 2] {
        let z = solve(vec![1.], vec![q(1.)], k);
        close(z, solve(vec![0.17, 1.], vec![q(0.17), q(1.)], k), 3e-7);
        total += z;
    }
    close(
        total,
        1e6 * (0.88 * hazards.default_probability(0., 1.) + 0.25 * q(1.)),
        2e-6,
    );
}
