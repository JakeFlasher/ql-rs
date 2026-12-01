use ql_ad::{Dual, Dual2, Real};
use ql_credit::{
    BespokeCopulaError, FactorCopulaFamily, InhomogeneousIssuerSpec as Issuer,
    InhomogeneousKthToDefaultSpec as Spec, InhomogeneousKthToDefaultValuation as Value,
    MoRankSettlement as Tie, ProtectionSide,
    price_inhomogeneous_kth_to_default_with_settlement as price,
};
use ql_curves::FlatForwardCurve;
use ql_time::Date;
fn near(x: f64, y: f64, t: f64) {
    assert!((x - y).abs() < t, "{x} vs {y} tol {t}");
}
fn yc<T: Real>(r: T) -> FlatForwardCurve<T> {
    FlatForwardCurve::new(Date::from_ymd(2024, 5, 15).unwrap(), r)
}
fn schedule<T: Real>(k: usize, t: Vec<f64>) -> Spec<T> {
    Spec {
        side: ProtectionSide::Buyer,
        k,
        notional: T::one(),
        running_spread: T::from_f64(0.017),
        payment_times: t,
        accrual_fractions: vec![],
        settles_accrual: true,
    }
}
fn pair<T: Real>(
    clock: [T; 2],
    sys: T,
    sec: T,
    rev: bool,
    rule: Tie,
    k: usize,
) -> Result<Value<T>, BespokeCopulaError> {
    let model = FactorCopulaFamily::MarshallOlkin {
        systemic_intensity: sys,
        sector_intensities: vec![sec],
        sector_assignments: vec![0; 2],
    };
    let mut issuers: Vec<_> = clock
        .into_iter()
        .zip([0.95, 0.15])
        .map(|(v, l)| {
            Issuer::from_single_horizon_prob(
                T::one(),
                T::from_f64(1. - l),
                -(-v * (T::one() + sys + sec)).exp_m1(),
            )
        })
        .collect();
    if rev {
        issuers.reverse();
    }
    price(
        &schedule(k, vec![1.]),
        &issuers,
        &model,
        &yc(T::zero()),
        rule,
    )
}
#[test]
fn idiosyncratic_lgd_is_the_actual_ranked_issuer_even_without_any_shared_shock() {
    type D = Dual2<2>;
    let (a, b) = (D::variable(0.22, 0), D::variable(0.91, 1));
    let p = pair([a, b], D::zero(), D::zero(), false, Tie::IssuerOrder, 1).unwrap();
    let v = -(-(a + b)).exp_m1() * (a * 0.95 + b * 0.15) / (a + b);
    near(p.protection_leg_npv.val, 0.2069840795629306, 2e-15);
    for i in 0..2 {
        near(p.protection_leg_npv.d1[i], v.d1[i], 8e-14);
        for j in 0..2 {
            near(p.protection_leg_npv.d2[i][j], v.d2[i][j], 3e-13)
        }
    }
    // The right intensity derivative at independence must not drop the
    // newly possible systemic cause just because its primal hazard is zero.
    let h = 1e-5;
    let z = |x| {
        pair([0.12, 0.37], x, 0., false, Tie::UniformTie, 2)
            .unwrap()
            .protection_leg_npv
    };
    let dz = pair(
        [Dual::<1>::from_value(0.12), Dual::from_value(0.37)],
        Dual::variable(0., 0),
        Dual::zero(),
        false,
        Tie::UniformTie,
        2,
    )
    .unwrap()
    .protection_leg_npv
    .d[0];
    near(dz, (-3. * z(0.) + 4. * z(h) - z(2. * h)) / (2. * h), 2e-9);
    let old = pair([0.22, 0.91], 0., 0., false, Tie::LegacyMarginalAverage, 1).unwrap();
    near(old.protection_leg_npv, 0.236081304654659, 2e-15);
    // Deep last-rank protection is not the difference of two values near 1.
    let small = pair([1e-11; 2], 0., 0., false, Tie::UniformTie, 2).unwrap();
    near(
        small.protection_leg_npv / (-(-1e-11f64).exp_m1()).powi(2),
        0.55,
        3e-14,
    );
}
#[test]
fn only_a_true_simultaneous_block_uses_the_tie_rule() {
    let f = pair([0.3; 2], 2., 1., false, Tie::IssuerOrder, 1).unwrap();
    let r = pair([0.3; 2], 2., 1., true, Tie::IssuerOrder, 1).unwrap();
    near(
        f.protection_leg_npv - r.protection_leg_npv,
        0.8 * (3. / 5.) * (-(-1.5f64).exp_m1()),
        2e-15,
    );
    near(
        f.maturity_kth_default_prob,
        r.maturity_kth_default_prob,
        1e-15,
    );
    for (k, v) in [(1, 0.127229653517), (2, 0.146633553014)] {
        for rev in [true, false] {
            near(
                pair([0.065, 0.28], 2., 0.3, rev, Tie::IssuerOrder, k)
                    .unwrap()
                    .protection_leg_npv,
                v,
                1e-12,
            )
        }
    }
    let model = FactorCopulaFamily::MarshallOlkin {
        systemic_intensity: 0.7,
        sector_intensities: vec![1.3; 2],
        sector_assignments: vec![0, 0, 0, 1],
    };
    let issuers = [0.9, 0.2, 0.6, 0.45]
        .map(|l| Issuer::from_single_horizon_prob(1., 1. - l, -(-0.63f64).exp_m1()));
    // Independent average over all 24 priorities, not just the reversal or
    // the entire portfolio's marginal-average LGD.
    for (k, expected) in [
        0.4055363969458344,
        0.2672699627318547,
        0.2014176024372538,
        0.11179028686454606,
    ]
    .into_iter()
    .enumerate()
    {
        near(
            price(
                &schedule(k + 1, vec![1.]),
                &issuers,
                &model,
                &yc(0.038),
                Tie::UniformTie,
            )
            .unwrap()
            .protection_leg_npv,
            expected,
            4e-15,
        );
    }
    let x = Dual::<1>::variable(0.3, 0);
    assert!(
        pair(
            [x, Dual::from_value(0.3)],
            Dual::one(),
            Dual::zero(),
            false,
            Tie::IssuerOrder,
            1
        )
        .is_err()
    );
    assert!(
        pair(
            [x, x],
            Dual::one(),
            Dual::zero(),
            false,
            Tie::IssuerOrder,
            1
        )
        .is_ok()
    );
}
fn term<T: Real>(pivot: T, sys: T, lgd: [T; 4], k: usize) -> T {
    let clocks = [
        [0.07, 0.07, 0.19, 0.025],
        [0.32, 0.38, 0.19, 0.25],
        [0.58, 0.42, 0.55, 0.48],
    ];
    let sectors = [0, 0, 1, 1];
    let sec = [0.45, 1.1];
    let w = [1., 1.8, 0.8, 1.4];
    let model = FactorCopulaFamily::MarshallOlkin {
        systemic_intensity: sys,
        sector_intensities: sec.map(T::from_f64).to_vec(),
        sector_assignments: sectors.to_vec(),
    };
    let issuers: Vec<_> = (0..4)
        .map(|i| {
            Issuer::from_horizon_probs(
                T::from_f64(w[i]),
                T::one() - lgd[i],
                clocks
                    .iter()
                    .enumerate()
                    .map(|(j, row)| {
                        let v = if j == 1 && i == 0 {
                            pivot
                        } else {
                            T::from_f64(row[i])
                        };
                        -(-v * (sys + (1. + sec[sectors[i]]))).exp_m1()
                    })
                    .collect(),
            )
        })
        .collect();
    price(
        &schedule(k, vec![0.35, 0.8, 1.35]),
        &issuers,
        &model,
        &yc(T::from_f64(0.038)),
        Tie::IssuerOrder,
    )
    .unwrap()
    .protection_leg_npv
}
#[test]
fn crossing_operational_clocks_have_moving_boundary_risk_and_preserve_each_issuer_cash() {
    let l = [0.9, 0.2, 0.6, 0.45];
    let expected = [
        0.419623123647,
        0.414131264432,
        0.305818445815,
        0.186776421354,
    ];
    for (j, e) in expected.into_iter().enumerate() {
        near(term(0.32, 0.7, l, j + 1), e, 1e-12)
    }
    let ad = term(
        Dual::<2>::variable(0.32, 0),
        Dual::variable(0.7, 1),
        l.map(Dual::from_value),
        2,
    );
    near(
        ad.d[0],
        (term(0.320001, 0.7, l, 2) - term(0.319999, 0.7, l, 2)) / 2e-6,
        3e-9,
    );
    near(
        ad.d[1],
        (term(0.32, 0.700001, l, 2) - term(0.32, 0.699999, l, 2)) / 2e-6,
        3e-9,
    );
    let recovery_risk: [Dual<4>; 4] = std::array::from_fn(|i| Dual::variable(l[i], i));
    let total = (1..=4).fold(Dual::zero(), |a, k| {
        a + term(
            Dual::from_value(0.32),
            Dual::from_value(0.7),
            recovery_risk,
            k,
        )
    });
    let last = [0.58, 0.42, 0.55, 0.48];
    let mid = [0.32, 0.38, 0.19, 0.25];
    let first = [0.07, 0.07, 0.19, 0.025];
    for (i, w) in [1., 1.8, 0.8, 1.4].into_iter().enumerate() {
        let h: f64 = if i < 2 { 2.15 } else { 2.8 };
        let mut q = 0.;
        let mut pv = 0.;
        for (s, t) in [(first[i], 0.175), (mid[i], 0.575), (last[i], 1.075)] {
            let nx = -(-h * s).exp_m1();
            pv += (-0.038f64 * t).exp() * (nx - q);
            q = nx;
        }
        near(total.d[i], pv * 4. * w / 5., 2e-13);
    }
}
