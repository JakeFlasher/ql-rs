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

fn raw_pair<T: Real>(
    q0: T,
    q1: T,
    sys: T,
    tie: Tie,
    rev: bool,
    k: usize,
) -> Result<Value<T>, BespokeCopulaError> {
    let model = FactorCopulaFamily::MarshallOlkin {
        systemic_intensity: sys,
        sector_intensities: vec![],
        sector_assignments: vec![],
    };
    let mut names = [
        Issuer::from_single_horizon_prob(T::one(), T::from_f64(0.05), q0),
        Issuer::from_single_horizon_prob(T::one(), T::from_f64(0.85), q1),
    ];
    if rev {
        names.reverse()
    }
    price(&schedule(k, vec![1.]), &names, &model, &yc(T::zero()), tie)
}

#[test]
fn rounding_does_not_create_a_common_shock_tie() {
    // At the first event the two exponential private clocks have rates
    // x1 and x2 and the common rate is 10 max(x1,x2). Issuer 2 has
    // the strictly larger operational clock, even after reordering.
    let p = 0.1_f64;
    let q = p.next_up();
    assert_eq!(-(-p).ln_1p() / 11., -(-q).ln_1p() / 11.);
    for rev in [false, true] {
        for tie in [Tie::IssuerOrder, Tie::UniformTie] {
            let first = raw_pair(p, q, 10., tie, rev, 1).unwrap();
            let last = raw_pair(p, q, 10., tie, rev, 2).unwrap();
            near(first.protection_leg_npv, 0.023_525_504_862_566_19, 2e-15);
            near(
                first.protection_leg_npv + last.protection_leg_npv,
                0.95 * p + 0.15 * q,
                3e-15,
            );
            near(
                first.maturity_kth_default_prob + last.maturity_kth_default_prob,
                p + q,
                2e-15,
            );
        }
    }
}

#[test]
fn large_rate_does_not_erase_a_small_hazard_before_the_systemic_payment() {
    for (p, sys) in [(1e-200, 1e200), (1e-280, 1e42)] {
        let q = p * 1.1;
        for tie in [
            Tie::IssuerOrder,
            Tie::UniformTie,
            Tie::LegacyMarginalAverage,
        ] {
            let first = raw_pair(p, q, sys, tie, false, 1).unwrap();
            let last = raw_pair(p, q, sys, tie, false, 2).unwrap();
            near(first.maturity_kth_default_prob / q, 1., 2e-14);
            near(last.maturity_kth_default_prob / p, 1., 2e-14);
            if tie != Tie::LegacyMarginalAverage {
                near(first.protection_leg_npv / q, 0.15, 2e-14);
                near(last.protection_leg_npv / p, 0.95, 2e-14);
            }
            near(
                (first.protection_leg_npv + last.protection_leg_npv) / p,
                0.95 + 0.15 * 1.1,
                2e-14,
            );
        }
    }
}

#[test]
fn shared_clock_risk_requires_a_proven_tangent_and_keeps_the_correct_side() {
    use ql_ad::{TapeScope, TapeVar};
    let p = 0.1_f64;
    for (q, pv, delta, gamma) in [
        (
            p,
            0.095_911_673_670_462_15,
            -8.242_781_174_319_355e-5,
            1.490_504_127_191_385e-5,
        ),
        (
            p.next_up(),
            0.023_525_504_862_566_19,
            -0.000_771_395_365_981_213_1,
            0.000_139_592_071_617_766_3,
        ),
    ] {
        let c = Dual2::<1>::from_value;
        let v = raw_pair(
            c(p),
            c(q),
            Dual2::variable(10., 0),
            Tie::IssuerOrder,
            false,
            1,
        )
        .unwrap()
        .protection_leg_npv;
        let g = TapeScope::guard_with_hessian();
        let sys = TapeScope::with_active(|tx| tx.input(10.));
        let c = TapeVar::from_f64;
        let y = raw_pair(c(p), c(q), sys, Tie::IssuerOrder, false, 1)
            .unwrap()
            .protection_leg_npv;
        let (price, d, h) = g.stop().unwrap().value_grad_and_hessian(&y, &[sys]);
        for (z, d1, d2) in [(v.val, v.d1[0], v.d2[0][0]), (price, d[0], h[0][0])] {
            near(z, pv, 2e-15);
            near(d1, delta, 2e-15);
            near(d2, gamma, 2e-15);
        }
    }
    let guard = TapeScope::guard_with_hessian();
    let [a, b] = TapeScope::with_active(|tx| [tx.input(0.3), tx.input(0.3)]);
    let c = TapeVar::from_f64;
    let m = |sec| FactorCopulaFamily::MarshallOlkin {
        systemic_intensity: c(0.7),
        sector_intensities: vec![a, sec],
        sector_assignments: vec![0, 1],
    };
    let pool = [0.05, 0.85].map(|r| Issuer::from_single_horizon_prob(c(1.), c(r), c(0.1)));
    let eval = |s| {
        price(
            &schedule(1, vec![1.]),
            &pool,
            &m(s),
            &yc(c(0.)),
            Tie::IssuerOrder,
        )
    };
    let len = TapeScope::with_active(|tx| tx.len());
    assert!(eval(b).is_err());
    assert_eq!(TapeScope::with_active(|tx| tx.len()), len);
    let v = eval(a).unwrap().protection_leg_npv;
    let (price, grad, _) = guard.stop().unwrap().value_grad_and_hessian(&v, &[a, b]);
    assert!(price > 0. && grad[0].is_finite());
    assert_eq!(grad[1], 0.);
}

#[test]
fn one_sector_quote_can_drive_two_nested_operational_clocks() {
    use ql_ad::{Jet1, TapeScope, TapeVar};
    type J = Jet1<TapeVar>;
    let guard = TapeScope::guard_with_hessian();
    let [a, b] = TapeScope::with_active(|g| [J::variable(g.input(0.3)), J::variable(g.input(0.3))]);
    let c = J::from_f64;
    let pool = [0.05, 0.85].map(|r| Issuer::from_single_horizon_prob(c(1.), c(r), c(0.1)));
    let eval = |second| {
        price(
            &schedule(1, vec![1.]),
            &pool,
            &FactorCopulaFamily::MarshallOlkin {
                systemic_intensity: c(0.7),
                sector_intensities: vec![a, second],
                sector_assignments: vec![0, 1],
            },
            &yc(c(0.)),
            Tie::IssuerOrder,
        )
    };
    let before = TapeScope::with_active(|g| g.len());
    assert!(eval(b).is_err());
    assert_eq!(before, TapeScope::with_active(|g| g.len()));
    let v = eval(a).unwrap().protection_leg_npv;
    let adj = guard.stop().unwrap().gradient_from(v.v);
    near(v.dv.val(), adj.gradient(a.v), 1e-12);
    assert_eq!(adj.gradient(b.v), 0.);
}

#[test]
fn clock_derivatives_rounding_to_zero_do_not_prove_a_common_tangent() {
    type D = Dual2<2>;
    let c = D::from_value;
    let pool = [0.05, 0.85].map(|r| Issuer::from_single_horizon_prob(c(1.), c(r), c(0.1)));
    let eval = |a, b| {
        let model = FactorCopulaFamily::MarshallOlkin {
            systemic_intensity: c(1e200),
            sector_intensities: vec![a, b],
            sector_assignments: vec![0, 1],
        };
        price(
            &schedule(1, vec![1.]),
            &pool,
            &model,
            &yc(c(0.)),
            Tie::IssuerOrder,
        )
    };
    let a = D::variable(1., 0);
    assert!(eval(a, D::variable(1., 1)).is_err());
    near(eval(a, a).unwrap().protection_leg_npv.val, 0.095, 2e-15);
    near(
        eval(c(1.), c(0.)).unwrap().protection_leg_npv.val,
        0.015,
        2e-15,
    );
    near(
        eval(c(0.), c(1.)).unwrap().protection_leg_npv.val,
        0.095,
        2e-15,
    );
}

#[test]
fn different_rate_units_can_give_an_exact_operational_tie() {
    let model = FactorCopulaFamily::MarshallOlkin {
        systemic_intensity: 1.,
        sector_intensities: vec![2., 0.],
        sector_assignments: vec![0, 1],
    };
    let p = 0.5_f64;
    // -ln(.25)/4 = -ln(.5)/2. Total first-shock rate is 5 times that clock.
    let first = -(-5. * std::f64::consts::LN_2 / 2.).exp_m1();
    for (q, rule, share) in [
        (p, Tie::IssuerOrder, 0.79),
        (p, Tie::UniformTie, 0.71),
        (p.next_up(), Tie::IssuerOrder, 0.63),
    ] {
        let issuers = [
            Issuer::from_single_horizon_prob(1., 0.05, 0.75),
            Issuer::from_single_horizon_prob(1., 0.85, q),
        ];
        let value = price(&schedule(1, vec![1.]), &issuers, &model, &yc(0.), rule)
            .unwrap()
            .protection_leg_npv;
        near(value, first * share, 3e-15);
    }
}

#[test]
fn same_sector_crossing_does_not_depend_on_the_common_rate() {
    // Split each affine interval at the true crossing. On each side the
    // total rate is dx + dy + 10 d(max(x,y)), with the common loss paid
    // by the faster name. Integrate and discount at 0.25 and 0.75.
    type D = Dual2<3>;
    let c = D::from_f64;
    let names = [
        Issuer::from_horizon_probs(
            c(1.),
            c(0.05),
            vec![c(0.1), D::variable(0.2_f64.next_up(), 0)],
        ),
        Issuer::from_horizon_probs(c(1.), c(0.85), vec![c(0.1_f64.next_up()), c(0.2)]),
    ];
    for (sys, sec) in [(10., 0.), (0., 10.)] {
        let model = FactorCopulaFamily::MarshallOlkin {
            systemic_intensity: D::variable(sys, 1),
            sector_intensities: vec![D::variable(sec, 2)],
            sector_assignments: vec![0, 0],
        };
        let eval = |k| {
            price(
                &schedule(k, vec![0.5, 1.]),
                &names,
                &model,
                &yc(c(0.04)),
                Tie::IssuerOrder,
            )
            .unwrap()
            .protection_leg_npv
        };
        let v = eval(1);
        near(v.val, 0.093_075_214_701_659_63, 2e-15);
        near(v.d1[0] / 1e14, 5.466_752_704_583_802, 2e-14);
        near(v.d2[0][0] / 1e31, -2.673_236_088_183_763, 2e-14);
        for i in [1, 2] {
            near(v.d1[i], -0.000_984_166_078_273_001_2, 2e-16);
            near(v.d2[i][0] / 1e12, 5.609_527_341_483_579, 5e-14);
            near(v.d2[i][i], 0.000_177_701_549_802_509_9, 2e-16);
        }
        let last = eval(2);
        near(last.val, 0.122_579_275_701_084_79, 2e-15);
        near(v.d1[1] + last.d1[1], 0., 2e-16);
    }
}

#[test]
fn subnormal_rank_masses_and_dominant_shock_risk_survive_the_split() {
    let min = f64::from_bits(1);
    let z = raw_pair(1e-160, 1.1e-160, 0., Tie::IssuerOrder, false, 2).unwrap();
    // Two independent small probabilities. The product is representable,
    // but rounding each quadrature term on its own changes the total.
    assert_eq!(z.maturity_kth_default_prob, 1.1e-320);
    near(z.protection_leg_npv, 6.05e-321, 2. * min);
    // The true last default has probability 2p - [1-(1-p)^(3/2)],
    // strictly above half a probability unit when p is the least subnormal.
    let z = raw_pair(min, min, 1., Tie::IssuerOrder, false, 2).unwrap();
    assert_eq!(z.maturity_kth_default_prob, min);
    type D = Dual2<1>;
    for (p, d, h) in [
        (0.1, -9.362_815_992_163_755e-82, 1.872_563_198_432_751e-121),
        (1e-200, -9.5e-281, 1.9e-320),
    ] {
        let v = raw_pair(
            D::from_f64(p),
            D::from_f64(p * 1.1),
            D::variable(1e40, 0),
            Tie::IssuerOrder,
            false,
            1,
        )
        .unwrap()
        .protection_leg_npv;
        near(v.d1[0] / d, 1., 3e-14);
        near(v.d2[0][0], h, 3e-14 * h + 2. * min);
    }
}

#[test]
fn systemic_and_sector_marks_reach_count_loss_and_all_default_callers() {
    use ql_credit::{
        CreditIndexSwaptionSpec, LossAggregationMethod as Method, SurvivalProbabilityCurve,
        compute_portfolio_loss_distribution, inhomogeneous_kth_to_default_probabilities,
        price_credit_index_swaption,
    };
    let date = Date::from_ymd(2024, 5, 15).unwrap();
    for (sys, sec) in [(1e200, 0.), (0., 1e200)] {
        let model = FactorCopulaFamily::MarshallOlkin {
            systemic_intensity: sys,
            sector_intensities: vec![sec],
            sector_assignments: vec![0, 0],
        };
        for p in [0.1, 1e-200] {
            let names = [p, p * 1.1].map(|q: f64| {
                Issuer::from_survival_curve(
                    1.,
                    0.,
                    SurvivalProbabilityCurve::new(date, vec![1., 2.], vec![-(-q).ln_1p(), 0.]),
                )
            });
            let ranks = inhomogeneous_kth_to_default_probabilities(&names, &model, 1.).unwrap();
            near(ranks[0] / p, 1.1, 2e-14);
            near(ranks[1] / p, 1., 2e-14);
            let dist = compute_portfolio_loss_distribution(
                &names,
                &model,
                Method::MeanPreservingBucketing { buckets: 8 },
                1.,
            )
            .unwrap();
            near(dist.expected_loss / p, 1.05, 2e-14);
            near(dist.expected_tranche_loss(0.5, 1.) / p, 0.5, 2e-14);
            let spec = CreditIndexSwaptionSpec {
                notional: 1.,
                index_coupon: 0.01,
                strike_spread: 0.5,
                option_expiry: 1.,
                maturity: 2.,
                payment_times: vec![2.],
                spread_volatility: 0.,
                is_payer: true,
                include_fep: true,
            };
            // Out of the money except for the all-default payment.
            let v = price_credit_index_swaption(&spec, &names, &model, &yc(0.)).unwrap();
            near(v.npv / p, 1., 2e-14);
            near(v.front_end_protection_pv / p, 1.05, 2e-14);
        }
    }
}
