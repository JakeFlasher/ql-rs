use ql_ad::{
    BoxEqualityQpSpec, Dual, Dual2, KktQpIftError, Real, TapeScope, TapeVar,
    try_solve_box_equality_qp_ift,
};

fn build_portfolio_qp<T: Real>(h00: T, c1: T, budget: T, lo0: T, hi2: T) -> BoxEqualityQpSpec<T> {
    // Four assets share one budget. At the test point the first hits
    // its lower bound and the third hits its upper bound.
    BoxEqualityQpSpec {
        hessian: vec![
            vec![
                h00,
                T::from_f64(0.25),
                T::from_f64(0.10),
                T::from_f64(-0.05),
            ],
            vec![
                T::from_f64(0.25),
                T::from_f64(1.70),
                T::from_f64(-0.15),
                T::from_f64(0.20),
            ],
            vec![
                T::from_f64(0.10),
                T::from_f64(-0.15),
                T::from_f64(1.50),
                T::from_f64(0.10),
            ],
            vec![
                T::from_f64(-0.05),
                T::from_f64(0.20),
                T::from_f64(0.10),
                T::from_f64(1.90),
            ],
        ],
        linear: vec![T::from_f64(2.4), c1, T::from_f64(-2.8), T::from_f64(-0.1)],
        eq_mat: vec![vec![T::one(), T::one(), T::one(), T::one()]],
        eq_rhs: vec![budget],
        lower: vec![
            Some(lo0),
            Some(T::from_f64(0.0)),
            Some(T::from_f64(0.0)),
            None,
        ],
        upper: vec![
            Some(T::from_f64(0.9)),
            Some(T::from_f64(0.9)),
            Some(hi2),
            Some(T::from_f64(0.9)),
        ],
    }
}

#[test]
fn nested_quadratic_optimizer_follows_inverse_curvature() {
    use ql_ad::Jet1;
    let h = Jet1::<Dual2<1>>::variable(Dual2::variable(2., 0));
    // min h x²/2 − x has x = 1/h throughout this smooth branch.
    let result = try_solve_box_equality_qp_ift(&BoxEqualityQpSpec {
        hessian: vec![vec![h]],
        linear: vec![Jet1::from_f64(-1.)],
        eq_mat: vec![],
        eq_rhs: vec![],
        lower: vec![None],
        upper: vec![None],
    })
    .unwrap();
    assert_eq!(result.solution[0].dv.d2[0][0], -3. / 8.);
}

#[test]
fn active_set_kkt_qp_ift_recovers_exact_first_and_second_derivatives_and_rolls_back_tape() {
    let base = [2.2_f64, 0.15, 1.0, 0.12, 0.48];
    let rep0 = try_solve_box_equality_qp_ift(&build_portfolio_qp(
        base[0], base[1], base[2], base[3], base[4],
    ))
    .unwrap();

    // Active face: asset 0 at lower bound (0.12), asset 2 at upper bound (0.48), assets 1 & 3 free!
    assert_eq!(rep0.active_lower, vec![true, false, false, false]);
    assert_eq!(rep0.active_upper, vec![false, false, true, false]);
    assert!(rep0.kkt_max_error < 1e-13, "kkt_err={}", rep0.kkt_max_error);
    assert!((rep0.solution[0] - 0.12).abs() < 1e-15);
    assert!((rep0.solution[2] - 0.48).abs() < 1e-15);
    assert!((rep0.solution.iter().sum::<f64>() - 1.0).abs() < 1e-14);
    assert!(rep0.box_multipliers[0] < -1e-2);
    assert!(rep0.box_multipliers[2] > 1e-2);
    assert_eq!(rep0.box_multipliers[1], 0.0);
    assert_eq!(rep0.box_multipliers[3], 0.0);

    // 1. Dual2<5> exact first AND second derivatives (including cross-Hessian d^2 theta / dq_a dq_b
    // and d^2 objective / dq_a dq_b across H, c, d, lower, upper!) vs central finite differences.
    let q_d2 = [
        Dual2::<5>::variable(base[0], 0),
        Dual2::<5>::variable(base[1], 1),
        Dual2::<5>::variable(base[2], 2),
        Dual2::<5>::variable(base[3], 3),
        Dual2::<5>::variable(base[4], 4),
    ];
    let rep_d2 = try_solve_box_equality_qp_ift(&build_portfolio_qp(
        q_d2[0], q_d2[1], q_d2[2], q_d2[3], q_d2[4],
    ))
    .unwrap();

    // Dual<5> first-order parity with Dual2<5>.
    let q_d1 = [
        Dual::<5>::variable(base[0], 0),
        Dual::<5>::variable(base[1], 1),
        Dual::<5>::variable(base[2], 2),
        Dual::<5>::variable(base[3], 3),
        Dual::<5>::variable(base[4], 4),
    ];
    let rep_d1 = try_solve_box_equality_qp_ift(&build_portfolio_qp(
        q_d1[0], q_d1[1], q_d1[2], q_d1[3], q_d1[4],
    ))
    .unwrap();

    for i in 0..4 {
        assert!((rep_d2.solution[i].val - rep0.solution[i]).abs() < 1e-14);
        assert!((rep_d1.solution[i].val - rep0.solution[i]).abs() < 1e-14);
        for p in 0..5 {
            assert!((rep_d1.solution[i].d[p] - rep_d2.solution[i].d1[p]).abs() < 1e-13);
        }
    }

    let eval_f64 = |q: &[f64; 5]| {
        try_solve_box_equality_qp_ift(&build_portfolio_qp(q[0], q[1], q[2], q[3], q[4])).unwrap()
    };
    let eps = 1e-5_f64;
    for a in 0..5 {
        let mut qp = base;
        let mut qm = base;
        qp[a] += eps;
        qm[a] -= eps;
        let rp = eval_f64(&qp);
        let rm = eval_f64(&qm);
        let fd_obj_g = (rp.objective - rm.objective) / (2.0 * eps);
        assert!(
            (rep_d2.objective.d1[a] - fd_obj_g).abs() < 1e-9,
            "obj grad[{a}]: ad={} vs fd={fd_obj_g}",
            rep_d2.objective.d1[a]
        );
        for i in 0..4 {
            let fd_th = (rp.solution[i] - rm.solution[i]) / (2.0 * eps);
            let fd_mu = (rp.box_multipliers[i] - rm.box_multipliers[i]) / (2.0 * eps);
            assert!((rep_d2.solution[i].d1[a] - fd_th).abs() < 1e-9);
            assert!((rep_d2.box_multipliers[i].d1[a] - fd_mu).abs() < 1e-9);
        }
        for b in 0..=a {
            let mut qpp = base;
            let mut qpm = base;
            let mut qmp = base;
            let mut qmm = base;
            qpp[a] += eps;
            qpp[b] += eps;
            qpm[a] += eps;
            qpm[b] -= eps;
            qmp[a] -= eps;
            qmp[b] += eps;
            qmm[a] -= eps;
            qmm[b] -= eps;
            let rpp = eval_f64(&qpp);
            let rpm = eval_f64(&qpm);
            let rmp = eval_f64(&qmp);
            let rmm = eval_f64(&qmm);
            let fd_obj_h =
                (rpp.objective - rpm.objective - rmp.objective + rmm.objective) / (4.0 * eps * eps);
            assert!(
                (rep_d2.objective.d2[a][b] - fd_obj_h).abs() < 2e-6,
                "obj hess[{a},{b}]: ad={} vs fd={fd_obj_h}",
                rep_d2.objective.d2[a][b]
            );
            for i in 0..4 {
                let fd_th_h = (rpp.solution[i] - rpm.solution[i] - rmp.solution[i]
                    + rmm.solution[i])
                    / (4.0 * eps * eps);
                assert!(
                    (rep_d2.solution[i].d2[a][b] - fd_th_h).abs() < 2e-6,
                    "theta[{i}] hess[{a},{b}]: ad={} vs fd={fd_th_h}",
                    rep_d2.solution[i].d2[a][b]
                );
            }
        }
    }

    // 2. TapeVar reverse-mode gradient parity + TapeScope::rollback_on_err zero-leak verification.
    let guard = TapeScope::guard_with_capacity(2048);
    let tv: Vec<TapeVar> = base
        .iter()
        .map(|&v| TapeScope::with_active(|t| t.input(v)))
        .collect();
    let rep_tv =
        try_solve_box_equality_qp_ift(&build_portfolio_qp(tv[0], tv[1], tv[2], tv[3], tv[4]))
            .unwrap();
    let loss = rep_tv.objective + rep_tv.solution[1] * 0.7 - rep_tv.eq_multipliers[0] * 0.3;
    let adj = TapeScope::gradient_from(loss);
    for a in 0..5 {
        let expected = rep_d2.objective.d1[a] + 0.7 * rep_d2.solution[1].d1[a]
            - 0.3 * rep_d2.eq_multipliers[0].d1[a];
        let g = adj.gradient(tv[a]);
        assert!(
            (g - expected).abs() < 1e-12,
            "tape grad[{a}]: got {g} vs {expected}"
        );
    }

    // Error contracts & tape rollback on degenerate active-set kink, infeasible bounds, and non-convex H.
    let snap = TapeScope::with_active(|t| t.len());
    // Degenerate kink: min 0.5 * theta^2 s.t. theta >= 0 has theta* = 0 AND multiplier mu* = 0!
    let kink_spec = BoxEqualityQpSpec {
        hessian: vec![vec![tv[0]]],
        linear: vec![TapeVar::from_f64(0.0)],
        eq_mat: vec![],
        eq_rhs: vec![],
        lower: vec![Some(TapeVar::from_f64(0.0))],
        upper: vec![None],
    };
    assert_eq!(
        try_solve_box_equality_qp_ift(&kink_spec).unwrap_err(),
        KktQpIftError::DegenerateActiveSet
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);

    // Infeasible equality vs box: theta_0 + theta_1 = 5.0 with theta_i <= 1.0.
    let infeas = BoxEqualityQpSpec {
        hessian: vec![
            vec![tv[0], TapeVar::from_f64(0.0)],
            vec![TapeVar::from_f64(0.0), tv[0]],
        ],
        linear: vec![TapeVar::from_f64(0.0), TapeVar::from_f64(0.0)],
        eq_mat: vec![vec![TapeVar::from_f64(1.0), TapeVar::from_f64(1.0)]],
        eq_rhs: vec![TapeVar::from_f64(5.0)],
        lower: vec![Some(TapeVar::from_f64(0.0)), Some(TapeVar::from_f64(0.0))],
        upper: vec![Some(TapeVar::from_f64(1.0)), Some(TapeVar::from_f64(1.0))],
    };
    assert_eq!(
        try_solve_box_equality_qp_ift(&infeas).unwrap_err(),
        KktQpIftError::InfeasibleBounds
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);

    // Non-convex free Hessian rejected with SingularReducedKkt.
    let nonconvex = BoxEqualityQpSpec {
        hessian: vec![vec![-1.0_f64]],
        linear: vec![0.0_f64],
        eq_mat: vec![],
        eq_rhs: vec![],
        lower: vec![None],
        upper: vec![None],
    };
    assert_eq!(
        try_solve_box_equality_qp_ift(&nonconvex).unwrap_err(),
        KktQpIftError::SingularReducedKkt
    );

    if let Some(mut t) = guard.stop() {
        t.clear();
    }
}

fn assert_jet<const N: usize>(actual: Dual2<N>, expected: Dual2<N>) {
    assert_eq!(actual.into_parts(), expected.into_parts());
}

#[test]
fn square_full_rank_equalities_pin_a_linear_objective_and_its_adjoint() {
    let c = Dual2::<1>::from_value;
    let mut qp = BoxEqualityQpSpec {
        hessian: vec![vec![c(0.); 2]; 2],
        linear: vec![c(-0.5), c(-0.25)],
        eq_mat: vec![vec![c(1.), c(1.)], vec![c(1.), c(-1.)]],
        eq_rhs: vec![Dual2::variable(1., 0), c(0.)],
        lower: vec![Some(c(0.)); 2],
        upper: vec![Some(c(1.)); 2],
    };
    let report = try_solve_box_equality_qp_ift(&qp).unwrap();
    assert_eq!(report.solution.len(), 2);
    assert_eq!(report.eq_multipliers.len(), 2);
    for &x in &report.solution {
        assert_jet(x, qp.eq_rhs[0] * 0.5);
    }
    assert_jet(report.eq_multipliers[0], c(0.375));
    assert_jet(report.eq_multipliers[1], c(0.125));
    assert_jet(report.objective, qp.eq_rhs[0] * -0.375);
    qp.upper[0] = Some(c(0.5));
    assert_eq!(
        try_solve_box_equality_qp_ift(&qp),
        Err(KktQpIftError::DegenerateActiveSet)
    );
    qp.upper[0] = Some(c(0.4));
    assert_eq!(
        try_solve_box_equality_qp_ift(&qp),
        Err(KktQpIftError::InfeasibleBounds)
    );
}

#[test]
fn common_qp_units_do_not_change_the_active_face_or_solution_jet() {
    let c = Dual2::<2>::from_value;
    let price = Dual2::<2>::variable(-0.5, 0);
    let budget = Dual2::<2>::variable(1., 1);
    for scale in [1., 1e-310, 1e308] {
        let qp = BoxEqualityQpSpec {
            hessian: vec![vec![c(scale), c(0.)], vec![c(0.), c(scale)]],
            linear: vec![price * scale, c(-0.25 * scale)],
            eq_mat: vec![vec![c(scale), c(scale)]],
            eq_rhs: vec![budget * scale],
            lower: vec![Some(c(0.)); 2],
            upper: vec![Some(c(1.)); 2],
        };
        let r = try_solve_box_equality_qp_ift(&qp).unwrap();
        let w = (budget - price - 0.25) * 0.5;
        let v = budget - w;
        let objective = (w * w + v * v) * 0.5 + w * price - v * 0.25;
        for (a, b) in [
            (r.solution[0], w),
            (r.solution[1], v),
            (r.eq_multipliers[0], c(0.25) - v),
            (r.objective / scale, objective),
        ] {
            assert!((a.val - b.val).abs() <= 2e-13);
            for i in 0..2 {
                assert!((a.d1[i] - b.d1[i]).abs() <= 2e-13);
                for j in 0..2 {
                    assert!((a.d2[i][j] - b.d2[i][j]).abs() <= 2e-13);
                }
            }
        }
    }
}

#[test]
fn kkt_qp_ift_handles_extreme_scales_narrow_boxes_and_large_bounds() {
    // 1. Daily covariance scale: H = [[1e-4]], c = [1e-7], l = [Some(0.0)] -> active lower.
    let daily_spec = BoxEqualityQpSpec {
        hessian: vec![vec![Dual2::<2>::variable(1e-4, 0)]],
        linear: vec![Dual2::<2>::variable(1e-7, 1)],
        eq_mat: vec![],
        eq_rhs: vec![],
        lower: vec![Some(Dual2::<2>::from_f64(0.0))],
        upper: vec![None],
    };
    let daily = try_solve_box_equality_qp_ift(&daily_spec).unwrap();
    assert_eq!(daily.active_lower, vec![true]);
    assert_eq!(daily.active_upper, vec![false]);
    assert_eq!(daily.solution[0].val, 0.0);
    assert!((daily.box_multipliers[0].val + 1e-7).abs() < 1e-20);
    assert!((daily.box_multipliers[0].d1[1] + 1.0).abs() < 1e-13);

    // 2a. Large Hessian with simplex equality: H = diag(1e8, 1e8), c = [0, -0.98e8], sum = 1, l = 0.
    // Exact interior optimum: theta = [0.01, 0.99], d theta_0 / d c_1 = 0.5e-8.
    let large_h_eq = BoxEqualityQpSpec {
        hessian: vec![
            vec![Dual2::<1>::from_f64(1e8), Dual2::<1>::from_f64(0.0)],
            vec![Dual2::<1>::from_f64(0.0), Dual2::<1>::from_f64(1e8)],
        ],
        linear: vec![Dual2::<1>::from_f64(0.0), Dual2::<1>::variable(-0.98e8, 0)],
        eq_mat: vec![vec![Dual2::<1>::one(), Dual2::<1>::one()]],
        eq_rhs: vec![Dual2::<1>::one()],
        lower: vec![Some(Dual2::<1>::zero()), Some(Dual2::<1>::zero())],
        upper: vec![None, None],
    };
    let rep_lhe = try_solve_box_equality_qp_ift(&large_h_eq).unwrap();
    assert_eq!(rep_lhe.active_lower, vec![false, false]);
    assert_eq!(rep_lhe.active_upper, vec![false, false]);
    assert!((rep_lhe.solution[0].val - 0.01).abs() < 1e-13);
    assert!((rep_lhe.solution[1].val - 0.99).abs() < 1e-13);
    assert!((rep_lhe.solution[0].d1[0] - 0.5e-8).abs() < 1e-18);
    assert!((rep_lhe.solution[1].d1[0] + 0.5e-8).abs() < 1e-18);

    // 2b. Large Hessian in [0, 1]: H = [[1e10]], c = [-5e9], box [0, 1] -> free theta* = 0.5.
    let large_h_box = BoxEqualityQpSpec {
        hessian: vec![vec![Dual2::<2>::variable(1e10, 0)]],
        linear: vec![Dual2::<2>::variable(-5e9, 1)],
        eq_mat: vec![],
        eq_rhs: vec![],
        lower: vec![Some(Dual2::<2>::from_f64(0.0))],
        upper: vec![Some(Dual2::<2>::from_f64(1.0))],
    };
    let rep_lhb = try_solve_box_equality_qp_ift(&large_h_box).unwrap();
    assert_eq!(rep_lhb.active_lower, vec![false]);
    assert_eq!(rep_lhb.active_upper, vec![false]);
    assert!((rep_lhb.solution[0].val - 0.5).abs() < 1e-13);
    assert!((rep_lhb.solution[0].d1[0] + 0.5e-10).abs() < 1e-22);
    assert!((rep_lhb.solution[0].d1[1] + 1e-10).abs() < 1e-22);

    // 3a. Narrow box [0, 1e-8] with c = [-10.0] -> upper active at 1e-8.
    let narrow_upper = BoxEqualityQpSpec {
        hessian: vec![vec![Dual2::<1>::from_f64(1.0)]],
        linear: vec![Dual2::<1>::from_f64(-10.0)],
        eq_mat: vec![],
        eq_rhs: vec![],
        lower: vec![Some(Dual2::<1>::from_f64(0.0))],
        upper: vec![Some(Dual2::<1>::variable(1e-8, 0))],
    };
    let rep_nu = try_solve_box_equality_qp_ift(&narrow_upper).unwrap();
    assert_eq!(rep_nu.active_lower, vec![false]);
    assert_eq!(rep_nu.active_upper, vec![true]);
    assert!((rep_nu.solution[0].val - 1e-8).abs() < 1e-22);
    assert!((rep_nu.solution[0].d1[0] - 1.0).abs() < 1e-13);
    assert!((rep_nu.box_multipliers[0].val - (10.0 - 1e-8)).abs() < 1e-12);
    assert!((rep_nu.box_multipliers[0].d1[0] + 1.0).abs() < 1e-13);

    // 3b. Narrow box [0, 1e-8] with c = [-0.5e-8] -> free midpoint at 0.5e-8.
    let narrow_mid = BoxEqualityQpSpec {
        hessian: vec![vec![Dual2::<1>::from_f64(1.0)]],
        linear: vec![Dual2::<1>::variable(-0.5e-8, 0)],
        eq_mat: vec![],
        eq_rhs: vec![],
        lower: vec![Some(Dual2::<1>::from_f64(0.0))],
        upper: vec![Some(Dual2::<1>::from_f64(1e-8))],
    };
    let rep_nm = try_solve_box_equality_qp_ift(&narrow_mid).unwrap();
    assert_eq!(rep_nm.active_lower, vec![false]);
    assert_eq!(rep_nm.active_upper, vec![false]);
    assert!((rep_nm.solution[0].val - 0.5e-8).abs() < 1e-21);
    assert!((rep_nm.solution[0].d1[0] + 1.0).abs() < 1e-13);

    // 4. Large lower bound l = [Some(1e9 + 0.1234567), None, None] preserves full precision.
    let l0 = 1e9_f64 + 0.1234567;
    let large_bound = BoxEqualityQpSpec {
        hessian: vec![
            vec![
                Dual2::<1>::from_f64(2.0),
                Dual2::<1>::zero(),
                Dual2::<1>::zero(),
            ],
            vec![
                Dual2::<1>::zero(),
                Dual2::<1>::from_f64(3.0),
                Dual2::<1>::zero(),
            ],
            vec![
                Dual2::<1>::zero(),
                Dual2::<1>::zero(),
                Dual2::<1>::from_f64(4.0),
            ],
        ],
        linear: vec![
            Dual2::<1>::from_f64(1.0),
            Dual2::<1>::from_f64(-6.0),
            Dual2::<1>::from_f64(8.0),
        ],
        eq_mat: vec![],
        eq_rhs: vec![],
        lower: vec![Some(Dual2::<1>::variable(l0, 0)), None, None],
        upper: vec![None, None, None],
    };
    let rep_lb = try_solve_box_equality_qp_ift(&large_bound).unwrap();
    assert_eq!(rep_lb.active_lower, vec![true, false, false]);
    assert_eq!(rep_lb.active_upper, vec![false, false, false]);
    assert_eq!(rep_lb.solution[0].val, l0);
    assert!((rep_lb.solution[1].val - 2.0).abs() < 1e-13);
    assert!((rep_lb.solution[2].val + 2.0).abs() < 1e-13);
    assert!((rep_lb.solution[0].d1[0] - 1.0).abs() < 1e-13);
    assert!((rep_lb.box_multipliers[0].d1[0] + 2.0).abs() < 1e-12);

    // 5. Tiny-scale QP: H = 1e-12 * I_2, E = [[1e-12, 1e-12]], d = [1e-12] (with box l = 0).
    let tiny_scale = BoxEqualityQpSpec {
        hessian: vec![
            vec![Dual2::<1>::from_f64(1e-12), Dual2::<1>::zero()],
            vec![Dual2::<1>::zero(), Dual2::<1>::from_f64(1e-12)],
        ],
        linear: vec![Dual2::<1>::zero(), Dual2::<1>::zero()],
        eq_mat: vec![vec![
            Dual2::<1>::from_f64(1e-12),
            Dual2::<1>::from_f64(1e-12),
        ]],
        eq_rhs: vec![Dual2::<1>::variable(1e-12, 0)],
        lower: vec![Some(Dual2::<1>::zero()), Some(Dual2::<1>::zero())],
        upper: vec![None, None],
    };
    let rep_ts = try_solve_box_equality_qp_ift(&tiny_scale).unwrap();
    assert_eq!(rep_ts.active_lower, vec![false, false]);
    assert!((rep_ts.solution[0].val - 0.5).abs() < 1e-12);
    assert!((rep_ts.solution[1].val - 0.5).abs() < 1e-12);
    assert!((rep_ts.eq_multipliers[0].val + 0.5).abs() < 1e-12);
    assert!((rep_ts.solution[0].d1[0] - 0.5e12).abs() < 1.0);
}

#[test]
fn kkt_qp_ift_rejects_concave_unbounded_inconsistent_and_rank_deficient_qps() {
    // 1. Concave box QP: H = [[-1.0]], c = [-10.0], box [-1, 1] -> SingularReducedKkt.
    let concave_box = BoxEqualityQpSpec {
        hessian: vec![vec![-1.0_f64]],
        linear: vec![-10.0_f64],
        eq_mat: vec![],
        eq_rhs: vec![],
        lower: vec![Some(-1.0_f64)],
        upper: vec![Some(1.0_f64)],
    };
    assert_eq!(
        try_solve_box_equality_qp_ift(&concave_box).unwrap_err(),
        KktQpIftError::SingularReducedKkt
    );

    // 2a. Inconsistent equalities without box bounds: E = [[1, 1], [1, 1]], d = [1, 2] -> InfeasibleBounds.
    let incons_no_box = BoxEqualityQpSpec {
        hessian: vec![vec![1.0_f64, 0.0], vec![0.0, 1.0]],
        linear: vec![0.0, 0.0],
        eq_mat: vec![vec![1.0, 1.0], vec![1.0, 1.0]],
        eq_rhs: vec![1.0, 2.0],
        lower: vec![None, None],
        upper: vec![None, None],
    };
    assert_eq!(
        try_solve_box_equality_qp_ift(&incons_no_box).unwrap_err(),
        KktQpIftError::InfeasibleBounds
    );

    // 2b. Inconsistent equalities with box bounds: E = [[1, 1], [1, 1]], d = [1, 2] -> InfeasibleBounds.
    let incons_with_box = BoxEqualityQpSpec {
        hessian: vec![vec![1.0_f64, 0.0], vec![0.0, 1.0]],
        linear: vec![0.0, 0.0],
        eq_mat: vec![vec![1.0, 1.0], vec![1.0, 1.0]],
        eq_rhs: vec![1.0, 2.0],
        lower: vec![Some(0.0), Some(0.0)],
        upper: vec![Some(10.0), Some(10.0)],
    };
    assert_eq!(
        try_solve_box_equality_qp_ift(&incons_with_box).unwrap_err(),
        KktQpIftError::InfeasibleBounds
    );

    // 3. Redundant consistent equalities: E = [[1, 1, 1], [1, 1, 1]], d = [1, 1] -> SingularReducedKkt.
    let redundant_eq = BoxEqualityQpSpec {
        hessian: vec![
            vec![1.0_f64, 0.0, 0.0],
            vec![0.0, 1.0, 0.0],
            vec![0.0, 0.0, 1.0],
        ],
        linear: vec![0.0, 0.0, 0.0],
        eq_mat: vec![vec![1.0, 1.0, 1.0], vec![1.0, 1.0, 1.0]],
        eq_rhs: vec![1.0, 1.0],
        lower: vec![Some(0.0), Some(0.0), Some(0.0)],
        upper: vec![None, None, None],
    };
    assert_eq!(
        try_solve_box_equality_qp_ift(&redundant_eq).unwrap_err(),
        KktQpIftError::SingularReducedKkt
    );

    // 4. Unbounded linear problem: H = [[0.0]], c = [-1.0], l = [Some(0.0)] -> SingularReducedKkt.
    let unbounded = BoxEqualityQpSpec {
        hessian: vec![vec![0.0_f64]],
        linear: vec![-1.0_f64],
        eq_mat: vec![],
        eq_rhs: vec![],
        lower: vec![Some(0.0_f64)],
        upper: vec![None],
    };
    assert_eq!(
        try_solve_box_equality_qp_ift(&unbounded).unwrap_err(),
        KktQpIftError::SingularReducedKkt
    );
}

#[test]
fn kkt_qp_ift_mehrotra_cycle_overactivated_polish_and_tiny_scales() {
    // 1. Mehrotra corrector damping + feasible polish fallback.
    let cycle_spec = BoxEqualityQpSpec {
        hessian: vec![
            vec![
                Dual2::<1>::from_f64(3.288_975_433_421_34e-4),
                Dual2::<1>::from_f64(1.015_298_105_301_545_7e-4),
            ],
            vec![
                Dual2::<1>::from_f64(1.015_298_105_301_545_7e-4),
                Dual2::<1>::from_f64(7.407_385_912_707_499e-5),
            ],
        ],
        linear: vec![
            Dual2::<1>::variable(-8.308_109_770_862_256e-6, 0),
            Dual2::<1>::from_f64(-1.450_025_460_587_954_7e-6),
        ],
        eq_mat: vec![vec![
            Dual2::<1>::from_f64(-0.570_455_151_713_106_5),
            Dual2::<1>::from_f64(-0.133_204_262_115_510_29),
        ]],
        eq_rhs: vec![Dual2::<1>::from_f64(0.011_317_732_950_953_02)],
        lower: vec![None, None],
        upper: vec![
            Some(Dual2::<1>::from_f64(8.050_547_719_284_859e-4)),
            Some(Dual2::<1>::from_f64(7.747_336_431_336_282e-3)),
        ],
    };
    let rep_cycle = try_solve_box_equality_qp_ift(&cycle_spec).unwrap();
    assert_eq!(rep_cycle.active_lower, vec![false, false]);
    assert_eq!(rep_cycle.active_upper, vec![false, false]);
    assert!((rep_cycle.solution[0].val - (-0.019_843_429_85)).abs() < 1e-8);
    assert!((rep_cycle.solution[1].val - 1.541_868_8e-5).abs() < 1e-8);
    assert!(rep_cycle.kkt_max_error < 1e-12);
    assert!(rep_cycle.solution.iter().all(|v| v.all_lanes_finite()));

    // 2. Over-activated IPM bounds released during polish instead of premature SingularReducedKkt.
    let simplex_overact = BoxEqualityQpSpec {
        hessian: vec![
            vec![1.0_f64, 0.0, 0.0],
            vec![0.0, 1.0, 0.0],
            vec![0.0, 0.0, 1.0],
        ],
        linear: vec![-3.0_f64, 1.0, 0.0],
        eq_mat: vec![vec![1.0, 1.0, 0.0], vec![0.0, 0.0, 1.0]],
        eq_rhs: vec![1.0, 0.5],
        lower: vec![Some(0.0), Some(0.0), Some(0.0)],
        upper: vec![Some(1.0), None, None],
    };
    // Both u_0 = 1 and l_1 = 0 touch at (1, 0, 0.5), so releasing the redundant active bound
    // cleanly reaches DegenerateActiveSet instead of premature SingularReducedKkt!
    assert_eq!(
        try_solve_box_equality_qp_ift(&simplex_overact).unwrap_err(),
        KktQpIftError::DegenerateActiveSet
    );
    // With u_0 = 1.5 (strictly inactive), non-degenerate optimum is (1.0, 0.0, 0.5).
    let mut simplex_clean = simplex_overact;
    simplex_clean.upper[0] = Some(1.5);
    let rep_simplex = try_solve_box_equality_qp_ift(&simplex_clean).unwrap();
    assert!((rep_simplex.solution[0] - 1.0).abs() < 1e-12);
    assert!((rep_simplex.solution[1] - 0.0).abs() < 1e-12);
    assert!((rep_simplex.solution[2] - 0.5).abs() < 1e-12);
    assert_eq!(rep_simplex.active_lower, vec![false, true, false]);

    // 3. Tiny-scale QPs: H = [[1e-100]], c = [1e-100] and H = [[1.0]], c = [1e-300].
    let tiny_100 = BoxEqualityQpSpec {
        hessian: vec![vec![1e-100_f64]],
        linear: vec![1e-100_f64],
        eq_mat: vec![],
        eq_rhs: vec![],
        lower: vec![Some(0.0)],
        upper: vec![None],
    };
    let rep_100 = try_solve_box_equality_qp_ift(&tiny_100).unwrap();
    assert_eq!(rep_100.active_lower, vec![true]);
    assert_eq!(rep_100.solution[0], 0.0);
    assert!((rep_100.box_multipliers[0] + 1e-100).abs() <= 1e-112);

    let tiny_300 = BoxEqualityQpSpec {
        hessian: vec![vec![1.0_f64]],
        linear: vec![1e-300_f64],
        eq_mat: vec![],
        eq_rhs: vec![],
        lower: vec![Some(0.0)],
        upper: vec![None],
    };
    let rep_300 = try_solve_box_equality_qp_ift(&tiny_300).unwrap();
    assert_eq!(rep_300.active_lower, vec![true]);
    assert_eq!(rep_300.solution[0], 0.0);
    assert!((rep_300.box_multipliers[0] + 1e-300).abs() <= 1e-312);
}

fn independent_equations<T: Real>(u: f64, v: f64, cost: T, budget: T) -> BoxEqualityQpSpec<T> {
    let c = T::from_f64;
    BoxEqualityQpSpec {
        hessian: vec![
            vec![c(1.), c(0.), c(0.)],
            vec![c(0.), c(1.), c(0.)],
            vec![c(0.), c(0.), c(1.)],
        ],
        linear: vec![cost, c(0.), c(0.)],
        eq_mat: vec![vec![c(u), c(u), c(0.)], vec![c(0.), c(0.), c(v)]],
        eq_rhs: vec![budget * u, c(0.25 * v)],
        lower: vec![Some(c(0.)), None, None],
        upper: vec![Some(c(1e20)), None, None],
    }
}

#[test]
fn each_equality_keeps_its_own_units_in_the_solution_and_multipliers() {
    for exponent in [-600, -24, 0, 24, 600] {
        let (u, v) = (2f64.powi(exponent), 2f64.powi(-exponent));
        for price in [0.5, 2.] {
            let cost = Dual2::<2>::variable(price, 0);
            let budget = Dual2::variable(1., 1);
            let qp = independent_equations(u, v, cost, budget);
            let report = try_solve_box_equality_qp_ift(&qp).unwrap();
            let x = if price > 1. {
                Dual2::zero()
            } else {
                (budget - cost) * 0.5
            };
            let y = budget - x;
            let objective = (x * x + y * y + 0.0625) * 0.5 + cost * x;
            assert_eq!(report.active_lower, [price > 1., false, false]);
            assert_eq!(report.solution.len(), 3);
            assert_jet(report.solution[0], x);
            assert_jet(report.solution[1], y);
            assert_jet(report.solution[2], Dual2::from_value(0.25));
            assert_jet(report.eq_multipliers[0] * u, -y);
            assert_jet(report.eq_multipliers[1] * v, Dual2::from_value(-0.25));
            assert_jet(report.box_multipliers[0], y - x - cost);
            assert_jet(report.objective, objective);
            assert_eq!(report.kkt_max_error, 0.);

            let guard = TapeScope::guard_with_hessian();
            let vars = TapeScope::with_active(|t| [t.input(price), t.input(1.)]);
            let qp = independent_equations(u, v, vars[0], vars[1]);
            let taped = try_solve_box_equality_qp_ift(&qp).unwrap();
            let out = taped.objective + taped.eq_multipliers[0] * u;
            let mut t = guard.stop().unwrap();
            let actual = t.value_grad_and_hessian(&out, &vars);
            t.clear();
            let expected = objective - y;
            assert_eq!(
                actual,
                (
                    expected.val,
                    expected.d1.to_vec(),
                    expected.d2.map(Vec::from).to_vec()
                )
            );
        }
    }
}

#[test]
fn independent_rescaling_preserves_rank_and_feasibility_failures() {
    let (u, v) = (1e100, 1e-100);
    let mut qp = independent_equations(u, v, 0.5, 1.);
    qp.eq_mat[1] = vec![v, v, 0.];
    assert_eq!(
        try_solve_box_equality_qp_ift(&qp),
        Err(KktQpIftError::InfeasibleBounds)
    );
    qp.eq_rhs[1] = v;
    assert_eq!(
        try_solve_box_equality_qp_ift(&qp),
        Err(KktQpIftError::SingularReducedKkt)
    );
}

#[test]
fn distant_box_faces_do_not_change_the_local_optimum_or_hide_a_kink() {
    for far in [1e10, 1e100, f64::MAX] {
        let mut spec = BoxEqualityQpSpec {
            hessian: vec![vec![1.]],
            linear: vec![-1.],
            eq_mat: vec![],
            eq_rhs: vec![],
            lower: vec![Some(0.)],
            upper: vec![Some(far)],
        };
        let report = try_solve_box_equality_qp_ift(&spec).unwrap();
        assert_eq!(report.solution, [1.]);
        assert_eq!(report.active_lower, [false]);
        spec.linear[0] = 1.;
        let report = try_solve_box_equality_qp_ift(&spec).unwrap();
        assert_eq!(report.solution, [0.]);
        assert_eq!(report.box_multipliers, [-1.]);
        spec.linear[0] = 0.;
        assert_eq!(
            try_solve_box_equality_qp_ift(&spec),
            Err(KktQpIftError::DegenerateActiveSet)
        );
        spec.lower[0] = Some(-far);
        assert_eq!(try_solve_box_equality_qp_ift(&spec).unwrap().solution, [0.]);
    }
}

#[test]
fn an_equality_can_pin_a_finite_objective_above_the_unhalved_square_range() {
    let c = TapeVar::from_f64;
    let guard = TapeScope::guard_with_hessian();
    let [x, overflow] = TapeScope::with_active(|t| [t.input(1.8e154), t.input(2e154)]);
    let mut spec = BoxEqualityQpSpec {
        hessian: vec![vec![c(1.)]],
        linear: vec![c(0.)],
        eq_mat: vec![vec![c(1.)]],
        eq_rhs: vec![overflow],
        lower: vec![None],
        upper: vec![None],
    };
    TapeScope::set_mark();
    let snapshot = TapeScope::with_active(|t| (t.len(), t.mark()));
    assert_eq!(
        try_solve_box_equality_qp_ift(&spec),
        Err(KktQpIftError::NonFiniteInput)
    );
    assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), snapshot);
    spec.eq_rhs[0] = x;
    let report = try_solve_box_equality_qp_ift(&spec).unwrap();
    let mut t = guard.stop().unwrap();
    let (price, g, h) = t.value_grad_and_hessian(&report.objective, &[x]);
    assert_eq!(price, (x.val * 0.5) * x.val);
    assert_eq!(g, [x.val]);
    assert_eq!(h, [vec![1.]]);
    t.clear();
}

fn moved_column<T: Real>(t: T, swapped: bool) -> BoxEqualityQpSpec<T> {
    // c = −t H e_j gives x = t e_j and objective = −3 t².
    let h = if swapped {
        [[6., 1.], [1., 1.]]
    } else {
        [[1., 1.], [1., 6.]]
    };
    let j = usize::from(!swapped);
    BoxEqualityQpSpec {
        hessian: h.map(|r| r.map(T::from_f64).to_vec()).to_vec(),
        linear: h.map(|r| -t * r[j]).to_vec(),
        eq_mat: vec![],
        eq_rhs: vec![],
        lower: vec![None; 2],
        upper: vec![None; 2],
    }
}

#[test]
fn kkt_column_shocks_leave_orthogonal_positions_untouched() {
    use ql_ad::Jet1;
    let (a, b) = (2f64.powi(500), 2f64.powi(-750));
    for swapped in [false, true] {
        let j = usize::from(!swapped);
        let t = Dual::<2>::variable(0., 0) * a + Dual::variable(0., 1) * b;
        let r = try_solve_box_equality_qp_ift(&moved_column(t, swapped)).unwrap();
        assert_eq!(r.solution[1 - j].d, [0.; 2]);
        assert_eq!(r.solution[j].d, t.d);

        // A one-ulp perturbation has a small, genuine cross-sensitivity.
        let step = 2f64.powi(-50);
        let mut perturbed = moved_column(t, swapped);
        perturbed.linear[j] = t * (-6. + step);
        let r = try_solve_box_equality_qp_ift(&perturbed).unwrap();
        assert_eq!(r.solution[1 - j].d, [a * step / 5., b * step / 5.]);

        let t = Dual2::<2>::variable(0., 0) * a + Dual2::variable(0., 1) * b;
        let r = try_solve_box_equality_qp_ift(&moved_column(t, swapped)).unwrap();
        assert_jet(r.solution[1 - j], Dual2::zero());
        assert_jet(r.solution[j], t);
        assert_eq!(
            r.objective.d2,
            [[-6. * a * a, -6. * a * b], [-6. * a * b, 0.]]
        );

        let guard = TapeScope::guard_with_hessian();
        let x = TapeScope::with_active(|g| g.input(0.));
        let r = try_solve_box_equality_qp_ift(&moved_column(x * a, swapped)).unwrap();
        let tape = guard.stop().unwrap();
        assert_eq!(tape.gradient_from(r.solution[1 - j]).gradient(x), 0.);
        assert_eq!(tape.gradient_from(r.solution[j]).gradient(x), a);
        assert_eq!(
            tape.value_grad_and_hessian(&r.objective, &[x]).2[0][0],
            -6. * a * a
        );
    }
    let x = Jet1::<Dual2<1>>::variable(Dual2::variable(0., 0));
    let r = try_solve_box_equality_qp_ift(&moved_column(x * x * x, false)).unwrap();
    assert_eq!(r.solution[0].dv.d2[0][0], 0.);
    assert_eq!(r.solution[1].dv.d2[0][0], 6.);
}

fn shifted_equalities<T: Real>(t: T, swapped: bool) -> BoxEqualityQpSpec<T> {
    // Adding −t (E₀ + 2 E₁) to c changes only the equality multipliers.
    let mut e = [[1., 1., 1., -1.], [3., -1., 2., 2.]];
    let mut c = (0..4)
        .map(|i| -t * (e[0][i] + 2. * e[1][i]))
        .collect::<Vec<_>>();
    c[3] += T::one();
    if swapped {
        e.swap(0, 1);
    }
    let mut h = vec![vec![T::one(); 4]; 4];
    for (i, row) in h.iter_mut().enumerate() {
        row[i] += T::one();
    }
    BoxEqualityQpSpec {
        hessian: h,
        linear: c,
        eq_mat: e.map(|row| row.map(T::from_f64).to_vec()).to_vec(),
        eq_rhs: vec![T::zero(); 2],
        lower: vec![None, None, None, Some(T::zero())],
        upper: vec![None; 4],
    }
}

#[test]
fn equality_shocks_leave_the_active_face_and_its_box_multipliers_unchanged() {
    let u = 2f64.powi(450);
    for swapped in [false, true] {
        let j = usize::from(swapped);
        let t = Dual2::<1>::variable(0., 0) * u;
        let r = try_solve_box_equality_qp_ift(&shifted_equalities(t, swapped)).unwrap();
        for &v in r
            .solution
            .iter()
            .chain(&r.box_multipliers[..3])
            .chain([&r.objective])
        {
            assert_jet(v, Dual2::zero());
        }
        assert_jet(r.box_multipliers[3], Dual2::from_value(-1.));
        assert_jet(r.eq_multipliers[j], t);
        assert_jet(r.eq_multipliers[1 - j], t * 2.);
        let guard = TapeScope::guard();
        let x = TapeScope::with_active(|g| g.input(0.));
        let r = try_solve_box_equality_qp_ift(&shifted_equalities(x * u, swapped)).unwrap();
        let tape = guard.stop().unwrap();
        for (i, v) in r
            .solution
            .into_iter()
            .chain([r.box_multipliers[3]])
            .enumerate()
        {
            assert_eq!(
                tape.gradient_from(v).gradient(x),
                0.,
                "i={i},swapped={swapped}"
            );
        }
        assert_eq!(tape.gradient_from(r.eq_multipliers[j]).gradient(x), u);
        assert_eq!(
            tape.gradient_from(r.eq_multipliers[1 - j]).gradient(x),
            2. * u
        );
    }
}

#[test]
fn kkt_scaling_retains_finite_curvature_and_pinned_multiplier_shocks() {
    let c = Dual2::<1>::from_value;
    let t = Dual2::<1>::variable(0., 0);
    for (a, b, factor) in [(-1000, -400, 1.), (1000, 100, 1.), (0, 511, 1.5)] {
        let qp = BoxEqualityQpSpec {
            hessian: vec![vec![c(2f64.powi(a))]],
            linear: vec![t * (factor * 2f64.powi(b))],
            eq_mat: vec![],
            eq_rhs: vec![],
            lower: vec![None],
            upper: vec![None],
        };
        // min h x²/2 + c x gives x=−c/h and objective=−c²/(2h).
        let r = try_solve_box_equality_qp_ift(&qp).unwrap();
        assert_eq!(r.solution[0].d1, [-factor * 2f64.powi(b - a)]);
        assert_eq!(r.objective.d2, [[-factor * factor * 2f64.powi(2 * b - a)]]);
    }
    for (a, b, e) in [(-1000, 500, 0), (1000, -500, 0), (1000, -500, -750)] {
        let qp = BoxEqualityQpSpec {
            hessian: vec![vec![c(2f64.powi(a))]],
            linear: vec![t * 2f64.powi(b)],
            eq_mat: vec![vec![c(2f64.powi(e))]],
            eq_rhs: vec![c(0.)],
            lower: vec![None],
            upper: vec![None],
        };
        // The equality fixes x=0. Stationarity gives ν=−c/E even when
        // normalizing dc by h first would overflow or underflow.
        let r = try_solve_box_equality_qp_ift(&qp).unwrap();
        assert_jet(r.solution[0], c(0.));
        assert_jet(r.objective, c(0.));
        assert_jet(r.eq_multipliers[0], -t * 2f64.powi(b - e));
    }
    // With x=d/E, the shock to x rounds to zero. The multiplier −h d/E² stays finite.
    let qp = BoxEqualityQpSpec {
        hessian: vec![vec![c(2f64.powi(1000))]],
        linear: vec![c(0.)],
        eq_mat: vec![vec![c(2f64.powi(750))]],
        eq_rhs: vec![t * 2f64.powi(-500)],
        lower: vec![None],
        upper: vec![None],
    };
    let r = try_solve_box_equality_qp_ift(&qp).unwrap();
    assert_jet(r.solution[0], c(0.));
    assert_jet(r.eq_multipliers[0], -t * 2f64.powi(-1000));
}

#[test]
fn scaled_equalities_keep_a_moving_bound_and_its_shadow_price() {
    // x₁=t is binding. E(x₀+x₁)=0 gives x₀=−t, ν=h t/E, μ₁=−h(1+2t).
    fn problem<T: Real>(h: f64, e: f64, t: T) -> BoxEqualityQpSpec<T> {
        let k = T::from_f64;
        BoxEqualityQpSpec {
            hessian: vec![vec![k(h), k(0.)], vec![k(0.), k(h)]],
            linear: vec![k(0.), k(h)],
            eq_mat: vec![vec![k(e), k(e)]],
            eq_rhs: vec![k(0.)],
            lower: vec![None, Some(t)],
            upper: vec![None; 2],
        }
    }
    for p in [-1000, 1000] {
        let (h, e) = (2f64.powi(-p), 2f64.powi(p));
        let t = Dual2::<1>::variable(0., 0) * e;
        let r = try_solve_box_equality_qp_ift(&problem(h, e, t)).unwrap();
        assert_jet(r.solution[0], -t);
        assert_jet(r.solution[1], t);
        assert_eq!(r.eq_multipliers[0].d1, [h]);
        assert_eq!(r.box_multipliers[1].d1, [-2.]);
        assert_eq!(r.objective.d1, [1.]);
        assert_eq!(r.objective.d2, [[2. * e]]);
        let guard = TapeScope::guard_with_hessian();
        let x = TapeScope::with_active(|g| g.input(0.));
        let r = try_solve_box_equality_qp_ift(&problem(h, e, x * e)).unwrap();
        let tape = guard.stop().unwrap();
        assert_eq!(tape.gradient_from(r.eq_multipliers[0]).gradient(x), h);
        assert_eq!(tape.gradient_from(r.box_multipliers[1]).gradient(x), -2.);
        assert_eq!(
            tape.value_grad_and_hessian(&r.objective, &[x]).2[0][0],
            2. * e
        );
    }
}
