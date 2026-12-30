use ql_ad::{Dual2, Real};
use ql_rates::{
    ForwardDynamics::*, ForwardScheme::PredictorCorrector, ForwardStep, MarketModelPath,
};

fn fixing_shock(s: usize) -> ([f64; 8], [f64; 2]) {
    let root = std::array::from_fn(|p| {
        let (i, j) = (p / 2, p % 2);
        if i < s {
            0.
        } else {
            (((i * 3 + j * 5 + s) % 9) as f64 - 3.) * 0.057
        }
    });
    let normals = [0, 1].map(|j| (((s * 7 + j * 3) % 11) as f64 - 4.) * 0.32);
    (root, normals)
}

#[test]
fn signed_forward_cashflows_under_a_rolling_bond_measure() {
    // QuantLib AccountingEngine + MultiStepForwards, deterministic factor draws.
    let times = [0.25, 0.75, 1.0, 1.75, 2.0];
    let accruals = [0.5, 0.25, 0.75, 0.25];
    let fwds = [-0.0075, 0.021, 0.039, -0.00225];
    let shifts = vec![0.035, 0.04, 0.027, 0.02];
    let expected = [
        -0.007313303063732198,
        -0.0030015951313959355,
        0.014491803439063386,
        -0.002121211049536652,
    ];
    let mut path = MarketModelPath::new(&times, &accruals, &fwds, 0.993).unwrap();
    for (s, bond) in [2, 3, 2, 4].into_iter().enumerate() {
        let (root, z) = fixing_shock(s);
        let step = ForwardStep::new(
            &accruals,
            DisplacedLognormal(shifts.clone()),
            2,
            &root,
            s,
            bond,
        )
        .unwrap();
        let fixed = path.forwards()[..s].to_vec();
        path.advance(times[s], &step, &z, PredictorCorrector)
            .unwrap();
        assert_eq!(&path.forwards()[..s], fixed);
        let coupon = (path.forwards()[s] - 0.012) * accruals[s];
        assert!((path.cashflow_pv(s + 1, coupon).unwrap() - expected[s]).abs() < 5e-16);
        let annuity: f64 = (s..4)
            .map(|i| path.cashflow_pv(i + 1, accruals[i]).unwrap())
            .sum();
        assert!((path.annuity_pv(s, 4).unwrap() - annuity).abs() < 1e-15);
    }
}

#[test]
fn integrating_an_own_measure_caplet_recovers_black_and_bachelier() {
    let (f, k, shift, accrual, p0) = (-0.008_f64, -0.005_f64, 0.04_f64, 0.42, 0.993);
    let tau = [accrual];
    for lognormal in [false, true] {
        let std = if lognormal { 0.37 } else { 0.014 };
        let dynamics = if lognormal {
            DisplacedLognormal(vec![shift])
        } else {
            Normal
        };
        let step = ForwardStep::new(&tau, dynamics, 1, &[std], 0, 1).unwrap();
        let df = p0 / (1.0 + f * accrual);
        let (cut, option) = if lognormal {
            (
                (((k + shift) / (f + shift)).ln() + 0.5 * std * std) / std,
                ql_vol::black76_price(f + shift, k + shift, std, 1., df, true),
            )
        } else {
            (
                (k - f) / std,
                ql_vol::bachelier_price(f, k, std, 1., df, true),
            )
        };
        let pv = ql_math::gauss_kronrod_integrate(
            |z| {
                let mut path = MarketModelPath::new(&[0.75, 1.25], &tau, &[f], p0).unwrap();
                path.advance(0.75, &step, &[z], PredictorCorrector).unwrap();
                path.cashflow_pv(1, (path.forwards()[0] - k).max(0.) * accrual)
                    .unwrap()
                    * z.norm_pdf()
            },
            cut,
            12.0,
            1e-14,
            1024,
        )
        .unwrap();
        assert!((pv - option * accrual).abs() < 2e-15);
    }
}

#[test]
fn off_tenor_payments_use_two_live_bonds_and_preserve_endpoint_risk() {
    let times = [0.25, 0.75, 1., 1.75, 2.];
    let tau = [0.47, 0.21, 0.69, 0.18];
    let f = [-0.0075, 0.021, 0.039, -0.00225];
    let mut p = MarketModelPath::new(&times, &tau, &f, 0.993).unwrap();
    let before = p.cashflow_pv_at(0.875, -3.0).unwrap();
    let independent = -3.0 * 0.993 / (1.0 + tau[0] * f[0]) / (1.0 + tau[1] * f[1]).sqrt();
    assert!((before - independent).abs() < 1e-15);
    let step = ForwardStep::new(&tau, Normal, 1, &[0.; 4], 0, 4).unwrap();
    assert!(p.advance(0.75, &step, &[0.], PredictorCorrector).is_err()); // skipped a fixing
    assert_eq!(p.cashflow_pv_at(0.875, -3.).unwrap(), before);
    p.advance(0.1, &step, &[0.], PredictorCorrector).unwrap();
    for (i, &time) in times.iter().enumerate() {
        assert_eq!(
            p.cashflow_pv_at(time, 1.).unwrap(),
            p.cashflow_pv(i, 1.).unwrap()
        );
    }
    for bad in [0.05, 0.15, 2.25, f64::NAN] {
        assert!(p.cashflow_pv_at(bad, 1.).is_err());
    }

    type J = Dual2<1>;
    let times = [0.25, 1.75];
    let a = (1.0_f64 / 3.0).next_down();
    let step = ForwardStep::new(&[3.0], Normal, 1, &[J::variable(a, 0)], 0, 1).unwrap();
    let mut p = MarketModelPath::new(&times, &[3.0], &[J::zero()], J::one()).unwrap();
    p.advance(times[0], &step, &[-1.], PredictorCorrector)
        .unwrap();
    let t = times[1].next_down();
    let x = (times[1] - t) / (times[1] - times[0]);
    let gross = (-a).mul_add(3., 1.);
    let pv = p.cashflow_pv_at(t, J::one()).unwrap();
    let value = gross.powf(x);
    assert!((pv.val - value).abs() < 2e-16);
    assert!((pv.d1[0] - (-3. * x / gross * value)).abs() < 1e-14);
}

#[test]
fn zero_reset_fixing_is_known_and_invalid_transitions_leave_state_unchanged() {
    let t = [0., 0.5, 1.0];
    let tau = [0.6, 0.4];
    let f = [-0.01, 0.02];
    assert!(MarketModelPath::new(&t, &tau, &f, 0.98).is_err());
    let mut p = MarketModelPath::new(&t, &tau, &f, 1.).unwrap();
    let expected = 1.0 / (1.0 + f[0] * tau[0]) / (1.0 + f[1] * tau[1]);
    let bad = ForwardStep::new(&tau, Normal, 1, &[0., 3.], 1, 2).unwrap();
    assert!(p.advance(0.5, &bad, &[-1.], PredictorCorrector).is_err());
    assert_eq!(p.forwards(), f);
    let step = ForwardStep::new(&tau, Normal, 1, &[1., 0.], 1, 2).unwrap();
    p.advance(0.5, &step, &[3.], PredictorCorrector).unwrap();
    assert_eq!(p.forwards(), f);
    assert!((p.cashflow_pv(2, 1.).unwrap() - expected).abs() < 3e-16);
    assert!(p.cashflow_pv(0, 1.).is_err());
    assert!(p.swap_rate(0, 1).is_err());
}

#[test]
fn coterminal_swaption_cash_preserves_original_forward_fixings() {
    use ql_rates::{CoterminalStep, TenorCurve};
    let t = [0.25, 0.75, 1., 1.75, 2.];
    let tau = [0.5, 0.25, 0.75, 0.25];
    let fwds = [-0.0075, 0.021, 0.039, -0.00225];
    let initial = TenorCurve::from_forwards(&tau, &fwds)
        .unwrap()
        .coterminal_swap_rates(0)
        .unwrap();
    let mut p = MarketModelPath::new(&t, &tau, &fwds, 0.993).unwrap();
    let (amounts, swaption_values) = (
        [
            0.01577857189850138,
            -0.024866792469232932,
            0.011126924265847203,
            -0.0021327865702438697,
        ],
        [0.018864752791173767, 0.031980557054612176, 0., 0.],
    ); // C++ MultiStepForwards and MultiStepCoterminalSwaptions.
    for (s, bond) in [2, 3, 2, 4].into_iter().enumerate() {
        let (root, z) = fixing_shock(s);
        let step =
            CoterminalStep::new(&tau, &[0.035, 0.04, 0.027, 0.02], 2, &root, s, bond).unwrap();
        let old = p.forwards()[..s].to_vec();
        p.advance_coterminal(t[s], &step, &z, PredictorCorrector)
            .unwrap();
        assert_eq!(&p.forwards()[..s], old);
        let x = p.swap_rate(s, 4).unwrap() - initial[s];
        let intrinsic = if s % 2 == 0 { x + 0.002 } else { 0.003 - x };
        assert!(
            (p.annuity_pv(s, 4).unwrap() * intrinsic.max(0.) - swaption_values[s]).abs() < 5e-16
        );
        assert!(
            (p.cashflow_pv(s + 1, (p.forwards()[s] - 0.012) * tau[s])
                .unwrap()
                - amounts[s])
                .abs()
                < 5e-16
        );
    }
}

#[test]
fn failing_market_model_entry_points_rollback_active_arena_tape_and_preserve_state() {
    use ql_ad::{TapeScope, TapeVar};
    use ql_rates::{
        CoterminalStep, ForwardCoupon, ForwardCouponKind, MarketCouponBook, MarketExerciseKind,
        MarketExerciseRight, MarketExerciseSwap, MarketExerciseTerms, MarketModelDriver,
        OptionletModel, TenorCurve, TenorEvolutionGrid, TenorPayment, TerminalForwardScheme,
    };

    let _guard = TapeScope::guard_with_hessian();
    let [f0, f1, k] = TapeScope::with_active(|t| [t.input(0.02), t.input(0.025), t.input(0.02)]);
    let times = [0.0, 0.5, 1.0];
    let tau = [0.5, 0.5];

    let checkpoint = || TapeScope::with_active(|t| (t.ops.len(), t.mark()));

    // MarketModelPath::new failing on negative implied accrual after first period succeeds.
    let bad_f1 = f1 - 3.0;
    let before = checkpoint();
    assert!(MarketModelPath::new(&times, &tau, &[f0, bad_f1], TapeVar::one()).is_err());
    assert_eq!(checkpoint(), before);

    let mut path = MarketModelPath::new(&times, &tau, &[f0, f1], TapeVar::one()).unwrap();
    let bad_fwd = ForwardStep::new(&tau, Normal, 1, &[TapeVar::zero(), f0 * 150.0], 1, 2).unwrap();
    let bad_ln = ForwardStep::new(
        &tau,
        DisplacedLognormal(vec![TapeVar::from_f64(0.05), TapeVar::from_f64(0.05)]),
        1,
        &[TapeVar::zero(), f0 * 50000.0],
        1,
        2,
    )
    .unwrap();
    let bad_swap = CoterminalStep::new(
        &tau,
        &[TapeVar::from_f64(0.05), TapeVar::from_f64(0.05)],
        1,
        &[TapeVar::zero(), f0 * 50000.0],
        1,
        2,
    )
    .unwrap();
    let after_init = checkpoint();
    let assert_unchanged = |path: &MarketModelPath<TapeVar>| {
        assert_eq!(path.time(), 0.0);
        assert_eq!(path.forwards().len(), 2);
        for (now, original) in path.forwards().iter().zip([f0, f1]) {
            assert!(now.shares_recorded_node(&original));
        }
        assert_eq!(checkpoint(), after_init);
    };

    // MarketModelPath::advance / advance_terminal / advance_balland / advance_coterminal rollback.
    assert!(
        path.advance(0.5, &bad_fwd, &[-1.0], PredictorCorrector)
            .is_err()
    );
    assert_unchanged(&path);

    assert!(
        path.advance_terminal(
            0.5,
            &bad_fwd,
            &[-1.0],
            TerminalForwardScheme::IterativePredictorCorrector
        )
        .is_err()
    );
    assert_unchanged(&path);

    assert!(path.advance_balland(0.5, &bad_ln, &[1.0]).is_err());
    assert_unchanged(&path);

    assert!(
        path.advance_coterminal(0.5, &bad_swap, &[1.0], PredictorCorrector)
            .is_err()
    );
    assert_unchanged(&path);

    // TenorCurve::frozen_swaption undefined risk at zero loading across ATM strike.
    let curve = TenorCurve::from_forwards(&tau, &[f0, f1]).unwrap();
    let zero_step =
        ForwardStep::new(&tau, Normal, 1, &[TapeVar::zero(), TapeVar::zero()], 0, 2).unwrap();
    let after_curve = checkpoint();
    assert!(
        curve
            .frozen_swaption(
                0..1,
                &[zero_step],
                OptionletModel::Normal,
                k,
                true,
                TapeVar::one()
            )
            .is_err()
    );
    assert_eq!(checkpoint(), after_curve);

    // ForwardCoupon::fixing_pv and MarketCouponBook::path_values rollback.
    let atm_caplet = ForwardCoupon {
        fixing: 0,
        payment: TenorPayment::Bond(1),
        face: TapeVar::one(),
        accrual: 0.5,
        strike: k,
        kind: ForwardCouponKind::Caplet,
    };
    assert!(atm_caplet.fixing_pv(&path).is_err());
    assert_eq!(checkpoint(), after_curve);

    let grid = TenorEvolutionGrid::new(&times, &[0.5]).unwrap();
    let evo = grid.bind(vec![bad_fwd]).unwrap();
    let book = MarketCouponBook::new(vec![ForwardCoupon {
        fixing: 1,
        payment: TenorPayment::Bond(2),
        face: TapeVar::one(),
        accrual: 0.5,
        strike: k,
        kind: ForwardCouponKind::Forward,
    }])
    .unwrap();
    let after_book = checkpoint();
    assert!(
        book.path_values(
            &path,
            MarketModelDriver::Forward(&evo, PredictorCorrector),
            &[vec![-1.0]],
        )
        .is_err()
    );
    assert_eq!(checkpoint(), after_book);

    // MarketExerciseSwap::{reward, exercise_pv} and MarketExerciseCash::step rollback.
    let ex = MarketExerciseSwap::new(
        MarketExerciseTerms {
            kind: MarketExerciseKind::EnterCash,
            pay_fixed: true,
            notional: TapeVar::one(),
            strike: k,
            first_reset: 0,
        },
        &[0.5],
        &[0.5],
        &[MarketExerciseRight {
            notice: 0,
            effective: 0,
            fee: TapeVar::zero(),
        }],
    )
    .unwrap();
    let after_ex = checkpoint();
    assert!(ex.reward(&path, 0).is_err());
    assert_eq!(checkpoint(), after_ex);
    assert!(ex.exercise_pv(&path, 0).is_err());
    assert_eq!(checkpoint(), after_ex);

    let mut cash = ex.cash_state();
    assert!(cash.step(&path, 0, true).is_err());
    assert_eq!(cash.election(), None);
    assert_eq!(cash.pv().val(), 0.0);
    assert_eq!(checkpoint(), after_ex);
}
