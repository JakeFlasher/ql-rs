mod common;

use ql_ad::{Dual, Real};
use ql_curves::FlatForwardCurve;
use ql_models::HullWhite1F;
use ql_time::Date;
use ql_xva::{
    ChebyshevInterpolant1D, ChebyshevTensor2D, CsaSpec, CubeError, NettingSetSwap, NpvCube,
    SimmBucket, compute_bruteforce_dim_and_mva, compute_chebyshev_dim_and_mva, compute_isda_simm,
    compute_xva, expected_positive_exposure, potential_future_exposure, price_contingent_cds,
    simulate_hw1f_exposure_cube, simulate_hw1f_multi_netting_set_cube, try_price_contingent_cds,
    try_simulate_hw1f_exposure_cube, try_simulate_hw1f_multi_netting_set_cube,
};

fn setup() -> (
    FlatForwardCurve<f64>,
    HullWhite1F<f64>,
    NettingSetSwap,
    NpvCube<f64>,
) {
    let ref_date = Date::from_ymd(2024, 1, 1).unwrap();
    let curve = FlatForwardCurve::new(ref_date, 0.02);
    let model = HullWhite1F {
        a: 0.1,
        sigma: 0.01,
    };
    let swap = NettingSetSwap {
        notional: 100_000.0,
        fixed_rate: 0.0202,
        payment_times: vec![1.0, 2.0, 3.0, 4.0, 5.0],
        accruals: vec![1.0; 5],
        is_payer: true,
    };
    let cube = simulate_hw1f_exposure_cube(
        &model,
        &curve,
        std::slice::from_ref(&swap),
        &[1.0, 2.0, 3.0, 4.0],
        1_024,
        42,
    );
    (curve, model, swap, cube)
}

fn v15_trade<T: Real>(
    trade_id: &str,
    asset_class: ql_xva::SaCcrAssetClassV15,
    hedging_set: &str,
    risk_factor_id: &str,
    adjusted_notional_reporting: T,
    supervisory_delta_sign: f64,
    mtm_reporting: T,
) -> ql_xva::SaCcrTradeV15<T> {
    ql_xva::SaCcrTradeV15 {
        trade_id: trade_id.into(),
        netting_set_id: "ns".into(),
        asset_class,
        hedging_set: hedging_set.into(),
        risk_factor_id: risk_factor_id.into(),
        credit_or_equity_rating_bucket: 0,
        adjusted_notional_reporting,
        supervisory_delta_sign,
        option_kind: ql_xva::SaCcrOptionKindV15::Linear,
        option_underlying_price: T::one(),
        option_strike: 1.0,
        option_volatility_override: None,
        start_years: 0.0,
        end_years: 1.0,
        mtm_reporting,
    }
}

fn evaluate_v15<T: Real>(
    trades: Vec<ql_xva::SaCcrTradeV15<T>>,
    counterparty_id: &str,
    cva_bucket_risk_weight: f64,
    effective_maturity_years: f64,
) -> ql_xva::SaCcrCapitalV15Report<T> {
    evaluate_v15_with_profile(
        ql_xva::RegulatoryProfileV15::BaselIII2023,
        trades,
        counterparty_id,
        0.2,
        cva_bucket_risk_weight,
        effective_maturity_years,
    )
}

fn evaluate_v15_with_profile<T: Real>(
    profile: ql_xva::RegulatoryProfileV15,
    trades: Vec<ql_xva::SaCcrTradeV15<T>>,
    counterparty_id: &str,
    counterparty_rw_ccr: f64,
    cva_bucket_risk_weight: f64,
    effective_maturity_years: f64,
) -> ql_xva::SaCcrCapitalV15Report<T> {
    evaluate_v15_sets(
        profile,
        vec![ql_xva::SaCcrNettingSetSpecV15 {
            netting_set_id: "ns".into(),
            counterparty_id: counterparty_id.into(),
            cva_bucket_risk_weight,
            counterparty_rw_ccr,
            effective_maturity_years,
            margin: None,
            trades,
        }],
    )
}

fn evaluate_v15_sets<T: Real>(
    profile: ql_xva::RegulatoryProfileV15,
    netting_sets: Vec<ql_xva::SaCcrNettingSetSpecV15<T>>,
) -> ql_xva::SaCcrCapitalV15Report<T> {
    let spec = capital_v15_spec(profile, netting_sets);
    ql_xva::try_evaluate_sa_ccr_capital_v15(&spec).unwrap()
}

fn capital_v15_spec<T: Real>(
    profile: ql_xva::RegulatoryProfileV15,
    netting_sets: Vec<ql_xva::SaCcrNettingSetSpecV15<T>>,
) -> ql_xva::SaCcrCapitalV15Spec<T> {
    ql_xva::SaCcrCapitalV15Spec {
        profile,
        capital_ratio_requirement: 0.08,
        kva_hurdle_rate: 0.1,
        kva_horizon_years: 1.0,
        kva_discount_factor: T::one(),
        netting_sets,
        frtb_positions: Vec::new(),
        caps: ql_xva::SaCcrCapitalCapsV15 {
            max_total_ead: None,
            max_total_rwa: None,
            max_leverage_exposure: None,
        },
    }
}

#[test]
fn multi_netting_set_cube_keeps_legal_sets_separate() {
    let (curve, model, swap, _) = setup();
    let other = NettingSetSwap {
        notional: -50_000.0,
        ..swap.clone()
    };
    let cube = simulate_hw1f_multi_netting_set_cube(
        &model,
        &curve,
        &[vec![swap], vec![other]],
        &[1.0, 2.0],
        64,
        7,
    );
    assert_eq!(cube.n_netting_sets, 2);
    assert_ne!(cube.get(0, 0, 0), cube.get(1, 0, 0));
}

#[test]
fn hw1f_cubes_preserve_odd_antithetic_path_counts() {
    let (curve, model, swap, _) = setup();
    let cube = simulate_hw1f_exposure_cube(
        &model,
        &curve,
        std::slice::from_ref(&swap),
        &[1.0, 2.0],
        3,
        19,
    );
    assert_eq!(cube.n_paths, 3);
    assert!(cube.data.iter().all(|value| value.is_finite()));

    let sets = [vec![swap]];
    let multi = simulate_hw1f_multi_netting_set_cube(&model, &curve, &sets, &cube.times, 3, 19);
    assert_eq!(cube, multi);
    assert_eq!(
        try_simulate_hw1f_exposure_cube(&model, &curve, &sets[0], &cube.times, 3, 19).unwrap(),
        cube
    );
    assert_eq!(
        try_simulate_hw1f_multi_netting_set_cube(&model, &curve, &sets, &cube.times, 3, 19)
            .unwrap(),
        cube
    );
}

#[test]
fn checked_cubes_reject_unaddressable_storage_and_mismatched_coupons() {
    let (curve, model, mut swap, _) = setup();
    let too_many = isize::MAX as usize / size_of::<Dual<3>>() + 1;
    assert_eq!(
        NpvCube::<Dual<3>>::try_new(1, vec![1.0], too_many),
        Err(CubeError::DimensionOverflow)
    );
    assert_eq!(
        try_simulate_hw1f_exposure_cube(&model, &curve, &[], &[1., 2.], usize::MAX, 1),
        Err(CubeError::DimensionOverflow)
    );
    assert_eq!(
        try_simulate_hw1f_multi_netting_set_cube(&model, &curve, &[vec![]], &[1.], usize::MAX, 1),
        Err(CubeError::DimensionOverflow)
    );

    for len in [4, 6] {
        swap.accruals.resize(len, 1.0);
        assert!(matches!(
            try_simulate_hw1f_multi_netting_set_cube(
                &model,
                &curve,
                &[vec![], vec![swap.clone()]],
                &[1.],
                2,
                1
            ),
            Err(CubeError::InvalidSwap(_))
        ));
    }
}

#[test]
fn exposure_profiles_keep_netting_sets_separate_and_handle_zero_paths() {
    let curve = FlatForwardCurve::new(Date::EPOCH, 0.02);
    let mut cube = NpvCube::new(2, vec![1., 2.], 0);
    let check = |cube: &NpvCube, ee: [f64; 2], pfe: [f64; 2]| {
        assert_eq!(expected_positive_exposure(cube), ee);
        assert_eq!(potential_future_exposure(cube, 0.95), pfe);
        let report = xva_f64(cube, &curve, 0.01, 0.02, 0.005);
        assert_eq!(report.ee, ee);
        assert_eq!(report.pfe_95, pfe);
    };
    check(&cube, [0.; 2], [0.; 2]);
    cube.n_paths = 2;
    cube.data = vec![5., -4., 2., -1., -3., 6., 0., 9.];
    check(&cube, [5.5, 5.5], [6., 9.]);

    let quote = |cube: &NpvCube| try_price_contingent_cds(cube, 1, None, &curve, 0.02, 0.6, 0.01);
    assert_eq!(
        quote(&cube).unwrap(),
        price_contingent_cds(&cube, 1, None, &curve, 0.02, 0.6, 0.01)
    );
    cube.data.pop();
    assert!(quote(&cube).is_err());
    cube.n_paths = usize::MAX;
    assert!(quote(&cube).is_err());
}

#[test]
fn exposure_means_and_time_weights_stay_finite_at_extreme_scales() {
    use ql_ad::{TapeScope, TapeVar};

    let m = f64::MAX;
    let curve = FlatForwardCurve::new(Date::EPOCH, 0.);
    for paths in [1, 2, 3, 11] {
        let mut cube = NpvCube::new(2, vec![0., 1., 4.], paths);
        let (positive, negative) = cube.data.split_at_mut(3 * paths);
        positive.fill(m);
        negative.fill(-m);
        assert_eq!(expected_positive_exposure(&cube), [m; 3]);
        for report in [
            xva_f64(&cube, &curve, 0., 0., 0.),
            ql_xva::compute_correlated_first_to_default_bilateral_xva(
                &cube, &curve, None, 0., 0.6, 0., 0.6, 0., 0.,
            ),
            ql_xva::compute_xva_with_wwr(&cube, &curve, None, 0., 0.6, 0., 0.6, 0., 0.),
        ] {
            assert_eq!(report.ee, [m; 3]);
            assert_eq!(report.ene, [-m; 3]);
            assert_eq!(report.pfe_95, [m; 3]);
            assert_eq!(report.epe, m);
        }
    }

    // Include EE(0) = 0. The irregular grid gives date weights 1/2 and 3/8.
    let mut cube = NpvCube::new(1, vec![1., 4.], 3);
    for p in 0..3 {
        cube.set(0, 0, p, Dual::<2>::variable(m, 0));
        cube.set(0, 1, p, Dual::<2>::variable(m * 0.5, 1));
    }
    let zero = Dual::zero();
    let curve = FlatForwardCurve::new(Date::EPOCH, zero);
    let report = compute_xva(&cube, &curve, None, zero, zero, zero, zero, zero);
    assert!((report.epe.val / m - 0.6875).abs() < 1e-15);
    assert_eq!(report.epe.d, [0.5, 0.375]);

    // The primal can have a representable sum while a derivative overflows.
    cube.data.fill(Dual {
        val: 2.,
        d: [m, -m],
    });
    let report = compute_xva(&cube, &curve, None, zero, zero, zero, zero, zero);
    assert_eq!(report.ee[0].d, [m, -m]);
    assert!((report.epe.d[0] / m - 0.875).abs() < 1e-15);
    assert!((report.epe.d[1] / m + 0.875).abs() < 1e-15);

    // Independent equal-valued paths retain separate reverse weights.
    let guard = TapeScope::guard();
    let mut cube = NpvCube::new(1, vec![1., 4.], 3);
    TapeScope::with_active(|t| cube.data.fill_with(|| t.input(m)));
    let zero = TapeVar::zero();
    let curve = FlatForwardCurve::new(Date::EPOCH, zero);
    let report = compute_xva(&cube, &curve, None, zero, zero, zero, zero, zero);
    let tape = guard.stop().unwrap();
    let gradient = tape.gradient_from(report.epe);
    for (i, &x) in cube.data.iter().enumerate() {
        let expected = if i < 3 { 1. / 6. } else { 1. / 8. };
        assert!((gradient.gradient(x) - expected).abs() < 1e-15);
    }
}

#[test]
fn failed_simulation_and_contingent_cds_restore_the_tape() {
    use ql_ad::{TapeScope, TapeVar};
    let (_, _, mut swap, _) = setup();
    let _guard = TapeScope::guard();
    let rate = TapeScope::with_active(|t| t.input(0.02));
    let curve = FlatForwardCurve::new(Date::EPOCH, rate);
    let model = HullWhite1F {
        a: rate,
        sigma: rate,
    };
    let before = TapeScope::with_active(|t| t.len());
    swap.fixed_rate = f64::MAX;
    assert!(matches!(
        try_simulate_hw1f_exposure_cube(&model, &curve, &[swap], &[1.], 2, 1),
        Err(CubeError::NonFiniteInput(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let mut cube = NpvCube::new(1, vec![1.], 1);
    cube.set(0, 0, 0, TapeVar::from_f64(2.));
    assert!(
        try_price_contingent_cds(
            &cube,
            0,
            None,
            &curve,
            rate,
            rate,
            TapeVar::from_f64(f64::MAX)
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}

fn lift_cube(cube: &NpvCube<f64>) -> NpvCube<Dual<3>> {
    NpvCube {
        n_netting_sets: cube.n_netting_sets,
        times: cube.times.clone(),
        n_paths: cube.n_paths,
        data: cube.data.iter().map(|x| Dual::from_value(*x)).collect(),
    }
}

fn xva_f64(
    cube: &NpvCube<f64>,
    curve: &FlatForwardCurve<f64>,
    hc: f64,
    hs: f64,
    fs: f64,
) -> ql_xva::XvaReport<f64> {
    compute_xva(cube, curve, None, hc, 0.6, hs, 0.6, fs)
}

#[test]
fn csa_calls_at_positive_mta_equality_on_both_sides_and_keeps_zero_mta_ties_active() {
    let csa = CsaSpec {
        threshold_cpty: 100.,
        threshold_self: 50.,
        mta: 10.,
    };
    for (sign, threshold) in [(1., 100.), (-1., 50.)] {
        let boundary = threshold + csa.mta;
        let evaluate = |x| csa.collateralized_exposure(Dual::<1>::variable(sign * x, 0));
        let below = evaluate(boundary.next_down());
        assert_eq!(below.val, sign * boundary.next_down());
        assert_eq!(below.d, [1.]);
        for mark in [boundary, boundary.next_up()] {
            let called = evaluate(mark);
            assert_eq!(called.val, sign * threshold);
            assert_eq!(called.d, [0.]);
        }
        let continuous = CsaSpec { mta: 0., ..csa };
        let tie = Dual::<1>::variable(sign * threshold, 0);
        assert_eq!(
            continuous.collateralized_exposure(tie).into_parts(),
            tie.into_parts()
        );
    }
}

#[test]
fn hw1f_exposure_cube_csa_and_xva_sensitivities() {
    let (curve, _model, _swap, cube) = setup();
    let raw = compute_xva(&cube, &curve, None, 0.02, 0.6, 0.01, 0.6, 0.005);
    for k in 0..cube.times.len() {
        assert!(raw.ee[k] > 0.0);
        assert!(raw.ene[k] < 0.0);
        assert!(raw.pfe_95[k] > raw.ee[k]);
    }
    let csa = CsaSpec {
        threshold_cpty: 500.0,
        threshold_self: 500.0,
        mta: 50.0,
    };
    let collateral = compute_xva(&cube, &curve, Some(&csa), 0.02, 0.6, 0.01, 0.6, 0.005);
    assert!(collateral.epe < raw.epe);
    assert!(collateral.cva < raw.cva);

    let dual_cube = lift_cube(&cube);
    let dual_curve = FlatForwardCurve::new(curve.reference_date, Dual::from_value(0.02));
    let dual = compute_xva(
        &dual_cube,
        &dual_curve,
        None,
        Dual::variable(0.02, 0),
        Dual::from_value(0.6),
        Dual::variable(0.01, 1),
        Dual::from_value(0.6),
        Dual::variable(0.005, 2),
    );
    let h = 1e-6;
    let hc_fd = (xva_f64(&cube, &curve, 0.02 + h, 0.01, 0.005).cva
        - xva_f64(&cube, &curve, 0.02 - h, 0.01, 0.005).cva)
        / (2.0 * h);
    let hs_fd = (xva_f64(&cube, &curve, 0.02, 0.01 + h, 0.005).cva
        - xva_f64(&cube, &curve, 0.02, 0.01 - h, 0.005).cva)
        / (2.0 * h);
    let dva_hs_fd = (xva_f64(&cube, &curve, 0.02, 0.01 + h, 0.005).dva
        - xva_f64(&cube, &curve, 0.02, 0.01 - h, 0.005).dva)
        / (2.0 * h);
    let fva_fs_fd = (xva_f64(&cube, &curve, 0.02, 0.01, 0.005 + h).fva
        - xva_f64(&cube, &curve, 0.02, 0.01, 0.005 - h).fva)
        / (2.0 * h);
    assert!((dual.cva.d[0] - hc_fd).abs() < 1e-6);
    assert!((dual.cva.d[1] - hs_fd).abs() < 1e-6);
    assert!((dual.dva.d[1] - dva_hs_fd).abs() < 1e-6);
    assert!((dual.fva.d[2] - fva_fs_fd).abs() < 1e-6);

    // Also verify end-to-end AD sensitivities through simulate_hw1f_exposure_cube wrt (a, sigma)
    let model_dual = HullWhite1F {
        a: Dual::<2>::variable(0.1, 0),
        sigma: Dual::<2>::variable(0.01, 1),
    };
    let curve_dual2 = FlatForwardCurve::new(curve.reference_date, Dual::<2>::from_value(0.02));
    let cube_dual2 = simulate_hw1f_exposure_cube(
        &model_dual,
        &curve_dual2,
        std::slice::from_ref(&_swap),
        &[1.0, 2.0, 3.0, 4.0],
        256,
        42,
    );
    let xva_dual2 = compute_xva(
        &cube_dual2,
        &curve_dual2,
        None,
        Dual::from_value(0.02),
        Dual::from_value(0.6),
        Dual::from_value(0.01),
        Dual::from_value(0.6),
        Dual::from_value(0.005),
    );
    let eval_hw = |a_val: f64, sig_val: f64| {
        let m = HullWhite1F {
            a: a_val,
            sigma: sig_val,
        };
        let c = simulate_hw1f_exposure_cube(
            &m,
            &curve,
            std::slice::from_ref(&_swap),
            &[1.0, 2.0, 3.0, 4.0],
            256,
            42,
        );
        compute_xva(&c, &curve, None, 0.02, 0.6, 0.01, 0.6, 0.005).cva
    };
    let cva_da_fd = (eval_hw(0.1 + h, 0.01) - eval_hw(0.1 - h, 0.01)) / (2.0 * h);
    let cva_dsig_fd = (eval_hw(0.1, 0.01 + h) - eval_hw(0.1, 0.01 - h)) / (2.0 * h);
    assert!((xva_dual2.cva.d[0] - cva_da_fd).abs() < 1e-4);
    assert!((xva_dual2.cva.d[1] - cva_dsig_fd).abs() < 1e-3);
}

#[test]
fn isda_simm_dual_sensitivities_match_fd() {
    let b0 = SimmBucket {
        sensitivities: vec![Dual::<4>::variable(1.0, 0), Dual::<4>::variable(-2.0, 1)],
        risk_weights: vec![0.5, 0.4],
        concentration_threshold: 1.0,
        intra_corr: vec![vec![1.0, 0.2], vec![0.2, 1.0]],
    };
    let b1 = SimmBucket {
        sensitivities: vec![Dual::<4>::variable(0.5, 2), Dual::<4>::variable(-1.5, 3)],
        risk_weights: vec![0.3, 0.6],
        concentration_threshold: 1.0,
        intra_corr: vec![vec![1.0, 0.1], vec![0.1, 1.0]],
    };
    let value = compute_isda_simm(&[b0, b1], &[vec![1.0, 0.25], vec![0.25, 1.0]]);
    let h = 1e-6;
    let base = [1.0, -2.0, 0.5, -1.5];
    let fd = |idx: usize, sign: f64| {
        let mut x = base;
        x[idx] += sign * h;
        let a = SimmBucket {
            sensitivities: vec![x[0], x[1]],
            risk_weights: vec![0.5, 0.4],
            concentration_threshold: 1.0,
            intra_corr: vec![vec![1.0, 0.2], vec![0.2, 1.0]],
        };
        let c = SimmBucket {
            sensitivities: vec![x[2], x[3]],
            risk_weights: vec![0.3, 0.6],
            concentration_threshold: 1.0,
            intra_corr: vec![vec![1.0, 0.1], vec![0.1, 1.0]],
        };
        compute_isda_simm(&[a, c], &[vec![1.0, 0.25], vec![0.25, 1.0]])
    };
    for (i, ad) in value.d.iter().enumerate() {
        let d = (fd(i, 1.0) - fd(i, -1.0)) / (2.0 * h);
        assert!((*ad - d).abs() < 1e-7, "i={i} ad={} fd={d}", ad);
    }
}

#[test]
fn chebyshev_interpolation_and_dim_parity() {
    let c = ChebyshevInterpolant1D::from_fn(-1., 1., 8, |x| x * x + 2. * x + 1.);
    assert!((c.eval_barycentric(0.3) - 1.69).abs() < 1e-10);
    let a = ql_ad::Dual::<1>::variable(0.2, 0);
    let v = c.eval_clenshaw(a);
    assert!((v.val() - 1.44).abs() < 1e-8);
    assert!((v.d[0] - 2.4).abs() < 1e-7);
    let t = ChebyshevTensor2D::from_fn(-1., 1., -1., 1., 6, |x, y| x * x + y * y);
    assert!((t.eval_barycentric(0.2, -0.3) - 0.13).abs() < 1e-8);
    let tx = ql_ad::Dual::<2>::variable(0.2, 0);
    let ty = ql_ad::Dual::<2>::variable(-0.3, 1);
    let tv = ChebyshevTensor2D::from_fn(-1., 1., -1., 1., 6, |x, y| 1. + x * x + 2. * y * y)
        .eval_clenshaw(tx, ty);
    assert!((tv.val() - 1.22).abs() < 1e-8);
    assert!((tv.d[0] - 0.4).abs() < 1e-8);
    assert!((tv.d[1] + 1.2).abs() < 1e-8);
    let d = Date::from_ymd(2024, 1, 1).unwrap();
    let curve = FlatForwardCurve::new(d, 0.02);
    let model = HullWhite1F {
        a: 0.05,
        sigma: 0.01,
    };
    let swap = NettingSetSwap {
        notional: 1e6,
        fixed_rate: 0.02,
        payment_times: (1..=5).map(|x| x as f64).collect(),
        accruals: vec![1.; 5],
        is_payer: true,
    };
    let times = (1..=4).map(|x| x as f64).collect::<Vec<_>>();
    let brute = compute_bruteforce_dim_and_mva(
        &model,
        &curve,
        std::slice::from_ref(&swap),
        &times,
        32,
        6,
        0.01,
        11,
    );
    let fast = compute_chebyshev_dim_and_mva(
        &model,
        &curve,
        std::slice::from_ref(&swap),
        &times,
        32,
        6,
        0.01,
        11,
    );
    assert!(brute.mva > 0.0 && fast.mva > 0.0);
    assert!((brute.mva - fast.mva).abs() / brute.mva < 1e-4);
}

#[test]
fn sa_ccr_empty_classes_and_forward_starting_ir() {
    use ql_ad::Dual;
    use ql_xva::{SaCcrAssetClass, SaCcrNettingSet, SaCcrTrade, compute_sa_ccr_ead};
    let ns = SaCcrNettingSet {
        trades: vec![SaCcrTrade {
            mtm: Dual::<2>::variable(10.0, 0),
            notional: Dual::from_value(1_000_000.0),
            maturity: 5.0,
            asset_class: SaCcrAssetClass::InterestRate {
                ccy: "USD".into(),
                start_time: 2.0,
                end_time: 7.0,
            },
            is_long_primary: true,
            option_spec: None,
        }],
        collateral: Dual::from_value(0.0),
        is_margined: false,
        threshold: Dual::from_value(0.0),
        mta: Dual::from_value(0.0),
        nica: Dual::from_value(0.0),
        mpor_years: 0.5,
    };
    let report = compute_sa_ccr_ead(&ns);
    assert!(report.ead.val.is_finite() && report.ead.d.iter().all(|x| x.is_finite()));
    let empty = SaCcrNettingSet {
        trades: Vec::new(),
        ..ns
    };
    let r0 = compute_sa_ccr_ead(&empty);
    assert!(r0.ead.val.is_finite() && r0.ead.d.iter().all(|x| x.is_finite()));
}

#[test]
fn default_increments_and_fair_spreads_survive_small_scales() {
    let curve = FlatForwardCurve::new(Date::EPOCH, 0.);
    let mut cube = NpvCube::new(1, vec![1.], 2);
    for hazard in [1e-20_f64, 0.02] {
        let loss = -(-hazard).exp_m1();
        let fair = 0.6 * loss / (1.0 - 0.5 * loss);
        for exposure in [1., 1e-25, 1e308] {
            cube.data.fill(exposure);
            let (protection, _, spread) =
                try_price_contingent_cds(&cube, 0, None, &curve, hazard, 0.6, 0.01).unwrap();
            let report = xva_f64(&cube, &curve, hazard, 0.0, 0.0);
            for value in [report.cva, protection] {
                assert!((value / (0.6 * loss * exposure) - 1.).abs() < 1e-14);
            }
            assert!((spread / fair - 1.).abs() < 1e-14);
        }
    }
    // Both cash legs may be tiny, or an unscaled annuity may overflow,
    // without changing the fair spread.
    for (time, hazard, exposure) in [(1., 1e-200_f64, 1e-200), (5., 0.02, 1e308)] {
        cube.times[0] = time;
        cube.data.fill(exposure);
        let (protection, premium, fair) =
            try_price_contingent_cds(&cube, 0, None, &curve, hazard, 0.6, 0.02).unwrap();
        let loss = -(-hazard * time).exp_m1();
        let annuity = (1. - 0.5 * loss) * time;
        assert_eq!(protection, 0.6 * loss * exposure);
        assert!((premium / (0.02 * annuity * exposure) - 1.).abs() < 1e-14);
        assert!((fair / (0.6 * loss / annuity) - 1.).abs() < 1e-14);
    }
}

#[test]
fn shifted_cir_drift_matches_the_log_default_density_gradient() {
    use common::{Jet1dExpect, assert_rel_close, check_jet2_and_tape_parity_1d};
    use ql_xva::{BrigoVrinsWwmCvaSpec, compute_brigo_vrins_wwm_cva as value};
    fn spec<T: Real>(shift: T, bridge: bool) -> BrigoVrinsWwmCvaSpec<T> {
        let c = T::from_f64;
        BrigoVrinsWwmCvaSpec {
            times: vec![0.5, 1., 2.],
            discount_rate: c(0.03),
            base_mtm_profile: vec![c(10.), c(12.), c(11.)],
            exposure_vol_nu: c(8.),
            is_brownian_bridge_swap: bridge,
            y0: c(0.02),
            cir_kappa: c(0.35),
            cir_theta: c(0.025),
            cir_vol: c(0.08),
            intensity_shift_psi: shift,
            wwr_correlation: c(0.6),
            lgd: c(0.6),
        }
    }
    // Differentiate log(−∂P/∂T) in the unshifted CIR state at 85 digits,
    // then apply the same four-point quadrature and right-endpoint CVA.
    for (bridge, shift, cva, d1, d2) in [
        (
            false,
            2.853007729959648,
            0.39738824276915026,
            12.496277925944965,
            -25.01841246166035,
        ),
        (
            true,
            1.2740901371171895,
            0.36102657817486145,
            12.01798178402842,
            -25.454642862643725,
        ),
    ] {
        assert_rel_close(
            value(&spec(0.005, bridge)).wwm_drift_shifts[2],
            shift,
            1e-13,
        );
        let (price, _) = check_jet2_and_tape_parity_1d!(
            0.005,
            Jet1dExpect::RelClose { d1, d2, tol: 5e-13 },
            |psi| value(&spec(psi, bridge)).wwm_cva
        );
        assert_rel_close(price, cva, 1e-13);
    }
}

#[test]
fn shifted_cir_deterministic_limits_preserve_default_mass_and_bridge_variance() {
    use ql_xva::{BrigoVrinsWwmCvaSpec, compute_brigo_vrins_wwm_cva as value};
    let mut s = BrigoVrinsWwmCvaSpec {
        times: vec![0., 1., 2.],
        discount_rate: 0.,
        base_mtm_profile: vec![1.; 3],
        exposure_vol_nu: 0.,
        is_brownian_bridge_swap: false,
        y0: 0.03,
        cir_kappa: 0.5,
        cir_theta: 0.03,
        cir_vol: 0.,
        intensity_shift_psi: 0.01,
        wwr_correlation: 0.6,
        lgd: 1.,
    };
    let r = value(&s);
    assert_eq!(r.survival_probabilities[0], 1.);
    common::assert_rel_close(r.wwm_cva, -(-0.08_f64).exp_m1(), 1e-14);
    s.cir_vol = 0.2;
    s.y0 = 0.;
    s.cir_theta = 0.;
    s.intensity_shift_psi = 1e-20;
    s.exposure_vol_nu = 1.;
    s.is_brownian_bridge_swap = true;
    s.times = vec![0., 100.];
    s.base_mtm_profile = vec![0., 0.];
    let r = value(&s);
    assert_eq!(r.wwm_drift_shifts, [0.; 2]);
    assert_eq!(r.wwm_epe_profile[0], 0.);
    let last = (100. / 201. / std::f64::consts::TAU).sqrt();
    common::assert_rel_close(r.wwm_epe_profile[1], last, 1e-14);
    common::assert_rel_close(r.wwm_cva, 1e-18 * last, 1e-14);
}

#[test]
fn marshall_olkin_uses_competing_hazards_without_a_minimum_default_rate() {
    use ql_xva::{
        CrepeyBieleckiMarshallOlkinBilateralXvaSpec,
        compute_crepey_bielecki_marshall_olkin_bilateral_xva as value,
    };
    for h in [0., 1e-20, 0.01] {
        let s = CrepeyBieleckiMarshallOlkinBilateralXvaSpec {
            times: vec![0.5, 1.],
            expected_positive_exposure: vec![1., 1.],
            expected_negative_exposure: vec![2., 2.],
            risk_free_rate: 0.,
            lambda_institution_idio: h,
            lambda_counterparty_idio: 2. * h,
            lambda_common_shock_12: h,
            recovery_institution: 0.,
            recovery_counterparty: 0.,
            recovery_counterparty_simultaneous: 0.,
            gap_exposure_multiplier: 0.,
            funding_borrowing_spread: 0.,
            funding_lending_spread: 0.,
        };
        let r = value(&s);
        assert_eq!(r.total_first_to_default_intensity, 4. * h);
        if h == 0. {
            assert_eq!(r.total_bilateral_xva, 0.);
            assert_eq!(r.kendall_tau_default_correlation, 0.);
        } else {
            let joint = -(-4. * h).exp_m1();
            common::assert_rel_close(r.kendall_tau_default_correlation, 0.25, 1e-14);
            common::assert_rel_close(r.simultaneous_default_prob_to_maturity, 0.25 * joint, 1e-14);
            common::assert_rel_close(r.bilateral_cva_total, 0.75 * joint, 1e-14);
            common::assert_rel_close(r.bilateral_dva, joint, 1e-14);
        }
    }
}

#[test]
fn turlakov_weights_tail_events_and_funds_posted_collateral() {
    use ql_xva::{TurlakovWwrSpec, compute_turlakov_wwr_cva_fva as value};
    let c = Dual::<1>::from_value;
    for (p, threshold, lambda) in [
        (0.0_f64, 0.2, 2.),
        (0.1, 0.2, 0.),
        (0.1, 0.2, 2.),
        (0.1, 0.2, 20.),
        (0.1, 0., 2.),
        (1e-20, 2e-20, 2e19),
    ] {
        let hazard = 1e-20;
        let r = value(&TurlakovWwrSpec {
            times: vec![1.],
            base_epe: vec![c(10.)],
            stressed_epe: vec![c(30.)],
            base_mtm: vec![c(-2.)],
            stressed_mtm: vec![c(4.)],
            sovereign_hazard_rate: c(-(-p).ln_1p()),
            counterparty_hazard_rate: c(hazard),
            crisis_prob_threshold: c(threshold),
            coupling_lambda: Dual::variable(lambda, 0),
            lgd: c(1.),
            base_funding_spread: c(0.01),
            stressed_funding_spread: c(0.02),
            discount_rate: c(0.),
        });
        let attenuation = 1. - (p / threshold).tanh();
        let w = (lambda * p).min(1.) * attenuation;
        common::assert_rel_close(r.base_cva.val, hazard * 10., 1e-14);
        common::assert_rel_close(r.wwr_cva.val, hazard * (10. + w * 20.), 1e-14);
        common::assert_rel_close(r.base_fva.val, 0.02, 1e-14);
        common::assert_rel_close(r.wwr_fva.val, 0.02 - w * 0.10, 1e-14);
        let dw = if lambda * p > 1. { 0. } else { p * attenuation };
        assert!((r.wwr_fva.d[0] + dw * 0.10).abs() <= dw * 1e-14);
    }
}

#[test]
fn first_to_default_joint_tails_are_priced_before_the_survival_subtraction() {
    // Independent integration of phi(x) Phi((y-rho*x)/sqrt(1-rho²))
    // over the interval of the defaulting name at both bank survival dates.
    let curve = FlatForwardCurve::new(Date::EPOCH, 0.);
    for (t0, hc, hb, rho, expected) in [
        (0.9, 12.5, 20., -0.95, 1.3555273273233786e-211),
        (0.1, 1e-20, 5., 0.95, 7.226674734548878e-186),
        (0.9, 0.01, 0.25, 0.95, 2.73384917985361e-9),
    ] {
        let mut cube = NpvCube::new(1, vec![t0, 1.], 1);
        cube.data[1] = 1.;
        let r = ql_xva::compute_correlated_first_to_default_bilateral_xva(
            &cube, &curve, None, hc, 1., hb, 1., 0., rho,
        );
        common::assert_rel_close(r.cva, expected, 3e-11);
    }
}

#[test]
fn first_to_default_copula_preserves_rare_margins_and_smooth_rho_risk() {
    use ql_xva::compute_correlated_first_to_default_bilateral_xva as value;
    let curve = FlatForwardCurve::new(Date::EPOCH, 0.);
    let mut cube = NpvCube::new(1, vec![1.], 2);
    cube.data = vec![2., -2.];
    // At |rho|=.9, conditional on the rare default the other party has
    // defaulted (or survived) with probability within 1e−60 of one.
    let h = 1e-20;
    for (rho, fraction) in [(-0.9, 1.), (0., 0.5 * (1. + (-0.5_f64).exp())), (0.9, 0.5)] {
        let r = value(&cube, &curve, None, h, 1., 0.5, 1., 0., rho);
        common::assert_rel_close(r.cva, fraction * h, 1e-13);
        let r = value(&cube, &curve, None, 0.5, 1., h, 1., 0., rho);
        common::assert_rel_close(r.dva, fraction * h, 1e-13);
    }
    let c = Dual::<1>::from_value;
    let curve = FlatForwardCurve::new(Date::EPOCH, c(0.));
    let mut cube = NpvCube::new(1, vec![1.], 1);
    cube.data = vec![c(1.)];
    let rate = c(std::f64::consts::LN_2);
    let r = value(
        &cube,
        &curve,
        None,
        rate,
        c(1.),
        rate,
        c(1.),
        c(1.),
        Dual::variable(0., 0),
    );
    // Φ₂(0,0;ρ) = 1/4 + asin(ρ)/(2π).
    common::assert_rel_close(r.cva.d[0], -0.5 / std::f64::consts::TAU, 1e-14);
    common::assert_rel_close(r.fva.d[0], 1. / std::f64::consts::TAU, 1e-14);
}

#[test]
fn wrong_way_calibration_preserves_the_survival_curve_at_extreme_loadings() {
    let curve = FlatForwardCurve::new(Date::EPOCH, 0.);
    let mut cube = NpvCube::new(1, vec![1.], 2);
    cube.data.copy_from_slice(&[1., 3.]);
    let value = |hazard, loading| {
        ql_xva::compute_xva_with_wwr(&cube, &curve, None, hazard, 1., 0., 0., 1., loading)
    };
    assert_eq!(value(0., 100.).cva, 0.);
    // At a marginal survival of 1/4, one path has effectively defaulted
    // and the surviving path has a conditional survival probability of 1/2.
    for (loading, funding) in [(100., 0.25), (-100., 0.75)] {
        let result = value(4.0_f64.ln(), loading);
        assert!((result.fva - funding).abs() < 1e-13);
        assert!((result.cva - (2. - funding)).abs() < 1e-13);
    }

    let mut cube = NpvCube::new(1, vec![1., 2.], 2);
    cube.data.fill(1.);
    for hazard in [400., 720., 800.] {
        let report =
            ql_xva::compute_xva_with_wwr(&cube, &curve, None, hazard, 1., 0.01, 1., 1., 1.);
        assert_eq!(report.cva, 1.);
        assert_eq!(report.fva, (-hazard).exp() * (-0.01_f64).exp());
    }
}

#[test]
fn wrong_way_calibration_propagates_mixed_risk_at_zero_loading() {
    use ql_ad::Dual2;
    type D = Dual2<2>;
    let curve = FlatForwardCurve::new(Date::EPOCH, D::zero());
    let mut cube = NpvCube::new(1, vec![1.], 2);
    cube.data.copy_from_slice(&[D::one(), D::from_value(3.)]);
    // The paths have mean 2 and variance 1. At zero loading the calibration
    // removes the mean, so the loading derivative is h exp(-h) times variance.
    for h in [0., 0.25, 1.] {
        let cva = ql_xva::compute_xva_with_wwr(
            &cube,
            &curve,
            None,
            D::variable(h, 0),
            D::one(),
            D::zero(),
            D::zero(),
            D::zero(),
            D::variable(0., 1),
        )
        .cva;
        let s = (-h).exp();
        assert!((cva.d1[0] - 2. * s).abs() < 1e-13);
        assert!((cva.d1[1] - h * s).abs() < 1e-13);
        assert!((cva.d2[0][1] - (1. - h) * s).abs() < 1e-13);
        assert!(cva.d2[1][1].abs() < 1e-13);
    }
}

#[test]
fn wwr_zero_preserves_ad_and_epe() {
    use ql_ad::Dual;
    let mut cube = NpvCube::<Dual<2>>::new(1, vec![0.0, 1.0, 2.0], 2);
    for (t, vals) in [(0, [0.0, 0.0]), (1, [1.0, 2.0]), (2, [2.0, 3.0])] {
        for (p, v) in vals.into_iter().enumerate() {
            cube.set(0, t, p, Dual::from_value(v));
        }
    }
    let curve = FlatForwardCurve::new(Date(0), Dual::from_value(0.02));
    let report = ql_xva::compute_xva_with_wwr(
        &cube,
        &curve,
        None,
        Dual::from_value(0.02),
        Dual::from_value(0.6),
        Dual::from_value(0.01),
        Dual::from_value(0.5),
        Dual::from_value(0.01),
        Dual::variable(0.0, 0),
    );
    assert!(report.epe.val > 0.0 && report.cva.val.is_finite() && report.cva.d[0].is_finite());
}

#[test]
fn frtb_sa_ima_and_bilateral_xva_invariants() {
    let sa = ql_xva::compute_frtb_sa(&ql_xva::FrtbSaSpec {
        buckets: vec![ql_xva::FrtbSensitivityBucket {
            risk_class: ql_xva::FrtbRiskClass::Girr,
            bucket_id: 0,
            delta_sensitivities: vec![100.0, -40.0],
            delta_risk_weights: vec![0.015, 0.015],
            vega_sensitivities: vec![25.0, 10.0],
            vega_risk_weights: vec![0.55, 0.55],
            curvature_up_pnl: vec![-2.5, -1.0],
            curvature_down_pnl: vec![1.5, 0.5],
            curvature_shock_weights: vec![0.015, 0.015],
            intra_bucket_corr: vec![vec![1.0, 0.5], vec![0.5, 1.0]],
        }],
        inter_bucket_corr: vec![],
        drc_obligors: vec![
            ql_xva::FrtbDrcObligor {
                bucket_id: 0,
                notional: 1000.0,
                mark_to_market_pnl: 0.0,
                lgd: 0.6,
                maturity: 1.0,
                default_risk_weight: 0.03,
            },
            ql_xva::FrtbDrcObligor {
                bucket_id: 0,
                notional: -500.0,
                mark_to_market_pnl: 0.0,
                lgd: 0.6,
                maturity: 1.0,
                default_risk_weight: 0.06,
            },
        ],
        exotic_residual_notionals: vec![200.0],
        other_residual_notionals: vec![500.0],
    });
    assert!(sa.sbm_charge > 10.0 && sa.drc_charge > 0.0 && (sa.rrao_charge - 2.5).abs() < 1e-12);

    let scen = vec![
        vec![-0.05, -0.02],
        vec![-0.04, -0.03],
        vec![-0.01, 0.01],
        vec![0.02, 0.03],
    ];
    let ima = ql_xva::compute_frtb_ima(&ql_xva::FrtbImaSpec {
        position_weights: vec![0.6, 0.4],
        horizon_scenario_pnls: [scen.clone(), scen.clone(), scen.clone(), scen.clone(), scen],
        confidence: 0.5,
        ses_addon: 0.01,
    });
    let euler_sum: f64 = ima.euler_component_es.iter().sum();
    assert!((euler_sum - ima.liquidity_adjusted_es).abs() < 1e-12);
    assert!(ima.marginal_es.iter().all(|&m| m > 0.0));

    let mut cube = NpvCube::new(1, vec![1.0, 2.0], 2);
    cube.set(0, 0, 0, 100.0);
    cube.set(0, 0, 1, 120.0);
    cube.set(0, 1, 0, 80.0);
    cube.set(0, 1, 1, 110.0);
    let spec_rf = ql_xva::BilateralFundingSpec {
        lgd_counterparty: 0.6,
        lgd_own: 0.6,
        funding_borrow_spread: 0.01,
        funding_lend_spread: 0.005,
        collateral_pay_spread: 0.002,
        collateral_rec_spread: 0.001,
        close_out: ql_xva::XvaCloseOutConvention::RiskFree,
    };
    let mut spec_rep = spec_rf;
    spec_rep.close_out = ql_xva::XvaCloseOutConvention::Replacement;
    let rf = ql_xva::compute_bilateral_xva(
        &cube,
        None,
        &[0.98, 0.96],
        &[0.97, 0.94],
        &[0.98, 0.96],
        &spec_rf,
    );
    let rep = ql_xva::compute_bilateral_xva(
        &cube,
        None,
        &[0.98, 0.96],
        &[0.97, 0.94],
        &[0.98, 0.96],
        &spec_rep,
    );
    assert!(rep.fixed_point_iterations >= 4);
    assert!(rep.total_xva > 0.0 && rep.total_xva < rf.total_xva);
}

#[test]
fn cre52_diagnostics_track_contacts_only_on_the_binding_basis() {
    use ql_xva::*;
    let calc = |v, margin: Option<(f64, f64, f64)>| {
        let (collateral, threshold, nica) = margin.unwrap_or_default();
        try_compute_sa_ccr_ead_v16(&SaCcrNettingSet {
            trades: vec![SaCcrTrade {
                mtm: v,
                notional: 100.,
                maturity: 1.,
                asset_class: SaCcrAssetClass::Fx {
                    pair: "EUR/USD".into(),
                },
                is_long_primary: true,
                option_spec: None,
            }],
            collateral,
            is_margined: margin.is_some(),
            threshold,
            mta: 0.,
            nica,
            mpor_years: 0.04,
        })
        .unwrap()
    };
    // At a zero net mark the PFE slope jumps even when RC is strictly
    // threshold-bound. At V-C = TH > 0 only the RC slope jumps.
    for (mark, terms, left, right) in [
        (0., None, 0.7, 1.4),
        (0., Some((0., 2., 0.)), 0.7, 0.),
        (2., Some((0., 2., 0.)), 0., 1.4),
        (0., Some((0., 100., 0.)), 0.7, 1.4),
    ] {
        let r = calc(mark, terms);
        assert!(r.non_differentiable, "{mark} {terms:?}");
        for (h, slope) in [(-1e-6, left), (1e-6, right)] {
            let fd = (calc(mark + h, terms).report.ead - r.report.ead) / h;
            assert!((fd - slope).abs() < 1e-6, "{fd} vs {slope}");
        }
    }
    // An RC floor at zero is live only when the inner maximum reaches it.
    assert!(calc(-1., Some((0., 0., 0.))).non_differentiable);
    assert!(!calc(0., Some((1., 1., 2.))).non_differentiable);
    // The losing calculation alone touches zero, once on each basis.
    assert!(!calc(0., Some((0., 100., 1.))).non_differentiable);
    assert!(!calc(1., Some((2., 3., 1.))).non_differentiable);
}

#[test]
fn cre52_margined_cap_reports_the_binding_components_and_risk() {
    use ql_xva::*;
    type D = Dual<5>;
    let c = D::from_value;
    let v = D::variable(10_000., 0);
    let collateral = D::variable(6_000., 1);
    let nica = D::variable(2_000., 2);
    let notional = D::variable(1_000_000., 3);
    // At TH = 38k both branches give 48k before alpha. Retain the margined branch.
    for (th, rc, addon, mark_delta, cash_delta, nica_delta, th_delta) in [
        (1_000., 4_000., 12_000., 1., -1., 0., 0.),
        (37_999., 35_999., 12_000., 0., 0., -1., 1.),
        (38_000., 36_000., 12_000., 0., 0., -1., 1.),
        (38_001., 8_000., 40_000., 1., 0., -1., 0.),
        (100_000., 8_000., 40_000., 1., 0., -1., 0.),
    ] {
        let threshold = D::variable(th, 4);
        let legacy = try_compute_sa_ccr_ead_v16(&SaCcrNettingSet {
            trades: vec![SaCcrTrade {
                mtm: v,
                notional,
                maturity: 1.,
                asset_class: SaCcrAssetClass::Fx {
                    pair: "EUR/USD".into(),
                },
                is_long_primary: true,
                option_spec: None,
            }],
            collateral,
            is_margined: true,
            threshold,
            mta: c(0.),
            nica,
            mpor_years: 0.04,
        })
        .unwrap();
        let spec = SaCcrCapitalSpec {
            profile: RegulatoryProfile::BaselIII2023,
            capital_ratio_requirement: 0.08,
            kva_hurdle_rate: 0.1,
            kva_horizon_years: 1.,
            kva_discount_factor: c(1.),
            netting_sets: vec![SaCcrNettingSetSpec {
                netting_set_id: "ns".into(),
                counterparty_id: "c".into(),
                cva_bucket_risk_weight: 0.02,
                counterparty_rw_ccr: 0.3,
                effective_maturity_years: 1.,
                margin: Some(SaCcrMarginAgreement {
                    margined: true,
                    collateral_held_reporting: collateral,
                    threshold_reporting: threshold,
                    mta_reporting: c(0.),
                    nica_reporting: nica,
                    mpor_business_days: 10,
                }),
                trades: vec![v15_trade(
                    "fx",
                    SaCcrCapitalAssetClass::ForeignExchange,
                    "EUR/USD",
                    "EUR/USD",
                    notional,
                    1.,
                    v,
                )],
            }],
            frtb_positions: vec![],
            caps: SaCcrCapitalCaps {
                max_total_ead: Some(70_000.),
                max_total_rwa: None,
                max_leverage_exposure: None,
            },
        };
        let report = try_evaluate_sa_ccr_capital(&spec).unwrap();
        // Eligible VM is a separate quote. This exposure keeps the
        // 10-day add-on even when the unmargined EAD cap binds.
        let lev = spec
            .try_lev30_derivative_exposure(&[("ns", collateral - nica)])
            .unwrap();
        assert!((lev.val - 1.4 * (6_000. + 12_000.)).abs() < 1e-10);
        for (slope, expected) in lev.d.into_iter().zip([1., -1., 1., 0.012, 0.]) {
            assert!((slope - 1.4 * expected).abs() < 1e-14);
        }
        let row = &report.netting_sets[0];
        assert_eq!(row.non_differentiable, th == 38_000.);
        assert_eq!(legacy.non_differentiable, th == 38_000.);
        assert!(report.cap_status.ead_ok);
        assert_eq!(
            row.net_collateral_c.val,
            if th > 38_000. { 2_000. } else { 6_000. }
        );
        for (r, a, p, e) in [
            (row.replacement_cost, row.addon_aggregate, row.pfe, row.ead),
            (
                legacy.report.rc,
                legacy.report.add_on_fx,
                legacy.report.pfe,
                legacy.report.ead,
            ),
        ] {
            assert_eq!(r.val, rc);
            assert!((a.val - addon).abs() < 1e-10);
            assert_eq!(a.val, p.val);
            assert_eq!(e.val, 1.4 * (r.val + p.val));
            let expected = [mark_delta, cash_delta, nica_delta, addon / 1e6, th_delta];
            for (slope, unit) in e.d.into_iter().zip(expected) {
                assert!((slope - 1.4 * unit).abs() < 1e-14);
            }
        }
    }
}

#[test]
fn lev30_uses_only_supplied_vm_and_the_addon_before_the_pfe_multiplier() {
    use ql_ad::{TapeScope, TapeVar};
    use ql_xva::*;
    let guard = TapeScope::guard();
    let c = TapeVar::from_f64;
    let [held, posted] = TapeScope::with_active(|g| [g.input(12.), g.input(-8.)]);
    let set = |id: &str, value| {
        let mut trade = v15_trade(
            id,
            SaCcrAssetClassV15::ForeignExchange,
            "EUR/USD",
            "USD",
            c(100.),
            1.,
            c(value),
        );
        trade.netting_set_id = id.into();
        SaCcrNettingSetSpecV15 {
            counterparty_id: "counterparty".into(),
            netting_set_id: id.into(),
            cva_bucket_risk_weight: 0.02,
            counterparty_rw_ccr: 0.2,
            effective_maturity_years: 1.,
            margin: None,
            trades: vec![trade],
        }
    };
    let mut spec = capital_v15_spec(
        RegulatoryProfile::BaselIII2023,
        vec![
            set("held", 20.),
            set("posted", -3.),
            set("liability", -100.),
        ],
    );
    let vm = [("liability", c(0.)), ("held", held), ("posted", posted)];
    let before = TapeScope::with_active(|g| g.len());
    for bad in [
        &vm[..2],
        &[vm[0], vm[1], vm[1]],
        &[vm[1], vm[2], ("unknown", c(0.))],
    ] {
        assert!(spec.try_lev30_derivative_exposure(bad).is_err());
        assert_eq!(before, TapeScope::with_active(|g| g.len()));
    }
    let lev = spec.try_lev30_derivative_exposure(&vm).unwrap();
    // RC by legal set is 8, 5 and 0. Each add-on is 4, including the liability.
    assert!((lev.val() - 1.4 * (8. + 5. + 3. * 4.)).abs() < 2e-14);
    let grad = guard.stop().unwrap().gradient_from(lev);
    assert_eq!(grad.gradient(held), -1.4);
    assert_eq!(grad.gradient(posted), -1.4);
    spec.profile = RegulatoryProfile::NfraOrder4_2023;
    assert!(spec.try_lev30_derivative_exposure(&vm).is_err());
}

#[test]
fn cre52_one_day_delta_has_a_separate_ten_day_maturity_floor() {
    use ql_xva::*;
    let mut option = v15_trade(
        "short",
        SaCcrAssetClassV15::ForeignExchange,
        "EUR/USD",
        "USD",
        100.,
        1.,
        0.,
    );
    option.end_years = 1. / 250.;
    option.option_kind = SaCcrOptionKindV15::BoughtCall;
    option.option_strike = 1.04;
    let expected = |expiry: f64| {
        let width = 0.15 * expiry.sqrt();
        1.4 * 100. * 0.04 * 0.2 * ql_math::norm_cdf(-1.04_f64.ln() / width + width / 2.)
    };
    let row = evaluate_v15(vec![option.clone()], "cp", 0., 1.);
    assert!((row.total_ead / expected(1. / 250.) - 1.).abs() < 1e-13);
    let legacy = evaluate_v15_with_profile(
        RegulatoryProfile::NfraOrder4_2023,
        vec![option.clone()],
        "cp",
        0.2,
        0.,
        1.,
    );
    assert!((legacy.total_ead / expected(10. / 250.) - 1.).abs() < 1e-13);
    option.end_years = 0.;
    assert_eq!(evaluate_v15(vec![option], "cp", 0., 1.).total_ead, 0.);
}

#[test]
fn cre52_offsets_marks_and_transfer_floors_before_rounding() {
    use ql_xva::*;
    let c = Dual::<1>::from_value;
    let mark = c(1e16);
    for (delta, margined) in [(1., false), (-1., false), (0., true)] {
        let residual = Dual::variable(if margined { 1. } else { delta }, 0);
        let nica = if margined { mark } else { c(0.) };
        let mta = if margined { residual } else { c(0.) };
        let extra = if margined { c(0.) } else { residual };
        let t = |mtm, notional| SaCcrTrade {
            mtm,
            notional: c(notional),
            maturity: 1.,
            asset_class: SaCcrAssetClass::Fx {
                pair: "EUR/USD".into(),
            },
            is_long_primary: true,
            option_spec: None,
        };
        let plain = try_compute_sa_ccr_ead(&SaCcrNettingSet {
            trades: vec![t(mark, 100.), t(extra, 0.)],
            collateral: mark,
            is_margined: margined,
            threshold: nica,
            mta,
            nica,
            mpor_years: 0.04,
        })
        .unwrap();
        let trade = |id, notional, mtm| {
            v15_trade(
                id,
                SaCcrAssetClassV15::ForeignExchange,
                "EUR/USD",
                "USD",
                c(notional),
                1.,
                mtm,
            )
        };
        let other = evaluate_v15_sets(
            RegulatoryProfile::BaselIII2023,
            vec![SaCcrNettingSetSpecV15 {
                netting_set_id: "ns".into(),
                counterparty_id: "cp".into(),
                cva_bucket_risk_weight: 0.02,
                counterparty_rw_ccr: 0.2,
                effective_maturity_years: 1.,
                margin: Some(SaCcrMarginAgreementV15 {
                    margined,
                    collateral_held_reporting: mark,
                    threshold_reporting: nica,
                    mta_reporting: mta,
                    nica_reporting: nica,
                    mpor_business_days: 10,
                }),
                trades: vec![trade("a", 100., mark), trade("b", 0., extra)],
            }],
        );
        let addon = if margined { 1.2 } else { 4. };
        let (rc, pfe) = if delta < 0. {
            (
                c(0.),
                ((residual / (1.9 * addon)).exp() * 0.95 + 0.05) * addon,
            )
        } else {
            (residual, c(addon))
        };
        for (r, p, e) in [
            (plain.rc, plain.pfe, plain.ead),
            (other.total_rc, other.total_pfe, other.total_ead),
        ] {
            assert_eq!(r.into_parts(), rc.into_parts());
            assert!((p.val - pfe.val).abs() < 1e-14 && (p.d[0] - pfe.d[0]).abs() < 1e-14);
            assert_eq!(e.into_parts(), ((r + p) * 1.4).into_parts());
        }
    }
}

#[test]
fn cre52_commodity_type_has_a_single_factor_after_netting() {
    use ql_xva::*;
    let t = |n, long| SaCcrTrade {
        mtm: 0.,
        notional: n,
        maturity: 1.,
        is_long_primary: long,
        option_spec: None,
        asset_class: SaCcrAssetClass::Commodity {
            hedging_set: "metals".into(),
            sub_class: "copper".into(),
            supervisory_factor: 0.18,
        },
    };
    let mut s = SaCcrNettingSet {
        trades: vec![t(1e16, true), t(1e16 - 2., false)],
        collateral: 0.,
        is_margined: false,
        threshold: 0.,
        mta: 0.,
        nica: 0.,
        mpor_years: 0.,
    };
    assert!((try_compute_sa_ccr_ead(&s).unwrap().ead - 1.4 * 0.18 * 2.).abs() < 1e-14);
    if let SaCcrAssetClass::Commodity {
        supervisory_factor, ..
    } = &mut s.trades[1].asset_class
    {
        *supervisory_factor = 0.4;
    }
    assert!(matches!(
        try_compute_sa_ccr_ead(&s),
        Err(SaCcrEadError::InvalidParameter(_))
    ));
}

#[test]
fn cre52_adjusted_ir_and_ba_cva_preserve_homogeneity_across_scales() {
    use ql_xva::{RegulatoryProfileV15, SaCcrAssetClassV15::InterestRate};
    let rw = 0.02;
    let profile = RegulatoryProfileV15::BaselIII2023;
    let df = RegulatoryProfileV15::cva_maturity_discount_factor(1.);
    for n in [1., 1e-200, 1e155, 1e200] {
        let trade = |id: &str, sign, years| {
            let mut t = v15_trade(
                id,
                InterestRate,
                "USD",
                "USD",
                Dual::<1>::variable(n, 0),
                sign,
                Dual::from_value(0.),
            );
            t.end_years = years;
            t
        };
        let report = evaluate_v15(vec![trade("a", 1., 0.5), trade("b", -1., 2.)], "cp", rw, 1.);
        let unit = 0.005 * (1.5 - 1.4 * 0.5_f64.sqrt()).sqrt();
        for (total, expected) in [
            (report.total_ead, 1.4 * unit),
            (
                report.ba_cva_capital,
                profile.cva_discount_scalar() * unit * rw * df,
            ),
        ] {
            assert!((total.val / n / expected - 1.).abs() < 1e-13);
            assert!((total.d[0] / expected - 1.).abs() < 1e-13);
        }
    }
}

#[test]
fn cre52_mixed_entities_and_commodities_keep_per_unit_risk() {
    use SaCcrAssetClassV15::{Commodity, CreditSingleName, EquityIndex, EquitySingleName};
    use ql_xva::*;
    let sd = -(-0.05_f64).exp_m1() / 0.05;
    let unit = (0.32_f64.powi(2) + 0.20_f64.powi(2) - 2. * 0.5 * 0.8 * 0.32 * 0.20).sqrt();
    for n in [1., 1e-200, 1e200] {
        let v = Dual::<1>::variable(n, 0);
        let z = Dual::from_value(0.);
        let rows = [
            (
                "Corp",
                CreditSingleName,
                SaCcrAssetClass::Credit {
                    entity: "Corp".into(),
                    is_index: false,
                    supervisory_factor: 0.0038,
                },
                true,
                sd,
            ),
            (
                "Share",
                EquitySingleName,
                SaCcrAssetClass::Equity {
                    entity: "Share".into(),
                    is_index: false,
                },
                true,
                1.,
            ),
            (
                "Index",
                EquityIndex,
                SaCcrAssetClass::Equity {
                    entity: "Index".into(),
                    is_index: true,
                },
                false,
                1.,
            ),
            (
                "Oil",
                Commodity,
                SaCcrAssetClass::Commodity {
                    hedging_set: "Energy".into(),
                    sub_class: "Oil".into(),
                    supervisory_factor: 0.18,
                },
                true,
                1.,
            ),
        ];
        let trades = rows
            .iter()
            .map(|(id, class, _, long, s)| {
                v15_trade(
                    id,
                    *class,
                    "USD",
                    id,
                    v * *s,
                    if *long { 1. } else { -1. },
                    z,
                )
            })
            .collect();
        let v15 = evaluate_v15(trades, "cp", 0.02, 1.);
        let trades = rows
            .into_iter()
            .map(|(_, _, asset_class, is_long_primary, _)| SaCcrTrade {
                mtm: z,
                notional: v,
                maturity: 1.,
                asset_class,
                is_long_primary,
                option_spec: None,
            })
            .collect();
        let v16 = try_compute_sa_ccr_ead(&SaCcrNettingSet {
            trades,
            collateral: z,
            is_margined: false,
            threshold: z,
            mta: z,
            nica: z,
            mpor_years: 0.04,
        })
        .unwrap();
        for (total, expected) in [
            (v16.add_on_credit, sd * 0.0038),
            (v16.add_on_equity, unit),
            (v16.add_on_commodity, 0.18),
            (v15.total_ead, 1.4 * (sd * 0.0038 + unit + 0.18)),
        ] {
            assert!((total.val / n / expected - 1.).abs() < 1e-13);
            assert!((total.d[0] / expected - 1.).abs() < 1e-13);
        }
    }
}

#[test]
fn mar50_ba_cva_keeps_scale_and_risk_for_eligible_and_misaligned_hedges() {
    use ql_xva::*;
    let df = -(-0.05_f64).exp_m1() / 0.05;
    let c = Dual::<1>::from_value;
    for n in [1., 1e-200, 1e200] {
        let v = Dual::variable(n, 0);
        let mut spec = BaCvaPortfolioSpec {
            counterparties: vec![BaCvaCounterpartySpec {
                risk_weight: c(0.02),
                effective_maturity: c(1.),
                ead: v,
                single_name_hedges: vec![],
            }],
            index_hedges: vec![],
            hurdle_rate: c(0.1),
            risk_free_rate: c(0.02),
        };
        let scva = 0.02 * df / 1.4;
        let unhedged = try_compute_ba_cva_capital(&spec).unwrap();
        assert!(!unhedged.non_differentiable);
        spec.counterparties[0]
            .single_name_hedges
            .push(BaCvaSingleNameHedge {
                notional: v * 0.5,
                maturity: c(1.),
                hedge_correlation: 0.8,
            });
        spec.index_hedges.push(BaCvaIndexHedge {
            notional: v * 0.1,
            maturity: c(1.),
            risk_weight: c(0.03),
        });
        let mut full = BaCvaPortfolioSpecWithHedgeRw::from(&spec);
        let legacy = try_compute_ba_cva_capital(&spec).unwrap();
        let explicit = try_compute_ba_cva_capital_with_hedge_rw(&full).unwrap();
        assert_eq!(legacy, explicit);
        let [a, b] = [&legacy.report, &explicit.report].map(|r| {
            [
                r.k_reduced,
                r.k_hedged,
                r.k_full,
                r.capital_charge,
                r.kva_charge,
            ]
            .map(Dual::into_parts)
        });
        assert_eq!(a, b);
        for (x, y) in legacy
            .report
            .scva_by_counterparty
            .iter()
            .zip(&explicit.report.scva_by_counterparty)
        {
            assert_eq!(x.into_parts(), y.into_parts());
        }
        for (rw, eligible) in [(0.02, true), (0.04, true), (0.04, false)] {
            let hedge = &mut full.counterparties[0].single_name_hedges[0];
            hedge.reference_risk_weight = c(rw);
            hedge.eligible = eligible;
            let r = try_compute_ba_cva_capital_with_hedge_rw(&full)
                .unwrap()
                .report;
            let h = if eligible { 0.5 * rw * df } else { 0. };
            let net = scva - 0.8 * h;
            let k = (0.5 * net - 0.003 * df)
                .hypot(0.75_f64.sqrt() * net)
                .hypot(0.6 * h);
            let unit = 0.65 * (0.25 * scva + 0.75 * k);
            for (x, expected) in [
                (unhedged.report.capital_charge, 0.65 * scva),
                (r.k_reduced, scva),
                (r.k_hedged, k),
                (r.capital_charge, unit),
                (r.kva_charge, unit * 0.08 * df),
            ] {
                assert!((x.val / n / expected - 1.).abs() < 1e-13);
                assert!((x.d[0] / expected - 1.).abs() < 1e-13);
            }
        }
    }
}

#[test]
fn mar50_matched_hedges_preserve_the_unmatched_amount_and_delta() {
    use ql_xva::*;
    let c = Dual::<1>::from_value;
    let n = 2_f64.powi(82);
    let residual = Dual::variable(1., 0);
    let target = 0.02 * -(-0.05_f64).exp_m1() / 0.05;
    for notionals in [[c(n), residual], [residual, c(n)]] {
        let cp = BaCvaCounterpartySpec {
            ead: c(1.4 * n),
            risk_weight: c(0.02),
            effective_maturity: c(1.),
            single_name_hedges: notionals
                .map(|notional| BaCvaSingleNameHedge {
                    notional,
                    maturity: c(1.),
                    hedge_correlation: 1.,
                })
                .to_vec(),
        };
        let s = GreenFrtbCvaHedgeCapitalSpec {
            counterparty_sacr_eads: vec![cp.ead],
            counterparty_effective_maturities: vec![cp.effective_maturity],
            counterparty_risk_weights: vec![cp.risk_weight],
            single_name_hedge_notionals: notionals.to_vec(),
            single_name_hedge_maturities: vec![c(1.); 2],
            hedge_reference_correlations_rhc: vec![c(1.); 2],
            index_hedge_notional: c(0.),
            index_hedge_maturity: c(1.),
            index_risk_weight: c(0.01),
            sa_cva_spread_deltas: vec![],
            sa_cva_vega_sensitivities: vec![],
            hurdle_rate_gamma_k: c(0.12),
            hedge_margin_funding_spread: c(0.01),
            discount_rate: c(0.03),
        };
        let mapping = [GreenCvaHedgeMappingV16 {
            counterparty_index: 0,
            reference_risk_weight: cp.risk_weight,
            eligible: true,
        }; 2];
        let green = try_evaluate_green_frtb_cva_hedge_relief_and_kva(&s, &mapping).unwrap();
        let ba = try_compute_ba_cva_capital(&BaCvaPortfolioSpec {
            counterparties: vec![cp],
            index_hedges: vec![],
            hurdle_rate: c(0.1),
            risk_free_rate: c(0.03),
        })
        .unwrap();
        for x in [ba.report.k_hedged, green.report.ba_cva_k_hedged] {
            assert!((x.val - target).abs() < 1e-15, "{x:?}");
            assert!((x.d[0] - target).abs() < 1e-15, "{x:?}");
        }
    }
}

#[test]
fn mar50_discount_factors_are_applied_before_overflowing_products_round() {
    use ql_xva::*;
    let c = Dual::<1>::from_value;
    let n = Dual::variable(f64::MAX, 0);
    let m = c(11.);
    let rw = c(0.1);
    let mut spec = BaCvaPortfolioSpec {
        counterparties: vec![BaCvaCounterpartySpec {
            risk_weight: rw,
            effective_maturity: m,
            ead: n,
            single_name_hedges: vec![],
        }],
        index_hedges: vec![],
        hurdle_rate: c(0.25),
        risk_free_rate: c(0.),
    };
    let annuity = -(-0.55_f64).exp_m1() / 0.05;
    let hedge = 0.1 * annuity;
    let reduced = hedge / 1.4;
    let check = |spec: &BaCvaPortfolioSpec<Dual<1>>, hedged: f64| {
        let r = try_compute_ba_cva_capital(spec).unwrap().report;
        let capital = 0.65 * (0.25 * reduced + 0.75 * hedged);
        for (total, unit) in [
            (r.k_reduced, reduced),
            (r.k_hedged, hedged),
            (r.capital_charge, capital),
            (r.kva_charge, capital * 0.25 * annuity),
        ] {
            assert!((total.val / f64::MAX - unit).abs() < 1e-14);
            assert!((total.d[0] - unit).abs() < 1e-14);
        }
    };
    check(&spec, reduced);
    spec.counterparties[0]
        .single_name_hedges
        .push(BaCvaSingleNameHedge {
            notional: n,
            maturity: m,
            hedge_correlation: 1.,
        });
    check(&spec, hedge - reduced);
    spec.counterparties[0].single_name_hedges.clear();
    spec.index_hedges.push(BaCvaIndexHedge {
        risk_weight: rw,
        maturity: m,
        notional: n,
    });
    check(
        &spec,
        (0.5 * reduced - hedge).hypot(0.75_f64.sqrt() * reduced),
    );
    spec.counterparties[0].effective_maturity = c(30.);
    assert!(matches!(
        try_compute_ba_cva_capital(&spec),
        Err(SaCcrEadError::NonFiniteInput(_))
    ));
}

#[test]
fn cre52_remaining_maturity_of_end_paid_forward_uses_settlement() {
    use ql_xva::*;
    let mut trade = v15_trade(
        "fx",
        SaCcrCapitalAssetClass::ForeignExchange,
        "EUR/USD",
        "EUR/USD",
        1_000_000.,
        1.,
        0.,
    );
    trade.start_years = 0.5;
    let basel = evaluate_v15(vec![trade.clone()], "cp", 0.02, 1.);
    assert_eq!(basel.total_ead, 56_000.);
    let nfra = evaluate_v15_with_profile(
        RegulatoryProfile::NfraOrder4_2023,
        vec![trade],
        "cp",
        0.3,
        0.02,
        1.,
    );
    assert!((nfra.total_ead - 56_000. * 0.5_f64.sqrt()).abs() < 1e-10);
}

#[test]
fn cre52_reverse_cap_uses_signed_nica_and_retains_only_the_binding_tape() {
    use ql_ad::{TapeScope, TapeVar};
    use ql_xva::{SaCcrAssetClass, SaCcrNettingSet, SaCcrTrade, try_compute_sa_ccr_ead};
    for independent_cash in [-3_000., 3_000.] {
        let run = |margined: bool| {
            let _guard = TapeScope::guard_with_hessian();
            let c = TapeVar::<f64>::from_f64;
            let nica = TapeScope::with_active(|t| t.input(independent_cash));
            let ns = SaCcrNettingSet {
                trades: vec![SaCcrTrade {
                    mtm: c(-5_000.),
                    notional: c(1_000_000.),
                    maturity: 1.,
                    asset_class: SaCcrAssetClass::Fx {
                        pair: "EUR/USD".into(),
                    },
                    is_long_primary: true,
                    option_spec: None,
                }],
                collateral: if margined { c(-2_000.) } else { nica },
                is_margined: margined,
                threshold: c(100_000.),
                mta: c(0.),
                nica,
                mpor_years: 0.04,
            };
            let before = TapeScope::with_active(|t| t.len());
            let ead = try_compute_sa_ccr_ead(&ns).unwrap().ead;
            let len = TapeScope::with_active(|t| t.len()) - before;
            (ead.val(), TapeScope::gradient_from(ead).gradient(nica), len)
        };
        let capped = run(true);
        assert_eq!(capped, run(false));
        let exp = ((-5_000. - independent_cash) / 76_000.).exp();
        assert!((capped.0 - 56_000. * (0.05 + 0.95 * exp)).abs() < 1e-10);
        assert!((capped.1 + 0.7 * exp).abs() < 1e-14);
    }
}

#[test]
fn cre52_nets_opposing_mark_and_addon_risks_independently_of_cash() {
    use ql_ad::{Dual2, TapeScope};
    use ql_xva::{SaCcrAssetClass, SaCcrNettingSet, SaCcrTrade, try_compute_sa_ccr_ead};

    fn ead<T: Real>(x: T, mark: bool, margined: bool, pairs: [&str; 3]) -> T {
        let trades = pairs
            .into_iter()
            .zip([1e16, 1., -1e16])
            .map(|(pair, weight)| {
                let shift = (x + x * x) * weight;
                SaCcrTrade {
                    mtm: if mark {
                        shift + 100.
                    } else {
                        T::from_f64(100.)
                    },
                    notional: if mark {
                        T::from_f64(1000.)
                    } else {
                        shift + 1000.
                    },
                    maturity: 1.,
                    asset_class: SaCcrAssetClass::Fx { pair: pair.into() },
                    is_long_primary: true,
                    option_spec: None,
                }
            })
            .collect();
        try_compute_sa_ccr_ead(&SaCcrNettingSet {
            trades,
            collateral: T::zero(),
            is_margined: margined,
            threshold: T::one(),
            mta: T::zero(),
            nica: T::zero(),
            mpor_years: 0.04,
        })
        .unwrap()
        .ead
    }

    // One surviving x + x² moves RC or FX notional. The maturity factor
    // is 1 without margin and 1.5 sqrt(10/250) with margin.
    for (margined, mf) in [(false, 1.), (true, 0.3)] {
        for (mark, pairs) in [
            (true, ["EUR/USD"; 3]),
            (false, ["EUR/USD"; 3]),
            (false, ["EUR/USD", "GBP/USD", "JPY/USD"]),
        ] {
            let slope = if mark { 1.4 } else { 1.4 * 0.04 * mf };
            let y = ead(Dual2::<1>::variable(0., 0), mark, margined, pairs);
            assert_eq!(y.val, ead(0., mark, margined, pairs));
            let scope = TapeScope::guard_with_hessian();
            let x = TapeScope::with_active(|t| t.input(0.));
            let z = ead(x, mark, margined, pairs);
            let (_, g, h) = scope.stop().unwrap().value_grad_and_hessian(&z, &[x]);
            for (grad, hess) in [(y.d1[0], y.d2[0][0]), (g[0], h[0][0])] {
                assert!((grad - slope).abs() < 1e-14, "{grad} vs {slope}");
                assert!((hess - 2. * slope).abs() < 1e-14);
            }
        }
    }
}

#[test]
fn cre52_charges_preserve_risk_across_hedging_sets_and_legal_sets() {
    use ql_ad::{Dual2, TapeScope};
    use ql_xva::*;

    fn values<T: Real>(x: T, separate: bool, mark: bool) -> [T; 5] {
        let c = T::from_f64;
        let trades = ["EUR", "GBP", "JPY"]
            .into_iter()
            .zip([1e16, 1., -1e16])
            .map(|(pair, w)| {
                let shift = (x + x * x) * w;
                let n = if mark { c(1_000.) } else { shift + 1000. };
                let v = if mark { shift + 100. } else { c(100.) };
                v15_trade(
                    pair,
                    SaCcrAssetClassV15::ForeignExchange,
                    pair,
                    pair,
                    n,
                    1.,
                    v,
                )
            });
        let r = if separate {
            let netting_sets = trades
                .map(|mut t| {
                    t.netting_set_id = t.trade_id.clone();
                    SaCcrNettingSetSpecV15 {
                        netting_set_id: t.netting_set_id.clone(),
                        counterparty_id: "cp".into(),
                        cva_bucket_risk_weight: 0.1,
                        counterparty_rw_ccr: 0.2,
                        effective_maturity_years: 1.,
                        margin: None,
                        trades: vec![t],
                    }
                })
                .collect();
            evaluate_v15_sets(RegulatoryProfileV15::BaselIII2023, netting_sets)
        } else {
            evaluate_v15(trades.collect(), "cp", 0.1, 1.)
        };
        [
            r.total_rc,
            r.total_pfe,
            r.total_ead,
            r.ccr_rwa,
            r.ba_cva_capital,
        ]
    }
    // Same counterparty, flat one-year maturities, all marks positive.
    let discount = -(-0.05_f64).exp_m1() / 0.05;
    for (separate, mark) in [(false, false), (true, false), (true, true)] {
        let (rc, pfe) = if mark { (1., 0.) } else { (0., 0.04) };
        let ead = 1.4 * (rc + pfe);
        let slopes = [rc, pfe, ead, 0.2 * ead, 0.65 * 0.1 * (rc + pfe) * discount];
        let y = values(Dual2::<1>::variable(0., 0), separate, mark);
        assert_eq!(y.map(|v| v.val), values(0., separate, mark));
        let scope = TapeScope::guard_with_hessian();
        let x = TapeScope::with_active(|t| t.input(0.));
        let z = values(x, separate, mark);
        let tape = scope.stop().unwrap();
        for (i, slope) in slopes.into_iter().enumerate() {
            let (_, g, h) = tape.value_grad_and_hessian(&z[i], &[x]);
            for (grad, hess) in [(y[i].d1[0], y[i].d2[0][0]), (g[0], h[0][0])] {
                assert!((grad - slope).abs() < 1e-14, "{grad} vs {slope}");
                assert!((hess - 2. * slope).abs() < 1e-14);
            }
        }
    }
}

#[test]
fn cre52_and_mar50_keep_small_net_sensitivities_in_one_factor_norms() {
    use ql_ad::{Dual2, TapeScope};
    use ql_xva::{ba_cva_reduced_v16, sa_ccr_capital::one_factor_norm_v15};

    fn norms<T: Real>(x: T) -> [T; 3] {
        let terms = [1e16, 1., -1e16].map(|w| x * w + 1_000.);
        let pairs = terms.map(|x| (x, 0.5));
        [
            ba_cva_reduced_v16(terms.into_iter()),
            one_factor_norm_v15(pairs.into_iter(), true, &mut false),
            one_factor_norm_v15(pairs.into_iter(), false, &mut false),
        ]
    }
    // K² = (sum x_i)²/4 + 3 sum x_i²/4. The common slope is one
    // while the sum of squared slopes is approximately 2e32.
    let norm = 1_000. * 4.5_f64.sqrt();
    let slope = 1_500. / norm;
    let second = (0.25 + 0.75 * (2e32 + 1.) - slope * slope) / norm;
    let y = norms(Dual2::<1>::variable(0., 0));
    let scope = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|t| t.input(0.));
    let z = norms(x);
    let tape = scope.stop().unwrap();
    for (a, b) in y.into_iter().zip(z) {
        let (_, g, h) = tape.value_grad_and_hessian(&b, &[x]);
        assert!((a.val - norm).abs() < 1e-12);
        for (grad, hess) in [(a.d1[0], a.d2[0][0]), (g[0], h[0][0])] {
            assert!((grad - slope).abs() < 1e-14, "{grad} vs {slope}");
            assert!((hess / second - 1.).abs() < 1e-14);
        }
    }
}

#[test]
fn mar50_hedges_net_small_risk_between_opposing_large_positions() {
    use ql_ad::{Dual2, TapeScope};
    use ql_xva::{
        BaCvaCounterpartySpec, BaCvaIndexHedge, BaCvaPortfolioSpec, BaCvaSingleNameHedge,
        try_compute_ba_cva_capital,
    };
    fn hedged<T: Real>(x: T, name_correlation: Option<f64>) -> T {
        let c = T::from_f64;
        let amounts = [1e16, 1., -1e16].map(|w| (x + x * x) * w + 100.);
        let mut name = BaCvaCounterpartySpec {
            risk_weight: c(0.1),
            effective_maturity: c(1.),
            ead: c(14_000.),
            single_name_hedges: vec![],
        };
        let mut index_hedges = vec![];
        for notional in amounts {
            if let Some(hedge_correlation) = name_correlation {
                name.single_name_hedges.push(BaCvaSingleNameHedge {
                    notional,
                    maturity: c(1.),
                    hedge_correlation,
                });
            } else {
                index_hedges.push(BaCvaIndexHedge {
                    notional,
                    risk_weight: c(0.1),
                    maturity: c(1.),
                });
            }
        }
        try_compute_ba_cva_capital(&BaCvaPortfolioSpec {
            counterparties: vec![name],
            index_hedges,
            hurdle_rate: c(0.1),
            risk_free_rate: c(0.02),
        })
        .unwrap()
        .report
        .k_hedged
    }

    // The index offsets half the 10,000 notional. A perfect single-name
    // hedge reduces the whole amount by the three 100-unit positions.
    let scale = 0.1 * -(-0.05_f64).exp_m1() / 0.05;
    for (name_correlation, net, residual) in [
        (Some(1.), 9700_f64, 0.),
        (Some(0.5), 9850., 0.75 * 3. * 100_f64.powi(2)),
        (None, 4700., 0.75 * 10_000_f64.powi(2)),
    ] {
        let norm = (net * net + residual).sqrt();
        let rho = name_correlation.unwrap_or(1.);
        let basis = 1. - rho * rho;
        let first = (basis * 100. - rho * net) / norm;
        let slope = scale * first;
        let second = 2. * slope + scale * (rho * rho + basis * (2e32 + 1.) - first * first) / norm;
        let y = hedged(Dual2::<1>::variable(0., 0), name_correlation);
        let scope = TapeScope::guard_with_hessian();
        let x = TapeScope::with_active(|t| t.input(0.));
        let z = hedged(x, name_correlation);
        let (_, g, h) = scope.stop().unwrap().value_grad_and_hessian(&z, &[x]);
        assert!((y.val - scale * norm).abs() < 1e-12);
        for (grad, hess) in [(y.d1[0], y.d2[0][0]), (g[0], h[0][0])] {
            assert!((grad - slope).abs() < 1e-14, "{grad} vs {slope}");
            assert!((hess - second).abs() < 1e-14 * second.abs().max(1.));
        }
    }
}

#[test]
fn saccr_signed_prefixes_and_durations_preserve_representable_exposures() {
    use ql_xva::*;
    let sd = -(-0.5_f64).exp_m1() / 0.05;
    let n = 1e308;
    for (class, expected) in [
        (
            SaCcrAssetClass::InterestRate {
                ccy: "USD".into(),
                start_time: 0.,
                end_time: 10.,
            },
            0.005 * sd,
        ),
        (
            SaCcrAssetClass::Fx {
                pair: "EUR/USD".into(),
            },
            0.04,
        ),
        (
            SaCcrAssetClass::Credit {
                entity: "A".into(),
                is_index: false,
                supervisory_factor: 0.01,
            },
            0.01 * sd,
        ),
        (
            SaCcrAssetClass::Equity {
                entity: "A".into(),
                is_index: false,
            },
            0.32,
        ),
        (
            SaCcrAssetClass::Commodity {
                hedging_set: "Energy".into(),
                sub_class: "Oil".into(),
                supervisory_factor: 0.18,
            },
            0.18,
        ),
    ] {
        for (outer, middle) in [(n, n), (1e26, 1.)] {
            let ns = SaCcrNettingSet {
                trades: [outer, middle, -outer]
                    .map(|signed: f64| SaCcrTrade {
                        mtm: Dual::from_f64(signed),
                        notional: Dual::<1>::variable(signed.abs(), 0),
                        maturity: 10.,
                        asset_class: class.clone(),
                        is_long_primary: signed > 0.,
                        option_spec: None,
                    })
                    .to_vec(),
                collateral: Dual::from_f64(middle),
                is_margined: false,
                threshold: Dual::zero(),
                mta: Dual::zero(),
                nica: Dual::zero(),
                mpor_years: 0.,
            };
            let report = try_compute_sa_ccr_ead(&ns).unwrap();
            assert_eq!(report.rc.val, 0.);
            assert!((report.add_on_aggregate.val / middle - expected).abs() < 1e-14);
            assert!((report.ead.d[0] - 1.4 * expected).abs() < 1e-14);
        }
    }
    let option = evaluate_gregory_sa_ccr_regulatory_ead(&GregorySaCcrRegulatoryEadSpec {
        trade_notional_d: n,
        current_mtm_value_v: 0.,
        posted_collateral_c: 0.,
        swap_start_years_s: 0.,
        swap_end_years_e: 10.,
        forward_rate_p: 0.04,
        option_strike_k: 0.03,
        supervisory_option_vol: 0.5,
        supervisory_factor_sf: 0.005,
    });
    assert!((option.aggregate_addon / n - 0.005 * sd).abs() < 1e-14);
}

#[test]
fn checked_sa_ccr_rejects_nonfinite_net_mark_before_rc_floor() {
    use ql_xva::*;
    let trade = SaCcrTrade {
        mtm: -f64::MAX,
        notional: 0.,
        maturity: 1.,
        asset_class: SaCcrAssetClass::Fx {
            pair: "EUR/USD".into(),
        },
        is_long_primary: true,
        option_spec: None,
    };
    let ns = SaCcrNettingSet {
        trades: vec![trade; 2],
        collateral: 0.,
        is_margined: false,
        threshold: 0.,
        mta: 0.,
        nica: 0.,
        mpor_years: 0.04,
    };
    assert!(matches!(
        try_compute_sa_ccr_ead(&ns),
        Err(SaCcrEadError::NonFiniteInput(_))
    ));
    assert!(try_compute_sa_ccr_ead_v16(&ns).is_err());
}

#[test]
fn saccr_negative_mtm_and_multiplier_derivatives_are_invariant_to_cash_units() {
    use ql_ad::Dual2;
    use ql_xva::{
        SaCcrAssetClass, SaCcrAssetClassV15, SaCcrNettingSet, SaCcrTrade, try_compute_sa_ccr_ead,
    };
    let c = Dual2::<1>::from_value;
    let em = (-1.0_f64 / 1.9).exp();
    for scale in [1.0, 1e-200, 1e308] {
        // Two separate commodity sets each contribute half a unit of add-on.
        let mtm = Dual2::<1>::variable(-1., 0) * (scale * 0.5);
        let notional = c(1.25 * scale);
        let mut ns = SaCcrNettingSet {
            trades: Vec::new(),
            collateral: c(0.),
            is_margined: false,
            threshold: c(0.),
            mta: c(0.),
            nica: c(0.),
            mpor_years: 0.,
        };
        let mut trades = Vec::new();
        for id in ["north", "south"] {
            ns.trades.push(SaCcrTrade {
                mtm,
                notional,
                maturity: 1.,
                is_long_primary: true,
                option_spec: None,
                asset_class: SaCcrAssetClass::Commodity {
                    hedging_set: id.into(),
                    sub_class: "power".into(),
                    supervisory_factor: 0.4,
                },
            });
            let mut trade = v15_trade(
                id,
                SaCcrAssetClassV15::Commodity,
                id,
                "power",
                notional,
                1.,
                mtm,
            );
            trade.credit_or_equity_rating_bucket = 1;
            trades.push(trade);
        }
        let direct = try_compute_sa_ccr_ead(&ns).unwrap();
        let report = evaluate_v15(trades, "cp", 0., 1.);
        for multiplier in [direct.multiplier, report.netting_sets[0].multiplier] {
            assert!(
                (multiplier.val - (0.05 + 0.95 * em)).abs() < 1e-14,
                "{scale} {multiplier:?}"
            );
            assert!((multiplier.d1[0] - 0.5 * em).abs() < 1e-14);
            assert!((multiplier.d2[0][0] - 0.5 * em / 1.9).abs() < 1e-14);
        }
        for ead in [direct.ead, report.total_ead] {
            assert!((ead.val / scale - 1.4 * (0.05 + 0.95 * em)).abs() < 1e-14);
            assert!((ead.d1[0] / scale - 0.7 * em).abs() < 1e-14);
        }
    }
}

#[test]
fn w15_sa_ccr_v15_checked_rc_multiplier_and_caps() {
    use ql_ad::Dual2;
    use ql_xva::{
        FrtbJumpToDefaultPositionV15, RegulatoryProfileV15, SaCcrAssetClassV15,
        SaCcrCapitalCapsV15, SaCcrCapitalV15Spec, SaCcrNettingSetSpecV15, SaCcrOptionKindV15,
        SaCcrTradeV15, try_evaluate_sa_ccr_capital_v15,
    };
    type D = Dual2<2>;
    let trade = SaCcrTradeV15 {
        trade_id: "t1".into(),
        netting_set_id: "ns".into(),
        asset_class: SaCcrAssetClassV15::InterestRate,
        hedging_set: "USD".into(),
        risk_factor_id: "r1".into(),
        credit_or_equity_rating_bucket: 1,
        adjusted_notional_reporting: D::variable(1_000.0, 1),
        supervisory_delta_sign: 1.0,
        option_kind: SaCcrOptionKindV15::Linear,
        option_underlying_price: D::from_value(1.0),
        option_strike: 1.0,
        option_volatility_override: None,
        start_years: 0.0,
        end_years: 1.0,
        mtm_reporting: D::variable(10.0, 0),
    };
    let report = try_evaluate_sa_ccr_capital_v15(&SaCcrCapitalV15Spec {
        profile: RegulatoryProfileV15::BaselIII2023,
        capital_ratio_requirement: 0.08,
        kva_hurdle_rate: 0.1,
        kva_horizon_years: 1.0,
        kva_discount_factor: D::from_value(0.98),
        netting_sets: vec![SaCcrNettingSetSpecV15 {
            netting_set_id: "ns".into(),
            counterparty_id: "cp".into(),
            cva_bucket_risk_weight: 0.02,
            counterparty_rw_ccr: 0.2,
            effective_maturity_years: 1.0,
            margin: None,
            trades: vec![trade],
        }],
        frtb_positions: vec![FrtbJumpToDefaultPositionV15 {
            position_id: "p".into(),
            obligor_id: "o".into(),
            bucket_risk_weight: 0.03,
            lgd: 0.6,
            notional_or_face: D::from_value(100.0),
            market_value: D::from_value(0.0),
            is_long_credit_exposure: true,
            rrao_notional: D::from_value(10.0),
            rrao_exotic_weight: 0.01,
        }],
        caps: SaCcrCapitalCapsV15 {
            max_total_ead: Some(0.0),
            max_total_rwa: None,
            max_leverage_exposure: None,
        },
    })
    .unwrap();
    assert!((report.netting_sets[0].replacement_cost.val() - 10.0).abs() < 1e-12);
    assert!((report.netting_sets[0].addon_aggregate.val() - 5.0).abs() < 1e-12);
    assert!((report.netting_sets[0].multiplier.val() - 1.0).abs() < 1e-12);
    assert!((report.netting_sets[0].ead.val() - 21.0).abs() < 1e-12);
    assert!((report.netting_sets[0].ccr_rwa.val() - 4.2).abs() < 1e-12);
    let df_cva = RegulatoryProfileV15::cva_maturity_discount_factor(1.0);
    let s_c = 15.0 * 0.02 * df_cva;
    let expected_ba_cva = 0.65 * s_c;
    assert!((report.ba_cva_capital.val() - expected_ba_cva).abs() < 1e-12);
    let expected_market_rwa = (100.0 * 0.6 * 0.03 + 10.0 * 0.01) * 12.5;
    let expected_total_rwa = 4.2 + expected_ba_cva * 12.5 + expected_market_rwa;
    let expected_required_capital = expected_total_rwa * 0.08;
    assert!((report.required_capital.val() - expected_required_capital).abs() < 1e-12);
    assert!((report.kva_charge.val() - 0.98 * 0.1 * expected_required_capital).abs() < 1e-12);
    assert!(!report.cap_status.ead_ok && !report.cap_status.is_feasible());
    assert!(report.total_ead.all_lanes_finite());
    assert!(report.total_ead.d2.iter().flatten().all(|x| x.is_finite()));
}

#[test]
fn w15_sa_ccr_v15_risk_factor_netting_ba_cva_and_dual2() {
    use ql_ad::Dual2;
    use ql_xva::{RegulatoryProfileV15, SaCcrAssetClassV15};

    type D = Dual2<1>;
    let same_entity = evaluate_v15(
        vec![
            v15_trade(
                "same-long",
                SaCcrAssetClassV15::EquitySingleName,
                "equity",
                "same-equity",
                D::variable(100.0, 0),
                1.0,
                D::zero(),
            ),
            v15_trade(
                "same-short",
                SaCcrAssetClassV15::EquitySingleName,
                "equity",
                "same-equity",
                D::from_value(100.0),
                -1.0,
                D::zero(),
            ),
        ],
        "cp",
        0.0,
        1.0,
    );
    assert_eq!(same_entity.netting_sets[0].addon_aggregate.val(), 0.0);
    assert!(same_entity.netting_sets[0].non_differentiable);

    let distinct_entities = evaluate_v15(
        vec![
            v15_trade(
                "distinct-long",
                SaCcrAssetClassV15::EquitySingleName,
                "equity",
                "equity-a",
                100.0,
                1.0,
                0.0,
            ),
            v15_trade(
                "distinct-short",
                SaCcrAssetClassV15::EquitySingleName,
                "equity",
                "equity-b",
                100.0,
                -1.0,
                0.0,
            ),
        ],
        "cp",
        0.0,
        1.0,
    );
    let expected_distinct_addon = 100.0 * 0.32 * 1.5_f64.sqrt();
    assert!(
        (distinct_entities.netting_sets[0].addon_aggregate.val() - expected_distinct_addon).abs()
            < 1e-12
    );

    let fx_net = evaluate_v15(
        vec![
            v15_trade(
                "fx-long",
                SaCcrAssetClassV15::ForeignExchange,
                "USD/EUR",
                "fx-a",
                100.0,
                1.0,
                0.0,
            ),
            v15_trade(
                "fx-short",
                SaCcrAssetClassV15::ForeignExchange,
                "USD/EUR",
                "fx-b",
                100.0,
                -1.0,
                0.0,
            ),
        ],
        "cp",
        0.0,
        1.0,
    );
    assert_eq!(fx_net.netting_sets[0].addon_aggregate.val(), 0.0);

    let mut cva_set_one = v15_trade(
        "cva-one",
        SaCcrAssetClassV15::InterestRate,
        "USD",
        "cva-one",
        0.0,
        1.0,
        10.0,
    );
    cva_set_one.netting_set_id = "ns1".into();
    let mut cva_set_two = v15_trade(
        "cva-two",
        SaCcrAssetClassV15::InterestRate,
        "USD",
        "cva-two",
        0.0,
        1.0,
        10.0,
    );
    cva_set_two.netting_set_id = "ns2".into();
    let cva_report = ql_xva::try_evaluate_sa_ccr_capital_v15(&ql_xva::SaCcrCapitalV15Spec {
        profile: RegulatoryProfileV15::BaselIII2023,
        capital_ratio_requirement: 0.08,
        kva_hurdle_rate: 0.1,
        kva_horizon_years: 1.0,
        kva_discount_factor: 1.0,
        netting_sets: vec![
            ql_xva::SaCcrNettingSetSpecV15 {
                netting_set_id: "ns1".into(),
                counterparty_id: "cp1".into(),
                cva_bucket_risk_weight: 0.02,
                counterparty_rw_ccr: 0.2,
                effective_maturity_years: 1.0,
                margin: None,
                trades: vec![cva_set_one],
            },
            ql_xva::SaCcrNettingSetSpecV15 {
                netting_set_id: "ns2".into(),
                counterparty_id: "cp2".into(),
                cva_bucket_risk_weight: 0.02,
                counterparty_rw_ccr: 0.2,
                effective_maturity_years: 2.0,
                margin: None,
                trades: vec![cva_set_two],
            },
        ],
        frtb_positions: Vec::new(),
        caps: ql_xva::SaCcrCapitalCapsV15 {
            max_total_ead: None,
            max_total_rwa: None,
            max_leverage_exposure: None,
        },
    })
    .unwrap();
    let s1 = 10.0 * 0.02 * RegulatoryProfileV15::cva_maturity_discount_factor(1.0);
    let s2 = 10.0 * 0.02 * 2.0 * RegulatoryProfileV15::cva_maturity_discount_factor(2.0);
    let expected_ba = 0.65 * (0.25 * (s1 + s2).powi(2) + 0.75 * (s1 * s1 + s2 * s2)).sqrt();
    assert!((cva_report.ba_cva_capital - expected_ba).abs() < 1e-12);

    let scalar_ead = |x: f64, y: f64| {
        evaluate_v15(
            vec![
                v15_trade(
                    "fd-a",
                    SaCcrAssetClassV15::EquitySingleName,
                    "equity",
                    "fd-a",
                    x,
                    1.0,
                    -100.0,
                ),
                v15_trade(
                    "fd-b",
                    SaCcrAssetClassV15::EquitySingleName,
                    "equity",
                    "fd-b",
                    y,
                    1.0,
                    0.0,
                ),
            ],
            "cp",
            0.0,
            1.0,
        )
        .total_ead
        .val()
    };
    let dual2_report = evaluate_v15(
        vec![
            v15_trade(
                "fd-a",
                SaCcrAssetClassV15::EquitySingleName,
                "equity",
                "fd-a",
                D::variable(100.0, 0),
                1.0,
                D::from_value(-100.0),
            ),
            v15_trade(
                "fd-b",
                SaCcrAssetClassV15::EquitySingleName,
                "equity",
                "fd-b",
                D::from_value(80.0),
                1.0,
                D::zero(),
            ),
        ],
        "cp",
        0.0,
        1.0,
    );
    let h = 1e-3;
    let d1_fd = (scalar_ead(100.0 + h, 80.0) - scalar_ead(100.0 - h, 80.0)) / (2.0 * h);
    let d2_fd = (scalar_ead(100.0 + h, 80.0) - 2.0 * scalar_ead(100.0, 80.0)
        + scalar_ead(100.0 - h, 80.0))
        / (h * h);
    assert!((dual2_report.total_ead.d1[0] - d1_fd).abs() < 1e-7);
    assert!((dual2_report.total_ead.d2[0][0] - d2_fd).abs() < 1e-6);
}

#[test]
fn w15_sa_ccr_v15_profile_schedules_scale_capital_and_sensitivities() {
    use ql_ad::{Dual, Dual2};
    use ql_xva::{RegulatoryProfileV15, SaCcrAssetClassV15, SaCcrCapitalV15Report};

    let df = RegulatoryProfileV15::cva_maturity_discount_factor(1.0);
    let cases = [
        ("ig-corp-020", 0.65, 0.020, 0.75, 0.025),
        ("ig-corp-030", 0.65, 0.030, 0.75, 0.035),
        ("grade-a-bank", 0.30, 0.005, 0.40, 0.007),
    ];
    fn eval_pair<T: Real>(
        trade_id: &str,
        notional: T,
        mtm: T,
        basel_ccr: f64,
        basel_cva: f64,
    ) -> (SaCcrCapitalV15Report<T>, SaCcrCapitalV15Report<T>) {
        let run = |profile| {
            evaluate_v15_with_profile(
                profile,
                vec![v15_trade(
                    trade_id,
                    SaCcrAssetClassV15::InterestRate,
                    "USD",
                    "profile-schedule",
                    notional,
                    1.0,
                    mtm,
                )],
                "cp",
                basel_ccr,
                basel_cva,
                1.0,
            )
        };
        (
            run(RegulatoryProfileV15::BaselIII2023),
            run(RegulatoryProfileV15::NfraOrder4_2023),
        )
    }
    fn assert_nfra_gt_basel<T: Real>(
        basel: &SaCcrCapitalV15Report<T>,
        nfra: &SaCcrCapitalV15Report<T>,
    ) {
        assert!(nfra.ccr_rwa.val() > basel.ccr_rwa.val());
        assert!(nfra.ba_cva_capital.val() > basel.ba_cva_capital.val());
        assert!(nfra.cva_rwa.val() > basel.cva_rwa.val());
        assert!(nfra.total_rwa.val() > basel.total_rwa.val());
        assert!(nfra.required_capital.val() > basel.required_capital.val());
        assert!(nfra.kva_charge.val() > basel.kva_charge.val());
    }

    for (trade_id, basel_ccr, basel_cva, nfra_ccr, nfra_cva) in cases {
        let (basel, nfra) = eval_pair(trade_id, 1_000.0, 10.0, basel_ccr, basel_cva);
        let ead = basel.total_ead;
        let expected_ba = |rw: f64| {
            let s = (ead / 1.4) * rw * df;
            0.65 * (0.25 * s * s + 0.75 * s * s).sqrt()
        };
        assert!((basel.netting_sets[0].ccr_rwa - ead * basel_ccr).abs() < 1e-12);
        assert!((nfra.netting_sets[0].ccr_rwa - ead * nfra_ccr).abs() < 1e-12);
        assert!((basel.ba_cva_capital - expected_ba(basel_cva)).abs() < 1e-12);
        assert!((nfra.ba_cva_capital - expected_ba(nfra_cva)).abs() < 1e-12);
        assert_nfra_gt_basel(&basel, &nfra);

        type D = Dual<2>;
        let (basel_dual, nfra_dual) = eval_pair(
            trade_id,
            D::variable(1_000.0, 0),
            D::variable(10.0, 1),
            basel_ccr,
            basel_cva,
        );
        assert_eq!(basel_dual.total_ead.val, nfra_dual.total_ead.val);
        assert_eq!(basel_dual.total_ead.d, nfra_dual.total_ead.d);
        for i in 0..2 {
            assert!(
                (nfra_dual.ccr_rwa.d[i] - basel_dual.ccr_rwa.d[i] * (nfra_ccr / basel_ccr)).abs()
                    < 1e-12
            );
            assert!(
                (nfra_dual.ba_cva_capital.d[i]
                    - basel_dual.ba_cva_capital.d[i] * (nfra_cva / basel_cva))
                    .abs()
                    < 1e-12
            );
        }
        assert_nfra_gt_basel(&basel_dual, &nfra_dual);

        type D2 = Dual2<2>;
        let (basel_dual2, nfra_dual2) = eval_pair(
            trade_id,
            D2::variable(1_000.0, 0),
            D2::variable(10.0, 1),
            basel_ccr,
            basel_cva,
        );
        assert_eq!(basel_dual2.total_ead.val(), nfra_dual2.total_ead.val());
        assert_eq!(basel_dual2.total_ead.d1, nfra_dual2.total_ead.d1);
        assert_eq!(basel_dual2.total_ead.d2, nfra_dual2.total_ead.d2);
        for i in 0..2 {
            assert!(
                (nfra_dual2.ccr_rwa.d1[i] - basel_dual2.ccr_rwa.d1[i] * (nfra_ccr / basel_ccr))
                    .abs()
                    < 1e-12
            );
            assert!(
                (nfra_dual2.ba_cva_capital.d1[i]
                    - basel_dual2.ba_cva_capital.d1[i] * (nfra_cva / basel_cva))
                    .abs()
                    < 1e-12
            );
            for j in 0..2 {
                assert!(
                    (nfra_dual2.ccr_rwa.d2[i][j]
                        - basel_dual2.ccr_rwa.d2[i][j] * (nfra_ccr / basel_ccr))
                        .abs()
                        < 1e-12
                );
                assert!(
                    (nfra_dual2.ba_cva_capital.d2[i][j]
                        - basel_dual2.ba_cva_capital.d2[i][j] * (nfra_cva / basel_cva))
                        .abs()
                        < 1e-12
                );
            }
        }
        assert_nfra_gt_basel(&basel_dual2, &nfra_dual2);
    }
}

#[test]
fn w15_sa_ccr_v15_profile_schedules_preserve_zero_weights() {
    use ql_ad::Dual2;
    use ql_xva::{RegulatoryProfileV15, SaCcrAssetClassV15};

    let make_trade = |trade_id: &str| {
        v15_trade(
            trade_id,
            SaCcrAssetClassV15::InterestRate,
            "USD",
            "zero-weight",
            1_000.0,
            1.0,
            10.0,
        )
    };
    let basel = evaluate_v15_with_profile(
        RegulatoryProfileV15::BaselIII2023,
        vec![make_trade("zero-f64")],
        "cp",
        0.0,
        0.0,
        1.0,
    );
    let nfra = evaluate_v15_with_profile(
        RegulatoryProfileV15::NfraOrder4_2023,
        vec![make_trade("zero-f64")],
        "cp",
        0.0,
        0.0,
        1.0,
    );
    for report in [&basel, &nfra] {
        assert_eq!(report.netting_sets[0].ccr_rwa, 0.0);
        assert_eq!(report.ba_cva_capital, 0.0);
        assert_eq!(report.cva_rwa, 0.0);
    }

    type D = Dual2<2>;
    let make_dual_trade = |trade_id: &str| {
        v15_trade(
            trade_id,
            SaCcrAssetClassV15::InterestRate,
            "USD",
            "zero-weight",
            D::variable(1_000.0, 0),
            1.0,
            D::variable(10.0, 1),
        )
    };
    let basel_dual = evaluate_v15_with_profile(
        RegulatoryProfileV15::BaselIII2023,
        vec![make_dual_trade("zero-dual")],
        "cp",
        0.0,
        0.0,
        1.0,
    );
    let nfra_dual = evaluate_v15_with_profile(
        RegulatoryProfileV15::NfraOrder4_2023,
        vec![make_dual_trade("zero-dual")],
        "cp",
        0.0,
        0.0,
        1.0,
    );
    for report in [&basel_dual, &nfra_dual] {
        assert_eq!(report.netting_sets[0].ccr_rwa.val(), 0.0);
        assert!(report.netting_sets[0].ccr_rwa.d1.iter().all(|&x| x == 0.0));
        assert!(
            report.netting_sets[0]
                .ccr_rwa
                .d2
                .iter()
                .flatten()
                .all(|&x| x == 0.0)
        );
        assert_eq!(report.ba_cva_capital.val(), 0.0);
        assert!(report.ba_cva_capital.d1.iter().all(|&x| x == 0.0));
        assert!(report.ba_cva_capital.d2.iter().flatten().all(|&x| x == 0.0));
        assert_eq!(report.cva_rwa.val(), 0.0);
    }
}

#[test]
fn w8_checked_sensitivity_im_nets_ids_and_preserves_first_second_derivatives() {
    use ql_ad::{Dual, Dual2, Real};
    use ql_xva::{CheckedSensitivityImModel, SensitivityImFactor, SensitivityImStatus};
    let factor = |id: &str, weight, threshold| SensitivityImFactor {
        id: id.into(),
        risk_weight: weight,
        concentration_threshold: threshold,
    };
    let concentrated =
        CheckedSensitivityImModel::new(vec![factor("equity", 2.0, Some(4.0))], &[vec![1.0]])
            .unwrap();
    let exact = concentrated
        .evaluate(&[("equity", Dual::<1>::variable(16.0, 0))])
        .unwrap();
    assert_eq!(exact.margin.val, 64.0);
    assert_eq!(exact.margin.d[0], 6.0);
    let x = Dual2::<1>::variable(16.0, 0);
    let second = concentrated.evaluate(&[("equity", x)]).unwrap().margin;
    assert!((second.val() - 64.0).abs() < 1e-12);
    assert!((second.d2[0][0] - 0.1875).abs() < 1e-13);
    for h in [1e-3, 5e-4, 2e-3] {
        let up = concentrated
            .evaluate(&[("equity", 16.0 + h)])
            .unwrap()
            .margin;
        let dn = concentrated
            .evaluate(&[("equity", 16.0 - h)])
            .unwrap()
            .margin;
        assert!(((up - dn) / (2.0 * h) - 6.0).abs() < 1e-8);
    }
    let hedge = concentrated
        .evaluate(&[("equity", 16.0), ("equity", -16.0)])
        .unwrap();
    assert_eq!(hedge.margin, 0.0);
    assert_eq!(hedge.status, SensitivityImStatus::AtKink);
    assert_eq!(
        concentrated.directional_derivative_at_zero(&[3.0]).unwrap(),
        6.0
    );
    assert_eq!(
        concentrated
            .directional_derivative_at_zero(&[-3.0])
            .unwrap(),
        6.0
    );
    assert!(!concentrated.is_homogeneous());
    let scaled = concentrated.evaluate_netted(&[32.0]).unwrap().margin;
    assert!((scaled / 64.0 - 2.0_f64.powf(1.5)).abs() < 1e-14);
    assert_eq!(
        concentrated.evaluate_netted(&[4.0]).unwrap().status,
        SensitivityImStatus::AtKink
    );
    for rho in [-1.0, -0.3, 0.5, 1.0] {
        let m = CheckedSensitivityImModel::new(
            vec![factor("a", 2.0, None), factor("b", 3.0, None)],
            &[vec![1.0, rho], vec![rho, 1.0]],
        )
        .unwrap();
        let v = m.evaluate(&[("a", 5.0), ("b", -2.0)]).unwrap().margin;
        assert!((v - (136.0 - 120.0 * rho).sqrt()).abs() < 1e-13);
        assert!(m.is_homogeneous());
    }
    let singular = CheckedSensitivityImModel::new(
        vec![factor("a", 1.0, None), factor("b", 1.0, None)],
        &[vec![1.0, 1.0], vec![1.0, 1.0]],
    )
    .unwrap();
    assert_eq!(
        singular.evaluate_netted(&[1e150, -1e150]).unwrap().margin,
        0.0
    );
    assert!(concentrated.evaluate(&[("unknown", 1.0)]).is_err());
    for bad in [
        vec![
            vec![1.0, 0.9, 0.9],
            vec![0.9, 1.0, -0.9],
            vec![0.9, -0.9, 1.0],
        ],
        vec![vec![1.0, 0.1], vec![0.2, 1.0]],
        vec![vec![2.0]],
    ] {
        let factors = (0..bad.len())
            .map(|i| factor(&format!("f{i}"), 1.0, None))
            .collect();
        assert!(CheckedSensitivityImModel::new(factors, &bad).is_err());
    }
    for (weight, threshold) in [
        (-1.0, None),
        (f64::NAN, None),
        (1.0, Some(0.0)),
        (1.0, Some(f64::INFINITY)),
    ] {
        assert!(
            CheckedSensitivityImModel::new(vec![factor("a", weight, threshold)], &[vec![1.0]])
                .is_err()
        );
    }
    assert!(
        CheckedSensitivityImModel::new(
            vec![factor("a", 1.0, None), factor("a", 1.0, None)],
            &[vec![1.0, 0.0], vec![0.0, 1.0]]
        )
        .is_err()
    );
}

#[test]
fn sensitivity_im_nets_perfect_pairs_after_an_independent_pivot() {
    use ql_xva::{CheckedSensitivityImModel, SensitivityImFactor};
    let make = |s, x, y| {
        let factors = ["other", "long", "short"].map(|id| SensitivityImFactor {
            id: id.into(),
            risk_weight: 1.,
            concentration_threshold: None,
        });
        CheckedSensitivityImModel::new(
            factors.to_vec(),
            &[vec![1., x, y], vec![x, 1., s], vec![y, s, 1.]],
        )
    };
    for sign in [-1., 1.] {
        for r in [0.2, 0.3, 0.5, 0.7, 0.9] {
            let m = make(sign, r, sign * r).unwrap();
            let value = m.evaluate_netted(&[0., 1e15, -sign * 1e15]).unwrap();
            assert_eq!(value.margin, 0., "sign={sign} r={r}");
        }
        assert!(make(sign, 0.5, sign * 0.500_000_001).is_err());
    }
}

#[test]
fn w9_checked_im_tiny_jets_nullspace_and_nonfinite_lanes() {
    use ql_ad::Dual2;
    use ql_xva::{CheckedSensitivityImModel, SensitivityImFactor, SensitivityImStatus};
    let factors = |n, threshold| {
        (0..n)
            .map(|i| SensitivityImFactor {
                id: format!("f{i}"),
                risk_weight: 1.0,
                concentration_threshold: threshold,
            })
            .collect()
    };
    let one = CheckedSensitivityImModel::new(factors(1, None), &[vec![1.0]]).unwrap();
    for s in [1e-300, 1e-160, 1e-154, 1e-80, 1.0, 1e160] {
        for sign in [-1.0, 1.0] {
            let x = one
                .evaluate_netted(&[Dual2::<1>::variable(sign * s, 0)])
                .unwrap();
            assert_eq!(x.status, SensitivityImStatus::Smooth);
            assert_eq!(x.margin.val, s);
            assert_eq!(x.margin.d1, [sign]);
            assert_eq!(x.margin.d2, [[0.0]]);
            assert_eq!(
                one.evaluate_netted(&[Dual::<1>::variable(sign * s, 0)])
                    .unwrap()
                    .margin
                    .d,
                [sign]
            );
        }
    }
    let independent =
        CheckedSensitivityImModel::new(factors(2, None), &[vec![1.0, 0.0], vec![0.0, 1.0]])
            .unwrap();
    let x = independent
        .evaluate_netted(&[
            Dual2::<2>::variable(1e-160, 0),
            Dual2::<2>::variable(0.0, 1),
        ])
        .unwrap()
        .margin;
    assert_eq!(x.d1, [1.0, 0.0]);
    assert_eq!(x.d2[0], [0.0, 0.0]);
    assert!((x.d2[1][1] / 1e160 - 1.0).abs() < 1e-14);
    assert!(
        independent
            .evaluate_netted(&[
                Dual2::<2>::variable(1e-320, 0),
                Dual2::<2>::variable(0.0, 1)
            ])
            .is_err()
    );
    for rho in [0.5, 1.0] {
        let correlated =
            CheckedSensitivityImModel::new(factors(2, None), &[vec![1.0, rho], vec![rho, 1.0]])
                .unwrap();
        for s in [1e-160, 1e-150] {
            let j = correlated
                .evaluate_netted(&[Dual2::<2>::variable(s, 0), Dual2::<2>::variable(0.0, 1)])
                .unwrap()
                .margin;
            assert_eq!(j.d1, [1.0, rho]);
            assert_eq!(j.d2[0], [0.0, 0.0]);
            assert!((j.d2[1][1] * s - (1.0 - rho * rho)).abs() < 1e-14);
        }
    }
    let singular =
        CheckedSensitivityImModel::new(factors(2, Some(1.0)), &[vec![1.0, 1.0], vec![1.0, 1.0]])
            .unwrap();
    assert_eq!(
        singular.evaluate_netted(&[4.0, -4.0]).unwrap().status,
        SensitivityImStatus::AtKink
    );
    assert_eq!(
        singular
            .directional_derivative_at_nullspace(&[4.0, -4.0], &[1.0, 0.0])
            .unwrap(),
        3.0
    );
    assert_eq!(
        singular
            .directional_derivative_at_nullspace(&[4.0, -4.0], &[1.0, -1.0])
            .unwrap(),
        0.0
    );
    let concentrated =
        CheckedSensitivityImModel::new(factors(1, Some(2.5e-161)), &[vec![1.0]]).unwrap();
    let c = concentrated
        .evaluate_netted(&[Dual2::<1>::variable(1e-160, 0)])
        .unwrap()
        .margin;
    assert!((c.d1[0] - 3.0).abs() < 1e-14);
    assert!((c.d2[0][0] / 1.5e160 - 1.0).abs() < 1e-14);
    let mut invalid = Dual2::<1>::from_value(0.0);
    invalid.d2[0][0] = f64::NAN;
    assert!(one.evaluate_netted(&[invalid]).is_err());
}

#[test]
fn w10_checked_im_compensates_all_lanes_and_balances_concentration() {
    use ql_ad::{Dual, Dual2};
    use ql_xva::*;
    let model = CheckedSensitivityImModel::new(
        (0..3)
            .map(|i| SensitivityImFactor {
                id: i.to_string(),
                risk_weight: 1.0,
                concentration_threshold: None,
            })
            .collect(),
        &vec![vec![1.0; 3]; 3],
    )
    .unwrap();
    for order in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        let v = order.map(|i| [1e16, 1.0, -1e16][i]);
        let r = model.evaluate_netted(&v).unwrap();
        assert!((r.margin - 1.0).abs() < 4e-16);
        assert_eq!(r.status, SensitivityImStatus::Smooth);
        let r = model
            .evaluate_netted(&v.map(|x| Dual::<1> { val: x, d: [x] }))
            .unwrap();
        assert_eq!(r.margin.d, [1.0]);
        let r = model
            .evaluate_netted(&v.map(|x| Dual2::<1> {
                val: x,
                d1: [x],
                d2: [[x]],
            }))
            .unwrap();
        assert_eq!(r.margin.d1, [1.0]);
        assert_eq!(r.margin.d2, [[1.0]]);
        let r = model
            .evaluate(&v.map(|x| {
                (
                    "0",
                    Dual2::<1> {
                        val: x,
                        d1: [x],
                        d2: [[x]],
                    },
                )
            }))
            .unwrap();
        assert_eq!(r.margin.val, 1.0);
        assert_eq!(r.margin.d2, [[1.0]]);
    }
    for (s, t, rw, first, second) in [
        (1e250, 1.0, 1e-200, 1e250, 1e250),
        (1e-100, 1e-300, 1e200, 1e-100, 1e-100),
        (1e100, 1e-300, 1e-200, 1e100, 1e100),
    ] {
        let m = CheckedSensitivityImModel::new(
            vec![SensitivityImFactor {
                id: "x".into(),
                risk_weight: rw,
                concentration_threshold: Some(t),
            }],
            &[vec![1.0]],
        )
        .unwrap();
        let r = m
            .evaluate_netted(&[Dual2::<1> {
                val: s,
                d1: [first],
                d2: [[second]],
            }])
            .unwrap()
            .margin;
        let exact = 10.0_f64.powf(1.5 * s.log10() - 0.5 * t.log10() + rw.log10());
        assert!((r.val / exact - 1.0).abs() < 1e-13);
        assert!((r.d1[0] / exact - 1.5).abs() < 1e-13);
        assert!((r.d2[0][0] / exact - 2.25).abs() < 1e-13);
    }
    let m = CheckedSensitivityImModel::new(
        vec![SensitivityImFactor {
            id: "x".into(),
            risk_weight: 1.0,
            concentration_threshold: Some(1.0),
        }],
        &[vec![1.0]],
    )
    .unwrap();
    assert!(m.evaluate_netted(&[1e250]).is_err());
    let m = CheckedSensitivityImModel::new(
        ["a", "b"]
            .into_iter()
            .map(|id| SensitivityImFactor {
                id: id.into(),
                risk_weight: 1e-200,
                concentration_threshold: Some(1.0),
            })
            .collect(),
        &[vec![1.0, 1.0], vec![1.0, 1.0]],
    )
    .unwrap();
    let directional = m
        .directional_derivative_at_nullspace(&[1e250, -1e250], &[1e250, 0.0])
        .unwrap();
    assert!((directional / 1e175 - 1.5).abs() < 1e-14);
}

#[test]
fn w11_exact_im_full_exponent_span_and_all_jet_lanes() {
    use ql_ad::{Dual, Dual2};
    use ql_xva::*;
    let model = |n, identity| {
        CheckedSensitivityImModel::new(
            (0..n)
                .map(|i| SensitivityImFactor {
                    id: i.to_string(),
                    risk_weight: 1.0,
                    concentration_threshold: None,
                })
                .collect(),
            &(0..n)
                .map(|i| {
                    (0..n)
                        .map(|j| if !identity || i == j { 1.0 } else { 0.0 })
                        .collect()
                })
                .collect::<Vec<_>>(),
        )
        .unwrap()
    };
    let m = model(3, false);
    for (v, expected) in [
        ([1e16 + 2.0, 1.0, -1e16], 3.0_f64),
        ([1e16, 3.0, -1e16 + 2.0], 5.0),
        ([1e308, 1e-100, -1e308], 1e-100),
    ] {
        for order in [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ] {
            let v = order.map(|i| v[i]);
            let scalar = m.evaluate_netted(&v).unwrap();
            assert_eq!(scalar.margin.to_bits(), expected.to_bits());
            assert_eq!(scalar.status, SensitivityImStatus::Smooth);
            let first = m
                .evaluate_netted(&v.map(|x| Dual::<2> { val: x, d: [x; 2] }))
                .unwrap();
            assert_eq!(first.margin.d, [expected; 2]);
            assert_eq!(first.status, SensitivityImStatus::Smooth);
            let jets = v.map(|x| Dual2::<2> {
                val: x,
                d1: [x; 2],
                d2: [[x; 2]; 2],
            });
            for r in [
                m.evaluate_netted(&jets),
                m.evaluate(&jets.map(|x| ("0", x))),
            ] {
                let r = r.unwrap();
                assert_eq!(r.margin.val.to_bits(), expected.to_bits());
                assert_eq!(r.margin.d1, [expected; 2]);
                assert_eq!(r.margin.d2, [[expected; 2]; 2]);
                assert_eq!(r.status, SensitivityImStatus::Smooth);
            }
        }
    }
    for identity in [true, false] {
        let m = model(2, identity);
        let v = [1e308; 2];
        let scalar = m.evaluate_netted(&v);
        let first = m.evaluate_netted(&v.map(|x| Dual::<2> { val: x, d: [x; 2] }));
        let second = m.evaluate_netted(&v.map(|x| Dual2::<2> {
            val: x,
            d1: [x; 2],
            d2: [[x; 2]; 2],
        }));
        if identity {
            let expected = 2.0_f64.sqrt() * 1e308;
            assert!((scalar.unwrap().margin / expected - 1.0).abs() < 3e-16);
            assert!(
                first
                    .unwrap()
                    .margin
                    .d
                    .iter()
                    .all(|x| (x / expected - 1.0).abs() < 5e-16)
            );
            assert!(
                second
                    .unwrap()
                    .margin
                    .d2
                    .iter()
                    .flatten()
                    .all(|x| (x / expected - 1.0).abs() < 5e-16)
            );
        } else {
            assert!(scalar.is_err() && first.is_err() && second.is_err());
        }
    }
}

#[test]
fn w12_six_class_range_nan_and_infinity() {
    use ql_xva::compute_isda_simm_6_risk_classes as im;
    for x in [f64::from_bits(1), 1e-200, 1.0, 1e200] {
        assert_eq!(im(&[x, 0.0, 0.0, 0.0, 0.0, 0.0]).to_bits(), x.to_bits());
    }
    for x in [f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(im(&[x, 0.0, 0.0, 0.0, 0.0, 0.0]), f64::INFINITY);
    }
    assert!(im(&[f64::INFINITY, f64::NEG_INFINITY, 0.0, 0.0, 0.0, 0.0]).is_nan());
    assert!(im(&[0.0, f64::NAN, 0.0, 0.0, 0.0, 0.0]).is_nan());
    assert_eq!(im(&[0.0; 6]), 0.0);
}
#[test]
fn w12_three_class_psi_exact_jets_and_nullspace_status() {
    use ql_ad::Dual2;
    use ql_xva::{
        CheckedCrossClassImModel, CheckedSensitivityImModel, SensitivityImFactor,
        SensitivityImStatus,
    };
    let class = |id: &str| {
        CheckedSensitivityImModel::new(
            vec![SensitivityImFactor {
                id: id.into(),
                risk_weight: 1.0,
                concentration_threshold: None,
            }],
            &[vec![1.0]],
        )
        .unwrap()
    };
    let classes = [class("ir"), class("cr"), class("eq")];
    let model = CheckedCrossClassImModel::with_isda_v2_6_correlations(classes.clone()).unwrap();
    let x = [
        Dual2::<3>::variable(2.0, 0),
        Dual2::variable(3.0, 1),
        Dual2::variable(4.0, 2),
    ];
    let got = model.evaluate_netted(&x).unwrap();
    let want = (x[0] * x[0]
        + x[1] * x[1]
        + x[2] * x[2]
        + x[0] * x[1] * 0.08
        + x[0] * x[2] * 0.14
        + x[1] * x[2] * 1.4)
        .sqrt();
    assert!((got.margin.val - want.val).abs() < 2e-15);
    for i in 0..3 {
        for j in 0..3 {
            assert!((got.margin.d2[i][j] - want.d2[i][j]).abs() < 1e-15);
        }
    }
    assert_eq!(got.status, SensitivityImStatus::Smooth);
    let scalar = model.evaluate_netted(&[2.0, 3.0, 4.0]).unwrap();
    let first = model
        .evaluate_netted(&x.map(|v| Dual::<3> {
            val: v.val,
            d: v.d1,
        }))
        .unwrap();
    assert_eq!(scalar.margin.to_bits(), got.margin.val.to_bits());
    assert_eq!(first.margin.val.to_bits(), got.margin.val.to_bits());
    for i in 0..3 {
        assert_eq!(first.margin.d[i].to_bits(), got.margin.d1[i].to_bits());
    }
    let singular = CheckedSensitivityImModel::new(
        ["ir-a", "ir-b"]
            .map(|id| SensitivityImFactor {
                id: id.into(),
                risk_weight: 1.0,
                concentration_threshold: None,
            })
            .to_vec(),
        &[vec![1.0, 1.0], vec![1.0, 1.0]],
    )
    .unwrap();
    let singular =
        CheckedCrossClassImModel::with_isda_v2_6_correlations([singular, class("cr"), class("eq")])
            .unwrap();
    let cancelled = singular
        .evaluate_netted(&[
            Dual2::<3>::variable(1.0, 0),
            Dual2::from_value(-1.0),
            Dual2::from_value(3.0),
            Dual2::from_value(4.0),
        ])
        .unwrap();
    assert!(cancelled.nullspace[0] && cancelled.non_differentiable && !cancelled.outer_nullspace);
    let adapter = model.clone().into_sensitivity_model().unwrap();
    assert_eq!(
        adapter.evaluate_netted(&x).unwrap().margin.into_parts(),
        got.margin.into_parts()
    );
    let zero = [
        Dual2::<3>::variable(0.0, 0),
        Dual2::from_value(0.0),
        Dual2::from_value(0.0),
    ];
    let at_zero = model.evaluate_netted(&zero).unwrap();
    assert!(at_zero.non_differentiable && at_zero.outer_nullspace && at_zero.nullspace[0]);
    assert_eq!(
        adapter
            .directional_derivative_at_zero(&[1.0, 0.0, 0.0])
            .unwrap(),
        1.0
    );
    for psi in [
        [[1.0, 0.9, 0.9], [0.9, 1.0, -0.9], [0.9, -0.9, 1.0]],
        [[1.0, 0.2, 0.0], [0.1, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [[0.9, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    ] {
        assert!(CheckedCrossClassImModel::new(classes.clone(), psi).is_err());
    }
    let concentrated = CheckedSensitivityImModel::new(
        vec![SensitivityImFactor {
            id: "ir".into(),
            risk_weight: 1.0,
            concentration_threshold: Some(2.0),
        }],
        &[vec![1.0]],
    )
    .unwrap();
    let model = CheckedCrossClassImModel::with_isda_v2_6_correlations([
        concentrated,
        class("cr"),
        class("eq"),
    ])
    .unwrap();
    assert!(model.evaluate_netted(&x).unwrap().concentration_boundary);
    assert!(got.margin.d2[1][2].abs() > 1e-4);
}

#[test]
fn checked_vega_curvature_proxy_requires_vol_quotes_and_preserves_diagnostics() {
    use ql_ad::Dual2;
    use ql_xva::*;
    let class = |id: &str| {
        CheckedSensitivityImModel::new(
            vec![SensitivityImFactor {
                id: id.into(),
                risk_weight: 1.0,
                concentration_threshold: Some(1.0),
            }],
            &[vec![1.0]],
        )
        .unwrap()
    };
    let model = CheckedCrossClassImModel::new(
        [class("IR"), class("Credit"), class("Equity")],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    )
    .unwrap();
    let checked = CheckedVegaCurvatureImModel {
        delta: model.clone(),
        vega: Some(model.clone()),
        curvature: Some(model),
    };
    let xs = [
        Dual2::<1>::variable(1.0, 0),
        Dual2::from_value(0.0),
        Dual2::from_value(0.0),
    ];
    let v = xs
        .iter()
        .enumerate()
        .map(|(i, x)| VolatilityQuoteSensitivity {
            quote_id: format!("vol-{i}"),
            sensitivity: *x,
            shock: 1.0,
        })
        .collect::<Vec<_>>();
    let c = xs.map(|x| CurvatureMarginProxy {
        factor_ids: ["S".into(), "r".into()],
        units: [MarginShockUnit::SpotCurrency, MarginShockUnit::DecimalRate],
        shocks: [1.0, 1e-4],
        hessian: x,
    });
    assert!(
        checked
            .evaluate(
                &xs,
                None,
                Some(&c),
                MarginDerivativeScope::PrimitiveScalarChannels
            )
            .is_err()
    );
    assert!(
        checked
            .evaluate(
                &xs,
                Some(&v),
                Some(&c),
                MarginDerivativeScope::QuoteRedefinedMargin
            )
            .is_err()
    );
    let r = checked
        .evaluate(
            &xs,
            Some(&v),
            Some(&c),
            MarginDerivativeScope::PrimitiveScalarChannels,
        )
        .unwrap();
    assert!(r.delta.concentration_boundary && r.delta.non_differentiable);
    assert!(r.vega.unwrap().concentration_boundary);
    assert_eq!(r.delta.nullspace, [false, true, true]);
    assert_eq!(r.curvature_margin_proxy.unwrap().margin.val, 0.00005);
    let mut poisoned = v.clone();
    poisoned[0].sensitivity.d2[0][0] = f64::INFINITY;
    assert!(
        checked
            .evaluate(
                &xs,
                Some(&poisoned),
                Some(&c),
                MarginDerivativeScope::PrimitiveScalarChannels
            )
            .is_err()
    );
}

#[test]
fn w14_r3_f10_named_vega_curvature_registry_checks_bindings() {
    use ql_xva::*;
    let class = |id: &str| {
        CheckedSensitivityImModel::new(
            vec![SensitivityImFactor {
                id: id.into(),
                risk_weight: 1.0,
                concentration_threshold: None,
            }],
            &[vec![1.0]],
        )
        .unwrap()
    };
    let cross = CheckedCrossClassImModel::new(
        [class("ir"), class("cr"), class("eq")],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    )
    .unwrap();
    let registry = CheckedVegaCurvatureFactorRegistry {
        vega: vec![
            VegaFactorDescriptor {
                quote_id: "a".into(),
                unit: VolQuoteUnit::DecimalNormal,
            },
            VegaFactorDescriptor {
                quote_id: "b".into(),
                unit: VolQuoteUnit::DecimalLognormal,
            },
            VegaFactorDescriptor {
                quote_id: "c".into(),
                unit: VolQuoteUnit::DecimalNormal,
            },
        ],
        curvature: vec![
            CurvatureFactorDescriptor {
                factor_ids: ["a".into(), "b".into()],
                units: [MarginShockUnit::SpotCurrency, MarginShockUnit::DecimalRate],
            },
            CurvatureFactorDescriptor {
                factor_ids: ["a".into(), "c".into()],
                units: [MarginShockUnit::SpotCurrency, MarginShockUnit::DecimalRate],
            },
            CurvatureFactorDescriptor {
                factor_ids: ["b".into(), "c".into()],
                units: [MarginShockUnit::SpotCurrency, MarginShockUnit::DecimalRate],
            },
        ],
    };
    let binding = CheckedVegaCurvatureImModel {
        delta: cross.clone(),
        vega: Some(cross.clone()),
        curvature: Some(cross),
    }
    .try_new_with_registry(registry.clone())
    .unwrap();
    let delta = [1.0_f64, 0.5, -0.25];
    let vega = [
        NamedVolatilityQuoteSensitivity {
            quote_id: "a".into(),
            unit: VolQuoteUnit::DecimalNormal,
            sensitivity: 1.0,
            shock: 0.01,
        },
        NamedVolatilityQuoteSensitivity {
            quote_id: "b".into(),
            unit: VolQuoteUnit::DecimalLognormal,
            sensitivity: 2.0,
            shock: 0.01,
        },
        NamedVolatilityQuoteSensitivity {
            quote_id: "c".into(),
            unit: VolQuoteUnit::DecimalNormal,
            sensitivity: 3.0,
            shock: 0.01,
        },
    ];
    let curvature = registry
        .curvature
        .iter()
        .map(|d| NamedCurvatureMarginProxy {
            factor_ids: d.factor_ids.clone(),
            units: d.units,
            shocks: [1.0, 1e-4],
            hessian: 0.5,
        })
        .collect::<Vec<_>>();
    let result = binding
        .evaluate_named(
            &delta,
            Some(&vega),
            Some(&curvature),
            MarginDerivativeScope::PrimitiveScalarChannels,
        )
        .unwrap();
    assert!(result.total.is_finite() && result.total > 0.0);

    let mut unknown = vega.clone();
    unknown[2].quote_id = "unknown".into();
    assert_eq!(
        binding
            .evaluate_named(
                &delta,
                Some(&unknown),
                Some(&curvature),
                MarginDerivativeScope::PrimitiveScalarChannels,
            )
            .unwrap_err(),
        VegaCurvatureRegistryError::UnknownFactor
    );
    let mut wrong_unit = vega.clone();
    wrong_unit[1].unit = VolQuoteUnit::DecimalNormal;
    assert_eq!(
        binding
            .evaluate_named(
                &delta,
                Some(&wrong_unit),
                Some(&curvature),
                MarginDerivativeScope::PrimitiveScalarChannels,
            )
            .unwrap_err(),
        VegaCurvatureRegistryError::MismatchedUnit
    );
    let mut duplicate = curvature.clone();
    duplicate[1].factor_ids = ["b".into(), "a".into()];
    assert_eq!(
        binding
            .evaluate_named(
                &delta,
                Some(&vega),
                Some(&duplicate),
                MarginDerivativeScope::PrimitiveScalarChannels,
            )
            .unwrap_err(),
        VegaCurvatureRegistryError::DuplicateFactor
    );
    assert_eq!(
        binding
            .evaluate_named(
                &delta,
                Some(&vega[..2]),
                Some(&curvature),
                MarginDerivativeScope::PrimitiveScalarChannels,
            )
            .unwrap_err(),
        VegaCurvatureRegistryError::MissingFactor
    );
}

#[test]
fn w14_k4a_bucketed_margin_aggregates_multiple_buckets() {
    use ql_ad::Dual2;
    use ql_xva::*;
    let model = CheckedBucketedVegaCurvatureImModel::new(BucketedVegaCurvatureImSpecV14 {
        parameter_version: "w14".into(),
        factors: vec![
            BucketedVegaFactorV14 {
                id: "eq-vol".into(),
                risk_class: SimmRiskClass::Equity,
                bucket_id: "eq".into(),
                underlying_id: "eq".into(),
                expiry_days: 365.0,
                underlying_tenor_years: 1.0,
                unit: BucketedVolQuoteUnitV14::DecimalNormal,
                risk_weight: 1.0,
                concentration_group: 0,
            },
            BucketedVegaFactorV14 {
                id: "swaption-vol".into(),
                risk_class: SimmRiskClass::InterestRate,
                bucket_id: "usd".into(),
                underlying_id: "usd".into(),
                expiry_days: 730.0,
                underlying_tenor_years: 5.0,
                unit: BucketedVolQuoteUnitV14::DecimalLognormal,
                risk_weight: 1.0,
                concentration_group: 0,
            },
        ],
        concentration_thresholds: vec![100.0],
        within_bucket_correlations: vec![vec![vec![1.0]], vec![vec![1.0]]],
        between_bucket_correlations: vec![vec![1.0, 0.25], vec![0.25, 1.0]],
        curvature_within_bucket_correlations: vec![vec![vec![1.0]], vec![vec![1.0]]],
        curvature_between_bucket_correlations: vec![vec![1.0, 0.25], vec![0.25, 1.0]],
        curvature_convention: BucketedCurvatureConventionV14::SymmetricRepricingProxy,
    })
    .unwrap();
    let vega = vec![
        BucketedVegaInputV14 {
            factor_id: "eq-vol".into(),
            volatility: Dual2::<2>::variable(0.2, 0),
            cash_vega_per_unit_vol: Dual2::from_value(10.0),
        },
        BucketedVegaInputV14 {
            factor_id: "swaption-vol".into(),
            volatility: Dual2::variable(0.3, 1),
            cash_vega_per_unit_vol: Dual2::from_value(8.0),
        },
    ];
    let repricing = vec![
        BucketedCurvatureRepricingV14 {
            factor_id: "eq-vol".into(),
            base_value: Dual2::from_value(10.0),
            up_value: Dual2::from_value(13.0),
            down_value: Dual2::from_value(9.0),
        },
        BucketedCurvatureRepricingV14 {
            factor_id: "swaption-vol".into(),
            base_value: Dual2::from_value(8.0),
            up_value: Dual2::from_value(10.0),
            down_value: Dual2::from_value(7.0),
        },
    ];
    let result = model
        .evaluate(
            Dual2::from_value(0.0),
            &vega,
            Some(&repricing),
            MarginDerivativeScope::FixedPrimitiveInputs,
        )
        .unwrap();
    assert_eq!(result.bucket_vega_margins.len(), 2);
    assert_eq!(result.bucket_curvature_margins.len(), 2);
    assert!(result.vega_margin.val > 0.0 && result.curvature_margin.val > 0.0);
}

#[test]
fn cre52_shift_preserves_the_economic_gap() {
    use ql_xva::*;
    for (width, expected) in [(0., 1.), (1e-18, 0.8413447460685429)] {
        let ns = SaCcrNettingSet {
            trades: vec![SaCcrTrade {
                mtm: 0.,
                notional: 25.,
                maturity: 1.,
                asset_class: SaCcrAssetClass::Fx {
                    pair: "USD/EUR".into(),
                },
                is_long_primary: true,
                option_spec: Some(SaCcrOptionSpec {
                    underlying_price: 1.,
                    strike: 0.,
                    expiry: 1.,
                    supervisory_vol: width,
                    shift: 1e18,
                    is_call: true,
                    is_bought: true,
                }),
            }],
            collateral: 0.,
            is_margined: false,
            threshold: 0.,
            mta: 0.,
            nica: 0.,
            mpor_years: 0.,
        };
        common::assert_rel_close(
            try_compute_sa_ccr_ead(&ns).unwrap().add_on_fx,
            expected,
            3e-15,
        );
    }
}

#[test]
fn w16_v15_option_defaults_limits_and_positive_log_domain() {
    use ql_xva::*;
    let profile = RegulatoryProfileV15::BaselIII2023;
    for (class, marker, vol) in [
        (SaCcrAssetClassV15::InterestRate, 0, 0.5),
        (SaCcrAssetClassV15::ForeignExchange, 0, 0.15),
        (SaCcrAssetClassV15::CreditSingleName, 0, 1.0),
        (SaCcrAssetClassV15::CreditIndex, 0, 0.8),
        (SaCcrAssetClassV15::EquitySingleName, 0, 1.2),
        (SaCcrAssetClassV15::EquityIndex, 0, 0.75),
        (SaCcrAssetClassV15::Commodity, 1, 1.5),
        (SaCcrAssetClassV15::Commodity, 0, 0.7),
    ] {
        let mut t = v15_trade("option", class, "set", "name", 1.0, 1.0, 1.0);
        t.credit_or_equity_rating_bucket = marker;
        t.option_kind = SaCcrOptionKindV15::BoughtCall;
        let expected = profile.supervisory_factor(class, marker) * ql_math::norm_cdf(0.5 * vol);
        let result = evaluate_v15(vec![t.clone()], "cp", 0.0, 1.0).netting_sets[0].addon_aggregate;
        assert!((result - expected).abs() < 1e-15);
        t.option_volatility_override = Some(vol);
        assert_eq!(
            evaluate_v15(vec![t], "cp", 0.0, 1.0).netting_sets[0]
                .addon_aggregate
                .to_bits(),
            result.to_bits()
        );
    }
    for kind in [
        SaCcrOptionKindV15::BoughtCall,
        SaCcrOptionKindV15::SoldCall,
        SaCcrOptionKindV15::BoughtPut,
        SaCcrOptionKindV15::SoldPut,
    ] {
        for forward in [0.5, 1.0, 2.0] {
            let mut t = v15_trade(
                "option",
                SaCcrAssetClassV15::ForeignExchange,
                "USD/EUR",
                "name",
                1.0,
                1.0,
                1.0,
            );
            t.option_kind = kind;
            t.option_underlying_price = forward;
            t.option_volatility_override = Some(0.0);
            let linear = v15_trade("linear", t.asset_class, "USD/EUR", "name", 2.0, 1.0, 0.0);
            let call = matches!(
                kind,
                SaCcrOptionKindV15::BoughtCall | SaCcrOptionKindV15::SoldCall
            );
            let bought = matches!(
                kind,
                SaCcrOptionKindV15::BoughtCall | SaCcrOptionKindV15::BoughtPut
            );
            let p = if forward == 1.0 {
                0.5
            } else if (forward > 1.0) == call {
                1.0
            } else {
                0.0
            };
            let delta = p * if call { 1.0 } else { -1.0 } * if bought { 1.0 } else { -1.0 };
            let r = evaluate_v15(vec![t, linear], "cp", 0.0, 1.0);
            assert!((r.netting_sets[0].addon_aggregate - 0.04 * (2.0 + delta)).abs() < 1e-15);
        }
    }
    for (f, k) in [(1e-310, 2e-310), (1e-302, 2e-302), (1e300, 1e-300)] {
        let mut t = v15_trade(
            "option",
            SaCcrAssetClassV15::ForeignExchange,
            "fx",
            "name",
            1.0,
            1.0,
            1.0,
        );
        t.option_kind = SaCcrOptionKindV15::BoughtCall;
        t.option_underlying_price = f;
        t.option_strike = k;
        let r = evaluate_v15(vec![t], "cp", 0.0, 1.0);
        assert!(r.required_capital.is_finite());
        let expected = 0.04 * ql_math::norm_cdf(((f.ln() - k.ln()) + 0.5 * 0.15 * 0.15) / 0.15);
        assert!((r.netting_sets[0].addon_aggregate - expected).abs() < 1e-14);
    }
}

#[test]
fn w16_v15_mixed_entity_family_and_drc_cancellation() {
    use ql_xva::*;
    let a = v15_trade(
        "single",
        SaCcrAssetClassV15::EquitySingleName,
        "equity",
        "a",
        1.0 / 0.32,
        1.0,
        1.0,
    );
    let b = v15_trade(
        "index",
        SaCcrAssetClassV15::EquityIndex,
        "equity",
        "b",
        1.0 / 0.20,
        1.0,
        1.0,
    );
    let r = evaluate_v15(vec![a, b], "cp", 0.0, 1.0);
    assert!((r.netting_sets[0].addon_aggregate - 2.8_f64.sqrt()).abs() < 1e-15);
    let position = |id: &str, notional, long| FrtbJumpToDefaultPositionV15 {
        position_id: id.into(),
        obligor_id: "cp".into(),
        bucket_risk_weight: 1.0,
        lgd: 1.0,
        notional_or_face: notional,
        market_value: 0.0,
        is_long_credit_exposure: long,
        rrao_notional: 0.0,
        rrao_exotic_weight: 0.0,
    };
    for (l, s, expected) in [
        (1.0, 1e100, 1e-100),
        (2.0, 2.0, 1.0),
        (1.0, 0.0, 1.0),
        (1e-310, 1e-310, 0.5e-310),
    ] {
        let r = try_evaluate_sa_ccr_capital_v15(&SaCcrCapitalV15Spec {
            profile: RegulatoryProfileV15::BaselIII2023,
            capital_ratio_requirement: 0.08,
            kva_hurdle_rate: 0.1,
            kva_horizon_years: 1.0,
            kva_discount_factor: 1.0,
            netting_sets: vec![],
            frtb_positions: vec![position("l", l, true), position("s", s, false)],
            caps: SaCcrCapitalCapsV15 {
                max_total_ead: None,
                max_total_rwa: None,
                max_leverage_exposure: None,
            },
        })
        .unwrap();
        assert!((r.frtb_drc_capital - expected).abs() <= expected * 1e-14 + f64::from_bits(1));
    }
}

fn w16_frtb_spec<T: Real>() -> ql_xva::FrtbSaSpec<T> {
    ql_xva::FrtbSaSpec {
        buckets: vec![],
        inter_bucket_corr: vec![],
        drc_obligors: vec![],
        exotic_residual_notionals: vec![],
        other_residual_notionals: vec![],
    }
}
#[test]
fn w16_frtb_sparse_drc_and_eligibility_seniority() {
    use ql_xva::*;
    let mut s = w16_frtb_spec();
    s.drc_obligors = vec![
        FrtbDrcObligor {
            bucket_id: 1_000_000_000,
            notional: 1.0,
            mark_to_market_pnl: 0.0,
            lgd: 1.0,
            maturity: 1.0,
            default_risk_weight: 1.0,
        },
        FrtbDrcObligor {
            bucket_id: 1_000_000_000,
            notional: -1e100,
            mark_to_market_pnl: 0.0,
            lgd: 1.0,
            maturity: 1.0,
            default_risk_weight: 1.0,
        },
    ];
    assert_eq!(try_compute_frtb_sa(&s).unwrap().drc_charge, 1e-100);
    s.drc_obligors[0].notional = 2.0;
    s.drc_obligors[0].default_risk_weight = 0.5;
    s.drc_obligors[1].notional = -3.0;
    s.drc_obligors[1].default_risk_weight = 0.2;
    assert!((try_compute_frtb_sa(&s).unwrap().drc_charge - 0.76).abs() < 1e-15);
    let mut a = FrtbDrcPositionV16 {
        position_id: "a".into(),
        obligor_id: "issuer".into(),
        seniority: "senior".into(),
        eligible_netting_set_id: Some("eligible".into()),
        exposure: FrtbDrcObligor {
            bucket_id: 0,
            notional: 100.0,
            mark_to_market_pnl: 0.0,
            lgd: 0.6,
            maturity: 1.0,
            default_risk_weight: 1.0,
        },
    };
    assert_eq!(
        try_compute_frtb_drc_v16(&[a.clone()]).unwrap().capital,
        60.0
    );
    a.exposure.notional = 1.0;
    a.exposure.lgd = 1.0;
    let mut b = a.clone();
    b.position_id = "b".into();
    b.exposure.notional = -1.0;
    assert_eq!(
        try_compute_frtb_drc_v16(&[a.clone(), b.clone()])
            .unwrap()
            .capital,
        0.0
    );
    b.seniority = "subordinated".into();
    assert_eq!(
        try_compute_frtb_drc_v16(&[a.clone(), b.clone()])
            .unwrap()
            .capital,
        0.5
    );
    b.seniority = a.seniority.clone();
    b.eligible_netting_set_id = None;
    assert_eq!(try_compute_frtb_drc_v16(&[a, b]).unwrap().capital, 0.5);
}

#[test]
fn w16_frtb_duplicate_keys_and_zero_ad_norms() {
    use ql_ad::Dual2;
    use ql_xva::*;
    let z = Dual2::<2>::variable(0.0, 0);
    let b = FrtbSensitivityBucket {
        risk_class: FrtbRiskClass::Equity,
        bucket_id: 1,
        delta_sensitivities: vec![z],
        delta_risk_weights: vec![1.0],
        vega_sensitivities: vec![z],
        vega_risk_weights: vec![1.0],
        curvature_up_pnl: vec![z],
        curvature_down_pnl: vec![z],
        curvature_shock_weights: vec![1.0],
        intra_bucket_corr: vec![vec![1.0]],
    };
    let mut s = w16_frtb_spec();
    s.buckets.push(b.clone());
    let r = try_compute_frtb_sa_v16(&s).unwrap();
    assert!(r.non_differentiable);
    assert!(r.report.total_capital.all_lanes_finite());
    s.buckets.push(b);
    assert!(try_compute_frtb_sa(&s).is_err());
    s.buckets[1].bucket_id = 2;
    s.inter_bucket_corr = vec![
        (FrtbRiskClass::Equity, 1, 2, 0.5),
        (FrtbRiskClass::Equity, 2, 1, 0.5),
    ];
    assert!(try_compute_frtb_sa(&s).is_ok());
    s.inter_bucket_corr.push(s.inter_bucket_corr[0]);
    assert!(try_compute_frtb_sa(&s).is_err());
    s.inter_bucket_corr.pop();
    s.inter_bucket_corr[1].3 = 0.6;
    assert!(try_compute_frtb_sa(&s).is_err());
    s.inter_bucket_corr.clear();
    s.buckets[0].vega_sensitivities[0].d2[0][0] = f64::NAN;
    assert!(try_compute_frtb_sa(&s).is_err());
}

#[test]
fn ima_horizon_and_euler_use_exact_tail_weights_and_consistent_units() {
    use ql_xva::*;
    let mut s = FrtbImaSpec {
        position_weights: vec![Dual::<1>::variable(1., 0)],
        horizon_scenario_pnls: std::array::from_fn(|_| vec![]),
        confidence: 0.975,
        ses_addon: Dual::zero(),
    };
    // Only the worst of forty scenarios belongs to a 2.5% tail.
    s.horizon_scenario_pnls[0] = vec![vec![Dual::from_f64(1e16)]; 40];
    s.horizon_scenario_pnls[0][0][0] = Dual::from_f64(-100.);
    let d = try_compute_frtb_ima(&s).unwrap();
    assert!(!d.non_differentiable);
    assert_eq!(d.report.horizon_es[0].val, 100.);
    assert_eq!(d.report.marginal_es, [100.]);
    for x in [1e-200, 1., 1e200, 1e307] {
        s.horizon_scenario_pnls[0].clear();
        s.horizon_scenario_pnls[4] = vec![vec![Dual::from_f64(-x)]; 40];
        let r = try_compute_frtb_ima(&s).unwrap().report;
        for v in [
            r.liquidity_adjusted_es.val,
            r.liquidity_adjusted_es.d[0],
            r.marginal_es[0],
            r.euler_component_es[0],
        ] {
            common::assert_rel_close(v / x, 6_f64.sqrt(), 2e-14);
        }
    }
    // The unchecked compatibility path retains an empty tail at alpha = 1.
    s.confidence = 1.;
    assert_eq!(compute_frtb_ima(&s).marginal_es, [0.]);
    assert!(try_compute_frtb_ima(&s).is_err());
}

#[test]
fn w16_ima_checked_shapes_tail_ties_and_hidden_lanes() {
    use ql_ad::Dual2;
    use ql_xva::*;
    let z = Dual2::<1>::variable(0.0, 0);
    let mut s = FrtbImaSpec {
        position_weights: vec![z],
        horizon_scenario_pnls: std::array::from_fn(|_| vec![vec![Dual2::from_value(1.0)]; 3]),
        confidence: 0.5,
        ses_addon: Dual2::zero(),
    };
    let r = try_compute_frtb_ima(&s).unwrap();
    assert!(r.non_differentiable);
    assert!(r.report.total_ima_capital.all_lanes_finite());
    s.position_weights.push(z);
    assert!(try_compute_frtb_ima(&s).is_err());
    s.position_weights.pop();
    s.confidence = 1.0;
    assert!(try_compute_frtb_ima(&s).is_err());
    s.confidence = f64::NAN;
    assert!(try_compute_frtb_ima(&s).is_err());
    s.confidence = 0.5;
    s.position_weights[0].d2[0][0] = f64::NAN;
    assert!(try_compute_frtb_ima(&s).is_err());
}

#[test]
fn w16_ba_checked_zero_and_green_residuals_mapping() {
    use ql_ad::Dual2;
    use ql_xva::*;
    let mut s = BaCvaPortfolioSpec {
        counterparties: vec![BaCvaCounterpartySpec {
            risk_weight: Dual2::<1>::from_value(0.05),
            effective_maturity: Dual2::from_value(1.0),
            ead: Dual2::variable(0.0, 0),
            single_name_hedges: vec![],
        }],
        index_hedges: vec![],
        hurdle_rate: Dual2::from_value(0.1),
        risk_free_rate: Dual2::from_value(0.02),
    };
    let r = try_compute_ba_cva_capital(&s).unwrap();
    assert_eq!(r.report.capital_charge.val, 0.0);
    assert!(r.non_differentiable);
    assert!(r.report.capital_charge.all_lanes_finite());
    s.counterparties[0].effective_maturity = Dual2::from_value(-1.0);
    assert!(try_compute_ba_cva_capital(&s).is_err());
    s.counterparties[0].effective_maturity = Dual2::from_value(1.0);
    s.counterparties[0].ead.d1[0] = f64::NAN;
    assert!(try_compute_ba_cva_capital(&s).is_err());
    let df = -(-0.05_f64).exp_m1() / 0.05;
    let s = GreenFrtbCvaHedgeCapitalSpec {
        counterparty_sacr_eads: vec![1.4 / df; 2],
        counterparty_effective_maturities: vec![1.0; 2],
        counterparty_risk_weights: vec![1.0; 2],
        single_name_hedge_notionals: vec![2.0 / df],
        single_name_hedge_maturities: vec![1.0],
        hedge_reference_correlations_rhc: vec![1.0],
        index_hedge_notional: 0.0,
        index_hedge_maturity: 1.0,
        index_risk_weight: 1.0,
        sa_cva_spread_deltas: vec![0.0],
        sa_cva_vega_sensitivities: vec![0.0],
        hurdle_rate_gamma_k: 0.1,
        hedge_margin_funding_spread: 0.01,
        discount_rate: 0.02,
    };
    let m = [GreenCvaHedgeMappingV16 {
        counterparty_index: 0,
        reference_risk_weight: 1.0,
        eligible: true,
    }];
    let r = try_evaluate_green_frtb_cva_hedge_relief_and_kva(&s, &m).unwrap();
    assert!((r.report.ba_cva_k_hedged - 1.5_f64.sqrt()).abs() < 1e-14);
    assert_eq!(r.report.sa_cva_total_capital_charge, 0.0);
    assert!(try_evaluate_green_frtb_cva_hedge_relief_and_kva(&s, &[]).is_err());
}

#[test]
fn w16_simm_checked_zero_poison_scaling_and_mva_annuity() {
    use ql_ad::Dual2;
    use ql_xva::*;
    let z = Dual2::<2>::variable(0.0, 0);
    let r = try_compute_isda_simm_6_risk_classes(&[z; 6]).unwrap();
    assert!(r.non_differentiable);
    assert_eq!(r.margin.val, 0.0);
    assert!(r.margin.all_lanes_finite());
    let mut poison = z;
    poison.d2[1][1] = f64::NAN;
    assert!(try_compute_isda_simm_6_risk_classes(&[poison; 6]).is_err());
    for x in [1e-200, 1e200] {
        let r = try_compute_isda_simm_6_risk_classes(&[x, 0.0, 0.0, 0.0, 0.0, 0.0]).unwrap();
        assert_eq!(r.margin, x);
    }
    let b = SimmBucket {
        sensitivities: vec![z],
        risk_weights: vec![1.0],
        concentration_threshold: 1.0,
        intra_corr: vec![vec![1.0]],
    };
    assert!(
        try_compute_isda_simm(&[b], &[vec![1.0]])
            .unwrap()
            .margin
            .all_lanes_finite()
    );
    let s = GregoryBilateralSimmVsCcpMvaSpec {
        portfolio_annual_volatility: 0.0,
        bilateral_mpor_years: 0.04,
        ccp_mpor_years: 0.02,
        exposure_decay_kappa: 0.0,
        im_funding_spread: 0.01,
        cpty_hazard_rate: 0.0,
        cpty_lgd: 0.6,
        risk_free_rate: 0.0,
        ccp_default_fund_contribution: 0.0,
        capital_hurdle_rate: 0.1,
        maturity_years: 1.0,
    };
    let r = try_evaluate_gregory_bilateral_simm_vs_ccp_mva(&s).unwrap();
    assert_eq!(r.total_bilateral_uncleared_xva, 0.0);
    assert_eq!(r.bilateral_simm_initial_margin, 0.0);
}

#[test]
fn saccr_duration_and_maturity_floors_are_independent() {
    use ql_ad::Dual;
    use ql_xva::{SaCcrAssetClass, SaCcrNettingSet, SaCcrTrade, try_compute_sa_ccr_ead};
    let z = Dual::<1>::from_value(0.);
    for days in [1., 5., 10., 11., 20.] {
        let maturity = days / 250.;
        let trade = |asset_class| SaCcrTrade {
            mtm: z,
            notional: Dual::variable(1_000_000., 0),
            maturity,
            asset_class,
            is_long_primary: true,
            option_spec: None,
        };
        let report = try_compute_sa_ccr_ead(&SaCcrNettingSet {
            trades: vec![
                trade(SaCcrAssetClass::InterestRate {
                    ccy: "USD".into(),
                    start_time: 0.,
                    end_time: maturity,
                }),
                trade(SaCcrAssetClass::Credit {
                    entity: "Corp".into(),
                    is_index: false,
                    supervisory_factor: 0.0054,
                }),
            ],
            collateral: z,
            is_margined: false,
            threshold: z,
            mta: z,
            nica: z,
            mpor_years: 0.,
        })
        .unwrap();
        let sd = (-(-0.05 * maturity).exp_m1() / 0.05).max(0.04);
        let mf = maturity.max(0.04).sqrt();
        for (addon, sf) in [(report.add_on_ir, 0.005), (report.add_on_credit, 0.0054)] {
            let unit = sf * sd * mf;
            assert!((addon.val - 1_000_000. * unit).abs() < 1e-12, "{days}d");
            assert!((addon.d[0] - unit).abs() < 1e-18);
        }
    }
}

#[test]
fn w16_explicit_saccr_expiry_shift_and_remaining_maturity() {
    use ql_xva::*;
    let mut t = SaCcrTrade {
        mtm: 0.0,
        notional: 100.0,
        maturity: 10.5,
        asset_class: SaCcrAssetClass::InterestRate {
            ccy: "USD".into(),
            start_time: 10.0,
            end_time: 10.5,
        },
        is_long_primary: true,
        option_spec: None,
    };
    let mut ns = SaCcrNettingSet {
        trades: vec![t.clone()],
        collateral: 0.0,
        is_margined: false,
        threshold: 0.0,
        mta: 0.0,
        nica: 0.0,
        mpor_years: 0.04,
    };
    let expected = 100.0 * ((-0.5_f64).exp() - (-0.525_f64).exp()) / 0.05 * 0.005;
    assert!((try_compute_sa_ccr_ead(&ns).unwrap().add_on_ir - expected).abs() < 1e-14);
    t.asset_class = SaCcrAssetClass::Fx {
        pair: "USD/EUR".into(),
    };
    t.option_spec = Some(SaCcrOptionSpec {
        underlying_price: -0.01,
        strike: 0.0,
        expiry: 0.0,
        supervisory_vol: 0.5,
        shift: 0.02,
        is_call: true,
        is_bought: true,
    });
    ns.trades = vec![t.clone()];
    assert_eq!(
        try_compute_sa_ccr_ead_v16(&ns).unwrap().report.add_on_fx,
        0.0
    );
    t.option_spec.as_mut().unwrap().underlying_price = 0.0;
    ns.trades = vec![t.clone()];
    let r = try_compute_sa_ccr_ead_v16(&ns).unwrap();
    assert_eq!(r.report.add_on_fx, 2.0);
    assert!(r.non_differentiable);
    t.option_spec.as_mut().unwrap().shift = -0.02;
    t.option_spec.as_mut().unwrap().underlying_price = 0.01;
    ns.trades = vec![t];
    assert!(try_compute_sa_ccr_ead(&ns).is_err());
}

#[test]
fn csa_cva_uses_remaining_exposure_and_interval_default_mass() {
    use ql_xva::{
        GregoryCsaThresholdMtaCtdColvaSpec,
        evaluate_gregory_csa_threshold_mta_and_ctd_colva as value,
    };
    let mut s = GregoryCsaThresholdMtaCtdColvaSpec {
        time_grid: vec![1.],
        expected_mtm_profile: vec![100.],
        exposure_vol: 4.,
        mpor_years: 0.,
        csa_threshold: 0.,
        minimum_transfer_amount: 0.,
        independent_amount: 0.,
        hazard_rate: 0.02,
        lgd: 0.6,
        risk_free_rate: 0.,
        ccy1_collateral_spread: 0.01,
        ccy2_collateral_spread: 0.012,
        collateral_spread_vol: 0.,
    };
    let loss = 0.6 * -(-0.02_f64).exp_m1();
    for grid in [vec![1.], vec![0., 0.125, 0.5, 0.9, 1.]] {
        s.expected_mtm_profile = vec![100.; grid.len()];
        s.time_grid = grid;
        for threshold in [0., 20., 1000.] {
            s.csa_threshold = threshold;
            let r = value(&s);
            let retained = threshold.min(100.);
            assert!((r.uncollateralized_cva - 100. * loss).abs() < 1e-14);
            assert!((r.threshold_mta_collateralized_cva - retained * loss).abs() < 1e-14);
            assert!((r.csa_cva_reduction_benefit - (100. - retained) * loss).abs() < 1e-14);
            assert!((r.single_currency_colva - (100. - retained) * 0.01).abs() < 1e-14);
        }
    }
    // At zero threshold the only residual is the move during the margin period.
    s.csa_threshold = 0.;
    s.mpor_years = 0.25;
    let expected = 2. * loss / (2. * std::f64::consts::PI).sqrt();
    assert!((value(&s).threshold_mta_collateralized_cva - expected).abs() < 1e-14);
}

fn ctd_spec() -> ql_xva::BrigoPallaviciniCtdCollateralXvaSpec {
    ql_xva::BrigoPallaviciniCtdCollateralXvaSpec {
        notional_mtm: 1.0,
        maturity: 1.0,
        num_steps: 2,
        base_ois_rate: 1000.0,
        csa_spread_ccy1: 0.01,
        csa_spread_ccy2: 0.02,
        csa_spread_ccy3: 0.03,
        csa_mean_reversion: 0.1,
        csa_vol_ccy1: 0.02,
        csa_vol_ccy2: 0.02,
        csa_vol_ccy3: 0.02,
        csa_correlation: 0.3,
        cpty_hazard_rate: 0.01,
        cpty_lgd: 0.6,
        own_hazard_rate: 0.01,
        own_lgd: 0.6,
        exposure_volatility: 0.1,
    }
}

#[test]
fn ctd_discount_and_first_order_closeout_match_normal_moments() {
    use ql_xva::*;
    let s = BrigoPallaviciniCtdCollateralXvaSpec {
        base_ois_rate: 0.02,
        ..ctd_spec()
    };
    let mut deterministic = s;
    deterministic.csa_spread_ccy2 = s.csa_spread_ccy1;
    deterministic.csa_spread_ccy3 = s.csa_spread_ccy1;
    deterministic.csa_vol_ccy1 = 0.;
    deterministic.csa_vol_ccy2 = 0.;
    deterministic.csa_vol_ccy3 = 0.;
    let same =
        try_compute_brigo_pallavicini_ctd_collateral_and_closeout_xva(&deterministic).unwrap();
    let expected = (-(s.base_ois_rate + s.csa_spread_ccy1) * s.maturity).exp();
    assert!((same.single_ccy1_discount_factor - expected).abs() < 1e-15);
    assert!((same.ctd_stochastic_csa_discount_factor - expected).abs() < 1e-15);
    assert_eq!(same.ctd_collateral_switch_option_value, 0.);
    assert_eq!(same.effective_ctd_spread_pickup_bps, 0.);
    let almost_common = BrigoPallaviciniCtdCollateralXvaSpec {
        csa_vol_ccy1: 0.02,
        csa_vol_ccy2: 0.02,
        csa_vol_ccy3: 0.02,
        csa_correlation: 0.9995,
        ..deterministic
    };
    let near =
        try_compute_brigo_pallavicini_ctd_collateral_and_closeout_xva(&almost_common).unwrap();
    assert!(near.ctd_collateral_switch_option_value > 0.);

    // With only one random spread and no mean reversion the expected
    // maximum at each midpoint is spread + volatility * sqrt(t / (2 pi)).
    deterministic.csa_mean_reversion = 0.;
    deterministic.csa_vol_ccy3 = 0.02;
    deterministic.exposure_volatility = 0.;
    let one =
        try_compute_brigo_pallavicini_ctd_collateral_and_closeout_xva(&deterministic).unwrap();
    let delta = |t: f64| 0.02 * (t / (2. * std::f64::consts::PI)).sqrt();
    let pickup = (delta(0.25) + delta(0.75)) / 2.;
    assert!((one.effective_ctd_spread_pickup_bps - pickup * 1e4).abs() < 1e-11);
    let survival_discount = |t: f64, integrated_delta: f64| (-0.05 * t - integrated_delta).exp();
    let cva = 0.003
        * (survival_discount(0.25, 0.25 * delta(0.25))
            + survival_discount(0.75, 0.5 * delta(0.25) + 0.25 * delta(0.75)));
    assert!((one.risk_free_closeout_bcva - cva).abs() < 1e-15);
    deterministic.cpty_hazard_rate = 1e-10;
    deterministic.own_hazard_rate = 0.;
    let small =
        try_compute_brigo_pallavicini_ctd_collateral_and_closeout_xva(&deterministic).unwrap();
    // At vanishing hazard, replacement changes exposure only at the next order.
    assert!((small.risk_free_closeout_bcva - small.replacement_cost_closeout_bcva).abs() < 1e-20);
    deterministic.notional_mtm = 0.;
    assert_eq!(
        try_compute_brigo_pallavicini_ctd_collateral_and_closeout_xva(&deterministic)
            .unwrap()
            .risk_free_closeout_bcva,
        0.
    );
}

fn one_step_ctd<T: Real>(mark: T) -> ql_xva::BrigoPallaviciniCtdCollateralXvaSpec<T> {
    let c = T::from_f64;
    ql_xva::BrigoPallaviciniCtdCollateralXvaSpec {
        notional_mtm: mark,
        maturity: c(1.),
        base_ois_rate: c(0.),
        num_steps: 1,
        csa_spread_ccy1: c(0.),
        csa_spread_ccy2: c(0.),
        csa_spread_ccy3: c(0.),
        csa_mean_reversion: c(0.),
        csa_vol_ccy1: c(0.),
        csa_vol_ccy2: c(0.),
        csa_vol_ccy3: c(0.),
        csa_correlation: c(0.),
        exposure_volatility: c(0.),
        cpty_hazard_rate: c(2.),
        cpty_lgd: c(1.),
        own_hazard_rate: c(0.),
        own_lgd: c(1.),
    }
}

#[test]
fn ctd_replacement_cost_solves_the_implicit_midpoint_loss() {
    use ql_ad::Dual2;
    use ql_xva::try_compute_brigo_pallavicini_ctd_collateral_and_closeout_xva as value;
    let mut s = one_step_ctd(1.);
    let k = 2. * (-1_f64).exp();
    for sign in [1., -1.] {
        let r = value(&s).unwrap();
        assert!((r.risk_free_closeout_bcva - sign * k).abs() < 1e-15);
        assert!((r.replacement_cost_closeout_bcva - sign * k / (1. + k)).abs() < 1e-15);
        s.notional_mtm = -s.notional_mtm;
        std::mem::swap(&mut s.cpty_hazard_rate, &mut s.own_hazard_rate);
    }

    // Unit midpoint standard deviation. Differentiate theta = k E[(1 - theta + Z)+].
    for half_discount in [(-1_f64).exp(), 500.] {
        let mut s = one_step_ctd(Dual2::<1>::variable(1., 0));
        s.exposure_volatility = Dual2::from_value(std::f64::consts::SQRT_2);
        s.base_ois_rate = Dual2::from_value(-2. * (half_discount.ln() + 1.));
        let theta = value(&s).unwrap().replacement_cost_closeout_bcva;
        let x = 1. - theta.val;
        let k = 2. * half_discount;
        let p = k * x.norm_cdf();
        let density = k * x.norm_pdf();
        assert!((theta.val - (x * p + density)).abs() < 1e-12);
        assert!((theta.d1[0] - p / (1. + p)).abs() < 1e-12);
        assert!((theta.d2[0][0] - density / (1. + p).powi(3)).abs() < 1e-12);
    }
}

#[test]
fn ctd_closeout_preserves_the_sign_and_scale_of_one_sided_normal_losses() {
    use ql_ad::Dual;
    use ql_xva::try_compute_brigo_pallavicini_ctd_collateral_and_closeout_xva as value;

    // One midpoint with hazard weight 2/e. Evaluate phi(z) - z Phi(-z)
    // using the alternating Mills expansion before scaling by the width.
    let scale = Dual::<1>::variable(1., 0) * 2_f64.powi(900);
    for (z, premium) in [
        (16., 2.4642598226060262e212),
        (38.4, 1.0677316696099095e-53),
        (39., 8.525195396179623e-64),
    ] {
        for sign in [1., -1.] {
            let mut s = one_step_ctd(scale * (-sign * z));
            s.exposure_volatility = scale * std::f64::consts::SQRT_2;
            if sign < 0. {
                std::mem::swap(&mut s.cpty_hazard_rate, &mut s.own_hazard_rate);
            }
            let r = value(&s).unwrap();
            // The replacement shift is smaller than one ulp of the mark.
            for loss in [r.risk_free_closeout_bcva, r.replacement_cost_closeout_bcva] {
                assert!((loss.val / (sign * premium) - 1.).abs() < 5e-12, "{loss:?}");
                assert!(
                    (loss.d[0] / (sign * premium) - 1.).abs() < 5e-12,
                    "{loss:?}"
                );
            }
        }
    }
}

#[test]
fn ctd_replacement_cost_lifts_fourth_order_nested_derivatives() {
    use ql_ad::{Dual2, Jet1};
    use ql_xva::try_compute_brigo_pallavicini_ctd_collateral_and_closeout_xva as value;

    type J3 = Jet1<Dual2<1>>;
    type J4 = Jet1<J3>;
    let mark = J4::variable(J3::variable(Dual2::variable(1.0, 0)));
    let mut s = one_step_ctd(mark);
    s.exposure_volatility = J4::from_f64(std::f64::consts::SQRT_2);
    let theta = value(&s).unwrap().replacement_cost_closeout_bcva;

    let k = 2.0 * (-1.0_f64).exp();
    let x = 1.0 - theta.v.v.val;
    let p = k * x.norm_cdf();
    let d = k * x.norm_pdf();
    let u = 1.0 + p;
    let d1 = p / u;
    let d2 = d / u.powi(3);
    let d3 = -d * (x * u + 3.0 * d) / u.powi(5);
    let d4 = d * ((x * x - 1.0) * u * u + 10.0 * x * d * u + 15.0 * d * d) / u.powi(7);

    assert!((theta.v.v.val - (x * p + d)).abs() < 1e-12);
    assert!((theta.dv.v.val - d1).abs() < 1e-12);
    assert!((theta.dv.v.d1[0] - d2).abs() < 1e-12);
    assert!(
        (theta.dv.v.d2[0][0] - d3).abs() < 1e-11,
        "d3: {} vs {d3}",
        theta.dv.v.d2[0][0]
    );
    assert!(
        (theta.dv.dv.d2[0][0] - d4).abs() < 1e-11,
        "d4: {} vs {d4}",
        theta.dv.dv.d2[0][0]
    );
}

#[test]
fn checked_ctd_rejects_an_oversized_discount_grid_and_restores_the_tape() {
    use ql_ad::TapeScope;
    use ql_xva::{
        SaCvaErrorV16, try_compute_brigo_pallavicini_ctd_collateral_and_closeout_xva as value,
    };
    let _guard = TapeScope::guard();
    let mut s = one_step_ctd(TapeScope::with_active(|t| t.input(1.)));
    s.maturity = TapeScope::with_active(|t| t.input(1.));
    s.num_steps = usize::MAX;
    let before = TapeScope::with_active(|t| t.len());
    assert_eq!(value(&s), Err(SaCvaErrorV16::InvalidDimension));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}

#[test]
fn redundant_deterministic_currencies_leave_normal_switch_option_unchanged() {
    use ql_ad::Dual2;
    use ql_xva::{
        MultiCurrencyCsaSpec, compute_multicurrency_ctd_colva,
        try_compute_brigo_pallavicini_ctd_collateral_and_closeout_xva,
    };
    let c = Dual2::<1>::from_value;
    for i in 0..3 {
        let mut vols = [c(0.); 3];
        vols[i] = Dual2::variable(0.02, 0);
        let mut s = one_step_ctd(c(1.));
        [s.csa_spread_ccy1, s.csa_spread_ccy2, s.csa_spread_ccy3] = [c(0.01); 3];
        [s.csa_vol_ccy1, s.csa_vol_ccy2, s.csa_vol_ccy3] = vols;
        let pickup = try_compute_brigo_pallavicini_ctd_collateral_and_closeout_xva(&s)
            .unwrap()
            .effective_ctd_spread_pickup_bps;
        let switch = compute_multicurrency_ctd_colva(&MultiCurrencyCsaSpec {
            eligible_currency_spreads: vec![c(0.01); 3],
            spread_vols: vols.to_vec(),
            cross_currency_corr: c(0.),
            collateral_balance_profile: vec![c(100.)],
            payment_times: vec![1.],
        })
        .switch_option_colva;
        // max(X, c, c) = max(X, c) for every path.
        for (price, scale) in [(pickup, 1e4 * 0.5_f64.sqrt()), (switch, 100.)] {
            let slope = scale / std::f64::consts::TAU.sqrt();
            assert!((price.val - 0.02 * slope).abs() < 1e-12);
            assert!((price.d1[0] - slope).abs() < 1e-11);
            assert!(price.d2[0][0].abs() < 1e-11);
        }
    }
}

#[test]
fn three_currency_switch_is_independent_of_quotation_order() {
    use ql_ad::Dual2;
    use ql_xva::{MultiCurrencyCsaSpec, compute_multicurrency_ctd_colva};
    type D = Dual2<3>;
    let value = |m: [D; 3], v: [D; 3], rho: f64| {
        compute_multicurrency_ctd_colva(&MultiCurrencyCsaSpec {
            eligible_currency_spreads: m.to_vec(),
            spread_vols: v.to_vec(),
            cross_currency_corr: D::from_value(rho),
            collateral_balance_profile: vec![D::from_value(1.)],
            payment_times: vec![1.],
        })
        .total_ctd_colva
    };
    let means = [
        D::variable(0.01, 0),
        D::variable(0.02, 1),
        D::variable(0.015, 2),
    ];
    let vols = [0.02, 0.01, 0.008].map(D::from_value);
    // Independent one-dimensional quadrature of max(0, X1-X3, X2-X3)
    // conditional on X1-X3, plus the mean of X3.
    for (rho, expected) in [
        (-0.5, 0.028581987102210542),
        (0., 0.026593448991670272),
        (0.35, 0.024963584576982587),
        (0.995, 0.020865801860401524),
        (1., 0.020_837_162_980_235_12),
    ] {
        let base = value(means, vols, rho);
        for perm in [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ] {
            let quote = value(perm.map(|i| means[i]), perm.map(|i| vols[i]), rho);
            assert!(
                (quote.val - expected).abs() < 5e-15,
                "{rho} {perm:?} {quote:?}"
            );
            assert!((quote.d1.iter().sum::<f64>() - 1.).abs() < 1e-13);
            for i in 0..3 {
                assert!((quote.d1[i] - base.d1[i]).abs() < 1e-13);
                for j in 0..3 {
                    assert!((quote.d2[i][j] - base.d2[i][j]).abs() < 1e-10);
                }
            }
        }
    }

    // By symmetry each of three iid normals wins with probability 1/3.
    let iid = value(means.map(|x| x - x.val), [D::from_value(0.02); 3], 0.);
    let ref_mean = 0.03 / std::f64::consts::PI.sqrt();
    assert!((iid.val - ref_mean).abs() < 1e-15);
    for p in iid.d1 {
        assert!((p - 1. / 3.).abs() < 1e-13);
    }
    let common = value(
        [D::from_value(0.); 3],
        [0.02, 0.01, 0.01].map(D::from_value),
        1.,
    );
    assert!((common.val - 0.01 / std::f64::consts::TAU.sqrt()).abs() < 1e-15);
}

#[test]
fn currency_switch_retains_small_differences_and_heterogeneous_volatilities() {
    use ql_xva::{MultiCurrencyCsaSpec, compute_multicurrency_ctd_colva};
    let value = |m: &[f64], v: &[f64], rho: f64| {
        compute_multicurrency_ctd_colva(&MultiCurrencyCsaSpec {
            eligible_currency_spreads: m.to_vec(),
            spread_vols: v.to_vec(),
            cross_currency_corr: rho,
            payment_times: vec![1.],
            collateral_balance_profile: vec![1.],
        })
        .total_ctd_colva
    };
    let rho = 1_f64.next_down();
    for vol in [0.02, 0.1, 1e-201, 1e158] {
        let pair = vol * ((1. - rho) / std::f64::consts::PI).sqrt();
        for n in [2, 3] {
            let quote = value(&[0.; 3][..n], &[vol; 3][..n], rho);
            assert!((quote / pair - n as f64 / 2.).abs() < 1e-13);
        }
    }
    // Two vanishing volatilities leave a single normal with a fixed floor.
    let m = [0.01, 0.02, 0.016];
    let floor = value(&m, &[0., 0., 0.01], 0.25);
    for tiny in [1e-10, 1e-160, 1e-201, 1e-312] {
        let quote = value(&m, &[tiny, tiny, 0.01], 0.25);
        assert!(
            (quote - floor).abs() <= tiny + 1e-15,
            "{tiny} {quote} {floor}"
        );
    }
}

#[test]
fn multicurrency_ctd_agrees_with_deterministic_and_two_normal_limits() {
    use ql_xva::{MultiCurrencyCsaSpec, compute_multicurrency_ctd_colva as value};
    let mut s = MultiCurrencyCsaSpec {
        eligible_currency_spreads: vec![0.01; 2],
        spread_vols: vec![0.; 2],
        cross_currency_corr: 0.,
        collateral_balance_profile: vec![100.],
        payment_times: vec![1.],
    };
    let r = value(&s);
    assert_eq!(r.intrinsic_ctd_colva, 1.);
    assert_eq!(r.switch_option_colva, 0.);
    s.spread_vols.fill(0.02);
    for rho in [-1., 0., 0.9995, 1.] {
        s.cross_currency_corr = rho;
        let option = 0.02 * ((1. - rho) / std::f64::consts::PI).sqrt();
        let r = value(&s);
        assert!((r.switch_option_colva - 100. * option).abs() < 1e-13);
        assert!((r.effective_ctd_spread - 0.01 - option).abs() < 1e-15);
    }
    for balance in [1e-18, -100.] {
        s.collateral_balance_profile[0] = balance;
        assert!((value(&s).effective_ctd_spread - 0.01).abs() < 1e-15);
    }
}

#[test]
fn w16_ctd_spread_survives_discount_underflow_zero_time() {
    use ql_ad::Dual2;
    use ql_xva::*;
    let mut s = ctd_spec();
    let r = try_compute_brigo_pallavicini_ctd_collateral_and_closeout_xva(&s).unwrap();
    assert_eq!(r.single_ccy1_discount_factor, 0.0);
    assert!(r.effective_ctd_spread_pickup_bps > 0.0);
    s.base_ois_rate = 0.02;
    assert_eq!(
        try_compute_brigo_pallavicini_ctd_collateral_and_closeout_xva(&s)
            .unwrap()
            .effective_ctd_spread_pickup_bps,
        r.effective_ctd_spread_pickup_bps
    );
    s.maturity = 0.0;
    assert_eq!(
        try_compute_brigo_pallavicini_ctd_collateral_and_closeout_xva(&s)
            .unwrap()
            .effective_ctd_spread_pickup_bps,
        0.0
    );
    let z = Dual2::<1>::variable(0.0, 0);
    let sd = BrigoPallaviciniCtdCollateralXvaSpec {
        notional_mtm: Dual2::from_value(1.0),
        maturity: z,
        num_steps: 2,
        base_ois_rate: Dual2::from_value(0.02),
        csa_spread_ccy1: z,
        csa_spread_ccy2: z,
        csa_spread_ccy3: z,
        csa_mean_reversion: z,
        csa_vol_ccy1: z,
        csa_vol_ccy2: z,
        csa_vol_ccy3: z,
        csa_correlation: z,
        cpty_hazard_rate: z,
        cpty_lgd: z,
        own_hazard_rate: z,
        own_lgd: z,
        exposure_volatility: z,
    };
    assert!(
        try_compute_brigo_pallavicini_ctd_collateral_and_closeout_xva(&sd)
            .unwrap()
            .risk_free_closeout_bcva
            .all_lanes_finite()
    );
}

#[test]
fn w16_sma_exact_floor_contacts_and_near_old_switch() {
    use ql_ad::Dual2;
    use ql_xva::*;
    let c = Dual2::<1>::from_value;
    let mut s = BcbsD424OutputFloorAndSmaOpRiskSpec {
        irb_credit_rwa: c(1.0),
        ima_market_rwa: c(0.0),
        standardized_credit_rwa: c(1.0),
        standardized_market_rwa: c(0.0),
        standardized_cva_rwa: c(0.0),
        output_floor_multiplier: c(1.0),
        interest_lease_dividend_component: c(1.0),
        services_component: c(0.0),
        financial_component: c(0.0),
        average_annual_operational_loss: c(0.01),
        cet1_capital: c(0.1),
        at1_and_tier2_capital: c(0.0),
        eligible_tlac_senior_debt: c(0.0),
    };
    for d in [-0.000100001, -0.000099999, 0.000099999, 0.000100001] {
        s.interest_lease_dividend_component = Dual2::variable(1.0 + d, 0);
        let r = try_evaluate_bcbs_d424_output_floor_and_sma_op_risk(&s).unwrap();
        let expected = if d < 0.0 {
            (1.0 + d) * 0.12
        } else {
            0.12 + d * 0.15
        };
        assert!((r.report.business_indicator_component_bic.val - expected).abs() < 1e-15);
        assert_eq!(
            r.report.business_indicator_component_bic.d1[0],
            if d < 0.0 { 0.12 } else { 0.15 }
        );
        assert_eq!(r.report.output_floor_rwa_add_on.val, 0.0);
        assert!(r.non_differentiable);
    }
}

fn green_irb<T: Real>(pd: T, lgd: f64, maturity: f64) -> ql_xva::GreenSaCcrLifetimeKvaMvaSpec<T> {
    use ql_xva::*;
    let c = T::from_f64;
    GreenSaCcrLifetimeKvaMvaSpec {
        time_grid: vec![0.0, 0.5],
        trade_notional: c(100.0),
        trade_maturity: maturity,
        initial_mtm: c(1.0),
        mtm_volatility: c(0.1),
        collateral_threshold: c(0.0),
        initial_margin_ratio: c(0.01),
        counterparty_pd: pd,
        counterparty_lgd: c(lgd),
        cva_risk_weight: c(0.05),
        capital_ratio_requirement: c(0.08),
        hurdle_rate_gamma_k: c(0.1),
        funding_spread_sf: c(0.01),
        mva_spread_sm: c(0.01),
        risk_free_rate: c(0.02),
    }
}

#[test]
fn w16_pd_open_boundary_and_poison() {
    use ql_ad::Dual2;
    use ql_xva::*;
    let c = Dual2::<1>::from_value;
    let mut s = green_irb(c(0.), 0.6, 1.);
    for pd in [0.0, 1.0] {
        s.counterparty_pd = c(pd);
        assert_eq!(
            try_compute_green_saccr_lifetime_kva_mva(&s).unwrap_err(),
            GreenSaCcrLifetimeKvaMvaError::InvalidProbability
        );
    }
    s.counterparty_pd = c(0.01);
    assert!(try_compute_green_saccr_lifetime_kva_mva(&s).is_ok());
    s.counterparty_pd.d2[0][0] = f64::NAN;
    assert!(try_compute_green_saccr_lifetime_kva_mva(&s).is_err());
}

#[test]
fn cre31_green_uses_resolved_pd_lgd_and_the_current_maturity_adjustment() {
    use common::{Jet1dExpect, assert_jet2_and_tape_parity_1d, assert_rel_close};
    use ql_xva::*;
    fn k<T: Real>(pd: T, maturity: f64) -> T {
        let r = try_compute_green_saccr_lifetime_kva_mva(&green_irb(pd, 0.45, maturity)).unwrap();
        // The capital ratio is 8%, so capital / EAD is K.
        r.k_ccr_profile[0] / r.ead_profile[0]
    }
    // Independent 95-decimal evaluation of CRE31.5 with inverse erf.
    let (value, _) = assert_jet2_and_tape_parity_1d(
        0.01,
        Jet1dExpect::RelClose {
            d1: 2.6810649155915733,
            d2: -286.3886124984468,
            tol: 5e-14,
        },
        (
            |pd| k(pd, 3.),
            |pd| k(pd, 3.),
            |pd| k(pd, 3.),
            |pd| k(pd, 3.),
        ),
    );
    assert_rel_close(value, 0.07893035304971077, 3e-14);
    assert_rel_close(k(1_f64.next_down(), 3.), 5.139381260814661e-17, 5e-14);
    assert_rel_close(k(1e-12, 1.), 5.3808483677487685e-11, 5e-14);
    let zero = try_compute_green_saccr_lifetime_kva_mva(&green_irb(0.01, 0., 3.)).unwrap();
    assert_eq!(zero.k_ccr_profile, [0., 0.]);
    // The denominator of the multi-year maturity adjustment is negative.
    assert!(try_compute_green_saccr_lifetime_kva_mva(&green_irb(1e-12, 0.45, 3.)).is_err());
}

#[test]
fn green_deterministic_exposure_has_the_exact_short_swap_limit() {
    use ql_xva::*;
    let mut s = green_irb(0.01, 0.45, 0.75);
    s.initial_mtm = 0.;
    s.mtm_volatility = 0.;
    for amount in [0., 1e-12, 1., 1e18] {
        s.trade_notional = amount;
        s.collateral_threshold = 1e-3 * amount;
        let r = try_compute_green_saccr_lifetime_kva_mva(&s).unwrap();
        for (&ead, t) in r.ead_profile.iter().zip([0., 0.5]) {
            let tau: f64 = 0.75 - t;
            let addon = 0.005 * tau.sqrt() * -(-0.05 * tau).exp_m1() / 0.05;
            let expected = 1.4 * amount * addon * (0.05 + 0.95 * (-1e-3 / (1.9 * addon)).exp());
            assert!(
                (ead - expected).abs() <= 2e-14 * expected,
                "{ead} vs {expected}"
            );
        }
    }
}

#[test]
fn green_hedges_use_linked_net_exposures_and_actual_capital_charges() {
    use ql_xva::*;
    let annuity = -(-0.15_f64).exp_m1() / 0.05;
    let mapping = [GreenCvaHedgeMappingV16 {
        counterparty_index: 0,
        reference_risk_weight: 0.02,
        eligible: true,
    }];
    for scale in [1e-200, 1., 1e200] {
        let s = GreenFrtbCvaHedgeCapitalSpec {
            counterparty_sacr_eads: vec![140. * scale],
            counterparty_effective_maturities: vec![3.],
            counterparty_risk_weights: vec![0.02],
            single_name_hedge_notionals: vec![100. * scale],
            single_name_hedge_maturities: vec![3.],
            hedge_reference_correlations_rhc: vec![1.],
            index_hedge_notional: 0.,
            index_hedge_maturity: 1.,
            index_risk_weight: 0.01,
            sa_cva_spread_deltas: vec![3. * scale, -4. * scale],
            sa_cva_vega_sensitivities: vec![scale],
            hurdle_rate_gamma_k: 0.12,
            hedge_margin_funding_spread: 0.01,
            discount_rate: 0.03,
        };
        // At three times the perfect hedge, risk doubles and savings turn negative.
        for multiple in [0., 1., 3.] {
            let mut s = s.clone();
            s.single_name_hedge_notionals[0] *= multiple;
            let r = evaluate_green_frtb_cva_hedge_relief_and_kva(&s);
            let checked = try_evaluate_green_frtb_cva_hedge_relief_and_kva(&s, &mapping).unwrap();
            assert_eq!(r, checked.report);
            let kr = 2. * annuity;
            let kh = kr * (1. - multiple).abs();
            let full = 0.65 * (0.25 * kr + 0.75 * kh);
            let unhedged = 0.65 * kr * 4.;
            for (x, expected) in [
                (r.ba_cva_k_reduced_unhedged, kr),
                (r.ba_cva_k_hedged, kh),
                (r.ba_cva_total_capital_charge, full),
                (r.sa_cva_total_capital_charge, 6.),
                (r.unhedged_lifetime_kva, unhedged),
                (r.hedged_lifetime_kva, full * 4.),
                (r.net_kva_savings_after_hedge_mva, unhedged - full * 4.),
            ] {
                assert!(
                    (x / scale - expected).abs() < 5e-14,
                    "{x} vs {expected} at {scale}"
                );
            }
        }
    }
}

#[test]
fn capital_discounts_before_normalising_large_costs_or_summing_maturities() {
    use ql_xva::*;
    for (mu, expected) in [(0., 2.), (1e308, 1.)] {
        let q =
            evaluate_gregory_saccr_kva_regulatory_capital(&GregorySaccrKvaRegulatoryCapitalSpec {
                initial_sa_ccr_ead0: 1e308,
                counterparty_risk_weight_rw: 1.,
                pillar_1_capital_ratio_k: 1.,
                cva_capital_add_on_multiplier: 0.,
                shareholder_hurdle_rate_hk: 2.,
                risk_free_discount_rate_r: 1e308,
                exposure_amortization_decay_mu: mu,
                portfolio_maturity_years_t: 1.,
            });
        common::assert_rel_close(q.lifetime_capital_valuation_adjustment_kva, expected, 1e-14);
    }
    let capital = try_compute_ba_cva_capital(&BaCvaPortfolioSpec {
        counterparties: vec![
            BaCvaCounterpartySpec {
                risk_weight: 0.02,
                effective_maturity: 1e308,
                ead: 10.,
                single_name_hedges: vec![],
            };
            2
        ],
        index_hedges: vec![],
        hurdle_rate: 0.1,
        risk_free_rate: 0.01,
    })
    .unwrap()
    .report;
    // The discounted maturity tends to 1/5% on both names.
    common::assert_rel_close(
        capital.kva_charge,
        capital.capital_charge * 0.09 / 0.05,
        1e-14,
    );
}

#[test]
fn gregory_kva_integrates_signed_discount_and_actual_capital_inputs() {
    use ql_ad::Dual2;
    use ql_xva::*;
    let v = Dual2::<1>::from_value;
    let mut s = GregorySaccrKvaRegulatoryCapitalSpec {
        initial_sa_ccr_ead0: v(150.),
        counterparty_risk_weight_rw: v(0.75),
        pillar_1_capital_ratio_k: v(0.05),
        cva_capital_add_on_multiplier: v(0.35),
        shareholder_hurdle_rate_hk: v(0.005),
        risk_free_discount_rate_r: Dual2::variable(-0.02, 0),
        exposure_amortization_decay_mu: v(0.02),
        portfolio_maturity_years_t: v(0.125),
    };
    let r = evaluate_gregory_saccr_kva_regulatory_capital(&s);
    let t = 0.125_f64;
    let ann = r.effective_capital_annuity_factor;
    assert_eq!(ann.val, t);
    assert_eq!(ann.d1[0], -t * t / 2.);
    assert_eq!(ann.d2[0][0], t.powi(3) / 3.);
    let cost = 0.75 * 0.05 * 1.35 * 0.005;
    assert!((r.lifetime_capital_valuation_adjustment_kva.val - 150. * cost * t).abs() < 1e-17);
    assert!((r.kva_running_spread_equivalent_bps.val - 1e4 * cost).abs() < 1e-14);
    assert_eq!(r.kva_running_spread_equivalent_bps.d1, [0.]);
    s.exposure_amortization_decay_mu = v(0.);
    let r = evaluate_gregory_saccr_kva_regulatory_capital(&s);
    let exact = (0.02 * t).exp_m1() / 0.02;
    assert!((r.effective_capital_annuity_factor.val - exact).abs() < 1e-16);
    let tail =
        evaluate_gregory_saccr_kva_regulatory_capital(&GregorySaccrKvaRegulatoryCapitalSpec {
            risk_free_discount_rate_r: Dual2::variable(-710., 0),
            portfolio_maturity_years_t: v(1.),
            ..s
        });
    let half = 355_f64.exp();
    let expected = 150. * cost * half / 710. * half;
    common::assert_rel_close(
        tail.lifetime_capital_valuation_adjustment_kva.val,
        expected,
        1e-14,
    );
    common::assert_rel_close(
        tail.lifetime_capital_valuation_adjustment_kva.d1[0],
        -expected * (1. - 1. / 710.),
        1e-14,
    );
    for zero in 0..5 {
        let mut s = s;
        *match zero {
            0 => &mut s.initial_sa_ccr_ead0,
            1 => &mut s.counterparty_risk_weight_rw,
            2 => &mut s.pillar_1_capital_ratio_k,
            3 => &mut s.shareholder_hurdle_rate_hk,
            _ => &mut s.portfolio_maturity_years_t,
        } = v(0.);
        let r = evaluate_gregory_saccr_kva_regulatory_capital(&s);
        assert_eq!(
            r.lifetime_capital_valuation_adjustment_kva.into_parts(),
            v(0.).into_parts()
        );
        assert_eq!(
            r.kva_running_spread_equivalent_bps.into_parts(),
            v(0.).into_parts()
        );
    }
}

#[test]
fn gregory_physical_swaption_agrees_with_explicit_netting_set() {
    use ql_xva::*;
    let swaption = |s, e, f, k, vol, c| {
        let r = evaluate_gregory_sa_ccr_regulatory_ead(&GregorySaCcrRegulatoryEadSpec {
            trade_notional_d: 1e6,
            current_mtm_value_v: 5.,
            posted_collateral_c: c,
            swap_start_years_s: s,
            swap_end_years_e: e,
            forward_rate_p: f,
            option_strike_k: k,
            supervisory_option_vol: vol,
            supervisory_factor_sf: 0.005,
        });
        let general = try_compute_sa_ccr_ead(&SaCcrNettingSet {
            trades: vec![SaCcrTrade {
                mtm: 5.,
                notional: 1e6,
                maturity: e,
                asset_class: SaCcrAssetClass::InterestRate {
                    ccy: "USD".into(),
                    start_time: s,
                    end_time: e,
                },
                is_long_primary: true,
                option_spec: Some(SaCcrOptionSpec {
                    underlying_price: f,
                    strike: k,
                    expiry: s,
                    supervisory_vol: vol,
                    shift: 0.,
                    is_call: true,
                    is_bought: true,
                }),
            }],
            collateral: c,
            is_margined: false,
            threshold: 0.,
            mta: 0.,
            nica: 0.,
            mpor_years: 0.,
        })
        .unwrap();
        assert_eq!(r.replacement_cost_rc, general.rc);
        for (x, y) in [
            (r.aggregate_addon, general.add_on_ir),
            (r.pfe_overcollateralization_multiplier, general.multiplier),
            (r.potential_future_exposure_pfe, general.pfe),
            (r.sa_ccr_exposure_at_default_ead, general.ead),
        ] {
            assert!((x - y).abs() <= 2e-14 * y, "{x} vs {y}");
        }
        r
    };
    let half_year = swaption(0.5, 5.5, 0.035, 0.035, 0.5, 5.);
    let sd = ((-0.025_f64).exp() - (-0.275_f64).exp()) / 0.05;
    common::assert_rel_close(
        half_year.aggregate_addon,
        5000. * sd * half_year.supervisory_option_delta,
        2e-14,
    );
    swaption(0.01, 0.20, 2e-5, 1e-5, 0.5, -12.);
    let immediate = swaption(0., 0.005, 0.02, 0.02, 0.5, 18.);
    assert_eq!(immediate.supervisory_option_delta, 0.5);
    common::assert_rel_close(immediate.aggregate_addon, 20., 2e-14);
    swaption(0.25, 0.75, 0.01, 0.02, 0., 20.);
}

#[test]
fn w16_strict_registry_weights_and_paired_units_follow_ids() {
    use ql_xva::*;
    let class = |id: &str, rw| {
        CheckedSensitivityImModel::new(
            vec![SensitivityImFactor {
                id: id.into(),
                risk_weight: rw,
                concentration_threshold: None,
            }],
            &[vec![1.0]],
        )
        .unwrap()
    };
    let cross = CheckedCrossClassImModel::new(
        [class("a", 1.0), class("b", 100.0), class("c", 1.0)],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    )
    .unwrap();
    let model = CheckedVegaCurvatureImModel {
        delta: cross.clone(),
        vega: Some(cross.clone()),
        curvature: Some(cross),
    };
    let registry = CheckedVegaCurvatureFactorRegistry {
        vega: ["a", "b", "c"]
            .into_iter()
            .map(|id| VegaFactorDescriptor {
                quote_id: id.into(),
                unit: VolQuoteUnit::DecimalNormal,
            })
            .collect(),
        curvature: vec![
            CurvatureFactorDescriptor {
                factor_ids: ["a".into(), "b".into()],
                units: [MarginShockUnit::SpotCurrency, MarginShockUnit::DecimalRate],
            },
            CurvatureFactorDescriptor {
                factor_ids: ["a".into(), "c".into()],
                units: [
                    MarginShockUnit::SpotCurrency,
                    MarginShockUnit::DecimalVolatility,
                ],
            },
            CurvatureFactorDescriptor {
                factor_ids: ["b".into(), "c".into()],
                units: [
                    MarginShockUnit::DecimalRate,
                    MarginShockUnit::DecimalVolatility,
                ],
            },
        ],
    };
    let slots = ["a".into(), "b".into(), "c".into()];
    let binding = model
        .clone()
        .bind_registry_v16(registry.clone(), &slots)
        .unwrap();
    let mut foreign = registry.clone();
    foreign.vega[0].quote_id = "foreign".into();
    assert!(model.clone().bind_registry_v16(foreign, &slots).is_err());
    let mut duplicate = registry.clone();
    duplicate.vega[1].quote_id = "a".into();
    assert!(model.bind_registry_v16(duplicate, &slots).is_err());
    let v = [("c", 0.0), ("b", 2.0), ("a", 1.0)].map(|(id, s)| NamedVolatilityQuoteSensitivity {
        quote_id: id.into(),
        unit: VolQuoteUnit::DecimalNormal,
        sensitivity: s,
        shock: 1.0,
    });
    let mut curv = registry
        .curvature
        .iter()
        .map(|d| NamedCurvatureMarginProxy {
            factor_ids: d.factor_ids.clone(),
            units: d.units,
            shocks: [0.1, 0.02],
            hessian: 1.0,
        })
        .collect::<Vec<_>>();
    let base = binding
        .evaluate_named(
            &[0.0; 3],
            Some(&v),
            Some(&curv),
            MarginDerivativeScope::FixedPrimitiveInputs,
        )
        .unwrap();
    assert!((base.vega.as_ref().unwrap().margin - 40001.0_f64.sqrt()).abs() < 1e-13);
    curv[0].factor_ids.swap(0, 1);
    assert!(matches!(
        binding.evaluate_named(
            &[0.0; 3],
            Some(&v),
            Some(&curv),
            MarginDerivativeScope::FixedPrimitiveInputs
        ),
        Err(VegaCurvatureRegistryError::MismatchedUnit)
    ));
    curv[0].units.swap(0, 1);
    curv[0].shocks.swap(0, 1);
    let reversed = binding
        .evaluate_named(
            &[0.0; 3],
            Some(&v),
            Some(&curv),
            MarginDerivativeScope::FixedPrimitiveInputs,
        )
        .unwrap();
    assert_eq!(reversed.total.to_bits(), base.total.to_bits());

    let check = |quotes: &[_], curvature: &[_]| {
        binding.evaluate_named(
            &[0.; 3],
            Some(quotes),
            Some(curvature),
            MarginDerivativeScope::FixedPrimitiveInputs,
        )
    };
    let mut repeated = v.clone();
    repeated[1] = repeated[0].clone();
    assert_eq!(
        check(&repeated, &curv).unwrap_err(),
        VegaCurvatureRegistryError::DuplicateFactor
    );
    repeated[2].quote_id = "foreign".into();
    assert_eq!(
        check(&repeated, &curv).unwrap_err(),
        VegaCurvatureRegistryError::UnknownFactor
    );
    assert_eq!(
        check(&repeated[..2], &curv).unwrap_err(),
        VegaCurvatureRegistryError::MissingFactor
    );

    // Reversing the pair must also preserve the value when an intermediate
    // product overflows but the complete ½ H Δ₁ Δ₂ is representable.
    curv[0].shocks = [1e-200, 1e200];
    curv[0].hessian = 1e150;
    let wide = check(&v, &curv).unwrap().curvature_margin_proxy.unwrap();
    assert!((wide.margin / 5e149 - 1.).abs() < 1e-14);
}

#[test]
fn w16_checked_euler_proxy_has_no_zero_vega_or_error_floor() {
    use ql_ad::Dual2;
    use ql_xva::*;
    let z = Dual2::<1>::variable(0.0, 0);
    let c = Dual2::from_value;
    let s = GregorySaCvaEulerNettingSpec {
        cva_delta_sensitivities: [z; 2],
        cva_hedge_sensitivities: [z; 2],
        delta_risk_weights: [c(1.0); 2],
        intra_bucket_corr_rho: c(0.4),
        cva_vega_sensitivity: z,
        vega_risk_weight: c(1.0),
        subportfolio_exposures: [z; 3],
        exposure_corr_3x3: [
            [c(1.0), c(0.0), c(0.0)],
            [c(0.0), c(1.0), c(0.0)],
            [c(0.0), c(0.0), c(1.0)],
        ],
        cpty_hazard_rate: c(0.01),
        cpty_lgd: c(0.6),
        horizon_years: c(1.0),
    };
    let r = try_evaluate_gregory_sa_cva_and_euler_netting_allocation(&s).unwrap();
    assert!(r.non_differentiable);
    assert_eq!(r.report.sa_cva_vega_capital.val, 0.0);
    assert_eq!(r.report.netting_set_euler_allocation_error.val, 0.0);
    assert!(r.report.total_sa_cva_capital.all_lanes_finite());

    // The positions are signed. Perfect correlation leaves the small middle
    // allocation after the first and last hedge cancel.
    let residual = 1e-20;
    let book = GregorySaCvaEulerNettingSpec {
        subportfolio_exposures: [c(1.), c(residual), c(-1.)],
        exposure_corr_3x3: [[c(1.); 3]; 3],
        ..s
    };
    let alpha = -0.6 * (-0.01_f64).exp_m1();
    for r in [
        try_evaluate_gregory_sa_cva_and_euler_netting_allocation(&book)
            .unwrap()
            .report,
        evaluate_gregory_sa_cva_and_euler_netting_allocation(&book),
    ] {
        assert!((r.standalone_cva_sum.val / alpha - 2.).abs() < 1e-14);
        assert!((r.netted_portfolio_cva.val / (alpha * residual) - 1.).abs() < 1e-14);
        for (allocation, weight) in r.euler_allocated_cva.iter().zip([1., residual, -1.]) {
            assert!((allocation.val / (alpha * weight) - 1.).abs() < 1e-14);
        }
    }
}

fn w16_proxy_norm<T: Real>(x: [T; 2], rho: T) -> T {
    use ql_xva::*;
    try_evaluate_gregory_sa_cva_and_euler_netting_allocation(&GregorySaCvaEulerNettingSpec {
        cva_delta_sensitivities: x,
        cva_hedge_sensitivities: [T::zero(); 2],
        delta_risk_weights: [T::one(); 2],
        intra_bucket_corr_rho: rho,
        cva_vega_sensitivity: T::zero(),
        vega_risk_weight: T::one(),
        subportfolio_exposures: [T::zero(); 3],
        exposure_corr_3x3: std::array::from_fn(|i| {
            std::array::from_fn(|j| T::from_f64(f64::from(i == j)))
        }),
        cpty_hazard_rate: T::from_f64(0.01),
        cpty_lgd: T::from_f64(0.6),
        horizon_years: T::one(),
    })
    .unwrap()
    .report
    .total_sa_cva_capital
}

fn w16_norm_close(x: f64, y: f64) {
    common::assert_rel_close(x, y, 2e-13);
}

#[test]
fn w16_proxy_correlation_seeds_preserve_primal_and_analytic_jets() {
    use ql_ad::Dual2;
    let s = 3.9e201;
    let root = 2.8_f64.sqrt();
    let mut scalar = 0.0;
    for seeded in [false, true] {
        let expect = if seeded {
            common::Jet1dExpect::RelClose {
                d1: s / root,
                d2: -s / root.powi(3),
                tol: 2e-13,
            }
        } else {
            common::Jet1dExpect::Unseeded
        };
        scalar = common::check_jet2_and_tape_parity_1d!(0.4, expect, |rho| w16_proxy_norm(
            [Real::from_f64(s); 2],
            rho
        ))
        .0;
    }
    let curved = w16_proxy_norm(
        [Dual2::<1>::from_value(s); 2],
        Dual2 {
            val: 0.4,
            d1: [0.0],
            d2: [[1.0]],
        },
    );
    assert_eq!(curved.val.to_bits(), scalar.to_bits());
    w16_norm_close(curved.d2[0][0], s / root);
    for s in [1e-200, s] {
        let out = w16_proxy_norm(
            [Dual2::<3>::variable(s, 0), Dual2::variable(s, 1)],
            Dual2::variable(0.4, 2),
        );
        assert_eq!(out.val.to_bits(), w16_proxy_norm([s; 2], 0.4).to_bits());
        for i in 0..2 {
            w16_norm_close(out.d1[i], 1.4 / root);
            w16_norm_close(out.d2[i][2], 0.5 / root);
            w16_norm_close(out.d2[2][i], 0.5 / root);
        }
        w16_norm_close(out.d2[0][1], -0.84 / root.powi(3) / s);
    }
}

#[test]
fn w16_norm_power_of_two_scaling_covers_binary64_range() {
    for s in [
        f64::from_bits(1),
        1e-310,
        f64::MIN_POSITIVE,
        3.41,
        3.9e201,
        f64::MAX,
    ] {
        for s in [s, -s] {
            let (scalar, _) = common::check_jet2_and_tape_parity_1d!(
                s,
                common::Jet1dExpect::Exact {
                    d1: s.signum(),
                    d2: 0.0,
                },
                |x| w16_proxy_norm([x, Real::zero()], Real::from_f64(0.4))
            );
            assert_eq!(scalar.to_bits(), s.abs().to_bits());
        }
    }
}

fn w16_simm_norm<T: Real>(x: [T; 2], threshold: f64, split: bool) -> T {
    let buckets = if split {
        x.into_iter()
            .map(|x| SimmBucket {
                sensitivities: vec![x],
                risk_weights: vec![1.0],
                concentration_threshold: threshold,
                intra_corr: vec![vec![1.0]],
            })
            .collect()
    } else {
        vec![SimmBucket {
            sensitivities: x.to_vec(),
            risk_weights: vec![1.0; 2],
            concentration_threshold: threshold,
            intra_corr: vec![vec![1.0, 0.4], vec![0.4, 1.0]],
        }]
    };
    ql_xva::try_compute_isda_simm(
        &buckets,
        &if split {
            vec![vec![1.0, 0.4], vec![0.4, 1.0]]
        } else {
            vec![vec![1.0]]
        },
    )
    .unwrap()
    .margin
}

#[test]
fn w16_simm_inner_outer_seed_parity_and_live_concentration_jets() {
    for split in [false, true] {
        let s = 3.9e201;
        for seeded in [false, true] {
            let expect = if seeded {
                common::Jet1dExpect::RelCloseZeroD2 {
                    d1: 2.8_f64.sqrt(),
                    tol: 2e-13,
                }
            } else {
                common::Jet1dExpect::Unseeded
            };
            common::check_jet2_and_tape_parity_1d!(s, expect, |x| {
                w16_simm_norm([x; 2], f64::MAX, split)
            });
        }
    }
    // SIMM's public matrix is f64; live correlations arise from concentration ratios.
    let t = 2.0_f64.powi(668);
    let q = 65.85_f64;
    let r = q.sqrt();
    let g = 24.2 / r;
    let h = (12.0 / r - 24.2 * 24.2 / (r * q)) * t;
    common::check_jet2_and_tape_parity_1d!(
        4.0,
        common::Jet1dExpect::RelClose {
            d1: g * t,
            d2: h,
            tol: 2e-13,
        },
        |x| w16_simm_norm([x * t, Real::from_f64(0.5 * t)], t, false)
    );
}

#[test]
fn w16_norm_dense_jet_dispatch_and_tiled_lifting() {
    use ql_ad::Dual2;
    use ql_xva::try_compute_isda_simm;
    fn bucket<T: Real>(sensitivities: Vec<T>) -> SimmBucket<T> {
        let n = sensitivities.len();
        SimmBucket {
            sensitivities,
            risk_weights: vec![1.0; n],
            concentration_threshold: 100.0,
            intra_corr: (0..n)
                .map(|i| (0..n).map(|j| f64::from(i == j)).collect())
                .collect(),
        }
    }
    for n in [9, 15, 16, 24, 40] {
        let root = (n as f64).sqrt();
        let sum = (n * (n + 1) / 2) as f64;
        let square_sum = (n * (n + 1) * (2 * n + 1) / 6) as f64;
        let expected_d1 = sum / root;
        let expected_d2 = (square_sum - sum * sum / n as f64) / root;
        let (scalar, _) = common::check_jet2_and_tape_parity_1d!(
            0.0,
            common::Jet1dExpect::RelClose {
                d1: expected_d1,
                d2: expected_d2,
                tol: 2e-13,
            },
            |x| {
                let b = bucket((0..n).map(|i| x * (i + 1) as f64 + 1.0).collect());
                try_compute_isda_simm(&[b], &[vec![1.0]]).unwrap().margin
            }
        );
        let wide_input = (0..n)
            .map(|i| {
                let mut x = Dual2::<24>::from_value(1.0);
                x.d1[0] = (i + 1) as f64;
                x
            })
            .collect();
        let wide = try_compute_isda_simm(&[bucket(wide_input)], &[vec![1.0]])
            .unwrap()
            .margin;
        assert_eq!(wide.val.to_bits(), scalar.to_bits());
        w16_norm_close(wide.d1[0], expected_d1);
        w16_norm_close(wide.d2[0][0], expected_d2);
    }
}

#[test]
fn w16_simm_concentration_jets_span_multiple_tiles() {
    fn margin<T: Real>(x: T) -> T {
        let n = 20;
        // Five concentrated and fifteen unconcentrated sensitivities, all active:
        // 20 values + 19 tangents + 170 live off-diagonal correlations exceed 128.
        let bucket = SimmBucket {
            sensitivities: (0..n)
                .map(|i| {
                    let base = if i < 15 {
                        0.5 + i as f64 / 32.0
                    } else {
                        4.0 + (i - 15) as f64 * 0.25
                    };
                    let direction = ((i + 1) as f64 / 20.0).powi(2);
                    x * direction + base
                })
                .collect(),
            risk_weights: vec![1.0; n],
            concentration_threshold: 2.0,
            intra_corr: (0..n)
                .map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.4 }).collect())
                .collect(),
        };
        ql_xva::try_compute_isda_simm(&[bucket], &[vec![1.0]])
            .unwrap()
            .margin
    }
    let (scalar, forward) = common::check_jet2_and_tape_parity_1d!(
        0.0,
        common::Jet1dExpect::SelfConsistent { tol: 2e-13 },
        |x| margin(x)
    );
    let step = 1e-3;
    let plus = margin(step);
    let minus = margin(-step);
    let fd_g = (plus - minus) / (2.0 * step);
    let fd_h = (plus - 2.0 * scalar + minus) / (step * step);
    assert!((fd_g - forward.d1[0]).abs() < 2e-7 * forward.d1[0].abs());
    assert!((fd_h - forward.d2[0][0]).abs() < 2e-6 * forward.d2[0][0].abs());
}

#[test]
fn supervisory_schedules_and_cva_discount_are_exact() {
    use ql_xva::sa_ccr_capital::{RegulatoryProfileV15, SaCcrAssetClassV15};

    let basel = RegulatoryProfileV15::BaselIII2023;
    for m in [1e-4_f64.next_down(), 1e-4_f64.next_up(), 1e-3, 10.] {
        let expected = -(-0.05 * m).exp_m1() / (0.05 * m);
        common::assert_rel_close(
            RegulatoryProfileV15::cva_maturity_discount_factor(m),
            expected,
            5e-16,
        );
    }
    let nfra = RegulatoryProfileV15::NfraOrder4_2023;
    assert_eq!(
        basel.supervisory_factor(SaCcrAssetClassV15::InterestRate, 0),
        0.005
    );
    assert_eq!(
        basel.supervisory_factor(SaCcrAssetClassV15::CreditSingleName, 0),
        0.0038
    );
    assert_eq!(
        basel.supervisory_factor(SaCcrAssetClassV15::CreditSingleName, 255),
        0.06
    );
    assert_eq!(
        nfra.supervisory_factor(SaCcrAssetClassV15::CreditSingleName, 255),
        0.01
    );
    assert_eq!(nfra.default_ig_corporate_ccr_rw(), 0.75);
    assert_eq!(basel.default_ig_corporate_ccr_rw(), 0.65);
    assert_eq!(basel.default_grade_a_bank_ccr_rw(), 0.30);
    assert_eq!(nfra.default_grade_a_bank_ccr_rw(), 0.40);
    assert_eq!(basel.default_ig_financial_cva_rw(), 0.05);
    assert_eq!(nfra.default_ig_financial_cva_rw(), 0.05);
    assert_eq!(basel.default_hy_corporate_cva_rw(), 0.030);
    assert_eq!(nfra.default_hy_corporate_cva_rw(), 0.035);
    assert_eq!(basel.effective_counterparty_rw_ccr(0.65), 0.65);
    assert_eq!(nfra.effective_counterparty_rw_ccr(0.65), 0.75);
    assert_eq!(nfra.effective_counterparty_rw_ccr(0.30), 0.40);
    assert_eq!(nfra.effective_counterparty_rw_ccr(0.75), 0.75);
    assert_eq!(nfra.effective_counterparty_rw_ccr(0.40), 0.40);
    assert_eq!(basel.effective_cva_bucket_risk_weight(0.005), 0.005);
    assert_eq!(nfra.effective_cva_bucket_risk_weight(0.005), 0.007);
    assert_eq!(nfra.effective_cva_bucket_risk_weight(0.020), 0.025);
    assert_eq!(nfra.effective_cva_bucket_risk_weight(0.030), 0.035);
    assert_eq!(nfra.effective_cva_bucket_risk_weight(0.0), 0.0);
    let m: f64 = 1e-5;
    let x: f64 = 0.05 * m;
    let expected = 1.0 - 0.025 * m + x * x / 6.0 - x.powi(3) / 24.0;
    assert_eq!(
        RegulatoryProfileV15::cva_maturity_discount_factor(m),
        expected
    );
    assert!(
        (RegulatoryProfileV15::cva_maturity_discount_factor(1.0)
            - (1.0 - (-0.05_f64).exp()) / 0.05)
            .abs()
            < 1e-15
    );
}

#[test]
fn products_keep_overflow_underflow_and_rounding_residuals_until_cancellation() {
    use ql_xva::simm::exact_dot;

    for order in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        let terms = [(1e308, 1e308), (1e-100, 1.0), (-1e308, 1e308)];
        assert_eq!(
            exact_dot(order.map(|i| terms[i])).to_bits(),
            1e-100_f64.to_bits()
        );
    }
    let tiny = f64::from_bits(1);
    assert_eq!(
        exact_dot([(tiny, 0.5), (tiny, 0.5)]).to_bits(),
        tiny.to_bits()
    );
    assert_eq!(
        exact_dot([(1.0 + f64::EPSILON, 1.0 - f64::EPSILON), (-1.0, 1.0)]),
        -f64::EPSILON.powi(2)
    );
}

fn lognormal_spec<S: Real>(
    [mean, pd, rho, sigma, lgd]: [S; 5],
) -> ql_xva::RosenSaundersWrongWayCvaSpec<S> {
    ql_xva::RosenSaundersWrongWayCvaSpec {
        baseline_unconditional_epe: mean,
        counterparty_default_probability: pd,
        credit_market_factor_correlation: rho,
        exposure_factor_volatility: sigma,
        counterparty_lgd: lgd,
    }
}

#[test]
fn lognormal_cva_threshold_limits_and_rare_defaults() {
    use common::assert_rel_close;
    let price = |p, rho, sigma| {
        lognormal_spec([0.01, p, rho, sigma, 0.5])
            .try_lognormal_cva()
            .unwrap()
    };
    // At perfect dependence and p=1/2, default truncates the lognormal
    // above (or below) its median. The two charges sum to the full loss.
    let high = price(0.5, 1., 1.);
    let low = price(0.5, -1., 1.);
    assert_rel_close(high.conditional_wrong_way_epe, 0.01682689492137086, 2e-15);
    assert_rel_close(
        high.copula_wrong_way_cva_bps + low.copula_wrong_way_cva_bps,
        50.,
        2e-15,
    );
    for r in [
        price(1., -1., 2.),
        price(0.065, 0., 1.),
        price(1e-300, -1., 0.),
    ] {
        assert_eq!(r.wrong_way_cva_multiplier, 1.);
        assert_eq!(r.copula_wrong_way_cva_bps, r.independence_cva_bps);
    }
    // The tilted probability alone rounds to zero. Both the ratio and
    // the charge are representable after applying the exposure scale.
    let tiny = lognormal_spec([1e100, 1e-300, -1., 2., 1.])
        .try_lognormal_cva()
        .unwrap();
    assert_rel_close(tiny.wrong_way_cva_multiplier, 8.50959628022465e-34, 3e-13);
    assert_rel_close(tiny.copula_wrong_way_cva_bps, 8.50959628022465e-230, 3e-13);
    let extreme = lognormal_spec([1e260, 0.5, -1., 40., 0.6])
        .try_lognormal_cva()
        .unwrap();
    assert_eq!(extreme.wrong_way_cva_multiplier, 0.);
    assert_rel_close(
        extreme.copula_wrong_way_cva_bps,
        2.19353612454878e-86,
        3e-13,
    );
}

#[test]
fn lognormal_cva_preserves_independence_greeks_and_saturated_pd_slope() {
    use ql_ad::Dual2;
    let c = Dual2::<2>::from_value;
    let r = lognormal_spec([
        c(0.01),
        Dual2::variable(0.5, 0),
        Dual2::variable(0., 1),
        c(1.),
        c(0.5),
    ])
    .try_lognormal_cva()
    .unwrap();
    let m = r.wrong_way_cva_multiplier;
    let half_normal = (2. / std::f64::consts::PI).sqrt();
    assert_eq!((m.d1[0], m.d2[0][0]), (0., 0.));
    common::assert_rel_close(m.d1[1], half_normal, 2e-15);
    common::assert_rel_close(m.d2[0][1], -2. * half_normal, 2e-15);
    // At q=0 the derivative exp(−39²/2) is only representable after scaling.
    let (_, g, _) = common::eval_tape_nd([1e260, 0.5, 1., 39., 0.6], |x| {
        lognormal_spec(x)
            .try_lognormal_cva()
            .unwrap()
            .copula_wrong_way_cva_bps
    });
    common::assert_rel_close(g[1], 3.14193910055437e-67, 2e-13);
}

#[test]
fn lognormal_cva_rejects_bad_lanes_and_rolls_back() {
    use ql_ad::{TapeScope, TapeVar};
    let input = [0.01, 0.05, 0.3, 0.4, 0.6];
    for (i, bad) in [-1., 0., 1.01, -0.1, 1.01].into_iter().enumerate() {
        let mut row = input;
        row[i] = bad;
        assert!(lognormal_spec(row).try_lognormal_cva().is_err());
        let mut row = input.map(Dual::<1>::from_value);
        row[i].d[0] = f64::NAN;
        assert!(lognormal_spec(row).try_lognormal_cva().is_err());
    }
    let guard = TapeScope::guard_with_hessian();
    let mut row = input.map(TapeVar::from_f64);
    row[0] = TapeScope::with_active(|t| t.input(f64::MAX));
    let before = TapeScope::with_active(|t| t.len());
    assert!(lognormal_spec(row).try_lognormal_cva().is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    guard.stop().unwrap().clear();
}

#[test]
fn lognormal_cva_profile_matches_pathwise_cva_and_extremal_couplings() {
    use ql_xva::{
        DynamicCreditXvaCalculator, DynamicCreditXvaConfig, DynamicCreditXvaInput,
        LognormalCvaPoint, try_lognormal_cva_profile,
    };
    let points =
        [(0.75, 1.), (0.5, 0.75), (0.5, 0.625), (0.25, 0.5)].map(|(survival, discount_factor)| {
            LognormalCvaPoint {
                survival,
                epe: 0.04,
                log_std_dev: 0.5,
                discount_factor,
            }
        });
    let dfs = points.map(|p| p.discount_factor);
    let calc = DynamicCreditXvaCalculator::new(DynamicCreditXvaConfig {
        bilateral: false,
        cpty_lgd: 0.6,
        ..Default::default()
    })
    .unwrap();
    // Exact conditional means of exp(0.5 X - 0.125) in ascending X quartiles.
    // Discounted exposure falls over time, so opposite default orders attain both bounds.
    let factors = [
        0.4803978301267795,
        0.753752324777168,
        1.042888674368466,
        1.7229611707275865,
    ];
    let mut exposure = NpvCube::try_new(1, vec![1., 2., 3., 4.], 4).unwrap();
    let mut survival = exposure.clone();
    for rho in [-1., 1.] {
        for (i, p) in points.iter().enumerate() {
            for (j, &factor) in factors.iter().enumerate() {
                exposure.set(0, i, j, p.epe * factor);
                let rank = if rho > 0. { j } else { 3 - j };
                survival.set(0, i, j, f64::from((rank as f64 + 0.5) / 4. < p.survival));
            }
        }
        let input = DynamicCreditXvaInput {
            exposure_cube: &exposure,
            netting_set_idx: 0,
            discount_factors: &dfs,
            cpty_survival_cube: &survival,
            own_survival_cube: None,
            stochastic_discount_cube: None,
            dim_cube: None,
            funding_borrow_spreads: None,
            funding_lend_spreads: None,
            im_funding_spreads: None,
        };
        let report = try_lognormal_cva_profile(&points, rho, 0.6).unwrap();
        assert_eq!(report.contributions[2], 0.);
        common::assert_rel_close(
            report.total,
            calc.calculate(&input).unwrap().unilateral_cva,
            2e-14,
        );
        let b = calc.unilateral_cva_bounds(&input).unwrap().bounds;
        let endpoint = if rho > 0. { b.upper } else { b.lower };
        common::assert_rel_close(report.total, endpoint.value, 1e-10);
    }
    assert_eq!(
        try_lognormal_cva_profile(&points, 0., 0.6).unwrap().total,
        0.0135
    );
}

#[test]
fn lognormal_cva_profile_rare_intervals_and_validation() {
    use ql_xva::{LognormalCvaPoint, try_lognormal_cva_profile as profile};
    let point = |survival, epe| LognormalCvaPoint {
        survival,
        epe,
        log_std_dev: 0.5,
        discount_factor: 1.,
    };
    // Direct integration in survival probability, even where probits coincide.
    for (lo, epe, expected) in [
        (0.01_f64, 1., 4.78391465506882e-19),
        (1e-300, 1e300, 1.3199971440633554e-24),
        (f64::from_bits(5), 1e300, 1.97706728654189e-32),
    ] {
        let r = profile(&[point(lo.next_up(), 0.), point(lo, epe)], 1., 1.).unwrap();
        common::assert_rel_close(r.total, expected, 3e-13);
    }
    // Current-date exposure is deterministic, even if the previous date's was not.
    let mut second = point(0.5, 2.);
    second.log_std_dev = 0.;
    let dated = profile(&[point(0.75, 1.), second], 0.4, 1.).unwrap();
    assert_eq!(dated.contributions[1], 0.5);
    let full = [1., 0.9, 0.25, -0.].map(|s| point(s, 1.));
    common::assert_rel_close(profile(&full, -0.8, 1.).unwrap().total, 1., 1e-14);
    // Refining a flat exposure law cannot change its total charge.
    let split = [0.75, 0.65, 0.].map(|s| LognormalCvaPoint {
        log_std_dev: 0.65,
        ..point(s, f64::MAX)
    });
    assert_eq!(profile(&split, 0.45, 1.).unwrap().total, f64::MAX);
    assert!(profile(&[], 0., 1.).is_err());
    assert!(profile(&[point(0.1, 1.), point(0.2, 1.)], 0., 1.).is_err());
    assert!(profile(&full, 1.1, 1.).is_err());
    assert!(profile(&full, 0., -0.1).is_err());
    for bad in [
        point(f64::NAN, 1.),
        point(0., -1.),
        LognormalCvaPoint {
            log_std_dev: f64::INFINITY,
            ..full[0]
        },
        LognormalCvaPoint {
            discount_factor: -1.,
            ..full[0]
        },
        LognormalCvaPoint {
            discount_factor: 2.,
            ..point(0., f64::MAX)
        },
    ] {
        assert!(profile(&[bad], 1., 1.).is_err());
    }
}

#[test]
fn saccr_inconsistent_entity_metadata_and_xva_tape_rollback() {
    use ql_ad::{Real, TapeScope, TapeVar};
    use ql_xva::*;

    // 1. Conflicting Credit supervisory_factor or is_index on shared entity must return Err.
    let credit_conflict_sf = SaCcrNettingSet {
        trades: vec![
            SaCcrTrade {
                mtm: 0.0,
                notional: 100.0,
                maturity: 1.0,
                asset_class: SaCcrAssetClass::Credit {
                    entity: "ACME".into(),
                    is_index: false,
                    supervisory_factor: 0.0054,
                },
                is_long_primary: true,
                option_spec: None,
            },
            SaCcrTrade {
                mtm: 0.0,
                notional: 50.0,
                maturity: 1.0,
                asset_class: SaCcrAssetClass::Credit {
                    entity: "ACME".into(),
                    is_index: false,
                    supervisory_factor: 0.0106,
                },
                is_long_primary: false,
                option_spec: None,
            },
        ],
        collateral: 0.0,
        is_margined: false,
        threshold: 0.0,
        mta: 0.0,
        nica: 0.0,
        mpor_years: 0.04,
    };
    assert!(matches!(
        try_compute_sa_ccr_ead(&credit_conflict_sf),
        Err(SaCcrEadError::InvalidParameter(_))
    ));

    let equity_conflict_idx = SaCcrNettingSet {
        trades: vec![
            SaCcrTrade {
                mtm: 0.0,
                notional: 100.0,
                maturity: 1.0,
                asset_class: SaCcrAssetClass::Equity {
                    entity: "EQ1".into(),
                    is_index: true,
                },
                is_long_primary: true,
                option_spec: None,
            },
            SaCcrTrade {
                mtm: 0.0,
                notional: 100.0,
                maturity: 1.0,
                asset_class: SaCcrAssetClass::Equity {
                    entity: "EQ1".into(),
                    is_index: false,
                },
                is_long_primary: false,
                option_spec: None,
            },
        ],
        ..credit_conflict_sf.clone()
    };
    assert!(matches!(
        try_compute_sa_ccr_ead(&equity_conflict_idx),
        Err(SaCcrEadError::InvalidParameter(_))
    ));

    // 2. TapeScope rollback on Err across XVA regulatory entry points.
    let _guard = TapeScope::guard();
    let tv_max = TapeScope::with_active(|t| t.input(f64::MAX));
    let tv_one = TapeScope::with_active(|t| t.input(1.0));
    let tv_zero = TapeVar::from_f64(0.0);

    let bad_saccr = SaCcrNettingSet {
        trades: vec![SaCcrTrade {
            mtm: tv_max,
            notional: tv_max,
            maturity: 1.0,
            asset_class: SaCcrAssetClass::Fx {
                pair: "USD/EUR".into(),
            },
            is_long_primary: true,
            option_spec: None,
        }],
        collateral: tv_zero,
        is_margined: false,
        threshold: tv_zero,
        mta: tv_zero,
        nica: tv_zero,
        mpor_years: 0.04,
    };
    let before = TapeScope::with_active(|t| t.len());
    assert!(try_compute_sa_ccr_ead(&bad_saccr).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let before = TapeScope::with_active(|t| t.len());
    assert!(try_compute_sa_ccr_ead_v16(&bad_saccr).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let before = TapeScope::with_active(|t| t.len());
    assert!(
        try_compute_green_saccr_lifetime_kva_mva(&GreenSaCcrLifetimeKvaMvaSpec {
            time_grid: vec![0.0, 0.5],
            trade_notional: tv_max,
            trade_maturity: 1.0,
            initial_mtm: tv_max,
            mtm_volatility: tv_one,
            collateral_threshold: tv_zero,
            initial_margin_ratio: tv_one,
            counterparty_pd: TapeVar::from_f64(0.02),
            counterparty_lgd: TapeVar::from_f64(0.6),
            cva_risk_weight: tv_one,
            capital_ratio_requirement: tv_one,
            hurdle_rate_gamma_k: tv_one,
            funding_spread_sf: tv_one,
            mva_spread_sm: tv_one,
            risk_free_rate: TapeVar::from_f64(0.02),
        })
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let before = TapeScope::with_active(|t| t.len());
    assert!(
        try_compute_ba_cva_capital(&BaCvaPortfolioSpec {
            counterparties: vec![
                BaCvaCounterpartySpec {
                    risk_weight: tv_one,
                    effective_maturity: tv_one,
                    ead: tv_max,
                    single_name_hedges: vec![],
                },
                BaCvaCounterpartySpec {
                    risk_weight: tv_one,
                    effective_maturity: tv_one,
                    ead: tv_max,
                    single_name_hedges: vec![],
                },
            ],
            index_hedges: vec![],
            hurdle_rate: tv_one,
            risk_free_rate: tv_zero,
        })
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let before = TapeScope::with_active(|t| t.len());
    assert!(
        try_evaluate_green_frtb_cva_hedge_relief_and_kva(
            &GreenFrtbCvaHedgeCapitalSpec {
                counterparty_sacr_eads: vec![tv_max],
                counterparty_effective_maturities: vec![tv_one],
                counterparty_risk_weights: vec![tv_one],
                single_name_hedge_notionals: vec![],
                single_name_hedge_maturities: vec![],
                hedge_reference_correlations_rhc: vec![],
                index_hedge_notional: tv_zero,
                index_hedge_maturity: tv_one,
                index_risk_weight: tv_one,
                sa_cva_spread_deltas: vec![tv_zero],
                sa_cva_vega_sensitivities: vec![tv_zero],
                hurdle_rate_gamma_k: tv_one,
                hedge_margin_funding_spread: tv_one,
                discount_rate: TapeVar::from_f64(1e-100),
            },
            &[],
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let before = TapeScope::with_active(|t| t.len());
    assert!(
        try_evaluate_large_exposures(&LargeExposureSpec {
            tier1_capital: TapeVar::from_f64(1e-300),
            reporting_bank_is_gsib: false,
            general_limit_ratio: TapeVar::from_f64(0.25),
            gsib_limit_ratio: TapeVar::from_f64(0.15),
            large_exposure_threshold: TapeVar::from_f64(0.10),
            lines: vec![LargeExposureLine {
                counterparty_id: "cp".into(),
                counterparty_is_gsib: false,
                exposure_value: tv_max,
                pre_mitigation_exposure: tv_max,
            }],
        })
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let before = TapeScope::with_active(|t| t.len());
    assert!(
        try_evaluate_capital_buffers(&CapitalBufferSpec {
            cet1_capital: tv_max,
            tier1_capital: tv_max,
            total_capital: tv_max,
            risk_weighted_assets: TapeVar::from_f64(1e-300),
            leverage_exposure: tv_one,
            distributable_earnings: tv_one,
            countercyclical_buffer: tv_zero,
            gsib_buffer: tv_zero,
            dsib_buffer: tv_zero,
            pillar2_buffer: tv_zero,
            capital_conservation_buffer: TapeVar::from_f64(0.025),
        })
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let before = TapeScope::with_active(|t| t.len());
    assert!(
        try_evaluate_lcr(&LcrSpec {
            hqla: LcrHqlaSpec {
                level1: tv_max,
                level2a: tv_zero,
                level2b: tv_zero,
                level1_haircut: tv_zero,
                level2a_haircut: TapeVar::from_f64(0.15),
                level2b_haircut: TapeVar::from_f64(0.5),
            },
            gross_outflows: TapeVar::from_f64(1e-300),
            contractual_inflows: tv_zero,
            level2_cap: TapeVar::from_f64(0.4),
            level2b_cap: TapeVar::from_f64(0.15),
            floor: tv_one,
        })
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let before = TapeScope::with_active(|t| t.len());
    assert!(
        try_evaluate_nsfr(&NsfrSpec {
            available_stable_funding: vec![NsfrBucket {
                amount: tv_max,
                factor: tv_one,
            }],
            required_stable_funding: vec![NsfrBucket {
                amount: TapeVar::from_f64(1e-300),
                factor: tv_one,
            }],
            floor: tv_one,
        })
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let before = TapeScope::with_active(|t| t.len());
    assert!(try_discounted_annuity_v16(TapeVar::from_f64(-1000.0), tv_one).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let sa_cva_spec = SaCvaSpecV16::new(
        "USD",
        vec![SaCvaFactorV16 {
            factor_id: "f1".into(),
            risk_class: SaCvaRiskClassV16::ForeignExchange,
            risk_type: SaCvaRiskTypeV16::Delta,
            unit: SaCvaUnitV16::CashPerRelativeMove,
            component: SaCvaComponentV16::Spot,
            currency: Some("EUR".into()),
            bucket: 0,
            sector: None,
            quality: None,
            tenor: SaCvaTenorV16::None,
            name_id: None,
            legal_group_id: None,
            index_series: None,
            qualified_index: false,
        }],
        vec![],
    );
    let prepared = prepare_sa_cva_v16(&sa_cva_spec).unwrap();
    let mut ws = SaCvaWorkspaceV16::new(&prepared);
    let before = TapeScope::with_active(|t| t.len());
    assert!(
        try_evaluate_sa_cva_v16(
            &prepared,
            SaCvaInputV16 {
                cva: &[tv_max],
                hedges: &[],
            },
            &mut ws,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let before = TapeScope::with_active(|t| t.len());
    assert!(
        try_evaluate_sa_ccr_capital_v15(&SaCcrCapitalV15Spec {
            profile: RegulatoryProfileV15::BaselIII2023,
            capital_ratio_requirement: 0.08,
            kva_hurdle_rate: 0.1,
            kva_horizon_years: 1.0,
            kva_discount_factor: tv_one,
            netting_sets: vec![],
            frtb_positions: vec![FrtbJumpToDefaultPositionV15 {
                position_id: "p1".into(),
                obligor_id: "cp".into(),
                bucket_risk_weight: 1.0,
                lgd: 1.0,
                notional_or_face: tv_max,
                market_value: tv_max,
                is_long_credit_exposure: true,
                rrao_notional: tv_zero,
                rrao_exotic_weight: 0.0,
            }],
            caps: SaCcrCapitalCapsV15 {
                max_total_ead: None,
                max_total_rwa: None,
                max_leverage_exposure: None,
            },
        })
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}

fn gregory_book(widths: Vec<f64>) -> ql_xva::GregoryNettingSetAllocationSpec {
    let n = widths.len();
    ql_xva::GregoryNettingSetAllocationSpec {
        trade_weights: vec![1.; n],
        trade_expected_mtms: vec![0.; n],
        trade_exposure_vols: widths,
        correlation_matrix: vec![vec![1.; n]; n],
        collateral_fraction: 0.,
        horizon: 2.,
        num_steps: 1,
        risk_free_rate: -0.02,
        cpty_hazard_rate: 0.02,
        cpty_lgd: 1.,
        own_hazard_rate: 0.,
        own_lgd: 0.,
        funding_spread: 0.,
        colva_spread: 0.,
    }
}

#[test]
fn gregory_exposure_keeps_zero_risk_and_cash_unit_homogeneity() {
    use ql_xva::allocate_gregory_netting_set_xva as value;
    let zero = value(&gregory_book(vec![0.]));
    assert_eq!(zero.netted_total_xva, 0.);
    assert_eq!(zero.standalone_total_xva, 0.);
    assert_eq!(zero.netting_factor, 1.);
    for scale in [1., 1e-180, 1e180] {
        let mut s = gregory_book(vec![scale, scale * 0.5]);
        s.trade_weights[1] = -1.;
        let r = value(&s);
        // Perfect positive correlation, opposing positions. Horizon profile = 1.
        let unit = 0.04 * scale / std::f64::consts::TAU.sqrt();
        common::assert_rel_close(r.netted_total_xva, unit * 0.5, 1e-13);
        common::assert_rel_close(r.standalone_total_xva, unit * 1.5, 1e-13);
        common::assert_rel_close(r.euler_allocated_cva[0], unit, 1e-13);
        common::assert_rel_close(r.euler_allocated_cva[1], -0.5 * unit, 1e-13);
        common::assert_rel_close(r.netting_factor, 1. / 3., 1e-13);
        common::assert_rel_close(r.incremental_xva_by_trade[1], -0.5 * unit, 1e-13);
    }
}

#[test]
fn gregory_fva_uses_the_signed_mark_even_with_large_volatility_or_full_collateral() {
    use ql_xva::allocate_gregory_netting_set_xva as value;
    let mut s = gregory_book(vec![1e20]);
    s.trade_expected_mtms[0] = 1.;
    s.cpty_lgd = 0.;
    s.funding_spread = 0.025;
    let r = value(&s);
    common::assert_rel_close(r.netted_total_xva, 0.05, 1e-14);
    common::assert_rel_close(r.euler_allocated_fva[0], 0.05, 1e-14);
    s.cpty_lgd = 1.;
    s.collateral_fraction = 1.;
    s.colva_spread = 0.01;
    let r = value(&s);
    assert_eq!(r.euler_allocated_cva[0], 0.);
    common::assert_rel_close(r.netted_total_xva, 0.02, 1e-14);
}

#[test]
fn gregory_euler_allocations_reconcile_in_the_normal_tail_and_near_a_hedge() {
    use ql_xva::allocate_gregory_netting_set_xva as value;
    let mut s = gregory_book(vec![1e200; 2]);
    s.trade_expected_mtms.fill(-39e200);
    let r = value(&s);
    assert!(r.netted_total_xva > 0.);
    for amount in r.euler_allocated_cva {
        common::assert_rel_close(amount, 0.5 * r.netted_total_xva, 2e-11);
    }
    let mut s = gregory_book(vec![1e20; 2]);
    let rho = 1_f64.next_down();
    s.trade_weights[1] = -1.;
    s.correlation_matrix[0][1] = rho;
    s.correlation_matrix[1][0] = rho;
    let r = value(&s);
    let expected = 0.04 * 1e20 * ((1. - rho) / std::f64::consts::PI).sqrt();
    common::assert_rel_close(r.netted_total_xva, expected, 1e-14);
    for amount in r.euler_allocated_cva {
        common::assert_rel_close(amount, 0.5 * expected, 1e-14);
    }
}

#[test]
fn gregory_perfect_hedge_keeps_the_small_remaining_trade() {
    let mut s = gregory_book(vec![1., 1e-20, 1.]);
    s.trade_weights[2] = -1.;
    let r = ql_xva::allocate_gregory_netting_set_xva(&s);
    let unit = 0.04 / std::f64::consts::TAU.sqrt();
    common::assert_rel_close(r.netted_total_xva, unit * 1e-20, 1e-13);
    common::assert_rel_close(r.euler_allocated_cva[0], unit, 1e-13);
    common::assert_rel_close(r.euler_allocated_cva[1], unit * 1e-20, 1e-13);
    common::assert_rel_close(r.euler_allocated_cva[2], -unit, 1e-13);
    common::assert_rel_close(r.incremental_xva_by_trade[1], unit * 1e-20, 1e-13);
}

#[test]
fn gregory_netting_set_fva_sign_euler_homogeneity_and_ad() {
    use ql_ad::{TapeScope, TapeVar};
    use ql_xva::{GregoryNettingSetAllocationSpec, allocate_gregory_netting_set_xva};

    // (a) Pure negative-MtM liability yields a negative FVA (funding benefit)
    // and exact antisymmetry against an equal positive-MtM asset.
    let liab_spec = GregoryNettingSetAllocationSpec {
        trade_weights: vec![1.0],
        trade_expected_mtms: vec![-100.0],
        trade_exposure_vols: vec![15.0],
        correlation_matrix: vec![vec![1.0]],
        collateral_fraction: 0.2,
        horizon: 4.0,
        num_steps: 8,
        risk_free_rate: 0.03,
        cpty_hazard_rate: 0.0,
        cpty_lgd: 0.6,
        own_hazard_rate: 0.0,
        own_lgd: 0.6,
        funding_spread: 0.015,
        colva_spread: 0.0,
    };
    let liab = allocate_gregory_netting_set_xva(&liab_spec);
    assert!(
        liab.netted_total_xva < 0.0 && liab.euler_allocated_fva[0] < 0.0,
        "pure liability must produce negative FVA (funding benefit), got {:?}",
        liab
    );
    // Exact analytical FVA = sum_k wf_k * (epe_k - ene_k) = sum_k wf_k * m_k.
    let mut analytical_liab_fva = 0.0;
    let a = 1.0 - liab_spec.collateral_fraction;
    for k in 1..=liab_spec.num_steps {
        let t = liab_spec.horizon * k as f64 / liab_spec.num_steps as f64;
        let sk = (t * (1.0 - 0.5 * t / liab_spec.horizon)).sqrt();
        let wt = (liab_spec.horizon / liab_spec.num_steps as f64)
            * (-liab_spec.risk_free_rate * t).exp();
        let wf = wt * liab_spec.funding_spread;
        analytical_liab_fva += wf * (a * -100.0 * sk);
    }
    assert!((liab.netted_total_xva - analytical_liab_fva).abs() < 1e-12);
    assert!((liab.euler_allocated_fva[0] - analytical_liab_fva).abs() < 1e-12);
    assert!((liab.standalone_total_xva - liab.netted_total_xva).abs() < 1e-12);
    assert!(
        (liab.netting_factor - 1.0).abs() < 1e-12,
        "negative standalone XVA must not clamp denominator to +1e-12: got {}",
        liab.netting_factor
    );

    let mut asset_spec = liab_spec.clone();
    asset_spec.trade_expected_mtms = vec![100.0];
    let asset = allocate_gregory_netting_set_xva(&asset_spec);
    assert!(asset.netted_total_xva > 0.0);
    assert!((asset.netted_total_xva + liab.netted_total_xva).abs() < 1e-12);
    assert!((asset.euler_allocated_fva[0] + liab.euler_allocated_fva[0]).abs() < 1e-12);

    // (b) Multi-trade asymmetric netting set: Euler homogeneity across CVA/DVA/FVA/Total.
    let build_spec = |m0: f64, m1: f64, sf: f64, v0: f64| GregoryNettingSetAllocationSpec {
        trade_weights: vec![1.5, 0.8, 1.2],
        trade_expected_mtms: vec![m0, m1, 25.0],
        trade_exposure_vols: vec![v0, 22.0, 10.0],
        correlation_matrix: vec![
            vec![1.0, 0.35, -0.2],
            vec![0.35, 1.0, 0.15],
            vec![-0.2, 0.15, 1.0],
        ],
        collateral_fraction: 0.25,
        horizon: 5.0,
        num_steps: 10,
        risk_free_rate: 0.03,
        cpty_hazard_rate: 0.025,
        cpty_lgd: 0.6,
        own_hazard_rate: 0.015,
        own_lgd: 0.5,
        funding_spread: sf,
        colva_spread: 0.003,
    };
    let s = build_spec(80.0, -140.0, 0.012, 15.0);
    let rep = allocate_gregory_netting_set_xva(&s);
    let sum_total: f64 = rep.euler_allocated_total_xva.iter().sum();
    let sum_fva: f64 = rep.euler_allocated_fva.iter().sum();
    let sum_parts: f64 = rep.euler_allocated_cva.iter().sum::<f64>()
        + rep.euler_allocated_dva.iter().sum::<f64>()
        + sum_fva;
    assert!((sum_total - rep.netted_total_xva).abs() < 1e-12);
    assert!((sum_parts - rep.netted_total_xva).abs() < 1e-12);

    // Exact analytical FVA sum = sum_k wf_k * (a * mu * sk), negative because mu = 120 - 112 + 30 = +38 > 0.
    // Check both positive and negative net expected MtM cases.
    let a = 1.0 - s.collateral_fraction;
    let mu: f64 = s
        .trade_weights
        .iter()
        .zip(&s.trade_expected_mtms)
        .map(|(w, m)| w * m)
        .sum();
    let mut exact_fva = 0.0;
    for k in 1..=s.num_steps {
        let t = s.horizon * k as f64 / s.num_steps as f64;
        let sk = (t * (1.0 - 0.5 * t / s.horizon)).sqrt();
        let wt = (s.horizon / s.num_steps as f64)
            * (-(s.risk_free_rate + s.cpty_hazard_rate + s.own_hazard_rate) * t).exp();
        let wf = wt * s.funding_spread + wt * s.colva_spread * s.collateral_fraction / a;
        exact_fva += wf * (a * mu * sk);
    }
    assert!((sum_fva - exact_fva).abs() < 1e-12);
    // Negative-MtM trade (index 1, m1 = -140) must receive a negative FVA allocation.
    assert!(rep.euler_allocated_fva[1] < 0.0);

    // Standalone total equals sum of single-trade netted totals.
    let mut stand_check = 0.0;
    for i in 0..3 {
        let mut single = s.clone();
        single.trade_weights = vec![0.0; 3];
        single.trade_weights[i] = s.trade_weights[i];
        stand_check += allocate_gregory_netting_set_xva(&single).netted_total_xva;
    }
    assert!((rep.standalone_total_xva - stand_check).abs() < 1e-12);

    // (c) Dual and TapeVar AD match central finite differences.
    let eval_t = |x: [Dual<4>; 4]| {
        allocate_gregory_netting_set_xva(&GregoryNettingSetAllocationSpec {
            trade_weights: vec![
                Dual::from_value(1.5),
                Dual::from_value(0.8),
                Dual::from_value(1.2),
            ],
            trade_expected_mtms: vec![x[0], x[1], Dual::from_value(25.0)],
            trade_exposure_vols: vec![x[3], Dual::from_value(22.0), Dual::from_value(10.0)],
            correlation_matrix: vec![
                vec![
                    Dual::from_value(1.0),
                    Dual::from_value(0.35),
                    Dual::from_value(-0.2),
                ],
                vec![
                    Dual::from_value(0.35),
                    Dual::from_value(1.0),
                    Dual::from_value(0.15),
                ],
                vec![
                    Dual::from_value(-0.2),
                    Dual::from_value(0.15),
                    Dual::from_value(1.0),
                ],
            ],
            collateral_fraction: Dual::from_value(0.25),
            horizon: 5.0,
            num_steps: 10,
            risk_free_rate: Dual::from_value(0.03),
            cpty_hazard_rate: Dual::from_value(0.025),
            cpty_lgd: Dual::from_value(0.6),
            own_hazard_rate: Dual::from_value(0.015),
            own_lgd: Dual::from_value(0.5),
            funding_spread: x[2],
            colva_spread: Dual::from_value(0.003),
        })
    };
    let base_x = [80.0, -140.0, 0.012, 15.0];
    let dual_rep = eval_t([
        Dual::variable(base_x[0], 0),
        Dual::variable(base_x[1], 1),
        Dual::variable(base_x[2], 2),
        Dual::variable(base_x[3], 3),
    ]);
    let h = 1e-6;
    for j in 0..4 {
        let mut xp = base_x;
        let mut xm = base_x;
        xp[j] += h;
        xm[j] -= h;
        let rp = allocate_gregory_netting_set_xva(&build_spec(xp[0], xp[1], xp[2], xp[3]));
        let rm = allocate_gregory_netting_set_xva(&build_spec(xm[0], xm[1], xm[2], xm[3]));
        let fd_total = (rp.netted_total_xva - rm.netted_total_xva) / (2.0 * h);
        let fd_fva1 = (rp.euler_allocated_fva[1] - rm.euler_allocated_fva[1]) / (2.0 * h);
        let fd_stand = (rp.standalone_total_xva - rm.standalone_total_xva) / (2.0 * h);
        let fd_inc0 = (rp.incremental_xva_by_trade[0] - rm.incremental_xva_by_trade[0]) / (2.0 * h);
        assert!((dual_rep.netted_total_xva.d[j] - fd_total).abs() < 1e-6 * (1.0 + fd_total.abs()));
        assert!(
            (dual_rep.euler_allocated_fva[1].d[j] - fd_fva1).abs() < 1e-6 * (1.0 + fd_fva1.abs())
        );
        assert!(
            (dual_rep.standalone_total_xva.d[j] - fd_stand).abs() < 1e-6 * (1.0 + fd_stand.abs())
        );
        assert!(
            (dual_rep.incremental_xva_by_trade[0].d[j] - fd_inc0).abs()
                < 1e-6 * (1.0 + fd_inc0.abs())
        );
    }

    let _guard = TapeScope::guard();
    let tv_x = TapeScope::with_active(|t| {
        [
            t.input(base_x[0]),
            t.input(base_x[1]),
            t.input(base_x[2]),
            t.input(base_x[3]),
        ]
    });
    let tv_rep = allocate_gregory_netting_set_xva(&GregoryNettingSetAllocationSpec {
        trade_weights: vec![
            TapeVar::from_f64(1.5),
            TapeVar::from_f64(0.8),
            TapeVar::from_f64(1.2),
        ],
        trade_expected_mtms: vec![tv_x[0], tv_x[1], TapeVar::from_f64(25.0)],
        trade_exposure_vols: vec![tv_x[3], TapeVar::from_f64(22.0), TapeVar::from_f64(10.0)],
        correlation_matrix: vec![
            vec![
                TapeVar::from_f64(1.0),
                TapeVar::from_f64(0.35),
                TapeVar::from_f64(-0.2),
            ],
            vec![
                TapeVar::from_f64(0.35),
                TapeVar::from_f64(1.0),
                TapeVar::from_f64(0.15),
            ],
            vec![
                TapeVar::from_f64(-0.2),
                TapeVar::from_f64(0.15),
                TapeVar::from_f64(1.0),
            ],
        ],
        collateral_fraction: TapeVar::from_f64(0.25),
        horizon: 5.0,
        num_steps: 10,
        risk_free_rate: TapeVar::from_f64(0.03),
        cpty_hazard_rate: TapeVar::from_f64(0.025),
        cpty_lgd: TapeVar::from_f64(0.6),
        own_hazard_rate: TapeVar::from_f64(0.015),
        own_lgd: TapeVar::from_f64(0.5),
        funding_spread: tv_x[2],
        colva_spread: TapeVar::from_f64(0.003),
    });
    let adj_total = TapeScope::gradient_from(tv_rep.netted_total_xva);
    let adj_fva1 = TapeScope::gradient_from(tv_rep.euler_allocated_fva[1]);
    let adj_stand = TapeScope::gradient_from(tv_rep.standalone_total_xva);
    for j in 0..4 {
        assert!((adj_total.gradient(tv_x[j]) - dual_rep.netted_total_xva.d[j]).abs() < 1e-11);
        assert!((adj_fva1.gradient(tv_x[j]) - dual_rep.euler_allocated_fva[1].d[j]).abs() < 1e-11);
        assert!((adj_stand.gradient(tv_x[j]) - dual_rep.standalone_total_xva.d[j]).abs() < 1e-11);
    }
}

#[test]
fn bilateral_xva_multi_netting_set_independence_and_ad() {
    use ql_ad::{TapeScope, TapeVar};
    use ql_xva::{BilateralFundingSpec, CsaTerms, XvaCloseOutConvention, compute_bilateral_xva};

    let times = vec![0.5, 1.0, 2.0];
    let ois_dfs = [0.985, 0.965, 0.925];
    let cpty_surv = [0.98, 0.955, 0.90];
    let own_surv = [0.99, 0.975, 0.94];

    // Netting set 0: deeply positive exposures (positive XVA u_0 > 0).
    let ns0_vals = [
        [120.0, 150.0, 90.0],
        [110.0, 140.0, 85.0],
        [95.0, 130.0, 75.0],
    ];
    // Netting set 1: deeply negative exposures (negative XVA u_1 < 0).
    let ns1_vals = [
        [-180.0, -130.0, -90.0],
        [-160.0, -110.0, -70.0],
        [-140.0, -95.0, -60.0],
    ];

    let mut cube0 = NpvCube::new(1, times.clone(), 3);
    let mut cube1 = NpvCube::new(1, times.clone(), 3);
    let mut combined = NpvCube::new(2, times.clone(), 3);
    for k in 0..3 {
        for p in 0..3 {
            cube0.set(0, k, p, ns0_vals[k][p]);
            cube1.set(0, k, p, ns1_vals[k][p]);
            combined.set(0, k, p, ns0_vals[k][p]);
            combined.set(1, k, p, ns1_vals[k][p]);
        }
    }

    let csa_terms = CsaTerms {
        collateral: 10.0,
        threshold: 25.0,
    };
    for close_out in [
        XvaCloseOutConvention::RiskFree,
        XvaCloseOutConvention::Replacement,
    ] {
        for csa in [None, Some(&csa_terms)] {
            let spec = BilateralFundingSpec {
                lgd_counterparty: 0.6,
                lgd_own: 0.55,
                funding_borrow_spread: 0.015,
                funding_lend_spread: 0.008,
                collateral_pay_spread: 0.003,
                collateral_rec_spread: 0.002,
                close_out,
            };
            let r0 = compute_bilateral_xva(&cube0, csa, &ois_dfs, &cpty_surv, &own_surv, &spec);
            let r1 = compute_bilateral_xva(&cube1, csa, &ois_dfs, &cpty_surv, &own_surv, &spec);
            let r_both =
                compute_bilateral_xva(&combined, csa, &ois_dfs, &cpty_surv, &own_surv, &spec);
            assert!(r0.total_xva > 0.0 && r1.total_xva < 0.0);
            assert!((r_both.cva - (r0.cva + r1.cva)).abs() < 1e-12);
            assert!((r_both.dva - (r0.dva + r1.dva)).abs() < 1e-12);
            assert!((r_both.fca - (r0.fca + r1.fca)).abs() < 1e-12);
            assert!((r_both.fba - (r0.fba + r1.fba)).abs() < 1e-12);
            assert!((r_both.colva - (r0.colva + r1.colva)).abs() < 1e-12);
            assert!((r_both.total_xva - (r0.total_xva + r1.total_xva)).abs() < 1e-12);
            assert_eq!(
                r_both.fixed_point_iterations,
                r0.fixed_point_iterations + r1.fixed_point_iterations
            );
        }
    }

    // AD parity: Dual<4> and ArenaTape (TapeVar) vs central finite differences
    // on the 2-netting-set Replacement close-out with CSA.
    let eval_ad = |x: [Dual<4>; 4]| {
        let mut c = NpvCube::new(2, times.clone(), 3);
        for k in 0..3 {
            for p in 0..3 {
                c.set(0, k, p, x[0] * ns0_vals[k][p]);
                c.set(1, k, p, x[1] * ns1_vals[k][p]);
            }
        }
        let csa = CsaTerms {
            collateral: Dual::from_value(10.0),
            threshold: Dual::from_value(25.0),
        };
        let dfs = ois_dfs.map(Dual::from_value);
        let cs = [
            Dual::from_value(cpty_surv[0]),
            Dual::from_value(cpty_surv[1]),
            x[3],
        ];
        let os = own_surv.map(Dual::from_value);
        let spec = BilateralFundingSpec {
            lgd_counterparty: Dual::from_value(0.6),
            lgd_own: Dual::from_value(0.55),
            funding_borrow_spread: x[2],
            funding_lend_spread: Dual::from_value(0.008),
            collateral_pay_spread: Dual::from_value(0.003),
            collateral_rec_spread: Dual::from_value(0.002),
            close_out: XvaCloseOutConvention::Replacement,
        };
        compute_bilateral_xva(&c, Some(&csa), &dfs, &cs, &os, &spec)
    };
    let eval_f64 = |x: [f64; 4]| {
        let mut c = NpvCube::new(2, times.clone(), 3);
        for k in 0..3 {
            for p in 0..3 {
                c.set(0, k, p, x[0] * ns0_vals[k][p]);
                c.set(1, k, p, x[1] * ns1_vals[k][p]);
            }
        }
        let cs = [cpty_surv[0], cpty_surv[1], x[3]];
        let spec = BilateralFundingSpec {
            lgd_counterparty: 0.6,
            lgd_own: 0.55,
            funding_borrow_spread: x[2],
            funding_lend_spread: 0.008,
            collateral_pay_spread: 0.003,
            collateral_rec_spread: 0.002,
            close_out: XvaCloseOutConvention::Replacement,
        };
        compute_bilateral_xva(&c, Some(&csa_terms), &ois_dfs, &cs, &own_surv, &spec)
    };
    let base = [1.0, 1.0, 0.015, cpty_surv[2]];
    let d_rep = eval_ad([
        Dual::variable(base[0], 0),
        Dual::variable(base[1], 1),
        Dual::variable(base[2], 2),
        Dual::variable(base[3], 3),
    ]);
    let h = 1e-6;
    for j in 0..4 {
        let mut xp = base;
        let mut xm = base;
        xp[j] += h;
        xm[j] -= h;
        let rp = eval_f64(xp);
        let rm = eval_f64(xm);
        for (ad_g, p_val, m_val) in [
            (d_rep.cva.d[j], rp.cva, rm.cva),
            (d_rep.dva.d[j], rp.dva, rm.dva),
            (d_rep.fca.d[j], rp.fca, rm.fca),
            (d_rep.fba.d[j], rp.fba, rm.fba),
            (d_rep.colva.d[j], rp.colva, rm.colva),
            (d_rep.total_xva.d[j], rp.total_xva, rm.total_xva),
        ] {
            let fd = (p_val - m_val) / (2.0 * h);
            assert!(
                (ad_g - fd).abs() < 1e-6 * (1.0 + fd.abs()),
                "lane {j}: ad={ad_g} vs fd={fd}"
            );
        }
    }

    let _guard = TapeScope::guard();
    let tv_x = TapeScope::with_active(|t| {
        [
            t.input(base[0]),
            t.input(base[1]),
            t.input(base[2]),
            t.input(base[3]),
        ]
    });
    let mut tv_cube = NpvCube::new(2, times.clone(), 3);
    for k in 0..3 {
        for p in 0..3 {
            tv_cube.set(0, k, p, tv_x[0] * ns0_vals[k][p]);
            tv_cube.set(1, k, p, tv_x[1] * ns1_vals[k][p]);
        }
    }
    let tv_csa = CsaTerms {
        collateral: TapeVar::from_f64(10.0),
        threshold: TapeVar::from_f64(25.0),
    };
    let tv_dfs = ois_dfs.map(TapeVar::from_f64);
    let tv_cs = [
        TapeVar::from_f64(cpty_surv[0]),
        TapeVar::from_f64(cpty_surv[1]),
        tv_x[3],
    ];
    let tv_os = own_surv.map(TapeVar::from_f64);
    let tv_spec = BilateralFundingSpec {
        lgd_counterparty: TapeVar::from_f64(0.6),
        lgd_own: TapeVar::from_f64(0.55),
        funding_borrow_spread: tv_x[2],
        funding_lend_spread: TapeVar::from_f64(0.008),
        collateral_pay_spread: TapeVar::from_f64(0.003),
        collateral_rec_spread: TapeVar::from_f64(0.002),
        close_out: XvaCloseOutConvention::Replacement,
    };
    let tv_rep = compute_bilateral_xva(&tv_cube, Some(&tv_csa), &tv_dfs, &tv_cs, &tv_os, &tv_spec);
    let adj_total = TapeScope::gradient_from(tv_rep.total_xva);
    let adj_cva = TapeScope::gradient_from(tv_rep.cva);
    let adj_dva = TapeScope::gradient_from(tv_rep.dva);
    for j in 0..4 {
        assert!((adj_total.gradient(tv_x[j]) - d_rep.total_xva.d[j]).abs() < 1e-11);
        assert!((adj_cva.gradient(tv_x[j]) - d_rep.cva.d[j]).abs() < 1e-11);
        assert!((adj_dva.gradient(tv_x[j]) - d_rep.dva.d[j]).abs() < 1e-11);
    }
}

#[test]
fn checked_xva_apis_rollback_tape_on_error() {
    use ql_ad::TapeScope;
    use ql_xva::{
        AlbaneseCrepeyZeronBalanceSheetXvaSpec, BcbsD424OutputFloorAndSmaOpRiskSpec,
        BrigoPallaviciniCtdCollateralXvaSpec, CreditExposure, CreditExposureClass,
        CreditRiskMitigationSpec, CrmMethod, CryptoassetExposure, CryptoassetGroup,
        CryptoassetSpec, FrtbDrcBucket, FrtbDrcCreditQuality, FrtbDrcInstrumentKind,
        FrtbDrcObligor, FrtbDrcPosition, FrtbDrcPositionV16, FrtbDrcRegulatoryProfile,
        FrtbDrcSeniority, FrtbDrcSpec, FrtbImaSpec, FrtbRiskClass, FrtbSaSpec, FrtbSbmBucket,
        FrtbSbmRegulatoryProfile, FrtbSbmRiskClass, FrtbSbmSpec, FrtbSensitivityBucket,
        GregoryBilateralSimmVsCcpMvaSpec, GregorySaCvaEulerNettingSpec, QccpAccountEad,
        QccpDefaultFund, QccpRegulatoryProfile, QccpSpec, QccpSubAccountIdentity,
        StandardizedCreditRiskSpec, try_compute_brigo_pallavicini_ctd_collateral_and_closeout_xva,
        try_compute_frtb_drc, try_compute_frtb_drc_v16, try_compute_frtb_ima, try_compute_frtb_sa,
        try_compute_frtb_sa_complete, try_compute_frtb_sa_v16, try_compute_frtb_sbm,
        try_compute_frtb_sbm_qccp, try_compute_isda_simm, try_compute_isda_simm_6_risk_classes,
        try_compute_qccp, try_evaluate_albanese_crepey_zeron_balance_sheet_xva,
        try_evaluate_bcbs_d424_output_floor_and_sma_op_risk, try_evaluate_credit_risk_mitigation,
        try_evaluate_cryptoasset_exposures, try_evaluate_gregory_bilateral_simm_vs_ccp_mva,
        try_evaluate_gregory_sa_cva_and_euler_netting_allocation,
        try_evaluate_standardized_credit_risk, try_simulate_hw1f_netting_sets_cube,
    };

    let _guard = TapeScope::guard();
    let tv_one = TapeScope::with_active(|t| t.input(1.0));
    let tv_two = TapeScope::with_active(|t| t.input(2.0));
    let tv_zero = TapeScope::with_active(|t| t.input(0.0));
    let tv_ten = TapeScope::with_active(|t| t.input(10.0));
    let tv_max = TapeScope::with_active(|t| t.input(f64::MAX));
    let tv_half = TapeScope::with_active(|t| t.input(0.5));
    let tv_small = TapeScope::with_active(|t| t.input(0.05));
    // Record a live prefix operation so `before > 0`.
    let _prefix = tv_one + tv_two;

    // 1. simm.rs
    let before = TapeScope::with_active(|t| t.len());
    assert!(try_compute_isda_simm_6_risk_classes(&[tv_max; 6]).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let before = TapeScope::with_active(|t| t.len());
    let valid_bucket = SimmBucket {
        sensitivities: vec![tv_ten],
        risk_weights: vec![1.0],
        intra_corr: vec![vec![1.0]],
        concentration_threshold: 5.0,
    };
    let bad_bucket = SimmBucket {
        sensitivities: vec![tv_max, tv_max],
        risk_weights: vec![1.0, 1.0],
        intra_corr: vec![vec![1.0, 0.5], vec![0.5, 1.0]],
        concentration_threshold: 1.0,
    };
    assert!(
        try_compute_isda_simm(
            &[valid_bucket, bad_bucket],
            &[vec![1.0, 0.2], vec![0.2, 1.0]],
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let before = TapeScope::with_active(|t| t.len());
    assert!(
        try_evaluate_gregory_bilateral_simm_vs_ccp_mva(&GregoryBilateralSimmVsCcpMvaSpec {
            portfolio_annual_volatility: tv_max,
            bilateral_mpor_years: tv_one,
            ccp_mpor_years: tv_one,
            im_funding_spread: tv_two,
            cpty_hazard_rate: tv_small,
            cpty_lgd: tv_half,
            risk_free_rate: tv_small,
            maturity_years: tv_two,
            exposure_decay_kappa: tv_small,
            ccp_default_fund_contribution: tv_ten,
            capital_hurdle_rate: tv_small,
        })
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 2. frtb.rs (and frtb_drc / frtb_sbm_qccp)
    let overflow_frtb_sa = FrtbSaSpec {
        buckets: vec![FrtbSensitivityBucket {
            risk_class: FrtbRiskClass::Equity,
            bucket_id: 1,
            delta_sensitivities: vec![tv_max, tv_max],
            delta_risk_weights: vec![1.0, 1.0],
            vega_sensitivities: vec![],
            vega_risk_weights: vec![],
            curvature_up_pnl: vec![tv_zero, tv_zero],
            curvature_down_pnl: vec![tv_zero, tv_zero],
            curvature_shock_weights: vec![0.0, 0.0],
            intra_bucket_corr: vec![vec![1.0, 0.5], vec![0.5, 1.0]],
        }],
        inter_bucket_corr: vec![],
        drc_obligors: vec![],
        exotic_residual_notionals: vec![],
        other_residual_notionals: vec![],
    };
    let before = TapeScope::with_active(|t| t.len());
    assert!(try_compute_frtb_sa(&overflow_frtb_sa).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let before = TapeScope::with_active(|t| t.len());
    assert!(try_compute_frtb_sa_v16(&overflow_frtb_sa).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let before = TapeScope::with_active(|t| t.len());
    assert!(
        try_compute_frtb_ima(&FrtbImaSpec {
            position_weights: vec![tv_two, tv_one],
            horizon_scenario_pnls: [
                vec![vec![tv_one, tv_ten], vec![tv_max, tv_max]],
                vec![],
                vec![],
                vec![],
                vec![],
            ],
            confidence: 0.5,
            ses_addon: tv_zero,
        })
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let before = TapeScope::with_active(|t| t.len());
    assert!(
        try_evaluate_bcbs_d424_output_floor_and_sma_op_risk(&BcbsD424OutputFloorAndSmaOpRiskSpec {
            irb_credit_rwa: tv_zero,
            ima_market_rwa: tv_zero,
            standardized_credit_rwa: tv_zero,
            standardized_market_rwa: tv_zero,
            standardized_cva_rwa: tv_zero,
            output_floor_multiplier: tv_half,
            interest_lease_dividend_component: tv_zero,
            services_component: tv_zero,
            financial_component: tv_zero,
            average_annual_operational_loss: tv_zero,
            cet1_capital: tv_one,
            at1_and_tier2_capital: tv_zero,
            eligible_tlac_senior_debt: tv_zero,
        })
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let before = TapeScope::with_active(|t| t.len());
    assert!(
        try_compute_frtb_drc_v16(&[
            FrtbDrcPositionV16 {
                position_id: "p1".into(),
                obligor_id: "ob1".into(),
                seniority: "senior".into(),
                eligible_netting_set_id: Some("ns1".into()),
                exposure: FrtbDrcObligor {
                    bucket_id: 1,
                    notional: tv_ten,
                    mark_to_market_pnl: tv_one,
                    lgd: 0.6,
                    maturity: 1.0,
                    default_risk_weight: 0.05,
                },
            },
            FrtbDrcPositionV16 {
                position_id: "p2".into(),
                obligor_id: "ob1".into(),
                seniority: "senior".into(),
                eligible_netting_set_id: Some("ns1".into()),
                exposure: FrtbDrcObligor {
                    bucket_id: 2, // inconsistent netting metadata after p1 pushed ops
                    notional: tv_ten,
                    mark_to_market_pnl: tv_one,
                    lgd: 0.6,
                    maturity: 1.0,
                    default_risk_weight: 0.05,
                },
            },
        ])
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let overflow_sbm = FrtbSbmSpec {
        profile: FrtbSbmRegulatoryProfile::BaselMar21,
        buckets: vec![FrtbSbmBucket {
            risk_class: FrtbSbmRiskClass::Equity,
            bucket_id: 1,
            delta_sensitivities: vec![tv_max, tv_max],
            delta_risk_weights: vec![1.0, 1.0],
            vega_sensitivities: vec![],
            vega_risk_weights: vec![],
            curvature_up_pnl: vec![tv_zero, tv_zero],
            curvature_down_pnl: vec![tv_zero, tv_zero],
            curvature_shock_weights: vec![0.0, 0.0],
            intra_bucket_corr: vec![tv_one, tv_half, tv_half, tv_one],
        }],
        inter_bucket_corr: vec![],
        exotic_residual_notionals: vec![],
        other_residual_notionals: vec![],
    };
    let before = TapeScope::with_active(|t| t.len());
    assert!(try_compute_frtb_sbm(&overflow_sbm).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let mut overflow_qccp = QccpSpec {
        profile: QccpRegulatoryProfile::BaselCre54,
        accounts: vec![QccpAccountEad {
            account_id: "acc1".into(),
            member_id: "m1".into(),
            identity: QccpSubAccountIdentity::House,
            ead: tv_max,
            client_protection: None,
        }],
        default_funds: vec![QccpDefaultFund {
            member_id: "m1".into(),
            member_prefunded: tv_max,
            ccp_own_prefunded: tv_one,
        }],
        non_qccp_cap: None,
    };
    // The unscaled numerator exceeds f64, but the allocation itself is finite.
    let capital = TapeScope::probe(|| {
        try_compute_qccp(&overflow_qccp)
            .unwrap()
            .total_default_fund_capital
            .val()
    });
    assert!((capital / f64::MAX - 0.016).abs() < 1e-15);
    // Two maximum prefunds overflow the resource total and must roll back.
    overflow_qccp.default_funds[0].ccp_own_prefunded = tv_max;
    let before = TapeScope::with_active(|t| t.len());
    assert!(try_compute_qccp(&overflow_qccp).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let before = TapeScope::with_active(|t| t.len());
    assert!(try_compute_frtb_sbm_qccp(&overflow_sbm, Some(&overflow_qccp)).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let overflow_drc = FrtbDrcSpec {
        profile: FrtbDrcRegulatoryProfile::BaselMar22,
        positions: vec![FrtbDrcPosition {
            position_id: "p1".into(),
            obligor_id: "ob1".into(),
            bucket: FrtbDrcBucket::Corporates,
            credit_quality: FrtbDrcCreditQuality::Aaa,
            sovereign_zero_rw_exempt: false,
            maturity_years: 1.0,
            instrument: FrtbDrcInstrumentKind::CreditOrDebt {
                is_long: true,
                seniority: FrtbDrcSeniority::SeniorDebt,
                face_notional: tv_max,
                mtm_pnl: tv_max,
            },
        }],
    };
    let before = TapeScope::with_active(|t| t.len());
    assert!(try_compute_frtb_drc(&overflow_drc).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let before = TapeScope::with_active(|t| t.len());
    assert!(
        try_compute_frtb_sa_complete(&overflow_sbm, &overflow_drc, Some(&overflow_qccp)).is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 3. credit_risk_standardized.rs
    let before = TapeScope::with_active(|t| t.len());
    let mut e1 = CreditExposure::new(CreditExposureClass::Corporate, tv_ten);
    e1.collateral = tv_two;
    e1.collateral_haircut = tv_small;
    let mut e2 = CreditExposure::new(CreditExposureClass::Corporate, tv_max);
    e2.specific_provisions = tv_zero;
    assert!(
        try_evaluate_standardized_credit_risk(&StandardizedCreditRiskSpec {
            exposures: vec![e1, e2],
            capital_ratio: tv_two,
        })
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 4. credit_risk_mitigation.rs
    let before = TapeScope::with_active(|t| t.len());
    assert!(
        try_evaluate_credit_risk_mitigation(&CreditRiskMitigationSpec {
            method: CrmMethod::ComprehensiveCollateral,
            exposure_amount: tv_max,
            exposure_risk_weight: tv_two,
            collateral_amount: tv_ten,
            collateral_risk_weight: tv_zero,
            guarantee_amount: tv_zero,
            guarantor_risk_weight: tv_zero,
            exposure_haircut: tv_small,
            protection_haircut: tv_small,
            currency_mismatch_haircut: tv_zero,
            exposure_maturity_years: tv_two,
            protection_maturity_years: tv_two,
            original_protection_maturity_years: tv_two,
            simple_risk_weight_floor: tv_small,
            allow_zero_simple_floor: false,
            capital_ratio: tv_small,
        })
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 5. cryptoasset_exposures.rs
    let before = TapeScope::with_active(|t| t.len());
    assert!(
        try_evaluate_cryptoasset_exposures(&CryptoassetSpec {
            tier1_capital: tv_ten,
            group2a_supervisory_factor: tv_small,
            group2a_option_volatility: tv_one,
            sa_ccr_alpha: tv_one,
            group2a_risk_weight: tv_one,
            total_capital_ratio: tv_small,
            group2_soft_limit: tv_small,
            group2_hard_limit: tv_half,
            exposures: vec![
                CryptoassetExposure {
                    group: CryptoassetGroup::Group2a,
                    long_exposure: tv_one,
                    short_exposure: tv_zero,
                    adjusted_notional: tv_ten,
                    replacement_cost: tv_one,
                    maturity_factor: tv_half,
                    hqla_eligible: false,
                },
                CryptoassetExposure {
                    group: CryptoassetGroup::Group2a,
                    long_exposure: tv_one,
                    short_exposure: tv_zero,
                    adjusted_notional: tv_ten,
                    replacement_cost: tv_one,
                    maturity_factor: tv_two, // invalid > 1 after first exposure pushed tape ops
                    hqla_eligible: false,
                },
            ],
        })
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 6. cube.rs
    let ref_date = Date::from_ymd(2024, 1, 1).unwrap();
    let tv_curve = FlatForwardCurve::new(ref_date, tv_small);
    let tv_model = HullWhite1F {
        a: tv_small,
        sigma: tv_small,
    };
    let overflow_swap = NettingSetSwap {
        notional: 1e308,
        fixed_rate: 1e20,
        payment_times: vec![1.0, 2.0],
        accruals: vec![1.0, 1.0],
        is_payer: true,
    };
    let before = TapeScope::with_active(|t| t.len());
    assert!(
        try_simulate_hw1f_exposure_cube(
            &tv_model,
            &tv_curve,
            std::slice::from_ref(&overflow_swap),
            &[0.5, 1.0],
            4,
            7,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let before = TapeScope::with_active(|t| t.len());
    assert!(
        try_simulate_hw1f_multi_netting_set_cube(
            &tv_model,
            &tv_curve,
            &[vec![overflow_swap.clone()]],
            &[0.5, 1.0],
            4,
            7,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let before = TapeScope::with_active(|t| t.len());
    assert!(
        try_simulate_hw1f_netting_sets_cube(
            &tv_model,
            &tv_curve,
            &[vec![overflow_swap]],
            &[0.5, 1.0],
            4,
            7,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 7. Additional checked <T: Real> APIs in chebyshev.rs, margin_clearing_capital.rs, metrics.rs
    let before = TapeScope::with_active(|t| t.len());
    assert!(
        try_evaluate_albanese_crepey_zeron_balance_sheet_xva(
            &AlbaneseCrepeyZeronBalanceSheetXvaSpec {
                maturity: tv_two,
                risk_free_rate: tv_small,
                cpty_hazard_rate: tv_small,
                cpty_recovery: tv_half,
                bank_hazard_rate: tv_small,
                bank_recovery: tv_half,
                bank_liquidity_basis: tv_small,
                im_funding_spread: tv_small,
                shareholder_hurdle_rate: tv_small,
                base_unmargined_epe: tv_max,
                base_ene: tv_ten,
                simm_delta_weight: tv_max,
                simm_vega_weight: tv_one,
                simm_delta_vega_corr: tv_zero,
                regulatory_capital_ratio: tv_small,
                num_time_steps: 4,
            }
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let before = TapeScope::with_active(|t| t.len());
    assert!(
        try_evaluate_gregory_sa_cva_and_euler_netting_allocation(&GregorySaCvaEulerNettingSpec {
            cva_delta_sensitivities: [tv_max, tv_max],
            cva_hedge_sensitivities: [tv_zero, tv_zero],
            delta_risk_weights: [tv_two, tv_two],
            intra_bucket_corr_rho: tv_half,
            cva_vega_sensitivity: tv_one,
            vega_risk_weight: tv_one,
            subportfolio_exposures: [tv_one, tv_one, tv_one],
            exposure_corr_3x3: [
                [tv_one, tv_zero, tv_zero],
                [tv_zero, tv_one, tv_zero],
                [tv_zero, tv_zero, tv_one],
            ],
            cpty_hazard_rate: tv_small,
            cpty_lgd: tv_half,
            horizon_years: tv_one,
        })
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let before = TapeScope::with_active(|t| t.len());
    assert!(
        try_compute_brigo_pallavicini_ctd_collateral_and_closeout_xva(
            &BrigoPallaviciniCtdCollateralXvaSpec {
                notional_mtm: tv_max,
                maturity: tv_two,
                base_ois_rate: tv_small,
                csa_spread_ccy1: tv_small,
                csa_spread_ccy2: tv_small,
                csa_spread_ccy3: tv_small,
                csa_mean_reversion: tv_half,
                csa_vol_ccy1: tv_small,
                csa_vol_ccy2: tv_small,
                csa_vol_ccy3: tv_small,
                csa_correlation: tv_zero,
                cpty_hazard_rate: tv_small,
                cpty_lgd: tv_half,
                own_hazard_rate: tv_small,
                own_lgd: tv_half,
                exposure_volatility: tv_max,
                num_steps: 4,
            }
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let tv_tiny = TapeScope::with_active(|t| t.input(1e-300));
    let tv_lo = TapeScope::with_active(|t| t.input(0.2));
    let tv_hi = TapeScope::with_active(|t| t.input(0.5));
    let before = TapeScope::with_active(|t| t.len());
    assert!(ql_xva::compute_sec_tranche_k_ssfa(tv_tiny, tv_tiny, tv_lo, tv_hi).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}

#[test]
fn replacement_closeout_zero_primal_fixed_point_converges_ad_derivatives_and_empty_paths() {
    use ql_ad::{Dual, TapeScope, TapeVar};
    use ql_xva::{BilateralFundingSpec, NpvCube, XvaCloseOutConvention, compute_bilateral_xva};

    // 1. Zero-path cube early return must not record tape ops or iterations.
    let zero_paths = NpvCube::<f64>::new(2, vec![1.0], 0);
    let spec_f64 = BilateralFundingSpec {
        lgd_counterparty: 0.6,
        lgd_own: 0.6,
        funding_borrow_spread: 0.10,
        funding_lend_spread: 0.10,
        collateral_pay_spread: 0.0,
        collateral_rec_spread: 0.0,
        close_out: XvaCloseOutConvention::Replacement,
    };
    let z = compute_bilateral_xva(&zero_paths, None, &[1.0], &[1.0], &[1.0], &spec_f64);
    assert_eq!(z.fixed_point_iterations, 0);
    assert_eq!(z.total_xva, 0.0);

    // 2. Symmetric V = [+100, -100], s_b = s_l = 0.10 => primal u* = 0, but exact
    // fixed point u*(s_b) = 50*(s_b - s_l)/(1 + 0.5*(s_b + s_l)) has du*/ds_b = 50/1.10.
    let mut cube_d = NpvCube::new(1, vec![1.0], 2);
    cube_d.set(0, 0, 0, Dual::<1>::from_value(100.0));
    cube_d.set(0, 0, 1, Dual::<1>::from_value(-100.0));
    let spec_d = BilateralFundingSpec {
        lgd_counterparty: Dual::from_value(0.0),
        lgd_own: Dual::from_value(0.0),
        funding_borrow_spread: Dual::variable(0.10, 0),
        funding_lend_spread: Dual::from_value(0.10),
        collateral_pay_spread: Dual::from_value(0.0),
        collateral_rec_spread: Dual::from_value(0.0),
        close_out: XvaCloseOutConvention::Replacement,
    };
    let rep_d = compute_bilateral_xva(
        &cube_d,
        None,
        &[Dual::from_value(1.0)],
        &[Dual::from_value(1.0)],
        &[Dual::from_value(1.0)],
        &spec_d,
    );
    let expected_du_dsb = 50.0 / 1.10;
    let expected_dfba_dsb = 0.05 * expected_du_dsb;
    assert!(rep_d.total_xva.val.abs() < 1e-12);
    assert!(
        (rep_d.total_xva.d[0] - expected_du_dsb).abs() < 1e-9,
        "Dual d(total_xva)/d(s_b) mismatch: got {}, expected {}",
        rep_d.total_xva.d[0],
        expected_du_dsb
    );
    assert!(
        (rep_d.fba.d[0] - expected_dfba_dsb).abs() < 1e-9,
        "Dual d(fba)/d(s_b) mismatch: got {}, expected {}",
        rep_d.fba.d[0],
        expected_dfba_dsb
    );

    let (tv_val, tv_grad) = TapeScope::value_and_gradient(&[0.10], |xs| {
        let mut cube_t = NpvCube::new(1, vec![1.0], 2);
        cube_t.set(0, 0, 0, TapeVar::from_f64(100.0));
        cube_t.set(0, 0, 1, TapeVar::from_f64(-100.0));
        let spec_t = BilateralFundingSpec {
            lgd_counterparty: TapeVar::zero(),
            lgd_own: TapeVar::zero(),
            funding_borrow_spread: xs[0],
            funding_lend_spread: TapeVar::from_f64(0.10),
            collateral_pay_spread: TapeVar::zero(),
            collateral_rec_spread: TapeVar::zero(),
            close_out: XvaCloseOutConvention::Replacement,
        };
        compute_bilateral_xva(
            &cube_t,
            None,
            &[TapeVar::one()],
            &[TapeVar::one()],
            &[TapeVar::one()],
            &spec_t,
        )
        .total_xva
    });
    assert!(tv_val.abs() < 1e-12);
    assert!((tv_grad[0] - expected_du_dsb).abs() < 1e-9);
}

#[test]
fn gregory_single_trade_zero_vol_netting_factor_and_incremental_xva() {
    use ql_xva::{GregoryNettingSetAllocationSpec, allocate_gregory_netting_set_xva};

    for collateral_fraction in [0.0, 0.25] {
        for mtm in [0.0, 100.0, -75.0] {
            let spec = GregoryNettingSetAllocationSpec {
                trade_weights: vec![1.0],
                trade_expected_mtms: vec![mtm],
                trade_exposure_vols: vec![0.0],
                correlation_matrix: vec![vec![1.0]],
                collateral_fraction,
                horizon: 5.0,
                num_steps: 10,
                risk_free_rate: 0.03,
                cpty_hazard_rate: 0.02,
                cpty_lgd: 0.6,
                own_hazard_rate: 0.01,
                own_lgd: 0.5,
                funding_spread: 0.01,
                colva_spread: 0.002,
            };
            let rep = allocate_gregory_netting_set_xva(&spec);
            assert!(
                (rep.netted_total_xva - rep.standalone_total_xva).abs() < 1e-15,
                "coll={collateral_fraction}, mtm={mtm}: netted={} vs standalone={}",
                rep.netted_total_xva,
                rep.standalone_total_xva
            );
            assert!(
                (rep.netting_factor - 1.0).abs() < 1e-12,
                "coll={collateral_fraction}, mtm={mtm}: expected netting_factor == 1.0, got {}",
                rep.netting_factor
            );
            assert!(
                (rep.incremental_xva_by_trade[0] - rep.netted_total_xva).abs() < 1e-15,
                "coll={collateral_fraction}, mtm={mtm}: incremental[0]={} vs netted={}",
                rep.incremental_xva_by_trade[0],
                rep.netted_total_xva
            );
            assert!(rep.netting_benefit < 1e-14);
        }
    }

    let spec2 = GregoryNettingSetAllocationSpec {
        trade_weights: vec![1.0, 0.0],
        trade_expected_mtms: vec![0.0, 50.0],
        trade_exposure_vols: vec![0.0, 10.0],
        correlation_matrix: vec![vec![1.0, 0.0], vec![0.0, 1.0]],
        collateral_fraction: 0.0,
        horizon: 5.0,
        num_steps: 10,
        risk_free_rate: 0.03,
        cpty_hazard_rate: 0.02,
        cpty_lgd: 0.6,
        own_hazard_rate: 0.01,
        own_lgd: 0.5,
        funding_spread: 0.01,
        colva_spread: 0.002,
    };
    let rep2 = allocate_gregory_netting_set_xva(&spec2);
    assert!((rep2.netting_factor - 1.0).abs() < 1e-12);
    assert!((rep2.incremental_xva_by_trade[0] - rep2.netted_total_xva).abs() < 1e-15);
    assert!(rep2.incremental_xva_by_trade[1].abs() < 1e-15);
}

#[test]
fn replacement_closeout_semismooth_newton_ad_parity() {
    use ql_ad::{Dual, Dual2, Real, TapeScope};
    use ql_xva::{BilateralFundingSpec, NpvCube, XvaCloseOutConvention, compute_bilateral_xva};

    // 1. Symmetric s_b = s_l = 0.10 counterexample: exact 1st & 2nd derivatives.
    let eval_sym = |sb: f64| {
        let mut cube = NpvCube::new(1, vec![1.0], 2);
        cube.set(0, 0, 0, 100.0);
        cube.set(0, 0, 1, -100.0);
        let spec = BilateralFundingSpec {
            lgd_counterparty: 0.0,
            lgd_own: 0.0,
            funding_borrow_spread: sb,
            funding_lend_spread: 0.10,
            collateral_pay_spread: 0.0,
            collateral_rec_spread: 0.0,
            close_out: XvaCloseOutConvention::Replacement,
        };
        compute_bilateral_xva(&cube, None, &[1.0], &[1.0], &[1.0], &spec)
    };
    let h_sym = 1e-3;
    let fd_sym_total = (-eval_sym(0.10 + 2.0 * h_sym).total_xva
        + 8.0 * eval_sym(0.10 + h_sym).total_xva
        - 8.0 * eval_sym(0.10 - h_sym).total_xva
        + eval_sym(0.10 - 2.0 * h_sym).total_xva)
        / (12.0 * h_sym);
    let expected_d1 = 50.0 / 1.10;
    let expected_d2 = -50.0 / (1.10 * 1.10);

    let mut cube_d2 = NpvCube::new(1, vec![1.0], 2);
    cube_d2.set(0, 0, 0, Dual2::<1>::from_value(100.0));
    cube_d2.set(0, 0, 1, Dual2::<1>::from_value(-100.0));
    let rep_d2 = compute_bilateral_xva(
        &cube_d2,
        None,
        &[Dual2::from_value(1.0)],
        &[Dual2::from_value(1.0)],
        &[Dual2::from_value(1.0)],
        &BilateralFundingSpec {
            lgd_counterparty: Dual2::from_value(0.0),
            lgd_own: Dual2::from_value(0.0),
            funding_borrow_spread: Dual2::variable(0.10, 0),
            funding_lend_spread: Dual2::from_value(0.10),
            collateral_pay_spread: Dual2::from_value(0.0),
            collateral_rec_spread: Dual2::from_value(0.0),
            close_out: XvaCloseOutConvention::Replacement,
        },
    );
    assert!(rep_d2.total_xva.val.abs() < 1e-14);
    assert!((rep_d2.total_xva.d1[0] - expected_d1).abs() < 1e-13);
    assert!((rep_d2.total_xva.d1[0] - fd_sym_total).abs() < 1e-11);
    assert!((rep_d2.total_xva.d2[0][0] - expected_d2).abs() < 1e-12);
    assert!((rep_d2.fba.d1[0] - 0.05 * expected_d1).abs() < 1e-13);
    assert!((rep_d2.fba.d2[0][0] - 0.05 * expected_d2).abs() < 1e-12);

    // 2. Coarse 5Y stressed step (dt = 5.0, S_C = 0.60, s_b = 0.04):
    // Dual, Dual2 (1st & 2nd order), and ArenaTape match central FD to < 1e-11.
    let eval_stressed = |sb: f64, sc: f64, v0: f64| {
        let mut cube = NpvCube::new(1, vec![5.0], 4);
        cube.set(0, 0, 0, v0);
        cube.set(0, 0, 1, 0.25);
        cube.set(0, 0, 2, -0.30);
        cube.set(0, 0, 3, -0.90);
        let spec = BilateralFundingSpec {
            lgd_counterparty: 0.60,
            lgd_own: 0.60,
            funding_borrow_spread: sb,
            funding_lend_spread: 0.02,
            collateral_pay_spread: 0.002,
            collateral_rec_spread: 0.001,
            close_out: XvaCloseOutConvention::Replacement,
        };
        compute_bilateral_xva(&cube, None, &[0.85], &[sc], &[0.85], &spec)
    };
    fn run_stressed<T: Real>(sb: T, sc: T, v0: T) -> ql_xva::BilateralXvaReport<T> {
        let mut cube = NpvCube::new(1, vec![5.0], 4);
        cube.set(0, 0, 0, v0);
        cube.set(0, 0, 1, T::from_f64(0.25));
        cube.set(0, 0, 2, T::from_f64(-0.30));
        cube.set(0, 0, 3, T::from_f64(-0.90));
        let spec = BilateralFundingSpec {
            lgd_counterparty: T::from_f64(0.60),
            lgd_own: T::from_f64(0.60),
            funding_borrow_spread: sb,
            funding_lend_spread: T::from_f64(0.02),
            collateral_pay_spread: T::from_f64(0.002),
            collateral_rec_spread: T::from_f64(0.001),
            close_out: XvaCloseOutConvention::Replacement,
        };
        compute_bilateral_xva(
            &cube,
            None,
            &[T::from_f64(0.85)],
            &[sc],
            &[T::from_f64(0.85)],
            &spec,
        )
    }

    let base = [0.04, 0.60, 1.20];
    let rep_f64 = eval_stressed(base[0], base[1], base[2]);
    let rep_d1 = run_stressed(
        Dual::<3>::variable(base[0], 0),
        Dual::<3>::variable(base[1], 1),
        Dual::<3>::variable(base[2], 2),
    );
    let rep_d2 = run_stressed(
        Dual2::<3>::variable(base[0], 0),
        Dual2::<3>::variable(base[1], 1),
        Dual2::<3>::variable(base[2], 2),
    );
    let (tv_val, tv_grad) =
        TapeScope::value_and_gradient(&base, |xs| run_stressed(xs[0], xs[1], xs[2]).total_xva);

    assert!((rep_d1.total_xva.val - rep_f64.total_xva).abs() < 1e-14);
    assert!((rep_d2.total_xva.val - rep_f64.total_xva).abs() < 1e-14);
    assert!((tv_val - rep_f64.total_xva).abs() < 1e-14);

    let h = 2e-6;
    for j in 0..3 {
        let mut xp = base;
        let mut xm = base;
        xp[j] += h;
        xm[j] -= h;
        let fd = (eval_stressed(xp[0], xp[1], xp[2]).total_xva
            - eval_stressed(xm[0], xm[1], xm[2]).total_xva)
            / (xp[j] - xm[j]);
        assert!(
            (rep_d1.total_xva.d[j] - fd).abs() < 1e-11,
            "Dual lane {j}: ad={} vs fd={fd}",
            rep_d1.total_xva.d[j]
        );
        assert!(
            (rep_d2.total_xva.d1[j] - fd).abs() < 1e-11,
            "Dual2 d1 lane {j}: ad={} vs fd={fd}",
            rep_d2.total_xva.d1[j]
        );
        assert!(
            (tv_grad[j] - fd).abs() < 1e-11,
            "TapeVar lane {j}: ad={} vs fd={fd}",
            tv_grad[j]
        );
        assert!((rep_d1.total_xva.d[j] - rep_d2.total_xva.d1[j]).abs() < 1e-14);
        assert!((tv_grad[j] - rep_d1.total_xva.d[j]).abs() < 1e-14);

        // Verify Dual2 Hessian against central FD of Dual first derivatives.
        let gp = run_stressed(
            Dual::<3>::variable(xp[0], 0),
            Dual::<3>::variable(xp[1], 1),
            Dual::<3>::variable(xp[2], 2),
        )
        .total_xva
        .d;
        let gm = run_stressed(
            Dual::<3>::variable(xm[0], 0),
            Dual::<3>::variable(xm[1], 1),
            Dual::<3>::variable(xm[2], 2),
        )
        .total_xva
        .d;
        for i in 0..3 {
            let fd2 = (gp[i] - gm[i]) / (xp[j] - xm[j]);
            assert!(
                (rep_d2.total_xva.d2[i][j] - fd2).abs() < 1e-10,
                "Dual2 d2[{i}][{j}]: ad={} vs fd2={fd2}",
                rep_d2.total_xva.d2[i][j]
            );
        }
    }
}

#[test]
fn saccr_canonical_fx_netting_and_zero_norm_ad_kink_preservation() {
    use ql_ad::{Real, TapeScope, TapeVar};
    use ql_xva::{
        SaCcrAssetClass, SaCcrNettingSet, SaCcrOptionSpec, SaCcrTrade, try_compute_sa_ccr_ead,
    };

    let make_fx = |pair: &str, is_long: bool, notional: f64| SaCcrTrade {
        mtm: 0.0,
        notional,
        maturity: 1.0,
        asset_class: SaCcrAssetClass::Fx { pair: pair.into() },
        is_long_primary: is_long,
        option_spec: None,
    };
    let make_ns = |trades| SaCcrNettingSet {
        trades,
        collateral: 0.0,
        is_margined: false,
        threshold: 0.0,
        mta: 0.0,
        nica: 0.0,
        mpor_years: 0.04,
    };

    // 1. "EUR/USD" long + "EURUSD" short net to zero.
    let net_fmt = try_compute_sa_ccr_ead(&make_ns(vec![
        make_fx("EUR/USD", true, 1_000_000.0),
        make_fx("EURUSD", false, 1_000_000.0),
    ]))
    .unwrap();
    assert_eq!(net_fmt.add_on_fx, 0.0);

    // 2. "EUR/USD" long + inverted "USD/EUR" long represent opposite positions and net to zero.
    let net_inv = try_compute_sa_ccr_ead(&make_ns(vec![
        make_fx("EUR/USD", true, 1_000_000.0),
        make_fx("USD/EUR", true, 1_000_000.0),
    ]))
    .unwrap();
    assert_eq!(net_inv.add_on_fx, 0.0);

    // 3. "EUR/USD" long + inverted "USD/EUR" short point in the same direction (2x add-on).
    let single =
        try_compute_sa_ccr_ead(&make_ns(vec![make_fx("EUR/USD", true, 1_000_000.0)])).unwrap();
    let same_dir = try_compute_sa_ccr_ead(&make_ns(vec![
        make_fx("EUR/USD", true, 1_000_000.0),
        make_fx("usd-eur", false, 1_000_000.0),
    ]))
    .unwrap();
    assert!((same_dir.add_on_fx - 2.0 * single.add_on_fx).abs() < 1e-12);

    // 4. FX options on inverted quotes flip signed delta into the canonical hedging set.
    let opt = SaCcrOptionSpec {
        underlying_price: 1.0,
        strike: 1.0,
        expiry: 1.0,
        supervisory_vol: 0.15,
        shift: 0.0,
        is_call: true,
        is_bought: true,
    };
    let net_opt = try_compute_sa_ccr_ead(&make_ns(vec![
        SaCcrTrade {
            mtm: 0.0,
            notional: 500_000.0,
            maturity: 1.0,
            asset_class: SaCcrAssetClass::Fx {
                pair: "EUR/USD".into(),
            },
            is_long_primary: true,
            option_spec: Some(opt),
        },
        SaCcrTrade {
            mtm: 0.0,
            notional: 500_000.0,
            maturity: 1.0,
            asset_class: SaCcrAssetClass::Fx {
                pair: "USD/EUR".into(),
            },
            is_long_primary: true,
            option_spec: Some(opt),
        },
    ]))
    .unwrap();
    assert!(net_opt.add_on_fx.abs() < 1e-12);

    // 5. Hedged zero-norm kinks preserve TapeVar active derivative attachment without dropping to constant.
    let guard = TapeScope::guard();
    let tv_n = TapeScope::with_active(|t| t.input(100.0));
    let tv_z = TapeVar::from_f64(0.0);
    let hedged_ns = SaCcrNettingSet {
        trades: vec![
            SaCcrTrade {
                mtm: tv_z,
                notional: tv_n,
                maturity: 2.0,
                asset_class: SaCcrAssetClass::InterestRate {
                    ccy: "USD".into(),
                    start_time: 0.0,
                    end_time: 2.0,
                },
                is_long_primary: true,
                option_spec: None,
            },
            SaCcrTrade {
                mtm: tv_z,
                notional: TapeVar::from_f64(100.0),
                maturity: 2.0,
                asset_class: SaCcrAssetClass::InterestRate {
                    ccy: "USD".into(),
                    start_time: 0.0,
                    end_time: 2.0,
                },
                is_long_primary: false,
                option_spec: None,
            },
            SaCcrTrade {
                mtm: tv_z,
                notional: tv_n,
                maturity: 1.0,
                asset_class: SaCcrAssetClass::Credit {
                    entity: "ACME".into(),
                    is_index: false,
                    supervisory_factor: 0.0054,
                },
                is_long_primary: true,
                option_spec: None,
            },
            SaCcrTrade {
                mtm: tv_z,
                notional: TapeVar::from_f64(100.0),
                maturity: 1.0,
                asset_class: SaCcrAssetClass::Credit {
                    entity: "ACME".into(),
                    is_index: false,
                    supervisory_factor: 0.0054,
                },
                is_long_primary: false,
                option_spec: None,
            },
            SaCcrTrade {
                mtm: tv_z,
                notional: tv_n,
                maturity: 1.0,
                asset_class: SaCcrAssetClass::Commodity {
                    hedging_set: "Energy".into(),
                    sub_class: "Crude".into(),
                    supervisory_factor: 0.18,
                },
                is_long_primary: true,
                option_spec: None,
            },
            SaCcrTrade {
                mtm: tv_z,
                notional: TapeVar::from_f64(100.0),
                maturity: 1.0,
                asset_class: SaCcrAssetClass::Commodity {
                    hedging_set: "Energy".into(),
                    sub_class: "Crude".into(),
                    supervisory_factor: 0.18,
                },
                is_long_primary: false,
                option_spec: None,
            },
        ],
        collateral: tv_z,
        is_margined: false,
        threshold: tv_z,
        mta: tv_z,
        nica: tv_z,
        mpor_years: 0.04,
    };
    let rep = try_compute_sa_ccr_ead(&hedged_ns).unwrap();
    assert_eq!(rep.add_on_ir.val(), 0.0);
    assert_eq!(rep.add_on_credit.val(), 0.0);
    assert_eq!(rep.add_on_commodity.val(), 0.0);
    assert!(rep.add_on_ir.has_nonzero_derivative_lanes());
    assert!(rep.add_on_credit.has_nonzero_derivative_lanes());
    assert!(rep.add_on_commodity.has_nonzero_derivative_lanes());
    assert!(rep.ead.all_lanes_finite());
    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}

#[test]
fn ba_cva_proxy_hedge_distinct_rw_and_tape_rollback() {
    use ql_ad::{Dual, Real, TapeScope, TapeVar};
    use ql_xva::{
        BaCvaCounterpartySpec, BaCvaCounterpartySpecWithHedgeRw, BaCvaPortfolioSpec,
        BaCvaPortfolioSpecWithHedgeRw, BaCvaSingleNameHedge, BaCvaSingleNameHedgeWithRw,
        SaCcrEadError, try_compute_ba_cva_capital, try_compute_ba_cva_capital_with_hedge_rw,
    };

    // 1. Distinct eligible proxy-hedge risk weight RW_h (MAR50.23) differs from counterparty RW_c
    //    and matches analytical formula + Dual<1> sensitivity vs central FD.
    let eval_with_rw = |rw_h: f64, eligible: bool| {
        let spec = BaCvaPortfolioSpecWithHedgeRw {
            counterparties: vec![BaCvaCounterpartySpecWithHedgeRw {
                risk_weight: 0.05,
                effective_maturity: 3.0,
                ead: 10_000_000.0,
                single_name_hedges: vec![BaCvaSingleNameHedgeWithRw {
                    notional: 4_000_000.0,
                    maturity: 2.5,
                    hedge_correlation: 0.80,
                    reference_risk_weight: rw_h,
                    eligible,
                }],
            }],
            index_hedges: vec![],
            hurdle_rate: 0.10,
            risk_free_rate: 0.02,
        };
        try_compute_ba_cva_capital_with_hedge_rw(&spec).unwrap()
    };

    let res_proxy = eval_with_rw(0.03, true);
    let res_same_rw = eval_with_rw(0.05, true);
    let res_ineligible = eval_with_rw(0.03, false);

    // Ineligible proxy hedge provides zero relief: k_hedged == k_reduced.
    assert!((res_ineligible.report.k_hedged - res_ineligible.report.k_reduced).abs() < 1e-12);
    // Lower reference RW_h gives smaller hedge relief than RW_c = 0.05.
    assert!(res_proxy.report.k_hedged > res_same_rw.report.k_hedged);
    assert!(res_proxy.report.k_hedged < res_ineligible.report.k_hedged);

    // Closed-form MAR50.23 check.
    let df_c = (1.0 - (-0.05 * 3.0_f64).exp()) / (0.05 * 3.0);
    let df_h = (1.0 - (-0.05 * 2.5_f64).exp()) / (0.05 * 2.5);
    let scva = 0.05 * 3.0 * 10_000_000.0 * df_c / 1.4;
    let h_term = 0.03 * 2.5 * 4_000_000.0 * df_h;
    let net_c = scva - 0.80 * h_term;
    let hma = (1.0 - 0.64) * h_term * h_term;
    let expected_k_hedged = (net_c * net_c + hma).sqrt();
    assert!(
        (res_proxy.report.k_hedged - expected_k_hedged).abs() < 1e-12 * expected_k_hedged.max(1.0)
    );

    // Dual<1> derivative wrt RW_h matches central FD.
    let d_spec = BaCvaPortfolioSpecWithHedgeRw {
        counterparties: vec![BaCvaCounterpartySpecWithHedgeRw {
            risk_weight: Dual::<1>::from_value(0.05),
            effective_maturity: Dual::from_value(3.0),
            ead: Dual::from_value(10_000_000.0),
            single_name_hedges: vec![BaCvaSingleNameHedgeWithRw {
                notional: Dual::from_value(4_000_000.0),
                maturity: Dual::from_value(2.5),
                hedge_correlation: 0.80,
                reference_risk_weight: Dual::variable(0.03, 0),
                eligible: true,
            }],
        }],
        index_hedges: vec![],
        hurdle_rate: Dual::from_value(0.10),
        risk_free_rate: Dual::from_value(0.02),
    };
    let d_res = try_compute_ba_cva_capital_with_hedge_rw(&d_spec).unwrap();
    let h = 1e-6;
    let fd = (eval_with_rw(0.03 + h, true).report.capital_charge
        - eval_with_rw(0.03 - h, true).report.capital_charge)
        / (2.0 * h);
    assert!((d_res.report.capital_charge.d[0] - fd).abs() < 1e-6 * fd.abs().max(1.0));

    // Legacy From conversion parity with try_compute_ba_cva_capital.
    let legacy = BaCvaPortfolioSpec {
        counterparties: vec![BaCvaCounterpartySpec {
            risk_weight: 0.05,
            effective_maturity: 3.0,
            ead: 10_000_000.0,
            single_name_hedges: vec![BaCvaSingleNameHedge {
                notional: 4_000_000.0,
                maturity: 2.5,
                hedge_correlation: 0.80,
            }],
        }],
        index_hedges: vec![],
        hurdle_rate: 0.10,
        risk_free_rate: 0.02,
    };
    let legacy_rep = try_compute_ba_cva_capital(&legacy).unwrap();
    let promoted_rep =
        try_compute_ba_cva_capital_with_hedge_rw(&BaCvaPortfolioSpecWithHedgeRw::from(&legacy))
            .unwrap();
    assert!((legacy_rep.report.capital_charge - promoted_rep.report.capital_charge).abs() < 1e-12);

    // 2. TapeScope rollback on Err for invalid proxy-hedge RW_h and overflow.
    let guard = TapeScope::guard();
    let tv_one = TapeScope::with_active(|t| t.input(1.0));
    let tv_neg = TapeScope::with_active(|t| t.input(-0.02));
    let tv_max = TapeScope::with_active(|t| t.input(f64::MAX));
    let before = TapeScope::with_active(|t| t.len());
    let bad_rw = BaCvaPortfolioSpecWithHedgeRw {
        counterparties: vec![BaCvaCounterpartySpecWithHedgeRw {
            risk_weight: tv_one,
            effective_maturity: tv_one,
            ead: tv_one,
            single_name_hedges: vec![BaCvaSingleNameHedgeWithRw {
                notional: tv_one,
                maturity: tv_one,
                hedge_correlation: 0.8,
                reference_risk_weight: tv_neg,
                eligible: true,
            }],
        }],
        index_hedges: vec![],
        hurdle_rate: tv_one,
        risk_free_rate: TapeVar::from_f64(0.02),
    };
    assert!(matches!(
        try_compute_ba_cva_capital_with_hedge_rw(&bad_rw),
        Err(SaCcrEadError::InvalidParameter(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let mut wide_spec = BaCvaPortfolioSpecWithHedgeRw {
        counterparties: vec![BaCvaCounterpartySpecWithHedgeRw {
            risk_weight: tv_one,
            effective_maturity: tv_one,
            ead: tv_max,
            single_name_hedges: vec![BaCvaSingleNameHedgeWithRw {
                notional: tv_max,
                maturity: tv_one,
                hedge_correlation: 0.5,
                reference_risk_weight: tv_one,
                eligible: true,
            }],
        }],
        index_hedges: vec![],
        hurdle_rate: tv_one,
        risk_free_rate: TapeVar::from_f64(0.02),
    };
    // The hedge and EAD at MAX still give finite capital. Scale the output
    // before reverse differentiation since the unscaled shared-input slope
    // exceeds MAX even though both reported amounts fit.
    let r = try_compute_ba_cva_capital_with_hedge_rw(&wide_spec)
        .unwrap()
        .report;
    let df = -(-0.05_f64).exp_m1() / 0.05;
    let red = df / 1.4;
    let hedged = (red - 0.5 * df).hypot(0.75_f64.sqrt() * df);
    let capital = 0.65 * (0.25 * red + 0.75 * hedged);
    let unit_c = r.capital_charge / f64::MAX;
    let unit_k = r.kva_charge / f64::MAX;
    let g = (-0.05_f64).exp() / df;
    assert!((unit_c.val() - capital).abs() < 1e-14);
    assert!((unit_k.val() - capital * 0.98 * df).abs() < 1e-14);
    let dc = TapeScope::gradient_from(unit_c).gradient(tv_one);
    let dk = TapeScope::gradient_from(unit_k).gradient(tv_one);
    assert!((dc - capital * (1. + g)).abs() < 1e-13);
    assert!((dk - capital * 0.98 * df * (1. + 2. * g + 1. / 0.98)).abs() < 1e-13);

    // Doubling maturity makes the stand-alone CVA genuinely unrepresentable.
    wide_spec.counterparties[0].effective_maturity = TapeVar::from_f64(2.);
    let before = TapeScope::with_active(|t| t.len());
    assert!(try_compute_ba_cva_capital_with_hedge_rw(&wide_spec).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // Zero-norm BA-CVA kink preserves active TapeVar lane attachment.
    let zero_ead = TapeScope::with_active(|t| t.input(0.0));
    let zero_kink = try_compute_ba_cva_capital_with_hedge_rw(&BaCvaPortfolioSpecWithHedgeRw {
        counterparties: vec![BaCvaCounterpartySpecWithHedgeRw {
            risk_weight: tv_one,
            effective_maturity: tv_one,
            ead: zero_ead,
            single_name_hedges: vec![],
        }],
        index_hedges: vec![],
        hurdle_rate: tv_one,
        risk_free_rate: TapeVar::from_f64(0.02),
    })
    .unwrap();
    assert!(zero_kink.non_differentiable);
    assert_eq!(zero_kink.report.k_reduced.val(), 0.0);
    assert!(zero_kink.report.k_reduced.has_nonzero_derivative_lanes());
    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}

#[test]
fn collateral_settles_after_positive_lags_and_accrues_only_settled_balances() {
    use ql_ad::Dual2;
    use ql_xva::{
        CollateralAccountConfig as Account, simulate_collateral_account_cube as simulate,
    };

    for (lag, observation) in [(5e-13, 2e-13), (1.0_f64.next_up(), 1.0)] {
        let mut cube = NpvCube::new(1, vec![0.0, observation, lag], 1);
        cube.data.fill(100.0);
        let result = simulate(&cube, &Account::zero_threshold(lag)).unwrap();
        assert_eq!(result.collateral_cube.data, [0.0, 0.0, 100.0]);
    }

    // Two open calls. The first earns 3/4 year of interest, the second 1/2.
    let mut cube = NpvCube::new(1, vec![0.0, 0.25, 1.25], 1);
    cube.data.copy_from_slice(&[100.0, 140.0, 140.0]);
    let account = Account::zero_threshold(0.5).with_accrual_rate(0.04);
    let balances = simulate(&cube, &account).unwrap().collateral_cube.data;
    let expected = 100.0 * 0.03_f64.exp() + 40.0 * 0.02_f64.exp();
    assert_eq!(&balances[..2], &[0.0, 0.0]);
    assert!((balances[2] - expected).abs() < 5e-14);

    let mut cube = NpvCube::new(1, vec![1.0], 1);
    for v in [1e308, -1e308] {
        cube.data[0] = v;
        let account = Account::zero_threshold(0.0)
            .with_independent_amount(v)
            .with_thresholds(1e308, 1e308);
        assert_eq!(simulate(&cube, &account).unwrap().collateral_cube.data, [v]);
    }
    cube.data[0] = 1.0;
    let account = Account::zero_threshold(0.0).with_initial_balance(1e20);
    assert_eq!(
        simulate(&cube, &account).unwrap().collateral_cube.data,
        [1.0]
    );

    let d = Dual2::<1>::from_value;
    let cube = NpvCube::new(1, vec![1.0], 1);
    let account = Account::zero_threshold(0.0)
        .with_initial_balance(d(1e-310))
        .with_mtas(d(1e10), d(1e10))
        .with_accrual_rate(Dual2::variable(720.0, 0));
    let balance = simulate(&cube, &account).unwrap().collateral_cube.data[0];
    let expected = (1e-310 * 360.0_f64.exp()) * 360.0_f64.exp();
    for x in [balance.val, balance.d1[0], balance.d2[0][0]] {
        assert!((x / expected - 1.0).abs() < 5e-16);
    }
}

mod closeout_allocation {
    use super::*;
    use ql_ad::{Dual2, TapeScope, TapeVar};
    use ql_xva::{
        BilateralFundingSpec, CollateralAllocationError, XvaAllocationMethod as Method,
        XvaCloseOutConvention, compute_bilateral_xva, try_allocate_netting_set_xva as allocate,
    };

    fn funding<T: Real>(spread: T) -> BilateralFundingSpec<T> {
        BilateralFundingSpec {
            lgd_counterparty: T::one(),
            lgd_own: T::one(),
            funding_borrow_spread: spread,
            funding_lend_spread: spread,
            collateral_pay_spread: T::zero(),
            collateral_rec_spread: T::zero(),
            close_out: XvaCloseOutConvention::Replacement,
        }
    }

    fn flat<T: Real>(v: T) -> NpvCube<T> {
        let mut cube = NpvCube::new(1, vec![1.0], 8);
        cube.data.fill(v);
        cube
    }

    #[test]
    fn one_period_fixed_point_charges_and_exposures_use_the_same_shift() {
        for (v, df, spread) in [
            (1.0, 1.0, 0.0),
            (-1.0, 1.0, 6.0),
            (1e-20, 1.0, 0.0),
            (1.0, 1e-20, 0.0),
            (1.0, 1e308, 0.0),
        ] {
            let lambda = 0.8 + spread * 0.2 * 0.2;
            let expected = df * v * lambda / (1.0 + lambda);
            let cube = flat(v);
            let spec = funding(spread);
            let report = compute_bilateral_xva(&cube, None, &[df], &[0.2], &[0.2], &spec);
            assert!((report.total_xva / expected - 1.0).abs() < 2e-15);
            for method in [
                Method::MarginalPykhtinRosen,
                Method::RelativeFairValueNet,
                Method::RelativeFairValueGross,
                Method::IncrementalStandalone,
            ] {
                let r = allocate(
                    std::slice::from_ref(&cube),
                    None,
                    &[df],
                    &[0.2],
                    &[0.2],
                    0.0,
                    0.0,
                    &spec,
                    method,
                )
                .unwrap();
                let trade = &r.trade_allocations[0];
                assert!((r.netting_set_xva.total_xva / expected - 1.0).abs() < 2e-15);
                assert!((trade.total_xva / expected - 1.0).abs() < 2e-15);
                assert_eq!(r.netting_set_epe, trade.allocated_epe);
                assert_eq!(r.netting_set_ene, trade.allocated_ene);
            }
        }
    }

    #[test]
    fn implicit_derivatives_and_failed_solve_tape_rollback() {
        let d = Dual2::<1>::from_value;
        let pd = Dual2::variable(0.8, 0);
        let r = allocate(
            &[flat(d(1.0))],
            None,
            &[d(1.0)],
            &[d(1.0) - pd],
            &[d(1.0)],
            d(0.0),
            d(0.0),
            &funding(d(0.0)),
            Method::MarginalPykhtinRosen,
        )
        .unwrap();
        for x in [r.netting_set_xva.cva, r.trade_allocations[0].cva] {
            assert!((x.d1[0] - 1.0 / 1.8_f64.powi(2)).abs() < 1e-15);
            assert!((x.d2[0][0] + 2.0 / 1.8_f64.powi(3)).abs() < 1e-15);
        }

        // At zero the strict allocation split leaves both sides inactive.
        let r = allocate(
            &[flat(Dual2::variable(0.0, 0))],
            None,
            &[d(1.0)],
            &[d(0.2)],
            &[d(1.0)],
            d(0.0),
            d(0.0),
            &funding(d(0.0)),
            Method::MarginalPykhtinRosen,
        )
        .unwrap();
        assert_eq!(r.netting_set_epe[0].d1, [0.0]);
        assert_eq!(r.trade_allocations[0].allocated_ene[0].d1, [0.0]);

        // At spread -1 the equation u = -(1-u) has no solution.
        let _scope = TapeScope::guard();
        let trade = flat(TapeScope::with_active(|t| t.input(1.0)));
        let before = TapeScope::with_active(|t| t.len());
        let one = TapeVar::one();
        let zero = TapeVar::zero();
        let err = allocate(
            &[trade],
            None,
            &[one],
            &[one],
            &[one],
            zero,
            zero,
            &funding(-one),
            Method::MarginalPykhtinRosen,
        )
        .unwrap_err();
        assert!(matches!(
            err,
            CollateralAllocationError::InvalidAllocationInput(_)
        ));
        assert_eq!(TapeScope::with_active(|t| t.len()), before);
    }

    #[test]
    fn finite_profiles_and_relative_weights_when_partial_sums_overflow() {
        let mut spec = funding(0.0);
        spec.close_out = XvaCloseOutConvention::RiskFree;
        spec.collateral_pay_spread = 0.5;
        let trades = [flat(1e308), flat(1e308), flat(-1e308)];
        for method in [Method::RelativeFairValueGross, Method::RelativeFairValueNet] {
            let r = allocate(
                &trades,
                Some(&flat(5e307)),
                &[1.0],
                &[0.2],
                &[1.0],
                0.0,
                0.0,
                &spec,
                method,
            )
            .unwrap();
            assert_eq!(r.netting_set_epe[0], 5e307);
            let allocations = &r.trade_allocations;
            let epe = allocations.iter().map(|t| t.allocated_epe[0]).sum::<f64>();
            let colva = allocations.iter().map(|t| t.colva).sum::<f64>();
            assert!((epe / 5e307 - 1.0).abs() < 1e-15);
            assert!((colva / 5e306 - 1.0).abs() < 1e-15);
            assert!(allocations.iter().all(|t| t.standalone_cva.is_finite()));
        }
        let mut cube = flat(1e308);
        cube.times[0] = 0.0;
        let r = allocate(
            &[cube],
            None,
            &[1.0],
            &[1.0],
            &[1.0],
            0.0,
            0.0,
            &spec,
            Method::MarginalPykhtinRosen,
        )
        .unwrap();
        assert_eq!(r.netting_set_epe[0], 1e308);
        assert_eq!(r.trade_allocations[0].allocated_epe[0], 1e308);
    }
}

#[test]
fn mpor_retains_the_threshold_and_unpaid_coupon_after_large_offsetting_marks() {
    use ql_xva::{CsaSpec, MporCollateralSpec, compute_mpor_xva};
    let curve = FlatForwardCurve::new(Date::EPOCH, 0.);
    let mut cube = NpvCube::new(1, vec![1., 2.], 2);
    cube.data = vec![1e20, -1e20, 1e20, -1e20];
    let s = MporCollateralSpec {
        csa: CsaSpec {
            threshold_cpty: 4.,
            threshold_self: 6.,
            mta: 0.,
        },
        mpor_years: 1.,
        unpaid_cashflow_weight: 1.,
    };
    let r = compute_mpor_xva(&cube, Some(&[0., 2.]), &curve, &s, 0.01, 0.6, 0.02, 0.6, 0.);
    assert_eq!(r.ee[1], 3.);
    assert_eq!(r.ene[1], -2.);
}

#[test]
fn mpor_interpolates_short_intervals_and_keeps_unpaid_cashflows() {
    use ql_xva::{MporCollateralSpec, compute_mpor_xva};
    for dt in [1.0, 5e-13] {
        let mut cube = NpvCube::new(1, vec![dt, 2.0 * dt], 1);
        cube.data.copy_from_slice(&[100., 200.]);
        let s = MporCollateralSpec {
            csa: CsaSpec {
                threshold_cpty: 0.,
                threshold_self: 0.,
                mta: 0.,
            },
            mpor_years: 0.5 * dt,
            unpaid_cashflow_weight: 1.,
        };
        let curve = FlatForwardCurve::new(Date::EPOCH, 0.);
        let report = compute_mpor_xva(&cube, Some(&[1., 2.]), &curve, &s, 0.01, 0.6, 0.02, 0.6, 0.);
        for (e, expected) in report.ee.into_iter().zip([51.0, 52.0]) {
            assert!((e - expected).abs() < 5e-14);
        }
    }
}

#[test]
fn flat_kva_applies_the_quoted_risk_weight_once() {
    let curve = FlatForwardCurve::new(Date::EPOCH, 0.);
    let mut cube = NpvCube::new(1, vec![1.], 1);
    cube.data[0] = 100.;
    let csa = CsaSpec {
        threshold_cpty: 90.,
        threshold_self: 0.,
        mta: 10.,
    };
    let kva = ql_xva::compute_kva(
        &cube,
        &curve,
        Some(&csa),
        0.,
        0.,
        0.5,
        0.08,
        0.1,
        Some(&[10.]),
    );
    common::assert_rel_close(kva, 1.4 * 100. * 0.5 * 0.08 * 0.1, 1e-14);
}

#[test]
fn balance_sheet_funding_transfer_equals_the_charge_after_the_capital_offset() {
    use ql_xva::{
        AlbaneseCrepeyMporBalanceSheetSpec,
        compute_albanese_crepey_mpor_and_balance_sheet_xva as value,
    };
    let mut s = AlbaneseCrepeyMporBalanceSheetSpec {
        exposure_times: vec![0., 1.],
        clean_mtm_profile: vec![1e10, 4.],
        portfolio_vol_profile: vec![0.; 2],
        scheduled_cashflows_in_mpor: vec![0.; 2],
        mpor_years: 0.04,
        csa_threshold: 100.,
        risk_free_rate: 0.,
        cpty_hazard_rate: 0.02,
        cpty_lgd: 0.6,
        bank_hazard_rate: 0.03,
        bank_lgd: 0.6,
        economic_capital_profile: vec![1e10, 1.],
        hurdle_rate: 0.10,
        initial_margin_profile: vec![1e10, 0.2],
        im_funding_spread: 0.01,
    };
    let r = value(&s);
    assert_eq!(r.classical_mpor_epe_profile[1], 4.);
    assert_eq!(r.sticky_mpor_epe_profile, r.classical_mpor_epe_profile);
    assert_eq!(r.mpor_coupon_spike_cva_amplification, 0.);
    common::assert_rel_close(
        r.classical_mpor_cva,
        4. * 0.6 * (-(-0.02_f64).exp_m1()),
        1e-14,
    );
    common::assert_rel_close(
        r.unadjusted_fca_without_capital_offset,
        0.03 * 0.6 * 4.,
        1e-14,
    );
    common::assert_rel_close(r.albanese_crepey_shareholder_fca, 0.03 * 0.6 * 3., 1e-14);
    assert_eq!(
        r.creditor_fda_wealth_transfer,
        r.albanese_crepey_shareholder_fca
    );
    assert_eq!(r.kva, 0.10);
    assert_eq!(r.mva, 0.002);
    s.clean_mtm_profile[1] = 0.;
    let r = value(&s);
    assert_eq!(r.classical_mpor_cva, 0.);
    assert_eq!(r.sticky_mpor_cva, 0.);
    assert_eq!(r.creditor_fda_wealth_transfer, 0.);
    assert_eq!(r.mpor_coupon_spike_cva_amplification, 0.);
}

fn symmetric_replication() -> ql_xva::AsymmetricRateXvaBandSpec {
    ql_xva::AsymmetricRateXvaBandSpec {
        maturity: 2.,
        num_steps: 4,
        clean_claim_value: 10.,
        clean_delta_notional: 5.,
        asset_vol: 0.25,
        collateral_alpha: 0.5,
        dividend_discount_rate: 0.02,
        repo_lend_rate: 0.02,
        repo_borrow_rate: 0.02,
        funding_lend_rate: 0.02,
        funding_borrow_rate: 0.02,
        collateral_lend_rate: 0.02,
        collateral_borrow_rate: 0.02,
        own_bond_yield_mu_i: 0.04,
        cpty_bond_yield_mu_c: 0.06,
        own_lgd: 0.6,
        cpty_lgd: 0.4,
    }
}

#[test]
fn replication_band_respects_strict_measure_and_collateral_rate_conditions() {
    use ql_xva::compute_bichuch_capponi_sturm_xva_band as value;
    let mut s = symmetric_replication();
    assert!(value(&s).no_arbitrage_satisfied);
    s.dividend_discount_rate = 0.04;
    assert!(!value(&s).no_arbitrage_satisfied);
    s.dividend_discount_rate = 0.02;
    s.collateral_lend_rate = 0.021;
    assert!(!value(&s).no_arbitrage_satisfied);
    s.collateral_lend_rate = 0.02;
    s.own_bond_yield_mu_i = 0.02;
    assert!(!value(&s).no_arbitrage_satisfied);
}

#[test]
fn symmetric_replication_scales_with_the_claim_and_has_no_expiry_charge() {
    use ql_xva::compute_bichuch_capponi_sturm_xva_band as value;
    let duration = -(-0.12_f64).exp_m1() / 0.06;
    for scale in [1., 1e-20, 1e180] {
        let mut s = symmetric_replication();
        s.clean_claim_value *= scale;
        s.clean_delta_notional *= scale;
        let v = value(&s);
        let xva = -duration * 0.02 * 0.6 * 0.5 * s.clean_claim_value;
        for x in [
            v.symmetric_benchmark_xva,
            v.buyer_sub_hedging_xva,
            v.seller_super_hedging_xva,
        ] {
            common::assert_rel_close(x, xva, 1e-13);
        }
        common::assert_rel_close(v.replicating_stock_delta_adj, xva * 0.5, 1e-13);
        common::assert_rel_close(
            v.replicating_own_bond_units,
            (xva + 3. * scale) * 0.08_f64.exp(),
            1e-13,
        );
        common::assert_rel_close(v.replicating_cpty_bond_units, xva * 0.12_f64.exp(), 1e-13);
        assert_eq!(v.no_arbitrage_band_width, 0.);
        s.maturity = 0.;
        assert_eq!(value(&s).symmetric_benchmark_xva, 0.);
    }
}

#[test]
fn asymmetric_funding_step_satisfies_the_implicit_driver() {
    use ql_xva::compute_bichuch_capponi_sturm_xva_band as value;
    let mut s = symmetric_replication();
    s.own_bond_yield_mu_i = 0.55;
    s.cpty_bond_yield_mu_c = 0.55;
    s.own_lgd = 0.;
    s.cpty_lgd = 0.;
    s.funding_borrow_rate = 0.52;
    s.collateral_alpha = 0.;
    s.maturity = 8.;
    let r = value(&s);
    // In this scenario theta−u stays positive and each step is linear.
    let decay = (-0.81_f64 * 2.).exp();
    let a = (1. - decay) / 0.81;
    let mut buyer = 0.;
    for _ in 0..4 {
        buyer = (buyer * decay - a * 5.) / (1. - a * 0.25);
    }
    common::assert_rel_close(r.buyer_sub_hedging_xva, buyer, 1e-13);
    assert!(r.seller_super_hedging_xva.abs() < 1e-13);
}

#[test]
fn signed_replication_delta_matches_claim_bumps_on_both_branches() {
    use ql_xva::compute_bichuch_capponi_sturm_xva_band as value;
    let mut s = symmetric_replication();
    for mark in [-10., 10.] {
        let bump = 0.125;
        s.clean_claim_value = mark - bump;
        let down = value(&s).symmetric_benchmark_xva;
        s.clean_claim_value = mark + bump;
        let up = value(&s).symmetric_benchmark_xva;
        s.clean_claim_value = mark;
        let adj = value(&s).replicating_stock_delta_adj;
        common::assert_rel_close(
            adj,
            (up - down) * s.clean_delta_notional / (2. * bump),
            1e-12,
        );
    }
}

#[test]
fn signed_v15_buckets_preserve_small_active_net_positions() {
    use ql_ad::{Dual2, TapeScope};
    use ql_xva::SaCcrAssetClassV15::*;
    for class in [
        ForeignExchange,
        InterestRate,
        CreditSingleName,
        EquitySingleName,
        Commodity,
    ] {
        let run = |x: f64, zero_cash: bool| {
            let y = Dual2::<1>::variable(1., 0);
            let huge = if zero_cash {
                (y * y - 1.) * x
            } else {
                Dual2::from_f64(x)
            };
            let net = y * y;
            evaluate_v15(
                vec![
                    v15_trade("long", class, "hs", "rf", huge, 1., huge),
                    v15_trade("net", class, "hs", "rf", net, 1., net),
                    v15_trade("short", class, "hs", "rf", huge, -1., -huge),
                ],
                "cp",
                0.02,
                1.,
            )
        };
        let direct = run(0., false);
        for hedged in [run(1e17, false), run(1e17, true)] {
            for (a, b) in [
                (hedged.total_rc, direct.total_rc),
                (hedged.total_pfe, direct.total_pfe),
                (hedged.required_capital, direct.required_capital),
            ] {
                assert_eq!(a.val, b.val);
                assert_eq!(a.d1, b.d1);
                assert_eq!(a.d2, b.d2);
            }
            assert!(hedged.total_ead.d2[0][0] > 0.);
        }
    }
    let _scope = TapeScope::guard();
    let x = TapeScope::with_active(|t| t.input(1.));
    let huge = ql_ad::TapeVar::from_f64(1e17);
    let r = evaluate_v15(
        vec![
            v15_trade("long", ForeignExchange, "hs", "rf", huge, 1., huge),
            v15_trade("net", ForeignExchange, "hs", "rf", x, 1., x),
            v15_trade("short", ForeignExchange, "hs", "rf", huge, -1., -huge),
        ],
        "cp",
        0.02,
        1.,
    );
    assert_eq!(r.total_ead.val(), 1.456);
    assert!((TapeScope::gradient_from(r.total_ead).gradient(x) - 1.456).abs() < 2e-15);
}

#[test]
fn cross_class_right_derivative_and_mixed_only_nullspace_diagnostics() {
    use ql_ad::Dual2;
    use ql_xva::{
        CheckedCrossClassImModel, CheckedSensitivityImModel, SensitivityImFactor,
        SensitivityImStatus,
    };
    let class = |id: &str, threshold| {
        CheckedSensitivityImModel::new(
            vec![SensitivityImFactor {
                id: id.into(),
                risk_weight: 1.,
                concentration_threshold: threshold,
            }],
            &[vec![1.]],
        )
        .unwrap()
    };
    // Perfect negative dependence leaves |IM_ir - IM_credit| when equity is zero.
    let cross = |t| {
        CheckedCrossClassImModel::new(
            [class("ir", t), class("credit", None), class("eq", None)],
            [[1., -1., 0.], [-1., 1., 0.], [0., 0., 1.]],
        )
        .unwrap()
    };
    let adapter = cross(Some(1.)).into_sensitivity_model().unwrap();
    for s in [-1., 1.] {
        for d in [-1., 1.] {
            let at = [s, 1., 0.];
            let right = adapter
                .directional_derivative_at_nullspace(&at, &[d, 0., 0.])
                .unwrap();
            let bumped = adapter
                .evaluate_netted(&[s + d * 1e-7, 1., 0.])
                .unwrap()
                .margin
                / 1e-7;
            assert_eq!(right, if s == d { 1.5 } else { 1. });
            assert!((right - bumped).abs() < 1e-7);
        }
    }
    let (x, y) = (Dual2::<2>::variable(0., 0), Dual2::<2>::variable(0., 1));
    let c = Dual2::<2>::from_value;
    let m = cross(None);
    // |xy| has zero first lanes, but no unique mixed second derivative.
    let cusp = m.evaluate_netted(&[1. + x * y, c(1.), c(0.)]).unwrap();
    assert!(cusp.outer_nullspace && cusp.non_differentiable);
    assert_eq!(cusp.status, SensitivityImStatus::AtKink);
    let offset = m.evaluate_netted(&[1. + x * y, 1. + x * y, c(0.)]).unwrap();
    assert!(offset.outer_nullspace && !offset.non_differentiable);
}

#[test]
fn hw_offset_positions_preserve_single_swap_risk_in_cube_and_dim() {
    let curve = FlatForwardCurve::new(Date::EPOCH, 0.01);
    let hw = HullWhite1F {
        a: 0.03,
        sigma: 0.01,
    };
    let trade = |notional, is_payer| NettingSetSwap {
        notional,
        is_payer,
        fixed_rate: 0.,
        payment_times: vec![1.],
        accruals: vec![1.],
    };
    let unit = [trade(1., true)];
    let offset = [trade(1e18, true), unit[0].clone(), trade(1e18, false)];
    let t = [0., 0.25, 0.5, 1.];
    let price =
        |xs: &[NettingSetSwap]| try_simulate_hw1f_exposure_cube(&hw, &curve, xs, &t, 9, 8).unwrap();
    let direct = price(&unit);
    assert!(direct.get(0, 0, 0) > 0.);
    assert_eq!(price(&offset), direct);
    for calc in [
        compute_bruteforce_dim_and_mva,
        compute_chebyshev_dim_and_mva,
    ] {
        let dim = |xs: &[NettingSetSwap]| calc(&hw, &curve, xs, &t, 9, 5, 0.03, 8);
        let reference = dim(&unit);
        assert!(reference.mva > 0.);
        assert_eq!(dim(&offset), reference);
    }
}
