use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_curves::{FlatForwardCurve, YieldTermStructure};
use ql_models::{
    CrossAssetError, CrossAssetModel, IrLgm1fParametrization, LgmSwaptionPillar, LgmSwaptionQuote,
    LgmSwaptionVegaParConverter, SwaptionImpliedVolKind, calibrate_cam_ir_lgm1f_swaptions,
};
use ql_time::Date;
use ql_vol::{bachelier_greeks, black76_greeks};

#[test]
fn coterminal_strip_rejects_nonadvancing_steps_and_infinite_maturity() {
    for (maturity, step) in [(2., 1e-20), (f64::INFINITY, 0.5)] {
        let strip = LgmSwaptionPillar::<f64>::coterminal_atm_strip(&[1.], maturity, step);
        assert!(strip[0].payment_times.is_empty() && strip[0].accruals.is_empty());
    }
}

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= tol,
        "{label}: actual={actual} vs expected={expected}, diff={} (tol={tol})",
        (actual - expected).abs()
    );
}

#[test]
fn lgm_swaption_vega_par_lower_triangular_inverse_and_central_fd_normal_and_black() {
    let expiries = [1.0_f64, 2.0, 3.0, 5.0];
    let alpha_knots = vec![1.0, 2.0, 3.0];
    let alphas = vec![0.0085_f64, 0.0102, 0.0094, 0.0110];
    let rev_knots = vec![2.5];
    let reversions = vec![0.03_f64, 0.025];

    let ir = IrLgm1fParametrization::from_lgm_grids(
        &rev_knots,
        reversions.clone(),
        &alpha_knots,
        alphas.clone(),
    )
    .unwrap();
    let curve = FlatForwardCurve::new(Date(0), 0.035);
    let pillars = LgmSwaptionPillar::<f64>::coterminal_atm_strip(&expiries, 10.0, 1.0);

    let cam = CrossAssetModel::try_new(
        vec![ir.clone()],
        vec![],
        vec![],
        vec![],
        vec![],
        vec![],
        CrossAssetModel::identity_correlation(1),
    )
    .unwrap();

    for vol_kind in [
        SwaptionImpliedVolKind::Normal,
        SwaptionImpliedVolKind::Black,
    ] {
        let conv = LgmSwaptionVegaParConverter::try_new(&ir, &curve, &pillars, vol_kind).unwrap();
        let conv_cam =
            LgmSwaptionVegaParConverter::from_cam(&cam, 0, &curve, &pillars, vol_kind).unwrap();
        assert_eq!(conv, conv_cam);

        let n = expiries.len();
        let mut stale = conv.clone();
        let v = vec![1.; stale.option_times.len()];
        stale.option_times[1] = stale.option_times[0];
        assert!(matches!(
            stale.convert_model_alpha_sensi_to_par_vega(&v),
            Err(CrossAssetError::InvalidKnotTimes(_))
        ));
        stale.option_times[1] = conv.option_times[1];
        stale.dpardzero[1][1] = 0.;
        assert!(matches!(
            stale.convert_par_vega_to_model_alpha_sensi(&v),
            Err(CrossAssetError::CalibrationFailed { step: 1, .. })
        ));
        let mut broken = conv_cam;
        for bad in [1., f64::NAN] {
            broken.dzerodpar[0][1] = bad;
            assert!(
                broken
                    .convert_model_alpha_sensi_to_par_vega(&vec![1.; n])
                    .is_err()
            );
        }
        broken.dzerodpar[0][1] = 0.;
        for row in &mut broken.dzerodpar {
            row[0] = 1.;
        }
        let hedge = broken
            .convert_model_alpha_sensi_to_par_vega(&[1e16, 1., -1e16, 0.])
            .unwrap();
        assert_eq!(hedge[0], 1.);
        broken.dzerodpar[0].clear();
        let sens = vec![1.; n];
        assert!(matches!(
            broken.convert_model_alpha_sensi_to_par_vega(&sens),
            Err(CrossAssetError::ParameterLengthMismatch(_))
        ));
        broken.dpardzero.pop();
        assert!(matches!(
            broken.convert_par_vega_to_model_alpha_sensi(&sens),
            Err(CrossAssetError::ParameterLengthMismatch(_))
        ));
        // 1. Strict lower-triangular structure.
        for i in 0..n {
            for j in (i + 1)..n {
                assert_eq!(conv.dpardzero[i][j], 0.0);
                assert_eq!(conv.dzerodpar[i][j], 0.0);
            }
        }

        // 2. Exact inverse J * J^-1 == I and J^-1 * J == I.
        let j_mat = conv.dpardzero_f64();
        let j_inv = conv.dzerodpar_f64();
        let id_r = &j_mat * &j_inv;
        let id_l = &j_inv * &j_mat;
        for i in 0..n {
            for j in 0..n {
                let id = if i == j { 1.0 } else { 0.0 };
                assert_close(
                    id_r[(i, j)],
                    id,
                    1e-13,
                    &format!("{vol_kind:?} (J*J^-1)[{i},{j}]"),
                );
                assert_close(
                    id_l[(i, j)],
                    id,
                    1e-13,
                    &format!("{vol_kind:?} (J^-1*J)[{i},{j}]"),
                );
            }
        }

        // 3. Every Jacobian entry J[m][k] matches central-FD bump of alpha_k!
        let h = 1e-7_f64;
        for k in 0..n {
            let mut a_up = alphas.clone();
            let mut a_dn = alphas.clone();
            a_up[k] += h;
            a_dn[k] -= h;
            let ir_up = IrLgm1fParametrization::from_lgm_grids(
                &rev_knots,
                reversions.clone(),
                &alpha_knots,
                a_up,
            )
            .unwrap();
            let ir_dn = IrLgm1fParametrization::from_lgm_grids(
                &rev_knots,
                reversions.clone(),
                &alpha_knots,
                a_dn,
            )
            .unwrap();
            let c_up =
                LgmSwaptionVegaParConverter::try_new(&ir_up, &curve, &pillars, vol_kind).unwrap();
            let c_dn =
                LgmSwaptionVegaParConverter::try_new(&ir_dn, &curve, &pillars, vol_kind).unwrap();
            for m in 0..n {
                let fd = (c_up.base_implied_vols[m] - c_dn.base_implied_vols[m]) / (2.0 * h);
                assert_close(
                    conv.dpardzero[m][k],
                    fd,
                    1e-9 * (1.0 + fd.abs()),
                    &format!("{vol_kind:?} J[{m}][{k}] vs FD"),
                );
            }
        }
    }
}

#[test]
fn lgm_swaption_vega_par_chain_rule_matches_recalibration_and_dual_dual2_tapevar() {
    let expiries = [1.0_f64, 2.0, 3.0, 5.0];
    let mkt_nvols = [0.0072_f64, 0.0078, 0.0081, 0.0084];
    let rev_knots = [2.5_f64];
    let reversions_f = [0.03_f64, 0.025];

    let pillars_f = LgmSwaptionPillar::<f64>::coterminal_atm_strip(&expiries, 10.0, 1.0);
    let curve_f = FlatForwardCurve::new(Date(0), 0.038);

    // 1. Calibrate LGM1F with Dual<4> seeded on the 4 market normal swaption volatilities.
    let curve_d = FlatForwardCurve::new(Date(0), Dual::<4>::from_value(0.038));
    let reversions_d: Vec<Dual<4>> = reversions_f.iter().map(|&r| Dual::from_value(r)).collect();
    let quotes_d: Vec<LgmSwaptionQuote<Dual<4>>> = pillars_f
        .iter()
        .zip(mkt_nvols.iter())
        .enumerate()
        .map(|(j, (p, &nv))| {
            LgmSwaptionQuote::atm_normal_vol(
                p.expiry,
                p.payment_times.clone(),
                p.accruals.clone(),
                Dual::variable(nv, j),
            )
        })
        .collect();
    let ir_cal_d =
        calibrate_cam_ir_lgm1f_swaptions(&curve_d, &rev_knots, &reversions_d, &quotes_d).unwrap();

    // Extract calibrated step alphas (at midpoints of buckets).
    let cal_alphas_f: Vec<f64> = (0..4)
        .map(|k| {
            let t_prev = if k == 0 { 0.0 } else { expiries[k - 1] };
            ir_cal_d.alpha(0.5 * (t_prev + expiries[k])).val
        })
        .collect();
    let alpha_knots: Vec<f64> = expiries[..3].to_vec();
    let ir_cal_f = IrLgm1fParametrization::from_lgm_grids(
        &rev_knots,
        reversions_f.to_vec(),
        &alpha_knots,
        cal_alphas_f.clone(),
    )
    .unwrap();

    let conv = LgmSwaptionVegaParConverter::try_new(
        &ir_cal_f,
        &curve_f,
        &pillars_f,
        SwaptionImpliedVolKind::Normal,
    )
    .unwrap();

    // Verify base implied vols recover market quotes AND dzerodpar == d(alpha)/d(mkt_vol) from calibration!
    for k in 0..4 {
        assert_close(
            conv.base_implied_vols[k],
            mkt_nvols[k],
            1e-13,
            "reprice quote",
        );
        let t_mid = 0.5 * (if k == 0 { 0.0 } else { expiries[k - 1] } + expiries[k]);
        let cal_alpha_d = ir_cal_d.alpha(t_mid);
        for j in 0..4 {
            assert_close(
                conv.dzerodpar[k][j],
                cal_alpha_d.d[j],
                1e-11 * (1.0 + cal_alpha_d.d[j].abs()),
                &format!("dzerodpar[{k}][{j}] vs calibrate Dual"),
            );
        }
    }

    // 2. Portfolio chain-rule verification: multi-swaption off-pillar portfolio (incl. OTM & receiver).
    let portfolio = [
        (
            1.5_f64,
            vec![2.5, 3.5, 4.5, 5.5],
            vec![1.0; 4],
            0.042_f64,
            true,
            1.0_f64,
        ),
        (
            2.5,
            vec![3.5, 4.5, 5.5, 6.5, 7.5],
            vec![1.0; 5],
            0.032,
            false,
            -0.7,
        ),
        (
            4.0,
            vec![5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
            vec![1.0; 6],
            0.040,
            true,
            1.3,
        ),
    ];

    // Direct recalibrated market-vol sensitivity (Dual<4> wrt market swaption vols).
    let mut pv_par_d = Dual::<4>::from_value(0.0);
    for (exp, pay, acc, strike, payer, weight) in &portfolio {
        pv_par_d += ir_cal_d
            .european_swaption(
                &curve_d,
                *exp,
                *exp,
                pay,
                acc,
                Dual::from_value(*strike),
                *payer,
            )
            .unwrap()
            * *weight;
    }

    // Model alpha sensitivity (Dual<4> wrt step alphas) converted via J^{-T} v_alpha!
    let alphas_d: Vec<Dual<4>> = cal_alphas_f
        .iter()
        .enumerate()
        .map(|(j, &a)| Dual::variable(a, j))
        .collect();
    let ir_alpha_d = IrLgm1fParametrization::from_lgm_grids(
        &rev_knots,
        reversions_d.clone(),
        &alpha_knots,
        alphas_d,
    )
    .unwrap();
    let mut pv_alpha_d = Dual::<4>::from_value(0.0);
    for (exp, pay, acc, strike, payer, weight) in &portfolio {
        pv_alpha_d += ir_alpha_d
            .european_swaption(
                &curve_d,
                *exp,
                *exp,
                pay,
                acc,
                Dual::from_value(*strike),
                *payer,
            )
            .unwrap()
            * *weight;
    }

    let par_vega = conv
        .convert_model_alpha_sensi_to_par_vega(&pv_alpha_d.d)
        .unwrap();
    let roundtrip = conv
        .convert_par_vega_to_model_alpha_sensi(&par_vega)
        .unwrap();
    for j in 0..4 {
        assert_close(
            par_vega[j],
            pv_par_d.d[j],
            1e-11 * (1.0 + pv_par_d.d[j].abs()),
            &format!("portfolio par_vega[{j}] vs direct Dual recal"),
        );
        assert_close(
            roundtrip[j],
            pv_alpha_d.d[j],
            1e-13 * (1.0 + pv_alpha_d.d[j].abs()),
            &format!("roundtrip alpha_sensi[{j}]"),
        );
    }

    // 3. Single ATM pillar swaption must have unit-localized par vega on its own pillar!
    let p_idx = 2;
    let p_pil = &pillars_f[p_idx];
    let ann: f64 = p_pil
        .payment_times
        .iter()
        .zip(&p_pil.accruals)
        .map(|(&t, &tau)| curve_f.discount_factor(t) * tau)
        .sum();
    let par_rate = (curve_f.discount_factor(p_pil.swap_start)
        - curve_f.discount_factor(*p_pil.payment_times.last().unwrap()))
        / ann;
    let pv_pil = ir_alpha_d
        .european_swaption(
            &curve_d,
            p_pil.expiry,
            p_pil.swap_start,
            &p_pil.payment_times,
            &p_pil.accruals,
            Dual::from_value(par_rate),
            true,
        )
        .unwrap();
    let par_pil = conv
        .convert_model_alpha_sensi_to_par_vega(&pv_pil.d)
        .unwrap();
    let (_, _, _, bach_vega, _, _, _, _) = bachelier_greeks(
        par_rate,
        par_rate,
        mkt_nvols[p_idx],
        p_pil.expiry,
        ann,
        true,
    );
    for (j, &vj) in par_pil.iter().enumerate() {
        let expected = if j == p_idx { bach_vega } else { 0.0 };
        assert_close(vj, expected, 1e-11, &format!("pillar unit vega [{j}]"));
    }

    // Black76 pillar localization check too.
    let conv_blk = LgmSwaptionVegaParConverter::try_new(
        &ir_cal_f,
        &curve_f,
        &pillars_f,
        SwaptionImpliedVolKind::Black,
    )
    .unwrap();
    let par_pil_blk = conv_blk
        .convert_model_alpha_sensi_to_par_vega(&pv_pil.d)
        .unwrap();
    let (_, _, _, blk_vega, _, _, _, _) = black76_greeks(
        par_rate,
        par_rate,
        conv_blk.base_implied_vols[p_idx],
        p_pil.expiry,
        ann,
        true,
    );
    for (j, &vj) in par_pil_blk.iter().enumerate() {
        let expected = if j == p_idx { blk_vega } else { 0.0 };
        assert_close(
            vj,
            expected,
            1e-11,
            &format!("Black pillar unit vega [{j}]"),
        );
    }

    // 4. Dual2<1> & TapeVar AD through LgmSwaptionVegaParConverter itself (perturbing alpha_1)
    //    + TapeScope::rollback_on_err zero-leak verification!
    let h1 = 1e-7_f64;
    let h2 = 1e-5_f64;
    let eval_j21 = |a1: f64| -> (f64, f64) {
        let mut av = cal_alphas_f.clone();
        av[1] = a1;
        let ir_v = IrLgm1fParametrization::from_lgm_grids(
            &rev_knots,
            reversions_f.to_vec(),
            &alpha_knots,
            av,
        )
        .unwrap();
        let c = LgmSwaptionVegaParConverter::try_new(
            &ir_v,
            &curve_f,
            &pillars_f,
            SwaptionImpliedVolKind::Normal,
        )
        .unwrap();
        (c.dpardzero[2][1], c.dzerodpar[2][1])
    };
    let (j0, inv0) = eval_j21(cal_alphas_f[1]);
    let (jp1, invp1) = eval_j21(cal_alphas_f[1] + h1);
    let (jm1, invm1) = eval_j21(cal_alphas_f[1] - h1);
    let (jp2, invp2) = eval_j21(cal_alphas_f[1] + h2);
    let (jm2, invm2) = eval_j21(cal_alphas_f[1] - h2);

    let pillars_d2 = LgmSwaptionPillar::<Dual2<1>>::coterminal_atm_strip(&expiries, 10.0, 1.0);
    let curve_d2 = FlatForwardCurve::new(Date(0), Dual2::<1>::from_value(0.038));
    let mut alphas_d2: Vec<Dual2<1>> = cal_alphas_f.iter().map(|&a| Dual2::from_value(a)).collect();
    alphas_d2[1] = Dual2::variable(cal_alphas_f[1], 0);
    let ir_d2 = IrLgm1fParametrization::from_lgm_grids(
        &rev_knots,
        reversions_f.iter().map(|&r| Dual2::from_value(r)).collect(),
        &alpha_knots,
        alphas_d2,
    )
    .unwrap();
    let conv_d2 = LgmSwaptionVegaParConverter::try_new(
        &ir_d2,
        &curve_d2,
        &pillars_d2,
        SwaptionImpliedVolKind::Normal,
    )
    .unwrap();
    assert_close(
        conv_d2.dpardzero[2][1].d1[0],
        (jp1 - jm1) / (2.0 * h1),
        1e-7,
        "Dual2 d(J[2][1])/d(alpha_1)",
    );
    assert_close(
        conv_d2.dpardzero[2][1].d2[0][0],
        (jp2 - 2.0 * j0 + jm2) / (h2 * h2),
        1e-3 * (1.0 + conv_d2.dpardzero[2][1].d2[0][0].abs()),
        "Dual2 d^2(J[2][1])/d(alpha_1)^2",
    );
    assert_close(
        conv_d2.dzerodpar[2][1].d1[0],
        (invp1 - invm1) / (2.0 * h1),
        1e-6,
        "Dual2 d(J^-1[2][1])/d(alpha_1)",
    );
    assert_close(
        conv_d2.dzerodpar[2][1].d2[0][0],
        (invp2 - 2.0 * inv0 + invm2) / (h2 * h2),
        1e-3 * (1.0 + conv_d2.dzerodpar[2][1].d2[0][0].abs()),
        "Dual2 d^2(J^-1[2][1])/d(alpha_1)^2",
    );

    // TapeVar reverse-AD parity + rollback_on_err check.
    let guard = TapeScope::guard_with_capacity(65_536);
    let a1_tv = TapeScope::with_active(|t| t.input(cal_alphas_f[1]));
    let mut alphas_tv: Vec<TapeVar> = cal_alphas_f.iter().map(|&a| TapeVar::from_f64(a)).collect();
    alphas_tv[1] = a1_tv;
    let ir_tv = IrLgm1fParametrization::from_lgm_grids(
        &rev_knots,
        reversions_f.iter().map(|&r| TapeVar::from_f64(r)).collect(),
        &alpha_knots,
        alphas_tv,
    )
    .unwrap();
    let curve_tv = FlatForwardCurve::new(Date(0), TapeVar::from_f64(0.038));
    let pillars_tv = LgmSwaptionPillar::<TapeVar>::coterminal_atm_strip(&expiries, 10.0, 1.0);
    let conv_tv = LgmSwaptionVegaParConverter::try_new(
        &ir_tv,
        &curve_tv,
        &pillars_tv,
        SwaptionImpliedVolKind::Normal,
    )
    .unwrap();
    let grad = TapeScope::gradient_from(conv_tv.dzerodpar[2][1]);
    assert_close(
        grad.gradient(a1_tv),
        conv_d2.dzerodpar[2][1].d1[0],
        1e-11,
        "TapeVar d(J^-1[2][1])/d(alpha_1)",
    );

    let before = TapeScope::with_active(|t| t.len());
    // Invalid non-increasing expiries roll back TapeVar cleanly.
    let bad_pillars = vec![pillars_tv[1].clone(), pillars_tv[0].clone()];
    assert!(matches!(
        LgmSwaptionVegaParConverter::try_new(
            &ir_tv,
            &curve_tv,
            &bad_pillars,
            SwaptionImpliedVolKind::Normal,
        ),
        Err(CrossAssetError::InvalidKnotTimes(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // Non-finite sensitivity input rolls back cleanly.
    assert!(
        conv_tv
            .convert_model_alpha_sensi_to_par_vega(&[
                TapeVar::from_f64(1.0),
                TapeVar::from_f64(f64::NAN),
                TapeVar::from_f64(1.0),
                TapeVar::from_f64(1.0),
            ])
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    drop(guard.stop());
}

#[test]
fn adjacent_start_and_payment_use_one_exact_curve_snapshot() {
    use ql_models::SwaptionQuoteKind;
    use std::sync::atomic::{AtomicUsize, Ordering};
    // A one-tick tenor with a discount jump makes aliasing the two
    // dates observable. No trial price should resample the curve.
    struct Curve {
        calls: AtomicUsize,
    }
    impl YieldTermStructure for Curve {
        fn reference_date(&self) -> Date {
            Date(48_499)
        }
        fn discount_factor(&self, t: f64) -> f64 {
            self.calls.fetch_add(1, Ordering::Relaxed);
            if t == 1. {
                1.
            } else if t == 1_f64.next_up() {
                0.5
            } else {
                f64::NAN
            }
        }
        fn zero_rate(&self, _: f64) -> f64 {
            f64::NAN
        }
        fn instantaneous_forward(&self, _: f64) -> f64 {
            f64::NAN
        }
    }
    let curve = Curve {
        calls: AtomicUsize::new(0),
    };
    // Fixed coupon of one plus redemption is worth exactly one.
    // The total Black standard deviation is α times the tenor.
    let width = 1_f64.next_up() - 1.;
    let q = LgmSwaptionQuote {
        expiry: 1.,
        swap_start: 1.,
        payment_times: vec![1_f64.next_up()],
        accruals: vec![1.],
        strike: Some(1.),
        is_payer: true,
        quote: SwaptionQuoteKind::Price(0.2 * width / std::f64::consts::TAU.sqrt()),
    };
    let ir =
        calibrate_cam_ir_lgm1f_swaptions(&curve, &[], &[0.], std::slice::from_ref(&q)).unwrap();
    assert_close(ir.alpha(0.), 0.2, 2e-15, "adjacent-date fit");
    assert_eq!(curve.calls.load(Ordering::Relaxed), 2);
    let p = LgmSwaptionPillar::from_quote(&q);
    let v = LgmSwaptionVegaParConverter::try_new(&ir, &curve, &[p], SwaptionImpliedVolKind::Normal)
        .unwrap();
    assert_eq!(curve.calls.load(Ordering::Relaxed), 4);
    assert_close(
        v.dpardzero[0][0] / width,
        2.,
        2e-14,
        "small well-conditioned diagonal",
    );
    assert_close(v.dpardzero[0][0] * v.dzerodpar[0][0], 1., 1e-14, "inverse");
}

#[test]
fn tiny_normal_quotes_keep_width_across_strips_and_reject_relative_calendar_losses() {
    let c = Dual2::<1>::from_value;
    let curve = FlatForwardCurve::new(Date(1), c(0.));
    let quote =
        |expiry, vol| LgmSwaptionQuote::atm_normal_vol(expiry, vec![expiry + 1.], vec![1.], vol);
    for sigma in [1e-10, 1e-18, 1e-100, 1e-200] {
        let v = Dual2::variable(1., 0) * sigma;
        let ir =
            calibrate_cam_ir_lgm1f_swaptions(&curve, &[], &[c(0.)], &[quote(1., v), quote(2., v)])
                .unwrap();
        for t in [0., 1.] {
            let a = ir.alpha(t) / sigma;
            assert_close(a.val, 1., 2e-13, "constant strip");
            assert_close(a.d1[0], 1., 2e-13, "constant strip tangent");
            assert_close(a.d2[0][0], 0., 2e-13, "constant strip curvature");
        }
        assert!(matches!(
            calibrate_cam_ir_lgm1f_swaptions(
                &curve,
                &[],
                &[c(0.)],
                &[quote(1., v), quote(2., v * 0.5)]
            ),
            Err(CrossAssetError::CalendarArbitrage { step: 1, .. })
        ));
    }
}

#[test]
fn positive_black_forward_and_small_fixed_coupon_reprice_with_correct_vega() {
    let r = 1e-18;
    let curve = FlatForwardCurve::new(Date(1), r);
    let quote = LgmSwaptionQuote::atm_black_vol(1., vec![2.], vec![1.], 0.2);
    let ir =
        calibrate_cam_ir_lgm1f_swaptions(&curve, &[], &[0.], std::slice::from_ref(&quote)).unwrap();
    let v = LgmSwaptionVegaParConverter::try_new(
        &ir,
        &curve,
        &[LgmSwaptionPillar::from_quote(&quote)],
        SwaptionImpliedVolKind::Black,
    )
    .unwrap();
    let unit = ql_vol::black76_undiscounted(1., 1., 0.2, 1., true);
    assert_close(
        ir.alpha(0.) / r,
        unit * std::f64::consts::TAU.sqrt(),
        1e-13,
        "positive tiny Black forward",
    );
    assert_close(v.base_implied_vols[0], 0.2, 1e-13, "recovered Black quote");
    assert_close(
        v.dpardzero[0][0] * r,
        0.005_f64.exp(),
        2e-13,
        "Black quote vega",
    );

    let curve = FlatForwardCurve::new(Date(1), 0.);
    for sign in [-1., 1.] {
        let sigma = 1e-18;
        let ir = IrLgm1fParametrization::from_lgm_constant(0., sigma).unwrap();
        let mut p = LgmSwaptionPillar::atm(1., vec![2.], vec![1.]);
        p.strike = Some(sign * 0.8 * sigma);
        let v =
            LgmSwaptionVegaParConverter::try_new(&ir, &curve, &[p], SwaptionImpliedVolKind::Normal)
                .unwrap();
        assert_close(v.dpardzero[0][0], 1., 1e-13, "coupon offset normal limit");
    }
}

#[test]
fn adjacent_swaptions_on_the_same_forward_swap_keep_local_and_parallel_quote_risk() {
    // At zero rate and reversion the one-year swap bond has width ν.
    // 2Φ(ν/2)−1 = normal_vol √T / √(2π). Values below invert this
    // identity at 110 decimal digits before differencing the two ν².
    let c = Dual2::<2>::from_value;
    let curve = FlatForwardCurve::new(Date(1), c(0.));
    let t = 1_f64.next_up();
    fn quote<T: Real>(expiry: f64, vol: T, strike: Option<T>) -> LgmSwaptionQuote<T> {
        LgmSwaptionQuote {
            expiry,
            swap_start: 2.,
            payment_times: vec![3.],
            accruals: vec![1.],
            strike,
            is_payer: true,
            quote: ql_models::SwaptionQuoteKind::NormalVol(vol),
        }
    }
    let common = Dual2::variable(0.01, 0);
    let quotes = [
        quote(1., common, None),
        quote(t, common + Dual2::variable(0., 1), None),
    ];
    let ir = calibrate_cam_ir_lgm1f_swaptions(&curve, &[], &[c(0.)], &quotes).unwrap();
    let alpha = ir.alpha(1.);
    assert_close(alpha.val, 0.010_000_083_334_340_292, 3e-15, "second strip");
    assert_close(alpha.d1[0], 1.000_025_000_503_481_6, 2e-13, "parallel vega");
    assert_close(
        alpha.d2[0][0],
        0.005_000_201_394_531_386,
        2e-12,
        "parallel gamma",
    );
    assert_close(
        alpha.d1[1] / 4.503_637_157_820_885e15,
        1.,
        2e-13,
        "local vega",
    );
    assert_close(
        alpha.d2[1][1] / -2.028_257_862_577_406e33,
        1.,
        2e-13,
        "local gamma",
    );
    // At zero rates a single explicit ATM strike must retain the same second strip.
    type J = ql_ad::Jet1<TapeVar>;
    let guard = TapeScope::guard_with_hessian();
    let (strike, vol) =
        TapeScope::with_active(|g| (J::variable(g.input(0.)), J::constant(g.input(0.01))));
    let explicit = [1., t].map(|expiry| quote(expiry, vol, Some(strike)));
    let flat = FlatForwardCurve::new(Date(1), J::zero());
    let fit = calibrate_cam_ir_lgm1f_swaptions(&flat, &[], &[J::zero()], &explicit).unwrap();
    let second = fit.alpha(1.);
    let grad = guard.stop().unwrap().gradient_from(second.v);
    assert_close(second.val(), alpha.val, 3e-15, "explicit strike");
    assert_close(grad.gradient(vol.v), alpha.d1[0], 2e-13, "parallel vega");
    assert_close(
        grad.gradient(strike.v),
        second.dv.val(),
        2e-13,
        "strike risk",
    );

    let pillars = quotes.each_ref().map(LgmSwaptionPillar::from_quote);
    let conv =
        LgmSwaptionVegaParConverter::try_new(&ir, &curve, &pillars, SwaptionImpliedVolKind::Normal)
            .unwrap();
    assert_close(
        conv.dzerodpar[1][1].val / alpha.d1[1],
        1.,
        2e-13,
        "independent inverse",
    );
    assert!(matches!(
        LgmSwaptionVegaParConverter::try_new(
            &ir,
            &curve,
            &[pillars[0].clone(), pillars[0].clone()],
            SwaptionImpliedVolKind::Normal
        ),
        Err(CrossAssetError::InvalidKnotTimes(_))
    ));
}

#[test]
fn signed_coupon_vegas_and_calibration_match_a_direct_gaussian_integral() {
    // At 95 digits, integrate signed coupons up to the exercise boundary in
    // the swap-start numeraire for both coupon signs. Differentiate that PV
    // and its Bachelier inverse independently up to order three.
    type D = Dual2<1>;
    let c = D::from_value;
    for (r, k, kappa, alpha, payer, pv, slope, gamma, iv, j, dj, d2j) in [
        (
            0.03,
            0.024,
            0.08,
            0.03,
            true,
            0.023234521658508357,
            1.8807278150907945,
            -9.548713202107015,
            0.025990705761617626,
            0.8662181729949366,
            -0.013867240172218976,
            -0.4620192888460925,
        ),
        (
            -0.02,
            -0.014,
            -0.04,
            0.022,
            false,
            0.023_975_668_888_675_46,
            1.3351475021821648,
            -6.531378184731158,
            0.023579148033315196,
            1.071625418626235,
            -0.021003293819467774,
            -0.9542836636977693,
        ),
    ] {
        let q = LgmSwaptionQuote {
            expiry: 0.75,
            swap_start: 1.125,
            payment_times: vec![1.625, 2.875, 3.125],
            accruals: vec![0.5, 1.25, 0.25],
            strike: Some(c(k)),
            is_payer: payer,
            quote: ql_models::SwaptionQuoteKind::Price(D::variable(pv, 0)),
        };
        let curve = FlatForwardCurve::new(Date(1), c(r));
        let p = LgmSwaptionPillar::from_quote(&q);
        let fit = calibrate_cam_ir_lgm1f_swaptions(&curve, &[], &[c(kappa)], &[q])
            .unwrap()
            .alpha(0.);
        assert_close(fit.val, alpha, 1e-14, "alpha");
        assert_close(fit.d1[0], slope, 1e-13, "d alpha/d PV");
        assert_close(fit.d2[0][0], gamma, 1e-10, "d² alpha/d PV²");
        let ir =
            IrLgm1fParametrization::from_lgm_constant(c(kappa), D::variable(alpha, 0)).unwrap();
        let row =
            LgmSwaptionVegaParConverter::try_new(&ir, &curve, &[p], SwaptionImpliedVolKind::Normal)
                .unwrap();
        assert_close(row.base_prices[0].val, pv, 1e-14, "PV");
        assert_close(row.base_implied_vols[0].val, iv, 1e-14, "normal IV");
        let v = row.dpardzero[0][0];
        assert_close(v.val, j, 1e-13, "J");
        assert_close(v.d1[0], dj, 1e-11, "dJ");
        assert_close(v.d2[0][0], d2j, 1e-9, "d²J");
    }
}

#[test]
fn price_quotes_just_below_the_swaption_cap_fit_and_saturated_prices_roll_back() {
    use ql_models::SwaptionQuoteKind;
    type D = Dual2<1>;
    // y=exp(−α z−α²/2) solves K y + (1+K) exp(−α²)y² = 1.
    // Invert the two truncated Gaussian moments at 90 decimal digits.
    let c = D::from_value;
    let curve = FlatForwardCurve::new(Date(1), c(0.));
    for (k, a, vega, gamma) in [
        (
            0.,
            8.292361075813596,
            1.0710517006697634e15,
            9.512596482498783e30,
        ),
        (
            0.5,
            16.501894339349897,
            2.1526130990787995e15,
            1.9115889553036017e31,
        ),
    ] {
        let q = LgmSwaptionQuote {
            expiry: 1.,
            swap_start: 1.,
            payment_times: vec![2., 3.],
            accruals: vec![1., 1.],
            strike: Some(c(k)),
            is_payer: true,
            quote: SwaptionQuoteKind::Price(D::variable(1_f64.next_down(), 0)),
        };
        let fit = calibrate_cam_ir_lgm1f_swaptions(&curve, &[], &[c(0.)], &[q])
            .unwrap()
            .alpha(0.);
        assert_close(fit.val, a, 1e-12, "near-cap alpha");
        assert_close(fit.d1[0] / vega, 1., 1e-12, "near-cap slope");
        assert_close(fit.d2[0][0] / gamma, 1., 1e-12, "near-cap curvature");
    }
    let guard = TapeScope::guard();
    let first = TapeScope::with_active(|t| t.input(0.01));
    let curve = FlatForwardCurve::new(Date(1), TapeVar::zero());
    let mut quotes = [
        LgmSwaptionQuote::atm_normal_vol(0.5, vec![2.], vec![1.], first),
        LgmSwaptionQuote::atm_normal_vol(1., vec![2., 3.], vec![1., 1.], first),
    ];
    quotes[1].strike = Some(TapeVar::from_f64(0.5));
    quotes[1].quote = SwaptionQuoteKind::Price(TapeVar::one());
    let before = TapeScope::with_active(|t| t.len());
    assert!(matches!(
        calibrate_cam_ir_lgm1f_swaptions(&curve, &[], &[TapeVar::zero()], &quotes),
        Err(CrossAssetError::CalibrationFailed { step: 1, .. })
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    guard.stop().unwrap().clear();
}

#[test]
fn short_expiry_and_small_alpha_keep_the_normal_quote_jacobian() {
    type D = Dual2<1>;
    let c = D::from_value;
    let curve = FlatForwardCurve::new(Date(1), c(0.));
    // For the one-year bond the normal quote is α to first order
    // and its slope is exp(−α² T / 8), even when α T underflows.
    for (expiry, alpha) in [(1e-240, 1e-100), (1e-140, 1e-200), (1e-100, 1e-240)] {
        let v = D::variable(1., 0) * alpha;
        let quote = LgmSwaptionQuote::atm_normal_vol(expiry, vec![1.], vec![1.], v);
        let pillar = LgmSwaptionPillar::from_quote(&quote);
        let ir = calibrate_cam_ir_lgm1f_swaptions(&curve, &[], &[c(0.)], &[quote]).unwrap();
        let row = LgmSwaptionVegaParConverter::try_new(
            &ir,
            &curve,
            &[pillar],
            SwaptionImpliedVolKind::Normal,
        )
        .unwrap();
        let recovered = row.base_implied_vols[0] / alpha;
        assert_close(recovered.val, 1., 1e-13, "normal quote");
        assert_close(recovered.d1[0], 1., 1e-13, "normal quote sensitivity");
        let j = row.dpardzero[0][0];
        assert_close(j.val, 1., 1e-13, "unit Jacobian");
        assert_close(j.d1[0], 0., 1e-13, "unit slope");
        assert_close(j.d2[0][0], 0., 1e-13, "unit curvature");
    }
}
