use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_curves::{FlatForwardCurve, YieldTermStructure};
use ql_models::{
    CrossAssetError, CrossAssetModel, IrLgm1fParametrization, LgmSwaptionPillar, LgmSwaptionQuote,
    LgmSwaptionVegaParConverter, SwaptionImpliedVolKind, calibrate_cam_ir_lgm1f_swaptions,
};
use ql_time::Date;
use ql_vol::{bachelier_greeks, black76_greeks};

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
