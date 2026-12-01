use ql_ad::{Dual, Dual2, Real};
use ql_credit::{
    BespokeCopulaError, FactorCopulaFamily as Cop, InhomogeneousIssuerSpec as Issuer,
    InhomogeneousKthToDefaultSpec as Spec, MoRankSettlement, ProtectionSide, RankDefaultModel,
    RankMarginalPath, price_inhomogeneous_kth_to_default_with_model as price,
};
use ql_curves::FlatForwardCurve;
use ql_time::Date;
fn near(a: f64, b: f64, t: f64) {
    assert!((a - b).abs() < t, "{a} vs {b} tol {t}")
}
fn pv<T: Real>(q: &[Vec<T>], c: &Cop<T>, k: usize, l: &[T]) -> Result<T, BespokeCopulaError> {
    let n = q[0].len();
    let issuers: Vec<_> = q
        .iter()
        .zip(l)
        .map(|(xs, &l)| Issuer::from_horizon_probs(T::one(), T::one() - l, xs.clone()))
        .collect();
    let s = Spec {
        side: ProtectionSide::Buyer,
        k,
        notional: T::one(),
        running_spread: T::from_f64(0.01),
        payment_times: (1..=n).map(|i| i as f64 / n as f64).collect(),
        accrual_fractions: vec![],
        settles_accrual: false,
    };
    Ok(price(
        &s,
        &issuers,
        c,
        &FlatForwardCurve::new(Date::from_ymd(2025, 5, 2).unwrap(), T::zero()),
        RankDefaultModel {
            continuous: RankMarginalPath::LogSurvival,
            mo_settlement: MoRankSettlement::UniformTie,
        },
    )?
    .protection_leg_npv)
}
fn from_h<T: Real>(h: &[T]) -> Vec<Vec<T>> {
    h.iter().map(|&x| vec![-(-x).exp_m1()]).collect()
}
#[test]
fn genuine_marginal_hazards_start_at_zero_preserve_splits_and_issuer_curve_risk() {
    type D = Dual2<2>;
    let a = D::variable(0.22, 0);
    let b = D::variable(0.91, 1);
    let l = [D::from_value(0.95), D::from_value(0.15)];
    let c = Cop::Gaussian {
        loadings: vec![D::zero()],
    };
    let v = pv(&from_h(&[a, b]), &c, 1, &l).unwrap();
    let expect = -(-(a + b)).exp_m1() * (a * l[0] + b * l[1]) / (a + b);
    near(v.val, expect.val, 3e-13);
    for i in 0..2 {
        near(v.d1[i], expect.d1[i], 4e-12);
        for j in 0..2 {
            near(v.d2[i][j], expect.d2[i][j], 4e-11);
        }
    }
    let both = [a, b].map(|x| vec![-(-x * 0.5).exp_m1(), -(-x).exp_m1()]);
    near(pv(&both, &c, 1, &l).unwrap().val, v.val, 2e-13);
    let q = [vec![0.02], vec![0.]];
    near(
        pv(
            &q,
            &Cop::Gaussian {
                loadings: vec![0.98],
            },
            2,
            &[0.95, 0.15],
        )
        .unwrap(),
        0.,
        1e-20,
    );
    let q = [vec![1e-12], vec![2e-12]];
    let c = Cop::Gaussian { loadings: vec![0.] };
    near(pv(&q, &c, 2, &[0.9, 0.3]).unwrap() / 2e-24, 0.6, 1e-12);
}
#[test]
fn three_name_gaussian_palm_crossing_and_opposing_tail() {
    // Independent conditional bivariate CDF via the Plackett correlation integral,
    // integrated over actual issuer default times. Small opposing tail needs
    // a relative probability calculation, not 1 minus another rank's mass.
    for (bs, h0, dh, l, expected) in [
        (
            [0.995, -0.9985, 0.985],
            [0.; 3],
            [0.22, 0.41, 0.09],
            [0.85, 0.24, 0.60],
            [
                0.247996908573964,
                0.05222734196248173,
                1.5850878964025015e-48,
            ],
        ),
        (
            [0.999995, 0.999999, -0.99999],
            [0.68, 0.18, 0.4],
            [0.1, 1.32, 1.09],
            [0.85, 0.24, 0.60],
            [
                0.10938228830851598,
                0.166_530_292_445_692_3,
                0.17894879974790534,
            ],
        ),
    ] {
        let c = Cop::Gaussian {
            loadings: bs.to_vec(),
        };
        let before = from_h(&h0);
        let q: Vec<_> = (0..3)
            .map(|i| vec![before[i][0], -(-(h0[i] + dh[i])).exp_m1()])
            .collect();
        for (i, &target) in expected.iter().enumerate() {
            let base = if h0[0] == 0. {
                0.
            } else {
                pv(&before, &c, i + 1, &l).unwrap()
            };
            let val = pv(&q, &c, i + 1, &l).unwrap() - base;
            near(val / target, 1., 3e-9);
        }
    }
}
#[test]
fn non_gaussian_crossing_fluxes_and_explicit_factor_calibration_failure() {
    let q = vec![vec![0.07], vec![0.15], vec![0.18]];
    let l = [0.9, 0.6, 0.3];
    let clay = Cop::Clayton { theta: 0.7 };
    let t = Cop::StudentT {
        df_market: 6.,
        loadings: vec![0.4],
    };
    near(
        pv(&q[..2], &t, 1, &l[..2]).unwrap(),
        0.13751857502318002,
        2e-11,
    );
    near(
        pv(&q[..2], &clay, 1, &l[..2]).unwrap(),
        0.11978780646393447,
        2e-11,
    );
    // Direct posterior trivariate Student, exact Clayton subset law, and direct
    // threshold PDF integration under the calibrated DoubleT factor rule.
    near(pv(&q, &t, 1, &l).unwrap(), 0.16276755849881627, 3e-9);
    near(pv(&q, &clay, 1, &l).unwrap(), 0.1277912706914303, 3e-9);
    near(
        pv(
            &q,
            &Cop::DoubleT {
                df_market: 6.,
                df_idiosyncratic: 8.,
                loadings: vec![0.4],
            },
            1,
            &l,
        )
        .unwrap(),
        0.16905423122355448,
        3e-9,
    );
    let hi = Cop::StudentT {
        df_market: 6.,
        loadings: vec![0.9999],
    };
    assert!(pv(&q, &hi, 1, &l).is_err());
    let x = |t| pv(&q[..2], &Cop::Clayton { theta: t }, 1, &l[..2]).unwrap();
    let ad = Dual::<1>::variable(0., 0);
    let dq: Vec<_> = q[..2]
        .iter()
        .map(|v| v.iter().copied().map(Dual::<1>::from_value).collect())
        .collect();
    let risk = pv(
        &dq,
        &Cop::Clayton { theta: ad },
        1,
        &l[..2]
            .iter()
            .copied()
            .map(Dual::from_value)
            .collect::<Vec<_>>(),
    )
    .unwrap()
    .d[0];
    let h = 1e-5;
    near(risk, (-3. * x(0.) + 4. * x(h) - x(2. * h)) / (2. * h), 2e-8);
}

#[test]
fn posterior_count_beyond_three_and_high_loading_market_risks() {
    let c = Cop::Gaussian {
        loadings: vec![0.91, -0.89, 0., 0.],
    };
    let q = from_h(&[0.22, 0.41, 0.09, 0.27]);
    // Independent convolution: one exact bivariate correlated pair and two independent names.
    near(
        pv(&q, &c, 2, &[0.85, 0.24, 0.6, 0.37]).unwrap(),
        0.07753792943726745,
        3e-12,
    );
    type D = Dual<2>;
    let h = [
        D::variable(0.22, 0),
        D::from_value(0.41),
        D::from_value(0.09),
    ];
    let b = vec![
        D::variable(0.995, 1),
        D::from_value(-0.9985),
        D::from_value(0.985),
    ];
    let l = [0.85, 0.24, 0.60].map(D::from_value);
    let ad = pv(&from_h(&h), &Cop::Gaussian { loadings: b }, 1, &l).unwrap();
    // Five-point shocks of the independent Plackett integration.
    near(ad.d[0], 0.6942249866445185, 2e-8);
    near(ad.d[1], 0.05961953679587775, 2e-8);
}
