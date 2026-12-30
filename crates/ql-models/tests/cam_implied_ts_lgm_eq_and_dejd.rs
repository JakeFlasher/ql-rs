use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_curves::{FlatForwardCurve, YieldTermStructure, ZeroCurve};
use ql_math::PhiloxRng;
use ql_math::quadrature::gauss_legendre;
use ql_models::*;
use ql_time::Date;
use ql_vol::{bachelier_price, black_scholes_price, black76_price};

struct NormalStream {
    rng: PhiloxRng,
    ctr: u64,
    buf: [f64; 4],
    pos: usize,
}

impl NormalStream {
    fn new(seed: u64) -> Self {
        Self {
            rng: PhiloxRng::new(seed),
            ctr: 0,
            buf: [0.0; 4],
            pos: 4,
        }
    }

    fn next_normal(&mut self) -> f64 {
        if self.pos == 4 {
            self.buf = self.rng.normal4(self.ctr, 0);
            self.ctr += 1;
            self.pos = 0;
        }
        let x = self.buf[self.pos];
        self.pos += 1;
        x
    }
}

fn sample_dom_curve<T: Real>() -> ZeroCurve<T> {
    ZeroCurve::new(
        Date(0),
        vec![0.5, 1.0, 2.0, 3.0, 5.0, 10.0],
        [0.032, 0.034, 0.036, 0.038, 0.041, 0.043]
            .into_iter()
            .map(T::from_f64)
            .collect(),
    )
}

fn sample_for_curve<T: Real>() -> ZeroCurve<T> {
    ZeroCurve::new(
        Date(0),
        vec![0.5, 1.0, 2.0, 3.0, 5.0, 10.0],
        [0.018, 0.020, 0.022, 0.024, 0.026, 0.028]
            .into_iter()
            .map(T::from_f64)
            .collect(),
    )
}

fn sample_real_curve<T: Real>() -> ZeroCurve<T> {
    ZeroCurve::new(
        Date(0),
        vec![0.5, 1.0, 2.0, 3.0, 5.0, 10.0],
        [0.010, 0.011, 0.012, 0.013, 0.014, 0.015]
            .into_iter()
            .map(T::from_f64)
            .collect(),
    )
}

/// Builds a rich 2-currency (USD domestic `0`, EUR foreign `1`) + 1 FX + 2 EQ
/// (EQ 0 in USD `0`, EQ 1 in EUR `1`) CrossAssetModel with non-trivial correlations.
fn sample_cam_ir_fx_eq<T: Real>(
    eq_vol_scale: T,
    fx_vol_scale: T,
    rho_fx_eq_for: T,
) -> CrossAssetModel<T> {
    let ir_usd = IrLgm1fParametrization::from_hull_white_piecewise(
        vec![1.0, 3.0],
        vec![T::from_f64(0.04), T::from_f64(0.03), T::from_f64(0.025)],
        vec![T::from_f64(0.009), T::from_f64(0.011), T::from_f64(0.010)],
    )
    .unwrap();
    let ir_eur = IrLgm1fParametrization::from_hull_white_piecewise(
        vec![1.5, 4.0],
        vec![T::from_f64(0.05), T::from_f64(0.035), T::from_f64(0.03)],
        vec![T::from_f64(0.008), T::from_f64(0.0095), T::from_f64(0.009)],
    )
    .unwrap();
    let fx_eurusd = FxBsComponent::piecewise(
        T::from_f64(1.12),
        vec![1.0, 3.0],
        vec![
            fx_vol_scale * 0.90,
            fx_vol_scale * 1.10,
            fx_vol_scale * 1.00,
        ],
    )
    .unwrap();
    let eq_usd = EqBsComponent::piecewise(
        0,
        T::from_f64(100.0),
        DividendYieldSpec::Flat(T::from_f64(0.015)),
        vec![1.0, 2.5],
        vec![
            eq_vol_scale * 0.95,
            eq_vol_scale * 1.10,
            eq_vol_scale * 1.00,
        ],
    )
    .unwrap();
    let eq_eur = EqBsComponent::piecewise(
        1,
        T::from_f64(85.0),
        DividendYieldSpec::Flat(T::from_f64(0.022)),
        vec![1.25, 3.0],
        vec![
            eq_vol_scale * 1.05,
            eq_vol_scale * 0.92,
            eq_vol_scale * 1.00,
        ],
    )
    .unwrap();

    // Factors: [ir_usd(0), ir_eur(1), fx_eurusd(2), eq_usd(3), eq_eur(4)]
    let o = T::one();
    let corr = vec![
        vec![
            o,
            T::from_f64(0.45),
            T::from_f64(0.20),
            T::from_f64(-0.15),
            T::from_f64(-0.10),
        ],
        vec![
            T::from_f64(0.45),
            o,
            T::from_f64(-0.25),
            T::from_f64(-0.08),
            T::from_f64(-0.22),
        ],
        vec![
            T::from_f64(0.20),
            T::from_f64(-0.25),
            o,
            T::from_f64(0.18),
            rho_fx_eq_for,
        ],
        vec![
            T::from_f64(-0.15),
            T::from_f64(-0.08),
            T::from_f64(0.18),
            o,
            T::from_f64(0.55),
        ],
        vec![
            T::from_f64(-0.10),
            T::from_f64(-0.22),
            rho_fx_eq_for,
            T::from_f64(0.55),
            o,
        ],
    ];

    CrossAssetModel::try_new(
        vec![ir_usd, ir_eur],
        vec![fx_eurusd],
        Vec::new(),
        Vec::new(),
        vec![eq_usd, eq_eur],
        Vec::new(),
        corr,
    )
    .unwrap()
}

fn sample_jy_and_cirpp<T: Real>() -> (InfJyComponent<T>, CrCirppComponent<T>) {
    let nom_ir = IrLgm1fParametrization::from_hull_white_piecewise(
        vec![1.0, 3.0],
        vec![T::from_f64(0.04), T::from_f64(0.03), T::from_f64(0.025)],
        vec![T::from_f64(0.009), T::from_f64(0.011), T::from_f64(0.010)],
    )
    .unwrap();
    let real_ir = IrLgm1fParametrization::from_hull_white_piecewise(
        vec![0.5, 2.5],
        vec![T::from_f64(0.05), T::from_f64(0.035), T::from_f64(0.03)],
        vec![T::from_f64(0.006), T::from_f64(0.0075), T::from_f64(0.007)],
    )
    .unwrap();
    let jy = InfJyComponent::try_new(
        nom_ir,
        real_ir,
        T::from_f64(110.0),
        vec![1.5, 4.0],
        vec![T::from_f64(0.020), T::from_f64(0.024), T::from_f64(0.022)],
        T::from_f64(0.45),
        T::from_f64(0.30),
        T::from_f64(-0.25),
    )
    .unwrap();

    let pillars = vec![0.5, 1.0, 2.0, 3.0, 5.0];
    let hazards = [0.015, 0.019, 0.023, 0.026, 0.030];
    let mut probs = Vec::with_capacity(pillars.len());
    let (mut prev_t, mut cum_h) = (0.0, 0.0);
    for (&t, &h) in pillars.iter().zip(&hazards) {
        cum_h += h * (t - prev_t);
        probs.push(T::from_f64((-cum_h).exp()));
        prev_t = t;
    }
    let cirpp = CrCirppComponent::try_new(
        T::from_f64(0.35),
        T::from_f64(0.025),
        T::from_f64(0.11),
        T::from_f64(0.018),
        pillars,
        probs,
    )
    .unwrap();

    (jy, cirpp)
}

#[test]
fn cam_implied_ts_t0_recovery_and_martingale_identities() {
    let dom = sample_dom_curve::<f64>();
    let for_c = sample_for_curve::<f64>();
    let real = sample_real_curve::<f64>();
    let cam = sample_cam_ir_fx_eq::<f64>(0.22, 0.11, -0.35);
    let (jy, cirpp) = sample_jy_and_cirpp::<f64>();
    let ts = CrossAssetImpliedTermStructures::try_new(
        cam.clone(),
        vec![jy.clone()],
        vec![cirpp.clone()],
    )
    .unwrap();

    // 1. t = 0 recovery of initial yield curve, Ibor, swap par rate, JY, CIR++, FX vol, EQ vol, swaption vol:
    let yts0 = ts.yield_curve(0, &dom, 0.0, 0.0).unwrap();
    for &t_mat in &[0.0, 0.5, 1.5, 3.0, 5.0] {
        let df_imp = ts.discount_factor(0, &dom, 0.0, t_mat, 0.0).unwrap();
        let df_mkt = dom.discount_factor(t_mat);
        assert!(
            (df_imp - df_mkt).abs() < 1e-14,
            "t=0 DF mismatch at T={t_mat}"
        );
        assert!((yts0.discount_factor(t_mat) - df_mkt).abs() < 1e-14);
        if t_mat > 0.0 {
            assert!((yts0.zero_rate(t_mat) - dom.zero_rate(t_mat)).abs() < 1e-13);
        }
    }
    let ibor0 = ts
        .forward_ibor_rate(0, &dom, 0.0, 1.0, 1.5, None, 0.0)
        .unwrap();
    let ibor_ref = (dom.discount_factor(1.0) / dom.discount_factor(1.5) - 1.0) / 0.5;
    assert!((ibor0 - ibor_ref).abs() < 1e-14);

    let pay = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0];
    let acc = [0.5; 6];
    let swp0 = ts
        .swap_par_rate_and_annuity(0, &dom, 0.0, 1.0, &pay, &acc, 0.0)
        .unwrap();
    let ann_ref: f64 = pay
        .iter()
        .zip(&acc)
        .map(|(&tp, &a)| dom.discount_factor(tp) * a)
        .sum();
    let par_ref = (dom.discount_factor(1.0) - dom.discount_factor(4.0)) / ann_ref;
    assert!((swp0.annuity - ann_ref).abs() < 1e-14);
    assert!((swp0.par_rate - par_ref).abs() < 1e-14);

    // JY t = 0 recovery:
    assert!((ts.jy_spot_cpi(0, 0.0).unwrap() - jy.base_cpi()).abs() < 1e-14);
    assert!(
        (ts.jy_real_discount_factor(0, &real, 0.0, 3.0, 0.0).unwrap() - real.discount_factor(3.0))
            .abs()
            < 1e-14
    );
    let fwd_cpi_0 = ts
        .jy_forward_cpi(0, &dom, &real, 0.0, 3.0, 0.0, 0.0, jy.base_cpi())
        .unwrap();
    assert!(
        (fwd_cpi_0 - jy.base_cpi() * real.discount_factor(3.0) / dom.discount_factor(3.0)).abs()
            < 1e-12
    );
    let yoy_0 = ts
        .jy_yoy_ratio(0, &dom, &real, 0.0, 2.0, 3.0, 0.0, 0.0)
        .unwrap();
    let yoy_ref = jy
        .yoy_forward_ratio(&dom, &real, 0.0, 2.0, 3.0, [0.0, 0.0])
        .unwrap();
    assert!((yoy_0 - yoy_ref).abs() < 1e-14);

    // CIR++ t = 0 recovery:
    for &t_mat in &[0.5, 1.0, 2.5, 5.0] {
        let q_imp = ts
            .cirpp_survival_probability(0, 0.0, t_mat, cirpp.y0())
            .unwrap();
        let q_mkt = cirpp.market_survival_probability(t_mat).unwrap();
        assert!((q_imp - q_mkt).abs() < 1e-14);
    }
    let haz_lim = ts.cirpp_average_hazard_rate(0, 1.5, 1.5, 0.021).unwrap();
    let haz_inst = 0.021 + cirpp.instantaneous_shift(1.5).unwrap();
    assert!((haz_lim - haz_inst).abs() < 1e-14);

    // FX vol & EQ vol t = 0 recovery:
    let cc_fx = AnalyticCcLgmFxOptionEngine::from_cam(&cam, 0).unwrap();
    let fx_vol0 = ts.fx_vol(0, 0.0).unwrap();
    for &t_mat in &[0.5, 1.5, 3.5] {
        assert!(
            (fx_vol0.implied_vol(t_mat).unwrap() - cc_fx.implied_volatility(t_mat).unwrap()).abs()
                < 1e-14
        );
    }
    let eq_eng0 = AnalyticCrossAssetLgmEqEngine::try_native(cam.clone(), 0).unwrap();
    let eq_vol0 = ts.eq_vol(0, 0.0).unwrap();
    for &t_mat in &[0.5, 1.5, 3.5] {
        let v_ts = eq_vol0.implied_vol(t_mat).unwrap();
        let v_eng = eq_eng0
            .implied_volatility(0.0, t_mat, CrossAssetLgmEqPayoffMode::Native)
            .unwrap();
        assert!((v_ts - v_eng).abs() < 1e-14);
    }

    // Swaption vol t = 0 recovery (normal, Black, and shifted-lognormal, including negative strike!):
    let swpt_v0 = ts.swaption_vol(0, &dom, 0.0, 0.0).unwrap();
    let pv_ts = swpt_v0
        .swaption_price(1.0, 1.0, &pay, &acc, None, true)
        .unwrap();
    let pv_lgm = cam.ir[0]
        .european_swaption(&dom, 1.0, 1.0, &pay, &acc, swp0.par_rate, true)
        .unwrap();
    assert!((pv_ts - pv_lgm).abs() < 1e-14);

    let nv = swpt_v0.normal_vol(1.0, 1.0, &pay, &acc, None).unwrap();
    let pv_bach = swp0.annuity * bachelier_price(swp0.par_rate, swp0.par_rate, nv, 1.0, 1.0, true);
    assert!((pv_bach - pv_lgm).abs() < 1e-12);

    let bv = swpt_v0.black_vol(1.0, 1.0, &pay, &acc, None).unwrap();
    let pv_blk = black76_price(swp0.par_rate, swp0.par_rate, bv, 1.0, swp0.annuity, true);
    assert!((pv_blk - pv_lgm).abs() < 1e-12);

    let shift = 0.03;
    let neg_k = -0.005;
    let slnv = swpt_v0
        .shifted_lognormal_vol(1.0, 1.0, &pay, &acc, Some(neg_k), shift)
        .unwrap();
    let pv_neg = swpt_v0
        .swaption_price(1.0, 1.0, &pay, &acc, Some(neg_k), false)
        .unwrap();
    let pv_slnv = black76_price(
        swp0.par_rate + shift,
        neg_k + shift,
        slnv,
        1.0,
        swp0.annuity,
        false,
    );
    assert!((pv_slnv - pv_neg).abs() < 1e-12);

    // 2. Exact numerical Gaussian quadrature martingale identities at horizon t = 1.5 under Q^{N0}:
    //    (a) E^{Q^{N0}}[P_0(t, T | z_0(t)) / N_0(t)] == P_0(0, T)
    //    (b) E^{Q^{N0}}[V_swaption(t | z_0(t)) / N_0(t)] == V_swaption(0)
    let t_h = 1.5;
    let big_t = 4.5;
    let gl = gauss_legendre(64);
    let sd_z0 = cam.ir[0].zeta(t_h).sqrt();
    let swpt_exp = 2.5;
    let swpt_pay = [3.0, 3.5, 4.0, 4.5, 5.0];
    let swpt_acc = [0.5; 5];
    let k_fixed = 0.039;
    let pv0_swpt = cam.ir[0]
        .european_swaption(
            &dom, swpt_exp, swpt_exp, &swpt_pay, &swpt_acc, k_fixed, true,
        )
        .unwrap();

    let (mut e_bond, mut e_swpt) = (0.0, 0.0);
    let half_span = 9.0_f64;
    for (&x, &w) in gl.nodes().iter().zip(gl.weights()) {
        let u = half_span * x;
        let z0 = sd_z0 * u;
        let prob_w = half_span * w * u.norm_pdf();
        let n0 = cam.ir[0].numeraire(&dom, t_h, z0);
        let p_t_big = ts.discount_factor(0, &dom, t_h, big_t, z0).unwrap();
        e_bond += prob_w * (p_t_big / n0);

        let sv = ts.swaption_vol(0, &dom, t_h, z0).unwrap();
        let pv_t = sv
            .swaption_price(
                swpt_exp,
                swpt_exp,
                &swpt_pay,
                &swpt_acc,
                Some(k_fixed),
                true,
            )
            .unwrap();
        e_swpt += prob_w * (pv_t / n0);
    }
    assert!(
        (e_bond - dom.discount_factor(big_t)).abs() < 1e-13,
        "domestic bond martingale: {e_bond} vs {}",
        dom.discount_factor(big_t)
    );
    assert!(
        (e_swpt - pv0_swpt).abs() < 1e-11,
        "conditional swaption martingale: {e_swpt} vs {pv0_swpt}"
    );

    // 3. Cross-currency foreign bond martingale via CrossAssetStepPropagator:
    //    E^{Q^{N0}}[X(t) P_1(t, T | z_1(t)) / N_0(t)] == X(0) P_1(0, T)
    let curves: [&dyn YieldTermStructure<f64>; 2] = [&dom, &for_c];
    let prop = CrossAssetStepPropagator::new(&cam, &curves, &[0.0, 0.75, t_h]).unwrap();
    let (mu, cov) = prop.terminal_mean_and_covariance();
    let d = cam.state_dim();
    let (i_z0, i_z1, i_fx) = (
        cam.ir_state_idx(0),
        cam.ir_state_idx(1),
        cam.fx_state_idx(0),
    );
    let (h0_t, h1_t, h1_big) = (cam.ir[0].h(t_h), cam.ir[1].h(t_h), cam.ir[1].h(big_t));
    let (z0_t, z1_t) = (cam.ir[0].zeta(t_h), cam.ir[1].zeta(t_h));
    // Log of X(t) P_1(t, T) / N_0(t) is affine in (z0, z1, x):
    // c_const + x - (H1(T)-H1(t)) z1 - H0(t) z0
    let c_const = (for_c.discount_factor(big_t) / for_c.discount_factor(t_h)).ln()
        + dom.discount_factor(t_h).ln()
        - 0.5 * (h1_big * h1_big - h1_t * h1_t) * z1_t
        - 0.5 * h0_t * h0_t * z0_t;
    let w_vec = [(i_fx, 1.0), (i_z1, -(h1_big - h1_t)), (i_z0, -h0_t)];
    let lin_mean: f64 = w_vec.iter().map(|&(idx, c)| c * mu[idx]).sum();
    let mut lin_var = 0.0;
    for &(ia, ca) in &w_vec {
        for &(ib, cb) in &w_vec {
            lin_var += ca * cb * cov[ia * d + ib];
        }
    }
    let e_for_bond = (c_const + lin_mean + 0.5 * lin_var).exp();
    let rhs_for_bond = cam.fx[0].spot0() * for_c.discount_factor(big_t);
    assert!(
        (e_for_bond - rhs_for_bond).abs() < 1e-11,
        "foreign bond martingale: {e_for_bond} vs {rhs_for_bond}"
    );
}

#[test]
fn cam_implied_vols_smooth_short_expiry_limit_and_ad() {
    let t_h = 2.0;
    let pay = [3.0, 4.0, 5.0, 6.0];
    let acc = [1.0; 4];

    // Verify smooth convergence as Delta T -> 0+ for FX, EQ, and Swaption vols:
    let dom_f = sample_dom_curve::<f64>();
    let cam_f = sample_cam_ir_fx_eq::<f64>(0.22, 0.11, -0.35);
    let ts_f = CrossAssetImpliedTermStructures::from_model(cam_f.clone()).unwrap();
    let fx_v = ts_f.fx_vol(0, t_h).unwrap();
    let eq_v = ts_f.eq_vol(1, t_h).unwrap();
    let sw_v = ts_f.swaption_vol(0, &dom_f, t_h, 0.015).unwrap();

    let fx_spot = fx_v.spot_vol();
    let eq_spot = eq_v.spot_vol();
    let sw_n0 = sw_v.normal_vol(t_h, 2.5, &pay, &acc, None).unwrap();
    let sw_s0 = sw_v
        .shifted_lognormal_vol(t_h, 2.5, &pay, &acc, None, 0.02)
        .unwrap();

    for &dt in &[1e-4, 1e-7, 1e-10, 1e-13, 0.0] {
        let fx_i = fx_v.implied_vol(t_h + dt).unwrap();
        let eq_i = eq_v.implied_vol(t_h + dt).unwrap();
        let sw_n = sw_v.normal_vol(t_h + dt, 2.5, &pay, &acc, None).unwrap();
        let sw_s = sw_v
            .shifted_lognormal_vol(t_h + dt, 2.5, &pay, &acc, None, 0.02)
            .unwrap();
        assert!(fx_i.is_finite() && eq_i.is_finite() && sw_n.is_finite() && sw_s.is_finite());
        let tol = (1e-2 * dt.max(1e-10)).max(1e-8);
        assert!(
            (fx_i - fx_spot).abs() < tol,
            "FX T->t limit at dt={dt}: {fx_i} vs {fx_spot}"
        );
        assert!(
            (eq_i - eq_spot).abs() < tol,
            "EQ T->t limit at dt={dt}: {eq_i} vs {eq_spot}"
        );
        assert!(
            (sw_n - sw_n0).abs() < tol.max(1e-6),
            "Swaption N T->t at dt={dt}: {sw_n} vs {sw_n0}"
        );
        assert!(
            (sw_s - sw_s0).abs() < tol.max(1e-5),
            "Swaption SLN T->t at dt={dt}: {sw_s} vs {sw_s0}"
        );
    }

    // Verify finite & exact AD (Dual<1> and ArenaTape) at BOTH dt = 0.0 and dt = 1e-7 and dt = 1.25:
    let (eq_s0, fx_s0, z0_val) = (0.22, 0.11, 0.015);
    for &dt in &[0.0, 1e-7, 1.25] {
        let eval_f64 = |eq_s: f64, fx_s: f64, z0: f64| -> f64 {
            let dom = sample_dom_curve::<f64>();
            let cam = sample_cam_ir_fx_eq::<f64>(eq_s, fx_s, -0.35);
            let ts = CrossAssetImpliedTermStructures::from_model(cam).unwrap();
            let fv = ts.fx_vol(0, t_h).unwrap().implied_vol(t_h + dt).unwrap();
            let ev = ts.eq_vol(1, t_h).unwrap().implied_vol(t_h + dt).unwrap();
            let sw = ts.swaption_vol(0, &dom, t_h, z0).unwrap();
            let nv = sw
                .normal_vol(t_h + dt, 3.5, &[4.5, 5.5, 6.5], &[1.0; 3], None)
                .unwrap();
            let slnv = sw
                .shifted_lognormal_vol(t_h + dt, 3.5, &[4.5, 5.5, 6.5], &[1.0; 3], None, 0.02)
                .unwrap();
            fv + ev + nv * 10.0 + slnv
        };
        let eps = 1e-6;
        let fd_eq = (eval_f64(eq_s0 + eps, fx_s0, z0_val) - eval_f64(eq_s0 - eps, fx_s0, z0_val))
            / (2.0 * eps);
        let fd_fx = (eval_f64(eq_s0, fx_s0 + eps, z0_val) - eval_f64(eq_s0, fx_s0 - eps, z0_val))
            / (2.0 * eps);
        let fd_z0 = (eval_f64(eq_s0, fx_s0, z0_val + eps) - eval_f64(eq_s0, fx_s0, z0_val - eps))
            / (2.0 * eps);

        let eval_generic = |eq_s: Dual<1>, fx_s: Dual<1>, z0: Dual<1>| -> Dual<1> {
            let dom = sample_dom_curve::<Dual<1>>();
            let cam = sample_cam_ir_fx_eq::<Dual<1>>(eq_s, fx_s, Dual::from_f64(-0.35));
            let ts = CrossAssetImpliedTermStructures::from_model(cam).unwrap();
            let fv = ts.fx_vol(0, t_h).unwrap().implied_vol(t_h + dt).unwrap();
            let ev = ts.eq_vol(1, t_h).unwrap().implied_vol(t_h + dt).unwrap();
            let sw = ts.swaption_vol(0, &dom, t_h, z0).unwrap();
            let nv = sw
                .normal_vol(t_h + dt, 3.5, &[4.5, 5.5, 6.5], &[1.0; 3], None)
                .unwrap();
            let slnv = sw
                .shifted_lognormal_vol(
                    t_h + dt,
                    3.5,
                    &[4.5, 5.5, 6.5],
                    &[1.0; 3],
                    None,
                    Dual::from_f64(0.02),
                )
                .unwrap();
            fv + ev + nv * 10.0 + slnv
        };
        let d_eq = eval_generic(
            Dual::variable(eq_s0, 0),
            Dual::from_f64(fx_s0),
            Dual::from_f64(z0_val),
        );
        let d_fx = eval_generic(
            Dual::from_f64(eq_s0),
            Dual::variable(fx_s0, 0),
            Dual::from_f64(z0_val),
        );
        let d_z0 = eval_generic(
            Dual::from_f64(eq_s0),
            Dual::from_f64(fx_s0),
            Dual::variable(z0_val, 0),
        );

        assert!(d_eq.all_lanes_finite() && d_fx.all_lanes_finite() && d_z0.all_lanes_finite());
        assert!(
            (d_eq.d[0] - fd_eq).abs() < 1e-6,
            "dt={dt} d_eq: {} vs {fd_eq}",
            d_eq.d[0]
        );
        assert!(
            (d_fx.d[0] - fd_fx).abs() < 1e-6,
            "dt={dt} d_fx: {} vs {fd_fx}",
            d_fx.d[0]
        );
        assert!(
            (d_z0.d[0] - fd_z0).abs() < 1e-5,
            "dt={dt} d_z0: {} vs {fd_z0}",
            d_z0.d[0]
        );

        // ArenaTape (TapeVar) reverse AD verification:
        {
            let guard = TapeScope::guard();
            let [ev_t, fv_t, z0_t] =
                TapeScope::with_active(|t| [t.input(eq_s0), t.input(fx_s0), t.input(z0_val)]);
            let dom = sample_dom_curve::<TapeVar>();
            let cam = sample_cam_ir_fx_eq::<TapeVar>(ev_t, fv_t, TapeVar::from_f64(-0.35));
            let ts = CrossAssetImpliedTermStructures::from_model(cam).unwrap();
            let fv = ts.fx_vol(0, t_h).unwrap().implied_vol(t_h + dt).unwrap();
            let ev = ts.eq_vol(1, t_h).unwrap().implied_vol(t_h + dt).unwrap();
            let sw = ts.swaption_vol(0, &dom, t_h, z0_t).unwrap();
            let nv = sw
                .normal_vol(t_h + dt, 3.5, &[4.5, 5.5, 6.5], &[1.0; 3], None)
                .unwrap();
            let slnv = sw
                .shifted_lognormal_vol(
                    t_h + dt,
                    3.5,
                    &[4.5, 5.5, 6.5],
                    &[1.0; 3],
                    None,
                    TapeVar::from_f64(0.02),
                )
                .unwrap();
            let out = fv + ev + nv * 10.0 + slnv;
            let mut tape = guard.stop().unwrap();
            let adj = tape.gradient_from(out);
            assert!((adj.gradient(ev_t) - d_eq.d[0]).abs() < 1e-11);
            assert!((adj.gradient(fv_t) - d_fx.d[0]).abs() < 1e-11);
            assert!((adj.gradient(z0_t) - d_z0.d[0]).abs() < 1e-10);
            tape.clear();
        }
    }
}

#[test]
fn analytic_cross_asset_lgm_eq_mc_parity_native_composite_quanto() {
    let dom = sample_dom_curve::<f64>();
    let for_c = sample_for_curve::<f64>();
    let curves: [&dyn YieldTermStructure<f64>; 2] = [&dom, &for_c];
    let cam = sample_cam_ir_fx_eq::<f64>(0.24, 0.13, -0.45);
    let expiry = 2.5;

    // Foreign equity eq_idx = 1 (EUR), settled in USD (ccy 0):
    let eng_usd = AnalyticCrossAssetLgmEqEngine::try_new(cam.clone(), 1, 0).unwrap();
    // Domestic equity eq_idx = 0 (USD), settled in USD (ccy 0):
    let eng_dom = AnalyticCrossAssetLgmEqEngine::try_native(cam.clone(), 0).unwrap();

    let k_dom_eq = 105.0;
    let k_for_eq = 82.0;
    let k_comp_usd = 98.0;
    let quanto_fx = 1.25;

    let v_dom_call = eng_dom
        .valuation(
            &curves,
            expiry,
            k_dom_eq,
            true,
            CrossAssetLgmEqPayoffMode::Native,
        )
        .unwrap();
    let v_dom_put = eng_dom
        .valuation(
            &curves,
            expiry,
            k_dom_eq,
            false,
            CrossAssetLgmEqPayoffMode::Native,
        )
        .unwrap();
    let v_nat_call = eng_usd
        .valuation(
            &curves,
            expiry,
            k_for_eq,
            true,
            CrossAssetLgmEqPayoffMode::Native,
        )
        .unwrap();
    let v_nat_put = eng_usd
        .valuation(
            &curves,
            expiry,
            k_for_eq,
            false,
            CrossAssetLgmEqPayoffMode::Native,
        )
        .unwrap();
    let v_comp_call = eng_usd
        .valuation(
            &curves,
            expiry,
            k_comp_usd,
            true,
            CrossAssetLgmEqPayoffMode::Composite,
        )
        .unwrap();
    let v_comp_put = eng_usd
        .valuation(
            &curves,
            expiry,
            k_comp_usd,
            false,
            CrossAssetLgmEqPayoffMode::Composite,
        )
        .unwrap();
    let v_qnt_call = eng_usd
        .valuation(
            &curves,
            expiry,
            k_for_eq,
            true,
            CrossAssetLgmEqPayoffMode::Quanto {
                fx_conversion_rate: quanto_fx,
            },
        )
        .unwrap();
    let v_qnt_put = eng_usd
        .valuation(
            &curves,
            expiry,
            k_for_eq,
            false,
            CrossAssetLgmEqPayoffMode::Quanto {
                fx_conversion_rate: quanto_fx,
            },
        )
        .unwrap();

    // Put-call parity checks across all modes:
    let p_usd = dom.discount_factor(expiry);
    let p_eur = for_c.discount_factor(expiry);
    let q_usd = cam.eq[0].dividend_discount(expiry);
    let q_eur = cam.eq[1].dividend_discount(expiry);
    let fx0 = cam.fx[0].spot0();
    assert!(
        ((v_dom_call.price - v_dom_put.price) - (cam.eq[0].spot0() * q_usd - k_dom_eq * p_usd))
            .abs()
            < 1e-11
    );
    assert!(
        ((v_nat_call.price - v_nat_put.price)
            - fx0 * (cam.eq[1].spot0() * q_eur - k_for_eq * p_eur))
            .abs()
            < 1e-11
    );
    assert!(
        ((v_comp_call.price - v_comp_put.price)
            - (fx0 * cam.eq[1].spot0() * q_eur - k_comp_usd * p_usd))
            .abs()
            < 1e-11
    );
    assert!(
        ((v_qnt_call.price - v_qnt_put.price)
            - quanto_fx * p_usd * (v_qnt_call.effective_forward - k_for_eq))
            .abs()
            < 1e-11
    );
    // Negative rho_fx_eq implies positive quanto forward uplift (exp(-Cov) > 1 when rho < 0 dominates):
    assert!(v_qnt_call.quanto_adjustment > 1.0);

    // Antithetic Monte Carlo under CrossAssetStepPropagator in Q^{N0}:
    let prop = CrossAssetStepPropagator::new(&cam, &curves, &[0.0, 1.0, 1.75, expiry]).unwrap();
    let d = cam.state_dim();
    let n_steps = prop.num_steps();
    let n_pairs = 60_000usize;
    let mut rng = NormalStream::new(2026_1206);

    let mut sums = [0.0_f64; 8];
    let mut sum2s = [0.0_f64; 8];
    let mut z_pos = vec![0.0_f64; d];
    let mut z_neg = vec![0.0_f64; d];
    let mut curr_p = vec![0.0_f64; d];
    let mut next_p = vec![0.0_f64; d];
    let mut curr_n = vec![0.0_f64; d];
    let mut next_n = vec![0.0_f64; d];

    let (i_z0, i_fx, i_eq0, i_eq1) = (
        cam.ir_state_idx(0),
        cam.fx_state_idx(0),
        cam.eq_state_idx(0),
        cam.eq_state_idx(1),
    );

    let eval_payoffs = |st: &[f64]| -> [f64; 8] {
        let inv_n0 = 1.0 / cam.ir[0].numeraire(&dom, expiry, st[i_z0]);
        let fx_t = st[i_fx].exp();
        let s0_t = st[i_eq0].exp();
        let s1_t = st[i_eq1].exp();
        let comp_t = fx_t * s1_t;
        [
            (s0_t - k_dom_eq).max(0.0) * inv_n0,
            (k_dom_eq - s0_t).max(0.0) * inv_n0,
            fx_t * (s1_t - k_for_eq).max(0.0) * inv_n0,
            fx_t * (k_for_eq - s1_t).max(0.0) * inv_n0,
            (comp_t - k_comp_usd).max(0.0) * inv_n0,
            (k_comp_usd - comp_t).max(0.0) * inv_n0,
            quanto_fx * (s1_t - k_for_eq).max(0.0) * inv_n0,
            quanto_fx * (k_for_eq - s1_t).max(0.0) * inv_n0,
        ]
    };

    for _ in 0..n_pairs {
        curr_p.copy_from_slice(prop.initial_state());
        curr_n.copy_from_slice(prop.initial_state());
        for s in 0..n_steps {
            let rank = prop.step(s).active_rank;
            for r in 0..rank {
                let g = rng.next_normal();
                z_pos[r] = g;
                z_neg[r] = -g;
            }
            prop.advance_step(s, &curr_p, &z_pos, &mut next_p);
            prop.advance_step(s, &curr_n, &z_neg, &mut next_n);
            std::mem::swap(&mut curr_p, &mut next_p);
            std::mem::swap(&mut curr_n, &mut next_n);
        }
        let pp = eval_payoffs(&curr_p);
        let pn = eval_payoffs(&curr_n);
        for m in 0..8 {
            let avg = 0.5 * (pp[m] + pn[m]);
            sums[m] += avg;
            sum2s[m] += avg * avg;
        }
    }

    let analytic = [
        ("dom_call", v_dom_call.price),
        ("dom_put", v_dom_put.price),
        ("nat_for_call", v_nat_call.price),
        ("nat_for_put", v_nat_put.price),
        ("comp_call", v_comp_call.price),
        ("comp_put", v_comp_put.price),
        ("quanto_call", v_qnt_call.price),
        ("quanto_put", v_qnt_put.price),
    ];
    for (m, &(name, exact)) in analytic.iter().enumerate() {
        let mean = sums[m] / (n_pairs as f64);
        let var = (sum2s[m] / (n_pairs as f64) - mean * mean).max(0.0);
        let se = (var / (n_pairs as f64)).sqrt();
        assert!(
            (mean - exact).abs() < 3.5 * se.max(1e-4),
            "MC parity failed for {name}: analytic={exact}, mc={mean}, diff={}, se={se}",
            (mean - exact).abs()
        );
    }

    // AD verification (Dual<1> + ArenaTape) across Composite + Quanto sensitivities:
    let (ev0, fv0, rho0) = (0.24, 0.13, -0.45);
    let eval_eq_f = |ev: f64, fv: f64, rho: f64| -> f64 {
        let d_c = sample_dom_curve::<f64>();
        let f_c = sample_for_curve::<f64>();
        let cs: [&dyn YieldTermStructure<f64>; 2] = [&d_c, &f_c];
        let cm = sample_cam_ir_fx_eq::<f64>(ev, fv, rho);
        let eng = AnalyticCrossAssetLgmEqEngine::try_new(cm, 1, 0).unwrap();
        let c1 = eng
            .price(
                &cs,
                expiry,
                k_comp_usd,
                true,
                CrossAssetLgmEqPayoffMode::Composite,
            )
            .unwrap();
        let c2 = eng
            .price(
                &cs,
                expiry,
                k_for_eq,
                false,
                CrossAssetLgmEqPayoffMode::Quanto {
                    fx_conversion_rate: quanto_fx,
                },
            )
            .unwrap();
        c1 + c2
    };
    let eps = 1e-6;
    let fd_ev = (eval_eq_f(ev0 + eps, fv0, rho0) - eval_eq_f(ev0 - eps, fv0, rho0)) / (2.0 * eps);
    let fd_fv = (eval_eq_f(ev0, fv0 + eps, rho0) - eval_eq_f(ev0, fv0 - eps, rho0)) / (2.0 * eps);
    let fd_rho = (eval_eq_f(ev0, fv0, rho0 + eps) - eval_eq_f(ev0, fv0, rho0 - eps)) / (2.0 * eps);

    let d1_eq_ev = {
        let d_c = sample_dom_curve::<Dual<1>>();
        let f_c = sample_for_curve::<Dual<1>>();
        let cs: [&dyn YieldTermStructure<Dual<1>>; 2] = [&d_c, &f_c];
        let cm = sample_cam_ir_fx_eq::<Dual<1>>(
            Dual::variable(ev0, 0),
            Dual::from_f64(fv0),
            Dual::from_f64(rho0),
        );
        let eng = AnalyticCrossAssetLgmEqEngine::try_new(cm, 1, 0).unwrap();
        eng.price(
            &cs,
            expiry,
            Dual::from_f64(k_comp_usd),
            true,
            CrossAssetLgmEqPayoffMode::Composite,
        )
        .unwrap()
            + eng
                .price(
                    &cs,
                    expiry,
                    Dual::from_f64(k_for_eq),
                    false,
                    CrossAssetLgmEqPayoffMode::Quanto {
                        fx_conversion_rate: Dual::from_f64(quanto_fx),
                    },
                )
                .unwrap()
    };
    assert!(
        (d1_eq_ev.d[0] - fd_ev).abs() < 1e-5,
        "Dual<1> EQ vol AD: {} vs {fd_ev}",
        d1_eq_ev.d[0]
    );

    let guard = TapeScope::guard();
    let [ev_t, fv_t, rho_t] =
        TapeScope::with_active(|t| [t.input(ev0), t.input(fv0), t.input(rho0)]);
    let d_c = sample_dom_curve::<TapeVar>();
    let f_c = sample_for_curve::<TapeVar>();
    let cs: [&dyn YieldTermStructure<TapeVar>; 2] = [&d_c, &f_c];
    let cm = sample_cam_ir_fx_eq::<TapeVar>(ev_t, fv_t, rho_t);
    let eng = AnalyticCrossAssetLgmEqEngine::try_new(cm, 1, 0).unwrap();
    let out = eng
        .price(
            &cs,
            expiry,
            TapeVar::from_f64(k_comp_usd),
            true,
            CrossAssetLgmEqPayoffMode::Composite,
        )
        .unwrap()
        + eng
            .price(
                &cs,
                expiry,
                TapeVar::from_f64(k_for_eq),
                false,
                CrossAssetLgmEqPayoffMode::Quanto {
                    fx_conversion_rate: TapeVar::from_f64(quanto_fx),
                },
            )
            .unwrap();
    let mut tape = guard.stop().unwrap();
    let adj = tape.gradient_from(out);
    assert!(
        (adj.gradient(ev_t) - fd_ev).abs() < 1e-5,
        "EQ vol AD: {} vs {fd_ev}",
        adj.gradient(ev_t)
    );
    assert!(
        (adj.gradient(fv_t) - fd_fv).abs() < 1e-5,
        "FX vol AD: {} vs {fd_fv}",
        adj.gradient(fv_t)
    );
    assert!(
        (adj.gradient(rho_t) - fd_rho).abs() < 1e-5,
        "rho AD: {} vs {fd_rho}",
        adj.gradient(rho_t)
    );
    tape.clear();
}

#[test]
fn dejd_p0_eta1_exact_merton_bs_parity_and_partial_recovery_duality() {
    let rc = FlatForwardCurve::new(Date(0), 0.035);
    let ds = DividendYieldSpec::Flat(0.012);
    let cfg = DejdGridConfig {
        space_steps: 241,
        time_steps_per_year: 64,
        ..DejdGridConfig::default()
    };

    // 1. Piecewise-constant (h0, sigma) with p = 0, eta = 1: exact Merton Black-Scholes parity
    let model = DefaultableEquityJumpDiffusion::try_new(
        100.0,
        vec![0.75, 2.0],
        vec![0.03, 0.05],
        vec![0.24, 0.28],
        0.0,
        1.0,
    )
    .unwrap();
    let mat = 2.0;
    let q_exact = model.analytic_survival_p0(mat).unwrap();
    let slice = model.fokker_planck_density(&rc, &ds, mat, &cfg).unwrap();
    let q_pde = model.survival_probability_pde(&rc, &ds, mat, &cfg).unwrap();
    assert!((slice.survival_probability - q_exact).abs() < 1e-5);
    assert!((q_pde - q_exact).abs() < 1e-5);
    assert!((slice.survival_probability + slice.default_absorbed_mass - 1.0).abs() < 1e-14);

    let df = rc.discount_factor(mat);
    let qdf = ds.discount_factor(mat);
    for &k in &[75.0, 100.0, 125.0] {
        for &is_call in &[true, false] {
            let exact = model
                .analytic_option_price_p0_eta1(&rc, &ds, k, mat, is_call)
                .unwrap();
            let pde = model
                .european_option_price_pde(&rc, &ds, k, mat, is_call, &cfg)
                .unwrap();
            let fp = slice
                .european_option_price(100.0, df, k, 1.0, is_call)
                .unwrap();
            assert!(
                (pde - exact).abs() < 1.5e-2,
                "p=0 PDE vs exact (K={k}, call={is_call}): pde={pde}, exact={exact}"
            );
            assert!(
                (fp - exact).abs() < 1.5e-2,
                "p=0 FP vs exact (K={k}, call={is_call}): fp={fp}, exact={exact}"
            );
            assert!(
                (pde - fp).abs() < 5e-3,
                "p=0 PDE vs FP (K={k}, call={is_call}): pde={pde}, fp={fp}"
            );
        }
        // Put-call parity for both PDE and FP:
        let c_pde = model
            .european_option_price_pde(&rc, &ds, k, mat, true, &cfg)
            .unwrap();
        let p_pde = model
            .european_option_price_pde(&rc, &ds, k, mat, false, &cfg)
            .unwrap();
        let pcp = 100.0 * qdf - k * df;
        assert!(
            (c_pde - p_pde - pcp).abs() < 2e-2,
            "PDE put-call parity K={k}"
        );
    }

    // 2. eta = 0 invariance: zero loss on default => pure Black-Scholes regardless of h0 and p!
    let m_eta0 = DefaultableEquityJumpDiffusion::constant(100.0, 0.04, 0.25, 1.5, 0.0).unwrap();
    for &k in &[80.0, 100.0, 120.0] {
        for &is_call in &[true, false] {
            let bs = black_scholes_price(100.0, k, 0.25, 1.5, 0.035, 0.012, is_call);
            let pde = m_eta0
                .european_option_price_pde(&rc, &ds, k, 1.5, is_call, &cfg)
                .unwrap();
            let fp = m_eta0
                .european_option_price_fp(&rc, &ds, k, 1.5, is_call, &cfg)
                .unwrap();
            assert!(
                (pde - bs).abs() < 1.5e-2,
                "eta=0 PDE vs BS K={k} call={is_call}: {pde} vs {bs}"
            );
            assert!(
                (fp - bs).abs() < 1.5e-2,
                "eta=0 FP vs BS K={k} call={is_call}: {fp} vs {bs}"
            );
        }
    }

    // 3. Partial recovery eta = 0.5, p = 1.0: PDE matches Fokker-Planck & satisfies put-call parity
    let m_part = DefaultableEquityJumpDiffusion::constant(100.0, 0.035, 0.25, 1.0, 0.5).unwrap();
    let sl_part = m_part.fokker_planck_density(&rc, &ds, 1.5, &cfg).unwrap();
    let tot_mass: f64 = sl_part.surviving_masses.iter().sum::<f64>()
        + sl_part.post_default_masses.iter().sum::<f64>();
    assert!(
        (tot_mass - 1.0).abs() < 1e-13,
        "partial-recovery mass conservation: {tot_mass}"
    );
    for &k in &[85.0, 105.0] {
        let c_pde = m_part
            .european_option_price_pde(&rc, &ds, k, 1.5, true, &cfg)
            .unwrap();
        let p_pde = m_part
            .european_option_price_pde(&rc, &ds, k, 1.5, false, &cfg)
            .unwrap();
        let c_fp = sl_part
            .european_option_price(100.0, rc.discount_factor(1.5), k, 0.5, true)
            .unwrap();
        let p_fp = sl_part
            .european_option_price(100.0, rc.discount_factor(1.5), k, 0.5, false)
            .unwrap();
        assert!(
            (c_pde - c_fp).abs() < 2e-2,
            "partial recovery call PDE vs FP: {c_pde} vs {c_fp}"
        );
        assert!(
            (p_pde - p_fp).abs() < 2e-2,
            "partial recovery put PDE vs FP: {p_pde} vs {p_fp}"
        );
        let pcp = 100.0 * ds.discount_factor(1.5) - k * rc.discount_factor(1.5);
        assert!(
            (c_pde - p_pde - pcp).abs() < 2e-2,
            "partial recovery put-call parity"
        );
    }
}

#[test]
fn dejd_credit_equity_skew_and_wing_clamping() {
    let rc = FlatForwardCurve::new(Date(0), 0.03);
    let ds = DividendYieldSpec::Flat(0.01);
    let cfg = DejdGridConfig {
        space_steps: 181,
        time_steps_per_year: 48,
        force_fokker_planck: true,
        ..DejdGridConfig::default()
    };

    // 1. Fixed (h0, sigma) credit-equity skew: as p increases, OTM put lift over ATM
    //    (iv_put(70) - iv_atm) and risk-reversal skew (iv_put(70) - iv_call(120)) strictly increase.
    let mat = 1.5;
    let fwd = 100.0 * ds.discount_factor(mat) / rc.discount_factor(mat);
    let mut prev_put_lift = 0.0_f64;
    let mut prev_rr_skew = 0.0_f64;
    for &p_val in &[0.0, 0.8, 1.6, 2.4] {
        let m = DefaultableEquityJumpDiffusion::constant(100.0, 0.03, 0.22, p_val, 1.0).unwrap();
        let iv70 = m
            .implied_black_vol_pde(&rc, &ds, 70.0, mat, false, &cfg)
            .unwrap();
        let iv_atm = m
            .implied_black_vol_pde(&rc, &ds, fwd, mat, true, &cfg)
            .unwrap();
        let iv120 = m
            .implied_black_vol_pde(&rc, &ds, 120.0, mat, true, &cfg)
            .unwrap();
        let lift = iv70 - iv_atm;
        let rr = iv70 - iv120;
        assert!(
            lift > prev_put_lift + 1e-3,
            "p={p_val} OTM put lift: {lift} <= {prev_put_lift}"
        );
        assert!(
            rr > prev_rr_skew + 1e-3,
            "p={p_val} skew(70-120): {rr} <= {prev_rr_skew}"
        );
        prev_put_lift = lift;
        prev_rr_skew = rr;
    }

    // 2. High-vol symmetric-carry regime (sigma^2/2 > r - q + h0): deep OTM put implied vol
    //    (K = 45) AND default probability 1 - Q(0, T) BOTH strictly lift as p increases.
    let rc_sym = FlatForwardCurve::new(Date(0), 0.02);
    let ds_sym = DividendYieldSpec::Flat(0.02);
    let mut prev_abs_put_iv = 0.0_f64;
    let mut prev_def_prob = 0.0_f64;
    for &p_val in &[0.0, 0.8, 1.6, 2.4] {
        let m = DefaultableEquityJumpDiffusion::constant(100.0, 0.025, 0.30, p_val, 1.0).unwrap();
        let def_p = 1.0
            - m.survival_probability_fp(&rc_sym, &ds_sym, mat, &cfg)
                .unwrap();
        let iv45 = m
            .implied_black_vol_pde(&rc_sym, &ds_sym, 45.0, mat, false, &cfg)
            .unwrap();
        assert!(
            def_p > prev_def_prob + 1e-4,
            "p={p_val} default prob: {def_p} <= {prev_def_prob}"
        );
        assert!(
            iv45 > prev_abs_put_iv + 1e-3,
            "p={p_val} deep OTM put IV: {iv45} <= {prev_abs_put_iv}"
        );
        prev_def_prob = def_p;
        prev_abs_put_iv = iv45;
    }

    // 3. Calibrated (Q, ATM call) strong negative credit-equity skew & Rao-Blackwellized MC cross-check at p = 1.6:
    let pt = DejdMarketPoint::from_atm_black_vol(mat, (-0.03 * mat).exp(), 100.0, &rc, &ds, 0.25)
        .unwrap();
    let cal_p = DefaultableEquityJumpDiffusion::calibrate(
        100.0,
        &rc,
        &ds,
        1.6,
        1.0,
        &[pt],
        DejdBootstrapMode::Simultaneous,
        &cfg,
    )
    .unwrap();
    let iv70 = cal_p
        .model
        .implied_black_vol_pde(&rc, &ds, 70.0, mat, false, &cfg)
        .unwrap();
    let iv_atm = cal_p
        .model
        .implied_black_vol_pde(&rc, &ds, fwd, mat, true, &cfg)
        .unwrap();
    let iv120 = cal_p
        .model
        .implied_black_vol_pde(&rc, &ds, 120.0, mat, true, &cfg)
        .unwrap();
    assert!((iv_atm - 0.25).abs() < 2e-3);
    assert!(iv70 > iv_atm + 0.08 && iv_atm > iv120 + 0.01);

    // Rao-Blackwellized antithetic MC verification of p = 1.6 PDE put(70) and survival Q(0, 1.5):
    let h0_cal = cal_p.model.h0_pillars()[0];
    let sig_cal = cal_p.model.sigma_pillars()[0];
    let mut rng = NormalStream::new(2026_7777);
    let (n_pairs, n_steps) = (25_000usize, 120usize);
    let dt = mat / (n_steps as f64);
    let sdt = dt.sqrt();
    let df = rc.discount_factor(mat);
    let (mut q_acc, mut put70_acc) = (0.0, 0.0);
    for _ in 0..n_pairs {
        let (mut xp, mut xn, mut ap, mut an) = (0.0_f64, 0.0_f64, 1.0_f64, 1.0_f64);
        for _ in 0..n_steps {
            let z = rng.next_normal();
            let hp = (h0_cal * (-1.6 * xp).min(20.0).exp()).min(25.0);
            let hn = (h0_cal * (-1.6 * xn).min(20.0).exp()).min(25.0);
            ap *= (-hp * dt).exp();
            an *= (-hn * dt).exp();
            xp += (0.03 - 0.01 - 0.5 * sig_cal * sig_cal + hp) * dt + sig_cal * sdt * z;
            xn += (0.03 - 0.01 - 0.5 * sig_cal * sig_cal + hn) * dt - sig_cal * sdt * z;
        }
        q_acc += 0.5 * (ap + an);
        let sp = 100.0 * xp.exp();
        let sn = 100.0 * xn.exp();
        let pp = ap * (70.0 - sp).max(0.0) + (1.0 - ap) * 70.0;
        let pn = an * (70.0 - sn).max(0.0) + (1.0 - an) * 70.0;
        put70_acc += 0.5 * df * (pp + pn);
    }
    let mc_q = q_acc / (n_pairs as f64);
    let mc_put70 = put70_acc / (n_pairs as f64);
    let pde_put70 = cal_p
        .model
        .european_option_price_pde(&rc, &ds, 70.0, mat, false, &cfg)
        .unwrap();
    assert!(
        (mc_q - pt.survival_prob).abs() < 2e-3,
        "p=1.6 MC Q={mc_q} vs {}",
        pt.survival_prob
    );
    assert!(
        (mc_put70 - pde_put70).abs() < 6e-2,
        "p=1.6 MC put70={mc_put70} vs PDE={pde_put70}"
    );

    // Smooth wing clamping check on extreme low spot:
    let m_ext = DefaultableEquityJumpDiffusion::constant(100.0, 0.04, 0.25, 3.0, 1.0).unwrap();
    let h_tiny = m_ext.hazard_rate(0.5, 1e-4).unwrap();
    assert!(h_tiny.is_finite() && h_tiny > 0.0 && h_tiny <= m_ext.max_hazard_rate() + 1e-12);
}

#[test]
fn dejd_calibration_roundtrip_alternating_vs_simultaneous_and_ad() {
    let rc = FlatForwardCurve::new(Date(0), 0.032);
    let ds = DividendYieldSpec::Flat(0.010);
    let cfg = DejdGridConfig {
        space_steps: 141,
        time_steps_per_year: 36,
        force_fokker_planck: true,
        tolerance: 1e-9,
        ..DejdGridConfig::default()
    };

    let pillars = [
        (0.5, (-0.018 * 0.5_f64).exp(), 0.24),
        (1.25, (-0.018 * 0.5_f64 - 0.028 * 0.75).exp(), 0.26),
        (
            2.0,
            (-0.018 * 0.5_f64 - 0.028 * 0.75 - 0.035 * 0.75).exp(),
            0.275,
        ),
    ];
    let mkt: Vec<DejdMarketPoint<f64>> = pillars
        .iter()
        .map(|&(t, q, vol)| {
            DejdMarketPoint::from_atm_black_vol(t, q, 100.0, &rc, &ds, vol).unwrap()
        })
        .collect();

    let cal_alt = DefaultableEquityJumpDiffusion::calibrate(
        100.0,
        &rc,
        &ds,
        1.2,
        1.0,
        &mkt,
        DejdBootstrapMode::Alternating,
        &cfg,
    )
    .unwrap();
    let cal_sim = DefaultableEquityJumpDiffusion::calibrate(
        100.0,
        &rc,
        &ds,
        1.2,
        1.0,
        &mkt,
        DejdBootstrapMode::Simultaneous,
        &cfg,
    )
    .unwrap();

    assert!(cal_alt.used_fokker_planck && cal_sim.used_fokker_planck);
    assert!(cal_alt.max_survival_error < 1e-8 && cal_alt.max_call_rel_error < 1e-8);
    assert!(cal_sim.max_survival_error < 1e-8 && cal_sim.max_call_rel_error < 1e-8);

    // Alternating and Simultaneous must recover identical calibrated pillars:
    for (k, pt) in mkt.iter().enumerate() {
        assert!(
            (cal_alt.model.h0_pillars()[k] - cal_sim.model.h0_pillars()[k]).abs() < 1e-6,
            "strip {k} h0 alt vs sim"
        );
        assert!(
            (cal_alt.model.sigma_pillars()[k] - cal_sim.model.sigma_pillars()[k]).abs() < 1e-6,
            "strip {k} sigma alt vs sim"
        );
        // Re-price survival probability and call price via Fokker-Planck & backward PDE:
        let tk = pt.maturity;
        let q_pde = cal_sim
            .model
            .survival_probability_pde(&rc, &ds, tk, &cfg)
            .unwrap();
        let fwd_k = 100.0 * ds.discount_factor(tk) / rc.discount_factor(tk);
        let c_pde = cal_sim
            .model
            .european_option_price_pde(&rc, &ds, fwd_k, tk, true, &cfg)
            .unwrap();
        assert!(
            (q_pde - pt.survival_prob).abs() < 2e-3,
            "strip {k} Q PDE roundtrip"
        );
        assert!(
            (c_pde - pt.call_price).abs() / pt.call_price < 5e-3,
            "strip {k} Call PDE roundtrip"
        );
    }

    // Also test analytic p=0, eta=1 bootstrap roundtrip:
    let cfg_an = DejdGridConfig {
        force_fokker_planck: false,
        ..DejdGridConfig::default()
    };
    let cal_an = DefaultableEquityJumpDiffusion::calibrate(
        100.0,
        &rc,
        &ds,
        0.0,
        1.0,
        &mkt,
        DejdBootstrapMode::Simultaneous,
        &cfg_an,
    )
    .unwrap();
    assert!(!cal_an.used_fokker_planck);
    for pt in &mkt {
        let q_chk = cal_an.model.analytic_survival_p0(pt.maturity).unwrap();
        let fwd = 100.0 * ds.discount_factor(pt.maturity) / rc.discount_factor(pt.maturity);
        let c_chk = cal_an
            .model
            .analytic_option_price_p0_eta1(&rc, &ds, fwd, pt.maturity, true)
            .unwrap();
        assert!((q_chk - pt.survival_prob).abs() < 1e-13);
        assert!((c_chk - pt.call_price).abs() < 1e-12);
    }

    // AD Greeks (Dual<1> + ArenaTape) vs central FD for BOTH backward PDE and calibrated pillars:
    // Use fixed log-spot bounds so bump-and-revalue FD has zero grid-remeshing jitter:
    let ad_cfg = DejdGridConfig {
        space_steps: 91,
        time_steps_per_year: 24,
        force_fokker_planck: true,
        tolerance: 1e-10,
        log_spot_bounds: Some((-3.0, 3.0)),
        ..DejdGridConfig::default()
    };

    // (a) Backward PDE Greeks wrt (spot0, h0, sigma, p, eta):
    let (s0, h0_v, sig_v, p_v, eta_v) = (100.0, 0.03, 0.25, 1.1, 0.85);
    let eval_pde = |s: f64, h: f64, sig: f64, p: f64, eta: f64| -> f64 {
        let r = FlatForwardCurve::new(Date(0), 0.032);
        let d = DividendYieldSpec::Flat(0.010);
        let m = DefaultableEquityJumpDiffusion::constant(s, h, sig, p, eta).unwrap();
        m.european_option_price_pde(&r, &d, 90.0, 1.25, false, &ad_cfg)
            .unwrap()
    };
    let eps = 1e-5;
    let fd_pde = [
        (eval_pde(s0 + eps, h0_v, sig_v, p_v, eta_v) - eval_pde(s0 - eps, h0_v, sig_v, p_v, eta_v))
            / (2.0 * eps),
        (eval_pde(s0, h0_v + eps, sig_v, p_v, eta_v) - eval_pde(s0, h0_v - eps, sig_v, p_v, eta_v))
            / (2.0 * eps),
        (eval_pde(s0, h0_v, sig_v + eps, p_v, eta_v) - eval_pde(s0, h0_v, sig_v - eps, p_v, eta_v))
            / (2.0 * eps),
        (eval_pde(s0, h0_v, sig_v, p_v + eps, eta_v) - eval_pde(s0, h0_v, sig_v, p_v - eps, eta_v))
            / (2.0 * eps),
        (eval_pde(s0, h0_v, sig_v, p_v, eta_v + eps) - eval_pde(s0, h0_v, sig_v, p_v, eta_v - eps))
            / (2.0 * eps),
    ];

    // Dual<1> check on spot0 & sigma:
    let d_s0 = {
        let r = FlatForwardCurve::new(Date(0), Dual::<1>::from_f64(0.032));
        let d = DividendYieldSpec::Flat(Dual::<1>::from_f64(0.010));
        let m = DefaultableEquityJumpDiffusion::constant(
            Dual::variable(s0, 0),
            Dual::from_f64(h0_v),
            Dual::from_f64(sig_v),
            Dual::from_f64(p_v),
            Dual::from_f64(eta_v),
        )
        .unwrap();
        m.european_option_price_pde(&r, &d, Dual::from_f64(90.0), 1.25, false, &ad_cfg)
            .unwrap()
    };
    assert!(
        (d_s0.d[0] - fd_pde[0]).abs() < 1e-4,
        "Dual<1> PDE d/dS0: {} vs {}",
        d_s0.d[0],
        fd_pde[0]
    );

    // ArenaTape (TapeVar) reverse AD check on all 5 parameters simultaneously:
    {
        let guard = TapeScope::guard();
        let vars = TapeScope::with_active(|t| {
            [
                t.input(s0),
                t.input(h0_v),
                t.input(sig_v),
                t.input(p_v),
                t.input(eta_v),
            ]
        });
        let r = FlatForwardCurve::new(Date(0), TapeVar::from_f64(0.032));
        let d = DividendYieldSpec::Flat(TapeVar::from_f64(0.010));
        let m =
            DefaultableEquityJumpDiffusion::constant(vars[0], vars[1], vars[2], vars[3], vars[4])
                .unwrap();
        let px = m
            .european_option_price_pde(&r, &d, TapeVar::from_f64(90.0), 1.25, false, &ad_cfg)
            .unwrap();
        let mut tape = guard.stop().unwrap();
        let adj = tape.gradient_from(px);
        for i in 0..5 {
            let g_i = adj.gradient(vars[i]);
            assert!(
                (g_i - fd_pde[i]).abs() < 1e-6,
                "ArenaTape PDE grad[{i}]: {g_i} vs {}",
                fd_pde[i]
            );
        }
        tape.clear();
    }

    // (b) Calibration IFT AD wrt market survival probability Q_mkt and ATM call price C_mkt:
    let (q1_0, q2_0) = (
        (-0.025 * 0.5_f64).exp(),
        (-0.025 * 0.5 - 0.032 * 0.75_f64).exp(),
    );
    let c1_0 = DejdMarketPoint::from_atm_black_vol(0.5, q1_0, 100.0, &rc, &ds, 0.25)
        .unwrap()
        .call_price;
    let c2_0 = DejdMarketPoint::from_atm_black_vol(1.25, q2_0, 100.0, &rc, &ds, 0.27)
        .unwrap()
        .call_price;
    let eval_cal = |q2: f64, c2: f64| -> (f64, f64) {
        let r = FlatForwardCurve::new(Date(0), 0.032);
        let d = DividendYieldSpec::Flat(0.010);
        let pts = [
            DejdMarketPoint::from_call_price(0.5, q1_0, c1_0, None),
            DejdMarketPoint::from_call_price(1.25, q2, c2, None),
        ];
        let res = DefaultableEquityJumpDiffusion::calibrate(
            100.0,
            &r,
            &d,
            1.2,
            1.0,
            &pts,
            DejdBootstrapMode::Simultaneous,
            &ad_cfg,
        )
        .unwrap();
        (res.model.h0_pillars()[1], res.model.sigma_pillars()[1])
    };
    let h_fd = 1e-5;
    let (hp_q, sp_q) = eval_cal(q2_0 + h_fd, c2_0);
    let (hm_q, sm_q) = eval_cal(q2_0 - h_fd, c2_0);
    let (hp_c, sp_c) = eval_cal(q2_0, c2_0 + h_fd);
    let (hm_c, sm_c) = eval_cal(q2_0, c2_0 - h_fd);
    let fd_dh_dq = (hp_q - hm_q) / (2.0 * h_fd);
    let fd_ds_dq = (sp_q - sm_q) / (2.0 * h_fd);
    let fd_dh_dc = (hp_c - hm_c) / (2.0 * h_fd);
    let fd_ds_dc = (sp_c - sm_c) / (2.0 * h_fd);

    // Dual<1> check through 2-pillar Fokker-Planck calibration IFT (Alternating mode):
    {
        let r = FlatForwardCurve::new(Date(0), Dual::<1>::from_f64(0.032));
        let d = DividendYieldSpec::Flat(Dual::<1>::from_f64(0.010));
        let pts = [
            DejdMarketPoint::from_call_price(0.5, Dual::from_f64(q1_0), Dual::from_f64(c1_0), None),
            DejdMarketPoint::from_call_price(
                1.25,
                Dual::variable(q2_0, 0),
                Dual::from_f64(c2_0),
                None,
            ),
        ];
        let res = DefaultableEquityJumpDiffusion::calibrate(
            Dual::from_f64(100.0),
            &r,
            &d,
            Dual::from_f64(1.2),
            Dual::from_f64(1.0),
            &pts,
            DejdBootstrapMode::Alternating,
            &ad_cfg,
        )
        .unwrap();
        assert!((res.model.h0_pillars()[1].d[0] - fd_dh_dq).abs() < 1e-4);
        assert!((res.model.sigma_pillars()[1].d[0] - fd_ds_dq).abs() < 1e-4);
    }

    // ArenaTape through 2-pillar Fokker-Planck calibration IFT:
    {
        let guard = TapeScope::guard();
        let [q2_t, c2_t] = TapeScope::with_active(|t| [t.input(q2_0), t.input(c2_0)]);
        let r = FlatForwardCurve::new(Date(0), TapeVar::from_f64(0.032));
        let d = DividendYieldSpec::Flat(TapeVar::from_f64(0.010));
        let pts = [
            DejdMarketPoint::from_call_price(
                0.5,
                TapeVar::from_f64(q1_0),
                TapeVar::from_f64(c1_0),
                None,
            ),
            DejdMarketPoint::from_call_price(1.25, q2_t, c2_t, None),
        ];
        let res = DefaultableEquityJumpDiffusion::calibrate(
            TapeVar::from_f64(100.0),
            &r,
            &d,
            TapeVar::from_f64(1.2),
            TapeVar::from_f64(1.0),
            &pts,
            DejdBootstrapMode::Simultaneous,
            &ad_cfg,
        )
        .unwrap();
        let out_h = res.model.h0_pillars()[1];
        let out_s = res.model.sigma_pillars()[1];
        let mut tape = guard.stop().unwrap();
        let adj_h = tape.gradient_from(out_h);
        let adj_s = tape.gradient_from(out_s);
        assert!(
            (adj_h.gradient(q2_t) - fd_dh_dq).abs() < 1e-4,
            "IFT dh2/dQ2: {} vs {fd_dh_dq}",
            adj_h.gradient(q2_t)
        );
        assert!(
            (adj_h.gradient(c2_t) - fd_dh_dc).abs() < 1e-4,
            "IFT dh2/dC2: {} vs {fd_dh_dc}",
            adj_h.gradient(c2_t)
        );
        assert!(
            (adj_s.gradient(q2_t) - fd_ds_dq).abs() < 1e-4,
            "IFT ds2/dQ2: {} vs {fd_ds_dq}",
            adj_s.gradient(q2_t)
        );
        assert!(
            (adj_s.gradient(c2_t) - fd_ds_dc).abs() < 1e-4,
            "IFT ds2/dC2: {} vs {fd_ds_dc}",
            adj_s.gradient(c2_t)
        );
        tape.clear();
    }
}

#[test]
fn tape_rollback_zero_leak_on_invalid_inputs() {
    let guard = TapeScope::guard();
    let [neg, bad_eta, pos_spot] =
        TapeScope::with_active(|t| [t.input(-0.1), t.input(1.5), t.input(100.0)]);
    let cam = sample_cam_ir_fx_eq::<TapeVar>(
        TapeVar::from_f64(0.20),
        TapeVar::from_f64(0.10),
        TapeVar::from_f64(-0.2),
    );
    let (jy, cirpp) = sample_jy_and_cirpp::<TapeVar>();
    let dom = sample_dom_curve::<TapeVar>();
    let for_c = sample_for_curve::<TapeVar>();
    let curves: [&dyn YieldTermStructure<TapeVar>; 2] = [&dom, &for_c];
    let ts = CrossAssetImpliedTermStructures::try_new(cam.clone(), vec![jy], vec![cirpp]).unwrap();
    let eng = AnalyticCrossAssetLgmEqEngine::try_new(cam, 1, 0).unwrap();

    let before = TapeScope::with_active(|t| t.len());

    // Invalid CrossAssetImpliedTermStructures calls:
    assert!(
        ts.discount_factor(0, &dom, 2.0, 1.0, TapeVar::from_f64(0.0))
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    assert!(
        ts.discount_factor(5, &dom, 0.0, 1.0, TapeVar::from_f64(0.0))
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    assert!(
        ts.jy_forward_cpi(
            0,
            &dom,
            &for_c,
            0.5,
            1.0,
            TapeVar::zero(),
            TapeVar::zero(),
            neg
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    assert!(
        ts.cirpp_survival_probability(9, 0.0, 1.0, TapeVar::from_f64(0.02))
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    assert!(ts.fx_vol(0, 1.0).unwrap().implied_vol(0.5).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    assert!(ts.eq_vol(0, 1.0).unwrap().implied_vol(0.5).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    assert!(
        ts.swaption_vol(0, &dom, 0.0, TapeVar::zero())
            .unwrap()
            .shifted_lognormal_vol(1.0, 1.0, &[2.0, 3.0], &[1.0, 1.0], None, neg)
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // Invalid AnalyticCrossAssetLgmEqEngine calls:
    assert!(
        eng.price(&curves, 1.0, neg, true, CrossAssetLgmEqPayoffMode::Native,)
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    assert!(
        eng.price(
            &curves,
            1.0,
            pos_spot,
            true,
            CrossAssetLgmEqPayoffMode::Quanto {
                fx_conversion_rate: neg
            },
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // Invalid DEJD calls:
    assert!(
        DefaultableEquityJumpDiffusion::constant(
            pos_spot,
            TapeVar::from_f64(0.02),
            TapeVar::from_f64(0.2),
            neg,
            TapeVar::one()
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    assert!(
        DefaultableEquityJumpDiffusion::constant(
            pos_spot,
            TapeVar::from_f64(0.02),
            TapeVar::from_f64(0.2),
            TapeVar::one(),
            bad_eta
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let valid_dejd = DefaultableEquityJumpDiffusion::constant(
        pos_spot,
        TapeVar::from_f64(0.03),
        TapeVar::from_f64(0.25),
        TapeVar::from_f64(1.0),
        TapeVar::one(),
    )
    .unwrap();
    let ds = DividendYieldSpec::Flat(TapeVar::from_f64(0.01));
    let before2 = TapeScope::with_active(|t| t.len());
    assert!(
        valid_dejd
            .european_option_price_pde(&dom, &ds, neg, 1.0, true, &DejdGridConfig::default())
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before2);

    // Non-decreasing survival probabilities (calendar arbitrage) in calibration:
    let bad_pts = [
        DejdMarketPoint::from_call_price(
            0.5,
            TapeVar::from_f64(0.95),
            TapeVar::from_f64(6.0),
            None,
        ),
        DejdMarketPoint::from_call_price(
            1.0,
            TapeVar::from_f64(0.97),
            TapeVar::from_f64(9.0),
            None,
        ),
    ];
    assert!(matches!(
        DefaultableEquityJumpDiffusion::calibrate(
            pos_spot,
            &dom,
            &ds,
            TapeVar::from_f64(1.0),
            TapeVar::one(),
            &bad_pts,
            DejdBootstrapMode::Simultaneous,
            &DejdGridConfig::default(),
        ),
        Err(DejdError::CalendarArbitrage { step: 1, .. })
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before2);

    let mut tape = guard.stop().unwrap();
    tape.clear();
}

#[test]
fn cam_implied_swaption_vol_otm_varadhan_tail_and_zero_alpha_tangent() {
    let t_h = 2.0;
    let swap_start = 2.5;
    let pay = [3.0, 4.0, 5.0, 6.0];
    let acc = [1.0; 4];
    let z_t = 0.015;

    let dom_f = sample_dom_curve::<f64>();
    let cam_f = sample_cam_ir_fx_eq::<f64>(0.22, 0.11, -0.35);
    let ts_f = CrossAssetImpliedTermStructures::from_model(cam_f.clone()).unwrap();
    let sw_v = ts_f.swaption_vol(0, &dom_f, t_h, z_t).unwrap();
    let quote = sw_v
        .swap_par_rate_and_annuity(swap_start, &pay, &acc)
        .unwrap();
    let par = quote.par_rate;
    let ir0 = &cam_f.ir[0];
    let yts = ts_f.yield_curve(0, &dom_f, t_h, z_t).unwrap();
    let p0 = yts.discount_bond(swap_start).unwrap();
    let h0 = ir0.h(swap_start);

    // 1. OTM short-expiry & deep-tail (|x*| / sqrt(Delta zeta) > 8, previously underflowing at dt = 1e-4):
    let otm_strikes = [par + 0.02, par + 0.05, par - 0.02];
    for &k in &otm_strikes {
        let n0 = sw_v
            .normal_vol(t_h, swap_start, &pay, &acc, Some(k))
            .unwrap();
        let b0 = sw_v
            .black_vol(t_h, swap_start, &pay, &acc, Some(k))
            .unwrap();
        let shift = 0.03;
        let s0 = sw_v
            .shifted_lognormal_vol(t_h, swap_start, &pay, &acc, Some(k), shift)
            .unwrap();
        assert!(n0.is_finite() && n0 > 0.0 && b0.is_finite() && b0 > 0.0 && s0.is_finite());

        // Check exact zero-variance Jamshidian root x* inferred from Normal vol:
        let alpha_t = ir0.alpha(t_h);
        let x_star = (k - par) * alpha_t / n0;
        let resid: f64 = pay
            .iter()
            .zip(&acc)
            .enumerate()
            .map(|(i, (&tp, &tau))| {
                let ci = if i + 1 == pay.len() {
                    k * tau + 1.0
                } else {
                    k * tau
                };
                ci * yts.discount_bond(tp).unwrap() * (-(ir0.h(tp) - h0) * x_star).exp()
            })
            .sum::<f64>()
            - p0;
        assert!(
            resid.abs() < 1e-13,
            "zero-var Jamshidian residual at K={k}: {resid}"
        );
        // Check exact Black and SLN Varadhan geodesic identities:
        let b_expected = ((k / par).ln().abs() / x_star.abs()) * alpha_t;
        let s_expected = (((k + shift) / (par + shift)).ln().abs() / x_star.abs()) * alpha_t;
        assert!((b0 - b_expected).abs() < 1e-13);
        assert!((s0 - s_expected).abs() < 1e-13);

        // Smooth convergence as dt -> 0+ without Gaussian tail underflow:
        for &dt in &[1e-4, 1e-7, 1e-10, 0.0] {
            let n_dt = sw_v
                .normal_vol(t_h + dt, swap_start, &pay, &acc, Some(k))
                .unwrap();
            let b_dt = sw_v
                .black_vol(t_h + dt, swap_start, &pay, &acc, Some(k))
                .unwrap();
            let s_dt = sw_v
                .shifted_lognormal_vol(t_h + dt, swap_start, &pay, &acc, Some(k), shift)
                .unwrap();
            assert!(n_dt.is_finite() && b_dt.is_finite() && s_dt.is_finite());
            let tol = (1e-2 * dt.max(1e-10)).max(1e-10);
            assert!(
                (n_dt - n0).abs() < tol,
                "OTM N dt={dt} K={k}: {n_dt} vs {n0}"
            );
            assert!(
                (b_dt - b0).abs() < tol * 10.0,
                "OTM B dt={dt} K={k}: {b_dt} vs {b0}"
            );
            assert!(
                (s_dt - s0).abs() < tol * 10.0,
                "OTM SLN dt={dt} K={k}: {s_dt} vs {s0}"
            );
        }
    }

    // Also verify negative OTM strike under shifted-lognormal at dt = 1e-4 and dt = 0.0:
    let neg_k = -0.005;
    let s_neg_0 = sw_v
        .shifted_lognormal_vol(t_h, swap_start, &pay, &acc, Some(neg_k), 0.03)
        .unwrap();
    let s_neg_dt = sw_v
        .shifted_lognormal_vol(t_h + 1e-4, swap_start, &pay, &acc, Some(neg_k), 0.03)
        .unwrap();
    assert!(s_neg_0.is_finite() && s_neg_0 > 0.0 && (s_neg_dt - s_neg_0).abs() < 1e-5);

    // 2. Dual<1> and ArenaTape AD on OTM Varadhan vol (both dt = 0.0 and deep-tail dt = 1e-4):
    let k_otm = par + 0.025;
    let eps = 1e-6;
    for &dt in &[0.0, 1e-4] {
        let eval_f = |zv: f64, kv: f64| -> (f64, f64) {
            let sw = ts_f.swaption_vol(0, &dom_f, t_h, zv).unwrap();
            let nv = sw
                .normal_vol(t_h + dt, swap_start, &pay, &acc, Some(kv))
                .unwrap();
            let bv = sw
                .black_vol(t_h + dt, swap_start, &pay, &acc, Some(kv))
                .unwrap();
            (nv, bv)
        };
        let (np_z, bp_z) = eval_f(z_t + eps, k_otm);
        let (nm_z, bm_z) = eval_f(z_t - eps, k_otm);
        let (np_k, bp_k) = eval_f(z_t, k_otm + eps);
        let (nm_k, bm_k) = eval_f(z_t, k_otm - eps);
        let (fd_nz, fd_bz) = ((np_z - nm_z) / (2.0 * eps), (bp_z - bm_z) / (2.0 * eps));
        let (fd_nk, fd_bk) = ((np_k - nm_k) / (2.0 * eps), (bp_k - bm_k) / (2.0 * eps));

        let dom_d = sample_dom_curve::<Dual<1>>();
        let cam_d = sample_cam_ir_fx_eq::<Dual<1>>(
            Dual::from_f64(0.22),
            Dual::from_f64(0.11),
            Dual::from_f64(-0.35),
        );
        let ts_d = CrossAssetImpliedTermStructures::from_model(cam_d).unwrap();
        let sw_dz = ts_d
            .swaption_vol(0, &dom_d, t_h, Dual::variable(z_t, 0))
            .unwrap();
        let nv_dz = sw_dz
            .normal_vol(
                t_h + dt,
                swap_start,
                &pay,
                &acc,
                Some(Dual::from_f64(k_otm)),
            )
            .unwrap();
        let bv_dz = sw_dz
            .black_vol(
                t_h + dt,
                swap_start,
                &pay,
                &acc,
                Some(Dual::from_f64(k_otm)),
            )
            .unwrap();
        assert!((nv_dz.d[0] - fd_nz).abs() < 1e-7);
        assert!((bv_dz.d[0] - fd_bz).abs() < 1e-6);

        let guard = TapeScope::guard();
        let [z_tv, k_tv] = TapeScope::with_active(|t| [t.input(z_t), t.input(k_otm)]);
        let dom_tv = sample_dom_curve::<TapeVar>();
        let cam_tv = sample_cam_ir_fx_eq::<TapeVar>(
            TapeVar::from_f64(0.22),
            TapeVar::from_f64(0.11),
            TapeVar::from_f64(-0.35),
        );
        let ts_tv = CrossAssetImpliedTermStructures::from_model(cam_tv).unwrap();
        let sw_tv = ts_tv.swaption_vol(0, &dom_tv, t_h, z_tv).unwrap();
        let nv_tv = sw_tv
            .normal_vol(t_h + dt, swap_start, &pay, &acc, Some(k_tv))
            .unwrap();
        let bv_tv = sw_tv
            .black_vol(t_h + dt, swap_start, &pay, &acc, Some(k_tv))
            .unwrap();
        let mut tape = guard.stop().unwrap();
        let adj_n = tape.gradient_from(nv_tv);
        let adj_b = tape.gradient_from(bv_tv);
        assert!((adj_n.gradient(z_tv) - fd_nz).abs() < 1e-7);
        assert!((adj_n.gradient(k_tv) - fd_nk).abs() < 1e-7);
        assert!((adj_b.gradient(z_tv) - fd_bz).abs() < 1e-6);
        assert!((adj_b.gradient(k_tv) - fd_bk).abs() < 1e-6);
        tape.clear();
    }

    // 3. Exact right-tangent d(sigma_imp)/d(alpha)|_{alpha=0+} = dist(F, K) / |x*(K)| for OTM K != F:
    let build_const_cam = |alpha: Dual<1>| -> CrossAssetModel<Dual<1>> {
        let ir = IrLgm1fParametrization::from_lgm_constant(Dual::from_f64(0.035), alpha).unwrap();
        CrossAssetModel::try_new(
            vec![ir],
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            vec![vec![Dual::one()]],
        )
        .unwrap()
    };
    let dom_d = sample_dom_curve::<Dual<1>>();
    let cam_a0 = build_const_cam(Dual::variable(0.0, 0));
    let ts_a0 = CrossAssetImpliedTermStructures::from_model(cam_a0).unwrap();
    let sw_a0 = ts_a0
        .swaption_vol(0, &dom_d, 0.5, Dual::from_f64(0.01))
        .unwrap();
    let par_a0 = sw_a0
        .swap_par_rate_and_annuity(2.0, &[3.0, 4.0, 5.0], &[1.0; 3])
        .unwrap()
        .par_rate
        .val();

    let h_a = 1e-6;
    let cam_ae = CrossAssetModel::try_new(
        vec![IrLgm1fParametrization::from_lgm_constant(0.035, h_a).unwrap()],
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        vec![vec![1.0]],
    )
    .unwrap();
    let ts_ae = CrossAssetImpliedTermStructures::from_model(cam_ae).unwrap();
    let sw_ae = ts_ae.swaption_vol(0, &dom_f, 0.5, 0.01).unwrap();

    for &k_otm in &[par_a0 + 0.02, par_a0 - 0.015] {
        let nv0 = sw_a0
            .normal_vol(
                1.5,
                2.0,
                &[3.0, 4.0, 5.0],
                &[1.0; 3],
                Some(Dual::from_f64(k_otm)),
            )
            .unwrap();
        let bv0 = sw_a0
            .black_vol(
                1.5,
                2.0,
                &[3.0, 4.0, 5.0],
                &[1.0; 3],
                Some(Dual::from_f64(k_otm)),
            )
            .unwrap();
        let nve = sw_ae
            .normal_vol(1.5, 2.0, &[3.0, 4.0, 5.0], &[1.0; 3], Some(k_otm))
            .unwrap();
        let bve = sw_ae
            .black_vol(1.5, 2.0, &[3.0, 4.0, 5.0], &[1.0; 3], Some(k_otm))
            .unwrap();
        assert_eq!(nv0.val, 0.0);
        assert_eq!(bv0.val, 0.0);
        assert!(nv0.d[0] > 0.5 && bv0.d[0] > 5.0);
        assert!(
            (nv0.d[0] - nve / h_a).abs() < 1e-9,
            "alpha=0+ OTM N tangent K={k_otm}: {} vs {}",
            nv0.d[0],
            nve / h_a
        );
        assert!(
            (bv0.d[0] - bve / h_a).abs() < 1e-8,
            "alpha=0+ OTM B tangent K={k_otm}: {} vs {}",
            bv0.d[0],
            bve / h_a
        );

        // ArenaTape check at alpha = 0+ for OTM strike:
        let guard = TapeScope::guard();
        let alpha_tv = TapeScope::with_active(|t| t.input(0.0));
        let dom_tv = sample_dom_curve::<TapeVar>();
        let ir_tv =
            IrLgm1fParametrization::from_lgm_constant(TapeVar::from_f64(0.035), alpha_tv).unwrap();
        let cam_tv = CrossAssetModel::try_new(
            vec![ir_tv],
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            vec![vec![TapeVar::one()]],
        )
        .unwrap();
        let ts_tv = CrossAssetImpliedTermStructures::from_model(cam_tv).unwrap();
        let sw_tv = ts_tv
            .swaption_vol(0, &dom_tv, 0.5, TapeVar::from_f64(0.01))
            .unwrap();
        let bv_tv = sw_tv
            .black_vol(
                1.5,
                2.0,
                &[3.0, 4.0, 5.0],
                &[1.0; 3],
                Some(TapeVar::from_f64(k_otm)),
            )
            .unwrap();
        let mut tape = guard.stop().unwrap();
        let adj = tape.gradient_from(bv_tv);
        assert!((adj.gradient(alpha_tv) - bv0.d[0]).abs() < 1e-11);
        tape.clear();
    }
}

#[test]
fn tape_rollback_zero_leak_on_delegating_methods_with_active_inputs() {
    let guard = TapeScope::guard();
    let [r_dom, r_for, s_eq, s_fx, neg_k] = TapeScope::with_active(|t| {
        [
            t.input(0.035),
            t.input(0.02),
            t.input(85.0),
            t.input(1.12),
            t.input(-5.0),
        ]
    });

    // Build active curves and model whose initial_state() / discount_factor() record tape ops:
    let dom = ZeroCurve::new(Date(0), vec![1.0, 5.0], vec![r_dom, r_dom + 0.005]);
    let for_c = ZeroCurve::new(Date(0), vec![1.0, 5.0], vec![r_for, r_for + 0.004]);
    let ir_usd =
        IrLgm1fParametrization::from_lgm_constant(TapeVar::from_f64(0.03), TapeVar::from_f64(0.01))
            .unwrap();
    let ir_eur =
        IrLgm1fParametrization::from_lgm_constant(TapeVar::from_f64(0.03), TapeVar::from_f64(0.01))
            .unwrap();
    let fx = FxBsComponent::constant(s_fx, TapeVar::from_f64(0.10)).unwrap();
    let eq = EqBsComponent::constant(1, s_eq, TapeVar::from_f64(0.015), TapeVar::from_f64(0.22))
        .unwrap();
    let o = TapeVar::one();
    let z = TapeVar::zero();
    let corr = vec![
        vec![o, z, z, z],
        vec![z, o, z, z],
        vec![z, z, o, z],
        vec![z, z, z, o],
    ];
    let cam = CrossAssetModel::try_new(
        vec![ir_usd, ir_eur],
        vec![fx],
        Vec::new(),
        Vec::new(),
        vec![eq],
        Vec::new(),
        corr,
    )
    .unwrap();
    let curves: [&dyn YieldTermStructure<TapeVar>; 2] = [&dom, &for_c];
    let ts = CrossAssetImpliedTermStructures::from_model(cam.clone()).unwrap();
    let eng = AnalyticCrossAssetLgmEqEngine::try_new(cam, 0, 0).unwrap();
    let sw_v = ts.swaption_vol(0, &dom, 1.5, TapeVar::zero()).unwrap();

    let before = TapeScope::with_active(|t| t.len());

    // AnalyticCrossAssetLgmEqEngine::{valuation, price} call model.initial_state() (recording ln(spot0))
    // before valuation_conditional fails on invalid strike <= 0:
    assert!(
        eng.valuation(&curves, 1.0, neg_k, true, CrossAssetLgmEqPayoffMode::Native)
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    assert!(
        eng.price(
            &curves,
            1.0,
            neg_k,
            true,
            CrossAssetLgmEqPayoffMode::Composite
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // CrossAssetImpliedTermStructures::{discount_factor, forward_ibor_rate, swap_par_rate_and_annuity}
    // call yield_curve() (recording initial_curve.discount_factor(t)) before failing on invalid maturity/schedule:
    assert!(
        ts.discount_factor(0, &dom, 1.5, 1.0, TapeVar::zero())
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    assert!(
        ts.forward_ibor_rate(0, &dom, 1.5, 2.0, 1.8, None, TapeVar::zero())
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    assert!(
        ts.swap_par_rate_and_annuity(0, &dom, 1.5, 1.0, &[2.0, 3.0], &[1.0, 1.0], TapeVar::zero())
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // CamImpliedSwaptionVol::swap_par_rate_and_annuity chains CamImpliedYieldCurve::try_new before failing:
    assert!(
        sw_v.swap_par_rate_and_annuity(1.0, &[2.0, 3.0], &[1.0, 1.0])
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // AnalyticCrossAssetLgmEqEngine::{average_equity_variance, forward_equity_variance}:
    assert!(eng.average_equity_variance(1.5, 1.0).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    assert!(eng.forward_equity_variance(1.5, 1.0).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let mut tape = guard.stop().unwrap();
    tape.clear();
}

#[test]
fn dejd_zero_forward_hazard_strip_ad_fokker_planck_and_analytic_p0() {
    let rc_f = FlatForwardCurve::new(Date(0), 0.032);
    let ds_f = DividendYieldSpec::Flat(0.010);
    let fp_cfg = DejdGridConfig {
        space_steps: 91,
        time_steps_per_year: 24,
        force_fokker_planck: true,
        tolerance: 1e-10,
        log_spot_bounds: Some((-3.0, 3.0)),
        ..DejdGridConfig::default()
    };

    let c1_val = DejdMarketPoint::from_atm_black_vol(0.5, 1.0, 100.0, &rc_f, &ds_f, 0.25)
        .unwrap()
        .call_price;
    let c2_val = DejdMarketPoint::from_atm_black_vol(1.25, 0.96, 100.0, &rc_f, &ds_f, 0.27)
        .unwrap()
        .call_price;

    // 1. Fokker-Planck (p = 1.2) zero-hazard on pillar 0 (Q_0 = 1.0) with Dual<1>:
    let eval_fp_p0 = |q0: f64| -> (f64, f64) {
        let pts = [DejdMarketPoint::from_call_price(0.5, q0, c1_val, None)];
        let res = DefaultableEquityJumpDiffusion::calibrate(
            100.0,
            &rc_f,
            &ds_f,
            1.2,
            1.0,
            &pts,
            DejdBootstrapMode::Simultaneous,
            &fp_cfg,
        )
        .unwrap();
        (res.model.h0_pillars()[0], res.model.sigma_pillars()[0])
    };
    let eps = 1e-5;
    let (h_0, s_0) = eval_fp_p0(1.0);
    let (h_m, s_m) = eval_fp_p0(1.0 - eps);
    let fd_dh0_dq0 = (h_0 - h_m) / eps;
    let fd_ds0_dq0 = (s_0 - s_m) / eps;

    let rc_d = FlatForwardCurve::new(Date(0), Dual::<1>::from_f64(0.032));
    let ds_d = DividendYieldSpec::Flat(Dual::<1>::from_f64(0.010));
    let res_d0 = DefaultableEquityJumpDiffusion::calibrate(
        Dual::from_f64(100.0),
        &rc_d,
        &ds_d,
        Dual::from_f64(1.2),
        Dual::from_f64(1.0),
        &[DejdMarketPoint::from_call_price(
            0.5,
            Dual::variable(1.0, 0),
            Dual::from_f64(c1_val),
            None,
        )],
        DejdBootstrapMode::Simultaneous,
        &fp_cfg,
    )
    .unwrap();
    assert_eq!(res_d0.model.h0_pillars()[0].val, 0.0);
    assert!(
        (res_d0.model.h0_pillars()[0].d[0] - fd_dh0_dq0).abs() < 1e-3,
        "FP zero-h pillar 0 dh0/dQ0: {} vs {fd_dh0_dq0}",
        res_d0.model.h0_pillars()[0].d[0]
    );
    assert!(
        (res_d0.model.sigma_pillars()[0].d[0] - fd_ds0_dq0).abs() < 1e-3,
        "FP zero-h pillar 0 ds0/dQ0: {} vs {fd_ds0_dq0}",
        res_d0.model.sigma_pillars()[0].d[0]
    );

    // 2. Fokker-Planck (p = 1.2) flat 2nd strip (Q_1 == Q_0 = 0.96) with ArenaTape:
    let q_flat = 0.96;
    let eval_fp_flat2 = |q0: f64, q1: f64| -> (f64, f64) {
        let pts = [
            DejdMarketPoint::from_call_price(0.5, q0, c1_val, None),
            DejdMarketPoint::from_call_price(1.25, q1, c2_val, None),
        ];
        let res = DefaultableEquityJumpDiffusion::calibrate(
            100.0,
            &rc_f,
            &ds_f,
            1.2,
            1.0,
            &pts,
            DejdBootstrapMode::Alternating,
            &fp_cfg,
        )
        .unwrap();
        (res.model.h0_pillars()[1], res.model.sigma_pillars()[1])
    };
    let (h1_0, s1_0) = eval_fp_flat2(q_flat, q_flat);
    let (h1_q1m, s1_q1m) = eval_fp_flat2(q_flat, q_flat - eps);
    let (h1_q0p, s1_q0p) = eval_fp_flat2(q_flat + eps, q_flat);
    let fd_dh1_dq1 = (h1_0 - h1_q1m) / eps;
    let fd_ds1_dq1 = (s1_0 - s1_q1m) / eps;
    let fd_dh1_dq0 = (h1_q0p - h1_0) / eps;
    let fd_ds1_dq0 = (s1_q0p - s1_0) / eps;

    {
        let guard = TapeScope::guard();
        let [q0_tv, q1_tv] = TapeScope::with_active(|t| [t.input(q_flat), t.input(q_flat)]);
        let rc_tv = FlatForwardCurve::new(Date(0), TapeVar::from_f64(0.032));
        let ds_tv = DividendYieldSpec::Flat(TapeVar::from_f64(0.010));
        let pts = [
            DejdMarketPoint::from_call_price(0.5, q0_tv, TapeVar::from_f64(c1_val), None),
            DejdMarketPoint::from_call_price(1.25, q1_tv, TapeVar::from_f64(c2_val), None),
        ];
        let res = DefaultableEquityJumpDiffusion::calibrate(
            TapeVar::from_f64(100.0),
            &rc_tv,
            &ds_tv,
            TapeVar::from_f64(1.2),
            TapeVar::from_f64(1.0),
            &pts,
            DejdBootstrapMode::Alternating,
            &fp_cfg,
        )
        .unwrap();
        let h1_tv = res.model.h0_pillars()[1];
        let s1_tv = res.model.sigma_pillars()[1];
        assert_eq!(h1_tv.val(), 0.0);
        let mut tape = guard.stop().unwrap();
        let adj_h1 = tape.gradient_from(h1_tv);
        let adj_s1 = tape.gradient_from(s1_tv);
        assert!(
            (adj_h1.gradient(q1_tv) - fd_dh1_dq1).abs() < 2e-3,
            "FP flat strip dh1/dQ1: {} vs {fd_dh1_dq1}",
            adj_h1.gradient(q1_tv)
        );
        assert!(
            (adj_h1.gradient(q0_tv) - fd_dh1_dq0).abs() < 2e-3,
            "FP flat strip dh1/dQ0: {} vs {fd_dh1_dq0}",
            adj_h1.gradient(q0_tv)
        );
        assert!(
            (adj_s1.gradient(q1_tv) - fd_ds1_dq1).abs() < 2e-3,
            "FP flat strip ds1/dQ1: {} vs {fd_ds1_dq1}",
            adj_s1.gradient(q1_tv)
        );
        assert!(
            (adj_s1.gradient(q0_tv) - fd_ds1_dq0).abs() < 2e-3,
            "FP flat strip ds1/dQ0: {} vs {fd_ds1_dq0}",
            adj_s1.gradient(q0_tv)
        );
        tape.clear();
    }

    // 3. Analytic p = 0, eta = 1 (calibrate_analytic_p0) zero-hazard on pillar 0 and flat strip 1:
    let an_cfg = DejdGridConfig {
        force_fokker_planck: false,
        ..DejdGridConfig::default()
    };
    let res_an_d = DefaultableEquityJumpDiffusion::calibrate(
        Dual::from_f64(100.0),
        &rc_d,
        &ds_d,
        Dual::from_f64(0.0),
        Dual::from_f64(1.0),
        &[DejdMarketPoint::from_call_price(
            0.5,
            Dual::variable(1.0, 0),
            Dual::from_f64(c1_val),
            None,
        )],
        DejdBootstrapMode::Simultaneous,
        &an_cfg,
    )
    .unwrap();
    assert!(!res_an_d.used_fokker_planck);
    assert_eq!(res_an_d.model.h0_pillars()[0].val, 0.0);
    assert!(
        (res_an_d.model.h0_pillars()[0].d[0] - (-1.0 / 0.5)).abs() < 1e-12,
        "analytic p=0 dh0/dQ0 at Q0=1: {}",
        res_an_d.model.h0_pillars()[0].d[0]
    );

    {
        let guard = TapeScope::guard();
        let [q0_tv, q1_tv] = TapeScope::with_active(|t| [t.input(q_flat), t.input(q_flat)]);
        let rc_tv = FlatForwardCurve::new(Date(0), TapeVar::from_f64(0.032));
        let ds_tv = DividendYieldSpec::Flat(TapeVar::from_f64(0.010));
        let pts = [
            DejdMarketPoint::from_call_price(0.5, q0_tv, TapeVar::from_f64(c1_val), None),
            DejdMarketPoint::from_call_price(1.25, q1_tv, TapeVar::from_f64(c2_val), None),
        ];
        let res = DefaultableEquityJumpDiffusion::calibrate(
            TapeVar::from_f64(100.0),
            &rc_tv,
            &ds_tv,
            TapeVar::from_f64(0.0),
            TapeVar::from_f64(1.0),
            &pts,
            DejdBootstrapMode::Simultaneous,
            &an_cfg,
        )
        .unwrap();
        assert!(!res.used_fokker_planck);
        let h1_tv = res.model.h0_pillars()[1];
        assert_eq!(h1_tv.val(), 0.0);
        let mut tape = guard.stop().unwrap();
        let adj = tape.gradient_from(h1_tv);
        let dt1 = 1.25 - 0.5;
        assert!((adj.gradient(q1_tv) - (-1.0 / (q_flat * dt1))).abs() < 1e-12);
        assert!((adj.gradient(q0_tv) - (1.0 / (q_flat * dt1))).abs() < 1e-12);
        tape.clear();
    }
}

#[test]
fn dejd_expiry_is_point_payoff_and_invalid_density_returns_error() {
    let rc = FlatForwardCurve::new(Date(0), 0.035);
    let ds = DividendYieldSpec::Flat(0.012);
    let cfg = DejdGridConfig::default();
    let model = DefaultableEquityJumpDiffusion::constant(100.0, 0.03, 0.2, 0.5, 0.4).unwrap();
    let mut density = model.fokker_planck_density(&rc, &ds, 0.0, &cfg).unwrap();
    for strike in [100.0, 99.99, 100.01] {
        for call in [true, false] {
            let payoff = f64::max(if call { 100.0 - strike } else { strike - 100.0 }, 0.0);
            let pde = model
                .european_option_pde(&rc, &ds, strike, 0.0, call, &cfg)
                .unwrap();
            assert_eq!(pde.price, payoff);
            assert_eq!(pde.values[pde.spot_index], payoff);
            assert_eq!(
                density
                    .european_option_price(100.0, 1.0, strike, 0.4, call)
                    .unwrap(),
                payoff
            );
        }
    }
    density.surviving_masses.pop();
    assert!(
        density
            .european_option_price(100.0, 1.0, 90.0, 0.4, true)
            .is_err()
    );
}

#[test]
fn dejd_hazard_caps_hold_for_analytic_and_numerical_survival() {
    let rc = FlatForwardCurve::new(Date(0), 0.0);
    let ds = DividendYieldSpec::Flat(0.0);
    for cap in [1e-5, 0.03] {
        let model = DefaultableEquityJumpDiffusion::try_new_with_hazard_cap(
            100.0,
            vec![1.0],
            vec![cap * 3.0],
            vec![0.2],
            0.0,
            1.0,
            cap,
        )
        .unwrap();
        let h = model.hazard_rate(1.0, 100.0).unwrap();
        assert!((0.0..=cap).contains(&h));
        let q = model.analytic_survival_p0(1.0).unwrap();
        assert!((q - (-h).exp()).abs() < 1e-14);
        let fp = model
            .survival_probability_fp(&rc, &ds, 1.0, &DejdGridConfig::default())
            .unwrap();
        assert!((q - fp).abs() < 1e-6);
    }
}

#[test]
fn dejd_calibration_respects_hazard_cap_in_both_solvers() {
    let rc = FlatForwardCurve::new(Date(0), 0.0);
    let ds = DividendYieldSpec::Flat(0.0);
    for (cap, hazard, force_fokker_planck) in [(0.03, 0.0299_f64, false), (1e-5, 5e-6, true)] {
        let cfg = DejdGridConfig {
            max_hazard_rate: cap,
            force_fokker_planck,
            ..Default::default()
        };
        let calibrate = |h: f64| {
            let pt = DejdMarketPoint::from_atm_black_vol(1.0, (-h).exp(), 100.0, &rc, &ds, 0.25)
                .unwrap();
            DefaultableEquityJumpDiffusion::calibrate(
                100.0,
                &rc,
                &ds,
                0.0,
                1.0,
                &[pt],
                DejdBootstrapMode::Simultaneous,
                &cfg,
            )
        };
        let fit = calibrate(hazard).unwrap();
        assert!((fit.model.hazard_rate(1.0, 100.0).unwrap() - hazard).abs() < 1e-9);
        assert!(calibrate(2.0 * cap).is_err());
    }
}

#[test]
fn dejd_saturated_hazard_grid_and_long_maturity_prices() {
    let rc = FlatForwardCurve::new(Date(0), 0.0);
    let ds = DividendYieldSpec::Flat(0.0);
    let density = |h| {
        DefaultableEquityJumpDiffusion::try_new_with_hazard_cap(
            100.0,
            vec![1.0],
            vec![h],
            vec![0.2],
            0.0,
            1.0,
            0.03,
        )
        .unwrap()
        .fokker_planck_density(&rc, &ds, 1.0, &DejdGridConfig::default())
        .unwrap()
    };
    assert_eq!(density(1.0), density(1000.0));
    let model = DefaultableEquityJumpDiffusion::constant(100.0, 100.0, 0.2, 0.0, 1.0).unwrap();
    for (call, expected) in [(true, 100.0), (false, 90.0)] {
        assert_eq!(
            model
                .analytic_option_price_p0_eta1(&rc, &ds, 90.0, 30.0, call)
                .unwrap(),
            expected
        );
    }
    let c = Dual::<1>::from_value;
    let active = DefaultableEquityJumpDiffusion::constant(
        c(100.0),
        c(0.02),
        c(0.2),
        Dual::variable(0.0, 0),
        c(1.0),
    )
    .unwrap();
    assert!(active.analytic_survival_p0(1.0).is_err());
}

#[test]
fn dejd_rejects_unrepresentable_meshes_and_invalid_survival() {
    let rc = FlatForwardCurve::new(Date(0), 0.0);
    let ds = DividendYieldSpec::Flat(0.0);
    let model = DefaultableEquityJumpDiffusion::constant(100.0, 0.03, 0.2, 0.5, 0.4).unwrap();
    for cfg in [
        DejdGridConfig {
            space_steps: usize::MAX,
            ..Default::default()
        },
        DejdGridConfig {
            time_steps_per_year: usize::MAX,
            ..Default::default()
        },
        DejdGridConfig {
            log_spot_bounds: Some((-f64::MAX, f64::MAX)),
            ..Default::default()
        },
    ] {
        assert!(model.fokker_planck_density(&rc, &ds, 1.0, &cfg).is_err());
    }
    for q in [0.0, 1.001, f64::NAN] {
        assert!(DejdMarketPoint::from_atm_black_vol(1.0, q, 100.0, &rc, &ds, 0.25).is_err());
    }
}

fn native_lgm_eq_engine() -> AnalyticCrossAssetLgmEqEngine {
    let ir = IrLgm1fParametrization::from_hull_white_constant(0.03, 0.0).unwrap();
    let eq = EqBsComponent::constant(0, 1.0, 0.0, 0.2).unwrap();
    let model = CrossAssetModel::try_new(
        vec![ir],
        vec![],
        vec![],
        vec![],
        vec![eq],
        vec![],
        CrossAssetModel::identity_correlation(2),
    )
    .unwrap();
    AnalyticCrossAssetLgmEqEngine::try_native(model, 0).unwrap()
}

#[test]
fn short_quadrature_panels_do_not_sample_the_next_volatility() {
    let knot = 1.0_f64;
    let ir0 = IrLgm1fParametrization::from_hull_white_constant(0.03, 0.0).unwrap();
    let ir1 = IrLgm1fParametrization::from_hull_white_constant(0.03, 0.0).unwrap();
    let fx = FxBsComponent::piecewise(1.0, vec![knot], vec![0.2, 0.4]).unwrap();
    let eq = EqBsComponent::constant(1, 1.0, 0.0, 0.0).unwrap();
    let model = CrossAssetModel::try_new(
        vec![ir0, ir1],
        vec![fx],
        vec![],
        vec![],
        vec![eq],
        vec![],
        CrossAssetModel::identity_correlation(4),
    )
    .unwrap();
    let engine = AnalyticCrossAssetLgmEqEngine::try_new(model, 0, 0).unwrap();
    let iv = engine
        .implied_volatility(knot.next_down(), knot, CrossAssetLgmEqPayoffMode::Composite)
        .unwrap();
    assert!((iv - 0.2_f64).abs() < 1e-14, "iv={iv}");
}

#[test]
fn short_positive_equity_expiry_retains_time_value() {
    let engine = native_lgm_eq_engine();
    let curve = FlatForwardCurve::new(Date(0), 0.0);
    let mode = CrossAssetLgmEqPayoffMode::Native;
    for dt in [0.0_f64, 1e-16, 1e-12] {
        let expected = 0.2 * dt.sqrt() / std::f64::consts::TAU.sqrt();
        let price = engine
            .price_from_forward(0.0, dt, 1.0, 1.0, 1.0, true)
            .unwrap();
        let value = engine.valuation(&[&curve], dt, 1.0, true, mode).unwrap();
        assert!((price - expected).abs() <= 1e-20);
        assert_eq!(price, value.price);
        assert!((value.total_variance - 0.04 * dt).abs() <= 1e-28);
    }
}

#[test]
fn conditional_equity_rejects_nonrepresentable_states() {
    let engine = native_lgm_eq_engine();
    let curve = FlatForwardCurve::new(Date(0), 0.0);
    let mut state = engine.model().initial_state();
    for log_spot in [-1000.0, 1000.0] {
        state[engine.model().eq_state_idx(0)] = log_spot;
        assert!(
            engine
                .valuation_conditional(
                    &[&curve],
                    0.0,
                    1.0,
                    &state,
                    1.0,
                    true,
                    CrossAssetLgmEqPayoffMode::Native
                )
                .is_err()
        );
    }
}

fn dejd_strip_risk<T: Real>(
    q: T,
    c: T,
    unit: f64,
    two: bool,
    numerical: bool,
) -> Result<[T; 2], DejdError> {
    let v = T::from_f64;
    let rc = FlatForwardCurve::new(Date(0), v(0.032));
    let ds = DividendYieldSpec::Flat(v(0.01));
    let mut quotes = vec![DejdMarketPoint::from_call_price(1., q, c * unit, None)];
    if two {
        quotes.push(DejdMarketPoint::from_call_price(
            1.5,
            v(0.95),
            v(13.5 * unit),
            None,
        ));
    }
    let cfg = DejdGridConfig {
        space_steps: 41,
        time_steps_per_year: 8,
        force_fokker_planck: numerical,
        tolerance: 1e-11,
        log_spot_bounds: Some((-2., 2.)),
        ..Default::default()
    };
    let result = DefaultableEquityJumpDiffusion::calibrate(
        v(100. * unit),
        &rc,
        &ds,
        v(if numerical { 1.2 } else { 0. }),
        v(1.),
        &quotes,
        DejdBootstrapMode::Simultaneous,
        &cfg,
    )?;
    let i = usize::from(two);
    assert_eq!(result.model.spot0().val(), 100. * unit);
    Ok([
        result.model.h0_pillars()[i],
        result.model.sigma_pillars()[i],
    ])
}

#[test]
fn dejd_calibration_preserves_call_units_in_both_solvers() {
    for numerical in [false, true] {
        let fit = |unit| dejd_strip_risk(0.975, 10.4, unit, true, numerical).unwrap();
        let base = fit(1.);
        for unit in [1e-18, 1e-150, 1e100] {
            for (p, reference) in fit(unit).into_iter().zip(base) {
                assert!(
                    (p - reference).abs() < 1e-12,
                    "scale={unit}, {p} vs {reference}"
                );
            }
        }
    }
}

#[test]
fn dejd_fokker_planck_ift_retains_quote_curvature_through_the_next_strip() {
    let (q, c) = (0.975, 10.4);
    let (hq, hc) = (1e-4, 1e-2);
    for two in [false, true] {
        let jet = dejd_strip_risk(
            Dual2::<2>::variable(q, 0),
            Dual2::variable(c, 1),
            1.,
            two,
            true,
        )
        .unwrap();
        let f =
            |dq: f64, dc: f64| dejd_strip_risk(q + hq * dq, c + hc * dc, 1., two, true).unwrap();
        let (base, up, down, high, low) = (f(0., 0.), f(1., 0.), f(-1., 0.), f(0., 1.), f(0., -1.));
        let (hh, hl, lh, ll) = (f(1., 1.), f(1., -1.), f(-1., 1.), f(-1., -1.));
        let guard = TapeScope::guard_with_hessian();
        let vars = TapeScope::with_active(|t| [t.input(q), t.input(c)]);
        let reversed = dejd_strip_risk(vars[0], vars[1], 1., two, true).unwrap();
        let mut tape = guard.stop().unwrap();
        for (i, y) in jet.into_iter().enumerate() {
            let (value, gradient, hessian) = tape.value_grad_and_hessian(&reversed[i], &vars);
            assert!((value - y.val).abs() < 1e-12);
            for j in 0..2 {
                assert!((gradient[j] - y.d1[j]).abs() < 1e-10);
                for k in 0..2 {
                    assert!((hessian[j][k] - y.d2[j][k]).abs() < 1e-8);
                }
            }
            let qq = (up[i] - 2. * base[i] + down[i]) / (hq * hq);
            let cc = (high[i] - 2. * base[i] + low[i]) / (hc * hc);
            let qc = (hh[i] - hl[i] - lh[i] + ll[i]) / (4. * hq * hc);
            for (expected, actual) in [
                (qq, y.d2[0][0]),
                (qc, y.d2[0][1]),
                (qc, y.d2[1][0]),
                (cc, y.d2[1][1]),
            ] {
                assert!(
                    (expected - actual).abs() < 2e-5 * expected.abs().max(1e-3),
                    "two={two}, index={i}, {actual} vs {expected}"
                );
            }
        }
        tape.clear();
    }
}

#[test]
fn dejd_rejects_survival_arbitrage_at_small_probability_scales() {
    let curve = FlatForwardCurve::new(Date(0), 0.);
    let div = DividendYieldSpec::Flat(0.);
    let points = [
        DejdMarketPoint::from_call_price(1., 1e-16, 6., None),
        DejdMarketPoint::from_call_price(2., 1e-15, 9., None),
    ];
    let got = DefaultableEquityJumpDiffusion::calibrate(
        100.,
        &curve,
        &div,
        0.,
        1.,
        &points,
        DejdBootstrapMode::Simultaneous,
        &DejdGridConfig::default(),
    );
    assert!(
        matches!(got, Err(DejdError::CalendarArbitrage { step: 1, .. })),
        "{got:?}"
    );
    assert!(
        DejdMarketPoint::from_atm_black_vol(1., 1_f64.next_up(), 100., &curve, &div, 0.2).is_err()
    );
}

#[test]
fn dejd_and_cirpp_retain_one_ulp_hazard_in_forward_interval() {
    let curve = FlatForwardCurve::new(Date(0), 0.);
    let div = DividendYieldSpec::Flat(0.);
    let q0 = 0.6_f64;
    let q1 = q0.next_down();
    let points = [
        DejdMarketPoint::from_call_price(1., q0, 45., None),
        DejdMarketPoint::from_call_price(2., q1, 50., None),
    ];
    let got = DefaultableEquityJumpDiffusion::calibrate(
        100.,
        &curve,
        &div,
        0.,
        1.,
        &points,
        DejdBootstrapMode::Simultaneous,
        &DejdGridConfig::default(),
    )
    .unwrap();
    let cir = CrCirppComponent::try_new(0.5, 0.03, 0.1, 0.02, vec![1., 2.], vec![q0, q1]).unwrap();
    let expected = (q0 - q1) / q0;
    for h in [
        got.model.h0_pillars()[1],
        cir.market_hazard_rate(1.5).unwrap(),
    ] {
        assert!((h / expected - 1.).abs() < 1e-14, "{h} vs {expected}");
    }
}

#[test]
fn dejd_total_loss_limit_matches_default_time_integration_and_mass() {
    // At constant p=0, conditional spot forwards are exp(η h T) on
    // survival and (1−η) exp(η h t) on default at t. Integrate their
    // Black(σ sqrt(T)) premiums against h exp(−h t) dt and the atom.
    let curve = FlatForwardCurve::new(Date(0), 0.);
    let div = DividendYieldSpec::Flat(0.);
    let cfg = DejdGridConfig {
        space_steps: 241,
        time_steps_per_year: 96,
        ..Default::default()
    };
    for (eta, reference) in [
        (0.5, 0.120_074_090_404_466_08),
        (0.95, 0.187_753_699_107_821_7),
        (0.99999, 0.196_297_142_348_444_7),
        (1., 0.196_298_871_012_415_6),
    ] {
        let model = DefaultableEquityJumpDiffusion::constant(1., 0.2, 0.2, 0., eta).unwrap();
        let d = model.fokker_planck_density(&curve, &div, 1., &cfg).unwrap();
        let mean = d.log_spots.iter().enumerate().fold(0., |sum, (i, &x)| {
            sum + x.exp() * (d.surviving_masses[i] + (1. - eta) * d.post_default_masses[i])
        });
        assert!((mean - 1.).abs() < 1e-5, "eta={eta} mean={mean}");
        if eta < 1. {
            let post: f64 = d.post_default_masses.iter().sum();
            assert!((post - d.default_absorbed_mass).abs() < 2e-13);
        }
        for call in [true, false] {
            let fp = d.european_option_price(1., 1., 1., eta, call).unwrap();
            let pde = model
                .european_option_price_pde(&curve, &div, 1., 1., call, &cfg)
                .unwrap();
            assert!((fp - reference).abs() < 2e-5, "eta={eta} fp={fp}");
            assert!((pde - reference).abs() < 2e-5, "eta={eta} pde={pde}");
        }
    }
    let c = Dual2::<1>::from_value;
    let dc = FlatForwardCurve::new(Date(0), c(0.));
    let dy = DividendYieldSpec::Flat(c(0.));
    let put = |eta| {
        DefaultableEquityJumpDiffusion::constant(c(1.), c(0.2), c(0.2), c(0.), eta)
            .unwrap()
            .european_option_price_fp(&dc, &dy, c(1.), 1., false, &cfg)
            .unwrap()
    };
    let active = put(Dual2::variable(1., 0));
    assert_eq!(active.val, put(c(1.)).val);
    // Left derivatives at total loss. At η=1 the default call has a
    // vanishing jet, so only the surviving Black call contributes.
    assert!(
        (active.d1[0] - 0.172_866_787_810_723_46).abs() < 3e-5,
        "{active:?}"
    );
    assert!(
        (active.d2[0][0] - 0.078_143_792_968_654_8).abs() < 3e-5,
        "{active:?}"
    );
}

#[test]
fn dejd_analytic_handles_tiny_hazard_width_and_extreme_notional() {
    let curve = FlatForwardCurve::new(Date(0), 0.);
    let div = DividendYieldSpec::Flat(0.);
    let p = |r, q, h, v, call| {
        DefaultableEquityJumpDiffusion::constant(1., h, v, 0., 1.)
            .unwrap()
            .analytic_option_price_p0_eta1(
                &FlatForwardCurve::new(Date(0), r),
                &DividendYieldSpec::Flat(q),
                1.,
                1.,
                call,
            )
            .unwrap()
    };
    for call in [true, false] {
        assert!((p(0., 0., 1e-18, 0., call) / 1e-18 - 1.).abs() < 1e-14);
        assert!(
            (p(0., 0., 0., 1e-200, call) / 1e-200 - 1. / std::f64::consts::TAU.sqrt()).abs()
                < 1e-14
        );
    }
    assert_eq!(p(1e-18, 0., 0., 0., true), 1e-18);
    assert_eq!(p(0., 1e-18, 0., 0., false), 1e-18);
    let c = Dual2::<1>::from_value;
    let m = DefaultableEquityJumpDiffusion::constant(
        c(1.),
        c(0.),
        Dual2::variable(0., 0),
        c(0.),
        c(1.),
    )
    .unwrap();
    let price = m
        .analytic_option_price_p0_eta1(
            &FlatForwardCurve::new(Date(0), c(0.)),
            &DividendYieldSpec::Flat(c(0.)),
            c(1.),
            1.,
            true,
        )
        .unwrap();
    assert!((price.d1[0] - 1. / std::f64::consts::TAU.sqrt()).abs() < 1e-14);
    for (spot, rate) in [(1e200, 700.), (1e-200, -700.)] {
        let rc = FlatForwardCurve::new(Date(0), rate);
        let point = DejdMarketPoint::from_atm_black_vol(1., 1., spot, &rc, &div, 0.2).unwrap();
        assert!((point.call_price / spot - 0.079_655_674_554_057_96).abs() < 1e-14);
        let m = DefaultableEquityJumpDiffusion::constant(spot, 0., 0.2, 0., 1.).unwrap();
        let call = m
            .analytic_option_price_p0_eta1(&rc, &div, spot, 1., true)
            .unwrap();
        assert!((call / spot - if rate > 0. { 1. } else { 0. }).abs() < 1e-14);
    }
    let model = DefaultableEquityJumpDiffusion::constant(1e-200, 0.1, 0.2, 0.001, 1.).unwrap();
    let h = model.hazard_rate(1., 1e200).unwrap();
    assert!((h - 0.039_810_717_055_349_72).abs() < 1e-15);
    let almost =
        DefaultableEquityJumpDiffusion::constant(1., 0.1, 0., 0., 1f64.next_down()).unwrap();
    assert!(
        almost
            .analytic_option_price_p0_eta1(&curve, &div, 1., 1., false)
            .is_err()
    );
}

#[test]
fn dejd_strips_and_cell_averages_distinguish_neighboring_nodes() {
    let model = DefaultableEquityJumpDiffusion::try_new(
        1.,
        vec![1., 2.],
        vec![0.1, 0.2],
        vec![0.2, 0.3],
        0.,
        1.,
    )
    .unwrap();
    assert_eq!(model.h0_at(1.), 0.1);
    assert_eq!(model.h0_at(1f64.next_up()), 0.2);
    assert_eq!(model.sigma_at(1f64.next_up()), 0.3);
    let curve = FlatForwardCurve::new(Date(0), 0.);
    let div = DividendYieldSpec::Flat(0.);
    let model = DefaultableEquityJumpDiffusion::constant(1., 0., 0., 0., 1.).unwrap();
    // With no motion the discretized payoff at the kink is the exact
    // cell average (exp(dx/2)−1−dx/2)/dx for the call, and its put dual.
    for dx in [1e-10, 1e-15] {
        let cfg = DejdGridConfig {
            space_steps: 21,
            log_spot_bounds: Some((-10. * dx, 10. * dx)),
            ..Default::default()
        };
        for call in [true, false] {
            let fp = model
                .european_option_price_fp(&curve, &div, 1., 1., call, &cfg)
                .unwrap();
            let pde = model
                .european_option_price_pde(&curve, &div, 1., 1., call, &cfg)
                .unwrap();
            let target = 1. / 8. + if call { dx / 48. } else { -dx / 48. };
            assert!((fp / dx - target).abs() < 1e-15 && (pde / dx - target).abs() < 1e-15);
        }
    }
}

#[test]
fn dejd_implicit_steps_preserve_exponential_moment_and_nonnegative_mass() {
    // All 32 steps use two implicit Rannacher half-steps. With zero
    // killing the expected spot is an eigenfunction of the generator.
    let cfg = DejdGridConfig {
        space_steps: 61,
        time_steps_per_year: 32,
        rannacher_steps: 64,
        log_spot_bounds: Some((-2., 2.)),
        ..Default::default()
    };
    let c = Dual2::<1>::from_value;
    let div = DividendYieldSpec::Flat(c(0.));
    for r in [-0.1, -1e-18, 0., 1e-18, 0.1] {
        let curve = FlatForwardCurve::new(Date(0), Dual2::variable(r, 0));
        for v in [0., 1e-9, 0.05, 0.2] {
            let model =
                DefaultableEquityJumpDiffusion::constant(c(1.), c(0.), c(v), c(0.), c(1.)).unwrap();
            let d = model.fokker_planck_density(&curve, &div, 1., &cfg).unwrap();
            let mut first = c(0.);
            for (&x, &mass) in d.log_spots.iter().zip(&d.surviving_masses) {
                assert!(mass.val >= 0.);
                first += mass * x.exp();
            }
            let z = 1. - r / 64.;
            let expected = z.powi(-64);
            assert!((first.val - expected).abs() < 2e-13);
            assert!((first.d1[0] - expected / z).abs() < 2e-12);
            assert!(
                (first.d2[0][0] - expected * 65. / (64. * z * z)).abs() < 5e-11,
                "r={r} v={v} {first:?}"
            );
        }
    }
    // A fine mesh resolves diffusion at exactly the same low variance.
    let model = DefaultableEquityJumpDiffusion::constant(1., 0., 1e-9, 0., 1.).unwrap();
    let fine = DejdGridConfig {
        log_spot_bounds: Some((-1e-8, 1e-8)),
        ..cfg
    };
    let d = model
        .fokker_planck_density(
            &FlatForwardCurve::new(Date(0), 0.),
            &DividendYieldSpec::Flat(0.),
            1.,
            &fine,
        )
        .unwrap();
    let var = d
        .log_spots
        .iter()
        .zip(&d.surviving_masses)
        .map(|(&x, &q)| q * x * x)
        .sum::<f64>();
    assert!((var / 1e-18 - 1.).abs() < 1e-12);
}

#[test]
fn shared_fx_equity_variance_keeps_exact_knot_sensitivities_and_scaled_widths() {
    type D = Dual2<2>;
    let c = D::from_value;
    let ir = IrLgm1fParametrization::from_lgm_constant(c(0.), c(0.)).unwrap();
    // Two half-intervals at σ and 2σ have total variance 2.5 σ² T.
    for (s, t, total) in [(1e160, 1e-40, 1e280), (1e-170, 1e40, 1e-300)] {
        let knot = t * 0.5;
        let vols = vec![D::variable(1., 0) * s, D::variable(2., 1) * s];
        let fx = FxBsComponent::piecewise(c(1.), vec![knot], vols.clone()).unwrap();
        let eq = EqBsComponent::piecewise(
            0,
            c(1.),
            DividendYieldSpec::Flat(c(0.)),
            vec![knot],
            vols.clone(),
        )
        .unwrap();
        let scale = FxHestonComponent::try_with_vol_scale(
            c(1.),
            c(0.04),
            c(1.),
            c(0.04),
            c(0.2),
            vec![knot],
            vols,
        )
        .unwrap();
        let model = CrossAssetModel::try_new(
            vec![ir.clone(), ir.clone()],
            vec![fx],
            vec![],
            vec![],
            vec![eq],
            vec![],
            CrossAssetModel::identity_correlation(4),
        )
        .unwrap();
        let engine = AnalyticCrossAssetLgmEqEngine::try_native(model.clone(), 0).unwrap();
        let check = |v: D, first: bool, second: bool| {
            let x = v / total;
            let (a, b) = (f64::from(first), f64::from(second));
            assert!(
                (x.val - 0.5 * a - 2. * b).abs() < 2e-13
                    && (x.d1[0] - a).abs() < 2e-13
                    && (x.d1[1] - 2. * b).abs() < 2e-13
                    && (x.d2[0][0] - a).abs() < 2e-13
                    && (x.d2[1][1] - b).abs() < 2e-13
                    && x.d2[0][1].abs() < 2e-13,
                "{s} {t} {x:?}"
            );
        };
        for time in [knot, t] {
            check(model.eq[0].variance(time), true, time == t);
            check(scale.integrated_scale_sq(time), true, time == t);
        }
        for (start, end) in [(0., knot), (knot, t), (0., t)] {
            let fx = CamImpliedFxVol::try_new(&model, 0, start).unwrap();
            let eq = CamImpliedEqVol::try_new(&model, 0, start).unwrap();
            for var in [
                fx.forward_variance(end).unwrap(),
                eq.forward_variance(end).unwrap(),
                engine.composite_variance(start, end).unwrap(),
            ] {
                check(var, start == 0., end == t);
            }
            for vol in [
                fx.implied_vol(end).unwrap(),
                eq.implied_vol(end).unwrap(),
                engine
                    .implied_volatility(start, end, CrossAssetLgmEqPayoffMode::Native)
                    .unwrap(),
            ] {
                let w = vol * (end - start).sqrt();
                check(w * w, start == 0., end == t);
            }
        }
        let curves = [
            &FlatForwardCurve::new(Date(0), c(0.)),
            &FlatForwardCurve::new(Date(0), c(0.)),
        ];
        let value = engine
            .valuation(&curves, t, c(1.), true, CrossAssetLgmEqPayoffMode::Native)
            .unwrap();
        check(value.total_variance, true, true);
    }
}

#[test]
fn rate_shocks_at_zero_keep_both_cross_terms_in_conditional_asset_variance() {
    type D = Dual2<1>;
    let c = D::from_value;
    let foreign = IrLgm1fParametrization::from_lgm_constant(c(0.), c(0.)).unwrap();
    for level in [0., 0.01] {
        let alpha = D::variable(level, 0);
        let domestic = IrLgm1fParametrization::from_lgm_constant(c(0.), alpha).unwrap();
        let fx = FxBsComponent::constant(c(1.), c(0.2)).unwrap();
        let eq = EqBsComponent::constant(0, c(1.), c(0.), c(0.2)).unwrap();
        let mut corr = CrossAssetModel::identity_correlation(4);
        for i in [2, 3] {
            corr[0][i] = c(0.5);
            corr[i][0] = c(0.5);
        }
        let model = CrossAssetModel::try_new(
            vec![domestic, foreign.clone()],
            vec![fx],
            vec![],
            vec![],
            vec![eq],
            vec![],
            corr,
        )
        .unwrap();
        let f = CamImpliedFxVol::try_new(&model, 0, 1.).unwrap();
        let e = CamImpliedEqVol::try_new(&model, 0, 1.).unwrap();
        let engine = AnalyticCcLgmFxOptionEngine::from_cam(&model, 0).unwrap();
        // Integrate σ² + 2ρσα(2−u) + α²(2−u)² from u=1 to 2.
        let exact = alpha * alpha / 3. + alpha * 0.1 + 0.04;
        for v in [
            f.forward_variance(2.).unwrap(),
            e.forward_variance(2.).unwrap(),
            engine.forward_implied_variance(1., 2.).unwrap(),
            f.implied_vol(2.).unwrap().powf(2.),
            e.implied_vol(2.).unwrap().powf(2.),
        ] {
            let err = v - exact;
            assert!(
                err.val.abs() < 1e-14 && err.d1[0].abs() < 1e-14 && err.d2[0][0].abs() < 1e-13,
                "{level} {err:?}"
            );
        }
    }
}

#[test]
fn at_the_horizon_active_rates_preserve_the_instantaneous_asset_limit() {
    type D = Dual2<1>;
    let c = D::from_value;
    let ir = IrLgm1fParametrization::from_lgm_constant(c(0.), c(0.01)).unwrap();
    for level in [0., 1e160] {
        let v = D::variable(level, 0);
        let fx = FxBsComponent::constant(c(1.), v).unwrap();
        let eq = EqBsComponent::constant(0, c(1.), c(0.), v).unwrap();
        let model = CrossAssetModel::try_new(
            vec![ir.clone(), ir.clone()],
            vec![fx],
            vec![],
            vec![],
            vec![eq],
            vec![],
            CrossAssetModel::identity_correlation(4),
        )
        .unwrap();
        let fx = CamImpliedFxVol::try_new(&model, 0, 1.).unwrap();
        let eq = CamImpliedEqVol::try_new(&model, 0, 1.).unwrap();
        for vol in [fx.implied_vol(1.).unwrap(), eq.implied_vol(1.).unwrap()] {
            assert_eq!(vol.val, level);
            assert_eq!(vol.d1, [1.]);
        }
        for var in [
            fx.forward_variance(1.).unwrap(),
            eq.forward_variance(1.).unwrap(),
        ] {
            assert_eq!(var.val, 0.);
            assert_eq!(var.d1, [0.]);
        }
    }
}
