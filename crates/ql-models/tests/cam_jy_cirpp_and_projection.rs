use nalgebra::{DMatrix, SymmetricEigen};
use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_curves::{FlatForwardCurve, YieldTermStructure, ZeroCurve};
use ql_math::PhiloxRng;
use ql_math::quadrature::gauss_legendre;
use ql_models::*;
use ql_time::Date;
use ql_vol::bachelier_price;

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

fn sample_nom_curve<T: Real>() -> ZeroCurve<T> {
    ZeroCurve::new(
        Date(0),
        vec![0.5, 1.0, 2.0, 3.0, 5.0, 10.0],
        [0.032, 0.034, 0.036, 0.038, 0.041, 0.043]
            .into_iter()
            .map(T::from_f64)
            .collect(),
    )
}

fn sample_real_curve<T: Real>() -> ZeroCurve<T> {
    ZeroCurve::new(
        Date(0),
        vec![0.5, 1.0, 2.0, 3.0, 5.0, 10.0],
        [0.011, 0.012, 0.013, 0.014, 0.015, 0.016]
            .into_iter()
            .map(T::from_f64)
            .collect(),
    )
}

fn sample_jy_model<T: Real>(sigma_scale: T, rho_ri: T) -> InfJyComponent<T> {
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
    InfJyComponent::try_new(
        nom_ir,
        real_ir,
        T::from_f64(110.0),
        vec![1.5, 4.0],
        vec![sigma_scale * 0.9, sigma_scale * 1.15, sigma_scale * 1.0],
        T::from_f64(0.45),
        T::from_f64(0.30),
        rho_ri,
    )
    .unwrap()
}

fn sample_survival_pillars<T: Real>() -> (Vec<f64>, Vec<T>) {
    let times = vec![0.5, 1.0, 2.0, 3.0, 5.0, 7.0];
    let hazards = [0.016, 0.020, 0.024, 0.027, 0.031, 0.034];
    let mut probs = Vec::with_capacity(times.len());
    let mut prev_t = 0.0;
    let mut cum_h = 0.0;
    for (&t, &h) in times.iter().zip(&hazards) {
        cum_h += h * (t - prev_t);
        probs.push(T::from_f64((-cum_h).exp()));
        prev_t = t;
    }
    (times, probs)
}

fn mat3_mul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    std::array::from_fn(|r| {
        std::array::from_fn(|c| a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c])
    })
}

fn mat3_t(a: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    std::array::from_fn(|r| std::array::from_fn(|c| a[c][r]))
}

fn mat3_add(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    std::array::from_fn(|r| std::array::from_fn(|c| a[r][c] + b[r][c]))
}

#[test]
fn inf_jy_martingale_semigroup_and_mc_parity() {
    let nom = sample_nom_curve::<f64>();
    let real = sample_real_curve::<f64>();
    let jy = sample_jy_model::<f64>(0.022, -0.25);

    // 1. Exact semigroup check across piecewise knots: [0, 1.25] + [1.25, 3.1] + [3.1, 5.0] == [0, 5.0]
    let grid = [0.0, 1.25, 3.1, 5.0];
    let steps: Vec<_> = grid
        .windows(2)
        .map(|w| jy.step_kernel(&nom, &real, w[0], w[1]).unwrap())
        .collect();
    let mut mu = [0.0; 3];
    let mut cov = [[0.0; 3]; 3];
    for st in &steps {
        mu = st.mean_given(mu);
        cov = mat3_add(
            mat3_mul(mat3_mul(st.a_matrix, cov), mat3_t(st.a_matrix)),
            st.covariance,
        );
    }
    let (mu_direct, cov_direct) = jy
        .step_mean_and_covariance(&nom, &real, 0.0, 5.0, [0.0; 3])
        .unwrap();
    for i in 0..3 {
        assert!(
            (mu[i] - mu_direct[i]).abs() < 1e-12,
            "semigroup mean[{i}]: {} vs {}",
            mu[i],
            mu_direct[i]
        );
        for j in 0..3 {
            assert!(
                (cov[i][j] - cov_direct[i][j]).abs() < 1e-12,
                "semigroup cov[{i}][{j}]: {} vs {}",
                cov[i][j],
                cov_direct[i][j]
            );
        }
    }

    // 2. Analytic JY fundamental no-arbitrage martingale identity: E^{Q^{N0}}[I(T)/N0(T)] == I0 * Pr(0, T)
    for &t in &[0.5, 1.5, 3.0, 5.0] {
        let (m, c) = jy
            .step_mean_and_covariance(&nom, &real, 0.0, t, [0.0; 3])
            .unwrap();
        let hn_t = jy.nominal_ir().h(t);
        let zn_t = jy.nominal_ir().zeta(t);
        // ln(I(T) / (I0 * N0(T))) = y_I(T) - H_n(T) z_n(T) + ln P_n(0, T) - 0.5 H_n(T)^2 zeta_n(T)
        let w_mean = m[2] - hn_t * m[0];
        let w_var = c[2][2] - 2.0 * hn_t * c[0][2] + hn_t * hn_t * c[0][0];
        let lhs = jy.base_cpi()
            * nom.discount_factor(t)
            * (w_mean + 0.5 * w_var - 0.5 * hn_t * hn_t * zn_t).exp();
        let rhs = jy.base_cpi() * real.discount_factor(t);
        assert!(
            (lhs - rhs).abs() < 1e-11,
            "JY analytic martingale failed at T={t}: lhs={lhs}, rhs={rhs}, diff={}",
            (lhs - rhs).abs()
        );
    }

    // 3. Antithetic Monte Carlo verification of E^{Q^{N0}}[I(T)/N0(T)] == I0 * Pr(0, T)
    let t_end = 5.0;
    let mut rng = NormalStream::new(2026_0501);
    let n_pairs = 40_000usize;
    let mut sum = 0.0;
    let mut sum2 = 0.0;
    let mut mean_y_acc = 0.0;
    let mut var_y_acc = 0.0;
    for _ in 0..n_pairs {
        let mut s_pos = [0.0; 3];
        let mut s_neg = [0.0; 3];
        for st in &steps {
            let z = [rng.next_normal(), rng.next_normal(), rng.next_normal()];
            let zn = [-z[0], -z[1], -z[2]];
            s_pos = st.advance(s_pos, z);
            s_neg = st.advance(s_neg, zn);
        }
        let n0_pos = jy.nominal_ir().numeraire(&nom, t_end, s_pos[0]);
        let n0_neg = jy.nominal_ir().numeraire(&nom, t_end, s_neg[0]);
        let v_pair = 0.5 * (jy.cpi_spot(s_pos[2]) / n0_pos + jy.cpi_spot(s_neg[2]) / n0_neg);
        sum += v_pair;
        sum2 += v_pair * v_pair;
        let y_pair = 0.5 * (s_pos[2] + s_neg[2]);
        mean_y_acc += y_pair;
        var_y_acc += 0.5 * ((s_pos[2] - mu_direct[2]).powi(2) + (s_neg[2] - mu_direct[2]).powi(2));
    }
    let mc_mean = sum / (n_pairs as f64);
    let mc_var = (sum2 / (n_pairs as f64) - mc_mean * mc_mean).max(0.0);
    let mc_se = (mc_var / (n_pairs as f64)).sqrt();
    let target = jy.base_cpi() * real.discount_factor(t_end);
    assert!(mc_se < 5e-2, "MC SE unexpectedly large: {mc_se}");
    assert!(
        (mc_mean - target).abs() < 3.5 * mc_se.max(1e-4),
        "JY MC martingale mismatch: mc={mc_mean} vs target={target} (se={mc_se})"
    );
    let mc_y_var = var_y_acc / (n_pairs as f64);
    assert!(
        (mc_y_var - cov_direct[2][2]).abs() / cov_direct[2][2] < 0.02,
        "MC y_I variance mismatch: {mc_y_var} vs {}",
        cov_direct[2][2]
    );
    let _ = mean_y_acc / (n_pairs as f64);
}

#[test]
fn inf_jy_zciis_yoy_convexity_options_and_calibration() {
    let nom = sample_nom_curve::<f64>();
    let real = sample_real_curve::<f64>();
    let jy = sample_jy_model::<f64>(0.022, -0.25);

    // 1. Spot, forward CPI, ZCIIS fair rate & NPV at non-zero future state
    let state_t = [0.012, -0.008, 0.031];
    let t0 = 1.25;
    let t_mat = 5.0;
    let spot = jy.cpi_spot(state_t[2]);
    assert!((spot - 110.0 * 0.031_f64.exp()).abs() < 1e-13);
    let fwd_cpi = jy.forward_cpi(&nom, &real, t0, t_mat, state_t).unwrap();
    let pn = jy.nominal_ir().discount_bond(&nom, t0, t_mat, state_t[0]);
    let pr = jy.real_ir().discount_bond(&real, t0, t_mat, state_t[1]);
    assert!((fwd_cpi - spot * pr / pn).abs() < 1e-12);
    let fair_z = jy.zciis_fair_rate(&nom, &real, t0, t_mat, state_t).unwrap();
    let npv_at_fair = jy
        .zciis_npv(&nom, &real, t0, t_mat, fair_z, 1_000.0, true, state_t)
        .unwrap();
    assert!(
        npv_at_fair.abs() < 1e-11,
        "ZCIIS NPV at fair rate: {npv_at_fair}"
    );
    let npv_rec = jy
        .zciis_npv(&nom, &real, t0, t_mat, 0.02, 100.0, true, state_t)
        .unwrap();
    let npv_pay = jy
        .zciis_npv(&nom, &real, t0, t_mat, 0.02, 100.0, false, state_t)
        .unwrap();
    assert!((npv_rec + npv_pay).abs() < 1e-13);

    // 2. YoY convexity: exact 2-step Gaussian moment check AND Monte Carlo parity
    let (s_yoy, t_yoy) = (2.0, 3.0);
    let fwd_yoy = jy
        .yoy_forward_ratio(&nom, &real, 0.0, s_yoy, t_yoy, [0.0, 0.0])
        .unwrap();
    let conv_exp = jy.yoy_convexity_exponent(0.0, s_yoy, t_yoy).unwrap();
    assert!(conv_exp.abs() > 1e-6, "convexity should be non-trivial");

    // Exact 2-step Gaussian expectation of (I(T)/I(S)) / N0(T) == Pn(0, T) * fwd_yoy
    let st1 = jy.step_kernel(&nom, &real, 0.0, s_yoy).unwrap();
    let st2 = jy.step_kernel(&nom, &real, s_yoy, t_yoy).unwrap();
    // Write ln((I(T)/I(S)) / N0(T)) = (y_I(T) - y_I(S)) - H_n(T) z_n(T) + ln P_n(0, T) - 0.5 H_n(T)^2 zeta_n(T)
    // In terms of X_S ~ N(m1, C1) and eps2 ~ N(m2, C2) independent:
    // y_I(T) - y_I(S) = (A2[2][0] z_n(S) + A2[2][1] z_r(S)) + eps2[2]
    // z_n(T) = z_n(S) + eps2[0]
    let hn_t = jy.nominal_ir().h(t_yoy);
    let u_s = [st2.a_matrix[2][0] - hn_t, st2.a_matrix[2][1], 0.0];
    let u_2 = [-hn_t, 0.0, 1.0];
    let lin_mean = u_s[0] * st1.drift[0]
        + u_s[1] * st1.drift[1]
        + u_2[0] * st2.drift[0]
        + u_2[2] * st2.drift[2];
    let mut lin_var = 0.0;
    for i in 0..3 {
        for j in 0..3 {
            lin_var +=
                u_s[i] * st1.covariance[i][j] * u_s[j] + u_2[i] * st2.covariance[i][j] * u_2[j];
        }
    }
    let exact_ratio =
        (lin_mean + 0.5 * lin_var - 0.5 * hn_t * hn_t * jy.nominal_ir().zeta(t_yoy)).exp();
    assert!(
        (exact_ratio - fwd_yoy).abs() < 1e-12,
        "YoY exact Gaussian moment mismatch: {exact_ratio} vs {fwd_yoy}"
    );
    let yoy_swap_at_fair = jy
        .yoy_swaplet_npv(
            &nom,
            &real,
            0.0,
            s_yoy,
            t_yoy,
            1.0,
            fwd_yoy - 1.0,
            100.0,
            true,
            [0.0, 0.0],
        )
        .unwrap();
    assert!(yoy_swap_at_fair.abs() < 1e-13);

    // MC check of YoY forward ratio
    let mut rng = NormalStream::new(2026_0502);
    let n_pairs = 30_000usize;
    let (mut acc, mut acc2) = (0.0, 0.0);
    for _ in 0..n_pairs {
        let z1 = [rng.next_normal(), rng.next_normal(), rng.next_normal()];
        let z2 = [rng.next_normal(), rng.next_normal(), rng.next_normal()];
        let s1p = st1.advance([0.0; 3], z1);
        let s2p = st2.advance(s1p, z2);
        let s1n = st1.advance([0.0; 3], [-z1[0], -z1[1], -z1[2]]);
        let s2n = st2.advance(s1n, [-z2[0], -z2[1], -z2[2]]);
        let vp = (s2p[2] - s1p[2]).exp() / jy.nominal_ir().numeraire(&nom, t_yoy, s2p[0]);
        let vn = (s2n[2] - s1n[2]).exp() / jy.nominal_ir().numeraire(&nom, t_yoy, s2n[0]);
        let v = 0.5 * (vp + vn);
        acc += v;
        acc2 += v * v;
    }
    let mc_yoy = acc / (n_pairs as f64);
    let mc_yoy_se =
        ((acc2 / (n_pairs as f64) - mc_yoy * mc_yoy).max(0.0) / (n_pairs as f64)).sqrt();
    let target_yoy = nom.discount_factor(t_yoy) * fwd_yoy;
    assert!(
        (mc_yoy - target_yoy).abs() < 3.5 * mc_yoy_se.max(1e-5),
        "YoY MC mismatch: {mc_yoy} vs {target_yoy} (se={mc_yoy_se})"
    );

    // 3. ZCIIS & YoY caplet/floorlet parity, S=0 equivalence, and Bachelier implied vol round-trip
    let k_zc = 0.023;
    let zc_cap = jy
        .zciis_option_price(&nom, &real, 3.0, k_zc, 100.0, true)
        .unwrap();
    let zc_flr = jy
        .zciis_option_price(&nom, &real, 3.0, k_zc, 100.0, false)
        .unwrap();
    let zc_swp = jy
        .zciis_npv(&nom, &real, 0.0, 3.0, k_zc, 100.0, true, [0.0; 3])
        .unwrap();
    assert!((zc_cap - zc_flr - zc_swp).abs() < 1e-12);

    let k_yoy = 0.022;
    let yy_cap = jy
        .yoy_option_price(&nom, &real, s_yoy, t_yoy, 1.0, k_yoy, 100.0, true)
        .unwrap();
    let yy_flr = jy
        .yoy_option_price(&nom, &real, s_yoy, t_yoy, 1.0, k_yoy, 100.0, false)
        .unwrap();
    let yy_swp = jy
        .yoy_swaplet_npv(
            &nom, &real, 0.0, s_yoy, t_yoy, 1.0, k_yoy, 100.0, true, [0.0; 2],
        )
        .unwrap();
    assert!((yy_cap - yy_flr - yy_swp).abs() < 1e-12);

    // At S = 0, T = 1, accrual = 1: YoY == ZCIIS identically
    let z1 = jy
        .zciis_option_price(&nom, &real, 1.0, 0.02, 1.0, true)
        .unwrap();
    let y1 = jy
        .yoy_option_price(&nom, &real, 0.0, 1.0, 1.0, 0.02, 1.0, true)
        .unwrap();
    assert!((z1 - y1).abs() < 1e-13);
    assert!(
        (jy.zciis_option_black_vol(1.0).unwrap() - jy.yoy_option_black_vol(0.0, 1.0).unwrap())
            .abs()
            < 1e-13
    );

    // Bachelier implied vol round-trip
    let zc_nvol = jy
        .zciis_option_bachelier_vol(&nom, &real, 3.0, k_zc, true)
        .unwrap();
    let zc_fwd = real.discount_factor(3.0) / nom.discount_factor(3.0);
    let zc_bach = 100.0
        * bachelier_price(
            zc_fwd,
            (1.0 + k_zc).powf(3.0),
            zc_nvol,
            3.0,
            nom.discount_factor(3.0),
            true,
        );
    assert!((zc_bach - zc_cap).abs() < 1e-11);

    let yy_nvol = jy
        .yoy_option_bachelier_vol(&nom, &real, s_yoy, t_yoy, k_yoy, false)
        .unwrap();
    let yy_bach = 100.0
        * bachelier_price(
            fwd_yoy,
            1.0 + k_yoy,
            yy_nvol,
            t_yoy,
            nom.discount_factor(t_yoy),
            false,
        );
    assert!((yy_bach - yy_flr).abs() < 1e-11);

    // 4. Calibration from mixed ZCIIS quotes (BlackVol, NormalVol, Price)
    let true_jy = InfJyComponent::try_new(
        jy.nominal_ir().clone(),
        jy.real_ir().clone(),
        110.0,
        vec![1.0, 3.0],
        vec![0.018, 0.026, 0.021],
        0.45,
        0.30,
        -0.25,
    )
    .unwrap();
    let zc_quotes = vec![
        JyZciisOptionQuote {
            maturity: 1.0,
            strike_rate: Some(0.02),
            is_cap: true,
            quote: JyInflationOptionQuoteKind::BlackVol(
                true_jy.zciis_option_black_vol(1.0).unwrap(),
            ),
        },
        JyZciisOptionQuote {
            maturity: 3.0,
            strike_rate: Some(0.022),
            is_cap: false,
            quote: JyInflationOptionQuoteKind::NormalVol(
                true_jy
                    .zciis_option_bachelier_vol(&nom, &real, 3.0, 0.022, false)
                    .unwrap(),
            ),
        },
        JyZciisOptionQuote {
            maturity: 5.0,
            strike_rate: Some(0.024),
            is_cap: true,
            quote: JyInflationOptionQuoteKind::Price(
                true_jy
                    .zciis_option_price(&nom, &real, 5.0, 0.024, 1.0, true)
                    .unwrap(),
            ),
        },
    ];
    let cal_zc = jy
        .calibrate_cpi_vols_from_zciis(&nom, &real, &zc_quotes)
        .unwrap();
    for (got, exp) in cal_zc.cpi_vols().iter().zip(true_jy.cpi_vols()) {
        assert!((got - exp).abs() < 1e-11, "ZCIIS calib vol: {got} vs {exp}");
    }

    // 5. Calibration from forward-starting gapped YoY quotes (exercises coupled convexity+vol solver)
    let true_yoy_jy = InfJyComponent::try_new(
        jy.nominal_ir().clone(),
        jy.real_ir().clone(),
        110.0,
        vec![1.0, 3.0],
        vec![0.019, 0.027, 0.022],
        0.45,
        0.30,
        -0.25,
    )
    .unwrap();
    let yoy_quotes = vec![
        JyYoyOptionQuote {
            start: 0.0,
            end: 1.0,
            strike_rate: None,
            is_cap: true,
            quote: JyInflationOptionQuoteKind::BlackVol(
                true_yoy_jy.yoy_option_black_vol(0.0, 1.0).unwrap(),
            ),
        },
        JyYoyOptionQuote {
            start: 2.0,
            end: 3.0,
            strike_rate: Some(0.021),
            is_cap: true,
            quote: JyInflationOptionQuoteKind::Price(
                true_yoy_jy
                    .yoy_option_price(&nom, &real, 2.0, 3.0, 1.0, 0.021, 1.0, true)
                    .unwrap(),
            ),
        },
        JyYoyOptionQuote {
            start: 4.0,
            end: 5.0,
            strike_rate: Some(0.024),
            is_cap: false,
            quote: JyInflationOptionQuoteKind::NormalVol(
                true_yoy_jy
                    .yoy_option_bachelier_vol(&nom, &real, 4.0, 5.0, 0.024, false)
                    .unwrap(),
            ),
        },
    ];
    let cal_yoy = jy
        .calibrate_cpi_vols_from_yoy(&nom, &real, &yoy_quotes)
        .unwrap();
    for (got, exp) in cal_yoy.cpi_vols().iter().zip(true_yoy_jy.cpi_vols()) {
        assert!((got - exp).abs() < 1e-11, "YoY calib vol: {got} vs {exp}");
    }

    // Calendar arbitrage rejection
    let arb = vec![
        JyZciisOptionQuote {
            maturity: 1.0,
            strike_rate: None,
            is_cap: true,
            quote: JyInflationOptionQuoteKind::BlackVol(0.05),
        },
        JyZciisOptionQuote {
            maturity: 2.0,
            strike_rate: None,
            is_cap: true,
            quote: JyInflationOptionQuoteKind::BlackVol(0.005),
        },
    ];
    assert!(matches!(
        jy.calibrate_cpi_vols_from_zciis(&nom, &real, &arb),
        Err(CrossAssetError::CalendarArbitrage { step: 1, .. })
    ));
}

#[test]
fn inf_jy_ad_sensitivities_and_zero_tape_leak() {
    let s0 = 0.022;
    let r0 = -0.25;
    let eval_f = |s: f64, r: f64| {
        let nom = sample_nom_curve::<f64>();
        let real = sample_real_curve::<f64>();
        let jy = sample_jy_model::<f64>(s, r);
        let (m, c) = jy
            .step_mean_and_covariance(&nom, &real, 0.5, 3.5, [0.01, -0.005, 0.02])
            .unwrap();
        let yoy_p = jy
            .yoy_option_price(&nom, &real, 2.0, 3.0, 1.0, 0.022, 10.0, true)
            .unwrap();
        let zc_nv = jy
            .zciis_option_bachelier_vol(&nom, &real, 3.0, 0.022, true)
            .unwrap();
        m[2] + c[2][2] * 5.0 + yoy_p + zc_nv
    };
    let h = 1e-5;
    let f0 = eval_f(s0, r0);
    let fd_s = (eval_f(s0 + h, r0) - eval_f(s0 - h, r0)) / (2.0 * h);
    let fd_r = (eval_f(s0, r0 + h) - eval_f(s0, r0 - h)) / (2.0 * h);
    let fd_ss = (eval_f(s0 + h, r0) - 2.0 * f0 + eval_f(s0 - h, r0)) / (h * h);
    let fd_sr = (eval_f(s0 + h, r0 + h) - eval_f(s0 + h, r0 - h) - eval_f(s0 - h, r0 + h)
        + eval_f(s0 - h, r0 - h))
        / (4.0 * h * h);

    let eval_generic = |s: Dual2<2>, r: Dual2<2>| {
        let nom = sample_nom_curve::<Dual2<2>>();
        let real = sample_real_curve::<Dual2<2>>();
        let jy = sample_jy_model::<Dual2<2>>(s, r);
        let (m, c) = jy
            .step_mean_and_covariance(
                &nom,
                &real,
                0.5,
                3.5,
                [
                    Dual2::from_f64(0.01),
                    Dual2::from_f64(-0.005),
                    Dual2::from_f64(0.02),
                ],
            )
            .unwrap();
        let yoy_p = jy
            .yoy_option_price(
                &nom,
                &real,
                2.0,
                3.0,
                1.0,
                Dual2::from_f64(0.022),
                Dual2::from_f64(10.0),
                true,
            )
            .unwrap();
        let zc_nv = jy
            .zciis_option_bachelier_vol(&nom, &real, 3.0, Dual2::from_f64(0.022), true)
            .unwrap();
        m[2] + c[2][2] * 5.0 + yoy_p + zc_nv
    };
    let d2 = eval_generic(Dual2::variable(s0, 0), Dual2::variable(r0, 1));
    assert!((d2.d1[0] - fd_s).abs() < 1e-7);
    assert!((d2.d1[1] - fd_r).abs() < 1e-7);
    assert!((d2.d2[0][0] - fd_ss).abs() < 1e-5);
    assert!((d2.d2[0][1] - fd_sr).abs() < 1e-5);

    // Dual<2> check
    let d1 = {
        let nom = sample_nom_curve::<Dual<2>>();
        let real = sample_real_curve::<Dual<2>>();
        let jy = sample_jy_model::<Dual<2>>(Dual::variable(s0, 0), Dual::variable(r0, 1));
        let (m, c) = jy
            .step_mean_and_covariance(
                &nom,
                &real,
                0.5,
                3.5,
                [
                    Dual::from_f64(0.01),
                    Dual::from_f64(-0.005),
                    Dual::from_f64(0.02),
                ],
            )
            .unwrap();
        let yoy_p = jy
            .yoy_option_price(
                &nom,
                &real,
                2.0,
                3.0,
                1.0,
                Dual::from_f64(0.022),
                Dual::from_f64(10.0),
                true,
            )
            .unwrap();
        let zc_nv = jy
            .zciis_option_bachelier_vol(&nom, &real, 3.0, Dual::from_f64(0.022), true)
            .unwrap();
        m[2] + c[2][2] * 5.0 + yoy_p + zc_nv
    };
    assert!((d1.d[0] - d2.d1[0]).abs() < 1e-12);
    assert!((d1.d[1] - d2.d1[1]).abs() < 1e-12);

    // TapeVar with Hessian + coupled YoY calibration IFT AD check
    {
        let guard = TapeScope::guard_with_hessian();
        let [sv, rv] = TapeScope::with_active(|t| [t.input(s0), t.input(r0)]);
        let nom = sample_nom_curve::<TapeVar>();
        let real = sample_real_curve::<TapeVar>();
        let jy = sample_jy_model::<TapeVar>(sv, rv);
        let (m, c) = jy
            .step_mean_and_covariance(
                &nom,
                &real,
                0.5,
                3.5,
                [
                    TapeVar::from_f64(0.01),
                    TapeVar::from_f64(-0.005),
                    TapeVar::from_f64(0.02),
                ],
            )
            .unwrap();
        let yoy_p = jy
            .yoy_option_price(
                &nom,
                &real,
                2.0,
                3.0,
                1.0,
                TapeVar::from_f64(0.022),
                TapeVar::from_f64(10.0),
                true,
            )
            .unwrap();
        let zc_nv = jy
            .zciis_option_bachelier_vol(&nom, &real, 3.0, TapeVar::from_f64(0.022), true)
            .unwrap();
        let out = m[2] + c[2][2] * 5.0 + yoy_p + zc_nv;
        let mut tape = guard.stop().unwrap();
        let (_, grad, hess) = tape.value_grad_and_hessian(&out, &[sv, rv]);
        assert!((grad[0] - d2.d1[0]).abs() < 1e-12);
        assert!((grad[1] - d2.d1[1]).abs() < 1e-12);
        assert!((hess[0][0] - d2.d2[0][0]).abs() < 1e-10);
        assert!((hess[0][1] - d2.d2[0][1]).abs() < 1e-10);
        tape.clear();
    }

    // Coupled YoY calibration IFT AD check wrt quote price
    let p_base = sample_jy_model::<f64>(0.022, -0.25)
        .yoy_option_price(
            &sample_nom_curve::<f64>(),
            &sample_real_curve::<f64>(),
            2.0,
            3.0,
            1.0,
            0.022,
            1.0,
            true,
        )
        .unwrap();
    let cal_f = |px: f64| {
        let nom = sample_nom_curve::<f64>();
        let real = sample_real_curve::<f64>();
        let jy = sample_jy_model::<f64>(0.022, -0.25);
        let q = [
            JyYoyOptionQuote {
                start: 0.0,
                end: 1.0,
                strike_rate: None,
                is_cap: true,
                quote: JyInflationOptionQuoteKind::BlackVol(0.02),
            },
            JyYoyOptionQuote {
                start: 2.0,
                end: 3.0,
                strike_rate: Some(0.022),
                is_cap: true,
                quote: JyInflationOptionQuoteKind::Price(px),
            },
        ];
        jy.calibrate_cpi_vols_from_yoy(&nom, &real, &q)
            .unwrap()
            .cpi_vols()[1]
    };
    let hp = 1e-6;
    let fd_p = (cal_f(p_base + hp) - cal_f(p_base - hp)) / (2.0 * hp);
    let fd_pp = (cal_f(p_base + hp) - 2.0 * cal_f(p_base) + cal_f(p_base - hp)) / (hp * hp);
    let d2_cal = {
        let nom = sample_nom_curve::<Dual2<1>>();
        let real = sample_real_curve::<Dual2<1>>();
        let jy = sample_jy_model::<Dual2<1>>(Dual2::from_f64(0.022), Dual2::from_f64(-0.25));
        let q = [
            JyYoyOptionQuote {
                start: 0.0,
                end: 1.0,
                strike_rate: None,
                is_cap: true,
                quote: JyInflationOptionQuoteKind::BlackVol(Dual2::from_f64(0.02)),
            },
            JyYoyOptionQuote {
                start: 2.0,
                end: 3.0,
                strike_rate: Some(Dual2::from_f64(0.022)),
                is_cap: true,
                quote: JyInflationOptionQuoteKind::Price(Dual2::variable(p_base, 0)),
            },
        ];
        jy.calibrate_cpi_vols_from_yoy(&nom, &real, &q)
            .unwrap()
            .cpi_vols()[1]
    };
    assert!(
        (d2_cal.d1[0] - fd_p).abs() < 1e-6,
        "IFT d1: {} vs {fd_p}",
        d2_cal.d1[0]
    );
    assert!(
        (d2_cal.d2[0][0] - fd_pp).abs() < 1e-3,
        "IFT d2: {} vs {fd_pp}",
        d2_cal.d2[0][0]
    );

    // Zero-tape-leak verification on Err(...)
    {
        let guard = TapeScope::guard();
        let [bad_rho, neg_bad_rho, neg_vol] =
            TapeScope::with_active(|t| [t.input(0.95), t.input(-0.95), t.input(-0.01)]);
        let nom_ir = IrLgm1fParametrization::from_lgm_constant(
            TapeVar::from_f64(0.03),
            TapeVar::from_f64(0.01),
        )
        .unwrap();
        let real_ir = IrLgm1fParametrization::from_lgm_constant(
            TapeVar::from_f64(0.03),
            TapeVar::from_f64(0.008),
        )
        .unwrap();
        let before = TapeScope::with_active(|t| t.len());
        // Non-PSD 3x3 correlation matrix (0.95, 0.95, -0.95 has negative determinant)
        assert!(matches!(
            InfJyComponent::constant_cpi_vol(
                nom_ir.clone(),
                real_ir.clone(),
                TapeVar::from_f64(100.0),
                TapeVar::from_f64(0.02),
                bad_rho,
                bad_rho,
                neg_bad_rho,
            ),
            Err(CrossAssetError::NonPsdCorrelation)
        ));
        assert_eq!(TapeScope::with_active(|t| t.len()), before);
        // Negative CPI vol rejected with zero tape leak
        assert!(
            InfJyComponent::constant_cpi_vol(
                nom_ir,
                real_ir,
                TapeVar::from_f64(100.0),
                neg_vol,
                TapeVar::from_f64(0.2),
                TapeVar::from_f64(0.1),
                TapeVar::from_f64(-0.1),
            )
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        let jy_ok = sample_jy_model::<TapeVar>(TapeVar::from_f64(0.02), TapeVar::from_f64(-0.2));
        let nom = sample_nom_curve::<TapeVar>();
        let real = sample_real_curve::<TapeVar>();
        let before2 = TapeScope::with_active(|t| t.len());
        assert!(jy_ok.step_kernel(&nom, &real, 2.0, 1.0).is_err());
        assert_eq!(TapeScope::with_active(|t| t.len()), before2);
        let mut tape = guard.stop().unwrap();
        tape.clear();
    }

    // Zero-vol right-hand derivative of zciis_option_black_vol wrt sigma_cpi
    let zero_ir =
        IrLgm1fParametrization::from_lgm_constant(Dual::<1>::from_f64(0.03), Dual::zero()).unwrap();
    let pure_cpi = InfJyComponent::constant_cpi_vol(
        zero_ir.clone(),
        zero_ir,
        Dual::from_f64(100.0),
        Dual::variable(0.0, 0),
        Dual::zero(),
        Dual::zero(),
        Dual::zero(),
    )
    .unwrap();
    let v0 = pure_cpi.zciis_option_black_vol(2.5).unwrap();
    assert!(v0.val.abs() < 1e-15);
    assert!((v0.d[0] - 1.0).abs() < 1e-15);
}

#[test]
fn cirpp_affine_bond_curve_fit_and_small_limits_ad() {
    let (pt, sp) = sample_survival_pillars::<f64>();
    let cir = CrCirppComponent::try_new(0.4, 0.025, 0.12, 0.018, pt.clone(), sp.clone()).unwrap();
    assert!(cir.feller_satisfied());

    let cir_non_feller =
        CrCirppComponent::try_new(0.3, 0.02, 0.25, 0.018, pt.clone(), sp.clone()).unwrap();
    assert!(!cir_non_feller.feller_satisfied());

    // Leading (0.0, 1.0) pillar accepted and equivalent
    let mut pt0 = vec![0.0];
    pt0.extend_from_slice(&pt);
    let mut sp0 = vec![1.0];
    sp0.extend_from_slice(&sp);
    let cir0 = CrCirppComponent::try_new(0.4, 0.025, 0.12, 0.018, pt0, sp0).unwrap();
    assert_eq!(cir.pillar_times(), cir0.pillar_times());
    let (a_c, b_c) = cir.cir_affine_coefficients(0.5, 4.0).unwrap();
    assert!((a_c * (-b_c * 0.021).exp() - cir.cir_bond(0.5, 4.0, 0.021).unwrap()).abs() < 1e-15);

    // 1. Exact survival term-structure fit at t = 0: S(0, T | y0) == Q_mkt(0, T) to < 1e-13
    for &t in &[0.0, 0.25, 0.5, 1.0, 1.6, 2.0, 3.0, 4.2, 5.0, 7.0, 9.5] {
        let q_mkt = cir.market_survival_probability(t).unwrap();
        let s_mdl = cir.survival_probability(0.0, t, cir.y0()).unwrap();
        assert!(
            (s_mdl - q_mkt).abs() < 1e-13,
            "CIR++ fit mismatch at T={t}: {s_mdl} vs {q_mkt}"
        );
    }

    // 2. Integrated shift equals integral of instantaneous_shift on smooth segment (1.0, 2.0)
    let rule = gauss_legendre(16);
    let (a, b) = (1.0, 2.0);
    let num_psi: f64 = rule
        .nodes()
        .iter()
        .zip(rule.weights())
        .map(|(&x, &w)| {
            let u = 0.5 * (a + b) + 0.5 * (b - a) * x;
            cir.instantaneous_shift(u).unwrap() * w * 0.5 * (b - a)
        })
        .sum();
    let ana_psi = cir.integrated_shift(a, b).unwrap();
    assert!((num_psi - ana_psi).abs() < 1e-12);
    assert!(
        (cir.integrated_shift(0.0, 2.0).unwrap()
            - cir.integrated_shift(0.0, 1.0).unwrap()
            - ana_psi)
            .abs()
            < 1e-14
    );

    // 3. Smooth Taylor branches for cir_bond as sigma -> 0 and gamma*(T - t) -> 0 (Dual, Dual2, TapeVar)
    for &(k0, sig0, tau) in &[
        (0.4, 0.12, 5.0),
        (0.4, 1e-7, 5.0),
        (0.4, 0.0, 3.0),
        (0.2, 0.08, 1e-5),
    ] {
        let eval_f = |k: f64, s: f64| {
            let (pt, sp) = sample_survival_pillars::<f64>();
            let m = CrCirppComponent::try_new(k, 0.025, s, 0.018, pt, sp).unwrap();
            m.cir_bond(0.0, tau, 0.021).unwrap()
        };
        let d2 = {
            let (pt, sp) = sample_survival_pillars::<Dual2<2>>();
            let m = CrCirppComponent::try_new(
                Dual2::variable(k0, 0),
                Dual2::from_f64(0.025),
                Dual2::variable(sig0, 1),
                Dual2::from_f64(0.018),
                pt,
                sp,
            )
            .unwrap();
            m.cir_bond(0.0, tau, Dual2::from_f64(0.021)).unwrap()
        };
        let d1 = {
            let (pt, sp) = sample_survival_pillars::<Dual<2>>();
            let m = CrCirppComponent::try_new(
                Dual::variable(k0, 0),
                Dual::from_f64(0.025),
                Dual::variable(sig0, 1),
                Dual::from_f64(0.018),
                pt,
                sp,
            )
            .unwrap();
            m.cir_bond(0.0, tau, Dual::from_f64(0.021)).unwrap()
        };
        assert!((d1.d[0] - d2.d1[0]).abs() < 1e-13);
        assert!((d1.d[1] - d2.d1[1]).abs() < 1e-13);
        let hk = 1e-5;
        let fd_k = (eval_f(k0 + hk, sig0) - eval_f(k0 - hk, sig0)) / (2.0 * hk);
        assert!(
            (d2.d1[0] - fd_k).abs() < 1e-7,
            "d/dk at ({k0},{sig0},{tau})"
        );
        if sig0 == 0.0 {
            // Exact symmetry in sigma => d/dsigma = 0 at sigma = 0, and right-hand d2/dsigma^2 via (f(h)-f(0))*2/h^2
            assert!(d2.d1[1].abs() < 1e-14);
            let hs = 1e-4;
            let fd_ss = 2.0 * (eval_f(k0, hs) - eval_f(k0, 0.0)) / (hs * hs);
            assert!(
                (d2.d2[1][1] - fd_ss).abs() < 1e-6,
                "d2/ds^2 at sigma=0: {} vs {fd_ss}",
                d2.d2[1][1]
            );
        } else {
            let hs = (sig0 * 1e-3).max(1e-8);
            let fd_s = (eval_f(k0, sig0 + hs) - eval_f(k0, sig0 - hs)) / (2.0 * hs);
            assert!(
                (d2.d1[1] - fd_s).abs() < 1e-6,
                "d/ds at ({k0},{sig0},{tau}): {} vs {fd_s}",
                d2.d1[1]
            );
        }

        // TapeVar + Hessian parity
        let guard = TapeScope::guard_with_hessian();
        let [kv, sv] = TapeScope::with_active(|t| [t.input(k0), t.input(sig0)]);
        let (pt, sp) = sample_survival_pillars::<TapeVar>();
        let m = CrCirppComponent::try_new(
            kv,
            TapeVar::from_f64(0.025),
            sv,
            TapeVar::from_f64(0.018),
            pt,
            sp,
        )
        .unwrap();
        let out = m.cir_bond(0.0, tau, TapeVar::from_f64(0.021)).unwrap();
        let mut tape = guard.stop().unwrap();
        let (_, grad, hess) = tape.value_grad_and_hessian(&out, &[kv, sv]);
        assert!((grad[0] - d2.d1[0]).abs() < 1e-12);
        assert!((grad[1] - d2.d1[1]).abs() < 1e-12);
        assert!((hess[0][0] - d2.d2[0][0]).abs() < 1e-10);
        assert!((hess[1][1] - d2.d2[1][1]).abs() < 1e-10);
        tape.clear();
    }
}

#[test]
fn cirpp_path_step_positivity_mc_parity_and_smooth_ad() {
    let (pt, sp) = sample_survival_pillars::<f64>();
    let feller = CrCirppComponent::try_new(0.5, 0.03, 0.12, 0.022, pt.clone(), sp.clone()).unwrap();
    let non_feller =
        CrCirppComponent::try_new(0.3, 0.02, 0.28, 0.018, pt.clone(), sp.clone()).unwrap();
    assert!(feller.feller_satisfied());
    assert!(!non_feller.feller_satisfied());

    // 1. Antithetic MC survival & conditional survival parity for AndersenQe (Feller & non-Feller) and BrigoAlfonsi
    for (name, mdl, scheme, n_steps, n_pairs, tol) in [
        (
            "QE-Feller",
            &feller,
            CirppDiscretization::AndersenQe,
            30usize,
            10_000usize,
            2.0e-3,
        ),
        (
            "QE-NonFeller",
            &non_feller,
            CirppDiscretization::AndersenQe,
            36,
            10_000,
            3.0e-3,
        ),
        (
            "BA-Feller",
            &feller,
            CirppDiscretization::BrigoAlfonsi,
            40,
            10_000,
            2.0e-3,
        ),
    ] {
        let mut rng = NormalStream::new(2026_0503);
        let t_mid = 1.5;
        let t_end = 3.0;
        let dt = t_end / (n_steps as f64);
        let mid_step = n_steps / 2;
        let (mut sum_s, mut sum_cond) = (0.0, 0.0);
        for _ in 0..n_pairs {
            let (mut yp, mut ilp, mut yn, mut iln, mut t) = (mdl.y0(), 0.0, mdl.y0(), 0.0, 0.0);
            for k in 0..n_steps {
                let z = rng.next_normal();
                let (yp_next, dlp) = mdl.step_with_scheme(t, t + dt, yp, z, scheme).unwrap();
                let (yn_next, dln) = mdl.step_with_scheme(t, t + dt, yn, -z, scheme).unwrap();
                assert!(
                    yp_next >= 0.0 && yp_next.is_finite() && yn_next >= 0.0 && yn_next.is_finite(),
                    "{name} produced invalid y=({yp_next}, {yn_next})"
                );
                yp = yp_next;
                ilp += dlp;
                yn = yn_next;
                iln += dln;
                t += dt;
                if k + 1 == mid_step {
                    let cp = (-ilp).exp() * mdl.survival_probability(t_mid, t_end, yp).unwrap();
                    let cn = (-iln).exp() * mdl.survival_probability(t_mid, t_end, yn).unwrap();
                    sum_cond += 0.5 * (cp + cn);
                }
            }
            sum_s += 0.5 * ((-ilp).exp() + (-iln).exp());
        }
        let target = mdl.market_survival_probability(t_end).unwrap();
        let mc_s = sum_s / (n_pairs as f64);
        let mc_cond = sum_cond / (n_pairs as f64);
        assert!(
            (mc_s - target).abs() < tol,
            "{name} MC survival mismatch: {mc_s} vs {target}"
        );
        assert!(
            (mc_cond - target).abs() < tol,
            "{name} MC conditional survival mismatch: {mc_cond} vs {target}"
        );
    }

    // 2. Smooth AD derivatives across ALL regimes of AndersenQe & BrigoAlfonsi (no jump across zero)
    // Choose (sigma, y_t0, z) hitting:
    // - low psi < 1.2 (quadratic)
    // - transition band psi in (1.2, 1.8) (quintic smoothstep)
    // - high psi > 1.8 right near U == p (softplus smooth floor)
    // - sigma == 0.0 limit
    // - BrigoAlfonsi non-Feller floor
    let cases = [
        (CirppDiscretization::AndersenQe, 0.12, 0.025, -0.7),
        (CirppDiscretization::AndersenQe, 0.295, 0.004, -0.3), // psi inside (1.2, 1.8)
        (CirppDiscretization::AndersenQe, 0.45, 0.002, 0.15),  // psi > 1.8 near U ~ p
        (CirppDiscretization::AndersenQe, 0.0, 0.02, 0.8),     // sigma == 0
        (CirppDiscretization::BrigoAlfonsi, 0.35, 0.005, -2.5),
    ];
    for &(scheme, sig0, y0_step, z0) in &cases {
        let eval_f = |s: f64, y: f64| {
            let (pt, sp) = sample_survival_pillars::<f64>();
            let m = CrCirppComponent::try_new(0.4, 0.02, s, 0.02, pt, sp).unwrap();
            let (yn, dl) = m.step_with_scheme(0.0, 0.25, y, z0, scheme).unwrap();
            yn + dl * 3.0
        };
        let d2 = {
            let (pt, sp) = sample_survival_pillars::<Dual2<2>>();
            let m = CrCirppComponent::try_new(
                Dual2::from_f64(0.4),
                Dual2::from_f64(0.02),
                Dual2::variable(sig0, 0),
                Dual2::from_f64(0.02),
                pt,
                sp,
            )
            .unwrap();
            let (yn, dl) = m
                .step_with_scheme(
                    0.0,
                    0.25,
                    Dual2::variable(y0_step, 1),
                    Dual2::from_f64(z0),
                    scheme,
                )
                .unwrap();
            yn + dl * 3.0
        };
        let hy = 1e-6;
        let fd_y = (eval_f(sig0, y0_step + hy) - eval_f(sig0, y0_step - hy)) / (2.0 * hy);
        assert!(
            (d2.d1[1] - fd_y).abs() < 1e-5,
            "step d/dy mismatch ({scheme:?}, sig={sig0}, y={y0_step}): {} vs {fd_y}",
            d2.d1[1]
        );
        if sig0 > 0.0 {
            let hs = 1e-6;
            let fd_s = (eval_f(sig0 + hs, y0_step) - eval_f(sig0 - hs, y0_step)) / (2.0 * hs);
            assert!(
                (d2.d1[0] - fd_s).abs() < 1e-5,
                "step d/ds mismatch ({scheme:?}, sig={sig0}, y={y0_step}): {} vs {fd_s}",
                d2.d1[0]
            );
        } else {
            let hs = 1e-6;
            let fd_s = (eval_f(hs, y0_step) - eval_f(0.0, y0_step)) / hs;
            assert!(
                (d2.d1[0] - fd_s).abs() < 1e-5,
                "step right d/ds at sigma=0: {} vs {fd_s}",
                d2.d1[0]
            );
        }

        // TapeVar + Hessian parity
        let guard = TapeScope::guard_with_hessian();
        let [sv, yv] = TapeScope::with_active(|t| [t.input(sig0), t.input(y0_step)]);
        let (pt, sp) = sample_survival_pillars::<TapeVar>();
        let m = CrCirppComponent::try_new(
            TapeVar::from_f64(0.4),
            TapeVar::from_f64(0.02),
            sv,
            TapeVar::from_f64(0.02),
            pt,
            sp,
        )
        .unwrap();
        let (yn, dl) = m
            .step_with_scheme(0.0, 0.25, yv, TapeVar::from_f64(z0), scheme)
            .unwrap();
        let out = yn + dl * 3.0;
        let mut tape = guard.stop().unwrap();
        let (_, grad, hess) = tape.value_grad_and_hessian(&out, &[sv, yv]);
        assert!((grad[0] - d2.d1[0]).abs() < 1e-12);
        assert!((grad[1] - d2.d1[1]).abs() < 1e-12);
        assert!((hess[0][0] - d2.d2[0][0]).abs() < 1e-9);
        assert!((hess[0][1] - d2.d2[0][1]).abs() < 1e-9);
        tape.clear();
    }
}

#[test]
fn cirpp_cds_and_cds_option_mc_parity_implied_vol_and_ad() {
    let dc = FlatForwardCurve::new(Date(0), 0.035);
    let (pt, sp) = sample_survival_pillars::<f64>();
    let cir = CrCirppComponent::try_new(0.45, 0.024, 0.14, 0.020, pt, sp).unwrap();

    // Forward-starting 4Y CDS starting at t_E = 1.0 with quarterly payments
    let payment_times: Vec<f64> = (1..=16).map(|i| 1.0 + 0.25 * (i as f64)).collect();
    let accruals = vec![0.25; 16];
    let base_cds = CdsContract {
        start_time: 1.0,
        payment_times: &payment_times,
        accruals: &accruals,
        spread: 0.015,
        recovery_rate: 0.4,
        notional: 10_000.0,
    };

    // 1. CDS fair spread & buyer/seller antisymmetry
    let val_buy = cir
        .cds_valuation(&dc, &base_cds, 0.0, cir.y0(), true)
        .unwrap();
    let val_sell = cir
        .cds_valuation(&dc, &base_cds, 0.0, cir.y0(), false)
        .unwrap();
    assert!((val_buy.npv + val_sell.npv).abs() < 1e-12);
    let par_cds = CdsContract {
        spread: val_buy.fair_spread,
        ..base_cds
    };
    let par_val = cir
        .cds_valuation(&dc, &par_cds, 0.0, cir.y0(), true)
        .unwrap();
    assert!(par_val.npv.abs() < 1e-11);
    assert!(
        (cir.cds_fair_spread(&dc, &base_cds, 0.0, cir.y0()).unwrap() - val_buy.fair_spread).abs()
            < 1e-15
    );

    // 2. Exact Jamshidian CDS options: put-call parity, FEP parity, Black implied vol round-trip
    for &mult in &[0.85, 1.0, 1.15] {
        let cds = CdsContract {
            spread: val_buy.fair_spread * mult,
            ..base_cds
        };
        let fwd_npv = cir
            .cds_valuation(&dc, &cds, 0.0, cir.y0(), true)
            .unwrap()
            .npv;
        let pay_ko = cir.cds_option_price(&dc, &cds, true, true).unwrap();
        let rec_ko = cir.cds_option_price(&dc, &cds, false, true).unwrap();
        let pay_nko = cir.cds_option_price(&dc, &cds, true, false).unwrap();
        let fep = cds.notional
            * (1.0 - cds.recovery_rate)
            * dc.discount_factor(cds.start_time)
            * (1.0 - cir.market_survival_probability(cds.start_time).unwrap());
        assert!(
            (pay_ko - rec_ko - fwd_npv).abs() < 1e-10,
            "CDS option put-call parity failed (mult={mult}): {}",
            (pay_ko - rec_ko - fwd_npv).abs()
        );
        assert!((pay_nko - pay_ko - fep).abs() < 1e-11);

        let iv_pay = cir.cds_option_implied_vol(&dc, &cds, true).unwrap();
        let iv_rec = cir.cds_option_implied_vol(&dc, &cds, false).unwrap();
        assert!((iv_pay - iv_rec).abs() < 1e-10);
        let blk_pay = cir
            .cds_option_price_black(&dc, &cds, iv_pay, true, true)
            .unwrap();
        let blk_nko = cir
            .cds_option_price_black(&dc, &cds, iv_pay, true, false)
            .unwrap();
        assert!((blk_pay - pay_ko).abs() < 1e-10);
        assert!((blk_nko - pay_nko).abs() < 1e-10);
    }

    // 3. Antithetic MC parity for exact Jamshidian CDS option (ATM payer & receiver KO)
    let atm_cds = CdsContract {
        spread: val_buy.fair_spread,
        ..base_cds
    };
    let ana_pay = cir.cds_option_price(&dc, &atm_cds, true, true).unwrap();
    let ana_rec = cir.cds_option_price(&dc, &atm_cds, false, true).unwrap();
    let mut rng = NormalStream::new(2026_0504);
    let n_pairs = 10_000usize;
    let n_steps = 25usize;
    let dt = 1.0 / (n_steps as f64);
    let df_e = dc.discount_factor(1.0);
    let (mut p_sum, mut p_sum2, mut r_sum, mut r_sum2) = (0.0, 0.0, 0.0, 0.0);
    for _ in 0..n_pairs {
        let (mut yp, mut ilp, mut yn, mut iln, mut t) = (cir.y0(), 0.0, cir.y0(), 0.0, 0.0);
        for _ in 0..n_steps {
            let z = rng.next_normal();
            let (yp_n, dlp) = cir.step(t, t + dt, yp, z).unwrap();
            let (yn_n, dln) = cir.step(t, t + dt, yn, -z).unwrap();
            yp = yp_n;
            ilp += dlp;
            yn = yn_n;
            iln += dln;
            t += dt;
        }
        let dp = df_e * (-ilp).exp();
        let dn = df_e * (-iln).exp();
        let npv_p = cir.cds_valuation(&dc, &atm_cds, 1.0, yp, true).unwrap().npv;
        let npv_n = cir.cds_valuation(&dc, &atm_cds, 1.0, yn, true).unwrap().npv;
        let vp = 0.5 * (dp * npv_p.max(0.0) + dn * npv_n.max(0.0));
        let vr = 0.5 * (dp * (-npv_p).max(0.0) + dn * (-npv_n).max(0.0));
        p_sum += vp;
        p_sum2 += vp * vp;
        r_sum += vr;
        r_sum2 += vr * vr;
    }
    let mc_p = p_sum / (n_pairs as f64);
    let mc_p_se = ((p_sum2 / (n_pairs as f64) - mc_p * mc_p).max(0.0) / (n_pairs as f64)).sqrt();
    let mc_r = r_sum / (n_pairs as f64);
    let mc_r_se = ((r_sum2 / (n_pairs as f64) - mc_r * mc_r).max(0.0) / (n_pairs as f64)).sqrt();
    assert!(
        (mc_p - ana_pay).abs() < 4.0 * mc_p_se + 0.5,
        "CDS payer KO MC mismatch: mc={mc_p} vs ana={ana_pay} (se={mc_p_se})"
    );
    assert!(
        (mc_r - ana_rec).abs() < 4.0 * mc_r_se + 0.5,
        "CDS receiver KO MC mismatch: mc={mc_r} vs ana={ana_rec} (se={mc_r_se})"
    );

    // Deterministic sigma = 0 CDS option equals intrinsic + FEP
    let (pt_z, sp_z) = sample_survival_pillars::<f64>();
    let cir_z = CrCirppComponent::try_new(0.45, 0.024, 0.0, 0.020, pt_z, sp_z).unwrap();
    let otm_cds = CdsContract {
        spread: val_buy.fair_spread * 0.9,
        ..base_cds
    };
    let z_fwd = cir_z
        .cds_valuation(&dc, &otm_cds, 0.0, cir_z.y0(), true)
        .unwrap()
        .npv;
    assert!(
        (cir_z.cds_option_price(&dc, &otm_cds, true, true).unwrap() - z_fwd.max(0.0)).abs() < 1e-12
    );
    assert!(
        cir_z
            .cds_option_price(&dc, &otm_cds, false, true)
            .unwrap()
            .abs()
            < 1e-12
    );

    // 4. AD sensitivities (Dual, Dual2, TapeVar) of CDS option & implied vol wrt (kappa, sigma)
    let (k0, s0) = (0.45, 0.14);
    let strike = val_buy.fair_spread * 1.05;
    let eval_f = |k: f64, s: f64| {
        let dc = FlatForwardCurve::new(Date(0), 0.035);
        let (pt, sp) = sample_survival_pillars::<f64>();
        let m = CrCirppComponent::try_new(k, 0.024, s, 0.020, pt, sp).unwrap();
        let c = CdsContract {
            spread: strike,
            ..base_cds
        };
        m.cds_option_price(&dc, &c, true, true).unwrap()
            + m.cds_option_implied_vol(&dc, &c, true).unwrap() * 100.0
    };
    let h = 1e-5;
    let fd_k = (eval_f(k0 + h, s0) - eval_f(k0 - h, s0)) / (2.0 * h);
    let fd_s = (eval_f(k0, s0 + h) - eval_f(k0, s0 - h)) / (2.0 * h);
    let d2 = {
        let dc = FlatForwardCurve::new(Date(0), Dual2::<2>::from_f64(0.035));
        let (pt, sp) = sample_survival_pillars::<Dual2<2>>();
        let m = CrCirppComponent::try_new(
            Dual2::variable(k0, 0),
            Dual2::from_f64(0.024),
            Dual2::variable(s0, 1),
            Dual2::from_f64(0.020),
            pt,
            sp,
        )
        .unwrap();
        let c = CdsContract {
            start_time: 1.0,
            payment_times: &payment_times,
            accruals: &accruals,
            spread: Dual2::from_f64(strike),
            recovery_rate: Dual2::from_f64(0.4),
            notional: Dual2::from_f64(10_000.0),
        };
        m.cds_option_price(&dc, &c, true, true).unwrap()
            + m.cds_option_implied_vol(&dc, &c, true).unwrap() * 100.0
    };
    assert!(
        (d2.d1[0] - fd_k).abs() < 1e-4,
        "CDS opt d/dk: {} vs {fd_k}",
        d2.d1[0]
    );
    assert!(
        (d2.d1[1] - fd_s).abs() < 1e-4,
        "CDS opt d/ds: {} vs {fd_s}",
        d2.d1[1]
    );

    {
        let guard = TapeScope::guard_with_hessian();
        let [kv, sv] = TapeScope::with_active(|t| [t.input(k0), t.input(s0)]);
        let dc = FlatForwardCurve::new(Date(0), TapeVar::from_f64(0.035));
        let (pt, sp) = sample_survival_pillars::<TapeVar>();
        let m = CrCirppComponent::try_new(
            kv,
            TapeVar::from_f64(0.024),
            sv,
            TapeVar::from_f64(0.020),
            pt,
            sp,
        )
        .unwrap();
        let c = CdsContract {
            start_time: 1.0,
            payment_times: &payment_times,
            accruals: &accruals,
            spread: TapeVar::from_f64(strike),
            recovery_rate: TapeVar::from_f64(0.4),
            notional: TapeVar::from_f64(10_000.0),
        };
        let out = m.cds_option_price(&dc, &c, true, true).unwrap()
            + m.cds_option_implied_vol(&dc, &c, true).unwrap() * 100.0;
        let mut tape = guard.stop().unwrap();
        let (_, grad, hess) = tape.value_grad_and_hessian(&out, &[kv, sv]);
        assert!((grad[0] - d2.d1[0]).abs() < 1e-10);
        assert!((grad[1] - d2.d1[1]).abs() < 1e-10);
        assert!((hess[0][0] - d2.d2[0][0]).abs() < 1e-7);
        assert!((hess[0][1] - d2.d2[0][1]).abs() < 1e-7);
        tape.clear();
    }

    // 5. Validation errors + zero-tape-leak check
    {
        let guard = TapeScope::guard();
        let neg = TapeScope::with_active(|t| t.input(-0.1));
        let before = TapeScope::with_active(|t| t.len());
        let (pt, sp) = sample_survival_pillars::<TapeVar>();
        assert!(
            CrCirppComponent::try_new(
                neg,
                TapeVar::from_f64(0.02),
                TapeVar::from_f64(0.1),
                TapeVar::from_f64(0.02),
                pt.clone(),
                sp.clone()
            )
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);
        assert!(
            CrCirppComponent::try_new(
                TapeVar::from_f64(0.4),
                TapeVar::from_f64(0.02),
                neg,
                TapeVar::from_f64(0.02),
                pt.clone(),
                sp.clone()
            )
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);
        // Non-monotone survival curve rejected
        let bad_sp = vec![TapeVar::from_f64(0.95), TapeVar::from_f64(0.97)];
        assert!(
            CrCirppComponent::try_new(
                TapeVar::from_f64(0.4),
                TapeVar::from_f64(0.02),
                TapeVar::from_f64(0.1),
                TapeVar::from_f64(0.02),
                vec![1.0, 2.0],
                bad_sp
            )
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);
        let mut tape = guard.stop().unwrap();
        tape.clear();
    }
}

fn build_rich_cam<T: Real>(fx_vol_param: T, rho_bump: T) -> CrossAssetModel<T> {
    let ir = vec![
        IrLgm1fParametrization::from_hull_white_piecewise(
            vec![1.0, 3.0],
            vec![T::from_f64(0.03), T::from_f64(0.025), T::from_f64(0.02)],
            vec![T::from_f64(0.008), T::from_f64(0.010), T::from_f64(0.009)],
        )
        .unwrap(),
        IrLgm1fParametrization::from_lgm_constant(T::from_f64(0.04), T::from_f64(0.009)).unwrap(),
        IrLgm1fParametrization::from_hull_white_piecewise(
            vec![2.0],
            vec![T::from_f64(0.02), T::from_f64(0.03)],
            vec![T::from_f64(0.007), T::from_f64(0.0085)],
        )
        .unwrap(),
        IrLgm1fParametrization::from_lgm_constant(T::from_f64(0.035), T::from_f64(0.011)).unwrap(),
    ];
    let fx = vec![
        FxBsComponent::constant(T::from_f64(1.10), T::from_f64(0.12)).unwrap(),
        FxBsComponent::piecewise(
            T::from_f64(0.88),
            vec![1.5],
            vec![fx_vol_param, fx_vol_param * 1.1],
        )
        .unwrap(),
        FxBsComponent::constant(T::from_f64(1.35), T::from_f64(0.15)).unwrap(),
    ];
    let inf = vec![
        InfDkComponent::new(
            0,
            T::from_f64(100.0),
            IrLgm1fParametrization::from_lgm_constant(T::from_f64(0.05), T::from_f64(0.006))
                .unwrap(),
        )
        .unwrap(),
        InfDkComponent::new(
            2,
            T::from_f64(120.0),
            IrLgm1fParametrization::from_lgm_constant(T::from_f64(0.04), T::from_f64(0.007))
                .unwrap(),
        )
        .unwrap(),
    ];
    let cr = vec![
        CrLgm1fComponent::new(
            1,
            IrLgm1fParametrization::from_lgm_constant(T::from_f64(0.10), T::from_f64(0.008))
                .unwrap(),
        )
        .unwrap(),
        CrLgm1fComponent::new(
            3,
            IrLgm1fParametrization::from_lgm_constant(T::from_f64(0.08), T::from_f64(0.009))
                .unwrap(),
        )
        .unwrap(),
    ];
    let eq = vec![
        EqBsComponent::constant(0, T::from_f64(100.0), T::from_f64(0.015), T::from_f64(0.20))
            .unwrap(),
        EqBsComponent::piecewise(
            2,
            T::from_f64(250.0),
            DividendYieldSpec::Flat(T::from_f64(0.02)),
            vec![2.0],
            vec![T::from_f64(0.22), T::from_f64(0.25)],
        )
        .unwrap(),
    ];
    let com = vec![ComSchwartzComponent::constant(3, T::from_f64(0.6), T::from_f64(0.30)).unwrap()];

    // Construct a strictly PD 14x14 correlation matrix with non-trivial entries
    let n = 4 + 3 + 2 + 2 + 2 + 1;
    let mut corr = vec![vec![T::zero(); n]; n];
    for i in 0..n {
        corr[i][i] = T::one();
        for j in (i + 1)..n {
            let base =
                0.25 * (0.65_f64).powi((j - i) as i32) * if (i + j) % 3 == 0 { -1.0 } else { 1.0 };
            let entry = if i == 2 && j == 5 {
                T::from_f64(base) + rho_bump
            } else {
                T::from_f64(base)
            };
            corr[i][j] = entry;
            corr[j][i] = entry;
        }
    }
    CrossAssetModel::try_new(ir, fx, inf, cr, eq, com, corr).unwrap()
}

struct VecCurves<T: Real>(Vec<FlatForwardCurve<T>>);

impl<T: Real> CrossAssetCurveProvider<T> for VecCurves<T> {
    fn num_ir_curves(&self) -> usize {
        self.0.len()
    }
    fn ir_discount_factor(&self, ccy_idx: usize, t: f64) -> T {
        self.0[ccy_idx].discount_factor(t)
    }
}

fn sample_cam_curves<T: Real>() -> VecCurves<T> {
    VecCurves(
        [0.035, 0.022, 0.041, 0.018]
            .into_iter()
            .map(|r| FlatForwardCurve::new(Date(0), T::from_f64(r)))
            .collect(),
    )
}

#[test]
fn projected_cross_asset_model_marginal_equivalence_and_ad() {
    let full = build_rich_cam::<f64>(0.14, 0.05);
    let curves = sample_cam_curves::<f64>();
    let grid = [0.0, 0.5, 1.5, 3.0, 5.0];

    // Projection A: request ccy 2, inf[1] (ccy 2), cr[1] (ccy 3), eq[1] (ccy 2), com[0] (ccy 3).
    // Expect automatic closure: currencies = [0, 2, 3], fx = [1, 2], domestic 0 kept as numeraire.
    let spec_a = CrossAssetProjectionSpec {
        currencies: vec![2],
        fx: vec![],
        inf: vec![1],
        cr: vec![1],
        eq: vec![1],
        com: vec![0],
    };
    let proj_a = ProjectedCrossAssetModel::try_new(&full, &spec_a).unwrap();
    assert_eq!(proj_a.currency_indices, vec![0, 2, 3]);
    assert_eq!(proj_a.fx_indices, vec![1, 2]);
    assert_eq!(proj_a.inf_indices, vec![1]);
    assert_eq!(proj_a.cr_indices, vec![1]);
    assert_eq!(proj_a.eq_indices, vec![1]);
    assert_eq!(proj_a.com_indices, vec![0]);
    // Remapped currency indices inside projected components: old 2 -> 1, old 3 -> 2
    assert_eq!(proj_a.model.inf[0].currency_idx(), 1);
    assert_eq!(proj_a.model.cr[0].currency_idx(), 2);
    assert_eq!(proj_a.model.eq[0].currency_idx(), 1);
    assert_eq!(proj_a.model.com[0].currency_idx(), 2);

    // Verify projected correlation matrix is exact principal submatrix & strictly PSD
    let nb = proj_a.brownian_indices.len();
    assert_eq!(nb, proj_a.model.num_brownians());
    let corr_mat = DMatrix::from_fn(nb, nb, |i, j| {
        let got = proj_a.projected_correlation()[i][j];
        let exp = full.corr[proj_a.brownian_indices[i]][proj_a.brownian_indices[j]];
        assert!((got - exp).abs() < 1e-15);
        got
    });
    let eig = SymmetricEigen::new(corr_mat);
    assert!(eig.eigenvalues.iter().all(|&ev| ev > 0.0));

    // Verify exact marginal equivalence of CrossAssetStepPropagator (per-step AND terminal) to < 1e-13
    let prop_full = CrossAssetStepPropagator::new(&full, &curves, &grid).unwrap();
    let prop_proj = proj_a.step_propagator(&curves, &grid).unwrap();
    let (fm, fc) = prop_full.terminal_mean_and_covariance();
    let (pm, pc) = prop_proj.terminal_mean_and_covariance();
    let (fm_proj, fc_proj) = proj_a.project_mean_and_covariance(&fm, &fc).unwrap();
    let dp = proj_a.model.state_dim();
    assert_eq!(pm.len(), dp);
    for i in 0..dp {
        assert!(
            (pm[i] - fm_proj[i]).abs() < 1e-13,
            "terminal mean[{i}]: {} vs {}",
            pm[i],
            fm_proj[i]
        );
        for j in 0..dp {
            assert!(
                (pc[i * dp + j] - fc_proj[i * dp + j]).abs() < 1e-13,
                "terminal cov[{i},{j}]: {} vs {}",
                pc[i * dp + j],
                fc_proj[i * dp + j]
            );
        }
    }
    for (sf, sp) in prop_full.steps().iter().zip(prop_proj.steps()) {
        let (d_proj, c_proj) = proj_a
            .project_mean_and_covariance(&sf.drift, &sf.covariance)
            .unwrap();
        for i in 0..dp {
            assert!((sp.drift[i] - d_proj[i]).abs() < 1e-13);
            for j in 0..dp {
                assert!((sp.covariance[i * dp + j] - c_proj[i * dp + j]).abs() < 1e-13);
            }
        }
    }

    // Verify project_state helper
    let full_state: Vec<f64> = (0..full.state_dim())
        .map(|i| 0.01 * (i as f64 + 1.0))
        .collect();
    let p_state = proj_a.project_state(&full_state).unwrap();
    for (k, &orig_idx) in proj_a.state_embedding_map.iter().enumerate() {
        assert_eq!(p_state[k], full_state[orig_idx]);
    }

    // Projection B via convenience `project`: domestic-only + inf[0] + eq[0]
    let proj_b = ProjectedCrossAssetModel::project(&full, &[], &[], &[0], &[], &[0]).unwrap();
    assert_eq!(proj_b.currency_indices, vec![0]);
    assert!(proj_b.fx_indices.is_empty());
    let prop_b = proj_b.step_propagator(&curves, &grid).unwrap();
    let (pmb, pcb) = prop_b.terminal_mean_and_covariance();
    let (fmb, fcb) = proj_b.project_mean_and_covariance(&fm, &fc).unwrap();
    for (a, b) in pmb.iter().zip(&fmb) {
        assert!((a - b).abs() < 1e-13);
    }
    for (a, b) in pcb.iter().zip(&fcb) {
        assert!((a - b).abs() < 1e-13);
    }

    // AD parity: Dual, Dual2, and TapeVar derivatives through ProjectedCrossAssetModel match full marginals
    let (v0, rb0) = (0.14, 0.05);
    let d1_full = build_rich_cam::<Dual<2>>(Dual::variable(v0, 0), Dual::variable(rb0, 1));
    let d1_curves = sample_cam_curves::<Dual<2>>();
    let d1_proj = ProjectedCrossAssetModel::try_new(&d1_full, &spec_a).unwrap();
    let (d1_pm, d1_pc) = d1_proj
        .step_propagator(&d1_curves, &grid)
        .unwrap()
        .terminal_mean_and_covariance();

    let d2_full = build_rich_cam::<Dual2<2>>(Dual2::variable(v0, 0), Dual2::variable(rb0, 1));
    let d2_curves = sample_cam_curves::<Dual2<2>>();
    let d2_proj = ProjectedCrossAssetModel::try_new(&d2_full, &spec_a).unwrap();
    let (d2_fm, d2_fc) = CrossAssetStepPropagator::new(&d2_full, &d2_curves, &grid)
        .unwrap()
        .terminal_mean_and_covariance();
    let (d2_fm_p, d2_fc_p) = d2_proj.project_mean_and_covariance(&d2_fm, &d2_fc).unwrap();
    let (d2_pm, d2_pc) = d2_proj
        .step_propagator(&d2_curves, &grid)
        .unwrap()
        .terminal_mean_and_covariance();
    for i in 0..dp {
        for p in 0..2 {
            assert!((d1_pm[i].d[p] - d2_fm_p[i].d1[p]).abs() < 1e-12);
            assert!((d2_pm[i].d1[p] - d2_fm_p[i].d1[p]).abs() < 1e-12);
            for q in 0..2 {
                assert!((d2_pm[i].d2[p][q] - d2_fm_p[i].d2[p][q]).abs() < 1e-11);
            }
        }
        for j in 0..dp {
            let idx = i * dp + j;
            for p in 0..2 {
                assert!((d1_pc[idx].d[p] - d2_fc_p[idx].d1[p]).abs() < 1e-12);
                assert!((d2_pc[idx].d1[p] - d2_fc_p[idx].d1[p]).abs() < 1e-12);
                for q in 0..2 {
                    assert!((d2_pc[idx].d2[p][q] - d2_fc_p[idx].d2[p][q]).abs() < 1e-11);
                }
            }
        }
    }

    // TapeVar Hessian & zero-tape-leak check on ProjectedCrossAssetModel
    {
        let guard = TapeScope::guard_with_hessian();
        let [vv, rv] = TapeScope::with_active(|t| [t.input(v0), t.input(rb0)]);
        let tf = build_rich_cam::<TapeVar>(vv, rv);
        let tc = sample_cam_curves::<TapeVar>();
        let tp = ProjectedCrossAssetModel::try_new(&tf, &spec_a).unwrap();
        let (tm, tcov) = tp
            .step_propagator(&tc, &grid)
            .unwrap()
            .terminal_mean_and_covariance();
        let out = tm[3] + tcov[3 * dp + 3];
        let mut tape = guard.stop().unwrap();
        let (_, grad, hess) = tape.value_grad_and_hessian(&out, &[vv, rv]);
        let ref_d2 = d2_pm[3] + d2_pc[3 * dp + 3];
        assert!((grad[0] - ref_d2.d1[0]).abs() < 1e-12);
        assert!((grad[1] - ref_d2.d1[1]).abs() < 1e-12);
        assert!((hess[0][0] - ref_d2.d2[0][0]).abs() < 1e-11);
        assert!((hess[0][1] - ref_d2.d2[0][1]).abs() < 1e-11);
        tape.clear();
    }

    // Validation & zero-tape-leak on projection errors
    {
        let guard = TapeScope::guard();
        let tf = build_rich_cam::<TapeVar>(TapeVar::from_f64(0.14), TapeVar::from_f64(0.05));
        let tp = ProjectedCrossAssetModel::try_new(&tf, &spec_a).unwrap();
        let before = TapeScope::with_active(|t| t.len());
        let bad_ccy = CrossAssetProjectionSpec {
            currencies: vec![9],
            ..Default::default()
        };
        assert!(matches!(
            ProjectedCrossAssetModel::try_new(&tf, &bad_ccy),
            Err(CrossAssetError::InvalidCurrencyIndex { index: 9, count: 4 })
        ));
        assert_eq!(TapeScope::with_active(|t| t.len()), before);
        let bad_eq = CrossAssetProjectionSpec {
            eq: vec![5],
            ..Default::default()
        };
        assert!(matches!(
            ProjectedCrossAssetModel::try_new(&tf, &bad_eq),
            Err(CrossAssetError::InvalidComponentIndex { index: 5, count: 2 })
        ));
        assert_eq!(TapeScope::with_active(|t| t.len()), before);
        assert!(tp.project_state(&[TapeVar::from_f64(0.0); 2]).is_err());
        assert_eq!(TapeScope::with_active(|t| t.len()), before);
        assert!(
            tp.project_mean_and_covariance(&[TapeVar::from_f64(0.0); 2], &[])
                .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);
        let bad_curves = VecCurves(vec![FlatForwardCurve::new(
            Date(0),
            TapeVar::from_f64(0.03),
        )]);
        assert!(tp.project_curves(&bad_curves).is_err());
        assert_eq!(TapeScope::with_active(|t| t.len()), before);
        let mut tape = guard.stop().unwrap();
        tape.clear();
    }
}

#[test]
fn red_team_jy_coupled_yoy_ift_hessian_and_negative_bc_calibration() {
    // 1. Coupled forward-starting YoY NormalVol & strike_rate Dual2 second derivatives (mixed-partial IFT).
    let nom_f = sample_nom_curve::<f64>();
    let real_f = sample_real_curve::<f64>();
    let jy_f = sample_jy_model::<f64>(0.022, -0.35);
    let nv_base = jy_f
        .yoy_option_bachelier_vol(&nom_f, &real_f, 2.0, 3.0, 0.021, true)
        .unwrap();

    let cal_strike = |k_rate: f64| -> f64 {
        let q = [
            JyYoyOptionQuote {
                start: 0.0,
                end: 1.0,
                strike_rate: None,
                is_cap: true,
                quote: JyInflationOptionQuoteKind::BlackVol(0.0198),
            },
            JyYoyOptionQuote {
                start: 2.0,
                end: 3.0,
                strike_rate: Some(k_rate),
                is_cap: true,
                quote: JyInflationOptionQuoteKind::NormalVol(nv_base),
            },
        ];
        jy_f.calibrate_cpi_vols_from_yoy(&nom_f, &real_f, &q)
            .unwrap()
            .cpi_vols()[1]
    };
    let k0 = 0.021_f64;
    let h = 1e-5;
    let fd_k1 = (cal_strike(k0 + h) - cal_strike(k0 - h)) / (2.0 * h);
    let fd_k2 = (cal_strike(k0 + h) - 2.0 * cal_strike(k0) + cal_strike(k0 - h)) / (h * h);

    let nom_d2 = sample_nom_curve::<Dual2<1>>();
    let real_d2 = sample_real_curve::<Dual2<1>>();
    let jy_d2 = sample_jy_model::<Dual2<1>>(Dual2::from_f64(0.022), Dual2::from_f64(-0.35));
    let q_d2 = [
        JyYoyOptionQuote {
            start: 0.0,
            end: 1.0,
            strike_rate: None,
            is_cap: true,
            quote: JyInflationOptionQuoteKind::BlackVol(Dual2::from_f64(0.0198)),
        },
        JyYoyOptionQuote {
            start: 2.0,
            end: 3.0,
            strike_rate: Some(Dual2::variable(k0, 0)),
            is_cap: true,
            quote: JyInflationOptionQuoteKind::NormalVol(Dual2::from_f64(nv_base)),
        },
    ];
    let s1_d2 = jy_d2
        .calibrate_cpi_vols_from_yoy(&nom_d2, &real_d2, &q_d2)
        .unwrap()
        .cpi_vols()[1];
    assert!(
        (s1_d2.d1[0] - fd_k1).abs() < 1e-6,
        "coupled YoY IFT d1 wrt strike: {} vs {fd_k1}",
        s1_d2.d1[0]
    );
    assert!(
        (s1_d2.d2[0][0] - fd_k2).abs() < 5e-3 * fd_k2.abs().max(1.0),
        "coupled YoY IFT d2 wrt strike: {} vs {fd_k2}",
        s1_d2.d2[0][0]
    );

    // 2. Negative linear variance coefficient b_c < 0 with small true CPI vol 0 < sigma_true < -2*b_c/dt.
    let nom_ir = IrLgm1fParametrization::from_lgm_constant(0.02, 0.015).unwrap();
    let real_ir = IrLgm1fParametrization::from_lgm_constant(0.02, 0.012).unwrap();
    let jy_neg_bc = InfJyComponent::try_new(
        nom_ir,
        real_ir,
        100.0,
        vec![1.0],
        vec![0.012, 0.002],
        0.30,
        -0.55,
        0.55,
    )
    .unwrap();
    let px1 = jy_neg_bc
        .zciis_option_price(&nom_f, &real_f, 1.0, 0.02, 1.0, true)
        .unwrap();
    let px2 = jy_neg_bc
        .yoy_option_price(&nom_f, &real_f, 1.5, 2.5, 1.0, 0.02, 1.0, true)
        .unwrap();
    let recovered = jy_neg_bc
        .calibrate_cpi_vols_from_yoy(
            &nom_f,
            &real_f,
            &[
                JyYoyOptionQuote {
                    start: 0.0,
                    end: 1.0,
                    strike_rate: Some(0.02),
                    is_cap: true,
                    quote: JyInflationOptionQuoteKind::Price(px1),
                },
                JyYoyOptionQuote {
                    start: 1.5,
                    end: 2.5,
                    strike_rate: Some(0.02),
                    is_cap: true,
                    quote: JyInflationOptionQuoteKind::Price(px2),
                },
            ],
        )
        .unwrap();
    let repriced_px2 = recovered
        .yoy_option_price(&nom_f, &real_f, 1.5, 2.5, 1.0, 0.02, 1.0, true)
        .unwrap();
    assert!(
        (repriced_px2 - px2).abs() < 1e-12,
        "b_c < 0 coupled YoY calibration must reprice target quote: {repriced_px2} vs {px2}"
    );
    // Re-calibrating from the positive-vega branch root recovers that exact root to < 1e-11.
    let s_pos_branch = recovered.cpi_vols()[1];
    let recovered_again = jy_neg_bc
        .calibrate_cpi_vols_from_yoy(
            &nom_f,
            &real_f,
            &[
                JyYoyOptionQuote {
                    start: 0.0,
                    end: 1.0,
                    strike_rate: Some(0.02),
                    is_cap: true,
                    quote: JyInflationOptionQuoteKind::Price(px1),
                },
                JyYoyOptionQuote {
                    start: 1.5,
                    end: 2.5,
                    strike_rate: Some(0.02),
                    is_cap: true,
                    quote: JyInflationOptionQuoteKind::Price(repriced_px2),
                },
            ],
        )
        .unwrap();
    assert!((recovered_again.cpi_vols()[1] - s_pos_branch).abs() < 1e-11);

    // 3. Zero-IR-vol forward-starting YoY Black vol right derivative at sigma_cpi = 0.
    let z_ir =
        IrLgm1fParametrization::from_lgm_constant(Dual::<1>::zero(), Dual::<1>::zero()).unwrap();
    let jy_z = InfJyComponent::try_new(
        z_ir.clone(),
        z_ir,
        Dual::<1>::from_f64(100.0),
        vec![],
        vec![Dual::<1>::variable(0.0, 0)],
        Dual::<1>::zero(),
        Dual::<1>::zero(),
        Dual::<1>::zero(),
    )
    .unwrap();
    let bv = jy_z.yoy_option_black_vol(1.0, 4.0).unwrap();
    assert!((bv.d[0] - (3.0_f64 / 4.0).sqrt()).abs() < 1e-13);
}

#[test]
fn cirpp_qe_step_preserves_the_conditional_survival_bond_and_state_mean() {
    // Split at the softplus transition, and integrate independently over z.
    let rule = gauss_legendre(32);
    let tau = 0.25;
    for (sigma, start, hazard) in [
        (0.12, 0.5, 0.03),
        (0.36, 0.5, 0.03),
        (0.45, 0.5, 0.03),
        (0.45, 0., 0.001),
    ] {
        let model =
            CrCirppComponent::try_new(0.4, 0.02, sigma, 0.02, vec![1.], vec![(-hazard).exp()])
                .unwrap();
        let survival = model
            .survival_probability(start, start + tau, 0.02)
            .unwrap();
        let psi = sigma * sigma * (1. - (-0.8_f64 * tau).exp()) / (0.8 * 0.02);
        let mut cuts: Vec<f64> = (-10..=10).map(f64::from).collect();
        if psi > 1.2 {
            let z_star = ql_math::inv_norm_cdf_f64(1. - 2. / (1. + psi));
            cuts.extend([-0.04, -0.003, 0., 0.003, 0.04].map(|dz| z_star + dz));
            cuts.sort_by(f64::total_cmp);
        }
        let (mut y_mean, mut survival_mean) = (0., 0.);
        for ab in cuts.windows(2) {
            let half = (ab[1] - ab[0]) * 0.5;
            for (&u, &w) in rule.nodes().iter().zip(rule.weights()) {
                let z = ab[0] + (u + 1.) * half;
                let weight = half * w * (-z * z * 0.5).exp() / std::f64::consts::TAU.sqrt();
                let (y, intensity) = model.step(start, start + tau, 0.02, z).unwrap();
                assert!(
                    y >= 0. && intensity >= 0.,
                    "sigma={sigma}, z={z}, intensity={intensity}"
                );
                y_mean += y * weight;
                survival_mean += (-intensity).exp() * weight;
            }
        }
        assert!((y_mean - 0.02).abs() < 1e-13, "sigma={sigma}, y={y_mean}");
        assert!(
            (survival_mean - survival).abs() < 1e-13,
            "sigma={sigma}, {survival_mean} vs {survival}"
        );
    }
}

#[test]
fn cirpp_deterministic_step_reprices_the_curve_even_on_short_windows() {
    let model = CrCirppComponent::try_new(4., 0.01, 0., 0.25, vec![2.], vec![0.94]).unwrap();
    let (state, integral) = model.step(0., 2., model.y0(), 0.).unwrap();
    assert!((state - (0.01 + 0.24 * (-8_f64).exp())).abs() < 1e-15);
    assert!(((-integral).exp() - 0.94).abs() < 1e-15);
    let start = 1_f64;
    let end = start.next_up();
    let h = model.instantaneous_shift(start).unwrap();
    let interval = model.integrated_shift(start, end).unwrap();
    assert!((interval / (end - start) - h).abs() < 1e-14);
}

#[test]
fn cirpp_step_checks_output_and_rolls_back_an_overflowing_draw() {
    let _guard = TapeScope::guard_with_capacity(128);
    let c = TapeVar::from_f64;
    let model =
        CrCirppComponent::try_new(c(0.4), c(0.02), c(0.2), c(0.02), vec![1.], vec![c(0.97)])
            .unwrap();
    let z = TapeScope::with_active(|t| t.input(1e200));
    let before = TapeScope::with_active(|t| t.len());
    assert!(matches!(
        model.step(0., 1., model.y0(), z),
        Err(CrossAssetError::NonFiniteInput(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}

#[test]
fn cirpp_short_expiry_and_small_noise_keep_atm_cds_time_value() {
    // At par a one-payment CDS has absolute state derivative
    // D_mid * (LGD - s * accrual / 2) * Q(expiry) * B(expiry, payment).
    let dc = FlatForwardCurve::new(Date(0), 0.035);
    let (k, theta, y0) = (0.45_f64, 0.024, 0.02);
    for (t, sigma) in [(1., 1e-8), (1e-14, 0.14), (1e-16, 0.14)] {
        let model =
            CrCirppComponent::try_new(k, theta, sigma, y0, vec![2.], vec![(-0.04_f64).exp()])
                .unwrap();
        let mut cds = CdsContract {
            start_time: t,
            payment_times: &[t + 1.],
            accruals: &[1.],
            spread: 0.01,
            recovery_rate: 0.4,
            notional: 1.,
        };
        cds.spread = model.cds_fair_spread(&dc, &cds, 0., y0).unwrap();
        let g = (k * k + 2. * sigma * sigma).sqrt();
        let b = 2. / (2. * g / g.exp_m1() + k + g);
        let reach = -(-k * t).exp_m1();
        let variance = reach / k * (y0 * (-k * t).exp() + 0.5 * theta * reach);
        let derivative = (0.6 - cds.spread * 0.5) * (-0.035 * (t + 0.5) - 0.02 * t).exp() * b;
        let expected = derivative * sigma * (variance / std::f64::consts::TAU).sqrt();
        for payer in [true, false] {
            let got = model.cds_option_price(&dc, &cds, payer, true).unwrap();
            assert!(
                (got / expected - 1.).abs() < 5e-6,
                "T={t} sigma={sigma}: {got} vs {expected}"
            );
        }
    }
}

#[test]
fn jy_perfect_correlations_require_consistent_drivers_in_every_order() {
    let ir = IrLgm1fParametrization::from_lgm_constant(0.03, 0.01).unwrap();
    let model = |[a, b, c]: [f64; 3]| {
        InfJyComponent::constant_cpi_vol(ir.clone(), ir.clone(), 100., 0.02, a, b, c)
    };
    let permutations = |[a, b, c]: [f64; 3]| {
        [
            [a, b, c],
            [a, c, b],
            [b, a, c],
            [b, c, a],
            [c, a, b],
            [c, b, a],
        ]
    };
    for corr in [[0.5, 0.5, 1.], [0.5, -0.5, -1.], [-0.5; 3], [1.; 3]] {
        for p in permutations(corr) {
            assert!(model(p).is_ok(), "{p:?}");
        }
    }
    for corr in [[0.5, 0.5000001, 1.], [0.5, -0.5000001, -1.]] {
        for p in permutations(corr) {
            assert!(
                matches!(model(p), Err(CrossAssetError::NonPsdCorrelation)),
                "{p:?}"
            );
        }
    }
}

#[test]
fn cirpp_survival_validation_is_independent_of_probability_scale() {
    let curve = |times, survival| CrCirppComponent::try_new(0.5, 0.03, 0.1, 0.02, times, survival);
    assert!(curve(vec![1., 2.], vec![1e-16, 1e-15]).is_err());
    assert!(curve(vec![1.], vec![1_f64.next_up()]).is_err());
    assert!(curve(vec![0., 1.], vec![1_f64.next_down(), 0.95]).is_err());
    let flat = curve(vec![0., 1., 2.], vec![1., 1e-16, 1e-16]).unwrap();
    assert_eq!(flat.market_hazard_rate(1.5).unwrap(), 0.);
}

#[test]
fn cam_larger_matrices_reject_inconsistent_perfect_pairs() {
    let ir = IrLgm1fParametrization::from_lgm_constant(0.03, 0.01).unwrap();
    let fx = FxBsComponent::constant(1.1, 0.12).unwrap();
    let model = |r: f64, other: f64| {
        let mut corr = CrossAssetModel::identity_correlation(5);
        for (i, j, c) in [(0, 4, r), (0, 2, 0.5), (4, 2, other)] {
            corr[i][j] = c;
            corr[j][i] = c;
        }
        CrossAssetModel::try_ir_fx(vec![ir.clone(); 3], vec![fx.clone(); 2], corr)
    };
    for r in [-1., 1.] {
        assert!(model(r, r * 0.5).is_ok());
        assert!(matches!(
            model(r, r * 0.5000001),
            Err(CrossAssetError::NonPsdCorrelation)
        ));
        assert!(model(r * 1_f64.next_up(), r * 0.5).is_err());
    }
}

#[test]
fn jy_keeps_discount_and_strike_growth_before_subtraction() {
    type D = Dual2<1>;
    let c = D::from_value;
    let rate = D::variable(1e-18, 0);
    let z = IrLgm1fParametrization::from_lgm_constant(c(0.), c(0.)).unwrap();
    let jy = InfJyComponent::constant_cpi_vol(z.clone(), z, c(100.), c(0.), c(0.), c(0.), c(0.))
        .unwrap();
    let nominal = FlatForwardCurve::new(Date(0), rate);
    let real = FlatForwardCurve::new(Date(0), c(0.));
    let check = |x: D, v: f64, d: f64, dd: f64| {
        assert!(
            (x.val - v).abs() < 2e-31
                && (x.d1[0] - d).abs() < 1e-13
                && (x.d2[0][0] - dd).abs() < 1e-13,
            "{x:?}"
        );
    };
    check(
        jy.zciis_fair_rate(&nominal, &real, 0., 2., [c(0.); 3])
            .unwrap(),
        1e-18,
        1.,
        1.,
    );
    for price in [
        jy.zciis_npv(&nominal, &real, 0., 2., c(0.), c(1.), true, [c(0.); 3])
            .unwrap(),
        jy.zciis_option_price(&nominal, &real, 2., c(0.), c(1.), true)
            .unwrap(),
    ] {
        check(price, 2e-18, 2., -4.);
    }
    for price in [
        jy.yoy_swaplet_npv(
            &nominal,
            &real,
            0.,
            1.,
            2.,
            1.,
            c(0.),
            c(1.),
            true,
            [c(0.); 2],
        )
        .unwrap(),
        jy.yoy_option_price(&nominal, &real, 1., 2., 1., c(0.), c(1.), true)
            .unwrap(),
    ] {
        check(price, 1e-18, 1., -3.);
    }
    check(
        jy.zciis_option_price(&real, &real, 2., rate, c(1.), false)
            .unwrap(),
        2e-18,
        2.,
        2.,
    );
    check(
        jy.yoy_option_price(&real, &real, 1., 2., 1., rate, c(1.), false)
            .unwrap(),
        1e-18,
        1.,
        0.,
    );
}

#[test]
fn jy_yoy_prefixing_rate_exposure_survives_nearly_identical_rates() {
    type D = Dual2<1>;
    let c = D::from_value;
    let h = |s| IrLgm1fParametrization::from_lgm_constant(c(0.), s).unwrap();
    let tiny = D::variable(0.010_000_000_001, 0);
    let jy =
        InfJyComponent::constant_cpi_vol(h(c(0.01)), h(tiny), c(100.), c(0.), c(1.), c(0.), c(0.))
            .unwrap();
    // Before S, the rate spread contributes a constant (T-S) times
    // the volatility difference. After S the loading declines to zero.
    let actual = jy.yoy_option_variance(1., 2.).unwrap();
    let d = tiny - c(0.01);
    let expected = d * d * (4. / 3.);
    for (x, y) in [
        (actual.val, expected.val),
        (actual.d1[0], expected.d1[0]),
        (actual.d2[0][0], expected.d2[0][0]),
    ] {
        assert!((x / y - 1.).abs() < 1e-5, "{x} vs {y}");
    }
}

#[test]
fn cirpp_short_cds_uses_forward_hazard_and_includes_front_end_protection() {
    type D = Dual2<1>;
    let c = D::from_value;
    let rate = D::variable(0.02, 0);
    let cr = CrCirppComponent::try_new(
        c(1.),
        c(0.02),
        c(0.),
        c(0.02),
        vec![1.],
        vec![(-rate).exp()],
    )
    .unwrap();
    let f = FlatForwardCurve::new(Date(0), c(0.));
    for (s, t) in [
        (0., 1e-16),
        (1., 1f64.next_up()),
        (3., 3f64.next_up()),
        (10., 10f64.next_up()),
    ] {
        let term = CdsContract {
            start_time: s,
            payment_times: &[t],
            accruals: &[t - s],
            notional: c(1e16),
            recovery_rate: c(0.4),
            spread: c(0.),
        };
        let out = cr.cds_valuation(&f, &term, 0., c(0.02), true).unwrap();
        let pv = (-rate * s).exp() * (-rate * (t - s)).exp_m1() * (-0.6e16);
        for (x, y) in [
            (out.npv.val, pv.val),
            (out.npv.d1[0], pv.d1[0]),
            (out.npv.d2[0][0], pv.d2[0][0]),
        ] {
            assert!((x - y).abs() < 1e-13 * (1. + y.abs()), "{s} {x} vs {y}");
        }
        assert!((out.fair_spread.val - 0.012).abs() < 1e-14);
    }
    let term = CdsContract {
        start_time: 1e-16,
        payment_times: &[1.],
        accruals: &[1.],
        notional: c(1e16),
        recovery_rate: c(0.4),
        spread: c(0.1),
    };
    let fep = cr.cds_option_price(&f, &term, true, false).unwrap();
    assert!((fep.val - 0.012).abs() < 1e-15);
}

#[test]
fn jy_and_credit_checked_outputs_restore_tape_on_range_failure() {
    let _guard = TapeScope::guard_with_hessian();
    let c = TapeVar::from_f64;
    let z = IrLgm1fParametrization::from_lgm_constant(c(0.), c(0.)).unwrap();
    let jy = InfJyComponent::constant_cpi_vol(z.clone(), z, c(100.), c(0.), c(0.), c(0.), c(0.))
        .unwrap();
    let f = FlatForwardCurve::new(Date(0), c(0.));
    let cr =
        CrCirppComponent::try_new(c(1.), c(0.02), c(0.), c(0.02), vec![1.], vec![c(0.99)]).unwrap();
    let value = TapeScope::with_active(|t| t.input(1e200));
    let count = || TapeScope::with_active(|t| t.len());
    let before = count();
    assert!(
        jy.forward_cpi(&f, &f, 0., 1., [c(0.), c(0.), value])
            .is_err()
    );
    assert_eq!(count(), before);
    assert!(
        jy.zciis_npv(&f, &f, 0., 1., value, value, true, [c(0.); 3])
            .is_err()
    );
    assert_eq!(count(), before);
    assert!(
        jy.yoy_swaplet_npv(&f, &f, 0., 1., 2., 1., value, value, true, [c(0.); 2])
            .is_err()
    );
    assert_eq!(count(), before);
    let term = CdsContract {
        start_time: 0.,
        payment_times: &[1.],
        accruals: &[1.],
        notional: value,
        recovery_rate: c(0.4),
        spread: value,
    };
    assert!(cr.cds_valuation(&f, &term, 0., c(0.02), true).is_err());
    assert_eq!(count(), before);
}

#[test]
fn projected_curves_preserve_the_selected_carry_and_check_state_indices() {
    let z = IrLgm1fParametrization::from_lgm_constant(0., 0.).unwrap();
    let model = CrossAssetModel::try_ir_fx(
        vec![z; 3],
        vec![FxBsComponent::constant(1., 0.).unwrap(); 2],
        CrossAssetModel::identity_correlation(5),
    )
    .unwrap();
    let mut projected = ProjectedCrossAssetModel::try_new(
        &model,
        &CrossAssetProjectionSpec {
            currencies: vec![2],
            ..Default::default()
        },
    )
    .unwrap();
    let [a, b, c] = [1e-18, 0.02, -1e-18].map(|r| FlatForwardCurve::new(Date(0), r));
    let curves = [&a, &b, &c];
    let full = CrossAssetStepPropagator::new(&model, &curves, &[0., 1.]).unwrap();
    let sub = projected.step_propagator(&curves, &[0., 1.]).unwrap();
    let (mean, cov) = full.terminal_mean_and_covariance();
    let selected = projected.project_mean_and_covariance(&mean, &cov).unwrap();
    assert_eq!(selected.0[2], 2e-18);
    assert_eq!(sub.terminal_mean_and_covariance(), selected);
    projected.state_embedding_map[0] = usize::MAX;
    assert!(projected.project_state(&mean).is_err());
    assert!(projected.project_mean_and_covariance(&mean, &cov).is_err());
    projected.currency_indices[0] = usize::MAX;
    assert!(projected.step_propagator(&curves, &[0., 1.]).is_err());
}

#[test]
fn jy_quote_round_trip_preserves_tiny_carry_and_coupled_volatility_risk() {
    type D = Dual2<2>;
    let c = D::from_value;
    let flat = FlatForwardCurve::new(Date(0), c(0.));
    for unit in [1e-18, 1e-14, 0.02] {
        let sigma = D::variable(0., 0).exp() * unit;
        let rate = D::variable(0., 1).exp() * (0.5 * unit);
        let nominal = FlatForwardCurve::new(Date(0), rate);
        let strike = c(0.125 * unit);
        let check = |m: InfJyComponent<D>| {
            let v = m.sigma_cpi(0.) / unit;
            // Relative CPI volatility and carry were seeded independently.
            for x in [
                v.val - 1.,
                v.d1[0] - 1.,
                v.d1[1],
                v.d2[0][0] - 1.,
                v.d2[0][1],
                v.d2[1][1],
            ] {
                assert!(x.abs() < 5e-12, "scale {unit} residual {x} on {v:?}");
            }
        };
        for a in [0., 0.01] {
            // Identical rate loadings cancel in the variance. In the second
            // case, the pre-fixing real rate gives a 0.005 σ convexity shift.
            let ir = IrLgm1fParametrization::from_lgm_constant(c(0.), c(a)).unwrap();
            let jy = InfJyComponent::constant_cpi_vol(
                ir.clone(),
                ir,
                c(100.),
                sigma,
                c(1.),
                c(0.5),
                c(0.5),
            )
            .unwrap();
            for cap in [true, false] {
                let px = jy
                    .zciis_option_price(&nominal, &flat, 2., strike, c(1.), cap)
                    .unwrap();
                check(
                    jy.calibrate_cpi_vols_from_zciis(
                        &nominal,
                        &flat,
                        &[JyZciisOptionQuote {
                            maturity: 2.,
                            strike_rate: Some(strike),
                            is_cap: cap,
                            quote: JyInflationOptionQuoteKind::Price(px),
                        }],
                    )
                    .unwrap(),
                );
                let px = jy
                    .yoy_option_price(&nominal, &flat, 1., 2., 1., strike, c(1.), cap)
                    .unwrap();
                let nv = jy
                    .yoy_option_bachelier_vol(&nominal, &flat, 1., 2., strike, cap)
                    .unwrap();
                for quote in [
                    JyInflationOptionQuoteKind::Price(px),
                    JyInflationOptionQuoteKind::NormalVol(nv),
                ] {
                    check(
                        jy.calibrate_cpi_vols_from_yoy(
                            &nominal,
                            &flat,
                            &[JyYoyOptionQuote {
                                start: 1.,
                                end: 2.,
                                strike_rate: Some(strike),
                                is_cap: cap,
                                quote,
                            }],
                        )
                        .unwrap(),
                    );
                }
            }
        }
    }
}

#[test]
fn cirpp_survival_keeps_its_forward_after_unshifted_bond_underflow() {
    let model =
        CrCirppComponent::try_new(0.4, 10., 0.1, 10., vec![101.], vec![(-3.03f64).exp()]).unwrap();
    let q = model.survival_probability(100., 101., 10.).unwrap();
    // Direct 90-digit evaluation of the ratio of the two unshifted CIR bonds.
    assert!((q - 0.732_045_919_250_440_9).abs() < 3e-15);
}
