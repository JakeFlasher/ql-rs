use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_instruments::OptionType;
use ql_levy::{
    BlackScholesLevy, CgmyProcess, FactorLevyProcess2D, GridInterpolation, HurdZhouFftConfig,
    HurdZhouQuadConfig, KouJumpDiffusion, LevyComponent, LevyModel, MertonJumpDiffusion,
    MultiAssetFactorLevy, SpreadOptionSpec, VarianceGamma, complex_ln_gamma,
    hurd_zhou_log_payoff_transform, hurd_zhou_payoff_transform, kirk_spread_approximation,
    margrabe_black_scholes_price, price_exchange_levy_margrabe, price_spread_hurd_zhou,
    price_spread_hurd_zhou_fft_grid, try_implied_correlation_spread, try_implied_spread_vol,
};
use ql_vol::{TwoAssetIntegration, TwoAssetLaw, TwoAssetModel};
use std::f64::consts::{PI, TAU};

#[test]
fn small_jumps_preserve_signed_factor_loadings_and_raw_drift() {
    let m = MertonJumpDiffusion {
        sigma: 0.1,
        lambda_j: 1e28,
        mu_j: 1e-15,
        delta_j: 0.,
    };
    let factor = KouJumpDiffusion {
        sigma: 0.1,
        lambda_j: 5e27,
        p_up: 1.,
        eta1: 1e15,
        eta2: 1e15,
    };
    let model = MultiAssetFactorLevy::new(
        vec![factor],
        vec![vec![1.], vec![-0.5]],
        vec![m, m],
        0.03,
        vec![0.01, 0.015],
    )
    .unwrap();
    let pair = model.pair_view(0, 1).unwrap();
    let raw = 0.03 - 0.01 + m.martingale_compensator() - factor.char_exponent_shifted(0., 1.).0;
    assert_eq!(model.risk_neutral_drift(0).unwrap(), raw);
    assert_eq!(pair.risk_neutral_drifts().unwrap()[0], raw);
    // Independent variances are 0.02 and the common factor adds 0.02 a_i².
    for (i, c) in pair.marginal_cumulants(1.).unwrap().iter().enumerate() {
        let expected = [0., 0.0025][i];
        assert!((c.c1 - expected).abs() < 1e-14, "{c:?}");
        assert!((model.marginal_cumulants(i, 1.).unwrap().c1 - expected).abs() < 1e-14);
    }
    for (re, im) in [
        model
            .joint_char_exponent(&[0.6, -1.2], &[0., 0.], 1.)
            .unwrap(),
        pair.joint_char_exponent(0.6, -1.2, 0., 0., 1.).unwrap(),
    ] {
        assert!((re + 0.0324).abs() < 1e-14);
        assert!((im + 0.003).abs() < 1e-14, "{im}");
    }
}

/// Deterministic SplitMix64 PRNG for reproducible Monte Carlo benchmarks.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_uniform(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    fn next_normal_pair(&mut self) -> (f64, f64) {
        let u1 = self.next_uniform();
        let u2 = self.next_uniform();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = TAU * u2;
        (r * theta.cos(), r * theta.sin())
    }

    fn next_poisson(&mut self, mean: f64) -> usize {
        if mean <= 0.0 {
            return 0;
        }
        let l = (-mean).exp();
        let mut k = 0usize;
        let mut p = 1.0;
        loop {
            p *= self.next_uniform();
            if p <= l {
                return k;
            }
            k += 1;
        }
    }

    /// Marsaglia–Tsang exact Gamma(shape, scale) sampler.
    fn next_gamma(&mut self, shape: f64, scale: f64) -> f64 {
        if shape < 1.0 {
            let u = self.next_uniform();
            return self.next_gamma(shape + 1.0, scale) * u.powf(1.0 / shape);
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let (x, _) = self.next_normal_pair();
            let v = 1.0 + c * x;
            if v <= 0.0 {
                continue;
            }
            let v3 = v * v * v;
            let u = self.next_uniform();
            if u < 1.0 - 0.0331 * (x * x) * (x * x) {
                return d * v3 * scale;
            }
            if u.ln() < 0.5 * x * x + d * (1.0 - v3 + v3.ln()) {
                return d * v3 * scale;
            }
        }
    }
}

/// Independent exact bivariate lognormal spread call pricer via conditional Black–Scholes
/// integrated over $Z_2 \sim \mathcal{N}(0, 1)$ on $[-10, 10]$ with composite 16-pt Gauss–Legendre.
#[allow(clippy::too_many_arguments)]
fn exact_gaussian_spread_conditional_bs(
    spec: &SpreadOptionSpec<f64>,
    sigma1: f64,
    sigma2: f64,
    rho: f64,
    r: f64,
    q1: f64,
    q2: f64,
) -> f64 {
    const GL8_X: [f64; 8] = [
        0.095_012_509_837_637_44,
        0.281_603_550_779_258_9,
        0.458_016_777_657_227_4,
        0.617_876_244_402_643_8,
        0.755_404_408_355_003,
        0.865_631_202_387_831_8,
        0.944_575_023_073_232_6,
        0.989_400_934_991_649_9,
    ];
    const GL8_W: [f64; 8] = [
        0.189_450_610_455_068_47,
        0.182_603_415_044_923_6,
        0.169_156_519_395_002_56,
        0.149_595_988_816_576_82,
        0.124_628_971_255_533_95,
        0.095_158_511_682_492_9,
        0.062_253_523_938_647_78,
        0.027_152_459_411_754_058,
    ];
    let t = spec.expiry;
    let f1 = spec.weight1 * spec.spot1 * ((r - q1) * t).exp();
    let f2 = spec.weight2 * spec.spot2 * ((r - q2) * t).exp();
    let s1 = sigma1 * t.sqrt();
    let s2 = sigma2 * t.sqrt();
    let cond_vol = s1 * (1.0 - rho * rho).sqrt();
    let df = (-r * t).exp();

    let panels = 16usize;
    let z_lo = -10.0;
    let z_hi = 10.0;
    let dz = (z_hi - z_lo) / panels as f64;
    let mut expected_call = 0.0;
    for p in 0..panels {
        let a = z_lo + p as f64 * dz;
        let mid = a + 0.5 * dz;
        let half = 0.5 * dz;
        for (&xn, &wn) in GL8_X.iter().zip(&GL8_W) {
            for sgn in [-1.0, 1.0] {
                let z2 = mid + sgn * half * xn;
                let pdf = (-0.5 * z2 * z2).exp() / TAU.sqrt();
                let s2_t = f2 * (-0.5 * s2 * s2 + s2 * z2).exp();
                let k_eff = s2_t + spec.strike;
                let f1_cond = f1 * (rho * s1 * z2 - 0.5 * rho * rho * s1 * s1).exp();
                let d1 = (f1_cond / k_eff).ln() / cond_vol + 0.5 * cond_vol;
                let d2 = d1 - cond_vol;
                let cond_call = f1_cond * d1.norm_cdf() - k_eff * d2.norm_cdf();
                expected_call += half * wn * pdf * cond_call;
            }
        }
    }
    let call = df * expected_call;
    if spec.option_type.is_call() {
        call
    } else {
        call - spec.weight1 * spec.spot1 * (-q1 * t).exp()
            + spec.weight2 * spec.spot2 * (-q2 * t).exp()
            + spec.strike * df
    }
}

#[test]
fn complex_ln_gamma_identities_and_ad_parity() {
    // Integer factorials and half-integer exact values across both half-planes.
    let (lg1_r, lg1_i) = complex_ln_gamma(1.0, 0.0).unwrap();
    assert!(lg1_r.abs() < 1e-14 && lg1_i.abs() < 1e-14);
    let (lg5_r, lg5_i) = complex_ln_gamma(5.0, 0.0).unwrap();
    assert!((lg5_r - 24.0_f64.ln()).abs() < 1e-13 && lg5_i.abs() < 1e-14);
    let (lgh_r, lgh_i) = complex_ln_gamma(0.5, 0.0).unwrap();
    assert!((lgh_r - 0.5 * PI.ln()).abs() < 1e-14 && lgh_i.abs() < 1e-14);

    // Recurrence Gamma(z + 1) = z * Gamma(z) across right half-plane, reflection region, and huge Im(z).
    for &(re, im) in &[
        (1.7, 0.8),
        (3.25, -4.5),
        (0.25, 0.0),
        (0.2, 0.7),
        (0.2, -1.5),
        (0.15, 12.0),
        (0.15, -12.0),
        (-0.35, 3.5),
        (-1.4, -250.0),
        (0.3, 300.0),
    ] {
        let (r0, i0) = complex_ln_gamma(re, im).unwrap();
        let (r1, i1) = complex_ln_gamma(re + 1.0, im).unwrap();
        // Compare exp(lg(z+1) - lg(z)) against z directly (modulo 2*pi*i).
        let dr = r1 - r0;
        let di = i1 - i0;
        let qr = dr.exp() * di.cos();
        let qi = dr.exp() * di.sin();
        let err = (qr - re).hypot(qi - im);
        assert!(
            err < 1e-11 * (1.0 + re.hypot(im)),
            "Gamma recurrence failed at ({re}, {im}): err={err:.3e}"
        );
    }

    // AD parity (Dual, Dual2, TapeVar) in both Re(z) >= 0.5 and reflected Re(z) < 0.5 (including |Im| > 2).
    let h = 1e-5;
    let h2 = 1e-4;
    for &(x0, y0) in &[(1.6, 1.2), (0.25, 0.9), (0.2, 4.5), (-0.3, -3.2)] {
        let x = Dual2::<2>::variable(x0, 0);
        let y = Dual2::<2>::variable(y0, 1);
        let (gr, gi) = complex_ln_gamma(x, y).unwrap();

        let (pr_xp, pi_xp) = complex_ln_gamma(x0 + h, y0).unwrap();
        let (pr_xm, pi_xm) = complex_ln_gamma(x0 - h, y0).unwrap();
        let (pr_yp, pi_yp) = complex_ln_gamma(x0, y0 + h).unwrap();
        let (pr_ym, pi_ym) = complex_ln_gamma(x0, y0 - h).unwrap();
        let (pr_x2p, pi_x2p) = complex_ln_gamma(x0 + h2, y0).unwrap();
        let (pr_x2m, pi_x2m) = complex_ln_gamma(x0 - h2, y0).unwrap();
        let (pr_0, pi_0) = complex_ln_gamma(x0, y0).unwrap();

        let fd_rx = (pr_xp - pr_xm) / (2.0 * h);
        let fd_ry = (pr_yp - pr_ym) / (2.0 * h);
        let fd_ix = (pi_xp - pi_xm) / (2.0 * h);
        let fd_iy = (pi_yp - pi_ym) / (2.0 * h);
        let fd_rxx = (pr_x2p - 2.0 * pr_0 + pr_x2m) / (h2 * h2);
        let fd_ixx = (pi_x2p - 2.0 * pi_0 + pi_x2m) / (h2 * h2);

        assert!((gr.d1[0] - fd_rx).abs() < 1e-8);
        assert!((gr.d1[1] - fd_ry).abs() < 1e-8);
        assert!((gi.d1[0] - fd_ix).abs() < 1e-8);
        assert!((gi.d1[1] - fd_iy).abs() < 1e-8);
        // Cauchy-Riemann holomorphicity and harmonicity (Laplace equation).
        assert!((gr.d1[0] - gi.d1[1]).abs() < 1e-13);
        assert!((gr.d1[1] + gi.d1[0]).abs() < 1e-13);
        assert!((gr.d2[0][0] + gr.d2[1][1]).abs() < 1e-12);
        assert!((gi.d2[0][0] + gi.d2[1][1]).abs() < 1e-12);
        assert!((gr.d2[0][0] - fd_rxx).abs() < 1e-6);
        assert!((gi.d2[0][0] - fd_ixx).abs() < 1e-6);

        // Reverse-mode TapeVar check.
        let _guard = TapeScope::guard_with_capacity(1024);
        let xt = TapeScope::with_active(|t| t.input(x0));
        let yt = TapeScope::with_active(|t| t.input(y0));
        let (rt, _) = complex_ln_gamma(xt, yt).unwrap();
        let adj = TapeScope::gradient_from(rt);
        assert!((adj.gradient(xt) - gr.d1[0]).abs() < 1e-12);
        assert!((adj.gradient(yt) - gr.d1[1]).abs() < 1e-12);
    }

    // Poles rejected cleanly.
    for pole in [0.0, -1.0, -2.0, -5.0] {
        assert!(complex_ln_gamma(pole, 0.0).is_err());
    }
    // Hurd-Zhou transform AD sanity check.
    let (pr, pi) = hurd_zhou_payoff_transform(
        Dual::<1>::variable(1.2, 0),
        Dual::<1>::from_value(-0.7),
        Dual::<1>::from_value(-3.0),
        Dual::<1>::from_value(1.0),
    )
    .unwrap();
    let (pr_p, pi_p) = hurd_zhou_payoff_transform(1.2 + h, -0.7, -3.0, 1.0).unwrap();
    let (pr_m, pi_m) = hurd_zhou_payoff_transform(1.2 - h, -0.7, -3.0, 1.0).unwrap();
    assert!((pr.d[0] - (pr_p - pr_m) / (2.0 * h)).abs() < 1e-9);
    assert!((pi.d[0] - (pi_p - pi_m) / (2.0 * h)).abs() < 1e-9);
}

#[test]
fn multivariate_factor_levy_martingale_cumulants_and_correlation() {
    let r = 0.04;
    let q = vec![0.01, 0.02, 0.015];
    let t = 0.75;

    let z_vg: LevyComponent<f64> = VarianceGamma {
        sigma: 0.18,
        nu: 0.22,
        theta: -0.10,
    }
    .into();
    let z_merton: LevyComponent<f64> = MertonJumpDiffusion {
        sigma: 0.14,
        lambda_j: 0.45,
        mu_j: -0.06,
        delta_j: 0.12,
    }
    .into();
    let y0: LevyComponent<f64> = KouJumpDiffusion {
        sigma: 0.12,
        lambda_j: 0.30,
        p_up: 0.35,
        eta1: 7.0,
        eta2: 8.0,
    }
    .into();
    let y1: LevyComponent<f64> = CgmyProcess {
        sigma: 0.08,
        c: 0.40,
        g: 6.5,
        m: 9.5,
        y: 0.7,
    }
    .into();
    let y2: LevyComponent<f64> = BlackScholesLevy { sigma: 0.15 }.into();

    // Include a negative loading to verify negative correlation and signed moment strips.
    let loadings = vec![vec![0.8, 0.5], vec![0.6, -0.4], vec![-0.5, 0.7]];
    let multi = MultiAssetFactorLevy::new(
        vec![z_vg, z_merton],
        loadings,
        vec![y0, y1, y2],
        r,
        q.clone(),
    )
    .unwrap();

    // Exact martingale property for every marginal: Phi_T(-i e_j) = exp((r - q_j) T).
    for j in 0..3 {
        let mut eps = vec![0.0; 3];
        eps[j] = -1.0;
        let (re, im) = multi.joint_char_function(&[0.0; 3], &eps, t).unwrap();
        let target = ((r - q[j]) * t).exp();
        assert!(
            (re - target).abs() < 1e-13 && im.abs() < 1e-14,
            "martingale failed for asset {j}: got ({re}, {im}) vs {target}"
        );
    }

    // Verify covariance matrix and marginal cumulants against finite differences of ln Phi_T.
    let cov_mat = multi.covariance_matrix(t).unwrap();
    let h = 2e-3;
    for i in 0..3 {
        let mc = multi.marginal_cumulants(i, t).unwrap();
        let mut up = vec![0.0; 3];
        let mut um = vec![0.0; 3];
        up[i] = h;
        um[i] = -h;
        let (rp, ip) = multi.joint_char_exponent(&up, &[0.0; 3], t).unwrap();
        let (rm, im) = multi.joint_char_exponent(&um, &[0.0; 3], t).unwrap();
        let num_c1 = (ip - im) / (2.0 * h);
        let num_c2 = -(rp + rm) / (h * h);
        assert!((mc.c1 - num_c1).abs() < 1e-7);
        assert!((mc.c2 - num_c2).abs() < 1e-7);
        assert!((cov_mat[i][i] - mc.c2).abs() < 1e-14);
    }

    // Cross-covariance via mixed second derivative of -Re(ln Phi_T).
    let (rpp, _) = multi
        .joint_char_exponent(&[h, 0.0, h], &[0.0; 3], t)
        .unwrap();
    let (rpm, _) = multi
        .joint_char_exponent(&[h, 0.0, -h], &[0.0; 3], t)
        .unwrap();
    let (rmp, _) = multi
        .joint_char_exponent(&[-h, 0.0, h], &[0.0; 3], t)
        .unwrap();
    let (rmm, _) = multi
        .joint_char_exponent(&[-h, 0.0, -h], &[0.0; 3], t)
        .unwrap();
    let num_cov02 = -(rpp - rpm - rmp + rmm) / (4.0 * h * h);
    assert!((cov_mat[0][2] - num_cov02).abs() < 1e-8);

    // pair_view(0, 2) must match MultiAssetFactorLevy exactly.
    let pair = multi.pair_view(0, 2).unwrap();
    let (s11, s12, s22) = pair.covariance(t).unwrap();
    assert!((s11 - cov_mat[0][0]).abs() < 1e-14);
    assert!((s12 - cov_mat[0][2]).abs() < 1e-14);
    assert!((s22 - cov_mat[2][2]).abs() < 1e-14);
    assert!((pair.correlation().unwrap() - multi.correlation(0, 2).unwrap()).abs() < 1e-14);

    // Direct 2D martingale test Phi_T(-i, 0) and Phi_T(0, -i).
    let (m1r, m1i) = pair.joint_char_function(0.0, 0.0, -1.0, 0.0, t).unwrap();
    let (m2r, m2i) = pair.joint_char_function(0.0, 0.0, 0.0, -1.0, t).unwrap();
    assert!((m1r - ((r - q[0]) * t).exp()).abs() < 1e-13 && m1i.abs() < 1e-14);
    assert!((m2r - ((r - q[2]) * t).exp()).abs() < 1e-13 && m2i.abs() < 1e-14);
}

#[test]
fn near_perfect_gaussian_hedge_preserves_atm_price_and_greeks() {
    type D = Dual2<2>;
    let c = D::from_value;
    let s1 = D::variable(50.0, 1);
    let (s2, w1, w2) = (c(200.0), c(2.0), c(0.5));
    let (zero, one) = (c(0.0), c(1.0));
    for (gap, t) in [
        (2.0_f64.powi(-31), 1.),
        (-2.0_f64.powi(-40), 1.),
        (1e-15, 2.),
    ] {
        let sig1 = c(0.25);
        let sig2 = D::variable(0.25 + gap, 0);
        let gap = sig2.val - sig1.val;
        let expiry = c(t);
        let bs =
            FactorLevyProcess2D::bivariate_black_scholes(sig1, sig2, one, zero, [zero; 2]).unwrap();
        let factor = FactorLevyProcess2D::single_factor(
            BlackScholesLevy { sigma: one },
            [-sig1, -sig2],
            [BlackScholesLevy { sigma: zero }; 2],
            zero,
            [zero; 2],
        )
        .unwrap();
        assert_eq!(bs.spread_diff_variance(expiry).unwrap().val, gap * gap * t);
        for kind in [OptionType::Call, OptionType::Put] {
            let spec = SpreadOptionSpec {
                spot1: s1,
                spot2: s2,
                weight1: w1,
                weight2: w2,
                strike: zero,
                expiry,
                option_type: kind,
            };
            for price in [
                price_exchange_levy_margrabe(&bs, s1, s2, w1, w2, expiry, kind).unwrap(),
                price_exchange_levy_margrabe(&factor, s1, s2, w1, w2, expiry, kind).unwrap(),
                margrabe_black_scholes_price(
                    s1, s2, w1, w2, sig1, sig2, one, zero, zero, expiry, kind,
                )
                .unwrap(),
                kirk_spread_approximation(&spec, sig1, sig2, one, zero, zero, zero).unwrap(),
            ] {
                // Equal weighted forwards of 100. At these gaps the cubic term is below roundoff.
                let sd = gap.abs() * t.sqrt();
                let d_sd = gap.signum() * t.sqrt();
                let phi = 1.0 / TAU.sqrt();
                let sign = if kind.is_call() { 1.0 } else { -1.0 };
                assert!((price.val / sd - 100.0 * phi).abs() < 1e-12);
                assert!((price.d1[0] - d_sd * 100.0 * phi).abs() < 1e-12);
                assert!((price.d1[1] - (sign + sd * phi)).abs() < 1e-14);
                assert!((price.d2[0][0] / sd + 25.0 * t * phi).abs() < 1e-12);
                assert!((price.d2[1][1] * sd - 0.04 * phi).abs() < 1e-14);
                assert!((price.d2[0][1] - d_sd * phi).abs() < 1e-14);
            }
        }
    }

    let rho = 1.0_f64.next_down();
    let bs = FactorLevyProcess2D::bivariate_black_scholes(0.2, 0.2, rho, 0.0, [0.0; 2]).unwrap();
    assert_eq!(
        bs.spread_diff_variance(1.0).unwrap(),
        0.2 * 0.2 * 2.0 * (1.0 - rho)
    );
}

#[test]
fn kirk_at_zero_strike_matches_margrabe_and_preserves_strike_greeks() {
    type D = Dual2<2>;
    let c = D::from_value;
    let (zero, one) = (c(0.), c(1.));
    let (s1, s2) = (D::variable(49., 0), c(49.));
    for kind in [OptionType::Call, OptionType::Put] {
        let mut spec = SpreadOptionSpec {
            spot1: s1,
            spot2: s2,
            weight1: one,
            weight2: one,
            strike: zero,
            expiry: one,
            option_type: kind,
        };
        // 49 * (1 / 49) rounds below one even though the strike is exactly zero.
        for sigma in [0.2, 0.2_f64.next_up(), 0.2_f64.next_down()] {
            let sig2 = D::variable(sigma, 1);
            let kirk =
                kirk_spread_approximation(&spec, c(0.2), sig2, one, zero, zero, zero).unwrap();
            let exact = margrabe_black_scholes_price(
                s1,
                s2,
                one,
                one,
                c(0.2),
                sig2,
                one,
                zero,
                zero,
                one,
                kind,
            )
            .unwrap();
            assert_eq!(kirk.val, exact.val);
            assert_eq!(kirk.d1, exact.d1);
            assert_eq!(kirk.d2, exact.d2);
        }

        // A live correlation still differentiates the full variance at rho=1.
        let sigma2 = 0.125;
        let v = 0.25 - sigma2;
        let phi = (v * 0.5).norm_pdf();
        let rho = D::variable(1., 1);
        let correlated =
            kirk_spread_approximation(&spec, c(0.25), c(sigma2), rho, zero, zero, zero).unwrap();
        assert!((correlated.d1[1] + s2.val * phi * 0.25).abs() < 1e-14);
        assert!((correlated.d2[1][1] + s2.val * phi * (0.5 + v / 64.)).abs() < 1e-13);

        // At fixed rho=1 and sigma1>sigma2 the effective vol is sigma1 - sigma2 F/(F+K).
        spec.strike = D::variable(0., 1);
        let price =
            kirk_spread_approximation(&spec, c(0.25), c(sigma2), one, zero, zero, zero).unwrap();
        let sign = if kind.is_call() { -1. } else { 1. };
        let first = sign * (sign * v * 0.5).norm_cdf() + sigma2 * phi;
        let second = phi / s2.val * (1. / v - sigma2 - 0.25 * v * sigma2 * sigma2);
        assert!((price.d1[1] - first).abs() < 1e-14);
        assert!((price.d2[1][1] - second).abs() < 1e-14);

        // For equal forwards and unit vols at rho=1, sd=K/(F+K). As K tends
        // to zero the call is K * (phi(1) - Phi(-1)), even below one ulp of F.
        spec.strike = D::variable(1e-16, 1);
        let tiny = kirk_spread_approximation(&spec, one, one, one, zero, zero, zero).unwrap();
        let slope =
            1.0_f64.norm_pdf() - (-1.0_f64).norm_cdf() + if kind.is_call() { 0.0 } else { 1.0 };
        assert!((tiny.val / spec.strike.val - slope).abs() < 1e-14);
        assert!((tiny.d1[1] - slope).abs() < 1e-14);
    }
}

#[test]
fn margrabe_keeps_vg_skew_sensitivity_at_zero_nu() {
    let c = Dual2::<1>::from_value;
    let (zero, one, spot) = (c(0.0), c(1.0), c(100.0));
    let sigma = 0.2;
    let price = |theta: f64| {
        let vg = VarianceGamma {
            sigma: zero,
            theta: c(theta),
            nu: Dual2::variable(0.0, 0),
        };
        let model = FactorLevyProcess2D::single_factor(
            vg,
            [one, zero],
            [
                BlackScholesLevy { sigma: c(sigma) },
                BlackScholesLevy { sigma: zero },
            ],
            zero,
            [zero; 2],
        )
        .unwrap();
        price_exchange_levy_margrabe(&model, spot, spot, one, one, one, OptionType::Call).unwrap()
    };
    // At nu=0, c4 is O(nu^3), but c3 = 2 theta^3 nu^2. The odd part of
    // the ATM price Hessian is theta^3 F phi(sigma/2) / sigma.
    let theta = 0.3;
    let (p, m) = (price(theta), price(-theta));
    let vega = 100.0 * (sigma * 0.5).norm_pdf();
    assert!((p.d1[0] - vega * theta * theta / (2.0 * sigma)).abs() < 1e-11);
    let skew = (p.d2[0][0] - m.d2[0][0]) * 0.5;
    assert!((skew - vega * theta.powi(3) / sigma).abs() < 1e-10);
}

#[test]
fn gaussian_limit_margrabe_exact_benchmark_kirk_and_parity() {
    let r = 0.04;
    let q1 = 0.015;
    let q2 = 0.025;
    let t = 1.0;
    let cfg = HurdZhouQuadConfig::default();

    // 1. Exact Margrabe closed-form agreement at K = 0 (< 1e-11).
    for &(s1, s2, w1, w2, sig1, sig2, rho) in &[
        (100.0, 95.0, 1.0, 1.0, 0.22, 0.28, 0.65),
        (110.0, 100.0, 1.2, 1.0, 0.30, 0.20, -0.45),
        (85.0, 90.0, 1.0, 0.9, 0.15, 0.18, 0.0),
        (100.0, 100.0, 1.0, 1.0, 0.25, 0.25, 0.92),
    ] {
        let model =
            FactorLevyProcess2D::bivariate_black_scholes(sig1, sig2, rho, r, [q1, q2]).unwrap();
        for kind in [OptionType::Call, OptionType::Put] {
            let levy_ex = price_exchange_levy_margrabe(&model, s1, s2, w1, w2, t, kind).unwrap();
            let exact =
                margrabe_black_scholes_price(s1, s2, w1, w2, sig1, sig2, rho, q1, q2, t, kind)
                    .unwrap();
            assert!(
                (levy_ex - exact).abs() < 1e-11,
                "Margrabe mismatch (rho={rho}, {kind:?}): levy={levy_ex}, exact={exact}"
            );
        }
    }

    // 2. K > 0 exact bivariate normal conditional-BS & TwoAssetLaw benchmark (< 1e-8) + Kirk + parity (< 1e-12).
    for &(s1, s2, w1, w2, k, sig1, sig2, rho) in &[
        (100.0, 96.0, 1.0, 1.0, 4.0, 0.20, 0.24, 0.50),
        (105.0, 98.0, 1.1, 1.0, 8.0, 0.28, 0.22, -0.40),
        (100.0, 100.0, 1.0, 1.0, 2.5, 0.25, 0.25, 0.85),
        (95.0, 90.0, 1.0, 1.0, 12.0, 0.18, 0.22, 0.0),
    ] {
        let model =
            FactorLevyProcess2D::bivariate_black_scholes(sig1, sig2, rho, r, [q1, q2]).unwrap();
        let spec_c = SpreadOptionSpec {
            spot1: s1,
            spot2: s2,
            weight1: w1,
            weight2: w2,
            strike: k,
            expiry: t,
            option_type: OptionType::Call,
        };
        let spec_p = SpreadOptionSpec {
            option_type: OptionType::Put,
            ..spec_c
        };
        let hz_call = price_spread_hurd_zhou(&model, &spec_c, &cfg).unwrap();
        let hz_put = price_spread_hurd_zhou(&model, &spec_p, &cfg).unwrap();
        let exact_call = exact_gaussian_spread_conditional_bs(&spec_c, sig1, sig2, rho, r, q1, q2);
        let exact_put = exact_gaussian_spread_conditional_bs(&spec_p, sig1, sig2, rho, r, q1, q2);

        assert!(
            (hz_call - exact_call).abs() < 1e-10,
            "Gaussian HZ call err={} (rho={rho}, K={k})",
            (hz_call - exact_call).abs()
        );
        assert!(
            (hz_put - exact_put).abs() < 1e-10,
            "Gaussian HZ put err={} (rho={rho}, K={k})",
            (hz_put - exact_put).abs()
        );

        // Cross-check against ql-vol TwoAssetLaw exact shifter.
        let law = TwoAssetLaw {
            means: [s1 * ((r - q1) * t).exp(), s2 * ((r - q2) * t).exp()],
            annual_vols: [sig1, sig2],
            weights: [w1, -w2],
            spread: 0.0,
            expiry: t,
            correlation: rho,
            model: TwoAssetModel::ShiftedLognormal { shifts: [0.0, 0.0] },
        };
        let two_asset_call = law
            .price(k, true, false, TwoAssetIntegration::default())
            .unwrap()
            .option_rate
            * (-r * t).exp();
        assert!(
            (hz_call - two_asset_call).abs() < 1e-9,
            "HZ vs TwoAssetLaw mismatch: {} vs {}",
            hz_call,
            two_asset_call
        );

        // Kirk approximation sanity proximity check.
        let kirk = kirk_spread_approximation(&spec_c, sig1, sig2, rho, r, q1, q2).unwrap();
        assert!(
            (kirk - hz_call).abs() < 0.05 * hz_call.max(1.0),
            "Kirk={kirk}, HZ={hz_call}"
        );

        // Spread put-call parity (< 1e-12).
        let parity = hz_call
            - hz_put
            - (w1 * s1 * (-q1 * t).exp() - w2 * s2 * (-q2 * t).exp() - k * (-r * t).exp());
        assert!(parity.abs() < 1e-12, "put-call parity error = {parity:.3e}");
    }

    // Zero expiry and zero variance limits.
    let zero_model =
        FactorLevyProcess2D::bivariate_black_scholes(0.0, 0.0, 0.0, r, [q1, q2]).unwrap();
    let spec_t0 = SpreadOptionSpec {
        spot1: 110.0,
        spot2: 95.0,
        weight1: 1.0,
        weight2: 1.0,
        strike: 5.0,
        expiry: 0.0,
        option_type: OptionType::Call,
    };
    assert!((price_spread_hurd_zhou(&zero_model, &spec_t0, &cfg).unwrap() - 10.0).abs() < 1e-14);
    let spec_zero_var = SpreadOptionSpec {
        expiry: 1.0,
        ..spec_t0
    };
    let expected_det = (110.0 * (-q1).exp() - 95.0 * (-q2).exp() - 5.0 * (-r).exp()).max(0.0);
    assert!(
        (price_spread_hurd_zhou(&zero_model, &spec_zero_var, &cfg).unwrap() - expected_det).abs()
            < 1e-13
    );
}

#[test]
fn non_gaussian_factor_models_gl_vs_fft_martingale_and_margrabe_limit() {
    let r = 0.03;
    let divs = [0.01, 0.015];
    let t = 1.0;

    let vg_model = FactorLevyProcess2D::single_factor(
        LevyComponent::from(VarianceGamma {
            sigma: 0.18,
            nu: 0.20,
            theta: -0.08,
        }),
        [0.85, 0.70],
        [
            LevyComponent::from(VarianceGamma {
                sigma: 0.12,
                nu: 0.15,
                theta: -0.04,
            }),
            LevyComponent::from(VarianceGamma {
                sigma: 0.14,
                nu: 0.18,
                theta: -0.05,
            }),
        ],
        r,
        divs,
    )
    .unwrap();

    let merton_model = FactorLevyProcess2D::single_factor(
        LevyComponent::from(MertonJumpDiffusion {
            sigma: 0.16,
            lambda_j: 0.50,
            mu_j: -0.07,
            delta_j: 0.14,
        }),
        [0.90, 0.65],
        [
            LevyComponent::from(MertonJumpDiffusion {
                sigma: 0.12,
                lambda_j: 0.25,
                mu_j: -0.04,
                delta_j: 0.10,
            }),
            LevyComponent::from(MertonJumpDiffusion {
                sigma: 0.13,
                lambda_j: 0.30,
                mu_j: -0.05,
                delta_j: 0.11,
            }),
        ],
        r,
        divs,
    )
    .unwrap();

    let kou_model = FactorLevyProcess2D::single_factor(
        LevyComponent::from(KouJumpDiffusion {
            sigma: 0.15,
            lambda_j: 0.40,
            p_up: 0.40,
            eta1: 7.0,
            eta2: 8.0,
        }),
        [0.80, 0.70],
        [
            LevyComponent::from(KouJumpDiffusion {
                sigma: 0.12,
                lambda_j: 0.20,
                p_up: 0.45,
                eta1: 8.0,
                eta2: 9.0,
            }),
            LevyComponent::from(KouJumpDiffusion {
                sigma: 0.13,
                lambda_j: 0.25,
                p_up: 0.35,
                eta1: 7.5,
                eta2: 8.5,
            }),
        ],
        r,
        divs,
    )
    .unwrap();

    let cgmy_model = FactorLevyProcess2D::single_factor(
        LevyComponent::from(CgmyProcess {
            sigma: 0.10,
            c: 0.45,
            g: 7.0,
            m: 10.0,
            y: 0.65,
        }),
        [0.85, 0.70],
        [
            LevyComponent::from(CgmyProcess {
                sigma: 0.10,
                c: 0.25,
                g: 7.5,
                m: 10.5,
                y: 0.55,
            }),
            LevyComponent::from(CgmyProcess {
                sigma: 0.11,
                c: 0.30,
                g: 7.0,
                m: 10.0,
                y: 0.60,
            }),
        ],
        r,
        divs,
    )
    .unwrap();

    let quad_cfg = HurdZhouQuadConfig::default();
    // Standard radix-2 2D FFT (dx = None) centered on exact log-spot-ratio node, AND
    // decoupled 2D fractional FFT (dx = Some(0.008)) for off-grid bicubic interpolation parity (< 1e-6).
    let fft_frft_cfg = HurdZhouFftConfig {
        eps1: -3.0,
        eps2: 1.0,
        fft_power_of_two: 9, // N = 512
        u_max: 64.0,
        center_x: [3.0, 3.0],
        dx: Some(0.006),
    };

    for (name, model) in [
        ("VG", &vg_model),
        ("Merton", &merton_model),
        ("Kou", &kou_model),
        ("CGMY", &cgmy_model),
    ] {
        // 1. Exact martingale test Phi_T(-i, 0) = exp((r-q1)T) and Phi_T(0, -i) = exp((r-q2)T).
        let (m1r, m1i) = model.joint_char_function(0.0, 0.0, -1.0, 0.0, t).unwrap();
        let (m2r, m2i) = model.joint_char_function(0.0, 0.0, 0.0, -1.0, t).unwrap();
        assert!(
            (m1r - ((r - divs[0]) * t).exp()).abs() < 1e-13 && m1i.abs() < 1e-14,
            "{name} asset 1 martingale failed"
        );
        assert!(
            (m2r - ((r - divs[1]) * t).exp()).abs() < 1e-13 && m2i.abs() < 1e-14,
            "{name} asset 2 martingale failed"
        );

        // 2a. Pure radix-2 2D FFT (dx = None) exact grid-node parity (< 1e-6).
        let std_spec = SpreadOptionSpec {
            spot1: 100.0,
            spot2: 96.0,
            weight1: 1.0,
            weight2: 1.0,
            strike: 5.0,
            expiry: t,
            option_type: OptionType::Call,
        };
        let std_fft_cfg = HurdZhouFftConfig {
            eps1: -3.0,
            eps2: 1.0,
            fft_power_of_two: 9,
            u_max: 64.0,
            center_x: [(100.0_f64 / 5.0).ln(), (96.0_f64 / 5.0).ln()],
            dx: None,
        };
        let std_grid = price_spread_hurd_zhou_fft_grid(model, t, &std_fft_cfg).unwrap();
        let std_fft_price = std_grid
            .price_spread(&std_spec, GridInterpolation::Bicubic)
            .unwrap();
        let std_gl_price = price_spread_hurd_zhou(model, &std_spec, &quad_cfg).unwrap();
        assert!(
            (std_gl_price - std_fft_price).abs() < 1e-6,
            "{name} standard radix-2 2D-FFT parity mismatch: gl={std_gl_price}, fft={std_fft_price}, diff={:.3e}",
            (std_gl_price - std_fft_price).abs()
        );

        // 2b. Single 2D-FFT grid evaluated off-grid across multiple strikes/spots/put-call (< 1e-6).
        let fft_grid = price_spread_hurd_zhou_fft_grid(model, t, &fft_frft_cfg).unwrap();
        for &(s1, s2, k, kind) in &[
            (100.0, 96.0, 5.0, OptionType::Call),
            (105.0, 100.0, 8.0, OptionType::Put),
            (98.0, 102.0, 4.0, OptionType::Call),
        ] {
            let spec = SpreadOptionSpec {
                spot1: s1,
                spot2: s2,
                weight1: 1.0,
                weight2: 1.0,
                strike: k,
                expiry: t,
                option_type: kind,
            };
            let gl_price = price_spread_hurd_zhou(model, &spec, &quad_cfg).unwrap();
            let fft_bicubic = fft_grid
                .price_spread(&spec, GridInterpolation::Bicubic)
                .unwrap();
            let fft_bilinear = fft_grid
                .price_spread(&spec, GridInterpolation::Bilinear)
                .unwrap();
            assert!(
                (gl_price - fft_bicubic).abs() < 1e-6,
                "{name} GL vs FFT-bicubic mismatch ({kind:?}, K={k}): gl={gl_price}, fft={fft_bicubic}, diff={:.3e}",
                (gl_price - fft_bicubic).abs()
            );
            assert!(
                (gl_price - fft_bilinear).abs() < 5e-3,
                "{name} GL vs FFT-bilinear sanity failed: diff={:.3e}",
                (gl_price - fft_bilinear).abs()
            );
        }

        // 2c. Non-Gaussian spread put-call parity (< 1e-12).
        let call_spec = SpreadOptionSpec {
            spot1: 100.0,
            spot2: 96.0,
            weight1: 1.0,
            weight2: 1.0,
            strike: 5.0,
            expiry: t,
            option_type: OptionType::Call,
        };
        let put_spec = SpreadOptionSpec {
            option_type: OptionType::Put,
            ..call_spec
        };
        let c_ng = price_spread_hurd_zhou(model, &call_spec, &quad_cfg).unwrap();
        let p_ng = price_spread_hurd_zhou(model, &put_spec, &quad_cfg).unwrap();
        let parity_ng = c_ng
            - p_ng
            - (100.0 * (-divs[0] * t).exp() - 96.0 * (-divs[1] * t).exp() - 5.0 * (-r * t).exp());
        assert!(
            parity_ng.abs() < 1e-12,
            "{name} spread put-call parity error = {parity_ng:.3e}"
        );

        // 3. Exact K -> 0+ limit: lim_{K -> 0+} V_HZ(K) = V_Margrabe.
        let margrabe =
            price_exchange_levy_margrabe(model, 102.0, 98.0, 1.0, 1.0, t, OptionType::Call)
                .unwrap();
        // Use lighter damping eps = (-2.0, 0.5) so K^{1+eps1+eps2} = K^{-0.5} stays mild for tiny K.
        let limit_cfg = HurdZhouQuadConfig {
            eps1: -2.0,
            eps2: 0.5,
            min_panels: 6,
            max_panels: 40,
            tail_tol: 1e-14,
        };
        let mut prev_gap = f64::INFINITY;
        for k_small in [1.0, 0.1, 0.01] {
            let spec = SpreadOptionSpec {
                spot1: 102.0,
                spot2: 98.0,
                weight1: 1.0,
                weight2: 1.0,
                strike: k_small,
                expiry: t,
                option_type: OptionType::Call,
            };
            let hz = price_spread_hurd_zhou(model, &spec, &limit_cfg).unwrap();
            let gap = margrabe - hz;
            // Call price is strictly decreasing in K, bounded by 0 < V(0) - V(K) <= K * e^{-rT}.
            assert!(
                gap > 0.0 && gap <= k_small * (-r * t).exp() + 1e-7,
                "{name} K={k_small} gap={gap:.6e} outside (0, K e^-rT]"
            );
            assert!(gap < prev_gap, "{name} gap not decreasing as K -> 0+");
            prev_gap = gap;
        }
        assert!(
            prev_gap < 0.01,
            "{name} limit gap at K=0.01 too large: {prev_gap}"
        );
    }
}

#[test]
fn non_gaussian_bivariate_monte_carlo_crosscheck() {
    let r = 0.03;
    let divs = [0.01, 0.02];
    let t = 1.0;
    let s1 = 100.0;
    let s2 = 96.0;
    let k = 5.0;
    let df = (-r * t).exp();
    let cfg = HurdZhouQuadConfig::default();

    // --- 1. Bivariate Factor Merton Jump-Diffusion MC (400,000 paths) ---
    let z_m = MertonJumpDiffusion {
        sigma: 0.16,
        lambda_j: 0.60,
        mu_j: -0.08,
        delta_j: 0.15,
    };
    let y1_m = MertonJumpDiffusion {
        sigma: 0.12,
        lambda_j: 0.30,
        mu_j: -0.05,
        delta_j: 0.10,
    };
    let y2_m = MertonJumpDiffusion {
        sigma: 0.14,
        lambda_j: 0.35,
        mu_j: -0.04,
        delta_j: 0.12,
    };
    let a1 = 0.90;
    let a2 = 0.70;
    let merton_2d =
        FactorLevyProcess2D::single_factor(z_m, [a1, a2], [y1_m, y2_m], r, divs).unwrap();
    let [mu1, mu2] = merton_2d.risk_neutral_drifts().unwrap();

    let spec = SpreadOptionSpec {
        spot1: s1,
        spot2: s2,
        weight1: 1.0,
        weight2: 1.0,
        strike: k,
        expiry: t,
        option_type: OptionType::Call,
    };
    let hz_merton = price_spread_hurd_zhou(&merton_2d, &spec, &cfg).unwrap();
    let ex_merton =
        price_exchange_levy_margrabe(&merton_2d, s1, s2, 1.0, 1.0, t, OptionType::Call).unwrap();

    let mut rng = SplitMix64(0x2026_1217_0001);
    let n_paths = 400_000usize;
    let mut sum_sp = 0.0;
    let mut sum_sp2 = 0.0;
    let mut sum_ex = 0.0;
    let mut sum_ex2 = 0.0;
    let sample_merton = |rng: &mut SplitMix64, m: MertonJumpDiffusion<f64>| -> f64 {
        let (g, _) = rng.next_normal_pair();
        let mut x = m.sigma * t.sqrt() * g;
        let nj = rng.next_poisson(m.lambda_j * t);
        for _ in 0..nj {
            let (zj, _) = rng.next_normal_pair();
            x += m.mu_j + m.delta_j * zj;
        }
        x
    };
    for _ in 0..n_paths {
        let z = sample_merton(&mut rng, z_m);
        let y1 = sample_merton(&mut rng, y1_m);
        let y2 = sample_merton(&mut rng, y2_m);
        let s1_t = s1 * (mu1 * t + a1 * z + y1).exp();
        let s2_t = s2 * (mu2 * t + a2 * z + y2).exp();
        let pay_sp = df * (s1_t - s2_t - k).max(0.0);
        let pay_ex = df * (s1_t - s2_t).max(0.0);
        sum_sp += pay_sp;
        sum_sp2 += pay_sp * pay_sp;
        sum_ex += pay_ex;
        sum_ex2 += pay_ex * pay_ex;
    }
    let mean_sp = sum_sp / n_paths as f64;
    let se_sp = ((sum_sp2 / n_paths as f64 - mean_sp * mean_sp) / n_paths as f64).sqrt();
    let mean_ex = sum_ex / n_paths as f64;
    let se_ex = ((sum_ex2 / n_paths as f64 - mean_ex * mean_ex) / n_paths as f64).sqrt();
    assert!(
        (hz_merton - mean_sp).abs() < 3.5 * se_sp,
        "Merton spread HZ={hz_merton:.6} vs MC={mean_sp:.6} (SE={se_sp:.6})"
    );
    assert!(
        (ex_merton - mean_ex).abs() < 3.5 * se_ex,
        "Merton exchange={ex_merton:.6} vs MC={mean_ex:.6} (SE={se_ex:.6})"
    );

    // --- 2. Bivariate Factor Variance Gamma MC (400,000 paths) ---
    let z_vg = VarianceGamma {
        sigma: 0.20,
        nu: 0.25,
        theta: -0.10,
    };
    let y1_vg = VarianceGamma {
        sigma: 0.14,
        nu: 0.20,
        theta: -0.05,
    };
    let y2_vg = VarianceGamma {
        sigma: 0.15,
        nu: 0.20,
        theta: -0.06,
    };
    let vg_2d =
        FactorLevyProcess2D::single_factor(z_vg, [0.85, 0.65], [y1_vg, y2_vg], r, divs).unwrap();
    let [mu1_vg, mu2_vg] = vg_2d.risk_neutral_drifts().unwrap();
    let hz_vg = price_spread_hurd_zhou(&vg_2d, &spec, &cfg).unwrap();
    let ex_vg =
        price_exchange_levy_margrabe(&vg_2d, s1, s2, 1.0, 1.0, t, OptionType::Call).unwrap();

    let mut rng_vg = SplitMix64(0x2026_1217_0002);
    let mut sum_vg_sp = 0.0;
    let mut sum_vg_sp2 = 0.0;
    let mut sum_vg_ex = 0.0;
    let mut sum_vg_ex2 = 0.0;
    let sample_vg = |rng: &mut SplitMix64, m: VarianceGamma<f64>| -> f64 {
        let g = rng.next_gamma(t / m.nu, m.nu);
        let (n, _) = rng.next_normal_pair();
        m.theta * g + m.sigma * g.sqrt() * n
    };
    for _ in 0..n_paths {
        let z = sample_vg(&mut rng_vg, z_vg);
        let y1 = sample_vg(&mut rng_vg, y1_vg);
        let y2 = sample_vg(&mut rng_vg, y2_vg);
        let s1_t = s1 * (mu1_vg * t + 0.85 * z + y1).exp();
        let s2_t = s2 * (mu2_vg * t + 0.65 * z + y2).exp();
        let pay_sp = df * (s1_t - s2_t - k).max(0.0);
        let pay_ex = df * (s1_t - s2_t).max(0.0);
        sum_vg_sp += pay_sp;
        sum_vg_sp2 += pay_sp * pay_sp;
        sum_vg_ex += pay_ex;
        sum_vg_ex2 += pay_ex * pay_ex;
    }
    let mean_vg_sp = sum_vg_sp / n_paths as f64;
    let se_vg_sp =
        ((sum_vg_sp2 / n_paths as f64 - mean_vg_sp * mean_vg_sp) / n_paths as f64).sqrt();
    let mean_vg_ex = sum_vg_ex / n_paths as f64;
    let se_vg_ex =
        ((sum_vg_ex2 / n_paths as f64 - mean_vg_ex * mean_vg_ex) / n_paths as f64).sqrt();
    assert!(
        (hz_vg - mean_vg_sp).abs() < 3.5 * se_vg_sp,
        "VG spread HZ={hz_vg:.6} vs MC={mean_vg_sp:.6} (SE={se_vg_sp:.6})"
    );
    assert!(
        (ex_vg - mean_vg_ex).abs() < 3.5 * se_vg_ex,
        "VG exchange={ex_vg:.6} vs MC={mean_vg_ex:.6} (SE={se_vg_ex:.6})"
    );
}

#[test]
fn invalid_contour_strip_violations_and_tape_rollback() {
    let guard = TapeScope::guard_with_capacity(8192);
    let s1 = TapeScope::with_active(|t| t.input(100.0));
    let s2 = TapeScope::with_active(|t| t.input(95.0));
    let w1 = TapeScope::with_active(|t| t.input(1.0));
    let w2 = TapeScope::with_active(|t| t.input(1.0));
    let k = TapeScope::with_active(|t| t.input(5.0));
    let r = TapeScope::with_active(|t| t.input(0.03));
    let q1 = TapeScope::with_active(|t| t.input(0.01));
    let q2 = TapeScope::with_active(|t| t.input(0.01));
    let expiry = TapeScope::with_active(|t| t.input(1.0));
    let sig1 = TapeScope::with_active(|t| t.input(0.20));
    let sig2 = TapeScope::with_active(|t| t.input(0.22));
    let rho = TapeScope::with_active(|t| t.input(0.50));

    let bs_model =
        FactorLevyProcess2D::bivariate_black_scholes(sig1, sig2, rho, r, [q1, q2]).unwrap();
    let valid_spec = SpreadOptionSpec {
        spot1: s1,
        spot2: s2,
        weight1: w1,
        weight2: w2,
        strike: k,
        expiry,
        option_type: OptionType::Call,
    };

    // Tight Kou idiosyncratic: eta1 = 2.5 => beta1 = -eps1 = 3.0 violates strip!
    let tight_idio_kou = FactorLevyProcess2D::single_factor(
        LevyComponent::from(BlackScholesLevy { sigma: sig1 }),
        [TapeVar::from_f64(0.5), TapeVar::from_f64(0.5)],
        [
            LevyComponent::from(KouJumpDiffusion {
                sigma: sig1,
                lambda_j: TapeVar::from_f64(0.3),
                p_up: TapeVar::from_f64(0.4),
                eta1: TapeVar::from_f64(2.5),
                eta2: TapeVar::from_f64(5.0),
            }),
            LevyComponent::from(BlackScholesLevy { sigma: sig2 }),
        ],
        r,
        [q1, q2],
    )
    .unwrap();

    // Tight CGMY factor: M = 2.2 with loading A1 = 1.0, A2 = 0.0 => beta_Z = 3.0 violates factor strip!
    let tight_factor_cgmy = FactorLevyProcess2D::single_factor(
        LevyComponent::from(CgmyProcess {
            sigma: sig1,
            c: TapeVar::from_f64(0.4),
            g: TapeVar::from_f64(4.0),
            m: TapeVar::from_f64(2.2),
            y: TapeVar::from_f64(0.6),
        }),
        [TapeVar::from_f64(1.0), TapeVar::from_f64(0.0)],
        [
            LevyComponent::from(BlackScholesLevy { sigma: sig1 }),
            LevyComponent::from(BlackScholesLevy { sigma: sig2 }),
        ],
        r,
        [q1, q2],
    )
    .unwrap();

    let multi = MultiAssetFactorLevy::new(
        vec![BlackScholesLevy { sigma: sig1 }],
        vec![vec![w1], vec![w2]],
        vec![BlackScholesLevy { sigma: sig2 }; 2],
        r,
        vec![q1, q2],
    )
    .unwrap();
    let snap = TapeScope::with_active(|t| t.len());
    assert!(multi.pair_view(0, 0).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);

    // 1. Invalid damping contours: eps2 <= 0 and eps1 + eps2 >= -1.
    for (e1, e2) in [(-2.0, 0.0), (-2.0, -0.5), (-1.5, 0.5), (-1.2, 0.3)] {
        let bad_quad = HurdZhouQuadConfig {
            eps1: e1,
            eps2: e2,
            ..HurdZhouQuadConfig::default()
        };
        assert!(price_spread_hurd_zhou(&bs_model, &valid_spec, &bad_quad).is_err());
        assert_eq!(TapeScope::with_active(|t| t.len()), snap);

        let bad_fft = HurdZhouFftConfig {
            eps1: e1,
            eps2: e2,
            ..HurdZhouFftConfig::default()
        };
        assert!(price_spread_hurd_zhou_fft_grid(&bs_model, expiry, &bad_fft).is_err());
        assert_eq!(TapeScope::with_active(|t| t.len()), snap);

        assert!(
            hurd_zhou_log_payoff_transform(
                TapeVar::from_f64(1.0),
                TapeVar::from_f64(1.0),
                TapeVar::from_f64(e1),
                TapeVar::from_f64(e2),
            )
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), snap);
    }

    // 2. Idiosyncratic and factor strip violations rejected cleanly with zero leaked ops.
    let default_quad = HurdZhouQuadConfig::default(); // eps = (-3.0, 1.0)
    assert!(price_spread_hurd_zhou(&tight_idio_kou, &valid_spec, &default_quad).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);
    assert!(price_spread_hurd_zhou(&tight_factor_cgmy, &valid_spec, &default_quad).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);
    assert!(
        price_spread_hurd_zhou_fft_grid(&tight_factor_cgmy, expiry, &HurdZhouFftConfig::default())
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);

    // Tight contour (-1.8, 0.3) IS admissible for both tight_idio_kou (beta1=1.8 < 2.5) and tight_factor_cgmy (1.8 < 2.2)!
    let admissible_quad = HurdZhouQuadConfig {
        eps1: -1.8,
        eps2: 0.3,
        ..HurdZhouQuadConfig::default()
    };
    assert!(tight_idio_kou.validate_strip(-1.8, 0.3).is_ok());
    assert!(tight_factor_cgmy.validate_strip(-1.8, 0.3).is_ok());
    assert!(price_spread_hurd_zhou(&tight_idio_kou, &valid_spec, &admissible_quad).is_ok());

    let snap2 = TapeScope::with_active(|t| t.len());

    // 3. Invalid contract inputs and out-of-stencil FFT lookup rollback.
    let bad_strike_spec = SpreadOptionSpec {
        strike: TapeVar::from_f64(0.0),
        ..valid_spec
    };
    assert!(price_spread_hurd_zhou(&bs_model, &bad_strike_spec, &default_quad).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), snap2);

    assert!(
        price_exchange_levy_margrabe(
            &bs_model,
            s1,
            s2,
            w1,
            w2,
            TapeVar::from_f64(-0.1),
            OptionType::Call
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), snap2);

    // 4. Out-of-bounds implied correlation and implied spread vol rollback.
    assert!(
        try_implied_correlation_spread(
            TapeVar::from_f64(1e-6),
            &valid_spec,
            sig1,
            sig2,
            r,
            q1,
            q2,
            &default_quad,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), snap2);
    assert!(
        try_implied_correlation_spread(
            TapeVar::from_f64(500.0),
            &valid_spec,
            sig1,
            sig2,
            r,
            q1,
            q2,
            &default_quad,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), snap2);
    assert!(
        try_implied_spread_vol(
            TapeVar::from_f64(1e-6),
            &valid_spec,
            rho,
            r,
            q1,
            q2,
            &default_quad,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), snap2);

    // Out-of-stencil FFT lookup rollback check.
    let small_fft = price_spread_hurd_zhou_fft_grid(
        &bs_model,
        expiry,
        &HurdZhouFftConfig {
            fft_power_of_two: 5,
            u_max: 20.0,
            center_x: [0.0, 0.0],
            dx: Some(0.05),
            ..HurdZhouFftConfig::default()
        },
    )
    .unwrap();
    let snap_fft = TapeScope::with_active(|t| t.len());
    assert!(
        small_fft
            .price_spread(&valid_spec, GridInterpolation::Bicubic)
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), snap_fft);

    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }

    // 5. Non-finite forward AD lane rejection.
    let mut bad_s1 = Dual::<1>::variable(100.0, 0);
    bad_s1.d[0] = f64::NAN;
    let bs_d = FactorLevyProcess2D::bivariate_black_scholes(
        Dual::<1>::from_value(0.2),
        Dual::<1>::from_value(0.2),
        Dual::<1>::from_value(0.5),
        Dual::<1>::from_value(0.03),
        [Dual::<1>::from_value(0.01); 2],
    )
    .unwrap();
    let bad_spec_d = SpreadOptionSpec {
        spot1: bad_s1,
        spot2: Dual::<1>::from_value(95.0),
        weight1: Dual::<1>::from_value(1.0),
        weight2: Dual::<1>::from_value(1.0),
        strike: Dual::<1>::from_value(5.0),
        expiry: Dual::<1>::from_value(1.0),
        option_type: OptionType::Call,
    };
    assert!(price_spread_hurd_zhou(&bs_d, &bad_spec_d, &default_quad).is_err());
    assert!(
        price_exchange_levy_margrabe(
            &bs_d,
            bad_s1,
            Dual::<1>::from_value(95.0),
            Dual::<1>::from_value(1.0),
            Dual::<1>::from_value(1.0),
            Dual::<1>::from_value(1.0),
            OptionType::Call,
        )
        .is_err()
    );
}

#[test]
fn ad_sensitivities_dual_dual2_tapevar_parity_vs_fd() {
    // 5-parameter bivariate factor Merton model:
    // lane 0: S1, lane 1: S2, lane 2: factor loading A1, lane 3: factor jump intensity lambda_Z, lane 4: factor loading A2.
    let p0 = [102.0, 96.0, 0.85, 0.45, 0.65];
    let cfg = HurdZhouQuadConfig::default();

    let eval_merton = |p: [f64; 5]| -> f64 {
        let z = MertonJumpDiffusion {
            sigma: 0.16,
            lambda_j: p[3],
            mu_j: -0.07,
            delta_j: 0.14,
        };
        let y1 = MertonJumpDiffusion {
            sigma: 0.12,
            lambda_j: 0.25,
            mu_j: -0.04,
            delta_j: 0.10,
        };
        let y2 = MertonJumpDiffusion {
            sigma: 0.13,
            lambda_j: 0.30,
            mu_j: -0.05,
            delta_j: 0.11,
        };
        let model =
            FactorLevyProcess2D::single_factor(z, [p[2], p[4]], [y1, y2], 0.03, [0.01, 0.015])
                .unwrap();
        let spec = SpreadOptionSpec {
            spot1: p[0],
            spot2: p[1],
            weight1: 1.0,
            weight2: 1.0,
            strike: 5.0,
            expiry: 1.0,
            option_type: OptionType::Call,
        };
        price_spread_hurd_zhou(&model, &spec, &cfg).unwrap()
    };

    // Dual2<5> full gradient & Hessian (including spot gammas & cross-gamma!).
    let v_d2 = {
        let s1 = Dual2::<5>::variable(p0[0], 0);
        let s2 = Dual2::<5>::variable(p0[1], 1);
        let a1 = Dual2::<5>::variable(p0[2], 2);
        let lam = Dual2::<5>::variable(p0[3], 3);
        let a2 = Dual2::<5>::variable(p0[4], 4);
        let z = MertonJumpDiffusion {
            sigma: Dual2::from_value(0.16),
            lambda_j: lam,
            mu_j: Dual2::from_value(-0.07),
            delta_j: Dual2::from_value(0.14),
        };
        let y1 = MertonJumpDiffusion {
            sigma: Dual2::from_value(0.12),
            lambda_j: Dual2::from_value(0.25),
            mu_j: Dual2::from_value(-0.04),
            delta_j: Dual2::from_value(0.10),
        };
        let y2 = MertonJumpDiffusion {
            sigma: Dual2::from_value(0.13),
            lambda_j: Dual2::from_value(0.30),
            mu_j: Dual2::from_value(-0.05),
            delta_j: Dual2::from_value(0.11),
        };
        let model = FactorLevyProcess2D::single_factor(
            z,
            [a1, a2],
            [y1, y2],
            Dual2::from_value(0.03),
            [Dual2::from_value(0.01), Dual2::from_value(0.015)],
        )
        .unwrap();
        let spec = SpreadOptionSpec {
            spot1: s1,
            spot2: s2,
            weight1: Dual2::from_value(1.0),
            weight2: Dual2::from_value(1.0),
            strike: Dual2::from_value(5.0),
            expiry: Dual2::from_value(1.0),
            option_type: OptionType::Call,
        };
        price_spread_hurd_zhou(&model, &spec, &cfg).unwrap()
    };

    let base = eval_merton(p0);
    assert!((v_d2.val - base).abs() < 1e-13);

    // Check first derivatives and diagonal second derivatives against central FD.
    let steps = [1e-3, 1e-3, 1e-4, 1e-4, 1e-4];
    for i in 0..5 {
        let h = steps[i];
        let mut pp = p0;
        let mut pm = p0;
        pp[i] += h;
        pm[i] -= h;
        let vp = eval_merton(pp);
        let vm = eval_merton(pm);
        let fd1 = (vp - vm) / (2.0 * h);
        let fd2 = (vp - 2.0 * base + vm) / (h * h);
        assert!(
            (v_d2.d1[i] - fd1).abs() < 1e-6 * (1.0 + fd1.abs()),
            "d1[{i}] mismatch: ad={}, fd={}",
            v_d2.d1[i],
            fd1
        );
        assert!(
            (v_d2.d2[i][i] - fd2).abs() < 1e-4 * (1.0 + fd2.abs()),
            "d2[{i}][{i}] mismatch: ad={}, fd={}",
            v_d2.d2[i][i],
            fd2
        );
    }

    // Check cross-gamma d^2 V / (dS1 dS2) (must be negative for spread call!) and mixed d^2 V / (dA1 dA2).
    for &(i, j, hi, hj) in &[(0, 1, 5e-3, 5e-3), (2, 4, 5e-4, 5e-4)] {
        let mut ppp = p0;
        let mut ppm = p0;
        let mut pmp = p0;
        let mut pmm = p0;
        ppp[i] += hi;
        ppp[j] += hj;
        ppm[i] += hi;
        ppm[j] -= hj;
        pmp[i] -= hi;
        pmp[j] += hj;
        pmm[i] -= hi;
        pmm[j] -= hj;
        let fd_mix = (eval_merton(ppp) - eval_merton(ppm) - eval_merton(pmp) + eval_merton(pmm))
            / (4.0 * hi * hj);
        assert!(
            (v_d2.d2[i][j] - fd_mix).abs() < 1e-4 * (1.0 + fd_mix.abs()),
            "cross d2[{i}][{j}] mismatch: ad={}, fd={}",
            v_d2.d2[i][j],
            fd_mix
        );
    }
    assert!(
        v_d2.d2[0][1] < 0.0,
        "spread call cross-gamma must be strictly negative"
    );

    // Reverse-mode TapeVar parity against Dual2<5> gradient on Hurd-Zhou 2D quadrature.
    let _guard = TapeScope::guard_with_capacity(2_000_000);
    let s1_t = TapeScope::with_active(|t| t.input(p0[0]));
    let s2_t = TapeScope::with_active(|t| t.input(p0[1]));
    let a1_t = TapeScope::with_active(|t| t.input(p0[2]));
    let lam_t = TapeScope::with_active(|t| t.input(p0[3]));
    let a2_t = TapeScope::with_active(|t| t.input(p0[4]));
    let model_t = FactorLevyProcess2D::single_factor(
        MertonJumpDiffusion {
            sigma: TapeVar::from_f64(0.16),
            lambda_j: lam_t,
            mu_j: TapeVar::from_f64(-0.07),
            delta_j: TapeVar::from_f64(0.14),
        },
        [a1_t, a2_t],
        [
            MertonJumpDiffusion {
                sigma: TapeVar::from_f64(0.12),
                lambda_j: TapeVar::from_f64(0.25),
                mu_j: TapeVar::from_f64(-0.04),
                delta_j: TapeVar::from_f64(0.10),
            },
            MertonJumpDiffusion {
                sigma: TapeVar::from_f64(0.13),
                lambda_j: TapeVar::from_f64(0.30),
                mu_j: TapeVar::from_f64(-0.05),
                delta_j: TapeVar::from_f64(0.11),
            },
        ],
        TapeVar::from_f64(0.03),
        [TapeVar::from_f64(0.01), TapeVar::from_f64(0.015)],
    )
    .unwrap();
    let spec_t = SpreadOptionSpec {
        spot1: s1_t,
        spot2: s2_t,
        weight1: TapeVar::from_f64(1.0),
        weight2: TapeVar::from_f64(1.0),
        strike: TapeVar::from_f64(5.0),
        expiry: TapeVar::from_f64(1.0),
        option_type: OptionType::Call,
    };
    let price_t = price_spread_hurd_zhou(&model_t, &spec_t, &cfg).unwrap();
    let adj = TapeScope::gradient_from(price_t);
    for (idx, var) in [s1_t, s2_t, a1_t, lam_t, a2_t].into_iter().enumerate() {
        assert!(
            (adj.gradient(var) - v_d2.d1[idx]).abs() < 1e-10 * (1.0 + v_d2.d1[idx].abs()),
            "TapeVar vs Dual2 gradient[{idx}] mismatch: tape={}, dual={}",
            adj.gradient(var),
            v_d2.d1[idx]
        );
    }

    // Dual parity on Lévy Margrabe exchange option (VG + CGMY factor) AND 2D-FFT bicubic grid.
    let eval_vg_ex = |s1_v: f64, nu_v: f64| -> f64 {
        let m = FactorLevyProcess2D::single_factor(
            VarianceGamma {
                sigma: 0.18,
                nu: nu_v,
                theta: -0.09,
            },
            [0.8, 0.6],
            [
                VarianceGamma {
                    sigma: 0.12,
                    nu: 0.15,
                    theta: -0.04,
                },
                VarianceGamma {
                    sigma: 0.13,
                    nu: 0.15,
                    theta: -0.05,
                },
            ],
            0.03,
            [0.01, 0.02],
        )
        .unwrap();
        price_exchange_levy_margrabe(&m, s1_v, 98.0, 1.0, 1.0, 1.0, OptionType::Call).unwrap()
    };
    let ex_d = {
        let s1_d = Dual::<2>::variable(102.0, 0);
        let nu_d = Dual::<2>::variable(0.22, 1);
        let m = FactorLevyProcess2D::single_factor(
            VarianceGamma {
                sigma: Dual::from_value(0.18),
                nu: nu_d,
                theta: Dual::from_value(-0.09),
            },
            [Dual::from_value(0.8), Dual::from_value(0.6)],
            [
                VarianceGamma {
                    sigma: Dual::from_value(0.12),
                    nu: Dual::from_value(0.15),
                    theta: Dual::from_value(-0.04),
                },
                VarianceGamma {
                    sigma: Dual::from_value(0.13),
                    nu: Dual::from_value(0.15),
                    theta: Dual::from_value(-0.05),
                },
            ],
            Dual::from_value(0.03),
            [Dual::from_value(0.01), Dual::from_value(0.02)],
        )
        .unwrap();
        price_exchange_levy_margrabe(
            &m,
            s1_d,
            Dual::from_value(98.0),
            Dual::from_value(1.0),
            Dual::from_value(1.0),
            Dual::from_value(1.0),
            OptionType::Call,
        )
        .unwrap()
    };
    let fd_ex_s1 = (eval_vg_ex(102.0 + 1e-3, 0.22) - eval_vg_ex(102.0 - 1e-3, 0.22)) / 2e-3;
    let fd_ex_nu = (eval_vg_ex(102.0, 0.22 + 1e-4) - eval_vg_ex(102.0, 0.22 - 1e-4)) / 2e-4;
    assert!((ex_d.d[0] - fd_ex_s1).abs() < 1e-7);
    assert!((ex_d.d[1] - fd_ex_nu).abs() < 1e-7);

    // 2D-FFT bicubic grid spot delta parity in Dual<2>.
    let fft_cfg = HurdZhouFftConfig {
        fft_power_of_two: 8,
        u_max: 40.0,
        center_x: [3.0, 3.0],
        dx: Some(0.01),
        ..HurdZhouFftConfig::default()
    };
    let bs_d2 = FactorLevyProcess2D::bivariate_black_scholes(
        Dual::<2>::from_value(0.22),
        Dual::<2>::from_value(0.25),
        Dual::<2>::from_value(0.55),
        Dual::<2>::from_value(0.03),
        [Dual::<2>::from_value(0.01), Dual::<2>::from_value(0.015)],
    )
    .unwrap();
    let fft_grid_d =
        price_spread_hurd_zhou_fft_grid(&bs_d2, Dual::<2>::from_value(1.0), &fft_cfg).unwrap();
    let spec_fft_d = SpreadOptionSpec {
        spot1: Dual::<2>::variable(100.0, 0),
        spot2: Dual::<2>::variable(96.0, 1),
        weight1: Dual::<2>::from_value(1.0),
        weight2: Dual::<2>::from_value(1.0),
        strike: Dual::<2>::from_value(5.0),
        expiry: Dual::<2>::from_value(1.0),
        option_type: OptionType::Call,
    };
    let fft_price_d = fft_grid_d
        .price_spread(&spec_fft_d, GridInterpolation::Bicubic)
        .unwrap();
    let gl_price_d = price_spread_hurd_zhou(&bs_d2, &spec_fft_d, &cfg).unwrap();
    assert!((fft_price_d.val - gl_price_d.val).abs() < 1e-5);
    assert!((fft_price_d.d[0] - gl_price_d.d[0]).abs() < 1e-4);
    assert!((fft_price_d.d[1] - gl_price_d.d[1]).abs() < 1e-4);

    // Kou & CGMY jump-intensity and factor-loading Dual sensitivity parity vs central FD.
    let eval_kou_cgmy = |lam_k: f64, c_cgmy: f64, a_load: f64| -> f64 {
        let z = LevyComponent::from(KouJumpDiffusion {
            sigma: 0.14,
            lambda_j: lam_k,
            p_up: 0.40,
            eta1: 7.0,
            eta2: 8.0,
        });
        let y1 = LevyComponent::from(CgmyProcess {
            sigma: 0.09,
            c: c_cgmy,
            g: 7.0,
            m: 10.0,
            y: 0.65,
        });
        let y2 = LevyComponent::from(BlackScholesLevy { sigma: 0.15 });
        let m =
            FactorLevyProcess2D::single_factor(z, [a_load, 0.70], [y1, y2], 0.03, [0.01, 0.015])
                .unwrap();
        let sp = SpreadOptionSpec {
            spot1: 100.0,
            spot2: 96.0,
            weight1: 1.0,
            weight2: 1.0,
            strike: 5.0,
            expiry: 1.0,
            option_type: OptionType::Call,
        };
        price_spread_hurd_zhou(&m, &sp, &cfg).unwrap()
    };
    let kc_d = {
        let lam_d = Dual::<3>::variable(0.35, 0);
        let c_d = Dual::<3>::variable(0.30, 1);
        let a_d = Dual::<3>::variable(0.80, 2);
        let z = LevyComponent::from(KouJumpDiffusion {
            sigma: Dual::from_value(0.14),
            lambda_j: lam_d,
            p_up: Dual::from_value(0.40),
            eta1: Dual::from_value(7.0),
            eta2: Dual::from_value(8.0),
        });
        let y1 = LevyComponent::from(CgmyProcess {
            sigma: Dual::from_value(0.09),
            c: c_d,
            g: Dual::from_value(7.0),
            m: Dual::from_value(10.0),
            y: Dual::from_value(0.65),
        });
        let y2 = LevyComponent::from(BlackScholesLevy {
            sigma: Dual::from_value(0.15),
        });
        let m = FactorLevyProcess2D::single_factor(
            z,
            [a_d, Dual::from_value(0.70)],
            [y1, y2],
            Dual::from_value(0.03),
            [Dual::from_value(0.01), Dual::from_value(0.015)],
        )
        .unwrap();
        let sp = SpreadOptionSpec {
            spot1: Dual::from_value(100.0),
            spot2: Dual::from_value(96.0),
            weight1: Dual::from_value(1.0),
            weight2: Dual::from_value(1.0),
            strike: Dual::from_value(5.0),
            expiry: Dual::from_value(1.0),
            option_type: OptionType::Call,
        };
        price_spread_hurd_zhou(&m, &sp, &cfg).unwrap()
    };
    let hk = 1e-4;
    let fd_lam =
        (eval_kou_cgmy(0.35 + hk, 0.30, 0.80) - eval_kou_cgmy(0.35 - hk, 0.30, 0.80)) / (2.0 * hk);
    let fd_c =
        (eval_kou_cgmy(0.35, 0.30 + hk, 0.80) - eval_kou_cgmy(0.35, 0.30 - hk, 0.80)) / (2.0 * hk);
    let fd_a =
        (eval_kou_cgmy(0.35, 0.30, 0.80 + hk) - eval_kou_cgmy(0.35, 0.30, 0.80 - hk)) / (2.0 * hk);
    assert!((kc_d.d[0] - fd_lam).abs() < 1e-6);
    assert!((kc_d.d[1] - fd_c).abs() < 1e-6);
    assert!((kc_d.d[2] - fd_a).abs() < 1e-6);

    // Reverse-mode TapeVar parity on Lévy Margrabe exchange option.
    let _guard_ex = TapeScope::guard_with_capacity(100_000);
    let ex_s1_t = TapeScope::with_active(|t| t.input(102.0));
    let ex_nu_t = TapeScope::with_active(|t| t.input(0.22));
    let m_ex_t = FactorLevyProcess2D::single_factor(
        VarianceGamma {
            sigma: TapeVar::from_f64(0.18),
            nu: ex_nu_t,
            theta: TapeVar::from_f64(-0.09),
        },
        [TapeVar::from_f64(0.8), TapeVar::from_f64(0.6)],
        [
            VarianceGamma {
                sigma: TapeVar::from_f64(0.12),
                nu: TapeVar::from_f64(0.15),
                theta: TapeVar::from_f64(-0.04),
            },
            VarianceGamma {
                sigma: TapeVar::from_f64(0.13),
                nu: TapeVar::from_f64(0.15),
                theta: TapeVar::from_f64(-0.05),
            },
        ],
        TapeVar::from_f64(0.03),
        [TapeVar::from_f64(0.01), TapeVar::from_f64(0.02)],
    )
    .unwrap();
    let ex_out_t = price_exchange_levy_margrabe(
        &m_ex_t,
        ex_s1_t,
        TapeVar::from_f64(98.0),
        TapeVar::from_f64(1.0),
        TapeVar::from_f64(1.0),
        TapeVar::from_f64(1.0),
        OptionType::Call,
    )
    .unwrap();
    let adj_ex = TapeScope::gradient_from(ex_out_t);
    assert!((adj_ex.gradient(ex_s1_t) - ex_d.d[0]).abs() < 1e-11);
    assert!((adj_ex.gradient(ex_nu_t) - ex_d.d[1]).abs() < 1e-11);
}

#[test]
fn implied_correlation_and_spread_vol_ift_ad_parity() {
    let cfg = HurdZhouQuadConfig::default();
    let r = 0.03;
    let q1 = 0.01;
    let q2 = 0.015;
    let t = 1.0;

    // 1. Round-trip accuracy across K > 0 and K = 0, calls & puts, positive/zero/negative rho.
    for &(k, rho_true, kind) in &[
        (5.0, 0.55, OptionType::Call),
        (5.0, -0.35, OptionType::Put),
        (8.0, 0.0, OptionType::Call),
        (0.0, 0.62, OptionType::Call),
        (0.0, -0.40, OptionType::Put),
    ] {
        let model = FactorLevyProcess2D::bivariate_black_scholes(0.22, 0.26, rho_true, r, [q1, q2])
            .unwrap();
        let spec = SpreadOptionSpec {
            spot1: 102.0,
            spot2: 97.0,
            weight1: 1.0,
            weight2: 1.0,
            strike: k,
            expiry: t,
            option_type: kind,
        };
        let mkt = if k == 0.0 {
            margrabe_black_scholes_price(
                102.0, 97.0, 1.0, 1.0, 0.22, 0.26, rho_true, q1, q2, t, kind,
            )
            .unwrap()
        } else {
            price_spread_hurd_zhou(&model, &spec, &cfg).unwrap()
        };
        let rho_imp =
            try_implied_correlation_spread(mkt, &spec, 0.22, 0.26, r, q1, q2, &cfg).unwrap();
        assert!(
            (rho_imp - rho_true).abs() < 1e-10,
            "implied rho mismatch (K={k}, {kind:?}): got {rho_imp}, expected {rho_true}"
        );
    }

    // 2. Full Dual2<4> + TapeVar IFT sensitivity parity vs central FD for implied correlation (K > 0).
    let sig1_0 = 0.22;
    let sig2_0 = 0.26;
    let s1_0 = 102.0;
    let s2_0 = 97.0;
    let k_0 = 5.0;
    let rho_0 = 0.45;
    let base_model =
        FactorLevyProcess2D::bivariate_black_scholes(sig1_0, sig2_0, rho_0, r, [q1, q2]).unwrap();
    let base_spec = SpreadOptionSpec {
        spot1: s1_0,
        spot2: s2_0,
        weight1: 1.0,
        weight2: 1.0,
        strike: k_0,
        expiry: t,
        option_type: OptionType::Call,
    };
    let v_mkt_0 = price_spread_hurd_zhou(&base_model, &base_spec, &cfg).unwrap();

    // Lanes: 0 = v_mkt, 1 = spot1, 2 = sigma1, 3 = strike.
    let p0 = [v_mkt_0, s1_0, sig1_0, k_0];
    let eval_rho = |p: [f64; 4]| -> f64 {
        let sp = SpreadOptionSpec {
            spot1: p[1],
            strike: p[3],
            ..base_spec
        };
        try_implied_correlation_spread(p[0], &sp, p[2], sig2_0, r, q1, q2, &cfg).unwrap()
    };

    let rho_d2 = {
        let sp_d2 = SpreadOptionSpec {
            spot1: Dual2::<4>::variable(p0[1], 1),
            spot2: Dual2::<4>::from_value(s2_0),
            weight1: Dual2::<4>::from_value(1.0),
            weight2: Dual2::<4>::from_value(1.0),
            strike: Dual2::<4>::variable(p0[3], 3),
            expiry: Dual2::<4>::from_value(t),
            option_type: OptionType::Call,
        };
        try_implied_correlation_spread(
            Dual2::<4>::variable(p0[0], 0),
            &sp_d2,
            Dual2::<4>::variable(p0[2], 2),
            Dual2::<4>::from_value(sig2_0),
            Dual2::<4>::from_value(r),
            Dual2::<4>::from_value(q1),
            Dual2::<4>::from_value(q2),
            &cfg,
        )
        .unwrap()
    };
    assert!((rho_d2.val - rho_0).abs() < 1e-10);

    let steps = [1e-4, 1e-3, 1e-4, 1e-3];
    for i in 0..4 {
        let h = steps[i];
        let mut pp = p0;
        let mut pm = p0;
        pp[i] += h;
        pm[i] -= h;
        let rp = eval_rho(pp);
        let rm = eval_rho(pm);
        let fd1 = (rp - rm) / (2.0 * h);
        let fd2 = (rp - 2.0 * rho_0 + rm) / (h * h);
        assert!(
            (rho_d2.d1[i] - fd1).abs() < 1e-6 * (1.0 + fd1.abs()),
            "IFT corr d1[{i}] mismatch: ad={}, fd={}",
            rho_d2.d1[i],
            fd1
        );
        assert!(
            (rho_d2.d2[i][i] - fd2).abs() < 1e-4 * (1.0 + fd2.abs()),
            "IFT corr d2[{i}][{i}] mismatch: ad={}, fd={}",
            rho_d2.d2[i][i],
            fd2
        );
    }

    // Mixed second partial d^2 rho* / (dV_mkt dS1) verifies f_x carries exact mixed F_{rho, S1}!
    let (h0, h1) = (5e-4, 5e-3);
    let mut ppp = p0;
    let mut ppm = p0;
    let mut pmp = p0;
    let mut pmm = p0;
    ppp[0] += h0;
    ppp[1] += h1;
    ppm[0] += h0;
    ppm[1] -= h1;
    pmp[0] -= h0;
    pmp[1] += h1;
    pmm[0] -= h0;
    pmm[1] -= h1;
    let fd_mix = (eval_rho(ppp) - eval_rho(ppm) - eval_rho(pmp) + eval_rho(pmm)) / (4.0 * h0 * h1);
    assert!(
        (rho_d2.d2[0][1] - fd_mix).abs() < 1e-4 * (1.0 + fd_mix.abs()),
        "IFT corr mixed d2[0][1] mismatch: ad={}, fd={}",
        rho_d2.d2[0][1],
        fd_mix
    );

    // Reverse-mode TapeVar IFT gradient parity.
    let _guard = TapeScope::guard_with_capacity(2_000_000);
    let vm_t = TapeScope::with_active(|t| t.input(p0[0]));
    let s1_t = TapeScope::with_active(|t| t.input(p0[1]));
    let sig1_t = TapeScope::with_active(|t| t.input(p0[2]));
    let k_t = TapeScope::with_active(|t| t.input(p0[3]));
    let sp_t = SpreadOptionSpec {
        spot1: s1_t,
        spot2: TapeVar::from_f64(s2_0),
        weight1: TapeVar::from_f64(1.0),
        weight2: TapeVar::from_f64(1.0),
        strike: k_t,
        expiry: TapeVar::from_f64(t),
        option_type: OptionType::Call,
    };
    let rho_t = try_implied_correlation_spread(
        vm_t,
        &sp_t,
        sig1_t,
        TapeVar::from_f64(sig2_0),
        TapeVar::from_f64(r),
        TapeVar::from_f64(q1),
        TapeVar::from_f64(q2),
        &cfg,
    )
    .unwrap();
    let adj = TapeScope::gradient_from(rho_t);
    for (idx, var) in [vm_t, s1_t, sig1_t, k_t].into_iter().enumerate() {
        assert!(
            (adj.gradient(var) - rho_d2.d1[idx]).abs() < 1e-9 * (1.0 + rho_d2.d1[idx].abs()),
            "TapeVar IFT corr grad[{idx}] mismatch: tape={}, dual={}",
            adj.gradient(var),
            rho_d2.d1[idx]
        );
    }

    // 3. Implied spread volatility IFT round-trip & Dual2 parity vs FD.
    let sig_true = 0.24;
    let sym_model =
        FactorLevyProcess2D::bivariate_black_scholes(sig_true, sig_true, 0.50, r, [q1, q2])
            .unwrap();
    let sym_mkt = price_spread_hurd_zhou(&sym_model, &base_spec, &cfg).unwrap();
    let eval_vol = |vm: f64, rho_v: f64| -> f64 {
        try_implied_spread_vol(vm, &base_spec, rho_v, r, q1, q2, &cfg).unwrap()
    };
    let vol_d2 = {
        let sp_d2 = SpreadOptionSpec {
            spot1: Dual2::<2>::from_value(s1_0),
            spot2: Dual2::<2>::from_value(s2_0),
            weight1: Dual2::<2>::from_value(1.0),
            weight2: Dual2::<2>::from_value(1.0),
            strike: Dual2::<2>::from_value(k_0),
            expiry: Dual2::<2>::from_value(t),
            option_type: OptionType::Call,
        };
        try_implied_spread_vol(
            Dual2::<2>::variable(sym_mkt, 0),
            &sp_d2,
            Dual2::<2>::variable(0.50, 1),
            Dual2::<2>::from_value(r),
            Dual2::<2>::from_value(q1),
            Dual2::<2>::from_value(q2),
            &cfg,
        )
        .unwrap()
    };
    assert!((vol_d2.val - sig_true).abs() < 1e-10);
    let h = 1e-4;
    let fd_v0 = (eval_vol(sym_mkt + h, 0.50) - eval_vol(sym_mkt - h, 0.50)) / (2.0 * h);
    let fd_v1 = (eval_vol(sym_mkt, 0.50 + h) - eval_vol(sym_mkt, 0.50 - h)) / (2.0 * h);
    let fd_v00 =
        (eval_vol(sym_mkt + h, 0.50) - 2.0 * sig_true + eval_vol(sym_mkt - h, 0.50)) / (h * h);
    assert!((vol_d2.d1[0] - fd_v0).abs() < 1e-6);
    assert!((vol_d2.d1[1] - fd_v1).abs() < 1e-6);
    assert!((vol_d2.d2[0][0] - fd_v00).abs() < 1e-4);
}

#[test]
fn complex_ln_gamma_holomorphic_branch_continuity_and_near_pole_precision() {
    // 1. Exact single-valued holomorphic recurrence ln Gamma(z + 1) - Ln(z) == ln Gamma(z)
    //    (EXACT imaginary part, NOT modulo 2*pi) and conjugate symmetry across C \ (-inf, 0].
    let re_grid = [
        -5.5, -4.75, -3.5, -2.5, -2.2, -1.75, -1.5, -1.2, -0.75, -0.5, -0.25, 0.0, 0.25, 0.499_999,
    ];
    let im_grid = [
        -3.0, -2.0, -1.999_999, -1.0, -1e-8, 1e-8, 1.0, 1.999_999, 2.0, 2.000_001, 3.0,
    ];
    for &re in &re_grid {
        for &im in &im_grid {
            let (r0, i0) = complex_ln_gamma(re, im).unwrap();
            let (r1, i1) = complex_ln_gamma(re + 1.0, im).unwrap();
            let ln_z_re = re.hypot(im).ln();
            let ln_z_im = im.atan2(re);
            let err_re = (r1 - ln_z_re - r0).abs();
            let err_im = (i1 - ln_z_im - i0).abs();
            assert!(
                err_re < 1e-11 && err_im < 1e-11,
                "holomorphic recurrence failed at ({re}, {im}): err=({err_re:.3e}, {err_im:.3e})"
            );
            // Exact Schwarz conjugate symmetry.
            let (rc, ic) = complex_ln_gamma(re, -im).unwrap();
            assert!(
                (rc - r0).abs() < 1e-13 && (ic + i0).abs() < 1e-13,
                "conjugate symmetry failed at ({re}, {im})"
            );
        }
    }

    // 2. Explicit counterexamples from adversarial audit:
    // (a) (-0.75, 1e-8) -> true holomorphic imaginary part is -pi (not +pi).
    let (r_m075, i_m075) = complex_ln_gamma(-0.75, 1e-8).unwrap();
    let (r_p025, _) = complex_ln_gamma(0.25, 1e-8).unwrap();
    assert!((r_m075 - (r_p025 - 0.75_f64.ln())).abs() < 1e-12);
    assert!(
        (i_m075 + PI).abs() < 1e-6,
        "expected Im(ln Gamma(-0.75 + 1e-8 i)) ~ -pi, got {i_m075}"
    );

    // (b) Continuity across vertical lines Re(z) = -2m - 0.5 and Re(z) = +0.5.
    for &x_seam in &[-2.5, -1.5, -0.5, 0.5] {
        for &y in &[-2.0, -1.0, 1.0, 2.0] {
            let (rl, il) = complex_ln_gamma(x_seam - 1e-6, y).unwrap();
            let (rr, ir) = complex_ln_gamma(x_seam + 1e-6, y).unwrap();
            assert!(
                (rl - rr).abs() < 1e-4 && (il - ir).abs() < 1e-4,
                "discontinuity across Re(z)={x_seam} at y={y}: ({rl}, {il}) vs ({rr}, {ir})"
            );
        }
    }

    // (c) Continuity and AD parity across horizontal seam |Im(z)| = 2.0.
    for &y_seam in &[-2.0_f64, 2.0_f64] {
        let (r_lo, i_lo) = complex_ln_gamma(-1.2, y_seam - 1e-6).unwrap();
        let (r_hi, i_hi) = complex_ln_gamma(-1.2, y_seam + 1e-6).unwrap();
        assert!(
            (r_lo - r_hi).abs() < 1e-4 && (i_lo - i_hi).abs() < 1e-4,
            "discontinuity across Im(z)={y_seam}: ({r_lo}, {i_lo}) vs ({r_hi}, {i_hi})"
        );
        let x_d = Dual2::<2>::variable(-1.2, 0);
        let y_d = Dual2::<2>::variable(y_seam, 1);
        let (gr, gi) = complex_ln_gamma(x_d, y_d).unwrap();
        let h = 1e-5;
        let (rp, ip) = complex_ln_gamma(-1.2, y_seam + h).unwrap();
        let (rm, im) = complex_ln_gamma(-1.2, y_seam - h).unwrap();
        assert!((gr.d1[1] - (rp - rm) / (2.0 * h)).abs() < 1e-7);
        assert!((gi.d1[1] - (ip - im) / (2.0 * h)).abs() < 1e-7);
    }

    // (d) Near negative integer pole with tiny imaginary part: (-1.0, 1e-20).
    let (r_pole, i_pole) = complex_ln_gamma(-1.0, 1e-20).unwrap();
    let expected_re = -(1e-20_f64).ln(); // 46.051701859880914
    let expected_im = -1.5 * PI; // -4.71238898038469
    assert!(
        (r_pole - expected_re).abs() < 1e-11 && (i_pole - expected_im).abs() < 1e-11,
        "(-1.0, 1e-20) mismatch: got ({r_pole}, {i_pole}) vs ({expected_re}, {expected_im})"
    );
    let (r_pole_neg, i_pole_neg) = complex_ln_gamma(-1.0, -1e-20).unwrap();
    assert!((r_pole_neg - expected_re).abs() < 1e-11 && (i_pole_neg + expected_im).abs() < 1e-11);
    // AD at (-1.0, 1e-20): d/dz ln Gamma(-1 + i eps) = -1/(i eps) + O(1) = +i/eps + O(1).
    let (gp_r, gp_i) =
        complex_ln_gamma(Dual::<2>::variable(-1.0, 0), Dual::<2>::variable(1e-20, 1)).unwrap();
    assert!((gp_r.d[1] + 1e20).abs() < 1e7); // relative error < 1e-13
    assert!((gp_i.d[0] - 1e20).abs() < 1e7);

    // (e) Valid finite near-pole real input (-1.0 + 5e-15, 0.0) succeeds; exact poles rejected.
    let (r_near, i_near) = complex_ln_gamma(-1.0 + 5e-15, 0.0).unwrap();
    let expected_near_re = -(5e-15_f64).ln(); // ~32.9293496
    assert!(
        (r_near - expected_near_re).abs() < 1e-3 && (i_near + PI).abs() < 1e-12,
        "(-1.0 + 5e-15, 0.0) mismatch: got ({r_near}, {i_near})"
    );
    for pole in [0.0, -0.0, -1.0, -2.0, -10.0] {
        assert!(complex_ln_gamma(pole, 0.0).is_err());
    }
}

#[test]
fn hurd_zhou_low_vol_aliasing_quadrant_i_ridge_and_damping_cancellation_regressions() {
    let cfg = HurdZhouQuadConfig::default();

    // 1. Implied spread vol round-trip on ITM and OTM counterexamples (previously broke at lo=1e-3).
    let itm_spec = SpreadOptionSpec {
        spot1: 150.0,
        spot2: 100.0,
        weight1: 1.0,
        weight2: 1.0,
        strike: 5.0,
        expiry: 0.25,
        option_type: OptionType::Call,
    };
    let itm_model =
        FactorLevyProcess2D::bivariate_black_scholes(0.30, 0.30, 0.80, 0.02, [0.0, 0.0]).unwrap();
    let itm_target = price_spread_hurd_zhou(&itm_model, &itm_spec, &cfg).unwrap();
    let itm_exact =
        exact_gaussian_spread_conditional_bs(&itm_spec, 0.30, 0.30, 0.80, 0.02, 0.0, 0.0);
    assert!((itm_target - itm_exact).abs() < 1e-9);
    let itm_imp =
        try_implied_spread_vol(itm_target, &itm_spec, 0.80, 0.02, 0.0, 0.0, &cfg).unwrap();
    assert!(
        (itm_imp - 0.30).abs() < 1e-7,
        "ITM implied spread vol mismatch: got {itm_imp}, expected 0.30"
    );

    let otm_spec = SpreadOptionSpec {
        spot1: 100.0,
        spot2: 140.0,
        weight1: 1.0,
        weight2: 1.0,
        strike: 5.0,
        expiry: 0.25,
        option_type: OptionType::Call,
    };
    let otm_model =
        FactorLevyProcess2D::bivariate_black_scholes(0.25, 0.25, 0.80, 0.02, [0.0, 0.0]).unwrap();
    let otm_target = price_spread_hurd_zhou(&otm_model, &otm_spec, &cfg).unwrap();
    let otm_exact =
        exact_gaussian_spread_conditional_bs(&otm_spec, 0.25, 0.25, 0.80, 0.02, 0.0, 0.0);
    assert!((otm_target - otm_exact).abs() < 1e-9);
    let otm_imp =
        try_implied_spread_vol(otm_target, &otm_spec, 0.80, 0.02, 0.0, 0.0, &cfg).unwrap();
    assert!(
        (otm_imp - 0.25).abs() < 1e-6,
        "OTM implied spread vol mismatch: got {otm_imp}, expected 0.25"
    );

    // 2. Low-vol OTM Call counterexample must be non-negative and match exact BS (was -0.033117).
    let low_vol_spec = SpreadOptionSpec {
        spot1: 100.0,
        spot2: 120.0,
        weight1: 1.0,
        weight2: 1.0,
        strike: 5.0,
        expiry: 0.10,
        option_type: OptionType::Call,
    };
    let low_vol_model =
        FactorLevyProcess2D::bivariate_black_scholes(1e-3, 1e-3, 0.50, 0.02, [0.0, 0.0]).unwrap();
    let low_vol_price = price_spread_hurd_zhou(&low_vol_model, &low_vol_spec, &cfg).unwrap();
    let low_vol_exact =
        exact_gaussian_spread_conditional_bs(&low_vol_spec, 1e-3, 1e-3, 0.50, 0.02, 0.0, 0.0);
    assert!(
        low_vol_price >= 0.0 && (low_vol_price - low_vol_exact).abs() < 1e-12,
        "low-vol call mismatch: got {low_vol_price}, exact={low_vol_exact}"
    );
    // ITM low-vol check at sigma = 1e-3 (previously aliased to 45.0846).
    let itm_low_model =
        FactorLevyProcess2D::bivariate_black_scholes(1e-3, 1e-3, 0.80, 0.02, [0.0, 0.0]).unwrap();
    let itm_low_price = price_spread_hurd_zhou(&itm_low_model, &itm_spec, &cfg).unwrap();
    let itm_low_exact =
        exact_gaussian_spread_conditional_bs(&itm_spec, 1e-3, 1e-3, 0.80, 0.02, 0.0, 0.0);
    assert!(
        (itm_low_price - itm_low_exact).abs() < 1e-11,
        "ITM low-vol mismatch: got {itm_low_price}, exact={itm_low_exact}"
    );

    // 3. High-vol extreme negative correlation Quadrant-I ridge & damping cancellation counterexample
    //    (previously returned 1.423e11 vs upper bound 100.0).
    let extreme_spec = SpreadOptionSpec {
        spot1: 100.0,
        spot2: 100.0,
        weight1: 1.0,
        weight2: 1.0,
        strike: 50.0,
        expiry: 2.0,
        option_type: OptionType::Call,
    };
    let extreme_model =
        FactorLevyProcess2D::bivariate_black_scholes(1.5, 1.5, -0.999, 0.02, [0.0, 0.0]).unwrap();
    let extreme_hz = price_spread_hurd_zhou(&extreme_model, &extreme_spec, &cfg).unwrap();
    // High-resolution independent conditional BS reference for sigma=1.5, rho=-0.999, T=2.0.
    let extreme_ref = {
        let t = 2.0_f64;
        let r = 0.02_f64;
        let f1 = 100.0 * (r * t).exp();
        let f2 = 100.0 * (r * t).exp();
        let s = 1.5 * t.sqrt();
        let rho = -0.999_f64;
        let cond_vol = s * (1.0 - rho * rho).sqrt();
        let z_lo = -14.0_f64;
        let z_hi = 14.0_f64;
        let n = 8192usize;
        let dz = (z_hi - z_lo) / n as f64;
        let mut acc = 0.0;
        for i in 0..n {
            let z = z_lo + (i as f64 + 0.5) * dz;
            let pdf = (-0.5 * z * z).exp() / TAU.sqrt();
            let s2_t = f2 * (-0.5 * s * s + s * z).exp();
            let k_eff = s2_t + 50.0;
            let f1_c = f1 * (rho * s * z - 0.5 * rho * rho * s * s).exp();
            let d1 = (f1_c / k_eff).ln() / cond_vol + 0.5 * cond_vol;
            let d2 = d1 - cond_vol;
            acc += dz * pdf * (f1_c * d1.norm_cdf() - k_eff * d2.norm_cdf());
        }
        (-r * t).exp() * acc
    };
    assert!(
        (0.0..=100.0).contains(&extreme_hz),
        "extreme high-vol call violated no-arbitrage [0, 100]: got {extreme_hz}"
    );
    assert!(
        (extreme_hz - extreme_ref).abs() < 1e-6,
        "extreme high-vol HZ={extreme_hz} vs exact ref={extreme_ref}"
    );

    // 4. Unmitigable damping blowup (extreme BS variance & extreme jump-diffusion moment)
    //    must cleanly return Err (never silent overflow or no-arbitrage violation).
    let insane_bs =
        FactorLevyProcess2D::bivariate_black_scholes(200.0, 200.0, -0.999, 0.02, [0.0, 0.0])
            .unwrap();
    let insane_spec = SpreadOptionSpec {
        expiry: 20.0,
        ..extreme_spec
    };
    assert!(price_spread_hurd_zhou(&insane_bs, &insane_spec, &cfg).is_err());

    let extreme_jump = MertonJumpDiffusion {
        sigma: 2.0,
        lambda_j: 5.0,
        mu_j: 1.5,
        delta_j: 2.0,
    };
    let insane_merton = FactorLevyProcess2D::single_factor(
        extreme_jump,
        [1.0, -1.0],
        [extreme_jump, extreme_jump],
        0.02,
        [0.0, 0.0],
    )
    .unwrap();
    assert!(price_spread_hurd_zhou(&insane_merton, &extreme_spec, &cfg).is_err());
}

#[test]
fn exchange_levy_margrabe_oscillatory_and_pure_jump_regressions() {
    // 1. High-correlation low-vol BS exchange counterexample (previously Call=49.9881, Put=-0.0119).
    let bs_model =
        FactorLevyProcess2D::bivariate_black_scholes(0.05, 0.05, 0.95, 0.02, [0.0, 0.0]).unwrap();
    let call =
        price_exchange_levy_margrabe(&bs_model, 150.0, 100.0, 1.0, 1.0, 0.25, OptionType::Call)
            .unwrap();
    let put =
        price_exchange_levy_margrabe(&bs_model, 150.0, 100.0, 1.0, 1.0, 0.25, OptionType::Put)
            .unwrap();
    let exact_call = margrabe_black_scholes_price(
        150.0,
        100.0,
        1.0,
        1.0,
        0.05,
        0.05,
        0.95,
        0.0,
        0.0,
        0.25,
        OptionType::Call,
    )
    .unwrap();
    let exact_put = margrabe_black_scholes_price(
        150.0,
        100.0,
        1.0,
        1.0,
        0.05,
        0.05,
        0.95,
        0.0,
        0.0,
        0.25,
        OptionType::Put,
    )
    .unwrap();
    assert!(
        call >= 50.0 && (call - exact_call).abs() < 1e-10,
        "Margrabe Call regression: got {call}, exact={exact_call}"
    );
    assert!(
        put >= 0.0 && (put - exact_put).abs() < 1e-10,
        "Margrabe Put regression: got {put}, exact={exact_put}"
    );

    // 2. Pure-jump Variance Gamma counterexample (previously Put=0.006293 vs converged 0.002498).
    let vg = VarianceGamma {
        sigma: 0.0,
        nu: 0.4,
        theta: -0.1,
    };
    let vg_model =
        FactorLevyProcess2D::single_factor(vg, [1.0, 0.5], [vg, vg], 0.02, [0.0, 0.0]).unwrap();
    let vg_put =
        price_exchange_levy_margrabe(&vg_model, 120.0, 100.0, 1.0, 1.0, 0.10, OptionType::Put)
            .unwrap();
    let vg_call =
        price_exchange_levy_margrabe(&vg_model, 120.0, 100.0, 1.0, 1.0, 0.10, OptionType::Call)
            .unwrap();

    // Independent ultra-fine composite midpoint benchmark over u in [0, 20000] (h = 0.05).
    let x = (120.0_f64 / 100.0).ln();
    let n_ref = 400_000usize;
    let du = 20_000.0 / n_ref as f64;
    let mut ref_int = 0.0;
    for i in 0..n_ref {
        let u = (i as f64 + 0.5) * du;
        let (er, ei) = vg_model
            .joint_char_exponent(u, -u, -0.5, -0.5, 0.10)
            .unwrap();
        ref_int += er.exp() * (x * u + ei).cos() * du / (u * u + 0.25);
    }
    let ref_call = 120.0 - (-0.02 * 0.10_f64).exp() * (120.0 * 100.0_f64).sqrt() * ref_int / PI;
    let ref_put = ref_call - 120.0 + 100.0;
    assert!(
        (ref_put - 0.002_498).abs() < 2e-6,
        "reference sanity check: ref_put={ref_put:.8}"
    );
    assert!(
        (vg_put - ref_put).abs() < 1e-6,
        "pure-jump VG Put mismatch: got {vg_put:.9}, ref={ref_put:.9}"
    );
    assert!(
        (vg_call - vg_put - 20.0).abs() < 1e-12,
        "pure-jump VG exchange put-call parity violated"
    );

    // Dual AD parity on pure-jump VG (verifying Euler tail preserves exact derivatives).
    let vg_d = VarianceGamma {
        sigma: Dual::<1>::from_value(0.0),
        nu: Dual::<1>::from_value(0.4),
        theta: Dual::<1>::from_value(-0.1),
    };
    let vg_model_d = FactorLevyProcess2D::single_factor(
        vg_d,
        [Dual::from_value(1.0), Dual::from_value(0.5)],
        [vg_d, vg_d],
        Dual::from_value(0.02),
        [Dual::from_value(0.0), Dual::from_value(0.0)],
    )
    .unwrap();
    let put_d = price_exchange_levy_margrabe(
        &vg_model_d,
        Dual::variable(120.0, 0),
        Dual::from_value(100.0),
        Dual::from_value(1.0),
        Dual::from_value(1.0),
        Dual::from_value(0.10),
        OptionType::Put,
    )
    .unwrap();
    let hs = 1e-3;
    let p_up = price_exchange_levy_margrabe(
        &vg_model,
        120.0 + hs,
        100.0,
        1.0,
        1.0,
        0.10,
        OptionType::Put,
    )
    .unwrap();
    let p_dn = price_exchange_levy_margrabe(
        &vg_model,
        120.0 - hs,
        100.0,
        1.0,
        1.0,
        0.10,
        OptionType::Put,
    )
    .unwrap();
    let fd_delta = (p_up - p_dn) / (2.0 * hs);
    assert!(
        (put_d.d[0] - fd_delta).abs() < 1e-6,
        "pure-jump VG Put delta mismatch: ad={}, fd={fd_delta}",
        put_d.d[0]
    );
}

#[test]
fn zero_strike_ift_strike_ad_lanes_and_fft_node_tape_rollback() {
    let cfg = HurdZhouQuadConfig::default();
    let r = 0.04;
    let q1 = 0.01;
    let q2 = 0.02;
    let t = 1.0;
    let s1 = 104.0;
    let s2 = 98.0;

    // 1. Implied correlation at K = 0 (asymmetric sigma1 != sigma2, Call & Put):
    //    verify non-zero exact 1st & 2nd strike AD lanes (Dual2 & TapeVar) vs right-sided FD.
    let sig1 = 0.22;
    let sig2 = 0.30;
    let rho_true = 0.45;
    for kind in [OptionType::Call, OptionType::Put] {
        let mkt =
            margrabe_black_scholes_price(s1, s2, 1.0, 1.0, sig1, sig2, rho_true, q1, q2, t, kind)
                .unwrap();
        let eval_rho = |vm: f64, sp1: f64, k: f64| -> f64 {
            let sp = SpreadOptionSpec {
                spot1: sp1,
                spot2: s2,
                weight1: 1.0,
                weight2: 1.0,
                strike: k,
                expiry: t,
                option_type: kind,
            };
            try_implied_correlation_spread(vm, &sp, sig1, sig2, r, q1, q2, &cfg).unwrap()
        };
        // Lanes: 0 = target_price, 1 = spot1, 2 = strike (at K = 0+).
        let sp_d2 = SpreadOptionSpec {
            spot1: Dual2::<3>::variable(s1, 1),
            spot2: Dual2::<3>::from_value(s2),
            weight1: Dual2::<3>::from_value(1.0),
            weight2: Dual2::<3>::from_value(1.0),
            strike: Dual2::<3>::variable(0.0, 2),
            expiry: Dual2::<3>::from_value(t),
            option_type: kind,
        };
        let rho_d2 = try_implied_correlation_spread(
            Dual2::<3>::variable(mkt, 0),
            &sp_d2,
            Dual2::<3>::from_value(sig1),
            Dual2::<3>::from_value(sig2),
            Dual2::<3>::from_value(r),
            Dual2::<3>::from_value(q1),
            Dual2::<3>::from_value(q2),
            &cfg,
        )
        .unwrap();
        assert!((rho_d2.val - rho_true).abs() < 1e-10);
        // Right-sided 2nd-order FD for d rho / dK at K = 0+: (-3 f(0) + 4 f(h) - f(2h)) / (2h).
        let hk = 1e-3;
        let r0 = eval_rho(mkt, s1, 0.0);
        let r1 = eval_rho(mkt, s1, hk);
        let r2 = eval_rho(mkt, s1, 2.0 * hk);
        let fd_dk = (-3.0 * r0 + 4.0 * r1 - r2) / (2.0 * hk);
        let fd_dk2 = (r2 - 2.0 * r1 + r0) / (hk * hk);
        assert!(
            rho_d2.d1[2].abs() > 1e-2,
            "strike derivative at K=0 must be non-zero ({kind:?})"
        );
        assert!(
            (rho_d2.d1[2] - fd_dk).abs() < 1e-5 * (1.0 + fd_dk.abs()),
            "K=0 implied corr d/dK mismatch ({kind:?}): ad={}, fd={fd_dk}",
            rho_d2.d1[2]
        );
        assert!(
            (rho_d2.d2[2][2] - fd_dk2).abs() < 2e-3 * (1.0 + fd_dk2.abs()),
            "K=0 implied corr d2/dK2 mismatch ({kind:?}): ad={}, fd={fd_dk2}",
            rho_d2.d2[2][2]
        );
        // Mixed partial d^2 rho / (dV dK) at K = 0+.
        let hv = 1e-3;
        let fd_mix_vk = ((eval_rho(mkt + hv, s1, hk) - eval_rho(mkt + hv, s1, 0.0))
            - (eval_rho(mkt - hv, s1, hk) - eval_rho(mkt - hv, s1, 0.0)))
            / (2.0 * hv * hk);
        assert!(
            (rho_d2.d2[0][2] - fd_mix_vk).abs() < 2e-3 * (1.0 + fd_mix_vk.abs()),
            "K=0 implied corr d2/(dV dK) mismatch ({kind:?}): ad={}, fd={fd_mix_vk}",
            rho_d2.d2[0][2]
        );

        // TapeVar parity at K = 0.
        let _guard = TapeScope::guard_with_capacity(65_536);
        let vm_t = TapeScope::with_active(|tp| tp.input(mkt));
        let k_t = TapeScope::with_active(|tp| tp.input(0.0));
        let sp_t = SpreadOptionSpec {
            spot1: TapeVar::from_f64(s1),
            spot2: TapeVar::from_f64(s2),
            weight1: TapeVar::from_f64(1.0),
            weight2: TapeVar::from_f64(1.0),
            strike: k_t,
            expiry: TapeVar::from_f64(t),
            option_type: kind,
        };
        let rho_t = try_implied_correlation_spread(
            vm_t,
            &sp_t,
            TapeVar::from_f64(sig1),
            TapeVar::from_f64(sig2),
            TapeVar::from_f64(r),
            TapeVar::from_f64(q1),
            TapeVar::from_f64(q2),
            &cfg,
        )
        .unwrap();
        let adj = TapeScope::gradient_from(rho_t);
        assert!((adj.gradient(k_t) - rho_d2.d1[2]).abs() < 1e-9);
        assert!((adj.gradient(vm_t) - rho_d2.d1[0]).abs() < 1e-9);
    }

    // 2. Implied spread volatility at K = 0 (Call & Put): Dual2 & TapeVar strike lanes.
    let sig_sym = 0.26;
    for kind in [OptionType::Call, OptionType::Put] {
        let mkt =
            margrabe_black_scholes_price(s1, s2, 1.0, 1.0, sig_sym, sig_sym, 0.50, q1, q2, t, kind)
                .unwrap();
        let eval_vol = |vm: f64, k: f64| -> f64 {
            let sp = SpreadOptionSpec {
                spot1: s1,
                spot2: s2,
                weight1: 1.0,
                weight2: 1.0,
                strike: k,
                expiry: t,
                option_type: kind,
            };
            try_implied_spread_vol(vm, &sp, 0.50, r, q1, q2, &cfg).unwrap()
        };
        let sp_d2 = SpreadOptionSpec {
            spot1: Dual2::<2>::from_value(s1),
            spot2: Dual2::<2>::from_value(s2),
            weight1: Dual2::<2>::from_value(1.0),
            weight2: Dual2::<2>::from_value(1.0),
            strike: Dual2::<2>::variable(0.0, 1),
            expiry: Dual2::<2>::from_value(t),
            option_type: kind,
        };
        let vol_d2 = try_implied_spread_vol(
            Dual2::<2>::variable(mkt, 0),
            &sp_d2,
            Dual2::<2>::from_value(0.50),
            Dual2::<2>::from_value(r),
            Dual2::<2>::from_value(q1),
            Dual2::<2>::from_value(q2),
            &cfg,
        )
        .unwrap();
        assert!((vol_d2.val - sig_sym).abs() < 1e-10);
        let hk = 1e-3;
        let v0 = eval_vol(mkt, 0.0);
        let v1 = eval_vol(mkt, hk);
        let v2 = eval_vol(mkt, 2.0 * hk);
        let fd_dk = (-3.0 * v0 + 4.0 * v1 - v2) / (2.0 * hk);
        let fd_dk2 = (v2 - 2.0 * v1 + v0) / (hk * hk);
        assert!(vol_d2.d1[1].abs() > 1e-3);
        assert!(
            (vol_d2.d1[1] - fd_dk).abs() < 1e-5 * (1.0 + fd_dk.abs()),
            "K=0 implied vol d/dK mismatch ({kind:?}): ad={}, fd={fd_dk}",
            vol_d2.d1[1]
        );
        assert!(
            (vol_d2.d2[1][1] - fd_dk2).abs() < 2e-3 * (1.0 + fd_dk2.abs()),
            "K=0 implied vol d2/dK2 mismatch ({kind:?}): ad={}, fd={fd_dk2}",
            vol_d2.d2[1][1]
        );

        let _guard = TapeScope::guard_with_capacity(65_536);
        let k_t = TapeScope::with_active(|tp| tp.input(0.0));
        let sp_t = SpreadOptionSpec {
            spot1: TapeVar::from_f64(s1),
            spot2: TapeVar::from_f64(s2),
            weight1: TapeVar::from_f64(1.0),
            weight2: TapeVar::from_f64(1.0),
            strike: k_t,
            expiry: TapeVar::from_f64(t),
            option_type: kind,
        };
        let vol_t = try_implied_spread_vol(
            TapeVar::from_f64(mkt),
            &sp_t,
            TapeVar::from_f64(0.50),
            TapeVar::from_f64(r),
            TapeVar::from_f64(q1),
            TapeVar::from_f64(q2),
            &cfg,
        )
        .unwrap();
        let adj = TapeScope::gradient_from(vol_t);
        assert!((adj.gradient(k_t) - vol_d2.d1[1]).abs() < 1e-9);
    }

    // 3. Direct HurdZhouFftGrid::unit_call_at_node overflow must rollback TapeScope cleanly.
    let guard = TapeScope::guard_with_capacity(500_000);
    let sig_t = TapeScope::with_active(|tp| tp.input(0.20));
    let bs_t = FactorLevyProcess2D::bivariate_black_scholes(
        sig_t,
        TapeVar::from_f64(0.22),
        TapeVar::from_f64(0.50),
        TapeVar::from_f64(0.03),
        [TapeVar::from_f64(0.01); 2],
    )
    .unwrap();
    // Large dx puts corner node (n-1, 0) at x1 = +400, x2 = -400 => -eps1*x1 - eps2*x2 = 1600 -> exp overflows!
    let mut grid_t = price_spread_hurd_zhou_fft_grid(
        &bs_t,
        TapeVar::from_f64(1.0),
        &HurdZhouFftConfig {
            eps1: -3.0,
            eps2: 1.0,
            fft_power_of_two: 5,
            u_max: 20.0,
            center_x: [0.0, 0.0],
            dx: Some(25.0),
        },
    )
    .unwrap();
    let snap = TapeScope::with_active(|tp| tp.len());
    assert!(grid_t.unit_call_at_node(grid_t.n - 1, 0).is_err());
    assert_eq!(
        TapeScope::with_active(|tp| tp.len()),
        snap,
        "unit_call_at_node leaked TapeVar nodes on undamp overflow"
    );
    for n in [0, grid_t.n + 1, usize::MAX] {
        grid_t.n = n;
        assert!(grid_t.unit_call_at_node(2, 0).is_err());
        for method in [GridInterpolation::Bilinear, GridInterpolation::Bicubic] {
            assert!(grid_t.interpolate_unit_call(sig_t, sig_t, method).is_err());
        }
        assert_eq!(TapeScope::with_active(|tp| tp.len()), snap);
    }
    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}

/// Independent high-resolution 1D numerical quadrature benchmark for the comonotonic /
/// anti-comonotonic ($\rho = \pm 1$) single-factor Gaussian spread payoff.
#[allow(clippy::too_many_arguments)]
fn exact_1d_single_factor_gaussian_spread_ref(
    spec: &SpreadOptionSpec<f64>,
    sigma1: f64,
    sigma2: f64,
    rho_sign: f64,
    r: f64,
    q1: f64,
    q2: f64,
) -> f64 {
    let t = spec.expiry;
    let df = (-r * t).exp();
    let f1 = spec.weight1 * spec.spot1 * ((r - q1) * t).exp();
    let f2 = spec.weight2 * spec.spot2 * ((r - q2) * t).exp();
    let s1 = sigma1 * t.sqrt();
    let s2 = rho_sign * sigma2 * t.sqrt();
    let z_lo = -12.0;
    let z_hi = 12.0;
    let n = 200_000usize;
    let dz = (z_hi - z_lo) / n as f64;
    let inv_sqrt_tau = 1.0 / TAU.sqrt();
    let mut acc = 0.0;
    for i in 0..n {
        let z = z_lo + (i as f64 + 0.5) * dz;
        let pdf = (-0.5 * z * z).exp() * inv_sqrt_tau;
        let g = f1 * (-0.5 * s1 * s1 + s1 * z).exp()
            - f2 * (-0.5 * s2 * s2 + s2 * z).exp()
            - spec.strike;
        let payoff = if spec.option_type.is_call() {
            g.max(0.0)
        } else {
            (-g).max(0.0)
        };
        acc += dz * pdf * payoff;
    }
    df * acc
}

#[test]
fn comonotonic_and_degenerate_gaussian_spread_pricing_and_limits() {
    let cfg = HurdZhouQuadConfig::default();
    let r = 0.03;
    let q = [0.01, 0.02];
    let t = 1.0;
    let df = (-r * t).exp();

    // 1. Exact comonotonic counterexample: bivariate_black_scholes(0.20, 0.30, 1.0, 0.03, [0.01, 0.02]).
    let m_como = FactorLevyProcess2D::bivariate_black_scholes(0.20, 0.30, 1.0, r, q).unwrap();
    let f1_0 = 100.0 * ((r - q[0]) * t).exp();
    let f2_0 = 95.0 * ((r - q[1]) * t).exp();

    // K > 0 across 2-root ITM (K=5), 2-root OTM (K=12), near-tangency (K=17.4), and 0-root (K=25).
    for &k in &[5.0, 12.0, 17.4, 25.0] {
        let sp_c = SpreadOptionSpec {
            spot1: 100.0,
            spot2: 95.0,
            weight1: 1.0,
            weight2: 1.0,
            strike: k,
            expiry: t,
            option_type: OptionType::Call,
        };
        let sp_p = SpreadOptionSpec {
            option_type: OptionType::Put,
            ..sp_c
        };
        let c = price_spread_hurd_zhou(&m_como, &sp_c, &cfg).unwrap();
        let p = price_spread_hurd_zhou(&m_como, &sp_p, &cfg).unwrap();
        let ref_c =
            exact_1d_single_factor_gaussian_spread_ref(&sp_c, 0.20, 0.30, 1.0, r, q[0], q[1]);
        let ref_p =
            exact_1d_single_factor_gaussian_spread_ref(&sp_p, 0.20, 0.30, 1.0, r, q[0], q[1]);
        assert!(
            (c - ref_c).abs() < 1e-8,
            "rho=1 Call mismatch at K={k}: got={c:.12}, ref={ref_c:.12}"
        );
        assert!(
            (p - ref_p).abs() < 1e-8,
            "rho=1 Put mismatch at K={k}: got={p:.12}, ref={ref_p:.12}"
        );
        let parity = c - p - df * (f1_0 - f2_0 - k);
        assert!(
            parity.abs() < 1e-12,
            "rho=1 parity error at K={k}: {parity:.3e}"
        );
    }
    // 0-root regime K=25 > g_max + K ~ 17.61 must yield exact 0.0 Call.
    let sp_zero_call = SpreadOptionSpec {
        spot1: 100.0,
        spot2: 95.0,
        weight1: 1.0,
        weight2: 1.0,
        strike: 25.0,
        expiry: t,
        option_type: OptionType::Call,
    };
    assert_eq!(
        price_spread_hurd_zhou(&m_como, &sp_zero_call, &cfg).unwrap(),
        0.0
    );

    // 2. K = 0 via price_exchange_levy_margrabe and continuous K -> 0+ limit from price_spread_hurd_zhou.
    for kind in [OptionType::Call, OptionType::Put] {
        let ex_levy =
            price_exchange_levy_margrabe(&m_como, 100.0, 95.0, 1.0, 1.0, t, kind).unwrap();
        let ex_bs = margrabe_black_scholes_price(
            100.0, 95.0, 1.0, 1.0, 0.20, 0.30, 1.0, q[0], q[1], t, kind,
        )
        .unwrap();
        assert!(
            (ex_levy - ex_bs).abs() < 1e-11,
            "rho=1 K=0 Margrabe mismatch ({kind:?}): levy={ex_levy}, bs={ex_bs}"
        );
        let sp_tiny_k = SpreadOptionSpec {
            spot1: 100.0,
            spot2: 95.0,
            weight1: 1.0,
            weight2: 1.0,
            strike: 1e-6,
            expiry: t,
            option_type: kind,
        };
        let p_tiny_k = price_spread_hurd_zhou(&m_como, &sp_tiny_k, &cfg).unwrap();
        assert!(
            (p_tiny_k - ex_levy).abs() < 1e-5,
            "rho=1 K->0+ continuity failed ({kind:?}): hz(1e-6)={p_tiny_k}, margrabe={ex_levy}"
        );
    }

    // 3. Negative-strike equivalence via leg-swap symmetry at rho = 1.0:
    //    (w1 S1 - w2 S2 - (-K))_+ = (w1 S1 - w2 S2 + K) + (w2 S2 - w1 S1 - K)_+ = Put(S2, S1, K) + ...
    //    Specifically, Put(S2, S1, K) == Call(S1, S2, -K) and Call(S2, S1, K) == Put(S1, S2, -K).
    let m_como_swap =
        FactorLevyProcess2D::bivariate_black_scholes(0.30, 0.20, 1.0, r, [q[1], q[0]]).unwrap();
    for &k_pos in &[5.0, 12.0] {
        let sp_neg_ref_c = SpreadOptionSpec {
            spot1: 100.0,
            spot2: 95.0,
            weight1: 1.0,
            weight2: 1.0,
            strike: -k_pos,
            expiry: t,
            option_type: OptionType::Call,
        };
        let sp_neg_ref_p = SpreadOptionSpec {
            option_type: OptionType::Put,
            ..sp_neg_ref_c
        };
        let sp_swap_p = SpreadOptionSpec {
            spot1: 95.0,
            spot2: 100.0,
            weight1: 1.0,
            weight2: 1.0,
            strike: k_pos,
            expiry: t,
            option_type: OptionType::Put,
        };
        let sp_swap_c = SpreadOptionSpec {
            option_type: OptionType::Call,
            ..sp_swap_p
        };
        let ref_neg_c = exact_1d_single_factor_gaussian_spread_ref(
            &sp_neg_ref_c,
            0.20,
            0.30,
            1.0,
            r,
            q[0],
            q[1],
        );
        let ref_neg_p = exact_1d_single_factor_gaussian_spread_ref(
            &sp_neg_ref_p,
            0.20,
            0.30,
            1.0,
            r,
            q[0],
            q[1],
        );
        let hz_swap_p = price_spread_hurd_zhou(&m_como_swap, &sp_swap_p, &cfg).unwrap();
        let hz_swap_c = price_spread_hurd_zhou(&m_como_swap, &sp_swap_c, &cfg).unwrap();
        assert!((hz_swap_p - ref_neg_c).abs() < 1e-8);
        assert!((hz_swap_c - ref_neg_p).abs() < 1e-8);
    }

    // 4. Continuous convergence as rho -> 1.0 (0.9999999999 vs 1.0) and rho -> -1.0.
    for &(sig1, sig2) in &[(0.20, 0.30), (0.30, 0.20), (0.25, 0.25)] {
        let m_one = FactorLevyProcess2D::bivariate_black_scholes(sig1, sig2, 1.0, r, q).unwrap();
        let m_near_one =
            FactorLevyProcess2D::bivariate_black_scholes(sig1, sig2, 0.999_999_999_9, r, q)
                .unwrap();
        let m_neg_one =
            FactorLevyProcess2D::bivariate_black_scholes(sig1, sig2, -1.0, r, q).unwrap();
        let m_near_neg =
            FactorLevyProcess2D::bivariate_black_scholes(sig1, sig2, -0.999_999_999_9, r, q)
                .unwrap();
        for kind in [OptionType::Call, OptionType::Put] {
            let sp = SpreadOptionSpec {
                spot1: 100.0,
                spot2: 95.0,
                weight1: 1.0,
                weight2: 1.0,
                strike: 5.0,
                expiry: t,
                option_type: kind,
            };
            let p1 = price_spread_hurd_zhou(&m_one, &sp, &cfg).unwrap();
            let p1_near = price_spread_hurd_zhou(&m_near_one, &sp, &cfg).unwrap();
            assert!(
                (p1 - p1_near).abs() < 1e-6,
                "rho->1 discontinuity ({sig1},{sig2},{kind:?}): p(1)={p1}, p(1-1e-10)={p1_near}"
            );
            let pm1 = price_spread_hurd_zhou(&m_neg_one, &sp, &cfg).unwrap();
            let pm1_near = price_spread_hurd_zhou(&m_near_neg, &sp, &cfg).unwrap();
            let pm1_ref =
                exact_1d_single_factor_gaussian_spread_ref(&sp, sig1, sig2, -1.0, r, q[0], q[1]);
            assert!(
                (pm1 - pm1_near).abs() < 1e-6 && (pm1 - pm1_ref).abs() < 1e-8,
                "rho->-1 mismatch ({sig1},{sig2},{kind:?}): p(-1)={pm1}, near={pm1_near}, ref={pm1_ref}"
            );
        }
    }

    // 5. Equal-vol sigma1 == sigma2 at rho = 1.0: exact Black-Scholes reduction on (w1*F1 - w2*F2).
    let sig_eq = 0.25;
    let m_eq = FactorLevyProcess2D::bivariate_black_scholes(sig_eq, sig_eq, 1.0, r, q).unwrap();
    let w1 = 1.15;
    let w2 = 1.0;
    let k_eq = 10.0;
    let f1_eq = w1 * 100.0 * ((r - q[0]) * t).exp();
    let f2_eq = w2 * 95.0 * ((r - q[1]) * t).exp();
    let f_net = f1_eq - f2_eq;
    let sd_eq = sig_eq * t.sqrt();
    let d1 = (f_net / k_eq).ln() / sd_eq + 0.5 * sd_eq;
    let d2 = d1 - sd_eq;
    let bs_call_exact = df * (f_net * d1.norm_cdf() - k_eq * d2.norm_cdf());
    let bs_put_exact = df * (k_eq * (-d2).norm_cdf() - f_net * (-d1).norm_cdf());
    let sp_eq_c = SpreadOptionSpec {
        spot1: 100.0,
        spot2: 95.0,
        weight1: w1,
        weight2: w2,
        strike: k_eq,
        expiry: t,
        option_type: OptionType::Call,
    };
    let sp_eq_p = SpreadOptionSpec {
        option_type: OptionType::Put,
        ..sp_eq_c
    };
    assert!((price_spread_hurd_zhou(&m_eq, &sp_eq_c, &cfg).unwrap() - bs_call_exact).abs() < 1e-13);
    assert!((price_spread_hurd_zhou(&m_eq, &sp_eq_p, &cfg).unwrap() - bs_put_exact).abs() < 1e-13);

    // Equal-vol with w1*F1 <= w2*F2 => Call = 0 identically, Put = df * (w2*F2 - w1*F1 + K).
    let sp_eq_neg_f = SpreadOptionSpec {
        spot1: 90.0,
        spot2: 100.0,
        weight1: 1.0,
        weight2: 1.0,
        strike: 5.0,
        expiry: t,
        option_type: OptionType::Call,
    };
    assert_eq!(
        price_spread_hurd_zhou(&m_eq, &sp_eq_neg_f, &cfg).unwrap(),
        0.0
    );
    let sp_eq_neg_f_put = SpreadOptionSpec {
        option_type: OptionType::Put,
        ..sp_eq_neg_f
    };
    let expected_put = df * (100.0 * ((r - q[1]) * t).exp() - 90.0 * ((r - q[0]) * t).exp() + 5.0);
    assert!(
        (price_spread_hurd_zhou(&m_eq, &sp_eq_neg_f_put, &cfg).unwrap() - expected_put).abs()
            < 1e-13
    );

    // 6. Degenerate single-leg zero-vol and tiny-vol cases (s11 == 0, s22 == 0, s11 = 1e-20).
    let m_z2 = FactorLevyProcess2D::bivariate_black_scholes(0.20, 0.0, 0.0, r, q).unwrap();
    let m_z1 = FactorLevyProcess2D::bivariate_black_scholes(0.0, 0.30, 0.0, r, q).unwrap();
    let m_tiny1 = FactorLevyProcess2D::bivariate_black_scholes(1e-10, 0.30, 0.5, r, q).unwrap();
    let sp_std = SpreadOptionSpec {
        spot1: 100.0,
        spot2: 95.0,
        weight1: 1.0,
        weight2: 1.0,
        strike: 5.0,
        expiry: t,
        option_type: OptionType::Call,
    };
    let k_eff1 = f2_0 + 5.0;
    let d1_1 = (f1_0 / k_eff1).ln() / 0.20 + 0.10;
    let exact_z2 = df * (f1_0 * d1_1.norm_cdf() - k_eff1 * (d1_1 - 0.20).norm_cdf());
    assert!((price_spread_hurd_zhou(&m_z2, &sp_std, &cfg).unwrap() - exact_z2).abs() < 1e-13);

    let k_eff2 = f1_0 - 5.0;
    let d1_2 = (f2_0 / k_eff2).ln() / 0.30 + 0.15;
    let exact_z1 = df * (k_eff2 * (0.30 - d1_2).norm_cdf() - f2_0 * (-d1_2).norm_cdf());
    let p_z1 = price_spread_hurd_zhou(&m_z1, &sp_std, &cfg).unwrap();
    let p_tiny1 = price_spread_hurd_zhou(&m_tiny1, &sp_std, &cfg).unwrap();
    assert!((p_z1 - exact_z1).abs() < 1e-13);
    assert!((p_tiny1 - exact_z1).abs() < 1e-7);
}

#[test]
fn comonotonic_gaussian_spread_ad_dual_dual2_tapevar_parity_vs_fd() {
    let cfg = HurdZhouQuadConfig::default();
    let r = 0.03;
    let q = [0.01, 0.02];
    let t = 1.0;

    // Test 5-parameter AD across (spot1, spot2, strike, vol1, vol2) for:
    //  - rho = +1, sigma1 < sigma2 (2-root Call band, both ITM fwd_spread > 0 and OTM fwd_spread < 0, Call & Put)
    //  - rho = +1, sigma1 > sigma2 (1-root Call)
    //  - rho = +1, sigma1 == sigma2 (equal-vol BS reduction with separate active vol1 & vol2 lanes)
    //  - rho = -1, sigma1 < sigma2 (anti-comonotonic 1-root Call)
    let cases = [
        (
            "como_2root_itm_call",
            [100.0, 95.0, 5.0, 0.20, 0.30],
            1.0,
            OptionType::Call,
        ),
        (
            "como_2root_itm_put",
            [100.0, 95.0, 5.0, 0.20, 0.30],
            1.0,
            OptionType::Put,
        ),
        (
            "como_2root_otm_call",
            [100.0, 95.0, 10.0, 0.20, 0.30],
            1.0,
            OptionType::Call,
        ),
        (
            "como_1root_call",
            [100.0, 95.0, 5.0, 0.30, 0.20],
            1.0,
            OptionType::Call,
        ),
        (
            "como_eqvol_atm_call",
            [100.0, 95.0, 6.0, 0.25, 0.25],
            1.0,
            OptionType::Call,
        ),
        (
            "como_eqvol_itm_call",
            [100.0, 95.0, 4.0, 0.25, 0.25],
            1.0,
            OptionType::Call,
        ),
        (
            "anti_como_call",
            [100.0, 95.0, 5.0, 0.20, 0.30],
            -1.0,
            OptionType::Call,
        ),
    ];

    let h1s = [1e-3, 1e-3, 5e-4, 1e-5, 1e-5];
    let h2s = [5e-3, 5e-3, 2e-3, 5e-5, 5e-5];
    for (name, p0, rho_val, kind) in cases {
        let eval_f64 = |p: [f64; 5]| -> f64 {
            let model =
                FactorLevyProcess2D::bivariate_black_scholes(p[3], p[4], rho_val, r, q).unwrap();
            let sp = SpreadOptionSpec {
                spot1: p[0],
                spot2: p[1],
                weight1: 1.0,
                weight2: 1.0,
                strike: p[2],
                expiry: t,
                option_type: kind,
            };
            price_spread_hurd_zhou(&model, &sp, &cfg).unwrap()
        };

        // 1. Dual::<5>
        let m_d1 = FactorLevyProcess2D::bivariate_black_scholes(
            Dual::<5>::variable(p0[3], 3),
            Dual::<5>::variable(p0[4], 4),
            Dual::<5>::from_value(rho_val),
            Dual::<5>::from_value(r),
            [Dual::from_value(q[0]), Dual::from_value(q[1])],
        )
        .unwrap();
        let sp_d1 = SpreadOptionSpec {
            spot1: Dual::<5>::variable(p0[0], 0),
            spot2: Dual::<5>::variable(p0[1], 1),
            weight1: Dual::from_value(1.0),
            weight2: Dual::from_value(1.0),
            strike: Dual::<5>::variable(p0[2], 2),
            expiry: Dual::from_value(t),
            option_type: kind,
        };
        let p_d1 = price_spread_hurd_zhou(&m_d1, &sp_d1, &cfg).unwrap();

        // 2. Dual2::<5>
        let m_d2 = FactorLevyProcess2D::bivariate_black_scholes(
            Dual2::<5>::variable(p0[3], 3),
            Dual2::<5>::variable(p0[4], 4),
            Dual2::<5>::from_value(rho_val),
            Dual2::<5>::from_value(r),
            [Dual2::from_value(q[0]), Dual2::from_value(q[1])],
        )
        .unwrap();
        let sp_d2 = SpreadOptionSpec {
            spot1: Dual2::<5>::variable(p0[0], 0),
            spot2: Dual2::<5>::variable(p0[1], 1),
            weight1: Dual2::from_value(1.0),
            weight2: Dual2::from_value(1.0),
            strike: Dual2::<5>::variable(p0[2], 2),
            expiry: Dual2::from_value(t),
            option_type: kind,
        };
        let p_d2 = price_spread_hurd_zhou(&m_d2, &sp_d2, &cfg).unwrap();
        let v0 = eval_f64(p0);
        assert!((p_d1.val - v0).abs() < 1e-13 && (p_d2.val - v0).abs() < 1e-13);

        // Compare Dual, Dual2 1st and pure 2nd derivatives vs central FD.
        for i in 0..5 {
            let h1 = h1s[i];
            let mut pp1 = p0;
            let mut pm1 = p0;
            pp1[i] += h1;
            pm1[i] -= h1;
            let fd1 = (eval_f64(pp1) - eval_f64(pm1)) / (2.0 * h1);

            let h2 = h2s[i];
            let mut pp2 = p0;
            let mut pm2 = p0;
            pp2[i] += h2;
            pm2[i] -= h2;
            let fd2 = (eval_f64(pp2) - 2.0 * v0 + eval_f64(pm2)) / (h2 * h2);
            assert!(
                (p_d1.d[i] - fd1).abs() < 1e-6 * (1.0 + fd1.abs()),
                "{name} Dual d[{i}] mismatch: ad={}, fd={fd1}",
                p_d1.d[i]
            );
            assert!(
                (p_d2.d1[i] - p_d1.d[i]).abs() < 1e-12,
                "{name} Dual2 vs Dual d1[{i}] mismatch"
            );
            assert!(
                (p_d2.d2[i][i] - fd2).abs() < 5e-4 * (1.0 + fd2.abs()),
                "{name} Dual2 d2[{i}][{i}] mismatch: ad={}, fd={fd2}",
                p_d2.d2[i][i]
            );
        }

        // Cross-check mixed 2nd partials (spot1, vol1), (strike, vol2), and (vol1, vol2).
        for &(i, j) in &[(0usize, 3usize), (2, 4), (3, 4)] {
            let (hi, hj) = (h2s[i], h2s[j]);
            let mut ppp = p0;
            let mut ppm = p0;
            let mut pmp = p0;
            let mut pmm = p0;
            ppp[i] += hi;
            ppp[j] += hj;
            ppm[i] += hi;
            ppm[j] -= hj;
            pmp[i] -= hi;
            pmp[j] += hj;
            pmm[i] -= hi;
            pmm[j] -= hj;
            let fd_mix =
                (eval_f64(ppp) - eval_f64(ppm) - eval_f64(pmp) + eval_f64(pmm)) / (4.0 * hi * hj);
            assert!(
                (p_d2.d2[i][j] - fd_mix).abs() < 5e-4 * (1.0 + fd_mix.abs()),
                "{name} Dual2 mixed d2[{i}][{j}] mismatch: ad={}, fd={fd_mix}",
                p_d2.d2[i][j]
            );
        }

        // 3. Reverse-mode TapeVar gradient parity.
        let guard = TapeScope::guard_with_capacity(65_536);
        let vars = [
            TapeScope::with_active(|tp| tp.input(p0[0])),
            TapeScope::with_active(|tp| tp.input(p0[1])),
            TapeScope::with_active(|tp| tp.input(p0[2])),
            TapeScope::with_active(|tp| tp.input(p0[3])),
            TapeScope::with_active(|tp| tp.input(p0[4])),
        ];
        let m_t = FactorLevyProcess2D::bivariate_black_scholes(
            vars[3],
            vars[4],
            TapeVar::from_f64(rho_val),
            TapeVar::from_f64(r),
            [TapeVar::from_f64(q[0]), TapeVar::from_f64(q[1])],
        )
        .unwrap();
        let sp_t = SpreadOptionSpec {
            spot1: vars[0],
            spot2: vars[1],
            weight1: TapeVar::from_f64(1.0),
            weight2: TapeVar::from_f64(1.0),
            strike: vars[2],
            expiry: TapeVar::from_f64(t),
            option_type: kind,
        };
        let p_t = price_spread_hurd_zhou(&m_t, &sp_t, &cfg).unwrap();
        let adj = TapeScope::gradient_from(p_t);
        for i in 0..5 {
            assert!(
                (adj.gradient(vars[i]) - p_d2.d1[i]).abs() < 1e-10 * (1.0 + p_d2.d1[i].abs()),
                "{name} TapeVar grad[{i}] mismatch: tape={}, dual={}",
                adj.gradient(vars[i]),
                p_d2.d1[i]
            );
        }
        // TapeScope rollback hygiene on invalid strike & active |rho| == 1 derivative lane.
        let snap = TapeScope::with_active(|tp| tp.len());
        let bad_sp = SpreadOptionSpec {
            strike: TapeVar::from_f64(-1.0),
            ..sp_t
        };
        assert!(price_spread_hurd_zhou(&m_t, &bad_sp, &cfg).is_err());
        assert_eq!(TapeScope::with_active(|tp| tp.len()), snap);
        let active_rho = TapeScope::with_active(|tp| tp.input(1.0));
        let snap2 = TapeScope::with_active(|tp| tp.len());
        assert!(
            FactorLevyProcess2D::bivariate_black_scholes(
                vars[3],
                vars[4],
                active_rho,
                TapeVar::from_f64(r),
                [TapeVar::from_f64(q[0]), TapeVar::from_f64(q[1])],
            )
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|tp| tp.len()), snap2);
        if let Some(mut tape) = guard.stop() {
            tape.clear();
        }
    }
}

/// High-resolution independent conditional-BS spread reference zooming tightly around a known
/// window `[z_zoom_lo, z_zoom_hi]` so near-comonotonic (`1 - rho <= 1e-12`) 2-root narrow bands
/// are resolved to `< 1e-13`.
#[allow(clippy::too_many_arguments)]
fn dense_conditional_bs_spread_ref(
    spec: &SpreadOptionSpec<f64>,
    sigma1: f64,
    sigma2: f64,
    rho: f64,
    r: f64,
    q1: f64,
    q2: f64,
    z_zoom: (f64, f64),
) -> f64 {
    let t = spec.expiry;
    let df = (-r * t).exp();
    let f1 = spec.weight1 * spec.spot1 * ((r - q1) * t).exp();
    let f2 = spec.weight2 * spec.spot2 * ((r - q2) * t).exp();
    let s1 = sigma1 * t.sqrt();
    let s2 = sigma2 * t.sqrt();
    let beta = rho * s1;
    let sd_cond = s1 * ((1.0 - rho) * (1.0 + rho)).sqrt();
    let inv_sqrt_tau = 1.0 / TAU.sqrt();

    let eval_call_at = |z: f64| -> f64 {
        let f1_c = f1 * (-0.5 * beta * beta + beta * z).exp();
        let k_eff = f2 * (-0.5 * s2 * s2 + s2 * z).exp() + spec.strike;
        let phi = (-0.5 * z * z).exp() * inv_sqrt_tau;
        if sd_cond == 0.0 {
            phi * (f1_c - k_eff).max(0.0)
        } else {
            let d1 = (f1_c / k_eff).ln() / sd_cond + 0.5 * sd_cond;
            let d2 = d1 - sd_cond;
            phi * (f1_c * d1.norm_cdf() - k_eff * d2.norm_cdf())
        }
    };
    const GL8_X: [f64; 8] = [
        0.095_012_509_837_637_44,
        0.281_603_550_779_258_9,
        0.458_016_777_657_227_4,
        0.617_876_244_402_643_8,
        0.755_404_408_355_003,
        0.865_631_202_387_831_8,
        0.944_575_023_073_232_6,
        0.989_400_934_991_649_9,
    ];
    const GL8_W: [f64; 8] = [
        0.189_450_610_455_068_47,
        0.182_603_415_044_923_6,
        0.169_156_519_395_002_56,
        0.149_595_988_816_576_82,
        0.124_628_971_255_533_95,
        0.095_158_511_682_492_9,
        0.062_253_523_938_647_78,
        0.027_152_459_411_754_058,
    ];
    let integ = |a: f64, b: f64, panels: usize| -> f64 {
        let step = (b - a) / panels as f64;
        let half = 0.5 * step;
        let mut acc = 0.0;
        for p in 0..panels {
            let mid = a + (p as f64 + 0.5) * step;
            for (&xn, &wn) in GL8_X.iter().zip(&GL8_W) {
                let off = half * xn;
                acc += (eval_call_at(mid - off) + eval_call_at(mid + off)) * wn;
            }
        }
        acc * half
    };

    let (zl, zh) = z_zoom;
    let call = df * (integ(-10.0, zl, 200) + integ(zl, zh, 8_000) + integ(zh, 10.6, 200));
    if spec.option_type.is_call() {
        call
    } else {
        call - df * (f1 - f2 - spec.strike)
    }
}

#[test]
fn near_comonotonic_two_root_narrow_band_monotonicity_and_strike_gamma() {
    let cfg = HurdZhouQuadConfig::default();
    let r = 0.03;
    let q = [0.01, 0.02];
    let t = 1.0;
    let sig1 = 0.30;
    let sig2 = 0.60;

    let cases = [
        ("narrow_2root_a", 195.89, 108.15, (0.15, 0.70)),
        ("narrow_2root_b", 195.8886, 108.13174, (0.15, 0.70)),
        ("narrow_2root_c", 212.0, 126.185546, (0.25, 1.15)),
    ];
    let rhos = [1.0 - 1e-6, 1.0 - 1e-8, 1.0 - 1e-12, 1.0];

    for (name, spot1, strike, zoom) in cases {
        let mut prices = Vec::with_capacity(rhos.len());
        for &rho in &rhos {
            let model =
                FactorLevyProcess2D::bivariate_black_scholes(sig1, sig2, rho, r, q).unwrap();
            let sp = SpreadOptionSpec {
                spot1,
                spot2: 100.0,
                weight1: 1.0,
                weight2: 1.0,
                strike,
                expiry: t,
                option_type: OptionType::Call,
            };
            let got = price_spread_hurd_zhou(&model, &sp, &cfg).unwrap();
            let exact = dense_conditional_bs_spread_ref(&sp, sig1, sig2, rho, r, q[0], q[1], zoom);
            assert!(
                (got - exact).abs() < 1e-10,
                "{name} rho={rho:.15} price mismatch: got={got:.12e}, exact={exact:.12e}, diff={:.3e}",
                (got - exact).abs()
            );
            prices.push(got);

            // Dual2 strike delta dC/dK and strike gamma d2C/dK2 parity vs central FD.
            let m_d2 = FactorLevyProcess2D::bivariate_black_scholes(
                Dual2::<1>::from_value(sig1),
                Dual2::from_value(sig2),
                Dual2::from_value(rho),
                Dual2::from_value(r),
                [Dual2::from_value(q[0]), Dual2::from_value(q[1])],
            )
            .unwrap();
            let sp_d2 = SpreadOptionSpec {
                spot1: Dual2::from_value(spot1),
                spot2: Dual2::from_value(100.0),
                weight1: Dual2::from_value(1.0),
                weight2: Dual2::from_value(1.0),
                strike: Dual2::<1>::variable(strike, 0),
                expiry: Dual2::from_value(t),
                option_type: OptionType::Call,
            };
            let p_d2 = price_spread_hurd_zhou(&m_d2, &sp_d2, &cfg).unwrap();
            let hk = 1e-4;
            let sp_p = SpreadOptionSpec {
                strike: strike + hk,
                ..sp
            };
            let sp_m = SpreadOptionSpec {
                strike: strike - hk,
                ..sp
            };
            let vp = price_spread_hurd_zhou(&model, &sp_p, &cfg).unwrap();
            let vm = price_spread_hurd_zhou(&model, &sp_m, &cfg).unwrap();
            let fd1 = (vp - vm) / (2.0 * hk);
            let fd2 = (vp - 2.0 * got + vm) / (hk * hk);
            assert!(
                (p_d2.d1[0] - fd1).abs() < 1e-5 * (1.0 + fd1.abs()),
                "{name} rho={rho:.15} dC/dK mismatch: ad={}, fd={fd1}",
                p_d2.d1[0]
            );
            assert!(
                p_d2.d2[0][0] > 0.0 && (p_d2.d2[0][0] - fd2).abs() < 1e-3 * (1.0 + fd2.abs()),
                "{name} rho={rho:.15} d2C/dK2 mismatch: ad={}, fd={fd2}",
                p_d2.d2[0][0]
            );

            // Reverse-mode TapeVar strike delta parity.
            let guard = TapeScope::guard_with_capacity(65_536);
            let k_t = TapeScope::with_active(|tp| tp.input(strike));
            let m_t = FactorLevyProcess2D::bivariate_black_scholes(
                TapeVar::from_f64(sig1),
                TapeVar::from_f64(sig2),
                TapeVar::from_f64(rho),
                TapeVar::from_f64(r),
                [TapeVar::from_f64(q[0]), TapeVar::from_f64(q[1])],
            )
            .unwrap();
            let sp_t = SpreadOptionSpec {
                spot1: TapeVar::from_f64(spot1),
                spot2: TapeVar::from_f64(100.0),
                weight1: TapeVar::from_f64(1.0),
                weight2: TapeVar::from_f64(1.0),
                strike: k_t,
                expiry: TapeVar::from_f64(t),
                option_type: OptionType::Call,
            };
            let p_t = price_spread_hurd_zhou(&m_t, &sp_t, &cfg).unwrap();
            let adj = TapeScope::gradient_from(p_t);
            assert!(
                (adj.gradient(k_t) - p_d2.d1[0]).abs() < 1e-9 * (1.0 + p_d2.d1[0].abs()),
                "{name} rho={rho:.15} TapeVar dC/dK mismatch: tape={}, dual2={}",
                adj.gradient(k_t),
                p_d2.d1[0]
            );
            if let Some(mut tape) = guard.stop() {
                tape.clear();
            }
        }
        // Strict submodularity ordering: C(1-1e-6) > C(1-1e-8) > C(1-1e-12) > C(1.0) > 0.
        assert!(
            prices[0] > prices[1]
                && prices[1] > prices[2]
                && prices[2] > prices[3]
                && prices[3] > 0.0,
            "{name} violated comonotonic monotonicity: {prices:?}"
        );
    }

    // 0-root near-tangency Call (strike just above K_tan ~ 108.1635): C(rho) >= C(1.0) == 0.0 and accurate.
    let sp_above_tan = SpreadOptionSpec {
        spot1: 195.89,
        spot2: 100.0,
        weight1: 1.0,
        weight2: 1.0,
        strike: 108.17,
        expiry: t,
        option_type: OptionType::Call,
    };
    let m_one = FactorLevyProcess2D::bivariate_black_scholes(sig1, sig2, 1.0, r, q).unwrap();
    assert_eq!(
        price_spread_hurd_zhou(&m_one, &sp_above_tan, &cfg).unwrap(),
        0.0
    );
    for &rho in &[1.0 - 1e-6, 1.0 - 1e-8, 1.0 - 1e-12] {
        let m = FactorLevyProcess2D::bivariate_black_scholes(sig1, sig2, rho, r, q).unwrap();
        let got = price_spread_hurd_zhou(&m, &sp_above_tan, &cfg).unwrap();
        let exact = dense_conditional_bs_spread_ref(
            &sp_above_tan,
            sig1,
            sig2,
            rho,
            r,
            q[0],
            q[1],
            (0.15, 0.70),
        );
        assert!(got >= 0.0 && (got - exact).abs() < 1e-10);
    }
}

#[test]
fn near_singular_correlation_dual2_and_tapevar_sensitivities() {
    let cfg = HurdZhouQuadConfig::default();
    let r = 0.03;
    let q = [0.01, 0.02];
    let t = 1.0;

    // Exact Price's-theorem limits at |rho| -> 1:
    //  - (0.20, 0.30, K=5, +1): dV/drho -> -25.77760301, d2V/drho2 -> -190.2595
    //  - (0.20, 0.30, K=12, +1): dV/drho -> -25.278627, d2V/drho2 -> -206.9174
    //  - (0.30, 0.20, K=5, +1): dV/drho -> -20.259438, d2V/drho2 -> -94.5790
    //  - (0.25, 0.25, K=5, +1): dV/drho -> -104.412538, d2V/drho2 -> +16803.7102
    //  - (0.20, 0.30, K=5, -1): dV/drho -> -4.476205, d2V/drho2 -> -1.1511
    let boundary_cases = [
        (
            "2root_k5_pos",
            0.20,
            0.30,
            5.0,
            1.0,
            -25.77760301,
            -190.2595,
        ),
        (
            "2root_k12_pos",
            0.20,
            0.30,
            12.0,
            1.0,
            -25.278627,
            -206.9174,
        ),
        ("1root_k5_pos", 0.30, 0.20, 5.0, 1.0, -20.259438, -94.5790),
        (
            "eqvol_k5_pos",
            0.25,
            0.25,
            5.0,
            1.0,
            -104.412538,
            16803.7102,
        ),
        ("anti_k5_neg", 0.20, 0.30, 5.0, -1.0, -4.476205, -1.1511),
    ];

    for (name, sig1, sig2, k, sgn, d1_lim, d2_lim) in boundary_cases {
        for &eps in &[1e-7, 1e-8, 6e-9, 4e-9, 1e-10, 1e-12, 1e-14, 1e-15] {
            let rho = sgn * (1.0 - eps);
            let m_d2 = FactorLevyProcess2D::bivariate_black_scholes(
                Dual2::<1>::from_value(sig1),
                Dual2::from_value(sig2),
                Dual2::<1>::variable(rho, 0),
                Dual2::from_value(r),
                [Dual2::from_value(q[0]), Dual2::from_value(q[1])],
            )
            .unwrap();
            let sp_d2 = SpreadOptionSpec {
                spot1: Dual2::from_value(100.0),
                spot2: Dual2::from_value(95.0),
                weight1: Dual2::from_value(1.0),
                weight2: Dual2::from_value(1.0),
                strike: Dual2::from_value(k),
                expiry: Dual2::from_value(t),
                option_type: OptionType::Call,
            };
            let res = price_spread_hurd_zhou(&m_d2, &sp_d2, &cfg).unwrap();
            let expected_d1 = d1_lim - sgn * eps * d2_lim;
            let d1_tol = if eps <= 1e-8 { 2e-5 } else { 5e-4 };
            let d2_tol = if eps <= 1e-8 { 5e-3 } else { 2e-2 };
            assert!(
                (res.d1[0] - expected_d1).abs() < d1_tol * (1.0 + expected_d1.abs()),
                "{name} eps={eps:.0e} dV/drho mismatch: got={}, expected={expected_d1}",
                res.d1[0]
            );
            assert!(
                (res.d2[0][0] - d2_lim).abs() < d2_tol * (1.0 + d2_lim.abs()),
                "{name} eps={eps:.0e} d2V/drho2 mismatch: got={}, expected={d2_lim}",
                res.d2[0][0]
            );

            // Put shares identical rho derivatives with Call via strike/spot parity.
            let sp_put = SpreadOptionSpec {
                option_type: OptionType::Put,
                ..sp_d2
            };
            let res_put = price_spread_hurd_zhou(&m_d2, &sp_put, &cfg).unwrap();
            assert!((res_put.d1[0] - res.d1[0]).abs() < 1e-11 * (1.0 + res.d1[0].abs()));
            assert!((res_put.d2[0][0] - res.d2[0][0]).abs() < 1e-9 * (1.0 + res.d2[0][0].abs()));

            // Reverse-mode TapeVar dV/drho parity.
            let guard = TapeScope::guard_with_capacity(65_536);
            let rho_t = TapeScope::with_active(|tp| tp.input(rho));
            let m_t = FactorLevyProcess2D::bivariate_black_scholes(
                TapeVar::from_f64(sig1),
                TapeVar::from_f64(sig2),
                rho_t,
                TapeVar::from_f64(r),
                [TapeVar::from_f64(q[0]), TapeVar::from_f64(q[1])],
            )
            .unwrap();
            let sp_t = SpreadOptionSpec {
                spot1: TapeVar::from_f64(100.0),
                spot2: TapeVar::from_f64(95.0),
                weight1: TapeVar::from_f64(1.0),
                weight2: TapeVar::from_f64(1.0),
                strike: TapeVar::from_f64(k),
                expiry: TapeVar::from_f64(t),
                option_type: OptionType::Call,
            };
            let p_t = price_spread_hurd_zhou(&m_t, &sp_t, &cfg).unwrap();
            let adj = TapeScope::gradient_from(p_t);
            assert!(
                (adj.gradient(rho_t) - res.d1[0]).abs() < 1e-10 * (1.0 + res.d1[0].abs()),
                "{name} eps={eps:.0e} TapeVar dV/drho mismatch: tape={}, dual2={}",
                adj.gradient(rho_t),
                res.d1[0]
            );
            if let Some(mut tape) = guard.stop() {
                tape.clear();
            }
        }
    }

    // Cross-check Dual2 mixed partials d2V/(dS1 drho), d2V/(dK drho), d2V/(dsig1 drho) at rho = 1 - 1e-14
    // against central FD of dV/drho.
    let rho0 = 1.0 - 1e-14;
    let m_mix = FactorLevyProcess2D::bivariate_black_scholes(
        Dual2::<4>::variable(0.20, 2),
        Dual2::from_value(0.30),
        Dual2::<4>::variable(rho0, 3),
        Dual2::from_value(r),
        [Dual2::from_value(q[0]), Dual2::from_value(q[1])],
    )
    .unwrap();
    let sp_mix = SpreadOptionSpec {
        spot1: Dual2::<4>::variable(100.0, 0),
        spot2: Dual2::from_value(95.0),
        weight1: Dual2::from_value(1.0),
        weight2: Dual2::from_value(1.0),
        strike: Dual2::<4>::variable(5.0, 1),
        expiry: Dual2::from_value(t),
        option_type: OptionType::Call,
    };
    let v_mix = price_spread_hurd_zhou(&m_mix, &sp_mix, &cfg).unwrap();
    let dv_drho_at = |s1_v: f64, k_v: f64, sig1_v: f64| -> f64 {
        let m = FactorLevyProcess2D::bivariate_black_scholes(
            Dual::<1>::from_value(sig1_v),
            Dual::from_value(0.30),
            Dual::<1>::variable(rho0, 0),
            Dual::from_value(r),
            [Dual::from_value(q[0]), Dual::from_value(q[1])],
        )
        .unwrap();
        let sp = SpreadOptionSpec {
            spot1: Dual::from_value(s1_v),
            spot2: Dual::from_value(95.0),
            weight1: Dual::from_value(1.0),
            weight2: Dual::from_value(1.0),
            strike: Dual::from_value(k_v),
            expiry: Dual::from_value(t),
            option_type: OptionType::Call,
        };
        price_spread_hurd_zhou(&m, &sp, &cfg).unwrap().d[0]
    };
    let fd_s1_rho =
        (dv_drho_at(100.0 + 1e-3, 5.0, 0.20) - dv_drho_at(100.0 - 1e-3, 5.0, 0.20)) / 2e-3;
    let fd_k_rho =
        (dv_drho_at(100.0, 5.0 + 1e-3, 0.20) - dv_drho_at(100.0, 5.0 - 1e-3, 0.20)) / 2e-3;
    let fd_sig1_rho =
        (dv_drho_at(100.0, 5.0, 0.20 + 1e-5) - dv_drho_at(100.0, 5.0, 0.20 - 1e-5)) / 2e-5;
    assert!((v_mix.d2[0][3] - fd_s1_rho).abs() < 1e-5 * (1.0 + fd_s1_rho.abs()));
    assert!((v_mix.d2[1][3] - fd_k_rho).abs() < 1e-5 * (1.0 + fd_k_rho.abs()));
    assert!((v_mix.d2[2][3] - fd_sig1_rho).abs() < 1e-5 * (1.0 + fd_sig1_rho.abs()));

    // Verify PartialEq transparency between bivariate_black_scholes and manual FactorLevyProcess2D::new.
    let bs_auto = FactorLevyProcess2D::bivariate_black_scholes(0.20, 0.30, 0.60, r, q).unwrap();
    let bs_manual = FactorLevyProcess2D::new(
        vec![BlackScholesLevy { sigma: 1.0 }],
        vec![[0.20, 0.60 * 0.30]],
        [
            BlackScholesLevy { sigma: 0.0 },
            BlackScholesLevy {
                sigma: 0.30 * ((1.0 - 0.60) * (1.0 + 0.60)).sqrt(),
            },
        ],
        r,
        q,
    )
    .unwrap();
    assert_eq!(bs_auto, bs_manual);
}

#[test]
fn single_leg_zero_and_tiny_vol_dual2_vomma_continuity() {
    let cfg = HurdZhouQuadConfig::default();
    let r = 0.03;
    let q = [0.01, 0.02];
    let t = 1.0;

    // Exercise both ITM (spot1=100, K=5) and OTM/swapped-side (spot1=100, K=15 and spot1=120, K=5)
    // branches across Call and Put, vol in {0.0, 5e-13}, rho in {0.0, 0.5}.
    for &(spot1, strike) in &[(100.0, 5.0), (100.0, 15.0), (120.0, 5.0)] {
        for &rho in &[0.0, 0.5] {
            for kind in [OptionType::Call, OptionType::Put] {
                let eval_f = |v1: f64, v2: f64| -> f64 {
                    let m =
                        FactorLevyProcess2D::bivariate_black_scholes(v1, v2, rho, r, q).unwrap();
                    let sp = SpreadOptionSpec {
                        spot1,
                        spot2: 95.0,
                        weight1: 1.0,
                        weight2: 1.0,
                        strike,
                        expiry: t,
                        option_type: kind,
                    };
                    price_spread_hurd_zhou(&m, &sp, &cfg).unwrap()
                };

                // Leg 1 zero/tiny vol: verify Dual2 vega & vomma against right-sided 2nd-order FD
                // and continuity across vol1 = 1e-12 -> 2e-12.
                let h = 1e-4;
                let v1_0 = eval_f(0.0, 0.25);
                let v1_h = eval_f(h, 0.25);
                let v1_2h = eval_f(2.0 * h, 0.25);
                let fd1_leg1 = (-3.0 * v1_0 + 4.0 * v1_h - v1_2h) / (2.0 * h);
                let fd2_leg1 = (v1_0 - 2.0 * v1_h + v1_2h) / (h * h);

                for &vol1 in &[0.0, 5e-13, 2e-12] {
                    let m = FactorLevyProcess2D::bivariate_black_scholes(
                        Dual2::<1>::variable(vol1, 0),
                        Dual2::from_value(0.25),
                        Dual2::from_value(rho),
                        Dual2::from_value(r),
                        [Dual2::from_value(q[0]), Dual2::from_value(q[1])],
                    )
                    .unwrap();
                    let sp = SpreadOptionSpec {
                        spot1: Dual2::from_value(spot1),
                        spot2: Dual2::from_value(95.0),
                        weight1: Dual2::from_value(1.0),
                        weight2: Dual2::from_value(1.0),
                        strike: Dual2::from_value(strike),
                        expiry: Dual2::from_value(t),
                        option_type: kind,
                    };
                    let p = price_spread_hurd_zhou(&m, &sp, &cfg).unwrap();
                    assert!(
                        (p.d1[0] - fd1_leg1).abs() < 1e-4 * (1.0 + fd1_leg1.abs()),
                        "leg1 vol1={vol1:.1e} rho={rho} (S1={spot1},K={strike},{kind:?}) d1 mismatch: ad={}, fd={fd1_leg1}",
                        p.d1[0]
                    );
                    assert!(
                        (p.d2[0][0] - fd2_leg1).abs() < 2e-3 * (1.0 + fd2_leg1.abs()),
                        "leg1 vol1={vol1:.1e} rho={rho} (S1={spot1},K={strike},{kind:?}) vomma mismatch: ad={}, fd={fd2_leg1}",
                        p.d2[0][0]
                    );
                }

                // Leg 2 zero/tiny vol: verify Dual2 vega & vomma and continuity across 1e-12 -> 2e-12.
                let v2_0 = eval_f(0.25, 0.0);
                let v2_h = eval_f(0.25, h);
                let v2_2h = eval_f(0.25, 2.0 * h);
                let fd1_leg2 = (-3.0 * v2_0 + 4.0 * v2_h - v2_2h) / (2.0 * h);
                let fd2_leg2 = (v2_0 - 2.0 * v2_h + v2_2h) / (h * h);

                for &vol2 in &[0.0, 5e-13, 2e-12] {
                    let m = FactorLevyProcess2D::bivariate_black_scholes(
                        Dual2::from_value(0.25),
                        Dual2::<1>::variable(vol2, 0),
                        Dual2::from_value(rho),
                        Dual2::from_value(r),
                        [Dual2::from_value(q[0]), Dual2::from_value(q[1])],
                    )
                    .unwrap();
                    let sp = SpreadOptionSpec {
                        spot1: Dual2::from_value(spot1),
                        spot2: Dual2::from_value(95.0),
                        weight1: Dual2::from_value(1.0),
                        weight2: Dual2::from_value(1.0),
                        strike: Dual2::from_value(strike),
                        expiry: Dual2::from_value(t),
                        option_type: kind,
                    };
                    let p = price_spread_hurd_zhou(&m, &sp, &cfg).unwrap();
                    assert!(
                        (p.d1[0] - fd1_leg2).abs() < 1e-4 * (1.0 + fd1_leg2.abs()),
                        "leg2 vol2={vol2:.1e} rho={rho} (S1={spot1},K={strike},{kind:?}) d1 mismatch: ad={}, fd={fd1_leg2}",
                        p.d1[0]
                    );
                    assert!(
                        (p.d2[0][0] - fd2_leg2).abs() < 2e-3 * (1.0 + fd2_leg2.abs()),
                        "leg2 vol2={vol2:.1e} rho={rho} (S1={spot1},K={strike},{kind:?}) vomma mismatch: ad={}, fd={fd2_leg2}",
                        p.d2[0][0]
                    );
                }
            }
        }
    }

    // Reverse-mode TapeVar vega parity at vol = 0.0 and 5e-13 for both legs at rho = 0.5.
    for &vol_tiny in &[0.0, 5e-13] {
        let guard = TapeScope::guard_with_capacity(65_536);
        let v1_t = TapeScope::with_active(|tp| tp.input(vol_tiny));
        let m1_t = FactorLevyProcess2D::bivariate_black_scholes(
            v1_t,
            TapeVar::from_f64(0.25),
            TapeVar::from_f64(0.5),
            TapeVar::from_f64(r),
            [TapeVar::from_f64(q[0]), TapeVar::from_f64(q[1])],
        )
        .unwrap();
        let sp_t = SpreadOptionSpec {
            spot1: TapeVar::from_f64(100.0),
            spot2: TapeVar::from_f64(95.0),
            weight1: TapeVar::from_f64(1.0),
            weight2: TapeVar::from_f64(1.0),
            strike: TapeVar::from_f64(5.0),
            expiry: TapeVar::from_f64(t),
            option_type: OptionType::Call,
        };
        let p1_t = price_spread_hurd_zhou(&m1_t, &sp_t, &cfg).unwrap();
        let adj1 = TapeScope::gradient_from(p1_t);
        let m1_d = FactorLevyProcess2D::bivariate_black_scholes(
            Dual::<1>::variable(vol_tiny, 0),
            Dual::from_value(0.25),
            Dual::from_value(0.5),
            Dual::from_value(r),
            [Dual::from_value(q[0]), Dual::from_value(q[1])],
        )
        .unwrap();
        let sp_d = SpreadOptionSpec {
            spot1: Dual::from_value(100.0),
            spot2: Dual::from_value(95.0),
            weight1: Dual::from_value(1.0),
            weight2: Dual::from_value(1.0),
            strike: Dual::from_value(5.0),
            expiry: Dual::from_value(t),
            option_type: OptionType::Call,
        };
        let p1_d = price_spread_hurd_zhou(&m1_d, &sp_d, &cfg).unwrap();
        assert!((adj1.gradient(v1_t) - p1_d.d[0]).abs() < 1e-11);

        let v2_t = TapeScope::with_active(|tp| tp.input(vol_tiny));
        let m2_t = FactorLevyProcess2D::bivariate_black_scholes(
            TapeVar::from_f64(0.25),
            v2_t,
            TapeVar::from_f64(0.5),
            TapeVar::from_f64(r),
            [TapeVar::from_f64(q[0]), TapeVar::from_f64(q[1])],
        )
        .unwrap();
        let p2_t = price_spread_hurd_zhou(&m2_t, &sp_t, &cfg).unwrap();
        let adj2 = TapeScope::gradient_from(p2_t);
        let m2_d = FactorLevyProcess2D::bivariate_black_scholes(
            Dual::from_value(0.25),
            Dual::<1>::variable(vol_tiny, 0),
            Dual::from_value(0.5),
            Dual::from_value(r),
            [Dual::from_value(q[0]), Dual::from_value(q[1])],
        )
        .unwrap();
        let p2_d = price_spread_hurd_zhou(&m2_d, &sp_d, &cfg).unwrap();
        assert!((adj2.gradient(v2_t) - p2_d.d[0]).abs() < 1e-11);

        if let Some(mut tape) = guard.stop() {
            tape.clear();
        }
    }
}

#[test]
fn exact_bs_params_cache_invalidates_on_public_field_mutations() {
    let cfg = HurdZhouQuadConfig::default();

    // 1. Primal f64 mutation in tiny-variance regime (1e-8 -> 1e-7) and at rho = 1.0.
    let mut m_tiny =
        FactorLevyProcess2D::bivariate_black_scholes(1e-8, 1e-8, 0.0, 0.0, [0.0, 0.0]).unwrap();
    m_tiny.idiosyncratic[1].sigma = 1e-7;
    let m_tiny_ref = FactorLevyProcess2D::new(
        vec![BlackScholesLevy { sigma: 1.0 }],
        vec![[1e-8, 0.0]],
        [
            BlackScholesLevy { sigma: 0.0 },
            BlackScholesLevy { sigma: 1e-7 },
        ],
        0.0,
        [0.0, 0.0],
    )
    .unwrap();
    assert_eq!(m_tiny, m_tiny_ref);
    let cov_mut = m_tiny.covariance(1.0).unwrap();
    let cov_ref = m_tiny_ref.covariance(1.0).unwrap();
    assert!((cov_mut.0 - cov_ref.0).abs() <= 1e-28);
    assert!((cov_mut.1 - cov_ref.1).abs() <= 1e-28);
    assert!((cov_mut.2 - 1e-14).abs() <= 1e-28 && (cov_mut.2 - cov_ref.2).abs() <= 1e-28);

    let sp_atm = SpreadOptionSpec {
        spot1: 100.0,
        spot2: 90.0,
        weight1: 1.0,
        weight2: 1.0,
        strike: 10.0,
        expiry: 1.0,
        option_type: OptionType::Call,
    };
    let p_mut = price_spread_hurd_zhou(&m_tiny, &sp_atm, &cfg).unwrap();
    let p_ref = price_spread_hurd_zhou(&m_tiny_ref, &sp_atm, &cfg).unwrap();
    assert!(
        (p_mut - p_ref).abs() <= 1e-13 && (p_mut - 3.612_576e-6).abs() < 1e-9,
        "mutated f64 spread price stale: got={p_mut:.12e}, ref={p_ref:.12e}"
    );
    let ex_mut =
        price_exchange_levy_margrabe(&m_tiny, 100.0, 100.0, 1.0, 1.0, 1.0, OptionType::Call)
            .unwrap();
    let ex_ref =
        price_exchange_levy_margrabe(&m_tiny_ref, 100.0, 100.0, 1.0, 1.0, 1.0, OptionType::Call)
            .unwrap();
    // At equal forwards, Margrabe reduces to F * erf(sqrt(variance / 8)).
    let ex_atm = 100.0 * Real::erf(1e-8_f64.hypot(1e-7) / 8.0_f64.sqrt());
    assert!(
        (ex_mut - ex_ref).abs() <= 1e-13 && (ex_mut - ex_atm).abs() < 1e-19,
        "mutated f64 exchange price stale: got={ex_mut:.12e}, ref={ex_ref:.12e}"
    );

    let mut m_rho1 =
        FactorLevyProcess2D::bivariate_black_scholes(0.20, 0.30, 1.0, 0.03, [0.01, 0.02]).unwrap();
    m_rho1.idiosyncratic[1].sigma = 1e-7;
    assert!((m_rho1.covariance(1.0).unwrap().2 - (0.09 + 1e-14)).abs() <= 1e-20);

    // Factor sigma and structural length mutations must invalidate cache.
    let mut m_fac =
        FactorLevyProcess2D::bivariate_black_scholes(0.20, 0.30, 0.5, 0.03, [0.01, 0.02]).unwrap();
    m_fac.factors[0].sigma = 2.0;
    assert!((m_fac.covariance(1.0).unwrap().0 - 0.16).abs() < 1e-14);
    m_fac.factors.push(BlackScholesLevy { sigma: 1.0 });
    m_fac.loadings.push([0.10, 0.10]);
    assert!((m_fac.covariance(1.0).unwrap().0 - 0.17).abs() < 1e-14);

    // 2. Passive -> active and lane-changed Dual / Dual2 public field mutations.
    let mut m_d = FactorLevyProcess2D::bivariate_black_scholes(
        Dual::<2>::from_value(0.20),
        Dual::from_value(0.30),
        Dual::from_value(0.60),
        Dual::from_value(0.03),
        [Dual::from_value(0.01), Dual::from_value(0.02)],
    )
    .unwrap();
    m_d.loadings[0][0] = Dual::variable(0.20, 0);
    let m_d_ref = FactorLevyProcess2D::new(
        m_d.factors.clone(),
        m_d.loadings.clone(),
        m_d.idiosyncratic,
        m_d.risk_free_rate,
        m_d.dividend_yields,
    )
    .unwrap();
    assert_eq!(m_d, m_d_ref);
    assert!((m_d.covariance(Dual::from_value(1.0)).unwrap().0.d[0] - 0.4).abs() < 1e-14);
    let sp_d = SpreadOptionSpec {
        spot1: Dual::<2>::from_value(100.0),
        spot2: Dual::from_value(95.0),
        weight1: Dual::from_value(1.0),
        weight2: Dual::from_value(1.0),
        strike: Dual::from_value(5.0),
        expiry: Dual::from_value(1.0),
        option_type: OptionType::Call,
    };
    let p_d = price_spread_hurd_zhou(&m_d, &sp_d, &cfg).unwrap();
    let p_d_ref = price_spread_hurd_zhou(&m_d_ref, &sp_d, &cfg).unwrap();
    assert!(
        (p_d.d[0] - p_d_ref.d[0]).abs() < 1e-11 && p_d.d[0].abs() > 4.0,
        "Dual loading mutation returned stale cache: got={}, ref={}",
        p_d.d[0],
        p_d_ref.d[0]
    );
    // Active -> different lane mutation.
    let mut m_d_lane = FactorLevyProcess2D::bivariate_black_scholes(
        Dual::<2>::variable(0.20, 0),
        Dual::from_value(0.30),
        Dual::from_value(0.60),
        Dual::from_value(0.03),
        [Dual::from_value(0.01), Dual::from_value(0.02)],
    )
    .unwrap();
    m_d_lane.loadings[0][0] = Dual::variable(0.20, 1);
    let p_d_lane = price_spread_hurd_zhou(&m_d_lane, &sp_d, &cfg).unwrap();
    assert!(p_d_lane.d[0].abs() < 1e-14);
    assert!((p_d_lane.d[1] - p_d_ref.d[0]).abs() < 1e-11);

    // Zero-sigma idiosyncratic passive -> active Dual2 mutation must invalidate cache.
    let mut m_d2 = FactorLevyProcess2D::bivariate_black_scholes(
        Dual2::<1>::from_value(0.20),
        Dual2::from_value(0.30),
        Dual2::from_value(0.60),
        Dual2::from_value(0.03),
        [Dual2::from_value(0.01), Dual2::from_value(0.02)],
    )
    .unwrap();
    m_d2.idiosyncratic[0].sigma = Dual2::variable(0.0, 0);
    assert!((m_d2.covariance(Dual2::from_value(1.0)).unwrap().0.d2[0][0] - 2.0).abs() < 1e-14);

    // 3. TapeVar passive -> active mutation AND active node replacement (same primal, new node).
    let guard = TapeScope::guard_with_capacity(262_144);
    let a0_act = TapeScope::with_active(|tp| tp.input(0.20));
    let mut m_t = FactorLevyProcess2D::bivariate_black_scholes(
        TapeVar::from_f64(0.20),
        TapeVar::from_f64(0.30),
        TapeVar::from_f64(0.60),
        TapeVar::from_f64(0.03),
        [TapeVar::from_f64(0.01), TapeVar::from_f64(0.02)],
    )
    .unwrap();
    m_t.loadings[0][0] = a0_act;
    let sp_t = SpreadOptionSpec {
        spot1: TapeVar::from_f64(100.0),
        spot2: TapeVar::from_f64(95.0),
        weight1: TapeVar::from_f64(1.0),
        weight2: TapeVar::from_f64(1.0),
        strike: TapeVar::from_f64(5.0),
        expiry: TapeVar::from_f64(1.0),
        option_type: OptionType::Call,
    };
    let cov_t = m_t.covariance(TapeVar::from_f64(1.0)).unwrap().0;
    let adj_cov = TapeScope::gradient_from(cov_t);
    assert!((adj_cov.gradient(a0_act) - 0.4).abs() < 1e-14);
    let p_t = price_spread_hurd_zhou(&m_t, &sp_t, &cfg).unwrap();
    let adj_p = TapeScope::gradient_from(p_t);
    assert!(
        (adj_p.gradient(a0_act) - p_d_ref.d[0]).abs() < 1e-10,
        "TapeVar passive->active mutation stale: got={}, ref={}",
        adj_p.gradient(a0_act),
        p_d_ref.d[0]
    );

    let orig_node = TapeScope::with_active(|tp| tp.input(0.20));
    let repl_node = TapeScope::with_active(|tp| tp.input(0.20));
    let mut m_repl = FactorLevyProcess2D::bivariate_black_scholes(
        orig_node,
        TapeVar::from_f64(0.30),
        TapeVar::from_f64(0.60),
        TapeVar::from_f64(0.03),
        [TapeVar::from_f64(0.01), TapeVar::from_f64(0.02)],
    )
    .unwrap();
    m_repl.loadings[0][0] = repl_node;
    let p_repl = price_spread_hurd_zhou(&m_repl, &sp_t, &cfg).unwrap();
    let adj_repl = TapeScope::gradient_from(p_repl);
    assert!(adj_repl.gradient(orig_node).abs() < 1e-14);
    assert!((adj_repl.gradient(repl_node) - p_d_ref.d[0]).abs() < 1e-10);
    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}

#[test]
fn conditional_z1_high_rho_primal_continuity_and_dual2_partials() {
    let cfg = HurdZhouQuadConfig::default();
    let r = 0.03;
    let q = [0.01, 0.02];
    let t = 1.0;
    let df = (-r * t).exp();
    let vol2 = 0.25;
    let rhos = [0.99, 0.999, 0.99999, 1.0 - 6e-9, -(1.0 - 6e-9)];

    // 1. OTM Call & Put (spot1=100, spot2=95, K=60) at vol1 in {2e-12, 1e-10}:
    //    verify primal accuracy against exact vol1=0 Black-Scholes put on leg 2 and parity.
    let f1_100 = 100.0 * ((r - q[0]) * t).exp();
    let f2_95 = 95.0 * ((r - q[1]) * t).exp();
    let keff_60 = f1_100 - 60.0;
    let d1_60 = (f2_95 / keff_60).ln() / vol2 + 0.5 * vol2;
    let exact_k60_call = df * (keff_60 * (vol2 - d1_60).norm_cdf() - f2_95 * (-d1_60).norm_cdf());
    for &rho in &rhos {
        for &vol1 in &[2e-12, 1e-10] {
            let m = FactorLevyProcess2D::bivariate_black_scholes(vol1, vol2, rho, r, q).unwrap();
            let sp_c = SpreadOptionSpec {
                spot1: 100.0,
                spot2: 95.0,
                weight1: 1.0,
                weight2: 1.0,
                strike: 60.0,
                expiry: t,
                option_type: OptionType::Call,
            };
            let sp_p = SpreadOptionSpec {
                option_type: OptionType::Put,
                ..sp_c
            };
            let c = price_spread_hurd_zhou(&m, &sp_c, &cfg).unwrap();
            let p = price_spread_hurd_zhou(&m, &sp_p, &cfg).unwrap();
            assert!(
                (c - exact_k60_call).abs() < 1e-8,
                "OTM K=60 mismatch (rho={rho:.12}, vol1={vol1:.1e}): got={c:.12e}, exact={exact_k60_call:.12e}"
            );
            let parity = c - p - df * (f1_100 - f2_95 - 60.0);
            assert!(parity.abs() < 1e-12);
        }
    }

    // 2. Continuity across vol1 = 1e-12 -> 2e-12 for primal, Dual2 vega, Dual2 vomma d2V/dvol1^2,
    //    and Dual2 mixed partial d2V/(dvol1 drho) on (100, 60), (130, 5), and (100, 5).
    for &(spot1, strike) in &[(100.0, 60.0), (130.0, 5.0), (100.0, 5.0)] {
        for &rho in &rhos {
            for kind in [OptionType::Call, OptionType::Put] {
                let eval_d2 = |v1: f64| -> Dual2<2> {
                    let m = FactorLevyProcess2D::bivariate_black_scholes(
                        Dual2::<2>::variable(v1, 0),
                        Dual2::from_value(vol2),
                        Dual2::<2>::variable(rho, 1),
                        Dual2::from_value(r),
                        [Dual2::from_value(q[0]), Dual2::from_value(q[1])],
                    )
                    .unwrap();
                    let sp = SpreadOptionSpec {
                        spot1: Dual2::from_value(spot1),
                        spot2: Dual2::from_value(95.0),
                        weight1: Dual2::from_value(1.0),
                        weight2: Dual2::from_value(1.0),
                        strike: Dual2::from_value(strike),
                        expiry: Dual2::from_value(t),
                        option_type: kind,
                    };
                    price_spread_hurd_zhou(&m, &sp, &cfg).unwrap()
                };
                let p_1 = eval_d2(1e-12);
                let p_2 = eval_d2(2e-12);
                assert!(
                    (p_2.val - p_1.val).abs() < 1e-9,
                    "primal jump across 1e-12->2e-12 (S1={spot1},K={strike},rho={rho:.12},{kind:?}): p1={}, p2={}",
                    p_1.val,
                    p_2.val
                );
                assert!(
                    (p_2.d1[0] - p_1.d1[0]).abs() < 1e-5 * (1.0 + p_1.d1[0].abs()),
                    "vega jump across 1e-12->2e-12 (S1={spot1},K={strike},rho={rho:.12},{kind:?}): d1_1={}, d1_2={}",
                    p_1.d1[0],
                    p_2.d1[0]
                );
                assert!(
                    (p_2.d2[0][0] - p_1.d2[0][0]).abs() < 1e-4 * (1.0 + p_1.d2[0][0].abs()),
                    "vomma jump across 1e-12->2e-12 (S1={spot1},K={strike},rho={rho:.12},{kind:?}): v1={}, v2={}",
                    p_1.d2[0][0],
                    p_2.d2[0][0]
                );
                assert!(
                    (p_2.d2[0][1] - p_1.d2[0][1]).abs() < 1e-4 * (1.0 + p_1.d2[0][1].abs()),
                    "mixed d2V/(dvol1 drho) jump (S1={spot1},K={strike},rho={rho:.12},{kind:?}): m1={}, m2={}",
                    p_1.d2[0][1],
                    p_2.d2[0][1]
                );
            }
        }
    }

    // 3. TapeVar parity at vol1 = 2e-12 across rho = 0.99999 and 1 - 6e-9, plus z_k inside domain.
    for &rho in &[0.99999, 1.0 - 6e-9] {
        let guard = TapeScope::guard_with_capacity(262_144);
        let v1_t = TapeScope::with_active(|tp| tp.input(2e-12));
        let rho_t = TapeScope::with_active(|tp| tp.input(rho));
        let m_t = FactorLevyProcess2D::bivariate_black_scholes(
            v1_t,
            TapeVar::from_f64(vol2),
            rho_t,
            TapeVar::from_f64(r),
            [TapeVar::from_f64(q[0]), TapeVar::from_f64(q[1])],
        )
        .unwrap();
        let sp_t = SpreadOptionSpec {
            spot1: TapeVar::from_f64(130.0),
            spot2: TapeVar::from_f64(95.0),
            weight1: TapeVar::from_f64(1.0),
            weight2: TapeVar::from_f64(1.0),
            strike: TapeVar::from_f64(5.0),
            expiry: TapeVar::from_f64(t),
            option_type: OptionType::Call,
        };
        let p_t = price_spread_hurd_zhou(&m_t, &sp_t, &cfg).unwrap();
        let adj = TapeScope::gradient_from(p_t);

        let m_d = FactorLevyProcess2D::bivariate_black_scholes(
            Dual::<2>::variable(2e-12, 0),
            Dual::from_value(vol2),
            Dual::<2>::variable(rho, 1),
            Dual::from_value(r),
            [Dual::from_value(q[0]), Dual::from_value(q[1])],
        )
        .unwrap();
        let sp_d = SpreadOptionSpec {
            spot1: Dual::from_value(130.0),
            spot2: Dual::from_value(95.0),
            weight1: Dual::from_value(1.0),
            weight2: Dual::from_value(1.0),
            strike: Dual::from_value(5.0),
            expiry: Dual::from_value(t),
            option_type: OptionType::Call,
        };
        let p_d = price_spread_hurd_zhou(&m_d, &sp_d, &cfg).unwrap();
        assert!((adj.gradient(v1_t) - p_d.d[0]).abs() < 1e-8 * (1.0 + p_d.d[0].abs()));
        assert!((adj.gradient(rho_t) - p_d.d[1]).abs() < 1e-8 * (1.0 + p_d.d[1].abs()));
        if let Some(mut tape) = guard.stop() {
            tape.clear();
        }
    }

    // Active-domain boundary z_k inside (z_lo, z_hi) when F1 ~= K.
    let m_zk = FactorLevyProcess2D::bivariate_black_scholes(2e-12, vol2, 0.99, r, q).unwrap();
    let sp_zk = SpreadOptionSpec {
        spot1: 100.0,
        spot2: 95.0,
        weight1: 1.0,
        weight2: 1.0,
        strike: f1_100,
        expiry: t,
        option_type: OptionType::Call,
    };
    let c_zk = price_spread_hurd_zhou(&m_zk, &sp_zk, &cfg).unwrap();
    let p_zk = price_spread_hurd_zhou(
        &m_zk,
        &SpreadOptionSpec {
            option_type: OptionType::Put,
            ..sp_zk
        },
        &cfg,
    )
    .unwrap();
    assert!((0.0..1e-12).contains(&c_zk));
    assert!((c_zk - p_zk - df * (f1_100 - f2_95 - f1_100)).abs() < 1e-12);

    // Symmetric leg-2 tiny vol at high rho = 1 - 6e-9: Dual2 vomma & mixed partial continuity.
    let eval_leg2_d2 = |v2: f64| -> Dual2<2> {
        let m = FactorLevyProcess2D::bivariate_black_scholes(
            Dual2::from_value(vol2),
            Dual2::<2>::variable(v2, 0),
            Dual2::<2>::variable(1.0 - 6e-9, 1),
            Dual2::from_value(r),
            [Dual2::from_value(q[0]), Dual2::from_value(q[1])],
        )
        .unwrap();
        let sp = SpreadOptionSpec {
            spot1: Dual2::from_value(130.0),
            spot2: Dual2::from_value(95.0),
            weight1: Dual2::from_value(1.0),
            weight2: Dual2::from_value(1.0),
            strike: Dual2::from_value(5.0),
            expiry: Dual2::from_value(t),
            option_type: OptionType::Call,
        };
        price_spread_hurd_zhou(&m, &sp, &cfg).unwrap()
    };
    let l2_1 = eval_leg2_d2(1e-12);
    let l2_2 = eval_leg2_d2(2e-12);
    assert!((l2_2.val - l2_1.val).abs() < 1e-9);
    assert!((l2_2.d1[0] - l2_1.d1[0]).abs() < 1e-5 * (1.0 + l2_1.d1[0].abs()));
    assert!((l2_2.d2[0][0] - l2_1.d2[0][0]).abs() < 1e-4 * (1.0 + l2_1.d2[0][0].abs()));
    assert!((l2_2.d2[0][1] - l2_1.d2[0][1]).abs() < 1e-4 * (1.0 + l2_1.d2[0][1].abs()));
}

#[test]
fn both_legs_tiny_vol_primal_monotonicity_and_ad_continuity() {
    let cfg = HurdZhouQuadConfig::default();
    let r = 0.03;
    let q = [0.01, 0.02];
    let t = 1.0;
    let df = (-r * t).exp();

    // Exact Bachelier limit for tiny-vol lognormal spread (O(vol^2) = O(1e-24) relative gap).
    let bachelier_spread_jets = |s1: f64,
                                 s2: f64,
                                 k: f64,
                                 v1: f64,
                                 v2: f64,
                                 rho: f64,
                                 kind: OptionType|
     -> (f64, f64, f64) {
        let f1 = s1 * ((r - q[0]) * t).exp();
        let f2 = s2 * ((r - q[1]) * t).exp();
        let mu = f1 - f2 - k;
        let sig_s = (f1 * f1 * v1 * v1 * t - 2.0 * rho * f1 * f2 * v1 * v2 * t
            + f2 * f2 * v2 * v2 * t)
            .sqrt();
        let z = mu / sig_s;
        let phi = z.norm_pdf();
        let call = df * (mu * z.norm_cdf() + sig_s * phi);
        let price = if kind.is_call() { call } else { call - df * mu };
        let h1 = (f1 * f1 * v1 * t - rho * f1 * f2 * v2 * t) / sig_s;
        let vega1 = df * phi * h1;
        let vomma1 = df * phi * (f1 * f1 * t / sig_s + (h1 * h1 / sig_s) * (z * z - 1.0));
        (price, vega1, vomma1)
    };

    let f1_100 = 100.0 * ((r - q[0]) * t).exp();
    let f2_95 = 95.0 * ((r - q[1]) * t).exp();
    let k_sym_atm = f1_100 - f2_95; // ~6.06536813

    let f1_1000 = 1000.0 * ((r - q[0]) * t).exp();
    let f2_100 = 100.0 * ((r - q[1]) * t).exp();
    let k_scaled_atm = f1_1000 - f2_100; // ~919.196323

    let cases = [
        ("sym_atm_rho0", 100.0, 95.0, k_sym_atm, 2e-12, 0.0),
        (
            "sym_near_otm_rho0",
            100.0,
            95.0,
            k_sym_atm + 1e-10,
            2e-12,
            0.0,
        ),
        ("scaled_atm_rho0", 1000.0, 100.0, k_scaled_atm, 1.5e-12, 0.0),
        ("sym_atm_rho05", 100.0, 95.0, k_sym_atm, 2e-12, 0.5),
        ("sym_atm_rho099", 100.0, 95.0, k_sym_atm, 2e-12, 0.99),
    ];

    for (name, spot1, spot2, strike, vol2, rho) in cases {
        for kind in [OptionType::Call, OptionType::Put] {
            let mut prev_price: Option<f64> = None;
            let mut prev_vomma: Option<f64> = None;
            for &vol1 in &[1.00e-12, 1.01e-12] {
                let (ref_p, ref_v1, ref_vomma1) =
                    bachelier_spread_jets(spot1, spot2, strike, vol1, vol2, rho, kind);

                let m_d2 = FactorLevyProcess2D::bivariate_black_scholes(
                    Dual2::<1>::variable(vol1, 0),
                    Dual2::from_value(vol2),
                    Dual2::from_value(rho),
                    Dual2::from_value(r),
                    [Dual2::from_value(q[0]), Dual2::from_value(q[1])],
                )
                .unwrap();
                let sp_d2 = SpreadOptionSpec {
                    spot1: Dual2::from_value(spot1),
                    spot2: Dual2::from_value(spot2),
                    weight1: Dual2::from_value(1.0),
                    weight2: Dual2::from_value(1.0),
                    strike: Dual2::from_value(strike),
                    expiry: Dual2::from_value(t),
                    option_type: kind,
                };
                let got_d2 = price_spread_hurd_zhou(&m_d2, &sp_d2, &cfg).unwrap();

                assert!(
                    (got_d2.val - ref_p).abs() < 1e-8 * ref_p.abs().max(1e-15),
                    "{name} ({kind:?}) vol1={vol1:.2e} primal mismatch: got={:.12e}, ref={ref_p:.12e}",
                    got_d2.val
                );
                assert!(
                    (got_d2.d1[0] - ref_v1).abs() < 1e-6 * (1.0 + ref_v1.abs()),
                    "{name} ({kind:?}) vol1={vol1:.2e} Dual2 vega mismatch: got={:.12e}, ref={ref_v1:.12e}",
                    got_d2.d1[0]
                );
                assert!(
                    (got_d2.d2[0][0] - ref_vomma1).abs() < 1e-5 * (1.0 + ref_vomma1.abs()),
                    "{name} ({kind:?}) vol1={vol1:.2e} Dual2 vomma mismatch: got={:.12e}, ref={ref_vomma1:.12e}",
                    got_d2.d2[0][0]
                );

                // Dual & TapeVar vega parity.
                let m_d1 = FactorLevyProcess2D::bivariate_black_scholes(
                    Dual::<1>::variable(vol1, 0),
                    Dual::from_value(vol2),
                    Dual::from_value(rho),
                    Dual::from_value(r),
                    [Dual::from_value(q[0]), Dual::from_value(q[1])],
                )
                .unwrap();
                let sp_d1 = SpreadOptionSpec {
                    spot1: Dual::from_value(spot1),
                    spot2: Dual::from_value(spot2),
                    weight1: Dual::from_value(1.0),
                    weight2: Dual::from_value(1.0),
                    strike: Dual::from_value(strike),
                    expiry: Dual::from_value(t),
                    option_type: kind,
                };
                let got_d1 = price_spread_hurd_zhou(&m_d1, &sp_d1, &cfg).unwrap();
                assert!((got_d1.d[0] - got_d2.d1[0]).abs() < 1e-9 * (1.0 + got_d2.d1[0].abs()));

                let guard = TapeScope::guard_with_capacity(262_144);
                let v1_t = TapeScope::with_active(|tp| tp.input(vol1));
                let m_t = FactorLevyProcess2D::bivariate_black_scholes(
                    v1_t,
                    TapeVar::from_f64(vol2),
                    TapeVar::from_f64(rho),
                    TapeVar::from_f64(r),
                    [TapeVar::from_f64(q[0]), TapeVar::from_f64(q[1])],
                )
                .unwrap();
                let sp_t = SpreadOptionSpec {
                    spot1: TapeVar::from_f64(spot1),
                    spot2: TapeVar::from_f64(spot2),
                    weight1: TapeVar::from_f64(1.0),
                    weight2: TapeVar::from_f64(1.0),
                    strike: TapeVar::from_f64(strike),
                    expiry: TapeVar::from_f64(t),
                    option_type: kind,
                };
                let p_t = price_spread_hurd_zhou(&m_t, &sp_t, &cfg).unwrap();
                let adj = TapeScope::gradient_from(p_t);
                assert!(
                    (adj.gradient(v1_t) - got_d2.d1[0]).abs() < 1e-8 * (1.0 + got_d2.d1[0].abs()),
                    "{name} ({kind:?}) TapeVar vega mismatch: tape={}, dual2={}",
                    adj.gradient(v1_t),
                    got_d2.d1[0]
                );
                if let Some(mut tape) = guard.stop() {
                    tape.clear();
                }

                if let Some(p0) = prev_price
                    && rho == 0.0
                {
                    assert!(
                        got_d2.val > p0,
                        "{name} ({kind:?}) violated vega monotonicity: V(1.01e-12)={} <= V(1.00e-12)={p0}",
                        got_d2.val
                    );
                }
                if let Some(v0) = prev_vomma {
                    assert!(
                        (got_d2.d2[0][0] - v0).abs() < 0.05 * v0.abs().max(1.0),
                        "{name} ({kind:?}) Dual2 vomma discontinuous across 1.00e-12->1.01e-12: v0={v0:.6e}, v1={:.6e}",
                        got_d2.d2[0][0]
                    );
                }
                prev_price = Some(got_d2.val);
                prev_vomma = Some(got_d2.d2[0][0]);
            }
        }
    }
}

#[test]
fn non_cached_pure_gaussian_referential_transparency_and_tiny_vol_ad() {
    let cfg = HurdZhouQuadConfig::default();
    let r = 0.03;
    let q = [0.01, 0.02];
    let t = 1.0;
    let vol1_tiny = 2e-12;
    let vol2_norm = 0.25;
    let rhos = [-0.60, 0.30, 0.51, 0.99, 0.99999, 1.0 - 6e-9, -(1.0 - 6e-9)];

    let spec_d2 = |s1: f64, k: f64, kind: OptionType| SpreadOptionSpec {
        spot1: Dual2::<2>::from_value(s1),
        spot2: Dual2::from_value(95.0),
        weight1: Dual2::from_value(1.0),
        weight2: Dual2::from_value(1.0),
        strike: Dual2::from_value(k),
        expiry: Dual2::from_value(t),
        option_type: kind,
    };

    let assert_d2_match = |label: &str, got: Dual2<2>, want: Dual2<2>, tol: f64, d2_11_tol: f64| {
        assert!(
            (got.val - want.val).abs() <= tol * (1.0 + want.val.abs()),
            "{label}: val mismatch got={:.15e}, want={:.15e}",
            got.val,
            want.val
        );
        for i in 0..2 {
            assert!(
                (got.d1[i] - want.d1[i]).abs() <= tol * (1.0 + want.d1[i].abs()),
                "{label}: d1[{i}] mismatch got={:.15e}, want={:.15e}",
                got.d1[i],
                want.d1[i]
            );
            for j in 0..2 {
                let entry_tol = if i == 1 && j == 1 { d2_11_tol } else { tol };
                assert!(
                    (got.d2[i][j] - want.d2[i][j]).abs() <= entry_tol * (1.0 + want.d2[i][j].abs()),
                    "{label}: d2[{i}][{j}] mismatch got={:.15e}, want={:.15e}",
                    got.d2[i][j],
                    want.d2[i][j]
                );
            }
        }
    };

    // 1. 1-factor single_factor, new, MultiAssetFactorLevy::pair_view, and LevyComponent wrapper
    //    matching unmutated bivariate_black_scholes across Dual2 and TapeVar.
    for &rho in &rhos {
        for kind in [OptionType::Call, OptionType::Put] {
            let v1 = Dual2::<2>::variable(vol1_tiny, 0);
            let v2 = Dual2::<2>::from_value(vol2_norm);
            let rho_d = Dual2::<2>::variable(rho, 1);
            let r_d = Dual2::<2>::from_value(r);
            let q_d = [Dual2::<2>::from_value(q[0]), Dual2::<2>::from_value(q[1])];
            let sp = spec_d2(130.0, 5.0, kind);

            let m_bs =
                FactorLevyProcess2D::bivariate_black_scholes(v1, v2, rho_d, r_d, q_d).unwrap();
            let y1_sig = v2 * ((Dual2::one() - rho_d) * (Dual2::one() + rho_d)).sqrt();
            let m_sf = FactorLevyProcess2D::single_factor(
                BlackScholesLevy {
                    sigma: Dual2::one(),
                },
                [v1, rho_d * v2],
                [
                    BlackScholesLevy {
                        sigma: Dual2::zero(),
                    },
                    BlackScholesLevy { sigma: y1_sig },
                ],
                r_d,
                q_d,
            )
            .unwrap();
            assert_eq!(m_bs, m_sf);

            let multi = MultiAssetFactorLevy::new(
                vec![LevyComponent::from(BlackScholesLevy {
                    sigma: Dual2::one(),
                })],
                vec![vec![v1], vec![rho_d * v2]],
                vec![
                    LevyComponent::from(BlackScholesLevy {
                        sigma: Dual2::zero(),
                    }),
                    LevyComponent::from(BlackScholesLevy { sigma: y1_sig }),
                ],
                r_d,
                vec![q_d[0], q_d[1]],
            )
            .unwrap();
            let m_pv = multi.pair_view(0, 1).unwrap();

            let p_bs = price_spread_hurd_zhou(&m_bs, &sp, &cfg).unwrap();
            let p_sf = price_spread_hurd_zhou(&m_sf, &sp, &cfg).unwrap();
            let p_pv = price_spread_hurd_zhou(&m_pv, &sp, &cfg).unwrap();
            assert_d2_match(&format!("sf rho={rho} {kind:?}"), p_sf, p_bs, 1e-11, 1e-11);
            assert_d2_match(
                &format!("pair_view rho={rho} {kind:?}"),
                p_pv,
                p_bs,
                1e-11,
                1e-11,
            );
        }

        // Dual and TapeVar vega/rho parity on single_factor at vol1 = 2e-12.
        let v1_d1 = Dual::<2>::variable(vol1_tiny, 0);
        let v2_d1 = Dual::<2>::from_value(vol2_norm);
        let rho_d1 = Dual::<2>::variable(rho, 1);
        let r_d1 = Dual::<2>::from_value(r);
        let q_d1 = [Dual::<2>::from_value(q[0]), Dual::<2>::from_value(q[1])];
        let sp_d1 = SpreadOptionSpec {
            spot1: Dual::from_value(130.0),
            spot2: Dual::from_value(95.0),
            weight1: Dual::from_value(1.0),
            weight2: Dual::from_value(1.0),
            strike: Dual::from_value(5.0),
            expiry: Dual::from_value(t),
            option_type: OptionType::Call,
        };
        let m_bs_d1 =
            FactorLevyProcess2D::bivariate_black_scholes(v1_d1, v2_d1, rho_d1, r_d1, q_d1).unwrap();
        let m_sf_d1 = FactorLevyProcess2D::single_factor(
            BlackScholesLevy { sigma: Dual::one() },
            [v1_d1, rho_d1 * v2_d1],
            [
                BlackScholesLevy {
                    sigma: Dual::zero(),
                },
                BlackScholesLevy {
                    sigma: v2_d1 * ((Dual::one() - rho_d1) * (Dual::one() + rho_d1)).sqrt(),
                },
            ],
            r_d1,
            q_d1,
        )
        .unwrap();
        let p_bs_d1 = price_spread_hurd_zhou(&m_bs_d1, &sp_d1, &cfg).unwrap();
        let p_sf_d1 = price_spread_hurd_zhou(&m_sf_d1, &sp_d1, &cfg).unwrap();
        assert!((p_sf_d1.val - p_bs_d1.val).abs() < 1e-12);
        assert!((p_sf_d1.d[0] - p_bs_d1.d[0]).abs() < 1e-10 * (1.0 + p_bs_d1.d[0].abs()));
        assert!((p_sf_d1.d[1] - p_bs_d1.d[1]).abs() < 1e-10 * (1.0 + p_bs_d1.d[1].abs()));

        let guard = TapeScope::guard_with_capacity(262_144);
        let v1_t = TapeScope::with_active(|tp| tp.input(vol1_tiny));
        let rho_t = TapeScope::with_active(|tp| tp.input(rho));
        let v2_t = TapeVar::from_f64(vol2_norm);
        let m_sf_t = FactorLevyProcess2D::single_factor(
            BlackScholesLevy {
                sigma: TapeVar::one(),
            },
            [v1_t, rho_t * v2_t],
            [
                BlackScholesLevy {
                    sigma: TapeVar::zero(),
                },
                BlackScholesLevy {
                    sigma: v2_t * ((TapeVar::one() - rho_t) * (TapeVar::one() + rho_t)).sqrt(),
                },
            ],
            TapeVar::from_f64(r),
            [TapeVar::from_f64(q[0]), TapeVar::from_f64(q[1])],
        )
        .unwrap();
        let sp_t = SpreadOptionSpec {
            spot1: TapeVar::from_f64(130.0),
            spot2: TapeVar::from_f64(95.0),
            weight1: TapeVar::from_f64(1.0),
            weight2: TapeVar::from_f64(1.0),
            strike: TapeVar::from_f64(5.0),
            expiry: TapeVar::from_f64(t),
            option_type: OptionType::Call,
        };
        let p_t = price_spread_hurd_zhou(&m_sf_t, &sp_t, &cfg).unwrap();
        let adj = TapeScope::gradient_from(p_t);
        assert!(
            (adj.gradient(v1_t) - p_bs_d1.d[0]).abs() < 1e-10 * (1.0 + p_bs_d1.d[0].abs()),
            "TapeVar vega mismatch rho={rho}: tape={}, ref={}",
            adj.gradient(v1_t),
            p_bs_d1.d[0]
        );
        assert!(
            (adj.gradient(rho_t) - p_bs_d1.d[1]).abs() < 1e-10 * (1.0 + p_bs_d1.d[1].abs()),
            "TapeVar rho grad mismatch rho={rho}: tape={}, ref={}",
            adj.gradient(rho_t),
            p_bs_d1.d[1]
        );
        if let Some(mut tape) = guard.stop() {
            tape.clear();
        }
    }

    // 2. Symmetric leg-2 tiny vol (vol1 = 0.25, vol2 = 2e-12) via FactorLevyProcess2D::new
    //    across both Cholesky layouts (including two active O(vol2) entries on leg 2) and
    //    generic non-dyadic correlations.
    for &rho in &[
        -0.847_162_5,
        -0.60,
        -0.371_928_3,
        0.123_456_7,
        0.51,
        0.512_345_678_9,
        0.60,
        0.731_928_374,
        0.99,
        0.99999,
        1.0 - 6e-9,
        -(1.0 - 6e-9),
    ] {
        let v1 = Dual2::<2>::from_value(vol2_norm);
        let v2 = Dual2::<2>::variable(vol1_tiny, 0);
        let rho_d = Dual2::<2>::variable(rho, 1);
        let r_d = Dual2::<2>::from_value(r);
        let q_d = [Dual2::<2>::from_value(q[0]), Dual2::<2>::from_value(q[1])];
        let sp = spec_d2(130.0, 5.0, OptionType::Call);

        let m_bs = FactorLevyProcess2D::bivariate_black_scholes(v1, v2, rho_d, r_d, q_d).unwrap();
        let sqrt_1m_r2 = ((Dual2::one() - rho_d) * (Dual2::one() + rho_d)).sqrt();
        // Layout A: leg 2 has TWO active O(vol2) entries (idiosyncratic[1] and loading[0][1]).
        let m_new_a = FactorLevyProcess2D::new(
            vec![BlackScholesLevy {
                sigma: Dual2::one(),
            }],
            vec![[v1, rho_d * v2]],
            [
                BlackScholesLevy {
                    sigma: Dual2::zero(),
                },
                BlackScholesLevy {
                    sigma: v2 * sqrt_1m_r2,
                },
            ],
            r_d,
            q_d,
        )
        .unwrap();
        // Layout B: leg 2 has a single O(vol2) loading entry.
        let m_new_b = FactorLevyProcess2D::new(
            vec![BlackScholesLevy {
                sigma: Dual2::one(),
            }],
            vec![[rho_d * v1, v2]],
            [
                BlackScholesLevy {
                    sigma: v1 * sqrt_1m_r2,
                },
                BlackScholesLevy {
                    sigma: Dual2::zero(),
                },
            ],
            r_d,
            q_d,
        )
        .unwrap();

        let p_bs = price_spread_hurd_zhou(&m_bs, &sp, &cfg).unwrap();
        let p_a = price_spread_hurd_zhou(&m_new_a, &sp, &cfg).unwrap();
        let p_b = price_spread_hurd_zhou(&m_new_b, &sp, &cfg).unwrap();
        let rho2_tol = if rho.abs() > 0.999 { 1e-6 } else { 1e-9 };
        assert_d2_match(
            &format!("leg2_tiny layoutA rho={rho}"),
            p_a,
            p_bs,
            1e-8,
            rho2_tol,
        );
        assert_d2_match(
            &format!("leg2_tiny layoutB rho={rho}"),
            p_b,
            p_bs,
            1e-11,
            1e-11,
        );
    }

    // 3. 2-factor pure-Gaussian FactorLevyProcess2D::new (both standard & 2-active-tiny-entry leg 1).
    for &rho in &[
        -0.60,
        -0.371_928_3,
        0.123_456_7,
        0.51,
        0.512_345_678_9,
        0.731_928_374,
        0.99,
        1.0 - 6e-9,
    ] {
        let v1 = Dual2::<2>::variable(vol1_tiny, 0);
        let v2 = Dual2::<2>::from_value(vol2_norm);
        let rho_d = Dual2::<2>::variable(rho, 1);
        let r_d = Dual2::<2>::from_value(r);
        let q_d = [Dual2::<2>::from_value(q[0]), Dual2::<2>::from_value(q[1])];
        let sp = spec_d2(100.0, 5.0, OptionType::Call);
        let sqrt_1m_r2 = ((Dual2::one() - rho_d) * (Dual2::one() + rho_d)).sqrt();

        let m_bs = FactorLevyProcess2D::bivariate_black_scholes(v1, v2, rho_d, r_d, q_d).unwrap();
        let m_2f_std = FactorLevyProcess2D::new(
            vec![
                BlackScholesLevy {
                    sigma: Dual2::one(),
                },
                BlackScholesLevy {
                    sigma: Dual2::one(),
                },
            ],
            vec![[v1, rho_d * v2], [Dual2::zero(), v2 * sqrt_1m_r2]],
            [
                BlackScholesLevy {
                    sigma: Dual2::zero(),
                },
                BlackScholesLevy {
                    sigma: Dual2::zero(),
                },
            ],
            r_d,
            q_d,
        )
        .unwrap();
        let m_2f_split_u = FactorLevyProcess2D::new(
            vec![
                BlackScholesLevy {
                    sigma: Dual2::one(),
                },
                BlackScholesLevy {
                    sigma: Dual2::one(),
                },
            ],
            vec![[rho_d * v1, v2], [v1 * sqrt_1m_r2, Dual2::zero()]],
            [
                BlackScholesLevy {
                    sigma: Dual2::zero(),
                },
                BlackScholesLevy {
                    sigma: Dual2::zero(),
                },
            ],
            r_d,
            q_d,
        )
        .unwrap();

        let p_bs = price_spread_hurd_zhou(&m_bs, &sp, &cfg).unwrap();
        let p_2f = price_spread_hurd_zhou(&m_2f_std, &sp, &cfg).unwrap();
        let p_2f_u = price_spread_hurd_zhou(&m_2f_split_u, &sp, &cfg).unwrap();
        let rho2_tol = if rho.abs() > 0.999 { 1e-6 } else { 1e-9 };
        assert_d2_match(&format!("2f_std rho={rho}"), p_2f, p_bs, 1e-11, 1e-11);
        assert_d2_match(
            &format!("2f_split_u rho={rho}"),
            p_2f_u,
            p_bs,
            1e-8,
            rho2_tol,
        );
    }

    // 4. 1-ULP public-field mutation invalidating ExactBsCache must match unmutated Dual2 vomma & TapeVar vega.
    for &rho in &[-0.60, 0.50, 0.51, 0.99, 1.0 - 6e-9] {
        let v1 = Dual2::<2>::variable(vol1_tiny, 0);
        let v2 = Dual2::<2>::from_value(vol2_norm);
        let rho_d = Dual2::<2>::variable(rho, 1);
        let r_d = Dual2::<2>::from_value(r);
        let q_d = [Dual2::<2>::from_value(q[0]), Dual2::<2>::from_value(q[1])];
        let sp = spec_d2(130.0, 5.0, OptionType::Call);

        let m_ref = FactorLevyProcess2D::bivariate_black_scholes(v1, v2, rho_d, r_d, q_d).unwrap();
        let mut m_mut = m_ref.clone();
        m_mut.idiosyncratic[1].sigma.val =
            f64::from_bits(m_mut.idiosyncratic[1].sigma.val.to_bits() + 1);

        let p_ref = price_spread_hurd_zhou(&m_ref, &sp, &cfg).unwrap();
        let p_mut = price_spread_hurd_zhou(&m_mut, &sp, &cfg).unwrap();
        let rho2_tol = if rho.abs() > 0.999 { 1e-6 } else { 1e-9 };
        assert_d2_match(&format!("1ulp_mut rho={rho}"), p_mut, p_ref, 1e-9, rho2_tol);

        let guard = TapeScope::guard_with_capacity(262_144);
        let v1_t = TapeScope::with_active(|tp| tp.input(vol1_tiny));
        let m_ref_t = FactorLevyProcess2D::bivariate_black_scholes(
            v1_t,
            TapeVar::from_f64(vol2_norm),
            TapeVar::from_f64(rho),
            TapeVar::from_f64(r),
            [TapeVar::from_f64(q[0]), TapeVar::from_f64(q[1])],
        )
        .unwrap();
        let mut m_mut_t = m_ref_t.clone();
        m_mut_t.idiosyncratic[1].sigma = TapeVar::from_f64(f64::from_bits(
            m_mut_t.idiosyncratic[1].sigma.val().to_bits() + 1,
        ));
        let sp_t = SpreadOptionSpec {
            spot1: TapeVar::from_f64(130.0),
            spot2: TapeVar::from_f64(95.0),
            weight1: TapeVar::from_f64(1.0),
            weight2: TapeVar::from_f64(1.0),
            strike: TapeVar::from_f64(5.0),
            expiry: TapeVar::from_f64(t),
            option_type: OptionType::Call,
        };
        let p_mut_t = price_spread_hurd_zhou(&m_mut_t, &sp_t, &cfg).unwrap();
        let adj = TapeScope::gradient_from(p_mut_t);
        assert!(
            (adj.gradient(v1_t) - p_ref.d1[0]).abs() < 1e-9 * (1.0 + p_ref.d1[0].abs()),
            "1ulp_mut TapeVar vega mismatch rho={rho}: tape={}, ref={}",
            adj.gradient(v1_t),
            p_ref.d1[0]
        );
        if let Some(mut tape) = guard.stop() {
            tape.clear();
        }
    }

    // 5. Passive-zero-jump MertonJumpDiffusion pure-Gaussian limit matches bivariate_black_scholes.
    {
        let v1 = Dual2::<2>::variable(vol1_tiny, 0);
        let v2 = Dual2::<2>::from_value(vol2_norm);
        let rho_d = Dual2::<2>::variable(0.51, 1);
        let r_d = Dual2::<2>::from_value(r);
        let q_d = [Dual2::<2>::from_value(q[0]), Dual2::<2>::from_value(q[1])];
        let sp = spec_d2(130.0, 5.0, OptionType::Call);
        let y1_sig = v2 * ((Dual2::one() - rho_d) * (Dual2::one() + rho_d)).sqrt();
        let zero_merton = |sigma: Dual2<2>| MertonJumpDiffusion {
            sigma,
            lambda_j: Dual2::zero(),
            mu_j: Dual2::from_value(-0.05),
            delta_j: Dual2::from_value(0.1),
        };
        let m_merton = FactorLevyProcess2D::single_factor(
            zero_merton(Dual2::one()),
            [v1, rho_d * v2],
            [zero_merton(Dual2::zero()), zero_merton(y1_sig)],
            r_d,
            q_d,
        )
        .unwrap();
        let m_bs = FactorLevyProcess2D::bivariate_black_scholes(v1, v2, rho_d, r_d, q_d).unwrap();
        let p_m = price_spread_hurd_zhou(&m_merton, &sp, &cfg).unwrap();
        let p_bs = price_spread_hurd_zhou(&m_bs, &sp, &cfg).unwrap();
        assert_d2_match("zero_jump_merton rho=0.51", p_m, p_bs, 1e-11, 1e-11);
    }

    // 6. Smooth vol1 = 1e-12 -> 2e-12 -> 1e-11 -> 1e-9 continuity on single_factor at high rho,
    //    plus both-legs-tiny-vol referential transparency on single_factor.
    for &rho in &[0.99999, 1.0 - 6e-9] {
        for &v1_val in &[1e-12, 2e-12, 1e-11, 1e-9] {
            let v1 = Dual2::<2>::variable(v1_val, 0);
            let v2 = Dual2::<2>::from_value(vol2_norm);
            let rho_d = Dual2::<2>::variable(rho, 1);
            let r_d = Dual2::<2>::from_value(r);
            let q_d = [Dual2::<2>::from_value(q[0]), Dual2::<2>::from_value(q[1])];
            let sp = spec_d2(130.0, 5.0, OptionType::Call);
            let m_bs =
                FactorLevyProcess2D::bivariate_black_scholes(v1, v2, rho_d, r_d, q_d).unwrap();
            let y1_sig = v2 * ((Dual2::one() - rho_d) * (Dual2::one() + rho_d)).sqrt();
            let m_sf = FactorLevyProcess2D::single_factor(
                BlackScholesLevy {
                    sigma: Dual2::one(),
                },
                [v1, rho_d * v2],
                [
                    BlackScholesLevy {
                        sigma: Dual2::zero(),
                    },
                    BlackScholesLevy { sigma: y1_sig },
                ],
                r_d,
                q_d,
            )
            .unwrap();
            let p_bs = price_spread_hurd_zhou(&m_bs, &sp, &cfg).unwrap();
            let p_sf = price_spread_hurd_zhou(&m_sf, &sp, &cfg).unwrap();
            assert_d2_match(
                &format!("sf_sweep v1={v1_val:.0e} rho={rho}"),
                p_sf,
                p_bs,
                1e-10,
                1e-10,
            );
        }
    }
    {
        let f1_100 = 100.0 * ((r - q[0]) * t).exp();
        let f2_95 = 95.0 * ((r - q[1]) * t).exp();
        let k_atm = f1_100 - f2_95;
        for &rho in &[-0.60, 0.51, 0.99] {
            let v1 = Dual2::<2>::variable(1.01e-12, 0);
            let v2 = Dual2::<2>::from_value(2e-12);
            let rho_d = Dual2::<2>::variable(rho, 1);
            let r_d = Dual2::<2>::from_value(r);
            let q_d = [Dual2::<2>::from_value(q[0]), Dual2::<2>::from_value(q[1])];
            let sp = spec_d2(100.0, k_atm, OptionType::Call);
            let m_bs =
                FactorLevyProcess2D::bivariate_black_scholes(v1, v2, rho_d, r_d, q_d).unwrap();
            let y1_sig = v2 * ((Dual2::one() - rho_d) * (Dual2::one() + rho_d)).sqrt();
            let m_sf = FactorLevyProcess2D::single_factor(
                BlackScholesLevy {
                    sigma: Dual2::one(),
                },
                [v1, rho_d * v2],
                [
                    BlackScholesLevy {
                        sigma: Dual2::zero(),
                    },
                    BlackScholesLevy { sigma: y1_sig },
                ],
                r_d,
                q_d,
            )
            .unwrap();
            let p_bs = price_spread_hurd_zhou(&m_bs, &sp, &cfg).unwrap();
            let p_sf = price_spread_hurd_zhou(&m_sf, &sp, &cfg).unwrap();
            assert_d2_match(&format!("both_tiny_sf rho={rho}"), p_sf, p_bs, 1e-10, 1e-10);
        }
    }
}

#[test]
fn non_collinear_tiny_vol_cv_hessian_symmetry_and_zero_vol_fallbacks() {
    let r = 0.03;
    let q = [0.01, 0.02];
    let t = 1.0;
    let cfg = HurdZhouQuadConfig::default();

    let make_spec = |s1: f64, s2: f64, k: f64, kind: OptionType| -> SpreadOptionSpec<f64> {
        SpreadOptionSpec {
            spot1: s1,
            spot2: s2,
            weight1: 1.0,
            weight2: 1.0,
            strike: k,
            expiry: t,
            option_type: kind,
        }
    };
    let make_spec_t = |s1: f64, s2: f64, k: f64, kind: OptionType| SpreadOptionSpec {
        spot1: Dual2::<2>::from_value(s1),
        spot2: Dual2::<2>::from_value(s2),
        weight1: Dual2::one(),
        weight2: Dual2::one(),
        strike: Dual2::from_value(k),
        expiry: Dual2::from_value(t),
        option_type: kind,
    };

    // 1. 1-factor single_factor & pair_view(0, 1) with independent tiny (a1, y1):
    //    exact Hessian [[106.0545, 0], [0, 95.7796]] and exact Dual/TapeVar vega dV/dy1 = 95.7796 * vol.
    for &(s1, s2, k) in &[(130.0, 95.0, 5.0), (95.0, 130.0, 5.0)] {
        let eval_1f = |a1: f64, y1: f64, kind: OptionType| -> f64 {
            let m = FactorLevyProcess2D::single_factor(
                BlackScholesLevy { sigma: 1.0 },
                [a1, 0.15],
                [
                    BlackScholesLevy { sigma: y1 },
                    BlackScholesLevy { sigma: 0.20 },
                ],
                r,
                q,
            )
            .unwrap();
            price_spread_hurd_zhou(&m, &make_spec(s1, s2, k, kind), &cfg).unwrap()
        };
        let h = 2e-4;
        let f00 = eval_1f(0.0, 0.0, OptionType::Call);
        let d1_1f = |s: f64| {
            (eval_1f(s, 0.0, OptionType::Call) - eval_1f(-s, 0.0, OptionType::Call)) / (2.0 * s)
        };
        let d2a1_1f = |s: f64| {
            (eval_1f(s, 0.0, OptionType::Call) - 2.0 * f00 + eval_1f(-s, 0.0, OptionType::Call))
                / (s * s)
        };
        let d2y1_1f = |s: f64| 2.0 * (eval_1f(0.0, s, OptionType::Call) - f00) / (s * s);
        let fd_da1 = (4.0 * d1_1f(h) - d1_1f(2.0 * h)) / 3.0;
        let fd_d2a1 = (4.0 * d2a1_1f(h) - d2a1_1f(2.0 * h)) / 3.0;
        let fd_d2y1 = (4.0 * d2y1_1f(h) - d2y1_1f(2.0 * h)) / 3.0;

        if s1 == 130.0 {
            assert!((fd_d2a1 - 106.0545).abs() < 1e-3, "fd_d2a1={fd_d2a1}");
            assert!((fd_d2y1 - 95.7796).abs() < 1e-3, "fd_d2y1={fd_d2y1}");
        }

        for kind in [OptionType::Call, OptionType::Put] {
            let sp2 = make_spec_t(s1, s2, k, kind);
            for &vol in &[1e-12, 2e-12, 1e-11, 1e-9, 1e-7] {
                let a1 = Dual2::<2>::variable(vol, 0);
                let y1 = Dual2::<2>::variable(vol, 1);
                let r_d = Dual2::<2>::from_value(r);
                let q_d = [Dual2::<2>::from_value(q[0]), Dual2::<2>::from_value(q[1])];

                let m_sf = FactorLevyProcess2D::single_factor(
                    BlackScholesLevy {
                        sigma: Dual2::one(),
                    },
                    [a1, Dual2::from_value(0.15)],
                    [
                        BlackScholesLevy { sigma: y1 },
                        BlackScholesLevy {
                            sigma: Dual2::from_value(0.20),
                        },
                    ],
                    r_d,
                    q_d,
                )
                .unwrap();
                let p_sf = price_spread_hurd_zhou(&m_sf, &sp2, &cfg).unwrap();

                let multi = MultiAssetFactorLevy::new(
                    vec![LevyComponent::from(BlackScholesLevy {
                        sigma: Dual2::one(),
                    })],
                    vec![vec![a1], vec![Dual2::from_value(0.15)]],
                    vec![
                        LevyComponent::from(BlackScholesLevy { sigma: y1 }),
                        LevyComponent::from(BlackScholesLevy {
                            sigma: Dual2::from_value(0.20),
                        }),
                    ],
                    r_d,
                    vec![q_d[0], q_d[1]],
                )
                .unwrap();
                let p_pv =
                    price_spread_hurd_zhou(&multi.pair_view(0, 1).unwrap(), &sp2, &cfg).unwrap();

                let expected_da1 = fd_da1 + fd_d2a1 * vol;
                let expected_dy1 = fd_d2y1 * vol;
                let h_tol = 5e-4 * (1.0 + fd_d2a1.abs()) + 1e4 * vol;
                for (tag, p) in [("single_factor", p_sf), ("pair_view", p_pv)] {
                    assert!(
                        (p.d1[0] - expected_da1).abs() < 1e-6 * (1.0 + expected_da1.abs()),
                        "{tag} {kind:?} s1={s1} vol={vol:.0e} d1[0]={}, exp={expected_da1}",
                        p.d1[0]
                    );
                    assert!(
                        (p.d1[1] - expected_dy1).abs() < 1e-6 * expected_dy1.abs() + 1e-12 * vol,
                        "{tag} {kind:?} s1={s1} vol={vol:.0e} d1[1]={}, exp={expected_dy1}",
                        p.d1[1]
                    );
                    assert!(
                        (p.d2[0][0] - fd_d2a1).abs() < h_tol,
                        "{tag} {kind:?} s1={s1} vol={vol:.0e} d2[0][0]={}, exp={fd_d2a1}",
                        p.d2[0][0]
                    );
                    assert!(
                        (p.d2[1][1] - fd_d2y1).abs() < h_tol,
                        "{tag} {kind:?} s1={s1} vol={vol:.0e} d2[1][1]={}, exp={fd_d2y1}",
                        p.d2[1][1]
                    );
                    assert!(
                        p.d2[0][1].abs() < 1e-5 + 1e4 * vol
                            && (p.d2[0][1] - p.d2[1][0]).abs() < 1e-10,
                        "{tag} {kind:?} s1={s1} vol={vol:.0e} cross=({}, {})",
                        p.d2[0][1],
                        p.d2[1][0]
                    );
                }
                assert!(
                    (p_sf.val - p_pv.val).abs() <= 1e-14
                        && (p_sf.d2[0][0] - p_pv.d2[0][0]).abs() <= 1e-11
                        && (p_sf.d2[1][1] - p_pv.d2[1][1]).abs() <= 1e-11,
                    "single_factor vs pair_view mismatch vol={vol:.0e}"
                );

                // Dual<2> and TapeVar first-order vega match exact dV/da1 and dV/dy1.
                let a1_d = Dual::<2>::variable(vol, 0);
                let y1_d = Dual::<2>::variable(vol, 1);
                let m_d = FactorLevyProcess2D::single_factor(
                    BlackScholesLevy { sigma: Dual::one() },
                    [a1_d, Dual::from_value(0.15)],
                    [
                        BlackScholesLevy { sigma: y1_d },
                        BlackScholesLevy {
                            sigma: Dual::from_value(0.20),
                        },
                    ],
                    Dual::from_value(r),
                    [Dual::from_value(q[0]), Dual::from_value(q[1])],
                )
                .unwrap();
                let sp_d = SpreadOptionSpec {
                    spot1: Dual::from_value(s1),
                    spot2: Dual::from_value(s2),
                    weight1: Dual::one(),
                    weight2: Dual::one(),
                    strike: Dual::from_value(k),
                    expiry: Dual::from_value(t),
                    option_type: kind,
                };
                let p_d = price_spread_hurd_zhou(&m_d, &sp_d, &cfg).unwrap();
                assert!(
                    (p_d.d[0] - p_sf.d1[0]).abs() <= 1e-11 * (1.0 + p_sf.d1[0].abs())
                        && (p_d.d[1] - p_sf.d1[1]).abs() <= 1e-9 * expected_dy1.abs() + 1e-16,
                    "Dual mismatch {kind:?} vol={vol:.0e}: dual={:?}, d2={:?}",
                    p_d.d,
                    p_sf.d1
                );

                let guard = TapeScope::guard_with_capacity(262_144);
                let a1_t = TapeScope::with_active(|tp| tp.input(vol));
                let y1_t = TapeScope::with_active(|tp| tp.input(vol));
                let m_t = FactorLevyProcess2D::single_factor(
                    BlackScholesLevy {
                        sigma: TapeVar::one(),
                    },
                    [a1_t, TapeVar::from_f64(0.15)],
                    [
                        BlackScholesLevy { sigma: y1_t },
                        BlackScholesLevy {
                            sigma: TapeVar::from_f64(0.20),
                        },
                    ],
                    TapeVar::from_f64(r),
                    [TapeVar::from_f64(q[0]), TapeVar::from_f64(q[1])],
                )
                .unwrap();
                let sp_t = SpreadOptionSpec {
                    spot1: TapeVar::from_f64(s1),
                    spot2: TapeVar::from_f64(s2),
                    weight1: TapeVar::one(),
                    weight2: TapeVar::one(),
                    strike: TapeVar::from_f64(k),
                    expiry: TapeVar::from_f64(t),
                    option_type: kind,
                };
                let p_t = price_spread_hurd_zhou(&m_t, &sp_t, &cfg).unwrap();
                let adj = TapeScope::gradient_from(p_t);
                let (ga1, gy1) = (adj.gradient(a1_t), adj.gradient(y1_t));
                if let Some(mut tp) = guard.stop() {
                    tp.clear();
                }
                assert!(
                    (ga1 - p_sf.d1[0]).abs() <= 1e-11 * (1.0 + p_sf.d1[0].abs())
                        && (gy1 - p_sf.d1[1]).abs() <= 1e-8 * expected_dy1.abs() + 1e-15,
                    "TapeVar mismatch {kind:?} vol={vol:.0e}: tape=({ga1}, {gy1}), ref={:?}",
                    p_sf.d1
                );
            }
        }
    }

    // Single-variable active a1 with passive non-collinear y1.
    {
        let a1 = Dual2::<1>::variable(2e-12, 0);
        let m = FactorLevyProcess2D::single_factor(
            BlackScholesLevy {
                sigma: Dual2::one(),
            },
            [a1, Dual2::from_value(0.15)],
            [
                BlackScholesLevy {
                    sigma: Dual2::from_value(1.5e-12),
                },
                BlackScholesLevy {
                    sigma: Dual2::from_value(0.20),
                },
            ],
            Dual2::from_value(r),
            [Dual2::from_value(q[0]), Dual2::from_value(q[1])],
        )
        .unwrap();
        let sp = SpreadOptionSpec {
            spot1: Dual2::from_value(130.0),
            spot2: Dual2::from_value(95.0),
            weight1: Dual2::one(),
            weight2: Dual2::one(),
            strike: Dual2::from_value(5.0),
            expiry: Dual2::from_value(t),
            option_type: OptionType::Call,
        };
        let p = price_spread_hurd_zhou(&m, &sp, &cfg).unwrap();
        assert!(
            (p.d2[0][0] - 106.0545).abs() < 1e-3,
            "1-active+1-passive vomma={}, expected ~106.0545",
            p.d2[0][0]
        );
    }

    // 2. 2-factor FactorLevyProcess2D::new with independent tiny loadings [[vol0, 0.15], [vol1, 0.20]]:
    //    exact Hessian [[106.05, 13.70], [13.70, 114.05]].
    {
        let eval_2f = |a0: f64, a1: f64| -> f64 {
            let m = FactorLevyProcess2D::new(
                vec![
                    BlackScholesLevy { sigma: 1.0 },
                    BlackScholesLevy { sigma: 1.0 },
                ],
                vec![[a0, 0.15], [a1, 0.20]],
                [
                    BlackScholesLevy { sigma: 0.0 },
                    BlackScholesLevy { sigma: 0.0 },
                ],
                r,
                q,
            )
            .unwrap();
            price_spread_hurd_zhou(&m, &make_spec(130.0, 95.0, 5.0, OptionType::Call), &cfg)
                .unwrap()
        };
        let h = 2e-4;
        let f00 = eval_2f(0.0, 0.0);
        let d2_00 = |s: f64| (eval_2f(s, 0.0) - 2.0 * f00 + eval_2f(-s, 0.0)) / (s * s);
        let d2_11 = |s: f64| (eval_2f(0.0, s) - 2.0 * f00 + eval_2f(0.0, -s)) / (s * s);
        let d2_01 = |s: f64| {
            (eval_2f(s, s) - eval_2f(s, -s) - eval_2f(-s, s) + eval_2f(-s, -s)) / (4.0 * s * s)
        };
        let fd_d2_00 = (4.0 * d2_00(h) - d2_00(2.0 * h)) / 3.0;
        let fd_d2_11 = (4.0 * d2_11(h) - d2_11(2.0 * h)) / 3.0;
        let fd_d2_01 = (4.0 * d2_01(h) - d2_01(2.0 * h)) / 3.0;
        assert!((fd_d2_00 - 106.05).abs() < 0.02, "fd_d2_00={fd_d2_00}");
        assert!((fd_d2_01 - 13.70).abs() < 0.02, "fd_d2_01={fd_d2_01}");
        assert!((fd_d2_11 - 114.05).abs() < 0.02, "fd_d2_11={fd_d2_11}");

        for &vol in &[1e-12, 2e-12, 1e-11, 1e-9] {
            let v0 = Dual2::<2>::variable(vol, 0);
            let v1 = Dual2::<2>::variable(vol, 1);
            let m = FactorLevyProcess2D::new(
                vec![
                    BlackScholesLevy {
                        sigma: Dual2::one(),
                    },
                    BlackScholesLevy {
                        sigma: Dual2::one(),
                    },
                ],
                vec![[v0, Dual2::from_value(0.15)], [v1, Dual2::from_value(0.20)]],
                [
                    BlackScholesLevy {
                        sigma: Dual2::zero(),
                    },
                    BlackScholesLevy {
                        sigma: Dual2::zero(),
                    },
                ],
                Dual2::from_value(r),
                [Dual2::from_value(q[0]), Dual2::from_value(q[1])],
            )
            .unwrap();
            let p =
                price_spread_hurd_zhou(&m, &make_spec_t(130.0, 95.0, 5.0, OptionType::Call), &cfg)
                    .unwrap();
            let tol = 5e-4 + 1e4 * vol;
            assert!(
                (p.d2[0][0] - fd_d2_00).abs() < tol
                    && (p.d2[1][1] - fd_d2_11).abs() < tol
                    && (p.d2[0][1] - fd_d2_01).abs() < tol
                    && (p.d2[0][1] - p.d2[1][0]).abs() < 1e-10,
                "2f new vol={vol:.0e} Hessian={:?}, exp=[[{fd_d2_00}, {fd_d2_01}], [{fd_d2_01}, {fd_d2_11}]]",
                p.d2
            );
        }
    }

    // 3. Symmetric leg-2 tiny vol (a1 = 0.15, y1 = 0.20, a2 = vol, y2 = 0.75 * vol):
    //    exact d2V/da2^2 = 94.5393 across Call & Put and OTM/ITM moneyness, plus TapeVar vega.
    for &(s1, s2, k) in &[(130.0, 95.0, 5.0), (95.0, 130.0, 5.0)] {
        let eval_leg2 = |a2: f64, y2: f64, kind: OptionType| -> f64 {
            let m = FactorLevyProcess2D::single_factor(
                BlackScholesLevy { sigma: 1.0 },
                [0.15, a2],
                [
                    BlackScholesLevy { sigma: 0.20 },
                    BlackScholesLevy { sigma: y2 },
                ],
                r,
                q,
            )
            .unwrap();
            price_spread_hurd_zhou(&m, &make_spec(s1, s2, k, kind), &cfg).unwrap()
        };
        let h = 2e-4;
        let f00 = eval_leg2(0.0, 0.0, OptionType::Call);
        let d1_l2 = |s: f64| {
            (eval_leg2(s, 0.0, OptionType::Call) - eval_leg2(-s, 0.0, OptionType::Call)) / (2.0 * s)
        };
        let d2a2_l2 = |s: f64| {
            (eval_leg2(s, 0.0, OptionType::Call) - 2.0 * f00 + eval_leg2(-s, 0.0, OptionType::Call))
                / (s * s)
        };
        let d2y2_l2 = |s: f64| 2.0 * (eval_leg2(0.0, s, OptionType::Call) - f00) / (s * s);
        let fd_da2 = (4.0 * d1_l2(h) - d1_l2(2.0 * h)) / 3.0;
        let fd_d2a2 = (4.0 * d2a2_l2(h) - d2a2_l2(2.0 * h)) / 3.0;
        let fd_d2y2 = (4.0 * d2y2_l2(h) - d2y2_l2(2.0 * h)) / 3.0;
        if s1 == 130.0 {
            assert!((fd_d2a2 - 94.536_854_4).abs() < 1e-3, "fd_d2a2={fd_d2a2}");
        }

        for kind in [OptionType::Call, OptionType::Put] {
            for &vol in &[1e-12, 2e-12, 1e-11, 1e-9, 1e-7, 1e-5] {
                // Single-active a2 with passive y2 = 0.75 * vol.
                let a2_1 = Dual2::<1>::variable(vol, 0);
                let m1 = FactorLevyProcess2D::single_factor(
                    BlackScholesLevy {
                        sigma: Dual2::one(),
                    },
                    [Dual2::from_value(0.15), a2_1],
                    [
                        BlackScholesLevy {
                            sigma: Dual2::from_value(0.20),
                        },
                        BlackScholesLevy {
                            sigma: Dual2::from_value(0.75 * vol),
                        },
                    ],
                    Dual2::from_value(r),
                    [Dual2::from_value(q[0]), Dual2::from_value(q[1])],
                )
                .unwrap();
                let sp1 = SpreadOptionSpec {
                    spot1: Dual2::from_value(s1),
                    spot2: Dual2::from_value(s2),
                    weight1: Dual2::one(),
                    weight2: Dual2::one(),
                    strike: Dual2::from_value(k),
                    expiry: Dual2::from_value(t),
                    option_type: kind,
                };
                let p1 = price_spread_hurd_zhou(&m1, &sp1, &cfg).unwrap();
                let tol = 5e-4 * (1.0 + fd_d2a2.abs()) + 1e4 * vol;
                assert!(
                    (p1.d1[0] - (fd_da2 + fd_d2a2 * vol)).abs()
                        < 1e-6 * (1.0 + fd_da2.abs()) + 1e3 * vol * vol,
                    "leg2 {kind:?} s1={s1} vol={vol:.0e} d1={}, exp={}",
                    p1.d1[0],
                    fd_da2 + fd_d2a2 * vol
                );
                assert!(
                    (p1.d2[0][0] - fd_d2a2).abs() < tol,
                    "leg2 {kind:?} s1={s1} vol={vol:.0e} d2={}, exp={fd_d2a2}",
                    p1.d2[0][0]
                );

                // Joint Dual2<2> Hessian and TapeVar gradient on (a2, y2).
                let a2_2 = Dual2::<2>::variable(vol, 0);
                let y2_2 = Dual2::<2>::variable(0.75 * vol, 1);
                let m2 = FactorLevyProcess2D::single_factor(
                    BlackScholesLevy {
                        sigma: Dual2::one(),
                    },
                    [Dual2::from_value(0.15), a2_2],
                    [
                        BlackScholesLevy {
                            sigma: Dual2::from_value(0.20),
                        },
                        BlackScholesLevy { sigma: y2_2 },
                    ],
                    Dual2::from_value(r),
                    [Dual2::from_value(q[0]), Dual2::from_value(q[1])],
                )
                .unwrap();
                let p2 = price_spread_hurd_zhou(&m2, &make_spec_t(s1, s2, k, kind), &cfg).unwrap();
                assert!(
                    (p2.d2[0][0] - fd_d2a2).abs() < tol
                        && (p2.d2[1][1] - fd_d2y2).abs() < tol
                        && p2.d2[0][1].abs() < 1e-5 + 1e4 * vol
                        && (p2.d2[0][1] - p2.d2[1][0]).abs() < 1e-10,
                    "leg2 joint {kind:?} s1={s1} vol={vol:.0e} Hessian={:?}",
                    p2.d2
                );

                let guard = TapeScope::guard_with_capacity(262_144);
                let a2_t = TapeScope::with_active(|tp| tp.input(vol));
                let y2_t = TapeScope::with_active(|tp| tp.input(0.75 * vol));
                let mt = FactorLevyProcess2D::single_factor(
                    BlackScholesLevy {
                        sigma: TapeVar::one(),
                    },
                    [TapeVar::from_f64(0.15), a2_t],
                    [
                        BlackScholesLevy {
                            sigma: TapeVar::from_f64(0.20),
                        },
                        BlackScholesLevy { sigma: y2_t },
                    ],
                    TapeVar::from_f64(r),
                    [TapeVar::from_f64(q[0]), TapeVar::from_f64(q[1])],
                )
                .unwrap();
                let sp_t = SpreadOptionSpec {
                    spot1: TapeVar::from_f64(s1),
                    spot2: TapeVar::from_f64(s2),
                    weight1: TapeVar::one(),
                    weight2: TapeVar::one(),
                    strike: TapeVar::from_f64(k),
                    expiry: TapeVar::from_f64(t),
                    option_type: kind,
                };
                let pt = price_spread_hurd_zhou(&mt, &sp_t, &cfg).unwrap();
                let adj = TapeScope::gradient_from(pt);
                let (ga2, gy2) = (adj.gradient(a2_t), adj.gradient(y2_t));
                if let Some(mut tp) = guard.stop() {
                    tp.clear();
                }
                let exp_dy2 = fd_d2y2 * (0.75 * vol);
                assert!(
                    (ga2 - p2.d1[0]).abs() <= 1e-11 * (1.0 + p2.d1[0].abs())
                        && (gy2 - p2.d1[1]).abs() <= 1e-8 * exp_dy2.abs() + 1e-15,
                    "leg2 TapeVar {kind:?} s1={s1} vol={vol:.0e}: tape=({ga2}, {gy2}), ref={:?}",
                    p2.d1
                );
            }
        }
    }

    // 4. Zero-size jump MertonJumpDiffusion (lambda_j > 0, mu_j = 0, delta_j = 0).
    for &vol in &[0.0, 1e-12, 2e-12, 1e-11, 1e-9] {
        let v1 = Dual2::<2>::variable(vol, 0);
        let lam = Dual2::<2>::variable(0.5, 1);
        let v2 = Dual2::<2>::from_value(0.25);
        let rho_d = Dual2::<2>::from_value(0.51);
        let r_d = Dual2::<2>::from_value(r);
        let q_d = [Dual2::<2>::from_value(q[0]), Dual2::<2>::from_value(q[1])];
        let sp = make_spec_t(130.0, 95.0, 5.0, OptionType::Call);
        let y1_sig = v2 * ((Dual2::one() - rho_d) * (Dual2::one() + rho_d)).sqrt();

        let zero_size_merton = |sigma: Dual2<2>| MertonJumpDiffusion {
            sigma,
            lambda_j: lam,
            mu_j: Dual2::zero(),
            delta_j: Dual2::zero(),
        };
        let m_mz = FactorLevyProcess2D::single_factor(
            zero_size_merton(Dual2::one()),
            [v1, rho_d * v2],
            [zero_size_merton(Dual2::zero()), zero_size_merton(y1_sig)],
            r_d,
            q_d,
        )
        .unwrap();
        let m_bs = FactorLevyProcess2D::bivariate_black_scholes(v1, v2, rho_d, r_d, q_d).unwrap();
        let p_mz = price_spread_hurd_zhou(&m_mz, &sp, &cfg).unwrap();
        let p_bs = price_spread_hurd_zhou(&m_bs, &sp, &cfg).unwrap();
        assert!(
            (p_mz.val - p_bs.val).abs() <= 1e-13
                && (p_mz.d1[0] - p_bs.d1[0]).abs() <= 1e-11 * (1.0 + p_bs.d1[0].abs())
                && (p_mz.d2[0][0] - p_bs.d2[0][0]).abs() <= 1e-10 * (1.0 + p_bs.d2[0][0].abs())
                && p_mz.d1[1] == 0.0
                && p_mz.d2[1][1] == 0.0
                && p_mz.d2[0][1] == 0.0,
            "zero-size Merton loading vol={vol:.0e}: got={p_mz:?}, bs={p_bs:?}"
        );

        let m_mz_sig = FactorLevyProcess2D::single_factor(
            zero_size_merton(v1),
            [Dual2::one(), Dual2::zero()],
            [zero_size_merton(Dual2::zero()), zero_size_merton(v2)],
            r_d,
            q_d,
        )
        .unwrap();
        let m_bs_0 =
            FactorLevyProcess2D::bivariate_black_scholes(v1, v2, Dual2::zero(), r_d, q_d).unwrap();
        let p_mz_sig = price_spread_hurd_zhou(&m_mz_sig, &sp, &cfg).unwrap();
        let p_bs_0 = price_spread_hurd_zhou(&m_bs_0, &sp, &cfg).unwrap();
        assert!(
            (p_mz_sig.val - p_bs_0.val).abs() <= 1e-13
                && (p_mz_sig.d1[0] - p_bs_0.d1[0]).abs() <= 1e-11 * (1.0 + p_bs_0.d1[0].abs())
                && (p_mz_sig.d2[0][0] - p_bs_0.d2[0][0]).abs()
                    <= 1e-10 * (1.0 + p_bs_0.d2[0][0].abs()),
            "zero-size Merton sigma vol={vol:.0e}: got={p_mz_sig:?}, bs={p_bs_0:?}"
        );
    }

    // 5. Custom LevyModel without gaussian_diffusion_vol() override at sigma = Dual2::variable(0.0, 0)
    //    (solo zero-vol, coupled zero-vol, and mixed with tiny active loading).
    #[derive(Clone, Copy)]
    struct CustomGaussian<T: Real> {
        sigma: T,
    }
    impl<T: Real> LevyModel<T> for CustomGaussian<T> {
        fn exponential_moment_is_finite(&self, beta: f64) -> Result<Option<bool>, &'static str> {
            Ok(Some(beta.is_finite()))
        }
        fn martingale_compensator(&self) -> T {
            -self.sigma * self.sigma * 0.5
        }
        fn char_exponent(&self, u: T) -> (T, T) {
            (-self.sigma * self.sigma * u * u * 0.5, T::zero())
        }
        fn char_exponent_shifted(&self, u: T, beta: T) -> (T, T) {
            let s2 = self.sigma * self.sigma;
            (s2 * (beta * beta - u * u) * 0.5, s2 * u * beta)
        }
        fn cumulants(&self, rate: T, div_yield: T, expiry: T) -> (T, T, T) {
            let s2 = self.sigma * self.sigma;
            (
                (rate - div_yield - s2 * 0.5) * expiry,
                s2 * expiry,
                T::zero(),
            )
        }
    }
    let sp1 = SpreadOptionSpec {
        spot1: Dual2::<1>::from_value(130.0),
        spot2: Dual2::from_value(95.0),
        weight1: Dual2::one(),
        weight2: Dual2::one(),
        strike: Dual2::from_value(5.0),
        expiry: Dual2::from_value(t),
        option_type: OptionType::Call,
    };
    for &vol in &[0.0, 1e-12, 2e-12, 1e-9] {
        let v1 = Dual2::<1>::variable(vol, 0);
        let v2 = Dual2::<1>::from_value(0.25);
        let r_d = Dual2::<1>::from_value(r);
        let q_d = [Dual2::<1>::from_value(q[0]), Dual2::<1>::from_value(q[1])];
        let m_cg = FactorLevyProcess2D::single_factor(
            CustomGaussian { sigma: v1 },
            [Dual2::one(), Dual2::zero()],
            [
                CustomGaussian {
                    sigma: Dual2::zero(),
                },
                CustomGaussian { sigma: v2 },
            ],
            r_d,
            q_d,
        )
        .unwrap();
        let m_bs =
            FactorLevyProcess2D::bivariate_black_scholes(v1, v2, Dual2::zero(), r_d, q_d).unwrap();
        let p_cg = price_spread_hurd_zhou(&m_cg, &sp1, &cfg).unwrap();
        let p_bs = price_spread_hurd_zhou(&m_bs, &sp1, &cfg).unwrap();
        assert!(
            (p_cg.val - p_bs.val).abs() <= 1e-13
                && (p_cg.d1[0] - p_bs.d1[0]).abs() <= 1e-11 * (1.0 + p_bs.d1[0].abs())
                && (p_cg.d2[0][0] - p_bs.d2[0][0]).abs() <= 1e-10 * (1.0 + p_bs.d2[0][0].abs()),
            "CustomGaussian vol={vol:.0e}: got={p_cg:?}, bs={p_bs:?}"
        );
    }
    // Mixed: CustomGaussian(Dual2::variable(0.0, 0)) as idio[0] alongside passive tiny loading a1 = 1e-12.
    {
        let y1_cg = Dual2::<1>::variable(0.0, 0);
        let m_mix_cg = FactorLevyProcess2D::single_factor(
            CustomGaussian {
                sigma: Dual2::one(),
            },
            [Dual2::from_value(1e-12), Dual2::from_value(0.15)],
            [
                CustomGaussian { sigma: y1_cg },
                CustomGaussian {
                    sigma: Dual2::from_value(0.20),
                },
            ],
            Dual2::from_value(r),
            [Dual2::from_value(q[0]), Dual2::from_value(q[1])],
        )
        .unwrap();
        let m_mix_bs = FactorLevyProcess2D::single_factor(
            BlackScholesLevy {
                sigma: Dual2::one(),
            },
            [Dual2::from_value(1e-12), Dual2::from_value(0.15)],
            [
                BlackScholesLevy { sigma: y1_cg },
                BlackScholesLevy {
                    sigma: Dual2::from_value(0.20),
                },
            ],
            Dual2::from_value(r),
            [Dual2::from_value(q[0]), Dual2::from_value(q[1])],
        )
        .unwrap();
        let p_cg = price_spread_hurd_zhou(&m_mix_cg, &sp1, &cfg).unwrap();
        let p_bs = price_spread_hurd_zhou(&m_mix_bs, &sp1, &cfg).unwrap();
        assert!(
            (p_cg.val - p_bs.val).abs() <= 1e-13
                && (p_cg.d1[0] - p_bs.d1[0]).abs() <= 1e-12
                && (p_cg.d2[0][0] - p_bs.d2[0][0]).abs() <= 1e-9,
            "CustomGaussian mixed zero-vol: got={p_cg:?}, bs={p_bs:?}"
        );
    }
}

#[test]
fn single_factor_gaussian_all_strike_signs_and_tangency_exact() {
    let r = 0.03;
    let q = [0.01, 0.02];
    let t = 1.0;
    let cfg = HurdZhouQuadConfig::default();

    // K = 0 matches Margrabe across comonotonic (s1 < s2, s1 > s2, s1 == s2) and anti-comonotonic.
    for &(sig1, sig2, rho) in &[
        (0.20, 0.30, 1.0),
        (0.30, 0.20, 1.0),
        (0.25, 0.25, 1.0),
        (0.20, 0.30, -1.0),
    ] {
        let model = FactorLevyProcess2D::single_factor(
            BlackScholesLevy { sigma: 1.0 },
            [sig1, rho * sig2],
            [
                BlackScholesLevy { sigma: 0.0 },
                BlackScholesLevy { sigma: 0.0 },
            ],
            r,
            q,
        )
        .unwrap();
        for kind in [OptionType::Call, OptionType::Put] {
            let got = price_exchange_levy_margrabe(&model, 100.0, 95.0, 1.0, 1.0, t, kind).unwrap();
            let exact = margrabe_black_scholes_price(
                100.0, 95.0, 1.0, 1.0, sig1, sig2, rho, q[0], q[1], t, kind,
            )
            .unwrap();
            assert!(
                (got - exact).abs() < 1e-13,
                "K=0 mismatch (sig1={sig1}, sig2={sig2}, rho={rho}, {kind:?}): got={got}, exact={exact}"
            );
        }
    }

    // Positive-strike spread symmetry & put-call parity for single-factor comonotonic and
    // anti-comonotonic Gaussian processes via price_spread_hurd_zhou.
    for &(sig1, sig2, rho, k_pos) in &[
        (0.20, 0.30, 1.0, 5.0),
        (0.30, 0.20, 1.0, 5.0),
        (0.30, 0.20, 1.0, 17.0),
        (0.25, 0.25, 1.0, 5.0),
        (0.20, 0.30, -1.0, 5.0),
    ] {
        let model = FactorLevyProcess2D::single_factor(
            BlackScholesLevy { sigma: 1.0 },
            [sig1, rho * sig2],
            [
                BlackScholesLevy { sigma: 0.0 },
                BlackScholesLevy { sigma: 0.0 },
            ],
            r,
            q,
        )
        .unwrap();
        let call_spec = SpreadOptionSpec {
            spot1: 100.0,
            spot2: 95.0,
            weight1: 1.0,
            weight2: 1.0,
            strike: k_pos,
            expiry: t,
            option_type: OptionType::Call,
        };
        let put_spec = SpreadOptionSpec {
            option_type: OptionType::Put,
            ..call_spec
        };
        let c = price_spread_hurd_zhou(&model, &call_spec, &cfg).unwrap();
        let p = price_spread_hurd_zhou(&model, &put_spec, &cfg).unwrap();
        let parity = 100.0 * (-q[0] * t).exp() - 95.0 * (-q[1] * t).exp() - k_pos * (-r * t).exp();
        assert!(
            ((c - p) - parity).abs() < 1e-12,
            "single-factor parity failed (sig1={sig1}, sig2={sig2}, rho={rho}, K={k_pos})"
        );
    }

    // Near-tangency GL16 band Dual2 check (0 < s1 < s2, K just below g_max):
    // F1 = 102.020134, F2 = 95.954766, g_max + K ~ 17.6119; K = 17.4 gives tiny r_max < 0.01.
    let k_near = 17.4;
    let model_f = FactorLevyProcess2D::single_factor(
        BlackScholesLevy { sigma: 1.0 },
        [0.20, 0.30],
        [
            BlackScholesLevy { sigma: 0.0 },
            BlackScholesLevy { sigma: 0.0 },
        ],
        r,
        q,
    )
    .unwrap();
    let eval_f = |k_val: f64| -> f64 {
        let sp = SpreadOptionSpec {
            spot1: 100.0,
            spot2: 95.0,
            weight1: 1.0,
            weight2: 1.0,
            strike: k_val,
            expiry: t,
            option_type: OptionType::Call,
        };
        price_spread_hurd_zhou(&model_f, &sp, &cfg).unwrap()
    };
    let model_d2 = FactorLevyProcess2D::single_factor(
        BlackScholesLevy {
            sigma: Dual2::<1>::from_value(1.0),
        },
        [Dual2::from_value(0.20), Dual2::from_value(0.30)],
        [
            BlackScholesLevy {
                sigma: Dual2::from_value(0.0),
            },
            BlackScholesLevy {
                sigma: Dual2::from_value(0.0),
            },
        ],
        Dual2::from_value(r),
        [Dual2::from_value(q[0]), Dual2::from_value(q[1])],
    )
    .unwrap();
    let sp_d2 = SpreadOptionSpec {
        spot1: Dual2::<1>::from_value(100.0),
        spot2: Dual2::<1>::from_value(95.0),
        weight1: Dual2::<1>::from_value(1.0),
        weight2: Dual2::<1>::from_value(1.0),
        strike: Dual2::<1>::variable(k_near, 0),
        expiry: Dual2::<1>::from_value(t),
        option_type: OptionType::Call,
    };
    let p_d2 = price_spread_hurd_zhou(&model_d2, &sp_d2, &cfg).unwrap();
    let h = 1e-4;
    let fd1 = (eval_f(k_near + h) - eval_f(k_near - h)) / (2.0 * h);
    let fd2 = (eval_f(k_near + h) - 2.0 * p_d2.val + eval_f(k_near - h)) / (h * h);
    assert!(p_d2.val > 0.0);
    assert!((p_d2.d1[0] - fd1).abs() < 1e-7 * (1.0 + fd1.abs()));
    assert!((p_d2.d2[0][0] - fd2).abs() < 1e-4 * (1.0 + fd2.abs()));

    // TapeScope rollback hygiene on non-finite lane inside single-factor Gaussian spread pricer.
    let guard = TapeScope::guard_with_capacity(65_536);
    let s1_t = TapeScope::with_active(|tp| tp.input(100.0));
    let model_t = FactorLevyProcess2D::single_factor(
        BlackScholesLevy {
            sigma: TapeVar::from_f64(1.0),
        },
        [TapeVar::from_f64(0.20), TapeVar::from_f64(0.30)],
        [
            BlackScholesLevy {
                sigma: TapeVar::from_f64(0.0),
            },
            BlackScholesLevy {
                sigma: TapeVar::from_f64(0.0),
            },
        ],
        TapeVar::from_f64(r),
        [TapeVar::from_f64(q[0]), TapeVar::from_f64(q[1])],
    )
    .unwrap();
    let snap = TapeScope::with_active(|tp| tp.len());
    let bad_spec = SpreadOptionSpec {
        spot1: s1_t,
        spot2: TapeVar::from_f64(95.0),
        weight1: TapeVar::from_f64(1.0),
        weight2: TapeVar::from_f64(1.0),
        strike: TapeVar::from_f64(f64::NAN),
        expiry: TapeVar::from_f64(t),
        option_type: OptionType::Call,
    };
    assert!(price_spread_hurd_zhou(&model_t, &bad_spec, &cfg).is_err());
    assert_eq!(TapeScope::with_active(|tp| tp.len()), snap);
    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}

#[test]
fn hurd_zhou_rejects_out_of_bounds_grid_prices_in_any_units() {
    let model = FactorLevyProcess2D::bivariate_black_scholes(0.2, 0.24, 0.5, 0., [0., 0.]).unwrap();
    let grid = price_spread_hurd_zhou_fft_grid(
        &model,
        1.,
        &HurdZhouFftConfig {
            fft_power_of_two: 6,
            ..Default::default()
        },
    )
    .unwrap();
    let spot1 = (grid.x1_min + 60. * grid.dx).exp();
    let spot2 = (grid.x2_min + grid.dx).exp();
    for scale in [1., 1e-20, 1e150] {
        for option_type in [OptionType::Call, OptionType::Put] {
            let spec = SpreadOptionSpec {
                spot1: spot1 * scale,
                spot2: spot2 * scale,
                weight1: 1.,
                weight2: 1.,
                expiry: 1.,
                strike: scale,
                option_type,
            };
            for method in [GridInterpolation::Bilinear, GridInterpolation::Bicubic] {
                assert!(grid.price_spread(&spec, method).is_err());
            }
        }
    }
}

#[test]
fn spread_fourier_and_exchange_prices_scale_with_prepaid_legs() {
    let normalized = |spot: f64, rate: f64, kind: OptionType| {
        let model =
            FactorLevyProcess2D::bivariate_black_scholes(0.2, 0.24, 0.5, rate, [rate; 2]).unwrap();
        let spec = SpreadOptionSpec {
            spot1: spot,
            spot2: spot,
            weight1: 1.,
            weight2: 1.,
            strike: 0.1 * spot,
            expiry: 1.,
            option_type: kind,
        };
        let grid = price_spread_hurd_zhou_fft_grid(
            &model,
            1.,
            &HurdZhouFftConfig {
                fft_power_of_two: 7,
                u_max: 30.,
                center_x: [10.0_f64.ln(); 2],
                ..Default::default()
            },
        )
        .unwrap();
        let scale = (spot.ln() - rate).exp();
        [
            price_spread_hurd_zhou(&model, &spec, &Default::default()).unwrap(),
            grid.price_spread(&spec, GridInterpolation::Bicubic)
                .unwrap(),
            margrabe_black_scholes_price(spot, spot, 1., 1., 0.2, 0.24, 0.5, rate, rate, 1., kind)
                .unwrap(),
            price_exchange_levy_margrabe(&model, spot, spot, 1., 1., 1., kind).unwrap(),
            kirk_spread_approximation(&spec, 0.2, 0.24, 0.5, rate, rate, rate).unwrap(),
        ]
        .map(|p| p / scale)
    };
    for kind in [OptionType::Call, OptionType::Put] {
        let expected = normalized(1., 0., kind);
        // Condition on Z2 and integrate the remaining Black price against
        // its Gaussian density. The put includes the 0.1 strike by parity.
        let call = 0.046_392_513_517_387_35;
        let reference = if kind.is_call() { call } else { call + 0.1 };
        assert!((expected[0] - reference).abs() < 5e-12);
        assert!((expected[1] - reference).abs() < 2e-6);
        for (s, r) in [(1e150, 800.), (1e-150, -800.)] {
            for (p, want) in normalized(s, r, kind).into_iter().zip(expected) {
                assert!((p - want).abs() < 5e-12, "price={p} ref={want}");
            }
        }
    }
}

#[test]
fn one_stochastic_leg_keeps_the_gaussian_atm_time_value() {
    for sigma in [1e-8_f64, 1e-16, 1e-150, 1e-200] {
        for (s1, s2) in [(sigma, 0.), (0., sigma)] {
            let model =
                FactorLevyProcess2D::bivariate_black_scholes(s1, s2, 0., 0., [0., 0.]).unwrap();
            for kind in [OptionType::Call, OptionType::Put] {
                let spec = SpreadOptionSpec {
                    spot1: 1.,
                    spot2: 0.5,
                    weight1: 1.,
                    weight2: 1.,
                    strike: 0.5,
                    expiry: 1.,
                    option_type: kind,
                };
                let active = if s1 > 0. { 1. } else { 0.5 };
                let values = [
                    price_spread_hurd_zhou(&model, &spec, &Default::default()).unwrap() / active,
                    kirk_spread_approximation(&spec, s1, s2, 0., 0., 0., 0.).unwrap() / active,
                    margrabe_black_scholes_price(1., 1., 1., 1., s1, s2, 0., 0., 0., 1., kind)
                        .unwrap(),
                    price_exchange_levy_margrabe(&model, 1., 1., 1., 1., 1., kind).unwrap(),
                ];
                for price in values {
                    assert!(
                        (price / sigma - 1. / TAU.sqrt()).abs() < 2e-13,
                        "s1={s1} s2={s2} {kind:?} values={values:?}"
                    );
                }
            }
        }
    }
}

fn unit_spread<T: Real>(strike: T) -> SpreadOptionSpec<T> {
    SpreadOptionSpec {
        spot1: T::one(),
        spot2: T::one(),
        weight1: T::one(),
        weight2: T::one(),
        expiry: T::one(),
        strike,
        option_type: OptionType::Call,
    }
}

#[test]
fn exchange_with_one_jump_clock_preserves_small_conditional_claims() {
    let g = LevyComponent::from(BlackScholesLevy { sigma: 0. });
    for (lambda_j, mu_j, delta_j, expected) in [
        (1., 0., 1e-13, 30_845.92415256029),
        (1., 0., 1e-9, 308_459_241.61756355),
        (1e-14, 0.1, 0.2, 1_632.2113422719955),
    ] {
        // Independent 65-digit cash-measure sum over n=0..45.
        let m = LevyComponent::from(MertonJumpDiffusion {
            sigma: 0.,
            lambda_j,
            mu_j,
            delta_j,
        });
        for idio in [[m, g], [g, m]] {
            let pair = FactorLevyProcess2D::single_factor(
                BlackScholesLevy { sigma: 0.25 },
                [0.5, 0.5],
                idio,
                0.02,
                [0.; 2],
            )
            .unwrap();
            for kind in [OptionType::Call, OptionType::Put] {
                let p = price_exchange_levy_margrabe(&pair, 1e18, 1e18, 1., 1., 1., kind).unwrap();
                assert!((p / expected - 1.).abs() < 1e-12, "{p} vs {expected}");
            }
        }
    }
}

#[test]
fn exchange_conditions_on_independent_counts_and_tilts_shared_jumps() {
    // A martingale-normalized jump is unchanged by swapping numerator
    // and denominator under the other leg's numeraire. The counts add.
    for delta_j in [1e-13, 1e-9, 0.2] {
        let m = MertonJumpDiffusion {
            sigma: 0.,
            lambda_j: 1.,
            mu_j: -0.5 * delta_j * delta_j,
            delta_j,
        };
        let model =
            FactorLevyProcess2D::new(Vec::<BlackScholesLevy>::new(), vec![], [m, m], 0., [0.; 2])
                .unwrap();
        let expected = MertonJumpDiffusion { lambda_j: 2., ..m }
            .try_merton_series_price(1., 1., 0., 0., 1., OptionType::Call, 512)
            .unwrap();
        let p = price_exchange_levy_margrabe(&model, 1., 1., 1., 1., 1., OptionType::Call).unwrap();
        assert!((p / expected - 1.).abs() < 1e-12, "{p} vs {expected}");
    }
    // Independent 65-digit cash-measure sum. For loading a and count n
    // each leg is multiplied by exp(n h - lambda expm1(h)),
    // h = a mu + a² delta² / 2. Condition on n before differentiating.
    let c = Dual2::<2>::from_value;
    for (lambda, p, d1, d2, diffusion_gamma) in [
        (0., 0.08, 0.07386851757196101, -0.05300323808570889, 0.),
        (
            1e-14,
            0.08000000000000074,
            0.07386851757196049,
            -0.05300323808570825,
            1.8146751046413023e-14,
        ),
        (
            0.7,
            0.12167479733397196,
            0.04857962474144602,
            -0.023652548341842168,
            0.8175470473410003,
        ),
    ] {
        let m = MertonJumpDiffusion {
            sigma: Dual2::variable(0., 1),
            lambda_j: Dual2::variable(lambda, 0),
            mu_j: c(-0.08),
            delta_j: c(0.22),
        };
        let model = FactorLevyProcess2D::single_factor(
            m,
            [c(1.25), c(0.25)],
            [BlackScholesLevy { sigma: c(0.) }; 2],
            c(0.),
            [c(0.); 2],
        )
        .unwrap();
        let price = price_exchange_levy_margrabe(
            &model,
            c(1.1),
            c(1.02),
            c(1.),
            c(1.),
            c(1.),
            OptionType::Call,
        )
        .unwrap();
        for (actual, expected) in [
            (price.val, p),
            (price.d1[0], d1),
            (price.d2[0][0], d2),
            (price.d2[1][1], diffusion_gamma),
        ] {
            assert!((actual - expected).abs() < 2e-13, "{price:?}");
        }
    }
}

#[test]
fn sub_ulp_carry_changes_the_exchange_and_deterministic_spread() {
    let spot = 1e18;
    let q = 1e-18;
    let model = FactorLevyProcess2D::bivariate_black_scholes(0., 0., 1., 0., [0., q]).unwrap();
    let sp = SpreadOptionSpec {
        spot1: spot,
        spot2: spot,
        ..unit_spread(0.25)
    };
    let call = OptionType::Call;
    for value in [
        margrabe_black_scholes_price(spot, spot, 1., 1., 0.2, 0.2, 1., 0., q, 1., call).unwrap(),
        price_exchange_levy_margrabe(&model, spot, spot, 1., 1., 1., call).unwrap(),
        price_spread_hurd_zhou(&model, &sp, &Default::default()).unwrap() + sp.strike,
        kirk_spread_approximation(&sp, 0., 0., 1., 0., 0., q).unwrap() + sp.strike,
    ] {
        assert!((value + spot * (-q).exp_m1()).abs() < 1e-14, "{value}");
    }
}

#[test]
fn implied_spread_roots_cover_the_open_domain_and_reject_unidentified_endpoints() {
    let cfg = HurdZhouQuadConfig::default();
    let sp = unit_spread(0.);
    for (s, rho) in [(0.0001, 0.5), (5., 0.5), (0.25, 0.9999), (0.25, -0.9999)] {
        let target = Real::erf(s * (1_f64 - rho).sqrt() * 0.5);
        let vol = try_implied_spread_vol(target, &sp, rho, 0., 0., 0., &cfg).unwrap();
        let corr = try_implied_correlation_spread(target, &sp, s, s, 0., 0., 0., &cfg).unwrap();
        assert!(
            (vol - s).abs() < 1e-11 * s && (corr - rho).abs() < 1e-11,
            "{s} {rho} -> {vol} {corr}"
        );
    }
    for (s, rho, k) in [
        (0.0001, 0.5, 0.00001),
        (5., 0.2, 0.05),
        (0.25, 0.9999, 0.0001),
    ] {
        let sp = unit_spread(k);
        let target = exact_gaussian_spread_conditional_bs(&sp, s, s, rho, 0., 0., 0.);
        let vol = try_implied_spread_vol(target, &sp, rho, 0., 0., 0., &cfg).unwrap();
        let corr = try_implied_correlation_spread(target, &sp, s, s, 0., 0., 0., &cfg).unwrap();
        assert!(
            (vol - s).abs() < 1e-9 * s && (corr - rho).abs() < 1e-9,
            "{s} {rho} -> {vol} {corr}"
        );
    }
    // Conditioning on the second normal gives this ATM premium at
    // sigma = 1. A polishing step may round above the doubling bracket.
    let at_one = SpreadOptionSpec {
        spot1: 1.05,
        ..unit_spread(0.05)
    };
    let vol = try_implied_spread_vol(0.13103877808690131, &at_one, 0.95, 0., 0., 0., &cfg).unwrap();
    assert!((vol - 1.).abs() < 1e-12);
    for p in [0., 1.] {
        assert!(try_implied_spread_vol(p, &sp, 0., 0., 0., 0., &cfg).is_err());
    }
    for (a, b, rho) in [
        (0.2, 0.25, -1.),
        (0.2, 0.25, 1.),
        (1. / 31., 3. / 38., -1.),
        (1. / 31., 1. / 38., 1.),
    ] {
        let p =
            margrabe_black_scholes_price(1., 1., 1., 1., a, b, rho, 0., 0., 1., OptionType::Call)
                .unwrap();
        assert!(try_implied_correlation_spread(p, &sp, a, b, 0., 0., 0., &cfg).is_err());
    }
}

#[test]
fn one_factor_spread_boundary_preserves_high_order_strike_risk() {
    use ql_ad::Jet1;
    type D = Jet1<Jet1<Jet1<Jet1<Dual2<1>>>>>;
    let k = D::variable(Jet1::variable(Jet1::variable(Jet1::variable(
        Dual2::variable(0.1, 0),
    ))));
    let z = D::zero();
    let m = FactorLevyProcess2D::bivariate_black_scholes(
        D::from_f64(0.5),
        D::from_f64(0.25),
        D::one(),
        z,
        [z; 2],
    )
    .unwrap();
    // Differentiate the closed form whose exercise point solves
    // exp(-1/8) y² - exp(-1/32) y - K = 0 for y=exp(Z/4).
    let p = price_spread_hurd_zhou(&m, &unit_spread(k), &HurdZhouQuadConfig::default()).unwrap();
    assert!((p.dv.dv.dv.dv.d2[0][0] - 187.75296428713657).abs() < 2e-8);
}

#[test]
fn nested_spread_inversions_recover_the_input_to_fourth_order() {
    use ql_ad::Jet1;
    type D = Jet1<Jet1<Dual2<1>>>;
    let cfg = HurdZhouQuadConfig::default();
    let zero = D::zero();
    let z = D::variable(Jet1::variable(Dual2::variable(0., 0)));
    let s = z + 0.25;
    let rho = z + 0.5;
    let sd = s * ((D::one() - rho) * 2.).sqrt();
    let atm = (sd / (2. * 2_f64.sqrt())).erf();
    // With equal forwards and volatilities, S1-S2 = 2 G sinh(sd Z/2).
    // G is independent of Z. Its inverse moments give f(0) and f''(0).
    let log_variance = s * s * (D::one() + rho) * 0.5;
    let density = ((s * s + log_variance) * 0.5).exp() / sd / TAU.sqrt();
    let second = -((s * s * 3. + log_variance * 9.) * 0.5).exp() / sd / TAU.sqrt()
        * (D::one() / (sd * sd) + 0.25);
    let at_zero = atm - z * 0.5 + density * z * z * 0.5 + second * z * z * z * z / 24.;
    let spec = unit_spread(D::from_f64(0.05));
    let model = FactorLevyProcess2D::bivariate_black_scholes(s, s, rho, zero, [zero; 2]).unwrap();
    let positive = price_spread_hurd_zhou(&model, &spec, &cfg).unwrap();
    for (sp, target) in [
        (unit_spread(zero), atm),
        (unit_spread(z), at_zero),
        (spec, positive),
    ] {
        let vol = try_implied_spread_vol(target, &sp, rho, zero, zero, zero, &cfg).unwrap();
        let corr =
            try_implied_correlation_spread(target, &sp, s, s, zero, zero, zero, &cfg).unwrap();
        for err in [vol - s, corr - rho] {
            for v in [
                err.val(),
                err.dv.val(),
                err.dv.dv.val(),
                err.dv.v.d2[0][0],
                err.dv.dv.d2[0][0],
            ] {
                assert!(v.abs() < 2e-8, "K={} error={v}", sp.strike.val());
            }
        }
    }
}

#[test]
fn implied_spread_roots_do_not_depend_on_the_cash_unit() {
    let (sigma, rho) = (0.37, -0.42);
    let cfg = HurdZhouQuadConfig::default();
    let model =
        FactorLevyProcess2D::bivariate_black_scholes(sigma, sigma, rho, 0., [0., 0.]).unwrap();
    let spec = |s, k| SpreadOptionSpec {
        spot1: s,
        spot2: s,
        weight1: 1.,
        weight2: 1.,
        strike: k * s,
        expiry: 1.,
        option_type: OptionType::Call,
    };
    for strike in [0., 0.1] {
        let target = if strike == 0. {
            margrabe_black_scholes_price(
                1.,
                1.,
                1.,
                1.,
                sigma,
                sigma,
                rho,
                0.,
                0.,
                1.,
                OptionType::Call,
            )
            .unwrap()
        } else {
            price_spread_hurd_zhou(&model, &spec(1., strike), &cfg).unwrap()
        };
        for s in [1e-200, 1e-30, 1., 1e200] {
            let input = spec(s, strike);
            let corr =
                try_implied_correlation_spread(s * target, &input, sigma, sigma, 0., 0., 0., &cfg)
                    .unwrap();
            let vol = try_implied_spread_vol(s * target, &input, rho, 0., 0., 0., &cfg).unwrap();
            assert!(
                (corr - rho).abs() < 2e-11 && (vol - sigma).abs() < 2e-11,
                "s={s} strike={strike} corr={corr} vol={vol}"
            );
        }
    }
}

#[test]
fn jump_exchange_normalizes_each_leg_before_the_lewis_integral() {
    let base = MertonJumpDiffusion {
        sigma: 0.19,
        mu_j: -0.2,
        delta_j: 0.3,
        lambda_j: 0.5,
    };
    let price = |s: f64, r: f64| {
        let model =
            FactorLevyProcess2D::new(Vec::<BlackScholesLevy>::new(), vec![], [base; 2], r, [r; 2])
                .unwrap();
        let value =
            price_exchange_levy_margrabe(&model, s, s, 1., 1., 1., OptionType::Call).unwrap();
        value / (s.ln() - r).exp()
    };
    // Independent Black mixture over both Poisson jump counts 0..=35.
    let reference = 0.159_431_753_427_467_06;
    assert!((price(1., 0.) - reference).abs() < 2e-12);
    for (s, r) in [(1e-200, 0.), (1e200, 0.), (1e-150, -800.), (1e150, 800.)] {
        let p = price(s, r);
        assert!(
            (p - reference).abs() < 2e-12,
            "s={s} r={r} p={p} ref={reference}"
        );
    }
}
