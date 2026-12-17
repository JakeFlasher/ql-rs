use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_instruments::OptionType;
use ql_levy::{
    BlackScholesLevy, CgmyProcess, FactorLevyProcess2D, GridInterpolation, HurdZhouFftConfig,
    HurdZhouQuadConfig, KouJumpDiffusion, LevyComponent, MertonJumpDiffusion, MultiAssetFactorLevy,
    SpreadOptionSpec, VarianceGamma, complex_ln_gamma, hurd_zhou_log_payoff_transform,
    hurd_zhou_payoff_transform, kirk_spread_approximation, margrabe_black_scholes_price,
    price_exchange_levy_margrabe, price_spread_hurd_zhou, price_spread_hurd_zhou_fft_grid,
    try_implied_correlation_spread, try_implied_spread_vol,
};
use ql_vol::{TwoAssetIntegration, TwoAssetLaw, TwoAssetModel};
use std::f64::consts::{PI, TAU};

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

    let snap = TapeScope::with_active(|t| t.len());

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
    let grid_t = price_spread_hurd_zhou_fft_grid(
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
    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}
