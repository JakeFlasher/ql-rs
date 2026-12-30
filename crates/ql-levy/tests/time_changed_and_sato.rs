use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_instruments::OptionType;
use ql_levy::{
    BarrierBermudanKind, BarrierBermudanSpec, BlackScholesLevy, CgmyCir, CgmyProcess, CgmySato,
    CirClockParams, ContTankovBatesSvjPideSpec, ExerciseStyle, FactorLevyProcess2D,
    ForwardStartCliquetKind, ForwardStartCliquetSpec, HurdZhouQuadConfig, KouCir, KouJumpDiffusion,
    LevyModel, MomentCertifiedCosConfig, NigCir, NigSato, NormalInverseGaussian,
    OccupationContractKind, OptionSurfaceSlice, ProjAsianSpec, ProjBarrierSide, ProjOccupationSpec,
    ProjSplineOrder, SatoCalibrationFamily, SatoProcess, SpreadOptionSpec,
    SurfaceCalibrationConfig, TclpCalibrationFamily, TimeChangedLevy, TimeChangedSatoError,
    VarianceGamma, VgCir, VgSato, calibrate_sato_surface_ift, calibrate_tclp_surface_ift,
    cos_levy_price_strip, lewis_levy_price_strip, price_aproj_arithmetic_asian,
    price_proj_occupation, price_sato_aproj_arithmetic_asian, price_sato_bproj_barrier_bermudan,
    price_sato_forward_start_cliquet, price_spread_hurd_zhou,
    price_tclp_ctmc_bproj_barrier_bermudan, price_tclp_forward_start_cliquet,
    try_cos_levy_certified_price_strip, try_cos_sato_price_strip, try_cos_sato_price_strip_simd,
    try_cos_tclp_price_strip, try_cos_tclp_price_strip_simd,
    try_evaluate_cont_tankov_bates_svj_characteristic_and_pide,
};
use ql_vol::{
    black_scholes_price, implied_black_vol, normal_sabr::try_heston_log_return_cumulants,
};

// ============================================================================
// Independent Test Oracles (Cauchy Contour Cumulants & Deterministic CIR-NIG MC)
// ============================================================================

/// Independent 32-point Cauchy-circle contour extraction of the first four cumulants
/// of $\ln \Phi_T(u - i\eta)$ from any shifted log-CF callback `(u, eta) -> (re, im)`.
fn cauchy_contour_cumulants(
    radius: f64,
    log_cf_shifted: impl Fn(f64, f64) -> (f64, f64),
) -> [f64; 4] {
    const N: usize = 32;
    let mut c = [0.0_f64; 4];
    for k in 0..N {
        let th = std::f64::consts::TAU * (k as f64) / (N as f64);
        // w = R e^{i th} => u - i eta = -i w = R sin(th) - i R cos(th)
        let (re, im) = log_cf_shifted(radius * th.sin(), radius * th.cos());
        for m in 1..=4 {
            let (s, cs) = (m as f64 * th).sin_cos();
            c[m - 1] += re * cs + im * s;
        }
    }
    let fact = [1.0, 2.0, 6.0, 24.0];
    for m in 1..=4 {
        c[m - 1] *= fact[m - 1] / (N as f64 * radius.powi(m as i32));
    }
    c
}

/// Deterministic Xoshiro256** PRNG + Box-Muller + exact Michael-Schucany-Haas Inverse Gaussian
/// sampler for completely independent CIR-subordinated NIG Monte Carlo validation.
struct Rng {
    s: [u64; 4],
}

impl Rng {
    fn new(seed: u64) -> Self {
        let mut x = seed;
        let mut next_sm = || {
            x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        Self {
            s: [next_sm(), next_sm(), next_sm(), next_sm()],
        }
    }

    fn next_u64(&mut self) -> u64 {
        let res = (self.s[1].wrapping_mul(5)).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        res
    }

    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    fn normal(&mut self) -> f64 {
        let u1 = self.uniform().clamp(1e-15, 1.0 - 1e-15);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    /// Exact Michael–Schucany–Haas (1976) sampler for $I \sim \mathrm{IG}(\mu, \lambda)$.
    fn inv_gaussian(&mut self, mu: f64, lambda: f64) -> f64 {
        if mu <= 0.0 || lambda <= 0.0 {
            return 0.0;
        }
        let z = self.normal();
        let y = z * z;
        let x = mu + (mu * mu * y) / (2.0 * lambda)
            - (mu / (2.0 * lambda)) * (4.0 * mu * lambda * y + mu * mu * y * y).sqrt();
        let u = self.uniform();
        if u <= mu / (mu + x) { x } else { (mu * mu) / x }
    }
}

/// Simulate CIR-subordinated leveraged `NigCir` paths on `monitoring_dates` with `substeps`
/// per monitoring interval (full-truncation Euler CIR + exact IG-subordinated NIG increments).
#[allow(clippy::too_many_arguments)]
fn simulate_nig_cir_paths(
    model: &NigCir<f64>,
    spot: f64,
    rate: f64,
    div_yield: f64,
    expiry: f64,
    monitoring_dates: usize,
    substeps: usize,
    n_paths: usize,
    seed: u64,
) -> Vec<Vec<f64>> {
    let mut rng = Rng::new(seed);
    let dt_mon = expiry / monitoring_dates as f64;
    let h = dt_mon / substeps as f64;
    let sqrt_h = h.sqrt();
    let omega_l = model.base.martingale_compensator();
    let gamma0 =
        ((model.base.alpha - model.base.beta) * (model.base.alpha + model.base.beta)).sqrt();
    let rho_bar = (1.0 - model.rho * model.rho).sqrt();
    let half_sig2 = 0.5 * model.sigma_diff * model.sigma_diff;

    let mut paths = Vec::with_capacity(n_paths);
    for _ in 0..n_paths {
        let mut v = model.clock.v0;
        let mut log_s = spot.ln();
        let mut traj = Vec::with_capacity(monitoring_dates);
        for _ in 0..monitoring_dates {
            let mut y_inc = 0.0_f64;
            let mut diff_inc = 0.0_f64;
            for _ in 0..substeps {
                let z_v = rng.normal();
                let z_perp = rng.normal();
                let z_s = model.rho * z_v + rho_bar * z_perp;
                let v_pos = v.max(0.0);
                let sqrt_v = v_pos.sqrt();
                y_inc += v_pos * h;
                diff_inc += model.sigma_diff * sqrt_v * sqrt_h * z_s;
                v = v
                    + model.clock.kappa * (model.clock.theta - v_pos) * h
                    + model.clock.xi * sqrt_v * sqrt_h * z_v;
            }
            // Exact NIG(alpha, beta, delta * y_inc, sigma * sqrt(y_inc)) increment:
            let ig = if model.base.delta > 0.0 && y_inc > 0.0 {
                let d_y = model.base.delta * y_inc;
                rng.inv_gaussian(d_y / gamma0, d_y * d_y)
            } else {
                0.0
            };
            let nig_jump = model.base.beta * ig + ig.sqrt() * rng.normal();
            let base_diff = model.base.sigma * y_inc.sqrt() * rng.normal();
            log_s += (rate - div_yield) * dt_mon
                + (omega_l - half_sig2) * y_inc
                + nig_jump
                + base_diff
                + diff_inc;
            traj.push(log_s.exp());
        }
        paths.push(traj);
    }
    paths
}

fn mc_mean_se(payoffs: &[f64]) -> (f64, f64) {
    let n = payoffs.len() as f64;
    let mean = payoffs.iter().sum::<f64>() / n;
    let var = payoffs.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, (var / n).sqrt())
}

fn build_synthetic_surface_from_prices(
    spot: f64,
    expiries: &[f64],
    strikes_per_slice: &[Vec<f64>],
    rate: f64,
    div_yield: f64,
    price_fn: impl Fn(f64, &[f64], &[OptionType]) -> Vec<f64>,
    iv_noise: Option<&[Vec<f64>]>,
) -> Vec<OptionSurfaceSlice> {
    let mut slices = Vec::with_capacity(expiries.len());
    for (k, &t) in expiries.iter().enumerate() {
        let strikes = strikes_per_slice[k].clone();
        let fwd = spot * ((rate - div_yield) * t).exp();
        let df = (-rate * t).exp();
        let option_types: Vec<OptionType> = strikes
            .iter()
            .map(|&strike| {
                if strike >= fwd {
                    OptionType::Call
                } else {
                    OptionType::Put
                }
            })
            .collect();
        let prices = price_fn(t, &strikes, &option_types);
        let mut ivs = Vec::with_capacity(strikes.len());
        for (j, (&strike, &ot)) in strikes.iter().zip(option_types.iter()).enumerate() {
            let mut iv = implied_black_vol(fwd, strike, t, prices[j] / df, ot.is_call())
                .expect("synthetic market price must invert to valid IV");
            if let Some(noise) = iv_noise {
                iv += noise[k][j];
            }
            ivs.push(iv);
        }
        slices.push(OptionSurfaceSlice {
            expiry: t,
            rate,
            div_yield,
            strikes,
            implied_vols: ivs,
            option_types,
            weights: None,
        });
    }
    slices
}

// ============================================================================
// TEST 1: NIG Martingale, Cumulants, Cancellation-Free Gaussian Limit & Engines
// ============================================================================

#[test]
fn nig_martingale_cumulants_gaussian_limit_and_engine_unlock() {
    let r = 0.04;
    let q = 0.015;
    let t = 1.25;
    let spot = 100.0;
    let strikes = [85.0, 95.0, 100.0, 105.0, 115.0];

    let models = [
        NormalInverseGaussian::pure_jump(15.0, -4.5, 0.55),
        NormalInverseGaussian::new(22.0, 3.2, 0.40, 0.08),
        NormalInverseGaussian::pure_jump(1.0e5, -2.5, 0.04 * 1.0e5),
    ];

    for nig in models {
        // 1. Exact martingale identity Phi_T(-i) = exp((r - q) * T) (< 1e-13):
        let om = nig.martingale_compensator();
        let (re_m1, im_m1) = nig.char_exponent_shifted(0.0, 1.0);
        let log_phi_m1 = (r - q + om + re_m1) * t;
        let phi_m1_re = log_phi_m1.exp() * (im_m1 * t).cos();
        let phi_m1_im = log_phi_m1.exp() * (im_m1 * t).sin();
        let target = ((r - q) * t).exp();
        assert!(
            (phi_m1_re - target).abs() < 1e-13 && phi_m1_im.abs() < 1e-13,
            "NIG martingale mismatch for {nig:?}: ({phi_m1_re}, {phi_m1_im}) vs {target}"
        );

        // 2. Exact analytical cumulants vs 32-point Cauchy contour (< 1e-11):
        let (c1, c2, c3, c4) = nig.cumulants_4(r, q, t).unwrap();
        let contour = cauchy_contour_cumulants(0.25, |u, eta| {
            let (pr, pi) = nig.char_exponent_shifted(u, eta);
            let drift = r - q + om;
            ((eta * drift + pr) * t, (u * drift + pi) * t)
        });
        for (idx, (got, exp)) in [c1, c2, c3, c4].into_iter().zip(contour).enumerate() {
            assert!(
                (got - exp).abs() < 1e-11 * (1.0 + exp.abs()),
                "NIG cumulant c{} mismatch: got={got}, contour={exp}",
                idx + 1
            );
        }
    }

    // 3. Cross-engine parity for non-degenerate NIG: COS, certified COS, Lewis, PROJ, APROJ, Hurd-Zhou!
    let nig = NormalInverseGaussian::pure_jump(14.0, -3.8, 0.50);
    let cos_ref = cos_levy_price_strip(&nig, spot, &strikes, r, q, t, OptionType::Call, 512);
    let cert = try_cos_levy_certified_price_strip(
        &nig,
        spot,
        &strikes,
        r,
        q,
        t,
        OptionType::Call,
        &MomentCertifiedCosConfig::default(),
    )
    .unwrap();
    let lewis = lewis_levy_price_strip(&nig, spot, &strikes, r, q, t, OptionType::Call, 512);
    for j in 0..strikes.len() {
        assert!(
            (cos_ref[j] - cert.prices[j]).abs() < 1e-11,
            "NIG COS vs certified COS mismatch at K={}: {} vs {}",
            strikes[j],
            cos_ref[j],
            cert.prices[j]
        );
        assert!(
            (cos_ref[j] - lewis[j]).abs() < 1e-9,
            "NIG COS vs Lewis mismatch at K={}: {} vs {}",
            strikes[j],
            cos_ref[j],
            lewis[j]
        );
    }

    // 1-date APROJ under NIG == COS (< 1e-8):
    let asian_1 = price_aproj_arithmetic_asian(
        &nig,
        &ProjAsianSpec {
            spot,
            strike: 100.0,
            rate: r,
            div_yield: q,
            expiry: t,
            option_type: OptionType::Call,
            monitoring_dates: 1,
            grid_power: 10,
            include_spot_in_average: false,
        },
    )
    .unwrap();
    assert!(
        (asian_1.price - cos_ref[2]).abs() < 1e-8,
        "NIG 1-date APROJ vs COS: {} vs {}",
        asian_1.price,
        cos_ref[2]
    );

    // NIG inside multi_asset_fourier Hurd-Zhou spread engine:
    let factor_nig = FactorLevyProcess2D::new(
        vec![NormalInverseGaussian::pure_jump(18.0, -2.5, 0.30)],
        vec![[0.85, 0.75]],
        [
            NormalInverseGaussian::pure_jump(20.0, -1.5, 0.20),
            NormalInverseGaussian::pure_jump(20.0, -1.0, 0.20),
        ],
        r,
        [q, q],
    )
    .unwrap();
    let spread = price_spread_hurd_zhou(
        &factor_nig,
        &SpreadOptionSpec {
            spot1: 105.0,
            spot2: 100.0,
            weight1: 1.0,
            weight2: 1.0,
            strike: 4.0,
            expiry: 1.0,
            option_type: OptionType::Call,
        },
        &HurdZhouQuadConfig::default(),
    )
    .unwrap();
    assert!(
        spread.is_finite() && spread > (105.0 * (-q).exp() - 100.0 * (-q).exp() - 4.0 * (-r).exp()),
        "NIG Hurd-Zhou spread option must exceed discounted forward intrinsic: {spread}"
    );

    // 4. Exact Gaussian degeneracy: NIG(alpha -> inf, delta/alpha = sigma0^2) == BlackScholesLevy(sigma0):
    let sigma0 = 0.24_f64;
    let alpha_big = 1.0e6_f64;
    let nig_gauss = NormalInverseGaussian::pure_jump(alpha_big, -1.5, sigma0 * sigma0 * alpha_big);
    let bsm = BlackScholesLevy { sigma: sigma0 };
    let nig_prices =
        cos_levy_price_strip(&nig_gauss, spot, &strikes, r, q, t, OptionType::Call, 256);
    let bsm_prices = cos_levy_price_strip(&bsm, spot, &strikes, r, q, t, OptionType::Call, 256);
    for j in 0..strikes.len() {
        assert!(
            (nig_prices[j] - bsm_prices[j]).abs() < 1e-8,
            "NIG -> BSM limit failed at K={}: {} vs {}",
            strikes[j],
            nig_prices[j],
            bsm_prices[j]
        );
    }
}

// ============================================================================
// TEST 2: Sato Martingale, Cumulants, Strip Certification & Exact Degeneracies
// ============================================================================

#[test]
fn sato_martingale_cumulants_and_exact_degeneracies() {
    let r = 0.035;
    let q = 0.01;
    let spot = 100.0;
    let strikes = [85.0, 95.0, 100.0, 105.0, 115.0];
    let cos_cfg = MomentCertifiedCosConfig::default();

    let nig_sato: NigSato<f64> =
        SatoProcess::new(NormalInverseGaussian::pure_jump(16.0, -3.5, 0.45), 0.65);
    let vg_sato: VgSato<f64> = SatoProcess::new(
        VarianceGamma {
            sigma: 0.18,
            nu: 0.25,
            theta: -0.12,
        },
        0.58,
    );
    let cgmy_sato: CgmySato<f64> = SatoProcess::new(
        CgmyProcess {
            sigma: 0.0,
            c: 0.35,
            g: 7.5,
            m: 11.0,
            y: 0.75,
        },
        0.62,
    );

    // 1. Martingale Phi_T(-i) = exp((r-q)T) (< 1e-13) and exact cumulants vs Cauchy contour (< 1e-11):
    for t in [0.25, 1.0, 1.8] {
        let target = ((r - q) * t).exp();

        let (nr, ni) = nig_sato.marginal_log_cf_shifted(0.0, 1.0, r, q, t).unwrap();
        assert!((nr.exp() * ni.cos() - target).abs() < 1e-13 && ni.abs() < 1e-13);

        let (vr, vi) = vg_sato.marginal_log_cf_shifted(0.0, 1.0, r, q, t).unwrap();
        assert!((vr.exp() * vi.cos() - target).abs() < 1e-13 && vi.abs() < 1e-13);

        let (cr, ci) = cgmy_sato
            .marginal_log_cf_shifted(0.0, 1.0, r, q, t)
            .unwrap();
        assert!((cr.exp() * ci.cos() - target).abs() < 1e-13 && ci.abs() < 1e-13);

        // Exact cumulants vs Cauchy contour:
        let (c1, c2, c3, c4) = nig_sato.cumulants(r, q, t).unwrap();
        let ref_c = cauchy_contour_cumulants(0.2, |u, eta| {
            nig_sato.marginal_log_cf_shifted(u, eta, r, q, t).unwrap()
        });
        for i in 0..4 {
            assert!(
                ([c1, c2, c3, c4][i] - ref_c[i]).abs() < 1e-11 * (1.0 + ref_c[i].abs()),
                "NigSato cumulant {} mismatch at T={t}",
                i + 1
            );
        }
    }

    // 2. Self-similar constant skewness & excess kurtosis across maturity T:
    let (_, c2_a, c3_a, c4_a) = cgmy_sato.cumulants(r, q, 0.35).unwrap();
    let (_, c2_b, c3_b, c4_b) = cgmy_sato.cumulants(r, q, 2.25).unwrap();
    let skew_a = c3_a / c2_a.powf(1.5);
    let skew_b = c3_b / c2_b.powf(1.5);
    let kurt_a = c4_a / (c2_a * c2_a);
    let kurt_b = c4_b / (c2_b * c2_b);
    assert!(
        (skew_a - skew_b).abs() < 1e-13,
        "Sato skewness must be maturity-invariant"
    );
    assert!(
        (kurt_a - kurt_b).abs() < 1e-13,
        "Sato excess kurtosis must be maturity-invariant"
    );

    // 3. Exact degeneracy at T = 1.0, gamma = 1.0: Sato == stationary COS / BPROJ / APROJ (< 1e-12):
    let nig_base = NormalInverseGaussian::pure_jump(14.0, -3.2, 0.42);
    let sato_g1 = SatoProcess::new(nig_base, 1.0);
    let sato_cos = try_cos_sato_price_strip(
        &sato_g1,
        spot,
        &strikes,
        r,
        q,
        1.0,
        OptionType::Call,
        &cos_cfg,
    )
    .unwrap()
    .prices;
    let stat_cos =
        cos_levy_price_strip(&nig_base, spot, &strikes, r, q, 1.0, OptionType::Call, 512);
    for j in 0..strikes.len() {
        assert!(
            (sato_cos[j] - stat_cos[j]).abs() < 1e-12,
            "Sato(T=1, gamma=1) vs stationary COS mismatch: {} vs {}",
            sato_cos[j],
            stat_cos[j]
        );
    }

    // 4. Exact multi-period stationary degeneracy for SatoProcess<BlackScholesLevy> at gamma = 0.5 (all T & M):
    let bsm = BlackScholesLevy { sigma: 0.22 };
    let bsm_sato = SatoProcess::new(bsm, 0.5);
    let t_multi = 1.6;
    let sato_bsm_cos = try_cos_sato_price_strip(
        &bsm_sato,
        spot,
        &strikes,
        r,
        q,
        t_multi,
        OptionType::Put,
        &cos_cfg,
    )
    .unwrap()
    .prices;
    let stat_bsm_cos =
        cos_levy_price_strip(&bsm, spot, &strikes, r, q, t_multi, OptionType::Put, 512);
    for j in 0..strikes.len() {
        assert!((sato_bsm_cos[j] - stat_bsm_cos[j]).abs() < 1e-13);
    }

    // Multi-date BPROJ Down-and-Out vs stationary price_proj_occupation (ResettingParisian Gamma=1 KO):
    let sato_do = price_sato_bproj_barrier_bermudan(
        &bsm_sato,
        &BarrierBermudanSpec {
            spot,
            strike: 100.0,
            rate: r,
            div_yield: q,
            expiry: t_multi,
            option_type: OptionType::Call,
            barrier_kind: BarrierBermudanKind::DownAndOut { barrier: 85.0 },
            exercise_style: ExerciseStyle::European,
            monitoring_dates: 6,
            grid_power: 9,
        },
    )
    .unwrap();
    let stat_do = price_proj_occupation(
        &bsm,
        &ProjOccupationSpec {
            spot,
            strike: 100.0,
            barrier: 85.0,
            rate: r,
            div_yield: q,
            expiry: t_multi,
            option_type: OptionType::Call,
            barrier_side: ProjBarrierSide::Down,
            contract_kind: OccupationContractKind::ResettingParisian {
                max_breach_steps: 1,
            },
            knock_in: false,
            monitoring_dates: 6,
            grid_power: 9,
            spline_order: ProjSplineOrder::Cubic,
        },
    )
    .unwrap();
    assert!(
        (sato_do.price - stat_do.price).abs() < 1e-12,
        "Sato BPROJ (BSM gamma=0.5) vs stationary BPROJ mismatch: {} vs {}",
        sato_do.price,
        stat_do.price
    );

    // Multi-date Sato APROJ (BSM gamma=0.5) vs stationary APROJ (< 1e-11):
    let asian_spec = ProjAsianSpec {
        spot,
        strike: 100.0,
        rate: r,
        div_yield: q,
        expiry: t_multi,
        option_type: OptionType::Call,
        monitoring_dates: 5,
        grid_power: 9,
        include_spot_in_average: false,
    };
    let sato_asian = price_sato_aproj_arithmetic_asian(&bsm_sato, &asian_spec).unwrap();
    let stat_asian = price_aproj_arithmetic_asian(&bsm, &asian_spec).unwrap();
    assert!(
        (sato_asian.price - stat_asian.price).abs() < 1e-11,
        "Sato APROJ (NUFFT) vs stationary APROJ mismatch: {} vs {}",
        sato_asian.price,
        stat_asian.price
    );

    // 5. Exact rescaling identity for arbitrary (T, gamma) NIG-Sato vs rescaled stationary NIG at T_eff=1:
    let t_arb = 1.65;
    let s_scale = t_arb.powf(nig_sato.gamma);
    let nig_rescaled = NormalInverseGaussian::pure_jump(
        nig_sato.base.alpha / s_scale,
        nig_sato.base.beta / s_scale,
        nig_sato.base.delta * s_scale,
    );
    let p_sato = try_cos_sato_price_strip(
        &nig_sato,
        spot,
        &strikes,
        r,
        q,
        t_arb,
        OptionType::Call,
        &cos_cfg,
    )
    .unwrap()
    .prices;
    // With r_eff = r * t_arb, q_eff = q * t_arb, T_eff = 1.0, the discounted expectation is identical!
    let p_rescaled = cos_levy_price_strip(
        &nig_rescaled,
        spot,
        &strikes,
        r * t_arb,
        q * t_arb,
        1.0,
        OptionType::Call,
        512,
    );
    for j in 0..strikes.len() {
        assert!(
            (p_sato[j] - p_rescaled[j]).abs() < 1e-12,
            "Sato rescaling identity mismatch at K={}: {} vs {}",
            strikes[j],
            p_sato[j],
            p_rescaled[j]
        );
    }

    // 6. 8-lane F64x8 SIMD Sato COS parity vs scalar COS (< 1e-13):
    let ots = vec![OptionType::Call; strikes.len()];
    let (simd_p, _) =
        try_cos_sato_price_strip_simd(&nig_sato, spot, &strikes, &ots, r, q, t_arb, &cos_cfg)
            .unwrap();
    for j in 0..strikes.len() {
        assert!(
            (simd_p[j] - p_sato[j]).abs() < 1e-13,
            "SIMD vs scalar Sato COS mismatch: {} vs {}",
            simd_p[j],
            p_sato[j]
        );
    }
}

// ============================================================================
// TEST 3: TCLP Martingale, Jet4 Cumulants, Heston Parity, xi -> 0 Limit & SIMD
// ============================================================================

#[test]
fn tclp_martingale_taylor_jet_cumulants_and_exact_degeneracies() {
    let r = 0.04;
    let q = 0.015;
    let t = 1.25;
    let spot = 100.0;
    let strikes = [85.0, 95.0, 100.0, 105.0, 115.0];
    let cos_cfg = MomentCertifiedCosConfig::default();

    let nig_cir: NigCir<f64> = TimeChangedLevy::new(
        NormalInverseGaussian::pure_jump(16.0, -3.5, 0.45),
        CirClockParams::new(1.0, 1.8, 1.15, 0.75),
        0.10,
        -0.65,
    );
    let vg_cir: VgCir<f64> = TimeChangedLevy::unleveraged(
        VarianceGamma {
            sigma: 0.18,
            nu: 0.25,
            theta: -0.10,
        },
        CirClockParams::new(1.0, 2.2, 0.9, 0.85),
    );
    let cgmy_cir: CgmyCir<f64> = TimeChangedLevy::unleveraged(
        CgmyProcess {
            sigma: 0.0,
            c: 0.30,
            g: 7.5,
            m: 12.0,
            y: 0.70,
        },
        CirClockParams::new(1.0, 1.6, 1.05, 0.60),
    );
    let kou_cir: KouCir<f64> = TimeChangedLevy::new(
        KouJumpDiffusion {
            sigma: 0.14,
            lambda_j: 0.6,
            p_up: 0.35,
            eta1: 9.0,
            eta2: 6.0,
        },
        CirClockParams::new(1.0, 2.0, 1.1, 0.70),
        0.08,
        -0.55,
    );

    // 1. Martingale Phi_T(-i) == exp((r-q)T) (< 1e-13) & Jet4 cumulants vs Cauchy contour (< 1e-11):
    let target = ((r - q) * t).exp();
    macro_rules! verify_tclp_family {
        ($name:expr, $m:expr) => {{
            let (lr, li) = $m.log_char_function_shifted(0.0, 1.0, r, q, t).unwrap();
            assert!(
                (lr.exp() * li.cos() - target).abs() < 1e-13 && li.abs() < 1e-13,
                "{} martingale failed: ({lr}, {li})",
                $name
            );
            let (k1, k2, k3, k4) = $m.cumulants(r, q, t).unwrap();
            let contour = cauchy_contour_cumulants(0.20, |u, eta| {
                $m.log_char_function_shifted(u, eta, r, q, t).unwrap()
            });
            for i in 0..4 {
                let got = [k1, k2, k3, k4][i];
                assert!(
                    (got - contour[i]).abs() < 1e-11 * (1.0 + contour[i].abs()),
                    "{} Jet4 cumulant c{} mismatch: got={got}, contour={}",
                    $name,
                    i + 1,
                    contour[i]
                );
            }
            // Verify 8-lane F64x8 SIMD COS matches generic COS to < 1e-13:
            let p_scalar =
                try_cos_tclp_price_strip(&$m, spot, &strikes, r, q, t, OptionType::Call, &cos_cfg)
                    .unwrap()
                    .prices;
            let ots = vec![OptionType::Call; strikes.len()];
            let (p_simd, _) =
                try_cos_tclp_price_strip_simd(&$m, spot, &strikes, &ots, r, q, t, &cos_cfg)
                    .unwrap();
            for j in 0..strikes.len() {
                assert!(
                    (p_scalar[j] - p_simd[j]).abs() < 1e-13,
                    "{} SIMD vs scalar COS mismatch at K={}: {} vs {}",
                    $name,
                    strikes[j],
                    p_scalar[j],
                    p_simd[j]
                );
            }
        }};
    }
    verify_tclp_family!("NIG-CIR", nig_cir);
    verify_tclp_family!("VG-CIR", vg_cir);
    verify_tclp_family!("CGMY-CIR", cgmy_cir);
    verify_tclp_family!("Kou-CIR", kou_cir);

    // 2. Exact Heston parity (standard regime + long-maturity Little Heston Trap kappa - rho*xi < 0):
    for (v0, kappa, theta, xi, rho, expiry) in [
        (0.04, 1.8, 0.05, 0.45, -0.72, 1.0),
        (0.05, 0.4, 0.05, 0.65, 0.85, 8.0), // kappa - rho*xi = -0.1525 < 0!
    ] {
        let heston = TimeChangedLevy::heston(v0, kappa, theta, xi, rho);
        // Verify martingale Phi_T(-i) == exp((r-q)*T) even when Re(kstar) = kappa - rho*xi < 0!
        let (lr_m1, li_m1) = heston
            .log_char_function_shifted(0.0, 1.0, r, q, expiry)
            .unwrap();
        let target_h = ((r - q) * expiry).exp();
        assert!(
            (lr_m1.exp() * li_m1.cos() - target_h).abs() < 1e-12 && li_m1.abs() < 1e-12,
            "Heston Little-Trap martingale failed (kappa-rho*xi={}): ({lr_m1}, {li_m1})",
            kappa - rho * xi
        );
        // Check Jet4 cumulants against ql-vol closed-form Heston cumulants:
        let (k1, k2, k3, k4) = heston.cumulants(r, q, expiry).unwrap();
        let ref_h = try_heston_log_return_cumulants(v0, kappa, theta, xi, rho, expiry).unwrap();
        assert!((k1 - ((r - q) * expiry + ref_h[0])).abs() < 1e-12);
        assert!((k2 - ref_h[1]).abs() < 1e-12);
        assert!((k3 - ref_h[2]).abs() < 1e-11);
        assert!((k4 - ref_h[3]).abs() < 1e-11);

        let p_cos = try_cos_tclp_price_strip(
            &heston,
            spot,
            &strikes,
            r,
            q,
            expiry,
            OptionType::Call,
            &cos_cfg,
        )
        .unwrap()
        .prices;
        for (j, &k) in strikes.iter().enumerate() {
            let bates_ref = try_evaluate_cont_tankov_bates_svj_characteristic_and_pide(
                &ContTankovBatesSvjPideSpec {
                    spot,
                    strike: k,
                    maturity: expiry,
                    risk_free_rate: r,
                    dividend_yield: q,
                    v0,
                    kappa,
                    theta,
                    sigma_v: xi,
                    rho,
                    jump_intensity_lambda: 0.0,
                    jump_mean_mu_j: 0.0,
                    jump_std_sigma_j: 0.0,
                },
            )
            .unwrap();
            assert!(
                (p_cos[j] - bates_ref.pure_heston_no_jump_call_price).abs() < 1e-9,
                "TCLP Heston COS vs Bates pure-Heston Lewis mismatch (T={expiry}, K={k}): {} vs {}",
                p_cos[j],
                bates_ref.pure_heston_no_jump_call_price
            );
        }
    }

    // 3. Exact static Levy degeneracy at xi -> 0+ (and exact xi = 0.0) with v0 = theta = 1:
    let base_nig = NormalInverseGaussian::pure_jump(15.0, -3.5, 0.45);
    let base_cos = cos_levy_price_strip(&base_nig, spot, &strikes, r, q, t, OptionType::Call, 512);
    for xi in [0.0, 1e-9, 1e-6] {
        let static_tclp =
            TimeChangedLevy::unleveraged(base_nig, CirClockParams::new(1.0, 2.0, 1.0, xi));
        let tclp_cos = try_cos_tclp_price_strip(
            &static_tclp,
            spot,
            &strikes,
            r,
            q,
            t,
            OptionType::Call,
            &cos_cfg,
        )
        .unwrap()
        .prices;
        for j in 0..strikes.len() {
            assert!(
                (tclp_cos[j] - base_cos[j]).abs() < 1e-9,
                "TCLP xi={xi} static limit failed at K={}: {} vs {}",
                strikes[j],
                tclp_cos[j],
                base_cos[j]
            );
        }
    }

    // Smooth AD (Dual, Dual2, TapeVar) AT xi = 0.0 (removable singularity series verification!):
    let price_at_xi = |xi_val: f64| -> f64 {
        let m = TimeChangedLevy::new(
            base_nig,
            CirClockParams::new(1.0, 2.0, 1.0, xi_val),
            0.15,
            -0.6,
        );
        try_cos_tclp_price_strip(&m, spot, &[95.0], r, q, t, OptionType::Put, &cos_cfg)
            .unwrap()
            .prices[0]
    };
    let m_d2 = TimeChangedLevy::new(
        NormalInverseGaussian::pure_jump(
            Dual2::<1>::from_value(15.0),
            Dual2::from_value(-3.5),
            Dual2::from_value(0.45),
        ),
        CirClockParams::new(
            Dual2::from_value(1.0),
            Dual2::from_value(2.0),
            Dual2::from_value(1.0),
            Dual2::variable(0.0, 0),
        ),
        Dual2::from_value(0.15),
        Dual2::from_value(-0.6),
    );
    let p_d2 = try_cos_tclp_price_strip(
        &m_d2,
        Dual2::from_value(spot),
        &[Dual2::from_value(95.0)],
        Dual2::from_value(r),
        Dual2::from_value(q),
        Dual2::from_value(t),
        OptionType::Put,
        &cos_cfg,
    )
    .unwrap()
    .prices[0];
    let h = 1e-3;
    let p0 = price_at_xi(0.0);
    let ph = price_at_xi(h);
    let p2h = price_at_xi(2.0 * h);
    let fd_d1 = (-3.0 * p0 + 4.0 * ph - p2h) / (2.0 * h);
    let fd_d2 = (p0 - 2.0 * ph + p2h) / (h * h);
    assert!(
        (p_d2.d1[0] - fd_d1).abs() < 1e-5 * (1.0 + fd_d1.abs()),
        "Dual2 dP/dxi at xi=0 mismatch: ad={}, fd={}",
        p_d2.d1[0],
        fd_d1
    );
    assert!(
        (p_d2.d2[0][0] - fd_d2).abs() < 1e-3 * (1.0 + fd_d2.abs()),
        "Dual2 d2P/dxi2 at xi=0 mismatch: ad={}, fd={}",
        p_d2.d2[0][0],
        fd_d2
    );
}

// ============================================================================
// TEST 4: Sato Exotics (BPROJ KI+KO == Eur, 1-Date APROJ/BPROJ == COS, Bermudan, Cliquet)
// ============================================================================

#[test]
fn sato_exotics_parity_bermudan_and_cliquet_identities() {
    let r = 0.04;
    let q = 0.01;
    let spot = 100.0;
    let strike = 100.0;
    let t = 1.0;
    let cos_cfg = MomentCertifiedCosConfig::default();

    let nig_sato = SatoProcess::new(NormalInverseGaussian::pure_jump(15.0, -3.5, 0.48), 0.68);
    let eur_call_cos = try_cos_sato_price_strip(
        &nig_sato,
        spot,
        &[strike],
        r,
        q,
        t,
        OptionType::Call,
        &cos_cfg,
    )
    .unwrap()
    .prices[0];
    let eur_put_cos = try_cos_sato_price_strip(
        &nig_sato,
        spot,
        &[strike],
        r,
        q,
        t,
        OptionType::Put,
        &cos_cfg,
    )
    .unwrap()
    .prices[0];

    // 1. 1-date Sato BPROJ (no barrier) == European COS (< 1e-8):
    let bproj_1 = price_sato_bproj_barrier_bermudan(
        &nig_sato,
        &BarrierBermudanSpec {
            spot,
            strike,
            rate: r,
            div_yield: q,
            expiry: t,
            option_type: OptionType::Call,
            barrier_kind: BarrierBermudanKind::None,
            exercise_style: ExerciseStyle::European,
            monitoring_dates: 1,
            grid_power: 10,
        },
    )
    .unwrap();
    assert!(
        (bproj_1.price - eur_call_cos).abs() < 1e-8,
        "1-date Sato BPROJ vs COS: {} vs {}",
        bproj_1.price,
        eur_call_cos
    );

    // 2. 1-date Sato APROJ == European COS (< 1e-8):
    let aproj_1 = price_sato_aproj_arithmetic_asian(
        &nig_sato,
        &ProjAsianSpec {
            spot,
            strike,
            rate: r,
            div_yield: q,
            expiry: t,
            option_type: OptionType::Call,
            monitoring_dates: 1,
            grid_power: 10,
            include_spot_in_average: false,
        },
    )
    .unwrap();
    assert!(
        (aproj_1.price - eur_call_cos).abs() < 1e-8,
        "1-date Sato APROJ vs COS: {} vs {}",
        aproj_1.price,
        eur_call_cos
    );

    // 3. Multi-date discrete barrier KI + KO == European COS (< 1e-8) for both Down and Up barriers:
    for (ko_kind, ki_kind, ot, eur_ref) in [
        (
            BarrierBermudanKind::DownAndOut { barrier: 88.0 },
            BarrierBermudanKind::DownAndIn { barrier: 88.0 },
            OptionType::Call,
            eur_call_cos,
        ),
        (
            BarrierBermudanKind::UpAndOut { barrier: 114.0 },
            BarrierBermudanKind::UpAndIn { barrier: 114.0 },
            OptionType::Put,
            eur_put_cos,
        ),
    ] {
        let ko = price_sato_bproj_barrier_bermudan(
            &nig_sato,
            &BarrierBermudanSpec {
                spot,
                strike,
                rate: r,
                div_yield: q,
                expiry: t,
                option_type: ot,
                barrier_kind: ko_kind,
                exercise_style: ExerciseStyle::European,
                monitoring_dates: 6,
                grid_power: 11,
            },
        )
        .unwrap();
        let ki = price_sato_bproj_barrier_bermudan(
            &nig_sato,
            &BarrierBermudanSpec {
                spot,
                strike,
                rate: r,
                div_yield: q,
                expiry: t,
                option_type: ot,
                barrier_kind: ki_kind,
                exercise_style: ExerciseStyle::European,
                monitoring_dates: 6,
                grid_power: 11,
            },
        )
        .unwrap();
        assert!(ko.price > 0.0 && ki.price > 0.0);
        assert!(
            (ko.price + ki.price - eur_ref).abs() < 1e-8,
            "Sato discrete barrier KI+KO != European COS: {} + {} vs {}",
            ki.price,
            ko.price,
            eur_ref
        );
    }

    // 4. Bermudan Put early-exercise premium under NigSato (r = 0.05 > 0):
    let berm_put = price_sato_bproj_barrier_bermudan(
        &nig_sato,
        &BarrierBermudanSpec {
            spot,
            strike: 105.0,
            rate: 0.05,
            div_yield: 0.0,
            expiry: 1.0,
            option_type: OptionType::Put,
            barrier_kind: BarrierBermudanKind::None,
            exercise_style: ExerciseStyle::Bermudan,
            monitoring_dates: 8,
            grid_power: 9,
        },
    )
    .unwrap();
    let eur_put_105 = try_cos_sato_price_strip(
        &nig_sato,
        spot,
        &[105.0],
        0.05,
        0.0,
        1.0,
        OptionType::Put,
        &cos_cfg,
    )
    .unwrap()
    .prices[0];
    assert!(
        berm_put.price > eur_put_105 + 0.05 && berm_put.price > 5.0,
        "Bermudan put must carry positive early-exercise premium: berm={}, eur={}",
        berm_put.price,
        eur_put_105
    );

    // 5. Sato Forward-Start & Cliquet verification against exact inhomogeneous Gaussian Sato MC!
    let bsm_sato_inhom = SatoProcess::new(BlackScholesLevy { sigma: 0.25 }, 0.72);
    let t1 = 0.4;
    let t2 = 1.4;
    let fwd_sato = price_sato_forward_start_cliquet(
        &bsm_sato_inhom,
        &ForwardStartCliquetSpec {
            spot,
            rate: r,
            div_yield: q,
            expiry: t2,
            kind: ForwardStartCliquetKind::ForwardStart {
                t_start: t1,
                relative_strike: 1.02,
                option_type: OptionType::Call,
                spot_proportional: true,
            },
            grid_power: 10,
        },
    )
    .unwrap();
    // Exact analytical Black-Scholes price for Gaussian Sato forward increment variance sigma^2*(t2^{2g} - t1^{2g}):
    let var_fwd = 0.25_f64.powi(2) * (t2.powf(2.0 * 0.72) - t1.powf(2.0 * 0.72));
    let vol_eff = (var_fwd / (t2 - t1)).sqrt();
    let exact_fwd =
        (-q * t1).exp() * black_scholes_price(spot, spot * 1.02, vol_eff, t2 - t1, r, q, true);
    assert!(
        (fwd_sato.price - exact_fwd).abs() < 1e-8,
        "Sato forward-start vs exact closed-form Gaussian Sato: {} vs {}",
        fwd_sato.price,
        exact_fwd
    );

    // Multi-period Sato Cliquet (M = 4) vs exact Gaussian Sato Monte Carlo:
    let clq_spec = ForwardStartCliquetSpec {
        spot,
        rate: r,
        div_yield: q,
        expiry: 1.0,
        kind: ForwardStartCliquetKind::Cliquet {
            reset_dates: 4,
            local_floor: -0.06,
            local_cap: 0.08,
            global_floor: 0.0,
            global_cap: Some(0.20),
            notional: 100.0,
        },
        grid_power: 9,
    };
    let clq_sato = price_sato_forward_start_cliquet(&bsm_sato_inhom, &clq_spec).unwrap();
    let mut rng = Rng::new(0x5a70_c11c);
    let n_mc = 120_000;
    let df_t = (-r).exp();
    let mut pays = Vec::with_capacity(n_mc);
    let step_vars: Vec<f64> = (1..=4)
        .map(|m| {
            let a = (m - 1) as f64 * 0.25;
            let b = m as f64 * 0.25;
            0.25_f64.powi(2) * (b.powf(2.0 * 0.72) - a.powf(2.0 * 0.72))
        })
        .collect();
    for _ in 0..n_mc {
        let mut s_acc = 0.0_f64;
        for &v_m in &step_vars {
            let ret = ((r - q) * 0.25 - 0.5 * v_m + v_m.sqrt() * rng.normal()).exp_m1();
            s_acc += ret.clamp(-0.06, 0.08);
        }
        pays.push(100.0 * df_t * s_acc.clamp(0.0, 0.20));
    }
    let (mc_m, mc_se) = mc_mean_se(&pays);
    assert!(
        (clq_sato.price - mc_m).abs() < 3.5 * mc_se + 5e-3,
        "Sato cliquet vs MC mismatch: proj={}, mc={} +/- {}",
        clq_sato.price,
        mc_m,
        mc_se
    );
}

// ============================================================================
// TEST 5: TCLP CTMC-BPROJ & Cliquet vs Analytical Oracle & CIR-Subordinated MC
// ============================================================================

#[test]
fn tclp_ctmc_bproj_and_cliquet_parity_with_mc_and_analytical() {
    let r = 0.035;
    let q = 0.01;
    let spot = 100.0;
    let expiry = 1.0;
    let cos_cfg = MomentCertifiedCosConfig::default();

    let model: NigCir<f64> = TimeChangedLevy::new(
        NormalInverseGaussian::pure_jump(16.0, -3.2, 0.42),
        CirClockParams::new(1.0, 1.8, 1.1, 0.65),
        0.12,
        -0.60,
    );

    // 1. CTMC-BPROJ KI + KO == CTMC European (< 1e-12) and closely matches analytical TCLP COS:
    let eur_cos = try_cos_tclp_price_strip(
        &model,
        spot,
        &[100.0],
        r,
        q,
        expiry,
        OptionType::Call,
        &cos_cfg,
    )
    .unwrap()
    .prices[0];
    let ctmc_eur = price_tclp_ctmc_bproj_barrier_bermudan(
        &model,
        &BarrierBermudanSpec {
            spot,
            strike: 100.0,
            rate: r,
            div_yield: q,
            expiry,
            option_type: OptionType::Call,
            barrier_kind: BarrierBermudanKind::None,
            exercise_style: ExerciseStyle::European,
            monitoring_dates: 4,
            grid_power: 10,
        },
        17,
    )
    .unwrap();
    assert!(
        (ctmc_eur.price - eur_cos).abs() < 2e-3,
        "CTMC-BPROJ European vs analytical TCLP COS: {} vs {}",
        ctmc_eur.price,
        eur_cos
    );

    let ctmc_do = price_tclp_ctmc_bproj_barrier_bermudan(
        &model,
        &BarrierBermudanSpec {
            spot,
            strike: 100.0,
            rate: r,
            div_yield: q,
            expiry,
            option_type: OptionType::Call,
            barrier_kind: BarrierBermudanKind::DownAndOut { barrier: 88.0 },
            exercise_style: ExerciseStyle::European,
            monitoring_dates: 4,
            grid_power: 10,
        },
        17,
    )
    .unwrap();
    let ctmc_di = price_tclp_ctmc_bproj_barrier_bermudan(
        &model,
        &BarrierBermudanSpec {
            spot,
            strike: 100.0,
            rate: r,
            div_yield: q,
            expiry,
            option_type: OptionType::Call,
            barrier_kind: BarrierBermudanKind::DownAndIn { barrier: 88.0 },
            exercise_style: ExerciseStyle::European,
            monitoring_dates: 4,
            grid_power: 10,
        },
        17,
    )
    .unwrap();
    assert!(
        (ctmc_do.price + ctmc_di.price - ctmc_eur.price).abs() < 1e-8,
        "CTMC-BPROJ KI + KO != CTMC European: {} + {} vs {}",
        ctmc_di.price,
        ctmc_do.price,
        ctmc_eur.price
    );

    // Static xi -> 0+, v0 = theta = 1 CTMC-BPROJ degeneracy vs stationary BPROJ (< 1e-8):
    let static_nig_cir = TimeChangedLevy::unleveraged(
        NormalInverseGaussian::pure_jump(16.0, -3.2, 0.42),
        CirClockParams::new(1.0, 2.0, 1.0, 0.0),
    );
    let ctmc_static_do = price_tclp_ctmc_bproj_barrier_bermudan(
        &static_nig_cir,
        &BarrierBermudanSpec {
            spot,
            strike: 100.0,
            rate: r,
            div_yield: q,
            expiry,
            option_type: OptionType::Call,
            barrier_kind: BarrierBermudanKind::DownAndOut { barrier: 88.0 },
            exercise_style: ExerciseStyle::European,
            monitoring_dates: 4,
            grid_power: 9,
        },
        9,
    )
    .unwrap();
    let stat_nig_do = price_proj_occupation(
        &NormalInverseGaussian::pure_jump(16.0, -3.2, 0.42),
        &ProjOccupationSpec {
            spot,
            strike: 100.0,
            barrier: 88.0,
            rate: r,
            div_yield: q,
            expiry,
            option_type: OptionType::Call,
            barrier_side: ProjBarrierSide::Down,
            contract_kind: OccupationContractKind::ResettingParisian {
                max_breach_steps: 1,
            },
            knock_in: false,
            monitoring_dates: 4,
            grid_power: 9,
            spline_order: ProjSplineOrder::Cubic,
        },
    )
    .unwrap();
    assert!(
        (ctmc_static_do.price - stat_nig_do.price).abs() < 1e-8,
        "CTMC-BPROJ static xi=0 limit vs stationary BPROJ: {} vs {}",
        ctmc_static_do.price,
        stat_nig_do.price
    );

    // Bermudan Put early-exercise premium under NigCir:
    let ctmc_berm = price_tclp_ctmc_bproj_barrier_bermudan(
        &model,
        &BarrierBermudanSpec {
            spot,
            strike: 105.0,
            rate: 0.05,
            div_yield: 0.0,
            expiry,
            option_type: OptionType::Put,
            barrier_kind: BarrierBermudanKind::None,
            exercise_style: ExerciseStyle::Bermudan,
            monitoring_dates: 6,
            grid_power: 8,
        },
        13,
    )
    .unwrap();
    let eur_put_105 = try_cos_tclp_price_strip(
        &model,
        spot,
        &[105.0],
        0.05,
        0.0,
        expiry,
        OptionType::Put,
        &cos_cfg,
    )
    .unwrap()
    .prices[0];
    assert!(
        ctmc_berm.price > eur_put_105 + 0.05 && ctmc_berm.price > 5.0,
        "TCLP CTMC-BPROJ Bermudan put must exceed European put: berm={}, eur={}",
        ctmc_berm.price,
        eur_put_105
    );

    // 2. Independent CIR-subordinated NIG Monte Carlo parity for Down-and-Out Call, Forward-Start, and Cliquet:
    let paths = simulate_nig_cir_paths(&model, spot, r, q, expiry, 4, 24, 60_000, 0x7c1b_9911);
    let df_t = (-r * expiry).exp();

    let do_pays: Vec<f64> = paths
        .iter()
        .map(|traj| {
            if traj.iter().any(|&s| s <= 88.0) {
                0.0
            } else {
                df_t * (traj[3] - 100.0).max(0.0)
            }
        })
        .collect();
    let (mc_do, se_do) = mc_mean_se(&do_pays);
    assert!(
        (ctmc_do.price - mc_do).abs() < 3.5 * se_do + 0.03,
        "CTMC-BPROJ Down-and-Out vs CIR-subordinated MC: ctmc={}, mc={} +/- {}",
        ctmc_do.price,
        mc_do,
        se_do
    );

    // Forward-Start (t_start = 0.25, T = 1.0, spot_proportional = true) vs MC & analytical forward_start_cf:
    let ctmc_fwd = price_tclp_forward_start_cliquet(
        &model,
        &ForwardStartCliquetSpec {
            spot,
            rate: r,
            div_yield: q,
            expiry,
            kind: ForwardStartCliquetKind::ForwardStart {
                t_start: 0.25,
                relative_strike: 1.0,
                option_type: OptionType::Call,
                spot_proportional: true,
            },
            grid_power: 8,
        },
        17,
    )
    .unwrap();
    let fwd_pays: Vec<f64> = paths
        .iter()
        .map(|traj| df_t * traj[0] * (traj[3] / traj[0] - 1.0).max(0.0))
        .collect();
    let (mc_fwd, se_fwd) = mc_mean_se(&fwd_pays);
    assert!(
        (ctmc_fwd.price - mc_fwd).abs() < 3.5 * se_fwd + 0.03,
        "TCLP CTMC Forward-Start vs MC: ctmc={}, mc={} +/- {}",
        ctmc_fwd.price,
        mc_fwd,
        se_fwd
    );

    // Analytical forward_start_cf martingale check:
    let (fs_re, fs_im) = model
        .forward_start_cf(0.0, r, q, 0.25, expiry, true)
        .unwrap();
    assert!(
        (fs_re - ((r - q) * 0.25).exp()).abs() < 1e-13 && fs_im.abs() < 1e-13,
        "forward_start_cf(0) under Q^S must equal exp((r-q)*t1)"
    );

    // Multi-period TCLP Cliquet (M = 4 resets) vs CIR-subordinated MC:
    let ctmc_clq = price_tclp_forward_start_cliquet(
        &model,
        &ForwardStartCliquetSpec {
            spot,
            rate: r,
            div_yield: q,
            expiry,
            kind: ForwardStartCliquetKind::Cliquet {
                reset_dates: 4,
                local_floor: -0.05,
                local_cap: 0.07,
                global_floor: 0.0,
                global_cap: Some(0.18),
                notional: 100.0,
            },
            grid_power: 8,
        },
        13,
    )
    .unwrap();
    let clq_pays: Vec<f64> = paths
        .iter()
        .map(|traj| {
            let mut prev = spot;
            let mut acc = 0.0;
            for &s_m in traj {
                acc += (s_m / prev - 1.0).clamp(-0.05, 0.07);
                prev = s_m;
            }
            100.0 * df_t * acc.clamp(0.0, 0.18)
        })
        .collect();
    let (mc_clq, se_clq) = mc_mean_se(&clq_pays);
    assert!(
        (ctmc_clq.price - mc_clq).abs() < 3.5 * se_clq + 0.04,
        "TCLP CTMC Cliquet vs CIR-subordinated MC: ctmc={}, mc={} +/- {}",
        ctmc_clq.price,
        mc_clq,
        se_clq
    );
}

// ============================================================================
// TEST 6: 2nd-Order Optimality IFT dtheta/dq & Exotic dV/dq (Exact & Noisy Surfaces)
// ============================================================================

#[test]
fn surface_ift_calibration_exact_and_overdetermined_noisy_vs_central_fd() {
    let spot = 100.0;
    let r = 0.03;
    let q = 0.01;
    let expiries = [0.30, 0.75, 1.50];
    let strikes_per_slice = vec![
        vec![88.0, 94.0, 100.0, 106.0, 112.0],
        vec![85.0, 92.0, 100.0, 108.0, 115.0],
        vec![82.0, 91.0, 100.0, 110.0, 120.0],
    ];
    let cal_cfg = SurfaceCalibrationConfig::default();

    // --- Part A: Sato (NigSato) on BOTH exact and overdetermined noisy multi-slice surface ---
    let true_sato = SatoProcess::new(NormalInverseGaussian::pure_jump(14.5, -3.4, 0.44), 0.62);
    let init_sato = SatoProcess::new(NormalInverseGaussian::pure_jump(12.0, -2.5, 0.36), 0.52);

    let exact_sato_slices = build_synthetic_surface_from_prices(
        spot,
        &expiries,
        &strikes_per_slice,
        r,
        q,
        |t, ks, ots| {
            try_cos_sato_price_strip_simd(&true_sato, spot, ks, ots, r, q, t, &cal_cfg.cos_config)
                .unwrap()
                .0
        },
        None,
    );
    let rep_exact = calibrate_sato_surface_ift(
        spot,
        &exact_sato_slices,
        &SatoCalibrationFamily::NigSato(init_sato),
        &cal_cfg,
    )
    .unwrap();
    assert!(
        rep_exact.converged && rep_exact.rmse_iv < 1e-8 && rep_exact.grad_norm_inf < 1e-10,
        "Exact NigSato calibration failed: rmse_iv={}, grad={}",
        rep_exact.rmse_iv,
        rep_exact.grad_norm_inf
    );
    let SatoCalibrationFamily::NigSato(cal_exact) = rep_exact.calibrated else {
        unreachable!();
    };
    assert!((cal_exact.base.alpha - true_sato.base.alpha).abs() < 1e-6);
    assert!((cal_exact.base.beta - true_sato.base.beta).abs() < 1e-6);
    assert!((cal_exact.base.delta - true_sato.base.delta).abs() < 1e-6);
    assert!((cal_exact.gamma - true_sato.gamma).abs() < 1e-6);

    // Overdetermined noisy Sato surface (15 quotes, 4 parameters, deterministic non-zero residuals!):
    let noise = vec![
        vec![0.0045, -0.0030, 0.0020, -0.0040, 0.0050],
        vec![-0.0035, 0.0040, -0.0025, 0.0030, -0.0045],
        vec![0.0050, -0.0020, 0.0035, -0.0035, 0.0040],
    ];
    let noisy_sato_slices = build_synthetic_surface_from_prices(
        spot,
        &expiries,
        &strikes_per_slice,
        r,
        q,
        |t, ks, ots| {
            try_cos_sato_price_strip_simd(&true_sato, spot, ks, ots, r, q, t, &cal_cfg.cos_config)
                .unwrap()
                .0
        },
        Some(&noise),
    );
    let rep_noisy = calibrate_sato_surface_ift(
        spot,
        &noisy_sato_slices,
        &SatoCalibrationFamily::NigSato(true_sato),
        &cal_cfg,
    )
    .unwrap();
    assert!(
        rep_noisy.converged && rep_noisy.grad_norm_inf < 1e-10 && rep_noisy.rmse_iv > 1e-3,
        "Noisy overdetermined NigSato should converge with non-zero residuals: rmse_iv={}, grad={}",
        rep_noisy.rmse_iv,
        rep_noisy.grad_norm_inf
    );

    // End-to-end Quote-to-Exotic VJP pullback for Sato Down-and-Out Call:
    let SatoCalibrationFamily::NigSato(sato_star) = rep_noisy.calibrated else {
        unreachable!();
    };
    let price_exotic_sato_d = |th: [Dual<4>; 4]| {
        let m = SatoProcess::new(NormalInverseGaussian::pure_jump(th[0], th[1], th[2]), th[3]);
        price_sato_bproj_barrier_bermudan(
            &m,
            &BarrierBermudanSpec {
                spot: Dual::from_value(spot),
                strike: Dual::from_value(100.0),
                rate: Dual::from_value(r),
                div_yield: Dual::from_value(q),
                expiry: Dual::from_value(1.0),
                option_type: OptionType::Call,
                barrier_kind: BarrierBermudanKind::DownAndOut {
                    barrier: Dual::from_value(88.0),
                },
                exercise_style: ExerciseStyle::European,
                monitoring_dates: 4,
                grid_power: 8,
            },
        )
        .unwrap()
        .price
    };
    let ex_d = price_exotic_sato_d([
        Dual::variable(sato_star.base.alpha, 0),
        Dual::variable(sato_star.base.beta, 1),
        Dual::variable(sato_star.base.delta, 2),
        Dual::variable(sato_star.gamma, 3),
    ]);
    let dv_dsigma_vjp = rep_noisy.ift.vjp(&ex_d.d).unwrap();

    // Verify both dtheta/dsigma AND exotic dV/dsigma against central-FD full re-calibration on 3 quotes:
    let m_total = 15usize;
    let h_sig = 2e-5;
    for &(slice_i, strike_j) in &[(0usize, 0usize), (1, 2), (2, 4)] {
        let q_idx = slice_i * 5 + strike_j;
        let mut s_plus = noisy_sato_slices.clone();
        let mut s_minus = noisy_sato_slices.clone();
        s_plus[slice_i].implied_vols[strike_j] += h_sig;
        s_minus[slice_i].implied_vols[strike_j] -= h_sig;

        let rp = calibrate_sato_surface_ift(
            spot,
            &s_plus,
            &SatoCalibrationFamily::NigSato(sato_star),
            &cal_cfg,
        )
        .unwrap();
        let rm = calibrate_sato_surface_ift(
            spot,
            &s_minus,
            &SatoCalibrationFamily::NigSato(sato_star),
            &cal_cfg,
        )
        .unwrap();
        for p_i in 0..4 {
            let fd_dth = (rp.ift.params[p_i] - rm.ift.params[p_i]) / (2.0 * h_sig);
            let ift_dth = rep_noisy.ift.dtheta_dsigma[p_i * m_total + q_idx];
            assert!(
                (ift_dth - fd_dth).abs() < 1e-4 * (1.0 + fd_dth.abs()),
                "Noisy NigSato 2nd-order IFT dtheta[{p_i}]/dsigma[{q_idx}] mismatch: ift={ift_dth}, fd={fd_dth}"
            );
        }
        let vp =
            price_exotic_sato_d(core::array::from_fn(|i| Dual::from_value(rp.ift.params[i]))).val;
        let vm =
            price_exotic_sato_d(core::array::from_fn(|i| Dual::from_value(rm.ift.params[i]))).val;
        let fd_dv = (vp - vm) / (2.0 * h_sig);
        assert!(
            (dv_dsigma_vjp[q_idx] - fd_dv).abs() < 1e-4 * (1.0 + fd_dv.abs()),
            "Noisy NigSato exotic VJP dV/dsigma[{q_idx}] mismatch: vjp={}, fd={}",
            dv_dsigma_vjp[q_idx],
            fd_dv
        );
    }

    // --- Part B: TCLP (Heston) on BOTH exact and overdetermined noisy multi-slice surface ---
    let true_heston = TimeChangedLevy::heston(0.045, 2.0, 0.055, 0.42, -0.68);
    let init_heston = TimeChangedLevy::heston(0.038, 1.5, 0.048, 0.35, -0.55);
    let noisy_heston_slices = build_synthetic_surface_from_prices(
        spot,
        &expiries,
        &strikes_per_slice,
        r,
        q,
        |t, ks, ots| {
            try_cos_tclp_price_strip_simd(&true_heston, spot, ks, ots, r, q, t, &cal_cfg.cos_config)
                .unwrap()
                .0
        },
        Some(&noise),
    );
    let rep_h = calibrate_tclp_surface_ift(
        spot,
        &noisy_heston_slices,
        &TclpCalibrationFamily::Heston(init_heston),
        &cal_cfg,
    )
    .unwrap();
    assert!(
        rep_h.converged && rep_h.grad_norm_inf < 1e-10,
        "Noisy Heston TCLP calibration failed: grad={}",
        rep_h.grad_norm_inf
    );
    let TclpCalibrationFamily::Heston(h_star) = rep_h.calibrated else {
        unreachable!();
    };
    let price_exotic_h_d = |th: [Dual<5>; 5]| {
        let m = TimeChangedLevy::heston(th[0], th[1], th[2], th[3], th[4]);
        price_tclp_ctmc_bproj_barrier_bermudan(
            &m,
            &BarrierBermudanSpec {
                spot: Dual::from_value(spot),
                strike: Dual::from_value(100.0),
                rate: Dual::from_value(r),
                div_yield: Dual::from_value(q),
                expiry: Dual::from_value(0.75),
                option_type: OptionType::Call,
                barrier_kind: BarrierBermudanKind::DownAndOut {
                    barrier: Dual::from_value(90.0),
                },
                exercise_style: ExerciseStyle::European,
                monitoring_dates: 3,
                grid_power: 7,
            },
            11,
        )
        .unwrap()
        .price
    };
    let ex_h = price_exotic_h_d([
        Dual::variable(h_star.clock.v0, 0),
        Dual::variable(h_star.clock.kappa, 1),
        Dual::variable(h_star.clock.theta, 2),
        Dual::variable(h_star.clock.xi, 3),
        Dual::variable(h_star.rho, 4),
    ]);
    let dv_h_vjp = rep_h.ift.vjp(&ex_h.d).unwrap();

    for &(slice_i, strike_j) in &[(0usize, 1usize), (2, 3)] {
        let q_idx = slice_i * 5 + strike_j;
        let mut s_plus = noisy_heston_slices.clone();
        let mut s_minus = noisy_heston_slices.clone();
        s_plus[slice_i].implied_vols[strike_j] += h_sig;
        s_minus[slice_i].implied_vols[strike_j] -= h_sig;

        let rp = calibrate_tclp_surface_ift(
            spot,
            &s_plus,
            &TclpCalibrationFamily::Heston(h_star),
            &cal_cfg,
        )
        .unwrap();
        let rm = calibrate_tclp_surface_ift(
            spot,
            &s_minus,
            &TclpCalibrationFamily::Heston(h_star),
            &cal_cfg,
        )
        .unwrap();
        for p_i in 0..5 {
            let fd_dth = (rp.ift.params[p_i] - rm.ift.params[p_i]) / (2.0 * h_sig);
            let ift_dth = rep_h.ift.dtheta_dsigma[p_i * m_total + q_idx];
            assert!(
                (ift_dth - fd_dth).abs() < 2e-4 * (1.0 + fd_dth.abs()),
                "Noisy Heston TCLP 2nd-order IFT dtheta[{p_i}]/dsigma[{q_idx}] mismatch: ift={ift_dth}, fd={fd_dth}"
            );
        }
        let vp = price_exotic_h_d(core::array::from_fn(|i| Dual::from_value(rp.ift.params[i]))).val;
        let vm = price_exotic_h_d(core::array::from_fn(|i| Dual::from_value(rm.ift.params[i]))).val;
        let fd_dv = (vp - vm) / (2.0 * h_sig);
        assert!(
            (dv_h_vjp[q_idx] - fd_dv).abs() < 2e-4 * (1.0 + fd_dv.abs()),
            "Noisy Heston CTMC-BPROJ exotic VJP dV/dsigma[{q_idx}] mismatch: vjp={}, fd={}",
            dv_h_vjp[q_idx],
            fd_dv
        );
    }

    // --- Part C: Exact NIG-CIR TCLP calibration recovery check ---
    let true_nig_cir = TimeChangedLevy::unleveraged(
        NormalInverseGaussian::pure_jump(15.0, -3.5, 0.45),
        CirClockParams::new(1.0, 2.0, 1.15, 0.70),
    );
    let init_nig_cir = TimeChangedLevy::unleveraged(
        NormalInverseGaussian::pure_jump(13.5, -3.0, 0.40),
        CirClockParams::new(1.0, 1.6, 1.0, 0.55),
    );
    let exact_nig_cir_slices = build_synthetic_surface_from_prices(
        spot,
        &expiries,
        &strikes_per_slice,
        r,
        q,
        |t, ks, ots| {
            try_cos_tclp_price_strip_simd(
                &true_nig_cir,
                spot,
                ks,
                ots,
                r,
                q,
                t,
                &cal_cfg.cos_config,
            )
            .unwrap()
            .0
        },
        None,
    );
    let rep_nc = calibrate_tclp_surface_ift(
        spot,
        &exact_nig_cir_slices,
        &TclpCalibrationFamily::NigCir(init_nig_cir),
        &cal_cfg,
    )
    .unwrap();
    assert!(
        rep_nc.rmse_iv < 1e-6 && rep_nc.grad_norm_inf < 1e-9,
        "Exact NigCir calibration failed: rmse_iv={}, grad={}",
        rep_nc.rmse_iv,
        rep_nc.grad_norm_inf
    );

    // Verify exact JVP / VJP adjoint duality <vjp(g), d_sigma> == <g, jvp(d_sigma)> (< 1e-13):
    let g_probe = [0.7, -1.2, 0.5, 1.8];
    let d_sig_probe: Vec<f64> = (0..15)
        .map(|i| ((i as f64 + 1.0) * 0.37).sin() * 1e-3)
        .collect();
    let vjp_vec = rep_noisy.ift.vjp(&g_probe).unwrap();
    let jvp_vec = rep_noisy.ift.jvp(&d_sig_probe).unwrap();
    let lhs: f64 = vjp_vec
        .iter()
        .zip(d_sig_probe.iter())
        .map(|(a, b)| a * b)
        .sum();
    let rhs: f64 = g_probe.iter().zip(jvp_vec.iter()).map(|(a, b)| a * b).sum();
    assert!(
        (lhs - rhs).abs() < 1e-13 * (1.0 + lhs.abs()),
        "IFT JVP/VJP adjoint duality failed: lhs={lhs}, rhs={rhs}"
    );

    // Verify additional Sato (VgSato, CgmySato) and TCLP (VgCir, CgmyCir, KouCir) families calibrate cleanly:
    let vg_sato_true = SatoProcess::new(
        VarianceGamma {
            sigma: 0.18,
            nu: 0.25,
            theta: -0.10,
        },
        0.58,
    );
    let vg_sato_slices = build_synthetic_surface_from_prices(
        spot,
        &expiries,
        &strikes_per_slice,
        r,
        q,
        |t, ks, ots| {
            try_cos_sato_price_strip_simd(
                &vg_sato_true,
                spot,
                ks,
                ots,
                r,
                q,
                t,
                &cal_cfg.cos_config,
            )
            .unwrap()
            .0
        },
        None,
    );
    let rep_vg_sato = calibrate_sato_surface_ift(
        spot,
        &vg_sato_slices,
        &SatoCalibrationFamily::VgSato(SatoProcess::new(
            VarianceGamma {
                sigma: 0.16,
                nu: 0.20,
                theta: -0.07,
            },
            0.52,
        )),
        &cal_cfg,
    )
    .unwrap();
    assert!(rep_vg_sato.rmse_iv < 1e-7 && rep_vg_sato.grad_norm_inf < 1e-9);

    let cgmy_sato_true = SatoProcess::new(
        CgmyProcess {
            sigma: 0.0,
            c: 0.35,
            g: 7.5,
            m: 11.5,
            y: 0.72,
        },
        0.60,
    );
    let cgmy_sato_slices = build_synthetic_surface_from_prices(
        spot,
        &expiries,
        &strikes_per_slice,
        r,
        q,
        |t, ks, ots| {
            try_cos_sato_price_strip_simd(
                &cgmy_sato_true,
                spot,
                ks,
                ots,
                r,
                q,
                t,
                &cal_cfg.cos_config,
            )
            .unwrap()
            .0
        },
        None,
    );
    let rep_cgmy_sato = calibrate_sato_surface_ift(
        spot,
        &cgmy_sato_slices,
        &SatoCalibrationFamily::CgmySato(SatoProcess::new(
            CgmyProcess {
                sigma: 0.0,
                c: 0.30,
                g: 6.5,
                m: 10.0,
                y: 0.65,
            },
            0.55,
        )),
        &cal_cfg,
    )
    .unwrap();
    assert!(rep_cgmy_sato.rmse_iv < 1e-6 && rep_cgmy_sato.grad_norm_inf < 1e-9);

    let vg_cir_true = TimeChangedLevy::unleveraged(
        VarianceGamma {
            sigma: 0.18,
            nu: 0.25,
            theta: -0.10,
        },
        CirClockParams::new(1.0, 2.0, 1.1, 0.70),
    );
    let vg_cir_slices = build_synthetic_surface_from_prices(
        spot,
        &expiries,
        &strikes_per_slice,
        r,
        q,
        |t, ks, ots| {
            try_cos_tclp_price_strip_simd(&vg_cir_true, spot, ks, ots, r, q, t, &cal_cfg.cos_config)
                .unwrap()
                .0
        },
        None,
    );
    let rep_vg_cir = calibrate_tclp_surface_ift(
        spot,
        &vg_cir_slices,
        &TclpCalibrationFamily::VgCir(TimeChangedLevy::unleveraged(
            VarianceGamma {
                sigma: 0.16,
                nu: 0.20,
                theta: -0.07,
            },
            CirClockParams::new(1.0, 1.7, 1.0, 0.55),
        )),
        &cal_cfg,
    )
    .unwrap();
    assert!(rep_vg_cir.rmse_iv < 1e-6 && rep_vg_cir.grad_norm_inf < 1e-9);

    let cgmy_cir_true = TimeChangedLevy::unleveraged(
        CgmyProcess {
            sigma: 0.0,
            c: 0.30,
            g: 7.5,
            m: 12.0,
            y: 0.70,
        },
        CirClockParams::new(1.0, 1.8, 1.1, 0.65),
    );
    let cgmy_cir_slices = build_synthetic_surface_from_prices(
        spot,
        &expiries,
        &strikes_per_slice,
        r,
        q,
        |t, ks, ots| {
            try_cos_tclp_price_strip_simd(
                &cgmy_cir_true,
                spot,
                ks,
                ots,
                r,
                q,
                t,
                &cal_cfg.cos_config,
            )
            .unwrap()
            .0
        },
        None,
    );
    let rep_cgmy_cir = calibrate_tclp_surface_ift(
        spot,
        &cgmy_cir_slices,
        &TclpCalibrationFamily::CgmyCir(TimeChangedLevy::unleveraged(
            CgmyProcess {
                sigma: 0.0,
                c: 0.26,
                g: 6.8,
                m: 10.8,
                y: 0.64,
            },
            CirClockParams::new(1.0, 1.5, 1.0, 0.55),
        )),
        &cal_cfg,
    )
    .unwrap();
    assert!(rep_cgmy_cir.rmse_iv < 1e-5 && rep_cgmy_cir.grad_norm_inf < 1e-8);

    let kou_cir_true = TimeChangedLevy::unleveraged(
        KouJumpDiffusion {
            sigma: 0.14,
            lambda_j: 0.6,
            p_up: 0.35,
            eta1: 9.0,
            eta2: 6.0,
        },
        CirClockParams::new(1.0, 2.0, 1.1, 0.65),
    );
    let kou_cir_slices = build_synthetic_surface_from_prices(
        spot,
        &expiries,
        &strikes_per_slice,
        r,
        q,
        |t, ks, ots| {
            try_cos_tclp_price_strip_simd(
                &kou_cir_true,
                spot,
                ks,
                ots,
                r,
                q,
                t,
                &cal_cfg.cos_config,
            )
            .unwrap()
            .0
        },
        None,
    );
    let rep_kou_cir = calibrate_tclp_surface_ift(
        spot,
        &kou_cir_slices,
        &TclpCalibrationFamily::KouCir(TimeChangedLevy::unleveraged(
            KouJumpDiffusion {
                sigma: 0.13,
                lambda_j: 0.52,
                p_up: 0.38,
                eta1: 8.5,
                eta2: 5.5,
            },
            CirClockParams::new(1.0, 1.7, 1.0, 0.55),
        )),
        &cal_cfg,
    )
    .unwrap();
    assert!(rep_kou_cir.rmse_iv < 1e-5 && rep_kou_cir.grad_norm_inf < 1e-8);
}

// ============================================================================
// TEST 7: AD (f64 / Dual / Dual2 / TapeVar), Error Contracts & Zero Tape Leaks
// ============================================================================

#[test]
fn ad_four_modes_error_contracts_and_zero_tape_leaks() {
    let cos_cfg = MomentCertifiedCosConfig {
        fixed_terms: Some(192),
        ..MomentCertifiedCosConfig::default()
    };

    // 1. Reverse-mode TapeVar vs Forward-mode Dual2 vs Central FD for TCLP COS & Sato APROJ:
    let eval_tclp_f64 = |spot: f64, alpha: f64, xi: f64| -> f64 {
        let m = TimeChangedLevy::new(
            NormalInverseGaussian::pure_jump(alpha, -3.2, 0.45),
            CirClockParams::new(1.0, 1.8, 1.1, xi),
            0.12,
            -0.60,
        );
        try_cos_tclp_price_strip(
            &m,
            spot,
            &[95.0],
            0.03,
            0.01,
            1.0,
            OptionType::Put,
            &cos_cfg,
        )
        .unwrap()
        .prices[0]
    };

    let d2_out = {
        let m = TimeChangedLevy::new(
            NormalInverseGaussian::pure_jump(
                Dual2::<3>::variable(15.0, 1),
                Dual2::from_value(-3.2),
                Dual2::from_value(0.45),
            ),
            CirClockParams::new(
                Dual2::from_value(1.0),
                Dual2::from_value(1.8),
                Dual2::from_value(1.1),
                Dual2::variable(0.65, 2),
            ),
            Dual2::from_value(0.12),
            Dual2::from_value(-0.60),
        );
        try_cos_tclp_price_strip(
            &m,
            Dual2::variable(100.0, 0),
            &[Dual2::from_value(95.0)],
            Dual2::from_value(0.03),
            Dual2::from_value(0.01),
            Dual2::from_value(1.0),
            OptionType::Put,
            &cos_cfg,
        )
        .unwrap()
        .prices[0]
    };

    let (tape_val, tape_grad) = {
        let _guard = TapeScope::guard();
        let s_v = TapeScope::with_active(|t| t.input(100.0));
        let a_v = TapeScope::with_active(|t| t.input(15.0));
        let xi_v = TapeScope::with_active(|t| t.input(0.65));
        let m = TimeChangedLevy::new(
            NormalInverseGaussian::pure_jump(a_v, TapeVar::from_f64(-3.2), TapeVar::from_f64(0.45)),
            CirClockParams::new(
                TapeVar::from_f64(1.0),
                TapeVar::from_f64(1.8),
                TapeVar::from_f64(1.1),
                xi_v,
            ),
            TapeVar::from_f64(0.12),
            TapeVar::from_f64(-0.60),
        );
        let p = try_cos_tclp_price_strip(
            &m,
            s_v,
            &[TapeVar::from_f64(95.0)],
            TapeVar::from_f64(0.03),
            TapeVar::from_f64(0.01),
            TapeVar::from_f64(1.0),
            OptionType::Put,
            &cos_cfg,
        )
        .unwrap()
        .prices[0];
        let adj = TapeScope::gradient_from(p);
        (
            p.val(),
            [adj.gradient(s_v), adj.gradient(a_v), adj.gradient(xi_v)],
        )
    };

    let h = 1e-5;
    let fd = [
        (eval_tclp_f64(100.0 + h, 15.0, 0.65) - eval_tclp_f64(100.0 - h, 15.0, 0.65)) / (2.0 * h),
        (eval_tclp_f64(100.0, 15.0 + h, 0.65) - eval_tclp_f64(100.0, 15.0 - h, 0.65)) / (2.0 * h),
        (eval_tclp_f64(100.0, 15.0, 0.65 + h) - eval_tclp_f64(100.0, 15.0, 0.65 - h)) / (2.0 * h),
    ];
    assert!(
        (tape_val - d2_out.val).abs() < 1e-13 * (1.0 + d2_out.val.abs()),
        "tape_val={} vs d2_out.val={} (diff={:.3e})",
        tape_val,
        d2_out.val,
        (tape_val - d2_out.val).abs()
    );
    for i in 0..3 {
        assert!(
            (d2_out.d1[i] - tape_grad[i]).abs() < 1e-12,
            "Dual2 vs TapeVar gradient[{i}] mismatch: {} vs {}",
            d2_out.d1[i],
            tape_grad[i]
        );
        assert!(
            (d2_out.d1[i] - fd[i]).abs() < 1e-7 * (1.0 + fd[i].abs()),
            "Dual2 vs FD gradient[{i}] mismatch: {} vs {}",
            d2_out.d1[i],
            fd[i]
        );
    }

    // Reverse-mode TapeVar on Sato APROJ + Sato Cliquet + TCLP CTMC-BPROJ:
    {
        let _guard = TapeScope::guard();
        let s_v = TapeScope::with_active(|t| t.input(100.0));
        let g_v = TapeScope::with_active(|t| t.input(0.65));
        let sato = SatoProcess::new(
            NormalInverseGaussian::pure_jump(
                TapeVar::from_f64(15.0),
                TapeVar::from_f64(-3.0),
                TapeVar::from_f64(0.45),
            ),
            g_v,
        );
        let asian = price_sato_aproj_arithmetic_asian(
            &sato,
            &ProjAsianSpec {
                spot: s_v,
                strike: TapeVar::from_f64(100.0),
                rate: TapeVar::from_f64(0.03),
                div_yield: TapeVar::from_f64(0.01),
                expiry: TapeVar::from_f64(1.0),
                option_type: OptionType::Call,
                monitoring_dates: 3,
                grid_power: 7,
                include_spot_in_average: false,
            },
        )
        .unwrap();
        let adj = TapeScope::gradient_from(asian.price);
        let ds_fd = (price_sato_aproj_arithmetic_asian(
            &SatoProcess::new(NormalInverseGaussian::pure_jump(15.0, -3.0, 0.45), 0.65),
            &ProjAsianSpec {
                spot: 100.0 + h,
                strike: 100.0,
                rate: 0.03,
                div_yield: 0.01,
                expiry: 1.0,
                option_type: OptionType::Call,
                monitoring_dates: 3,
                grid_power: 7,
                include_spot_in_average: false,
            },
        )
        .unwrap()
        .price
            - price_sato_aproj_arithmetic_asian(
                &SatoProcess::new(NormalInverseGaussian::pure_jump(15.0, -3.0, 0.45), 0.65),
                &ProjAsianSpec {
                    spot: 100.0 - h,
                    strike: 100.0,
                    rate: 0.03,
                    div_yield: 0.01,
                    expiry: 1.0,
                    option_type: OptionType::Call,
                    monitoring_dates: 3,
                    grid_power: 7,
                    include_spot_in_average: false,
                },
            )
            .unwrap()
            .price)
            / (2.0 * h);
        assert!(
            (adj.gradient(s_v) - ds_fd).abs() < 1e-6,
            "Sato APROJ TapeVar delta mismatch: {} vs {ds_fd}",
            adj.gradient(s_v)
        );
    }

    // 2. Error Contracts & Zero Tape Leaks (TapeScope::rollback_on_err):
    let _guard = TapeScope::guard();
    let x = TapeScope::with_active(|t| t.input(100.0));
    let _seed = x * TapeVar::from_f64(2.0);
    let mark_before = TapeScope::with_active(|t| t.len());

    // Invalid NIG martingale domain (alpha <= |beta + 1|):
    let bad_nig = NormalInverseGaussian::pure_jump(
        TapeVar::from_f64(3.0),
        TapeVar::from_f64(2.5),
        TapeVar::from_f64(0.4),
    );
    assert!(bad_nig.validate_martingale_domain().is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), mark_before);

    // Sato moment-strip violation (T^gamma pushes beta + T^gamma >= alpha):
    let sato_strip = SatoProcess::new(
        NormalInverseGaussian::pure_jump(
            TapeVar::from_f64(3.0),
            TapeVar::from_f64(1.0),
            TapeVar::from_f64(0.4),
        ),
        TapeVar::from_f64(1.0),
    );
    assert!(matches!(
        sato_strip.martingale_drift_omega(TapeVar::from_f64(2.5)),
        Err(TimeChangedSatoError::MomentStripViolated(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), mark_before);

    // Invalid TCLP (|rho| >= 1, negative xi, invalid variance_states):
    let bad_tclp = TimeChangedLevy::new(
        NormalInverseGaussian::pure_jump(
            TapeVar::from_f64(15.0),
            TapeVar::from_f64(-3.0),
            TapeVar::from_f64(0.4),
        ),
        CirClockParams::new(
            TapeVar::from_f64(1.0),
            TapeVar::from_f64(2.0),
            TapeVar::from_f64(1.0),
            TapeVar::from_f64(0.5),
        ),
        TapeVar::from_f64(0.1),
        TapeVar::from_f64(1.0),
    );
    assert!(matches!(
        bad_tclp.cumulants(
            TapeVar::from_f64(0.03),
            TapeVar::from_f64(0.01),
            TapeVar::from_f64(1.0)
        ),
        Err(TimeChangedSatoError::InvalidModel(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), mark_before);

    let good_tclp = TimeChangedLevy::unleveraged(
        NormalInverseGaussian::pure_jump(
            TapeVar::from_f64(15.0),
            TapeVar::from_f64(-3.0),
            TapeVar::from_f64(0.4),
        ),
        CirClockParams::new(
            TapeVar::from_f64(1.0),
            TapeVar::from_f64(2.0),
            TapeVar::from_f64(1.0),
            TapeVar::from_f64(0.5),
        ),
    );
    assert!(matches!(
        price_tclp_ctmc_bproj_barrier_bermudan(
            &good_tclp,
            &BarrierBermudanSpec {
                spot: x,
                strike: TapeVar::from_f64(100.0),
                rate: TapeVar::from_f64(0.03),
                div_yield: TapeVar::from_f64(0.01),
                expiry: TapeVar::from_f64(1.0),
                option_type: OptionType::Call,
                barrier_kind: BarrierBermudanKind::DownAndOut {
                    barrier: TapeVar::from_f64(90.0),
                },
                exercise_style: ExerciseStyle::European,
                monitoring_dates: 4,
                grid_power: 7,
            },
            3, // invalid variance_states < 5
        ),
        Err(TimeChangedSatoError::InvalidInput(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), mark_before);

    // Invalid cliquet bounds (local_floor <= -1 or local_cap <= local_floor):
    assert!(matches!(
        price_sato_forward_start_cliquet(
            &SatoProcess::new(
                NormalInverseGaussian::pure_jump(
                    TapeVar::from_f64(15.0),
                    TapeVar::from_f64(-3.0),
                    TapeVar::from_f64(0.4),
                ),
                TapeVar::from_f64(0.7),
            ),
            &ForwardStartCliquetSpec {
                spot: x,
                rate: TapeVar::from_f64(0.03),
                div_yield: TapeVar::from_f64(0.01),
                expiry: TapeVar::from_f64(1.0),
                kind: ForwardStartCliquetKind::Cliquet {
                    reset_dates: 4,
                    local_floor: TapeVar::from_f64(-1.0),
                    local_cap: TapeVar::from_f64(0.05),
                    global_floor: TapeVar::from_f64(0.0),
                    global_cap: None,
                    notional: TapeVar::from_f64(100.0),
                },
                grid_power: 8,
            },
        ),
        Err(TimeChangedSatoError::InvalidInput(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), mark_before);

    // Invalid empty calibration slices:
    assert!(matches!(
        calibrate_sato_surface_ift(
            100.0,
            &[],
            &SatoCalibrationFamily::NigSato(SatoProcess::new(
                NormalInverseGaussian::pure_jump(15.0, -3.0, 0.4),
                0.7,
            )),
            &SurfaceCalibrationConfig::default(),
        ),
        Err(TimeChangedSatoError::InvalidInput(_))
    ));

    // Drifted degenerate VG (nu == 0, theta != 0) inside TimeChangedLevy preserves exact k1:
    let vg_deg = VarianceGamma {
        sigma: 0.22,
        nu: 0.0,
        theta: -0.15,
    };
    let tclp_vg_deg = TimeChangedLevy::unleveraged(vg_deg, CirClockParams::new(1.0, 1.5, 1.2, 0.5));
    let tclp_bsm_eq = TimeChangedLevy::unleveraged(
        BlackScholesLevy { sigma: 0.22 },
        CirClockParams::new(1.0, 1.5, 1.2, 0.5),
    );
    let c_vg = tclp_vg_deg.cumulants(0.03, 0.01, 1.25).unwrap();
    let c_bsm = tclp_bsm_eq.cumulants(0.03, 0.01, 1.25).unwrap();
    assert!((c_vg.0 - c_bsm.0).abs() < 1e-13);
    assert!((c_vg.1 - c_bsm.1).abs() < 1e-13);
    assert!((c_vg.2 - c_bsm.2).abs() < 1e-13);
    assert!((c_vg.3 - c_bsm.3).abs() < 1e-13);
}

// ============================================================================
// TEST 8: TCLP Shifted Riccati Continuous Phase Winding & CIR Moment Explosion
// ============================================================================

/// Independent branch-cut-free RK4 ODE oracle integrating the exact complex CIR Riccati system
/// $B'(t) = -\Lambda - \kappa^* B + \frac{1}{2}\xi^2 B^2$, $A'(t) = \kappa\theta B$ from $t = 0$ to $T$.
fn rk4_tclp_log_cf_oracle<L: LevyModel<f64>>(
    model: &TimeChangedLevy<f64, L>,
    u: f64,
    eta: f64,
    rate: f64,
    div_yield: f64,
    expiry: f64,
    steps: usize,
) -> (f64, f64) {
    let omega_base = model.base.martingale_compensator();
    let (psi_re, psi_im) = model.base.char_exponent_shifted(u, eta);
    let psi_tilde = (psi_re + eta * omega_base, psi_im + u * omega_base);
    let half_sig2 = 0.5 * model.sigma_diff * model.sigma_diff;
    let lam = (
        half_sig2 * (u * u - eta * eta + eta) - psi_tilde.0,
        half_sig2 * (u * (1.0 - 2.0 * eta)) - psi_tilde.1,
    );
    let c_lev = model.rho * model.sigma_diff * model.clock.xi;
    let kstar = (model.clock.kappa - eta * c_lev, -u * c_lev);
    let half_xi2 = 0.5 * model.clock.xi * model.clock.xi;
    let kt = model.clock.kappa * model.clock.theta;

    let c_mul = |a: (f64, f64), b: (f64, f64)| (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0);
    let rhs = |b: (f64, f64)| -> ((f64, f64), (f64, f64)) {
        let kb = c_mul(kstar, b);
        let b2 = c_mul(b, b);
        let db = (
            -lam.0 - kb.0 + half_xi2 * b2.0,
            -lam.1 - kb.1 + half_xi2 * b2.1,
        );
        let da = (kt * b.0, kt * b.1);
        (da, db)
    };

    let h = expiry / steps as f64;
    let (mut a, mut b) = ((0.0, 0.0), (0.0, 0.0));
    for _ in 0..steps {
        let (da1, db1) = rhs(b);
        let (da2, db2) = rhs((b.0 + 0.5 * h * db1.0, b.1 + 0.5 * h * db1.1));
        let (da3, db3) = rhs((b.0 + 0.5 * h * db2.0, b.1 + 0.5 * h * db2.1));
        let (da4, db4) = rhs((b.0 + h * db3.0, b.1 + h * db3.1));
        a.0 += (h / 6.0) * (da1.0 + 2.0 * da2.0 + 2.0 * da3.0 + da4.0);
        a.1 += (h / 6.0) * (da1.1 + 2.0 * da2.1 + 2.0 * da3.1 + da4.1);
        b.0 += (h / 6.0) * (db1.0 + 2.0 * db2.0 + 2.0 * db3.0 + db4.0);
        b.1 += (h / 6.0) * (db1.1 + 2.0 * db2.1 + 2.0 * db3.1 + db4.1);
    }
    let carry_t = (rate - div_yield) * expiry;
    (
        eta * carry_t + a.0 + b.0 * model.clock.v0,
        u * carry_t + a.1 + b.1 * model.clock.v0,
    )
}

#[test]
fn tclp_shifted_riccati_continuous_phase_and_cir_moment_explosion() {
    let (r, q) = (0.04, 0.015);

    // 1. Long-maturity Re(kstar) < 0 continuous phase:
    //    - Branch 1 (|g| = 0.7743 < 1) at T = 8.0, eta = 1.0, u = 2.0 (true phase < -pi)
    //    - Branch 2 (|g_+| = 0.665 < 1) with |g_+ e^{dT}| > 1 across tau_* ~ 1.968 and |Im| > pi at T = 30.0
    let heston_neg_kstar = TimeChangedLevy::heston(0.05, 0.4, 0.05, 0.65, 0.85);
    for (u, eta, expiry) in [
        (2.0, 1.0, 8.0),
        (2.0, 1.0, 16.0),
        (5.0, 1.0, 8.0),
        (0.2, 1.0, 0.5),
        (0.2, 1.0, 1.97),
        (0.2, 1.0, 10.0),
        (0.2, 1.0, 30.0),
    ] {
        let (re, im) = heston_neg_kstar
            .log_char_function_shifted(u, eta, r, q, expiry)
            .unwrap();
        let (ref_re, ref_im) =
            rk4_tclp_log_cf_oracle(&heston_neg_kstar, u, eta, r, q, expiry, 4000);
        assert!(
            (re - ref_re).abs() < 1e-10 && (im - ref_im).abs() < 1e-10,
            "Continuous Riccati log-CF mismatch at (u={u}, eta={eta}, T={expiry}): got=({re}, {im}), rk4=({ref_re}, {ref_im})"
        );
    }

    // Verify smooth Dual derivative in Branch 2 with |g_+ e^{dT}| > 1 (T = 30.0, u = 0.2, eta = 1.0):
    let h_fd = 1e-6;
    let heston_d = TimeChangedLevy::heston(
        Dual::<2>::from_value(0.05),
        Dual::variable(0.4, 0),
        Dual::from_value(0.05),
        Dual::from_value(0.65),
        Dual::from_value(0.85),
    );
    let (re_d, im_d) = heston_d
        .log_char_function_shifted(
            Dual::from_value(0.2),
            Dual::from_value(1.0),
            Dual::from_value(r),
            Dual::from_value(q),
            Dual::variable(30.0, 1),
        )
        .unwrap();
    let (re_kp, im_kp) = TimeChangedLevy::heston(0.05, 0.4 + h_fd, 0.05, 0.65, 0.85)
        .log_char_function_shifted(0.2, 1.0, r, q, 30.0)
        .unwrap();
    let (re_km, im_km) = TimeChangedLevy::heston(0.05, 0.4 - h_fd, 0.05, 0.65, 0.85)
        .log_char_function_shifted(0.2, 1.0, r, q, 30.0)
        .unwrap();
    let (re_tp, im_tp) = heston_neg_kstar
        .log_char_function_shifted(0.2, 1.0, r, q, 30.0 + h_fd)
        .unwrap();
    let (re_tm, im_tm) = heston_neg_kstar
        .log_char_function_shifted(0.2, 1.0, r, q, 30.0 - h_fd)
        .unwrap();
    assert!((re_d.d[0] - (re_kp - re_km) / (2.0 * h_fd)).abs() < 1e-7);
    assert!((im_d.d[0] - (im_kp - im_km) / (2.0 * h_fd)).abs() < 1e-7);
    assert!((re_d.d[1] - (re_tp - re_tm) / (2.0 * h_fd)).abs() < 1e-7);
    assert!((im_d.d[1] - (im_tp - im_tm) / (2.0 * h_fd)).abs() < 1e-7);

    // 2. CIR moment-explosion horizon T*(eta) rejection (Delta_0 < 0 and Delta_0 > 0, k0* < 0):
    // Standard Heston: eta = -5.0 => T*(-5) = 1.33749...
    let heston_std = TimeChangedLevy::heston(0.04, 1.8, 0.05, 0.45, -0.72);
    assert!(matches!(
        heston_std.log_char_function_shifted(0.0, -5.0, r, q, 2.0),
        Err(TimeChangedSatoError::MomentStripViolated(_))
    ));
    assert!(matches!(
        heston_std.log_char_function_shifted(1.5, -5.0, r, q, 2.0),
        Err(TimeChangedSatoError::MomentStripViolated(_))
    ));
    assert!(matches!(
        heston_std.log_char_function_shifted(0.0, -5.0, r, q, 1.3375),
        Err(TimeChangedSatoError::MomentStripViolated(_))
    ));
    // Strictly below T*(-5): finite purely real log-MGF matching RK4 oracle!
    let (re_ok, im_ok) = heston_std
        .log_char_function_shifted(0.0, -5.0, r, q, 1.20)
        .unwrap();
    let (rk_re, rk_im) = rk4_tclp_log_cf_oracle(&heston_std, 0.0, -5.0, r, q, 1.20, 4000);
    assert!(
        im_ok.abs() < 1e-13 && (re_ok - rk_re).abs() < 1e-9 && rk_im.abs() < 1e-13,
        "Sub-explosion MGF mismatch: got=({re_ok}, {im_ok}), rk4=({rk_re}, {rk_im})"
    );

    // Delta_0 > 0 with k0* < 0 explosion regime (T*(1.1) ~ 7.674):
    let heston_pos_delta = TimeChangedLevy::heston(0.04, 0.2, 0.05, 0.60, 0.90);
    assert!(matches!(
        heston_pos_delta.log_char_function_shifted(0.0, 1.1, r, q, 8.0),
        Err(TimeChangedSatoError::MomentStripViolated(_))
    ));
    let (re_dpos, im_dpos) = heston_pos_delta
        .log_char_function_shifted(0.0, 1.1, r, q, 5.0)
        .unwrap();
    let (rk_dpos_re, _) = rk4_tclp_log_cf_oracle(&heston_pos_delta, 0.0, 1.1, r, q, 5.0, 4000);
    assert!(im_dpos.abs() < 1e-13 && (re_dpos - rk_dpos_re).abs() < 1e-9);

    // Zero tape leak on TapeVar moment-explosion rejection:
    {
        let _guard = TapeScope::guard();
        let t_var = TapeScope::with_active(|t| t.input(2.0));
        let mark = TapeScope::with_active(|t| t.len());
        let h_tape = TimeChangedLevy::heston(
            TapeVar::from_f64(0.04),
            TapeVar::from_f64(1.8),
            TapeVar::from_f64(0.05),
            TapeVar::from_f64(0.45),
            TapeVar::from_f64(-0.72),
        );
        assert!(matches!(
            h_tape.log_char_function_shifted(
                TapeVar::from_f64(0.0),
                TapeVar::from_f64(-5.0),
                TapeVar::from_f64(r),
                TapeVar::from_f64(q),
                t_var,
            ),
            Err(TimeChangedSatoError::MomentStripViolated(_))
        ));
        assert_eq!(TapeScope::with_active(|t| t.len()), mark);
    }

    // Custom LevyModel returning Ok(None) for exponential_moment_is_finite must be rejected at eta != 0:
    #[derive(Clone, Copy)]
    struct UnknownStripLevy;
    impl LevyModel<f64> for UnknownStripLevy {
        fn martingale_compensator(&self) -> f64 {
            -0.02
        }
        fn char_exponent(&self, u: f64) -> (f64, f64) {
            (-0.02 * u * u, 0.0)
        }
        fn char_exponent_shifted(&self, u: f64, eta: f64) -> (f64, f64) {
            (0.02 * (eta * eta - u * u), 0.04 * u * eta)
        }
        fn cumulants(&self, rate: f64, div_yield: f64, expiry: f64) -> (f64, f64, f64) {
            ((rate - div_yield - 0.02) * expiry, 0.04 * expiry, 0.0)
        }
    }
    let tclp_unknown =
        TimeChangedLevy::unleveraged(UnknownStripLevy, CirClockParams::new(1.0, 1.5, 1.0, 0.4));
    assert!(matches!(
        tclp_unknown.log_char_function_shifted(0.5, 1.0, r, q, 1.0),
        Err(TimeChangedSatoError::MomentStripViolated(_))
    ));
}

// ============================================================================
// TEST 9: Small-v0 (v0 = 1e-4, theta = 0.20) CTMC Monotonicity & Parity
// ============================================================================

#[test]
fn tclp_ctmc_harmonic_floor_small_v0_monotonicity_and_accuracy() {
    let (spot, strike, r, q, expiry) = (100.0, 100.0, 0.03, 0.01, 1.0);
    // Extreme v0 << 0.01 * theta regime where arithmetic floor v_mid * 0.02 folded the sinh mesh!
    let heston_small_v0 = TimeChangedLevy::heston(1.0e-4, 1.8, 0.20, 0.50, -0.65);

    let cos_ref = try_cos_tclp_price_strip(
        &heston_small_v0,
        spot,
        &[strike],
        r,
        q,
        expiry,
        OptionType::Call,
        &MomentCertifiedCosConfig::default(),
    )
    .unwrap()
    .prices[0];

    let eur = price_tclp_ctmc_bproj_barrier_bermudan(
        &heston_small_v0,
        &BarrierBermudanSpec {
            spot,
            strike,
            rate: r,
            div_yield: q,
            expiry,
            option_type: OptionType::Call,
            barrier_kind: BarrierBermudanKind::None,
            exercise_style: ExerciseStyle::European,
            monitoring_dates: 4,
            grid_power: 10,
        },
        21,
    )
    .unwrap();
    let ko = price_tclp_ctmc_bproj_barrier_bermudan(
        &heston_small_v0,
        &BarrierBermudanSpec {
            spot,
            strike,
            rate: r,
            div_yield: q,
            expiry,
            option_type: OptionType::Call,
            barrier_kind: BarrierBermudanKind::DownAndOut { barrier: 85.0 },
            exercise_style: ExerciseStyle::European,
            monitoring_dates: 4,
            grid_power: 10,
        },
        21,
    )
    .unwrap();
    let ki = price_tclp_ctmc_bproj_barrier_bermudan(
        &heston_small_v0,
        &BarrierBermudanSpec {
            spot,
            strike,
            rate: r,
            div_yield: q,
            expiry,
            option_type: OptionType::Call,
            barrier_kind: BarrierBermudanKind::DownAndIn { barrier: 85.0 },
            exercise_style: ExerciseStyle::European,
            monitoring_dates: 4,
            grid_power: 10,
        },
        21,
    )
    .unwrap();

    let eur_fine = price_tclp_ctmc_bproj_barrier_bermudan(
        &heston_small_v0,
        &BarrierBermudanSpec {
            spot,
            strike,
            rate: r,
            div_yield: q,
            expiry,
            option_type: OptionType::Call,
            barrier_kind: BarrierBermudanKind::None,
            exercise_style: ExerciseStyle::European,
            monitoring_dates: 4,
            grid_power: 10,
        },
        45,
    )
    .unwrap();
    let err_coarse = (eur.price - cos_ref).abs();
    let err_fine = (eur_fine.price - cos_ref).abs();

    assert!(eur.price.is_finite() && eur.price > 0.0);
    assert!(eur.max_step_mass_error < 1e-8);
    assert!(eur.max_step_martingale_error < 1e-4);
    assert!(
        err_fine < err_coarse && err_fine < 0.08,
        "Small-v0 CTMC-BPROJ must converge monotonically toward COS: coarse={} (err={err_coarse}), fine={} (err={err_fine}), cos={cos_ref}",
        eur.price,
        eur_fine.price
    );
    assert!(
        (ko.price + ki.price - eur.price).abs() < 5e-5,
        "Small-v0 KI + KO != European: {} + {} vs {}",
        ko.price,
        ki.price,
        eur.price
    );
    assert!(ko.price > 0.0 && ki.price > 0.0 && ko.price < eur.price);

    // Smooth Dual derivative w.r.t. v0 at v0 = 1e-4 matches central FD (Put has bounded payoff <= K,
    // avoiding exp(x_max) amplification of 18-squaring Padé rounding in finite differences):
    let h_v0 = 1e-6;
    let heston_d = TimeChangedLevy::heston(
        Dual::<1>::variable(1.0e-4, 0),
        Dual::from_value(1.8),
        Dual::from_value(0.20),
        Dual::from_value(0.50),
        Dual::from_value(-0.65),
    );
    let put_d = price_tclp_ctmc_bproj_barrier_bermudan(
        &heston_d,
        &BarrierBermudanSpec {
            spot: Dual::from_value(spot),
            strike: Dual::from_value(strike),
            rate: Dual::from_value(r),
            div_yield: Dual::from_value(q),
            expiry: Dual::from_value(expiry),
            option_type: OptionType::Put,
            barrier_kind: BarrierBermudanKind::None,
            exercise_style: ExerciseStyle::European,
            monitoring_dates: 2,
            grid_power: 7,
        },
        13,
    )
    .unwrap()
    .price;
    let eval_put_v0 = |v0: f64| {
        price_tclp_ctmc_bproj_barrier_bermudan(
            &TimeChangedLevy::heston(v0, 1.8, 0.20, 0.50, -0.65),
            &BarrierBermudanSpec {
                spot,
                strike,
                rate: r,
                div_yield: q,
                expiry,
                option_type: OptionType::Put,
                barrier_kind: BarrierBermudanKind::None,
                exercise_style: ExerciseStyle::European,
                monitoring_dates: 2,
                grid_power: 7,
            },
            13,
        )
        .unwrap()
        .price
    };
    let fd_v0 = (eval_put_v0(1.0e-4 + h_v0) - eval_put_v0(1.0e-4 - h_v0)) / (2.0 * h_v0);
    assert!(
        (put_d.d[0] - fd_v0).abs() < 1e-3 * (1.0 + fd_v0.abs()),
        "Small-v0 CTMC Dual derivative mismatch: dual={}, fd={fd_v0}",
        put_d.d[0]
    );
}

// ============================================================================
// TEST 10: SIMD vs Scalar COS Parity (expiry = 0, c2 = 0) & Zero-Vol Right-Vega
// ============================================================================

#[test]
fn narrow_gaussian_cos_preserves_atm_time_value_in_simd() {
    let cfg = MomentCertifiedCosConfig::default();
    let sigma = 5e-10;
    let base = BlackScholesLevy { sigma };
    let sato = SatoProcess::new(base, 0.5);
    let tclp = TimeChangedLevy::unleveraged(base, CirClockParams::new(1., 1., 1., 0.));
    let k = [100., 100.];
    let kinds = [OptionType::Call, OptionType::Put];
    let expected = 100. * sigma / std::f64::consts::TAU.sqrt();
    for (prices, _) in [
        try_cos_sato_price_strip_simd(&sato, 100., &k, &kinds, 0., 0., 1., &cfg).unwrap(),
        try_cos_tclp_price_strip_simd(&tclp, 100., &k, &kinds, 0., 0., 1., &cfg).unwrap(),
    ] {
        for price in prices {
            assert!((price - expected).abs() < 1e-16, "{price} vs {expected}");
        }
    }
}

#[test]
fn kou_centering_does_not_change_the_other_jump_leg() {
    let clk = CirClockParams::new(1., 1., 1., 0.);
    for p_up in [0., 0.25] {
        let k = KouJumpDiffusion {
            sigma: 0.1,
            p_up,
            eta1: 1e8,
            eta2: 1e-18,
            lambda_j: 0.1,
        };
        let tclp = TimeChangedLevy::unleveraged(k, clk);
        let (re, im) = tclp.log_char_function_shifted(1., 0.5, 0., 0., 1.).unwrap();
        // At z = 1/2 + i the negative jump's compensated transform tends to z - 1.
        assert!((re + 0.00625 + 0.05 * (1. - p_up)).abs() < 1e-14, "{re}");
        assert!((im - 0.1 * (1. - p_up)).abs() < 1e-14, "{im}");
        if p_up == 0. {
            let price = |eta1| {
                lewis_levy_price_strip(
                    &KouJumpDiffusion { eta1, ..k },
                    100.,
                    &[100.],
                    0.,
                    0.,
                    1.,
                    OptionType::Call,
                    512,
                )[0]
            };
            assert!((price(2.) - price(1e8)).abs() < 1e-11);
        }
    }
}

#[test]
fn tiny_cir_clock_speed_preserves_integrated_time_cumulants_and_cos_prices() {
    let c = Dual2::<1>::from_value;
    let clock = CirClockParams::new(c(1e-20), Dual2::variable(1e-16, 0), c(1.), c(0.));
    let mean = clock.expected_integrated_clock(c(1.));
    assert!((mean.val / 5.001e-17 - 1.).abs() < 1e-14);
    assert!((mean.d1[0] - 0.5).abs() < 1e-14);
    assert!((mean.d2[0][0] + 1. / 3.).abs() < 1e-14);
    let cfg = MomentCertifiedCosConfig::default();
    let expected = black_scholes_price(100., 100., 0.5001_f64.sqrt(), 1., 0., 0., true);
    for xi in [0., 1e-24, 1e-14] {
        let base = BlackScholesLevy { sigma: 1e8 };
        let model = TimeChangedLevy::unleveraged(base, CirClockParams::new(1e-20, 1e-16, 1., xi));
        let (m, var, skew, kurt) = model.cumulants(0., 0., 1.).unwrap();
        assert!(
            (m + 0.25005).abs() < 1e-12 && (var - 0.5001).abs() < 1e-12,
            "{var}"
        );
        assert!(skew.abs() < 1e-10 && kurt.abs() < 1e-10, "{skew} {kurt}");
        let scalar =
            try_cos_tclp_price_strip(&model, 100., &[100.], 0., 0., 1., OptionType::Call, &cfg)
                .unwrap();
        let (simd, _) = try_cos_tclp_price_strip_simd(
            &model,
            100.,
            &[100.],
            &[OptionType::Call],
            0.,
            0.,
            1.,
            &cfg,
        )
        .unwrap();
        for price in [scalar.prices[0], simd[0]] {
            assert!(
                (price - expected).abs() < 1e-9,
                "{xi} {price} vs {expected}"
            );
        }
    }
}

#[test]
fn compensated_jets_retain_first_and_second_jump_risk() {
    type D = Dual2<1>;
    // The total variance tends to 0.01 * (1 + x²) in all three families.
    fn check(base: impl LevyModel<D> + Copy) {
        let c = D::from_value;
        let sato = SatoProcess::new(base, c(0.5));
        let tclp =
            TimeChangedLevy::unleveraged(base, CirClockParams::new(c(1.), c(1.), c(1.), c(0.)));
        let sato_cf = sato
            .marginal_log_cf_shifted(c(1.), c(0.), c(0.), c(0.), c(1.))
            .unwrap();
        for jet in [
            base.cumulants(c(0.), c(0.), c(1.)).0,
            sato.cumulants(c(0.), c(0.), c(1.)).unwrap().0,
            tclp.cumulants(c(0.), c(0.), c(1.)).unwrap().0,
            sato_cf.0,
            sato_cf.1,
        ] {
            for value in [jet.val, jet.d1[0], jet.d2[0][0]] {
                assert!((value + 0.01).abs() < 1e-14, "{jet:?}");
            }
        }
    }
    let c = D::from_value;
    let x = D::variable(1., 0);
    check(VarianceGamma {
        sigma: c(0.1),
        theta: x * 1e15,
        nu: c(1e-32),
    });
    check(CgmyProcess {
        sigma: c(0.1),
        c: x * x * 5e5,
        g: c(1e8),
        m: c(1e8),
        y: c(1.),
    });
    check(ql_levy::MertonJumpDiffusion {
        sigma: c(0.1),
        lambda_j: c(1e28),
        mu_j: x * 1e-15,
        delta_j: c(0.),
    });
}

#[test]
fn small_jump_cos_matches_the_diffusion_limit_in_simd() {
    fn check(base: impl LevyModel<f64> + Copy) {
        let cfg = MomentCertifiedCosConfig::default();
        let sato = SatoProcess::new(base, 0.5);
        let tclp = TimeChangedLevy::unleveraged(base, CirClockParams::new(1., 1., 1., 0.));
        let (prices, _) = try_cos_tclp_price_strip_simd(
            &tclp,
            100.,
            &[100.],
            &[OptionType::Call],
            0.,
            0.,
            1.,
            &cfg,
        )
        .unwrap();
        let expected = black_scholes_price(100., 100., 0.02_f64.sqrt(), 1., 0., 0., true);
        let (sato_prices, _) = try_cos_sato_price_strip_simd(
            &sato,
            100.,
            &[100.],
            &[OptionType::Call],
            0.,
            0.,
            1.,
            &cfg,
        )
        .unwrap();
        for price in [prices[0], sato_prices[0]] {
            assert!((price - expected).abs() < 1e-9, "{price} vs {expected}");
        }
        let cf = sato.marginal_log_cf_shifted(1., 0., 0., 0., 1.).unwrap();
        assert!((cf.0 + 0.01).abs() < 1e-13 && (cf.1 + 0.01).abs() < 1e-13);
    }
    check(VarianceGamma {
        sigma: 0.1,
        theta: 1e15,
        nu: 1e-32,
    });
    check(CgmyProcess {
        sigma: 0.1,
        c: 50. / std::f64::consts::PI.sqrt(),
        g: 1e8,
        m: 1e8,
        y: 1.5,
    });
    check(ql_levy::MertonJumpDiffusion {
        sigma: 0.1,
        lambda_j: 1e14,
        mu_j: 0.,
        delta_j: 1e-8,
    });
    check(KouJumpDiffusion {
        sigma: 0.1,
        lambda_j: 5e13,
        p_up: 0.5,
        eta1: 1e8,
        eta2: 1e8,
    });
    check(ql_levy::MertonJumpDiffusion {
        sigma: 0.1,
        lambda_j: 1e28,
        mu_j: 1e-15,
        delta_j: 0.,
    });
    check(KouJumpDiffusion {
        sigma: 0.1,
        lambda_j: 5e27,
        p_up: 1.,
        eta1: 1e15,
        eta2: 1e15,
    });
}

#[test]
fn cos_simd_scalar_parity_edge_cases_and_zero_vol_right_vega() {
    let (spot, r, q) = (100.0, 0.04, 0.01);
    let cfg = MomentCertifiedCosConfig::default();
    let nig_sato = SatoProcess::new(NormalInverseGaussian::pure_jump(15.0, -3.0, 0.45), 0.65);
    let nig_cir = TimeChangedLevy::unleveraged(
        NormalInverseGaussian::pure_jump(15.0, -3.0, 0.45),
        CirClockParams::new(1.0, 1.8, 1.0, 0.5),
    );

    // 1. Invalid strikes (negative, zero, NaN) at expiry = 0.0 must be rejected identically by SIMD & scalar:
    for bad_k in [-10.0, 0.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            try_cos_sato_price_strip_simd(
                &nig_sato,
                spot,
                &[bad_k],
                &[OptionType::Call],
                r,
                q,
                0.0,
                &cfg
            ),
            Err(TimeChangedSatoError::InvalidInput(_))
        ));
        assert!(matches!(
            try_cos_tclp_price_strip_simd(
                &nig_cir,
                spot,
                &[bad_k],
                &[OptionType::Put],
                r,
                q,
                0.0,
                &cfg
            ),
            Err(TimeChangedSatoError::InvalidInput(_))
        ));
        assert!(matches!(
            try_cos_sato_price_strip(&nig_sato, spot, &[bad_k], r, q, 0.0, OptionType::Call, &cfg),
            Err(TimeChangedSatoError::InvalidInput(_))
        ));
        assert!(matches!(
            try_cos_tclp_price_strip(&nig_cir, spot, &[bad_k], r, q, 0.0, OptionType::Put, &cfg),
            Err(TimeChangedSatoError::InvalidInput(_))
        ));
    }

    // Valid strikes at expiry = 0.0 match exact intrinsic in SIMD and scalar:
    let strikes = [85.0, 100.0, 115.0];
    let ots = [OptionType::Call, OptionType::Call, OptionType::Call];
    let (sato_t0_simd, _) =
        try_cos_sato_price_strip_simd(&nig_sato, spot, &strikes, &ots, r, q, 0.0, &cfg).unwrap();
    let sato_t0_scalar =
        try_cos_sato_price_strip(&nig_sato, spot, &strikes, r, q, 0.0, OptionType::Call, &cfg)
            .unwrap()
            .prices;
    assert_eq!(sato_t0_simd, vec![15.0, 0.0, 0.0]);
    assert_eq!(sato_t0_scalar, sato_t0_simd);

    // 2. Zero-variance (c2 == 0.0) models succeed with exact discounted forward intrinsic in BOTH SIMD & scalar:
    let zero_nig = NormalInverseGaussian::pure_jump(15.0, -3.0, 0.0);
    let zero_sato = SatoProcess::new(zero_nig, 0.65);
    let zero_tclp = TimeChangedLevy::unleveraged(zero_nig, CirClockParams::new(1.0, 1.8, 1.0, 0.5));
    let expiry = 1.25;
    let fwd = spot * ((r - q) * expiry).exp();
    let df_r = (-r * expiry).exp();

    for opt_type in [OptionType::Call, OptionType::Put] {
        let ot_slice = vec![opt_type; strikes.len()];
        let (sato_simd, _) = try_cos_sato_price_strip_simd(
            &zero_sato, spot, &strikes, &ot_slice, r, q, expiry, &cfg,
        )
        .unwrap();
        let sato_scalar =
            try_cos_sato_price_strip(&zero_sato, spot, &strikes, r, q, expiry, opt_type, &cfg)
                .unwrap()
                .prices;
        let (tclp_simd, _) = try_cos_tclp_price_strip_simd(
            &zero_tclp, spot, &strikes, &ot_slice, r, q, expiry, &cfg,
        )
        .unwrap();
        let tclp_scalar =
            try_cos_tclp_price_strip(&zero_tclp, spot, &strikes, r, q, expiry, opt_type, &cfg)
                .unwrap()
                .prices;
        for (j, &k) in strikes.iter().enumerate() {
            let expected = df_r
                * if opt_type.is_call() {
                    (fwd - k).max(0.0)
                } else {
                    (k - fwd).max(0.0)
                };
            assert!((sato_simd[j] - expected).abs() < 1e-13);
            assert!((sato_scalar[j] - expected).abs() < 1e-13);
            assert!((tclp_simd[j] - expected).abs() < 1e-13);
            assert!((tclp_scalar[j] - expected).abs() < 1e-13);
        }
    }

    // 3. Zero-vol ATM right-vega AD lane preserved through try_cos_levy_certified_price_strip:
    let k_atm = spot * ((r - q) * expiry).exp();
    let bsm_zero = BlackScholesLevy {
        sigma: Dual::<1>::variable(0.0, 0),
    };
    let cert_zero = try_cos_levy_certified_price_strip(
        &bsm_zero,
        Dual::from_value(spot),
        &[Dual::from_value(k_atm)],
        Dual::from_value(r),
        Dual::from_value(q),
        Dual::from_value(expiry),
        OptionType::Call,
        &cfg,
    )
    .unwrap()
    .prices[0];
    let exact_right_vega = df_r * fwd * (expiry / std::f64::consts::TAU).sqrt();
    assert!(
        cert_zero.val.abs() < 1e-14 && (cert_zero.d[0] - exact_right_vega).abs() < 1e-12,
        "Zero-vol ATM right-vega dropped: got={}, expected={exact_right_vega}",
        cert_zero.d[0]
    );

    // Also verify zero-vol right-vega in Sato(BS, gamma=0.5) & TCLP(BS, v0=theta=1):
    let sato_bs_zero = SatoProcess::new(bsm_zero, Dual::from_value(0.5));
    let sato_zero_p = try_cos_sato_price_strip(
        &sato_bs_zero,
        Dual::from_value(spot),
        &[Dual::from_value(k_atm)],
        Dual::from_value(r),
        Dual::from_value(q),
        Dual::from_value(expiry),
        OptionType::Call,
        &cfg,
    )
    .unwrap()
    .prices[0];
    assert!(
        (sato_zero_p.d[0] - exact_right_vega).abs() < 1e-12,
        "Sato zero-vol ATM right-vega mismatch: got={}, expected={exact_right_vega}",
        sato_zero_p.d[0]
    );
}

// ============================================================================
// TEST 11: Active AD Time-Derivative Lanes at T = 0 / t_start = 0 & Cal Guards
// ============================================================================

#[test]
fn active_ad_time_derivative_lanes_at_zero_and_calibration_guards() {
    let (r, q) = (0.04, 0.015);
    let h = 1e-6;

    // 1. TimeChangedLevy at expiry = Dual::variable(0.0, 0) and Dual2::variable(0.0, 0):
    let nig_cir_d = TimeChangedLevy::new(
        NormalInverseGaussian::pure_jump(
            Dual::<1>::from_value(16.0),
            Dual::from_value(-3.5),
            Dual::from_value(0.45),
        ),
        CirClockParams::new(
            Dual::from_value(1.2),
            Dual::from_value(1.8),
            Dual::from_value(0.9),
            Dual::from_value(0.75),
        ),
        Dual::from_value(0.12),
        Dual::from_value(-0.65),
    );
    let nig_cir_f = TimeChangedLevy::new(
        NormalInverseGaussian::pure_jump(16.0, -3.5, 0.45),
        CirClockParams::new(1.2, 1.8, 0.9, 0.75),
        0.12,
        -0.65,
    );

    // Check log_char_function_shifted at T = 0 in BOTH Branch 1 (standard) and Branch 2 (Re(kstar) < 0):
    let (lre_0, lim_0) = nig_cir_d
        .log_char_function_shifted(
            Dual::from_value(1.7),
            Dual::from_value(0.4),
            Dual::from_value(r),
            Dual::from_value(q),
            Dual::variable(0.0, 0),
        )
        .unwrap();
    let (lre_h, lim_h) = nig_cir_f
        .log_char_function_shifted(1.7, 0.4, r, q, h)
        .unwrap();
    let (lre_2h, lim_2h) = nig_cir_f
        .log_char_function_shifted(1.7, 0.4, r, q, 2.0 * h)
        .unwrap();
    // 2nd-order one-sided FD (-3 f(0) + 4 f(h) - f(2h)) / (2h):
    let fd_re = (4.0 * lre_h - lre_2h) / (2.0 * h);
    let fd_im = (4.0 * lim_h - lim_2h) / (2.0 * h);
    assert!(lre_0.val == 0.0 && lim_0.val == 0.0);
    assert!(
        (lre_0.d[0] - fd_re).abs() < 1e-8 && (lim_0.d[0] - fd_im).abs() < 1e-8,
        "TCLP log_cf d/dT at T=0 mismatch: got=({}, {}), fd=({fd_re}, {fd_im})",
        lre_0.d[0],
        lim_0.d[0]
    );
    assert!(lre_0.d[0].abs() > 1e-3 && lim_0.d[0].abs() > 1e-3);

    // Branch 2 (Re(kstar) < 0, |g_+| < 1) at expiry = Dual2::variable(0.0, 0):
    let heston_b2_d2 = TimeChangedLevy::heston(
        Dual2::<1>::from_value(0.05),
        Dual2::from_value(0.4),
        Dual2::from_value(0.08),
        Dual2::from_value(0.65),
        Dual2::from_value(0.85),
    );
    let heston_b2_f = TimeChangedLevy::heston(0.05, 0.4, 0.08, 0.65, 0.85);
    let (b2_re, b2_im) = heston_b2_d2
        .log_char_function_shifted(
            Dual2::from_value(0.2),
            Dual2::from_value(1.0),
            Dual2::from_value(r),
            Dual2::from_value(q),
            Dual2::variable(0.0, 0),
        )
        .unwrap();
    let (b2_re_h, b2_im_h) = heston_b2_f
        .log_char_function_shifted(0.2, 1.0, r, q, h)
        .unwrap();
    let (b2_re_2h, b2_im_2h) = heston_b2_f
        .log_char_function_shifted(0.2, 1.0, r, q, 2.0 * h)
        .unwrap();
    assert!((b2_re.d1[0] - (4.0 * b2_re_h - b2_re_2h) / (2.0 * h)).abs() < 1e-8);
    assert!((b2_im.d1[0] - (4.0 * b2_im_h - b2_im_2h) / (2.0 * h)).abs() < 1e-8);
    // 2nd time derivative d^2/dT^2 at T = 0:
    let h2 = 1e-4;
    let (b2_re_h2, b2_im_h2) = heston_b2_f
        .log_char_function_shifted(0.2, 1.0, r, q, h2)
        .unwrap();
    let (b2_re_2h2, b2_im_2h2) = heston_b2_f
        .log_char_function_shifted(0.2, 1.0, r, q, 2.0 * h2)
        .unwrap();
    let fd2_re = (b2_re_2h2 - 2.0 * b2_re_h2) / (h2 * h2);
    let fd2_im = (b2_im_2h2 - 2.0 * b2_im_h2) / (h2 * h2);
    assert!((b2_re.d2[0][0] - fd2_re).abs() < 1e-5);
    assert!((b2_im.d2[0][0] - fd2_im).abs() < 1e-5);

    // TCLP cumulants at expiry = Dual::variable(0.0, 0):
    let (c1_0, c2_0, c3_0, c4_0) = nig_cir_d
        .cumulants(
            Dual::from_value(r),
            Dual::from_value(q),
            Dual::variable(0.0, 0),
        )
        .unwrap();
    let (c1_h, c2_h, c3_h, c4_h) = nig_cir_f.cumulants(r, q, h).unwrap();
    let (c1_2h, c2_2h, c3_2h, c4_2h) = nig_cir_f.cumulants(r, q, 2.0 * h).unwrap();
    for (got, f1, f2) in [
        (c1_0, c1_h, c1_2h),
        (c2_0, c2_h, c2_2h),
        (c3_0, c3_h, c3_2h),
        (c4_0, c4_h, c4_2h),
    ] {
        let fd = (4.0 * f1 - f2) / (2.0 * h);
        assert!(got.val == 0.0 && (got.d[0] - fd).abs() < 1e-7 * (1.0 + fd.abs()));
        assert!(got.d[0].abs() > 1e-4);
    }

    // TCLP forward_start_cf at t_start = Dual::variable(0.0, 0):
    for spot_prop in [false, true] {
        let (fs_re, fs_im) = nig_cir_d
            .forward_start_cf(
                Dual::from_value(1.5),
                Dual::from_value(r),
                Dual::from_value(q),
                Dual::variable(0.0, 0),
                Dual::from_value(1.0),
                spot_prop,
            )
            .unwrap();
        let (f0_r, f0_i) = nig_cir_f
            .forward_start_cf(1.5, r, q, 0.0, 1.0, spot_prop)
            .unwrap();
        let (f1_r, f1_i) = nig_cir_f
            .forward_start_cf(1.5, r, q, h, 1.0, spot_prop)
            .unwrap();
        let (f2_r, f2_i) = nig_cir_f
            .forward_start_cf(1.5, r, q, 2.0 * h, 1.0, spot_prop)
            .unwrap();
        let fd_r = (-3.0 * f0_r + 4.0 * f1_r - f2_r) / (2.0 * h);
        let fd_i = (-3.0 * f0_i + 4.0 * f1_i - f2_i) / (2.0 * h);
        assert!((fs_re.d[0] - fd_r).abs() < 1e-7 && (fs_im.d[0] - fd_i).abs() < 1e-7);
    }

    // 2. SatoProcess active time-derivative lanes at t_end == t_start > 0 and t_start == 0 (gamma = 1):
    let sato_d = SatoProcess::new(
        NormalInverseGaussian::pure_jump(
            Dual::<1>::from_value(15.0),
            Dual::from_value(-3.2),
            Dual::from_value(0.45),
        ),
        Dual::from_value(0.65),
    );
    let sato_f = SatoProcess::new(NormalInverseGaussian::pure_jump(15.0, -3.2, 0.45), 0.65);
    let (inc_re, inc_im) = sato_d
        .increment_log_cf(
            Dual::from_value(2.0),
            Dual::from_value(r),
            Dual::from_value(q),
            Dual::from_value(0.5),
            Dual::variable(0.5, 0),
        )
        .unwrap();
    let (m_p_r, m_p_i) = sato_f
        .marginal_log_cf_shifted(2.0, 0.0, r, q, 0.5 + h)
        .unwrap();
    let (m_m_r, m_m_i) = sato_f
        .marginal_log_cf_shifted(2.0, 0.0, r, q, 0.5 - h)
        .unwrap();
    assert!(inc_re.val == 0.0 && inc_im.val == 0.0);
    assert!((inc_re.d[0] - (m_p_r - m_m_r) / (2.0 * h)).abs() < 1e-8);
    assert!((inc_im.d[0] - (m_p_i - m_m_i) / (2.0 * h)).abs() < 1e-8);
    assert!(inc_re.d[0].abs() > 1e-3);

    // Sato increment_cumulants at t_start = Dual::variable(0.0, 0) with gamma = 1.0:
    let sato_g1_d = SatoProcess::new(
        NormalInverseGaussian::pure_jump(
            Dual::<1>::from_value(15.0),
            Dual::from_value(-3.2),
            Dual::from_value(0.45),
        ),
        Dual::from_value(1.0),
    );
    let (ic1, _, _, _) = sato_g1_d
        .increment_cumulants(
            Dual::from_value(r),
            Dual::from_value(q),
            Dual::variable(0.0, 0),
            Dual::from_value(1.0),
        )
        .unwrap();
    assert!((ic1.d[0] - (-(r - q))).abs() < 1e-12);

    // 3. Calibration guards: adaptive fixed_terms: None, invalid grad_tol/step_tol, and IFT vjp/jvp guards:
    let spot = 100.0;
    let expiries = [0.5, 1.0];
    let strikes_per_slice = vec![vec![90.0, 100.0, 110.0], vec![90.0, 100.0, 110.0]];
    let true_sato = SatoProcess::new(NormalInverseGaussian::pure_jump(15.0, -3.5, 0.45), 0.65);
    let adaptive_cos = MomentCertifiedCosConfig {
        fixed_terms: None,
        ..MomentCertifiedCosConfig::default()
    };
    let slices = build_synthetic_surface_from_prices(
        spot,
        &expiries,
        &strikes_per_slice,
        r,
        q,
        |t, ks, ots| {
            try_cos_sato_price_strip_simd(&true_sato, spot, ks, ots, r, q, t, &adaptive_cos)
                .unwrap()
                .0
        },
        None,
    );
    let init_family = SatoCalibrationFamily::NigSato(SatoProcess::new(
        NormalInverseGaussian::pure_jump(13.5, -3.0, 0.40),
        0.58,
    ));

    // Invalid grad_tol / step_tol rejected:
    for (gt, st) in [
        (f64::NAN, 1e-12),
        (0.0, 1e-12),
        (-1e-8, 1e-12),
        (1e-11, f64::NAN),
        (1e-11, -1e-12),
    ] {
        let bad_cfg = SurfaceCalibrationConfig {
            cos_config: adaptive_cos,
            grad_tol: gt,
            step_tol: st,
            ..SurfaceCalibrationConfig::default()
        };
        assert!(matches!(
            calibrate_sato_surface_ift(spot, &slices, &init_family, &bad_cfg),
            Err(TimeChangedSatoError::InvalidInput(_))
        ));
    }

    // Adaptive fixed_terms: None succeeds with tight Stage-1/Stage-2 parity:
    let adaptive_cfg = SurfaceCalibrationConfig {
        cos_config: adaptive_cos,
        ..SurfaceCalibrationConfig::default()
    };
    let rep = calibrate_sato_surface_ift(spot, &slices, &init_family, &adaptive_cfg).unwrap();
    assert!(rep.converged && rep.rmse_iv < 1e-7 && rep.grad_norm_inf < 1e-9);

    // IFT vjp / jvp reject non-finite inputs and corrupted operator shapes without panicking:
    assert!(matches!(
        rep.ift.vjp(&[1.0, f64::NAN, 0.0, 0.0]),
        Err(TimeChangedSatoError::InvalidInput(_))
    ));
    assert!(matches!(
        rep.ift.jvp(&[f64::INFINITY, 0.0, 0.0, 0.0, 0.0, 0.0]),
        Err(TimeChangedSatoError::InvalidInput(_))
    ));
    let mut bad_hess = rep.ift.clone();
    bad_hess.hessian_g_theta.pop();
    assert!(matches!(
        bad_hess.vjp(&[1.0, 0.0, 0.0, 0.0]),
        Err(TimeChangedSatoError::InvalidInput(_))
    ));
    assert!(matches!(
        bad_hess.jvp(&[0.0; 6]),
        Err(TimeChangedSatoError::InvalidInput(_))
    ));
    let mut bad_jac = rep.ift.clone();
    bad_jac.jac_f_sigma.push(0.0);
    assert!(matches!(
        bad_jac.vjp(&[1.0, 0.0, 0.0, 0.0]),
        Err(TimeChangedSatoError::InvalidInput(_))
    ));
    assert!(matches!(
        bad_jac.jvp(&[0.0; 6]),
        Err(TimeChangedSatoError::InvalidInput(_))
    ));

    // 5. Long-maturity Re(d)*T > 37.5 martingale Phi_T(-i), disc == 0 + 0i Dual/Dual2 AD,
    //    and small-v0 CTMC-PROJ SV arithmetic Asian harmonic floor regression:
    let long_m = TimeChangedLevy::heston(0.05, 1.0, 0.05, 4.0, 0.75);
    let (re_m, im_m) = long_m
        .log_char_function_shifted(0.0, 1.0, 0.03, 0.01, 20.0)
        .unwrap();
    assert!((re_m - 0.02 * 20.0).abs() < 1e-12 && im_m.abs() < 1e-12);
    let (re_sm, im_sm) = long_m
        .log_char_function_shifted(1e-11, 1.0, 0.03, 0.01, 24.5)
        .unwrap();
    assert!(re_sm.is_finite() && im_sm.is_finite());

    let kappa_d2 = Dual2::<1>::variable(0.9375, 0);
    let disc0_m = TimeChangedLevy::heston(
        Dual2::<1>::from_f64(0.05),
        kappa_d2,
        Dual2::<1>::from_f64(0.05),
        Dual2::<1>::from_f64(1.0),
        Dual2::<1>::zero(),
    );
    let (re_d0, _) = disc0_m
        .log_char_function_shifted(
            Dual2::<1>::zero(),
            Dual2::<1>::from_f64(1.5625),
            Dual2::<1>::zero(),
            Dual2::<1>::zero(),
            Dual2::<1>::from_f64(2.0),
        )
        .unwrap();
    let eval_disc0 = |k: f64| {
        TimeChangedLevy::heston(0.05, k, 0.05, 1.0, 0.0)
            .log_char_function_shifted(0.0, 1.5625, 0.0, 0.0, 2.0)
            .unwrap()
            .0
    };
    let h_k = 1e-4;
    let fd_k1 = (eval_disc0(0.9375 + h_k) - eval_disc0(0.9375 - h_k)) / (2.0 * h_k);
    let fd_k2 = (eval_disc0(0.9375 + h_k) - 2.0 * eval_disc0(0.9375) + eval_disc0(0.9375 - h_k))
        / (h_k * h_k);
    assert!(
        (re_d0.d1[0] - fd_k1).abs() < 1e-7,
        "disc == 0 Dual2 d1 mismatch: ad={} vs fd={}",
        re_d0.d1[0],
        fd_k1
    );
    assert!(
        (re_d0.d2[0][0] - fd_k2).abs() < 1e-5,
        "disc == 0 Dual2 d2 mismatch: ad={} vs fd={}",
        re_d0.d2[0][0],
        fd_k2
    );

    let small_v0_sv = ql_levy::CtmcSvHestonBatesParams::heston(1.0e-4, 1.8, 0.20, 0.50, -0.65, 21);
    let asian_spec = ql_levy::ProjAsianSpec {
        spot: 100.0,
        strike: 100.0,
        rate: 0.03,
        div_yield: 0.01,
        expiry: 1.0,
        option_type: OptionType::Call,
        monitoring_dates: 12,
        grid_power: 9,
        include_spot_in_average: false,
    };
    let asian_rep =
        ql_levy::price_ctmc_proj_sv_arithmetic_asian(&small_v0_sv, &asian_spec).unwrap();
    assert!(asian_rep.price.is_finite() && asian_rep.price > 0.5 && asian_rep.price < 35.0);
}

#[test]
fn calibration_honors_caller_grad_tol_verbatim_and_certifies_spd_hessian() {
    let (spot, r, q) = (100.0, 0.03, 0.01);
    let expiries = [0.5, 1.0];
    let strikes_per_slice = vec![
        vec![85.0, 95.0, 100.0, 105.0, 115.0],
        vec![85.0, 95.0, 100.0, 105.0, 115.0],
    ];
    let true_sato = SatoProcess::new(NormalInverseGaussian::pure_jump(15.0, -3.5, 0.45), 0.65);
    let cos_cfg = MomentCertifiedCosConfig {
        fixed_terms: Some(256),
        ..MomentCertifiedCosConfig::default()
    };
    let noisy_offsets = [
        vec![0.002, -0.0015, 0.001, -0.002, 0.0015],
        vec![-0.001, 0.002, -0.001, 0.0015, -0.002],
    ];
    let slices = build_synthetic_surface_from_prices(
        spot,
        &expiries,
        &strikes_per_slice,
        r,
        q,
        |t, ks, ots| {
            try_cos_sato_price_strip_simd(&true_sato, spot, ks, ots, r, q, t, &cos_cfg)
                .unwrap()
                .0
        },
        Some(&noisy_offsets),
    );
    let init_family = SatoCalibrationFamily::NigSato(SatoProcess::new(
        NormalInverseGaussian::pure_jump(13.0, -2.8, 0.38),
        0.55,
    ));

    // 1. Default config (grad_tol: 1e-8) polishes to <= 1e-11 and certifies SPD Hessian.
    let default_cfg = SurfaceCalibrationConfig::default();
    assert!((default_cfg.grad_tol - 1.0e-8).abs() < 1e-20);
    let rep_default =
        calibrate_sato_surface_ift(spot, &slices, &init_family, &default_cfg).unwrap();
    assert!(
        rep_default.converged && rep_default.grad_norm_inf <= 1.0e-10,
        "default calibration should converge tightly: converged={}, grad={:.3e}",
        rep_default.converged,
        rep_default.grad_norm_inf
    );

    // A common positive factor rescales the reported objective and its
    // derivatives, leaving the optimum and the market-vol pullback unchanged.
    let scale = 1e-30;
    let mut rescaled = slices.clone();
    for slice in &mut rescaled {
        slice.weights = Some(vec![scale; slice.strikes.len()]);
    }
    let small = calibrate_sato_surface_ift(spot, &rescaled, &init_family, &default_cfg).unwrap();
    assert!(small.converged);
    assert!((small.objective / scale - rep_default.objective).abs() < 1e-15);
    for (x, y) in small.ift.params.iter().zip(&rep_default.ift.params) {
        assert!((x - y).abs() < 1e-7, "{x} vs {y}");
    }
    for (x, y) in small
        .ift
        .hessian_g_theta
        .iter()
        .zip(&rep_default.ift.hessian_g_theta)
    {
        assert!((x / scale - y).abs() < 1e-8 * (1. + y.abs()));
    }
    let risk = [1., -0.5, 2., 0.];
    let base = rep_default.ift.vjp(&risk).unwrap();
    for (x, y) in small.ift.vjp(&risk).unwrap().iter().zip(base) {
        assert!((x - y).abs() < 1e-6 * (1. + y.abs()), "{x} vs {y}");
    }

    // Independently verify Hessian is strictly SPD with well-conditioned diagonal-scaled Cholesky
    // and that dtheta_dsigma satisfies G_theta * dtheta_dsigma = -jac_f_sigma to machine precision.
    let p = rep_default.ift.params.len();
    let m = rep_default.ift.jac_f_sigma.len() / p;
    let h = &rep_default.ift.hessian_g_theta;
    let diag_s: Vec<f64> = (0..p).map(|i| h[i * p + i].sqrt()).collect();
    let mut l_scaled = vec![0.0_f64; p * p];
    let (mut min_l, mut max_l) = (f64::INFINITY, 0.0_f64);
    for i in 0..p {
        for j in 0..=i {
            let mut sum = 0.5 * (h[i * p + j] + h[j * p + i]) / (diag_s[i] * diag_s[j]);
            for k in 0..j {
                sum -= l_scaled[i * p + k] * l_scaled[j * p + k];
            }
            if i == j {
                assert!(sum > 0.0, "Hessian not SPD at pivot {i}: sum={sum}");
                let lii = sum.sqrt();
                min_l = min_l.min(lii);
                max_l = max_l.max(lii);
                l_scaled[i * p + j] = lii;
            } else {
                l_scaled[i * p + j] = sum / l_scaled[j * p + j];
            }
        }
    }
    assert!(
        min_l / max_l >= 1e-8,
        "expected well-conditioned SPD Hessian: ratio={:.3e}",
        min_l / max_l
    );
    for col in 0..m {
        for i in 0..p {
            let lhs: f64 = (0..p)
                .map(|j| h[i * p + j] * rep_default.ift.dtheta_dsigma[j * m + col])
                .sum();
            let rhs = -rep_default.ift.jac_f_sigma[i * m + col];
            assert!(
                (lhs - rhs).abs() < 1e-9 * (1.0 + rhs.abs()),
                "IFT Cholesky residual mismatch at ({i},{col}): lhs={lhs}, rhs={rhs}"
            );
        }
    }

    // 2. Caller grad_tol < 1e-7 is honored verbatim (not overridden by .max(1e-7)):
    //    (a) Achievable tight caller tolerance (1e-10) polishes and converges cleanly.
    let tight_ok_cfg = SurfaceCalibrationConfig {
        grad_tol: 1.0e-10,
        ..default_cfg
    };
    let rep_tight_ok =
        calibrate_sato_surface_ift(spot, &slices, &init_family, &tight_ok_cfg).unwrap();
    assert!(
        rep_tight_ok.converged && rep_tight_ok.grad_norm_inf <= 1.0e-10,
        "achievable tight grad_tol=1e-10 should converge: converged={}, grad={:.3e}",
        rep_tight_ok.converged,
        rep_tight_ok.grad_norm_inf
    );

    //    (b) Sub-machine-noise caller tolerance (1e-20) must NOT report converged when
    //        grad_tol < grad_norm_inf < 1e-7 (previously masked by .max(1e-7)).
    let strict_cfg = SurfaceCalibrationConfig {
        grad_tol: 1.0e-20,
        max_newton_polish_iters: 1,
        ..default_cfg
    };
    let rep_strict = calibrate_sato_surface_ift(spot, &slices, &init_family, &strict_cfg).unwrap();
    assert!(
        rep_strict.grad_norm_inf > strict_cfg.grad_tol && rep_strict.grad_norm_inf < 1.0e-7,
        "expected intermediate gradient norm in ({:.3e}, 1e-7), got {:.3e}",
        strict_cfg.grad_tol,
        rep_strict.grad_norm_inf
    );
    assert!(
        !rep_strict.converged,
        "caller grad_tol={:.3e} must be honored verbatim without .max(1e-7) override (grad={:.3e})",
        strict_cfg.grad_tol, rep_strict.grad_norm_inf
    );

    //    (c) Unpolished LM-only run with tight grad_tol=1e-12 matches exact threshold comparison.
    let unpolished_cfg = SurfaceCalibrationConfig {
        max_lm_iters: 100,
        max_newton_polish_iters: 0,
        grad_tol: 1.0e-12,
        ..default_cfg
    };
    let rep_unpolished =
        calibrate_sato_surface_ift(spot, &slices, &init_family, &unpolished_cfg).unwrap();
    if rep_unpolished.grad_norm_inf > 1.0e-12 {
        assert!(
            !rep_unpolished.converged,
            "grad_tol=1e-12 must not report converged when grad_norm_inf={:.3e}",
            rep_unpolished.grad_norm_inf
        );
    }
}

#[test]
fn tilted_characteristic_functions_preserve_stock_carry_and_small_frequency_variance() {
    fn check(base: impl LevyModel<f64> + Copy, variance: f64) {
        let s = SatoProcess::new(base, 0.5);
        let t = TimeChangedLevy::unleveraged(base, CirClockParams::new(1., 1., 1., 0.));
        for u in [0., 1e-8] {
            // The tilted real log moment has leading term -Var_share u²/2.
            let expected = 0.02 - variance * u * u * 0.5;
            for re in [
                s.marginal_log_cf_shifted(u, 1., 0.03, 0.01, 1.).unwrap().0,
                t.log_char_function_shifted(u, 1., 0.03, 0.01, 1.)
                    .unwrap()
                    .0,
            ] {
                assert!((re - expected).abs() < 1e-13, "{re} vs {expected}");
            }
        }
    }
    check(BlackScholesLevy { sigma: 1e8 }, 1e16);
    check(
        CgmyProcess {
            sigma: 0.,
            c: 1.,
            g: 1e8,
            m: 1e8,
            y: 2. - f64::EPSILON,
        },
        2. / f64::EPSILON,
    );
    let v = 1e16 / (1. - 0.5e-8);
    check(
        VarianceGamma {
            sigma: 1e8,
            nu: 1e-24,
            theta: 0.,
        },
        v + v * v * 1e-24,
    );
    check(
        ql_levy::MertonJumpDiffusion {
            sigma: 0.,
            lambda_j: 1e16,
            mu_j: -0.2,
            delta_j: 0.3,
        },
        1e16 * (-0.155_f64).exp() * (0.11 * 0.11 + 0.09),
    );
    check(
        KouJumpDiffusion {
            sigma: 0.,
            lambda_j: 1e16,
            p_up: 0.6,
            eta1: 2.,
            eta2: 1.5,
        },
        2e16 * (1.2 + 0.6 / 2.5_f64.powi(3)),
    );
    check(NormalInverseGaussian::pure_jump(2., -1., 1e16), 5e15);
    let t = TimeChangedLevy {
        base: BlackScholesLevy { sigma: 0. },
        clock: CirClockParams::new(1., 1., 1., 0.),
        sigma_diff: 1e8,
        rho: 0.,
    };
    let re = t
        .log_char_function_shifted(1e-8, 1., 0.03, 0.01, 1.)
        .unwrap()
        .0;
    assert!((re + 0.48).abs() < 1e-13, "{re}");
    let c = Dual2::<1>::from_value;
    let m = SatoProcess::new(BlackScholesLevy { sigma: c(1e8) }, c(0.5));
    let re = m
        .marginal_log_cf_shifted(c(1e-8), Dual2::variable(1., 0), c(0.03), c(0.01), c(1.))
        .unwrap()
        .0;
    assert!((re.val + 0.48).abs() < 1e-13, "{re:?}");
    assert!((re.d1[0] / 5e15 - 1.).abs() < 1e-13 && (re.d2[0][0] / 1e16 - 1.).abs() < 1e-13);
}

#[test]
fn concentrated_nig_retains_compensated_variance_and_clock_limits() {
    let strikes = [90., 100., 110.];
    let cfg = MomentCertifiedCosConfig::default();
    for a in [1.0e17, 1.0e200] {
        for skew in [-0.5_f64, 0.5] {
            // With fixed beta/alpha and fixed variance, higher cumulants
            // vanish as alpha^(2-n), even when the raw mean is enormous.
            let delta = 0.04 * a * (1. - skew * skew).powf(1.5);
            let base = NormalInverseGaussian::pure_jump(a, skew * a, delta);
            let (mean, variance, _, _) = base.cumulants_4(0.03, 0., 1.).unwrap();
            assert!((mean - 0.01).abs() < 1e-14, "{mean}");
            assert!((variance - 0.04).abs() < 1e-14);
            assert!(
                (base.martingale_compensator() / delta + skew / (1. - skew * skew).sqrt()).abs()
                    < 1e-14
            );
            let sato = SatoProcess::new(base, 0.5);
            let cir = TimeChangedLevy::unleveraged(base, CirClockParams::new(1., 1., 1., 0.));
            for (re, im) in [
                sato.marginal_log_cf_shifted(1., 0., 0.03, 0., 1.).unwrap(),
                cir.log_char_function_shifted(1., 0., 0.03, 0., 1.).unwrap(),
            ] {
                assert!((re + 0.02).abs() < 1e-14 && (im - 0.01).abs() < 1e-14);
            }
            let kinds = [OptionType::Call; 3];
            let prices = [
                cos_levy_price_strip(&base, 100., &strikes, 0.03, 0., 1., OptionType::Call, 1024),
                try_cos_sato_price_strip_simd(&sato, 100., &strikes, &kinds, 0.03, 0., 1., &cfg)
                    .unwrap()
                    .0,
                try_cos_tclp_price_strip_simd(&cir, 100., &strikes, &kinds, 0.03, 0., 1., &cfg)
                    .unwrap()
                    .0,
            ];
            for strip in prices {
                for (price, strike) in strip.into_iter().zip(strikes) {
                    let expected = black_scholes_price(100., strike, 0.2, 1., 0.03, 0., true);
                    assert!(
                        (price - expected).abs() < 1e-10,
                        "a={a} K={strike} got {price}, expected {expected}"
                    );
                }
            }
        }
    }

    let c = Dual2::<1>::from_value;
    let a = 1e17;
    let vol = Dual2::variable(0.2, 0);
    let delta = vol * vol * (a * 0.75_f64.powf(1.5));
    let model = NormalInverseGaussian::pure_jump(c(a), c(a * 0.5), delta);
    let (mean, _, _, _) = model.cumulants_4(c(0.03), c(0.), c(1.)).unwrap();
    assert!((mean.d1[0] + 0.2).abs() < 1e-14);
    assert!((mean.d2[0][0] + 1.).abs() < 1e-14);
}

#[test]
fn adjacent_gaussian_sato_increments_preserve_variance_and_time_jets() {
    let sato = SatoProcess::new(BlackScholesLevy { sigma: 0.2 }, 0.5);
    for start in [0.3_f64, 1., 1e-12, 1e12] {
        let end = start.next_up();
        let dt = end - start;
        let (mean, var, _, _) = sato.increment_cumulants(0.03, 0., start, end).unwrap();
        let (re, im) = sato.increment_log_cf(2., 0.03, 0., start, end).unwrap();
        assert!((var / dt - 0.04).abs() < 2e-15, "var={var}, dt={dt}");
        assert!((mean / dt - 0.01).abs() < 2e-15);
        assert!((re / dt + 0.08).abs() < 2e-15);
        assert!((im / dt - 0.02).abs() < 2e-15);
    }
    let c = Dual2::<1>::from_value;
    let sato = SatoProcess::new(BlackScholesLevy { sigma: c(0.2) }, c(0.75));
    let end = Dual2::variable(1., 0);
    let (_, var, _, _) = sato.increment_cumulants(c(0.), c(0.), c(1.), end).unwrap();
    assert_eq!(var.val, 0.);
    assert!((var.d1[0] - 0.06).abs() < 1e-15);
    assert!((var.d2[0][0] - 0.03).abs() < 1e-15);
}

#[test]
fn adjacent_jump_sato_increments_match_marginal_slopes() {
    fn check<M: LevyModel<f64>, J: LevyModel<Dual<1>>>(model: M, jets: J) {
        let c = Dual::<1>::from_value;
        let sato = SatoProcess::new(model, 0.63);
        let jets = SatoProcess::new(jets, c(0.63));
        for start in [0.3_f64, 1.] {
            let time = Dual::variable(start, 0);
            let end = start.next_up();
            let dt = end - start;
            let (a, b, d, e) = sato.increment_cumulants(0.03, 0., start, end).unwrap();
            let (re, im) = sato.increment_log_cf(1., 0.03, 0., start, end).unwrap();
            let (j1, j2, j3, j4) = jets.cumulants(c(0.03), c(0.), time).unwrap();
            let (jr, ji) = jets
                .marginal_log_cf_shifted(c(1.), c(0.), c(0.03), c(0.), time)
                .unwrap();
            for (step, jet) in [(a, j1), (b, j2), (d, j3), (e, j4), (re, jr), (im, ji)] {
                assert!(
                    (step / dt - jet.d[0]).abs() < 3e-13,
                    "got {}, expected {}",
                    step / dt,
                    jet.d[0]
                );
            }
        }
    }

    let c = Dual::<1>::from_value;
    check(
        NormalInverseGaussian::pure_jump(14., -3.2, 0.42),
        NormalInverseGaussian::pure_jump(c(14.), c(-3.2), c(0.42)),
    );
    check(
        VarianceGamma {
            theta: -0.12,
            sigma: 0.18,
            nu: 0.25,
        },
        VarianceGamma {
            theta: c(-0.12),
            sigma: c(0.18),
            nu: c(0.25),
        },
    );
    for y in [0.7, 1., 1.5] {
        check(
            CgmyProcess {
                sigma: 0.,
                m: 13.,
                g: 5.,
                c: 0.25,
                y,
            },
            CgmyProcess {
                sigma: c(0.),
                m: c(13.),
                g: c(5.),
                c: c(0.25),
                y: c(y),
            },
        );
    }
}

#[test]
fn custom_levy_model_keeps_the_marginal_sato_fallback() {
    struct Custom(BlackScholesLevy);

    impl LevyModel<f64> for Custom {
        fn exponential_moment_is_finite(&self, beta: f64) -> Result<Option<bool>, &'static str> {
            self.0.exponential_moment_is_finite(beta)
        }
        fn martingale_compensator(&self) -> f64 {
            self.0.martingale_compensator()
        }
        fn char_exponent(&self, u: f64) -> (f64, f64) {
            self.0.char_exponent(u)
        }
        fn char_exponent_shifted(&self, u: f64, eta: f64) -> (f64, f64) {
            self.0.char_exponent_shifted(u, eta)
        }
        fn cumulants(&self, r: f64, q: f64, t: f64) -> (f64, f64, f64) {
            self.0.cumulants(r, q, t)
        }
    }

    let base = Custom(BlackScholesLevy { sigma: 0.2 });
    assert!(base.centered_increment(0., 1., 1., 1.00001, 1e-5).is_none());
    let sato = SatoProcess::new(base, 0.5);
    let (a, b) = (1., 1.00001);
    let (re, im) = sato.increment_log_cf(1., 0.03, 0., a, b).unwrap();
    let (mean, var, _, _) = sato.increment_cumulants(0.03, 0., a, b).unwrap();
    for (got, slope) in [(re, -0.02), (im, 0.01), (mean, 0.01), (var, 0.04)] {
        assert!((got - slope * (b - a)).abs() < 2e-17);
    }
}

#[test]
fn one_period_sato_projection_resolves_the_gaussian_limit() {
    for sigma in [1e-6, 3., 5.] {
        let model = SatoProcess::new(BlackScholesLevy { sigma }, 0.5);
        for option_type in [OptionType::Call, OptionType::Put] {
            let expected =
                black_scholes_price(100., 100., sigma, 1., 0., 0., option_type.is_call());
            let forward = price_sato_forward_start_cliquet(
                &model,
                &ForwardStartCliquetSpec {
                    spot: 100.,
                    rate: 0.,
                    div_yield: 0.,
                    expiry: 1.,
                    grid_power: 9,
                    kind: ForwardStartCliquetKind::ForwardStart {
                        t_start: 0.,
                        relative_strike: 1.,
                        option_type,
                        spot_proportional: true,
                    },
                },
            )
            .unwrap();
            let vanilla = price_sato_bproj_barrier_bermudan(
                &model,
                &BarrierBermudanSpec {
                    spot: 100.,
                    strike: 100.,
                    rate: 0.,
                    div_yield: 0.,
                    expiry: 1.,
                    option_type,
                    barrier_kind: BarrierBermudanKind::None,
                    exercise_style: ExerciseStyle::European,
                    monitoring_dates: 1,
                    grid_power: 9,
                },
            )
            .unwrap();
            for price in [forward.price, vanilla.price] {
                assert!(
                    (price - expected).abs() < 2e-8,
                    "sigma={sigma} {option_type:?} got {price}, expected {expected}"
                );
            }
        }
    }
}

#[test]
fn remote_call_strikes_do_not_magnify_projection_mass_error() {
    for sigma in [0.2, 5.] {
        let base = BlackScholesLevy { sigma };
        let model = SatoProcess::new(base, 0.5);
        for strike in [1e12, 1e16, 1e20, 1e100] {
            let expected = black_scholes_price(100., strike, sigma, 1., 0., 0., true);
            let option_type = OptionType::Call;
            let asian = ProjAsianSpec {
                spot: 100.,
                strike,
                option_type,
                rate: 0.,
                div_yield: 0.,
                expiry: 1.,
                monitoring_dates: 1,
                grid_power: 9,
                include_spot_in_average: false,
            };
            let plain = price_sato_bproj_barrier_bermudan(
                &model,
                &BarrierBermudanSpec {
                    spot: 100.,
                    strike,
                    option_type,
                    rate: 0.,
                    div_yield: 0.,
                    expiry: 1.,
                    barrier_kind: BarrierBermudanKind::None,
                    exercise_style: ExerciseStyle::European,
                    monitoring_dates: 1,
                    grid_power: 9,
                },
            )
            .unwrap();
            for price in [
                plain.price,
                price_aproj_arithmetic_asian(&base, &asian).unwrap().price,
                ql_levy::price_proj_geometric_asian(&base, &asian)
                    .unwrap()
                    .price,
                price_sato_aproj_arithmetic_asian(&model, &asian)
                    .unwrap()
                    .price,
            ] {
                assert!(
                    (price - expected).abs() < 2e-8,
                    "sigma={sigma} K={strike:e} price={price} expected={expected}"
                );
            }
        }
    }
}

#[test]
fn unrepresentable_projection_moments_return_errors_before_grid_indexing() {
    let bs = BlackScholesLevy { sigma: 0.2 };
    let sato = SatoProcess::new(bs, 0.5);
    for rate in [-1e25, 1e25] {
        assert!(
            ql_levy::project_levy_transition_density(&bs, rate, 0., 1., 6, ProjSplineOrder::Cubic)
                .is_err()
        );
        let cliquet = ForwardStartCliquetSpec {
            spot: 100.,
            rate,
            div_yield: 0.,
            expiry: 1.,
            grid_power: 6,
            kind: ForwardStartCliquetKind::Cliquet {
                reset_dates: 1,
                local_floor: -0.1,
                local_cap: 0.2,
                global_floor: 0.,
                global_cap: Some(0.2),
                notional: 1.,
            },
        };
        let asian = ProjAsianSpec {
            spot: 100.,
            strike: 100.,
            rate,
            div_yield: 0.,
            expiry: 1.,
            option_type: OptionType::Call,
            monitoring_dates: 2,
            grid_power: 6,
            include_spot_in_average: false,
        };
        assert!(matches!(
            price_sato_forward_start_cliquet(&sato, &cliquet),
            Err(TimeChangedSatoError::NumericalFailure(_))
        ));
        assert!(matches!(
            price_sato_aproj_arithmetic_asian(&sato, &asian),
            Err(TimeChangedSatoError::NumericalFailure(_))
        ));
    }
    let heston = TimeChangedLevy::heston(0.04, 1.8, 0.04, 0.5, -0.5);
    for (rate, div_yield) in [(1e25, 0.), (-1e25, 0.), (-1e25, -1e25)] {
        for option_type in [OptionType::Put, OptionType::Call] {
            let bspec = BarrierBermudanSpec {
                spot: 100.,
                strike: 100.,
                rate,
                div_yield,
                expiry: 1.,
                option_type,
                barrier_kind: BarrierBermudanKind::None,
                exercise_style: ExerciseStyle::European,
                monitoring_dates: 1,
                grid_power: 6,
            };
            assert!(matches!(
                price_sato_bproj_barrier_bermudan(&sato, &bspec),
                Err(TimeChangedSatoError::NumericalFailure(_))
            ));
            assert!(matches!(
                price_tclp_ctmc_bproj_barrier_bermudan(&heston, &bspec, 5),
                Err(TimeChangedSatoError::NumericalFailure(_))
            ));
        }
    }
    let guard = TapeScope::guard_with_capacity(1024);
    let volatility = TapeScope::with_active(|t| t.input(1e200));
    let mark = TapeScope::with_active(|t| t.len());
    let c = TapeVar::from_f64;
    let base = NormalInverseGaussian::new(c(14.), c(-3.2), c(0.42), volatility);
    assert!(matches!(
        base.cumulants_4(c(0.), c(0.), c(1.)),
        Err(TimeChangedSatoError::NumericalFailure(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), mark);

    // Zero-leak TapeScope rollback on BPROJ validation & unrepresentable carry errors:
    let s_in = TapeScope::with_active(|t| t.input(100.));
    let mark_b = TapeScope::with_active(|t| t.len());
    let sato_bs = SatoProcess::new(BlackScholesLevy { sigma: c(0.2) }, c(0.5));
    let heston_t = TimeChangedLevy::heston(c(0.04), c(1.8), c(0.04), c(0.5), c(-0.5));
    for bad_gp in [4usize, 15] {
        let spec_gp = BarrierBermudanSpec {
            spot: s_in,
            strike: c(100.),
            rate: c(0.03),
            div_yield: c(0.01),
            expiry: c(1.),
            option_type: OptionType::Call,
            barrier_kind: BarrierBermudanKind::None,
            exercise_style: ExerciseStyle::European,
            monitoring_dates: 2,
            grid_power: bad_gp,
        };
        assert!(matches!(
            price_sato_bproj_barrier_bermudan(&sato_bs, &spec_gp),
            Err(TimeChangedSatoError::InvalidInput(_))
        ));
        assert_eq!(TapeScope::with_active(|t| t.len()), mark_b);
        assert!(matches!(
            price_tclp_ctmc_bproj_barrier_bermudan(&heston_t, &spec_gp, 5),
            Err(TimeChangedSatoError::InvalidInput(_))
        ));
        assert_eq!(TapeScope::with_active(|t| t.len()), mark_b);
    }
    let tiny_var_spec = BarrierBermudanSpec {
        spot: s_in,
        strike: c(100.),
        rate: c(0.03),
        div_yield: c(0.01),
        expiry: c(1.),
        option_type: OptionType::Call,
        barrier_kind: BarrierBermudanKind::None,
        exercise_style: ExerciseStyle::European,
        monitoring_dates: 2,
        grid_power: 6,
    };
    let sato_tiny = SatoProcess::new(BlackScholesLevy { sigma: c(1e-12) }, c(0.5));
    let tclp_tiny = TimeChangedLevy::unleveraged(
        BlackScholesLevy { sigma: c(1e-12) },
        CirClockParams::new(c(1.), c(2.), c(1.), c(0.)),
    );
    assert!(matches!(
        price_sato_bproj_barrier_bermudan(&sato_tiny, &tiny_var_spec),
        Err(TimeChangedSatoError::InvalidModel(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), mark_b);
    assert!(matches!(
        price_tclp_ctmc_bproj_barrier_bermudan(&tclp_tiny, &tiny_var_spec, 5),
        Err(TimeChangedSatoError::InvalidModel(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), mark_b);
    let huge_r_spec = BarrierBermudanSpec {
        rate: c(1e25),
        div_yield: c(0.),
        option_type: OptionType::Put,
        monitoring_dates: 1,
        ..tiny_var_spec
    };
    assert!(matches!(
        price_tclp_ctmc_bproj_barrier_bermudan(&heston_t, &huge_r_spec, 5),
        Err(TimeChangedSatoError::NumericalFailure(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), mark_b);
    drop(guard);
}

#[test]
fn adjacent_sato_increments_retain_the_distance_to_the_stock_moment_boundary() {
    // At gamma=1/2, sqrt(next_down(1)) rounds to one. Reference values
    // use the two unrounded scales in the raw log MGFs at 100 digits.
    fn check(model: impl LevyModel<f64>, expected: [f64; 4]) {
        let sato = SatoProcess::new(model, 0.5);
        let t = 1.0_f64.next_down();
        let (mean, variance, _, _) = sato.increment_cumulants(0., 0., t, 1.).unwrap();
        let (re, im) = sato.increment_log_cf(1., 0., 0., t, 1.).unwrap();
        for (value, oracle) in [mean, variance, re, im].into_iter().zip(expected) {
            assert!(
                (value / oracle - 1.).abs() < 3e-13,
                "got {value:e}, expected {oracle:e}"
            );
        }
    }
    check(
        VarianceGamma {
            sigma: 0.,
            nu: 1.,
            theta: 1.0_f64.next_down(),
        },
        [
            -0.405_465_108_108_164_3,
            1.110_223_024_625_156_3e-16,
            -2.775_557_561_562_891e-17,
            -0.405_465_108_108_164_33,
        ],
    );
    check(
        NormalInverseGaussian::pure_jump(3.0_f64.next_up(), 2., 0.2),
        [
            -6.262_451_282_292_951e-10,
            1.787_424_590_338_036e-17,
            -6.353_123_122_255_451_4e-18,
            -6.262_451_314_435_607e-10,
        ],
    );
    check(
        CgmyProcess {
            sigma: 0.1,
            g: 2.,
            m: 1.0_f64.next_up(),
            c: 0.05,
            y: 0.7,
        },
        [
            -3.983_949_667_533_383e-13,
            8.115_491_934_986_915e-18,
            -3.206_358_008_151_570_7e-18,
            -3.983_957_084_619_58e-13,
        ],
    );
}

#[test]
fn nig_diffusion_exponent_and_increment_survive_extreme_sigma_u_product() {
    let pure_diff = NormalInverseGaussian::new(15.0_f64, -2.0, 0.0, 1e-160);
    let (re, im) = pure_diff.char_exponent_shifted(1e160, 0.0);
    assert!((re + 0.5).abs() < 1e-15, "got ({re:e}, {im:e})");
    assert_eq!(im, 0.0);
    let (re_s, im_s) = pure_diff.char_exponent_shifted(1e160, 2e160);
    assert!((re_s - 1.5).abs() < 1e-15, "got ({re_s:e}, {im_s:e})");
    assert!((im_s - 2.0).abs() < 1e-15, "got ({re_s:e}, {im_s:e})");
    let (inc_re, inc_im) = pure_diff
        .centered_increment(1e160, 0.0, 0.5, 1.0, 0.5)
        .unwrap();
    assert!(
        (inc_re + 0.375).abs() < 1e-15,
        "got ({inc_re:e}, {inc_im:e})"
    );
    assert_eq!(inc_im, 0.0);

    // Non-zero delta with sigma < 1e-155 and large u: diffusion must not underflow to 0.
    let mixed = NormalInverseGaussian::new(15.0_f64, -2.0, 1e-250, 1e-160);
    let (m_re, m_im) = mixed.char_exponent_shifted(1e100, 0.0);
    assert!(
        (m_re / -0.5e-120 - 1.0).abs() < 1e-14,
        "got ({m_re:e}, {m_im:e})"
    );
    let (mi_re, mi_im) = mixed.centered_increment(1e100, 0.0, 0.5, 1.0, 0.5).unwrap();
    assert!(
        (mi_re / -0.375e-120 - 1.0).abs() < 1e-14,
        "got ({mi_re:e}, {mi_im:e})"
    );

    // Active Dual derivative on tiny sigma with huge u stays finite and exact.
    let c = Dual::<1>::from_value;
    let ad = NormalInverseGaussian::new(c(15.0), c(-2.0), c(0.0), Dual::variable(1e-160, 0));
    let (ad_re, ad_im) = ad.char_exponent_shifted(c(1e160), c(0.0));
    assert!((ad_re.val + 0.5).abs() < 1e-15);
    assert!((ad_re.d[0] / -1e160 - 1.0).abs() < 1e-14);
    assert_eq!(ad_im.val, 0.0);
}

#[test]
fn sato_nig_diffusion_scales_both_endpoints_before_squaring() {
    type D = Dual2<1>;
    let c = D::from_value;
    let (a, b, u, sigma) = (1e50 - 1e45, 1e50, 1e-15, 1e-150);
    let sato = SatoProcess::new(
        NormalInverseGaussian::new(c(1e51), c(0.), c(0.), D::variable(sigma, 0)),
        c(1.),
    );
    let (re, im) = sato
        .increment_log_cf(c(u), c(0.), c(0.), c(a), c(b))
        .unwrap();
    let ds2 = (b - a) * (b + a);
    for (x, z) in [(re, -u * u), (im, -u)] {
        let gamma = z * ds2;
        assert!(
            (x.val / (gamma * sigma * sigma * 0.5) - 1.).abs() < 1e-12,
            "{x:?}"
        );
        assert!((x.d1[0] / (gamma * sigma) - 1.).abs() < 1e-12);
        assert!((x.d2[0][0] / gamma - 1.).abs() < 1e-12);
    }
}

#[test]
fn nig_mixed_large_frequency_resolves_both_jumps_and_diffusion() {
    type D = Dual<2>;
    let c = D::from_value;
    // When u dominates alpha the jump exponent approaches
    // delta * (-u + sqrt(alpha² - beta²) + i beta).
    for (alpha, u) in [(15., 1e160), (200., 1e160), (1e60, 1e210)] {
        let delta = D::variable(1. / u, 0);
        let sigma = D::variable(1. / u, 1);
        let model = NormalInverseGaussian::new(c(alpha), c(-2.), delta, sigma);
        let (re, im) = model.char_exponent(c(u));
        assert!((re.val + 1.5).abs() < 1e-14, "{re:?}");
        assert!((im.val * u / -2. - 1.).abs() < 1e-14, "{im:?}");
        assert!((re.d[0] / -u - 1.).abs() < 1e-14);
        assert!((re.d[1] / -u - 1.).abs() < 1e-14);
        assert!((im.d[0] + 2.).abs() < 1e-14, "{im:?}");
        let m = SatoProcess::new(model, c(1.));
        let (mre, _) = m
            .marginal_log_cf_shifted(c(u), c(0.), c(0.), c(0.), c(1.))
            .unwrap();
        assert!((mre.val + 1.5).abs() < 1e-14, "{mre:?}");
        let a = 1. - 1e-6;
        let (ire, _) = m.increment_log_cf(c(u), c(0.), c(0.), c(a), c(1.)).unwrap();
        assert!(
            (ire.val / (a - 1.) - (1. + (a + 1.) * 0.5)).abs() < 1e-13,
            "{ire:?}"
        );
        assert!((ire.d[0] / ((a - 1.) * u) - 1.).abs() < 1e-13);
        assert!((ire.d[1] / ((a - 1.) * u) - (a + 1.)).abs() < 1e-13);
    }
}

#[test]
fn concentrated_nig_retains_variance_when_frequency_over_alpha_underflows() {
    // At fixed variance one, higher cumulants vanish as alpha^(2-n).
    let alpha = 1e300;
    let u = 1e-30;
    let model = NormalInverseGaussian::pure_jump(alpha, -0.5 * alpha, alpha * 0.75_f64.powf(1.5));
    let (re, im) = model.char_exponent(u);
    assert!((re / (-0.5 * u * u) - 1.).abs() < 1e-14, "{re:e}");
    assert!((im / (-0.375 * alpha * u) - 1.).abs() < 1e-14, "{im:e}");
    let (re, _) = model.centered_exponent(u, 0.).unwrap();
    assert!((re / (-0.5 * u * u) - 1.).abs() < 1e-14, "{re:e}");
}

#[test]
fn sato_nig_gaussian_drift_survives_tiny_variance_at_large_frequency() {
    type D = Dual2<1>;
    let c = D::from_value;
    let u = 1e170;
    let sigma = D::variable(1., 0) * 1e-170;
    let sato = SatoProcess::new(
        NormalInverseGaussian::new(c(15.), c(-2.), c(0.), sigma),
        c(1.),
    );
    for eta in [0., 1.] {
        let (re, im) = sato
            .marginal_log_cf_shifted(c(u), c(eta), c(0.), c(0.), c(1.))
            .unwrap();
        assert!((re.val + 0.5).abs() < 1e-14);
        assert!((im.val * u - (eta - 0.5)).abs() < 1e-14, "{im:?}");
    }
    for a in [0., 0.4, 1. - 1e-6] {
        let (re, im) = sato
            .increment_log_cf(c(u), c(0.), c(0.), c(a), c(1.))
            .unwrap();
        let target = (a - 1.) * (a + 1.) * 0.5;
        for (x, y) in [(re, target), (im, target / u)] {
            assert!((x.val / y - 1.).abs() < 1e-13, "{x:?}");
            assert!((x.d1[0] / y - 2.).abs() < 1e-13);
            assert!((x.d2[0][0] / y - 2.).abs() < 1e-13);
        }
    }
}

#[test]
fn sato_and_tclp_bproj_resolve_extreme_gaussian_barriers_and_bermudans() {
    let near = |got: f64, expected: f64, tol: f64, label: &str| {
        assert!(
            (got - expected).abs() <= tol,
            "{label}: got={got:.12e}, expected={expected:.12e}, diff={:.3e} > tol={tol:.3e}",
            (got - expected).abs()
        );
    };

    // 1. Extreme Gaussian volatility sweep: sigma in [1e-6, 0.2, 3.0, 5.0] across
    //    UpAndIn (S=K=H=100 == Black), DownAndOut { barrier: 80. }, UpAndOut + UpAndIn parity,
    //    European & Bermudan, and remote barrier H = 1e100.
    for sigma in [1e-6, 0.2, 3.0, 5.0] {
        let bs = BlackScholesLevy { sigma };
        let sato_half = SatoProcess::new(bs, 0.5);
        let tclp_flat = TimeChangedLevy::unleveraged(bs, CirClockParams::new(1.0, 2.0, 1.0, 0.0));

        // 1a. Single-fixing UpAndIn Call at S = K = H = 100 (exact Black-Scholes identity):
        let bs_atm = black_scholes_price(100.0, 100.0, sigma, 1.0, 0.0, 0.0, true);
        let ui_spec = BarrierBermudanSpec {
            spot: 100.0,
            strike: 100.0,
            rate: 0.0,
            div_yield: 0.0,
            expiry: 1.0,
            option_type: OptionType::Call,
            barrier_kind: BarrierBermudanKind::UpAndIn { barrier: 100.0 },
            exercise_style: ExerciseStyle::European,
            monitoring_dates: 1,
            grid_power: 9,
        };
        let p_sato = price_sato_bproj_barrier_bermudan(&sato_half, &ui_spec)
            .unwrap()
            .price;
        let p_tclp = price_tclp_ctmc_bproj_barrier_bermudan(&tclp_flat, &ui_spec, 5)
            .unwrap()
            .price;
        near(p_sato, bs_atm, 2e-7 * bs_atm + 5e-14, "Sato UpAndIn ATM");
        near(p_tclp, bs_atm, 2e-7 * bs_atm + 5e-14, "TCLP UpAndIn ATM");

        // 1b. Multi-date DownAndOut { barrier: 80. } (European & Bermudan) and UpAndOut + UpAndIn parity:
        let (r, q, t) = (0.03, 0.01, 1.0);
        let bs_eur = black_scholes_price(100.0, 100.0, sigma, t, r, q, true);
        let do_eur_spec = BarrierBermudanSpec {
            spot: 100.0,
            strike: 100.0,
            rate: r,
            div_yield: q,
            expiry: t,
            option_type: OptionType::Call,
            barrier_kind: BarrierBermudanKind::DownAndOut { barrier: 80.0 },
            exercise_style: ExerciseStyle::European,
            monitoring_dates: 4,
            grid_power: 10,
        };
        let do_berm_spec = BarrierBermudanSpec {
            exercise_style: ExerciseStyle::Bermudan,
            ..do_eur_spec
        };
        let do_sato_e = price_sato_bproj_barrier_bermudan(&sato_half, &do_eur_spec)
            .unwrap()
            .price;
        let do_tclp_e = price_tclp_ctmc_bproj_barrier_bermudan(&tclp_flat, &do_eur_spec, 5)
            .unwrap()
            .price;
        let do_sato_b = price_sato_bproj_barrier_bermudan(&sato_half, &do_berm_spec)
            .unwrap()
            .price;
        let do_tclp_b = price_tclp_ctmc_bproj_barrier_bermudan(&tclp_flat, &do_berm_spec, 5)
            .unwrap()
            .price;
        near(do_sato_e, do_tclp_e, 1e-8, "DownAndOut Eur Sato vs TCLP");
        near(do_sato_b, do_tclp_b, 1e-8, "DownAndOut Berm Sato vs TCLP");
        assert!(do_sato_e >= -1e-12 && do_sato_e <= bs_eur + 1e-5);
        assert!(do_sato_b + 1e-5 >= do_sato_e);
        if sigma == 1e-6 {
            near(do_sato_e, bs_eur, 1e-9, "Narrow DownAndOut == BS");
        }

        let uo_spec = BarrierBermudanSpec {
            barrier_kind: BarrierBermudanKind::UpAndOut { barrier: 110.0 },
            ..do_eur_spec
        };
        let ui_multi_spec = BarrierBermudanSpec {
            barrier_kind: BarrierBermudanKind::UpAndIn { barrier: 110.0 },
            ..do_eur_spec
        };
        let uo_s = price_sato_bproj_barrier_bermudan(&sato_half, &uo_spec)
            .unwrap()
            .price;
        let ui_s = price_sato_bproj_barrier_bermudan(&sato_half, &ui_multi_spec)
            .unwrap()
            .price;
        let uo_t = price_tclp_ctmc_bproj_barrier_bermudan(&tclp_flat, &uo_spec, 5)
            .unwrap()
            .price;
        let ui_t = price_tclp_ctmc_bproj_barrier_bermudan(&tclp_flat, &ui_multi_spec, 5)
            .unwrap()
            .price;
        near(uo_s + ui_s, bs_eur, 2e-5 * bs_eur + 1e-10, "Sato UO+UI==BS");
        near(uo_t + ui_t, bs_eur, 2e-5 * bs_eur + 1e-10, "TCLP UO+UI==BS");

        // 1c. Remote barrier H = 1e100 (European & Bermudan):
        for style in [ExerciseStyle::European, ExerciseStyle::Bermudan] {
            let van_spec = BarrierBermudanSpec {
                barrier_kind: BarrierBermudanKind::None,
                exercise_style: style,
                grid_power: 9,
                ..do_eur_spec
            };
            let van_s = price_sato_bproj_barrier_bermudan(&sato_half, &van_spec)
                .unwrap()
                .price;
            let ui_rem = price_sato_bproj_barrier_bermudan(
                &sato_half,
                &BarrierBermudanSpec {
                    barrier_kind: BarrierBermudanKind::UpAndIn { barrier: 1e100 },
                    ..van_spec
                },
            )
            .unwrap()
            .price;
            let uo_rem = price_sato_bproj_barrier_bermudan(
                &sato_half,
                &BarrierBermudanSpec {
                    barrier_kind: BarrierBermudanKind::UpAndOut { barrier: 1e100 },
                    ..van_spec
                },
            )
            .unwrap()
            .price;
            let ui_rem_t = price_tclp_ctmc_bproj_barrier_bermudan(
                &tclp_flat,
                &BarrierBermudanSpec {
                    barrier_kind: BarrierBermudanKind::UpAndIn { barrier: 1e100 },
                    ..van_spec
                },
                5,
            )
            .unwrap()
            .price;
            let uo_rem_t = price_tclp_ctmc_bproj_barrier_bermudan(
                &tclp_flat,
                &BarrierBermudanSpec {
                    barrier_kind: BarrierBermudanKind::UpAndOut { barrier: 1e100 },
                    ..van_spec
                },
                5,
            )
            .unwrap()
            .price;
            near(ui_rem, 0.0, 1e-7, "Remote H=1e100 Sato UI ~ 0");
            near(ui_rem_t, 0.0, 1e-7, "Remote H=1e100 TCLP UI ~ 0");
            near(
                uo_rem,
                van_s,
                1e-5 * van_s + 1e-10,
                "Remote H=1e100 Sato UO ~ van",
            );
            near(
                uo_rem_t,
                van_s,
                1e-5 * van_s + 1e-10,
                "Remote H=1e100 TCLP UO ~ van",
            );
        }
    }

    // 2. Dual2 vega & vomma at sigma = 1e-6 and sigma = 3.0 (Sato & TCLP):
    let c = Dual2::<1>::from_value;
    for sigma in [1e-6, 3.0] {
        let vol = Dual2::variable(sigma, 0);
        let bs_ad = BlackScholesLevy { sigma: vol };
        let sato_ad = SatoProcess::new(bs_ad, c(0.5));
        let tclp_ad = TimeChangedLevy::unleveraged(
            bs_ad,
            CirClockParams::new(c(1.0), c(2.0), c(1.0), c(0.0)),
        );
        let spec_ad = BarrierBermudanSpec {
            spot: c(100.0),
            strike: c(100.0),
            rate: c(0.0),
            div_yield: c(0.0),
            expiry: c(1.0),
            option_type: OptionType::Call,
            barrier_kind: BarrierBermudanKind::UpAndIn { barrier: c(100.0) },
            exercise_style: ExerciseStyle::European,
            monitoring_dates: 1,
            grid_power: 9,
        };
        let bs_ref = black_scholes_price(c(100.0), c(100.0), vol, c(1.0), c(0.0), c(0.0), true);
        for got in [
            price_sato_bproj_barrier_bermudan(&sato_ad, &spec_ad)
                .unwrap()
                .price,
            price_tclp_ctmc_bproj_barrier_bermudan(&tclp_ad, &spec_ad, 5)
                .unwrap()
                .price,
        ] {
            near(got.val, bs_ref.val, 2e-7 * bs_ref.val + 5e-14, "Dual2 val");
            near(got.d1[0], bs_ref.d1[0], 5e-7, "Dual2 vega");
            near(got.d2[0][0], bs_ref.d2[0][0], 2e-5, "Dual2 vomma");
        }
    }

    // 3. Sato gamma in {0.5, 0.7} + active Dual2 gamma = 0.5 at T = 1.5 (non-unit expiry so d/dgamma != 0):
    for gamma in [0.5_f64, 0.7] {
        for sigma in [1e-6, 3.0] {
            let sato = SatoProcess::new(BlackScholesLevy { sigma }, gamma);
            let t = 1.5_f64;
            let sig_eff = sigma * t.powf(gamma - 0.5);
            let bs_eff = black_scholes_price(100.0, 100.0, sig_eff, t, 0.03, 0.01, true);
            let base_spec = BarrierBermudanSpec {
                spot: 100.0,
                strike: 100.0,
                rate: 0.03,
                div_yield: 0.01,
                expiry: t,
                option_type: OptionType::Call,
                barrier_kind: BarrierBermudanKind::UpAndOut { barrier: 112.0 },
                exercise_style: ExerciseStyle::European,
                monitoring_dates: 4,
                grid_power: 10,
            };
            let uo = price_sato_bproj_barrier_bermudan(&sato, &base_spec)
                .unwrap()
                .price;
            let ui = price_sato_bproj_barrier_bermudan(
                &sato,
                &BarrierBermudanSpec {
                    barrier_kind: BarrierBermudanKind::UpAndIn { barrier: 112.0 },
                    ..base_spec
                },
            )
            .unwrap()
            .price;
            near(uo + ui, bs_eff, 3e-5 * bs_eff + 1e-10, "Sato gamma parity");
        }
    }
    {
        // Active Dual2 gamma = 0.5 on both M = 1 (Tier 1 SatoSingleStepLevy) and M = 4 (Tier 2):
        let t_val = 1.5_f64;
        let gamma_ad = Dual2::variable(0.5, 0);
        let sato_g = SatoProcess::new(BlackScholesLevy { sigma: c(0.25) }, gamma_ad);
        let spec_1 = BarrierBermudanSpec {
            spot: c(100.0),
            strike: c(100.0),
            rate: c(0.0),
            div_yield: c(0.0),
            expiry: c(t_val),
            option_type: OptionType::Call,
            barrier_kind: BarrierBermudanKind::UpAndIn { barrier: c(100.0) },
            exercise_style: ExerciseStyle::European,
            monitoring_dates: 1,
            grid_power: 9,
        };
        let got_1 = price_sato_bproj_barrier_bermudan(&sato_g, &spec_1)
            .unwrap()
            .price;
        let sig_eff_ad = c(0.25) * c(t_val).pow(gamma_ad - c(0.5));
        let ref_1 = black_scholes_price(
            c(100.0),
            c(100.0),
            sig_eff_ad,
            c(t_val),
            c(0.0),
            c(0.0),
            true,
        );
        near(got_1.val, ref_1.val, 1e-9, "Active gamma=0.5 M=1 val");
        near(got_1.d1[0], ref_1.d1[0], 1e-7, "Active gamma=0.5 M=1 d1");
        near(
            got_1.d2[0][0],
            ref_1.d2[0][0],
            1e-5,
            "Active gamma=0.5 M=1 d2",
        );

        let spec_4 = BarrierBermudanSpec {
            barrier_kind: BarrierBermudanKind::DownAndOut { barrier: c(85.0) },
            monitoring_dates: 4,
            ..spec_1
        };
        let got_4 = price_sato_bproj_barrier_bermudan(&sato_g, &spec_4)
            .unwrap()
            .price;
        let h_g = 1e-5;
        let eval_g = |g: f64| {
            price_sato_bproj_barrier_bermudan(
                &SatoProcess::new(BlackScholesLevy { sigma: 0.25 }, g),
                &BarrierBermudanSpec {
                    spot: 100.0,
                    strike: 100.0,
                    rate: 0.0,
                    div_yield: 0.0,
                    expiry: t_val,
                    option_type: OptionType::Call,
                    barrier_kind: BarrierBermudanKind::DownAndOut { barrier: 85.0 },
                    exercise_style: ExerciseStyle::European,
                    monitoring_dates: 4,
                    grid_power: 9,
                },
            )
            .unwrap()
            .price
        };
        let p0 = eval_g(0.5);
        let fd_g = (eval_g(0.5 + h_g) - eval_g(0.5 - h_g)) / (2.0 * h_g);
        near(got_4.val, p0, 1e-9, "Active gamma=0.5 M=4 val");
        near(got_4.d1[0], fd_g, 1e-4, "Active gamma=0.5 M=4 d1 vs FD");
    }

    // 4. TCLP nonflat v0 = 1.44, theta = 0.64 at xi = 0 + active Dual2 xi = 0 matching f64 primal:
    {
        let (v0, kappa, theta, t) = (1.44_f64, 2.0, 0.64, 1.0);
        let clock = CirClockParams::new(v0, kappa, theta, 0.0);
        let avg_y = clock.expected_integrated_clock(t) / t;
        for sigma in [1e-6, 0.2, 3.0] {
            let model = TimeChangedLevy::unleveraged(BlackScholesLevy { sigma }, clock);
            let sig_eff = sigma * avg_y.sqrt();
            let bs_eff = black_scholes_price(100.0, 100.0, sig_eff, t, 0.03, 0.01, true);
            let do_spec = BarrierBermudanSpec {
                spot: 100.0,
                strike: 100.0,
                rate: 0.03,
                div_yield: 0.01,
                expiry: t,
                option_type: OptionType::Call,
                barrier_kind: BarrierBermudanKind::DownAndOut { barrier: 80.0 },
                exercise_style: ExerciseStyle::European,
                monitoring_dates: 4,
                grid_power: 10,
            };
            let p_do = price_tclp_ctmc_bproj_barrier_bermudan(&model, &do_spec, 5)
                .unwrap()
                .price;
            let p_di = price_tclp_ctmc_bproj_barrier_bermudan(
                &model,
                &BarrierBermudanSpec {
                    barrier_kind: BarrierBermudanKind::DownAndIn { barrier: 80.0 },
                    ..do_spec
                },
                5,
            )
            .unwrap()
            .price;
            near(
                p_do + p_di,
                bs_eff,
                3e-5 * bs_eff + 1e-10,
                "Nonflat xi=0 TCLP DO+DI == BS(sigma_eff)",
            );
        }

        // Active Dual2 xi = 0.0 on nonflat v0 = 1.44, theta = 0.64 matches f64 primal exactly:
        let model_f64 = TimeChangedLevy::new(
            BlackScholesLevy { sigma: 0.0 },
            CirClockParams::new(v0, kappa, theta, 0.0),
            0.25,
            -0.5,
        );
        let model_ad = TimeChangedLevy::new(
            BlackScholesLevy { sigma: c(0.0) },
            CirClockParams::new(c(v0), c(kappa), c(theta), Dual2::variable(0.0, 0)),
            c(0.25),
            c(-0.5),
        );
        for md in [1usize, 4] {
            let f64_p = price_tclp_ctmc_bproj_barrier_bermudan(
                &model_f64,
                &BarrierBermudanSpec {
                    spot: 100.0,
                    strike: 100.0,
                    rate: 0.03,
                    div_yield: 0.01,
                    expiry: t,
                    option_type: OptionType::Call,
                    barrier_kind: BarrierBermudanKind::DownAndOut { barrier: 85.0 },
                    exercise_style: ExerciseStyle::European,
                    monitoring_dates: md,
                    grid_power: 8,
                },
                7,
            )
            .unwrap()
            .price;
            let ad_p = price_tclp_ctmc_bproj_barrier_bermudan(
                &model_ad,
                &BarrierBermudanSpec {
                    spot: c(100.0),
                    strike: c(100.0),
                    rate: c(0.03),
                    div_yield: c(0.01),
                    expiry: c(t),
                    option_type: OptionType::Call,
                    barrier_kind: BarrierBermudanKind::DownAndOut { barrier: c(85.0) },
                    exercise_style: ExerciseStyle::European,
                    monitoring_dates: md,
                    grid_power: 8,
                },
                7,
            )
            .unwrap()
            .price;
            near(ad_p.val, f64_p, 1e-7, "Active xi=0 Dual2 primal vs f64");
            assert!(
                ad_p.d1[0].is_finite() && ad_p.d2[0][0].is_finite(),
                "Active xi=0 Dual2 derivatives must be finite: {ad_p:?}"
            );
        }

        // Narrow stochastic-clock Heston (v0=theta=1e-12, xi=1e-14): no 0.6 log-width floor!
        let narrow_sv = TimeChangedLevy::heston(1e-12, 2.0, 1e-12, 1e-14, -0.5);
        let narrow_p = price_tclp_ctmc_bproj_barrier_bermudan(
            &narrow_sv,
            &BarrierBermudanSpec {
                spot: 100.0,
                strike: 100.0,
                rate: 0.0,
                div_yield: 0.0,
                expiry: 1.0,
                option_type: OptionType::Call,
                barrier_kind: BarrierBermudanKind::UpAndIn { barrier: 100.0 },
                exercise_style: ExerciseStyle::European,
                monitoring_dates: 2,
                grid_power: 9,
            },
            5,
        )
        .unwrap()
        .price;
        let bs_narrow = black_scholes_price(100.0, 100.0, 1e-6, 1.0, 0.0, 0.0, true);
        assert!(
            narrow_p > 0.0 && narrow_p <= bs_narrow + 1e-8,
            "Narrow stochastic-clock Heston must resolve 1e-6 scale without 0.6 floor: {narrow_p}"
        );
    }

    // 5. q > 0 wide Bermudan Calls:
    //    (a) r = 0.03, q = 0.08, sigma in [3.0, 5.0], M = 4 across all 5 barrier kinds
    //    (b) r = 0.12, q = 0.05, sigma = 0.35 checking 16.23569 (including Tier 3 parity_call Case I!)
    //    (c) active q = Dual2::variable(0.0, 0) on Kou Bermudan Call (zero right-wing corruption!)
    for sigma in [3.0_f64, 5.0] {
        let sato = SatoProcess::new(BlackScholesLevy { sigma }, 0.5);
        let tclp_det = TimeChangedLevy::unleveraged(
            BlackScholesLevy { sigma },
            CirClockParams::new(1.0, 2.0, 1.0, 0.0),
        );
        let bs_eur = black_scholes_price(100.0, 100.0, sigma, 1.0, 0.03, 0.08, true);
        let kinds = [
            BarrierBermudanKind::None,
            BarrierBermudanKind::DownAndOut { barrier: 80.0 },
            BarrierBermudanKind::UpAndOut { barrier: 120.0 },
            BarrierBermudanKind::DownAndIn { barrier: 80.0 },
            BarrierBermudanKind::UpAndIn { barrier: 120.0 },
        ];
        let mut sato_prices = [0.0_f64; 5];
        for (idx, kind) in kinds.into_iter().enumerate() {
            let spec = BarrierBermudanSpec {
                spot: 100.0,
                strike: 100.0,
                rate: 0.03,
                div_yield: 0.08,
                expiry: 1.0,
                option_type: OptionType::Call,
                barrier_kind: kind,
                exercise_style: ExerciseStyle::Bermudan,
                monitoring_dates: 4,
                grid_power: 10,
            };
            let ps = price_sato_bproj_barrier_bermudan(&sato, &spec)
                .unwrap()
                .price;
            let pt = price_tclp_ctmc_bproj_barrier_bermudan(&tclp_det, &spec, 5)
                .unwrap()
                .price;
            assert!(
                (-1e-9..=100.0 + 1e-6).contains(&ps),
                "Wide q>0 Bermudan Call out of bounds for {kind:?} (sigma={sigma}): {ps}"
            );
            near(ps, pt, 1e-7, "Wide q>0 Bermudan Call Sato vs TCLP");
            sato_prices[idx] = ps;
        }
        assert!(
            sato_prices[0] > bs_eur + 0.05,
            "Wide q=0.08 > r=0.03 Bermudan Call must exceed European: berm={}, eur={bs_eur}",
            sato_prices[0]
        );
        for &p in &sato_prices[1..] {
            assert!(
                p <= sato_prices[0] + 1e-5,
                "Barrier Bermudan <= vanilla Bermudan"
            );
        }
    }
    {
        // r = 0.12, q = 0.05, sigma = 0.35, S = K = 100, T = 1, M = 4 checking ~16.23569
        // on both Black-Scholes and a wide-tail Kou proxy that enters Tier 3 parity_call Case I:
        let spec_r12 = BarrierBermudanSpec {
            spot: 100.0,
            strike: 100.0,
            rate: 0.12,
            div_yield: 0.05,
            expiry: 1.0,
            option_type: OptionType::Call,
            barrier_kind: BarrierBermudanKind::None,
            exercise_style: ExerciseStyle::Bermudan,
            monitoring_dates: 4,
            grid_power: 10,
        };
        let bs_sato = SatoProcess::new(BlackScholesLevy { sigma: 0.35 }, 0.5);
        let p_bs = price_sato_bproj_barrier_bermudan(&bs_sato, &spec_r12)
            .unwrap()
            .price;
        near(
            p_bs,
            16.23569,
            2e-4,
            "BS r=0.12 q=0.05 sigma=0.35 Bermudan Call",
        );

        // Rare-jump wide-kurtosis Kou (sigma = 0.35, lambda_j = 1e-6, eta2 = 0.193 => dx*(cap+2) > limit):
        let kou_wide = KouJumpDiffusion {
            sigma: 0.35,
            lambda_j: 1e-6,
            p_up: 0.0,
            eta1: 2.0,
            eta2: 0.193,
        };
        let p_kou_case1 = price_sato_bproj_barrier_bermudan(
            &SatoProcess::new(kou_wide, 0.5),
            &BarrierBermudanSpec {
                grid_power: 11,
                ..spec_r12
            },
        )
        .unwrap()
        .price;
        near(
            p_kou_case1,
            16.23569,
            5e-4,
            "Tier-3 parity_call Case-I r=0.12 q=0.05 Bermudan Call",
        );

        // Active q = Dual2::variable(0.0, 0) on heavy-tail Kou Bermudan Call (r = 0.03 and r = 0.0):
        let kou_ad = KouJumpDiffusion {
            sigma: c(0.2),
            p_up: c(0.4),
            eta1: c(1.01),
            eta2: c(10.0),
            lambda_j: c(0.25),
        };
        let sato_kou_ad = SatoProcess::new(kou_ad, c(0.5));
        for r_val in [0.03_f64, 0.0] {
            let eur_q0 = price_sato_bproj_barrier_bermudan(
                &sato_kou_ad,
                &BarrierBermudanSpec {
                    spot: c(100.0),
                    strike: c(100.0),
                    rate: c(r_val),
                    div_yield: Dual2::variable(0.0, 0),
                    expiry: c(1.0),
                    option_type: OptionType::Call,
                    barrier_kind: BarrierBermudanKind::None,
                    exercise_style: ExerciseStyle::European,
                    monitoring_dates: 4,
                    grid_power: 9,
                },
            )
            .unwrap()
            .price;
            let berm_q0 = price_sato_bproj_barrier_bermudan(
                &sato_kou_ad,
                &BarrierBermudanSpec {
                    spot: c(100.0),
                    strike: c(100.0),
                    rate: c(r_val),
                    div_yield: Dual2::variable(0.0, 0),
                    expiry: c(1.0),
                    option_type: OptionType::Call,
                    barrier_kind: BarrierBermudanKind::None,
                    exercise_style: ExerciseStyle::Bermudan,
                    monitoring_dates: 4,
                    grid_power: 9,
                },
            )
            .unwrap()
            .price;
            near(
                berm_q0.val,
                eur_q0.val,
                1e-11,
                "Active q=0 Kou Berm == Eur val",
            );
            near(
                berm_q0.d1[0],
                eur_q0.d1[0],
                1e-10,
                "Active q=0 Kou Berm == Eur d1",
            );
            near(
                berm_q0.d2[0][0],
                eur_q0.d2[0][0],
                1e-9,
                "Active q=0 Kou Berm == Eur d2",
            );
        }

        // TapeVar quantitative delta vs Dual2 on wide-tail Kou UpAndOut Bermudan Call
        // (verifying no +inf recorded on tape and exact adjoint match) + Heston CTMC-BPROJ:
        let s_d2 = Dual2::variable(100.0, 0);
        let kou_d2 = KouJumpDiffusion {
            sigma: c(0.2),
            p_up: c(0.4),
            eta1: c(1.01),
            eta2: c(10.0),
            lambda_j: c(0.25),
        };
        let uo_d2 = price_sato_bproj_barrier_bermudan(
            &SatoProcess::new(kou_d2, c(0.5)),
            &BarrierBermudanSpec {
                spot: s_d2,
                strike: c(100.0),
                rate: c(0.03),
                div_yield: c(0.08),
                expiry: c(1.0),
                option_type: OptionType::Call,
                barrier_kind: BarrierBermudanKind::UpAndOut { barrier: c(120.0) },
                exercise_style: ExerciseStyle::Bermudan,
                monitoring_dates: 4,
                grid_power: 9,
            },
        )
        .unwrap()
        .price;
        let heston_d2 = TimeChangedLevy::heston(c(0.04), c(1.8), c(0.06), c(0.4), c(-0.5));
        let h_do_d2 = price_tclp_ctmc_bproj_barrier_bermudan(
            &heston_d2,
            &BarrierBermudanSpec {
                spot: s_d2,
                strike: c(100.0),
                rate: c(0.03),
                div_yield: c(0.01),
                expiry: c(1.0),
                option_type: OptionType::Call,
                barrier_kind: BarrierBermudanKind::DownAndOut { barrier: c(85.0) },
                exercise_style: ExerciseStyle::Bermudan,
                monitoring_dates: 3,
                grid_power: 7,
            },
            7,
        )
        .unwrap()
        .price;

        let _guard = TapeScope::guard();
        let s_t = TapeScope::with_active(|tape| tape.input(100.0));
        let ct = TapeVar::from_f64;
        let kou_t = KouJumpDiffusion {
            sigma: ct(0.2),
            p_up: ct(0.4),
            eta1: ct(1.01),
            eta2: ct(10.0),
            lambda_j: ct(0.25),
        };
        let uo_t = price_sato_bproj_barrier_bermudan(
            &SatoProcess::new(kou_t, ct(0.5)),
            &BarrierBermudanSpec {
                spot: s_t,
                strike: ct(100.0),
                rate: ct(0.03),
                div_yield: ct(0.08),
                expiry: ct(1.0),
                option_type: OptionType::Call,
                barrier_kind: BarrierBermudanKind::UpAndOut { barrier: ct(120.0) },
                exercise_style: ExerciseStyle::Bermudan,
                monitoring_dates: 4,
                grid_power: 9,
            },
        )
        .unwrap()
        .price;
        let grad_t = TapeScope::gradient_from(uo_t).gradient(s_t);
        near(uo_t.val(), uo_d2.val, 1e-12, "TapeVar vs Dual2 Kou UO val");
        near(grad_t, uo_d2.d1[0], 1e-10, "TapeVar vs Dual2 Kou UO delta");

        let heston_t = TimeChangedLevy::heston(ct(0.04), ct(1.8), ct(0.06), ct(0.4), ct(-0.5));
        let h_do_t = price_tclp_ctmc_bproj_barrier_bermudan(
            &heston_t,
            &BarrierBermudanSpec {
                spot: s_t,
                strike: ct(100.0),
                rate: ct(0.03),
                div_yield: ct(0.01),
                expiry: ct(1.0),
                option_type: OptionType::Call,
                barrier_kind: BarrierBermudanKind::DownAndOut { barrier: ct(85.0) },
                exercise_style: ExerciseStyle::Bermudan,
                monitoring_dates: 3,
                grid_power: 7,
            },
            7,
        )
        .unwrap()
        .price;
        let grad_h = TapeScope::gradient_from(h_do_t).gradient(s_t);
        near(
            h_do_t.val(),
            h_do_d2.val,
            1e-12,
            "TapeVar vs Dual2 Heston DO val",
        );
        near(
            grad_h,
            h_do_d2.d1[0],
            1e-10,
            "TapeVar vs Dual2 Heston DO delta",
        );

        // Tiny active kappa = 1e-160 on nonflat stochastic Heston stays C^2 smooth in Dual2:
        let tiny_k_h =
            TimeChangedLevy::heston(c(1.0), Dual2::variable(1e-160, 0), c(0.5), c(0.5), c(-0.5));
        let tiny_k_p = price_tclp_ctmc_bproj_barrier_bermudan(
            &tiny_k_h,
            &BarrierBermudanSpec {
                spot: c(100.0),
                strike: c(100.0),
                rate: c(0.03),
                div_yield: c(0.01),
                expiry: c(1.0),
                option_type: OptionType::Call,
                barrier_kind: BarrierBermudanKind::DownAndOut { barrier: c(80.0) },
                exercise_style: ExerciseStyle::European,
                monitoring_dates: 2,
                grid_power: 6,
            },
            5,
        )
        .unwrap()
        .price;
        assert!(
            tiny_k_p.val.is_finite() && tiny_k_p.d1[0].is_finite() && tiny_k_p.d2[0][0].is_finite(),
            "Tiny active kappa=1e-160 nonflat Heston must have finite Dual2 jets: {tiny_k_p:?}"
        );
        let hk = 1e-5;
        let eval_k = |kap: f64| {
            price_tclp_ctmc_bproj_barrier_bermudan(
                &TimeChangedLevy::heston(1.0, kap, 0.5, 0.5, -0.5),
                &BarrierBermudanSpec {
                    spot: 100.0,
                    strike: 100.0,
                    rate: 0.03,
                    div_yield: 0.01,
                    expiry: 1.0,
                    option_type: OptionType::Call,
                    barrier_kind: BarrierBermudanKind::DownAndOut { barrier: 80.0 },
                    exercise_style: ExerciseStyle::European,
                    monitoring_dates: 2,
                    grid_power: 6,
                },
                5,
            )
            .unwrap()
            .price
        };
        let p_k0 = eval_k(1e-160);
        let p_kp = eval_k(hk);
        let fd_k = (p_kp - p_k0) / hk;
        near(tiny_k_p.val, p_k0, 1e-12, "Tiny kappa=1e-160 primal");
        near(tiny_k_p.d1[0], fd_k, 1e-3, "Tiny kappa=1e-160 d1 vs FD");
    }
}

#[test]
fn sato_and_tclp_bproj_recover_heavy_jump_tails_and_wide_heston_bounds() {
    let near = |got: f64, expected: f64, tol: f64, label: &str| {
        assert!(
            (got - expected).abs() <= tol,
            "{label}: got={got:.12e}, expected={expected:.12e}, diff={:.3e} > tol={tol:.3e}",
            (got - expected).abs()
        );
    };

    // 1. Heavy jump tails close to exponential-moment boundary:
    //    Kou (eta1 = 1.01) -> Lewis 99.99023957416624; CGMY (m = 1.01) -> Lewis 24.911548564785946.
    let kou = KouJumpDiffusion {
        sigma: 0.2,
        p_up: 0.4,
        eta1: 1.01,
        eta2: 10.0,
        lambda_j: 0.25,
    };
    let cgmy = CgmyProcess {
        sigma: 0.2,
        c: 0.15,
        g: 5.0,
        m: 1.01,
        y: 0.5,
    };
    let flat_clock = CirClockParams::new(1.0, 2.0, 1.0, 0.0);
    let ui_1_spec = BarrierBermudanSpec {
        spot: 100.0,
        strike: 100.0,
        rate: 0.0,
        div_yield: 0.0,
        expiry: 1.0,
        option_type: OptionType::Call,
        barrier_kind: BarrierBermudanKind::UpAndIn { barrier: 100.0 },
        exercise_style: ExerciseStyle::European,
        monitoring_dates: 1,
        grid_power: 12,
    };
    let none_1_spec = BarrierBermudanSpec {
        barrier_kind: BarrierBermudanKind::None,
        ..ui_1_spec
    };

    for (label, sato_p, tclp_p, sato_none, tclp_none, oracle) in [
        (
            "Kou eta1=1.01",
            price_sato_bproj_barrier_bermudan(&SatoProcess::new(kou, 0.5), &ui_1_spec)
                .unwrap()
                .price,
            price_tclp_ctmc_bproj_barrier_bermudan(
                &TimeChangedLevy::unleveraged(kou, flat_clock),
                &ui_1_spec,
                5,
            )
            .unwrap()
            .price,
            price_sato_bproj_barrier_bermudan(&SatoProcess::new(kou, 0.5), &none_1_spec)
                .unwrap()
                .price,
            price_tclp_ctmc_bproj_barrier_bermudan(
                &TimeChangedLevy::unleveraged(kou, flat_clock),
                &none_1_spec,
                5,
            )
            .unwrap()
            .price,
            99.990_239_574_166_24_f64,
        ),
        (
            "CGMY m=1.01",
            price_sato_bproj_barrier_bermudan(&SatoProcess::new(cgmy, 0.5), &ui_1_spec)
                .unwrap()
                .price,
            price_tclp_ctmc_bproj_barrier_bermudan(
                &TimeChangedLevy::unleveraged(cgmy, flat_clock),
                &ui_1_spec,
                5,
            )
            .unwrap()
            .price,
            price_sato_bproj_barrier_bermudan(&SatoProcess::new(cgmy, 0.5), &none_1_spec)
                .unwrap()
                .price,
            price_tclp_ctmc_bproj_barrier_bermudan(
                &TimeChangedLevy::unleveraged(cgmy, flat_clock),
                &none_1_spec,
                5,
            )
            .unwrap()
            .price,
            24.911_548_564_785_946_f64,
        ),
    ] {
        near(sato_p, oracle, 1e-7, &format!("{label} Sato UI M=1"));
        near(tclp_p, oracle, 1e-7, &format!("{label} TCLP UI M=1"));
        near(sato_none, oracle, 1e-7, &format!("{label} Sato None M=1"));
        near(tclp_none, oracle, 1e-7, &format!("{label} TCLP None M=1"));
    }

    // 2. Heavy-tail Kou with remote barrier H = 1e100 (M = 1 Tier 1 and M = 4 Tier 2/3):
    let sato_kou = SatoProcess::new(kou, 0.5);
    let tclp_kou = TimeChangedLevy::unleveraged(kou, CirClockParams::new(1.0, 2.0, 1.0, 0.25));
    for md in [1usize, 4] {
        let base_spec = BarrierBermudanSpec {
            spot: 100.0,
            strike: 100.0,
            rate: 0.0,
            div_yield: 0.0,
            expiry: 1.0,
            option_type: OptionType::Call,
            barrier_kind: BarrierBermudanKind::None,
            exercise_style: ExerciseStyle::European,
            monitoring_dates: md,
            grid_power: 10,
        };
        let s_van = price_sato_bproj_barrier_bermudan(&sato_kou, &base_spec)
            .unwrap()
            .price;
        let s_ui = price_sato_bproj_barrier_bermudan(
            &sato_kou,
            &BarrierBermudanSpec {
                barrier_kind: BarrierBermudanKind::UpAndIn { barrier: 1e100 },
                ..base_spec
            },
        )
        .unwrap()
        .price;
        let s_uo = price_sato_bproj_barrier_bermudan(
            &sato_kou,
            &BarrierBermudanSpec {
                barrier_kind: BarrierBermudanKind::UpAndOut { barrier: 1e100 },
                ..base_spec
            },
        )
        .unwrap()
        .price;
        near(s_ui, 0.0, 1e-8, "Kou H=1e100 Sato UI ~ 0");
        near(s_uo, s_van, 1e-6, "Kou H=1e100 Sato UO ~ van");

        let t_van = price_tclp_ctmc_bproj_barrier_bermudan(&tclp_kou, &base_spec, 5)
            .unwrap()
            .price;
        let t_ui = price_tclp_ctmc_bproj_barrier_bermudan(
            &tclp_kou,
            &BarrierBermudanSpec {
                barrier_kind: BarrierBermudanKind::UpAndIn { barrier: 1e100 },
                ..base_spec
            },
            5,
        )
        .unwrap()
        .price;
        let t_uo = price_tclp_ctmc_bproj_barrier_bermudan(
            &tclp_kou,
            &BarrierBermudanSpec {
                barrier_kind: BarrierBermudanKind::UpAndOut { barrier: 1e100 },
                ..base_spec
            },
            5,
        )
        .unwrap()
        .price;
        near(t_ui, 0.0, 1e-8, "Kou H=1e100 TCLP UI ~ 0");
        near(t_uo, t_van, 1e-6, "Kou H=1e100 TCLP UO ~ van");
    }

    // 3. Wide Heston (v0 = theta = 4.0, xi = 0.8, rho = -0.5):
    //    matches try_cos_tclp_price_strip, satisfies 0 <= V <= S_0, and KI + KO == Eur!
    let wide_heston = TimeChangedLevy::heston(4.0, 1.5, 4.0, 0.8, -0.5);
    let cos_wide = try_cos_tclp_price_strip(
        &wide_heston,
        100.0,
        &[100.0],
        0.0,
        0.0,
        1.0,
        OptionType::Call,
        &MomentCertifiedCosConfig::default(),
    )
    .unwrap()
    .prices[0];
    near(cos_wide, 66.5342, 0.3, "Wide Heston COS sanity");

    let wide_base = BarrierBermudanSpec {
        spot: 100.0,
        strike: 100.0,
        rate: 0.0,
        div_yield: 0.0,
        expiry: 1.0,
        option_type: OptionType::Call,
        barrier_kind: BarrierBermudanKind::None,
        exercise_style: ExerciseStyle::European,
        monitoring_dates: 4,
        grid_power: 10,
    };
    let h_eur = price_tclp_ctmc_bproj_barrier_bermudan(&wide_heston, &wide_base, 13)
        .unwrap()
        .price;
    near(h_eur, cos_wide, 0.05, "Wide Heston CTMC-BPROJ vs COS");
    assert!((0.0..=100.0).contains(&h_eur));

    for (ko_k, ki_k) in [
        (
            BarrierBermudanKind::DownAndOut { barrier: 80.0 },
            BarrierBermudanKind::DownAndIn { barrier: 80.0 },
        ),
        (
            BarrierBermudanKind::UpAndOut { barrier: 120.0 },
            BarrierBermudanKind::UpAndIn { barrier: 120.0 },
        ),
    ] {
        let p_ko = price_tclp_ctmc_bproj_barrier_bermudan(
            &wide_heston,
            &BarrierBermudanSpec {
                barrier_kind: ko_k,
                ..wide_base
            },
            13,
        )
        .unwrap()
        .price;
        let p_ki = price_tclp_ctmc_bproj_barrier_bermudan(
            &wide_heston,
            &BarrierBermudanSpec {
                barrier_kind: ki_k,
                ..wide_base
            },
            13,
        )
        .unwrap()
        .price;
        assert!(
            (-1e-9..=100.0).contains(&p_ko) && (-1e-9..=100.0).contains(&p_ki),
            "Wide Heston barrier bounds violated: ko={p_ko}, ki={p_ki}"
        );
        near(p_ko + p_ki, h_eur, 1e-6, "Wide Heston KI + KO == Eur");
    }

    // Wide Heston q > 0 Bermudan Call across all 5 barrier kinds (exercises Tier 3 Case I on CTMC!):
    let h_berm_none = price_tclp_ctmc_bproj_barrier_bermudan(
        &wide_heston,
        &BarrierBermudanSpec {
            rate: 0.03,
            div_yield: 0.08,
            exercise_style: ExerciseStyle::Bermudan,
            grid_power: 9,
            ..wide_base
        },
        7,
    )
    .unwrap()
    .price;
    let h_eur_q = price_tclp_ctmc_bproj_barrier_bermudan(
        &wide_heston,
        &BarrierBermudanSpec {
            rate: 0.03,
            div_yield: 0.08,
            exercise_style: ExerciseStyle::European,
            grid_power: 9,
            ..wide_base
        },
        7,
    )
    .unwrap()
    .price;
    assert!(
        h_berm_none > h_eur_q + 0.05 && h_berm_none <= 100.0,
        "Wide Heston q=0.08 Bermudan Call must beat European and stay <= S_0: berm={h_berm_none}, eur={h_eur_q}"
    );
    for kind in [
        BarrierBermudanKind::DownAndOut { barrier: 80.0 },
        BarrierBermudanKind::UpAndOut { barrier: 120.0 },
        BarrierBermudanKind::DownAndIn { barrier: 80.0 },
        BarrierBermudanKind::UpAndIn { barrier: 120.0 },
    ] {
        let p = price_tclp_ctmc_bproj_barrier_bermudan(
            &wide_heston,
            &BarrierBermudanSpec {
                rate: 0.03,
                div_yield: 0.08,
                barrier_kind: kind,
                exercise_style: ExerciseStyle::Bermudan,
                grid_power: 9,
                ..wide_base
            },
            7,
        )
        .unwrap()
        .price;
        assert!(
            (-1e-9..=h_berm_none + 1e-4).contains(&p),
            "Wide Heston q>0 Bermudan {kind:?} out of bounds: {p} vs van={h_berm_none}"
        );
    }
}
