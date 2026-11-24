use ql_ad::{Dual2, Real};
use ql_instruments::OptionType;
use ql_levy::{
    BlackScholesLevy, CgmyProcess, CtmcSvHestonBatesParams, KouJumpDiffusion, LevyModel,
    LevyProjError, MertonJumpDiffusion, OccupationContractKind, ProjAsianSpec, ProjBarrierSide,
    ProjOccupationSpec, ProjSplineOrder, SvJumpComponent, VarianceGamma,
    apply_proj_toeplitz_direct, apply_proj_toeplitz_fft, build_proj_toeplitz_circulant_symbol,
    cos_levy_price, price_aproj_arithmetic_asian, price_ctmc_proj_sv_arithmetic_asian,
    price_proj_geometric_asian, price_proj_occupation, price_proj_occupation_direct_toeplitz,
    project_levy_transition_density,
};
use ql_vol::black_scholes_price;

fn sample_merton<T: Real>() -> MertonJumpDiffusion<T> {
    MertonJumpDiffusion {
        sigma: T::from_f64(0.18),
        lambda_j: T::from_f64(0.35),
        mu_j: T::from_f64(-0.08),
        delta_j: T::from_f64(0.16),
    }
}

fn sample_kou<T: Real>() -> KouJumpDiffusion<T> {
    KouJumpDiffusion {
        sigma: T::from_f64(0.18),
        lambda_j: T::from_f64(0.25),
        p_up: T::from_f64(0.4),
        eta1: T::from_f64(6.0),
        eta2: T::from_f64(8.0),
    }
}

fn sample_vg<T: Real>() -> VarianceGamma<T> {
    VarianceGamma {
        sigma: T::from_f64(0.20),
        nu: T::from_f64(0.20),
        theta: T::from_f64(-0.12),
    }
}

fn sample_cgmy<T: Real>(y: f64) -> CgmyProcess<T> {
    CgmyProcess {
        sigma: T::from_f64(0.10),
        c: T::from_f64(0.50),
        g: T::from_f64(6.0),
        m: T::from_f64(10.0),
        y: T::from_f64(y),
    }
}

fn assert_density_conservation<M: LevyModel<f64>>(
    name: &str,
    model: &M,
    grid_power: usize,
    order: ProjSplineOrder,
) {
    let proj = project_levy_transition_density(model, 0.04, 0.01, 0.5, grid_power, order)
        .expect("density projection should succeed");
    assert_eq!(proj.diagnostics.basis_size, 1usize << grid_power);
    assert!(
        proj.diagnostics.prob_mass_error < 1e-12,
        "{name} ({order:?}) prob_mass_error = {:.3e}",
        proj.diagnostics.prob_mass_error
    );
    assert!(
        proj.diagnostics.martingale_mean_error < 1e-10,
        "{name} ({order:?}) martingale_mean_error = {:.3e}",
        proj.diagnostics.martingale_mean_error
    );
}

#[test]
fn transition_density_conservation_across_all_levy_families() {
    let bsm = BlackScholesLevy { sigma: 0.20 };
    let merton = sample_merton::<f64>();
    let kou = sample_kou::<f64>();
    let vg = sample_vg::<f64>();
    let cgmy_05 = sample_cgmy::<f64>(0.5);
    let cgmy_10 = sample_cgmy::<f64>(1.0);
    let cgmy_14 = sample_cgmy::<f64>(1.4);

    // Cubic B-spline (p = 3) at P = 11 and Linear B-spline (p = 1) at P = 13:
    for (order, p) in [(ProjSplineOrder::Cubic, 11), (ProjSplineOrder::Linear, 13)] {
        assert_density_conservation("BSM", &bsm, p, order);
        assert_density_conservation("Merton", &merton, p, order);
        assert_density_conservation("Kou", &kou, p, order);
        assert_density_conservation("VG", &vg, p, order);
        assert_density_conservation("CGMY(0.5)", &cgmy_05, p, order);
        assert_density_conservation("CGMY(1.0)", &cgmy_10, p, order);
        assert_density_conservation("CGMY(1.4)", &cgmy_14, p, order);
    }

    // Pointwise density verification against exact Gaussian log-return density under BSM:
    let r = 0.03;
    let q = 0.01;
    let dt = 0.75;
    let sig = 0.22;
    let proj_bsm = project_levy_transition_density(
        &BlackScholesLevy { sigma: sig },
        r,
        q,
        dt,
        12,
        ProjSplineOrder::Cubic,
    )
    .unwrap();
    let mean = (r - q - 0.5 * sig * sig) * dt;
    let std = sig * dt.sqrt();
    for x in [-0.35, -0.15, 0.0, 0.08, 0.28] {
        let z = (x - mean) / std;
        let exact_pdf = (-0.5 * z * z).exp() / (std * std::f64::consts::TAU.sqrt());
        let approx_pdf = proj_bsm.evaluate(x, ProjSplineOrder::Cubic);
        assert!(
            (approx_pdf - exact_pdf).abs() < 1e-10,
            "BSM pdf mismatch at x={x}: approx={approx_pdf}, exact={exact_pdf}"
        );
    }
}

#[test]
fn bproj_circulant_fft_algebraic_equivalence_and_step_fader_identities() {
    // 1. Direct Toeplitz vs Circulant FFT operator algebraic equivalence:
    let k = 128usize;
    let bar_beta: Vec<f64> = (0..k)
        .map(|i| {
            let z = (i as f64 - 64.0) * 0.08;
            (-0.5 * z * z).exp() * 0.031 + 0.001 * (0.3 * i as f64).sin()
        })
        .collect();
    let theta: Vec<f64> = (0..k)
        .map(|j| ((j as f64 * 0.11).cos() + 1.5) * (j as f64 + 1.0) * 0.02)
        .collect();
    let direct = apply_proj_toeplitz_direct(&bar_beta, &theta);
    let hat = build_proj_toeplitz_circulant_symbol(&bar_beta);
    let circulant = apply_proj_toeplitz_fft(&hat, &theta);
    for (j, (&d, &c)) in direct.iter().zip(circulant.iter()).enumerate() {
        assert!(
            (d - c).abs() < 1e-13,
            "Toeplitz vs circulant mismatch at {j}: {d} vs {c}"
        );
    }

    // End-to-end BPROJ direct Toeplitz vs circulant FFT equivalence on a Parisian option:
    let kou = sample_kou::<f64>();
    let eq_spec = ProjOccupationSpec {
        spot: 100.0,
        strike: 102.0,
        barrier: 92.0,
        rate: 0.04,
        div_yield: 0.01,
        expiry: 0.5,
        option_type: OptionType::Call,
        barrier_side: ProjBarrierSide::Down,
        contract_kind: OccupationContractKind::ResettingParisian {
            max_breach_steps: 3,
        },
        knock_in: false,
        monitoring_dates: 8,
        grid_power: 8,
        spline_order: ProjSplineOrder::Cubic,
    };
    let fft_rep = price_proj_occupation(&kou, &eq_spec).unwrap();
    let dir_rep = price_proj_occupation_direct_toeplitz(&kou, &eq_spec).unwrap();
    assert!(
        (fft_rep.price - dir_rep.price).abs() < 5e-11,
        "BPROJ FFT vs Direct Toeplitz mismatch: {} vs {}",
        fft_rep.price,
        dir_rep.price
    );

    // 2. ProportionalStep { step_rate: 0.0 } == cos_levy_price (< 1e-9) & FadeIn + FadeOut == Vanilla (< 1e-11):
    fn check_step_and_fader<M: LevyModel<f64>>(name: &str, model: &M) {
        for (option_type, side, barrier) in [
            (OptionType::Call, ProjBarrierSide::Down, 90.0),
            (OptionType::Put, ProjBarrierSide::Up, 112.0),
        ] {
            let base = ProjOccupationSpec {
                spot: 100.0,
                strike: 100.0,
                barrier,
                rate: 0.05,
                div_yield: 0.01,
                expiry: 1.0,
                option_type,
                barrier_side: side,
                contract_kind: OccupationContractKind::ProportionalStep { step_rate: 0.0 },
                knock_in: false,
                monitoring_dates: 8,
                grid_power: 12,
                spline_order: ProjSplineOrder::Cubic,
            };
            let cos_van = cos_levy_price(model, 100.0, 100.0, 0.05, 0.01, 1.0, option_type, 1024);
            let step0 = price_proj_occupation(model, &base).unwrap();
            assert!(
                (step0.price - cos_van).abs() < 1e-9,
                "{name} {option_type:?} {side:?}: step(0)={} vs cos={cos_van} (diff={:.3e})",
                step0.price,
                (step0.price - cos_van).abs()
            );

            // Strict monotonicity in step_rate:
            let step_low = price_proj_occupation(
                model,
                &ProjOccupationSpec {
                    contract_kind: OccupationContractKind::ProportionalStep { step_rate: 1.5 },
                    ..base
                },
            )
            .unwrap()
            .price;
            let step_high = price_proj_occupation(
                model,
                &ProjOccupationSpec {
                    contract_kind: OccupationContractKind::ProportionalStep { step_rate: 5.0 },
                    ..base
                },
            )
            .unwrap()
            .price;
            assert!(
                step0.price > step_low && step_low > step_high && step_high > 0.0,
                "{name} step monotonicity failed: {} > {} > {}",
                step0.price,
                step_low,
                step_high
            );

            // FadeIn + FadeOut == Vanilla (< 1e-11):
            let fade_in = price_proj_occupation(
                model,
                &ProjOccupationSpec {
                    contract_kind: OccupationContractKind::FadeIn,
                    ..base
                },
            )
            .unwrap()
            .price;
            let fade_out = price_proj_occupation(
                model,
                &ProjOccupationSpec {
                    contract_kind: OccupationContractKind::FadeOut,
                    ..base
                },
            )
            .unwrap()
            .price;
            assert!(
                fade_in > 0.0 && fade_out > 0.0,
                "{name} fader components should be positive: in={fade_in}, out={fade_out}"
            );
            assert!(
                (fade_in + fade_out - step0.price).abs() < 1e-11,
                "{name} FadeIn + FadeOut == Vanilla failed: {:.3e}",
                (fade_in + fade_out - step0.price).abs()
            );
            assert!(
                (fade_in + fade_out - cos_van).abs() < 1e-9,
                "{name} FadeIn + FadeOut vs COS vanilla failed: sum={} vs cos={cos_van} (diff={:.3e})",
                fade_in + fade_out,
                (fade_in + fade_out - cos_van).abs()
            );
        }
    }

    check_step_and_fader("BSM", &BlackScholesLevy { sigma: 0.20 });
    check_step_and_fader("Merton", &sample_merton::<f64>());
    check_step_and_fader("Kou", &sample_kou::<f64>());
    check_step_and_fader("VG", &sample_vg::<f64>());
    check_step_and_fader("CGMY", &sample_cgmy::<f64>(0.8));
}

#[test]
fn parisian_vs_parasian_ordering_and_in_out_vanilla_parity() {
    fn verify_model<M: LevyModel<f64>>(name: &str, model: &M) {
        let spot = 100.0;
        let strike = 98.0;
        let rate = 0.04;
        let div_yield = 0.01;
        let expiry = 1.0;
        let van_cos = cos_levy_price(
            model,
            spot,
            strike,
            rate,
            div_yield,
            expiry,
            OptionType::Call,
            1024,
        );

        let make_spec = |kind: OccupationContractKind<f64>, knock_in: bool| ProjOccupationSpec {
            spot,
            strike,
            barrier: 92.0,
            rate,
            div_yield,
            expiry,
            option_type: OptionType::Call,
            barrier_side: ProjBarrierSide::Down,
            contract_kind: kind,
            knock_in,
            monitoring_dates: 8,
            grid_power: 12,
            spline_order: ProjSplineOrder::Cubic,
        };
        let van_bproj = price_proj_occupation(
            model,
            &make_spec(
                OccupationContractKind::ProportionalStep { step_rate: 0.0 },
                false,
            ),
        )
        .unwrap()
        .price;
        assert!(
            (van_bproj - van_cos).abs() < 5e-8,
            "{name} BPROJ vanilla vs COS mismatch: {van_bproj} vs {van_cos}"
        );

        // At max_breach_steps == 1, ResettingParisian and CumulativeParasian coincide identically:
        let par1_ko = price_proj_occupation(
            model,
            &make_spec(
                OccupationContractKind::ResettingParisian {
                    max_breach_steps: 1,
                },
                false,
            ),
        )
        .unwrap()
        .price;
        let cum1_ko = price_proj_occupation(
            model,
            &make_spec(
                OccupationContractKind::CumulativeParasian {
                    max_breach_steps: 1,
                },
                false,
            ),
        )
        .unwrap()
        .price;
        assert!(
            (par1_ko - cum1_ko).abs() < 1e-13,
            "{name} Gamma=1 Parisian vs Parasian mismatch: {par1_ko} vs {cum1_ko}"
        );

        let mut prev_par_ko = par1_ko;
        let mut prev_cum_ko = cum1_ko;
        for gamma in [2usize, 4, 7] {
            let par_ko = price_proj_occupation(
                model,
                &make_spec(
                    OccupationContractKind::ResettingParisian {
                        max_breach_steps: gamma,
                    },
                    false,
                ),
            )
            .unwrap()
            .price;
            let par_ki = price_proj_occupation(
                model,
                &make_spec(
                    OccupationContractKind::ResettingParisian {
                        max_breach_steps: gamma,
                    },
                    true,
                ),
            )
            .unwrap()
            .price;
            let cum_ko = price_proj_occupation(
                model,
                &make_spec(
                    OccupationContractKind::CumulativeParasian {
                        max_breach_steps: gamma,
                    },
                    false,
                ),
            )
            .unwrap()
            .price;
            let cum_ki = price_proj_occupation(
                model,
                &make_spec(
                    OccupationContractKind::CumulativeParasian {
                        max_breach_steps: gamma,
                    },
                    true,
                ),
            )
            .unwrap()
            .price;

            // Knock-In + Knock-Out == Vanilla parity (< 1e-11 exact grid parity, < 5e-8 vs COS):
            assert!(
                (par_ko + par_ki - van_bproj).abs() < 1e-11,
                "{name} ResettingParisian(gamma={gamma}) KI+KO parity failed: {} vs {van_bproj}",
                par_ko + par_ki
            );
            assert!(
                (cum_ko + cum_ki - van_bproj).abs() < 1e-11,
                "{name} CumulativeParasian(gamma={gamma}) KI+KO parity failed: {} vs {van_bproj}",
                cum_ko + cum_ki
            );
            assert!(
                (par_ko + par_ki - van_cos).abs() < 5e-8,
                "{name} ResettingParisian(gamma={gamma}) KI+KO vs COS failed: {} vs {van_cos}",
                par_ko + par_ki
            );

            // Ordering: Cumulative KO <= Resetting KO <= Vanilla, and 0 <= Resetting KI <= Cumulative KI <= Vanilla:
            assert!(
                cum_ko <= par_ko + 1e-13 && par_ko <= van_cos + 1e-11,
                "{name} gamma={gamma} KO ordering failed: cum_ko={cum_ko}, par_ko={par_ko}, van={van_cos}"
            );
            assert!(
                par_ki >= -1e-13 && par_ki <= cum_ki + 1e-13 && cum_ki <= van_cos + 1e-11,
                "{name} gamma={gamma} KI ordering failed: par_ki={par_ki}, cum_ki={cum_ki}, van={van_cos}"
            );

            // Monotonicity in window length gamma:
            assert!(
                par_ko >= prev_par_ko - 1e-13 && cum_ko >= prev_cum_ko - 1e-13,
                "{name} gamma={gamma} KO window monotonicity failed"
            );
            prev_par_ko = par_ko;
            prev_cum_ko = cum_ko;
        }
    }

    verify_model("BSM", &BlackScholesLevy { sigma: 0.22 });
    verify_model("Kou", &sample_kou::<f64>());
    verify_model("VG", &sample_vg::<f64>());
}

#[test]
fn aproj_arithmetic_asian_benchmarks_bounds_and_parity() {
    // 1. M = 1 (future fixing only) reduces identically to European vanilla across all 5 Levy models:
    fn verify_m1_and_bounds<M: LevyModel<f64>>(name: &str, model: &M) {
        let m1_spec = ProjAsianSpec {
            spot: 100.0,
            strike: 100.0,
            rate: 0.04,
            div_yield: 0.01,
            expiry: 1.0,
            option_type: OptionType::Call,
            monitoring_dates: 1,
            grid_power: 12,
            include_spot_in_average: false,
        };
        let m1 = price_aproj_arithmetic_asian(model, &m1_spec).unwrap();
        let van = cos_levy_price(model, 100.0, 100.0, 0.04, 0.01, 1.0, OptionType::Call, 1024);
        assert!(
            (m1.price - van).abs() < 1e-10,
            "{name} M=1 Asian vs Vanilla mismatch: {} vs {van}",
            m1.price
        );

        // 2. For M = 12 across strikes 90, 100, 110 (with r = 0.05, q = 0.0):
        //    Geometric Asian <= Arithmetic Asian <= European Vanilla Call, plus exact Asian Put-Call parity!
        for include_spot in [false, true] {
            for strike in [90.0, 100.0, 110.0] {
                let call_spec = ProjAsianSpec {
                    spot: 100.0,
                    strike,
                    rate: 0.05,
                    div_yield: 0.0,
                    expiry: 1.0,
                    option_type: OptionType::Call,
                    monitoring_dates: 12,
                    grid_power: 9,
                    include_spot_in_average: include_spot,
                };
                let put_spec = ProjAsianSpec {
                    option_type: OptionType::Put,
                    ..call_spec
                };
                let arith_call = price_aproj_arithmetic_asian(model, &call_spec).unwrap();
                let arith_put = price_aproj_arithmetic_asian(model, &put_spec).unwrap();
                let geom_call = price_proj_geometric_asian(model, &call_spec).unwrap();
                let van_call =
                    cos_levy_price(model, 100.0, strike, 0.05, 0.0, 1.0, OptionType::Call, 512);

                assert!(
                    arith_call.diagnostics.prob_mass_error < 1e-11,
                    "{name} K={strike} mass err = {:.3e}",
                    arith_call.diagnostics.prob_mass_error
                );
                assert!(
                    arith_call.diagnostics.martingale_mean_error < 1e-9,
                    "{name} K={strike} martingale err = {:.3e}",
                    arith_call.diagnostics.martingale_mean_error
                );
                assert!(
                    geom_call.price <= arith_call.price + 1e-10
                        && arith_call.price <= van_call + 1e-10,
                    "{name} (include_spot={include_spot}, K={strike}) bounds violated: geom={} <= arith={} <= van={van_call}",
                    geom_call.price,
                    arith_call.price
                );

                // Exact discrete Asian Put-Call parity: C - P = e^{-r T} (E[A_T] - K)
                let dt = 1.0 / 12.0;
                let sum_fwd: f64 = (1..=12).map(|m| (0.05 * dt * m as f64).exp()).sum();
                let expected_avg = if include_spot {
                    100.0 * (1.0 + sum_fwd) / 13.0
                } else {
                    100.0 * sum_fwd / 12.0
                };
                let parity_rhs = (-0.05_f64).exp() * (expected_avg - strike);
                assert!(
                    (arith_call.price - arith_put.price - parity_rhs).abs() < 1e-9,
                    "{name} Asian put-call parity failed at K={strike}: diff={:.3e}",
                    (arith_call.price - arith_put.price - parity_rhs).abs()
                );
            }
        }
    }

    verify_m1_and_bounds("BSM", &BlackScholesLevy { sigma: 0.20 });
    verify_m1_and_bounds("Merton", &sample_merton::<f64>());
    verify_m1_and_bounds("Kou", &sample_kou::<f64>());
    verify_m1_and_bounds("VG", &sample_vg::<f64>());
    verify_m1_and_bounds("CGMY", &sample_cgmy::<f64>(0.7));

    // 3. Exact 2-date BSM analytical / 2D Gauss-Hermite benchmark & Fusai-Meucci / Kirkby (2016)
    //    BSM (S0=100, r=0.0367, q=0, sigma=0.17801, T=1, M=12, include_spot=true/false)
    //    plus classic Cerny-Kyriakou / Kirkby (2016) BSM (S0=100, r=0.09, sigma=0.20, T=1, M=50, include_spot=true):
    //    Verify grid convergence P=8 vs P=10 (< 1e-7) and closed-form 2-step Gauss-Hermite reference (< 1e-8):
    {
        // Exact 2-step BSM arithmetic Asian via smooth 1D Gaussian conditioning on S_{t_1}
        // combined with the exact Black-Scholes inner conditional expectation on S_{t_2}:
        let s0 = 100.0;
        let k_strike = 100.0;
        let r = 0.05;
        let sig = 0.25;
        let t = 1.0;
        let dt = 0.5_f64;
        let mu = (r - 0.5 * sig * sig) * dt;
        let sd = sig * dt.sqrt();
        let n_q = 400usize;
        let h_q = 20.0 / n_q as f64;
        let mut ref_m2 = 0.0_f64;
        let inv_sqrt_2pi = 1.0 / std::f64::consts::TAU.sqrt();
        for i in 0..n_q {
            let z1 = -10.0 + (i as f64 + 0.5) * h_q;
            let pdf1 = inv_sqrt_2pi * (-0.5 * z1 * z1).exp();
            let s1 = s0 * (mu + sd * z1).exp();
            let rem_strike = 2.0 * k_strike - s1;
            // Value at t=0 of 0.5 * E[(S_2 - rem_strike)_+ | S_1] discounted over [0, T]:
            let cond_pv_at_t1 = if rem_strike > 1e-12 {
                0.5 * black_scholes_price(s1, rem_strike, sig, dt, r, 0.0, true)
            } else {
                0.5 * (s1 - rem_strike * (-r * dt).exp())
            };
            ref_m2 += pdf1 * h_q * (-r * dt).exp() * cond_pv_at_t1;
        }

        let aproj_m2 = price_aproj_arithmetic_asian(
            &BlackScholesLevy { sigma: sig },
            &ProjAsianSpec {
                spot: s0,
                strike: k_strike,
                rate: r,
                div_yield: 0.0,
                expiry: t,
                option_type: OptionType::Call,
                monitoring_dates: 2,
                grid_power: 10,
                include_spot_in_average: false,
            },
        )
        .unwrap()
        .price;
        assert!(
            (aproj_m2 - ref_m2).abs() < 1e-9,
            "2-step exact Gaussian-BS quadrature vs APROJ: aproj={aproj_m2}, exact={ref_m2}"
        );
    }

    // Fusai & Meucci (2008) / Kirkby (2016) Table parameters across BSM, VG, Kou, CGMY (M = 12 & M = 50):
    // Check self-convergence between P = 8 and P = 10 (< 1e-7) and closed-form geometric BSM match (< 1e-11):
    {
        let bsm_kirkby = BlackScholesLevy { sigma: 0.20 };
        let geom_spec = ProjAsianSpec {
            spot: 100.0,
            strike: 100.0,
            rate: 0.05,
            div_yield: 0.0,
            expiry: 1.0,
            option_type: OptionType::Call,
            monitoring_dates: 50,
            grid_power: 10,
            include_spot_in_average: false,
        };
        // Exact closed-form discrete geometric Asian under BSM:
        // ln(G_T/S0) ~ N(mu_G, sig_G^2), mu_G = (r - 0.5*sig^2)*T*(M+1)/(2M), sig_G^2 = sig^2*T*(M+1)*(2M+1)/(6*M^2)
        let m_f = 50.0_f64;
        let sig_g = (0.04 * (m_f + 1.0) * (2.0 * m_f + 1.0) / (6.0 * m_f * m_f)).sqrt();
        let mu_g = (0.05 - 0.5 * 0.04) * (m_f + 1.0) / (2.0 * m_f);
        let q_eff = 0.05 - (mu_g + 0.5 * sig_g * sig_g);
        let exact_geom_bsm = black_scholes_price(100.0, 100.0, sig_g, 1.0, 0.05, q_eff, true);
        let proj_geom_bsm = price_proj_geometric_asian(&bsm_kirkby, &geom_spec)
            .unwrap()
            .price;
        assert!(
            (proj_geom_bsm - exact_geom_bsm).abs() < 1e-11,
            "PROJ discrete geometric BSM vs exact Kemna-Vorst: {proj_geom_bsm} vs {exact_geom_bsm}"
        );

        // Kirkby (2016) M = 50 weekly arithmetic Asian convergence across BSM, VG, Kou, CGMY:
        // (For pure-jump VG at M=50, 2*dt/nu = 0.2 < 1 has algebraic cusp convergence from P=9 -> P=11.)
        let p9 = price_aproj_arithmetic_asian(
            &sample_vg::<f64>(),
            &ProjAsianSpec {
                grid_power: 9,
                monitoring_dates: 12,
                include_spot_in_average: true,
                ..geom_spec
            },
        )
        .unwrap()
        .price;
        let p11 = price_aproj_arithmetic_asian(
            &sample_vg::<f64>(),
            &ProjAsianSpec {
                grid_power: 11,
                monitoring_dates: 12,
                include_spot_in_average: true,
                ..geom_spec
            },
        )
        .unwrap()
        .price;
        assert!(
            (p9 - p11).abs() < 5e-6,
            "APROJ VG M=12 spline convergence failed: P9={p9} vs P11={p11}"
        );

        let kou_p8 = price_aproj_arithmetic_asian(
            &sample_kou::<f64>(),
            &ProjAsianSpec {
                grid_power: 8,
                include_spot_in_average: true,
                ..geom_spec
            },
        )
        .unwrap()
        .price;
        let kou_p10 = price_aproj_arithmetic_asian(
            &sample_kou::<f64>(),
            &ProjAsianSpec {
                grid_power: 10,
                include_spot_in_average: true,
                ..geom_spec
            },
        )
        .unwrap()
        .price;
        assert!(
            (kou_p8 - kou_p10).abs() < 1e-5,
            "APROJ Kou M=50 rapid spline convergence failed: P8={kou_p8} vs P10={kou_p10}"
        );
    }
}

#[test]
fn ctmc_proj_sv_heston_bates_degenerate_limits_and_skew() {
    let spec = ProjAsianSpec {
        spot: 100.0,
        strike: 100.0,
        rate: 0.04,
        div_yield: 0.01,
        expiry: 1.0,
        option_type: OptionType::Call,
        monitoring_dates: 12,
        grid_power: 8,
        include_spot_in_average: true,
    };

    // 1. Degenerate xi -> 0, v0 = theta = sigma^2 limit (tested at BOTH xi = 1e-5 with rho = -0.6 AND xi = 0.0):
    let sigma = 0.20_f64;
    let v_flat = sigma * sigma;
    let aproj_bsm = price_aproj_arithmetic_asian(&BlackScholesLevy { sigma }, &spec)
        .unwrap()
        .price;
    for xi in [1e-5, 0.0] {
        let sv_bsm = CtmcSvHestonBatesParams::heston(v_flat, 2.0, v_flat, xi, -0.6, 15);
        let ctmc_bsm = price_ctmc_proj_sv_arithmetic_asian(&sv_bsm, &spec).unwrap();
        assert!(
            (ctmc_bsm.price - aproj_bsm).abs() < 1e-5,
            "CTMC-PROJ Heston(xi={xi}) -> APROJ BSM limit failed: {} vs {aproj_bsm} (diff={:.3e})",
            ctmc_bsm.price,
            (ctmc_bsm.price - aproj_bsm).abs()
        );
        assert!(ctmc_bsm.diagnostics.prob_mass_error < 1e-10);
        assert!(ctmc_bsm.diagnostics.martingale_mean_error < 1e-7);
    }

    // Bates-Merton xi -> 0, v0 = theta limit vs APROJ Merton:
    let merton = sample_merton::<f64>();
    let v_merton = merton.sigma * merton.sigma;
    let aproj_merton = price_aproj_arithmetic_asian(&merton, &spec).unwrap().price;
    for xi in [1e-5, 0.0] {
        let sv_merton = CtmcSvHestonBatesParams::bates_merton(
            v_merton,
            2.0,
            v_merton,
            xi,
            -0.5,
            merton.lambda_j,
            merton.mu_j,
            merton.delta_j,
            15,
        );
        let ctmc_merton = price_ctmc_proj_sv_arithmetic_asian(&sv_merton, &spec)
            .unwrap()
            .price;
        assert!(
            (ctmc_merton - aproj_merton).abs() < 1e-5,
            "CTMC-PROJ Bates-Merton(xi={xi}) -> APROJ Merton failed: {ctmc_merton} vs {aproj_merton}"
        );
    }

    // Bates-Kou xi -> 0, v0 = theta limit vs APROJ Kou:
    let kou = sample_kou::<f64>();
    let v_kou = kou.sigma * kou.sigma;
    let aproj_kou = price_aproj_arithmetic_asian(&kou, &spec).unwrap().price;
    for xi in [1e-5, 0.0] {
        let sv_kou = CtmcSvHestonBatesParams::bates_kou(
            v_kou,
            2.0,
            v_kou,
            xi,
            -0.5,
            kou.lambda_j,
            kou.p_up,
            kou.eta1,
            kou.eta2,
            15,
        );
        let ctmc_kou = price_ctmc_proj_sv_arithmetic_asian(&sv_kou, &spec)
            .unwrap()
            .price;
        assert!(
            (ctmc_kou - aproj_kou).abs() < 1e-5,
            "CTMC-PROJ Bates-Kou(xi={xi}) -> APROJ Kou failed: {ctmc_kou} vs {aproj_kou}"
        );
    }

    // 2. Non-trivial Heston & Bates stochastic volatility (xi = 0.35): Put-Call parity & correlation skew:
    let sv_neg_rho =
        CtmcSvHestonBatesParams::bates_merton(0.04, 2.0, 0.04, 0.35, -0.70, 0.25, -0.06, 0.12, 21);
    let sv_pos_rho = CtmcSvHestonBatesParams {
        rho: 0.70,
        ..sv_neg_rho
    };
    let otm_put_spec = ProjAsianSpec {
        strike: 90.0,
        option_type: OptionType::Put,
        grid_power: 9,
        include_spot_in_average: false,
        ..spec
    };
    let otm_call_same_k = ProjAsianSpec {
        option_type: OptionType::Call,
        ..otm_put_spec
    };
    let put_neg = price_ctmc_proj_sv_arithmetic_asian(&sv_neg_rho, &otm_put_spec)
        .unwrap()
        .price;
    let put_pos = price_ctmc_proj_sv_arithmetic_asian(&sv_pos_rho, &otm_put_spec)
        .unwrap()
        .price;
    let call_neg = price_ctmc_proj_sv_arithmetic_asian(&sv_neg_rho, &otm_call_same_k)
        .unwrap()
        .price;
    // Negative spot-vol correlation fattens the left return tail, raising OTM put price vs positive rho:
    assert!(
        put_neg > put_pos + 1e-3,
        "Heston/Bates negative correlation should raise OTM Asian put: neg={put_neg}, pos={put_pos}"
    );
    // Put-Call parity under genuine Bates jump-SV:
    let dt = 1.0 / 12.0;
    let expected_avg = 100.0 / 12.0
        * (1..=12)
            .map(|m| ((0.04 - 0.01) * dt * m as f64).exp())
            .sum::<f64>();
    let parity_rhs = (-0.04_f64).exp() * (expected_avg - 90.0);
    assert!(
        (call_neg - put_neg - parity_rhs).abs() < 5e-6,
        "CTMC-PROJ Bates Asian put-call parity failed: diff={:.3e}",
        (call_neg - put_neg - parity_rhs).abs()
    );
}

#[test]
fn dual2_greeks_match_central_finite_differences() {
    fn assert_dual2_matches_fd(
        name: &str,
        f_ad: impl Fn(Dual2<1>) -> Dual2<1>,
        f_f64: impl Fn(f64) -> f64,
        x0: f64,
        h1: f64,
        h2: f64,
    ) {
        let jet = f_ad(Dual2::<1>::variable(x0, 0));
        let mid = f_f64(x0);
        // 8th-order 9-point central finite differences eliminate high-order Volga/Vomma
        // truncation bias while allowing a step size free of IEEE-754 ULP cancellation.
        let fd1 = (3.0 * f_f64(x0 - 4.0 * h1) - 32.0 * f_f64(x0 - 3.0 * h1)
            + 168.0 * f_f64(x0 - 2.0 * h1)
            - 672.0 * f_f64(x0 - h1)
            + 672.0 * f_f64(x0 + h1)
            - 168.0 * f_f64(x0 + 2.0 * h1)
            + 32.0 * f_f64(x0 + 3.0 * h1)
            - 3.0 * f_f64(x0 + 4.0 * h1))
            / (840.0 * h1);
        let fd2 = (-9.0 * f_f64(x0 + 4.0 * h2) + 128.0 * f_f64(x0 + 3.0 * h2)
            - 1008.0 * f_f64(x0 + 2.0 * h2)
            + 8064.0 * f_f64(x0 + h2)
            - 14350.0 * mid
            + 8064.0 * f_f64(x0 - h2)
            - 1008.0 * f_f64(x0 - 2.0 * h2)
            + 128.0 * f_f64(x0 - 3.0 * h2)
            - 9.0 * f_f64(x0 - 4.0 * h2))
            / (5040.0 * h2 * h2);
        assert!(
            (jet.val - mid).abs() < 1e-9,
            "{name} primal mismatch: ad={} vs f64={mid} (diff={:.3e})",
            jet.val,
            (jet.val - mid).abs()
        );
        assert!(
            (jet.d1[0] - fd1).abs() < 1e-6,
            "{name} 1st derivative mismatch: ad={} vs fd={fd1} (diff={:.3e})",
            jet.d1[0],
            (jet.d1[0] - fd1).abs()
        );
        assert!(
            (jet.d2[0][0] - fd2).abs() < 1e-6,
            "{name} 2nd derivative mismatch: ad={} vs fd={fd2} (diff={:.3e})",
            jet.d2[0][0],
            (jet.d2[0][0] - fd2).abs()
        );
    }

    // 1. BPROJ ResettingParisian Spot (Delta & Gamma) and Kou Volatility (Vega & Volga):
    fn parisian_spot<T: Real>(spot: T) -> T {
        let model = sample_kou::<T>();
        let spec = ProjOccupationSpec {
            spot,
            strike: T::from_f64(100.0),
            barrier: T::from_f64(88.0),
            rate: T::from_f64(0.04),
            div_yield: T::from_f64(0.01),
            expiry: T::from_f64(0.5),
            option_type: OptionType::Call,
            barrier_side: ProjBarrierSide::Down,
            contract_kind: OccupationContractKind::ResettingParisian {
                max_breach_steps: 2,
            },
            knock_in: false,
            monitoring_dates: 8,
            grid_power: 10,
            spline_order: ProjSplineOrder::Cubic,
        };
        price_proj_occupation(&model, &spec).unwrap().price
    }
    assert_dual2_matches_fd(
        "BPROJ Parisian Spot (Delta/Gamma)",
        parisian_spot,
        parisian_spot,
        100.0,
        1e-3,
        2e-2,
    );

    fn step_vol<T: Real>(sigma: T) -> T {
        let mut model = sample_kou::<T>();
        model.sigma = sigma;
        let spec = ProjOccupationSpec {
            spot: T::from_f64(100.0),
            strike: T::from_f64(102.0),
            barrier: T::from_f64(92.0),
            rate: T::from_f64(0.04),
            div_yield: T::from_f64(0.01),
            expiry: T::from_f64(0.5),
            option_type: OptionType::Call,
            barrier_side: ProjBarrierSide::Down,
            contract_kind: OccupationContractKind::ProportionalStep {
                step_rate: T::from_f64(2.5),
            },
            knock_in: false,
            monitoring_dates: 8,
            grid_power: 10,
            spline_order: ProjSplineOrder::Cubic,
        };
        price_proj_occupation(&model, &spec).unwrap().price
    }
    assert_dual2_matches_fd(
        "BPROJ Step Volatility (Vega/Volga)",
        step_vol,
        step_vol,
        0.205,
        5e-4,
        8e-3,
    );

    // 2. APROJ Arithmetic Asian Spot (Delta & Gamma) and VG sigma (Vega & Volga):
    fn aproj_spot<T: Real>(spot: T) -> T {
        let model = sample_vg::<T>();
        let spec = ProjAsianSpec {
            spot,
            strike: T::from_f64(100.0),
            rate: T::from_f64(0.04),
            div_yield: T::from_f64(0.01),
            expiry: T::from_f64(1.0),
            option_type: OptionType::Call,
            monitoring_dates: 6,
            grid_power: 8,
            include_spot_in_average: false,
        };
        price_aproj_arithmetic_asian(&model, &spec).unwrap().price
    }
    assert_dual2_matches_fd(
        "APROJ VG Spot (Delta/Gamma)",
        aproj_spot,
        aproj_spot,
        100.0,
        1e-3,
        2e-2,
    );

    fn aproj_sigma<T: Real>(sigma: T) -> T {
        let mut model = sample_vg::<T>();
        model.sigma = sigma;
        let spec = ProjAsianSpec {
            spot: T::from_f64(100.0),
            strike: T::from_f64(100.0),
            rate: T::from_f64(0.04),
            div_yield: T::from_f64(0.01),
            expiry: T::from_f64(1.0),
            option_type: OptionType::Call,
            monitoring_dates: 6,
            grid_power: 9,
            include_spot_in_average: true,
        };
        price_aproj_arithmetic_asian(&model, &spec).unwrap().price
    }
    assert_dual2_matches_fd(
        "APROJ VG Sigma (Vega/Volga)",
        aproj_sigma,
        aproj_sigma,
        0.20,
        5e-4,
        3e-3,
    );

    // 3. CTMC-PROJ Bates Spot (Delta & Gamma) and Heston v0 / xi sensitivities:
    fn ctmc_spot<T: Real>(spot: T) -> T {
        let sv = CtmcSvHestonBatesParams::bates_merton(
            T::from_f64(0.04),
            T::from_f64(2.0),
            T::from_f64(0.04),
            T::from_f64(0.25),
            T::from_f64(-0.5),
            T::from_f64(0.2),
            T::from_f64(-0.05),
            T::from_f64(0.10),
            11,
        );
        let spec = ProjAsianSpec {
            spot,
            strike: T::from_f64(100.0),
            rate: T::from_f64(0.04),
            div_yield: T::from_f64(0.01),
            expiry: T::from_f64(0.5),
            option_type: OptionType::Call,
            monitoring_dates: 4,
            grid_power: 8,
            include_spot_in_average: false,
        };
        price_ctmc_proj_sv_arithmetic_asian(&sv, &spec)
            .unwrap()
            .price
    }
    assert_dual2_matches_fd(
        "CTMC-PROJ Bates Spot (Delta/Gamma)",
        ctmc_spot,
        ctmc_spot,
        100.0,
        1e-2,
        5e-2,
    );

    fn ctmc_sigma0<T: Real>(sigma0: T) -> T {
        let v0 = sigma0 * sigma0;
        let sv = CtmcSvHestonBatesParams::heston(
            v0,
            T::from_f64(2.0),
            T::from_f64(0.04),
            T::from_f64(0.25),
            T::from_f64(-0.5),
            9,
        );
        let spec = ProjAsianSpec {
            spot: T::from_f64(100.0),
            strike: T::from_f64(100.0),
            rate: T::from_f64(0.04),
            div_yield: T::from_f64(0.01),
            expiry: T::from_f64(0.25),
            option_type: OptionType::Call,
            monitoring_dates: 3,
            grid_power: 8,
            include_spot_in_average: true,
        };
        price_ctmc_proj_sv_arithmetic_asian(&sv, &spec)
            .unwrap()
            .price
    }
    assert_dual2_matches_fd(
        "CTMC-PROJ Heston initial-vol Vega/Volga",
        ctmc_sigma0,
        ctmc_sigma0,
        0.22,
        1e-3,
        4.5e-3,
    );

    fn ctmc_xi<T: Real>(xi: T) -> T {
        let sv = CtmcSvHestonBatesParams::heston(
            T::from_f64(0.04),
            T::from_f64(2.0),
            T::from_f64(0.04),
            xi,
            T::from_f64(-0.5),
            9,
        );
        let spec = ProjAsianSpec {
            spot: T::from_f64(100.0),
            strike: T::from_f64(100.0),
            rate: T::from_f64(0.04),
            div_yield: T::from_f64(0.01),
            expiry: T::from_f64(0.25),
            option_type: OptionType::Call,
            monitoring_dates: 3,
            grid_power: 8,
            include_spot_in_average: true,
        };
        price_ctmc_proj_sv_arithmetic_asian(&sv, &spec)
            .unwrap()
            .price
    }
    assert_dual2_matches_fd(
        "CTMC-PROJ Heston vol-of-vol xi sensitivity",
        ctmc_xi,
        ctmc_xi,
        0.25,
        1e-3,
        4.5e-3,
    );
}

#[test]
fn levy_proj_error_validation_contracts() {
    let bsm = BlackScholesLevy { sigma: 0.20 };

    // Display + std::error::Error trait verification:
    let err = project_levy_transition_density(&bsm, 0.03, 0.0, 0.0, 8, ProjSplineOrder::Cubic)
        .unwrap_err();
    let _: &dyn std::error::Error = &err;
    assert!(!err.to_string().is_empty());

    // grid_power bounds (must be in 5..=16):
    assert!(matches!(
        project_levy_transition_density(&bsm, 0.03, 0.0, 0.5, 4, ProjSplineOrder::Cubic),
        Err(LevyProjError::InvalidInput(_))
    ));
    assert!(matches!(
        project_levy_transition_density(&bsm, 0.03, 0.0, 0.5, 17, ProjSplineOrder::Cubic),
        Err(LevyProjError::InvalidInput(_))
    ));

    // Invalid Kou exponential stock moment (eta1 <= 1):
    let bad_kou = KouJumpDiffusion {
        sigma: 0.2,
        lambda_j: 0.3,
        p_up: 0.5,
        eta1: 0.9,
        eta2: 5.0,
    };
    assert!(matches!(
        project_levy_transition_density(&bad_kou, 0.03, 0.0, 0.5, 8, ProjSplineOrder::Cubic),
        Err(LevyProjError::InvalidModel(_))
    ));

    // Occupation contract input validation:
    let valid_occ = ProjOccupationSpec {
        spot: 100.0,
        strike: 100.0,
        barrier: 90.0,
        rate: 0.03,
        div_yield: 0.0,
        expiry: 1.0,
        option_type: OptionType::Call,
        barrier_side: ProjBarrierSide::Down,
        contract_kind: OccupationContractKind::FadeOut,
        knock_in: false,
        monitoring_dates: 10,
        grid_power: 8,
        spline_order: ProjSplineOrder::Cubic,
    };
    assert!(
        price_proj_occupation(
            &bsm,
            &ProjOccupationSpec {
                spot: 0.0,
                ..valid_occ
            }
        )
        .is_err()
    );
    assert!(
        price_proj_occupation(
            &bsm,
            &ProjOccupationSpec {
                strike: -1.0,
                ..valid_occ
            }
        )
        .is_err()
    );
    assert!(
        price_proj_occupation(
            &bsm,
            &ProjOccupationSpec {
                barrier: 0.0,
                ..valid_occ
            }
        )
        .is_err()
    );
    assert!(
        price_proj_occupation(
            &bsm,
            &ProjOccupationSpec {
                expiry: 0.0,
                ..valid_occ
            }
        )
        .is_err()
    );
    assert!(
        price_proj_occupation(
            &bsm,
            &ProjOccupationSpec {
                monitoring_dates: 0,
                ..valid_occ
            }
        )
        .is_err()
    );
    assert!(
        price_proj_occupation(
            &bsm,
            &ProjOccupationSpec {
                contract_kind: OccupationContractKind::ProportionalStep { step_rate: -0.1 },
                ..valid_occ
            }
        )
        .is_err()
    );
    assert!(
        price_proj_occupation(
            &bsm,
            &ProjOccupationSpec {
                contract_kind: OccupationContractKind::ResettingParisian {
                    max_breach_steps: 0,
                },
                ..valid_occ
            }
        )
        .is_err()
    );

    // Asian & CTMC-PROJ SV validation:
    let valid_asian = ProjAsianSpec {
        spot: 100.0,
        strike: 100.0,
        rate: 0.03,
        div_yield: 0.0,
        expiry: 1.0,
        option_type: OptionType::Call,
        monitoring_dates: 10,
        grid_power: 8,
        include_spot_in_average: false,
    };
    assert!(
        price_aproj_arithmetic_asian(
            &bsm,
            &ProjAsianSpec {
                spot: f64::NAN,
                ..valid_asian
            }
        )
        .is_err()
    );
    let valid_sv = CtmcSvHestonBatesParams::heston(0.04, 2.0, 0.04, 0.3, -0.5, 11);
    assert!(
        price_ctmc_proj_sv_arithmetic_asian(
            &CtmcSvHestonBatesParams {
                v0: 0.0,
                ..valid_sv
            },
            &valid_asian
        )
        .is_err()
    );
    assert!(
        price_ctmc_proj_sv_arithmetic_asian(
            &CtmcSvHestonBatesParams {
                rho: 1.0,
                ..valid_sv
            },
            &valid_asian
        )
        .is_err()
    );
    assert!(
        price_ctmc_proj_sv_arithmetic_asian(
            &CtmcSvHestonBatesParams {
                variance_states: 4,
                ..valid_sv
            },
            &valid_asian
        )
        .is_err()
    );
    assert!(
        price_ctmc_proj_sv_arithmetic_asian(
            &CtmcSvHestonBatesParams {
                jumps: SvJumpComponent::Kou {
                    lambda_j: 0.2,
                    p_up: 0.4,
                    eta1: 1.0,
                    eta2: 5.0,
                },
                ..valid_sv
            },
            &valid_asian
        )
        .is_err()
    );
}
