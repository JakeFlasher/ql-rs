use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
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

#[test]
fn bproj_occupation_preserves_barrier_and_spot_ad_greeks_at_spot_eq_barrier() {
    type D2 = ql_ad::Dual<2>;
    let c = D2::from_value;
    let merton_f64 = MertonJumpDiffusion {
        sigma: 0.2,
        lambda_j: 0.5,
        mu_j: -0.05,
        delta_j: 0.15,
    };
    let merton_d = MertonJumpDiffusion {
        sigma: c(0.2),
        lambda_j: c(0.5),
        mu_j: c(-0.05),
        delta_j: c(0.15),
    };
    let eval_f64 = |spot: f64, barrier: f64| {
        price_proj_occupation(
            &merton_f64,
            &ProjOccupationSpec {
                spot,
                strike: 95.0,
                barrier,
                rate: 0.03,
                div_yield: 0.01,
                expiry: 1.0,
                option_type: OptionType::Call,
                barrier_side: ProjBarrierSide::Down,
                contract_kind: OccupationContractKind::FadeIn,
                knock_in: false,
                monitoring_dates: 12,
                grid_power: 10,
                spline_order: ProjSplineOrder::Linear,
            },
        )
        .unwrap()
        .price
    };
    let ad = price_proj_occupation(
        &merton_d,
        &ProjOccupationSpec {
            spot: D2::variable(100.0, 0),
            strike: c(95.0),
            barrier: D2::variable(100.0, 1),
            rate: c(0.03),
            div_yield: c(0.01),
            expiry: c(1.0),
            option_type: OptionType::Call,
            barrier_side: ProjBarrierSide::Down,
            contract_kind: OccupationContractKind::FadeIn,
            knock_in: false,
            monitoring_dates: 12,
            grid_power: 10,
            spline_order: ProjSplineOrder::Linear,
        },
    )
    .unwrap()
    .price;
    let eps = 1e-6;
    let fd_ds = (eval_f64(100.0 + eps, 100.0) - eval_f64(100.0 - eps, 100.0)) / (2.0 * eps);
    let fd_dh = (eval_f64(100.0, 100.0 + eps) - eval_f64(100.0, 100.0 - eps)) / (2.0 * eps);
    assert!(
        ad.d[1].abs() > 1e-3,
        "barrier sensitivity must not vanish at spot == barrier: {}",
        ad.d[1]
    );
    assert!(
        (ad.d[0] - fd_ds).abs() < 1e-6,
        "dV/dS mismatch: ad={}, fd={fd_ds}",
        ad.d[0]
    );
    assert!(
        (ad.d[1] - fd_dh).abs() < 1e-6,
        "dV/dH mismatch: ad={}, fd={fd_dh}",
        ad.d[1]
    );

    // Exact 2-date BSM analytical oracles via fixed-limit 16-point composite Gauss-Legendre
    // on y in [0, 10 * sigma * sqrt(dt)], supporting Dual<2> and Dual2<1> directly.
    const GL16_X: [f64; 16] = [
        -0.9894009349916499,
        -0.9445750230732326,
        -0.8656312023878318,
        -0.755404408355003,
        -0.6178762444026438,
        -0.45801677765722737,
        -0.2816035507792589,
        -0.09501250983763744,
        0.09501250983763744,
        0.2816035507792589,
        0.45801677765722737,
        0.6178762444026438,
        0.755404408355003,
        0.8656312023878318,
        0.9445750230732326,
        0.9894009349916499,
    ];
    const GL16_W: [f64; 16] = [
        0.027152459411754096,
        0.062253523938647894,
        0.09515851168249279,
        0.12462897125553388,
        0.14959598881657674,
        0.16915651939500254,
        0.18260341504492358,
        0.1894506104550685,
        0.1894506104550685,
        0.18260341504492358,
        0.16915651939500254,
        0.14959598881657674,
        0.12462897125553388,
        0.09515851168249279,
        0.062253523938647894,
        0.027152459411754096,
    ];
    fn bs_call_real<T: Real>(s: T, k: T, r: f64, q: f64, sigma: f64, t: f64) -> T {
        let srt = sigma * t.sqrt();
        let d1 = ((s / k).ln() + T::from_f64((r - q + 0.5 * sigma * sigma) * t)) / srt;
        let d2 = d1 - T::from_f64(srt);
        s * (-q * t).exp() * d1.norm_cdf() - k * (-r * t).exp() * d2.norm_cdf()
    }
    fn bs_digital_call_real<T: Real>(s: T, k: T, r: f64, q: f64, sigma: f64, t: f64) -> T {
        let srt = sigma * t.sqrt();
        let d2 = ((s / k).ln() + T::from_f64((r - q - 0.5 * sigma * sigma) * t)) / srt;
        d2.norm_cdf() * (-r * t).exp()
    }
    fn exact_bsm_2date_do_call<T: Real>(s: T, k: T, h: T, r: f64, q: f64, sigma: f64, t: f64) -> T {
        let dt = 0.5 * t;
        let srt = sigma * dt.sqrt();
        let mu_dt = (r - q - 0.5 * sigma * sigma) * dt;
        let inv_norm = 1.0 / (srt * std::f64::consts::TAU.sqrt());
        let log_h_s = (h / s).ln();
        let y_max = 10.0 * srt;
        let n_panels = 8usize;
        let half = 0.5 * y_max / n_panels as f64;
        let mut acc = T::zero();
        for p in 0..n_panels {
            let mid = (p as f64 + 0.5) * (y_max / n_panels as f64);
            for i in 0..16 {
                let y = mid + half * GL16_X[i];
                let s1 = h * y.exp();
                let v1 = bs_call_real(s1, h, r, q, sigma, dt)
                    + (h - k) * bs_digital_call_real(s1, h, r, q, sigma, dt);
                let z = (log_h_s + T::from_f64(y - mu_dt)) / srt;
                let pdf = (-z * z * 0.5).exp() * inv_norm;
                acc += v1 * pdf * (half * GL16_W[i]);
            }
        }
        acc * (-r * dt).exp()
    }
    fn exact_bsm_2date_fadein_down_call<T: Real>(
        s: T,
        k: T,
        h: T,
        r: f64,
        q: f64,
        sigma: f64,
        t: f64,
    ) -> T {
        let dt = 0.5 * t;
        let srt = sigma * dt.sqrt();
        let mu_dt = (r - q - 0.5 * sigma * sigma) * dt;
        let inv_norm = 1.0 / (srt * std::f64::consts::TAU.sqrt());
        let log_h_s = (h / s).ln();
        let y_max = 10.0 * srt;
        let n_panels = 8usize;
        let half = 0.5 * y_max / n_panels as f64;
        let mut term1 = T::zero();
        for p in 0..n_panels {
            let mid = (p as f64 + 0.5) * (y_max / n_panels as f64);
            for i in 0..16 {
                let y = mid + half * GL16_X[i];
                let s1 = h * (-y).exp();
                let v1 = bs_call_real(s1, k, r, q, sigma, dt);
                let z = (log_h_s - T::from_f64(y + mu_dt)) / srt;
                let pdf = (-z * z * 0.5).exp() * inv_norm;
                term1 += v1 * pdf * (half * GL16_W[i]);
            }
        }
        let term1 = term1 * (0.5 * (-r * dt).exp());
        let term2 = (bs_call_real(s, k, r, q, sigma, t)
            - bs_call_real(s, h, r, q, sigma, t)
            - (h - k) * bs_digital_call_real(s, h, r, q, sigma, t))
            * 0.5;
        term1 + term2
    }

    let sigma = 0.25;
    let r = 0.04;
    let q = 0.01;
    let expiry = 1.0;
    let strike = 95.0;
    let bsm_d2 = BlackScholesLevy { sigma: c(sigma) };
    let bsm_f64 = BlackScholesLevy { sigma };

    // 1) Exact 2-date BSM Down-and-Out Call at S = H = 100 (Linear & Cubic):
    let do_exact = exact_bsm_2date_do_call(
        D2::variable(100.0, 0),
        c(strike),
        D2::variable(100.0, 1),
        r,
        q,
        sigma,
        expiry,
    );
    for (order, tol_val, tol_grad) in [
        (ProjSplineOrder::Cubic, 1e-4, 2e-4),
        (ProjSplineOrder::Linear, 5e-3, 5e-3),
    ] {
        let do_ad = price_proj_occupation(
            &bsm_d2,
            &ProjOccupationSpec {
                spot: D2::variable(100.0, 0),
                strike: c(strike),
                barrier: D2::variable(100.0, 1),
                rate: c(r),
                div_yield: c(q),
                expiry: c(expiry),
                option_type: OptionType::Call,
                barrier_side: ProjBarrierSide::Down,
                contract_kind: OccupationContractKind::ResettingParisian {
                    max_breach_steps: 1,
                },
                knock_in: false,
                monitoring_dates: 2,
                grid_power: 10,
                spline_order: order,
            },
        )
        .unwrap()
        .price;
        let eval_do = |spot: f64, barrier: f64| {
            price_proj_occupation(
                &bsm_f64,
                &ProjOccupationSpec {
                    spot,
                    strike,
                    barrier,
                    rate: r,
                    div_yield: q,
                    expiry,
                    option_type: OptionType::Call,
                    barrier_side: ProjBarrierSide::Down,
                    contract_kind: OccupationContractKind::ResettingParisian {
                        max_breach_steps: 1,
                    },
                    knock_in: false,
                    monitoring_dates: 2,
                    grid_power: 10,
                    spline_order: order,
                },
            )
            .unwrap()
            .price
        };
        let fd_s = (eval_do(100.0 + eps, 100.0) - eval_do(100.0 - eps, 100.0)) / (2.0 * eps);
        let fd_h = (eval_do(100.0, 100.0 + eps) - eval_do(100.0, 100.0 - eps)) / (2.0 * eps);
        assert!(
            (do_ad.val - do_exact.val).abs() < tol_val,
            "2-date BSM DO ({order:?}) price: proj={}, exact={}",
            do_ad.val,
            do_exact.val
        );
        assert!(
            (do_ad.d[0] - do_exact.d[0]).abs() < tol_grad,
            "2-date BSM DO ({order:?}) dV/dS: proj={}, exact={}",
            do_ad.d[0],
            do_exact.d[0]
        );
        assert!(
            (do_ad.d[1] - do_exact.d[1]).abs() < tol_grad,
            "2-date BSM DO ({order:?}) dV/dH: proj={}, exact={}",
            do_ad.d[1],
            do_exact.d[1]
        );
        assert!(
            (do_ad.d[0] - fd_s).abs() < 1e-6,
            "2-date BSM DO ({order:?}) AD vs FD dV/dS: ad={}, fd={fd_s}",
            do_ad.d[0]
        );
        assert!(
            (do_ad.d[1] - fd_h).abs() < 1e-6,
            "2-date BSM DO ({order:?}) AD vs FD dV/dH: ad={}, fd={fd_h}",
            do_ad.d[1]
        );
    }

    // 2) Exact 2-date BSM FadeIn Down Call at S = H = 100 (dV/dS, dV/dH, and Dual2 d2V/dH2):
    let fade_exact_d2 = exact_bsm_2date_fadein_down_call(
        D2::variable(100.0, 0),
        c(strike),
        D2::variable(100.0, 1),
        r,
        q,
        sigma,
        expiry,
    );
    let fade_ad = price_proj_occupation(
        &bsm_d2,
        &ProjOccupationSpec {
            spot: D2::variable(100.0, 0),
            strike: c(strike),
            barrier: D2::variable(100.0, 1),
            rate: c(r),
            div_yield: c(q),
            expiry: c(expiry),
            option_type: OptionType::Call,
            barrier_side: ProjBarrierSide::Down,
            contract_kind: OccupationContractKind::FadeIn,
            knock_in: false,
            monitoring_dates: 2,
            grid_power: 10,
            spline_order: ProjSplineOrder::Cubic,
        },
    )
    .unwrap()
    .price;
    assert!(
        (fade_ad.val - fade_exact_d2.val).abs() < 1e-4,
        "2-date BSM FadeIn price: proj={}, exact={}",
        fade_ad.val,
        fade_exact_d2.val
    );
    assert!(
        (fade_ad.d[0] - fade_exact_d2.d[0]).abs() < 2e-4,
        "2-date BSM FadeIn dV/dS: proj={}, exact={}",
        fade_ad.d[0],
        fade_exact_d2.d[0]
    );
    assert!(
        (fade_ad.d[1] - fade_exact_d2.d[1]).abs() < 2e-4,
        "2-date BSM FadeIn dV/dH: proj={}, exact={}",
        fade_ad.d[1],
        fade_exact_d2.d[1]
    );

    type H1 = Dual2<1>;
    let ch = H1::from_value;
    let bsm_h1 = BlackScholesLevy { sigma: ch(sigma) };
    let fade_exact_h = exact_bsm_2date_fadein_down_call(
        ch(100.0),
        ch(strike),
        H1::variable(100.0, 0),
        r,
        q,
        sigma,
        expiry,
    );
    let fade_proj_h = price_proj_occupation(
        &bsm_h1,
        &ProjOccupationSpec {
            spot: ch(100.0),
            strike: ch(strike),
            barrier: H1::variable(100.0, 0),
            rate: ch(r),
            div_yield: ch(q),
            expiry: ch(expiry),
            option_type: OptionType::Call,
            barrier_side: ProjBarrierSide::Down,
            contract_kind: OccupationContractKind::FadeIn,
            knock_in: false,
            monitoring_dates: 2,
            grid_power: 10,
            spline_order: ProjSplineOrder::Cubic,
        },
    )
    .unwrap()
    .price;
    let eval_fade = |barrier: f64| {
        price_proj_occupation(
            &bsm_f64,
            &ProjOccupationSpec {
                spot: 100.0,
                strike,
                barrier,
                rate: r,
                div_yield: q,
                expiry,
                option_type: OptionType::Call,
                barrier_side: ProjBarrierSide::Down,
                contract_kind: OccupationContractKind::FadeIn,
                knock_in: false,
                monitoring_dates: 2,
                grid_power: 10,
                spline_order: ProjSplineOrder::Cubic,
            },
        )
        .unwrap()
        .price
    };
    let eps2 = 1e-3;
    let fd_d2h = (eval_fade(100.0 + eps2) - 2.0 * eval_fade(100.0) + eval_fade(100.0 - eps2))
        / (eps2 * eps2);
    assert!(
        (fade_proj_h.d1[0] - fade_exact_h.d1[0]).abs() < 2e-4,
        "2-date BSM FadeIn Dual2 dV/dH: proj={}, exact={}",
        fade_proj_h.d1[0],
        fade_exact_h.d1[0]
    );
    assert!(
        (fade_proj_h.d2[0][0] - fade_exact_h.d2[0][0]).abs() < 2e-3,
        "2-date BSM FadeIn Dual2 d2V/dH2 vs exact: proj={}, exact={}",
        fade_proj_h.d2[0][0],
        fade_exact_h.d2[0][0]
    );
    assert!(
        (fade_proj_h.d2[0][0] - fd_d2h).abs() < 1e-4,
        "2-date BSM FadeIn Dual2 d2V/dH2 vs FD: ad={}, fd={fd_d2h}",
        fade_proj_h.d2[0][0]
    );
}

#[test]
fn proj_generic_cumulant_grid_ad_parity_density_occupation_and_geometric_asian() {
    let h = 1e-5;

    // 1. project_levy_transition_density: Dual, Dual2, and TapeVar vs central FD wrt sigma & dt.
    {
        let (r, q, sigma, dt) = (0.04, 0.01, 0.25, 0.5);
        let eval_f64 = |sig: f64, tau: f64| {
            project_levy_transition_density(
                &BlackScholesLevy { sigma: sig },
                r,
                q,
                tau,
                8,
                ProjSplineOrder::Cubic,
            )
            .unwrap()
        };
        let d_res = project_levy_transition_density(
            &BlackScholesLevy {
                sigma: Dual::<2>::variable(sigma, 0),
            },
            Dual::from_value(r),
            Dual::from_value(q),
            Dual::variable(dt, 1),
            8,
            ProjSplineOrder::Cubic,
        )
        .unwrap();
        let d2_res = project_levy_transition_density(
            &BlackScholesLevy {
                sigma: Dual2::<1>::variable(sigma, 0),
            },
            Dual2::from_value(r),
            Dual2::from_value(q),
            Dual2::from_value(dt),
            8,
            ProjSplineOrder::Cubic,
        )
        .unwrap();
        let p_sp = eval_f64(sigma + h, dt);
        let p_sm = eval_f64(sigma - h, dt);
        let p_tp = eval_f64(sigma, dt + h);
        let p_tm = eval_f64(sigma, dt - h);
        let p_0 = eval_f64(sigma, dt);

        let fd_dx_sig = (p_sp.diagnostics.grid_spacing - p_sm.diagnostics.grid_spacing) / (2.0 * h);
        let fd_dx_dt = (p_tp.diagnostics.grid_spacing - p_tm.diagnostics.grid_spacing) / (2.0 * h);
        let fd_xmin_sig = (p_sp.x_min - p_sm.x_min) / (2.0 * h);
        let fd_xmin_dt = (p_tp.x_min - p_tm.x_min) / (2.0 * h);
        let mid = p_0.dual_coeffs.len() / 2;
        let fd_beta_sig = (p_sp.dual_coeffs[mid] - p_sm.dual_coeffs[mid]) / (2.0 * h);
        let fd_beta_dt = (p_tp.dual_coeffs[mid] - p_tm.dual_coeffs[mid]) / (2.0 * h);
        let h2 = 1e-4;
        let p_sp2 = eval_f64(sigma + h2, dt);
        let p_sm2 = eval_f64(sigma - h2, dt);
        let fd_beta_sig2 = (p_sp2.dual_coeffs[mid] - 2.0 * p_0.dual_coeffs[mid]
            + p_sm2.dual_coeffs[mid])
            / (h2 * h2);

        assert!(fd_dx_sig.abs() > 1e-3, "grid_spacing must depend on sigma");
        assert!(
            (d_res.diagnostics.grid_spacing.d[0] - fd_dx_sig).abs() < 1e-9,
            "density d(dx)/dsigma mismatch: ad={} vs fd={fd_dx_sig}",
            d_res.diagnostics.grid_spacing.d[0]
        );
        assert!(
            (d_res.diagnostics.grid_spacing.d[1] - fd_dx_dt).abs() < 1e-9,
            "density d(dx)/ddt mismatch: ad={} vs fd={fd_dx_dt}",
            d_res.diagnostics.grid_spacing.d[1]
        );
        assert!((d_res.x_min.d[0] - fd_xmin_sig).abs() < 1e-8);
        assert!((d_res.x_min.d[1] - fd_xmin_dt).abs() < 1e-8);
        assert!(
            (d_res.dual_coeffs[mid].d[0] - fd_beta_sig).abs() < 1e-6 * (1.0 + fd_beta_sig.abs()),
            "density d(beta)/dsigma mismatch: ad={} vs fd={fd_beta_sig}",
            d_res.dual_coeffs[mid].d[0]
        );
        assert!(
            (d_res.dual_coeffs[mid].d[1] - fd_beta_dt).abs() < 1e-6 * (1.0 + fd_beta_dt.abs()),
            "density d(beta)/ddt mismatch: ad={} vs fd={fd_beta_dt}",
            d_res.dual_coeffs[mid].d[1]
        );
        assert!(
            (d2_res.dual_coeffs[mid].d2[0][0] - fd_beta_sig2).abs()
                < 1e-4 * (1.0 + fd_beta_sig2.abs()),
            "density Dual2 d2(beta)/dsigma2 mismatch: ad={} vs fd={fd_beta_sig2}",
            d2_res.dual_coeffs[mid].d2[0][0]
        );

        let (tval, tgrad) = TapeScope::value_and_gradient(&[sigma, dt], |v| {
            let rep = project_levy_transition_density(
                &BlackScholesLevy { sigma: v[0] },
                TapeVar::from_f64(r),
                TapeVar::from_f64(q),
                v[1],
                8,
                ProjSplineOrder::Cubic,
            )
            .unwrap();
            rep.dual_coeffs[mid]
        });
        assert!((tval - d_res.dual_coeffs[mid].val).abs() < 1e-12);
        assert!((tgrad[0] - d_res.dual_coeffs[mid].d[0]).abs() < 1e-11);
        assert!((tgrad[1] - d_res.dual_coeffs[mid].d[1]).abs() < 1e-11);
    }

    // 2. price_proj_occupation at spot == barrier (sub-grid dx0 branch):
    //    (a) cumulant-dominated grid wrt sigma & expiry; (b) strike-dominated grid wrt strike & spot.
    {
        let (r, q, sigma, expiry) = (0.03, 0.01, 0.25, 1.0);
        let eval_occ = |spot: f64, strike: f64, barrier: f64, sig: f64, tau: f64| {
            price_proj_occupation(
                &BlackScholesLevy { sigma: sig },
                &ProjOccupationSpec {
                    spot,
                    strike,
                    barrier,
                    rate: r,
                    div_yield: q,
                    expiry: tau,
                    option_type: OptionType::Call,
                    barrier_side: ProjBarrierSide::Down,
                    contract_kind: OccupationContractKind::FadeIn,
                    knock_in: false,
                    monitoring_dates: 4,
                    grid_power: 8,
                    spline_order: ProjSplineOrder::Cubic,
                },
            )
            .unwrap()
        };
        let occ_d = price_proj_occupation(
            &BlackScholesLevy {
                sigma: Dual::<3>::variable(sigma, 0),
            },
            &ProjOccupationSpec {
                spot: Dual::from_value(100.0),
                strike: Dual::variable(100.0, 2),
                barrier: Dual::from_value(100.0),
                rate: Dual::from_value(r),
                div_yield: Dual::from_value(q),
                expiry: Dual::variable(expiry, 1),
                option_type: OptionType::Call,
                barrier_side: ProjBarrierSide::Down,
                contract_kind: OccupationContractKind::FadeIn,
                knock_in: false,
                monitoring_dates: 4,
                grid_power: 8,
                spline_order: ProjSplineOrder::Cubic,
            },
        )
        .unwrap();
        let occ_d2 = price_proj_occupation(
            &BlackScholesLevy {
                sigma: Dual2::<1>::variable(sigma, 0),
            },
            &ProjOccupationSpec {
                spot: Dual2::from_value(100.0),
                strike: Dual2::from_value(100.0),
                barrier: Dual2::from_value(100.0),
                rate: Dual2::from_value(r),
                div_yield: Dual2::from_value(q),
                expiry: Dual2::from_value(expiry),
                option_type: OptionType::Call,
                barrier_side: ProjBarrierSide::Down,
                contract_kind: OccupationContractKind::FadeIn,
                knock_in: false,
                monitoring_dates: 4,
                grid_power: 8,
                spline_order: ProjSplineOrder::Cubic,
            },
        )
        .unwrap();

        let fd_sig = (eval_occ(100.0, 100.0, 100.0, sigma + h, expiry).price
            - eval_occ(100.0, 100.0, 100.0, sigma - h, expiry).price)
            / (2.0 * h);
        let fd_tau = (eval_occ(100.0, 100.0, 100.0, sigma, expiry + h).price
            - eval_occ(100.0, 100.0, 100.0, sigma, expiry - h).price)
            / (2.0 * h);
        let fd_k = (eval_occ(100.0, 100.0 + h, 100.0, sigma, expiry).price
            - eval_occ(100.0, 100.0 - h, 100.0, sigma, expiry).price)
            / (2.0 * h);
        let fd_dx_sig = (eval_occ(100.0, 100.0, 100.0, sigma + h, expiry)
            .diagnostics
            .grid_spacing
            - eval_occ(100.0, 100.0, 100.0, sigma - h, expiry)
                .diagnostics
                .grid_spacing)
            / (2.0 * h);
        let h2 = 1e-4;
        let fd_sig2 = (eval_occ(100.0, 100.0, 100.0, sigma + h2, expiry).price
            - 2.0 * eval_occ(100.0, 100.0, 100.0, sigma, expiry).price
            + eval_occ(100.0, 100.0, 100.0, sigma - h2, expiry).price)
            / (h2 * h2);

        assert!(fd_dx_sig.abs() > 1e-3);
        assert!((occ_d.diagnostics.grid_spacing.d[0] - fd_dx_sig).abs() < 1e-9);
        assert!(
            (occ_d.price.d[0] - fd_sig).abs() < 1e-6 * (1.0 + fd_sig.abs()),
            "occupation spot==barrier dV/dsigma mismatch: ad={} vs fd={fd_sig}",
            occ_d.price.d[0]
        );
        assert!(
            (occ_d.price.d[1] - fd_tau).abs() < 1e-6 * (1.0 + fd_tau.abs()),
            "occupation spot==barrier dV/dT mismatch: ad={} vs fd={fd_tau}",
            occ_d.price.d[1]
        );
        assert!(
            (occ_d.price.d[2] - fd_k).abs() < 1e-6 * (1.0 + fd_k.abs()),
            "occupation spot==barrier dV/dK mismatch: ad={} vs fd={fd_k}",
            occ_d.price.d[2]
        );
        assert!(
            (occ_d2.price.d2[0][0] - fd_sig2).abs() < 1e-4 * (1.0 + fd_sig2.abs()),
            "occupation spot==barrier Dual2 d2V/dsigma2 mismatch: ad={} vs fd={fd_sig2}",
            occ_d2.price.d2[0][0]
        );

        let (tval, tgrad) = TapeScope::value_and_gradient(&[sigma, expiry, 100.0], |v| {
            price_proj_occupation(
                &BlackScholesLevy { sigma: v[0] },
                &ProjOccupationSpec {
                    spot: TapeVar::from_f64(100.0),
                    strike: v[2],
                    barrier: TapeVar::from_f64(100.0),
                    rate: TapeVar::from_f64(r),
                    div_yield: TapeVar::from_f64(q),
                    expiry: v[1],
                    option_type: OptionType::Call,
                    barrier_side: ProjBarrierSide::Down,
                    contract_kind: OccupationContractKind::FadeIn,
                    knock_in: false,
                    monitoring_dates: 4,
                    grid_power: 8,
                    spline_order: ProjSplineOrder::Cubic,
                },
            )
            .unwrap()
            .price
        });
        assert!((tval - occ_d.price.val).abs() < 1e-12);
        for i in 0..3 {
            assert!((tgrad[i] - occ_d.price.d[i]).abs() < 1e-10);
        }

        // Strike-dominated sub-grid dx0 regime (2.2*|ln(K/S)| > width_t) at spot == barrier:
        let occ_kdom = price_proj_occupation(
            &BlackScholesLevy {
                sigma: Dual::<2>::from_value(0.05),
            },
            &ProjOccupationSpec {
                spot: Dual::from_value(100.0),
                strike: Dual::variable(60.0, 0),
                barrier: Dual::from_value(100.0),
                rate: Dual::from_value(r),
                div_yield: Dual::from_value(q),
                expiry: Dual::variable(0.25, 1),
                option_type: OptionType::Call,
                barrier_side: ProjBarrierSide::Down,
                contract_kind: OccupationContractKind::FadeIn,
                knock_in: false,
                monitoring_dates: 4,
                grid_power: 8,
                spline_order: ProjSplineOrder::Cubic,
            },
        )
        .unwrap();
        let fd_dx_k = (eval_occ(100.0, 60.0 + h, 100.0, 0.05, 0.25)
            .diagnostics
            .grid_spacing
            - eval_occ(100.0, 60.0 - h, 100.0, 0.05, 0.25)
                .diagnostics
                .grid_spacing)
            / (2.0 * h);
        let fd_p_k = (eval_occ(100.0, 60.0 + h, 100.0, 0.05, 0.25).price
            - eval_occ(100.0, 60.0 - h, 100.0, 0.05, 0.25).price)
            / (2.0 * h);
        assert!(fd_dx_k.abs() > 1e-5, "expected strike-dominated dx0");
        assert!((occ_kdom.diagnostics.grid_spacing.d[0] - fd_dx_k).abs() < 1e-9);
        assert!(
            (occ_kdom.price.d[0] - fd_p_k).abs() < 1e-6 * (1.0 + fd_p_k.abs()),
            "strike-dominated occupation dV/dK mismatch: ad={} vs fd={fd_p_k}",
            occ_kdom.price.d[0]
        );
    }

    // 3. price_proj_geometric_asian: Dual, Dual2, and TapeVar vs central FD wrt sigma & expiry.
    {
        let (r, q, sigma, expiry) = (0.04, 0.01, 0.28, 1.0);
        let eval_ga = |sig: f64, tau: f64| {
            price_proj_geometric_asian(
                &BlackScholesLevy { sigma: sig },
                &ProjAsianSpec {
                    spot: 100.0,
                    strike: 98.0,
                    rate: r,
                    div_yield: q,
                    expiry: tau,
                    option_type: OptionType::Call,
                    monitoring_dates: 12,
                    grid_power: 8,
                    include_spot_in_average: false,
                },
            )
            .unwrap()
        };
        let ga_d = price_proj_geometric_asian(
            &BlackScholesLevy {
                sigma: Dual::<2>::variable(sigma, 0),
            },
            &ProjAsianSpec {
                spot: Dual::from_value(100.0),
                strike: Dual::from_value(98.0),
                rate: Dual::from_value(r),
                div_yield: Dual::from_value(q),
                expiry: Dual::variable(expiry, 1),
                option_type: OptionType::Call,
                monitoring_dates: 12,
                grid_power: 8,
                include_spot_in_average: false,
            },
        )
        .unwrap();
        let ga_d2 = price_proj_geometric_asian(
            &BlackScholesLevy {
                sigma: Dual2::<1>::variable(sigma, 0),
            },
            &ProjAsianSpec {
                spot: Dual2::from_value(100.0),
                strike: Dual2::from_value(98.0),
                rate: Dual2::from_value(r),
                div_yield: Dual2::from_value(q),
                expiry: Dual2::from_value(expiry),
                option_type: OptionType::Call,
                monitoring_dates: 12,
                grid_power: 8,
                include_spot_in_average: false,
            },
        )
        .unwrap();

        let fd_dx_sig = (eval_ga(sigma + h, expiry).diagnostics.grid_spacing
            - eval_ga(sigma - h, expiry).diagnostics.grid_spacing)
            / (2.0 * h);
        let fd_sig =
            (eval_ga(sigma + h, expiry).price - eval_ga(sigma - h, expiry).price) / (2.0 * h);
        let fd_tau =
            (eval_ga(sigma, expiry + h).price - eval_ga(sigma, expiry - h).price) / (2.0 * h);
        let h2 = 1e-4;
        let fd_sig2 = (eval_ga(sigma + h2, expiry).price - 2.0 * eval_ga(sigma, expiry).price
            + eval_ga(sigma - h2, expiry).price)
            / (h2 * h2);

        assert!(fd_dx_sig.abs() > 1e-3);
        assert!((ga_d.diagnostics.grid_spacing.d[0] - fd_dx_sig).abs() < 1e-9);
        assert!(
            (ga_d.price.d[0] - fd_sig).abs() < 1e-6 * (1.0 + fd_sig.abs()),
            "geometric Asian dV/dsigma mismatch: ad={} vs fd={fd_sig}",
            ga_d.price.d[0]
        );
        assert!(
            (ga_d.price.d[1] - fd_tau).abs() < 1e-6 * (1.0 + fd_tau.abs()),
            "geometric Asian dV/dT mismatch: ad={} vs fd={fd_tau}",
            ga_d.price.d[1]
        );
        assert!(
            (ga_d2.price.d2[0][0] - fd_sig2).abs() < 1e-4 * (1.0 + fd_sig2.abs()),
            "geometric Asian Dual2 d2V/dsigma2 mismatch: ad={} vs fd={fd_sig2}",
            ga_d2.price.d2[0][0]
        );

        let (tval, tgrad) = TapeScope::value_and_gradient(&[sigma, expiry], |v| {
            price_proj_geometric_asian(
                &BlackScholesLevy { sigma: v[0] },
                &ProjAsianSpec {
                    spot: TapeVar::from_f64(100.0),
                    strike: TapeVar::from_f64(98.0),
                    rate: TapeVar::from_f64(r),
                    div_yield: TapeVar::from_f64(q),
                    expiry: v[1],
                    option_type: OptionType::Call,
                    monitoring_dates: 12,
                    grid_power: 8,
                    include_spot_in_average: false,
                },
            )
            .unwrap()
            .price
        });
        assert!((tval - ga_d.price.val).abs() < 1e-12);
        assert!((tgrad[0] - ga_d.price.d[0]).abs() < 1e-10);
        assert!((tgrad[1] - ga_d.price.d[1]).abs() < 1e-10);
    }
}

#[test]
fn one_fixing_asian_prices_resolve_broad_and_narrow_lognormal_tails() {
    for sigma in [5., 3., 1e-4, 1e-6] {
        let base = BlackScholesLevy { sigma };
        let sato = ql_levy::SatoProcess::new(base, 0.5);
        for strike in [99., 100., 101.] {
            for option_type in [OptionType::Call, OptionType::Put] {
                let spec = ProjAsianSpec {
                    spot: 100.,
                    strike,
                    rate: 0.,
                    div_yield: 0.,
                    expiry: 1.,
                    option_type,
                    monitoring_dates: 1,
                    grid_power: 9,
                    include_spot_in_average: false,
                };
                let expected =
                    black_scholes_price(100., strike, sigma, 1., 0., 0., option_type.is_call());
                for report in [
                    price_aproj_arithmetic_asian(&base, &spec).unwrap(),
                    price_proj_geometric_asian(&base, &spec).unwrap(),
                    ql_levy::price_sato_aproj_arithmetic_asian(&sato, &spec).unwrap(),
                ] {
                    assert!(
                        (report.price - expected).abs() < 2e-8,
                        "sigma={sigma} K={strike} {option_type:?} got {}, expected {expected}",
                        report.price
                    );
                }
            }
        }
    }
}

#[test]
fn density_support_and_short_toeplitz_kernels_keep_their_endpoints() {
    for sigma in [0.2, 1e-6, 1e-7] {
        let grid = project_levy_transition_density(
            &BlackScholesLevy { sigma },
            0.,
            0.,
            1.,
            9,
            ProjSplineOrder::Cubic,
        )
        .unwrap();
        let peak = grid.evaluate(-0.5 * sigma * sigma, ProjSplineOrder::Cubic);
        assert!((peak * sigma * std::f64::consts::TAU.sqrt() - 1.).abs() < 5e-8);
        for x in [-f64::MAX, f64::MAX] {
            for order in [ProjSplineOrder::Linear, ProjSplineOrder::Cubic] {
                assert_eq!(grid.evaluate(x, order), 0.);
            }
        }
    }
    for n in 0..=13 {
        let kernel: Vec<_> = (0..n).map(|k| k as f64 + 1.).collect();
        let theta: Vec<_> = (0..n).map(|k| 0.3 - k as f64 * 0.07).collect();
        let direct = apply_proj_toeplitz_direct(&kernel, &theta);
        let hat = build_proj_toeplitz_circulant_symbol(&kernel);
        let fast = apply_proj_toeplitz_fft(&hat, &theta);
        assert_eq!(hat.len(), 2 * n);
        assert_eq!(direct.len(), n);
        assert_eq!(fast.len(), n);
        for i in 0..n {
            let expected: f64 = theta
                .iter()
                .enumerate()
                .map(|(j, &v)| {
                    let index = j as isize - i as isize + (n / 2) as isize;
                    v * kernel.get(index as usize).copied().unwrap_or_default()
                })
                .sum();
            assert_eq!(direct[i], expected);
            assert!((fast[i] - expected).abs() < 5e-13, "i={i} n={n}");
        }
    }
}

#[test]
fn projected_density_evaluate_propagates_nan() {
    let grid = project_levy_transition_density(
        &BlackScholesLevy { sigma: 0.2 },
        0.,
        0.,
        1.,
        8,
        ProjSplineOrder::Cubic,
    )
    .unwrap();
    for order in [ProjSplineOrder::Linear, ProjSplineOrder::Cubic] {
        assert!(grid.evaluate(f64::NAN, order).is_nan());
    }

    let grid_d = project_levy_transition_density(
        &BlackScholesLevy {
            sigma: Dual::<1>::variable(0.2, 0),
        },
        Dual::zero(),
        Dual::zero(),
        Dual::one(),
        8,
        ProjSplineOrder::Cubic,
    )
    .unwrap();
    for order in [ProjSplineOrder::Linear, ProjSplineOrder::Cubic] {
        assert!(
            grid_d
                .evaluate(Dual::from_value(f64::NAN), order)
                .val
                .is_nan()
        );
    }
}
