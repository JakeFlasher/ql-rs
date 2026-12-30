use ql_ad::{Dual2, Real, TapeScope, TapeVar};
use ql_vol::*;

fn close(x: f64, expected: f64) {
    assert!(
        (x - expected).abs() <= 2e-12 * expected.abs().max(1e-14),
        "{x} vs {expected}"
    );
}

#[test]
fn heston_sampling_recovers_log_return_moments_and_leverage() {
    // Independent matrix-exponential propagation of 1, V, V², X, XV, X²
    // under the Heston generator, resetting X at each fixing.
    for (kappa, n, negative, positive, no_corr_with_carry) in [
        (0., 4., 0.04703291015625, 0.04336259765625, 0.04533759765625),
        (
            1e-10,
            50.,
            0.04516437937474748,
            0.04487075437474931,
            0.045028754374748514,
        ),
        (
            2.2,
            4.,
            0.043501671512135645,
            0.04061353658224191,
            0.04218678131753792,
        ),
        (
            2.2,
            50.,
            0.04215832069622258,
            0.04188801726812797,
            0.04203553347244302,
        ),
    ] {
        for (rho, expected) in [(-0.65, negative), (0.8, positive)] {
            let r = evaluate_zhu_lian_heston_discrete_variance_swap(&ZhuLianDiscreteVarswapSpec {
                initial_variance: 0.045,
                long_run_variance: 0.04,
                mean_reversion_speed: kappa,
                vol_of_var: 0.45,
                spot_var_correlation: rho,
                sampling_step_years: 1. / n,
                maturity_years: 1.,
            });
            close(r.discrete_variance_strike, expected);
            close(r.discrete_volatility_strike_pct, 100. * expected.sqrt());
            close(
                r.continuous_variance_strike + r.discrete_sampling_correction,
                expected,
            );
        }
        let r = evaluate_cui_kirkby_nguyen_general_stochastic_vol_discrete_varswap(
            &CuiKirkbyNguyenDiscreteVarswapSpec {
                initial_variance: 0.045,
                long_run_variance: 0.04,
                mean_reversion_speed: kappa,
                vol_of_variance: 0.45,
                monitoring_periods_n: n,
                maturity_years: 1.,
            },
        );
        close(r.discrete_variance_strike, no_corr_with_carry);
        close(
            r.discretization_wedge_var_bps * 1e-4 + r.continuous_variance_strike,
            no_corr_with_carry,
        );
        assert!(r.discrete_volatility_strike.is_finite());
    }
}

#[test]
fn heston_zero_reversion_and_deterministic_limits_preserve_risk() {
    type J = Dual2<2>;
    let c = J::from_value;
    let v = J::variable(0.04, 0);
    let xi = J::variable(0., 1);
    let rho = c(-0.7);
    for n in [1., 50., 1e10] {
        let dt = c(2. / n);
        let s = ZhuLianDiscreteVarswapSpec {
            initial_variance: v,
            long_run_variance: c(0.08),
            mean_reversion_speed: c(0.),
            vol_of_var: xi,
            spot_var_correlation: rho,
            sampling_step_years: dt,
            maturity_years: c(2.),
        };
        let r = evaluate_zhu_lian_heston_discrete_variance_swap(&s);
        // With kappa=0 the variance is a martingale and Cov(V_s,V_t)
        // is xi² v min(s,t). Integrate that covariance over each step.
        let expected =
            dt * (v * v * 0.25 - rho * xi * v * 0.5 + xi * xi * v * (c(1.) - dt / 6.) * 0.25);
        let diff = r.discrete_sampling_correction - expected;
        assert!(diff.val.abs() < 1e-16);
        assert!(diff.d1.iter().all(|x| x.abs() < 1e-14));
        assert!(diff.d2.iter().flatten().all(|x| x.abs() < 1e-13));
    }
    let r = evaluate_cui_kirkby_nguyen_general_stochastic_vol_discrete_varswap(
        &CuiKirkbyNguyenDiscreteVarswapSpec {
            initial_variance: 0.04,
            long_run_variance: 0.04,
            mean_reversion_speed: 1.2,
            vol_of_variance: 0.,
            monitoring_periods_n: 12.,
            maturity_years: 2.,
        },
    );
    let bj =
        evaluate_broadie_jain_discrete_sampling_jump_variance_swap(&BroadieJainVarianceSwapSpec {
            diffusive_volatility_sigma: 0.2,
            jump_intensity_lambda_j: 0.,
            mean_log_jump_mu_j: 0.,
            std_log_jump_delta_j: 0.,
            risk_free_rate_r: 0.04,
            dividend_yield_q: 0.,
            discrete_sampling_periods_n: 12.,
            maturity_years_t: 2.,
        });
    close(r.discrete_variance_strike, bj.discrete_variance_swap_strike);
    // Both models have Gaussian returns here. CKN retains a Taylor quote
    // using the variance of a sum of independent squared normals.
    let (n, t, v, drift) = (12., 2., 0.04_f64, 0.02);
    let mean = v + drift * drift * t / n;
    let dispersion = 2. * v * (v + 2. * drift * drift * t / n) / n;
    let taylor = mean.sqrt() - dispersion / (8. * mean.powf(1.5));
    close(r.discrete_volatility_strike, taylor);
    // The exact norm is a noncentral chi variate. Mix chi_{12+2j}
    // means starting at the Rayleigh mean using Eχ_{k+2}=(k+1)Eχ_k/k.
    let lambda = drift * drift * t / (2. * v);
    let mut chi = (std::f64::consts::PI * 0.5).sqrt();
    for k in (2..12).step_by(2) {
        chi *= (k + 1) as f64 / k as f64;
    }
    let mut exact = 0.;
    for j in 0..12 {
        exact += ql_math::poisson_pmf(j, lambda) * chi;
        let k = n + 2. * j as f64;
        chi *= (k + 1.) / k;
    }
    close(
        bj.convexity_adjusted_vol_swap_strike,
        exact * (v / n).sqrt(),
    );
}

#[test]
fn negative_cui_kirkby_nguyen_taylor_strikes_are_unsupported() {
    let h = 1. / 12.;
    let v = 0.04;
    // Integrate Cov(Vs,Vt) = v ξ² [exp(−κ|t−s|)−exp(−κ(t+s))]/(2κ)
    // over a random fixing interval and the full year, including κ→0.
    for (k, xi, step, year) in [
        (0., 1., v * (0.5 - h / 6.), v / 3.),
        (1., 1.5, 0.02433190831099903, 0.015128211665212047),
    ] {
        let r = evaluate_cui_kirkby_nguyen_general_stochastic_vol_discrete_varswap(
            &CuiKirkbyNguyenDiscreteVarswapSpec {
                initial_variance: v,
                long_run_variance: v,
                mean_reversion_speed: k,
                vol_of_variance: xi,
                monitoring_periods_n: 12.,
                maturity_years: 1.,
            },
        );
        let correction = h * (0.02 * 0.02 + step * 0.25);
        close(r.continuous_variance_strike, v);
        close(r.discrete_variance_strike, v + correction);
        close(r.discretization_wedge_var_bps, 1e4 * correction);
        // Even the continuous dispersion makes the local expansion negative.
        assert!(year > 8. * (v + correction).powi(2));
        assert!(r.discrete_volatility_strike.is_nan());
    }
}

#[test]
fn one_month_jump_share_and_loading_match_the_horizon_profile() {
    type J = Dual2<1>;
    let c = J::from_value;
    for (tilt, k) in [(0.23, 1.3), (1e-18, 0.), (0.03, 1e-14)] {
        let cfg = TodorovJumpDrivenVarianceRiskPremiumConfig {
            continuous_spot_variance: c(0.04),
            jump_intensity_state: J::variable(0.4, 0),
            physical_mean_squared_jump: c(0.03),
            jump_fear_pricing_tilt: c(tilt),
            jump_intensity_mean_reversion: c(k),
            continuous_vrp_wedge: c(0.02),
        };
        let report = evaluate_todorov_jump_driven_variance_risk_premium(&cfg);
        let monthly = report.horizon_profile[0].annualized_vrp;
        close(
            report.jump_component_vrp.val * 1e18,
            0.012 * tilt.exp_m1() * 1e18,
        );
        close(
            report.jump_intensity_vrp_loading.val * 1e18,
            monthly.d1[0] * 1e18,
        );
        close(
            report.jump_vrp_share.val * 1e18,
            monthly.d1[0] * 0.4 / monthly.val * 1e18,
        );
        for p in report.horizon_profile {
            let u = k * p.horizon_years.val;
            let decay = if u == 0. { 1. } else { -(-u).exp_m1() / u };
            close(p.annualized_vrp.val, 0.0008 + 0.012 * tilt.exp_m1() * decay);
        }
    }
}

#[test]
fn inverted_lee_slopes_cover_both_moment_boundaries() {
    for p in [
        0.,
        1e-14,
        0.02,
        1.2,
        1e4,
        1e12,
        1e85,
        1e200,
        1e308,
        f64::MAX,
    ] {
        let s = RogerLeeWingMomentSlopeBoundSpec {
            critical_upper_moment_p_tilde: p,
            critical_lower_moment_q_tilde: p,
            atm_total_variance_w0: 1e-6,
            extreme_log_moneyness_k: 2.,
            maturity_years_t: 0.01,
        };
        let r = evaluate_roger_lee_wing_moment_slope_bound(&s);
        let slope = 2. / (p.sqrt() + (1. + p).sqrt()) / (p.sqrt() + (1. + p).sqrt());
        close(r.right_wing_variance_slope_beta_r / slope, 1.);
        close(r.left_wing_variance_slope_beta_l / slope, 1.);
        assert!(r.lee_moment_bijection_residual < 1e-27);
        close(r.inverted_upper_moment_from_slope, p);
        close(r.inverted_lower_moment_from_slope, p);
        close(
            r.asymptotic_wing_implied_volatility,
            (r.asymptotic_wing_total_variance / 0.01).sqrt(),
        );
        let c = Dual2::<1>::from_value;
        let jet = evaluate_roger_lee_wing_moment_slope_bound(&RogerLeeWingMomentSlopeBoundSpec {
            critical_upper_moment_p_tilde: c(0.),
            critical_lower_moment_q_tilde: Dual2::variable(p, 0),
            atm_total_variance_w0: c(0.04),
            extreme_log_moneyness_k: c(2.),
            maturity_years_t: c(1.),
        });
        assert_eq!(
            jet.right_wing_variance_slope_beta_r.into_parts(),
            c(2.).into_parts()
        );
        assert_eq!(jet.inverted_lower_moment_from_slope.d1, [1.]);
        assert_eq!(jet.inverted_lower_moment_from_slope.d2, [[0.]]);
    }
    // At very large moneyness, beta*k can stay moderate even when 2k
    // overflows. At the opposite boundary only the splice survives.
    let extreme = |k, p, q| {
        evaluate_roger_lee_wing_moment_slope_bound(&RogerLeeWingMomentSlopeBoundSpec {
            critical_upper_moment_p_tilde: p,
            critical_lower_moment_q_tilde: q,
            atm_total_variance_w0: 0.,
            extreme_log_moneyness_k: k,
            maturity_years_t: 1.,
        })
    };
    close(
        extreme(1e308, 1e308, 0.).asymptotic_wing_total_variance,
        0.5,
    );
    close(
        extreme(-1e10, 0., f64::INFINITY).asymptotic_wing_total_variance,
        5e-15,
    );
    assert!(
        extreme(2., -0.5, 1.)
            .right_wing_variance_slope_beta_r
            .is_nan()
    );
}

#[test]
fn bergomi_skew_uses_the_integrated_forward_variance_response() {
    type J = Dual2<1>;
    let c = J::from_value;
    for k in [0., 1e-12, 0.5, 4.] {
        let r = evaluate_bergomi_two_factor_skew_term_structure(
            &BergomiTwoFactorSkewTermStructureSpec {
                flat_forward_variance_xi0: c(0.04),
                vol_of_vol_omega: c(0.8),
                mixing_weight_theta: c(0.),
                fast_mean_reversion_k1: J::variable(k, 0),
                slow_mean_reversion_k2: c(0.),
                factor_corr_rho12: c(0.4),
                spot_fast_corr_rho_s1: c(-0.7),
                spot_slow_corr_rho_s2: c(-0.2),
                maturity_years_t: c(0.5),
            },
        );
        let mut kernel = 0.;
        let mut skew = [0.; 3];
        let gl = ql_math::quadrature::gauss_legendre(32);
        for (&node, &w) in gl.nodes().iter().zip(gl.weights()) {
            let u = (1. + node) * 0.5;
            let h = w * 0.5 * (-k * u * 0.5).exp();
            kernel += h;
            for (j, a) in skew.iter_mut().enumerate() {
                *a += 0.5 * (-0.7) * 0.8 * (1. - u) * h * (-u * 0.5).powi(j as i32);
            }
        }
        close(r.fast_factor_kernel_decay.val, kernel);
        close(
            r.instantaneous_fwd_var_vol_of_vol.val,
            0.04 * 0.8 * (-k * 0.5).exp(),
        );
        close(r.atmf_implied_vol_skew_slope.val, skew[0]);
        close(r.atmf_implied_vol_skew_slope.d1[0], skew[1]);
        close(r.atmf_implied_vol_skew_slope.d2[0][0], skew[2]);
        assert_eq!(
            r.atmf_implied_vol_skew_slope.into_parts(),
            r.single_factor_fast_only_skew_slope.into_parts()
        );
    }
}

#[test]
fn two_factor_variance_handles_equal_and_zero_speeds() {
    for (k, t) in [(0., 1.), (2., 0.), (1e-12, 2.), (2., 0.5)] {
        let s = EgloffLeippoldWuVarianceSwapTermConfig {
            instantaneous_variance_v: 0.03,
            central_tendency_variance_m: 0.05,
            fast_reversion_kappa_v: k,
            slow_reversion_kappa_m: k,
            swap_maturity_years: t,
        };
        let r = evaluate_egloff_leippold_wu_two_factor_variance_swap_allocation(&s);
        let mut m = 0.;
        let mut v = 0.;
        let gl = ql_math::quadrature::gauss_legendre(32);
        for (&node, &weight) in gl.nodes().iter().zip(gl.weights()) {
            let x = (1. + node) * 0.5 * k * t;
            v += weight * 0.5 * (-x).exp();
            m += weight * 0.5 * x * (-x).exp();
        }
        close(r.central_tendency_factor_loading, m);
        close(r.short_variance_factor_loading, v);
        close(r.fair_variance_swap_rate, 0.042 - 0.012 * v + 0.008 * m);
    }
    let report = evaluate_filipovic_gourier_mancini_quadratic_variance_swap(
        &FilipovicGourierManciniQuadraticVarSwapSpec {
            latent_ou_state_x: 0.35,
            quadratic_intercept_c0: 0.015,
            quadratic_curvature_c2: 0.18,
            risk_neutral_reversion_kappa: 0.,
            state_diffusion_sigma: 0.65,
        },
    );
    let diff = 0.18 * 0.65 * 0.65 * 0.25;
    close(report.quadratic_state_loading_psi2, 1.);
    close(report.diffusion_convexity_intercept, diff);
    close(
        report.fair_quadratic_variance_swap_rate,
        report.instantaneous_spot_variance + diff,
    );
}

#[test]
fn zero_jump_and_power_limits_preserve_the_supplied_moments() {
    for (intensity, p, t) in [
        (0., 0.5, 0.02),
        (0., 1., 1.),
        (0.15, 1., 1.),
        (0.15, 2., 0.02),
    ] {
        let report = evaluate_itkin_carr_generalized_power_levy_variance_swap(
            &ItkinCarrGeneralizedPowerVarswapSpec {
                diffusive_variance_rate: 0.00005,
                jump_arrival_intensity: intensity,
                mean_squared_jump_size: 0.0001,
                fourth_jump_moment: 0.00000003,
                variation_power_exponent: p,
                maturity_years: t,
            },
        );
        let mean = 0.00005 + intensity * 0.0001;
        let var = intensity * 0.00000003 * t;
        close(report.expected_annualized_quadratic_variation, mean);
        close(report.quadratic_variation_variance, var);
        close(
            report.fair_power_variation_strike,
            mean.powf(p) + if p == 2. { var / (t * t) } else { 0. },
        );
    }
    let b = evaluate_bates_two_factor_crash_fear_skew_varswap(&BatesTwoFactorCrashFearSkewSpec {
        fast_variance_factor_v1: 0.01,
        persistent_variance_factor_v2: 0.03,
        diffusive_leverage_skew_slope_psi: -0.1,
        crash_jump_intensity_slope_lambda_v: 0.,
        crash_jump_mean_mu_j: -0.3,
        crash_jump_std_delta_j: 0.05,
    });
    close(b.total_annualized_varswap_strike_variance, 0.04);
    assert_eq!(b.crash_jump_fear_skewness_contribution, 0.);
}

#[test]
fn demeterfi_grid_matches_the_log_payoff_slope_portfolio() {
    type J = Dual2<1>;
    let c = J::from_value;
    // Independent 55-digit replication with successive log-payoff
    // slope differences, tangent extrapolation and clipped end cells.
    for (skew, full, grid, risk, curvature) in [
        (
            0.,
            0.04,
            0.04091597978543804,
            0.037_350_009_485_947_15,
            1.4510816222289613,
        ),
        (
            0.45,
            0.0404753400031495,
            0.041_387_731_527_088_33,
            0.03700269388737547,
            1.8215690371355455,
        ),
    ] {
        for f in [1e-12, 1., 100., 1e12] {
            let r = evaluate_demeterfi_derman_kamal_zou_varswap_strike_grid(
                &DemeterfiDermanVarswapGridSpec {
                    forward_price: c(f),
                    atm_volatility: c(0.2),
                    linear_skew_slope: c(skew),
                    relative_strike_spacing: J::variable(0.053, 0),
                    lower_cutoff_moneyness: c(0.65),
                    upper_cutoff_moneyness: c(1.40),
                    vol_of_vol: c(0.),
                    maturity: c(0.5),
                },
            );
            close(r.continuous_fair_variance.val, full);
            close(r.discrete_grid_fair_variance.val, grid);
            close(r.discrete_grid_fair_variance.d1[0], risk);
            close(r.discrete_grid_fair_variance.d2[0][0], curvature);
            close(r.grid_replication_error_var_pts.val, (grid - full) * 1e4);
            close(r.convexity_adjusted_vol_swap_pct.val, 100. * grid.sqrt());
        }
    }
    // Direct differences of successive slopes across 37,000 cells,
    // including the two transitions to flat volatility.
    let dense =
        evaluate_demeterfi_derman_kamal_zou_varswap_strike_grid(&DemeterfiDermanVarswapGridSpec {
            forward_price: 1.,
            atm_volatility: 0.2,
            linear_skew_slope: 0.65,
            relative_strike_spacing: 1e-4,
            lower_cutoff_moneyness: 0.1,
            upper_cutoff_moneyness: 3.8,
            vol_of_vol: 0.,
            maturity: 1.,
        });
    close(dense.discrete_grid_fair_variance, 0.041924735334031925);
}

#[test]
fn corridor_integrates_occupation_and_samples_at_period_starts() {
    // Independent lognormal digital summation for 80% to 120% of spot.
    for (n, expected) in [
        (1., 20.09975124224178),
        (4., 18.891672311696953),
        (50., 18.505722772116686),
        (365., 18.475202409035944),
        (5000., 18.470697169987924),
    ] {
        for s in [1e-12, 1., 100., 1e12] {
            let r = evaluate_zheng_kwok_generalized_corridor_variance_swap(
                &ZhengKwokCorridorVarswapSpec {
                    spot_price: s,
                    lower_corridor_barrier: 0.8 * s,
                    upper_corridor_barrier: 1.2 * s,
                    unconditional_variance: 0.04,
                    sampling_interval_years: 1. / n,
                    maturity_years: 1.,
                },
            );
            close(r.continuous_corridor_variance_strike, 0.03411535421472404);
            close(
                r.corridor_occupation_probability,
                0.03411535421472404 / 0.04,
            );
            close(r.discrete_corridor_volatility_pct, expected);
            close(
                r.continuous_corridor_variance_strike + r.discrete_boundary_leakage_correction,
                (expected / 100.).powi(2),
            );
        }
    }
}

#[test]
fn cir_bridge_moments_match_the_conditional_laplace_transform() {
    // First two derivatives of the log conditional transform at zero,
    // plus sensitivities to theta, evaluated independently at 70 digits.
    type J = Dual2<1>;
    let c = J::from_value;
    let r =
        evaluate_broadie_kaya_exact_affine_integrated_variance(&BroadieKayaAffineVarianceSpec {
            initial_variance: c(0.042),
            terminal_variance: c(0.05),
            long_run_variance: J::variable(0.045, 0),
            mean_reversion_speed: c(2.2),
            vol_of_var: c(0.38),
            horizon_years: c(1.),
        });
    let m = r.conditional_integrated_variance_mean;
    let v = r.conditional_integrated_variance_var;
    close(m.val, 0.04587479012046013);
    close(m.d1[0], 0.25933616388765257);
    close(m.d2[0][0], 3.083397899307046);
    close(v.val, 0.0003799392224900509);
    close(v.d1[0], -0.00038055174809627587);
    close(v.d2[0][0], 0.058829717989024755);
    close(r.exact_affine_drift_innovation.val, 0.02611720596055865);
    close(r.conditional_volatility_pct.val, 21.41840099551321);
    for (v0, vt, theta, k, sigma, t, mean, var) in [
        (
            0.035,
            0.04,
            0.05,
            1e-5,
            0.65,
            2.,
            0.3326851163551259,
            0.02189215598502973,
        ),
        (
            0.04,
            0.08,
            0.05,
            1.,
            0.55,
            0.0001,
            5.885744125736386e-6,
            1.4721454227771514e-15,
        ),
        (
            0.005,
            0.014,
            0.025,
            2.,
            0.1,
            1.,
            0.013732792838371182,
            6.112052530857384e-6,
        ),
        (0.04, 0.05, 0.045, 2., 0.5, 20., 0.9, 0.0534375),
        (
            0.,
            0.03,
            0.045,
            1.,
            0.55,
            1.,
            0.017056090377931425,
            0.0002601073880557418,
        ),
    ] {
        for (a, b) in [(v0, vt), (vt, v0)] {
            let r = evaluate_broadie_kaya_exact_affine_integrated_variance(
                &BroadieKayaAffineVarianceSpec {
                    initial_variance: a,
                    terminal_variance: b,
                    long_run_variance: theta,
                    mean_reversion_speed: k,
                    vol_of_var: sigma,
                    horizon_years: t,
                },
            );
            close(r.conditional_integrated_variance_mean / mean, 1.);
            close(r.conditional_integrated_variance_var / var, 1.);
        }
    }
}

#[test]
fn continuous_garch_dispersion_includes_all_reversion_and_diffusion_terms() {
    // Independent six-moment generator for 1, V, V², I, IV, I².
    // Includes both repeated roots xi² = kappa and xi² = 2 kappa.
    type J = Dual2<1>;
    let c = J::from_value;
    for (k, xi, t, mean, var, d1, d2) in [
        (
            2.4,
            0.85,
            1.,
            0.04572679488322353,
            0.00012618004219227665,
            0.0003293736308783106,
            0.0005556133722802313,
        ),
        (
            1.,
            1.,
            0.25,
            0.042691218793713716,
            0.00013220730964446671,
            0.0002804736883164793,
            0.0003478606979945252,
        ),
        (
            0.5,
            1.,
            2.,
            0.04420727664702866,
            0.000990942942119148,
            0.003006746905204681,
            0.008783263944223187,
        ),
        (
            0.,
            0.9,
            1.,
            0.042,
            0.0005907315607294486,
            0.0016130432060710142,
            0.0033610528690066533,
        ),
        (
            100.,
            0.85,
            3.,
            0.04798,
            5.536543734716252e-8,
            1.3074313507253845e-7,
            1.5604239155670505e-7,
        ),
        (
            2.4,
            0.,
            1.,
            0.04572679488322353,
            0.,
            0.,
            0.0003145730259781235,
        ),
    ] {
        let r = evaluate_javaheri_wilmott_haug_garch_volswap_convexity(
            &JavaheriWilmottHaugGarchVolSwapSpec {
                spot_instantaneous_variance: c(0.042),
                long_run_equilibrium_variance: c(0.048),
                variance_reversion_speed_kappa: c(k),
                garch_proportional_vol_of_var_xi: J::variable(xi, 0),
                swap_maturity_years: c(t),
            },
        );
        close(r.fair_variance_swap_strike.val, mean);
        close(r.integrated_variance_variance.val, var);
        close(r.integrated_variance_variance.d1[0], d1);
        close(r.integrated_variance_variance.d2[0][0], d2);
        close(
            r.fair_volatility_swap_strike.val,
            mean.sqrt() - var / (8. * mean * mean.sqrt()),
        );
    }
}

#[test]
fn regime_switching_respects_the_cir_and_frozen_target_limits() {
    // The same six-moment system, coupled by the Markov generator.
    for (k, xi, lambda, mean, deduction) in [
        (2.4, 0.38, 0.85, 0.048340239093785944, 0.008308930869670944),
        (0., 0.38, 0.85, 0.042, 0.02935832719453504),
        (2.4, 0., 0.85, 0.048340239093785944, 0.0020968754620681405),
        (2.4, 0.38, 0., 0.03578867519462745, 0.0077213306295808625),
    ] {
        let r = evaluate_swishchuk_markov_modulated_stochastic_vol_variance_swap(
            &SwishchukMarkovModulatedVarswapSpec {
                initial_instantaneous_variance: 0.042,
                calm_regime_long_run_variance: 0.032,
                stressed_regime_long_run_variance: 0.095,
                calm_to_stressed_transition_rate: lambda,
                variance_mean_reversion_speed: k,
                vol_of_variance: xi,
            },
        );
        close(r.fair_variance_swap_strike, mean);
        close(r.volatility_swap_convexity_correction, deduction);
        close(r.fair_volatility_swap_strike, mean.sqrt() - deduction);
    }
}

#[test]
fn power_weighted_ratio_matches_the_lognormal_moment_integral() {
    let v1: f64 = 0.048;
    let v2: f64 = 0.032;
    let rho = 0.55;
    let t = 1.5;
    let var = v1 + v2 - 2. * rho * (v1 * v2).sqrt();
    for p in [0., 1e-14, -2., 0.4, 1., 3.] {
        let r =
            evaluate_crosby_davis_ratio_generalized_variance_swap(&CrosbyDavisRatioVarswapSpec {
                primary_asset_variance: v1,
                numeraire_asset_variance: v2,
                cross_asset_correlation: rho,
                ratio_power_weight_p: p,
                maturity_years: t,
            });
        let mut adj = 0.;
        let gl = ql_math::quadrature::gauss_legendre(32);
        for (&node, &weight) in gl.nodes().iter().zip(gl.weights()) {
            let time = (1. + node) * 0.5 * t;
            let mu = 0.5 * (v2 - v1) * time;
            adj += 0.5 * weight * var * (p * mu + 0.5 * p * p * var * time).exp_m1();
        }
        close(r.unweighted_ratio_variance, var);
        close(r.power_weight_convexity_adjustment * 1e15, adj * 1e15);
        close(r.generalized_ratio_variance_strike, var + adj);
    }
}

#[test]
fn sticky_and_tanaka_reports_preserve_forward_smile_risk_and_tail_values() {
    type J = Dual2<1>;
    let c = J::from_value;
    for spot in [1e-12, 1., 1e12] {
        let s = J::variable(spot, 0);
        let skew = c(-0.15);
        let r = evaluate_gatheral_bergomi_sticky_vs_local_vol_delta(
            &GatheralBergomiStickyLocalVolDeltaSpec {
                spot_price: s,
                strike_price: c(spot),
                risk_free_rate: c(0.),
                dividend_yield: c(0.),
                forward_start_t1: c(0.01),
                maturity_t2: c(0.01),
                atm_vol: c(0.005),
                log_moneyness_skew_s0: skew,
                sv_mean_reversion_kappa: c(0.),
            },
        );
        close(
            r.bs_call_price.val / spot,
            black_scholes_price(1., 1., 0.005, 0.01, 0., 0., true),
        );
        close(r.bs_call_price.d1[0], r.sticky_delta_moneyness_delta.val);
        close(
            r.bs_call_price.d2[0][0] * spot,
            r.sticky_delta_moneyness_delta.d1[0] * spot,
        );
        assert_eq!(
            r.local_vol_forward_start_skew.into_parts(),
            c(0.).into_parts()
        );
        assert_eq!(
            r.stochastic_vol_forward_start_skew.into_parts(),
            skew.into_parts()
        );
    }
    let mut s = GatheralSsrTanakaStopLossSpec {
        spot_price_s0: 1.,
        strike_price_k: 0.1,
        risk_free_rate_r: 0.,
        atm_implied_vol_sigma0: 0.2,
        atm_skew_slope_dsigma_dk: -0.18,
        spot_vol_regression_beta: -0.18,
        maturity_years_t: 1.,
        rebalancing_steps_n: 256.,
    };
    let tail = evaluate_gatheral_ssr_tanaka_stop_loss_hedging(&s);
    // Positive time value survives even when the ITM call rounds to intrinsic.
    let put = black_scholes_price(1., 0.1, 0.2, 1., 0., 0., false);
    assert!(put > 0.);
    close(tail.tanaka_local_time_expected_cost / put, 1.);
    close(tail.discrete_stop_loss_slippage_std / put, 0.25);
    s.strike_price_k = 1.;
    for beta in [-0.18, 0., 0.15] {
        s.spot_vol_regression_beta = beta;
        let r = evaluate_gatheral_ssr_tanaka_stop_loss_hedging(&s);
        close(r.skew_stickiness_ratio_ssr, beta / (-0.18));
        close(
            r.minimum_variance_smile_delta,
            r.black_scholes_delta + r.black_scholes_vega * (beta + 0.18),
        );
    }
}

#[test]
fn svix_normalizes_cash_units_and_prices_the_power_utility_scenario() {
    // Separate integrations of puts and calls against 1, 1/K², K^(p-2).
    let mut s = MartinBondarenkoSimpleVarianceSvixSpec {
        forward_price_f0: 100.,
        risk_free_rate_r: 0.042,
        atm_volatility_sigma: 0.175,
        downside_skew_slope_psi: -0.18,
        crash_jump_intensity_lambda: 0.45,
        crash_log_jump_mean_mu_j: -0.14,
        relative_risk_aversion_gamma: 2.5,
        horizon_years_t: 0.25,
    };
    for f in [1e-120, 1., 100., 1e150] {
        s.forward_price_f0 = f;
        let r = evaluate_martin_bondarenko_simple_variance_svix_lower_bound(&s);
        close(r.simple_variance_svix_squared, 0.03850659971697099);
        close(r.log_contract_vix_squared, 0.04008901888537132);
        close(r.vix_minus_svix_crash_entropy_wedge, 0.0015824191684003313);
        close(r.martin_log_utility_ep_lower_bound, 0.03891304913921879);
        close(
            r.martin_generalized_equity_premium_bound,
            0.09335789908132922,
        );
    }
    s.relative_risk_aversion_gamma = 1.;
    let log = evaluate_martin_bondarenko_simple_variance_svix_lower_bound(&s);
    close(
        log.martin_generalized_equity_premium_bound,
        log.martin_log_utility_ep_lower_bound,
    );
    s.relative_risk_aversion_gamma = 0.;
    let neutral = evaluate_martin_bondarenko_simple_variance_svix_lower_bound(&s);
    close(neutral.martin_generalized_equity_premium_bound, 0.);
    s.relative_risk_aversion_gamma = -1.;
    let invalid = evaluate_martin_bondarenko_simple_variance_svix_lower_bound(&s);
    assert!(invalid.martin_generalized_equity_premium_bound.is_nan());
    close(
        invalid.martin_log_utility_ep_lower_bound,
        log.martin_log_utility_ep_lower_bound,
    );
    s.relative_risk_aversion_gamma = 1.;
    s.downside_skew_slope_psi = f64::NAN;
    let invalid = evaluate_martin_bondarenko_simple_variance_svix_lower_bound(&s);
    assert!(invalid.martin_generalized_equity_premium_bound.is_nan());
    assert!(invalid.simple_variance_svix_squared.is_nan());
}

#[test]
fn svix_flat_and_small_crash_limits_preserve_convexity() {
    type J = Dual2<1>;
    let c = J::from_value;
    let mut s = MartinBondarenkoSimpleVarianceSvixSpec {
        forward_price_f0: c(100.),
        risk_free_rate_r: c(0.),
        atm_volatility_sigma: c(0.2),
        downside_skew_slope_psi: c(0.),
        crash_jump_intensity_lambda: c(0.),
        crash_log_jump_mean_mu_j: c(-0.15),
        relative_risk_aversion_gamma: J::variable(1., 0),
        horizon_years_t: c(0.5),
    };
    let flat = evaluate_martin_bondarenko_simple_variance_svix_lower_bound(&s);
    close(flat.log_contract_vix_squared.val, 0.04);
    close(
        flat.simple_variance_svix_squared.val,
        0.02_f64.exp_m1() * 2.,
    );
    close(
        flat.martin_generalized_equity_premium_bound.d1[0],
        0.04 * 0.02_f64.exp(),
    );
    close(
        flat.martin_generalized_equity_premium_bound.d2[0][0],
        0.04 * 0.02 * 0.02_f64.exp(),
    );
    s.atm_volatility_sigma = c(0.);
    let zero = evaluate_martin_bondarenko_simple_variance_svix_lower_bound(&s);
    assert_eq!(
        zero.simple_variance_svix_squared.into_parts(),
        c(0.).into_parts()
    );
    assert_eq!(
        zero.martin_generalized_equity_premium_bound.into_parts(),
        c(0.).into_parts()
    );
    s.crash_jump_intensity_lambda = c(0.75);
    s.crash_log_jump_mean_mu_j = c(-1e-14);
    let tiny = evaluate_martin_bondarenko_simple_variance_svix_lower_bound(&s);
    close(tiny.simple_variance_svix_squared.val * 1e28, 0.75);
    close(tiny.vix_minus_svix_crash_entropy_wedge.val * 1e42, 0.5);
}

#[test]
fn svix_power_tilts_preserve_small_changes_and_overflowing_moment_ratios() {
    fn quote<T: Real>(gamma: T) -> T {
        let c = T::from_f64;
        evaluate_martin_bondarenko_simple_variance_svix_lower_bound(
            &MartinBondarenkoSimpleVarianceSvixSpec {
                forward_price_f0: c(100.),
                risk_free_rate_r: c(0.),
                atm_volatility_sigma: c(0.35),
                downside_skew_slope_psi: c(0.05),
                crash_jump_intensity_lambda: c(0.),
                crash_log_jump_mean_mu_j: c(-0.15),
                relative_risk_aversion_gamma: gamma,
                horizon_years_t: c(1.),
            },
        )
        .martin_generalized_equity_premium_bound
    }
    let active = |g| quote(Dual2::<1>::variable(g, 0));
    close(quote(1e-16) * 1e16, active(0.).d1[0]);
    // The entire tilted distribution lies in the flat right wing to
    // machine precision, though the two individual moments overflow.
    let rate = (0.35 + 0.05 * 2.5_f64.ln()).powi(2);
    let extreme = active(300.);
    close(extreme.val, (300. * rate).exp_m1());
    close(extreme.d1[0], rate * (300. * rate).exp());
    close(extreme.d2[0][0], rate * rate * (300. * rate).exp());
    let _guard = TapeScope::guard();
    let gamma = TapeScope::with_active(|t| t.input(300.));
    close(
        TapeScope::gradient_from(quote(gamma)).gradient(gamma),
        extreme.d1[0],
    );
}

#[test]
fn near_stationary_bridge_innovations_resolve_both_horizons() {
    for (t, innovation) in [(1e-8, 5.624999369824217e-17), (1., 4.357583124363568e-14)] {
        let r = evaluate_broadie_kaya_exact_affine_integrated_variance(
            &BroadieKayaAffineVarianceSpec {
                initial_variance: 0.04,
                terminal_variance: 0.04,
                long_run_variance: 0.04,
                mean_reversion_speed: 15.,
                vol_of_var: 0.9,
                horizon_years: t,
            },
        );
        close(r.exact_affine_drift_innovation / innovation, 1.);
    }
}

#[test]
fn bridge_checks_its_parameters_before_evaluating_bessel_counts() {
    let mut s = BroadieKayaAffineVarianceSpec {
        initial_variance: 0.04,
        terminal_variance: 0.04,
        long_run_variance: f64::NAN,
        mean_reversion_speed: 1.,
        vol_of_var: 1e-222,
        horizon_years: 1.,
    };
    let evaluate = evaluate_broadie_kaya_exact_affine_integrated_variance;
    assert!(evaluate(&s).conditional_integrated_variance_mean.is_nan());
    s.long_run_variance = 0.04;
    s.vol_of_var = 0.;
    close(evaluate(&s).conditional_integrated_variance_mean, 0.04);
    s.terminal_variance = 0.05;
    assert!(evaluate(&s).conditional_integrated_variance_mean.is_nan());
    s.vol_of_var = 0.4;
    s.horizon_years = -1.;
    assert!(evaluate(&s).conditional_integrated_variance_var.is_nan());
}

#[test]
fn bridge_variance_preserves_reverse_risk_in_the_bessel_order() {
    let _guard = TapeScope::guard();
    let c = TapeVar::from_f64;
    let theta = TapeScope::with_active(|t| t.input(0.045));
    let r =
        evaluate_broadie_kaya_exact_affine_integrated_variance(&BroadieKayaAffineVarianceSpec {
            initial_variance: c(0.042),
            terminal_variance: c(0.05),
            long_run_variance: theta,
            mean_reversion_speed: c(2.2),
            vol_of_var: c(0.38),
            horizon_years: c(1.),
        });
    close(
        TapeScope::gradient_from(r.conditional_integrated_variance_var).gradient(theta),
        -0.00038055174809627587,
    );
}

#[test]
fn quote_scales_survive_when_their_intermediate_squares_do_not() {
    for size in [1e-200, 1e200] {
        let r = evaluate_buehler_consistent_double_exponential_variance_curve(
            &BuehlerVarianceCurveSpec {
                short_variance_xi0: 0.04,
                long_variance_xi_inf: 0.04,
                hump_variance_amplitude_xi_hump: 0.,
                fast_mean_reversion_kappa1: 0.,
                slow_mean_reversion_kappa2: 0.,
                fast_factor_vol_of_vol_omega1: size,
                slow_factor_vol_of_vol_omega2: 0.5 * size,
                factor_correlation_rho12: -0.5,
                maturity_years_t: 0.5,
            },
        );
        close(r.effective_variance_swap_vol_of_vol / size, 0.75_f64.sqrt());
    }
    let loc = evaluate_gatheral_jacquier_svi_calendar_and_butterfly_arbitrage(
        &GatheralJacquierSviSurfaceArbitrageSpec {
            log_moneyness_k: 0.,
            svi_level_a: 0.04,
            svi_slope_b: 0.1,
            svi_correlation_rho: 0.,
            svi_center_m: 0.,
            svi_smoothness_sigma: 1e-120,
            maturity_years_t1: 1.,
            calendar_variance_growth_dw_dt: 5e-282,
        },
    );
    close(loc.dupire_local_volatility * 1e200, 1.);
    let flat = evaluate_carr_madan_neuberger_log_contract_variance_replication(
        &CarrMadanNeubergerLogContractReplicationSpec {
            atm_implied_volatility_sigma: 1e-180,
            smile_skew_slope_psi: 0.,
            smile_wing_curvature_kappa: 0.,
            strike_grid_spacing_dk: 0.025,
            discrete_rebalancing_count_n: 2.,
            maturity_years_t: 1.,
        },
    );
    close(flat.discrete_replication_rmse * 1e180, 0.0125);
}

#[test]
fn jump_swaps_use_the_diffusion_volatility_at_zero_horizon() {
    let v =
        evaluate_gatheral_varswap_log_strip_tail_truncation(&GatheralVarSwapTruncationJumpSpec {
            forward_price_f0: 100.,
            diffusive_vol_sigma: 0.2,
            lower_cutoff_moneyness_kl_over_f: 0.8,
            upper_cutoff_moneyness_ku_over_f: 1.2,
            jump_intensity_lambda_j: 0.5,
            mean_jump_log_size_mu_j: -0.12,
            jump_log_vol_sigma_j: 0.08,
            maturity_years_t: 0.,
        });
    close(v.total_fair_variance_swap_strike, 0.0504);
    close(v.fair_volatility_swap_convexity_adjusted, 0.2);
}

#[test]
fn log_characteristic_variance_ignores_drift_and_resolves_touching_frequencies() {
    type J = Dual2<2>;
    let c = J::from_value;
    let base = TodorovOptionImpliedSpotVolatilityJumpSpec {
        short_tenor_years_tau: c(0.0625),
        characteristic_wavenumber_u: c(2.),
        empirical_log_characteristic_modulus_l_u: c(0.1),
        high_frequency_wavenumber_ratio_k: J::variable(1., 0),
        jump_activity_blumenthal_getoor_beta: J::variable(1., 1),
        tail_jump_intensity_scale_c_j: c(0.02),
        risk_free_rate_r: c(-0.2),
    };
    // beta=1 makes the scenario weight k/(1+k), including at k=1.
    for k in [1., 1_f64.next_up(), 1.7] {
        let v = evaluate_todorov_characteristic_option_spot_volatility(
            &TodorovOptionImpliedSpotVolatilityJumpSpec {
                high_frequency_wavenumber_ratio_k: J::variable(k, 0),
                ..base
            },
        );
        let b = v.jump_levy_characteristic_bias;
        close(b.val, 0.01 * k / (1. + k));
        close(b.d1[0], 0.01 / (1. + k).powi(2));
        close(b.d2[0][0], -0.02 / (1. + k).powi(3));
        close(v.jump_robust_spot_variance.val, (0.1 - b.val) / 2.);
    }
    for beta in [2., 2_f64.next_down()] {
        let b = evaluate_todorov_characteristic_option_spot_volatility(
            &TodorovOptionImpliedSpotVolatilityJumpSpec {
                jump_activity_blumenthal_getoor_beta: J::variable(beta, 1),
                ..base
            },
        )
        .jump_levy_characteristic_bias;
        close(b.val * 1e16, 0.04 * (2. - beta) * 1e16);
        close(b.d1[1], -0.04);
        close(b.d2[0][1], -0.04);
    }
    let pure = evaluate_todorov_characteristic_option_spot_volatility(
        &TodorovOptionImpliedSpotVolatilityJumpSpec {
            short_tenor_years_tau: c(1e-10),
            characteristic_wavenumber_u: c(1e-3),
            empirical_log_characteristic_modulus_l_u: c(2e-8),
            tail_jump_intensity_scale_c_j: c(0.),
            risk_free_rate_r: J::variable(0.25, 0),
            ..base
        },
    );
    close(pure.uncorrected_characteristic_variance.val, 0.04);
    close(pure.jump_robust_spot_volatility.val, 0.2);
    assert_eq!(pure.jump_robust_spot_volatility.d1, [0.; 2]);
}

#[test]
fn signed_jump_premia_vanish_for_equal_measures() {
    let base = BollerslevTodorovJumpTailFearPremiumSpec {
        physical_left_tail_scale_phi_minus_p: 0.01,
        risk_neutral_left_tail_scale_phi_minus_q: 0.01,
        physical_right_tail_scale_phi_plus_p: 0.,
        risk_neutral_right_tail_scale_phi_plus_q: 0.,
        left_tail_decay_exponent_alpha_minus: 2.1,
        right_tail_decay_exponent_alpha_plus: 2.1,
        tail_jump_cutoff_k0: 0.0025,
        diffusive_variance_risk_premium_vrp_c: -0.003,
    };
    let r = evaluate_bollerslev_todorov_jump_tail_fear_premium(&base);
    assert_eq!(r.total_variance_risk_premium, -0.003);
    assert_eq!(r.bollerslev_todorov_fear_index, 0.);
    let r = evaluate_bollerslev_todorov_jump_tail_fear_premium(
        &BollerslevTodorovJumpTailFearPremiumSpec {
            risk_neutral_left_tail_scale_phi_minus_q: 0.005,
            risk_neutral_right_tail_scale_phi_plus_q: 0.005,
            ..base
        },
    );
    close(
        r.left_tail_jump_variance_risk_premium,
        -0.1 * 0.0025_f64.powf(-0.1),
    );
    close(r.total_variance_risk_premium, -0.003);
    close(
        r.bollerslev_todorov_fear_index,
        2. * r.left_tail_jump_variance_risk_premium,
    );
    let r = evaluate_todorov_jump_driven_variance_risk_premium(
        &TodorovJumpDrivenVarianceRiskPremiumConfig {
            continuous_spot_variance: 0.03,
            jump_intensity_state: 0.,
            physical_mean_squared_jump: 0.1,
            jump_fear_pricing_tilt: 0.2,
            jump_intensity_mean_reversion: 1.,
            continuous_vrp_wedge: 0.,
        },
    );
    assert_eq!(r.jump_vrp_share, 0.);
}

#[test]
fn risk_prices_can_be_absent_and_small_tilts_remain_visible() {
    let r = evaluate_christoffersen_heston_jacobs_variance_dependent_kernel(
        &ChristoffersenHestonJacobsVarianceKernelSpec {
            equity_risk_aversion_gamma: 0.,
            variance_preference_xi: 0.,
            spot_variance_v0: 0.04,
            variance_of_variance_sigma_v: 0.5,
            return_variance_correlation_rho: -1.,
            physical_mean_reversion_kappa_p: 0.,
            standardized_log_return_z: 1.,
        },
    );
    assert_eq!(r.variance_risk_premium_wedge, 0.);
    assert_eq!(r.risk_neutral_mean_reversion_kappa_q, 0.);
    assert_eq!(r.state_price_density_kernel_ratio, 1.);
    let r = evaluate_drechsler_yaron_uncertainty_jump_variance_premium(
        &DrechslerYaronUncertaintyJumpVrpSpec {
            spot_macro_variance_sigma2: 0.05,
            jump_intensity_variance_slope_l1: 2.,
            effective_jump_risk_aversion_gamma: 1e-18,
            mean_variance_jump_size_mu_j: 0.5,
            growth_jump_volatility_sigma_jx: 0.,
            market_variance_leverage_beta: 2.,
        },
    );
    close(r.drechsler_yaron_variance_risk_premium * 1e18, 0.1);
    let cfg = DewBeckerGiglioForwardVarianceSpec {
        spot_variance: 0.04,
        long_run_variance: 0.04,
        realized_variance_shock_price: 0.,
        forward_variance_news_price: 0.,
        forward_horizon_months: 0.,
    };
    let r = evaluate_dew_becker_giglio_le_rodriguez_forward_variance_claim(&cfg);
    close(r.forward_variance_swap_strike, 0.04);
    assert_eq!(r.front_month_premium_concentration, 0.);
    let r = evaluate_dew_becker_giglio_le_rodriguez_forward_variance_claim(
        &DewBeckerGiglioForwardVarianceSpec {
            forward_variance_news_price: -1e-30,
            ..cfg
        },
    );
    close(r.forward_variance_claim_sharpe * 1e30, 1.);
    close(r.front_month_premium_concentration, 0.2);
}

#[test]
fn standardized_third_moments_keep_small_and_large_variance_units() {
    for s in [1e-100_f64, 1e-6, 1., 1e102] {
        let cubic = s * s * s;
        let r = evaluate_neuberger_realized_skewness_third_moment_swap(
            &NeubergerRealizedSkewnessSwapSpec {
                realized_return_cubed_sum: 0.5 * cubic,
                variance_return_cov_sum: -cubic,
                implied_third_moment: -cubic,
                realized_variance: s * s,
                implied_variance: s * s,
            },
        );
        close(r.realized_skewness, -2.5);
        close(r.implied_skewness, -1.);
        close(r.skewness_risk_premium, -1.5);
    }
    let r =
        evaluate_kozhan_neuberger_schneider_skew_risk_premium(&KozhanNeubergerSchneiderSkewSpec {
            implied_log_variance_swap_q: 2e-6,
            implied_entropy_variance_swap_q: 1.5e-6,
            realized_log_variance_p: 1e-6,
            realized_return_skewness_p: -0.9,
            leverage_correlation_rho: -1.,
        });
    close(r.implied_cubic_skew_rate_q, -1.5e-6);
    close(r.variance_risk_premium_bps, 0.01);
}

#[test]
fn expected_variance_term_uses_the_supplied_maturity_and_zero_speeds() {
    type J = Dual2<1>;
    let c = J::from_value;
    let base = AitSahaliaKaramanManciniVarSwapTermSpec {
        fast_variance_factor: c(0.01),
        slow_variance_factor: c(0.02),
        risk_neutral_jump_variance: c(0.),
        fast_mean_reversion_q: c(3.),
        slow_mean_reversion_q: c(0.),
        maturity_years: J::variable(0., 0),
    };
    // The drift per factor uses half of each scenario target.
    for t in [0., 1e-20] {
        let r = evaluate_ait_sahalia_karaman_mancini_varswap_term_structure(
            &AitSahaliaKaramanManciniVarSwapTermSpec {
                maturity_years: J::variable(t, 0),
                ..base
            },
        );
        close(r.variance_swap_strike.val, 0.03);
        close(r.variance_swap_strike.d1[0], 0.014 * 1.5);
        close(r.variance_swap_strike.d2[0][0], -0.014 * 3.);
        let slope = 0.014 * 1.5 - 0.006 * 1.35 * 1.5;
        close(r.term_variance_risk_premium.d1[0], slope);
        close(r.term_variance_risk_premium.val * 1e20, slope * t * 1e20);
        assert_eq!(r.jump_vrp_share.val, 0.);
    }
    let r = evaluate_ait_sahalia_karaman_mancini_varswap_term_structure(
        &AitSahaliaKaramanManciniVarSwapTermSpec {
            risk_neutral_jump_variance: c(1e-20),
            ..base
        },
    );
    close(r.term_variance_risk_premium.val * 1e20, 0.62);
    close(r.jump_vrp_share.val, 1.);
}

#[test]
fn downside_shares_and_quarterly_vix_forecasts_use_the_declared_units() {
    for s in [0., 1e-150, 1., 1e160] {
        let v = evaluate_feunou_jahan_parvar_okou_downside_variance_risk_premium(
            &FeunouJahanParvarOkouDownsideVrpConfig {
                risk_neutral_downside_variance: 2. * s,
                risk_neutral_upside_variance: 0.,
                physical_expected_downside_semivariance: 0.,
                physical_expected_upside_semivariance: s,
                downside_vrp_return_loading: 1.,
            },
        );
        close(v.downside_premium_share, if s == 0. { 0. } else { 2. / 3. });
        close(v.total_variance_risk_premium, s);
    }
    let v = evaluate_bekaert_hoerova_vix_variance_premium_decomposition(
        &BekaertHoerovaVixDecompositionConfig {
            vix_squared: 0.002,
            continuous_realized_variance: 0.,
            jump_variation_component: 0.,
            downside_leverage_semivariance: 0.,
            vrp_return_loading: -1.,
        },
    );
    let cv = 0.0018 + 0.14 * 0.002;
    close(v.conditional_physical_variance, cv);
    close(v.variance_risk_premium, 0.002 - cv);
    close(
        v.expected_equity_excess_return_bps,
        1e4 * (0.035 - (0.002 - cv) * (-0.28_f64).exp() + 0.35 * cv * (-0.1_f64).exp()),
    );
    assert_eq!(
        v.expected_equity_excess_return_bps,
        v.horizon_expected_return_profile_bps[1]
    );
}

#[test]
fn rough_skew_obeys_the_power_law_below_one_percent_of_a_year() {
    type J = Dual2<2>;
    let c = J::from_value;
    let h = J::variable(0.01, 0);
    let t = J::variable(1e-5, 1);
    let v = evaluate_gatheral_jaisson_rosenbaum_rough_volatility_scaling(
        &GatheralJaissonRosenbaumRoughVolConfig {
            hurst_exponent: h,
            vol_of_vol_nu: c(0.01),
            spot_instantaneous_vol: c(0.008),
            spot_vol_correlation_rho: c(1.),
            time_to_maturity: t,
        },
    );
    let skew = v.short_dated_atm_skew_explosion;
    close(skew.val, 0.01 * 1.002 * t.val.powf(-0.49));
    close(skew.d1[0], skew.val * t.val.ln());
    close(skew.d1[1], -0.49 * skew.val / t.val);
    close(skew.d2[0][1], skew.val * (1. - 0.49 * t.val.ln()) / t.val);
}

#[test]
fn affine_variance_call_recovers_cir_moments_and_fixed_strike_limits() {
    type J = Dual2<1>;
    let c = J::from_value;
    let base = KallsenMuhleKarbeVossVarianceOptionSpec {
        initial_instantaneous_variance: c(0.04),
        long_run_mean_variance: c(0.04),
        vol_of_variance_eta: J::variable(0., 0),
        jump_quartic_cumulant_k4: c(0.),
        variance_option_strike: c(0.04),
    };
    // With V0=theta the integrated-noise weight is
    // theta * integral_0^1 ((1-exp(-2u))/2)^2 du.
    let m = 0.04;
    let unit = m * (1. + (-2_f64).exp_m1() - (-4_f64).exp_m1() / 4.) / 4.;
    for eta in [0., 1e-200, 0.42] {
        let v = evaluate_kallsen_muhle_karbe_voss_affine_variance_option(
            &KallsenMuhleKarbeVossVarianceOptionSpec {
                vol_of_variance_eta: J::variable(eta, 0),
                ..base
            },
        );
        let q = v.second_cumulant_variance_of_variance;
        close(v.first_cumulant_expected_variance.val, m);
        close(q.val, eta * eta * unit);
        close(q.d2[0][0], 2. * unit);
        close(v.discrete_sampling_variance_bias_bps.val, 150. * q.val);
        let price = v.variance_call_option_price;
        if eta < 1e-150 {
            close(price.d1[0], 100. * unit.sqrt() * 0_f64.norm_pdf());
            close(price.val * 1e200, price.d1[0] * (eta * 1e200));
        } else {
            // For a matched lognormal the ATM call is m(2Φ(s/2)−1).
            let s = (q.val / (m * m)).ln_1p().sqrt();
            close(price.val, 100. * m * (2. * (s * 0.5).norm_cdf() - 1.));
        }
    }
    let v = evaluate_kallsen_muhle_karbe_voss_affine_variance_option(
        &KallsenMuhleKarbeVossVarianceOptionSpec {
            initial_instantaneous_variance: c(0.02),
            jump_quartic_cumulant_k4: c(0.0004),
            variance_option_strike: c(0.),
            ..base
        },
    );
    let target = 0.04 - 0.01 * (-(-2_f64).exp_m1()) + 0.01;
    close(v.first_cumulant_expected_variance.val, target);
    close(v.second_cumulant_variance_of_variance.val, 0.0004);
    close(v.discrete_sampling_variance_bias_bps.val, 0.38);
    close(v.variance_call_option_price.val, 100. * target);
}

#[test]
fn simultaneous_jumps_respect_variance_call_cash_bounds_and_uplift() {
    let base = SeppSvjjRealizedVarianceOptionSpec {
        diffusive_expected_variance: 0.04,
        simultaneous_jump_intensity: 0.,
        mean_squared_return_jump: 0.01,
        mean_variance_jump_size: 0.02,
        variance_option_strike: 0.,
    };
    for intensity in [0., 1e-18, 1.25] {
        let mean = 0.04 + intensity * 0.0224;
        let q0 = 0.18 * 0.04 * 0.04;
        let jump = intensity * 0.00082;
        let q = q0 + jump;
        for k in [0., 0.01, mean, 0.2] {
            let r =
                evaluate_sepp_svjj_realized_variance_option(&SeppSvjjRealizedVarianceOptionSpec {
                    simultaneous_jump_intensity: intensity,
                    variance_option_strike: k,
                    ..base
                });
            close(r.svjj_variance_swap_strike, mean);
            close(r.realized_variance_variance, q);
            close(
                r.jump_vol_of_var_uplift_bps * 1e18,
                1e22 * jump / (q.sqrt() + q0.sqrt()),
            );
            assert!(r.variance_call_value_pts >= 100. * (mean - k).max(0.) - 1e-13);
            assert!(r.variance_call_value_pts <= 100. * mean + 1e-13);
            if k == 0. {
                close(r.variance_call_value_pts, 100. * mean);
            }
            if k == mean {
                let s = (q / (mean * mean)).ln_1p().sqrt();
                close(
                    r.variance_call_value_pts,
                    100. * mean * (2. * (s * 0.5).norm_cdf() - 1.),
                );
            }
        }
    }
}

#[test]
fn variance_options_retain_right_curvature_at_small_dispersion() {
    type J = ql_ad::Jet1<Dual2<1>>;
    let c = J::from_f64;
    let phi = 0_f64.norm_pdf();
    let b = 1. / 0.12_f64.sqrt();
    for eta in [0., 1e-10, 1e-8] {
        let v = evaluate_keller_ressel_muhle_karbe_variance_option_asymptotics(
            &KellerResselMuhleKarbeVarianceOptionSpec {
                expected_integrated_variance: c(0.04),
                variance_strike: c(0.04),
                vol_of_variance_eta: J::variable(Dual2::variable(eta, 0)),
                variance_mean_reversion: c(0.),
                maturity_years: c(1.),
            },
        );
        // r=b*eta. Width = r-r³/4+O(r⁵), call = 4 φ(0) (r-7r³/24+O(r⁵)).
        let width = v.implied_variance_volatility;
        let price = v.variance_call_price_pts;
        for (z, d3) in [(width, -1.5 * b.powi(3)), (price, -7. * phi * b.powi(3))] {
            close(z.v.d2[0][0], eta * d3);
            close(z.dv.d2[0][0], d3);
        }
    }
}

#[test]
fn sepp_uplift_and_call_preserve_variance_units() {
    type D = Dual2<1>;
    let c = D::from_value;
    let price = |scale| {
        evaluate_sepp_svjj_realized_variance_option(&SeppSvjjRealizedVarianceOptionSpec {
            diffusive_expected_variance: c(0.04 * scale),
            simultaneous_jump_intensity: D::variable(1.25, 0),
            mean_squared_return_jump: c(0.01 * scale),
            mean_variance_jump_size: c(0.02 * scale),
            variance_option_strike: c(0.068 * scale),
        })
    };
    let base = price(1.);
    for scale in [1e-180, 1e180] {
        let x = price(scale);
        for (u, v) in [
            (x.variance_call_value_pts, base.variance_call_value_pts),
            (
                x.jump_vol_of_var_uplift_bps,
                base.jump_vol_of_var_uplift_bps,
            ),
        ] {
            close(u.val / scale, v.val);
            close(u.d1[0] / scale, v.d1[0]);
            close(u.d2[0][0] / scale, v.d2[0][0]);
        }
    }
}

#[test]
fn compensated_log_variance_futures_ignore_spot_leverage() {
    type D = Dual2<2>;
    let c = D::from_value;
    for lambda in [0., 1.25] {
        // Sum the compensated half-power payoff over the positive-jump counts.
        let mut term = (-0.25_f64 * lambda * (1. + 0.28_f64.exp())).exp();
        let mut sum = term;
        for j in 1..36 {
            term *= lambda * 0.5 * 0.14_f64.exp() / j as f64;
            sum += term;
        }
        let exact = 0.044_f64.sqrt() * (-0.25_f64 * 0.62 * 0.62 / 8.).exp() * sum;
        for rho in [-1., 0., 1.] {
            let v = evaluate_cont_kokholm_spot_variance_levy_varswap(&ContKokholmLevyVarSwapSpec {
                initial_forward_variance_swap: c(0.044),
                diffusive_vol_of_variance: c(0.62),
                variance_jump_intensity: D::variable(lambda, 0),
                mean_variance_jump_size: c(0.28),
                co_jump_leverage_correlation: D::variable(rho, 1),
            });
            let f = v.fair_vix_futures_rate;
            let load = -0.25 * 0.14_f64.exp_m1().powi(2);
            close(f.val, exact);
            close(f.d1[0], exact * load);
            close(f.d2[0][0], exact * load * load);
            assert_eq!(f.d1[1], 0.);
            assert_eq!(f.d2[0][1], 0.);
        }
    }
}

#[test]
fn jump_intensity_scales_the_moment_before_it_overflows() {
    // κ = λ(exp(μ)−1) is finite even though exp(μ) overflows.
    let lambda = 1e-312_f64;
    let v = evaluate_cont_kokholm_spot_variance_levy_varswap(&ContKokholmLevyVarSwapSpec {
        initial_forward_variance_swap: 0.04,
        diffusive_vol_of_variance: 0.,
        variance_jump_intensity: lambda,
        mean_variance_jump_size: 720.,
        co_jump_leverage_correlation: 0.,
    });
    let jump = (lambda.ln() + 720.).exp();
    close(v.levy_variance_jump_compensator, jump);
    close(v.fair_vix_futures_rate, 0.2 * (-0.25 * jump).exp());
    // E[J²] = 1e200 with intensity 1e−300 gives a unit-price variance
    // contribution of 2e100. Its square root and call price remain finite.
    let r = evaluate_sepp_svjj_realized_variance_option(&SeppSvjjRealizedVarianceOptionSpec {
        diffusive_expected_variance: 0.04,
        simultaneous_jump_intensity: 1e-300,
        mean_squared_return_jump: 1e200,
        mean_variance_jump_size: 0.,
        variance_option_strike: 0.04,
    });
    close(r.realized_variance_variance, 2e100);
    close(r.jump_vol_of_var_uplift_bps, 2_f64.sqrt() * 1e54);
    close(r.variance_call_value_pts, 4.);
    let disabled = |jump| {
        evaluate_sepp_svjj_realized_variance_option(&SeppSvjjRealizedVarianceOptionSpec {
            diffusive_expected_variance: 4e-182,
            simultaneous_jump_intensity: 0.,
            mean_squared_return_jump: jump,
            mean_variance_jump_size: 0.,
            variance_option_strike: 4e-182,
        })
    };
    assert_eq!(disabled(1e200), disabled(0.));
    assert!(disabled(0.).variance_call_value_pts > 0.);
}

#[test]
fn cev_reduces_to_the_heston_kernel_and_zero_reversion_limit() {
    let base = KaeckAlexanderNonAffineVarSwapSpec {
        initial_variance: 0.04,
        long_run_variance: 0.04,
        mean_reversion_speed: 0.,
        vol_of_var_scale: 0.2,
        variance_cev_elasticity: 0.5,
    };
    for speed in [0., 1e-10, 2.1, 100.] {
        for gamma in [0.5, 0.9] {
            let r = evaluate_kaeck_alexander_non_affine_variance_swap(
                &KaeckAlexanderNonAffineVarSwapSpec {
                    mean_reversion_speed: speed,
                    variance_cev_elasticity: gamma,
                    ..base
                },
            );
            let w = if speed < 1e-6 {
                1. / 3. - speed * 0.25
            } else {
                (1. + 2. * (-speed).exp_m1() / speed - (-2. * speed).exp_m1() / (2. * speed))
                    / (speed * speed)
            };
            let variance = 0.04 * 0.04_f64.powf(2. * gamma) * w;
            close(r.fair_varswap_vol_pct, 20.);
            close(r.integrated_variance_std, variance.sqrt());
            close(r.fair_volswap_vol_pct, 20. - 100. * variance / 0.064);
            close(
                r.non_affine_convexity_wedge_bps,
                1e4 * (0.0016 * w - variance) / 0.064,
            );
        }
    }
    let r =
        evaluate_kaeck_alexander_non_affine_variance_swap(&KaeckAlexanderNonAffineVarSwapSpec {
            vol_of_var_scale: 0.,
            initial_variance: 1e-8,
            ..base
        });
    close(r.fair_volswap_vol_pct, 0.01);
    close(r.fair_varswap_vol_pct, 0.01);
    assert_eq!(r.integrated_variance_std, 0.);
}

#[test]
fn levy_forward_variance_keeps_zero_jumps_and_signed_correlation() {
    let base = ContKokholmLevyVarSwapSpec {
        initial_forward_variance_swap: 0.04,
        diffusive_vol_of_variance: 0.,
        variance_jump_intensity: 0.,
        mean_variance_jump_size: 0.2,
        co_jump_leverage_correlation: 0.,
    };
    let v = evaluate_cont_kokholm_spot_variance_levy_varswap(&base);
    close(v.fair_vix_futures_rate, 0.2);
    assert_eq!(v.levy_variance_jump_compensator, 0.);
    assert_eq!(v.vix_option_upward_skew, 0.);
    assert_eq!(v.index_option_cojump_skew, 0.);
    for rho in [-1., 0., 1.] {
        let v = evaluate_cont_kokholm_spot_variance_levy_varswap(&ContKokholmLevyVarSwapSpec {
            diffusive_vol_of_variance: 0.4,
            variance_jump_intensity: 2.,
            mean_variance_jump_size: 1e-20,
            co_jump_leverage_correlation: rho,
            ..base
        });
        close(v.levy_variance_jump_compensator * 1e20, 2.);
        close(v.index_option_cojump_skew, rho);
        close(v.vix_option_upward_skew * 1e20, 1.5);
        assert!(v.fair_vix_futures_rate <= 0.2);
    }
}

#[test]
fn discrete_dividend_expansion_keeps_cash_units_and_the_payment_window() {
    type J = Dual2<1>;
    let c = J::from_value;
    let base = LittlePantDiscreteDivVarswapSpec {
        spot_price: c(0.01),
        diffusive_volatility: c(0.2),
        discrete_cash_dividend: J::variable(0., 0),
        ex_dividend_time: c(0.25),
        risk_free_rate: c(0.),
        maturity_years: c(0.5),
    };
    let v = evaluate_little_pant_discrete_dividend_varswap_pde(&base);
    close(v.total_fair_variance_strike.val, 0.04);
    // E[log²(1-D/S)] ~ (D/F)² (1 + 3σ²t) at small D in this expansion.
    close(
        v.total_fair_variance_strike.d2[0][0],
        2. * 1.03 / (0.01 * 0.01 * 0.5),
    );
    for ratio in [1e-18_f64, 0.03, 0.75] {
        let v =
            evaluate_little_pant_discrete_dividend_varswap_pde(&LittlePantDiscreteDivVarswapSpec {
                discrete_cash_dividend: c(0.01 * ratio),
                diffusive_volatility: c(0.),
                ..base
            });
        let jump = (-ratio).ln_1p().powi(2) * 2.;
        close(v.total_fair_variance_strike.val / jump, 1.);
        close(v.discrete_dividend_jump_variance_pts.val / jump, 10000.);
        close(v.fair_volatility_strike_pct.val / jump.sqrt(), 100.);
    }
    for t in [0., 1.] {
        let v =
            evaluate_little_pant_discrete_dividend_varswap_pde(&LittlePantDiscreteDivVarswapSpec {
                discrete_cash_dividend: c(0.005),
                ex_dividend_time: c(t),
                ..base
            });
        close(v.total_fair_variance_strike.val, 0.04);
    }
    let v = evaluate_little_pant_discrete_dividend_varswap_pde(&LittlePantDiscreteDivVarswapSpec {
        discrete_cash_dividend: c(0.01),
        ..base
    });
    assert!(v.total_fair_variance_strike.val.is_nan());
}

#[test]
fn log_contract_and_forward_smile_keep_the_input_clock() {
    for step in [0., 1e-10, 1e-5] {
        let v = evaluate_neuberger_log_contract_realized_variance_aggregation(
            &NeubergerLogContractSpec {
                forward_price: 1e-180,
                reference_strike: 1e180,
                log_contract_volatility: 0.2,
                return_skewness: -0.75,
                rehedging_step_years: step,
                maturity_years: 1e-5,
            },
        );
        close(
            v.continuous_log_contract_rate,
            0.04 + 720. * 10f64.ln() / 1e-5,
        );
        close(v.third_moment_skew_bias, -0.002 * step.sqrt());
        close(
            v.discrete_rehedging_tracking_error,
            0.04 * (2. * step / 1e-5).sqrt(),
        );
    }
    let input = JacquierRoomeForwardSmileSpec {
        forward_start_date_years: 0.,
        forward_tenor_years: 1e-4,
        long_run_variance_theta: 0.04,
        vol_of_variance_xi: 0.3,
        spot_vol_correlation_rho: -1.,
        forward_log_moneyness: 0.,
    };
    let v = evaluate_jacquier_roome_forward_start_implied_vol_asymptotics(&input);
    close(v.forward_atm_implied_volatility, 0.2);
    close(v.forward_smile_skew_slope, -0.375);
    let v = evaluate_jacquier_roome_forward_start_implied_vol_asymptotics(
        &JacquierRoomeForwardSmileSpec {
            forward_start_date_years: 1.,
            vol_of_variance_xi: 0.,
            forward_log_moneyness: 0.25,
            ..input
        },
    );
    close(v.forward_start_implied_volatility, 0.2);
    assert_eq!(v.forward_smile_skew_slope, 0.);
    assert_eq!(v.forward_smile_curvature, 0.);
}

#[test]
fn hyperbolic_smile_reports_the_actual_signed_density_margin() {
    type J = Dual2<1>;
    let c = J::from_value;
    let mut negative = false;
    for (z, nu, tau) in [(0., 0., 1e-8), (-0.85, 0.42, 0.045), (12., 1., 0.4)] {
        let v = evaluate_carr_pelts_convexity_free_implied_volatility_surface(
            &CarrPeltsConvexityFreeVolSpec {
                atm_total_variance_clock: c(tau),
                standardized_moneyness_z: J::variable(z, 0),
                left_tail_asymmetry_alpha: c(0.28),
                wing_convexity_nu: c(nu),
                maturity_years: c(1e-4),
            },
        );
        let w = v.no_arbitrage_total_variance;
        let p = w.d1[0] / tau.sqrt();
        let q = w.d2[0][0] / tau;
        let g = (1. - z * tau.sqrt() * p / (2. * w.val)).powi(2)
            - p * p * (1. / w.val + 0.25) * 0.25
            + q * 0.5;
        close(v.butterfly_positivity_margin.val, g);
        close(v.carr_pelts_implied_volatility.val, (w.val / 1e-4).sqrt());
        negative |= g < 0.;
    }
    assert!(negative);
}

#[test]
fn integrated_variance_cumulants_match_the_polynomial_generator() {
    // Independent matrix exponential on V^i I^j, i+j<=3,
    // where I is integrated variance, V0=theta=E[I]/T.
    for (k, sd, skew, call, vol) in [
        (
            0.,
            0.02352728911994183,
            0.9206330525194609,
            0.6626829520265883,
            0.681727455244306,
        ),
        (
            1.85,
            0.017104887842966793,
            0.8110316607548078,
            0.4394314681198823,
            0.5089374829806298,
        ),
        (
            5.,
            0.011107118236623135,
            0.6356759742488617,
            0.22411056526999462,
            0.3366487871025453,
        ),
    ] {
        let base = KellerResselMuhleKarbeVarianceOptionSpec {
            expected_integrated_variance: 0.046,
            variance_strike: 0.052,
            vol_of_variance_eta: 0.38,
            variance_mean_reversion: k,
            maturity_years: 0.5,
        };
        let v = evaluate_keller_ressel_muhle_karbe_variance_option_asymptotics(&base);
        close(v.integrated_variance_std, sd);
        close(v.laplace_cumulant_skewness, skew);
        close(v.variance_call_price_pts, call);
        close(v.implied_variance_volatility, vol);
        let v = evaluate_keller_ressel_muhle_karbe_variance_option_asymptotics(
            &KellerResselMuhleKarbeVarianceOptionSpec {
                vol_of_variance_eta: 0.,
                variance_strike: 0.,
                ..base
            },
        );
        assert_eq!(v.integrated_variance_std, 0.);
        assert_eq!(v.laplace_cumulant_skewness, 0.);
        close(v.variance_call_price_pts, 4.6);
        assert_eq!(v.implied_variance_volatility, 0.);
    }
}

#[test]
fn ou_volatility_swap_preserves_continuous_moments_and_sampling_noise() {
    // Exact first two integrated-variance moments from the OU generator
    // on σ^i I^j for i+2j<=4, augmented with the integral of σ^4.
    for (k, mean, variance, fourth) in [
        (0., 0.1089, 0.0132192, 0.03588705),
        (
            2.2,
            0.07211385117945364,
            0.0025895304674775363,
            0.011009215858032845,
        ),
        (50., 0.05400304, 1.068689894400017e-5, 0.003191425990613333),
    ] {
        for h in [0., 0.004] {
            let v = evaluate_howison_rafailidis_rasmussen_volatility_derivatives_pde(
                &HowisonRafailidisRasmussenVolDerivSpec {
                    initial_instantaneous_volatility: 0.21,
                    long_run_mean_volatility: 0.23,
                    volatility_mean_reversion_speed: k,
                    volatility_of_volatility: 0.36,
                    discrete_sampling_interval_years: h,
                },
            );
            let drift = 0.25 * h * fourth;
            close(v.continuous_variance_swap_strike, mean);
            close(v.discrete_sampling_variance_correction, drift);
            let root = (mean + drift).sqrt();
            let wedge = (variance + 2. * h * fourth) / (8. * root.powi(3));
            close(v.volatility_convexity_wedge, wedge);
            close(v.fair_volatility_swap_strike, root - wedge);
        }
    }
}

#[test]
fn markov_target_applies_ou_weights_to_the_actual_regime_probabilities() {
    // Matrix exponential for 1, V, I, V², VI and I² in each state.
    // The initial stressed probability is 65% of its stationary weight.
    for (k, a, b, variance, switching, occupation) in [
        (
            2.2,
            0.65,
            1.85,
            0.043436809745571445,
            0.00012791059769189095,
            0.22658789394990989,
        ),
        (
            2.5,
            1.75,
            0.75,
            0.058445082115392906,
            0.0002120351003548084,
            0.610044329865142,
        ),
        (1.2, 0., 0., 0.03665870525391865, 0., 0.),
        (0., 0.6, 0.4, 0.04, 0., 0.46725468264600284),
        (
            30.,
            60.,
            20.,
            0.0777349479166669,
            1.7646519666629674e-5,
            0.74671875,
        ),
    ] {
        let v = evaluate_elliott_siu_chan_regime_switching_heston_volatility_swap(
            &ElliottSiuChanRegimeHestonVolSwapSpec {
                initial_variance: 0.04,
                calm_regime_theta: 0.032,
                stressed_regime_theta: 0.095,
                transition_rate_calm_to_stressed: a,
                transition_rate_stressed_to_calm: b,
                mean_reversion_vol_of_vol_scale: k,
            },
        );
        close(v.regime_switching_variance_swap_strike, variance);
        close(v.stressed_regime_occupation_weight, occupation);
        let wedge = (switching + 0.18 * variance * variance / (1. + k)) / (8. * variance.powf(1.5));
        close(v.volatility_convexity_correction, wedge);
        close(v.fair_volatility_swap_strike, variance.sqrt() - wedge);
    }
}

#[test]
fn variance_moment_risk_is_smooth_across_formula_switches() {
    type D = Dual2<1>;
    let c = D::from_value;
    // Independent 55-digit differentiation of the CIR Riccati cumulants
    // and the OU and two-state moment generators.
    for k in [4_f64.next_down(), 4.] {
        let v = evaluate_keller_ressel_muhle_karbe_variance_option_asymptotics(
            &KellerResselMuhleKarbeVarianceOptionSpec {
                expected_integrated_variance: c(0.046),
                variance_strike: c(0.052),
                vol_of_variance_eta: c(0.38),
                variance_mean_reversion: D::variable(k, 0),
                maturity_years: c(0.5),
            },
        )
        .laplace_cumulant_skewness;
        close(v.d1[0], -0.05407912170952612);
        close(v.d2[0][0], 0.003695726542930821);
    }
    for k in [1_f64.next_down(), 1.] {
        let v = evaluate_howison_rafailidis_rasmussen_volatility_derivatives_pde(
            &HowisonRafailidisRasmussenVolDerivSpec {
                initial_instantaneous_volatility: c(0.21),
                long_run_mean_volatility: c(0.23),
                volatility_mean_reversion_speed: D::variable(k, 0),
                volatility_of_volatility: c(0.36),
                discrete_sampling_interval_years: c(0.004),
            },
        )
        .fair_volatility_swap_strike;
        close(v.d1[0], -0.012909978359397902);
        close(v.d2[0][0], 0.012217992046077915);
    }
    for k in [2.5_f64.next_down(), 2.5, 2.5_f64.next_up()] {
        let v = evaluate_elliott_siu_chan_regime_switching_heston_volatility_swap(
            &ElliottSiuChanRegimeHestonVolSwapSpec {
                initial_variance: c(0.04),
                calm_regime_theta: c(0.032),
                stressed_regime_theta: c(0.095),
                transition_rate_calm_to_stressed: c(1.75),
                transition_rate_stressed_to_calm: c(0.75),
                mean_reversion_vol_of_vol_scale: D::variable(k, 0),
            },
        )
        .fair_volatility_swap_strike;
        close(v.d1[0], 0.007119605452919687);
        close(v.d2[0][0], -0.003657938420981665);
    }
}

#[test]
fn discrete_asymptotics_have_the_exact_heston_leverage_and_drift_terms() {
    // Exact annual log-return strikes propagated under the joint
    // generator of 1, V, V², X, XV, X², resetting X at each fixing.
    for (mean, v0, xi, rho, rate, first, second, exact) in [
        (
            0.044,
            0.042,
            0.45,
            -0.7,
            0.035,
            0.007517265480945674,
            -0.005071217386375355,
            [
                0.04445064414294453,
                0.04411622912195193,
                0.044029287093666665,
            ],
        ),
        (
            0.044,
            0.042,
            0.45,
            0.6,
            0.035,
            -0.005352734519054325,
            0.0036572934740360186,
            [
                0.04367930795475192,
                0.043917249530337224,
                0.043979146578531976,
            ],
        ),
        (
            0.01,
            0.06,
            0.2,
            -0.7,
            -0.01,
            0.0009833843366870774,
            -0.0007187477867788645,
            [
                0.010058613767391268,
                0.010015189192491662,
                0.010003830366411658,
            ],
        ),
    ] {
        let mut previous = f64::INFINITY;
        for (n, price) in [16., 64., 256.].into_iter().zip(exact) {
            let v = evaluate_bernard_cui_discrete_sampling_variance_swap_asymptotics(
                &BernardCuiDiscreteVarianceSwapSpec {
                    continuous_variance_swap_strike: mean,
                    initial_instantaneous_variance: v0,
                    vol_of_variance_xi: xi,
                    spot_vol_correlation_rho: rho,
                    discrete_observation_count: n,
                    risk_free_rate: rate,
                },
            );
            close(v.first_order_discretization_correction * n, first);
            close(v.second_order_discretization_correction * n * n, second);
            let err = (v.discrete_variance_swap_strike - price).abs();
            assert!(err * 50. < previous, "error {err:e} at N={n}");
            previous = err;
        }
    }
}
