use ql_ad::{Dual2, Real};
use ql_instruments::OptionType::{Call, Put};
use ql_levy::*;
use ql_vol::black_scholes_price;
type D = Dual2<1>;

fn near(x: f64, y: f64, tol: f64) {
    assert!((x - y).abs() <= tol, "{x:.16e} vs {y:.16e}");
}

fn occupation<T: Real>(t: T) -> ProjOccupationSpec<T> {
    ProjOccupationSpec {
        spot: T::from_f64(100.),
        strike: T::from_f64(100.),
        barrier: T::from_f64(100.),
        rate: T::zero(),
        div_yield: T::zero(),
        expiry: t,
        option_type: Call,
        barrier_side: ProjBarrierSide::Up,
        contract_kind: OccupationContractKind::FadeIn,
        knock_in: false,
        monitoring_dates: 1,
        grid_power: 9,
        spline_order: ProjSplineOrder::Cubic,
    }
}

fn asian<T: Real>(t: T) -> ProjAsianSpec<T> {
    ProjAsianSpec {
        spot: T::from_f64(100.),
        strike: T::from_f64(100.),
        rate: T::zero(),
        div_yield: T::zero(),
        expiry: t,
        option_type: Call,
        monitoring_dates: 1,
        grid_power: 9,
        include_spot_in_average: false,
    }
}

#[test]
fn single_fixing_fader_resolves_narrow_and_broad_normal_laws() {
    // With H=K the up-region includes all positive call payoffs.
    for s in [1e-6, 1e-4, 3., 5.] {
        let model = BlackScholesLevy { sigma: s };
        let spec = occupation(1.);
        let y = black_scholes_price(100., 100., s, 1., 0., 0., true);
        for p in [
            price_proj_occupation(&model, &spec),
            price_proj_occupation_direct_toeplitz(&model, &spec),
        ] {
            near(p.unwrap().price, y, 3e-8 * y + 5e-14);
        }
        let no_step = ProjOccupationSpec {
            monitoring_dates: 4,
            contract_kind: OccupationContractKind::ProportionalStep { step_rate: 0. },
            grid_power: 11,
            ..spec
        };
        near(
            price_proj_occupation(&model, &no_step).unwrap().price,
            y,
            1e-7 * y + 5e-14,
        );
    }
}

#[test]
fn broad_fader_prices_converge_to_conditional_bivariate_probabilities() {
    // Integrate each monitoring indicator and terminal exercise jointly
    // under the cash and share measures, then average the discounted legs.
    let model = BlackScholesLevy { sigma: 3. };
    for (m, side, kind, y) in [
        (2, ProjBarrierSide::Up, Call, 87.05703064549),
        (2, ProjBarrierSide::Down, Call, 3.2669241997320375),
        (12, ProjBarrierSide::Up, Call, 81.73403509121314),
        (12, ProjBarrierSide::Down, Put, 91.43445939892655),
    ] {
        let run = |p| {
            price_proj_occupation(
                &model,
                &ProjOccupationSpec {
                    rate: 0.035,
                    div_yield: 0.02,
                    barrier: 110.,
                    strike: 112.,
                    option_type: kind,
                    monitoring_dates: m,
                    barrier_side: side,
                    grid_power: p,
                    ..occupation(1.5)
                },
            )
            .unwrap()
            .price
        };
        let coarse = run(8);
        let fine = run(11);
        near(fine, y, 2e-6);
        assert!((fine - y).abs() < (coarse - y).abs() + 1e-9);
    }
}

#[test]
fn fader_keeps_vega_across_the_gaussian_width_limit() {
    let c = D::from_value;
    for s in [1e-6, 3.] {
        let sigma = D::variable(s, 0);
        let p = price_proj_occupation(&BlackScholesLevy { sigma }, &occupation(c(1.)))
            .unwrap()
            .price;
        let y = black_scholes_price(c(100.), c(100.), sigma, c(1.), c(0.), c(0.), true);
        near(p.d1[0], y.d1[0], 3e-7);
        near(p.d2[0][0], y.d2[0][0], 1e-5);
    }
}

#[test]
fn deterministic_heston_recovers_the_integrated_variance_clock() {
    let c = D::from_value;
    for (v, w) in [(0.09, 0.01), (0.04, 0.04), (1e-10, 1e-10)] {
        let v0 = D::variable(v, 0);
        let t = c(1.5);
        let sv = CtmcSvHestonBatesParams::heston(v0, c(2.), c(w), c(0.), c(-0.4), 7);
        let p = price_ctmc_proj_sv_arithmetic_asian(&sv, &asian(t))
            .unwrap()
            .price;
        let vol = (c(w) + (v0 - c(w)) * (-(-3_f64).exp_m1() / 3.)).sqrt();
        let y = black_scholes_price(c(100.), c(100.), vol, t, c(0.), c(0.), true);
        near(p.val, y.val, 1e-9 * y.val + 2e-14);
        near(p.d1[0], y.d1[0], 3e-8 * y.d1[0].abs());
        near(p.d2[0][0], y.d2[0][0], 1e-6 * y.d2[0][0].abs());
    }
}

#[test]
fn deterministic_bates_clocks_preserve_increment_order_and_fixing_weights() {
    for (include, y) in [(true, 5.77650621487134), (false, 8.664759322307006)] {
        // S1 + S2 = S1(1+S2/S1). Integrate the second lognormal
        // increment against a conditional Black price on the first.
        let spec = ProjAsianSpec {
            rate: 0.035,
            div_yield: 0.02,
            monitoring_dates: 2,
            include_spot_in_average: include,
            ..asian(1.5)
        };
        let sv = CtmcSvHestonBatesParams::heston(0.09, 2., 0.01, 0., -0.5, 5);
        let p = price_ctmc_proj_sv_arithmetic_asian(&sv, &spec)
            .unwrap()
            .price;
        let q = price_ctmc_proj_sv_arithmetic_asian(
            &sv,
            &ProjAsianSpec {
                option_type: Put,
                ..spec
            },
        )
        .unwrap()
        .price;
        near(p, y, 2e-8);
        let n = if include { 3. } else { 2. };
        let forward = 100. * ((0.015_f64 * 0.75).exp() + (0.015_f64 * 1.5).exp() + n - 2.) / n;
        near(p - q, (-0.035_f64 * 1.5).exp() * (forward - 100.), 1e-12);
    }
}

#[test]
fn reciprocal_gaussian_factor_units_preserve_covariances_and_cumulants() {
    let c = D::from_value;
    let id = [BlackScholesLevy { sigma: c(0.1) }; 2];
    for scale in [1e80, 1e200] {
        let factor = BlackScholesLevy {
            sigma: D::variable(0.2, 0) / scale,
        };
        let a = c(scale);
        let b = a * (-0.5);
        let pair =
            FactorLevyProcess2D::single_factor(factor, [a, b], id, c(0.), [c(0.); 2]).unwrap();
        let multi = MultiAssetFactorLevy::new(
            vec![factor],
            vec![vec![a], vec![b]],
            id.to_vec(),
            c(0.),
            vec![c(0.); 2],
        )
        .unwrap();
        for m in [
            pair.marginal_cumulants(c(1.)).unwrap()[0],
            multi.marginal_cumulants(0, c(1.)).unwrap(),
        ] {
            near(m.c1.val, -0.025, 1e-16);
            near(m.c2.val, 0.05, 1e-16);
            assert_eq!(m.c4, c(0.));
        }
        let matrix = multi.covariance_matrix(c(1.)).unwrap();
        for cov in [
            pair.covariance(c(1.)).unwrap().1,
            multi.covariance(0, 1, c(1.)).unwrap(),
            matrix[0][1],
        ] {
            near(cov.val, -0.02, 1e-16);
            near(cov.d1[0], -0.2, 1e-15);
            near(cov.d2[0][0], -1., 1e-14);
        }
        near(pair.spread_diff_variance(c(1.)).unwrap().val, 0.11, 1e-16);
    }
}

#[test]
fn correlation_avoids_products_of_extreme_variances() {
    for s in [1e-90, 1e90] {
        let pair =
            FactorLevyProcess2D::bivariate_black_scholes(s, 2. * s, -0.5, 0., [0.; 2]).unwrap();
        near(pair.correlation().unwrap(), -0.5, 2e-16);
    }
}

#[test]
fn gaussian_cos_price_uses_total_volatility_before_squaring() {
    let s = 2e155;
    let t = 1e-312;
    let y = black_scholes_price(100., 100., s, t, 0., 0., true);
    let p = try_cos_levy_price(
        &BlackScholesLevy { sigma: s },
        100.,
        100.,
        0.,
        0.,
        t,
        Call,
        256,
    )
    .unwrap();
    near(p, y, 1e-13);
}

#[test]
fn cgmy_zero_activity_is_gaussian_even_at_extreme_tempering() {
    let m = CgmyProcess {
        sigma: 0.2,
        c: 0.,
        g: 1e-100,
        m: 5.,
        y: 0.5,
    };
    let (a, b, c) = m.cumulants(0., 0., 1.);
    near(a, -0.02, 1e-17);
    near(b, 0.04, 1e-17);
    assert_eq!(c, 0.);
    near(
        try_cos_levy_price(&m, 100., 100., 0., 0., 1., Call, 256).unwrap(),
        7.965567455405804,
        1e-13,
    );
}

#[test]
fn cgmy_active_origin_retains_the_jump_tail_in_cos_risk() {
    // Differentiate the Lewis integral twice at C=0 using Y=1/2.
    let c = D::from_value;
    let m = CgmyProcess {
        sigma: c(0.2),
        c: D::variable(0., 0),
        g: c(5.),
        m: c(8.),
        y: c(0.5),
    };
    let p = try_cos_levy_price(&m, c(100.), c(100.), c(0.), c(0.), c(1.), Call, 256).unwrap();
    near(p.val, 7.965567455405804, 2e-13);
    near(p.d1[0], 9.769976533558431, 2e-11);
    near(p.d2[0][0], -8.267220999072006, 2e-9);
}

#[test]
fn narrow_occupation_tracks_the_forward_past_a_remote_barrier() {
    let model = BlackScholesLevy { sigma: 1e-6 };
    let k = 100. * 0.03_f64.exp();
    for kind in [Call, Put] {
        let expected = black_scholes_price(100., k, model.sigma, 1., 0.04, 0.01, kind.is_call());
        for h in [80., 100., k] {
            let spec = ProjOccupationSpec {
                strike: k,
                rate: 0.04,
                div_yield: 0.01,
                monitoring_dates: 8,
                barrier: h,
                option_type: kind,
                ..occupation(1.)
            };
            let active = price_proj_occupation(&model, &spec).unwrap().price;
            let inactive = price_proj_occupation(
                &model,
                &ProjOccupationSpec {
                    contract_kind: OccupationContractKind::FadeOut,
                    ..spec
                },
            )
            .unwrap()
            .price;
            near(active + inactive, expected, 8e-13);
            if h < 100. {
                near(active, expected, 8e-13);
            }
        }
    }
}

#[test]
fn gaussian_covariance_scales_before_the_unit_variance_underflows() {
    let s = 1e-170;
    let t = 1e100;
    let m = FactorLevyProcess2D::bivariate_black_scholes(s, 2. * s, -0.5, 0., [0.; 2]).unwrap();
    let cov = m.covariance(t).unwrap();
    near(cov.0, 1e-240, 1e-255);
    near(cov.1, -1e-240, 1e-255);
    near(cov.2, 4e-240, 4e-255);
    let moments = m.marginal_cumulants(t).unwrap();
    near(moments[0].c1, -5e-241, 1e-255);
    near(m.spread_diff_variance(t).unwrap(), 7e-240, 1e-254);
}

#[test]
fn unrepresentable_non_gaussian_fourth_moment_is_an_error_and_rolls_back() {
    use ql_ad::{TapeScope, TapeVar};
    let guard = TapeScope::guard();
    let c = TapeVar::from_f64;
    let activity = TapeScope::with_active(|tx| tx.input(0.1));
    let f = CgmyProcess {
        sigma: c(0.),
        c: activity,
        g: c(1e-120),
        m: c(5.),
        y: c(0.5),
    };
    let pair = FactorLevyProcess2D::single_factor(
        f,
        [c(1.), c(0.5)],
        [BlackScholesLevy { sigma: c(0.2) }; 2],
        c(0.),
        [c(0.); 2],
    )
    .unwrap();
    let n = TapeScope::with_active(|tx| tx.len());
    assert!(pair.marginal_cumulants(c(1.)).is_err());
    assert_eq!(TapeScope::with_active(|tx| tx.len()), n);
    guard.stop().unwrap();
}

#[test]
fn active_gaussian_limit_preserves_the_reverse_cgmy_price_hessian() {
    use ql_ad::{TapeScope, TapeVar};
    let guard = TapeScope::guard_with_hessian();
    let c = TapeVar::from_f64;
    let x = TapeScope::with_active(|tx| tx.input(0.));
    let m = CgmyProcess {
        sigma: c(0.2),
        c: x,
        g: c(5.),
        m: c(8.),
        y: c(0.5),
    };
    let p = try_cos_levy_price(&m, c(100.), c(100.), c(0.), c(0.), c(1.), Call, 128).unwrap();
    let (_, g, h) = guard.stop().unwrap().value_grad_and_hessian(&p, &[x]);
    near(g[0], 9.769976533558431, 2e-11);
    near(h[0][0], -8.267220999072006, 2e-9);
}

#[test]
fn occupation_recovers_tempered_jump_tails_close_to_the_stock_moment() {
    // At H=K the one-date up fader is vanilla. Integrate the independent
    // Lewis contour at Re z=1/2, using the rational Kou and Y=1/2 CGMY laws.
    let kou = KouJumpDiffusion {
        sigma: 0.2,
        p_up: 0.4,
        eta1: 1.01,
        eta2: 10.,
        lambda_j: 0.25,
    };
    let cgmy = CgmyProcess {
        sigma: 0.2,
        c: 0.15,
        g: 5.,
        m: 1.01,
        y: 0.5,
    };
    let spec = ProjOccupationSpec {
        grid_power: 12,
        ..occupation(1.)
    };
    near(
        price_proj_occupation(&kou, &spec).unwrap().price,
        99.99023957416624,
        1e-8,
    );
    near(
        price_proj_occupation(&cgmy, &spec).unwrap().price,
        24.911548564785946,
        1e-8,
    );
}

#[test]
fn three_fixing_step_and_breach_counts_recover_conditional_gaussian_prices() {
    use OccupationContractKind::*;
    use ProjBarrierSide::*;
    // The final exercise implies an up observation (K>H). Conditional
    // on W_2 the signs at dates 1 and 3 are independent. Integrating their
    // probabilities under each numeraire gives these discounted prices.
    let step = ProportionalStep { step_rate: 0.7 };
    let reset = ResettingParisian {
        max_breach_steps: 2,
    };
    let count = CumulativeParasian {
        max_breach_steps: 2,
    };
    let model = BlackScholesLevy { sigma: 3. };
    for (barrier_side, contract_kind, knock_in, target) in [
        (Up, step, false, 33.926986771582634),
        (Down, step, false, 86.10706123459906),
        (Up, reset, true, 86.90246876170245),
        (Up, count, true, 88.17453114281079),
        (Down, reset, true, 2.1494237024112297),
        (Up, count, false, 2.1494237024112297),
    ] {
        let s = ProjOccupationSpec {
            rate: 0.035,
            div_yield: 0.02,
            strike: 112.,
            barrier: 110.,
            barrier_side,
            contract_kind,
            knock_in,
            monitoring_dates: 3,
            grid_power: 11,
            ..occupation(1.5)
        };
        near(
            price_proj_occupation(&model, &s).unwrap().price,
            target,
            2e-6,
        );
    }
}

#[test]
fn remote_gaussian_levels_do_not_create_spurious_upper_tail_mass() {
    let model = BlackScholesLevy { sigma: 3. };
    for (barrier, strike, side, y) in [
        (1e100, 100., ProjBarrierSide::Down, 86.63855974622838),
        (1e100, 100., ProjBarrierSide::Up, 0.),
        (100., 1e100, ProjBarrierSide::Up, 0.),
    ] {
        let spec = ProjOccupationSpec {
            barrier,
            strike,
            barrier_side: side,
            monitoring_dates: 3,
            grid_power: 10,
            ..occupation(1.)
        };
        near(price_proj_occupation(&model, &spec).unwrap().price, y, 3e-6);
    }
}

#[test]
fn correlation_ignores_units_even_if_the_unit_variance_rounds_to_zero() {
    let c = D::from_value;
    let s = c(1e-200);
    let b = FactorLevyProcess2D::bivariate_black_scholes(
        s,
        s * 2.,
        D::variable(-0.5, 0),
        c(0.),
        [c(0.); 2],
    )
    .unwrap();
    let rho = b.correlation().unwrap();
    near(rho.val, -0.5, 1e-15);
    near(rho.d1[0], 1., 1e-15);

    let z = BlackScholesLevy { sigma: s };
    let m = MultiAssetFactorLevy::new(
        vec![z],
        vec![vec![D::variable(1., 0)], vec![c(-1.)]],
        vec![z; 2],
        c(0.),
        vec![c(0.); 2],
    )
    .unwrap();
    // rho(a) = -a / sqrt(2 (1+a^2)) for every positive common scale.
    for y in [
        m.correlation(0, 1).unwrap(),
        m.pair_view(0, 1).unwrap().correlation().unwrap(),
    ] {
        near(y.val, -0.5, 1e-15);
        near(y.d1[0], -0.25, 1e-15);
        near(y.d2[0][0], 0.375, 1e-15);
    }
    near(m.correlation(0, 0).unwrap().val, 1., 1e-15);
}

#[test]
fn opposite_factor_loadings_can_exceed_the_unscaled_difference_range() {
    let m = FactorLevyProcess2D::single_factor(
        BlackScholesLevy { sigma: 1e-309 },
        [1.2e308, -1.2e308],
        [BlackScholesLevy { sigma: 0. }; 2],
        0.,
        [0.; 2],
    )
    .unwrap();
    let x = 2. * (1.2e308 * 1e-309);
    near(m.spread_diff_variance(1.).unwrap(), x * x, 1e-16);
}

#[test]
fn only_passive_zero_activity_removes_the_cgmy_moment_strip() {
    let c = D::from_value;
    let zero = CgmyProcess {
        sigma: c(0.2),
        c: c(0.),
        g: c(0.05),
        m: c(1.2),
        y: c(0.5),
    };
    let active = CgmyProcess {
        c: D::variable(0., 0),
        ..zero
    };
    for loading in [-1., 1.5] {
        assert_eq!(zero.exponential_moment_is_finite(loading), Ok(Some(true)));
        assert_eq!(
            active.exponential_moment_is_finite(loading),
            Ok(Some(false))
        );
    }
    let m = FactorLevyProcess2D::single_factor(
        zero,
        [c(-1.), c(1.5)],
        [BlackScholesLevy { sigma: c(0.) }; 2],
        c(0.),
        [c(0.); 2],
    )
    .unwrap();
    near(m.spread_diff_variance(c(1.)).unwrap().val, 0.25, 1e-15);
}

#[test]
fn cgmy_small_activity_hessians_converge_before_the_origin() {
    // Independent differentiated Lewis integrals under two tempering rates.
    let c = D::from_value;
    for (activity, g, m, y, p, g1, g2) in [
        (
            1e-32,
            5.,
            8.,
            0.5,
            7.96556745540579,
            9.769976533558431,
            -8.267220999072006,
        ),
        (
            1e-12,
            5.,
            8.,
            1.5,
            7.9655674555410485,
            135.26454725219614,
            -2123.272625225251,
        ),
        (
            1e-4,
            0.5,
            1.1,
            0.5,
            7.976888091124067,
            113.19533929903348,
            -220.35767808346185,
        ),
    ] {
        let model = CgmyProcess {
            sigma: c(0.2),
            c: D::variable(activity, 0),
            g: c(g),
            m: c(m),
            y: c(y),
        };
        let z =
            try_cos_levy_price(&model, c(100.), c(100.), c(0.), c(0.), c(1.), Call, 256).unwrap();
        near(z.val, p, 2e-11);
        near(z.d1[0], g1, 2e-9);
        near(z.d2[0][0], g2, 2e-7);
    }
}

#[test]
fn single_fixing_heston_retains_volatility_of_variance_risk_at_zero() {
    // Differentiate the Heston Riccati ODE twice at xi=0 before integrating
    // the option transform on the Lewis half contour.
    let c = D::from_value;
    let sv =
        CtmcSvHestonBatesParams::heston(c(0.09), c(2.), c(0.01), D::variable(0., 0), c(-0.5), 5);
    let s = ProjAsianSpec {
        rate: c(0.035),
        div_yield: c(0.02),
        ..asian(c(1.5))
    };
    let p = price_ctmc_proj_sv_arithmetic_asian(&sv, &s).unwrap().price;
    near(p.val, 9.916368402372868, 2e-10);
    near(p.d1[0], -0.06563317439548524, 2e-9);
    near(p.d2[0][0], -7.753538166709969, 2e-8);
}

#[test]
fn single_fixing_bates_resolves_the_terminal_law_with_spot_in_the_average() {
    // (S0 + ST)/2 - 106 = (ST - 112)/2. Independent Lewis prices include
    // the unclocked Poisson term in addition to the affine Heston law.
    let s = ProjAsianSpec {
        rate: 0.035,
        div_yield: 0.02,
        strike: 106.,
        grid_power: 10,
        include_spot_in_average: true,
        ..asian(1.5)
    };
    let base = CtmcSvHestonBatesParams::heston(0.09, 2., 0.01, 0.35, -0.5, 5);
    for (jumps, target) in [
        (SvJumpComponent::None, 2.2135210289599314),
        (
            SvJumpComponent::Merton {
                lambda_j: 0.25,
                mu_j: -0.06,
                delta_j: 0.12,
            },
            2.488231398755204,
        ),
        (
            SvJumpComponent::Kou {
                lambda_j: 0.25,
                p_up: 0.4,
                eta1: 7.,
                eta2: 8.,
            },
            2.725109561247507,
        ),
    ] {
        let sv = CtmcSvHestonBatesParams { jumps, ..base };
        let p = price_ctmc_proj_sv_arithmetic_asian(&sv, &s).unwrap().price;
        near(p, target, 3e-9);
    }
}

fn two_fixing<T: Real>(t: T) -> ProjAsianSpec<T> {
    ProjAsianSpec {
        rate: T::from_f64(0.035),
        div_yield: T::from_f64(0.02),
        monitoring_dates: 2,
        grid_power: 8,
        include_spot_in_average: true,
        ..asian(t)
    }
}

#[test]
fn stochastic_clock_converges_to_time_dependent_variance_without_a_price_jump() {
    // At xi=0, conditional Black on the first observation gives the limit.
    // For xi>0 use independent bivariate Fourier integration with affine
    // Heston transforms conditional on the variance at the first fixing.
    let s = two_fixing(1.5);
    for (v, w, limit, target) in [
        (0.09, 0.01, 5.77650621487134, 5.565021064768559),
        (0.01, 0.09, 6.324100992186318, 6.180345191519606),
    ] {
        let run = |xi, n| {
            let sv = CtmcSvHestonBatesParams::heston(v, 2., w, xi, -0.5, n);
            price_ctmc_proj_sv_arithmetic_asian(&sv, &s).unwrap().price
        };
        near(run(1e-10, 5), limit, 1e-8);
        let coarse = run(0.35, 5);
        let fine = run(0.35, 17);
        near(fine, target, 0.011);
        assert!((fine - target).abs() < (coarse - target).abs());
    }
}

#[test]
fn zero_noise_risk_follows_the_two_fixing_clock() {
    let c = D::from_value;
    let sv =
        CtmcSvHestonBatesParams::heston(c(0.09), c(2.), c(0.01), D::variable(0., 0), c(-0.5), 9);
    let s = ProjAsianSpec {
        grid_power: 7,
        ..two_fixing(c(1.5))
    };
    let p = price_ctmc_proj_sv_arithmetic_asian(&sv, &s).unwrap().price;
    // The finite-state approximation of the two-fixing Riccati slopes
    // still depends on the variance grid. Check the right derivative too.
    near(p.d1[0], -0.0600752, 0.004);
    near(p.d2[0][0], -3.28833221, 0.14);
    let f = |xi| {
        let sv = CtmcSvHestonBatesParams::heston(0.09, 2., 0.01, xi, -0.5, 9);
        let s = ProjAsianSpec {
            grid_power: 7,
            ..two_fixing(1.5)
        };
        price_ctmc_proj_sv_arithmetic_asian(&sv, &s).unwrap().price
    };
    let h = 1e-4;
    let (a, b, d, e) = (f(0.), f(h), f(2. * h), f(3. * h));
    near(p.val, a, 1e-10);
    near(p.d1[0], (-3. * a + 4. * b - d) / (2. * h), 5e-5);
    near(p.d2[0][0], (2. * a - 5. * b + 4. * d - e) / (h * h), 3e-3);
}

#[test]
fn unresolved_stochastic_wings_never_return_a_negative_asian_price() {
    let sv = CtmcSvHestonBatesParams::heston(0.04, 2., 0.04, 0.85, -0.5, 17);
    for strike in [130., 150.] {
        let s = ProjAsianSpec {
            strike,
            ..two_fixing(1.5)
        };
        match price_ctmc_proj_sv_arithmetic_asian(&sv, &s) {
            Ok(p) => assert!(p.price >= 0.),
            Err(LevyProjError::NumericalFailure(_)) => {}
            Err(e) => panic!("{e}"),
        }
    }
}

#[test]
fn narrow_stochastic_clock_does_not_restore_an_absolute_grid_floor() {
    // At variance 1e-12 and xi=1e-14 the vanilla and two-fixing prices
    // agree with Black and its conditional two-date integral respectively.
    let sv = CtmcSvHestonBatesParams::heston(1e-12, 2., 1e-12, 1e-14, -0.5, 5);
    for (monitoring_dates, expected) in [(1, 3.989422804014327e-5), (2, 3.15391565249009e-5)] {
        let s = ProjAsianSpec {
            monitoring_dates,
            ..asian(1.)
        };
        near(
            price_ctmc_proj_sv_arithmetic_asian(&sv, &s).unwrap().price,
            expected,
            2e-13,
        );
    }
}
