use ql_ad::{Dual2, Real};
use ql_vol::*;

fn close(x: f64, y: f64, tol: f64) {
    assert!((x - y).abs() <= tol * y.abs().max(1e-14), "{x} vs {y}");
}

#[test]
fn forward_variance_preserves_the_expiry_slope_across_extreme_clocks() {
    type D = Dual2<1>;
    let c = D::from_value;
    let curve = |v, theta, speed, time| {
        evaluate_bergomi_forward_variance(&BergomiForwardVarianceSpec {
            spot_variance: c(v),
            long_run_variance: c(theta),
            mean_reversion: c(speed),
            vol_of_vol: c(1e200),
            correlation: c(-0.5),
            expiry: D::variable(time, 0),
        })
    };
    // d/dT integral_0^T f(s)ds = f(T), even when exp(−kT)
    // rounds to zero before it is multiplied by the initial level.
    let late = curve(1e200, 0., 1., 800.);
    let forward = (1e100 * (-400_f64).exp()).powi(2);
    close(late.forward_variance.val / forward, 1., 1e-13);
    close(late.term_variance.d1[0] / forward, 1., 1e-13);
    close(late.term_variance.d2[0][0] / forward, -1., 1e-13);
    let small = curve(1., 0., 1., 800.);
    close(small.forward_volatility.val / (-400_f64).exp(), 1., 1e-13);
    close(
        small.forward_volatility.d1[0] / (-400_f64).exp(),
        -0.5,
        1e-13,
    );
    let early = curve(0., 1e200, 1e-200, 1e-200);
    close(early.term_variance.d1[0] / 1e-200, 1., 1e-13);
    close(early.term_variance.d2[0][0], 1., 1e-13);
    for (v, theta) in [(0., 1e-200), (1e200, 0.)] {
        let r = curve(v, theta, 1e200, 1e200);
        close(r.term_variance.val, 1., 1e-13);
        close(r.skew_loading.val / 1e-200, -0.5, 1e-13);
    }
}

#[test]
fn single_step_zabr_separates_hagan_and_the_fd_implied_quote() {
    for f in [1e-12, 1., 100., 1e12] {
        let s = AndreasenHugeOneStepZabrSpec {
            forward: f,
            strike: f,
            expiry: 1.,
            alpha: 0.2,
            beta: 1.,
            rho: 0.,
            nu: 0.,
            discount_factor: 0.96,
        };
        let report = evaluate_andreasen_huge_one_step_zabr_calibration(&s);
        // For constant lognormal vol, the one-step Euler equation away
        // from the strike has power solutions with p(p-1)=2/(sigma²*T).
        // Matching their slopes at K=F gives F/sqrt(1+8/(sigma²*T)).
        let fd = f * 0.96 / (1_f64 + 8. / 0.04).sqrt();
        let analytic = f * 0.96 * (2. * 0.1_f64.norm_cdf() - 1.);
        close(report.one_step_fd_call_price, fd, 5e-4);
        close(report.hagan_analytic_call_price, analytic, 2e-14);
        close(
            report.one_step_bachelier_implied_vol,
            report.one_step_fd_call_price / 0.96 * std::f64::consts::TAU.sqrt(),
            1e-14,
        );
        close(report.effective_local_vol_at_strike, 0.2 * f, 1e-14);
        assert!(report.density_mass_conservation_error < 1e-3);
        assert!(report.min_grid_butterfly_density * f >= -1e-10);
    }
}

#[test]
fn single_step_normal_quote_reprices_the_call_and_its_risk() {
    type D = Dual2<2>;
    let c = D::from_value;
    let s = AndreasenHugeOneStepZabrSpec {
        forward: c(100.),
        strike: D::variable(101., 0),
        expiry: c(1.),
        alpha: D::variable(0.2, 1),
        beta: c(0.5),
        rho: c(-0.2),
        nu: c(0.4),
        discount_factor: c(0.97),
    };
    let report = evaluate_andreasen_huge_one_step_zabr_calibration(&s);
    let inverse = bachelier_price(
        s.forward,
        s.strike,
        report.one_step_bachelier_implied_vol,
        s.expiry,
        s.discount_factor,
        true,
    );
    let diff = inverse - report.one_step_fd_call_price;
    assert!(diff.val.abs() < 1e-12);
    assert!(diff.d1.iter().all(|d| d.abs() < 1e-10));
    assert!(diff.d2.iter().flatten().all(|d| d.abs() < 1e-8));
}

#[test]
fn svi_dupire_uses_the_supplied_instantaneous_variance_rate() {
    let c = Dual2::<1>::from_value;
    let mut s = GatheralJacquierSviSurfaceArbitrageSpec {
        log_moneyness_k: c(0.),
        svi_level_a: c(0.02),
        svi_slope_b: c(0.1),
        svi_correlation_rho: c(0.),
        svi_center_m: c(0.),
        svi_smoothness_sigma: c(0.2),
        maturity_years_t1: c(1.),
        calendar_variance_growth_dw_dt: Dual2::variable(0.01, 0),
    };
    for t in [0.25, 1., 2.] {
        s.maturity_years_t1 = c(t);
        let report = evaluate_gatheral_jacquier_svi_calendar_and_butterfly_arbitrage(&s);
        assert_eq!(report.roger_lee_wing_slope_margin.val, 1.9);
        let v = report.dupire_local_volatility;
        let expected = (0.01_f64 / 1.25).sqrt();
        close(v.val, expected, 1e-14);
        close(v.d1[0], 50. * expected, 1e-14);
        close(v.d2[0][0], -2500. * expected, 1e-14);
    }
    s.calendar_variance_growth_dw_dt = c(-0.001);
    let bad = evaluate_gatheral_jacquier_svi_calendar_and_butterfly_arbitrage(&s);
    assert!(bad.dupire_local_volatility.val.is_nan());
    assert_eq!(bad.durrleman_butterfly_density_g.val, 1.25);
}

#[test]
fn raw_svi_report_has_signed_wings_and_the_actual_call_curvature() {
    type D = Dual2<1>;
    let c = D::from_value;
    for (b, sigma, y) in [(0.15, 0.2, 0.05_f64), (0.35, 0.02, -0.25)] {
        let strike = 100. * y.exp();
        let r = evaluate_gatheral_jacquier_arbitrage_free_svi_density(
            &GatheralJacquierSviDensitySpec {
                forward_price: 100.,
                strike_price: strike,
                expiry_years: 1.,
                svi_a: 0.02,
                svi_b: b,
                svi_rho: -0.6,
                svi_m: 0.,
                svi_sigma: sigma,
            },
        );
        close(r.roger_lee_right_wing_margin, 2. - b * 0.4, 1e-14);
        close(r.roger_lee_left_wing_margin, 2. - b * 1.6, 1e-14);
        let k = D::variable(strike, 0);
        let smile = AdSviSmile::new(c(100.), c(1.), c(0.02), c(b), c(-0.6), c(0.), c(sigma));
        let pv = black76_undiscounted(c(100.), k, smile.vol(k), c(1.), true);
        close(r.breeden_litzenberger_pdf, pv.d2[0][0], 5e-14);
        if b > 0.3 {
            assert!(r.breeden_litzenberger_pdf < 0.);
        }
    }
    let flat = evaluate_gatheral_jacquier_svi_raw_to_jump_wing_reparameterization(
        &GatheralJacquierSviJumpWingSpec {
            raw_svi_a: 1e-8,
            raw_svi_b: 0.,
            raw_svi_rho: -0.5,
            raw_svi_m: 0.1,
            raw_svi_sigma: 0.1,
            evaluation_log_moneyness_k: -0.2,
            expiry_years_t: 0.25,
        },
    );
    close(flat.atm_jump_wing_variance_v_t, 4e-8, 1e-15);
    assert_eq!(flat.atm_jump_wing_skew_psi_t, 0.);
    assert_eq!(flat.durrleman_butterfly_density_g_k, 1.);
    close(flat.svi_implied_volatility_sigma_k, 2e-4, 1e-15);
}

#[test]
fn dupire_local_variance_agrees_with_forward_call_derivatives() {
    type D = Dual2<2>;
    for (sigma, skew, curve, theta, t, y) in [
        (0.005, 0., 0., 0., 0.01, 0_f64),
        (0.21, -0.24, 0.35, 0.015, 0.5, -0.08),
        (0.17, 0.04, -0.3, -0.01, 0.8, 0.1),
    ] {
        let spec = GatheralTotalVarianceDupireLocalVolSpec {
            log_forward_moneyness_y: y,
            atm_implied_vol_sigma0: sigma,
            log_moneyness_skew_s: skew,
            log_moneyness_convexity_c: curve,
            term_structure_slope_theta_t: theta,
            maturity_years_t: t,
        };
        let report = evaluate_gatheral_total_variance_dupire_local_vol(&spec);
        let k = D::variable(y.exp(), 0);
        let time = D::variable(t, 1);
        let log = k.ln();
        let implied = log * skew + log * log * (curve * 0.5) + sigma + (time - t) * theta;
        let price = black76_undiscounted(D::one(), k, implied, time, true);
        let loc = 2. * price.d1[1] / (k.val * k.val * price.d2[0][0]);
        close(report.dupire_local_variance, loc, 5e-13);
        close(report.dupire_local_volatility, loc.sqrt(), 5e-13);
    }
}

#[test]
fn geodesic_implied_volatility_has_half_the_local_atm_slope() {
    type D = Dual2<1>;
    let c = D::from_value;
    let report = evaluate_gatheral_gyongy_lsv_leverage(&GatheralLsvGyongyLeverageSpec {
        forward: c(1.),
        strike: D::variable(0., 0).exp(),
        expiry: c(1.),
        svi_a: c(0.04),
        svi_b: c(0.2),
        svi_rho: c(-0.3),
        svi_m: c(0.),
        svi_sigma: c(0.2),
        dw_dt_atm: c(0.04),
        heston_v0: c(0.04),
        heston_theta: c(0.04),
        heston_kappa: c(1.),
        heston_eta: c(0.5),
        heston_rho: c(-0.7),
    });
    let l = report.dupire_local_vol;
    let g = report.geodesic_implied_vol;
    close(g.val, l.val, 1e-14);
    close(g.d1[0], l.d1[0] * 0.5, 1e-14);
    close(
        g.d2[0][0],
        l.d2[0][0] / 3. - l.d1[0] * l.d1[0] / (6. * l.val),
        1e-14,
    );
}

#[test]
fn exact_svi_quotes_have_zero_repricing_gamma_on_a_narrow_strike_grid() {
    type D = Dual2<5>;
    let p = (0.02, 0.04, 0.15, 0., 0.4);
    let slice = AdSviSmile::new(100., 1., p.0, p.1, p.2, p.3, p.4);
    let quotes = [-0.05_f64, -0.025, 0., 0.025, 0.05].map(|x| {
        let strike = 100. * x.exp();
        SmileStrikeQuote {
            strike,
            market_vol: slice.vol(strike),
            weight: 1.,
        }
    });
    let fit = CalibratedSviSmile::calibrate(100., 1., p, &quotes).unwrap();
    let seeds: [D; 5] = std::array::from_fn(|i| D::variable(quotes[i].market_vol, i));
    for (i, q) in quotes.iter().enumerate() {
        let v = fit.implied_vol_ad(D::from_value(q.strike), &seeds);
        close(v.val, q.market_vol, 1e-14);
        assert_eq!(v.d1, seeds[i].d1);
        assert_eq!(v.d2, [[0.; 5]; 5]);
        // Direct residual Jacobian d(sigma_i-q_i)/d(a,q).
        close(fit.sensitivity.j_theta[(i, 0)], 0.5 / q.market_vol, 2e-14);
        assert_eq!(fit.sensitivity.j_q[(i, i)], -1.);
    }

    // Independent 65-digit differentiation of all five raw SVI equations.
    // H_q = J^-T (H_query - sum_i vega_i H_i) J^-1.
    let price = fit.implied_vol_ad(D::from_value(100. * 0.0125_f64.exp()), &seeds);
    close(price.d1[2], 0.7016332960373958, 5e-10);
    close(price.d2[2][2], 2155.2894326582596, 5e-8);
    close(price.d2[2][3], -3601.1534523449327, 5e-8);
    close(price.d2[3][2], -3601.1534523449327, 5e-8);
}

#[test]
fn redundant_sabr_quotes_retain_the_weighted_least_squares_response() {
    let seed = (0.2, -0.3, 0.5);
    let s = AdSabrSmile::new(100., 1., seed.0, 1., seed.1, seed.2);
    let mut quotes = [80., 100., 100., 120.].map(|k| SmileStrikeQuote {
        strike: k,
        market_vol: s.vol(k),
        weight: 1.,
    });
    quotes[2].weight = 3.;
    let fit = CalibratedSabrSmile::calibrate(100., 1., 1., seed, &quotes).unwrap();
    let (_, v) = fit.vol_and_quote_vega(100.);
    close(v[1], 0.25, 1e-12);
    close(v[2], 0.75, 1e-12);
    assert_eq!(fit.sensitivity.j_q.shape(), (3, 4));
}

fn finite_strip<T: Real>(
    forward: T,
    lo: T,
    hi: T,
    sigma: T,
    skew: T,
    curvature: T,
) -> GatheralBergomiVarianceSwapCorridorReport<T> {
    evaluate_gatheral_bergomi_variance_swap_and_corridor(&GatheralBergomiVarianceSwapCorridorSpec {
        forward_price: forward,
        risk_free_rate: T::from_f64(0.03),
        maturity_years: T::one(),
        atm_vol: sigma,
        skew_slope_beta: skew,
        smile_curvature_gamma: curvature,
        strike_grid: [70., 80., 90., 100., 110., 120., 130.]
            .map(T::from_f64)
            .to_vec(),
        corridor_lower_barrier: lo,
        corridor_upper_barrier: hi,
    })
}

fn whole_strip(
    lo: f64,
    hi: f64,
    sigma: f64,
    skew: f64,
    curvature: f64,
) -> GatheralDemeterfiCorridorVarianceSkewReport {
    evaluate_gatheral_demeterfi_corridor_variance_and_skew(
        &GatheralDemeterfiCorridorVarianceSkewSpec {
            forward: 100.,
            maturity: 1.,
            atm_vol: sigma,
            atm_skew: skew,
            smile_curvature: curvature,
            corridor_lower_strike: lo,
            corridor_upper_strike: hi,
            sampling_steps_n: 252,
            vol_of_vol_eta: 0.,
            lsv_mixing_weight: 0.,
        },
    )
}

#[test]
fn log_contract_corridor_replication_agrees_with_expected_time_in_range() {
    for sigma in [0., 1e-16, 0.005, 0.2, 0.6] {
        let v = whole_strip(80., 120., sigma, 0., 0.);
        let g = finite_strip(100., 80., 120., sigma, 0., 0.);
        // Independently integrate terminal lognormal probabilities over
        // time, with t=u² so the small-time kernel stays well resolved.
        let rule = ql_math::quadrature::gauss_legendre(64);
        let mut p = 0.;
        for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
            let u = (1. + node) * 0.5;
            let s = sigma * u;
            let cut = |k: f64| ((k / 100.).ln() / s + s * 0.5).norm_cdf();
            p += weight * u * (cut(120.) - cut(80.));
        }
        let expected = p * sigma * sigma;
        assert!((v.corridor_variance_swap_strike_var - expected).abs() <= 5e-12 * expected);
        assert!((g.corridor_variance_strike - expected).abs() <= 5e-12 * expected);
        assert_eq!(v.full_variance_swap_strike_var, sigma * sigma);
        assert_eq!(v.smile_convexity_uplift_var, 0.);
        assert!(
            (g.log_contract_static_hedge_cost - (-0.03_f64).exp() * g.replicated_variance_strike)
                .abs()
                <= 1e-15 * g.replicated_variance_strike
        );
    }
}

#[test]
fn finite_grid_corridor_has_exact_support_and_boundary_quote_derivatives() {
    type D = Dual2<1>;
    let c = D::from_value;
    let weight = |k: f64| {
        let y = (k / 100.).ln();
        let sigma = 0.2 + y * (-0.12 + 0.25 * y);
        let value = black76_undiscounted(100., k, sigma, 1., k >= 100.);
        let d2 = -y / sigma - 0.5 * sigma;
        let slope = if k >= 100. {
            -d2.norm_cdf()
        } else {
            (-d2).norm_cdf()
        } + d2.norm_pdf() * (-0.12 + 0.5 * y);
        (value, slope)
    };
    for edge in [100., 105., 110., 115., 120.] {
        let r = finite_strip(
            c(100.),
            c(85.),
            D::variable(edge, 0),
            c(0.2),
            c(-0.12),
            c(0.25),
        );
        let (p, slope) = weight(edge);
        let cap = r.corridor_variance_strike;
        close(cap.d1[0], 2. * p / edge.powi(2), 5e-13);
        if edge > 100. {
            close(
                cap.d2[0][0],
                2. * (slope - 2. * p / edge) / edge.powi(2),
                5e-12,
            );
        }
    }
    let v = finite_strip(
        D::variable(100., 0),
        c(85.),
        c(115.),
        c(0.2),
        c(-0.12),
        c(0.25),
    );
    for (q, l, h) in [
        (v.replicated_variance_strike, 70., 130.),
        (v.corridor_variance_strike, 85., 115.),
    ] {
        let (pl, dl) = weight(l);
        let (ph, dh) = weight(h);
        close(q.d1[0], 2. * (pl / l - ph / h) / 100., 5e-12);
        close(q.d2[0][0], 2. * (dh - dl) / 1e4, 5e-12);
    }
    let outside = finite_strip(100., 140., 150., 0.2, -0.12, 0.25);
    assert_eq!(outside.corridor_variance_strike, 0.);
    let covered = finite_strip(100., 0., 250., 0.2, -0.12, 0.25);
    assert_eq!(
        covered.corridor_variance_strike,
        covered.replicated_variance_strike
    );
}

#[test]
fn flat_wings_and_one_ulp_corridors_use_the_same_terminal_smile() {
    let all = whole_strip(0., 1e10, 0.2, -0.12, 0.25);
    // Adaptive quadrature on the two wings and the central bounded smile.
    close(
        all.full_variance_swap_strike_var,
        0.10032150878340655,
        5e-13,
    );
    close(
        all.corridor_variance_swap_strike_var,
        all.full_variance_swap_strike_var,
        5e-13,
    );
    close(all.corridor_occupancy_probability, 1., 1e-14);
    for k in [80_f64, 100., 120.] {
        let r = whole_strip(k, k.next_up(), 0.2, 0., 0.);
        let d2 = -(k / 100.).ln() / 0.2 - 0.1;
        let dk = k.next_up() - k;
        let price = black76_undiscounted(100., k, 0.2, 1., k >= 100.);
        close(
            r.corridor_variance_swap_strike_var / dk,
            2. * price / (k * k),
            2e-13,
        );
        close(
            r.corridor_occupancy_probability / dk,
            d2.norm_pdf() / (0.2 * k),
            2e-13,
        );
    }
    let r = whole_strip(80., 120., 0.2, -0.12, 0.25);
    close(
        r.corridor_variance_swap_strike_var,
        0.035741121131874776,
        5e-13,
    );
    let digital = |k: f64| {
        type D = Dual2<1>;
        let k = D::variable(k, 0);
        let y = (k / 100.).ln();
        let sigma = y * (y * 0.25 - 0.12) + 0.2;
        -black76_undiscounted(D::from_value(100.), k, sigma, D::one(), true).d1[0]
    };
    close(
        r.corridor_occupancy_probability,
        digital(80.) - digital(120.),
        5e-13,
    );
}

fn cliquet<T: Real>(alpha: T) -> GatheralForwardStartCliquetSmileSpec<T> {
    let c = T::from_f64;
    GatheralForwardStartCliquetSmileSpec {
        spot_price_s0: c(100.),
        reset_strike_moneyness_alpha: alpha,
        reset_time_years_t1: c(0.5),
        maturity_time_years_t2: c(1.5),
        forward_initial_variance_v0: c(0.04),
        mean_reversion_speed_kappa: c(1.8),
        vol_of_vol_eta: c(0.55),
        spot_vol_correlation_rho: c(-0.65),
        risk_free_rate_r: c(0.04),
        dividend_yield_q: c(0.015),
    }
}

#[test]
fn forward_start_black_and_smile_limits_preserve_the_reset_interval() {
    for (t1, t2, v, alpha) in [
        (0., 0.01, 0.04, 1.),
        (0., 1., 0.04, 0.9),
        (1., 1., 0.04, 0.8),
        (1., 1., 0.04, 1.),
        (0.25, 1.5, 0., 0.9),
        (0.5, 1.25, 1e-24, 1.02),
    ] {
        let mut s = cliquet(alpha);
        s.reset_time_years_t1 = t1;
        s.maturity_time_years_t2 = t2;
        s.forward_initial_variance_v0 = v;
        if t1 != t2 && v > 0. {
            s.vol_of_vol_eta = 0.;
        }
        let r = evaluate_gatheral_forward_start_cliquet_smile(&s);
        let reference = (-s.dividend_yield_q * t1).exp()
            * black_scholes_price(
                100.,
                100. * alpha,
                v.sqrt(),
                t2 - t1,
                s.risk_free_rate_r,
                s.dividend_yield_q,
                true,
            );
        close(r.black_scholes_forward_start_call, reference, 1e-13);
        assert_eq!(
            r.black_scholes_forward_start_call,
            r.stochastic_vol_forward_start_call
        );
        assert_eq!(
            r.black_scholes_forward_start_call,
            r.local_vol_flattened_forward_call
        );
        assert_eq!(r.sv_minus_lv_forward_smile_premium, 0.);
        assert_eq!(r.forward_25d_butterfly_convexity, 0.);
        assert_eq!(r.forward_25d_risk_reversal, 0.);
        assert_eq!(r.reset_integrated_variance_std, 0.);
    }
    let mut s = cliquet(0.8);
    s.maturity_time_years_t2 = s.reset_time_years_t1 + 1e-10;
    let r = evaluate_gatheral_forward_start_cliquet_smile(&s);
    close(
        r.stochastic_vol_forward_start_call,
        r.black_scholes_forward_start_call,
        1e-13,
    );
    s.mean_reversion_speed_kappa = 0.;
    s.maturity_time_years_t2 = 0.75;
    let r = evaluate_gatheral_forward_start_cliquet_smile(&s);
    close(
        r.reset_integrated_variance_std,
        0.55 * 0.2 * 0.5_f64.sqrt() * 0.25,
        1e-13,
    );
    s.reset_time_years_t1 = 0.;
    assert_eq!(
        evaluate_gatheral_forward_start_cliquet_smile(&s).reset_integrated_variance_std,
        0.
    );
}

#[test]
fn forward_start_quotes_reprice_at_their_own_forward_deltas() {
    let s = cliquet(1.02);
    let r = evaluate_gatheral_forward_start_cliquet_smile(&s);
    let tau = s.maturity_time_years_t2 - s.reset_time_years_t1;
    let f = ((s.risk_free_rate_r - s.dividend_yield_q) * tau).exp();
    let atm = s.forward_initial_variance_v0.sqrt();
    let (rr, bf) = (
        r.forward_25d_risk_reversal,
        r.forward_25d_butterfly_convexity,
    );
    let vol_at = |k| {
        let p = evaluate_gatheral_forward_start_cliquet_smile(&cliquet(k))
            .stochastic_vol_forward_start_call;
        let price = p
            * (s.risk_free_rate_r * tau + s.dividend_yield_q * s.reset_time_years_t1).exp()
            / s.spot_price_s0;
        implied_black_vol(f, k, tau, price, true).unwrap()
    };
    for (sign, v) in [
        (-1., atm + bf - rr / 2.),
        (0., atm),
        (1., atm + bf + rr / 2.),
    ] {
        let std = v * tau.sqrt();
        let k = f * ((sign * 0.674_489_750_196_081_7 + 0.5 * std) * std).exp();
        close(vol_at(k), v, 1e-12);
        if sign != 0. {
            close(vol_at(k * (1. + 0.05 * sign)), v, 1e-12);
        }
    }
    let mut d = cliquet(Dual2::<1>::from_value(1.02));
    d.mean_reversion_speed_kappa = Dual2::variable(0., 0);
    let v = evaluate_gatheral_forward_start_cliquet_smile(&d).reset_integrated_variance_std;
    // At kappa=0, log(sqrt(B(2k,T1)) B(k,tau)) has slope −T2/2.
    close(v.d1[0], -v.val * 0.75, 1e-13);
    close(
        v.d2[0][0],
        v.val * (0.75 * 0.75 + 0.5 * 0.5 / 6. + 1. / 12.),
        1e-13,
    );
    let mut invalid = s;
    invalid.vol_of_vol_eta = 100.;
    let outside = evaluate_gatheral_forward_start_cliquet_smile(&invalid);
    assert_eq!(
        outside.black_scholes_forward_start_call,
        r.black_scholes_forward_start_call
    );
    assert!(outside.stochastic_vol_forward_start_call.is_nan());
}

#[test]
fn buehler_quotes_the_variance_curve_without_volatility_swap_convexity() {
    type J = Dual2<1>;
    let c = J::from_value;
    let mut s = BuehlerVarianceCurveSpec {
        short_variance_xi0: c(0.04),
        long_variance_xi_inf: c(0.04),
        hump_variance_amplitude_xi_hump: c(0.),
        fast_mean_reversion_kappa1: c(2.4),
        slow_mean_reversion_kappa2: c(0.55),
        fast_factor_vol_of_vol_omega1: c(1.35),
        slow_factor_vol_of_vol_omega2: c(0.45),
        factor_correlation_rho12: c(0.35),
        maturity_years_t: c(1.),
    };
    for t in [0., 1e-14, 0.5, 2.] {
        s.maturity_years_t = J::variable(t, 0);
        let flat = evaluate_buehler_consistent_double_exponential_variance_curve(&s);
        assert_eq!(
            flat.fair_variance_swap_volatility_strike.into_parts(),
            c(0.2).into_parts()
        );
        let tilted = evaluate_buehler_consistent_double_exponential_variance_curve(
            &BuehlerVarianceCurveSpec {
                long_variance_xi_inf: c(0.048),
                hump_variance_amplitude_xi_hump: c(0.015),
                ..s
            },
        );
        close(
            tilted.integrated_total_variance.d1[0],
            tilted.terminal_forward_variance.val,
            1e-13,
        );
        close(
            tilted.integrated_total_variance.d2[0][0],
            tilted.terminal_forward_variance.d1[0],
            1e-12,
        );
    }
    s.fast_mean_reversion_kappa1 = c(0.);
    s.slow_mean_reversion_kappa2 = c(0.);
    let no_reversion = evaluate_buehler_consistent_double_exponential_variance_curve(&s);
    close(
        no_reversion.effective_variance_swap_vol_of_vol.val,
        (1.35_f64.powi(2) + 0.45_f64.powi(2) + 2. * 0.35 * 1.35 * 0.45).sqrt(),
        1e-14,
    );
    s.factor_correlation_rho12 = c(-1.);
    s.slow_factor_vol_of_vol_omega2 = c(1.35);
    s.slow_mean_reversion_kappa2 = c(1e-12);
    let offset = evaluate_buehler_consistent_double_exponential_variance_curve(&s);
    close(
        offset.effective_variance_swap_vol_of_vol.val,
        1.35 * 2e-12 / 3_f64.sqrt(),
        1e-11,
    );
}

fn bkm<T: Real>(beta: T, gamma: T) -> BakshiKapadiaMadanMomentStripSpec<T> {
    let c = T::from_f64;
    BakshiKapadiaMadanMomentStripSpec {
        spot_price_s0: c(100.),
        atm_implied_vol_sigma0: c(0.2),
        smile_skew_slope_beta: beta,
        smile_curvature_gamma: gamma,
        risk_free_rate_r: c(0.04),
        dividend_yield_q: c(0.015),
        maturity_years_t: c(0.25),
    }
}

#[test]
fn bkm_discounted_log_moments_have_the_gaussian_limit_and_no_cash_units() {
    for spot in [1e-100, 1., 100., 500., 1e150] {
        for vol in [0., 1e-200, 1e-4, 0.2] {
            let mut s = bkm(0., 0.);
            s.spot_price_s0 = spot;
            s.atm_implied_vol_sigma0 = vol;
            let r = evaluate_bakshi_kapadia_madan_moment_strip(&s);
            let var = vol * vol * 0.25;
            let mu = 0.025 * 0.25 - var * 0.5;
            let d = (-0.01_f64).exp();
            close(
                r.bkm_quadratic_volatility_contract_v,
                d * (var + mu.powi(2)),
                1e-13,
            );
            close(
                r.bkm_cubic_skewness_contract_w,
                d * (mu.powi(3) + 3. * mu * var),
                1e-13,
            );
            close(
                r.bkm_quartic_kurtosis_contract_x,
                d * (mu.powi(4) + 6. * mu * mu * var + 3. * var * var),
                1e-13,
            );
            assert_eq!(r.model_free_annualized_volatility, vol);
            assert_eq!(r.model_free_risk_neutral_skewness, 0.);
            assert_eq!(r.model_free_risk_neutral_kurtosis, 3.);
            assert_eq!(r.cboe_skew_index_level, 100.);
        }
    }
}

#[test]
fn bkm_central_moments_and_shape_risk_match_an_independent_otm_strip() {
    type J = Dual2<3>;
    let mut s = bkm(J::variable(-0.25, 0), J::variable(0.4, 1));
    s.spot_price_s0 = J::variable(55., 2);
    let r = evaluate_bakshi_kapadia_madan_moment_strip(&s);
    // Adaptive OTM integration of the original BKM kernels. Shape risk
    // uses Black vega and volga at each strike, including the flat tails.
    for (x, y) in [
        (
            r.bkm_quadratic_volatility_contract_v.val,
            0.010933842065883787,
        ),
        (r.bkm_cubic_skewness_contract_w.val, -0.0009717370178944149),
        (r.bkm_quartic_kurtosis_contract_x.val, 0.000537358197030727),
        (r.model_free_annualized_volatility.val, 0.21017076241128158),
        (r.model_free_risk_neutral_kurtosis.val, 4.4798705507659955),
        (r.cboe_skew_index_level.val, 108.71195849056498),
    ] {
        close(x, y, 1e-12);
    }
    let skew = r.model_free_risk_neutral_skewness;
    assert_eq!(skew.d1[2], 0.);
    for (x, y) in [
        (skew.val, -0.8711958490564975),
        (skew.d1[0], 3.6267226424619152),
        (skew.d1[1], -0.23489507808688548),
        (skew.d2[0][0], -0.9111410909564146),
        (skew.d2[1][1], -0.07675243245223703),
        (skew.d2[0][1], 0.7011745177698869),
    ] {
        close(x, y, 1e-11);
    }
    let _guard = ql_ad::TapeScope::guard();
    let (a, b) = ql_ad::TapeScope::with_active(|t| (t.input(-0.25), t.input(0.4)));
    let reverse = ql_ad::TapeScope::gradient_from(
        evaluate_bakshi_kapadia_madan_moment_strip(&bkm(a, b)).model_free_risk_neutral_skewness,
    );
    close(reverse.gradient(a), skew.d1[0], 1e-12);
    close(reverse.gradient(b), skew.d1[1], 1e-12);
}

#[test]
fn lognormal_vix_preserves_the_atm_right_vega_and_futures_curvature() {
    type J = Dual2<1>;
    let c = J::from_value;
    let t = 1.5;
    let df = (-0.03_f64 * t).exp();
    for w in [0., 1e-9, 1e-4, 0.2] {
        let v = evaluate_gatheral_bergomi_vix_futures_and_vvix_smile(&GatheralBergomiVixVvixSpec {
            forward_variance_swap_var: c(0.04),
            vvix_vol_of_vol_omega: J::variable(w, 0),
            vix_option_strike_k: c(0.2),
            risk_free_rate: c(0.03),
            expiry_years_t: c(t),
        });
        let x = w * t.sqrt();
        let loss = -(-x * x / 2.).exp_m1();
        close(v.jensen_concavity_discount.val, 0.2 * loss, 1e-13);
        close(
            v.vix_variance_swap_replication_variance.val,
            -0.04 * (-x * x).exp_m1(),
            1e-13,
        );
        assert_eq!(
            v.vvix_log_contract_implied_vol.into_parts(),
            J::variable(w, 0).into_parts()
        );
        // At fixed K=sqrt(E[VIX²]) Black d1 vanishes for every omega.
        let p = v.black76_vix_call_price;
        close(
            p.val,
            df * 0.1 * (Real::erf(x / 2_f64.sqrt()) - loss),
            1e-11,
        );
        let pdf = (-x * x / 2.).exp() / std::f64::consts::TAU.sqrt();
        close(
            p.d1[0],
            df * 0.2 * t.sqrt() * (pdf - x * 0.5 * (-x * x / 2.).exp()),
            1e-11,
        );
        close(
            p.d2[0][0],
            df * 0.2 * t * (-x * pdf + (x * x - 1.) * 0.5 * (-x * x / 2.).exp()),
            1e-9,
        );
    }
}

#[test]
fn discrete_jump_strike_matches_conditional_gaussian_moments_and_exact_risk() {
    type J = Dual2<2>;
    let c = J::from_value;
    // Independent Gauss–Kronrod integration in sqrt(s). Differentiate the
    // Gaussian means for the jump and carry gradient and upper Hessian.
    for (sig, m, d, l, n, r, value, gradient, hessian) in [
        (
            0.2,
            0.,
            0.,
            0.,
            1.,
            0.22,
            0.23332618823507456,
            [0., 0.6826894921370859],
            [0., 0., 2.419707245191433],
        ),
        (
            0.2,
            -0.15,
            0.12,
            1.,
            2.,
            0.125,
            0.2508398087606646,
            [-0.4395458708660003, 0.1902450779075318],
            [2.0959427654322655, 0.15645124281972778, 1.489029104291647],
        ),
        (
            0.2,
            -0.2,
            0.2,
            0.6,
            12.,
            0.04,
            0.2669685732956575,
            [-0.2862243131015548, 0.01687601841745421],
            [
                1.1043718401393021,
                -0.05726830432828177,
                0.33324142671432944,
            ],
        ),
    ] {
        let mu = J::variable(m, 0);
        let rate = J::variable(r, 1);
        let result = evaluate_broadie_jain_discrete_sampling_jump_variance_swap(
            &BroadieJainVarianceSwapSpec {
                diffusive_volatility_sigma: c(sig),
                jump_intensity_lambda_j: c(l),
                mean_log_jump_mu_j: mu,
                std_log_jump_delta_j: c(d),
                risk_free_rate_r: rate,
                dividend_yield_q: c(0.),
                discrete_sampling_periods_n: c(n),
                maturity_years_t: c(1.),
            },
        );
        // Condition a single return on the Poisson count, then combine n independent squared returns.
        let drift = rate - 0.5 * sig * sig - (mu + 0.5 * d * d).exp_m1() * l;
        let mut p = (-l / n).exp();
        let (mut second, mut fourth) = (c(0.), c(0.));
        for j in 0..32 {
            let mean = drift / n + mu * (j as f64);
            let var = sig * sig / n + d * d * (j as f64);
            let square = mean * mean;
            second += (square + var) * p;
            fourth += (square * square + square * (6. * var) + 3. * var * var) * p;
            p *= l / n / (j + 1) as f64;
        }
        let expected = second * n;
        let second_moment = (fourth - second * second) * n + expected * expected;
        let reported = result.convexity_adjusted_vol_swap_strike;
        close(
            result.discrete_variance_swap_strike.val,
            expected.val,
            1e-13,
        );
        // Hölder and Jensen bound the volatility strike on either side.
        assert!(reported.val >= expected.val.powf(1.5) / second_moment.val.sqrt());
        assert!(reported.val <= expected.val.sqrt());
        close(reported.val, value, 1e-13);
        for i in 0..2 {
            assert!((reported.d1[i] - gradient[i]).abs() < 1e-12);
            for j in 0..2 {
                assert!((reported.d2[i][j] - hessian[i + j]).abs() < 1e-11);
            }
        }
    }
    let deterministic =
        evaluate_broadie_jain_discrete_sampling_jump_variance_swap(&BroadieJainVarianceSwapSpec {
            diffusive_volatility_sigma: 0.,
            jump_intensity_lambda_j: 0.,
            mean_log_jump_mu_j: 0.,
            std_log_jump_delta_j: 0.,
            risk_free_rate_r: 0.,
            dividend_yield_q: 0.,
            discrete_sampling_periods_n: 12.,
            maturity_years_t: 1.,
        });
    assert_eq!(deterministic.convexity_adjusted_vol_swap_strike, 0.);
}

#[test]
fn vix_fixed_strike_has_the_right_third_derivative() {
    type J = ql_ad::Jet1<Dual2<1>>;
    let c = J::from_f64;
    let v = evaluate_gatheral_bergomi_vix_futures_and_vvix_smile(&GatheralBergomiVixVvixSpec {
        forward_variance_swap_var: c(0.04),
        vvix_vol_of_vol_omega: J::variable(Dual2::variable(0., 0)),
        vix_option_strike_k: c(0.2),
        risk_free_rate: c(0.03),
        expiry_years_t: c(1.5),
    });
    let d3 = v.black76_vix_call_price.dv.d2[0][0];
    // At K=sqrt(V), d1=0 so C=DF sqrt(V)[exp(-s²/2)/2−Φ(-s)].
    close(
        d3,
        -0.2 * (-0.045_f64).exp() * 1.5_f64.powf(1.5) * 0_f64.norm_pdf(),
        1e-13,
    );
}

#[test]
fn merton_volatility_strikes_use_the_same_clock_for_rare_jumps() {
    // Broadie & Jain Table 2 jump parameters over one month. Integrate
    // equations (35), (36), (39) with n dt = T for both variance strikes.
    let g =
        evaluate_gatheral_varswap_log_strip_tail_truncation(&GatheralVarSwapTruncationJumpSpec {
            forward_price_f0: 100.,
            diffusive_vol_sigma: 0.1139,
            lower_cutoff_moneyness_kl_over_f: 0.,
            upper_cutoff_moneyness_ku_over_f: f64::INFINITY,
            jump_intensity_lambda_j: 0.11,
            mean_jump_log_size_mu_j: -0.14,
            jump_log_vol_sigma_j: 0.15,
            maturity_years_t: 1. / 12.,
        });
    close(
        g.fair_volatility_swap_convexity_adjusted,
        0.11838750722935053,
        1e-13,
    );
    let mut s = BroadieJainVarianceSwapSpec {
        diffusive_volatility_sigma: 0.1139,
        jump_intensity_lambda_j: 0.11,
        mean_log_jump_mu_j: -0.14,
        std_log_jump_delta_j: 0.15,
        risk_free_rate_r: 0.0319,
        dividend_yield_q: 0.,
        discrete_sampling_periods_n: 21.,
        maturity_years_t: 1. / 12.,
    };
    let daily = evaluate_broadie_jain_discrete_sampling_jump_variance_swap(&s);
    close(
        daily.convexity_adjusted_vol_swap_strike,
        0.11706880701377412,
        1e-13,
    );
    close(
        daily.continuous_variance_swap_strike,
        g.total_fair_variance_swap_strike,
        1e-14,
    );
    s.discrete_sampling_periods_n = 1e12;
    let limit = evaluate_broadie_jain_discrete_sampling_jump_variance_swap(&s);
    close(
        limit.convexity_adjusted_vol_swap_strike,
        g.fair_volatility_swap_convexity_adjusted,
        1e-11,
    );
    s.maturity_years_t = 0.;
    s.discrete_sampling_periods_n = 2.;
    // At zero maturity with two fixed observations the diffusion norm is Rayleigh.
    let instant = evaluate_broadie_jain_discrete_sampling_jump_variance_swap(&s);
    close(
        instant.convexity_adjusted_vol_swap_strike,
        0.1139 * std::f64::consts::PI.sqrt() / 2.,
        1e-13,
    );
}

#[test]
fn high_intensity_and_zero_intensity_jump_volatility_have_the_correct_limits() {
    type D = Dual2<1>;
    let c = D::from_value;
    for lambda in [0., 1e-15, 1000.] {
        let jump = -0.01;
        let sigma = 0.2;
        let l = D::variable(lambda, 0);
        let y = evaluate_gatheral_varswap_log_strip_tail_truncation(
            &GatheralVarSwapTruncationJumpSpec {
                forward_price_f0: c(100.),
                diffusive_vol_sigma: c(sigma),
                lower_cutoff_moneyness_kl_over_f: c(0.),
                upper_cutoff_moneyness_ku_over_f: c(f64::INFINITY),
                jump_intensity_lambda_j: l,
                mean_jump_log_size_mu_j: c(jump),
                jump_log_vol_sigma_j: c(0.),
                maturity_years_t: c(1.),
            },
        )
        .fair_volatility_swap_convexity_adjusted;
        let rate = 0.5 * sigma * sigma;
        let z = evaluate_broadie_jain_discrete_sampling_jump_variance_swap(
            &BroadieJainVarianceSwapSpec {
                diffusive_volatility_sigma: c(sigma),
                jump_intensity_lambda_j: l,
                mean_log_jump_mu_j: c(jump),
                std_log_jump_delta_j: c(0.),
                risk_free_rate_r: c(rate),
                dividend_yield_q: c(0.),
                discrete_sampling_periods_n: c(1.),
                maturity_years_t: c(1.),
            },
        )
        .convexity_adjusted_vol_swap_strike;
        // Condition on deterministic jumps. The single return has a folded normal law.
        let (mut cy, mut cz) = (c(0.), c(0.));
        for j in 0..=1400 {
            let p = ql_math::poisson_pmf(j, l);
            let m = c(jump * j as f64) + rate - 0.5 * sigma * sigma - l * jump.exp_m1();
            cy += p * (sigma * sigma + jump * jump * j as f64).sqrt();
            cz += p
                * (((m / sigma).norm_cdf() * 2. - 1.) * m + (m / sigma).norm_pdf() * (2. * sigma));
        }
        for (got, reference) in [(y, cy), (z, cz)] {
            close(got.val, reference.val, 1e-12);
            assert!((got.d1[0] - reference.d1[0]).abs() < 1e-12);
            assert!((got.d2[0][0] - reference.d2[0][0]).abs() < 1e-12);
        }
    }
}

#[test]
fn concentrated_poisson_counts_preserve_the_mean_absolute_deviation() {
    type D = Dual2<1>;
    let c = D::from_value;
    let mu = -0.6_f64;
    // Center one return on its Poisson count. At half-integers the nearest
    // count is more than 150 standard deviations away in the noisy case.
    for (q, d) in [(99_999.5, 0.), (100_000.5, 1e-8), (1e12 + 0.5, 0.)] {
        let lambda = D::variable(q, 0);
        let price = evaluate_broadie_jain_discrete_sampling_jump_variance_swap(
            &BroadieJainVarianceSwapSpec {
                diffusive_volatility_sigma: c(0.),
                jump_intensity_lambda_j: lambda,
                mean_log_jump_mu_j: c(mu),
                std_log_jump_delta_j: c(d),
                risk_free_rate_r: lambda * ((mu + 0.5 * d * d).exp_m1() - mu),
                dividend_yield_q: c(0.),
                discrete_sampling_periods_n: c(1.),
                maturity_years_t: c(1.),
            },
        )
        .convexity_adjusted_vol_swap_strike;
        // E|N−q| = 2q P(N=floor(q)) by the Poisson size-bias identity.
        let expected = ql_math::poisson_pmf(q as u64, lambda) * lambda * (2. * mu.abs());
        close(price.val, expected.val, 1e-12);
        close(price.d1[0], expected.d1[0], 1e-8);
        close(price.d2[0][0], expected.d2[0][0], 1e-9);
    }
}

#[test]
fn diffusion_right_vega_accounts_for_the_zero_jump_atom() {
    type D = Dual2<1>;
    let c = D::from_value;
    let sigma = D::variable(0., 0);
    let g =
        evaluate_gatheral_varswap_log_strip_tail_truncation(&GatheralVarSwapTruncationJumpSpec {
            forward_price_f0: c(100.),
            diffusive_vol_sigma: sigma,
            lower_cutoff_moneyness_kl_over_f: c(0.),
            upper_cutoff_moneyness_ku_over_f: c(f64::INFINITY),
            jump_intensity_lambda_j: c(0.25),
            mean_jump_log_size_mu_j: c(-0.2),
            jump_log_vol_sigma_j: c(0.),
            maturity_years_t: c(1.),
        })
        .fair_volatility_swap_convexity_adjusted;
    close(g.d1[0], (-0.25_f64).exp(), 1e-13);
    let curvature = (1..30)
        .map(|j| ql_math::poisson_pmf(j, 0.25) / (0.2 * (j as f64).sqrt()))
        .sum();
    close(g.d2[0][0], curvature, 1e-12);
    let v =
        evaluate_broadie_jain_discrete_sampling_jump_variance_swap(&BroadieJainVarianceSwapSpec {
            diffusive_volatility_sigma: sigma,
            jump_intensity_lambda_j: c(0.),
            mean_log_jump_mu_j: c(-0.2),
            std_log_jump_delta_j: c(0.),
            risk_free_rate_r: c(0.),
            dividend_yield_q: c(0.),
            discrete_sampling_periods_n: c(2.),
            maturity_years_t: c(1.),
        })
        .convexity_adjusted_vol_swap_strike;
    // Two centered diffusive returns have a Rayleigh norm.
    close(v.d1[0], std::f64::consts::PI.sqrt() / 2., 1e-13);
    close(v.d2[0][0], 0., 1e-13);
}

#[test]
fn vix_preserves_small_variance_on_long_clocks() {
    let v = evaluate_gatheral_bergomi_vix_futures_and_vvix_smile(&GatheralBergomiVixVvixSpec {
        forward_variance_swap_var: 0.04,
        vvix_vol_of_vol_omega: 1e-200,
        vix_option_strike_k: 0.2,
        risk_free_rate: 0.,
        expiry_years_t: 1e300,
    });
    close(v.jensen_concavity_discount * 1e100, 0.1, 1e-13);
    close(
        v.vix_variance_swap_replication_variance * 1e100,
        0.04,
        1e-13,
    );
    close(
        v.black76_vix_call_price * 1e50,
        0.2 * 0_f64.norm_pdf(),
        1e-13,
    );
}

#[test]
fn no_jump_return_contributes_to_the_right_intensity_derivatives() {
    type D = Dual2<1>;
    let c = D::from_value;
    for mu in [-0.1_f64, 0.1] {
        let carry = mu.exp_m1().abs();
        for n in [1_f64, 2., 252.] {
            // At most two events enter these derivatives. Conditional on two,
            // they share an observation with probability 1/n.
            let two = mu.abs() * (2. / n + (1. - 1. / n) * 2_f64.sqrt());
            let slope = mu.abs() + carry / n.sqrt();
            let curvature = two - 2. * (slope + carry / n);
            for lambda in [0., 1e-20] {
                let v = evaluate_broadie_jain_discrete_sampling_jump_variance_swap(
                    &BroadieJainVarianceSwapSpec {
                        diffusive_volatility_sigma: c(0.),
                        jump_intensity_lambda_j: D::variable(lambda, 0),
                        mean_log_jump_mu_j: c(mu),
                        std_log_jump_delta_j: c(0.),
                        risk_free_rate_r: c(0.),
                        dividend_yield_q: c(0.),
                        discrete_sampling_periods_n: c(n),
                        maturity_years_t: c(1.),
                    },
                )
                .convexity_adjusted_vol_swap_strike;
                close(v.val * 1e20, slope * (lambda * 1e20), 1e-12);
                close(v.d1[0], slope, 1e-12);
                close(v.d2[0][0], curvature, 1e-12);
            }
        }
    }
}

#[test]
fn tiny_jump_intensities_preserve_finite_compensators_and_the_diffusion_norm() {
    let mut s = BroadieJainVarianceSwapSpec {
        diffusive_volatility_sigma: 0.,
        jump_intensity_lambda_j: 1e-312,
        mean_log_jump_mu_j: 720.,
        std_log_jump_delta_j: 0.,
        risk_free_rate_r: 0.,
        dividend_yield_q: 0.,
        discrete_sampling_periods_n: 1.,
        maturity_years_t: 1.,
    };
    let v = evaluate_broadie_jain_discrete_sampling_jump_variance_swap(&s);
    let drift = (s.jump_intensity_lambda_j.ln() + 720.).exp();
    close(v.discrete_variance_swap_strike, drift * drift, 1e-12);
    close(v.convexity_adjusted_vol_swap_strike, drift, 1e-12);
    s.jump_intensity_lambda_j = 0.;
    let disabled = evaluate_broadie_jain_discrete_sampling_jump_variance_swap(&s);
    assert_eq!(disabled.convexity_adjusted_vol_swap_strike, 0.);

    // Divide by λ before taking the limit σ=λ→0. The zero-count term
    // becomes a folded normal and one jump contributes |μ|.
    let lambda = 1e-270;
    s.mean_log_jump_mu_j = 0.2;
    s.jump_intensity_lambda_j = lambda;
    s.diffusive_volatility_sigma = lambda;
    let v = evaluate_broadie_jain_discrete_sampling_jump_variance_swap(&s);
    let a = 0.2_f64.exp_m1();
    let atom = 2. * a.norm_pdf() + a * (2. * a.norm_cdf() - 1.);
    close(
        v.convexity_adjusted_vol_swap_strike / lambda,
        atom + 0.2,
        1e-12,
    );
    let c =
        evaluate_gatheral_varswap_log_strip_tail_truncation(&GatheralVarSwapTruncationJumpSpec {
            forward_price_f0: 100.,
            diffusive_vol_sigma: lambda,
            lower_cutoff_moneyness_kl_over_f: 0.,
            upper_cutoff_moneyness_ku_over_f: f64::INFINITY,
            jump_intensity_lambda_j: lambda,
            mean_jump_log_size_mu_j: 0.2,
            jump_log_vol_sigma_j: 0.,
            maturity_years_t: 1.,
        });
    close(
        c.fair_volatility_swap_convexity_adjusted / lambda,
        1.2,
        1e-12,
    );
    s.jump_intensity_lambda_j = ((1_u64 << 52) + 1) as f64;
    let unresolved = evaluate_broadie_jain_discrete_sampling_jump_variance_swap(&s);
    assert!(unresolved.discrete_variance_swap_strike.is_finite());
    assert!(unresolved.convexity_adjusted_vol_swap_strike.is_nan());
}

#[test]
fn discrete_jump_strike_retains_reverse_risk_in_the_jump_and_carry_terms() {
    use ql_ad::{TapeScope, TapeVar};
    let _scope = TapeScope::guard_with_hessian();
    let (mu, rate) = TapeScope::with_active(|t| (t.input(-0.08), t.input(0.045)));
    let c = TapeVar::from_f64;
    let v =
        evaluate_broadie_jain_discrete_sampling_jump_variance_swap(&BroadieJainVarianceSwapSpec {
            diffusive_volatility_sigma: c(0.18),
            jump_intensity_lambda_j: c(0.6),
            mean_log_jump_mu_j: mu,
            std_log_jump_delta_j: c(0.12),
            risk_free_rate_r: rate,
            dividend_yield_q: c(0.015),
            discrete_sampling_periods_n: c(52.),
            maturity_years_t: c(1.),
        })
        .convexity_adjusted_vol_swap_strike;
    let (price, g, h) = TapeScope::with_active(|t| t.value_grad_and_hessian(&v, &[mu, rate]));
    close(price, 0.2050851688685005, 1e-13);
    close(g[0], -0.17042590134247154, 1e-12);
    close(g[1], 0.002133734996751342, 1e-12);
    close(h[0][1], -0.013929836344917693, 1e-12);
}

#[test]
fn jump_variance_distinguishes_the_log_strip_and_quadratic_variation() {
    type J = Dual2<1>;
    let c = J::from_value;
    let mut s = GatheralVarSwapTruncationJumpSpec {
        forward_price_f0: c(100.),
        diffusive_vol_sigma: c(0.2),
        lower_cutoff_moneyness_kl_over_f: c(0.8),
        upper_cutoff_moneyness_ku_over_f: c(1.2),
        jump_intensity_lambda_j: c(0.5),
        mean_jump_log_size_mu_j: J::variable(-0.12, 0),
        jump_log_vol_sigma_j: c(0.08),
        maturity_years_t: c(1.),
    };
    let qv = 0.5 * (0.12 * 0.12 + 0.08 * 0.08);
    let log_payoff = (-0.12_f64 + 0.08 * 0.08 * 0.5).exp_m1() + 0.12;
    for f in [1., 100., 500.] {
        s.forward_price_f0 = c(f);
        let report = evaluate_gatheral_varswap_log_strip_tail_truncation(&s);
        close(
            report.corridor_replicated_diffusive_variance.val,
            0.03411535421472404,
            1e-13,
        );
        close(
            report.wing_truncation_variance_loss.val,
            0.04 - 0.03411535421472404,
            1e-13,
        );
        close(
            report.third_order_jump_skew_error.val,
            log_payoff - qv,
            1e-13,
        );
        let total = report.total_fair_variance_swap_strike;
        close(total.val, 0.04 + qv, 1e-14);
        close(total.d1[0], -0.12, 1e-14);
        close(total.d2[0][0], 1., 1e-14);
    }
    s.mean_jump_log_size_mu_j = J::variable(1e-12, 0);
    s.jump_log_vol_sigma_j = c(0.);
    let tiny = evaluate_gatheral_varswap_log_strip_tail_truncation(&s);
    close(tiny.third_order_jump_skew_error.val * 6e36, 1., 1e-12);
    close(tiny.third_order_jump_skew_error.d1[0] * 2e24, 1., 1e-12);
    s.lower_cutoff_moneyness_kl_over_f = c(0.);
    s.upper_cutoff_moneyness_ku_over_f = c(f64::INFINITY);
    let all = evaluate_gatheral_varswap_log_strip_tail_truncation(&s);
    assert_eq!(all.wing_truncation_variance_loss.val, 0.);
}

#[test]
fn continuous_svj_and_carr_lee_share_the_integrated_cir_moments() {
    let c = Dual2::<1>::from_value;
    for (speed, xi, expected) in [
        (0., 0.4, 0.0048),
        (1e-6, 0.4, 0.004799995733335548),
        (1.8, 0.4, 0.001194991786187404),
        (1.8, 0., 0.),
    ] {
        let k = Dual2::variable(speed, 0);
        let carr = evaluate_carr_lee_robust_volatility_swap_convexity_correction(
            &CarrLeeVolatilitySwapSpec {
                initial_variance_v0: c(0.09),
                long_run_variance_theta: c(0.04),
                mean_reversion_speed_kappa: k,
                vol_of_vol_xi: c(xi),
                realized_variance_skewness_gamma: c(0.),
                maturity_years_t: c(1.),
            },
        );
        let sepp = |lambda| {
            evaluate_broadie_jain_sepp_svj_volatility_swap_convexity(
                &BroadieJainSeppSvjVolatilitySwapSpec {
                    initial_variance_v0: c(0.09),
                    long_run_variance_theta: c(0.04),
                    mean_reversion_kappa: k,
                    vol_of_vol_xi: c(xi),
                    jump_intensity_lambda_j: c(lambda),
                    jump_mean_mu_j: c(-0.2),
                    jump_std_sigma_j: c(0.1),
                    maturity_years_t: c(1.),
                },
            )
        };
        let pure = sepp(0.);
        close(carr.integrated_variance_of_variance.val, expected, 1e-13);
        assert_eq!(
            carr.integrated_variance_of_variance.into_parts(),
            pure.realized_variance_of_variance.into_parts()
        );
        assert_eq!(
            carr.volatility_swap_fair_strike_k_vol.into_parts(),
            pure.svj_fair_volatility_strike.into_parts()
        );
        if speed == 0. {
            close(
                carr.integrated_variance_of_variance.d1[0],
                xi * xi * (0.04 / 12. - 0.09 / 3.),
                1e-14,
            );
        }
        let jumps = sepp(0.5);
        close(
            jumps.realized_variance_of_variance.val,
            expected + 0.5 * (0.0016 + 0.0024 + 0.0003),
            1e-13,
        );
        close(
            jumps.svj_fair_variance_strike.val,
            pure.svj_fair_variance_strike.val + 0.025,
            1e-13,
        );
    }
}

#[test]
fn entropy_and_log_strips_use_the_same_smile_and_cash_units() {
    type J = Dual2<2>;
    let c = J::from_value;
    let mut s = FukasawaNeubergerGammaSkewnessSwapSpec {
        forward_price_f0: c(125.),
        atm_volatility_sigma0: c(0.2),
        log_moneyness_skew_slope_alpha: J::variable(-0.18, 0),
        log_moneyness_curvature_beta: J::variable(0.25, 1),
        realized_spot_weighted_variance: c(0.042),
        maturity_years_t: c(0.5),
        variance_notional_n_var: c(100.),
    };
    let r = evaluate_fukasawa_neuberger_gamma_skewness_swap_strip(&s);
    // Independent integration of 2Q/K² and 2Q/(FK). Differentiate
    // Black premiums inside the integral, with the same clipped log strike.
    let gamma = r.fair_gamma_swap_variance_strike;
    for (x, y) in [
        (
            r.fair_variance_swap_variance_strike.val,
            0.046795035853377215,
        ),
        (gamma.val, 0.043400208340080626),
        (gamma.d1[0], -0.03610596331743342),
        (gamma.d1[1], 0.013521483924420232),
        (gamma.d2[0][0], 0.3576908597202205),
        (gamma.d2[0][1], -0.12781705692638878),
        (gamma.d2[1][1], 0.06714538852529969),
        (
            r.neuberger_model_free_skewness_swap_rate.val,
            -1.8003791667080176,
        ),
    ] {
        close(x, y, 1e-12);
    }
    s.realized_spot_weighted_variance = gamma;
    for f in [1e-150, 1., 100., 1e150] {
        s.forward_price_f0 = c(f);
        let par = evaluate_fukasawa_neuberger_gamma_skewness_swap_strip(&s);
        assert_eq!(
            par.gamma_swap_mark_to_market_npv.into_parts(),
            c(0.).into_parts()
        );
    }
    s.log_moneyness_skew_slope_alpha = c(0.);
    s.log_moneyness_curvature_beta = c(0.);
    s.realized_spot_weighted_variance = c(0.05);
    let flat = evaluate_fukasawa_neuberger_gamma_skewness_swap_strip(&s);
    assert_eq!(
        flat.fair_gamma_swap_variance_strike.into_parts(),
        flat.fair_variance_swap_variance_strike.into_parts()
    );
    assert_eq!(
        flat.neuberger_model_free_skewness_swap_rate.into_parts(),
        c(0.).into_parts()
    );
    close(flat.gamma_swap_mark_to_market_npv.val, 1., 1e-14);
}

#[test]
fn carr_madan_separates_otm_strips_and_grid_proxy() {
    let mut s = CarrMadanNeubergerLogContractReplicationSpec {
        atm_implied_volatility_sigma: 0.2,
        smile_skew_slope_psi: 0.,
        smile_wing_curvature_kappa: 0.,
        strike_grid_spacing_dk: 0.025,
        discrete_rebalancing_count_n: 252.,
        maturity_years_t: 1.,
    };
    let flat = evaluate_carr_madan_neuberger_log_contract_variance_replication(&s);
    close(
        flat.otm_put_strip_variance_contribution,
        0.02106278337377,
        1e-12,
    );
    close(
        flat.otm_call_strip_variance_contribution,
        0.01893721662623,
        1e-12,
    );
    close(flat.fair_variance_swap_strike, 0.04, 1e-13);
    s.maturity_years_t = 0.5;
    s.smile_skew_slope_psi = -0.18;
    s.smile_wing_curvature_kappa = 0.25;
    let fine = evaluate_carr_madan_neuberger_log_contract_variance_replication(&s);
    close(fine.fair_variance_swap_strike, 0.046795035853377215, 1e-12);
    s.discrete_rebalancing_count_n /= 4.;
    let coarse = evaluate_carr_madan_neuberger_log_contract_variance_replication(&s);
    assert_eq!(
        coarse.fair_variance_swap_strike,
        fine.fair_variance_swap_strike
    );
    close(
        coarse.discrete_replication_rmse,
        2. * fine.discrete_replication_rmse,
        1e-13,
    );
}

#[test]
fn nearly_offsetting_exponential_loadings_keep_their_long_maturity_limit() {
    type J = Dual2<1>;
    let c = J::from_value;
    for (x, y, t) in [
        (40., 40.000000000001, 1.),
        (11., 11.00000001, 7.),
        (100., 100.00001, 10.),
    ] {
        let s = BuehlerVarianceCurveSpec {
            short_variance_xi0: c(0.04),
            long_variance_xi_inf: c(0.04),
            hump_variance_amplitude_xi_hump: c(0.),
            fast_mean_reversion_kappa1: c(x),
            slow_mean_reversion_kappa2: c(y),
            fast_factor_vol_of_vol_omega1: c(1.),
            slow_factor_vol_of_vol_omega2: c(1.),
            factor_correlation_rho12: c(-1.),
            maturity_years_t: J::variable(t, 0),
        };
        let norm = evaluate_buehler_consistent_double_exponential_variance_curve(&s)
            .effective_variance_swap_vol_of_vol;
        // Beyond 40 decay times, extending the squared norm to infinity
        // changes all three reference values by less than double precision.
        let expected = (y - x) / (2. * x * y * (x + y) * t).sqrt();
        close(norm.val, expected, 1e-13);
        close(norm.d1[0], -0.5 * expected / t, 1e-13);
        close(norm.d2[0][0], 0.75 * expected / (t * t), 1e-13);
    }
}

#[test]
fn smile_strip_and_far_tail_keep_atm_volatility_risk() {
    type J = Dual2<1>;
    let c = J::from_value;
    // Adaptive integration of the normalized OTM premium, vega and volga.
    let s = CarrMadanNeubergerLogContractReplicationSpec {
        atm_implied_volatility_sigma: J::variable(0.05, 0),
        smile_skew_slope_psi: c(-0.2),
        smile_wing_curvature_kappa: c(0.45),
        strike_grid_spacing_dk: c(0.025),
        discrete_rebalancing_count_n: c(252.),
        maturity_years_t: c(10.),
    };
    let call = evaluate_carr_madan_neuberger_log_contract_variance_replication(&s)
        .otm_call_strip_variance_contribution;
    close(call.val, 0.0006669504137598089, 1e-11);
    close(call.d1[0], 0.02704994111140887, 1e-11);
    close(call.d2[0][0], 0.5657141121232675, 1e-10);
    // Closed-form truncated Gaussian moments, evaluated at 90 digits.
    let r =
        evaluate_gatheral_varswap_log_strip_tail_truncation(&GatheralVarSwapTruncationJumpSpec {
            forward_price_f0: c(100.),
            diffusive_vol_sigma: J::variable(1e-5, 0),
            lower_cutoff_moneyness_kl_over_f: c(0.9998900060497782),
            upper_cutoff_moneyness_ku_over_f: c(1.0001300084503661),
            jump_intensity_lambda_j: c(0.),
            mean_jump_log_size_mu_j: c(0.),
            jump_log_vol_sigma_j: c(0.),
            maturity_years_t: c(1.),
        })
        .wing_truncation_variance_loss;
    close(r.val * 1e40, 3.0351885488239543, 1e-10);
    close(r.d1[0] * 1e33, 3.82153103690018, 1e-10);
    close(r.d2[0][0] * 1e26, 4.699876171389171, 1e-10);
}

#[test]
fn two_factor_skew_requires_a_feasible_joint_shock_and_nonzero_normalization() {
    type J = Dual2<1>;
    let c = J::from_value;
    let base = BergomiTwoFactorSkewTermStructureSpec {
        flat_forward_variance_xi0: c(0.04),
        vol_of_vol_omega: c(0.8),
        mixing_weight_theta: c(0.25),
        fast_mean_reversion_k1: c(1.),
        slow_mean_reversion_k2: c(1.),
        factor_corr_rho12: c(-1.),
        spot_fast_corr_rho_s1: c(0.25),
        spot_slow_corr_rho_s2: c(0.25),
        maturity_years_t: c(1.),
    };
    for bad in [
        base,
        BergomiTwoFactorSkewTermStructureSpec {
            factor_corr_rho12: c(-0.9),
            spot_fast_corr_rho_s1: c(0.9),
            spot_slow_corr_rho_s2: c(0.9),
            ..base
        },
        BergomiTwoFactorSkewTermStructureSpec {
            mixing_weight_theta: c(0.5),
            spot_slow_corr_rho_s2: c(-0.25),
            ..base
        },
    ] {
        let r = evaluate_bergomi_two_factor_skew_term_structure(&bad);
        assert!(r.bergomi_normalization_alpha_theta.val.is_nan());
        assert!(r.instantaneous_fwd_var_vol_of_vol.val.is_nan());
        assert!(r.atmf_implied_vol_skew_slope.val.is_nan());
    }
    for (rho, alpha) in [(-1., 2.), (1., 1.)] {
        let r = evaluate_bergomi_two_factor_skew_term_structure(
            &BergomiTwoFactorSkewTermStructureSpec {
                factor_corr_rho12: J::variable(rho, 0),
                spot_slow_corr_rho_s2: c(rho * 0.25),
                ..base
            },
        );
        let a = r.bergomi_normalization_alpha_theta;
        close(a.val, alpha, 1e-14);
        close(a.d1[0], -0.1875 * alpha.powi(3), 1e-14);
        close(a.d2[0][0], 3. * 0.1875_f64.powi(2) * alpha.powi(5), 1e-14);
        close(
            r.instantaneous_fwd_var_vol_of_vol.val,
            0.032 * (-1_f64).exp(),
            1e-14,
        );
        close(
            r.atmf_implied_vol_skew_slope.val,
            0.1 * (-1_f64).exp(),
            1e-14,
        );
    }
    let r =
        evaluate_bergomi_two_factor_skew_term_structure(&BergomiTwoFactorSkewTermStructureSpec {
            flat_forward_variance_xi0: c(1e200),
            maturity_years_t: c(800.),
            factor_corr_rho12: c(1.),
            ..base
        });
    let reference = 0.8 * (1e100 * (-400_f64).exp()).powi(2);
    close(
        r.instantaneous_fwd_var_vol_of_vol.val / reference,
        1.,
        1e-13,
    );
    let _scope = ql_ad::TapeScope::guard();
    let theta = ql_ad::TapeScope::with_active(|t| t.input(0.25));
    let c = ql_ad::TapeVar::from_f64;
    let before = ql_ad::TapeScope::with_active(|t| t.ops.len());
    let v =
        evaluate_bergomi_two_factor_skew_term_structure(&BergomiTwoFactorSkewTermStructureSpec {
            flat_forward_variance_xi0: c(0.04),
            vol_of_vol_omega: c(0.8),
            mixing_weight_theta: theta,
            fast_mean_reversion_k1: c(1.),
            slow_mean_reversion_k2: c(1.),
            factor_corr_rho12: c(-1.),
            spot_fast_corr_rho_s1: c(0.9),
            spot_slow_corr_rho_s2: c(0.9),
            maturity_years_t: c(1.),
        });
    assert!(v.atmf_implied_vol_skew_slope.val().is_nan());
    assert_eq!(ql_ad::TapeScope::with_active(|t| t.ops.len()), before);
}

#[test]
fn double_exponential_term_slope_and_rms_survive_large_decay() {
    type J = Dual2<1>;
    let c = J::from_value;
    let base = BuehlerVarianceCurveSpec {
        short_variance_xi0: c(1e200),
        long_variance_xi_inf: c(0.),
        hump_variance_amplitude_xi_hump: c(1e200),
        fast_mean_reversion_kappa1: c(1.),
        slow_mean_reversion_kappa2: c(1.),
        fast_factor_vol_of_vol_omega1: c(1.),
        slow_factor_vol_of_vol_omega2: c(1.),
        factor_correlation_rho12: c(0.),
        maturity_years_t: J::variable(800., 0),
    };
    let r = evaluate_buehler_consistent_double_exponential_variance_curve(&base);
    let late = (1e100 * (-400_f64).exp()).powi(2);
    close(r.terminal_forward_variance.val / late, 801., 1e-13);
    close(r.integrated_total_variance.d1[0] / late, 801., 1e-13);
    close(r.integrated_total_variance.d2[0][0] / late, -800., 1e-13);
    let r =
        evaluate_buehler_consistent_double_exponential_variance_curve(&BuehlerVarianceCurveSpec {
            fast_mean_reversion_kappa1: c(1e200),
            slow_mean_reversion_kappa2: c(1e200),
            maturity_years_t: c(1e200),
            ..base
        });
    close(r.integrated_total_variance.val, 2., 1e-13);
    close(
        r.fair_variance_swap_volatility_strike.val / 1e-100,
        2_f64.sqrt(),
        1e-13,
    );
    close(r.effective_variance_swap_vol_of_vol.val / 1e-200, 1., 1e-13);
    let r =
        evaluate_buehler_consistent_double_exponential_variance_curve(&BuehlerVarianceCurveSpec {
            short_variance_xi0: c(0.),
            slow_mean_reversion_kappa2: c(1e-200),
            maturity_years_t: J::variable(1e-200, 0),
            ..base
        });
    close(r.terminal_forward_variance.val / 1e-200, 1., 1e-13);
    close(r.integrated_total_variance.d1[0] / 1e-200, 1., 1e-13);
    close(r.integrated_total_variance.d2[0][0], 1., 1e-13);
}

#[test]
fn flat_heston_and_svi_limits_preserve_the_clock_and_zero_calendar_slope() {
    type D = Dual2<1>;
    let c = D::from_value;
    for (t, level) in [(1e-14, 0.2), (1., 1e-8)] {
        let v = D::variable(level, 0);
        let mut s = GatheralLsvGyongyLeverageSpec {
            forward: c(100.),
            strike: c(100.),
            expiry: c(t),
            svi_a: v * v * t,
            svi_b: c(0.),
            svi_rho: c(0.),
            svi_m: c(0.),
            svi_sigma: c(0.2),
            dw_dt_atm: v * v,
            heston_v0: v * v,
            heston_theta: v * v,
            heston_kappa: c(1.),
            heston_eta: c(0.),
            heston_rho: c(0.),
        };
        let r = evaluate_gatheral_gyongy_lsv_leverage(&s);
        for value in [
            r.implied_vol,
            r.dupire_local_vol,
            r.conditional_stochastic_vol,
            r.geodesic_implied_vol,
        ] {
            close(value.val, level, 1e-13);
            close(value.d1[0], 1., 1e-13);
            assert!((value.d2[0][0] * level).abs() < 1e-13);
        }
        close(r.gyongy_leverage_ratio.val, 1., 1e-13);
        s.dw_dt_atm = c(0.);
        let flat = evaluate_gatheral_gyongy_lsv_leverage(&s);
        assert_eq!(flat.dupire_local_vol.val, 0.);
        assert_eq!(flat.geodesic_implied_vol.val, 0.);
        s.dw_dt_atm = c(-0.01);
        let invalid = evaluate_gatheral_gyongy_lsv_leverage(&s);
        assert!(invalid.dupire_local_vol.val.is_nan());
        assert!(invalid.gyongy_leverage_ratio.val.is_nan());
    }
}

#[test]
fn leverage_respects_absorbed_variance_and_rejects_negative_density() {
    let mut s = GatheralLsvGyongyLeverageSpec {
        forward: 1.,
        strike: 1.,
        expiry: 1.,
        svi_a: 0.04,
        svi_b: 0.,
        svi_rho: -0.7,
        svi_m: 0.,
        svi_sigma: 0.1,
        dw_dt_atm: 0.04,
        heston_v0: 0.,
        heston_theta: 0.,
        heston_kappa: 1.,
        heston_eta: 0.,
        heston_rho: 0.,
    };
    let zero = evaluate_gatheral_gyongy_lsv_leverage(&s);
    assert_eq!(zero.conditional_stochastic_vol, 0.);
    assert!(zero.gyongy_leverage_ratio.is_nan());
    s.heston_kappa = 0.;
    s.heston_theta = 0.04;
    s.heston_eta = 0.5;
    let absorbed = evaluate_gatheral_gyongy_lsv_leverage(&s);
    assert_eq!(absorbed.conditional_stochastic_vol, 0.);
    assert!(absorbed.gyongy_leverage_ratio.is_nan());

    s.heston_eta = 0.;
    s.heston_kappa = 1e-14;
    let grown = evaluate_gatheral_gyongy_lsv_leverage(&s);
    let expected = 0.2 * (-(-1e-14_f64).exp_m1()).sqrt();
    assert!((grown.conditional_stochastic_vol / expected - 1.).abs() < 1e-14);

    s.heston_theta = 0.;
    s.heston_v0 = 0.04;
    s.heston_kappa = 800.;
    let decayed = evaluate_gatheral_gyongy_lsv_leverage(&s);
    assert!((decayed.conditional_stochastic_vol / (0.2 * (-400f64).exp()) - 1.).abs() < 1e-14);
    s.svi_b = 0.5;
    s.strike = (-0.25f64).exp();
    let invalid = evaluate_gatheral_gyongy_lsv_leverage(&s);
    assert!(invalid.durrleman_g < 0.);
    assert!(invalid.dupire_local_vol.is_nan());
    assert!(invalid.geodesic_implied_vol.is_nan());
    assert!(invalid.gyongy_leverage_ratio.is_nan());
}
