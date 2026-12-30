//! Interval identities under the domestic LGM numeraire and the forward measure.
use ql_ad::{Dual2, Real, TapeScope, TapeVar};
use ql_curves::{FlatForwardCurve, YieldTermStructure};
use ql_models::{
    AnalyticCcLgmFxHestonEngine, AnalyticCcLgmFxOptionEngine, CamImpliedFxVol,
    CamImpliedYieldCurve, CcLgmFxOptionVegaParConverter, Complex, CrossAssetError,
    CrossAssetHestonModel, CrossAssetHestonPropagator, CrossAssetModel, CrossAssetStepPropagator,
    FxBsComponent, FxHestonComponent, FxOptionQuote, InfJyComponent, IrLgm1fParametrization as Lgm,
    calibrate_cam_fx_vols,
};
use ql_time::Date;

fn close(value: f64, expected: f64, tol: f64) {
    assert!(
        (value - expected).abs() <= tol * expected.abs(),
        "{value:.16e} != {expected:.16e}"
    );
}

// B(a,t), integral B and integral B² for a constant positive reversion.
fn hw(a: f64, t: f64) -> (f64, f64, f64) {
    let b = -(-a * t).exp_m1() / a;
    let b2 = -(-2. * a * t).exp_m1() / (2. * a);
    (b, (t - b) / a, (t - 2. * b + b2) / (a * a))
}

#[test]
fn adjacent_knots_preserve_a_unit_pulse_and_its_risk() {
    type D = Dual2<1>;
    let c = D::from_value;
    let (a, b) = (1., 1f64.next_up());
    let k = vec![a, b];
    let x = D::variable(1., 0) / (b - a).sqrt();
    let sigmas = vec![c(0.), x, c(0.)];
    let check = |v: D| {
        close(v.val, 1., 2e-14);
        close(v.d1[0], 2., 2e-14);
        close(v.d2[0][0], 2., 2e-14);
    };
    for ir in [
        Lgm::from_lgm_piecewise(k.clone(), vec![c(0.); 3], sigmas.clone()),
        Lgm::from_hull_white_grids(&[b], vec![c(0.), c(0.05)], &k, sigmas.clone()),
    ] {
        let ir = ir.unwrap();
        assert_eq!(ir.knot_times(), &k);
        assert_eq!(ir.alpha(a).into_parts(), x.into_parts());
        assert_eq!(ir.alpha(b).into_parts(), c(0.).into_parts());
        check(ir.zeta(2.));
    }
    let z = Lgm::from_lgm_constant(c(0.), c(0.)).unwrap();
    let fx = FxBsComponent::piecewise(c(1.), k.clone(), sigmas.clone()).unwrap();
    let jy = InfJyComponent::try_new(z.clone(), z.clone(), c(1.), k, sigmas, c(0.), c(0.), c(0.))
        .unwrap();
    let model = CrossAssetModel::try_ir_fx(
        vec![z.clone(), z],
        vec![fx],
        CrossAssetModel::identity_correlation(3),
    )
    .unwrap();
    let engine = AnalyticCcLgmFxOptionEngine::from_cam(&model, 0).unwrap();
    let curve = FlatForwardCurve::new(Date(0), c(0.));
    for (s, t) in [(0., 2.), (a, b)] {
        check(engine.forward_implied_variance(s, t).unwrap());
        check(
            CamImpliedFxVol::try_new(&model, 0, s)
                .unwrap()
                .forward_variance(t)
                .unwrap(),
        );
        let prop = CrossAssetStepPropagator::new(&model, &[&curve, &curve], &[s, t]).unwrap();
        let step = prop.step(0);
        assert_eq!(step.active_rank, 1);
        check(step.covariance[8]);
        check(step.drift[2] * -2.);
        let jy_step = jy.step_kernel(&curve, &curve, s, t).unwrap();
        check(jy_step.covariance[2][2]);
        check(jy_step.drift[2] * -2.);
        check(jy.yoy_option_variance(s, t).unwrap());
    }
}

#[test]
fn short_tenor_keeps_the_independent_integrated_rate_direction() {
    let ir = Lgm::from_lgm_constant(0., 0.1).unwrap();
    let flat = Lgm::from_lgm_constant(0., 0.).unwrap();
    let fx = FxBsComponent::constant(1., 0.).unwrap();
    let m = CrossAssetModel::try_ir_fx(
        vec![ir, flat],
        vec![fx],
        CrossAssetModel::identity_correlation(3),
    )
    .unwrap();
    let c = FlatForwardCurve::new(Date(0), 0.);
    for (s, t) in [(1., 1f64.next_up()), (10., 10.00000000001), (0., 1.)] {
        let dt = t - s;
        let prop = CrossAssetStepPropagator::new(&m, &[&c, &c], &[s, t]).unwrap();
        let step = prop.step(0);
        let cov = &step.covariance;
        close(cov[0], 0.01 * dt, 1e-14);
        close(cov[2], 0.005 * dt * dt, 1e-14);
        assert_eq!(cov[2], cov[6]);
        close(cov[8], 0.01 * dt.powi(3) / 3., 1e-14);
        close(
            step.drift[2],
            0.01 * dt * (s * s + s * dt + dt * dt / 3.),
            1e-14,
        );
        assert_eq!(step.active_rank, 2);
        let l = &step.diffusion_sqrt;
        close(l[6] * l[6] + l[7] * l[7], cov[8], 1e-14);
    }
}

#[test]
fn late_hull_white_loadings_match_forward_measure_moments_and_bond_limits() {
    let c = Dual2::<1>::from_value;
    let (a, s, t, sigma) = (1.5, 29., 30., 0.01);
    let ir = Lgm::from_hull_white_constant(c(a), Dual2::variable(sigma, 0)).unwrap();
    let flat = Lgm::from_lgm_constant(c(0.), c(0.)).unwrap();
    let fx = FxBsComponent::constant(c(1.), c(0.)).unwrap();
    let m = CrossAssetModel::try_ir_fx(
        vec![ir, flat],
        vec![fx],
        CrossAssetModel::identity_correlation(3),
    )
    .unwrap();
    let curve = FlatForwardCurve::new(Date(0), c(0.));
    let (b, _, b_sq) = hw(a, t - s);
    let check = |v: Dual2<1>| {
        close(v.val, sigma * sigma * b_sq, 5e-14);
        close(v.d1[0], 2. * sigma * b_sq, 5e-14);
        close(v.d2[0][0], 2. * b_sq, 5e-14);
    };
    check(
        AnalyticCcLgmFxOptionEngine::from_cam(&m, 0)
            .unwrap()
            .forward_implied_variance(s, t)
            .unwrap(),
    );
    check(
        CamImpliedFxVol::try_new(&m, 0, s)
            .unwrap()
            .forward_variance(t)
            .unwrap(),
    );
    let p = CrossAssetStepPropagator::new(&m, &[&curve, &curve], &[s, t]).unwrap();
    let step = p.step(0);
    check(step.covariance[8]);
    assert_eq!(step.active_rank, 2);
    let l = &step.diffusion_sqrt;
    check(l[6] * l[6] + l[7] * l[7]);
    close(step.a_matrix[6].val, (-a * s).exp() * b, 1e-14);
    let sv = CrossAssetHestonModel::try_from_bs_cam(&m).unwrap();
    let hp = CrossAssetHestonPropagator::try_new(&sv, &[&curve, &curve], &[s, t]).unwrap();
    let n = hp.gauss_dim();
    check(hp.step(0).gauss_covariance[2 * n + 2]);

    // No variance accrued at the reset. A fixed rate shock has duration B.
    let reset = Lgm::from_hull_white_grids(&[], vec![a], &[s], vec![0., sigma]).unwrap();
    let z = 0.02 * (a * s).exp();
    let zero = FlatForwardCurve::new(Date(0), 0.);
    let y = CamImpliedYieldCurve::try_new(&reset, &zero, s, z).unwrap();
    close(y.discount_bond(t).unwrap(), (-0.02 * b).exp(), 2e-15);
    close(
        y.forward_ibor_rate(s, t, None).unwrap(),
        (0.02 * b).exp_m1(),
        2e-15,
    );
}

#[test]
fn deterministic_heston_limit_is_unchanged_by_a_redundant_knot() {
    let zero = Lgm::from_lgm_constant(0., 0.).unwrap();
    let curve = FlatForwardCurve::new(Date(0), 0.);
    let kappa = 1e-16;
    let theta = 0.04 / kappa;
    let fx =
        FxHestonComponent::try_with_vol_scale(1., 0., kappa, theta, 0., vec![0.5], vec![1., 1.])
            .unwrap();
    let engine =
        AnalyticCcLgmFxHestonEngine::try_new(&zero, &zero, &fx, 0., 0., 0., 0., 0., 0.).unwrap();
    // v(t) = .04 t + O(kappa), total variance = .02 to binary64 precision.
    let p = engine.price_strip(&curve, &curve, 1., &[1.], true).unwrap()[0];
    close(p, libm::erf(0.05), 1e-14);
    let t = 1f64.next_up();
    let x = FxHestonComponent::try_with_vol_scale(
        1.,
        1.,
        1.,
        1.,
        0.,
        vec![1., t],
        vec![0., 1. / (t - 1.).sqrt(), 0.],
    )
    .unwrap();
    let pulse =
        AnalyticCcLgmFxHestonEngine::try_new(&zero, &zero, &x, 0., 0., 0., 0., 0., 0.).unwrap();
    close(
        pulse.price_strip(&curve, &curve, 2., &[1.], true).unwrap()[0],
        libm::erf(0.5 / 2f64.sqrt()),
        1e-14,
    );
    let d = Lgm::from_hull_white_constant(1.5, 0.01).unwrap();
    let deterministic = FxHestonComponent::try_new(1., 0., 1., 0., 0.).unwrap();
    let engine =
        AnalyticCcLgmFxHestonEngine::try_new(&d, &zero, &deterministic, 0., 0., 0., 0., 0., 0.)
            .unwrap();
    let variance = 1e-4 * hw(1.5, 1.).2;
    let cf = engine
        .char_func_unit_forward(Complex::new(1., 0.), 29., 30., 0.)
        .unwrap();
    let expected = Complex::new(-variance * 0.5, -variance * 0.5).exp();
    close(cf.re, expected.re, 1e-14);
    close(cf.im, expected.im, 1e-14);
}

#[test]
fn late_fx_strip_reprices_its_own_quote_and_tape_hessian() {
    let (a, t, sigma_x, sigma_d, rho) = (1.5, 30., 0.17, 0.01, -0.35);
    let (_, b, b2) = hw(a, t);
    let q = ((sigma_x * sigma_x * t + sigma_d * sigma_d * b2 + 2. * rho * sigma_d * sigma_x * b)
        / t)
        .sqrt();
    let guard = TapeScope::guard_with_hessian();
    let quote = TapeScope::with_active(|t| t.input(q));
    let c = TapeVar::from_f64;
    let dom = Lgm::from_hull_white_constant(c(a), c(sigma_d)).unwrap();
    let foreign = Lgm::from_lgm_constant(c(0.), c(0.)).unwrap();
    let fx = calibrate_cam_fx_vols(
        c(1.),
        &dom,
        &foreign,
        c(0.),
        c(rho),
        c(0.),
        &[FxOptionQuote::new(t, quote)],
    )
    .unwrap();
    close(fx.sigma(0.).val(), sigma_x, 5e-14);
    let jac =
        CcLgmFxOptionVegaParConverter::try_new(&dom, &foreign, &fx, c(0.), c(rho), c(0.), &[t])
            .unwrap();
    close(
        jac.dpardzero[0][0].val(),
        (sigma_x + rho * sigma_d * b / t) / q,
        1e-13,
    );
    let engine =
        AnalyticCcLgmFxOptionEngine::try_new(&dom, &foreign, &fx, c(0.), c(rho), c(0.)).unwrap();
    let flat = FlatForwardCurve::new(Date(0), c(0.));
    let p = engine.price(&flat, &flat, t, c(1.), true).unwrap();
    let tape = guard.stop().unwrap();
    let (_, grad, hess) = tape.value_grad_and_hessian(&p, &[quote]);
    let vega = (-q * q * t / 8.).exp() * (t / (2. * std::f64::consts::PI)).sqrt();
    close(p.val(), libm::erf(q * (t / 8.).sqrt()), 1e-13);
    close(grad[0], vega, 2e-13);
    close(hess[0][0], -vega * q * t / 4., 2e-12);
}

#[test]
fn nearly_identical_rates_retain_small_residual_fx_risk() {
    let c = Dual2::<1>::from_value;
    let (d, f) = (0.01, 0.010000000001);
    let dom = Lgm::from_lgm_constant(c(0.), Dual2::variable(d, 0)).unwrap();
    let foreign = Lgm::from_lgm_constant(c(0.), c(f)).unwrap();
    let x = FxBsComponent::constant(c(1.), c(0.)).unwrap();
    let model = CrossAssetModel::try_ir_fx(
        vec![dom, foreign],
        vec![x],
        vec![
            vec![c(1.), c(1.), c(0.)],
            vec![c(1.), c(1.), c(0.)],
            vec![c(0.), c(0.), c(1.)],
        ],
    )
    .unwrap();
    let curve = FlatForwardCurve::new(Date(0), c(0.));
    let prop = CrossAssetStepPropagator::new(&model, &[&curve, &curve], &[0., 1.]).unwrap();
    let engine = AnalyticCcLgmFxOptionEngine::from_cam(&model, 0).unwrap();
    for var in [
        prop.step(0).covariance[8],
        engine.implied_variance(1.).unwrap(),
    ] {
        // The individual loadings are 1e10 times their residual.
        close(var.val, (d - f).powi(2) / 3., 2e-6);
        close(var.d1[0], 2. * (d - f) / 3., 2e-6);
        close(var.d2[0][0], 2. / 3., 2e-14);
    }
}

#[test]
fn forward_variance_ignores_prior_strips_and_tiny_carry_preserves_cash_risk() {
    let c = Dual2::<1>::from_value;
    let z = Lgm::from_lgm_constant(c(0.), c(0.)).unwrap();
    let fx = FxBsComponent::piecewise(c(1.), vec![1.], vec![c(0.2), c(1e-10)]).unwrap();
    let e = AnalyticCcLgmFxOptionEngine::try_new(&z, &z, &fx, c(0.), c(0.), c(0.)).unwrap();
    close(
        e.forward_implied_variance(1., 2.).unwrap().val,
        1e-20,
        1e-15,
    );
    let x = FxBsComponent::constant(c(1.), c(0.)).unwrap();
    let e = AnalyticCcLgmFxOptionEngine::try_new(&z, &z, &x, c(0.), c(0.), c(0.)).unwrap();
    let flat = FlatForwardCurve::new(Date(0), c(0.));
    for sign in [1., -1.] {
        let rate = sign * 1e-18;
        let d = FlatForwardCurve::new(Date(0), Dual2::variable(rate, 0));
        let p = e.price(&d, &flat, 1., c(1.), rate > 0.).unwrap();
        close(p.val, 1e-18, 1e-14);
        close(p.d1[0], sign, 1e-14);
        close(p.d2[0][0], -sign, 1e-14);
        let y = CamImpliedYieldCurve::try_new(&z, &d, 0., c(0.)).unwrap();
        close(
            y.swap_par_rate_and_annuity(0., &[1.], &[1.])
                .unwrap()
                .par_rate
                .val,
            rate,
            1e-14,
        );
        close(
            y.forward_ibor_rate(1., 1f64.next_up(), None).unwrap().val,
            rate,
            1e-14,
        );
        close(y.zero_rate(1.).val, rate, 1e-14);
    }
}

#[test]
fn checked_invalid_segments_and_mutated_correlations_roll_back() {
    let guard = TapeScope::guard();
    let c = TapeVar::from_f64;
    let huge = TapeScope::with_active(|t| t.input(1e200));
    let ir = Lgm::from_lgm_constant(c(0.), c(0.)).unwrap();
    let fx = FxBsComponent::constant(c(1.), huge).unwrap();
    let mut e = AnalyticCcLgmFxOptionEngine::try_new(&ir, &ir, &fx, c(0.), c(0.), c(0.)).unwrap();
    let n = TapeScope::with_active(|t| t.len());
    assert!(matches!(
        Lgm::from_lgm_piecewise(vec![1.], vec![c(0.)], vec![huge]),
        Err(CrossAssetError::NonFiniteInput(_))
    ));
    assert!(Lgm::from_h_knots(vec![1e-200], vec![huge], vec![c(0.)]).is_err());
    assert!(matches!(
        e.implied_variance(1.),
        Err(CrossAssetError::NonFiniteInput(_))
    ));
    e.rho_dom_for = c(1.1);
    assert!(matches!(
        e.implied_variance(1.),
        Err(CrossAssetError::InvalidCorrelationMatrix(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), n);
    guard.stop().unwrap();
}

#[test]
fn converted_foreign_bond_is_a_domestic_numeraire_martingale() {
    type D = Dual2<2>;
    let c = D::from_value;
    let (t, u, r_dom, r_for, x0) = (5., 7., 0.035, 0.013, 1.05);
    let ir0 = Lgm::from_hull_white_constant(c(0.08), D::variable(0.012, 0)).unwrap();
    let ir1 = Lgm::from_hull_white_constant(c(-0.04), c(0.009)).unwrap();
    let fx = FxBsComponent::constant(c(x0), D::variable(0.13, 1)).unwrap();
    let corr = vec![
        vec![c(1.), c(0.25), c(-0.17)],
        vec![c(0.25), c(1.), c(0.31)],
        vec![c(-0.17), c(0.31), c(1.)],
    ];
    let m = CrossAssetModel::try_ir_fx(vec![ir0, ir1], vec![fx], corr).unwrap();
    let curves = [
        FlatForwardCurve::new(Date(0), c(r_dom)),
        FlatForwardCurve::new(Date(0), c(r_for)),
    ];
    for grid in [&[0., t][..], &[0., 0.25, 1.3, 3.8, t]] {
        let p = CrossAssetStepPropagator::new(&m, &[&curves[0], &curves[1]], grid).unwrap();
        assert!(p.steps().iter().all(|s| s.active_rank == 3));
        let (mean, cov) = p.terminal_mean_and_covariance();
        // E[X_t P_f(t,U) / N_d(t)] with the affine Gaussian log payoff.
        let hd = m.ir[0].h(t);
        let (hf_t, hf_u) = (m.ir[1].h(t), m.ir[1].h(u));
        let w = [-hd, hf_t - hf_u, c(1.)];
        let mut exponent =
            -(hd * hd * m.ir[0].zeta(t) + (hf_u * hf_u - hf_t * hf_t) * m.ir[1].zeta(t)) * 0.5;
        for i in 0..3 {
            exponent += w[i] * mean[i];
            for j in 0..3 {
                assert_eq!(cov[i * 3 + j].into_parts(), cov[j * 3 + i].into_parts());
                exponent += w[i] * cov[i * 3 + j] * w[j] * 0.5;
            }
        }
        let pv = exponent.exp() * (-r_dom * t - r_for * (u - t)).exp();
        close(pv.val, x0 * (-r_for * u).exp(), 5e-14);
        assert!(pv.d1.iter().all(|v| v.abs() < 2e-13));
        assert!(pv.d2.iter().flatten().all(|v| v.abs() < 2e-12));
    }
}

#[test]
fn foreign_convexity_and_measure_change_cancel_in_fx_cpi_and_equity_drifts() {
    // At zero domestic rates the spot FX and converted equity are martingales.
    // The JY nominal/real pair has the same law as the domestic/foreign pair.
    let (a, t, sigma) = (1.5, 30., 0.01);
    let z = Lgm::from_lgm_constant(0., 0.).unwrap();
    let f = Lgm::from_hull_white_constant(a, sigma).unwrap();
    let m = CrossAssetModel::try_new(
        vec![z.clone(), f.clone()],
        vec![FxBsComponent::constant(1., 0.15).unwrap()],
        vec![],
        vec![],
        vec![ql_models::EqBsComponent::constant(1, 1., 0., 0.2).unwrap()],
        vec![],
        CrossAssetModel::identity_correlation(4),
    )
    .unwrap();
    let c = FlatForwardCurve::new(Date(0), 0.);
    let p = CrossAssetStepPropagator::new(&m, &[&c, &c], &[0., t]).unwrap();
    let s = p.step(0);
    let fx_var = 0.15 * 0.15 * t + sigma * sigma * hw(a, t).2;
    close(s.drift[2], -fx_var * 0.5, 1e-14);
    let joint = s.covariance[10] + s.covariance[15] + 2. * s.covariance[11];
    close((s.drift[2] + s.drift[3] + joint * 0.5).exp(), 1., 1e-14);
    let h = CrossAssetHestonModel::try_from_bs_cam(&m).unwrap();
    let hp = CrossAssetHestonPropagator::try_new(&h, &[&c, &c], &[0., t]).unwrap();
    let center = hp.propagate_terminal(&vec![0.; hp.gauss_dim()]).unwrap();
    close(center[2], -fx_var * 0.5, 1e-14);
    close((center[2] + center[3] + joint * 0.5).exp(), 1., 1e-14);
    let jy = InfJyComponent::try_new(z, f, 1., vec![], vec![0.15], 0., 0., 0.).unwrap();
    close(
        jy.step_kernel(&c, &c, 0., t).unwrap().drift[2],
        -fx_var * 0.5,
        1e-14,
    );
}

#[test]
fn short_strip_black_variance_bootstraps_have_consistent_risk_and_arbitrage() {
    type D = Dual2<1>;
    let c = D::from_value;
    let z = Lgm::from_lgm_constant(c(0.), c(0.)).unwrap();
    let curve = FlatForwardCurve::new(Date(0), c(0.));
    let jy = InfJyComponent::try_new(
        z.clone(),
        z.clone(),
        c(1.),
        vec![],
        vec![c(0.15)],
        c(0.),
        c(0.),
        c(0.),
    )
    .unwrap();
    let calibrate = |t: f64, prior: f64, current: f64| {
        let q = [(1., c(prior)), (t, D::variable(current, 0))];
        let fx = calibrate_cam_fx_vols(
            c(1.),
            &z,
            &z,
            c(0.),
            c(0.),
            c(0.),
            &q.map(|(t, v)| FxOptionQuote::new(t, v)),
        )
        .map(|x| x.vols()[1]);
        let cpi = jy
            .calibrate_cpi_vols_from_zciis(
                &curve,
                &curve,
                &q.map(|(maturity, v)| ql_models::JyZciisOptionQuote {
                    maturity,
                    strike_rate: None,
                    is_cap: true,
                    quote: ql_models::JyInflationOptionQuoteKind::BlackVol(v),
                }),
            )
            .map(|x| x.cpi_vols()[1]);
        let com = ql_models::calibrate_cam_com_vols(
            0,
            c(0.),
            &curve,
            &z,
            c(0.),
            &q.map(|(t, v)| ql_models::ComOptionQuote::atm_black_vol(t, t, c(1.), v)),
        )
        .map(|x| x.vols()[1]);
        [fx, cpi, com]
    };
    let t = 1f64.next_up();
    for (v, sigma) in [(0.2, 0.2), (0.2f64.next_up(), 0.3)] {
        let slope = v * t / ((t - 1.) * sigma);
        let curvature = (t / (t - 1.) - slope * slope) / sigma;
        for result in calibrate(t, 0.2, v) {
            let strip = result.unwrap();
            close(strip.val, sigma, 2e-15);
            close(strip.d1[0], slope, 5e-15);
            close(strip.d2[0][0], curvature, 1e-14);
        }
    }
    for (t, p, q) in [(t, 0.2, 0.19), (2., 1e-8, 1e-9)] {
        for result in calibrate(t, p, q) {
            assert!(matches!(
                result,
                Err(CrossAssetError::CalendarArbitrage { step: 1, .. })
            ));
        }
    }
}

#[test]
fn adjacent_quotes_include_the_change_in_already_fixed_rate_loadings() {
    let (a, t, sigma) = (0.17, 1f64.next_up(), 0.01);
    let z = Lgm::from_lgm_constant(0., 0.).unwrap();
    let ir = Lgm::from_hull_white_constant(a, sigma).unwrap();
    let q = [FxOptionQuote::new(1., 0.2), FxOptionQuote::new(t, 0.2)];
    let fx = calibrate_cam_fx_vols(1., &ir, &z, 0., 0., 0., &q).unwrap();
    // d(V_market - V_rates)/dT = v² - sigma² B(a,T)².
    let rate_vol = sigma * hw(a, 1.).0;
    close(fx.vols()[1], (0.04 - rate_vol * rate_vol).sqrt(), 1e-14);
    let curve = FlatForwardCurve::new(Date(0), 0.);
    let com = ql_models::calibrate_cam_com_vols(
        0,
        a,
        &curve,
        &z,
        0.,
        &q.map(|q| ql_models::ComOptionQuote::atm_black_vol(q.expiry, q.expiry, 1., q.market_vol)),
    )
    .unwrap();
    // For Schwartz dynamics the preceding variance decays at speed 2a.
    close(com.vols()[1], 0.2 * (1. + 2. * a).sqrt(), 1e-14);
}

#[test]
fn dated_conditional_forwards_use_the_original_curve_clock_once() {
    use ql_time::DayCounter;
    let base = Date(1000);
    let curve = ql_curves::ZeroCurve::new(base, vec![1., 2., 3., 4.], vec![0.01, 0.02, 0.04, 0.05]);
    let ir = Lgm::from_lgm_constant(0., 0.).unwrap();
    let y = CamImpliedYieldCurve::try_new(&ir, &curve, 1., 0.).unwrap();
    assert_eq!(y.reference_date(), base);
    close(y.discount_factor(1.), (-0.03f64).exp(), 1e-14);
    for (dc, from, to) in [
        (DayCounter::Act365Fixed, 1365, 1730),
        (DayCounter::Act360, 1360, 1720),
        (DayCounter::Act360IncludeLast, 1359, 1719),
    ] {
        let (s, t) = (Date(from), Date(to));
        let tau = dc.year_fraction(s, t, None, None);
        close(
            y.forward_rate(s, t, dc.clone()),
            0.03f64.exp_m1() / tau,
            1e-14,
        );
        assert_eq!(
            y.forward_rate(s, s, dc.clone()),
            y.conditional_instantaneous_forward(1.).unwrap()
        );
        assert!(y.forward_rate(base, s, dc).is_nan());
    }
}

#[test]
fn auxiliary_forward_adjustments_cancel_the_post_horizon_integral() {
    let curve = FlatForwardCurve::new(Date(0), 0.);
    let z = Lgm::from_lgm_constant(0., 0.).unwrap();
    let sigma = 1e6;
    let h = Lgm::from_lgm_constant(0., sigma).unwrap();
    let inf = ql_models::InfDkComponent::new(0, 100., h.clone()).unwrap();
    let cr = ql_models::CrLgm1fComponent::new(0, h).unwrap();
    let com = ql_models::ComSchwartzComponent::constant(0, 0., 0.).unwrap();
    let model = CrossAssetModel::try_new(
        vec![z],
        vec![],
        vec![inf],
        vec![cr],
        vec![],
        vec![com],
        CrossAssetModel::identity_correlation(4),
    )
    .unwrap();
    let s = 1.;
    let t = 1f64.next_up();
    let y = sigma * sigma / 6.;
    // V(0,s) + V(s,t) - V(0,t) = -sigma² s t (t-s)/2 at zero reversion.
    let target = (-0.5 * sigma * sigma * (t - s) * s * t).exp();
    close(
        model
            .inf_dk_index_and_forward_ratio(0, &curve, s, t, 0., -y)
            .unwrap()
            .1,
        target,
        1e-14,
    );
    close(
        model.cr_lgm1f_survival(0, &curve, s, t, 0., y).unwrap().1,
        target,
        1e-14,
    );
    let broken = FlatForwardCurve::new(Date(0), 1000.);
    assert!(
        model
            .inf_dk_index_and_forward_ratio(0, &broken, 1., 2., 0., 0.)
            .is_err()
    );
    assert!(model.cr_lgm1f_survival(0, &broken, 1., 2., 0., 0.).is_err());
    assert!(model.commodity_forward_price(0, 1., 1., 2., 1000.).is_err());
    let rev = Lgm::from_lgm_constant(-1., 0.).unwrap();
    let y = CamImpliedYieldCurve::try_new(&rev, &curve, 0., 1.).unwrap();
    assert!(y.conditional_instantaneous_forward(1000.).is_err());
}

#[test]
fn deterministic_equity_fx_and_commodity_prices_keep_under_ulp_carry_and_risk() {
    use ql_models::cross_asset_model::*;
    type D = Dual2<1>;
    let c = D::from_value;
    let z = Lgm::from_lgm_constant(c(0.), c(0.)).unwrap();
    let flat = FlatForwardCurve::new(Date(0), c(0.));
    let s = c(100.);
    let fx = FxBsComponent::constant(s, c(0.)).unwrap();
    let f = FxHestonComponent::from_fx_bs(&fx).unwrap();
    let fxh =
        AnalyticCcLgmFxHestonEngine::try_new(&z, &z, &f, c(0.), c(0.), c(0.), c(0.), c(0.), c(0.))
            .unwrap();
    let eq = EqBsComponent::constant(0, s, c(0.), c(0.)).unwrap();
    let h = CrossAssetHestonModel::try_ir_fx_eq_heston(
        vec![z.clone()],
        vec![],
        vec![EqHestonComponent::from_eq_bs(&eq).unwrap()],
        CrossAssetModel::identity_correlation(3),
    )
    .unwrap();
    let eqh = AnalyticCrossAssetLgmEqHestonEngine::try_native(&h, 0).unwrap();
    let m = CrossAssetModel::try_new(
        vec![z.clone(), z.clone()],
        vec![fx],
        vec![],
        vec![],
        vec![eq],
        vec![ComSchwartzComponent::constant(1, c(0.), c(0.)).unwrap()],
        CrossAssetModel::identity_correlation(5),
    )
    .unwrap();
    let e = AnalyticCrossAssetLgmEqEngine::try_native(m.clone(), 0).unwrap();
    let com = AnalyticCrossAssetLgmComEngine::try_new(m, 0, 0).unwrap();
    let mode = CrossAssetLgmEqPayoffMode::Native;
    for sign in [1., -1.] {
        let d = FlatForwardCurve::new(Date(0), D::variable(sign * 1e-18, 0));
        let call = sign > 0.;
        let prices = [
            fxh.price(&d, &flat, 1., s, call).unwrap(),
            fxh.price_strip_certified_cos(&d, &flat, 1., &[s], call)
                .unwrap()
                .0[0],
            eqh.price(&[&d], 1., s, call, mode).unwrap(),
            e.price(&[&d, &flat], 1., s, call, mode).unwrap(),
            com.valuation(
                &[&d, &flat],
                c(1.),
                1.,
                1.,
                s,
                call,
                CrossAssetLgmComPayoffMode::Composite,
            )
            .unwrap()
            .price,
        ];
        for p in prices {
            // All five present values are ± S (1 - exp(-rT)).
            close(p.val, 1e-16, 2e-14);
            close(p.d1[0], sign * 100., 2e-14);
            close(p.d2[0][0], -sign * 100., 2e-14);
        }
    }
}

#[test]
fn heston_lewis_and_cos_keep_the_same_price_per_currency_unit() {
    use ql_models::CertifiedCosConfig;
    let z = Lgm::from_lgm_constant(0., 0.).unwrap();
    let f = FlatForwardCurve::new(Date(0), 0.);
    // Direct 55-digit Lewis inversion of the constant-parameter Heston CF.
    let calls = [
        0.2173266440083902,
        0.07391825935063152,
        0.010410975377592707,
    ];
    for s in [1., 1e-180, 1e180] {
        let fx = FxHestonComponent::try_new(s, 0.04, 1.8, 0.04, 0.4).unwrap();
        let e =
            AnalyticCcLgmFxHestonEngine::try_new(&z, &z, &fx, 0., 0., 0., -0.65, 0., 0.).unwrap();
        let ks = [0.8 * s, s, 1.2 * s];
        for max_terms in [2, 4096] {
            let engine = e.with_cos_config(CertifiedCosConfig {
                max_terms,
                ..Default::default()
            });
            for is_call in [true, false] {
                let prices = engine.price_strip(&f, &f, 1., &ks, is_call).unwrap();
                for ((&k, p), c) in ks.iter().zip(prices).zip(calls) {
                    let target = if is_call { c } else { c + k / s - 1. };
                    close(p / s, target, 2e-9);
                }
            }
        }
    }
}

#[test]
fn heston_deterministic_variance_implies_flat_vol_even_in_the_wings() {
    use ql_models::cross_asset_model::*;
    type D = Dual2<1>;
    let c = D::from_value;
    let z = Lgm::from_lgm_constant(c(0.), c(0.)).unwrap();
    let f = FlatForwardCurve::new(Date(0), c(0.));
    let var = D::variable(0.04, 0);
    let fx = FxHestonComponent::try_new(c(1.), var, c(2.), var, c(0.)).unwrap();
    let eq = EqHestonComponent::try_new(0, c(1.), c(0.), var, c(2.), var, c(0.)).unwrap();
    let m = CrossAssetHestonModel::try_ir_fx_eq_heston(
        vec![z.clone(), z.clone()],
        vec![CamFxComponent::Heston(fx.clone())],
        vec![eq],
        CrossAssetModel::identity_correlation(6),
    )
    .unwrap();
    let eh = AnalyticCrossAssetLgmEqHestonEngine::try_native(&m, 0).unwrap();
    let fh =
        AnalyticCcLgmFxHestonEngine::try_new(&z, &z, &fx, c(0.), c(0.), c(0.), c(0.), c(0.), c(0.))
            .unwrap();
    let es = CamImpliedEqHestonSmile::try_native(&m, 0, 0., m.initial_state()).unwrap();
    let fs = CamImpliedFxHestonSmile::try_from_state(&m, 0, 0., &m.initial_state()).unwrap();
    let ks = [c(0.15), c(1.), c(1e5), c(0.0001)];
    let mode = CrossAssetLgmEqPayoffMode::Native;
    let ev = es.implied_vol_strip(&[&f, &f], 1., &ks, mode).unwrap();
    let fv = fs.implied_vol_strip(&f, &f, 1., &ks).unwrap();
    for ((k, eq_vol), fx_vol) in ks.into_iter().zip(ev).zip(fv) {
        for v in [
            eq_vol,
            fx_vol,
            fh.implied_black_vol(&f, &f, 1., k).unwrap(),
            eh.valuation(&[&f, &f], 1., k, true, mode)
                .unwrap()
                .implied_vol,
        ] {
            close(v.val, 0.2, 1e-13);
            close(v.d1[0], 2.5, 1e-13);
            close(v.d2[0][0], -31.25, 1e-13);
        }
    }
}

#[test]
fn heston_strip_rejects_unrepresentable_final_settlement_conversion() {
    use ql_models::cross_asset_model::*;
    let z = Lgm::from_lgm_constant(0., 0.).unwrap();
    let f = FlatForwardCurve::new(Date(0), 0.);
    let eq = EqHestonComponent::try_new(0, 100., 0., 0.04, 2., 0.04, 0.).unwrap();
    let m = CrossAssetHestonModel::try_ir_fx_eq_heston(
        vec![z],
        vec![],
        vec![eq],
        CrossAssetModel::identity_correlation(3),
    )
    .unwrap();
    let eh = AnalyticCrossAssetLgmEqHestonEngine::try_native(&m, 0).unwrap();
    let q = CrossAssetLgmEqPayoffMode::Quanto {
        fx_conversion_rate: 1e308,
    };
    assert!(eh.price_strip(&[&f], 1., &[1.], true, q).is_err());
    assert!(
        eh.price_strip_certified_cos(&[&f], 1., &[1.], true, q)
            .is_err()
    );
}

#[test]
fn opposing_hw_rate_and_spot_loadings_leave_only_the_exponential_transient() {
    use ql_models::ComplexUnitLogCharFunc;
    use ql_models::cross_asset_model::*;
    let flat = FlatForwardCurve::new(Date(0), 0.);
    let z = Lgm::from_lgm_constant(0., 0.).unwrap();
    let sigma = 0.25;
    for a in [20., 100., 1e3, 1e16, 1e200] {
        let ir = Lgm::from_hull_white_constant(a, sigma * a).unwrap();
        // Perfect anticorrelation. The net loading σ - η B(a,t)
        // is σ exp(-at) and its squared integral remains positive.
        let expected = sigma * sigma * (-(-2f64 * a).exp_m1()) * 0.5 / a;
        let fx = FxBsComponent::constant(1., sigma).unwrap();
        let fh = FxHestonComponent::from_fx_bs(&fx).unwrap();
        for (dom, foreign, rd, rf) in [(&ir, &z, -1., 0.), (&z, &ir, 0., 1.)] {
            let b = AnalyticCcLgmFxOptionEngine::try_new(dom, foreign, &fx, 0., rd, rf).unwrap();
            let h = AnalyticCcLgmFxHestonEngine::try_new(dom, foreign, &fh, 0., rd, rf, 0., 0., 0.)
                .unwrap();
            close(b.forward_implied_variance(0., 1.).unwrap(), expected, 2e-13);
            close(
                h.implied_black_vol(&flat, &flat, 1., 1.).unwrap(),
                expected.sqrt(),
                2e-13,
            );
            let cf = h.hybrid_char_func(0., 1., fh.v0()).unwrap();
            close(cf.gaussian_total_variance(1.).unwrap(), expected, 2e-13);
            close(
                cf.eval_ln_char_func(Complex::new(1., 0.)).re,
                -expected * 0.5,
                2e-13,
            );
        }
        let eq = EqBsComponent::constant(0, 1., 0., sigma).unwrap();
        let h = EqHestonComponent::from_eq_bs(&eq).unwrap();
        let mut r = CrossAssetModel::identity_correlation(3);
        r[0][1] = -1.;
        r[1][0] = -1.;
        let hm = CrossAssetHestonModel::try_ir_fx_eq_heston(vec![ir.clone()], vec![], vec![h], r)
            .unwrap();
        let he = AnalyticCrossAssetLgmEqHestonEngine::try_native(&hm, 0).unwrap();
        let mode = CrossAssetLgmEqPayoffMode::Native;
        close(
            he.valuation(&[&flat], 1., 1., true, mode)
                .unwrap()
                .implied_vol,
            expected.sqrt(),
            2e-13,
        );
        let b = CrossAssetModel::try_new(
            vec![ir],
            vec![],
            vec![],
            vec![],
            vec![eq],
            vec![],
            vec![vec![1., -1.], vec![-1., 1.]],
        )
        .unwrap();
        close(
            CamImpliedEqVol::try_new(&b, 0, 0.)
                .unwrap()
                .forward_variance(1.)
                .unwrap(),
            expected,
            2e-13,
        );
    }
}

#[test]
fn rapid_hw_cancellation_preserves_rate_and_volatility_hessian() {
    use ql_models::ComplexUnitLogCharFunc;
    type D = Dual2<2>;
    let c = D::from_value;
    let sigma = D::variable(0.25, 0);
    let z = Lgm::from_lgm_constant(c(0.), c(0.)).unwrap();
    let fx = FxBsComponent::constant(c(1.), sigma).unwrap();
    let fh = FxHestonComponent::from_fx_bs(&fx).unwrap();
    for a0 in [3., 20., 1e3, 1e16, 1e200] {
        let a = D::variable(0., 1).exp() * a0;
        let ir = Lgm::from_hull_white_constant(a, a * sigma).unwrap();
        let bs = AnalyticCcLgmFxOptionEngine::try_new(&ir, &z, &fx, c(0.), c(-1.), c(0.)).unwrap();
        let h = AnalyticCcLgmFxHestonEngine::try_new(
            &ir,
            &z,
            &fh,
            c(0.),
            c(-1.),
            c(0.),
            c(0.),
            c(0.),
            c(0.),
        )
        .unwrap();
        let expected = -(-a * 2.).exp_m1() * 0.5 * sigma * sigma / a;
        let cf = h.hybrid_char_func(0., 1., fh.v0()).unwrap();
        for v in [
            bs.forward_implied_variance(0., 1.).unwrap(),
            cf.gaussian_total_variance(c(1.)).unwrap(),
        ] {
            close(v.val, expected.val, 2e-13);
            for i in 0..2 {
                close(v.d1[i], expected.d1[i], 2e-13);
                for j in 0..2 {
                    close(v.d2[i][j], expected.d2[i][j], 2e-13);
                }
            }
        }
    }
}

#[test]
fn heston_composite_keeps_nearly_cancelled_bs_and_heston_fx_loads() {
    use ql_models::ComplexUnitLogCharFunc;
    use ql_models::cross_asset_model::*;
    type D = Dual2<1>;
    let c = D::from_value;
    let z = Lgm::from_lgm_constant(c(0.), c(0.)).unwrap();
    for base in [0.2, 0.25] {
        let fx = FxBsComponent::constant(c(1.), c(base)).unwrap();
        let fh = FxHestonComponent::from_fx_bs(&fx).unwrap();
        let sigma = D::variable(base + 1e-11, 0);
        let eq = EqBsComponent::constant(1, c(1.), c(0.), sigma).unwrap();
        let eh = EqHestonComponent::from_eq_bs(&eq).unwrap();
        for (n, x) in [(5, CamFxComponent::Bs(fx)), (6, CamFxComponent::Heston(fh))] {
            let mut r = CrossAssetModel::identity_correlation(n);
            r[2][n - 2] = c(-1.);
            r[n - 2][2] = c(-1.);
            let m = CrossAssetHestonModel::try_ir_fx_eq_heston(
                vec![z.clone(), z.clone()],
                vec![x],
                vec![eh.clone()],
                r,
            )
            .unwrap();
            let e = AnalyticCrossAssetLgmEqHestonEngine::try_new(&m, 0, 0).unwrap();
            let (cf, _) = e
                .hybrid_char_func(
                    0.,
                    1.,
                    &m.initial_state(),
                    CrossAssetLgmEqPayoffMode::Composite,
                )
                .unwrap();
            let v = cf.gaussian_total_variance(c(1.)).unwrap();
            let d = sigma.val - base;
            close(v.val, d * d, 2e-13);
            close(v.d1[0], 2. * d, 2e-13);
            close(v.d2[0][0], 2., 2e-13);
        }
    }
}

#[test]
fn two_rate_exposure_integrates_each_decay_on_its_own_time_scale() {
    use ql_models::ComplexUnitLogCharFunc;
    for (a, b) in [
        (20., 20.),
        (1000., 500.),
        (1e6, 1e6),
        (1e8, 1.),
        (2_f64.powi(640), 2_f64.powi(639)),
    ] {
        let d = Lgm::from_hull_white_constant(a, 0.375 * a).unwrap();
        let f = Lgm::from_hull_white_constant(b, 0.125 * b).unwrap();
        let fx = FxBsComponent::constant(1., 0.25).unwrap();
        let fh = FxHestonComponent::from_fx_bs(&fx).unwrap();
        let bs = AnalyticCcLgmFxOptionEngine::try_new(&d, &f, &fx, 1., -1., -1.).unwrap();
        let h =
            AnalyticCcLgmFxHestonEngine::try_new(&d, &f, &fh, 1., -1., -1., 0., 0., 0.).unwrap();
        let jy = InfJyComponent::constant_cpi_vol(d.clone(), f.clone(), 100., 0.25, 1., -1., -1.)
            .unwrap();
        let m = CrossAssetModel::try_ir_fx(
            vec![d.clone(), f.clone()],
            vec![fx.clone()],
            vec![vec![1., 1., -1.], vec![1., 1., -1.], vec![-1., -1., 1.]],
        )
        .unwrap();
        // The signed loading is .375 exp(-a u) - .125 exp(-b u).
        let i = |k: f64| -(-k).exp_m1() / k;
        let expected =
            0.375 * 0.375 * i(2. * a) + 0.125 * 0.125 * i(2. * b) - 2. * 0.375 * 0.125 * i(a + b);
        for v in [
            bs.forward_implied_variance(0., 1.).unwrap(),
            jy.zciis_option_variance(1.).unwrap(),
            CamImpliedFxVol::try_new(&m, 0, 0.)
                .unwrap()
                .forward_variance(1.)
                .unwrap(),
            h.hybrid_char_func(0., 1., fh.v0())
                .unwrap()
                .gaussian_total_variance(1.)
                .unwrap(),
        ] {
            close(v, expected, 2e-12);
        }
    }
}

#[test]
fn rapid_hw_offsets_use_the_stored_binary_volatility_ratios() {
    use ql_models::ComplexUnitLogCharFunc;
    type D = Dual2<1>;
    let c = D::from_value;
    let s = D::variable(0.2, 0);
    let fx = FxBsComponent::constant(c(1.), s).unwrap();
    let fh = FxHestonComponent::from_fx_bs(&fx).unwrap();
    // 200-digit evaluation using the exact binary inputs. The surviving
    // level is (σ - η_d/a + η_f/a), below an ulp of each separate ratio.
    for (a, d, f, gap, var) in [
        (
            1e40,
            2.0000000000000002e39,
            0.,
            -9.87027949894726e-19,
            9.742261738733858e-37,
        ),
        (
            1e40,
            3e39,
            1.0000000000000001e39,
            2.923_611_754_047_1e-17,
            8.547505708402363e-34,
        ),
        (
            1e200,
            2e199,
            0.,
            -1.4392393408953255e-17,
            2.0714098803808114e-34,
        ),
        (
            1e200,
            3e199,
            1e199,
            6.853126303717429e-18,
            4.6965340134703706e-35,
        ),
    ] {
        let d = Lgm::from_hull_white_constant(c(a), c(d)).unwrap();
        let f = Lgm::from_hull_white_constant(c(a), c(f)).unwrap();
        let bs = AnalyticCcLgmFxOptionEngine::try_new(&d, &f, &fx, c(1.), c(-1.), c(-1.)).unwrap();
        let h = AnalyticCcLgmFxHestonEngine::try_new(
            &d,
            &f,
            &fh,
            c(1.),
            c(-1.),
            c(-1.),
            c(0.),
            c(0.),
            c(0.),
        )
        .unwrap();
        for v in [
            h.hybrid_char_func(0., 1., fh.v0())
                .unwrap()
                .gaussian_total_variance(c(1.))
                .unwrap(),
            bs.forward_implied_variance(0., 1.).unwrap(),
        ] {
            close(v.val, var, 3e-13);
            close(v.d1[0], 2. * gap, 3e-13);
            close(v.d2[0][0], 2., 3e-13);
        }
    }
}

#[test]
fn rapid_inflation_rate_exposure_includes_the_prefixing_decay() {
    for a in [20., 1000., 1e6, 2_f64.powi(640)] {
        let d = Lgm::from_hull_white_constant(a, 0.375 * a).unwrap();
        let f = Lgm::from_hull_white_constant(a, 0.125 * a).unwrap();
        let jy = InfJyComponent::constant_cpi_vol(d, f, 100., 0.25, 1., -1., -1.).unwrap();
        let b = -(-a).exp_m1();
        let i = -(-2. * a).exp_m1() / (2. * a);
        close(
            jy.yoy_option_variance(1., 2.).unwrap(),
            0.0625 * (1. + b * b) * i,
            3e-13,
        );
        close(
            jy.yoy_convexity_exponent(0., 1., 2.).unwrap(),
            -0.125 * b * 0.25 * i,
            3e-13,
        );
    }
}

#[test]
fn lgm_interval_norm_survives_tiny_volatility_resets_and_zero_tangents() {
    type D = Dual2<1>;
    let c = D::from_value;
    for alpha in [0., 1e-200, 1e-9, 1e100] {
        let ir =
            Lgm::from_lgm_piecewise(vec![1.], vec![c(0.); 2], vec![c(1.), D::variable(alpha, 0)])
                .unwrap();
        for (start, end) in [(1., 2.), (1., 1f64.next_up()), (1.5, 2.)] {
            let dt = end - start;
            let v = ir.zeta_increment(start, end);
            let sd = ir.sqrt_zeta_increment(start, end);
            close(v.val, alpha * alpha * dt, 1e-14);
            close(v.d1[0], alpha * 2. * dt, 1e-14);
            close(v.d2[0][0], 2. * dt, 1e-14);
            close(sd.val, alpha * dt.sqrt(), 1e-14);
            close(sd.d1[0], dt.sqrt(), 1e-14);
            assert!(sd.d2[0][0].abs() * alpha < 1e-13);
        }
    }
    let ir = Lgm::from_lgm_constant(0., 1e-200).unwrap();
    close(ir.sqrt_zeta_increment(0., 1.), 1e-200, 1e-14);
    close(
        ir.sqrt_zeta_increment(0.5, 1.),
        1e-200 * 0.5_f64.sqrt(),
        1e-14,
    );
    close(ir.sqrt_zeta_increment(1., 1.), 0., 1e-14);
    let ir = Lgm::from_lgm_piecewise(vec![1.], vec![0.; 2], vec![1e-200, 2e-200]).unwrap();
    close(
        ir.sqrt_zeta_increment(0.5, 2.),
        1e-200 * 4.5_f64.sqrt(),
        1e-14,
    );
}

#[test]
fn lgm_segment_norm_and_variance_scale_before_squaring() {
    for (alpha, width) in [(1e-200, 1e200), (1e200, 1e-200)] {
        let ir = Lgm::from_lgm_constant(0., alpha).unwrap();
        let sd = alpha * width.sqrt();
        close(ir.zeta(width), sd * sd, 2e-14);
        close(ir.zeta_increment(width, width * 2.), sd * sd, 2e-14);
        close(ir.sqrt_zeta_increment(width, width * 2.), sd, 2e-14);
        let grid = Lgm::from_lgm_piecewise(vec![width], vec![0.; 2], vec![alpha, 0.]).unwrap();
        close(grid.zeta(width * 2.), sd * sd, 2e-14);
    }
    let a = 500.;
    let alpha = 1e-200;
    let ir = Lgm::from_hull_white_constant(a, alpha).unwrap();
    // Exact positive-rate endpoint form α exp(a T) sqrt(B(2a,T-t)).
    for (start, end) in [(0., 1.), (0.5, 1.), (1., 1.5)] {
        let sd = (alpha.ln() + a * end).exp() / (2. * a).sqrt();
        close(ir.zeta_increment(start, end), sd * sd, 2e-13);
        close(ir.sqrt_zeta_increment(start, end), sd, 2e-13);
    }
}

#[test]
fn conditional_swaption_keeps_a_sub_ulp_final_coupon_and_displaced_spread() {
    use ql_models::cross_asset_model::CamImpliedSwaptionVol;
    let flat = FlatForwardCurve::new(Date(0), 0.);
    for alpha in [1e-200, 1e-18, 1e-16] {
        let ir = Lgm::from_lgm_constant(0., alpha).unwrap();
        let m = CrossAssetModel::try_ir_fx(vec![ir], vec![], vec![vec![1.]]).unwrap();
        for t in [0., 1.] {
            let engine = CamImpliedSwaptionVol::try_new(&m, 0, &flat, t, 0.).unwrap();
            let expiry = t + 1.;
            let times = [expiry + 1.];
            // One coupon, unit accrual and zero curve. Relative to the
            // payment bond the shifted swap rate 1+S is lognormal.
            // At K=±.8α the unit-vol limit is φ(.8) - .8 Φ(-.8).
            for sign in [1., -1.] {
                let k = Some(sign * 0.8 * alpha);
                let px = engine
                    .swaption_price(expiry, expiry, &times, &[1.], k, sign > 0.)
                    .unwrap();
                close(px / alpha, 0.12020723389476538, 3e-13);
                close(
                    engine.normal_vol(expiry, expiry, &times, &[1.], k).unwrap(),
                    alpha,
                    3e-13,
                );
                close(
                    engine
                        .shifted_lognormal_vol(expiry, expiry, &times, &[1.], k, 1.)
                        .unwrap(),
                    alpha,
                    3e-13,
                );
            }
        }
    }
}

#[test]
fn rapid_rates_fit_fx_and_inflation_quotes_on_the_pricing_clock() {
    use ql_models::cross_asset_model::*;
    type D = Dual2<1>;
    let c = D::from_value;
    let flat = FlatForwardCurve::new(Date(0), c(0.));
    for a in [1e3, 1e4, 1e6] {
        let d = Lgm::from_hull_white_constant(c(a), c(0.375 * a)).unwrap();
        let f = Lgm::from_hull_white_constant(c(a), c(0.125 * a)).unwrap();
        let s = D::variable(0.30, 0);
        let jy = InfJyComponent::constant_cpi_vol(
            d.clone(),
            f.clone(),
            c(100.),
            s,
            c(1.),
            c(-1.),
            c(-1.),
        )
        .unwrap();
        let check = |v: D| {
            close(v.val, 0.30, 1e-12);
            close(v.d1[0], 1., 1e-12);
            assert!(v.d2[0][0].abs() < 1e-10, "{v:?}");
        };
        let z = jy.zciis_option_black_vol(1.).unwrap();
        let fx = calibrate_cam_fx_vols(
            c(1.),
            &d,
            &f,
            c(1.),
            c(-1.),
            c(-1.),
            &[FxOptionQuote::new(1., z)],
        )
        .unwrap();
        check(fx.sigma(0.));
        let zc = jy
            .calibrate_cpi_vols_from_zciis(
                &flat,
                &flat,
                &[JyZciisOptionQuote {
                    maturity: 1.,
                    strike_rate: None,
                    is_cap: true,
                    quote: JyInflationOptionQuoteKind::BlackVol(z),
                }],
            )
            .unwrap();
        check(zc.sigma_cpi(0.));
        let px = jy
            .yoy_option_price(&flat, &flat, 1., 2., 1., c(0.), c(1.), true)
            .unwrap();
        let nv = jy
            .yoy_option_bachelier_vol(&flat, &flat, 1., 2., c(0.), true)
            .unwrap();
        for quote in [
            JyInflationOptionQuoteKind::Price(px),
            JyInflationOptionQuoteKind::NormalVol(nv),
            JyInflationOptionQuoteKind::BlackVol(jy.yoy_option_black_vol(1., 2.).unwrap()),
        ] {
            let m = jy
                .calibrate_cpi_vols_from_yoy(
                    &flat,
                    &flat,
                    &[JyYoyOptionQuote {
                        start: 1.,
                        end: 2.,
                        strike_rate: Some(c(0.)),
                        is_cap: true,
                        quote,
                    }],
                )
                .unwrap();
            check(m.sigma_cpi(0.));
        }
    }
}

#[test]
fn rapid_hw_calibration_keeps_the_change_in_already_fixed_rate_loadings() {
    let a = 1e6;
    let d = Lgm::from_hull_white_constant(a, 0.375 * a).unwrap();
    let f = Lgm::from_hull_white_constant(a, 0.125 * a).unwrap();
    let vol = 0.05000056249683596;
    let quotes = [
        FxOptionQuote::new(1., vol),
        FxOptionQuote::new(1f64.next_up(), vol),
    ];
    let fx = calibrate_cam_fx_vols(1., &d, &f, 1., -1., -1., &quotes).unwrap();
    close(fx.sigma(0.), 0.30, 1e-13);
    // 100-digit solution with the first interval loading changed by
    // exp(-a ΔT), and ΔT equal to the next representable year fraction.
    close(fx.sigma(1.), 0.300_000_093_749_985_4, 2e-13);
}

#[test]
fn conditional_swaption_carry_uses_absolute_times_on_the_internal_curve() {
    use ql_models::cross_asset_model::CamImpliedSwaptionVol;
    let ir = Lgm::from_lgm_constant(0., 0.).unwrap();
    let m = CrossAssetModel::try_ir_fx(vec![ir], vec![], vec![vec![1.]]).unwrap();
    let market = ql_curves::ZeroCurve::new(Date(0), vec![1., 2., 3.], vec![1e-18, 2e-18, 3e-18]);
    let e = CamImpliedSwaptionVol::try_new(&m, 0, &market, 1., 0.).unwrap();
    for (expiry, expected) in [(1., 8e-18), (2., 5e-18)] {
        let q = e.swap_par_rate_and_annuity(expiry, &[3.], &[1.]).unwrap();
        close(q.floating_leg_pv, expected, 1e-14);
        close(
            e.swaption_price(expiry, expiry, &[3.], &[1.], Some(0.), true)
                .unwrap(),
            expected,
            1e-14,
        );
        assert!(
            e.swaption_price(expiry, expiry, &[3.], &[1.], None, true)
                .unwrap()
                < 1e-31
        );
    }
}

#[test]
fn conditional_fx_equity_carry_preserves_representable_forward_and_pv() {
    use ql_models::cross_asset_model::*;
    for (r, spot, k, call) in [(400., 1e-200, 1., true), (-400., 1e200, 1e-146, false)] {
        let d = FlatForwardCurve::new(Date(0), r);
        let f = FlatForwardCurve::new(Date(0), -r);
        let z = Lgm::from_lgm_constant(0., 0.).unwrap();
        let bs = FxBsComponent::constant(spot, 0.).unwrap();
        let fx = FxHestonComponent::from_fx_bs(&bs).unwrap();
        let e = AnalyticCcLgmFxHestonEngine::try_new(&z, &z, &fx, 0., 0., 0., 0., 0., 0.).unwrap();
        let eq = EqBsComponent::constant(0, spot, -r, 0.).unwrap();
        let m = CrossAssetModel::try_new(
            vec![z.clone(), z.clone()],
            vec![bs],
            vec![],
            vec![],
            vec![eq],
            vec![],
            CrossAssetModel::identity_correlation(4),
        )
        .unwrap();
        let dd = d.discount_factor(1.);
        let cash = spot * f.discount_factor(1.);
        let target = (cash - k * dd).abs();
        let implied = CamImpliedFxVol::try_new(&m, 0, 0.).unwrap();
        close(
            implied
                .conditional_forward(&d, &f, 1., 0., 0., spot.ln())
                .unwrap(),
            cash / dd,
            1e-13,
        );
        close(e.price(&d, &f, 1., k, call).unwrap(), target, 1e-13);
        let ee = AnalyticCrossAssetLgmEqEngine::try_native(m, 0).unwrap();
        close(
            ee.price(&[&d, &f], 1., k, call, CrossAssetLgmEqPayoffMode::Native)
                .unwrap(),
            target,
            1e-13,
        );
    }
}

#[test]
fn lgm_constant_alpha_resolves_the_initial_transient_and_the_opposite_hw_endpoint() {
    use ql_models::ComplexUnitLogCharFunc;
    let zero = Lgm::from_lgm_constant(0., 0.).unwrap();
    for a in [1000., 1e6, 2_f64.powi(640)] {
        let d = Lgm::from_lgm_constant(a, 0.25 * a).unwrap();
        let other = Lgm::from_hull_white_constant(a, 0.125 * a).unwrap();
        for (f, s) in [(&zero, 0.), (&other, 0.125)] {
            let fx = FxBsComponent::constant(1., s).unwrap();
            let fh = FxHestonComponent::from_fx_bs(&fx).unwrap();
            let bs = AnalyticCcLgmFxOptionEngine::try_new(&d, f, &fx, 1., 1., 1.).unwrap();
            let h =
                AnalyticCcLgmFxHestonEngine::try_new(&d, f, &fh, 1., 1., 1., 0., 0., 0.).unwrap();
            // Net exposure .25 (exp(-a u) - exp(-a)) + s exp(-a (1-u)).
            // All exp(-a) cross terms are below binary64 for these rates.
            let expected = (0.25 * 0.25 + s * s) * 0.5 / a;
            close(bs.implied_variance(1.).unwrap(), expected, 2e-12);
            close(
                h.hybrid_char_func(0., 1., fh.v0())
                    .unwrap()
                    .gaussian_total_variance(1.)
                    .unwrap(),
                expected,
                2e-12,
            );
        }
    }
}

#[test]
fn lgm_fixed_alpha_has_a_constant_prefixing_forward_ratio_loading() {
    let a = 3_f64;
    let (s, t) = (1., 2.);
    let flat = Lgm::from_lgm_constant(0., 0.).unwrap();
    let real = Lgm::from_lgm_constant(a, 0.25 * a).unwrap();
    let jy = InfJyComponent::constant_cpi_vol(flat, real, 100., 0., 0., 0., 0.).unwrap();
    let (es, et) = ((-a * s).exp(), (-a * t).exp());
    let prefix = (es - et) * (es - et) * s;
    let post = (es * es - et * et) / (2. * a) - 2. * et * (es - et) / a + et * et * (t - s);
    let convexity = -(es - et) * ((1. - es) / a - s * es);
    close(
        jy.yoy_option_variance(s, t).unwrap(),
        0.0625 * (prefix + post),
        2e-13,
    );
    close(
        jy.yoy_convexity_exponent(0., s, t).unwrap(),
        0.0625 * convexity,
        2e-13,
    );
}

#[test]
fn nested_schwartz_and_yoy_fits_recover_the_live_volatility() {
    use ql_ad::Jet1;
    use ql_models::cross_asset_model::{
        ComOptionQuote, JyInflationOptionQuoteKind, JyYoyOptionQuote, calibrate_cam_com_vols,
    };
    type J = Jet1<Dual2<1>>;
    let c = J::from_f64;
    let flat = FlatForwardCurve::new(Date(0), c(0.));
    let zero = Lgm::from_lgm_constant(c(0.), c(0.)).unwrap();
    let sigma = J::variable(Dual2::variable(0.3, 0));
    let premium = ql_vol::black76_price(c(1.), c(1.), sigma, c(1.), c(1.), true);
    let com = calibrate_cam_com_vols(
        0,
        c(0.),
        &flat,
        &zero,
        c(0.),
        &[ComOptionQuote::price(1., 1., c(1.), None, true, premium)],
    )
    .unwrap();
    let check_fit = |vol: J| {
        close(vol.val(), sigma.val(), 1e-12);
        close(vol.dv.val, 1., 1e-12);
        assert!(
            vol.dv.d1[0].abs() < 1e-11 && vol.dv.d2[0][0].abs() < 1e-10,
            "{vol:?}"
        );
    };
    check_fit(com.vols()[0]);
    let jy = InfJyComponent::constant_cpi_vol(
        Lgm::from_lgm_constant(c(0.), c(0.01)).unwrap(),
        Lgm::from_lgm_constant(c(0.), c(0.02)).unwrap(),
        c(100.),
        sigma,
        c(0.2),
        c(-0.2),
        c(-0.5),
    )
    .unwrap();
    let px = jy
        .yoy_option_price(&flat, &flat, 1., 2., 1., c(0.), c(1.), true)
        .unwrap();
    let nv = jy
        .yoy_option_bachelier_vol(&flat, &flat, 1., 2., c(0.), true)
        .unwrap();
    for quote in [
        JyInflationOptionQuoteKind::Price(px),
        JyInflationOptionQuoteKind::NormalVol(nv),
    ] {
        let fit = jy
            .calibrate_cpi_vols_from_yoy(
                &flat,
                &flat,
                &[JyYoyOptionQuote {
                    start: 1.,
                    end: 2.,
                    strike_rate: Some(c(0.)),
                    is_cap: true,
                    quote,
                }],
            )
            .unwrap();
        check_fit(fit.sigma_cpi(0.));
    }
}

#[test]
fn nested_lgm_quote_and_exercise_boundary_recover_third_order_risk() {
    use ql_ad::Jet1;
    use ql_models::cross_asset_model::{
        CamImpliedSwaptionVol, LgmSwaptionQuote, calibrate_cam_ir_lgm1f_swaptions,
    };
    type J = Jet1<Dual2<1>>;
    let c = J::from_f64;
    let active = |x| J::variable(Dual2::variable(x, 0));
    let rate = FlatForwardCurve::new(Date(0), c(0.03));
    let q = LgmSwaptionQuote::atm_normal_vol(1., vec![2., 3.], vec![1., 1.], active(0.02));
    let ir = calibrate_cam_ir_lgm1f_swaptions(&rate, &[], &[c(0.)], &[q]).unwrap();
    let model = CrossAssetModel::try_ir_fx(vec![ir], vec![], vec![vec![c(1.)]]).unwrap();
    let term = CamImpliedSwaptionVol::try_new(&model, 0, &rate, 0., c(0.)).unwrap();
    let n = term.normal_vol(1., 1., &[2., 3.], &[1., 1.], None).unwrap();
    close(n.val(), 0.02, 1e-12);
    close(n.dv.val, 1., 1e-12);
    assert!(
        n.dv.d1[0].abs() < 1e-10 && n.dv.d2[0][0].abs() < 1e-9,
        "{n:?}"
    );

    // Zero yield and unit tenor give the boundary log(1 + K).
    let flat = FlatForwardCurve::new(Date(0), c(0.));
    let term = CamImpliedSwaptionVol::try_new(&model, 0, &flat, 0., c(0.)).unwrap();
    let k = active(0.1);
    let n = term.normal_vol(0., 1., &[2.], &[1.], Some(k)).unwrap();
    let expected = (k / k.ln_1p()) * model.ir[0].alpha(0.);
    close(n.dv.d2[0][0], expected.dv.d2[0][0], 1e-9);
}

#[test]
fn lgm_tail_vols_reprice_a_live_bond_option_through_subnormal_premiums() {
    use ql_models::cross_asset_model::CamImpliedSwaptionVol;
    type D = Dual2<1>;
    let c = D::from_f64;
    let sigma = D::variable(0.01, 0);
    let ir = Lgm::from_lgm_constant(c(0.), sigma).unwrap();
    let m = CrossAssetModel::try_ir_fx(vec![ir], vec![], vec![vec![c(1.)]]).unwrap();
    let flat = FlatForwardCurve::new(Date(0), c(0.));
    let vol = CamImpliedSwaptionVol::try_new(&m, 0, &flat, 0., c(0.)).unwrap();
    // With one payment and flat zero rates, the payer is exactly a
    // Black call on 1 at strike 1+K. A unit shift recovers sigma.
    for x in [7.999999, 8.000001, 12., 30., 37., 37.5, 38., 38.25, 38.3] {
        let k = c((x * 0.01_f64).exp_m1());
        let target = ql_vol::black76_with_difference(c(1.), c(1.) + k, -k, sigma, c(1.), true);
        let nv = vol.normal_vol(1., 1., &[2.], &[1.], Some(k)).unwrap();
        let pv = ql_vol::bachelier_price(c(0.), k, nv, c(1.), c(1.), true);
        for (got, want) in [
            (pv.val, target.val),
            (pv.d1[0], target.d1[0]),
            (pv.d2[0][0], target.d2[0][0]),
        ] {
            assert!(
                (got - want).abs() <= 1e-9 * want.abs() + f64::from_bits(1),
                "{x} {got:e} {want:e}"
            );
        }
        let bv = vol
            .shifted_lognormal_vol(1., 1., &[2.], &[1.], Some(k), c(1.))
            .unwrap();
        close(bv.val, 0.01, 1e-11);
        close(bv.d1[0], 1., 1e-8);
        assert!(bv.d2[0][0].abs() < 1e-5, "{x} {bv:?}");
    }
}
