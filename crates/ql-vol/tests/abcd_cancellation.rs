use ql_ad::{Dual, Dual2, TapeScope};
use ql_vol::{AbcdCalibration, AbcdCalibrationConfig, AbcdFunction};

fn relative(got: f64, want: f64) {
    assert!(
        (got - want).abs() <= 2e-13 * want.abs(),
        "{got:e} != {want:e}"
    );
}

#[test]
fn positive_nearly_cancelled_volatilities_and_integrals() {
    // Decimal arithmetic on the exact f64 inputs, using exponential moments.
    for (c, diag, cross) in [
        (1.0, 0.00017344945243830297, 0.0006897819804862832),
        (1e-3, 2.082955250803665e-10, 1.1452135446753442e-9),
        (1e-6, 2.0958579406155207e-16, 1.1508352056201644e-15),
        (1e-8, 3.5833334704727346e-20, 1.6708333692155376e-19),
        (1e-11, 2.5125212480631787e-21, 2.550115001146911e-21),
    ] {
        let q = AbcdFunction::new(-0.2 + 1e-10, 0., c, 0.2).unwrap();
        relative(q.variance(0., 0.25, 0.25).unwrap(), diag);
        relative(q.covariance(0., 0.9, 0.25, 1.).unwrap(), cross);
        relative(q.volatility(0., 0.25, 0.25).unwrap(), (diag / 0.25).sqrt());
    }
    let q = AbcdFunction::new(-1., 0., 7.5, 1.0000000001).unwrap();
    relative(
        q.covariance(
            1. - 2.0_f64.powi(-25),
            1. - 2.0_f64.powi(-26),
            1.,
            1. + 2.0_f64.powi(-25),
        )
        .unwrap(),
        9.93449265275602e-22,
    );
    let far = AbcdFunction::new(1e-10, 1., 1e-8, 0.).unwrap();
    relative(
        far.covariance(0., 0.0625, 0.0625, 1e8).unwrap(),
        71851.45355378387,
    );
    let steep = AbcdFunction::new(-1e200, -1e190, 1e200, 1.00000000001e200).unwrap();
    relative(steep.eval(1e-203) / steep.d, 0.0009995001766150244);
    let q = AbcdFunction::new(-1., -1e-6, 1e-6, 1.000000000001).unwrap();
    relative(q.eval(0.75), 1.2813387599573804e-12);
    relative(
        q.definite_integral(0.0625, 1.0).unwrap(),
        1.104209237526408e-12,
    );
    relative(q.primitive(1.0, 1.0, 1.5), 1.8419067594363947e-24);
}

#[test]
fn small_covariance_parameter_and_time_jets_preserve_endpoint_risk() {
    type D = Dual2<8>;
    let p = [-1.0, 0.0, 1e-12, 1.00000000001, 0.0625, 0.8125, 1.125, 2.25];
    let [a, b, c, d, lo, hi, t, s] = std::array::from_fn(|i| D::variable(p[i], i));
    let f = AbcdFunction::new(a, b, c, d).unwrap();
    let v = f.covariance(lo, hi, t, s).unwrap();
    relative(v.val, 9.471974052492237e-23);
    for (x, y) in v.d1.into_iter().zip([
        1.687500124108343e-11,
        2.0689454676349168e-11,
        2.0689454676349168e-11,
        1.687500124110412e-11,
        -1.3482423798710359e-22,
        1.1794923674602017e-22,
        8.859375620545407e-24,
        8.015625620538024e-24,
    ]) {
        relative(x, y);
    }
    for (i, j, y) in [
        (0, 2, 1.8749999999744824),
        (1, 2, 1.939453124963313),
        (2, 2, 1.939453124963313),
        (3, 4, -2.3250001654804462e-11),
        (1, 5, 1.8398438947933672e-11),
        (5, 5, -2.1750001654787938e-23),
        (4, 6, -1.2187500827388367e-23),
        (6, 7, 7.49999999998125e-25),
    ] {
        relative(v.d2[i][j], y);
    }
    let at = D::variable(lo.val, 5);
    let slice = f.covariance(lo, at, t, s).unwrap();
    let local = f.instantaneous_covariance(lo, t, s);
    assert_eq!(slice.val, 0.0);
    relative(slice.d1[4], -local.val);
    relative(slice.d1[5], local.val);
    relative(slice.d2[5][6], local.d1[6]);
}

#[test]
fn stationary_minimum_has_no_absolute_volatility_floor() {
    for s in [1., 1e-20, 1e-200] {
        assert!(AbcdFunction::new(0.1 * s, -0.8 * s, 0.5, 0.05 * s).is_err());
        assert!(AbcdFunction::new(0.1 * s, -0.8 * s, 0.5, 0.6 * s).is_ok());
    }
    // With no asymptotic term a negative slope eventually crosses zero,
    // even if the exponential at the minimum underflows.
    assert!(AbcdFunction::new(1., -1e-5, 1., 0.).is_err());
}

#[test]
fn cancelled_slope_risk_inverts_the_same_rms_integral() {
    type J = Dual2<1>;
    let c = J::from_value;
    for s in [1e-4, 1e-8, 1e-9, 1e-12] {
        let (a, b, decay, d) = (-0.2 + s, 0., s * 0.1, 0.2);
        let model = AbcdFunction::new(c(a), J::variable(b, 0), c(decay), c(d)).unwrap();
        let sigma = model.volatility(c(0.), c(1.), c(1.)).unwrap();
        let cfg = AbcdCalibrationConfig::default()
            .with_guesses(a, b, decay, d)
            .with_fixed(true, false, true, true);
        let fit =
            AbcdCalibration::fit_with_config(&[1.], &[J::variable(sigma.val, 0)], cfg.clone())
                .unwrap();
        assert_eq!(fit.b().val, b);
        let db = 1. / sigma.d1[0];
        let ddb = -sigma.d2[0][0] * db * db * db;
        relative(fit.b().d1[0], db);
        relative(fit.b().d2[0][0], ddb);
        let explicit = AbcdCalibration::fit_with_config(&[1.], &[sigma.val], cfg).unwrap();
        relative(explicit.ift_sensitivity().unwrap().jvp(&[1.])[0], db);
        let v = model.volatility(c(0.), c(1.33), c(1.33)).unwrap();
        let query = fit.value(c(1.33)).unwrap();
        relative(query.d1[0], v.d1[0] * db);
        relative(query.d2[0][0], v.d2[0][0] * db * db + v.d1[0] * ddb);
    }
}

#[test]
fn nested_slope_risk_reprices_exact_and_overdetermined_abcd_quotes() {
    type J = ql_ad::Jet1<Dual2<1>>;
    let c = |v| J::constant(Dual2::from_value(v));
    let slope = J::variable(Dual2::variable(0.17, 0));
    let model = AbcdFunction::new(c(-0.06), slope, c(0.5), c(0.17)).unwrap();
    let cfg = AbcdCalibrationConfig::default()
        .with_guesses(-0.06, 0.17, 0.5, 0.17)
        .with_fixed(true, false, true, true);
    let at = |t| model.volatility(c(0.), c(t), c(t)).unwrap();
    let times = [1., 2., 4.];
    let quotes = times.map(at);
    for n in [1, 3] {
        let fit = AbcdCalibration::fit_with_config(&times[..n], &quotes[..n], cfg.clone()).unwrap();
        // An identified inverse of the generating curve returns b itself.
        assert!((fit.b().dv.val - 1.).abs() < 1e-12);
        assert!(fit.b().dv.d2[0][0].abs() < 1e-11);
        let gap = fit.value(c(0.75)).unwrap() - at(0.75);
        assert!(gap.dv.d2[0][0].abs() < 1e-11, "{gap:?}");
    }
}

#[test]
fn square_fit_keeps_physical_quote_coordinates_and_projects_query_gamma() {
    let times = [2., 2.05, 2.1, 2.15];
    let model = AbcdFunction::default();
    let quotes = times.map(|t| model.volatility(0., t, t).unwrap());
    let mut q = quotes.map(Dual2::<2>::from_value);
    q[1] = Dual2::variable(quotes[1], 0);
    let fit = AbcdCalibration::fit(&times, &q, false).unwrap();
    let explicit = AbcdCalibration::fit(&times, &quotes, false)
        .unwrap()
        .ift_sensitivity()
        .unwrap();
    let forward = explicit.jvp(&[0., 1., 0., 0.]);
    for (i, p) in fit.abcd_function().coefficients().iter().enumerate() {
        assert!((p.d1[0] / forward[i] - 1.).abs() < 1e-8);
    }
    for residual in fit.errors() {
        assert_eq!(residual.d1, [0.; 2]);
        assert_eq!(residual.d2, [[0.; 2]; 2]);
    }
    for (t, qi) in times.into_iter().zip(q) {
        let v = fit.value(Dual2::variable(t, 1)).unwrap();
        assert_eq!(v.d1[0], qi.d1[0]);
        assert_eq!(v.d2[0][0], 0.);
        let raw = fit
            .abcd_function()
            .volatility(
                Dual2::from_value(0.),
                Dual2::variable(t, 1),
                Dual2::variable(t, 1),
            )
            .unwrap();
        assert!((v.d2[0][1] - raw.d2[0][1]).abs() < 1e-6);
    }
    // Independent 55-digit incomplete gamma integrals: solve J p' = e1
    // and J p'' = −(p'ᵀ H_i p')_i before evaluating the midpoint.
    let midpoint = fit.value(Dual2::from_value(2.075)).unwrap();
    assert!((midpoint.d1[0] - 0.5572276575136359).abs() < 2e-8);
    assert!((midpoint.d2[0][0] + 10285.468084169708).abs() < 0.03);
    let _guard = TapeScope::guard();
    let active = TapeScope::with_active(|t| quotes.map(|v| t.input(v)));
    let fit = AbcdCalibration::fit(&times, &active, false).unwrap();
    let v = fit
        .value(<ql_ad::TapeVar as ql_ad::Real>::from_f64(2.075))
        .unwrap();
    let reverse = TapeScope::gradient_from(v).gradient(active[1]);
    assert!((reverse - midpoint.d1[0]).abs() < 2e-8);
}

#[test]
fn noisy_weighted_gamma_matches_refit_on_both_sides_of_four_decay_times() {
    let times = [0.25, 1., 2., 4., 8., 12., 16.];
    let quotes = [0.142, 0.185, 0.21, 0.232, 0.22, 0.217, 0.21];
    let cfg = AbcdCalibrationConfig::default()
        .with_guesses(-0.06, 0.17, 0.5, 0.17)
        .with_fixed(false, false, true, true)
        .with_vega_weighted(true);
    let slope = |bump| {
        let mut q = quotes.map(Dual::<1>::from_value);
        q[5] = Dual::variable(quotes[5] + bump, 0);
        let fit = AbcdCalibration::fit_with_config(&times, &q, cfg.clone()).unwrap();
        fit.b().d[0]
    };
    let mut q = quotes.map(Dual2::<1>::from_value);
    q[5] = Dual2::variable(quotes[5], 0);
    let fit = AbcdCalibration::fit_with_config(&times, &q, cfg.clone()).unwrap();
    let fd = (slope(1e-6) - slope(-1e-6)) / 2e-6;
    assert!((fit.b().d2[0][0] - fd).abs() < 1e-7);
}

#[test]
fn slope_dominated_rms_keeps_curvature_at_small_decay() {
    // At 75 digits, integrate (a+u)^2 exp(-2cu) and differentiate
    // using the next two incomplete gamma moments.
    let c = Dual2::<1>::from_value;
    let f = AbcdFunction::new(c(1e-5), c(1.), Dual2::variable(0.050001, 0), c(0.)).unwrap();
    let v = f.volatility(c(0.), c(1.), c(1.)).unwrap();
    relative(v.val, 0.556160980897394);
    relative(v.d1[0], -0.415016266071852);
    relative(v.d2[0][0], 0.3521005734969087);
}

#[test]
fn abcd_volatility_and_fixed_fit_errors_preserve_the_cash_unit() {
    let c = Dual2::<1>::from_value;
    for unit in [1e-200, 1., 1e200] {
        let f = AbcdFunction::new(
            Dual2::variable(-0.06, 0) * unit,
            c(0.17 * unit),
            c(0.54),
            c(0.17 * unit),
        )
        .unwrap();
        let v = f.volatility(c(0.), c(2.), c(2.)).unwrap() / unit;
        relative(v.val, 0.2232791762835459);
        relative(v.d1[0], 0.5629492534302128);
        relative(v.d2[0][0], 0.4149954457365734);
        relative(
            f.volatility(c(0.), c(4.), c(2.)).unwrap().val / unit,
            v.val / 2_f64.sqrt(),
        );
        let cfg = AbcdCalibrationConfig::default()
            .with_guesses(-0.06 * unit, 0.17 * unit, 0.54, 0.17 * unit)
            .with_fixed(true, true, true, true);
        let fit =
            AbcdCalibration::fit_with_config(&[1., 2.], &[0.2 * unit, 0.3 * unit], cfg).unwrap();
        relative(fit.value(2.).unwrap() / unit, v.val);
        relative(fit.rms_error() / unit, 0.05503885696971642);
        relative(fit.error() / unit, 0.07783669798408592);
        relative(fit.max_error() / unit, 0.07672082371645408);
    }
}

#[test]
fn constant_abcd_integrates_when_variance_and_tenor_have_opposite_scales() {
    for (vol, t, expected) in [(1e180, 1e-100, 1e260), (1e-180, 1e100, 1e-260)] {
        let f = AbcdFunction::new(0., 0., 1., vol).unwrap();
        relative(f.variance(0., t, t).unwrap(), expected);
        relative(f.volatility(0., t, t).unwrap(), vol);
    }
}

#[test]
fn short_tenor_and_steep_abcd_slope_scale_together() {
    // At c*T=1e-200 the exponential differs from unity by less than
    // an ulp, so the exact linear RMS is an independent reference.
    for b in [1e180, 1e200, 1e240] {
        let f = AbcdFunction::new(0.01, b, 1., 0.01).unwrap();
        let db = b * 1e-200;
        let expected = (0.02 * 0.02 + 0.02 * db + db * db / 3.).sqrt();
        relative(f.volatility(0., 1e-200, 1e-200).unwrap(), expected);
        relative(
            f.variance(0., 1e-200, 1e-200).unwrap(),
            expected * expected * 1e-200,
        );
    }
}

#[test]
fn weighted_errors_scale_by_the_actual_fixed_fit_residual() {
    for (model, market) in [(1., 1e-180), (1e180, 1.), (1e180, 1e-180)] {
        let cfg = AbcdCalibrationConfig::default()
            .with_guesses(0., 0., 1., model)
            .with_fixed(true, true, true, true);
        let fit = AbcdCalibration::fit_with_config(&[1., 2.], &[market, market], cfg).unwrap();
        relative(fit.rms_error(), (model - market).abs());
    }
}

#[test]
fn tiny_fixed_model_still_reprices_the_pillar_and_its_reverse_risk() {
    use ql_ad::{Real, TapeVar};
    let _guard = TapeScope::guard();
    let q = TapeScope::with_active(|t| t.input(0.2));
    let cfg = AbcdCalibrationConfig::default()
        .with_fixed(true, true, true, true)
        .with_vega_weighted(true)
        .with_guesses(1e-200, 0., 0.54, 0.);
    let curve = ql_vol::AbcdAtmVolCurve::new(&[1.], &[q], None, cfg).unwrap();
    let pillar = curve.atm_vol(TapeVar::from_f64(1.)).unwrap();
    relative(pillar.val(), 0.2);
    relative(TapeScope::gradient_from(pillar).gradient(q), 1.);
}

#[test]
fn distant_abcd_windows_preserve_the_exponential_before_scaling_both_legs() {
    // At u=800 exp(−u) vanishes in f64. These 160-digit references use
    // A=1e200 exp(−800) and integrate A exp(−s) for 0 ≤ s ≤ 1.
    let f = AbcdFunction::new(1e200, 0., 1., 0.).unwrap();
    relative(f.eval(800.), 3.667874584177687e-148);
    relative(
        f.definite_integral(800., 801.).unwrap(),
        2.318538931863463e-148,
    );
    relative(f.variance(0., 1., 801.).unwrap(), 5.816298631325195e-296);
    relative(f.volatility(0., 1., 801.).unwrap(), 2.4117003610161017e-148);
    for (a, b) in [(1., 801.), (801., 1.)] {
        relative(f.covariance(0., 1., a, b).unwrap(), 1.5857408692258134e52);
    }
    let g = AbcdFunction::new(0., 1e308, 1., 1e-100).unwrap();
    relative(g.eval(800.), 2.93429966734215e-37);
    relative(g.derivative(800.), -2.930631792757972e-37);
    let sharp = AbcdFunction::new(0., 1e200, 1e200, 1.).unwrap();
    relative(sharp.derivative(1e-200), 1.7719507552206918e183);
    let slow = AbcdFunction::new(0., 1e-320, 1e-320, 0.1).unwrap();
    assert_eq!(slow.maximum_location(), f64::INFINITY);
    relative(slow.maximum_volatility(), 0.1 + (-1_f64).exp());
}

#[test]
fn long_abcd_integrals_retain_risk_of_amount_decay_and_horizon() {
    // For f(u)=a exp(−cu) the area and second moment converge to
    // a/c and a²/(2c). Move the amount, rate and tenor in relative units.
    type D = Dual2<3>;
    let [amount, rate, time] = std::array::from_fn(|i| D::variable(1., i));
    let zero = D::from_value(0.);
    for (c, t) in [(1., 1e308), (1e200, 1e200), (1e-100, 1e300)] {
        let f = AbcdFunction::new(amount, zero, rate * c, zero).unwrap();
        let end = time * t;
        let area = f.definite_integral(zero, end).unwrap();
        let var = f.variance(zero, end, end).unwrap();
        let vol = f.volatility(zero, end, end).unwrap();
        relative(area.val * c, 1.);
        relative(area.d1[1] * c, -1.);
        relative(var.val * c, 0.5);
        relative(var.d2[0][1] * c, -1.);
        relative(
            vol.val * c.sqrt() * t.sqrt(),
            std::f64::consts::FRAC_1_SQRT_2,
        );
        for (i, d) in [1., -0.5, -0.5].into_iter().enumerate() {
            relative(vol.d1[i] / vol.val, d);
        }
        relative(vol.d2[1][1] / vol.val, 0.75);
        relative(vol.d2[1][2] / vol.val, 0.25);
        relative(vol.d2[0][2] / vol.val, -0.5);
    }
}

#[test]
fn abcd_adjustments_preserve_the_near_endpoint_and_disparate_time_weights() {
    use ql_vol::AbcdAtmVolCurve;
    let cfg = AbcdCalibrationConfig::default()
        .with_fixed(true, true, true, true)
        .with_guesses(0., 0., 1., 1.);
    let s = AbcdAtmVolCurve::new(&[1., 2.], &[1., 1e-16], None, cfg.clone()).unwrap();
    let t = 2_f64.next_down();
    relative(s.atm_vol(t).unwrap(), 1e-16 + (2. - t) * (1. - 1e-16));
    let s = AbcdAtmVolCurve::new(&[1e-300, 1e300], &[1e-200, 1e200], None, cfg).unwrap();
    relative(s.atm_vol(1e-100).unwrap(), 2e-200);
}

#[test]
fn checked_abcd_integrals_reject_mutated_shapes_before_any_recording() {
    use ql_ad::{Real, TapeVar};
    let _guard = TapeScope::guard();
    let c = TapeVar::from_f64;
    let vol = TapeScope::with_active(|t| t.input(0.2));
    let mut f = AbcdFunction::new(c(0.), c(0.), c(0.5), vol).unwrap();
    let (a, b, t) = (c(0.), c(1.), c(2.));
    for (d, decay) in [(c(0.2), c(-0.5)), (c(-0.2), c(0.5)), (vol, c(f64::NAN))] {
        f.c = decay;
        f.d = d;
        let before = TapeScope::with_active(|t| t.len());
        for v in [
            f.definite_integral(a, b),
            f.variance(a, b, t),
            f.volatility(a, b, t),
            f.covariance(a, b, b, t),
        ] {
            assert!(
                matches!(v, Err(ql_vol::AbcdError::InvalidParameters(_))),
                "{v:?}"
            );
        }
        assert_eq!(before, TapeScope::with_active(|t| t.len()));
    }
}

#[test]
fn stationary_validation_resolves_the_sign_at_the_last_quote_increment() {
    // At u*=1/c−a/b the minimum is −8.85e−18 in 112-digit arithmetic.
    let d = 0.7506883369931623_f64;
    let build = |d| AbcdFunction::new(-0.7132352893007787, -0.125, 0.125, d);
    assert!(matches!(
        build(d),
        Err(ql_vol::AbcdError::InvalidParameters(_))
    ));
    assert!(build(d.next_up()).is_ok());
}

#[test]
fn abcd_stationary_trough_retains_the_positive_minimum_and_area() {
    // At u=1, 1−u*e_f64*exp(−u) has a positive minimum. Independent
    // 112-digit integration used the exact binary slope and endpoints.
    let f = AbcdFunction::new(0., -std::f64::consts::E, 1., 1.).unwrap();
    let hi = 1. + 1e-8;
    let min = 5.318237706605891e-17;
    relative(f.eval(1.), min);
    relative(f.volatility(0., 0., 1.).unwrap(), min);
    relative(f.definite_integral(1., hi).unwrap(), 6.984904302230435e-25);
    relative(f.variance(0., hi - 1., hi).unwrap(), 5.101111053474728e-41);
    relative(f.variance(0., 1e-8, hi).unwrap(), 5.101111070664036e-41);
    let c = Dual2::<1>::from_value;
    let f = AbcdFunction::new(c(0.), c(f.b), c(1.), c(1.)).unwrap();
    let min_jet = f.eval(Dual2::variable(1., 0));
    relative(min_jet.val, min);
    assert_eq!(min_jet.d1[0], 0.);
    relative(min_jet.d2[0][0], 1.);
}

#[test]
fn distant_abcd_minimum_survives_shifting_the_integration_window() {
    // At u=251+h, f=d−2^362 (1+h) exp(−251−h). Integrate f and f²
    // directly at 155 decimal digits using the exact binary endpoints.
    let scale = 2_f64.powi(362);
    let d = 0.9224513539533307;
    let f = AbcdFunction::new(250. * scale, -scale, 1., d).unwrap();
    let (lo, hi) = (251., 251. + 1e-8);
    let v = 2.2413079736281544e-17;
    relative(f.eval(lo), v);
    relative(f.volatility(0., 0., lo).unwrap(), v);
    relative(f.definite_integral(lo, hi).unwrap(), 3.778732326016621e-25);
    relative(f.variance(0., hi - lo, hi).unwrap(), 1.6169739697585995e-41);
    let c = Dual2::<1>::from_value;
    let f = AbcdFunction::new(c(f.a), c(f.b), c(1.), c(d)).unwrap();
    let x = f.volatility(c(0.), c(0.), Dual2::variable(lo, 0)).unwrap();
    relative(x.val, v);
    assert_eq!(x.d1[0], 0.);
    relative(x.d2[0][0], d);
}
