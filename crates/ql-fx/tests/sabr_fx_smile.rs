use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_fx::{
    FxAtmConvention, FxDeltaCalculator, FxMarketSmileQuotes, FxOptionSide, SabrFxDeltaConvention,
    SabrFxDeltaSmileSection, SabrFxSmileError, SabrFxSmileParams, try_calibrate_sabr_fx_smile,
    try_sabr_lognormal_vol,
};

const ALL_CONVENTIONS: [SabrFxDeltaConvention; 4] = [
    SabrFxDeltaConvention::SpotUnadjusted,
    SabrFxDeltaConvention::ForwardUnadjusted,
    SabrFxDeltaConvention::SpotPremiumAdjusted,
    SabrFxDeltaConvention::ForwardPremiumAdjusted,
];

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= tol,
        "{label}: actual={actual} vs expected={expected}, diff={} (tol={tol})",
        (actual - expected).abs()
    );
}

#[test]
fn sabr_lognormal_vol_is_c_infinity_across_atm_and_zero_nu_for_f64_dual_dual2_tapevar() {
    let f = 1.12_f64;
    let t = 1.25_f64;

    // 1. Exact Hagan ATM formula Eq. (2.18) at K = F for beta in {0.0, 0.5, 1.0}.
    for &beta in &[0.0_f64, 0.5, 1.0] {
        let alpha = 0.14 * f.powf(1.0 - beta);
        let rho = -0.32;
        let nu = 0.65;
        let p = SabrFxSmileParams::try_new(alpha, beta, rho, nu).unwrap();
        let v = try_sabr_lognormal_vol(f, f, t, &p).unwrap();

        let f_omb = f.powf(1.0 - beta);
        let expected = (alpha / f_omb)
            * (1.0
                + t * (((1.0 - beta).powi(2) * alpha * alpha) / (24.0 * f_omb * f_omb)
                    + (rho * beta * nu * alpha) / (4.0 * f_omb)
                    + ((2.0 - 3.0 * rho * rho) * nu * nu) / 24.0));
        assert_close(v, expected, 1e-15, "Hagan ATM exact formula");
    }

    // 2. Continuity of value, 1st, and 2nd strike derivatives across the |z| = 0.05 Taylor seam.
    let p_seam = SabrFxSmileParams::try_new(0.15, 0.65, -0.4, 0.8).unwrap();
    // Choose K such that z = (nu/alpha)*(FK)^((1-beta)/2)*ln(F/K) ≈ 0.05.
    let k_seam = f * (-0.05 * 0.15 / (0.8 * f.powf(0.35))).exp();
    let eval_k_d2 = |k: f64| {
        let pd = SabrFxSmileParams {
            alpha: Dual2::<1>::from_value(p_seam.alpha),
            beta: Dual2::from_value(p_seam.beta),
            rho: Dual2::from_value(p_seam.rho),
            nu: Dual2::from_value(p_seam.nu),
        };
        try_sabr_lognormal_vol(
            Dual2::variable(k, 0),
            Dual2::from_value(f),
            Dual2::from_value(t),
            &pd,
        )
        .unwrap()
    };
    let k_left = k_seam * (1.0 - 1e-7);
    let k_right = k_seam * (1.0 + 1e-7);
    let dk = k_right - k_left;
    let left = eval_k_d2(k_left);
    let right = eval_k_d2(k_right);
    let val_pred = left.val + left.d1[0] * dk + 0.5 * left.d2[0][0] * dk * dk;
    let d1_pred = left.d1[0] + left.d2[0][0] * dk;
    assert_close(right.val, val_pred, 1e-14, "seam value C2 continuity");
    assert_close(right.d1[0], d1_pred, 1e-11, "seam d1 C2 continuity");
    assert_close(left.d2[0][0], right.d2[0][0], 1e-5, "seam d2 continuity");

    // 3. Full Dual2<7> & TapeVar (grad + Hessian) vs central FD across K=F, nu=0, and OTM wings.
    let test_points: [(&str, [f64; 7]); 4] = [
        ("exact_ATM", [f, f, t, 0.14, 0.5, -0.35, 0.7]),
        ("zero_nu_OTM", [1.28, f, t, 0.14, 0.5, -0.35, 0.0]),
        ("zero_nu_ATM", [f, f, t, 0.14, 0.5, -0.35, 0.0]),
        ("wing_large_z", [0.82, f, t, 0.14, 0.7, 0.45, 0.9]),
    ];

    for (name, base) in test_points {
        let eval_f64 = |u: [f64; 7]| {
            let p = SabrFxSmileParams::try_new(u[3], u[4], u[5], u[6]).unwrap();
            try_sabr_lognormal_vol(u[0], u[1], u[2], &p).unwrap()
        };
        let u_d2: [Dual2<7>; 7] = std::array::from_fn(|i| Dual2::variable(base[i], i));
        let p_d2 = SabrFxSmileParams::try_new(u_d2[3], u_d2[4], u_d2[5], u_d2[6]).unwrap();
        let out_d2 = try_sabr_lognormal_vol(u_d2[0], u_d2[1], u_d2[2], &p_d2).unwrap();
        assert!(out_d2.all_lanes_finite(), "{name}: Dual2 lanes finite");

        // Compare Dual2 against TapeVar grad + Hessian.
        let guard = TapeScope::guard_with_hessian();
        let vars: Vec<TapeVar> = base
            .iter()
            .map(|&v| TapeScope::with_active(|tp| tp.input(v)))
            .collect();
        let p_tv = SabrFxSmileParams::try_new(vars[3], vars[4], vars[5], vars[6]).unwrap();
        let out_tv = try_sabr_lognormal_vol(vars[0], vars[1], vars[2], &p_tv).unwrap();
        let mut tape = guard.stop().unwrap();
        let (tv_val, tv_grad, tv_hess) = tape.value_grad_and_hessian(&out_tv, &vars);
        tape.clear();

        assert_close(tv_val, out_d2.val, 1e-14, &format!("{name} val"));
        for i in 0..7 {
            assert_close(
                tv_grad[i],
                out_d2.d1[i],
                1e-12,
                &format!("{name} grad[{i}]"),
            );
            for j in 0..7 {
                assert_close(
                    tv_hess[i][j],
                    out_d2.d2[i][j],
                    1e-10,
                    &format!("{name} hess[{i}][{j}]"),
                );
            }
        }

        // Compare 1st derivatives against FD (one-sided right FD at nu = 0 boundary).
        let h = 1e-6;
        for i in 0..7 {
            let fd = if i == 6 && base[6] == 0.0 {
                let mut a = base;
                let mut b = base;
                a[6] += h;
                b[6] += 2.0 * h;
                (-3.0 * eval_f64(base) + 4.0 * eval_f64(a) - eval_f64(b)) / (2.0 * h)
            } else {
                let mut a = base;
                let mut b = base;
                a[i] += h;
                b[i] -= h;
                (eval_f64(a) - eval_f64(b)) / (2.0 * h)
            };
            assert_close(
                out_d2.d1[i],
                fd,
                1e-6 * (1.0 + fd.abs()),
                &format!("{name} FD d1[{i}]"),
            );
        }

        // Verify analytical d^2 sigma / dnu^2 and d^2 sigma / (dnu drho) at zero_nu_OTM.
        if name == "zero_nu_OTM" {
            let h2 = 1e-4;
            let mut a = base;
            let mut b = base;
            a[6] += h2;
            b[6] += 2.0 * h2;
            let fd_d2_nunu = (eval_f64(base) - 2.0 * eval_f64(a) + eval_f64(b)) / (h2 * h2);
            assert_close(
                out_d2.d2[6][6],
                fd_d2_nunu,
                1e-4 * (1.0 + fd_d2_nunu.abs()),
                "zero_nu_OTM d2_nunu",
            );
            assert!(
                out_d2.d1[6].abs() > 1e-4 && out_d2.d2[6][5].abs() > 1e-4,
                "zero_nu_OTM must keep non-zero nu and nu-rho cross derivatives"
            );
        }
    }
}

#[test]
fn hagan_endpoint_correlation_preserves_volatility_slope_and_curvature() {
    // 95-digit references using chi(z)=asinh((z-rho)/sqrt(1-rho²))+atanh(rho).
    type D = Dual2<1>;
    let c = D::from_value;
    for (sign, k, vol, slope, curvature) in [
        (
            1.,
            0.36787944485023677,
            0.011104259096319312,
            92999.30532935736,
            -6292036983267.898,
        ),
        (
            -1.,
            2.7182818556418633,
            0.010278920968974111,
            -10893.143014329878,
            147523231395.75378,
        ),
    ] {
        let p =
            SabrFxSmileParams::try_new(c(0.2), c(1.), c(sign * 1_f64.next_down()), c(0.2)).unwrap();
        let k = D::variable(k, 0);
        let s = SabrFxDeltaSmileSection::try_new(
            c(1.),
            c(0.),
            c(0.),
            c(0.5),
            p,
            SabrFxDeltaConvention::ForwardUnadjusted,
        )
        .unwrap();
        let v = s.try_implied_vol(k).unwrap();
        let (w, deriv) = s.try_implied_vol_and_strike_slope(k).unwrap();
        assert_eq!(v.val, w.val);
        for (x, y) in [
            (v.val, vol),
            (v.d1[0], slope),
            (v.d2[0][0], curvature),
            (deriv.val, slope),
            (deriv.d1[0], curvature),
        ] {
            assert_close(x / y, 1., 2e-14, "Hagan normalized comparison");
        }
    }
}

#[test]
fn hagan_wing_is_finite_when_the_square_of_z_overflows() {
    for (a, b, r, n, expected) in [
        (1e-200, 1., 0.3, 0.2, 0.0003024788848004392),
        (1e-300, 0.5, -0.9, 0.5, 0.0004965800858404259),
    ] {
        let p = SabrFxSmileParams::try_new(a, b, r, n).unwrap();
        let v = try_sabr_lognormal_vol(2., 1., 0.5, &p).unwrap();
        assert_close(v / expected, 1., 2e-15, "extreme wing");
    }
}

#[test]
fn sabr_delta_rejects_strikes_that_round_to_the_wrong_probability() {
    let guard = TapeScope::guard();
    let t = TapeVar::from_f64;
    let a = TapeScope::with_active(|tp| tp.input(1e-20));
    let p = SabrFxSmileParams::try_new(a, t(1.), t(0.), t(0.)).unwrap();
    let s = SabrFxDeltaSmileSection::try_new(
        t(1.),
        t(0.),
        t(0.),
        t(1.),
        p,
        SabrFxDeltaConvention::ForwardUnadjusted,
    )
    .unwrap();
    let len = TapeScope::with_active(|tp| tp.len());
    assert!(
        s.try_strike_from_delta(FxOptionSide::Call, t(0.25))
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|tp| tp.len()), len);
    assert!(
        s.try_strike_and_vol_from_delta(FxOptionSide::Call, t(0.25))
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|tp| tp.len()), len);
    drop(guard);
}

#[test]
fn high_total_black_volatility_is_not_bounded_by_a_fixed_log_strike() {
    let vol = 7.;
    let p = SabrFxSmileParams::try_new(vol, 1., 0., 0.).unwrap();
    let conv = SabrFxDeltaConvention::ForwardUnadjusted;
    let m = SabrFxDeltaSmileSection::try_new(1., 0., 0., 1., p, conv).unwrap();
    let (atm, v) = m.try_atm_dns_strike_and_vol().unwrap();
    assert_close(atm.ln(), 24.5, 1e-13, "ATM log strike");
    assert_eq!(v, vol);
    let k = m.try_strike_from_delta(FxOptionSide::Call, 0.25).unwrap();
    assert_close(
        k.ln(),
        24.5 + 7. * 0.6744897501960817,
        1e-13,
        "call log strike",
    );
    assert_close(
        m.try_delta_from_strike(FxOptionSide::Call, k).unwrap(),
        0.25,
        2e-14,
        "recovered call delta",
    );
}

#[test]
fn rescaling_both_currencies_leaves_sabr_calibration_and_quote_risk_invariant() {
    let c = SabrFxDeltaConvention::SpotUnadjusted;
    let beta = 0.5;
    let section = |s: f64| {
        SabrFxDeltaSmileSection::try_new(
            s,
            0.,
            0.,
            1.4,
            SabrFxSmileParams::try_new(0.15 * s.sqrt(), beta, -0.25, 0.6).unwrap(),
            c,
        )
        .unwrap()
    };
    let ref_j = section(1.).try_quote_jacobian().unwrap();
    for s in [1e-80_f64, 1e80_f64] {
        let j = section(s).try_quote_jacobian().unwrap();
        for i in 0..3 {
            for col in 0..3 {
                let scale = if col == 0 { s.sqrt() } else { 1. };
                assert_close(
                    j.dquote_dparam[i][col] * scale,
                    ref_j.dquote_dparam[i][col],
                    2e-13,
                    "scaled quote derivative",
                );
                assert_close(
                    j.dparam_dquote[col][i] / scale,
                    ref_j.dparam_dquote[col][i],
                    5e-10,
                    "scaled inverse",
                );
            }
        }
        for five in [false, true] {
            let quotes = section(1.).try_implied_market_quotes(five).unwrap();
            let fit = try_calibrate_sabr_fx_smile(s, 0., 0., 1.4, beta, c, &quotes).unwrap();
            let y = fit.fitted_quotes;
            let mut rss = (y.atm_dns_vol - quotes.atm_dns_vol).powi(2)
                + (y.rr_25d - quotes.rr_25d).powi(2)
                + (y.bf_25d - quotes.bf_25d).powi(2);
            if five {
                rss += (y.rr_10d.unwrap() - quotes.rr_10d.unwrap()).powi(2);
                rss += (y.bf_10d.unwrap() - quotes.bf_10d.unwrap()).powi(2);
            }
            assert_eq!(fit.rms_error, (rss / if five { 5. } else { 3. }).sqrt());
            assert_close(
                fit.smile.params.alpha / s.sqrt(),
                0.15,
                5e-12,
                "scaled alpha",
            );
            assert_close(fit.smile.params.rho, -0.25, 1e-10, "scaled rho");
            assert_close(fit.smile.params.nu, 0.6, 1e-10, "scaled nu");
        }
    }
}

#[test]
fn scaled_unadjusted_fx_tail_delta_survives_the_unit_probability_underflow() {
    let vol = 0.2;
    let rate = -300.;
    let conv = SabrFxDeltaConvention::SpotUnadjusted;
    let p = SabrFxSmileParams::try_new(vol, 1., 0., 0.).unwrap();
    let m = SabrFxDeltaSmileSection::try_new(1., rate, rate, 1., p, conv).unwrap();
    let calc = FxDeltaCalculator::new(
        FxOptionSide::Call,
        conv.into(),
        1.,
        m.domestic_df(),
        m.foreign_df(),
        vol,
    )
    .unwrap();
    let delta = 1e-280;
    let expected = calc.strike_from_delta(delta).unwrap();
    let actual = m.try_strike_from_delta(FxOptionSide::Call, delta).unwrap();
    assert_close(actual / expected, 1., 1e-12, "scaled Black strike");
    assert_close(
        m.try_delta_from_strike(FxOptionSide::Call, actual).unwrap() / delta,
        1.,
        1e-10,
        "tail probability",
    );
}

#[test]
fn sabr_fitted_level_and_greeks_have_the_correct_forward_units() {
    type D = Dual2<2>;
    let c = D::from_value;
    let m = SabrFxDeltaSmileSection::try_new(
        1.,
        0.,
        0.,
        1.4,
        SabrFxSmileParams::try_new(0.15, 0.5, -0.25, 0.6).unwrap(),
        SabrFxDeltaConvention::ForwardUnadjusted,
    )
    .unwrap();
    for five in [false, true] {
        let q = m.try_implied_market_quotes(five).unwrap();
        let quotes = FxMarketSmileQuotes {
            atm_dns_vol: c(q.atm_dns_vol),
            rr_25d: c(q.rr_25d),
            bf_25d: c(q.bf_25d),
            rr_10d: q.rr_10d.map(c),
            bf_10d: q.bf_10d.map(c),
        };
        let spot = D::variable(1., 0) * 1e80;
        let rate = D::variable(0.05, 1);
        let fit = try_calibrate_sabr_fx_smile(
            spot,
            rate,
            c(0.),
            c(1.4),
            c(0.5),
            m.delta_convention,
            &quotes,
        )
        .unwrap();
        let a = fit.smile.params.alpha;
        assert_close(a.d1[0] / a.val, 0.5, 1e-12, "spot derivative");
        assert_close(a.d1[1] / a.val, 0.7, 1e-12, "carry derivative");
        assert_close(a.d2[0][0] / a.val, -0.25, 1e-12, "spot curvature");
        assert_close(a.d2[0][1] / a.val, 0.35, 1e-12, "mixed derivative");
        assert_close(a.d2[1][1] / a.val, 0.49, 1e-12, "carry curvature");
    }
}

#[test]
fn requesting_a_strike_slope_preserves_the_quoted_volatility() {
    let c = Dual2::<1>::from_value;
    for (beta, nu) in [(0., 0.), (0.5, 0.1), (1., 0.85)] {
        let parameters = SabrFxSmileParams::try_new(c(0.1), c(beta), c(-0.5), c(nu)).unwrap();
        let smile = SabrFxDeltaSmileSection::try_new(
            c(1.15),
            c(0.042),
            c(0.018),
            c(1.25),
            parameters,
            SabrFxDeltaConvention::ForwardPremiumAdjusted,
        )
        .unwrap();
        for strike in [0.17, 1., 1.15, 1.185, 1.2, 12.5] {
            let k = Dual2::variable(strike, 0);
            let expected = smile.try_implied_vol(k).unwrap();
            let (vol, slope) = smile.try_implied_vol_and_strike_slope(k).unwrap();
            assert_eq!(vol.val, expected.val);
            assert_close(slope.val, expected.d1[0], 1e-12, "strike slope");
            assert_close(slope.d1[0], expected.d2[0][0], 1e-10, "strike curvature");
        }
    }
}

#[test]
fn premium_adjusted_call_accepts_the_flat_volatility_wing_root() {
    let c = Dual2::<1>::from_value;
    let convention = SabrFxDeltaConvention::ForwardPremiumAdjusted;
    for (vol, delta) in [
        (0.01, 1e-30),
        (1., 1e-35),
        (0.5, 1e-150),
        (3.5, 1e-3),
        (1.5, 1e-120),
    ] {
        let sigma = Dual2::variable(vol, 0);
        let params = SabrFxSmileParams::try_new(sigma, c(1.), c(0.), c(0.)).unwrap();
        let section =
            SabrFxDeltaSmileSection::try_new(c(1.), c(0.), c(0.), c(1.), params, convention)
                .unwrap();
        let side = FxOptionSide::Call;
        let black =
            FxDeltaCalculator::new(side, convention.into(), c(1.), c(1.), c(1.), sigma).unwrap();
        let expected = black.strike_from_delta(c(delta)).unwrap();
        let strike = section.try_strike_from_delta(side, c(delta)).unwrap();
        assert_close(strike.val / expected.val, 1., 2e-13, "strike");
        assert_close(strike.d1[0] / expected.d1[0], 1., 2e-13, "strike vega");
        assert_close(strike.d2[0][0] / expected.d2[0][0], 1., 2e-12, "curvature");
        let observed = section.try_delta_from_strike(side, strike).unwrap();
        assert_close(observed.val / delta, 1., 2e-12, "delta round trip");
    }
}

#[test]
fn nested_delta_strikes_leave_the_quoted_deltas_constant() {
    use FxOptionSide::{Call, Put};
    use ql_ad::Jet1;
    type J = Jet1<Dual<1>>;
    let c = J::from_f64;
    let alpha = J::variable(Dual::variable(0.15, 0));
    let params = SabrFxSmileParams::try_new(alpha, c(0.65), c(-0.4), c(0.8)).unwrap();
    for conv in ALL_CONVENTIONS {
        let s = SabrFxDeltaSmileSection::try_new(c(1.12), c(0.04), c(0.01), c(1.25), params, conv)
            .unwrap();
        let (atm, _) = s.try_atm_dns_strike_and_vol().unwrap();
        let straddle = s.try_delta_from_strike(Call, atm).unwrap()
            + s.try_delta_from_strike(Put, atm).unwrap();
        assert_close(straddle.dv.d[0], 0., 1e-10, "nested ATM neutrality");
        for (side, delta) in [(Call, 0.25), (Put, -0.25)] {
            let k = s.try_strike_from_delta(side, c(delta)).unwrap();
            let restored = s.try_delta_from_strike(side, k).unwrap();
            assert_close(restored.dv.val, 0., 1e-11, "nested wing first derivative");
            assert_close(restored.dv.d[0], 0., 1e-10, "nested wing curvature");
        }
    }
}

#[test]
fn nested_three_and_five_quote_fits_preserve_parameter_curvature() {
    use ql_ad::Jet1;
    fn roundtrip<T: Real>(alpha: T, five: bool) -> SabrFxSmileParams<T> {
        let c = T::from_f64;
        let params = SabrFxSmileParams::try_new(alpha, c(0.65), c(-0.4), c(0.8)).unwrap();
        let conv = SabrFxDeltaConvention::SpotPremiumAdjusted;
        let smile =
            SabrFxDeltaSmileSection::try_new(c(1.12), c(0.04), c(0.01), c(1.25), params, conv)
                .unwrap();
        let quotes = smile.try_implied_market_quotes(five).unwrap();
        try_calibrate_sabr_fx_smile(c(1.12), c(0.04), c(0.01), c(1.25), c(0.65), conv, &quotes)
            .unwrap()
            .smile
            .params
    }
    let alpha = Jet1::<Dual2<1>>::variable(Dual2::variable(0.15, 0));
    for five in [false, true] {
        let p = roundtrip(alpha, five);
        let base = roundtrip(0.15, five);
        for (fitted, primal, expected) in [
            (p.alpha, base.alpha, 1.),
            (p.rho, base.rho, 0.),
            (p.nu, base.nu, 0.),
        ] {
            assert_eq!(fitted.v.val, primal);
            assert_close(fitted.dv.val, expected, 1e-10, "roundtrip slope");
            assert_close(fitted.dv.d1[0], 0., 1e-9, "roundtrip curvature");
            assert_close(fitted.dv.d2[0][0], 0., 1e-8, "roundtrip third derivative");
        }
    }
}

#[test]
fn five_point_fit_rejects_a_stationary_saddle_and_restores_the_tape() {
    // At alpha ≈ 0.195995, rho ≈ nu ≈ 0 the gradient vanishes.
    // Moving to rho = 0.02 and nu = 0.0015 lowers the least-squares loss.
    let _guard = TapeScope::guard_with_hessian();
    let atm = TapeScope::with_active(|tx| tx.input(0.19));
    let c = TapeVar::from_f64;
    let quotes = FxMarketSmileQuotes::five_point(atm, c(-0.05), c(0.0005), c(-0.114), c(0.0005));
    let mark = || TapeScope::with_active(|tx| (tx.len(), tx.mark()));
    let before = mark();
    let result = try_calibrate_sabr_fx_smile(
        c(1.),
        c(0.),
        c(0.),
        c(5.),
        c(0.),
        SabrFxDeltaConvention::ForwardUnadjusted,
        &quotes,
    );
    assert!(matches!(
        result,
        Err(SabrFxSmileError::CalibrationFailed(_))
    ));
    assert_eq!(mark(), before);
}

#[test]
fn strike_from_delta_exact_roundtrip_and_ift_ad_all_four_conventions() {
    let spot = 1.15_f64;
    let r_dom = 0.042_f64;
    let r_for = 0.018_f64;
    let expiry = 1.25_f64;
    let dd = (-r_dom * expiry).exp();
    let df = (-r_for * expiry).exp();

    // 1. Flat-vol limit (beta = 1, nu = 0) matches FxDeltaCalculator identically across all 4 conventions.
    let flat_params = SabrFxSmileParams::try_new(0.16, 1.0, 0.0, 0.0).unwrap();
    for conv in ALL_CONVENTIONS {
        let smile = SabrFxDeltaSmileSection::try_new(spot, r_dom, r_for, expiry, flat_params, conv)
            .unwrap();
        let (k_atm, v_atm) = smile.try_atm_dns_strike_and_vol().unwrap();
        let calc_c = FxDeltaCalculator::new(
            FxOptionSide::Call,
            conv.into(),
            spot,
            dd,
            df,
            0.16 * expiry.sqrt(),
        )
        .unwrap();
        assert_close(
            k_atm,
            calc_c.atm_strike(FxAtmConvention::DeltaNeutral).unwrap(),
            1e-13,
            "flat ATM-DNS",
        );
        assert_close(v_atm, 0.16, 1e-14, "flat ATM vol");

        for (side, delta) in [
            (FxOptionSide::Put, -0.25),
            (FxOptionSide::Call, 0.25),
            (FxOptionSide::Put, -0.10),
            (FxOptionSide::Call, 0.10),
        ] {
            let calc =
                FxDeltaCalculator::new(side, conv.into(), spot, dd, df, 0.16 * expiry.sqrt())
                    .unwrap();
            let k_sabr = smile.try_strike_from_delta(side, delta).unwrap();
            let k_bs = calc.strike_from_delta(delta).unwrap();
            assert_close(k_sabr, k_bs, 1e-12, "flat strike_from_delta");
        }
    }

    // 2. Curved SABR smile: round-trip + IFT Dual<6>, Dual2<6>, and TapeVar derivatives.
    let base = [spot, r_dom, r_for, 0.155, -0.35, 0.85];
    let beta = 0.5_f64;

    for conv in ALL_CONVENTIONS {
        let p0 = SabrFxSmileParams::try_new(base[3], beta, base[4], base[5]).unwrap();
        let smile0 =
            SabrFxDeltaSmileSection::try_new(base[0], base[1], base[2], expiry, p0, conv).unwrap();
        let (k_atm, _) = smile0.try_atm_dns_strike_and_vol().unwrap();
        let d_call_atm = smile0
            .try_delta_from_strike(FxOptionSide::Call, k_atm)
            .unwrap();
        let d_put_atm = smile0
            .try_delta_from_strike(FxOptionSide::Put, k_atm)
            .unwrap();
        assert_close(d_call_atm + d_put_atm, 0.0, 1e-13, "ATM-DNS neutrality");

        let k25p = smile0
            .try_strike_from_delta(FxOptionSide::Put, -0.25)
            .unwrap();
        let k25c = smile0
            .try_strike_from_delta(FxOptionSide::Call, 0.25)
            .unwrap();
        assert!(
            k25p < k_atm && k_atm < k25c,
            "ordered strikes for {conv:?}: {k25p} < {k_atm} < {k25c}"
        );
        assert_close(
            smile0
                .try_delta_from_strike(FxOptionSide::Put, k25p)
                .unwrap(),
            -0.25,
            1e-13,
            "25P roundtrip",
        );
        assert_close(
            smile0
                .try_delta_from_strike(FxOptionSide::Call, k25c)
                .unwrap(),
            0.25,
            1e-13,
            "25C roundtrip",
        );

        // Dual2<6> & TapeVar IFT derivatives of K(25C) and K(25P) wrt (spot, r_dom, r_for, alpha, rho, nu).
        for (side, delta) in [(FxOptionSide::Call, 0.25), (FxOptionSide::Put, -0.25)] {
            let u: [Dual2<6>; 6] = std::array::from_fn(|i| Dual2::variable(base[i], i));
            let p_d2 =
                SabrFxSmileParams::try_new(u[3], Dual2::from_value(beta), u[4], u[5]).unwrap();
            let s_d2 = SabrFxDeltaSmileSection::try_new(
                u[0],
                u[1],
                u[2],
                Dual2::from_value(expiry),
                p_d2,
                conv,
            )
            .unwrap();
            let k_d2 = s_d2
                .try_strike_from_delta(side, Dual2::from_value(delta))
                .unwrap();

            // Round-trip delta must have zero sensitivity to all 6 parameters!
            let rt = s_d2.try_delta_from_strike(side, k_d2).unwrap();
            assert_close(rt.val, delta, 1e-13, "Dual2 roundtrip val");
            for (j, &slope) in rt.d1.iter().enumerate() {
                assert_close(slope, 0.0, 1e-11, &format!("roundtrip d1[{j}]"));
            }

            // TapeVar grad + Hessian match Dual2<6>.
            let guard = TapeScope::guard_with_hessian();
            let vars: Vec<TapeVar> = base
                .iter()
                .map(|&v| TapeScope::with_active(|tp| tp.input(v)))
                .collect();
            let p_tv =
                SabrFxSmileParams::try_new(vars[3], TapeVar::from_f64(beta), vars[4], vars[5])
                    .unwrap();
            let s_tv = SabrFxDeltaSmileSection::try_new(
                vars[0],
                vars[1],
                vars[2],
                TapeVar::from_f64(expiry),
                p_tv,
                conv,
            )
            .unwrap();
            let k_tv = s_tv
                .try_strike_from_delta(side, TapeVar::from_f64(delta))
                .unwrap();
            let mut tape = guard.stop().unwrap();
            let (tv_val, tv_g, tv_h) = tape.value_grad_and_hessian(&k_tv, &vars);
            tape.clear();

            assert_close(tv_val, k_d2.val, 1e-13, "TapeVar strike val");
            for i in 0..6 {
                assert_close(tv_g[i], k_d2.d1[i], 1e-11, &format!("TapeVar grad[{i}]"));
                for j in 0..6 {
                    assert_close(
                        tv_h[i][j],
                        k_d2.d2[i][j],
                        1e-9 * (1.0 + k_d2.d2[i][j].abs()),
                        &format!("TapeVar hess[{i}][{j}]"),
                    );
                }
            }

            // Central FD verification of 1st derivatives wrt all 6 params.
            let h = 1e-6;
            for i in 0..6 {
                let mut a = base;
                let mut b = base;
                a[i] += h;
                b[i] -= h;
                let eval = |v: [f64; 6]| {
                    let pp = SabrFxSmileParams::try_new(v[3], beta, v[4], v[5]).unwrap();
                    SabrFxDeltaSmileSection::try_new(v[0], v[1], v[2], expiry, pp, conv)
                        .unwrap()
                        .try_strike_from_delta(side, delta)
                        .unwrap()
                };
                let fd = (eval(a) - eval(b)) / (2.0 * h);
                assert_close(
                    k_d2.d1[i],
                    fd,
                    1e-6 * (1.0 + fd.abs()),
                    &format!("{conv:?} {side:?} FD d1[{i}]"),
                );
            }
        }
    }
}

#[test]
fn three_point_sabr_calibration_exact_quote_recovery_and_dual_ift_quote_vega_all_conventions() {
    let spot = 1.095_f64;
    let r_dom = 0.045_f64;
    let r_for = 0.028_f64;
    let expiry = 0.75_f64;
    let mkt = FxMarketSmileQuotes::three_point(0.115, -0.014, 0.0045);

    for conv in ALL_CONVENTIONS {
        for &beta in &[0.0_f64, 0.5, 1.0] {
            let cal =
                try_calibrate_sabr_fx_smile(spot, r_dom, r_for, expiry, beta, conv, &mkt).unwrap();
            assert_close(
                cal.fitted_quotes.atm_dns_vol,
                mkt.atm_dns_vol,
                1e-11,
                &format!("{conv:?} beta={beta} ATM"),
            );
            assert_close(
                cal.fitted_quotes.rr_25d,
                mkt.rr_25d,
                1e-11,
                &format!("{conv:?} beta={beta} RR25"),
            );
            assert_close(
                cal.fitted_quotes.bf_25d,
                mkt.bf_25d,
                1e-11,
                &format!("{conv:?} beta={beta} BF25"),
            );
        }
    }

    // Full Dual<6> IFT quote-vega & market sensitivities vs central bump-recalibrate FD
    // across all 4 delta conventions (for beta = 0.5).
    let query_strike = 1.13_f64;
    let beta = 0.5_f64;
    let base = [mkt.atm_dns_vol, mkt.rr_25d, mkt.bf_25d, spot, r_dom, r_for];
    let h = 1e-6;

    for conv in ALL_CONVENTIONS {
        let u: [Dual<6>; 6] = std::array::from_fn(|i| Dual::variable(base[i], i));
        let q_d = FxMarketSmileQuotes::three_point(u[0], u[1], u[2]);
        let cal_d = try_calibrate_sabr_fx_smile(
            u[3],
            u[4],
            u[5],
            Dual::from_value(expiry),
            Dual::from_value(beta),
            conv,
            &q_d,
        )
        .unwrap();
        let opt_d = cal_d
            .smile
            .try_option_price(Dual::from_value(query_strike), FxOptionSide::Call)
            .unwrap();

        let eval_f64 = |v: [f64; 6]| {
            let q = FxMarketSmileQuotes::three_point(v[0], v[1], v[2]);
            let c = try_calibrate_sabr_fx_smile(v[3], v[4], v[5], expiry, beta, conv, &q).unwrap();
            let p = c.smile.params;
            let px = c
                .smile
                .try_option_price(query_strike, FxOptionSide::Call)
                .unwrap();
            [p.alpha, p.rho, p.nu, px]
        };

        let ad_vals = [
            cal_d.smile.params.alpha,
            cal_d.smile.params.rho,
            cal_d.smile.params.nu,
            opt_d,
        ];

        for i in 0..6 {
            let mut a = base;
            let mut b = base;
            a[i] += h;
            b[i] -= h;
            let fa = eval_f64(a);
            let fb = eval_f64(b);
            for (k, ad_v) in ad_vals.iter().enumerate() {
                let fd = (fa[k] - fb[k]) / (2.0 * h);
                assert_close(
                    ad_v.d[i],
                    fd,
                    1e-6 * (1.0 + fd.abs()),
                    &format!("{conv:?} Dual IFT out[{k}] wrt in[{i}]"),
                );
            }
        }
    }

    // Verify Dual2<3> & TapeVar (grad + Hessian) on calibrated (alpha, rho, nu) wrt (ATM, RR25, BF25).
    let conv = SabrFxDeltaConvention::SpotPremiumAdjusted;
    let q_base = [mkt.atm_dns_vol, mkt.rr_25d, mkt.bf_25d];
    let q_d2: [Dual2<3>; 3] = std::array::from_fn(|i| Dual2::variable(q_base[i], i));
    let cal_d2 = try_calibrate_sabr_fx_smile(
        Dual2::from_value(spot),
        Dual2::from_value(r_dom),
        Dual2::from_value(r_for),
        Dual2::from_value(expiry),
        Dual2::from_value(0.5),
        conv,
        &FxMarketSmileQuotes::three_point(q_d2[0], q_d2[1], q_d2[2]),
    )
    .unwrap();
    let px_d2 = cal_d2
        .smile
        .try_option_price(Dual2::from_value(query_strike), FxOptionSide::Call)
        .unwrap();

    let guard = TapeScope::guard_with_hessian();
    let vars: Vec<TapeVar> = q_base
        .iter()
        .map(|&v| TapeScope::with_active(|tp| tp.input(v)))
        .collect();
    let cal_tv = try_calibrate_sabr_fx_smile(
        TapeVar::from_f64(spot),
        TapeVar::from_f64(r_dom),
        TapeVar::from_f64(r_for),
        TapeVar::from_f64(expiry),
        TapeVar::from_f64(0.5),
        conv,
        &FxMarketSmileQuotes::three_point(vars[0], vars[1], vars[2]),
    )
    .unwrap();
    let px_tv = cal_tv
        .smile
        .try_option_price(TapeVar::from_f64(query_strike), FxOptionSide::Call)
        .unwrap();
    let mut tape = guard.stop().unwrap();
    let (tv_val, tv_g, tv_h) = tape.value_grad_and_hessian(&px_tv, &vars);
    tape.clear();

    assert_close(tv_val, px_d2.val, 1e-13, "TapeVar cal price val");
    for i in 0..3 {
        assert_close(
            tv_g[i],
            px_d2.d1[i],
            1e-11,
            &format!("TapeVar cal grad[{i}]"),
        );
        for j in 0..3 {
            assert_close(
                tv_h[i][j],
                px_d2.d2[i][j],
                1e-9 * (1.0 + px_d2.d2[i][j].abs()),
                &format!("TapeVar cal hess[{i}][{j}]"),
            );
        }
    }
    // Check diagonal 2nd derivative wrt ATM vol against central 2nd-order FD.
    let h2 = 1e-4;
    let price_at_atm = |atm: f64| {
        try_calibrate_sabr_fx_smile(
            spot,
            r_dom,
            r_for,
            expiry,
            0.5,
            conv,
            &FxMarketSmileQuotes::three_point(atm, mkt.rr_25d, mkt.bf_25d),
        )
        .unwrap()
        .smile
        .try_option_price(query_strike, FxOptionSide::Call)
        .unwrap()
    };
    let fd_d2 = (price_at_atm(q_base[0] + h2) - 2.0 * price_at_atm(q_base[0])
        + price_at_atm(q_base[0] - h2))
        / (h2 * h2);
    assert_close(
        px_d2.d2[0][0],
        fd_d2,
        1e-4 * (1.0 + fd_d2.abs()),
        "3-pt cal Hessian d2V/dATM^2 vs FD",
    );
}

#[test]
fn five_point_least_squares_sabr_calibration_and_ift_sensitivities() {
    let spot = 152.5_f64;
    let r_dom = 0.004_f64;
    let r_for = 0.048_f64;
    let expiry = 0.5_f64;
    let beta = 1.0_f64;
    let conv = SabrFxDeltaConvention::ForwardPremiumAdjusted;

    // 1. Exact SABR-generated 5-point quotes recover true (alpha, rho, nu) to < 1e-11.
    let true_params = SabrFxSmileParams::try_new(0.105, beta, -0.42, 0.95).unwrap();
    let true_smile =
        SabrFxDeltaSmileSection::try_new(spot, r_dom, r_for, expiry, true_params, conv).unwrap();
    let exact_5pt = true_smile.try_implied_market_quotes(true).unwrap();

    let cal_exact =
        try_calibrate_sabr_fx_smile(spot, r_dom, r_for, expiry, beta, conv, &exact_5pt).unwrap();
    assert_close(
        cal_exact.smile.params.alpha,
        true_params.alpha,
        1e-11,
        "5pt exact alpha",
    );
    assert_close(
        cal_exact.smile.params.rho,
        true_params.rho,
        1e-11,
        "5pt exact rho",
    );
    assert_close(
        cal_exact.smile.params.nu,
        true_params.nu,
        1e-11,
        "5pt exact nu",
    );
    assert!(
        cal_exact.rms_error < 1e-11,
        "5pt exact rms={}",
        cal_exact.rms_error
    );

    // 2. Non-exact noisy 5-point quotes (non-zero least-squares residual):
    // verify Dual<5> & TapeVar IFT sensitivities match bump-and-recalibrate central FD!
    let noisy_q = [
        exact_5pt.atm_dns_vol,
        exact_5pt.rr_25d + 0.0012,
        exact_5pt.bf_25d + 0.0006,
        exact_5pt.rr_10d.unwrap() - 0.0018,
        exact_5pt.bf_10d.unwrap() + 0.0010,
    ];
    let u: [Dual<5>; 5] = std::array::from_fn(|i| Dual::variable(noisy_q[i], i));
    let cal_ls = try_calibrate_sabr_fx_smile(
        Dual::from_value(spot),
        Dual::from_value(r_dom),
        Dual::from_value(r_for),
        Dual::from_value(expiry),
        Dual::from_value(beta),
        conv,
        &FxMarketSmileQuotes::five_point(u[0], u[1], u[2], u[3], u[4]),
    )
    .unwrap();
    assert!(
        cal_ls.rms_error > 1e-5,
        "noisy 5-point fit should have non-zero residual to test residual-curvature IFT"
    );

    let h = 1e-6;
    let ad_params = [
        cal_ls.smile.params.alpha,
        cal_ls.smile.params.rho,
        cal_ls.smile.params.nu,
    ];
    for i in 0..5 {
        let mut a = noisy_q;
        let mut b = noisy_q;
        a[i] += h;
        b[i] -= h;
        let eval = |q: [f64; 5]| {
            let c = try_calibrate_sabr_fx_smile(
                spot,
                r_dom,
                r_for,
                expiry,
                beta,
                conv,
                &FxMarketSmileQuotes::five_point(q[0], q[1], q[2], q[3], q[4]),
            )
            .unwrap();
            [c.smile.params.alpha, c.smile.params.rho, c.smile.params.nu]
        };
        let fa = eval(a);
        let fb = eval(b);
        for k in 0..3 {
            let fd = (fa[k] - fb[k]) / (2.0 * h);
            assert_close(
                ad_params[k].d[i],
                fd,
                1e-6 * (1.0 + fd.abs()),
                &format!("5pt noisy LS IFT param[{k}] wrt quote[{i}]"),
            );
        }
    }

    // Reverse-mode TapeVar check + Dual2<5> Hessian check on 5-point noisy least-squares calibration.
    let u_d2: [Dual2<5>; 5] = std::array::from_fn(|i| Dual2::variable(noisy_q[i], i));
    let cal_ls_d2 = try_calibrate_sabr_fx_smile(
        Dual2::from_value(spot),
        Dual2::from_value(r_dom),
        Dual2::from_value(r_for),
        Dual2::from_value(expiry),
        Dual2::from_value(beta),
        conv,
        &FxMarketSmileQuotes::five_point(u_d2[0], u_d2[1], u_d2[2], u_d2[3], u_d2[4]),
    )
    .unwrap();

    let guard = TapeScope::guard_with_hessian();
    let vars: Vec<TapeVar> = noisy_q
        .iter()
        .map(|&v| TapeScope::with_active(|tp| tp.input(v)))
        .collect();
    let cal_tv = try_calibrate_sabr_fx_smile(
        TapeVar::from_f64(spot),
        TapeVar::from_f64(r_dom),
        TapeVar::from_f64(r_for),
        TapeVar::from_f64(expiry),
        TapeVar::from_f64(beta),
        conv,
        &FxMarketSmileQuotes::five_point(vars[0], vars[1], vars[2], vars[3], vars[4]),
    )
    .unwrap();
    let mut tape = guard.stop().unwrap();
    let (_, g_alpha, h_alpha) = tape.value_grad_and_hessian(&cal_tv.smile.params.alpha, &vars);
    let (_, g_rho, h_rho) = tape.value_grad_and_hessian(&cal_tv.smile.params.rho, &vars);
    let (_, g_nu, h_nu) = tape.value_grad_and_hessian(&cal_tv.smile.params.nu, &vars);
    tape.clear();
    let d2_params = [
        cal_ls_d2.smile.params.alpha,
        cal_ls_d2.smile.params.rho,
        cal_ls_d2.smile.params.nu,
    ];
    let tv_grads = [&g_alpha, &g_rho, &g_nu];
    let tv_hesses = [&h_alpha, &h_rho, &h_nu];
    for p_idx in 0..3 {
        for i in 0..5 {
            assert_close(
                tv_grads[p_idx][i],
                ad_params[p_idx].d[i],
                1e-11,
                "5pt TapeVar grad vs Dual",
            );
            assert_close(
                tv_grads[p_idx][i],
                d2_params[p_idx].d1[i],
                1e-11,
                "5pt TapeVar grad vs Dual2",
            );
            for j in 0..5 {
                assert_close(
                    tv_hesses[p_idx][i][j],
                    d2_params[p_idx].d2[i][j],
                    1e-8 * (1.0 + d2_params[p_idx].d2[i][j].abs()),
                    "5pt TapeVar hess vs Dual2",
                );
            }
        }
    }

    // Also test positive-RR, symmetric (RR = 0), short (1M), and long (3Y) smiles.
    for &(label, exp_t, atm, rr, bf, b) in &[
        ("positive_RR_1Y", 1.0, 0.125, 0.021, 0.006, 0.7),
        ("symmetric_RR0", 0.5, 0.110, 0.0, 0.004, 1.0),
        ("short_1M", 1.0 / 12.0, 0.085, -0.008, 0.0025, 0.5),
        ("long_3Y", 3.0, 0.165, -0.028, 0.011, 0.5),
    ] {
        let q = FxMarketSmileQuotes::three_point(atm, rr, bf);
        let c = try_calibrate_sabr_fx_smile(
            1.10,
            0.04,
            0.02,
            exp_t,
            b,
            SabrFxDeltaConvention::SpotUnadjusted,
            &q,
        )
        .unwrap();
        assert_close(c.fitted_quotes.atm_dns_vol, atm, 1e-11, label);
        assert_close(c.fitted_quotes.rr_25d, rr, 1e-11, label);
        assert_close(c.fitted_quotes.bf_25d, bf, 1e-11, label);
        // Verify try_implied_vol_and_strike_slope matches Dual<1> at ATM forward.
        let fwd = c.smile.forward();
        let (v0, slope) = c.smile.try_implied_vol_and_strike_slope(fwd).unwrap();
        let s_d1 = SabrFxDeltaSmileSection::try_new(
            Dual::<1>::from_value(1.10),
            Dual::from_value(0.04),
            Dual::from_value(0.02),
            Dual::from_value(exp_t),
            SabrFxSmileParams {
                alpha: Dual::from_value(c.smile.params.alpha),
                beta: Dual::from_value(b),
                rho: Dual::from_value(c.smile.params.rho),
                nu: Dual::from_value(c.smile.params.nu),
            },
            SabrFxDeltaConvention::SpotUnadjusted,
        )
        .unwrap();
        let vd = s_d1.try_implied_vol(Dual::variable(fwd, 0)).unwrap();
        assert_close(v0, vd.val, 1e-14, "slope vol");
        assert_close(slope, vd.d[0], 1e-13, "slope dsig/dk");
    }
}

#[test]
fn sticky_strike_vs_sticky_delta_jacobian_and_option_vega_report() {
    let spot = 1.24_f64;
    let r_dom = 0.048_f64;
    let r_for = 0.031_f64;
    let expiry = 1.0_f64;
    let mkt = FxMarketSmileQuotes::three_point(0.132, -0.018, 0.0055);

    for conv in ALL_CONVENTIONS {
        for &beta in &[0.5_f64, 1.0] {
            let cal =
                try_calibrate_sabr_fx_smile(spot, r_dom, r_for, expiry, beta, conv, &mkt).unwrap();
            let smile = cal.smile;
            let jac = smile.try_quote_jacobian().unwrap();

            // 1. J * J^{-1} == I and J^{-1} * J == I to < 1e-13.
            for i in 0..3 {
                for j in 0..3 {
                    let mut prod1 = 0.0;
                    let mut prod2 = 0.0;
                    for k in 0..3 {
                        prod1 += jac.dquote_dparam[i][k] * jac.dparam_dquote[k][j];
                        prod2 += jac.dparam_dquote[i][k] * jac.dquote_dparam[k][j];
                    }
                    let id = if i == j { 1.0 } else { 0.0 };
                    assert_close(prod1, id, 1e-13, "J * J^-1");
                    assert_close(prod2, id, 1e-13, "J^-1 * J");
                }
            }

            // 2. dquote_dparam matches direct Dual<3> differentiation of try_implied_market_quotes.
            let p_d3 = SabrFxSmileParams::try_new(
                Dual::<3>::variable(smile.params.alpha, 0),
                Dual::from_value(beta),
                Dual::variable(smile.params.rho, 1),
                Dual::variable(smile.params.nu, 2),
            )
            .unwrap();
            let s_d3 = SabrFxDeltaSmileSection::try_new(
                Dual::from_value(spot),
                Dual::from_value(r_dom),
                Dual::from_value(r_for),
                Dual::from_value(expiry),
                p_d3,
                conv,
            )
            .unwrap();
            let q_d3 = s_d3.try_implied_market_quotes(false).unwrap();
            let rows_d3 = [q_d3.atm_dns_vol.d, q_d3.rr_25d.d, q_d3.bf_25d.d];
            for i in 0..3 {
                for j in 0..3 {
                    assert_close(
                        jac.dquote_dparam[i][j],
                        rows_d3[i][j],
                        1e-13,
                        &format!("{conv:?} beta={beta} J[{i}][{j}] vs Dual<3>"),
                    );
                }
            }

            // 3. Sticky-delta vol weights at exact 25P & 25C pillars must be [1, ±0.5, 1]!
            let [k25p, k_atm, k25c] = jac.pillar_strikes;
            let rep_25p = smile
                .try_option_vega_report(k25p, FxOptionSide::Put)
                .unwrap();
            let rep_25c = smile
                .try_option_vega_report(k25c, FxOptionSide::Call)
                .unwrap();
            assert_close(
                rep_25p.sticky_delta_vol_weights[0],
                1.0,
                1e-12,
                "25P SD w_atm",
            );
            assert_close(
                rep_25p.sticky_delta_vol_weights[1],
                -0.5,
                1e-12,
                "25P SD w_rr",
            );
            assert_close(
                rep_25p.sticky_delta_vol_weights[2],
                1.0,
                1e-12,
                "25P SD w_bf",
            );
            assert_close(
                rep_25c.sticky_delta_vol_weights[0],
                1.0,
                1e-12,
                "25C SD w_atm",
            );
            assert_close(
                rep_25c.sticky_delta_vol_weights[1],
                0.5,
                1e-12,
                "25C SD w_rr",
            );
            assert_close(
                rep_25c.sticky_delta_vol_weights[2],
                1.0,
                1e-12,
                "25C SD w_bf",
            );
            if !conv.is_premium_adjusted() {
                let rep_atm = smile
                    .try_option_vega_report(k_atm, FxOptionSide::Call)
                    .unwrap();
                assert_close(
                    rep_atm.sticky_delta_vol_weights[0],
                    1.0,
                    1e-12,
                    "ATM SD w_atm",
                );
                assert_close(
                    rep_atm.sticky_delta_vol_weights[1],
                    0.0,
                    1e-12,
                    "ATM SD w_rr",
                );
                assert_close(
                    rep_atm.sticky_delta_vol_weights[2],
                    0.0,
                    1e-12,
                    "ATM SD w_bf",
                );
            }

            // 4. Off-pillar fixed strike K: sticky_strike_quote_vega & sticky_delta_delta
            // match exact Dual<4> AD through try_calibrate_sabr_fx_smile + try_option_price(K)!
            let k_test = 1.31_f64;
            let rep = smile
                .try_option_vega_report(k_test, FxOptionSide::Call)
                .unwrap();

            let u: [Dual<4>; 4] = [
                Dual::variable(mkt.atm_dns_vol, 0),
                Dual::variable(mkt.rr_25d, 1),
                Dual::variable(mkt.bf_25d, 2),
                Dual::variable(spot, 3),
            ];
            let cal_ad = try_calibrate_sabr_fx_smile(
                u[3],
                Dual::from_value(r_dom),
                Dual::from_value(r_for),
                Dual::from_value(expiry),
                Dual::from_value(beta),
                conv,
                &FxMarketSmileQuotes::three_point(u[0], u[1], u[2]),
            )
            .unwrap();
            let px_ad = cal_ad
                .smile
                .try_option_price(Dual::from_value(k_test), FxOptionSide::Call)
                .unwrap();

            for q_idx in 0..3 {
                assert_close(
                    rep.sticky_strike_quote_vega[q_idx],
                    px_ad.d[q_idx],
                    1e-12,
                    &format!("{conv:?} beta={beta} SS quote_vega[{q_idx}] vs Dual IFT"),
                );
            }
            assert_close(
                rep.sticky_delta_delta,
                px_ad.d[3],
                1e-12,
                &format!("{conv:?} beta={beta} sticky_delta_delta vs spot-recal Dual"),
            );
            if beta == 1.0 {
                // Textbook theorem: beta = 1 SABR is purely sticky-delta!
                assert_close(
                    rep.sticky_delta_delta,
                    rep.sticky_sabr_delta,
                    1e-13,
                    "beta=1 sticky_delta == sticky_sabr",
                );
            } else {
                // For beta = 0.5, backbone moves with spot so sticky-delta != sticky-SABR!
                assert!(
                    (rep.sticky_delta_delta - rep.sticky_sabr_delta).abs() > 1e-4,
                    "beta=0.5 sticky_delta should differ from sticky_sabr"
                );
            }
        }
    }
}

#[test]
fn arena_tape_rollback_on_error_invariance() {
    let guard = TapeScope::guard();
    let spot = TapeScope::with_active(|t| t.input(1.12));
    let r_dom = TapeScope::with_active(|t| t.input(0.04));
    let r_for = TapeScope::with_active(|t| t.input(0.02));
    let expiry = TapeScope::with_active(|t| t.input(1.0));
    let alpha = TapeScope::with_active(|t| t.input(0.14));
    let beta = TapeScope::with_active(|t| t.input(0.5));
    let rho = TapeScope::with_active(|t| t.input(-0.3));
    let nu = TapeScope::with_active(|t| t.input(0.7));
    let valid_params = SabrFxSmileParams::try_new(alpha, beta, rho, nu).unwrap();
    let valid_smile = SabrFxDeltaSmileSection::try_new(
        spot,
        r_dom,
        r_for,
        expiry,
        valid_params,
        SabrFxDeltaConvention::SpotPremiumAdjusted,
    )
    .unwrap();
    let baseline_len = TapeScope::with_active(|t| t.len());

    // 1. Invalid SABR params.
    let bad_alpha = TapeScope::with_active(|t| t.input(-0.05));
    let bad_rho = TapeScope::with_active(|t| t.input(1.0));
    let bad_nu = TapeScope::with_active(|t| t.input(-0.1));
    let len_after_inputs = TapeScope::with_active(|t| t.len());
    assert!(len_after_inputs >= baseline_len);

    assert!(matches!(
        SabrFxSmileParams::try_new(bad_alpha, beta, rho, nu),
        Err(SabrFxSmileError::InvalidParams(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_after_inputs);

    assert!(matches!(
        SabrFxSmileParams::try_new(alpha, beta, bad_rho, nu),
        Err(SabrFxSmileError::InvalidParams(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_after_inputs);

    assert!(matches!(
        SabrFxSmileParams::try_new(alpha, beta, rho, bad_nu),
        Err(SabrFxSmileError::InvalidParams(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_after_inputs);

    // 2. Unattainable premium-adjusted call delta (above peak).
    assert!(matches!(
        valid_smile.try_strike_from_delta(FxOptionSide::Call, TapeVar::from_f64(0.95)),
        Err(SabrFxSmileError::DeltaSolverFailed(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_after_inputs);

    // 3. Singular 3x3 Jacobian when nu = 0 (rho unidentifiable).
    let zero_nu_params =
        SabrFxSmileParams::try_new(alpha, beta, rho, TapeVar::from_f64(0.0)).unwrap();
    let zero_nu_smile = SabrFxDeltaSmileSection::try_new(
        spot,
        r_dom,
        r_for,
        expiry,
        zero_nu_params,
        SabrFxDeltaConvention::ForwardUnadjusted,
    )
    .unwrap();
    let len_before_jac = TapeScope::with_active(|t| t.len());
    assert!(matches!(
        zero_nu_smile.try_quote_jacobian(),
        Err(SabrFxSmileError::SingularJacobian(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before_jac);

    // 4. Invalid quotes (negative implied 25D wing vol) in calibration.
    let bad_quotes = FxMarketSmileQuotes::three_point(
        TapeVar::from_f64(0.10),
        TapeVar::from_f64(0.30),
        TapeVar::from_f64(0.01),
    );
    assert!(matches!(
        try_calibrate_sabr_fx_smile(
            spot,
            r_dom,
            r_for,
            expiry,
            beta,
            SabrFxDeltaConvention::SpotUnadjusted,
            &bad_quotes,
        ),
        Err(SabrFxSmileError::InvalidQuotes(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before_jac);

    // 5. Partial 10D quotes (only rr_10d supplied) rejected with rollback.
    let partial_10d = FxMarketSmileQuotes {
        atm_dns_vol: TapeVar::from_f64(0.12),
        rr_25d: TapeVar::from_f64(-0.01),
        bf_25d: TapeVar::from_f64(0.004),
        rr_10d: Some(TapeVar::from_f64(-0.02)),
        bf_10d: None,
    };
    assert!(matches!(
        try_calibrate_sabr_fx_smile(
            spot,
            r_dom,
            r_for,
            expiry,
            beta,
            SabrFxDeltaConvention::SpotUnadjusted,
            &partial_10d,
        ),
        Err(SabrFxSmileError::InvalidQuotes(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before_jac);
    assert!(bad_quotes.validate().is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before_jac);

    let mut tape = guard.stop().unwrap();
    tape.clear();
}
