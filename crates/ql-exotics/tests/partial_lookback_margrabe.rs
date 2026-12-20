use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_exotics::{
    ContinuousPartialFixedLookbackSpec, ContinuousPartialFloatingLookbackSpec,
    DatedFixedLookbackOption, DatedFloatingLookbackOption, NonlinearVarianceError, OptionType,
    PartialLookbackMargrabeError, QdAmericanError, price_continuous_partial_fixed_lookback,
    price_continuous_partial_floating_lookback,
};
use ql_instruments::{DatedEquityMarket, EquityDiscountCurve, EquityVarianceCurve};
use ql_time::{Date, DayCounter};
use ql_vol::black_scholes_price;

fn assert_rel_close(got: f64, expected: f64, rel_tol: f64, abs_tol: f64, label: &str) {
    let diff = (got - expected).abs();
    let tol = abs_tol + rel_tol * expected.abs();
    assert!(
        diff <= tol,
        "{label}: got={got:.12e}, expected={expected:.12e}, diff={diff:.3e}, tol={tol:.3e}"
    );
}

#[test]
fn low_vol_partial_fixed_lookback_dual2_rate_and_div_smooth_across_cutoff() {
    let vol = 0.01_f64;
    let q0 = 0.02_f64;
    let expiry = 1.0_f64;
    let t1 = 0.25_f64;
    let x_grid = [
        -0.0251, -0.0249, -0.002, -0.00101, -0.00099, 0.0, 0.00099, 0.00101, 0.002, 0.0249, 0.0251,
    ];
    let cases = [
        ("itm_call", OptionType::Call, 120.0, 100.0),
        ("atm_call", OptionType::Call, 100.0, 100.0),
        ("atm_put", OptionType::Put, 100.0, 100.0),
        ("itm_put", OptionType::Put, 85.0, 100.0),
    ];

    for (label, option_type, spot, strike) in cases {
        let mut prev_d2r = None::<(f64, f64)>;
        let mut prev_d2q = None::<(f64, f64)>;
        for &x in &x_grid {
            let r0 = q0 + 0.5 * vol * vol * x;
            let eval_f64 = |r: f64, q: f64| {
                price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
                    option_type,
                    spot,
                    strike,
                    lookback_start: t1,
                    expiry,
                    rate: r,
                    div_yield: q,
                    vol,
                })
                .unwrap()
            };

            let px_d =
                price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
                    option_type,
                    spot: Dual::<2>::from_value(spot),
                    strike: Dual::<2>::from_value(strike),
                    lookback_start: Dual::<2>::from_value(t1),
                    expiry: Dual::<2>::from_value(expiry),
                    rate: Dual::<2>::variable(r0, 0),
                    div_yield: Dual::<2>::variable(q0, 1),
                    vol: Dual::<2>::from_value(vol),
                })
                .unwrap();

            let px_d2 =
                price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
                    option_type,
                    spot: Dual2::<2>::from_value(spot),
                    strike: Dual2::<2>::from_value(strike),
                    lookback_start: Dual2::<2>::from_value(t1),
                    expiry: Dual2::<2>::from_value(expiry),
                    rate: Dual2::<2>::variable(r0, 0),
                    div_yield: Dual2::<2>::variable(q0, 1),
                    vol: Dual2::<2>::from_value(vol),
                })
                .unwrap();

            let _guard = TapeScope::guard();
            let (r_tv, q_tv) = TapeScope::with_active(|t| (t.variable(r0), t.variable(q0)));
            let px_tv =
                price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
                    option_type,
                    spot: TapeVar::from_f64(spot),
                    strike: TapeVar::from_f64(strike),
                    lookback_start: TapeVar::from_f64(t1),
                    expiry: TapeVar::from_f64(expiry),
                    rate: r_tv,
                    div_yield: q_tv,
                    vol: TapeVar::from_f64(vol),
                })
                .unwrap();
            let grad = TapeScope::gradient_from(px_tv);

            let h = 2e-5;
            let v0 = eval_f64(r0, q0);
            let fd_dr = (eval_f64(r0 + h, q0) - eval_f64(r0 - h, q0)) / (2.0 * h);
            let fd_dq = (eval_f64(r0, q0 + h) - eval_f64(r0, q0 - h)) / (2.0 * h);
            let fd_d2r = (eval_f64(r0 + h, q0) - 2.0 * v0 + eval_f64(r0 - h, q0)) / (h * h);
            let fd_d2q = (eval_f64(r0, q0 + h) - 2.0 * v0 + eval_f64(r0, q0 - h)) / (h * h);

            assert_rel_close(px_d.val, v0, 1e-11, 1e-11, &format!("{label} x={x} val"));
            assert_rel_close(
                px_d.d[0],
                fd_dr,
                1e-5,
                1e-5,
                &format!("{label} x={x} dV/dr"),
            );
            assert_rel_close(
                px_d.d[1],
                fd_dq,
                1e-5,
                1e-5,
                &format!("{label} x={x} dV/dq"),
            );
            let tv_tol = if x.abs() < 2.5e-2 { 1e-11 } else { 1e-7 };
            assert_rel_close(
                grad.get(r_tv.idx as usize),
                px_d.d[0],
                tv_tol,
                tv_tol,
                &format!("{label} x={x} TapeVar dV/dr"),
            );
            assert_rel_close(
                grad.get(q_tv.idx as usize),
                px_d.d[1],
                tv_tol,
                tv_tol,
                &format!("{label} x={x} TapeVar dV/dq"),
            );
            assert_rel_close(
                px_d2.d1[0],
                px_d.d[0],
                1e-12,
                1e-12,
                &format!("{label} x={x} Dual2 d1[r]"),
            );
            assert_rel_close(
                px_d2.d1[1],
                px_d.d[1],
                1e-12,
                1e-12,
                &format!("{label} x={x} Dual2 d1[q]"),
            );
            assert_rel_close(
                px_d2.d2[0][0],
                fd_d2r,
                1e-3,
                1e-2,
                &format!("{label} x={x} d2V/dr2"),
            );
            assert_rel_close(
                px_d2.d2[1][1],
                fd_d2q,
                1e-3,
                1e-2,
                &format!("{label} x={x} d2V/dq2"),
            );

            if let Some((x_prev, d2r_prev)) = prev_d2r
                && (x - x_prev).abs() < 5e-4
            {
                assert_rel_close(
                    px_d2.d2[0][0],
                    d2r_prev,
                    1e-3,
                    1e-2,
                    &format!("{label} jump d2V/dr2 {x_prev}->{x}"),
                );
            }
            if let Some((x_prev, d2q_prev)) = prev_d2q
                && (x - x_prev).abs() < 5e-4
            {
                assert_rel_close(
                    px_d2.d2[1][1],
                    d2q_prev,
                    1e-3,
                    1e-2,
                    &format!("{label} jump d2V/dq2 {x_prev}->{x}"),
                );
            }
            prev_d2r = Some((x, px_d2.d2[0][0]));
            prev_d2q = Some((x, px_d2.d2[1][1]));
        }
    }
}

#[test]
fn low_vol_partial_floating_lookback_dual2_rate_and_div_smooth_across_cutoff() {
    let vol = 0.01_f64;
    let q0 = 0.02_f64;
    let expiry = 1.0_f64;
    let x_grid = [
        -0.0251, -0.0249, -0.002, -0.00101, -0.00099, 0.0, 0.00099, 0.00101, 0.002, 0.0249, 0.0251,
    ];
    let cases = [
        ("partial_call", OptionType::Call, 100.0, 100.0, 1.0, 0.75),
        (
            "partial_call_frac",
            OptionType::Call,
            100.0,
            99.5,
            1.01,
            0.5,
        ),
        ("partial_put", OptionType::Put, 100.0, 100.0, 1.0, 0.75),
        ("full_call_frac", OptionType::Call, 100.0, 99.5, 1.01, 1.0),
        ("full_put_frac", OptionType::Put, 100.0, 100.5, 0.99, 1.0),
    ];

    for (label, option_type, spot, minmax, lambda, t1) in cases {
        let mut prev_d2r = None::<(f64, f64)>;
        let mut prev_d2q = None::<(f64, f64)>;
        for &x in &x_grid {
            let r0 = q0 + 0.5 * vol * vol * x;
            let eval_f64 = |r: f64, q: f64| {
                price_continuous_partial_floating_lookback(&ContinuousPartialFloatingLookbackSpec {
                    option_type,
                    spot,
                    minmax,
                    lambda,
                    lookback_end: t1,
                    expiry,
                    rate: r,
                    div_yield: q,
                    vol,
                })
                .unwrap()
            };

            let px_d = price_continuous_partial_floating_lookback(
                &ContinuousPartialFloatingLookbackSpec {
                    option_type,
                    spot: Dual::<2>::from_value(spot),
                    minmax: Dual::<2>::from_value(minmax),
                    lambda: Dual::<2>::from_value(lambda),
                    lookback_end: Dual::<2>::from_value(t1),
                    expiry: Dual::<2>::from_value(expiry),
                    rate: Dual::<2>::variable(r0, 0),
                    div_yield: Dual::<2>::variable(q0, 1),
                    vol: Dual::<2>::from_value(vol),
                },
            )
            .unwrap();

            let px_d2 = price_continuous_partial_floating_lookback(
                &ContinuousPartialFloatingLookbackSpec {
                    option_type,
                    spot: Dual2::<2>::from_value(spot),
                    minmax: Dual2::<2>::from_value(minmax),
                    lambda: Dual2::<2>::from_value(lambda),
                    lookback_end: Dual2::<2>::from_value(t1),
                    expiry: Dual2::<2>::from_value(expiry),
                    rate: Dual2::<2>::variable(r0, 0),
                    div_yield: Dual2::<2>::variable(q0, 1),
                    vol: Dual2::<2>::from_value(vol),
                },
            )
            .unwrap();

            let _guard = TapeScope::guard();
            let (r_tv, q_tv) = TapeScope::with_active(|t| (t.variable(r0), t.variable(q0)));
            let px_tv = price_continuous_partial_floating_lookback(
                &ContinuousPartialFloatingLookbackSpec {
                    option_type,
                    spot: TapeVar::from_f64(spot),
                    minmax: TapeVar::from_f64(minmax),
                    lambda: TapeVar::from_f64(lambda),
                    lookback_end: TapeVar::from_f64(t1),
                    expiry: TapeVar::from_f64(expiry),
                    rate: r_tv,
                    div_yield: q_tv,
                    vol: TapeVar::from_f64(vol),
                },
            )
            .unwrap();
            let grad = TapeScope::gradient_from(px_tv);

            let h = 2e-5;
            let v0 = eval_f64(r0, q0);
            let fd_dr = (eval_f64(r0 + h, q0) - eval_f64(r0 - h, q0)) / (2.0 * h);
            let fd_dq = (eval_f64(r0, q0 + h) - eval_f64(r0, q0 - h)) / (2.0 * h);
            let fd_d2r = (eval_f64(r0 + h, q0) - 2.0 * v0 + eval_f64(r0 - h, q0)) / (h * h);
            let fd_d2q = (eval_f64(r0, q0 + h) - 2.0 * v0 + eval_f64(r0, q0 - h)) / (h * h);

            assert_rel_close(px_d.val, v0, 1e-11, 1e-11, &format!("{label} x={x} val"));
            assert_rel_close(
                px_d.d[0],
                fd_dr,
                1e-5,
                1e-5,
                &format!("{label} x={x} dV/dr"),
            );
            assert_rel_close(
                px_d.d[1],
                fd_dq,
                1e-5,
                1e-5,
                &format!("{label} x={x} dV/dq"),
            );
            let tv_tol = if x.abs() < 2.5e-2 { 1e-11 } else { 1e-7 };
            assert_rel_close(
                grad.get(r_tv.idx as usize),
                px_d.d[0],
                tv_tol,
                tv_tol,
                &format!("{label} x={x} TapeVar dV/dr"),
            );
            assert_rel_close(
                grad.get(q_tv.idx as usize),
                px_d.d[1],
                tv_tol,
                tv_tol,
                &format!("{label} x={x} TapeVar dV/dq"),
            );
            assert_rel_close(
                px_d2.d1[0],
                px_d.d[0],
                1e-12,
                1e-12,
                &format!("{label} x={x} Dual2 d1[r]"),
            );
            assert_rel_close(
                px_d2.d1[1],
                px_d.d[1],
                1e-12,
                1e-12,
                &format!("{label} x={x} Dual2 d1[q]"),
            );
            assert_rel_close(
                px_d2.d2[0][0],
                fd_d2r,
                1e-3,
                1e-2,
                &format!("{label} x={x} d2V/dr2"),
            );
            assert_rel_close(
                px_d2.d2[1][1],
                fd_d2q,
                1e-3,
                1e-2,
                &format!("{label} x={x} d2V/dq2"),
            );

            if let Some((x_prev, d2r_prev)) = prev_d2r
                && (x - x_prev).abs() < 5e-4
            {
                assert_rel_close(
                    px_d2.d2[0][0],
                    d2r_prev,
                    1e-3,
                    1e-2,
                    &format!("{label} jump d2V/dr2 {x_prev}->{x}"),
                );
            }
            if let Some((x_prev, d2q_prev)) = prev_d2q
                && (x - x_prev).abs() < 5e-4
            {
                assert_rel_close(
                    px_d2.d2[1][1],
                    d2q_prev,
                    1e-3,
                    1e-2,
                    &format!("{label} jump d2V/dq2 {x_prev}->{x}"),
                );
            }
            prev_d2r = Some((x, px_d2.d2[0][0]));
            prev_d2q = Some((x, px_d2.d2[1][1]));
        }
    }
}

#[test]
fn moderate_and_high_vol_partial_lookbacks_smooth_across_taylor_cutoff() {
    let q0 = 0.03_f64;
    for &(vol, expiry, t1) in &[(0.20, 1.0, 0.35), (0.80, 2.0, 0.60), (2.0, 5.0, 1.5)] {
        for &x_pair in &[(-0.0251, -0.0249), (0.0249, 0.0251)] {
            let (x_lo, x_hi) = x_pair;
            let eval_fx = |x: f64| {
                let r = q0 + 0.5 * vol * vol * x;
                price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
                    option_type: OptionType::Call,
                    spot: Dual2::<2>::from_value(100.0),
                    strike: Dual2::<2>::from_value(95.0),
                    lookback_start: Dual2::<2>::from_value(t1),
                    expiry: Dual2::<2>::from_value(expiry),
                    rate: Dual2::<2>::variable(r, 0),
                    div_yield: Dual2::<2>::variable(q0, 1),
                    vol: Dual2::<2>::from_value(vol),
                })
                .unwrap()
            };
            let fx_lo = eval_fx(x_lo);
            let fx_hi = eval_fx(x_hi);
            let dr = 0.5 * vol * vol * (x_hi - x_lo);
            assert_rel_close(
                fx_hi.val - fx_lo.val,
                0.5 * (fx_lo.d1[0] + fx_hi.d1[0]) * dr,
                1e-5,
                1e-10,
                &format!("fixed vol={vol} x={x_lo}->{x_hi} val continuity"),
            );
            assert_rel_close(
                fx_hi.d2[0][0],
                fx_lo.d2[0][0],
                2e-2,
                1e-2,
                &format!("fixed vol={vol} x={x_lo}->{x_hi} d2V/dr2 continuity"),
            );

            let eval_fl = |x: f64| {
                let r = q0 + 0.5 * vol * vol * x;
                price_continuous_partial_floating_lookback(&ContinuousPartialFloatingLookbackSpec {
                    option_type: OptionType::Put,
                    spot: Dual2::<2>::from_value(100.0),
                    minmax: Dual2::<2>::from_value(105.0),
                    lambda: Dual2::<2>::from_value(0.95),
                    lookback_end: Dual2::<2>::from_value(t1),
                    expiry: Dual2::<2>::from_value(expiry),
                    rate: Dual2::<2>::variable(r, 0),
                    div_yield: Dual2::<2>::variable(q0, 1),
                    vol: Dual2::<2>::from_value(vol),
                })
                .unwrap()
            };
            let fl_lo = eval_fl(x_lo);
            let fl_hi = eval_fl(x_hi);
            assert_rel_close(
                fl_hi.val - fl_lo.val,
                0.5 * (fl_lo.d1[0] + fl_hi.d1[0]) * dr,
                1e-5,
                1e-10,
                &format!("floating vol={vol} x={x_lo}->{x_hi} val continuity"),
            );
            assert_rel_close(
                fl_hi.d2[0][0],
                fl_lo.d2[0][0],
                2e-2,
                1e-2,
                &format!("floating vol={vol} x={x_lo}->{x_hi} d2V/dr2 continuity"),
            );
        }
    }
}

#[test]
fn zero_strike_partial_fixed_lookback_call_ad_and_scale_homogeneity() {
    let spot = 100.0_f64;
    let expiry = 1.0_f64;
    let vol = 0.20_f64;

    // Verify all three window regimes (t1 == 0, 0 < t1 < T, t1 == T) at both r != q and r == q.
    for &(carry_label, r, q) in &[("pos_carry", 0.05, 0.02), ("zero_carry", 0.04, 0.04)] {
        let expected_dk = -(-r * expiry).exp();
        let expected_d2kr = expiry * (-r * expiry).exp();
        let expected_d2kt = r * (-r * expiry).exp();

        for &(win_label, t1) in &[("t1=0", 0.0), ("partial", 0.25), ("t1=T", expiry)] {
            let label = format!("{carry_label}/{win_label}");
            let px_0 =
                price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
                    option_type: OptionType::Call,
                    spot,
                    strike: 0.0,
                    lookback_start: t1,
                    expiry,
                    rate: r,
                    div_yield: q,
                    vol,
                })
                .unwrap();

            // Right-sided strike finite difference at K = 0+
            let dk_step = 1e-4;
            let px_dk =
                price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
                    option_type: OptionType::Call,
                    spot,
                    strike: dk_step,
                    lookback_start: t1,
                    expiry,
                    rate: r,
                    div_yield: q,
                    vol,
                })
                .unwrap();
            let fd_dk = (px_dk - px_0) / dk_step;
            assert_rel_close(
                fd_dk,
                expected_dk,
                1e-9,
                1e-9,
                &format!("{label} right FD dV/dK"),
            );

            // Dual: (strike, rate, expiry, spot)
            let px_d =
                price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
                    option_type: OptionType::Call,
                    spot: Dual::<4>::variable(spot, 3),
                    strike: Dual::<4>::variable(0.0, 0),
                    lookback_start: Dual::<4>::from_value(t1),
                    expiry: Dual::<4>::variable(expiry, 2),
                    rate: Dual::<4>::variable(r, 1),
                    div_yield: Dual::<4>::from_value(q),
                    vol: Dual::<4>::from_value(vol),
                })
                .unwrap();
            assert_rel_close(px_d.val, px_0, 1e-14, 1e-14, &format!("{label} Dual val"));
            assert_rel_close(
                px_d.d[0],
                expected_dk,
                1e-14,
                1e-14,
                &format!("{label} Dual dV/dK"),
            );
            assert_rel_close(
                px_d.d[3],
                px_0 / spot,
                1e-13,
                1e-13,
                &format!("{label} Dual Euler dV/dS"),
            );

            // Dual2: (strike, rate, expiry, spot)
            let px_d2 =
                price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
                    option_type: OptionType::Call,
                    spot: Dual2::<4>::variable(spot, 3),
                    strike: Dual2::<4>::variable(0.0, 0),
                    lookback_start: Dual2::<4>::from_value(t1),
                    expiry: Dual2::<4>::variable(expiry, 2),
                    rate: Dual2::<4>::variable(r, 1),
                    div_yield: Dual2::<4>::from_value(q),
                    vol: Dual2::<4>::from_value(vol),
                })
                .unwrap();
            assert_rel_close(
                px_d2.d1[0],
                expected_dk,
                1e-14,
                1e-14,
                &format!("{label} Dual2 dV/dK"),
            );
            assert_rel_close(
                px_d2.d2[0][0],
                0.0,
                0.0,
                1e-15,
                &format!("{label} Dual2 d2V/dK2"),
            );
            assert_rel_close(
                px_d2.d2[0][1],
                expected_d2kr,
                1e-14,
                1e-14,
                &format!("{label} Dual2 d2V/dKdr"),
            );
            assert_rel_close(
                px_d2.d2[1][0],
                expected_d2kr,
                1e-14,
                1e-14,
                &format!("{label} Dual2 d2V/drdK"),
            );
            assert_rel_close(
                px_d2.d2[0][2],
                expected_d2kt,
                1e-14,
                1e-14,
                &format!("{label} Dual2 d2V/dKdT"),
            );
            assert_rel_close(
                px_d2.d2[3][3],
                0.0,
                0.0,
                1e-13,
                &format!("{label} Dual2 d2V/dS2"),
            );

            // TapeVar reverse-mode AAD
            let _guard = TapeScope::guard();
            let (k_tv, r_tv, s_tv) =
                TapeScope::with_active(|t| (t.variable(0.0), t.variable(r), t.variable(spot)));
            let px_tv =
                price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
                    option_type: OptionType::Call,
                    spot: s_tv,
                    strike: k_tv,
                    lookback_start: TapeVar::from_f64(t1),
                    expiry: TapeVar::from_f64(expiry),
                    rate: r_tv,
                    div_yield: TapeVar::from_f64(q),
                    vol: TapeVar::from_f64(vol),
                })
                .unwrap();
            let grad = TapeScope::gradient_from(px_tv);
            assert_rel_close(
                px_tv.val(),
                px_0,
                1e-14,
                1e-14,
                &format!("{label} TapeVar val"),
            );
            assert_rel_close(
                grad.get(k_tv.idx as usize),
                expected_dk,
                1e-14,
                1e-14,
                &format!("{label} TapeVar dV/dK"),
            );
            assert_rel_close(
                grad.get(r_tv.idx as usize),
                px_d.d[1],
                1e-13,
                1e-13,
                &format!("{label} TapeVar dV/dr"),
            );
            assert_rel_close(
                grad.get(s_tv.idx as usize),
                px_0 / spot,
                1e-13,
                1e-13,
                &format!("{label} TapeVar dV/dS"),
            );

            // Exact scale homogeneity down to tiny spots (1e-50 and 1e-200) in f64 & Dual2
            for &tiny_spot in &[1e-50_f64, 1e-200_f64] {
                let px_tiny =
                    price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
                        option_type: OptionType::Call,
                        spot: tiny_spot,
                        strike: 0.0,
                        lookback_start: t1,
                        expiry,
                        rate: r,
                        div_yield: q,
                        vol,
                    })
                    .unwrap();
                let scale = tiny_spot / spot;
                assert_rel_close(
                    px_tiny,
                    px_0 * scale,
                    1e-14,
                    0.0,
                    &format!("{label} tiny spot {tiny_spot:e} scale homogeneity"),
                );

                let px_tiny_d2 =
                    price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
                        option_type: OptionType::Call,
                        spot: Dual2::<2>::variable(tiny_spot, 1),
                        strike: Dual2::<2>::variable(0.0, 0),
                        lookback_start: Dual2::<2>::from_value(t1),
                        expiry: Dual2::<2>::from_value(expiry),
                        rate: Dual2::<2>::from_value(r),
                        div_yield: Dual2::<2>::from_value(q),
                        vol: Dual2::<2>::from_value(vol),
                    })
                    .unwrap();
                assert!(
                    px_tiny_d2.all_lanes_finite(),
                    "{label} tiny spot {tiny_spot:e} Dual2 NaN"
                );
                assert_rel_close(
                    px_tiny_d2.d1[0],
                    expected_dk,
                    1e-14,
                    1e-14,
                    &format!("{label} tiny spot {tiny_spot:e} Dual2 dV/dK"),
                );
                assert_rel_close(
                    px_tiny_d2.d1[1],
                    px_0 / spot,
                    1e-13,
                    1e-13,
                    &format!("{label} tiny spot {tiny_spot:e} Dual2 dV/dS"),
                );
            }
        }
    }
}

#[test]
fn legacy_unsupported_error_variants_have_truthful_messages() {
    let qd_msg = QdAmericanError::UnsupportedDoubleBoundary.to_string();
    assert!(qd_msg.contains("legacy") && qd_msg.contains("QD-FP"));
    assert!(!qd_msg.contains("not supported"));

    let plm_msg = PartialLookbackMargrabeError::UnsupportedDoubleBoundary.to_string();
    assert!(plm_msg.contains("legacy") && plm_msg.contains("QD-FP"));
    assert!(!plm_msg.contains("not supported"));

    let nv_msg = NonlinearVarianceError::UnsupportedDynamics.to_string();
    assert!(nv_msg.contains("legacy") && nv_msg.contains("supported"));
    assert!(!nv_msg.contains("do not specify a supported"));
}

#[test]
fn deep_itm_partial_lookbacks_avoid_exp_overflow_and_preserve_european_bounds() {
    // Deep-ITM fixed puts at low vol (large positive -x * ln(S/K) > 709).
    for &spot in &[30.0_f64, 31.0, 35.0] {
        let strike = 100.0;
        let t1 = 0.25;
        let expiry = 1.0;
        let r = 0.05;
        let q = 0.02;
        let vol = 0.01;
        let euro_lb = black_scholes_price(spot, strike, vol, expiry, r, q, false);

        let eval = |s: f64, rv: f64| {
            price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
                option_type: OptionType::Put,
                spot: s,
                strike,
                lookback_start: t1,
                expiry,
                rate: rv,
                div_yield: q,
                vol,
            })
            .unwrap()
        };
        let px = eval(spot, r);
        assert!(
            px + 1e-12 >= euro_lb,
            "fixed put spot={spot}: price={px} < euro_lb={euro_lb}"
        );

        let px_d = price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
            option_type: OptionType::Put,
            spot: Dual::<2>::variable(spot, 0),
            strike: Dual::<2>::from_value(strike),
            lookback_start: Dual::<2>::from_value(t1),
            expiry: Dual::<2>::from_value(expiry),
            rate: Dual::<2>::variable(r, 1),
            div_yield: Dual::<2>::from_value(q),
            vol: Dual::<2>::from_value(vol),
        })
        .unwrap();
        let px_d2 = price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
            option_type: OptionType::Put,
            spot: Dual2::<2>::variable(spot, 0),
            strike: Dual2::<2>::from_value(strike),
            lookback_start: Dual2::<2>::from_value(t1),
            expiry: Dual2::<2>::from_value(expiry),
            rate: Dual2::<2>::variable(r, 1),
            div_yield: Dual2::<2>::from_value(q),
            vol: Dual2::<2>::from_value(vol),
        })
        .unwrap();
        assert!(px_d.all_lanes_finite(), "fixed put spot={spot} Dual NaN");
        assert!(px_d2.all_lanes_finite(), "fixed put spot={spot} Dual2 NaN");

        let _guard = TapeScope::guard();
        let (s_tv, r_tv) = TapeScope::with_active(|t| (t.variable(spot), t.variable(r)));
        let px_tv = price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
            option_type: OptionType::Put,
            spot: s_tv,
            strike: TapeVar::from_f64(strike),
            lookback_start: TapeVar::from_f64(t1),
            expiry: TapeVar::from_f64(expiry),
            rate: r_tv,
            div_yield: TapeVar::from_f64(q),
            vol: TapeVar::from_f64(vol),
        })
        .unwrap();
        let grad = TapeScope::gradient_from(px_tv);

        let hs = 1e-4;
        let hr = 1e-5;
        let fd_ds = (eval(spot + hs, r) - eval(spot - hs, r)) / (2.0 * hs);
        let fd_dr = (eval(spot, r + hr) - eval(spot, r - hr)) / (2.0 * hr);
        let fd_d2r = (eval(spot, r + hr) - 2.0 * px + eval(spot, r - hr)) / (hr * hr);
        assert_rel_close(px_d.val, px, 1e-13, 1e-13, &format!("put spot={spot} val"));
        assert_rel_close(px_d.d[0], fd_ds, 1e-6, 1e-6, &format!("put spot={spot} dS"));
        assert_rel_close(px_d.d[1], fd_dr, 1e-6, 1e-6, &format!("put spot={spot} dr"));
        assert_rel_close(
            grad.get(s_tv.idx as usize),
            px_d.d[0],
            1e-12,
            1e-12,
            &format!("put spot={spot} TapeVar dS"),
        );
        assert_rel_close(
            grad.get(r_tv.idx as usize),
            px_d.d[1],
            1e-12,
            1e-12,
            &format!("put spot={spot} TapeVar dr"),
        );
        assert_rel_close(
            px_d2.d2[1][1],
            fd_d2r,
            1e-4,
            1e-4,
            &format!("put spot={spot} d2V/dr2"),
        );
    }

    // Fixed calls approaching strike -> 0+ at standard vol = 0.20 (plus low-vol deep-ITM call).
    let call_k0 = price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
        option_type: OptionType::Call,
        spot: Dual2::<2>::variable(100.0, 0),
        strike: Dual2::<2>::from_value(0.0),
        lookback_start: Dual2::<2>::from_value(0.25),
        expiry: Dual2::<2>::from_value(1.0),
        rate: Dual2::<2>::variable(0.02, 1),
        div_yield: Dual2::<2>::from_value(0.05),
        vol: Dual2::<2>::from_value(0.20),
    })
    .unwrap();
    for &strike in &[1e-100_f64, 1e-200, 1e-204] {
        let px_d2 = price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
            option_type: OptionType::Call,
            spot: Dual2::<2>::variable(100.0, 0),
            strike: Dual2::<2>::from_value(strike),
            lookback_start: Dual2::<2>::from_value(0.25),
            expiry: Dual2::<2>::from_value(1.0),
            rate: Dual2::<2>::variable(0.02, 1),
            div_yield: Dual2::<2>::from_value(0.05),
            vol: Dual2::<2>::from_value(0.20),
        })
        .unwrap();
        assert!(
            px_d2.all_lanes_finite(),
            "fixed call strike={strike:e} Dual2 NaN"
        );
        assert_rel_close(
            px_d2.val,
            call_k0.val,
            1e-13,
            1e-13,
            &format!("fixed call strike={strike:e} val"),
        );
        assert_rel_close(
            px_d2.d1[0],
            call_k0.d1[0],
            1e-13,
            1e-13,
            &format!("fixed call strike={strike:e} dS"),
        );
        assert_rel_close(
            px_d2.d1[1],
            call_k0.d1[1],
            1e-13,
            1e-13,
            &format!("fixed call strike={strike:e} dr"),
        );
        assert_rel_close(
            px_d2.d2[1][1],
            call_k0.d2[1][1],
            1e-12,
            1e-12,
            &format!("fixed call strike={strike:e} d2V/dr2"),
        );

        let _guard = TapeScope::guard();
        let (s_tv, r_tv) = TapeScope::with_active(|t| (t.variable(100.0), t.variable(0.02)));
        let px_tv = price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
            option_type: OptionType::Call,
            spot: s_tv,
            strike: TapeVar::from_f64(strike),
            lookback_start: TapeVar::from_f64(0.25),
            expiry: TapeVar::from_f64(1.0),
            rate: r_tv,
            div_yield: TapeVar::from_f64(0.05),
            vol: TapeVar::from_f64(0.20),
        })
        .unwrap();
        let grad = TapeScope::gradient_from(px_tv);
        assert_rel_close(
            grad.get(s_tv.idx as usize),
            call_k0.d1[0],
            1e-12,
            1e-12,
            &format!("fixed call strike={strike:e} TapeVar dS"),
        );
        assert_rel_close(
            grad.get(r_tv.idx as usize),
            call_k0.d1[1],
            1e-12,
            1e-12,
            &format!("fixed call strike={strike:e} TapeVar dr"),
        );
    }

    let low_vol_call =
        price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
            option_type: OptionType::Call,
            spot: Dual2::<1>::from_value(100.0),
            strike: Dual2::<1>::from_value(30.0),
            lookback_start: Dual2::<1>::from_value(0.25),
            expiry: Dual2::<1>::from_value(1.0),
            rate: Dual2::<1>::variable(0.02, 0),
            div_yield: Dual2::<1>::from_value(0.05),
            vol: Dual2::<1>::from_value(0.01),
        })
        .unwrap();
    let low_vol_call_lb = black_scholes_price(100.0, 30.0, 0.01, 1.0, 0.02, 0.05, true);
    assert!(low_vol_call.all_lanes_finite());
    assert!(low_vol_call.val + 1e-12 >= low_vol_call_lb);

    // Deep-ITM floating calls: full-period fractional (Site 2) and partial-window (Site 3),
    // plus large fractional multiplier lambda = 4.0 exercising x * ln(lambda) > 709.
    for &(label, lambda, t1, r, q) in &[
        ("full_frac", 1.01, 1.0, 0.02, 0.05),
        ("partial", 1.0, 0.75, 0.02, 0.05),
        ("full_large_lam", 4.0, 1.0, 0.05, 0.02),
        ("partial_large_lam", 4.0, 0.75, 0.05, 0.02),
    ] {
        for &minmax in &[30.0_f64, 31.0] {
            let spot = 100.0;
            let expiry = 1.0;
            let vol = 0.01;
            let euro_lb = black_scholes_price(spot, lambda * minmax, vol, expiry, r, q, true);

            let eval = |s: f64, rv: f64| {
                price_continuous_partial_floating_lookback(&ContinuousPartialFloatingLookbackSpec {
                    option_type: OptionType::Call,
                    spot: s,
                    minmax,
                    lambda,
                    lookback_end: t1,
                    expiry,
                    rate: rv,
                    div_yield: q,
                    vol,
                })
                .unwrap()
            };
            let px = eval(spot, r);
            assert!(
                px + 1e-12 >= euro_lb,
                "floating {label} minmax={minmax}: price={px} < euro_lb={euro_lb}"
            );

            let px_d2 = price_continuous_partial_floating_lookback(
                &ContinuousPartialFloatingLookbackSpec {
                    option_type: OptionType::Call,
                    spot: Dual2::<2>::variable(spot, 0),
                    minmax: Dual2::<2>::from_value(minmax),
                    lambda: Dual2::<2>::from_value(lambda),
                    lookback_end: Dual2::<2>::from_value(t1),
                    expiry: Dual2::<2>::from_value(expiry),
                    rate: Dual2::<2>::variable(r, 1),
                    div_yield: Dual2::<2>::from_value(q),
                    vol: Dual2::<2>::from_value(vol),
                },
            )
            .unwrap();
            assert!(
                px_d2.all_lanes_finite(),
                "floating {label} minmax={minmax} Dual2 NaN"
            );

            let _guard = TapeScope::guard();
            let (s_tv, r_tv) = TapeScope::with_active(|t| (t.variable(spot), t.variable(r)));
            let px_tv = price_continuous_partial_floating_lookback(
                &ContinuousPartialFloatingLookbackSpec {
                    option_type: OptionType::Call,
                    spot: s_tv,
                    minmax: TapeVar::from_f64(minmax),
                    lambda: TapeVar::from_f64(lambda),
                    lookback_end: TapeVar::from_f64(t1),
                    expiry: TapeVar::from_f64(expiry),
                    rate: r_tv,
                    div_yield: TapeVar::from_f64(q),
                    vol: TapeVar::from_f64(vol),
                },
            )
            .unwrap();
            let grad = TapeScope::gradient_from(px_tv);

            let hs = 1e-4;
            let hr = 1e-5;
            let fd_ds = (eval(spot + hs, r) - eval(spot - hs, r)) / (2.0 * hs);
            let fd_dr = (eval(spot, r + hr) - eval(spot, r - hr)) / (2.0 * hr);
            let fd_d2r = (eval(spot, r + hr) - 2.0 * px + eval(spot, r - hr)) / (hr * hr);
            assert_rel_close(
                px_d2.d1[0],
                fd_ds,
                1e-6,
                1e-6,
                &format!("floating {label} minmax={minmax} dS"),
            );
            assert_rel_close(
                px_d2.d1[1],
                fd_dr,
                1e-6,
                1e-6,
                &format!("floating {label} minmax={minmax} dr"),
            );
            assert_rel_close(
                grad.get(s_tv.idx as usize),
                px_d2.d1[0],
                1e-12,
                1e-12,
                &format!("floating {label} minmax={minmax} TapeVar dS"),
            );
            assert_rel_close(
                grad.get(r_tv.idx as usize),
                px_d2.d1[1],
                1e-12,
                1e-12,
                &format!("floating {label} minmax={minmax} TapeVar dr"),
            );
            assert_rel_close(
                px_d2.d2[1][1],
                fd_d2r,
                1e-4,
                1e-4,
                &format!("floating {label} minmax={minmax} d2V/dr2"),
            );
        }
    }

    // Active-tail overflow regime: -x * ln(S/K) > 709.78 (exp overflows to +inf and BVN CDF
    // underflows to 0.0 individually), yet their true product exp(-x * ls) * Phi_2 is non-negligible.
    {
        let spot = 86.07_f64;
        let strike = 100.0_f64;
        let t1 = 0.5_f64;
        let expiry = 1.0_f64;
        let r = 0.30_f64;
        let q = 0.0_f64;
        let vol = 0.01_f64;
        let euro_lb = black_scholes_price(spot, strike, vol, expiry, r, q, false);
        let eval = |s: f64, rv: f64, t1v: f64| {
            price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
                option_type: OptionType::Put,
                spot: s,
                strike,
                lookback_start: t1v,
                expiry,
                rate: rv,
                div_yield: q,
                vol,
            })
            .unwrap()
        };
        let px = eval(spot, r, t1);
        assert!(
            px > euro_lb + 1e-3,
            "active-tail fixed put should strictly exceed European lower bound: px={px}, euro={euro_lb}"
        );
        let px_d2 = price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
            option_type: OptionType::Put,
            spot: Dual2::<3>::variable(spot, 0),
            strike: Dual2::<3>::from_value(strike),
            lookback_start: Dual2::<3>::variable(t1, 2),
            expiry: Dual2::<3>::from_value(expiry),
            rate: Dual2::<3>::variable(r, 1),
            div_yield: Dual2::<3>::from_value(q),
            vol: Dual2::<3>::from_value(vol),
        })
        .unwrap();
        assert!(px_d2.all_lanes_finite(), "active-tail Dual2 non-finite");

        let hs = 1e-4;
        let hr = 1e-5;
        let ht = 1e-5;
        let fd_ds = (eval(spot + hs, r, t1) - eval(spot - hs, r, t1)) / (2.0 * hs);
        let fd_dr = (eval(spot, r + hr, t1) - eval(spot, r - hr, t1)) / (2.0 * hr);
        let fd_dt1 = (eval(spot, r, t1 + ht) - eval(spot, r, t1 - ht)) / (2.0 * ht);
        let fd_d2s = (eval(spot + hs, r, t1) - 2.0 * px + eval(spot - hs, r, t1)) / (hs * hs);
        let fd_d2r = (eval(spot, r + hr, t1) - 2.0 * px + eval(spot, r - hr, t1)) / (hr * hr);
        let fd_d2t1 = (eval(spot, r, t1 + ht) - 2.0 * px + eval(spot, r, t1 - ht)) / (ht * ht);

        assert_rel_close(px_d2.val, px, 1e-13, 1e-13, "active-tail val");
        assert_rel_close(px_d2.d1[0], fd_ds, 1e-6, 1e-6, "active-tail dS");
        assert_rel_close(px_d2.d1[1], fd_dr, 1e-6, 1e-6, "active-tail dr");
        assert_rel_close(px_d2.d1[2], fd_dt1, 1e-6, 1e-6, "active-tail dt1");
        assert_rel_close(px_d2.d2[0][0], fd_d2s, 1e-3, 1e-4, "active-tail d2S");
        assert_rel_close(px_d2.d2[1][1], fd_d2r, 1e-3, 1e-4, "active-tail d2r");
        assert_rel_close(px_d2.d2[2][2], fd_d2t1, 1e-3, 1e-4, "active-tail d2t1");

        let _guard = TapeScope::guard();
        let (s_tv, r_tv, t1_tv) =
            TapeScope::with_active(|t| (t.variable(spot), t.variable(r), t.variable(t1)));
        let px_tv = price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
            option_type: OptionType::Put,
            spot: s_tv,
            strike: TapeVar::from_f64(strike),
            lookback_start: t1_tv,
            expiry: TapeVar::from_f64(expiry),
            rate: r_tv,
            div_yield: TapeVar::from_f64(q),
            vol: TapeVar::from_f64(vol),
        })
        .unwrap();
        let grad = TapeScope::gradient_from(px_tv);
        assert_rel_close(
            grad.get(s_tv.idx as usize),
            px_d2.d1[0],
            1e-12,
            1e-12,
            "active-tail TapeVar dS",
        );
        assert_rel_close(
            grad.get(r_tv.idx as usize),
            px_d2.d1[1],
            1e-12,
            1e-12,
            "active-tail TapeVar dr",
        );
        assert_rel_close(
            grad.get(t1_tv.idx as usize),
            px_d2.d1[2],
            1e-12,
            1e-12,
            "active-tail TapeVar dt1",
        );
    }
}

#[test]
fn partial_floating_lookback_clamps_prior_extremum_consistently_with_spot() {
    let cases = [
        (
            "call_100_120",
            OptionType::Call,
            100.0,
            120.0,
            1.0,
            0.05,
            0.02,
            0.20,
        ),
        (
            "call_30_100",
            OptionType::Call,
            30.0,
            100.0,
            1.0,
            0.05,
            0.02,
            0.01,
        ),
        (
            "call_frac_100_120",
            OptionType::Call,
            100.0,
            120.0,
            1.05,
            0.05,
            0.02,
            0.20,
        ),
        (
            "put_300_100",
            OptionType::Put,
            300.0,
            100.0,
            1.0,
            0.02,
            0.05,
            0.01,
        ),
        (
            "put_frac_120_100",
            OptionType::Put,
            120.0,
            100.0,
            0.95,
            0.02,
            0.05,
            0.20,
        ),
    ];

    for (label, option_type, spot, minmax, lambda, r, q, vol) in cases {
        for &t1 in &[0.0_f64, 0.75, 1.0] {
            let clamped_d2 = price_continuous_partial_floating_lookback(
                &ContinuousPartialFloatingLookbackSpec {
                    option_type,
                    spot: Dual2::<3>::variable(spot, 0),
                    minmax: Dual2::<3>::variable(minmax, 1),
                    lambda: Dual2::<3>::from_value(lambda),
                    lookback_end: Dual2::<3>::from_value(t1),
                    expiry: Dual2::<3>::from_value(1.0),
                    rate: Dual2::<3>::variable(r, 2),
                    div_yield: Dual2::<3>::from_value(q),
                    vol: Dual2::<3>::from_value(vol),
                },
            )
            .unwrap();
            let spot_ref_d2 = price_continuous_partial_floating_lookback(
                &ContinuousPartialFloatingLookbackSpec {
                    option_type,
                    spot: Dual2::<3>::variable(spot, 0),
                    minmax: Dual2::<3>::variable(spot, 0),
                    lambda: Dual2::<3>::from_value(lambda),
                    lookback_end: Dual2::<3>::from_value(t1),
                    expiry: Dual2::<3>::from_value(1.0),
                    rate: Dual2::<3>::variable(r, 2),
                    div_yield: Dual2::<3>::from_value(q),
                    vol: Dual2::<3>::from_value(vol),
                },
            )
            .unwrap();

            assert!(
                clamped_d2.all_lanes_finite(),
                "{label} t1={t1} Dual2 not finite: {clamped_d2:?}"
            );
            assert_eq!(
                clamped_d2.val, spot_ref_d2.val,
                "{label} t1={t1} primal mismatch vs eff_ext=spot"
            );
            assert_eq!(
                clamped_d2.d1[0], spot_ref_d2.d1[0],
                "{label} t1={t1} dV/dS mismatch"
            );
            assert_eq!(
                clamped_d2.d1[1], 0.0,
                "{label} t1={t1} non-zero dV/d(minmax) for inactive prior extremum"
            );
            assert_eq!(
                clamped_d2.d1[2], spot_ref_d2.d1[2],
                "{label} t1={t1} dV/dr mismatch"
            );
            assert_eq!(
                clamped_d2.d2[0][0], spot_ref_d2.d2[0][0],
                "{label} t1={t1} d2V/dS2 mismatch"
            );
            assert_eq!(
                clamped_d2.d2[2][2], spot_ref_d2.d2[2][2],
                "{label} t1={t1} d2V/dr2 mismatch"
            );
        }
    }
}

#[test]
fn near_endpoint_partial_lookbacks_dual2_smooth_across_taylor_cutoff() {
    let vol = 0.01_f64;
    let q0 = 0.02_f64;
    let expiry = 1.0_f64;
    let x_pairs = [(-0.02501_f64, -0.02499_f64), (0.02499_f64, 0.02501_f64)];
    let endpoints = [1e-13_f64, 1e-10, 1e-8, 0.16, 1.0 - 1e-10, 1.0 - 1e-13];

    for &t1 in &endpoints {
        for option_type in [OptionType::Call, OptionType::Put] {
            for &(x_lo, x_hi) in &x_pairs {
                let eval_fixed = |x: f64| {
                    let r = q0 + 0.5 * vol * vol * x;
                    price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
                        option_type,
                        spot: Dual2::<2>::from_value(100.0),
                        strike: Dual2::<2>::from_value(100.0),
                        lookback_start: Dual2::<2>::from_value(t1),
                        expiry: Dual2::<2>::from_value(expiry),
                        rate: Dual2::<2>::variable(r, 0),
                        div_yield: Dual2::<2>::variable(q0, 1),
                        vol: Dual2::<2>::from_value(vol),
                    })
                    .unwrap()
                };
                let fx_lo = eval_fixed(x_lo);
                let fx_hi = eval_fixed(x_hi);
                assert!(fx_lo.all_lanes_finite() && fx_hi.all_lanes_finite());
                assert_rel_close(
                    fx_hi.d2[0][0],
                    fx_lo.d2[0][0],
                    1e-3,
                    1e-2,
                    &format!("fixed {option_type:?} t1={t1:e} x={x_lo}->{x_hi} d2V/dr2"),
                );
                assert_rel_close(
                    fx_hi.d2[1][1],
                    fx_lo.d2[1][1],
                    1e-3,
                    1e-2,
                    &format!("fixed {option_type:?} t1={t1:e} x={x_lo}->{x_hi} d2V/dq2"),
                );

                // Check Dual2 d2V/dr2 against central FD on the exterior side too.
                let x_ext = if x_lo.abs() > x_hi.abs() { x_lo } else { x_hi };
                let r_ext = q0 + 0.5 * vol * vol * x_ext;
                let h = 2e-5;
                let eval_fx_f64 = |r: f64| {
                    price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
                        option_type,
                        spot: 100.0,
                        strike: 100.0,
                        lookback_start: t1,
                        expiry,
                        rate: r,
                        div_yield: q0,
                        vol,
                    })
                    .unwrap()
                };
                let fx_ext = if x_lo.abs() > x_hi.abs() {
                    fx_lo
                } else {
                    fx_hi
                };
                let fd_fx_d2r = (eval_fx_f64(r_ext + h) - 2.0 * eval_fx_f64(r_ext)
                    + eval_fx_f64(r_ext - h))
                    / (h * h);
                assert_rel_close(
                    fx_ext.d2[0][0],
                    fd_fx_d2r,
                    1e-3,
                    1e-2,
                    &format!("fixed {option_type:?} t1={t1:e} x={x_ext} d2V/dr2 vs FD"),
                );

                let eval_floating = |x: f64| {
                    let r = q0 + 0.5 * vol * vol * x;
                    price_continuous_partial_floating_lookback(
                        &ContinuousPartialFloatingLookbackSpec {
                            option_type,
                            spot: Dual2::<2>::from_value(100.0),
                            minmax: Dual2::<2>::from_value(100.0),
                            lambda: Dual2::<2>::from_value(1.0),
                            lookback_end: Dual2::<2>::from_value(t1),
                            expiry: Dual2::<2>::from_value(expiry),
                            rate: Dual2::<2>::variable(r, 0),
                            div_yield: Dual2::<2>::variable(q0, 1),
                            vol: Dual2::<2>::from_value(vol),
                        },
                    )
                    .unwrap()
                };
                let fl_lo = eval_floating(x_lo);
                let fl_hi = eval_floating(x_hi);
                assert!(fl_lo.all_lanes_finite() && fl_hi.all_lanes_finite());
                assert_rel_close(
                    fl_hi.d2[0][0],
                    fl_lo.d2[0][0],
                    1e-3,
                    1e-2,
                    &format!("floating {option_type:?} t1={t1:e} x={x_lo}->{x_hi} d2V/dr2"),
                );
                assert_rel_close(
                    fl_hi.d2[1][1],
                    fl_lo.d2[1][1],
                    1e-3,
                    1e-2,
                    &format!("floating {option_type:?} t1={t1:e} x={x_lo}->{x_hi} d2V/dq2"),
                );

                let eval_fl_f64 = |r: f64| {
                    price_continuous_partial_floating_lookback(
                        &ContinuousPartialFloatingLookbackSpec {
                            option_type,
                            spot: 100.0,
                            minmax: 100.0,
                            lambda: 1.0,
                            lookback_end: t1,
                            expiry,
                            rate: r,
                            div_yield: q0,
                            vol,
                        },
                    )
                    .unwrap()
                };
                let fl_ext = if x_lo.abs() > x_hi.abs() {
                    fl_lo
                } else {
                    fl_hi
                };
                let fd_fl_d2r = (eval_fl_f64(r_ext + h) - 2.0 * eval_fl_f64(r_ext)
                    + eval_fl_f64(r_ext - h))
                    / (h * h);
                assert_rel_close(
                    fl_ext.d2[0][0],
                    fd_fl_d2r,
                    1e-3,
                    1e-2,
                    &format!("floating {option_type:?} t1={t1:e} x={x_ext} d2V/dr2 vs FD"),
                );
            }
        }
    }
}

#[test]
fn ultra_low_vol_full_period_and_zero_strike_delegations_match_fd_hessian() {
    let vol = 0.005_f64;
    let q0 = 0.02_f64;
    let expiry = 1.0_f64;
    let spot = 100.0_f64;
    let h = 5e-6_f64;

    for &x in &[-0.0051_f64, 0.0051] {
        let r0 = q0 + 0.5 * vol * vol * x;

        // 1. Zero-strike partial fixed call (delegates to price_fixed_lookback_continuous).
        let eval_k0 = |r: f64, q: f64| {
            price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
                option_type: OptionType::Call,
                spot,
                strike: 0.0,
                lookback_start: 0.75,
                expiry,
                rate: r,
                div_yield: q,
                vol,
            })
            .unwrap()
        };
        let d2_k0 = price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
            option_type: OptionType::Call,
            spot: Dual2::<2>::from_value(spot),
            strike: Dual2::<2>::from_value(0.0),
            lookback_start: Dual2::<2>::from_value(0.75),
            expiry: Dual2::<2>::from_value(expiry),
            rate: Dual2::<2>::variable(r0, 0),
            div_yield: Dual2::<2>::variable(q0, 1),
            vol: Dual2::<2>::from_value(vol),
        })
        .unwrap();
        let v0 = eval_k0(r0, q0);
        let fd_d2r = (eval_k0(r0 + h, q0) - 2.0 * v0 + eval_k0(r0 - h, q0)) / (h * h);
        let fd_d2q = (eval_k0(r0, q0 + h) - 2.0 * v0 + eval_k0(r0, q0 - h)) / (h * h);
        assert_rel_close(
            d2_k0.d2[0][0],
            fd_d2r,
            1e-3,
            1e-2,
            &format!("zero-strike call x={x} d2V/dr2"),
        );
        assert_rel_close(
            d2_k0.d2[1][1],
            fd_d2q,
            1e-3,
            1e-2,
            &format!("zero-strike call x={x} d2V/dq2"),
        );

        // 2. t1 == 0 fixed call (delegates to price_fixed_lookback_continuous).
        let eval_t0 = |r: f64, q: f64| {
            price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
                option_type: OptionType::Call,
                spot,
                strike: 100.0,
                lookback_start: 0.0,
                expiry,
                rate: r,
                div_yield: q,
                vol,
            })
            .unwrap()
        };
        let d2_t0 = price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
            option_type: OptionType::Call,
            spot: Dual2::<2>::from_value(spot),
            strike: Dual2::<2>::from_value(100.0),
            lookback_start: Dual2::<2>::from_value(0.0),
            expiry: Dual2::<2>::from_value(expiry),
            rate: Dual2::<2>::variable(r0, 0),
            div_yield: Dual2::<2>::variable(q0, 1),
            vol: Dual2::<2>::from_value(vol),
        })
        .unwrap();
        let v0 = eval_t0(r0, q0);
        let fd_d2r = (eval_t0(r0 + h, q0) - 2.0 * v0 + eval_t0(r0 - h, q0)) / (h * h);
        let fd_d2q = (eval_t0(r0, q0 + h) - 2.0 * v0 + eval_t0(r0, q0 - h)) / (h * h);
        assert_rel_close(
            d2_t0.d2[0][0],
            fd_d2r,
            1e-3,
            1e-2,
            &format!("t1=0 fixed call x={x} d2V/dr2"),
        );
        assert_rel_close(
            d2_t0.d2[1][1],
            fd_d2q,
            1e-3,
            1e-2,
            &format!("t1=0 fixed call x={x} d2V/dq2"),
        );

        // 3. t1 == T, lambda == 1.0 floating call (delegates to price_floating_lookback_continuous).
        let eval_fl = |r: f64, q: f64| {
            price_continuous_partial_floating_lookback(&ContinuousPartialFloatingLookbackSpec {
                option_type: OptionType::Call,
                spot,
                minmax: 100.0,
                lambda: 1.0,
                lookback_end: expiry,
                expiry,
                rate: r,
                div_yield: q,
                vol,
            })
            .unwrap()
        };
        let d2_fl =
            price_continuous_partial_floating_lookback(&ContinuousPartialFloatingLookbackSpec {
                option_type: OptionType::Call,
                spot: Dual2::<2>::from_value(spot),
                minmax: Dual2::<2>::from_value(100.0),
                lambda: Dual2::<2>::from_value(1.0),
                lookback_end: Dual2::<2>::from_value(expiry),
                expiry: Dual2::<2>::from_value(expiry),
                rate: Dual2::<2>::variable(r0, 0),
                div_yield: Dual2::<2>::variable(q0, 1),
                vol: Dual2::<2>::from_value(vol),
            })
            .unwrap();
        let v0 = eval_fl(r0, q0);
        let fd_d2r = (eval_fl(r0 + h, q0) - 2.0 * v0 + eval_fl(r0 - h, q0)) / (h * h);
        let fd_d2q = (eval_fl(r0, q0 + h) - 2.0 * v0 + eval_fl(r0, q0 - h)) / (h * h);
        assert_rel_close(
            d2_fl.d2[0][0],
            fd_d2r,
            1e-3,
            1e-2,
            &format!("t1=T floating call x={x} d2V/dr2"),
        );
        assert_rel_close(
            d2_fl.d2[1][1],
            fd_d2q,
            1e-3,
            1e-2,
            &format!("t1=T floating call x={x} d2V/dq2"),
        );
    }

    // Also verify smooth Dual2 continuity across lookback.rs's widened |x| = 0.025 cutoff
    // at both low vol (0.01) and moderate vol (0.50).
    for &check_vol in &[0.01_f64, 0.50] {
        for &(x_lo, x_hi) in &[(-0.02501_f64, -0.02499_f64), (0.02499_f64, 0.02501_f64)] {
            let eval_k0 = |x: f64| {
                let r = q0 + 0.5 * check_vol * check_vol * x;
                price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
                    option_type: OptionType::Call,
                    spot: Dual2::<2>::from_value(spot),
                    strike: Dual2::<2>::from_value(0.0),
                    lookback_start: Dual2::<2>::from_value(0.75),
                    expiry: Dual2::<2>::from_value(expiry),
                    rate: Dual2::<2>::variable(r, 0),
                    div_yield: Dual2::<2>::variable(q0, 1),
                    vol: Dual2::<2>::from_value(check_vol),
                })
                .unwrap()
            };
            let k0_lo = eval_k0(x_lo);
            let k0_hi = eval_k0(x_hi);
            assert_rel_close(
                k0_hi.d2[0][0],
                k0_lo.d2[0][0],
                1e-3,
                1e-2,
                &format!("zero-strike vol={check_vol} x={x_lo}->{x_hi} d2V/dr2"),
            );

            let eval_t0 = |x: f64| {
                let r = q0 + 0.5 * check_vol * check_vol * x;
                price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
                    option_type: OptionType::Call,
                    spot: Dual2::<2>::from_value(spot),
                    strike: Dual2::<2>::from_value(100.0),
                    lookback_start: Dual2::<2>::from_value(0.0),
                    expiry: Dual2::<2>::from_value(expiry),
                    rate: Dual2::<2>::variable(r, 0),
                    div_yield: Dual2::<2>::variable(q0, 1),
                    vol: Dual2::<2>::from_value(check_vol),
                })
                .unwrap()
            };
            let t0_lo = eval_t0(x_lo);
            let t0_hi = eval_t0(x_hi);
            assert_rel_close(
                t0_hi.d2[0][0],
                t0_lo.d2[0][0],
                1e-3,
                1e-2,
                &format!("t1=0 fixed vol={check_vol} x={x_lo}->{x_hi} d2V/dr2"),
            );

            let eval_fl = |x: f64| {
                let r = q0 + 0.5 * check_vol * check_vol * x;
                price_continuous_partial_floating_lookback(&ContinuousPartialFloatingLookbackSpec {
                    option_type: OptionType::Call,
                    spot: Dual2::<2>::from_value(spot),
                    minmax: Dual2::<2>::from_value(100.0),
                    lambda: Dual2::<2>::from_value(1.0),
                    lookback_end: Dual2::<2>::from_value(expiry),
                    expiry: Dual2::<2>::from_value(expiry),
                    rate: Dual2::<2>::variable(r, 0),
                    div_yield: Dual2::<2>::variable(q0, 1),
                    vol: Dual2::<2>::from_value(check_vol),
                })
                .unwrap()
            };
            let fl_lo = eval_fl(x_lo);
            let fl_hi = eval_fl(x_hi);
            assert_rel_close(
                fl_hi.d2[0][0],
                fl_lo.d2[0][0],
                1e-3,
                1e-2,
                &format!("t1=T floating vol={check_vol} x={x_lo}->{x_hi} d2V/dr2"),
            );
        }
    }
}

fn flat_dated_market<T: Real>(
    d0: Date,
    d_max: Date,
    rate: T,
    div_yield: T,
    vol: T,
) -> DatedEquityMarket<T> {
    let dc = DayCounter::Act365Fixed;
    let t = dc.year_fraction(d0, d_max, None, None);
    let rf =
        EquityDiscountCurve::from_log_discounts(d0, dc.clone(), vec![(d_max, -rate * t)]).unwrap();
    let carry =
        EquityDiscountCurve::from_log_discounts(d0, dc.clone(), vec![(d_max, -div_yield * t)])
            .unwrap();
    let var = EquityVarianceCurve::new(d0, dc, vec![(d_max, vol * vol * t)]).unwrap();
    DatedEquityMarket {
        risk_free: rf,
        carry,
        variance: var,
    }
}

#[test]
fn dated_lookback_full_period_fractional_and_expiry_start_ad_matches_fd() {
    let d0 = Date::from_ymd(2026, 1, 2).unwrap();
    let d_exp = Date::from_ymd(2027, 1, 2).unwrap();
    let spot = 100.0_f64;
    let r = 0.05_f64;
    let q = 0.02_f64;
    let vol = 0.20_f64;
    let hs = 1e-4_f64;
    let hv = 1e-5_f64;

    // 1. Full-period fractional DatedFloatingLookbackOption (monitoring_end = None)
    for &(label, option_type, lambda, ext) in &[
        ("float_call_frac", OptionType::Call, 1.05_f64, 95.0_f64),
        ("float_put_frac", OptionType::Put, 0.95_f64, 105.0_f64),
    ] {
        let eval_f64 = |s: f64, v: f64| {
            let mkt = flat_dated_market(d0, d_exp, r, q, v);
            let opt = DatedFloatingLookbackOption::new(option_type, d_exp, d_exp)
                .unwrap()
                .with_lambda(lambda)
                .unwrap();
            opt.price(d0, s, Some(ext), &mkt).unwrap()
        };
        let px0 = eval_f64(spot, vol);
        let fd_ds = (eval_f64(spot + hs, vol) - eval_f64(spot - hs, vol)) / (2.0 * hs);
        let fd_dv = (eval_f64(spot, vol + hv) - eval_f64(spot, vol - hv)) / (2.0 * hv);
        let fd_d2s = (eval_f64(spot + hs, vol) - 2.0 * px0 + eval_f64(spot - hs, vol)) / (hs * hs);
        let fd_d2v = (eval_f64(spot, vol + hv) - 2.0 * px0 + eval_f64(spot, vol - hv)) / (hv * hv);

        let mkt_d = flat_dated_market(
            d0,
            d_exp,
            Dual::<2>::from_value(r),
            Dual::<2>::from_value(q),
            Dual::<2>::variable(vol, 1),
        );
        let opt_d = DatedFloatingLookbackOption::new(option_type, d_exp, d_exp)
            .unwrap()
            .with_lambda(Dual::<2>::from_value(lambda))
            .unwrap();
        let px_d = opt_d
            .price(
                d0,
                Dual::<2>::variable(spot, 0),
                Some(Dual::<2>::from_value(ext)),
                &mkt_d,
            )
            .unwrap();

        let mkt_d2 = flat_dated_market(
            d0,
            d_exp,
            Dual2::<2>::from_value(r),
            Dual2::<2>::from_value(q),
            Dual2::<2>::variable(vol, 1),
        );
        let opt_d2 = DatedFloatingLookbackOption::new(option_type, d_exp, d_exp)
            .unwrap()
            .with_lambda(Dual2::<2>::from_value(lambda))
            .unwrap();
        let px_d2 = opt_d2
            .price(
                d0,
                Dual2::<2>::variable(spot, 0),
                Some(Dual2::<2>::from_value(ext)),
                &mkt_d2,
            )
            .unwrap();

        let _guard = TapeScope::guard();
        let (s_tv, v_tv) = TapeScope::with_active(|t| (t.variable(spot), t.variable(vol)));
        let mkt_tv = flat_dated_market(d0, d_exp, TapeVar::from_f64(r), TapeVar::from_f64(q), v_tv);
        let opt_tv = DatedFloatingLookbackOption::new(option_type, d_exp, d_exp)
            .unwrap()
            .with_lambda(TapeVar::from_f64(lambda))
            .unwrap();
        let px_tv = opt_tv
            .price(d0, s_tv, Some(TapeVar::from_f64(ext)), &mkt_tv)
            .unwrap();
        let grad = TapeScope::gradient_from(px_tv);

        assert!(px_d.all_lanes_finite(), "{label} Dual non-finite");
        assert!(px_d2.all_lanes_finite(), "{label} Dual2 non-finite");
        assert_rel_close(px_d.val, px0, 1e-13, 1e-13, &format!("{label} Dual val"));
        assert_rel_close(px_d2.val, px0, 1e-13, 1e-13, &format!("{label} Dual2 val"));
        assert_rel_close(
            px_tv.val(),
            px0,
            1e-13,
            1e-13,
            &format!("{label} TapeVar val"),
        );
        assert_rel_close(px_d.d[0], fd_ds, 1e-6, 1e-6, &format!("{label} Dual dS"));
        assert_rel_close(px_d.d[1], fd_dv, 1e-6, 1e-6, &format!("{label} Dual dvol"));
        assert_rel_close(
            px_d2.d1[0],
            px_d.d[0],
            1e-12,
            1e-12,
            &format!("{label} Dual2 dS"),
        );
        assert_rel_close(
            px_d2.d1[1],
            px_d.d[1],
            1e-12,
            1e-12,
            &format!("{label} Dual2 dvol"),
        );
        assert_rel_close(
            px_d2.d2[0][0],
            fd_d2s,
            1e-4,
            1e-4,
            &format!("{label} Dual2 d2S"),
        );
        assert_rel_close(
            px_d2.d2[1][1],
            fd_d2v,
            1e-4,
            1e-4,
            &format!("{label} Dual2 d2vol"),
        );
        assert_rel_close(
            grad.get(s_tv.idx as usize),
            px_d.d[0],
            1e-12,
            1e-12,
            &format!("{label} TapeVar dS"),
        );
        assert_rel_close(
            grad.get(v_tv.idx as usize),
            px_d.d[1],
            1e-12,
            1e-12,
            &format!("{label} TapeVar dvol"),
        );
    }

    // 2. DatedFixedLookbackOption with monitoring_start == Some(expiry) (reduces to European vanilla)
    for &(label, option_type, strike) in &[
        ("fixed_call_exp_start", OptionType::Call, 95.0_f64),
        ("fixed_put_exp_start", OptionType::Put, 105.0_f64),
    ] {
        let eval_f64 = |s: f64, v: f64| {
            let mkt = flat_dated_market(d0, d_exp, r, q, v);
            let opt = DatedFixedLookbackOption::new(option_type, strike, d_exp, d_exp)
                .unwrap()
                .with_monitoring_start(Some(d_exp))
                .unwrap();
            opt.price(d0, s, None, &mkt).unwrap()
        };
        let px0 = eval_f64(spot, vol);
        let bs_ref = black_scholes_price(spot, strike, vol, 1.0, r, q, option_type.is_call());
        assert_rel_close(px0, bs_ref, 1e-12, 1e-12, &format!("{label} vs BS"));

        let fd_ds = (eval_f64(spot + hs, vol) - eval_f64(spot - hs, vol)) / (2.0 * hs);
        let fd_dv = (eval_f64(spot, vol + hv) - eval_f64(spot, vol - hv)) / (2.0 * hv);
        let fd_d2s = (eval_f64(spot + hs, vol) - 2.0 * px0 + eval_f64(spot - hs, vol)) / (hs * hs);
        let fd_d2v = (eval_f64(spot, vol + hv) - 2.0 * px0 + eval_f64(spot, vol - hv)) / (hv * hv);

        let mkt_d = flat_dated_market(
            d0,
            d_exp,
            Dual::<2>::from_value(r),
            Dual::<2>::from_value(q),
            Dual::<2>::variable(vol, 1),
        );
        let opt_d =
            DatedFixedLookbackOption::new(option_type, Dual::<2>::from_value(strike), d_exp, d_exp)
                .unwrap()
                .with_monitoring_start(Some(d_exp))
                .unwrap();
        let px_d = opt_d
            .price(d0, Dual::<2>::variable(spot, 0), None, &mkt_d)
            .unwrap();

        let mkt_d2 = flat_dated_market(
            d0,
            d_exp,
            Dual2::<2>::from_value(r),
            Dual2::<2>::from_value(q),
            Dual2::<2>::variable(vol, 1),
        );
        let opt_d2 = DatedFixedLookbackOption::new(
            option_type,
            Dual2::<2>::from_value(strike),
            d_exp,
            d_exp,
        )
        .unwrap()
        .with_monitoring_start(Some(d_exp))
        .unwrap();
        let px_d2 = opt_d2
            .price(d0, Dual2::<2>::variable(spot, 0), None, &mkt_d2)
            .unwrap();

        let _guard = TapeScope::guard();
        let (s_tv, v_tv) = TapeScope::with_active(|t| (t.variable(spot), t.variable(vol)));
        let mkt_tv = flat_dated_market(d0, d_exp, TapeVar::from_f64(r), TapeVar::from_f64(q), v_tv);
        let opt_tv =
            DatedFixedLookbackOption::new(option_type, TapeVar::from_f64(strike), d_exp, d_exp)
                .unwrap()
                .with_monitoring_start(Some(d_exp))
                .unwrap();
        let px_tv = opt_tv.price(d0, s_tv, None, &mkt_tv).unwrap();
        let grad = TapeScope::gradient_from(px_tv);

        assert!(px_d.all_lanes_finite(), "{label} Dual non-finite");
        assert!(px_d2.all_lanes_finite(), "{label} Dual2 non-finite");
        assert_rel_close(px_d.d[0], fd_ds, 1e-6, 1e-6, &format!("{label} Dual dS"));
        assert_rel_close(px_d.d[1], fd_dv, 1e-6, 1e-6, &format!("{label} Dual dvol"));
        assert_rel_close(
            px_d2.d1[0],
            px_d.d[0],
            1e-12,
            1e-12,
            &format!("{label} Dual2 dS"),
        );
        assert_rel_close(
            px_d2.d1[1],
            px_d.d[1],
            1e-12,
            1e-12,
            &format!("{label} Dual2 dvol"),
        );
        assert_rel_close(
            px_d2.d2[0][0],
            fd_d2s,
            1e-4,
            1e-4,
            &format!("{label} Dual2 d2S"),
        );
        assert_rel_close(
            px_d2.d2[1][1],
            fd_d2v,
            1e-4,
            1e-4,
            &format!("{label} Dual2 d2vol"),
        );
        assert_rel_close(
            grad.get(s_tv.idx as usize),
            px_d.d[0],
            1e-12,
            1e-12,
            &format!("{label} TapeVar dS"),
        );
        assert_rel_close(
            grad.get(v_tv.idx as usize),
            px_d.d[1],
            1e-12,
            1e-12,
            &format!("{label} TapeVar dvol"),
        );
    }
}

#[test]
fn exact_endpoint_shared_maturity_tapevar_and_active_expiry_fractional_ad() {
    let spot = 100.0_f64;
    let strike = 95.0_f64;
    let minmax = 95.0_f64;
    let expiry = 1.0_f64;
    let r = 0.05_f64;
    let q = 0.02_f64;
    let vol = 0.20_f64;
    let ht = 1e-5_f64;

    // 1. Shared-maturity TapeVar (t1 == T and t1 == t_tv - t_tv == 0) for floating & fixed lookbacks.
    for &(win_label, is_full) in &[("t1=T", true), ("t1=0", false)] {
        let eval_fl = |t: f64| {
            price_continuous_partial_floating_lookback(&ContinuousPartialFloatingLookbackSpec {
                option_type: OptionType::Call,
                spot,
                minmax,
                lambda: 1.0,
                lookback_end: if is_full { t } else { 0.0 },
                expiry: t,
                rate: r,
                div_yield: q,
                vol,
            })
            .unwrap()
        };
        let fl_fd_dt = (eval_fl(expiry + ht) - eval_fl(expiry - ht)) / (2.0 * ht);
        let fl_d =
            price_continuous_partial_floating_lookback(&ContinuousPartialFloatingLookbackSpec {
                option_type: OptionType::Call,
                spot: Dual::<2>::variable(spot, 0),
                minmax: Dual::<2>::from_value(minmax),
                lambda: Dual::<2>::from_value(1.0),
                lookback_end: if is_full {
                    Dual::<2>::variable(expiry, 1)
                } else {
                    Dual::<2>::from_value(0.0)
                },
                expiry: Dual::<2>::variable(expiry, 1),
                rate: Dual::<2>::from_value(r),
                div_yield: Dual::<2>::from_value(q),
                vol: Dual::<2>::from_value(vol),
            })
            .unwrap();

        {
            let _guard = TapeScope::guard();
            let (s_tv, t_tv) = TapeScope::with_active(|t| (t.variable(spot), t.variable(expiry)));
            let t1_tv = if is_full { t_tv } else { t_tv - t_tv };
            let px_tv = price_continuous_partial_floating_lookback(
                &ContinuousPartialFloatingLookbackSpec {
                    option_type: OptionType::Call,
                    spot: s_tv,
                    minmax: TapeVar::from_f64(minmax),
                    lambda: TapeVar::from_f64(1.0),
                    lookback_end: t1_tv,
                    expiry: t_tv,
                    rate: TapeVar::from_f64(r),
                    div_yield: TapeVar::from_f64(q),
                    vol: TapeVar::from_f64(vol),
                },
            )
            .unwrap();
            let grad = TapeScope::gradient_from(px_tv);
            assert_rel_close(
                grad.get(s_tv.idx as usize),
                fl_d.d[0],
                1e-12,
                1e-12,
                &format!("floating {win_label} TapeVar dS"),
            );
            assert_rel_close(
                grad.get(t_tv.idx as usize),
                fl_fd_dt,
                1e-6,
                1e-6,
                &format!("floating {win_label} TapeVar dT"),
            );
            assert_rel_close(
                grad.get(t_tv.idx as usize),
                fl_d.d[1],
                1e-12,
                1e-12,
                &format!("floating {win_label} TapeVar vs Dual dT"),
            );
        }

        let eval_fx = |t: f64| {
            price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
                option_type: OptionType::Call,
                spot,
                strike,
                lookback_start: if is_full { t } else { 0.0 },
                expiry: t,
                rate: r,
                div_yield: q,
                vol,
            })
            .unwrap()
        };
        let fx_fd_dt = (eval_fx(expiry + ht) - eval_fx(expiry - ht)) / (2.0 * ht);
        let fx_d = price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
            option_type: OptionType::Call,
            spot: Dual::<2>::variable(spot, 0),
            strike: Dual::<2>::from_value(strike),
            lookback_start: if is_full {
                Dual::<2>::variable(expiry, 1)
            } else {
                Dual::<2>::from_value(0.0)
            },
            expiry: Dual::<2>::variable(expiry, 1),
            rate: Dual::<2>::from_value(r),
            div_yield: Dual::<2>::from_value(q),
            vol: Dual::<2>::from_value(vol),
        })
        .unwrap();

        {
            let _guard = TapeScope::guard();
            let (s_tv, t_tv) = TapeScope::with_active(|t| (t.variable(spot), t.variable(expiry)));
            let t1_tv = if is_full { t_tv } else { t_tv - t_tv };
            let px_tv =
                price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
                    option_type: OptionType::Call,
                    spot: s_tv,
                    strike: TapeVar::from_f64(strike),
                    lookback_start: t1_tv,
                    expiry: t_tv,
                    rate: TapeVar::from_f64(r),
                    div_yield: TapeVar::from_f64(q),
                    vol: TapeVar::from_f64(vol),
                })
                .unwrap();
            let grad = TapeScope::gradient_from(px_tv);
            assert!(
                grad.get(s_tv.idx as usize).is_finite() && grad.get(t_tv.idx as usize).is_finite(),
                "fixed {win_label} TapeVar NaN gradient"
            );
            assert_rel_close(
                grad.get(s_tv.idx as usize),
                fx_d.d[0],
                1e-12,
                1e-12,
                &format!("fixed {win_label} TapeVar dS"),
            );
            assert_rel_close(
                grad.get(t_tv.idx as usize),
                fx_fd_dt,
                1e-6,
                1e-6,
                &format!("fixed {win_label} TapeVar dT"),
            );
            assert_rel_close(
                grad.get(t_tv.idx as usize),
                fx_d.d[1],
                1e-12,
                1e-12,
                &format!("fixed {win_label} TapeVar vs Dual dT"),
            );
        }
    }

    // 2. Active-expiry Dual / Dual2 / TapeVar at lookback_end = 1.0, expiry = variable(1.0), lambda = 1.05.
    let lam = 1.05_f64;
    let eval_frac_full = |t: f64| {
        price_continuous_partial_floating_lookback(&ContinuousPartialFloatingLookbackSpec {
            option_type: OptionType::Call,
            spot,
            minmax,
            lambda: lam,
            lookback_end: t,
            expiry: t,
            rate: r,
            div_yield: q,
            vol,
        })
        .unwrap()
    };
    let frac0 = eval_frac_full(expiry);
    let frac_fd_dt = (eval_frac_full(expiry + ht) - eval_frac_full(expiry - ht)) / (2.0 * ht);
    let frac_fd_d2t =
        (eval_frac_full(expiry + ht) - 2.0 * frac0 + eval_frac_full(expiry - ht)) / (ht * ht);
    assert_rel_close(frac_fd_dt, 7.74761452, 1e-7, 1e-7, "expected dV/dT");

    let frac_d =
        price_continuous_partial_floating_lookback(&ContinuousPartialFloatingLookbackSpec {
            option_type: OptionType::Call,
            spot: Dual::<1>::from_value(spot),
            minmax: Dual::<1>::from_value(minmax),
            lambda: Dual::<1>::from_value(lam),
            lookback_end: Dual::<1>::from_value(expiry),
            expiry: Dual::<1>::variable(expiry, 0),
            rate: Dual::<1>::from_value(r),
            div_yield: Dual::<1>::from_value(q),
            vol: Dual::<1>::from_value(vol),
        })
        .unwrap();
    let frac_d2 =
        price_continuous_partial_floating_lookback(&ContinuousPartialFloatingLookbackSpec {
            option_type: OptionType::Call,
            spot: Dual2::<1>::from_value(spot),
            minmax: Dual2::<1>::from_value(minmax),
            lambda: Dual2::<1>::from_value(lam),
            lookback_end: Dual2::<1>::from_value(expiry),
            expiry: Dual2::<1>::variable(expiry, 0),
            rate: Dual2::<1>::from_value(r),
            div_yield: Dual2::<1>::from_value(q),
            vol: Dual2::<1>::from_value(vol),
        })
        .unwrap();
    assert!(frac_d.all_lanes_finite() && frac_d2.all_lanes_finite());
    assert_rel_close(frac_d.d[0], frac_fd_dt, 1e-6, 1e-6, "frac active-T Dual dT");
    assert_rel_close(
        frac_d2.d1[0],
        frac_d.d[0],
        1e-12,
        1e-12,
        "frac active-T Dual2 dT",
    );
    assert_rel_close(
        frac_d2.d2[0][0],
        frac_fd_d2t,
        1e-4,
        1e-4,
        "frac active-T Dual2 d2T",
    );

    {
        let _guard = TapeScope::guard();
        let t_tv = TapeScope::with_active(|t| t.variable(expiry));
        let px_tv =
            price_continuous_partial_floating_lookback(&ContinuousPartialFloatingLookbackSpec {
                option_type: OptionType::Call,
                spot: TapeVar::from_f64(spot),
                minmax: TapeVar::from_f64(minmax),
                lambda: TapeVar::from_f64(lam),
                lookback_end: TapeVar::from_f64(expiry),
                expiry: t_tv,
                rate: TapeVar::from_f64(r),
                div_yield: TapeVar::from_f64(q),
                vol: TapeVar::from_f64(vol),
            })
            .unwrap();
        let grad = TapeScope::gradient_from(px_tv);
        assert_rel_close(
            grad.get(t_tv.idx as usize),
            frac_d.d[0],
            1e-12,
            1e-12,
            "frac active-T TapeVar dT",
        );
    }

    // 3. Active lambda == 1.0 at full_period (t1 == T) routes through fractional branch with exact dV/d(lambda) & dV/dT.
    for &(label, option_type, ext, h_lam) in &[
        ("call_lam1", OptionType::Call, 95.0_f64, 1e-6_f64),
        ("put_lam1", OptionType::Put, 105.0_f64, -1e-6_f64),
    ] {
        let eval_lam = |l: f64| {
            price_continuous_partial_floating_lookback(&ContinuousPartialFloatingLookbackSpec {
                option_type,
                spot,
                minmax: ext,
                lambda: l,
                lookback_end: expiry,
                expiry,
                rate: r,
                div_yield: q,
                vol,
            })
            .unwrap()
        };
        let fd_dlam = (-3.0 * eval_lam(1.0) + 4.0 * eval_lam(1.0 + h_lam)
            - eval_lam(1.0 + 2.0 * h_lam))
            / (2.0 * h_lam);

        let d2_lam =
            price_continuous_partial_floating_lookback(&ContinuousPartialFloatingLookbackSpec {
                option_type,
                spot: Dual2::<2>::from_value(spot),
                minmax: Dual2::<2>::from_value(ext),
                lambda: Dual2::<2>::variable(1.0, 0),
                lookback_end: Dual2::<2>::variable(expiry, 1),
                expiry: Dual2::<2>::variable(expiry, 1),
                rate: Dual2::<2>::from_value(r),
                div_yield: Dual2::<2>::from_value(q),
                vol: Dual2::<2>::from_value(vol),
            })
            .unwrap();
        assert!(d2_lam.all_lanes_finite(), "{label} Dual2 non-finite");
        assert_rel_close(
            d2_lam.d1[0],
            fd_dlam,
            1e-5,
            1e-5,
            &format!("{label} Dual2 dV/dlam"),
        );

        let _guard = TapeScope::guard();
        let (lam_tv, t_tv) = TapeScope::with_active(|t| (t.variable(1.0), t.variable(expiry)));
        let px_tv =
            price_continuous_partial_floating_lookback(&ContinuousPartialFloatingLookbackSpec {
                option_type,
                spot: TapeVar::from_f64(spot),
                minmax: TapeVar::from_f64(ext),
                lambda: lam_tv,
                lookback_end: t_tv,
                expiry: t_tv,
                rate: TapeVar::from_f64(r),
                div_yield: TapeVar::from_f64(q),
                vol: TapeVar::from_f64(vol),
            })
            .unwrap();
        let grad = TapeScope::gradient_from(px_tv);
        assert_rel_close(
            grad.get(lam_tv.idx as usize),
            d2_lam.d1[0],
            1e-12,
            1e-12,
            &format!("{label} TapeVar dV/dlam"),
        );
        assert_rel_close(
            grad.get(t_tv.idx as usize),
            d2_lam.d1[1],
            1e-12,
            1e-12,
            &format!("{label} TapeVar dV/dT"),
        );
    }
}

#[test]
fn tiny_active_strike_spot_minmax_deep_asymptotic_ad() {
    let expiry = 1.0_f64;
    let vol = 0.20_f64;

    // 1. Active strike Fixed Call across k in {1e-300, 1e-204, 1e-200, 1e-160, 0.0} and t1 in {0, 0.25, 1}.
    let r = 0.02_f64;
    let q = 0.05_f64;
    let spot = 100.0_f64;
    let expected_dk = -(-r * expiry).exp();
    let expected_d2kr = expiry * (-r * expiry).exp();
    for &t1 in &[0.0_f64, 0.25, expiry] {
        let ref_k0 = price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
            option_type: OptionType::Call,
            spot: Dual2::<3>::variable(spot, 1),
            strike: Dual2::<3>::variable(0.0, 0),
            lookback_start: Dual2::<3>::from_value(t1),
            expiry: Dual2::<3>::from_value(expiry),
            rate: Dual2::<3>::variable(r, 2),
            div_yield: Dual2::<3>::from_value(q),
            vol: Dual2::<3>::from_value(vol),
        })
        .unwrap();

        for &k in &[1e-300_f64, 1e-204, 1e-200, 1e-160, 0.0] {
            let label = format!("fixed_call t1={t1} k={k:e}");
            let px_d =
                price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
                    option_type: OptionType::Call,
                    spot: Dual::<3>::variable(spot, 1),
                    strike: Dual::<3>::variable(k, 0),
                    lookback_start: Dual::<3>::from_value(t1),
                    expiry: Dual::<3>::from_value(expiry),
                    rate: Dual::<3>::variable(r, 2),
                    div_yield: Dual::<3>::from_value(q),
                    vol: Dual::<3>::from_value(vol),
                })
                .unwrap();
            let px_d2 =
                price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
                    option_type: OptionType::Call,
                    spot: Dual2::<3>::variable(spot, 1),
                    strike: Dual2::<3>::variable(k, 0),
                    lookback_start: Dual2::<3>::from_value(t1),
                    expiry: Dual2::<3>::from_value(expiry),
                    rate: Dual2::<3>::variable(r, 2),
                    div_yield: Dual2::<3>::from_value(q),
                    vol: Dual2::<3>::from_value(vol),
                })
                .unwrap();

            let _guard = TapeScope::guard();
            let (k_tv, s_tv, r_tv) =
                TapeScope::with_active(|t| (t.variable(k), t.variable(spot), t.variable(r)));
            let px_tv =
                price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
                    option_type: OptionType::Call,
                    spot: s_tv,
                    strike: k_tv,
                    lookback_start: TapeVar::from_f64(t1),
                    expiry: TapeVar::from_f64(expiry),
                    rate: r_tv,
                    div_yield: TapeVar::from_f64(q),
                    vol: TapeVar::from_f64(vol),
                })
                .unwrap();
            let grad = TapeScope::gradient_from(px_tv);

            assert!(px_d.all_lanes_finite(), "{label} Dual non-finite");
            assert!(px_d2.all_lanes_finite(), "{label} Dual2 non-finite");
            assert_rel_close(px_d.val, ref_k0.val, 1e-13, 1e-13, &format!("{label} val"));
            assert_rel_close(px_d.d[0], expected_dk, 1e-14, 1e-14, &format!("{label} dK"));
            assert_rel_close(
                px_d2.d1[0],
                expected_dk,
                1e-14,
                1e-14,
                &format!("{label} Dual2 dK"),
            );
            assert_rel_close(
                px_d2.d2[0][0],
                0.0,
                0.0,
                1e-15,
                &format!("{label} Dual2 d2K"),
            );
            assert_rel_close(
                px_d2.d2[0][2],
                expected_d2kr,
                1e-14,
                1e-14,
                &format!("{label} Dual2 d2Kdr"),
            );
            assert_rel_close(
                px_d2.d1[1],
                ref_k0.d1[1],
                1e-13,
                1e-13,
                &format!("{label} Dual2 dS"),
            );
            assert_rel_close(
                px_d2.d1[2],
                ref_k0.d1[2],
                1e-13,
                1e-13,
                &format!("{label} Dual2 dr"),
            );
            assert_rel_close(
                grad.get(k_tv.idx as usize),
                expected_dk,
                1e-14,
                1e-14,
                &format!("{label} TapeVar dK"),
            );
            assert_rel_close(
                grad.get(s_tv.idx as usize),
                ref_k0.d1[1],
                1e-13,
                1e-13,
                &format!("{label} TapeVar dS"),
            );
            assert_rel_close(
                grad.get(r_tv.idx as usize),
                ref_k0.d1[2],
                1e-13,
                1e-13,
                &format!("{label} TapeVar dr"),
            );
        }
    }

    // 2. Active tiny spot Fixed Put (deep-ITM) & Fixed Call (deep-OTM) + tiny strike Fixed Put (deep-OTM).
    for &t1 in &[0.0_f64, 0.25, expiry] {
        for &tiny_s in &[1e-300_f64, 1e-200, 1e-160] {
            let label = format!("fixed_put t1={t1} spot={tiny_s:e}");
            let put_d =
                price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
                    option_type: OptionType::Put,
                    spot: Dual::<2>::variable(tiny_s, 0),
                    strike: Dual::<2>::variable(100.0, 1),
                    lookback_start: Dual::<2>::from_value(t1),
                    expiry: Dual::<2>::from_value(expiry),
                    rate: Dual::<2>::from_value(0.05),
                    div_yield: Dual::<2>::from_value(0.02),
                    vol: Dual::<2>::from_value(vol),
                })
                .unwrap();
            let put_d2 =
                price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
                    option_type: OptionType::Put,
                    spot: Dual2::<2>::variable(tiny_s, 0),
                    strike: Dual2::<2>::variable(100.0, 1),
                    lookback_start: Dual2::<2>::from_value(t1),
                    expiry: Dual2::<2>::from_value(expiry),
                    rate: Dual2::<2>::from_value(0.05),
                    div_yield: Dual2::<2>::from_value(0.02),
                    vol: Dual2::<2>::from_value(vol),
                })
                .unwrap();
            let _guard = TapeScope::guard();
            let (s_tv, k_tv) = TapeScope::with_active(|t| (t.variable(tiny_s), t.variable(100.0)));
            let put_tv =
                price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
                    option_type: OptionType::Put,
                    spot: s_tv,
                    strike: k_tv,
                    lookback_start: TapeVar::from_f64(t1),
                    expiry: TapeVar::from_f64(expiry),
                    rate: TapeVar::from_f64(0.05),
                    div_yield: TapeVar::from_f64(0.02),
                    vol: TapeVar::from_f64(vol),
                })
                .unwrap();
            let grad = TapeScope::gradient_from(put_tv);

            let exp_val = 100.0 * (-0.05 * expiry).exp();
            let exp_dk = (-0.05 * expiry).exp();
            assert!(put_d.all_lanes_finite() && put_d2.all_lanes_finite());
            assert_rel_close(put_d2.val, exp_val, 1e-13, 1e-13, &format!("{label} val"));
            assert_rel_close(put_d2.d1[1], exp_dk, 1e-14, 1e-14, &format!("{label} dK"));
            assert!(
                put_d2.d1[0] < 0.0 && put_d2.d1[0] >= -(-0.02 * expiry).exp() - 1e-12,
                "{label} dS out of bounds: {}",
                put_d2.d1[0]
            );
            assert_rel_close(
                put_d2.d1[0],
                put_d.d[0],
                1e-14,
                1e-14,
                &format!("{label} dS"),
            );
            assert_rel_close(put_d2.d2[0][0], 0.0, 0.0, 1e-15, &format!("{label} d2S"));
            assert_rel_close(
                grad.get(s_tv.idx as usize),
                put_d2.d1[0],
                1e-13,
                1e-13,
                &format!("{label} TapeVar dS"),
            );
            assert_rel_close(
                grad.get(k_tv.idx as usize),
                exp_dk,
                1e-14,
                1e-14,
                &format!("{label} TapeVar dK"),
            );

            // Deep-OTM Fixed Call at tiny spot must be exact 0 with finite zero derivatives.
            let otm_call =
                price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
                    option_type: OptionType::Call,
                    spot: Dual2::<1>::variable(tiny_s, 0),
                    strike: Dual2::<1>::from_value(100.0),
                    lookback_start: Dual2::<1>::from_value(t1),
                    expiry: Dual2::<1>::from_value(expiry),
                    rate: Dual2::<1>::from_value(0.05),
                    div_yield: Dual2::<1>::from_value(0.02),
                    vol: Dual2::<1>::from_value(vol),
                })
                .unwrap();
            assert_eq!(otm_call.val, 0.0);
            assert_eq!(otm_call.d1[0], 0.0);
            assert_eq!(otm_call.d2[0][0], 0.0);

            // Deep-OTM Fixed Put at tiny strike must be exact 0 with finite zero derivatives.
            let otm_put =
                price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
                    option_type: OptionType::Put,
                    spot: Dual2::<1>::from_value(100.0),
                    strike: Dual2::<1>::variable(tiny_s, 0),
                    lookback_start: Dual2::<1>::from_value(t1),
                    expiry: Dual2::<1>::from_value(expiry),
                    rate: Dual2::<1>::from_value(0.05),
                    div_yield: Dual2::<1>::from_value(0.02),
                    vol: Dual2::<1>::from_value(vol),
                })
                .unwrap();
            assert_eq!(otm_put.val, 0.0);
            assert_eq!(otm_put.d1[0], 0.0);
            assert_eq!(otm_put.d2[0][0], 0.0);
        }
    }

    // 3. Active tiny minmax Floating Call & tiny spot Floating Put across t1 in {0, 0.5, 1}.
    for &t1 in &[0.0_f64, 0.5, expiry] {
        for &lam in &[1.0_f64, 1.05] {
            for &tiny_m in &[1e-300_f64, 1e-200, 1e-160] {
                let label = format!("float_call t1={t1} lam={lam} m={tiny_m:e}");
                let fl_d = price_continuous_partial_floating_lookback(
                    &ContinuousPartialFloatingLookbackSpec {
                        option_type: OptionType::Call,
                        spot: Dual::<3>::variable(100.0, 1),
                        minmax: Dual::<3>::variable(tiny_m, 0),
                        lambda: Dual::<3>::variable(lam, 2),
                        lookback_end: Dual::<3>::from_value(t1),
                        expiry: Dual::<3>::from_value(expiry),
                        rate: Dual::<3>::from_value(0.05),
                        div_yield: Dual::<3>::from_value(0.02),
                        vol: Dual::<3>::from_value(vol),
                    },
                )
                .unwrap();
                let fl_d2 = price_continuous_partial_floating_lookback(
                    &ContinuousPartialFloatingLookbackSpec {
                        option_type: OptionType::Call,
                        spot: Dual2::<3>::variable(100.0, 1),
                        minmax: Dual2::<3>::variable(tiny_m, 0),
                        lambda: Dual2::<3>::variable(lam, 2),
                        lookback_end: Dual2::<3>::from_value(t1),
                        expiry: Dual2::<3>::from_value(expiry),
                        rate: Dual2::<3>::from_value(0.05),
                        div_yield: Dual2::<3>::from_value(0.02),
                        vol: Dual2::<3>::from_value(vol),
                    },
                )
                .unwrap();

                let _guard = TapeScope::guard();
                let (m_tv, s_tv, l_tv) = TapeScope::with_active(|t| {
                    (t.variable(tiny_m), t.variable(100.0), t.variable(lam))
                });
                let fl_tv = price_continuous_partial_floating_lookback(
                    &ContinuousPartialFloatingLookbackSpec {
                        option_type: OptionType::Call,
                        spot: s_tv,
                        minmax: m_tv,
                        lambda: l_tv,
                        lookback_end: TapeVar::from_f64(t1),
                        expiry: TapeVar::from_f64(expiry),
                        rate: TapeVar::from_f64(0.05),
                        div_yield: TapeVar::from_f64(0.02),
                        vol: TapeVar::from_f64(vol),
                    },
                )
                .unwrap();
                let grad = TapeScope::gradient_from(fl_tv);

                let exp_dr = (-0.05 * expiry).exp();
                let exp_dq = (-0.02 * expiry).exp();
                let exp_val = 100.0 * exp_dq - lam * tiny_m * exp_dr;
                let exp_dm = -lam * exp_dr;
                assert!(fl_d.all_lanes_finite() && fl_d2.all_lanes_finite());
                assert_rel_close(fl_d2.val, exp_val, 1e-14, 1e-14, &format!("{label} val"));
                assert_rel_close(fl_d.d[0], exp_dm, 1e-14, 1e-14, &format!("{label} Dual dm"));
                assert_rel_close(fl_d2.d1[0], exp_dm, 1e-14, 1e-14, &format!("{label} d2 dm"));
                assert_rel_close(fl_d2.d1[1], exp_dq, 1e-14, 1e-14, &format!("{label} d2 dS"));
                assert_rel_close(fl_d2.d2[0][0], 0.0, 0.0, 1e-15, &format!("{label} d2 d2m"));
                assert_rel_close(
                    fl_d2.d2[0][2],
                    -exp_dr,
                    1e-14,
                    1e-14,
                    &format!("{label} d2 d2mdlam"),
                );
                assert_rel_close(
                    grad.get(m_tv.idx as usize),
                    exp_dm,
                    1e-14,
                    1e-14,
                    &format!("{label} TapeVar dm"),
                );
                assert_rel_close(
                    grad.get(s_tv.idx as usize),
                    exp_dq,
                    1e-14,
                    1e-14,
                    &format!("{label} TapeVar dS"),
                );
            }
        }

        // Deep-ITM Floating Put with active tiny spot.
        let fl_put =
            price_continuous_partial_floating_lookback(&ContinuousPartialFloatingLookbackSpec {
                option_type: OptionType::Put,
                spot: Dual2::<2>::variable(1e-200, 0),
                minmax: Dual2::<2>::variable(100.0, 1),
                lambda: Dual2::<2>::from_value(0.95),
                lookback_end: Dual2::<2>::from_value(t1),
                expiry: Dual2::<2>::from_value(expiry),
                rate: Dual2::<2>::from_value(0.05),
                div_yield: Dual2::<2>::from_value(0.02),
                vol: Dual2::<2>::from_value(vol),
            })
            .unwrap();
        assert!(fl_put.all_lanes_finite());
        assert_rel_close(
            fl_put.val,
            95.0 * (-0.05 * expiry).exp(),
            1e-14,
            1e-14,
            &format!("float_put t1={t1} val"),
        );
        assert_rel_close(
            fl_put.d1[0],
            -(-0.02 * expiry).exp(),
            1e-14,
            1e-14,
            &format!("float_put t1={t1} dS"),
        );
        assert_rel_close(
            fl_put.d1[1],
            0.95 * (-0.05 * expiry).exp(),
            1e-14,
            1e-14,
            &format!("float_put t1={t1} dm"),
        );
        assert_eq!(fl_put.d2[0][0], 0.0);
    }
}

#[test]
fn exp_bvn_jets_tiny_complement_smooth_dual2_across_cutoff() {
    // Valid finite-discount regime with c_u = sqrt(t1 / T) = 1e-12:
    // removing the complement <= 1e-12 step keeps Dual2 d2V/dr2 smooth across |x| = 0.025.
    let spot = 100.0_f64;
    let strike = 100.0_f64;
    let t1 = 2e-15_f64;
    let expiry = 2e9_f64;
    let vol = 1e-5_f64;
    let q0 = 1e-10_f64;
    let x_pairs = [(-0.02501_f64, -0.02499_f64), (0.02499_f64, 0.02501_f64)];

    for option_type in [OptionType::Call, OptionType::Put] {
        for &(x_lo, x_hi) in &x_pairs {
            let eval_fx = |x: f64| {
                let r = q0 + 0.5 * vol * vol * x;
                price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
                    option_type,
                    spot: Dual2::<2>::from_value(spot),
                    strike: Dual2::<2>::from_value(strike),
                    lookback_start: Dual2::<2>::from_value(t1),
                    expiry: Dual2::<2>::from_value(expiry),
                    rate: Dual2::<2>::variable(r, 0),
                    div_yield: Dual2::<2>::variable(q0, 1),
                    vol: Dual2::<2>::from_value(vol),
                })
                .unwrap()
            };
            let fx_lo = eval_fx(x_lo);
            let fx_hi = eval_fx(x_hi);
            let eval_fx0 = |x: f64| {
                let r = q0 + 0.5 * vol * vol * x;
                price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
                    option_type,
                    spot: Dual2::<2>::from_value(spot),
                    strike: Dual2::<2>::from_value(strike),
                    lookback_start: Dual2::<2>::from_value(0.0),
                    expiry: Dual2::<2>::from_value(expiry),
                    rate: Dual2::<2>::variable(r, 0),
                    div_yield: Dual2::<2>::variable(q0, 1),
                    vol: Dual2::<2>::from_value(vol),
                })
                .unwrap()
            };
            let ref_lo = eval_fx0(x_lo);
            assert!(fx_lo.all_lanes_finite() && fx_hi.all_lanes_finite());
            assert_rel_close(
                fx_lo.d2[0][0],
                ref_lo.d2[0][0],
                1e-6,
                1e-2,
                &format!("c_u=1e-12 fixed {option_type:?} x={x_lo} d2V/dr2 vs t1=0"),
            );
            assert_rel_close(
                fx_hi.d2[0][0],
                fx_lo.d2[0][0],
                1e-3,
                1e-2,
                &format!("c_u=1e-12 fixed {option_type:?} x={x_lo}->{x_hi} d2V/dr2"),
            );
            assert_rel_close(
                fx_hi.d2[1][1],
                fx_lo.d2[1][1],
                1e-3,
                1e-2,
                &format!("c_u=1e-12 fixed {option_type:?} x={x_lo}->{x_hi} d2V/dq2"),
            );

            let eval_fl = |x: f64| {
                let r = q0 + 0.5 * vol * vol * x;
                price_continuous_partial_floating_lookback(&ContinuousPartialFloatingLookbackSpec {
                    option_type,
                    spot: Dual2::<2>::from_value(spot),
                    minmax: Dual2::<2>::from_value(strike),
                    lambda: Dual2::<2>::from_value(1.0),
                    lookback_end: Dual2::<2>::from_value(t1),
                    expiry: Dual2::<2>::from_value(expiry),
                    rate: Dual2::<2>::variable(r, 0),
                    div_yield: Dual2::<2>::variable(q0, 1),
                    vol: Dual2::<2>::from_value(vol),
                })
                .unwrap()
            };
            let fl_lo = eval_fl(x_lo);
            let fl_hi = eval_fl(x_hi);
            assert!(fl_lo.all_lanes_finite() && fl_hi.all_lanes_finite());
            assert_rel_close(
                fl_hi.d2[0][0],
                fl_lo.d2[0][0],
                1e-3,
                1e-2,
                &format!("c_u=1e-12 floating {option_type:?} x={x_lo}->{x_hi} d2V/dr2"),
            );
            assert_rel_close(
                fl_hi.d2[1][1],
                fl_lo.d2[1][1],
                1e-3,
                1e-2,
                &format!("c_u=1e-12 floating {option_type:?} x={x_lo}->{x_hi} d2V/dq2"),
            );
        }
    }

    // Verify rotated BVN Hessian (|rho| > 0.5) including active rho cross-terms (d2V/dt1^2, d2V/dSdt1, d2V/drdt1)
    // against central finite differences for both Fixed and Floating Call & Put.
    let (s0, k0, t1_0, t_0, r0, q_0, v0) = (100.0, 98.0, 0.75, 1.0, 0.05, 0.02, 0.20);
    let (hs, hr, ht) = (1e-3, 1e-4, 1e-4);
    for option_type in [OptionType::Call, OptionType::Put] {
        let eval_fx_f64 = |s: f64, r: f64, t1v: f64| {
            price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
                option_type,
                spot: s,
                strike: k0,
                lookback_start: t1v,
                expiry: t_0,
                rate: r,
                div_yield: q_0,
                vol: v0,
            })
            .unwrap()
        };
        let fx_d2 = price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
            option_type,
            spot: Dual2::<3>::variable(s0, 0),
            strike: Dual2::<3>::from_value(k0),
            lookback_start: Dual2::<3>::variable(t1_0, 2),
            expiry: Dual2::<3>::from_value(t_0),
            rate: Dual2::<3>::variable(r0, 1),
            div_yield: Dual2::<3>::from_value(q_0),
            vol: Dual2::<3>::from_value(v0),
        })
        .unwrap();
        let f0 = eval_fx_f64(s0, r0, t1_0);
        let fd_d2t1 = (eval_fx_f64(s0, r0, t1_0 + ht) - 2.0 * f0 + eval_fx_f64(s0, r0, t1_0 - ht))
            / (ht * ht);
        let fd_d2st1 = (eval_fx_f64(s0 + hs, r0, t1_0 + ht)
            - eval_fx_f64(s0 + hs, r0, t1_0 - ht)
            - eval_fx_f64(s0 - hs, r0, t1_0 + ht)
            + eval_fx_f64(s0 - hs, r0, t1_0 - ht))
            / (4.0 * hs * ht);
        let fd_d2rt1 = (eval_fx_f64(s0, r0 + hr, t1_0 + ht)
            - eval_fx_f64(s0, r0 + hr, t1_0 - ht)
            - eval_fx_f64(s0, r0 - hr, t1_0 + ht)
            + eval_fx_f64(s0, r0 - hr, t1_0 - ht))
            / (4.0 * hr * ht);
        assert_rel_close(
            fx_d2.d2[2][2],
            fd_d2t1,
            1e-4,
            1e-4,
            &format!("fixed {option_type:?} d2V/dt1^2"),
        );
        assert_rel_close(
            fx_d2.d2[0][2],
            fd_d2st1,
            1e-4,
            1e-4,
            &format!("fixed {option_type:?} d2V/dSdt1"),
        );
        assert_rel_close(
            fx_d2.d2[1][2],
            fd_d2rt1,
            1e-4,
            1e-4,
            &format!("fixed {option_type:?} d2V/drdt1"),
        );

        let ext0 = if option_type.is_call() { 95.0 } else { 105.0 };
        let lam0 = if option_type.is_call() { 1.02 } else { 0.98 };
        let eval_fl_f64 = |s: f64, r: f64, t1v: f64| {
            price_continuous_partial_floating_lookback(&ContinuousPartialFloatingLookbackSpec {
                option_type,
                spot: s,
                minmax: ext0,
                lambda: lam0,
                lookback_end: t1v,
                expiry: t_0,
                rate: r,
                div_yield: q_0,
                vol: v0,
            })
            .unwrap()
        };
        let fl_d2 =
            price_continuous_partial_floating_lookback(&ContinuousPartialFloatingLookbackSpec {
                option_type,
                spot: Dual2::<3>::variable(s0, 0),
                minmax: Dual2::<3>::from_value(ext0),
                lambda: Dual2::<3>::from_value(lam0),
                lookback_end: Dual2::<3>::variable(t1_0, 2),
                expiry: Dual2::<3>::from_value(t_0),
                rate: Dual2::<3>::variable(r0, 1),
                div_yield: Dual2::<3>::from_value(q_0),
                vol: Dual2::<3>::from_value(v0),
            })
            .unwrap();
        let g0 = eval_fl_f64(s0, r0, t1_0);
        let fd_fl_d2t1 = (eval_fl_f64(s0, r0, t1_0 + ht) - 2.0 * g0
            + eval_fl_f64(s0, r0, t1_0 - ht))
            / (ht * ht);
        let fd_fl_d2st1 = (eval_fl_f64(s0 + hs, r0, t1_0 + ht)
            - eval_fl_f64(s0 + hs, r0, t1_0 - ht)
            - eval_fl_f64(s0 - hs, r0, t1_0 + ht)
            + eval_fl_f64(s0 - hs, r0, t1_0 - ht))
            / (4.0 * hs * ht);
        let fd_fl_d2rt1 = (eval_fl_f64(s0, r0 + hr, t1_0 + ht)
            - eval_fl_f64(s0, r0 + hr, t1_0 - ht)
            - eval_fl_f64(s0, r0 - hr, t1_0 + ht)
            + eval_fl_f64(s0, r0 - hr, t1_0 - ht))
            / (4.0 * hr * ht);
        assert_rel_close(
            fl_d2.d2[2][2],
            fd_fl_d2t1,
            1e-4,
            1e-4,
            &format!("floating {option_type:?} d2V/dt1^2"),
        );
        assert_rel_close(
            fl_d2.d2[0][2],
            fd_fl_d2st1,
            1e-4,
            1e-4,
            &format!("floating {option_type:?} d2V/dSdt1"),
        );
        assert_rel_close(
            fl_d2.d2[1][2],
            fd_fl_d2rt1,
            1e-4,
            1e-4,
            &format!("floating {option_type:?} d2V/drdt1"),
        );
    }
}
