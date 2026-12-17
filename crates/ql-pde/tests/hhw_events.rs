use HhwExercise::{American, Bermudan, European};
use ql_curves::FlatForwardCurve;
use ql_pde::price_hhw_strike_strip;
use ql_pde::{
    HhwCashDividend, HhwDynamics, HhwExercise, HhwFdConfig, HhwOption, PdeError, price_hhw_option,
};
use ql_time::Date;

const EX: f64 = 179. / 365.;

fn market() -> HhwDynamics {
    HhwDynamics {
        spot: 100.,
        v0: 0.04,
        theta: 0.04,
        kappa: 1.5,
        vol_of_vol: 0.5,
        rate_reversion: 0.12,
        rate_vol: 0.025,
        rho_sv: -0.65,
        rho_sr: 0.2,
        rho_vr: 0.,
    }
}
fn grid(nx: usize, nv: usize, nr: usize, nt: usize) -> HhwFdConfig {
    HhwFdConfig {
        nx,
        nv,
        nr,
        nt,
        damping_steps: 2,
    }
}
fn curves() -> (FlatForwardCurve, FlatForwardCurve) {
    (
        FlatForwardCurve::new(Date::EPOCH, 0.05),
        FlatForwardCurve::new(Date::EPOCH, 0.0),
    )
}
fn cash(time: f64, amount: f64) -> HhwCashDividend {
    HhwCashDividend { time, amount }
}
fn terms() -> HhwOption<'static> {
    HhwOption {
        strike: 95.,
        expiry: 1.,
        is_call: true,
        exercise: European,
        dividends: &[],
    }
}
fn solve(m: &HhwDynamics, c: &HhwFdConfig, o: &HhwOption) -> Result<f64, PdeError> {
    let (r, q) = curves();
    Ok(price_hhw_option(m, c, o, &r, &q)?.price)
}
fn close(x: f64, y: f64, tol: f64) {
    assert!(
        (x - y).abs() < tol,
        "price {x}, expected {y}, tolerance {tol}"
    );
}

#[test]
fn cash_pullback_precedes_the_pre_dividend_exercise_right() {
    // Independent conditional integration of one normal variate: the post-dividend
    // continuation is a Black value at (S-D)^+ and exercise sees pre-dividend S.
    let m = HhwDynamics {
        vol_of_vol: 0.,
        rate_vol: 0.,
        ..market()
    };
    let c = grid(201, 1, 1, 90);
    let ds = [cash(EX, 12.)];
    for (is_call, european, bermudan) in [
        (true, 6.596791686347869, 10.023788571625165),
        (false, 8.6729186757592, 8.6729186757592),
    ] {
        let o = HhwOption {
            is_call,
            dividends: &ds,
            ..terms()
        };
        for (exercise, reference) in [(European, european), (Bermudan(&[EX]), bermudan)] {
            let option = HhwOption { exercise, ..o };
            close(solve(&m, &c, &option).unwrap(), reference, 0.014);
        }
    }
}

#[test]
fn three_factor_cash_and_exercise_prices_match_full_slice_reference() {
    // QuantLib HHW HV at 192x56x32, 96 steps. Its cash jump was applied to
    // every (variance,rate) line in the reference; the unmodified C++ handler
    // only shifts boundary slices. The S and T meshes here are different.
    let c = grid(61, 19, 13, 36);
    let ds = [cash(EX, 12.)];
    let m = market();
    for (call, expected) in [
        (true, [5.69044, 10.13351, 10.13367]),
        (false, [7.76304, 7.76324, 8.44984]),
    ] {
        let base = HhwOption {
            is_call: call,
            dividends: &ds,
            ..terms()
        };
        let vals = [European, Bermudan(&[EX]), American { from: 0. }].map(|exercise| {
            let opt = HhwOption { exercise, ..base };
            solve(&m, &c, &opt).unwrap()
        });
        for (v, r) in vals.into_iter().zip(expected) {
            close(v, r, 0.11);
        }
        assert!(
            vals[2] + 0.005 >= vals[1] && vals[1] + 0.005 >= vals[0],
            "{vals:?}"
        );
    }

    let vanilla_put = HhwOption {
        is_call: false,
        ..terms()
    };
    let [full, delayed, eur] = [
        American { from: 0. },
        American { from: 180. / 365. },
        European,
    ]
    .map(|exercise| {
        let opt = HhwOption {
            exercise,
            ..vanilla_put
        };
        solve(&m, &c, &opt).unwrap()
    });
    assert!(full > delayed && delayed > eur);
    close(full, 4.088019, 0.07);
    close(delayed, 4.058949, 0.07);
    close(eur, 3.845881, 0.07);
}

#[test]
fn valuation_and_terminal_jumps_use_absorbing_zero_and_apply_once() {
    let c = grid(45, 13, 11, 24);
    let m = market();
    let initial_cash = [cash(0., 12.)];
    let date_zero = HhwOption {
        expiry: 0.,
        strike: 75.,
        dividends: &initial_cash,
        ..terms()
    };
    close(solve(&m, &c, &date_zero).unwrap(), 13., 1e-13);
    close(
        solve(
            &m,
            &c,
            &HhwOption {
                exercise: Bermudan(&[0.]),
                ..date_zero
            },
        )
        .unwrap(),
        25.,
        1e-13,
    );

    // Immediate knockout of the equity turns the stochastic-rate put into a
    // zero-coupon bond paying K, not a constant K at valuation.
    let big_cash = [cash(0., 150.)];
    let put = HhwOption {
        is_call: false,
        dividends: &big_cash,
        ..terms()
    };
    close(solve(&m, &c, &put).unwrap(), 95. * (-0.05_f64).exp(), 0.001);
    // A dividend at maturity must hit the terminal payoff even with no early rights.
    let m = HhwDynamics {
        v0: 0.,
        theta: 0.,
        vol_of_vol: 0.,
        rate_vol: 0.,
        ..m
    };
    let last = [cash(1., 12.)];
    let o = HhwOption {
        strike: 90.,
        dividends: &last,
        ..terms()
    };
    close(
        solve(&m, &c, &o).unwrap(),
        100. - 102. * (-0.05_f64).exp(),
        1e-12,
    );
    close(
        solve(
            &m,
            &c,
            &HhwOption {
                exercise: Bermudan(&[1.]),
                ..o
            },
        )
        .unwrap(),
        100. - 90. * (-0.05_f64).exp(),
        1e-12,
    );
}

#[test]
fn schedules_reject_invalid_times_or_amounts() {
    let m = market();
    let c = HhwFdConfig::default();
    for exercise in [
        Bermudan(&[0.5, 0.25]),
        Bermudan(&[EX, EX]),
        Bermudan(&[f64::NAN]),
        American { from: 1.01 },
    ] {
        assert!(
            solve(
                &m,
                &c,
                &HhwOption {
                    exercise,
                    ..terms()
                }
            )
            .is_err()
        );
    }
    let div = |time, amount| HhwCashDividend { time, amount };
    for ds in [
        vec![div(EX, 0.), div(EX, 1.)],
        vec![div(1., 1.), div(0., 2.)],
        vec![div(-0.01, 1.)],
        vec![div(EX, -0.01)],
        vec![div(EX, f64::NAN)],
    ] {
        assert!(
            solve(
                &m,
                &c,
                &HhwOption {
                    dividends: &ds,
                    ..terms()
                }
            )
            .is_err()
        );
    }
}

#[test]
fn no_cash_jumps_do_not_change_market_or_early_exercise_floor() {
    let m = market();
    let g = grid(41, 13, 9, 24);
    let e = solve(&m, &g, &terms()).unwrap();
    let zero = [cash(0.127, 0.)];
    assert_eq!(
        solve(
            &m,
            &g,
            &HhwOption {
                dividends: &zero,
                ..terms()
            }
        )
        .unwrap(),
        e
    );
    let o = HhwOption {
        strike: 300.,
        is_call: false,
        exercise: American { from: 0. },
        ..terms()
    };
    assert!(solve(&m, &g, &o).unwrap() >= o.strike - m.spot);
}

#[test]
fn homogeneous_strike_strip_matches_black_values_and_preserves_request_order() {
    let m = HhwDynamics {
        vol_of_vol: 0.,
        rate_vol: 0.,
        ..market()
    };
    let g = grid(193, 1, 1, 96);
    let (r, q) = curves();
    let opt = HhwOption {
        is_call: false,
        ..terms()
    };
    let strikes = [95., 85., 115., 95.];
    let results = price_hhw_strike_strip(&m, &g, &opt, &strikes, &r, &q).unwrap();
    let mut scaled = m;
    scaled.spot *= 2.;
    let opt2 = HhwOption {
        strike: 2. * opt.strike,
        ..opt
    };
    let double =
        price_hhw_strike_strip(&scaled, &g, &opt2, &strikes.map(|k| 2. * k), &r, &q).unwrap();
    assert_eq!(results[0], results[3]);
    for ((v, k), v2) in results.iter().zip(strikes).zip(double) {
        let df = (-0.05_f64).exp();
        let vol = 0.2;
        let d1 = ((m.spot / k).ln() + 0.05 + 0.5 * vol * vol) / vol;
        let d2 = d1 - vol;
        let n1 = ql_math::norm_cdf(-d1);
        let n2 = ql_math::norm_cdf(-d2);
        let density = ql_math::norm_pdf(d1);
        close(v.price, k * df * n2 - m.spot * n1, 0.004);
        close(v.delta, -n1, 0.0002);
        close(v.gamma, density / (m.spot * vol), 0.0002);
        close(
            v.theta.unwrap(),
            -0.5 * m.spot * density * vol + 0.05 * k * df * n2,
            0.012,
        );
        close(v2.price, 2. * v.price, 2e-12);
        close(v2.delta, v.delta, 2e-12);
        close(v2.gamma, 0.5 * v.gamma, 2e-12);
        close(v2.theta.unwrap(), 2. * v.theta.unwrap(), 2e-11);
    }
    let dividend = [cash(EX, 12.)];
    assert!(
        price_hhw_strike_strip(
            &m,
            &g,
            &HhwOption {
                dividends: &dividend,
                ..opt
            },
            &strikes,
            &r,
            &q
        )
        .is_err()
    );
    assert!(price_hhw_strike_strip(&m, &g, &opt, &[0.], &r, &q).is_err());
    let o = HhwOption {
        dividends: &[cash(0., 1.)],
        ..opt
    };
    assert_eq!(price_hhw_option(&m, &g, &o, &r, &q).unwrap().theta, None);
    let o = HhwOption {
        exercise: Bermudan(&[0.]),
        ..opt
    };
    assert!(
        price_hhw_strike_strip(&m, &g, &o, &strikes, &r, &q)
            .unwrap()
            .iter()
            .all(|v| v.theta.is_none())
    );
}

#[test]
fn hhw_cached_bermudan_matches_singles_and_cpp() {
    let m = market();
    let g = grid(73, 22, 13, 36);
    let (r, q) = curves();
    let opt = HhwOption {
        is_call: false,
        exercise: Bermudan(&[EX, 1.]),
        ..terms()
    };
    let strikes = [95., 85., 115.];
    let vals = price_hhw_strike_strip(&m, &g, &opt, &strikes, &r, &q).unwrap();
    // Compiled QuantLib deb55dc cached no-dividend Bermudan prices, same terms.
    for ((k, a), reference) in strikes.into_iter().zip(vals).zip([3.9765, 2.0096, 13.6942]) {
        let direct = price_hhw_option(&m, &g, &HhwOption { strike: k, ..opt }, &r, &q).unwrap();
        close(a.price, reference, 0.034);
        close(a.price, direct.price, 0.004);
        close(a.delta, direct.delta, 0.002);
        close(a.gamma, direct.gamma, 0.003);
        close(a.theta.unwrap(), direct.theta.unwrap(), 0.018);
    }
}

#[test]
fn exercise_snapshot_readout_cannot_undershoot_intrinsic() {
    let m = market();
    let g = grid(49, 15, 9, 24);
    let (r, q) = curves();
    let opt = HhwOption {
        is_call: false,
        exercise: American { from: 0. },
        ..terms()
    };
    let v = price_hhw_strike_strip(&m, &g, &opt, &[95., 85., 115.], &r, &q).unwrap()[2];
    let h = 0.99 / 365.;
    assert!(v.price >= 15.0);
    assert!(v.price + h * v.theta.unwrap() >= 15. - 1e-12);
    let deterministic = HhwDynamics {
        v0: 0.,
        theta: 0.,
        vol_of_vol: 0.,
        rate_vol: 0.,
        ..m
    };
    let cash = price_hhw_strike_strip(&deterministic, &g, &opt, &[115.], &r, &q).unwrap()[0];
    assert_eq!(
        (cash.price, cash.delta, cash.gamma, cash.theta),
        (15., -1., 0., Some(0.))
    );
}

#[test]
fn liquidation_exactly_at_cash_dividend_has_a_delta_kink() {
    use ql_curves::FlatForwardCurve;
    use ql_time::Date;
    let zero = FlatForwardCurve::new(Date::EPOCH, 0.);
    let m = HhwDynamics {
        v0: 0.,
        theta: 0.,
        rate_vol: 0.,
        ..market()
    };
    let cash = [HhwCashDividend {
        time: 1.,
        amount: m.spot,
    }];
    let opt = HhwOption {
        strike: 80.,
        expiry: 1.,
        is_call: false,
        exercise: HhwExercise::European,
        dividends: &cash,
    };
    let p = price_hhw_option(&m, &HhwFdConfig::default(), &opt, &zero, &zero).unwrap();
    assert_eq!(p.price, 80.);
    assert_eq!(p.delta, -0.5);
    assert!(p.gamma.is_nan());
}

#[test]
fn ikonen_toivanen_lcp_achieves_second_order_temporal_convergence_and_bounds() {
    use ql_pde::{
        HhwAmericanMethod, price_hhw_option_with_method, price_hhw_strike_strip_with_method,
    };

    let (r, q) = curves();
    let m_3d = market();
    let put = HhwOption {
        strike: 100.,
        expiry: 1.,
        is_call: false,
        exercise: American { from: 0. },
        dividends: &[],
    };
    let euro_put = HhwOption {
        exercise: European,
        ..put
    };

    // 1. Fixed spatial mesh temporal refinement: verify O(dt^2) for Ikonen-Toivanen vs O(dt) for Projection.
    let m_2d = HhwDynamics {
        rate_vol: 0.,
        ..m_3d
    };
    let ref_cfg = grid(61, 17, 1, 256);
    let ref_it = price_hhw_option_with_method(
        &m_2d,
        &ref_cfg,
        &put,
        HhwAmericanMethod::IkonenToivanen,
        &r,
        &q,
    )
    .unwrap()
    .price;
    let mut errs_it = Vec::new();
    let mut errs_proj = Vec::new();
    for nt in [16, 32, 64] {
        let c = grid(61, 17, 1, nt);
        let p_it = price_hhw_option_with_method(
            &m_2d,
            &c,
            &put,
            HhwAmericanMethod::IkonenToivanen,
            &r,
            &q,
        )
        .unwrap()
        .price;
        let p_proj =
            price_hhw_option_with_method(&m_2d, &c, &put, HhwAmericanMethod::Projection, &r, &q)
                .unwrap()
                .price;
        errs_it.push((p_it - ref_it).abs());
        errs_proj.push((p_proj - ref_it).abs());
    }
    // Second-order temporal convergence: halving dt cuts error by ~4x (order >= 1.7).
    let ratio1 = errs_it[0] / errs_it[1];
    let ratio2 = errs_it[1] / errs_it[2];
    assert!(
        ratio1 > 3.2 && ratio2 > 3.2,
        "expected O(dt^2) ratios > 3.2, got {ratio1:.2}, {ratio2:.2}, errs_it={errs_it:?}, errs_proj={errs_proj:?}"
    );
    for (it_e, proj_e) in errs_it.iter().zip(&errs_proj) {
        assert!(
            it_e < proj_e,
            "Ikonen-Toivanen error {it_e} should beat Projection {proj_e}"
        );
    }

    // 2. Full 3D HHW temporal convergence and strike-strip obstacle/premium bounds.
    let ref_3d = price_hhw_option_with_method(
        &m_3d,
        &grid(45, 13, 9, 256),
        &put,
        HhwAmericanMethod::IkonenToivanen,
        &r,
        &q,
    )
    .unwrap()
    .price;
    let mut errs_3d_it = Vec::new();
    let mut errs_3d_proj = Vec::new();
    for nt in [16, 32, 64] {
        let p_it = price_hhw_option_with_method(
            &m_3d,
            &grid(45, 13, 9, nt),
            &put,
            HhwAmericanMethod::IkonenToivanen,
            &r,
            &q,
        )
        .unwrap()
        .price;
        let p_proj = price_hhw_option_with_method(
            &m_3d,
            &grid(45, 13, 9, nt),
            &put,
            HhwAmericanMethod::Projection,
            &r,
            &q,
        )
        .unwrap()
        .price;
        errs_3d_it.push((p_it - ref_3d).abs());
        errs_3d_proj.push((p_proj - ref_3d).abs());
    }
    let r3d_1 = errs_3d_it[0] / errs_3d_it[1];
    let r3d_2 = errs_3d_it[1] / errs_3d_it[2];
    assert!(
        r3d_1 > 2.6
            && r3d_2 > 2.75
            && r3d_2 > r3d_1
            && errs_3d_it[0] * 4. < errs_3d_proj[0]
            && errs_3d_it[2] * 5. < errs_3d_proj[2],
        "3D HHW LCP temporal convergence: r1={r3d_1:.2}, r2={r3d_2:.2}, it={errs_3d_it:?}, proj={errs_3d_proj:?}"
    );

    let g = grid(61, 19, 11, 32);
    let strikes = [60., 80., 95., 100., 115., 140., 200.];
    let am_strip = price_hhw_strike_strip_with_method(
        &m_3d,
        &g,
        &put,
        &strikes,
        HhwAmericanMethod::IkonenToivanen,
        &r,
        &q,
    )
    .unwrap();
    let eu_strip = price_hhw_strike_strip(&m_3d, &g, &euro_put, &strikes, &r, &q).unwrap();
    let df_r = (-0.05_f64).exp();
    for ((&k, am), eu) in strikes.iter().zip(&am_strip).zip(&eu_strip) {
        let intrinsic = (k - m_3d.spot).max(0.);
        assert!(
            am.price >= intrinsic,
            "u < g at K={k}: {} < {intrinsic}",
            am.price
        );
        assert!(
            am.price + 1e-12 >= eu.price,
            "American < European at K={k}: {} < {}",
            am.price,
            eu.price
        );
        // For r > 0, q = 0 (modest rate vol), early exercise premium is bounded by K(1 - df_r) + small rate-vol cushion.
        assert!(
            am.price <= eu.price + k * (1. - df_r) + 0.05 * k,
            "American premium unexpectedly large at K={k}: am={}, eu={}",
            am.price,
            eu.price
        );
    }
    // Strictly positive early-exercise premium for ATM/ITM puts.
    assert!(am_strip[3].price > eu_strip[3].price + 0.1);
    assert!(am_strip[4].price > eu_strip[4].price + 0.5);

    // 3. Deterministic-rate call with q=0 has zero early-exercise premium; with q>0 has positive premium.
    let call_am = HhwOption {
        is_call: true,
        ..put
    };
    let call_eu = HhwOption {
        exercise: European,
        ..call_am
    };
    let c_am = price_hhw_option(&m_2d, &g, &call_am, &r, &q).unwrap().price;
    let c_eu = price_hhw_option(&m_2d, &g, &call_eu, &r, &q).unwrap().price;
    assert!(c_am >= c_eu);
    close(c_am, c_eu, 5e-4);

    let q_pos = FlatForwardCurve::new(Date::EPOCH, 0.06);
    let c_am_q = price_hhw_option(&m_2d, &g, &call_am, &r, &q_pos)
        .unwrap()
        .price;
    let c_eu_q = price_hhw_option(&m_2d, &g, &call_eu, &r, &q_pos)
        .unwrap()
        .price;
    assert!(c_am_q > c_eu_q + 0.1);
}
