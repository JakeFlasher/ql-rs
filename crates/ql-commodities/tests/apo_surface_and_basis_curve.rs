use ql_ad::{ArenaTape, Dual, Real, TapeScope, TapeVar};
use ql_commodities::{
    CommodityApoFixing, CommodityApoModel, CommodityApoObservation, CommodityApoPayoff,
    CommodityApoPeriod, CommodityApoStrikeExtrapolation, CommodityApoSurface,
    CommodityApoSurfaceConfig, CommodityApoTimeExtrapolation, CommodityAverageBasisCurveConfig,
    CommodityAverageBasisPillar, CommodityAverageBasisPriceCurve, CommodityBaseForwardCurve,
    CommodityBasisConvention, CommodityBasisCurveConfig, CommodityBasisInterpolation,
    CommodityBasisPillar, CommodityBasisPriceCurve, CommodityFuturesCurve,
    CommoditySurfaceBasisError, DatedCommodityApo, SeasonalParams,
};
use ql_curves::FlatForwardCurve;
use ql_instruments::OptionType;
use ql_time::{Date, DayCounter};
use ql_vol::{
    AdSabrSmile, OptionPriceSlice, OptionSurfaceStripper, OptionSurfaceStripperConfig,
    StripperVolModel, bachelier_price, black76_price, black76_with_difference,
};

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{label}: got {actual:.15e}, want {expected:.15e}, diff {diff:.3e} > tol {tol:.3e}"
    );
}

// ============================================================================
// 1. CommodityApoSurface Tests
// ============================================================================

#[test]
fn apo_surface_n1_recovers_exact_base_smile_and_stripped_surface() {
    let expiries = [0.25_f64, 0.75, 1.50];
    let moneyness = [0.80_f64, 0.90, 1.00, 1.10, 1.25];
    let r = 0.042_f64;

    let fwd_curve = CommodityBaseForwardCurve::from_futures_curve(
        CommodityFuturesCurve::new(vec![0.25, 0.75, 1.50], vec![74.0, 77.5, 81.2]).unwrap(),
    );

    // Analytical SABR base volatility surface.
    let base_vol_fn = |t: f64, k: f64| -> Result<f64, CommoditySurfaceBasisError> {
        let f = fwd_curve.price(t)?;
        let smile = AdSabrSmile::new(f, t, 0.28 + 0.03 * t, 0.8, -0.30, 0.42);
        Ok(smile.vol(k))
    };

    let periods_n1: Vec<CommodityApoPeriod> = expiries
        .iter()
        .map(|&t| CommodityApoPeriod::single(t))
        .collect();
    let cfg = CommodityApoSurfaceConfig::default().with_beta(0.65);

    let apo_surf = CommodityApoSurface::build(
        &periods_n1,
        &moneyness,
        |t| fwd_curve.price(t),
        |t| Ok((-r * t).exp()),
        base_vol_fn,
        cfg,
    )
    .unwrap();

    for (m_idx, &t) in expiries.iter().enumerate() {
        let sl = apo_surf.slice(m_idx).unwrap();
        let f = fwd_curve.price(t).unwrap();
        assert_close(sl.average_forward, f, 1e-13, "n=1 avg fwd");
        assert_close(sl.discount_factor, (-r * t).exp(), 1e-14, "n=1 df");
        for (l_idx, &m_lvl) in moneyness.iter().enumerate() {
            let k = m_lvl * f;
            let expected = base_vol_fn(t, k).unwrap();
            assert_close(
                sl.implied_vols[l_idx],
                expected,
                1e-13,
                &format!("n=1 slice {m_idx} moneyness {l_idx}"),
            );
            assert_close(
                apo_surf.implied_vol(t, k).unwrap(),
                expected,
                1e-13,
                &format!("n=1 query slice {m_idx} moneyness {l_idx}"),
            );
        }
    }

    // End-to-end integration with StrippedVolSurface from ql-vol: strip -> APO (n=1) -> exact match.
    let price_slices: Vec<OptionPriceSlice<f64>> = expiries
        .iter()
        .map(|&t| {
            let f = fwd_curve.price(t).unwrap();
            let df = (-r * t).exp();
            let calls: Vec<(f64, f64)> = moneyness
                .iter()
                .map(|&m| {
                    let k = m * f;
                    (
                        k,
                        black76_price(f, k, base_vol_fn(t, k).unwrap(), t, df, true),
                    )
                })
                .collect();
            let puts: Vec<(f64, f64)> = moneyness
                .iter()
                .map(|&m| {
                    let k = m * f;
                    (
                        k,
                        black76_price(f, k, base_vol_fn(t, k).unwrap(), t, df, false),
                    )
                })
                .collect();
            OptionPriceSlice::from_parity_regression(t, calls, puts)
        })
        .collect();
    let stripped = OptionSurfaceStripper::default()
        .strip(&price_slices)
        .unwrap();
    let apo_from_stripped = CommodityApoSurface::from_stripped_vol_surface(
        &periods_n1,
        &moneyness,
        &fwd_curve,
        |t| Ok((-r * t).exp()),
        &stripped,
        cfg,
    )
    .unwrap();
    for &t in &expiries {
        let f = fwd_curve.price(t).unwrap();
        for &m_lvl in &moneyness {
            let k = m_lvl * f;
            assert_close(
                apo_from_stripped.implied_vol(t, k).unwrap(),
                stripped.implied_vol(t, k).unwrap(),
                1e-12,
                "from_stripped_vol_surface n=1 exact recovery",
            );
        }
    }
}

#[test]
fn apo_surface_variance_reduction_with_n_and_beta_and_dated_apo_match() {
    let t_exp = 1.0_f64;
    let moneyness = [0.85_f64, 1.00, 1.15];
    let flat_vol = 0.32_f64;
    let r = 0.035_f64;
    let fwd = 80.0_f64;

    // 1. Variance reduction as number of observations n increases (flat vol, beta = 0).
    let mut prev_vol = f64::INFINITY;
    let mut vol_n24 = 0.0_f64;
    for &n in &[1usize, 2, 4, 12, 24] {
        let times: Vec<f64> = (1..=n).map(|j| t_exp * (j as f64) / (n as f64)).collect();
        let period = CommodityApoPeriod::uniform(t_exp, times);
        let surf = CommodityApoSurface::build(
            &[period],
            &moneyness,
            |_| Ok(fwd),
            |t| Ok((-r * t).exp()),
            |_, _| Ok(flat_vol),
            CommodityApoSurfaceConfig::default(),
        )
        .unwrap();
        let atm_vol = surf.implied_vol(t_exp, fwd).unwrap();
        assert!(
            atm_vol < prev_vol,
            "APO vol must decrease strictly as n increases: n={n}, vol={atm_vol}, prev={prev_vol}"
        );
        if n == 1 {
            assert_close(atm_vol, flat_vol, 1e-14, "n=1 flat vol");
        }
        if n == 24 {
            vol_n24 = atm_vol;
        }
        prev_vol = atm_vol;
    }
    // Continuous Asian limit on [0, T] for flat vol is roughly sigma / sqrt(3) ≈ 0.18475.
    let approx_cont = flat_vol / 3.0_f64.sqrt();
    assert!((vol_n24 - approx_cont).abs() < 0.015);

    // 2. Variance reduction as inter-contract decorrelation beta increases.
    let times6: Vec<f64> = (1..=6).map(|j| t_exp * (j as f64) / 6.0).collect();
    let period6 = CommodityApoPeriod::uniform(t_exp, times6);
    let mut prev_beta_vol = f64::INFINITY;
    for &beta in &[0.0_f64, 0.25, 1.0, 3.0, 8.0] {
        let surf = CommodityApoSurface::build(
            std::slice::from_ref(&period6),
            &moneyness,
            |t| Ok(75.0 + 4.0 * t),
            |t| Ok((-r * t).exp()),
            |_, _| Ok(flat_vol),
            CommodityApoSurfaceConfig::default().with_beta(beta),
        )
        .unwrap();
        let atm_vol = surf.implied_vol_by_moneyness(t_exp, 1.0).unwrap();
        assert!(
            atm_vol < prev_beta_vol,
            "APO vol must strictly decrease with beta: beta={beta}, vol={atm_vol}, prev={prev_beta_vol}"
        );
        prev_beta_vol = atm_vol;
    }

    // 3. Cross-check against DatedCommodityApo::price_turnbull_wakeman to machine precision!
    let as_of = Date::from_ymd(2025, 1, 2).unwrap();
    let dc = DayCounter::Act365Fixed;
    let disc = FlatForwardCurve::with_day_counter(as_of, r, dc.clone());
    let obs_dates = [
        (
            Date::from_ymd(2025, 3, 3).unwrap(),
            Date::from_ymd(2025, 4, 2).unwrap(),
            1.0,
            74.0,
            0.30,
        ),
        (
            Date::from_ymd(2025, 5, 2).unwrap(),
            Date::from_ymd(2025, 6, 2).unwrap(),
            2.0,
            76.5,
            0.28,
        ),
        (
            Date::from_ymd(2025, 7, 2).unwrap(),
            Date::from_ymd(2025, 8, 1).unwrap(),
            1.0,
            78.2,
            0.26,
        ),
    ];
    let pay_dt = obs_dates.last().unwrap().0;
    let t_pay = dc.year_fraction(as_of, pay_dt, None, None);

    let mut fixings: Vec<CommodityApoFixing<f64>> = obs_dates
        .iter()
        .map(|&(fd, md, w, f, v)| CommodityApoFixing::future(fd, md, w, f, Some(v)))
        .collect();
    CommodityApoFixing::normalize_weights(&mut fixings).unwrap();

    let observations: Vec<CommodityApoObservation> = obs_dates
        .iter()
        .map(|&(fd, md, w, _, _)| {
            CommodityApoObservation::future(
                dc.year_fraction(as_of, fd, None, None),
                dc.year_fraction(as_of, md, None, None),
                w,
            )
        })
        .collect();
    let period = CommodityApoPeriod::from_observations(t_pay, observations.clone());
    let beta = 0.55_f64;

    let fwd_lookup = |tau: f64| -> Result<f64, CommoditySurfaceBasisError> {
        for (i, obs) in observations.iter().enumerate() {
            if (obs.contract_maturity - tau).abs() < 1e-12 {
                return Ok(obs_dates[i].3);
            }
        }
        Err(CommoditySurfaceBasisError::InvalidInput("unexpected tau"))
    };
    let vol_lookup = |t_fix: f64, _k: f64| -> Result<f64, CommoditySurfaceBasisError> {
        for (i, obs) in observations.iter().enumerate() {
            if (obs.fixing_time - t_fix).abs() < 1e-12 {
                return Ok(obs_dates[i].4);
            }
        }
        Err(CommoditySurfaceBasisError::InvalidInput("unexpected t_fix"))
    };

    let surf = CommodityApoSurface::build(
        &[period],
        &[0.9, 1.0, 1.1],
        fwd_lookup,
        |t| Ok((-r * t).exp()),
        vol_lookup,
        CommodityApoSurfaceConfig::default().with_beta(beta),
    )
    .unwrap();

    let avg_f = surf.average_forward(t_pay).unwrap();
    let strike = 1.0 * avg_f;
    let dated_apo = DatedCommodityApo::new(
        fixings,
        1.0,
        0.0,
        strike,
        1.0,
        OptionType::Call,
        pay_dt,
        CommodityApoPayoff::default(),
        None,
    )
    .unwrap();
    let tw = dated_apo
        .price_turnbull_wakeman(
            as_of,
            &dc,
            &disc,
            &CommodityApoModel::TermFuturesVol {
                decorrelation_beta: beta,
            },
        )
        .unwrap();

    assert_close(
        surf.implied_vol(t_pay, strike).unwrap(),
        tw.effective_vol,
        1e-13,
        "CommodityApoSurface vol vs DatedCommodityApo",
    );
    assert_close(
        surf.price_apo_option(t_pay, strike, true).unwrap(),
        tw.npv,
        1e-12,
        "CommodityApoSurface price vs DatedCommodityApo",
    );
}

#[test]
fn apo_surface_shifted_lognormal_and_2d_interpolation() {
    let p0 = CommodityApoPeriod::uniform(0.5, vec![0.25, 0.5]);
    let p1 = CommodityApoPeriod::uniform(1.5, vec![0.75, 1.125, 1.5]);
    let disp = 15.0_f64;
    let cfg = CommodityApoSurfaceConfig::default()
        .with_beta(0.3)
        .with_displacement(disp)
        .with_strike_extrapolation(CommodityApoStrikeExtrapolation::Linear)
        .with_time_extrapolation(CommodityApoTimeExtrapolation::FlatVariance);

    let surf = CommodityApoSurface::build(
        &[p0, p1],
        &[0.85, 1.00, 1.15],
        |t| Ok(60.0 + 5.0 * t),
        |t| Ok((-0.03 * t).exp()),
        |t, k| Ok(0.24 + 0.02 * t + 0.001 * (k - 65.0).abs()),
        cfg,
    )
    .unwrap();

    // Check shifted-lognormal price vs unshifted Black implied vol roundtrip.
    let t_q = 1.0_f64;
    let fwd_q = surf.average_forward(t_q).unwrap();
    let k_q = 1.05 * fwd_q;
    let df_q = surf.discount_factor(t_q).unwrap();
    let shifted_px = surf.price_apo_option(t_q, k_q, true).unwrap();
    let unshifted_iv = surf.unshifted_black_implied_vol(t_q, k_q).unwrap();
    let repriced = df_q * black76_with_difference(fwd_q, k_q, fwd_q - k_q, unshifted_iv, t_q, true);
    assert_close(
        repriced,
        shifted_px,
        1e-12,
        "shifted -> unshifted Black IV roundtrip",
    );

    // Check FlatVariance time extrapolation beyond 1.5 to 3.0.
    let v_15 = surf.implied_vol_by_moneyness(1.5, 1.0).unwrap();
    let v_30 = surf.implied_vol_by_moneyness(3.0, 1.0).unwrap();
    assert_close(
        v_30,
        v_15 * (1.5_f64 / 3.0).sqrt(),
        1e-13,
        "APO flat variance extrap",
    );
}

// ============================================================================
// 2. CommodityBasisPriceCurve & CommodityAverageBasisPriceCurve Tests
// ============================================================================

#[test]
fn basis_price_curve_conventions_interpolation_and_positivity() {
    let base_fut = CommodityFuturesCurve::from_futures_pillars(
        vec![0.25, 0.75, 1.5],
        &[70.0, 74.0, 78.0],
        SeasonalParams {
            a1: 0.04,
            b1: -0.02,
            a2: 0.0,
            b2: 0.0,
        },
    );
    let base = CommodityBaseForwardCurve::from_futures_curve(base_fut);
    let pillars = vec![
        CommodityBasisPillar::new(0.25, -2.5),
        CommodityBasisPillar::new(0.75, -1.0),
        CommodityBasisPillar::new(1.50, 1.5),
    ];

    // Additive (add_basis = true)
    let add_curve =
        CommodityBasisPriceCurve::from_add_basis(base.clone(), &pillars, true, true).unwrap();
    assert_close(
        add_curve.basis(0.10).unwrap(),
        -2.5,
        1e-14,
        "left flat extrap",
    );
    assert_close(
        add_curve.basis(0.50).unwrap(),
        -1.75,
        1e-14,
        "linear mid basis",
    );
    assert_close(
        add_curve.basis(2.50).unwrap(),
        1.5,
        1e-14,
        "right flat extrap",
    );
    assert_close(
        add_curve.price(0.50).unwrap(),
        base.price(0.50).unwrap() - 1.75,
        1e-13,
        "additive outright price",
    );

    // Subtractive (add_basis = false)
    let sub_curve =
        CommodityBasisPriceCurve::from_add_basis(base.clone(), &pillars, false, true).unwrap();
    assert_close(
        sub_curve.price(0.50).unwrap(),
        base.price(0.50).unwrap() + 1.75,
        1e-13,
        "subtractive outright price",
    );

    // Multiplicative (ratio basis)
    let ratio_pillars = vec![
        CommodityBasisPillar::new(0.25, 0.96),
        CommodityBasisPillar::new(1.25, 1.04),
    ];
    let mult_curve = CommodityBasisPriceCurve::new(
        base.clone(),
        &ratio_pillars,
        CommodityBasisCurveConfig::default()
            .with_convention(CommodityBasisConvention::Multiplicative),
    )
    .unwrap();
    assert_close(
        mult_curve.price(0.75).unwrap(),
        base.price(0.75).unwrap() * 1.0,
        1e-13,
        "multiplicative mid ratio",
    );

    // Positivity enforcement rejects negative local price when enabled, permits when disabled.
    let deep_neg = vec![CommodityBasisPillar::new(0.5, -120.0)];
    assert!(matches!(
        CommodityBasisPriceCurve::from_add_basis(base.clone(), &deep_neg, true, true),
        Err(CommoditySurfaceBasisError::NonPositiveForwardPrice { .. })
    ));
    let allowed_neg =
        CommodityBasisPriceCurve::from_add_basis(base.clone(), &deep_neg, true, false).unwrap();
    assert!(allowed_neg.price(0.5).unwrap() < 0.0);
}

#[test]
fn average_basis_price_curve_exact_repricing_contiguous_overlapping_and_discounted() {
    let base =
        CommodityBaseForwardCurve::linear(vec![0.0, 0.5, 1.0, 2.0], vec![72.0, 75.0, 77.5, 80.0])
            .unwrap();

    // 1. Contiguous quarterly windows [0, 0.25], [0.25, 0.5], [0.5, 0.75], [0.75, 1.0] (3 obs/qtr).
    let contiguous = vec![
        CommodityAverageBasisPillar::uniform(0.00, 0.25, 3, -3.20).unwrap(),
        CommodityAverageBasisPillar::uniform(0.25, 0.50, 3, -1.85).unwrap(),
        CommodityAverageBasisPillar::uniform(0.50, 0.75, 3, 0.65).unwrap(),
        CommodityAverageBasisPillar::uniform(0.75, 1.00, 3, 2.40).unwrap(),
    ];

    for interp in [
        CommodityBasisInterpolation::PiecewiseConstant,
        CommodityBasisInterpolation::PiecewiseLinear,
    ] {
        for conv in [
            CommodityBasisConvention::Additive,
            CommodityBasisConvention::Subtractive,
            CommodityBasisConvention::Multiplicative,
        ] {
            let cfg = CommodityAverageBasisCurveConfig::default()
                .with_interpolation(interp)
                .with_convention(conv);
            let curve =
                CommodityAverageBasisPriceCurve::bootstrap(base.clone(), &contiguous, cfg).unwrap();
            for (k, p) in contiguous.iter().enumerate() {
                let repriced = curve
                    .average_basis_spread(&p.observation_times, p.weights.as_deref())
                    .unwrap();
                assert_close(
                    repriced,
                    p.quoted_average_basis,
                    1e-13,
                    &format!("contiguous {interp:?} {conv:?} swap {k}"),
                );
            }
            // Verify roundtrip via to_basis_curve matches outright price everywhere.
            let bc = curve.to_basis_curve().unwrap();
            for &t in &[0.05, 0.25, 0.42, 0.75, 0.91, 1.30] {
                assert_close(
                    bc.price(t).unwrap(),
                    curve.price(t).unwrap(),
                    1e-13,
                    "to_basis_curve exact match",
                );
            }
        }
    }

    // 2. Overlapping strip windows (M1, Q1, H1, Cal1) with discount-factor weights!
    let r = 0.048_f64;
    let make_strip = |end_months: usize, spread: f64| -> CommodityAverageBasisPillar<f64> {
        let obs: Vec<f64> = (1..=end_months).map(|m| (m as f64) / 12.0).collect();
        let dfs: Vec<f64> = obs.iter().map(|&t| (-r * t).exp()).collect();
        CommodityAverageBasisPillar::from_observations(0.0, (end_months as f64) / 12.0, obs, spread)
            .with_discount_factors(dfs)
    };
    let strips = vec![
        make_strip(1, -2.50),
        make_strip(3, -1.60),
        make_strip(6, -0.45),
        make_strip(12, 1.10),
    ];

    for interp in [
        CommodityBasisInterpolation::PiecewiseConstant,
        CommodityBasisInterpolation::PiecewiseLinear,
    ] {
        let cfg = CommodityAverageBasisCurveConfig::default().with_interpolation(interp);
        let curve = CommodityAverageBasisPriceCurve::bootstrap(base.clone(), &strips, cfg).unwrap();
        for (k, p) in strips.iter().enumerate() {
            let repriced = curve
                .average_basis_spread(&p.observation_times, p.weights.as_deref())
                .unwrap();
            assert_close(
                repriced,
                p.quoted_average_basis,
                1e-13,
                &format!("overlapping discounted strip {interp:?} swap {k}"),
            );
        }
    }

    // 3. Reject pillar with no active observations beyond previous pillar end.
    let bad_pillars = vec![
        CommodityAverageBasisPillar::from_observations(0.0, 0.5, vec![0.25, 0.5], 1.0),
        CommodityAverageBasisPillar::from_observations(0.0, 1.0, vec![0.25, 0.5], 1.5),
    ];
    assert!(matches!(
        CommodityAverageBasisPriceCurve::bootstrap(
            base,
            &bad_pillars,
            CommodityAverageBasisCurveConfig::default(),
        ),
        Err(CommoditySurfaceBasisError::BootstrapFailed {
            pillar_index: 1,
            ..
        })
    ));
}

// ============================================================================
// 3. AD Sensitivities (Dual<1> & ArenaTape) + TapeScope Rollback Tests
// ============================================================================

#[test]
fn ad_dual1_and_arena_tape_sensitivities_match_central_fd() {
    let h = 1e-6_f64;

    // --- 3A. CommodityApoSurface sensitivities wrt (F0, F1, sigma0, beta) ---
    let period = CommodityApoPeriod::from_observations(
        1.0,
        vec![
            CommodityApoObservation::future(0.35, 0.50, 0.4),
            CommodityApoObservation::future(0.70, 0.90, 0.35),
            CommodityApoObservation::future(1.00, 1.20, 0.25),
        ],
    );
    let f_vals = [75.0_f64, 78.0, 80.5];
    let v_vals = [0.31_f64, 0.28, 0.25];
    let beta0 = 0.60_f64;
    let r0 = 0.04_f64;
    let k_query = 82.0_f64;

    let eval_apo_price = |fs: &[f64; 3], vs: &[f64; 3], beta: f64, r: f64| -> (f64, f64) {
        let surf = CommodityApoSurface::build(
            std::slice::from_ref(&period),
            &[0.85, 1.0, 1.15],
            |tau| {
                let idx = if tau < 0.7 {
                    0
                } else if tau < 1.05 {
                    1
                } else {
                    2
                };
                Ok(fs[idx])
            },
            |t| Ok((-r * t).exp()),
            |t, k| {
                let idx = if t < 0.5 {
                    0
                } else if t < 0.85 {
                    1
                } else {
                    2
                };
                Ok(vs[idx] + 0.0005 * (k - 78.0))
            },
            CommodityApoSurfaceConfig::default().with_beta(beta),
        )
        .unwrap();
        let iv = surf.implied_vol(1.0, k_query).unwrap();
        let px = surf.price_apo_option(1.0, k_query, true).unwrap();
        (iv, px)
    };

    // Dual<1> wrt beta
    let surf_d = CommodityApoSurface::build(
        std::slice::from_ref(&period),
        &[0.85, 1.0, 1.15],
        |tau| {
            let idx = if tau < 0.7 {
                0
            } else if tau < 1.05 {
                1
            } else {
                2
            };
            Ok(Dual::from_value(f_vals[idx]))
        },
        |t| Ok(Dual::from_value((-r0 * t).exp())),
        |t, k| {
            let idx = if t < 0.5 {
                0
            } else if t < 0.85 {
                1
            } else {
                2
            };
            Ok(Dual::from_value(v_vals[idx]) + (k - 78.0) * 0.0005)
        },
        CommodityApoSurfaceConfig::default().with_beta(Dual::<1>::variable(beta0, 0)),
    )
    .unwrap();
    let iv_d = surf_d.implied_vol(1.0, Dual::from_value(k_query)).unwrap();
    let px_d = surf_d
        .price_apo_option(1.0, Dual::from_value(k_query), true)
        .unwrap();
    let (iv_p, px_p) = eval_apo_price(&f_vals, &v_vals, beta0 + h, r0);
    let (iv_m, px_m) = eval_apo_price(&f_vals, &v_vals, beta0 - h, r0);
    assert_close(
        iv_d.d[0],
        (iv_p - iv_m) / (2.0 * h),
        1e-8,
        "Dual<1> APO d(iv)/d(beta)",
    );
    assert_close(
        px_d.d[0],
        (px_p - px_m) / (2.0 * h),
        1e-7,
        "Dual<1> APO d(price)/d(beta)",
    );

    // ArenaTape reverse AD wrt all 3 forwards, 3 vols, beta, and rate r
    let guard = TapeScope::guard_with_capacity(4096);
    let f_tv: [TapeVar; 3] = [
        TapeScope::with_active(|t| t.input(f_vals[0])),
        TapeScope::with_active(|t| t.input(f_vals[1])),
        TapeScope::with_active(|t| t.input(f_vals[2])),
    ];
    let v_tv: [TapeVar; 3] = [
        TapeScope::with_active(|t| t.input(v_vals[0])),
        TapeScope::with_active(|t| t.input(v_vals[1])),
        TapeScope::with_active(|t| t.input(v_vals[2])),
    ];
    let beta_tv = TapeScope::with_active(|t| t.input(beta0));
    let r_tv = TapeScope::with_active(|t| t.input(r0));

    let surf_tv = CommodityApoSurface::build(
        std::slice::from_ref(&period),
        &[0.85, 1.0, 1.15],
        |tau| {
            let idx = if tau < 0.7 {
                0
            } else if tau < 1.05 {
                1
            } else {
                2
            };
            Ok(f_tv[idx])
        },
        |t| Ok((-r_tv * t).exp()),
        |t, k| {
            let idx = if t < 0.5 {
                0
            } else if t < 0.85 {
                1
            } else {
                2
            };
            Ok(v_tv[idx] + (k - 78.0) * 0.0005)
        },
        CommodityApoSurfaceConfig::default().with_beta(beta_tv),
    )
    .unwrap();
    let px_tv = surf_tv
        .price_apo_option(1.0, TapeVar::from_f64(k_query), true)
        .unwrap();
    let adj = TapeScope::gradient_from(px_tv);
    let g_f: [f64; 3] = std::array::from_fn(|i| adj.gradient(f_tv[i]));
    let g_v: [f64; 3] = std::array::from_fn(|i| adj.gradient(v_tv[i]));
    let g_r = adj.gradient(r_tv);
    let g_beta = adj.gradient(beta_tv);
    let mut stopped: ArenaTape<f64> = guard.stop().expect("active tape");

    for i in 0..3 {
        let mut fp = f_vals;
        let mut fm = f_vals;
        fp[i] += h;
        fm[i] -= h;
        let fd_f = (eval_apo_price(&fp, &v_vals, beta0, r0).1
            - eval_apo_price(&fm, &v_vals, beta0, r0).1)
            / (2.0 * h);
        assert_close(
            g_f[i],
            fd_f,
            1e-7 * fd_f.abs().max(1.0),
            &format!("ArenaTape APO d(px)/d(F[{i}])"),
        );

        let mut vp = v_vals;
        let mut vm = v_vals;
        vp[i] += h;
        vm[i] -= h;
        let fd_v = (eval_apo_price(&f_vals, &vp, beta0, r0).1
            - eval_apo_price(&f_vals, &vm, beta0, r0).1)
            / (2.0 * h);
        assert_close(
            g_v[i],
            fd_v,
            1e-7 * fd_v.abs().max(1.0),
            &format!("ArenaTape APO d(px)/d(vol[{i}])"),
        );
    }
    let fd_r = (eval_apo_price(&f_vals, &v_vals, beta0, r0 + h).1
        - eval_apo_price(&f_vals, &v_vals, beta0, r0 - h).1)
        / (2.0 * h);
    assert_close(
        g_r,
        fd_r,
        1e-7 * fd_r.abs().max(1.0),
        "ArenaTape APO d(px)/d(r)",
    );
    assert_close(
        g_beta,
        (px_p - px_m) / (2.0 * h),
        1e-7,
        "ArenaTape APO d(px)/d(beta)",
    );
    stopped.clear();
    drop(stopped);

    // --- 3B. CommodityAverageBasisPriceCurve sensitivities wrt swap quotes, base prices & DF ---
    let base_f = [70.0_f64, 76.0];
    let swap_q = [-2.2_f64, -0.8, 1.4];
    let disc_r = 0.045_f64;
    let query_t = 0.85_f64;

    let eval_avg_basis = |bf: [f64; 2], sq: [f64; 3], r: f64| -> f64 {
        let base = CommodityBaseForwardCurve::linear(vec![0.0, 1.0], bf.to_vec()).unwrap();
        let make_p = |end_m: usize, q: f64| {
            let obs: Vec<f64> = (1..=end_m).map(|m| (m as f64) / 12.0).collect();
            let dfs: Vec<f64> = obs.iter().map(|&t| (-r * t).exp()).collect();
            CommodityAverageBasisPillar::from_observations(0.0, (end_m as f64) / 12.0, obs, q)
                .with_discount_factors(dfs)
        };
        let pillars = vec![make_p(3, sq[0]), make_p(6, sq[1]), make_p(12, sq[2])];
        let curve = CommodityAverageBasisPriceCurve::bootstrap(
            base,
            &pillars,
            CommodityAverageBasisCurveConfig::default(),
        )
        .unwrap();
        curve.price(query_t).unwrap()
    };

    // Dual<1> wrt swap_q[1]
    let base_d = CommodityBaseForwardCurve::linear(
        vec![0.0, 1.0],
        vec![Dual::from_value(base_f[0]), Dual::from_value(base_f[1])],
    )
    .unwrap();
    let make_p_d = |end_m: usize, q: Dual<1>| {
        let obs: Vec<f64> = (1..=end_m).map(|m| (m as f64) / 12.0).collect();
        let dfs: Vec<Dual<1>> = obs
            .iter()
            .map(|&t| Dual::from_value((-disc_r * t).exp()))
            .collect();
        CommodityAverageBasisPillar::from_observations(0.0, (end_m as f64) / 12.0, obs, q)
            .with_discount_factors(dfs)
    };
    let curve_d = CommodityAverageBasisPriceCurve::bootstrap(
        base_d,
        &[
            make_p_d(3, Dual::from_value(swap_q[0])),
            make_p_d(6, Dual::variable(swap_q[1], 0)),
            make_p_d(12, Dual::from_value(swap_q[2])),
        ],
        CommodityAverageBasisCurveConfig::default(),
    )
    .unwrap();
    let px_d = curve_d.price(query_t).unwrap();
    let fd_sq1 = (eval_avg_basis(base_f, [swap_q[0], swap_q[1] + h, swap_q[2]], disc_r)
        - eval_avg_basis(base_f, [swap_q[0], swap_q[1] - h, swap_q[2]], disc_r))
        / (2.0 * h);
    assert_close(
        px_d.d[0],
        fd_sq1,
        1e-8,
        "Dual<1> avg basis d(px)/d(swap_q[1])",
    );

    // ArenaTape reverse AD wrt all swap quotes, base prices, and discount rate r.
    let guard = TapeScope::guard_with_capacity(4096);
    let bf_tv = [
        TapeScope::with_active(|t| t.input(base_f[0])),
        TapeScope::with_active(|t| t.input(base_f[1])),
    ];
    let sq_tv = [
        TapeScope::with_active(|t| t.input(swap_q[0])),
        TapeScope::with_active(|t| t.input(swap_q[1])),
        TapeScope::with_active(|t| t.input(swap_q[2])),
    ];
    let r_tv = TapeScope::with_active(|t| t.input(disc_r));
    let base_tv = CommodityBaseForwardCurve::linear(vec![0.0, 1.0], bf_tv.to_vec()).unwrap();
    let make_p_tv = |end_m: usize, q: TapeVar| {
        let obs: Vec<f64> = (1..=end_m).map(|m| (m as f64) / 12.0).collect();
        let dfs: Vec<TapeVar> = obs.iter().map(|&t| (-r_tv * t).exp()).collect();
        CommodityAverageBasisPillar::from_observations(0.0, (end_m as f64) / 12.0, obs, q)
            .with_discount_factors(dfs)
    };
    let curve_tv = CommodityAverageBasisPriceCurve::bootstrap(
        base_tv,
        &[
            make_p_tv(3, sq_tv[0]),
            make_p_tv(6, sq_tv[1]),
            make_p_tv(12, sq_tv[2]),
        ],
        CommodityAverageBasisCurveConfig::default(),
    )
    .unwrap();
    let px_tv = curve_tv.price(query_t).unwrap();
    let adj = TapeScope::gradient_from(px_tv);
    let g_bf: [f64; 2] = std::array::from_fn(|i| adj.gradient(bf_tv[i]));
    let g_sq: [f64; 3] = std::array::from_fn(|i| adj.gradient(sq_tv[i]));
    let g_r = adj.gradient(r_tv);
    let mut stopped = guard.stop().expect("active tape");

    for i in 0..2 {
        let mut bp = base_f;
        let mut bm = base_f;
        bp[i] += h;
        bm[i] -= h;
        let fd =
            (eval_avg_basis(bp, swap_q, disc_r) - eval_avg_basis(bm, swap_q, disc_r)) / (2.0 * h);
        assert_close(
            g_bf[i],
            fd,
            1e-8,
            &format!("ArenaTape avg basis d(px)/d(base_f[{i}])"),
        );
    }
    for i in 0..3 {
        let mut qp = swap_q;
        let mut qm = swap_q;
        qp[i] += h;
        qm[i] -= h;
        let fd =
            (eval_avg_basis(base_f, qp, disc_r) - eval_avg_basis(base_f, qm, disc_r)) / (2.0 * h);
        assert_close(
            g_sq[i],
            fd,
            1e-8,
            &format!("ArenaTape avg basis d(px)/d(swap_q[{i}])"),
        );
    }
    let fd_r = (eval_avg_basis(base_f, swap_q, disc_r + h)
        - eval_avg_basis(base_f, swap_q, disc_r - h))
        / (2.0 * h);
    assert_close(g_r, fd_r, 1e-8, "ArenaTape avg basis d(px)/d(r)");
    stopped.clear();
    drop(stopped);
}

#[test]
fn tape_scope_rollback_on_err_zero_leak_for_apo_and_basis_curves() {
    let guard = TapeScope::guard_with_capacity(4096);
    let f_var = TapeScope::with_active(|t| t.input(75.0));
    let v_var = TapeScope::with_active(|t| t.input(0.30));
    let b_good = TapeScope::with_active(|t| t.input(-2.0));
    let b_bad = TapeScope::with_active(|t| t.input(-150.0));

    let ops0 = TapeScope::with_active(|t| t.ops.len());

    // 1. CommodityApoSurface::build fails on period 1 (non-positive forward) after period 0 pushes ops.
    let p0 = CommodityApoPeriod::uniform(0.5, vec![0.25, 0.5]);
    let p1 = CommodityApoPeriod::uniform(1.0, vec![0.75, 1.0]);
    let res_apo = CommodityApoSurface::build(
        &[p0, p1],
        &[0.9, 1.0, 1.1],
        |t| {
            if t <= 0.5 {
                Ok(f_var)
            } else {
                Ok(f_var + b_bad) // negative forward!
            }
        },
        |_| Ok(TapeVar::from_f64(0.98)),
        |_, _| Ok(v_var),
        CommodityApoSurfaceConfig::default(),
    );
    assert!(matches!(
        res_apo,
        Err(CommoditySurfaceBasisError::NonPositiveForwardPrice { .. })
    ));
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops0);

    // 2. CommodityBasisPriceCurve fails positivity on second pillar.
    let base = CommodityBaseForwardCurve::flat(f_var).unwrap();
    let res_basis = CommodityBasisPriceCurve::from_add_basis(
        base.clone(),
        &[
            CommodityBasisPillar::new(0.25, b_good),
            CommodityBasisPillar::new(0.75, b_bad),
        ],
        true,
        true,
    );
    assert!(matches!(
        res_basis,
        Err(CommoditySurfaceBasisError::NonPositiveForwardPrice { .. })
    ));
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops0);

    // 3. CommodityAverageBasisPriceCurve fails positivity after bootstrapping pillar 0 cleanly.
    let avg_pillars = vec![
        CommodityAverageBasisPillar::uniform(0.0, 0.5, 3, b_good).unwrap(),
        CommodityAverageBasisPillar::uniform(0.5, 1.0, 3, b_bad).unwrap(),
    ];
    let res_avg = CommodityAverageBasisPriceCurve::bootstrap(
        base,
        &avg_pillars,
        CommodityAverageBasisCurveConfig::default(),
    );
    assert!(matches!(
        res_avg,
        Err(CommoditySurfaceBasisError::NonPositiveForwardPrice { .. })
    ));
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops0);

    let mut stopped = guard.stop().expect("active tape");
    stopped.clear();
    drop(stopped);
}

#[test]
fn apo_surface_negative_forwards_strikes_shifted_moneyness_and_vol_model_validation() {
    let disp = 50.0_f64;
    let p0 = CommodityApoPeriod::uniform(0.5, vec![0.25, 0.5]);
    let p1 = CommodityApoPeriod::uniform(1.0, vec![0.5, 0.75, 1.0]);
    let moneyness = [0.80_f64, 1.00, 1.20];
    let cfg = CommodityApoSurfaceConfig::default()
        .with_beta(0.4)
        .with_displacement(disp);

    // Negative base forwards (-12 to -8) with displacement = 50 => F + delta > 0:
    let surf = CommodityApoSurface::build(
        &[p0.clone(), p1.clone()],
        &moneyness,
        |t| Ok(-12.0 + 4.0 * t),
        |t| Ok((-0.03 * t).exp()),
        |t, k| Ok(0.26 + 0.02 * t + 0.0005 * (k + 10.0)),
        cfg,
    )
    .unwrap();

    // Check shifted moneyness strikes K = m * (avg_fwd + disp) - disp (negative strikes!):
    let sl1 = surf.slice(1).unwrap();
    assert!(sl1.average_forward < 0.0);
    for (idx, &m) in moneyness.iter().enumerate() {
        let expected_k = m * (sl1.average_forward + disp) - disp;
        assert_close(
            sl1.strikes[idx],
            expected_k,
            1e-13,
            "shifted moneyness strike",
        );
    }

    // Negative and zero strike queries + put-call parity on negative average forward:
    let df1 = surf.discount_factor(1.0).unwrap();
    let f1 = surf.average_forward(1.0).unwrap();
    for &k in &[-15.0_f64, -5.0, 0.0, 4.0] {
        let iv = surf.implied_vol(1.0, k).unwrap();
        assert!(iv.is_finite() && iv > 0.0);
        let call = surf.price_apo_option(1.0, k, true).unwrap();
        let put = surf.price_apo_option(1.0, k, false).unwrap();
        assert_close(
            call - put,
            df1 * (f1 - k),
            1e-12,
            &format!("negative-forward APO put-call parity K={k}"),
        );
    }

    // Rejects strike + disp <= 0 and avg_fwd + disp <= 0:
    assert!(matches!(
        surf.implied_vol(1.0, -50.0),
        Err(CommoditySurfaceBasisError::InvalidInput(_))
    ));
    assert!(matches!(
        CommodityApoSurface::build(
            std::slice::from_ref(&p1),
            &moneyness,
            |_| Ok(-60.0),
            |_| Ok(0.97),
            |_, _| Ok(0.25),
            cfg,
        ),
        Err(CommoditySurfaceBasisError::NonPositiveForwardPrice { .. })
    ));

    // Validate vol_surface.vol_model() compatibility in from_stripped_vol_surface:
    let base_curve = CommodityBaseForwardCurve::flat(-5.0_f64).unwrap();
    let t_exp = 1.0_f64;
    let df = (-0.03 * t_exp).exp();
    let strikes = [-15.0_f64, -5.0, 5.0];

    // (a) Normal StrippedVolSurface must be rejected:
    let norm_calls: Vec<(f64, f64)> = strikes
        .iter()
        .map(|&k| (k, bachelier_price(-5.0, k, 8.0, t_exp, df, true)))
        .collect();
    let norm_puts: Vec<(f64, f64)> = strikes
        .iter()
        .map(|&k| (k, bachelier_price(-5.0, k, 8.0, t_exp, df, false)))
        .collect();
    let norm_surf = OptionSurfaceStripper::strip_slices(
        &[OptionPriceSlice::from_parity_regression(
            t_exp, norm_calls, norm_puts,
        )],
        OptionSurfaceStripperConfig::default().with_vol_model(StripperVolModel::Normal),
    )
    .unwrap();
    assert!(matches!(
        CommodityApoSurface::from_stripped_vol_surface(
            &[CommodityApoPeriod::single(t_exp)],
            &moneyness,
            &base_curve,
            |_| Ok(df),
            &norm_surf,
            cfg,
        ),
        Err(CommoditySurfaceBasisError::InvalidInput(_))
    ));

    // (b) ShiftedLognormal StrippedVolSurface: reject mismatched displacement, accept matching displacement:
    let sln_calls: Vec<(f64, f64)> = strikes
        .iter()
        .map(|&k| {
            (
                k,
                df * black76_with_difference(-5.0 + disp, k + disp, -5.0 - k, 0.25, t_exp, true),
            )
        })
        .collect();
    let sln_puts: Vec<(f64, f64)> = strikes
        .iter()
        .map(|&k| {
            (
                k,
                df * black76_with_difference(-5.0 + disp, k + disp, -5.0 - k, 0.25, t_exp, false),
            )
        })
        .collect();
    let sln_surf = OptionSurfaceStripper::strip_slices(
        &[OptionPriceSlice::from_parity_regression(
            t_exp, sln_calls, sln_puts,
        )],
        OptionSurfaceStripperConfig::default()
            .with_vol_model(StripperVolModel::ShiftedLognormal { displacement: disp }),
    )
    .unwrap();
    assert!(matches!(
        CommodityApoSurface::from_stripped_vol_surface(
            &[CommodityApoPeriod::single(t_exp)],
            &moneyness,
            &base_curve,
            |_| Ok(df),
            &sln_surf,
            CommodityApoSurfaceConfig::default().with_displacement(20.0),
        ),
        Err(CommoditySurfaceBasisError::InvalidInput(_))
    ));
    let apo_sln = CommodityApoSurface::from_stripped_vol_surface(
        &[CommodityApoPeriod::single(t_exp)],
        &moneyness,
        &base_curve,
        |_| Ok(df),
        &sln_surf,
        cfg,
    )
    .unwrap();
    assert_close(
        apo_sln.implied_vol(t_exp, -5.0).unwrap(),
        0.25,
        1e-12,
        "matching shifted-lognormal stripped surface recovery on negative forward/strike",
    );
}

#[test]
fn apo_surface_unshifted_black_implied_vol_ad_at_zero_displacement() {
    let period = CommodityApoPeriod::uniform(1.0, vec![0.5, 1.0]);
    let moneyness = [0.85_f64, 1.00, 1.15];
    let r = 0.035_f64;

    let eval_f64 = |disp: f64, k: f64| -> f64 {
        let surf = CommodityApoSurface::build(
            std::slice::from_ref(&period),
            &moneyness,
            |t| Ok(75.0 + 4.0 * t),
            |t| Ok((-r * t).exp()),
            |t, strike| Ok(0.28 + 0.01 * t + 0.0005 * (strike - 78.0)),
            CommodityApoSurfaceConfig::default()
                .with_beta(0.5)
                .with_displacement(disp),
        )
        .unwrap();
        surf.unshifted_black_implied_vol(1.0, k).unwrap()
    };

    let eps = 1e-6_f64;
    for &k_q in &[78.0_f64, 84.0] {
        let fd_right = (eval_f64(eps, k_q) - eval_f64(0.0, k_q)) / eps;

        // Dual<1> at displacement = 0.0 with active lane:
        let surf_d = CommodityApoSurface::build(
            std::slice::from_ref(&period),
            &moneyness,
            |t| Ok(Dual::from_value(75.0 + 4.0 * t)),
            |t| Ok(Dual::from_value((-r * t).exp())),
            |t, strike| Ok(Dual::from_value(0.28 + 0.01 * t) + (strike - 78.0) * 0.0005),
            CommodityApoSurfaceConfig::default()
                .with_beta(Dual::from_value(0.5))
                .with_displacement(Dual::<1>::variable(0.0, 0)),
        )
        .unwrap();
        let iv_d = surf_d
            .unshifted_black_implied_vol(1.0, Dual::from_value(k_q))
            .unwrap();
        assert!(
            iv_d.d[0].abs() > 1e-4,
            "displacement derivative must be nonzero"
        );
        assert_close(
            iv_d.d[0],
            fd_right,
            1e-5 * fd_right.abs().max(1.0),
            &format!("Dual<1> d(unshifted_black_iv)/d(disp)|_{{disp=0}} K={k_q}"),
        );

        // ArenaTape at displacement = 0.0:
        let guard = TapeScope::guard_with_capacity(4096);
        let disp_tv = TapeScope::with_active(|t| t.input(0.0));
        let surf_tv = CommodityApoSurface::build(
            std::slice::from_ref(&period),
            &moneyness,
            |t| Ok(TapeVar::from_f64(75.0 + 4.0 * t)),
            |t| Ok(TapeVar::from_f64((-r * t).exp())),
            |t, strike| Ok(TapeVar::from_f64(0.28 + 0.01 * t) + (strike - 78.0) * 0.0005),
            CommodityApoSurfaceConfig::default()
                .with_beta(TapeVar::from_f64(0.5))
                .with_displacement(disp_tv),
        )
        .unwrap();
        let iv_tv = surf_tv
            .unshifted_black_implied_vol(1.0, TapeVar::from_f64(k_q))
            .unwrap();
        let adj = TapeScope::gradient_from(iv_tv);
        let g_disp = adj.gradient(disp_tv);
        let mut stopped = guard.stop().expect("active tape");
        assert_close(
            g_disp,
            iv_d.d[0],
            1e-11,
            &format!("ArenaTape vs Dual<1> d(unshifted_black_iv)/d(disp)|_{{disp=0}} K={k_q}"),
        );
        stopped.clear();
        drop(stopped);
    }
}

#[test]
fn malformed_public_base_curve_returns_error() {
    for curve in [
        CommodityBaseForwardCurve::Linear {
            times: vec![],
            prices: vec![],
        },
        CommodityBaseForwardCurve::Linear {
            times: vec![0.0, 1.0],
            prices: vec![10.0],
        },
        CommodityBaseForwardCurve::Linear {
            times: vec![1.0, 0.0],
            prices: vec![10.0, 11.0],
        },
    ] {
        assert!(curve.price(0.5).is_err());
    }
}

#[test]
fn average_basis_preserves_spreads_below_outright_precision() {
    let spread = 1e-10;
    let pillar = CommodityAverageBasisPillar::uniform(0.0, 1.0, 1, spread).unwrap();
    for convention in [
        CommodityBasisConvention::Additive,
        CommodityBasisConvention::Subtractive,
    ] {
        let curve = CommodityAverageBasisPriceCurve::bootstrap(
            CommodityBaseForwardCurve::flat(1e8).unwrap(),
            std::slice::from_ref(&pillar),
            CommodityAverageBasisCurveConfig::default().with_convention(convention),
        )
        .unwrap();
        assert_eq!(curve.average_basis_spread(&[1.0], None).unwrap(), spread);
    }
}

#[test]
fn apo_volatility_is_invariant_to_forward_units() {
    let periods = [CommodityApoPeriod::uniform(1.0, vec![0.25, 0.5, 1.0])];
    let vol = |forward: f64, beta| {
        CommodityApoSurface::build(
            &periods,
            &[1.0],
            |_| Ok(forward),
            |_| Ok(1.0),
            |_, _| Ok(0.2),
            CommodityApoSurfaceConfig::default().with_beta(beta),
        )
        .unwrap()
        .implied_vol_by_moneyness(1.0, 1.0)
        .unwrap()
    };
    for beta in [0.0, 0.5] {
        for forward in [1e-200, 1e200] {
            assert_close(
                vol(forward, beta),
                vol(1.0, beta),
                1e-14,
                "APO volatility scale",
            );
        }
    }

    let surf = CommodityApoSurface::build(
        &periods,
        &[1.0],
        |_| Ok(Dual::one()),
        |_| Ok(Dual::one()),
        |_, _| Ok(Dual::from_value(0.2)),
        CommodityApoSurfaceConfig::default().with_beta(Dual::<1>::variable(0.0, 0)),
    )
    .unwrap();
    let right_derivative = (vol(1.0, 1e-6) - vol(1.0, 0.0)) / 1e-6;
    assert_close(
        surf.slices()[0].implied_vols[0].d[0],
        right_derivative,
        1e-8,
        "active zero beta",
    );
}

#[test]
fn apo_surface_keeps_small_deviations_at_the_grid_and_between_dates() {
    let v = Dual::<1>::variable(1e-200, 0);
    let c = Dual::from_value;
    let surface = CommodityApoSurface::build(
        &[
            CommodityApoPeriod::single(1.),
            CommodityApoPeriod::from_observations(
                2.,
                vec![CommodityApoObservation::spot(2., 1e308); 2],
            ),
        ],
        &[0.9, 1., 1.1],
        |_| Ok(c(100.)),
        |_| Ok(c(1.)),
        |_, _| Ok(v),
        CommodityApoSurfaceConfig::default()
            .with_strike_extrapolation(CommodityApoStrikeExtrapolation::Linear),
    )
    .unwrap();
    for t in [1., 1.5, 2.] {
        for m in [0.9, 1., 1.1] {
            let x = surface.implied_vol_by_moneyness(t, c(m)).unwrap();
            assert_close(x.val / v.val, 1., 1e-14, "tiny vol");
            assert_close(x.d[0], 1., 1e-14, "unit vega");
        }
    }
}

#[test]
fn uniform_average_basis_rejects_unrepresentable_schedules() {
    for (start, end, n) in [
        (0., 1., usize::MAX),
        (1., 1., usize::MAX),
        (1., 1. + f64::EPSILON, 2),
        (0., f64::from_bits(3), 4),
    ] {
        assert!(matches!(
            CommodityAverageBasisPillar::uniform(start, end, n, 1.),
            Err(CommoditySurfaceBasisError::InvalidInput(_))
        ));
    }
    let spot = CommodityAverageBasisPillar::uniform(1., 1., 3, 1.).unwrap();
    assert_eq!(spot.observation_times, [1.; 3]);
}

#[test]
fn basis_repricing_is_invariant_to_price_and_observation_weight_units() {
    let c = Dual::<1>::from_value;
    for base in [1., 1e-100, 1e-200] {
        let q = Dual::<1> {
            val: base * 0.25,
            d: [base],
        };
        let p = CommodityAverageBasisPillar::uniform(0., 1., 2, q).unwrap();
        for w in [1., 1e308] {
            let swap = p.clone().with_weights(vec![c(w); 2]);
            let curve = CommodityAverageBasisPriceCurve::bootstrap(
                CommodityBaseForwardCurve::flat(c(base)).unwrap(),
                std::slice::from_ref(&swap),
                CommodityAverageBasisCurveConfig::default()
                    .with_convention(CommodityBasisConvention::Multiplicative),
            )
            .unwrap();
            let reprice = curve
                .average_basis_spread(&swap.observation_times, swap.weights.as_deref())
                .unwrap();
            assert_close(reprice.val / q.val, 1., 1e-14, "small basis");
            assert_close(reprice.d[0] / base, 1., 1e-14, "small basis delta");
        }
    }
    let pillars = [
        CommodityAverageBasisPillar::uniform(0., 0.5, 1, 0.).unwrap(),
        CommodityAverageBasisPillar::from_observations(0.5, 1., vec![0.5, 1.], 2e-20)
            .with_weights(vec![1., 1e-20]),
    ];
    let curve = CommodityAverageBasisPriceCurve::bootstrap(
        CommodityBaseForwardCurve::flat(10.).unwrap(),
        &pillars,
        CommodityAverageBasisCurveConfig::default(),
    )
    .unwrap();
    assert_eq!(curve.pillar_bases(), [0., 2.]);
}

#[test]
fn signed_basis_interpolation_and_repricing_survive_an_unrepresentable_price_range() {
    type D = Dual<2>;
    let c = D::from_value;
    let a = D::variable(-1e308, 0);
    let b = D::variable(1e308, 1);
    let linear = CommodityBaseForwardCurve::linear(vec![0., 1.], vec![a, b]).unwrap();
    let stepped = CommodityBasisPriceCurve::from_add_basis(
        CommodityBaseForwardCurve::flat(c(0.)).unwrap(),
        &[
            CommodityBasisPillar::new(0., a),
            CommodityBasisPillar::new(1., b),
        ],
        true,
        false,
    )
    .unwrap();
    for (time, expected) in [(0.25, -5e307), (0.5, 0.), (0.75, 5e307)] {
        for value in [linear.price(time), stepped.price(time)] {
            let value = value.unwrap();
            assert_eq!(value.val, expected);
            assert_eq!(value.d, [1. - time, time]);
        }
    }
}

#[test]
fn multiplicative_basis_reprices_a_spread_that_rounds_out_of_the_ratio() {
    type D = Dual<2>;
    let quote = D::variable(0.5, 0);
    let base = D::variable(1e20, 1);
    let c = CommodityAverageBasisPriceCurve::bootstrap(
        CommodityBaseForwardCurve::flat(base).unwrap(),
        &[
            CommodityAverageBasisPillar::from_observations(0., 1., vec![1.], quote),
            CommodityAverageBasisPillar::from_observations(0., 2., vec![1., 1.5, 2.], quote * 3.),
        ],
        CommodityAverageBasisCurveConfig::default()
            .with_convention(CommodityBasisConvention::Multiplicative),
    )
    .unwrap();
    for (j, observations) in [&[1.][..], &[1., 1.5, 2.][..]].into_iter().enumerate() {
        let value = c.average_basis_spread(observations, None).unwrap();
        let scale = 1. + 2. * j as f64;
        assert_close(value.val, scale * 0.5, 2e-15, "par basis");
        assert_close(value.d[0], scale, 2e-15, "quote delta");
        assert_close(value.d[1], 0., 1e-35, "base delta");
    }
}

#[test]
fn multiplicative_basis_snapshots_keep_the_cash_offset_and_the_factor_shape() {
    let curve = |base, q| {
        CommodityAverageBasisPriceCurve::bootstrap(
            CommodityBaseForwardCurve::flat(base).unwrap(),
            &[CommodityAverageBasisPillar::from_observations(
                0.,
                1.,
                vec![1.],
                q,
            )],
            CommodityAverageBasisCurveConfig::default()
                .with_convention(CommodityBasisConvention::Multiplicative),
        )
        .unwrap()
    };
    let a = curve(1e20, 0.5);
    let b = curve(1e20, 1.);
    assert_eq!(a.pillar_bases(), [1.]);
    assert_eq!(a.pillar_bases(), b.pillar_bases());
    assert_ne!(a, b);
    let p = 1.5;
    let q = 1.25 * f64::EPSILON;
    let c = curve(p, q);
    assert_eq!(c.price(1.).unwrap(), p + q);
    assert_eq!(c.to_basis_curve().unwrap().price(1.).unwrap(), p + q);
    assert_eq!(c.clone(), c);
    let almost_worthless = curve(1.5, -1.5_f64.next_down());
    assert_eq!(almost_worthless.price(1.).unwrap(), f64::EPSILON);
}

#[test]
fn interpolated_multiplicative_offsets_survive_between_exact_factor_pillars() {
    let curve = CommodityAverageBasisPriceCurve::bootstrap(
        CommodityBaseForwardCurve::flat(1.5).unwrap(),
        &[
            CommodityAverageBasisPillar::from_observations(0., 1., vec![1.], 0.),
            CommodityAverageBasisPillar::from_observations(1., 2., vec![2.], 1.5 * f64::EPSILON),
        ],
        CommodityAverageBasisCurveConfig::default()
            .with_convention(CommodityBasisConvention::Multiplicative),
    )
    .unwrap();
    assert_eq!(curve.pillar_bases(), [1., 1. + f64::EPSILON]);
    assert_eq!(
        curve.average_basis_spread(&[1.5], None).unwrap(),
        0.75 * f64::EPSILON
    );
    assert_eq!(curve.price(1.5).unwrap(), 1.5_f64.next_up());
    assert_eq!(
        curve.to_basis_curve().unwrap().price(1.5).unwrap(),
        curve.price(1.5).unwrap()
    );
}

#[test]
fn total_variance_uses_the_fixing_clock_and_keeps_finite_width() {
    use ql_ad::Dual2;
    type D = Dual2<1>;
    let c = D::from_value;
    for (t, v) in [
        (1e-320_f64, 2e159_f64),
        (1., 30.),
        (1e300, 1e-200),
        (1e300, 3e-149),
    ] {
        let w = D::variable(v * t.sqrt(), 0);
        let period = CommodityApoPeriod::uniform(t, vec![t, t]);
        let surface = CommodityApoSurface::build(
            &[period],
            &[1.],
            |_| Ok(c(1.)),
            |_| Ok(c(1.)),
            |_, _| Ok(w / t.sqrt()),
            CommodityApoSurfaceConfig::default(),
        )
        .unwrap();
        let annual = surface.implied_vol(t, c(1.)).unwrap();
        let variance = surface.total_variance(t, c(1.)).unwrap();
        let price = surface.price_apo_option(t, c(1.), true).unwrap();
        assert_close(annual.val / v, 1., 4e-14, "annualized");
        assert_close(annual.d1[0] * t.sqrt(), 1., 4e-14, "dVol/dWidth");
        assert_close(variance.val / (w.val * w.val), 1., 5e-14, "total variance");
        assert_close(variance.d2[0][0], 2., 5e-12, "width curvature");
        assert_close(
            price.val / black76_price(1., 1., w.val, 1., 1., true),
            1.,
            4e-14,
            "call",
        );
    }
}

#[test]
fn huge_variance_is_matched_in_log_space_before_discounting() {
    // At 30 and 29 annualized vol, same clock and equal weights,
    // E[A²]/E[A]² = (exp(900)+2 exp(870)+exp(841))/4.
    let period = CommodityApoPeriod::from_observations(
        1.,
        vec![
            CommodityApoObservation::future(1., 1., 1.),
            CommodityApoObservation::future(1., 2., 1.),
        ],
    );
    let quotes = std::cell::Cell::new(0);
    let s = CommodityApoSurface::build(
        &[period],
        &[1.],
        |_| Ok(1.),
        |_| Ok(0.9),
        |_, _| {
            let n = quotes.get();
            quotes.set(n + 1);
            Ok(30. - n as f64)
        },
        CommodityApoSurfaceConfig::default(),
    )
    .unwrap();
    let expected = 900. + ((1. + 2. * (-30_f64).exp() + (-59_f64).exp()) * 0.25).ln();
    assert_eq!(quotes.get(), 2);
    assert_close(
        s.total_variance(1., 1.).unwrap(),
        expected,
        4e-13,
        "log moment",
    );
}

#[test]
fn negative_quotes_use_the_weighted_shifted_mean_in_the_smile_and_payoff() {
    // At -1 plus one or two ulps, even a rounded average loses the cash difference.
    let x = -1_f64 + f64::EPSILON;
    let y = x + f64::EPSILON;
    let period = CommodityApoPeriod::from_observations(
        1.,
        vec![
            CommodityApoObservation::future(1., 1., 3.),
            CommodityApoObservation::future(1., 2., 1.),
        ],
    );
    let s = CommodityApoSurface::build(
        &[period],
        &[1.],
        |t| Ok(if t == 1. { x } else { y }),
        |_| Ok(1.),
        |_, _| Ok(0.25),
        CommodityApoSurfaceConfig::default().with_displacement(1.),
    )
    .unwrap();
    let call = s.price_apo_option(1., x, true).unwrap() / f64::EPSILON;
    let put = s.price_apo_option(1., x, false).unwrap() / f64::EPSILON;
    assert_close(s.implied_vol(1., x).unwrap(), 0.25, 2e-15, "same shock");
    assert_close(call - put, 0.25, 2e-15, "parity");
    assert_close(
        call,
        black76_price(1.25, 1., 0.25, 1., 1., true),
        2e-15,
        "shifted price",
    );
}

#[test]
fn small_weight_retains_a_large_variance_contribution() {
    let v = 20_f64;
    let period = CommodityApoPeriod::from_observations(
        1.,
        vec![
            CommodityApoObservation::spot(1., 1e-200),
            CommodityApoObservation::spot(0.5, 1.),
        ],
    );
    let expected = (1e-200 * (v * v * 0.5).exp()).powi(2);
    for level in [1., 1e-200, 1e200] {
        let s = CommodityApoSurface::build(
            std::slice::from_ref(&period),
            &[1.],
            |_| Ok(level),
            |_| Ok(1.),
            |t, _| Ok(if t == 1. { v } else { 0. }),
            CommodityApoSurfaceConfig::default(),
        )
        .unwrap();
        assert_close(
            s.total_variance(1., level).unwrap() / expected,
            1.,
            2e-14,
            "small contribution",
        );
    }
}

#[test]
fn shifted_node_strike_keeps_the_quoted_forward_at_extreme_displacements() {
    let x = -1e300_f64;
    let d = 1e300_f64.next_up();
    for (f, shift, m, expected) in [(x, d, 1e10, (x + d).mul_add(1e10, -d)), (1., 1e200, 1., 1.)] {
        let s = CommodityApoSurface::build(
            &[CommodityApoPeriod::single(1.)],
            &[m],
            |_| Ok(f),
            |_| Ok(1.),
            |_, _| Ok(0.25),
            CommodityApoSurfaceConfig::default().with_displacement(shift),
        )
        .unwrap();
        assert_eq!(s.slices()[0].strikes[0], expected);
    }
}

#[test]
fn interpolation_and_flat_variance_keep_the_total_width_across_extreme_clocks() {
    let early = 1e-320_f64;
    let late = 1e300_f64;
    let w = Dual::<1>::variable(0.2, 0);
    for periods in [
        vec![CommodityApoPeriod::single(early)],
        vec![
            CommodityApoPeriod::single(early),
            CommodityApoPeriod::single(late),
        ],
    ] {
        let s = CommodityApoSurface::build(
            &periods,
            &[1.],
            |_| Ok(Dual::from_value(1.)),
            |_| Ok(Dual::from_value(1.)),
            |t, _| Ok(w / t.sqrt()),
            CommodityApoSurfaceConfig::default()
                .with_time_extrapolation(CommodityApoTimeExtrapolation::FlatVariance),
        )
        .unwrap();
        for t in [1e-200, 1., late / 2., late] {
            let var = s.total_variance(t, Dual::from_value(1.)).unwrap();
            assert_close(var.val, 0.04, 3e-15, "constant variance");
            assert_close(var.d[0], 0.4, 3e-15, "constant width vega");
            assert_eq!(s.discount_factor(t).unwrap().val, 1.);
        }
    }
}

#[test]
fn overlapping_signed_basis_coupons_keep_a_small_intermediate_quote() {
    type D = Dual<1>;
    let c = D::from_value;
    let q = D::variable(0.5, 0);
    for convention in [
        CommodityBasisConvention::Additive,
        CommodityBasisConvention::Subtractive,
        CommodityBasisConvention::Multiplicative,
    ] {
        let pillars = [
            CommodityAverageBasisPillar::from_observations(0., 1., vec![1.], c(1e20)),
            CommodityAverageBasisPillar::from_observations(1., 2., vec![2.], q),
            CommodityAverageBasisPillar::from_observations(2., 3., vec![3.], c(-1e20)),
            CommodityAverageBasisPillar::from_observations(0., 4., vec![1., 2., 3., 4.], c(0.)),
        ];
        let base = if convention == CommodityBasisConvention::Multiplicative {
            1e21
        } else {
            0.
        };
        let curve = CommodityAverageBasisPriceCurve::bootstrap(
            CommodityBaseForwardCurve::flat(c(base)).unwrap(),
            &pillars,
            CommodityAverageBasisCurveConfig::default()
                .with_convention(convention)
                .with_enforce_positive_price(false),
        )
        .unwrap();
        for (window, expected) in [
            (&[4.][..], -q),
            (&[1., 2., 3., 4.][..], c(0.)),
            (&[1., 2., 3., 2.][..], q * 0.5),
        ] {
            let value = curve.average_basis_spread(window, None).unwrap();
            assert_close(value.val, expected.val, 3e-16, "signed basis");
            assert_close(value.d[0], expected.d[0], 5e-16, "quote delta");
        }
        if convention != CommodityBasisConvention::Multiplicative {
            let sign = if convention == CommodityBasisConvention::Additive {
                1.
            } else {
                -1.
            };
            assert_eq!(
                curve.average_local_price(&[1., 2., 3., 2.], None).unwrap(),
                q * (0.5 * sign)
            );
        }
    }
}
