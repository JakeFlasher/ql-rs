use ql_ad::{Dual2, Real, TapeScope, TapeVar};
use ql_vol::{PiecewiseBlackVarianceSurface, PiecewiseSurfaceConfig};

#[test]
fn adjacent_strikes_away_from_atm_retain_distinct_marks_and_vegas() {
    type D = Dual2<2>;
    let c = D::from_value;
    let f = 1.3;
    let k = 1.3208_f64;
    assert_eq!(k / f, k.next_up() / f);
    let strikes = [c(k), c(k.next_up())];
    let surface = PiecewiseBlackVarianceSurface::make_from_grid(
        c(f),
        &[c(1.)],
        &[c(f)],
        &strikes,
        &[vec![D::variable(0.2, 0)], vec![D::variable(0.25, 1)]],
        PiecewiseSurfaceConfig::default().with_butterfly_check(false),
    )
    .unwrap();
    for (i, strike) in strikes.into_iter().enumerate() {
        let v = surface.black_vol(c(1.), strike).unwrap();
        assert_eq!(v.val, [0.2, 0.25][i]);
        assert!((v.d1[i] - 1.).abs() < 1e-14);
        assert_eq!(v.d1[1 - i], 0.);
    }
}

#[test]
fn annual_volatility_and_total_variance_can_fit_despite_extreme_annual_variance() {
    for config in [
        PiecewiseSurfaceConfig::default(),
        PiecewiseSurfaceConfig::quantlib_grid_default(),
    ] {
        for (t, v, w) in [(1e200, 1e-200, 1e-200), (1e-300, 1e180, 1e60)] {
            let surface = PiecewiseBlackVarianceSurface::make_from_grid(
                1.,
                &[t],
                &[1.],
                &[1.],
                &[vec![v]],
                config.with_butterfly_check(false),
            )
            .unwrap();
            for h in [0.5, 1., 2.] {
                let total = surface.black_variance(h * t, 1.).unwrap();
                let vol = surface.black_vol(h * t, 1.).unwrap();
                assert!((total / (h * w) - 1.).abs() < 1e-14);
                assert!((vol / v - 1.).abs() < 1e-14);
            }
            type D = Dual2<1>;
            let c = D::from_value;
            let surface = PiecewiseBlackVarianceSurface::make_from_grid(
                c(1.),
                &[c(t)],
                &[c(1.)],
                &[c(1.)],
                &[vec![D::variable(v, 0)]],
                config.with_butterfly_check(false),
            )
            .unwrap();
            let q = surface.black_vol(c(t), c(1.)).unwrap();
            assert!((q.d1[0] - 1.).abs() < 1e-14);
            assert_eq!(q.d2[0][0], 0.);
        }
    }
}

#[test]
fn flat_extensions_recover_annual_slope_when_the_pillar_variance_underflows() {
    for config in [
        PiecewiseSurfaceConfig::default(),
        PiecewiseSurfaceConfig::quantlib_grid_default(),
    ] {
        let surface = PiecewiseBlackVarianceSurface::make_from_grid(
            1.,
            &[1e-320],
            &[1.],
            &[1.],
            &[vec![0.01]],
            config.with_butterfly_check(false),
        )
        .unwrap();
        assert_eq!(surface.black_variance(1e-320, 1.).unwrap(), 0.);
        assert!((surface.black_vol(2., 1.).unwrap() - 0.01).abs() < 1e-16);
        assert!((surface.black_variance(2., 1.).unwrap() - 2e-4).abs() < 1e-18);
        assert!((surface.dw_dt(2., 1.).unwrap() - 1e-4).abs() < 1e-18);
    }
}

#[test]
fn tiny_cubic_marks_retain_the_interpolated_vol_and_quote_risk() {
    type D = Dual2<2>;
    let c = D::from_value;
    // Two knots make a natural spline linear in total variance.
    for v in [1e-160, 1e-200, 1e-290] {
        let surface = PiecewiseBlackVarianceSurface::make_from_grid(
            c(1.),
            &[c(1.)],
            &[c(1.)],
            &[c(0.5), c(2.)],
            &[vec![D::variable(v, 0)], vec![D::variable(v, 1)]],
            PiecewiseSurfaceConfig::default().with_butterfly_check(false),
        )
        .unwrap();
        let q = surface.black_vol(c(1.), c(1.)).unwrap();
        assert!((q.val / v - 1.).abs() < 1e-14);
        for i in 0..2 {
            assert!((q.d1[i] - 0.5).abs() < 1e-14);
            assert!((q.d2[i][i] * v - 0.25).abs() < 1e-14);
            assert!((q.d2[i][1 - i] * v + 0.25).abs() < 1e-14);
        }
    }
}

#[test]
fn disabling_extrapolation_checks_the_scale_of_the_last_tenor_and_rolls_back() {
    let _guard = TapeScope::guard();
    let c = TapeVar::from_f64;
    let expiry = TapeScope::with_active(|t| t.input(1e-20));
    let surface = PiecewiseBlackVarianceSurface::make_from_grid(
        c(1.),
        &[expiry],
        &[c(1.)],
        &[c(1.)],
        &[vec![c(0.2)]],
        PiecewiseSurfaceConfig::default().with_extrapolation(false),
    )
    .unwrap();
    let outside = expiry * 2.;
    let before = TapeScope::with_active(|t| t.len());
    assert!(surface.black_variance(outside, c(1.)).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let w = surface.black_variance(expiry, c(1.)).unwrap();
    assert!((TapeScope::gradient_from(w).gradient(expiry) - 0.04).abs() < 1e-14);
}

#[test]
fn dupire_preserves_the_flat_smile_when_total_or_annual_variance_cannot_be_formed() {
    for config in [
        PiecewiseSurfaceConfig::default(),
        PiecewiseSurfaceConfig::quantlib_grid_default(),
    ] {
        for (t, v) in [
            (1e-320, 0.01),
            (1e-300, 1e-200),
            (1., 1e-320),
            (1e-300, 1e180),
            (1e200, 1e-200),
        ] {
            let surface = PiecewiseBlackVarianceSurface::make_from_grid(
                1.,
                &[t],
                &[1.],
                &[0.5, 2.],
                &[vec![v], vec![v]],
                config.with_butterfly_check(false),
            )
            .unwrap();
            for time in [t, 2.] {
                let vol = surface.black_vol(time, 1.).unwrap();
                let local = surface.dupire_local_vol(time, 1.).unwrap();
                assert!((vol / v - 1.).abs() < 2e-14, "{t:e} {v:e} {vol:e}");
                assert!((local / v - 1.).abs() < 2e-14, "{t:e} {v:e} {local:e}");
            }
        }
    }
}

#[test]
fn calendar_slope_keeps_both_quotes_and_expiry_risk_on_a_subnormal_clock() {
    type D = Dual2<3>;
    let c = D::from_value;
    let (a, b) = (0.01, 0.012);
    let t0 = 1e-320;
    for config in [
        PiecewiseSurfaceConfig::default(),
        PiecewiseSurfaceConfig::quantlib_grid_default(),
    ] {
        let surface = PiecewiseBlackVarianceSurface::make_from_grid(
            c(1.),
            &[c(t0), D::variable(1., 2) * (2. * t0)],
            &[c(1.); 2],
            &[c(1.)],
            &[vec![D::variable(a, 0), D::variable(b, 1)]],
            config.with_butterfly_check(false),
        )
        .unwrap();
        // Slope = (2 x b² − a²)/(2 x − 1), with x the second clock multiplier.
        let s = surface.dw_dt(c(1.5 * t0), c(1.)).unwrap();
        let delta = a * a - b * b;
        assert!((s.val - (2. * b * b - a * a)).abs() < 1e-18);
        for (i, d) in [-2. * a, 4. * b, 2. * delta].into_iter().enumerate() {
            assert!((s.d1[i] - d).abs() < 1e-15, "{s:?}");
        }
        let hessian = [
            [-2., 0., 4. * a],
            [0., 4., -4. * b],
            [4. * a, -4. * b, -8. * delta],
        ];
        for (i, row) in hessian.into_iter().enumerate() {
            for (j, h) in row.into_iter().enumerate() {
                assert!((s.d2[i][j] - h).abs() < 1e-14, "{s:?}");
            }
        }
    }
}

#[test]
fn widely_separated_expiries_preserve_constant_annual_variance() {
    let surface = PiecewiseBlackVarianceSurface::make_from_grid(
        1.,
        &[1e-300, 1e300],
        &[1.; 2],
        &[1.],
        &[vec![1.; 2]],
        PiecewiseSurfaceConfig::default(),
    )
    .unwrap();
    for t in [1e-300, 1e-200, 1., 1e200, 1e300] {
        assert!((surface.black_variance(t, 1.).unwrap() / t - 1.).abs() < 1e-14);
        assert!((surface.black_vol(t, 1.).unwrap() - 1.).abs() < 1e-14);
        assert!((surface.dw_dt(t, 1.).unwrap() - 1.).abs() < 1e-14);
        assert!((surface.dupire_local_vol(t, 1.).unwrap() - 1.).abs() < 1e-14);
    }
}

struct BoundedSection {
    forward: f64,
    expiry: f64,
    bounds: [f64; 2],
    vol: f64,
    skew: f64,
}

impl ql_vol::SmileSectionSlice for BoundedSection {
    fn forward(&self) -> f64 {
        self.forward
    }
    fn expiry(&self) -> f64 {
        self.expiry
    }
    fn min_strike(&self) -> f64 {
        self.bounds[0] * self.forward
    }
    fn max_strike(&self) -> f64 {
        self.bounds[1] * self.forward
    }
    fn volatility(&self, k: f64) -> f64 {
        assert!((self.min_strike()..=self.max_strike()).contains(&k), "{k}");
        self.vol + self.skew * (k / self.forward).ln()
    }
}

#[test]
fn dated_sections_keep_their_own_variance_clock_and_finite_strike_domain() {
    use ql_vol::{PiecewiseSurfaceError, SurfaceDate};
    use std::sync::Arc;

    let start = SurfaceDate::from_ymd(2024, 1, 1).unwrap();
    let dates = [2024, 2025].map(|y| SurfaceDate::from_ymd(y, 12, 31).unwrap());
    let build = |bounds: [[f64; 2]; 2], vol, skew| {
        let sections = [1., 2.]
            .into_iter()
            .zip(bounds)
            .map(|(forward, bounds)| {
                Arc::new(BoundedSection {
                    forward,
                    expiry: 4. * forward,
                    bounds,
                    vol,
                    skew,
                }) as Arc<dyn ql_vol::SmileSectionSlice>
            })
            .collect();
        PiecewiseBlackVarianceSurface::from_dated_smile_sections(
            start,
            &dates,
            1.,
            sections,
            PiecewiseSurfaceConfig::default().with_extrapolation(false),
        )
    };
    let bounds = [[0.95, 1.02], [0.98, 1.05]];
    let surface = build(bounds, 0.2, 0.01).unwrap();
    assert_eq!(surface.times(), &[1., 2.]);
    let expected_min = 4. * (0.2 + 0.01 * 0.98_f64.ln()).powi(2);
    assert!((surface.min_calendar_variance_spread() - expected_min).abs() < 1e-14);
    assert_eq!(surface.black_variance_on_date(start, 1.).unwrap(), 0.);
    assert!((surface.black_vol_on_date(dates[1], 2.).unwrap() - 0.4).abs() < 1e-14);
    assert!(
        surface
            .black_vol_on_date(SurfaceDate::from_ymd(2026, 1, 1).unwrap(), 2.)
            .is_err()
    );

    let t = 1.5;
    let f = 2_f64.sqrt();
    for m in [0.98_f64, 1., 1.02] {
        let k = m * f;
        let y = m.ln();
        // On this surface's clock, sigma(y) = 2*(0.2 + 0.01 y).
        let v = 0.4 + 0.02 * y;
        let w = t * v * v;
        let p = 2. * t * v * 0.02;
        let q = 2. * t * 0.02 * 0.02;
        let g = (1. - y * p / (2. * w)).powi(2) - p * p * (1. / w + 0.25) / 4. + q / 2.;
        assert!((surface.black_variance(t, k).unwrap() - w).abs() < 1e-14);
        assert!((surface.dw_dt(t, k).unwrap() - v * v).abs() < 1e-14);
        let local = surface.dupire_local_vol(t, k).unwrap();
        assert!((local - v / g.sqrt()).abs() < 2e-8, "{m} {local}");
    }
    for m in [0.979, 1.021] {
        assert!(matches!(
            surface.dupire_local_vol(t, m * f),
            Err(PiecewiseSurfaceError::StrikeOutOfBounds { .. })
        ));
    }
    let tiny = build(bounds, 1e-200, 0.).unwrap();
    assert!((tiny.black_vol(t, f).unwrap() / 2e-200 - 1.).abs() < 1e-14);
    assert!((tiny.dupire_local_vol(t, f).unwrap() / 2e-200 - 1.).abs() < 1e-14);
    assert!(matches!(
        build([[0.8, 0.9], [1.1, 1.2]], 0.2, 0.),
        Err(PiecewiseSurfaceError::InvalidInput(_))
    ));
}

#[test]
fn disabled_extrapolation_checks_only_shared_forward_moneyness() {
    use ql_vol::PiecewiseSurfaceError;
    for cfg in [
        PiecewiseSurfaceConfig::default(),
        PiecewiseSurfaceConfig::quantlib_grid_default(),
    ] {
        let build = |later, allow| {
            PiecewiseBlackVarianceSurface::from_tenor_slices(
                100.,
                &[1., 2.],
                &[100., 200.],
                &[vec![80., 100., 120.], later],
                &[vec![0.22, 0.2, 0.2], vec![0.21 / 2_f64.sqrt(); 2]],
                cfg.with_extrapolation(allow),
            )
        };
        let surface = build(vec![200., 240.], false).unwrap();
        assert!((surface.min_calendar_variance_spread() - 0.0041).abs() < 1e-14);
        let f = surface.forward_at(1.5).unwrap();
        assert!(surface.black_variance(1.5, f * 1.1).is_ok());
        assert!(matches!(
            surface.black_variance(1.5, f * 0.9),
            Err(PiecewiseSurfaceError::StrikeOutOfBounds { .. })
        ));
        assert!(matches!(
            build(vec![200., 240.], true),
            Err(PiecewiseSurfaceError::CalendarArbitrage { .. })
        ));
        assert!(matches!(
            build(vec![160., 240.], false),
            Err(PiecewiseSurfaceError::CalendarArbitrage { .. })
        ));
        assert!(matches!(
            build(vec![280., 300.], false),
            Err(PiecewiseSurfaceError::InvalidInput(_))
        ));
    }
}

#[test]
fn moving_overlap_boundary_carries_both_strike_and_forward_risk() {
    let c = Dual2::<2>::from_value;
    let k = Dual2::variable(220., 0);
    let f = Dual2::variable(200., 1);
    let price = k * c(100.) / f;
    let log_variance = ((price / c(80.)).ln() / 1.5_f64.ln())
        * (0.22_f64.powi(2) - 0.18_f64.powi(2))
        + 0.18_f64.powi(2);
    let vol = (price - 80.) * 0.001 + 0.18;
    for (cfg, earlier) in [
        (PiecewiseSurfaceConfig::default(), log_variance),
        (PiecewiseSurfaceConfig::quantlib_grid_default(), vol * vol),
    ] {
        let surface = PiecewiseBlackVarianceSurface::from_tenor_slices(
            c(100.),
            &[c(1.), c(2.)],
            &[c(100.), f],
            &[vec![c(80.), c(120.)], vec![c(170.), k]],
            &[vec![c(0.18), c(0.22)], vec![c(0.23 / 2_f64.sqrt()); 2]],
            cfg.with_extrapolation(false),
        )
        .unwrap();
        let found = surface.min_calendar_variance_spread();
        let expected = c(0.23_f64.powi(2)) - earlier;
        assert!((found.val - expected.val).abs() < 1e-14);
        for i in 0..2 {
            assert!((found.d1[i] - expected.d1[i]).abs() < 1e-15);
            for j in 0..2 {
                assert!((found.d2[i][j] - expected.d2[i][j]).abs() < 1e-16);
            }
        }
    }
}

#[test]
fn coincident_knot_takes_risk_only_from_the_minimizing_tenors() {
    type D = Dual2<2>;
    let c = D::from_value;
    let surface = PiecewiseBlackVarianceSurface::from_tenor_slices(
        c(100.),
        &[c(1.), c(2.), c(3.)],
        &[c(100.); 3],
        &[
            vec![c(80.), D::variable(110., 0), c(120.)],
            vec![c(80.), c(120.)],
            vec![c(85.), D::variable(110., 1), c(120.)],
        ],
        &[
            vec![c(0.1); 3],
            vec![c(0.18 / 2_f64.sqrt()), c(0.22 / 2_f64.sqrt())],
            vec![
                c(0.245 / 3_f64.sqrt()),
                c(0.215 / 3_f64.sqrt()),
                c(0.245 / 3_f64.sqrt()),
            ],
        ],
        PiecewiseSurfaceConfig::quantlib_grid_default(),
    )
    .unwrap();
    // At the last smile's kink k, the preceding total deviation is
    // 0.18 + 0.001(k-80). The first smile contributes no derivative.
    let m = surface.min_calendar_variance_spread();
    assert!((m.val - (0.215_f64.powi(2) - 0.21_f64.powi(2))).abs() < 1e-14);
    assert_eq!(m.d1[0], 0.);
    assert_eq!(m.d2[0], [0.; 2]);
    assert!((m.d1[1] + 0.00042).abs() < 1e-15);
    assert!((m.d2[1][1] + 2e-6).abs() < 1e-16);
}

#[test]
fn close_tenors_retain_annual_calendar_slope_and_dupire_volatility() {
    type D = Dual2<2>;
    let c = D::from_value;
    let t0 = 1_f64;
    let mid = t0.next_up();
    let t1 = mid.next_up();
    for config in [
        PiecewiseSurfaceConfig::default(),
        PiecewiseSurfaceConfig::quantlib_grid_default(),
    ] {
        for strikes in [&[100.][..], &[80., 100., 120.][..]] {
            let quotes = vec![vec![0.2, 0.2]; strikes.len()];
            let s = PiecewiseBlackVarianceSurface::make_from_grid(
                100.,
                &[t0, t1],
                &[100.; 2],
                strikes,
                &quotes,
                config,
            )
            .unwrap();
            let q = D::variable(0.2, 0);
            let d = PiecewiseBlackVarianceSurface::make_from_grid(
                c(100.),
                &[c(t0), c(t1)],
                &[c(100.); 2],
                &strikes.iter().copied().map(c).collect::<Vec<_>>(),
                &vec![vec![q, q]; strikes.len()],
                config,
            )
            .unwrap();
            for k in [100., 105.] {
                assert!((s.dw_dt(mid, k).unwrap() - 0.04).abs() < 1e-15);
                assert!((s.dupire_local_vol(mid, k).unwrap() - 0.20).abs() < 1e-15);
                let slope = d.dw_dt(c(mid), c(k)).unwrap();
                assert!((slope.d1[0] - 0.4).abs() < 1e-14);
                assert!((slope.d2[0][0] - 2.).abs() < 1e-14);
                let w = d.black_variance(D::variable(mid, 1), c(k)).unwrap();
                assert!((w.d1[1] - 0.04).abs() < 1e-15);
                assert!((w.d2[0][1] - 0.4).abs() < 1e-14);
            }
        }
    }
}

#[test]
fn narrow_calendar_interval_checks_slope_and_keeps_finite_variance_risk() {
    type D = ql_ad::Dual<1>;
    let c = D::from_value;
    let mid = 1_f64.next_up();
    let right = mid.next_up();
    let mut late = c(0.2);
    late.d[0] = 1e300;
    for config in [
        PiecewiseSurfaceConfig::default(),
        PiecewiseSurfaceConfig::quantlib_grid_default(),
    ] {
        let surface = PiecewiseBlackVarianceSurface::make_from_grid(
            c(100.),
            &[c(1.), c(right)],
            &[c(100.); 2],
            &[c(100.)],
            &[vec![c(0.2), late]],
            config,
        )
        .unwrap();
        let slope = surface.dw_dt(c(mid), c(100.));
        assert!(
            matches!(slope, Err(ql_vol::PiecewiseSurfaceError::InvalidInput(_))),
            "{slope:?}"
        );
        let v = surface.black_variance(c(mid), c(100.)).unwrap();
        assert!((v.d[0] / (0.2 * right * 1e300) - 1.).abs() < 1e-14);
    }
}

#[test]
fn a_zero_quote_does_not_change_the_calendar_clock_at_other_cubic_knots() {
    type D = Dual2<2>;
    let c = D::from_value;
    let mid = 1_f64.next_up();
    let right = mid.next_up();
    let q = D::variable(0.2, 0);
    let zero = D::variable(0., 1);
    let s = PiecewiseBlackVarianceSurface::make_from_grid(
        c(100.),
        &[c(1.), c(right)],
        &[c(100.); 2],
        &[c(100.), c(120.)],
        &[vec![q, q], vec![zero; 2]],
        PiecewiseSurfaceConfig::default(),
    )
    .unwrap();
    let slope = s.dw_dt(c(mid), c(100.)).unwrap();
    assert!((slope.val - 0.04).abs() < 1e-15, "{slope:?}");
    assert!((slope.d1[0] - 0.4).abs() < 1e-14);
    assert!((slope.d2[0][0] - 2.).abs() < 1e-14);
    assert_eq!(s.black_vol(c(right), c(120.)).unwrap().d1, [0., 1.]);

    // At zero the curvature still depends on the square of the quote seed.
    for (time, seed) in [(1e-300, 1e200), (1e300, 1e-200)] {
        let surface = PiecewiseBlackVarianceSurface::make_from_grid(
            c(1.),
            &[c(time)],
            &[c(1.)],
            &[c(1.)],
            &[vec![zero * seed]],
            PiecewiseSurfaceConfig::default(),
        )
        .unwrap();
        let v = surface.black_variance(c(time), c(1.)).unwrap();
        assert!((v.d2[1][1] / (2. * time * seed * seed) - 1.).abs() < 1e-14);
    }
}
