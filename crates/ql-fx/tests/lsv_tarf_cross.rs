use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_fx::{
    CalibratedFxLsvSurface, FxExactTarfScheduleSpec, FxHestonSlvParams, FxLsvFokkerPlanckConfig,
    FxLsvTarfError, FxTriangularSmileSpec, NdfSettlementLagSpec, TargetRedemptionStyle,
    lift_black_vol, try_calibrate_fx_lsv_fokker_planck, try_ndf_lag_convexity_forward,
    try_price_fx_lsv_tarf_pde, try_synthesize_fx_triangular_cross_smile,
};
use ql_math::{PhiloxRng, norm_cdf, norm_pdf, normal_mills_ratio};
use ql_vol::black76_price;

#[test]
fn forward_surface_is_mass_conservative() {
    let s = try_calibrate_fx_lsv_fokker_planck::<f64>(
        &FxLsvFokkerPlanckConfig::default(),
        &FxHestonSlvParams::default(),
    )
    .unwrap();
    for k in 0..s.times.len() {
        assert!((s.total_mass(k) - 1.0).abs() < 1e-12);
    }
    for (t, x, v) in [
        (0, 0, s.nv()),
        (0, s.nx(), 0),
        (s.times.len(), 0, 0),
        (usize::MAX, usize::MAX, usize::MAX),
    ] {
        assert_eq!(s.mass_at(t, x, v), None);
        assert_eq!(s.leverage_at(t, x, v), None);
    }
    let mut invalid = s;
    invalid.leverage.fill(f64::MAX);
    assert_eq!(
        try_price_fx_lsv_tarf_pde(&invalid, &FxExactTarfScheduleSpec::default()),
        Err(FxLsvTarfError::NonFiniteOutput)
    );
}

#[test]
fn unrepresentable_lsv_grids_are_rejected_before_allocation() {
    for (nx, nv, nt) in [
        (2, 2, usize::MAX),
        (usize::MAX, 2, 1),
        (2, usize::MAX / 2, 1),
        (2, 2, isize::MAX as usize / 8),
    ] {
        let cfg = FxLsvFokkerPlanckConfig {
            nx,
            nv,
            nt,
            ..Default::default()
        };
        assert!(matches!(
            try_calibrate_fx_lsv_fokker_planck(&cfg, &FxHestonSlvParams::<f64>::default()),
            Err(FxLsvTarfError::InvalidInput(_))
        ));
    }
}

#[test]
fn ndf_same_day_and_zero_fixing_have_no_lag_shift_and_match_exact_integral() {
    let p = NdfSettlementLagSpec {
        delivery_forward: 1.1,
        fixing_time: 1.0,
        settlement_time: 1.0,
        spot_volatility: 0.2,
        domestic_volatility: 0.01,
        foreign_volatility: 0.01,
        domestic_mean_reversion: 0.1,
        foreign_mean_reversion: 0.2,
        correlation_spot_domestic: 0.2,
        correlation_spot_foreign: 0.1,
        correlation_domestic_foreign: 0.5,
        inverse_usd_settlement: true,
    };
    let r = try_ndf_lag_convexity_forward(&p).unwrap();
    assert!((r.convexity_factor - 1.0).abs() < 1e-15);
    assert!((r.lag_forward - p.delivery_forward).abs() < 1e-15);

    // Zero fixing time with positive settlement lag has no fixing uncertainty, so factor == 1.
    let p_zero_fix = NdfSettlementLagSpec {
        fixing_time: 0.0,
        settlement_time: 0.5,
        ..p
    };
    let r_zero_fix = try_ndf_lag_convexity_forward(&p_zero_fix).unwrap();
    assert_eq!(r_zero_fix.convexity_factor, 1.0);
    assert_eq!(r_zero_fix.lag_forward, p_zero_fix.delivery_forward);

    // Positive fixing time and lag match exact closed-form 3-factor HW convexity integral.
    let p_lag = NdfSettlementLagSpec {
        delivery_forward: 1.25,
        fixing_time: 1.5,
        settlement_time: 1.75,
        spot_volatility: 0.18,
        domestic_volatility: 0.015,
        foreign_volatility: 0.012,
        domestic_mean_reversion: 0.15,
        foreign_mean_reversion: 0.25,
        correlation_spot_domestic: 0.3,
        correlation_spot_foreign: -0.2,
        correlation_domestic_foreign: 0.4,
        inverse_usd_settlement: false,
    };
    let r_lag = try_ndf_lag_convexity_forward(&p_lag).unwrap();
    let lag = p_lag.settlement_time - p_lag.fixing_time;
    let tf = p_lag.fixing_time;
    let ad = p_lag.domestic_mean_reversion;
    let af = p_lag.foreign_mean_reversion;
    let bd = (1.0 - (-ad * lag).exp()) / ad;
    let bd_tf = (1.0 - (-ad * tf).exp()) / ad;
    let exact_df_int =
        ((1.0 - (-ad * tf).exp()) / ad - (1.0 - (-(ad + af) * tf).exp()) / (ad + af)) / af;
    let expected_bracket = p_lag.correlation_spot_domestic * p_lag.spot_volatility * bd_tf
        + 0.5 * p_lag.domestic_volatility * bd_tf * bd_tf
        - p_lag.correlation_domestic_foreign * p_lag.foreign_volatility * exact_df_int;
    let expected_factor = (-p_lag.domestic_volatility * bd * expected_bracket).exp();
    assert!(
        (r_lag.convexity_factor - expected_factor).abs() < 1e-14,
        "factor={} expected={expected_factor}",
        r_lag.convexity_factor
    );
    assert!((r_lag.lag_forward - p_lag.delivery_forward * expected_factor).abs() < 1e-14);

    let zero_reversion = NdfSettlementLagSpec {
        domestic_mean_reversion: 0.0,
        foreign_mean_reversion: 0.0,
        ..p_lag
    };
    let bracket = p_lag.correlation_spot_domestic * p_lag.spot_volatility * tf
        + 0.5
            * (p_lag.domestic_volatility
                - p_lag.correlation_domestic_foreign * p_lag.foreign_volatility)
            * tf
            * tf;
    let expected = (-p_lag.domestic_volatility * lag * bracket).exp();
    let actual = try_ndf_lag_convexity_forward(&zero_reversion).unwrap();
    assert!((actual.convexity_factor - expected).abs() < 1e-14);

    let singular = NdfSettlementLagSpec {
        correlation_spot_domestic: 1.0,
        correlation_spot_foreign: 0.3,
        correlation_domestic_foreign: 0.3,
        ..p_lag
    };
    assert!(try_ndf_lag_convexity_forward(&singular).is_ok());
    assert!(matches!(
        try_ndf_lag_convexity_forward(&NdfSettlementLagSpec {
            correlation_domestic_foreign: -0.3,
            ..singular
        }),
        Err(FxLsvTarfError::InvalidInput(_))
    ));
}

#[test]
fn ndf_long_fixing_integral_preserves_time_and_reversion_greeks() {
    type D = Dual2<2>;
    let t = D::variable(20.0, 0);
    let a = D::from_value(2.0);
    let b = D::variable(1.0, 1);
    let p = NdfSettlementLagSpec {
        delivery_forward: D::from_value(1.25),
        fixing_time: t,
        settlement_time: D::from_value(20.5),
        spot_volatility: D::from_value(0.2),
        domestic_volatility: D::from_value(0.1),
        foreign_volatility: D::from_value(0.3),
        domestic_mean_reversion: a,
        foreign_mean_reversion: b,
        correlation_spot_domestic: D::from_value(0.0),
        correlation_spot_foreign: D::from_value(0.0),
        correlation_domestic_foreign: D::from_value(1.0),
        inverse_usd_settlement: false,
    };
    let b_fn = |r: D, time: D| -(-r * time).exp_m1() / r;
    let integral = (b_fn(a, t) - b_fn(a + b, t)) / b;
    let expected = (-p.domestic_volatility
        * b_fn(a, p.settlement_time - t)
        * (p.domestic_volatility * b_fn(a, t) * b_fn(a, t) * 0.5
            - p.foreign_volatility * integral))
        .exp();
    let factor = try_ndf_lag_convexity_forward(&p).unwrap().convexity_factor;
    assert!((factor.val - expected.val).abs() < 1e-14);
    for i in 0..2 {
        assert!((factor.d1[i] - expected.d1[i]).abs() < 1e-14);
        for j in 0..2 {
            assert!((factor.d2[i][j] - expected.d2[i][j]).abs() < 1e-14);
        }
    }
}

#[test]
fn tarf_uncapped_single_fixing_satisfies_garman_kohlhagen_parity() {
    let surface = try_calibrate_fx_lsv_fokker_planck::<f64>(
        &FxLsvFokkerPlanckConfig {
            nx: 11,
            nv: 5,
            nt: 4,
            ..Default::default()
        },
        &FxHestonSlvParams::default(),
    )
    .unwrap();
    let spot = 1.15;
    let r_d = 0.05;
    let r_f = 0.02;
    let t_fix = 2.0;
    let fwd = spot * ((r_d - r_f) * t_fix).exp();

    // 1-fixing uncapped 1x TARF struck at 2Y forward K = F has exact npv == 0.0.
    let spec_atm = FxExactTarfScheduleSpec {
        notional: 1_000_000.0,
        spot,
        strike: fwd,
        target_cap: 100.0,
        downside_leverage: 1.0,
        fixing_times: vec![t_fix],
        settlement_times: vec![t_fix],
        domestic_rate: r_d,
        foreign_rate: r_f,
        volatility: 0.18,
        knockout_barrier: None,
        redemption_style: TargetRedemptionStyle::ExactCap,
        smoothing_eps: 1e-12,
    };
    let rep_atm = try_price_fx_lsv_tarf_pde(&surface, &spec_atm).unwrap();
    assert!(
        rep_atm.npv.abs() < 1e-10,
        "ATM forward 1x TARF npv={}",
        rep_atm.npv
    );

    // Delayed settlement discounts once from t_settle while keeping undiscounted call in target.
    let t_settle = 2.25;
    let k_off = 1.10;
    let spec_off = FxExactTarfScheduleSpec {
        strike: k_off,
        settlement_times: vec![t_settle],
        ..spec_atm.clone()
    };
    let rep_off = try_price_fx_lsv_tarf_pde(&surface, &spec_off).unwrap();
    let expected_npv = spec_off.notional * (fwd - k_off) * (-r_d * t_settle).exp();
    assert!(
        (rep_off.npv - expected_npv).abs() < 1e-9,
        "off-ATM npv={} expected={expected_npv}",
        rep_off.npv
    );

    // Settlement earlier than fixing is rejected.
    let spec_bad_settle = FxExactTarfScheduleSpec {
        settlement_times: vec![t_fix - 0.1],
        ..spec_atm
    };
    assert_eq!(
        try_price_fx_lsv_tarf_pde(&surface, &spec_bad_settle),
        Err(FxLsvTarfError::InvalidInput("settlement schedule"))
    );
}

#[test]
fn triangular_smile_ad_dual_dual2_and_tape_match_fd() {
    let base = |va: f64, vb: f64, rho: f64| FxTriangularSmileSpec {
        spot_a_u: 1.2,
        spot_b_u: 1.1,
        volatility_a_u: va,
        volatility_b_u: vb,
        correlation: rho,
        maturity: 1.25,
        discount_factor_u: 0.96,
        strikes: vec![0.95, 1.09, 1.25],
    };

    let f64_rep = try_synthesize_fx_triangular_cross_smile(&base(0.20, 0.15, 0.25)).unwrap();
    assert!(f64_rep.call_prices.iter().all(|x| x.is_finite()));
    assert!(f64_rep.implied_volatilities.iter().all(|x| x.is_finite()));

    // Dual<3> first-order sensitivities wrt (vol_a, vol_b, rho) vs central FD.
    let spec_dual = FxTriangularSmileSpec {
        spot_a_u: Dual::<3>::from_value(1.2),
        spot_b_u: Dual::from_value(1.1),
        volatility_a_u: Dual::variable(0.20, 0),
        volatility_b_u: Dual::variable(0.15, 1),
        correlation: Dual::variable(0.25, 2),
        maturity: Dual::from_value(1.25),
        discount_factor_u: Dual::from_value(0.96),
        strikes: vec![
            Dual::from_value(0.95),
            Dual::from_value(1.09),
            Dual::from_value(1.25),
        ],
    };
    let rep_dual = try_synthesize_fx_triangular_cross_smile(&spec_dual).unwrap();
    let h = 1e-6;
    let fd_va = (try_synthesize_fx_triangular_cross_smile(&base(0.20 + h, 0.15, 0.25))
        .unwrap()
        .implied_volatilities[1]
        - try_synthesize_fx_triangular_cross_smile(&base(0.20 - h, 0.15, 0.25))
            .unwrap()
            .implied_volatilities[1])
        / (2.0 * h);
    let fd_vb = (try_synthesize_fx_triangular_cross_smile(&base(0.20, 0.15 + h, 0.25))
        .unwrap()
        .implied_volatilities[1]
        - try_synthesize_fx_triangular_cross_smile(&base(0.20, 0.15 - h, 0.25))
            .unwrap()
            .implied_volatilities[1])
        / (2.0 * h);
    let fd_rho = (try_synthesize_fx_triangular_cross_smile(&base(0.20, 0.15, 0.25 + h))
        .unwrap()
        .implied_volatilities[1]
        - try_synthesize_fx_triangular_cross_smile(&base(0.20, 0.15, 0.25 - h))
            .unwrap()
            .implied_volatilities[1])
        / (2.0 * h);
    for (idx, iv) in rep_dual.implied_volatilities.iter().enumerate() {
        assert!(
            (iv.val - rep_dual.effective_volatility.val).abs() < 1e-12,
            "strike {idx} primal mismatch"
        );
        assert!((iv.d[0] - fd_va).abs() < 1e-8);
        assert!((iv.d[1] - fd_vb).abs() < 1e-8);
        assert!((iv.d[2] - fd_rho).abs() < 1e-8);
        assert!((iv.d[0] - rep_dual.effective_volatility.d[0]).abs() < 1e-11);
        assert!((iv.d[1] - rep_dual.effective_volatility.d[1]).abs() < 1e-11);
        assert!((iv.d[2] - rep_dual.effective_volatility.d[2]).abs() < 1e-11);
    }

    // Dual2<2> Hessian wrt (vol_a, rho) matches exact effective_volatility Hessian.
    let spec_d2 = FxTriangularSmileSpec {
        spot_a_u: Dual2::<2>::from_value(1.2),
        spot_b_u: Dual2::from_value(1.1),
        volatility_a_u: Dual2::variable(0.20, 0),
        volatility_b_u: Dual2::from_value(0.15),
        correlation: Dual2::variable(0.25, 1),
        maturity: Dual2::from_value(1.25),
        discount_factor_u: Dual2::from_value(0.96),
        strikes: vec![Dual2::from_value(0.95), Dual2::from_value(1.25)],
    };
    let rep_d2 = try_synthesize_fx_triangular_cross_smile(&spec_d2).unwrap();
    for iv in &rep_d2.implied_volatilities {
        for i in 0..2 {
            assert!((iv.d1[i] - rep_d2.effective_volatility.d1[i]).abs() < 1e-11);
            for j in 0..2 {
                assert!(
                    (iv.d2[i][j] - rep_d2.effective_volatility.d2[i][j]).abs() < 1e-9,
                    "d2[{i}][{j}]: got {} expected {}",
                    iv.d2[i][j],
                    rep_d2.effective_volatility.d2[i][j]
                );
            }
        }
    }

    // TapeVar reverse-mode adjoint matches Dual<3> tangents.
    let guard = TapeScope::guard();
    let (va_tv, vb_tv, rho_tv) =
        TapeScope::with_active(|t| (t.input(0.20), t.input(0.15), t.input(0.25)));
    let spec_tv = FxTriangularSmileSpec {
        spot_a_u: TapeVar::from_f64(1.2),
        spot_b_u: TapeVar::from_f64(1.1),
        volatility_a_u: va_tv,
        volatility_b_u: vb_tv,
        correlation: rho_tv,
        maturity: TapeVar::from_f64(1.25),
        discount_factor_u: TapeVar::from_f64(0.96),
        strikes: vec![TapeVar::from_f64(0.95), TapeVar::from_f64(1.25)],
    };
    let rep_tv = try_synthesize_fx_triangular_cross_smile(&spec_tv).unwrap();
    let grad = TapeScope::gradient_from(rep_tv.implied_volatilities[0]);
    assert!((grad.gradient(va_tv) - rep_dual.implied_volatilities[0].d[0]).abs() < 1e-11);
    assert!((grad.gradient(vb_tv) - rep_dual.implied_volatilities[0].d[1]).abs() < 1e-11);
    assert!((grad.gradient(rho_tv) - rep_dual.implied_volatilities[0].d[2]).abs() < 1e-11);
    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }

    // lift_black_vol preserves Dual derivative from AD residual.
    let target = Dual::<1>::variable(0.25, 0);
    let x_star = 0.25;
    let res = Dual::from_value(x_star * x_star) - target * target;
    let slope = Dual::from_value(2.0 * x_star);
    let lifted = lift_black_vol(x_star, res, slope).unwrap();
    assert!((lifted.val - 0.25).abs() < 1e-15);
    assert!((lifted.d[0] - 1.0).abs() < 1e-14);
}

#[test]
fn lsv_tarf_cross_rejects_nan_ad_lanes_and_rolls_back_tape_on_err() {
    let nan_lane = Dual::<1> {
        val: 0.2,
        d: [f64::NAN],
    };

    // NaN derivative lane rejection across all entry points.
    let bad_slv = FxHestonSlvParams::<Dual<1>> {
        domestic_rate: nan_lane,
        ..Default::default()
    };
    assert!(matches!(
        try_calibrate_fx_lsv_fokker_planck(&FxLsvFokkerPlanckConfig::default(), &bad_slv),
        Err(FxLsvTarfError::InvalidInput(_))
    ));

    let good_surface = try_calibrate_fx_lsv_fokker_planck(
        &FxLsvFokkerPlanckConfig {
            nx: 7,
            nv: 5,
            nt: 2,
            ..Default::default()
        },
        &FxHestonSlvParams::<Dual<1>>::default(),
    )
    .unwrap();
    let bad_tarf = FxExactTarfScheduleSpec::<Dual<1>> {
        domestic_rate: nan_lane,
        ..Default::default()
    };
    assert!(matches!(
        try_price_fx_lsv_tarf_pde(&good_surface, &bad_tarf),
        Err(FxLsvTarfError::InvalidInput(_))
    ));

    let bad_smile = FxTriangularSmileSpec {
        spot_a_u: Dual::<1>::from_value(1.2),
        spot_b_u: Dual::from_value(1.1),
        volatility_a_u: nan_lane,
        volatility_b_u: Dual::from_value(0.15),
        correlation: Dual::from_value(0.25),
        maturity: Dual::from_value(1.0),
        discount_factor_u: Dual::from_value(0.98),
        strikes: vec![Dual::from_value(1.0)],
    };
    assert!(matches!(
        try_synthesize_fx_triangular_cross_smile(&bad_smile),
        Err(FxLsvTarfError::InvalidInput(_))
    ));

    let bad_ndf = NdfSettlementLagSpec {
        delivery_forward: Dual::<1>::from_value(1.1),
        fixing_time: Dual::from_value(1.0),
        settlement_time: Dual::from_value(1.1),
        spot_volatility: nan_lane,
        domestic_volatility: Dual::from_value(0.01),
        foreign_volatility: Dual::from_value(0.01),
        domestic_mean_reversion: Dual::from_value(0.1),
        foreign_mean_reversion: Dual::from_value(0.1),
        correlation_spot_domestic: Dual::from_value(0.2),
        correlation_spot_foreign: Dual::from_value(0.1),
        correlation_domestic_foreign: Dual::from_value(0.3),
        inverse_usd_settlement: false,
    };
    assert!(matches!(
        try_ndf_lag_convexity_forward(&bad_ndf),
        Err(FxLsvTarfError::InvalidInput(_))
    ));

    assert!(matches!(
        lift_black_vol(0.2, nan_lane, Dual::from_value(1.0)),
        Err(FxLsvTarfError::InvalidInput(_))
    ));

    // TapeScope rollback on error across all fallible entry points.
    let guard = TapeScope::guard();
    let spot_tv = TapeScope::with_active(|t| t.input(1.1));
    let zero_tv = TapeScope::with_active(|t| t.input(0.0));
    let slv_tv = FxHestonSlvParams::<TapeVar> {
        spot: spot_tv,
        ..Default::default()
    };
    let surface_tv = try_calibrate_fx_lsv_fokker_planck(
        &FxLsvFokkerPlanckConfig {
            nx: 7,
            nv: 5,
            nt: 2,
            ..Default::default()
        },
        &slv_tv,
    )
    .unwrap();

    let len_before = TapeScope::with_active(|t| t.len());
    // 1. Calibration failure (overflowing rates produce non-finite forward -> NonFiniteOutput)
    let mut overflow_slv = slv_tv;
    overflow_slv.domestic_rate = TapeVar::from_f64(1e4);
    assert!(
        try_calibrate_fx_lsv_fokker_planck(
            &FxLsvFokkerPlanckConfig {
                nx: 7,
                nv: 5,
                nt: 2,
                ..Default::default()
            },
            &overflow_slv
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

    // 2. TARF pricing failure mid-loop (second fixing has settlement < fixing)
    let bad_tarf_tv = FxExactTarfScheduleSpec::<TapeVar> {
        spot: spot_tv,
        fixing_times: vec![0.5, 1.0],
        settlement_times: vec![0.5, 0.9],
        ..Default::default()
    };
    assert!(try_price_fx_lsv_tarf_pde(&surface_tv, &bad_tarf_tv).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

    // 3. Triangular smile failure after Black calls computed (zero vol -> singular vega in IFT)
    let bad_smile_tv = FxTriangularSmileSpec {
        spot_a_u: spot_tv,
        spot_b_u: TapeVar::from_f64(1.0),
        volatility_a_u: zero_tv,
        volatility_b_u: zero_tv,
        correlation: TapeVar::from_f64(0.0),
        maturity: TapeVar::from_f64(1.0),
        discount_factor_u: TapeVar::from_f64(0.98),
        strikes: vec![TapeVar::from_f64(1.5)],
    };
    assert!(try_synthesize_fx_triangular_cross_smile(&bad_smile_tv).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

    // 4. NDF failure after arithmetic overflow -> NonFiniteOutput
    let bad_ndf_tv = NdfSettlementLagSpec {
        delivery_forward: spot_tv,
        fixing_time: TapeVar::from_f64(10.0),
        settlement_time: TapeVar::from_f64(20.0),
        spot_volatility: TapeVar::from_f64(1e12),
        domestic_volatility: TapeVar::from_f64(1e10),
        foreign_volatility: TapeVar::from_f64(0.01),
        domestic_mean_reversion: TapeVar::from_f64(0.0),
        foreign_mean_reversion: TapeVar::from_f64(0.0),
        correlation_spot_domestic: TapeVar::from_f64(-1.0),
        correlation_spot_foreign: TapeVar::from_f64(0.0),
        correlation_domestic_foreign: TapeVar::from_f64(0.0),
        inverse_usd_settlement: false,
    };
    assert!(try_ndf_lag_convexity_forward(&bad_ndf_tv).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

    // 5. lift_black_vol failure on singular slope
    assert!(lift_black_vol(0.2, spot_tv, zero_tv).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}

#[test]
fn lsv_calibration_preserves_ad_lanes_and_connects_to_tarf_pricing() {
    let cfg = FxLsvFokkerPlanckConfig {
        nx: 11,
        nv: 7,
        nt: 4,
        ..Default::default()
    };
    // Differentiate wrt (variance, theta, kappa, vol_of_vol, leverage).
    let base = [0.04, 0.05, 1.2, 0.4, 1.1];
    let make_params = |p: [f64; 5]| FxHestonSlvParams {
        spot: 1.10,
        variance: p[0],
        kappa: p[2],
        theta: p[1],
        vol_of_vol: p[3],
        rho: -0.5,
        domestic_rate: 0.03,
        foreign_rate: 0.01,
        maturity: 1.0,
        leverage: p[4],
    };
    let make_tarf = |vol: f64| FxExactTarfScheduleSpec {
        notional: 100_000.0,
        spot: 1.10,
        strike: 1.08,
        target_cap: 0.15,
        downside_leverage: 2.0,
        fixing_times: vec![0.25, 0.50, 0.75, 1.00],
        settlement_times: vec![0.27, 0.52, 0.77, 1.02],
        domestic_rate: 0.03,
        foreign_rate: 0.01,
        volatility: vol,
        knockout_barrier: Some(1.25),
        redemption_style: TargetRedemptionStyle::ExactCap,
        smoothing_eps: 1e-8,
    };

    let p_dual = FxHestonSlvParams {
        spot: Dual::<5>::from_value(1.10),
        variance: Dual::variable(base[0], 0),
        theta: Dual::variable(base[1], 1),
        kappa: Dual::variable(base[2], 2),
        vol_of_vol: Dual::variable(base[3], 3),
        leverage: Dual::variable(base[4], 4),
        rho: Dual::from_value(-0.5),
        domestic_rate: Dual::from_value(0.03),
        foreign_rate: Dual::from_value(0.01),
        maturity: Dual::from_value(1.0),
    };
    let surf_d = try_calibrate_fx_lsv_fokker_planck(&cfg, &p_dual).unwrap();
    let last_k = surf_d.times.len() - 1;
    let total_m = surf_d.total_mass(last_k);
    assert!((total_m.val - 1.0).abs() < 1e-12);
    for d in &total_m.d {
        assert!(d.abs() < 1e-12);
    }

    let tarf_d_spec = FxExactTarfScheduleSpec {
        notional: Dual::<5>::from_value(100_000.0),
        spot: Dual::from_value(1.10),
        strike: Dual::from_value(1.08),
        target_cap: Dual::from_value(0.15),
        downside_leverage: Dual::from_value(2.0),
        fixing_times: vec![0.25, 0.50, 0.75, 1.00],
        settlement_times: vec![0.27, 0.52, 0.77, 1.02],
        domestic_rate: Dual::from_value(0.03),
        foreign_rate: Dual::from_value(0.01),
        volatility: Dual::from_value(0.20),
        knockout_barrier: Some(Dual::from_value(1.25)),
        redemption_style: TargetRedemptionStyle::ExactCap,
        smoothing_eps: 1e-8,
    };
    let rep_d = try_price_fx_lsv_tarf_pde(&surf_d, &tarf_d_spec).unwrap();
    // Surface leverage and variance genuinely move TARF NPV.
    assert!(rep_d.npv.d[0].abs() > 10.0, "d(npv)/dv0={}", rep_d.npv.d[0]);
    assert!(
        rep_d.npv.d[4].abs() > 100.0,
        "d(npv)/dlev={}",
        rep_d.npv.d[4]
    );

    let probe_x = cfg.nx / 2;
    let probe_v = 1;
    for lane in 0..5 {
        // A 1e-6 vol-of-vol bump changes this 39,000 price by only
        // a few ULPs. Resolve that small sensitivity before differencing.
        let h = if lane == 3 { 1e-3 } else { 1e-6 };
        let mut up = base;
        let mut dn = base;
        up[lane] += h;
        dn[lane] -= h;
        let su = try_calibrate_fx_lsv_fokker_planck(&cfg, &make_params(up)).unwrap();
        let sd = try_calibrate_fx_lsv_fokker_planck(&cfg, &make_params(dn)).unwrap();
        let fd_dens = (su.mass_at(last_k, probe_x, probe_v).unwrap()
            - sd.mass_at(last_k, probe_x, probe_v).unwrap())
            / (2.0 * h);
        let fd_lev = (su.leverage_at(last_k, probe_x, probe_v).unwrap()
            - sd.leverage_at(last_k, probe_x, probe_v).unwrap())
            / (2.0 * h);
        let ad_dens = surf_d.mass_at(last_k, probe_x, probe_v).unwrap().d[lane];
        let ad_lev = surf_d.leverage_at(last_k, probe_x, probe_v).unwrap().d[lane];
        assert!(
            (ad_dens - fd_dens).abs() < 1e-6 * fd_dens.abs().max(1.0),
            "density lane {lane}: ad={ad_dens} fd={fd_dens}"
        );
        assert!(
            (ad_lev - fd_lev).abs() < 1e-6 * fd_lev.abs().max(1.0),
            "leverage lane {lane}: ad={ad_lev} fd={fd_lev}"
        );

        let ru = try_price_fx_lsv_tarf_pde(&su, &make_tarf(0.20)).unwrap();
        let rd = try_price_fx_lsv_tarf_pde(&sd, &make_tarf(0.20)).unwrap();
        let fd_npv = (ru.npv - rd.npv) / (2.0 * h);
        let tolerance = if lane == 3 { 1e-7 } else { 1e-5 };
        assert!(
            (rep_d.npv.d[lane] - fd_npv).abs() < tolerance * fd_npv.abs().max(1.0),
            "tarf npv lane {lane}: ad={} fd={fd_npv}",
            rep_d.npv.d[lane]
        );
    }

    // Directly scaling surface.leverage moves TARF pricing even for fixed params/spec.
    let mut surf_scaled = try_calibrate_fx_lsv_fokker_planck(&cfg, &make_params(base)).unwrap();
    let rep_base = try_price_fx_lsv_tarf_pde(&surf_scaled, &make_tarf(0.20)).unwrap();
    for l in &mut surf_scaled.leverage {
        *l *= 1.5;
    }
    let rep_scaled = try_price_fx_lsv_tarf_pde(&surf_scaled, &make_tarf(0.20)).unwrap();
    assert!(
        (rep_scaled.npv - rep_base.npv).abs() > 100.0,
        "surface.leverage scaling did not move TARF price: base={} scaled={}",
        rep_base.npv,
        rep_scaled.npv
    );
}

#[test]
fn tarf_delta_gamma_knockout_time_and_smooth_target_probability() {
    let cfg = FxLsvFokkerPlanckConfig {
        nx: 11,
        nv: 5,
        nt: 4,
        ..Default::default()
    };

    // 1. Exact 1-fixing uncapped 1x synthetic forward counterexample.
    let surf_fwd = try_calibrate_fx_lsv_fokker_planck(
        &cfg,
        &FxHestonSlvParams {
            spot: 1.15,
            variance: 0.0324,
            theta: 0.0324,
            domestic_rate: 0.05,
            foreign_rate: 0.02,
            maturity: 2.0,
            ..Default::default()
        },
    )
    .unwrap();
    let spot = 1.15_f64;
    let r_d = 0.05_f64;
    let r_f = 0.02_f64;
    let t_fix = 2.0_f64;
    let k_atm = spot * ((r_d - r_f) * t_fix).exp();
    let spec_fwd = FxExactTarfScheduleSpec {
        notional: 1_000_000.0,
        spot,
        strike: k_atm,
        target_cap: 100.0,
        downside_leverage: 1.0,
        fixing_times: vec![t_fix],
        settlement_times: vec![t_fix],
        domestic_rate: r_d,
        foreign_rate: r_f,
        volatility: 0.18,
        knockout_barrier: None,
        redemption_style: TargetRedemptionStyle::ExactCap,
        smoothing_eps: 1e-12,
    };
    let rep_fwd = try_price_fx_lsv_tarf_pde(&surf_fwd, &spec_fwd).unwrap();
    let expected_delta = 1_000_000.0 * (-r_f * t_fix).exp();
    assert!(rep_fwd.npv.abs() < 1e-9, "npv={}", rep_fwd.npv);
    assert!(
        (rep_fwd.delta - expected_delta).abs() < 1e-6,
        "delta={} expected={expected_delta}",
        rep_fwd.delta
    );
    assert!(rep_fwd.gamma.abs() < 1e-8, "gamma={}", rep_fwd.gamma);

    // 2. Multi-fixing TARF delta/gamma match finite differences across all redemption styles,
    //    downside leverage, target cap, knockout barrier, and delayed settlement.
    let surf_multi =
        try_calibrate_fx_lsv_fokker_planck(&cfg, &FxHestonSlvParams::<f64>::default()).unwrap();
    for style in [
        TargetRedemptionStyle::FullCoupon,
        TargetRedemptionStyle::ExactCap,
        TargetRedemptionStyle::ZeroKnockout,
    ] {
        let make_spec = |s: f64| FxExactTarfScheduleSpec {
            notional: 500_000.0,
            spot: s,
            strike: 1.08,
            target_cap: 0.16,
            downside_leverage: 2.0,
            fixing_times: vec![0.25, 0.50, 0.75, 1.00],
            settlement_times: vec![0.27, 0.52, 0.77, 1.02],
            domestic_rate: 0.04,
            foreign_rate: 0.01,
            volatility: 0.20,
            knockout_barrier: Some(1.24),
            redemption_style: style,
            smoothing_eps: 1e-6,
        };
        let s0 = 1.12;
        let h = 1e-4;
        let r0 = try_price_fx_lsv_tarf_pde(&surf_multi, &make_spec(s0)).unwrap();
        let ru = try_price_fx_lsv_tarf_pde(&surf_multi, &make_spec(s0 + h)).unwrap();
        let rd = try_price_fx_lsv_tarf_pde(&surf_multi, &make_spec(s0 - h)).unwrap();
        let fd_delta = (ru.npv - rd.npv) / (2.0 * h);
        let fd_gamma = (ru.npv - 2.0 * r0.npv + rd.npv) / (h * h);
        assert!(
            (r0.delta - fd_delta).abs() < 1e-5 * fd_delta.abs().max(1.0),
            "{style:?} delta={} fd={fd_delta}",
            r0.delta
        );
        assert!(
            (r0.gamma - fd_gamma).abs() < 1e-3 * fd_gamma.abs().max(1.0),
            "{style:?} gamma={} fd={fd_gamma}",
            r0.gamma
        );
    }

    // 3. expected_knockout_time weights by fixing time tm (not dt) for both barrier KO and target-cap KO.
    let surf_low_vol = try_calibrate_fx_lsv_fokker_planck(
        &cfg,
        &FxHestonSlvParams {
            variance: 1e-6,
            theta: 1e-6,
            vol_of_vol: 0.0,
            ..Default::default()
        },
    )
    .unwrap();
    // Forward grows from 1.0126 (0.25) -> 1.0253 (0.50) -> 1.0382 (0.75) -> 1.0513 (1.00):
    // barrier at 1.045 knocks out strictly at t = 1.00.
    let spec_bar_ko = FxExactTarfScheduleSpec {
        notional: 1.0,
        spot: 1.0,
        strike: 1.0,
        target_cap: 100.0,
        downside_leverage: 1.0,
        fixing_times: vec![0.25, 0.50, 0.75, 1.00],
        settlement_times: vec![0.25, 0.50, 0.75, 1.00],
        domestic_rate: 0.05,
        foreign_rate: 0.0,
        volatility: 0.001,
        knockout_barrier: Some(1.045),
        redemption_style: TargetRedemptionStyle::ExactCap,
        smoothing_eps: 1e-8,
    };
    let rep_bar_ko = try_price_fx_lsv_tarf_pde(&surf_low_vol, &spec_bar_ko).unwrap();
    assert!(
        (rep_bar_ko.expected_knockout_time - 1.00).abs() < 1e-3,
        "barrier expected_knockout_time={} expected ~1.00",
        rep_bar_ko.expected_knockout_time
    );

    // Target cap of 0.75 with 0.20 profit per fixing reaches cap at t = 1.00 (no barrier).
    let spec_cap_ko = FxExactTarfScheduleSpec {
        notional: 1.0,
        spot: 1.20,
        strike: 1.00,
        target_cap: 0.75,
        downside_leverage: 1.0,
        fixing_times: vec![0.25, 0.50, 0.75, 1.00],
        settlement_times: vec![0.25, 0.50, 0.75, 1.00],
        domestic_rate: 0.0,
        foreign_rate: 0.0,
        volatility: 0.001,
        knockout_barrier: None,
        redemption_style: TargetRedemptionStyle::ExactCap,
        smoothing_eps: 1e-8,
    };
    let rep_cap_ko = try_price_fx_lsv_tarf_pde(&surf_low_vol, &spec_cap_ko).unwrap();
    assert!(
        (rep_cap_ko.expected_knockout_time - 1.00).abs() < 1e-3,
        "target-cap expected_knockout_time={} expected ~1.00",
        rep_cap_ko.expected_knockout_time
    );
    assert!(
        (rep_cap_ko.target_reached_probability - 1.00).abs() < 1e-3,
        "target_reached_probability={}",
        rep_cap_ko.target_reached_probability
    );

    // 4. target_reached_probability has smooth, non-zero AD derivatives matching FD and TapeVar.
    let surf_d =
        try_calibrate_fx_lsv_fokker_planck(&cfg, &FxHestonSlvParams::<Dual<2>>::default()).unwrap();
    let spec_d = FxExactTarfScheduleSpec {
        notional: Dual::<2>::from_value(100_000.0),
        spot: Dual::variable(1.12, 0),
        strike: Dual::from_value(1.08),
        target_cap: Dual::variable(0.18, 1),
        downside_leverage: Dual::from_value(2.0),
        fixing_times: vec![0.25, 0.50, 0.75, 1.00],
        settlement_times: vec![0.25, 0.50, 0.75, 1.00],
        domestic_rate: Dual::from_value(0.03),
        foreign_rate: Dual::from_value(0.01),
        volatility: Dual::from_value(0.20),
        knockout_barrier: None,
        redemption_style: TargetRedemptionStyle::ExactCap,
        smoothing_eps: 1e-8,
    };
    let rep_ad = try_price_fx_lsv_tarf_pde(&surf_d, &spec_d).unwrap();
    assert!(rep_ad.target_reached_probability.d[0] > 0.1);
    assert!(rep_ad.target_reached_probability.d[1] < -0.1);
    // Also verify Jet2<Dual> preserves outer AD lanes on delta (d(delta)/dS == gamma).
    assert!(
        (rep_ad.npv.d[0] - rep_ad.delta.val).abs() < 1e-8 * rep_ad.delta.val.abs().max(1.0),
        "d(npv)/dS={} vs delta={}",
        rep_ad.npv.d[0],
        rep_ad.delta.val
    );
    assert!(
        (rep_ad.delta.d[0] - rep_ad.gamma.val).abs() < 1e-6 * rep_ad.gamma.val.abs().max(1.0),
        "d(delta)/dS={} vs gamma={}",
        rep_ad.delta.d[0],
        rep_ad.gamma.val
    );
    let h = 1e-6;
    let eval_prob = |s: f64, cap: f64| {
        try_price_fx_lsv_tarf_pde(
            &surf_multi,
            &FxExactTarfScheduleSpec {
                notional: 100_000.0,
                spot: s,
                strike: 1.08,
                target_cap: cap,
                downside_leverage: 2.0,
                fixing_times: vec![0.25, 0.50, 0.75, 1.00],
                settlement_times: vec![0.25, 0.50, 0.75, 1.00],
                domestic_rate: 0.03,
                foreign_rate: 0.01,
                volatility: 0.20,
                knockout_barrier: None,
                redemption_style: TargetRedemptionStyle::ExactCap,
                smoothing_eps: 1e-8,
            },
        )
        .unwrap()
        .target_reached_probability
    };
    let fd_ps = (eval_prob(1.12 + h, 0.18) - eval_prob(1.12 - h, 0.18)) / (2.0 * h);
    let fd_pc = (eval_prob(1.12, 0.18 + h) - eval_prob(1.12, 0.18 - h)) / (2.0 * h);
    assert!(
        (rep_ad.target_reached_probability.d[0] - fd_ps).abs() < 1e-6,
        "d[0]={} fd_ps={fd_ps} diff={}",
        rep_ad.target_reached_probability.d[0],
        rep_ad.target_reached_probability.d[0] - fd_ps
    );
    assert!(
        (rep_ad.target_reached_probability.d[1] - fd_pc).abs() < 1e-6,
        "d[1]={} fd_pc={fd_pc} diff={}",
        rep_ad.target_reached_probability.d[1],
        rep_ad.target_reached_probability.d[1] - fd_pc
    );

    // Reverse-mode TapeVar adjoint matches Dual tangents.
    let guard = TapeScope::guard();
    let (s_tv, c_tv) = TapeScope::with_active(|t| (t.input(1.12), t.input(0.18)));
    let surf_tv =
        try_calibrate_fx_lsv_fokker_planck(&cfg, &FxHestonSlvParams::<TapeVar>::default()).unwrap();
    let rep_tv = try_price_fx_lsv_tarf_pde(
        &surf_tv,
        &FxExactTarfScheduleSpec {
            notional: TapeVar::from_f64(100_000.0),
            spot: s_tv,
            strike: TapeVar::from_f64(1.08),
            target_cap: c_tv,
            downside_leverage: TapeVar::from_f64(2.0),
            fixing_times: vec![0.25, 0.50, 0.75, 1.00],
            settlement_times: vec![0.25, 0.50, 0.75, 1.00],
            domestic_rate: TapeVar::from_f64(0.03),
            foreign_rate: TapeVar::from_f64(0.01),
            volatility: TapeVar::from_f64(0.20),
            knockout_barrier: None,
            redemption_style: TargetRedemptionStyle::ExactCap,
            smoothing_eps: 1e-8,
        },
    )
    .unwrap();
    let grad_p = TapeScope::gradient_from(rep_tv.target_reached_probability);
    assert!((grad_p.gradient(s_tv) - rep_ad.target_reached_probability.d[0]).abs() < 1e-10);
    assert!((grad_p.gradient(c_tv) - rep_ad.target_reached_probability.d[1]).abs() < 1e-10);
    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }

    // Dual2<1> on spec.spot matches report.delta and report.gamma directly.
    let surf_d2 =
        try_calibrate_fx_lsv_fokker_planck(&cfg, &FxHestonSlvParams::<Dual2<1>>::default())
            .unwrap();
    let rep_d2 = try_price_fx_lsv_tarf_pde(
        &surf_d2,
        &FxExactTarfScheduleSpec {
            notional: Dual2::<1>::from_value(100_000.0),
            spot: Dual2::variable(1.12, 0),
            strike: Dual2::from_value(1.08),
            target_cap: Dual2::from_value(0.18),
            downside_leverage: Dual2::from_value(2.0),
            fixing_times: vec![0.25, 0.50, 0.75, 1.00],
            settlement_times: vec![0.25, 0.50, 0.75, 1.00],
            domestic_rate: Dual2::from_value(0.03),
            foreign_rate: Dual2::from_value(0.01),
            volatility: Dual2::from_value(0.20),
            knockout_barrier: Some(Dual2::from_value(1.24)),
            redemption_style: TargetRedemptionStyle::ExactCap,
            smoothing_eps: 1e-8,
        },
    )
    .unwrap();
    assert!(rep_d2.npv.all_lanes_finite());
    assert!(rep_d2.delta.all_lanes_finite());
    assert!(rep_d2.gamma.all_lanes_finite());
    assert!(
        (rep_d2.npv.d1[0] - rep_d2.delta.val).abs() < 1e-8 * rep_d2.delta.val.abs().max(1.0),
        "Dual2 d1={} vs delta={}",
        rep_d2.npv.d1[0],
        rep_d2.delta.val
    );
    assert!(
        (rep_d2.npv.d2[0][0] - rep_d2.gamma.val).abs() < 1e-6 * rep_d2.gamma.val.abs().max(1.0),
        "Dual2 d2={} vs gamma={}",
        rep_d2.npv.d2[0][0],
        rep_d2.gamma.val
    );
}

#[test]
fn triangular_cross_smile_dual2_deep_otm_no_vega_underflow() {
    // Deep OTM short-dated strike (|d1| ~= 28.4) where vega^2 underflows in f64 on Dual2.
    let v_shared = Dual2::<1>::variable(0.10, 0);
    let spec = FxTriangularSmileSpec {
        spot_a_u: Dual2::from_value(1.0),
        spot_b_u: Dual2::from_value(1.0),
        volatility_a_u: v_shared,
        volatility_b_u: v_shared,
        correlation: Dual2::from_value(0.5),
        maturity: Dual2::from_value(1.0 / 365.0),
        discount_factor_u: Dual2::from_value(1.0),
        strikes: vec![Dual2::from_value(1.16)],
    };
    let rep = try_synthesize_fx_triangular_cross_smile(&spec).unwrap();
    let iv = rep.implied_volatilities[0];
    assert!(iv.all_lanes_finite());
    // For vol_a = vol_b = v and corr = 0.5: vol_cross = sqrt(v^2 + v^2 - v^2) = v.
    assert!((iv.val - 0.10).abs() < 1e-15);
    assert!((iv.d1[0] - 1.0).abs() < 1e-14);
    assert!(iv.d2[0][0].abs() < 1e-14);

    // Also verify independent (vol_a, vol_b) Dual2<2> Hessian at the same deep OTM strike.
    let va = Dual2::<2>::variable(0.12, 0);
    let vb = Dual2::<2>::variable(0.10, 1);
    let rho = Dual2::<2>::from_value(0.5);
    let expected = (va * va + vb * vb - Dual2::from_value(2.0) * rho * va * vb).sqrt();
    let spec2 = FxTriangularSmileSpec {
        spot_a_u: Dual2::from_value(1.0),
        spot_b_u: Dual2::from_value(1.0),
        volatility_a_u: va,
        volatility_b_u: vb,
        correlation: rho,
        maturity: Dual2::from_value(1.0 / 365.0),
        discount_factor_u: Dual2::from_value(1.0),
        strikes: vec![Dual2::from_value(1.16)],
    };
    let rep2 = try_synthesize_fx_triangular_cross_smile(&spec2).unwrap();
    let iv2 = rep2.implied_volatilities[0];
    assert!((iv2.val - expected.val).abs() < 1e-15);
    for i in 0..2 {
        assert!((iv2.d1[i] - expected.d1[i]).abs() < 1e-14);
        for j in 0..2 {
            assert!((iv2.d2[i][j] - expected.d2[i][j]).abs() < 1e-14);
        }
    }
}

fn surface_integrated_var_f64(surface: &CalibratedFxLsvSurface<f64>, tm: f64) -> f64 {
    let nx = surface.nx();
    let nv = surface.nv();
    let cells = nx * nv;
    let slice_vars: Vec<f64> = (0..surface.times.len())
        .map(|k| {
            let base = k * cells;
            let mut m = 0.0;
            let mut num = 0.0;
            for i in 0..nx {
                for (j, &v) in surface.variance_grid.iter().enumerate() {
                    let p = surface.density[base + i * nv + j];
                    let l = surface.leverage[base + i * nv + j];
                    m += p;
                    num += p * l * l * v;
                }
            }
            (num / m).max(0.0)
        })
        .collect();
    if tm <= 0.0 {
        return 0.0;
    }
    let mut w = 0.0;
    if surface.times[0] > 0.0 {
        w += slice_vars[0] * tm.min(surface.times[0]);
        if tm <= surface.times[0] {
            return w;
        }
    }
    for k in 0..(surface.times.len() - 1) {
        let t0 = surface.times[k];
        let t1 = surface.times[k + 1];
        if tm <= t0 {
            break;
        }
        if t1 <= t0 {
            continue;
        }
        if tm > t1 {
            w += 0.5 * (slice_vars[k] + slice_vars[k + 1]) * (t1 - t0);
        } else {
            let frac = (tm - t0) / (t1 - t0);
            let v_end = slice_vars[k] + (slice_vars[k + 1] - slice_vars[k]) * frac;
            w += 0.5 * (slice_vars[k] + v_end) * (tm - t0);
            return w;
        }
    }
    let t_last = *surface.times.last().unwrap();
    if tm > t_last {
        w += *slice_vars.last().unwrap() * (tm - t_last);
    }
    w
}

struct TarfMcSummary {
    npv: f64,
    npv_se: f64,
    acc: f64,
    acc_se: f64,
    reach: f64,
    reach_se: f64,
    ko: f64,
    ko_se: f64,
}

fn price_tarf_philox_mc(
    surface: &CalibratedFxLsvSurface<f64>,
    spec: &FxExactTarfScheduleSpec<f64>,
    n_pairs: usize,
    seed: u64,
) -> TarfMcSummary {
    let m_fix = spec.fixing_times.len();
    let mut step_mu = Vec::with_capacity(m_fix);
    let mut step_sig = Vec::with_capacity(m_fix);
    let mut dfs = Vec::with_capacity(m_fix);
    let mut prev_t = 0.0;
    let mut prev_w = 0.0;
    for (m, &tm) in spec.fixing_times.iter().enumerate() {
        let ts = spec.settlement_times.get(m).copied().unwrap_or(tm);
        let wm = surface_integrated_var_f64(surface, tm);
        let dw = (wm - prev_w).max(0.0);
        if wm > prev_w {
            prev_w = wm;
        }
        let dt = tm - prev_t;
        prev_t = tm;
        step_mu.push((spec.domestic_rate - spec.foreign_rate) * dt - 0.5 * dw);
        step_sig.push(dw.sqrt());
        dfs.push((-spec.domestic_rate * ts).exp());
    }

    let sim_one = |zs: &[f64], sign: f64| -> [f64; 4] {
        let mut s = spec.spot;
        let mut pv = 0.0;
        let mut acc = 0.0;
        let mut reach = 0.0;
        let mut ko = 0.0;
        for m in 0..m_fix {
            s *= (step_mu[m] + step_sig[m] * (sign * zs[m])).exp();
            if spec.knockout_barrier.is_some_and(|b| s >= b) {
                ko = spec.fixing_times[m];
                break;
            }
            if s < spec.strike {
                let loss = spec.downside_leverage * (spec.strike - s);
                pv -= dfs[m] * loss;
            } else {
                let g = s - spec.strike;
                let rem = spec.target_cap - acc;
                if g >= rem {
                    let coupon = match spec.redemption_style {
                        TargetRedemptionStyle::FullCoupon => g,
                        TargetRedemptionStyle::ExactCap => rem,
                        TargetRedemptionStyle::ZeroKnockout => 0.0,
                    };
                    pv += dfs[m] * coupon;
                    acc += coupon;
                    reach = 1.0;
                    ko = spec.fixing_times[m];
                    break;
                }
                pv += dfs[m] * g;
                acc += g;
            }
        }
        [spec.notional * pv, acc, reach, ko]
    };

    let rng = PhiloxRng::new(seed);
    let mut zs = vec![0.0; m_fix];
    let mut sum = [0.0; 4];
    let mut sum_sq = [0.0; 4];
    for path in 0..n_pairs {
        for (chunk_idx, chunk) in zs.chunks_mut(4).enumerate() {
            let draw = rng.normal4(path as u64, chunk_idx as u32);
            for (dst, &src) in chunk.iter_mut().zip(draw.iter()) {
                *dst = src;
            }
        }
        let p = sim_one(&zs, 1.0);
        let a = sim_one(&zs, -1.0);
        for c in 0..4 {
            let avg = 0.5 * (p[c] + a[c]);
            sum[c] += avg;
            sum_sq[c] += avg * avg;
        }
    }
    let nf = n_pairs as f64;
    let mean = [sum[0] / nf, sum[1] / nf, sum[2] / nf, sum[3] / nf];
    let se = core::array::from_fn::<f64, 4, _>(|c| {
        let var = ((sum_sq[c] / nf) - mean[c] * mean[c]).max(0.0);
        (var / nf).sqrt()
    });
    TarfMcSummary {
        npv: mean[0],
        npv_se: se[0],
        acc: mean[1],
        acc_se: se[1],
        reach: mean[2],
        reach_se: se[2],
        ko: mean[3],
        ko_se: se[3],
    }
}

#[test]
fn single_fixing_tarf_matches_exact_truncated_lognormal_and_obeys_no_arbitrage() {
    let flat_params = FxHestonSlvParams {
        spot: 1.0,
        variance: 0.04,
        kappa: 1.0,
        theta: 0.04,
        vol_of_vol: 0.0,
        rho: 0.0,
        domestic_rate: 0.0,
        foreign_rate: 0.0,
        maturity: 1.0,
        leverage: 1.0,
    };
    let surface = try_calibrate_fx_lsv_fokker_planck(
        &FxLsvFokkerPlanckConfig {
            nx: 11,
            nv: 7,
            nt: 4,
            ..Default::default()
        },
        &flat_params,
    )
    .unwrap();
    let w1 = surface_integrated_var_f64(&surface, 1.0);
    let sig = w1.sqrt();
    assert!((sig - 0.20).abs() < 1e-7, "flat LSV vol={sig}");

    // 1. ATM single-fixing TARF across all three redemption styles (no barrier).
    let base_atm = FxExactTarfScheduleSpec {
        notional: 1.0,
        spot: 1.0,
        strike: 1.0,
        target_cap: 0.10,
        downside_leverage: 1.0,
        fixing_times: vec![1.0],
        settlement_times: vec![1.0],
        domestic_rate: 0.0,
        foreign_rate: 0.0,
        volatility: 0.20,
        knockout_barrier: None,
        redemption_style: TargetRedemptionStyle::ExactCap,
        smoothing_eps: 1e-8,
    };
    let call_k = black76_price(1.0, 1.0, sig, 1.0, 1.0, true);
    let call_cap = black76_price(1.0, 1.10, sig, 1.0, 1.0, true);
    let p_cap_exact = norm_cdf(((1.0_f64 / 1.10).ln() - 0.5 * w1) / sig);

    let rep_exact = try_price_fx_lsv_tarf_pde(&surface, &base_atm).unwrap();
    let expected_exact_cap_npv = -black76_price(1.0, 1.10, 0.20, 1.0, 1.0, true);
    assert!(
        (rep_exact.npv - expected_exact_cap_npv).abs() < 1e-8,
        "ExactCap npv={} expected={expected_exact_cap_npv}",
        rep_exact.npv
    );
    assert!((rep_exact.expected_accumulated_profit - (call_k - call_cap)).abs() < 1e-12);
    assert!((rep_exact.target_reached_probability - p_cap_exact).abs() < 1e-12);
    assert!((rep_exact.expected_knockout_time - p_cap_exact).abs() < 1e-12);

    let rep_full = try_price_fx_lsv_tarf_pde(
        &surface,
        &FxExactTarfScheduleSpec {
            redemption_style: TargetRedemptionStyle::FullCoupon,
            ..base_atm.clone()
        },
    )
    .unwrap();
    assert!(
        rep_full.npv.abs() < 1e-12,
        "FullCoupon npv={}",
        rep_full.npv
    );
    assert!((rep_full.expected_accumulated_profit - call_k).abs() < 1e-12);
    assert!((rep_full.target_reached_probability - p_cap_exact).abs() < 1e-12);

    let rep_zero = try_price_fx_lsv_tarf_pde(
        &surface,
        &FxExactTarfScheduleSpec {
            redemption_style: TargetRedemptionStyle::ZeroKnockout,
            ..base_atm.clone()
        },
    )
    .unwrap();
    let expected_zero_npv = -call_cap - 0.10 * p_cap_exact;
    assert!(
        (rep_zero.npv - expected_zero_npv).abs() < 1e-12,
        "ZeroKnockout npv={} expected={expected_zero_npv}",
        rep_zero.npv
    );
    assert!(rep_zero.npv < rep_exact.npv && rep_exact.npv < rep_full.npv);

    // 2. Strict-dominance check: adding up-and-out barrier B > K strictly decreases NPV.
    let spec_uncapped = FxExactTarfScheduleSpec {
        spot: 0.95,
        strike: 1.00,
        target_cap: 100.0,
        knockout_barrier: None,
        ..base_atm.clone()
    };
    let rep_no_bar = try_price_fx_lsv_tarf_pde(&surface, &spec_uncapped).unwrap();
    assert!((rep_no_bar.npv - (-0.05)).abs() < 1e-12);

    let spec_with_bar = FxExactTarfScheduleSpec {
        knockout_barrier: Some(1.10),
        ..spec_uncapped.clone()
    };
    let rep_bar = try_price_fx_lsv_tarf_pde(&surface, &spec_with_bar).unwrap();
    let call_b = black76_price(0.95, 1.10, sig, 1.0, 1.0, true);
    let p_ge_b = norm_cdf(((0.95_f64 / 1.10).ln() - 0.5 * w1) / sig);
    let expected_drop = call_b + 0.10 * p_ge_b;
    assert!(rep_bar.npv < rep_no_bar.npv);
    assert!(
        ((rep_no_bar.npv - rep_bar.npv) - expected_drop).abs() < 1e-12,
        "drop={} expected={expected_drop}",
        rep_no_bar.npv - rep_bar.npv
    );
    assert!(rep_bar.target_reached_probability.abs() < 1e-15);
    assert!((rep_bar.expected_knockout_time - p_ge_b).abs() < 1e-12);

    // 3. Barrier above K + C and barrier below K across styles + Jet2 delta/gamma vs FD.
    for (bar, style) in [
        (Some(1.20), TargetRedemptionStyle::FullCoupon),
        (Some(1.20), TargetRedemptionStyle::ExactCap),
        (Some(1.20), TargetRedemptionStyle::ZeroKnockout),
        (Some(0.92), TargetRedemptionStyle::ExactCap),
    ] {
        let make_s = |s: f64| FxExactTarfScheduleSpec {
            spot: s,
            strike: 1.00,
            target_cap: 0.10,
            downside_leverage: 2.0,
            knockout_barrier: bar,
            redemption_style: style,
            ..base_atm.clone()
        };
        let s0 = 1.02;
        let h = 1e-4;
        let r0 = try_price_fx_lsv_tarf_pde(&surface, &make_s(s0)).unwrap();
        let ru = try_price_fx_lsv_tarf_pde(&surface, &make_s(s0 + h)).unwrap();
        let rd = try_price_fx_lsv_tarf_pde(&surface, &make_s(s0 - h)).unwrap();
        let fd_d = (ru.npv - rd.npv) / (2.0 * h);
        let fd_g = (ru.npv - 2.0 * r0.npv + rd.npv) / (h * h);
        assert!((r0.delta - fd_d).abs() < 1e-6 * fd_d.abs().max(1.0));
        assert!((r0.gamma - fd_g).abs() < 1e-4 * fd_g.abs().max(1.0));

        if bar == Some(0.92) {
            let put_b = black76_price(s0, 0.92, sig, 1.0, 1.0, false);
            let p_lt_b = norm_cdf(-((s0 / 0.92).ln() - 0.5 * w1) / sig);
            let expected_loss = 2.0 * (put_b + (1.00 - 0.92) * p_lt_b);
            assert!((r0.npv - (-expected_loss)).abs() < 1e-12);
            assert_eq!(r0.expected_accumulated_profit, 0.0);
            assert_eq!(r0.target_reached_probability, 0.0);
        }
    }

    // 4. Zero-variance surface falls back to spec.volatility (preserving AD vega).
    let mut zero_surf = surface.clone();
    zero_surf.leverage.fill(0.0);
    let rep_fb = try_price_fx_lsv_tarf_pde(&zero_surf, &base_atm).unwrap();
    assert!((rep_fb.npv - expected_exact_cap_npv).abs() < 1e-12);

    let zero_surf_d = CalibratedFxLsvSurface {
        times: zero_surf.times.clone(),
        x_grid: zero_surf.x_grid.clone(),
        variance_grid: zero_surf.variance_grid.clone(),
        density: zero_surf
            .density
            .iter()
            .map(|&v| Dual::<1>::from_value(v))
            .collect(),
        leverage: vec![Dual::from_value(0.0); zero_surf.leverage.len()],
        forward: zero_surf
            .forward
            .iter()
            .map(|&v| Dual::from_value(v))
            .collect(),
        params: FxHestonSlvParams::<Dual<1>>::default(),
    };
    let spec_fb_d = FxExactTarfScheduleSpec {
        notional: Dual::<1>::from_value(1.0),
        spot: Dual::from_value(1.0),
        strike: Dual::from_value(1.0),
        target_cap: Dual::from_value(0.10),
        downside_leverage: Dual::from_value(1.0),
        fixing_times: vec![1.0],
        settlement_times: vec![1.0],
        domestic_rate: Dual::from_value(0.0),
        foreign_rate: Dual::from_value(0.0),
        volatility: Dual::variable(0.20, 0),
        knockout_barrier: None,
        redemption_style: TargetRedemptionStyle::ExactCap,
        smoothing_eps: 1e-8,
    };
    let rep_fb_d = try_price_fx_lsv_tarf_pde(&zero_surf_d, &spec_fb_d).unwrap();
    let h = 1e-6;
    let fd_vega = (try_price_fx_lsv_tarf_pde(
        &zero_surf,
        &FxExactTarfScheduleSpec {
            volatility: 0.20 + h,
            ..base_atm.clone()
        },
    )
    .unwrap()
    .npv - try_price_fx_lsv_tarf_pde(
        &zero_surf,
        &FxExactTarfScheduleSpec {
            volatility: 0.20 - h,
            ..base_atm
        },
    )
    .unwrap()
    .npv)
        / (2.0 * h);
    assert!((rep_fb_d.npv.d[0] - fd_vega).abs() < 1e-7);
}

#[test]
fn multi_fixing_tarf_dp_matches_philox_mc_and_no_arbitrage_ordering() {
    let surface = try_calibrate_fx_lsv_fokker_planck(
        &FxLsvFokkerPlanckConfig {
            nx: 11,
            nv: 7,
            nt: 4,
            ..Default::default()
        },
        &FxHestonSlvParams {
            spot: 1.10,
            variance: 0.04,
            kappa: 1.2,
            theta: 0.05,
            vol_of_vol: 0.35,
            rho: -0.4,
            domestic_rate: 0.04,
            foreign_rate: 0.01,
            maturity: 1.0,
            leverage: 1.0,
        },
    )
    .unwrap();

    // 1. MC parity across all 3 redemption styles, with and without knockout barrier,
    //    delayed settlement, and 2x downside leverage.
    for barrier in [None, Some(1.24)] {
        let mut npvs = [0.0; 3];
        let mut accs = [0.0; 3];
        let mut reaches = [0.0; 3];
        let mut kos = [0.0; 3];
        for (idx, style) in [
            TargetRedemptionStyle::ZeroKnockout,
            TargetRedemptionStyle::ExactCap,
            TargetRedemptionStyle::FullCoupon,
        ]
        .into_iter()
        .enumerate()
        {
            let spec = FxExactTarfScheduleSpec {
                notional: 1.0,
                spot: 1.10,
                strike: 1.08,
                target_cap: 0.14,
                downside_leverage: 2.0,
                fixing_times: vec![0.25, 0.50, 0.75, 1.00],
                settlement_times: vec![0.27, 0.52, 0.77, 1.02],
                domestic_rate: 0.04,
                foreign_rate: 0.01,
                volatility: 0.20,
                knockout_barrier: barrier,
                redemption_style: style,
                smoothing_eps: 1e-8,
            };
            let dp = try_price_fx_lsv_tarf_pde(&surface, &spec).unwrap();
            let mc = price_tarf_philox_mc(&surface, &spec, 150_000, 100 + idx as u64);
            assert!(
                (dp.npv - mc.npv).abs() < 4.5 * mc.npv_se + 3e-4,
                "barrier={barrier:?} {style:?} npv dp={} mc={} se={}",
                dp.npv,
                mc.npv,
                mc.npv_se
            );
            assert!(
                (dp.expected_accumulated_profit - mc.acc).abs() < 4.5 * mc.acc_se + 3e-4,
                "barrier={barrier:?} {style:?} acc dp={} mc={} se={}",
                dp.expected_accumulated_profit,
                mc.acc,
                mc.acc_se
            );
            assert!(
                (dp.target_reached_probability - mc.reach).abs() < 4.5 * mc.reach_se + 3e-4,
                "barrier={barrier:?} {style:?} reach dp={} mc={} se={}",
                dp.target_reached_probability,
                mc.reach,
                mc.reach_se
            );
            assert!(
                (dp.expected_knockout_time - mc.ko).abs() < 4.5 * mc.ko_se + 3e-4,
                "barrier={barrier:?} {style:?} ko dp={} mc={} se={}",
                dp.expected_knockout_time,
                mc.ko,
                mc.ko_se
            );
            npvs[idx] = dp.npv;
            accs[idx] = dp.expected_accumulated_profit;
            reaches[idx] = dp.target_reached_probability;
            kos[idx] = dp.expected_knockout_time;
        }
        assert!(
            npvs[0] <= npvs[1] && npvs[1] <= npvs[2],
            "ordering: {npvs:?}"
        );
        assert!(
            accs[0] <= accs[1] && accs[1] <= accs[2],
            "acc ordering: {accs:?}"
        );
        assert!((reaches[0] - reaches[1]).abs() < 1e-12);
        assert!((reaches[1] - reaches[2]).abs() < 1e-12);
        assert!((kos[0] - kos[1]).abs() < 1e-12);
        assert!((kos[1] - kos[2]).abs() < 1e-12);
    }

    // 2. Multi-fixing up-and-out barrier dominance on 1x TARFs (uncapped and capped).
    for (spot, cap, bar) in [(0.95, 100.0, 1.12), (1.05, 0.25, 1.15)] {
        let base = FxExactTarfScheduleSpec {
            notional: 1.0,
            spot,
            strike: 1.00,
            target_cap: cap,
            downside_leverage: 1.0,
            fixing_times: vec![0.25, 0.50, 0.75, 1.00],
            settlement_times: vec![0.25, 0.50, 0.75, 1.00],
            domestic_rate: 0.02,
            foreign_rate: 0.0,
            volatility: 0.20,
            knockout_barrier: None,
            redemption_style: TargetRedemptionStyle::ExactCap,
            smoothing_eps: 1e-8,
        };
        let r_no_bar = try_price_fx_lsv_tarf_pde(&surface, &base).unwrap();
        let r_bar = try_price_fx_lsv_tarf_pde(
            &surface,
            &FxExactTarfScheduleSpec {
                knockout_barrier: Some(bar),
                ..base
            },
        )
        .unwrap();
        assert!(
            r_bar.npv < r_no_bar.npv,
            "multi-fixing barrier dominance violated: spot={spot} cap={cap} bar={bar} no_bar={} bar={}",
            r_no_bar.npv,
            r_bar.npv
        );
    }

    // 3. Edge cases: barrier below strike and zero target cap match MC.
    let spec_low_bar = FxExactTarfScheduleSpec {
        notional: 1.0,
        spot: 1.00,
        strike: 1.08,
        target_cap: 0.20,
        downside_leverage: 1.5,
        fixing_times: vec![0.25, 0.50, 0.75, 1.00],
        settlement_times: vec![0.25, 0.50, 0.75, 1.00],
        domestic_rate: 0.02,
        foreign_rate: 0.01,
        volatility: 0.20,
        knockout_barrier: Some(1.04),
        redemption_style: TargetRedemptionStyle::ExactCap,
        smoothing_eps: 1e-8,
    };
    let dp_lb = try_price_fx_lsv_tarf_pde(&surface, &spec_low_bar).unwrap();
    let mc_lb = price_tarf_philox_mc(&surface, &spec_low_bar, 100_000, 777);
    assert!((dp_lb.npv - mc_lb.npv).abs() < 4.5 * mc_lb.npv_se + 3e-4);
    assert!((dp_lb.expected_knockout_time - mc_lb.ko).abs() < 4.5 * mc_lb.ko_se + 3e-4);
    assert!(dp_lb.target_reached_probability.abs() < 1e-12);

    let spec_zero_cap = FxExactTarfScheduleSpec {
        target_cap: 0.0,
        knockout_barrier: None,
        redemption_style: TargetRedemptionStyle::FullCoupon,
        ..spec_low_bar
    };
    let dp_zc = try_price_fx_lsv_tarf_pde(&surface, &spec_zero_cap).unwrap();
    let mc_zc = price_tarf_philox_mc(&surface, &spec_zero_cap, 100_000, 888);
    assert!((dp_zc.npv - mc_zc.npv).abs() < 4.5 * mc_zc.npv_se + 3e-4);
    assert!((dp_zc.target_reached_probability - mc_zc.reach).abs() < 4.5 * mc_zc.reach_se + 3e-4);

    // 4. Multi-fixing with t_0 = 0.0 (deterministic first fixing + stochastic continuation)
    //    matches Philox MC and Jet2 delta/gamma match FD.
    let make_t0 = |s: f64| FxExactTarfScheduleSpec {
        notional: 1.0,
        spot: s,
        strike: 1.05,
        target_cap: 0.14,
        downside_leverage: 1.5,
        fixing_times: vec![0.0, 0.25, 0.50, 0.75],
        settlement_times: vec![0.0, 0.25, 0.50, 0.75],
        domestic_rate: 0.03,
        foreign_rate: 0.01,
        volatility: 0.20,
        knockout_barrier: Some(1.22),
        redemption_style: TargetRedemptionStyle::ExactCap,
        smoothing_eps: 1e-8,
    };
    let dp_t0 = try_price_fx_lsv_tarf_pde(&surface, &make_t0(1.09)).unwrap();
    let mc_t0 = price_tarf_philox_mc(&surface, &make_t0(1.09), 100_000, 999);
    assert!((dp_t0.npv - mc_t0.npv).abs() < 4.5 * mc_t0.npv_se + 3e-4);
    let h = 1e-4;
    let dp_t0_u = try_price_fx_lsv_tarf_pde(&surface, &make_t0(1.09 + h)).unwrap();
    let dp_t0_d = try_price_fx_lsv_tarf_pde(&surface, &make_t0(1.09 - h)).unwrap();
    let fd_d = (dp_t0_u.npv - dp_t0_d.npv) / (2.0 * h);
    let fd_g = (dp_t0_u.npv - 2.0 * dp_t0.npv + dp_t0_d.npv) / (h * h);
    assert!((dp_t0.delta - fd_d).abs() < 1e-5 * fd_d.abs().max(1.0));
    assert!((dp_t0.gamma - fd_g).abs() < 1e-3 * fd_g.abs().max(1.0));

    // 5. Completely deterministic zero-variance multi-fixing TARF.
    let mut zero_surf = surface.clone();
    zero_surf.leverage.fill(0.0);
    let spec_det = FxExactTarfScheduleSpec {
        notional: 1.0,
        spot: 1.10,
        strike: 1.00,
        target_cap: 0.25,
        downside_leverage: 1.0,
        fixing_times: vec![0.25, 0.50, 0.75, 1.00],
        settlement_times: vec![0.25, 0.50, 0.75, 1.00],
        domestic_rate: 0.0,
        foreign_rate: 0.0,
        volatility: 0.0,
        knockout_barrier: None,
        redemption_style: TargetRedemptionStyle::ExactCap,
        smoothing_eps: 1e-8,
    };
    let rep_det = try_price_fx_lsv_tarf_pde(&zero_surf, &spec_det).unwrap();
    // 0.10 + 0.10 + 0.05 (capped at t=0.75) = 0.25.
    assert!((rep_det.npv - 0.25).abs() < 1e-7, "det npv={}", rep_det.npv);
    assert!((rep_det.expected_knockout_time - 0.75).abs() < 1e-7);
    assert!((rep_det.target_reached_probability - 1.0).abs() < 1e-7);
}

#[test]
fn lsv_tarf_preserves_maturity_ad_lanes_for_dual_dual2_and_tape() {
    let cfg = FxLsvFokkerPlanckConfig {
        nx: 11,
        nv: 7,
        nt: 4,
        ..Default::default()
    };
    let make_slv_f64 = |mat: f64| FxHestonSlvParams {
        spot: 1.10,
        variance: 0.02,
        kappa: 1.5,
        theta: 0.09,
        vol_of_vol: 0.4,
        rho: -0.5,
        domestic_rate: 0.03,
        foreign_rate: 0.01,
        maturity: mat,
        leverage: 1.1,
    };
    let make_tarf_f64 = |fixings: Vec<f64>| FxExactTarfScheduleSpec {
        notional: 100_000.0,
        spot: 1.10,
        strike: 1.08,
        target_cap: 0.15,
        downside_leverage: 2.0,
        fixing_times: fixings.clone(),
        settlement_times: fixings,
        domestic_rate: 0.03,
        foreign_rate: 0.01,
        volatility: 0.20,
        knockout_barrier: None,
        redemption_style: TargetRedemptionStyle::ExactCap,
        smoothing_eps: 1e-8,
    };

    // Check both single fixing at surface knot t=0.50 and multi-fixing schedule.
    for fixings in [vec![0.50], vec![0.25, 0.50, 0.75, 1.00]] {
        let h = 1e-6;
        let eval_f64 = |mat: f64| {
            let s = try_calibrate_fx_lsv_fokker_planck(&cfg, &make_slv_f64(mat)).unwrap();
            try_price_fx_lsv_tarf_pde(&s, &make_tarf_f64(fixings.clone()))
                .unwrap()
                .npv
        };
        let fd = (eval_f64(1.0 + h) - eval_f64(1.0 - h)) / (2.0 * h);

        // Dual<1>
        let slv_d = FxHestonSlvParams {
            spot: Dual::<1>::from_value(1.10),
            variance: Dual::from_value(0.02),
            kappa: Dual::from_value(1.5),
            theta: Dual::from_value(0.09),
            vol_of_vol: Dual::from_value(0.4),
            rho: Dual::from_value(-0.5),
            domestic_rate: Dual::from_value(0.03),
            foreign_rate: Dual::from_value(0.01),
            maturity: Dual::variable(1.0, 0),
            leverage: Dual::from_value(1.1),
        };
        let tarf_d = FxExactTarfScheduleSpec {
            notional: Dual::<1>::from_value(100_000.0),
            spot: Dual::from_value(1.10),
            strike: Dual::from_value(1.08),
            target_cap: Dual::from_value(0.15),
            downside_leverage: Dual::from_value(2.0),
            fixing_times: fixings.clone(),
            settlement_times: fixings.clone(),
            domestic_rate: Dual::from_value(0.03),
            foreign_rate: Dual::from_value(0.01),
            volatility: Dual::from_value(0.20),
            knockout_barrier: None,
            redemption_style: TargetRedemptionStyle::ExactCap,
            smoothing_eps: 1e-8,
        };
        let surf_d = try_calibrate_fx_lsv_fokker_planck(&cfg, &slv_d).unwrap();
        let rep_d = try_price_fx_lsv_tarf_pde(&surf_d, &tarf_d).unwrap();
        assert_eq!(rep_d.npv.d[0].signum(), fd.signum());
        assert!(
            (rep_d.npv.d[0] - fd).abs() < 1e-5 * fd.abs().max(1.0),
            "fixings={fixings:?} Dual d(npv)/d(mat)={} fd={fd}",
            rep_d.npv.d[0]
        );

        // Dual2<1>
        let slv_d2 = FxHestonSlvParams {
            spot: Dual2::<1>::from_value(1.10),
            variance: Dual2::from_value(0.02),
            kappa: Dual2::from_value(1.5),
            theta: Dual2::from_value(0.09),
            vol_of_vol: Dual2::from_value(0.4),
            rho: Dual2::from_value(-0.5),
            domestic_rate: Dual2::from_value(0.03),
            foreign_rate: Dual2::from_value(0.01),
            maturity: Dual2::variable(1.0, 0),
            leverage: Dual2::from_value(1.1),
        };
        let tarf_d2 = FxExactTarfScheduleSpec {
            notional: Dual2::<1>::from_value(100_000.0),
            spot: Dual2::from_value(1.10),
            strike: Dual2::from_value(1.08),
            target_cap: Dual2::from_value(0.15),
            downside_leverage: Dual2::from_value(2.0),
            fixing_times: fixings.clone(),
            settlement_times: fixings.clone(),
            domestic_rate: Dual2::from_value(0.03),
            foreign_rate: Dual2::from_value(0.01),
            volatility: Dual2::from_value(0.20),
            knockout_barrier: None,
            redemption_style: TargetRedemptionStyle::ExactCap,
            smoothing_eps: 1e-8,
        };
        let surf_d2 = try_calibrate_fx_lsv_fokker_planck(&cfg, &slv_d2).unwrap();
        let rep_d2 = try_price_fx_lsv_tarf_pde(&surf_d2, &tarf_d2).unwrap();
        assert!(rep_d2.npv.all_lanes_finite());
        assert!(
            (rep_d2.npv.d1[0] - fd).abs() < 1e-5 * fd.abs().max(1.0),
            "fixings={fixings:?} Dual2 d1={} fd={fd}",
            rep_d2.npv.d1[0]
        );

        // TapeVar reverse-mode adjoint
        let guard = TapeScope::guard();
        let mat_tv = TapeScope::with_active(|t| t.input(1.0));
        let slv_tv = FxHestonSlvParams {
            spot: TapeVar::from_f64(1.10),
            variance: TapeVar::from_f64(0.02),
            kappa: TapeVar::from_f64(1.5),
            theta: TapeVar::from_f64(0.09),
            vol_of_vol: TapeVar::from_f64(0.4),
            rho: TapeVar::from_f64(-0.5),
            domestic_rate: TapeVar::from_f64(0.03),
            foreign_rate: TapeVar::from_f64(0.01),
            maturity: mat_tv,
            leverage: TapeVar::from_f64(1.1),
        };
        let tarf_tv = FxExactTarfScheduleSpec {
            notional: TapeVar::from_f64(100_000.0),
            spot: TapeVar::from_f64(1.10),
            strike: TapeVar::from_f64(1.08),
            target_cap: TapeVar::from_f64(0.15),
            downside_leverage: TapeVar::from_f64(2.0),
            fixing_times: fixings.clone(),
            settlement_times: fixings.clone(),
            domestic_rate: TapeVar::from_f64(0.03),
            foreign_rate: TapeVar::from_f64(0.01),
            volatility: TapeVar::from_f64(0.20),
            knockout_barrier: None,
            redemption_style: TargetRedemptionStyle::ExactCap,
            smoothing_eps: 1e-8,
        };
        let surf_tv = try_calibrate_fx_lsv_fokker_planck(&cfg, &slv_tv).unwrap();
        let rep_tv = try_price_fx_lsv_tarf_pde(&surf_tv, &tarf_tv).unwrap();
        let grad = TapeScope::gradient_from(rep_tv.npv).gradient(mat_tv);
        assert!(
            (grad - rep_d.npv.d[0]).abs() < 1e-8 * rep_d.npv.d[0].abs().max(1.0),
            "fixings={fixings:?} TapeVar grad={grad} Dual={}",
            rep_d.npv.d[0]
        );
        if let Some(mut tape) = guard.stop() {
            tape.clear();
        }
    }

    // Off-knot fixing time t=0.60 also matches Dual2 second derivative wrt maturity vs FD.
    let h2 = 1e-4;
    let eval_60 = |mat: f64| {
        let s = try_calibrate_fx_lsv_fokker_planck(&cfg, &make_slv_f64(mat)).unwrap();
        try_price_fx_lsv_tarf_pde(&s, &make_tarf_f64(vec![0.60]))
            .unwrap()
            .npv
    };
    let fd_d2 = (eval_60(1.0 + h2) - 2.0 * eval_60(1.0) + eval_60(1.0 - h2)) / (h2 * h2);
    let slv_d2 = FxHestonSlvParams {
        spot: Dual2::<1>::from_value(1.10),
        variance: Dual2::from_value(0.02),
        kappa: Dual2::from_value(1.5),
        theta: Dual2::from_value(0.09),
        vol_of_vol: Dual2::from_value(0.4),
        rho: Dual2::from_value(-0.5),
        domestic_rate: Dual2::from_value(0.03),
        foreign_rate: Dual2::from_value(0.01),
        maturity: Dual2::variable(1.0, 0),
        leverage: Dual2::from_value(1.1),
    };
    let surf_d2 = try_calibrate_fx_lsv_fokker_planck(&cfg, &slv_d2).unwrap();
    let rep_60 = try_price_fx_lsv_tarf_pde(
        &surf_d2,
        &FxExactTarfScheduleSpec {
            notional: Dual2::<1>::from_value(100_000.0),
            spot: Dual2::from_value(1.10),
            strike: Dual2::from_value(1.08),
            target_cap: Dual2::from_value(0.15),
            downside_leverage: Dual2::from_value(2.0),
            fixing_times: vec![0.60],
            settlement_times: vec![0.60],
            domestic_rate: Dual2::from_value(0.03),
            foreign_rate: Dual2::from_value(0.01),
            volatility: Dual2::from_value(0.20),
            knockout_barrier: None,
            redemption_style: TargetRedemptionStyle::ExactCap,
            smoothing_eps: 1e-8,
        },
    )
    .unwrap();
    assert!(
        (rep_60.npv.d2[0][0] - fd_d2).abs() < 1e-4 * fd_d2.abs().max(1.0),
        "Dual2 d2={} fd_d2={fd_d2}",
        rep_60.npv.d2[0][0]
    );
}

#[test]
fn triangular_cross_smile_tiny_and_zero_volatility_exact_price_and_vega() {
    let inv_sqrt_2pi = 1.0 / std::f64::consts::TAU.sqrt();
    let tiny_vol = 1e-13;
    let expected_call = tiny_vol * inv_sqrt_2pi;

    // Dual<1> at vol_a = 1e-13: exact ATM call and ATM vega.
    let spec_d = FxTriangularSmileSpec {
        spot_a_u: Dual::<1>::from_value(1.2),
        spot_b_u: Dual::from_value(1.2),
        volatility_a_u: Dual::variable(tiny_vol, 0),
        volatility_b_u: Dual::from_value(0.0),
        correlation: Dual::from_value(0.0),
        maturity: Dual::from_value(1.0),
        discount_factor_u: Dual::from_value(1.0),
        strikes: vec![Dual::from_value(1.0)],
    };
    let rep_d = try_synthesize_fx_triangular_cross_smile(&spec_d).unwrap();
    assert!((rep_d.effective_volatility.val - tiny_vol).abs() < 1e-27);
    assert!((rep_d.effective_volatility.d[0] - 1.0).abs() < 1e-14);
    assert!(
        (rep_d.call_prices[0].val - expected_call).abs() < 1e-12 * expected_call,
        "call={} expected={expected_call}",
        rep_d.call_prices[0].val
    );
    assert!(
        (rep_d.call_prices[0].d[0] - inv_sqrt_2pi).abs() < 1e-12,
        "vega={} expected={inv_sqrt_2pi}",
        rep_d.call_prices[0].d[0]
    );

    // Dual2<1> and TapeVar at vol_a = 1e-13 across ITM, ATM, and OTM strikes.
    let spec_d2 = FxTriangularSmileSpec {
        spot_a_u: Dual2::<1>::from_value(1.2),
        spot_b_u: Dual2::from_value(1.2),
        volatility_a_u: Dual2::variable(tiny_vol, 0),
        volatility_b_u: Dual2::from_value(0.0),
        correlation: Dual2::from_value(0.0),
        maturity: Dual2::from_value(1.0),
        discount_factor_u: Dual2::from_value(1.0),
        strikes: vec![
            Dual2::from_value(0.8),
            Dual2::from_value(1.0),
            Dual2::from_value(1.2),
        ],
    };
    let rep_d2 = try_synthesize_fx_triangular_cross_smile(&spec_d2).unwrap();
    assert!(rep_d2.call_prices.iter().all(|c| c.all_lanes_finite()));
    assert!((rep_d2.call_prices[0].val - 0.2).abs() < 1e-15);
    assert!((rep_d2.call_prices[1].val - expected_call).abs() < 1e-12 * expected_call);
    assert!((rep_d2.call_prices[1].d1[0] - inv_sqrt_2pi).abs() < 1e-12);
    assert_eq!(rep_d2.call_prices[2].val, 0.0);

    let guard = TapeScope::guard();
    let va_tv = TapeScope::with_active(|t| t.input(tiny_vol));
    let rep_tv = try_synthesize_fx_triangular_cross_smile(&FxTriangularSmileSpec {
        spot_a_u: TapeVar::from_f64(1.2),
        spot_b_u: TapeVar::from_f64(1.2),
        volatility_a_u: va_tv,
        volatility_b_u: TapeVar::from_f64(0.0),
        correlation: TapeVar::from_f64(0.0),
        maturity: TapeVar::from_f64(1.0),
        discount_factor_u: TapeVar::from_f64(1.0),
        strikes: vec![TapeVar::from_f64(1.0)],
    })
    .unwrap();
    let vega_tv = TapeScope::gradient_from(rep_tv.call_prices[0]).gradient(va_tv);
    assert!((vega_tv - inv_sqrt_2pi).abs() < 1e-12);
    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }

    // Zero volatility at ATM returns exact 0.0 call price and 0.0 implied volatility.
    let rep_zero = try_synthesize_fx_triangular_cross_smile(&FxTriangularSmileSpec {
        spot_a_u: 1.2,
        spot_b_u: 1.2,
        volatility_a_u: 0.0,
        volatility_b_u: 0.0,
        correlation: 0.0,
        maturity: 1.0,
        discount_factor_u: 1.0,
        strikes: vec![1.0],
    })
    .unwrap();
    assert_eq!(rep_zero.call_prices[0], 0.0);
    assert_eq!(rep_zero.implied_volatilities[0], 0.0);
    assert_eq!(rep_zero.parity_error, 0.0);

    // Ultra-tiny volatility below square-underflow scale retains exact call and AD vega.
    let sub_vol = 1e-200;
    let rep_sub = try_synthesize_fx_triangular_cross_smile(&FxTriangularSmileSpec {
        spot_a_u: Dual2::<1>::from_value(1.2),
        spot_b_u: Dual2::from_value(1.2),
        volatility_a_u: Dual2::variable(sub_vol, 0),
        volatility_b_u: Dual2::from_value(0.0),
        correlation: Dual2::from_value(0.0),
        maturity: Dual2::from_value(1.0),
        discount_factor_u: Dual2::from_value(1.0),
        strikes: vec![Dual2::from_value(1.0)],
    })
    .unwrap();
    assert!(rep_sub.call_prices[0].all_lanes_finite());
    assert!((rep_sub.call_prices[0].val - sub_vol * inv_sqrt_2pi).abs() < 1e-212);
    assert!((rep_sub.call_prices[0].d1[0] - inv_sqrt_2pi).abs() < 1e-12);
}

#[test]
fn tarf_at_the_target_uses_native_forward_to_strike_quotient() {
    let cfg = FxLsvFokkerPlanckConfig {
        nx: 11,
        nv: 7,
        nt: 4,
        ..Default::default()
    };
    let mut surface =
        try_calibrate_fx_lsv_fokker_planck(&cfg, &FxHestonSlvParams::<f64>::default()).unwrap();
    surface.leverage.fill(0.);
    // 49 * (1 / 49) is just below one. At low volatility this skews the digital.
    let spec = FxExactTarfScheduleSpec {
        spot: 49.,
        strike: 48.,
        target_cap: 1.,
        volatility: 2e-12,
        ..Default::default()
    };
    let out = try_price_fx_lsv_tarf_pde(&surface, &spec).unwrap();
    assert_eq!(
        out.target_reached_probability,
        norm_cdf(-0.5 * spec.volatility)
    );
}

#[test]
fn one_smoothed_fixing_retains_the_zero_target_sensitivity() {
    type D = Dual<1>;
    let cfg = FxLsvFokkerPlanckConfig {
        nx: 11,
        nv: 7,
        nt: 4,
        ..Default::default()
    };
    let surface =
        try_calibrate_fx_lsv_fokker_planck(&cfg, &FxHestonSlvParams::<D>::default()).unwrap();
    let spec = FxExactTarfScheduleSpec {
        spot: D::from_value(0.875),
        target_cap: D::variable(0., 0),
        fixing_times: vec![0.],
        smoothing_eps: 0.125,
        ..Default::default()
    };
    let out = try_price_fx_lsv_tarf_pde(&surface, &spec).unwrap();
    // At the transition midpoint the C2 weight is 1/2 with slope 15/(16 eps).
    assert_eq!(out.target_reached_probability.val, 0.5);
    assert_eq!(
        out.target_reached_probability.d[0],
        -15. / (16. * spec.smoothing_eps)
    );
    assert_eq!(out.expected_accumulated_profit.d[0], 0.5);
}

#[test]
fn deterministic_lsv_tarf_compares_cumulative_gains_in_cash_units() {
    let cfg = FxLsvFokkerPlanckConfig {
        nx: 11,
        nv: 7,
        nt: 4,
        ..Default::default()
    };
    let mut surface =
        try_calibrate_fx_lsv_fokker_planck(&cfg, &FxHestonSlvParams::<f64>::default()).unwrap();
    surface.leverage.fill(0.);
    for (style, target_cash) in [
        (TargetRedemptionStyle::ExactCap, 1.),
        (TargetRedemptionStyle::FullCoupon, 1.),
        (TargetRedemptionStyle::ZeroKnockout, 0.9),
    ] {
        let s = FxExactTarfScheduleSpec {
            spot: 0.2,
            strike: 0.1,
            volatility: 0.,
            target_cap: 1.,
            fixing_times: (1..=11).map(|i| f64::from(i) / 12.).collect(),
            settlement_times: vec![],
            redemption_style: style,
            smoothing_eps: 0.,
            ..Default::default()
        };
        let out = try_price_fx_lsv_tarf_pde(&surface, &s).unwrap();
        assert_eq!(out.expected_knockout_time, 10. / 12.);
        assert!((out.npv - target_cash).abs() < 1e-14);
        assert_eq!(out.target_reached_probability, 1.);
        let target = 3. * 0.1_f64;
        for (target_cap, time) in [
            (target.next_down(), 3.),
            (target, 3.),
            (target.next_up(), 4.),
        ] {
            let short = FxExactTarfScheduleSpec {
                target_cap,
                ..s.clone()
            };
            let out = try_price_fx_lsv_tarf_pde(&surface, &short).unwrap();
            assert_eq!(out.expected_knockout_time, time / 12.);
        }
        let mut prefix = s.clone();
        prefix.fixing_times[..10].fill(0.);
        prefix.volatility = 0.2;
        let out = try_price_fx_lsv_tarf_pde(&surface, &prefix).unwrap();
        assert_eq!(out.expected_knockout_time, 0.);
        assert_eq!(out.target_reached_probability, 1.);
        assert!((out.npv - target_cash).abs() < 1e-14);
        assert_eq!(
            out.delta,
            match style {
                TargetRedemptionStyle::ExactCap => 0.,
                TargetRedemptionStyle::FullCoupon => 10.,
                TargetRedemptionStyle::ZeroKnockout => 9.,
            }
        );
        // Adding a one-ulp miss to the strike would round the threshold onto spot.
        let just_short = FxExactTarfScheduleSpec {
            spot: 1.125,
            strike: 1.,
            target_cap: 0.125_f64.next_up(),
            fixing_times: vec![0.5],
            ..s
        };
        let out = try_price_fx_lsv_tarf_pde(&surface, &just_short).unwrap();
        assert_eq!(out.target_reached_probability, 0.);
        assert_eq!(out.npv, 0.125);
    }
}

#[test]
fn tarf_zero_variance_and_t0_exact_barrier_and_cap_knockouts() {
    let cfg = FxLsvFokkerPlanckConfig {
        nx: 11,
        nv: 7,
        nt: 4,
        ..Default::default()
    };
    let surface = try_calibrate_fx_lsv_fokker_planck(
        &cfg,
        &FxHestonSlvParams {
            spot: 1.20,
            variance: 0.04,
            kappa: 1.2,
            theta: 0.05,
            vol_of_vol: 0.35,
            rho: -0.4,
            domestic_rate: 0.05,
            foreign_rate: -0.01,
            maturity: 1.0,
            leverage: 1.0,
        },
    )
    .unwrap();

    // 1. t_0 = 0 with B == S0 (both 1-fixing and 5-fixing) knocks out completely.
    for eps in [0.0, 1e-8] {
        for style in [
            TargetRedemptionStyle::FullCoupon,
            TargetRedemptionStyle::ExactCap,
            TargetRedemptionStyle::ZeroKnockout,
        ] {
            let spec_1 = FxExactTarfScheduleSpec {
                notional: 1.0,
                spot: 1.10,
                strike: 1.00,
                target_cap: 0.25,
                downside_leverage: 2.0,
                fixing_times: vec![0.0],
                settlement_times: vec![0.0],
                domestic_rate: 0.05,
                foreign_rate: -0.01,
                volatility: 0.20,
                knockout_barrier: Some(1.10),
                redemption_style: style,
                smoothing_eps: eps,
            };
            let r1 = try_price_fx_lsv_tarf_pde(&surface, &spec_1).unwrap();
            assert_eq!(r1.npv, 0.0, "1-fix B==S0 eps={eps} {style:?}");
            assert_eq!(r1.expected_accumulated_profit, 0.0);
            assert_eq!(r1.target_reached_probability, 0.0);
            assert_eq!(r1.expected_knockout_time, 0.0);

            let spec_5 = FxExactTarfScheduleSpec {
                notional: 1.0,
                spot: 1.20,
                strike: 1.00,
                target_cap: 0.25,
                downside_leverage: 2.0,
                fixing_times: vec![0.0, 0.25, 0.50, 0.75, 1.00],
                settlement_times: vec![0.0, 0.25, 0.50, 0.75, 1.00],
                domestic_rate: 0.05,
                foreign_rate: -0.01,
                volatility: 0.20,
                knockout_barrier: Some(1.20),
                redemption_style: style,
                smoothing_eps: eps,
            };
            let r5 = try_price_fx_lsv_tarf_pde(&surface, &spec_5).unwrap();
            assert_eq!(r5.npv, 0.0, "5-fix B==S0 eps={eps} {style:?}");
            assert_eq!(r5.expected_accumulated_profit, 0.0);
            assert_eq!(r5.target_reached_probability, 0.0);
            assert_eq!(r5.expected_knockout_time, 0.0);
            assert_eq!(r5.delta, 0.0);
            assert_eq!(r5.gamma, 0.0);
        }
    }

    // 2. t_0 = 0 with C == 0 at S0 == K redeems immediately at t_0 = 0.
    for eps in [0.0, 1e-8] {
        for style in [
            TargetRedemptionStyle::FullCoupon,
            TargetRedemptionStyle::ExactCap,
            TargetRedemptionStyle::ZeroKnockout,
        ] {
            let spec_zc = FxExactTarfScheduleSpec {
                notional: 1.0,
                spot: 1.00,
                strike: 1.00,
                target_cap: 0.0,
                downside_leverage: 2.0,
                fixing_times: vec![0.0, 0.25, 0.50, 0.75, 1.00],
                settlement_times: vec![0.0, 0.25, 0.50, 0.75, 1.00],
                domestic_rate: 0.05,
                foreign_rate: -0.01,
                volatility: 0.20,
                knockout_barrier: None,
                redemption_style: style,
                smoothing_eps: eps,
            };
            let r = try_price_fx_lsv_tarf_pde(&surface, &spec_zc).unwrap();
            assert_eq!(
                r.target_reached_probability, 1.0,
                "C==0 S0==K eps={eps} {style:?} reach={}",
                r.target_reached_probability
            );
            assert_eq!(r.expected_knockout_time, 0.0);
            if eps == 0.0 {
                assert_eq!(r.npv, 0.0, "exact C==0 S0==K {style:?}");
                assert_eq!(r.expected_accumulated_profit, 0.0);
            } else {
                assert!(
                    r.npv.abs() <= 2.0 * eps,
                    "smoothed C==0 S0==K {style:?} npv={}",
                    r.npv
                );
            }
        }
    }

    // 3. Zero-variance 4-fixing exact cap hit (0.10 + 0.10 = 0.20 at t = 0.50).
    let mut zero_surf = surface.clone();
    zero_surf.leverage.fill(0.0);
    for eps in [0.0, 1e-8] {
        let make = |style| FxExactTarfScheduleSpec {
            notional: 1.0,
            spot: 1.10,
            strike: 1.00,
            target_cap: 0.20,
            downside_leverage: 1.0,
            fixing_times: vec![0.25, 0.50, 0.75, 1.00],
            settlement_times: vec![0.25, 0.50, 0.75, 1.00],
            domestic_rate: 0.0,
            foreign_rate: 0.0,
            volatility: 0.0,
            knockout_barrier: None,
            redemption_style: style,
            smoothing_eps: eps,
        };
        let r_zk =
            try_price_fx_lsv_tarf_pde(&zero_surf, &make(TargetRedemptionStyle::ZeroKnockout))
                .unwrap();
        let r_ec =
            try_price_fx_lsv_tarf_pde(&zero_surf, &make(TargetRedemptionStyle::ExactCap)).unwrap();
        let r_fc = try_price_fx_lsv_tarf_pde(&zero_surf, &make(TargetRedemptionStyle::FullCoupon))
            .unwrap();
        assert!((r_zk.npv - 0.10).abs() < 1e-12, "eps={eps} zk={}", r_zk.npv);
        assert!(
            (r_ec.npv - 0.20).abs() < if eps == 0.0 { 1e-12 } else { 1e-8 },
            "eps={eps} ec={}",
            r_ec.npv
        );
        assert!((r_fc.npv - 0.20).abs() < 1e-12, "eps={eps} fc={}", r_fc.npv);
        for r in [&r_zk, &r_ec, &r_fc] {
            assert!((r.target_reached_probability - 1.0).abs() < 1e-12);
            assert!(
                (r.expected_knockout_time - 0.50).abs() < 1e-12,
                "eps={eps} ko={}",
                r.expected_knockout_time
            );
        }
    }
}

#[test]
fn tarf_clustered_schedules_bounds_and_flat_late_variance_matches_mc() {
    let surface = try_calibrate_fx_lsv_fokker_planck(
        &FxLsvFokkerPlanckConfig {
            nx: 11,
            nv: 7,
            nt: 8,
            ..Default::default()
        },
        &FxHestonSlvParams {
            spot: 1.08,
            variance: 0.04,
            kappa: 1.2,
            theta: 0.05,
            vol_of_vol: 0.35,
            rho: -0.4,
            domestic_rate: 0.04,
            foreign_rate: 0.01,
            maturity: 1.0,
            leverage: 1.0,
        },
    )
    .unwrap();

    // 1. Clustered t_0 = 0 schedules stay strictly inside [0, 1] and [0, T_max].
    let clustered_cases = [
        (0.96, 0.02, Some(1.12), vec![0.0, 1e-5, 1.0]),
        (1.20, 0.25, None, vec![0.0, 1e-5, 1.0]),
        (1.21, 0.25, None, vec![0.0, 1e-4, 0.5, 1.0]),
        (1.12, 0.14, Some(1.22), vec![0.25, 0.25 + 1e-5, 1.0]),
    ];
    for (spot, cap, bar, fixings) in clustered_cases {
        let t_max = *fixings.last().unwrap();
        let spec = FxExactTarfScheduleSpec {
            notional: 1.0,
            spot,
            strike: 1.05,
            target_cap: cap,
            downside_leverage: 2.0,
            fixing_times: fixings.clone(),
            settlement_times: fixings,
            domestic_rate: 0.05,
            foreign_rate: -0.01,
            volatility: 0.20,
            knockout_barrier: bar,
            redemption_style: TargetRedemptionStyle::ExactCap,
            smoothing_eps: 1e-8,
        };
        let dp = try_price_fx_lsv_tarf_pde(&surface, &spec).unwrap();
        assert!(
            (0.0..=1.0).contains(&dp.target_reached_probability),
            "spot={spot} cap={cap} bar={bar:?} reach={}",
            dp.target_reached_probability
        );
        assert!(
            (0.0..=t_max).contains(&dp.expected_knockout_time),
            "spot={spot} cap={cap} bar={bar:?} ko={}",
            dp.expected_knockout_time
        );
        let mc = price_tarf_philox_mc(&surface, &spec, 100_000, 4242);
        assert!(
            (dp.target_reached_probability - mc.reach).abs() < 4.0 * mc.reach_se + 2e-4,
            "spot={spot} reach dp={} mc={} se={}",
            dp.target_reached_probability,
            mc.reach,
            mc.reach_se
        );
        assert!(
            (dp.expected_knockout_time - mc.ko).abs() < 4.0 * mc.ko_se + 2e-4,
            "spot={spot} ko dp={} mc={} se={}",
            dp.expected_knockout_time,
            mc.ko,
            mc.ko_se
        );
    }

    // 2. Flat late variance slices (leverage = 0 on t >= 0.50) match 500k-path Philox MC within 3 SEs.
    let mut flat_late = surface.clone();
    let cells = flat_late.nx() * flat_late.nv();
    for (k, &tk) in flat_late.times.iter().enumerate() {
        if tk >= 0.50 - 1e-12 {
            flat_late.leverage[(k * cells)..((k + 1) * cells)].fill(0.0);
        }
    }
    for (s_idx, style) in [
        TargetRedemptionStyle::ExactCap,
        TargetRedemptionStyle::FullCoupon,
        TargetRedemptionStyle::ZeroKnockout,
    ]
    .into_iter()
    .enumerate()
    {
        let spec = FxExactTarfScheduleSpec {
            notional: 1.0,
            spot: 1.08,
            strike: 1.05,
            target_cap: 0.14,
            downside_leverage: 1.5,
            fixing_times: vec![0.25, 0.50, 0.75, 1.00],
            settlement_times: vec![0.25, 0.50, 0.75, 1.00],
            domestic_rate: 0.04,
            foreign_rate: 0.01,
            volatility: 0.20,
            knockout_barrier: Some(1.22),
            redemption_style: style,
            smoothing_eps: 1e-8,
        };
        let dp = try_price_fx_lsv_tarf_pde(&flat_late, &spec).unwrap();
        let mc = price_tarf_philox_mc(&flat_late, &spec, 250_000, 9000 + s_idx as u64);
        assert!(
            (dp.npv - mc.npv).abs() < 3.0 * mc.npv_se,
            "flat-late {style:?} npv dp={} mc={} se={}",
            dp.npv,
            mc.npv,
            mc.npv_se
        );
        assert!(
            (dp.target_reached_probability - mc.reach).abs() < 3.0 * mc.reach_se,
            "flat-late {style:?} reach dp={} mc={} se={}",
            dp.target_reached_probability,
            mc.reach,
            mc.reach_se
        );
        assert!(
            (dp.expected_knockout_time - mc.ko).abs() < 3.0 * mc.ko_se,
            "flat-late {style:?} ko dp={} mc={} se={}",
            dp.expected_knockout_time,
            mc.ko,
            mc.ko_se
        );
        // Verify Jet2 delta/gamma match FD on folded zero-variance tail.
        let h = 1e-4;
        let ru = try_price_fx_lsv_tarf_pde(
            &flat_late,
            &FxExactTarfScheduleSpec {
                spot: spec.spot + h,
                ..spec.clone()
            },
        )
        .unwrap();
        let rd = try_price_fx_lsv_tarf_pde(
            &flat_late,
            &FxExactTarfScheduleSpec {
                spot: spec.spot - h,
                ..spec
            },
        )
        .unwrap();
        let fd_d = (ru.npv - rd.npv) / (2.0 * h);
        let fd_g = (ru.npv - 2.0 * dp.npv + rd.npv) / (h * h);
        assert!(
            (dp.delta - fd_d).abs() < 1e-5 * fd_d.abs().max(1.0),
            "flat-late {style:?} delta={} fd={fd_d}",
            dp.delta
        );
        assert!(
            (dp.gamma - fd_g).abs() < 1e-3 * fd_g.abs().max(1.0),
            "flat-late {style:?} gamma={} fd={fd_g}",
            dp.gamma
        );
    }
}

#[test]
fn triangular_cross_smile_ultra_tiny_both_active_dual2_and_subnormal_dual() {
    // 1. Dual2<2> at va = 1e-200, vb = 0.0, rho = 0.0 -> exact grad [1, 0], Hess [[0, 0], [0, 1e200]].
    let rep_a = try_synthesize_fx_triangular_cross_smile(&FxTriangularSmileSpec {
        spot_a_u: Dual2::<2>::from_value(1.2),
        spot_b_u: Dual2::from_value(1.2),
        volatility_a_u: Dual2::variable(1e-200, 0),
        volatility_b_u: Dual2::variable(0.0, 1),
        correlation: Dual2::from_value(0.0),
        maturity: Dual2::from_value(1.0),
        discount_factor_u: Dual2::from_value(1.0),
        strikes: vec![Dual2::from_value(1.0)],
    })
    .unwrap();
    let v_a = rep_a.effective_volatility;
    assert!(v_a.all_lanes_finite());
    assert!(rep_a.call_prices[0].all_lanes_finite());
    assert!((v_a.val - 1e-200).abs() <= 1e-215);
    assert!((v_a.d1[0] - 1.0).abs() < 1e-15);
    assert!(v_a.d1[1].abs() < 1e-15);
    assert!(v_a.d2[0][0].abs() < 1e-15);
    assert!(v_a.d2[0][1].abs() < 1e-15);
    assert!(v_a.d2[1][0].abs() < 1e-15);
    assert!(
        ((v_a.d2[1][1] - 1e200) / 1e200).abs() < 1e-14,
        "d2[1][1]={}",
        v_a.d2[1][1]
    );

    // 2. Dual2<2> at va = vb = 1e-200, rho = 0.5 -> grad [0.5, 0.5], Hess [[0.75e200, -0.75e200], ...].
    let rep_b = try_synthesize_fx_triangular_cross_smile(&FxTriangularSmileSpec {
        spot_a_u: Dual2::<2>::from_value(1.2),
        spot_b_u: Dual2::from_value(1.2),
        volatility_a_u: Dual2::variable(1e-200, 0),
        volatility_b_u: Dual2::variable(1e-200, 1),
        correlation: Dual2::from_value(0.5),
        maturity: Dual2::from_value(1.0),
        discount_factor_u: Dual2::from_value(1.0),
        strikes: vec![Dual2::from_value(1.0)],
    })
    .unwrap();
    let v_b = rep_b.effective_volatility;
    assert!(v_b.all_lanes_finite());
    assert!(rep_b.call_prices[0].all_lanes_finite());
    assert!((v_b.val - 1e-200).abs() <= 1e-215);
    assert!((v_b.d1[0] - 0.5).abs() < 1e-14);
    assert!((v_b.d1[1] - 0.5).abs() < 1e-14);
    assert!(((v_b.d2[0][0] - 0.75e200) / 0.75e200).abs() < 1e-14);
    assert!(((v_b.d2[0][1] + 0.75e200) / 0.75e200).abs() < 1e-14);
    assert!(((v_b.d2[1][0] + 0.75e200) / 0.75e200).abs() < 1e-14);
    assert!(((v_b.d2[1][1] - 0.75e200) / 0.75e200).abs() < 1e-14);

    // 3. Subnormal Dual<2> at va = vb = 1e-310, rho = 0.5 -> grad [0.5, 0.5].
    let rep_c = try_synthesize_fx_triangular_cross_smile(&FxTriangularSmileSpec {
        spot_a_u: Dual::<2>::from_value(1.2),
        spot_b_u: Dual::from_value(1.2),
        volatility_a_u: Dual::variable(1e-310, 0),
        volatility_b_u: Dual::variable(1e-310, 1),
        correlation: Dual::from_value(0.5),
        maturity: Dual::from_value(1.0),
        discount_factor_u: Dual::from_value(1.0),
        strikes: vec![Dual::from_value(1.0)],
    })
    .unwrap();
    let v_c = rep_c.effective_volatility;
    assert!(v_c.all_lanes_finite());
    assert!(rep_c.call_prices[0].all_lanes_finite());
    assert!((v_c.val - 1e-310).abs() <= 1e-322);
    assert!((v_c.d[0] - 0.5).abs() < 1e-14);
    assert!((v_c.d[1] - 0.5).abs() < 1e-14);

    // 4. Subnormal TapeVar at va = vb = 1e-310, rho = 0.5 -> reverse gradient [0.5, 0.5].
    let guard = TapeScope::guard();
    let (va_tv, vb_tv) = TapeScope::with_active(|t| (t.input(1e-310), t.input(1e-310)));
    let rep_tv = try_synthesize_fx_triangular_cross_smile(&FxTriangularSmileSpec {
        spot_a_u: TapeVar::from_f64(1.2),
        spot_b_u: TapeVar::from_f64(1.2),
        volatility_a_u: va_tv,
        volatility_b_u: vb_tv,
        correlation: TapeVar::from_f64(0.5),
        maturity: TapeVar::from_f64(1.0),
        discount_factor_u: TapeVar::from_f64(1.0),
        strikes: vec![TapeVar::from_f64(1.0)],
    })
    .unwrap();
    let grad_tv = TapeScope::gradient_from(rep_tv.effective_volatility);
    assert!((grad_tv.gradient(va_tv) - 0.5).abs() < 1e-14);
    assert!((grad_tv.gradient(vb_tv) - 0.5).abs() < 1e-14);
    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }

    // 5. Full 3-variable Dual2<3> Hessian wrt (va, vb, rho) matches direct sqrt formula.
    let va = Dual2::<3>::variable(0.22, 0);
    let vb = Dual2::variable(0.17, 1);
    let rho = Dual2::variable(0.35, 2);
    let expected = (va * va + vb * vb - Dual2::from_value(2.0) * rho * va * vb).sqrt();
    let rep_3 = try_synthesize_fx_triangular_cross_smile(&FxTriangularSmileSpec {
        spot_a_u: Dual2::from_value(1.2),
        spot_b_u: Dual2::from_value(1.1),
        volatility_a_u: va,
        volatility_b_u: vb,
        correlation: rho,
        maturity: Dual2::from_value(1.0),
        discount_factor_u: Dual2::from_value(0.98),
        strikes: vec![Dual2::from_value(1.05)],
    })
    .unwrap();
    let v_3 = rep_3.effective_volatility;
    assert!((v_3.val - expected.val).abs() < 1e-15);
    for i in 0..3 {
        assert!((v_3.d1[i] - expected.d1[i]).abs() < 1e-14);
        for j in 0..3 {
            assert!((v_3.d2[i][j] - expected.d2[i][j]).abs() < 1e-13);
        }
    }
}

#[test]
fn tarf_multi_fixing_smooth_spot_perturbation_matches_jet2_delta() {
    let surface = try_calibrate_fx_lsv_fokker_planck(
        &FxLsvFokkerPlanckConfig::default(),
        &FxHestonSlvParams::<f64>::default(),
    )
    .unwrap();
    let make = |spot: f64| FxExactTarfScheduleSpec {
        notional: 1e5,
        spot,
        strike: 1.05,
        target_cap: 0.14,
        downside_leverage: 2.0,
        fixing_times: vec![0.25, 0.50, 0.75, 1.00],
        settlement_times: vec![0.25, 0.50, 0.75, 1.00],
        domestic_rate: 0.02,
        foreign_rate: 0.01,
        volatility: 0.20,
        knockout_barrier: Some(1.22),
        redemption_style: TargetRedemptionStyle::ZeroKnockout,
        smoothing_eps: 1e-8,
    };
    let h = 1e-7;
    // Check both the exact 1.0500000 -> 1.0500001 perturbation and a dense sweep crossing
    // multiple lattice-shift boundaries to verify smooth Jet2 delta parity everywhere.
    let mut probe_spots = vec![1.0500000];
    for i in 0..=40 {
        probe_spots.push(1.02 + 0.0015 * i as f64);
    }
    for s in probe_spots {
        let r0 = try_price_fx_lsv_tarf_pde(&surface, &make(s)).unwrap();
        let r1 = try_price_fx_lsv_tarf_pde(&surface, &make(s + h)).unwrap();
        let fd_secant = (r1.npv - r0.npv) / h;
        let avg_delta = 0.5 * (r0.delta + r1.delta);
        assert!(
            (fd_secant - avg_delta).abs() < 1e-5 * avg_delta.abs().max(1.0),
            "spot={s}: 1e-7 FD secant={fd_secant} vs Jet2 delta={avg_delta} (r0.npv={}, r1.npv={})",
            r0.npv,
            r1.npv
        );
    }
}

#[test]
fn triangular_cross_smile_infinite_vol_limit_across_ad_types() {
    let strikes = [0.8_f64, 1.0, 1.5];
    let cases = [
        (1e200_f64, 1.0_f64),
        (1.5e154, 1.0),
        (1.8e154, 1.0),
        (1e200, 1e300),
    ];

    for (v, mat) in cases {
        // f64
        let rep_f = try_synthesize_fx_triangular_cross_smile(&FxTriangularSmileSpec {
            spot_a_u: 1.2,
            spot_b_u: 1.2,
            volatility_a_u: v,
            volatility_b_u: v,
            correlation: 0.5,
            maturity: mat,
            discount_factor_u: 0.95,
            strikes: strikes.to_vec(),
        })
        .unwrap();
        assert_eq!(rep_f.call_prices.len(), 3);
        for &c in &rep_f.call_prices {
            assert!((c - 0.95).abs() < 1e-15, "f64 v={v} mat={mat} call={c}");
        }
        assert_eq!(rep_f.parity_error, 0.0);

        // Dual<3> with active (va, vb, rho)
        let rep_d = try_synthesize_fx_triangular_cross_smile(&FxTriangularSmileSpec {
            spot_a_u: Dual::<3>::from_value(1.2),
            spot_b_u: Dual::from_value(1.2),
            volatility_a_u: Dual::variable(v, 0),
            volatility_b_u: Dual::variable(v, 1),
            correlation: Dual::variable(0.5, 2),
            maturity: Dual::from_value(mat),
            discount_factor_u: Dual::from_value(0.95),
            strikes: strikes.iter().map(|&k| Dual::from_value(k)).collect(),
        })
        .unwrap();
        assert!(rep_d.effective_volatility.all_lanes_finite());
        for &c in &rep_d.call_prices {
            assert!(c.all_lanes_finite());
            assert!((c.val - 0.95).abs() < 1e-15, "Dual v={v} call={}", c.val);
            assert!(c.d.iter().all(|&di| di == 0.0));
        }

        // Dual2<3> with active (va, vb, rho)
        let rep_d2 = try_synthesize_fx_triangular_cross_smile(&FxTriangularSmileSpec {
            spot_a_u: Dual2::<3>::from_value(1.2),
            spot_b_u: Dual2::from_value(1.2),
            volatility_a_u: Dual2::variable(v, 0),
            volatility_b_u: Dual2::variable(v, 1),
            correlation: Dual2::variable(0.5, 2),
            maturity: Dual2::from_value(mat),
            discount_factor_u: Dual2::from_value(0.95),
            strikes: strikes.iter().map(|&k| Dual2::from_value(k)).collect(),
        })
        .unwrap();
        assert!(rep_d2.effective_volatility.all_lanes_finite());
        for &c in &rep_d2.call_prices {
            assert!(c.all_lanes_finite());
            assert!((c.val - 0.95).abs() < 1e-15, "Dual2 v={v} call={}", c.val);
            assert!(c.d1.iter().all(|&di| di == 0.0));
            assert!(c.d2.iter().flatten().all(|&hij| hij == 0.0));
        }

        // TapeVar with active (va, vb, rho, spot_a_u)
        let guard = TapeScope::guard();
        let (sa_tv, va_tv, vb_tv, rho_tv) =
            TapeScope::with_active(|t| (t.input(1.2), t.input(v), t.input(v), t.input(0.5)));
        let rep_tv = try_synthesize_fx_triangular_cross_smile(&FxTriangularSmileSpec {
            spot_a_u: sa_tv,
            spot_b_u: TapeVar::from_f64(1.2),
            volatility_a_u: va_tv,
            volatility_b_u: vb_tv,
            correlation: rho_tv,
            maturity: TapeVar::from_f64(mat),
            discount_factor_u: TapeVar::from_f64(0.95),
            strikes: strikes.iter().map(|&k| TapeVar::from_f64(k)).collect(),
        })
        .unwrap();
        for &c in &rep_tv.call_prices {
            assert!(
                (c.val() - 0.95).abs() < 1e-15,
                "TapeVar v={v} call={}",
                c.val()
            );
            let g = TapeScope::gradient_from(c);
            assert!((g.gradient(sa_tv) - 0.95 / 1.2).abs() < 1e-14);
            assert_eq!(g.gradient(va_tv), 0.0);
            assert_eq!(g.gradient(vb_tv), 0.0);
            assert_eq!(g.gradient(rho_tv), 0.0);
        }
        if let Some(mut tape) = guard.stop() {
            tape.clear();
        }
    }
}

#[test]
fn tarf_zero_and_tiny_smoothing_eps_exact_cap_and_atm_forward_derivatives() {
    let cfg = FxLsvFokkerPlanckConfig {
        nx: 11,
        nv: 7,
        nt: 8,
        ..Default::default()
    };
    let surface_f =
        try_calibrate_fx_lsv_fokker_planck(&cfg, &FxHestonSlvParams::<f64>::default()).unwrap();
    let mut zero_f = surface_f.clone();
    zero_f.leverage.fill(0.0);

    fn lift_surface<T: Real>(s: &CalibratedFxLsvSurface<f64>) -> CalibratedFxLsvSurface<T> {
        CalibratedFxLsvSurface {
            times: s.times.clone(),
            x_grid: s.x_grid.clone(),
            variance_grid: s.variance_grid.clone(),
            density: s.density.iter().map(|&x| T::from_f64(x)).collect(),
            leverage: s.leverage.iter().map(|&x| T::from_f64(x)).collect(),
            forward: s.forward.iter().map(|&x| T::from_f64(x)).collect(),
            params: FxHestonSlvParams {
                spot: T::from_f64(s.params.spot),
                variance: T::from_f64(s.params.variance),
                kappa: T::from_f64(s.params.kappa),
                theta: T::from_f64(s.params.theta),
                vol_of_vol: T::from_f64(s.params.vol_of_vol),
                rho: T::from_f64(s.params.rho),
                domestic_rate: T::from_f64(s.params.domestic_rate),
                foreign_rate: T::from_f64(s.params.foreign_rate),
                maturity: T::from_f64(s.params.maturity),
                leverage: T::from_f64(s.params.leverage),
            },
        }
    }

    let zero_d1 = lift_surface::<Dual<1>>(&zero_f);
    let zero_d2 = lift_surface::<Dual2<1>>(&zero_f);
    let surf_d1 = lift_surface::<Dual<1>>(&surface_f);
    let surf_d2 = lift_surface::<Dual2<1>>(&surface_f);

    // 1. Constant ExactCap NPV(S) === 0.25 at exact cap hit S = 1.125 -> delta == 0, gamma == 0.
    for eps in [0.0, 1e-200, 1e-110, 1e-8] {
        let fix = vec![0.25, 0.50, 0.75, 1.00];
        let spec_f = FxExactTarfScheduleSpec {
            notional: 1.0,
            spot: 1.125,
            strike: 1.00,
            target_cap: 0.25,
            downside_leverage: 1.0,
            fixing_times: fix.clone(),
            settlement_times: fix.clone(),
            domestic_rate: 0.0,
            foreign_rate: 0.0,
            volatility: 0.0,
            knockout_barrier: None,
            redemption_style: TargetRedemptionStyle::ExactCap,
            smoothing_eps: eps,
        };
        let rf = try_price_fx_lsv_tarf_pde(&zero_f, &spec_f).unwrap();
        assert!((rf.npv - 0.25).abs() < 1e-14, "eps={eps} npv={}", rf.npv);
        assert!(rf.delta.abs() < 1e-14, "eps={eps} delta={}", rf.delta);
        assert!(rf.gamma.abs() < 1e-12, "eps={eps} gamma={}", rf.gamma);

        let spec_d1 = FxExactTarfScheduleSpec {
            notional: Dual::<1>::from_value(1.0),
            spot: Dual::variable(1.125, 0),
            strike: Dual::from_value(1.00),
            target_cap: Dual::from_value(0.25),
            downside_leverage: Dual::from_value(1.0),
            fixing_times: fix.clone(),
            settlement_times: fix.clone(),
            domestic_rate: Dual::from_value(0.0),
            foreign_rate: Dual::from_value(0.0),
            volatility: Dual::from_value(0.0),
            knockout_barrier: None,
            redemption_style: TargetRedemptionStyle::ExactCap,
            smoothing_eps: eps,
        };
        let rd1 = try_price_fx_lsv_tarf_pde(&zero_d1, &spec_d1).unwrap();
        assert!((rd1.npv.val - 0.25).abs() < 1e-14);
        assert!(
            rd1.npv.d[0].abs() < 1e-14,
            "Dual eps={eps} d={}",
            rd1.npv.d[0]
        );
        assert!(rd1.delta.val.abs() < 1e-14);

        let spec_d2 = FxExactTarfScheduleSpec {
            notional: Dual2::<1>::from_value(1.0),
            spot: Dual2::variable(1.125, 0),
            strike: Dual2::from_value(1.00),
            target_cap: Dual2::from_value(0.25),
            downside_leverage: Dual2::from_value(1.0),
            fixing_times: fix.clone(),
            settlement_times: fix.clone(),
            domestic_rate: Dual2::from_value(0.0),
            foreign_rate: Dual2::from_value(0.0),
            volatility: Dual2::from_value(0.0),
            knockout_barrier: None,
            redemption_style: TargetRedemptionStyle::ExactCap,
            smoothing_eps: eps,
        };
        let rd2 = try_price_fx_lsv_tarf_pde(&zero_d2, &spec_d2).unwrap();
        assert!((rd2.npv.val - 0.25).abs() < 1e-14);
        assert!(
            rd2.npv.d1[0].abs() < 1e-14,
            "Dual2 eps={eps} d1={}",
            rd2.npv.d1[0]
        );
        assert!(rd2.npv.d2[0][0].abs() < 1e-12);
        assert!(rd2.delta.val.abs() < 1e-14);

        let guard = TapeScope::guard();
        let spot_tv = TapeScope::with_active(|t| t.input(1.125));
        let zero_tv = lift_surface::<TapeVar>(&zero_f);
        let spec_tv = FxExactTarfScheduleSpec {
            notional: TapeVar::from_f64(1.0),
            spot: spot_tv,
            strike: TapeVar::from_f64(1.00),
            target_cap: TapeVar::from_f64(0.25),
            downside_leverage: TapeVar::from_f64(1.0),
            fixing_times: fix.clone(),
            settlement_times: fix,
            domestic_rate: TapeVar::from_f64(0.0),
            foreign_rate: TapeVar::from_f64(0.0),
            volatility: TapeVar::from_f64(0.0),
            knockout_barrier: None,
            redemption_style: TargetRedemptionStyle::ExactCap,
            smoothing_eps: eps,
        };
        let rtv = try_price_fx_lsv_tarf_pde(&zero_tv, &spec_tv).unwrap();
        let g = TapeScope::gradient_from(rtv.npv);
        assert!((rtv.npv.val() - 0.25).abs() < 1e-14);
        assert!(
            g.gradient(spot_tv).abs() < 1e-14,
            "TapeVar eps={eps} d={}",
            g.gradient(spot_tv)
        );
        assert!(rtv.delta.val().abs() < 1e-14);
        if let Some(mut tape) = guard.stop() {
            tape.clear();
        }
    }

    // 2. Linear 1x uncapped synthetic forward at S0 == K = 1.00 -> exact delta = 1.0 (1-fix) and 4.0 (4-fix).
    for (fixings, expected_delta) in [
        (vec![0.0], 1.0_f64),
        (vec![0.25, 0.50, 0.75, 1.00], 4.0_f64),
    ] {
        for eps in [0.0, 1e-200, 1e-110] {
            let spec_f = FxExactTarfScheduleSpec {
                notional: 1.0,
                spot: 1.00,
                strike: 1.00,
                target_cap: 100.0,
                downside_leverage: 1.0,
                fixing_times: fixings.clone(),
                settlement_times: fixings.clone(),
                domestic_rate: 0.0,
                foreign_rate: 0.0,
                volatility: 0.0,
                knockout_barrier: None,
                redemption_style: TargetRedemptionStyle::ExactCap,
                smoothing_eps: eps,
            };
            let rf = try_price_fx_lsv_tarf_pde(&zero_f, &spec_f).unwrap();
            assert!(rf.npv.abs() < 1e-15);
            assert!(
                (rf.delta - expected_delta).abs() < 1e-14,
                "f64 fix={fixings:?} eps={eps} delta={}",
                rf.delta
            );
            assert!(rf.gamma.abs() < 1e-14);

            let spec_d1 = FxExactTarfScheduleSpec {
                notional: Dual::<1>::from_value(1.0),
                spot: Dual::variable(1.00, 0),
                strike: Dual::from_value(1.00),
                target_cap: Dual::from_value(100.0),
                downside_leverage: Dual::from_value(1.0),
                fixing_times: fixings.clone(),
                settlement_times: fixings.clone(),
                domestic_rate: Dual::from_value(0.0),
                foreign_rate: Dual::from_value(0.0),
                volatility: Dual::from_value(0.0),
                knockout_barrier: None,
                redemption_style: TargetRedemptionStyle::ExactCap,
                smoothing_eps: eps,
            };
            let rd1 = try_price_fx_lsv_tarf_pde(&zero_d1, &spec_d1).unwrap();
            assert!((rd1.npv.d[0] - expected_delta).abs() < 1e-14);
            assert!((rd1.delta.val - expected_delta).abs() < 1e-14);

            let spec_d2 = FxExactTarfScheduleSpec {
                notional: Dual2::<1>::from_value(1.0),
                spot: Dual2::variable(1.00, 0),
                strike: Dual2::from_value(1.00),
                target_cap: Dual2::from_value(100.0),
                downside_leverage: Dual2::from_value(1.0),
                fixing_times: fixings.clone(),
                settlement_times: fixings.clone(),
                domestic_rate: Dual2::from_value(0.0),
                foreign_rate: Dual2::from_value(0.0),
                volatility: Dual2::from_value(0.0),
                knockout_barrier: None,
                redemption_style: TargetRedemptionStyle::ExactCap,
                smoothing_eps: eps,
            };
            let rd2 = try_price_fx_lsv_tarf_pde(&zero_d2, &spec_d2).unwrap();
            assert!((rd2.npv.d1[0] - expected_delta).abs() < 1e-14);
            assert!(rd2.npv.d2[0][0].abs() < 1e-14);
            assert!((rd2.delta.val - expected_delta).abs() < 1e-14);

            let guard = TapeScope::guard();
            let spot_tv = TapeScope::with_active(|t| t.input(1.00));
            let zero_tv = lift_surface::<TapeVar>(&zero_f);
            let spec_tv = FxExactTarfScheduleSpec {
                notional: TapeVar::from_f64(1.0),
                spot: spot_tv,
                strike: TapeVar::from_f64(1.00),
                target_cap: TapeVar::from_f64(100.0),
                downside_leverage: TapeVar::from_f64(1.0),
                fixing_times: fixings.clone(),
                settlement_times: fixings.clone(),
                domestic_rate: TapeVar::from_f64(0.0),
                foreign_rate: TapeVar::from_f64(0.0),
                volatility: TapeVar::from_f64(0.0),
                knockout_barrier: None,
                redemption_style: TargetRedemptionStyle::ExactCap,
                smoothing_eps: eps,
            };
            let rtv = try_price_fx_lsv_tarf_pde(&zero_tv, &spec_tv).unwrap();
            let g = TapeScope::gradient_from(rtv.npv);
            assert!((g.gradient(spot_tv) - expected_delta).abs() < 1e-14);
            assert!((rtv.delta.val() - expected_delta).abs() < 1e-14);
            if let Some(mut tape) = guard.stop() {
                tape.clear();
            }
        }
    }

    // 3. Ultra-tiny positive smoothing_eps (1e-200, 1e-110) at C == 0, S0 == K = 1.00 across AD types.
    for eps in [1e-200, 1e-110] {
        let fix = vec![0.0, 0.25, 0.50, 0.75, 1.00];
        let rf = try_price_fx_lsv_tarf_pde(
            &surface_f,
            &FxExactTarfScheduleSpec {
                notional: 1.0,
                spot: 1.00,
                strike: 1.00,
                target_cap: 0.0,
                downside_leverage: 2.0,
                fixing_times: fix.clone(),
                settlement_times: fix.clone(),
                domestic_rate: 0.05,
                foreign_rate: -0.01,
                volatility: 0.20,
                knockout_barrier: None,
                redemption_style: TargetRedemptionStyle::ExactCap,
                smoothing_eps: eps,
            },
        )
        .unwrap();
        assert_eq!(rf.npv, 0.0);
        assert_eq!(rf.target_reached_probability, 1.0);
        assert_eq!(rf.expected_knockout_time, 0.0);
        assert!((rf.delta - 1.0).abs() < 1e-14);

        let rd1 = try_price_fx_lsv_tarf_pde(
            &surf_d1,
            &FxExactTarfScheduleSpec {
                notional: Dual::<1>::from_value(1.0),
                spot: Dual::variable(1.00, 0),
                strike: Dual::from_value(1.00),
                target_cap: Dual::from_value(0.0),
                downside_leverage: Dual::from_value(2.0),
                fixing_times: fix.clone(),
                settlement_times: fix.clone(),
                domestic_rate: Dual::from_value(0.05),
                foreign_rate: Dual::from_value(-0.01),
                volatility: Dual::from_value(0.20),
                knockout_barrier: None,
                redemption_style: TargetRedemptionStyle::ExactCap,
                smoothing_eps: eps,
            },
        )
        .unwrap();
        assert!(rd1.npv.all_lanes_finite());
        assert!((rd1.npv.d[0] - 1.0).abs() < 1e-14);

        let rd2 = try_price_fx_lsv_tarf_pde(
            &surf_d2,
            &FxExactTarfScheduleSpec {
                notional: Dual2::<1>::from_value(1.0),
                spot: Dual2::variable(1.00, 0),
                strike: Dual2::from_value(1.00),
                target_cap: Dual2::from_value(0.0),
                downside_leverage: Dual2::from_value(2.0),
                fixing_times: fix.clone(),
                settlement_times: fix.clone(),
                domestic_rate: Dual2::from_value(0.05),
                foreign_rate: Dual2::from_value(-0.01),
                volatility: Dual2::from_value(0.20),
                knockout_barrier: None,
                redemption_style: TargetRedemptionStyle::ExactCap,
                smoothing_eps: eps,
            },
        )
        .unwrap();
        assert!(rd2.npv.all_lanes_finite());
        assert!((rd2.npv.d1[0] - 1.0).abs() < 1e-14);

        let guard = TapeScope::guard();
        let spot_tv = TapeScope::with_active(|t| t.input(1.00));
        let surf_tv = lift_surface::<TapeVar>(&surface_f);
        let rtv = try_price_fx_lsv_tarf_pde(
            &surf_tv,
            &FxExactTarfScheduleSpec {
                notional: TapeVar::from_f64(1.0),
                spot: spot_tv,
                strike: TapeVar::from_f64(1.00),
                target_cap: TapeVar::from_f64(0.0),
                downside_leverage: TapeVar::from_f64(2.0),
                fixing_times: fix.clone(),
                settlement_times: fix,
                domestic_rate: TapeVar::from_f64(0.05),
                foreign_rate: TapeVar::from_f64(-0.01),
                volatility: TapeVar::from_f64(0.20),
                knockout_barrier: None,
                redemption_style: TargetRedemptionStyle::ExactCap,
                smoothing_eps: eps,
            },
        )
        .unwrap();
        let g = TapeScope::gradient_from(rtv.npv);
        assert_eq!(rtv.npv.val(), 0.0);
        assert!((g.gradient(spot_tv) - 1.0).abs() < 1e-14);
        if let Some(mut tape) = guard.stop() {
            tape.clear();
        }
    }
}

#[test]
fn triangular_cross_smile_extreme_forward_strike_ratio_across_ad_types() {
    let df = 0.95_f64;
    let mat = 100.0_f64;
    let sqrt_t = mat.sqrt();
    let rho = 0.5_f64;

    let rel_eq = |actual: f64, expected: f64, tol: f64, label: &str| {
        assert!(
            actual.is_finite(),
            "{label}: non-finite actual={actual} expected={expected}"
        );
        if expected == 0.0 {
            assert!(
                actual.abs() <= tol,
                "{label}: actual={actual:e} expected=0 tol={tol:e}"
            );
        } else {
            let err = (actual - expected).abs() / expected.abs();
            assert!(
                err <= tol,
                "{label}: actual={actual:.15e} expected={expected:.15e} rel_err={err:.3e}"
            );
        }
    };

    // (f, k, vt) covering f/k overflow, f/k underflow, strictly interior extreme ratios,
    // negative-d1 and positive-d2 Mills-drop tails, asymmetric PDF underflow, and equal-scale extremes.
    let cases = [
        (1e200_f64, 1e-200_f64, 43.0_f64),
        (1e200, 1e-200, 25.0),
        (1e-200, 1e200, 45.0),
        (1e-200, 1e200, 60.0),
        (1e-200, 1e200, 35.0),
        (1e155, 1e-155, 40.0),
        (1e-155, 1e155, 40.0),
        (1e75, 1e-25, 75.0),
        (1e-200, 1e-200, 1.0),
        (1e200, 1e200, 1.0),
    ];

    for (f, k, vt) in cases {
        let v = vt / sqrt_t;
        let log_fk = f.ln() - k.ln();
        let d1 = log_fk / vt + 0.5 * vt;
        let d2 = log_fk / vt - 0.5 * vt;

        // Exact analytical Black-76 reference via the non-underflowing branch.
        let (vega_u, pdf_d1, pdf_d2) = if d1.abs() <= d2.abs() {
            let p1 = norm_pdf(d1);
            (f * p1, p1, if d2.abs() < 37.0 { norm_pdf(d2) } else { 0.0 })
        } else {
            let p2 = norm_pdf(d2);
            (k * p2, if d1.abs() < 37.0 { norm_pdf(d1) } else { 0.0 }, p2)
        };
        let phi_d1 = if d1 > 37.0 {
            1.0
        } else if d1 >= -37.0 {
            norm_cdf(d1)
        } else {
            0.0
        };
        let phi_d2 = if d2 > 37.0 {
            1.0
        } else if d2 >= -37.0 {
            norm_cdf(d2)
        } else {
            0.0
        };
        let expected_c_u = if d1 <= 0.0 {
            vega_u * (normal_mills_ratio(-d1) - normal_mills_ratio(-d2))
        } else if d2 >= 0.0 {
            (f - k) + vega_u * (normal_mills_ratio(d2) - normal_mills_ratio(d1))
        } else if d1 > 10.0 {
            let k_phi2 = if d2 < -10.0 {
                vega_u * normal_mills_ratio(-d2)
            } else {
                k * norm_cdf(d2)
            };
            f - (vega_u * normal_mills_ratio(d1) + k_phi2)
        } else if d2 < -10.0 {
            f * norm_cdf(d1) - vega_u * normal_mills_ratio(-d2)
        } else {
            f * norm_cdf(d1) - k * norm_cdf(d2)
        };
        let expected_call = df * expected_c_u;

        // With spot_b_u = 1.0 and va = vb = v, rho = 0.5:
        // d(vt)/d(va) = 0.5 * sqrt_t, d2(vt)/d(va)^2 = 0.75 * sqrt_t / v.
        let dvt_dva = 0.5 * sqrt_t;
        let d2vt_dva2 = 0.75 * sqrt_t / v;
        let exp_grad = [
            df * phi_d1,
            -df * phi_d2,
            df * vega_u * dvt_dva,
            expected_c_u,
        ];
        let c_ff = if pdf_d1 > 0.0 {
            (df * pdf_d1 / vt) / f
        } else {
            0.0
        };
        let c_kk = if pdf_d2 > 0.0 {
            (df * pdf_d2 / vt) / k
        } else {
            0.0
        };
        let c_fk = if d1.abs() <= d2.abs() {
            -(df * pdf_d1 / vt) / k
        } else {
            -(df * pdf_d2 / vt) / f
        };
        let c_fv = -(df * pdf_d1 * d2) / vt;
        let c_kv = (df * pdf_d2 * d1) / vt;
        let c_vv = df * vega_u * (d1 * d2 / vt);
        let exp_hess = [
            [c_ff, c_fk, c_fv * dvt_dva, phi_d1],
            [c_fk, c_kk, c_kv * dvt_dva, -phi_d2],
            [
                c_fv * dvt_dva,
                c_kv * dvt_dva,
                c_vv * dvt_dva * dvt_dva + df * vega_u * d2vt_dva2,
                vega_u * dvt_dva,
            ],
            [phi_d1, -phi_d2, vega_u * dvt_dva, 0.0],
        ];
        let tag = format!("f={f:e} k={k:e} vt={vt}");

        // 1. f64
        let rf = try_synthesize_fx_triangular_cross_smile(&FxTriangularSmileSpec {
            spot_a_u: f,
            spot_b_u: 1.0,
            volatility_a_u: v,
            volatility_b_u: v,
            correlation: rho,
            maturity: mat,
            discount_factor_u: df,
            strikes: vec![k],
        })
        .unwrap();
        rel_eq(
            rf.call_prices[0],
            expected_call,
            1e-12,
            &format!("{tag} f64 call"),
        );
        assert_eq!(rf.parity_error, 0.0);

        // 2. Dual<4> with active (spot_a_u, k, va, df)
        let rd = try_synthesize_fx_triangular_cross_smile(&FxTriangularSmileSpec {
            spot_a_u: Dual::<4>::variable(f, 0),
            spot_b_u: Dual::from_value(1.0),
            volatility_a_u: Dual::variable(v, 2),
            volatility_b_u: Dual::from_value(v),
            correlation: Dual::from_value(rho),
            maturity: Dual::from_value(mat),
            discount_factor_u: Dual::variable(df, 3),
            strikes: vec![Dual::variable(k, 1)],
        })
        .unwrap();
        let cd = rd.call_prices[0];
        assert!(cd.all_lanes_finite(), "{tag} Dual non-finite");
        rel_eq(cd.val, expected_call, 1e-12, &format!("{tag} Dual val"));
        for i in 0..4 {
            rel_eq(cd.d[i], exp_grad[i], 1e-12, &format!("{tag} Dual d[{i}]"));
        }

        // 3. Dual2<4> with active (spot_a_u, k, va, df)
        let rd2 = try_synthesize_fx_triangular_cross_smile(&FxTriangularSmileSpec {
            spot_a_u: Dual2::<4>::variable(f, 0),
            spot_b_u: Dual2::from_value(1.0),
            volatility_a_u: Dual2::variable(v, 2),
            volatility_b_u: Dual2::from_value(v),
            correlation: Dual2::from_value(rho),
            maturity: Dual2::from_value(mat),
            discount_factor_u: Dual2::variable(df, 3),
            strikes: vec![Dual2::variable(k, 1)],
        })
        .unwrap();
        let cd2 = rd2.call_prices[0];
        assert!(cd2.all_lanes_finite(), "{tag} Dual2 non-finite");
        rel_eq(cd2.val, expected_call, 1e-12, &format!("{tag} Dual2 val"));
        for i in 0..4 {
            rel_eq(
                cd2.d1[i],
                exp_grad[i],
                1e-12,
                &format!("{tag} Dual2 d1[{i}]"),
            );
            for j in 0..4 {
                rel_eq(
                    cd2.d2[i][j],
                    exp_hess[i][j],
                    1e-11,
                    &format!("{tag} Dual2 d2[{i}][{j}]"),
                );
            }
        }

        // 4. TapeVar with active (spot_a_u, k, va, df)
        let guard = TapeScope::guard();
        let (sa_tv, k_tv, va_tv, df_tv) =
            TapeScope::with_active(|t| (t.input(f), t.input(k), t.input(v), t.input(df)));
        let rtv = try_synthesize_fx_triangular_cross_smile(&FxTriangularSmileSpec {
            spot_a_u: sa_tv,
            spot_b_u: TapeVar::from_f64(1.0),
            volatility_a_u: va_tv,
            volatility_b_u: TapeVar::from_f64(v),
            correlation: TapeVar::from_f64(rho),
            maturity: TapeVar::from_f64(mat),
            discount_factor_u: df_tv,
            strikes: vec![k_tv],
        })
        .unwrap();
        let ctv = rtv.call_prices[0];
        rel_eq(
            ctv.val(),
            expected_call,
            1e-12,
            &format!("{tag} TapeVar val"),
        );
        let g = TapeScope::gradient_from(ctv);
        for (i, var) in [sa_tv, k_tv, va_tv, df_tv].into_iter().enumerate() {
            rel_eq(
                g.gradient(var),
                exp_grad[i],
                1e-12,
                &format!("{tag} TapeVar g[{i}]"),
            );
        }
        if let Some(mut tape) = guard.stop() {
            tape.clear();
        }
    }

    // Explicit finite-difference verification of the exact Mills-ratio primal at f=1e-200, k=1e200.
    for vt in [45.0_f64, 35.0_f64] {
        let f = 1e-200_f64;
        let k = 1e200_f64;
        let v = vt / sqrt_t;
        let hf = f * 1e-6;
        let hv = v * 1e-6;
        let price_f = |spot: f64, va: f64| {
            try_synthesize_fx_triangular_cross_smile(&FxTriangularSmileSpec {
                spot_a_u: spot,
                spot_b_u: 1.0,
                volatility_a_u: va,
                volatility_b_u: v,
                correlation: rho,
                maturity: mat,
                discount_factor_u: df,
                strikes: vec![k],
            })
            .unwrap()
            .call_prices[0]
        };
        let fd_delta = (price_f(f + hf, v) - price_f(f - hf, v)) / (2.0 * hf);
        let fd_vega = (price_f(f, v + hv) - price_f(f, v - hv)) / (2.0 * hv);
        let rd = try_synthesize_fx_triangular_cross_smile(&FxTriangularSmileSpec {
            spot_a_u: Dual::<2>::variable(f, 0),
            spot_b_u: Dual::from_value(1.0),
            volatility_a_u: Dual::variable(v, 1),
            volatility_b_u: Dual::from_value(v),
            correlation: Dual::from_value(rho),
            maturity: Dual::from_value(mat),
            discount_factor_u: Dual::from_value(df),
            strikes: vec![Dual::from_value(k)],
        })
        .unwrap();
        rel_eq(
            rd.call_prices[0].d[0],
            fd_delta,
            1e-7,
            &format!("FD delta vt={vt}"),
        );
        rel_eq(
            rd.call_prices[0].d[1],
            fd_vega,
            1e-7,
            &format!("FD vega vt={vt}"),
        );
    }

    // Far-tail |d| in [37, 40) where raw norm_pdf(d) underflows f64, yet scaled gamma/call remain normal.
    {
        let f = 1e200_f64;
        let k = 1e-200_f64;
        let vt = 96.5_f64;
        let v = vt / sqrt_t;
        let d2 = (f.ln() - k.ln()) / vt - 0.5 * vt;
        let log_gamma_k =
            df.ln() - 0.5 * d2 * d2 - 0.5 * std::f64::consts::TAU.ln() - k.ln() - vt.ln();
        let expected_gamma_k = log_gamma_k.exp();
        let rd2 = try_synthesize_fx_triangular_cross_smile(&FxTriangularSmileSpec {
            spot_a_u: Dual2::<1>::from_value(f),
            spot_b_u: Dual2::from_value(1.0),
            volatility_a_u: Dual2::from_value(v),
            volatility_b_u: Dual2::from_value(v),
            correlation: Dual2::from_value(rho),
            maturity: Dual2::from_value(mat),
            discount_factor_u: Dual2::from_value(df),
            strikes: vec![Dual2::variable(k, 0)],
        })
        .unwrap();
        assert!(rd2.call_prices[0].all_lanes_finite());
        rel_eq(
            rd2.call_prices[0].d2[0][0],
            expected_gamma_k,
            1e-11,
            "far-tail gamma_k vt=96.5",
        );
    }
    {
        let f = 1e200_f64;
        let k = 1e300_f64;
        let vt = 5.5_f64;
        let v = vt / sqrt_t;
        let log_fk = f.ln() - k.ln();
        let d1 = log_fk / vt + 0.5 * vt;
        let d2 = log_fk / vt - 0.5 * vt;
        let vega_u = (f.ln() - 0.5 * d1 * d1 - 0.5 * std::f64::consts::TAU.ln()).exp();
        let expected_call = df * vega_u * (normal_mills_ratio(-d1) - normal_mills_ratio(-d2));
        let expected_dva = df * vega_u * 0.5 * sqrt_t;
        let rd = try_synthesize_fx_triangular_cross_smile(&FxTriangularSmileSpec {
            spot_a_u: Dual::<1>::from_value(f),
            spot_b_u: Dual::from_value(1.0),
            volatility_a_u: Dual::variable(v, 0),
            volatility_b_u: Dual::from_value(v),
            correlation: Dual::from_value(rho),
            maturity: Dual::from_value(mat),
            discount_factor_u: Dual::from_value(df),
            strikes: vec![Dual::from_value(k)],
        })
        .unwrap();
        assert!(rd.call_prices[0].all_lanes_finite());
        rel_eq(
            rd.call_prices[0].val,
            expected_call,
            1e-11,
            "far-tail call vt=5.5",
        );
        rel_eq(
            rd.call_prices[0].d[0],
            expected_dva,
            1e-11,
            "far-tail vega vt=5.5",
        );
    }

    // Large-scale Dual2 convexity & |d| in (40, 70) far-tail continuity without premature zeroing.
    {
        let f = 1e75_f64;
        let k = 1e75_f64 * (-0.285_f64).exp();
        let vt = 0.01_f64;
        let v = vt / sqrt_t;
        let d1 = (f.ln() - k.ln()) / vt + 0.5 * vt;
        let expected_gamma_f =
            (df.ln() - 0.5 * d1 * d1 - 0.5 * std::f64::consts::TAU.ln() - f.ln() - vt.ln()).exp();
        let rd2 = try_synthesize_fx_triangular_cross_smile(&FxTriangularSmileSpec {
            spot_a_u: Dual2::<1>::variable(f, 0),
            spot_b_u: Dual2::from_value(1.0),
            volatility_a_u: Dual2::from_value(v),
            volatility_b_u: Dual2::from_value(v),
            correlation: Dual2::from_value(rho),
            maturity: Dual2::from_value(mat),
            discount_factor_u: Dual2::from_value(df),
            strikes: vec![Dual2::from_value(k)],
        })
        .unwrap();
        assert!(rd2.call_prices[0].d2[0][0] > 0.0);
        rel_eq(
            rd2.call_prices[0].d2[0][0],
            expected_gamma_f,
            1e-11,
            "1e75 25%-ITM positive spot gamma",
        );
    }
    {
        let f = 1.7e308_f64;
        let rd2 = try_synthesize_fx_triangular_cross_smile(&FxTriangularSmileSpec {
            spot_a_u: Dual2::<1>::from_value(f),
            spot_b_u: Dual2::from_value(1.0),
            volatility_a_u: Dual2::variable(1e-5, 0),
            volatility_b_u: Dual2::from_value(0.0),
            correlation: Dual2::from_value(0.0),
            maturity: Dual2::from_value(2.0),
            discount_factor_u: Dual2::from_value(df),
            strikes: vec![Dual2::from_value(f)],
        })
        .unwrap();
        assert!(rd2.call_prices[0].all_lanes_finite());
        let expected_dva = df * f * (2.0_f64 / std::f64::consts::TAU).sqrt();
        rel_eq(
            rd2.call_prices[0].d1[0],
            expected_dva,
            1e-10,
            "near-f64::MAX small-vol ATM vega",
        );
    }
    {
        // Beyond |d| = 40 (vt = 80.01 at F = K = 1e-200): nonzero exact gamma preserved up to |d| = 70.
        let f = 1e-200_f64;
        let vt = 80.01_f64;
        let v = vt / sqrt_t;
        let d1 = 0.5 * vt;
        let expected_gamma =
            (df.ln() - 0.5 * d1 * d1 - 0.5 * std::f64::consts::TAU.ln() - f.ln() - vt.ln()).exp();
        let rd2 = try_synthesize_fx_triangular_cross_smile(&FxTriangularSmileSpec {
            spot_a_u: Dual2::<1>::variable(f, 0),
            spot_b_u: Dual2::from_value(1.0),
            volatility_a_u: Dual2::from_value(v),
            volatility_b_u: Dual2::from_value(v),
            correlation: Dual2::from_value(rho),
            maturity: Dual2::from_value(mat),
            discount_factor_u: Dual2::from_value(df),
            strikes: vec![Dual2::from_value(f)],
        })
        .unwrap();
        rel_eq(
            rd2.call_prices[0].d2[0][0],
            expected_gamma,
            1e-11,
            "beyond |d|=40 ATM gamma at F=K=1e-200",
        );
    }
    {
        // OTM beyond |d| = 40 (F = 1e308, K = 1.5e308, vt = 0.01012): nonzero call & vega preserved.
        let f = 1e308_f64;
        let k = 1.5e308_f64;
        let vt = 0.01012_f64;
        let v = vt / sqrt_t;
        let log_fk = ((f - k) / k).ln_1p();
        let d1 = log_fk / vt + 0.5 * vt;
        let d2 = log_fk / vt - 0.5 * vt;
        let vega_u = (f.ln() - 0.5 * d1 * d1 - 0.5 * std::f64::consts::TAU.ln()).exp();
        let expected_call = df * vega_u * (normal_mills_ratio(-d1) - normal_mills_ratio(-d2));
        let expected_dva = df * vega_u * 0.5 * sqrt_t;
        let rd = try_synthesize_fx_triangular_cross_smile(&FxTriangularSmileSpec {
            spot_a_u: Dual::<1>::from_value(f),
            spot_b_u: Dual::from_value(1.0),
            volatility_a_u: Dual::variable(v, 0),
            volatility_b_u: Dual::from_value(v),
            correlation: Dual::from_value(rho),
            maturity: Dual::from_value(mat),
            discount_factor_u: Dual::from_value(df),
            strikes: vec![Dual::from_value(k)],
        })
        .unwrap();
        rel_eq(
            rd.call_prices[0].val,
            expected_call,
            1e-11,
            "beyond |d|=40 OTM call at F=1e308",
        );
        rel_eq(
            rd.call_prices[0].d[0],
            expected_dva,
            1e-11,
            "beyond |d|=40 OTM vega at F=1e308",
        );
    }
}

#[test]
fn ndf_lag_convexity_inverse_usd_matches_3f_gaussian_mc_duality_and_ad() {
    use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
    use ql_fx::{NdfSettlementLagSpec, try_ndf_lag_convexity_forward};

    let f0 = 7.25_f64;
    let tf = 1.5_f64;
    let ts = 2.5_f64;
    let sig_s = 0.22_f64;
    let sig_d = 0.035_f64;
    let sig_f = 0.045_f64;
    let a_d = 0.12_f64;
    let a_f = 0.28_f64;
    let rho_sd = 0.35_f64;
    let rho_sf = -0.45_f64;
    let rho_df = 0.25_f64;

    let inv_spec = NdfSettlementLagSpec {
        delivery_forward: f0,
        fixing_time: tf,
        settlement_time: ts,
        spot_volatility: sig_s,
        domestic_volatility: sig_d,
        foreign_volatility: sig_f,
        domestic_mean_reversion: a_d,
        foreign_mean_reversion: a_f,
        correlation_spot_domestic: rho_sd,
        correlation_spot_foreign: rho_sf,
        correlation_domestic_foreign: rho_df,
        inverse_usd_settlement: true,
    };
    let std_spec = NdfSettlementLagSpec {
        inverse_usd_settlement: false,
        ..inv_spec
    };
    let rep_inv = try_ndf_lag_convexity_forward(&inv_spec).unwrap();
    let rep_std = try_ndf_lag_convexity_forward(&std_spec).unwrap();

    // 1. Exact measure-inversion duality:
    //    K_inv(F, d, f, rho_Sd, rho_Sf, rho_df) * K_std(1/F, f, d, -rho_Sf, -rho_Sd, rho_df) == 1.
    let dual_std = try_ndf_lag_convexity_forward(&NdfSettlementLagSpec {
        delivery_forward: 1.0 / f0,
        fixing_time: tf,
        settlement_time: ts,
        spot_volatility: sig_s,
        domestic_volatility: sig_f,
        foreign_volatility: sig_d,
        domestic_mean_reversion: a_f,
        foreign_mean_reversion: a_d,
        correlation_spot_domestic: -rho_sf,
        correlation_spot_foreign: -rho_sd,
        correlation_domestic_foreign: rho_df,
        inverse_usd_settlement: false,
    })
    .unwrap();
    assert!(
        (rep_inv.lag_forward * dual_std.lag_forward - 1.0).abs() < 1e-14,
        "duality mismatch: {} * {} = {}",
        rep_inv.lag_forward,
        dual_std.lag_forward,
        rep_inv.lag_forward * dual_std.lag_forward
    );
    // Inverse-settled NDF must actually depend on foreign rate vol/correlation, unlike standard.
    assert!(
        (rep_inv.convexity_factor - rep_std.convexity_factor).abs() > 1e-3,
        "inv={} std={}",
        rep_inv.convexity_factor,
        rep_std.convexity_factor
    );

    // 2. Independent 3F Gaussian Hull-White + GBM Monte Carlo under Q_f and Q_d.
    //    Under Q_f, K_inv / F(0, T_f) = (E[e^{-I_f - B_f X_f}] / E[e^{-I_f - B_f X_f} / S_T])
    //                                 / (E[e^{-I_f}]           / E[e^{-I_f} / S_T]),
    //    where I_f = int_0^{T_f} x_f(u) du, I_d = int_0^{T_f} x_d(u) du,
    //    and log(S_T / S_0) = const + I_d - I_f + sig_S W_S(T_f).
    //    Similarly under Q_d, K_std / F(0, T_f) = (E[e^{-I_d - B_d X_d} S_T] / E[e^{-I_d - B_d X_d}])
    //                                           / (E[e^{-I_d} S_T]           / E[e^{-I_d}]).
    let lag = ts - tf;
    let bf_lag = (1.0 - (-a_f * lag).exp()) / a_f;
    let bd_lag = (1.0 - (-a_d * lag).exp()) / a_d;
    let n_steps = 64usize;
    let dt = tf / n_steps as f64;
    let sqrt_dt = dt.sqrt();
    // Cholesky of correlation matrix for (W_S, W_d, W_f).
    let l10 = rho_sd;
    let l11 = (1.0 - l10 * l10).sqrt();
    let l20 = rho_sf;
    let l21 = (rho_df - l10 * l20) / l11;
    let l22 = (1.0 - l20 * l20 - l21 * l21).sqrt();

    let mut rng_state = 0x5EED_CAFE_1234_9876_u64;
    let mut next_uniform = || -> f64 {
        rng_state = rng_state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((rng_state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        u.clamp(1e-15, 1.0 - 1e-15)
    };
    let mut next_normal_pair = || -> (f64, f64) {
        let u1 = next_uniform();
        let u2 = next_uniform();
        let r = (-2.0 * u1.ln()).sqrt();
        let th = std::f64::consts::TAU * u2;
        (r * th.cos(), r * th.sin())
    };

    let n_pairs = 40_000usize;
    let mut sum_inv_num_lag = 0.0;
    let mut sum_inv_den_lag = 0.0;
    let mut sum_inv_num_0 = 0.0;
    let mut sum_inv_den_0 = 0.0;
    let mut sum_std_num_lag = 0.0;
    let mut sum_std_den_lag = 0.0;
    let mut sum_std_num_0 = 0.0;
    let mut sum_std_den_0 = 0.0;

    let decay_d = (-a_d * dt).exp();
    let decay_f = (-a_f * dt).exp();
    let mut zs = vec![0.0_f64; n_steps];
    let mut zd = vec![0.0_f64; n_steps];
    let mut zf = vec![0.0_f64; n_steps];

    for _ in 0..n_pairs {
        for k in 0..n_steps {
            let (g0, g1) = next_normal_pair();
            let (g2, _) = next_normal_pair();
            zs[k] = g0;
            zd[k] = l10 * g0 + l11 * g1;
            zf[k] = l20 * g0 + l21 * g1 + l22 * g2;
        }
        for sign in [1.0_f64, -1.0_f64] {
            let mut xd = 0.0;
            let mut xf = 0.0;
            let mut int_d = 0.0;
            let mut int_f = 0.0;
            let mut ws = 0.0;
            for k in 0..n_steps {
                let xd_next = xd * decay_d + sig_d * sqrt_dt * sign * zd[k];
                let xf_next = xf * decay_f + sig_f * sqrt_dt * sign * zf[k];
                int_d += 0.5 * (xd + xd_next) * dt;
                int_f += 0.5 * (xf + xf_next) * dt;
                ws += sqrt_dt * sign * zs[k];
                xd = xd_next;
                xf = xf_next;
            }
            let log_s = int_d - int_f + sig_s * ws;
            // Inverse-settled ratio under Q_f (deterministic drifts cancel in ratio):
            let w_f0 = (-int_f).exp();
            let w_fl = (-int_f - bf_lag * xf).exp();
            let inv_s = (-log_s).exp();
            sum_inv_num_lag += w_fl;
            sum_inv_den_lag += w_fl * inv_s;
            sum_inv_num_0 += w_f0;
            sum_inv_den_0 += w_f0 * inv_s;

            // Standard-settled ratio under Q_d:
            let w_d0 = (-int_d).exp();
            let w_dl = (-int_d - bd_lag * xd).exp();
            let s_val = log_s.exp();
            sum_std_num_lag += w_dl * s_val;
            sum_std_den_lag += w_dl;
            sum_std_num_0 += w_d0 * s_val;
            sum_std_den_0 += w_d0;
        }
    }
    let mc_inv_factor = (sum_inv_num_lag / sum_inv_den_lag) / (sum_inv_num_0 / sum_inv_den_0);
    let mc_std_factor = (sum_std_num_lag / sum_std_den_lag) / (sum_std_num_0 / sum_std_den_0);
    assert!(
        (rep_inv.convexity_factor - mc_inv_factor).abs() < 4e-4,
        "inverse NDF factor={} vs 3F MC={mc_inv_factor}",
        rep_inv.convexity_factor
    );
    assert!(
        (rep_std.convexity_factor - mc_std_factor).abs() < 4e-4,
        "standard NDF factor={} vs 3F MC={mc_std_factor}",
        rep_std.convexity_factor
    );

    // 3. Dual<6>, Dual2<3>, and TapeVar AD parity wrt all inverse-settlement drivers.
    let eval_p = |p: [f64; 6]| {
        try_ndf_lag_convexity_forward(&NdfSettlementLagSpec {
            delivery_forward: f0,
            fixing_time: p[0],
            settlement_time: p[1],
            spot_volatility: sig_s,
            domestic_volatility: sig_d,
            foreign_volatility: p[2],
            domestic_mean_reversion: a_d,
            foreign_mean_reversion: p[3],
            correlation_spot_domestic: rho_sd,
            correlation_spot_foreign: p[4],
            correlation_domestic_foreign: p[5],
            inverse_usd_settlement: true,
        })
        .unwrap()
        .lag_forward
    };
    let p0 = [tf, ts, sig_f, a_f, rho_sf, rho_df];
    let d1_rep = try_ndf_lag_convexity_forward(&NdfSettlementLagSpec {
        delivery_forward: Dual::<6>::from_value(f0),
        fixing_time: Dual::variable(tf, 0),
        settlement_time: Dual::variable(ts, 1),
        spot_volatility: Dual::from_value(sig_s),
        domestic_volatility: Dual::from_value(sig_d),
        foreign_volatility: Dual::variable(sig_f, 2),
        domestic_mean_reversion: Dual::from_value(a_d),
        foreign_mean_reversion: Dual::variable(a_f, 3),
        correlation_spot_domestic: Dual::from_value(rho_sd),
        correlation_spot_foreign: Dual::variable(rho_sf, 4),
        correlation_domestic_foreign: Dual::variable(rho_df, 5),
        inverse_usd_settlement: true,
    })
    .unwrap();
    let h = 1e-6;
    for i in 0..6 {
        let mut up = p0;
        let mut dn = p0;
        up[i] += h;
        dn[i] -= h;
        let fd = (eval_p(up) - eval_p(dn)) / (2.0 * h);
        assert!(
            (d1_rep.lag_forward.d[i] - fd).abs() < 1e-8,
            "Dual[{i}]={} vs fd={fd}",
            d1_rep.lag_forward.d[i]
        );
    }

    // Dual2<3> Hessian in (fixing_time, foreign_volatility, correlation_spot_foreign).
    let d2_rep = try_ndf_lag_convexity_forward(&NdfSettlementLagSpec {
        delivery_forward: Dual2::<3>::from_value(f0),
        fixing_time: Dual2::variable(tf, 0),
        settlement_time: Dual2::from_value(ts),
        spot_volatility: Dual2::from_value(sig_s),
        domestic_volatility: Dual2::from_value(sig_d),
        foreign_volatility: Dual2::variable(sig_f, 1),
        domestic_mean_reversion: Dual2::from_value(a_d),
        foreign_mean_reversion: Dual2::from_value(a_f),
        correlation_spot_domestic: Dual2::from_value(rho_sd),
        correlation_spot_foreign: Dual2::variable(rho_sf, 2),
        correlation_domestic_foreign: Dual2::from_value(rho_df),
        inverse_usd_settlement: true,
    })
    .unwrap();
    let idx_map = [0usize, 2, 4];
    let h2 = 1e-4;
    let base_v = eval_p(p0);
    for a in 0..3 {
        assert!((d2_rep.lag_forward.d1[a] - d1_rep.lag_forward.d[idx_map[a]]).abs() < 1e-13);
        let mut up = p0;
        let mut dn = p0;
        up[idx_map[a]] += h2;
        dn[idx_map[a]] -= h2;
        let fd_aa = (eval_p(up) - 2.0 * base_v + eval_p(dn)) / (h2 * h2);
        assert!(
            (d2_rep.lag_forward.d2[a][a] - fd_aa).abs() < 1e-5,
            "Dual2[{a}][{a}]={} vs fd={fd_aa}",
            d2_rep.lag_forward.d2[a][a]
        );
        for b in (a + 1)..3 {
            let (mut pp, mut pm, mut mp, mut mm) = (p0, p0, p0, p0);
            pp[idx_map[a]] += h2;
            pp[idx_map[b]] += h2;
            pm[idx_map[a]] += h2;
            pm[idx_map[b]] -= h2;
            mp[idx_map[a]] -= h2;
            mp[idx_map[b]] += h2;
            mm[idx_map[a]] -= h2;
            mm[idx_map[b]] -= h2;
            let fd_ab = (eval_p(pp) - eval_p(pm) - eval_p(mp) + eval_p(mm)) / (4.0 * h2 * h2);
            assert!(
                (d2_rep.lag_forward.d2[a][b] - fd_ab).abs() < 1e-5,
                "Dual2[{a}][{b}]={} vs fd={fd_ab}",
                d2_rep.lag_forward.d2[a][b]
            );
        }
    }

    // TapeVar reverse mode + rollback on invalid correlation matrix.
    let guard = TapeScope::guard();
    let tv_in: [TapeVar; 6] = TapeScope::with_active(|t| std::array::from_fn(|i| t.input(p0[i])));
    let tv_rep = try_ndf_lag_convexity_forward(&NdfSettlementLagSpec {
        delivery_forward: TapeVar::from_f64(f0),
        fixing_time: tv_in[0],
        settlement_time: tv_in[1],
        spot_volatility: TapeVar::from_f64(sig_s),
        domestic_volatility: TapeVar::from_f64(sig_d),
        foreign_volatility: tv_in[2],
        domestic_mean_reversion: TapeVar::from_f64(a_d),
        foreign_mean_reversion: tv_in[3],
        correlation_spot_domestic: TapeVar::from_f64(rho_sd),
        correlation_spot_foreign: tv_in[4],
        correlation_domestic_foreign: tv_in[5],
        inverse_usd_settlement: true,
    })
    .unwrap();
    let grad = TapeScope::gradient_from(tv_rep.lag_forward);
    for i in 0..6 {
        assert!((grad.gradient(tv_in[i]) - d1_rep.lag_forward.d[i]).abs() < 1e-12);
    }
    let before = TapeScope::with_active(|t| t.len());
    assert!(
        try_ndf_lag_convexity_forward(&NdfSettlementLagSpec {
            delivery_forward: TapeVar::from_f64(f0),
            fixing_time: tv_in[0],
            settlement_time: TapeVar::from_f64(0.5), // < fixing_time -> Err
            spot_volatility: TapeVar::from_f64(sig_s),
            domestic_volatility: TapeVar::from_f64(sig_d),
            foreign_volatility: tv_in[2],
            domestic_mean_reversion: TapeVar::from_f64(a_d),
            foreign_mean_reversion: tv_in[3],
            correlation_spot_domestic: TapeVar::from_f64(rho_sd),
            correlation_spot_foreign: tv_in[4],
            correlation_domestic_foreign: tv_in[5],
            inverse_usd_settlement: true,
        })
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    drop(guard.stop());
}

fn fallback_surface<T: Real>() -> CalibratedFxLsvSurface<T> {
    CalibratedFxLsvSurface {
        times: vec![0., 1.],
        x_grid: vec![-1., 1.],
        variance_grid: vec![0., 1.],
        density: [0.5, 0., 0.5, 0.].map(T::from_f64).repeat(2),
        leverage: vec![T::one(); 8],
        forward: vec![T::one(); 2],
        params: FxHestonSlvParams::default(),
    }
}

#[test]
fn legacy_lsv_keeps_absorbing_and_small_cir_variances_distinct() {
    let cfg = FxLsvFokkerPlanckConfig {
        nx: 11,
        nv: 7,
        nt: 4,
        ..Default::default()
    };
    let spec = FxExactTarfScheduleSpec {
        target_cap: 10.,
        downside_leverage: 0.,
        smoothing_eps: 0.,
        redemption_style: TargetRedemptionStyle::FullCoupon,
        ..Default::default()
    };
    for vol_of_vol in [0., 0.4] {
        let p = FxHestonSlvParams {
            theta: 0.,
            variance: 0.,
            vol_of_vol,
            ..Default::default()
        };
        let surf = try_calibrate_fx_lsv_fokker_planck(&cfg, &p).unwrap();
        assert!(
            surf.density
                .chunks_exact(cfg.nv)
                .all(|row| row[1..].iter().all(|&x| x == 0.))
        );
        let price = try_price_fx_lsv_tarf_pde(&surf, &spec).unwrap().npv;
        assert!((price - (2. * norm_cdf(0.1) - 1.)).abs() < 2e-15);
        let no_fallback = FxExactTarfScheduleSpec {
            volatility: 0.,
            ..spec.clone()
        };
        assert_eq!(
            try_price_fx_lsv_tarf_pde(&surf, &no_fallback).unwrap().npv,
            0.
        );
        // At tiny positive variance the input law takes precedence over
        // fallback volatility and the grid regularizer.
        let small = FxHestonSlvParams {
            theta: 1e-20,
            variance: 1e-20,
            ..p
        };
        let surf = try_calibrate_fx_lsv_fokker_planck(&cfg, &small).unwrap();
        let price = try_price_fx_lsv_tarf_pde(&surf, &spec).unwrap().npv;
        assert!((price / 1e-10 - norm_pdf(0.)).abs() < 1e-9);
    }
}

#[test]
fn lsv_rejects_collapsed_cells_and_negative_leverage() {
    let cfg = FxLsvFokkerPlanckConfig {
        nx: 3,
        x_min: 1.,
        x_max: 1.0_f64.next_up(),
        ..Default::default()
    };
    assert!(matches!(
        try_calibrate_fx_lsv_fokker_planck(&cfg, &FxHestonSlvParams::<f64>::default()),
        Err(FxLsvTarfError::InvalidInput(_))
    ));
    let mut surface = fallback_surface::<f64>();
    surface.leverage[0] = -0.5;
    assert!(matches!(
        try_price_fx_lsv_tarf_pde(&surface, &FxExactTarfScheduleSpec::default()),
        Err(FxLsvTarfError::InvalidInput(_))
    ));
}

#[test]
fn legacy_lsv_forward_preserves_representable_levels_under_wide_carry() {
    let cfg = FxLsvFokkerPlanckConfig {
        nx: 5,
        nv: 4,
        nt: 2,
        ..Default::default()
    };
    for (spot, domestic_rate) in [(1e300, -800.), (1e-300, 800.)] {
        let p = FxHestonSlvParams {
            spot,
            domestic_rate,
            foreign_rate: 0.,
            ..Default::default()
        };
        let surface = try_calibrate_fx_lsv_fokker_planck(&cfg, &p).unwrap();
        let half = (0.5_f64 * domestic_rate).exp();
        assert!((surface.forward[2] / (spot * half * half) - 1.).abs() < 1e-13);
    }
}

#[test]
fn one_fixing_keeps_positive_variance_when_forward_meets_the_cap() {
    type D = Dual2<2>;
    for sigma in [1e-12, 1e-18] {
        let spec = FxExactTarfScheduleSpec {
            spot: D::variable(1., 0),
            strike: D::from_value(0.75),
            target_cap: D::variable(0.25, 1),
            downside_leverage: D::from_value(0.),
            volatility: D::from_value(sigma),
            smoothing_eps: 0.,
            ..Default::default()
        };
        let report = try_price_fx_lsv_tarf_pde(&fallback_surface(), &spec).unwrap();
        let p = norm_cdf(-sigma * 0.5);
        assert!((report.target_reached_probability.val - p).abs() < 2e-15);
        for d in [report.delta.val, report.npv.d1[0], report.npv.d1[1]] {
            assert!((d - p).abs() < 1e-13);
        }
        for g in [report.gamma.val, report.npv.d2[0][0], report.npv.d2[1][1]] {
            assert!((g * sigma + norm_pdf(0.)).abs() < 1e-12);
        }
    }
}

#[test]
fn one_fixing_zero_knockout_keeps_the_narrow_gain_and_target_derivatives() {
    type D = Dual2<1>;
    let cap = 1e-17;
    let spec = FxExactTarfScheduleSpec {
        target_cap: D::variable(cap, 0),
        downside_leverage: D::from_value(0.),
        redemption_style: TargetRedemptionStyle::ZeroKnockout,
        smoothing_eps: 0.,
        ..Default::default()
    };
    let report = try_price_fx_lsv_tarf_pde(&fallback_surface(), &spec).unwrap();
    // Integrate (S-K) times the spot density from K to K+cap.
    let density = norm_pdf(0.1) / 0.2;
    assert!((2. * report.npv.val / cap / cap - density).abs() < 1e-13);
    assert!((report.npv.d1[0] / cap - density).abs() < 1e-13);
    assert!((report.npv.d2[0][0] - density).abs() < 1e-13);
}

#[test]
fn two_date_tarf_resolves_caps_smaller_than_one_ulp_of_strike() {
    // As sigma tends to zero, the ATM fixing gains divided by sigma
    // converge to positive Brownian levels. Condition on W(1/2), then
    // use two normal calls for the last capped payment. Density scores
    // give delta and sigma times gamma without bumping the cash grid.
    fn brownian(cap: f64, exact: bool) -> [f64; 4] {
        let h = std::f64::consts::FRAC_1_SQRT_2;
        let call = |x: f64| x * norm_cdf(x / h) + h * norm_pdf(x / h);
        let gl = ql_math::quadrature::gauss_legendre(32);
        let mut r = [0.; 4];
        for (lo, hi) in [(-12., 0.), (0., cap / h), (cap / h, 12.)] {
            let half = (hi - lo) * 0.5;
            for (&node, &weight) in gl.nodes().iter().zip(gl.weights()) {
                let z = lo + half * (node + 1.);
                let x = z * h;
                let gain = x.max(0.);
                let (pay, reach) = if gain >= cap {
                    (if exact { cap } else { 0. }, 1.)
                } else {
                    let rem = cap - gain;
                    let p = norm_cdf((x - rem) / h);
                    let last = call(x) - call(x - rem);
                    (gain + last - if exact { 0. } else { rem * p }, p)
                };
                let w = weight * half * norm_pdf(z);
                r[0] += w * pay;
                r[1] += w * pay * z / h;
                r[2] += w * pay * (z * z - 1.) / (h * h);
                r[3] += w * reach;
            }
        }
        r
    }
    for style in [
        TargetRedemptionStyle::ExactCap,
        TargetRedemptionStyle::ZeroKnockout,
    ] {
        for cap in [1., 0.01] {
            let expected = brownian(cap, style == TargetRedemptionStyle::ExactCap);
            for sigma in [1e-18, 1e-190] {
                let spec = FxExactTarfScheduleSpec {
                    fixing_times: vec![0.5, 1.],
                    settlement_times: vec![],
                    target_cap: cap * sigma,
                    downside_leverage: 0.,
                    volatility: sigma,
                    redemption_style: style,
                    smoothing_eps: 0.,
                    ..Default::default()
                };
                let r = try_price_fx_lsv_tarf_pde(&fallback_surface(), &spec).unwrap();
                assert!((0.0..=spec.target_cap).contains(&r.npv));
                let actual = [
                    r.npv / sigma,
                    r.delta,
                    r.gamma * sigma,
                    r.target_reached_probability,
                ];
                for (a, e) in actual.into_iter().zip(expected) {
                    assert!(
                        (a - e).abs() < 5e-6,
                        "{style:?} {cap} {sigma:e} {actual:?} {expected:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn tarf_single_and_multi_fixing_greeks_are_invariant_to_quote_units() {
    type D = Dual<1>;
    for fixings in [vec![0.5], vec![0.5, 1.]] {
        let evaluate = |unit: f64| {
            let spec = FxExactTarfScheduleSpec {
                spot: D::variable(1., 0) * unit,
                strike: D::from_value(unit),
                target_cap: D::from_value(0.15 * unit),
                fixing_times: fixings.clone(),
                settlement_times: vec![],
                smoothing_eps: 0.,
                ..Default::default()
            };
            let r = try_price_fx_lsv_tarf_pde(&fallback_surface(), &spec).unwrap();
            [
                r.npv.val / unit,
                r.delta.val,
                r.gamma.val * unit,
                r.npv.d[0] / unit,
                r.delta.d[0],
            ]
        };
        let base = evaluate(1.);
        for unit in [1e-190, 1e190] {
            let row = evaluate(unit);
            for (a, b) in row.into_iter().zip(base) {
                assert!((a - b).abs() < 1e-10, "unit {unit:e} {row:?} {base:?}");
            }
        }
    }
}

#[test]
fn ndf_shift_survives_when_the_convexity_factor_rounds_to_one() {
    let p = NdfSettlementLagSpec {
        delivery_forward: 1.,
        fixing_time: 1.,
        settlement_time: 1.5,
        spot_volatility: 0.2,
        domestic_volatility: 1e-16,
        foreign_volatility: 0.,
        domestic_mean_reversion: 0.,
        foreign_mean_reversion: 0.,
        correlation_spot_domestic: 0.5,
        correlation_spot_foreign: 0.,
        correlation_domestic_foreign: 0.,
        inverse_usd_settlement: false,
    };
    let r = try_ndf_lag_convexity_forward(&p).unwrap();
    assert_eq!(r.convexity_factor, 1.);
    assert!((r.smile_shift + 5e-18).abs() < 1e-31);
}
