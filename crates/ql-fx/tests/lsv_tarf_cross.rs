use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_fx::{
    FxExactTarfScheduleSpec, FxHestonSlvParams, FxLsvFokkerPlanckConfig, FxLsvTarfError,
    FxTriangularSmileSpec, NdfSettlementLagSpec, TargetRedemptionStyle, lift_black_vol,
    try_calibrate_fx_lsv_fokker_planck, try_ndf_lag_convexity_forward, try_price_fx_lsv_tarf_pde,
    try_synthesize_fx_triangular_cross_smile,
};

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
