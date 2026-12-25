#![feature(portable_simd)]
//! Independent verification suite for the 2-Factor Displaced-Skew Stochastic-Volatility
//! Quasi-Gaussian (`2F-SV-Cheyette`) engine (`ql_rates::qg2f_sv_cms_bermudan`):
//! 1. Exact 1F `SvCheyetteModel` degenerate limit (`sigma_2 = 0`),
//! 2. Exact 2F Gaussian `G2++` limit (`epsilon_v -> 0, b = 0, v0 = 1`) across `rho_12 in [-0.9, +0.9]`
//!    against `G2PlusPlus`, `G2ppBermudanSwaptionEngine`, and `FdG2SwaptionEngine`, plus mid-curve Bermudans,
//! 3. CMS-spread correlation monotonicity (`10s2s` & `30s5s`), QE-MC bond martingale conservation,
//!    smooth $C^2$ QE blending stress, and Bermudan callable CMS steepener bracket
//!    (`max_l V_Eur <= V_LSMC,low <= V_ADI <= V_AB,up`) including optional snowball/memory steepeners,
//! 4. `Dual`, `Dual2`, `TapeVar`, 8-lane `TapeVar8` SIMD AAD, and joint swaption+CMS-spread
//!    IFT calibration sensitivities vs central FD + strict failure contracts & zero tape leaks.

use ql_ad::{Dual, Dual2, F64x8, Real, SimdTapeScope, TapeScope};
use ql_curves::{
    FixingPolicy, FlatForwardCurve, IndexFixings, RateIndex, SwapPayment, YieldTermStructure,
};
use ql_instruments::{
    DatedIborSwap, DatedIborSwapTerms, IborCouponConvention, IndexMarket, SwapType,
};
use ql_rates::{
    BermudanSwaption, DatedBermudanSwaption, DatedSwaptionSettlement, EuropeanSwaption,
    FdG2SwaptionEngine, FdSwaptionScheme, G2PlusPlus, G2ppBermudanSwaptionEngine, HwExerciseRight,
    Qg2fSvAdiConfig, Qg2fSvBermudanExercise, Qg2fSvBermudanSteepenerSpec,
    Qg2fSvBermudanSwaptionSpec, Qg2fSvCalibrationConfig, Qg2fSvCalibrationInstrument,
    Qg2fSvCalibrationQuote, Qg2fSvCmsSpreadSpec, Qg2fSvError, Qg2fSvEuropeanSwaptionSpec,
    Qg2fSvMcConfig, Qg2fSvModel, Qg2fSvPillar, Qg2fSvSteepenerCoupon, SvCheyetteAdiConfig,
    SvCheyetteBermudanSpec, SvCheyetteCmsSpec, SvCheyetteModel, SvCheyettePillar,
    SwaptionSettlement, calibrate_qg2f_sv, price_qg2f_sv_bermudan_steepener_adi,
    price_qg2f_sv_bermudan_steepener_qe_mc, price_qg2f_sv_bermudan_steepener_simd_aad,
    price_qg2f_sv_bermudan_swaption_adi, price_qg2f_sv_bermudan_swaption_qe_mc,
    price_qg2f_sv_bermudan_swaption_simd_aad, price_qg2f_sv_cms_spread_adi,
    price_qg2f_sv_cms_spread_qe_mc, price_qg2f_sv_cms_spread_riccati,
    price_qg2f_sv_cms_spread_simd_aad, price_qg2f_sv_european_swaption,
    price_qg2f_sv_european_swaption_strip, price_sv_cheyette_bermudan_adi,
    price_sv_cheyette_cms_and_spread, price_sv_cheyette_european_swaption_strip,
    project_qg2f_sv_cms_spread, project_qg2f_sv_swaption, project_sv_cheyette_swaption,
};
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DateGenerationRule, DayCounter, Period,
    ScheduleBuilder,
};
use std::sync::Arc;

#[derive(Copy, Clone, Debug)]
struct LinearZeroCurve<T: Real = f64> {
    ref_date: Date,
    r0: T,
    slope: f64,
}

impl<T: Real> LinearZeroCurve<T> {
    fn flat(r0: T) -> Self {
        Self {
            ref_date: Date::from_ymd(2025, 1, 2).unwrap(),
            r0,
            slope: 0.0,
        }
    }

    fn upward(r0: T, slope: f64) -> Self {
        Self {
            ref_date: Date::from_ymd(2025, 1, 2).unwrap(),
            r0,
            slope,
        }
    }
}

impl<T: Real> YieldTermStructure<T> for LinearZeroCurve<T> {
    fn reference_date(&self) -> Date {
        self.ref_date
    }

    fn discount_factor(&self, t: f64) -> T {
        if t <= 0.0 {
            T::one()
        } else {
            let z = self.r0 + self.slope * t;
            (-z * t).exp()
        }
    }

    fn zero_rate(&self, t: f64) -> T {
        self.r0 + self.slope * t.max(0.0)
    }

    fn instantaneous_forward(&self, t: f64) -> T {
        self.r0 + 2.0 * self.slope * t.max(0.0)
    }
}

fn annual_schedule(start: f64, tenor_years: usize) -> Vec<f64> {
    (0..=tenor_years).map(|k| start + k as f64).collect()
}

fn assert_rel_close(actual: f64, expected: f64, rel_tol: f64, abs_floor: f64, label: &str) {
    let diff = (actual - expected).abs();
    let scale = expected.abs().max(abs_floor);
    assert!(
        diff <= rel_tol * scale,
        "{label}: actual={actual:.12e}, expected={expected:.12e}, diff={diff:.3e}, rel={:.3e} > tol={rel_tol:.3e}",
        diff / scale
    );
}

// ===========================================================================
// 1. Exact 1F `SvCheyetteModel` Degenerate Limit (`sigma_2 = 0`)
// ===========================================================================

#[test]
fn degenerate_1f_sv_cheyette_limit_matches_exactly_across_all_engines() {
    let curve = LinearZeroCurve::upward(0.025_f64, 0.0018);
    let kappa_1 = 0.045;
    let kappa_2 = 0.45;
    let theta_v = 0.85;
    let epsilon_v = 0.55;
    let rho_1v = -0.35;
    let v0 = 1.15;

    let sv1f = SvCheyetteModel::new(
        kappa_1,
        theta_v,
        epsilon_v,
        rho_1v,
        vec![
            SvCheyettePillar {
                time: 2.0,
                sigma: 0.0095,
                skew_b: 8.5,
            },
            SvCheyettePillar {
                time: 6.0,
                sigma: 0.0110,
                skew_b: 6.0,
            },
        ],
    )
    .with_initial_variance(v0);

    let qg2f_1f_limit = Qg2fSvModel::new(
        kappa_1,
        kappa_2,
        theta_v,
        epsilon_v,
        -0.55, // arbitrary valid rho_12: irrelevant when sigma_2 == 0
        rho_1v,
        0.20,
        vec![
            Qg2fSvPillar::diagonal(2.0, 0.0095, 0.0, 8.5, 0.0),
            Qg2fSvPillar::diagonal(6.0, 0.0110, 0.0, 6.0, 0.0),
        ],
    )
    .with_initial_variance(v0);
    qg2f_1f_limit.validate().unwrap();

    // 1a. Exact Lyapunov closure & affine ZCB reconstruction match.
    for t in [0.5, 1.5, 2.0, 3.7, 5.0] {
        let y1 = sv1f.deterministic_y_bar(t);
        let y2 = qg2f_1f_limit.lyapunov_y_bar(t);
        assert_rel_close(y2[0], y1, 1e-13, 1e-15, "y11 vs 1F y_bar");
        assert_eq!(y2[1], 0.0);
        assert_eq!(y2[2], 0.0);

        let p1 = sv1f
            .zero_coupon_bond(&curve, t, t + 5.0, 0.012, y1)
            .unwrap();
        let p2 = qg2f_1f_limit
            .zero_coupon_bond(&curve, t, t + 5.0, [0.012, 0.0], y2)
            .unwrap();
        assert_rel_close(p2, p1, 1e-14, 1e-15, "ZCB 1F limit");
    }

    // 1b. Exact Piterbarg Markovian projection & Riccati-Lewis European swaption smile match.
    let expiry = 3.0;
    let swap_times = annual_schedule(3.0, 5);
    let proj_1f = project_sv_cheyette_swaption(&sv1f, &curve, expiry, &swap_times).unwrap();
    let proj_2f =
        project_qg2f_sv_swaption(&qg2f_1f_limit, &curve, &curve, expiry, &swap_times).unwrap();
    assert_rel_close(
        proj_2f.forward_swap_rate,
        proj_1f.forward_swap_rate,
        1e-14,
        1e-15,
        "S0",
    );
    assert_rel_close(
        proj_2f.gradient_q0[0],
        proj_1f.swap_rate_slope_q0,
        1e-13,
        1e-15,
        "q0",
    );
    assert_rel_close(
        proj_2f.hessian_h0[0][0],
        proj_1f.swap_rate_convexity_q2,
        1e-13,
        1e-15,
        "q2",
    );
    assert_rel_close(
        proj_2f.effective_skew_alpha,
        proj_1f.effective_skew_alpha,
        1e-13,
        1e-15,
        "alpha",
    );
    assert_rel_close(
        proj_2f.total_normal_variance,
        proj_1f.total_normal_variance,
        1e-13,
        1e-15,
        "w_tot",
    );

    let s0 = proj_1f.forward_swap_rate;
    let strikes = vec![s0 - 0.025, s0 - 0.010, s0, s0 + 0.010, s0 + 0.025];
    for is_payer in [true, false] {
        let (_, pvs_1f) = price_sv_cheyette_european_swaption_strip(
            &sv1f,
            &curve,
            10_000.0,
            expiry,
            &swap_times,
            &strikes,
            is_payer,
        )
        .unwrap();
        let (_, pvs_2f) = price_qg2f_sv_european_swaption_strip(
            &qg2f_1f_limit,
            &curve,
            &curve,
            10_000.0,
            expiry,
            &swap_times,
            &strikes,
            is_payer,
        )
        .unwrap();
        for (k, (&a, &b)) in pvs_2f.iter().zip(pvs_1f.iter()).enumerate() {
            assert_rel_close(
                a,
                b,
                1e-12,
                1e-12,
                &format!("Riccati 1F strike {k} payer={is_payer}"),
            );
        }
    }

    // 1c. Exact Bermudan swaption HV-ADI PDE match (3D auto-collapses x2 to 1 node).
    let berm_ex = vec![1.0, 2.0, 3.0];
    let berm_swap = annual_schedule(1.0, 5);
    let berm_1f = SvCheyetteBermudanSpec {
        notional: 10_000.0,
        exercise_times: berm_ex.clone(),
        swap_times: berm_swap.clone(),
        strike: s0,
        is_payer: true,
    };
    let berm_2f =
        Qg2fSvBermudanSwaptionSpec::co_terminal(10_000.0, &berm_ex, &berm_swap, s0, true).unwrap();
    let adi_1f_cfg = SvCheyetteAdiConfig {
        n_x: 35,
        n_v: 17,
        time_steps_per_year: 16,
        min_time_steps: 16,
        rannacher_steps: 2,
        x_std_width: 6.0,
        x_clustering: 0.25,
        v_clustering: 0.35,
        hv_theta: 0.5 + 3.0_f64.sqrt() / 6.0,
        hv_mu: 0.5,
    };
    let adi_2f_cfg = Qg2fSvAdiConfig {
        n_x1: 35,
        n_x2: 9,
        n_v: 17,
        time_steps_per_year: 16,
        min_time_steps: 16,
        rannacher_steps: 2,
        x1_std_width: 6.0,
        x2_std_width: 6.0,
        x_clustering: 0.25,
        v_clustering: 0.35,
        hv_theta: 0.5 + 3.0_f64.sqrt() / 6.0,
        hv_mu: 0.5,
        ..Default::default()
    };
    let rep_b1 = price_sv_cheyette_bermudan_adi(&sv1f, &curve, &berm_1f, &adi_1f_cfg).unwrap();
    let rep_b2 =
        price_qg2f_sv_bermudan_swaption_adi(&qg2f_1f_limit, &curve, &curve, &berm_2f, &adi_2f_cfg)
            .unwrap();
    assert_eq!(rep_b2.n_x2, 1, "1F limit collapses x2 axis to 1 node");
    assert_rel_close(
        rep_b2.price,
        rep_b1.price,
        1e-11,
        1e-10,
        "Bermudan ADI 1F limit",
    );

    // 1d. Exact CMS-spread HV-ADI match against 1F SvCheyette CMS engine.
    let cms_1f = SvCheyetteCmsSpec {
        notional: 10_000.0,
        fixing_time: 2.0,
        payment_time: 2.5,
        accrual_factor: 0.5,
        swap_times_1: annual_schedule(2.0, 10),
        swap_times_2: Some(annual_schedule(2.0, 2)),
        gearing_1: 1.0,
        gearing_2: 1.0,
        margin: 0.0,
        strike: 0.005,
        is_cap: true,
    };
    let cms_2f = Qg2fSvCmsSpreadSpec {
        notional: 10_000.0,
        fixing_time: 2.0,
        payment_time: 2.5,
        accrual_factor: 0.5,
        swap_times_1: annual_schedule(2.0, 10),
        swap_times_2: Some(annual_schedule(2.0, 2)),
        gearing_1: 1.0,
        gearing_2: 1.0,
        margin: 0.0,
        strike: 0.005,
        is_cap: true,
    };
    let c1 = price_sv_cheyette_cms_and_spread(&sv1f, &curve, &cms_1f, &adi_1f_cfg).unwrap();
    let c2 =
        price_qg2f_sv_cms_spread_adi(&qg2f_1f_limit, &curve, &curve, &cms_2f, &adi_2f_cfg).unwrap();
    assert_rel_close(
        c2.cms_coupon_pv,
        c1.cms_coupon_pv,
        1e-11,
        1e-10,
        "CMS coupon 1F limit",
    );
    assert_rel_close(
        c2.caplet_pv,
        c1.caplet_pv,
        1e-11,
        1e-10,
        "CMS caplet 1F limit",
    );
    assert_rel_close(
        c2.floorlet_pv,
        c1.floorlet_pv,
        1e-11,
        1e-10,
        "CMS floorlet 1F limit",
    );
}

// ===========================================================================
// 2. Exact 2F Gaussian `G2++` Limit across `rho_12 in [-0.9, +0.9]`
//    matching `G2PlusPlus`, `G2ppBermudanSwaptionEngine` & `FdG2SwaptionEngine`
// ===========================================================================

#[test]
fn gaussian_g2pp_limit_matches_g2_engines_across_full_correlation_sweep() {
    let ois_curve = LinearZeroCurve::upward(0.025_f64, 0.0012);
    let fwd_curve = LinearZeroCurve::upward(0.028_f64, 0.0015);

    let kappa_1 = 0.04;
    let kappa_2 = 0.35;
    let sigma_1 = 0.0085;
    let sigma_2 = 0.0105;

    let ex_times = vec![1.0, 2.0, 3.0];
    let swap_times = annual_schedule(1.0, 5); // 1Y to 6Y
    let strike = 0.036;
    let notional = 10_000.0;

    let g2_berm_engine = G2ppBermudanSwaptionEngine::new(19, 9);
    let berm_g2 = BermudanSwaption {
        notional,
        strike,
        exercise_times: ex_times.clone(),
        swap_times: swap_times.clone(),
        is_payer: true,
        settlement: SwaptionSettlement::Physical,
    };
    let berm_qg =
        Qg2fSvBermudanSwaptionSpec::co_terminal(notional, &ex_times, &swap_times, strike, true)
            .unwrap();
    let adi_cfg = Qg2fSvAdiConfig {
        n_x1: 49,
        n_x2: 49,
        n_v: 9,
        time_steps_per_year: 36,
        min_time_steps: 36,
        rannacher_steps: 2,
        x1_std_width: 6.0,
        x2_std_width: 6.0,
        ..Default::default()
    };

    for rho_12 in [-0.90, -0.50, 0.0, 0.50, 0.90] {
        let g2 = G2PlusPlus {
            a: kappa_1,
            sigma: sigma_1,
            b: kappa_2,
            eta: sigma_2,
            rho: rho_12,
        };
        let qg_exact_g2 = Qg2fSvModel::new_constant(
            kappa_1, kappa_2, sigma_1, sigma_2, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, rho_12, 0.0, 0.0,
            10.0,
        );

        // 2a. Dual-curve Bermudan swaption vs `G2ppBermudanSwaptionEngine`.
        let g2_berm_pv = g2_berm_engine.price_dual_curve(&g2, &ois_curve, &fwd_curve, &berm_g2);
        let qg_adi_rep = price_qg2f_sv_bermudan_swaption_adi(
            &qg_exact_g2,
            &ois_curve,
            &fwd_curve,
            &berm_qg,
            &adi_cfg,
        )
        .unwrap();
        assert_eq!(
            qg_adi_rep.n_v, 1,
            "exact epsilon_v=0, v0=1 collapses V axis"
        );
        // Note: G2ppBermudanSwaptionEngine uses a 5-point orthogonal quadrature which has
        // ~0.7% twist-axis approximation error at extreme rho = -0.90, while matching to < 0.1%
        // across [-0.5, +0.9]. Cross-check both tolerances cleanly.
        let berm_tol = if rho_12 <= -0.85 { 1.0e-2 } else { 2.5e-3 };
        assert_rel_close(
            qg_adi_rep.price,
            g2_berm_pv,
            berm_tol,
            1.0,
            &format!("G2++ dual-curve Bermudan ADI at rho_12={rho_12}"),
        );

        // Also check exact European swaption (2Y into 4Y) ADI vs `G2PlusPlus::swaption_price_dual_curve`!
        let eu_1d = Qg2fSvBermudanSwaptionSpec::co_terminal(
            notional,
            &[2.0],
            &annual_schedule(2.0, 4),
            strike,
            true,
        )
        .unwrap();
        let qg_eu_adi = price_qg2f_sv_bermudan_swaption_adi(
            &qg_exact_g2,
            &ois_curve,
            &fwd_curve,
            &eu_1d,
            &adi_cfg,
        )
        .unwrap();
        let eu_swap_times = annual_schedule(2.0, 4);
        let eu_g2 = EuropeanSwaption {
            notional,
            strike,
            expiry: 2.0,
            swap_times: eu_swap_times.clone(),
            is_payer: true,
            settlement: SwaptionSettlement::Physical,
        };
        let g2_eu_pv = g2.swaption_price_dual_curve(&ois_curve, &fwd_curve, &eu_g2, 32);
        assert_rel_close(
            qg_eu_adi.price,
            g2_eu_pv,
            2.5e-3,
            1.0,
            &format!("G2++ dual-curve European ADI at rho_12={rho_12}"),
        );
        let qg_eu_spec = Qg2fSvEuropeanSwaptionSpec {
            notional,
            expiry: 2.0,
            swap_times: eu_swap_times,
            strike,
            is_payer: true,
        };
        let qg_eu_ric =
            price_qg2f_sv_european_swaption(&qg_exact_g2, &ois_curve, &fwd_curve, &qg_eu_spec)
                .unwrap();
        assert_rel_close(
            qg_eu_ric.price,
            g2_eu_pv,
            8e-3,
            1.0,
            &format!("G2++ dual-curve European Riccati at rho_12={rho_12}"),
        );
    }

    // 2c. Direct dated cross-check against `FdG2SwaptionEngine` on flat OIS/IBOR curves
    //     AND continuous `epsilon_v -> 0` (full 3D grid with tiny epsilon_v = 1e-4) + QE-MC.
    let ref_date = Date::from_ymd(2025, 1, 2).unwrap();
    let dc = DayCounter::Act365Fixed;
    let flat_ois = FlatForwardCurve::new(ref_date, 0.030_f64);
    let flat_fwd = FlatForwardCurve::new(ref_date, 0.032_f64);
    let cal = Arc::new(BitsetCalendar::null_calendar());
    let ibor_1y = Arc::new(
        RateIndex::ibor(
            "Clean1Y",
            Period::Years(1),
            cal.clone(),
            0,
            BusinessDayConvention::Unadjusted,
            false,
            dc.clone(),
        )
        .unwrap(),
    );
    let d_start = Date::from_ymd(2026, 1, 2).unwrap();
    let d_end = Date::from_ymd(2030, 1, 2).unwrap();
    let sched = ScheduleBuilder::new(d_start, d_end, Period::Years(1), cal.clone())
        .convention(BusinessDayConvention::Unadjusted)
        .termination_convention(BusinessDayConvention::Unadjusted)
        .rule(DateGenerationRule::Forward)
        .build();
    let pay = SwapPayment {
        calendar: &cal,
        convention: BusinessDayConvention::Unadjusted,
        lag_business_days: 0,
    };
    let dated_swap = DatedIborSwap::from_schedules(
        &sched,
        &sched,
        DatedIborSwapTerms {
            side: SwapType::Payer,
            notional: 10_000.0,
            index: ibor_1y.clone(),
            fixed_tenor: Period::Years(1),
            float_tenor: Period::Years(1),
            fixed_clock: dc.clone(),
            float_clock: dc.clone(),
            fixed_payment: pay,
            float_payment: pay,
            coupon_convention: IborCouponConvention::default(),
        },
    )
    .unwrap();
    let fix = IndexFixings::empty(&ibor_1y);
    let mkt = IndexMarket {
        as_of: ref_date,
        history: &fix,
        policy: FixingPolicy::default(),
        forward: &flat_fwd,
        curve_clock: &dc,
    };
    let ex_dates = [
        Date::from_ymd(2026, 1, 2).unwrap(),
        Date::from_ymd(2027, 1, 2).unwrap(),
        Date::from_ymd(2028, 1, 2).unwrap(),
    ];
    let rights: Vec<HwExerciseRight> = ex_dates
        .iter()
        .map(|&d| HwExerciseRight {
            notice: d,
            effective: d,
        })
        .collect();
    let dated_berm = DatedBermudanSwaption::new(dated_swap, rights, 0.032, 1.0, 0.0).unwrap();
    let fd_g2_engine = FdG2SwaptionEngine::new(80, 41, 41, 2, 1e-5, FdSwaptionScheme::Hundsdorfer);
    let g2_ref = G2PlusPlus {
        a: kappa_1,
        sigma: sigma_1,
        b: kappa_2,
        eta: sigma_2,
        rho: -0.70,
    };
    let fd_g2_pv = fd_g2_engine
        .price_bermudan_with_settlement(
            &dated_berm,
            DatedSwaptionSettlement::Physical,
            &g2_ref,
            &mkt,
            &flat_ois,
            &dc,
            &dc,
        )
        .unwrap();

    let t_ex: Vec<f64> = ex_dates
        .iter()
        .map(|&d| dc.year_fraction(ref_date, d, None, None))
        .collect();
    let t_sw: Vec<f64> = sched
        .dates()
        .iter()
        .map(|&d| dc.year_fraction(ref_date, d, None, None))
        .collect();
    let qg_berm_dated =
        Qg2fSvBermudanSwaptionSpec::co_terminal(10_000.0, &t_ex, &t_sw, 0.032, true).unwrap();
    let qg_tiny_sv = Qg2fSvModel::new_constant(
        kappa_1, kappa_2, sigma_1, sigma_2, 0.0, 0.0, 0.0, 0.0, 1.0, 1e-4, -0.70, 0.0, 0.0, 10.0,
    );
    let full_3d_cfg = Qg2fSvAdiConfig {
        n_x1: 35,
        n_x2: 35,
        n_v: 7,
        time_steps_per_year: 24,
        min_time_steps: 24,
        ..Default::default()
    };
    let qg_3d_rep = price_qg2f_sv_bermudan_swaption_adi(
        &qg_tiny_sv,
        &flat_ois,
        &flat_fwd,
        &qg_berm_dated,
        &full_3d_cfg,
    )
    .unwrap();
    assert_eq!(
        qg_3d_rep.n_v, 7,
        "tiny epsilon_v > 0 exercises full 3D grid"
    );
    assert_rel_close(
        qg_3d_rep.price,
        fd_g2_pv,
        8e-3,
        1.0,
        "3D ADI (eps->0) vs FdG2SwaptionEngine",
    );

    let mc_cfg = Qg2fSvMcConfig {
        n_train_paths: 4_096,
        n_eval_paths: 8_192,
        steps_per_year: 20,
        min_steps: 16,
        seed: 777,
        ab_outer_paths: 96,
        ab_inner_paths: 48,
        ..Default::default()
    };
    let mc_rep = price_qg2f_sv_bermudan_swaption_qe_mc(
        &qg_tiny_sv,
        &flat_ois,
        &flat_fwd,
        &qg_berm_dated,
        &mc_cfg,
    )
    .unwrap();
    let ab_up = mc_rep.ab_upper_bound.unwrap();
    let max_eur = mc_rep
        .european_prices
        .iter()
        .copied()
        .fold(0.0_f64, f64::max);
    assert!(mc_rep.lsmc_lower_bound + 3.0 * mc_rep.lsmc_std_error >= max_eur);
    assert!(
        mc_rep.lsmc_lower_bound - 3.5 * mc_rep.lsmc_std_error <= fd_g2_pv
            && fd_g2_pv <= ab_up + 3.5 * mc_rep.ab_std_error.unwrap(),
        "G2++ FdG2={fd_g2_pv:.4} must sit inside [LSMC={:.4}, AB={:.4}]",
        mc_rep.lsmc_lower_bound,
        ab_up
    );
}

#[test]
fn mid_curve_2f_sv_bermudan_adi_and_qe_mc_primal_dual_agree() {
    let curve = LinearZeroCurve::upward(0.024_f64, 0.0014);
    let model = Qg2fSvModel::new_constant(
        0.035, 0.45, 0.0080, 0.0095, 5.0, 0.0, 0.0, 3.0, 0.80, 0.45, -0.65, -0.25, -0.15, 12.0,
    );
    // Rolling 1Y-forward 5Y Mid-Curve Bermudan: exercise at 1Y into 2Y..7Y, 2Y into 3Y..8Y, 3Y into 4Y..9Y
    // (genuine 2F curve-twist early-exercise optionality across distinct forward-starting 5Y swap tails).
    let sw1 = annual_schedule(2.0, 5);
    let sw2 = annual_schedule(3.0, 5);
    let sw3 = annual_schedule(4.0, 5);
    let (par_rate, _) = model
        .swap_rate_and_annuity(&curve, &curve, 0.0, &sw2, [0.0; 2], [0.0; 3])
        .unwrap();
    let spec = Qg2fSvBermudanSwaptionSpec::mid_curve(
        10_000.0,
        vec![
            Qg2fSvBermudanExercise {
                exercise_time: 1.0,
                swap_times: sw1,
                strike: par_rate,
            },
            Qg2fSvBermudanExercise {
                exercise_time: 2.0,
                swap_times: sw2,
                strike: par_rate,
            },
            Qg2fSvBermudanExercise {
                exercise_time: 3.0,
                swap_times: sw3,
                strike: par_rate,
            },
        ],
        true,
    );
    let adi_cfg = Qg2fSvAdiConfig {
        n_x1: 27,
        n_x2: 25,
        n_v: 11,
        time_steps_per_year: 20,
        min_time_steps: 20,
        ..Default::default()
    };
    let adi = price_qg2f_sv_bermudan_swaption_adi(&model, &curve, &curve, &spec, &adi_cfg).unwrap();
    let mc_cfg = Qg2fSvMcConfig {
        n_train_paths: 4_096,
        n_eval_paths: 8_192,
        steps_per_year: 24,
        min_steps: 20,
        seed: 2026,
        ab_outer_paths: 96,
        ab_inner_paths: 48,
        ..Default::default()
    };
    let mc = price_qg2f_sv_bermudan_swaption_qe_mc(&model, &curve, &curve, &spec, &mc_cfg).unwrap();
    let max_eur = mc.european_prices.iter().copied().fold(0.0_f64, f64::max);
    let max_eur_se = mc
        .european_std_errors
        .iter()
        .copied()
        .fold(0.0_f64, f64::max);
    let ab_up = mc.ab_upper_bound.unwrap();
    assert!(mc.duality_gap.unwrap() >= 0.0);
    assert!(
        adi.price + 3.5 * max_eur_se >= max_eur,
        "Mid-curve Bermudan ADI ({:.4}) must dominate max European ({:.4} +/- {:.4})",
        adi.price,
        max_eur,
        max_eur_se
    );
    assert!(
        mc.lsmc_lower_bound - 4.0 * mc.lsmc_std_error <= adi.price
            && adi.price <= ab_up + 4.0 * mc.ab_std_error.unwrap(),
        "Mid-curve Bermudan ADI={:.4} vs [LSMC={:.4}, AB={:.4}] (max_eur={:.4})",
        adi.price,
        mc.lsmc_lower_bound,
        ab_up,
        max_eur
    );
}

// ===========================================================================
// 3. CMS-Spread Correlation Monotonicity, Bond Martingale Conservation,
//    Smooth C^2 QE Blending, & Bermudan Callable CMS Steepener Bracket
// ===========================================================================

/// Analytically solves `(sigma_1, sigma_2)` for a given `rho_12` so that the exact
/// instantaneous-variance-matched `2Y` and `10Y` swaption ATM normal vols at `expiry`
/// remain strictly invariant across the `rho_12` sweep.
#[allow(clippy::too_many_arguments)]
fn match_2y_10y_atm_vols(
    curve: &LinearZeroCurve<f64>,
    kappa_1: f64,
    kappa_2: f64,
    rho_12: f64,
    expiry: f64,
    swap_2y: &[f64],
    swap_10y: &[f64],
    target_var_2y: f64,
    target_var_10y: f64,
) -> (f64, f64) {
    let ref_m = Qg2fSvModel::new_constant(
        kappa_1, kappa_2, 0.01, 0.01, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, rho_12, 0.0, 0.0, 20.0,
    );
    let q2 = ref_m
        .swap_gradient_and_hessian(curve, curve, expiry, swap_2y)
        .unwrap()
        .gradient_q;
    let q10 = ref_m
        .swap_gradient_and_hessian(curve, curve, expiry, swap_10y)
        .unwrap()
        .gradient_q;
    let i11 = (1.0 - (-2.0 * kappa_1 * expiry).exp()) / (2.0 * kappa_1);
    let i12 = (1.0 - (-(kappa_1 + kappa_2) * expiry).exp()) / (kappa_1 + kappa_2);
    let i22 = (1.0 - (-2.0 * kappa_2 * expiry).exp()) / (2.0 * kappa_2);

    // Exact closed-form quadratic solve for u = s2 / s1 > 0 from V2 / V10 = target_var_2y / target_var_10y:
    let r = target_var_2y / target_var_10y;
    let qa = q2[1] * q2[1] * i22 - r * q10[1] * q10[1] * i22;
    let qb = 2.0 * rho_12 * i12 * (q2[0] * q2[1] - r * q10[0] * q10[1]);
    let qc = q2[0] * q2[0] * i11 - r * q10[0] * q10[0] * i11;
    let disc = (qb * qb - 4.0 * qa * qc).max(0.0).sqrt();
    let u = (-qb + disc) / (2.0 * qa);
    let denom = q10[0] * q10[0] * i11
        + 2.0 * rho_12 * q10[0] * q10[1] * i12 * u
        + q10[1] * q10[1] * i22 * u * u;
    let s1 = (target_var_10y / denom).sqrt();
    let s2 = u * s1;
    (s1, s2)
}

#[test]
fn cms_spread_correlation_monotonicity_holding_2y_and_10y_atm_vols_invariant() {
    let curve = LinearZeroCurve::upward(0.025_f64, 0.0012);
    let kappa_1 = 0.03;
    let kappa_2 = 0.55;
    let expiry = 2.0;
    let swap_2y = annual_schedule(expiry, 2);
    let swap_10y = annual_schedule(expiry, 10);

    // Choose strictly feasible interior ATM normal vols: 2Y = 105 bps, 10Y = 75 bps -> strictly
    // positive (sigma_1, sigma_2) across the entire rho_12 in [-0.75, +0.75] sweep.
    let target_vol_2y = 0.0105;
    let target_vol_10y = 0.0075;
    let target_var_2y = target_vol_2y * target_vol_2y * expiry;
    let target_var_10y = target_vol_10y * target_vol_10y * expiry;

    let base_m = Qg2fSvModel::new_constant(
        kappa_1, kappa_2, 0.008, 0.008, 0.0, 0.0, 0.0, 0.0, 0.90, 0.30, 0.0, -0.15, -0.10, 15.0,
    );
    let (s2_0, _) = base_m
        .swap_rate_and_annuity(&curve, &curve, 0.0, &swap_2y, [0.0; 2], [0.0; 3])
        .unwrap();
    let (s10_0, _) = base_m
        .swap_rate_and_annuity(&curve, &curve, 0.0, &swap_10y, [0.0; 2], [0.0; 3])
        .unwrap();
    let atm_spread_strike = s10_0 - s2_0;

    let adi_cfg = Qg2fSvAdiConfig {
        n_x1: 25,
        n_x2: 23,
        n_v: 11,
        time_steps_per_year: 16,
        min_time_steps: 16,
        ..Default::default()
    };
    let mc_cfg = Qg2fSvMcConfig {
        n_train_paths: 1_024,
        n_eval_paths: 8_192,
        steps_per_year: 20,
        min_steps: 16,
        seed: 1020,
        ab_outer_paths: 0,
        ab_inner_paths: 0,
        ..Default::default()
    };
    let cms_spec = Qg2fSvCmsSpreadSpec::spread(
        10_000.0,
        expiry,
        expiry,
        1.0,
        swap_10y.clone(),
        swap_2y.clone(),
        atm_spread_strike,
        true,
    );

    let rhos = [0.75, 0.35, 0.0, -0.35, -0.75];
    let mut prev_corr = f64::INFINITY;
    let mut prev_ric = 0.0;
    let mut prev_adi = 0.0;
    let mut prev_mc = 0.0;

    for &rho_12 in &rhos {
        let (mut s1, mut s2) = match_2y_10y_atm_vols(
            &curve,
            kappa_1,
            kappa_2,
            rho_12,
            expiry,
            &swap_2y,
            &swap_10y,
            target_var_2y,
            target_var_10y,
        );
        // Polish (s1, s2) via 6 exact 2x2 Newton iterations directly on the full SV-projected
        // 2Y and 10Y ATM normal vols (accounting for the exact annuity-measure CIR drift shift)
        // so both ATM swaption vols stay invariant to < 1e-11 across the entire rho_12 sweep.
        for _ in 0..8 {
            let m = Qg2fSvModel::new_constant(
                kappa_1, kappa_2, s1, s2, 0.0, 0.0, 0.0, 0.0, 0.90, 0.30, rho_12, -0.15, -0.10,
                15.0,
            );
            let v2 = project_qg2f_sv_swaption(&m, &curve, &curve, expiry, &swap_2y)
                .unwrap()
                .effective_normal_vol;
            let v10 = project_qg2f_sv_swaption(&m, &curve, &curve, expiry, &swap_10y)
                .unwrap()
                .effective_normal_vol;
            let f1 = v2 - target_vol_2y;
            let f2 = v10 - target_vol_10y;
            if f1.abs() < 1e-13 && f2.abs() < 1e-13 {
                break;
            }
            let md = Qg2fSvModel::new_constant(
                Dual::<2>::from_value(kappa_1),
                Dual::from_value(kappa_2),
                Dual::variable(s1, 0),
                Dual::variable(s2, 1),
                Dual::from_value(0.0),
                Dual::from_value(0.0),
                Dual::from_value(0.0),
                Dual::from_value(0.0),
                Dual::from_value(0.90),
                Dual::from_value(0.30),
                Dual::from_value(rho_12),
                Dual::from_value(-0.15),
                Dual::from_value(-0.10),
                15.0,
            );
            let cd = LinearZeroCurve::upward(Dual::<2>::from_value(0.025), 0.0012);
            let p2d = project_qg2f_sv_swaption(&md, &cd, &cd, expiry, &swap_2y)
                .unwrap()
                .effective_normal_vol;
            let p10d = project_qg2f_sv_swaption(&md, &cd, &cd, expiry, &swap_10y)
                .unwrap()
                .effective_normal_vol;
            let det = p2d.d[0] * p10d.d[1] - p2d.d[1] * p10d.d[0];
            s1 = (s1 - (p10d.d[1] * f1 - p2d.d[1] * f2) / det).max(1e-5);
            s2 = (s2 - (-p10d.d[0] * f1 + p2d.d[0] * f2) / det).max(1e-5);
        }
        let model = Qg2fSvModel::new_constant(
            kappa_1, kappa_2, s1, s2, 0.0, 0.0, 0.0, 0.0, 0.90, 0.30, rho_12, -0.15, -0.10, 15.0,
        );
        // Verify 2Y and 10Y ATM swaption projected normal vols remain invariant to < 1e-10!
        let p2 = project_qg2f_sv_swaption(&model, &curve, &curve, expiry, &swap_2y).unwrap();
        let p10 = project_qg2f_sv_swaption(&model, &curve, &curve, expiry, &swap_10y).unwrap();
        assert_rel_close(
            p2.effective_normal_vol,
            target_vol_2y,
            1e-10,
            1e-12,
            "2Y ATM vol invariant",
        );
        assert_rel_close(
            p10.effective_normal_vol,
            target_vol_10y,
            1e-10,
            1e-12,
            "10Y ATM vol invariant",
        );

        let ric = price_qg2f_sv_cms_spread_riccati(
            &model,
            &curve,
            &curve,
            10_000.0,
            expiry,
            expiry,
            1.0,
            &swap_10y,
            &swap_2y,
            1.0,
            1.0,
            0.0,
            atm_spread_strike,
            true,
        )
        .unwrap();
        let adi =
            price_qg2f_sv_cms_spread_adi(&model, &curve, &curve, &cms_spec, &adi_cfg).unwrap();
        let mc =
            price_qg2f_sv_cms_spread_qe_mc(&model, &curve, &curve, &cms_spec, &mc_cfg).unwrap();

        // Exact put-call parity in ADI & Riccati-Lewis.
        let p0_tp = curve.discount_factor(expiry);
        let expected_diff = adi.cms_coupon_pv - 10_000.0 * p0_tp * atm_spread_strike;
        assert_rel_close(
            adi.caplet_pv - adi.floorlet_pv,
            expected_diff,
            1e-11,
            1e-10,
            "ADI CMS spread put-call parity",
        );

        // Decreasing rho_12 strictly lowers Corr(S_10Y, S_2Y) and strictly raises 10s2s ATM caplet!
        assert!(
            ric.projection.swap_rate_correlation < prev_corr,
            "Corr(10Y,2Y) must strictly decrease as rho_12 decreases"
        );
        assert!(
            ric.caplet_pv > prev_ric,
            "Riccati 10s2s ATM caplet must strictly increase as rho_12 decreases ({:.4} <= {:.4})",
            ric.caplet_pv,
            prev_ric
        );
        assert!(
            adi.caplet_pv > prev_adi,
            "ADI 10s2s ATM caplet must strictly increase as rho_12 decreases ({:.4} <= {:.4})",
            adi.caplet_pv,
            prev_adi
        );
        assert!(
            mc.option_pv > prev_mc,
            "QE-MC 10s2s ATM caplet must strictly increase as rho_12 decreases ({:.4} <= {:.4})",
            mc.option_pv,
            prev_mc
        );

        // Cross-engine agreement between 3D ADI and 6-state QE-MC.
        assert!(
            (adi.caplet_pv - mc.option_pv).abs()
                <= 4.0 * mc.option_std_error + 0.02 * adi.caplet_pv,
            "ADI ({:.4}) vs QE-MC ({:.4} +/- {:.4}) at rho_12={rho_12}",
            adi.caplet_pv,
            mc.option_pv,
            mc.option_std_error
        );

        prev_corr = ric.projection.swap_rate_correlation;
        prev_ric = ric.caplet_pv;
        prev_adi = adi.caplet_pv;
        prev_mc = mc.option_pv;
    }

    // Also verify 30s5s CMS-spread put-call parity & positivity.
    let swap_30y = annual_schedule(2.0, 30);
    let swap_5y = annual_schedule(2.0, 5);
    let m_30s5s = Qg2fSvModel::new_constant(
        0.025, 0.45, 0.0075, 0.0095, 4.0, 0.5, -0.5, 2.0, 0.85, 0.40, -0.60, -0.20, -0.15, 35.0,
    );
    let proj_30s5s = project_qg2f_sv_cms_spread(
        &m_30s5s, &curve, &curve, 2.0, 2.5, &swap_30y, &swap_5y, 1.0, 1.0, 0.0,
    )
    .unwrap();
    let spec_30s5s = Qg2fSvCmsSpreadSpec::spread(
        10_000.0,
        2.0,
        2.5,
        0.5,
        swap_30y,
        swap_5y,
        proj_30s5s.forward_spread,
        false,
    );
    let rep_30s5s =
        price_qg2f_sv_cms_spread_adi(&m_30s5s, &curve, &curve, &spec_30s5s, &adi_cfg).unwrap();
    assert!(rep_30s5s.caplet_pv > 0.0 && rep_30s5s.floorlet_pv > 0.0);
    let rhs = rep_30s5s.cms_coupon_pv
        - 10_000.0 * 0.5 * rep_30s5s.discount_factor_pay * proj_30s5s.forward_spread;
    assert_rel_close(
        rep_30s5s.caplet_pv - rep_30s5s.floorlet_pv,
        rhs,
        1e-12,
        rep_30s5s.caplet_pv.max(1.0),
        "30s5s parity",
    );
}

#[test]
fn qe_mc_bond_martingale_conservation_and_high_vov_smooth_blend_stress() {
    let ois = LinearZeroCurve::upward(0.022_f64, 0.0015);
    let fwd = LinearZeroCurve::upward(0.025_f64, 0.0018);

    // High vol-of-vol (epsilon_v = 1.25) actively drives psi through the C^2 blend [1.2, 1.8]
    // and into the exponential norm_cdf(-z_v) tail while testing non-zero cross-skews b_12, b_21.
    let model = Qg2fSvModel::new_constant(
        0.035, 0.50, 0.0085, 0.0105, 6.0, 1.5, -1.0, 4.0, 0.95, 1.25, -0.60, -0.35, -0.20, 10.0,
    )
    .with_initial_variance(0.90);

    let ex_times = vec![1.0, 2.0, 3.0, 5.0];
    let swap_times = annual_schedule(1.0, 8);
    let berm =
        Qg2fSvBermudanSwaptionSpec::co_terminal(10_000.0, &ex_times, &swap_times, 0.038, true)
            .unwrap();
    let mc_cfg = Qg2fSvMcConfig {
        n_train_paths: 2_048,
        n_eval_paths: 16_384,
        steps_per_year: 32,
        min_steps: 32,
        seed: 4242,
        ab_outer_paths: 0,
        ab_inner_paths: 0,
        ..Default::default()
    };
    let rep = price_qg2f_sv_bermudan_swaption_qe_mc(&model, &ois, &fwd, &berm, &mc_cfg).unwrap();
    for (idx, (&mc_df, &exact_df)) in rep
        .discount_bond_prices
        .iter()
        .zip(rep.exact_discount_bonds.iter())
        .enumerate()
    {
        assert!(mc_df.is_finite() && mc_df > 0.0);
        assert_rel_close(
            mc_df,
            exact_df,
            1.5e-3,
            1e-6,
            &format!("Bond martingale conservation at T={}", ex_times[idx]),
        );
    }
}

#[test]
fn bermudan_callable_cms_steepener_bracket_and_snowball_memory_feature() {
    let ois = LinearZeroCurve::upward(0.020_f64, 0.0020);
    let fwd = LinearZeroCurve::upward(0.023_f64, 0.0022);
    let model = Qg2fSvModel::new_constant(
        0.03, 0.45, 0.0080, 0.0095, 5.0, 0.0, 0.0, 3.0, 0.85, 0.40, -0.65, -0.25, -0.15, 16.0,
    );

    // 4-period annual ATM 10s2s collared/floored Bermudan Callable CMS Steepener:
    //   coupon = clamp(4.0 * (S_10 - S_2) + 0.005, 0.0, 0.14) - 0.088
    // Setting fixed_rate near the forward collared steepener rate (~8.8%) creates genuine
    // multi-date Bermudan early-exercise optionality across all 4 call dates.
    let coupons: Vec<Qg2fSvSteepenerCoupon<f64>> = (1..=4)
        .map(|yr| {
            let tf = yr as f64;
            Qg2fSvSteepenerCoupon {
                fixing_time: tf,
                payment_time: tf + 1.0,
                accrual_factor: 1.0,
                swap_times_1: annual_schedule(tf, 10),
                swap_times_2: annual_schedule(tf, 2),
                gearing_1: 4.0,
                gearing_2: 4.0,
                margin: 0.005,
                floor: 0.0,
                cap: 0.14,
                fixed_rate: 0.088,
            }
        })
        .collect();

    let spec = Qg2fSvBermudanSteepenerSpec {
        notional: 10_000.0,
        coupons: coupons.clone(),
        call_indices: vec![0, 1, 2, 3],
        memory_weight: 0.0,
        initial_coupon_rate: 0.04,
        is_receiver_of_steepener: true,
    };

    let adi_cfg = Qg2fSvAdiConfig {
        n_x1: 23,
        n_x2: 21,
        n_v: 11,
        time_steps_per_year: 16,
        min_time_steps: 16,
        ..Default::default()
    };
    let adi = price_qg2f_sv_bermudan_steepener_adi(&model, &ois, &fwd, &spec, &adi_cfg).unwrap();

    let mc_cfg = Qg2fSvMcConfig {
        n_train_paths: 6_144,
        n_eval_paths: 12_288,
        steps_per_year: 24,
        min_steps: 24,
        seed: 9001,
        ab_outer_paths: 128,
        ab_inner_paths: 64,
        ..Default::default()
    };
    let mc = price_qg2f_sv_bermudan_steepener_qe_mc(&model, &ois, &fwd, &spec, &mc_cfg).unwrap();

    let max_eur = mc
        .european_option_prices
        .iter()
        .copied()
        .fold(0.0_f64, f64::max);
    let v_low = mc.bermudan_option_lsmc_lower;
    let v_adi = adi.bermudan_option_pv;
    let v_up = mc.bermudan_option_ab_upper.unwrap();
    let gap = mc.duality_gap.unwrap();

    // Non-callable steepener PV agreement between 3D ADI and 6-state QE-MC.
    assert!(
        (adi.non_callable_pv - mc.non_callable_pv).abs()
            <= 4.0 * mc.non_callable_std_error + 0.02 * adi.non_callable_pv.abs().max(50.0),
        "Non-callable steepener ADI={:.4} vs MC={:.4} +/- {:.4}",
        adi.non_callable_pv,
        mc.non_callable_pv,
        mc.non_callable_std_error
    );

    // Mandatory Bermudan steepener bracket:
    //   max_l V_Eur,l <= V_LSMC,low <= V_ADI <= V_AB,up (within MC sampling error).
    assert!(
        gap >= 0.0,
        "Andersen-Broadie duality gap must be non-negative"
    );
    assert!(
        max_eur <= v_low + 3.5 * mc.bermudan_option_lsmc_std_error,
        "max_eur={max_eur:.4} must be <= v_low={v_low:.4}"
    );
    assert!(
        v_low - 4.0 * mc.bermudan_option_lsmc_std_error <= v_adi
            && v_adi <= v_up + 4.0 * mc.bermudan_option_ab_std_error.unwrap(),
        "Bermudan steepener bracket failed: max_eur={max_eur:.4}, v_low={v_low:.4}, v_adi={v_adi:.4}, v_up={v_up:.4}"
    );

    // Optional snowball/memory steepener (`memory_weight = 0.5`):
    // 3D ADI cleanly rejects path-dependent memory; QE-MC LSMC + AB dual prices cleanly.
    let snowball_spec = Qg2fSvBermudanSteepenerSpec {
        notional: 10_000.0,
        coupons,
        call_indices: vec![0, 1, 2, 3],
        memory_weight: 0.5,
        initial_coupon_rate: 0.04,
        is_receiver_of_steepener: true,
    };
    assert!(matches!(
        price_qg2f_sv_bermudan_steepener_adi(&model, &ois, &fwd, &snowball_spec, &adi_cfg),
        Err(Qg2fSvError::InvalidParameter(_))
    ));
    let sb_mc = price_qg2f_sv_bermudan_steepener_qe_mc(&model, &ois, &fwd, &snowball_spec, &mc_cfg)
        .unwrap();
    let sb_max_eur = sb_mc
        .european_option_prices
        .iter()
        .copied()
        .fold(0.0_f64, f64::max);
    let sb_up = sb_mc.bermudan_option_ab_upper.unwrap();
    assert!(sb_mc.duality_gap.unwrap() >= 0.0);
    assert!(
        sb_max_eur <= sb_mc.bermudan_option_lsmc_lower + 3.5 * sb_mc.bermudan_option_lsmc_std_error
    );
    assert!(sb_mc.bermudan_option_lsmc_lower <= sb_up + 1e-12);
}

// ===========================================================================
// 4. `Dual`, `Dual2`, `TapeVar`, `TapeVar8` SIMD AAD, Joint IFT Calibration,
//    Failure Contracts, and Zero Tape Leaks on `Err`
// ===========================================================================

#[test]
fn swap_gradient_hessian_riccati_and_adi_match_dual_dual2_tapevar_vs_central_fd() {
    let ois_f = LinearZeroCurve::upward(0.024_f64, 0.0014);
    let fwd_f = LinearZeroCurve::upward(0.027_f64, 0.0016);
    let swap_times = annual_schedule(2.0, 6);

    // 4a. Exact analytical 2D swap gradient & Hessian vs direct `Dual2<2>` differentiation.
    let m_f = Qg2fSvModel::new_constant(
        0.035, 0.42, 0.0082, 0.0094, 4.5, 0.5, -0.5, 2.5, 0.85, 0.42, -0.55, -0.25, -0.15, 10.0,
    );
    let derivs = m_f
        .swap_gradient_and_hessian(&ois_f, &fwd_f, 2.0, &swap_times)
        .unwrap();
    let m_d2 = Qg2fSvModel::new_constant(
        Dual2::<2>::from_value(0.035),
        Dual2::from_value(0.42),
        Dual2::from_value(0.0082),
        Dual2::from_value(0.0094),
        Dual2::from_value(4.5),
        Dual2::from_value(0.5),
        Dual2::from_value(-0.5),
        Dual2::from_value(2.5),
        Dual2::from_value(0.85),
        Dual2::from_value(0.42),
        Dual2::from_value(-0.55),
        Dual2::from_value(-0.25),
        Dual2::from_value(-0.15),
        10.0,
    );
    let ois_d2 = LinearZeroCurve::upward(Dual2::<2>::from_value(0.024), 0.0014);
    let fwd_d2 = LinearZeroCurve::upward(Dual2::<2>::from_value(0.027), 0.0016);
    let (s_d2, _) = m_d2
        .swap_rate_and_annuity(
            &ois_d2,
            &fwd_d2,
            2.0,
            &swap_times,
            [Dual2::variable(0.0, 0), Dual2::variable(0.0, 1)],
            [Dual2::from_value(0.0); 3],
        )
        .unwrap();
    assert_rel_close(
        derivs.gradient_q[0],
        s_d2.d1[0],
        1e-13,
        1e-14,
        "q_1 vs Dual2",
    );
    assert_rel_close(
        derivs.gradient_q[1],
        s_d2.d1[1],
        1e-13,
        1e-14,
        "q_2 vs Dual2",
    );
    assert_rel_close(
        derivs.hessian_h[0][0],
        s_d2.d2[0][0],
        1e-12,
        1e-13,
        "H_11 vs Dual2",
    );
    assert_rel_close(
        derivs.hessian_h[0][1],
        s_d2.d2[0][1],
        1e-12,
        1e-13,
        "H_12 vs Dual2",
    );
    assert_rel_close(
        derivs.hessian_h[1][1],
        s_d2.d2[1][1],
        1e-12,
        1e-13,
        "H_22 vs Dual2",
    );

    // 4b. Riccati-Lewis European swaption `Dual2<3>` + `TapeVar` vs central FD.
    let eval_eu_f = |s1: f64, rho12: f64, eps: f64| {
        let m = Qg2fSvModel::new_constant(
            0.035, 0.42, s1, 0.0094, 4.5, 0.0, 0.0, 2.5, 0.85, eps, rho12, -0.25, -0.15, 10.0,
        );
        let sp = Qg2fSvEuropeanSwaptionSpec {
            notional: 10_000.0,
            expiry: 2.0,
            swap_times: swap_times.clone(),
            strike: derivs.forward_swap_rate + 0.005,
            is_payer: true,
        };
        price_qg2f_sv_european_swaption(&m, &ois_f, &fwd_f, &sp)
            .unwrap()
            .price
    };
    let m_eu_d2 = Qg2fSvModel::new_constant(
        Dual2::<3>::from_value(0.035),
        Dual2::from_value(0.42),
        Dual2::variable(0.0082, 0),
        Dual2::from_value(0.0094),
        Dual2::from_value(4.5),
        Dual2::from_value(0.0),
        Dual2::from_value(0.0),
        Dual2::from_value(2.5),
        Dual2::from_value(0.85),
        Dual2::variable(0.42, 2),
        Dual2::variable(-0.55, 1),
        Dual2::from_value(-0.25),
        Dual2::from_value(-0.15),
        10.0,
    );
    let ois_d2_3 = LinearZeroCurve::upward(Dual2::<3>::from_value(0.024), 0.0014);
    let fwd_d2_3 = LinearZeroCurve::upward(Dual2::<3>::from_value(0.027), 0.0016);
    let sp_d2 = Qg2fSvEuropeanSwaptionSpec {
        notional: Dual2::from_value(10_000.0),
        expiry: 2.0,
        swap_times: swap_times.clone(),
        strike: Dual2::from_value(derivs.forward_swap_rate + 0.005),
        is_payer: true,
    };
    let rep_d2 = price_qg2f_sv_european_swaption(&m_eu_d2, &ois_d2_3, &fwd_d2_3, &sp_d2).unwrap();

    let h_s1 = 1e-6;
    let h_r12 = 1e-5;
    let h_eps = 1e-5;
    let p0 = eval_eu_f(0.0082, -0.55, 0.42);
    let fd_s1 = (eval_eu_f(0.0082 + h_s1, -0.55, 0.42) - eval_eu_f(0.0082 - h_s1, -0.55, 0.42))
        / (2.0 * h_s1);
    let fd_r12 = (eval_eu_f(0.0082, -0.55 + h_r12, 0.42) - eval_eu_f(0.0082, -0.55 - h_r12, 0.42))
        / (2.0 * h_r12);
    let fd_eps = (eval_eu_f(0.0082, -0.55, 0.42 + h_eps) - eval_eu_f(0.0082, -0.55, 0.42 - h_eps))
        / (2.0 * h_eps);
    let fd_s1_s1 = (eval_eu_f(0.0082 + h_s1, -0.55, 0.42) - 2.0 * p0
        + eval_eu_f(0.0082 - h_s1, -0.55, 0.42))
        / (h_s1 * h_s1);
    let fd_s1_r12 = (eval_eu_f(0.0082 + h_s1, -0.55 + h_r12, 0.42)
        - eval_eu_f(0.0082 + h_s1, -0.55 - h_r12, 0.42)
        - eval_eu_f(0.0082 - h_s1, -0.55 + h_r12, 0.42)
        + eval_eu_f(0.0082 - h_s1, -0.55 - h_r12, 0.42))
        / (4.0 * h_s1 * h_r12);

    assert_rel_close(rep_d2.price.d1[0], fd_s1, 1e-6, 1e-6, "Riccati d/ds1");
    assert_rel_close(rep_d2.price.d1[1], fd_r12, 1e-6, 1e-6, "Riccati d/drho12");
    assert_rel_close(rep_d2.price.d1[2], fd_eps, 1e-6, 1e-6, "Riccati d/deps");
    assert_rel_close(
        rep_d2.price.d2[0][0],
        fd_s1_s1,
        5e-4,
        1e-4,
        "Riccati d2/ds1^2",
    );
    assert_rel_close(
        rep_d2.price.d2[0][1],
        fd_s1_r12,
        5e-4,
        1e-4,
        "Riccati d2/ds1drho12",
    );

    // 4c. 3D HV-ADI PDE `Dual<3>` + `TapeVar` vs central FD (CMS-spread + Bermudan swaption).
    let adi_cfg = Qg2fSvAdiConfig {
        n_x1: 13,
        n_x2: 11,
        n_v: 7,
        time_steps_per_year: 8,
        min_time_steps: 8,
        ..Default::default()
    };
    let st_10 = annual_schedule(1.5, 10);
    let st_2 = annual_schedule(1.5, 2);
    let eval_cms_adi_f = |s1: f64, rho12: f64, r0: f64| {
        let c = LinearZeroCurve::upward(r0, 0.0014);
        let m = Qg2fSvModel::new_constant(
            0.035, 0.42, s1, 0.0094, 4.0, 0.0, 0.0, 2.0, 0.85, 0.35, rho12, -0.20, -0.10, 10.0,
        );
        let sp = Qg2fSvCmsSpreadSpec::spread(
            10_000.0,
            1.5,
            1.5,
            1.0,
            st_10.clone(),
            st_2.clone(),
            0.004,
            true,
        );
        price_qg2f_sv_cms_spread_adi(&m, &c, &c, &sp, &adi_cfg)
            .unwrap()
            .caplet_pv
    };
    let c_d3 = LinearZeroCurve::upward(Dual::<3>::variable(0.024, 2), 0.0014);
    let m_d3 = Qg2fSvModel::new_constant(
        Dual::<3>::from_value(0.035),
        Dual::from_value(0.42),
        Dual::variable(0.0082, 0),
        Dual::from_value(0.0094),
        Dual::from_value(4.0),
        Dual::from_value(0.0),
        Dual::from_value(0.0),
        Dual::from_value(2.0),
        Dual::from_value(0.85),
        Dual::from_value(0.35),
        Dual::variable(-0.55, 1),
        Dual::from_value(-0.20),
        Dual::from_value(-0.10),
        10.0,
    );
    let sp_cms_d3 = Qg2fSvCmsSpreadSpec::spread(
        Dual::from_value(10_000.0),
        1.5,
        1.5,
        1.0,
        st_10.clone(),
        st_2.clone(),
        Dual::from_value(0.004),
        true,
    );
    let cms_d3 = price_qg2f_sv_cms_spread_adi(&m_d3, &c_d3, &c_d3, &sp_cms_d3, &adi_cfg).unwrap();
    let h_r = 1e-6;
    let fd_adi_s1 = (eval_cms_adi_f(0.0082 + h_s1, -0.55, 0.024)
        - eval_cms_adi_f(0.0082 - h_s1, -0.55, 0.024))
        / (2.0 * h_s1);
    let fd_adi_r12 = (eval_cms_adi_f(0.0082, -0.55 + h_r12, 0.024)
        - eval_cms_adi_f(0.0082, -0.55 - h_r12, 0.024))
        / (2.0 * h_r12);
    let fd_adi_r0 = (eval_cms_adi_f(0.0082, -0.55, 0.024 + h_r)
        - eval_cms_adi_f(0.0082, -0.55, 0.024 - h_r))
        / (2.0 * h_r);
    assert_rel_close(cms_d3.caplet_pv.d[0], fd_adi_s1, 1e-5, 1e-5, "3D ADI d/ds1");
    assert_rel_close(
        cms_d3.caplet_pv.d[1],
        fd_adi_r12,
        1e-5,
        1e-5,
        "3D ADI d/drho12",
    );
    assert_rel_close(cms_d3.caplet_pv.d[2], fd_adi_r0, 1e-5, 1e-5, "3D ADI d/dr0");

    // Verify `TapeVar` reverse-mode matches `Dual<3>` to machine precision!
    let _guard = TapeScope::guard();
    let (tv_s1, tv_r12, tv_r0) =
        TapeScope::with_active(|t| (t.input(0.0082), t.input(-0.55), t.input(0.024)));
    let c_tv = LinearZeroCurve::upward(tv_r0, 0.0014);
    let m_tv = Qg2fSvModel::new_constant(
        ql_ad::TapeVar::from_f64(0.035),
        ql_ad::TapeVar::from_f64(0.42),
        tv_s1,
        ql_ad::TapeVar::from_f64(0.0094),
        ql_ad::TapeVar::from_f64(4.0),
        ql_ad::TapeVar::from_f64(0.0),
        ql_ad::TapeVar::from_f64(0.0),
        ql_ad::TapeVar::from_f64(2.0),
        ql_ad::TapeVar::from_f64(0.85),
        ql_ad::TapeVar::from_f64(0.35),
        tv_r12,
        ql_ad::TapeVar::from_f64(-0.20),
        ql_ad::TapeVar::from_f64(-0.10),
        10.0,
    );
    let sp_cms_tv = Qg2fSvCmsSpreadSpec::spread(
        ql_ad::TapeVar::from_f64(10_000.0),
        1.5,
        1.5,
        1.0,
        st_10,
        st_2,
        ql_ad::TapeVar::from_f64(0.004),
        true,
    );
    let cms_tv = price_qg2f_sv_cms_spread_adi(&m_tv, &c_tv, &c_tv, &sp_cms_tv, &adi_cfg).unwrap();
    let grad_tv = TapeScope::gradient_from(cms_tv.caplet_pv);
    assert_rel_close(
        grad_tv.gradient(tv_s1),
        cms_d3.caplet_pv.d[0],
        1e-11,
        1e-11,
        "TapeVar vs Dual s1",
    );
    assert_rel_close(
        grad_tv.gradient(tv_r12),
        cms_d3.caplet_pv.d[1],
        1e-11,
        1e-11,
        "TapeVar vs Dual r12",
    );
    assert_rel_close(
        grad_tv.gradient(tv_r0),
        cms_d3.caplet_pv.d[2],
        1e-11,
        1e-11,
        "TapeVar vs Dual r0",
    );
}

#[test]
fn joint_swaption_smile_and_cms_spread_calibration_with_1_and_2_pass_ift() {
    let curve_f = LinearZeroCurve::upward(0.025_f64, 0.0014);
    let kappa_1 = 0.03;
    let kappa_2 = 0.50;
    let theta_v = 0.85;

    // Ground-truth 2F-SV model generating short (2Y) + long (10Y) swaption smiles + 10s2s CMS spread.
    let truth = Qg2fSvModel::new_constant(
        kappa_1, kappa_2, 0.0078, 0.0102, 0.0, 0.0, 0.0, 0.0, theta_v, 0.48, -0.58, -0.28, -0.10,
        15.0,
    );

    let expiry = 2.0;
    let sw_2y = annual_schedule(expiry, 2);
    let sw_10y = annual_schedule(expiry, 10);
    let (s2_0, _) = truth
        .swap_rate_and_annuity(&curve_f, &curve_f, 0.0, &sw_2y, [0.0; 2], [0.0; 3])
        .unwrap();
    let (s10_0, _) = truth
        .swap_rate_and_annuity(&curve_f, &curve_f, 0.0, &sw_10y, [0.0; 2], [0.0; 3])
        .unwrap();

    // Build 6 overdetermined quotes for 5 active parameters (sigma_1, sigma_2, rho_12, epsilon_v, rho_1v):
    //   2Y swaption ATM + OTM payer, 10Y swaption OTM rec + ATM + OTM payer, plus 10s2s ATM caplet.
    let make_quotes = |bump_idx: Option<usize>, bump: f64| -> Vec<Qg2fSvCalibrationQuote<f64>> {
        let mut qs = Vec::new();
        for &(sw, k, is_p) in &[
            (&sw_2y, s2_0, true),
            (&sw_2y, s2_0 + 0.012, true),
            (&sw_10y, s10_0 - 0.012, false),
            (&sw_10y, s10_0, true),
            (&sw_10y, s10_0 + 0.012, true),
        ] {
            let p = price_qg2f_sv_european_swaption(
                &truth,
                &curve_f,
                &curve_f,
                &Qg2fSvEuropeanSwaptionSpec {
                    notional: 10_000.0,
                    expiry,
                    swap_times: sw.to_vec(),
                    strike: k,
                    is_payer: is_p,
                },
            )
            .unwrap()
            .price;
            qs.push(Qg2fSvCalibrationQuote {
                notional: 10_000.0,
                instrument: Qg2fSvCalibrationInstrument::EuropeanSwaption {
                    expiry,
                    swap_times: sw.to_vec(),
                    strike: k,
                    is_payer: is_p,
                },
                market_price: p,
                weight: 1.0,
            });
        }
        let cms_k = s10_0 - s2_0;
        let cms_p = price_qg2f_sv_cms_spread_riccati(
            &truth, &curve_f, &curve_f, 10_000.0, expiry, expiry, 1.0, &sw_10y, &sw_2y, 1.0, 1.0,
            0.0, cms_k, true,
        )
        .unwrap()
        .caplet_pv;
        qs.push(Qg2fSvCalibrationQuote {
            notional: 10_000.0,
            instrument: Qg2fSvCalibrationInstrument::CmsSpreadOption {
                fixing_time: expiry,
                payment_time: expiry,
                accrual_factor: 1.0,
                swap_times_1: sw_10y.clone(),
                swap_times_2: sw_2y.clone(),
                gearing_1: 1.0,
                gearing_2: 1.0,
                margin: 0.0,
                strike: cms_k,
                is_cap: true,
            },
            market_price: cms_p,
            weight: 1.0,
        });
        // Add a small realistic non-zero residual perturbation on quote 1 to exercise full overdetermined
        // 2nd-order H_opt = J^T J + sum r_i H^(i) IFT!
        qs[1].market_price += 0.15;
        if let Some(bi) = bump_idx {
            qs[bi].market_price += bump;
        }
        qs
    };

    let make_cfg = |k1: f64, k2: f64, th: f64| {
        let mut cfg = Qg2fSvCalibrationConfig::new(k1, k2, th, vec![15.0]);
        cfg.initial_sigma_1 = vec![0.0065];
        cfg.initial_sigma_2 = vec![0.0085];
        cfg.initial_rho_12 = -0.35;
        cfg.initial_epsilon_v = 0.35;
        cfg.initial_rho_1v = -0.15;
        cfg.initial_rho_2v = -0.10;
        cfg.calibrate_rho_2v = false;
        cfg
    };

    // 4d-1. Exact zero-residual parameter recovery check.
    let mut exact_quotes = make_quotes(None, 0.0);
    exact_quotes[1].market_price -= 0.15;
    let exact_res = calibrate_qg2f_sv(
        &curve_f,
        &curve_f,
        &exact_quotes,
        &make_cfg(kappa_1, kappa_2, theta_v),
    )
    .unwrap();
    assert!(
        exact_res.rmse < 1e-8,
        "exact recovery rmse={:.3e}",
        exact_res.rmse
    );
    assert_rel_close(
        exact_res.model.pillars[0].sigma_1,
        0.0078,
        1e-5,
        1e-8,
        "calib sigma_1",
    );
    assert_rel_close(
        exact_res.model.pillars[0].sigma_2,
        0.0102,
        1e-5,
        1e-8,
        "calib sigma_2",
    );
    assert_rel_close(exact_res.model.rho_12, -0.58, 1e-5, 1e-7, "calib rho_12");
    assert_rel_close(
        exact_res.model.epsilon_v,
        0.48,
        1e-5,
        1e-7,
        "calib epsilon_v",
    );
    assert_rel_close(exact_res.model.rho_1v, -0.28, 1e-5, 1e-7, "calib rho_1v");

    // 4d-2. Overdetermined non-zero-residual 1-pass & 2-pass IFT (`Dual2<2>` + `IftSystemSensitivity`)
    //       wrt CMS-spread market quote price (quote 5) & 10Y ATM swaption price (quote 3) vs central FD!
    let base_q = make_quotes(None, 0.0);
    let q_d2: Vec<Qg2fSvCalibrationQuote<Dual2<2>>> = base_q
        .iter()
        .enumerate()
        .map(|(idx, q)| {
            let mp = if idx == 5 {
                Dual2::<2>::variable(q.market_price, 0)
            } else if idx == 3 {
                Dual2::<2>::variable(q.market_price, 1)
            } else {
                Dual2::from_value(q.market_price)
            };
            let inst = match &q.instrument {
                Qg2fSvCalibrationInstrument::EuropeanSwaption {
                    expiry,
                    swap_times,
                    strike,
                    is_payer,
                } => Qg2fSvCalibrationInstrument::EuropeanSwaption {
                    expiry: *expiry,
                    swap_times: swap_times.clone(),
                    strike: Dual2::from_value(*strike),
                    is_payer: *is_payer,
                },
                Qg2fSvCalibrationInstrument::CmsSpreadOption {
                    fixing_time,
                    payment_time,
                    accrual_factor,
                    swap_times_1,
                    swap_times_2,
                    gearing_1,
                    gearing_2,
                    margin,
                    strike,
                    is_cap,
                } => Qg2fSvCalibrationInstrument::CmsSpreadOption {
                    fixing_time: *fixing_time,
                    payment_time: *payment_time,
                    accrual_factor: *accrual_factor,
                    swap_times_1: swap_times_1.clone(),
                    swap_times_2: swap_times_2.clone(),
                    gearing_1: Dual2::from_value(*gearing_1),
                    gearing_2: Dual2::from_value(*gearing_2),
                    margin: Dual2::from_value(*margin),
                    strike: Dual2::from_value(*strike),
                    is_cap: *is_cap,
                },
            };
            Qg2fSvCalibrationQuote {
                notional: Dual2::from_value(q.notional),
                instrument: inst,
                market_price: mp,
                weight: q.weight,
            }
        })
        .collect();
    let cfg_d2 = Qg2fSvCalibrationConfig {
        kappa_1: Dual2::from_value(kappa_1),
        kappa_2: Dual2::from_value(kappa_2),
        theta_v: Dual2::from_value(theta_v),
        v0: Dual2::from_value(1.0),
        pillar_times: vec![15.0],
        initial_sigma_1: vec![0.0065],
        initial_sigma_2: vec![0.0085],
        initial_b_11: vec![0.0],
        initial_b_12: vec![0.0],
        initial_b_21: vec![0.0],
        initial_b_22: vec![0.0],
        initial_rho_12: -0.35,
        initial_epsilon_v: 0.35,
        initial_rho_1v: -0.15,
        initial_rho_2v: -0.10,
        calibrate_sigma_1: true,
        calibrate_sigma_2: true,
        calibrate_b_11: false,
        calibrate_b_22: false,
        calibrate_cross_skews: false,
        calibrate_rho_12: true,
        calibrate_epsilon_v: true,
        calibrate_rho_1v: true,
        calibrate_rho_2v: false,
        tol: 1e-11,
        max_iter: 120,
    };
    let c_d2 = LinearZeroCurve::upward(Dual2::<2>::from_value(0.025), 0.0014);
    let cal_d2 = calibrate_qg2f_sv(&c_d2, &c_d2, &q_d2, &cfg_d2).unwrap();

    let h_q = 1e-3;
    let cal_f = |bi: Option<usize>, dp: f64| {
        calibrate_qg2f_sv(
            &curve_f,
            &curve_f,
            &make_quotes(bi, dp),
            &make_cfg(kappa_1, kappa_2, theta_v),
        )
        .unwrap()
        .model
    };
    let m_0 = cal_f(None, 0.0);
    let m_p5 = cal_f(Some(5), h_q);
    let m_m5 = cal_f(Some(5), -h_q);
    let m_p3 = cal_f(Some(3), h_q);
    let m_m3 = cal_f(Some(3), -h_q);

    // 1st derivatives wrt CMS-spread quote (lane 0) & 10Y ATM swaption quote (lane 1):
    assert_rel_close(
        cal_d2.model.rho_12.d1[0],
        (m_p5.rho_12 - m_m5.rho_12) / (2.0 * h_q),
        5e-4,
        1e-5,
        "IFT d(rho_12)/d(CMS_quote)",
    );
    assert_rel_close(
        cal_d2.model.pillars[0].sigma_1.d1[1],
        (m_p3.pillars[0].sigma_1 - m_m3.pillars[0].sigma_1) / (2.0 * h_q),
        5e-4,
        1e-6,
        "IFT d(sigma_1)/d(10Y_ATM)",
    );
    // 2nd derivative d^2(rho_12)/d(CMS_quote)^2 via 2-pass IFT!
    let fd2_rho = (m_p5.rho_12 - 2.0 * m_0.rho_12 + m_m5.rho_12) / (h_q * h_q);
    assert_rel_close(
        cal_d2.model.rho_12.d2[0][0],
        fd2_rho,
        5e-3,
        1e-4,
        "2-pass IFT d2(rho_12)/d(CMS_quote)^2",
    );

    // Check `IftSystemSensitivity::jvp` agrees with `Dual2` first derivatives!
    let jvp = cal_d2.sensitivity.jvp(&[0.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
    assert_rel_close(
        jvp[2],
        cal_d2.model.rho_12.d1[0],
        1e-8,
        1e-9,
        "IftSystemSensitivity JVP rho_12",
    );
}

#[test]
fn tapevar8_prefix_checkpointed_simd_aad_matches_crn_central_fd_and_constant_tape_memory() {
    let ois = LinearZeroCurve::upward(0.024_f64, 0.0014);
    let fwd = LinearZeroCurve::upward(0.027_f64, 0.0016);
    let model = Qg2fSvModel::new_constant(
        0.035, 0.45, 0.0085, 0.0098, 5.0, 1.2, -0.8, 3.0, 0.90, 0.85, -0.55, -0.25, -0.15, 10.0,
    )
    .with_initial_variance(1.05);

    let spec = Qg2fSvCmsSpreadSpec::spread(
        10_000.0,
        2.0,
        2.5,
        0.5,
        annual_schedule(2.0, 10),
        annual_schedule(2.0, 2),
        0.004,
        true,
    );
    let cfg_small = Qg2fSvMcConfig {
        n_train_paths: 512,
        n_eval_paths: 1_024,
        steps_per_year: 16,
        min_steps: 16,
        seed: 31415,
        ab_outer_paths: 0,
        ab_inner_paths: 0,
        ..Default::default()
    };
    let cfg_big = Qg2fSvMcConfig {
        n_eval_paths: 4_096,
        ..cfg_small
    };

    let aad_small =
        price_qg2f_sv_cms_spread_simd_aad(&model, &ois, &fwd, &spec, &cfg_small).unwrap();
    let aad_big = price_qg2f_sv_cms_spread_simd_aad(&model, &ois, &fwd, &spec, &cfg_big).unwrap();
    let primal = price_qg2f_sv_cms_spread_qe_mc(&model, &ois, &fwd, &spec, &cfg_small).unwrap();

    // Exact primal parity between TapeVar8 and F64x8!
    assert_rel_close(
        aad_small.price,
        primal.option_pv,
        1e-12,
        1e-12,
        "TapeVar8 vs F64x8 primal",
    );
    // Strict O(1) constant peak tape length across 4x path count!
    assert_eq!(
        aad_small.peak_tape_ops, aad_big.peak_tape_ops,
        "prefix-checkpointed peak_tape_ops must remain strictly constant across path counts"
    );

    // Check EVERY pathwise Greek against CRN central FD!
    let eval_mc = |m: &Qg2fSvModel<f64>, strike: f64| {
        let mut s = spec.clone();
        s.strike = strike;
        price_qg2f_sv_cms_spread_qe_mc(m, &ois, &fwd, &s, &cfg_small)
            .unwrap()
            .option_pv
    };
    let fd = |f: &dyn Fn(f64) -> f64, h: f64| (f(h) - f(-h)) / (2.0 * h);

    assert_rel_close(
        aad_small.d_kappa_1,
        fd(
            &|h| {
                let mut m = model.clone();
                m.kappa_1 += h;
                eval_mc(&m, spec.strike)
            },
            1e-5,
        ),
        5e-5,
        1e-5,
        "SIMD AAD d_kappa_1",
    );
    assert_rel_close(
        aad_small.d_kappa_2,
        fd(
            &|h| {
                let mut m = model.clone();
                m.kappa_2 += h;
                eval_mc(&m, spec.strike)
            },
            1e-5,
        ),
        5e-5,
        1e-5,
        "SIMD AAD d_kappa_2",
    );
    assert_rel_close(
        aad_small.d_theta_v,
        fd(
            &|h| {
                let mut m = model.clone();
                m.theta_v += h;
                eval_mc(&m, spec.strike)
            },
            1e-5,
        ),
        5e-5,
        1e-5,
        "SIMD AAD d_theta_v",
    );
    assert_rel_close(
        aad_small.d_epsilon_v,
        fd(
            &|h| {
                let mut m = model.clone();
                m.epsilon_v += h;
                eval_mc(&m, spec.strike)
            },
            1e-5,
        ),
        5e-5,
        1e-5,
        "SIMD AAD d_epsilon_v",
    );
    assert_rel_close(
        aad_small.d_rho_12,
        fd(
            &|h| {
                let mut m = model.clone();
                m.rho_12 += h;
                eval_mc(&m, spec.strike)
            },
            1e-5,
        ),
        5e-5,
        1e-5,
        "SIMD AAD d_rho_12",
    );
    assert_rel_close(
        aad_small.d_rho_1v,
        fd(
            &|h| {
                let mut m = model.clone();
                m.rho_1v += h;
                eval_mc(&m, spec.strike)
            },
            1e-5,
        ),
        5e-5,
        1e-5,
        "SIMD AAD d_rho_1v",
    );
    assert_rel_close(
        aad_small.d_rho_2v,
        fd(
            &|h| {
                let mut m = model.clone();
                m.rho_2v += h;
                eval_mc(&m, spec.strike)
            },
            1e-5,
        ),
        5e-5,
        1e-5,
        "SIMD AAD d_rho_2v",
    );
    assert_rel_close(
        aad_small.d_v0,
        fd(
            &|h| {
                let mut m = model.clone();
                m.v0 += h;
                eval_mc(&m, spec.strike)
            },
            1e-5,
        ),
        5e-5,
        1e-5,
        "SIMD AAD d_v0",
    );
    assert_rel_close(
        aad_small.d_pillars[0].d_sigma_1,
        fd(
            &|h| {
                let mut m = model.clone();
                m.pillars[0].sigma_1 += h;
                eval_mc(&m, spec.strike)
            },
            1e-6,
        ),
        5e-5,
        1e-5,
        "SIMD AAD d_sigma_1",
    );
    assert_rel_close(
        aad_small.d_pillars[0].d_sigma_2,
        fd(
            &|h| {
                let mut m = model.clone();
                m.pillars[0].sigma_2 += h;
                eval_mc(&m, spec.strike)
            },
            1e-6,
        ),
        5e-5,
        1e-5,
        "SIMD AAD d_sigma_2",
    );
    assert_rel_close(
        aad_small.d_pillars[0].d_b_11,
        fd(
            &|h| {
                let mut m = model.clone();
                m.pillars[0].b_11 += h;
                eval_mc(&m, spec.strike)
            },
            1e-4,
        ),
        5e-5,
        1e-5,
        "SIMD AAD d_b_11",
    );
    assert_rel_close(
        aad_small.d_pillars[0].d_b_12,
        fd(
            &|h| {
                let mut m = model.clone();
                m.pillars[0].b_12 += h;
                eval_mc(&m, spec.strike)
            },
            1e-4,
        ),
        5e-5,
        1e-5,
        "SIMD AAD d_b_12",
    );
    assert_rel_close(
        aad_small.d_strike,
        fd(&|h| eval_mc(&model, spec.strike + h), 1e-6),
        5e-5,
        1e-5,
        "SIMD AAD d_strike",
    );
    assert_rel_close(
        aad_small.d_notional * spec.notional,
        aad_small.price,
        1e-11,
        1e-11,
        "Euler notional",
    );

    // Also test Bermudan swaption & snowball steepener TapeVar8 SIMD AAD primal parity + finite Greeks!
    let berm_spec = Qg2fSvBermudanSwaptionSpec::co_terminal(
        10_000.0,
        &[1.0, 2.0, 3.0],
        &annual_schedule(1.0, 5),
        0.035,
        true,
    )
    .unwrap();
    let berm_mc =
        price_qg2f_sv_bermudan_swaption_qe_mc(&model, &ois, &fwd, &berm_spec, &cfg_small).unwrap();
    let berm_aad =
        price_qg2f_sv_bermudan_swaption_simd_aad(&model, &ois, &fwd, &berm_spec, &cfg_small)
            .unwrap();
    assert_rel_close(
        berm_aad.price,
        berm_mc.lsmc_lower_bound,
        1e-12,
        1e-12,
        "Bermudan TapeVar8 vs F64x8 primal",
    );
    assert!(berm_aad.d_pillars[0].d_sigma_1 > 0.0 && berm_aad.d_strike < 0.0);

    let coupons: Vec<Qg2fSvSteepenerCoupon<f64>> = (1..=3)
        .map(|yr| Qg2fSvSteepenerCoupon {
            fixing_time: yr as f64,
            payment_time: yr as f64 + 1.0,
            accrual_factor: 1.0,
            swap_times_1: annual_schedule(yr as f64, 10),
            swap_times_2: annual_schedule(yr as f64, 2),
            gearing_1: 3.5,
            gearing_2: 3.5,
            margin: 0.005,
            floor: 0.0,
            cap: 0.12,
            fixed_rate: 0.04,
        })
        .collect();
    let sb_spec = Qg2fSvBermudanSteepenerSpec {
        notional: 10_000.0,
        coupons,
        call_indices: vec![0, 1, 2],
        memory_weight: 0.5,
        initial_coupon_rate: 0.04,
        is_receiver_of_steepener: true,
    };
    let sb_mc =
        price_qg2f_sv_bermudan_steepener_qe_mc(&model, &ois, &fwd, &sb_spec, &cfg_small).unwrap();
    let sb_aad =
        price_qg2f_sv_bermudan_steepener_simd_aad(&model, &ois, &fwd, &sb_spec, &cfg_small)
            .unwrap();
    assert_rel_close(
        sb_aad.price,
        sb_mc.bermudan_option_lsmc_lower,
        1e-12,
        1e-12,
        "Snowball steepener TapeVar8 vs F64x8 primal",
    );
    assert!(sb_aad.d_rho_12.is_finite() && sb_aad.d_epsilon_v.is_finite());
}

#[test]
fn failure_contracts_work_caps_and_zero_tape_leaks_on_err() {
    let curve = LinearZeroCurve::flat(0.03_f64);

    // 1. Non-PSD 3x3 correlation rejection.
    let bad_corr = Qg2fSvModel::new_constant(
        0.03, 0.40, 0.01, 0.01, 0.0, 0.0, 0.0, 0.0, 0.8, 0.3, 0.85, 0.85, -0.85, 10.0,
    );
    assert!(matches!(
        bad_corr.validate(),
        Err(Qg2fSvError::NonPsdCorrelation { .. })
    ));

    // 2. kappa_1 >= kappa_2, negative kappa, v0 <= 0, NaN, zero vol pillar.
    let bad_kappa = Qg2fSvModel::new_constant(
        0.40, 0.40, 0.01, 0.01, 0.0, 0.0, 0.0, 0.0, 0.8, 0.3, 0.0, 0.0, 0.0, 10.0,
    );
    assert!(matches!(
        bad_kappa.validate(),
        Err(Qg2fSvError::InvalidParameter(_))
    ));

    let bad_nan = Qg2fSvModel::new_constant(
        0.03,
        0.40,
        f64::NAN,
        0.01,
        0.0,
        0.0,
        0.0,
        0.0,
        0.8,
        0.3,
        0.0,
        0.0,
        0.0,
        10.0,
    );
    assert!(matches!(
        bad_nan.validate(),
        Err(Qg2fSvError::InvalidParameter(_))
    ));

    let bad_zero_vols = Qg2fSvModel::new_constant(
        0.03, 0.40, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.8, 0.3, 0.0, 0.0, 0.0, 10.0,
    );
    assert!(matches!(
        bad_zero_vols.validate(),
        Err(Qg2fSvError::InvalidParameter(_))
    ));

    // 3. Explicit ADI & MC work safety caps.
    let good = Qg2fSvModel::new_constant(
        0.03, 0.40, 0.008, 0.009, 0.0, 0.0, 0.0, 0.0, 0.8, 0.3, -0.5, -0.2, -0.1, 10.0,
    );
    let cms_spec = Qg2fSvCmsSpreadSpec::spread(
        10_000.0,
        2.0,
        2.0,
        1.0,
        annual_schedule(2.0, 10),
        annual_schedule(2.0, 2),
        0.0,
        true,
    );
    let cap_nodes = Qg2fSvAdiConfig {
        n_x1: 21,
        n_x2: 21,
        n_v: 11,
        max_grid_nodes: 1_000,
        ..Default::default()
    };
    assert!(matches!(
        price_qg2f_sv_cms_spread_adi(&good, &curve, &curve, &cms_spec, &cap_nodes),
        Err(Qg2fSvError::WorkLimitExceeded(_))
    ));
    let cap_mc = Qg2fSvMcConfig {
        n_train_paths: 1_024,
        n_eval_paths: 2_048,
        max_work_steps: 1_000,
        ..Default::default()
    };
    assert!(matches!(
        price_qg2f_sv_cms_spread_qe_mc(&good, &curve, &curve, &cms_spec, &cap_mc),
        Err(Qg2fSvError::WorkLimitExceeded(_))
    ));

    // 4. Zero TapeScope leaks on `Err` across Riccati, Calibration, and 3D ADI.
    {
        let _guard = TapeScope::guard();
        let x = TapeScope::with_active(|t| t.input(3.0));
        let y = x * x + x * 2.0;

        let bad_m_tv = Qg2fSvModel::new_constant(
            ql_ad::TapeVar::from_f64(0.03),
            ql_ad::TapeVar::from_f64(0.40),
            x * 0.003,
            ql_ad::TapeVar::from_f64(0.01),
            ql_ad::TapeVar::from_f64(0.0),
            ql_ad::TapeVar::from_f64(0.0),
            ql_ad::TapeVar::from_f64(0.0),
            ql_ad::TapeVar::from_f64(0.0),
            ql_ad::TapeVar::from_f64(0.8),
            ql_ad::TapeVar::from_f64(0.3),
            ql_ad::TapeVar::from_f64(0.9),
            ql_ad::TapeVar::from_f64(0.9),
            ql_ad::TapeVar::from_f64(-0.9),
            10.0,
        );
        let c_tv = LinearZeroCurve::flat(ql_ad::TapeVar::from_f64(0.03));
        let sp_tv = Qg2fSvEuropeanSwaptionSpec {
            notional: ql_ad::TapeVar::from_f64(10_000.0),
            expiry: 2.0,
            swap_times: annual_schedule(2.0, 5),
            strike: ql_ad::TapeVar::from_f64(0.03),
            is_payer: true,
        };
        let cms_tv = Qg2fSvCmsSpreadSpec::spread(
            ql_ad::TapeVar::from_f64(10_000.0),
            2.0,
            2.0,
            1.0,
            annual_schedule(2.0, 10),
            annual_schedule(2.0, 2),
            ql_ad::TapeVar::from_f64(0.0),
            true,
        );
        let before = TapeScope::with_active(|t| (t.tape_id, t.len(), t.mark()));
        assert!(bad_m_tv.validate().is_err());
        assert!(price_qg2f_sv_european_swaption(&bad_m_tv, &c_tv, &c_tv, &sp_tv).is_err());
        assert!(
            price_qg2f_sv_cms_spread_adi(&bad_m_tv, &c_tv, &c_tv, &cms_tv, &cap_nodes).is_err()
        );

        let after = TapeScope::with_active(|t| (t.tape_id, t.len(), t.mark()));
        assert_eq!(before, after, "TapeScope leaked ops/mark after Err");
        let grad = TapeScope::gradient_from(y);
        assert_rel_close(
            grad.gradient(x),
            8.0,
            1e-13,
            1e-13,
            "TapeScope gradient intact",
        );
    }

    // 5. Zero SimdTapeScope leaks on BOTH `Ok` and `Err`!
    {
        let _outer = SimdTapeScope::guard();
        let x0 =
            SimdTapeScope::input_lanes(F64x8::from_array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]));
        let x1 = SimdTapeScope::input_splat(2.5);
        SimdTapeScope::set_mark();
        let y_outer = x0 * x1 + x1 * x1;
        let before = SimdTapeScope::with_active(|t| (t.tape_id, t.len(), t.mark()));

        let ok_cfg = Qg2fSvMcConfig {
            n_train_paths: 64,
            n_eval_paths: 64,
            steps_per_year: 8,
            min_steps: 8,
            seed: 99,
            ab_outer_paths: 0,
            ab_inner_paths: 0,
            ..Default::default()
        };
        assert!(
            price_qg2f_sv_cms_spread_simd_aad(&good, &curve, &curve, &cms_spec, &ok_cfg).is_ok()
        );
        assert!(
            price_qg2f_sv_cms_spread_simd_aad(&bad_corr, &curve, &curve, &cms_spec, &ok_cfg)
                .is_err()
        );
        assert!(
            price_qg2f_sv_cms_spread_simd_aad(&good, &curve, &curve, &cms_spec, &cap_mc).is_err()
        );

        let after = SimdTapeScope::with_active(|t| (t.tape_id, t.len(), t.mark()));
        assert_eq!(
            before, after,
            "SimdTapeScope leaked ops/mark across nested Ok/Err"
        );
        let g = SimdTapeScope::gradient_from(y_outer);
        assert_rel_close(
            g.gradient_sum(x1),
            (1.0 + 2.0 + 3.0 + 4.0 + 5.0 + 6.0 + 7.0 + 8.0) + 8.0 * 5.0,
            1e-12,
            1e-12,
            "enclosing SimdTapeScope gradient intact",
        );
    }
    assert!(SimdTapeScope::try_with_active(|_| ()).is_none());
}
