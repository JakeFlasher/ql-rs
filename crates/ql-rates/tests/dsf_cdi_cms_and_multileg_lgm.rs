use ql_ad::{Dual, Real, TapeScope, TapeVar};
use ql_curves::{FlatForwardCurve, YieldTermStructure};
use ql_instruments::SwapType;
use ql_math::ou_moments::decay_ratio;
use ql_math::quadrature_ode::probabilist_gauss_hermite;
use ql_models::{IrLgm1fParametrization, price_lgm1f_european_swaption};
use ql_rates::{
    BrlCdiOvernightCoupon, BrlCdiSwap, CmsSwaptionSmile, CmsUnderlyingSwapCoupon,
    DatedMultiLegOption, DeliverableSwapFuture, DeliverableSwapFutureTrade, DsfCdiCmsError,
    DurationAdjustedCmsCoupon, LgmConvolutionInterpolation, LgmConvolutionQuadrature,
    LgmConvolutionSolver, LgmFdSolver, LinearTsrCmsPricer, MultiLegCashflow, MultiLegExercise,
    MultiLegLgmError, MultiLegNoticePeriod, MultiLegRebate, MultiLegSpec, TsrAnnuityMappingSpec,
    TsrDurationAdjustedCmsPricer, cms_duration_adjustment, duration_adjusted_rate_and_derivs,
    lgm1f_futures_mean_shift,
};
use ql_time::{BitsetCalendar, BusinessDayConvention, Date, DayCounter, Period};
use std::collections::BTreeMap;
use std::sync::Arc;

fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).expect("valid date")
}

// =============================================================================
// 1. Deliverable Swap Futures (Strata Identity + LGM1F Futures Convexity + AD)
// =============================================================================

#[test]
fn dsf_strata_price_identity_notional_invariance_and_trade_pv() {
    let as_of = d(2025, 3, 17);
    let delivery = d(2025, 6, 18);
    let maturity = d(2035, 6, 18);
    let last_trade = d(2025, 6, 16);
    let cal = BitsetCalendar::null_calendar();
    let dc = DayCounter::Act365Fixed;

    let disc = FlatForwardCurve::with_day_counter(as_of, 0.032, dc.clone());
    let fwd = FlatForwardCurve::with_day_counter(as_of, 0.035, dc.clone());

    let dsf_unit = DeliverableSwapFuture::from_vanilla_terms(
        delivery,
        maturity,
        Some(last_trade),
        100_000.0,
        1.0,
        0.0375,
        Period::Months(6),
        Period::Months(3),
        &dc,
        &dc,
        &cal,
        BusinessDayConvention::Unadjusted,
        0.0,
        true,
    )
    .expect("valid unit-notional DSF");

    let dsf_scaled = DeliverableSwapFuture::from_vanilla_terms(
        delivery,
        maturity,
        Some(last_trade),
        100_000.0,
        5_000_000.0,
        0.0375,
        Period::Months(6),
        Period::Months(3),
        &dc,
        &dc,
        &cal,
        BusinessDayConvention::Unadjusted,
        0.0,
        true,
    )
    .expect("valid scaled-notional DSF");

    let res_u = dsf_unit
        .price_discounting(as_of, &disc, &fwd, &dc)
        .expect("price unit");
    let res_s = dsf_scaled
        .price_discounting(as_of, &disc, &fwd, &dc)
        .expect("price scaled");

    // 1. Exact Strata identity: decimal_price_disc == 1 + swap_pv / (swap_notional * P(0, T_d))
    let expected_price = 1.0 + res_s.swap_pv / (5_000_000.0 * res_s.delivery_discount_factor);
    assert!((res_s.decimal_price_disc - expected_price).abs() < 1e-14);
    assert!((res_u.decimal_price_disc - res_s.decimal_price_disc).abs() < 1e-14);
    assert!((res_u.quoted_price - 100.0 * res_u.decimal_price).abs() < 1e-12);
    assert!((res_u.convexity_adjustment).abs() < 1e-15);

    // Higher fixed rate (3.75%) than forward (~3.5%) => positive receiver swap PV => price > 1.0 (100+).
    assert!(res_u.swap_pv > 0.0);
    assert!(res_u.decimal_price_disc > 1.0);
    assert!(res_u.quoted_price > 100.0);

    // 2. Margin index and trade PV conventions (trade date vs subsequent settlement date)
    let trade = DeliverableSwapFutureTrade {
        future: dsf_scaled,
        quantity: 25.0,
        trade_date: Some(as_of),
        trade_price: Some(1.00182),
    };
    let tv_trade_day = trade
        .present_value(as_of, 1.00500, &disc, &fwd, &dc, None)
        .expect("trade day PV");
    assert!((tv_trade_day.reference_price - 1.00182).abs() < 1e-15);
    assert!(
        (tv_trade_day.present_value - (res_s.decimal_price - 1.00182) * 100_000.0 * 25.0).abs()
            < 1e-8
    );

    let later_trade = DeliverableSwapFutureTrade {
        trade_date: Some(d(2025, 3, 10)),
        ..trade
    };
    let tv_subsequent = later_trade
        .present_value(as_of, 1.00500, &disc, &fwd, &dc, None)
        .expect("subsequent day PV");
    assert!((tv_subsequent.reference_price - 1.00500).abs() < 1e-15);
    assert!(
        (tv_subsequent.present_value - (res_s.decimal_price - 1.00500) * 100_000.0 * 25.0).abs()
            < 1e-8
    );
}

#[test]
fn dsf_lgm1f_futures_convexity_sign_analytic_and_mc_verification() {
    let as_of = d(2025, 1, 2);
    let delivery = d(2027, 1, 2); // 2Y delivery for prominent convexity
    let maturity = d(2037, 1, 2); // 10Y underlying swap
    let cal = BitsetCalendar::null_calendar();
    let dc = DayCounter::Act365Fixed;

    let r = 0.04;
    let curve = FlatForwardCurve::with_day_counter(as_of, r, dc.clone());
    let kappa = 0.03;
    let sigma_hw = 0.012;
    let lgm = IrLgm1fParametrization::from_hull_white_constant(kappa, sigma_hw).expect("LGM1F");

    // 1. Verify lgm1f_futures_mean_shift matches exact closed-form HW constant formula:
    //    delta_mu(T_d) = (sigma^2 / 2) * exp(kappa * T_d) * B(0, T_d)^2
    let t_d = dc.year_fraction(as_of, delivery, None, None);
    let b_0_td = decay_ratio(kappa * t_d) * t_d;
    let analytic_delta_mu = 0.5 * sigma_hw * sigma_hw * (kappa * t_d).exp() * b_0_td * b_0_td;
    let num_delta_mu = lgm1f_futures_mean_shift(&lgm, t_d).expect("mean shift");
    assert!(
        (num_delta_mu - analytic_delta_mu).abs() < 1e-14,
        "mean shift mismatch: {num_delta_mu} vs {analytic_delta_mu}"
    );

    // 2. Price receiver and payer DSFs under LGM1F.
    let dsf_rec = DeliverableSwapFuture::from_vanilla_terms(
        delivery,
        maturity,
        None,
        100_000.0,
        1.0,
        0.04,
        Period::Years(1),
        Period::Months(6),
        &dc,
        &dc,
        &cal,
        BusinessDayConvention::Unadjusted,
        0.0,
        true,
    )
    .expect("receiver DSF");
    let dsf_pay = DeliverableSwapFuture {
        is_receiver: false,
        ..dsf_rec.clone()
    };

    let res_rec = dsf_rec
        .price_with_lgm(as_of, &curve, &curve, &dc, &lgm)
        .expect("receiver LGM");
    let res_pay = dsf_pay
        .price_with_lgm(as_of, &curve, &curve, &dc, &lgm)
        .expect("payer LGM");

    // Sign check: when rates rise, exp(int r ds) increases while receiver swap value drops =>
    // Cov(V_rec, int r ds) < 0 => receiver DSF futures price < forward price!
    assert!(
        res_rec.convexity_adjustment < -1e-4,
        "expected negative convexity adjustment for receiver DSF, got {}",
        res_rec.convexity_adjustment
    );
    assert!(res_rec.decimal_price < res_rec.decimal_price_disc);

    // Payer swap has exact opposite convexity sign and magnitude.
    assert!(res_pay.convexity_adjustment > 1e-4);
    assert!((res_rec.convexity_adjustment + res_pay.convexity_adjustment).abs() < 1e-13);

    // Zero-vol LGM yields zero convexity adjustment.
    let lgm_zero = IrLgm1fParametrization::from_hull_white_constant(kappa, 0.0).expect("zero LGM");
    let res_zero = dsf_rec
        .price_with_lgm(as_of, &curve, &curve, &dc, &lgm_zero)
        .expect("zero vol");
    assert!(res_zero.convexity_adjustment.abs() < 1e-14);

    // 3. Independent numerical verification via Gauss–Hermite quadrature AND antithetic Monte Carlo
    //    directly simulating z_{T_d} under Q vs Q^{T_d}:
    //    Under Q^{T_d}: z_{T_d} ~ N(-H(T_d) * zeta(T_d), zeta(T_d))
    //    Under Q:       z_{T_d} ~ N(-H(T_d) * zeta(T_d) + delta_mu(T_d), zeta(T_d))
    let swap_value_at_td = |z_td: f64| -> f64 {
        let mut v_fix = 0.0;
        for c in &dsf_rec.fixed_coupons {
            let t_p = dc.year_fraction(as_of, c.payment_date, None, None);
            v_fix +=
                dsf_rec.fixed_rate * c.accrual_fraction * lgm.discount_bond(&curve, t_d, t_p, z_td);
        }
        // Single-curve floating leg with zero spread telescopes to 1 - P(T_d, T_n; z_td).
        let t_last = dc.year_fraction(as_of, maturity, None, None);
        let v_flt = 1.0 - lgm.discount_bond(&curve, t_d, t_last, z_td);
        v_fix - v_flt
    };

    let zeta_td = lgm.zeta(t_d);
    let sd_td = zeta_td.sqrt();
    let mu_td = -lgm.h(t_d) * zeta_td;
    let mu_q = mu_td + analytic_delta_mu;

    // 3a. Exact Gauss–Hermite numerical expectation
    let gh = probabilist_gauss_hermite(25).expect("GH rule");
    let mut e_td_gh = 0.0;
    let mut e_q_gh = 0.0;
    for (&x, &w) in gh.nodes().iter().zip(gh.weights().iter()) {
        e_td_gh += w * swap_value_at_td(mu_td + sd_td * x);
        e_q_gh += w * swap_value_at_td(mu_q + sd_td * x);
    }
    let conv_gh = e_q_gh - e_td_gh;
    assert!(
        (res_rec.convexity_adjustment - conv_gh).abs() < 1e-12,
        "analytic vs GH convexity mismatch: {} vs {}",
        res_rec.convexity_adjustment,
        conv_gh
    );

    // 3b. Independent pathwise Monte Carlo under Q simulating dz_t = -H(t)*alpha(t)^2 dt + alpha(t) dW^Q
    //     and simultaneously integrating B(T_d) = exp(int_0^{T_d} r(t, z_t) dt) to verify BOTH
    //     E^Q[V_rec(T_d)] AND E^Q[B(T_d)^{-1} V_rec(T_d)] / P(0, T_d)!
    let n_steps = 64usize;
    let dt = t_d / (n_steps as f64);
    let sqrt_dt = dt.sqrt();
    let n_pairs = 20_000usize;
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u01 = || -> f64 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = (state >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        bits.clamp(1e-15, 1.0 - 1e-15)
    };

    let mut sum_fut = 0.0;
    let mut sum_disc_payoff = 0.0;
    let mut sum_df = 0.0;
    for _ in 0..n_pairs {
        let mut z_pos = 0.0;
        let mut z_neg = 0.0;
        let mut int_r_pos = 0.0;
        let mut int_r_neg = 0.0;
        for step in 0..n_steps {
            let t0 = (step as f64) * dt;
            let t_mid = t0 + 0.5 * dt;
            let u1 = next_u01();
            let u2 = next_u01();
            let g = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();

            let alpha = lgm.alpha(t_mid);
            let h_mid = lgm.h(t_mid);
            let drift = -h_mid * alpha * alpha * dt;
            let diff = alpha * sqrt_dt * g;

            let z_pos_next = z_pos + drift + diff;
            let z_neg_next = z_neg + drift - diff;
            int_r_pos += lgm.short_rate(&curve, t_mid, 0.5 * (z_pos + z_pos_next)) * dt;
            int_r_neg += lgm.short_rate(&curve, t_mid, 0.5 * (z_neg + z_neg_next)) * dt;
            z_pos = z_pos_next;
            z_neg = z_neg_next;
        }
        let v_pos = swap_value_at_td(z_pos);
        let v_neg = swap_value_at_td(z_neg);
        let df_pos = (-int_r_pos).exp();
        let df_neg = (-int_r_neg).exp();
        sum_fut += 0.5 * (v_pos + v_neg);
        sum_disc_payoff += 0.5 * (df_pos * v_pos + df_neg * v_neg);
        sum_df += 0.5 * (df_pos + df_neg);
    }
    let e_q_mc = sum_fut / (n_pairs as f64);
    let e_td_mc = (sum_disc_payoff / (n_pairs as f64)) / (sum_df / (n_pairs as f64));
    let conv_mc = e_q_mc - e_td_mc;
    assert!(
        (conv_mc - res_rec.convexity_adjustment).abs() < 1.5e-4,
        "MC pathwise convexity {conv_mc} vs analytic {}",
        res_rec.convexity_adjustment
    );
}

#[test]
fn dsf_ad_curve_and_vol_sensitivities_match_finite_differences() {
    let as_of = d(2025, 1, 2);
    let delivery = d(2026, 7, 2);
    let maturity = d(2031, 7, 2);
    let cal = BitsetCalendar::null_calendar();
    let dc = DayCounter::Act365Fixed;

    let eval = |rate: f64, fixed: f64, sigma: f64| -> f64 {
        let curve = FlatForwardCurve::with_day_counter(as_of, rate, dc.clone());
        let lgm = IrLgm1fParametrization::from_hull_white_constant(0.03, sigma).unwrap();
        let dsf = DeliverableSwapFuture::from_vanilla_terms(
            delivery,
            maturity,
            None,
            100_000.0,
            1.0,
            fixed,
            Period::Years(1),
            Period::Months(6),
            &dc,
            &dc,
            &cal,
            BusinessDayConvention::Unadjusted,
            0.0,
            true,
        )
        .unwrap();
        dsf.price_with_lgm(as_of, &curve, &curve, &dc, &lgm)
            .unwrap()
            .decimal_price
    };

    let (r0, k0, s0) = (0.035, 0.038, 0.011);
    let rate_d = Dual::<3>::variable(r0, 0);
    let fixed_d = Dual::<3>::variable(k0, 1);
    let sigma_d = Dual::<3>::variable(s0, 2);
    let curve_d = FlatForwardCurve::with_day_counter(as_of, rate_d, dc.clone());
    let lgm_d = IrLgm1fParametrization::from_hull_white_constant(Dual::from_value(0.03), sigma_d)
        .expect("dual LGM");
    let dsf_d = DeliverableSwapFuture::from_vanilla_terms(
        delivery,
        maturity,
        None,
        Dual::from_value(100_000.0),
        Dual::from_value(1.0),
        fixed_d,
        Period::Years(1),
        Period::Months(6),
        &dc,
        &dc,
        &cal,
        BusinessDayConvention::Unadjusted,
        Dual::from_value(0.0),
        true,
    )
    .expect("dual DSF");
    let res_d = dsf_d
        .price_with_lgm(as_of, &curve_d, &curve_d, &dc, &lgm_d)
        .expect("dual price");

    let eps = 1e-6;
    let fd_r = (eval(r0 + eps, k0, s0) - eval(r0 - eps, k0, s0)) / (2.0 * eps);
    let fd_k = (eval(r0, k0 + eps, s0) - eval(r0, k0 - eps, s0)) / (2.0 * eps);
    let fd_s = (eval(r0, k0, s0 + eps) - eval(r0, k0, s0 - eps)) / (2.0 * eps);

    assert!((res_d.decimal_price.d[0] - fd_r).abs() < 1e-7);
    assert!((res_d.decimal_price.d[1] - fd_k).abs() < 1e-7);
    assert!((res_d.decimal_price.d[2] - fd_s).abs() < 1e-7);
    // Receiver DSF price falls with rising rates and falls with rising vol (more negative convexity).
    assert!(res_d.decimal_price.d[0] < 0.0);
    assert!(res_d.decimal_price.d[1] > 0.0);
    assert!(res_d.decimal_price.d[2] < 0.0);

    // Reverse-mode TapeVar check + exact TapeScope rollback on error.
    let tape_grad = {
        let _guard = TapeScope::guard();
        let rate_v = TapeScope::with_active(|t| t.input(r0));
        let curve_v = FlatForwardCurve::with_day_counter(as_of, rate_v, dc.clone());
        let lgm_v = IrLgm1fParametrization::from_hull_white_constant(
            TapeVar::from_f64(0.03),
            TapeVar::from_f64(s0),
        )
        .unwrap();
        let dsf_v = DeliverableSwapFuture::from_vanilla_terms(
            delivery,
            maturity,
            None,
            TapeVar::from_f64(100_000.0),
            TapeVar::from_f64(1.0),
            TapeVar::from_f64(k0),
            Period::Years(1),
            Period::Months(6),
            &dc,
            &dc,
            &cal,
            BusinessDayConvention::Unadjusted,
            TapeVar::from_f64(0.0),
            true,
        )
        .unwrap();
        let p = dsf_v
            .price_with_lgm(as_of, &curve_v, &curve_v, &dc, &lgm_v)
            .unwrap()
            .decimal_price;
        // Trigger an error inside the tape scope and verify exact tape-length rollback.
        let before_err = TapeScope::with_active(|t| t.len());
        let bad = DeliverableSwapFuture::from_vanilla_terms(
            maturity,
            delivery,
            None,
            TapeVar::from_f64(100_000.0),
            TapeVar::from_f64(1.0),
            TapeVar::from_f64(k0),
            Period::Years(1),
            Period::Months(6),
            &dc,
            &dc,
            &cal,
            BusinessDayConvention::Unadjusted,
            TapeVar::from_f64(0.0),
            true,
        );
        assert!(bad.is_err());
        assert_eq!(TapeScope::with_active(|t| t.len()), before_err);
        let adj = TapeScope::gradient_from(p);
        adj.gradient(rate_v)
    };
    assert!((tape_grad - fd_r).abs() < 1e-7);
}

// =============================================================================
// 2. Brazilian CDI Business/252 Overnight Coupon & Swap
// =============================================================================

#[test]
fn brl_cdi_swap_fair_fixed_rate_zero_npv_bps_and_telescopic_parity() {
    let cal = BitsetCalendar::brazil_settlement();
    let bus252 = DayCounter::Business252(Arc::new(cal.clone()));
    let as_of = d(2025, 1, 2);
    let start = d(2025, 1, 2);
    let end = d(2026, 1, 2); // 1Y Brazilian business year
    let notional = 10_000_000.0;

    // Continuous rate matching ~11.25% effective annual CDI on Business/252 clock.
    let r_cont = (1.1125_f64).ln();
    let fwd = FlatForwardCurve::with_day_counter(as_of, r_cont, bus252.clone());
    let disc = FlatForwardCurve::with_day_counter(as_of, (1.1100_f64).ln(), bus252.clone());

    let swap_tel = BrlCdiSwap::new(SwapType::Payer, notional, start, end, end, 0.105, 0.0, true)
        .expect("valid telescopic swap");
    let swap_daily = BrlCdiSwap::new(
        SwapType::Payer,
        notional,
        start,
        end,
        end,
        0.105,
        0.0,
        false,
    )
    .expect("valid daily swap");

    let val_tel = swap_tel
        .evaluate(as_of, &cal, &fwd, &disc, &bus252, |_| None)
        .expect("eval tel");
    let val_daily = swap_daily
        .evaluate(as_of, &cal, &fwd, &disc, &bus252, |_| None)
        .expect("eval daily");

    // Telescopic and daily compounding agree to machine precision.
    assert!((val_tel.compound_factor - val_daily.compound_factor).abs() < 1e-13);
    assert!((val_tel.npv - val_daily.npv).abs() < 1e-6);
    assert_eq!(val_tel.known_fixings, 0);
    assert_eq!(val_tel.projected_days, val_tel.business_days);
    assert!((val_tel.fair_fixed_rate - 0.1125).abs() < 1e-12);

    // Plugging fair_fixed_rate back yields exact zero NPV (zero spread AND non-zero spread).
    for &spread in &[0.0, 0.0045] {
        let probe = BrlCdiSwap::new(
            SwapType::Receiver,
            notional,
            start,
            end,
            end,
            0.10,
            spread,
            true,
        )
        .unwrap();
        let fair = probe
            .fair_fixed_rate(as_of, &cal, &fwd, &disc, &bus252, |_| None)
            .expect("fair rate");
        let at_par = BrlCdiSwap::new(
            SwapType::Receiver,
            notional,
            start,
            end,
            end,
            fair,
            spread,
            true,
        )
        .unwrap();
        let par_val = at_par
            .evaluate(as_of, &cal, &fwd, &disc, &bus252, |_| None)
            .expect("par eval");
        assert!(
            par_val.npv.abs() < 1e-8,
            "expected zero NPV at fair rate (spread={spread}), got {}",
            par_val.npv
        );
    }

    // Verify fixed_leg_bps exact finite-difference definition from QuantExt::BRLCdiSwap.
    let swap_up = BrlCdiSwap::new(
        SwapType::Payer,
        notional,
        start,
        end,
        end,
        0.105 + 1e-4,
        0.0,
        true,
    )
    .unwrap();
    let val_up = swap_up
        .evaluate(as_of, &cal, &fwd, &disc, &bus252, |_| None)
        .unwrap();
    let fd_bps = val_up.fixed_leg_npv - val_tel.fixed_leg_npv;
    assert!((val_tel.fixed_leg_bps - fd_bps).abs() < 1e-8);
}

#[test]
fn brl_cdi_seasoned_fixing_continuity_and_missing_fixing_guard() {
    let cal = BitsetCalendar::brazil_settlement();
    let bus252 = DayCounter::Business252(Arc::new(cal.clone()));
    let start = d(2025, 1, 2);
    let as_of = d(2025, 4, 1); // business day mid-period
    let end = d(2025, 7, 1);
    assert!(cal.is_business_day(as_of));

    let cdi_annual = 0.1250;
    let r_cont = (1.0 + cdi_annual).ln();
    let curve = FlatForwardCurve::with_day_counter(as_of, r_cont, bus252.clone());

    // Build historical fixings for all business days in [start, as_of).
    let mut fixings = BTreeMap::new();
    let mut cur = start;
    while cur < as_of {
        if cal.is_business_day(cur) {
            fixings.insert(cur, cdi_annual);
        }
        cur = Date::from_days(cur.days() + 1);
    }

    let cpn = BrlCdiOvernightCoupon::new(start, end, end, 1_000_000.0, 1.0, 0.0, true).unwrap();

    // Missing historical fixing before as_of must error cleanly.
    let err = cpn.evaluate(as_of, &cal, &curve, &curve, &bus252, |_| None);
    assert!(matches!(err, Err(DsfCdiCmsError::MissingFixing(_))));

    // Border case continuity on as_of: projecting today vs supplying exact curve-implied rate
    // (P(0, t_today) / P(0, t_next))^252 - 1 == cdi_annual gives identical factor & NPV!
    let projected_today = cpn
        .evaluate(as_of, &cal, &curve, &curve, &bus252, |dt| {
            fixings.get(&dt).copied()
        })
        .expect("projected today");

    fixings.insert(as_of, cdi_annual);
    let fixed_today = cpn
        .evaluate(as_of, &cal, &curve, &curve, &bus252, |dt| {
            fixings.get(&dt).copied()
        })
        .expect("fixed today");

    assert_eq!(fixed_today.known_fixings, projected_today.known_fixings + 1);
    assert_eq!(
        fixed_today.projected_days + 1,
        projected_today.projected_days
    );
    assert!((fixed_today.compound_factor - projected_today.compound_factor).abs() < 1e-13);
    assert!((fixed_today.swaplet_rate - projected_today.swaplet_rate).abs() < 1e-13);
    assert!((fixed_today.npv - projected_today.npv).abs() < 1e-8);

    // Full swap seasoned zero-NPV check at fair rate.
    let swap = BrlCdiSwap::new(
        SwapType::Payer,
        1_000_000.0,
        start,
        end,
        end,
        0.125,
        0.0,
        true,
    )
    .unwrap();
    let sv = swap
        .evaluate(as_of, &cal, &curve, &curve, &bus252, |dt| {
            fixings.get(&dt).copied()
        })
        .expect("seasoned swap");
    assert!((sv.fair_fixed_rate - cdi_annual).abs() < 1e-12);
    assert!(sv.npv.abs() < 1e-7);
}

// =============================================================================
// 3. Duration-Adjusted CMS Coupon & TSR Pricer
// =============================================================================

#[test]
fn duration_adjusted_cms_exact_duration_factor_and_duration_zero_parity_with_linear_tsr() {
    // 1. Exact D(S) and derivatives including exact removable point S = 0 where D(0) = d.
    assert!((cms_duration_adjustment(0.0, 0).unwrap() - 1.0).abs() < 1e-15);
    assert!((cms_duration_adjustment(0.0, 7).unwrap() - 7.0).abs() < 1e-15);
    assert!((cms_duration_adjustment(0.05, 0).unwrap() - 1.0).abs() < 1e-15);
    for &d_val in &[1usize, 5, 10] {
        for &s in &[-0.02, 0.0, 0.035, 0.08] {
            let adj = cms_duration_adjustment(s, d_val).unwrap();
            let (r, rp, rpp) = duration_adjusted_rate_and_derivs(s, d_val).unwrap();
            let exact_r = 1.0 - (1.0 + s).powi(-(d_val as i32));
            assert!((r - s * adj).abs() < 1e-14);
            assert!((r - exact_r).abs() < 1e-14);
            // AD check of first derivative against analytic R'(S)
            let s_dual = Dual::<1>::variable(s, 0);
            let (r_d, _, _) = duration_adjusted_rate_and_derivs(s_dual, d_val).unwrap();
            assert!((r_d.d[0] - rp).abs() < 1e-12);
            // Finite difference check of R''(S)
            let h = 1e-6;
            let (_, rp_p, _) = duration_adjusted_rate_and_derivs(s + h, d_val).unwrap();
            let (_, rp_m, _) = duration_adjusted_rate_and_derivs(s - h, d_val).unwrap();
            assert!(((rp_p - rp_m) / (2.0 * h) - rpp).abs() < 1e-7);
        }
    }

    // 2. Exact parity at duration == 0 against existing ql_rates::LinearTsrCmsPricer.
    let as_of = d(2025, 1, 2);
    let fixing = d(2029, 1, 2); // 4Y expiry
    let cpn_start = fixing;
    let cpn_end = d(2030, 1, 2);
    let pay_date = cpn_end;
    let dc = DayCounter::Act365Fixed;
    let curve = FlatForwardCurve::with_day_counter(as_of, 0.03, dc.clone());

    let mut swap_coupons = Vec::new();
    let mut times = vec![dc.year_fraction(as_of, fixing, None, None)];
    let mut prev = fixing;
    for yr in 1..=10 {
        let pd = d(2029 + yr, 1, 2);
        let tau = dc.year_fraction(prev, pd, None, None);
        swap_coupons.push(CmsUnderlyingSwapCoupon {
            payment_date: pd,
            accrual_fraction: tau,
        });
        times.push(dc.year_fraction(as_of, pd, None, None));
        prev = pd;
    }

    let cpn_d0 = DurationAdjustedCmsCoupon::new(
        cpn_start,
        cpn_end,
        pay_date,
        fixing,
        fixing,
        swap_coupons,
        1.0,
        dc.year_fraction(cpn_start, cpn_end, None, None),
        0,
        1.0,
        0.0,
    )
    .expect("duration=0 CMS coupon");

    let mean_rev = 0.02;
    let normal_vol = 0.0075;
    let pricer_d0 = TsrDurationAdjustedCmsPricer::new(
        TsrAnnuityMappingSpec::Linear {
            mean_reversion: mean_rev,
        },
        CmsSwaptionSmile::FlatNormal { vol: normal_vol },
        -0.5,
        0.5,
        64,
    )
    .expect("pricer");

    let ref_pricer = LinearTsrCmsPricer {
        mean_reversion: mean_rev,
    };
    let t_fix = dc.year_fraction(as_of, fixing, None, None);
    let t_pay = dc.year_fraction(as_of, pay_date, None, None);
    let df_pay = curve.discount_factor(t_pay);

    let swaplet_new = pricer_d0
        .swaplet_rate(&cpn_d0, as_of, &curve, &curve, &dc, None)
        .unwrap();
    let swaplet_ref = ref_pricer.cms_swaplet_rate(&curve, t_fix, t_pay, &times, |_| normal_vol);
    assert!(
        (swaplet_new - swaplet_ref).abs() < 1e-7,
        "duration=0 swaplet mismatch: {swaplet_new} vs {swaplet_ref}"
    );

    for &strike in &[0.015, 0.030, 0.045] {
        let cap_new = pricer_d0
            .caplet_rate(&cpn_d0, strike, as_of, &curve, &curve, &dc, None)
            .unwrap();
        let cap_ref = ref_pricer
            .cms_caplet_price(&curve, t_fix, t_pay, &times, strike, |_| normal_vol)
            / df_pay;
        let flr_new = pricer_d0
            .floorlet_rate(&cpn_d0, strike, as_of, &curve, &curve, &dc, None)
            .unwrap();
        let flr_ref = ref_pricer
            .cms_floorlet_price(&curve, t_fix, t_pay, &times, strike, |_| normal_vol)
            / df_pay;
        // Closed-form Stein's lemma exact normal Linear-TSR caplet & floorlet rates:
        // E[(1 + c(S - S0))(S - K)^+] = C_Bach(S0, K, sigma_T) + c * sigma_T^2 * Phi((S0 - K)/sigma_T).
        let val_d0 = pricer_d0
            .price_coupon(&cpn_d0, as_of, &curve, &curve, &dc, None)
            .unwrap();
        let s0 = val_d0.forward_swap_rate;
        let c_slope = val_d0.tsr_slope;
        let sig_t = normal_vol * t_fix.sqrt();
        let d_norm = (s0 - strike) / sig_t;
        let exact_cap = (s0 - strike) * d_norm.norm_cdf()
            + sig_t * d_norm.norm_pdf()
            + c_slope * sig_t * sig_t * d_norm.norm_cdf();
        let exact_flr = (strike - s0) * (-d_norm).norm_cdf() + sig_t * d_norm.norm_pdf()
            - c_slope * sig_t * sig_t * (-d_norm).norm_cdf();
        assert!(
            (cap_new - exact_cap).abs() < 1e-12,
            "duration=0 caplet vs Stein exact at K={strike}: {cap_new} vs {exact_cap}"
        );
        assert!(
            (flr_new - exact_flr).abs() < 1e-12,
            "duration=0 floorlet vs Stein exact at K={strike}: {flr_new} vs {exact_flr}"
        );
        // Existing LinearTsrCmsPricer uses a single unsplit 32-pt GL rule (small ~4e-6 kink error for ITM strikes).
        assert!(
            (cap_new - cap_ref).abs() < 1e-5,
            "duration=0 caplet vs LinearTsrCmsPricer at K={strike}: {cap_new} vs {cap_ref}"
        );
        assert!(
            (flr_new - flr_ref).abs() < 1e-5,
            "duration=0 floorlet vs LinearTsrCmsPricer at K={strike}: {flr_new} vs {flr_ref}"
        );
    }
}

#[test]
fn duration_adjusted_cms_call_put_parity_linear_exponential_normal_and_shifted_sabr() {
    let as_of = d(2025, 1, 2);
    let fixing = d(2028, 1, 2); // 3Y expiry
    let cpn_start = fixing;
    let cpn_end = d(2029, 1, 2);
    let pay_date = d(2029, 1, 4);
    let cal = BitsetCalendar::null_calendar();
    let dc = DayCounter::Act365Fixed;

    let disc = FlatForwardCurve::with_day_counter(as_of, 0.025, dc.clone());
    let fwd = FlatForwardCurve::with_day_counter(as_of, 0.032, dc.clone());

    let mappings = [
        TsrAnnuityMappingSpec::Linear {
            mean_reversion: 0.025,
        },
        TsrAnnuityMappingSpec::Exponential {
            mean_reversion: 0.025,
        },
    ];
    let smiles = [
        CmsSwaptionSmile::FlatNormal { vol: 0.0080 },
        CmsSwaptionSmile::NormalSabr {
            alpha: 0.0085,
            beta: 0.0,
            rho: -0.25,
            nu: 0.35,
        },
        CmsSwaptionSmile::ShiftedSabr {
            alpha: 0.14,
            beta: 0.5,
            rho: -0.20,
            nu: 0.30,
            shift: 0.03,
        },
    ];

    for &duration in &[0usize, 1, 5, 10] {
        let coupon = DurationAdjustedCmsCoupon::from_swap_tenor(
            cpn_start,
            cpn_end,
            pay_date,
            fixing,
            fixing,
            Period::Years(10),
            Period::Years(1),
            &dc,
            &dc,
            &cal,
            BusinessDayConvention::Unadjusted,
            1_000_000.0,
            duration,
            1.0,
            0.0,
        )
        .expect("coupon");

        for &mapping in &mappings {
            for &smile in &smiles {
                let pricer =
                    TsrDurationAdjustedCmsPricer::new(mapping, smile, -0.25, 0.35, 64).unwrap();
                let val = pricer
                    .price_coupon(&coupon, as_of, &disc, &fwd, &dc, None)
                    .expect("price_coupon");

                // Strikes spanning below, near, and above ATM effective rate R(S_0).
                let atm_eff = coupon
                    .effective_index_fixing(val.forward_swap_rate)
                    .unwrap();
                let strikes = [atm_eff - 0.015, atm_eff, atm_eff + 0.02];

                for &k in &strikes {
                    let cap = pricer
                        .caplet_rate(&coupon, k, as_of, &disc, &fwd, &dc, None)
                        .expect("caplet");
                    let flr = pricer
                        .floorlet_rate(&coupon, k, as_of, &disc, &fwd, &dc, None)
                        .expect("floorlet");
                    assert!(cap >= -1e-12 && flr >= -1e-12);
                    // Exact call-put parity: swaplet == caplet(K) - floorlet(K) + K
                    let parity_err = (val.swaplet_rate - (cap - flr + k)).abs();
                    assert!(
                        parity_err < 1e-9,
                        "call-put parity failed (d={duration}, mapping={mapping:?}, smile={smile:?}, K={k}): err={parity_err}"
                    );
                }
            }
        }
    }

    // Historical fixing test (matching QuantExt testHistoricalValues).
    let past_fixing = d(2024, 6, 15);
    let hist_cpn = DurationAdjustedCmsCoupon::from_swap_tenor(
        d(2024, 6, 17),
        d(2025, 6, 17),
        d(2025, 6, 19),
        past_fixing,
        d(2024, 6, 17),
        Period::Years(10),
        Period::Years(1),
        &dc,
        &dc,
        &cal,
        BusinessDayConvention::Unadjusted,
        1.0,
        10,
        1.25,
        0.005,
    )
    .unwrap();
    let pricer = TsrDurationAdjustedCmsPricer::new(
        TsrAnnuityMappingSpec::Linear {
            mean_reversion: 0.01,
        },
        CmsSwaptionSmile::FlatNormal { vol: 0.005 },
        -0.3,
        0.3,
        32,
    )
    .unwrap();
    let s_fix = 0.025;
    let expected = 1.25 * s_fix * cms_duration_adjustment(s_fix, 10).unwrap() + 0.005;
    let swaplet_hist = pricer
        .swaplet_rate(&hist_cpn, as_of, &disc, &fwd, &dc, Some(s_fix))
        .unwrap();
    let cap_hist = pricer
        .caplet_rate(&hist_cpn, 0.20, as_of, &disc, &fwd, &dc, Some(s_fix))
        .unwrap();
    let flr_hist = pricer
        .floorlet_rate(&hist_cpn, 0.20, as_of, &disc, &fwd, &dc, Some(s_fix))
        .unwrap();
    assert!((swaplet_hist - expected).abs() < 1e-14);
    assert!((swaplet_hist - (cap_hist - flr_hist + 0.20)).abs() < 1e-14);
}

// =============================================================================
// 4. Multi-Leg Option + LgmConvolutionSolver & LgmFdSolver
// =============================================================================

#[test]
fn multileg_european_swaption_parity_against_jamshidian_analytic() {
    let as_of = d(2025, 1, 2);
    let swap_start = d(2027, 1, 2); // 2Y expiry
    let swap_maturity = d(2034, 1, 2); // 7Y tenor
    let cal = BitsetCalendar::null_calendar();
    let dc = DayCounter::Act365Fixed;

    let curve = FlatForwardCurve::with_day_counter(as_of, 0.032, dc.clone());
    // Piecewise-constant Hull-White / LGM1F model
    let lgm = IrLgm1fParametrization::from_hull_white_piecewise(
        vec![1.0, 3.0],
        vec![0.025, 0.030, 0.035],
        vec![0.009, 0.011, 0.0085],
    )
    .expect("piecewise LGM1F");

    let conv_linear = LgmConvolutionSolver::new(7.0, 16, 7.0, 32).expect("conv linear");
    let conv_cubic = LgmConvolutionSolver::with_options(
        7.0,
        16,
        7.0,
        32,
        LgmConvolutionQuadrature::HaganLinear,
        LgmConvolutionInterpolation::NaturalCubic,
        None,
    )
    .expect("conv cubic");
    let conv_gh = LgmConvolutionSolver::with_options(
        6.0,
        16,
        7.0,
        32,
        LgmConvolutionQuadrature::GaussHermite,
        LgmConvolutionInterpolation::NaturalCubic,
        None,
    )
    .expect("conv GH");
    let fd_solver = LgmFdSolver::new(201, 24).expect("FD solver");

    let expiry = dc.year_fraction(as_of, swap_start, None, None);
    let mut payment_times = Vec::new();
    let mut accruals = Vec::new();
    let mut prev = swap_start;
    for yr in 1..=7 {
        let pd = d(2027 + yr, 1, 2);
        payment_times.push(dc.year_fraction(as_of, pd, None, None));
        accruals.push(dc.year_fraction(prev, pd, None, None));
        prev = pd;
    }

    for &is_payer in &[true, false] {
        for &strike in &[0.024, 0.0325, 0.042] {
            let analytic = price_lgm1f_european_swaption(
                &lgm,
                &curve,
                expiry,
                expiry,
                &payment_times,
                &accruals,
                strike,
                is_payer,
            )
            .expect("Jamshidian analytic");

            let opt = DatedMultiLegOption::vanilla_swaption(
                is_payer,
                1.0,
                swap_start,
                swap_maturity,
                strike,
                Period::Years(1),
                Period::Months(6),
                &dc,
                &dc,
                &cal,
                BusinessDayConvention::Unadjusted,
                0.0,
                0,
                MultiLegExercise::European {
                    exercise_date: swap_start,
                    rebate: None,
                },
            )
            .expect("European swaption");

            let res_conv = conv_linear
                .price(&opt, as_of, &lgm, &curve, &curve, &dc)
                .expect("conv");
            let res_cubic = conv_cubic
                .price(&opt, as_of, &lgm, &curve, &curve, &dc)
                .expect("conv cubic");
            let res_gh = conv_gh
                .price(&opt, as_of, &lgm, &curve, &curve, &dc)
                .expect("conv GH");
            let res_fd = fd_solver
                .price(&opt, as_of, &lgm, &curve, &curve, &dc)
                .expect("FD");

            assert!(
                (res_conv.npv - analytic).abs() < 1e-4,
                "Conv vs Jamshidian failed (payer={is_payer}, K={strike}): {} vs {}",
                res_conv.npv,
                analytic
            );
            assert!(
                (res_cubic.npv - analytic).abs() < 1e-4,
                "Hagan-Cubic vs Jamshidian failed (payer={is_payer}, K={strike}): {} vs {}",
                res_cubic.npv,
                analytic
            );
            assert!(
                (res_gh.npv - analytic).abs() < 1e-4,
                "GH-Cubic vs Jamshidian failed (payer={is_payer}, K={strike}): {} vs {}",
                res_gh.npv,
                analytic
            );
            assert!(
                (res_fd.npv - analytic).abs() < 1e-4,
                "FD vs Jamshidian failed (payer={is_payer}, K={strike}): {} vs {}",
                res_fd.npv,
                analytic
            );

            // Underlying swap PV exact check.
            let mut fixed_pv = 0.0;
            for (&tp, &tau) in payment_times.iter().zip(accruals.iter()) {
                fixed_pv += strike * tau * curve.discount_factor(tp);
            }
            let float_pv = curve.discount_factor(expiry)
                - curve.discount_factor(*payment_times.last().unwrap());
            let expected_und = if is_payer {
                float_pv - fixed_pv
            } else {
                fixed_pv - float_pv
            };
            // Underlying swap PV exact check:
            // Piecewise-linear Hagan convolution has O((H*sigma/ny)^2) ~ 4e-6 Jensen quadrature
            // error on convex exponential bonds; GH + NaturalCubic is accurate to < 1e-7.
            assert!(
                (res_conv.underlying_npv - expected_und).abs() < 1e-5,
                "conv underlying_npv {} vs expected {} (diff={})",
                res_conv.underlying_npv,
                expected_und,
                (res_conv.underlying_npv - expected_und).abs()
            );
            assert!(
                (res_gh.underlying_npv - expected_und).abs() < 1e-7,
                "gh underlying_npv {} vs expected {} (diff={})",
                res_gh.underlying_npv,
                expected_und,
                (res_gh.underlying_npv - expected_und).abs()
            );
            assert!(
                (res_fd.underlying_npv - expected_und).abs() < 2e-5,
                "fd underlying_npv {} vs expected {} (diff={})",
                res_fd.underlying_npv,
                expected_und,
                (res_fd.underlying_npv - expected_und).abs()
            );
        }
    }
}

#[test]
fn multileg_bermudan_swaption_convolution_vs_fd_parity() {
    let as_of = d(2025, 1, 2);
    let swap_start = d(2026, 1, 2); // 1Y forward
    let swap_maturity = d(2035, 1, 2); // 9Y underlying swap (10Y total maturity)
    let cal = BitsetCalendar::null_calendar();
    let dc = DayCounter::Act365Fixed;

    let disc = FlatForwardCurve::with_day_counter(as_of, 0.025, dc.clone());
    let fwd = FlatForwardCurve::with_day_counter(as_of, 0.028, dc.clone());

    // Piecewise Hull-White adaptor similar to QuantExt BermudanTestData
    let step_times: Vec<f64> = (1..9).map(|y| y as f64).collect();
    let sigmas: Vec<f64> = (0..9)
        .map(|i| 0.0055 + 0.0035 * (-0.2 * (i as f64)).exp())
        .collect();
    let kappas = vec![0.03; 9];
    let lgm =
        IrLgm1fParametrization::from_hull_white_piecewise(step_times, kappas, sigmas).unwrap();

    let exercise_dates: Vec<Date> = (0..9).map(|i| d(2026 + i, 1, 2)).collect();
    let conv_hagan = LgmConvolutionSolver::new(7.0, 16, 7.0, 32).unwrap();
    let conv_gh = LgmConvolutionSolver::with_options(
        6.0,
        8,
        7.0,
        24,
        LgmConvolutionQuadrature::GaussHermite,
        LgmConvolutionInterpolation::NaturalCubic,
        None,
    )
    .unwrap();
    let fd_solver = LgmFdSolver::new(201, 24).unwrap();

    for &is_payer in &[true, false] {
        let bermudan = DatedMultiLegOption::vanilla_swaption(
            is_payer,
            1.0,
            swap_start,
            swap_maturity,
            0.0285,
            Period::Years(1),
            Period::Months(6),
            &dc,
            &dc,
            &cal,
            BusinessDayConvention::Unadjusted,
            0.0,
            0,
            MultiLegExercise::Bermudan {
                exercise_dates: exercise_dates.clone(),
                rebates: None,
            },
        )
        .expect("Bermudan swaption");

        let v_conv = conv_hagan
            .price(&bermudan, as_of, &lgm, &disc, &fwd, &dc)
            .expect("conv price");
        let v_gh = conv_gh
            .price(&bermudan, as_of, &lgm, &disc, &fwd, &dc)
            .expect("GH price");
        let v_fd = fd_solver
            .price(&bermudan, as_of, &lgm, &disc, &fwd, &dc)
            .expect("FD price");

        // Tight parity (< 2e-4) between independent Convolution and Crank-Nicolson+Rannacher FD solvers!
        assert!(
            (v_conv.npv - v_fd.npv).abs() < 2e-4,
            "Bermudan Conv vs FD mismatch (payer={is_payer}): conv={} fd={} diff={}",
            v_conv.npv,
            v_fd.npv,
            (v_conv.npv - v_fd.npv).abs()
        );
        assert!(
            (v_conv.npv - v_gh.npv).abs() < 1e-4,
            "Bermudan Hagan vs GH-Cubic mismatch (payer={is_payer}): {} vs {}",
            v_conv.npv,
            v_gh.npv
        );

        // Bermudan option must strictly dominate the best single-date European option.
        let max_euro = v_conv.european_npvs.iter().copied().fold(0.0_f64, f64::max);
        assert!(
            v_conv.npv > max_euro + 1e-4,
            "Bermudan {} should exceed max European {}",
            v_conv.npv,
            max_euro
        );
        assert_eq!(v_conv.european_npvs.len(), 9);
    }
}

#[test]
fn multileg_stepped_notional_capped_ibor_ois_notice_period_and_ad() {
    let as_of = d(2025, 1, 2);
    let dc = DayCounter::Act365Fixed;
    let cal = BitsetCalendar::null_calendar();
    let disc = FlatForwardCurve::with_day_counter(as_of, 0.03, dc.clone());
    let fwd = FlatForwardCurve::with_day_counter(as_of, 0.034, dc.clone());
    let lgm = IrLgm1fParametrization::from_hull_white_constant(0.03, 0.010).unwrap();

    // 3-leg Bermudan option:
    // Leg 0 (payer): stepped/amortizing fixed leg (notional steps down 1.0 -> 0.5)
    // Leg 1 (receiver): capped/floored IBOR floating leg (60% weight)
    // Leg 2 (receiver): compounded OIS leg (40% weight, floored at 1.5%)
    let mut fixed_flows = Vec::new();
    let mut ibor_flows = Vec::new();
    let mut ois_flows = Vec::new();
    let mut ex_dates = Vec::new();

    for yr in 0..5 {
        let s = d(2026 + yr, 1, 2);
        let e = d(2027 + yr, 1, 2);
        let tau = dc.year_fraction(s, e, None, None);
        let notl = 1.0 - 0.1 * (yr as f64);
        ex_dates.push(s);

        fixed_flows.push(MultiLegCashflow::FixedCoupon {
            accrual_start: s,
            accrual_end: e,
            payment_date: e,
            notional: notl,
            rate: 0.034,
            accrual_fraction: tau,
        });
        ibor_flows.push(MultiLegCashflow::IborCoupon {
            accrual_start: s,
            accrual_end: e,
            fixing_date: s,
            fixing_start: s,
            fixing_end: e,
            payment_date: e,
            notional: 0.6 * notl,
            accrual_fraction: tau,
            index_accrual_fraction: tau,
            gearing: 1.0,
            spread: 0.001,
            cap: Some(0.055),
            floor: Some(0.015),
            historical_fixing: None,
        });
        ois_flows.push(MultiLegCashflow::OisCoupon {
            accrual_start: s,
            accrual_end: e,
            payment_date: e,
            notional: 0.4 * notl,
            accrual_fraction: tau,
            gearing: 1.0,
            spread: 0.002,
            cap: None,
            floor: Some(0.015),
            accrued_compound_factor: None,
            remaining_start: None,
        });
    }

    let opt = DatedMultiLegOption::new(
        vec![
            MultiLegSpec {
                is_payer: true,
                cashflows: fixed_flows,
            },
            MultiLegSpec {
                is_payer: false,
                cashflows: ibor_flows,
            },
            MultiLegSpec {
                is_payer: false,
                cashflows: ois_flows,
            },
        ],
        MultiLegExercise::Bermudan {
            exercise_dates: ex_dates.clone(),
            rebates: Some(
                ex_dates
                    .iter()
                    .map(|&ed| MultiLegRebate {
                        amount: -0.002,
                        payment_date: ed,
                    })
                    .collect(),
            ),
        },
        None,
        false,
    )
    .expect("3-leg Bermudan");

    let conv = LgmConvolutionSolver::new(7.0, 16, 7.0, 32).unwrap();
    let fd = LgmFdSolver::new(201, 24).unwrap();

    let v_conv = conv.price(&opt, as_of, &lgm, &disc, &fwd, &dc).unwrap();
    let v_fd = fd.price(&opt, as_of, &lgm, &disc, &fwd, &dc).unwrap();
    assert!(
        (v_conv.npv - v_fd.npv).abs() < 2e-4,
        "3-leg capped/OIS Bermudan Conv vs FD mismatch: {} vs {}",
        v_conv.npv,
        v_fd.npv
    );
    assert!((v_conv.underlying_npv - v_fd.underlying_npv).abs() < 2e-4);

    // Notice period test: a 5-day notice period when exercise date == accrual_start pushes
    // settlement past accrual_start, excluding each exercise date's immediate coupon.
    let opt_notice = DatedMultiLegOption {
        notice_period: Some(MultiLegNoticePeriod {
            days: 5,
            calendar: cal.clone(),
            convention: BusinessDayConvention::Following,
        }),
        ..opt.clone()
    };
    let v_notice = conv
        .price(&opt_notice, as_of, &lgm, &disc, &fwd, &dc)
        .unwrap();
    assert!(v_notice.npv < v_conv.npv);

    // No-exercise mode returns underlying_npv directly.
    let opt_no_ex = DatedMultiLegOption {
        exercise: MultiLegExercise::None,
        ..opt
    };
    let v_no_ex = conv
        .price(&opt_no_ex, as_of, &lgm, &disc, &fwd, &dc)
        .unwrap();
    assert!((v_no_ex.npv - v_no_ex.underlying_npv).abs() < 1e-14);
    assert!(v_no_ex.european_npvs.is_empty());

    // Exercise date == accrual_start with fixing_days = 2 (fixing_date < exercise_date):
    // verify zero double-counting of underlying_npv!
    let opt_fix_lag = DatedMultiLegOption::vanilla_swaption(
        true,
        1.0,
        d(2027, 1, 2),
        d(2032, 1, 2),
        0.032,
        Period::Years(1),
        Period::Months(6),
        &dc,
        &dc,
        &cal,
        BusinessDayConvention::Unadjusted,
        0.0,
        2,
        MultiLegExercise::European {
            exercise_date: d(2027, 1, 2),
            rebate: None,
        },
    )
    .unwrap();
    let opt_no_lag = DatedMultiLegOption::vanilla_swaption(
        true,
        1.0,
        d(2027, 1, 2),
        d(2032, 1, 2),
        0.032,
        Period::Years(1),
        Period::Months(6),
        &dc,
        &dc,
        &cal,
        BusinessDayConvention::Unadjusted,
        0.0,
        0,
        MultiLegExercise::European {
            exercise_date: d(2027, 1, 2),
            rebate: None,
        },
    )
    .unwrap();
    let v_lag = conv
        .price(&opt_fix_lag, as_of, &lgm, &disc, &disc, &dc)
        .unwrap();
    let v_nolag = conv
        .price(&opt_no_lag, as_of, &lgm, &disc, &disc, &dc)
        .unwrap();
    assert!(
        (v_lag.underlying_npv - v_nolag.underlying_npv).abs() < 1e-5,
        "fix_lag underlying_npv {} vs nolag {} (diff={})",
        v_lag.underlying_npv,
        v_nolag.underlying_npv,
        (v_lag.underlying_npv - v_nolag.underlying_npv).abs()
    );
    assert!(
        (v_lag.npv - v_nolag.npv).abs() < 1e-5,
        "fix_lag npv {} vs nolag {} (diff={})",
        v_lag.npv,
        v_nolag.npv,
        (v_lag.npv - v_nolag.npv).abs()
    );

    // AD sensitivity check through BOTH LgmConvolutionSolver and LgmFdSolver wrt fixed rate.
    let k0 = 0.032;
    let make_euro = |k: Dual<1>| {
        DatedMultiLegOption::vanilla_swaption(
            true,
            Dual::from_value(1.0),
            d(2027, 1, 2),
            d(2032, 1, 2),
            k,
            Period::Years(1),
            Period::Months(6),
            &dc,
            &dc,
            &cal,
            BusinessDayConvention::Unadjusted,
            Dual::from_value(0.0),
            0,
            MultiLegExercise::European {
                exercise_date: d(2027, 1, 2),
                rebate: None,
            },
        )
        .unwrap()
    };
    let curve_d =
        FlatForwardCurve::with_day_counter(as_of, Dual::<1>::from_value(0.032), dc.clone());
    let lgm_d = IrLgm1fParametrization::from_hull_white_constant(
        Dual::<1>::from_value(0.03),
        Dual::<1>::from_value(0.010),
    )
    .unwrap();

    let conv_smooth = LgmConvolutionSolver::with_options(
        7.0,
        16,
        7.0,
        32,
        LgmConvolutionQuadrature::HaganLinear,
        LgmConvolutionInterpolation::Linear,
        Some(1e-4),
    )
    .unwrap();
    let fd_smooth = LgmFdSolver::with_options(251, 24, 6.5, Some(2.0), 2, Some(1e-4)).unwrap();

    let d_conv = conv_smooth
        .price(
            &make_euro(Dual::variable(k0, 0)),
            as_of,
            &lgm_d,
            &curve_d,
            &curve_d,
            &dc,
        )
        .unwrap()
        .npv;
    let d_fd = fd_smooth
        .price(
            &make_euro(Dual::variable(k0, 0)),
            as_of,
            &lgm_d,
            &curve_d,
            &curve_d,
            &dc,
        )
        .unwrap()
        .npv;

    let eps = 1e-6;
    let f_conv_p = conv_smooth
        .price(
            &make_euro(Dual::from_value(k0 + eps)),
            as_of,
            &lgm_d,
            &curve_d,
            &curve_d,
            &dc,
        )
        .unwrap()
        .npv
        .val();
    let f_conv_m = conv_smooth
        .price(
            &make_euro(Dual::from_value(k0 - eps)),
            as_of,
            &lgm_d,
            &curve_d,
            &curve_d,
            &dc,
        )
        .unwrap()
        .npv
        .val();
    let fd_deriv_conv = (f_conv_p - f_conv_m) / (2.0 * eps);
    let f_fd_p = fd_smooth
        .price(
            &make_euro(Dual::from_value(k0 + eps)),
            as_of,
            &lgm_d,
            &curve_d,
            &curve_d,
            &dc,
        )
        .unwrap()
        .npv
        .val();
    let f_fd_m = fd_smooth
        .price(
            &make_euro(Dual::from_value(k0 - eps)),
            as_of,
            &lgm_d,
            &curve_d,
            &curve_d,
            &dc,
        )
        .unwrap()
        .npv
        .val();
    let fd_deriv_fd = (f_fd_p - f_fd_m) / (2.0 * eps);

    // Exact AD-vs-finite-difference parity for BOTH solvers independently:
    assert!(
        (d_conv.d[0] - fd_deriv_conv).abs() < 1e-6,
        "Conv AD deriv {} vs Conv FD {}",
        d_conv.d[0],
        fd_deriv_conv
    );
    assert!(
        (d_fd.d[0] - fd_deriv_fd).abs() < 1e-6,
        "FD AD deriv {} vs FD FD {}",
        d_fd.d[0],
        fd_deriv_fd
    );
    // And verify both match analytic Jamshidian strike derivative closely:
    let expiry_ad = dc.year_fraction(as_of, d(2027, 1, 2), None, None);
    let mut pt_ad = Vec::new();
    let mut acc_ad = Vec::new();
    let mut prev_ad = d(2027, 1, 2);
    for yr in 1..=5 {
        let pd = d(2027 + yr, 1, 2);
        pt_ad.push(dc.year_fraction(as_of, pd, None, None));
        acc_ad.push(dc.year_fraction(prev_ad, pd, None, None));
        prev_ad = pd;
    }
    let analytic_d = price_lgm1f_european_swaption(
        &lgm_d,
        &curve_d,
        expiry_ad,
        expiry_ad,
        &pt_ad,
        &acc_ad,
        Dual::variable(k0, 0),
        true,
    )
    .unwrap();
    assert!(
        (d_fd.d[0] - analytic_d.d[0]).abs() < 2e-2,
        "FD AD deriv {} vs analytic {}",
        d_fd.d[0],
        analytic_d.d[0]
    );
    assert!(
        (d_conv.d[0] - analytic_d.d[0]).abs() < 2e-2,
        "Conv AD deriv {} vs analytic {}",
        d_conv.d[0],
        analytic_d.d[0]
    );

    // Invalid option triggers TapeScope rollback without panic.
    let invalid = DatedMultiLegOption::<f64>::new(vec![], MultiLegExercise::None, None, false);
    assert!(matches!(invalid, Err(MultiLegLgmError::InvalidTerms(_))));
}

#[test]
fn brl_cdi_and_cms_ad_sensitivities_plus_multileg_zero_vol_and_even_fd_grid() {
    let as_of = d(2025, 1, 2);
    let dc = DayCounter::Act365Fixed;

    // 1. BRL CDI AD sensitivities (Dual) wrt forward curve rate & fixed rate.
    let cal_br = BitsetCalendar::brazil_settlement();
    let bus252 = DayCounter::Business252(Arc::new(cal_br.clone()));
    let end_br = d(2026, 1, 2);
    let r_c0 = (1.11_f64).ln();
    let k_br0 = 0.105;

    let brl_eval = |rc: f64, kf: f64| -> (f64, f64) {
        let fwd = FlatForwardCurve::with_day_counter(as_of, rc, bus252.clone());
        let disc = FlatForwardCurve::with_day_counter(as_of, rc, bus252.clone());
        let sw = BrlCdiSwap::new(
            SwapType::Payer,
            1_000_000.0,
            as_of,
            end_br,
            end_br,
            kf,
            0.0,
            true,
        )
        .unwrap();
        let v = sw
            .evaluate(as_of, &cal_br, &fwd, &disc, &bus252, |_| None)
            .unwrap();
        (v.npv, v.fair_fixed_rate)
    };
    let fwd_d =
        FlatForwardCurve::with_day_counter(as_of, Dual::<2>::variable(r_c0, 0), bus252.clone());
    let disc_d =
        FlatForwardCurve::with_day_counter(as_of, Dual::<2>::variable(r_c0, 0), bus252.clone());
    let sw_d = BrlCdiSwap::new(
        SwapType::Payer,
        Dual::<2>::from_value(1_000_000.0),
        as_of,
        end_br,
        end_br,
        Dual::<2>::variable(k_br0, 1),
        Dual::<2>::from_value(0.0),
        true,
    )
    .unwrap();
    let v_d = sw_d
        .evaluate(as_of, &cal_br, &fwd_d, &disc_d, &bus252, |_| None)
        .unwrap();
    let eps = 1e-6;
    let (npv_rp, fair_rp) = brl_eval(r_c0 + eps, k_br0);
    let (npv_rm, fair_rm) = brl_eval(r_c0 - eps, k_br0);
    let (npv_kp, _) = brl_eval(r_c0, k_br0 + eps);
    let (npv_km, _) = brl_eval(r_c0, k_br0 - eps);
    assert!((v_d.npv.d[0] - (npv_rp - npv_rm) / (2.0 * eps)).abs() < 1e-3);
    assert!((v_d.npv.d[1] - (npv_kp - npv_km) / (2.0 * eps)).abs() < 1e-3);
    assert!((v_d.fair_fixed_rate.d[0] - (fair_rp - fair_rm) / (2.0 * eps)).abs() < 1e-8);

    // 2. Duration-Adjusted CMS AD sensitivities (Dual) wrt normal vol & mean reversion.
    let cal_null = BitsetCalendar::null_calendar();
    let fixing = d(2028, 1, 2);
    let cms_eval = |vol: f64, mr: f64| -> f64 {
        let curve = FlatForwardCurve::with_day_counter(as_of, 0.03, dc.clone());
        let cpn = DurationAdjustedCmsCoupon::from_swap_tenor(
            fixing,
            d(2029, 1, 2),
            d(2029, 1, 2),
            fixing,
            fixing,
            Period::Years(10),
            Period::Years(1),
            &dc,
            &dc,
            &cal_null,
            BusinessDayConvention::Unadjusted,
            1.0,
            5,
            1.0,
            0.0,
        )
        .unwrap();
        let pricer = TsrDurationAdjustedCmsPricer::new(
            TsrAnnuityMappingSpec::Exponential { mean_reversion: mr },
            CmsSwaptionSmile::FlatNormal { vol },
            -0.25,
            0.35,
            48,
        )
        .unwrap();
        pricer
            .swaplet_rate(&cpn, as_of, &curve, &curve, &dc, None)
            .unwrap()
    };
    let (v0, mr0) = (0.008, 0.02);
    let curve_cms_d =
        FlatForwardCurve::with_day_counter(as_of, Dual::<2>::from_value(0.03), dc.clone());
    let cpn_d = DurationAdjustedCmsCoupon::from_swap_tenor(
        fixing,
        d(2029, 1, 2),
        d(2029, 1, 2),
        fixing,
        fixing,
        Period::Years(10),
        Period::Years(1),
        &dc,
        &dc,
        &cal_null,
        BusinessDayConvention::Unadjusted,
        Dual::<2>::from_value(1.0),
        5,
        Dual::<2>::from_value(1.0),
        Dual::<2>::from_value(0.0),
    )
    .unwrap();
    let pricer_d = TsrDurationAdjustedCmsPricer::new(
        TsrAnnuityMappingSpec::Exponential {
            mean_reversion: Dual::<2>::variable(mr0, 1),
        },
        CmsSwaptionSmile::FlatNormal {
            vol: Dual::<2>::variable(v0, 0),
        },
        -0.25,
        0.35,
        48,
    )
    .unwrap();
    let sr_d = pricer_d
        .swaplet_rate(&cpn_d, as_of, &curve_cms_d, &curve_cms_d, &dc, None)
        .unwrap();
    let fd_v = (cms_eval(v0 + eps, mr0) - cms_eval(v0 - eps, mr0)) / (2.0 * eps);
    let fd_mr = (cms_eval(v0, mr0 + eps) - cms_eval(v0, mr0 - eps)) / (2.0 * eps);
    assert!((sr_d.d[0] - fd_v).abs() < 1e-7);
    assert!((sr_d.d[1] - fd_mr).abs() < 1e-7);

    // 3. Multi-leg zero-vol deterministic limit & even/uniform FD grid check.
    let curve = FlatForwardCurve::with_day_counter(as_of, 0.035, dc.clone());
    let lgm_zero = IrLgm1fParametrization::from_hull_white_constant(0.03, 0.0).unwrap();
    let lgm_pos = IrLgm1fParametrization::from_hull_white_constant(0.03, 0.01).unwrap();
    let opt = DatedMultiLegOption::vanilla_swaption(
        true,
        1.0,
        d(2027, 1, 2),
        d(2032, 1, 2),
        0.025, // ITM payer swaption
        Period::Years(1),
        Period::Months(6),
        &dc,
        &dc,
        &cal_null,
        BusinessDayConvention::Unadjusted,
        0.0,
        0,
        MultiLegExercise::Bermudan {
            exercise_dates: vec![d(2027, 1, 2), d(2028, 1, 2), d(2029, 1, 2)],
            rebates: None,
        },
    )
    .unwrap();

    let conv = LgmConvolutionSolver::new(7.0, 16, 7.0, 32).unwrap();
    let fd_even_uniform = LgmFdSolver::with_options(200, 24, 6.5, None, 2, None).unwrap();

    let vz_conv = conv
        .price(&opt, as_of, &lgm_zero, &curve, &curve, &dc)
        .unwrap();
    let vz_fd = fd_even_uniform
        .price(&opt, as_of, &lgm_zero, &curve, &curve, &dc)
        .unwrap();
    assert!((vz_conv.npv - vz_conv.underlying_npv.max(0.0)).abs() < 1e-12);
    assert!((vz_fd.npv - vz_conv.npv).abs() < 1e-12);

    let vp_conv = conv
        .price(&opt, as_of, &lgm_pos, &curve, &curve, &dc)
        .unwrap();
    let vp_fd = fd_even_uniform
        .price(&opt, as_of, &lgm_pos, &curve, &curve, &dc)
        .unwrap();
    assert!((vp_conv.npv - vp_fd.npv).abs() < 2e-4);

    // 4. Duration-adjusted CMS rejects lower_bound <= -0.95 near S = -1 pole.
    let cms_cpn = DurationAdjustedCmsCoupon::from_swap_tenor(
        d(2028, 1, 2),
        d(2029, 1, 2),
        d(2029, 1, 2),
        d(2028, 1, 2),
        d(2028, 1, 2),
        Period::Years(5),
        Period::Years(1),
        &dc,
        &dc,
        &cal_null,
        BusinessDayConvention::Unadjusted,
        1.0,
        5,
        1.0,
        0.0,
    )
    .unwrap();
    let bad_cms_pricer = TsrDurationAdjustedCmsPricer::new(
        TsrAnnuityMappingSpec::Linear {
            mean_reversion: 0.01,
        },
        CmsSwaptionSmile::FlatNormal { vol: 0.008 },
        -1.5,
        0.35,
        32,
    )
    .unwrap();
    assert!(
        bad_cms_pricer
            .price_coupon(&cms_cpn, as_of, &curve, &curve, &dc, None)
            .is_err()
    );

    // 5. Settled BRL CDI coupon/swap (payment_date <= as_of) short-circuits cleanly
    // without requiring historical fixings or failing on negative gross spread factor.
    let cal_br = BitsetCalendar::brazil_settlement();
    let bus252 = DayCounter::Business252(Arc::new(cal_br.clone()));
    let settled_start = d(2024, 1, 2);
    let settled_end = d(2024, 7, 2);
    let settled_as_of = d(2025, 1, 2);
    let settled_curve = FlatForwardCurve::new(settled_as_of, 0.10);
    let settled_cpn = BrlCdiOvernightCoupon::new(
        settled_start,
        settled_end,
        settled_end,
        1_000_000.0,
        1.0,
        0.0,
        true,
    )
    .unwrap();
    let cv = settled_cpn
        .evaluate(
            settled_as_of,
            &cal_br,
            &settled_curve,
            &settled_curve,
            &bus252,
            |_| None,
        )
        .expect("settled BRL CDI coupon must not require historical fixings");
    assert_eq!(cv.npv, 0.0);
    assert_eq!(cv.payment_discount_factor, 0.0);
    assert_eq!(cv.amount, 0.0);

    let settled_swap = BrlCdiSwap::new(
        SwapType::Payer,
        1_000_000.0,
        settled_start,
        settled_end,
        settled_end,
        0.10,
        -5.0,
        true,
    )
    .unwrap();
    let sv = settled_swap
        .evaluate(
            settled_as_of,
            &cal_br,
            &settled_curve,
            &settled_curve,
            &bus252,
            |_| None,
        )
        .expect("settled BRL CDI swap must not fail on absent fixings or spread");
    assert_eq!(sv.npv, 0.0);
    assert_eq!(sv.payment_discount_factor, 0.0);
    assert_eq!(sv.fair_fixed_rate, 0.0);
}
