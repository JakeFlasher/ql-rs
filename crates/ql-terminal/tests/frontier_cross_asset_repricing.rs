use ql_terminal::prelude::*;
use ql_terminal::{
    DeskWorkstation, TabId, sota_cross_asset_desk_live_metric, sprint5_frontier_desk_live_metric,
};

fn close(value: f64, expected: f64, tolerance: f64) {
    assert!(
        (value - expected).abs() <= tolerance,
        "{value} != {expected}"
    );
}

#[test]
fn three_year_bond_and_lpi_use_calendar_anniversaries() {
    // Direct SSRD and JY marks with explicit maturity and coupon exercise dates:
    // 2029-02-02 with 2027-08-02, then 2027-02-28 with 2025-08-28.
    let dc = DayCounter::Act365Fixed;
    let cal = std::sync::Arc::new(BitsetCalendar::null_calendar());
    let cfg = StochasticCreditPdeConfig {
        nx: 25,
        ny: 21,
        steps_per_year: 12,
        recovery_mode: StochasticCreditRecoveryMode::RecoveryOfPar,
        ..Default::default()
    };
    for (as_of, mat, call_dt, lpi) in [
        (
            Date::from_ymd(2026, 2, 2).unwrap(),
            Date::from_ymd(2029, 2, 2).unwrap(),
            Date::from_ymd(2027, 8, 2).unwrap(),
            0.9091962203068569,
        ),
        (
            Date::from_ymd(2024, 2, 29).unwrap(),
            Date::from_ymd(2027, 2, 28).unwrap(),
            Date::from_ymd(2025, 8, 28).unwrap(),
            0.962696194537731,
        ),
    ] {
        let c_dom = FlatForwardCurve::with_day_counter(as_of, 0.042, dc.clone());
        let cc = BondCreditCurve::FlatHazardRate {
            reference_date: as_of,
            hazard_rate: 0.018,
            day_counter: dc.clone(),
        };
        let ssrd_m =
            SsrdRateCreditModel::new_constant(0.05, 0.012, 0.35, 0.018, 0.12, 0.018, -0.25)
                .unwrap();
        let bond = StochasticCreditCallableBondSpec::from_fixed_schedule(
            as_of,
            mat,
            100.0,
            0.058,
            Frequency::Semiannual,
            cal.clone(),
            BusinessDayConvention::Unadjusted,
            dc.clone(),
            vec![StochasticCreditCallPutEvent::bermudan_call(
                call_dt,
                LgmCallPutPriceQuote::Clean(100.5),
            )],
        )
        .unwrap();
        let ssrd_eng = StochasticCreditCallableBondEngine::new(ssrd_m, cfg).unwrap();
        let val = ssrd_eng
            .price(&bond, as_of, &c_dom, &dc, 0.0040, Some(&cc), 0.40)
            .unwrap();
        let oas_rep = solve_stochastic_credit_bond_oas(
            &ssrd_eng,
            &bond,
            as_of,
            &c_dom,
            &dc,
            Some(&cc),
            0.40,
            LgmCallPutPriceQuote::Clean(100.0),
            (-0.05, 0.20),
        )
        .unwrap();

        let snap = SotaCrossAssetDesk::new()
            .with_ref_date(as_of)
            .evaluate()
            .unwrap();
        let r = snap.ssrd_fmm_inflation;
        close(r.ssrd_callable_dirty, val.dirty_npv, 1e-12);
        close(r.ssrd_call_option_val, val.call_option_value, 1e-12);
        close(r.ssrd_oas_bps, oas_rep.oas * 1e4, 1e-12);
        close(r.ssrd_oad, oas_rep.oad, 1e-12);
        close(r.ssrd_callable_dirty, 99.53, 0.05);
        close(r.ssrd_call_option_val, 0.54, 0.05);
        close(r.ssrd_oas_bps, 18.6, 0.5);
        close(r.ssrd_oad, 2.13, 0.05);
        close(r.jy3f_lpi_npv, lpi, 1e-9);
    }
}

#[test]
fn unrepresentable_bond_or_cpi_dates_return_an_error() {
    for serial in [i32::MAX, i32::MAX - 1_000, i32::MIN] {
        let desk = SotaCrossAssetDesk::new().with_ref_date(Date::from_days(serial));
        assert!(desk.evaluate().is_err());
    }
}

#[test]
fn callable_prdc_prices_the_par_right_after_both_interim_coupons() {
    let snap = SotaCrossAssetDesk::new().evaluate().unwrap();
    // Independently reprice at the unscaled FX quote. Coupon gearing is on S/S_ref.
    let dom = FlatForwardCurve::new(snap.ref_date, 0.042);
    let foreign = FlatForwardCurve::new(snap.ref_date, 0.022);
    let curves = XccyMarketCurves::single_foreign_curve(&dom, &foreign);
    let model = XccyHybrid3fModel::constant_vol(
        1.15,
        0.05,
        0.008,
        0.06,
        0.010,
        0.12,
        0.30,
        0.20,
        -0.25,
        FxSkewSpec::FlatLognormal,
    );
    let cfg = Adi3dConfig {
        n_dom: 9,
        n_for: 9,
        n_fx: 27,
        steps_per_period: 4,
        rannacher_steps: 2,
        ..Default::default()
    };
    let price = |first_call| {
        let spec = CallableTarnPrdcSpec::uniform(
            100.,
            &[1., 2., 3.],
            0.10,
            0.05,
            0.,
            0.09,
            first_call,
            1.,
            None,
            PrdcFundingLeg::OutrightNote {
                include_principal: true,
            },
            None,
        );
        try_price_callable_tarn_prdc_adi_3d(&model, &curves, &spec, &cfg)
            .unwrap()
            .npv
    };
    let callable = price(Some(0));
    let one_call = price(Some(1));
    assert!(callable < one_call && one_call < price(None));
    close(snap.hybrid_fx_prdc_slv.prdc_3f_adi_npv, callable, 1e-10);
}

#[test]
fn annual_inflation_quotes_match_lewis_and_the_frozen_vol_ie01() {
    let snap = Sprint5FrontierDesk::new().evaluate().unwrap();
    let r = snap.rates_inflation_sv;
    // 160-point Lewis control for (1+2.4%)^5 and strikes 1.02^5, 1.025^5.
    // Discount at the 4.5% five-year zero. Bump annual inflation by +/-1e-7 only.
    close(r.infl_zc_cap_pv, 225.6483664621474, 1e-8);
    close(r.zciis_swpn_pv, 73.01451733456447, 1e-8);
    close(r.infl_cap_ie01, 3.23711358294, 1e-8);
    assert!(r.infl_parity_err.abs() < 1e-9);
}

#[test]
fn autocall_delta_is_per_unit_of_the_desk_equity_quote() {
    let mut m = DeskWorkstation::new().base_market;
    let desk = Sprint5FrontierDesk::new();
    m.eq_vol = 0.20;
    m.heston_params.v0 = 0.04;
    let mut evaluate = |spot| {
        m.eq_spot = spot;
        desk.evaluate_market(&m, 0.).unwrap().lsc_fx_triangle
    };
    let h = 1e-4;
    let up = evaluate(95. + h).autocall_pv;
    let dn = evaluate(95. - h).autocall_pv;
    close(evaluate(95.).autocall_delta, (up - dn) / (2. * h), 2e-8);
}

#[test]
fn eurusd_vanilla_control_converts_the_exchange_option_into_usd_once() {
    let r = Sprint5FrontierDesk::new()
        .evaluate()
        .unwrap()
        .lsc_fx_triangle;
    let vanilla = 100. * black_scholes_price(1.15, 1.15, 0.12, 1., 0.042, 0.022, true);
    close(r.fx_cross_vanilla_pv - r.fx_margrabe_err, vanilla, 1e-12);
    assert!(r.fx_cross_ko_pv < r.fx_cross_vanilla_pv);
    close(r.fx_local_corr_atm, 0.525, 1e-14);
}

#[test]
fn invalid_option_and_conservation_reports_cannot_be_rendered() {
    let baseline = SotaCrossAssetDesk::new().evaluate().unwrap();
    let changes: &[fn(&mut SotaCrossAssetSnapshot)] = &[
        |s| s.cam_heston_sv.eq_native_call_1y = -0.006,
        |s| s.cam_heston_sv.fx_heston_iv_atm_1y = -0.1,
        |s| s.cam_heston_sv.eq_quanto_adj = 0.,
        |s| s.svj_pide.early_exercise_premium += 1.,
        |s| s.hybrid_fx_prdc_slv.fx_slv_mass_err = -0.1,
        |s| s.ssrd_fmm_inflation.fmm_rfr_caplet = -0.01,
        |s| s.xva_csa_wwr_predeal.euler_conservation_err = -0.1,
    ];
    for change in changes {
        let mut s = baseline.clone();
        change(&mut s);
        assert!(s.validate().is_err() && s.render_frame().is_err(), "{s:?}");
    }
}

#[test]
fn impossible_correlations_defaults_and_capital_fail_validation() {
    let baseline = Sprint5FrontierDesk::new().evaluate().unwrap();
    let changes: &[fn(&mut Sprint5FrontierSnapshot)] = &[
        |s| s.rates_inflation_sv.swpn_payer_pv = -0.1,
        |s| s.lsc_fx_triangle.fx_local_corr_atm = 1.01,
        |s| s.credit_systemic.default_count = 1.5,
        |s| s.credit_systemic.default_count = 6.,
        |s| s.credit_systemic.fire_sale_loss = s.credit_systemic.systemic_loss + 1.,
        |s| s.dynamic_capital_kva.ead_t0 = -1.,
        |s| s.dynamic_capital_kva.sa_cva_capital_t0 = -1.,
    ];
    for change in changes {
        let mut s = baseline.clone();
        change(&mut s);
        assert!(s.validate().is_err() && s.render_frame().is_err(), "{s:?}");
    }
}

#[test]
fn cached_desk_marks_match_pricing_and_missing_values_render_as_unavailable() {
    let mut ws = DeskWorkstation::new();
    let mut f = ws.step_tick();
    let a = TabId::SotaCrossAssetV3V4Desk;
    let b = TabId::Sprint5FrontierDesk;
    let x = sota_cross_asset_desk_live_metric(f.market(), 0.);
    let y = sprint5_frontier_desk_live_metric(f.market(), 0.);
    assert!(x > 0. && y > 0.);
    assert_eq!(f.tab_live_metric(a), Some(x));
    assert_eq!(f.tab_live_metric(b), Some(y));
    let checked = Sprint5FrontierDesk::new()
        .evaluate_market(f.market(), 0.)
        .unwrap();
    close(y, checked.composite_live_metric(), 1e-12);
    f.sota_cross_asset_desk_metric = f64::NAN;
    f.sprint5_frontier_desk_metric = f64::NAN;
    let dashboard = ws.render_dashboard(&f, false).replace('│', " ");
    let text = dashboard.split_whitespace().collect::<Vec<_>>().join(" ");
    for tab in [a, b] {
        assert_eq!(f.tab_live_metric(tab), None);
        assert!(text.contains(&format!("{}: n/a", tab.label())), "{text}");
    }
}

#[test]
fn stressed_credit_keeps_the_callable_note_mark_available() {
    // At 16.8% hazard the coarse SSRD grid can value the issuer's option below zero.
    let mut m = DeskWorkstation::new().base_market;
    m.ois_quotes = [0.01; 3];
    let price = sota_cross_asset_desk_live_metric(&m, 0.15);
    assert!(price.is_finite() && price > 0.0, "{price}");
}
