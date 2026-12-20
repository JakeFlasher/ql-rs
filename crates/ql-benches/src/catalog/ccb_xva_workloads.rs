use super::macros_and_helpers::{config, date};
use crate::harness::{
    ComparisonRow, checked_max_error, def_ordered_forwarders, max_abs_diff, patch_row_parity,
    run_comparison, zero_sample_row,
};
use crate::suites::ccb_suite::{
    WCI_NAMES, default_exposure_margin_config, empty_grid_row, fit_patched_surface_const90,
    resolve_zero_coupon_cb, wci_credit_drivers, wci_early_ascot_settlement, wci_factors,
    wci_flat_market, wci_greek_requests, wci_im_models, wci_margin_configs, wci_scenarios,
    wci_step_downs, wci_times, wci_xva_configs,
};
use ql_ad::Dual2;

pub fn ccb_afv_benchmark_inputs() -> (ccb::ResolvedConvertibleBond, ccb::ConvertibleMarketSnapshot)
{
    let issue = date(2024, 1, 2);
    let valuation = date(2024, 1, 3);
    let maturity = date(2025, 1, 2);
    let spec = ccb::ConvertibleBondSpec {
        schema_version: Default::default(),
        id: ccb::InstrumentId::new("bench-151").expect("benchmark id"),
        venue: ccb::Venue::Sse,
        currency: ccb::Currency::Cny,
        instrument_class: ccb::InstrumentClass::PublicOffering,
        credit_support: Default::default(),
        transfer_restrictions: Default::default(),
        conversion_settlement: Default::default(),
        face_per_unit: 100.0,
        issue_date: issue,
        accrual_start_date: None,
        listing_date: valuation,
        maturity_date: maturity,
        coupons: vec![ccb::CouponPeriod {
            start_date: issue,
            end_date: maturity,
            payment_date: maturity,
            kind: ccb::CouponKind::Fixed { rate: 0.02 },
            day_count: ccb::DayCountConvention::Act365Fixed,
            ex_coupon_days: 0,
            fixing_date: None,
        }],
        conversion: ccb::ConversionTerms {
            exchangeable_dividend_rule: Default::default(),
            window_start: date(2024, 2, 1),
            window_end: date(2024, 12, 31),
            initial_ratio: 10.0,
            initial_price: 10.0,
            minimum_units: 1.0,
            fractional_cash_in_lieu: true,
            settlement_lag_days: 0,
            accrued_interest: false,
            mandatory_conversion_date: None,
            suspension_windows: vec![],
        },
        issuer_calls: vec![],
        holder_puts: vec![],
        resets: vec![],
        make_whole: None,
        corporate_actions: vec![],
        default_terms: Default::default(),
        maturity_redemption_pct: 100.0,
        final_coupon_included_in_redemption: false,
    };
    let contract = ccb::resolve_contract(
        spec.validate().expect("benchmark contract"),
        &ccb::ChinaExchangeCalendar::sse_2024().expect("benchmark calendar"),
        valuation,
        None,
    )
    .expect("resolved benchmark contract");
    let market = ccb::ConvertibleMarketSnapshot::try_new(
        valuation,
        ccb::Venue::Sse,
        ccb::Currency::Cny,
        ccb::DiscountCurveSnapshot {
            reference_date: valuation,
            times: vec![0.5, 1.0, 2.0],
            discounts: vec![0.985, 0.965, 0.93],
            extrapolation: ccb::CurveExtrapolation::FlatForward,
        },
        Some(ccb::CreditCurveSnapshot {
            reference_date: valuation,
            pillar_times: vec![0.5, 1.0, 2.0],
            hazard_rates: vec![0.02, 0.025, 0.03],
            recovery_rate: 0.4,
            extrapolation: ccb::CurveExtrapolation::FlatForward,
        }),
        Some(ccb::EquityVolSnapshot {
            valuation_date: valuation,
            spot: 9.7,
            flat_volatility: 0.27,
            min_time: 0.0,
            max_time: 10.0,
        }),
        9.7,
        vec![],
        None,
        None,
    )
    .expect("benchmark market");
    (contract, market)
}

pub fn benchmark_ccb_afv_ift_risk(scale: usize) -> ComparisonRow {
    let id = "151_ccb_afv_ift_risk";
    let desc = "AFV PDE price/delta/gamma/vega/rho/credit: finite-difference repricings vs single-pass IFT";
    let timing = config(scale);
    let tol = 1e-3;
    if timing.samples == 0 {
        return zero_sample_row(id, desc, tol);
    }
    let (contract, market) = ccb_afv_benchmark_inputs();
    let pde_config = ccb::AfvPdeConfig {
        spot_nodes: 121,
        time_steps: 120,
        log_half_width: 3.0,
        smoothing_width: 1e-3,
        ..Default::default()
    };
    let diagnostics = ccb::DiagnosticsRequest {
        include_convergence: false,
        ..Default::default()
    };
    let inputs = [market.spot, 0.27, 0.0, 0.0];
    let price = |x: [f64; 4]| {
        let mut bumped = market.clone();
        bumped.spot = x[0];
        let surface = bumped.equity_surface.as_mut().expect("equity surface");
        surface.spot = x[0];
        surface.flat_volatility = x[1];
        for (time, discount) in bumped
            .discount_curve
            .times
            .iter()
            .zip(&mut bumped.discount_curve.discounts)
        {
            *discount *= (-x[2] * time).exp();
        }
        for hazard in &mut bumped
            .credit_curve
            .as_mut()
            .expect("credit curve")
            .hazard_rates
        {
            *hazard += x[3];
        }
        ccb::price_afv_pde(&contract, &bumped, &pde_config, &diagnostics)
            .expect("AFV benchmark price")
            .total_price
    };
    // Resolve the nearby smoothed conversion transition without crossing it.
    let delta_bump = 1e-7 * market.spot;
    let parameter_bump = 1e-5;
    let dx = 2.0 * pde_config.log_half_width / (pde_config.spot_nodes - 1) as f64;
    let gamma_up_spot = market.spot * dx.exp();
    let gamma_down_spot = market.spot * (-dx).exp();
    let baseline = || {
        let pv = price(inputs);
        let mut delta_up = inputs;
        let mut delta_down = inputs;
        delta_up[0] += delta_bump;
        delta_down[0] -= delta_bump;
        let delta_up_pv = price(delta_up);
        let delta_down_pv = price(delta_down);

        let mut gamma_up = inputs;
        let mut gamma_down = inputs;
        gamma_up[0] = gamma_up_spot;
        gamma_down[0] = gamma_down_spot;
        let gamma_up_pv = price(gamma_up);
        let gamma_down_pv = price(gamma_down);

        let mut vega_up = inputs;
        let mut vega_down = inputs;
        vega_up[1] += parameter_bump;
        vega_down[1] -= parameter_bump;
        let vega_up_pv = price(vega_up);
        let vega_down_pv = price(vega_down);

        let mut rho_up = inputs;
        let mut rho_down = inputs;
        rho_up[2] += parameter_bump;
        rho_down[2] -= parameter_bump;
        let rho_up_pv = price(rho_up);
        let rho_down_pv = price(rho_down);

        let mut hazard_up = inputs;
        let mut hazard_down = inputs;
        hazard_up[3] += parameter_bump;
        hazard_down[3] -= parameter_bump;
        let hazard_up_pv = price(hazard_up);
        let hazard_down_pv = price(hazard_down);

        [
            pv,
            (delta_up_pv - delta_down_pv) / (2.0 * delta_bump),
            (vega_up_pv - vega_down_pv) / (2.0 * parameter_bump),
            (rho_up_pv - rho_down_pv) / (2.0 * parameter_bump),
            (hazard_up_pv - hazard_down_pv) / (2.0 * parameter_bump),
            ((gamma_up_pv - 2.0 * pv + gamma_down_pv) / (dx * dx)
                - (gamma_up_pv - gamma_down_pv) / (2.0 * dx))
                / market.spot.powi(2),
        ]
    };
    let sota = || {
        let report =
            ccb::evaluate_afv_ift_cb_risk(&contract, &market, &pde_config, None, &diagnostics)
                .expect("AFV IFT benchmark risk");
        assert_eq!(report.pde_solves, 1);
        let greeks = report.valuation.greeks;
        [
            report.valuation.model_price,
            greeks.delta,
            greeks.vega,
            greeks.rho,
            // This API reports the unscaled derivative per unit hazard.
            greeks.cs01,
            greeks.gamma,
        ]
    };
    let mut max_component_diff: f64 = 0.0;
    for ((name, fd), ift) in [
        "price",
        "delta",
        "vega",
        "rho",
        "hazard sensitivity",
        "gamma",
    ]
    .into_iter()
    .zip(baseline())
    .zip(sota())
    {
        let difference = (fd - ift).abs();
        let component_tolerance = 1e-4;
        assert!(
            fd.is_finite() && ift.is_finite() && difference < component_tolerance,
            "AFV {name} parity: finite difference {fd}, IFT {ift}"
        );
        max_component_diff = max_component_diff.max(difference);
    }
    let mut row = run_comparison(
        id,
        desc,
        timing,
        tol,
        || baseline().iter().sum(),
        || sota().iter().sum(),
    );
    // Do not let cancellation in the timed checksum hide a mismatched Greek.
    patch_row_parity(&mut row, max_component_diff);
    assert!(
        row.max_abs_diff < 1e-4,
        "AFV aggregate parity exceeded strict threshold: {:.3e}",
        row.max_abs_diff
    );
    let report = ccb::evaluate_afv_ift_cb_risk(&contract, &market, &pde_config, None, &diagnostics)
        .expect("AFV IFT benchmark report");
    let hazard_fd = baseline()[4];
    let hazard_bp = report.valuation.greeks.cs01_per_bp();
    assert!(
        (hazard_bp - hazard_fd * 1e-4).abs() < 1e-8,
        "hazard CS01 per bp ratio mismatch: raw FD={hazard_fd}, per-bp={hazard_bp}"
    );
    assert!(
        (report.valuation.greeks.cs01 * 1e-4 - hazard_bp).abs() <= 1e-12,
        "hazard CS01 conversion must be exactly one 1e-4 factor"
    );
    row
}

/// Cached resolved-CB scenario-grid benchmark.  Every component is compared
/// before the timed checksum so a cancellation cannot hide a cache mismatch.
pub fn benchmark_ccb_resolved_scenario_cache(scale: usize) -> ComparisonRow {
    let id = "152_ccb_resolved_scenario_cache";
    let desc = "resolved-CB spot/hazard scenario grid: uncached vs CbValuationCache";
    let timing = config(scale);
    let tol = 1e-10;
    if timing.samples == 0 {
        return zero_sample_row(id, desc, tol);
    }
    let (contract, market) = ccb_afv_benchmark_inputs();
    let request = ccb::CbPricingRequest {
        model: ccb::CbModel::AfvPde(ccb::AfvPdeConfig {
            spot_nodes: 61,
            time_steps: 60,
            ..Default::default()
        }),
        risk: ccb::RiskRequest {
            include_greeks: true,
            ..Default::default()
        },
        diagnostics: ccb::DiagnosticsRequest::default(),
        clean_price: None,
    };
    let spots = [9.5, 9.7, 9.9];
    let hazard_shocks = [0.0, 0.01];
    let mut parity_cache = ccb::CbValuationCache::new(64);
    for spot in spots {
        for shock in hazard_shocks {
            let mut shocked = market.clone();
            shocked.spot = spot;
            shocked.equity_surface.as_mut().unwrap().spot = spot;
            for hazard in &mut shocked.credit_curve.as_mut().unwrap().hazard_rates {
                *hazard += shock;
            }
            let direct_report =
                ccb::try_price_cb(&contract, &shocked, &request).expect("direct CB");
            let (cached_report, hit) = parity_cache
                .price_cb_cached(&contract, &shocked, &request)
                .expect("cached CB");
            assert!(!hit);
            assert_eq!(direct_report.model_price, cached_report.model_price);
            assert_eq!(direct_report.parity, cached_report.parity);
            assert_eq!(direct_report.premium, cached_report.premium);
            assert_eq!(direct_report.bond_floor, cached_report.bond_floor);
            assert_eq!(direct_report.equity_value, cached_report.equity_value);
            assert_eq!(direct_report.greeks, cached_report.greeks);
        }
    }
    let direct = || {
        spots
            .iter()
            .flat_map(|spot| hazard_shocks.iter().map(move |shock| (*spot, *shock)))
            .map(|(spot, shock)| {
                let mut shocked = market.clone();
                shocked.spot = spot;
                shocked.equity_surface.as_mut().unwrap().spot = spot;
                for hazard in &mut shocked.credit_curve.as_mut().unwrap().hazard_rates {
                    *hazard += shock;
                }
                let report = ccb::try_price_cb(&contract, &shocked, &request).expect("direct CB");
                report.model_price
                    + report.greeks.delta
                    + report.greeks.gamma
                    + report.greeks.vega
                    + report.greeks.rho
                    + report.greeks.cs01
            })
            .sum::<f64>()
    };
    let mut cache = ccb::CbValuationCache::new(64);
    let cached = || {
        spots
            .iter()
            .flat_map(|spot| hazard_shocks.iter().map(move |shock| (*spot, *shock)))
            .map(|(spot, shock)| {
                let mut shocked = market.clone();
                shocked.spot = spot;
                shocked.equity_surface.as_mut().unwrap().spot = spot;
                for hazard in &mut shocked.credit_curve.as_mut().unwrap().hazard_rates {
                    *hazard += shock;
                }
                let (report, _) = cache
                    .price_cb_cached(&contract, &shocked, &request)
                    .expect("cached CB");
                report.model_price
                    + report.greeks.delta
                    + report.greeks.gamma
                    + report.greeks.vega
                    + report.greeks.rho
                    + report.greeks.cs01
            })
            .sum::<f64>()
    };
    run_comparison(id, desc, timing, tol, direct, cached)
}

/// Cold conditional price interpolation, not a statistical convergence claim.
/// The coupon-paying CB has a late conversion/put window; earlier American
/// exercise boundaries need separate slices rather than a relaxed tolerance.
pub fn benchmark_ccb_hybrid_chebyshev_surrogate(scale: usize) -> ComparisonRow {
    const HORIZON: f64 = 0.5;
    const EPS: f64 = 1e-2;
    const DEGREE: usize = 2;
    const GRID_SIDE: usize = 7;
    let id = "153_ccb_hybrid_chebyshev_surrogate";
    let desc =
        "conditional 3-factor HwHazard AMC grid: direct re-simulation vs Chebyshev slice fit+query";
    let timing = config(scale);
    if timing.samples == 0 {
        return zero_sample_row(id, desc, EPS);
    }
    let (template, mut market) = ccb_afv_benchmark_inputs();
    let today = market.valuation_date;
    let maturity = today.add_days(730);
    let exercise = today.add_days(728); // 2025-12-31, before the New Year closure.
    let first_coupon = today.add_days(365);
    let mut spec = template.spec.spec;
    spec.issuer_calls.clear();
    spec.resets.clear();
    spec.id = ccb::InstrumentId::new("bench-153").expect("benchmark id");
    spec.issue_date = today;
    spec.maturity_date = maturity;
    spec.conversion.initial_price = 100.0;
    spec.conversion.initial_ratio = 1.0;
    spec.conversion.window_start = exercise;
    spec.conversion.window_end = maturity;
    spec.coupons = [first_coupon, maturity]
        .into_iter()
        .enumerate()
        .map(|(i, payment_date)| ccb::CouponPeriod {
            start_date: if i == 0 { today } else { first_coupon },
            end_date: payment_date,
            payment_date,
            kind: ccb::CouponKind::Fixed { rate: 0.02 },
            day_count: ccb::DayCountConvention::Act365Fixed,
            ex_coupon_days: 0,
            fixing_date: None,
        })
        .collect();
    spec.holder_puts.push(ccb::HolderPutWindow {
        start_date: exercise,
        end_date: exercise,
        price: 102.0,
        notice_days: 0,
        trigger: None,
        clean_price: false,
    });
    let spec = spec.validate().expect("hybrid benchmark contract");
    let calendar = ccb::ChinaExchangeCalendar::for_horizon(
        ccb::Venue::Sse,
        2024,
        2026,
        ccb::CalendarHorizonPolicy::ProvisionalWeekdayBeyondReleased { max_year: 2026 },
    )
    .expect("hybrid benchmark calendar");
    let mut original = ccb::resolve_contract(spec.clone(), &calendar, today, None)
        .expect("original hybrid contract");
    // t=0.5 is noon on day 182 under ACT/365. No coupons or legal events have
    // occurred before this date, so the historical ledger is genuinely empty.
    let mut rolled = ccb::resolve_contract(spec, &calendar, today.add_days(182), None)
        .expect("horizon hybrid contract");
    // No rolling clauses need daily closes before exercise. Keep every exercise
    // session; the AMC grid also inserts diffusion steps and coupon events.
    for contract in [&mut original, &mut rolled] {
        contract
            .future_exchange_dates
            .retain(|date| *date >= exercise);
    }
    market.spot = 100.0;
    let surface = market.equity_surface.as_mut().expect("equity surface");
    surface.spot = 100.0;
    surface.flat_volatility = 0.25;
    for (&time, discount) in market
        .discount_curve
        .times
        .iter()
        .zip(&mut market.discount_curve.discounts)
    {
        *discount = (-0.03 * time).exp();
    }
    market
        .credit_curve
        .as_mut()
        .expect("credit curve")
        .hazard_rates
        .fill(0.02);
    let model = ccb::HwHazardCbModel {
        equity_rate_correlation: 0.2,
        equity_hazard_correlation: -0.35,
        rate_hazard_correlation: -0.15,
        ..Default::default()
    };
    // The same in-sample, antithetic finite-path policy and seed are used at
    // direct, fit, held-out and fallback points; --scale changes only repetitions.
    let amc = ccb::LsmcConfig {
        num_paths: 256,
        steps_per_year: 4,
        basis_degree: 3,
        seed: 0xC0FF_EE12_3456_7890,
        out_of_sample_evaluation: false,
        ..Default::default()
    };
    let prepared = ccb::prepare_hybrid_cb_model(&original, &market, &model, &amc)
        .expect("frozen hybrid model");
    let direct_report = |x, z, y| {
        ccb::price_hybrid_amc_cb_conditioned(
            &rolled,
            &prepared,
            ccb::HybridCbConditionalState {
                horizon_time: HORIZON,
                log_spot: x,
                rate_z: z,
                hazard_y: y,
            },
            None,
            &amc,
        )
    };
    let report = direct_report(100.0_f64.ln(), 0.0, 0.0).expect("hybrid exercise check");
    assert_eq!(report.diagnostics.capability.mode, "hybrid-amc-logS-z-y");
    assert!(
        report.exercise_summary.prob_conversion > 0.0
            && report.exercise_summary.prob_put > 0.0
            && report.exercise_summary.prob_default > 0.0
    );
    let direct = |x, z, y| direct_report(x, z, y).map(|report| report.total_price);
    let key = rolled.event_state_key(&calendar);
    // A local exposure patch keeps the cold finite-path interpolation affordable.
    let xs = (98.0_f64.ln(), 102.0_f64.ln());
    let zs = (-0.008, 0.008);
    let ys = [-0.25, 0.25];
    let mut nodes = Vec::with_capacity(ys.len() * GRID_SIDE * GRID_SIDE);
    for (slice, &y) in ys.iter().enumerate() {
        for i in 0..GRID_SIDE {
            for j in 0..GRID_SIDE {
                let x = xs.0 + (i as f64 + 0.43) / GRID_SIDE as f64 * (xs.1 - xs.0);
                let z = zs.0 + (j as f64 + 0.57) / GRID_SIDE as f64 * (zs.1 - zs.0);
                nodes.push((slice, x, z, y));
            }
        }
    }
    let build = || {
        ys.iter()
            .map(|&y| {
                ccb::fit_hybrid_cb_chebyshev_slice(
                    HORIZON,
                    y,
                    0.0,
                    key.clone(),
                    xs,
                    zs,
                    DEGREE,
                    |x, z| direct(x, z, y),
                )
                .expect("conditional slice fit")
            })
            .collect::<Vec<_>>()
    };
    let query = |bank: &[ccb::HybridCbChebyshevSlice], node: &(usize, f64, f64, f64)| {
        let (slice, x, z, y) = *node;
        bank[slice]
            .eval_at_horizon_or_fallback(HORIZON, x, z, y, &key, EPS, || direct(x, z, y))
            .expect("conditional slice query")
    };
    let bank = build();
    let max_held_out = checked_max_error(
        "conditional held-out",
        bank.iter().map(|slice| slice.max_held_out_abs_error),
    );
    assert!(
        max_held_out <= EPS,
        "conditional held-out parity: {max_held_out:.6e}"
    );
    let mut max_error = 0.0_f64;
    let mut fallback_count = 0;
    for node in &nodes {
        let (_, x, z, y) = *node;
        let reference = direct(x, z, y).expect("direct conditional validation");
        let (value, fallback) = query(&bank, node);
        assert!(reference.is_finite() && value.is_finite());
        max_error = max_error.max((value - reference).abs());
        fallback_count += usize::from(fallback);
    }
    assert!(
        max_error <= 5e-3,
        "conditional per-node parity: {max_error:.6e}"
    );
    assert_eq!(
        fallback_count, 0,
        "exposure grid must not use direct fallbacks"
    );
    eprintln!(
        "153 conditional AMC: horizon={HORIZON}, paths={}, steps/year={}, degree={DEGREE}, nodes={}, tolerance={EPS:.2e}, max held-out={max_held_out:.6e}, max node={max_error:.6e}, fallbacks={fallback_count}; conversion={:.6}, put={:.6}, default={:.6}; cold fit+query",
        amc.num_paths,
        amc.steps_per_year,
        nodes.len(),
        report.exercise_summary.prob_conversion,
        report.exercise_summary.prob_put,
        report.exercise_summary.prob_default,
    );
    let n = nodes.len() as f64;
    let baseline = || {
        std::hint::black_box(&nodes)
            .iter()
            .map(|&(_, x, z, y)| direct(x, z, y).expect("timed direct conditional price"))
            .sum::<f64>()
            / n
    };
    let cold = || {
        let bank = build(); // All fits and their held-out checks run every iteration.
        std::hint::black_box(&nodes)
            .iter()
            .map(|node| {
                let (value, fallback) = query(&bank, node);
                assert!(!fallback, "timed exposure query unexpectedly fell back");
                value
            })
            .sum::<f64>()
            / n
    };
    let mut row = run_comparison(id, desc, timing, EPS, baseline, cold);
    patch_row_parity(&mut row, max_error);
    assert!(row.parity_ok);
    row
}

pub fn benchmark_ccb_panel_ift_calibration(scale: usize) -> ComparisonRow {
    use ccb::{CbCalibrationHessian, CbPanelJacobian, QuoteConvention};
    let id = "154_ccb_panel_ift_calibration";
    let desc = "joint CB panel (dirty/clean/yield/OAS): finite-difference vs analytic 9-lane AFV IFT Jacobian";
    let timing = config(scale);
    let tol = 1e-6;
    if timing.samples == 0 {
        return zero_sample_row(id, desc, tol);
    }
    let (contract, market) = ccb_afv_benchmark_inputs();
    let mut markets = [market.clone(), market];
    markets[0].spot = 8.5;
    markets[1].spot = 11.5;
    for market in &mut markets {
        market.equity_surface.as_mut().unwrap().spot = market.spot;
    }
    let model = ccb::CbModel::AfvPde(ccb::AfvPdeConfig {
        spot_nodes: 81,
        time_steps: 80,
        scheme: ccb::AfvPdeScheme::CrankNicolsonRannacher,
        ..Default::default()
    });
    let request = ccb::CbPricingRequest {
        model,
        ..Default::default()
    };
    let truth = [0.008, 0.045];
    let conventions = [
        QuoteConvention::DirtyPrice,
        QuoteConvention::CleanPrice,
        QuoteConvention::Yield,
        QuoteConvention::Oas,
    ];
    let scales = [1.0, 1.0, 0.01, 0.01];
    let rows: Vec<_> = conventions
        .iter()
        .enumerate()
        .map(|(i, &convention)| {
            let market = &markets[i % 2];
            let candidate = ccb::apply_oas_shift(market, truth[0], ccb::OasShiftMode::CreditOnly)
                .with_parallel_vol_shift(truth[1])
                .expect("panel target market");
            let price = ccb::try_price_cb(&contract, &candidate, &request)
                .expect("panel target price")
                .model_price;
            let target = if convention == QuoteConvention::Oas {
                truth[0]
            } else {
                ccb::model_quote_value_with_market(&contract, &candidate, price, convention)
                    .expect("native panel quote")
            };
            ccb::CbPanelObservationRow {
                contract: &contract,
                market,
                quote: ccb::CalibrationQuote {
                    target,
                    convention,
                    weight: 1.0,
                    bid: None,
                    ask: None,
                    stale: false,
                    limit_hit: false,
                },
                quote_scale: scales[i],
            }
        })
        .collect();
    let settings = ccb::CbPanelCalibrationConfig {
        model,
        tolerance: 1e-10,
        ..Default::default()
    };
    let baseline = || {
        ccb::calibrate_cb_panel_joint_with_derivatives(
            std::hint::black_box(&rows),
            &settings,
            CbPanelJacobian::FiniteDifference,
            CbCalibrationHessian::FiniteDifference,
        )
        .expect("finite-difference panel calibration")
    };
    let optimized = || {
        ccb::calibrate_cb_panel_joint(std::hint::black_box(&rows), &settings)
            .expect("analytic 9-lane AFV panel calibration")
    };
    let fd = baseline();
    let ad = optimized();
    assert!(
        fd.converged && ad.converged,
        "panel convergence: FD={fd:?}, IFT={ad:?}"
    );
    assert_eq!(fd.standardized_residuals.len(), rows.len());
    assert_eq!(fd.repriced_quotes.len(), rows.len());
    let max_error = max_abs_diff(
        "panel parameters",
        &[fd.oas_shift, fd.volatility_shift],
        &[ad.oas_shift, ad.volatility_shift],
    )
    .max(max_abs_diff(
        "panel residuals",
        &fd.standardized_residuals,
        &ad.standardized_residuals,
    ))
    .max(max_abs_diff(
        "panel quotes",
        &fd.repriced_quotes,
        &ad.repriced_quotes,
    ));
    assert!(
        max_error <= 1e-6,
        "panel parameter/residual parity: {max_error:.3e}"
    );
    for report in [&fd, &ad] {
        assert!(
            (report.oas_shift - truth[0]).abs() <= 1e-6,
            "OAS recovery: {report:?}"
        );
        assert!(
            (report.volatility_shift - truth[1]).abs() <= 1e-6,
            "volatility recovery: {report:?}"
        );
        assert!(
            report
                .standardized_residuals
                .iter()
                .all(|r| r.abs() <= 1e-6)
        );
    }
    assert!(ad.pde_solves < fd.pde_solves);
    eprintln!(
        "154 panel IFT: 4 native quote rows, 2 markets; FD solves={}, IFT solves={}, max parameter/residual diff={max_error:.3e}",
        fd.pde_solves, ad.pde_solves
    );
    let checksum = |r: ccb::CbPanelCalibrationReport| {
        r.oas_shift + r.volatility_shift + r.standardized_residuals.iter().sum::<f64>()
    };
    let mut row = run_comparison(
        id,
        desc,
        timing,
        tol,
        || checksum(baseline()),
        || checksum(optimized()),
    );
    patch_row_parity(&mut row, max_error);
    row
}

/// Warm conditional-query work only: surface fitting, outer states/defaults and
/// the exercise policy are prepared once, outside both timed closures.
pub fn benchmark_ccb_netting_set_surface_xva(scale: usize) -> ComparisonRow {
    use ql_portfolio::*;
    let id = "155_ccb_netting_set_surface_xva";
    let desc = "four signed CBs/shared CSA: conditional AMC vs pre-fitted value-only surfaces (warm states/policy)";
    let timing = config(scale);
    if timing.samples == 0 {
        // The cash tolerance requires a measured interpolation error.
        return zero_sample_row(id, desc, f64::NAN);
    }
    let (base, market) = ccb_afv_benchmark_inputs();
    let amc = ccb::LsmcConfig {
        num_paths: 2048,
        steps_per_year: 12,
        basis_degree: 2,
        antithetic_control_variate: true,
        seed: 155,
        ..Default::default()
    };
    let model = ccb::HwHazardCbModel {
        rate_volatility: 0.006,
        hazard_log_volatility: 0.1,
        ..Default::default()
    };
    let mut prepared = Vec::new();
    for i in 0..4 {
        let contract = resolve_zero_coupon_cb(
            &base,
            format!("bench-155-{i}"),
            28,
            if i % 2 == 0 { 100.0 } else { 250.0 },
            None,
            false,
        );
        let mut m = market.clone();
        m.spot = 6.0;
        m.equity_surface.as_mut().unwrap().spot = 6.0;
        m.equity_surface.as_mut().unwrap().flat_volatility = 0.15;
        m.credit_curve
            .as_mut()
            .unwrap()
            .hazard_rates
            .fill(if i < 2 { 0.04 } else { 0.08 });
        prepared.push(ccb::prepare_hybrid_cb_model(&contract, &m, &model, &amc).unwrap());
    }
    let times = vec![
        0.0,
        prepared[0].times()[prepared[0].times().len() / 2],
        *prepared[0].times().last().unwrap(),
    ];
    let surfaces: Vec<_> = prepared
        .iter()
        .map(|p| {
            let horizons = times
                .iter()
                .map(|&time| {
                    if time == 0.0 {
                        ccb::HybridCbHorizonRequest {
                            horizon_time: time,
                            bounds: [(6.0_f64.ln(), 6.0_f64.ln()), (0.0, 0.0), (0.0, 0.0)],
                            degrees: [0; 3],
                        }
                    } else if time == times[2] {
                        ccb::HybridCbHorizonRequest {
                            horizon_time: time,
                            bounds: [(1.0, 3.0), (-1.0, 1.0), (-1.0, 1.0)],
                            degrees: [0; 3],
                        }
                    } else {
                        let x = 6.0_f64.ln() - p.market().discount_factor(time).ln()
                            + p.market().hazard_rate(0.0) * time;
                        ccb::HybridCbHorizonRequest {
                            horizon_time: time,
                            bounds: [
                                (x - 0.12 * time.sqrt(), x + 0.12 * time.sqrt()),
                                (-0.004 * time.sqrt(), 0.004 * time.sqrt()),
                                (-0.07 * time.sqrt(), 0.07 * time.sqrt()),
                            ],
                            degrees: [2; 3],
                        }
                    }
                })
                .collect();
            ccb::fit_hybrid_cb_chebyshev_surface(
                p,
                &ccb::HybridCbSurfaceRequest {
                    horizons,
                    config: amc,
                },
            )
            .unwrap()
        })
        .collect();
    let ids = [
        ("t0", "issuer-a", "equity-a"),
        ("t1", "issuer-a", "equity-a"),
        ("t2", "issuer-b", "equity-b"),
        ("t3", "issuer-b", "equity-b"),
    ];
    let faces = [100.0, -80.0, -100.0, 120.0];
    let trades: Vec<_> = (0..4)
        .map(|i| ConvertibleNettingSetTradeSpec {
            trade_id: ids[i].0,
            issuer_id: ids[i].1,
            equity_id: ids[i].2,
            signed_face_notional: faces[i],
            prepared: &prepared[i],
            surface: &surfaces[i],
            payoff: ConvertibleExposurePayoff::CbLinkedClaim,
        })
        .collect();
    let factors = ConvertibleNettingFactorConfig {
        rate_loadings: vec![0.0],
        equity_loadings: [
            ("equity-a".into(), vec![0.0]),
            ("equity-b".into(), vec![0.0]),
        ]
        .into(),
        issuer_loadings: [
            ("issuer-a".into(), vec![0.0]),
            ("issuer-b".into(), vec![0.0]),
        ]
        .into(),
        counterparty_loadings: vec![0.0],
        counterparty_base_hazard: 0.12,
        counterparty_mean_reversion: 0.4,
        counterparty_log_volatility: 0.1,
        counterparty_recovery: 0.4,
        own_hazard_rate: 0.06,
        own_recovery: 0.4,
    };
    let cfg = ConvertibleNettingSetXvaConfig {
        csa: ConvertibleNettingSetCsaConfig {
            netting_set_id: "benchmark-155",
            counterparty_id: "cp",
            own_entity_id: "own",
            currency: &ccb::Currency::Cny,
            vm_enabled: true,
            threshold_receive: 15.0,
            threshold_post: 10.0,
            mta_receive: 2.0,
            mta_post: 1.0,
            coverage_receive: 0.5,
            coverage_post: 0.7,
            margin_period_of_risk_steps: 1,
            opening_vm_received: 0.0,
            initial_margin_received: 1.0,
            initial_margin_posted: 1.0,
            received_vm_reusable: true,
        },
        factors: &factors,
        horizon_times: &times,
        exposure_horizon_count: 2,
        training_paths: 32,
        evaluation_paths: 4,
        seed: 155,
        mark_mode: ConvertibleNettingMarkMode::SurfaceOnly,
        conditional_lsmc: ccb::LsmcConfig {
            num_paths: 256,
            ..amc
        },
        domain_policy: HybridAscotDomainPolicy::Clamp,
        funding_borrow_spread: 0.015,
        funding_lend_spread: 0.005,
        im_funding_spread: 0.01,
    };
    let paths =
        prepare_convertible_netting_set_xva(&trades, &cfg).expect("shared benchmark states/policy");
    let surface = || {
        paths
            .evaluate(ConvertibleNettingMarkMode::SurfaceOnly)
            .expect("surface netting XVA")
    };
    let direct = || {
        paths
            .evaluate(ConvertibleNettingMarkMode::DirectConditionalAmc)
            .expect("actual conditional AMC netting XVA")
    };
    let reference = direct();
    let fast = surface();
    assert_eq!(fast.conditional_amc_calls, 0);
    assert!(fast.surface_queries > 0);
    assert!(reference.conditional_amc_calls > 0);
    assert_eq!(reference.surface_queries, 0);
    assert_eq!(fast.surface_queries, reference.conditional_amc_calls);
    // Four-sigma cash-loss sampling envelope for 256 inner paths, plus the
    // measured tensor interpolation error. Credit/funding tolerances carry
    // that cash error through their integrated loss/spread coefficients.
    let interpolation = checked_max_error(
        "surface interpolation",
        surfaces.iter().flat_map(|s| s.slices()).flat_map(|s| {
            [
                s.value.max_held_out_abs_error,
                s.floor.max_held_out_abs_error,
            ]
        }),
    );
    let total_notional = faces.iter().map(|n| n.abs()).sum::<f64>();
    let cash_tolerance =
        4.0 * 0.6 * total_notional * (0.08 * times[2] / 256.0).sqrt() + interpolation * 4.0;
    let cva_tolerance = cash_tolerance * 0.12 * 0.6 * times[2];
    let dva_tolerance = cash_tolerance * 0.06 * 0.6 * times[2];
    let funding_tolerance = cash_tolerance * 0.015 * times[2];
    let mut normalized_error = 0.0_f64;
    let mut max_notional_error = 0.0_f64;
    let mut check_error = |error: f64, tolerance: f64| {
        assert!(error.is_finite());
        normalized_error = normalized_error.max(error / tolerance.max(1e-10));
        max_notional_error = max_notional_error.max(error / total_notional);
    };
    for (label, a, b) in [
        ("EE", &reference.expected_exposure, &fast.expected_exposure),
        (
            "ENE",
            &reference.expected_negative_exposure,
            &fast.expected_negative_exposure,
        ),
        ("PFE", &reference.pfe_95, &fast.pfe_95),
    ] {
        check_error(max_abs_diff(label, a, b), cash_tolerance);
    }
    for (a, b, tolerance) in [
        (reference.cva, fast.cva, cva_tolerance),
        (reference.dva, fast.dva, dva_tolerance),
        (reference.standalone_cva, fast.standalone_cva, cva_tolerance),
        (
            reference.uncollateralized_netting_cva,
            fast.uncollateralized_netting_cva,
            cva_tolerance,
        ),
        (reference.fca, fast.fca, funding_tolerance),
        (reference.fba, fast.fba, funding_tolerance),
        (
            reference.im_funding_cost,
            fast.im_funding_cost,
            funding_tolerance,
        ),
        (reference.fva, fast.fva, funding_tolerance),
    ] {
        check_error((a - b).abs(), tolerance);
    }
    assert!(
        normalized_error <= 1.0,
        "component error/envelope={normalized_error}"
    );
    eprintln!(
        "155 warm queries: four signed trades/two issuers; surfaces, shared outer states/defaults and policy excluded; surface calls={}, conditional calls={}, counted domain clamps={}; cash envelope={cash_tolerance:.4}, max component/envelope={normalized_error:.4}",
        fast.surface_queries, reference.conditional_amc_calls, fast.out_of_domain_count
    );
    let mut row = run_comparison(
        id,
        desc,
        timing,
        cash_tolerance / total_notional,
        || direct().cva / total_notional,
        || surface().cva / total_notional,
    );
    patch_row_parity(&mut row, max_notional_error);
    row
}

/// Warm, frozen-unit-claim CSA allocation. Fits/calibration/outer sampling are excluded on both sides.
pub fn benchmark_ccb_netting_set_xva_greeks_and_allocation(scale: usize) -> ComparisonRow {
    use ql_portfolio::*;
    let id = "156_ccb_netting_set_xva_greeks_and_allocation";
    let desc = "16 signed claims/4 issuers: warm cached-unit FD vs branch-exact CSA marginal/Euler (conditional, frozen actions)";
    let timing = config(scale);
    let tol = 1e-7;
    if timing.samples == 0 {
        return zero_sample_row(id, desc, tol);
    }
    let start = std::time::Instant::now();
    let (base, market) = ccb_afv_benchmark_inputs();
    let amc = ccb::LsmcConfig {
        num_paths: 2048,
        steps_per_year: 128,
        basis_degree: 0,
        antithetic_control_variate: true,
        seed: 156,
        ..Default::default()
    };
    let model = ccb::HwHazardCbModel {
        rate_volatility: 0.0,
        hazard_log_volatility: 0.0,
        ..Default::default()
    };
    let mut prepared = Vec::new();
    for i in 0..8 {
        let contract = resolve_zero_coupon_cb(
            &base,
            format!("bench-156-{i}"),
            28,
            if i % 2 == 0 { 100.0 } else { 250.0 },
            None,
            false,
        );
        let mut m = market.clone();
        m.spot = 6.0;
        m.equity_surface.as_mut().unwrap().spot = 6.0;
        m.equity_surface.as_mut().unwrap().flat_volatility = 0.0;
        m.credit_curve
            .as_mut()
            .unwrap()
            .hazard_rates
            .fill(0.04 + 0.02 * (i / 2) as f64);
        prepared.push(ccb::prepare_hybrid_cb_model(&contract, &m, &model, &amc).unwrap());
    }
    let calibration_time = start.elapsed();
    let last = prepared[0].times().len() - 1;
    assert!(last >= 8);
    let times: Vec<_> = (0..=8).map(|i| prepared[0].times()[i * last / 8]).collect();
    let fit_start = std::time::Instant::now();
    let surfaces: Vec<_> = prepared
        .iter()
        .map(|p| {
            let trajectory = p
                .sample_path_trajectory(
                    ccb::HybridCbConditionalState {
                        horizon_time: 0.0,
                        log_spot: p.market().spot.ln(),
                        rate_z: 0.0,
                        hazard_y: 0.0,
                    },
                    1,
                    0,
                )
                .unwrap();
            let horizons = times
                .iter()
                .map(|&time| {
                    let k = p.times().binary_search_by(|x| x.total_cmp(&time)).unwrap();
                    let x = trajectory[k].state.log_spot;
                    ccb::HybridCbHorizonRequest {
                        horizon_time: time,
                        bounds: [(x, x), (0.0, 0.0), (0.0, 0.0)],
                        degrees: [0; 3],
                    }
                })
                .collect();
            ccb::fit_hybrid_cb_chebyshev_surface(
                p,
                &ccb::HybridCbSurfaceRequest {
                    horizons,
                    config: amc,
                },
            )
            .unwrap()
        })
        .collect();
    let fit_time = fit_start.elapsed();
    let ids: Vec<_> = (0..16).map(|i| format!("trade-{i:02}")).collect();
    let issuers = ["issuer-a", "issuer-b", "issuer-c", "issuer-d"];
    let equities = ["equity-a", "equity-b", "equity-c", "equity-d"];
    let faces: Vec<_> = (0..16)
        .map(|i| [100.0, -70.0, 50.0, -20.0][i % 4])
        .collect();
    let trades: Vec<_> = (0..16)
        .map(|i| {
            let p = 2 * (i / 4) + i % 2;
            ConvertibleNettingSetTradeSpec {
                trade_id: &ids[i],
                issuer_id: issuers[i / 4],
                equity_id: equities[i / 4],
                signed_face_notional: faces[i],
                prepared: &prepared[p],
                surface: &surfaces[p],
                payoff: ConvertibleExposurePayoff::CbLinkedClaim,
            }
        })
        .collect();
    let factors = ConvertibleNettingFactorConfig {
        rate_loadings: vec![],
        issuer_loadings: issuers.iter().map(|id| (id.to_string(), vec![])).collect(),
        equity_loadings: equities.iter().map(|id| (id.to_string(), vec![])).collect(),
        counterparty_loadings: vec![],
        counterparty_base_hazard: 0.12,
        counterparty_mean_reversion: 0.4,
        counterparty_log_volatility: 0.1,
        counterparty_recovery: 0.4,
        own_hazard_rate: 0.06,
        own_recovery: 0.4,
    };
    let cfg = ConvertibleNettingSetXvaConfig {
        csa: ConvertibleNettingSetCsaConfig {
            netting_set_id: "benchmark-156",
            counterparty_id: "cp",
            own_entity_id: "own",
            currency: &ccb::Currency::Cny,
            vm_enabled: true,
            threshold_receive: 0.0,
            threshold_post: 0.0,
            mta_receive: 0.0,
            mta_post: 0.0,
            coverage_receive: 0.4,
            coverage_post: 0.6,
            margin_period_of_risk_steps: 1,
            opening_vm_received: 0.0,
            initial_margin_received: 0.0,
            initial_margin_posted: 0.0,
            received_vm_reusable: true,
        },
        factors: &factors,
        horizon_times: &times,
        exposure_horizon_count: 8,
        training_paths: 2048,
        evaluation_paths: 1024,
        seed: 156,
        mark_mode: ConvertibleNettingMarkMode::SurfaceOnly,
        conditional_lsmc: amc,
        domain_policy: HybridAscotDomainPolicy::Clamp,
        funding_borrow_spread: 0.015,
        funding_lend_spread: 0.005,
        im_funding_spread: 0.01,
    };
    let prepare_start = std::time::Instant::now();
    let paths = prepare_convertible_netting_set_xva(&trades, &cfg).unwrap();
    let outer_time = prepare_start.elapsed();
    let mark_start = std::time::Instant::now();
    let cached = paths.prepare_unit_claims(cfg.mark_mode).unwrap();
    let mark_time = mark_start.elapsed();
    let risk = NettingXvaRiskConfig {
        factors: Vec::new(),
        scope: NettingXvaRiskScope::ConditionalUnitClaims,
        include_trade_marginals: true,
        include_removals: false,
    };
    let optimized = || cached.evaluate_risk(&risk).unwrap();
    let baseline = |h: f64| -> Vec<NettingXvaComponents> {
        (0..16)
            .map(|i| {
                let mut up = faces.clone();
                let mut down = faces.clone();
                up[i] += h;
                down[i] -= h;
                let u = cached
                    .evaluate_components_with_notionals(&up)
                    .unwrap()
                    .components();
                let d = cached
                    .evaluate_components_with_notionals(&down)
                    .unwrap()
                    .components();
                let x: [f64; 6] = std::array::from_fn(|k| (u[k] - d[k]) / (2.0 * h));
                NettingXvaComponents {
                    cva: x[0],
                    dva: x[1],
                    fca: x[2],
                    fba: x[3],
                    im_funding_cost: x[4],
                    fva: x[5],
                }
            })
            .collect()
    };
    let fast = optimized();
    assert_eq!(fast.allocations.len(), 16);
    assert_eq!(fast.base.horizon_times.len(), 8);
    assert_eq!(fast.work.bumped_full_evaluations, 0);
    assert_eq!(fast.work.ledger_sweeps, 1);
    let mut max_error = 0.0_f64;
    for h in [0.001, 0.0005, 0.002] {
        let reference = baseline(h);
        assert_eq!(reference.len(), fast.allocations.len());
        for (i, (a, b)) in fast.allocations.iter().zip(&reference).enumerate() {
            assert_eq!(a.trade_id, ids[i]);
            assert_eq!(a.signed_face_notional, faces[i]);
            max_error = max_error.max(max_abs_diff(
                "XVA marginals",
                &b.components(),
                &a.marginal_per_face.components(),
            ));
        }
    }
    for k in 0..6 {
        let actual = fast.base.components().components()[k];
        let sum: f64 = fast
            .allocations
            .iter()
            .map(|a| a.euler.unwrap().components()[k])
            .sum();
        let gross: f64 = fast
            .allocations
            .iter()
            .map(|a| a.euler.unwrap().components()[k].abs())
            .sum();
        assert!((sum - actual).abs() <= 512.0 * f64::EPSILON * gross.max(1.0));
    }
    // Near-offset and exact-offset oracles use the same claim, not standalone CVA bumps.
    let pair: Vec<_> = [100.0, -99.995]
        .into_iter()
        .enumerate()
        .map(|(i, n)| ConvertibleNettingSetTradeSpec {
            trade_id: &ids[i],
            signed_face_notional: n,
            ..trades[0].clone()
        })
        .collect();
    let small = ConvertibleNettingSetXvaConfig {
        evaluation_paths: 32,
        ..cfg.clone()
    };
    let mut pair_factors = factors.clone();
    pair_factors
        .issuer_loadings
        .retain(|id, _| id == issuers[0]);
    pair_factors
        .equity_loadings
        .retain(|id, _| id == equities[0]);
    let pair_config = ConvertibleNettingSetXvaConfig {
        factors: &pair_factors,
        ..small.clone()
    };
    let near_paths = prepare_convertible_netting_set_xva(&pair, &pair_config).unwrap();
    let near_cache = near_paths.prepare_unit_claims(small.mark_mode).unwrap();
    let near = near_cache.evaluate_risk(&risk).unwrap();
    assert!(near.allocations[1].euler.unwrap().cva < 0.0);
    for k in 0..6 {
        let sum: f64 = near
            .allocations
            .iter()
            .map(|a| a.euler.unwrap().components()[k])
            .sum();
        let gross: f64 = near
            .allocations
            .iter()
            .map(|a| a.euler.unwrap().components()[k].abs())
            .sum();
        assert!(
            (sum - near.base.components().components()[k]).abs()
                <= 256.0 * f64::EPSILON * gross.max(1.0)
        );
    }
    assert_eq!(
        near_cache
            .evaluate_components_with_notionals(&[100.0, -100.0])
            .unwrap(),
        NettingXvaComponents::default()
    );
    // Independent deterministic fixed-closeout oracle, including coupon/redemption in MPoR.
    for rate in [-0.1_f64, 0.0, 0.1] {
        for face in [100.0, 250.0] {
            let mut spec = prepared[0].contract().spec.spec.clone();
            spec.face_per_unit = face;
            spec.conversion.initial_ratio = face / spec.conversion.initial_price;
            spec.coupons = vec![ccb::CouponPeriod {
                start_date: base.valuation_date,
                end_date: base.valuation_date.add_days(14),
                payment_date: base.valuation_date.add_days(14),
                kind: ccb::CouponKind::Fixed { rate: 0.12 },
                day_count: ccb::DayCountConvention::Act365Fixed,
                ex_coupon_days: 0,
                fixing_date: None,
            }];
            let contract = ccb::resolve_contract(
                spec.validate().unwrap(),
                &base.calendar,
                base.valuation_date,
                None,
            )
            .unwrap();
            let mut market = prepared[0].market().clone();
            market.credit_curve.as_mut().unwrap().hazard_rates.fill(0.0);
            for (t, d) in market
                .discount_curve
                .times
                .iter()
                .zip(&mut market.discount_curve.discounts)
            {
                *d = (-rate * t).exp();
            }
            let ac = ccb::LsmcConfig {
                num_paths: 256,
                ..amc
            };
            let p = ccb::prepare_hybrid_cb_model(&contract, &market, &model, &ac).unwrap();
            let trajectory = p
                .sample_path_trajectory(
                    ccb::HybridCbConditionalState {
                        horizon_time: 0.0,
                        log_spot: market.spot.ln(),
                        rate_z: 0.0,
                        hazard_y: 0.0,
                    },
                    1,
                    0,
                )
                .unwrap();
            let horizons = trajectory
                .iter()
                .map(|pt| {
                    let x = pt.state.log_spot;
                    ccb::HybridCbHorizonRequest {
                        horizon_time: pt.state.horizon_time,
                        bounds: [(x, x), (0.0, 0.0), (0.0, 0.0)],
                        degrees: [0; 3],
                    }
                })
                .collect();
            let surface = ccb::fit_hybrid_cb_chebyshev_surface(
                &p,
                &ccb::HybridCbSurfaceRequest {
                    horizons,
                    config: ac,
                },
            )
            .unwrap();
            let end = *p.times().last().unwrap();
            let times = [0.0, end];
            let mut f = pair_factors.clone();
            f.counterparty_log_volatility = 0.0;
            let mut c = pair_config.clone();
            c.factors = &f;
            c.horizon_times = &times;
            c.exposure_horizon_count = 1;
            c.evaluation_paths = 4;
            c.conditional_lsmc = ac;
            c.csa.vm_enabled = false;
            c.csa.opening_vm_received = 5.0;
            let trade = ConvertibleNettingSetTradeSpec {
                trade_id: "oracle",
                issuer_id: issuers[0],
                equity_id: equities[0],
                signed_face_notional: 100.0,
                prepared: &p,
                surface: &surface,
                payoff: ConvertibleExposurePayoff::CbLinkedClaim,
            };
            let pv = 100.0 * (-rate * end).exp()
                + 100.0 * 0.12 * (14.0 / 365.0) * (-rate * 14.0 / 365.0).exp();
            let annuity = |a: f64| {
                if a == 0.0 {
                    end
                } else {
                    -(-a * end).exp_m1() / a
                }
            };
            let gamma = f.counterparty_base_hazard + f.own_hazard_rate;
            for sign in [1.0, -1.0] {
                c.csa.opening_vm_received = 5.0 * sign;
                let t = ConvertibleNettingSetTradeSpec {
                    signed_face_notional: 100.0 * sign,
                    ..trade.clone()
                };
                let r = evaluate_convertible_netting_set_xva(&[t], &c).unwrap();
                let credit = (pv - 5.0) * annuity(gamma);
                let expected = if sign > 0.0 {
                    credit * f.counterparty_base_hazard * (1.0 - f.counterparty_recovery)
                } else {
                    credit * f.own_hazard_rate * (1.0 - f.own_recovery)
                };
                assert!((if sign > 0.0 { r.cva } else { r.dva } - expected).abs() < 1e-10);
                let funding = (pv - 5.0) * annuity(rate + gamma);
                assert!(
                    (if sign > 0.0 { r.fca } else { r.fba }
                        - funding
                            * if sign > 0.0 {
                                c.funding_borrow_spread
                            } else {
                                c.funding_lend_spread
                            })
                    .abs()
                        < 1e-10
                );
            }
            c.csa.opening_vm_received = 0.0;
            let mut zero = f.clone();
            zero.counterparty_base_hazard = 0.0;
            zero.own_recovery = 1.0;
            c.factors = &zero;
            let cp_risk = NettingXvaRiskConfig {
                factors: vec![NettingXvaRiskFactor::CounterpartyBaseHazard],
                ..risk.clone()
            };
            let r = prepare_convertible_netting_set_xva(&[trade], &c)
                .unwrap()
                .evaluate_risk(c.mark_mode, &cp_risk)
                .unwrap();
            assert_eq!(r.base.cva, 0.0);
            assert_eq!(r.base.dva, 0.0);
            assert!(
                (r.sensitivities[0].derivative.unwrap().cva
                    - pv * (1.0 - zero.counterparty_recovery) * annuity(zero.own_hazard_rate))
                .abs()
                    < 1e-9
            );
        }
    }
    // Nonhomogeneous CSA and removals are separate, untimed correctness work.
    let mut nonhom = small.clone();
    nonhom.csa.threshold_receive = 5.0;
    nonhom.csa.threshold_post = 3.0;
    nonhom.csa.mta_receive = 1.0;
    nonhom.csa.mta_post = 2.0;
    nonhom.csa.opening_vm_received = 1.0;
    nonhom.csa.initial_margin_posted = 2.0;
    nonhom.csa.initial_margin_received = 1.0;
    nonhom.csa.received_vm_reusable = false;
    let npaths = prepare_convertible_netting_set_xva(&trades, &nonhom).unwrap();
    let nc = npaths.prepare_unit_claims(cfg.mark_mode).unwrap();
    let mut nrisk = risk.clone();
    nrisk.include_removals = true;
    let nr = nc.evaluate_risk(&nrisk).unwrap();
    assert!(nr.euler_residual.is_none());
    for (i, a) in nr.allocations.iter().enumerate() {
        assert!(a.euler.is_none());
        let mut without = faces.clone();
        without[i] = 0.0;
        let minus = nc.evaluate_components_with_notionals(&without).unwrap();
        for ((v, m), r) in nr
            .base
            .components()
            .components()
            .into_iter()
            .zip(minus.components())
            .zip(a.removal.unwrap().components())
        {
            assert!((v - m - r).abs() < 1e-10);
        }
    }
    // Integrated hazard/funding directions: matched full-netting-set rebuilds, not issuer threshold FDs.
    nrisk.factors = vec![
        NettingXvaRiskFactor::CounterpartyBaseHazard,
        NettingXvaRiskFactor::OwnHazardRate,
        NettingXvaRiskFactor::BorrowFundingSpread,
        NettingXvaRiskFactor::LendFundingSpread,
        NettingXvaRiskFactor::ImFundingSpread,
    ];
    let market_risk = nc.evaluate_risk(&nrisk).unwrap();
    for (i, sensitivity) in market_risk.sensitivities.iter().enumerate() {
        for h in [1e-5, 5e-6, 2e-5] {
            let bump = |sign: f64| {
                let mut f = factors.clone();
                let mut c = nonhom.clone();
                match i {
                    0 => f.counterparty_base_hazard += sign * h,
                    1 => f.own_hazard_rate += sign * h,
                    2 => c.funding_borrow_spread += sign * h,
                    3 => c.funding_lend_spread += sign * h,
                    _ => c.im_funding_spread += sign * h,
                }
                c.factors = &f;
                evaluate_convertible_netting_set_xva(&trades, &c)
                    .unwrap()
                    .components()
            };
            let up = bump(1.0);
            let down = bump(-1.0);
            for ((u, d), a) in up
                .components()
                .into_iter()
                .zip(down.components())
                .zip(sensitivity.derivative.unwrap().components())
            {
                assert!(((u - d) / (2.0 * h) - a).abs() < 2e-7);
            }
        }
    }
    assert!(max_error < 1e-7, "cached ledger marginal error {max_error}");
    eprintln!(
        "156 conditional warm ledger: 16 trades, 4 issuers, 512 antithetic pairs, 2048 fit paths, 8 reporting nodes, degree-zero cash-claim surfaces; calibration={calibration_time:?}, fit={fit_time:?}, outer={outer_time:?}, marks={mark_time:?}; queries={}, direct calls={}, counted clamps={}; 1 analytic sweep vs 32 cached FD sweeps; recalibrated market/policy risk unavailable",
        fast.base.surface_queries, fast.work.direct_fallback_calls, fast.work.out_of_domain_queries
    );
    let mut row = run_comparison(
        id,
        desc,
        timing,
        tol,
        || baseline(0.001).iter().map(|x| x.cva).sum(),
        || {
            optimized()
                .allocations
                .iter()
                .map(|a| a.marginal_per_face.cva)
                .sum()
        },
    );
    patch_row_parity(&mut row, max_error);
    row
}

/// Nonregulatory sensitivity IM, frozen pricing maps/actions, and exogenous capital.
/// Cold/strong-FD preparation is separate from the candidate-only aggregate replay.
pub fn benchmark_ccb_dynamic_im_mva_and_incremental_xva(scale: usize) -> ComparisonRow {
    use ql_portfolio::*;
    let id = "157_ccb_dynamic_im_mva_and_incremental_xva";
    let desc = "Shared-factor CB/ASCOT sensitivity-IM proxy: cold full-book scalar-state FD versus fused jets/candidate aggregate replay (strong cached-state FD checked separately)";
    let timing = config(scale);
    let tol = 1e-8;
    if timing.samples == 0 {
        return zero_sample_row(id, desc, tol);
    }
    let smoke = timing.samples == 1 && timing.warmup_iters == 0;
    let paths = if smoke { 64 } else { 1024 };
    let start = std::time::Instant::now();
    let (base, market) = ccb_afv_benchmark_inputs();
    let fit = ccb::LsmcConfig {
        num_paths: if smoke { 256 } else { 4096 },
        steps_per_year: 128,
        basis_degree: 3,
        antithetic_control_variate: true,
        seed: 157,
        ..Default::default()
    };
    let model = ccb::HwHazardCbModel {
        rate_volatility: 0.015,
        hazard_log_volatility: 0.2,
        ..Default::default()
    };
    let issuers = ["i0", "i1", "i2", "i3"];
    let equities = ["e0", "e1", "e2", "e3"];
    let mut prepared = Vec::new();
    for i in 0..8 {
        let strike = base.spec.spec.conversion.initial_price;
        let c = resolve_zero_coupon_cb(
            &base,
            format!("bench-157-{i}"),
            28,
            if i % 2 == 0 { 100.0 } else { 250.0 },
            None,
            i / 2 == 0,
        );
        let mut m = market.clone();
        m.spot = if i / 2 == 0 {
            2.0 * strike
        } else {
            strike * 0.95
        };
        m.equity_surface.as_mut().unwrap().spot = m.spot;
        m.equity_surface.as_mut().unwrap().flat_volatility = 0.25;
        m.credit_curve
            .as_mut()
            .unwrap()
            .hazard_rates
            .fill(0.03 + 0.02 * (i / 2) as f64);
        if i / 2 == 0 {
            m.borrow_curve = Some(ccb::CurveSnapshot {
                times: vec![1.0],
                values: vec![0.5],
                extrapolation: ccb::CurveExtrapolation::FlatForward,
            });
        }
        prepared.push(ccb::prepare_hybrid_cb_model(&c, &m, &model, &fit).unwrap());
    }
    let calibration_time = start.elapsed();
    let times = prepared[0].times().to_vec();
    assert!(times.len() >= 9);
    let fit_start = std::time::Instant::now();
    let surfaces: Vec<_> = prepared
        .iter()
        .map(|p| {
            let x = p.market().spot.ln();
            let horizons = [0.0, *times.last().unwrap()]
                .into_iter()
                .map(|t| ccb::HybridCbHorizonRequest {
                    horizon_time: t,
                    bounds: [(x, x), (0.0, 0.0), (0.0, 0.0)],
                    degrees: [0; 3],
                })
                .collect();
            let mut s = ccb::fit_hybrid_cb_chebyshev_surface(
                p,
                &ccb::HybridCbSurfaceRequest {
                    config: fit,
                    horizons,
                },
            )
            .unwrap();
            // A captured cloud cannot cover every evaluation tail. Explicit conditioned
            // patches price those domains during preparation; no gradient is clamped.
            for &t in &times[..times.len() - 1] {
                let degrees = if smoke || t == 0.0 { [2; 3] } else { [6, 4, 4] };
                s = s
                    .with_conditioned_risk_patch(
                        p,
                        t,
                        [(x - 1.0, x + 1.0), (-0.15, 0.15), (-1.5, 1.5)],
                        degrees,
                        &fit,
                    )
                    .unwrap();
            }
            s
        })
        .collect();
    let fitting_time = fit_start.elapsed();
    let root = &surfaces[2].slices()[0].value;
    let root_jet = root
        .eval_value_gradient_hessian(
            ccb::HybridCbConditionalState {
                horizon_time: 0.0,
                log_spot: prepared[2].market().spot.ln(),
                rate_z: 0.0,
                hazard_y: 0.0,
            },
            root.event_state_key(),
        )
        .unwrap();
    assert_eq!(root_jet.identified_axes, [true; 3]);
    assert!(root_jet.gradient.iter().all(|g| g.abs() > 1e-8));
    let factors = ConvertibleNettingFactorConfig {
        rate_loadings: vec![],
        equity_loadings: equities.iter().map(|id| (id.to_string(), vec![])).collect(),
        issuer_loadings: issuers.iter().map(|id| (id.to_string(), vec![])).collect(),
        counterparty_loadings: vec![],
        counterparty_base_hazard: 0.12,
        counterparty_mean_reversion: 0.3,
        counterparty_log_volatility: 0.15,
        counterparty_recovery: 0.4,
        own_hazard_rate: 0.06,
        own_recovery: 0.4,
    };
    let cfg = ConvertibleNettingSetXvaConfig {
        csa: ConvertibleNettingSetCsaConfig {
            netting_set_id: "benchmark-157",
            counterparty_id: "cp",
            own_entity_id: "own",
            currency: &ccb::Currency::Cny,
            vm_enabled: true,
            threshold_receive: 0.0,
            threshold_post: 0.0,
            mta_receive: 0.0,
            mta_post: 0.0,
            coverage_receive: 0.4,
            coverage_post: 0.6,
            margin_period_of_risk_steps: 0,
            opening_vm_received: 0.0,
            initial_margin_received: 0.0,
            initial_margin_posted: 0.0,
            received_vm_reusable: true,
        },
        factors: &factors,
        horizon_times: &times,
        exposure_horizon_count: times.len(),
        training_paths: if smoke { 32 } else { 512 },
        evaluation_paths: paths,
        seed: 157,
        mark_mode: ConvertibleNettingMarkMode::SurfaceOnly,
        conditional_lsmc: fit,
        domain_policy: HybridAscotDomainPolicy::Reject,
        funding_borrow_spread: 0.03,
        funding_lend_spread: 0.01,
        im_funding_spread: 0.02,
    };
    let mut mapping = equities
        .iter()
        .map(|id| ConvertibleImFactor::EquityLogSpot(id.to_string()))
        .collect::<Vec<_>>();
    mapping.push(ConvertibleImFactor::DomesticRateState);
    mapping.extend(
        issuers
            .iter()
            .map(|id| ConvertibleImFactor::IssuerLogHazard(id.to_string())),
    );
    let im = ccb::CheckedSensitivityImModel::new(
        (0..9)
            .map(|i| ccb::SensitivityImFactor {
                id: format!("proxy-{i}"),
                risk_weight: if i == 4 { 0.01 } else { 0.2 },
                concentration_threshold: None,
            })
            .collect(),
        &(0..9)
            .map(|i| (0..9).map(|j| if i == j { 1.0 } else { 0.1 }).collect())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let margin = default_exposure_margin_config(
        &im,
        &mapping,
        &times[..times.len() - 1],
        *times.last().unwrap(),
        0.0,
    );
    let risk = NettingXvaRiskConfig {
        factors: vec![],
        scope: NettingXvaRiskScope::ConditionalUnitClaims,
        include_trade_marginals: false,
        include_removals: false,
    };
    let ids: Vec<_> = (0..64).map(|i| format!("trade-{i:02}")).collect();
    let make_trades = |n: usize| {
        (0..n)
            .map(|i| {
                let issuer = i % 4;
                let index = 2 * issuer + (i / 4) % 2;
                ConvertibleNettingSetTradeSpec {
                    trade_id: &ids[i],
                    issuer_id: issuers[issuer],
                    equity_id: equities[issuer],
                    signed_face_notional: [100.0, -70.0, 50.0, -20.0][i % 4],
                    prepared: &prepared[index],
                    surface: &surfaces[index],
                    payoff: if issuer == 0 {
                        ConvertibleExposurePayoff::Ascot {
                            strike_convention: AscotStrikeConvention::DirtyStrikeSchedule(
                                vec![0.0; times.len()],
                            ),
                            recall_penalty_bps: 0.0,
                        }
                    } else {
                        ConvertibleExposurePayoff::CbLinkedClaim
                    },
                }
            })
            .collect::<Vec<_>>()
    };
    let trades = make_trades(16);
    let prep_start = std::time::Instant::now();
    let book = prepare_convertible_netting_set_xva(&trades, &cfg).unwrap();
    let outer_time = prep_start.elapsed();
    let cache_start = std::time::Instant::now();
    let cache = book.prepare_margin_cache(&margin, &risk).unwrap();
    let cache_time = cache_start.elapsed();
    assert!(
        cache.report().mva > 0.0
            && cache.report().kva > 0.0
            && cache.report().work.value_gradient_hessian_queries > 0
    );
    assert!(cache.report().xva_risk.base.dva > 0.0 && cache.report().xva_risk.base.fba > 0.0);
    let asset_trades: Vec<_> = trades
        .iter()
        .map(|t| ConvertibleNettingSetTradeSpec {
            signed_face_notional: -t.signed_face_notional,
            ..t.clone()
        })
        .collect();
    let assets =
        evaluate_convertible_netting_set_xva_with_mva_kva(&asset_trades, &cfg, &margin, &risk)
            .unwrap();
    assert!(assets.xva_risk.base.cva > 0.0 && assets.xva_risk.base.fca > 0.0);
    let mut candidate = trades[1].clone();
    candidate.trade_id = "aaa-candidate";
    candidate.signed_face_notional = 35.0;
    // Degree-six patches need smaller central differences; half/double steps
    // below check truncation without relaxing componentwise parity.
    let fd_steps = [1e-5, 1e-6, 1e-5];
    let optimized = || book.evaluate_incremental_trade(&cache, &candidate).unwrap();
    let strong = |steps| {
        let fd = book
            .prepare_margin_cache_with_state_fd(&margin, &risk, steps)
            .unwrap();
        book.evaluate_incremental_trade(&fd, &candidate).unwrap()
    };
    let cold = || {
        let b = prepare_convertible_netting_set_xva(&trades, &cfg).unwrap();
        let fd = b
            .prepare_margin_cache_with_state_fd(&margin, &risk, fd_steps)
            .unwrap();
        b.evaluate_incremental_trade(&fd, &candidate).unwrap()
    };
    let fast = optimized();
    let strong_start = std::time::Instant::now();
    let reference = strong(fd_steps);
    let strong_time = strong_start.elapsed();
    let mut max_error: f64 = 0.0;
    for h in [0.5, 1.0, 2.0] {
        let fd = strong(fd_steps.map(|step| h * step));
        assert_eq!(
            fd.expected_posted_im_change.len(),
            fast.expected_posted_im_change.len()
        );
        let fd_components = fd.incremental.components();
        let fast_components = fast.incremental.components();
        let errors = fd_components
            .iter()
            .chain(&fd.expected_posted_im_change)
            .zip(
                fast_components
                    .iter()
                    .chain(&fast.expected_posted_im_change),
            )
            .map(|(a, b)| (a - b).abs() / a.abs().max(b.abs()).max(1.0));
        max_error = max_error.max(checked_max_error("incremental XVA and IM", errors));
    }
    for n in [4, 16, 64] {
        let trades = make_trades(n);
        let b = prepare_convertible_netting_set_xva(&trades, &cfg).unwrap();
        let c = b.prepare_margin_cache(&margin, &risk).unwrap();
        let q = b.evaluate_incremental_trade(&c, &candidate).unwrap();
        assert_eq!(q.work.new_outer_paths, 0);
        assert_eq!(q.work.incumbent_queries, 0);
        assert_eq!(q.work.ledger_sweeps, 1);
        assert_eq!(q.work.bumped_full_evaluations, 0);
        assert_eq!(
            q.work.value_gradient_hessian_queries,
            fast.work.value_gradient_hessian_queries
        );
        assert_eq!(q.work.scalar_queries, fast.work.scalar_queries);
        let mut full = trades;
        if n == 64 {
            // An identical candidate expressed as a face change preserves the
            // existing 64-trade full-report resource limit.
            full[1].signed_face_notional += candidate.signed_face_notional;
        } else {
            full.push(candidate.clone());
        }
        let r =
            evaluate_convertible_netting_set_xva_with_mva_kva(&full, &cfg, &margin, &risk).unwrap();
        for (a, b) in q
            .augmented
            .components()
            .into_iter()
            .zip(r.values().components())
        {
            assert!(a.is_finite() && b.is_finite());
            assert!((a - b).abs() <= 1e-10 * a.abs().max(b.abs()).max(1.0));
        }
        for (change, base, full) in [
            (
                &q.expected_posted_im_change,
                &c.report().expected_posted_im,
                &r.expected_posted_im,
            ),
            (
                &q.expected_received_im_change,
                &c.report().expected_received_im,
                &r.expected_received_im,
            ),
            (
                &q.expected_capital_change,
                &c.report().expected_capital,
                &r.expected_capital,
            ),
            (
                &q.expected_exposure_change,
                &c.report().xva_risk.base.expected_exposure,
                &r.xva_risk.base.expected_exposure,
            ),
            (
                &q.expected_negative_exposure_change,
                &c.report().xva_risk.base.expected_negative_exposure,
                &r.xva_risk.base.expected_negative_exposure,
            ),
        ] {
            assert_eq!(change.len(), base.len());
            assert_eq!(change.len(), full.len());
            for ((delta, base), full) in change.iter().zip(base).zip(full) {
                assert!(delta.is_finite() && base.is_finite() && full.is_finite());
                assert!((base + delta - full).abs() <= 1e-10 * full.abs().max(base.abs()).max(1.0));
            }
        }
    }
    assert!(max_error < 1e-8, "157 state-FD component error {max_error}");
    eprintln!(
        "157 {} paths: calibration={calibration_time:?}, surface/root={fitting_time:?}, outer/policy={outer_time:?}, analytic cache={cache_time:?}, strong full-book scalar-FD={strong_time:?}; warm candidate jet/scalar queries={}/{}, incumbent/new-path/bumped-full=0/0/0, ledger=1; root-settled ASCOTs plus live nonconstant CBs, nonregulatory proxy, no financial-fit accuracy claim",
        paths, fast.work.value_gradient_hessian_queries, fast.work.scalar_queries
    );
    assert!(reference.work.scalar_queries > fast.work.scalar_queries);
    let mut row = run_comparison(
        id,
        desc,
        timing,
        tol,
        || cold().incremental.total_cost(),
        || optimized().incremental.total_cost(),
    );
    patch_row_parity(&mut row, max_error);
    row
}

def_ordered_forwarders! {
    /// Same-surrogate computational parity; financial cash/IM/lot-grid oracles live in
    /// the portfolio suite. The headline is matched warm analytic, not cold-versus-warm.
    benchmark_ccb_batch_predeal_xva_greeks_and_hedge_sizing
        => benchmark_ccb_batch_predeal_xva_greeks_and_hedge_sizing_ordered,
    /// Matched warm replay/aggregation benchmark. Fitting and third-jet construction
    /// are excluded on both sides; independent polynomial/cash oracles are untimed.
    benchmark_ccb_third_order_im_gamma_and_downgrade_csa_xva
        => benchmark_ccb_third_order_im_gamma_and_downgrade_csa_xva_ordered,
}

/// Same complete workload, with actual measurement order reversed when requested.
pub fn benchmark_ccb_batch_predeal_xva_greeks_and_hedge_sizing_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    use ql_portfolio::*;
    use std::hint::black_box;
    let id = "158_ccb_batch_predeal_xva_greeks_and_hedge_sizing";
    let desc = "Matched warm sequential analytic route preparation + exhaustive sizing versus shared-universe batch + bounded-grid sizing";
    let timing = config(scale);
    let tol = 1e-10;
    if timing.samples == 0 {
        return empty_grid_row(id, desc, tol);
    }
    let smoke = timing.samples == 1 && timing.warmup_iters == 0;
    let paths = if smoke { 32 } else { 512 };
    let incumbents = if smoke { 4 } else { 16 };
    let start = std::time::Instant::now();
    let (base, market) = ccb_afv_benchmark_inputs();
    let fit = ccb::LsmcConfig {
        num_paths: 256,
        steps_per_year: 26,
        basis_degree: 2,
        antithetic_control_variate: true,
        seed: 158,
        ..Default::default()
    };
    let model = ccb::HwHazardCbModel {
        rate_mean_reversion: 0.0,
        hazard_mean_reversion: 0.0,
        rate_volatility: 0.0,
        hazard_log_volatility: 0.0,
        ..Default::default()
    };
    let mut prepared = Vec::new();
    for i in 0..6 {
        let c = resolve_zero_coupon_cb(
            &base,
            format!("bench-158-{i}"),
            28,
            if i == 3 { 250.0 } else { 100.0 },
            Some(100.0),
            false,
        );
        let mut m = market.clone();
        m.spot = 80.0;
        m.equity_surface.as_mut().unwrap().spot = 80.0;
        m.equity_surface.as_mut().unwrap().flat_volatility = 0.0;
        m.discount_curve.discounts.fill(1.0);
        m.credit_curve
            .as_mut()
            .unwrap()
            .hazard_rates
            .fill(if i == 1 || i == 5 { 0.0 } else { 0.08 });
        m.credit_recovery = Some(0.0);
        prepared.push(ccb::prepare_hybrid_cb_model(&c, &m, &model, &fit).unwrap());
    }
    let times = [
        0.0,
        prepared[0].times()[prepared[0].times().len() / 2],
        *prepared[0].times().last().unwrap(),
    ];
    let surfaces: Vec<_> = prepared
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let x = p.market().spot.ln();
            let face = p.contract().spec.spec.face_per_unit;
            let hazard = if i == 1 || i == 5 { 0.0 } else { 0.08 };
            let mut s = ccb::fit_hybrid_cb_chebyshev_surface(
                p,
                &ccb::HybridCbSurfaceRequest {
                    config: fit,
                    horizons: times
                        .iter()
                        .map(|&h| ccb::HybridCbHorizonRequest {
                            horizon_time: h,
                            bounds: [(x + hazard * h, x + hazard * h), (0.0, 0.0), (0.0, 0.0)],
                            degrees: [0; 3],
                        })
                        .collect(),
                },
            )
            .unwrap();
            for &t in &times[..2] {
                let key = s
                    .slices()
                    .iter()
                    .find(|s| s.value.horizon_time() == t)
                    .unwrap()
                    .value
                    .event_state_key()
                    .clone();
                let tau = times[2] - t;
                let bounds = [(x - 1.0, x + 1.0), (-0.1, 0.1), (-0.6, 0.6)];
                let degrees = if smoke { [4, 6, 6] } else { [8, 10, 10] };
                let floor = |_: f64, z: f64, y: f64| face * (-(z + hazard * y.exp()) * tau).exp();
                let value = ccb::fit_hybrid_cb_chebyshev_slice_3d(
                    t,
                    key.clone(),
                    bounds,
                    degrees,
                    |xx, z, y| {
                        floor(xx, z, y)
                            + if hazard > 0.0 {
                                0.02 * face * (1.0 + (xx - x).powi(2) + 0.2 * (xx - x))
                            } else {
                                0.0
                            }
                    },
                )
                .unwrap();
                let floor =
                    ccb::fit_hybrid_cb_chebyshev_slice_3d(t, key, bounds, degrees, floor).unwrap();
                s = s.with_local_risk_patch(p, value, floor).unwrap();
            }
            s
        })
        .collect();
    let response_maps: Vec<Vec<_>> = surfaces
        .iter()
        .enumerate()
        .map(|(i, s)| {
            s.slices()
                .iter()
                .take(2)
                .flat_map(|slice| {
                    let tau = times[2] - slice.value.horizon_time();
                    let face = prepared[i].contract().spec.spec.face_per_unit;
                    let hazard = if i == 1 || i == 5 { 0.0 } else { 0.08 };
                    (0..3).map(move |d| {
                        ccb::HybridCbCoefficientResponsePatch::from_analytic_response(
                            &slice.value,
                            |x, z, y| {
                                let floor = face * (-(z + hazard * y.exp()) * tau).exp();
                                match d {
                                    0 => {
                                        if hazard > 0.0 {
                                            face * 0.05 * (1.0 + 0.1 * (x - 80.0_f64.ln()).powi(2))
                                        } else {
                                            0.0
                                        }
                                    }
                                    1 => -tau * floor,
                                    _ => -tau * y.exp() * floor,
                                }
                            },
                        )
                        .unwrap()
                    })
                })
                .collect()
        })
        .collect();
    let factors: Vec<_> = (0..3)
        .map(|k| ConvertibleNettingFactorConfig {
            rate_loadings: vec![],
            equity_loadings: [("e".into(), vec![]), ("a".into(), vec![])].into(),
            issuer_loadings: [("i".into(), vec![]), ("j".into(), vec![])].into(),
            counterparty_loadings: vec![],
            counterparty_base_hazard: 0.12 + 0.04 * k as f64,
            counterparty_mean_reversion: 0.3,
            counterparty_log_volatility: 0.1 * k as f64,
            counterparty_recovery: 0.4,
            own_hazard_rate: 0.06,
            own_recovery: 0.4,
        })
        .collect();
    let ids: Vec<_> = (0..incumbents).map(|i| format!("inc{i}")).collect();
    let trades: Vec<Vec<_>> = (0..3)
        .map(|k| {
            (0..incumbents)
                .map(|i| {
                    let j = i % 2;
                    ConvertibleNettingSetTradeSpec {
                        trade_id: &ids[i],
                        issuer_id: if j == 0 { "i" } else { "j" },
                        equity_id: if j == 0 { "e" } else { "a" },
                        signed_face_notional: if k == 1 { -100.0 } else { 100.0 },
                        prepared: &prepared[j],
                        surface: &surfaces[j],
                        payoff: ConvertibleExposurePayoff::CbLinkedClaim,
                    }
                })
                .collect()
        })
        .collect();
    let names = ["A", "B", "C"];
    let cp_names = ["cp-A", "cp-B", "cp-C"];
    let configs: Vec<_> = (0..3)
        .map(|k| ConvertibleNettingSetXvaConfig {
            csa: ConvertibleNettingSetCsaConfig {
                netting_set_id: names[k],
                counterparty_id: cp_names[k],
                own_entity_id: "own",
                currency: &ccb::Currency::Cny,
                vm_enabled: true,
                threshold_receive: 2.0 * k as f64,
                threshold_post: 1.0,
                mta_receive: 0.0,
                mta_post: 0.0,
                coverage_receive: 0.4,
                coverage_post: 0.6,
                margin_period_of_risk_steps: 0,
                opening_vm_received: 0.0,
                initial_margin_received: 0.0,
                initial_margin_posted: 0.0,
                received_vm_reusable: k != 2,
            },
            factors: &factors[k],
            horizon_times: &times,
            exposure_horizon_count: 3,
            training_paths: 32,
            evaluation_paths: paths,
            seed: 158,
            mark_mode: ConvertibleNettingMarkMode::SurfaceOnly,
            conditional_lsmc: fit,
            domain_policy: HybridAscotDomainPolicy::Reject,
            funding_borrow_spread: 0.03,
            funding_lend_spread: 0.01,
            im_funding_spread: 0.02,
        })
        .collect();
    let universe = PreparedConvertibleXvaRoutingUniverse::new(
        trades
            .iter()
            .zip(&configs)
            .map(|(t, c)| prepare_convertible_netting_set_xva(t, c).unwrap())
            .collect(),
    )
    .unwrap();
    let mapping = [
        ConvertibleImFactor::EquityLogSpot("e".into()),
        ConvertibleImFactor::EquityLogSpot("a".into()),
        ConvertibleImFactor::DomesticRateState,
        ConvertibleImFactor::IssuerLogHazard("i".into()),
        ConvertibleImFactor::IssuerLogHazard("j".into()),
    ];
    let im = ccb::CheckedSensitivityImModel::new(
        (0..5)
            .map(|i| ccb::SensitivityImFactor {
                id: format!("f{i}"),
                risk_weight: if i == 2 { 0.01 } else { 0.1 },
                concentration_threshold: Some(50.0),
            })
            .collect(),
        &(0..5)
            .map(|i| (0..5).map(|j| if i == j { 1.0 } else { 0.0 }).collect())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let margin = default_exposure_margin_config(&im, &mapping, &times[..2], times[2], 0.0);
    let risk = NettingXvaRiskConfig {
        factors: vec![
            NettingXvaRiskFactor::LogSpot {
                equity_id: "e".into(),
            },
            NettingXvaRiskFactor::EquityFlatVolatility {
                equity_id: "e".into(),
            },
            NettingXvaRiskFactor::DomesticParallelZeroRate,
            NettingXvaRiskFactor::IssuerParallelHazard {
                issuer_id: "i".into(),
            },
            NettingXvaRiskFactor::CounterpartyBaseHazard,
            NettingXvaRiskFactor::ImFundingSpread,
            NettingXvaRiskFactor::CapitalCostRate,
        ],
        scope: NettingXvaRiskScope::FrozenSurfacePathLaw,
        include_trade_marginals: false,
        include_removals: false,
    };
    let response = |id, index: usize| {
        response_maps[index]
            .iter()
            .enumerate()
            .filter(|(i, _)| index != 1 && index != 5 || i % 3 == 1)
            .map(|(i, patch)| ConvertibleParameterResponsePatch {
                trade_id: id,
                factor: risk.factors[[1, 2, 3][i % 3]].clone(),
                patch,
            })
            .collect::<Vec<_>>()
    };
    let base_responses: Vec<_> = ids
        .iter()
        .enumerate()
        .flat_map(|(i, id)| response(id.as_str(), i % 2))
        .collect();
    let margins: Vec<_> = universe
        .sets()
        .iter()
        .map(|p| p.prepare_margin_cache(&margin, &risk).unwrap())
        .collect();
    let nodes: Vec<_> = margins
        .iter()
        .map(|c| {
            prepare_convertible_xva_greek_cache(
                c,
                &ConvertibleGreekPreparation {
                    equity_id: "e",
                    issuer_id: "i",
                    scope: ConvertibleGreekScope::ParameterResponsiveFrozenActions,
                    responses: &base_responses,
                },
            )
            .unwrap()
        })
        .collect();
    let cache = PreparedConvertibleXvaRoutingCache::new(&universe, &nodes).unwrap();
    let candidate_ids = ["rfq0", "rfq1", "rfq2", "live-ascot"];
    let indices = [0, 3, 4, 5];
    let responses: Vec<_> = (0..4)
        .map(|i| response(candidate_ids[i], indices[i]))
        .collect();
    let ascot_patches: Vec<_> = surfaces[5]
        .slices()
        .iter()
        .take(2)
        .map(|s| ConvertibleAscotRiskPatch {
            trade_id: "live-ascot",
            slice: &s.value,
        })
        .collect();
    let routes: Vec<Vec<_>> = (0..4)
        .map(|q| {
            (0..3)
                .map(|k| ConvertiblePreDealRoute {
                    route_id: format!("q{q}-{k}"),
                    destination: k,
                    source: if q == 0 {
                        Some((0, "inc0".into()))
                    } else {
                        None
                    },
                    signed_face: if q == 1 { -25.0 } else { 25.0 },
                    execution_fee: 0.001 * k as f64,
                })
                .collect()
        })
        .collect();
    let candidates: Vec<_> = (0..4)
        .map(|q| ConvertibleAuctionCandidate {
            candidate_id: candidate_ids[q],
            rfq_group: candidate_ids[q],
            spec: IncrementalConvertibleCandidateSpec {
                trade: ConvertibleNettingSetTradeSpec {
                    trade_id: candidate_ids[q],
                    issuer_id: if q == 3 { "j" } else { "i" },
                    equity_id: if q == 3 { "a" } else { "e" },
                    signed_face_notional: 25.0,
                    prepared: &prepared[indices[q]],
                    surface: &surfaces[indices[q]],
                    payoff: if q == 3 {
                        ConvertibleExposurePayoff::Ascot {
                            strike_convention: AscotStrikeConvention::DirtyStrikeSchedule(vec![
                                1000.0, 1000.0, 0.0,
                            ]),
                            recall_penalty_bps: 0.0,
                        }
                    } else {
                        ConvertibleExposurePayoff::CbLinkedClaim
                    },
                },
                ascot_risk_patches: if q == 3 { &ascot_patches } else { &[] },
                parameter_responses: &responses[q],
            },
            routes: &routes[q],
        })
        .collect();
    let limits = vec![vec![]; 3];
    let required = vec!["rfq0".into(), "rfq1".into()];
    let request = ConvertibleAuctionRequest {
        mode: ConvertibleAuctionMode::BestBundle,
        required_groups: &required,
        max_selected: 4,
        max_evaluations: 256,
        limits: &limits,
    };
    let hedge = prepare_incremental_convertible_trade(&nodes[0], &candidates[1].spec).unwrap();
    let fixed = prepare_incremental_convertible_trade(&nodes[0], &candidates[2].spec).unwrap();
    let fixed_legs = [(&fixed, 25.0)];
    let execution = ConvertibleHedgeExecutionCost {
        half_spread: 0.001,
        impact: 0.00001,
        ..Default::default()
    };
    let hedges = [ConvertibleHedgeGridLeg {
        hedge: &hedge,
        grid: IncrementalXvaHedgeGridConfig {
            min_lots: -4,
            max_lots: 4,
            face_per_lot: 25.0,
        },
        execution,
    }];
    let sizing = ConvertibleHedgeSizingRequest {
        fixed_trades: &fixed_legs,
        hedges: &hedges,
        limits: &[],
        max_evaluations: 9,
    };
    let prep_time = start.elapsed();
    let sequential = || {
        evaluate_batch_predeal_convertible_xva_and_novation_sequential(
            &cache,
            &candidates,
            &request,
        )
        .unwrap()
    };
    let batched = || {
        evaluate_batch_predeal_convertible_xva_and_novation(&cache, &candidates, &request).unwrap()
    };
    let reference = sequential();
    let fast = batched();
    assert!(
        reference.rows.iter().all(|r| r.rejection.is_none()),
        "{:?}",
        reference
            .rows
            .iter()
            .map(|r| &r.rejection)
            .collect::<Vec<_>>()
    );
    let financial = |mut r: ConvertibleBatchPreDealXvaReport| {
        r.work = Default::default();
        for row in &mut r.rows {
            if let Some(report) = &mut row.report {
                report.ledger_sweeps = 0;
            }
        }
        if let Some(report) = &mut r.selected {
            report.ledger_sweeps = 0;
        }
        r
    };
    assert_eq!(financial(reference.clone()), financial(fast.clone())); // all financial vectors, not work counters
    assert_eq!(
        reference.work.value_gradient_hessian_queries,
        3 * fast.work.value_gradient_hessian_queries
    );
    assert_eq!(fast.work.new_outer_paths, 0);
    assert_eq!(fast.work.incumbent_queries, 0);
    assert!(
        nodes
            .iter()
            .any(|n| n.report().mva > 0.0 && n.report().kva > 0.0)
    );
    let greek =
        evaluate_incremental_convertible_trade_xva_with_greeks(&nodes[0], &fixed, 25.0, &[])
            .unwrap();
    assert!(greek.vega_sigma0.derivative.unwrap().clean_value.abs() > 0.1);
    assert!(
        greek
            .d_incremental_xva_dq
            .derivative
            .unwrap()
            .total_cost()
            .is_finite()
    );
    let brute = || {
        (-4i64..=4)
            .map(|lot| {
                let face = lot as f64 * 25.0;
                let r = evaluate_combined_incremental_convertible_xva(
                    &nodes[0],
                    &[(&fixed, 25.0), (&hedge, face)],
                    &[],
                )
                .unwrap();
                let fee = execution.half_spread * face.abs() + 0.5 * execution.impact * face * face;
                (lot, r.incremental.total_cost() + fee, r)
            })
            .min_by(|a, b| {
                a.1.total_cmp(&b.1)
                    .then(a.0.abs().cmp(&b.0.abs()))
                    .then(a.0.cmp(&b.0))
            })
            .unwrap()
    };
    let exhaustive = brute();
    let solved = solve_incremental_convertible_xva_hedge_sizing(&nodes[0], &sizing).unwrap();
    assert_eq!(solved.status, HedgeSearchStatus::GlobalGridOptimum);
    assert_eq!(solved.selected_lots, Some(vec![exhaustive.0]));
    assert_eq!(solved.objective, Some(exhaustive.1));
    assert_eq!(solved.combined.as_ref(), Some(&exhaustive.2));
    eprintln!(
        "158 K=3 Q=4 paths={paths} incumbents/set={incumbents}, 9 hedge lots: preparation={prep_time:?}; all route/component/status/profile/Greek/novation/hedge vectors checked; candidate jets shared once, no incumbent queries/new paths. Analytic coefficient responses of a manufactured frozen-action map, not a hybrid fit accuracy claim."
    );
    let mut row = crate::harness::run_comparison_ordered(
        id,
        desc,
        timing,
        tol,
        reversed,
        || {
            let r = sequential();
            let h = brute();
            let x = r.selected.as_ref().unwrap().objective + h.1;
            black_box((r, h));
            x
        },
        || {
            let r = batched();
            let h = solve_incremental_convertible_xva_hedge_sizing(&nodes[0], &sizing).unwrap();
            let x = r.selected.as_ref().unwrap().objective + h.objective.unwrap();
            black_box((r, h));
            x
        },
    );
    row.category = "8".into();
    eprintln!(
        "158 matched warm speedup {:.3}x (baseline {:.0}ns, shared {:.0}ns); >5x is a measured target, not a parity assertion",
        row.speedup, row.baseline_median_ns, row.sota_median_ns
    );
    row
}

/// Same complete workload, with actual measurement order reversed when requested.
pub fn benchmark_ccb_third_order_im_gamma_and_downgrade_csa_xva_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    use ql_portfolio::*;
    use std::hint::black_box;
    let id = "159_ccb_third_order_im_gamma_and_downgrade_csa_xva";
    let desc = "Matched warm 8-scene complete compression replay versus cached legal-set replay; third jets prepared equally, 32/512 paths";
    let timing = config(scale);
    let tol = 1e-10;
    if timing.samples == 0 {
        return empty_grid_row(id, desc, tol);
    }
    let smoke = timing.samples == 1 && timing.warmup_iters == 0;
    let paths = if smoke { 32 } else { 512 };
    let count = if smoke { 4 } else { 16 };
    let choices = if smoke { 3 } else { 5 };
    let start = std::time::Instant::now();
    let (base, market) = ccb_afv_benchmark_inputs();
    let fit = ccb::LsmcConfig {
        num_paths: 128,
        steps_per_year: 26,
        basis_degree: 2,
        seed: 159,
        antithetic_control_variate: true,
        ..Default::default()
    };
    let model = ccb::HwHazardCbModel {
        rate_volatility: 0.0,
        hazard_log_volatility: 0.0,
        ..Default::default()
    };
    let prepared: Vec<_> = (0..4)
        .map(|i| {
            let c = resolve_zero_coupon_cb(
                &base,
                format!("bench159-{i}"),
                28,
                100.0,
                Some(if i == 3 { 40.0 } else { 100.0 }),
                i == 3,
            );
            let m = wci_flat_market(&market, base.valuation_date, 80.0, None);
            ccb::prepare_hybrid_cb_model(&c, &m, &model, &fit).unwrap()
        })
        .collect();
    let (end, times, sparse, observations) = wci_times(&prepared);
    let surfaces: Vec<_> = prepared
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let x = p.market().spot.ln();
            fit_patched_surface_const90(
                p,
                fit,
                &times,
                |_| x,
                [3, 2, 2],
                |xx, z, y| {
                    let q = xx - x;
                    if i == 3 {
                        190.0
                    } else {
                        100.0
                            + 3.0 * q
                            + 2.0 * q * q
                            + if i == 2 { 0.0 } else { q * q * q }
                            + 4.0 * z
                            + 2.0 * y
                            + q * z * y
                    }
                },
            )
        })
        .collect();
    // Independent third channel and cubic norm/funding oracle (not a timing reference).
    let jet = surfaces[0].slices()[0]
        .value
        .eval_jet3_clenshaw(
            ccb::HybridCbConditionalState {
                horizon_time: 0.0,
                log_spot: 80.0_f64.ln(),
                rate_z: 0.0,
                hazard_y: 0.0,
            },
            surfaces[0].slices()[0].value.event_state_key(),
        )
        .unwrap();
    assert!((jet.jet.third_upper[0] - 6.0).abs() < 1e-10);
    assert!((jet.jet.third_upper[4] - 1.0).abs() < 1e-10);
    let oracle_im = ccb::CheckedSensitivityImModel::new(
        vec![ccb::SensitivityImFactor {
            id: "cubic".into(),
            risk_weight: 0.1,
            concentration_threshold: None,
        }],
        &[vec![1.0]],
    )
    .unwrap();
    let im = oracle_im
        .evaluate_netted(&[Dual2::<1> {
            val: 3.0,
            d1: [4.0],
            d2: [[6.0]],
        }])
        .unwrap()
        .margin;
    let gamma = 0.02 * (-(-0.3_f64).exp_m1()) / 0.3 * (im.d2[0][0] - im.d1[0]) / 10000.0;
    assert!((gamma - 3.4557570575770966e-7).abs() < 1e-12);
    let ids: Vec<_> = (0..count).map(|i| format!("inc{i}")).collect();
    let books: Vec<Vec<_>> = (0..3)
        .map(|k| {
            (0..count)
                .map(|i| {
                    let ix = if k == 2 && i == count - 1 {
                        3
                    } else if k == 2 && i == 1 {
                        2
                    } else if k == 2 {
                        1
                    } else {
                        0
                    };
                    ConvertibleNettingSetTradeSpec {
                        trade_id: &ids[i],
                        issuer_id: if k == 2 { "j" } else { "i" },
                        equity_id: if k == 2 { "a" } else { "e" },
                        signed_face_notional: if k == 1 { -100.0 } else { 100.0 },
                        prepared: &prepared[ix],
                        surface: &surfaces[ix],
                        payoff: if ix == 3 {
                            ConvertibleExposurePayoff::Ascot {
                                strike_convention: AscotStrikeConvention::DirtyStrikeSchedule(
                                    vec![50.0; times.len()],
                                ),
                                recall_penalty_bps: 0.0,
                            }
                        } else {
                            ConvertibleExposurePayoff::CbLinkedClaim
                        },
                    }
                })
                .collect()
        })
        .collect();
    let names = WCI_NAMES;
    let factors = wci_factors(false);
    let configs = wci_xva_configs(&factors, &sparse, &times, paths, 159, fit);
    let mapping: Vec<_> = (0..3)
        .map(|k| {
            vec![
                ConvertibleImFactor::EquityLogSpot(if k == 2 { "a".into() } else { "e".into() }),
                ConvertibleImFactor::DomesticRateState,
                ConvertibleImFactor::IssuerLogHazard(if k == 2 { "j".into() } else { "i".into() }),
            ]
        })
        .collect();
    let models = wci_im_models(3);
    let margins = wci_margin_configs(
        &models,
        [&mapping[0], &mapping[1], &mapping[2]],
        &sparse,
        &times,
        end,
    );
    let traces = vec![vec![0, 2, 0]; paths];
    let drivers = wci_credit_drivers(&traces);
    let step = wci_step_downs(end);
    let scene_ids: Vec<_> = (0..8).map(|m| format!("WCI-{m}")).collect();
    let scenes = wci_scenarios(
        &scene_ids,
        &observations,
        &configs,
        &margins,
        &drivers,
        &step,
    );
    let universe = prepare_convertible_credit_stress_universe(&books, &scenes).unwrap();
    // Explicit fixed-state zero parameter responses of the manufactured maps.
    let response_maps: Vec<Vec<_>> = surfaces
        .iter()
        .map(|s| {
            s.slices()
                .iter()
                .take(times.len() - 1)
                .map(|s| {
                    ccb::HybridCbCoefficientResponsePatch::from_analytic_response(
                        &s.value,
                        |_, _, _| 0.0,
                    )
                    .unwrap()
                })
                .collect()
        })
        .collect();
    let responses: Vec<Vec<_>> = books
        .iter()
        .enumerate()
        .map(|(k, book)| {
            book.iter()
                .enumerate()
                .flat_map(|(i, t)| {
                    let ix = if k == 2 && i == count - 1 {
                        3
                    } else if k == 2 && i == 1 {
                        2
                    } else if k == 2 {
                        1
                    } else {
                        0
                    };
                    let factors = [
                        NettingXvaRiskFactor::EquityFlatVolatility {
                            equity_id: t.equity_id.into(),
                        },
                        NettingXvaRiskFactor::DomesticParallelZeroRate,
                        NettingXvaRiskFactor::IssuerParallelHazard {
                            issuer_id: t.issuer_id.into(),
                        },
                    ];
                    response_maps[ix].iter().flat_map(move |patch| {
                        factors.clone().into_iter().map(move |factor| {
                            ConvertibleParameterResponsePatch {
                                trade_id: t.trade_id,
                                factor,
                                patch,
                            }
                        })
                    })
                })
                .collect()
        })
        .collect();
    let tangents = [
        NettingXvaRiskFactor::EquityFlatVolatility {
            equity_id: "a".into(),
        },
        NettingXvaRiskFactor::DomesticParallelZeroRate,
        NettingXvaRiskFactor::IssuerParallelHazard {
            issuer_id: "j".into(),
        },
    ]
    .into_iter()
    .map(|factor| ConvertibleCashParameterTangent {
        factor,
        fixed_state_partial: 0.0,
        fixed_state_partial_gradient: [0.0; 3],
        source: ParameterResponseSource::AnalyticCoefficientTangents,
    })
    .collect();
    let (binding, cash) = wci_early_ascot_settlement(&books[2][count - 1], paths, tangents);
    let cash_tapes = [ConvertibleSettlementCashTape {
        binding: &binding,
        paths: &cash,
    }];
    let requests = wci_greek_requests(&cash_tapes, |k| ConvertibleGreekPreparation {
        equity_id: if k == 2 { "a" } else { "e" },
        issuer_id: if k == 2 { "j" } else { "i" },
        scope: ConvertibleGreekScope::ParameterResponsiveFrozenActions,
        responses: &responses[k],
    });
    let cache = prepare_convertible_credit_stress_cache(&universe, &requests).unwrap();
    let legs: Vec<_> = (0..3)
        .map(|k| ConvertibleCompressionLeg {
            netting_set_id: names[k].into(),
            trade_id: ids[0].clone(),
            face_per_lot: 100.0 / (choices - 1) as f64,
            max_removed_lots: (choices - 1) as u64,
            cash_price_per_face: 1.0,
            execution: ConvertibleHedgeExecutionCost {
                half_spread: 0.0001,
                ..Default::default()
            },
        })
        .collect();
    let groups = [ConvertibleCompressionGroup {
        id: "offset-pair".into(),
        leg_indices: vec![0, 1],
        preserve_net_claim: false,
    }];
    let weights: Vec<_> = scene_ids.iter().map(|id| (id.clone(), 0.125)).collect();
    let request = ConvertibleCompressionRequest {
        legs: &legs,
        groups: &groups,
        limits: &[],
        scenario_weights: &weights,
        max_evaluations: choices * choices * choices,
    };
    let prep = start.elapsed();
    let brute = || {
        let mut best: Option<(Vec<u64>, f64, f64, ConvertibleCreditStressReport)> = None;
        for a in 0..choices {
            for b in 0..choices {
                for c in 0..choices {
                    let lots = vec![a as u64, b as u64, c as u64];
                    let unwinds: Vec<_> = legs
                        .iter()
                        .enumerate()
                        .map(|(j, l)| {
                            let face =
                                lots[j] as f64 * l.face_per_lot * if j == 1 { -1.0 } else { 1.0 };
                            ConvertibleUnwindInstruction {
                                netting_set_id: l.netting_set_id.clone(),
                                trade_id: l.trade_id.clone(),
                                signed_face_removed: face,
                                settlement_cash: face * l.cash_price_per_face,
                            }
                        })
                        .collect();
                    let r =
                        evaluate_convertible_credit_stress_attribution(&cache, &unwinds).unwrap();
                    let gross = unwinds
                        .iter()
                        .map(|u| u.signed_face_removed.abs())
                        .sum::<f64>();
                    let objective = r
                        .scenarios
                        .iter()
                        .map(|s| 0.125 * (s.incremental.total_cost() - s.incremental.clean_value))
                        .sum::<f64>()
                        - unwinds.iter().map(|u| u.settlement_cash).sum::<f64>()
                        + gross * 0.0001;
                    if best.as_ref().is_none_or(|old| {
                        objective < old.1
                            || (objective == old.1
                                && (gross > old.2 || (gross == old.2 && lots < old.0)))
                    }) {
                        best = Some((lots, objective, gross, r));
                    }
                }
            }
        }
        best.unwrap()
    };
    let reference = brute();
    let optimized = solve_convertible_portfolio_compression_and_unwind(&cache, &request).unwrap();
    assert_eq!(optimized.selected_removed_lots.as_ref(), Some(&reference.0));
    assert_eq!(optimized.objective, Some(reference.1));
    assert_eq!(optimized.evaluated_points, choices.pow(3));
    assert_eq!(optimized.feasible_points, choices.pow(3));
    let mut a = reference.3.clone();
    let mut b = optimized.selected_stress.clone().unwrap();
    a.work = Default::default();
    b.work = Default::default();
    let full_vector_difference = if a == b { 0.0 } else { f64::INFINITY };
    assert_eq!(
        a, b,
        "all financial/profile/first-risk/gamma/status/source/SE/Shapley vectors"
    );
    for (j, u) in optimized.selected_unwinds.iter().enumerate() {
        assert_eq!(
            optimized.capacity_slack_by_leg[j],
            100.0 - u.signed_face_removed.abs()
        );
    }
    assert_eq!(
        optimized.settlement_cash,
        Some(
            optimized
                .selected_unwinds
                .iter()
                .map(|u| u.settlement_cash)
                .sum()
        )
    );
    assert_eq!(optimized.execution_cost, Some(reference.2 * 0.0001));
    assert_eq!(optimized.work.new_outer_paths, 0);
    assert_eq!(optimized.work.incumbent_queries, 0);
    assert_eq!(optimized.work.bumped_full_evaluations, 0);
    optimized.validate().unwrap();
    let raw = evaluate_convertible_credit_stress_attribution(&cache, &[]).unwrap();
    assert!(
        raw.scenarios[2].baseline_profiles[0].expected_receive_threshold[1]
            < raw.scenarios[0].baseline_profiles[0].expected_receive_threshold[1]
    );
    eprintln!(
        "159 paths={paths}, incumbents/set={count}, K=3, two equities (one selected per set), 8 masks, {} complete lots; preparation {prep:?}; cubic/mixed+quadratic maps, responsive root ASCOT cash, notice/MTA, paired full-vector parity",
        choices.pow(3)
    );
    let mut row = crate::harness::run_comparison_ordered(
        id,
        desc,
        timing,
        tol,
        reversed,
        || {
            let r = brute();
            let x = r.1;
            black_box(r);
            x
        },
        || {
            let r = solve_convertible_portfolio_compression_and_unwind(&cache, &request).unwrap();
            let x = r.objective.unwrap();
            black_box(r);
            x
        },
    );
    row.category = "8".into();
    patch_row_parity(&mut row, full_vector_difference);
    eprintln!(
        "159 matched warm speedup {:.3}x; baseline {:.0} ns, optimized {:.0} ns",
        row.speedup, row.baseline_median_ns, row.sota_median_ns
    );
    row
}
