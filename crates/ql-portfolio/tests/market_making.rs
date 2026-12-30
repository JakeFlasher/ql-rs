use ql_ad::{Dual2, Real};
use ql_portfolio::{
    AvellanedaStoikovMmSpec, CarteaJaimungalLobMarketMakingSpec,
    CarteaJaimungalPenalvaLobFillHjbSpec, GlftSpectralSpec, GueantLehalleMarketMakingSpec,
    GueantLehalleTapiaMarketMakingSpec, evaluate_cartea_jaimungal_lob_market_making as quotes,
    evaluate_gueant_lehalle_tapia_inventory_market_making_quotes as asymptotic,
    solve_avellaneda_stoikov_market_making as avellaneda,
    solve_cartea_jaimungal_penalva_lob_fill_hjb as liquidation,
    solve_glft_spectral_market_making as spectral,
    solve_gueant_lehalle_bounded_market_making as bounded,
};

fn close(value: f64, expected: f64, tol: f64) {
    assert!(
        (value - expected).abs() <= tol * (1. + expected.abs()),
        "{value} vs {expected}"
    );
}

#[test]
fn spread_capture_is_cash_earned_on_fills_at_the_quoted_offsets() {
    let mut s = AvellanedaStoikovMmSpec {
        mid_price: 100.,
        initial_inventory: 2.,
        horizon: 0.75,
        num_steps: 1,
        volatility: 0.7,
        risk_aversion: 0.4,
        order_book_kappa: 1.2,
        base_arrival_intensity: 0.,
        alpha_drift: 0.05,
    };
    let empty = avellaneda(&s);
    assert_eq!(empty.expected_spread_capture_pnl, 0.);
    assert_eq!(empty.expected_inventory_trajectory, [2., 2.]);
    s.base_arrival_intensity = 4.;
    let r = avellaneda(&s);
    let bid = s.mid_price - r.optimal_bid_quote;
    let ask = r.optimal_ask_quote - s.mid_price;
    let fill_cash = bid * r.bid_fill_intensity + ask * r.ask_fill_intensity;
    close(r.expected_spread_capture_pnl, s.horizon * fill_cash, 1e-13);
    s.horizon = 0.;
    assert_eq!(avellaneda(&s).expected_spread_capture_pnl, 0.);
}

#[test]
fn quadratic_maker_solves_the_inventory_bellman_coefficient() {
    type D = Dual2<1>;
    let c = D::from_value;
    for (running, terminal, arrival) in [(0.02, 0.08, 12.), (0., 0.05, 2.), (0.03, 0., 0.)] {
        for t in [0., 0.1, 1., 50.] {
            let r = quotes(&CarteaJaimungalLobMarketMakingSpec {
                mid_price: c(100.),
                current_inventory_q: c(2.),
                running_inventory_penalty_phi: c(running),
                terminal_inventory_penalty_alpha: c(terminal),
                risk_aversion_gamma: c(0.5),
                asset_volatility: c(0.4),
                order_arrival_baseline_a: c(arrival),
                lob_depth_decay_kappa: c(1.5),
                remaining_horizon_tau: D::variable(t, 0),
            });
            let theta = r.riccati_inventory_coeff_theta;
            let loss = running + 0.04;
            let feedback = 6. * arrival / std::f64::consts::E;
            if t == 0. {
                close(theta.val, terminal, 1e-14);
            }
            close(theta.d1[0], loss - feedback * theta.val.powi(2), 1e-13);
            close(
                theta.d2[0][0],
                -2. * feedback * theta.val * theta.d1[0],
                1e-13,
            );
            if arrival == 0. {
                close(theta.val, terminal + t * loss, 1e-14);
            }
        }
    }
}

#[test]
fn glft_continuum_quotes_have_cash_units_and_both_horizon_limits() {
    let quote = |unit: f64, t| {
        asymptotic(&GueantLehalleTapiaMarketMakingSpec {
            current_inventory_q: 2.,
            mid_price_volatility_sigma: 0.7 * unit,
            risk_aversion_gamma: 0.25 / unit,
            order_intensity_decay_kappa: 1.5 / unit,
            baseline_arrival_intensity_a: 4.,
            remaining_horizon_tau: t,
        })
    };
    let base = (0.25_f64 / 1.5).ln_1p() / 0.25;
    let eta = 4. * (1. + 0.25_f64 / 1.5).powi(-7);
    let risk = 0.25 * 0.7 * 0.7;
    let stationary = (risk / (3. * eta)).sqrt();
    for t in [0., 1e-7, 0.5, 100.] {
        let r = quote(1., t);
        let cents = quote(100., t);
        close(
            cents.optimal_bid_half_spread / 100.,
            r.optimal_bid_half_spread,
            1e-13,
        );
        close(
            cents.expected_instantaneous_spread_capture / 100.,
            r.expected_instantaneous_spread_capture,
            1e-13,
        );
        if t != 0.5 {
            let step = if t < 1. { risk * t } else { stationary };
            close(r.optimal_bid_half_spread, base + 2.5 * step, 1e-13);
            close(r.optimal_ask_half_spread, base - 1.5 * step, 1e-13);
        }
    }
    type D = Dual2<1>;
    let c = D::from_value;
    let d = asymptotic(&GueantLehalleTapiaMarketMakingSpec {
        current_inventory_q: c(2.),
        mid_price_volatility_sigma: c(0.7),
        risk_aversion_gamma: D::variable(0., 0),
        order_intensity_decay_kappa: c(1.5),
        baseline_arrival_intensity_a: c(4.),
        remaining_horizon_tau: c(2.),
    })
    .optimal_bid_half_spread;
    let curvature = -4. * 1.5 * (4. / std::f64::consts::E) * 0.7_f64.powi(4) * 8. / 3.;
    close(d.d1[0], -0.5 / 1.5_f64.powi(2) + 2.5 * 0.49 * 2., 1e-13);
    close(
        d.d2[0][0],
        2. / (3. * 1.5_f64.powi(3)) + 2.5 * curvature,
        1e-13,
    );
}

#[test]
fn bounded_maker_pays_adverse_selection_on_every_fill() {
    let mut s = maker();
    s.max_inventory_q = 1;
    s.adverse_selection_zeta = 0.1;
    let r = bounded(&s);
    let u = 1.5 * (-1.15_f64).exp();
    close(
        r.value_function_theta_grid[1],
        (2. * u).ln_1p() / 1.5,
        1e-14,
    );
    close(
        r.current_optimal_bid_offset,
        0.1 + (1. + (2. * u).ln_1p() - u.ln_1p()) / 1.5,
        1e-14,
    );
    s.risk_aversion_gamma = 0.25;
    let eta = 3. * (1. + 0.25_f64 / 1.5).powi(-7) * (-0.15_f64).exp();
    let base = (0.25_f64 / 1.5).ln_1p() / 0.25;
    close(
        bounded(&s).asymptotic_stationary_spread,
        2. * (base + 0.1) + (0.01 / (3. * eta)).sqrt(),
        1e-14,
    );
    s.base_intensity_a = 0.;
    assert_eq!(bounded(&s).asymptotic_stationary_spread, f64::INFINITY);
}

#[test]
fn positive_inventory_skews_both_quotes_down() {
    for q in [-3., 0., 3.] {
        let s = CarteaJaimungalLobMarketMakingSpec {
            mid_price: 100.,
            current_inventory_q: q,
            running_inventory_penalty_phi: 0.02,
            terminal_inventory_penalty_alpha: 0.05,
            risk_aversion_gamma: 0.1,
            asset_volatility: 0.2,
            order_arrival_baseline_a: 12.,
            lob_depth_decay_kappa: 1.5,
            remaining_horizon_tau: 0.5,
        };
        let r = quotes(&s);
        close(
            r.reservation_mid_price,
            100. + r.inventory_quote_skew,
            1e-14,
        );
        close(
            r.reservation_mid_price,
            (r.optimal_ask_quote + r.optimal_bid_quote) / 2.,
            1e-14,
        );
        close(
            r.total_quoted_spread,
            2. * (1. / 1.5 + r.riccati_inventory_coeff_theta),
            1e-14,
        );
        assert!(q * r.inventory_quote_skew <= 0.);
        close(
            r.optimal_bid_depth_delta_minus,
            1. / 1.5 + (2. * q + 1.) * r.riccati_inventory_coeff_theta,
            1e-14,
        );
    }
}

fn maker() -> GueantLehalleMarketMakingSpec {
    GueantLehalleMarketMakingSpec {
        max_inventory_q: 2,
        current_inventory_q: 0,
        horizon: 0.5,
        num_time_steps: 1,
        volatility: 0.2,
        risk_aversion_gamma: 0.,
        intensity_decay_k: 1.5,
        base_intensity_a: 3.,
        terminal_inventory_penalty: 0.,
        adverse_selection_zeta: 0.,
    }
}

#[test]
fn risk_neutral_quotes_have_finite_markup_and_arrivals() {
    let mut s = maker();
    s.max_inventory_q = 1;
    let r = bounded(&s);
    let u = 1.5 / std::f64::consts::E;
    close(
        r.value_function_theta_grid[1],
        (2. * u).ln_1p() / 1.5,
        1e-13,
    );
    close(
        r.current_optimal_ask_offset,
        (1. + (2. * u).ln_1p() - u.ln_1p()) / 1.5,
        1e-13,
    );
    close(r.asymptotic_stationary_spread, 2. / 1.5, 1e-13);
    let a = asymptotic(&GueantLehalleTapiaMarketMakingSpec {
        current_inventory_q: 1.,
        mid_price_volatility_sigma: 0.2,
        risk_aversion_gamma: 0.,
        order_intensity_decay_kappa: 1.5,
        baseline_arrival_intensity_a: 3.,
        remaining_horizon_tau: 0.5,
    });
    close(a.optimal_bid_half_spread, 1. / 1.5, 1e-13);
    close(
        a.expected_instantaneous_spread_capture,
        4. / std::f64::consts::E,
        1e-13,
    );
}

#[test]
fn small_positive_glft_risk_keeps_second_derivative_of_terminal_markup() {
    type D = Dual2<1>;
    let r = spectral(&GlftSpectralSpec {
        max_inventory_q: 1,
        risk_aversion_gamma: D::variable(1e-9, 0),
        volatility_sigma: D::from_value(0.1),
        arrival_baseline_a: D::one(),
        fill_decay_k: D::from_value(2.),
        horizon: D::from_value(1e-15),
    })
    .unwrap();
    // In the terminal limit log1p(gamma/k)/gamma = 1/k - gamma/(2 k²) + gamma²/(3 k³) + ...
    let d = r.bid_half_spreads[1];
    close(d.d1[0], -1. / 8., 1e-8);
    close(d.d2[0][0], 1. / 12., 1e-8);
}

#[test]
fn bounded_quotes_keep_terminal_penalties_and_satisfy_both_logistic_first_order_conditions() {
    let mut s = maker();
    s.horizon = 0.;
    s.terminal_inventory_penalty = 1000.;
    let r = bounded(&s);
    assert_eq!(
        r.value_function_theta_grid,
        [-4000., -1000., 0., -1000., -4000.]
    );
    s.horizon = 1.;
    s.current_inventory_q = 2;
    s.risk_aversion_gamma = 1.;
    s.volatility = 50.;
    s.terminal_inventory_penalty = 0.;
    let r = bounded(&s);
    for (markup, p) in [
        (r.logistic_rfq_optimal_ask_markup, -3750.),
        (r.logistic_rfq_optimal_bid_markup, 6250.),
    ] {
        let z = 1.5 * markup;
        close(z - 1.5 * p - 1., (1. - z).exp(), 2e-12);
    }
}

fn book(q: usize) -> CarteaJaimungalPenalvaLobFillHjbSpec {
    CarteaJaimungalPenalvaLobFillHjbSpec {
        initial_inventory: q,
        horizon_seconds: 2.,
        base_arrival_rate_lambda: 2.,
        fill_decay_kappa: 1.,
        running_inventory_penalty_phi: 0.,
        terminal_liquidation_penalty_alpha: 0.,
        ofi_short_term_drift: 0.,
        adverse_selection_cost: 0.,
    }
}

#[test]
fn one_lot_fills_follow_the_truncated_exponential_series() {
    for q in [1, 4, 10] {
        let s = book(q);
        let r = liquidation(&s);
        let z = s.horizon_seconds * s.base_arrival_rate_lambda / std::f64::consts::E;
        let mut term = 1.;
        let mut sum = 1.;
        let mut expected = q as f64;
        for i in 1..=q {
            term *= z / i as f64;
            sum += term;
            expected += (q - i) as f64 * term;
        }
        close(r.expected_terminal_inventory, expected / sum, 2e-9);
        close(r.hjb_value_functions_by_q[q], sum.ln(), 2e-9);
        close(r.limit_vs_market_order_pickup, sum.ln(), 2e-9);
        assert_eq!(r.optimal_fill_intensities_by_q[0], 0.);
    }
}

#[test]
fn depth_floor_is_in_the_bellman_equation_and_the_inventory_law() {
    let mut s = book(1);
    s.terminal_liquidation_penalty_alpha = 4.;
    s.horizon_seconds = 0.;
    let at_expiry = liquidation(&s);
    assert_eq!(at_expiry.expected_terminal_inventory, 1.);
    assert_eq!(at_expiry.hjb_value_functions_by_q[1], -4.);
    assert_eq!(at_expiry.limit_vs_market_order_pickup, 0.);
    s.horizon_seconds = 0.1;
    let r = liquidation(&s);
    let rate = 2. * (-0.0001_f64).exp();
    let missed = (-s.horizon_seconds * rate).exp();
    assert_eq!(r.optimal_limit_depths_by_q[1], 0.0001);
    close(r.optimal_fill_intensities_by_q[1], rate, 1e-13);
    close(
        r.hjb_value_functions_by_q[1],
        -4. * missed + 0.0001 * (1. - missed),
        2e-9,
    );
    close(r.expected_terminal_inventory, missed, 2e-9);
}

#[test]
fn fast_arrivals_preserve_the_value_and_probability_jets() {
    type D = Dual2<1>;
    let rate = 1e4;
    let s = CarteaJaimungalPenalvaLobFillHjbSpec {
        initial_inventory: 1,
        horizon_seconds: D::one(),
        base_arrival_rate_lambda: D::variable(rate, 0),
        fill_decay_kappa: D::from_value(100.),
        running_inventory_penalty_phi: D::zero(),
        terminal_liquidation_penalty_alpha: D::zero(),
        ofi_short_term_drift: D::zero(),
        adverse_selection_cost: D::zero(),
    };
    let r = liquidation(&s);
    let z = rate / std::f64::consts::E;
    let q = r.expected_terminal_inventory;
    close(q.val * (1. + z), 1., 1e-8);
    close(q.d1[0] * rate * (1. + z), -z / (1. + z), 1e-8);
    close(
        q.d2[0][0] * rate * rate * (1. + z),
        2. * (z / (1. + z)).powi(2),
        1e-8,
    );
}

fn crossing<T: Real>(rate: T, penalty: T) -> T {
    liquidation(&CarteaJaimungalPenalvaLobFillHjbSpec {
        initial_inventory: 1,
        horizon_seconds: T::from_f64(2.),
        base_arrival_rate_lambda: rate,
        fill_decay_kappa: T::one(),
        running_inventory_penalty_phi: T::zero(),
        terminal_liquidation_penalty_alpha: penalty,
        ofi_short_term_drift: T::zero(),
        adverse_selection_cost: T::zero(),
    })
    .expected_terminal_inventory
}

#[test]
fn the_moving_depth_boundary_contributes_to_remaining_inventory_curvature() {
    use ql_ad::{Dual, TapeScope, TapeVar};
    let rate = Dual2::<2>::variable(1.5, 0);
    let penalty = Dual2::<2>::variable(2., 1);
    // One unit first quotes at the minimum, then reaches the unconstrained
    // policy when lambda_at_floor * elapsed = ln(penalty + floor).
    let adjusted = penalty + 0.0001;
    let exposure = rate * (2. * (-0.0001_f64).exp());
    let expected = Dual2::<2>::one() / adjusted / (exposure + 1. - adjusted.ln());
    let first = crossing(Dual::<2>::variable(1.5, 0), Dual::variable(2., 1));
    let r = crossing(rate, penalty);
    close(r.val, expected.val, 2e-9);
    for i in 0..2 {
        close(r.d1[i], expected.d1[i], 3e-7);
        close(first.d[i], r.d1[i], 1e-10);
        for j in 0..2 {
            close(r.d2[i][j], expected.d2[i][j], 3e-7);
        }
    }

    let guard = TapeScope::guard_with_hessian();
    let (a, b) = TapeScope::with_active(|t| (t.input(1.5), t.input(2.)));
    let out: TapeVar = crossing(a, b);
    let tape = guard.stop().unwrap();
    assert!(tape.len() < 100, "RK stages leaked onto the caller's tape");
    let (_, gradient, hessian) = tape.value_grad_and_hessian(&out, &[a, b]);
    for i in 0..2 {
        close(gradient[i], r.d1[i], 1e-10);
        for j in 0..2 {
            close(hessian[i][j], r.d2[i][j], 1e-10);
        }
    }
}

#[test]
fn two_switches_near_one_turning_point_are_both_resolved() {
    type D = Dual2<1>;
    let r = liquidation(&CarteaJaimungalPenalvaLobFillHjbSpec {
        initial_inventory: 2,
        horizon_seconds: D::one(),
        base_arrival_rate_lambda: D::one(),
        fill_decay_kappa: D::one(),
        running_inventory_penalty_phi: D::from_value(0.18),
        terminal_liquidation_penalty_alpha: D::variable(0.33277739, 0),
        ofi_short_term_drift: D::from_value(0.03),
        adverse_selection_cost: D::zero(),
    });
    // The q=2 constraint binds only from ~0.1262 to ~0.1376. Independent
    // 35-digit reference uses the triangular exponential off the bound and
    // a scalar linear ODE on it, then differences in the terminal penalty.
    let inventory = r.expected_terminal_inventory;
    close(inventory.val, 1.2302168516675102, 1e-10);
    close(inventory.d1[0], -1.023_219_472_085_629, 1e-8);
    close(inventory.d2[0][0], 6083.885369570641, 1e-7);
}

#[test]
fn the_sniping_window_determines_the_batch_auction_spread() {
    use ql_portfolio::{
        BudishCramtonShimFrequentBatchAuctionSpec,
        evaluate_budish_cramton_shim_frequent_batch_auction_sniping as auction,
    };
    for latency in [0., 1e-10, 0.98, 1.] {
        let r = auction(&BudishCramtonShimFrequentBatchAuctionSpec {
            fundamental_jump_intensity_lambda_j: 2.,
            investor_arrival_intensity_lambda_i: 5.,
            mean_jump_size_sigma_j: 2.,
            competing_hft_count_n: 2.,
            speed_technology_cost_c_speed: 0.2,
            reaction_latency_delta: latency,
            batch_auction_interval_tau: 1.,
        });
        close(r.batch_auction_unsniped_fraction, 1. - latency, 1e-14);
        close(r.continuous_lob_equilibrium_spread, 4.4 / 6., 1e-14);
        close(
            r.frequent_batch_auction_spread,
            4.4 * latency / (5. + latency),
            1e-14,
        );
        close(
            r.sniping_latency_tax_elimination_gain,
            22. * (1. - latency) / (6. * (5. + latency)),
            1e-14,
        );
    }
}

#[test]
fn speed_tax_induces_the_planner_fraction_and_its_sensitivities() {
    use ql_portfolio::{
        BiaisFoucaultMoinasFastTradingSpec,
        evaluate_biais_foucault_moinas_equilibrium_fast_trading as trading,
    };
    type D = Dual2<1>;
    let c = D::from_value;
    for rent in [0., 0.4, 2.] {
        let a = D::variable(rent, 0);
        let s = BiaisFoucaultMoinasFastTradingSpec {
            fast_search_gains_from_trade_g: c(0.6),
            adverse_selection_rent_a: a,
            fast_trading_technology_cost_c: c(0.2),
            institutional_type_dispersion_sigma: c(0.3),
            illiquidity_deadweight_multiplier_lambda: c(1.5),
        };
        let r = trading(&s);
        let planned = r.socially_optimal_fast_fraction_alpha_opt;
        let tax = r.pigouvian_fast_trading_tax;
        let taxed = trading(&BiaisFoucaultMoinasFastTradingSpec {
            fast_trading_technology_cost_c: s.fast_trading_technology_cost_c + tax,
            ..s
        });
        let induced = taxed.laissez_faire_fast_fraction_alpha_eq;
        close(tax.val, rent * (1. + 1.5 * planned.val), 1e-14);
        close(induced.val, planned.val, 1e-13);
        close(induced.d1[0], planned.d1[0], 1e-12);
        close(induced.d2[0][0], planned.d2[0][0], 1e-11);
    }
}
#[test]
fn maker_quotes_depend_on_elapsed_activity_not_clock_units() {
    for rate in [1., 1e-200, 1e200] {
        let c = Dual2::<1>::from_value;
        let theta = quotes(&CarteaJaimungalLobMarketMakingSpec {
            mid_price: c(100.),
            current_inventory_q: c(0.),
            running_inventory_penalty_phi: c(rate),
            terminal_inventory_penalty_alpha: c(0.),
            risk_aversion_gamma: c(0.),
            asset_volatility: c(1.),
            order_arrival_baseline_a: c(rate * (std::f64::consts::E / 4.)),
            lob_depth_decay_kappa: c(1.),
            remaining_horizon_tau: Dual2::variable(1., 0) / rate,
        })
        .riccati_inventory_coeff_theta;
        // R' = 1 - R² on the activity clock, with R(0) = 0.
        let r = 1_f64.tanh();
        close(theta.val, r, 1e-13);
        close(theta.d1[0], 1. - r * r, 1e-13);
        close(theta.d2[0][0], -2. * r * (1. - r * r), 1e-13);
        let gl = asymptotic(&GueantLehalleTapiaMarketMakingSpec {
            current_inventory_q: 1.,
            mid_price_volatility_sigma: rate.sqrt(),
            risk_aversion_gamma: 1.,
            order_intensity_decay_kappa: 1.,
            baseline_arrival_intensity_a: 2. * rate,
            remaining_horizon_tau: 1. / rate,
        });
        close(gl.inventory_quote_skew, 2. * r, 1e-13);
    }
}

#[test]
fn available_depth_and_toxicity_respect_small_reported_inputs() {
    use ql_portfolio::{
        OHaraHighFrequencyToxicitySpec,
        evaluate_ohara_high_frequency_quote_to_trade_toxicity as toxicity,
    };
    let scenario = |volume_clock_imbalance| {
        toxicity(&OHaraHighFrequencyToxicitySpec {
            quote_to_trade_ratio: 2.,
            sub_millisecond_cancel_fraction: 0.2,
            volume_clock_imbalance,
            cross_venue_latency_dispersion_us: 0.25,
            displayed_top_depth_lots: 0.02,
        })
    };
    let r = scenario(0.0001);
    close(
        r.accessible_non_phantom_depth_lots,
        0.02 * (1. - r.phantom_liquidity_fade_fraction),
        1e-14,
    );
    close(
        r.strategic_latency_toxicity_bps,
        scenario(0.01).strategic_latency_toxicity_bps / 100.,
        1e-14,
    );
}

#[test]
fn trading_side_reversal_changes_signed_prices_but_preserves_cash() {
    use ql_portfolio::{
        BrogaardHendershottRiordanHftDiscoveryConfig,
        evaluate_brogaard_hendershott_riordan_hft_price_discovery as discovery,
    };
    let scenario = |sign| {
        discovery(&BrogaardHendershottRiordanHftDiscoveryConfig {
            hft_aggressive_order_imbalance: 0.5 * sign,
            hft_passive_limit_imbalance: 0.4 * sign,
            permanent_information_beta_bps: 1.,
            transitory_pricing_error_bps: 0.3 * sign,
            adverse_selection_passive_cost_bps: 0.2,
        })
    };
    let (a, b) = (scenario(1.), scenario(-1.));
    close(
        a.permanent_efficient_price_innovation_bps,
        -b.permanent_efficient_price_innovation_bps,
        1e-14,
    );
    close(
        a.transitory_noise_dampening_bps,
        -b.transitory_noise_dampening_bps,
        1e-14,
    );
    close(
        a.net_hft_trading_revenue_bps,
        b.net_hft_trading_revenue_bps,
        1e-14,
    );
    close(a.information_share_ratio, b.information_share_ratio, 1e-14);
}

#[test]
fn algorithmic_spreads_start_from_the_supplied_pre_autoquote_cost() {
    use ql_portfolio::{
        HendershottJonesMenkveldAlgoLiquidityConfig,
        evaluate_hendershott_jones_menkveld_algo_liquidity_spread as spreads,
    };
    let scenario = |intensity, unit| {
        spreads(&HendershottJonesMenkveldAlgoLiquidityConfig {
            algorithmic_message_intensity: intensity,
            baseline_effective_spread_bps: 9.4 * unit,
            baseline_adverse_selection_bps: 5.6 * unit,
            algo_quote_defense_efficiency: 0.72,
            inventory_holding_cost_bps: 1.85 * unit,
        })
    };
    let base = scenario(0., 1.);
    close(base.effective_half_spread_bps, 9.4, 1e-14);
    close(base.adverse_selection_price_impact_bps, 5.6, 1e-14);
    for (i, at) in [0.5, 1., 2., 4.].into_iter().enumerate() {
        let r = scenario(at, 1e-6);
        close(
            r.effective_half_spread_bps / 1e-6,
            base.at_intensity_effective_spreads_bps[i],
            1e-13,
        );
        close(
            r.adverse_selection_price_impact_bps + r.dealer_realized_spread_bps,
            r.effective_half_spread_bps,
            1e-14,
        );
    }
}

#[test]
fn fleeting_order_competing_rates_preserve_their_shares() {
    use ql_portfolio::{
        HasbrouckSaarFleetingOrdersSpec,
        evaluate_hasbrouck_saar_fleeting_orders_low_latency_liquidity as search,
    };
    let f = search(&HasbrouckSaarFleetingOrdersSpec {
        fleeting_cancellation_rate: 1e308,
        hidden_liquidity_discovery_rate: 1e308,
        displayed_half_spread_bps: 1.,
        search_urgency_cost: 1.,
    });
    assert_eq!(f.fleeting_order_share, 0.5);
    assert_eq!(f.hidden_liquidity_fill_probability, 0.5);
    assert_eq!(f.cancel_to_fill_ratio, 1.);
}
#[test]
fn oversized_quoting_grids_leave_no_partial_policy() {
    let a = avellaneda(&AvellanedaStoikovMmSpec {
        mid_price: 100.,
        initial_inventory: 2.,
        horizon: 1.,
        num_steps: usize::MAX / 2,
        volatility: 0.7,
        risk_aversion: 0.4,
        order_book_kappa: 1.2,
        base_arrival_intensity: 4.,
        alpha_drift: 0.05,
    });
    assert!(a.expected_inventory_trajectory.is_empty());
    assert!(a.expected_spread_capture_pnl.is_nan());
    let mut m = maker();
    m.max_inventory_q = usize::MAX;
    let g = bounded(&m);
    assert!(g.value_function_theta_grid.is_empty() && g.current_optimal_bid_offset.is_nan());
    let c = liquidation(&book(usize::MAX));
    assert!(c.hjb_value_functions_by_q.is_empty() && c.expected_terminal_inventory.is_nan());
}

#[test]
fn failed_fill_hjb_cannot_publish_floor_quotes_or_leak_active_tape() {
    use ql_ad::{TapeScope, TapeVar};
    let _guard = TapeScope::guard();
    let c = TapeVar::<f64>::from_f64;
    let lambda = TapeScope::with_active(|t| t.input(2.));
    let before = TapeScope::with_active(|t| (t.tape_id, t.len(), t.mark()));
    let out = liquidation(&CarteaJaimungalPenalvaLobFillHjbSpec {
        initial_inventory: 2,
        horizon_seconds: c(2.),
        base_arrival_rate_lambda: lambda,
        fill_decay_kappa: c(1.),
        running_inventory_penalty_phi: c(f64::NAN),
        terminal_liquidation_penalty_alpha: c(0.),
        ofi_short_term_drift: c(0.),
        adverse_selection_cost: c(0.),
    });
    assert!(out.expected_terminal_inventory.val().is_nan());
    assert!(out.optimal_limit_depths_by_q[1].val().is_nan());
    assert!(out.optimal_fill_intensities_by_q[2].val().is_nan());
    assert_eq!(
        before,
        TapeScope::with_active(|t| (t.tape_id, t.len(), t.mark()))
    );
}

#[test]
fn logarithmic_quote_premium_can_survive_an_overflowing_dimensionless_ratio() {
    let (gamma, k) = (1e200_f64, 1e-200_f64);
    let half = (gamma.ln() - k.ln()) / gamma;
    let a = avellaneda(&AvellanedaStoikovMmSpec {
        mid_price: 1.,
        initial_inventory: 0.,
        horizon: 1.,
        num_steps: 1,
        volatility: 0.,
        risk_aversion: gamma,
        order_book_kappa: k,
        base_arrival_intensity: 1.,
        alpha_drift: 0.,
    });
    let gl = asymptotic(&GueantLehalleTapiaMarketMakingSpec {
        current_inventory_q: 0.,
        mid_price_volatility_sigma: 0.,
        risk_aversion_gamma: gamma,
        order_intensity_decay_kappa: k,
        baseline_arrival_intensity_a: 1.,
        remaining_horizon_tau: 1.,
    });
    close(a.optimal_bid_ask_spread / half, 2., 1e-14);
    close(gl.optimal_bid_half_spread / half, 1., 1e-14);
}

#[test]
fn buying_above_the_efficient_price_loses_on_the_transitory_component() {
    use ql_portfolio::{
        BrogaardHendershottRiordanHftDiscoveryConfig,
        evaluate_brogaard_hendershott_riordan_hft_price_discovery as discovery,
    };
    let flow = |aggressive, passive, error| {
        discovery(&BrogaardHendershottRiordanHftDiscoveryConfig {
            hft_aggressive_order_imbalance: aggressive,
            hft_passive_limit_imbalance: passive,
            permanent_information_beta_bps: 1.,
            transitory_pricing_error_bps: error,
            adverse_selection_passive_cost_bps: 0.2,
        })
    };
    for (a, p) in [(1., 0.), (0., 1.)] {
        let buy = flow(a, p, 4.);
        let sell = flow(-a, -p, 4.);
        let neutral = flow(a, p, 0.).net_hft_trading_revenue_bps;
        assert!(
            buy.net_hft_trading_revenue_bps < neutral && neutral < sell.net_hft_trading_revenue_bps
        );
        close(
            buy.net_hft_trading_revenue_bps + sell.net_hft_trading_revenue_bps,
            2. * neutral,
            1e-14,
        );
        assert!(
            buy.transitory_noise_dampening_bps < 0. && sell.transitory_noise_dampening_bps > 0.
        );
    }
    assert_eq!(flow(1e200, 0., 4.).information_share_ratio, 1.);
}
