use ql_ad::{Dual2, Real, TapeScope};
use ql_commodities::*;

type D = Dual2<1>;

fn close(value: f64, expected: f64) {
    assert!(
        (value - expected).abs() <= 2e-11 * (1. + expected.abs()),
        "{value} vs {expected}"
    );
}

fn mine<T: Real>(price: T, volatility: T, closure: T) -> BrennanSchwartzMineHysteresisAnalytics<T> {
    evaluate_brennan_schwartz_natural_resource_mine_hysteresis_option(
        &BrennanSchwartzMineHysteresisSpec {
            commodity_spot_price_p0: price,
            variable_extraction_cost_c: T::from_f64(2.4),
            reopening_investment_cost_i: T::from_f64(8.5),
            suspension_closure_cost_k: closure,
            convenience_yield_delta: T::from_f64(0.045),
            risk_free_rate_r: T::from_f64(0.04),
            commodity_volatility_sigma: volatility,
        },
    )
}

#[test]
fn perpetual_mine_matches_both_switches_and_the_value_of_immediate_closure() {
    // Independent high-precision solution of value matching and smooth
    // pasting at both switches. The suspension boundary is 1.439708162750114.
    for (p, value) in [
        (0.1, -1.7510329256821027),
        (1., 1.317850727956278),
        (2., 10.41736179571309),
        (4.1, 47.32933493400677),
        (10., 171.25831987834525),
    ] {
        let r = mine(D::variable(p, 0), D::from_value(0.26), D::from_value(1.8));
        close(r.hysteresis_opening_trigger_ph.val, 4.940753212659817);
        let v = r.operating_mine_total_value;
        close(v.val, value);
        assert!(v.val >= -1.8 && v.val <= p / 0.045);
        assert!((0. ..=1. / 0.045).contains(&v.d1[0]));
        if p == 4.1 {
            close(v.d1[0], 19.627218720833663);
            close(v.d2[0][0], 1.048142274317839);
        }
    }
    // Closing for more than all remaining costs is never optimal.
    let never = mine(4.1, 0.26, 100.);
    close(never.operating_mine_total_value, 4.1 / 0.045 - 2.4 / 0.04);
}

#[test]
fn perpetual_mine_matches_dixit_entry_with_costless_exit() {
    // Dixit (1989), pp. 630–634. With zero drift the published opening
    // and suspension prices round to 1.4667 and 0.7657. Solve both
    // matching conditions at full precision before evaluating at spot 1.
    let report = evaluate_brennan_schwartz_natural_resource_mine_hysteresis_option(
        &BrennanSchwartzMineHysteresisSpec {
            commodity_spot_price_p0: 1.,
            variable_extraction_cost_c: 1.,
            reopening_investment_cost_i: 4.,
            suspension_closure_cost_k: 0.,
            convenience_yield_delta: 0.025,
            risk_free_rate_r: 0.025,
            commodity_volatility_sigma: 0.1,
        },
    );
    close(report.hysteresis_opening_trigger_ph, 1.46667890574302);
    close(report.operating_mine_total_value, 7.682049924538437);
}

#[test]
fn perpetual_mine_differentiates_the_switching_boundaries() {
    let c = D::from_value;
    let v = mine(c(4.1), D::variable(0.26, 0), c(1.8)).operating_mine_total_value;
    close(v.d1[0], 78.88816536601625);
    close(v.d2[0][0], -74.60302165514775);
    let _guard = TapeScope::guard();
    let (price, sigma, closure) =
        TapeScope::with_active(|t| (t.input(4.1), t.input(0.26), t.input(1.8)));
    let g = TapeScope::gradient_from(mine(price, sigma, closure).operating_mine_total_value);
    close(g.gradient(sigma), v.d1[0]);
    close(g.gradient(closure), -0.5287682564524888);
}

#[test]
fn perpetual_mine_preserves_small_variance_and_the_deterministic_limit() {
    let deterministic = mine(4.1, 0., 1.8);
    let tiny = mine(4.1, 1e-10, 1.8);
    // At negative price drift the deterministic stopping price is c - r K.
    let low: f64 = 2.4 - 0.04 * 1.8;
    let put = 2.4 / 0.04 - 1.8 - low / 0.045;
    for r in [tiny, deterministic] {
        close(r.suspension_fundamental_exponent_beta2, -8.);
        close(
            r.operating_mine_total_value,
            4.1 / 0.045 - 2.4 / 0.04 + put * (low / 4.1).powi(8),
        );
    }
}

#[test]
fn perpetual_mine_preserves_small_discount_rates_and_switching_costs() {
    // Both triggers coalesce at unit extraction cost as fees vanish.
    let c = D::from_value;
    for (r, yield_rate, fees, vol, trigger, value) in [
        (1e-20, 0.04, 1., 0.26, 5.180739276915892, 33.51462909274336),
        (
            0.04,
            0.045,
            1e-24,
            0.26,
            2.400000014435192,
            49.80960773271332,
        ),
        (0.04, 0.045, 1e-40, 0.26, 2.4, 49.80960773271332),
        (0.04, 0.045, 0., 0.26, 2.4, 49.80960773271332),
        (0.04, 0.045, 1., 0., 3.048876906306, 31.18097832566565),
    ] {
        let report = evaluate_brennan_schwartz_natural_resource_mine_hysteresis_option(
            &BrennanSchwartzMineHysteresisSpec {
                commodity_spot_price_p0: c(4.1),
                variable_extraction_cost_c: c(2.4),
                reopening_investment_cost_i: c(8.5 * fees),
                suspension_closure_cost_k: c(1.8 * fees),
                convenience_yield_delta: c(yield_rate),
                risk_free_rate_r: D::variable(r, 0),
                commodity_volatility_sigma: c(vol),
            },
        );
        let h = report.hysteresis_opening_trigger_ph;
        let v = report.operating_mine_total_value;
        close(h.val, trigger);
        close(v.val, value);
        if r == 1e-20 {
            close(h.d1[0], -8.947464825490982);
            close(h.d2[0][0], 56.24952553185029);
            close(v.d1[0], 582.4077835374972);
            close(v.d2[0][0], 4475.635639833339);
        }
        if vol == 0. {
            close(v.d1[0], 1412.6158058422115);
            close(v.d2[0][0], 2875.972841534693);
        }
    }
}

#[test]
fn extraction_value_matches_the_active_production_trigger() {
    let c = D::from_value;
    for price in [65., 65.5, 78.] {
        let r = evaluate_litzenberger_rabinowitz_extraction_option_backwardation(
            &LitzenbergerRabinowitzExtractionOptionSpec {
                spot_price: c(price),
                marginal_extraction_cost: c(65.),
                risk_free_rate: c(0.05),
                spot_volatility: D::variable(0.32, 0),
                maturity_years: c(0.5),
            },
        );
        let y = r.equilibrium_backwardation_rate;
        if price == 65. {
            assert!(y.val.is_nan());
            continue;
        }
        let beta = price / (price - 65.);
        close(
            0.5 * 0.32_f64.powi(2) * beta * (beta - 1.) + (0.05 - y.val) * beta,
            0.05,
        );
        close(y.d1[0], r.volatility_backwardation_sensitivity.val);
        close(r.reserve_waiting_option_value.val, price - 65.);
    }
}

#[test]
fn short_futures_keep_spot_and_their_own_limiting_carry() {
    let c = D::from_value;
    let t = D::variable(0., 0);
    let s = c(78.);
    let b = evaluate_bessembinder_coughenour_seguin_smoller_futures_mean_reversion(
        &BessembinderFuturesMeanReversionSpec {
            spot_price: s,
            long_run_marginal_cost: c(68.),
            mean_reversion_speed: c(0.62),
            spot_volatility: c(0.32),
            maturity_years: t,
        },
    );
    let g = evaluate_geman_nguyen_scarcity_forward_curve_dynamics(
        &GemanNguyenInventoryForwardCurveConfig {
            spot_price: s,
            reconstructed_world_inventory: c(0.5),
            scarcity_elasticity_gamma: c(1.5),
            seasonal_harvest_amplitude: c(0.05),
            maturity_years: t,
        },
    );
    let l = evaluate_litzenberger_rabinowitz_extraction_option_backwardation(
        &LitzenbergerRabinowitzExtractionOptionSpec {
            spot_price: s,
            marginal_extraction_cost: c(65.),
            risk_free_rate: c(0.05),
            spot_volatility: c(0.32),
            maturity_years: t,
        },
    );
    let o = evaluate_considine_larson_inventory_uncertainty_convenience_yield(
        &ConsidineLarsonInventoryUncertaintySpec {
            spot_oil_price: s,
            normalized_inventory_ratio: c(0.5),
            oil_price_volatility: c(0.32),
            marginal_storage_cost_rate: c(0.07),
            maturity_years: t,
        },
    );
    let f = evaluate_frechette_fackler_hedging_carry_backwardation(
        &FrechetteFacklerBackwardationSpec {
            spot_price: s,
            full_carry_cost_rate: c(0.07),
            stock_to_use_ratio: c(0.5),
            net_short_hedging_pressure: c(0.35),
            maturity_years: t,
        },
    );
    let slope = 0.62 * (68. / 78_f64).ln() + 0.32 * 0.32 / 2.;
    close(b.annualized_futures_basis_slope.val, slope);
    close(f.hedging_pressure_backwardation_rate.val, 0.085 * 0.35);
    for (forward, rate) in [
        (b.model_futures_price, slope),
        (
            g.equilibrium_futures_price,
            0.055 - g.scarcity_shadow_convenience_yield.val,
        ),
        (
            l.equilibrium_futures_price,
            0.05 - l.equilibrium_backwardation_rate.val,
        ),
        (
            o.equilibrium_futures_price,
            0.07 - o.total_marginal_convenience_yield.val,
        ),
        (
            f.equilibrium_futures_price,
            -f.net_annualized_backwardation.val,
        ),
    ] {
        assert_eq!(forward.val, 78.);
        close(forward.d1[0], 78. * rate);
    }
}

#[test]
fn linked_note_hedge_respects_currency_units_and_reversal_fraction() {
    for units in [1e-200, 0.01, 1., 1e200] {
        let r = evaluate_henderson_pearson_wang_commodity_linked_note_hedging(
            &HendersonPearsonWangClnHedgingSpec {
                cln_issuance_notional_musd: 5. * units,
                embedded_note_futures_delta: 0.01,
                futures_open_interest_depth_musd: 100. * units,
                arbitrageur_risk_aversion_gamma: 1.,
                daily_commodity_volatility_sigma_c: 0.01,
                post_pricing_reversal_fraction_theta: 0.99,
            },
        );
        close(r.effective_hedging_demand_share, 0.0005);
        close(
            r.net_permanent_hedging_price_impact_bps,
            0.01 * r.pricing_date_futures_abnormal_return_bps,
        );
    }
}

#[test]
fn commodity_capm_retains_the_sign_and_has_no_unexplained_variance_at_a_perfect_hedge() {
    for rho in [-1., 1.] {
        let r = evaluate_dusak_commodity_futures_systematic_capm_risk_premium(
            &DusakCommodityFuturesCapmSpec {
                commodity_standalone_volatility: 0.2,
                market_portfolio_volatility: 0.1,
                commodity_market_correlation: rho,
                market_excess_return: -0.02,
                residual_hedging_imbalance: 1.,
            },
        );
        close(r.systematic_futures_capm_beta, rho * 2.);
        assert_eq!(r.idiosyncratic_variance_share, 0.);
        close(r.total_expected_futures_return_pct, -rho * 4.);
    }
}

#[test]
fn declining_unbounded_and_invalid_hump_curves_have_distinct_peaks() {
    let peak = |short, amplitude, decay| {
        evaluate_chiarella_kang_nikitopoulos_hump_oil_futures_vol(
            &ChiarellaKangNikitopoulosHumpVolSpec {
                short_spot_volatility_sigma0: short,
                hump_amplitude_sigma1: amplitude,
                long_run_volatility_floor: 0.18,
                reversion_decay_kappa: decay,
                futures_maturity_years: 0.5,
            },
        )
        .hump_peak_maturity_years
    };
    assert_eq!(peak(0.32, 0.01, 1.), 0.);
    assert_eq!(peak(0.12, 0., 1.), f64::INFINITY);
    assert_eq!(peak(0.32, 0.1, 0.), f64::INFINITY);
    assert!(peak(0.32, 0.1, -1.).is_nan());
    assert!(peak(f64::NAN, 0., 1.).is_nan());
}

#[test]
fn hump_variance_integrates_the_square_and_the_peak_is_stationary() {
    let quote = |maturity| {
        evaluate_chiarella_kang_nikitopoulos_hump_oil_futures_vol(
            &ChiarellaKangNikitopoulosHumpVolSpec {
                short_spot_volatility_sigma0: D::from_value(0.32),
                hump_amplitude_sigma1: D::from_value(0.28),
                long_run_volatility_floor: D::from_value(0.18),
                reversion_decay_kappa: D::from_value(1.25),
                futures_maturity_years: D::variable(maturity, 0),
            },
        )
    };
    // Numerical integration of [0.18 + (0.14 + 0.28u) exp(-1.25u)]².
    for (t, rms) in [
        (0., 0.32),
        (0.65, 0.3298227980293971),
        (5., 0.24341995836651423),
    ] {
        let r = quote(t);
        close(r.hump_peak_maturity_years.val, 0.3);
        close(
            quote(r.hump_peak_maturity_years.val)
                .instantaneous_futures_volatility
                .d1[0],
            0.,
        );
        let v = r.integrated_black_option_volatility;
        close(v.val, rms);
        close(
            (D::variable(t, 0) * v * v).d1[0],
            r.instantaneous_futures_volatility.val.powi(2),
        );
    }
}

#[test]
fn pilipovic_propagates_the_equilibrium_level_through_spot_mean_reversion() {
    // Integrate dE[S]/dt = alpha (L0 exp(mu t) - E[S]) to t=0.75.
    for (s, l, a, mu, price, vol) in [
        (68., 62., 2.6, 0.025, 63.50946868907936, 0.20295972155047217),
        (10., 100., 0.1, -0.3, 15.73879824174432, 0.2754593776244729),
        (68., 62., 0.1, -0.1, 67.40056428176937, 0.41209153530911896),
        (68., 62., 0., 0.1, 68., 0.44),
        (0., 62., 2.6, 0.025, 53.83483182119644, 0.226),
    ] {
        let c = D::from_value;
        let r = evaluate_pilipovic_two_factor_energy_forward(&PilipovicTwoFactorEnergySpec {
            spot_price: D::variable(s, 0),
            equilibrium_long_term_price: c(l),
            spot_mean_reversion_speed: c(a),
            risk_neutral_equilibrium_drift: c(mu),
            spot_volatility: c(0.44),
        });
        close(r.pilipovic_forward_price.val, price);
        close(r.pilipovic_forward_price.d1[0], (-a * 0.75).exp());
        close(r.forward_return_volatility.val, vol);
        if s == 0. {
            assert!(r.implied_roll_yield_pct.val.is_nan());
        } else {
            close(
                r.implied_roll_yield_pct.val,
                100. * (s - price) / (s * 0.75),
            );
        }
    }
}

#[test]
fn pilipovic_preserves_the_roll_of_a_nearly_flat_curve() {
    let c = D::from_value;
    for drift in [-1e-20, 1e-20] {
        let r = evaluate_pilipovic_two_factor_energy_forward(&PilipovicTwoFactorEnergySpec {
            spot_price: c(3.),
            equilibrium_long_term_price: c(3.),
            spot_mean_reversion_speed: c(1.),
            risk_neutral_equilibrium_drift: D::variable(drift, 0),
            spot_volatility: c(0.26),
        });
        let slope = -100. * (1. + (-0.75_f64).exp_m1() / 0.75);
        close(r.implied_roll_yield_pct.val / drift, slope);
        close(r.implied_roll_yield_pct.d1[0], slope);
    }
}

#[test]
fn unspanned_projection_resolves_slow_and_fast_variance_reversion() {
    // At zero carry decay the total loading is 1+T−u. Integrate its
    // square times exp(−k u) by parts. The initial carry level is in F₀.
    for (speed, expected) in [
        (0., 0.095 * (1.5_f64.powi(3) - 1.) / 3.),
        (1e12, 2.13749999999715e-13),
    ] {
        let c = D::from_value;
        let r = evaluate_trolle_schwartz_unspanned_stochastic_volatility_commodity(
            &TrolleSchwartzUnspannedStochasticVolatilitySpec {
                futures_price_f0: c(76.),
                forward_cost_of_carry_y0: D::variable(-0.035, 0),
                carry_decay_kappa_y: c(0.),
                initial_stochastic_variance_v0: c(0.095),
                long_run_variance_theta_v: c(0.),
                variance_mean_reversion_kappa_v: c(speed),
                vol_of_vol_sigma_v: c(0.),
                option_expiry_years_t: c(0.5),
            },
        );
        close(r.integrated_unspanned_futures_variance.val / expected, 1.);
        close(r.usv_atm_futures_option_value.d1[0], 0.);
    }
}

#[test]
fn gaussian_oil_price_integrates_variance_and_scales_with_the_permanent_factor() {
    for cash_scale in [1., 1e-8, 1e8] {
        let c = D::from_value;
        let x = D::variable(4.22 + f64::ln(cash_scale), 0);
        let r =
            evaluate_cortazar_naranjo_multifactor_oil_futures(&CortazarNaranjoGaussianOilSpec {
                long_term_log_price_xi1: x,
                short_term_scarcity_factor_xi2: c(0.085),
                medium_term_curvature_factor_xi3: c(-0.035),
                short_factor_reversion_kappa2: c(1.85),
                long_factor_volatility_sigma1: c(0.21),
            });
        // Independent integral of 0.21² + 0.36² exp(-3.7u) + 0.18² exp(-1.1u).
        close(r.oil_futures_price.val / cash_scale, 71.69211809383463);
        close(r.oil_futures_price.d1[0], r.oil_futures_price.val);
        close(r.futures_return_volatility.val, 0.22544673760794795);
    }
}

#[test]
fn unspanned_variance_uses_the_quoted_future_and_reports_the_initial_variance_partial() {
    let c = D::from_value;
    let model = |v, t| {
        evaluate_trolle_schwartz_unspanned_stochastic_volatility_commodity(
            &TrolleSchwartzUnspannedStochasticVolatilitySpec {
                futures_price_f0: c(76.),
                forward_cost_of_carry_y0: c(-0.035),
                carry_decay_kappa_y: c(1.25),
                initial_stochastic_variance_v0: D::variable(v, 0),
                long_run_variance_theta_v: c(0.08),
                variance_mean_reversion_kappa_v: c(1.8),
                vol_of_vol_sigma_v: c(0.42),
                option_expiry_years_t: c(t),
            },
        )
    };
    let expired = model(0.095, 0.);
    assert_eq!(expired.usv_atm_futures_option_value.val, 0.);
    assert_eq!(expired.unspanned_variance_exposure_vega.val, 0.);
    close(
        expired.usv_effective_implied_volatility.val,
        0.095_f64.sqrt(),
    );
    let quote = model(0.095, 0.5);
    assert_eq!(quote.spanned_futures_price.val, 76.);
    close(
        quote.integrated_unspanned_futures_variance.val,
        0.0661128378107586,
    );
    close(quote.usv_atm_futures_option_value.val, 7.774483094095016);
    close(
        quote.unspanned_variance_exposure_vega.val,
        29.474991017652965,
    );
    for r in [quote, model(1e-6, 0.5)] {
        close(
            r.unspanned_variance_exposure_vega.val,
            r.usv_atm_futures_option_value.d1[0],
        );
        close(
            r.unspanned_variance_exposure_vega.d1[0],
            r.usv_atm_futures_option_value.d2[0][0],
        );
    }
}
