use ql_ad::{Dual, Real, TapeScope, TapeVar};
use ql_commodities::*;
use ql_instruments::OptionType;

#[test]
fn convenience_yield_preserves_basis_below_one_spot_ulp() {
    let c = Dual::<1>::from_value;
    let mut s = GibsonSchwartzConvenienceYieldSpec {
        spot_price: c(80.),
        convenience_yield: c(0.02),
        mean_reversion: c(0.),
        spot_volatility: c(0.2),
        yield_volatility: Dual::variable(1e-20, 0),
        correlation: c(-1.),
    };
    assert!(s.validate().is_ok());
    let r = evaluate_gibson_schwartz_convenience_yield(&s);
    assert_eq!(r.futures_price.val, 80.);
    assert!((r.basis.val / 8e-20 - 1.).abs() < 1e-14);
    assert_eq!(r.basis.d[0], 8.);
    // With no shocks and yield fixed at funding, speed alone creates no basis.
    s.mean_reversion = Dual::variable(1e-20, 0);
    s.yield_volatility = c(0.);
    s.spot_volatility = c(0.);
    s.correlation = c(0.);
    assert_eq!(evaluate_gibson_schwartz_convenience_yield(&s).basis, c(0.));
    s.correlation.d[0] = f64::NAN;
    assert!(s.validate().is_err());
    s.correlation = c(-1.01);
    assert!(s.validate().is_err());
}

#[test]
fn one_year_convenience_dashboard_uses_joint_yield_and_spot_shocks() {
    // At zero speed the yield loading B(u) is u. Integrate B and B² on [0,1].
    let input = GibsonSchwartzConvenienceYieldSpec {
        spot_price: 80.,
        convenience_yield: 0.02,
        mean_reversion: 0.,
        spot_volatility: 0.2,
        yield_volatility: 1.5,
        correlation: -1.,
    };
    let report = evaluate_gibson_schwartz_convenience_yield(&input);
    let growth = 1.5_f64.powi(2) / 6. + 0.2 * 1.5 / 2.;
    assert!((report.futures_price / 80. - growth.exp()).abs() < 5e-16);
    assert!((report.basis / 80. - growth.exp_m1()).abs() < 5e-16);
    assert_eq!(report.samuelson_vol, 1.7);
    assert_eq!(report.convenience_yield_premium, 1.6);
    let deterministic =
        evaluate_gibson_schwartz_convenience_yield(&GibsonSchwartzConvenienceYieldSpec {
            mean_reversion: 0.9,
            yield_volatility: 0.,
            ..input
        });
    assert_eq!(
        (deterministic.futures_price, deterministic.basis),
        (80., 0.)
    );
    assert_eq!(deterministic.samuelson_vol, 0.2);
}

#[test]
fn equal_funding_and_reverting_yield_preserve_tiny_cross_risk() {
    let v = evaluate_geman_gibson_schwartz_commodity_futures(&GemanGibsonSchwartzSpec {
        spot_price_s0: 80.,
        convenience_yield_delta0: 0.02,
        long_run_convenience_alpha: 0.02,
        mean_reversion_kappa: 1.,
        spot_volatility_sigma1: 0.2,
        convenience_volatility_sigma2: 1e-20,
        spot_convenience_corr_rho: 1.,
        risk_free_rate: 0.02,
        maturity_years_tau: 1.,
    });
    // ∫₀¹(1−exp(−u))du = 1/e. The variance term is negligible at this scale.
    assert!((v.annualized_roll_yield / 2e-21 - 1. / std::f64::consts::E).abs() < 1e-15);
}

#[test]
fn gibson_perfect_hedge_keeps_a_sub_ulp_unmatched_loading() {
    let c = Dual::<1>::from_value;
    for (k, spot, yield_vol, expected, delta) in [
        // B(1)=1−κ/2+O(κ²) at the zero-speed hedge.
        (1e-20, 0.2, 0.2, 1e-21, 0.1),
        // At the long-run hedge only the exp(−κ) tail remains.
        (64., 0.25, 16., 0.25 * (-64_f64).exp(), 0.25 / 64.),
    ] {
        let v = evaluate_gibson_schwartz_convenience_yield(&GibsonSchwartzConvenienceYieldSpec {
            spot_price: c(80.),
            convenience_yield: c(0.02),
            mean_reversion: Dual::variable(k, 0),
            spot_volatility: c(spot),
            yield_volatility: c(yield_vol),
            correlation: c(1.),
        });
        assert!((v.samuelson_vol.val / expected - 1.).abs() < 5e-15);
        assert!((v.samuelson_vol.d[0] - delta).abs() < 5e-15);
    }
}

#[test]
fn gibson_yield_and_spot_volatilities_scale_in_different_clock_units() {
    type D = ql_ad::Dual2<1>;
    let c = D::from_value;
    let call = ql_vol::black76_price(
        80. * (-0.0028_f64).exp(),
        78.,
        0.0314_f64.sqrt(),
        1.,
        (-0.01_f64).exp(),
        true,
    );
    for year in [1.0_f64, 1e-190, 1e190] {
        let model = GibsonSchwartz2F {
            spot: c(80.),
            convenience_yield0: c(0.03 / year),
            rate: c(0.02 / year),
            kappa: c(0.),
            alpha_rn: c(0.025 / year),
            sigma_spot: c(0.2 / year.sqrt()),
            sigma_cy: D::variable(0.12, 0) / year / year.sqrt(),
            rho: c(-0.4),
        };
        // B(u)=u has mean 3/4 and mean square 7/12 over [1/2,1].
        let te = c(0.5 * year);
        let tf = c(year);
        let var = model.log_futures_variance(te, tf);
        assert!((var.val - 0.0314).abs() < 1e-15, "{year:e}: {var:?}");
        assert!((var.d1[0] - 0.13).abs() < 1e-15, "{year:e}: {var:?}");
        assert!((var.d2[0][0] - 7. / 12.).abs() < 1e-14, "{year:e}: {var:?}");
        let quote = model.price_futures_option(te, tf, c(78.), OptionType::Call);
        assert!((quote.val - call).abs() < 1e-13, "{year:e}: {quote:?}");
        assert!(quote.all_lanes_finite(), "{year:e}: {quote:?}");
    }
}

#[test]
fn schwartz_one_factor_keeps_reverted_prices_and_extreme_variance_units() {
    let s = SchwartzOneFactorLogFuturesSpec {
        spot_commodity_price_s0: 1e-310,
        risk_neutral_long_run_log_price_mu_star: 50f64.ln(),
        mean_reversion_speed_kappa: 50.,
        spot_log_volatility_sigma: 0.,
        option_expiry_years_te: 0.5,
        futures_maturity_years_tf: 1.,
        option_strike_price_k: 20.,
        risk_free_rate_r: 0.,
    };
    let r = evaluate_schwartz_one_factor_mean_reverting_log_futures(&s);
    assert!((r.schwartz_equilibrium_futures_price - 50.).abs() < 4e-13);
    assert!((r.futures_call_option_price - 30.).abs() < 4e-13);
    for (sig, t) in [(1e155, 1e-310), (1e-170, 1e308)] {
        let v = evaluate_schwartz_one_factor_mean_reverting_log_futures(
            &SchwartzOneFactorLogFuturesSpec {
                spot_commodity_price_s0: 70.,
                spot_log_volatility_sigma: sig,
                option_expiry_years_te: t,
                futures_maturity_years_tf: t,
                mean_reversion_speed_kappa: 0.,
                ..s
            },
        );
        let variance = (sig * t) * sig;
        assert!((v.integrated_option_log_futures_variance / variance - 1.).abs() < 1e-13);
        assert!(
            (v.schwartz_equilibrium_futures_price / (70. * (variance * 0.5).exp()) - 1.).abs()
                < 1e-13
        );
    }
}

#[test]
fn level_dependent_carry_keeps_risk_price_out_of_the_martingale_drift() {
    use ql_ad::Dual2;
    type D = Dual2<2>;
    let c = D::from_value;
    for (kappa, t) in [(0., 1.5), (1e-25, 1.5), (0.42, 1.5), (0.42, 0.)] {
        let v = evaluate_casassus_collin_dufresne_level_dependent_convenience_yield(
            &CasassusCollinDufresneConvenienceYieldSpec {
                spot_price_s0: c(78.),
                equilibrium_spot_anchor_s_bar: c(75.),
                baseline_convenience_yield_delta0: c(0.035),
                spot_level_sensitivity_alpha_x: D::variable(kappa, 0),
                rate_sensitivity_alpha_r: c(0.3),
                risk_free_rate_r0: c(0.04),
                spot_volatility_sigma_s: c(0.28),
                market_price_of_risk_lambda_s: D::variable(0.35, 1),
                maturity_years_t: c(t),
            },
        );
        assert_eq!(v.equilibrium_futures_price.d1[1], 0.);
        let decay = t * kappa;
        let exposure = if decay == 0. {
            1.
        } else {
            -(-decay).exp_m1() / decay
        };
        assert!((v.annualized_futures_risk_premium.d1[1] - 0.28 * exposure).abs() < 2e-16);
        if t == 0. {
            assert_eq!(v.equilibrium_futures_price.val, 78.);
            let b = v.instantaneous_convenience_yield.val - 0.04;
            assert!((v.annualized_backwardation_basis.val - b).abs() < 1e-16);
        } else if kappa == 0.42 {
            // Direct Gaussian moment using the risk-neutral mean of log spot.
            let mu = 75_f64.ln() + (0.04 * 0.7 - 0.035 - 0.28 * 0.28 / 2.) / kappa;
            let mean = mu + (78_f64.ln() - mu) * (-decay).exp();
            let variance = 0.28 * 0.28 * (1. - (-2. * decay).exp()) / (2. * kappa);
            assert!((v.equilibrium_futures_price.val - (mean + variance / 2.).exp()).abs() < 1e-13);
        }
        if kappa == 0. {
            let b = v.annualized_backwardation_basis;
            let l = (78_f64 / 75.).ln();
            let a = 0.04 - 0.035 - 0.3 * 0.04;
            let sig2 = 0.28 * 0.28;
            assert!((b.val + a).abs() < 1e-16);
            assert!((b.d1[0] - (l + (0.5 * a + sig2 / 4.) * 1.5)).abs() < 2e-15);
            assert!((b.d2[0][0] + l * 1.5 + (a / 3. + sig2 / 2.) * 2.25).abs() < 2e-15);
        }
    }
}

#[test]
fn commodity_basis_decomposes_into_storage_and_forecast_in_basis_points() {
    type D = Dual<1>;
    let c = D::from_value;
    for beta in [0., 0.01, 0.58, 1.] {
        let v = evaluate_fama_french_commodity_basis_storage_split(
            &FamaFrenchCommodityStorageBasisConfig {
                log_futures_spot_basis: D::variable(-0.032, 0),
                interest_rate_carry: c(0.045),
                physical_warehousing_cost: c(0.0001),
                spot_forecast_slope_beta: c(beta),
                inventory_scarcity_index: c(1.30),
            },
        );
        let y = v.marginal_convenience_yield_bps;
        assert!((y.val - 771.).abs() < 2e-13);
        assert_eq!(y.d, [-10_000.]);
        let forecast = v.predicted_spot_appreciation_bps;
        assert!((forecast.val + 320. * beta).abs() < 1e-13);
        let price = forecast - v.expected_futures_risk_premium_bps;
        assert!((price.val + 320.).abs() < 1e-13);
        assert!((price.d[0] - 10_000.).abs() < 2e-12);
        assert!(v.spot_to_futures_variance_ratio.val.is_nan());
    }
}

#[test]
fn working_brennan_threshold_reprices_at_zero_carry() {
    let c = Dual::<1>::from_value;
    let s = WorkingBrennanStorageConvenienceYieldSpec {
        spot_price_s0: c(0.05),
        inventory_to_consumption_ratio_i: Dual::variable(0.08, 0),
        minimum_pipeline_inventory_i_min: c(0.08),
        convenience_yield_convexity_alpha: c(0.085 * 0.025),
        stockout_steepness_exponent_gamma: c(1.),
        physical_storage_cost_rate_u: c(0.045),
        risk_free_rate_r: c(0.04),
        futures_maturity_years_t: c(0.),
    };
    let v = evaluate_working_brennan_storage_convenience_yield_curve(&s);
    assert!((v.critical_backwardation_inventory_threshold.val - 0.08).abs() < 2e-16);
    assert_eq!(v.equilibrium_futures_price.val, 0.05);
    assert!(
        (v.annualized_futures_basis_pct.d[0]
            - 100. * v.working_marginal_price_of_storage_slope.val)
            .abs()
            < 1e-12
    );
    let at = |alpha| {
        evaluate_working_brennan_storage_convenience_yield_curve(
            &WorkingBrennanStorageConvenienceYieldSpec {
                convenience_yield_convexity_alpha: c(alpha),
                inventory_to_consumption_ratio_i: v.critical_backwardation_inventory_threshold,
                futures_maturity_years_t: c(1. / 365.),
                ..s
            },
        )
    };
    let flat = at(s.convenience_yield_convexity_alpha.val);
    assert!(flat.annualized_futures_basis_pct.val.abs() < 1e-13);
    for alpha in [0., 0.00001] {
        assert!(
            at(alpha)
                .critical_backwardation_inventory_threshold
                .val
                .is_nan()
        );
    }
    assert!((at(0.).equilibrium_futures_price.val - 0.05 * (0.085_f64 / 365.).exp()).abs() < 1e-16);
}

#[test]
fn working_supply_slope_is_the_derivative_of_the_fractional_spread() {
    let c = Dual::<1>::from_value;
    for t in [0., 1e-20, 0.5] {
        let v = evaluate_working_supply_of_storage_negative_cost_carry_curve(
            &WorkingSupplyOfStorageSpec {
                spot_commodity_price: c(0.076),
                commercial_inventory_ratio: Dual::variable(0.14, 0),
                full_physical_carry_rate: c(0.085),
                working_scarcity_curvature: c(0.28),
                calendar_spread_horizon_years: c(t),
            },
        );
        let spread = v.working_price_of_storage_pct;
        let slope = v.storage_supply_curve_slope;
        assert!((slope.val - spread.d[0]).abs() <= 1e-15 * t);
        assert!((v.equilibrium_futures_price.val - 0.076 * (1. + spread.val)).abs() < 2e-17);
        if t > 0. {
            let b = 0.085 - v.marginal_convenience_yield.val;
            assert!((spread.val.ln_1p() / t - b).abs() < 1e-15);
        }
    }
}

#[test]
fn physical_storage_scenarios_keep_the_supplied_price_and_clock() {
    for t in [0., 1e-20, 1. / 365.] {
        let spot = 1e-5;
        let k = evaluate_kaldor_working_storage_curve_convenience_yield(
            &KaldorWorkingStorageCurveSpec {
                spot_price: spot,
                normalized_inventory_ratio: 0.02,
                physical_storage_cost_rate: 0.,
                scarcity_convenience_scale: 0.05,
                working_curve_steepness: 2.,
                risk_free_rate: 0.03,
                maturity_years: t,
            },
        );
        let b = evaluate_brennan_supply_of_storage_convenience_yield(&BrennanSupplyOfStorageSpec {
            spot_price: spot,
            inventory_level: 0.,
            physical_storage_cost_slope: 0.,
            inventory_risk_aversion: 0.,
            spot_volatility: 0.,
            convenience_decay_rate: 1.,
            maturity_years: t,
        });
        let x = evaluate_telser_futures_trading_storage_equilibrium(
            &TelserStorageFuturesEquilibriumSpec {
                spot_price: spot,
                commercial_inventory: 0.,
                convenience_scale_alpha: 0.02,
                storage_cost_slope: 0.,
                speculator_risk_aversion: 0.,
                spot_volatility: 0.,
                maturity_years: t,
            },
        );
        let carry = 0.03 - 0.05 * (-0.04_f64).exp();
        assert!((k.futures_basis_pct - 100. * (carry * t).exp_m1()).abs() <= 1e-15 * t);
        for (f, rate) in [
            (k.equilibrium_futures_price, carry),
            (b.equilibrium_futures_price, -0.125),
            (x.equilibrium_futures_price, -0.025),
        ] {
            assert!((f / spot - (rate * t).exp()).abs() < 3e-16);
        }
    }
}

#[test]
fn storage_removes_rounding_losses_without_accepting_invalid_terms() {
    let v = evaluate_fama_french_commodity_basis_storage_split(
        &FamaFrenchCommodityStorageBasisConfig {
            log_futures_spot_basis: 0.01,
            interest_rate_carry: 1e-22,
            physical_warehousing_cost: 0.01,
            spot_forecast_slope_beta: 0.5,
            inventory_scarcity_index: 1.,
        },
    );
    assert!((v.marginal_convenience_yield_bps / 1e-18 - 1.).abs() < 3e-16);
    let s = WorkingBrennanStorageConvenienceYieldSpec {
        spot_price_s0: 1e-200,
        inventory_to_consumption_ratio_i: 0.08,
        minimum_pipeline_inventory_i_min: 0.08,
        convenience_yield_convexity_alpha: 0.,
        stockout_steepness_exponent_gamma: 300.,
        physical_storage_cost_rate_u: 0.,
        risk_free_rate_r: 720e-200,
        futures_maturity_years_t: 1e200,
    };
    let v = evaluate_working_brennan_storage_convenience_yield_curve(&s);
    assert_eq!(v.implied_convenience_yield_y, 0.);
    let expected = (1e-200 * 360_f64.exp()) * 360_f64.exp();
    assert!((v.equilibrium_futures_price / expected - 1.).abs() < 2e-15);
    assert!((v.annualized_futures_basis_pct / (100. * expected) - 1.).abs() < 2e-15);
    for invalid in [
        WorkingBrennanStorageConvenienceYieldSpec {
            spot_price_s0: 0.,
            ..s
        },
        WorkingBrennanStorageConvenienceYieldSpec {
            inventory_to_consumption_ratio_i: -0.01,
            ..s
        },
        WorkingBrennanStorageConvenienceYieldSpec {
            physical_storage_cost_rate_u: f64::NAN,
            ..s
        },
        WorkingBrennanStorageConvenienceYieldSpec {
            futures_maturity_years_t: -1.,
            ..s
        },
    ] {
        let v = evaluate_working_brennan_storage_convenience_yield_curve(&invalid);
        assert!(v.equilibrium_futures_price.is_nan());
    }
}

#[test]
fn storage_shortfall_is_a_terminal_gaussian_moment_and_drives_forward_volatility() {
    type D = ql_ad::Dual2<1>;
    let c = D::from_value;
    let quote = |x, t, k, sig| {
        evaluate_routledge_seppi_spatt_equilibrium_storage_forward_curve(
            &RoutledgeSeppiSpattStorageSpec {
                spot_price_s0: c(78.),
                physical_inventory_buffer_i0: c(0.12),
                net_demand_shock_x0: D::variable(x, 0),
                demand_mean_reversion_kappa_x: c(k),
                demand_shock_volatility_sigma_x: c(sig),
                storage_cost_rate_cs: c(0.035),
                risk_free_rate_r: c(0.045),
                forward_maturity_years_tau: c(t),
            },
        )
    };
    let v = quote(0.18, 0.75, 1.4, 0.26);
    // Closed normal integral m Φ(m/s) + s φ(m/s), m = E[X_T] - I.
    assert!((v.inventory_stockout_probability.val - 0.3476472851692783).abs() < 2e-15);
    assert!((v.endogenous_convenience_yield.val - 0.03396078687286121).abs() < 2e-15);
    assert!((v.equilibrium_forward_price.val - 80.74033273911922).abs() < 5e-14);
    let log_fwd = v.equilibrium_forward_price.ln();
    let vol = v.stockout_amplified_forward_volatility;
    assert!((vol.val + 0.26 * log_fwd.d1[0]).abs() < 1e-14);
    assert!((vol.d1[0] + 0.26 * log_fwd.d2[0][0]).abs() < 1e-14);
    let atm = quote(0.12, 0.25, 0., 0.26);
    assert_eq!(atm.inventory_stockout_probability.val, 0.5);
    assert!(
        (atm.endogenous_convenience_yield.val - 0.13 / std::f64::consts::TAU.sqrt()).abs() < 1e-15
    );
    let now = quote(0.18, 0., 1.4, 0.26);
    assert_eq!(now.equilibrium_forward_price.val, 78.);
    assert_eq!(now.endogenous_convenience_yield.val, 0.06);
    for x in [0.10, 0.12, 0.18] {
        let v = quote(x, 1., 0., 0.);
        assert_eq!(v.inventory_stockout_probability.val, f64::from(x > 0.12));
        assert_eq!(v.endogenous_convenience_yield.val, (x - 0.12).max(0.));
        assert_eq!(v.stockout_amplified_forward_volatility.val, 0.);
    }
}
#[test]
fn inventory_scarcity_uses_the_same_excess_buffer_and_separates_volatility() {
    type D = Dual<1>;
    let c = D::from_value;
    for (inventory, buffer) in [(0.1, 0.), (0.2, 0.), (0.4, 0.2)] {
        let sigma = D::variable(0.22, 0);
        let back = evaluate_routledge_seppi_spatt_stockout_backwardation(
            &RoutledgeSeppiSpattStockoutBackwardationSpec {
                spot_commodity_price_s0: c(0.078),
                discretionary_inventory_i: c(inventory),
                critical_stockout_threshold_i_star: c(0.20),
                base_abundant_volatility_sigma0: sigma,
                stockout_volatility_spike_eta: c(0.85),
                interest_plus_storage_cost_rate_c: c(0.065),
                convenience_scarcity_slope_alpha: c(0.16),
                maturity_years_t: c(0.01),
            },
        );
        let explicit = evaluate_routledge_seppi_spatt_competitive_storage_equilibrium(
            &RoutledgeSeppiSpattCompetitiveStorageSpec {
                spot_price_s0: c(0.078),
                current_inventory_i0: c(buffer * 1e130),
                critical_stockout_inventory_i_star: c(0.2 * 1e130),
                stockout_convenience_spike_delta: c(0.16),
                storage_cost_rate_c: c(0.065),
                base_spot_volatility_sigma: sigma,
                stockout_vol_amplification_beta: c(0.85),
                maturity_years_t: c(0.01),
            },
        );
        let p = (-buffer / 0.2).exp();
        assert_eq!(back.inventory_cushion_above_stockout.val, buffer);
        assert!(back.spot_forward_correlation_rho.val.is_nan());
        assert_eq!(explicit.stockout_regime_probability.val, p);
        assert_eq!(
            back.endogenous_spot_volatility,
            explicit.inventory_conditional_spot_volatility
        );
        assert_eq!(back.endogenous_convenience_yield, c(0.16 * p));
        assert_eq!(
            explicit.equilibrium_convenience_yield,
            back.endogenous_convenience_yield
        );
        assert_eq!(
            explicit.equilibrium_futures_price,
            back.equilibrium_forward_price
        );
        assert_eq!(back.equilibrium_forward_price.d[0], 0.);
        assert!(
            (back.backwardation_basis_pct.val + 100. * ((0.065 - 0.16 * p) * 0.01).exp_m1()).abs()
                < 1e-15
        );
    }
}

#[test]
fn power_scarcity_preserves_fuel_cost_and_zero_rent_limits() {
    type D = ql_ad::Dual2<2>;
    let c = D::from_value;
    let quote = |gas, load, tight| {
        evaluate_routledge_seppi_spatt_equilibrium_spark_spread_storage(
            &RoutledgeSeppiSpattSparkStorageSpec {
                spot_natural_gas_price: c(gas),
                normalized_gas_inventory: c(0.42),
                thermal_conversion_heat_rate: c(7.6),
                electricity_peak_load_shock: D::variable(load, 0),
                generation_capacity_tightness: D::variable(tight, 1),
            },
        )
    };
    for gas in [0.1, 3.85, -0.1] {
        let q = quote(gas, 1.35, 0.58);
        assert!(
            (q.equilibrium_electricity_price.val - q.equilibrium_spark_spread.val - gas * 7.6)
                .abs()
                < 5e-15
        );
        assert!(q.endogenous_gas_power_correlation.val.is_nan());
        assert!(q.equilibrium_spark_spread.val > 0.);
        for (load, tight) in [(0., 0.58), (1.35, 0.)] {
            let v = quote(gas, load, tight);
            assert_eq!(v.equilibrium_electricity_price.val, gas * 7.6);
            assert_eq!(v.equilibrium_spark_spread.val, 0.);
            let ramp = 14. / (1. + 1.35 * 0.42);
            assert!((v.equilibrium_spark_spread.d1[1] - ramp * load * load).abs() < 1e-14);
            assert!((v.equilibrium_spark_spread.d2[0][0] - 2. * ramp * tight).abs() < 1e-14);
        }
    }
}

#[test]
fn metals_log_basis_and_forward_volatility_match_their_maturity_limits() {
    type D = ql_ad::Dual2<1>;
    let c = D::from_value;
    let quote = |sig, k, t| {
        evaluate_fama_french_business_cycle_metals_inventory_spread(
            &FamaFrenchBusinessCycleMetalsSpreadSpec {
                relative_inventory_ratio: c(1.),
                baseline_forward_volatility: c(sig),
                industrial_demand_cycle_shock: c(0.),
                inventory_mean_reversion_speed: D::variable(k, 0),
                contract_maturity_years: c(t),
            },
        )
    };
    let q = quote(0.20, 1.4, 0.);
    assert_eq!(q.interest_adjusted_basis_pct.val, 0.);
    assert_eq!(q.maturity_forward_volatility, q.spot_price_volatility);
    assert_eq!(q.spot_to_forward_volatility_ratio.val, 1.);
    let flat = quote(0.20, 0., 1.);
    assert_eq!(flat.maturity_forward_volatility, flat.spot_price_volatility);
    // Initial annual yield is 8.5% − 3.5%, decaying at k.
    let basis = flat.interest_adjusted_basis_pct;
    assert!((basis.val + 5.).abs() < 1e-14);
    assert!((basis.d1[0] - 2.5).abs() < 1e-14);
    assert!((basis.d2[0][0] + 5. / 3.).abs() < 1e-14);
    let no_risk = quote(0., 1.4, 1.);
    assert_eq!(no_risk.spot_price_volatility.val, 0.);
    assert_eq!(no_risk.maturity_forward_volatility.val, 0.);
    assert!(no_risk.spot_to_forward_volatility_ratio.val.is_nan());
}

#[test]
fn seasonal_curve_and_ift_delta() {
    let s = SeasonalParams {
        a1: 0.01,
        b1: 0.02,
        a2: 0.003,
        b2: 0.004,
    };
    let c = CommodityFuturesCurve::from_futures_pillars(vec![1., 2., 3.], &[80., 82., 85.], s);
    for (i, &t) in [1., 2., 3.].iter().enumerate() {
        assert!((c.futures_price(t) - [80., 82., 85.][i]).abs() < 1e-12);
    }
    let cal = CalibratedCommodityCurve::new(vec![1., 2., 3.], vec![80., 82., 85.], s);
    let (base, d) = cal.dp_dfutures(|curve| curve.futures_price(Dual::from_value(2.5)));
    assert!((base - cal.curve().futures_price(2.5)).abs() < 1e-12);
    let (reverse, grad) =
        cal.value_and_par_futures_delta(|curve| curve.futures_price(TapeVar::from_f64(2.5)));
    assert_eq!(reverse, base);
    assert!(d.iter().zip(grad).all(|(a, b)| (a - b).abs() < 1e-12));
    for j in 0..3 {
        let h = 1e-5;
        let mut up = [80., 82., 85.];
        let mut dn = up;
        up[j] += h;
        dn[j] -= h;
        let vp = CalibratedCommodityCurve::new(vec![1., 2., 3.], up.to_vec(), s)
            .curve()
            .futures_price(2.5);
        let vm = CalibratedCommodityCurve::new(vec![1., 2., 3.], dn.to_vec(), s)
            .curve()
            .futures_price(2.5);
        assert!((d[j] - (vp - vm) / (2. * h)).abs() < 1e-6);
    }
}

#[test]
fn current_futures_quotes_drive_both_prices_and_quote_risk() {
    let seasonal = SeasonalParams {
        a1: 0.,
        b1: 0.,
        a2: 0.,
        b2: 0.,
    };
    let mut cal = CalibratedCommodityCurve::new(vec![1.], vec![100.], seasonal);
    let check = |cal: &CalibratedCommodityCurve, t: f64, quote: f64, deltas: &[f64]| {
        let value = cal.curve().futures_price(t);
        assert!((value - quote).abs() < 1e-12);
        let forward = cal.dp_dfutures(|curve| curve.futures_price(Dual::from_value(t)));
        let reverse =
            cal.value_and_par_futures_delta(|curve| curve.futures_price(TapeVar::from_f64(t)));
        for (price, risk) in [forward, reverse] {
            assert!((price - value).abs() < 1e-12);
            assert_eq!(risk.len(), deltas.len());
            assert!(risk.iter().zip(deltas).all(|(a, b)| (a - b).abs() < 1e-12));
        }
    };
    cal.market_futures[0] = 120.;
    check(&cal, 1., 120., &[1.]);
    cal.times[0] = 0.5;
    cal.seasonal.a1 = 0.15;
    check(&cal, 0.5, 120., &[1.]);
    cal.times.push(1.);
    cal.market_futures.push(80.);
    check(&cal, 1., 80., &[0., 1.]);
}

#[test]
fn empty_seasonal_curve_still_evaluates_the_pricer_once() {
    let s = SeasonalParams {
        a1: 0.02,
        b1: 0.,
        a2: 0.,
        b2: 0.,
    };
    let cal = CalibratedCommodityCurve::new(vec![1.], vec![], s);
    let calls = std::cell::Cell::new(0);
    let forward = cal.dp_dfutures(|curve| {
        calls.set(calls.get() + 1);
        curve.futures_price(Dual::from_value(1.)) + 2.
    });
    let reverse =
        cal.value_and_par_futures_delta(|curve| curve.futures_price(TapeVar::from_f64(1.)) + 2.);
    assert_eq!(calls.get(), 1);
    assert_eq!(forward, (cal.curve().futures_price(1.) + 2., vec![]));
    assert_eq!(forward, reverse);
}

#[test]
fn futures_curve_rejects_duplicate_or_unsorted_pillars() {
    let seasonal = SeasonalParams {
        a1: 0.0,
        b1: 0.0,
        a2: 0.0,
        b2: 0.0,
    };
    assert!(CommodityFuturesCurve::new(vec![1.0, 1.0], vec![100.0, 101.0]).is_err());
    assert!(
        CalibratedCommodityCurve::try_new(vec![2.0, 1.0], vec![100.0, 101.0], seasonal,).is_err()
    );
    for a1 in [f64::NAN, f64::MAX] {
        let invalid = SeasonalParams {
            a1,
            a2: 1e308,
            ..seasonal
        };
        assert!(CalibratedCommodityCurve::try_new(vec![1.], vec![100.], invalid).is_err());
    }
}

#[test]
fn schwartz_smith_calibration_rejects_underdetermined_and_accepts_finite_fit() {
    let initial = SchwartzSmith2F {
        chi0: 0.1,
        xi0: 4.0,
        kappa: 1.0,
        sigma_chi: 0.3,
        mu_xi: 0.0,
        sigma_xi: 0.2,
        rho: -0.3,
    };
    assert!(
        CalibratedSchwartzSmith2F::calibrate(&[1.0], &[100.0], &[], &[], &[], initial,).is_err()
    );
    let times: Vec<_> = (1..=6).map(|i| i as f64).collect();
    let futures: Vec<_> = times.iter().map(|&t| initial.futures_price(t)).collect();
    let calibrated =
        CalibratedSchwartzSmith2F::calibrate(&times, &futures, &[], &[], &[], initial).unwrap();
    assert!(calibrated.model.futures_price(2.0).is_finite());
}
mod commodity_curve_clocks {
    use ql_ad::{Dual2, Real, TapeScope, TapeVar};
    use ql_commodities::{CommodityFuturesCurve, SeasonalParams};
    use std::f64::consts::TAU;

    #[test]
    fn short_tenor_convenience_yield_preserves_price_and_time_risk() {
        type D = Dual2<3>;
        let c = D::from_value;
        let s = SeasonalParams {
            a1: c(0.11),
            b1: D::variable(0.12, 1),
            a2: c(0.03),
            b2: c(0.04),
        };
        let end = D::variable(80. * 0.05_f64.exp(), 2);
        let curve =
            CommodityFuturesCurve::from_futures_pillars(vec![c(0.), c(1.)], &[c(80.), end], s);
        let y = curve.implied_convenience_yield(c(80.), c(0.07), c(0.01), D::variable(1e-20, 0));
        let near = |x: f64, z: f64| assert!((x - z).abs() < 2e-13, "{x} vs {z}");
        near(y.val, 0.08 - 0.05 - TAU * (0.12 + 2. * 0.04));
        near(y.d1[0], 0.5 * TAU.powi(2) * (0.11 + 4. * 0.03));
        near(y.d1[1], -TAU);
        near(y.d1[2], -1. / end.val);
        near(y.d2[0][0], TAU.powi(3) * (0.12 + 8. * 0.04) / 3.);
        near(y.d2[0][2], 0.);
        near(y.d2[2][2], 1. / end.val.powi(2));
        let guard = TapeScope::guard();
        let t = TapeScope::with_active(|g| g.input(1e-20));
        let v = TapeVar::from_f64;
        let curve = CommodityFuturesCurve::from_futures_pillars(
            vec![v(0.), v(1.)],
            &[v(80.), v(end.val)],
            SeasonalParams {
                a1: v(0.11),
                b1: v(0.12),
                a2: v(0.03),
                b2: v(0.04),
            },
        );
        let z = curve.implied_convenience_yield(v(80.), v(0.07), v(0.01), t);
        let tape = guard.stop().unwrap();
        near(tape.gradient_from(z).gradient(t), y.d1[0]);
    }

    #[test]
    fn seasonal_phase_and_inferred_carry_do_not_depend_on_currency_or_whole_years() {
        for (f, s) in [(1e-200_f64, 1e200_f64), (1e200, 1e-200)] {
            let curve = CommodityFuturesCurve::new(vec![1.], vec![f]).unwrap();
            let y = curve.implied_convenience_yield(s, 0., 0., 1.);
            assert!((y - (s.ln() - f.ln())).abs() < 1e-12);
        }
        let s = SeasonalParams {
            a1: 0.11,
            b1: 0.12,
            a2: 0.03,
            b2: 0.04,
        };
        for n in [1., 1e8, 1e150] {
            assert_eq!(s.factor(n), s.factor(0.));
        }
        let t = 0.25;
        assert_eq!(s.factor(1e8 + t), s.factor(t));
    }
}

mod calibrated_curve_units {
    use ql_commodities::{CalibratedSchwartzSmith2F as Fit, SchwartzSmith2F};
    type Model = SchwartzSmith2F<f64>;

    const DATES: [f64; 4] = [0.25, 1., 3., 5.];
    const OPTIONS: [f64; 3] = [0.5, 1., 1.5];
    const MATURITIES: [f64; 3] = [0.75, 1.5, 3.0];

    fn inputs(unit: f64) -> (Model, [f64; 4], [f64; 3]) {
        let m = Model {
            chi0: 0.12,
            xi0: 4.10 + unit.ln(),
            kappa: 1.40,
            sigma_chi: 0.32,
            mu_xi: 0.01,
            sigma_xi: 0.18,
            rho: 0.34,
        };
        let prices = DATES.map(|t| m.futures_price(t));
        let vars = [0, 1, 2].map(|i| m.log_futures_variance(OPTIONS[i], MATURITIES[i]));
        (m, prices, vars)
    }
    fn fit(seed: Model, prices: &[f64], vars: &[f64]) -> Fit {
        Fit::calibrate_typed(
            &DATES[..prices.len()],
            prices,
            &OPTIONS,
            &MATURITIES,
            vars,
            seed,
        )
        .unwrap()
    }
    #[test]
    fn exact_schwartz_smith_fit_and_quote_delta_ignore_the_price_unit() {
        for unit in [1., 1e-2, 1e-80, 1e8, 1e180] {
            let (m, p, v) = inputs(unit);
            let seed = Model {
                chi0: 0.13,
                xi0: m.xi0 + 0.01,
                kappa: 1.30,
                sigma_chi: 0.30,
                sigma_xi: 0.2,
                rho: 0.30,
                ..m
            };
            let cal = fit(seed, &p[..3], &v);
            assert!(
                (cal.model.rho - m.rho).abs() < 2e-8,
                "unit {unit} rho {}",
                cal.model.rho
            );
            for i in 0..3 {
                let (price, delta) = cal.futures_price_and_quote_delta(DATES[i]);
                assert!((price / p[i] - 1.).abs() < 1e-12);
                assert!(
                    (cal.model.log_futures_variance(OPTIONS[i], MATURITIES[i]) - v[i]).abs()
                        < 1e-12
                );
                for (j, d) in delta.into_iter().enumerate() {
                    let dx = if j < 3 { d } else { d / unit };
                    assert!((dx - f64::from(i == j)).abs() < 5e-10, "{i} {j} {dx}");
                }
            }
        }
    }

    #[test]
    fn overdetermined_schwartz_smith_price_risk_matches_recalibration_with_noise() {
        for unit in [1., 1e-5, 1e4] {
            let (m, mut p, v) = inputs(unit);
            p[3] *= 1. + 1e-8;
            let cal = fit(m, &p, &v);
            let (fair, d) = cal.futures_price_and_quote_delta(2.);
            // Independent 62-digit normal-equation recalibration at unit one,
            // using direct OU covariances and relative quote bumps of 1e-15.
            assert!((fair / unit - 66.092_364_799_290_6).abs() < 5e-12);
            let expected = [
                -0.08098556504079202,
                0.4523054319841715,
                0.5124622900148912,
                0.10197532017762693,
                -9.85768450486194,
                14.675825569262297,
                -18.55218247634333,
            ];
            assert!(
                DATES
                    .iter()
                    .zip(p)
                    .any(|(&t, f)| (cal.model.futures_price(t) / f - 1.).abs() > 1e-12)
            );
            for (j, &hedge) in d.iter().enumerate() {
                let h = if j < 4 { p[j] * 1e-8 } else { 1e-8 };
                let bump = |dh| {
                    let (mut f, mut u) = (p, v);
                    if j < 4 {
                        f[j] += dh;
                    } else {
                        u[j - 4] += dh;
                    }
                    fit(cal.model, &f, &u).model.futures_price(2.)
                };
                let delta = (bump(h) - bump(-h)) / (2. * h);
                let scale = if j < 4 { 1. } else { unit };
                assert!((hedge / scale - expected[j]).abs() < 2e-11);
                assert!(
                    (delta - hedge).abs() < 2e-6 * (scale + delta.abs()),
                    "j={j} unit={unit} delta={delta} hedge={hedge}"
                );
            }
        }
    }
}

mod commodity_covariance_scales {
    use ql_ad::{Dual2, Real, TapeScope, TapeVar};
    use ql_commodities::*;
    use ql_instruments::OptionType;
    fn one_factor<T: Real>(sigma: T, kappa: T) -> SchwartzSmith2F<T> {
        SchwartzSmith2F {
            chi0: T::zero(),
            xi0: T::zero(),
            kappa,
            sigma_chi: sigma,
            mu_xi: T::zero(),
            sigma_xi: T::zero(),
            rho: T::zero(),
        }
    }
    #[test]
    fn one_and_two_factor_variance_scale_before_squaring_or_doubling_the_clock() {
        for (sigma, kappa, t, expected) in [
            (1e-200, 0., 1e200, 1e-200),
            (1e200, 0., 1e-200, 1e200),
            (0.5, 0., 1e308, 2.5e307),
            (0.5, 1e-308, 1e308, 1.0808308959542346e307),
            (1., 1e308, 1., 5e-309),
            (1., 2., 1e308, 0.25),
        ] {
            let o = Schwartz1FParams::new(kappa, sigma)
                .unwrap()
                .state_variance(t)
                .unwrap();
            let b = one_factor(sigma, kappa).log_futures_variance(t, t);
            for v in [o, b] {
                assert!(
                    (v / expected - 1.).abs() < 1e-13,
                    "{sigma} {kappa} {t}: {v} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn opposite_clock_and_volatility_scales_retain_the_ou_cross_derivative() {
        type D = Dual2<2>;
        let sigma = D::variable(1e-200, 0);
        let k = D::variable(0., 1);
        let t = 1e200;
        let v = Schwartz1FParams::new(k, sigma)
            .unwrap()
            .state_variance(t)
            .unwrap();
        let b = one_factor(sigma, k).log_futures_variance(D::from_value(t), D::from_value(t));
        for x in [v, b] {
            assert!((x.val * t - 1.).abs() < 2e-15);
            assert!((x.d1[0] - 2.).abs() < 2e-15);
            assert!((x.d1[1] + 1.).abs() < 2e-15);
            assert!((x.d2[0][0] / t - 2.).abs() < 2e-15);
            assert!((x.d2[0][1] / t + 2.).abs() < 2e-15);
            assert!((x.d2[1][1] / t - 4. / 3.).abs() < 2e-15);
        }
        let guard = TapeScope::guard();
        let k = TapeScope::with_active(|g| g.input(0.));
        let v = Schwartz1FParams::new(k, TapeVar::from_f64(1e-200))
            .unwrap()
            .state_variance(t)
            .unwrap();
        let tape = guard.stop().unwrap();
        assert!((tape.gradient_from(v).gradient(k) + 1.).abs() < 2e-15);
    }
    #[test]
    fn gibson_schwartz_forward_keeps_countervailing_carry_and_spot_scales() {
        for (spot, rate) in [(1e-200_f64, 720.), (1e200, -750.)] {
            let g = GibsonSchwartz2F {
                spot,
                convenience_yield0: 0.,
                rate,
                kappa: 1.,
                alpha_rn: 0.,
                sigma_spot: 0.2,
                sigma_cy: 0.,
                rho: 0.,
            };
            let v = evaluate_geman_gibson_schwartz_commodity_futures(&GemanGibsonSchwartzSpec {
                spot_price_s0: spot,
                convenience_yield_delta0: 0.,
                long_run_convenience_alpha: 0.,
                mean_reversion_kappa: 1.,
                spot_volatility_sigma1: 0.2,
                convenience_volatility_sigma2: 0.,
                spot_convenience_corr_rho: 0.,
                risk_free_rate: rate,
                maturity_years_tau: 1.,
            });
            let expected = spot * (0.5 * rate).exp() * (0.5 * rate).exp();
            for f in [g.futures_price(1.), v.gibson_schwartz_futures_price] {
                assert!((f / expected - 1.).abs() < 2e-15, "{f} vs {expected}");
            }
        }
    }
    #[test]
    fn two_factor_covariance_prices_pure_mixed_and_cancelled_loadings() {
        for (s, l, t, k, r, expected) in [
            (1e-200, 1e-200, 1e200, 0., 0.5, 3e-200),
            (1e200, 1e200, 1e-200, 0., 0.5, 3e200),
            (1., 1e-154, 1e308, 2., 0.3, 1.25),
            (1., 0., 1e308, 2., 0.3, 0.25),
            (1e-200, 1e-200, 1e200, 1e-220, -1., 1e-240 / 3.),
        ] {
            let m = SchwartzSmith2F {
                chi0: 0.,
                xi0: 0.,
                kappa: k,
                sigma_chi: s,
                mu_xi: 0.,
                sigma_xi: l,
                rho: r,
            };
            let gs = GibsonSchwartz2F {
                spot: 1.,
                convenience_yield0: 0.,
                rate: 0.,
                kappa: k,
                alpha_rn: 0.,
                sigma_spot: s,
                sigma_cy: 0.,
                rho: r,
            };
            let v = m.log_futures_variance(t, t);
            let g = gs.log_futures_variance(t, t);
            assert!(
                (v / expected - 1.).abs() < 1e-13,
                "{s:e} {l:e} {t:e}: {v:e} vs {expected:e}"
            );
            assert!(
                (g / ((s * t) * s) - 1.).abs() < 1e-13,
                "{s:e} {l:e} {t:e}: {g:e}"
            );
            if expected <= 1.25 {
                let f = m.futures_price(t);
                let want = ql_vol::black76_price(f, f, expected.sqrt(), 1., 1., true);
                let p = m.price_futures_option(t, t, f, 0., OptionType::Call);
                assert!((p / want - 1.).abs() < 1e-13, "{p:e} vs {want:e}");
            }
        }
    }

    #[test]
    fn two_factor_tiny_volatility_retains_mixed_exposure() {
        let c = Dual2::<2>::from_value;
        let s = Dual2::<2>::variable(1e-200, 0);
        let l = Dual2::<2>::variable(1e-200, 1);
        let t = c(1e200);
        let m = SchwartzSmith2F {
            chi0: c(0.),
            xi0: c(0.),
            kappa: c(0.),
            sigma_chi: s,
            mu_xi: c(0.),
            sigma_xi: l,
            rho: c(0.5),
        };
        let p = m.log_futures_variance(t, t);
        assert!(p.all_lanes_finite());
        assert!((p.val * 1e200 - 3.).abs() < 1e-13);
        assert!((p.d1[0] - 3.).abs() < 1e-13 && (p.d1[1] - 3.).abs() < 1e-13);
        assert!((p.d2[0][1] * 1e-200 - 1.).abs() < 1e-13);
    }
    #[test]
    fn hedged_samuelson_factor_retains_time_between_exercise_and_delivery() {
        let c = Dual2::<1>::from_value;
        let k = Dual2::variable(1e-20, 0);
        let s = c(0.2);
        let m = SchwartzSmith2F {
            chi0: c(0.),
            xi0: c(0.),
            kappa: k,
            sigma_chi: s,
            mu_xi: c(0.),
            sigma_xi: s,
            rho: c(-1.),
        };
        let v = m.log_futures_variance(c(1.), c(8.));
        // Integrate (0.2 k (8-u))^2 on [0,1] at first nonzero order.
        let a = 0.04 * 169. / 3.;
        assert!((v.val / 1e-40 - a).abs() < 2e-14);
        assert!((v.d1[0] / 1e-20 - 2. * a).abs() < 2e-14);
        assert!((v.d2[0][0] - 2. * a).abs() < 2e-14);
        let strip = price_clewlow_strickland_strip_swaption(&ClewlowStricklandSwaptionSpec {
            option_expiry: c(1.),
            delivery_times: vec![8.],
            forward_prices: vec![c(1.)],
            delivery_weights: vec![1.],
            strike: c(1.),
            rate: c(0.),
            sigma_short: s,
            alpha_short: k,
            sigma_long: s,
            rho_factors: c(-1.),
            seasonal_vol_amp: c(0.),
            is_payer_call: true,
        });
        let vol = strip.effective_strip_vol;
        assert!((vol.val / 1e-20 - a.sqrt()).abs() < 2e-14);
        assert!((vol.d1[0] - a.sqrt()).abs() < 2e-14);
    }
}

#[test]
fn schwartz_and_spread_parity() {
    let p = SchwartzSmith2F {
        chi0: 0.,
        xi0: 4.,
        kappa: 1.,
        sigma_chi: 0.3,
        mu_xi: 0.,
        sigma_xi: 0.2,
        rho: -0.3,
    };
    let f = p.futures_price(1.);
    assert!(f > 0.);
    assert!((p.a_term(1.) - p.log_futures_variance(1., 1.) * 0.5).abs() < 1e-14);
    let v = p.price_futures_option(1., 1.5, f, 0.03, OptionType::Call);
    assert!(v >= 0.);
    let m = margrabe_exchange_option(100., 90., 0.2, 0.25, 0.2, 0.03, 1., 1., 1.);
    let k = kirk_spread_option(100., 90., 0., 0.2, 0.25, 0.2, 0.03, 1., OptionType::Call);
    assert!((m - k).abs() < 1e-12);
}

#[test]
fn exchange_price_and_vega_survive_an_underflowing_squared_volatility() {
    use ql_ad::Dual2;
    let c = Dual2::<1>::from_value;
    let sigma = Dual2::variable(1e-200, 0);
    // At rho=1/2 two equal volatilities give that same exchange volatility.
    let v = margrabe_exchange_option(
        c(100.),
        c(100.),
        sigma,
        sigma,
        c(0.5),
        c(0.),
        c(1.),
        c(1.),
        c(1.),
    );
    let slope = 100. / std::f64::consts::TAU.sqrt();
    assert!((v.val / (slope * sigma.val) - 1.).abs() < 1e-14, "{v:?}");
    assert!((v.d1[0] - slope).abs() < 1e-13);
    assert!(v.d2[0][0].abs() < 1e-12);
}

#[test]
fn swing_forward_strip_and_storage_dp_are_tree_based() {
    let curve = CommodityFuturesCurve::from_futures_pillars(
        vec![1.0, 2.0, 3.0],
        &[80.0, 81.0, 82.0],
        SeasonalParams {
            a1: 0.0,
            b1: 0.0,
            a2: 0.0,
            b2: 0.0,
        },
    );
    let swing = SwingOptionSpec {
        exercise_times: vec![1.0, 2.0, 3.0],
        strike: 79.0,
        unit_volume: 1.0,
        min_exercises: 3,
        max_exercises: 3,
        is_call: true,
    };
    let value = price_swing_option(&swing, &curve, 1.0, 0.3, 0.02, 3);
    let strip = (1..=3)
        .map(|i| (-0.02 * i as f64).exp() * (curve.futures_price(i as f64) - 79.0))
        .sum::<f64>();
    assert!((value - strip).abs() < 1e-10);
    let storage = GasStorageSpec {
        decision_times: vec![1.0, 2.0, 3.0],
        max_capacity: 10.0,
        initial_inventory: 5.0,
        max_injection_rate: 5.0,
        max_withdrawal_rate: 5.0,
        injection_loss: 0.0,
        withdrawal_loss: 0.0,
        injection_cost: 0.0,
        withdrawal_cost: 0.0,
        inventory_grid_points: 10,
    };
    let low = price_gas_storage(&storage, &curve, 1.0, 0.1, 0.02);
    let high = price_gas_storage(&storage, &curve, 1.0, 0.5, 0.02);
    assert!(low.is_finite() && high.is_finite());
}

#[test]
fn mandatory_swing_and_take_or_pay_share_the_live_strip() {
    let curve = CommodityFuturesCurve::new(vec![0., 1e-8, 1.], vec![95., 100., 100.]).unwrap();
    for (times, count, strip, kappa) in [
        (vec![1., 1. + 1e-11], 2, 20., 0.2),
        (vec![1., 1. + f64::EPSILON], 2, 20., 0.2),
        (vec![2., 1., 1., 1. + 1e-11], 3, 30., 0.2),
        (vec![-1., 0., 1.], 2, 15., 0.2),
        (vec![-1.], 0, 0., 0.2),
        (vec![2.], 1, 10., f64::MAX),
    ] {
        let swing = SwingOptionSpec {
            exercise_times: times.clone(),
            strike: 90.,
            unit_volume: 1.,
            min_exercises: count,
            max_exercises: 3,
            is_call: true,
        };
        let take = TakeOrPayContractSpec {
            decision_times: times,
            strike: 90.,
            daily_min_qty: 1.,
            daily_max_qty: 1.,
            cumulative_min_qty: count as f64,
            cumulative_max_qty: count as f64,
            shortfall_penalty_rate: 1.,
            daily_discretization_steps: 1,
        };
        let value = price_take_or_pay_contract(&take, &curve, kappa, 0., 0.);
        assert!((value.npv - strip).abs() < 1e-10);
        assert!((value.min_take_swap_npv - strip).abs() < 1e-10);
        if count > 0 {
            assert!(price_swing_option(&swing, &curve, kappa, 0., 0., usize::MAX).is_nan());
        }
        for steps in [1, 3] {
            let value = price_swing_option(&swing, &curve, kappa, 0., 0., steps);
            assert!((value - strip).abs() < 1e-10);
        }
    }
}

#[test]
fn infeasible_daily_minima_cannot_silently_price_as_valid_positions() {
    let curve = CommodityFuturesCurve::new(vec![1.], vec![80.]).unwrap();
    let mut swing = SwingOptionSpec {
        exercise_times: vec![1., 1.],
        strike: 90.,
        unit_volume: 1.,
        min_exercises: 2,
        max_exercises: 2,
        is_call: true,
    };
    assert!(price_swing_option(&swing, &curve, 0., 0., 0., 1).is_nan());
    swing.exercise_times.push(2.);
    swing.max_exercises = 1;
    assert!(price_swing_option(&swing, &curve, 0., 0., 0., 1).is_nan());

    let mut contract = TakeOrPayContractSpec {
        decision_times: vec![1.],
        strike: 90.,
        daily_min_qty: 2.,
        daily_max_qty: 1.,
        cumulative_min_qty: 1.,
        cumulative_max_qty: 3.,
        shortfall_penalty_rate: 1.,
        daily_discretization_steps: 1,
    };
    assert!(
        price_take_or_pay_contract(&contract, &curve, 0., 0., 0.)
            .npv
            .is_nan()
    );
    contract.daily_max_qty = 2.;
    contract.cumulative_min_qty = f64::NAN;
    assert!(
        price_take_or_pay_contract(&contract, &curve, 0., 0., 0.)
            .npv
            .is_nan()
    );
}

#[test]
fn take_or_pay_cumulative_limit_is_independent_of_quantity_units() {
    let curve = CommodityFuturesCurve::new(vec![0.5, 1.], vec![120., 130.]).unwrap();
    for scale in [1., 1e-10, 1e-14, 1e120] {
        let mut take = TakeOrPayContractSpec {
            decision_times: vec![0.5, 1.],
            strike: 100.,
            daily_min_qty: 0.,
            daily_max_qty: scale,
            cumulative_min_qty: scale,
            cumulative_max_qty: scale,
            shortfall_penalty_rate: 40.,
            daily_discretization_steps: 3,
        };
        let price = |s: &TakeOrPayContractSpec| {
            price_take_or_pay_contract(s, &curve, 0.7, 0., 0.).npv / scale
        };
        assert!(
            (price(&take) - 30.).abs() < 1e-12,
            "{scale} {}",
            price(&take)
        );
        take.strike = 160.;
        assert!((price(&take) + 30.).abs() < 1e-12);
        take.daily_min_qty = scale;
        assert!(price(&take).is_nan());
        take.cumulative_max_qty = 2. * scale;
        assert!((price(&take) + 70.).abs() < 1e-12);
    }
}

#[test]
fn irregular_swing_grid_preserves_forward_price_monotonicity() {
    let times = vec![0.5, 0.6, 1.6];
    for (f1, f2, f3, is_call) in [(105., 90., 90., true), (90., 100., 95., false)] {
        let spec = SwingOptionSpec {
            exercise_times: times.clone(),
            strike: 100.,
            unit_volume: 1.,
            min_exercises: 0,
            max_exercises: 1,
            is_call,
        };
        let price = |f| {
            let curve = CommodityFuturesCurve::new(times.clone(), vec![f1, f, f3]).unwrap();
            price_swing_option(&spec, &curve, 1., 0.1, 0., 1)
        };
        let sign = if is_call { 1. } else { -1. };
        assert!(sign * (price(f2 + 0.01) - price(f2)) >= -1e-12);
    }
}

#[test]
fn storage_time_and_inventory_limits_hold_at_small_scales() {
    let curve = CommodityFuturesCurve::new(vec![1.], vec![100.]).unwrap();
    for (times, capacity, rate, expected) in [
        (vec![1e-9], 1., 2., 2e-7),
        (vec![0.25, 0.5], 1e-14, 0., 0.),
        // Splitting the same hour into uneven intervals cannot change the
        // amount of initial inventory that can be sold at a constant price.
        (vec![0.1, 1.], 2., 1., 100.),
        (vec![0.9, 1.], 2., 1., 100.),
        (vec![0.2, 0.3, 1.], 2., 1., 100.),
    ] {
        let gas = GasStorageSpec {
            decision_times: times.clone(),
            max_capacity: capacity,
            initial_inventory: capacity,
            max_injection_rate: 0.,
            max_withdrawal_rate: rate,
            injection_loss: 0.,
            withdrawal_loss: 0.,
            injection_cost: 0.,
            withdrawal_cost: 0.,
            inventory_grid_points: 4,
        };
        let battery = BessSpec {
            decision_times: times,
            energy_capacity_mwh: capacity,
            initial_soc_mwh: capacity,
            max_charge_mw: 0.,
            max_discharge_mw: rate,
            charge_efficiency: 1.,
            discharge_efficiency: 1.,
            cycle_degradation_cost: 0.,
            ancillary_reserve_rate: 0.,
            soc_grid_points: 4,
        };
        let g = price_gas_storage(&gas, &curve, 0.5, 0., 0.);
        let b = price_bess_arbitrage_dp(&battery, &curve, 0.5, 0., 0.);
        for value in [g, b.total_npv, b.intrinsic_npv] {
            assert!(
                (value - expected).abs() < 1e-18 + 1e-14 * expected,
                "{value} vs {expected}"
            );
        }
    }
}

#[test]
fn zero_volatility_battery_uses_exact_intrinsic_value() {
    let curve = CommodityFuturesCurve::new(vec![0.25, 0.5], vec![100., 100.]).unwrap();
    let spec = BessSpec {
        decision_times: vec![0.25, 0.5],
        energy_capacity_mwh: 1.,
        initial_soc_mwh: 1.,
        max_charge_mw: 4.,
        max_discharge_mw: 4.,
        charge_efficiency: 1.,
        discharge_efficiency: 1.,
        cycle_degradation_cost: 0.,
        ancillary_reserve_rate: 0.,
        soc_grid_points: 4,
    };
    let price = price_bess_arbitrage_dp(&spec, &curve, 1., 0., 0.);
    assert!((price.total_npv - 100.).abs() < 1e-12);
    assert_eq!(price.intrinsic_npv, price.total_npv);
    assert_eq!(price.extrinsic_optionality, 0.);
}

#[test]
fn degradation_cost_is_paid_once_per_mwh_moved_in_either_direction() {
    let s = BessAnalyticalSdpDegradationStorageSpec {
        energy_capacity_mwh: 10.,
        max_power_mw: 3.,
        initial_soc_fraction: 0.,
        min_soc_fraction: 0.,
        max_soc_fraction: 1.,
        charge_efficiency: 0.8,
        discharge_efficiency: 0.9,
        battery_capex_usd: 100_000.,
        rated_cycle_life: 2_500.,
        peak_mean_price_mwh: 90.,
        offpeak_mean_price_mwh: 40.,
        price_volatility_mwh: 0.,
        horizon_days: 1,
        discount_rate_annual: 0.,
    };
    let v = evaluate_bess_analytical_sdp_degradation_storage(&s);
    let cost = v.marginal_degradation_cost_per_mwh;
    let water = v.shadow_water_value_per_mwh;
    assert_eq!(cost, 2.);
    assert_eq!(v.gross_arbitrage_without_degradation_usd, 310.);
    assert_eq!(v.total_bess_npv_usd, 270.);
    assert_eq!(v.expected_daily_net_arbitrage_usd, v.total_bess_npv_usd);
    let exhausted = evaluate_bess_analytical_sdp_degradation_storage(
        &BessAnalyticalSdpDegradationStorageSpec {
            rated_cycle_life: 0.,
            ..s
        },
    );
    assert_eq!(exhausted.expected_daily_net_arbitrage_usd, 0.);
    assert_eq!(exhausted.expected_annual_equivalent_cycles, 0.);
    assert!((v.optimal_charge_threshold_price / s.charge_efficiency + cost - water).abs() < 1e-12);
    assert!(
        (v.optimal_discharge_threshold_price * s.discharge_efficiency - cost - water).abs() < 1e-12
    );

    // A power-limited 2 MWh dispatch uses one fifth of a 10 MWh rated cycle.
    let mut partial = s;
    partial.max_power_mw = 0.5;
    partial.horizon_days = 365;
    let v = evaluate_bess_analytical_sdp_degradation_storage(&partial);
    assert_eq!(v.expected_annual_equivalent_cycles, 73.);
    assert_eq!(v.marginal_degradation_cost_per_mwh, cost);
    assert_eq!(
        v.gross_arbitrage_without_degradation_usd - v.total_bess_npv_usd,
        73. * 40.
    );
    partial.peak_mean_price_mwh = partial.offpeak_mean_price_mwh;
    let idle = evaluate_bess_analytical_sdp_degradation_storage(&partial);
    assert_eq!(idle.total_bess_npv_usd, 0.);
    assert_eq!(idle.gross_arbitrage_without_degradation_usd, 0.);
    assert_eq!(idle.expected_annual_equivalent_cycles, 0.);

    // Water is the value of a stored MWh. At equilibrium the purchase cost
    // and sale proceeds both equal 50 per stored MWh.
    partial.initial_soc_fraction = 0.5;
    partial.discharge_efficiency = 0.8;
    partial.peak_mean_price_mwh = 62.5;
    partial.battery_capex_usd = 0.;
    let existing = evaluate_bess_analytical_sdp_degradation_storage(&partial);
    assert_eq!(existing.shadow_water_value_per_mwh, 50.);
    assert_eq!(existing.total_bess_npv_usd, 250.);
    assert_eq!(existing.hysteresis_deadband_width, 22.5);
}

#[test]
fn rolling_storage_hedge_cannot_sell_rounded_or_reused_inventory() {
    let mut spec = WarinBaeuerleStorageRollingHedgeSpec {
        forward_curve: vec![100.],
        decision_times: vec![1.],
        max_capacity: 10.,
        initial_inventory: 0.6,
        max_injection_step: 0.,
        max_withdrawal_step: 1.,
        injection_loss_fraction: 0.,
        spot_ou_volatility: 0.,
        spot_ou_mean_reversion: 0.5,
        discount_rate: 0.,
    };
    let value = |s: &WarinBaeuerleStorageRollingHedgeSpec| {
        evaluate_warin_baeuerle_storage_rolling_hedge(s).static_intrinsic_value
    };
    assert!((value(&spec) - 60.).abs() < 1e-12);
    spec.forward_curve = vec![100.; 5];
    spec.decision_times = vec![1., 2., 3., 4., 5.];
    spec.initial_inventory = 1.;
    spec.max_withdrawal_step = 0.4;
    assert!((value(&spec) - 100.).abs() < 1e-12);
    spec.max_withdrawal_step = 0.;
    assert_eq!(value(&spec), 0.);
    spec.forward_curve = vec![40., 100.];
    spec.decision_times = vec![0.5, 1.];
    spec.initial_inventory = 0.2;
    spec.max_injection_step = 1.4;
    spec.max_withdrawal_step = 0.6;
    // Only 0.4 more units can be sold on the expensive date.
    assert!((value(&spec) - (60. - 16.)).abs() < 1e-12);
    spec.forward_curve = vec![-100.];
    spec.decision_times = vec![1.];
    spec.injection_loss_fraction = 0.1;
    spec.initial_inventory = spec.max_capacity;
    // At full capacity, a crossed spread cannot fund a same-date round trip.
    assert_eq!(value(&spec), 0.);
}

#[test]
fn gas_storage_terminal_decisions_have_value() {
    let curve = CommodityFuturesCurve::from_futures_pillars(
        vec![1.0, 2.0],
        &[50.0, 100.0],
        SeasonalParams {
            a1: 0.0,
            b1: 0.0,
            a2: 0.0,
            b2: 0.0,
        },
    );
    let base = GasStorageSpec {
        decision_times: vec![1.0, 2.0],
        max_capacity: 10.0,
        initial_inventory: 0.0,
        max_injection_rate: 10.0,
        max_withdrawal_rate: 10.0,
        injection_loss: 0.0,
        withdrawal_loss: 0.0,
        injection_cost: 0.0,
        withdrawal_cost: 0.0,
        inventory_grid_points: 10,
    };
    assert!(price_gas_storage(&base, &curve, 1.0, 0.1, 0.02) > 0.0);
    let one = GasStorageSpec {
        decision_times: vec![1.0],
        initial_inventory: 5.0,
        ..base
    };
    assert!(price_gas_storage(&one, &curve, 1.0, 0.1, 0.02) > 0.0);
}

mod ou_integral_tests {
    use ql_ad::{Dual, Dual2, Real};
    use ql_commodities::GibsonSchwartz2F;

    fn ou_integrals<T: Real>(kappa: T, t: T) -> [T; 2] {
        let mut model = GibsonSchwartz2F {
            spot: T::one(),
            convenience_yield0: T::zero(),
            rate: T::zero(),
            kappa,
            alpha_rn: T::zero(),
            sigma_spot: T::zero(),
            sigma_cy: T::one(),
            rho: T::zero(),
        };
        let cy_futures = model.futures_price(t);
        model.sigma_spot = T::one();
        model.rho = T::from_f64(-0.5);
        // 2 ln(F_cy) = int_b2; 2 ln(F_cross / F_cy) = int_b avoids
        // subtracting separately rounded logarithms.
        [
            (model.futures_price(t) / cy_futures).ln() * 2.0,
            cy_futures.ln() * 2.0,
        ]
    }

    fn gauss32() -> Vec<(f64, f64)> {
        (0..32)
            .map(|i| {
                let mut z = (std::f64::consts::PI * (i as f64 + 0.75) / 32.5).cos();
                let mut derivative = 0.0;
                for _ in 0..10 {
                    let (mut p0, mut p1) = (1.0, z);
                    for k in 2..=32 {
                        (p0, p1) = (
                            p1,
                            ((2 * k - 1) as f64 * z * p1 - (k - 1) as f64 * p0) / k as f64,
                        );
                    }
                    derivative = 32.0 * (z * p1 - p0) / (z * z - 1.0);
                    z -= p1 / derivative;
                }
                (
                    (1.0 + z) * 0.5,
                    1.0 / ((1.0 - z * z) * derivative * derivative),
                )
            })
            .collect()
    }

    // Differentiate under the nested time integral, independently of quotients.
    fn integral_jets(kappa: f64, nodes: &[(f64, f64)]) -> [[f64; 3]; 2] {
        let mut out = [[0.0; 3]; 2];
        for &(u, weight) in nodes {
            let mut b = [0.0; 3];
            for &(z, wz) in nodes {
                let v = u * z;
                let e = (-kappa * v).exp() * u * wz;
                b[0] += e;
                b[1] -= v * e;
                b[2] += v * v * e;
            }
            let b2 = [
                b[0] * b[0],
                2.0 * b[0] * b[1],
                2.0 * (b[1] * b[1] + b[0] * b[2]),
            ];
            for j in 0..3 {
                out[0][j] += weight * b[j];
                out[1][j] += weight * b2[j];
            }
        }
        out
    }

    #[test]
    fn gibson_schwartz_ou_integrals_and_futures_oracle() {
        let oracle = integral_jets(1.0, &gauss32());
        let [b, b2] = ou_integrals(1.0, 1.0);
        assert!((b - 1.0 / std::f64::consts::E).abs() < 2e-16);
        assert!((b2 - 0.16809124072457832).abs() < 2e-16);
        assert!((b - oracle[0][0]).abs() < 5e-16);
        assert!((b2 - oracle[1][0]).abs() < 5e-16);
        let model = GibsonSchwartz2F {
            spot: 100.0,
            convenience_yield0: 0.02,
            rate: 0.03,
            kappa: 1.0,
            alpha_rn: 0.02,
            sigma_spot: 0.2,
            sigma_cy: 0.1,
            rho: 0.0,
        };
        assert!((model.futures_price(1.0) - 101.0899426845891).abs() < 3e-14);
    }

    #[test]
    fn gibson_schwartz_ou_integral_jets_are_c2_at_cutoffs() {
        let nodes = gauss32();
        let mut residual = 0.0_f64;
        for boundary in [0.0_f64, -1e-5, 1e-5, -1e-4, 1e-4, -0.5, 0.5, 1.0] {
            let mut previous: Option<[[f64; 3]; 2]> = None;
            for kappa in [boundary.next_down(), boundary, boundary.next_up()] {
                let oracle = integral_jets(kappa, &nodes);
                let k = Dual2::<1>::variable(kappa, 0);
                let one = Dual2::from_value(1.0);
                let second = ou_integrals(k, one);
                let k = Dual::<1>::variable(kappa, 0);
                let one = Dual::from_value(1.0);
                let first = ou_integrals(k, one);
                let scalar = ou_integrals(kappa, 1.0);
                let jets = second.map(|x| [x.val, x.d1[0], x.d2[0][0]]);
                for i in 0..2 {
                    for j in 0..3 {
                        residual = residual.max((jets[i][j] - oracle[i][j]).abs());
                        assert!(
                            (jets[i][j] - oracle[i][j]).abs() < 2e-12,
                            "k={kappa}, integral={i}, order={j}: {} vs {}",
                            jets[i][j],
                            oracle[i][j]
                        );
                        if let Some(prev) = previous {
                            assert!((jets[i][j] - prev[i][j]).abs() < 3e-12);
                        }
                    }
                    assert!((first[i].val - oracle[i][0]).abs() < 2e-13);
                    assert!((first[i].d[0] - oracle[i][1]).abs() < 2e-13);
                    assert!((scalar[i] - oracle[i][0]).abs() < 2e-13);
                }
                previous = Some(jets);
            }
        }
        println!("OU antiderivative maximum jet residual={residual:e}");
    }
}

#[test]
fn mrjd_zero_reversion_compensator_keeps_second_jet() {
    use ql_ad::{Dual2, Real};
    use ql_commodities::{HikspoorsJaimungalMrjdSpec, price_hikspoors_jaimungal_mrjd_commodity};
    type D = Dual2<1>;
    let c = D::from_value;
    let k = D::variable(0.0, 0);
    let s = HikspoorsJaimungalMrjdSpec {
        x0: c(0.2),
        y0: c(4.0),
        j0_spike: c(0.03),
        seasonal_phi: c(0.0),
        kappa_x: c(0.0),
        sigma_x: c(0.1),
        mu_y_rn: c(0.0),
        sigma_y: c(0.05),
        rho_xy: c(0.1),
        kappa_j_spike: k,
        jump_intensity: c(0.3),
        mean_jump_size: c(0.2),
        option_expiry: c(0.5),
        futures_maturity: c(1.0),
        strike: c(65.0),
        risk_free_rate: c(0.01),
        is_call: true,
    };
    let got = price_hikspoors_jaimungal_mrjd_commodity(&s);
    // lambda integral A exp(-k u)/(1 + A (1-exp(-k u))) du, A=1/4.
    let comp = c(0.075) - k * (0.3 * 0.25 * 1.25 / 2.0) + k * k * (0.3 * 0.25 * 1.25 * 1.5 / 6.0);
    let expected = got.no_spike_futures_price * (s.j0_spike * (-k).exp() + comp).exp();
    assert!((got.futures_price.val - expected.val).abs() < 2e-13);
    assert!((got.futures_price.d1[0] - expected.d1[0]).abs() < 2e-13);
    assert!((got.futures_price.d2[0][0] - expected.d2[0][0]).abs() < 2e-12);
}

#[test]
fn futures_curve_rejects_nonfinite_ad_lanes_without_panicking() {
    use ql_ad::Dual;
    use ql_commodities::CommodityFuturesCurve;

    let bad_pillar = Dual::<1> {
        val: 75.0,
        d: [f64::NAN],
    };
    assert!(
        CommodityFuturesCurve::new(vec![0.5, 1.0], vec![bad_pillar, Dual::from_value(76.0)])
            .is_err()
    );
    assert!(
        CommodityFuturesCurve::new_typed(
            vec![0.5, 1.0],
            vec![
                Dual::<1> {
                    val: 75.0,
                    d: [f64::INFINITY]
                },
                Dual::from_value(76.0),
            ],
        )
        .is_err()
    );
    let curve = CommodityFuturesCurve::new(
        vec![0.5, 1.0],
        vec![Dual::<1>::from_value(75.0), Dual::from_value(76.0)],
    )
    .unwrap();
    let bad_t = Dual::<1> {
        val: 0.75,
        d: [f64::NAN],
    };
    assert!(curve.futures_price(bad_t).val.is_nan());
    let tiny = Dual::<1>::variable(1e-310, 0);
    assert!(CommodityFuturesCurve::new_typed(vec![1.], vec![tiny]).is_err());

    let guard = TapeScope::guard();
    let price = TapeScope::with_active(|t| t.input(80.));
    let before = TapeScope::with_active(|t| t.len());
    assert!(CommodityFuturesCurve::new_typed(vec![1., f64::MAX], vec![price; 2]).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    drop(guard.stop());
}

#[test]
fn kirk_negative_strike_symmetry_continuity_and_three_leg_small_negative_weight() {
    use ql_commodities::{
        ThreeLegSpreadOptionSpec, kirk_spread_option, kirk_spread_option_dated,
        price_three_leg_spread_option,
    };
    use ql_instruments::OptionType;

    // Negative strike K < -F2 is finite, obeys swap symmetry and put-call parity.
    let call_neg = kirk_spread_option(
        50.0,
        40.0,
        -45.0,
        0.30,
        0.30,
        0.5,
        0.03,
        1.0,
        OptionType::Call,
    );
    let put_neg = kirk_spread_option(
        50.0,
        40.0,
        -45.0,
        0.30,
        0.30,
        0.5,
        0.03,
        1.0,
        OptionType::Put,
    );
    let put_swapped = kirk_spread_option(
        40.0,
        50.0,
        45.0,
        0.30,
        0.30,
        0.5,
        0.03,
        1.0,
        OptionType::Put,
    );
    assert!(call_neg.is_finite() && call_neg > 0.0);
    assert!((call_neg - put_swapped).abs() < 1e-14);
    let df = (-0.03_f64).exp();
    assert!(((call_neg - put_neg) - df * (50.0 - 40.0 - (-45.0))).abs() < 1e-12);

    // No pole or discontinuity across K = -F2 in either Kirk pricer, and continuous at K = 0.
    let left_d = kirk_spread_option_dated(
        50.0,
        40.0,
        -40.001,
        0.30,
        0.30,
        0.0,
        1.0,
        1.0,
        1.0,
        OptionType::Put,
    )
    .unwrap();
    let right_d = kirk_spread_option_dated(
        50.0,
        40.0,
        -39.999,
        0.30,
        0.30,
        0.0,
        1.0,
        1.0,
        1.0,
        OptionType::Put,
    )
    .unwrap();
    assert!(
        (right_d - left_d).abs() < 1e-4,
        "pole across K=-F2: left={left_d}, right={right_d}"
    );
    let left_s = kirk_spread_option(
        50.0,
        40.0,
        -40.001,
        0.30,
        0.30,
        0.0,
        0.0,
        1.0,
        OptionType::Put,
    );
    let right_s = kirk_spread_option(
        50.0,
        40.0,
        -39.999,
        0.30,
        0.30,
        0.0,
        0.0,
        1.0,
        OptionType::Put,
    );
    assert!((left_s - left_d).abs() < 1e-14 && (right_s - right_d).abs() < 1e-14);

    let k_neg0 = kirk_spread_option(
        50.0,
        40.0,
        -1e-9,
        0.30,
        0.25,
        0.4,
        0.02,
        1.0,
        OptionType::Call,
    );
    let k_zero = kirk_spread_option(
        50.0,
        40.0,
        0.0,
        0.30,
        0.25,
        0.4,
        0.02,
        1.0,
        OptionType::Call,
    );
    let k_pos0 = kirk_spread_option(
        50.0,
        40.0,
        1e-9,
        0.30,
        0.25,
        0.4,
        0.02,
        1.0,
        OptionType::Call,
    );
    assert!((k_neg0 - k_zero).abs() < 1e-8 && (k_pos0 - k_zero).abs() < 1e-8);

    // Three-leg spread classifies small negative leg 3 (-5e-5) into the short bucket cleanly.
    let eval_3leg = |w3: f64| {
        price_three_leg_spread_option(&ThreeLegSpreadOptionSpec {
            forward1: 80.0,
            forward2: 30.0,
            forward3: 50.0,
            weight1: 1.0,
            weight2: -1.5,
            weight3: w3,
            strike: 20.0,
            vol1: 0.30,
            vol2: 0.25,
            vol3: 0.40,
            rho12: 0.5,
            rho13: 0.2,
            rho23: 0.3,
            rate: 0.02,
            expiry: 1.0,
            option_type: OptionType::Call,
        })
    };
    let p_above = eval_3leg(-5e-5);
    let p_below = eval_3leg(-1.5e-4);
    assert!(p_above.is_finite() && p_below.is_finite());
    assert!(
        (p_above - p_below).abs() < 0.01,
        "discontinuity across w3=-1e-4: {p_above} vs {p_below}"
    );
    assert!(p_above > p_below);
}

#[test]
fn three_leg_positive_basket_kirk_zero_denom_and_apo_zero_vol_dual2_tape() {
    use ql_ad::{Dual2, Real, TapeScope, TapeVar};
    use ql_commodities::{
        CommodityApoSpec, ThreeLegSpreadOptionSpec, kirk_spread_option,
        price_commodity_apo_moment_matching, price_three_leg_spread_option,
    };
    use ql_instruments::OptionType;

    // 1. Positive-weight 3-leg basket (0.5*100 + 0.5*100 + 0 - 90)^+ must NOT negate weight2.
    let make_basket = |w3: f64| {
        price_three_leg_spread_option(&ThreeLegSpreadOptionSpec {
            forward1: 100.0,
            forward2: 100.0,
            forward3: 100.0,
            weight1: 0.5,
            weight2: 0.5,
            weight3: w3,
            strike: 90.0,
            vol1: 0.20,
            vol2: 0.20,
            vol3: 0.20,
            rho12: 0.5,
            rho13: 0.5,
            rho23: 0.5,
            rate: 0.0,
            expiry: 1.0,
            option_type: OptionType::Call,
        })
    };
    let basket_px = make_basket(0.0);
    // Exact lognormal basket call with F=100, K=90, sigma = sqrt(0.25*0.04 + 0.25*0.04 + 0.25*0.04) = sqrt(0.03).
    let expected_px = ql_vol::black76_price(100.0, 90.0, 0.03_f64.sqrt(), 1.0, 1.0, true);
    assert!(
        (basket_px - expected_px).abs() < 1e-12,
        "positive 3-leg basket px={basket_px} expected={expected_px}"
    );
    assert!(basket_px > 12.0, "basket_px={basket_px}");
    // Continuous across w3 = -1e-4 with positive w1, w2.
    let b_below = make_basket(-1.5e-4);
    let b_above = make_basket(-5.0e-5);
    assert!(
        (b_above - b_below).abs() < 0.02,
        "jump across w3=-1e-4: below={b_below} above={b_above}"
    );

    // 2. kirk_spread_option with g2 + k == 0 returns exact discounted intrinsic (no 0/0 NaN).
    let k_zero_den_call =
        kirk_spread_option(100.0, 0.0, 0.0, 0.2, 0.2, 0.5, 0.02, 1.0, OptionType::Call);
    let expected_call = 100.0 * (-0.02_f64).exp();
    assert!(
        (k_zero_den_call - expected_call).abs() < 1e-13,
        "got={k_zero_den_call} expected={expected_call}"
    );
    let k_zero_den_put =
        kirk_spread_option(100.0, 0.0, 0.0, 0.2, 0.2, 0.5, 0.02, 1.0, OptionType::Put);
    assert_eq!(k_zero_den_put, 0.0);
    // Dual2 lane on f1 stays finite and matches exact discounted delta.
    let k_d2 = kirk_spread_option(
        Dual2::<1>::variable(100.0, 0),
        Dual2::from_value(0.0),
        Dual2::from_value(0.0),
        Dual2::from_value(0.2),
        Dual2::from_value(0.2),
        Dual2::from_value(0.5),
        Dual2::from_value(0.02),
        Dual2::from_value(1.0),
        OptionType::Call,
    );
    assert!(k_d2.all_lanes_finite());
    assert!((k_d2.val - expected_call).abs() < 1e-13);
    assert!((k_d2.d1[0] - (-0.02_f64).exp()).abs() < 1e-14);
    assert!(k_d2.d2[0][0].abs() < 1e-14);

    // 3. price_commodity_apo_moment_matching at vol == 0 on Dual2 and TapeVar has no sqrt(0) NaN/Inf.
    let apo_d2 = price_commodity_apo_moment_matching(&CommodityApoSpec {
        forward_prices: vec![Dual2::<1>::from_value(100.0)],
        fixing_times: vec![1.0],
        vols: vec![Dual2::variable(0.0, 0)],
        weights: vec![1.0],
        decorrelation_decay: Dual2::from_value(0.0),
        strike: Dual2::from_value(95.0),
        rate: Dual2::from_value(0.02),
        pay_time: 1.0,
        notional: Dual2::from_value(1.0),
        option_type: OptionType::Call,
    });
    assert!(apo_d2.npv.all_lanes_finite());
    assert!(apo_d2.effective_vol.all_lanes_finite());
    assert!((apo_d2.npv.val - 5.0 * (-0.02_f64).exp()).abs() < 1e-13);
    assert_eq!(apo_d2.npv.d1[0], 0.0);
    assert_eq!(apo_d2.npv.d2[0][0], 0.0);

    let guard = TapeScope::guard();
    let v_tv = TapeScope::with_active(|t| t.input(0.0));
    let apo_tv = price_commodity_apo_moment_matching(&CommodityApoSpec {
        forward_prices: vec![TapeVar::from_f64(100.0)],
        fixing_times: vec![1.0],
        vols: vec![v_tv],
        weights: vec![1.0],
        decorrelation_decay: TapeVar::from_f64(0.0),
        strike: TapeVar::from_f64(95.0),
        rate: TapeVar::from_f64(0.02),
        pay_time: 1.0,
        notional: TapeVar::from_f64(1.0),
        option_type: OptionType::Call,
    });
    let grad = TapeScope::gradient_from(apo_tv.npv);
    let dv = grad.gradient(v_tv);
    assert!(dv.is_finite() && dv == 0.0, "TapeVar d(npv)/dvol={dv}");
    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}

#[test]
fn schwartz_smith_active_clamp_ift_zeroes_clamped_sensitivity_and_matches_fd() {
    use ql_commodities::{CalibratedSchwartzSmith2F, SchwartzSmith2F};

    // Generate 6 quotes from a model whose correlation `rho = 0.995 + 1e-8` lies strictly
    // beyond the upper box clamp `0.995`. The constrained optimizer pins `rho == 0.995`
    // identically (active inequality constraint with residual well below tolerance), and
    // stays pinned at `0.995` across small ±h quote bumps.
    let truth = SchwartzSmith2F {
        chi0: 0.12,
        xi0: 4.10,
        kappa: 1.40,
        sigma_chi: 0.32,
        mu_xi: 0.01,
        sigma_xi: 0.18,
        rho: 0.995 + 1e-7,
    };
    let fut_times = [0.25, 1.0, 3.0];
    let opt_times = [0.5, 1.0, 1.5];
    let opt_mats = [0.75, 1.5, 3.0];
    let fut_quotes: Vec<f64> = fut_times.iter().map(|&t| truth.futures_price(t)).collect();
    let var_quotes: Vec<f64> = opt_times
        .iter()
        .zip(opt_mats)
        .map(|(&to, tf)| truth.log_futures_variance(to, tf))
        .collect();

    let init = SchwartzSmith2F {
        chi0: 0.10,
        xi0: 4.05,
        kappa: 1.30,
        sigma_chi: 0.30,
        mu_xi: 0.01,
        sigma_xi: 0.17,
        rho: 0.95,
    };

    let cal = CalibratedSchwartzSmith2F::calibrate(
        &fut_times,
        &fut_quotes,
        &opt_times,
        &opt_mats,
        &var_quotes,
        init,
    )
    .unwrap();
    assert!(
        (cal.model.rho - 0.995).abs() < 1e-12,
        "expected rho actively clamped at 0.995, got {}",
        cal.model.rho
    );

    // Active-set KKT projection must emit identically zero sensitivity for clamped rho (index 5).
    let d_rho_dq = cal.sensitivity.vjp(&[0.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
    for (j, &g) in d_rho_dq.iter().enumerate() {
        assert_eq!(
            g, 0.0,
            "clamped rho sensitivity to quote {j} must be 0, got {g}"
        );
    }

    // Active-set reduced IFT delta for held-out futures maturity t = 2.0 matches
    // bump-and-recalibrate central FD while rho stays pinned on the clamp!
    let (f2, delta_q) = cal.futures_price_and_quote_delta(2.0);
    assert!(f2.is_finite() && delta_q.iter().all(|x| x.is_finite()));
    let h = 1e-8;
    let mut checked_bumps = 0usize;
    for j in 0..fut_quotes.len() {
        let mut f_up = fut_quotes.clone();
        f_up[j] += h;
        let mut f_dn = fut_quotes.clone();
        f_dn[j] -= h;
        let cu = CalibratedSchwartzSmith2F::calibrate(
            &fut_times,
            &f_up,
            &opt_times,
            &opt_mats,
            &var_quotes,
            cal.model,
        )
        .unwrap();
        let cd = CalibratedSchwartzSmith2F::calibrate(
            &fut_times,
            &f_dn,
            &opt_times,
            &opt_mats,
            &var_quotes,
            cal.model,
        )
        .unwrap();
        if cu.model.rho >= 0.995 - 1e-12 && cd.model.rho >= 0.995 - 1e-12 {
            let fd = (cu.futures_price(2.0) - cd.futures_price(2.0)) / (2.0 * h);
            assert!(
                (delta_q[j] - fd).abs() < 2e-2 * fd.abs().max(1.0),
                "futures quote {j}: IFT={} vs fd={fd}",
                delta_q[j]
            );
            checked_bumps += 1;
        }
    }
    assert!(
        checked_bumps >= 2,
        "expected clamped FD bumps to stay pinned at 0.995"
    );
}

#[test]
fn weighted_apo_matches_a_single_future_in_arbitrary_price_and_weight_units() {
    for (forward, vol, weight) in [
        (1e-12, 0.2, 1.),
        (100., 1e-9, 1.),
        (100., 1e-200, 1e-20),
        (100., 0.2, 1e308),
    ] {
        let p = price_commodity_apo_moment_matching(&CommodityApoSpec {
            forward_prices: vec![forward; 2],
            fixing_times: vec![1.; 2],
            vols: vec![vol; 2],
            weights: vec![weight; 2],
            decorrelation_decay: 0.,
            strike: forward,
            rate: 0.,
            pay_time: 1.,
            notional: 1.,
            option_type: OptionType::Call,
        });
        let expected = ql_vol::black76_undiscounted(forward, forward, vol, 1., true);
        assert!((p.npv / expected - 1.).abs() < 1e-13);
        assert!((p.effective_vol / vol - 1.).abs() < 1e-13);
        assert_eq!(p.first_moment, forward);
    }
}

#[test]
fn gas_and_battery_recover_an_off_grid_withdrawal_schedule() {
    // At most three units can reach the last, most expensive date.
    // The optimal policy sells 3 early, buys 2, then sells 3.
    let times = vec![1., 2., 3.];
    let curve = CommodityFuturesCurve::new(times.clone(), vec![70., 20., 90.]).unwrap();
    let gas = GasStorageSpec {
        decision_times: times.clone(),
        max_capacity: 10.,
        initial_inventory: 4.,
        max_injection_rate: 2.,
        max_withdrawal_rate: 3.,
        injection_loss: 0.,
        withdrawal_loss: 0.,
        injection_cost: 0.,
        withdrawal_cost: 0.,
        inventory_grid_points: 2,
    };
    let battery = BessSpec {
        decision_times: times,
        energy_capacity_mwh: 10.,
        initial_soc_mwh: 4.,
        max_charge_mw: 2.,
        max_discharge_mw: 3.,
        charge_efficiency: 1.,
        discharge_efficiency: 1.,
        cycle_degradation_cost: 0.,
        ancillary_reserve_rate: 0.,
        soc_grid_points: 2,
    };
    for sigma in [0., 1e-5] {
        let g = price_gas_storage(&gas, &curve, 0., sigma, 0.);
        let b = price_bess_arbitrage_dp(&battery, &curve, 0., sigma, 0.);
        for v in [g, b.total_npv, b.intrinsic_npv] {
            assert!((v - 440.).abs() < 1e-10, "storage {v}");
        }
    }
    let low = BessSpec {
        decision_times: vec![1.],
        initial_soc_mwh: 1.,
        discharge_efficiency: 0.05,
        ..battery
    };
    let v = price_bess_arbitrage_dp(&low, &curve, 0., 0., 0.);
    assert!((v.total_npv - 3.5).abs() < 1e-12);
}

#[test]
fn rolling_storage_zero_spread_tie_has_no_round_trip_loss_risk() {
    let c = Dual::<1>::from_value;
    let s = WarinBaeuerleStorageRollingHedgeSpec {
        forward_curve: vec![c(100.)],
        decision_times: vec![c(1.)],
        max_capacity: c(5.),
        initial_inventory: c(0.),
        max_injection_step: c(1.),
        max_withdrawal_step: c(1.),
        injection_loss_fraction: Dual::variable(0., 0),
        spot_ou_volatility: c(0.),
        spot_ou_mean_reversion: c(1.),
        discount_rate: c(0.),
    };
    let v = evaluate_warin_baeuerle_storage_rolling_hedge(&s).static_intrinsic_value;
    assert_eq!(v.val, 0.);
    assert_eq!(v.d, [0.]);
}

#[test]
fn miltersen_schwartz_cross_moments_keep_mixed_mean_reversion_risk() {
    use ql_ad::{Dual2, Jet1, Real};
    let c = Jet1::<Dual2<2>>::from_f64;
    let ms = MiltersenSchwartzFuturesOptionSpec {
        futures_price: c(1.),
        option_strike: c(1.),
        spot_volatility: c(0.),
        convenience_yield_volatility: c(1.),
        interest_rate_volatility: c(1.),
        convenience_mean_reversion: Jet1::variable(Dual2::variable(0., 0)),
        rate_mean_reversion: Jet1::constant(Dual2::variable(0., 1)),
        corr_spot_convenience: c(0.),
        corr_spot_rate: c(0.),
        corr_convenience_rate: c(0.5),
        discount_rate: c(0.),
        option_expiry: c(1.),
        futures_maturity: c(1.),
    };
    let out = evaluate_miltersen_schwartz_convenience_futures_option(&ms);
    // The only mixed term is proportional to ∫ B(a,u)B(b,u)du.
    // Its a,a,b derivative at zero is −∫ u⁵/6 du = −1/36.
    assert!((out.integrated_futures_variance.dv.d2[0][1] - 1. / 36.).abs() < 1e-14);
    assert!((out.futures_forward_convexity_bps.dv.d2[0][1] - 10_000. / 72.).abs() < 1e-11);
}

#[test]
fn affine_miltersen_schwartz_integrates_three_factor_loadings() {
    let ms = MiltersenSchwartzFuturesOptionSpec {
        futures_price: 82.,
        option_strike: 80.,
        spot_volatility: 0.30,
        convenience_yield_volatility: 0.22,
        interest_rate_volatility: 0.015,
        convenience_mean_reversion: 1.35,
        rate_mean_reversion: 0.45,
        corr_spot_convenience: 0.65,
        corr_spot_rate: 0.12,
        corr_convenience_rate: 0.18,
        discount_rate: 0.04,
        option_expiry: 0.5,
        futures_maturity: 1.,
    };
    for year in [1.0_f64, 1e-190, 1e190] {
        let scaled = MiltersenSchwartzFuturesOptionSpec {
            spot_volatility: ms.spot_volatility / year.sqrt(),
            convenience_yield_volatility: ms.convenience_yield_volatility / year / year.sqrt(),
            interest_rate_volatility: ms.interest_rate_volatility / year / year.sqrt(),
            convenience_mean_reversion: ms.convenience_mean_reversion / year,
            rate_mean_reversion: ms.rate_mean_reversion / year,
            discount_rate: ms.discount_rate / year,
            option_expiry: ms.option_expiry * year,
            futures_maturity: ms.futures_maturity * year,
            ..ms
        };
        let out = evaluate_miltersen_schwartz_convenience_futures_option(&scaled);
        // Independent high-precision quadrature of the squared vector
        // (sigma_s, -sigma_delta B_delta, sigma_r B_r) and its bond covariance.
        assert!((out.integrated_futures_variance - 0.03053204165846865).abs() < 2e-15);
        assert!((out.futures_forward_convexity_bps - 0.4653650311401231).abs() < 2e-14);
        assert!((out.futures_call_option_price - 6.560526395414407).abs() < 2e-12);
    }
    let hedge = MiltersenSchwartzFuturesOptionSpec {
        futures_price: 80.,
        spot_volatility: 0.,
        convenience_mean_reversion: 0.25,
        rate_mean_reversion: 0.25,
        interest_rate_volatility: 0.22,
        corr_spot_rate: ms.corr_spot_convenience,
        corr_convenience_rate: 1.,
        ..ms
    };
    let out = evaluate_miltersen_schwartz_convenience_futures_option(&hedge);
    assert_eq!(out.integrated_futures_variance, 0.);
    assert_eq!(out.futures_call_option_price, 0.);
    let tiny = MiltersenSchwartzFuturesOptionSpec {
        spot_volatility: 1e-200,
        interest_rate_volatility: 0.,
        convenience_yield_volatility: 0.,
        ..hedge
    };
    let out = evaluate_miltersen_schwartz_convenience_futures_option(&tiny);
    assert_eq!(out.effective_futures_volatility, 1e-200);
    assert!(out.futures_call_option_price > 0.);
}

#[test]
fn affine_hilliard_reis_integrates_all_poisson_states_even_at_zero_reversion() {
    // Independent quadrature and sum of conditional Black premiums at E[N]=2.5.
    for (k, variance, jump) in [
        (1.35, 0.030322520113153066, 12.019361402472704),
        (1e-8, 0.026941666678354167, 11.854895348412843),
        (0., 0.026_941_666_666_666_67, 11.854_895_347_837_7),
    ] {
        let hr = HilliardReisJumpFuturesSpec {
            futures_price_f0: 82.,
            strike_price_k: 80.,
            spot_volatility_sigma_s: 0.30,
            convenience_yield_volatility_sigma_delta: 0.22,
            convenience_yield_mean_reversion_kappa: k,
            spot_convenience_correlation_rho: 0.65,
            jump_intensity_lambda_j: 5.,
            jump_volatility_v_j: 0.2,
            risk_free_rate_r: 0.04,
        };
        let out = evaluate_hilliard_reis_stochastic_convenience_yield_jump_futures_option(&hr);
        assert!((out.integrated_diffusive_futures_variance - variance).abs() < 2e-15);
        assert!((out.jump_diffusion_futures_call_price - jump).abs() < 2e-12);
    }
}

#[test]
fn affine_kalman_exact_observation_removes_the_entire_uncertain_state() {
    let ss = SchwartzSmithTwoFactorKalmanSpec {
        prior_short_term_chi0: 0.,
        prior_equilibrium_xi0: 4.,
        mean_reversion_kappa: 2_f64.ln(),
        equilibrium_drift_mu: 0.,
        short_term_vol_sigma_chi: 0.,
        equilibrium_vol_sigma_xi: 0.,
        factor_correlation_rho: 0.,
        maturity_years: 1.,
        prior_var_p11: 1.,
        prior_var_p22: 0.,
        observed_log_futures: 4.2,
        measurement_noise_var_r: 0.,
    };
    for var in [1., 1e-18] {
        let out = evaluate_schwartz_smith_two_factor_and_kalman_update(
            &SchwartzSmithTwoFactorKalmanSpec {
                prior_var_p11: var,
                ..ss
            },
        );
        assert_eq!(out.kalman_gain_chi, 2.);
        assert!((out.posterior_fitted_log_futures - ss.observed_log_futures).abs() < 1e-15);
        assert!((out.state_variance_trace_reduction / var - 1.).abs() < 1e-15);
    }
}

#[test]
fn affine_schwartz_smith_perfect_hedge_keeps_residual_risk() {
    for k in [1e-8, 1e-10] {
        let ss = SchwartzSmith2F {
            chi0: 0.,
            xi0: 0.,
            kappa: k,
            sigma_chi: 1.,
            mu_xi: 0.,
            sigma_xi: 1.,
            rho: -1.,
        };
        // Integral of (1 - exp(-k u))^2 on the unit interval.
        let expected = k * k * (1. / 3. - k / 4.);
        assert!((ss.log_futures_variance(1., 1.) / expected - 1.).abs() < 1e-12);
        assert!(ss.price_futures_option(1., 1., ss.futures_price(1.), 0., OptionType::Call) > 0.);
    }
}

#[test]
fn affine_one_factor_zero_vol_and_expiry_are_deterministic() {
    for t in [0., 0.01, 1.] {
        let sch = SchwartzOneFactorLogFuturesSpec {
            spot_commodity_price_s0: 80.,
            risk_neutral_long_run_log_price_mu_star: 80_f64.ln(),
            mean_reversion_speed_kappa: 1.,
            spot_log_volatility_sigma: 0.,
            option_expiry_years_te: t,
            futures_maturity_years_tf: t,
            option_strike_price_k: 80.,
            risk_free_rate_r: 0.,
        };
        let out = evaluate_schwartz_one_factor_mean_reverting_log_futures(&sch);
        assert!((out.schwartz_equilibrium_futures_price - 80.).abs() < 1e-13);
        assert_eq!(out.effective_black76_futures_vol, 0.);
        assert!(out.futures_call_option_price.abs() < 1e-13);
    }
}

#[test]
fn affine_clewlow_strickland_single_delivery_is_weight_scale_invariant() {
    for t in [0., 1.] {
        for w in [1e-20, 1., 1e300] {
            let cs = ClewlowStricklandSwaptionSpec {
                option_expiry: t,
                delivery_times: vec![1.],
                forward_prices: vec![80.],
                delivery_weights: vec![w],
                strike: 80.,
                rate: 0.,
                sigma_short: 0.,
                alpha_short: 0.,
                sigma_long: 0.2,
                rho_factors: 0.,
                seasonal_vol_amp: 0.,
                is_payer_call: true,
            };
            let out = price_clewlow_strickland_strip_swaption(&cs);
            assert!((out.forward_swap_price - 80.).abs() < 1e-13);
            let black = ql_vol::black76_price(80., 80., 0.2, t, 1., true);
            assert!((out.npv - black).abs() < 1e-13);
            assert!((out.effective_strip_vol - 0.2).abs() < 1e-14);
        }
    }
}

#[test]
fn affine_mrjd_exponential_jumps_and_implied_vol_reprice_with_parity() {
    for (lambda, k, sigma) in [
        (1., 0., 0.),
        (1., 2., 0.3),
        (25., 2., 0.3),
        (1000., 2., 0.3),
    ] {
        let spec = HikspoorsJaimungalMrjdSpec {
            x0: 0.,
            y0: 4.,
            j0_spike: 0.,
            seasonal_phi: 0.,
            kappa_x: 0.,
            sigma_x: sigma,
            mu_y_rn: 0.,
            sigma_y: 0.,
            rho_xy: 0.,
            kappa_j_spike: k,
            jump_intensity: lambda,
            mean_jump_size: 0.2,
            option_expiry: 1.,
            futures_maturity: 1.,
            strike: 70.,
            risk_free_rate: 0.,
            is_call: true,
        };
        let c = price_hikspoors_jaimungal_mrjd_commodity(&spec);
        let p = price_hikspoors_jaimungal_mrjd_commodity(&HikspoorsJaimungalMrjdSpec {
            is_call: false,
            ..spec
        });
        if k == 0. {
            // Sum of tilted Erlang tails conditional on the Poisson jump count.
            assert!((c.futures_option_price - 8.745542530745618).abs() < 2e-11);
        }
        let tol = 2e-12 * c.futures_price;
        assert!((c.futures_option_price - c.spot_option_price).abs() <= tol);
        assert!(
            ((c.futures_option_price - p.futures_option_price) - (c.futures_price - spec.strike))
                .abs()
                <= tol
        );
        assert!(p.futures_option_price >= 0. && p.futures_option_price <= spec.strike);
        let ivprice = ql_vol::black76_price(
            c.futures_price,
            spec.strike,
            c.implied_black76_vol,
            1.,
            1.,
            true,
        );
        assert!((ivprice - c.futures_option_price).abs() <= tol);
    }
}

#[test]
fn affine_gibson_schwartz_zero_speed_and_spot_volatility_limits() {
    for sigma in [0., 1e-200, 0.3] {
        let s = GibsonSchwartzSamuelsonFuturesSpec {
            spot_price_s0: 80.,
            initial_convenience_yield_delta0: 0.02,
            convenience_yield_mean_reversion_kappa: 0.,
            risk_neutral_long_run_convenience_alpha: 0.01,
            spot_volatility_sigma_s: sigma,
            convenience_yield_volatility_sigma_d: 0.22,
            spot_convenience_correlation_rho: 0.,
            risk_free_rate_r: 0.03,
            maturity_years_tau: 0.5,
        };
        let out = evaluate_gibson_schwartz_two_factor_futures_samuelson_vol(&s);
        let variance = sigma * sigma + 0.11 * 0.11 / 3.;
        let fwd = 80. * (0.005 + 0.11_f64.powi(2) / 12.).exp();
        assert_eq!(out.convenience_yield_loading_b_tau, 0.5);
        assert!((out.gibson_schwartz_futures_price - fwd).abs() < 2e-13);
        assert!((out.instantaneous_futures_volatility - sigma.hypot(0.11)).abs() < 1e-15);
        assert!((out.term_average_black76_option_volatility - variance.sqrt()).abs() < 1e-15);
        if sigma == 0. {
            assert!(out.samuelson_volatility_attenuation_ratio.is_nan());
        } else {
            assert!(
                (out.samuelson_volatility_attenuation_ratio * sigma - sigma.hypot(0.11)).abs()
                    < 1e-15
            );
        }
    }
    let c = ql_ad::Dual2::<1>::from_value;
    let gs = GibsonSchwartz2F {
        spot: c(100.),
        convenience_yield0: c(0.),
        rate: c(0.),
        kappa: c(0.),
        alpha_rn: c(0.),
        sigma_spot: ql_ad::Dual2::variable(0., 0),
        sigma_cy: c(0.),
        rho: c(0.),
    };
    assert_eq!(gs.log_futures_variance(c(1.), c(1.)).d2[0][0], 2.);
}

#[test]
fn affine_mrjd_atm_strike_risk_matches_parity_and_bumps() {
    fn model<T: Real>(k: T, strike: T, is_call: bool) -> HikspoorsJaimungalMrjdValuation<T> {
        let c = T::from_f64;
        price_hikspoors_jaimungal_mrjd_commodity(&HikspoorsJaimungalMrjdSpec {
            x0: c(0.1),
            y0: c(4.2),
            j0_spike: c(0.04),
            seasonal_phi: c(0.),
            kappa_x: c(1.5),
            sigma_x: c(0.35),
            mu_y_rn: c(0.02),
            sigma_y: c(0.18),
            rho_xy: c(-0.2),
            kappa_j_spike: k,
            jump_intensity: c(2.5),
            mean_jump_size: c(0.22),
            option_expiry: c(0.5),
            futures_maturity: c(1.),
            strike,
            risk_free_rate: c(0.03),
            is_call,
        })
    }
    for k in [0., 1., 12.] {
        let f = model(k, 70., true).futures_price;
        let deriv = [true, false].map(|is_call| {
            let h = 1e-3;
            let up = model(k, f + h, is_call);
            let dn = model(k, f - h, is_call);
            let d = model(Dual::from_value(k), Dual::<1>::variable(f, 0), is_call);
            let fd = (up.futures_option_price - dn.futures_option_price) / (2. * h);
            assert!((fd - d.futures_option_price.d[0]).abs() < 3e-9);
            assert!(
                ((up.implied_black76_vol - dn.implied_black76_vol) / (2. * h)
                    - d.implied_black76_vol.d[0])
                    .abs()
                    < 3e-9
            );
            d.futures_option_price.d[0]
        });
        assert!((deriv[1] - deriv[0] - (-0.015_f64).exp()).abs() < 2e-14);
        let guard = TapeScope::guard();
        let strike = TapeScope::with_active(|t| t.input(f));
        let out = model(TapeVar::from_f64(k), strike, false);
        let rev = TapeScope::gradient_from(out.futures_option_price).gradient(strike);
        assert!((rev - deriv[1]).abs() < 1e-12);
        drop(guard.stop());
    }
}

#[test]
fn benth_daily_degrees_recover_day_count_terminal_mean_parity_and_risk() {
    fn evaluate<T: Real>(
        sigma: T,
        amp: f64,
        initial: f64,
    ) -> BenthSeasonalTemperatureHddCddAnalytics<T> {
        let c = T::from_f64;
        evaluate_benth_cartea_saltyte_benth_seasonal_temperature_hdd_cdd_swap(
            &BenthSeasonalTemperatureHddCddSpec {
                initial_temperature_t0: c(initial),
                seasonal_mean_level_a0: c(15.),
                seasonal_amplitude_b1: c(amp),
                mean_reversion_speed_kappa: c(0.),
                temperature_volatility_sigma: sigma,
                degree_day_threshold_k_base: c(18.),
                market_price_of_weather_risk_theta: c(0.1),
                discount_rate_r: c(0.08),
            },
        )
    }
    let cold = evaluate(0., 0., 15.);
    assert_eq!(cold.expected_cumulative_hdd, 360.);
    assert_eq!(cold.expected_cumulative_cdd, 0.);
    assert!(
        (cold.discounted_hdd_swap_present_value - 360. * (-0.08_f64 * 120. / 365.).exp()).abs()
            < 1e-12
    );
    let temp = |t: f64| 15. - 9. * (std::f64::consts::TAU * t).cos() + 0.1 * 4. * t;
    let degrees = (1..=120).map(|d| 18. - temp(d as f64 / 365.)).sum::<f64>();
    let stochastic = evaluate(Dual::<1>::variable(4., 0), 9., 6.);
    assert!(
        (stochastic.terminal_risk_neutral_mean_temperature.val - temp(120. / 365.)).abs() < 2e-14
    );
    assert!(
        (stochastic.expected_cumulative_hdd.val - stochastic.expected_cumulative_cdd.val - degrees)
            .abs()
            < 1e-10
    );
    let h = 1e-4;
    let fd = (evaluate(4. + h, 9., 6.).discounted_hdd_swap_present_value
        - evaluate(4. - h, 9., 6.).discounted_hdd_swap_present_value)
        / (2. * h);
    assert!((stochastic.discounted_hdd_swap_present_value.d[0] - fd).abs() < 1e-7);
}

#[test]
fn benth_seasonal_reversion_matches_daily_normal_integrals() {
    use ql_ad::Dual2;
    let c = Dual2::<1>::from_value;
    let x = evaluate_benth_cartea_saltyte_benth_seasonal_temperature_hdd_cdd_swap(
        &BenthSeasonalTemperatureHddCddSpec {
            initial_temperature_t0: c(12.5),
            seasonal_mean_level_a0: c(15.),
            seasonal_amplitude_b1: c(11.),
            mean_reversion_speed_kappa: Dual2::variable(6.5, 0),
            temperature_volatility_sigma: c(8.),
            degree_day_threshold_k_base: c(18.),
            market_price_of_weather_risk_theta: c(-0.18),
            discount_rate_r: c(0.04),
        },
    );
    // Independent 60-digit Gaussian integrals and kappa derivatives.
    let pv = x.discounted_hdd_swap_present_value;
    assert!((x.expected_cumulative_hdd.val - 558.5747386079577).abs() < 2e-12);
    assert!((x.expected_cumulative_cdd.val - 45.90025594090774).abs() < 2e-13);
    assert!((x.terminal_risk_neutral_mean_temperature.val - 21.03215168464921).abs() < 2e-14);
    assert!((pv.val - 551.2771872788626).abs() < 2e-12);
    assert!((pv.d1[0] - 35.66004043298053).abs() < 2e-13);
    assert!((pv.d2[0][0] + 4.454111982301283).abs() < 2e-13);
}

#[test]
fn seasoned_apo_shifts_known_cash_and_keeps_full_average_moments() {
    let c = Dual::<1>::from_value;
    let f = Dual::variable(100., 0);
    for side in [OptionType::Call, OptionType::Put] {
        for t in [-0.5, 0.] {
            let mut s = CommodityApoSpec {
                forward_prices: vec![f, c(100.)],
                fixing_times: vec![t, 1.],
                weights: vec![1.; 2],
                vols: vec![c(0.7), c(0.8)],
                decorrelation_decay: c(0.1),
                rate: c(0.03),
                notional: c(4.),
                option_type: side,
                strike: c(100.),
                pay_time: 1.5,
            };
            let v = price_commodity_apo_moment_matching(&s);
            let black = ql_vol::black76_price(
                c(50.),
                c(100.) - f * 0.5,
                c(0.8),
                c(1.),
                c((-0.045_f64).exp()),
                side.is_call(),
            ) * 4.;
            assert!((v.npv.val - black.val).abs() < 2e-13);
            assert!((v.npv.d[0] - black.d[0]).abs() < 1e-14);
            assert_eq!(v.first_moment.val, 100.);
            assert!((v.second_moment.val - 10000. - 2500. * 0.64_f64.exp_m1()).abs() < 1e-11);
            assert!((v.second_moment.d[0] - 100.).abs() < 1e-12);
            assert!((v.effective_vol.val * 1.5_f64.sqrt() - 0.8).abs() < 1e-14);
            s.fixing_times[1] = 0.;
            s.pay_time = 0.;
            s.strike = c(if side.is_call() { 90. } else { 110. });
            let settled = price_commodity_apo_moment_matching(&s);
            assert_eq!(settled.npv.val, 40.);
            assert_eq!(settled.second_moment.val, 10000.);
            assert_eq!(settled.effective_vol.val, 0.);
            s.pay_time = -0.1;
            assert_eq!(price_commodity_apo_moment_matching(&s).npv.val, 0.);
        }
    }
}

#[test]
fn three_leg_kirk_preserves_price_and_hedge_scales() {
    for (f, v, w, rho) in [
        (1e-100, 0.2, 0.2, 0.5),
        (100., 1e-200, 1e-200, 0.5),
        (100., 0.2, 0.2000000001, 1.),
        (100., 0.2, 0.2, 1.),
    ] {
        let expected =
            ql_vol::black76_undiscounted(f, f, if rho == 1. { w - v } else { v }, 1., true);
        let price = price_clean_spark_dark_spread(&CleanSparkDarkSpreadSpec {
            power: f,
            fuel: f,
            carbon: f,
            heat_rate: 0.5,
            emission_factor: 0.5,
            strike: 0.,
            vol_power: v,
            vol_fuel: w,
            vol_carbon: w,
            rho_power_fuel: rho,
            rho_power_carbon: rho,
            rho_fuel_carbon: 1.,
            rate: 0.,
            expiry: 1.,
            option_type: OptionType::Call,
        });
        assert!(
            (price - expected).abs() <= 2e-13 * expected,
            "{price} vs {expected}"
        );
    }
    let spread = ThreeLegSpreadOptionSpec {
        forward1: 1e20,
        forward2: 1.,
        forward3: 1.,
        weight1: 1.,
        weight2: -1.,
        weight3: -1.,
        strike: 1e20,
        vol1: 0.,
        vol2: 0.,
        vol3: 0.,
        rho12: 0.,
        rho13: 0.,
        rho23: 0.,
        rate: 0.,
        expiry: 1.,
        option_type: OptionType::Put,
    };
    assert_eq!(price_three_leg_spread_option(&spread), 2.);
}

#[test]
fn two_leg_spreads_keep_a_small_leg_when_the_large_strike_cancels() {
    let put = OptionType::Put;
    for t in [0., 1.] {
        assert_eq!(
            kirk_spread_option(1e20, 1., 1e20, 0., 0., 0., 0., t, put),
            1.
        );
        assert_eq!(
            kirk_spread_option_dated(1e20, 1., 1e20, 0., 0., 0., 1., t, t, put).unwrap(),
            1.
        );
        assert_eq!(
            bachelier_spread_option(1e20, 1., 1e20, 0., 0., 0., 1., t, t, put).unwrap(),
            1.
        );
    }
    // With equal forwards, vols and shocks Kirk's residual comes only from K/(F2+K).
    let p = kirk_spread_option(1e20, 1e20, 1., 1., 1., 1., 0., 1., OptionType::Call);
    assert!((p - 0.083_315_470_587_686_3).abs() < 2e-15);
}

#[test]
fn gibson_schwartz_spark_matches_affine_zero_speed_and_no_time_limits() {
    let s = EydelandGibsonSchwartzKirkSpreadSpec {
        spot_price: 55.,
        initial_convenience_yield: 0.06,
        mean_reversion_kappa: 0.,
        long_run_convenience_yield: 0.05,
        spot_volatility: 0.32,
        convenience_yield_vol: 0.2,
        spot_cy_correlation: 0.4,
        risk_free_rate: 0.03,
        maturity_years: 1.,
        fuel_futures_price: 6.,
        heat_rate_multiplier: 7.5,
        fixed_strike_cost: 5.,
        fuel_volatility: 0.28,
        power_fuel_correlation: 0.6,
    };
    // Integral of Var[0.32 dW − 0.2 u dZ] over 0 <= u <= 1.
    let var = 0.32 * 0.32 - 0.32 * 0.2 * 0.4 + 0.2 * 0.2 / 3.;
    let f = 55. * (0.03_f64 - 0.06 + 0.5 * (var - 0.32 * 0.32)).exp();
    let v = evaluate_eydeland_gibson_schwartz_and_kirk_spread(&s);
    assert_eq!(v.convenience_yield_loading_b, 1.);
    assert!((v.integrated_futures_variance - var).abs() < 1e-14);
    assert!((v.gibson_schwartz_futures_price - f).abs() < 1e-13);
    let at_expiry =
        evaluate_eydeland_gibson_schwartz_and_kirk_spread(&EydelandGibsonSchwartzKirkSpreadSpec {
            maturity_years: 0.,
            ..s
        });
    assert_eq!(at_expiry.kirk_spark_spread_call_pv, 5.);
    assert_eq!(at_expiry.intrinsic_spark_spread_pv, 5.);
    assert_eq!(at_expiry.integrated_futures_variance, 0.);
}

#[test]
fn spark_and_refinery_distinguish_the_three_probability_bound_from_kirk() {
    let spark = evaluate_eydeland_clean_spark_spread_option(&EydelandCleanSparkSpreadOptionSpec {
        forward_power_price_fp: 75.,
        forward_gas_price_fg: 10.,
        plant_heat_rate_h: 6.,
        fixed_vom_and_carbon_k: 15.,
        power_volatility_sigma_p: 0.37,
        gas_volatility_sigma_g: 0.5,
        power_gas_corr_rho: 0.35,
        risk_free_rate: 0.02,
        expiry_years_t: 1.,
    });
    let crack = evaluate_bjerksund_stensland_three_asset_321_refinery_crack_option(
        &BjerksundStenslandRefineryCrack321Spec {
            crude_futures_price_f_c: 60.,
            gasoline_futures_price_f_g: 75.,
            distillate_futures_price_f_h: 75.,
            refining_strike_k: 15.,
            refined_basket_volatility_sigma_p: 0.37,
            crude_volatility_sigma_c: 0.5,
            basket_crude_correlation_rho: 0.35,
            risk_free_rate_r: 0.02,
        },
    );
    // Conditional integration on the second shock with exercise threshold
    // 75 exp(0.4 Z − 0.08), paying the actual fuel cost plus 15.
    for value in [
        spark.bjerksund_stensland_spark_call,
        crack.refinery_321_crack_call_value,
    ] {
        assert!((value - 12.756_802_925_948_366).abs() < 3e-13, "{value}");
    }
    assert!(spark.margrabe_limit_consistency_error < 1e-13);
}

#[test]
fn kirk_refinery_crude_delta_includes_the_changing_cost_weight() {
    let s = EydelandThreeAssetCrackSpreadSpec {
        crude_forward_barrel_fc: 60.,
        gasoline_forward_barrel_fg: 75.,
        distillate_forward_barrel_fh: 75.,
        fixed_refining_strike_k: 15.,
        crude_vol_sigma_c: 0.5,
        gasoline_vol_sigma_g: 0.37,
        distillate_vol_sigma_h: 0.37,
        corr_gas_dist_rho_gh: 1.,
        corr_product_crude_rho_pc: 0.35,
        risk_free_rate_r: 0.02,
        expiry_years_t: 1.,
    };
    let value = evaluate_eydeland_crack_spread_three_asset_kirk(&s);
    let price = |x| {
        evaluate_eydeland_crack_spread_three_asset_kirk(&EydelandThreeAssetCrackSpreadSpec {
            crude_forward_barrel_fc: x,
            ..s
        })
        .crack_spread_call_price_per_bbl
    };
    assert!((value.crack_spread_call_price_per_bbl - 12.791_301_571_860_494).abs() < 3e-13);
    let h = 1e-4;
    assert!(
        (value.crude_leg_delta_sensitivity - (price(60. + h) - price(60. - h)) / (2. * h)).abs()
            < 2e-9
    );
    assert!((value.crude_leg_delta_sensitivity + 0.381_339_462_559_931_34).abs() < 2e-14);
}

fn stack_spec<T: Real>(gas: T) -> AidCarmonaStructuralElectricityStackSpec<T> {
    let c = T::from_f64;
    AidCarmonaStructuralElectricityStackSpec {
        gas_forward: gas,
        gas_vol: c(0.3),
        base_heat_rate: c(2.),
        total_capacity_mw: c(100.),
        baseline_capacity_anchor_mw: c(50.),
        expected_load_mw: c(80.),
        expected_renewable_gen_mw: c(20.),
        residual_load_vol_mw: c(10.),
        stack_convexity_alpha: c(1.),
        negative_price_floor_depth: c(5.),
        curtailment_beta: c(1.),
        load_gas_correlation: c(0.2),
        power_option_strike: c(50.),
        spike_threshold_price: c(100.),
        risk_free_rate: c(0.02),
        expiry: c(1.),
    }
}

#[test]
fn structural_stack_integrates_gas_risk_even_at_fixed_load() {
    let c = Dual::<1>::from_value;
    let gas = Dual::variable(30., 0);
    let mut s = stack_spec(gas);
    s.residual_load_vol_mw = c(0.);
    s.stack_convexity_alpha = c(0.);
    s.negative_price_floor_depth = c(0.);
    s.power_option_strike = c(60.);
    let p = ql_vol::black76_price(gas * 2., c(60.), c(0.3), c(1.), c((-0.02_f64).exp()), true);
    for rho in [-1., 0., 0.35, 1.] {
        s.load_gas_correlation = c(rho);
        let v = price_aid_carmona_structural_electricity_stack(&s);
        assert_eq!(
            v.structural_power_forward.into_parts(),
            (gas * 2.).into_parts()
        );
        assert!((v.structural_power_call_price.val - p.val).abs() < 2e-13);
        assert!((v.structural_power_call_price.d[0] - p.d[0]).abs() < 2e-14);
        assert_eq!(v.negative_price_probability.val, 0.);
    }
    s.expiry = c(0.);
    assert_eq!(
        price_aid_carmona_structural_electricity_stack(&s)
            .structural_power_call_price
            .val,
        0.
    );
}

#[test]
fn structural_stack_matches_direct_conditional_integration() {
    // Integrate over load, with remaining lognormal gas risk conditional on load.
    let v = price_aid_carmona_structural_electricity_stack(&stack_spec(30.));
    assert!((v.structural_power_forward - 64.285_881_581_928_35).abs() < 2e-12);
    assert!((v.structural_power_call_price - 16.739_606_705_090_51).abs() < 2e-11);
    assert!((v.negative_price_probability - 6.159_471_242_907_511e-16).abs() < 2e-27);
    assert!((v.scarcity_spike_probability - 0.075_235_361_246_422_53).abs() < 2e-13);
    let ad =
        price_aid_carmona_structural_electricity_stack(&stack_spec(Dual::<1>::variable(30., 0)));
    let fields = |x: AidCarmonaStructuralElectricityStackReport| {
        [x.structural_power_call_price, x.scarcity_spike_probability]
    };
    let h = 1e-4;
    let up = fields(price_aid_carmona_structural_electricity_stack(&stack_spec(
        30. + h,
    )));
    let down = fields(price_aid_carmona_structural_electricity_stack(&stack_spec(
        30. - h,
    )));
    for (i, p) in [
        ad.structural_power_call_price,
        ad.scarcity_spike_probability,
    ]
    .into_iter()
    .enumerate()
    {
        assert!((p.d[0] - (up[i] - down[i]) / (2. * h)).abs() < 2e-9);
    }
}

fn degree_days(times: Vec<f64>) -> WeatherDerivativeSpec {
    WeatherDerivativeSpec {
        kind: DegreeDayKind::Hdd,
        temperature_base: 0.,
        initial_temperature: 0.,
        mean_level: 0.,
        seasonal_amplitude: 0.,
        seasonal_phase: 0.,
        mean_reversion: 0.,
        daily_vol: 2.,
        market_price_risk: 0.,
        times,
        strike: 0.,
        notional: 1.,
        is_call: true,
        cap: None,
    }
}

#[test]
fn degree_days_observe_zero_time_and_repeated_fixings_exactly() {
    let mut s = degree_days(vec![0.]);
    let v = price_weather_hdd_cdd_option(&s);
    assert_eq!(
        (v.npv, v.expected_degree_days, v.cumulative_variance),
        (0., 0., 0.)
    );
    s.times = vec![1., 1.];
    let v = price_weather_hdd_cdd_option(&s);
    let phi = 1. / std::f64::consts::TAU.sqrt();
    assert!((v.npv - 4. * phi).abs() < 1e-13);
    assert!((v.expected_degree_days - 4. * phi).abs() < 1e-13);
    assert!((v.cumulative_variance - 16. * (0.5 - phi * phi)).abs() < 1e-13);
    s.strike = 2.;
    s.cap = Some(0.5);
    let call = |strike| ql_vol::bachelier_price(0., strike, 4., 1., 1., true);
    assert!((price_weather_hdd_cdd_option(&s).npv - (call(2.) - call(2.5))).abs() < 1e-13);
    s.is_call = false;
    s.cap = Some(100.);
    assert!((price_weather_hdd_cdd_option(&s).npv - (2. - 4. * phi + call(2.))).abs() < 1e-13);
    s.times = vec![1000., 1001.];
    s.mean_reversion = 2.;
    let long = price_weather_hdd_cdd_option(&s);
    assert!(long.cumulative_variance.is_finite() && long.cumulative_variance > 0.);
    s.daily_vol = 0.;
    let fixed = price_weather_hdd_cdd_option(&s);
    assert_eq!(
        (
            fixed.npv,
            fixed.expected_degree_days,
            fixed.cumulative_variance
        ),
        (2., 0., 0.)
    );
}

#[test]
fn degree_day_covariance_matches_conditional_normal_integration() {
    let mut s = degree_days(vec![1., 4.]);
    s.mean_reversion = 0.15;
    let x = (-0.15_f64).exp();
    let d = 2. / (x - (-0.6_f64).exp());
    s.mean_level = 1. - d * x;
    s.initial_temperature = s.mean_level + d;
    for days in [[1., 4.], [4., 1.]] {
        s.times = days.to_vec();
        let v = price_weather_hdd_cdd_option(&s);
        assert!((v.expected_degree_days - 2.128_926_515_519_228_7).abs() < 2e-13);
        assert!((v.cumulative_variance - 5.941_979_105_940_711).abs() < 2e-12);
    }
}

#[test]
fn heat_rate_strip_distinguishes_exercise_frequency_from_kirk_weight() {
    let mut s = EydelandWolyniecVppHeatRateStripSpec {
        power_forward_price_f_p: 75.,
        gas_forward_price_f_g: 10.,
        plant_heat_rate_h: 6.,
        variable_om_cost_v_om: 5.,
        startup_cost_per_mwh_c_start: 10.,
        power_volatility_sigma_p: 0.37,
        gas_volatility_sigma_g: 0.5,
        power_gas_correlation_rho: 0.35,
        risk_free_rate_r: 0.02,
        maturity_years_t: 1.,
    };
    let p = evaluate_eydeland_wolyniec_virtual_power_plant_heat_rate_strip(&s);
    assert!((p.vpp_startup_adjusted_tolling_value - 12.791_301_571_860_494).abs() < 2e-13);
    // Integrate P(power > gas + 15 | gas) over the gas shock.
    assert!((p.expected_dispatch_capacity_factor - 0.514_992_272_301_721_4).abs() < 2e-13);
    s.power_forward_price_f_p = 60.;
    s.variable_om_cost_v_om = 0.;
    s.startup_cost_per_mwh_c_start = 0.;
    s.power_volatility_sigma_p = 0.5;
    let p = evaluate_eydeland_wolyniec_virtual_power_plant_heat_rate_strip(&s);
    assert_eq!(p.expected_dispatch_capacity_factor, 0.5);
    assert_eq!(p.startup_cost_option_value_drag, 0.);
    s.maturity_years_t = 0.;
    s.power_forward_price_f_p = 70.;
    let v = evaluate_eydeland_wolyniec_virtual_power_plant_heat_rate_strip(&s);
    assert_eq!(v.vpp_startup_adjusted_tolling_value, 10.);
    assert_eq!(v.expected_dispatch_capacity_factor, 1.);
}

#[test]
fn transmission_prices_respect_delivery_units_outages_and_counterflow() {
    let mut s = EydelandWolyniecInterconnectorSpec {
        sink_pool_forward_f_sink: 110.,
        source_pool_forward_f_source: 25.,
        transmission_line_loss_fraction: 0.75,
        wheeling_tariff_strike_k: 5.,
        sink_volatility_sigma1: 0.,
        source_volatility_sigma2: 0.,
        cross_pool_correlation_rho: 0.5,
        forced_outage_hazard_lambda: 0.,
        repair_rate_mu: 0.,
        risk_free_rate_r: 0.,
        maturity_years_t: 1.,
    };
    let v = evaluate_eydeland_wolyniec_interconnector_transmission_spread_option(&s);
    assert_eq!(v.loss_adjusted_source_forward, 100.);
    assert_eq!(v.interconnector_availability_probability, 1.);
    assert_eq!(v.expected_interconnector_congestion_rent_pv, 5.);
    for rate in [1., f64::MAX] {
        s.forced_outage_hazard_lambda = rate;
        s.repair_rate_mu = rate;
        let v = evaluate_eydeland_wolyniec_interconnector_transmission_spread_option(&s);
        let availability = 0.5 * (1. + (-2. * rate).exp());
        assert_eq!(v.interconnector_availability_probability, availability);
        assert_eq!(
            v.expected_interconnector_congestion_rent_pv,
            availability * 5.
        );
        assert!((v.forced_outage_valuation_haircut - (1. - availability) * 5.).abs() < 1e-14);
    }
    let mut ftr = DengJohnsonTransmissionCongestionOptionSpec {
        sink_hub_forward_price_fb: 90.,
        source_hub_forward_price_fa: 25.,
        transmission_loss_factor_eta: 0.25,
        wheeling_tariff_strike_k_trans: 0.,
        sink_hub_volatility_sigma_b: 0.,
        source_hub_volatility_sigma_a: 0.,
        hub_price_correlation_rho_ab: 0.2,
        risk_free_rate_r: 0.,
        expiry_years_t: 0.,
    };
    let p = evaluate_deng_johnson_locational_transmission_congestion_option(&ftr);
    assert_eq!(p.ftr_obligation_value_per_mwh, -2.5);
    assert_eq!(p.ftr_option_value_per_mwh, 0.);
    assert_eq!(p.counterflow_optionality_value_per_mwh, 2.5);
    ftr.sink_hub_forward_price_fb = 110.;
    let p = evaluate_deng_johnson_locational_transmission_congestion_option(&ftr);
    assert_eq!(p.ftr_option_value_per_mwh, 2.5);
    assert_eq!(p.sink_hub_shadow_delta, 0.25);
}

#[test]
fn damped_crack_and_clean_dark_preserve_their_kirk_limits() {
    let d = evaluate_dempster_medova_tang_cointegrated_crack_spread_option(
        &DempsterMedovaTangCrackSpreadSpec {
            refined_product_forward_f1: 75.,
            crude_feedstock_forward_f2: 60.,
            refining_strike_k: 15.,
            product_volatility_sigma1: 0.37,
            crude_volatility_sigma2: 0.5,
            product_crude_correlation_rho: 0.35,
            cointegration_reversion_speed_kappa: 0.,
            risk_free_rate_r: 0.02,
            maturity_years_t: 1.,
        },
    );
    assert_eq!(d.gbm_overpricing_bias, 0.);
    assert!((d.cointegrated_crack_spread_option_price - 12.791_301_571_860_494).abs() < 2e-13);
    let dark = evaluate_carmona_durrleman_clean_dark_spread_carbon_power_option(
        &CarmonaCleanDarkSpreadSpec {
            electricity_forward_f_power: 75.,
            coal_forward_f_coal: 60.,
            carbon_allowance_forward_f_eua: 15.,
            coal_heat_rate_h_coal: 1.,
            carbon_emission_intensity_e_co2: 1.,
            fixed_om_strike_k: 0.,
            power_volatility_sigma_p: 0.37,
            fuel_carbon_basket_volatility_sigma_fc: 0.37,
            power_fuel_correlation_rho: 1.,
        },
    );
    assert_eq!(dark.clean_dark_spread_call_option_value, 0.);
    assert_eq!(dark.effective_kirk_spread_volatility, 0.);
}

#[test]
fn carmona_durrleman_lower_bound_prices_a_feasible_dispatch_event() {
    let c = Dual::<1>::from_value;
    let s = CarmonaDurrlemanSparkSpreadSpec {
        electricity_forward_f_e: Dual::variable(75., 0),
        natural_gas_forward_f_g: c(10.),
        heat_rate_mmbtu_per_mwh_h: c(6.),
        variable_om_strike_k_om: c(15.),
        electricity_volatility_sigma_e: c(0.37),
        gas_volatility_sigma_g: c(0.5),
        power_gas_correlation_rho: c(0.35),
        risk_free_rate_r: c(0.02),
        maturity_years_t: c(1.),
    };
    let v = evaluate_carmona_durrleman_spark_spread_lower_bound(&s);
    let price = v.carmona_durrleman_spark_call_value;
    // Independently optimize over a Gaussian projection angle and threshold,
    // then compare to direct integration of the unrestricted spread.
    assert!(price.val <= 12.769_867_971_919_627, "{}", price.val);
    assert!((price.val - 12.758_762_073_905_66).abs() < 2e-12);
    assert!((v.power_forward_delta.val - 0.581_770_103_412_743_8).abs() < 2e-13);
    assert!((v.implied_plant_dispatch_probability.val - 0.516_550_614_969_818_4).abs() < 2e-13);
    assert!((price.d[0] - v.power_forward_delta.val).abs() < 1e-13);
    let zero =
        evaluate_carmona_durrleman_spark_spread_lower_bound(&CarmonaDurrlemanSparkSpreadSpec {
            variable_om_strike_k_om: c(0.),
            ..s
        });
    assert!(
        (zero.carmona_durrleman_spark_call_value.val - zero.kirk_benchmark_spark_call_value.val)
            .abs()
            < 2e-13
    );
}

#[test]
fn optimized_spark_selects_the_best_exercise_region_and_keeps_delta_curvature() {
    use ql_ad::Dual2;
    let c = Dual2::<1>::from_value;
    let policy = |f: Dual2<1>, k, v, w, rho| {
        evaluate_carmona_durrleman_spark_spread_lower_bound(&CarmonaDurrlemanSparkSpreadSpec {
            electricity_forward_f_e: f,
            natural_gas_forward_f_g: c(60.),
            heat_rate_mmbtu_per_mwh_h: c(1.),
            variable_om_strike_k_om: c(k),
            electricity_volatility_sigma_e: c(v),
            gas_volatility_sigma_g: c(w),
            power_gas_correlation_rho: c(rho),
            risk_free_rate_r: c(0.),
            maturity_years_t: c(1.),
        })
    };
    for (k, v, w, rho, exact) in [
        (15., 0.2, 0.7, 0.999, 10.736_756_702_743_54),
        (-1., 0.8, 0.4, 0.999, 20.303_562_252_590_687),
        (
            15.,
            0.37,
            0.5,
            0.35,
            12.769_867_971_919_627 * 0.02_f64.exp(),
        ),
    ] {
        let p = policy(Dual2::variable(75., 0), k, v, w, rho);
        let bs =
            bjerksund_stensland_spread_option(75., 60., k, v, w, rho, 1., 1., 1., OptionType::Call)
                .unwrap();
        let value = p.carmona_durrleman_spark_call_value;
        assert!(value.val >= bs - 1e-12 && value.val <= exact + 1e-10);
        let h = 1e-4;
        let delta = |x| policy(c(x), k, v, w, rho).power_forward_delta.val;
        assert!((value.d1[0] - p.power_forward_delta.val).abs() < 2e-13);
        assert!((value.d2[0][0] - (delta(75. + h) - delta(75. - h)) / (2. * h)).abs() < 2e-9);
    }
    let tiny = policy(c(75.), 15., 1e-100, 1e-100, 0.5);
    assert!(
        (tiny.carmona_durrleman_spark_call_value.val / tiny.kirk_benchmark_spark_call_value.val
            - 1.)
            .abs()
            < 1e-13
    );
}

#[test]
fn spark_reductions_keep_a_small_strike_share_and_an_absent_fuel_leg() {
    let v = price_clean_spark_dark_spread(&CleanSparkDarkSpreadSpec {
        power: 1e20,
        fuel: 1e20,
        carbon: 100.,
        heat_rate: 1.,
        emission_factor: 0.,
        strike: 1.,
        vol_power: 1.,
        vol_fuel: 1.,
        vol_carbon: 0.,
        rho_power_fuel: 1.,
        rho_power_carbon: 0.,
        rho_fuel_carbon: 0.,
        rate: 0.,
        expiry: 1.,
        option_type: OptionType::Call,
    });
    assert!((v - 0.083_315_470_587_686_3).abs() < 2e-15);
    let spark = evaluate_eydeland_clean_spark_spread_option(&EydelandCleanSparkSpreadOptionSpec {
        forward_power_price_fp: 75.,
        forward_gas_price_fg: 10.,
        plant_heat_rate_h: 0.,
        fixed_vom_and_carbon_k: 75.,
        power_volatility_sigma_p: 0.37,
        gas_volatility_sigma_g: 0.5,
        power_gas_corr_rho: 0.35,
        risk_free_rate: 0.,
        expiry_years_t: 1.,
    });
    let black = ql_vol::black76_undiscounted(75., 75., 0.37, 1., true);
    assert!((spark.bjerksund_stensland_spark_call - black).abs() < 2e-13);
}

#[test]
fn strip_and_undated_average_price_repeated_delivery_at_extreme_widths() {
    for (f, t, v) in [
        (1e-200_f64, 1_f64, 30_f64),
        (1., 1e-320, 2e159),
        (1e-200, 1e300, 3e-149),
    ] {
        let a = price_commodity_apo_moment_matching(&CommodityApoSpec {
            forward_prices: vec![f; 2],
            fixing_times: vec![t; 2],
            vols: vec![v; 2],
            weights: vec![1.; 2],
            decorrelation_decay: 0.,
            strike: f,
            rate: 0.,
            pay_time: t,
            notional: 1.,
            option_type: OptionType::Call,
        });
        let s = price_clewlow_strickland_strip_swaption(&ClewlowStricklandSwaptionSpec {
            option_expiry: t,
            delivery_times: vec![t; 2],
            forward_prices: vec![f; 2],
            delivery_weights: vec![1.; 2],
            strike: f,
            rate: 0.,
            sigma_short: 0.,
            alpha_short: 0.,
            sigma_long: v,
            rho_factors: 0.,
            seasonal_vol_amp: 0.,
            is_payer_call: true,
        });
        let w = v * t.sqrt();
        let m = (f * (w * w * 0.5).exp()).powi(2);
        let exact = ql_vol::black76_price(f, f, w, 1., 1., true);
        assert!((a.second_moment / m - 1.).abs() < 3e-13);
        assert!((a.npv / exact - 1.).abs() < 2e-13);
        assert!((s.npv / exact - 1.).abs() < 2e-13);
        for vol in [
            a.effective_vol,
            s.effective_strip_vol,
            s.first_contract_samuelson_vol,
            s.last_contract_samuelson_vol,
        ] {
            assert!((vol / v - 1.).abs() < 2e-13, "{vol} vs {v}");
        }
    }
}

#[test]
fn seasoned_apo_preserves_the_small_published_amount_against_a_large_strike() {
    let c = Dual::<1>::from_value;
    for vol in [0., 1e-22] {
        let a = price_commodity_apo_moment_matching(&CommodityApoSpec {
            forward_prices: vec![Dual::variable(2., 0), c(2e20)],
            fixing_times: vec![0., 1.],
            vols: vec![c(0.), c(vol)],
            weights: vec![1., 1.],
            decorrelation_decay: c(0.),
            strike: c(1e20),
            rate: c(0.),
            pay_time: 1.,
            notional: c(1.),
            option_type: OptionType::Call,
        });
        assert!((a.npv.val - 1.).abs() < 1e-14);
        assert!((a.npv.d[0] - 0.5).abs() < 1e-14);
    }
}
