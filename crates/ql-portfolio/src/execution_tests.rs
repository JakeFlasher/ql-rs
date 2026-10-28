#![allow(dead_code, unused_imports)]
use super::*;

#[cfg(test)]
mod domain_suite_35_tests {
    use super::*;
    use ql_ad::Dual;
    #[test]
    fn propagator_budget() {
        let s = BouchaudWebsterPropagatorImpactSpec {
            metaorder_size_q: 1.0,
            daily_volume_vd: 10.0,
            daily_volatility_sigma: 0.2,
            y_prefactor: 1.0,
            propagator_exponent_beta: 0.5,
            propagator_scale_g0: 1.0,
            regularization_tau0: 0.01,
            temporary_impact_eta: 0.1,
            risk_aversion_lambda: 0.1,
            horizon: 1.0,
            num_slices: 8,
        };
        let r = solve_bouchaud_webster_square_root_and_propagator_execution(&s);
        assert!((r.optimal_u_shaped_trades.iter().sum::<f64>() - 1.0).abs() < 1e-8);
        assert!(r.optimal_propagator_cost <= r.twap_propagator_cost + 1e-8);
    }

    #[test]
    fn dual_fd_parity() {
        fn mk<T: Real>(x: T) -> BouchaudWebsterPropagatorImpactSpec<T> {
            BouchaudWebsterPropagatorImpactSpec {
                metaorder_size_q: x,
                daily_volume_vd: T::from_f64(10.0),
                daily_volatility_sigma: T::from_f64(0.2),
                y_prefactor: T::one(),
                propagator_exponent_beta: T::from_f64(0.5),
                propagator_scale_g0: T::one(),
                regularization_tau0: T::from_f64(0.01),
                temporary_impact_eta: T::from_f64(0.1),
                risk_aversion_lambda: T::from_f64(0.1),
                horizon: T::one(),
                num_slices: 8,
            }
        }
        let h = 1e-5;
        let fd = (solve_bouchaud_webster_square_root_and_propagator_execution(&mk(1.0 + h))
            .optimal_propagator_cost
            .val()
            - solve_bouchaud_webster_square_root_and_propagator_execution(&mk(1.0 - h))
                .optimal_propagator_cost
                .val())
            / (2.0 * h);
        let ad = solve_bouchaud_webster_square_root_and_propagator_execution(&mk(
            Dual::<1>::variable(1.0, 0),
        ))
        .optimal_propagator_cost;
        assert!((ad.d[0] - fd).abs() < 1e-5);
    }
}

#[cfg(test)]
mod domain_suite_26_tests {
    use super::*;
    #[test]
    fn suite26_multi_asset_matches_1d_and_twap() {
        let one_d = almgren_chriss_execution(&AlmgrenChrissSpec {
            initial_inventory: 1000.0,
            horizon: 1.0,
            num_steps: 5,
            volatility: 0.2,
            temporary_impact: 1e-4,
            permanent_impact: 5e-5,
            risk_aversion: 1e-4,
        });
        let multi_1d = multi_asset_almgren_chriss_execution(&MultiAssetAlmgrenChrissSpec {
            initial_inventory: vec![1000.0],
            horizon: 1.0,
            num_steps: 5,
            covariance: vec![vec![0.04]],
            temporary_impact: vec![vec![1e-4]],
            permanent_impact: vec![vec![5e-5]],
            risk_aversion: 1e-4,
        });
        for k in 0..=5 {
            assert!((one_d.inventory_schedule[k] - multi_1d.inventory_schedule[k][0]).abs() < 1e-9);
        }
        assert!((one_d.expected_cost - multi_1d.expected_cost).abs() < 1e-9);
        assert!((one_d.cost_variance - multi_1d.cost_variance).abs() < 1e-9);
    }
}

#[cfg(test)]
mod domain_suite_29_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kratz_schoeneborn_dark_pool_monotonicity_delay_and_ad() {
        let mut s = DarkLitRoutingSpec {
            initial_inventory: 100.0,
            horizon: 1.0,
            num_steps: 4,
            volatility: 0.20,
            lit_temporary_impact: 1e-3,
            lit_permanent_impact: 2e-4,
            dark_fill_intensity: 0.0,
            risk_aversion: 0.0,
        };
        let no_dark = optimal_dark_lit_execution(&s);
        s.dark_fill_intensity = 1.5;
        let with_dark = optimal_dark_lit_execution(&s);
        assert!(with_dark.expected_total_cost < no_dark.expected_total_cost);
        assert!(with_dark.lit_trading_rate_schedule[0] < with_dark.lit_trading_rate_schedule[4]);

        let h = 1e-5;
        let eval_theta = |th: f64| {
            let mut sp = s;
            sp.dark_fill_intensity = th;
            optimal_dark_lit_execution(&sp).expected_total_cost
        };
        let fd = (eval_theta(1.5 + h) - eval_theta(1.5 - h)) / (2.0 * h);
        type D = Dual<1>;
        let sd = DarkLitRoutingSpec {
            initial_inventory: D::from_value(100.0),
            horizon: D::one(),
            num_steps: 4,
            volatility: D::from_value(0.20),
            lit_temporary_impact: D::from_value(1e-3),
            lit_permanent_impact: D::from_value(2e-4),
            dark_fill_intensity: D::variable(1.5, 0),
            risk_aversion: D::from_value(0.25),
        };
        let eval_theta_ra = |th: f64| {
            let mut sp = s;
            sp.risk_aversion = 0.25;
            sp.dark_fill_intensity = th;
            optimal_dark_lit_execution(&sp).expected_total_cost
        };
        let fd_ra = (eval_theta_ra(1.5 + h) - eval_theta_ra(1.5 - h)) / (2.0 * h);
        let ad = optimal_dark_lit_execution(&sd).expected_total_cost;
        assert!(fd < 0.0 && ad.d[0] < 0.0);
        assert!((ad.d[0] - fd_ra).abs() < 1e-6);
    }
}

#[cfg(test)]
mod domain_suite_31_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn avellaneda_stoikov_inventory_skew_symmetry_and_ad() {
        let zero_q = AvellanedaStoikovMmSpec {
            mid_price: 100.0,
            initial_inventory: 0.0,
            horizon: 1.0,
            num_steps: 10,
            volatility: 0.20,
            risk_aversion: 0.5,
            order_book_kappa: 1.5,
            base_arrival_intensity: 10.0,
            alpha_drift: 0.0,
        };
        let rep0 = solve_avellaneda_stoikov_market_making(&zero_q);
        assert!((rep0.reservation_price - 100.0).abs() < 1e-12);
        assert!((rep0.bid_fill_intensity - rep0.ask_fill_intensity).abs() < 1e-12);

        let mut long_q = zero_q;
        long_q.initial_inventory = 5.0;
        let rep_long = solve_avellaneda_stoikov_market_making(&long_q);
        // Long inventory skews reservation price downward and increases ask fill intensity vs bid
        assert!(rep_long.reservation_price < 100.0);
        assert!(rep_long.ask_fill_intensity > rep_long.bid_fill_intensity);
        assert!(
            rep_long
                .expected_inventory_trajectory
                .last()
                .copied()
                .unwrap()
                < 5.0
        );

        let h = 1e-5;
        let eval_q = |q: f64| {
            let mut s = long_q;
            s.initial_inventory = q;
            solve_avellaneda_stoikov_market_making(&s).optimal_bid_quote
        };
        let fd = (eval_q(5.0 + h) - eval_q(5.0 - h)) / (2.0 * h);
        type D = Dual<1>;
        let spec_d = AvellanedaStoikovMmSpec {
            mid_price: D::from_value(100.0),
            initial_inventory: D::variable(5.0, 0),
            horizon: D::one(),
            num_steps: 10,
            volatility: D::from_value(0.20),
            risk_aversion: D::from_value(0.5),
            order_book_kappa: D::from_value(1.5),
            base_arrival_intensity: D::from_value(10.0),
            alpha_drift: D::zero(),
        };
        let ad = solve_avellaneda_stoikov_market_making(&spec_d).optimal_bid_quote;
        assert!(ad.d[0] < 0.0);
        assert!((ad.d[0] - fd).abs() < 1e-6);
    }
}

#[cfg(test)]
mod domain_suite_32_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn alfonsi_fruth_schied_block_collapse_twap_outperformance_and_ad() {
        // When shape_exponent_alpha == 0.0 (Block LOB), Model 1 and Model 2 coincide and match Obizhaeva-Wang
        let block_spec = AlfonsiFruthSchiedLobSpec {
            total_order_size: 100.0,
            horizon: 1.0,
            num_intervals: 4,
            lob_density_q: 50.0,
            shape_exponent_alpha: 0.0,
            resilience_rho: 1.2,
        };
        let r_block = solve_alfonsi_fruth_schied_lob_execution(&block_spec);
        for k in 0..=4 {
            assert!(
                (r_block.volume_resilience_trades[k] - r_block.spread_resilience_trades[k]).abs()
                    < 1e-10
            );
        }
        assert!(
            (r_block.volume_resilience_trades[0] - r_block.volume_resilience_trades[4]).abs()
                < 1e-10
        );

        // Power-law decaying LOB (alpha = 0.5): strictly outperforms TWAP and satisfies volume conservation
        let power_spec = AlfonsiFruthSchiedLobSpec {
            shape_exponent_alpha: 0.5,
            ..block_spec
        };
        let r_pow = solve_alfonsi_fruth_schied_lob_execution(&power_spec);
        let sum_v: f64 = r_pow.volume_resilience_trades.iter().sum();
        let sum_s: f64 = r_pow.spread_resilience_trades.iter().sum();
        assert!((sum_v - 100.0).abs() < 1e-12);
        assert!((sum_s - 100.0).abs() < 1e-12);
        assert!(r_pow.cost_savings_vs_twap > 0.0);

        let h = 1e-5;
        let eval_rho = |rho: f64| {
            let mut s = power_spec;
            s.resilience_rho = rho;
            solve_alfonsi_fruth_schied_lob_execution(&s).volume_resilience_cost
        };
        let fd = (eval_rho(1.2 + h) - eval_rho(1.2 - h)) / (2.0 * h);
        type D = Dual<1>;
        let spec_d = AlfonsiFruthSchiedLobSpec {
            total_order_size: D::from_value(100.0),
            horizon: D::one(),
            num_intervals: 4,
            lob_density_q: D::from_value(50.0),
            shape_exponent_alpha: D::from_value(0.5),
            resilience_rho: D::variable(1.2, 0),
        };
        let ad = solve_alfonsi_fruth_schied_lob_execution(&spec_d).volume_resilience_cost;
        assert!(ad.d[0] < 0.0);
        assert!((ad.d[0] - fd).abs() < 1e-5);
    }
}

#[cfg(test)]
mod domain_suite_33_tests {
    use super::*;

    #[test]
    fn terminal_penalty_changes_inventory_smoothly() {
        let base = CarteaJaimungalAlphaExecutionSpec {
            initial_inventory: 1.0,
            horizon: 1.0,
            num_steps: 8,
            temporary_impact_k: 1.0,
            permanent_impact_b: 0.1,
            inventory_penalty_phi: 0.2,
            terminal_penalty_a: 0.0,
            initial_alpha_signal: 0.1,
            alpha_mean_reversion_kappa: 1.0,
            alpha_volatility: 0.2,
        };
        let mut penalized = base;
        penalized.terminal_penalty_a = 0.5;
        let r0 = solve_cartea_jaimungal_alpha_execution(&base);
        let r1 = solve_cartea_jaimungal_alpha_execution(&penalized);
        assert!((r0.inventory_trajectory[1] - r1.inventory_trajectory[1]).abs() > 1e-10);
        assert!(r0.inventory_trajectory.last().unwrap().val().is_finite());
    }
}

#[cfg(test)]
mod domain_suite_34_tests {
    use super::*;
    use ql_ad::Dual;
    #[test]
    fn gueant_semi_implicit_values_positive() {
        let s = GueantLehalleMarketMakingSpec {
            max_inventory_q: 2,
            current_inventory_q: 0,
            horizon: 1.0,
            num_time_steps: 8,
            volatility: 0.2,
            risk_aversion_gamma: 0.5,
            intensity_decay_k: 1.2,
            base_intensity_a: 2.0,
            terminal_inventory_penalty: 0.1,
            adverse_selection_zeta: 0.0,
        };
        let r = solve_gueant_lehalle_bounded_market_making(&s);
        assert!(
            r.value_function_theta_grid
                .iter()
                .all(|x| x.val().is_finite() && x.val() > 0.0)
        );
        let h = 1e-5;
        let mut up = s;
        up.volatility += h;
        let mut dn = s;
        dn.volatility -= h;
        let fd = (solve_gueant_lehalle_bounded_market_making(&up).current_optimal_bid_offset
            - solve_gueant_lehalle_bounded_market_making(&dn).current_optimal_bid_offset)
            / (2.0 * h);
        let ad = solve_gueant_lehalle_bounded_market_making(&GueantLehalleMarketMakingSpec {
            max_inventory_q: 2,
            current_inventory_q: 0,
            horizon: Dual::<1>::from_value(1.0),
            num_time_steps: 8,
            volatility: Dual::<1>::variable(0.2, 0),
            risk_aversion_gamma: Dual::<1>::from_value(0.5),
            intensity_decay_k: Dual::<1>::from_value(1.2),
            base_intensity_a: Dual::<1>::from_value(2.0),
            terminal_inventory_penalty: Dual::<1>::from_value(0.1),
            adverse_selection_zeta: Dual::<1>::from_value(0.0),
        });
        assert!((ad.current_optimal_bid_offset.d[0] - fd).abs() < 1e-5);
    }
}

#[cfg(test)]
mod domain_suite_36_tests {
    use super::*;
    use ql_ad::Dual;
    fn mk<T: Real>(x: T) -> OharaEkopKyleMicrostructureSpec<T> {
        OharaEkopKyleMicrostructureSpec {
            fundamental_value_std: T::from_f64(1.0),
            noise_trader_volume_std: T::from_f64(2.0),
            alpha_info_event_prob: x,
            delta_bad_news_prob: T::from_f64(0.4),
            mu_informed_arrival_rate: T::from_f64(1.0),
            epsilon_uninformed_buy_rate: T::from_f64(2.0),
            epsilon_uninformed_sell_rate: T::from_f64(2.0),
            fundamental_low: T::from_f64(95.0),
            fundamental_high: T::from_f64(105.0),
            position_value: T::from_f64(100.0),
            return_vol_daily: T::from_f64(0.02),
            z_score_alpha: T::from_f64(2.0),
            mean_relative_spread: T::from_f64(0.01),
            std_relative_spread: T::from_f64(0.002),
            etf_price: T::from_f64(101.0),
            etf_inav: T::from_f64(100.0),
            ap_creation_fee_bps: T::from_f64(5.0),
            basket_spread_bps: T::from_f64(2.0),
            etf_spread_bps: T::from_f64(3.0),
        }
    }
    #[test]
    fn micro_suite36() {
        let r = evaluate_ohara_ekop_kyle_microstructure_and_etf_band(&mk(0.2));
        assert!((r.kyle_lambda * r.kyle_insider_intensity_beta - 0.5).abs() < 1e-12);
        assert!(
            (r.glosten_milgrom_ask - r.glosten_milgrom_bid - r.glosten_milgrom_spread).abs()
                < 1e-12
        );
        assert!(r.bangia_total_lvar > r.bangia_market_var);
        let h = 1e-5;
        let fd = (evaluate_ohara_ekop_kyle_microstructure_and_etf_band(&mk(0.2 + h)).ekop_pin
            - evaluate_ohara_ekop_kyle_microstructure_and_etf_band(&mk(0.2 - h)).ekop_pin)
            / (2.0 * h);
        let ad =
            evaluate_ohara_ekop_kyle_microstructure_and_etf_band(&mk(Dual::<1>::variable(0.2, 0)))
                .ekop_pin;
        assert!((ad.d[0] - fd).abs() < 1e-5);
        let fd_lvar = (evaluate_ohara_ekop_kyle_microstructure_and_etf_band(&mk(0.2 + h))
            .bangia_total_lvar
            - evaluate_ohara_ekop_kyle_microstructure_and_etf_band(&mk(0.2 - h)).bangia_total_lvar)
            / (2.0 * h);
        let ad_lvar =
            evaluate_ohara_ekop_kyle_microstructure_and_etf_band(&mk(Dual::<1>::variable(0.2, 0)))
                .bangia_total_lvar;
        assert!((ad_lvar.d[0] - fd_lvar).abs() < 1e-5);
    }
}

#[cfg(test)]
mod domain_suite_37_tests {
    use super::*;
    use ql_ad::Dual;
    fn hs<T: Real>(x: T) -> HasbrouckDsswPriceDiscoverySpec<T> {
        HasbrouckDsswPriceDiscoverySpec {
            alpha_venue1: x,
            alpha_venue2: T::from_f64(0.3),
            sigma_venue1: T::from_f64(0.1),
            sigma_venue2: T::from_f64(0.12),
            venue_innovation_corr: T::from_f64(0.2),
            fundamental_dividend: T::one(),
            risk_free_rate: T::from_f64(0.02),
            noise_trader_share_mu: T::from_f64(0.2),
            noise_trader_sentiment_mean: T::from_f64(0.1),
            noise_trader_sentiment_var: T::from_f64(0.1),
            arbitrageur_risk_aversion_gamma: T::from_f64(2.0),
        }
    }
    #[test]
    fn hasbrouck_dual_fd_and_partition() {
        let r = evaluate_hasbrouck_information_share_and_dssw_limits_to_arb(&hs(0.2));
        assert!((r.gonzalo_granger_cs_venue1 + r.gonzalo_granger_cs_venue2 - 1.0).abs() < 1e-12);
        assert!(
            (r.hasbrouck_is_midpoint_venue1 + r.hasbrouck_is_midpoint_venue2 - 1.0).abs() < 1e-12
        );
        let h = 1e-5;
        let fd = (evaluate_hasbrouck_information_share_and_dssw_limits_to_arb(&hs(0.2 + h))
            .efficient_price_innovation_var
            .val()
            - evaluate_hasbrouck_information_share_and_dssw_limits_to_arb(&hs(0.2 - h))
                .efficient_price_innovation_var
                .val())
            / (2.0 * h);
        let ad = evaluate_hasbrouck_information_share_and_dssw_limits_to_arb(&hs(
            Dual::<1>::variable(0.2, 0),
        ))
        .efficient_price_innovation_var;
        assert!((ad.d[0] - fd).abs() < 1e-5);
        let mut s0 = hs(0.2);
        s0.venue_innovation_corr = 0.0;
        let r0 = evaluate_hasbrouck_information_share_and_dssw_limits_to_arb(&s0);
        assert!((r0.hasbrouck_is_upper_venue1 - r0.hasbrouck_is_lower_venue1).abs() < 1e-12);
    }
}

#[cfg(test)]
mod domain_suite_38_tests {
    use super::*;
    use ql_ad::Dual;
    fn spec<T: Real>(omega: T) -> EngleRussellAcdTradeDurationSpec<T> {
        EngleRussellAcdTradeDurationSpec {
            inter_trade_durations: vec![T::one(), T::from_f64(1.2), T::from_f64(0.9)],
            omega,
            alpha: T::from_f64(0.2),
            beta: T::from_f64(0.5),
            weibull_shape_gamma: T::one(),
            initial_expected_duration: T::one(),
            elapsed_time_since_last_trade: T::from_f64(0.5),
            base_price_impact_bps: T::from_f64(2.0),
            duration_impact_elasticity: T::from_f64(0.5),
        }
    }
    #[test]
    fn acd_invariants_and_dual_fd() {
        let r = evaluate_engle_russell_acd_trade_duration_and_hazard(&spec(0.2));
        assert!(r.acd_persistence < 1.0);
        assert!(
            (r.wacd_instantaneous_hazard_rate - 1.0 / r.next_expected_duration_psi_n1).abs()
                < 1e-12
        );
        let h = 1e-5;
        let fd = (evaluate_engle_russell_acd_trade_duration_and_hazard(&spec(0.2 + h))
            .next_expected_duration_psi_n1
            - evaluate_engle_russell_acd_trade_duration_and_hazard(&spec(0.2 - h))
                .next_expected_duration_psi_n1)
            / (2.0 * h);
        let ad = evaluate_engle_russell_acd_trade_duration_and_hazard(&spec(Dual::<1>::variable(
            0.2, 0,
        )))
        .next_expected_duration_psi_n1;
        assert!((ad.d[0] - fd).abs() < 1e-5);
    }
}

#[cfg(test)]
mod domain_suite_39_tests {
    use super::*;
    use ql_ad::Dual;
    fn make<T: Real>(x: T) -> HarrisRollCorwinSchultzMicrostructureSpec<T> {
        HarrisRollCorwinSchultzMicrostructureSpec {
            trade_prices: vec![x, T::from_f64(100.1), T::from_f64(99.9)],
            daily_highs: vec![T::from_f64(101.0), T::from_f64(102.0)],
            daily_lows: vec![T::from_f64(99.0), T::from_f64(98.0)],
            daily_dollar_volumes: vec![T::from_f64(1e6), T::from_f64(1.1e6)],
            decision_price: T::from_f64(100.0),
            arrival_price: T::from_f64(100.0),
            child_fill_quantities: vec![T::from_f64(10.0)],
            child_fill_prices: vec![x],
            total_order_quantity: T::from_f64(20.0),
            post_trade_benchmark_price: T::from_f64(100.3),
            explicit_commissions: T::from_f64(0.1),
        }
    }
    #[test]
    fn dual_fd_parity() {
        let h = 1e-5;
        let fd = (analyze_harris_roll_corwin_schultz_microstructure(&make(100.0 + h))
            .perold_total_implementation_shortfall
            - analyze_harris_roll_corwin_schultz_microstructure(&make(100.0 - h))
                .perold_total_implementation_shortfall)
            / (2.0 * h);
        let d =
            analyze_harris_roll_corwin_schultz_microstructure(&make(Dual::<1>::variable(100.0, 0)))
                .perold_total_implementation_shortfall;
        assert!(d.d[0].abs() > 1e-6 && (d.d[0] - fd).abs() < 1e-5);
    }

    #[test]
    fn suite39_invariants() {
        let r = analyze_harris_roll_corwin_schultz_microstructure(&make(100.0));
        assert!(r.perold_identity_conservation_error < 1e-12);
        assert!(r.corwin_schultz_high_low_spread >= 0.0);
        assert!(r.parkinson_high_low_volatility > 0.0);
    }
}

#[cfg(test)]
mod domain_suite_40_tests {
    use super::*;
    use ql_ad::Dual;
    fn mk<T: Real>(x: T) -> MitchellPedersenKratzDarkPoolSpiralSpec<T> {
        MitchellPedersenKratzDarkPoolSpiralSpec {
            initial_inventory_shares: T::from_f64(1000.0) + x,
            reference_price: T::from_f64(100.0),
            execution_horizon_days: T::from_f64(5.0),
            daily_volatility: T::from_f64(0.02),
            lit_temporary_impact_eta: T::from_f64(1e-4),
            lit_permanent_impact_gamma: T::from_f64(2e-4),
            risk_aversion_lambda: T::from_f64(0.1),
            dark_pool_poisson_intensity: T::from_f64(0.3),
            dark_pool_adverse_selection_bps: T::from_f64(5.0),
            specialist_immediate_capital: T::from_f64(1e5),
            slow_moving_external_capital: T::from_f64(2e5),
            capital_arrival_speed_beta: T::from_f64(0.4),
        }
    }
    #[test]
    fn dark_pool_invariants_and_dual() {
        let r = evaluate_mitchell_pedersen_slow_capital_and_kratz_dark_pool(&mk(0.0));
        assert!(r.kratz_schoneborn_dark_lit_cost < r.almgren_chriss_lit_only_cost);
        assert!(
            r.mitchell_pedersen_horizon_fire_sale_discount_bps
                < r.mitchell_pedersen_initial_fire_sale_discount_bps
        );
        let h = 1e-5;
        let fd = (evaluate_mitchell_pedersen_slow_capital_and_kratz_dark_pool(&mk(h))
            .almgren_chriss_lit_only_cost
            - evaluate_mitchell_pedersen_slow_capital_and_kratz_dark_pool(&mk(-h))
                .almgren_chriss_lit_only_cost)
            / (2.0 * h);
        let ad = evaluate_mitchell_pedersen_slow_capital_and_kratz_dark_pool(&mk(
            Dual::<1>::variable(0.0, 0),
        ))
        .almgren_chriss_lit_only_cost;
        assert!((ad.d[0] - fd).abs() < 1e-5);
    }
}

#[cfg(test)]
mod domain_suite_41_tests {
    use super::*;
    use ql_ad::Dual;
    #[test]
    fn lob_invariants_and_dual() {
        fn mk<T: Real>(x: T) -> CarteaJaimungalPenalvaLobFillHjbSpec<T> {
            CarteaJaimungalPenalvaLobFillHjbSpec {
                initial_inventory: 10,
                horizon_seconds: x,
                base_arrival_rate_lambda: T::from_f64(0.5),
                fill_decay_kappa: T::one(),
                running_inventory_penalty_phi: T::from_f64(0.01),
                terminal_liquidation_penalty_alpha: T::from_f64(0.1),
                ofi_short_term_drift: T::from_f64(0.02),
                adverse_selection_cost: T::from_f64(0.01),
            }
        }
        let r = solve_cartea_jaimungal_penalva_lob_fill_hjb(&mk(60.0));
        assert!(r.optimal_limit_depths_by_q[1] > r.optimal_limit_depths_by_q[10]);
        let h = 1e-5;
        let fd = (solve_cartea_jaimungal_penalva_lob_fill_hjb(&mk(60.0 + h))
            .optimal_limit_depths_by_q[1]
            - solve_cartea_jaimungal_penalva_lob_fill_hjb(&mk(60.0 - h)).optimal_limit_depths_by_q
                [1])
            / (2.0 * h);
        let ad = solve_cartea_jaimungal_penalva_lob_fill_hjb(&mk(Dual::<1>::variable(60.0, 0)))
            .optimal_limit_depths_by_q[1];
        assert!(ad.d[0].abs() > 1e-6 && (ad.d[0] - fd).abs() < 1e-5);
    }
}

#[cfg(test)]
mod kyle_obizhaeva_microstructure_invariance_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kyle_obizhaeva_microstructure_invariance_invariants_and_ad_parity() {
        let base = KyleObizhaevaMicrostructureInvarianceSpec {
            order_size_shares_q: 25_000.0_f64,
            daily_trading_volume_v: 1_200_000.0_f64,
            stock_price_p: 85.0_f64,
            daily_return_volatility_sigma: 0.018_f64,
            invariance_dollar_bet_var_i_star: 25_000.0_f64,
            linear_impact_calibration_c_lambda: 0.32_f64,
            bid_ask_spread_calibration_c_s: 0.08_f64,
        };
        let r0 = evaluate_kyle_obizhaeva_microstructure_invariance_execution(&base);
        assert!(r0.invariance_proportional_cost_bps > 0.0);
        assert!(r0.invariance_total_dollar_execution_cost > 0.0);

        let x0 = [
            base.order_size_shares_q,
            base.daily_trading_volume_v,
            base.stock_price_p,
            base.daily_return_volatility_sigma,
            base.invariance_dollar_bet_var_i_star,
            base.linear_impact_calibration_c_lambda,
            base.bid_ask_spread_calibration_c_s,
        ];
        let mut xd = [Dual::<7>::from_f64(0.0); 7];
        for i in 0..7 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_kyle_obizhaeva_microstructure_invariance_execution(
            &KyleObizhaevaMicrostructureInvarianceSpec {
                order_size_shares_q: xd[0],
                daily_trading_volume_v: xd[1],
                stock_price_p: xd[2],
                daily_return_volatility_sigma: xd[3],
                invariance_dollar_bet_var_i_star: xd[4],
                linear_impact_calibration_c_lambda: xd[5],
                bid_ask_spread_calibration_c_s: xd[6],
            },
        );
        let h = 1e-4;
        for i in 0..7 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_kyle_obizhaeva_microstructure_invariance_execution(
                &KyleObizhaevaMicrostructureInvarianceSpec {
                    order_size_shares_q: xp[0],
                    daily_trading_volume_v: xp[1],
                    stock_price_p: xp[2],
                    daily_return_volatility_sigma: xp[3],
                    invariance_dollar_bet_var_i_star: xp[4],
                    linear_impact_calibration_c_lambda: xp[5],
                    bid_ask_spread_calibration_c_s: xp[6],
                },
            );
            let rm = evaluate_kyle_obizhaeva_microstructure_invariance_execution(
                &KyleObizhaevaMicrostructureInvarianceSpec {
                    order_size_shares_q: xm[0],
                    daily_trading_volume_v: xm[1],
                    stock_price_p: xm[2],
                    daily_return_volatility_sigma: xm[3],
                    invariance_dollar_bet_var_i_star: xm[4],
                    linear_impact_calibration_c_lambda: xm[5],
                    bid_ask_spread_calibration_c_s: xm[6],
                },
            );
            let fd = (rp.invariance_total_dollar_execution_cost
                - rm.invariance_total_dollar_execution_cost)
                / (2.0 * h);
            assert!(rad.invariance_total_dollar_execution_cost.d[i].abs() > 1e-6);
            assert!(
                (rad.invariance_total_dollar_execution_cost.d[i] - fd).abs()
                    <= 1e-4 * fd.abs().max_val(1.0)
            );
        }
    }
}

#[cfg(test)]
mod budish_cramton_shim_frequent_batch_auction_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn budish_cramton_shim_frequent_batch_auction_invariants_and_ad_parity() {
        let base = BudishCramtonShimFrequentBatchAuctionSpec {
            fundamental_jump_intensity_lambda_j: 1.8_f64,
            investor_arrival_intensity_lambda_i: 8.5_f64,
            mean_jump_size_sigma_j: 0.045_f64,
            competing_hft_count_n: 6.0_f64,
            speed_technology_cost_c_speed: 0.012_f64,
            reaction_latency_delta: 0.001_f64,
            batch_auction_interval_tau: 0.100_f64,
        };
        let r0 = evaluate_budish_cramton_shim_frequent_batch_auction_sniping(&base);
        assert!(r0.frequent_batch_auction_spread < r0.continuous_lob_equilibrium_spread);
        assert!(r0.sniping_latency_tax_elimination_gain > 0.0);

        let x0 = [
            base.fundamental_jump_intensity_lambda_j,
            base.investor_arrival_intensity_lambda_i,
            base.mean_jump_size_sigma_j,
            base.competing_hft_count_n,
            base.speed_technology_cost_c_speed,
            base.reaction_latency_delta,
            base.batch_auction_interval_tau,
        ];
        let mut xd = [Dual::<7>::from_f64(0.0); 7];
        for i in 0..7 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_budish_cramton_shim_frequent_batch_auction_sniping(
            &BudishCramtonShimFrequentBatchAuctionSpec {
                fundamental_jump_intensity_lambda_j: xd[0],
                investor_arrival_intensity_lambda_i: xd[1],
                mean_jump_size_sigma_j: xd[2],
                competing_hft_count_n: xd[3],
                speed_technology_cost_c_speed: xd[4],
                reaction_latency_delta: xd[5],
                batch_auction_interval_tau: xd[6],
            },
        );
        let h = 1e-7;
        for i in 0..7 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_budish_cramton_shim_frequent_batch_auction_sniping(
                &BudishCramtonShimFrequentBatchAuctionSpec {
                    fundamental_jump_intensity_lambda_j: xp[0],
                    investor_arrival_intensity_lambda_i: xp[1],
                    mean_jump_size_sigma_j: xp[2],
                    competing_hft_count_n: xp[3],
                    speed_technology_cost_c_speed: xp[4],
                    reaction_latency_delta: xp[5],
                    batch_auction_interval_tau: xp[6],
                },
            );
            let rm = evaluate_budish_cramton_shim_frequent_batch_auction_sniping(
                &BudishCramtonShimFrequentBatchAuctionSpec {
                    fundamental_jump_intensity_lambda_j: xm[0],
                    investor_arrival_intensity_lambda_i: xm[1],
                    mean_jump_size_sigma_j: xm[2],
                    competing_hft_count_n: xm[3],
                    speed_technology_cost_c_speed: xm[4],
                    reaction_latency_delta: xm[5],
                    batch_auction_interval_tau: xm[6],
                },
            );
            let fd = (rp.sniping_latency_tax_elimination_gain
                - rm.sniping_latency_tax_elimination_gain)
                / (2.0 * h);
            assert!(rad.sniping_latency_tax_elimination_gain.d[i].abs() > 1e-9);
            assert!((rad.sniping_latency_tax_elimination_gain.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod biais_foucault_moinas_fast_trading_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn biais_foucault_moinas_fast_trading_invariants_and_ad_parity() {
        let base = BiaisFoucaultMoinasFastTradingSpec {
            fast_search_gains_from_trade_g: 0.42_f64,
            adverse_selection_rent_a: 0.28_f64,
            fast_trading_technology_cost_c: 0.38_f64,
            institutional_type_dispersion_sigma: 0.25_f64,
            illiquidity_deadweight_multiplier_lambda: 0.35_f64,
        };
        let r0 = evaluate_biais_foucault_moinas_equilibrium_fast_trading(&base);
        // BFM (2015, Proposition 3): laissez-faire fast fraction exceeds social optimum
        assert!(
            r0.laissez_faire_fast_fraction_alpha_eq > r0.socially_optimal_fast_fraction_alpha_opt
        );
        assert!(r0.fast_trading_overinvestment_wedge > 0.0);
        assert!(r0.pigouvian_fast_trading_tax > base.adverse_selection_rent_a);

        let x0 = [
            base.fast_search_gains_from_trade_g,
            base.adverse_selection_rent_a,
            base.fast_trading_technology_cost_c,
            base.institutional_type_dispersion_sigma,
            base.illiquidity_deadweight_multiplier_lambda,
        ];
        let mut xd = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_biais_foucault_moinas_equilibrium_fast_trading(
            &BiaisFoucaultMoinasFastTradingSpec {
                fast_search_gains_from_trade_g: xd[0],
                adverse_selection_rent_a: xd[1],
                fast_trading_technology_cost_c: xd[2],
                institutional_type_dispersion_sigma: xd[3],
                illiquidity_deadweight_multiplier_lambda: xd[4],
            },
        );
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_biais_foucault_moinas_equilibrium_fast_trading(
                &BiaisFoucaultMoinasFastTradingSpec {
                    fast_search_gains_from_trade_g: xp[0],
                    adverse_selection_rent_a: xp[1],
                    fast_trading_technology_cost_c: xp[2],
                    institutional_type_dispersion_sigma: xp[3],
                    illiquidity_deadweight_multiplier_lambda: xp[4],
                },
            );
            let rm = evaluate_biais_foucault_moinas_equilibrium_fast_trading(
                &BiaisFoucaultMoinasFastTradingSpec {
                    fast_search_gains_from_trade_g: xm[0],
                    adverse_selection_rent_a: xm[1],
                    fast_trading_technology_cost_c: xm[2],
                    institutional_type_dispersion_sigma: xm[3],
                    illiquidity_deadweight_multiplier_lambda: xm[4],
                },
            );
            let gp = rp.fast_trading_overinvestment_wedge + rp.pigouvian_fast_trading_tax;
            let gm = rm.fast_trading_overinvestment_wedge + rm.pigouvian_fast_trading_tax;
            let gad = rad.fast_trading_overinvestment_wedge + rad.pigouvian_fast_trading_tax;
            let fd = (gp - gm) / (2.0 * h);
            assert!(gad.d[i].abs() > 1e-9);
            assert!((gad.d[i] - fd).abs() < 1e-6);
        }
    }
}

#[cfg(test)]
mod menkveld_multi_venue_hft_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn menkveld_multi_venue_hft_invariants_and_ad_parity() {
        let base = MenkveldMultiVenueHftMarketMakingSpec {
            quoted_half_spread_bps: 1.85_f64,
            passive_venue_volume_v: 25_000.0_f64,
            adverse_selection_fill_fraction_alpha: 0.36_f64,
            entrant_venue_maker_rebate_bps: 0.28_f64,
            rms_inventory_position_i: 42.0_f64,
            inventory_mean_reversion_speed_kappa: 8.5_f64,
            intraday_volatility_sigma: 0.018_f64,
        };
        let r0 = evaluate_menkveld_multi_venue_hft_market_making(&base);
        assert!(r0.price_positioning_spread_revenue > 0.0);
        assert!(r0.multi_venue_rebate_revenue > 0.0);
        assert!(r0.inventory_holding_cost_loss > 0.0);
        assert!(r0.net_hft_market_making_profit > 0.0);

        let x0 = [
            base.quoted_half_spread_bps,
            base.passive_venue_volume_v,
            base.adverse_selection_fill_fraction_alpha,
            base.entrant_venue_maker_rebate_bps,
            base.rms_inventory_position_i,
            base.inventory_mean_reversion_speed_kappa,
            base.intraday_volatility_sigma,
        ];
        let mut xd = [Dual::<7>::from_f64(0.0); 7];
        for i in 0..7 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_menkveld_multi_venue_hft_market_making(
            &MenkveldMultiVenueHftMarketMakingSpec {
                quoted_half_spread_bps: xd[0],
                passive_venue_volume_v: xd[1],
                adverse_selection_fill_fraction_alpha: xd[2],
                entrant_venue_maker_rebate_bps: xd[3],
                rms_inventory_position_i: xd[4],
                inventory_mean_reversion_speed_kappa: xd[5],
                intraday_volatility_sigma: xd[6],
            },
        );
        let h = 1e-6;
        for i in 0..7 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_menkveld_multi_venue_hft_market_making(
                &MenkveldMultiVenueHftMarketMakingSpec {
                    quoted_half_spread_bps: xp[0],
                    passive_venue_volume_v: xp[1],
                    adverse_selection_fill_fraction_alpha: xp[2],
                    entrant_venue_maker_rebate_bps: xp[3],
                    rms_inventory_position_i: xp[4],
                    inventory_mean_reversion_speed_kappa: xp[5],
                    intraday_volatility_sigma: xp[6],
                },
            );
            let rm = evaluate_menkveld_multi_venue_hft_market_making(
                &MenkveldMultiVenueHftMarketMakingSpec {
                    quoted_half_spread_bps: xm[0],
                    passive_venue_volume_v: xm[1],
                    adverse_selection_fill_fraction_alpha: xm[2],
                    entrant_venue_maker_rebate_bps: xm[3],
                    rms_inventory_position_i: xm[4],
                    inventory_mean_reversion_speed_kappa: xm[5],
                    intraday_volatility_sigma: xm[6],
                },
            );
            let fd =
                (rp.net_hft_market_making_profit - rm.net_hft_market_making_profit) / (2.0 * h);
            assert!(rad.net_hft_market_making_profit.d[i].abs() > 1e-9);
            assert!((rad.net_hft_market_making_profit.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod back_baruch_glosten_kyle_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn back_baruch_glosten_kyle_invariants_and_ad_parity() {
        let base = BackBaruchGlostenMilgromKyleSpec {
            posterior_high_value_belief_p: 0.42_f64,
            noise_trader_arrival_intensity_beta: 18.0_f64,
            discrete_order_lot_size_dq: 0.25_f64,
            remaining_horizon_tau: 0.75_f64,
            fundamental_value_spread_dv: 4.50_f64,
        };
        let r0 = evaluate_back_baruch_glosten_milgrom_kyle_equivalence(&base);
        assert!(r0.limiting_kyle_lambda_price_impact > 0.5);
        assert!(r0.glosten_milgrom_instantaneous_bid_ask_spread > 0.1);
        assert!(r0.informed_mixing_trading_intensity > 5.0);
        assert!(r0.informed_trader_expected_value_function > 1.0);

        let x0 = [
            base.posterior_high_value_belief_p,
            base.noise_trader_arrival_intensity_beta,
            base.discrete_order_lot_size_dq,
            base.remaining_horizon_tau,
            base.fundamental_value_spread_dv,
        ];
        let mut xd = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_back_baruch_glosten_milgrom_kyle_equivalence(
            &BackBaruchGlostenMilgromKyleSpec {
                posterior_high_value_belief_p: xd[0],
                noise_trader_arrival_intensity_beta: xd[1],
                discrete_order_lot_size_dq: xd[2],
                remaining_horizon_tau: xd[3],
                fundamental_value_spread_dv: xd[4],
            },
        );
        let h = 1e-7;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_back_baruch_glosten_milgrom_kyle_equivalence(
                &BackBaruchGlostenMilgromKyleSpec {
                    posterior_high_value_belief_p: xp[0],
                    noise_trader_arrival_intensity_beta: xp[1],
                    discrete_order_lot_size_dq: xp[2],
                    remaining_horizon_tau: xp[3],
                    fundamental_value_spread_dv: xp[4],
                },
            );
            let rm = evaluate_back_baruch_glosten_milgrom_kyle_equivalence(
                &BackBaruchGlostenMilgromKyleSpec {
                    posterior_high_value_belief_p: xm[0],
                    noise_trader_arrival_intensity_beta: xm[1],
                    discrete_order_lot_size_dq: xm[2],
                    remaining_horizon_tau: xm[3],
                    fundamental_value_spread_dv: xm[4],
                },
            );
            let fd = (rp.glosten_milgrom_instantaneous_bid_ask_spread
                - rm.glosten_milgrom_instantaneous_bid_ask_spread)
                / (2.0 * h);
            assert!(rad.glosten_milgrom_instantaneous_bid_ask_spread.d[i].abs() > 1e-9);
            assert!((rad.glosten_milgrom_instantaneous_bid_ask_spread.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod brunnermeier_pedersen_predatory_trading_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn brunnermeier_pedersen_predatory_invariants_and_ad_parity() {
        let base = BrunnermeierPedersenPredatoryTradingExecutionConfig {
            distressed_liquidation_size: 12.0,
            permanent_impact_lambda: 0.045,
            temporary_friction_eta: 0.012,
            arbitrageur_holding_cost: 0.15,
            number_of_predators: 2.0,
        };
        let r0 = evaluate_brunnermeier_pedersen_predatory_trading_execution(&base);
        assert!(r0.predatory_distressed_liquidation_cost > r0.cooperative_liquidation_cost);
        assert!(r0.predator_expected_front_running_profit > 0.0);
        assert!(r0.price_overshooting_amplification_ratio > 1.0);

        let inputs = [
            base.distressed_liquidation_size,
            base.permanent_impact_lambda,
            base.temporary_friction_eta,
            base.arbitrageur_holding_cost,
            base.number_of_predators,
        ];
        let rad = evaluate_brunnermeier_pedersen_predatory_trading_execution(
            &BrunnermeierPedersenPredatoryTradingExecutionConfig {
                distressed_liquidation_size: Dual::<5>::variable(inputs[0], 0),
                permanent_impact_lambda: Dual::<5>::variable(inputs[1], 1),
                temporary_friction_eta: Dual::<5>::variable(inputs[2], 2),
                arbitrageur_holding_cost: Dual::<5>::variable(inputs[3], 3),
                number_of_predators: Dual::<5>::variable(inputs[4], 4),
            },
        );
        let eps = 1e-6;
        for j in 0..5 {
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_brunnermeier_pedersen_predatory_trading_execution(
                &BrunnermeierPedersenPredatoryTradingExecutionConfig {
                    distressed_liquidation_size: p[0],
                    permanent_impact_lambda: p[1],
                    temporary_friction_eta: p[2],
                    arbitrageur_holding_cost: p[3],
                    number_of_predators: p[4],
                },
            );
            let rm = evaluate_brunnermeier_pedersen_predatory_trading_execution(
                &BrunnermeierPedersenPredatoryTradingExecutionConfig {
                    distressed_liquidation_size: m[0],
                    permanent_impact_lambda: m[1],
                    temporary_friction_eta: m[2],
                    arbitrageur_holding_cost: m[3],
                    number_of_predators: m[4],
                },
            );
            let fd = (rp.predatory_distressed_liquidation_cost
                - rm.predatory_distressed_liquidation_cost)
                / (2.0 * eps);
            assert!((rad.predatory_distressed_liquidation_cost.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod foucault_hombert_rosu_news_speed_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn foucault_hombert_rosu_invariants_and_ad_parity() {
        let cfg = FoucaultHombertRosuNewsSpeedConfig::default();
        let rep = evaluate_foucault_hombert_rosu_news_speed_execution(&cfg);
        assert!(rep.fast_equilibrium_kyle_lambda > rep.slow_benchmark_kyle_lambda);
        assert!(rep.news_trading_intensity > 0.0);
        assert!(rep.news_latency_profit_share > 0.30 && rep.news_latency_profit_share < 1.0);
        assert!(rep.order_flow_autocorrelation > 0.0);

        let inputs = [
            cfg.news_innovation_variance,
            cfg.fundamental_residual_variance,
            cfg.noise_trading_variance,
            cfg.fundamental_decay_rate,
            cfg.latency_advantage_factor,
        ];
        let dual_cfg = FoucaultHombertRosuNewsSpeedConfig {
            news_innovation_variance: Dual::<5>::variable(inputs[0], 0),
            fundamental_residual_variance: Dual::<5>::variable(inputs[1], 1),
            noise_trading_variance: Dual::<5>::variable(inputs[2], 2),
            fundamental_decay_rate: Dual::<5>::variable(inputs[3], 3),
            latency_advantage_factor: Dual::<5>::variable(inputs[4], 4),
        };
        let ad_rep = evaluate_foucault_hombert_rosu_news_speed_execution(&dual_cfg);
        let ad_obj = ad_rep.fast_equilibrium_kyle_lambda
            + ad_rep.news_trading_intensity
            + ad_rep.news_latency_profit_share
            + ad_rep.order_flow_autocorrelation;

        for j in 0..5 {
            let eps = (inputs[j].abs() * 1e-6).max(1e-12);
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_foucault_hombert_rosu_news_speed_execution(
                &FoucaultHombertRosuNewsSpeedConfig {
                    news_innovation_variance: p[0],
                    fundamental_residual_variance: p[1],
                    noise_trading_variance: p[2],
                    fundamental_decay_rate: p[3],
                    latency_advantage_factor: p[4],
                },
            );
            let rm = evaluate_foucault_hombert_rosu_news_speed_execution(
                &FoucaultHombertRosuNewsSpeedConfig {
                    news_innovation_variance: m[0],
                    fundamental_residual_variance: m[1],
                    noise_trading_variance: m[2],
                    fundamental_decay_rate: m[3],
                    latency_advantage_factor: m[4],
                },
            );
            let fp = rp.fast_equilibrium_kyle_lambda
                + rp.news_trading_intensity
                + rp.news_latency_profit_share
                + rp.order_flow_autocorrelation;
            let fm = rm.fast_equilibrium_kyle_lambda
                + rm.news_trading_intensity
                + rm.news_latency_profit_share
                + rm.order_flow_autocorrelation;
            let fd = (fp - fm) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}

#[cfg(test)]
mod cont_kukanov_stoikov_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn cont_kukanov_stoikov_invariants_and_ad_parity() {
        let cfg = ContKukanovStoikovOrderFlowImbalanceConfig {
            bid_net_order_flow: 420.0,
            ask_net_order_flow: 140.0,
            average_queue_depth: 250.0,
            impact_proportionality_coeff: 0.72,
            depth_scaling_exponent: 0.96,
        };
        let rep = evaluate_cont_kukanov_stoikov_limit_order_book_impact(&cfg);
        assert!(rep.net_order_flow_imbalance > 250.0);
        assert!(rep.depth_inverse_impact_slope > 0.0);
        assert!(rep.predicted_mid_price_change_ticks > 0.8);
        assert!(rep.ofi_linear_r_squared > 0.60 && rep.ofi_linear_r_squared < 1.0);
        assert!(rep.depth_ladder_price_changes_ticks[0] > rep.depth_ladder_price_changes_ticks[1]);
        assert!(rep.depth_ladder_price_changes_ticks[1] > rep.depth_ladder_price_changes_ticks[2]);
        assert!(rep.depth_ladder_price_changes_ticks[2] > rep.depth_ladder_price_changes_ticks[3]);

        let base = [
            cfg.bid_net_order_flow,
            cfg.ask_net_order_flow,
            cfg.average_queue_depth,
            cfg.impact_proportionality_coeff,
            cfg.depth_scaling_exponent,
        ];
        let mut dual_in = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            let mut d = [0.0; 5];
            d[i] = 1.0;
            dual_in[i] = Dual { val: base[i], d };
        }
        let d_rep = evaluate_cont_kukanov_stoikov_limit_order_book_impact(
            &ContKukanovStoikovOrderFlowImbalanceConfig {
                bid_net_order_flow: dual_in[0],
                ask_net_order_flow: dual_in[1],
                average_queue_depth: dual_in[2],
                impact_proportionality_coeff: dual_in[3],
                depth_scaling_exponent: dual_in[4],
            },
        );
        let ad_obj = d_rep.net_order_flow_imbalance * Dual::from_f64(0.01)
            + d_rep.depth_inverse_impact_slope * Dual::from_f64(50.0)
            + d_rep.predicted_mid_price_change_ticks * Dual::from_f64(1.5)
            + d_rep.ofi_linear_r_squared * Dual::from_f64(2.0);

        let h = 1e-6;
        for j in 0..5 {
            let mut p = base;
            let mut m = base;
            p[j] += h;
            m[j] -= h;
            let rp = evaluate_cont_kukanov_stoikov_limit_order_book_impact(
                &ContKukanovStoikovOrderFlowImbalanceConfig {
                    bid_net_order_flow: p[0],
                    ask_net_order_flow: p[1],
                    average_queue_depth: p[2],
                    impact_proportionality_coeff: p[3],
                    depth_scaling_exponent: p[4],
                },
            );
            let rm = evaluate_cont_kukanov_stoikov_limit_order_book_impact(
                &ContKukanovStoikovOrderFlowImbalanceConfig {
                    bid_net_order_flow: m[0],
                    ask_net_order_flow: m[1],
                    average_queue_depth: m[2],
                    impact_proportionality_coeff: m[3],
                    depth_scaling_exponent: m[4],
                },
            );
            let fp = rp.net_order_flow_imbalance * 0.01
                + rp.depth_inverse_impact_slope * 50.0
                + rp.predicted_mid_price_change_ticks * 1.5
                + rp.ofi_linear_r_squared * 2.0;
            let fm = rm.net_order_flow_imbalance * 0.01
                + rm.depth_inverse_impact_slope * 50.0
                + rm.predicted_mid_price_change_ticks * 1.5
                + rm.ofi_linear_r_squared * 2.0;
            let fd = (fp - fm) / (2.0 * h);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            assert!(ad_obj.d[j].abs() > 1e-9);
        }
    }
}

#[cfg(test)]
mod hendershott_jones_menkveld_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn hendershott_jones_menkveld_invariants_and_ad_parity() {
        let cfg = HendershottJonesMenkveldAlgoLiquidityConfig {
            algorithmic_message_intensity: 2.2,
            baseline_effective_spread_bps: 9.5,
            baseline_adverse_selection_bps: 5.8,
            algo_quote_defense_efficiency: 0.75,
            inventory_holding_cost_bps: 1.9,
        };
        let rep = evaluate_hendershott_jones_menkveld_algo_liquidity_spread(&cfg);
        assert!(rep.effective_half_spread_bps < cfg.baseline_effective_spread_bps);
        assert!(rep.adverse_selection_price_impact_bps < cfg.baseline_adverse_selection_bps);
        assert!(rep.dealer_realized_spread_bps > 1.5);
        assert!(rep.quote_driven_discovery_share > 0.60 && rep.quote_driven_discovery_share < 1.0);
        assert!(
            rep.at_intensity_effective_spreads_bps[0] > rep.at_intensity_effective_spreads_bps[1]
        );
        assert!(
            rep.at_intensity_effective_spreads_bps[1] > rep.at_intensity_effective_spreads_bps[2]
        );
        assert!(
            rep.at_intensity_effective_spreads_bps[2] > rep.at_intensity_effective_spreads_bps[3]
        );

        let base = [
            cfg.algorithmic_message_intensity,
            cfg.baseline_effective_spread_bps,
            cfg.baseline_adverse_selection_bps,
            cfg.algo_quote_defense_efficiency,
            cfg.inventory_holding_cost_bps,
        ];
        let mut dual_in = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            let mut d = [0.0; 5];
            d[i] = 1.0;
            dual_in[i] = Dual { val: base[i], d };
        }
        let d_rep = evaluate_hendershott_jones_menkveld_algo_liquidity_spread(
            &HendershottJonesMenkveldAlgoLiquidityConfig {
                algorithmic_message_intensity: dual_in[0],
                baseline_effective_spread_bps: dual_in[1],
                baseline_adverse_selection_bps: dual_in[2],
                algo_quote_defense_efficiency: dual_in[3],
                inventory_holding_cost_bps: dual_in[4],
            },
        );
        let ad_obj = d_rep.effective_half_spread_bps * Dual::from_f64(0.30)
            + d_rep.adverse_selection_price_impact_bps * Dual::from_f64(0.25)
            + d_rep.dealer_realized_spread_bps * Dual::from_f64(0.45)
            + d_rep.quote_driven_discovery_share * Dual::from_f64(3.0);

        let h = 1e-6;
        for j in 0..5 {
            let mut p = base;
            let mut m = base;
            p[j] += h;
            m[j] -= h;
            let rp = evaluate_hendershott_jones_menkveld_algo_liquidity_spread(
                &HendershottJonesMenkveldAlgoLiquidityConfig {
                    algorithmic_message_intensity: p[0],
                    baseline_effective_spread_bps: p[1],
                    baseline_adverse_selection_bps: p[2],
                    algo_quote_defense_efficiency: p[3],
                    inventory_holding_cost_bps: p[4],
                },
            );
            let rm = evaluate_hendershott_jones_menkveld_algo_liquidity_spread(
                &HendershottJonesMenkveldAlgoLiquidityConfig {
                    algorithmic_message_intensity: m[0],
                    baseline_effective_spread_bps: m[1],
                    baseline_adverse_selection_bps: m[2],
                    algo_quote_defense_efficiency: m[3],
                    inventory_holding_cost_bps: m[4],
                },
            );
            let fp = rp.effective_half_spread_bps * 0.30
                + rp.adverse_selection_price_impact_bps * 0.25
                + rp.dealer_realized_spread_bps * 0.45
                + rp.quote_driven_discovery_share * 3.0;
            let fm = rm.effective_half_spread_bps * 0.30
                + rm.adverse_selection_price_impact_bps * 0.25
                + rm.dealer_realized_spread_bps * 0.45
                + rm.quote_driven_discovery_share * 3.0;
            let fd = (fp - fm) / (2.0 * h);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            assert!(ad_obj.d[j].abs() > 1e-9);
        }
    }
}

#[cfg(test)]
mod brogaard_hendershott_riordan_hft_discovery_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn brogaard_hendershott_riordan_hft_discovery_invariants_and_ad() {
        let base = [1.45_f64, -0.85, 3.8, 4.5, 2.1];
        let cfg = BrogaardHendershottRiordanHftDiscoveryConfig {
            hft_aggressive_order_imbalance: base[0],
            hft_passive_limit_imbalance: base[1],
            permanent_information_beta_bps: base[2],
            transitory_pricing_error_bps: base[3],
            adverse_selection_passive_cost_bps: base[4],
        };
        let r0 = evaluate_brogaard_hendershott_riordan_hft_price_discovery(&cfg);
        assert!(r0.permanent_efficient_price_innovation_bps > 0.0);
        assert!(r0.transitory_noise_dampening_bps > 0.0);
        assert!(r0.information_share_ratio > 0.0 && r0.information_share_ratio < 1.0);

        let more_aggr = evaluate_brogaard_hendershott_riordan_hft_price_discovery(
            &BrogaardHendershottRiordanHftDiscoveryConfig {
                hft_aggressive_order_imbalance: 2.25,
                ..cfg
            },
        );
        assert!(
            more_aggr.permanent_efficient_price_innovation_bps
                > r0.permanent_efficient_price_innovation_bps
        );

        let dual_cfg = BrogaardHendershottRiordanHftDiscoveryConfig {
            hft_aggressive_order_imbalance: Dual::<5>::variable(base[0], 0),
            hft_passive_limit_imbalance: Dual::<5>::variable(base[1], 1),
            permanent_information_beta_bps: Dual::<5>::variable(base[2], 2),
            transitory_pricing_error_bps: Dual::<5>::variable(base[3], 3),
            adverse_selection_passive_cost_bps: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_brogaard_hendershott_riordan_hft_price_discovery(&dual_cfg);
        let y = rd.permanent_efficient_price_innovation_bps
            + rd.transitory_noise_dampening_bps
            + rd.net_hft_trading_revenue_bps
            + rd.information_share_ratio;
        let h = 1e-6;
        for j in 0..5 {
            let mut bp = base;
            let mut bm = base;
            bp[j] += h;
            bm[j] -= h;
            let rp = evaluate_brogaard_hendershott_riordan_hft_price_discovery(
                &BrogaardHendershottRiordanHftDiscoveryConfig {
                    hft_aggressive_order_imbalance: bp[0],
                    hft_passive_limit_imbalance: bp[1],
                    permanent_information_beta_bps: bp[2],
                    transitory_pricing_error_bps: bp[3],
                    adverse_selection_passive_cost_bps: bp[4],
                },
            );
            let rm = evaluate_brogaard_hendershott_riordan_hft_price_discovery(
                &BrogaardHendershottRiordanHftDiscoveryConfig {
                    hft_aggressive_order_imbalance: bm[0],
                    hft_passive_limit_imbalance: bm[1],
                    permanent_information_beta_bps: bm[2],
                    transitory_pricing_error_bps: bm[3],
                    adverse_selection_passive_cost_bps: bm[4],
                },
            );
            let fp = rp.permanent_efficient_price_innovation_bps
                + rp.transitory_noise_dampening_bps
                + rp.net_hft_trading_revenue_bps
                + rp.information_share_ratio;
            let fm = rm.permanent_efficient_price_innovation_bps
                + rm.transitory_noise_dampening_bps
                + rm.net_hft_trading_revenue_bps
                + rm.information_share_ratio;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod foucault_kadan_kandel_lob_resiliency_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn foucault_kadan_kandel_lob_resiliency_invariants_and_ad() {
        let base = [4.5_f64, 0.62, 0.85, 1.5, 3.0];
        let cfg = FoucaultKadanKandelDynamicLobResiliencyConfig {
            order_arrival_rate_lambda: base[0],
            patient_trader_proportion: base[1],
            waiting_cost_rate_bps: base[2],
            minimum_tick_size_bps: base[3],
            current_spread_in_ticks: base[4],
        };
        let r0 = evaluate_foucault_kadan_kandel_dynamic_lob_resiliency(&cfg);
        assert!(r0.book_resiliency_rate > 0.0);
        assert!(r0.expected_recovery_time_seconds > 0.0);
        assert!(r0.stationary_inside_spread_bps > base[3]);

        let faster_arrival = evaluate_foucault_kadan_kandel_dynamic_lob_resiliency(
            &FoucaultKadanKandelDynamicLobResiliencyConfig {
                order_arrival_rate_lambda: 7.5,
                ..cfg
            },
        );
        assert!(faster_arrival.book_resiliency_rate > r0.book_resiliency_rate);
        assert!(faster_arrival.stationary_inside_spread_bps < r0.stationary_inside_spread_bps);

        let dual_cfg = FoucaultKadanKandelDynamicLobResiliencyConfig {
            order_arrival_rate_lambda: Dual::<5>::variable(base[0], 0),
            patient_trader_proportion: Dual::<5>::variable(base[1], 1),
            waiting_cost_rate_bps: Dual::<5>::variable(base[2], 2),
            minimum_tick_size_bps: Dual::<5>::variable(base[3], 3),
            current_spread_in_ticks: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_foucault_kadan_kandel_dynamic_lob_resiliency(&dual_cfg);
        let y = rd.equilibrium_spread_improvement_ticks
            + rd.expected_recovery_time_seconds
            + rd.book_resiliency_rate
            + rd.stationary_inside_spread_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut bp = base;
            let mut bm = base;
            bp[j] += h;
            bm[j] -= h;
            let rp = evaluate_foucault_kadan_kandel_dynamic_lob_resiliency(
                &FoucaultKadanKandelDynamicLobResiliencyConfig {
                    order_arrival_rate_lambda: bp[0],
                    patient_trader_proportion: bp[1],
                    waiting_cost_rate_bps: bp[2],
                    minimum_tick_size_bps: bp[3],
                    current_spread_in_ticks: bp[4],
                },
            );
            let rm = evaluate_foucault_kadan_kandel_dynamic_lob_resiliency(
                &FoucaultKadanKandelDynamicLobResiliencyConfig {
                    order_arrival_rate_lambda: bm[0],
                    patient_trader_proportion: bm[1],
                    waiting_cost_rate_bps: bm[2],
                    minimum_tick_size_bps: bm[3],
                    current_spread_in_ticks: bm[4],
                },
            );
            let fp = rp.equilibrium_spread_improvement_ticks
                + rp.expected_recovery_time_seconds
                + rp.book_resiliency_rate
                + rp.stationary_inside_spread_bps;
            let fm = rm.equilibrium_spread_improvement_ticks
                + rm.expected_recovery_time_seconds
                + rm.book_resiliency_rate
                + rm.stationary_inside_spread_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod rosu_dynamic_waiting_cost_lob_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn rosu_dynamic_waiting_cost_lob_invariants_and_ad() {
        let base = [6.2_f64, 2.8, 0.42, 5.0, 1.25];
        let mk = |v: [f64; 5]| RosuDynamicLimitOrderBookSpec {
            limit_trader_arrival_rate: v[0],
            market_order_arrival_rate: v[1],
            waiting_cost_rate_bps: v[2],
            book_liquidity_depth_n: v[3],
            fundamental_volatility_intensity: v[4],
        };
        let r0 = evaluate_rosu_dynamic_waiting_cost_limit_order_book(&mk(base));
        assert!(r0.liquidity_competition_ratio > 2.0);
        assert!(r0.equilibrium_bid_ask_spread_bps > 0.0);
        assert!(r0.immediate_market_order_impact_bps > 0.0);
        assert!(r0.dynamic_hump_impact_ratio > 1.0);

        // Higher limit-order arrival rate increases competition and narrows equilibrium spread
        let mut hi_l = base;
        hi_l[0] += 2.0;
        let r_hi = evaluate_rosu_dynamic_waiting_cost_limit_order_book(&mk(hi_l));
        assert!(r_hi.equilibrium_bid_ask_spread_bps < r0.equilibrium_bid_ask_spread_bps);

        let d_cfg = RosuDynamicLimitOrderBookSpec {
            limit_trader_arrival_rate: Dual::<5>::variable(base[0], 0),
            market_order_arrival_rate: Dual::<5>::variable(base[1], 1),
            waiting_cost_rate_bps: Dual::<5>::variable(base[2], 2),
            book_liquidity_depth_n: Dual::<5>::variable(base[3], 3),
            fundamental_volatility_intensity: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_rosu_dynamic_waiting_cost_limit_order_book(&d_cfg)
            .equilibrium_bid_ask_spread_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_rosu_dynamic_waiting_cost_limit_order_book(&mk(vp))
                .equilibrium_bid_ask_spread_bps;
            let fm = evaluate_rosu_dynamic_waiting_cost_limit_order_book(&mk(vm))
                .equilibrium_bid_ask_spread_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod goettler_parlour_rajan_dynamic_lob_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn goettler_parlour_rajan_dynamic_lob_invariants_and_ad() {
        let base = [16.0_f64, 8.5, 11.0, 4.2, 0.92];
        let mk = |v: [f64; 5]| GoettlerParlourRajanDynamicLobSpec {
            trader_private_valuation_gain_bps: v[0],
            fundamental_innovation_volatility_bps: v[1],
            quoted_spread_width_bps: v[2],
            best_quote_queue_depth: v[3],
            arrival_discount_factor: v[4],
        };
        let r0 = evaluate_goettler_parlour_rajan_dynamic_limit_order_market(&mk(base));
        assert!(r0.endogenous_pick_off_cost_bps > 0.0);
        assert!(
            r0.limit_order_execution_probability > 0.0
                && r0.limit_order_execution_probability < 1.0
        );
        assert!(r0.effective_fundamental_cost_bps < 0.5 * base[2]);

        // Higher fundamental innovation volatility increases pick-off adverse selection cost
        let mut hi_v = base;
        hi_v[1] += 4.0;
        let r_hi = evaluate_goettler_parlour_rajan_dynamic_limit_order_market(&mk(hi_v));
        assert!(r_hi.endogenous_pick_off_cost_bps > r0.endogenous_pick_off_cost_bps);

        let d_cfg = GoettlerParlourRajanDynamicLobSpec {
            trader_private_valuation_gain_bps: Dual::<5>::variable(base[0], 0),
            fundamental_innovation_volatility_bps: Dual::<5>::variable(base[1], 1),
            quoted_spread_width_bps: Dual::<5>::variable(base[2], 2),
            best_quote_queue_depth: Dual::<5>::variable(base[3], 3),
            arrival_discount_factor: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_goettler_parlour_rajan_dynamic_limit_order_market(&d_cfg)
            .limit_vs_market_order_surplus_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_goettler_parlour_rajan_dynamic_limit_order_market(&mk(vp))
                .limit_vs_market_order_surplus_bps;
            let fm = evaluate_goettler_parlour_rajan_dynamic_limit_order_market(&mk(vm))
                .limit_vs_market_order_surplus_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod handa_schwartz_limit_order_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn handa_schwartz_limit_order_invariants_and_ad() {
        let base = [14.0_f64, 22.0, 12.0, 9.5, 1.0];
        let mk = |v: [f64; 5]| HandaSchwartzLimitOrderSpec {
            limit_order_distance_bps: v[0],
            transitory_liquidity_vol_bps: v[1],
            permanent_information_vol_bps: v[2],
            non_execution_chase_cost_bps: v[3],
            monitoring_horizon: v[4],
        };
        let r0 = evaluate_handa_schwartz_limit_order_compensating_spread(&mk(base));
        assert!(r0.liquidity_shock_fill_gain_bps > 0.0);
        assert!(r0.adverse_selection_and_chase_loss_bps > 0.0);
        assert!(r0.equilibrium_compensating_spread_bps > 0.0);

        // Higher transitory volatility (order-driven liquidity shocks) increases net limit order profitability
        let mut hi_l = base;
        hi_l[1] += 8.0;
        let r_hi = evaluate_handa_schwartz_limit_order_compensating_spread(&mk(hi_l));
        assert!(r_hi.net_limit_order_expected_return_bps > r0.net_limit_order_expected_return_bps);

        let d_cfg = HandaSchwartzLimitOrderSpec {
            limit_order_distance_bps: Dual::<5>::variable(base[0], 0),
            transitory_liquidity_vol_bps: Dual::<5>::variable(base[1], 1),
            permanent_information_vol_bps: Dual::<5>::variable(base[2], 2),
            non_execution_chase_cost_bps: Dual::<5>::variable(base[3], 3),
            monitoring_horizon: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_handa_schwartz_limit_order_compensating_spread(&d_cfg)
            .net_limit_order_expected_return_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_handa_schwartz_limit_order_compensating_spread(&mk(vp))
                .net_limit_order_expected_return_bps;
            let fm = evaluate_handa_schwartz_limit_order_compensating_spread(&mk(vm))
                .net_limit_order_expected_return_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod bouchaud_gefen_potters_wyart_propagator_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bouchaud_gefen_potters_wyart_propagator_invariants_and_ad() {
        let base = [0.46_f64, 4.2, 120.0, 0.18, 3.5];
        let mk = |v: [f64; 5]| BouchaudGefenPottersWyartPropagatorSpec {
            order_sign_correlation_gamma: v[0],
            bare_single_trade_impact_bps: v[1],
            metaorder_trade_count: v[2],
            market_maker_relaxation_kappa: v[3],
            market_maker_spread_bps: v[4],
        };
        let r0 = evaluate_bouchaud_gefen_potters_wyart_propagator_impact(&mk(base));
        assert!(r0.critical_propagator_decay_beta > 0.0 && r0.critical_propagator_decay_beta < 0.5);
        assert!(r0.terminal_lag_propagator_bps < base[1]);
        assert!(r0.cumulative_metaorder_impact_bps > base[1]);
        assert!(r0.post_metaorder_relaxation_bps > 0.0);

        // Larger metaorder trade count N increases cumulative impact sub-linearly
        let mut hi_n = base;
        hi_n[2] += 60.0;
        let r_hi = evaluate_bouchaud_gefen_potters_wyart_propagator_impact(&mk(hi_n));
        assert!(r_hi.cumulative_metaorder_impact_bps > r0.cumulative_metaorder_impact_bps);

        let d_cfg = BouchaudGefenPottersWyartPropagatorSpec {
            order_sign_correlation_gamma: Dual::<5>::variable(base[0], 0),
            bare_single_trade_impact_bps: Dual::<5>::variable(base[1], 1),
            metaorder_trade_count: Dual::<5>::variable(base[2], 2),
            market_maker_relaxation_kappa: Dual::<5>::variable(base[3], 3),
            market_maker_spread_bps: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_bouchaud_gefen_potters_wyart_propagator_impact(&d_cfg)
            .cumulative_metaorder_impact_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_bouchaud_gefen_potters_wyart_propagator_impact(&mk(vp))
                .cumulative_metaorder_impact_bps;
            let fm = evaluate_bouchaud_gefen_potters_wyart_propagator_impact(&mk(vm))
                .cumulative_metaorder_impact_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod hollifield_miller_sandas_lob_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn hollifield_miller_sandas_lob_invariants_and_ad() {
        let mk = |v: [f64; 5]| HollifieldMillerSandasLobSpec {
            quote_distance_ticks: v[0],
            execution_probability: v[1],
            conditional_pick_off_loss_ticks: v[2],
            market_order_half_spread_ticks: v[3],
            trader_private_valuation_ticks: v[4],
        };
        let base = [2.0, 0.48, 0.85, 1.50, 2.40];
        let r0 = evaluate_hollifield_miller_sandas_limit_order_tradeoff(&mk(base));
        assert!(r0.indifference_valuation_threshold_ticks > base[3]);
        assert!(r0.limit_vs_market_optimality_wedge > 0.0);

        let mut hi_pick = base;
        hi_pick[2] = 1.60; // higher pick-off loss lowers limit order payoff
        let r_pick = evaluate_hollifield_miller_sandas_limit_order_tradeoff(&mk(hi_pick));
        assert!(r_pick.expected_limit_order_payoff_ticks < r0.expected_limit_order_payoff_ticks);

        let d_spec = HollifieldMillerSandasLobSpec {
            quote_distance_ticks: Dual::<5>::variable(base[0], 0),
            execution_probability: Dual::<5>::variable(base[1], 1),
            conditional_pick_off_loss_ticks: Dual::<5>::variable(base[2], 2),
            market_order_half_spread_ticks: Dual::<5>::variable(base[3], 3),
            trader_private_valuation_ticks: Dual::<5>::variable(base[4], 4),
        };
        let dr = evaluate_hollifield_miller_sandas_limit_order_tradeoff(&d_spec);
        let y = dr.indifference_valuation_threshold_ticks
            + dr.expected_limit_order_payoff_ticks
            + dr.limit_vs_market_optimality_wedge;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let rp = evaluate_hollifield_miller_sandas_limit_order_tradeoff(&mk(vp));
            let rm = evaluate_hollifield_miller_sandas_limit_order_tradeoff(&mk(vm));
            let fp = rp.indifference_valuation_threshold_ticks
                + rp.expected_limit_order_payoff_ticks
                + rp.limit_vs_market_optimality_wedge;
            let fm = rm.indifference_valuation_threshold_ticks
                + rm.expected_limit_order_payoff_ticks
                + rm.limit_vs_market_optimality_wedge;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod biais_hillion_spatt_order_flow_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn biais_hillion_spatt_order_flow_invariants_and_ad() {
        let mk = |v: [f64; 5]| BiaisHillionSpattOrderFlowSpec {
            relative_bid_ask_spread: v[0],
            relative_inside_depth: v[1],
            diagonal_self_excitation: v[2],
            prior_aggressive_trade_intensity: v[3],
            baseline_arrival_rate: v[4],
        };
        let base = [2.2, 0.75, 0.44, 0.80, 3.5];
        let r0 = evaluate_biais_hillion_spatt_diagonal_order_flow(&mk(base));
        assert!(r0.liquidity_replenishment_hazard > 0.0);
        assert!(
            r0.inside_book_healing_probability > 0.30 && r0.inside_book_healing_probability < 0.90
        );

        let mut wider_spread = base;
        wider_spread[0] = 3.4; // wider spread attracts limit order replenishment
        let r_wide = evaluate_biais_hillion_spatt_diagonal_order_flow(&mk(wider_spread));
        assert!(r_wide.inside_book_healing_probability > r0.inside_book_healing_probability);

        let d_spec = BiaisHillionSpattOrderFlowSpec {
            relative_bid_ask_spread: Dual::<5>::variable(base[0], 0),
            relative_inside_depth: Dual::<5>::variable(base[1], 1),
            diagonal_self_excitation: Dual::<5>::variable(base[2], 2),
            prior_aggressive_trade_intensity: Dual::<5>::variable(base[3], 3),
            baseline_arrival_rate: Dual::<5>::variable(base[4], 4),
        };
        let dr = evaluate_biais_hillion_spatt_diagonal_order_flow(&d_spec);
        let y = dr.liquidity_replenishment_hazard
            + dr.inside_book_healing_probability
            + dr.short_horizon_midpoint_impact_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let rp = evaluate_biais_hillion_spatt_diagonal_order_flow(&mk(vp));
            let rm = evaluate_biais_hillion_spatt_diagonal_order_flow(&mk(vm));
            let fp = rp.liquidity_replenishment_hazard
                + rp.inside_book_healing_probability
                + rp.short_horizon_midpoint_impact_bps;
            let fm = rm.liquidity_replenishment_hazard
                + rm.inside_book_healing_probability
                + rm.short_horizon_midpoint_impact_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod seppi_strategic_specialist_lob_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn seppi_strategic_specialist_lob_invariants_and_ad() {
        let mk = |v: [f64; 5]| SeppiStrategicSpecialistLobSpec {
            minimum_tick_size: v[0],
            market_order_size_lots: v[1],
            public_book_cost_slope: v[2],
            specialist_inventory_cost: v[3],
            limit_order_submission_cost: v[4],
        };
        let base = [0.05, 8.5, 0.018, 0.012, 0.008];
        let r0 = evaluate_seppi_strategic_specialist_limit_order_book(&mk(base));
        assert!(r0.specialist_undercut_threshold_lots > 1.0);
        assert!(r0.specialist_participation_share > 0.0 && r0.specialist_participation_share < 1.0);

        let mut larger_order = base;
        larger_order[1] = 16.0; // larger order is left more to the public limit order book
        let r_lrg = evaluate_seppi_strategic_specialist_limit_order_book(&mk(larger_order));
        assert!(r_lrg.specialist_participation_share < r0.specialist_participation_share);
        assert!(r_lrg.expected_execution_cost_per_share > r0.expected_execution_cost_per_share);

        let d_spec = SeppiStrategicSpecialistLobSpec {
            minimum_tick_size: Dual::<5>::variable(base[0], 0),
            market_order_size_lots: Dual::<5>::variable(base[1], 1),
            public_book_cost_slope: Dual::<5>::variable(base[2], 2),
            specialist_inventory_cost: Dual::<5>::variable(base[3], 3),
            limit_order_submission_cost: Dual::<5>::variable(base[4], 4),
        };
        let dr = evaluate_seppi_strategic_specialist_limit_order_book(&d_spec);
        let y = dr.specialist_undercut_threshold_lots
            + dr.expected_execution_cost_per_share * Dual::from_f64(10.0)
            + dr.specialist_participation_share;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let rp = evaluate_seppi_strategic_specialist_limit_order_book(&mk(vp));
            let rm = evaluate_seppi_strategic_specialist_limit_order_book(&mk(vm));
            let fp = rp.specialist_undercut_threshold_lots
                + rp.expected_execution_cost_per_share * 10.0
                + rp.specialist_participation_share;
            let fm = rm.specialist_undercut_threshold_lots
                + rm.expected_execution_cost_per_share * 10.0
                + rm.specialist_participation_share;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod buti_rindi_werner_dark_pool_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn buti_rindi_werner_dark_pool_invariants_and_ad() {
        let base = [1.65, 4.2, 12.5, 0.44, 0.58];
        let mk = |v: [f64; 5]| ButiRindiWernerDarkPoolSpec {
            lit_book_inside_depth: v[0],
            baseline_lit_half_spread_bps: v[1],
            fundamental_volatility_bps: v[2],
            institutional_patient_share: v[3],
            dark_pool_accessibility: v[4],
        };
        let m0 = evaluate_buti_rindi_werner_dark_pool_lob_competition(&mk(base));
        assert!(m0.dark_pool_volume_share > 0.05 && m0.dark_pool_volume_share < 0.80);
        assert!(m0.dark_pool_fill_probability > 0.10 && m0.dark_pool_fill_probability < 0.90);
        assert!(m0.equilibrium_lit_half_spread_bps > base[1]);

        let dual_spec = ButiRindiWernerDarkPoolSpec {
            lit_book_inside_depth: Dual::<5>::variable(base[0], 0),
            baseline_lit_half_spread_bps: Dual::<5>::variable(base[1], 1),
            fundamental_volatility_bps: Dual::<5>::variable(base[2], 2),
            institutional_patient_share: Dual::<5>::variable(base[3], 3),
            dark_pool_accessibility: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_buti_rindi_werner_dark_pool_lob_competition(&dual_spec);
        let target = |m: &ButiRindiWernerDarkPoolMetrics<f64>| {
            100.0 * m.dark_pool_volume_share
                + 100.0 * m.dark_pool_fill_probability
                + m.equilibrium_lit_half_spread_bps
                + m.institutional_cost_savings_bps
        };
        let ad_val = Dual::<5>::from_f64(100.0) * md.dark_pool_volume_share
            + Dual::<5>::from_f64(100.0) * md.dark_pool_fill_probability
            + md.equilibrium_lit_half_spread_bps
            + md.institutional_cost_savings_bps;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_buti_rindi_werner_dark_pool_lob_competition(&mk(
                vp,
            ))) - target(&evaluate_buti_rindi_werner_dark_pool_lob_competition(&mk(
                vm,
            )))) / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod ohara_high_frequency_toxicity_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ohara_high_frequency_toxicity_invariants_and_ad() {
        let base = [24.0, 0.78, 0.34, 45.0, 12.0];
        let mk = |v: [f64; 5]| OHaraHighFrequencyToxicitySpec {
            quote_to_trade_ratio: v[0],
            sub_millisecond_cancel_fraction: v[1],
            volume_clock_imbalance: v[2],
            cross_venue_latency_dispersion_us: v[3],
            displayed_top_depth_lots: v[4],
        };
        let m0 = evaluate_ohara_high_frequency_quote_to_trade_toxicity(&mk(base));
        assert!(m0.accessible_non_phantom_depth_lots < base[4]);
        assert!(
            m0.phantom_liquidity_fade_fraction > 0.40 && m0.phantom_liquidity_fade_fraction < 0.90
        );
        assert!(m0.strategic_latency_toxicity_bps > 0.0);
        assert!(m0.institutional_sweep_slippage_bps > m0.strategic_latency_toxicity_bps);

        let dual_spec = OHaraHighFrequencyToxicitySpec {
            quote_to_trade_ratio: Dual::<5>::variable(base[0], 0),
            sub_millisecond_cancel_fraction: Dual::<5>::variable(base[1], 1),
            volume_clock_imbalance: Dual::<5>::variable(base[2], 2),
            cross_venue_latency_dispersion_us: Dual::<5>::variable(base[3], 3),
            displayed_top_depth_lots: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_ohara_high_frequency_quote_to_trade_toxicity(&dual_spec);
        let target = |m: &OHaraHighFrequencyToxicityMetrics<f64>| {
            m.accessible_non_phantom_depth_lots
                + 100.0 * m.phantom_liquidity_fade_fraction
                + m.strategic_latency_toxicity_bps
                + m.institutional_sweep_slippage_bps
        };
        let ad_val = md.accessible_non_phantom_depth_lots
            + Dual::<5>::from_f64(100.0) * md.phantom_liquidity_fade_fraction
            + md.strategic_latency_toxicity_bps
            + md.institutional_sweep_slippage_bps;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_ohara_high_frequency_quote_to_trade_toxicity(&mk(
                vp,
            ))) - target(&evaluate_ohara_high_frequency_quote_to_trade_toxicity(&mk(
                vm,
            )))) / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod large_hawkes_lob_resiliency_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn large_hawkes_lob_resiliency_invariants_and_ad() {
        let base = [1.45, 3.20, 5.80, 1.35, 6.4];
        let mk = |v: [f64; 5]| LargeHawkesLobResiliencySpec {
            baseline_replenishment_rate: v[0],
            depletion_replenishment_excitation: v[1],
            replenishment_decay_rate: v[2],
            aggressive_order_self_excitation: v[3],
            depletion_spread_widening_bps: v[4],
        };
        let m0 = evaluate_large_hawkes_order_book_resiliency(&mk(base));
        assert!(m0.cumulative_replenishment_response > 0.40);
        assert!(m0.spread_resiliency_probability > 0.40 && m0.spread_resiliency_probability < 0.90);
        assert!(m0.resiliency_half_life_ms > 50.0 && m0.resiliency_half_life_ms < 500.0);
        assert!(m0.residual_spread_at_250ms_bps < base[4]);

        let dual_spec = LargeHawkesLobResiliencySpec {
            baseline_replenishment_rate: Dual::<5>::variable(base[0], 0),
            depletion_replenishment_excitation: Dual::<5>::variable(base[1], 1),
            replenishment_decay_rate: Dual::<5>::variable(base[2], 2),
            aggressive_order_self_excitation: Dual::<5>::variable(base[3], 3),
            depletion_spread_widening_bps: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_large_hawkes_order_book_resiliency(&dual_spec);
        let target = |m: &LargeHawkesLobResiliencyMetrics<f64>| {
            100.0 * m.cumulative_replenishment_response
                + 100.0 * m.spread_resiliency_probability
                + m.resiliency_half_life_ms
                + 10.0 * m.residual_spread_at_250ms_bps
        };
        let ad_val = Dual::<5>::from_f64(100.0) * md.cumulative_replenishment_response
            + Dual::<5>::from_f64(100.0) * md.spread_resiliency_probability
            + md.resiliency_half_life_ms
            + Dual::<5>::from_f64(10.0) * md.residual_spread_at_250ms_bps;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_large_hawkes_order_book_resiliency(&mk(vp)))
                - target(&evaluate_large_hawkes_order_book_resiliency(&mk(vm))))
                / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod parlour_queue_limit_order_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn parlour_queue_limit_order_invariants_and_ad() {
        let base = [14.0, 9.5, 4.2, 6.8, 0.45];
        let mk = |v: [f64; 5]| ParlourQueueLimitOrderSpec {
            own_side_queue_depth_lots: v[0],
            opposite_side_queue_depth_lots: v[1],
            half_tick_spread_bps: v[2],
            order_arrival_intensity: v[3],
            impatience_waiting_cost_bps: v[4],
        };
        let m0 = evaluate_parlour_queue_depth_limit_order_game(&mk(base));
        assert!(
            m0.marginal_limit_order_fill_prob > 0.15 && m0.marginal_limit_order_fill_prob < 0.85
        );
        assert!(m0.limit_order_submission_share > 0.20 && m0.limit_order_submission_share < 0.90);
        assert!(m0.optimal_order_choice_surplus_bps > 0.0);

        // Parlour's signature cross-side queue effect: thicker opposite-side queue increases own-side limit fill prob
        let mut thicker_opp = base;
        thicker_opp[1] = 18.0;
        let m_opp = evaluate_parlour_queue_depth_limit_order_game(&mk(thicker_opp));
        assert!(m_opp.marginal_limit_order_fill_prob > m0.marginal_limit_order_fill_prob);

        let dual_spec = ParlourQueueLimitOrderSpec {
            own_side_queue_depth_lots: Dual::<5>::variable(base[0], 0),
            opposite_side_queue_depth_lots: Dual::<5>::variable(base[1], 1),
            half_tick_spread_bps: Dual::<5>::variable(base[2], 2),
            order_arrival_intensity: Dual::<5>::variable(base[3], 3),
            impatience_waiting_cost_bps: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_parlour_queue_depth_limit_order_game(&dual_spec);
        let target = |m: &ParlourQueueLimitOrderMetrics<f64>| {
            100.0 * m.marginal_limit_order_fill_prob
                + 10.0 * m.critical_impatience_cutoff
                + 100.0 * m.limit_order_submission_share
                + 10.0 * m.optimal_order_choice_surplus_bps
        };
        let ad_val = Dual::<5>::from_f64(100.0) * md.marginal_limit_order_fill_prob
            + Dual::<5>::from_f64(10.0) * md.critical_impatience_cutoff
            + Dual::<5>::from_f64(100.0) * md.limit_order_submission_share
            + Dual::<5>::from_f64(10.0) * md.optimal_order_choice_surplus_bps;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_parlour_queue_depth_limit_order_game(&mk(vp)))
                - target(&evaluate_parlour_queue_depth_limit_order_game(&mk(vm))))
                / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }

    #[test]
    fn test_huberman_stanzl_no_price_manipulation_impact_ad_and_invariants() {
        let spec = HubermanStanzlNoManipulationSpec {
            order_quantity: 10.0,
            permanent_buy_slope: 0.042,
            permanent_sell_slope: 0.040,
            temporary_impact_slope: 0.085,
            volatility: 0.24,
            risk_aversion: 0.65,
            num_slices: 20.0,
            execution_horizon: 1.0,
        };
        let m = evaluate_huberman_stanzl_no_price_manipulation_impact(&spec);
        assert!((m.no_manipulation_permanent_slope - 0.041).abs() < 1e-12);
        assert!(m.round_trip_manipulation_bound < 0.0);
        assert!(m.manipulation_free_execution_cost > 2.0);
        assert!(m.urgency_decay_rate > 0.1);

        use ql_ad::Dual;
        let spec_d = HubermanStanzlNoManipulationSpec {
            order_quantity: Dual::<5>::variable(10.0, 0),
            permanent_buy_slope: Dual::<5>::variable(0.042, 1),
            permanent_sell_slope: Dual::<5>::variable(0.040, 2),
            temporary_impact_slope: Dual::<5>::variable(0.085, 3),
            volatility: Dual::<5>::variable(0.24, 4),
            risk_aversion: Dual::<5>::from_value(0.65),
            num_slices: Dual::<5>::from_value(20.0),
            execution_horizon: Dual::<5>::from_value(1.0),
        };
        let md = evaluate_huberman_stanzl_no_price_manipulation_impact(&spec_d);
        assert!(
            (md.manipulation_free_execution_cost.val - m.manipulation_free_execution_cost).abs()
                < 1e-12
        );
        assert!(
            md.manipulation_free_execution_cost
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

#[cfg(test)]
mod evaluate_madhavan_smidt_specialist_inventory_quote_revision_tests {
    use super::*;

    #[test]
    fn test_madhavan_smidt_specialist_inventory_quote_revision_ad_and_invariants() {
        let spec = MadhavanSmidtInventoryQuoteSpec {
            signed_order_flow: 4.5,
            order_flow_surprise: 3.2,
            inventory_deviation: 6.0,
            fundamental_prior_variance: 0.08,
            signal_noise_variance: 0.12,
            inventory_risk_aversion: 0.35,
            order_processing_cost: 0.02,
        };
        let m = evaluate_madhavan_smidt_specialist_inventory_quote_revision(&spec);
        assert!(m.bayesian_adverse_selection_lambda > 0.01);
        assert!(m.inventory_quote_shading < 0.0);
        assert!(m.effective_half_spread > 0.05);

        use ql_ad::Dual;
        let spec_d = MadhavanSmidtInventoryQuoteSpec {
            signed_order_flow: Dual::<5>::variable(4.5, 0),
            order_flow_surprise: Dual::<5>::from_value(3.2),
            inventory_deviation: Dual::<5>::variable(6.0, 1),
            fundamental_prior_variance: Dual::<5>::variable(0.08, 2),
            signal_noise_variance: Dual::<5>::variable(0.12, 3),
            inventory_risk_aversion: Dual::<5>::variable(0.35, 4),
            order_processing_cost: Dual::<5>::from_value(0.02),
        };
        let md = evaluate_madhavan_smidt_specialist_inventory_quote_revision(&spec_d);
        assert!((md.effective_half_spread.val - m.effective_half_spread).abs() < 1e-12);
        assert!(md.effective_half_spread.d.iter().all(|v| v.abs() > 1e-6));
    }
}

#[cfg(test)]
mod evaluate_glosten_harris_asymmetric_spread_decomposition_tests {
    use super::*;

    #[test]
    fn test_glosten_harris_asymmetric_spread_decomposition_ad_and_invariants() {
        let spec = GlostenHarrisSpreadSpec {
            fixed_transitory_cost_c0: 0.035,
            size_transitory_slope_c1: 0.002,
            fixed_adverse_selection_z0: 0.015,
            size_adverse_selection_slope_z1: 0.006,
            trade_volume_lots: 10.0,
        };
        let m = evaluate_glosten_harris_asymmetric_spread_decomposition(&spec);
        assert!((m.transitory_half_spread - 0.055).abs() < 1e-12);
        assert!((m.permanent_adverse_selection_half_spread - 0.075).abs() < 1e-12);
        assert!((m.total_effective_spread - 0.26).abs() < 1e-12);
        assert!(m.adverse_selection_spread_share > 0.5);

        use ql_ad::Dual;
        let spec_d = GlostenHarrisSpreadSpec {
            fixed_transitory_cost_c0: Dual::<5>::variable(0.035, 0),
            size_transitory_slope_c1: Dual::<5>::variable(0.002, 1),
            fixed_adverse_selection_z0: Dual::<5>::variable(0.015, 2),
            size_adverse_selection_slope_z1: Dual::<5>::variable(0.006, 3),
            trade_volume_lots: Dual::<5>::variable(10.0, 4),
        };
        let md = evaluate_glosten_harris_asymmetric_spread_decomposition(&spec_d);
        assert!(
            (md.adverse_selection_spread_share.val - m.adverse_selection_spread_share).abs()
                < 1e-12
        );
        assert!(
            md.adverse_selection_spread_share
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

#[cfg(test)]
mod evaluate_stoll_dealer_inventory_holding_cost_spread_tests {
    use super::*;

    #[test]
    fn test_stoll_dealer_inventory_holding_cost_spread_ad_and_invariants() {
        let spec = StollDealerInventorySpreadSpec {
            dealer_risk_aversion: 3.5,
            dealer_initial_wealth: 50.0,
            holding_period_return_variance: 0.008,
            transaction_dollar_size: 4.0,
            current_dollar_inventory: 2.5,
            adverse_order_cost_ratio: 0.0012,
        };
        let m = evaluate_stoll_dealer_inventory_holding_cost_spread(&spec);
        assert!(m.inventory_holding_spread_bps > 15.0);
        assert!(m.inventory_midquote_shading_bps < 0.0);
        assert!(m.total_stoll_proportional_spread_bps > m.inventory_holding_spread_bps);
        assert!(m.dealer_ask_markup_bps > 10.0);

        use ql_ad::Dual;
        let spec_d = StollDealerInventorySpreadSpec {
            dealer_risk_aversion: Dual::<5>::variable(3.5, 0),
            dealer_initial_wealth: Dual::<5>::variable(50.0, 1),
            holding_period_return_variance: Dual::<5>::variable(0.008, 2),
            transaction_dollar_size: Dual::<5>::variable(4.0, 3),
            current_dollar_inventory: Dual::<5>::variable(2.5, 4),
            adverse_order_cost_ratio: Dual::<5>::from_value(0.0012),
        };
        let md = evaluate_stoll_dealer_inventory_holding_cost_spread(&spec_d);
        assert!((md.dealer_ask_markup_bps.val - m.dealer_ask_markup_bps).abs() < 1e-12);
        assert!(md.dealer_ask_markup_bps.d.iter().all(|v| v.abs() > 1e-6));
    }
}

#[cfg(test)]
mod evaluate_madhavan_richardson_roomans_structural_order_flow_spread_tests {
    use super::*;

    #[test]
    fn test_madhavan_richardson_roomans_structural_order_flow_spread_ad_and_invariants() {
        let spec = MadhavanRichardsonRoomansSpec {
            information_asymmetry_theta: 0.032,
            order_processing_cost_phi: 0.045,
            trade_sign_autocorrelation: 0.36,
            midquote_execution_prob: 0.24,
            public_news_variance: 0.0015,
        };
        let m = evaluate_madhavan_richardson_roomans_structural_order_flow_spread(&spec);
        assert!((m.implied_quoted_spread - 0.154).abs() < 1e-12);
        assert!(m.effective_realized_spread < m.implied_quoted_spread);
        assert!(m.price_change_variance > 0.002);
        assert!(m.private_information_volatility_share > 0.1);

        use ql_ad::Dual;
        let spec_d = MadhavanRichardsonRoomansSpec {
            information_asymmetry_theta: Dual::<5>::variable(0.032, 0),
            order_processing_cost_phi: Dual::<5>::variable(0.045, 1),
            trade_sign_autocorrelation: Dual::<5>::variable(0.36, 2),
            midquote_execution_prob: Dual::<5>::variable(0.24, 3),
            public_news_variance: Dual::<5>::variable(0.0015, 4),
        };
        let md = evaluate_madhavan_richardson_roomans_structural_order_flow_spread(&spec_d);
        assert!(
            (md.private_information_volatility_share.val - m.private_information_volatility_share)
                .abs()
                < 1e-12
        );
        assert!(
            md.private_information_volatility_share
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

#[cfg(test)]
mod evaluate_huang_stoll_three_way_spread_decomposition_tests {
    use super::*;

    #[test]
    fn test_huang_stoll_three_way_spread_decomposition_ad_and_invariants() {
        let spec = HuangStollThreeWaySpreadSpec {
            traded_half_spread: 0.06,
            adverse_selection_share: 0.28,
            inventory_holding_share: 0.18,
            trade_reversal_probability: 0.62,
            reference_price: 50.0,
        };
        let m = evaluate_huang_stoll_three_way_spread_decomposition(&spec);
        assert!(m.order_processing_half_spread_bps > 5.0);
        assert!(m.surprise_quote_revision_bps > 5.0);
        assert!(m.negative_price_change_serial_covariance > 0.0);
        assert!(m.effective_three_way_spread_bps > 20.0);

        use ql_ad::Dual;
        let spec_d = HuangStollThreeWaySpreadSpec {
            traded_half_spread: Dual::<5>::variable(0.06, 0),
            adverse_selection_share: Dual::<5>::variable(0.28, 1),
            inventory_holding_share: Dual::<5>::variable(0.18, 2),
            trade_reversal_probability: Dual::<5>::variable(0.62, 3),
            reference_price: Dual::<5>::variable(50.0, 4),
        };
        let md = evaluate_huang_stoll_three_way_spread_decomposition(&spec_d);
        assert!(
            (md.effective_three_way_spread_bps.val - m.effective_three_way_spread_bps).abs()
                < 1e-12
        );
        // The inventory share appears once in the order-processing component
        // and once in the quote revision, so it cancels from the effective
        // total spread.  Check the sensitivities that remain in the reduced
        // expression and make the cancellation explicit.
        let sensitivities = &md.effective_three_way_spread_bps.d;
        assert!(sensitivities[0].abs() > 1e-6);
        assert!(sensitivities[1].abs() > 1e-6);
        assert!(sensitivities[2].abs() < 1e-12);
        assert!(sensitivities[3].abs() > 1e-6);
        assert!(sensitivities[4].abs() > 1e-6);
    }
}

#[cfg(test)]
mod evaluate_sadka_illiquidity_permanent_variable_impact_tests {
    use super::*;

    #[test]
    fn test_sadka_illiquidity_permanent_variable_impact_ad_and_invariants() {
        let spec = SadkaIlliquidityImpactSpec {
            order_size_thousands: 12.0,
            unexpected_order_flow_share: 0.65,
            permanent_variable_slope: 0.0085,
            transitory_variable_slope: 0.0040,
            fixed_half_spread_cost: 0.025,
            reference_price: 45.0,
        };
        let m = evaluate_sadka_illiquidity_permanent_variable_impact(&spec);
        assert!(m.permanent_variable_impact_bps > 10.0);
        assert!(m.transitory_liquidity_impact_bps > 5.0);
        assert!(m.permanent_variable_impact_share > 0.4 && m.permanent_variable_impact_share < 0.9);

        use ql_ad::Dual;
        let spec_d = SadkaIlliquidityImpactSpec {
            order_size_thousands: Dual::<5>::variable(12.0, 0),
            unexpected_order_flow_share: Dual::<5>::variable(0.65, 1),
            permanent_variable_slope: Dual::<5>::variable(0.0085, 2),
            transitory_variable_slope: Dual::<5>::variable(0.0040, 3),
            fixed_half_spread_cost: Dual::<5>::variable(0.025, 4),
            reference_price: Dual::<5>::from_value(45.0),
        };
        let md = evaluate_sadka_illiquidity_permanent_variable_impact(&spec_d);
        assert!((md.total_execution_impact_bps.val - m.total_execution_impact_bps).abs() < 1e-12);
        assert!(
            md.total_execution_impact_bps
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

#[cfg(test)]
mod evaluate_foucault_kadan_kandel_make_take_liquidity_cycles_tests {
    use super::*;

    #[test]
    fn test_foucault_kadan_kandel_make_take_liquidity_cycles_ad_and_invariants() {
        let spec = FoucaultKadanKandelMakeTakeSpec {
            tick_half_spread: 0.0050,
            maker_rebate: 0.0025,
            taker_fee: 0.0030,
            taker_valuation_gain: 0.0150,
            maker_monitoring_cost: 0.0012,
        };
        let m = evaluate_foucault_kadan_kandel_make_take_liquidity_cycles(&spec);
        assert!(m.maker_posting_intensity > 4.0);
        assert!(m.taker_taking_intensity > 3.0);
        assert!(m.expected_liquidity_cycle_duration > 0.2);
        assert!(m.equilibrium_trading_rate > 2.0);

        use ql_ad::Dual;
        let spec_d = FoucaultKadanKandelMakeTakeSpec {
            tick_half_spread: Dual::<5>::variable(0.0050, 0),
            maker_rebate: Dual::<5>::variable(0.0025, 1),
            taker_fee: Dual::<5>::variable(0.0030, 2),
            taker_valuation_gain: Dual::<5>::variable(0.0150, 3),
            maker_monitoring_cost: Dual::<5>::variable(0.0012, 4),
        };
        let md = evaluate_foucault_kadan_kandel_make_take_liquidity_cycles(&spec_d);
        assert!((md.equilibrium_trading_rate.val - m.equilibrium_trading_rate).abs() < 1e-12);
        assert!(md.equilibrium_trading_rate.d.iter().all(|v| v.abs() > 1e-6));
    }
}

#[cfg(test)]
mod evaluate_parlour_limit_order_queue_crowding_execution_tests {
    use super::*;

    #[test]
    fn test_parlour_limit_order_queue_crowding_execution_ad_and_invariants() {
        let spec = ParlourLimitOrderCrowdingSpec {
            tick_half_spread: 0.01,
            own_side_queue_depth: 6.0,
            opposite_side_queue_depth: 8.0,
            market_order_arrival_rate: 4.5,
            trader_urgency_beta: 0.035,
        };
        let m = evaluate_parlour_limit_order_queue_crowding_execution(&spec);
        assert!(m.limit_order_fill_probability > 0.3 && m.limit_order_fill_probability < 0.9);
        assert!(m.marginal_submission_threshold > 0.01);
        assert!(m.market_order_submission_share > 0.1 && m.market_order_submission_share < 0.9);
        assert!(m.expected_execution_surplus > 0.0);

        use ql_ad::Dual;
        let spec_d = ParlourLimitOrderCrowdingSpec {
            tick_half_spread: Dual::<5>::variable(0.01, 0),
            own_side_queue_depth: Dual::<5>::variable(6.0, 1),
            opposite_side_queue_depth: Dual::<5>::variable(8.0, 2),
            market_order_arrival_rate: Dual::<5>::variable(4.5, 3),
            trader_urgency_beta: Dual::<5>::variable(0.035, 4),
        };
        let md = evaluate_parlour_limit_order_queue_crowding_execution(&spec_d);
        assert!((md.expected_execution_surplus.val - m.expected_execution_surplus).abs() < 1e-12);
        assert!(
            md.expected_execution_surplus
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

#[cfg(test)]
mod evaluate_admati_pfleiderer_intraday_concentrated_trading_tests {
    use super::*;

    #[test]
    fn test_admati_pfleiderer_intraday_concentrated_trading_ad_and_invariants() {
        let spec = AdmatiPfleidererIntradaySpec {
            fundamental_innovation_variance: 0.04,
            baseline_noise_variance: 1.50,
            discretionary_clustered_variance: 3.50,
            informed_trader_count: 4.0,
            information_acquisition_cost: 0.008,
        };
        let m = evaluate_admati_pfleiderer_intraday_concentrated_trading(&spec);
        assert!(m.concentrated_kyle_lambda > 0.01);
        assert!(m.discretionary_liquidity_cost > 0.05);
        assert!(m.concentrated_period_volume > 2.0);
        assert!(m.revealed_price_variance > 0.02 && m.revealed_price_variance < 0.04);

        use ql_ad::Dual;
        let spec_d = AdmatiPfleidererIntradaySpec {
            fundamental_innovation_variance: Dual::<5>::variable(0.04, 0),
            baseline_noise_variance: Dual::<5>::variable(1.50, 1),
            discretionary_clustered_variance: Dual::<5>::variable(3.50, 2),
            informed_trader_count: Dual::<5>::variable(4.0, 3),
            information_acquisition_cost: Dual::<5>::variable(0.008, 4),
        };
        let md = evaluate_admati_pfleiderer_intraday_concentrated_trading(&spec_d);
        assert!((md.concentrated_kyle_lambda.val - m.concentrated_kyle_lambda).abs() < 1e-12);
        assert!(md.concentrated_kyle_lambda.d.iter().all(|v| v.abs() > 1e-6));
    }
}

#[cfg(test)]
mod biais_martimort_rochet_liquidity_supply_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn biais_martimort_rochet_liquidity_supply_invariants_and_ad_parity() {
        let x0 = [5.0_f64, 0.025, 0.40, 1.80, 1.20];
        let mk = |v: [f64; 5]| BiaisMartimortRochetLiquiditySupplySpec {
            competing_liquidity_providers: v[0],
            adverse_selection_volatility: v[1],
            dealer_inventory_curvature: v[2],
            institutional_order_quantity: v[3],
            hedging_motive_dispersion: v[4],
        };
        let base = evaluate_biais_martimort_rochet_competing_liquidity_supply(&mk(x0));
        assert!(base.oligopolistic_markup_multiplier > 1.0);
        assert!(base.marginal_supply_schedule_slope > 0.0);
        assert!(base.equilibrium_execution_transfer_cost > 0.0);

        let mut more_mm = x0;
        more_mm[0] = 12.0;
        let r_comp = evaluate_biais_martimort_rochet_competing_liquidity_supply(&mk(more_mm));
        assert!(r_comp.oligopolistic_markup_multiplier < base.oligopolistic_markup_multiplier);
        assert!(
            r_comp.equilibrium_execution_transfer_cost < base.equilibrium_execution_transfer_cost
        );

        let dual_spec = BiaisMartimortRochetLiquiditySupplySpec {
            competing_liquidity_providers: Dual::<5>::variable(x0[0], 0),
            adverse_selection_volatility: Dual::<5>::variable(x0[1], 1),
            dealer_inventory_curvature: Dual::<5>::variable(x0[2], 2),
            institutional_order_quantity: Dual::<5>::variable(x0[3], 3),
            hedging_motive_dispersion: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_biais_martimort_rochet_competing_liquidity_supply(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_biais_martimort_rochet_competing_liquidity_supply(&mk(xp))
                .equilibrium_execution_transfer_cost;
            let ym = evaluate_biais_martimort_rochet_competing_liquidity_supply(&mk(xm))
                .equilibrium_execution_transfer_cost;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.equilibrium_execution_transfer_cost.d[i].abs() > 1e-9);
            assert!((ad.equilibrium_execution_transfer_cost.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod glosten_open_limit_order_book_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn glosten_open_limit_order_book_invariants_and_ad_parity() {
        let x0 = [0.08_f64, 0.36, 0.55, 2.20];
        let mk = |v: [f64; 4]| GlostenOpenLimitOrderBookSpec {
            fundamental_value_volatility: v[0],
            adverse_selection_intensity: v[1],
            order_size_decay_lambda: v[2],
            executed_order_quantity: v[3],
        };
        let base = evaluate_glosten_open_limit_order_book_upper_tail_spread(&mk(x0));
        assert!(base.zero_quantity_small_trade_spread > 0.0);
        assert!(base.marginal_ask_revision_at_q > base.average_discriminatory_execution_markup);
        assert!(base.total_glosten_book_spread_at_q > base.zero_quantity_small_trade_spread);

        let mut larger_q = x0;
        larger_q[3] = 4.0;
        let r_q = evaluate_glosten_open_limit_order_book_upper_tail_spread(&mk(larger_q));
        assert!(
            r_q.average_discriminatory_execution_markup
                > base.average_discriminatory_execution_markup
        );

        let dual_spec = GlostenOpenLimitOrderBookSpec {
            fundamental_value_volatility: Dual::<4>::variable(x0[0], 0),
            adverse_selection_intensity: Dual::<4>::variable(x0[1], 1),
            order_size_decay_lambda: Dual::<4>::variable(x0[2], 2),
            executed_order_quantity: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_glosten_open_limit_order_book_upper_tail_spread(&dual_spec);
        let h = 1e-6;
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_glosten_open_limit_order_book_upper_tail_spread(&mk(xp))
                .average_discriminatory_execution_markup;
            let ym = evaluate_glosten_open_limit_order_book_upper_tail_spread(&mk(xm))
                .average_discriminatory_execution_markup;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.average_discriminatory_execution_markup.d[i].abs() > 1e-9);
            assert!((ad.average_discriminatory_execution_markup.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod hendershott_menkveld_price_pressure_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn hendershott_menkveld_price_pressure_invariants_and_ad_parity() {
        let x0 = [4.50_f64, 0.0048, 0.72, 0.04];
        let mk = |v: [f64; 4]| HendershottMenkveldPricePressureSpec {
            intermediary_inventory_imbalance: v[0],
            risk_aversion_fundamental_var: v[1],
            inventory_ar1_persistence: v[2],
            daily_discount_rate: v[3],
        };
        let base = evaluate_hendershott_menkveld_intermediary_price_pressure(&mk(x0));
        assert!(base.transitory_price_pressure_bps > 0.0);
        assert!(base.expected_overnight_reversal_bps > 0.0);
        assert!(base.inventory_half_life_days > 1.5);

        let mut hi_phi = x0;
        hi_phi[2] = 0.85;
        let r_phi = evaluate_hendershott_menkveld_intermediary_price_pressure(&mk(hi_phi));
        assert!(r_phi.transitory_price_pressure_bps > base.transitory_price_pressure_bps);

        let dual_spec = HendershottMenkveldPricePressureSpec {
            intermediary_inventory_imbalance: Dual::<4>::variable(x0[0], 0),
            risk_aversion_fundamental_var: Dual::<4>::variable(x0[1], 1),
            inventory_ar1_persistence: Dual::<4>::variable(x0[2], 2),
            daily_discount_rate: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_hendershott_menkveld_intermediary_price_pressure(&dual_spec);
        let h = 1e-6;
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_hendershott_menkveld_intermediary_price_pressure(&mk(xp))
                .transitory_price_pressure_bps;
            let ym = evaluate_hendershott_menkveld_intermediary_price_pressure(&mk(xm))
                .transitory_price_pressure_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.transitory_price_pressure_bps.d[i].abs() > 1e-9);
            assert!((ad.transitory_price_pressure_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod foucault_order_placement_pick_off_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn foucault_order_placement_pick_off_invariants_and_ad_parity() {
        let x0 = [0.18_f64, 0.65, 0.28, 0.32];
        let mk = |v: [f64; 4]| FoucaultOrderPlacementPickOffSpec {
            fundamental_innovation_volatility: v[0],
            private_valuation_dispersion: v[1],
            order_expiration_probability: v[2],
            pick_off_jump_probability: v[3],
        };
        let base = evaluate_foucault_order_placement_pick_off_risk_spread(&mk(x0));
        assert!(base.winners_curse_pick_off_premium > 0.0);
        assert!(base.equilibrium_quoted_half_spread > base.winners_curse_pick_off_premium);
        assert!(base.limit_order_submission_share > 0.1 && base.limit_order_submission_share < 0.9);

        let mut hi_vol = x0;
        hi_vol[0] = 0.32;
        let r_vol = evaluate_foucault_order_placement_pick_off_risk_spread(&mk(hi_vol));
        assert!(r_vol.equilibrium_quoted_half_spread > base.equilibrium_quoted_half_spread);
        assert!(r_vol.limit_order_submission_share > base.limit_order_submission_share);

        let dual_spec = FoucaultOrderPlacementPickOffSpec {
            fundamental_innovation_volatility: Dual::<4>::variable(x0[0], 0),
            private_valuation_dispersion: Dual::<4>::variable(x0[1], 1),
            order_expiration_probability: Dual::<4>::variable(x0[2], 2),
            pick_off_jump_probability: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_foucault_order_placement_pick_off_risk_spread(&dual_spec);
        let h = 1e-6;
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_foucault_order_placement_pick_off_risk_spread(&mk(xp))
                .expected_market_trading_cost;
            let ym = evaluate_foucault_order_placement_pick_off_risk_spread(&mk(xm))
                .expected_market_trading_cost;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.expected_market_trading_cost.d[i].abs() > 1e-9);
            assert!((ad.expected_market_trading_cost.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod parlour_seppi_liquidity_competition_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn parlour_seppi_liquidity_competition_invariants_and_ad_parity() {
        let x0 = [0.18_f64, 1.45, 0.08, 0.36];
        let mk = |v: [f64; 4]| ParlourSeppiLiquidityCompetitionSpec {
            specialist_cost_advantage: v[0],
            electronic_lob_depth: v[1],
            routing_friction_cost: v[2],
            large_order_arrival_share: v[3],
        };
        let base = evaluate_parlour_seppi_intermarket_liquidity_competition(&mk(x0));
        assert!(
            base.hybrid_specialist_market_share > 0.1 && base.hybrid_specialist_market_share < 0.9
        );
        assert!(base.competing_venue_effective_spread > 0.0);
        assert!(base.intermarket_liquidity_index > 1.0);

        let mut hi_spec = x0;
        hi_spec[0] = 0.35;
        let r_s = evaluate_parlour_seppi_intermarket_liquidity_competition(&mk(hi_spec));
        assert!(r_s.hybrid_specialist_market_share > base.hybrid_specialist_market_share);

        let dual_spec = ParlourSeppiLiquidityCompetitionSpec {
            specialist_cost_advantage: Dual::<4>::variable(x0[0], 0),
            electronic_lob_depth: Dual::<4>::variable(x0[1], 1),
            routing_friction_cost: Dual::<4>::variable(x0[2], 2),
            large_order_arrival_share: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_parlour_seppi_intermarket_liquidity_competition(&dual_spec);
        let h = 1e-6;
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_parlour_seppi_intermarket_liquidity_competition(&mk(xp))
                .intermarket_liquidity_index;
            let ym = evaluate_parlour_seppi_intermarket_liquidity_competition(&mk(xm))
                .intermarket_liquidity_index;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.intermarket_liquidity_index.d[i].abs() > 1e-9);
            assert!((ad.intermarket_liquidity_index.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod hasbrouck_saar_fleeting_orders_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn hasbrouck_saar_fleeting_orders_invariants_and_ad_parity() {
        let x0 = [4.8_f64, 1.6, 6.5, 0.42];
        let mk = |v: [f64; 4]| HasbrouckSaarFleetingOrdersSpec {
            fleeting_cancellation_rate: v[0],
            hidden_liquidity_discovery_rate: v[1],
            displayed_half_spread_bps: v[2],
            search_urgency_cost: v[3],
        };
        let base = evaluate_hasbrouck_saar_fleeting_orders_low_latency_liquidity(&mk(x0));
        assert!(base.fleeting_order_share > 0.5 && base.fleeting_order_share < 1.0);
        assert!(base.cancel_to_fill_ratio > 1.0);
        assert!(base.net_fleeting_execution_cost_bps > 0.0);

        let mut hi_hid = x0;
        hi_hid[1] = 2.8;
        let r_hid = evaluate_hasbrouck_saar_fleeting_orders_low_latency_liquidity(&mk(hi_hid));
        assert!(r_hid.net_fleeting_execution_cost_bps < base.net_fleeting_execution_cost_bps);

        let dual_spec = HasbrouckSaarFleetingOrdersSpec {
            fleeting_cancellation_rate: Dual::<4>::variable(x0[0], 0),
            hidden_liquidity_discovery_rate: Dual::<4>::variable(x0[1], 1),
            displayed_half_spread_bps: Dual::<4>::variable(x0[2], 2),
            search_urgency_cost: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_hasbrouck_saar_fleeting_orders_low_latency_liquidity(&dual_spec);
        let h = 1e-6;
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_hasbrouck_saar_fleeting_orders_low_latency_liquidity(&mk(xp))
                .net_fleeting_execution_cost_bps;
            let ym = evaluate_hasbrouck_saar_fleeting_orders_low_latency_liquidity(&mk(xm))
                .net_fleeting_execution_cost_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.net_fleeting_execution_cost_bps.d[i].abs() > 1e-9);
            assert!((ad.net_fleeting_execution_cost_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod harris_minimum_tick_spread_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn harris_minimum_tick_spread_invariants_and_ad_parity() {
        let x0 = [0.01_f64, 0.014, 24.0, 1.35];
        let mk = |v: [f64; 4]| HarrisMinimumTickSpreadSpec {
            minimum_tick_size: v[0],
            latent_continuous_spread: v[1],
            stock_price_level: v[2],
            queue_depth_elasticity: v[3],
        };
        let base = evaluate_harris_minimum_tick_size_discrete_spread_depth(&mk(x0));
        assert!(base.binding_one_tick_probability > 0.0 && base.binding_one_tick_probability < 1.0);
        assert!(base.expected_discrete_spread_bps > 4.0);
        assert!(base.displayed_depth_multiplier > 1.0);

        let mut larger_tick = x0;
        larger_tick[0] = 0.025;
        let r_tk = evaluate_harris_minimum_tick_size_discrete_spread_depth(&mk(larger_tick));
        assert!(r_tk.displayed_depth_multiplier > base.displayed_depth_multiplier);

        let dual_spec = HarrisMinimumTickSpreadSpec {
            minimum_tick_size: Dual::<4>::variable(x0[0], 0),
            latent_continuous_spread: Dual::<4>::variable(x0[1], 1),
            stock_price_level: Dual::<4>::variable(x0[2], 2),
            queue_depth_elasticity: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_harris_minimum_tick_size_discrete_spread_depth(&dual_spec);
        let h = 1e-6;
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_harris_minimum_tick_size_discrete_spread_depth(&mk(xp))
                .tick_regime_liquidity_score;
            let ym = evaluate_harris_minimum_tick_size_discrete_spread_depth(&mk(xm))
                .tick_regime_liquidity_score;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.tick_regime_liquidity_score.d[i].abs() > 1e-9);
            assert!((ad.tick_regime_liquidity_score.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod chakravarty_stealth_trading_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn chakravarty_stealth_trading_invariants_and_ad_parity() {
        let x0 = [3.2_f64, 0.68, 0.26, 1.45];
        let mk = |v: [f64; 4]| ChakravartyStealthTradingSpec {
            order_size_k_shares: v[0],
            institutional_flow_share: v[1],
            information_asymmetry_volatility: v[2],
            retail_noise_liquidity_depth: v[3],
        };
        let base = evaluate_chakravarty_medium_size_stealth_trading_price_impact(&mk(x0));
        assert!(base.stealth_medium_size_weight > 0.8);
        assert!(base.cumulative_stealth_price_impact_share > 0.6);
        assert!(base.permanent_stealth_impact_bps > 0.0);

        let mut hi_inst = x0;
        hi_inst[1] = 0.88;
        let r_in = evaluate_chakravarty_medium_size_stealth_trading_price_impact(&mk(hi_inst));
        assert!(r_in.permanent_stealth_impact_bps > base.permanent_stealth_impact_bps);

        let dual_spec = ChakravartyStealthTradingSpec {
            order_size_k_shares: Dual::<4>::variable(x0[0], 0),
            institutional_flow_share: Dual::<4>::variable(x0[1], 1),
            information_asymmetry_volatility: Dual::<4>::variable(x0[2], 2),
            retail_noise_liquidity_depth: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_chakravarty_medium_size_stealth_trading_price_impact(&dual_spec);
        let h = 1e-6;
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_chakravarty_medium_size_stealth_trading_price_impact(&mk(xp))
                .permanent_stealth_impact_bps;
            let ym = evaluate_chakravarty_medium_size_stealth_trading_price_impact(&mk(xm))
                .permanent_stealth_impact_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.permanent_stealth_impact_bps.d[i].abs() > 1e-9);
            assert!((ad.permanent_stealth_impact_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod madhavan_cheng_block_execution_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn madhavan_cheng_block_execution_invariants_and_ad_parity() {
        let x0 = [0.14_f64, 0.72, 180.0, 9.5];
        let mk = |v: [f64; 4]| MadhavanChengBlockExecutionSpec {
            normalized_block_size: v[0],
            liquidity_reputation_credibility: v[1],
            downstairs_adverse_selection_slope: v[2],
            upstairs_search_commission_bps: v[3],
        };
        let base = evaluate_madhavan_cheng_upstairs_downstairs_block_liquidity(&mk(x0));
        assert!(base.downstairs_execution_cost_bps > base.upstairs_execution_cost_bps);
        assert!(base.upstairs_routing_probability > 0.5);
        assert!(base.upstairs_information_savings_bps > 0.0);

        let mut larger_blk = x0;
        larger_blk[0] = 0.24;
        let r_bk = evaluate_madhavan_cheng_upstairs_downstairs_block_liquidity(&mk(larger_blk));
        assert!(r_bk.upstairs_information_savings_bps > base.upstairs_information_savings_bps);

        let dual_spec = MadhavanChengBlockExecutionSpec {
            normalized_block_size: Dual::<4>::variable(x0[0], 0),
            liquidity_reputation_credibility: Dual::<4>::variable(x0[1], 1),
            downstairs_adverse_selection_slope: Dual::<4>::variable(x0[2], 2),
            upstairs_search_commission_bps: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_madhavan_cheng_upstairs_downstairs_block_liquidity(&dual_spec);
        let h = 1e-6;
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_madhavan_cheng_upstairs_downstairs_block_liquidity(&mk(xp))
                .upstairs_routing_probability;
            let ym = evaluate_madhavan_cheng_upstairs_downstairs_block_liquidity(&mk(xm))
                .upstairs_routing_probability;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.upstairs_routing_probability.d[i].abs() > 1e-9);
            assert!((ad.upstairs_routing_probability.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod seppi_upstairs_block_equilibrium_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn seppi_upstairs_block_equilibrium_invariants_and_ad_parity() {
        let x0 = [12.0_f64, 85.0, 28.0, 1.8, 4.2];
        let mk = |v: [f64; 5]| SeppiUpstairsBlockEquilibriumConfig {
            block_order_size_lots: v[0],
            fundamental_volatility_bps: v[1],
            upstairs_reputation_penalty_bps: v[2],
            dealer_inventory_cost_bps_per_lot: v[3],
            downstairs_kyle_lambda_bps_per_lot: v[4],
        };
        let base = evaluate_seppi_upstairs_block_market_equilibrium_price_impact(&mk(x0));
        assert!(base.upstairs_temporary_inventory_discount_bps > 0.0);
        assert!(base.upstairs_permanent_information_impact_bps > 0.0);
        assert!(base.upstairs_vs_downstairs_cost_savings_bps > 0.0);

        let mut hi_rep = x0;
        hi_rep[2] = 45.0;
        let r_rep = evaluate_seppi_upstairs_block_market_equilibrium_price_impact(&mk(hi_rep));
        assert!(
            r_rep.upstairs_permanent_information_impact_bps
                < base.upstairs_permanent_information_impact_bps
        );

        let dual_cfg = SeppiUpstairsBlockEquilibriumConfig {
            block_order_size_lots: Dual::<5>::variable(x0[0], 0),
            fundamental_volatility_bps: Dual::<5>::variable(x0[1], 1),
            upstairs_reputation_penalty_bps: Dual::<5>::variable(x0[2], 2),
            dealer_inventory_cost_bps_per_lot: Dual::<5>::variable(x0[3], 3),
            downstairs_kyle_lambda_bps_per_lot: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_seppi_upstairs_block_market_equilibrium_price_impact(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_seppi_upstairs_block_market_equilibrium_price_impact(&mk(xp))
                .total_upstairs_block_discount_bps;
            let ym = evaluate_seppi_upstairs_block_market_equilibrium_price_impact(&mk(xm))
                .total_upstairs_block_discount_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.total_upstairs_block_discount_bps.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod barclay_warner_stealth_trading_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn barclay_warner_stealth_trading_invariants_and_ad_parity() {
        let x0 = [1.35_f64, 14.0, 32.0, 0.38];
        let mk = |v: [f64; 4]| BarclayWarnerStealthTradingConfig {
            private_information_intensity: v[0],
            small_lot_fixed_ticket_cost_bps: v[1],
            large_block_detection_penalty_bps: v[2],
            medium_size_trade_count_share: v[3],
        };
        let base = evaluate_barclay_warner_stealth_trading_medium_lot_concentration(&mk(x0));
        assert!(base.medium_lot_cumulative_price_change_share > x0[3]);
        assert!(base.medium_lot_disproportionate_impact_ratio > 1.0);
        assert!(
            (base.medium_lot_cumulative_price_change_share
                + base.small_lot_price_change_share
                + base.large_block_price_change_share
                - 1.0)
                .abs()
                < 1e-12
        );

        let mut hi_info = x0;
        hi_info[0] = 1.90;
        let r_info = evaluate_barclay_warner_stealth_trading_medium_lot_concentration(&mk(hi_info));
        assert!(
            r_info.medium_lot_cumulative_price_change_share
                > base.medium_lot_cumulative_price_change_share
        );

        let dual_cfg = BarclayWarnerStealthTradingConfig {
            private_information_intensity: Dual::<4>::variable(x0[0], 0),
            small_lot_fixed_ticket_cost_bps: Dual::<4>::variable(x0[1], 1),
            large_block_detection_penalty_bps: Dual::<4>::variable(x0[2], 2),
            medium_size_trade_count_share: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_barclay_warner_stealth_trading_medium_lot_concentration(&dual_cfg);
        let h = 1e-6;
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_barclay_warner_stealth_trading_medium_lot_concentration(&mk(xp))
                .medium_lot_disproportionate_impact_ratio;
            let ym = evaluate_barclay_warner_stealth_trading_medium_lot_concentration(&mk(xm))
                .medium_lot_disproportionate_impact_ratio;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.medium_lot_disproportionate_impact_ratio.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod saar_block_impact_asymmetry_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn saar_block_impact_asymmetry_invariants_and_ad_parity() {
        let x0 = [5.0_f64, 0.24, 0.12, 0.15];
        let mk = |v: [f64; 4]| SaarBlockImpactAsymmetryConfig {
            block_trade_size: v[0],
            favorable_signal_prior_prob: v[1],
            institutional_holding_fraction: v[2],
            prior_price_run_up_index: v[3],
        };
        let base = evaluate_saar_institutional_order_flow_search_price_impact(&mk(x0));
        assert!(base.block_buy_permanent_impact_bps > base.block_sell_permanent_impact_bps);
        assert!(base.buy_minus_sell_asymmetry_wedge_bps > 0.0);
        assert!(base.buy_to_sell_impact_ratio > 1.0);

        let mut hi_runup = x0;
        hi_runup[3] = 0.35;
        let r_run = evaluate_saar_institutional_order_flow_search_price_impact(&mk(hi_runup));
        assert!(r_run.buy_minus_sell_asymmetry_wedge_bps < base.buy_minus_sell_asymmetry_wedge_bps);

        let dual_cfg = SaarBlockImpactAsymmetryConfig {
            block_trade_size: Dual::<4>::variable(x0[0], 0),
            favorable_signal_prior_prob: Dual::<4>::variable(x0[1], 1),
            institutional_holding_fraction: Dual::<4>::variable(x0[2], 2),
            prior_price_run_up_index: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_saar_institutional_order_flow_search_price_impact(&dual_cfg);
        let h = 1e-6;
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_saar_institutional_order_flow_search_price_impact(&mk(xp))
                .buy_minus_sell_asymmetry_wedge_bps;
            let ym = evaluate_saar_institutional_order_flow_search_price_impact(&mk(xm))
                .buy_minus_sell_asymmetry_wedge_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.buy_minus_sell_asymmetry_wedge_bps.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod chan_lakonishok_trade_package_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn chan_lakonishok_trade_package_invariants_and_ad_parity() {
        let x0 = [0.35_f64, 4.0, 0.68, 1.25];
        let mk = |v: [f64; 4]| ChanLakonishokTradePackageConfig {
            package_to_daily_volume_ratio: v[0],
            package_duration_days: v[1],
            manager_urgency_turnover_score: v[2],
            market_cap_liquidity_depth: v[3],
        };
        let base = evaluate_chan_lakonishok_institutional_trade_package_price_impact(&mk(x0));
        assert!(base.open_to_close_package_impact_bps > base.permanent_package_impact_bps);
        assert!(base.post_package_liquidity_reversal_bps > 0.0);
        assert!(base.buy_minus_sell_package_asymmetry_bps > 0.0);

        let mut hi_urg = x0;
        hi_urg[2] = 1.15;
        let r_urg = evaluate_chan_lakonishok_institutional_trade_package_price_impact(&mk(hi_urg));
        assert!(r_urg.open_to_close_package_impact_bps > base.open_to_close_package_impact_bps);

        let dual_cfg = ChanLakonishokTradePackageConfig {
            package_to_daily_volume_ratio: Dual::<4>::variable(x0[0], 0),
            package_duration_days: Dual::<4>::variable(x0[1], 1),
            manager_urgency_turnover_score: Dual::<4>::variable(x0[2], 2),
            market_cap_liquidity_depth: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_chan_lakonishok_institutional_trade_package_price_impact(&dual_cfg);
        let h = 1e-6;
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_chan_lakonishok_institutional_trade_package_price_impact(&mk(xp))
                .permanent_package_impact_bps;
            let ym = evaluate_chan_lakonishok_institutional_trade_package_price_impact(&mk(xm))
                .permanent_package_impact_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.permanent_package_impact_bps.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod chordia_subrahmanyam_order_imbalance_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn chordia_subrahmanyam_order_imbalance_invariants_and_ad_parity() {
        let x0 = [1.40_f64, 1.15, 0.36, 28.0];
        let mk = |v: [f64; 4]| ChordiaSubrahmanyamOrderImbalanceConfig {
            current_order_imbalance: v[0],
            lagged_order_imbalance: v[1],
            order_imbalance_autocorrelation: v[2],
            market_maker_inventory_cost_bps: v[3],
        };
        let base = evaluate_chordia_subrahmanyam_order_imbalance_autocorrelation_return(&mk(x0));
        assert!(base.contemporaneous_imbalance_impact_bps > 0.0);
        assert!(base.conditional_lagged_imbalance_reversal_bps < 0.0);
        assert!(base.net_conditional_return_bps > 0.0);

        let mut hi_oib = x0;
        hi_oib[0] = 2.10;
        let r_oib =
            evaluate_chordia_subrahmanyam_order_imbalance_autocorrelation_return(&mk(hi_oib));
        assert!(r_oib.net_conditional_return_bps > base.net_conditional_return_bps);

        let dual_cfg = ChordiaSubrahmanyamOrderImbalanceConfig {
            current_order_imbalance: Dual::<4>::variable(x0[0], 0),
            lagged_order_imbalance: Dual::<4>::variable(x0[1], 1),
            order_imbalance_autocorrelation: Dual::<4>::variable(x0[2], 2),
            market_maker_inventory_cost_bps: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_chordia_subrahmanyam_order_imbalance_autocorrelation_return(&dual_cfg);
        let h = 1e-6;
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_chordia_subrahmanyam_order_imbalance_autocorrelation_return(&mk(xp))
                .net_conditional_return_bps;
            let ym = evaluate_chordia_subrahmanyam_order_imbalance_autocorrelation_return(&mk(xm))
                .net_conditional_return_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.net_conditional_return_bps.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod dufour_engle_waiting_time_duration_impact_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn dufour_engle_waiting_time_duration_impact_invariants_and_ad_parity() {
        let base = [4.5_f64, 3.80, 1.25, 2.40, 0.36];
        let mk = |v: [f64; 5]| DufourEngleDurationPriceImpactSpec {
            inter_trade_waiting_duration_sec: v[0],
            baseline_volume_impact_bps: v[1],
            duration_information_sensitivity: v[2],
            signed_trade_volume: v[3],
            quote_revision_var_persistence: v[4],
        };
        let r0 = evaluate_dufour_engle_waiting_time_duration_price_impact(&mk(base));
        assert!(r0.duration_information_multiplier > 1.0);
        assert!(r0.cumulative_permanent_price_impact_bps > r0.instantaneous_quote_revision_bps);

        // Dufour & Engle Theorem: shorter waiting duration increases permanent price impact
        let mut short_dt = base;
        short_dt[0] = 0.80;
        let r_fast = evaluate_dufour_engle_waiting_time_duration_price_impact(&mk(short_dt));
        assert!(
            r_fast.cumulative_permanent_price_impact_bps > r0.cumulative_permanent_price_impact_bps
        );

        let dual_spec = DufourEngleDurationPriceImpactSpec {
            inter_trade_waiting_duration_sec: Dual::<5>::variable(base[0], 0),
            baseline_volume_impact_bps: Dual::<5>::variable(base[1], 1),
            duration_information_sensitivity: Dual::<5>::variable(base[2], 2),
            signed_trade_volume: Dual::<5>::variable(base[3], 3),
            quote_revision_var_persistence: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_dufour_engle_waiting_time_duration_price_impact(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_dufour_engle_waiting_time_duration_price_impact(&mk(vp))
                .cumulative_permanent_price_impact_bps;
            let fm = evaluate_dufour_engle_waiting_time_duration_price_impact(&mk(vm))
                .cumulative_permanent_price_impact_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.cumulative_permanent_price_impact_bps.d[i].abs() > 1e-6);
            assert!((rd.cumulative_permanent_price_impact_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod keim_madhavan_upstairs_block_leakage_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn keim_madhavan_upstairs_block_leakage_invariants_and_ad_parity() {
        let base = [0.035_f64, 2.5, 0.45, 0.28, 1.35];
        let mk = |v: [f64; 5]| KeimMadhavanUpstairsBlockLeakageSpec {
            block_fraction_shares_outstanding: v[0],
            upstairs_search_days: v[1],
            information_leakage_intensity: v[2],
            stock_return_volatility: v[3],
            dealer_inventory_risk_aversion: v[4],
        };
        let r0 = evaluate_keim_madhavan_upstairs_block_information_leakage_impact(&mk(base));
        assert!(r0.pre_trade_information_leakage_bps > 0.0);
        assert!(r0.permanent_information_impact_bps > r0.pre_trade_information_leakage_bps);
        assert!(r0.total_initiation_to_trade_cost_bps > r0.permanent_information_impact_bps);

        let mut hi_leak = base;
        hi_leak[2] = 0.85;
        let r_leak = evaluate_keim_madhavan_upstairs_block_information_leakage_impact(&mk(hi_leak));
        assert!(r_leak.pre_trade_information_leakage_bps > r0.pre_trade_information_leakage_bps);

        let dual_spec = KeimMadhavanUpstairsBlockLeakageSpec {
            block_fraction_shares_outstanding: Dual::<5>::variable(base[0], 0),
            upstairs_search_days: Dual::<5>::variable(base[1], 1),
            information_leakage_intensity: Dual::<5>::variable(base[2], 2),
            stock_return_volatility: Dual::<5>::variable(base[3], 3),
            dealer_inventory_risk_aversion: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_keim_madhavan_upstairs_block_information_leakage_impact(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_keim_madhavan_upstairs_block_information_leakage_impact(&mk(vp))
                .total_initiation_to_trade_cost_bps;
            let fm = evaluate_keim_madhavan_upstairs_block_information_leakage_impact(&mk(vm))
                .total_initiation_to_trade_cost_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.total_initiation_to_trade_cost_bps.d[i].abs() > 1e-9);
            assert!((rd.total_initiation_to_trade_cost_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod jones_kaul_lipson_trade_frequency_vol_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn jones_kaul_lipson_trade_frequency_vol_invariants_and_ad_parity() {
        let base = [4.2_f64, 5.5, 45.0, 38.0, 2.4];
        let mk = |v: [f64; 5]| JonesKaulLipsonTradeFrequencyVolSpec {
            daily_transaction_count_k: v[0],
            average_trade_size_hundreds: v[1],
            baseline_return_volatility_bps: v[2],
            transaction_frequency_sensitivity: v[3],
            conditional_trade_size_sensitivity: v[4],
        };
        let r0 = evaluate_jones_kaul_lipson_trade_frequency_versus_size_volatility(&mk(base));
        // JKL (1994) central finding: transaction frequency accounts for the vast majority (> 85%) of volume-driven volatility
        assert!(r0.frequency_explanatory_share > 0.85);
        assert!(r0.total_daily_volatility_bps > base[2]);

        let dual_spec = JonesKaulLipsonTradeFrequencyVolSpec {
            daily_transaction_count_k: Dual::<5>::variable(base[0], 0),
            average_trade_size_hundreds: Dual::<5>::variable(base[1], 1),
            baseline_return_volatility_bps: Dual::<5>::variable(base[2], 2),
            transaction_frequency_sensitivity: Dual::<5>::variable(base[3], 3),
            conditional_trade_size_sensitivity: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_jones_kaul_lipson_trade_frequency_versus_size_volatility(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_jones_kaul_lipson_trade_frequency_versus_size_volatility(&mk(vp))
                .total_daily_volatility_bps;
            let fm = evaluate_jones_kaul_lipson_trade_frequency_versus_size_volatility(&mk(vm))
                .total_daily_volatility_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.total_daily_volatility_bps.d[i].abs() > 1e-9);
            assert!((rd.total_daily_volatility_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod holthausen_leftwich_mayers_block_speed_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn holthausen_leftwich_mayers_block_speed_invariants_and_ad_parity() {
        let base = [0.25_f64, 3.0, 0.85, 0.60, 0.70];
        let mk = |v: [f64; 5]| HolthausenLeftwichMayersBlockSpeedSpec {
            block_to_adv_ratio: v[0],
            post_block_elapsed_trades: v[1],
            specialist_recovery_speed: v[2],
            seller_initiated_asymmetry_weight: v[3],
            information_signal_ratio: v[4],
        };
        let r0 = evaluate_holthausen_leftwich_mayers_block_speed_permanent_temporary(&mk(base));
        assert!(r0.initial_block_print_impact_bps > r0.total_remaining_impact_at_k_bps);
        assert!(r0.total_remaining_impact_at_k_bps > r0.permanent_information_effect_bps);

        let dual_spec = HolthausenLeftwichMayersBlockSpeedSpec {
            block_to_adv_ratio: Dual::<5>::variable(base[0], 0),
            post_block_elapsed_trades: Dual::<5>::variable(base[1], 1),
            specialist_recovery_speed: Dual::<5>::variable(base[2], 2),
            seller_initiated_asymmetry_weight: Dual::<5>::variable(base[3], 3),
            information_signal_ratio: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_holthausen_leftwich_mayers_block_speed_permanent_temporary(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_holthausen_leftwich_mayers_block_speed_permanent_temporary(&mk(vp))
                .total_remaining_impact_at_k_bps;
            let fm = evaluate_holthausen_leftwich_mayers_block_speed_permanent_temporary(&mk(vm))
                .total_remaining_impact_at_k_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.total_remaining_impact_at_k_bps.d[i].abs() > 1e-9);
            assert!((rd.total_remaining_impact_at_k_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod subramanian_jarrow_liquidity_discount_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn subramanian_jarrow_liquidity_discount_invariants_and_ad_parity() {
        let x0 = [250_000.0, 0.045, 0.28, 2.5, 50.0];
        let mk = |x: [f64; 5]| SubramanianJarrowLiquidityDiscountSpec {
            block_shares: x[0],
            execution_impact_coefficient: x[1],
            asset_volatility: x[2],
            trader_risk_aversion: x[3],
            mark_to_market_price: x[4],
        };
        let base = evaluate_subramanian_jarrow_liquidity_discount_block_execution_horizon(&mk(x0));
        assert!(base.liquidity_discount_factor > 0.0 && base.liquidity_discount_factor < 1.0);
        assert!(base.optimal_liquidation_horizon_days > 0.0);

        let mut larger_q = x0;
        larger_q[0] = 450_000.0;
        let r_large =
            evaluate_subramanian_jarrow_liquidity_discount_block_execution_horizon(&mk(larger_q));
        assert!(r_large.liquidity_haircut_pct > base.liquidity_haircut_pct);

        let dual_spec = SubramanianJarrowLiquidityDiscountSpec {
            block_shares: Dual::<5>::variable(x0[0], 0),
            execution_impact_coefficient: Dual::<5>::variable(x0[1], 1),
            asset_volatility: Dual::<5>::variable(x0[2], 2),
            trader_risk_aversion: Dual::<5>::variable(x0[3], 3),
            mark_to_market_price: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_subramanian_jarrow_liquidity_discount_block_execution_horizon(&dual_spec);
        let h = 1e-5;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp =
                evaluate_subramanian_jarrow_liquidity_discount_block_execution_horizon(&mk(xp))
                    .liquidation_adjusted_block_value;
            let ym =
                evaluate_subramanian_jarrow_liquidity_discount_block_execution_horizon(&mk(xm))
                    .liquidation_adjusted_block_value;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.liquidation_adjusted_block_value.d[i].abs() > 1e-9);
            // Scale the parity tolerance with the sensitivity magnitude: the
            // block value is in dollars, so some derivatives are several
            // orders of magnitude larger than one.
            assert!(
                (ad.liquidation_adjusted_block_value.d[i] - fd).abs() < 2e-6 * (1.0 + fd.abs())
            );
        }
    }
}

#[cfg(test)]
mod hasbrouck_var_trade_information_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn hasbrouck_var_trade_information_invariants_and_ad_parity() {
        let x0 = [2.2, 0.65, 1.4, 8.5, 0.25];
        let mk = |x: [f64; 5]| HasbrouckVarTradeInformationSpec {
            contemporaneous_trade_impact_bps: x[0],
            lagged_var_impulse_multiplier: x[1],
            trade_innovation_variance: x[2],
            public_quote_innovation_variance_bps2: x[3],
            inventory_reversal_damping: x[4],
        };
        let base = evaluate_hasbrouck_var_trade_innovation_information_share(&mk(x0));
        assert!(
            base.hasbrouck_trade_information_share_r2 > 0.25
                && base.hasbrouck_trade_information_share_r2 < 0.85
        );

        let mut hi_b0 = x0;
        hi_b0[0] = 3.2;
        let r_hi = evaluate_hasbrouck_var_trade_innovation_information_share(&mk(hi_b0));
        assert!(
            r_hi.hasbrouck_trade_information_share_r2 > base.hasbrouck_trade_information_share_r2
        );

        let dual_spec = HasbrouckVarTradeInformationSpec {
            contemporaneous_trade_impact_bps: Dual::<5>::variable(x0[0], 0),
            lagged_var_impulse_multiplier: Dual::<5>::variable(x0[1], 1),
            trade_innovation_variance: Dual::<5>::variable(x0[2], 2),
            public_quote_innovation_variance_bps2: Dual::<5>::variable(x0[3], 3),
            inventory_reversal_damping: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_hasbrouck_var_trade_innovation_information_share(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_hasbrouck_var_trade_innovation_information_share(&mk(xp))
                .hasbrouck_trade_information_share_r2;
            let ym = evaluate_hasbrouck_var_trade_innovation_information_share(&mk(xm))
                .hasbrouck_trade_information_share_r2;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.hasbrouck_trade_information_share_r2.d[i].abs() > 1e-9);
            assert!((ad.hasbrouck_trade_information_share_r2.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod breen_hodrick_korajczyk_turnover_impact_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn breen_hodrick_korajczyk_turnover_impact_invariants_and_ad_parity() {
        let x0 = [0.25, 8.5, 0.68, 0.26, 6.0];
        let mk = |x: [f64; 5]| BreenHodrickKorajczykTurnoverImpactSpec {
            net_share_turnover_pct: x[0],
            log_market_capitalization: x[1],
            institutional_ownership_fraction: x[2],
            recent_return_volatility: x[3],
            quoted_spread_bps: x[4],
        };
        let base = evaluate_breen_hodrick_korajczyk_equity_turnover_net_order_flow_impact(&mk(x0));
        assert!(base.predicted_turnover_impact_slope > 0.0);
        assert!(base.adverse_selection_cost_share > 0.0 && base.adverse_selection_cost_share < 1.0);

        let mut larger_cap = x0;
        larger_cap[1] = 10.5;
        let r_large =
            evaluate_breen_hodrick_korajczyk_equity_turnover_net_order_flow_impact(&mk(larger_cap));
        assert!(r_large.predicted_turnover_impact_slope < base.predicted_turnover_impact_slope);

        let dual_spec = BreenHodrickKorajczykTurnoverImpactSpec {
            net_share_turnover_pct: Dual::<5>::variable(x0[0], 0),
            log_market_capitalization: Dual::<5>::variable(x0[1], 1),
            institutional_ownership_fraction: Dual::<5>::variable(x0[2], 2),
            recent_return_volatility: Dual::<5>::variable(x0[3], 3),
            quoted_spread_bps: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_breen_hodrick_korajczyk_equity_turnover_net_order_flow_impact(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp =
                evaluate_breen_hodrick_korajczyk_equity_turnover_net_order_flow_impact(&mk(xp))
                    .expected_price_impact_bps;
            let ym =
                evaluate_breen_hodrick_korajczyk_equity_turnover_net_order_flow_impact(&mk(xm))
                    .expected_price_impact_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.expected_price_impact_bps.d[i].abs() > 1e-9);
            assert!((ad.expected_price_impact_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod easley_ohara_trade_size_adverse_selection_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn easley_ohara_trade_size_adverse_selection_invariants_and_ad_parity() {
        let x0 = [0.35, 0.28, 0.22, 120.0, 5.0];
        let mk = |x: [f64; 5]| EasleyOHaraTradeSizeAdverseSelectionSpec {
            information_event_probability: x[0],
            informed_trader_fraction: x[1],
            uninformed_large_trade_fraction: x[2],
            fundamental_value_range_bps: x[3],
            block_to_small_size_ratio: x[4],
        };
        let base =
            evaluate_easley_ohara_trade_size_adverse_selection_separating_equilibrium(&mk(x0));
        assert!(base.large_block_bid_ask_spread_bps > base.small_trade_bid_ask_spread_bps);
        assert!(base.trade_size_spread_slope_bps > 0.0);

        let dual_spec = EasleyOHaraTradeSizeAdverseSelectionSpec {
            information_event_probability: Dual::<5>::variable(x0[0], 0),
            informed_trader_fraction: Dual::<5>::variable(x0[1], 1),
            uninformed_large_trade_fraction: Dual::<5>::variable(x0[2], 2),
            fundamental_value_range_bps: Dual::<5>::variable(x0[3], 3),
            block_to_small_size_ratio: Dual::<5>::variable(x0[4], 4),
        };
        let ad =
            evaluate_easley_ohara_trade_size_adverse_selection_separating_equilibrium(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp =
                evaluate_easley_ohara_trade_size_adverse_selection_separating_equilibrium(&mk(xp))
                    .large_block_bid_ask_spread_bps;
            let ym =
                evaluate_easley_ohara_trade_size_adverse_selection_separating_equilibrium(&mk(xm))
                    .large_block_bid_ask_spread_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.large_block_bid_ask_spread_bps.d[i].abs() > 1e-9);
            assert!((ad.large_block_bid_ask_spread_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod obizhaeva_wang_transient_impact_tests {
    use super::*;
    use ql_ad::Dual;
    #[test]
    fn obizhaeva_wang_transient_impact_invariants_and_ad_parity() {
        let x0 = [1_000.0, 0.22, 0.015, 2.2, 0.5, 0.00008];
        let mk = |x: [f64; 6]| ObizhaevaWangTransientImpactSpec {
            order_size: x[0],
            volatility: x[1],
            liquidity: x[2],
            resilience: x[3],
            horizon: x[4],
            permanent_impact: x[5],
        };
        let base = evaluate_obizhaeva_wang_transient_impact(&mk(x0));
        assert!(base.execution_cost.to_f64().is_finite());
        assert!(base.temporary_impact.to_f64().is_finite());
        assert!(mk(x0).validate().is_ok());
        let mut bad = mk(x0);
        bad.order_size = f64::NAN;
        assert!(bad.validate().is_err());
        let dual_spec = ObizhaevaWangTransientImpactSpec {
            order_size: Dual::<6>::variable(x0[0], 0),
            volatility: Dual::<6>::variable(x0[1], 1),
            liquidity: Dual::<6>::variable(x0[2], 2),
            resilience: Dual::<6>::variable(x0[3], 3),
            horizon: Dual::<6>::variable(x0[4], 4),
            permanent_impact: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_obizhaeva_wang_transient_impact(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_obizhaeva_wang_transient_impact(&mk(xp))
                .execution_cost
                .to_f64();
            let ym = evaluate_obizhaeva_wang_transient_impact(&mk(xm))
                .execution_cost
                .to_f64();
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.execution_cost.d[i].abs() > 1e-9);
            assert!((ad.execution_cost.d[i] - fd).abs() < 1e-4);
        }
    }
}
