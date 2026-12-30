use ql_ad::{Dual2, Real};
use ql_portfolio::*;

type J = Dual2<1>;

fn close(x: f64, expected: f64) {
    assert!(
        (x - expected).abs() <= 2e-13 * expected.abs().max(1.),
        "{x:?} vs {expected:?}"
    );
}

#[test]
fn geometric_active_uses_benchmark_wealth_while_carino_attributes_the_cash_gap() {
    // Bacon, Practical Portfolio Performance Measurement and Attribution, ch. 4.
    let c = J::from_value;
    for (p, b) in [(-0.5, -0.75), (0.2, 0.2), (-0.99, -0.98)] {
        let s = BaconCarinoMultiPeriodBrinsonSpec {
            portfolio_weights_by_period: vec![vec![c(1.)]],
            benchmark_weights_by_period: vec![vec![c(1.)]],
            portfolio_returns_by_period: vec![vec![c(p)]],
            benchmark_returns_by_period: vec![vec![J::variable(b, 0)]],
            fx_spot_returns_by_sector: vec![],
            foreign_cash_rates_by_sector: vec![],
            domestic_cash_rate: c(0.),
        };
        let r = evaluate_bacon_carino_brinson_and_karnosky_singer_attribution(&s);
        let g = r.total_geometric_active_return;
        close(g.val, (1. + p) / (1. + b) - 1.);
        close(g.d1[0], -(1. + p) / (1. + b).powi(2));
        close(g.d2[0][0], 2. * (1. + p) / (1. + b).powi(3));
        close(r.carino_linked_selection_total.val, p - b);
        close(r.multi_period_linking_residual.val, 0.);
    }
    // Both cumulative returns round to −100%. The wealth ratio is still two.
    let u = 2f64.powi(-20);
    let s = BaconCarinoMultiPeriodBrinsonSpec {
        portfolio_weights_by_period: vec![vec![1.]; 4],
        benchmark_weights_by_period: vec![vec![1.]; 4],
        portfolio_returns_by_period: [2. * u, u, u, u].map(|x| vec![x - 1.]).to_vec(),
        benchmark_returns_by_period: vec![vec![u - 1.]; 4],
        fx_spot_returns_by_sector: vec![],
        foreign_cash_rates_by_sector: vec![],
        domestic_cash_rate: 0.,
    };
    let r = evaluate_bacon_carino_brinson_and_karnosky_singer_attribution(&s);
    assert_eq!(r.cumulative_portfolio_return, r.cumulative_benchmark_return);
    close(r.total_geometric_active_return, 1.);
    close(r.carino_linked_selection_total / u.powi(4), 1.);
}

#[test]
fn reversing_two_periods_preserves_the_intervening_active_return() {
    let c = J::from_value;
    let delta = 1e-18;
    for (first, last) in [(0.01, 0.04), (1e-12, 0.)] {
        let p = vec![c(first), J::variable(delta, 0), c(last)];
        let b = vec![c(last), c(0.), c(first)];
        let gross = (1. + first) * (1. + last);
        let r = evaluate_bacon_carino_brinson_and_karnosky_singer_attribution(
            &BaconCarinoMultiPeriodBrinsonSpec {
                portfolio_weights_by_period: vec![vec![c(1.)]; 3],
                benchmark_weights_by_period: vec![vec![c(1.)]; 3],
                portfolio_returns_by_period: p.iter().map(|&x| vec![x]).collect(),
                benchmark_returns_by_period: b.iter().map(|&x| vec![x]).collect(),
                fx_spot_returns_by_sector: vec![],
                foreign_cash_rates_by_sector: vec![],
                domestic_cash_rate: c(0.),
            },
        );
        close(r.total_geometric_active_return.val / delta, 1.);
        close(r.total_geometric_active_return.d1[0], 1.);
        close(r.carino_linked_selection_total.val / delta, gross);
        close(r.carino_linked_selection_total.d1[0], gross);
        close(r.multi_period_linking_residual.val / delta, 0.);
        let r = evaluate_bacon_brinson_fachler_and_carino_linking(&BaconBrinsonFachlerCarinoSpec {
            portfolio_sector_weights: vec![c(0.6), c(0.4)],
            benchmark_sector_weights: vec![c(0.5), c(0.5)],
            portfolio_sector_returns: vec![c(0.08), c(0.05)],
            benchmark_sector_returns: vec![c(0.06), c(0.05)],
            multi_period_port_returns: p,
            multi_period_bench_returns: b,
        });
        close(r.brinson_fachler_allocation.val, 0.001);
        close(r.brinson_fachler_selection.val, 0.01);
        close(r.brinson_fachler_interaction.val, 0.002);
        close(r.single_period_active_return.val, 0.013);
        close(r.carino_smoothed_active_return.val / delta, gross);
        close(r.carino_smoothed_active_return.d1[0], gross);
    }
}

#[test]
fn campisi_accounts_for_income_duration_and_spreads_before_the_currency_overlay() {
    let c = J::from_value;
    let s = ColinBaconCampisiFixedIncomeAttributionSpec {
        portfolio_total_return: c(0.042),
        benchmark_total_return: c(0.035),
        portfolio_coupon_yield: c(0.04),
        benchmark_coupon_yield: c(0.035),
        portfolio_eff_duration: c(5.2),
        benchmark_eff_duration: c(5.),
        portfolio_spread_duration: c(4.),
        benchmark_spread_duration: c(4.2),
        parallel_treasury_shift: J::variable(0.005, 0),
        portfolio_key_rate_twist_shift: c(0.001),
        benchmark_key_rate_twist_shift: c(0.001),
        portfolio_credit_spread_change: c(0.002),
        benchmark_credit_spread_change: c(0.002),
        fx_spot_return: c(0.01),
        domestic_cash_rate: c(0.04),
        foreign_cash_rate: c(0.032),
    };
    let r = evaluate_colin_bacon_campisi_fixed_income_attribution(&s);
    close(r.active_income_effect.val, 0.005);
    close(r.active_treasury_shift_effect.val, -0.001);
    close(r.active_treasury_shift_effect.d1[0], -0.2);
    close(r.active_treasury_twist_effect.val, -0.0002);
    close(r.active_spread_allocation_effect.val, 0.0004);
    close(r.active_security_selection_residual.val, 0.0028);
    close(r.active_security_selection_residual.d1[0], 0.2);
    close(r.total_active_local_return.val, 0.007);
    close(r.total_active_local_return.d1[0], 0.);
    close(r.karnosky_singer_forward_hedge_carry.val, 0.008);
    close(r.karnosky_singer_unhedged_currency_surprise.val, 0.002);
}

fn foreign_and_domestic_sectors() -> BaconCarinoMultiPeriodBrinsonSpec {
    BaconCarinoMultiPeriodBrinsonSpec {
        portfolio_weights_by_period: vec![vec![0.6, 0.4]],
        benchmark_weights_by_period: vec![vec![0.5, 0.5]],
        portfolio_returns_by_period: vec![vec![0.08, 0.05]],
        benchmark_returns_by_period: vec![vec![0.06, 0.05]],
        fx_spot_returns_by_sector: vec![0.03],
        foreign_cash_rates_by_sector: vec![0.04],
        domestic_cash_rate: 0.02,
    }
}

#[test]
fn implicit_domestic_sector_has_zero_currency_surprise_and_its_own_market_premium() {
    let mut s = foreign_and_domestic_sectors();
    let r = evaluate_bacon_carino_brinson_and_karnosky_singer_attribution(&s);
    close(
        r.karnosky_singer_currency_allocation,
        0.1 * (0.03 + 0.04 - 0.02),
    );
    close(
        r.karnosky_singer_local_excess_allocation,
        0.1 * ((0.06 - 0.04) - (0.05 - 0.02)),
    );
    s.fx_spot_returns_by_sector.push(0.);
    s.foreign_cash_rates_by_sector.push(0.02);
    assert_eq!(
        r,
        evaluate_bacon_carino_brinson_and_karnosky_singer_attribution(&s)
    );
}

#[test]
#[should_panic(expected = "unpaired FX and cash rates")]
fn an_unpaired_fx_return_cannot_be_treated_as_domestic() {
    let mut s = foreign_and_domestic_sectors();
    s.fx_spot_returns_by_sector.push(0.03);
    evaluate_bacon_carino_brinson_and_karnosky_singer_attribution(&s);
}

#[test]
fn karnosky_singer_separates_five_markets_from_four_currencies() {
    // Karnosky & Singer (1994), Tables 8–9. Separate US stock and cash positions share USD.
    let c = J::from_value;
    let s = KarnoskySingerMencheroAttributionSpec {
        portfolio_asset_weights: [0.6, 0.1, 0.1, 0.15, 0.05].map(c).to_vec(),
        benchmark_asset_weights: [0.25, 0.25, 0.25, 0.25, 0.].map(c).to_vec(),
        portfolio_currency_weights: [0.1, 0.55, 0.25, 0.1].map(c).to_vec(),
        benchmark_currency_weights: vec![c(0.25); 4],
        local_portfolio_returns: [0.068, 0.1225, 0.105, 0.09, 0.08].map(c).to_vec(),
        local_benchmark_returns: [0.07, 0.105, 0.095, 0.084, 0.075].map(c).to_vec(),
        local_eurodollar_rates: [0.05, 0.1125, 0.09, 0.075, 0.075].map(c).to_vec(),
        base_eurodollar_rate: c(0.075),
        spot_fx_returns: vec![c(0.01), J::variable(-0.03, 0), c(-0.01), c(0.)],
        multi_period_port_returns: vec![c(0.05), c(-0.03)],
        multi_period_bench_returns: vec![c(0.03), c(-0.01)],
    };
    let r = evaluate_karnosky_singer_multicurrency_and_menchero_attribution(&s);
    close(r.karnosky_singer_market_allocation.val, 0.006475);
    close(r.karnosky_singer_security_selection.val, 0.0027);
    close(r.karnosky_singer_currency_management.val, 0.0045);
    close(r.karnosky_singer_currency_management.d1[0], 0.30);
    close(r.karnosky_singer_active_return_error.val, 0.);
    close(r.cumulative_active_return.val, 1.05 * 0.97 - 1.03 * 0.99);
    close(r.menchero_multi_period_linking_error.val, 0.);
}

fn currency_overlay() -> KarnoskySingerMencheroAttributionSpec<J> {
    let c = J::from_value;
    KarnoskySingerMencheroAttributionSpec {
        portfolio_asset_weights: vec![c(1.)],
        benchmark_asset_weights: vec![c(1.)],
        portfolio_currency_weights: vec![c(0.5); 2],
        benchmark_currency_weights: vec![c(1.), c(0.)],
        local_portfolio_returns: vec![c(0.08)],
        local_benchmark_returns: vec![c(0.08)],
        local_eurodollar_rates: vec![c(0.02), c(0.04)],
        base_eurodollar_rate: c(0.02),
        spot_fx_returns: vec![c(0.), J::variable(0.03, 0)],
        multi_period_port_returns: vec![c(0.01), c(1e-18), c(0.04)],
        multi_period_bench_returns: vec![c(0.04), c(0.), c(0.01)],
    }
}

#[test]
fn a_currency_overlay_does_not_require_a_matching_asset_position() {
    let r = evaluate_karnosky_singer_multicurrency_and_menchero_attribution(&currency_overlay());
    close(r.karnosky_singer_currency_management.val, 0.025);
    close(r.karnosky_singer_currency_management.d1[0], 0.5);
    close(r.karnosky_singer_active_return_error.val, 0.);
    close(r.cumulative_active_return.val / 1e-18, 1.01 * 1.04);
    close(r.menchero_multi_period_linking_error.val / 1e-18, 0.);
}

#[test]
#[should_panic(expected = "return histories")]
fn menchero_rejects_an_unpaired_observation() {
    let mut s = currency_overlay();
    s.multi_period_port_returns.pop();
    evaluate_karnosky_singer_multicurrency_and_menchero_attribution(&s);
}

fn changing_holdings() -> DgtwTreynorMazuyTimingSpec<J> {
    let c = J::from_value;
    let market = [-0.1, 0., 0.05, 0.1, 0.2];
    DgtwTreynorMazuyTimingSpec {
        current_weights: vec![c(0.6), c(0.4)],
        lagged_weights: vec![c(1.)],
        stock_returns: vec![c(0.08), J::variable(0.03, 0)],
        current_char_bench_returns: vec![c(0.06), c(0.04)],
        lagged_char_bench_returns: vec![c(0.05)],
        portfolio_excess_series: market.map(|x| c(0.01 + 0.8 * x + 2. * x * x)).to_vec(),
        market_excess_series: market.map(c).to_vec(),
    }
}

#[test]
fn dgtw_includes_entries_and_exits_at_their_period_weights() {
    // Daniel, Grinblatt, Titman & Wermers (1997), equations 1–3.
    let mut s = changing_holdings();
    let r = evaluate_dgtw_characteristic_and_treynor_mazuy_timing(&s);
    close(r.dgtw_characteristic_selectivity_cs.val, 0.008);
    close(r.dgtw_characteristic_selectivity_cs.d1[0], 0.4);
    close(r.dgtw_characteristic_timing_ct.val, 0.002);
    close(r.dgtw_average_style_as.val, 0.05);
    close(r.dgtw_decomposition_identity_error.val, 0.);
    close(r.treynor_mazuy_selectivity_alpha.val, 0.01);
    close(r.treynor_mazuy_market_beta.val, 0.8);
    close(r.treynor_mazuy_timing_gamma.val, 2.);
    std::mem::swap(&mut s.current_weights, &mut s.lagged_weights);
    std::mem::swap(
        &mut s.current_char_bench_returns,
        &mut s.lagged_char_bench_returns,
    );
    s.stock_returns.truncate(1);
    let r = evaluate_dgtw_characteristic_and_treynor_mazuy_timing(&s);
    close(r.dgtw_characteristic_timing_ct.val, -0.002);
    close(r.dgtw_average_style_as.val, 0.052);
}

#[test]
#[should_panic(expected = "return histories")]
fn timing_rejects_an_unpaired_observation() {
    let mut s = changing_holdings();
    s.portfolio_excess_series.pop();
    evaluate_dgtw_characteristic_and_treynor_mazuy_timing(&s);
}

fn hedge<T: Real>(w: T, a: T, b: T, rho: T) -> TascheLittermanHotSpotsBestHedgeReport<T> {
    evaluate_tasche_litterman_hot_spots_best_hedge_es_decomposition(
        &TascheLittermanHotSpotsBestHedgeSpec {
            focal_position_weight_w1: w,
            core_portfolio_weight_w2: T::one(),
            focal_asset_volatility_sigma1: a,
            core_portfolio_volatility_sigma2: b,
            asset_core_correlation_rho12: rho,
            focal_expected_return_mu1: T::zero(),
            core_expected_return_mu2: T::zero(),
            gaussian_es_tail_multiplier_m_alpha: T::one(),
        },
    )
}

#[test]
fn the_hedge_preserves_the_signed_residual_and_a_small_variance_reduction() {
    let c = J::from_value;
    let a = 11_f64;
    let b = a.next_down();
    let r = hedge(c(1.), J::variable(a, 0), c(b), c(-1.));
    close(r.total_portfolio_expected_shortfall.val / (a - b), 1.);
    close(r.total_portfolio_expected_shortfall.d1[0], 1.);
    close(r.focal_marginal_expected_shortfall.val, a);
    close(
        r.litterman_best_hedge_trade_delta_w1.val / ((b - a) / a),
        1.,
    );
    close(r.litterman_best_hedge_trade_delta_w1.d1[0], -b / (a * a));
    close(r.best_hedge_es_reduction.val / (a - b), 1.);
    // On the opposite side of the hedge, the focal asset reduces portfolio risk.
    let m = gaussian_expected_shortfall(0., 1., 0.99);
    let r = evaluate_tasche_euler_expected_shortfall_capital_allocation(
        &TascheEulerCapitalAllocationSpec {
            subportfolio_weight: c(0.5),
            subportfolio_volatility: J::variable(b, 0),
            rest_of_portfolio_volatility: c(a),
            portfolio_tail_correlation: c(-1.),
            subportfolio_expected_return: c(0.01),
        },
    );
    close(r.portfolio_expected_shortfall.val / (a - b), m * 0.5);
    close(r.portfolio_expected_shortfall.d1[0], -m * 0.5);
    close(r.euler_allocated_es_capital.val, -b * m * 0.5);
    close(r.subportfolio_euler_rorac.val, -0.01 / (b * m));

    let w = 0.5 + 1e-9;
    let r = hedge(J::variable(w, 0), c(1.), c(1.), c(-0.5));
    let offset = w - 0.5;
    let orthogonal = 0.75f64.sqrt();
    let delta = r.best_hedge_es_reduction;
    close(delta.val / (offset.powi(2) / (2. * orthogonal)), 1.);
    close(delta.d1[0] / offset, 1. / orthogonal);
    close(delta.d2[0][0], 1. / orthogonal);
}

#[test]
fn perfectly_correlated_desks_leave_only_their_net_exposure() {
    let m = gaussian_expected_shortfall(0., 1., 0.975);
    for v in [0.04_f64, 1.] {
        let cov = [vec![v; 2], vec![v; 2]];
        let flat =
            try_euler_gaussian_es_allocation_v16(&[0., 0.], &cov, &[1., -1.], 0.975).unwrap();
        assert_eq!(flat.allocation.es, 0.);
        assert!(flat.non_differentiable);
        for x in [1.5_f64, 1e100, 1e-180, 1e180] {
            let y = x.next_down();
            let sigma = (x - y) * v.sqrt();
            let w = [x, -y];
            let checked = try_euler_gaussian_es_allocation_v16(&[0., 0.], &cov, &w, 0.975).unwrap();
            assert!(!checked.non_differentiable);
            let g = euler_gaussian_es_allocation_aad(&[0., 0.], &cov, &w, 0.975);
            close(checked.allocation.es / sigma, m);
            close(g.es / sigma, m);
            for marginal in g.marginal_es {
                close(marginal, m * v.sqrt());
            }
            let f = factor_risk_attribution(&w, &[vec![1., 0.], vec![0., 1.]], &cov, &[0., 0.]);
            close(f.total_volatility / sigma, 1.);
            close(f.factor_risk_contributions[0] / x, v.sqrt());
            let e = evaluate_mcneil_frey_copula_tail_and_euler_allocation(
                &McneilFreyCopulaEulerAllocationSpec {
                    clayton_theta: 1.,
                    gumbel_theta: 1.,
                    student_t_df_nu: 3.,
                    student_t_corr_rho: 0.1,
                    desk_weights: [x, -y, 0., 0.],
                    desk_expected_losses: [0.; 4],
                    loss_covariance_4x4: [[v; 4]; 4],
                    es_tail_multiplier: 1.,
                },
            );
            close(e.total_portfolio_es / sigma, 1.);
            close(e.euler_desk_allocations[0] / x, v.sqrt());
        }
    }
}

#[test]
fn a_fixed_single_factor_has_locally_linear_signed_contributions() {
    let c = J::from_value;
    let a = 1.5_f64;
    let x = J::variable(a, 0);
    for sign in [1., -1.] {
        let b = a.next_down();
        let w = [x, c(-sign * b / 2.)];
        let loading = [1., sign * 2., 0., 0.];
        let matrix: [[J; 4]; 4] = loading.map(|i| loading.map(|j| c(0.04 * i * j)));
        let cov = [matrix[0][..2].to_vec(), matrix[1][..2].to_vec()];
        let (sigma, risk) = euler_risk_contributions(&cov, &w);
        let f = factor_risk_attribution(
            &w,
            &[vec![c(1.), c(0.)], vec![c(0.), c(1.)]],
            &cov,
            &[c(0.); 2],
        );
        let r = evaluate_mcneil_frey_copula_tail_and_euler_allocation(
            &McneilFreyCopulaEulerAllocationSpec {
                clayton_theta: c(1.),
                gumbel_theta: c(1.),
                student_t_df_nu: c(3.),
                student_t_corr_rho: c(0.1),
                desk_weights: [x, w[1], c(0.), c(0.)],
                desk_expected_losses: [c(0.); 4],
                loss_covariance_4x4: matrix,
                es_tail_multiplier: c(1.),
            },
        );
        for s in [sigma, f.total_volatility, r.total_portfolio_es] {
            close(s.val / (a - b), 0.2);
            close(s.d1[0], 0.2);
            close(s.d2[0][0], 0.);
        }
        for rc in [
            &risk[..],
            &f.factor_risk_contributions,
            &r.euler_desk_allocations,
        ] {
            close(rc[0].val, 0.2 * a);
            close(rc[0].d1[0], 0.2);
            close(rc[1].d1[0], 0.);
            close(rc[0].d2[0][0], 0.);
            close(rc[1].d2[0][0], 0.);
        }
    }
}

#[test]
fn live_covariance_and_small_independent_risk_survive_the_hedge() {
    let c = J::from_value;
    let v = J::variable(0.04, 0);
    let (sigma, rc) = euler_risk_contributions(&[vec![v; 2], vec![v; 2]], &[c(1.), c(-0.5)]);
    close(sigma.d1[0], 0.5 / (2. * 0.2));
    close(rc[0].d2[0][0], -1. / (4. * 0.2_f64.powi(3)));
    let v = 0.04_f64;
    let u = v.next_down();
    let cov = [vec![c(v), c(u)], vec![c(u), c(v)]];
    let (sigma, _) = euler_risk_contributions(&cov, &[J::variable(1., 0), c(-1.)]);
    close(sigma.val / (2. * (v - u)).sqrt(), 1.);
    let f = factor_risk_attribution(
        &[J::variable(1., 0)],
        &[vec![c(1.)]],
        &[vec![c(v)]],
        &[J::variable(0., 0)],
    );
    close(f.total_volatility.d1[0], 0.2 + 1. / (2. * 0.2));
}

#[test]
fn gaussian_risk_scales_covariance_together_with_exposure() {
    let m = gaussian_expected_shortfall(0., 1., 0.975);
    for (v, x) in [(1e-300_f64, 1.05_f64), (1e-310, 1e-50), (1e300, 1e50)] {
        let cov = [vec![v; 2], vec![v; 2]];
        for y in [0., x.next_down()] {
            let w = [x, -y];
            let sigma = (x - y) * v.sqrt();
            let checked = try_euler_gaussian_es_allocation_v16(&[0., 0.], &cov, &w, 0.975).unwrap();
            assert!(!checked.non_differentiable);
            for result in [
                checked.allocation,
                euler_gaussian_es_allocation_aad(&[0., 0.], &cov, &w, 0.975),
            ] {
                close(result.es / sigma, m);
                for marginal in result.marginal_es {
                    close(marginal / v.sqrt(), m);
                }
            }
        }
    }
    let c = [vec![1., 0.], vec![0., 0.]];
    let w = [1e-200, 1e300];
    let g = try_euler_gaussian_es_allocation_v16(&[0., 0.], &c, &w, 0.975).unwrap();
    close(g.allocation.es / w[0], m);
    close(g.allocation.marginal_es[0], m);
    close(g.allocation.marginal_es[1], 0.);
    let mut cov = [[0.; 4]; 4];
    cov[0][0] = 1.;
    let r = evaluate_mcneil_frey_copula_tail_and_euler_allocation(
        &McneilFreyCopulaEulerAllocationSpec {
            clayton_theta: 1.,
            gumbel_theta: 1.,
            student_t_df_nu: 3.,
            student_t_corr_rho: 0.1,
            desk_weights: [w[0], w[1], 0., 0.],
            desk_expected_losses: [0.; 4],
            loss_covariance_4x4: cov,
            es_tail_multiplier: m,
        },
    );
    close(r.total_portfolio_es / w[0], m);
    close(r.euler_desk_allocations[0] / w[0], m);
}

#[test]
#[should_panic(expected = "factor dimensions")]
fn omitted_factor_loadings_do_not_silently_drop_positions() {
    factor_risk_attribution(&[1., 2.], &[vec![1.]], &[vec![1.]], &[0., 0.]);
}
