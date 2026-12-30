use ql_ad::{Dual2, Real, TapeScope, TapeVar};
use ql_models::*;

fn close(x: f64, y: f64) {
    assert!(
        (x - y).abs() <= 3e-13 * (1. + y.abs()),
        "{x:?} versus {y:?}"
    );
}

#[test]
fn surviving_nominal_debt_tracks_realized_price_in_both_directions() {
    type D = Dual2<2>;
    let c = D::from_value;
    let eval = |d| {
        evaluate_gomes_jermann_schmid_sticky_nominal_debt_leverage_sdf(
            &GomesJermannSchmidStickyLeverageSdfConfig {
                nominal_debt_to_output_ratio: c(0.5),
                unanticipated_deflation_shock: D::variable(d, 0),
                debt_maturity_stickiness: D::variable(0.8, 1),
                default_overhang_sensitivity: c(0.3),
                sdf_real_kernel_volatility: c(0.4),
            },
        )
    };
    for d in [0., 0.2, -0.2, 0.99] {
        let v = eval(d);
        let price = 1. - d;
        let delta = v.real_debt_burden_surge_bps;
        close(delta.val, (4000. / price) - 4000.);
        close(delta.d1[0], 4000. / price.powi(2));
        close(delta.d2[0][0], 8000. / price.powi(3));
        close(delta.d2[0][1], 5000. / price.powi(2));
        close(v.debt_overhang_investment_wedge_bps.val, 0.3 * delta.val);
        assert!(v.sticky_debt_credit_spread_bps.val.is_nan());
        assert!(v.sticky_leverage_equity_premium_bps.val.is_nan());
    }
    close(eval(-1e20).real_debt_burden_surge_bps.d1[0] * 1e40, 4_000.);
    assert!(eval(1.).real_debt_burden_surge_bps.val.is_nan());
}

#[test]
fn frozen_wage_bill_removes_ces_exposure_from_profit_elasticity() {
    type D = Dual2<2>;
    let c = D::from_value;
    let eval = |s, u, mu| {
        evaluate_favilukis_lin_sticky_wage_operating_leverage_sdf(
            &FavilukisLinStickyWageSdfConfig {
                wage_stickiness_fraction: D::variable(mu, 0),
                labor_cost_to_output_share: c(s),
                capital_labor_complementarity: D::variable(u, 1),
                aggregate_tfp_volatility: c(0.04),
                sdf_market_price_of_risk: c(0.25),
            },
        )
    };
    for u in [0.25, 1., 2., 4.] {
        let v = eval(0.6, u, 1.);
        let exposure = v.sticky_wage_operating_leverage_multiplier;
        close(exposure.val, 2.5);
        assert_eq!(exposure.d1[1], 0.);
        close(exposure.d2[0][1], -1.);
        close(v.amplified_profit_volatility.val, 0.1);
        close(v.sticky_wage_equity_premium_bps.val, 250.);
        let flexible = eval(0.6, u, 0.);
        close(
            v.value_minus_growth_wage_spread_bps.val,
            250. - flexible.sticky_wage_equity_premium_bps.val,
        );
    }
    // A small wage bill still changes the spread even when 1−s rounds to 1.
    close(
        eval(1e-20, 1., 0.5).value_minus_growth_wage_spread_bps.val * 1e20,
        50.,
    );
    assert!(eval(1., 1., 0.5).amplified_profit_volatility.val.is_nan());
}

#[test]
fn physical_and_intangible_values_enter_measured_q_once() {
    let v = |ratio, vol| {
        evaluate_hall_capital_accumulation_intangible_tobin_q_sdf(
            &HallCapitalAccumulationIntangibleConfig {
                net_physical_investment_rate: 0.045,
                physical_adjustment_cost_alpha: 8.5,
                intangible_capital_ratio: ratio,
                intangible_obsolescence_rate: 0.15,
                sdf_pricing_kernel_volatility: vol,
            },
        )
    };
    let q = v(0.58, 0.35);
    close(q.physical_marginal_tobin_q, 1.3825);
    close(q.intangible_augmented_average_q, 1.9625);
    close(q.intangible_market_value_share, 0.58 / 1.9625);
    assert!(q.hall_equilibrium_equity_premium_bps.is_nan());
    let deterministic = v(0.58, 0.);
    assert_eq!(
        q.intangible_augmented_average_q,
        deterministic.intangible_augmented_average_q
    );
    assert_eq!(deterministic.hall_equilibrium_equity_premium_bps, 0.);
}

#[test]
fn kpss_output_contribution_matches_table_four_on_both_intensity_scales() {
    // One SD in the authors' replication panel in grant-announcement units.
    let own = 0.053_542_356_740_140_51;
    let rival = 0.090_559_170_382_497_33;
    let guard = TapeScope::guard();
    let [x, y] = TapeScope::with_active(|t| [t.input(own / 0.45), t.input(rival / 0.45)]);
    let c = TapeVar::from_f64;
    let v = evaluate_kogan_papanikolaou_seru_stoffman_patent_innovation_sdf(
        &KoganPapanikolaouSeruStoffmanPatentSdfConfig {
            own_patent_innovation_intensity: x,
            rival_patent_creative_destruction: y,
            creative_destruction_erosion_theta: c(0.072_794_456_729_543_49),
            aggregate_innovation_volatility: c(0.12),
            displacement_sdf_risk_price: c(2.8),
        },
    );
    let tape = guard.stop().unwrap();
    let g = tape.gradient_from(v.net_creative_destruction_growth_bps);
    close(g.gradient(x) * own / 0.45, 86.941_632_001_891_53);
    close(g.gradient(y) * rival / 0.45, -146.493_457_997_156_84);
    assert!(v.patent_innovation_equity_premium_bps.val().is_nan());
}

#[test]
fn blb_convex_marginal_costs_include_monthly_quit_replacement_without_unit_labor_price() {
    type D = Dual2<2>;
    let c = D::from_value;
    let eval = |h, cn, ck, investment| {
        evaluate_belo_lin_bazdresch_labor_hiring_investment_sdf(
            &BeloLinBazdreschLaborHiringInvestmentSdfConfig {
                net_labor_hiring_rate: h,
                capital_investment_rate: investment,
                labor_adjustment_convexity: cn,
                capital_adjustment_convexity: ck,
                labor_operating_leverage: c(0.43),
                productivity_risk_price: c(0.092),
            },
        )
    };
    let investment = c(0.115 / 12.);
    for h in [-0.01, 0., 0.075 / 12.] {
        let v = eval(D::variable(h, 0), D::variable(2.7, 1), c(3.3), investment);
        let qn = v.marginal_labor_tobin_q;
        close(qn.val, 2.7 * (h + 0.01));
        close(qn.d1[0], 2.7);
        close(qn.d1[1], h + 0.01);
        close(qn.d2[0][1], 1.);
        close(v.marginal_capital_tobin_q.val, 1. + 3.3 * (0.115 / 12.));
        assert!(v.expected_equity_return.val.is_nan());
        assert!(v.low_minus_high_hiring_return_spread.val.is_nan());
        for (point, grid_h) in v.hiring_profile.iter().zip([-0.05, 0.02, 0.10, 0.22]) {
            assert_eq!(point.hiring_rate.val, grid_h);
            close(point.marginal_worker_shadow_q.val, 2.7 * (grid_h + 0.01));
            assert!(point.expected_stock_return.val.is_nan());
        }
    }
    assert!(
        eval(c(-1.01), c(2.7), c(3.3), investment)
            .marginal_labor_tobin_q
            .val
            .is_nan()
    );
    assert!(
        eval(c(0.), c(-0.1), c(3.3), investment)
            .marginal_labor_tobin_q
            .val
            .is_nan()
    );
    assert!(
        eval(c(0.), c(2.7), c(-0.1), investment)
            .marginal_capital_tobin_q
            .val
            .is_nan()
    );
    let capital_q = |ik| {
        eval(c(0.), c(2.7), c(3.3), c(ik))
            .marginal_capital_tobin_q
            .val
    };
    close(capital_q(-0.99), 1. - 3.3 * 0.99);
    assert!(capital_q(-1.).is_nan());
}

#[test]
fn blv_brand_marginal_q_and_value_share_preserve_large_stock_ratios() {
    type D = Dual2<2>;
    let c = D::from_value;
    let physical = 1. + 6. * 0.12 / 12.;
    for a in [0., 0.005, 0.22 / 12., 1e20] {
        let v = brand(D::variable(a, 0), D::variable(0.38, 1), c(18.5));
        let q = 1. + 18.5 * a;
        let denom = physical + 0.38 * q;
        close(v.marginal_q_brand_capital.val, q);
        close(v.marginal_q_brand_capital.d1[0], 18.5);
        close(v.brand_value_share_of_firm.val, 0.38 * q / denom);
        close(
            v.brand_value_share_of_firm.d1[0] * denom * denom,
            physical * 0.38 * 18.5,
        );
        close(
            v.brand_value_share_of_firm.d1[1] * denom,
            physical * q / denom,
        );
        assert!(v.brand_capital_risk_premium_bps.val.is_nan());
        assert!(v.total_expected_equity_return_bps.val.is_nan());
    }
    let huge = brand(1e100, 1e200, 18.5);
    close(huge.brand_value_share_of_firm, 1.);
    for (stock, cost) in [(1e-200, 1.), (1e-310, 1e110)] {
        let v = brand(D::variable(1e200, 0), c(stock), c(cost)).brand_value_share_of_firm;
        close(v.val, 1. / (1. + physical));
        close(v.d1[0] * 1e200, physical / (1. + physical).powi(2));
    }
    let invalid = brand(-0.01, 0.38, 18.5);
    assert!(invalid.marginal_q_brand_capital.is_nan());
    assert!(invalid.brand_value_share_of_firm.is_nan());
}

fn brand<T: Real>(advertising: T, stock: T, cost: T) -> BeloLinVitorinoBrandCapitalSdfReport<T> {
    evaluate_belo_lin_vitorino_brand_capital_intangible_sdf(&BeloLinVitorinoBrandCapitalSdfConfig {
        advertising_to_brand_capital_rate: advertising,
        brand_to_physical_capital_ratio: stock,
        brand_depreciation_rate: T::from_f64(0.5 / 12.),
        brand_adjustment_convexity: cost,
        aggregate_productivity_beta: T::from_f64(1.05),
    })
}

fn matching<T: Real>(theta: T, shock: T) -> KuehnSimutinWangLaborSearchCapmReport<T> {
    evaluate_kuehn_simutin_wang_labor_search_tightness_sdf(&KuehnSimutinWangLaborSearchCapmConfig {
        vacancy_to_unemployment_tightness: theta,
        matching_efficiency_shock: shock,
        firm_hiring_replacement_intensity: T::from_f64(0.62),
        market_factor_beta: T::from_f64(1.05),
        vacancy_posting_cost_ratio: T::from_f64(0.18),
    })
}

#[test]
fn ksw_matching_function_is_smooth_across_unit_tightness_and_extremes() {
    type D = Dual2<2>;
    let c = D::from_value;
    const XI: f64 = 1.27;
    for (theta, shock) in [(0.01, 0.), (0.75, 0.035), (1., 0.), (100., -0.05)] {
        let v = matching(D::variable(theta, 0), D::variable(shock, 1));
        let expected = shock.exp() * theta / (1. + theta.powf(XI)).powf(1. / XI);
        let d_theta = expected / (theta * (1. + theta.powf(XI)));
        close(v.job_finding_rate.val, expected);
        close(v.job_finding_rate.d1[0], d_theta);
        close(v.job_finding_rate.d1[1], expected);
        close(v.job_finding_rate.d2[0][1], d_theta);
        assert!(v.labor_tightness_beta.val.is_nan());
        assert!(v.matching_efficiency_risk_premium_bps.val.is_nan());
        assert!(v.expected_equity_excess_return_bps.val.is_nan());
    }
    let zero = matching(D::variable(0., 0), D::variable(0.035, 1));
    assert_eq!(zero.job_finding_rate.val, 0.);
    close(zero.job_finding_rate.d1[0], 0.035_f64.exp());
    close(matching(c(1e100), c(0.)).job_finding_rate.val, 1.);
    assert!(matching(c(-0.1), c(0.)).job_finding_rate.val.is_nan());
    assert_eq!(matching(0., 900.).job_finding_rate, 0.);
    close(
        matching(1e-300, 900.).job_finding_rate,
        (1e-300_f64.ln() + 900.).exp(),
    );
}

#[test]
fn scarce_vacancies_retain_the_curvature_of_matches_per_job_seeker() {
    let xi = 1.27;
    for theta in [1e-12_f64, 1e-100, 1e-200] {
        let curvature = -(1. + xi) * theta.powf(xi - 1.) / (1. + theta.powf(xi)).powf(2. + 1. / xi);
        let r = matching(Dual2::<1>::variable(theta, 0), Dual2::zero()).job_finding_rate;
        close(r.d2[0][0] / curvature, 1.);
        let guard = TapeScope::guard_with_hessian();
        let t = TapeScope::with_active(|tx| tx.input(theta));
        let out = matching(t, TapeVar::zero()).job_finding_rate;
        let (_, _, h) = guard.stop().unwrap().value_grad_and_hessian(&out, &[t]);
        close(h[0][0] / curvature, 1.);
    }
}

#[test]
fn ep_organization_capital_exposes_shareholders_negatively_to_frontier_shocks() {
    let cfg = EisfeldtPapanikolaouOrgCapitalSdfConfig::default();
    let r = evaluate_eisfeldt_papanikolaou_organization_capital_sdf(&cfg);
    let beta = -0.65 * 0.72 / 1.72;
    let prem = 0.65 * 0.14 * 0.38;
    close(r.frontier_shock_exposure_beta, beta);
    close(r.talent_compensation_rent_share, -beta * 0.14);
    close(r.low_org_capital_expected_return, 0.055 + 0.0403 * prem);
    close(r.high_org_capital_expected_return, 0.055 + 0.373 * prem);
    close(r.omk_organization_capital_spread, (0.373 - 0.0403) * prem);
    close(
        r.high_org_capital_expected_return - r.low_org_capital_expected_return,
        r.omk_organization_capital_spread,
    );
    for (got, ok) in r
        .org_capital_quartile_returns
        .iter()
        .zip([0.20, 0.45, 0.75, 1.15])
    {
        close(*got, 0.055 + (ok / (1. + ok)) * prem);
    }

    let guard = TapeScope::guard();
    let [theta, sigma, price] =
        TapeScope::with_active(|t| [t.input(0.65), t.input(0.14), t.input(0.38)]);
    let v = evaluate_eisfeldt_papanikolaou_organization_capital_sdf(
        &EisfeldtPapanikolaouOrgCapitalSdfConfig {
            organization_to_physical_capital_ratio: TapeVar::from_f64(0.72),
            key_talent_outside_option_sensitivity: theta,
            frontier_technology_shock_volatility: sigma,
            frontier_shock_risk_price: price,
            aggregate_productivity_risk_price: TapeVar::from_f64(0.055),
        },
    );
    let tape = guard.stop().unwrap();
    let g = tape.gradient_from(v.omk_organization_capital_spread);
    let spread = 0.373 - 0.0403;
    close(g.gradient(theta), spread * 0.14 * 0.38);
    close(g.gradient(sigma), spread * 0.65 * 0.38);
    close(g.gradient(price), spread * 0.65 * 0.14);

    let bad = evaluate_eisfeldt_papanikolaou_organization_capital_sdf(
        &EisfeldtPapanikolaouOrgCapitalSdfConfig {
            organization_to_physical_capital_ratio: -0.1,
            ..cfg
        },
    );
    assert!(bad.frontier_shock_exposure_beta.is_nan());
    assert!(bad.talent_compensation_rent_share.is_nan());
    close(bad.omk_organization_capital_spread, spread * prem);
}

#[test]
fn organization_value_weights_apply_before_rounding_the_premium_and_exposure() {
    let c = Dual2::<1>::from_value;
    let eval = |ratio, sensitivity, volatility, price, common| {
        evaluate_eisfeldt_papanikolaou_organization_capital_sdf(
            &EisfeldtPapanikolaouOrgCapitalSdfConfig {
                organization_to_physical_capital_ratio: Dual2::variable(ratio, 0),
                key_talent_outside_option_sensitivity: c(sensitivity),
                frontier_technology_shock_volatility: c(volatility),
                frontier_shock_risk_price: c(price),
                aggregate_productivity_risk_price: c(common),
            },
        )
    };
    let r = eval(1e20, 1., 2., 1e308, 0.055);
    close(r.frontier_shock_exposure_beta.d1[0] * 1e40, -1.);
    close(r.frontier_shock_exposure_beta.d2[0][0] * 1e60, 2.);
    close(
        r.omk_organization_capital_spread.val / 1e308,
        2. * (0.373 - 0.0403),
    );
    close(r.high_org_capital_expected_return.val / 1e308, 2. * 0.373);
    let common = -0.746 * 1e308;
    let offset = eval(1., 1., 2., 1e308, common);
    assert_eq!(
        offset.high_org_capital_expected_return.val,
        0.746_f64.mul_add(1e308, common)
    );
    let large = eval(1e200, 1e200, 1., 1., 0.055);
    close(large.frontier_shock_exposure_beta.d1[0] * 1e200, -1.);
    close(large.talent_compensation_rent_share.d1[0] * 1e200, 1.);
    let small = eval(1e-30, 1e-300, 1e308, 0.38, 0.055);
    close(small.talent_compensation_rent_share.val * 1e22, 1.);
}

#[test]
fn lpy_vintage_capital_ratio_inverts_age_and_rolls_back_tape_on_invalid_inputs() {
    for lambda in [0., 0.4] {
        let cfg = LinPalazzoYangOldCapitalAgeSdfConfig {
            firm_capital_age_years: 11.,
            frontier_tech_volatility: 0.15,
            adoption_fixed_cost: 0.26,
            old_capital_operating_cost: 0.17,
            embodied_tech_risk_price: lambda,
        };
        let v = evaluate_lin_palazzo_yang_old_capital_mortality_sdf(&cfg);
        assert!(v.technology_adoption_hazard.is_nan());
        assert!(v.frontier_obsolescence_beta.is_nan());
        assert!(v.firm_expected_excess_return.is_nan());
        assert!(v.capital_age_quartile_returns.iter().all(|x| x.is_nan()));
        if lambda == 0. {
            assert_eq!(v.old_minus_young_capital_spread_bps, 0.);
        } else {
            assert!(v.old_minus_young_capital_spread_bps.is_nan());
        }
    }

    type D = Dual2<1>;
    let c = D::from_value;
    let decay = 4. * (-0.028_f64).ln_1p() - 0.02;
    let expected = (11. * decay).exp();
    let ratio = LinPalazzoYangOldCapitalAgeSdfConfig {
        firm_capital_age_years: D::variable(11., 0),
        frontier_tech_volatility: c(0.15),
        adoption_fixed_cost: c(0.26),
        old_capital_operating_cost: c(0.17),
        embodied_tech_risk_price: c(0.4),
    }
    .try_vintage_capital_ratio()
    .unwrap();
    close(ratio.val, expected);
    close(ratio.d1[0], decay * expected);
    close(ratio.d2[0][0], decay * decay * expected);

    let mut nan_lane = D::variable(11., 0);
    nan_lane.d1[0] = f64::NAN;
    let mut overflow_lane = D::variable(0., 0);
    overflow_lane.d1[0] = f64::MAX;
    for bad_dual in [nan_lane, overflow_lane] {
        let cfg = LinPalazzoYangOldCapitalAgeSdfConfig {
            firm_capital_age_years: bad_dual,
            frontier_tech_volatility: c(0.15),
            adoption_fixed_cost: c(0.26),
            old_capital_operating_cost: c(0.17),
            embodied_tech_risk_price: c(0.4),
        };
        assert!(matches!(
            cfg.try_vintage_capital_ratio(),
            Err(ModelsError::InvalidInput(_))
        ));
    }

    let guard = TapeScope::guard_with_hessian();
    let [neg, huge, nan_age] =
        TapeScope::with_active(|tx| [tx.input(-1.), tx.input(10_000.), tx.input(f64::NAN)]);
    let before = TapeScope::with_active(|tx| (tx.len(), tx.mark()));
    for bad_age in [neg, huge, nan_age] {
        let cfg = LinPalazzoYangOldCapitalAgeSdfConfig {
            firm_capital_age_years: bad_age,
            frontier_tech_volatility: TapeVar::from_f64(0.15),
            adoption_fixed_cost: TapeVar::from_f64(0.26),
            old_capital_operating_cost: TapeVar::from_f64(0.17),
            embodied_tech_risk_price: TapeVar::from_f64(0.4),
        };
        assert!(matches!(
            cfg.try_vintage_capital_ratio(),
            Err(ModelsError::InvalidInput(_))
        ));
        assert_eq!(TapeScope::with_active(|tx| (tx.len(), tx.mark())), before);
    }
    guard.stop().unwrap();
}
