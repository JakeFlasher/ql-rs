use ql_ad::{Dual, Dual2};
use ql_credit::{
    BaseCorrelationCurve, BaseCorrelationTrancheQuote, KthToDefaultBasketSpec,
    SurvivalProbabilityCurve, SyntheticCdoTranche, asb_recursive_expected_tranche_loss as asb,
    gaussian_lhp_expected_tranche_loss, kth_to_default_survival_probability as survive,
    price_kth_to_default_basket as basket, price_mezzanine_tranche_base_correlation as mezzanine,
    try_bootstrap_base_correlation_curve,
};
use ql_curves::FlatForwardCurve;
use ql_time::Date;

fn close(x: f64, y: f64) {
    assert!((x - y).abs() <= 2e-12 * y.abs().max(1.), "{x} vs {y}");
}

#[test]
fn fair_spread_and_probability_risk_use_unit_annuity_at_any_coupon() {
    let c = Dual::<2>::from_value;
    for coupon in [0., 1e-20, 0.01, -0.01] {
        let tranche = SyntheticCdoTranche {
            attachment: c(0.),
            detachment: c(1.),
            running_spread: Dual::variable(coupon, 1),
            payment_times: vec![c(1.)],
            accruals: vec![c(1.)],
        };
        let (protection, premium, fair) =
            tranche.price(&[Dual::variable(0.2, 0)], &[1], c(1.), c(0.), &[c(1.)]);
        close(protection.val, 0.2);
        close(premium.val, 0.9 * coupon);
        close(premium.d[1], 0.9);
        close(fair.val, 2. / 9.);
        close(fair.d[0], 100. / 81.);
        close(fair.d[1], 0.);
    }
}

#[test]
fn base_correlation_uses_quoted_thickness_for_pricing_and_calibration() {
    let curve = BaseCorrelationCurve {
        detachments: vec![1.],
        base_correlations: vec![0.4],
        hazard_rate: 0.,
        recovery_rate: 0.4,
        risk_free_rate: 0.,
        payment_times: vec![1.],
    };
    for (a, d) in [(0., 1e-10), (1e-14, 2e-14), (0.5, 0.5 + 1e-10)] {
        let (pv, fair, ann) = mezzanine(&curve, a, d, 0.01, 100.);
        close(ann, 100.);
        close(pv, -1.);
        close(fair, 0.);
    }
    // The limit per unit thickness is the Vasicek tail probability at A.
    // Choose A = 0.6 * 0.5 and p = 0.5, where symmetry gives 1/2.
    let mut median = curve.clone();
    median.hazard_rate = std::f64::consts::LN_2;
    let (pv, _, ann) = mezzanine(&median, 0.3, 0.3_f64.next_up(), 0., 1.);
    close(pv, 0.5);
    close(ann, 0.75);
    let d = 1e-10;
    let h = 2e-8_f64;
    let loss = gaussian_lhp_expected_tranche_loss(-(-h).exp_m1(), 0.4, 0.4, 0., d);
    let quote = BaseCorrelationTrancheQuote {
        attachment: 0.,
        detachment: d,
        running_spread: 0.,
        upfront: loss / d,
    };
    let curve = try_bootstrap_base_correlation_curve(&[quote], h, 0.4, 0., &[1.]).unwrap();
    close(curve.base_correlations[0], 0.4);
    close(mezzanine(&curve, 0., d, 0., 1.).0, quote.upfront);
}

#[test]
fn large_integer_loss_units_preserve_the_reachable_distribution() {
    // Every subset has a distinct loss. The full layer is linear and
    // should reduce to the sum of the name-level expected losses.
    let sizes: [usize; 16] = core::array::from_fn(|i| 1 << i);
    close(asb(&[0.2; 16], &sizes, 1., 0.9, 0., 65_536.), 0.2 * 65_535.);
    let big = usize::MAX;
    let unit = 1. / big as f64;
    close(asb(&[0.2], &[big], unit, 0., 0., 1.), 0.2);
    close(asb(&[0.2, 0.1], &[big, big], unit, 0., 0., 2.), 0.3);
    for rho in [0., 0.35, 0.99999, 1.] {
        let q = [0.2, 0.3, 0.45];
        let normal = asb(&q, &[2, 2, 1], 0.5, rho, 0.55, 1.43);
        close(
            asb(&q, &[big, big - 1, big / 2], unit, rho, 0.55, 1.43),
            normal,
        );
    }
}

#[test]
fn sharp_gaussian_transition_resolves_full_loss_and_all_default_ranks() {
    for rho in [0.5, 0.9, 0.999, 0.999999, 1.] {
        let q = [0.1, 0.2, 0.3];
        let mut sum = 0.;
        let mut triggers = 0.;
        for k in 1..=3 {
            let loss = asb(&q, &[1; 3], 1., rho, (k - 1) as f64, k as f64);
            let tail = 1. - survive(k, &q, rho);
            close(loss, tail);
            sum += loss;
            triggers += tail;
            if rho == 1. {
                close(tail, q[3 - k]);
            }
        }
        close(sum, 0.6);
        close(triggers, 0.6);
    }
    // With three median thresholds, the all-default orthant has a closed form.
    for r in [0., 1e-14, 1e-10, 1e-6, 0.5, 0.8, 0.9999] {
        let c = Dual2::<1>::from_value;
        let rho = Dual2::variable(r, 0);
        let y = asb(&[c(0.5); 3], &[1; 3], c(1.), rho, c(2.), c(3.));
        let scale = 3. / (2. * std::f64::consts::TAU);
        close(y.val, 0.125 + scale * r.asin());
        let slope = scale / ((1. - r) * (1. + r)).sqrt();
        close(y.d1[0], slope);
        close(y.d2[0][0], slope * r / ((1. - r) * (1. + r)));
    }
}

#[test]
fn correlated_rank_protection_matches_premium_trigger_and_orthant_jet() {
    let s = Date::from_ymd(2025, 1, 1).unwrap();
    let c = Dual2::<1>::from_value;
    let names =
        vec![SurvivalProbabilityCurve::new(s, vec![1.], vec![c(std::f64::consts::LN_2)]); 2];
    let d = FlatForwardCurve::new(s, c(0.));
    for r in [0., 0.2, 0.5, 0.95, 1.] {
        for k in [1, 2] {
            let spec = KthToDefaultBasketSpec {
                k,
                notional: c(1.),
                running_spread: c(0.01),
                correlation: if r == 1. { c(r) } else { Dual2::variable(r, 0) },
                recovery_rates: vec![c(0.1), c(0.7)],
                payment_times: vec![1.],
                accruals: vec![1.],
            };
            let v = basket(&spec, &names, &d);
            let p2 = 0.25 + r.asin() / std::f64::consts::TAU;
            let mass = if k == 1 { 1. - p2 } else { p2 };
            // Exchangeable names have the average loss severity on each rank.
            close(v.protection_leg_npv.val, 0.6 * mass);
            close(v.risky_annuity.val, 1. - 0.5 * mass);
            close(v.fair_spread.val, 0.6 * mass / (1. - 0.5 * mass));
            if r < 1. {
                let slope =
                    if k == 1 { -0.6 } else { 0.6 } / (std::f64::consts::TAU * (1. - r * r).sqrt());
                close(v.protection_leg_npv.d1[0], slope);
                close(v.protection_leg_npv.d2[0][0], slope * r / (1. - r * r));
            }
        }
    }
}

#[test]
fn multiple_intervals_all_ranks_partition_each_issuers_discounted_loss() {
    let s = Date::from_ymd(2025, 1, 1).unwrap();
    let c = Dual2::<1>::from_value;
    let hs = [0.1, 0.3, 0.5];
    let names = hs.map(|h| SurvivalProbabilityCurve::new(s, vec![2.], vec![c(h)]));
    let rate = 0.04;
    let d = FlatForwardCurve::new(s, c(rate));
    let recovery = [0.1, 0.2, 0.8];
    let mut total = 0.;
    for (&h, &r) in hs.iter().zip(&recovery) {
        let q = -(-h).exp_m1();
        total += (1. - r) * q * ((-rate).exp() + (-2. * rate - h).exp());
    }
    for r in [0., 0.4, 0.999, 1.] {
        let mut paid = c(0.);
        for k in 1..=3 {
            let spec = KthToDefaultBasketSpec {
                k,
                notional: c(1.),
                running_spread: c(0.01),
                correlation: if r == 1. { c(r) } else { Dual2::variable(r, 0) },
                recovery_rates: recovery.map(c).to_vec(),
                payment_times: vec![1., 2.],
                accruals: vec![1., 1.],
            };
            paid += basket(&spec, &names, &d).protection_leg_npv;
        }
        close(paid.val, total);
        close(paid.d1[0], 0.);
        assert!(paid.d2[0][0].abs() < 1e-8, "{r}: {paid:?}");
    }
}

#[test]
fn single_name_rank_keeps_tiny_piecewise_default_probabilities() {
    let s = Date::from_ymd(2025, 1, 1).unwrap();
    let d = FlatForwardCurve::new(s, 0.);
    let names = [SurvivalProbabilityCurve::new(
        s,
        vec![0.5, 1.],
        vec![0., 2e-20],
    )];
    let spec = KthToDefaultBasketSpec {
        k: 1,
        notional: 1e20,
        running_spread: 0.,
        correlation: 0.5,
        recovery_rates: vec![0.4],
        payment_times: vec![0., 0.5, 1.],
        accruals: vec![0., 0.5, 0.5],
    };
    close(basket(&spec, &names, &d).protection_leg_npv, 0.6);
}

#[test]
fn four_name_count_report_preserves_marginals_and_zero_hazard() {
    use ql_credit::{
        LandoSchonbucherBasketDefaultSpec,
        evaluate_lando_schonbucher_kth_to_default_basket as report,
    };
    for hazard in [0., -0.9_f64.ln()] {
        for beta in [0., 0.5, 0.98, 1.] {
            let r = report(&LandoSchonbucherBasketDefaultSpec {
                obligor_hazard_rates: [hazard; 4],
                factor_loading_beta: beta,
                recovery_rate: 0.4,
                risk_free_rate: 0.,
                maturity_years: 1.,
            });
            let expected = -(-hazard).exp_m1();
            close(
                r.unconditional_default_count_probs
                    .iter()
                    .enumerate()
                    .map(|(k, p)| k as f64 * p)
                    .sum(),
                4. * expected,
            );
            if beta == 1. {
                close(r.first_to_default_prob, expected);
                close(r.second_to_default_prob, expected);
            }
        }
    }
}

#[test]
fn homogeneous_rank_report_matches_orthants_and_active_basket_size() {
    use ql_credit::{
        HullWhiteNthToDefaultBasketSpec as Spec,
        evaluate_hull_white_nth_to_default_basket_cds_spread as report,
    };
    let spec = |m, h, rho| Spec {
        basket_size_m: m,
        individual_hazard_rate_lambda: h,
        recovery_rate_rec: 0.4,
        gaussian_copula_correlation_rho: rho,
        risk_free_rate_r: 0.,
        maturity_years_t: 1.,
    };
    let rare = report(&spec(2., 1e-20, 0.));
    close(rare.unconditional_second_to_default_prob / 1e-40, 1.);
    let h = std::f64::consts::LN_2;
    for r in [0., 0.5, 0.99999, 1.] {
        let v = report(&spec(2., h, r));
        let p2 = 0.25 + r.asin() / std::f64::consts::TAU;
        close(v.unconditional_first_to_default_prob, 1. - p2);
        close(v.unconditional_second_to_default_prob, p2);
        let zero = report(&spec(125., 0., r));
        close(zero.unconditional_first_to_default_prob, 0.);
        close(zero.unconditional_second_to_default_prob, 0.);
        close(zero.first_to_default_fair_spread_bps, 0.);
        close(zero.second_to_default_fair_spread_bps, 0.);
    }
    let c = Dual2::<2>::from_value;
    let m = Dual2::variable(5.1, 0);
    let r = Dual2::variable(0., 1);
    let v = report(&Spec {
        basket_size_m: m,
        individual_hazard_rate_lambda: c(h),
        recovery_rate_rec: c(0.4),
        gaussian_copula_correlation_rho: r,
        risk_free_rate_r: c(-0.02),
        maturity_years_t: c(1.),
    });
    let survive = 0.5_f64.powf(m.val);
    close(v.unconditional_first_to_default_prob.val, 1. - survive);
    close(
        v.unconditional_second_to_default_prob.val,
        1. - survive * (1. + m.val),
    );
    close(v.unconditional_first_to_default_prob.d1[0], h * survive);
    close(
        v.unconditional_first_to_default_prob.d2[0][0],
        -h * h * survive,
    );
    // Price's theorem at independence, where all thresholds are zero.
    close(
        v.unconditional_first_to_default_prob.d1[1],
        -2. * survive * m.val * (m.val - 1.) / std::f64::consts::TAU,
    );
}

#[test]
fn laurent_gregory_exact_layer_payoff_and_portfolio_loss() {
    use ql_credit::{
        LaurentGregoryRecursiveCdoSpec as Spec,
        evaluate_laurent_gregory_fft_recursion_synthetic_cdo_tranche as report,
    };
    let spec = |a, d, h, betas| Spec {
        attachment_point_ka: a,
        detachment_point_kd: d,
        recovery_rate_rec: 0.4,
        tier_hazard_rates_lambda: h,
        tier_factor_correlations_rho: betas,
        risk_free_rate_r: 0.,
        maturity_years_t: 5.,
    };
    let h = [0_f64, 0.02, 0.08];
    let expected = h
        .iter()
        .map(|&rate| -(-rate * 5.).exp_m1() * 0.2)
        .sum::<f64>();
    for betas in [[0.; 3], [0.2, 0.4, 0.6], [1.; 3]] {
        let whole = report(&spec(0., 1., h, betas));
        close(whole.terminal_expected_tranche_loss_fraction, expected);
        close(whole.tranche_protection_leg_pv, expected);
        close(
            report(&spec(0.65, 0.9, h, betas)).terminal_expected_tranche_loss_fraction,
            0.,
        );
        close(
            report(&spec(0., 0.05, [0.; 3], betas)).terminal_expected_tranche_loss_fraction,
            0.,
        );
    }
    // A single default exhausts this equity layer. Each tier has four names.
    let equity = report(&spec(0., 0.04, h, [0.; 3]));
    close(
        equity.terminal_expected_tranche_loss_fraction,
        -(-2.0_f64).exp_m1(),
    );
    let q = -(-0.1_f64).exp_m1();
    close(
        report(&spec(0.03, 0.07, [0.02; 3], [1.; 3])).terminal_expected_tranche_loss_fraction,
        q,
    );
}

#[test]
fn signed_factor_loadings_match_integrated_binomial_loss_counts() {
    use ql_credit::{
        LaurentGregoryRecursiveCdoSpec as Spec,
        evaluate_laurent_gregory_fft_recursion_synthetic_cdo_tranche as report,
    };
    // Independent long-double 61-point Gauss-Kronrod integral over the
    // 5^3 products of binomial(4,p_i | Z) masses. Central hazard bump 1e-7.
    for (beta, mezz, thin, slope) in [
        (
            [0.25, 0.35, 0.45],
            0.5252650031201032,
            0.3737465328545443,
            5.016519564234186,
        ),
        (
            [-0.4, 0.35, 0.65],
            0.5194562494539476,
            0.36449222295800975,
            7.801389683019023,
        ),
        (
            [-0.8, 0.82, 0.88],
            0.3912296457921561,
            0.29730430712047244,
            8.101375266037126,
        ),
        (
            [0.991, -0.963, 0.99],
            0.3530300619223397,
            0.3159784845009258,
            1.20422335e-8,
        ),
        (
            [1., -0.75, 0.94],
            0.430_753_867_575_997_9,
            0.3192266381564133,
            5.37564513e-6,
        ),
        (
            [-1., 0.5, 1.],
            0.330543697960292,
            0.2609051415900454,
            4.748889079588057,
        ),
    ] {
        let c = Dual::<1>::from_value;
        let price = |a, d| {
            report(&Spec {
                attachment_point_ka: c(a),
                detachment_point_kd: c(d),
                recovery_rate_rec: c(0.4),
                tier_hazard_rates_lambda: [Dual::variable(0.008, 0), c(0.02), c(0.045)],
                tier_factor_correlations_rho: beta.map(c),
                risk_free_rate_r: c(0.),
                maturity_years_t: c(5.),
            })
            .terminal_expected_tranche_loss_fraction
        };
        let v = price(0.03, 0.07);
        close(v.val, mezz);
        close(price(0.061, 0.06100000001).val, thin);
        assert!((v.d[0] - slope).abs() < 2e-9, "{beta:?} {v:?} vs {slope}");
        let mut total = c(0.);
        for w in [0., 0.03, 0.07, 0.15, 1.].windows(2) {
            total += price(w[0], w[1]) * (w[1] - w[0]);
        }
        let whole = price(0., 1.);
        close(total.val, whole.val);
        close(total.d[0], whole.d[0]);
    }
}

#[test]
fn rare_correlated_losses_partition_even_beyond_the_central_factor_grid() {
    let q = [1e-40; 3];
    for rho in [0.5, 0.9, 0.95, 0.99999] {
        let tranche = |a: f64, d: f64| asb(&q, &[1; 3], 1e40, rho, a * 1e40, d * 1e40);
        let equity = tranche(0., 1.);
        assert!(
            (1. - 1e-12..=3. + 1e-12).contains(&equity),
            "{rho}: {equity}"
        );
        close(tranche(0., 4.), 3.);
        let total = equity + tranche(1., 2.) + tranche(2., 3.);
        close(total, 3.);
    }
}

#[test]
fn midpoint_tranche_and_rank_cash_scale_before_large_balances_overflow() {
    let v = |face: f64| {
        SyntheticCdoTranche {
            attachment: 0.,
            detachment: face,
            running_spread: 0.1,
            payment_times: vec![0.25, 0.5],
            accruals: vec![],
        }
        .price(&[0.6, 0.7], &[1], face, 0.3, &[1., 1.])
    };
    let face = 1.6e308;
    let (prot, fee, spread) = v(face);
    // Mean outstanding 0.7, then 0.35. Neither date doubles the notional.
    close(prot / face, 0.7);
    close(fee / face, 0.02625);
    close(spread, v(1.).2);

    let s = Date::from_ymd(2026, 1, 1).unwrap();
    let d = FlatForwardCurve::new(s, 0.);
    let names = [SurvivalProbabilityCurve::new(
        s,
        vec![1.],
        vec![-0.9_f64.ln()],
    )];
    let spec = KthToDefaultBasketSpec {
        k: 1,
        notional: face,
        running_spread: 0.1,
        correlation: 0.2,
        recovery_rates: vec![0.4],
        payment_times: vec![1.],
        accruals: vec![1.],
    };
    let value = basket(&spec, &names, &d);
    close(value.risky_annuity / face, 0.95);
    close(value.protection_leg_npv / face, 0.06);
    close(value.fair_spread, 0.06 / 0.95);
    close(value.npv_buyer / face, -0.035);
}

#[test]
fn late_rank_premium_keeps_the_probability_of_remaining_survivors() {
    let s = Date::from_ymd(2026, 1, 1).unwrap();
    let d = FlatForwardCurve::new(s, 0.);
    for n in 1..=3 {
        let names = vec![SurvivalProbabilityCurve::new(s, vec![2.], vec![40.]); n];
        let spec = KthToDefaultBasketSpec {
            k: n,
            notional: 1e20,
            running_spread: 0.01,
            correlation: 0.,
            recovery_rates: vec![0.4; n],
            payment_times: vec![1., 1.1],
            accruals: vec![0., 0.1],
        };
        let q = |t: f64| -((n as f64) * (-(-40. * t).exp()).ln_1p()).exp_m1();
        close(
            basket(&spec, &names, &d).risky_annuity,
            1e20 * 0.05 * (q(1.) + q(1.1)),
        );
    }
}

#[test]
fn mixed_rank_uses_both_probability_tails_for_premium_and_marked_loss() {
    let date = Date::from_ymd(2026, 1, 1).unwrap();
    let c = Dual2::<3>::from_value;
    let discount = FlatForwardCurve::new(date, c(0.));
    let a = Dual2::variable(40., 0);
    let price = |b: f64, rho: f64, count: usize| {
        let names = [
            SurvivalProbabilityCurve::new(date, vec![2.], vec![a]),
            SurvivalProbabilityCurve::new(date, vec![1., 2.], vec![c(0.), Dual2::variable(b, 1)]),
            SurvivalProbabilityCurve::new(date, vec![2.], vec![c(0.)]),
        ];
        let spec = KthToDefaultBasketSpec {
            k: 1,
            notional: c(1e20),
            running_spread: c(0.01),
            correlation: if rho == 1. {
                c(rho)
            } else {
                Dual2::variable(rho, 2)
            },
            recovery_rates: vec![c(1.), c(0.)],
            payment_times: vec![1., 1.1],
            accruals: vec![0., 0.1],
        };
        basket(&spec, &names[..count], &discount)
    };
    // A third name that never defaults exercises the count recursion.
    for count in [2, 3] {
        for b in [0.1, 1e-20] {
            let x = price(b, 0., count);
            let u = (-40_f64).exp();
            let v = (-44_f64).exp();
            let q = (-0.1 * b).exp();
            let pd = -(-0.1 * b).exp_m1();
            // Conditional-linear interpolation gives the second issuer's
            // marginal default increment times mean first-issuer survival.
            let z = x.protection_leg_npv;
            let y = 0.5e20 * pd * (u + v);
            close(z.val / y, 1.);
            close(z.d1[0] / y, -(u + 1.1 * v) / (u + v));
            close(z.d1[1], 0.5e19 * q * (u + v));
            close(z.d2[0][1], -0.5e19 * q * (u + 1.1 * v));
            let a = ql_math::inv_norm_cdf(pd);
            let b = ql_math::inv_norm_cdf(u);
            let d = ql_math::inv_norm_cdf(v);
            let phi = ql_math::norm_pdf;
            let mixed = 0.5e20 * phi(a);
            close(z.d1[2] / (-mixed * (phi(b) + phi(d))), 1.);
            close(z.d2[2][2] / (mixed * a * (b * phi(b) + d * phi(d))), 1.);
            let fee = x.risky_annuity;
            close(fee.val, 0.5e19 * (u + v * q));
            close(fee.d1[0], -0.5e19 * (u + 1.1 * v * q));
            close(fee.d2[0][1], 0.55e18 * v * q);
        }
        // Positive conditional integral for P(name 2 defaults, name 1 survives)
        // using the two possible endpoints for the survivor.
        for (rho, b, expected) in [
            (0.15, 0.1, 0.025595355286423722),
            (0.6, 0.1, 4.910677420873541e-19),
            (0.9, 0.1, 1.1251178851304394e-116),
            (0.35, 1e-20, 7.263888693732232e-39),
        ] {
            close(price(b, rho, count).protection_leg_npv.val / expected, 1.);
        }
        let nested = price(0.1, 1., count);
        close(
            nested.risky_annuity.val,
            0.5e19 * ((-40_f64).exp() + (-44_f64).exp()),
        );
        assert_eq!(nested.protection_leg_npv.val, 0.);
    }
}

#[test]
fn terminal_rank_hazards_use_survival_and_cancel_the_flat_discount_rate() {
    use ql_credit::{
        LandoSchonbucherBasketDefaultSpec,
        evaluate_lando_schonbucher_kth_to_default_basket as report,
    };
    let mark = |h, b, r, t| {
        report(&LandoSchonbucherBasketDefaultSpec {
            obligor_hazard_rates: h,
            factor_loading_beta: b,
            recovery_rate: 0.4,
            risk_free_rate: r,
            maturity_years: t,
        })
    };
    let x = mark([0.015, 0.02, 0.025, 0.03], 0., 0.06, 5.);
    close(x.first_to_default_spread_bps, 540.);
    close(x.correlation_diversification_ratio, 1.);
    for beta in [0., 0.5, 1.] {
        let q = |r| mark([0.015, 0.02, 0.025, 0.03], beta, r, 5.);
        close(
            q(-0.03).second_to_default_spread_bps,
            q(0.06).second_to_default_spread_bps,
        );
    }
    let s = (-40_f64).exp();
    let y = mark([40.; 4], 0., 0., 1.);
    close(y.unconditional_default_count_probs[0] / s.powi(4), 1.);
    close(y.first_to_default_spread_bps, 6000. * 160.);
    close(
        y.second_to_default_spread_bps,
        -6000. * (s.powi(3) * (4. - 3. * s)).ln(),
    );
    // Direct integration of P(no default | factor) in a far joint tail.
    let rare = mark([70.; 4], 0.3, 0., 1.);
    close(rare.first_to_default_spread_bps, 1334252.5405260436);
    close(rare.second_to_default_spread_bps, 1065728.4886751887);
    let nested = mark([40.; 4], 1., 0., 1.);
    close(nested.first_to_default_spread_bps, 240000.);
    close(nested.second_to_default_spread_bps, 240000.);
    close(
        mark([1e-20; 4], 0., 0., 1.).correlation_diversification_ratio,
        1.,
    );
    let zero = mark([0.015, 0.02, 0.025, 0.03], 0., 0., 0.);
    assert_eq!(zero.first_to_default_prob, 0.);
    close(zero.first_to_default_spread_bps, 540.);
}

#[test]
fn terminal_rank_hazards_remain_finite_below_minimum_joint_survival() {
    use ql_credit::{
        LandoSchonbucherBasketDefaultSpec,
        evaluate_lando_schonbucher_kth_to_default_basket as report,
    };
    let c = Dual2::<1>::from_value;
    let x = report(&LandoSchonbucherBasketDefaultSpec {
        obligor_hazard_rates: [c(900.); 4],
        factor_loading_beta: Dual2::variable(0.3, 0),
        recovery_rate: c(0.4),
        risk_free_rate: c(0.03),
        maturity_years: c(1.),
    });
    // 55-digit conditional-normal integrals with first and second
    // derivatives evaluated under the integral sign.
    let first = x.first_to_default_spread_bps;
    let second = x.second_to_default_spread_bps;
    close(first.val, 17025812.815998625);
    close(second.val, 13730258.258639231);
    close(first.d1[0], -24016361.323478512);
    close(second.d1[0], -13908331.833964167);
    close(first.d2[0][0], -12039375.306662247);
    close(second.d2[0][0], -18099068.14662657);
}
