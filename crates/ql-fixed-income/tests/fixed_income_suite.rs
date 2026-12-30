use ql_ad::{Dual, Dual2, Real};
use ql_curves::{DiscountCurve, FlatForwardCurve, YieldTermStructure};
use ql_fixed_income::*;
use ql_inflation::ZeroInflationCurve;
use ql_time::{Date, DayCounter};

fn panics<R>(f: impl FnOnce() -> R) -> bool {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err()
}

fn assert_rejects_mutations<S: Clone>(
    base: &S,
    mutations: &[fn(&mut S)],
    mut is_rejected: impl FnMut(&S) -> bool,
) {
    for (idx, mutate) in mutations.iter().enumerate() {
        let mut spec = base.clone();
        mutate(&mut spec);
        assert!(is_rejected(&spec), "mutation {idx} was not rejected");
    }
}

fn assert_dual_lanes_match_fd<const N: usize, const M: usize>(
    ad: &[Dual<N>; M],
    h: f64,
    tol: f64,
    relative: bool,
    mut eval_bump: impl FnMut(usize, f64) -> [f64; M],
) {
    for lane in 0..N {
        let (up, dn) = (eval_bump(lane, h), eval_bump(lane, -h));
        for (m, ((ad_m, &up_m), &dn_m)) in ad.iter().zip(&up).zip(&dn).enumerate() {
            let fd = (up_m - dn_m) / (2.0 * h);
            let bound = if relative {
                tol * fd.abs().max(1.0)
            } else {
                tol
            };
            assert!(
                ad_m.d[lane].is_finite() && (ad_m.d[lane] - fd).abs() < bound,
                "component {m} lane {lane}: AD {} vs FD {fd}",
                ad_m.d[lane]
            );
        }
    }
}

fn assert_dual2_jets_close<const N: usize>(
    actual: Dual2<N>,
    expected: Dual2<N>,
    tols: [f64; 3],
    relative: bool,
) {
    let bound = |tol: f64, r: f64| {
        if relative {
            tol * r.abs().max(1.0)
        } else {
            tol
        }
    };
    assert!(
        (actual.val - expected.val).abs() < bound(tols[0], expected.val),
        "val: {} vs {}",
        actual.val,
        expected.val
    );
    for i in 0..N {
        assert!(
            (actual.d1[i] - expected.d1[i]).abs() < bound(tols[1], expected.d1[i]),
            "d1[{i}]: {} vs {}",
            actual.d1[i],
            expected.d1[i]
        );
        for j in 0..N {
            assert!(
                (actual.d2[i][j] - expected.d2[i][j]).abs() < bound(tols[2], expected.d2[i][j]),
                "d2[{i}][{j}]: {} vs {}",
                actual.d2[i][j],
                expected.d2[i][j]
            );
        }
    }
}

fn assert_dual2_hessian_matches_fd<const N: usize, const M: usize>(
    ad: &[Dual2<N>; M],
    mid: &[f64; M],
    x: [f64; N],
    h: [f64; N],
    tols: [f64; 2],
    mut eval: impl FnMut([f64; N]) -> [f64; M],
) {
    for i in 0..N {
        let (mut up, mut dn) = (x, x);
        up[i] += h[i];
        dn[i] -= h[i];
        let (f_up, f_dn) = (eval(up), eval(dn));
        for m in 0..M {
            let d1_fd = (f_up[m] - f_dn[m]) / (2.0 * h[i]);
            assert!(ad[m].d1[i].is_finite() && ad[m].d2[i][i].is_finite());
            assert!((ad[m].d1[i] - d1_fd).abs() < tols[0], "m={m} d1[{i}]");
            if N == 1 {
                let d2_fd = (f_up[m] - 2.0 * mid[m] + f_dn[m]) / (h[i] * h[i]);
                assert!((ad[m].d2[i][i] - d2_fd).abs() < tols[1], "m={m} d2");
            }
        }
        if N > 1 {
            for j in 0..N {
                let (mut pp, mut pm, mut mp, mut mm) = (up, up, dn, dn);
                pp[j] += h[j];
                pm[j] -= h[j];
                mp[j] += h[j];
                mm[j] -= h[j];
                let (f_pp, f_pm, f_mp, f_mm) = (eval(pp), eval(pm), eval(mp), eval(mm));
                for m in 0..M {
                    let fd = (f_pp[m] - f_pm[m] - f_mp[m] + f_mm[m]) / (4.0 * h[i] * h[j]);
                    assert!((ad[m].d2[i][j] - fd).abs() < tols[1], "m={m} d2[{i}][{j}]");
                }
            }
        }
    }
}

#[test]
fn nss_short_end_and_ols_recovery() {
    let curve = NelsonSiegelSvensson {
        reference_date: Date(0),
        beta0: 0.03,
        beta1: -0.01,
        beta2: 0.02,
        beta3: -0.005,
        tau1: 1.5,
        tau2: 5.0,
    };
    assert!((curve.zero_rate(0.0) - 0.02).abs() < 1e-14);
    assert!((curve.forward_rate(0.0) - 0.02).abs() < 1e-14);
    let times: Vec<f64> = (1..=12).map(|i| i as f64 / 2.0).collect();
    let rates: Vec<f64> = times.iter().map(|&t| curve.zero_rate(t)).collect();
    let fit = NelsonSiegelSvensson::<f64>::fit_ols_for_taus(&times, &rates, 1.5, 5.0);
    for (a, b) in [
        (fit.beta0, curve.beta0),
        (fit.beta1, curve.beta1),
        (fit.beta2, curve.beta2),
        (fit.beta3, curve.beta3),
    ] {
        assert!((a - b).abs() < 1e-10, "{a} {b}");
    }
}

#[test]
fn nss_fallible_fit_and_boundary_guards() {
    let times = [0.25, 0.5, 1.0, 3.0, 5.0];
    let rates = [0.02, 0.024, 0.03, 0.038, 0.045];
    let fit = NelsonSiegelSvensson::<f64>::try_fit_ols_for_taus(&times, &rates, 1.5, 5.0)
        .expect("stable short-pillar fit");
    assert!(fit.zero_rate(10.0).is_finite());
    assert!(fit.zero_rate(30.0).is_finite());
    assert!(fit.zero_rate(10.0).abs() < 0.2);
    assert!(fit.zero_rate(30.0).abs() < 0.2);
    assert!(matches!(
        NelsonSiegelSvensson::<f64>::try_fit_ols_for_taus(&[1.0, 0.5], &[0.02, 0.03], 1.5, 5.0),
        Err(NssError::InvalidPillars)
    ));
    assert!(matches!(
        NelsonSiegelSvensson::<f64>::try_fit_ols_for_taus(&[f64::NAN], &[0.02], 1.5, 5.0),
        Err(NssError::NonFiniteInput)
    ));
    assert_eq!(fit.discount_factor(-1.0), 1.0);
    assert!(fit.zero_rate(-1.0).is_finite());
    let d = Date::from_ymd(2024, 1, 1).unwrap();
    assert!(
        <NelsonSiegelSvensson<f64> as YieldTermStructure<f64>>::forward_rate(
            &fit,
            d,
            d,
            DayCounter::Act365Fixed,
        )
        .is_finite()
    );
    let smooth = NelsonSiegelSvensson {
        reference_date: Date(0),
        beta0: 0.03,
        beta1: 0.0,
        beta2: 1.0,
        beta3: 0.0,
        tau1: 1.5,
        tau2: 5.0,
    };
    for t in [1e-7, 1e-6, 1e-5, 1e-4, 1e-3] {
        assert!(smooth.zero_rate(t).is_finite());
    }
}

#[test]
fn nss_reduced_fit_retains_the_supplied_slope_decay_and_checked_rank() {
    // Drop the second curvature column. The remaining two loadings use τ₁,
    // even if the second curvature has a shorter decay.
    let times = [0.25, 0.5, 1., 2., 3.];
    let rates = times.map(|t: f64| {
        let x = t / 5.;
        let level = -(-x).exp_m1() / x;
        0.03 - 0.04 * level + 0.02 * (level - (-x).exp())
    });
    for n in [3, 5] {
        let curve =
            NelsonSiegelSvensson::<f64>::try_fit_ols_for_taus(&times[..n], &rates[..n], 5., 1.5)
                .unwrap();
        assert_eq!((curve.tau1, curve.tau2, curve.beta3), (5., 1.5, 0.));
        for (t, r) in times.into_iter().zip(rates) {
            assert!((curve.zero_rate(t) - r).abs() < 5e-14);
        }
    }
    for (times, rates) in [
        (&[1., 1. + 1e-12][..], &[0.01, 0.03][..]),
        (&[0.5, 1., 2.], &[1e308, -1e308, 1e308]),
    ] {
        assert_eq!(
            NelsonSiegelSvensson::<f64>::try_fit_ols_for_taus(times, rates, 5., 1.5),
            Err(NssError::SingularSolve)
        );
    }
}

#[test]
fn nss_short_decays_have_finite_forward_limits_and_smooth_zero_rates() {
    type D = Dual2<1>;
    let c = D::from_value;
    for tau in [f64::from_bits(1), 1e-300] {
        let nss = NelsonSiegelSvensson {
            reference_date: Date::EPOCH,
            beta0: c(0.03),
            beta1: c(-0.01),
            beta2: c(0.02),
            beta3: c(0.01),
            tau1: D::variable(tau, 0),
            tau2: c(1.),
        };
        let fitted = FittedBondDiscountCurve::from_parameters(
            nss.reference_date,
            DayCounter::Act365Fixed,
            nss.reference_date.add_days(730),
            SvenssonBondFit::new(),
            vec![
                nss.beta0, nss.beta1, nss.beta2, nss.beta3, nss.tau1, nss.tau2,
            ],
        )
        .unwrap();
        let e = (-1_f64).exp();
        for fwd in [nss.forward_rate(c(1.)), fitted.instantaneous_forward(1.)] {
            assert_eq!(fwd.val, 0.03 + 0.01 * e);
            assert_eq!((fwd.d1[0], fwd.d2[0][0]), (0., 0.));
        }
        // The integral of each of the first two decaying forward
        // loadings is tau to machine precision over the first year.
        for zero in [nss.zero_rate(c(1.)), fitted.zero_rate(1.)] {
            assert!((zero.val - (0.03 + 0.01 * (1. - 2. * e))).abs() < 1e-16);
            assert_eq!((zero.d1[0], zero.d2[0][0]), (0.01, 0.));
        }
    }
}

#[test]
fn nss_tail_retains_the_forward_loading_and_zero_rate_curvature() {
    use ql_ad::Jet1;
    type D = Dual2<1>;
    let c = D::from_value;
    for (tau, ratio) in [(1e-4, 32.), (1e-4, 746.), (1e-120, 685.), (1e-300, 1500.)] {
        let nss = NelsonSiegelSvensson {
            reference_date: Date::EPOCH,
            beta0: c(0.),
            beta1: c(0.),
            beta2: c(1.),
            beta3: c(0.),
            tau1: D::variable(tau, 0),
            tau2: c(1.),
        };
        let fitted = FittedBondDiscountCurve::from_parameters(
            nss.reference_date,
            DayCounter::Act365Fixed,
            nss.reference_date.add_days(365),
            NelsonSiegelBondFit::new(),
            vec![c(0.), c(0.), c(1.), nss.tau1],
        )
        .unwrap();
        let t = ratio * tau;
        let x = t / tau;
        // Differentiate x exp(-x) and its time average at fixed t.
        // Compute each expected derivative independently in log space.
        let log_f = x.ln() - x;
        let log_delta = log_f + (x - 1.).ln() - tau.ln();
        let gamma = (log_f + (x * x - 4. * x + 2.).ln() - 2. * tau.ln()).exp();
        let close = |v: f64, expected: f64| {
            assert!((v - expected).abs() <= expected.abs() * 1e-12 + f64::from_bits(1));
        };
        for fwd in [nss.forward_rate(c(t)), fitted.instantaneous_forward(t)] {
            close(fwd.val, log_f.exp());
            close(fwd.d1[0], log_delta.exp());
            close(fwd.d2[0][0], gamma);
        }
        for zero in [nss.zero_rate(c(t)), fitted.zero_rate(t)] {
            close(zero.d2[0][0], -(log_delta - tau.ln()).exp());
        }
        let nested = NelsonSiegelSvensson {
            reference_date: nss.reference_date,
            beta0: Jet1::zero(),
            beta1: Jet1::zero(),
            beta2: Jet1::one(),
            beta3: Jet1::zero(),
            tau1: Jet1::<D>::variable(nss.tau1),
            tau2: Jet1::one(),
        };
        let third = log_f + (x.powi(3) - 9. * x * x + 18. * x - 6.).ln() - 3. * tau.ln();
        close(
            nested.forward_rate(Jet1::from_f64(t)).dv.d2[0][0],
            third.exp(),
        );
    }
}

#[test]
fn nss_uses_curve_time_and_signed_duration_is_cash_scale_invariant() {
    type D = Dual2<1>;
    let c = D::from_value;
    let nss = NelsonSiegelSvensson {
        reference_date: Date(0),
        beta0: D::variable(0.03, 0),
        beta1: c(-0.04),
        beta2: c(0.02),
        beta3: c(0.),
        tau1: c(5.),
        tau2: c(1.5),
    };
    let dc = DayCounter::Act360IncludeLast;
    let fwd = |date| YieldTermStructure::forward_rate(&nss, Date(0), date, dc.clone());
    assert_eq!(fwd(Date(0)).val, nss.forward_rate(c(0.)).val);
    let tau = 2. / 360.;
    let expected = (1. / nss.discount_factor(c(tau)).val - 1.) / tau;
    assert!((fwd(Date(1)).val - expected).abs() < 2e-14);

    for cash in [1., -1., 1e-200, 1e200] {
        let spec = TuckmanKeyRateDurationSpec {
            nss_curve: nss,
            cashflow_times: vec![c(5.)],
            cashflow_amounts: vec![c(cash)],
            key_rate_tenors: [1., 2., 5., 10.].map(c).to_vec(),
            pca_decay_lambda: c(0.25),
            benchmark_hedge_tenors: [2., 5., 10.].map(c),
        };
        let report = analyze_tuckman_key_rate_durations_and_pca_hedge(&spec);
        let p = report.dirty_price;
        assert!((report.effective_duration.val + p.d1[0] / p.val).abs() < 2e-14);
        assert!((report.effective_convexity.val - p.d2[0][0] / p.val).abs() < 2e-14);
        assert!((report.key_rate_durations[2].val - 5.).abs() < 1e-14);
        assert!(report.effective_duration.d1[0].abs() < 2e-13);
        assert!(report.hedged_pca_residual_l2.val / cash.abs() < 1e-16);
    }
    for cash in [f64::from_bits(1), -f64::from_bits(1)] {
        let spec = TuckmanKeyRateDurationSpec {
            nss_curve: nss,
            cashflow_times: vec![c(0.25)],
            cashflow_amounts: vec![c(cash)],
            key_rate_tenors: [0.25, 1., 2., 5., 10.].map(c).to_vec(),
            pca_decay_lambda: c(0.25),
            benchmark_hedge_tenors: [2., 5., 10.].map(c),
        };
        let report = analyze_tuckman_key_rate_durations_and_pca_hedge(&spec);
        assert_eq!(report.dirty_price.val, cash);
        assert_eq!(report.effective_duration.val, 0.25);
        assert_eq!(report.effective_convexity.val, 0.0625);
        assert_eq!(report.key_rate_durations[0].val, 0.25);
    }
}

fn bond() -> CallableFixedRateBond<f64> {
    CallableFixedRateBond {
        face_amount: 100.0,
        coupon_rate: 0.05,
        coupon_times: (1..=5).map(|x| x as f64).collect(),
        maturity: 5.0,
        schedule: vec![BondCallability {
            exercise_time: 3.0,
            clean_strike: 100.0,
            is_call: true,
        }],
    }
}

#[test]
fn short_rolldown_uses_actual_horizon_and_signed_curve_and_convexity() {
    let h = 1. / 365.;
    let spec = TuckmanRolldownHorizonReturnSpec {
        initial_maturity_years_t: 0.1,
        holding_horizon_years_dt: h,
        current_bond_yield_y_t: -0.03,
        rolled_maturity_yield_y_t_minus_dt: -0.0301,
        short_financing_rate_r_dt: 0.,
        annual_coupon_rate_c: 0.,
        modified_duration_at_horizon_d_mod: 0.09,
        convexity_at_horizon_conv: -0.5,
        expected_parallel_shift_bps: 0.,
    };
    let p = evaluate_tuckman_par_spot_forward_rolldown_horizon_return(&spec);
    let carry = (-0.03_f64 * h).exp_m1();
    assert!((p.implied_forward_rate_f_dt_t + 0.003 / (0.1 - h)).abs() < 1e-14);
    assert!((p.annualized_rolldown_yield_pickup_bps - 1. / h).abs() < 1e-11);
    assert!((p.convexity_return_pickup_pct + 2.5e-7).abs() < 1e-18);
    assert!((p.horizon_expected_excess_return_pct / 100. - (carry + 9e-6 - 2.5e-9)).abs() < 1e-14);
    let p = evaluate_tuckman_par_spot_forward_rolldown_horizon_return(
        &TuckmanRolldownHorizonReturnSpec {
            annual_coupon_rate_c: 0.06,
            current_bond_yield_y_t: 0.,
            rolled_maturity_yield_y_t_minus_dt: 0.,
            ..spec
        },
    );
    assert_eq!(p.horizon_expected_excess_return_pct, 0.);
}

#[test]
fn coupled_credit_proxy_compares_discounted_parity_and_floor_on_same_date() {
    let c =
        evaluate_ayache_forsyth_vetzal_default_coupled_cb(&AyacheForsythVetzalConvertibleSpec {
            spot_price: 90.,
            bond_par: 100.,
            coupon_rate: 0.,
            conversion_ratio: 1.,
            maturity_years: 5.,
            risk_free_rate: 0.04,
            dividend_yield: 0.,
            equity_volatility: 0.,
            hazard_rate: 0.,
            bond_recovery_rate: 0.4,
            equity_default_jump_loss_eta: 0.5,
        });
    assert!((c.tf_convertible_fair_value - 90.).abs() < 1e-12);
    assert_eq!(c.tf_convertible_fair_value, c.afv_convertible_fair_value);
}

#[test]
fn sarkar_refunding_is_a_first_passage_probability() {
    let claim = |coupon, h| {
        evaluate_sarkar_callable_bond_refunding_probability(&SarkarCallableRefundingSpec {
            spot_short_rate: 0.03,
            coupon_rate: coupon,
            call_price: 1.,
            refunding_cost_rate: 0.,
            corporate_tax_rate: 0.2,
            rate_drift: 0.125,
            rate_volatility: 0.5,
            bond_maturity: 5.,
            refunding_horizon: h,
        })
    };
    assert_eq!(claim(0.20, 1.).cumulative_call_probability, 1.);
    assert_eq!(claim(0.05, 1e-10).cumulative_call_probability, 0.);
    let p = claim(0.05, 2.);
    // The drift of log rates is zero, so the reflection principle doubles the lower tail.
    let z = (p.critical_refunding_rate_threshold / 0.03).ln() / (0.5 * 2_f64.sqrt());
    assert!((p.cumulative_call_probability - 2. * ql_math::norm_cdf(z)).abs() < 1e-13);
}

#[test]
fn callable_zero_and_sinking_fund_respect_retired_principal() {
    for v in [1e-100, 1., 1e100] {
        let p = evaluate_narayanan_lim_zero_coupon_call_provision(&NarayananLimZeroCallableSpec {
            firm_asset_value: v,
            bond_face_value: v * 1e20,
            call_redemption_price: v * 1e10,
            asset_volatility: 0.2,
            risk_free_rate: 0.03,
            rate_volatility: 0.01,
            agency_growth_benefit: 0.,
            call_horizon_years: 0.01,
            maturity_years: 0.05,
        });
        assert!((p.noncallable_zero_bond_value / v - 1.).abs() < 1e-14);
        assert_eq!(p.callable_zero_bond_value, p.noncallable_zero_bond_value);
    }
    for alpha in [0., 0.005, 0.99, 1.] {
        let p = evaluate_ho_singer_sinking_fund_delivery_option(&HoSingerSinkingFundSpec {
            straight_bond_market_price: 100.,
            sinking_fund_call_price: 95.,
            sinking_fund_retirement_fraction: alpha,
            open_market_accumulation_premium: 0.02,
            bond_price_volatility: 0.,
            risk_free_rate: 0.,
            delivery_horizon_years: 0.01,
        });
        assert!((p.issuer_delivery_option_value - 7. * alpha).abs() < 1e-13);
        assert!((p.expected_sinking_retirement_cost - 95. * alpha).abs() < 1e-13);
        assert!((p.sinking_fund_bond_value - (100. - 5. * alpha)).abs() < 1e-13);
    }
}

#[test]
fn refinancing_cost_cap_bounds_debt_even_with_repeated_calls() {
    let claim = |unit, cost, vol| {
        evaluate_dunn_spatt_callable_refinancing_cost_cap(&DunnSpattRefinancingCapSpec {
            straight_bond_value: 120. * unit,
            contractual_call_price: 100. * unit,
            refinancing_cost_ratio: cost,
            bond_volatility: vol,
            risk_free_rate: 0.,
            call_horizon_years: 1.,
        })
    };
    for unit in [1e-100, 1., 1e100] {
        let p = claim(unit, 0.05, 0.01);
        assert!(p.callable_debt_value <= p.effective_refinancing_cap_price);
        assert!(p.repeated_refinancing_call_value <= p.one_time_call_option_value);
        assert!(
            (p.callable_debt_value / unit + p.repeated_refinancing_call_value / unit - 120.).abs()
                < 1e-12
        );
        let q = claim(unit, 0., 0.);
        assert!((q.callable_debt_value / unit - 100.).abs() < 1e-12);
        assert_eq!(
            q.repeated_refinancing_call_value,
            q.one_time_call_option_value
        );
    }
}

#[test]
fn callable_puttable_option_channels_scale_without_squaring_cash() {
    let claim = |unit, vol| {
        evaluate_jordan_jorgensen_kuipers_callable_puttable_bond(&JordanJorgensenKuipersBondSpec {
            straight_bond_value: 100. * unit,
            call_strike_price: 110. * unit,
            put_strike_price: 90. * unit,
            bond_price_volatility: vol,
            risk_free_rate: 0.,
            option_horizon_years: 1.,
        })
    };
    let base = claim(1., 0.3);
    for unit in [1e-200, 1., 1e200] {
        let p = claim(unit, 0.3);
        assert!(
            (p.call_put_interaction_value / unit - base.call_put_interaction_value).abs() < 1e-11
        );
        assert!(
            (p.callable_puttable_bond_value / unit - base.callable_puttable_bond_value).abs()
                < 1e-11
        );
        let q = claim(unit, 0.);
        assert_eq!(
            (
                q.standalone_call_value,
                q.standalone_put_value,
                q.call_put_interaction_value
            ),
            (0., 0., 0.)
        );
    }
}

#[test]
fn collared_frn_separates_reset_dates_payment_dates_and_accruals() {
    let claim = |unit, r, qm, dm, tau, vol, lower, upper| {
        evaluate_fabozzi_collared_frn_discount_margin(&FabozziCollaredFrnDiscountMarginSpec {
            par_face: unit,
            index_rate_r: r,
            quoted_margin_qm: qm,
            discount_margin_dm: dm,
            cap_strike: upper,
            floor_strike: lower,
            rate_normal_vol_sigma: vol,
            time_to_next_reset_tau1: tau,
        })
    };
    for unit in [1e-20, 100., 1e20] {
        let p = claim(unit, -0.01, 0., 0., 1., 0., -0.01, -0.01);
        assert!((p.straight_frn_price / unit - 1.).abs() < 1e-14);
        assert_eq!((p.embedded_cap_pv, p.embedded_floor_pv), (0., 0.));
        let p = claim(unit, 0., 0.04, 0., 0.25, 0., 0.02, 0.02);
        assert!((p.collared_frn_price / unit - 1.065).abs() < 1e-14);
        assert!((p.option_adjusted_discount_margin_oadm + 0.02).abs() < 1e-14);
        let p = claim(unit, 0., 0., 0., 0.25, 0.02, 0., 0.);
        // Stub is fixed. The remaining annual resets occur in 0.25, 1.25, 2.25 years.
        let expected = 0.02 * (0.5 + 1.25_f64.sqrt() + 1.5) / std::f64::consts::TAU.sqrt();
        assert!((p.embedded_cap_pv / unit - expected).abs() < 1e-14);
        assert_eq!(p.embedded_cap_pv, p.embedded_floor_pv);
    }
}

#[test]
fn collared_frn_reports_signed_parallel_and_margin_duration() {
    type D = Dual<2>;
    let c = D::from_value;
    let quote =
        evaluate_fabozzi_collared_frn_discount_margin(&FabozziCollaredFrnDiscountMarginSpec {
            par_face: c(100.),
            index_rate_r: D::variable(0.03, 0),
            quoted_margin_qm: c(0.01),
            discount_margin_dm: D::variable(0.02, 1),
            cap_strike: c(0.08),
            floor_strike: c(0.02),
            rate_normal_vol_sigma: c(0.015),
            time_to_next_reset_tau1: c(0.25),
        });
    let pv = quote.straight_frn_price;
    assert!((quote.interest_rate_duration.val + pv.d[0] / pv.val).abs() < 1e-13);
    assert!((quote.spread_duration_dm.val + pv.d[1] / pv.val).abs() < 1e-13);
}

#[test]
fn three_step_bond_applies_annual_drift_at_the_elapsed_time() {
    for term in [0.75, 3., 6.] {
        let p =
            evaluate_fabozzi_callable_putable_oas_and_convexity(&FabozziCallablePutableOasSpec {
                initial_short_rate: 0.03,
                rate_drift_per_year: 0.04,
                short_rate_vol: 0.,
                oas_spread: 0.01,
                coupon_rate: 0.,
                call_strike_price: 200.,
                put_strike_price: 0.,
                maturity_years: term,
                yield_shift_dy: 0.001,
            });
        let expected = 100. * (-0.04_f64 * term - 0.04 * term * term / 3.).exp();
        assert!((p.straight_bond_fair_value - expected).abs() < 1e-12);
    }
}

#[test]
fn bdt_duration_and_clean_value_rescale_with_the_whole_contract() {
    let claim = |unit| {
        evaluate_black_derman_toy_lognormal_short_rate_callable_bond(
            &BlackDermanToyCallableBondSpec {
                par_value: unit,
                coupon_rate_c: 0.,
                initial_short_rate_r0: 0.,
                term_slope_s: 0.,
                short_rate_log_vol_sigma: 0.,
                option_adjusted_spread_oas: 0.,
                call_price_k: 1.5 * unit,
                maturity_years_t: 2.,
            },
        )
    };
    let base = claim(1.);
    for unit in [1e-200, 1., 1e200] {
        let price = claim(unit);
        assert_eq!(price.straight_bond_price, unit);
        assert!(
            (price.bdt_callable_bond_price / unit - base.bdt_callable_bond_price).abs() < 1e-13
        );
        assert!(
            (price.effective_callable_duration - base.effective_callable_duration).abs() < 1e-10
        );
    }
}

#[test]
fn bdt_zero_par_positive_call_strike_preserves_option_free_ad_limit() {
    use ql_ad::{TapeScope, TapeVar};

    fn make_spec<T: Real>(par: T, r0: T, call_k: T) -> BlackDermanToyCallableBondSpec<T> {
        BlackDermanToyCallableBondSpec {
            par_value: par,
            coupon_rate_c: T::from_f64(0.05),
            initial_short_rate_r0: r0,
            term_slope_s: T::from_f64(0.004),
            short_rate_log_vol_sigma: T::from_f64(0.15),
            option_adjusted_spread_oas: T::from_f64(0.01),
            call_price_k: call_k,
            maturity_years_t: T::from_f64(4.0),
        }
    }

    let r0 = 0.04;
    let call_k = 102.0;
    let ad = evaluate_black_derman_toy_lognormal_short_rate_callable_bond(&make_spec(
        Dual2::<2>::variable(0.0, 0),
        Dual2::<2>::variable(r0, 1),
        Dual2::<2>::from_value(call_k),
    ));

    // Compare against the exact small-par limit where K / par -> +inf (option-free).
    let eps_par = 1e-8;
    let small = evaluate_black_derman_toy_lognormal_short_rate_callable_bond(&make_spec(
        Dual2::<2>::variable(eps_par, 0),
        Dual2::<2>::variable(r0, 1),
        Dual2::<2>::from_value(call_k),
    ));
    let unit_plain =
        evaluate_black_derman_toy_lognormal_short_rate_callable_bond(&make_spec(1.0, r0, 1e12));

    for v in [
        ad.straight_bond_price,
        ad.bdt_callable_bond_price,
        ad.embedded_call_option_value,
        ad.effective_callable_duration,
    ] {
        assert!(v.all_lanes_finite(), "non-finite AD lane: {v:?}");
    }
    assert_eq!(ad.straight_bond_price.val, 0.0);
    assert_eq!(ad.bdt_callable_bond_price.val, 0.0);
    assert_eq!(ad.embedded_call_option_value.val, 0.0);
    assert_eq!(ad.embedded_call_option_value.d1, [0.0, 0.0]);
    assert_eq!(ad.embedded_call_option_value.d2, [[0.0; 2]; 2]);

    assert!((ad.straight_bond_price.d1[0] - unit_plain.straight_bond_price).abs() < 1e-13);
    assert!((ad.bdt_callable_bond_price.d1[0] - unit_plain.straight_bond_price).abs() < 1e-13);
    assert!(
        (ad.bdt_callable_bond_price.d2[0][1] - small.straight_bond_price.d2[0][1]).abs() < 1e-12
    );
    assert!(
        (ad.effective_callable_duration.val - unit_plain.effective_callable_duration).abs() < 1e-12
    );
    assert!(
        (ad.effective_callable_duration.d1[1] - small.effective_callable_duration.d1[1]).abs()
            < 1e-10
    );

    // Reverse-mode TapeVar check: no division by zero on the tape.
    let guard = TapeScope::guard_with_hessian();
    let par_tv = TapeScope::with_active(|t| t.input(0.0));
    let r0_tv = TapeScope::with_active(|t| t.input(r0));
    let tv = evaluate_black_derman_toy_lognormal_short_rate_callable_bond(&make_spec(
        par_tv,
        r0_tv,
        TapeVar::from_f64(call_k),
    ));
    let tape = guard.stop().unwrap();
    let (val, grad, hess) =
        tape.value_grad_and_hessian(&tv.bdt_callable_bond_price, &[par_tv, r0_tv]);
    assert_eq!(val, 0.0);
    assert!((grad[0] - ad.bdt_callable_bond_price.d1[0]).abs() < 1e-13);
    assert_eq!(grad[1], 0.0);
    assert!((hess[0][1] - ad.bdt_callable_bond_price.d2[0][1]).abs() < 1e-12);
}

#[test]
fn quality_option_uses_forward_units_for_the_adjusted_futures_quote() {
    let q = evaluate_fabozzi_treasury_futures_ctd_and_switch_option(
        &FabozziTreasuryFuturesCtdSwitchSpec {
            bond_coupons: [0.06; 2],
            bond_maturities: [7.; 2],
            bond_clean_prices: [100.; 2],
            bond_modified_durations: [4., 8.],
            futures_price: 104.,
            delivery_horizon_years: 1.,
            repo_rate: 0.1,
            yield_volatility: 0.01,
        },
    );
    let switch = 4. / std::f64::consts::TAU.sqrt();
    assert!((q.quality_switch_option_value - switch / 1.1).abs() < 1e-14);
    assert!((q.switch_adjusted_theoretical_futures - (104. - switch)).abs() < 1e-13);
    assert_eq!(q.ctd_net_basis_bnoc, 0.);
}

#[test]
fn special_repo_floor_includes_foregone_interest_and_the_supplied_fails_charge() {
    let p = evaluate_tuckman_special_repo_fail_penalty_ctd(&TuckmanSpecialRepoFailPenaltyCtdSpec {
        general_collateral_rate_gc: 0.02,
        tmpg_fail_penalty_rate_p: 0.01,
        issue_short_demand_ratio_d: 10.,
        lendable_supply_elasticity_k: 5.,
        bond_clean_price: 99.,
        accrued_interest_at_spot: 1.,
        coupon_rate_annual: 0.,
        futures_invoice_price_at_delivery: 99.5,
        holding_period_year_frac_tau: 0.5,
    });
    assert_eq!(p.tmpg_fail_floor_rate, -0.01);
    assert!((p.equilibrium_special_repo_rate + 0.01).abs() < 1e-15);
    assert!((p.repo_specialness_spread_bps - 300.).abs() < 1e-12);
    assert!((p.financing_advantage_pv_per_100 - 1.5 / 1.01).abs() < 1e-14);
    assert!(p.net_basis_after_specialness.abs() < 1e-14);
    assert_eq!(p.implied_repo_rate_irr, -0.01);
}

#[test]
fn tied_deliverables_share_price_sensitivity() {
    let c = Dual::<1>::from_value;
    let q = evaluate_fabozzi_treasury_futures_ctd_and_switch_option(
        &FabozziTreasuryFuturesCtdSwitchSpec {
            bond_coupons: [c(0.06); 2],
            bond_maturities: [c(7.); 2],
            bond_clean_prices: [Dual::variable(100., 0), c(100.)],
            bond_modified_durations: [c(6.); 2],
            futures_price: c(100.),
            delivery_horizon_years: c(0.5),
            repo_rate: c(0.),
            yield_volatility: c(0.),
        },
    );
    assert_eq!(q.ctd_net_basis_bnoc.d[0], 0.5);
    assert_eq!(q.switch_adjusted_theoretical_futures.d[0], 0.5);
    assert_eq!(
        q.ctd_implied_repo_rate.d[0],
        q.implied_repo_rates[0].d[0] * 0.5
    );
}

#[test]
fn identical_deliverables_have_no_quality_option_or_artificial_basis() {
    for vol in [0., 0.1] {
        let q = evaluate_fabozzi_treasury_futures_ctd_and_switch_option(
            &FabozziTreasuryFuturesCtdSwitchSpec {
                bond_coupons: [0.06; 2],
                bond_maturities: [7.; 2],
                bond_clean_prices: [100.; 2],
                bond_modified_durations: [6.; 2],
                futures_price: 100.,
                delivery_horizon_years: 1e-18,
                repo_rate: 0.06,
                yield_volatility: vol,
            },
        );
        assert_eq!(q.quality_switch_option_value, 0.);
        assert_eq!(q.switch_adjusted_theoretical_futures, 100.);
        assert_eq!(q.ctd_net_basis_bnoc, 0.);
        assert!((q.ctd_implied_repo_rate - 0.06).abs() < 1e-15);
    }
}

#[test]
fn special_repo_respects_short_holding_period_and_zero_scarcity() {
    for tau in [1. / 365., 1e-18] {
        let p =
            evaluate_tuckman_special_repo_fail_penalty_ctd(&TuckmanSpecialRepoFailPenaltyCtdSpec {
                general_collateral_rate_gc: 0.02,
                tmpg_fail_penalty_rate_p: 0.03,
                issue_short_demand_ratio_d: 2.,
                lendable_supply_elasticity_k: 0.,
                bond_clean_price: 99.,
                accrued_interest_at_spot: 1.,
                coupon_rate_annual: 0.05,
                futures_invoice_price_at_delivery: 100.,
                holding_period_year_frac_tau: tau,
            });
        assert_eq!(p.fail_probability_index, 0.);
        assert_eq!(p.repo_specialness_spread_bps, 0.);
        assert!((p.implied_repo_rate_irr - 0.05).abs() < 1e-14);
        assert!((p.net_basis_after_specialness / tau + 3.).abs() < 1e-13);
    }
}

#[test]
fn coupled_credit_proxy_keeps_intrinsic_value_at_zero_volatility_or_expiry() {
    for term in [0., 1.] {
        let v = evaluate_ayache_forsyth_vetzal_default_coupled_cb(
            &AyacheForsythVetzalConvertibleSpec {
                spot_price: 100.,
                bond_par: 100.,
                coupon_rate: 0.,
                conversion_ratio: 1.,
                maturity_years: term,
                risk_free_rate: 0.,
                dividend_yield: 0.,
                equity_volatility: 0.,
                hazard_rate: 0.,
                bond_recovery_rate: 0.4,
                equity_default_jump_loss_eta: 1.,
            },
        );
        assert_eq!(v.tf_convertible_fair_value, 100.);
        assert_eq!(v.afv_convertible_fair_value, 100.);
        assert_eq!(v.tf_vs_afv_splitting_wedge, 0.);
    }
}

#[test]
fn municipal_call_respects_small_par_signed_yields_and_zero_volatility() {
    for (coupon, rate) in [(0.03, 0.03), (0., 0.), (0.03, -0.01), (0.001, 0.003)] {
        for par in [100., 1., 1e-120, 1e120] {
            let s = FabozziCallableMuniYtwRefundingSpec {
                tax_exempt_coupon_rate_c: coupon,
                muni_mmd_benchmark_yield_ym: rate,
                treasury_yield_y_ust: rate,
                statutory_marginal_tax_rate_tau: 0.,
                call_protection_years_tc: 0.25,
                final_maturity_years_t: 5.,
                call_price_par: par,
                muni_yield_volatility_sigma: 0.,
            };
            let out = evaluate_fabozzi_callable_muni_ytw_refunding(&s);
            let pv = |t: f64| {
                if rate == 0. {
                    1. + coupon * t
                } else {
                    (-rate * t).exp() - coupon * (-rate * t).exp_m1() / rate
                }
            };
            let called = pv(0.25) < pv(5.);
            assert!((out.option_free_muni_bond_price / par - pv(5.)).abs() < 1e-13);
            assert!((out.callable_muni_market_price / par - pv(0.25).min(pv(5.))).abs() < 1e-13);
            assert!(
                (out.embedded_refunding_call_value / par - (pv(5.) - pv(0.25)).max(0.)).abs()
                    < 1e-13
            );
            let yield_at_exercise = if called {
                out.yield_to_call_ytc
            } else {
                out.yield_to_maturity_ytm
            };
            assert!((yield_at_exercise - rate).abs() < 1e-13);
            assert_eq!(
                out.kalotay_refunding_efficiency,
                if coupon > rate { 1. } else { 0. }
            );
            if rate == 0. {
                assert!(out.muni_to_treasury_yield_ratio.is_nan());
                assert!(out.implied_breakeven_marginal_tax_rate.is_nan());
            }
        }
    }
}

#[test]
fn nested_municipal_yields_reprice_the_market_quote() {
    type J = ql_ad::Jet1<Dual2<1>>;
    let c = J::from_f64;
    let s = FabozziCallableMuniYtwRefundingSpec {
        tax_exempt_coupon_rate_c: c(0.045),
        muni_mmd_benchmark_yield_ym: c(0.031),
        treasury_yield_y_ust: c(0.04),
        statutory_marginal_tax_rate_tau: c(0.2),
        call_protection_years_tc: c(10.),
        final_maturity_years_t: c(30.),
        call_price_par: c(100.),
        muni_yield_volatility_sigma: J::variable(Dual2::variable(0.2, 0)),
    };
    let out = evaluate_fabozzi_callable_muni_ytw_refunding(&s);
    for (y, t) in [
        (out.yield_to_call_ytc, 10.),
        (out.yield_to_maturity_ytm, 30.),
    ] {
        let pv = ((-y * t).exp() - s.tax_exempt_coupon_rate_c * (-y * t).exp_m1() / y) * 100.;
        assert_dual2_jets_close(pv.dv, out.callable_muni_market_price.dv, [1e-10; 3], true);
    }
}

#[test]
fn municipal_yields_reprice_discount_and_premium_bonds_with_mixed_curvature() {
    let c = Dual2::<3>::from_value;
    for (coupon, rate, vol, tc, maturity) in
        [(0.01, 0.12, 0.15, 2., 45.), (0.045, 0.031, 0.2, 10., 30.)]
    {
        let s = FabozziCallableMuniYtwRefundingSpec {
            tax_exempt_coupon_rate_c: Dual2::variable(coupon, 0),
            muni_mmd_benchmark_yield_ym: Dual2::variable(rate, 1),
            treasury_yield_y_ust: c(rate / 0.8),
            statutory_marginal_tax_rate_tau: c(0.2),
            call_protection_years_tc: c(tc),
            final_maturity_years_t: c(maturity),
            call_price_par: c(100.),
            muni_yield_volatility_sigma: Dual2::variable(vol, 2),
        };
        let out = evaluate_fabozzi_callable_muni_ytw_refunding(&s);
        for (y, t) in [
            (out.yield_to_call_ytc, tc),
            (out.yield_to_maturity_ytm, maturity),
        ] {
            let pv = ((-y * t).exp() - s.tax_exempt_coupon_rate_c * (-y * t).exp_m1() / y) * 100.;
            assert_dual2_jets_close(
                pv,
                out.callable_muni_market_price,
                [1e-12, 1e-10, 1e-8],
                true,
            );
        }
    }
}

#[test]
fn refunding_option_value_excludes_negative_exercise_and_zero_volatility_time_value() {
    for coupon in [0.01, 0.08] {
        for par in [100., 1e-20] {
            let s = KalotayFabozziRefundingEfficiencySpec {
                notional_par_n: par,
                existing_coupon_rate_c_old: coupon,
                refunding_market_yield_y_ref: 0.06,
                call_strike_price_k_call: par,
                refunding_issuance_cost_c_iss: 0.,
                yield_volatility_sigma_y: 0.,
                deferral_option_horizon_t_c: 1.,
                remaining_maturity_years_t: 20.,
            };
            let out = evaluate_kalotay_fabozzi_callable_bond_refunding_efficiency(&s);
            let net = (coupon - 0.06) * (1. - (-1.2_f64).exp()) / 0.06;
            assert!((out.net_present_value_refunding_savings / par - net).abs() < 1e-13);
            assert_eq!(out.forfeited_waiting_option_time_value, 0.);
            assert!((out.total_embedded_refunding_call_value / par - net.max(0.)).abs() < 1e-13);
            assert_eq!(
                out.kalotay_refunding_efficiency_ratio,
                if net > 0. { 1. } else { 0. }
            );
        }
    }
}

#[test]
fn refunding_tree_retains_a_small_smoothed_call_and_exact_costless_efficiency() {
    for strike in [100., 1e9] {
        let s = KalotayWilliamsFabozziCallableSpec {
            initial_short_rate_r0: 0.04,
            short_rate_drift_mu: 0.,
            lognormal_short_rate_volatility_sigma: 0.,
            option_adjusted_spread_oas: 0.,
            coupon_rate_c: 0.05,
            call_strike_price_k: strike,
            refunding_transaction_cost: 0.,
            step_years_dt: 1.,
        };
        let out = evaluate_kalotay_williams_fabozzi_callable_bond_refunding_efficiency(&s);
        let d = 105. / 1.04 - strike;
        let expected = 0.5 * (d.max(0.) * 2. + 1e-6 / (d.hypot(1e-3) + d.abs())) / 1.04;
        assert!((out.embedded_call_option_value / expected - 1.).abs() < 1e-12);
        assert_eq!(out.refunding_efficiency_ratio, 1.);
    }
}

#[test]
fn make_whole_and_par_call_share_one_exercise_right() {
    let mut s = TuckmanMakeWholeCallableBondSpec {
        par_value_f: 100.,
        coupon_rate_c: 0.06,
        treasury_benchmark_yield_y: 0.03,
        issuer_credit_spread_s_corp: 0.01,
        make_whole_treasury_spread_s_mw: 0.03,
        credit_spread_volatility_sigma_s: 0.,
        treasury_yield_volatility_sigma_y: 0.,
        make_whole_horizon_t_mw: 1.,
        par_call_window_start_t_par: 4.5,
        maturity_years_t_mat: 5.,
    };
    for face in [100., 1e-20] {
        s.par_value_f = face;
        for coupon in [0.06, 0.01] {
            s.coupon_rate_c = coupon;
            let out = evaluate_tuckman_corporate_make_whole_and_par_call_bond(&s);
            // Both redemptions cost par. Choose the better single date or wait.
            let pv = |t: f64| 1. - (coupon - 0.04) * (-0.04 * t).exp_m1() / 0.04;
            let price = pv(1.).min(pv(4.5)).min(pv(5.));
            assert!((out.callable_corporate_bond_price / face - price).abs() < 1e-13);
            assert!(
                (out.embedded_make_whole_and_par_call_value / face - (pv(5.) - price)).abs()
                    < 1e-13
            );
        }
    }
}

fn make_whole_value<T: Real>(coupon: T, treasury: T, spread_vol: T, treasury_vol: T) -> T {
    let c = T::from_f64;
    evaluate_tuckman_corporate_make_whole_and_par_call_bond(&TuckmanMakeWholeCallableBondSpec {
        par_value_f: c(100.),
        coupon_rate_c: coupon,
        treasury_benchmark_yield_y: treasury,
        issuer_credit_spread_s_corp: c(0.01),
        make_whole_treasury_spread_s_mw: c(0.025),
        credit_spread_volatility_sigma_s: spread_vol,
        treasury_yield_volatility_sigma_y: treasury_vol,
        make_whole_horizon_t_mw: c(1.5),
        par_call_window_start_t_par: c(4.),
        maturity_years_t_mat: c(8.),
    })
    .embedded_make_whole_and_par_call_value
}

#[test]
fn make_whole_matches_direct_two_normal_exercise_integration_and_boundary_risk() {
    // Independent nested quadrature of max(wait, early bond - max(par, redemption)).
    for (coupon, treasury, sv, yv, value) in [
        (0.075, 0.025, 0.012, 0.009, 13.82942038688425),
        (0.055, 0.03, 0.01, 0., 8.677172484912154),
        (0.055, 0.03, 0., 0.01, 6.49978153965372),
        (0.055, 0.03, 0.01, 1e-7, 8.677152857465153),
        (0.055, 0.03, 1e-7, 0.01, 6.499781539785099),
    ] {
        let actual = make_whole_value(coupon, treasury, sv, yv);
        assert!((actual - value).abs() < 2e-10, "{actual} {value}");
    }
    for (sv, yv) in [(0.01, 0.), (0., 0.01), (0.012, 0.009)] {
        let c = Dual2::<2>::from_value;
        let actual = make_whole_value(
            Dual2::variable(0.057, 0),
            Dual2::variable(0.03, 1),
            c(sv),
            c(yv),
        );
        let at = |a, b| make_whole_value(0.057 + a, 0.03 + b, sv, yv);
        let h = 2e-6;
        let mixed = (at(h, h) - at(-h, h) - at(h, -h) + at(-h, -h)) / (4. * h * h);
        assert!(
            (actual.d2[0][1] - mixed).abs() < 0.005,
            "{actual:?} {mixed}"
        );
    }
}

#[test]
fn make_whole_curvature_survives_an_unresolved_residual_shock() {
    let c = Dual2::<1>::from_value;
    for (coupon, treasury_shock) in [(0.057, true), (0.057, false), (0.055, true)] {
        let value = |width| {
            let shock = Dual2::variable(width, 0);
            let (s, y) = if treasury_shock {
                (c(0.01), shock)
            } else {
                (shock, c(0.01))
            };
            make_whole_value(c(coupon), c(0.03), s, y)
        };
        let limit = value(0.);
        let tiny = value(1e-20);
        assert_dual2_jets_close(tiny, limit, [1e-13, 1e-12, 1e-10], true);
    }
}

#[test]
fn callable_zero_vol_and_oas() {
    let b = bond();
    let black = b.black_callable_bond_price(0.03, 0.0);
    let tree = b.tree_callable_bond_price(0.03, 0.0, 0.0, 200);
    assert!((black - tree).abs() < 1e-8);
    let market = b.tree_callable_bond_price(0.03, 0.0, 0.01, 200);
    let (oas, _, _) = b.solve_callable_bond_oas(market, 0.03, 0.0, 200);
    assert!((oas - 0.01).abs() < 1e-7, "{oas}");
}

#[test]
fn callable_clean_exercise_accrues_between_coupons() {
    let mut b = CallableFixedRateBond {
        face_amount: 100.0,
        coupon_rate: 0.1,
        coupon_times: vec![1.0],
        maturity: 1.0,
        schedule: vec![],
    };
    let straight = 110.0 * (-0.05_f64).exp();
    for dates in [
        vec![0.5],
        vec![0.0, 0.25, 0.5, 0.99, 1.0],
        (0..=200).map(|k| k as f64 / 200.0).collect(),
    ] {
        b.schedule = dates
            .into_iter()
            .map(|exercise_time| BondCallability {
                exercise_time,
                clean_strike: 105.0,
                is_call: true,
            })
            .collect();
        for vol in [0.0, 1e-4] {
            let price = b.tree_callable_bond_price(0.05, vol, 0.0, 200);
            assert!((price - straight).abs() < 1e-9, "vol={vol}: {price}");
        }
    }
    // Annual mid-period accrual is 5; on a semiannual coupon date the same
    // 5 is paid after clean exercise, not forfeited or counted twice.
    for (coupon_times, exercise_time, accrued_or_due, paid_coupon) in [
        (vec![1.0], 0.0, 0.0, 0.0),
        (vec![1.0], 0.5, 5.0, 0.0),
        (vec![1.0], 0.99, 9.9, 0.0),
        (vec![0.5, 1.0], 0.5, 5.0, 0.0),
        (vec![0.5, 1.0], 0.51, 0.1, 5.0),
        (vec![0.5, 1.0], 0.99, 4.9, 5.0),
        // Two coupons round to the same payment date at t=0.5.
        (vec![0.499, 0.5, 1.0], 0.25, 2.5, 0.0),
        (vec![0.499, 0.5, 1.0], 0.5, 5.0, 0.0),
    ] {
        b.coupon_times = coupon_times;
        for (is_call, clean_strike, rate) in [(true, 95.0, 0.05), (false, 102.0, 0.1)] {
            b.schedule = vec![BondCallability {
                exercise_time,
                clean_strike,
                is_call,
            }];
            let expected = (clean_strike + accrued_or_due) * (-rate * exercise_time).exp()
                + paid_coupon * (-rate * 0.5).exp();
            for vol in [0.0, 1e-4] {
                let price = b.tree_callable_bond_price(rate, vol, 0.0, 200);
                assert!(
                    (price - expected).abs() < 1e-9,
                    "{b:?}: {price} != {expected}"
                );
            }
        }
    }
}

#[test]
fn callable_tree_fits_flat_curve_at_every_cashflow_step() {
    let mut b = bond();
    b.schedule.clear();
    b.coupon_times.clear();
    let expected = 100.0 * (-0.03_f64 * 5.0).exp();
    assert!((b.straight_bond_npv(0.03) - expected).abs() < 1e-13);
    for steps in [1, 20, 200] {
        for vol in [0.0, 0.02, 0.1] {
            let price = b.tree_callable_bond_price(0.03, vol, 0.0, steps);
            assert!((price - expected).abs() < 1e-12, "{steps} {vol}: {price}");
        }
    }
    // Each coupon separately probes an interior state-price sum in the same tree.
    for rate in [-0.01, 0.03] {
        for step in 1..=20 {
            b.coupon_times = vec![step as f64 / 4.0];
            let expected = b.straight_bond_npv(rate + 0.007);
            let price = b.tree_callable_bond_price(rate, 0.02, 0.007, 20);
            assert!(
                (price - expected).abs() < 1e-12,
                "{step}: {price} {expected}"
            );
        }
    }
}

#[test]
fn callable_principal_maturity_and_terminal_coupon_accumulation() {
    let mut b = bond();
    b.schedule.clear();
    b.coupon_times = vec![1.0, 3.0];
    let expected = 5.0 * (-0.03_f64).exp() + 10.0 * (-0.09_f64).exp() + 100.0 * (-0.15_f64).exp();
    assert!((b.straight_bond_npv(0.03) - expected).abs() < 1e-12);
    assert!((b.tree_callable_bond_price(0.03, 0.02, 0.0, 20) - expected).abs() < 1e-12);
    b.schedule = vec![BondCallability {
        exercise_time: 4.0,
        clean_strike: 90.0,
        is_call: true,
    }];
    // After the last coupon, the forward underlying still contains redemption.
    for coupon_times in [vec![], vec![1.0, 3.0]] {
        b.coupon_times = coupon_times;
        let expected =
            b.straight_bond_npv(0.03) - 100.0 * (-0.15_f64).exp() + 90.0 * (-0.12_f64).exp();
        assert!((b.black_callable_bond_price(0.03, 0.0) - expected).abs() < 1e-12);
        assert!((b.tree_callable_bond_price(0.03, 0.0, 0.0, 20) - expected).abs() < 1e-12);
    }
    b.schedule.clear();
    b.coupon_times = vec![1.0, 4.8, 4.9, 5.0];
    let expected = 5.0 * (-0.03_f64).exp() + 120.0 * (-0.15_f64).exp();
    assert!((b.tree_callable_bond_price(0.03, 0.02, 0.0, 5) - expected).abs() < 1e-12);
}

#[test]
fn callable_curve_fit_retains_rate_oas_and_volatility_tangents() {
    type D = Dual<3>;
    let b = CallableFixedRateBond {
        face_amount: D::from_value(100.0),
        coupon_rate: D::zero(),
        coupon_times: vec![],
        maturity: D::from_value(5.0),
        schedule: vec![],
    };
    let price = b.tree_callable_bond_price(
        D::variable(0.03, 0),
        D::variable(0.02, 1),
        D::variable(0.007, 2),
        100,
    );
    let expected = 100.0 * (-0.037_f64 * 5.0).exp();
    assert!((price.val - expected).abs() < 1e-12);
    assert!((price.d[0] + 5.0 * expected).abs() < 1e-10);
    assert!(price.d[1].abs() < 1e-10);
    assert!((price.d[2] + 5.0 * expected).abs() < 1e-10);
}

#[test]
fn convertible_limits_and_dual_greeks() {
    let spec = ConvertibleBondSpec {
        spot: 103.0,
        conversion_ratio: 0.0,
        face_value: 100.0,
        coupon_rate: 0.04,
        coupon_times: (1..=3).map(|x| x as f64).collect(),
        maturity: 3.0,
        rate: 0.03,
        div_yield: 0.0,
        credit_spread: 0.02,
        vol: 0.2,
        call_price: None,
        put_price: None,
    };
    let (value, floor) = price_convertible_bond_tf(&spec, 120);
    assert!((value - floor).abs() < 1e-10);
    let mut conv = spec.clone();
    conv.conversion_ratio = 1.0;
    let (value, floor) = price_convertible_bond_tf(&conv, 120);
    assert!(value + 1e-10 >= floor);
    assert!(value + 1e-10 >= conv.spot * conv.conversion_ratio);
    let (ad_value, greeks) = convertible_bond_greeks_dual4(&conv, 120);
    assert!((ad_value - value).abs() < 1e-10);
    let h = 1e-5;
    let mut up = conv.clone();
    let mut dn = conv.clone();
    up.spot += h;
    dn.spot -= h;
    let fd =
        (price_convertible_bond_tf(&up, 120).0 - price_convertible_bond_tf(&dn, 120).0) / (2.0 * h);
    assert!((greeks[0] - fd).abs() < 1e-5);
    let _ = Dual::<4>::from_f64(greeks[0]);
}

fn step_up_spec() -> StepUpConvertibleBondSpec<f64> {
    StepUpConvertibleBondSpec {
        spot: 95.0,
        conversion_ratio: 1.0,
        face_value: 100.0,
        coupon_rates: vec![0.02, 0.025, 0.03],
        coupon_times: vec![1.0, 2.0, 3.0],
        maturity_redemption_pct: 100.0,
        maturity: 3.0,
        rate: 0.03,
        div_yield: 0.0,
        credit_spread: 0.02,
        recovery_rate: 0.4,
        vol: 0.22,
        call_price: None,
        soft_call_trigger_spot: None,
        put_price: None,
        put_trigger_spot: None,
        reset_trigger_spot: None,
        reset_floor_conversion_price: None,
        dilution_ratio: 0.0,
        use_goldman_sachs_discounting: true,
    }
}

#[test]
fn checked_step_up_reports_invalid_grids_and_matches_dual6() {
    let base = step_up_spec();
    assert_eq!(
        try_step_up_convertible_greeks_dual6(&base, 120).unwrap(),
        step_up_convertible_greeks_dual6(&base, 120)
    );
    for steps in [0, 4097] {
        assert!(matches!(
            try_step_up_convertible_greeks_dual6(&base, steps),
            Err(ConvertibleBondError::InvalidInput(_))
        ));
    }
    let mut legacy = base.clone();
    legacy.recovery_rate = 1.;
    let clamped = step_up_convertible_greeks_dual6(&legacy, 1);
    legacy.recovery_rate = 1.01;
    assert_eq!(step_up_convertible_greeks_dual6(&legacy, 0), clamped);
    assert_rejects_mutations(
        &base,
        &[
            |s| s.vol = 1e-8, // Carry requires more than the maximum number of steps.
            |s| s.coupon_times[0] = f64::NAN,
            |s| s.recovery_rate = 1.01,
            |s| s.dilution_ratio = 0.96,
            |s| s.reset_floor_conversion_price = Some(f64::NAN),
            |s| s.face_value = f64::MAX,
        ],
        |s| try_step_up_convertible_greeks_dual6(s, 1).is_err(),
    );
}

#[test]
fn crr_uses_last_admissible_grid_when_only_4096_steps_work() {
    let mut spec = step_up_spec();
    spec.maturity = 1.;
    spec.coupon_rates.clear();
    spec.coupon_times.clear();
    spec.vol = 0.001;
    spec.rate = spec.vol * 4095.5_f64.sqrt();
    spec.conversion_ratio = 0.;
    spec.credit_spread = 0.;
    // Strict CRR admissibility requires n > maturity * (carry / sigma)^2.
    let price = price_step_up_convertible_bond(&spec, 1).total_price;
    assert!((price - 100. * (-spec.rate).exp()).abs() < 1e-10);
    spec.rate = spec.vol * 64.;
    assert!(matches!(
        try_step_up_convertible_greeks_dual6(&spec, 1),
        Err(ConvertibleBondError::InvalidInput(_))
    ));
}

#[test]
fn step_up_at_redemption_has_no_time_value_or_rate_sensitivity() {
    let mut spec = step_up_spec();
    spec.maturity = 0.;
    spec.coupon_rates.clear();
    spec.coupon_times.clear();
    for (spot, value, debt) in [(80., 100., 100.), (110., 110., 0.)] {
        spec.spot = spot;
        let (v, greeks) = step_up_convertible_greeks_dual6(&spec, 1);
        assert_eq!((v.total_price, v.bond_floor), (value, debt));
        assert_eq!(greeks[1..4], [0.; 3]);
    }
}

#[test]
fn solvent_step_up_redemption_is_independent_of_default_recovery() {
    for maturity in [0., 1.] {
        for use_goldman_sachs_discounting in [true, false] {
            let s = StepUpConvertibleBondSpec {
                spot: 1.,
                maturity_redemption_pct: 80.,
                coupon_rates: vec![],
                coupon_times: vec![],
                credit_spread: 0.,
                recovery_rate: 1.,
                rate: 0.,
                vol: 0.,
                maturity,
                use_goldman_sachs_discounting,
                ..step_up_spec()
            };
            let (v, g) = try_step_up_convertible_greeks_dual6(&s, 1).unwrap();
            assert_eq!((v.total_price, v.bond_floor), (80., 80.));
            assert_eq!(g[2], -80. * maturity);
        }
    }
}

#[test]
fn earned_step_up_coupons_survive_forced_conversion_and_narrow_terminal_splits() {
    for use_goldman_sachs_discounting in [true, false] {
        let s = StepUpConvertibleBondSpec {
            spot: 95.,
            maturity: 2.,
            vol: 0.,
            rate: -0.05,
            div_yield: -0.1,
            credit_spread: 0.,
            coupon_times: vec![1., 2.],
            coupon_rates: vec![0.1, 0.1],
            call_price: Some(80.),
            soft_call_trigger_spot: Some(99.),
            use_goldman_sachs_discounting,
            ..step_up_spec()
        };
        let (p, g) = try_step_up_convertible_greeks_dual6_with_policy(
            &s,
            2,
            StepUpExercisePolicy {
                coupon_before_conversion: true,
                ..Default::default()
            },
        )
        .unwrap();
        // The soft call is first active at t=1. The second coupon is forfeited.
        let coupon = 10. * 0.05_f64.exp();
        assert!((p.total_price - 95. * 0.1_f64.exp() - coupon).abs() < 1e-11);
        assert!((p.bond_floor - coupon).abs() < 1e-12);
        assert_eq!(p.conversion_probability, 1.);
        assert!((g[0] - 0.1_f64.exp()).abs() < 1e-12);
        for vol in [1e-20, 1e-10, 0.1] {
            let mut s = StepUpConvertibleBondSpec {
                spot: 100.,
                maturity: 1.,
                vol,
                rate: 0.,
                credit_spread: 0.,
                coupon_times: vec![],
                coupon_rates: vec![],
                use_goldman_sachs_discounting,
                ..step_up_spec()
            };
            let (base, mut g0) = try_step_up_convertible_greeks_dual6(&s, 1).unwrap();
            s.coupon_times.push(1.);
            s.coupon_rates.push(0.1);
            let (v, g) = try_step_up_convertible_greeks_dual6_with_policy(
                &s,
                1,
                StepUpExercisePolicy {
                    coupon_before_conversion: true,
                    ..Default::default()
                },
            )
            .unwrap();
            assert!((v.total_price - base.total_price - 10.).abs() < 1e-12);
            assert!((v.bond_floor - base.bond_floor - 10.).abs() < 1e-12);
            assert_eq!(v.conversion_probability, base.conversion_probability);
            g0[2] -= 10.;
            let weight = if use_goldman_sachs_discounting {
                1. - base.conversion_probability
            } else {
                1.
            };
            g0[3] -= 10. * (1. - s.recovery_rate) * weight;
            for (lane, reference) in g.into_iter().zip(g0) {
                assert!((lane - reference).abs() < 1e-12, "{lane} vs {reference}");
            }
        }
    }
}

#[test]
fn step_up_reset_respects_the_contractual_floor_in_any_share_unit() {
    for scale in [1., 1e-16, 1e-100, 1e-300] {
        let step = StepUpConvertibleBondSpec {
            spot: 10. * scale,
            conversion_ratio: 1. / scale,
            reset_trigger_spot: Some(50. * scale),
            reset_floor_conversion_price: Some(9. * scale),
            maturity: 1.,
            rate: 0.,
            credit_spread: 0.,
            maturity_redemption_pct: 80.,
            coupon_times: vec![],
            coupon_rates: vec![],
            ..step_up_spec()
        };
        let (price, g) = try_step_up_convertible_greeks_dual6(&step, 1).unwrap();
        assert_eq!((price.parity, price.total_price), (100., 100.));
        assert_eq!((g[0], g[5]), (0., -100.));
    }
}

#[test]
fn step_up_convertible_dilution_reset_and_dual6_greeks() {
    let base = step_up_spec();
    let regular = price_step_up_convertible_bond(&base, 120);
    let richer = price_step_up_convertible_bond(
        &StepUpConvertibleBondSpec {
            maturity_redemption_pct: 110.0,
            ..base.clone()
        },
        120,
    );
    assert!(richer.total_price > regular.total_price);
    assert!(richer.bond_floor > regular.bond_floor);
    let diluted = price_step_up_convertible_bond(
        &StepUpConvertibleBondSpec {
            dilution_ratio: 0.15,
            ..base.clone()
        },
        120,
    );
    assert!(diluted.total_price < regular.total_price);
    let reset_spec = StepUpConvertibleBondSpec {
        maturity_redemption_pct: 90.0,
        conversion_ratio: 0.8,
        reset_trigger_spot: Some(85.0),
        reset_floor_conversion_price: Some(75.0),
        ..base.clone()
    };
    let no_reset = price_step_up_convertible_bond(
        &StepUpConvertibleBondSpec {
            maturity_redemption_pct: 90.0,
            conversion_ratio: 0.8,
            ..base.clone()
        },
        120,
    );
    let with_reset = price_step_up_convertible_bond(&reset_spec, 120);
    assert!(with_reset.total_price > no_reset.total_price);

    let (dual_value, greeks) = step_up_convertible_greeks_dual6(&base, 120);
    let greek_dual = Dual {
        val: dual_value.total_price,
        d: [greeks[0], greeks[1], greeks[2], greeks[3]],
    };
    assert_dual_lanes_match_fd(&[greek_dual], 1e-5, 1e-5, false, |index, shift| {
        let mut spec = base.clone();
        match index {
            0 => spec.spot += shift,
            1 => spec.vol += shift,
            2 => spec.rate += shift,
            3 => spec.credit_spread += shift,
            _ => unreachable!(),
        }
        [price_step_up_convertible_bond(&spec, 120).total_price]
    });
    assert!((dual_value.total_price - regular.total_price).abs() < 1e-10);
}

#[test]
fn cpi_bond_seasonality_tracks_the_curve_base_month() {
    let base = Date::from_ymd(2025, 6, 1).unwrap();
    let mut factors = [1.; 12];
    factors[5] = 1.05;
    factors[11] = 1. / factors[5];
    let seasonality = ql_inflation::MultiplicativeSeasonality::new(factors).unwrap();
    let inflation = ZeroInflationCurve::new(base, 100., vec![1.], vec![0.], Some(seasonality));
    let nominal = FlatForwardCurve::new(base, 0.);
    for (years, target) in [(0., 1.), (1., 1.), (21.5, factors[11] / factors[5])] {
        let bond = CpiBondSpec {
            face_amount: 100.,
            base_cpi: 100.,
            real_coupon_rate: 0.,
            payment_times: vec![years],
            accrual_fractions: vec![years],
            deflation_floor: false,
        };
        let price = price_cpi_bond(&bond, &nominal, &inflation);
        assert!((price - 100. * target).abs() < 1e-12, "{years}: {price}");
    }
}

#[test]
fn cpi_bond_and_breakeven_are_invariant_to_face_and_index_units() {
    let base = Date::from_ymd(2025, 6, 1).unwrap();
    let nominal = FlatForwardCurve::new(base, Dual::<1>::from_value(0.));
    let pi = Dual::variable(0.03, 0);
    for (face, cpi, years) in [(100., 1e-13, 1.), (1e-16, 100., 1.), (1e-13, 100., 5.)] {
        let inflation = ZeroInflationCurve::new(base, cpi, vec![years], vec![pi], None);
        for rate in [0., 0.02] {
            let bond = CpiBondSpec {
                face_amount: Dual::from_value(face),
                base_cpi: Dual::from_value(cpi),
                real_coupon_rate: Dual::from_value(rate),
                payment_times: vec![years],
                accrual_fractions: vec![years],
                deflation_floor: false,
            };
            let price = price_cpi_bond(&bond, &nominal, &inflation);
            assert!((price.val / face - (1. + rate * years) * 1.03_f64.powf(years)).abs() < 1e-13);
            let recovered = breakeven_inflation_rate(&bond, price, &nominal);
            assert!((recovered.val - pi.val).abs() < 1e-13);
            assert!((recovered.d[0] - 1.).abs() < 1e-13);
        }
    }
}

#[test]
fn amortizing_cpi_and_agency_mbs_prepayment_oas() {
    let reference = Date::from_ymd(2024, 1, 2).unwrap();
    let periods = 5;
    let coupon = 0.05;
    let notionals = sinking_notionals(periods, coupon, 1, 100.0);
    let payment = notionals[0] * coupon + (notionals[0] - notionals[1]);
    for i in 0..periods {
        let debt_service = notionals[i] * coupon + (notionals[i] - notionals[i + 1]);
        assert!((debt_service - payment).abs() < 1e-12);
    }
    let times: Vec<f64> = (1..=periods).map(|i| i as f64).collect();
    let effective_rate = (1.0 + coupon).ln();
    let curve = DiscountCurve::new(
        reference,
        times.clone(),
        times.iter().map(|t| (-effective_rate * t).exp()).collect(),
    );
    let bond = AmortizingFixedRateBond {
        initial_notional: 100.0,
        coupon_rate: coupon,
        frequency: 1,
        payment_times: times,
    };
    assert!((price_amortizing_bond(&bond, &curve) - 100.0).abs() < 1e-10);

    let inflation =
        ZeroInflationCurve::new(reference, 100.0, vec![1.0, 5.0], vec![-0.03, -0.02], None);
    let cpi_spec = CpiBondSpec {
        face_amount: 100.0,
        base_cpi: 100.0,
        real_coupon_rate: 0.02,
        payment_times: vec![1.0, 2.0, 3.0, 4.0, 5.0],
        accrual_fractions: vec![1.0; 5],
        deflation_floor: true,
    };
    let nominal = FlatForwardCurve::new(reference, 0.02);
    let floored = price_cpi_bond(&cpi_spec, &nominal, &inflation);
    let unfloored = price_cpi_bond(
        &CpiBondSpec {
            deflation_floor: false,
            ..cpi_spec.clone()
        },
        &nominal,
        &inflation,
    );
    assert!(floored > unfloored);
    assert!(breakeven_inflation_rate(&cpi_spec, floored, &nominal).is_finite());

    let mbs_base = AgencyMbsSpec {
        original_balance: 1_000_000.0,
        wac: 0.05,
        pass_through_rate: 0.045,
        term_months: 120,
        seasoning_months: 0,
        prepayment: PrepaymentModel::Psa {
            psa_multiplier: 0.0,
        },
    };
    let (zero_psa_price, zero_psa_wal) = price_agency_mbs(&mbs_base, &nominal, 0.0);
    let (_, one_psa_wal) = price_agency_mbs(
        &AgencyMbsSpec {
            prepayment: PrepaymentModel::Psa {
                psa_multiplier: 1.0,
            },
            ..mbs_base
        },
        &nominal,
        0.0,
    );
    let (_, three_psa_wal) = price_agency_mbs(
        &AgencyMbsSpec {
            prepayment: PrepaymentModel::Psa {
                psa_multiplier: 3.0,
            },
            ..mbs_base
        },
        &nominal,
        0.0,
    );
    assert!(zero_psa_wal > one_psa_wal && one_psa_wal > three_psa_wal);
    let oas = 0.0075;
    let market = price_agency_mbs(&mbs_base, &nominal, oas).0;
    let solved = solve_mbs_oas(&mbs_base, &nominal, market).unwrap();
    assert!((solved - oas).abs() < 1e-11);
    assert!(zero_psa_price.is_finite());
}

#[test]
fn cat_bond_loss_free_and_zero_intensity_limits() {
    let spec = CatBondSpec {
        face_amount: 100.0,
        coupon_rate: 0.05,
        payment_times: vec![1.0, 2.0, 3.0],
        accrual_fractions: vec![1.0; 3],
        discount_rate: 0.03,
        risk: NotionalRisk::Digital { threshold: 20.0 },
        peril: CatPerilSpec::PoissonExponential {
            lambda: 0.0,
            mean_severity: 10.0,
        },
    };
    let valuation = spec.price_analytical();
    assert!((valuation.price - spec.loss_free_price()).abs() < 1e-12);
    assert!(valuation.expected_loss.abs() < 1e-12);
}

#[test]
fn cat_bond_high_severity_threshold_stays_finite_for_f64_and_dual() {
    let spec = CatBondSpec {
        face_amount: 100.0,
        coupon_rate: 0.04,
        payment_times: vec![1.0, 2.0],
        accrual_fractions: vec![1.0, 1.0],
        discount_rate: 0.03,
        risk: NotionalRisk::Digital { threshold: 250.0 },
        peril: CatPerilSpec::PoissonExponential {
            lambda: 1.2,
            mean_severity: 10.0,
        },
    };
    let v = spec.price_analytical();
    assert!(v.price.is_finite() && v.price >= 0.0 && v.price <= spec.loss_free_price());
    assert!(v.attachment_prob.is_finite() && v.exhaustion_prob.is_finite());

    let dual = CatBondSpec {
        face_amount: Dual::<1>::from_value(100.0),
        coupon_rate: Dual::<1>::from_value(0.04),
        payment_times: spec.payment_times.clone(),
        accrual_fractions: spec.accrual_fractions.clone(),
        discount_rate: Dual::<1>::from_value(0.03),
        risk: NotionalRisk::Digital {
            threshold: Dual::<1>::from_value(250.0),
        },
        peril: CatPerilSpec::PoissonExponential {
            lambda: Dual::<1>::from_value(1.2),
            mean_severity: Dual::<1>::from_value(10.0),
        },
    };
    let vd = dual.price_analytical();
    assert!(vd.price.val().is_finite() && vd.price.val() >= 0.0);
    assert!(vd.attachment_prob.val().is_finite() && vd.exhaustion_prob.val().is_finite());
}

fn coupled_coco_spec<T: Real>(spot: T) -> CoupledCoCoMandatoryLatticeSpec<T> {
    CoupledCoCoMandatoryLatticeSpec {
        spot,
        face_value: T::from_f64(100.0),
        maturity: T::one(),
        rate: T::from_f64(0.03),
        div_yield: T::zero(),
        credit_spread: T::zero(),
        vol: T::from_f64(0.2),
        coupon_rate: T::from_f64(0.05),
        coupon_times: vec![T::from_f64(0.5), T::one()],
        initial_cet1_ratio: T::from_f64(0.14),
        cet1_equity_beta: T::one(),
        cet1_drift: T::zero(),
        mda_threshold: T::from_f64(0.09),
        cet1_trigger: T::from_f64(0.06),
        ponv_declared: false,
        trigger_payoff: CocoTriggerPayoff::EquityConversion {
            conversion_price: T::from_f64(8.0),
        },
        lower_strike: T::from_f64(9.0),
        upper_strike: T::from_f64(12.0),
        collar: MandatoryLatticeCollar::Decs,
    }
}

#[test]
fn checked_coco_solvers_reject_unrepresentable_dimensions() {
    let spec = coupled_coco_spec(10.);
    assert!(matches!(
        try_price_coupled_coco_mandatory_lattice(&spec, usize::MAX),
        Err(CocoBondError::InvalidGrid(_))
    ));
    let base = coco_pde_config(0.15);
    for config in [
        CoupledCoCoMandatoryPdeConfig {
            spot_nodes: usize::MAX,
            ..base
        },
        CoupledCoCoMandatoryPdeConfig {
            cet1_nodes: usize::MAX / base.spot_nodes + 1,
            ..base
        },
        CoupledCoCoMandatoryPdeConfig {
            time_steps: usize::MAX,
            ..base
        },
    ] {
        assert!(matches!(
            try_price_coupled_coco_mandatory_adi_pde(&spec, &config),
            Err(CocoBondError::InvalidGrid(_))
        ));
    }
}

#[test]
fn coupled_coco_absorption_mda_collar_and_ad() {
    let spec = coupled_coco_spec(10.0);
    let result = price_coupled_coco_mandatory_lattice(&spec, 40);
    assert!((0.0..=1.0).contains(&result.trigger_probability));
    assert!(result.total_price > 0.0);
    assert!(
        (result.total_price
            - result.coupon_pv
            - result.trigger_settlement_pv
            - result.terminal_conversion_pv)
            .abs()
            < 1e-12
    );
    let mut absorbed = spec.clone();
    absorbed.ponv_declared = true;
    absorbed.spot = 4.0;
    let r = price_coupled_coco_mandatory_lattice(&absorbed, 40);
    assert_eq!(r.total_price, 50.0);
    assert_eq!(r.trigger_probability, 1.0);
    assert_eq!(r.coupon_pv, 0.0);
    absorbed.trigger_payoff = CocoTriggerPayoff::WriteDown {
        recovery_fraction: 0.25,
    };
    assert_eq!(
        price_coupled_coco_mandatory_lattice(&absorbed, 40).total_price,
        25.0
    );

    let mut deterministic = spec.clone();
    deterministic.vol = 0.0;
    deterministic.rate = 0.0;
    deterministic.cet1_equity_beta = 0.0;
    deterministic.initial_cet1_ratio = 0.08;
    let r = price_coupled_coco_mandatory_lattice(&deterministic, 4);
    assert_eq!(r.total_price, 100.0);
    assert_eq!(r.coupon_pv, 0.0);
    assert_eq!(r.cancelled_coupon_pv, 5.0);
    deterministic.coupon_rate = 0.0;
    deterministic.initial_cet1_ratio = 0.14;
    for (spot, decs, percs) in [
        (4.5, 50.0, 50.0),
        (10.0, 100.0, 1000.0 / 9.0),
        (18.0, 150.0, 1200.0 / 9.0),
    ] {
        deterministic.spot = spot;
        deterministic.collar = MandatoryLatticeCollar::Decs;
        assert!(
            (price_coupled_coco_mandatory_lattice(&deterministic, 4).total_price - decs).abs()
                < 1e-12
        );
        deterministic.collar = MandatoryLatticeCollar::Percs;
        assert!(
            (price_coupled_coco_mandatory_lattice(&deterministic, 4).total_price - percs).abs()
                < 1e-12
        );
    }
    let dual = coupled_coco_spec(Dual::<1>::variable(10.0, 0));
    let ad = price_coupled_coco_mandatory_lattice(&dual, 40).total_price;
    let bump = 1e-4;
    let fd = (price_coupled_coco_mandatory_lattice(&coupled_coco_spec(10.0 + bump), 40)
        .total_price
        - price_coupled_coco_mandatory_lattice(&coupled_coco_spec(10.0 - bump), 40).total_price)
        / (2.0 * bump);
    assert!((ad.val() - result.total_price).abs() < 1e-10);
    assert!((ad.d[0] - fd).abs() < 1e-7);
}

fn notice_bond<T: Real>(spot: T) -> ConvertibleBondSpec<T> {
    ConvertibleBondSpec {
        spot,
        conversion_ratio: T::from_f64(10.0),
        face_value: T::from_f64(100.0),
        coupon_rate: T::zero(),
        coupon_times: vec![],
        maturity: T::one(),
        rate: T::zero(),
        div_yield: T::zero(),
        credit_spread: T::zero(),
        vol: T::from_f64(0.2),
        call_price: Some(T::from_f64(100.0)),
        put_price: None,
    }
}

#[test]
fn failed_notice_countdown_restores_the_callers_tape() {
    use ql_ad::{TapeScope, TapeVar};
    let guard = TapeScope::guard_with_hessian();
    let spot = TapeScope::with_active(|tape| tape.input(12.));
    let mut bond = notice_bond(spot);
    bond.rate = TapeVar::from_f64(0.3);
    let spec = NoticePeriodConvertibleSpec {
        bond,
        notice_period: TapeVar::from_f64(0.8),
        soft_call_trigger_spot: TapeVar::from_f64(11.),
        dividend_time: None,
        dividend_amount: TapeVar::zero(),
    };
    let before = TapeScope::with_active(|tape| tape.len());
    // The main grid is admissible. A single step over the full notice is not.
    for (main, substeps) in [(12, 1), (12, 0), (usize::MAX, 1), (1, usize::MAX)] {
        assert!(try_price_convertible_bond_with_notice(&spec, main, substeps).is_err());
        assert_eq!(TapeScope::with_active(|tape| tape.len()), before);
    }
    let (price, _) = try_price_convertible_bond_with_notice(&spec, 12, 4).unwrap();
    assert!(price.val() >= 120. - 1e-10);
    let _ = guard.stop();
}

#[test]
fn notice_retains_positive_coupon_and_dividend_dates_next_to_inception() {
    for t in [1e-14, 1e-12, 1.1e-12] {
        let mut bond = notice_bond(1.);
        bond.vol = 0.;
        bond.call_price = None;
        bond.coupon_rate = 0.1 / t;
        bond.coupon_times = vec![t];
        let mut spec = NoticePeriodConvertibleSpec {
            bond,
            notice_period: 1.,
            soft_call_trigger_spot: 10.,
            dividend_time: None,
            dividend_amount: 0.,
        };
        let (price, _) = try_price_convertible_bond_with_notice(&spec, 1, 1).unwrap();
        assert!((price - 110.).abs() < 1e-12);
        spec.bond.coupon_times.clear();
        spec.bond.spot = 10.;
        spec.bond.div_yield = -2_f64.ln();
        spec.dividend_time = Some(t);
        spec.dividend_amount = 2.;
        let (price, _) = try_price_convertible_bond_with_notice(&spec, 1, 1).unwrap();
        assert!((price - (200. - 20. * 2_f64.powf(1. - t))).abs() < 1e-12);
    }
}

#[test]
fn notice_truncated_at_maturity_keeps_the_final_coupon() {
    let mut bond = notice_bond(1.);
    bond.vol = 0.;
    bond.maturity = 1.3;
    bond.coupon_times = vec![1.3];
    bond.coupon_rate = 0.1 / bond.maturity;
    bond.call_price = Some(80.);
    let spec = NoticePeriodConvertibleSpec {
        bond,
        notice_period: 2.,
        soft_call_trigger_spot: 1.,
        dividend_time: None,
        dividend_amount: 0.,
    };
    // At t=0.13 the rounded sum t+(T-t) is less than T.
    for substeps in [1, 4] {
        let (price, _) = try_price_convertible_bond_with_notice(&spec, 10, substeps).unwrap();
        assert!((price - 90.).abs() < 1e-12, "{price}");
    }
}

#[test]
fn notice_countdown_keeps_a_narrow_mixed_cash_and_conversion_interval() {
    for vol in [1e-20, 1e-15, 1e-10] {
        for called in [false, true] {
            let c = Dual2::<2>::from_value;
            let mut bond = notice_bond(c(10.));
            bond.rate = Dual2::variable(0., 0);
            bond.vol = Dual2::variable(vol, 1);
            if called {
                bond.face_value = c(150.);
            } else {
                bond.call_price = None;
            }
            let spec = NoticePeriodConvertibleSpec {
                bond,
                notice_period: c(1.),
                soft_call_trigger_spot: c(10.),
                dividend_time: None,
                dividend_amount: c(0.),
            };
            let (price, cash) = try_price_convertible_bond_with_notice(&spec, 1, 1).unwrap();
            let q = 1. / (1. + (-vol).exp());
            assert!((cash.val - 100. * q).abs() < 1e-12);
            assert!((price.d1[0] + 100. * q).abs() < 1e-12);
            assert!((price.d2[0][1] + 100. * q * (1. - q)).abs() < 1e-12);
        }
    }
}

#[test]
fn notice_shout_pre_dividend_protection_and_zero_notice_limit() {
    let spec = NoticePeriodConvertibleSpec {
        bond: notice_bond(12.0),
        notice_period: 0.5,
        soft_call_trigger_spot: 11.0,
        dividend_time: Some(0.25),
        dividend_amount: 2.0,
    };
    let r = price_convertible_bond_with_notice_shout(&spec, 12, 8);
    assert!(r.total_price >= 120.0 - 1e-10);
    assert!(r.early_conversion_premium >= -1e-10);
    assert!(r.bond_floor >= 0.0 && r.bond_floor <= r.total_price);
    let mut zero = spec.clone();
    zero.notice_period = 0.0;
    zero.dividend_time = None;
    zero.dividend_amount = 0.0;
    let r = price_convertible_bond_with_notice_shout(&zero, 12, 8);
    assert!((r.total_price - 120.0).abs() < 1e-10);
    assert_eq!(r.early_conversion_premium, 0.0);
    zero.bond.call_price = None;
    let r = price_convertible_bond_with_notice_shout(&zero, 12, 8);
    let baseline = price_convertible_bond_tf(&zero.bond, 12);
    assert!((r.total_price - baseline.0).abs() < 1e-10);
}

#[test]
fn notice_and_pledge_dual_derivatives_and_collateral_limits() {
    fn notice<T: Real>(spot: T) -> NoticePeriodConvertibleSpec<T> {
        NoticePeriodConvertibleSpec {
            bond: notice_bond(spot),
            notice_period: T::from_f64(0.3),
            soft_call_trigger_spot: T::from_f64(11.0),
            dividend_time: Some(T::from_f64(0.25)),
            dividend_amount: T::from_f64(0.5),
        }
    }
    fn pledge<T: Real>(spot: T) -> ExchangeableBondPledgeTreeSpec<T> {
        let mut bond = notice_bond(spot);
        bond.call_price = None;
        ExchangeableBondPledgeTreeSpec {
            bond,
            pledged_shares: T::from_f64(12.0),
            escrow_cash: T::from_f64(10.0),
            maintenance_coverage: T::from_f64(1.3),
            replenishment_coverage: T::from_f64(1.5),
            replenishment_probability: T::from_f64(0.8),
            dividend_step: Some(2),
            dividend_amount: T::from_f64(0.3),
        }
    }
    let bump = 1e-4;
    let ad = price_convertible_bond_with_notice_shout(&notice(Dual::<1>::variable(10.3, 0)), 8, 4)
        .total_price;
    let fd = (price_convertible_bond_with_notice_shout(&notice(10.3 + bump), 8, 4).total_price
        - price_convertible_bond_with_notice_shout(&notice(10.3 - bump), 8, 4).total_price)
        / (2.0 * bump);
    assert!((ad.d[0] - fd).abs() < 1e-6);
    let ad =
        price_exchangeable_bond_pledge_tree(&pledge(Dual::<1>::variable(10.3, 0)), 6).total_price;
    let fd = (price_exchangeable_bond_pledge_tree(&pledge(10.3 + bump), 6).total_price
        - price_exchangeable_bond_pledge_tree(&pledge(10.3 - bump), 6).total_price)
        / (2.0 * bump);
    assert!((ad.d[0] - fd).abs() < 1e-6);
    let mut spec = pledge(5.0);
    spec.pledged_shares = 10.0;
    spec.escrow_cash = 0.0;
    spec.replenishment_probability = 0.0;
    let liquidation = price_exchangeable_bond_pledge_tree(&spec, 6);
    assert_eq!(liquidation.total_price, 50.0);
    assert_eq!(liquidation.liquidation_probability, 1.0);
    spec.replenishment_probability = 1.0;
    let rescued = price_exchangeable_bond_pledge_tree(&spec, 6);
    assert!(rescued.total_price >= liquidation.total_price);
    assert_eq!(rescued.liquidation_probability, 0.0);
    assert!(rescued.expected_replenishment_pv >= 100.0);
    spec.pledged_shares = 1000.0;
    spec.dividend_step = None;
    spec.dividend_amount = 0.0;
    let safe = price_exchangeable_bond_pledge_tree(&spec, 6);
    assert!((safe.total_price - price_convertible_bond_tf(&spec.bond, 6).0).abs() < 1e-10);
    assert_eq!(safe.expected_replenishment_pv, 0.0);
}

#[test]
fn notice_american_premium_and_terminal_coupon_entitlement() {
    let mut spec = NoticePeriodConvertibleSpec {
        bond: notice_bond(10.0),
        notice_period: 1.0,
        soft_call_trigger_spot: 0.1,
        dividend_time: Some(0.5),
        dividend_amount: 2.0,
    };
    spec.bond.vol = 0.6;
    let r = price_convertible_bond_with_notice_shout(&spec, 20, 16);
    assert!(r.early_conversion_premium > 0.01, "{r:?}");
    assert!(r.total_price >= r.european_notice_price);
    spec.bond.call_price = None;
    spec.bond.coupon_rate = 0.1;
    spec.bond.coupon_times = vec![1.0];
    spec.dividend_time = None;
    spec.dividend_amount = 0.0;
    let r = price_convertible_bond_with_notice_shout(&spec, 20, 16);
    assert!((r.total_price - price_convertible_bond_tf(&spec.bond, 20).0).abs() < 1e-10);

    let pledge = ExchangeableBondPledgeTreeSpec {
        bond: spec.bond,
        pledged_shares: 10_000.0,
        escrow_cash: 0.0,
        maintenance_coverage: 1.3,
        replenishment_coverage: 1.5,
        replenishment_probability: 1.0,
        dividend_step: None,
        dividend_amount: 0.0,
    };
    assert!(
        (price_exchangeable_bond_pledge_tree(&pledge, 8).total_price
            - price_convertible_bond_tf(&pledge.bond, 8).0)
            .abs()
            < 1e-10
    );
}

#[test]
fn new_security_trees_reject_nonfinite_inputs_and_arbitrage_grids() {
    let mut coco = coupled_coco_spec(10.0);
    coco.cet1_drift = f64::NAN;
    assert!(std::panic::catch_unwind(|| price_coupled_coco_mandatory_lattice(&coco, 10)).is_err());
    let mut notice = NoticePeriodConvertibleSpec {
        bond: notice_bond(10.0),
        notice_period: 0.1,
        soft_call_trigger_spot: 13.0,
        dividend_time: None,
        dividend_amount: 0.0,
    };
    notice.bond.vol = 0.001;
    notice.bond.rate = 1.0;
    assert!(
        std::panic::catch_unwind(|| price_convertible_bond_with_notice_shout(&notice, 2, 2))
            .is_err()
    );
    notice.bond.spot = f64::INFINITY;
    assert!(
        std::panic::catch_unwind(|| price_convertible_bond_with_notice_shout(&notice, 2, 2))
            .is_err()
    );
    let pledge = ExchangeableBondPledgeTreeSpec {
        bond: notice_bond(10.0),
        pledged_shares: -1.0,
        escrow_cash: 0.0,
        maintenance_coverage: 1.3,
        replenishment_coverage: 1.5,
        replenishment_probability: 1.0,
        dividend_step: None,
        dividend_amount: 0.0,
    };
    assert!(std::panic::catch_unwind(|| price_exchangeable_bond_pledge_tree(&pledge, 2)).is_err());
    assert!(std::panic::catch_unwind(|| price_exchangeable_bond_pledge_tree(&pledge, 21)).is_err());
}

fn lattice_pledge<T: Real>(spot: T, vol: T, dividend: T) -> ExchangeableBondPledgeTreeSpec<T> {
    let mut bond = notice_bond(spot);
    bond.call_price = None;
    bond.vol = vol;
    bond.rate = T::from_f64(0.03);
    bond.credit_spread = T::from_f64(0.01);
    bond.coupon_rate = T::from_f64(0.02);
    bond.coupon_times = vec![T::from_f64(0.5), T::one()];
    ExchangeableBondPledgeTreeSpec {
        bond,
        pledged_shares: T::from_f64(12.0),
        escrow_cash: T::from_f64(10.0),
        maintenance_coverage: T::from_f64(1.2),
        replenishment_coverage: T::from_f64(1.5),
        replenishment_probability: T::one(),
        dividend_step: Some(6),
        dividend_amount: dividend,
    }
}

#[test]
fn pledge_lattice_matches_exact_tree_and_retains_exercise_order() {
    let config = ExchangeableBondPledgeLatticeConfig {
        steps: 12,
        escrow_buckets: 512,
    };
    for dividend in [0.0, 0.3] {
        for topups in [false, true] {
            let mut spec = lattice_pledge(10.3, 0.2, dividend);
            if dividend == 0.0 {
                spec.dividend_step = None;
            }
            if !topups {
                spec.maintenance_coverage = 0.01;
            }
            for exercise in [None, Some(105.0)] {
                spec.bond.call_price = exercise;
                spec.bond.put_price = exercise.map(|_| 98.0);
                let exact = price_exchangeable_bond_pledge_tree(&spec, config.steps);
                let lattice = price_exchangeable_bond_pledge_lattice(&spec, &config);
                assert!(
                    (exact.total_price - lattice.total_price).abs() < 0.1,
                    "{exact:?} {lattice:?}"
                );
                assert!(
                    (exact.bond_floor - lattice.bond_floor).abs() < 0.2,
                    "{exact:?} {lattice:?}"
                );
                assert!(
                    (exact.expected_replenishment_pv - lattice.expected_replenishment_pv).abs()
                        < 0.2,
                    "{exact:?} {lattice:?}"
                );
                assert_eq!(
                    exact.liquidation_probability,
                    lattice.liquidation_probability
                );
            }
        }
    }
    let mut spec = lattice_pledge(5.0, 0.2, 0.0);
    spec.replenishment_probability = 0.0;
    spec.escrow_cash = 0.0;
    let exact = price_exchangeable_bond_pledge_tree(&spec, 12);
    assert_eq!(
        price_exchangeable_bond_pledge_lattice(&spec, &config),
        exact
    );
    // Probabilistic replenishment mixes survival with absorbing liquidation.
    spec = lattice_pledge(10.3, 0.2, 0.3);
    spec.replenishment_probability = 0.8;
    let exact = price_exchangeable_bond_pledge_tree(&spec, 12);
    let lattice = price_exchangeable_bond_pledge_lattice(&spec, &config);
    assert!(
        (exact.total_price - lattice.total_price).abs() < 0.2,
        "{exact:?} {lattice:?}"
    );
    assert!((exact.liquidation_probability - lattice.liquidation_probability).abs() < 0.02);
    // Dividend processing also occurs at maturity.
    spec = lattice_pledge(10.3, 0.2, 0.3);
    spec.dividend_step = Some(12);
    let exact = price_exchangeable_bond_pledge_tree(&spec, 12);
    let lattice = price_exchangeable_bond_pledge_lattice(&spec, &config);
    assert!((exact.total_price - lattice.total_price).abs() < 0.1);
}

#[test]
fn pledge_lattice_large_grid_dual_and_validation() {
    let config = ExchangeableBondPledgeLatticeConfig {
        steps: if cfg!(debug_assertions) { 40 } else { 120 },
        escrow_buckets: if cfg!(debug_assertions) { 16 } else { 64 },
    };
    let mut spec = lattice_pledge(
        Dual::<3>::variable(10.3, 0),
        Dual::variable(0.2, 1),
        Dual::variable(0.3, 2),
    );
    spec.dividend_step = Some(if cfg!(debug_assertions) { 20 } else { 60 });
    let ad = price_exchangeable_bond_pledge_lattice(&spec, &config).total_price;
    assert!(ad.d[0] > 0.0 && ad.d[1].is_finite() && ad.d[1] > 0.0);
    assert_dual_lanes_match_fd(&[ad], 1e-5, 1e-4, false, |lane, bump| {
        let mut values = [10.3, 0.2, 0.3];
        values[lane] += bump;
        let mut spec = lattice_pledge(values[0], values[1], values[2]);
        spec.dividend_step = Some(if cfg!(debug_assertions) { 20 } else { 60 });
        [price_exchangeable_bond_pledge_lattice(&spec, &config).total_price]
    });
    let mut spec = lattice_pledge(10.3, 0.2, 0.0);
    for (steps, escrow_buckets) in [(0, 64), (501, 64), (12, 1), (12, 513)] {
        assert!(
            std::panic::catch_unwind(|| price_exchangeable_bond_pledge_lattice(
                &spec,
                &ExchangeableBondPledgeLatticeConfig {
                    steps,
                    escrow_buckets
                }
            ))
            .is_err()
        );
    }
    // Extreme legal step count exercises log-binomial weights without overflow.
    spec.dividend_step = Some(if cfg!(debug_assertions) { 50 } else { 250 });
    assert!(
        price_exchangeable_bond_pledge_lattice(
            &spec,
            &ExchangeableBondPledgeLatticeConfig {
                steps: if cfg!(debug_assertions) { 100 } else { 500 },
                escrow_buckets: 2
            }
        )
        .total_price
        .is_finite()
    );
    spec.pledged_shares = -1.0;
    assert!(
        std::panic::catch_unwind(|| price_exchangeable_bond_pledge_lattice(&spec, &config))
            .is_err()
    );
}

fn coco_pde_config<T: Real>(idio: T) -> CoupledCoCoMandatoryPdeConfig<T> {
    CoupledCoCoMandatoryPdeConfig {
        spot_nodes: if cfg!(debug_assertions) { 31 } else { 81 },
        cet1_nodes: if cfg!(debug_assertions) { 41 } else { 81 },
        time_steps: if cfg!(debug_assertions) { 40 } else { 120 },
        cet1_idiosyncratic_vol: idio,
        cet1_mean_reversion_speed: T::zero(),
        cet1_long_run_ratio: T::from_f64(0.12),
        spot_std_devs: 4.0,
        cet1_upper_multiple: 2.5,
    }
}

fn debug_coco_pde_config<T: Real>(idio: T) -> CoupledCoCoMandatoryPdeConfig<T> {
    let mut config = coco_pde_config(idio);
    if cfg!(debug_assertions) {
        config.spot_nodes = 9;
        config.cet1_nodes = 9;
        config.time_steps = 4;
    }
    config
}

#[test]
fn coco_adi_lattice_limit_and_idiosyncratic_risk() {
    let mut spec = coupled_coco_spec(10.3);
    spec.initial_cet1_ratio = 0.09;
    spec.mda_threshold = 0.075;
    spec.credit_spread = 0.015;
    let config = coco_pde_config(0.0);
    let pde = price_coupled_coco_mandatory_adi_pde(&spec, &config);
    let lattice = price_coupled_coco_mandatory_lattice(
        &spec,
        if cfg!(debug_assertions) { 240 } else { 1600 },
    );
    for (a, b, tolerance) in [
        (pde.total_price, lattice.total_price, 0.6),
        (pde.coupon_pv, lattice.coupon_pv, 0.12),
        (pde.cancelled_coupon_pv, lattice.cancelled_coupon_pv, 0.12),
        (
            pde.trigger_settlement_pv,
            lattice.trigger_settlement_pv,
            0.6,
        ),
        (
            pde.terminal_conversion_pv,
            lattice.terminal_conversion_pv,
            0.6,
        ),
        (pde.trigger_probability, lattice.trigger_probability, 0.01),
    ] {
        assert!((a - b).abs() < tolerance, "{pde:?}\n{lattice:?}");
    }
    let independent = price_coupled_coco_mandatory_adi_pde(&spec, &coco_pde_config(0.2));
    assert!(independent.trigger_probability > pde.trigger_probability);
    assert!(independent.trigger_probability < 1.0);
    assert!(
        (independent.total_price
            - independent.coupon_pv
            - independent.trigger_settlement_pv
            - independent.terminal_conversion_pv)
            .abs()
            < 1e-12
    );
    // With beta zero, capital hitting is an independent driftless Brownian event.
    spec.cet1_equity_beta = 0.0;
    let independent = price_coupled_coco_mandatory_adi_pde(&spec, &coco_pde_config(0.3));
    let exact = 2.0 * (-(spec.initial_cet1_ratio / spec.cet1_trigger).ln() / 0.3).norm_cdf();
    assert!(
        (independent.trigger_probability - exact).abs() < 0.003,
        "{independent:?} {exact}"
    );
    let mut reverted = coco_pde_config(0.3);
    reverted.cet1_mean_reversion_speed = 1.0;
    assert!(
        price_coupled_coco_mandatory_adi_pde(&spec, &reverted).trigger_probability
            < independent.trigger_probability
    );
}

#[test]
fn coco_adi_absorption_deterministic_and_dual() {
    let config = debug_coco_pde_config(0.0);
    for ponv in [false, true] {
        let mut spec = coupled_coco_spec(4.0);
        spec.ponv_declared = ponv;
        if !ponv {
            spec.initial_cet1_ratio = spec.cet1_trigger;
        }
        for payoff in [
            CocoTriggerPayoff::EquityConversion {
                conversion_price: 8.0,
            },
            CocoTriggerPayoff::WriteDown {
                recovery_fraction: 0.25,
            },
        ] {
            spec.trigger_payoff = payoff;
            assert_eq!(
                price_coupled_coco_mandatory_adi_pde(&spec, &config),
                price_coupled_coco_mandatory_lattice(&spec, 20)
            );
        }
    }
    let mut spec = coupled_coco_spec(10.0);
    spec.vol = 0.0;
    spec.rate = 0.0;
    spec.cet1_equity_beta = 0.0;
    spec.initial_cet1_ratio = 0.08;
    let pde = price_coupled_coco_mandatory_adi_pde(&spec, &config);
    assert!((pde.total_price - 100.0).abs() < 1e-12);
    assert!((pde.cancelled_coupon_pv - 5.0).abs() < 1e-12);
    assert_eq!(pde.trigger_probability, 0.0);
    spec.cet1_trigger = 0.0;
    assert_eq!(
        price_coupled_coco_mandatory_adi_pde(&spec, &config).trigger_probability,
        0.0
    );
    let mut dual = coupled_coco_spec(Dual::<2>::variable(10.3, 0));
    dual.initial_cet1_ratio = Dual::from_value(0.09);
    let ad = price_coupled_coco_mandatory_adi_pde(
        &dual,
        &debug_coco_pde_config(Dual::variable(0.15, 1)),
    )
    .total_price;
    assert_dual_lanes_match_fd(&[ad], 1e-5, 1e-5, false, |lane, bump| {
        let mut s = coupled_coco_spec(10.3 + if lane == 0 { bump } else { 0.0 });
        s.initial_cet1_ratio = 0.09;
        [price_coupled_coco_mandatory_adi_pde(
            &s,
            &debug_coco_pde_config(0.15 + if lane == 1 { bump } else { 0.0 }),
        )
        .total_price]
    });
    assert!(ad.d[0] > 0.0);
    let mut even = config;
    even.spot_nodes = 82;
    assert!(
        price_coupled_coco_mandatory_adi_pde(&coupled_coco_spec(10.3), &even)
            .total_price
            .is_finite()
    );
}

fn dual_listed_spec<T: Real>(s1: T, s2: T, rho: T) -> DualListedBasketConvertibleSpec<T> {
    DualListedBasketConvertibleSpec {
        face_value: T::from_f64(100.0),
        maturity: T::from_f64(2.0),
        rate: T::from_f64(0.03),
        credit_spread: T::from_f64(0.01),
        coupon_rate: T::from_f64(0.02),
        spot_1: s1,
        vol_1: T::from_f64(0.25),
        div_yield_1: T::from_f64(0.01),
        conversion_ratio_1: T::one(),
        spot_2: s2,
        vol_2: T::from_f64(0.35),
        div_yield_2: T::from_f64(0.02),
        conversion_ratio_2: T::one(),
        fx_rate_2_to_base: T::one(),
        correlation: rho,
        style: DualListedConversionPayoffStyle::BestOfTwoExchangeable,
        call_price: None,
        put_price: None,
    }
}

#[test]
fn dual_listed_dispersion_basket_and_ad() {
    for style in [
        DualListedConversionPayoffStyle::BestOfTwoExchangeable,
        DualListedConversionPayoffStyle::WeightedBasket,
    ] {
        let price = |rho| {
            let mut s = dual_listed_spec(92.3, 97.1, rho);
            s.style = style;
            if style == DualListedConversionPayoffStyle::WeightedBasket {
                s.conversion_ratio_1 = 0.5;
                s.conversion_ratio_2 = 0.5;
            }
            price_dual_listed_basket_convertible_2d(&s, 40)
        };
        let low = price(-0.8);
        let high = price(0.8);
        assert!(low.multi_asset_switch_value >= -1e-10 && high.multi_asset_switch_value >= -1e-10);
        assert!((low.single_leg_1_price - high.single_leg_1_price).abs() < 1e-12);
        assert!((low.single_leg_2_price - high.single_leg_2_price).abs() < 1e-12);
        if style == DualListedConversionPayoffStyle::BestOfTwoExchangeable {
            assert!(low.multi_asset_switch_value > high.multi_asset_switch_value);
        } else {
            assert!(high.total_price > low.total_price);
        }
        let mut s = dual_listed_spec(
            Dual::<3>::variable(92.3, 0),
            Dual::variable(97.1, 1),
            Dual::variable(0.2, 2),
        );
        s.style = style;
        if style == DualListedConversionPayoffStyle::WeightedBasket {
            s.conversion_ratio_1 = Dual::from_value(0.5);
            s.conversion_ratio_2 = Dual::from_value(0.5);
        }
        let ad = price_dual_listed_basket_convertible_2d(&s, 40).total_price;
        assert!(ad.d[0] > 0.0 && ad.d[1] > 0.0);
        assert_dual_lanes_match_fd(&[ad], 1e-5, 1e-6, false, |lane, bump| {
            let mut v = [92.3, 97.1, 0.2];
            v[lane] += bump;
            let mut s = dual_listed_spec(v[0], v[1], v[2]);
            s.style = style;
            if style == DualListedConversionPayoffStyle::WeightedBasket {
                s.conversion_ratio_1 = 0.5;
                s.conversion_ratio_2 = 0.5;
            }
            [price_dual_listed_basket_convertible_2d(&s, 40).total_price]
        });
    }
}

#[test]
fn dual_listed_marginals_exercise_and_credit_split() {
    let mut s = dual_listed_spec(92.3, 97.1, 0.999);
    // Asymmetric one-step marginals force the Frechet clamp at either extreme.
    s.rate = 0.1;
    s.div_yield_1 = 0.0;
    s.div_yield_2 = 0.2;
    for rho in [-0.999, 0.999] {
        s.correlation = rho;
        let dt = s.maturity;
        let u1 = (s.vol_1 * dt.sqrt()).exp();
        let u2 = (s.vol_2 * dt.sqrt()).exp();
        let p1 = ((s.rate - s.div_yield_1) * dt).exp();
        let p1 = (p1 - 1.0 / u1) / (u1 - 1.0 / u1);
        let p2 = ((s.rate - s.div_yield_2) * dt).exp();
        let p2 = (p2 - 1.0 / u2) / (u2 - 1.0 / u2);
        let delta = (rho * (p1 * (1.0 - p1) * p2 * (1.0 - p2)).sqrt())
            .max(-(p1 * p2).min((1.0 - p1) * (1.0 - p2)))
            .min((p1 * (1.0 - p2)).min((1.0 - p1) * p2));
        let ps = [
            p1 * p2 + delta,
            p1 * (1.0 - p2) - delta,
            (1.0 - p1) * p2 - delta,
            (1.0 - p1) * (1.0 - p2) + delta,
        ];
        assert!(ps.iter().all(|&p| p >= -1e-15));
        assert!((ps.iter().sum::<f64>() - 1.0).abs() < 1e-15);
        assert!((ps[0] + ps[1] - p1).abs() < 1e-15 && (ps[0] + ps[2] - p2).abs() < 1e-15);
        let coupon = s.face_value * s.coupon_rate * dt;
        let mut eq = 0.0;
        let mut debt = 0.0;
        for (p, (a, b)) in ps.into_iter().zip([
            (u1, u2),
            (u1, 1.0 / u2),
            (1.0 / u1, u2),
            (1.0 / u1, 1.0 / u2),
        ]) {
            let c = (s.spot_1 * a).max(s.spot_2 * b);
            if c >= s.face_value + coupon {
                eq += p * c;
            } else {
                debt += p * (s.face_value + coupon);
            }
        }
        debt *= (-(s.rate + s.credit_spread) * dt).exp();
        let expected = eq * (-s.rate * dt).exp() + debt;
        let r = price_dual_listed_basket_convertible_2d(&s, 1);
        assert!((r.total_price - expected.max(s.spot_1).max(s.spot_2)).abs() < 1e-12);
        assert!((r.total_price - r.debt_component - r.equity_option_component).abs() < 1e-12);
    }
    s = dual_listed_spec(92.3, 97.1, 0.2);
    s.call_price = Some(90.0);
    let r = price_dual_listed_basket_convertible_2d(&s, 20);
    assert_eq!(r.total_price, 97.1);
    assert_eq!(r.debt_component, 0.0);
    s.put_price = Some(150.0);
    let r = price_dual_listed_basket_convertible_2d(&s, 20);
    assert_eq!(r.total_price, 150.0);
    assert_eq!(r.debt_component, 150.0);
    s.call_price = None;
    s.put_price = None;
    s.spot_1 = 0.001;
    s.spot_2 = 0.001;
    let r = price_dual_listed_basket_convertible_2d(&s, 20);
    assert!((r.equity_option_component).abs() < 1e-12);
}

#[test]
fn goal3_invalid_inputs_are_rejected() {
    let spec = coupled_coco_spec(10.0);
    let base = CoupledCoCoMandatoryPdeConfig::default();
    for field in 0..8 {
        let mut c = base;
        match field {
            0 => c.spot_nodes = 6,
            1 => c.cet1_nodes = 4,
            2 => c.time_steps = 1,
            3 => c.cet1_idiosyncratic_vol = -0.1,
            4 => c.cet1_mean_reversion_speed = f64::NAN,
            5 => c.cet1_long_run_ratio = 0.0,
            6 => c.spot_std_devs = 1.9,
            _ => c.cet1_upper_multiple = 1.05,
        }
        assert!(
            std::panic::catch_unwind(|| price_coupled_coco_mandatory_adi_pde(&spec, &c)).is_err()
        );
    }
    let mut bad = spec.clone();
    bad.coupon_times = vec![0.5, 0.4];
    bad.ponv_declared = true;
    assert!(
        std::panic::catch_unwind(|| price_coupled_coco_mandatory_adi_pde(&bad, &base)).is_err()
    );
    let spec = dual_listed_spec(92.3, 97.1, 0.2);
    for steps in [0, 151] {
        assert!(
            std::panic::catch_unwind(|| price_dual_listed_basket_convertible_2d(&spec, steps))
                .is_err()
        );
    }
    for field in 0..9 {
        let mut s = spec.clone();
        match field {
            0 => s.spot_1 = 0.0,
            1 => s.vol_2 = 0.0,
            2 => s.fx_rate_2_to_base = -1.0,
            3 => s.credit_spread = -0.1,
            4 => s.correlation = 1.0,
            5 => s.correlation = f64::NAN,
            6 => s.div_yield_1 = f64::INFINITY,
            7 => s.put_price = Some(-1.0),
            _ => s.rate = 10.0,
        }
        assert!(
            std::panic::catch_unwind(|| price_dual_listed_basket_convertible_2d(&s, 2)).is_err()
        );
    }
}

#[test]
fn coco_adi_discounted_first_passage_and_grid_refinement() {
    let mut spec = coupled_coco_spec(10.3);
    spec.initial_cet1_ratio = 0.09;
    spec.cet1_equity_beta = 0.0;
    spec.rate = 0.05;
    spec.credit_spread = 0.03;
    spec.trigger_payoff = CocoTriggerPayoff::WriteDown {
        recovery_fraction: 0.4,
    };
    let y = (spec.initial_cet1_ratio / spec.cet1_trigger).ln();
    let sigma = 0.3_f64;
    let a = (2.0 * (spec.rate + spec.credit_spread)).sqrt();
    // Truncated Laplace transform of the driftless Brownian first-passage time.
    let settlement = 40.0
        * ((-a * y / sigma).exp() * (a - y / sigma).norm_cdf()
            + (a * y / sigma).exp() * (-a - y / sigma).norm_cdf());
    let probability = 2.0 * (-y / sigma).norm_cdf();
    let mut config = CoupledCoCoMandatoryPdeConfig {
        spot_nodes: if cfg!(debug_assertions) { 11 } else { 41 },
        cet1_idiosyncratic_vol: sigma,
        ..Default::default()
    };
    let coarse = price_coupled_coco_mandatory_adi_pde(&spec, &config);
    config.cet1_nodes = 81;
    config.time_steps = 120;
    let fine = price_coupled_coco_mandatory_adi_pde(&spec, &config);
    assert!((fine.trigger_settlement_pv - settlement).abs() < 0.03);
    assert!((fine.trigger_probability - probability).abs() < 0.001);
    assert!(
        (fine.trigger_settlement_pv - settlement).abs()
            < (coarse.trigger_settlement_pv - settlement).abs()
    );
    spec.credit_spread = 0.3;
    let risky = price_coupled_coco_mandatory_adi_pde(&spec, &config);
    assert!((risky.trigger_probability - fine.trigger_probability).abs() < 1e-12);
    assert!(risky.trigger_settlement_pv < fine.trigger_settlement_pv);
}

fn cross_currency_spec<T: Real>(spot: T, fx: T, rho: T) -> CrossCurrencyConvertibleSpec<T> {
    CrossCurrencyConvertibleSpec {
        face_value: T::from_f64(100.0),
        maturity: T::from_f64(2.0),
        domestic_rate: T::from_f64(0.04),
        foreign_rate: T::from_f64(0.025),
        credit_spread: T::from_f64(0.015),
        coupon_rate: T::from_f64(0.02),
        foreign_spot: spot,
        equity_vol: T::from_f64(0.26),
        div_yield: T::from_f64(0.01),
        conversion_ratio: T::one(),
        fx_spot_dom_per_for: fx,
        fx_vol: T::from_f64(0.18),
        eq_fx_correlation: rho,
        mode: CrossCurrencyConvertibleMode::CompositeStochasticFx {
            fx_floor: None,
            fx_cap: None,
        },
        call_price: None,
        put_price: None,
    }
}

fn cross_currency_reference_law(s: &CrossCurrencyConvertibleSpec, dt: f64) -> (f64, f64, [f64; 4]) {
    let us = (s.equity_vol * dt.sqrt()).exp();
    let (ux, dx, px, rho) = if s.fx_vol == 0.0 {
        let growth = ((s.domestic_rate - s.foreign_rate) * dt).exp();
        (growth, growth, 0.5, 0.0)
    } else {
        let h = s.fx_vol * dt.sqrt();
        let px = ((s.domestic_rate - s.foreign_rate) * dt + h).exp_m1() / (2.0 * h).exp_m1();
        (h.exp(), (-h).exp(), px, s.eq_fx_correlation)
    };
    assert!((0.0..=1.0).contains(&px));
    let weights = |p: f64| {
        let q = 1.0 - p;
        let qx = 1.0 - px;
        let delta = (rho * (p * q * px * qx).sqrt())
            .max(-(p * px).min(q * qx))
            .min((p * qx).min(q * px));
        [
            p * px + delta,
            p * qx - delta,
            q * px - delta,
            q * qx + delta,
        ]
    };
    // Independent bisection of the four branch products, not the pricing solver.
    let products = [us * ux, us * dx, ux / us, dx / us];
    let moment = |p| {
        weights(p)
            .iter()
            .zip(products)
            .map(|(w, x)| w * x)
            .sum::<f64>()
    };
    let target = ((s.domestic_rate - s.div_yield) * dt).exp();
    assert!(moment(0.0) < target && target < moment(1.0));
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..60 {
        let mid = (lo + hi) * 0.5;
        if moment(mid) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let ps = (lo + hi) * 0.5;
    (ps, px, weights(ps))
}

#[test]
fn cross_currency_product_law_resolves_a_sub_ulp_stock_jump() {
    // At zero carry the limiting stock marginal solves
    // p + beta sqrt(p(1-p)) = 1/2, beta = 2 rho sinh(fx_vol/2).
    let c = Dual2::<2>::from_value;
    for (fx_vol, rho) in [(0., 0.3), (0.3, 0.3), (0.3, 0.), (0.3, -0.3)] {
        let mut s = cross_currency_spec(c(100.), c(1.), Dual2::variable(rho, 0));
        s.mode = CrossCurrencyConvertibleMode::QuantoFixedFx {
            fixed_fx_rate: c(1.),
        };
        s.maturity = c(1.);
        s.foreign_rate = c(0.);
        s.domestic_rate = c(0.);
        s.credit_spread = c(0.);
        s.coupon_rate = c(0.);
        s.div_yield = c(0.);
        s.equity_vol = Dual2::variable(1e-20, 1);
        s.fx_vol = c(fx_vol);
        let out = price_cross_currency_convertible_2d(&s, 1);
        let a = (fx_vol * 0.5).sinh();
        let beta = 2. * rho * a;
        let scale = (1. + beta * beta).sqrt();
        let p = 0.5 * (1. - beta / scale);
        let dp_drho = -a / scale.powi(3);
        assert!((out.debt_component.val - 100. * (1. - p)).abs() < 1e-12);
        assert!((out.debt_component.d1[0] + 100. * dp_drho).abs() < 1e-12);
        assert!((out.debt_component.d1[1] - 25. / scale.powi(2)).abs() < 1e-12);
        assert!((out.total_price.d1[1] - 100. * p).abs() < 1e-12);
        assert!((out.total_price.d2[0][1] - 100. * dp_drho).abs() < 1e-12);
    }
}

#[test]
fn cross_currency_quanto_has_the_right_fx_volatility_slope_at_a_tiny_jump() {
    let c = Dual2::<2>::from_value;
    let mut s = cross_currency_spec(c(100.), c(1.), Dual2::variable(0.3, 0));
    s.mode = CrossCurrencyConvertibleMode::QuantoFixedFx {
        fixed_fx_rate: c(1.),
    };
    s.maturity = c(1.);
    s.foreign_rate = c(0.);
    s.domestic_rate = c(0.);
    s.credit_spread = c(0.);
    s.coupon_rate = c(0.);
    s.div_yield = c(0.);
    s.equity_vol = c(0.2);
    s.fx_vol = Dual2::variable(1e-20, 1);
    let out = price_cross_currency_convertible_2d(&s, 1);
    let t = 1. / (1. + 0.2_f64.exp());
    let mixed = -100. * 0.2_f64.exp_m1() * (t * (1. - t)).sqrt();
    assert!((out.total_price.d1[1] - 0.3 * mixed).abs() < 1e-12);
    assert!((out.total_price.d2[0][1] - mixed).abs() < 1e-12);
}

#[test]
fn subnormal_stock_marginals_keep_their_joint_conversion_claims() {
    let mut cross = cross_currency_spec(100., 1., 0.3);
    cross.maturity = 1.;
    cross.domestic_rate = -200.;
    cross.foreign_rate = -200.;
    cross.credit_spread = 200.;
    cross.coupon_rate = 0.;
    cross.div_yield = 0.;
    cross.equity_vol = 600.;
    cross.fx_vol = 0.4;
    for rho in [-0.3, 0., 0.3] {
        cross.eq_fx_correlation = rho;
        cross.mode = CrossCurrencyConvertibleMode::CompositeStochasticFx {
            fx_floor: None,
            fx_cap: None,
        };
        let out = price_cross_currency_convertible_2d(&cross, 1);
        assert!((out.total_price - 200.).abs() < 1e-10);
        // The rare up branch is entirely coupled to the upper or lower FX
        // branch on the active Fréchet face. The composite remains a martingale.
        cross.mode = CrossCurrencyConvertibleMode::QuantoFixedFx { fixed_fx_rate: 1. };
        let out = price_cross_currency_convertible_2d(&cross, 1);
        let multiplier = if rho == 0. {
            1.
        } else {
            (-rho.signum() * 0.4).exp()
        };
        assert!((out.total_price - 100. * (1. + multiplier)).abs() < 1e-10);
    }
    let mut basket = dual_listed_spec(100., 100., 0.5);
    basket.maturity = 1.;
    basket.vol_1 = 600.;
    basket.vol_2 = 600.;
    basket.rate = -200.;
    basket.credit_spread = 200.;
    basket.coupon_rate = 0.;
    basket.div_yield_1 = 0.;
    basket.div_yield_2 = 0.;
    let out = price_dual_listed_basket_convertible_2d(&basket, 1);
    // P(at least one up) = 2p - [p^2 + rho p(1-p)].
    assert!((out.total_price - 250.).abs() < 1e-10);
    assert!((out.single_leg_1_price - 200.).abs() < 1e-10);
    assert!((out.single_leg_2_price - 200.).abs() < 1e-10);
}

#[test]
fn tf_multifactor_and_parisian_split_before_averaging() {
    // The up equity expectation is about 100 exp(-100). Subtracting
    // expected debt from expected total before discounting loses it.
    let mut cross = cross_currency_spec(100., 1., 0.);
    cross.maturity = 1.;
    cross.domestic_rate = -100.;
    cross.foreign_rate = -100.;
    cross.credit_spread = 100.;
    cross.coupon_rate = 0.;
    cross.div_yield = 0.;
    cross.equity_vol = 600.;
    let mut basket = dual_listed_spec(100., 1., 0.);
    basket.maturity = 1.;
    basket.vol_1 = 600.;
    basket.rate = -100.;
    basket.credit_spread = 100.;
    basket.coupon_rate = 0.;
    basket.div_yield_1 = 0.;
    basket.div_yield_2 = -100.;
    let mut parisian = parisian_spec(100., 0.);
    parisian.maturity = 1.;
    parisian.vol = 600.;
    parisian.rate = -100.;
    parisian.credit_spread = 100.;
    parisian.base_coupon_rate = 0.;
    parisian.div_yield = 0.;
    let basket = price_dual_listed_basket_convertible_2d(&basket, 1);
    let parisian = price_parisian_step_up_reset_convertible(&parisian, 1);
    for price in [
        price_cross_currency_convertible_2d(&cross, 1).total_price,
        basket.total_price,
        basket.single_leg_1_price,
        parisian.total_price,
        parisian.no_reset_step_up_price,
    ] {
        assert!((price - 200.).abs() < 1e-11, "{price}");
    }
}

#[test]
fn cross_currency_correlation_fx_collar_and_dual3() {
    for quanto in [false, true] {
        let price = |spot, fx, rho| {
            let mut spec = cross_currency_spec(spot, fx, rho);
            if quanto {
                spec.mode = CrossCurrencyConvertibleMode::QuantoFixedFx { fixed_fx_rate: 1.1 };
            }
            price_cross_currency_convertible_2d(&spec, 32)
        };
        let low = price(90.7, 1.1, -0.6);
        let high = price(90.7, 1.1, 0.6);
        assert_eq!(low.zero_correlation_price, high.zero_correlation_price);
        if quanto {
            assert!(low.total_price > high.total_price);
            assert!(high.correlation_or_quanto_adjustment < 0.0);
        } else {
            assert!(high.total_price > low.total_price);
            assert!(high.correlation_or_quanto_adjustment > 0.0);
        }
        let mut spec = cross_currency_spec(
            Dual::<3>::variable(90.7, 0),
            Dual::variable(1.1, 1),
            Dual::variable(0.2, 2),
        );
        if quanto {
            spec.mode = CrossCurrencyConvertibleMode::QuantoFixedFx {
                fixed_fx_rate: Dual::from_value(1.1),
            };
        }
        let ad = price_cross_currency_convertible_2d(&spec, 32);
        let scalar = price(90.7, 1.1, 0.2);
        assert!((ad.total_price.val() - scalar.total_price).abs() < 1e-11);
        assert!(ad.total_price.d[0] > 0.0);
        assert!(ad.zero_correlation_price.d[2].abs() < 1e-12);
        assert_dual_lanes_match_fd(
            &[
                ad.total_price,
                ad.debt_component,
                ad.correlation_or_quanto_adjustment,
            ],
            1e-5,
            2e-6,
            false,
            |lane, bump| {
                let mut args = [90.7, 1.1, 0.2];
                args[lane] += bump;
                let r = price(args[0], args[1], args[2]);
                [
                    r.total_price,
                    r.debt_component,
                    r.correlation_or_quanto_adjustment,
                ]
            },
        );
        if quanto {
            assert!(ad.total_price.d[1].abs() < 1e-12);
        } else {
            assert!(ad.total_price.d[1] > 0.0);
        }
    }
    let mut spec = cross_currency_spec(90.7, 1.1, 0.2);
    let price = |mode| {
        price_cross_currency_convertible_2d(
            &CrossCurrencyConvertibleSpec {
                mode,
                ..spec.clone()
            },
            32,
        )
        .total_price
    };
    let fixed = |fx| CrossCurrencyConvertibleMode::QuantoFixedFx { fixed_fx_rate: fx };
    let collar =
        |fx_floor, fx_cap| CrossCurrencyConvertibleMode::CompositeStochasticFx { fx_floor, fx_cap };
    let collared = price(collar(Some(0.85), Some(1.35)));
    assert!(price(fixed(0.85)) <= collared && collared <= price(fixed(1.35)));
    assert!(price(collar(None, Some(1.35))) <= price(spec.mode));
    assert!(price(collar(Some(0.85), None)) >= price(spec.mode));
    assert!((price(collar(Some(1.11), Some(1.11))) - price(fixed(1.11))).abs() < 1e-11);
    spec.fx_vol = 0.0;
    spec.domestic_rate = spec.foreign_rate;
    let composite = price_cross_currency_convertible_2d(&spec, 32);
    assert_eq!(composite.correlation_or_quanto_adjustment, 0.0);
    spec.mode = fixed(spec.fx_spot_dom_per_for);
    let quanto = price_cross_currency_convertible_2d(&spec, 32);
    assert!((composite.total_price - quanto.total_price).abs() < 1e-11);
    let mut dual = cross_currency_spec(
        Dual::<3>::variable(90.7, 0),
        Dual::variable(1.1, 1),
        Dual::variable(0.2, 2),
    );
    dual.fx_vol = Dual::zero();
    let value = price_cross_currency_convertible_2d(&dual, 10).total_price;
    assert!(value.d.iter().all(|d| d.is_finite()));
    assert_eq!(value.d[2], 0.0);
}

#[test]
fn cross_currency_one_step_frechet_reference_and_exercise() {
    for rho in [-0.999, 0.999] {
        let mut s = cross_currency_spec(90.7, 1.1, rho);
        s.maturity = 1.0;
        s.foreign_rate = 0.1;
        s.domestic_rate = -0.05;
        s.div_yield = -0.02;
        s.equity_vol = 0.3;
        s.fx_vol = 0.22;
        let us = s.equity_vol.exp();
        let ux = s.fx_vol.exp();
        let (ps, px, probabilities) = cross_currency_reference_law(&s, s.maturity);
        let products = [us * ux, us / ux, ux / us, 1.0 / (us * ux)];
        let moment = probabilities
            .iter()
            .zip(products)
            .map(|(w, x)| w * x)
            .sum::<f64>();
        assert!(((-s.domestic_rate).exp() * moment - (-s.div_yield).exp()).abs() < 1e-12);
        let qs = 1.0 - ps;
        let qx = 1.0 - px;
        let raw = rho * (ps * qs * px * qx).sqrt();
        let shift = raw.max(-(ps * px).min(qs * qx)).min((ps * qx).min(qs * px));
        assert!(
            (raw - shift).abs() > 1e-3,
            "reference must exercise the clamp"
        );
        assert!(probabilities.iter().all(|p| *p >= -1e-15));
        assert!((probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-15);
        assert!((probabilities[0] + probabilities[1] - ps).abs() < 1e-15);
        assert!((probabilities[0] + probabilities[2] - px).abs() < 1e-15);
        let coupon = s.face_value * s.coupon_rate;
        let mut debt = 0.0;
        let mut equity = 0.0;
        for (probability, (stock, fx)) in probabilities.into_iter().zip([
            (us, ux),
            (us, 1.0 / ux),
            (1.0 / us, ux),
            (1.0 / us, 1.0 / ux),
        ]) {
            let conversion = s.foreign_spot * stock * s.fx_spot_dom_per_for * fx;
            if conversion >= s.face_value + coupon {
                equity += probability * conversion;
            } else {
                debt += probability * (s.face_value + coupon);
            }
        }
        debt *= (-(s.domestic_rate + s.credit_spread)).exp();
        let total = debt + equity * (-s.domestic_rate).exp();
        let result = price_cross_currency_convertible_2d(&s, 1);
        assert!((result.total_price - total).abs() < 1e-12);
        assert!((result.debt_component - debt).abs() < 1e-12);
        assert!(
            (result.total_price - result.debt_component - result.equity_option_component).abs()
                < 1e-12
        );
        // A negligible cash redemption exposes the production product-forward law.
        s.face_value = 1e-6;
        s.coupon_rate = 0.0;
        let forward = price_cross_currency_convertible_2d(&s, 1).total_price
            / (s.foreign_spot * s.fx_spot_dom_per_for);
        assert!((forward - (-s.div_yield).exp()).abs() < 1e-12);
    }
    let mut s = cross_currency_spec(90.7, 1.1, 0.2);
    s.call_price = Some(80.0);
    let called = price_cross_currency_convertible_2d(&s, 20);
    assert_eq!(called.total_price, s.foreign_spot * s.fx_spot_dom_per_for);
    assert_eq!(called.debt_component, 0.0);
    s.put_price = Some(150.0);
    let put = price_cross_currency_convertible_2d(&s, 20);
    assert_eq!(put.total_price, 150.0);
    assert_eq!(put.debt_component, 150.0);
    s.call_price = None;
    s.put_price = None;
    s.foreign_spot = 1e-6;
    let debt_only =
        price_cross_currency_convertible_2d(&s, if cfg!(debug_assertions) { 40 } else { 150 });
    assert!(debt_only.equity_option_component.abs() < 1e-12);
}

fn parisian_spec<T: Real>(spot: T, boost: T) -> ParisianStepUpResetConvertibleSpec<T> {
    ParisianStepUpResetConvertibleSpec {
        face_value: T::from_f64(100.0),
        maturity: T::from_f64(2.0),
        rate: T::from_f64(0.03),
        div_yield: T::from_f64(0.01),
        credit_spread: T::from_f64(0.02),
        vol: T::from_f64(0.28),
        base_coupon_rate: T::from_f64(0.015),
        step_up_coupon_boost: boost,
        spot,
        initial_conversion_price: T::from_f64(100.0),
        reset_floor_price: T::from_f64(70.0),
        call_trigger_ratio: T::from_f64(1.15),
        reset_trigger_ratio: T::from_f64(0.9),
        call_price: T::from_f64(104.0),
        put_price: None,
        call_excursion_steps: 3,
        reset_excursion_steps: 2,
        max_reset_tiers: 3,
    }
}

#[test]
fn parisian_last_reset_hits_a_positive_floor_far_below_the_initial_strike() {
    let mut s = parisian_spec(1e-20, 0.);
    s.maturity = 1.;
    s.rate = 0.;
    s.div_yield = 0.;
    s.credit_spread = 0.;
    s.base_coupon_rate = 0.;
    s.max_reset_tiers = 1;
    s.reset_excursion_steps = 1;
    s.reset_floor_price = s.spot;
    let price = price_parisian_step_up_reset_convertible(&s, 1);
    let q = 1. / (1. + (-s.vol).exp());
    assert!((price.total_price - 200. * q).abs() < 1e-12);
}

#[test]
fn parisian_excursion_monotonicity_baseline_and_dual2() {
    let mut spec = parisian_spec(106.7, 0.03);
    spec.call_trigger_ratio = 1.05;
    spec.max_reset_tiers = 0;
    let mut previous = 0.0;
    for window in 1..=5 {
        spec.call_excursion_steps = window;
        let report = price_parisian_step_up_reset_convertible(&spec, 30);
        assert!(report.total_price >= previous - 1e-11);
        assert_eq!(report.reset_and_step_up_uplift, 0.0);
        previous = report.total_price;
    }
    spec = parisian_spec(86.3, 0.03);
    spec.call_trigger_ratio = 10.0;
    previous = f64::INFINITY;
    for window in 1..=5 {
        spec.reset_excursion_steps = window;
        let report = price_parisian_step_up_reset_convertible(&spec, 30);
        assert!(report.total_price <= previous + 1e-11);
        assert!(report.reset_and_step_up_uplift > 0.0);
        assert!(
            (report.total_price - report.debt_component - report.equity_option_component).abs()
                < 1e-12
        );
        previous = report.total_price;
    }
    let dual = parisian_spec(Dual::<2>::variable(86.3, 0), Dual::variable(0.03, 1));
    let ad = price_parisian_step_up_reset_convertible(&dual, 30);
    assert!(ad.total_price.d[0] > 0.0 && ad.total_price.d[1] > 0.0);
    assert_eq!(ad.no_reset_step_up_price.d[1], 0.0);
    assert_dual_lanes_match_fd(
        &[
            ad.total_price,
            ad.debt_component,
            ad.reset_and_step_up_uplift,
        ],
        1e-5,
        2e-6,
        false,
        |lane, bump| {
            let mut args = [86.3, 0.03];
            args[lane] += bump;
            let r = price_parisian_step_up_reset_convertible(&parisian_spec(args[0], args[1]), 30);
            [r.total_price, r.debt_component, r.reset_and_step_up_uplift]
        },
    );
}

fn parisian_path_reference(
    spec: &ParisianStepUpResetConvertibleSpec,
    steps: usize,
    n: usize,
    state: (f64, usize, usize, usize),
) -> [f64; 2] {
    let (spot, mut tier, call, reset) = state;
    let strike = |k| {
        spec.initial_conversion_price
            - (spec.initial_conversion_price - spec.reset_floor_price) * k as f64
                / spec.max_reset_tiers.max(1) as f64
    };
    let mut call = if spot >= spec.call_trigger_ratio * strike(tier) {
        (call + 1).min(spec.call_excursion_steps)
    } else {
        0
    };
    let mut reset =
        if tier < spec.max_reset_tiers && spot <= spec.reset_trigger_ratio * strike(tier) {
            reset + 1
        } else {
            0
        };
    if reset == spec.reset_excursion_steps {
        tier += 1;
        call = 0;
        reset = 0;
    }
    let dt = spec.maturity / steps as f64;
    let coupon = spec.face_value
        * (spec.base_coupon_rate
            + if tier > 0 {
                spec.step_up_coupon_boost
            } else {
                0.0
            })
        * dt;
    let conversion = spec.face_value / strike(tier) * spot;
    if n == steps {
        return if conversion >= spec.face_value + coupon {
            [conversion, 0.0]
        } else {
            [spec.face_value + coupon; 2]
        };
    }
    let u = (spec.vol * dt.sqrt()).exp();
    let p = (((spec.rate - spec.div_yield) * dt).exp() - 1.0 / u) / (u - 1.0 / u);
    let up = parisian_path_reference(spec, steps, n + 1, (spot * u, tier, call, reset));
    let down = parisian_path_reference(spec, steps, n + 1, (spot / u, tier, call, reset));
    let debt = (p * up[1] + (1.0 - p) * down[1]) * (-(spec.rate + spec.credit_spread) * dt).exp()
        + if n > 0 { coupon } else { 0.0 };
    let mut value = [
        debt + (-spec.rate * dt).exp() * (p * (up[0] - up[1]) + (1.0 - p) * (down[0] - down[1])),
        debt,
    ];
    if call == spec.call_excursion_steps && value[0] > spec.call_price.max(conversion) {
        value = if conversion >= spec.call_price {
            [conversion, 0.0]
        } else {
            [spec.call_price; 2]
        };
    }
    if let Some(put) = spec.put_price.filter(|put| *put > value[0]) {
        value = [put; 2];
    }
    if conversion > value[0] {
        value = [conversion, 0.0];
    }
    value
}

#[test]
fn parisian_matches_full_path_tree_and_observes_root_and_maturity() {
    let mut spec = parisian_spec(98.7, 0.04);
    spec.call_trigger_ratio = 1.05;
    spec.reset_trigger_ratio = 0.95;
    spec.reset_floor_price = 80.0;
    spec.vol = 0.4;
    for call_window in [1, 2, 3] {
        for reset_window in [1, 2, 3] {
            for put in [None, Some(115.0)] {
                spec.call_excursion_steps = call_window;
                spec.reset_excursion_steps = reset_window;
                spec.put_price = put;
                let expected = parisian_path_reference(&spec, 6, 0, (spec.spot, 0, 0, 0));
                let result = price_parisian_step_up_reset_convertible(&spec, 6);
                assert!((result.total_price - expected[0]).abs() < 1e-11);
                assert!((result.debt_component - expected[1]).abs() < 1e-11);
            }
        }
    }
    spec = parisian_spec(50.0, 0.04);
    spec.maturity = 1.0;
    spec.rate = 0.0;
    spec.div_yield = 0.0;
    spec.credit_spread = 0.0;
    spec.vol = 0.02;
    spec.base_coupon_rate = 0.01;
    spec.max_reset_tiers = 2;
    spec.reset_floor_price = 80.0;
    for (window, expected) in [(1, 105.0), (2, 105.0), (3, 101.0)] {
        spec.reset_excursion_steps = window;
        let report = price_parisian_step_up_reset_convertible(&spec, 1);
        assert!((report.total_price - expected).abs() < 1e-12);
        assert_eq!(report.equity_option_component, 0.0);
    }
    spec.reset_floor_price = spec.initial_conversion_price;
    spec.max_reset_tiers = 6;
    spec.call_excursion_steps = 30;
    spec.reset_excursion_steps = 30;
    let result = price_parisian_step_up_reset_convertible(&spec, 30);
    assert!(result.reset_and_step_up_uplift > 0.0);
    spec.max_reset_tiers = 0;
    assert!(
        price_parisian_step_up_reset_convertible(&spec, 120)
            .total_price
            .is_finite()
    );
}

fn bail_in_spec<T: Real>(capital: T, efficiency: T) -> BailInCapitalWaterfallSpec<T> {
    BailInCapitalWaterfallSpec {
        initial_cet1_ratio: capital,
        cet1_vol: T::from_f64(0.4),
        cet1_drift: T::from_f64(-0.03),
        risk_weighted_assets: T::from_f64(1000.0),
        maturity: T::from_f64(3.0),
        rate: T::from_f64(0.025),
        credit_spread: T::from_f64(0.01),
        mda_threshold: T::from_f64(0.09),
        at1_trigger: T::from_f64(0.065),
        ponv_trigger: T::from_f64(0.045),
        at1_notional: T::from_f64(20.0),
        at1_coupon_rate: T::from_f64(0.07),
        at1_recapitalization_efficiency: efficiency,
        at1_equity_dilution_share: T::from_f64(0.6),
        tier2_notional: T::from_f64(40.0),
        tier2_coupon_rate: T::from_f64(0.05),
        senior_mrel_notional: T::from_f64(120.0),
        senior_mrel_coupon_rate: T::from_f64(0.035),
        resolution_deadweight_loss_fraction: T::from_f64(0.3),
        allocation_rule: BailInAllocationRule::StatutoryAbsolutePriority,
    }
}

fn bail_in_components<T: Real>(r: BailInCapitalWaterfallReport<T>) -> [T; 9] {
    [
        r.at1_value,
        r.tier2_value,
        r.senior_mrel_value,
        r.common_equity_value,
        r.deadweight_loss_pv,
        r.total_capital_value,
        r.at1_trigger_probability,
        r.ponv_trigger_probability,
        r.tier2_shielding_uplift_from_at1,
    ]
}

#[test]
fn bail_in_recapitalization_shielding_priority_and_dual2() {
    let spec = bail_in_spec(0.0773, 0.63);
    let statutory = price_bail_in_capital_waterfall(&spec, 60);
    let pro_rata = price_bail_in_capital_waterfall(
        &BailInCapitalWaterfallSpec {
            allocation_rule: BailInAllocationRule::ProRataSubordinated,
            ..spec.clone()
        },
        60,
    );
    assert!(statutory.tier2_shielding_uplift_from_at1 > 0.0);
    assert!(pro_rata.tier2_shielding_uplift_from_at1 > 0.0);
    assert!(statutory.tier2_value > pro_rata.tier2_value);
    assert!(statutory.common_equity_value < pro_rata.common_equity_value);
    assert!((statutory.senior_mrel_value - pro_rata.senior_mrel_value).abs() < 1e-12);
    assert!((statutory.total_capital_value - pro_rata.total_capital_value).abs() < 1e-11);
    for rule in [
        BailInAllocationRule::StatutoryAbsolutePriority,
        BailInAllocationRule::ProRataSubordinated,
    ] {
        let mut dual = bail_in_spec(Dual::<2>::variable(0.0773, 0), Dual::variable(0.63, 1));
        dual.allocation_rule = rule;
        let ad = bail_in_components(price_bail_in_capital_waterfall(&dual, 60));
        let mut scalar = spec.clone();
        scalar.allocation_rule = rule;
        let scalar = bail_in_components(price_bail_in_capital_waterfall(&scalar, 60));
        for (a, b) in ad.iter().zip(scalar) {
            assert!((a.val() - b).abs() < 1e-10);
        }
        assert!(ad[1].d[1] > 0.0, "recapitalization must protect Tier 2");
        assert_dual_lanes_match_fd(&ad, 1e-6, 2e-4, false, |lane, bump| {
            let mut args = [0.0773, 0.63];
            args[lane] += bump;
            let mut s = bail_in_spec(args[0], args[1]);
            s.allocation_rule = rule;
            bail_in_components(price_bail_in_capital_waterfall(&s, 60))
        });
    }
    let no_recap = price_bail_in_capital_waterfall(&bail_in_spec(0.0773, 0.0), 60);
    assert_eq!(no_recap.tier2_shielding_uplift_from_at1, 0.0);
    assert!(
        (statutory.tier2_value - no_recap.tier2_value - statutory.tier2_shielding_uplift_from_at1)
            .abs()
            < 1e-12
    );
    assert!(statutory.ponv_trigger_probability < no_recap.ponv_trigger_probability);
    let mut rescue = bail_in_spec(0.04, 0.8);
    rescue.cet1_vol = 0.01;
    let rescued = price_bail_in_capital_waterfall(&rescue, 200);
    assert_eq!(rescued.at1_trigger_probability, 1.0);
    assert!(rescued.ponv_trigger_probability < 1.0);
    assert!(rescued.tier2_shielding_uplift_from_at1 > 0.0);
}

#[test]
fn bail_in_immediate_resolution_conserves_capital_exactly() {
    for rule in [
        BailInAllocationRule::StatutoryAbsolutePriority,
        BailInAllocationRule::ProRataSubordinated,
    ] {
        for efficiency in [0.0, 0.6, 1.0] {
            for loss in [0.0, 0.2, 1.0] {
                let mut s = bail_in_spec(0.02, efficiency);
                s.allocation_rule = rule;
                s.resolution_deadweight_loss_fraction = loss;
                let r = price_bail_in_capital_waterfall(&s, 3);
                let buffer =
                    s.initial_cet1_ratio * s.risk_weighted_assets + efficiency * s.at1_notional;
                let gross = s.senior_mrel_notional + s.tier2_notional + buffer;
                let net = (1.0 - loss) * gross;
                let senior = net.min(s.senior_mrel_notional);
                let tier2 = match rule {
                    BailInAllocationRule::StatutoryAbsolutePriority => {
                        (net - senior).min(s.tier2_notional)
                    }
                    BailInAllocationRule::ProRataSubordinated => {
                        ((net - senior) * s.tier2_notional / (s.tier2_notional + buffer))
                            .min(s.tier2_notional)
                    }
                };
                let equity = net - senior - tier2;
                assert!((r.senior_mrel_value - senior).abs() < 1e-12);
                assert!((r.tier2_value - tier2).abs() < 1e-12);
                assert!((r.at1_value - s.at1_equity_dilution_share * equity).abs() < 1e-12);
                assert!(
                    (r.common_equity_value - (1.0 - s.at1_equity_dilution_share) * equity).abs()
                        < 1e-12
                );
                assert!(
                    (r.deadweight_loss_pv - loss * gross - (1.0 - efficiency) * s.at1_notional)
                        .abs()
                        < 1e-12
                );
                let initial_capital = s.at1_notional
                    + s.tier2_notional
                    + s.senior_mrel_notional
                    + s.initial_cet1_ratio * s.risk_weighted_assets;
                assert!(
                    (r.total_capital_value + r.deadweight_loss_pv - initial_capital).abs() < 1e-12
                );
                assert_eq!(r.at1_trigger_probability, 1.0);
                assert_eq!(r.ponv_trigger_probability, 1.0);
            }
        }
    }
}

#[test]
fn bail_in_discounted_conservation_mda_and_probabilities() {
    let base = bail_in_spec(0.0773, 0.63);
    let reference = price_bail_in_capital_waterfall(&base, 40);
    let conserved = reference.total_capital_value + reference.deadweight_loss_pv;
    for rule in [
        BailInAllocationRule::StatutoryAbsolutePriority,
        BailInAllocationRule::ProRataSubordinated,
    ] {
        for loss in [0.0, 0.3, 1.0] {
            for (dilution, mda) in [(0.0, 0.065), (0.6, 0.09), (1.0, 0.5)] {
                let s = BailInCapitalWaterfallSpec {
                    allocation_rule: rule,
                    resolution_deadweight_loss_fraction: loss,
                    at1_equity_dilution_share: dilution,
                    mda_threshold: mda,
                    ..base.clone()
                };
                let r = price_bail_in_capital_waterfall(&s, 40);
                assert!((r.total_capital_value + r.deadweight_loss_pv - conserved).abs() < 1e-10);
                assert!((0.0..=1.0).contains(&r.at1_trigger_probability));
                assert!((0.0..=r.at1_trigger_probability).contains(&r.ponv_trigger_probability));
            }
        }
    }
    let risky = price_bail_in_capital_waterfall(
        &BailInCapitalWaterfallSpec {
            credit_spread: 0.2,
            ..base.clone()
        },
        40,
    );
    assert_eq!(
        risky.at1_trigger_probability,
        reference.at1_trigger_probability
    );
    assert_eq!(
        risky.ponv_trigger_probability,
        reference.ponv_trigger_probability
    );
    assert!(risky.total_capital_value < reference.total_capital_value);

    // Far from both barriers, only ownership of AT1 coupons changes at MDA.
    let mut s = bail_in_spec(0.15, 0.63);
    s.cet1_vol = 0.01;
    s.maturity = 1.0;
    for steps in [1, 5] {
        s.mda_threshold = 0.09;
        let paid = price_bail_in_capital_waterfall(&s, steps);
        s.mda_threshold = 0.5;
        let cancelled = price_bail_in_capital_waterfall(&s, steps);
        let df = (-(s.rate + s.credit_spread) / steps as f64).exp();
        let coupon_pv = s.at1_notional * s.at1_coupon_rate / steps as f64
            * (1..=steps).map(|k| df.powi(k as i32)).sum::<f64>();
        assert_eq!(paid.at1_trigger_probability, 0.0);
        assert_eq!(paid.ponv_trigger_probability, 0.0);
        assert!(
            (paid.at1_value - s.at1_notional * df.powi(steps as i32) - coupon_pv).abs() < 1e-11
        );
        assert!((paid.at1_value - cancelled.at1_value - coupon_pv).abs() < 1e-11);
        assert!(
            (cancelled.common_equity_value - paid.common_equity_value - coupon_pv).abs() < 1e-11
        );
        assert!((paid.total_capital_value - cancelled.total_capital_value).abs() < 1e-11);
    }
}

#[test]
fn cycle3_goal2_invalid_inputs_are_rejected() {
    let cross = cross_currency_spec(90.7, 1.1, 0.2);
    for steps in [0, 151] {
        assert!(
            std::panic::catch_unwind(|| price_cross_currency_convertible_2d(&cross, steps))
                .is_err()
        );
    }
    let cross_mutations: &[fn(&mut CrossCurrencyConvertibleSpec)] = &[
        |s| s.face_value = 0.0,
        |s| s.maturity = -1.0,
        |s| s.foreign_spot = f64::NAN,
        |s| s.equity_vol = 0.0,
        |s| s.conversion_ratio = -1.0,
        |s| s.fx_spot_dom_per_for = 0.0,
        |s| s.fx_vol = -0.1,
        |s| s.credit_spread = -0.1,
        |s| s.coupon_rate = f64::INFINITY,
        |s| s.domestic_rate = f64::NAN,
        |s| s.foreign_rate = f64::INFINITY,
        |s| s.div_yield = f64::NEG_INFINITY,
        |s| s.eq_fx_correlation = 1.0,
        |s| s.eq_fx_correlation = f64::NAN,
        |s| s.call_price = Some(0.0),
        |s| s.put_price = Some(f64::INFINITY),
        |s| s.mode = CrossCurrencyConvertibleMode::QuantoFixedFx { fixed_fx_rate: 0.0 },
        |s| {
            s.mode = CrossCurrencyConvertibleMode::CompositeStochasticFx {
                fx_floor: Some(0.0),
                fx_cap: None,
            }
        },
        |s| {
            s.mode = CrossCurrencyConvertibleMode::CompositeStochasticFx {
                fx_floor: None,
                fx_cap: Some(-1.0),
            }
        },
        |s| {
            s.mode = CrossCurrencyConvertibleMode::CompositeStochasticFx {
                fx_floor: Some(1.2),
                fx_cap: Some(1.1),
            }
        },
        |s| s.domestic_rate = 10.0,
    ];
    assert_rejects_mutations(&cross, cross_mutations, |s| {
        panics(|| price_cross_currency_convertible_2d(s, 2))
    });
    let parisian = parisian_spec(86.3, 0.03);
    for steps in [0, 121] {
        assert!(
            std::panic::catch_unwind(|| price_parisian_step_up_reset_convertible(&parisian, steps))
                .is_err()
        );
    }
    let parisian_mutations: &[fn(&mut ParisianStepUpResetConvertibleSpec)] = &[
        |s| s.call_excursion_steps = 0,
        |s| s.call_excursion_steps = 31,
        |s| s.reset_excursion_steps = 0,
        |s| s.reset_excursion_steps = 31,
        |s| s.max_reset_tiers = 7,
        |s| s.face_value = 0.0,
        |s| s.maturity = f64::INFINITY,
        |s| s.vol = 0.0,
        |s| s.spot = f64::NAN,
        |s| s.initial_conversion_price = 0.0,
        |s| s.reset_floor_price = 0.0,
        |s| s.reset_floor_price = 101.0,
        |s| s.call_trigger_ratio = 1.0,
        |s| s.reset_trigger_ratio = 0.0,
        |s| s.reset_trigger_ratio = 1.0,
        |s| s.call_price = -1.0,
        |s| s.put_price = Some(f64::NAN),
        |s| s.rate = f64::NAN,
        |s| s.div_yield = f64::INFINITY,
        |s| s.credit_spread = -0.1,
        |s| s.base_coupon_rate = -0.01,
        |s| s.step_up_coupon_boost = -0.01,
        |s| s.rate = 10.0,
    ];
    assert_rejects_mutations(&parisian, parisian_mutations, |s| {
        panics(|| price_parisian_step_up_reset_convertible(s, 2))
    });
    let bail_in = bail_in_spec(0.0773, 0.63);
    for steps in [0, 201] {
        assert!(
            std::panic::catch_unwind(|| price_bail_in_capital_waterfall(&bail_in, steps)).is_err()
        );
    }
    let bail_in_mutations: &[fn(&mut BailInCapitalWaterfallSpec)] = &[
        |s| s.initial_cet1_ratio = 0.0,
        |s| s.cet1_vol = 0.0,
        |s| s.cet1_drift = f64::NAN,
        |s| s.risk_weighted_assets = -1.0,
        |s| s.maturity = 0.0,
        |s| s.rate = f64::INFINITY,
        |s| s.credit_spread = -0.1,
        |s| s.ponv_trigger = 0.0,
        |s| s.ponv_trigger = s.at1_trigger,
        |s| s.at1_trigger = s.mda_threshold + 0.01,
        |s| s.mda_threshold = f64::INFINITY,
        |s| s.at1_notional = 0.0,
        |s| s.tier2_notional = 0.0,
        |s| s.senior_mrel_notional = 0.0,
        |s| s.at1_coupon_rate = -0.01,
        |s| s.tier2_coupon_rate = f64::NAN,
        |s| s.senior_mrel_coupon_rate = -0.01,
        |s| s.at1_recapitalization_efficiency = -0.1,
        |s| s.at1_recapitalization_efficiency = 1.1,
        |s| s.at1_equity_dilution_share = -0.1,
        |s| s.at1_equity_dilution_share = f64::NAN,
        |s| s.resolution_deadweight_loss_fraction = 1.1,
    ];
    assert_rejects_mutations(&bail_in, bail_in_mutations, |s| {
        panics(|| price_bail_in_capital_waterfall(s, 2))
    });
}

#[test]
fn adversarial_step_coupons_match_discounted_cash_flows() {
    for steps in [1, 4, 17] {
        let mut basket = dual_listed_spec(1e-8, 1e-8, 0.0);
        basket.maturity = 1.0;
        basket.call_price = None;
        basket.put_price = None;
        let cash_price = |face: f64, rate: f64, coupon_rate: f64| {
            let dt = 1.0 / steps as f64;
            face * (-rate).exp()
                + face
                    * coupon_rate
                    * dt
                    * (1..=steps)
                        .map(|k| (-rate * dt * k as f64).exp())
                        .sum::<f64>()
        };
        let result = price_dual_listed_basket_convertible_2d(&basket, steps);
        let expected = cash_price(
            basket.face_value,
            basket.rate + basket.credit_spread,
            basket.coupon_rate,
        );
        assert!((result.total_price - expected).abs() < 1e-10);
        assert!((result.debt_component - expected).abs() < 1e-10);
        assert!((result.single_leg_1_price - expected).abs() < 1e-10);
        assert!((result.single_leg_2_price - expected).abs() < 1e-10);
        let mut fx = cross_currency_spec(1e-8, 1.1, 0.0);
        fx.maturity = 1.0;
        fx.call_price = None;
        fx.put_price = None;
        for mode in [
            fx.mode,
            CrossCurrencyConvertibleMode::QuantoFixedFx { fixed_fx_rate: 1.1 },
        ] {
            fx.mode = mode;
            let result = price_cross_currency_convertible_2d(&fx, steps);
            let expected = cash_price(
                fx.face_value,
                fx.domestic_rate + fx.credit_spread,
                fx.coupon_rate,
            );
            assert!((result.total_price - expected).abs() < 1e-10);
            assert!((result.debt_component - expected).abs() < 1e-10);
        }
        let mut parisian = parisian_spec(1e-8, 0.0);
        parisian.maturity = 1.0;
        parisian.max_reset_tiers = 0;
        parisian.put_price = None;
        let result = price_parisian_step_up_reset_convertible(&parisian, steps);
        let expected = cash_price(
            parisian.face_value,
            parisian.rate + parisian.credit_spread,
            parisian.base_coupon_rate,
        );
        assert!((result.total_price - expected).abs() < 1e-10);
        assert!((result.debt_component - expected).abs() < 1e-10);
    }
}

#[test]
fn adversarial_quanto_is_one_dimensional_with_moment_matched_carry() {
    for fx_vol in [0.0, 1e-12, 0.2] {
        let mut spec = cross_currency_spec(90.7, 1.1, 0.35);
        spec.maturity = 1.0;
        spec.fx_vol = fx_vol;
        if fx_vol == 1e-12 {
            spec.domestic_rate = spec.foreign_rate;
        }
        spec.coupon_rate = 0.0;
        spec.mode = CrossCurrencyConvertibleMode::QuantoFixedFx { fixed_fx_rate: 1.2 };
        let dt = spec.maturity / 12.0;
        let (ps, _, _) = cross_currency_reference_law(&spec, dt);
        let up = (spec.equity_vol * dt.sqrt()).exp();
        let stock_carry = (ps * up + (1.0 - ps) / up).ln() / dt;
        let reference = NoticePeriodConvertibleSpec {
            bond: ConvertibleBondSpec {
                spot: spec.foreign_spot,
                conversion_ratio: spec.conversion_ratio * 1.2,
                face_value: spec.face_value,
                coupon_rate: 0.0,
                coupon_times: vec![],
                maturity: spec.maturity,
                rate: spec.domestic_rate,
                div_yield: spec.domestic_rate - stock_carry,
                credit_spread: spec.credit_spread,
                vol: spec.equity_vol,
                call_price: None,
                put_price: None,
            },
            notice_period: 0.0,
            soft_call_trigger_spot: 130.0,
            dividend_time: None,
            dividend_amount: 0.0,
        };
        let expected = price_convertible_bond_with_notice_shout(&reference, 12, 12);
        let result = price_cross_currency_convertible_2d(&spec, 12);
        assert!((result.total_price - expected.total_price).abs() < 1e-10);
        assert!((result.debt_component - expected.bond_floor).abs() < 1e-10);
        spec.fx_spot_dom_per_for = 3.0;
        assert_eq!(price_cross_currency_convertible_2d(&spec, 12), result);
    }
    // The auxiliary FX law must be feasible even for a fixed-FX payoff.
    for mode in [
        CrossCurrencyConvertibleMode::QuantoFixedFx { fixed_fx_rate: 1.2 },
        CrossCurrencyConvertibleMode::CompositeStochasticFx {
            fx_floor: None,
            fx_cap: None,
        },
    ] {
        let mut spec = cross_currency_spec(90.7, 1.1, 0.35);
        spec.mode = mode;
        spec.fx_vol = 1e-12;
        assert!(
            std::panic::catch_unwind(|| price_cross_currency_convertible_2d(&spec, 12)).is_err()
        );
        spec.fx_vol = 0.2;
        spec.foreign_rate = spec.domestic_rate;
        spec.div_yield = 2.0;
        assert!(
            std::panic::catch_unwind(|| price_cross_currency_convertible_2d(&spec, 12)).is_err()
        );
    }
}

#[test]
fn adversarial_pledge_pre_dividend_conversion_precedes_certain_liquidation() {
    let mut spec = lattice_pledge(100.0, 0.0, 1.0);
    spec.bond.maturity = 1.0;
    spec.bond.rate = -0.2;
    spec.bond.div_yield = -0.1;
    spec.bond.conversion_ratio = 2.0;
    spec.bond.coupon_rate = 0.0;
    spec.bond.coupon_times.clear();
    spec.bond.call_price = None;
    spec.bond.put_price = None;
    spec.pledged_shares = 1.0;
    spec.escrow_cash = 0.0;
    spec.maintenance_coverage = 0.95;
    spec.replenishment_coverage = 1.0;
    spec.replenishment_probability = 0.0;
    spec.dividend_step = Some(1);
    let expected = 200.0 * 0.1_f64.exp();
    for result in [
        price_exchangeable_bond_pledge_tree(&spec, 1),
        price_exchangeable_bond_pledge_lattice(
            &spec,
            &ExchangeableBondPledgeLatticeConfig {
                steps: 1,
                escrow_buckets: 8,
            },
        ),
    ] {
        assert!((result.total_price - expected).abs() < 1e-10, "{result:?}");
        assert_eq!(result.bond_floor, 0.0);
        assert_eq!(result.liquidation_probability, 0.0);
        assert_eq!(result.expected_replenishment_pv, 0.0);
    }
}

#[test]
fn adversarial_coco_outward_drift_boundaries_preserve_constant_claims() {
    for (equity_carry, capital_drift) in [(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)] {
        let mut spec = coupled_coco_spec(10.0);
        spec.maturity = 1.0;
        spec.rate = 0.0;
        spec.div_yield = -equity_carry;
        spec.credit_spread = 0.0;
        spec.vol = 0.0;
        spec.cet1_equity_beta = 0.0;
        spec.cet1_drift = capital_drift;
        spec.cet1_trigger = 0.0;
        spec.mda_threshold = 0.0;
        spec.lower_strike = 1e-6;
        spec.upper_strike = 1e6;
        spec.collar = MandatoryLatticeCollar::Decs;
        spec.coupon_rate = 0.02;
        spec.coupon_times = vec![1.0];
        let config = CoupledCoCoMandatoryPdeConfig {
            spot_nodes: 9,
            cet1_nodes: 9,
            time_steps: 2,
            cet1_mean_reversion_speed: 0.0,
            ..coco_pde_config(0.0)
        };
        let result = price_coupled_coco_mandatory_adi_pde(&spec, &config);
        assert!(
            (result.total_price - spec.face_value * 1.02).abs() < 1e-10,
            "{result:?}"
        );
        assert_eq!(result.trigger_probability, 0.0);
    }
}

fn jump_spec<T: Real>(spot: T, volatility: T, intensity: T) -> JumpDiffusionConvertibleSpec<T> {
    JumpDiffusionConvertibleSpec {
        spot,
        volatility,
        jump_intensity: intensity,
        risk_free_rate: T::from_f64(0.03),
        dividend_yield: T::zero(),
        base_hazard_rate: T::from_f64(0.025),
        hazard_elasticity: T::zero(),
        jump_to_default_intensity: T::zero(),
        recovery_rate: T::zero(),
        jump_distribution: JumpDistributionSpec::MertonLognormal {
            mean_log_jump: T::from_f64(-0.12),
            std_log_jump: T::from_f64(0.3),
        },
        par: T::from_f64(100.0),
        coupon_rate: T::zero(),
        coupon_frequency: 2,
        maturity: 1.5,
        conversion_ratio: T::one(),
        call_price: None,
        put_price: None,
        spot_nodes: if cfg!(debug_assertions) { 81 } else { 301 },
        time_steps: if cfg!(debug_assertions) { 60 } else { 180 },
    }
}

fn jump_components<T: Real>(r: JumpDiffusionConvertibleResult<T>) -> [T; 5] {
    [
        r.total_value,
        r.cash_bond_component,
        r.equity_component,
        r.straight_bond_floor,
        r.jump_convexity_uplift,
    ]
}

// Conditional on N jumps, a lognormal call with shifted spot and total variance.
fn merton_call_series(s: &JumpDiffusionConvertibleSpec<f64>, strike: f64) -> f64 {
    let JumpDistributionSpec::MertonLognormal {
        mean_log_jump: mean,
        std_log_jump: std,
    } = s.jump_distribution
    else {
        unreachable!()
    };
    let kappa = (mean + 0.5 * std * std).exp() - 1.0;
    let mut probability = (-s.jump_intensity * s.maturity).exp();
    let mut value = 0.0;
    for n in 0..=25 {
        let spot = s.spot
            * (-s.jump_intensity * kappa * s.maturity + n as f64 * (mean + 0.5 * std * std)).exp();
        let volatility = (s.volatility * s.volatility + n as f64 * std * std / s.maturity).sqrt();
        let call = if strike == 0.0 {
            spot * (-s.dividend_yield * s.maturity).exp()
        } else {
            ql_vol::black_scholes_price(
                spot,
                strike,
                volatility,
                s.maturity,
                s.risk_free_rate,
                s.dividend_yield,
                true,
            )
        };
        value += probability * call;
        probability *= s.jump_intensity * s.maturity / (n + 1) as f64;
    }
    value
}

#[test]
fn jump_pide_diffusion_limit_matches_tf_lattice() {
    let mut s = jump_spec(91.7, 0.22, 0.0);
    s.coupon_rate = 0.03;
    s.spot_nodes = if cfg!(debug_assertions) { 331 } else { 401 };
    s.time_steps = if cfg!(debug_assertions) { 120 } else { 300 };
    let tree_steps = 900;
    let tree = ConvertibleBondSpec {
        spot: s.spot,
        conversion_ratio: s.conversion_ratio,
        face_value: s.par,
        coupon_rate: s.coupon_rate,
        coupon_times: vec![0.5, 1.0, 1.5],
        maturity: s.maturity,
        rate: s.risk_free_rate,
        div_yield: s.dividend_yield,
        credit_spread: s.base_hazard_rate,
        vol: s.volatility,
        call_price: None,
        put_price: None,
    };
    let r = price_jump_diffusion_convertible_pide(&s).unwrap();
    let reference = price_convertible_bond_tf(&tree, tree_steps);
    let total_tolerance = 0.1;
    let cash_tolerance = 1.0;
    assert!(
        (r.total_value - reference.0).abs() < total_tolerance,
        "PIDE {r:?}, lattice {reference:?}"
    );
    assert!(
        (r.cash_bond_component - reference.1).abs() < cash_tolerance,
        "{r:?} {reference:?}"
    );
    assert_eq!(r.jump_convexity_uplift, 0.0);
    assert!((r.total_value - r.cash_bond_component - r.equity_component).abs() < 1e-12);
    assert!(r.total_value >= r.straight_bond_floor && r.cash_bond_component >= 0.0);
    if cfg!(debug_assertions) {
        s.spot_nodes = 151;
        s.time_steps = 80;
    }
    let call_put_tree_steps = if cfg!(debug_assertions) {
        300
    } else {
        tree_steps
    };
    for (call, put) in [(Some(105.0), None), (None, Some(99.0))] {
        s.call_price = call;
        s.put_price = put;
        let tree = ConvertibleBondSpec {
            call_price: call,
            put_price: put,
            ..tree.clone()
        };
        let r = price_jump_diffusion_convertible_pide(&s).unwrap();
        let reference = price_convertible_bond_tf(&tree, call_put_tree_steps);
        assert!(
            (r.total_value - reference.0).abs() < total_tolerance,
            "PIDE {r:?}, lattice {reference:?}"
        );
    }
}

#[test]
fn jump_pide_clean_exercise_retains_accrued_coupons() {
    let mut s = jump_spec(100.0, 1e-8, 0.0);
    s.risk_free_rate = 0.05;
    s.base_hazard_rate = 0.0;
    s.conversion_ratio = 0.0;
    s.coupon_rate = 0.1;
    s.maturity = 1.0;
    s.call_price = Some(105.0);
    s.spot_nodes = 5;
    for frequency in [1, 2] {
        s.coupon_frequency = frequency;
        let expected = if frequency == 1 {
            110.0 * (-0.05_f64).exp()
        } else {
            5.0 * (-0.025_f64).exp() + 105.0 * (-0.05_f64).exp()
        };
        for steps in [2, 100] {
            s.time_steps = steps;
            let r = price_jump_diffusion_convertible_pide(&s).unwrap();
            assert!(
                (r.total_value - expected).abs() < 5e-3,
                "{frequency} {steps}: {r:?}"
            );
            assert!((r.cash_bond_component - expected).abs() < 5e-3);
            assert!((r.straight_bond_floor - expected).abs() < 1e-9);
            assert_eq!(r.equity_component, 0.0);
            let tree = ConvertibleBondSpec {
                spot: s.spot,
                conversion_ratio: 0.0,
                face_value: s.par,
                coupon_rate: s.coupon_rate,
                coupon_times: (1..=frequency)
                    .map(|k| k as f64 / frequency as f64)
                    .collect(),
                maturity: s.maturity,
                rate: s.risk_free_rate,
                div_yield: 0.0,
                credit_spread: 0.0,
                vol: 0.0,
                call_price: s.call_price,
                put_price: None,
            };
            assert!((price_convertible_bond_tf(&tree, steps).0 - expected).abs() < 1e-9);
        }
    }
    // With one requested step, the Rannacher midpoint is t=0.5. At 6%,
    // 107 dirty exceeds continuation there, but its PV still exceeds 102 at t=0.
    s.risk_free_rate = 0.06;
    s.call_price = None;
    s.put_price = Some(102.0);
    for (frequency, steps, expected) in [
        (1, 1, 107.0 * (-0.03_f64).exp()),
        // Four coupons merge at maturity on this requested grid.
        (4, 1, 107.0 * (-0.03_f64).exp()),
        (2, 2, 5.0 * (-0.03_f64).exp() + 104.5 * (-0.045_f64).exp()),
        // Two coupons merge at t=0.5; the last period accrues only 10/3.
        (
            3,
            2,
            (20.0 / 3.0) * (-0.03_f64).exp() + (102.0 + 5.0 / 3.0) * (-0.045_f64).exp(),
        ),
    ] {
        s.coupon_frequency = frequency;
        s.time_steps = steps;
        let r = price_jump_diffusion_convertible_pide(&s).unwrap();
        assert!(
            (r.total_value - expected).abs() < 1e-9,
            "{frequency} {steps}: {r:?} != {expected}"
        );
        assert!((r.cash_bond_component - expected).abs() < 1e-9);
        assert_eq!(r.equity_component, 0.0);
    }
    s.call_price = Some(90.0);
    for (ratio, total, cash) in [(0.0, 102.0, 102.0), (1.5, 150.0, 0.0)] {
        s.conversion_ratio = ratio;
        let r = price_jump_diffusion_convertible_pide(&s).unwrap();
        assert_eq!(r.total_value, total); // call -> put -> conversion
        assert_eq!(r.cash_bond_component, cash);
    }
}

#[test]
fn jump_pide_merton_series_and_zero_strike_equity() {
    let mut s = jump_spec(80.3, 0.19, 0.45);
    s.base_hazard_rate = 0.0;
    s.spot_nodes = if cfg!(debug_assertions) { 101 } else { 501 };
    s.time_steps = if cfg!(debug_assertions) { 60 } else { 300 };
    let r = price_jump_diffusion_convertible_pide(&s).unwrap();
    let bond = s.par * (-s.risk_free_rate * s.maturity).exp();
    let call = merton_call_series(&s, s.par / s.conversion_ratio);
    assert!(
        (r.total_value - bond - s.conversion_ratio * call).abs() < 5e-2,
        "PIDE {r:?}, discounted par {bond}, Merton call {call}"
    );
    assert!((r.straight_bond_floor - bond).abs() < 1e-9);
    // There is no strike field: par=0 is specifically the zero-strike warrant.
    s.par = 0.0;
    let r = price_jump_diffusion_convertible_pide(&s).unwrap();
    assert!(
        (r.total_value - merton_call_series(&s, 0.0)).abs() < 5e-2,
        "{r:?}"
    );
    assert_eq!(r.cash_bond_component, 0.0);
    assert_eq!(r.straight_bond_floor, 0.0);
    assert!(r.jump_convexity_uplift.abs() < 5e-2);
    // Very heavy positive tails exercise the analytic infinite-bin moment.
    s.jump_distribution = JumpDistributionSpec::KouDoubleExponential {
        prob_up: 0.2,
        eta_up: 1.5,
        eta_down: 4.0,
    };
    let r = price_jump_diffusion_convertible_pide(&s).unwrap();
    assert!(
        (r.total_value - s.spot).abs() < 5e-2,
        "Kou martingale {r:?}"
    );
}

#[test]
fn jump_pide_kou_convexity_and_default_credit_spread() {
    let mut s = jump_spec(72.4, 0.18, 0.4);
    s.jump_distribution = JumpDistributionSpec::KouDoubleExponential {
        prob_up: 0.6,
        eta_up: 4.0,
        eta_down: 4.0,
    };
    let ordinary = price_jump_diffusion_convertible_pide(&s).unwrap();
    assert!(ordinary.jump_convexity_uplift > 0.1, "{ordinary:?}");
    s.jump_to_default_intensity = 0.08;
    let defaultable = price_jump_diffusion_convertible_pide(&s).unwrap();
    assert!(
        defaultable.total_value < ordinary.total_value,
        "{ordinary:?} {defaultable:?}"
    );
    let spread = |r: JumpDiffusionConvertibleResult<f64>| {
        -(r.straight_bond_floor / s.par).ln() / s.maturity - s.risk_free_rate
    };
    assert!(spread(defaultable) > spread(ordinary));
    assert!((spread(defaultable) - s.base_hazard_rate - s.jump_to_default_intensity).abs() < 1e-10);
    // All-down and all-up distributions remain normalized, including AD endpoints.
    for p in [0.0, 0.5, 1.0] {
        s.jump_distribution = JumpDistributionSpec::KouDoubleExponential {
            prob_up: p,
            eta_up: 5.0,
            eta_down: 5.0,
        };
        let r = price_jump_diffusion_convertible_pide(&s).unwrap();
        assert!(r.jump_convexity_uplift > 0.0, "p={p}: {r:?}");
    }
}

#[test]
fn jump_pide_exact_straight_recovery_and_grid_edges() {
    for (rate, h0, jtd, recovery) in [
        (0.03, 0.02, 0.07, 0.4),
        (-0.05, 0.02, 0.03, 0.6),
        (0.0, 0.0, 0.0, 0.0),
    ] {
        let mut s = jump_spec(90.0, 0.0, 0.3);
        s.conversion_ratio = 0.0;
        s.risk_free_rate = rate;
        s.base_hazard_rate = h0;
        s.jump_to_default_intensity = jtd;
        s.recovery_rate = recovery;
        s.coupon_rate = 0.04;
        s.maturity = 1.25;
        s.spot_nodes = 6;
        s.time_steps = 5;
        let hazard = h0 + jtd;
        let risky_rate: f64 = rate + hazard;
        let recovery_annuity = if risky_rate.abs() < 1e-14 {
            s.maturity
        } else {
            -(-risky_rate * s.maturity).exp_m1() / risky_rate
        };
        let mut expected =
            s.par * (-risky_rate * s.maturity).exp() + hazard * recovery * s.par * recovery_annuity;
        for (time, accrual) in [(0.5, 0.5), (1.0, 0.5), (1.25, 0.25)] {
            expected += s.par * s.coupon_rate * accrual * (-risky_rate * time).exp();
        }
        let r = price_jump_diffusion_convertible_pide(&s).unwrap();
        assert!(
            (r.total_value - expected).abs() < 1e-10,
            "{r:?} expected {expected}"
        );
        assert_eq!(r.equity_component, 0.0);
        assert!((r.total_value - r.straight_bond_floor).abs() < 1e-12);
        assert!(r.jump_convexity_uplift.abs() < 1e-10);
    }
    let mut s = jump_spec(120.0, 0.0, 0.0);
    s.spot_nodes = 5;
    s.time_steps = 1;
    s.maturity = 0.0;
    let r = price_jump_diffusion_convertible_pide(&s).unwrap();
    assert_eq!(r.total_value, 120.0);
    assert_eq!(r.cash_bond_component, 0.0);
    s.maturity = 0.1;
    s.call_price = Some(90.0);
    let r = price_jump_diffusion_convertible_pide(&s).unwrap();
    assert_eq!(r.total_value, 120.0);
    assert_eq!(r.cash_bond_component, 0.0);
    s.spot = 50.0;
    s.call_price = None;
    s.put_price = Some(130.0);
    assert_eq!(
        price_jump_diffusion_convertible_pide(&s)
            .unwrap()
            .total_value,
        130.0
    );
}

#[test]
fn jump_pide_dual_matches_finite_differences() {
    type D = Dual<3>;
    for case in 0..3 {
        let kou = case == 1;
        let mut s = jump_spec(83.7, 0.23, 0.37);
        s.hazard_elasticity = 0.6;
        s.recovery_rate = 0.35;
        s.jump_to_default_intensity = 0.035;
        s.coupon_rate = 0.02;
        s.spot_nodes = if cfg!(debug_assertions) { 41 } else { 101 };
        s.time_steps = if cfg!(debug_assertions) { 24 } else { 60 };
        let mut d = jump_spec(
            D::variable(s.spot, 0),
            D::variable(s.volatility, 1),
            D::variable(s.jump_intensity, 2),
        );
        d.hazard_elasticity = D::from_value(s.hazard_elasticity);
        d.recovery_rate = D::from_value(s.recovery_rate);
        d.jump_to_default_intensity = D::from_value(s.jump_to_default_intensity);
        d.coupon_rate = D::from_value(s.coupon_rate);
        d.spot_nodes = s.spot_nodes;
        d.time_steps = s.time_steps;
        if kou {
            s.jump_distribution = JumpDistributionSpec::KouDoubleExponential {
                prob_up: 0.55,
                eta_up: 4.3,
                eta_down: 5.1,
            };
            d.jump_distribution = JumpDistributionSpec::KouDoubleExponential {
                prob_up: D::from_value(0.55),
                eta_up: D::from_value(4.3),
                eta_down: D::from_value(5.1),
            };
        }
        if case == 2 {
            s.call_price = Some(105.0);
            d.call_price = Some(D::from_value(105.0));
        }
        let ad = jump_components(price_jump_diffusion_convertible_pide(&d).unwrap());
        let plain = jump_components(price_jump_diffusion_convertible_pide(&s).unwrap());
        for m in 0..5 {
            assert!((ad[m].val - plain[m]).abs() < 1e-10);
        }
        assert_dual_lanes_match_fd(&ad, 1e-5, 2e-4, false, |lane, shift| {
            let mut b = s;
            match lane {
                0 => b.spot += shift,
                1 => b.volatility += shift,
                _ => b.jump_intensity += shift,
            }
            jump_components(price_jump_diffusion_convertible_pide(&b).unwrap())
        });
    }
}

#[test]
fn jump_pide_single_lane_delta_vega_intensity_and_gamma() {
    fn spec<T: Real>(inputs: [T; 3], kou: bool) -> JumpDiffusionConvertibleSpec<T> {
        let mut s = jump_spec(inputs[0], inputs[1], inputs[2]);
        s.hazard_elasticity = T::from_f64(0.6);
        s.recovery_rate = T::from_f64(0.35);
        s.jump_to_default_intensity = T::from_f64(0.035);
        s.coupon_rate = T::from_f64(0.02);
        s.call_price = Some(T::from_f64(105.0));
        s.spot_nodes = if cfg!(debug_assertions) { 41 } else { 101 };
        s.time_steps = if cfg!(debug_assertions) { 24 } else { 60 };
        if kou {
            s.jump_distribution = JumpDistributionSpec::KouDoubleExponential {
                prob_up: T::from_f64(0.55),
                eta_up: T::from_f64(4.3),
                eta_down: T::from_f64(5.1),
            };
        }
        s
    }
    let inputs = [83.7, 0.23, 0.37];
    for kou in [false, true] {
        let evaluate = |inputs| {
            jump_components(price_jump_diffusion_convertible_pide(&spec(inputs, kou)).unwrap())
        };
        let plain = evaluate(inputs);
        let bump = |lane: usize, h| {
            let mut bumped = inputs;
            bumped[lane] += h;
            evaluate(bumped)
        };
        for lane in 0..3 {
            let mut d = inputs.map(Dual::<1>::from_value);
            d[lane] = Dual::variable(inputs[lane], 0);
            let ad = jump_components(price_jump_diffusion_convertible_pide(&spec(d, kou)).unwrap());
            for m in 0..5 {
                assert!((ad[m].val - plain[m]).abs() < 1e-10);
            }
            assert_dual_lanes_match_fd(&ad, 1e-5, 2e-4, false, |_, h| bump(lane, h));
            assert!(ad[0].d[0].abs() > 1e-4, "vacuous sensitivity: {ad:?}");
        }
        let mut d = inputs.map(Dual2::<1>::from_value);
        d[0] = Dual2::variable(inputs[0], 0);
        let ad = jump_components(price_jump_diffusion_convertible_pide(&spec(d, kou)).unwrap());
        // The call-aligned mesh moves with spot, so gamma is nonzero even
        // while discrete exercise/index choices stay fixed under these bumps.
        assert!(ad[0].d2[0][0].abs() > 1e-4, "vacuous gamma: {ad:?}");
        for m in 0..5 {
            assert!((ad[m].val - plain[m]).abs() < 1e-10);
        }
        for h in [2e-3, 1e-3] {
            assert_dual2_hessian_matches_fd(&ad, &plain, [inputs[0]], [h], [2e-4, 2e-5], |[s0]| {
                evaluate([s0, inputs[1], inputs[2]])
            });
        }
    }
}

#[test]
fn jump_pide_rejects_invalid_terms() {
    let base = jump_spec(90.0, 0.2, 0.3);
    let mutations: &[fn(&mut JumpDiffusionConvertibleSpec<f64>)] = &[
        |s| s.spot = 0.0,
        |s| s.spot = f64::NAN,
        |s| s.volatility = -0.1,
        |s| s.risk_free_rate = f64::INFINITY,
        |s| s.dividend_yield = f64::NAN,
        |s| s.base_hazard_rate = -0.1,
        |s| s.hazard_elasticity = -0.1,
        |s| s.jump_to_default_intensity = -0.1,
        |s| s.recovery_rate = 1.1,
        |s| s.recovery_rate = f64::NAN,
        |s| s.jump_intensity = -0.1,
        |s| s.par = -1.0,
        |s| s.coupon_rate = -0.01,
        |s| s.coupon_frequency = 0,
        |s| s.maturity = -1.0,
        |s| s.maturity = f64::INFINITY,
        |s| s.conversion_ratio = -1.0,
        |s| s.call_price = Some(f64::NAN),
        |s| s.put_price = Some(-1.0),
        |s| s.spot_nodes = 4,
        |s| s.time_steps = 0,
        |s| s.spot_nodes = isize::MAX as usize - 1,
        |s| s.time_steps = usize::MAX - 1,
        |s| s.coupon_frequency = isize::MAX as usize / 2,
        |s| {
            s.jump_distribution = JumpDistributionSpec::MertonLognormal {
                mean_log_jump: f64::NAN,
                std_log_jump: 0.2,
            }
        },
        |s| {
            s.jump_distribution = JumpDistributionSpec::MertonLognormal {
                mean_log_jump: 0.0,
                std_log_jump: -0.1,
            }
        },
        |s| {
            s.jump_distribution = JumpDistributionSpec::KouDoubleExponential {
                prob_up: 1.1,
                eta_up: 3.0,
                eta_down: 3.0,
            }
        },
        |s| {
            s.jump_distribution = JumpDistributionSpec::KouDoubleExponential {
                prob_up: f64::NAN,
                eta_up: 3.0,
                eta_down: 3.0,
            }
        },
        |s| {
            s.jump_distribution = JumpDistributionSpec::KouDoubleExponential {
                prob_up: 0.5,
                eta_up: 1.0,
                eta_down: 3.0,
            }
        },
        |s| {
            s.jump_distribution = JumpDistributionSpec::KouDoubleExponential {
                prob_up: 0.5,
                eta_up: 3.0,
                eta_down: 0.0,
            }
        },
    ];
    assert_rejects_mutations(&base, mutations, |s| {
        matches!(
            price_jump_diffusion_convertible_pide(s),
            Err(ConvertibleBondError::InvalidInput(_))
        )
    });
}

#[test]
fn adversarial_matured_tf_and_step_up_forced_conversion_cash_split() {
    type D = Dual<1>;
    let mut matured = notice_bond(D::variable(12.0, 0));
    matured.maturity = D::zero();
    for steps in [0, 1, 10] {
        let (value, cash) = price_convertible_bond_tf(&matured, steps);
        assert_eq!(value.val, 120.0);
        assert_eq!(value.d, [10.0]);
        assert_eq!(cash.val, 0.0);
    }
    let mut s = step_up_spec();
    s.spot = 120.0;
    s.coupon_times.clear();
    s.vol = 0.0;
    s.rate = -0.05;
    s.div_yield = -0.1;
    s.call_price = Some(90.0);
    s.credit_spread = 0.0;
    s.recovery_rate = 0.0;
    for goldman in [false, true] {
        s.use_goldman_sachs_discounting = goldman;
        for steps in [0, 1, 20] {
            let r = price_step_up_convertible_bond(&s, steps);
            assert_eq!(r.total_price, 120.0);
            assert_eq!(r.bond_floor, 0.0);
            assert_eq!(r.conversion_probability, 1.0);
        }
    }
    // A later soft call forces conversion before the step coupon is earned.
    s.spot = 95.0;
    s.maturity = 2.0;
    s.coupon_rates = vec![0.1];
    s.coupon_times = vec![1.0, 2.0];
    s.call_price = Some(80.0);
    s.soft_call_trigger_spot = Some(99.0);
    for goldman in [false, true] {
        s.use_goldman_sachs_discounting = goldman;
        let r = price_step_up_convertible_bond(&s, 2);
        assert!(
            (r.total_price - 95.0 * 0.1_f64.exp()).abs() < 1e-10,
            "{r:?}"
        );
        assert_eq!(r.bond_floor, 0.0);
        assert_eq!(r.conversion_probability, 1.0);
    }
}

#[test]
fn adversarial_coco_zero_volatility_downward_barrier_crossing() {
    type D = Dual<1>;
    let s = CocoBondSpec {
        face_value: D::from_value(100.0),
        coupon_rate: D::from_value(0.02),
        coupon_times: vec![0.5, 1.0],
        maturity: 1.0,
        rate: D::zero(),
        credit_spread: D::zero(),
        spot: D::variable(100.0, 0),
        trigger_barrier: D::from_value(90.0),
        div_yield: D::from_value(0.2),
        eq_vol: D::zero(),
        trigger_payoff: CocoTriggerPayoff::WriteDown {
            recovery_fraction: D::from_value(0.4),
        },
    };
    for (barrier, maturity, coupons, surviving_coupons, hit) in [
        (90.0, 1.0, vec![0.5, 1.0], 1.0, 1.0),
        (80.0, 1.0, vec![0.5, 1.0], 2.0, 0.0),
        (80.0, 2.0, vec![0.5, 1.0, 1.5, 2.0], 2.0, 1.0),
    ] {
        let r = price_coco_bond_ds(&CocoBondSpec {
            trigger_barrier: D::from_value(barrier),
            maturity,
            coupon_times: coupons,
            ..s.clone()
        });
        assert_eq!(r.trigger_probability.val, hit);
        assert_eq!(r.coupon_loss_pv.val, 2.0 * maturity - surviving_coupons);
        assert_eq!(r.principal_loss_pv.val, 100.0 * hit);
        assert_eq!(r.conversion_or_recovery_pv.val, 40.0 * hit);
        assert_eq!(r.dirty_price.val, 100.0 - 60.0 * hit + surviving_coupons);
        assert_eq!(r.dirty_price.d, [0.0]);
    }
    let s = DeSpiegeleerCoCoMandatoryConvSpec {
        notional: 100.0,
        spot: 100.0,
        risk_free_rate: 0.0,
        dividend_yield: 0.2,
        credit_spread: 0.0,
        maturity: 1.0,
        coupon_rate: 0.02,
        coupon_freq: 2,
        decs_lower_strike: 90.0,
        decs_upper_strike: 110.0,
        vol_lower_strike: 0.0,
        vol_upper_strike: 0.0,
        coco_cet1_trigger_spot: 90.0,
        coco_ponv_trigger_spot: 70.0,
        coco_conversion_floor_price: 80.0,
        coco_equity_vol: 0.0,
    };
    for vol in [0.0, 1e-10] {
        let r =
            price_despiegeleer_coco_and_mandatory_convertible(&DeSpiegeleerCoCoMandatoryConvSpec {
                coco_equity_vol: vol,
                ..s
            });
        assert_eq!(r.coco_cet1_trigger_probability, 1.0);
        assert_eq!(r.coco_ponv_writedown_probability, 0.0);
        assert!(r.dual_trigger_coco_value.is_finite());
    }
}

#[test]
fn adversarial_pledge_zero_replenishment_probability_preserves_dual() {
    type D = Dual<1>;
    let mut bond = notice_bond(D::from_value(100.0));
    bond.conversion_ratio = D::from_value(0.5);
    bond.vol = D::zero();
    bond.call_price = None;
    let s = ExchangeableBondPledgeTreeSpec {
        bond,
        pledged_shares: D::from_value(0.2),
        escrow_cash: D::zero(),
        maintenance_coverage: D::from_value(1.2),
        replenishment_coverage: D::from_value(1.3),
        replenishment_probability: D::variable(0.0, 0),
        dividend_step: None,
        dividend_amount: D::zero(),
    };
    for r in [
        price_exchangeable_bond_pledge_tree(&s, 1),
        price_exchangeable_bond_pledge_lattice(
            &s,
            &ExchangeableBondPledgeLatticeConfig {
                steps: 1,
                escrow_buckets: 14,
            },
        ),
    ] {
        assert_eq!(r.total_price.val, 20.0);
        assert!((r.total_price.d[0] - 80.0).abs() < 1e-10, "{r:?}");
        assert!((r.expected_replenishment_pv.d[0] - 110.0).abs() < 1e-10);
        assert!((r.liquidation_probability.d[0] + 1.0).abs() < 1e-10);
    }
}

#[test]
fn jump_pide_identity_jumps_cfl_coupons_and_zero_intensity_dual() {
    let mut s = jump_spec(83.7, 0.23, 3.0);
    s.jump_distribution = JumpDistributionSpec::MertonLognormal {
        mean_log_jump: 0.0,
        std_log_jump: 0.0,
    };
    s.spot_nodes = 31;
    s.time_steps = 3;
    let r = price_jump_diffusion_convertible_pide(&s).unwrap();
    assert!(r.jump_convexity_uplift.abs() < 1e-10, "{r:?}");

    s.conversion_ratio = 0.0;
    s.coupon_rate = 0.04;
    s.coupon_frequency = 4;
    s.maturity = 1.0;
    let r = price_jump_diffusion_convertible_pide(&s).unwrap();
    let rate = s.risk_free_rate + s.base_hazard_rate;
    let expected = 100.0 * (-rate).exp()
        + (-rate / 3.0).exp()
        + 2.0 * (-rate * 2.0 / 3.0).exp()
        + (-rate).exp();
    assert!(
        (r.total_value - expected).abs() < 1e-10,
        "{r:?} expected {expected}"
    );

    type D = Dual<1>;
    let mut d = jump_spec(
        D::from_value(83.7),
        D::from_value(0.23),
        D::variable(0.0, 0),
    );
    d.spot_nodes = if cfg!(debug_assertions) { 41 } else { 101 };
    d.time_steps = if cfg!(debug_assertions) { 24 } else { 60 };
    let r = price_jump_diffusion_convertible_pide(&d).unwrap();
    let mut s = jump_spec(83.7, 0.23, 0.0);
    s.spot_nodes = d.spot_nodes;
    s.time_steps = d.time_steps;
    let zero = price_jump_diffusion_convertible_pide(&s)
        .unwrap()
        .total_value;
    let h = 1e-5;
    s.jump_intensity = h;
    let up = price_jump_diffusion_convertible_pide(&s)
        .unwrap()
        .total_value;
    assert!((r.total_value.d[0] - (up - zero) / h).abs() < 1e-3, "{r:?}");
    assert!(r.total_value.d[0] > 0.0);
    assert_eq!(r.jump_convexity_uplift.val, 0.0);
}

#[test]
fn adversarial_coco_adi_zero_cross_coefficient_retains_dual() {
    type D = Dual<1>;
    let mut d = coupled_coco_spec(D::from_value(7.5));
    d.initial_cet1_ratio = D::from_value(0.075);
    d.cet1_equity_beta = D::variable(0.0, 0);
    let config = CoupledCoCoMandatoryPdeConfig {
        spot_nodes: 21,
        cet1_nodes: 21,
        time_steps: 12,
        ..coco_pde_config(D::from_value(0.2))
    };
    let ad = price_coupled_coco_mandatory_adi_pde(&d, &config).total_price;
    let price = |beta| {
        let mut s = coupled_coco_spec(7.5);
        s.initial_cet1_ratio = 0.075;
        s.cet1_equity_beta = beta;
        price_coupled_coco_mandatory_adi_pde(
            &s,
            &CoupledCoCoMandatoryPdeConfig {
                spot_nodes: 21,
                cet1_nodes: 21,
                time_steps: 12,
                ..coco_pde_config(0.2)
            },
        )
        .total_price
    };
    let h = 1e-5;
    let fd = (-3.0 * price(0.0) + 4.0 * price(h) - price(2.0 * h)) / (2.0 * h);
    assert!((ad.d[0] - fd).abs() < 1e-5, "AD {ad:?}, one-sided FD {fd}");
}

#[test]
fn step_up_one_step_conversion_probability_at_small_volatility() {
    let mut spec = step_up_spec();
    spec.spot = spec.face_value;
    spec.coupon_rates.clear();
    spec.coupon_times.clear();
    spec.rate = 0.0;
    spec.credit_spread = 0.0;
    spec.maturity = 1.0;
    for vol in [5e-6, 1e-5, 1.1e-5, 0.1] {
        spec.vol = vol;
        // Only the up node converts. With zero carry, p = 1 / (1 + u).
        let actual = price_step_up_convertible_bond(&spec, 1).conversion_probability;
        assert!((actual - (1.0 + vol.exp()).recip()).abs() < 5e-16);
    }
}

#[test]
fn step_up_recovery_uses_default_probability_not_discount_decay() {
    let mut spec = step_up_spec();
    spec.spot = 1e-6;
    spec.conversion_ratio = 1e-6;
    spec.vol = 0.0;
    spec.coupon_rates.clear();
    spec.coupon_times.clear();
    spec.use_goldman_sachs_discounting = false;
    for rate in [-0.03, 0.0, 0.07] {
        spec.rate = rate;
        for recovery in [0.0, 0.4, 1.0] {
            spec.recovery_rate = recovery;
            for spread in [0.0, 1e-12, 0.08] {
                spec.credit_spread = spread;
                for steps in [1, 37] {
                    let dt = spec.maturity / steps as f64;
                    let df = (-rate * dt).exp();
                    let h = spread * (1.0 - recovery);
                    let q = (-h * dt).exp();
                    let mut oracle = spec.face_value;
                    for _ in 0..steps {
                        oracle =
                            df * (q * oracle - (-h * dt).exp_m1() * recovery * spec.face_value);
                    }
                    let actual = price_step_up_convertible_bond(&spec, steps);
                    assert!(
                        (actual.total_price - oracle).abs() < 2e-11,
                        "{actual:?} vs {oracle}"
                    );
                    if h == 0.0 {
                        assert!(
                            (actual.total_price - 100.0 * (-rate * spec.maturity).exp()).abs()
                                < 2e-11
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn callable_black_and_tree_share_clean_forward_strikes() {
    for is_call in [true, false] {
        let bond = CallableFixedRateBond {
            face_amount: 100.0,
            coupon_rate: 0.10,
            coupon_times: vec![1.0, 2.0],
            maturity: 2.0,
            schedule: vec![BondCallability {
                exercise_time: 0.5,
                clean_strike: if is_call { 100.0 } else { 130.0 },
                is_call,
            }],
        };
        let oracle = if is_call { 105.0 } else { 135.0 };
        assert_eq!(bond.black_callable_bond_price(0.0, 0.0), oracle);
        assert!((bond.tree_callable_bond_price(0.0, 0.0, 0.0, 40) - oracle).abs() < 1e-12);
    }
}

#[test]
fn coco_zero_effect_action_conserves_equity_and_run_fraction() {
    for uninsured in [0.0, 20.0] {
        let spec = AcharyaFedsBankRunAndCocoSpec {
            initial_securities_assets: 100.0,
            asset_effective_duration: 3.0,
            insured_deposits: 50.0,
            uninsured_deposits: uninsured,
            deposit_rate_beta: 0.4,
            deposit_operating_cost_rate: 0.001,
            at1_coco_principal: 10.0,
            initial_short_rate: 0.02,
            parallel_rate_shock: 0.0,
            run_sensitivity_steepness: 20.0,
            fire_sale_liquidation_haircut: 0.2,
            coco_write_down_efficiency: 0.0,
        };
        let result = analyze_acharya_feds_bank_run_and_optimal_coco(&spec);
        assert_eq!(
            result.economic_equity_with_run_pre_coco,
            result.economic_equity_post_coco_conversion
        );
        assert_eq!(
            result.endogenous_uninsured_run_fraction,
            result.post_coco_stabilized_run_fraction
        );
    }
}

mod notice_subtree_reference {
    use super::*;
    fn reference_crr_step<T: Real>(carry: T, vol: T, dt: T) -> (T, T, T) {
        let growth = (carry * dt).exp();
        if vol.val() == 0.0 {
            return (growth, growth, T::from_f64(0.5));
        }
        let u = (vol * dt.sqrt()).exp();
        let d = T::one() / u;
        (u, d, (growth - d) / (u - d))
    }
    fn notice_conversion<T: Real>(spot: T, ratio: T, continuation: (T, T)) -> (T, T) {
        let conversion = spot * ratio;
        if conversion.val() > continuation.0.val() {
            (conversion, T::zero())
        } else {
            continuation
        }
    }

    /// Roll back a dividend-free segment, retaining the TF cash component.
    fn notice_segment<T: Real>(
        spec: &NoticePeriodConvertibleSpec<T>,
        spot: T,
        start: T,
        end: T,
        steps: usize,
        terminal: &mut dyn FnMut(T, T) -> (T, T),
        exercise: &mut dyn FnMut(T, T, (T, T)) -> (T, T),
    ) -> (T, T) {
        let b = &spec.bond;
        let dt = (end - start) / steps as f64;
        let (u, d, p) = reference_crr_step(b.rate - b.div_yield, b.vol, dt);
        let q = T::one() - p;
        let (rf, credit) = (
            (-b.rate * dt).exp(),
            (-(b.rate + b.credit_spread) * dt).exp(),
        );
        let mut coupons = vec![T::zero(); steps + 1];
        let mut previous = T::zero();
        for &time in &b.coupon_times {
            if time.val() > start.val() + 1e-12 && time.val() <= end.val() + 1e-12 {
                let k = (((time - start) / dt).val().round() as usize).clamp(1, steps);
                coupons[k] += b.face_value * b.coupon_rate * (time - previous);
            }
            previous = time;
        }
        let mut v = vec![(T::zero(), T::zero()); steps + 1];
        for (j, value) in v.iter_mut().enumerate() {
            let s = spot * u.powf((steps - j) as f64) * d.powf(j as f64);
            *value = terminal(s, coupons[steps]);
        }
        for k in (0..steps).rev() {
            for j in 0..=k {
                let cash = credit * (p * v[j].1 + q * v[j + 1].1);
                let equity = rf * (p * (v[j].0 - v[j].1) + q * (v[j + 1].0 - v[j + 1].1));
                let s = spot * u.powf((k - j) as f64) * d.powf(j as f64);
                let value = exercise(
                    s,
                    start + dt * k as f64,
                    (cash + equity + coupons[k], cash + coupons[k]),
                );
                assert!(
                    value.0.val().is_finite() && value.1.val().is_finite(),
                    "non-finite notice lattice value"
                );
                v[j] = value;
            }
        }
        v[0]
    }

    // Splitting at the actual dividend date preserves the cash jump and the
    // pre-dividend American decision, rather than replacing notice with a European call.
    fn notice_window<T: Real>(
        spec: &NoticePeriodConvertibleSpec<T>,
        spot: T,
        start: T,
        end: T,
        steps: usize,
        american: bool,
    ) -> (T, T) {
        let b = &spec.bond;
        let call = b.call_price.expect("notice requires a call price");
        if end.val() <= start.val() + 1e-12 {
            return notice_conversion(spot, b.conversion_ratio, (call, call));
        }
        let split = spec
            .dividend_time
            .filter(|t| t.val() > start.val() + 1e-12 && t.val() <= end.val() + 1e-12);
        let stop = split.unwrap_or(end);
        let mut terminal = |s: T, coupon: T| {
            if split.is_some() {
                let mut after = notice_window(
                    spec,
                    (s - spec.dividend_amount).max_val(T::zero()),
                    stop,
                    end,
                    steps,
                    american,
                );
                after.0 += coupon;
                after.1 += coupon;
                if american {
                    notice_conversion(s, b.conversion_ratio, after)
                } else {
                    after
                }
            } else {
                notice_conversion(s, b.conversion_ratio, (call + coupon, call + coupon))
            }
        };
        let mut exercise = |s, _, value| {
            if american {
                notice_conversion(s, b.conversion_ratio, value)
            } else {
                value
            }
        };
        notice_segment(spec, spot, start, stop, steps, &mut terminal, &mut exercise)
    }

    pub(super) fn notice_main<T: Real>(
        spec: &NoticePeriodConvertibleSpec<T>,
        spot: T,
        start: T,
        main_steps: usize,
        notice_steps: usize,
        american_notice: bool,
    ) -> (T, T) {
        let b = &spec.bond;
        let split = spec.dividend_time.filter(|t| t.val() > start.val() + 1e-12);
        let end = split.unwrap_or(b.maturity);
        let steps = (((end - start) / b.maturity).val() * main_steps as f64)
            .ceil()
            .max(1.0) as usize;
        let mut terminal = |s: T, coupon: T| {
            let mut value = if split.is_some() {
                notice_main(
                    spec,
                    (s - spec.dividend_amount).max_val(T::zero()),
                    end,
                    main_steps,
                    notice_steps,
                    american_notice,
                )
            } else {
                (b.face_value, b.face_value)
            };
            value.0 += coupon;
            value.1 += coupon;
            notice_conversion(s, b.conversion_ratio, value)
        };
        let mut exercise = |s: T, time: T, mut value: (T, T)| {
            if b.call_price.is_some() && s.val() >= spec.soft_call_trigger_spot.val() {
                let expiry = (time + spec.notice_period).min_val(b.maturity);
                let ceiling = notice_window(spec, s, time, expiry, notice_steps, american_notice);
                if ceiling.0.val() < value.0.val() {
                    value = ceiling;
                }
            }
            if let Some(put) = b.put_price.filter(|put| put.val() > value.0.val()) {
                value = (put, put);
            }
            notice_conversion(s, b.conversion_ratio, value)
        };
        notice_segment(spec, spot, start, end, steps, &mut terminal, &mut exercise)
    }
}

#[test]
fn notice_surface_matches_independent_nested_trees_and_american_only_route() {
    for dividend in [None, Some(0.37)] {
        for vol in [0.0, 0.3] {
            for spot in [6.0, 10.1, 14.0] {
                let mut spec = NoticePeriodConvertibleSpec {
                    bond: notice_bond(spot),
                    notice_period: 0.35,
                    soft_call_trigger_spot: 0.1,
                    dividend_time: dividend,
                    dividend_amount: if dividend.is_some() { 1.4 } else { 0.0 },
                };
                spec.bond.rate = 0.02;
                spec.bond.credit_spread = 0.03;
                spec.bond.div_yield = 0.08;
                spec.bond.vol = vol;
                spec.bond.coupon_rate = 0.04;
                spec.bond.coupon_times = vec![0.4, 1.0];
                for (n, m) in [(4, 3), (7, 5)] {
                    let actual = price_convertible_bond_with_notice_shout(&spec, n, m);
                    let american =
                        notice_subtree_reference::notice_main(&spec, spot, 0.0, n, m, true);
                    let european =
                        notice_subtree_reference::notice_main(&spec, spot, 0.0, n, m, false);
                    assert!(
                        (actual.total_price - american.0).abs() < 1e-9,
                        "{actual:?} vs {american:?}"
                    );
                    assert!((actual.bond_floor - american.1).abs() < 1e-9);
                    assert!((actual.european_notice_price - european.0).abs() < 1e-9);
                    assert_eq!(
                        price_convertible_bond_with_notice(&spec, n, m),
                        (actual.total_price, actual.bond_floor)
                    );
                }
            }
        }
    }
}

#[test]
fn notice_surface_cache_preserves_zero_coupon_and_rate_tangents() {
    type D = Dual<2>;
    let mut spec = NoticePeriodConvertibleSpec {
        bond: notice_bond(D::from_value(10.7)),
        notice_period: D::from_value(0.4),
        soft_call_trigger_spot: D::from_value(0.1),
        dividend_time: None,
        dividend_amount: D::zero(),
    };
    spec.bond.coupon_rate = D::variable(0.0, 0);
    spec.bond.rate = D::variable(0.02, 1);
    spec.bond.coupon_times = [0.25, 0.75, 1.0].map(D::from_value).to_vec();
    spec.bond.credit_spread = D::from_value(0.03);
    let actual = price_convertible_bond_with_notice(&spec, 10, 6);
    let expected =
        notice_subtree_reference::notice_main(&spec, spec.bond.spot, D::zero(), 10, 6, true);
    for (actual, expected) in [(actual.0, expected.0), (actual.1, expected.1)] {
        assert!((actual.val - expected.val).abs() < 1e-10);
        for i in 0..2 {
            assert!(
                (actual.d[i] - expected.d[i]).abs() < 1e-8,
                "{actual:?} vs {expected:?}"
            );
        }
    }
}

#[test]
fn european_tf_keeps_supplied_units_tenor_and_the_debt_tail() {
    let claim = |unit: f64, spot, vol, term, spread| {
        evaluate_tsiveriotis_fernandes_split_discount_convertible(
            &TsiveriotisFernandesSplitConvertibleSpec {
                stock_price_s0: spot,
                conversion_ratio_cr: unit,
                par_redemption_value: 100. * unit,
                annual_coupon_rate_c: 0.,
                risk_free_rate_r: 0.,
                credit_spread_sc: spread,
                dividend_yield_q: 0.,
                equity_volatility_sigma: vol,
                maturity_years_t: term,
            },
        )
    };
    for unit in [1e-10, 1., 1e12] {
        let cash = claim(unit, 99.9, 0., 0.125, 0.07);
        let promised = 100. * unit * (-0.07_f64 * 0.125).exp();
        assert_eq!(cash.risk_neutral_conversion_probability, 0.);
        assert_eq!(cash.equity_settled_component_pv, 0.);
        assert_eq!(cash.cash_only_debt_component_pv, promised);
        assert_eq!(cash.blended_effective_discount_rate, 0.07);
        let shares = claim(unit, 100., 0., 0.125, 0.07);
        assert_eq!(shares.cash_only_debt_component_pv, 0.);
        assert_eq!(shares.equity_settled_component_pv, 100. * unit);
        assert!(
            (shares.single_rate_risky_discount_wedge / (100. * unit - promised) - 1.).abs() < 1e-13
        );
        assert_eq!(shares.blended_effective_discount_rate, 0.);
        let at_expiry = claim(unit, 90., 0.2, 0., 0.05);
        assert_eq!(
            at_expiry.tsiveriotis_fernandes_convertible_value,
            100. * unit
        );
    }
    // d2 = 9, so the conversion probability rounds to one but cash still has value.
    let tail = claim(1e18, 100. * 1.82_f64.exp(), 0.2, 1., 0.);
    assert!((tail.cash_only_debt_component_pv - 11.285884059538408).abs() < 1e-10);
}

#[test]
fn debt_floor_preserves_negative_rates_and_zero_time_value() {
    let arb = analyze_thorp_kassouf_calamos_convertible_arbitrage(
        &ThorpKassoufCalamosConvertibleArbSpec {
            stock_price: 80.,
            conversion_ratio: 1.,
            convertible_market_price: 100.,
            face_value: 100.,
            annual_coupon_rate: 0.,
            stock_dividend_yield: 0.,
            risk_free_rate: -0.02,
            credit_spread: 0.01,
            short_stock_rebate_rate: 0.,
            implied_volatility: 0.,
            realized_volatility: 0.,
            maturity: 2.,
        },
    );
    let floor = 100. * 0.02_f64.exp();
    assert!((arb.straight_bond_investment_floor - floor).abs() < 1e-12);
    assert_eq!(
        arb.theoretical_convertible_value,
        arb.straight_bond_investment_floor
    );
    assert_eq!(
        (arb.delta_neutral_short_shares, arb.convertible_gamma),
        (0., 0.)
    );
    let game = evaluate_brennan_schwartz_callable_puttable_convertible_game(
        &BrennanSchwartzCallablePuttableCbSpec {
            stock_price_s0: 0.5,
            conversion_ratio_n_c: 1.,
            par_notional_n: 1.,
            coupon_rate_c: 0.,
            risk_free_rate_r: -0.02,
            credit_spread_s_c: 0.,
            dividend_yield_q: 0.,
            equity_volatility_sigma_s: 0.,
            investor_put_price_k_put: 0.,
            issuer_call_trigger_price_k_call: 1.2,
            maturity_years_t: 0.125,
        },
    );
    assert_eq!(game.conversion_parity_value, 0.5);
    assert_eq!(game.investor_put_floor_option_value, 0.);
    assert!((game.game_convertible_fair_value - 0.0025_f64.exp()).abs() < 1e-14);
}

#[test]
fn capped_call_cost_keeps_the_strike_difference_and_zero_expiry() {
    let mut spec = MayerBrownSsgaCappedCallMakeWholeSpec {
        bond_par: 100.,
        spot_price: 1e20,
        base_conversion_price: 100.,
        cap_strike_price: 120.,
        volatility: 0.,
        risk_free_rate: 0.,
        maturity_years: 1.,
        acquisition_offer_price: 100.,
        remaining_years_at_acquisition: 0.,
        tax_rate_section_163j: 0.2,
    };
    let p = evaluate_mayer_brown_ssga_capped_call_overlay_and_make_whole(&spec);
    assert_eq!(p.capped_call_overlay_gross_cost, 20.);
    assert_eq!(p.after_tax_integrated_capped_call_cost, 16.);
    assert_eq!(p.make_whole_additional_shares, 0.);
    spec.spot_price = 100.;
    let atm = evaluate_mayer_brown_ssga_capped_call_overlay_and_make_whole(&spec);
    assert_eq!(atm.capped_call_overlay_gross_cost, 0.);
}

#[test]
fn cet1_first_passage_keeps_the_reflected_tail() {
    let report = |vol| {
        evaluate_pennacchi_sundaresan_coco_at1_trigger_valuation(
            &PennacchiSundaresanCocoAt1TriggerSpec {
                current_cet1_ratio_c0: 0.14,
                trigger_cet1_ratio_c_trig: 0.07,
                cet1_drift_mu_c: -1.,
                cet1_volatility_sigma_c: vol,
                at1_coupon_rate_q: 0.08,
                equity_conversion_share_chi: 0.,
                write_down_loss_severity_lwd: 0.75,
                risk_free_rate_r: 0.,
                horizon_years_t: 1.,
            },
        )
    };
    for vol in [0., 0.01] {
        let p = report(vol);
        assert_eq!(p.first_passage_trigger_probability, 1.);
        assert!((p.coco_at1_fair_price_pct - 29.).abs() < 1e-12);
    }
}

#[test]
fn afv_expiry_and_exercise_smoothing_scale_with_face() {
    let claim = |unit: f64, term| {
        price_convertible_bond_afv_pde(
            &AfvConvertibleBondSpec {
                spot: 100.,
                conversion_ratio: unit,
                face_value: 100. * unit,
                coupon_rate: 0.02,
                maturity: term,
                rate: 0.03,
                div_yield: 0.01,
                vol: 0.2,
                base_hazard_rate: 0.05,
                hazard_equity_elasticity: 0.5,
                equity_loss_on_default_eta: 1.,
                bond_recovery_rate: 0.4,
                call_price: None,
                soft_call_trigger_spot: None,
                put_price: None,
            },
            31,
            32,
        )
    };
    let base = claim(1., 1.);
    for unit in [1e-18, 1., 1e160] {
        let v = claim(unit, 1.);
        assert!((v.total_price / unit - base.total_price).abs() < 1e-10);
        let expired = claim(unit, 0.);
        assert_eq!(expired.bond_floor, 100. * unit);
        assert_eq!(expired.total_price, 100. * unit);
    }
}

mod convertible_expiry {
    use super::*;
    use ql_ad::{TapeScope, TapeVar};

    type D = Dual2<2>;

    fn afv<T: Real>(
        spot: f64,
        coupon: f64,
        recovery: f64,
        maturity: T,
        rate: T,
    ) -> AfvConvertibleBondSpec<T> {
        let c = T::from_f64;
        AfvConvertibleBondSpec {
            spot: c(spot),
            conversion_ratio: T::one(),
            face_value: c(100.),
            coupon_rate: c(coupon),
            maturity,
            rate,
            div_yield: c(0.01),
            vol: c(0.25),
            base_hazard_rate: c(0.05),
            hazard_equity_elasticity: c(0.5),
            equity_loss_on_default_eta: T::one(),
            bond_recovery_rate: c(recovery),
            call_price: None,
            soft_call_trigger_spot: None,
            put_price: None,
        }
    }

    fn step_up<T: Real>(
        spot: f64,
        recovery: f64,
        gs: bool,
        maturity: T,
        rate: T,
    ) -> StepUpConvertibleBondSpec<T> {
        let c = T::from_f64;
        StepUpConvertibleBondSpec {
            spot: c(spot),
            conversion_ratio: T::one(),
            face_value: c(100.),
            coupon_rates: vec![],
            coupon_times: vec![],
            maturity_redemption_pct: c(105.),
            maturity,
            rate,
            div_yield: c(0.01),
            credit_spread: c(0.05),
            recovery_rate: c(recovery),
            vol: c(0.25),
            call_price: None,
            soft_call_trigger_spot: None,
            put_price: None,
            put_trigger_spot: None,
            reset_trigger_spot: None,
            reset_floor_conversion_price: None,
            dilution_ratio: T::zero(),
            use_goldman_sachs_discounting: gs,
        }
    }

    #[test]
    fn afv_redemption_and_floor_match_the_live_discount_slope() {
        let rate = 0.03;
        for (spot, coupon, recovery) in [(60., 0., 0.), (60., 0.02, 0.4), (160., 0., 0.)] {
            let expected = -100. * (rate + 0.05 * (1. - recovery) - coupon);
            let s = afv(
                spot,
                coupon,
                recovery,
                D::variable(0., 0),
                D::variable(rate, 1),
            );
            let res = price_convertible_bond_afv_pde(&s, 31, 32);
            assert!(res.bond_floor.all_lanes_finite() && res.total_price.all_lanes_finite());
            assert_eq!(res.bond_floor.val, 100.);
            assert!((res.bond_floor.d1[0] - expected).abs() < 1e-13);
            assert_eq!(res.bond_floor.d1[1], 0.);
            assert!((res.bond_floor.d2[0][1] + 100.).abs() < 1e-13);
            let floor = |t| {
                price_convertible_bond_afv_pde(&afv(spot, coupon, recovery, t, rate), 31, 32)
                    .bond_floor
            };
            let fd = (floor(2e-4) - floor(1e-4)) / 1e-4;
            assert!((res.bond_floor.d1[0] - fd).abs() < 1e-2);
            if spot < 100. {
                assert_eq!(res.total_price.val, 100.);
                assert!((res.total_price.d1[0] - expected).abs() < 1e-13);
                assert_eq!(res.equity_option_value.val, 0.);
                assert_eq!(res.equity_option_value.d1, [0.; 2]);
            } else {
                assert_eq!(res.total_price.val, spot);
                assert_eq!(res.total_price.d1, [0.; 2]);
                assert_eq!(res.equity_option_value.val, spot - 100.);
                assert!((res.equity_option_value.d1[0] + expected).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn afv_partial_default_recovers_shares_even_below_parity() {
        let mut s = afv(60., 0., 0., D::variable(0., 0), D::from_value(0.03));
        s.equity_loss_on_default_eta = D::variable(0., 1);
        s.hazard_equity_elasticity = D::zero();
        let v = price_convertible_bond_afv_pde(&s, 31, 32);
        // Flat 5% default intensity pays the surviving 60 in shares.
        assert!((v.bond_floor.d1[0] + 8.).abs() < 1e-13);
        assert!((v.total_price.d1[0] + 5.).abs() < 1e-13);
        assert!((v.equity_option_value.d1[0] - 3.).abs() < 1e-13);
        assert!((v.total_price.d2[0][1] + 3.).abs() < 1e-13);
        s.maturity = D::variable(1e-5, 0);
        let live = price_convertible_bond_afv_pde(&s, 31, 32);
        assert!((live.total_price.d1[0] - v.total_price.d1[0]).abs() < 1e-5);
        assert!((live.total_price.d2[0][0] - v.total_price.d2[0][0]).abs() < 1e-3);
    }

    #[test]
    fn step_up_discount_and_interval_recovery_match_the_live_tree() {
        let rate = 0.03;
        for (spot, recovery, gs) in [
            (60., 0., false),
            (60., 0.4, false),
            (60., 0.4, true),
            (160., 0., false),
            (160., 0.4, true),
        ] {
            let hazard = 0.05 * (1. - recovery);
            let flow = if gs { 0. } else { 100. * hazard * recovery };
            let expected = -105. * (rate + hazard) + flow;
            let s = step_up(spot, recovery, gs, D::variable(0., 0), D::variable(rate, 1));
            let v = price_step_up_convertible_bond(&s, 12);
            assert!(v.total_price.all_lanes_finite() && v.bond_floor.all_lanes_finite());
            let eval =
                |t| price_step_up_convertible_bond(&step_up(spot, recovery, gs, t, rate), 12);
            let (v0, v1) = (eval(0.), eval(1e-5));
            let fd = (v1.total_price - v0.total_price) / 1e-5;
            if spot < 105. {
                assert_eq!(v.total_price.val, 105.);
                assert_eq!(v.bond_floor.val, 105.);
                assert!((v.bond_floor.d1[0] - expected).abs() < 1e-13);
                assert!((v.total_price.d1[0] - expected).abs() < 1e-13);
                assert!((v.bond_floor.d1[0] - (v1.bond_floor - v0.bond_floor) / 1e-5).abs() < 1e-3);
                assert!((v.total_price.d1[0] - fd).abs() < 1e-3);
                assert!((v.bond_floor.d2[0][1] + 105.).abs() < 1e-13);
                let curvature = -expected * (rate + hazard) - flow * rate / 12.;
                assert!((v.bond_floor.d2[0][0] - curvature).abs() < 1e-13);
            } else {
                assert_eq!(v.total_price.val, spot);
                assert_eq!(v.bond_floor.val, 0.);
                assert_eq!(v.total_price.d1, [0.; 2]);
                assert_eq!(v.bond_floor.d1, [0.; 2]);
                assert!((v.total_price.d1[0] - fd).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn waiting_to_convert_collects_recovery_unless_the_issuer_calls() {
        let mut s = step_up(160., 0.4, false, D::variable(0., 0), D::from_value(0.03));
        s.div_yield = D::variable(0., 1);
        let v = price_step_up_convertible_bond(&s, 12);
        assert_eq!(v.total_price.val, 160.);
        assert!((v.bond_floor.d1[0] - 1.2).abs() < 1e-13);
        assert!((v.total_price.d1[0] - 1.2).abs() < 1e-13);
        assert!((v.total_price.d2[0][1] + 160.).abs() < 1e-13);
        s.call_price = Some(D::from_value(110.));
        let called = price_step_up_convertible_bond(&s, 12);
        assert_eq!(called.total_price.d1, [0.; 2]);
    }

    #[test]
    fn reverse_maturity_risk_matches_flat_hazard_discounting() {
        let guard = TapeScope::guard_with_hessian();
        let t = TapeScope::with_active(|t| t.input(0.));
        let r = TapeVar::from_f64(0.03);
        let mut a = afv(60., 0., 0., t, r);
        a.hazard_equity_elasticity = TapeVar::zero();
        let mut b = step_up(60., 0., false, t, r);
        b.maturity_redemption_pct = TapeVar::from_f64(100.);
        let floor = price_convertible_bond_afv_pde(&a, 31, 32).bond_floor;
        let debt = price_step_up_convertible_bond(&b, 12).bond_floor;
        let tape = guard.stop().unwrap();
        // Implicit PDE discount (1 + rT/n)^(-n) and exact tree discount exp(-rT).
        for (pv, curvature) in [(floor, 0.64 * 33. / 32.), (debt, 0.64)] {
            let (value, g, h) = tape.value_grad_and_hessian(&pv, &[t]);
            assert_eq!(value, 100.);
            assert!((g[0] + 8.).abs() < 1e-13);
            assert!((h[0][0] - curvature).abs() < 1e-13);
        }
    }
}

#[test]
fn one_step_dilution_tree_uses_the_terminal_hedge() {
    let spec = SirbuShreveDilutionMakeWholeConvertibleSpec {
        spot: 200.,
        volatility: 0.20,
        risk_free_rate: 0.,
        dividend_yield: 0.,
        credit_spread: 0.,
        maturity_years: 1.,
        par_value: 100.,
        coupon_rate_annual: 0.,
        conversion_ratio: 1.,
        existing_shares_millions: 100.,
        convertible_issue_count_millions: 25.,
        debt_relief_retention_fraction: 0.,
        call_price: 100.,
        soft_call_trigger_spot: 200.,
        make_whole_max_bonus_shares: 0.,
        make_whole_time_decay: 0.,
        make_whole_moneyness_decay: 0.,
        tree_steps: 1,
    };
    let p = price_sirbu_shreve_dilution_and_makewhole_convertible(&spec);
    assert!((p.equity_delta - 0.8).abs() < 1e-14);
}

#[test]
fn one_period_hazard_convertible_matches_the_surviving_stock_forward() {
    let claim = |spot, rate, hazard, sigma| {
        evaluate_andersen_buffum_equity_linked_hazard_convertible_bond(
            &AndersenBuffumConvertibleBondSpec {
                spot_price_s0: spot,
                conversion_ratio: 1.,
                baseline_hazard_lambda0: hazard,
                hazard_power_elasticity_p: 1.,
                bond_recovery_rate_r: 0.,
                coupon_rate_c: 0.,
                risk_free_rate_r: rate,
                stock_volatility_sigma: sigma,
            },
        )
    };
    for sigma in [0., 1e-5, 0.2] {
        let p = claim(200., 0.02, 0.04, sigma);
        assert!((0.0..=1.).contains(&p.default_compensated_up_probability));
        assert!((p.convertible_bond_value - 200.).abs() < 1e-7);
    }

    // On the CRR endpoints the only admissible probabilities are 0 and 1.
    // One tick outside either boundary activates the forward-matched pair.
    let h = 0.2_f64;
    for (r, probability) in [(h, 1.), (-h, 0.), (h.next_up(), 0.5), (-h.next_up(), 0.5)] {
        let p = claim(2e12, r, 0., h);
        assert_eq!(p.default_compensated_up_probability, probability);
        assert_eq!(p.convertible_bond_value, 2e12);
    }
    for r in [-h.next_down(), h.next_down()] {
        let p = claim(2e12, r, 0., h);
        let expected = (r + h).exp_m1() / (2. * h).exp_m1();
        assert_eq!(p.default_compensated_up_probability, expected);
    }
    // exp(8e-17) rounds to 1, though 2e12 exp(8e-17) rounds up.
    for sigma in [0., 1e-19] {
        let p = claim(2e12, 0., 8e-17, sigma);
        assert_eq!(p.default_compensated_up_probability, 0.5);
        assert_eq!(p.convertible_bond_value, 2e12);
    }
}

#[test]
fn smoothed_four_step_split_keeps_positive_legs_for_large_carry() {
    for sigma in [0., 1e-5, 0.2] {
        let p = evaluate_tsiveriotis_fernandes_convertible_bond_credit_split(
            &TsiveriotisFernandesConvertibleSpec {
                spot_price_s0: 110.,
                conversion_ratio_gamma: 1.,
                par_value: 100.,
                coupon_rate_c: 0.,
                risk_free_rate_r: 0.7,
                credit_spread_sc: 0.03,
                dividend_yield_q: 0.,
                equity_volatility_sigma: sigma,
                call_price_k: 120.,
                maturity_years_t: 1.,
            },
        );
        assert!(p.cash_only_cocb_component >= 0. && p.equity_conversion_component >= 0.);
        assert!((0.0..=0.03).contains(&p.effective_blended_credit_spread));
    }
}

#[test]
fn reused_afv_factors_retain_cb_and_floor_rate_and_hazard_risk() {
    fn spec<T: Real>(rate: T, hazard: T) -> AfvConvertibleBondSpec<T> {
        AfvConvertibleBondSpec {
            spot: T::from_f64(97.0),
            conversion_ratio: T::one(),
            face_value: T::from_f64(100.0),
            coupon_rate: T::from_f64(0.02),
            maturity: T::from_f64(2.0),
            rate,
            div_yield: T::from_f64(0.01),
            vol: T::from_f64(0.3),
            base_hazard_rate: hazard,
            hazard_equity_elasticity: T::from_f64(0.7),
            equity_loss_on_default_eta: T::one(),
            bond_recovery_rate: T::from_f64(0.4),
            call_price: None,
            soft_call_trigger_spot: None,
            put_price: None,
        }
    }
    let actual = price_convertible_bond_afv_pde(
        &spec(Dual::<2>::variable(0.02, 0), Dual::variable(0.03, 1)),
        41,
        50,
    );
    assert_dual_lanes_match_fd(
        &[actual.total_price, actual.bond_floor],
        1e-5,
        1e-5,
        true,
        |i, bump| {
            let mut x = [0.02, 0.03];
            x[i] += bump;
            let r = price_convertible_bond_afv_pde(&spec(x[0], x[1]), 41, 50);
            [r.total_price, r.bond_floor]
        },
    );
}

#[test]
fn legacy_convertibles_refine_cfl_and_bound_work() {
    for carry in [-0.20_f64, 0.20] {
        let mut step = step_up_spec();
        step.maturity = 1.0;
        step.rate = carry + 0.03;
        step.div_yield = 0.03;
        step.vol = if cfg!(debug_assertions) { 0.03 } else { 0.01 };
        step.coupon_times = vec![0.25, 0.75, 1.0];
        step.coupon_rates = vec![0.02; 3];
        let tf = ConvertibleBondSpec {
            spot: step.spot,
            conversion_ratio: step.conversion_ratio,
            face_value: step.face_value,
            coupon_rate: 0.02,
            coupon_times: step.coupon_times.clone(),
            maturity: step.maturity,
            rate: step.rate,
            div_yield: step.div_yield,
            credit_spread: step.credit_spread,
            vol: step.vol,
            call_price: None,
            put_price: None,
        };
        let n = ((tf.maturity * ((tf.rate - tf.div_yield) / tf.vol).powi(2)).ceil() as usize) + 1;
        let dt = tf.maturity / n as f64;
        let up = (tf.vol * dt.sqrt()).exp();
        let p = (((tf.rate - tf.div_yield) * dt).exp() - 1.0 / up) / (up - 1.0 / up);
        assert!(p > 0.0 && p < 1.0);
        assert_eq!(
            price_convertible_bond_tf(&tf, 1),
            price_convertible_bond_tf(&tf, n)
        );
        assert_eq!(
            price_step_up_convertible_bond(&step, 1),
            price_step_up_convertible_bond(&step, n)
        );
        // Pure equity has the exact discounted forward on the refined grid.
        let equity = ConvertibleBondSpec {
            face_value: 0.0,
            coupon_rate: 0.0,
            credit_spread: 0.0,
            // Negative dividends prevent early conversion from hiding the forward.
            div_yield: -0.01,
            ..tf.clone()
        };
        let actual = price_convertible_bond_tf(&equity, 1).0;
        let expected = equity.spot * equity.conversion_ratio * (-equity.div_yield).exp();
        assert!((actual - expected).abs() < 2e-10);
        let step_equity = StepUpConvertibleBondSpec {
            face_value: 0.0,
            credit_spread: 0.0,
            div_yield: equity.div_yield,
            coupon_times: vec![],
            coupon_rates: vec![],
            ..step.clone()
        };
        let (tf_ad, tf_greeks) = convertible_bond_greeks_dual4(&equity, 1);
        assert!((tf_ad - expected).abs() < 2e-10);
        for goldman in [false, true] {
            let step_equity = StepUpConvertibleBondSpec {
                use_goldman_sachs_discounting: goldman,
                ..step_equity.clone()
            };
            let (step_ad, step_greeks) = step_up_convertible_greeks_dual6(&step_equity, 1);
            assert!((step_ad.total_price - expected).abs() < 2e-10);
            for greeks in [&tf_greeks[..], &step_greeks[..4]] {
                assert!((greeks[0] - expected / equity.spot).abs() < 1e-10);
                assert!(greeks[1..].iter().all(|g| g.abs() < 1e-8));
            }
        }
        for vol in [0.0, 5e-15] {
            let deterministic = ConvertibleBondSpec {
                vol,
                ..equity.clone()
            };
            assert!(try_price_convertible_bond_tf(&deterministic, 0).is_err());
            for n in [1, 37] {
                assert!((price_convertible_bond_tf(&deterministic, n).0 - expected).abs() < 2e-10);
            }
        }
        for n in [4097, usize::MAX] {
            assert!(std::panic::catch_unwind(|| price_convertible_bond_tf(&tf, n)).is_err());
            assert!(std::panic::catch_unwind(|| price_step_up_convertible_bond(&step, n)).is_err());
        }
        let too_fine = ConvertibleBondSpec { vol: 1e-8, ..tf };
        assert!(std::panic::catch_unwind(|| price_convertible_bond_tf(&too_fine, 1)).is_err());
        step.vol = 1e-8;
        assert!(std::panic::catch_unwind(|| price_step_up_convertible_bond(&step, 1)).is_err());
        step.vol = 0.0;
        assert!(
            price_step_up_convertible_bond(&step, 1)
                .total_price
                .is_finite()
        );
        for maturity in [f64::NAN, f64::INFINITY, -1.0] {
            step.maturity = maturity;
            assert!(std::panic::catch_unwind(|| price_step_up_convertible_bond(&step, 1)).is_err());
        }
    }
}

#[test]
fn cross_currency_moment_matched_rate_vol_and_clamped_ad() {
    fn spec<T: Real>(x: [T; 5]) -> CrossCurrencyConvertibleSpec<T> {
        let mut s = cross_currency_spec(T::from_f64(90.7), T::from_f64(1.1), x[4]);
        s.maturity = T::one();
        s.domestic_rate = x[0];
        s.foreign_rate = x[1];
        s.equity_vol = x[2];
        s.fx_vol = x[3];
        s.div_yield = T::zero();
        s
    }
    for rho in [-0.998, 0.2, 0.998] {
        let x = [-0.05, 0.1, 0.3, 0.22, rho];
        let ad = price_cross_currency_convertible_2d(
            &spec(std::array::from_fn(|i| Dual::<5>::variable(x[i], i))),
            1,
        )
        .total_price;
        let scalar = price_cross_currency_convertible_2d(&spec(x), 1).total_price;
        assert!((ad.val - scalar).abs() < 1e-12);
        assert_dual_lanes_match_fd(&[ad], 1e-6, 2e-7, false, |i, shift| {
            let mut bumped = x;
            bumped[i] += shift;
            [price_cross_currency_convertible_2d(&spec(bumped), 1).total_price]
        });
        let mut linear = spec(x);
        linear.div_yield = -0.02;
        linear.face_value = 1e-6;
        linear.coupon_rate = 0.0;
        let expected = linear.foreign_spot * linear.fx_spot_dom_per_for * 0.02_f64.exp();
        assert!(
            (price_cross_currency_convertible_2d(&linear, 1).total_price - expected).abs() < 1e-12
        );
    }
}

fn generic_oas_spec<T: Real>(rate: T, vol: T, price: T) -> CallableBondOasSpec<T> {
    CallableBondOasSpec {
        market_dirty_price: price,
        face_amount: T::from_f64(100.0),
        coupon_rate: T::zero(),
        payment_times: vec![1.0],
        call_price: None,
        put_price: None,
        short_rate: rate,
        short_rate_vol: vol,
        tree_steps: 20,
        smoothing_eps: 1e-4,
    }
}

fn bk_note<T: Real>(
    flat_zero_rate: T,
    target_market_price: T,
) -> BlackKarasinskiCallableFrnSpec<T> {
    let c = T::from_f64;
    BlackKarasinskiCallableFrnSpec {
        face_amount: c(100.),
        quoted_margin: c(0.02),
        cap_rate: c(1.),
        floor_rate: c(0.),
        maturity: 2.,
        coupon_steps: 2,
        mean_reversion: c(0.1),
        log_rate_vol: c(0.),
        flat_zero_rate,
        call_price: c(90.),
        first_call_time: 1.,
        target_market_price,
        smoothing_eps: 0.,
    }
}

#[test]
fn nested_redemption_risk_agrees_across_bond_spreads_and_forward_yield() {
    type J = ql_ad::Jet1<Dual2<1>>;
    let c = J::from_f64;
    let start = Date::from_ymd(2025, 1, 1).unwrap();
    let end = start.add_days(365);
    let dc = DayCounter::Act365Fixed;
    let p = J::variable(Dual2::variable(0.97, 0));
    let rate = p - 0.94;
    let curve = FlatForwardCurve::new(start, rate);
    let quote = LgmCallPutPriceQuote::Dirty(p * 100.);
    let lgm =
        NumericLgmCallableBondEngine::from_hull_white(c(0.03), c(0.), Default::default()).unwrap();
    let bond = LgmCallableBondSpec::new(vec![], end, c(100.), c(100.), dc.clone(), vec![]).unwrap();
    let spread = solve_implied_bond_spread(
        &lgm,
        &bond,
        start,
        &curve,
        &dc,
        None,
        c(0.),
        quote,
        (-0.2, 0.5),
    )
    .unwrap();
    let model =
        SsrdRateCreditModel::new_constant(c(0.05), c(0.), c(0.3), c(0.), c(0.), c(0.), c(0.))
            .unwrap();
    let ssrd = StochasticCreditCallableBondEngine::new(
        model,
        StochasticCreditPdeConfig {
            nx: 21,
            ny: 19,
            steps_per_year: 8,
            recovery_mode: StochasticCreditRecoveryMode::RecoveryOfPar,
            ..Default::default()
        },
    )
    .unwrap();
    let bond =
        StochasticCreditCallableBondSpec::new(vec![], end, c(100.), c(100.), dc.clone(), vec![])
            .unwrap();
    let credit = solve_stochastic_credit_bond_oas(
        &ssrd,
        &bond,
        start,
        &curve,
        &dc,
        None,
        c(0.),
        quote,
        (-0.2, 0.5),
    )
    .unwrap();
    for z in [spread, credit.oas] {
        assert_dual2_jets_close(z.dv, (-p.ln() - rate).dv, [1e-10; 3], false);
    }

    let terms = DatedBondTerms::try_new(
        vec![],
        end,
        100.,
        dc.clone(),
        ql_curves::Compounding::Continuous,
    )
    .unwrap();
    let option = DatedBondOption::try_new(
        terms,
        start,
        start,
        c(90.),
        BondOptionStrikeType::DirtyPrice,
        true,
        c(100.),
    )
    .unwrap();
    let vol = BondOptionVolQuote::ForwardPriceNormal { vol: c(1.) };
    let y = option.price(&curve, &dc, vol, c(0.)).unwrap().forward_yield;
    assert_dual2_jets_close(y.dv, rate.dv, [1e-11; 3], false);
}

#[test]
fn nested_tree_spreads_reproduce_the_one_year_redemption() {
    type J = ql_ad::Jet1<Dual2<1>>;
    let c = J::from_f64;
    let p = J::variable(Dual2::variable(0.97, 0));
    let fixed = generic_oas_spec(c(0.03), c(0.1), p * 100.);
    let frn = bk_note(c(0.03), p * 95.);
    let oas = try_analyze_callable_bond_oas_ad(&fixed).unwrap().oas;
    let bk = try_analyze_black_karasinski_callable_frn_oas_ad(&frn).unwrap();
    // The FRN pays 90 on exercise plus a coupon of 5.
    for actual in [oas, bk.oas_spread] {
        assert_dual2_jets_close(actual.dv, (-p.ln()).dv, [1e-10; 3], false);
    }
    assert_dual2_jets_close(
        bk.model_price_at_oas.dv,
        frn.target_market_price.dv,
        [1e-9; 3],
        false,
    );
}

#[test]
fn nested_black_karasinski_curve_fit_preserves_a_zero_coupon() {
    type J = ql_ad::Jet1<Dual2<1>>;
    let c = J::from_f64;
    let r = J::variable(Dual2::variable(0.03, 0));
    let mut s = bk_note(r, c(100.));
    s.first_call_time = 10.;
    s.coupon_steps = 10;
    s.log_rate_vol = c(0.22);
    s.cap_rate = c(0.);
    let (price, _, _) = try_black_karasinski_frn_prices(&s, c(0.01)).unwrap();
    let exact = (-(r + 0.01) * 2.).exp() * 100.;
    assert_dual2_jets_close(price.dv, exact.dv, [1e-9; 3], true);
}

#[test]
fn bk_exercise_does_not_vest_the_next_reset_coupon() {
    type J = Dual2<1>;
    let r = J::variable(0.03, 0);
    let mut s = bk_note(r, J::from_value(100.));
    let coupon = (r + 0.02) * 100.;
    let df = (-r).exp();
    let (price, capped, straight) = try_black_karasinski_frn_prices(&s, J::zero()).unwrap();
    let expected = df * (J::from_value(90.) + coupon);
    assert_dual2_jets_close(price, expected, [1e-12, 1e-10, 1e-8], false);
    assert_eq!(straight.into_parts(), capped.into_parts());
    s.first_call_time = 1. + 1e-12;
    let (late, _, _) = try_black_karasinski_frn_prices(&s, J::zero()).unwrap();
    assert_eq!(late.into_parts(), straight.into_parts());
    s.coupon_steps = 1;
    s.first_call_time = 1.;
    let (single, _, _) = try_black_karasinski_frn_prices(&s, J::zero()).unwrap();
    assert_dual2_jets_close(
        single,
        df * df * (coupon * 2. + 100.),
        [1e-12, 1e-10, 1e-8],
        false,
    );
    // Decimal time steps can round one ULP below the contractual date.
    s.maturity = 0.3;
    s.coupon_steps = 3;
    s.first_call_time = 0.1;
    let (early, _, _) = try_black_karasinski_frn_prices(&s, J::zero()).unwrap();
    assert_dual2_jets_close(
        early,
        (-r * 0.1).exp() * (coupon * 0.1 + 90.),
        [1e-12, 1e-10, 1e-8],
        false,
    );
}

#[test]
fn bk_curve_fit_matches_zero_coupon_and_implicit_quote_risk() {
    type J = Dual2<1>;
    let c = J::from_value;
    for vol in [0., 0.22, 1.5, 3.] {
        let r = J::variable(0.03, 0);
        let mut s = bk_note(r, c(100.));
        s.first_call_time = 10.;
        s.coupon_steps = 10;
        s.log_rate_vol = c(vol);
        s.floor_rate = c(0.);
        s.cap_rate = c(0.);
        let (p, capped, _) = try_black_karasinski_frn_prices(&s, c(0.01)).unwrap();
        assert_eq!(p.into_parts(), capped.into_parts());
        assert_dual2_jets_close(
            p,
            (-(r + 0.01) * 2.).exp() * 100.,
            [1e-10, 1e-8, 1e-5],
            false,
        );
    }
    for rate in [1e-5, 0.03] {
        let market = J::variable(91., 0);
        let s = bk_note(c(rate), market);
        let report = try_analyze_black_karasinski_callable_frn_oas_ad(&s).unwrap();
        let exact = (c(90. + 100. * (rate + 0.02)) / market).ln() - rate;
        assert_dual2_jets_close(report.oas_spread, exact, [1e-11, 1e-12, 1e-12], false);
        assert_dual2_jets_close(report.model_price_at_oas, market, [1e-10; 3], false);
    }
}

#[test]
fn callable_spreads_and_black_price_preserve_cash_units() {
    for face in [1e-150, 100., 1e150] {
        let mut s = generic_oas_spec(0.03, 0.1, face * 0.95);
        s.face_amount = face;
        let r = try_analyze_callable_bond_oas_ad(&s).unwrap();
        assert!((r.oas + 0.03 + 0.95_f64.ln()).abs() < 1e-12);
        assert!((r.effective_duration - 1.).abs() < 1e-12);
        let mut frn = bk_note(0.03, face * 0.91);
        frn.face_amount = face;
        frn.call_price = face * 0.9;
        let b = try_analyze_black_karasinski_callable_frn_oas_ad(&frn).unwrap();
        assert!((b.oas_spread + 0.03 - (0.95_f64 / 0.91).ln()).abs() < 1e-12);

        let fixed = CallableFixedRateBond {
            face_amount: face,
            coupon_rate: 0.,
            coupon_times: vec![],
            maturity: 2.,
            schedule: vec![BondCallability {
                exercise_time: 1.,
                clean_strike: face * (-0.03_f64).exp(),
                is_call: true,
            }],
        };
        // One ATM Black option on a one-year zero-coupon forward.
        let expected = (-0.06_f64).exp() * (2. * ql_math::norm_cdf(-0.003));
        let p = fixed.black_callable_bond_price(0.03, 0.2);
        assert!((p / face - expected).abs() < 1e-13, "{face} {p} {expected}");
        let (oas, _, _) = fixed.solve_callable_bond_oas(face * (-0.08_f64).exp(), 0.03, 0., 8);
        assert!((oas - 0.01).abs() < 1e-11);
    }
}

#[test]
fn callable_trees_keep_earlier_cash_and_large_finite_redemptions() {
    let mut fixed = CallableFixedRateBond {
        face_amount: 100.,
        coupon_rate: 0.05,
        coupon_times: vec![10.],
        maturity: 1000.,
        schedule: vec![],
    };
    // The final discount rounds to zero but the first coupon is worth 50 exp(-9).
    let first = fixed
        .try_tree_callable_bond_price(0.9, 0.01, 0., 100)
        .unwrap();
    assert!((first / (50. * (-9_f64).exp()) - 1.).abs() < 1e-13);
    fixed.face_amount = 1e308;
    fixed.coupon_times.clear();
    fixed.maturity = 1.;
    let large = fixed
        .try_tree_callable_bond_price(0.03, 0.01, 0., 8)
        .unwrap();
    assert!((large / fixed.face_amount - (-0.03_f64).exp()).abs() < 1e-13);
    let mut s = generic_oas_spec(0.03, 0.01, 0.95e308);
    s.face_amount = fixed.face_amount;
    s.tree_steps = 8;
    let r = try_analyze_callable_bond_oas_ad(&s).unwrap();
    assert!((r.oas + 0.03 + 0.95_f64.ln()).abs() < 1e-12);
}

#[test]
fn scalar_callable_spread_trials_leave_the_callers_tape_unchanged() {
    use ql_ad::{TapeScope, TapeVar};
    let guard = TapeScope::guard_with_capacity(128);
    let face = TapeScope::with_active(|t| t.input(100.));
    let fixed = CallableFixedRateBond {
        face_amount: face,
        coupon_rate: TapeVar::zero(),
        coupon_times: vec![],
        maturity: TapeVar::from_f64(1.),
        schedule: vec![],
    };
    let before = TapeScope::with_active(|t| t.len());
    let (oas, _, _) = fixed.solve_callable_bond_oas(98., 0.03, 0., 4);
    assert!((oas + 0.03 + 0.98_f64.ln()).abs() < 1e-11);
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let _ = guard.stop();
}

#[test]
fn generic_callable_curve_fit_preserves_snapped_cashflows_and_jets() {
    type D = Dual2<3>;
    for volatility in [0.0, 0.1, 0.4] {
        let r = D::variable(0.03, 0);
        let vol = D::variable(volatility, 1);
        let oas = D::variable(0.007, 2);
        let mut spec = generic_oas_spec(r, vol, D::from_value(98.0));
        for coupons in [false, true] {
            if coupons {
                spec.coupon_rate = D::from_value(0.04);
                spec.payment_times = vec![0.08, 0.53, 1.0];
            }
            let (callable, straight) = price_callable_tree_generic(&spec, oas);
            let mut expected = D::from_value(100.0) * (-(r + oas)).exp();
            let mut previous = 0.0;
            for &t in &spec.payment_times {
                let snapped = (t / 0.05).round() * 0.05;
                expected += spec.face_amount
                    * spec.coupon_rate
                    * (t - previous)
                    * (-(r + oas) * snapped).exp();
                previous = t;
            }
            assert_eq!(callable.into_parts(), straight.into_parts());
            assert_dual2_jets_close(straight, expected, [1e-11, 1e-10, 1e-9], false);
        }
    }
}

#[test]
fn generic_callable_oas_retains_implicit_mixed_curvature() {
    type D = Dual2<3>;
    for vol in [0.0, 0.1] {
        let r = D::variable(0.03, 0);
        let market = D::variable(98.0, 1);
        let mut spec = generic_oas_spec(r, D::from_value(vol), market);
        spec.face_amount = D::variable(100.0, 2);
        let oas = analyze_callable_bond_oas_ad(&spec).oas;
        let expected = (spec.face_amount / market).ln() - r;
        assert!((oas.d1[0] + 1.0).abs() < 1e-8);
        assert_dual2_jets_close(oas, expected, [1e-12, 1e-8, 5e-5], false);
    }
    fn optioned<T: Real>(x: [T; 3]) -> T {
        let mut spec = generic_oas_spec(x[0], x[1], x[2]);
        spec.payment_times = vec![0.5, 1.0, 1.5, 2.0];
        spec.coupon_rate = T::from_f64(0.04);
        spec.call_price = Some(T::from_f64(102.0));
        spec.put_price = Some(T::from_f64(96.0));
        spec.smoothing_eps = 0.5;
        analyze_callable_bond_oas_ad(&spec).oas
    }
    let x = [0.03, 0.08, 98.0];
    let ad = optioned(std::array::from_fn(|i| D::variable(x[i], i)));
    assert_dual2_hessian_matches_fd(&[ad], &[ad.val], x, [1e-5, 1e-5, 1e-3], [1e-6, 2e-3], |v| {
        [optioned(v)]
    });
}

#[test]
fn tf_rejects_invalid_coupon_schedules_before_terminal_shortcut() {
    let mut s = notice_bond(10.0);
    s.maturity = 1.0;
    for times in [
        vec![f64::NAN],
        vec![-0.1],
        vec![0.0],
        vec![0.5, 0.5],
        vec![0.7, 0.4],
        vec![1.01],
        vec![f64::INFINITY],
    ] {
        s.coupon_times = times;
        assert!(std::panic::catch_unwind(|| price_convertible_bond_tf(&s, 20)).is_err());
    }
    s.maturity = 0.0;
    s.coupon_times = vec![0.1];
    assert!(std::panic::catch_unwind(|| price_convertible_bond_tf(&s, 0)).is_err());
    s.coupon_times.clear();
    assert_eq!(price_convertible_bond_tf(&s, 0).0, 100.0);
}

#[test]
fn coco_reflection_uses_combined_extreme_tails_and_retains_jets() {
    fn spec<T: Real>(spot: T, sigma: f64, mu: f64, maturity: f64) -> CocoBondSpec<T> {
        CocoBondSpec {
            face_value: T::from_f64(100.0),
            coupon_rate: T::zero(),
            coupon_times: vec![],
            maturity,
            rate: T::from_f64(0.03),
            credit_spread: T::zero(),
            spot,
            trigger_barrier: T::from_f64(80.0),
            div_yield: T::from_f64(0.03 - sigma * sigma / 2.0 - mu),
            eq_vol: T::from_f64(sigma),
            trigger_payoff: CocoTriggerPayoff::EquityConversion {
                conversion_price: T::from_f64(90.0),
            },
        }
    }
    let ell = 0.8_f64.ln();
    for (sigma, mu, maturity) in [(0.01, ell, 1.0), (0.02, ell, 1.0), (0.03, 0.2, 2.0)] {
        let st = sigma * maturity.sqrt();
        let a = (ell - mu * maturity) / st;
        let z = (ell + mu * maturity) / st;
        let c = 2.0 * mu * ell / (sigma * sigma);
        assert!(c.abs() > 80.0);
        // Independent convergent continued fraction for the normal Mills ratio.
        let reflected = if z < 0.0 {
            let mut fraction = 0.0;
            for n in (1..=100).rev() {
                fraction = n as f64 / (-z + fraction);
            }
            a.norm_pdf() / (-z + fraction)
        } else {
            c.exp() * z.norm_cdf()
        };
        let expected = a.norm_cdf() + reflected;
        let value = price_coco_bond_ds(&spec(100.0, sigma, mu, maturity));
        assert!(
            (value.trigger_probability / expected - 1.0).abs() < 2e-12,
            "{c}: {} vs {expected}",
            value.trigger_probability
        );
        let ad = price_coco_bond_ds(&spec(Dual2::<1>::variable(100.0, 0), sigma, mu, maturity));
        assert_dual2_hessian_matches_fd(
            &[ad.trigger_probability, ad.conversion_or_recovery_pv],
            &[value.trigger_probability, value.conversion_or_recovery_pv],
            [100.0],
            [1e-3],
            [1e-5, 1e-5],
            |[spot]| {
                let r = price_coco_bond_ds(&spec(spot, sigma, mu, maturity));
                [r.trigger_probability, r.conversion_or_recovery_pv]
            },
        );
    }
}

#[test]
fn bk_hard_cap_rows_preserve_probability_mass_and_conditional_moments() {
    for (a, dt, steps) in [(0.05_f64, 1.0 / 12.0, 60), (0.15, 0.5, 12), (0.0, 0.1, 10)] {
        let cap = if a == 0.0 {
            steps
        } else {
            (0.184 / (a * dt)).ceil() as isize
        };
        let mut mass = vec![1.0];
        for level in 0..steps {
            let width = level.min(cap);
            let next_width = (level + 1).min(cap);
            let mut next = vec![0.0; (2 * next_width + 1) as usize];
            for j in -width..=width {
                let row = black_karasinski_transition(a, dt, j, cap).unwrap();
                assert!(row.iter().all(|(_, p)| *p >= 0.0 && p.is_finite()));
                assert!((row.iter().map(|(_, p)| p).sum::<f64>() - 1.0).abs() < 1e-14);
                let mean = j as f64 * (1.0 - a * dt);
                let actual = row.iter().map(|(k, p)| *k as f64 * p).sum::<f64>();
                let variance = row
                    .iter()
                    .map(|(k, p)| (*k as f64 - mean).powi(2) * p)
                    .sum::<f64>();
                assert!((actual - mean).abs() < 2e-14);
                assert!((variance - 1.0 / 3.0).abs() < 2e-14);
                if j.abs() < cap {
                    assert_eq!(row.map(|(k, _)| k), [j + 1, j, j - 1]);
                }
                for (k, p) in row {
                    assert!(k.abs() <= next_width);
                    next[(k + next_width) as usize] += mass[(j + width) as usize] * p;
                }
            }
            assert!(next.iter().all(|q| *q >= 0.0));
            assert!((next.iter().sum::<f64>() - 1.0).abs() < 3e-14);
            mass = next;
        }
    }
    assert_eq!(
        black_karasinski_transition(5.0, 1.0, 1, 1),
        Err(CallableBondError::InadmissibleGrid)
    );
    let mut s = BlackKarasinskiCallableFrnSpec {
        face_amount: 100.0,
        quoted_margin: 0.0,
        cap_rate: 1.0,
        floor_rate: 0.0,
        maturity: 1.0,
        coupon_steps: 12,
        mean_reversion: 0.05,
        log_rate_vol: 0.0,
        flat_zero_rate: 0.03,
        call_price: 100.0,
        first_call_time: 2.0,
        target_market_price: 100.0,
        smoothing_eps: 1e-4,
    };
    let straight = try_black_karasinski_frn_prices(&s, 0.0).unwrap().2;
    let expected = 100.0 * (-0.03_f64).exp()
        + (1..=12)
            .map(|i| 0.25 * (-0.03 * i as f64 / 12.0).exp())
            .sum::<f64>();
    assert!((straight - expected).abs() < 1e-10);
    s.mean_reversion = 50.0;
    assert_eq!(
        try_black_karasinski_frn_prices(&s, 0.0),
        Err(CallableBondError::InadmissibleGrid)
    );
    let a = Dual2::<1>::variable(0.15, 0);
    for j in [-3, -2, 0, 2, 3] {
        let row = black_karasinski_transition(a, 0.5, j, 3).unwrap();
        let mean = (Dual2::one() - a * 0.5) * j as f64;
        let first = row
            .iter()
            .fold(Dual2::zero(), |sum, (k, p)| sum + *p * *k as f64);
        let variance = row.iter().fold(Dual2::zero(), |sum, (k, p)| {
            let centered = Dual2::from_f64(*k as f64) - mean;
            sum + *p * centered * centered
        });
        assert!((first.d1[0] + j as f64 * 0.5).abs() < 1e-14);
        assert!(first.d2[0][0].abs() < 1e-14);
        assert!(variance.d1[0].abs() < 1e-14 && variance.d2[0][0].abs() < 1e-14);
    }
}

#[test]
fn callable_terminal_exercise_preserves_coupon_phase_and_schedule_precedence() {
    let mut b = CallableFixedRateBond {
        face_amount: 100.0,
        coupon_rate: 0.1,
        coupon_times: vec![0.96, 1.0],
        maturity: 1.0,
        schedule: vec![],
    };
    for time in [0.96, 1.0] {
        for (is_call, strike, terminal) in [(true, 90.0, 100.0), (false, 120.0, 130.0)] {
            b.schedule = vec![BondCallability {
                exercise_time: time,
                clean_strike: strike,
                is_call,
            }];
            let price = b.try_tree_callable_bond_price(0.03, 0.02, 0.0, 10).unwrap();
            assert!((price - terminal * (-0.03_f64).exp()).abs() < 1e-11);
        }
    }
    b.schedule.push(BondCallability {
        exercise_time: 1.0,
        clean_strike: 90.0,
        is_call: true,
    });
    assert!((b.tree_callable_bond_price(0.0, 0.0, 0.0, 10) - 100.0).abs() < 1e-12);
    b.schedule.reverse();
    assert!((b.tree_callable_bond_price(0.0, 0.0, 0.0, 10) - 130.0).abs() < 1e-12);
    for time in [-0.01, 1.01, f64::NAN, f64::INFINITY] {
        b.schedule[0].exercise_time = time;
        assert!(b.try_tree_callable_bond_price(0.0, 0.0, 0.0, 10).is_err());
    }
    b.maturity = 0.0;
    b.coupon_times.clear();
    b.schedule = vec![BondCallability {
        exercise_time: 0.0,
        clean_strike: 120.0,
        is_call: false,
    }];
    assert_eq!(b.try_tree_callable_bond_price(0.0, 0.0, 0.0, 0), Ok(120.0));
    assert!(std::panic::catch_unwind(|| b.solve_callable_bond_oas(120.0, 0.0, 0.0, 0)).is_err());
}

#[test]
fn callable_oas_expands_brackets_checks_residuals_and_preserves_ift_jets() {
    fn spec<T: Real>(target: T) -> CallableBondOasSpec<T> {
        CallableBondOasSpec {
            market_dirty_price: target,
            face_amount: T::from_f64(100.0),
            coupon_rate: T::zero(),
            payment_times: vec![1.0],
            call_price: None,
            put_price: None,
            short_rate: T::zero(),
            short_rate_vol: T::zero(),
            tree_steps: 4,
            smoothing_eps: 1e-8,
        }
    }
    for target in [1.0, 10_000.0] {
        let s = spec(target);
        let report = try_analyze_callable_bond_oas_ad(&s).unwrap();
        assert!((report.oas - (100.0 / target).ln()).abs() < 1e-10);
        assert!(
            (price_callable_tree_generic(&s, report.oas).0 - target).abs()
                <= 1e-6 * target.max(1.0)
        );
    }
    let ad = try_analyze_callable_bond_oas_ad(&spec(Dual2::<1>::variable(1.0, 0)))
        .unwrap()
        .oas;
    assert!((ad.d1[0] + 1.0).abs() < 1e-8);
    assert!((ad.d2[0][0] - 1.0).abs() < 3e-5);
    for target in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(try_analyze_callable_bond_oas_ad(&spec(target)).is_err());
    }
    let mut impossible = spec(1.0);
    impossible.face_amount = 0.0;
    assert!(try_analyze_callable_bond_oas_ad(&impossible).is_err());
    impossible.payment_times.clear();
    assert!(try_analyze_callable_bond_oas_ad(&impossible).is_err());
}

#[test]
fn half_maturity_call_preserves_prior_income_and_reprices_the_forward_tail() {
    fn value<T: Real>(
        [y, c, k, vol]: [T; 4],
        spread: f64,
        maturity: f64,
    ) -> FabozziEffectiveDurationOasAnalytics<T> {
        evaluate_fabozzi_tuckman_effective_duration_and_convexity_oas(
            &FabozziEffectiveDurationOasSpec {
                benchmark_yield_y0: y,
                option_adjusted_spread_oas: T::from_f64(spread),
                coupon_rate_c: c,
                call_price_k: k,
                bond_price_volatility_sigma: vol,
                parallel_yield_shift_dy: T::from_f64(0.0025),
                maturity_years_t: T::from_f64(maturity),
            },
        )
    }
    // Five units of coupons are due before the call and five afterwards.
    for (strike, vol, expected) in [
        (100., 0., 105.),
        (105., 0., 110.),
        (110., 0., 110.),
        (105., 0.1, 110. - 10. / (2. * std::f64::consts::PI).sqrt()),
    ] {
        let q = value([0., 0.05, strike, vol], 0., 2.);
        assert!((q.callable_bond_price - expected).abs() < 1e-12, "{q:?}");
    }
    // A zero coupon worth 92 today is worth 96 at exercise. All three
    // shifted valuations therefore deliver 95 one year from now.
    let h = 0.0025_f64;
    let q = value([0.04, 0., 95., 0.], 0., 2.);
    assert!((q.callable_bond_price - 95. * (-0.04_f64).exp()).abs() < 1e-12);
    assert!((q.effective_duration - h.sinh() / h).abs() < 1e-12);
    assert!((q.effective_convexity - (2. * (0.5 * h).sinh() / h).powi(2)).abs() < 1e-10);

    let x = [0.042, 0.056, 100.5, 0.065];
    let q = value(
        std::array::from_fn(|i| Dual::<4>::variable(x[i], i)),
        0.0085,
        5.,
    );
    // Compute the forward independently by subtracting discounted income.
    let reference = |[y, c, k, vol]: [f64; 4]| {
        let price = |dy: f64| {
            let r = y + 0.0085 + dy;
            let df = (-r * 2.5_f64).exp();
            let straight = 100. * (df * df + c * (1. - df * df) / r);
            let first = 100. * c * (1. - df) / r;
            let gap = (straight - first) / df - k;
            let width = 100. * vol * 2.5_f64.sqrt();
            let z = gap / width;
            straight - df * (gap * z.norm_cdf() + width * z.norm_pdf())
        };
        let (p, dn, up) = (price(0.), price(-h), price(h));
        [
            p,
            (dn - up) / (2. * h * p),
            (dn + up - 2. * p) / (p * h * h),
        ]
    };
    let metrics = [
        q.callable_bond_price,
        q.effective_duration,
        q.effective_convexity,
    ];
    for (metric, expected) in metrics.iter().zip(reference(x)) {
        assert!((metric.val - expected).abs() < 2e-9);
    }
    assert_dual_lanes_match_fd(&metrics, 1e-5, 5e-5, true, |i, bump| {
        let mut bumped = x;
        bumped[i] += bump;
        reference(bumped)
    });
}

#[test]
fn coupon_annuities_preserve_zero_negative_rates_and_dual2_limits() {
    fn coupon<T: Real>(rate: T) -> T {
        evaluate_despiegeleer_mandatory_convertible_decs_and_percs(
            &DeSpiegeleerMandatoryConvertibleDecsSpec {
                par_amount: T::from_f64(100.0),
                spot_price: T::from_f64(100.0),
                lower_strike_kl: T::from_f64(90.0),
                upper_strike_ku: T::from_f64(110.0),
                decs_coupon_rate: T::from_f64(0.05),
                risk_free_rate: rate,
                credit_spread: T::zero(),
                dividend_yield: T::zero(),
                lower_strike_vol: T::from_f64(0.2),
                upper_strike_vol: T::from_f64(0.2),
                maturity_years: T::from_f64(2.0),
            },
        )
        .fixed_coupon_strip_pv
    }
    let jet = coupon(Dual2::<1>::variable(0.0, 0));
    assert_eq!(jet.val, 10.0);
    assert_eq!(jet.d1[0], -10.0);
    assert!((jet.d2[0][0] - 40.0 / 3.0).abs() < 1e-13);
    for r in [-0.1_f64, -1e-8, 1e-8, 0.1] {
        assert!((coupon(r) - 5.0 * -(-2.0 * r).exp_m1() / r).abs() < 1e-12);
    }
    let zero = Dual2::<1>::variable(0.0, 0);
    let free = evaluate_fabozzi_tuckman_effective_duration_and_convexity_oas(
        &FabozziEffectiveDurationOasSpec {
            benchmark_yield_y0: zero,
            option_adjusted_spread_oas: Dual2::zero(),
            coupon_rate_c: Dual2::from_f64(0.05),
            call_price_k: Dual2::from_f64(110.0),
            bond_price_volatility_sigma: Dual2::from_f64(0.1),
            parallel_yield_shift_dy: Dual2::from_f64(0.001),
            maturity_years_t: Dual2::from_f64(2.0),
        },
    )
    .option_free_bond_price;
    assert!((free.val - 110.0).abs() < 1e-12);
    assert!((free.d1[0] + 210.0).abs() < 1e-12);
    assert!((free.d2[0][0] - (400.0 + 40.0 / 3.0)).abs() < 1e-12);
    for (r, spread) in [(0.0, 0.0), (-0.01, 0.01), (-0.02, 0.01)] {
        let floor = evaluate_tsiveriotis_fernandes_split_discount_convertible(
            &TsiveriotisFernandesSplitConvertibleSpec {
                stock_price_s0: 100.0,
                conversion_ratio_cr: 1.0,
                par_redemption_value: 100.0,
                annual_coupon_rate_c: 0.05,
                risk_free_rate_r: r,
                credit_spread_sc: spread,
                dividend_yield_q: 0.0,
                equity_volatility_sigma: 0.2,
                maturity_years_t: 2.0,
            },
        )
        .risky_straight_bond_floor;
        let rate: f64 = r + spread;
        let integral = if rate == 0.0 {
            2.0
        } else {
            -(-rate * 2.0).exp_m1() / rate
        };
        assert!((floor - 100.0 * (-rate * 2.0).exp() - 5.0 * integral).abs() < 1e-12);
    }
}

#[test]
fn tf_and_step_up_keep_the_stochastic_atm_split_for_tiny_volatility() {
    for vol in [5e-15_f64, 1e-20, 1e-14, 1e-10, 1e-8] {
        let mut bond = notice_bond(Dual2::<2>::from_value(10.));
        bond.call_price = None;
        bond.rate = Dual2::variable(0., 0);
        bond.vol = Dual2::variable(vol, 1);
        let (price, cash) = try_price_convertible_bond_tf(&bond, 1).unwrap();
        // Between the two exercise boundaries, V = 100(1+exp(-r))/(1+exp(-h)).
        let q = 1. / (1. + (-vol).exp());
        let vega = 100. * q * (1. - q);
        assert!((cash.val - 100. * q).abs() < 1e-12);
        assert!((cash.d1[1] - vega).abs() < 1e-12);
        assert!((price.d1[0] + 100. * q).abs() < 1e-12);
        assert!((price.d1[1] - 2. * vega).abs() < 1e-12);
        assert!((price.d2[0][0] - 100. * q).abs() < 1e-12);
        assert!((price.d2[0][1] + vega).abs() < 1e-12);
        assert!((price.d2[1][1] - 2. * vega * (1. - 2. * q)).abs() < 1e-12);
        let step = StepUpConvertibleBondSpec {
            spot: 100.,
            maturity: 1.,
            vol,
            rate: 0.,
            credit_spread: 0.,
            coupon_times: vec![],
            coupon_rates: vec![],
            ..step_up_spec()
        };
        for use_goldman_sachs_discounting in [false, true] {
            let mut step = step.clone();
            step.use_goldman_sachs_discounting = use_goldman_sachs_discounting;
            let (result, g) = try_step_up_convertible_greeks_dual6(&step, 1).unwrap();
            assert!((result.total_price - price.val).abs() < 1e-12);
            assert!((result.conversion_probability - (1. - q)).abs() < 1e-14);
            assert!((result.bond_floor - 100. * q).abs() < 1e-12);
            assert!((g[0] - q).abs() < 1e-12);
            assert!((g[1] - price.d1[1]).abs() < 1e-12);
            assert!((g[2] - price.d1[0]).abs() < 1e-12);
        }
    }
}

#[test]
fn crr_notice_counts_rare_conversion_in_main_tree_and_during_countdown() {
    let mut bond = notice_bond(10.);
    bond.vol = 600.;
    bond.rate = -200.;
    bond.credit_spread = 200.;
    for call_price in [None, Some(80.)] {
        bond.call_price = call_price;
        let spec = NoticePeriodConvertibleSpec {
            bond: bond.clone(),
            notice_period: 1.,
            soft_call_trigger_spot: 10.,
            dividend_time: None,
            dividend_amount: 0.,
        };
        let (price, cash) = try_price_convertible_bond_with_notice(&spec, 1, 1).unwrap();
        assert!((cash - call_price.unwrap_or(100.)).abs() < 1e-12);
        assert!((price - cash - 100.).abs() < 1e-11);
    }
}

#[test]
fn crr_notice_checks_the_log_carry_even_if_a_negative_probability_rounds_to_zero() {
    use ql_ad::{TapeScope, TapeVar};
    let guard = TapeScope::guard_with_hessian();
    let mut bond = notice_bond(TapeScope::with_active(|tx| tx.input(10.)));
    bond.vol = TapeVar::from_f64(600.);
    bond.rate = TapeVar::from_f64(-601.);
    bond.credit_spread = TapeVar::from_f64(601.);
    let spec = NoticePeriodConvertibleSpec {
        bond,
        notice_period: TapeVar::one(),
        soft_call_trigger_spot: TapeVar::from_f64(10.),
        dividend_time: None,
        dividend_amount: TapeVar::zero(),
    };
    let before = TapeScope::with_active(|tx| tx.len());
    assert!(matches!(
        try_price_convertible_bond_with_notice(&spec, 1, 1),
        Err(ConvertibleBondError::InvalidInput(_))
    ));
    assert_eq!(guard.stop().unwrap().len(), before);
}

#[test]
fn crr_rare_up_state_keeps_its_discounted_equity_value() {
    // At h=600, zero dividend and offsetting rate and spread, the down
    // state pays 100 of debt and the up state contributes 100 of stock.
    // At r=-200 the up probability alone rounds to zero.
    for rate in [-100., -120., -200.] {
        let c = Dual2::<1>::from_value;
        let mut bond = notice_bond(Dual2::variable(10., 0));
        bond.call_price = None;
        bond.rate = c(rate);
        bond.credit_spread = c(-rate);
        bond.vol = c(600.);
        let (price, cash) = try_price_convertible_bond_tf(&bond, 1).unwrap();
        assert!((price.val - 200.).abs() < 1e-11);
        assert!((cash.val - 100.).abs() < 1e-11);
        assert!((price.d1[0] - 10.).abs() < 1e-12);
        assert_eq!(price.d2[0][0], 0.);
        let step = StepUpConvertibleBondSpec {
            spot: 100.,
            maturity: 1.,
            vol: 600.,
            rate,
            credit_spread: -rate,
            recovery_rate: 0.,
            coupon_times: vec![],
            coupon_rates: vec![],
            use_goldman_sachs_discounting: false,
            ..step_up_spec()
        };
        let (result, g) = try_step_up_convertible_greeks_dual6(&step, 1).unwrap();
        assert!((result.total_price - 200.).abs() < 1e-11);
        assert!((result.bond_floor - 100.).abs() < 1e-11);
        assert!((g[0] - 1.).abs() < 1e-12);
        assert!((g[2] + 100.).abs() < 1e-10);
    }
}

#[test]
fn crr_refinement_only_records_the_accepted_grid() {
    use ql_ad::{TapeScope, TapeVar};
    let run = |n| {
        let guard = TapeScope::guard_with_hessian();
        let r = TapeScope::with_active(|tx| tx.input(0.2));
        let mut bond = notice_bond(TapeVar::from_f64(10.));
        bond.call_price = None;
        bond.rate = r;
        bond.vol = TapeVar::from_f64(0.1);
        let price = try_price_convertible_bond_tf(&bond, n).unwrap().0;
        let tape = guard.stop().unwrap();
        (tape.len(), tape.value_grad_and_hessian(&price, &[r]))
    };
    assert_eq!(run(1), run(5));
}

#[test]
fn binding_calls_at_parity_propagate_the_selected_shares() {
    let step = StepUpConvertibleBondSpec {
        spot: 100.,
        maturity: 1.,
        rate: 0.,
        credit_spread: 0.,
        call_price: Some(100.),
        coupon_times: vec![],
        coupon_rates: vec![],
        ..step_up_spec()
    };
    let (result, g) = try_step_up_convertible_greeks_dual6(&step, 1).unwrap();
    assert_eq!((result.bond_floor, result.conversion_probability), (0., 1.));
    assert_eq!((g[0], g[4]), (1., 100.));
    let capped = price_step_up_convertible_bond(
        &StepUpConvertibleBondSpec {
            spot: 90.,
            put_price: Some(120.),
            ..step
        },
        1,
    );
    assert_eq!((capped.total_price, capped.bond_floor), (100., 100.));
    let c = Dual::<1>::from_value;
    let mut cross = cross_currency_spec(Dual::variable(100., 0), c(1.), c(0.));
    cross.mode = CrossCurrencyConvertibleMode::QuantoFixedFx {
        fixed_fx_rate: c(1.),
    };
    cross.call_price = Some(c(100.));
    let result = price_cross_currency_convertible_2d(&cross, 1);
    assert_eq!(result.debt_component.val, 0.);
    assert_eq!(result.total_price.d[0], 1.);
}

#[test]
fn tf_one_step_retains_the_equity_branch_at_large_log_jumps() {
    let c = Dual2::<1>::from_value;
    let terms = ConvertibleBondSpec {
        spot: Dual2::variable(100., 0),
        conversion_ratio: c(1.),
        face_value: c(100.),
        coupon_rate: c(0.),
        coupon_times: vec![],
        maturity: c(1.),
        rate: c(0.),
        div_yield: c(0.),
        credit_spread: c(0.),
        vol: c(600.),
        call_price: None,
        put_price: None,
    };
    // At zero carry p*u=1-p. One branch converts, the other redeems par.
    let (price, cash) = try_price_convertible_bond_tf(&terms, 1).unwrap();
    assert!((price.val - 200.).abs() < 1e-12 && (cash.val - 100.).abs() < 1e-12);
    assert!((price.d1[0] - 1.).abs() < 1e-14);
    assert_eq!(price.d2[0][0], 0.);
}

#[test]
fn checked_tf_and_coco_reject_invalid_financial_inputs_before_terminal_shortcuts() {
    let base = notice_bond(10.0);
    let mutations: [fn(&mut ConvertibleBondSpec<f64>); 12] = [
        |s| s.spot = -1.0,
        |s| s.spot = f64::NAN,
        |s| s.face_value = -1.0,
        |s| s.conversion_ratio = -1.0,
        |s| s.coupon_rate = -0.01,
        |s| s.credit_spread = -0.01,
        |s| s.vol = -0.1,
        |s| s.rate = f64::INFINITY,
        |s| s.div_yield = f64::NAN,
        |s| s.maturity = -1.0,
        |s| s.call_price = Some(-1.0),
        |s| s.put_price = Some(f64::NAN),
    ];
    assert_rejects_mutations(&base, &mutations, |s| {
        try_price_convertible_bond_tf(s, 10).is_err() && panics(|| price_convertible_bond_tf(s, 10))
    });
    assert!(try_price_convertible_bond_tf(&base, 0).is_err());
    assert!(try_price_convertible_bond_tf(&base, usize::MAX).is_err());
    let equity = ConvertibleBondSpec {
        face_value: 0.0,
        coupon_rate: 0.0,
        maturity: 0.0,
        ..base
    };
    assert_eq!(
        try_price_convertible_bond_tf(&equity, 0).unwrap(),
        (100.0, 0.0)
    );
    let mut coco = CocoBondSpec {
        face_value: 100.0,
        coupon_rate: 0.0,
        coupon_times: vec![],
        maturity: 1.0,
        rate: 0.0,
        credit_spread: 0.0,
        spot: 40.0,
        trigger_barrier: 50.0,
        div_yield: 0.0,
        eq_vol: 0.2,
        trigger_payoff: CocoTriggerPayoff::WriteDown {
            recovery_fraction: 0.4,
        },
    };
    for recovery in [-0.01, 1.01, f64::NAN, f64::INFINITY] {
        coco.trigger_payoff = CocoTriggerPayoff::WriteDown {
            recovery_fraction: recovery,
        };
        assert!(try_price_coco_bond_ds(&coco).is_err());
        assert!(std::panic::catch_unwind(|| price_coco_bond_ds(&coco)).is_err());
    }
    coco.trigger_payoff = CocoTriggerPayoff::WriteDown {
        recovery_fraction: 0.4,
    };
    let mutations: [fn(&mut CocoBondSpec<f64>); 8] = [
        |s| s.trigger_barrier = 0.0,
        |s| s.spot = 0.0,
        |s| s.eq_vol = -0.1,
        |s| s.credit_spread = -0.1,
        |s| s.face_value = -1.0,
        |s| s.maturity = -1.0,
        |s| s.coupon_times = vec![1.1],
        |s| {
            s.trigger_payoff = CocoTriggerPayoff::EquityConversion {
                conversion_price: 0.0,
            }
        },
    ];
    assert_rejects_mutations(&coco, &mutations, |s| try_price_coco_bond_ds(s).is_err());
    coco.maturity = 0.0;
    assert_eq!(try_price_coco_bond_ds(&coco).unwrap().dirty_price, 40.0);
    coco.spot = 100.0;
    assert_eq!(try_price_coco_bond_ds(&coco).unwrap().dirty_price, 100.0);
    coco.face_value = 0.0;
    assert_eq!(try_price_coco_bond_ds(&coco).unwrap().dirty_price, 0.0);
}

#[test]
fn tiny_maturity_oas_and_tree_jets_match_zero_coupon_oracles() {
    type D = Dual2<3>;
    let t = 1e-8;
    for vol in [0.0, 0.1] {
        let mut s = generic_oas_spec(
            D::variable(0.0, 0),
            D::from_value(vol),
            D::variable(99.99999, 1),
        );
        s.face_amount = D::variable(100.0, 2);
        s.payment_times = vec![t];
        s.tree_steps = 4;
        s.smoothing_eps = 0.0;
        let r = try_analyze_callable_bond_oas_ad(&s).unwrap();
        let expected = (s.face_amount / s.market_dirty_price).ln() / t - s.short_rate;
        assert!((r.oas.val - 10.000000505039328).abs() < 1e-7, "{:?}", r.oas);
        let price = price_callable_tree_generic(&s, r.oas).0;
        assert_dual2_jets_close(r.oas, expected, [1e-7, 2e-9, 2e-9], true);
        assert_dual2_jets_close(price, s.market_dirty_price, [6e-14, 1e-13, 1e-12], false);
        assert!((r.effective_duration.val / t - 1.0).abs() < 1e-14);
        assert!((r.effective_convexity.val / (t * t) - 1.0).abs() < 1e-14);

        let mut direct = generic_oas_spec(
            D::variable(0.03, 0),
            D::from_value(vol),
            D::from_value(99.99999),
        );
        direct.payment_times = vec![t];
        direct.tree_steps = 4;
        let spread = D::variable(10.0, 1);
        let got = price_callable_tree_generic(&direct, spread).0;
        let exact = direct.face_amount * (-(direct.short_rate + spread) * t).exp();
        assert!((got.val - exact.val).abs() < 5e-14);
        for i in 0..2 {
            assert!((got.d1[i] / exact.d1[i] - 1.0).abs() < 1e-14);
            for j in 0..2 {
                assert!((got.d2[i][j] / exact.d2[i][j] - 1.0).abs() < 1e-14);
            }
        }
    }
    let mut first = generic_oas_spec(
        Dual::<2>::variable(0.0, 0),
        Dual::from_value(0.0),
        Dual::variable(99.99999, 1),
    );
    first.payment_times = vec![t];
    first.tree_steps = 4;
    let first = try_analyze_callable_bond_oas_ad(&first).unwrap().oas;
    assert!((first.d[0] + 1.0).abs() < 1e-14);
    assert!((first.d[1] * (t * 99.99999) + 1.0).abs() < 1e-14);
}

#[test]
fn generic_oas_rejects_unrepresentable_time_and_state_prices() {
    let mut s = generic_oas_spec(0.0, 0.0, 99.99999);
    s.payment_times = vec![f64::from_bits(1)];
    s.tree_steps = 4;
    assert!(matches!(
        try_analyze_callable_bond_oas_ad(&s),
        Err(CallableBondError::InvalidInput(
            "unrepresentable tree time step"
        ))
    ));
    s.payment_times = vec![1.0];
    for (rate, vol) in [(1e308, 0.0), (-1e308, 0.0), (0.0, 1e308)] {
        s.short_rate = rate;
        s.short_rate_vol = vol;
        assert!(try_analyze_callable_bond_oas_ad(&s).is_err());
    }
    s.payment_times.clear();
    assert_eq!(price_callable_tree_generic(&s, 0.0), (0.0, 0.0));
    assert!(try_analyze_callable_bond_oas_ad(&s).is_err());
}

#[test]
fn callable_black_maturity_exercise_includes_only_residual_principal() {
    for coupon_rate in [0.0, 0.1] {
        for rate in [-0.02_f64, 0.0, 0.03] {
            for (is_call, strike) in [(true, 90.0), (false, 110.0)] {
                let mut bond = CallableFixedRateBond {
                    face_amount: 100.0,
                    coupon_rate,
                    coupon_times: if coupon_rate == 0.0 {
                        vec![]
                    } else {
                        vec![0.5, 1.0]
                    },
                    maturity: 1.0,
                    schedule: vec![BondCallability {
                        exercise_time: 1.0,
                        clean_strike: strike,
                        is_call,
                    }],
                };
                let expected = strike * (-rate).exp()
                    + 50.0 * coupon_rate * ((-0.5 * rate).exp() + (-rate).exp());
                let black = bond.black_callable_bond_price(rate, 0.2);
                let tree = bond.tree_callable_bond_price(rate, 0.0, 0.0, 40);
                assert!((black - expected).abs() < 1e-12);
                assert!((tree - expected).abs() < 1e-11);
                // The clean forward approaches redemption from before maturity;
                // admitted roundoff after maturity must not create negative tenor.
                for time in [1.0 - 1e-8, 1.0 + 5e-13] {
                    bond.schedule[0].exercise_time = time;
                    assert!((bond.black_callable_bond_price(rate, 0.2) - expected).abs() < 2e-7);
                }
            }
        }
    }
}

#[test]
fn callable_black_dirty_forward_vol_scaling_high_rates_and_ad() {
    use ql_vol::black76_price;

    // 1. Mid-coupon call and put parity against Black-76 on (P_dirty, K_clean + A, sigma_p_dirty)
    let rate = 0.06_f64;
    let yield_vol = 0.35_f64;
    let exercise = 2.8_f64;
    let coupon_times = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let accrued = 8.0_f64; // 10% annual coupon accrued for 0.8y
    let mut dirty_fwd = 100.0 * (-rate * (5.0 - exercise)).exp();
    let mut weighted = (5.0 - exercise) * dirty_fwd;
    for &t in &[3.0_f64, 4.0, 5.0] {
        let tau = t - exercise;
        let pv = 10.0 * (-rate * tau).exp();
        dirty_fwd += pv;
        weighted += tau * pv;
    }
    let clean_fwd = dirty_fwd - accrued;
    let duration = weighted / dirty_fwd;
    let sigma_p = yield_vol * duration * rate.abs();
    let df_ex = (-rate * exercise).exp();

    for is_call in [true, false] {
        for clean_strike in [clean_fwd, clean_fwd + 4.0] {
            let bond = CallableFixedRateBond {
                face_amount: 100.0,
                coupon_rate: 0.10,
                coupon_times: coupon_times.clone(),
                maturity: 5.0,
                schedule: vec![BondCallability {
                    exercise_time: exercise,
                    clean_strike,
                    is_call,
                }],
            };
            let opt_dirty = black76_price(
                dirty_fwd,
                clean_strike + accrued,
                sigma_p,
                exercise,
                df_ex,
                is_call,
            );
            let opt_clean_bug = black76_price(
                dirty_fwd - accrued,
                clean_strike,
                sigma_p,
                exercise,
                df_ex,
                is_call,
            );
            assert!(
                (opt_dirty - opt_clean_bug).abs() > 0.1,
                "mid-coupon dirty vs clean vol scaling should differ materially: dirty={opt_dirty} clean={opt_clean_bug}"
            );
            let expected = if is_call {
                bond.straight_bond_npv(rate) - opt_dirty
            } else {
                bond.straight_bond_npv(rate) + opt_dirty
            };
            let got = bond.black_callable_bond_price(rate, yield_vol);
            assert!(
                (got - expected).abs() < 1e-12,
                "is_call={is_call} K={clean_strike}: got={got} expected={expected}"
            );
        }
    }

    // 2. High-rate regime where P_clean < 0 < P_dirty must price cleanly and positively
    let hi_rate = 8.0_f64;
    let hi_ex = 1.8_f64;
    let hi_accrued = 36.0_f64; // 20% * 2y coupon = 40, accrued 1.8/2.0 = 36
    let hi_dirty = 140.0 * (-hi_rate * 0.2).exp();
    assert!(
        hi_dirty > 0.0 && hi_dirty - hi_accrued < 0.0,
        "expected P_clean < 0 < P_dirty, got dirty={hi_dirty}, accrued={hi_accrued}"
    );
    let hi_dur = 0.2_f64;
    let hi_sigma_p = yield_vol * hi_dur * hi_rate;
    let hi_df = (-hi_rate * hi_ex).exp();
    for is_call in [true, false] {
        let clean_strike = 10.0;
        let bond = CallableFixedRateBond {
            face_amount: 100.0,
            coupon_rate: 0.20,
            coupon_times: vec![2.0],
            maturity: 2.0,
            schedule: vec![BondCallability {
                exercise_time: hi_ex,
                clean_strike,
                is_call,
            }],
        };
        let got = bond.black_callable_bond_price(hi_rate, yield_vol);
        let opt = black76_price(
            hi_dirty,
            clean_strike + hi_accrued,
            hi_sigma_p,
            hi_ex,
            hi_df,
            is_call,
        );
        let expected = if is_call {
            bond.straight_bond_npv(hi_rate) - opt
        } else {
            bond.straight_bond_npv(hi_rate) + opt
        };
        assert!(got.is_finite() && got > 0.0, "is_call={is_call}: got={got}");
        assert!(
            (got - expected).abs() < 1e-12,
            "high-rate is_call={is_call}: got={got} expected={expected}"
        );
    }

    // 3. Dual<3> AD parity wrt (rate, yield_vol, clean_strike) vs analytic Black-76 and central FD
    type D3 = Dual<3>;
    let k0 = 115.0_f64;
    for is_call in [true, false] {
        let r_ad = D3::variable(rate, 0);
        let v_ad = D3::variable(yield_vol, 1);
        let k_ad = D3::variable(k0, 2);
        let bond_ad = CallableFixedRateBond {
            face_amount: D3::from_value(100.0),
            coupon_rate: D3::from_value(0.10),
            coupon_times: coupon_times.iter().map(|&t| D3::from_value(t)).collect(),
            maturity: D3::from_value(5.0),
            schedule: vec![BondCallability {
                exercise_time: D3::from_value(exercise),
                clean_strike: k_ad,
                is_call,
            }],
        };
        let ad = bond_ad.black_callable_bond_price(r_ad, v_ad);

        let eval = |r: f64, v: f64, k: f64| {
            CallableFixedRateBond {
                face_amount: 100.0,
                coupon_rate: 0.10,
                coupon_times: coupon_times.clone(),
                maturity: 5.0,
                schedule: vec![BondCallability {
                    exercise_time: exercise,
                    clean_strike: k,
                    is_call,
                }],
            }
            .black_callable_bond_price(r, v)
        };
        let h = 1e-6;
        let fd = [
            (eval(rate + h, yield_vol, k0) - eval(rate - h, yield_vol, k0)) / (2.0 * h),
            (eval(rate, yield_vol + h, k0) - eval(rate, yield_vol - h, k0)) / (2.0 * h),
            (eval(rate, yield_vol, k0 + h) - eval(rate, yield_vol, k0 - h)) / (2.0 * h),
        ];
        assert!((ad.val - eval(rate, yield_vol, k0)).abs() < 1e-12);
        for i in 0..3 {
            assert!(
                (ad.d[i] - fd[i]).abs() < 1e-6 * (1.0 + fd[i].abs()),
                "is_call={is_call} d[{i}]={} vs fd={}",
                ad.d[i],
                fd[i]
            );
        }
    }
}

#[test]
fn nss_zero_time_right_jets_and_parameter_time_mixed_derivatives() {
    type D = Dual2<7>;
    let curve = NelsonSiegelSvensson {
        reference_date: Date(0),
        beta0: D::variable(0.03, 0),
        beta1: D::variable(-0.01, 1),
        beta2: D::variable(0.02, 2),
        beta3: D::variable(0.01, 3),
        tau1: D::variable(1.0, 4),
        tau2: D::variable(2.0, 5),
    };
    let time = D::variable(0.0, 6);
    let z = curve.zero_rate(time);
    let f = curve.forward_rate(time);
    let df = curve.discount_factor(time);
    let z0 = 0.02;
    let z1 = 0.0175;
    let z2 = (-0.01 - 2.0 * 0.02) / 3.0 - 2.0 * 0.01 / 12.0;
    assert!((z.val - z0).abs() < 1e-16);
    assert_eq!(f.val, z.val);
    assert_eq!(df.val, 1.0);
    assert!((z.d1[6] - z1).abs() < 1e-16);
    assert!((f.d1[6] - 2.0 * z1).abs() < 1e-16);
    assert!((df.d1[6] + z0).abs() < 1e-16);
    assert!((z.d2[6][6] - z2).abs() < 1e-16);
    assert!((f.d2[6][6] - 3.0 * z2).abs() < 1e-16);
    assert!((df.d2[6][6] - (z0 * z0 - 2.0 * z1)).abs() < 1e-16);
    for (i, mixed) in [0.0, -0.5, 0.5, 0.25, -0.015, -0.00125]
        .into_iter()
        .enumerate()
    {
        assert!((z.d2[i][6] - mixed).abs() < 1e-16);
        assert!((f.d2[i][6] - 2.0 * mixed).abs() < 1e-16);
        assert!((df.d2[i][6] - if i < 2 { -1.0 } else { 0.0 }).abs() < 1e-16);
        assert_eq!(z.d2[i][6], z.d2[6][i]);
        assert_eq!(f.d2[i][6], f.d2[6][i]);
        assert_eq!(df.d2[i][6], df.d2[6][i]);
    }
    assert_eq!(curve.discount_factor(D::variable(-1.0, 6)).val, 1.0);
    assert_eq!(curve.discount_factor(D::variable(-1.0, 6)).d1, [0.0; 7]);
    let first = NelsonSiegelSvensson {
        reference_date: Date(0),
        beta0: Dual::from_value(0.03),
        beta1: Dual::from_value(-0.01),
        beta2: Dual::from_value(0.02),
        beta3: Dual::from_value(0.01),
        tau1: Dual::one(),
        tau2: Dual::from_value(2.0),
    };
    let t = Dual::<1>::variable(0.0, 0);
    assert!((first.zero_rate(t).d[0] - z1).abs() < 1e-16);
    assert!((first.forward_rate(t).d[0] - 2.0 * z1).abs() < 1e-16);
    assert!((first.discount_factor(t).d[0] + z0).abs() < 1e-16);
}

#[test]
fn nss_loading_crossover_jets_match_integrated_forward() {
    type D = Dual2<3>;
    let curve = NelsonSiegelSvensson {
        reference_date: Date(0),
        beta0: D::from_value(0.03),
        beta1: D::variable(-0.01, 0),
        beta2: D::from_value(0.02),
        beta3: D::from_value(0.01),
        tau1: D::variable(1.0, 1),
        tau2: D::from_value(2.0),
    };
    for time in [
        0.0, 1e-8, 0.999e-4, 1e-4, 1.001e-4, 0.999999, 1.0, 1.000001, 2.0,
    ] {
        let t = D::variable(time, 2);
        let got = curve.zero_rate(t);
        // z(t) = integral_0^1 f(u*t) du; this independent oracle avoids
        // the cancellation-prone loading quotient altogether.
        let mut expected = D::zero();
        for n in 0..=1024 {
            let weight = if n == 0 || n == 1024 {
                1.0
            } else if n % 2 == 0 {
                2.0
            } else {
                4.0
            };
            expected += curve.forward_rate(t * (n as f64 / 1024.0)) * weight;
        }
        expected /= D::from_value(3.0 * 1024.0);
        assert_dual2_jets_close(got, expected, [2e-14, 2e-13, 2e-12], false);
        let df = curve.discount_factor(t);
        let f = curve.forward_rate(t);
        assert!((f.val - got.val - time * got.d1[2]).abs() < 1e-15);
        assert!((df.d1[2] + f.val * df.val).abs() < 1e-15);
        assert!((df.d2[2][2] - (f.val * f.val - f.d1[2]) * df.val).abs() < 1e-15);
    }
}

#[test]
fn monthly_mortgages_repay_the_last_balance_at_any_scale() {
    let curve = FlatForwardCurve::new(Date::EPOCH, 0.);
    for (face, wac) in [
        (100., 1.25e-13),
        (100., 1.21e-13),
        (1e-13, 0.),
        (1e-20, 0.05),
    ] {
        let s = AgencyMbsSpec {
            original_balance: face,
            wac,
            pass_through_rate: 0.,
            term_months: 1,
            seasoning_months: 0,
            prepayment: PrepaymentModel::ConstantCpr(0.),
        };
        let (price, wal) = price_agency_mbs(&s, &curve, 0.);
        assert_eq!(price, face);
        assert!((wal - 1. / 12.).abs() < 1e-15);
        assert!(solve_mbs_oas(&s, &curve, face).unwrap().abs() < 1e-13);
        let strip = analyze_davidson_levin_mbs_io_po_strips(&DavidsonLevinIoPoStripMbsSpec {
            notional: face,
            wac_annual: wac,
            pass_through_coupon_annual: 0.,
            current_mortgage_rate: 0.,
            discount_rate_annual: 0.,
            remaining_months: 1,
            loan_age_months: 0,
            turnover_base_cpr: 0.,
            max_refi_cpr: 0.,
            refi_slope: 0.,
            refi_threshold_spread: 0.,
            burnout_exponent: 0.,
            rate_bump_bps: 1.,
        });
        assert_eq!(strip.po_strip_price, face);
        assert_eq!(strip.strip_replication_error, 0.);
        assert!((strip.weighted_average_life_years - wal).abs() < 1e-15);
        assert!((strip.po_effective_duration - wal).abs() < 1e-10);
        let pool = price_specified_pool_mbs(
            &SpecifiedPoolMbsSpec {
                original_balance: face,
                wac,
                pass_through_rate: 0.,
                term_months: 1,
                seasoning_months: 0,
                cpr_min: 0.1,
                cpr_max: 0.1,
                refi_slope: 0.,
                refi_inflection: 0.,
                primary_secondary_spread: 0.,
                cdr: 0.12,
                loss_severity: 0.5,
            },
            &curve,
            0.,
        );
        assert!(((pool.pv + pool.total_credit_loss) / face - 1.).abs() < 1e-15);
        assert_eq!(pool.total_prepaid_principal, 0.);
        assert!((pool.wal - wal).abs() < 1e-15);
    }
}

#[test]
fn specified_mortgage_pool_has_finite_risk_in_the_zero_refinancing_limit() {
    let c = Dual2::<1>::from_value;
    let curve = FlatForwardCurve::new(Date::EPOCH, c(0.03));
    let pool = price_specified_pool_mbs(
        &SpecifiedPoolMbsSpec {
            original_balance: c(100.),
            wac: c(0.05),
            pass_through_rate: c(0.04),
            term_months: 12,
            seasoning_months: 30,
            cpr_min: c(0.),
            cpr_max: c(0.5),
            refi_slope: c(100.),
            refi_inflection: c(0.),
            primary_secondary_spread: Dual2::variable(10., 0),
            cdr: c(0.),
            loss_severity: c(0.),
        },
        &curve,
        c(0.),
    );
    assert_eq!(pool.total_prepaid_principal.val, 0.);
    for metric in [pool.total_prepaid_principal, pool.pv, pool.wal] {
        assert_eq!(metric.d1, [0.]);
        assert_eq!(metric.d2, [[0.]]);
    }
}

#[test]
fn monthly_mortgage_paydown_is_smooth_at_zero_wac() {
    type D = Dual2<2>;
    let c = D::from_value;
    let curve = FlatForwardCurve::new(Date::EPOCH, c(0.));
    let wac = D::variable(0., 0);
    let cpr = D::variable(0.06, 1);
    let s = AgencyMbsSpec {
        original_balance: c(1.),
        wac,
        pass_through_rate: c(0.),
        term_months: 2,
        seasoning_months: 0,
        prepayment: PrepaymentModel::ConstantCpr(cpr),
    };
    // The first scheduled installment returns 1/(2 + monthly WAC) of principal.
    let survivor = (D::one() - 1. / (wac / 12. + 2.)) * (D::one() - cpr).powf(1. / 12.);
    let (price, wal) = price_agency_mbs(&s, &curve, c(0.));
    assert_dual2_jets_close(price, c(1.), [1e-14; 3], false);
    assert_dual2_jets_close(wal, (D::one() + survivor) / 12., [1e-14; 3], false);
    let roll = analyze_tba_dollar_roll(&TbaDollarRollSpec {
        front_clean_price: c(100.),
        back_clean_price: c(100.),
        wac,
        pass_through_rate: c(0.),
        remaining_months: 2,
        front_accrued_fraction: 0.,
        back_accrued_fraction: 0.,
        roll_period_years: 1. / 12.,
        assumed_cpr: cpr,
        repo_rate: c(0.),
    });
    assert_dual2_jets_close(roll.surviving_factor, survivor, [1e-14; 3], false);
}

#[test]
fn monthly_principal_matches_geometric_weights_at_extreme_rates() {
    let c = Dual2::<1>::from_value;
    let curve = FlatForwardCurve::new(Date::EPOCH, c(1.));
    for wac in [12., -10.8] {
        let s = AgencyMbsSpec {
            original_balance: c(1.),
            wac: Dual2::variable(wac, 0),
            pass_through_rate: c(0.),
            term_months: 360,
            seasoning_months: 0,
            prepayment: PrepaymentModel::ConstantCpr(c(0.)),
        };
        // With level payments, each principal payment grows by 1 + monthly WAC.
        let (mut weight, mut sum, mut pv) = (c(1.), c(0.), c(0.));
        for month in 1..=s.term_months {
            sum += weight;
            pv += weight * curve.discount_factor(month as f64 / 12.);
            weight *= s.wac / 12. + 1.;
        }
        let (actual, _) = price_agency_mbs(&s, &curve, c(0.));
        assert_dual2_jets_close(actual / (pv / sum), c(1.), [1e-12, 1e-11, 1e-9], false);
    }
}

#[test]
fn four_factor_strip_sensitivities_follow_the_active_prepayment_branch() {
    let c = Dual2::<1>::from_value;
    for (wac, rate, cap, beta, months) in [
        (0.20, 0.01, 1., 0., 360),
        (0.06, 0.06, 1e-6, 0., 120),
        (0.06, 0.06, 0.35, 0.5, 120),
        (0.06, 20., 0.35, 0., 12),
    ] {
        let report = evaluate_davidson_levin_four_factor_prepayment_io_po(
            &DavidsonLevinFourFactorIoPoSpec {
                initial_balance: c(1e6),
                gross_wac_rate: c(wac),
                net_passthrough_coupon: c(0.055),
                current_mortgage_rate: Dual2::variable(rate, 0),
                base_turnover_cpr: c(0.),
                max_refi_cpr: c(cap),
                burnout_sensitivity_beta: c(beta),
                seasonality_amplitude: c(0.),
                oas_discount_rate: c(0.045),
                num_periods: months,
            },
        );
        for (price, risk) in [
            (
                report.io_strip_present_value,
                report.io_effective_rate_sensitivity,
            ),
            (
                report.po_strip_present_value,
                report.po_effective_rate_sensitivity,
            ),
        ] {
            assert!((price.d1[0] - risk.val).abs() < 1e-7);
            assert!((price.d2[0][0] - risk.d1[0]).abs() < 1e-6);
        }
        if beta == 0. {
            let annual = if cap == 1. { 0.95 } else { 1e-6 };
            assert!((report.average_realized_cpr.val - annual).abs() < 1e-14);
        }
    }
}

#[test]
fn continuous_futures_convexity_keeps_zero_reversion_risk_and_tiny_cpr() {
    let c = Dual2::<1>::from_value;
    let k = Dual2::variable(0., 0);
    let r = evaluate_veronesi_fabozzi_futures_convexity_and_prepayment(
        &VeronesiFabozziConvexityPrepaymentSpec {
            forward_rate: c(0.04),
            short_rate_vol: c(0.015),
            mean_reversion_kappa: k,
            fixing_time_t1: c(4.),
            maturity_time_t2: c(4.25),
            wac_coupon: c(0.06),
            current_mortgage_rate: c(0.),
            min_cpr_turnover: c(1e-20),
            max_cpr_refi: c(1e-20),
            refi_steepness_gamma: c(40.),
            refi_incentive_threshold: c(0.005),
            pool_age_months: c(30.),
            psa_ramp_months: c(30.),
        },
    );
    // Integrate the quadratic Taylor expansion of exp(-k t).
    let b = |k: Dual2<1>, t: f64| (c(1.) - k * (0.5 * t) + k * k * (t * t / 6.)) * t;
    let u = b(k, 0.25);
    let v = b(k, 4.);
    let bias = u * (v * v + u * b(k * 2., 4.)) * (0.015 * 0.015 * 5000. / 0.25);
    assert_dual2_jets_close(r.vasicek_b_t1_t2, u, [1e-14; 3], false);
    assert_dual2_jets_close(
        r.futures_forward_convexity_bias_bps,
        bias,
        [1e-12; 3],
        false,
    );
    assert!((r.single_monthly_mortality_smm.val / r.scurve_cpr.val * 12. - 1.).abs() < 1e-14);
    assert!((r.effective_prepayment_duration.val - 27.5).abs() < 1e-13);
}

#[test]
fn monthly_pac_and_companion_replicate_the_surviving_mortgage_pool() {
    for (months, wac, speed) in [(3, 0., 180.), (24, 0.06, 180.), (360, 0.06, 900.)] {
        // A surviving level-payment loan follows the contractual balance
        // curve. The number of surviving loans changes with monthly PSA.
        let mut survival = 1.;
        let mut previous = 1.;
        let mut pv = 0.;
        let mut wal = 0.;
        let r: f64 = wac / 12.;
        for k in 1..=months {
            let t = k as f64 / 12.;
            let cpr = 0.002_f64 * k.min(30) as f64 * speed / 100.;
            survival *= (1. - cpr).powf(1. / 12.);
            let contractual = if wac == 0. {
                (months - k) as f64 / months as f64
            } else {
                let growth = (1. + r).powf(months as f64);
                (growth - (1. + r).powf(k as f64)) / (growth - 1.)
            };
            let balance = contractual * survival;
            let principal = previous - balance;
            pv += (principal + previous * 0.05 / 12.) * (-0.03 * t).exp();
            wal += principal * t;
            previous = balance;
        }
        for face in [100., 1e-100, 1e150] {
            let s = DavidsonLevinCmoPacCompanionSpec {
                initial_pool_balance: face,
                gross_wac_rate: wac,
                net_coupon_rate: 0.05,
                num_periods: months,
                pac_lower_psa: 100.,
                pac_upper_psa: 300.,
                realized_psa: speed,
                discount_yield: 0.03,
            };
            let out = evaluate_davidson_levin_cmo_pac_companion_waterfall(&s);
            let pac = out.pac_initial_par_share / face;
            let support = out.support_initial_par_share / face;
            assert!((0.0..=1.).contains(&pac) && (0.0..=1.).contains(&support));
            assert!((pac + support - 1.).abs() < 1e-13);
            let actual = (out.pac_present_value + out.support_present_value) / face;
            assert!((actual - pv).abs() < 1e-12, "{actual} {pv}");
            assert!(
                (pac * out.pac_wal_years + support * out.support_wal_years - wal).abs() < 1e-12
            );
            assert!(out.principal_waterfall_conservation_error / face < 1e-13);
        }
    }
}

#[test]
fn pac_arrears_are_paid_before_any_companion_principal() {
    // At 0 PSA the pool pays 20 a month. The 100–200 PSA plan cumulatively
    // calls for 80.026736 through month four, including earlier shortfalls.
    let r = price_cmo_waterfall(
        &CmoWaterfallSpec {
            original_balance: 100.,
            wac: 0.,
            pass_through_rate: 0.,
            term_months: 5,
            psa_speed: 0.,
            pac_collar_psa: Some((100., 200.)),
            tranches: [true, false]
                .map(|is_pac| CmoTrancheSpec {
                    initial_balance: if is_pac { 80. } else { 20. },
                    coupon_rate: 0.,
                    is_pac,
                })
                .to_vec(),
        },
        &FlatForwardCurve::new(Date::EPOCH, 0.),
        0.,
    );
    assert!((r.tranches[0].wal - 2.5 / 12.).abs() < 1e-14);
    assert!((r.tranches[1].wal - 5. / 12.).abs() < 1e-14);
}

fn fabozzi_pac_spec<T: Real>(wac: T) -> FabozziPacCompanionCmoSpec<T> {
    FabozziPacCompanionCmoSpec {
        initial_pool_balance: T::one(),
        wac_coupon: wac,
        tranche_coupon: T::from_f64(0.055),
        psa_lower_band: T::from_f64(100.),
        psa_upper_band: T::from_f64(250.),
        realized_psa_speed: T::from_f64(165.),
        discount_yield: T::from_f64(0.045),
    }
}

#[test]
fn fabozzi_pac_tracks_monthly_balances_and_actual_wal_ranges() {
    // Independent controls from contractual balances times PSA survival.
    // WAL equals the sum of opening balances divided by twelve times par.
    for face in [1e-150, 100., 1e150] {
        let r = evaluate_fabozzi_pac_companion_cmo_waterfall(&FabozziPacCompanionCmoSpec {
            initial_pool_balance: face,
            ..fabozzi_pac_spec(0.06)
        });
        for (x, expected) in [
            (r.pac_initial_principal / face, 0.9189550866725603),
            (r.companion_initial_principal / face, 0.0810449133274397),
            (r.pac_tranche_pv / face, 0.9426359038644245),
            (r.companion_tranche_pv / face, 0.08365848240750068),
            (r.pac_weighted_average_life, 2.827835062850862),
            (r.companion_weighted_average_life, 3.596663116011188),
            (r.companion_wal_variability_over_pac, 8.918377274495292),
            (r.principal_waterfall_conservation_error / face, 0.),
        ] {
            assert!((x - expected).abs() < 1e-12, "{x} vs {expected}");
        }
    }
    for (lo, hi, speed, ratio) in [
        (100., 250., 800., 5.570324394480996),
        (120., 680., 600., 18.389590262537098),
        (105., 207., 0., 7.974211573982812),
    ] {
        let r = evaluate_fabozzi_pac_companion_cmo_waterfall(&FabozziPacCompanionCmoSpec {
            psa_lower_band: lo,
            psa_upper_band: hi,
            realized_psa_speed: speed,
            ..fabozzi_pac_spec(0.06)
        });
        assert!((r.companion_wal_variability_over_pac - ratio).abs() < 1e-11);
    }
}

#[test]
fn fabozzi_pac_distinguishes_protected_absent_and_empty_tranches() {
    let mut s = fabozzi_pac_spec(0.);
    s.psa_lower_band = 0.;
    s.psa_upper_band = 500.;
    let protected = evaluate_fabozzi_pac_companion_cmo_waterfall(&s);
    assert_eq!(protected.companion_wal_variability_over_pac, f64::INFINITY);
    s.psa_upper_band = 0.;
    s.realized_psa_speed = 0.;
    let single = evaluate_fabozzi_pac_companion_cmo_waterfall(&s);
    assert_eq!(single.companion_initial_principal, 0.);
    assert_eq!(single.companion_tranche_pv, 0.);
    assert_eq!(single.companion_wal_variability_over_pac, 0.);
    assert!((single.pac_weighted_average_life - 73. / 24.).abs() < 1e-13);
    s.initial_pool_balance = 0.;
    let empty = evaluate_fabozzi_pac_companion_cmo_waterfall(&s);
    assert_eq!(empty.pac_tranche_pv, 0.);
    assert_eq!(empty.companion_tranche_pv, 0.);
    assert!(empty.companion_wal_variability_over_pac.is_nan());
}

#[test]
fn fabozzi_pac_wac_risk_tracks_prices_and_wal_dispersion() {
    fn outputs<T: Real>(wac: T) -> [T; 3] {
        let r = evaluate_fabozzi_pac_companion_cmo_waterfall(&fabozzi_pac_spec(wac));
        [
            r.pac_tranche_pv,
            r.companion_tranche_pv,
            r.companion_wal_variability_over_pac,
        ]
    }
    assert_dual2_hessian_matches_fd(
        &outputs(Dual2::variable(0.06, 0)),
        &outputs(0.06),
        [0.06],
        [1e-4],
        [1e-5, 1e-4],
        |[wac]| outputs(wac),
    );
}

#[test]
fn monthly_cmo_preserves_pac_priority_and_pool_value() {
    let curve = FlatForwardCurve::new(Date::EPOCH, 0.03);
    for face in [100., 1e-13, 1e-20] {
        let mut s = CmoWaterfallSpec {
            original_balance: face,
            wac: 0.,
            pass_through_rate: 0.,
            term_months: 2,
            psa_speed: 200.,
            pac_collar_psa: Some((0., 400.)),
            tranches: vec![
                CmoTrancheSpec {
                    initial_balance: face * 0.4,
                    coupon_rate: 0.01,
                    is_pac: false,
                },
                CmoTrancheSpec {
                    initial_balance: face * 0.6,
                    coupon_rate: 0.01,
                    is_pac: true,
                },
            ],
        };
        let first = 1. - 0.5 * (1. - 0.004_f64).powf(1. / 12.);
        let value = |a: f64, b: f64| {
            a * curve.discount_factor(1. / 12.) + b * curve.discount_factor(2. / 12.)
        };
        for collar in [Some((0., 400.)), None] {
            s.pac_collar_psa = collar;
            let r = price_cmo_waterfall(&s, &curve, 0.);
            let senior = if collar.is_some() { 0.5 } else { first - 0.4 };
            assert!((r.tranches[1].pv / face - value(senior, 0.6 - senior)).abs() < 1e-14);
            assert!((r.total_structure_pv / face - value(first, 1. - first)).abs() < 1e-14);
            assert!(((r.pool_pv - r.total_structure_pv) / face).abs() < 1e-14);
            assert!((r.pool_wal - (2. - first) / 12.).abs() < 1e-14);
        }
    }
}

fn zero_prepayment_mbs<T: Real>(
    face: T,
    market_price: T,
    term_months: usize,
) -> MbsBurnoutOasSpec<T> {
    MbsBurnoutOasSpec {
        market_price,
        original_balance: face,
        wac: T::zero(),
        pass_through_rate: T::zero(),
        term_months,
        seasoning_months: 0,
        turnover_cpr: T::zero(),
        max_refi_cpr: T::zero(),
        refi_slope: T::one(),
        refi_incentive_threshold: T::zero(),
        burnout_beta: T::zero(),
        primary_secondary_spread: T::zero(),
    }
}

#[test]
fn monthly_mortgage_oas_preserves_units_and_rejects_bad_inputs() {
    use ql_ad::{TapeScope, TapeVar};
    let curve = FlatForwardCurve::new(Date::EPOCH, 0.);
    let agency = AgencyMbsSpec {
        original_balance: 100.,
        wac: f64::NAN,
        pass_through_rate: 0.,
        term_months: 1,
        seasoning_months: 0,
        prepayment: PrepaymentModel::ConstantCpr(0.),
    };
    assert_eq!(
        solve_mbs_oas(&agency, &curve, 100.),
        Err(FixedIncomeError::InvalidInput)
    );
    for (face, rate) in [(100., 0.03), (1e-20, 0.03), (100., 360.)] {
        let curve = FlatForwardCurve::new(Date::EPOCH, rate);
        let s = zero_prepayment_mbs(face, face * curve.discount_factor(1. / 12.), 1);
        let r = try_analyze_mbs_burnout_oas_ad(&s, &curve).unwrap();
        assert!(r.oas.abs() < 1e-12);
        assert!((r.wal - 1. / 12.).abs() < 1e-14);
        assert!((r.option_adjusted_duration - r.wal).abs() < 1e-10);
        assert!((r.option_adjusted_convexity - r.wal * r.wal).abs() < 1e-6);
    }
    let huge = zero_prepayment_mbs(100., 100., usize::MAX);
    assert!(try_analyze_mbs_burnout_oas_ad(&huge, &curve).is_err());
    let _guard = TapeScope::guard();
    let rate = TapeScope::with_active(|t| t.input(5000.));
    let s = zero_prepayment_mbs(TapeVar::one(), TapeVar::one(), 2);
    let before = TapeScope::with_active(|t| t.len());
    let curve = FlatForwardCurve::new(Date::EPOCH, rate);
    assert!(try_analyze_mbs_burnout_oas_ad(&s, &curve).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}

#[test]
fn asset_swap_z_spread_reprices_wide_quotes_and_mixed_accrual_risk() {
    type J = ql_ad::Jet1<Dual2<2>>;
    let curve = FlatForwardCurve::new(Date::EPOCH, J::zero());
    let clean = J::variable(Dual2::variable(0.96, 0));
    let accrued = J::constant(Dual2::variable(0.01, 1));
    for shock in [-0.8_f64, 0., 1.3, 3.8] {
        let unit = if shock < 0. { 100. } else { 1. };
        let factor = unit * (-shock).exp();
        let terms = BondAssetSwapSpec {
            clean_price: clean * factor,
            accrued_interest: accrued * factor,
            coupon_rate: J::zero(),
            payment_times: vec![1.],
            accrual_fractions: vec![1.],
        };
        let report = analyze_bond_asset_swap_and_z_spread(&terms, &curve);
        let expected = -(clean + accrued).ln() + shock;
        assert_dual2_jets_close(report.z_spread.v, expected.v, [1e-12; 3], false);
        assert_dual2_jets_close(report.z_spread.dv, expected.dv, [1e-11; 3], false);
        assert!(((-report.z_spread).exp().val() - report.dirty_price.val()).abs() < 1e-12);
    }
}

#[test]
fn nested_mortgage_spread_and_breakeven_inflation_match_single_payments() {
    type J = ql_ad::Jet1<Dual2<1>>;
    let c = J::from_f64;
    let p = J::variable(Dual2::variable(0.97, 0));
    let curve = FlatForwardCurve::new(Date::EPOCH, c(0.));
    let pool = zero_prepayment_mbs(c(100.), p * 100., 1);
    let z = try_analyze_mbs_burnout_oas_ad(&pool, &curve).unwrap().oas;
    assert_dual2_jets_close(z.dv, (-p.ln() * 12.).dv, [1e-11; 3], false);
    let bond = CpiBondSpec {
        face_amount: c(100.),
        base_cpi: c(100.),
        real_coupon_rate: c(0.02),
        payment_times: vec![2.],
        accrual_fractions: vec![2.],
        deflation_floor: false,
    };
    let inflation = breakeven_inflation_rate(&bond, p * 104., &curve);
    assert_dual2_jets_close(inflation.dv, p.sqrt().dv, [1e-11; 3], false);
}

#[test]
fn zero_rate_amortization_and_mbs_oas_mixed_lift() {
    type D = Dual2<1>;
    let c = D::from_value;
    let balances = sinking_notionals(2, D::variable(0.0, 0), 1, c(100.0));
    assert_eq!(balances[1].val, 50.0);
    assert!((balances[1].d1[0] - 25.0).abs() < 1e-13);
    assert!((balances[1].d2[0][0] + 25.0).abs() < 1e-12);
    let s = zero_prepayment_mbs(c(100.), D::variable(95., 0), 2);
    let curve = FlatForwardCurve::new(Date(0), c(0.02));
    let got = analyze_mbs_burnout_oas_ad(&s, &curve).oas;
    let z = ((c(1.0) + s.market_price * 0.08).sqrt() - 1.0) * 0.5;
    let expected = -z.ln() * 12.0 - 0.02;
    assert!((got.val - expected.val).abs() < 2e-12);
    assert!((got.d1[0] - expected.d1[0]).abs() < 2e-13);
    assert!((got.d2[0][0] - expected.d2[0][0]).abs() < 2e-13);
}

#[test]
fn hoisted_mbs_schedule_matches_level_payment_cashflows() {
    type D = Dual2<2>;
    let c = D::from_value;
    for wac in [0.0, 0.06] {
        let spec = MbsBurnoutOasSpec {
            wac: D::variable(wac, 0),
            pass_through_rate: c(0.04),
            ..zero_prepayment_mbs(c(100.), c(95.), 360)
        };
        let agency = AgencyMbsSpec {
            original_balance: spec.original_balance,
            wac: spec.wac,
            pass_through_rate: spec.pass_through_rate,
            term_months: spec.term_months,
            seasoning_months: 0,
            prepayment: PrepaymentModel::ConstantCpr(c(0.)),
        };
        let curve = FlatForwardCurve::new(Date(0), D::variable(0.02, 1));
        let r = spec.wac / 12.0;
        let discount = D::one() / (D::one() + r);
        let (mut power, mut ann) = (D::one(), D::zero());
        for _ in 0..spec.term_months {
            power *= discount;
            ann += power;
        }
        let payment = spec.original_balance / ann;
        for oas in [0.0, 0.03] {
            let (pv, wal, burnout) = price_mbs_with_burnout(&spec, &curve, c(oas));
            let mut balance = spec.original_balance;
            let mut expected_pv = D::zero();
            let mut principal_time = D::zero();
            for i in 0..spec.term_months {
                let t = (i + 1) as f64 / 12.0;
                let principal = if i + 1 == spec.term_months {
                    balance
                } else {
                    payment - balance * r
                };
                let cashflow = (principal + balance * (spec.pass_through_rate / 12.0))
                    * curve.discount_factor(t);
                expected_pv += cashflow * (-oas * t).exp();
                principal_time += principal * t;
                balance -= principal;
            }
            for (p, life) in [(pv, wal), price_agency_mbs(&agency, &curve, c(oas))] {
                assert_dual2_jets_close(p, expected_pv, [5e-10; 3], true);
                assert_dual2_jets_close(
                    life,
                    principal_time / spec.original_balance,
                    [5e-10; 3],
                    true,
                );
            }
            assert_eq!(burnout.into_parts(), D::one().into_parts());
        }
    }
}

mod cat_bond_z_spread_tests {
    use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
    use ql_fixed_income::{CatBondSpec, CatPerilSpec, NotionalRisk, cat_bond_z_spread};

    fn spec<T: Real>(
        [peril_a, peril_b, coupon_rate, discount_rate, _]: [T; 5],
        pareto: bool,
    ) -> CatBondSpec<T> {
        CatBondSpec {
            face_amount: T::one(),
            coupon_rate,
            payment_times: vec![2.0],
            accrual_fractions: vec![2.0],
            discount_rate,
            risk: NotionalRisk::Proportional {
                attachment: T::from_f64(0.15),
                exhaustion: T::from_f64(1.2),
            },
            peril: if pareto {
                CatPerilSpec::PoissonPareto {
                    lambda: T::from_f64(0.35),
                    scale_xm: peril_a,
                    shape_alpha: peril_b,
                }
            } else {
                CatPerilSpec::PoissonExponential {
                    lambda: peril_a,
                    mean_severity: peril_b,
                }
            },
        }
    }

    fn close(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < 1e-11, "{actual} != {expected}");
    }

    #[test]
    fn spread_dual_and_tape_hessians_match_exact_single_cashflow_identity() {
        for (pareto, values) in [
            (false, [0.3, 0.4, 0.04, 0.03, 0.85]),
            (true, [0.15, 2.7, 0.04, 0.03, 0.85]),
        ] {
            let jets = std::array::from_fn(|i| Dual2::<5>::variable(values[i], i));
            let mut undiscounted = spec(jets, pareto);
            undiscounted.discount_rate = Dual2::zero();
            // With one cashflow, z = log(C / market) / maturity - rate.
            let reference = (undiscounted.price_analytical().price / jets[4]).ln() / 2.0 - jets[3];
            let dual2 = cat_bond_z_spread(&spec(jets, pareto), jets[4]).unwrap();
            let first = std::array::from_fn(|i| Dual::<5>::variable(values[i], i));
            let dual = cat_bond_z_spread(&spec(first, pareto), first[4]).unwrap();
            let guard = TapeScope::guard_with_hessian();
            let vars = TapeScope::with_active(|t| values.map(|v| t.input(v)));
            let out = cat_bond_z_spread(&spec(vars, pareto), vars[4]).unwrap();
            let (value, gradient, hessian) =
                guard.stop().unwrap().value_grad_and_hessian(&out, &vars);
            close(value, reference.val);
            close(dual.val, reference.val);
            close(dual2.val, reference.val);
            for (i, row) in hessian.iter().enumerate() {
                close(gradient[i], reference.d1[i]);
                close(dual.d[i], reference.d1[i]);
                close(dual2.d1[i], reference.d1[i]);
                for (j, &entry) in row.iter().enumerate() {
                    close(entry, reference.d2[i][j]);
                    close(dual2.d2[i][j], reference.d2[i][j]);
                }
            }
        }
    }

    #[test]
    fn cached_cashflows_reprice_both_perils_and_risks() {
        for (pareto, values) in [
            (false, [0.3, 0.4, 0.04, 0.03, 0.85]),
            (true, [0.15, 2.7, 0.04, 0.03, 0.85]),
        ] {
            for digital in [false, true] {
                let mut s = spec(values, pareto);
                if digital {
                    s.risk = NotionalRisk::Digital { threshold: 0.5 };
                }
                s.payment_times = vec![0.5, 1.0, 2.0];
                s.accrual_fractions = vec![0.5, 0.5];
                for rate in [-0.02, 0.03, 0.15] {
                    s.discount_rate = rate;
                    close(
                        cat_bond_z_spread(&s, s.price_analytical().price).unwrap(),
                        0.0,
                    );
                    let mut shifted = s.clone();
                    shifted.discount_rate += 0.025;
                    close(
                        cat_bond_z_spread(&s, shifted.price_analytical().price).unwrap(),
                        0.025,
                    );
                }
            }
        }
    }

    #[test]
    fn spread_errors_discard_precomputed_cashflow_hessians() {
        for pareto in [false, true] {
            let guard = TapeScope::guard_with_hessian();
            let coupon = TapeScope::with_active(|t| {
                let coupon = t.input(0.04);
                t.set_mark();
                coupon
            });
            let mut values = [0.15, 2.7, 0.04, 0.03, 0.85].map(TapeVar::from_f64);
            values[2] = coupon;
            assert!(cat_bond_z_spread(&spec(values, pareto), TapeVar::from_f64(-1.0)).is_err());
            assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), (1, 1));
            let out = coupon * coupon;
            assert_eq!(
                guard
                    .stop()
                    .unwrap()
                    .value_grad_and_hessian(&out, &[coupon])
                    .2,
                [vec![2.0]]
            );
        }
    }

    #[test]
    fn high_intensity_exponential_cat_bond_and_adaptive_z_spread_and_ad_guards() {
        use ql_fixed_income::{
            BondCallability, CallableFixedRateBond, CocoBondSpec, CocoTriggerPayoff,
            try_price_coco_bond_ds,
        };

        // High-intensity compound Poisson-exponential regime: lambda * t = 300 > 256.
        let s1 = CatBondSpec::try_new(
            100.0,
            0.08,
            vec![1.0, 2.0, 3.0],
            vec![],
            0.03,
            NotionalRisk::Proportional {
                attachment: 250.0,
                exhaustion: 350.0,
            },
            CatPerilSpec::PoissonExponential {
                lambda: 100.0,
                mean_severity: 1.0,
            },
        )
        .unwrap();
        let v1 = s1.try_price_analytical().unwrap();
        assert!((v1.price - 64.74487237825).abs() < 1e-8, "v1={v1:?}");
        assert!(
            (v1.attachment_prob - 0.98269337848).abs() < 1e-9,
            "v1={v1:?}"
        );
        assert!(
            (v1.exhaustion_prob - 0.02372526124).abs() < 1e-9,
            "v1={v1:?}"
        );

        // Check Dual<1> AD wrt lambda at lambda = 100 (lt = 300 > 256) against central FD.
        let h = 1e-4;
        let eval_l = |lam: f64| {
            CatBondSpec::try_new(
                100.0,
                0.08,
                vec![1.0, 2.0, 3.0],
                vec![],
                0.03,
                NotionalRisk::Proportional {
                    attachment: 250.0,
                    exhaustion: 350.0,
                },
                CatPerilSpec::PoissonExponential {
                    lambda: lam,
                    mean_severity: 1.0,
                },
            )
            .unwrap()
            .try_price_analytical()
            .unwrap()
            .price
        };
        let d_lam = CatBondSpec::try_new(
            Dual::<1>::from_value(100.0),
            Dual::from_value(0.08),
            vec![1.0, 2.0, 3.0],
            vec![],
            Dual::from_value(0.03),
            NotionalRisk::Proportional {
                attachment: Dual::from_value(250.0),
                exhaustion: Dual::from_value(350.0),
            },
            CatPerilSpec::PoissonExponential {
                lambda: Dual::variable(100.0, 0),
                mean_severity: Dual::from_value(1.0),
            },
        )
        .unwrap()
        .try_price_analytical()
        .unwrap();
        let fd_lam = (eval_l(100.0 + h) - eval_l(100.0 - h)) / (2.0 * h);
        assert!(
            (d_lam.price.d[0] - fd_lam).abs() < 1e-6,
            "ad={} vs fd={fd_lam}",
            d_lam.price.d[0]
        );

        // Very high-intensity compound Poisson-exponential regime: lambda * t = 900 > 500.
        let s2 = CatBondSpec::try_new(
            100.0,
            0.08,
            vec![1.0, 2.0, 3.0],
            vec![],
            0.03,
            NotionalRisk::Proportional {
                attachment: 25.0,
                exhaustion: 40.0,
            },
            CatPerilSpec::PoissonExponential {
                lambda: 300.0,
                mean_severity: 0.1,
            },
        )
        .unwrap();
        let v2 = s2.try_price_analytical().unwrap();
        assert!((v2.price - 5.16861261376).abs() < 1e-8, "v2={v2:?}");
        assert!((v2.attachment_prob - 1.0).abs() < 1e-9, "v2={v2:?}");
        assert!((v2.exhaustion_prob - 1.0).abs() < 1e-9, "v2={v2:?}");

        // Distressed cat bond with z-spread > 1.0 and invalid spec rejection.
        let distressed = CatBondSpec::try_new(
            100.0,
            0.05,
            vec![0.5],
            vec![0.5],
            0.03,
            NotionalRisk::Digital { threshold: 100.0 },
            CatPerilSpec::PoissonExponential {
                lambda: 0.05,
                mean_severity: 5.0,
            },
        )
        .unwrap();
        let z = cat_bond_z_spread(&distressed, 40.0).unwrap();
        assert!(z > 1.5 && z < 2.2, "z={z}");
        let mut shifted = distressed.clone();
        shifted.discount_rate += z;
        assert!((shifted.try_price_analytical().unwrap().price - 40.0).abs() < 1e-9);
        let mut invalid = distressed.clone();
        invalid.face_amount = -10.0;
        assert!(cat_bond_z_spread(&invalid, 40.0).is_err());

        // Poisoned AD lanes rejected in CatBond, CallableFixedRateBond, and CocoBond.
        let nan_dual = Dual::<1> {
            val: 10.0,
            d: [f64::NAN],
        };
        assert!(
            CatBondSpec::try_new(
                Dual::from_value(100.0),
                Dual::from_value(0.05),
                vec![1.0],
                vec![1.0],
                Dual::from_value(0.03),
                NotionalRisk::Digital {
                    threshold: nan_dual
                },
                CatPerilSpec::PoissonExponential {
                    lambda: Dual::from_value(0.5),
                    mean_severity: Dual::from_value(5.0),
                },
            )
            .is_err()
        );
        // Active threshold AD lane on discontinuous digital MC is rejected.
        let digital_mc_spec = CatBondSpec::try_new(
            Dual::<1>::from_value(100.0),
            Dual::from_value(0.05),
            vec![1.0],
            vec![1.0],
            Dual::from_value(0.03),
            NotionalRisk::Digital {
                threshold: Dual::variable(10.0, 0),
            },
            CatPerilSpec::PoissonExponential {
                lambda: Dual::from_value(0.5),
                mean_severity: Dual::from_value(5.0),
            },
        )
        .unwrap();
        assert!(digital_mc_spec.try_price_mc(64, 7).is_err());

        let cb_dual = CallableFixedRateBond {
            face_amount: Dual::<1>::from_value(100.0),
            coupon_rate: Dual::from_value(0.05),
            coupon_times: vec![Dual::from_value(0.5), Dual::from_value(1.0)],
            maturity: Dual::from_value(1.0),
            schedule: vec![BondCallability {
                exercise_time: Dual::from_value(0.5),
                clean_strike: Dual::from_value(100.0),
                is_call: true,
            }],
        };
        assert!(
            cb_dual
                .try_tree_callable_bond_price(
                    Dual::from_value(0.03),
                    Dual::from_value(0.01),
                    Dual {
                        val: 0.01,
                        d: [f64::NAN],
                    },
                    8,
                )
                .is_err()
        );

        let coco_bad = CocoBondSpec {
            face_value: Dual::<1>::from_value(100.0),
            coupon_rate: Dual::from_value(0.06),
            coupon_times: vec![0.5, 1.0],
            maturity: 1.0,
            rate: Dual::from_value(0.03),
            credit_spread: Dual::from_value(0.01),
            spot: Dual::from_value(100.0),
            trigger_barrier: Dual::from_value(60.0),
            div_yield: Dual::from_value(0.01),
            eq_vol: Dual::from_value(0.25),
            trigger_payoff: CocoTriggerPayoff::WriteDown {
                recovery_fraction: Dual {
                    val: 0.4,
                    d: [f64::NAN],
                },
            },
        };
        assert!(try_price_coco_bond_ds(&coco_bad).is_err());

        // ArenaTape rollback on CallableFixedRateBond NonFiniteValue error.
        let guard = TapeScope::guard();
        let oas_tv = TapeScope::with_active(|t| t.input(-1000.0));
        let before = TapeScope::with_active(|t| t.len());
        let cb_tv = CallableFixedRateBond {
            face_amount: TapeVar::from_f64(100.0),
            coupon_rate: TapeVar::from_f64(0.05),
            coupon_times: vec![TapeVar::from_f64(1.0), TapeVar::from_f64(2.0)],
            maturity: TapeVar::from_f64(2.0),
            schedule: vec![BondCallability {
                exercise_time: TapeVar::from_f64(1.0),
                clean_strike: TapeVar::from_f64(100.0),
                is_call: true,
            }],
        };
        assert!(
            cb_tv
                .try_tree_callable_bond_price(
                    TapeVar::from_f64(0.03),
                    TapeVar::from_f64(0.01),
                    oas_tv,
                    10,
                )
                .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);
        let _ = guard.stop();
    }

    #[test]
    fn breakeven_inflation_deflation_floor_and_wide_mbs_oas() {
        use ql_ad::Dual;
        use ql_curves::FlatForwardCurve;
        use ql_fixed_income::{
            AgencyMbsSpec, CpiBondSpec, FixedIncomeError, PrepaymentModel,
            breakeven_inflation_rate, price_agency_mbs, price_cpi_bond, solve_mbs_oas,
        };
        use ql_inflation::ZeroInflationCurve;
        use ql_time::Date;

        let reference = Date::from_ymd(2025, 1, 2).unwrap();
        let nominal = FlatForwardCurve::new(reference, 0.02);
        let inflation = ZeroInflationCurve::new(reference, 100.0, vec![5.0], vec![-0.03], None);
        let tips = CpiBondSpec {
            face_amount: 100.0,
            base_cpi: 100.0,
            real_coupon_rate: 0.01,
            payment_times: vec![1.0, 2.0, 3.0, 4.0, 5.0],
            accrual_fractions: vec![1.0; 5],
            deflation_floor: true,
        };
        let floored_p = price_cpi_bond(&tips, &nominal, &inflation);
        let bei = breakeven_inflation_rate(&tips, floored_p, &nominal);
        assert!(
            (bei - (-0.03)).abs() < 1e-11,
            "floored breakeven inflation should be -0.03, got {bei}"
        );

        // AD derivative wrt nominal_price in the floored deflation regime matches FD.
        let tips_ad = CpiBondSpec {
            face_amount: Dual::<1>::from_value(100.0),
            base_cpi: Dual::from_value(100.0),
            real_coupon_rate: Dual::from_value(0.01),
            payment_times: tips.payment_times.clone(),
            accrual_fractions: tips.accrual_fractions.clone(),
            deflation_floor: true,
        };
        let nom_ad = FlatForwardCurve::new(reference, Dual::<1>::from_value(0.02));
        let bei_ad = breakeven_inflation_rate(&tips_ad, Dual::variable(floored_p, 0), &nom_ad);
        let eps = 1e-6;
        let fd = (breakeven_inflation_rate(&tips, floored_p + eps, &nominal)
            - breakeven_inflation_rate(&tips, floored_p - eps, &nominal))
            / (2.0 * eps);
        assert!((bei_ad.d[0] - fd).abs() < 1e-7);

        // Empty payment_times returns 0.0 instead of 4e14.
        let empty_tips = CpiBondSpec {
            payment_times: vec![],
            accrual_fractions: vec![],
            ..tips
        };
        assert_eq!(breakeven_inflation_rate(&empty_tips, 100.0, &nominal), 0.0);

        // solve_mbs_oas handles |oas| > 1.0 via bracket expansion and validates domain.
        let mbs = AgencyMbsSpec {
            original_balance: 1_000_000.0,
            wac: 0.05,
            pass_through_rate: 0.045,
            term_months: 120,
            seasoning_months: 0,
            prepayment: PrepaymentModel::ConstantCpr(0.06),
        };
        for true_oas in [1.25_f64, -1.5_f64] {
            let market = price_agency_mbs(&mbs, &nominal, true_oas).0;
            let solved = solve_mbs_oas(&mbs, &nominal, market).unwrap();
            assert!((solved - true_oas).abs() < 1e-10, "{solved} != {true_oas}");
        }
        assert_eq!(
            solve_mbs_oas(&mbs, &nominal, -10.0),
            Err(FixedIncomeError::InvalidInput)
        );
        assert_eq!(
            solve_mbs_oas(&mbs, &nominal, f64::NAN),
            Err(FixedIncomeError::InvalidInput)
        );
    }

    #[test]
    fn convertible_tf_and_jump_pide_reject_nan_lanes_and_rollback_tape() {
        use ql_ad::{Dual, Real, TapeScope, TapeVar};
        use ql_fixed_income::{
            ConvertibleBondSpec, JumpDiffusionConvertibleSpec, JumpDistributionSpec,
            price_jump_diffusion_convertible_pide, try_price_convertible_bond_tf,
        };

        let tf_nan = ConvertibleBondSpec {
            spot: Dual {
                val: 100.0,
                d: [f64::NAN],
            },
            conversion_ratio: Dual::from_value(1.0),
            face_value: Dual::from_value(100.0),
            coupon_rate: Dual::from_value(0.03),
            coupon_times: vec![Dual::from_value(0.5), Dual::from_value(1.0)],
            maturity: Dual::from_value(1.0),
            rate: Dual::from_value(0.02),
            div_yield: Dual::from_value(0.0),
            credit_spread: Dual::from_value(0.01),
            vol: Dual::from_value(0.25),
            call_price: None,
            put_price: None,
        };
        assert!(try_price_convertible_bond_tf(&tf_nan, 32).is_err());

        let jd_nan = JumpDiffusionConvertibleSpec {
            spot: Dual::from_value(100.0),
            volatility: Dual {
                val: 0.25,
                d: [f64::NAN],
            },
            risk_free_rate: Dual::from_value(0.03),
            dividend_yield: Dual::from_value(0.01),
            base_hazard_rate: Dual::from_value(0.02),
            hazard_elasticity: Dual::from_value(0.5),
            jump_to_default_intensity: Dual::from_value(0.01),
            recovery_rate: Dual::from_value(0.4),
            jump_intensity: Dual::from_value(0.2),
            jump_distribution: JumpDistributionSpec::MertonLognormal {
                mean_log_jump: Dual::from_value(-0.1),
                std_log_jump: Dual::from_value(0.2),
            },
            par: Dual::from_value(100.0),
            coupon_rate: Dual::from_value(0.03),
            coupon_frequency: 2,
            maturity: 1.0,
            conversion_ratio: Dual::from_value(1.0),
            call_price: None,
            put_price: None,
            spot_nodes: 31,
            time_steps: 8,
        };
        assert!(price_jump_diffusion_convertible_pide(&jd_nan).is_err());

        let guard = TapeScope::guard();
        let rate_tv = TapeScope::with_active(|t| t.input(5.0));
        let before = TapeScope::with_active(|t| t.len());
        // Extreme carry / small vol forces > 4096 CRR refinement steps -> Err with zero tape leak.
        let tf_err = ConvertibleBondSpec {
            spot: TapeVar::from_f64(100.0),
            conversion_ratio: TapeVar::from_f64(1.0),
            face_value: TapeVar::from_f64(100.0),
            coupon_rate: TapeVar::from_f64(0.03),
            coupon_times: vec![TapeVar::from_f64(1.0)],
            maturity: TapeVar::from_f64(1.0),
            rate: rate_tv,
            div_yield: TapeVar::from_f64(0.0),
            credit_spread: TapeVar::from_f64(0.01),
            vol: TapeVar::from_f64(0.001),
            call_price: None,
            put_price: None,
        };
        assert!(try_price_convertible_bond_tf(&tf_err, 8).is_err());
        assert_eq!(TapeScope::with_active(|t| t.len()), before);
        let _ = guard.stop();
    }

    #[test]
    fn checked_coco_lattice_adi_pde_and_bail_in_errors_parity_and_tape_rollback() {
        use ql_ad::{Dual, Real, TapeScope, TapeVar};
        use ql_fixed_income::{
            BailInCapitalWaterfallSpec, CocoBondError, CocoTriggerPayoff,
            CoupledCoCoMandatoryLatticeSpec, CoupledCoCoMandatoryPdeConfig,
            price_bail_in_capital_waterfall, price_coupled_coco_mandatory_adi_pde,
            price_coupled_coco_mandatory_lattice, try_price_bail_in_capital_waterfall,
            try_price_coupled_coco_mandatory_adi_pde, try_price_coupled_coco_mandatory_lattice,
        };

        // 1. Exact parity with legacy wrappers on valid inputs
        let lat_spec = super::coupled_coco_spec(10.0);
        let lat_checked = try_price_coupled_coco_mandatory_lattice(&lat_spec, 32).unwrap();
        let lat_legacy = price_coupled_coco_mandatory_lattice(&lat_spec, 32);
        assert_eq!(lat_checked, lat_legacy);

        let pde_cfg = super::coco_pde_config(0.15);
        let pde_checked = try_price_coupled_coco_mandatory_adi_pde(&lat_spec, &pde_cfg).unwrap();
        let pde_legacy = price_coupled_coco_mandatory_adi_pde(&lat_spec, &pde_cfg);
        assert_eq!(pde_checked, pde_legacy);

        let bi_spec = super::bail_in_spec(0.08, 0.65);
        let bi_checked = try_price_bail_in_capital_waterfall(&bi_spec, 40).unwrap();
        let bi_legacy = price_bail_in_capital_waterfall(&bi_spec, 40);
        assert_eq!(bi_checked, bi_legacy);

        // 2. Typed Err returns (no panics!) on invalid grids, inputs, and non-finite AD lanes
        assert!(matches!(
            try_price_coupled_coco_mandatory_lattice(&lat_spec, 0),
            Err(CocoBondError::InvalidGrid(_))
        ));
        let mut bad_lat = lat_spec.clone();
        bad_lat.lower_strike = bad_lat.upper_strike + 1.0;
        assert!(matches!(
            try_price_coupled_coco_mandatory_lattice(&bad_lat, 16),
            Err(CocoBondError::InvalidInput(_))
        ));
        let mut arb_lat = lat_spec.clone();
        arb_lat.rate = 5.0;
        arb_lat.vol = 0.01;
        assert!(matches!(
            try_price_coupled_coco_mandatory_lattice(&arb_lat, 2),
            Err(CocoBondError::InvalidGrid(_))
        ));
        let mut bad_payoff = lat_spec.clone();
        bad_payoff.trigger_payoff = CocoTriggerPayoff::WriteDown {
            recovery_fraction: 1.2,
        };
        assert!(matches!(
            try_price_coupled_coco_mandatory_lattice(&bad_payoff, 16),
            Err(CocoBondError::InvalidInput(_))
        ));

        let mut bad_cfg = pde_cfg;
        bad_cfg.spot_nodes = 6;
        assert!(matches!(
            try_price_coupled_coco_mandatory_adi_pde(&lat_spec, &bad_cfg),
            Err(CocoBondError::InvalidGrid(_))
        ));
        let mut bad_coupons = lat_spec.clone();
        bad_coupons.coupon_times = vec![0.5, 0.4];
        bad_coupons.ponv_declared = true;
        assert!(matches!(
            try_price_coupled_coco_mandatory_adi_pde(&bad_coupons, &pde_cfg),
            Err(CocoBondError::InvalidInput(_))
        ));

        assert!(matches!(
            try_price_bail_in_capital_waterfall(&bi_spec, 0),
            Err(CocoBondError::InvalidGrid(_))
        ));
        assert!(matches!(
            try_price_bail_in_capital_waterfall(&bi_spec, 201),
            Err(CocoBondError::InvalidGrid(_))
        ));
        let mut bad_bi = bi_spec.clone();
        bad_bi.ponv_trigger = bad_bi.at1_trigger;
        assert!(matches!(
            try_price_bail_in_capital_waterfall(&bad_bi, 10),
            Err(CocoBondError::InvalidInput(_))
        ));
        let mut bad_bi_frac = bi_spec.clone();
        bad_bi_frac.at1_recapitalization_efficiency = 1.1;
        assert!(matches!(
            try_price_bail_in_capital_waterfall(&bad_bi_frac, 10),
            Err(CocoBondError::InvalidInput(_))
        ));

        // Non-finite AD derivative lane rejected with NonFinite
        let mut nan_lat: CoupledCoCoMandatoryLatticeSpec<Dual<1>> =
            super::coupled_coco_spec(Dual::from_value(10.0));
        nan_lat.spot = Dual {
            val: 10.0,
            d: [f64::NAN],
        };
        assert_eq!(
            try_price_coupled_coco_mandatory_lattice(&nan_lat, 8),
            Err(CocoBondError::NonFinite)
        );
        let pde_cfg_d: CoupledCoCoMandatoryPdeConfig<Dual<1>> =
            super::coco_pde_config(Dual::from_value(0.15));
        assert_eq!(
            try_price_coupled_coco_mandatory_adi_pde(&nan_lat, &pde_cfg_d),
            Err(CocoBondError::NonFinite)
        );
        let mut nan_bi: BailInCapitalWaterfallSpec<Dual<1>> =
            super::bail_in_spec(Dual::from_value(0.08), Dual::from_value(0.65));
        nan_bi.cet1_drift = Dual {
            val: 0.0,
            d: [f64::INFINITY],
        };
        assert_eq!(
            try_price_bail_in_capital_waterfall(&nan_bi, 8),
            Err(CocoBondError::NonFinite)
        );

        // 3. TapeScope::rollback_on_err verifies zero tape growth on Err for all 3 pricers
        let guard = TapeScope::guard();
        let spot_tv = TapeScope::with_active(|t| t.input(10.0));
        let rate_hi_tv = TapeScope::with_active(|t| t.input(5.0));
        let cap_tv = TapeScope::with_active(|t| t.input(0.08));
        let eff_bad_tv = TapeScope::with_active(|t| t.input(1.2));
        let before = TapeScope::with_active(|t| t.len());

        // Lattice fails mid-way at CRR arbitrage check after computing rate - div_yield and dt
        let mut lat_tv: CoupledCoCoMandatoryLatticeSpec<TapeVar> =
            super::coupled_coco_spec(spot_tv);
        lat_tv.rate = rate_hi_tv;
        lat_tv.vol = TapeVar::from_f64(0.01);
        assert!(matches!(
            try_price_coupled_coco_mandatory_lattice(&lat_tv, 2),
            Err(CocoBondError::InvalidGrid(_))
        ));
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        // ADI PDE fails at coupon schedule validation after computing dt = maturity / time_steps
        let mut pde_tv: CoupledCoCoMandatoryLatticeSpec<TapeVar> =
            super::coupled_coco_spec(spot_tv);
        pde_tv.coupon_times = vec![TapeVar::from_f64(0.6), TapeVar::from_f64(0.4)];
        let pde_cfg_tv = super::coco_pde_config(TapeVar::from_f64(0.15));
        assert!(matches!(
            try_price_coupled_coco_mandatory_adi_pde(&pde_tv, &pde_cfg_tv),
            Err(CocoBondError::InvalidInput(_))
        ));
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        // Bail-in waterfall fails at invalid efficiency fraction
        let bi_tv = super::bail_in_spec(cap_tv, eff_bad_tv);
        assert!(matches!(
            try_price_bail_in_capital_waterfall(&bi_tv, 10),
            Err(CocoBondError::InvalidInput(_))
        ));
        assert_eq!(TapeScope::with_active(|t| t.len()), before);
        drop(guard.stop());
    }
}
