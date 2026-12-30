use ql_xva::{OperationalRiskSmaError, OperationalRiskSmaSpec, try_evaluate_operational_risk_sma};

#[test]
fn official_bic_example_and_loss_multiplier_identity() {
    let report = try_evaluate_operational_risk_sma(&OperationalRiskSmaSpec {
        interest_lease_dividend_component: 0.0,
        services_component: 0.0,
        financial_component: 35.0e9,
        // LC = 15 × 358m = 5.37bn = BIC, hence ILM = 1.
        annual_operational_losses: vec![358.0e6; 10],
    })
    .unwrap();
    assert_eq!(report.business_indicator_bucket, 3);
    assert!((report.business_indicator_component - 5.37e9).abs() < 1.0);
    assert!((report.internal_loss_multiplier - 1.0).abs() < 1e-12);
    assert!((report.operational_risk_capital - 5.37e9).abs() < 1.0);
}

#[test]
fn bucket_one_is_monotone_and_ignores_loss_history() {
    let base = OperationalRiskSmaSpec {
        interest_lease_dividend_component: 800.0e6,
        services_component: 0.0,
        financial_component: 0.0,
        annual_operational_losses: vec![0.0; 5],
    };
    let mut stressed = base.clone();
    stressed.annual_operational_losses = vec![1.0e9; 5];
    let x = try_evaluate_operational_risk_sma(&base).unwrap();
    let y = try_evaluate_operational_risk_sma(&stressed).unwrap();
    assert_eq!(x.internal_loss_multiplier, 1.0);
    assert_eq!(x.operational_risk_capital, y.operational_risk_capital);
}

#[test]
fn invalid_inputs_return_typed_errors() {
    let bad_history = OperationalRiskSmaSpec {
        interest_lease_dividend_component: 1.0,
        services_component: 0.0,
        financial_component: 0.0,
        annual_operational_losses: vec![0., 0., -1., 0.],
    };
    assert_eq!(
        try_evaluate_operational_risk_sma(&bad_history),
        Err(OperationalRiskSmaError::InvalidLossHistory)
    );
    let negative = OperationalRiskSmaSpec {
        interest_lease_dividend_component: -1.0,
        services_component: 0.0,
        financial_component: 0.0,
        annual_operational_losses: vec![0.0; 5],
    };
    assert_eq!(
        try_evaluate_operational_risk_sma(&negative),
        Err(OperationalRiskSmaError::InvalidBusinessIndicator)
    );
}

#[test]
fn ope25_short_history_reports_observations_and_uses_bic_alone() {
    use ql_ad::Dual;
    let c = Dual::<1>::from_value;
    let mut s = OperationalRiskSmaSpec {
        interest_lease_dividend_component: c(1.),
        services_component: c(0.),
        financial_component: c(0.),
        annual_operational_losses: vec![c(0.); 4],
    };
    assert_eq!(
        try_evaluate_operational_risk_sma(&s)
            .unwrap()
            .internal_loss_multiplier
            .val,
        1.
    );
    s.services_component = c(2e9);
    for years in 0..=5 {
        s.annual_operational_losses = vec![Dual::variable(1e8, 0); years];
        let r = try_evaluate_operational_risk_sma(&s).unwrap();
        let mean = if years == 0 { 0. } else { 1e8 };
        assert_eq!(r.average_annual_operational_loss.val, mean);
        assert_eq!(r.loss_component.val, mean * 15.);
        if years < 5 {
            assert_eq!(r.internal_loss_multiplier.val, 1.);
            assert_eq!(
                r.operational_risk_capital.val,
                r.business_indicator_component.val
            );
            assert_eq!(r.operational_risk_capital.d[0], 0.);
        } else {
            assert!(r.internal_loss_multiplier.val > 1.);
            assert!(r.operational_risk_capital.d[0] > 0.);
        }
    }
    s.annual_operational_losses = vec![Dual::variable(5e8, 0)];
    s.annual_operational_losses.extend(vec![c(1e6); 10]);
    let r = try_evaluate_operational_risk_sma(&s).unwrap();
    assert_eq!(r.average_annual_operational_loss.val, 1e6);
    assert_eq!(r.loss_component.d[0], 0.);
    s.annual_operational_losses = vec![Dual {
        val: 0.,
        d: [f64::NAN],
    }];
    assert_eq!(
        try_evaluate_operational_risk_sma(&s),
        Err(OperationalRiskSmaError::InvalidLossHistory)
    );
}

#[test]
fn ope25_exact_bucket_edges_use_the_stated_marginal_rate_once() {
    use ql_ad::Dual;
    use ql_xva::{
        BcbsD424OutputFloorAndSmaOpRiskSpec, try_evaluate_bcbs_d424_output_floor_and_sma_op_risk,
    };
    let c = Dual::<1>::from_value;
    for (bi, tail, bucket, slope) in [
        (0., 0., 1, 0.12),
        (1_f64.next_down(), 0., 1, 0.12),
        (1., 0., 1, 0.12),
        (1_f64.next_up(), 0., 2, 0.15),
        (30_f64.next_down(), 0., 2, 0.15),
        (30., 0., 2, 0.15),
        (30_f64.next_up(), 0., 3, 0.18),
        // The small components cross the threshold only when counted together.
        (1., 5.8e-17, 2, 0.15),
        (30., 1e-15, 3, 0.18),
    ] {
        let r = try_evaluate_operational_risk_sma(&OperationalRiskSmaSpec {
            interest_lease_dividend_component: Dual::variable(bi * 1e9, 0),
            services_component: c(tail * 1e9),
            financial_component: c(tail * 1e9),
            annual_operational_losses: vec![c(1e8); 10],
        })
        .unwrap();
        let other = try_evaluate_bcbs_d424_output_floor_and_sma_op_risk(
            &BcbsD424OutputFloorAndSmaOpRiskSpec {
                irb_credit_rwa: c(1.),
                ima_market_rwa: c(0.),
                standardized_credit_rwa: c(1.),
                standardized_market_rwa: c(0.),
                standardized_cva_rwa: c(0.),
                output_floor_multiplier: c(0.725),
                interest_lease_dividend_component: Dual::variable(bi, 0),
                services_component: c(tail),
                financial_component: c(tail),
                average_annual_operational_loss: c(0.1),
                cet1_capital: c(0.12),
                at1_and_tier2_capital: c(0.),
                eligible_tlac_senior_debt: c(0.),
            },
        )
        .unwrap()
        .report;
        assert_eq!(r.business_indicator_bucket, bucket);
        assert_eq!(r.business_indicator_component.d[0], slope);
        assert_eq!(other.business_indicator_component_bic.d[0], slope);
        assert!(
            (r.operational_risk_capital.val / 1e9 - other.sma_operational_risk_capital.val).abs()
                < 1e-13
        );
        if bucket == 1 {
            assert_eq!(r.internal_loss_multiplier.val, 1.);
            assert_eq!(r.operational_risk_capital.d[0], 0.12);
            assert_eq!(other.internal_loss_multiplier_ilm.val, 1.);
        }
    }
}

#[test]
fn loss_history_monotonically_increases_non_bucket_one_capital() {
    let base = OperationalRiskSmaSpec {
        interest_lease_dividend_component: 2.0e9,
        services_component: 0.0,
        financial_component: 0.0,
        annual_operational_losses: vec![10.0e6; 5],
    };
    let mut stressed = base.clone();
    stressed.annual_operational_losses = vec![20.0e6; 5];
    let x = try_evaluate_operational_risk_sma(&base).unwrap();
    let y = try_evaluate_operational_risk_sma(&stressed).unwrap();
    assert!(y.internal_loss_multiplier > x.internal_loss_multiplier);
    assert!(y.operational_risk_capital > x.operational_risk_capital);
}

#[test]
fn bucket_two_zero_losses_ad_bi_smooth_and_active_loss_singular_rollback() {
    use ql_ad::{Dual2, Real, TapeScope, TapeVar};

    // Constant zero annual losses with active BI must stay finite and match OPE25.8 ln(e - 1).
    let expected_ilm = (std::f64::consts::E - 1.0).ln();
    let bi_active = Dual2::<1>::variable(2.0e9, 0);
    let rep = try_evaluate_operational_risk_sma(&OperationalRiskSmaSpec {
        interest_lease_dividend_component: bi_active,
        services_component: Dual2::from_f64(0.0),
        financial_component: Dual2::from_f64(0.0),
        annual_operational_losses: vec![Dual2::from_f64(0.0); 5],
    })
    .unwrap();
    assert_eq!(rep.business_indicator_bucket, 2);
    assert!((rep.internal_loss_multiplier.val - expected_ilm).abs() < 1e-14);
    assert_eq!(rep.internal_loss_multiplier.d1[0], 0.0);
    assert!((rep.operational_risk_capital.d1[0] - 0.15 * expected_ilm).abs() < 1e-14);
    assert_eq!(rep.operational_risk_capital.d2[0][0], 0.0);

    // Active zero-loss tangent hits the genuine infinite-slope boundary of x^0.8 at 0.
    let err = try_evaluate_operational_risk_sma(&OperationalRiskSmaSpec {
        interest_lease_dividend_component: Dual2::<1>::from_f64(2.0e9),
        services_component: Dual2::from_f64(0.0),
        financial_component: Dual2::from_f64(0.0),
        annual_operational_losses: vec![
            Dual2::variable(0.0, 0),
            Dual2::from_f64(0.0),
            Dual2::from_f64(0.0),
            Dual2::from_f64(0.0),
            Dual2::from_f64(0.0),
        ],
    });
    assert_eq!(err, Err(OperationalRiskSmaError::NonFiniteResult));

    // TapeScope rollback on Err.
    let _guard = TapeScope::guard();
    let tv_bi = TapeScope::with_active(|t| t.input(2.0e9));
    let tv_zero = TapeScope::with_active(|t| t.input(0.0));
    let before = TapeScope::with_active(|t| t.len());
    let res = try_evaluate_operational_risk_sma(&OperationalRiskSmaSpec {
        interest_lease_dividend_component: tv_bi,
        services_component: TapeVar::from_f64(0.0),
        financial_component: TapeVar::from_f64(0.0),
        annual_operational_losses: vec![tv_zero; 5],
    });
    assert_eq!(res, Err(OperationalRiskSmaError::NonFiniteResult));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}

#[test]
fn positive_loss_below_the_representable_loss_ratio_retains_its_marginal_risk() {
    use ql_ad::Dual;
    let c = Dual::<1>::from_value;
    for (bi, loss) in [(1e200, 1e-200), (1e100, 1e-250), (2e9, 1e-323)] {
        let r = try_evaluate_operational_risk_sma(&OperationalRiskSmaSpec {
            interest_lease_dividend_component: c(bi),
            services_component: c(0.),
            financial_component: c(0.),
            annual_operational_losses: vec![Dual::variable(loss, 0); 5],
        })
        .unwrap();
        let base = std::f64::consts::E - 1.;
        let log_ratio = (15. * loss).ln() - r.business_indicator_component.val.ln();
        let expected = 12. * (-0.2 * log_ratio).exp() / (base + (0.8 * log_ratio).exp());
        assert!((r.operational_risk_capital.d[0] / expected - 1.).abs() < 1e-12);
    }
}

#[test]
fn positive_loss_curvature_is_retained_when_the_multiplier_tangent_is_subnormal() {
    use ql_ad::Dual2;
    let c = Dual2::<2>::from_value;
    for (bi, loss, seed) in [
        (1e200, 1e-200, 1e-200),
        (1e200, 1e-200, 1.),
        (1e100, 1e-200, 1.),
    ] {
        let mut x = c(loss);
        x.d1[0] = seed;
        let r = try_evaluate_operational_risk_sma(&OperationalRiskSmaSpec {
            interest_lease_dividend_component: Dual2::variable(bi, 1),
            services_component: c(0.),
            financial_component: c(0.),
            annual_operational_losses: vec![x; 5],
        })
        .unwrap();
        let bic = r.business_indicator_component.val;
        let log_ratio = (15. * loss).ln() - bic.ln();
        let base = std::f64::consts::E - 1.;
        let power = (0.8 * log_ratio).exp();
        let slope = 12. * (-0.2 * log_ratio).exp() / (base + power) * seed;
        let curvature = slope * (-0.2 - 0.8 * power / (base + power));
        let k = r.operational_risk_capital;
        assert!((k.d1[0] / slope - 1.).abs() < 1e-12);
        assert!((k.d2[0][0] / (curvature * (seed / loss)) - 1.).abs() < 1e-12);
        let mixed = -curvature * 0.18 / bic;
        if mixed.is_normal() {
            assert!((k.d2[0][1] / mixed - 1.).abs() < 1e-12);
        }
    }
}

#[test]
fn positive_loss_window_survives_rounding_of_the_observed_mean() {
    let tiny = f64::from_bits(1);
    let r = try_evaluate_operational_risk_sma(&OperationalRiskSmaSpec {
        interest_lease_dividend_component: 2e9,
        services_component: 0.,
        financial_component: 0.,
        annual_operational_losses: vec![0., 0., tiny, 0., 0.],
    })
    .unwrap();
    assert_eq!(r.average_annual_operational_loss, 0.);
    assert_eq!(r.loss_component, 3. * tiny);
}

#[test]
fn nested_ilm_preserves_the_pure_and_mixed_higher_derivatives() {
    use ql_ad::{Dual2, Jet1, Real};
    type D = Dual2<2>;
    type J = Jet1<D>;
    type K = Jet1<J>;
    for loss in [2e7, 1e-120, 1e40] {
        let x = J::variable(D::variable(loss, 0));
        // The tiny case has a finite third derivative and an overflowing fourth.
        let x = if loss < 1e-100 { K::constant(x) } else { K::variable(x) };
        let report = try_evaluate_operational_risk_sma(&OperationalRiskSmaSpec {
            interest_lease_dividend_component: K::constant(J::constant(D::variable(2e9, 1))),
            services_component: K::zero(),
            financial_component: K::zero(),
            annual_operational_losses: vec![x; 10],
        })
        .unwrap();
        // Differentiate log(e-1+exp(0.8u)) in u=log(LC/BIC), then undo the log.
        let bic = 270e6;
        let z = (15. * loss / bic).powf(0.8);
        let base = std::f64::consts::E - 1.;
        let g = 0.8 * z / (base + z);
        let h = 0.64 * base * z / (base + z).powi(2);
        let j = h * (0.8 - 2. * g);
        let pure = (j - 3. * h + 2. * g) / loss / loss / loss;
        let mixed = 0.15 * (2. * h - g - j) / loss / loss;
        let k = report.operational_risk_capital.v.dv;
        for (actual, expected) in [
            (report.internal_loss_multiplier.v.dv.d2[0][0], pure),
            (k.d2[0][0], bic * pure),
            (k.d2[0][1], mixed),
            (k.d2[1][0], mixed),
        ] {
            assert!(
                (actual / expected - 1.).abs() < 1e-12,
                "{actual} vs {expected}"
            );
        }
        if loss >= 1e-100 {
            let fourth = h * (0.64 - 6. * h);
            let pure = (fourth - 6. * j + 11. * h - 6. * g) / loss.powi(4);
            let mixed = (fourth - h) * (0.15 / loss / bic).powi(2);
            let fourth_ilm = report.internal_loss_multiplier.dv.dv.d2;
            assert!((fourth_ilm[0][0] / pure - 1.).abs() < 1e-12);
            assert!((fourth_ilm[1][1] / mixed - 1.).abs() < 1e-12);
        }
    }
}

#[test]
fn business_and_loss_totals_retain_independent_risk_offsets() {
    use ql_ad::Dual;
    let c = Dual::<1>::from_value;
    let x = Dual::<1>::variable(0., 0);
    let bump = x * 1e20;
    let report = try_evaluate_operational_risk_sma(&OperationalRiskSmaSpec {
        interest_lease_dividend_component: c(2e9) + bump,
        services_component: c(1e8) + x,
        financial_component: c(1e8) - bump,
        annual_operational_losses: [bump, x, -bump, c(0.), c(0.)].map(|v| v + 2e7).to_vec(),
    })
    .unwrap();
    assert_eq!(report.business_indicator.d, [1.]);
    assert_eq!(report.average_annual_operational_loss.d, [0.2]);
    assert_eq!(report.loss_component.d, [3.]);
}

#[test]
fn ope25_loss_and_business_indicator_have_mixed_curvature_in_both_ad_modes() {
    use ql_ad::{Dual2, Real, TapeScope};

    fn evaluate<T: Real>(loss: T, bi: T) -> (T, T) {
        let r = try_evaluate_operational_risk_sma(&OperationalRiskSmaSpec {
            interest_lease_dividend_component: bi,
            services_component: T::zero(),
            financial_component: T::zero(),
            annual_operational_losses: vec![loss; 5],
        })
        .unwrap();
        (r.internal_loss_multiplier, r.operational_risk_capital)
    }
    for (loss, bi, bic, rate) in [(1e30, 2e9, 270e6, 0.15), (1e-200, 1e100, 1.8e99, 0.18)] {
        let v = Dual2::<2>::variable;
        let (f, k) = evaluate(v(loss, 0), v(bi, 1));
        let guard = TapeScope::guard_with_hessian();
        let vars = TapeScope::with_active(|tx| [tx.input(loss), tx.input(bi)]);
        let (a, b) = evaluate(vars[0], vars[1]);
        let mut tape = guard.stop().unwrap();
        // Direct differentiation of log(e−1 + (LC/BIC)^0.8), where LC=15 loss.
        let z = (15. * loss / bic).powf(0.8);
        let base = std::f64::consts::E - 1.;
        let f_xy = -(0.64 * base * rate) * z / loss / bic / (base + z).powi(2);
        let k_xy = rate * 0.8 * z / loss / (base + z) * (0.2 + 0.8 * z / (base + z));
        for (dual, output, mixed) in [(f, a, f_xy), (k, b, k_xy)] {
            let (_, _, h) = tape.value_grad_and_hessian(&output, &vars);
            for cross in [dual.d2[0][1], dual.d2[1][0], h[0][1], h[1][0]] {
                assert!((cross / mixed - 1.).abs() < 1e-12, "{cross:e} vs {mixed:e}");
            }
        }
        tape.clear();
    }
}
