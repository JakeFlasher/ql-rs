use ql_ad::{Dual2, Real, TapeScope};
use ql_credit::*;
use ql_curves::{DiscountCurve, YieldTermStructure};
use ql_time::Date;

fn sample_discount_curve(ref_date: Date) -> DiscountCurve<f64> {
    let pillars = vec![0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0];
    let dfs = pillars.iter().map(|&t| (-0.03 * t).exp()).collect();
    DiscountCurve::new(ref_date, pillars, dfs)
}

fn sample_discount_curve_ad<T: Real>(ref_date: Date) -> DiscountCurve<T> {
    let pillars = vec![0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0];
    let dfs = pillars
        .iter()
        .map(|&t| T::from_f64((-0.03 * t).exp()))
        .collect();
    DiscountCurve::new(ref_date, pillars, dfs)
}

#[test]
fn sharp_factor_grids_conserve_marginals_and_elliptical_quadrants() {
    let b = 0.999999_f64;
    for cop in [
        FactorCopulaFamily::Gaussian { loadings: vec![b] },
        FactorCopulaFamily::StudentT {
            loadings: vec![b],
            df_market: 5.0,
        },
    ] {
        let pool = [0.01, 0.03, 0.05]
            .map(|q| InhomogeneousIssuerSpec::from_single_horizon_prob(1.0, 0.4, q));
        let method = LossAggregationMethod::ExactLatticeFft { grid_power: 6 };
        let dist = compute_portfolio_loss_distribution(&pool, &cop, method, 1.0).unwrap();
        let rank = inhomogeneous_kth_to_default_probabilities(&pool, &cop, 1.0).unwrap();
        let sp = SaddlePointLossModel::from_inhomogeneous_specs(&pool, &cop, 1.0).unwrap();
        assert!((dist.expected_loss - 0.018).abs() < 1e-12);
        assert!((rank.iter().sum::<f64>() - 0.09).abs() < 1e-12);
        assert!((sp.expected_tranche_loss(0.0, 1.0).unwrap() - 0.018).abs() < 1e-12);

        // At zero thresholds the common Student-t scale cancels.
        let pair = vec![InhomogeneousIssuerSpec::from_single_horizon_prob(1.0, 0.0, 0.5); 2];
        let joint = 0.25 + (b * b).asin() / std::f64::consts::TAU;
        let law = SaddlePointLossModel::from_inhomogeneous_specs(&pair, &cop, 1.0).unwrap();
        assert!((law.tail_probability(0.75).unwrap() - joint).abs() < 1e-12);
    }
}

#[test]
fn sharp_factor_intervals_conserve_each_names_loss_across_ranks() {
    let d = Date::from_ymd(2026, 1, 1).unwrap();
    let df = DiscountCurve::new(d, vec![1.0, 2.0], vec![1.0, 1.0]);
    let names = [(0.01, 0.02, 0.2), (0.03, 0.05, 0.4), (0.01, 0.08, 0.6)];
    let pool =
        names.map(|(p, q, r)| InhomogeneousIssuerSpec::from_horizon_probs(1.0, r, vec![p, q]));
    let total: f64 = names.iter().map(|(_, q, r)| q * (1.0 - r)).sum();
    for cop in [
        FactorCopulaFamily::StudentT {
            loadings: vec![0.999999],
            df_market: 5.0,
        },
        FactorCopulaFamily::Clayton { theta: 170.0 },
    ] {
        let mut loss = 0.0;
        for k in 1..=pool.len() {
            let spec = InhomogeneousKthToDefaultSpec {
                side: ProtectionSide::Buyer,
                k,
                notional: 1.0,
                running_spread: 0.01,
                payment_times: vec![1.0, 2.0],
                accrual_fractions: vec![],
                settles_accrual: false,
            };
            loss += price_inhomogeneous_kth_to_default(&spec, &pool, &cop, &df)
                .unwrap()
                .protection_leg_npv;
        }
        assert!((loss - total).abs() < 1e-12);
    }
}

#[test]
fn sharp_gaussian_compound_quote_inverts_the_quadrant_law_with_curvature() {
    type D = Dual2<1>;
    let d = Date::from_ymd(2026, 1, 1).unwrap();
    let df = DiscountCurve::new(d, vec![1.0], vec![D::one()]);
    let pool = vec![
        InhomogeneousIssuerSpec::from_single_horizon_prob(
            D::one(),
            D::zero(),
            D::from_value(0.5)
        );
        2
    ];
    let rho = 0.9975_f64;
    let tau = std::f64::consts::TAU;
    let quote = BaseTrancheMarketQuote {
        attachment: 0.0,
        detachment: 0.5,
        running_spread: D::zero(),
        upfront: D::variable(0.75 - rho.asin() / tau, 0),
    };
    let calibrated = calibrate_compound_correlation(
        &quote,
        &pool,
        BaseCorrelationCopulaKind::Gaussian,
        LossAggregationMethod::MeanPreservingBucketing { buckets: 10 },
        &df,
        &[1.0],
        &[],
        true,
    )
    .unwrap();
    let expected = ((D::from_value(0.75) - quote.upfront) * tau).sin();
    assert!((calibrated.val - rho).abs() < 1e-13);
    assert!((calibrated.d1[0] - expected.d1[0]).abs() < 1e-11);
    assert!((calibrated.d2[0][0] - expected.d2[0][0]).abs() < 1e-9);
}

#[test]
fn nested_double_t_marginals_recover_expected_pool_loss() {
    type J = ql_ad::Jet1<Dual2<1>>;
    let c = J::from_f64;
    let p = J::variable(Dual2::variable(0.1, 0));
    let pool = [
        InhomogeneousIssuerSpec::from_single_horizon_prob(c(1.), c(0.4), p),
        InhomogeneousIssuerSpec::from_single_horizon_prob(c(1.), c(0.2), c(0.08)),
    ];
    let family = FactorCopulaFamily::DoubleT {
        loadings: vec![c(0.45)],
        df_market: 5.,
        df_idiosyncratic: 7.,
    };
    let law = compute_portfolio_loss_distribution(
        &pool,
        &family,
        LossAggregationMethod::MeanPreservingBucketing { buckets: 32 },
        1.,
    )
    .unwrap();
    let error = law.expected_loss - (p * 0.3 + 0.032);
    assert!(error.v.val.abs() < 1e-13);
    assert!(error.dv.val.abs() < 1e-12);
    assert!(error.dv.d1[0].abs() < 1e-10);
    assert!(error.dv.d2[0][0].abs() < 1e-9, "{error:?}");
}

#[test]
fn nested_compound_and_base_correlation_invert_the_two_name_quadrant_quote() {
    type J = ql_ad::Jet1<Dual2<1>>;
    let c = J::from_f64;
    let date = Date::from_ymd(2026, 1, 1).unwrap();
    let df = DiscountCurve::new(date, vec![1.], vec![c(1.)]);
    let pool = vec![InhomogeneousIssuerSpec::from_single_horizon_prob(c(1.), c(0.), c(0.5)); 2];
    let tau = std::f64::consts::TAU;
    for (method, step) in [
        (
            LossAggregationMethod::MeanPreservingBucketing { buckets: 10 },
            0.,
        ),
        (
            LossAggregationMethod::ExactLatticeFft { grid_power: 5 },
            1. / 29.,
        ),
    ] {
        for rho in [0.2_f64, 0.9975] {
            // Each single default loses half the pool. The FFT splits it
            // equally on the two grid points bracketing the detachment.
            let both = 0.25 + rho.asin() / tau;
            let upfront = 1. - step / 2. - (1. - step) * both;
            let quote = BaseTrancheMarketQuote {
                attachment: 0.,
                detachment: 0.5,
                running_spread: c(0.),
                upfront: J::variable(Dual2::variable(upfront, 0)),
            };
            let family = BaseCorrelationCopulaKind::Gaussian;
            let compound = calibrate_compound_correlation(
                &quote,
                &pool,
                family,
                method,
                &df,
                &[1.],
                &[],
                true,
            )
            .unwrap();
            let base = calibrate_arbitrage_free_etl_surface(
                &[quote],
                &pool,
                family,
                method,
                &df,
                &[1.],
                &[],
                true,
            )
            .unwrap();
            // ρ = sin(2π (both - 1/4)), with both affine in upfront.
            let omega = tau / (1. - step);
            let slope = -omega * (1. - rho * rho).sqrt();
            for fit in [compound, base.base_correlations[0]] {
                assert!((fit.v.val - rho).abs() < 1e-13);
                assert!((fit.dv.val - slope).abs() < 1e-11);
                assert!((fit.dv.d1[0] + rho * omega.powi(2)).abs() < 1e-9);
                assert!(
                    (fit.dv.d2[0][0] + slope * omega.powi(2)).abs() < 1e-7,
                    "{fit:?}"
                );
            }
        }
    }
}

#[test]
fn strong_clayton_frailty_keeps_the_three_name_joint_and_its_risk() {
    type D = Dual2<1>;
    let q = D::from_value(0.01);
    let pool = vec![InhomogeneousIssuerSpec::from_single_horizon_prob(D::one(), D::zero(), q); 3];
    let theta = D::variable(170.0, 0);
    let cop = FactorCopulaFamily::Clayton { theta };
    // q^theta is below binary64 range. Factor q out of (3*q^-theta - 2)^(-1/theta).
    let joint = q * (D::from_value(-3.0_f64.ln()) / theta).exp();
    let rank = inhomogeneous_kth_to_default_probabilities(&pool, &cop, 1.0).unwrap();
    let dist = compute_portfolio_loss_distribution(
        &pool,
        &cop,
        LossAggregationMethod::MeanPreservingBucketing { buckets: 12 },
        1.0,
    )
    .unwrap();
    assert!((dist.expected_loss.val - q.val).abs() < 1e-13);
    for value in [
        rank[2],
        dist.expected_tranche_loss(D::from_value(0.9), D::one()) * 10.0,
    ] {
        assert!((value.val - joint.val).abs() < 1e-13);
        assert!((value.d1[0] - joint.d1[0]).abs() < 1e-13);
        assert!((value.d2[0][0] - joint.d2[0][0]).abs() < 1e-13);
    }
}

fn index_option<T: Real>() -> CreditIndexSwaptionSpec<T> {
    CreditIndexSwaptionSpec {
        notional: T::one(),
        index_coupon: T::from_f64(0.01),
        strike_spread: T::from_f64(0.1),
        option_expiry: 1.0,
        maturity: 2.0,
        payment_times: vec![2.0],
        spread_volatility: T::zero(),
        is_payer: true,
        include_fep: true,
    }
}

#[test]
fn index_option_separates_discounted_all_default_payment() {
    let d = Date::from_ymd(2026, 1, 1).unwrap();
    let df = sample_discount_curve(d);
    let copula = FactorCopulaFamily::Gaussian {
        loadings: vec![0.0],
    };
    let issuer = |w, r, p: f64| {
        InhomogeneousIssuerSpec::from_survival_curve(
            w,
            r,
            SurvivalProbabilityCurve::new(d, vec![1.0, 2.0], vec![-(-p).ln_1p(), 0.0]),
        )
    };
    for (pool, joint, loss, front, surviving) in [
        (vec![issuer(1.0, 0.4, 0.1)], 0.1, 0.6, 0.06, 0.9),
        (
            vec![issuer(1.0, 0.2, 0.1), issuer(3.0, 0.6, 0.2)],
            0.02,
            0.5,
            0.08,
            0.825,
        ),
    ] {
        for include_fep in [true, false] {
            let mut opt = index_option();
            opt.include_fep = include_fep;
            let payer = price_credit_index_swaption(&opt, &pool, &copula, &df).unwrap();
            opt.is_payer = false;
            let recv = price_credit_index_swaption(&opt, &pool, &copula, &df).unwrap();
            let fep = if include_fep {
                df.discount_factor(1.0) * front
            } else {
                0.0
            };
            let all = if include_fep {
                df.discount_factor(1.0) * joint * loss
            } else {
                0.0
            };
            let ann = df.discount_factor(2.0) * surviving;
            let net = fep - opt.strike_spread * ann;
            assert!((payer.front_end_protection_pv - fep).abs() < 2e-15);
            assert!((payer.default_adjusted_forward_spread - (fep - all) / ann).abs() < 2e-15);
            assert!((payer.npv - net.max(all)).abs() < 2e-15);
            assert!((recv.npv - (all - net).max(0.0)).abs() < 2e-15);
            assert!((payer.npv - recv.npv - net).abs() < 2e-15);
        }
    }
}

#[test]
fn index_option_uses_no_armageddon_spread_for_black_and_its_risk() {
    type D = Dual2<2>;
    let d = Date::from_ymd(2026, 1, 1).unwrap();
    let df = sample_discount_curve_ad::<D>(d);
    let prob = D::variable(0.1, 0);
    let vol = D::variable(0.3, 1);
    let curve = SurvivalProbabilityCurve::new(d, vec![1.0, 2.0], vec![-(-prob).ln_1p(), D::zero()]);
    let pool =
        vec![InhomogeneousIssuerSpec::from_survival_curve(D::one(), D::from_value(0.4), curve); 2];
    let mut opt = index_option();
    opt.spread_volatility = vol;
    let copula = FactorCopulaFamily::Gaussian {
        loadings: vec![D::zero()],
    };
    let payer = price_credit_index_swaption(&opt, &pool, &copula, &df).unwrap();
    let ann = (D::one() - prob) * df.discount_factor(2.0);
    let forward = prob * 0.6 * df.discount_factor(1.0) / df.discount_factor(2.0);
    let d1 = (forward / opt.strike_spread).ln() / vol + vol * 0.5;
    let call = ann * (forward * d1.norm_cdf() - opt.strike_spread * (d1 - vol).norm_cdf());
    let expected = call + prob * prob * 0.6 * df.discount_factor(1.0);
    let err = payer.npv - expected;
    assert!(err.val.abs() < 1e-14);
    assert!(err.d1.iter().all(|v| v.abs() < 1e-13));
    assert!(err.d2.iter().flatten().all(|v| v.abs() < 1e-12));
}

#[test]
fn index_option_handles_vanishing_and_extinguished_annuity() {
    let d = Date::from_ymd(2026, 1, 1).unwrap();
    let df = DiscountCurve::new(d, vec![1.0, 2.0], vec![1.0, 1.0]);
    let copula = FactorCopulaFamily::Gaussian {
        loadings: vec![0.5],
    };
    let mut opt = index_option();
    let pool = |h| {
        [InhomogeneousIssuerSpec::from_survival_curve(
            1.0,
            0.4,
            SurvivalProbabilityCurve::new(d, vec![1.0, 2.0], vec![h, 0.02]),
        )]
    };
    let extinguished = price_credit_index_swaption(&opt, &pool(800.0), &copula, &df).unwrap();
    assert_eq!(extinguished.npv, 0.6);
    assert_eq!(extinguished.forward_risky_annuity_pv, 0.0);
    assert_eq!(extinguished.default_adjusted_forward_spread, 0.0);
    let tiny = price_credit_index_swaption(&opt, &pool(1e-20), &copula, &df).unwrap();
    assert!((tiny.front_end_protection_pv / 6e-21 - 1.0).abs() < 1e-14);
    let thin = price_credit_index_swaption(&opt, &pool(40.0), &copula, &df).unwrap();
    assert!((thin.default_adjusted_forward_spread - 1.2 * 0.01_f64.tanh()).abs() < 1e-15);
    opt.payment_times = vec![1.5];
    assert!(price_credit_index_swaption(&opt, &pool(0.02), &copula, &df).is_err());
}

#[test]
fn index_option_last_default_agrees_with_independent_shock_and_copula_laws() {
    let d = Date::from_ymd(2026, 1, 1).unwrap();
    let df = DiscountCurve::new(d, vec![1.0, 2.0], vec![1.0, 1.0]);
    let mut opt = index_option();
    opt.strike_spread = 4.0;
    let h = [0.12_f64, 0.2, 0.08];
    let pool = h.map(|x| {
        InhomogeneousIssuerSpec::from_survival_curve(
            1.0,
            0.4,
            SurvivalProbabilityCurve::new(d, vec![1.0, 2.0], vec![x, 0.0]),
        )
    });
    let sys = 0.3;
    let sec = [0.2, 0.5];
    let sectors = [0, 1, 0];
    let mo = FactorCopulaFamily::MarshallOlkin {
        systemic_intensity: sys,
        sector_intensities: sec.to_vec(),
        sector_assignments: sectors.to_vec(),
    };
    // Inclusion-exclusion over joint survival under independent shocks.
    let mut joint = 0.0;
    for mask in 0_u32..8 {
        let mut common = 0.0_f64;
        let mut within = [0.0_f64; 2];
        let mut idio = 0.0;
        for i in 0..3 {
            if mask & (1 << i) != 0 {
                let g = sectors[i];
                let u = h[i] / (1.0 + sys + sec[g]);
                common = common.max(u);
                within[g] = within[g].max(u);
                idio += u;
            }
        }
        let s = (-idio - sys * common - sec[0] * within[0] - sec[1] * within[1]).exp();
        joint += if mask.count_ones() % 2 == 0 { s } else { -s };
    }
    let payer = price_credit_index_swaption(&opt, &pool, &mo, &df).unwrap();
    assert!((payer.npv - 0.6 * joint).abs() < 2e-15);

    let q = h.map(|x| -(-x).exp_m1());
    for theta in [0.0, 1.0, 2.5] {
        let clay = FactorCopulaFamily::Clayton { theta };
        let payer = price_credit_index_swaption(&opt, &pool, &clay, &df).unwrap();
        let joint = if theta == 0.0 {
            q.iter().product()
        } else {
            (q.iter().map(|x| x.powf(-theta)).sum::<f64>() - 2.0).powf(-1.0 / theta)
        };
        assert!((payer.npv - 0.6 * joint).abs() < 2e-15);
        let single = price_credit_index_swaption(&opt, &pool[..1], &clay, &df).unwrap();
        assert_eq!(single.default_adjusted_forward_spread, 0.0);
    }
}

#[test]
fn exact_compound_grid_roots_are_unique_and_bad_trials_propagate() {
    let d = Date::from_ymd(2026, 1, 1).unwrap();
    let df = DiscountCurve::new(d, vec![1.0, 2.0], vec![1.0, 1.0]);
    let pool = vec![InhomogeneousIssuerSpec::from_single_horizon_prob(1.0, 0.0, 0.1); 2];
    let method = LossAggregationMethod::MeanPreservingBucketing { buckets: 10 };
    let kind = BaseCorrelationCopulaKind::Gaussian;
    let mut quote = BaseTrancheMarketQuote {
        attachment: 0.0,
        detachment: 0.5,
        running_spread: 0.0,
        upfront: 0.0,
    };
    let solve = |quote: &_, issuers: &[_], m| {
        calibrate_compound_correlation(quote, issuers, kind, m, &df, &[1.0], &[], true)
    };
    for rho in [0.2_f64, 0.4, 0.6, 0.96] {
        // The equity tranche pays at the first default and the quote
        // lies exactly on a point of the correlation scan.
        let family = FactorCopulaFamily::Gaussian {
            loadings: vec![rho.sqrt()],
        };
        let dist = compute_portfolio_loss_distribution(&pool, &family, method, 1.0).unwrap();
        quote.upfront = dist.expected_tranche_loss(0.0, 0.5) / 0.5;
        assert!((solve(&quote, &pool, method).unwrap() - rho).abs() < 1e-12);
    }
    assert!(matches!(
        solve(&quote, &[], method),
        Err(BespokeCopulaError::InvalidInput(_))
    ));
    let invalid = LossAggregationMethod::MeanPreservingBucketing { buckets: 0 };
    assert!(matches!(
        solve(&quote, &pool, invalid),
        Err(BespokeCopulaError::InvalidInput(_))
    ));
    assert!(matches!(
        calibrate_arbitrage_free_etl_surface(
            &[quote],
            &pool,
            kind,
            invalid,
            &df,
            &[1.0],
            &[],
            true
        ),
        Err(BespokeCopulaError::InvalidInput(_))
    ));

    let invalid_curve = SurvivalProbabilityCurve {
        reference_date: d,
        pillar_times: vec![1.0],
        hazard_rates: vec![],
    };
    let invalid_pool = [InhomogeneousIssuerSpec::from_survival_curve(
        1.0,
        0.4,
        invalid_curve,
    )];
    assert!(matches!(
        solve(&quote, &invalid_pool, method),
        Err(BespokeCopulaError::InvalidInput(_))
    ));
}

#[test]
fn loss_fft_keeps_rare_defaults_and_zero_exposure_risk() {
    type D = Dual2<2>;
    let p = D::variable(1e-20, 0);
    for (losses, probabilities) in [
        ([D::variable(0.6, 1), D::zero()], [p, D::zero()]),
        ([D::variable(0.0, 1), D::from_value(0.6)], [p, p * 2.0]),
        ([D::variable(0.0, 1), D::zero()], [p, p * 2.0]),
    ] {
        let (levels, masses) = laurent_gregory_lattice_fft(&losses, &probabilities, 8).unwrap();
        let mean = levels
            .iter()
            .zip(masses)
            .fold(D::zero(), |sum, (l, m)| sum + *l * m);
        let target = losses[0] * probabilities[0] + losses[1] * probabilities[1];
        let err = mean - target;
        assert!(err.val.abs() < 1e-32, "mean {mean:?} vs {target:?}");
        assert!(err.d1[0].abs() < 1e-12 && err.d1[1].abs() < 1e-32);
        assert!(err.d2[0][1].abs() < 1e-12);
    }

    let pool = vec![InhomogeneousIssuerSpec::from_single_horizon_prob(1.0, 0.4, 1e-20); 3];
    for family in [
        FactorCopulaFamily::Gaussian {
            loadings: vec![0.0],
        },
        FactorCopulaFamily::MarshallOlkin {
            systemic_intensity: 0.2,
            sector_intensities: vec![0.1, 0.4],
            sector_assignments: vec![0, 1, 1],
        },
    ] {
        let law = compute_portfolio_loss_distribution(
            &pool,
            &family,
            LossAggregationMethod::ExactLatticeFft { grid_power: 8 },
            1.0,
        )
        .unwrap();
        assert!(
            (law.expected_loss / 6e-21 - 1.0).abs() < 2e-13,
            "{family:?} expected loss {}",
            law.expected_loss
        );
    }
}

#[test]
fn tiny_write_down_and_short_annuity_keep_their_cash_and_spread() {
    let curve = ql_curves::FlatForwardCurve::new(Date::from_ymd(2026, 1, 1).unwrap(), 0.);
    let copula = FactorCopulaFamily::Gaussian { loadings: vec![0.] };
    let value = |p, n, alpha, rate| {
        let names = [InhomogeneousIssuerSpec::from_single_horizon_prob(
            1., 0.4, p,
        )];
        let contract = CopulaCdoTrancheSpec {
            side: ProtectionSide::Buyer,
            notional: n,
            attachment: 0.,
            detachment: 1.,
            running_spread: rate,
            upfront: 0.,
            payment_times: vec![1.],
            accrual_fractions: vec![alpha],
            settles_accrual: true,
        };
        price_copula_cdo_tranche(
            &contract,
            &names,
            &copula,
            LossAggregationMethod::MeanPreservingBucketing { buckets: 10 },
            &curve,
        )
    };
    // Top-down recovery amortisation writes the entire defaulted name off the fee leg.
    let small = value(1e-20, 1e20, 1., 0.1).unwrap();
    assert!((small.accrual_on_default_npv - 0.05).abs() < 1e-15);
    let short = value(0.2, 1., 1e-16, 0.).unwrap();
    assert!((short.fair_spread * 9e-17 - 0.12).abs() < 1e-15);
    let large = value(0., 1e308, 0.25, 2.).unwrap();
    assert_eq!(large.premium_leg_npv, 5e307);
    assert_eq!(large.accrual_on_default_npv, 0.);
    assert!(matches!(
        value(0.2, 1e308, 1., 2.),
        Err(BespokeCopulaError::InvalidInput(_))
    ));
    let kth = InhomogeneousKthToDefaultSpec {
        side: ProtectionSide::Buyer,
        k: 1,
        notional: 1e308,
        running_spread: 2.,
        payment_times: vec![1.],
        accrual_fractions: vec![0.25],
        settles_accrual: true,
    };
    let names = [InhomogeneousIssuerSpec::from_single_horizon_prob(
        1., 0.4, 0.,
    )];
    let first = price_inhomogeneous_kth_to_default(&kth, &names, &copula, &curve).unwrap();
    assert_eq!(first.premium_leg_npv, large.premium_leg_npv);
    assert_eq!(first.npv, large.npv);
}

fn linear_bespoke_surface() -> ArbitrageFreeEtlSurface {
    ArbitrageFreeEtlSurface {
        detachments: vec![0.5],
        base_correlations: vec![0.],
        base_expected_tranche_losses: vec![0.15],
        secant_slopes: vec![0.3, 0.3],
        index_expected_loss: 0.3,
        max_loss_fraction: 1.,
        maturity: 1.,
        payment_times: vec![1.],
        accrual_fractions: vec![1.],
        settles_accrual: true,
        etl_spline: MonotoneConcaveHermiteSpline::try_new(vec![0., 0.5, 1.], vec![0., 0.15, 0.3])
            .unwrap(),
    }
}

#[test]
fn malformed_bespoke_curves_and_decreasing_default_probabilities_fail_cleanly() {
    let curve = ql_curves::FlatForwardCurve::new(Date::from_ymd(2026, 1, 1).unwrap(), 0.);
    let spec = BespokeCdoTrancheSpec {
        side: ProtectionSide::Buyer,
        notional: 1.,
        attachment: 0.25,
        detachment: 0.4,
        running_spread: 0.01,
        upfront: 0.,
        el_ratio_exponent_gamma: 1.,
        payment_times: vec![0.5, 1.],
        accrual_fractions: vec![],
        settles_accrual: true,
    };
    let value = |surface: &ArbitrageFreeEtlSurface, first| {
        let names = [InhomogeneousIssuerSpec::from_horizon_probs(
            1.,
            0.,
            vec![first, 0.3],
        )];
        price_bespoke_cdo_tranche(&spec, &names, surface, &curve)
    };
    let mut surface = linear_bespoke_surface();
    assert!(matches!(
        value(&surface, 0.6),
        Err(BespokeCopulaError::InvalidInput(_))
    ));
    surface.etl_spline.slopes.clear();
    assert!(matches!(
        value(&surface, 0.1),
        Err(BespokeCopulaError::InvalidInput(_))
    ));
    assert!(surface.expected_tranche_loss(0.25, 0.4).is_nan());
}

#[test]
fn adjacent_bespoke_strikes_preserve_the_spline_slope_across_knots() {
    let surface = linear_bespoke_surface();
    let names = [InhomogeneousIssuerSpec::from_single_horizon_prob(
        1., 0., 0.3,
    )];
    let curve = ql_curves::FlatForwardCurve::new(Date::from_ymd(2026, 1, 1).unwrap(), 0.);
    for (a, d) in [
        (0.25_f64, 0.25_f64.next_up()),
        (0.5_f64.next_down(), 0.5_f64.next_up()),
        (1_f64.next_down(), 1.),
    ] {
        let etl = surface.expected_tranche_loss(a, d);
        assert!((etl / (d - a) - 0.3).abs() < 2e-15, "[{a}, {d}] {etl}");
        let spec = BespokeCdoTrancheSpec {
            side: ProtectionSide::Buyer,
            notional: 1.,
            attachment: a,
            detachment: d,
            running_spread: 0.01,
            upfront: 0.,
            el_ratio_exponent_gamma: 1.,
            payment_times: vec![1.],
            accrual_fractions: vec![1.],
            settles_accrual: true,
        };
        let report = price_bespoke_cdo_tranche(&spec, &names, &surface, &curve).unwrap();
        assert!((report.protection_leg_npv - 0.3).abs() < 2e-15);
        assert!((report.risky_annuity - 0.85).abs() < 2e-15);
    }
}

#[test]
fn credit_bucket_capacity_and_discount_failures_are_typed() {
    assert!(matches!(
        hull_white_mean_preserving_bucketing(&[0.6], &[0.1], usize::MAX),
        Err(BespokeCopulaError::InvalidInput(_))
    ));
    let d = Date::from_ymd(2026, 1, 1).unwrap();
    let pool = [InhomogeneousIssuerSpec::from_survival_curve(
        1.0,
        0.4,
        SurvivalProbabilityCurve::new(d, vec![2.0], vec![0.1]),
    )];
    let discount = ql_curves::FlatForwardCurve::new(d, 1_000.0);
    let family = FactorCopulaFamily::Gaussian {
        loadings: vec![0.0],
    };
    let method = LossAggregationMethod::MeanPreservingBucketing {
        buckets: usize::MAX,
    };
    assert!(matches!(
        compute_portfolio_loss_distribution(&pool, &family, method, 1.0),
        Err(BespokeCopulaError::InvalidInput(_))
    ));
    assert!(matches!(
        price_credit_index_swaption(&index_option(), &pool, &family, &discount),
        Err(BespokeCopulaError::InvalidInput(_))
    ));
}

#[test]
fn issuer_curves_use_the_default_increment_and_check_all_public_nodes() {
    let d = Date::from_ymd(2026, 1, 1).unwrap();
    let curve = SurvivalProbabilityCurve::new(d, vec![1.0], vec![1e-20]);
    let mut pool = [InhomogeneousIssuerSpec::from_survival_curve(
        1.0, 0.4, curve,
    )];
    let copula = FactorCopulaFamily::Gaussian {
        loadings: vec![0.0],
    };
    let method = LossAggregationMethod::MeanPreservingBucketing { buckets: 10 };
    let law = compute_portfolio_loss_distribution(&pool, &copula, method, 1.0).unwrap();
    assert!((law.analytical_pool_expected_loss / 6e-21 - 1.0).abs() < 1e-14);
    let saddle = SaddlePointLossModel::from_inhomogeneous_specs(&pool, &copula, 1.0).unwrap();
    assert!((saddle.expected_loss() / 6e-21 - 1.0).abs() < 1e-14);
    pool[0]
        .survival_curve
        .as_mut()
        .unwrap()
        .hazard_rates
        .push(0.4);
    assert!(compute_portfolio_loss_distribution(&pool, &copula, method, 1.0).is_err());
    assert!(SaddlePointLossModel::from_inhomogeneous_specs(&pool, &copula, 1.0).is_err());
    assert!(
        price_credit_index_swaption(&index_option(), &pool, &copula, &sample_discount_curve(d))
            .is_err()
    );
}

fn build_125_inhomogeneous_cdx_basket(ref_date: Date) -> Vec<InhomogeneousIssuerSpec<f64>> {
    (0..125)
        .map(|i| {
            let weight = 0.7 + 0.6 * ((i * 37 + 11) % 125) as f64 / 124.0;
            let recovery = 0.22 + 0.36 * ((i * 53 + 7) % 125) as f64 / 124.0;
            let h1 = 0.004 + 0.032 * ((i * 19 + 3) % 125) as f64 / 124.0;
            let h3 = h1 * (1.08 + 0.15 * ((i % 5) as f64) / 4.0);
            let h5 = h3 * (1.05 + 0.10 * ((i % 7) as f64) / 6.0);
            let curve =
                SurvivalProbabilityCurve::new(ref_date, vec![1.0, 3.0, 5.0], vec![h1, h3, h5]);
            InhomogeneousIssuerSpec::from_survival_curve(weight, recovery, curve)
        })
        .collect()
}

#[test]
fn hull_white_bucketing_exact_conservation_and_fft_agreement_125_names() {
    let ref_date = Date::from_ymd(2025, 1, 15).unwrap();
    let discount = sample_discount_curve(ref_date);
    let issuers = build_125_inhomogeneous_cdx_basket(ref_date);

    // 1. Direct conditional loss distribution conservation check on N=125 inhomogeneous names.
    let weight_sum: f64 = issuers.iter().map(|x| x.notional_weight).sum();
    let losses: Vec<f64> = issuers
        .iter()
        .map(|x| (x.notional_weight / weight_sum) * (1.0 - x.recovery_rate))
        .collect();
    let cond_probs: Vec<f64> = issuers
        .iter()
        .enumerate()
        .map(|(i, x)| {
            let q = 1.0 - x.survival_curve.as_ref().unwrap().survival_probability(5.0);
            (q * (0.65 + 0.7 * ((i * 17) % 29) as f64 / 28.0)).clamp(1e-4, 0.95)
        })
        .collect();
    let exact_cond_mean: f64 = losses.iter().zip(&cond_probs).map(|(l, p)| l * p).sum();

    let (hw_levels, hw_masses) =
        hull_white_mean_preserving_bucketing(&losses, &cond_probs, 400).unwrap();
    let hw_mass_sum: f64 = hw_masses.iter().sum();
    let hw_mean: f64 = hw_levels.iter().zip(&hw_masses).map(|(a, m)| a * m).sum();
    assert!(
        (hw_mass_sum - 1.0).abs() < 1e-14,
        "Hull-White mass conservation violated: {}",
        (hw_mass_sum - 1.0).abs()
    );
    assert!(
        (hw_mean - exact_cond_mean).abs() < 1e-14,
        "Hull-White first-moment conservation violated: {}",
        (hw_mean - exact_cond_mean).abs()
    );

    let (fft_levels, fft_masses) = laurent_gregory_lattice_fft(&losses, &cond_probs, 12).unwrap();
    let fft_mass_sum: f64 = fft_masses.iter().sum();
    let fft_mean: f64 = fft_levels.iter().zip(&fft_masses).map(|(a, m)| a * m).sum();
    assert!((fft_mass_sum - 1.0).abs() < 1e-14);
    assert!((fft_mean - exact_cond_mean).abs() < 1e-14);

    // 2. Unconditional N=125 heterogeneous Gaussian factor copula: Bucketing vs FFT agreement.
    let loadings: Vec<f64> = (0..125)
        .map(|i| 0.35 + 0.30 * ((i * 23 + 5) % 125) as f64 / 124.0)
        .collect();
    let copula = FactorCopulaFamily::Gaussian { loadings };
    let dist_hw = compute_portfolio_loss_distribution(
        &issuers,
        &copula,
        LossAggregationMethod::MeanPreservingBucketing { buckets: 600 },
        5.0,
    )
    .unwrap();
    let dist_fft = compute_portfolio_loss_distribution(
        &issuers,
        &copula,
        LossAggregationMethod::ExactLatticeFft { grid_power: 12 },
        5.0,
    )
    .unwrap();

    assert!(dist_hw.mass_conservation_error() < 1e-14);
    assert!(dist_hw.mean_conservation_error() < 1e-14);
    assert!(dist_fft.mass_conservation_error() < 1e-14);
    assert!(dist_fft.mean_conservation_error() < 1e-14);

    for (a, d) in [
        (0.00, 0.03),
        (0.03, 0.07),
        (0.07, 0.10),
        (0.10, 0.15),
        (0.15, 0.30),
        (0.30, 1.00),
    ] {
        let etl_hw = dist_hw.expected_tranche_loss(a, d);
        let etl_fft = dist_fft.expected_tranche_loss(a, d);
        assert!(
            (etl_hw - etl_fft).abs() < 2.5e-5,
            "tranche [{a}, {d}] ETL mismatch: hw={etl_hw}, fft={etl_fft}"
        );
    }

    // Verify full ORE-consistent CDO tranche valuation including super-senior [0.30, 1.00]
    // zero-recovery write-down adjustment and accrual-on-default.
    let payment_times: Vec<f64> = (1..=10).map(|k| 0.5 * k as f64).collect();
    for (a, d) in [(0.03, 0.07), (0.30, 1.00)] {
        let spec = CopulaCdoTrancheSpec {
            side: ProtectionSide::Buyer,
            notional: 10_000_000.0,
            attachment: a,
            detachment: d,
            running_spread: 0.01,
            upfront: 0.0,
            payment_times: payment_times.clone(),
            accrual_fractions: vec![],
            settles_accrual: true,
        };
        let val_hw = price_copula_cdo_tranche(
            &spec,
            &issuers,
            &copula,
            LossAggregationMethod::MeanPreservingBucketing { buckets: 500 },
            &discount,
        )
        .unwrap();
        let val_fft = price_copula_cdo_tranche(
            &spec,
            &issuers,
            &copula,
            LossAggregationMethod::ExactLatticeFft { grid_power: 12 },
            &discount,
        )
        .unwrap();
        assert!(val_hw.accrual_on_default_npv > 0.0);
        assert!(
            (val_hw.fair_spread - val_fft.fair_spread).abs() < 2e-5,
            "tranche [{a}, {d}] fair spread mismatch: hw={}, fft={}",
            val_hw.fair_spread,
            val_fft.fair_spread
        );
    }
}

#[test]
fn full_capital_structure_partition_across_all_five_copula_families() {
    let ref_date = Date::from_ymd(2025, 1, 15).unwrap();
    let n = 25usize;
    let issuers: Vec<InhomogeneousIssuerSpec<f64>> = (0..n)
        .map(|i| {
            let w = 0.8 + 0.5 * (i as f64) / (n - 1) as f64;
            let rec = 0.25 + 0.30 * ((i * 7 + 3) % n) as f64 / (n - 1) as f64;
            let h = 0.008 + 0.028 * ((i * 11 + 2) % n) as f64 / (n - 1) as f64;
            let curve = SurvivalProbabilityCurve::new(ref_date, vec![5.0], vec![h]);
            InhomogeneousIssuerSpec::from_survival_curve(w, rec, curve)
        })
        .collect();

    let loadings: Vec<f64> = (0..n)
        .map(|i| 0.30 + 0.35 * (i as f64) / (n - 1) as f64)
        .collect();
    let sector_assignments: Vec<usize> = (0..n).map(|i| i % 3).collect();

    let families = [
        (
            "Gaussian",
            FactorCopulaFamily::Gaussian {
                loadings: loadings.clone(),
            },
        ),
        (
            "StudentT",
            FactorCopulaFamily::StudentT {
                loadings: loadings.clone(),
                df_market: 4.5,
            },
        ),
        (
            "DoubleT",
            FactorCopulaFamily::DoubleT {
                loadings: loadings.clone(),
                df_market: 5.0,
                df_idiosyncratic: 6.0,
            },
        ),
        ("Clayton", FactorCopulaFamily::Clayton { theta: 0.85 }),
        (
            "MarshallOlkin",
            FactorCopulaFamily::MarshallOlkin {
                systemic_intensity: 0.18,
                sector_intensities: vec![0.12, 0.25, 0.08],
                sector_assignments,
            },
        ),
    ];

    let partition = [0.0, 0.03, 0.07, 0.10, 0.15, 0.30, 1.0];
    for (name, family) in &families {
        for method in [
            LossAggregationMethod::MeanPreservingBucketing { buckets: 250 },
            LossAggregationMethod::ExactLatticeFft { grid_power: 9 },
        ] {
            let dist = compute_portfolio_loss_distribution(&issuers, family, method, 5.0).unwrap();
            assert!(
                dist.mass_conservation_error() < 1e-13,
                "{name} ({method:?}) mass error: {}",
                dist.mass_conservation_error()
            );
            let sum_etl: f64 = partition
                .windows(2)
                .map(|w| dist.expected_tranche_loss(w[0], w[1]))
                .sum();
            let err = (sum_etl - dist.analytical_pool_expected_loss).abs();
            assert!(
                err < 1e-13,
                "{name} ({method:?}) capital-structure partition error: {err} (sum={sum_etl}, el={})",
                dist.analytical_pool_expected_loss
            );
        }
    }
}

#[test]
fn inhomogeneous_kth_to_default_sum_identity_and_valuation_across_families() {
    let ref_date = Date::from_ymd(2025, 1, 15).unwrap();
    let discount = sample_discount_curve(ref_date);
    let n = 12usize;
    let issuers: Vec<InhomogeneousIssuerSpec<f64>> = (0..n)
        .map(|i| {
            let w = 0.85 + 0.3 * (i as f64) / (n - 1) as f64;
            let rec = 0.30 + 0.25 * ((i * 5 + 1) % n) as f64 / (n - 1) as f64;
            let h = 0.010 + 0.035 * ((i * 3 + 2) % n) as f64 / (n - 1) as f64;
            let curve = SurvivalProbabilityCurve::new(ref_date, vec![2.0, 5.0], vec![h, 1.15 * h]);
            InhomogeneousIssuerSpec::from_survival_curve(w, rec, curve)
        })
        .collect();

    let horizon = 5.0;
    let sum_qi: f64 = issuers
        .iter()
        .map(|iss| {
            1.0 - iss
                .survival_curve
                .as_ref()
                .unwrap()
                .survival_probability(horizon)
        })
        .sum();

    let loadings: Vec<f64> = (0..n)
        .map(|i| 0.25 + 0.4 * (i as f64) / (n - 1) as f64)
        .collect();
    let families = [
        FactorCopulaFamily::Gaussian {
            loadings: loadings.clone(),
        },
        FactorCopulaFamily::StudentT {
            loadings: loadings.clone(),
            df_market: 5.0,
        },
        FactorCopulaFamily::DoubleT {
            loadings,
            df_market: 4.5,
            df_idiosyncratic: 5.5,
        },
        FactorCopulaFamily::Clayton { theta: 0.65 },
        FactorCopulaFamily::MarshallOlkin {
            systemic_intensity: 0.15,
            sector_intensities: vec![0.10, 0.22],
            sector_assignments: (0..n).map(|i| i % 2).collect(),
        },
    ];

    for (idx, family) in families.iter().enumerate() {
        let kth_probs =
            inhomogeneous_kth_to_default_probabilities(&issuers, family, horizon).unwrap();
        assert_eq!(kth_probs.len(), n);
        // P(tau_(1) <= t) >= P(tau_(2) <= t) >= ... >= P(tau_(N) <= t)
        for pair in kth_probs.windows(2) {
            assert!(pair[0] >= pair[1] - 1e-14);
        }
        let sum_kth: f64 = kth_probs.iter().sum();
        let err = (sum_kth - sum_qi).abs();
        assert!(
            err < 1e-13,
            "family #{idx} k-th-to-default sum identity error: {err} ({sum_kth} vs {sum_qi})"
        );
    }

    // Verify k-th-to-default spread monotonicity and protection leg partition on Gaussian copula.
    let payment_times = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let mut prev_spread = f64::INFINITY;
    let mut sum_prot = 0.0;
    for k in 1..=n {
        let spec = InhomogeneousKthToDefaultSpec {
            side: ProtectionSide::Buyer,
            k,
            notional: 1.0,
            running_spread: 0.01,
            payment_times: payment_times.clone(),
            accrual_fractions: vec![],
            settles_accrual: true,
        };
        let val =
            price_inhomogeneous_kth_to_default(&spec, &issuers, &families[0], &discount).unwrap();
        assert!(
            val.fair_spread <= prev_spread + 1e-12,
            "k={k} spread {} exceeded k={} spread {prev_spread}",
            val.fair_spread,
            k - 1
        );
        prev_spread = val.fair_spread;
        sum_prot += val.protection_leg_npv;
    }
    // Compare sum_{k=1}^N V_prot^(k) against sum_{i=1}^N weighted single-name midpoint protection.
    let w_sum: f64 = issuers.iter().map(|x| x.notional_weight).sum();
    let mut single_name_prot_sum = 0.0;
    for iss in &issuers {
        let eff_lgd = (iss.notional_weight / w_sum) * (n as f64) * (1.0 - iss.recovery_rate);
        let c = iss.survival_curve.as_ref().unwrap();
        let mut prev_t = 0.0;
        for &t in &payment_times {
            let dq = c.survival_probability(prev_t) - c.survival_probability(t);
            single_name_prot_sum += discount.discount_factor(0.5 * (prev_t + t)) * dq * eff_lgd;
            prev_t = t;
        }
    }
    assert!(
        (sum_prot - single_name_prot_sum).abs() < 1e-13,
        "leave-one-out cavity protection partition error: {}",
        (sum_prot - single_name_prot_sum).abs()
    );
}

#[test]
fn asymptotic_copula_limits_student_t_double_t_and_clayton() {
    let ref_date = Date::from_ymd(2025, 1, 15).unwrap();
    let n = 20usize;
    let issuers: Vec<InhomogeneousIssuerSpec<f64>> = (0..n)
        .map(|i| {
            let w = 1.0 + 0.25 * (i as f64) / (n - 1) as f64;
            let rec = 0.35 + 0.15 * ((i * 3) % n) as f64 / (n - 1) as f64;
            let q = 0.02 + 0.08 * ((i * 7 + 1) % n) as f64 / (n - 1) as f64;
            InhomogeneousIssuerSpec::from_single_horizon_prob(w, rec, q)
        })
        .collect();
    let _ = ref_date;
    let loadings: Vec<f64> = (0..n)
        .map(|i| 0.35 + 0.25 * (i as f64) / (n - 1) as f64)
        .collect();
    let method = LossAggregationMethod::MeanPreservingBucketing { buckets: 300 };

    let dist_gauss = compute_portfolio_loss_distribution(
        &issuers,
        &FactorCopulaFamily::Gaussian {
            loadings: loadings.clone(),
        },
        method,
        5.0,
    )
    .unwrap();
    let dist_st_inf = compute_portfolio_loss_distribution(
        &issuers,
        &FactorCopulaFamily::StudentT {
            loadings: loadings.clone(),
            df_market: 50_000.0,
        },
        method,
        5.0,
    )
    .unwrap();
    let dist_dt_inf = compute_portfolio_loss_distribution(
        &issuers,
        &FactorCopulaFamily::DoubleT {
            loadings,
            df_market: 50_000.0,
            df_idiosyncratic: 50_000.0,
        },
        method,
        5.0,
    )
    .unwrap();

    for (a, d) in [(0.0, 0.03), (0.03, 0.07), (0.07, 0.15), (0.15, 1.0)] {
        let eg = dist_gauss.expected_tranche_loss(a, d);
        let est = dist_st_inf.expected_tranche_loss(a, d);
        let edt = dist_dt_inf.expected_tranche_loss(a, d);
        assert!(
            (eg - est).abs() < 5e-6,
            "StudentT(nu->inf) vs Gaussian [{a},{d}]: {est} vs {eg}"
        );
        assert!(
            (eg - edt).abs() < 5e-6,
            "DoubleT(nu->inf) vs Gaussian [{a},{d}]: {edt} vs {eg}"
        );
    }

    // Clayton(theta -> 0+) -> independence == Gaussian(loadings = 0) == MarshallOlkin(0, [])
    let dist_indep = compute_portfolio_loss_distribution(
        &issuers,
        &FactorCopulaFamily::Gaussian {
            loadings: vec![0.0],
        },
        method,
        5.0,
    )
    .unwrap();
    let dist_clayton_tiny = compute_portfolio_loss_distribution(
        &issuers,
        &FactorCopulaFamily::Clayton { theta: 1e-10 },
        method,
        5.0,
    )
    .unwrap();
    let dist_mo_zero = compute_portfolio_loss_distribution(
        &issuers,
        &FactorCopulaFamily::MarshallOlkin {
            systemic_intensity: 0.0,
            sector_intensities: vec![],
            sector_assignments: vec![],
        },
        method,
        5.0,
    )
    .unwrap();

    for (a, d) in [(0.0, 0.03), (0.03, 0.07), (0.07, 0.15), (0.15, 1.0)] {
        let ei = dist_indep.expected_tranche_loss(a, d);
        let ec = dist_clayton_tiny.expected_tranche_loss(a, d);
        let emo = dist_mo_zero.expected_tranche_loss(a, d);
        assert!(
            (ei - ec).abs() < 1e-9,
            "Clayton(theta->0+) vs independence [{a},{d}]: {ec} vs {ei}"
        );
        assert!(
            (ei - emo).abs() < 1e-13,
            "MarshallOlkin(0) vs independence [{a},{d}]: {emo} vs {ei}"
        );
    }
}

#[test]
fn arbitrage_violation_detection_non_unique_compound_and_unclamped_steep_skew() {
    let ref_date = Date::from_ymd(2025, 1, 15).unwrap();
    let discount = sample_discount_curve(ref_date);
    let n = 25usize;
    let index_issuers: Vec<InhomogeneousIssuerSpec<f64>> = (0..n)
        .map(|i| {
            let h = 0.009 + 0.008 * (i as f64) / (n - 1) as f64;
            let curve = SurvivalProbabilityCurve::new(ref_date, vec![5.0], vec![h]);
            InhomogeneousIssuerSpec::from_survival_curve(1.0, 0.40, curve)
        })
        .collect();
    let payment_times = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let method = LossAggregationMethod::MeanPreservingBucketing { buckets: 240 };

    // Helper to synthesize base-tranche quotes from chosen base correlations [rho_1, ..., rho_m].
    let make_quotes_from_base_rhos = |detachments: &[f64], rhos: &[f64]| {
        let mut quotes = Vec::new();
        let mut prev_prot_pool = 0.0;
        let mut prev_ann_pool = 0.0;
        let mut prev_k = 0.0;
        for (&k, &rho) in detachments.iter().zip(rhos.iter()) {
            let spec = CopulaCdoTrancheSpec {
                side: ProtectionSide::Buyer,
                notional: k,
                attachment: 0.0,
                detachment: k,
                running_spread: 0.01,
                upfront: 0.0,
                payment_times: payment_times.clone(),
                accrual_fractions: vec![],
                settles_accrual: true,
            };
            let copula = FactorCopulaFamily::Gaussian {
                loadings: vec![rho.sqrt()],
            };
            let v = price_copula_cdo_tranche(&spec, &index_issuers, &copula, method, &discount)
                .unwrap();
            let tr_prot = v.protection_leg_npv - prev_prot_pool;
            let tr_ann = v.risky_annuity - prev_ann_pool;
            let width = k - prev_k;
            let fair_s = tr_prot / tr_ann;
            quotes.push(BaseTrancheMarketQuote {
                attachment: prev_k,
                detachment: k,
                running_spread: fair_s,
                upfront: 0.0 * width,
            });
            prev_prot_pool = v.protection_leg_npv;
            prev_ann_pool = v.risky_annuity;
            prev_k = k;
        }
        quotes
    };

    // 1. Non-concave market quotes (extreme correlation jump at 7% followed by lower/flat
    // correlation at 10% causing s_2 < s_3) MUST trigger BaseCorrelationArbitrageViolation!
    let bad_detachments = [0.03, 0.07, 0.10, 0.15, 0.30];
    let bad_rhos = [0.12, 0.45, 0.44, 0.46, 0.62];
    let bad_quotes = make_quotes_from_base_rhos(&bad_detachments, &bad_rhos);
    let err = calibrate_arbitrage_free_etl_surface(
        &bad_quotes,
        &index_issuers,
        BaseCorrelationCopulaKind::Gaussian,
        method,
        &discount,
        &payment_times,
        &[],
        true,
    )
    .unwrap_err();
    match err {
        BespokeCopulaError::BaseCorrelationArbitrageViolation {
            detachment,
            left_slope,
            right_slope,
        } => {
            assert!(detachment > 0.0 && detachment <= 0.30);
            assert!(
                left_slope < right_slope,
                "expected convexity breach left_slope ({left_slope}) < right_slope ({right_slope})"
            );
        }
        other => panic!("expected BaseCorrelationArbitrageViolation, got {other:?}"),
    }

    // 2. NonUniqueCompoundCorrelation on hump-shaped mezzanine tranche [0.07, 0.10] (above EL_pool = 3.77%):
    // At rho -> 0+, spread -> 0; at rho ~ 0.35, spread peaks; at rho = 0.85, spread drops below peak,
    // guaranteeing two distinct compound correlation roots by the Intermediate Value Theorem!
    let mezz_spec = CopulaCdoTrancheSpec {
        side: ProtectionSide::Buyer,
        notional: 1.0,
        attachment: 0.07,
        detachment: 0.10,
        running_spread: 0.01,
        upfront: 0.0,
        payment_times: payment_times.clone(),
        accrual_fractions: vec![],
        settles_accrual: true,
    };
    let mezz_val = price_copula_cdo_tranche(
        &mezz_spec,
        &index_issuers,
        &FactorCopulaFamily::Gaussian {
            loadings: vec![0.85_f64.sqrt()],
        },
        method,
        &discount,
    )
    .unwrap();
    let mezz_quote = BaseTrancheMarketQuote {
        attachment: 0.07,
        detachment: 0.10,
        running_spread: mezz_val.fair_spread,
        upfront: 0.0,
    };
    let comp_err = calibrate_compound_correlation(
        &mezz_quote,
        &index_issuers,
        BaseCorrelationCopulaKind::Gaussian,
        method,
        &discount,
        &payment_times,
        &[],
        true,
    )
    .unwrap_err();
    assert_eq!(
        comp_err,
        BespokeCopulaError::NonUniqueCompoundCorrelation {
            attachment: 0.07,
            detachment: 0.10
        }
    );

    // 3. Steep arbitrage-free correlation skew: verify strictly non-negative interpolated
    // mezzanine ETL and protection across the entire [0, 1 - R_bar] domain WITHOUT clamping!
    let steep_detachments = [0.03, 0.07, 0.10, 0.15, 0.30];
    let steep_rhos = [0.10, 0.19, 0.26, 0.36, 0.54];
    let steep_quotes = make_quotes_from_base_rhos(&steep_detachments, &steep_rhos);
    let surface = calibrate_arbitrage_free_etl_surface(
        &steep_quotes,
        &index_issuers,
        BaseCorrelationCopulaKind::Gaussian,
        method,
        &discount,
        &payment_times,
        &[],
        true,
    )
    .unwrap();

    for (&r_cal, &r_true) in surface.base_correlations.iter().zip(&steep_rhos) {
        assert!((r_cal - r_true).abs() < 1e-9);
    }

    // Check global monotonicity S'(K) >= 0 and concavity S''(K) <= 0 on 200 fine points.
    for j in 0..200 {
        let k0 = 0.60 * (j as f64) / 200.0;
        let k1 = 0.60 * ((j + 1) as f64) / 200.0;
        let slice_etl = surface.expected_tranche_loss(k0, k1);
        assert!(
            slice_etl >= 0.0,
            "negative interpolated slice ETL on [{k0}, {k1}]: {slice_etl}"
        );
        let d1 = surface.etl_spline.derivative(0.5 * (k0 + k1));
        let d2 = surface.etl_spline.second_derivative(0.5 * (k0 + k1));
        assert!(
            (-1e-14..=1.0 + 1e-14).contains(&d1),
            "invalid loss tail probability S'(K) = {d1}"
        );
        assert!(
            d2 <= 1e-12,
            "positive spline curvature (negative loss density) S''(K) = {d2}"
        );
    }

    // Price off-pillar mezzanine bespoke tranche on the steep skew and verify every coupon
    // period ETL increment and protection leg NPV are strictly positive.
    let bespoke_spec = BespokeCdoTrancheSpec {
        side: ProtectionSide::Buyer,
        notional: 5_000_000.0,
        attachment: 0.055,
        detachment: 0.085,
        running_spread: 0.01,
        upfront: 0.0,
        el_ratio_exponent_gamma: 1.0,
        payment_times: payment_times.clone(),
        accrual_fractions: vec![],
        settles_accrual: true,
    };
    let besp_val =
        price_bespoke_cdo_tranche(&bespoke_spec, &index_issuers, &surface, &discount).unwrap();
    assert!(besp_val.protection_leg_npv > 0.0);
    assert!(besp_val.fair_spread > 0.0);
    let mut prev_e = 0.0;
    for &e in &besp_val.expected_tranche_losses {
        assert!(e >= prev_e, "non-monotone coupon ETL: {e} < {prev_e}");
        prev_e = e;
    }
}

#[test]
fn dual2_ift_sensitivities_match_bumped_recalibration_and_swaption_put_call_parity() {
    let ref_date = Date::from_ymd(2025, 1, 15).unwrap();
    let n = 10usize;
    let payment_times = vec![1.0, 3.0, 5.0];
    let method = LossAggregationMethod::MeanPreservingBucketing { buckets: 150 };

    let base_hazards: Vec<f64> = (0..n).map(|i| 0.010 + 0.002 * i as f64).collect();
    let base_recoveries: Vec<f64> = (0..n).map(|i| 0.35 + 0.01 * i as f64).collect();
    let bespoke_hazards: Vec<f64> = (0..n).map(|i| 0.014 + 0.0025 * i as f64).collect();
    let bespoke_recoveries: Vec<f64> = (0..n).map(|i| 0.32 + 0.012 * i as f64).collect();

    let build_issuers_f64 = |hs: &[f64], rs: &[f64]| -> Vec<InhomogeneousIssuerSpec<f64>> {
        hs.iter()
            .zip(rs.iter())
            .map(|(&h, &r)| {
                InhomogeneousIssuerSpec::from_survival_curve(
                    1.0,
                    r,
                    SurvivalProbabilityCurve::new(ref_date, vec![5.0], vec![h]),
                )
            })
            .collect()
    };

    let discount_f64 = sample_discount_curve(ref_date);
    let idx_f64 = build_issuers_f64(&base_hazards, &base_recoveries);

    // Synthesize arbitrage-free market quotes at detachments [0.03, 0.07, 0.15].
    let detachments = [0.03, 0.07, 0.15];
    let target_rhos = [0.14, 0.24, 0.38];
    let mut quotes_f64 = Vec::new();
    let mut prev_p = 0.0;
    let mut prev_a = 0.0;
    let mut prev_k = 0.0;
    for (&k, &rho) in detachments.iter().zip(&target_rhos) {
        let spec = CopulaCdoTrancheSpec {
            side: ProtectionSide::Buyer,
            notional: k,
            attachment: 0.0,
            detachment: k,
            running_spread: 0.01,
            upfront: 0.0,
            payment_times: payment_times.clone(),
            accrual_fractions: vec![],
            settles_accrual: true,
        };
        let v = price_copula_cdo_tranche(
            &spec,
            &idx_f64,
            &FactorCopulaFamily::Gaussian {
                loadings: vec![rho.sqrt()],
            },
            method,
            &discount_f64,
        )
        .unwrap();
        let s = (v.protection_leg_npv - prev_p) / (v.risky_annuity - prev_a);
        quotes_f64.push(BaseTrancheMarketQuote {
            attachment: prev_k,
            detachment: k,
            running_spread: s,
            upfront: 0.0,
        });
        prev_p = v.protection_leg_npv;
        prev_a = v.risky_annuity;
        prev_k = k;
    }

    // Generic evaluator returning (rho_B*(0.07), bespoke_npv) for arbitrary Real T!
    let eval_pipeline = |spread_shift_q1: Dual2<1>,
                         idx_h0_shift: Dual2<1>,
                         besp_r0_shift: Dual2<1>|
     -> (Dual2<1>, Dual2<1>) {
        let disc = sample_discount_curve_ad::<Dual2<1>>(ref_date);
        let idx_iss: Vec<InhomogeneousIssuerSpec<Dual2<1>>> = (0..n)
            .map(|i| {
                let h = if i == 0 {
                    Dual2::from_value(base_hazards[i]) + idx_h0_shift
                } else {
                    Dual2::from_value(base_hazards[i])
                };
                let r = Dual2::from_value(base_recoveries[i]);
                InhomogeneousIssuerSpec::from_survival_curve(
                    Dual2::one(),
                    r,
                    SurvivalProbabilityCurve::new(ref_date, vec![5.0], vec![h]),
                )
            })
            .collect();
        let besp_iss: Vec<InhomogeneousIssuerSpec<Dual2<1>>> = (0..n)
            .map(|i| {
                let h = Dual2::from_value(bespoke_hazards[i]);
                let r = if i == 0 {
                    Dual2::from_value(bespoke_recoveries[i]) + besp_r0_shift
                } else {
                    Dual2::from_value(bespoke_recoveries[i])
                };
                InhomogeneousIssuerSpec::from_survival_curve(
                    Dual2::one(),
                    r,
                    SurvivalProbabilityCurve::new(ref_date, vec![5.0], vec![h]),
                )
            })
            .collect();
        let mut qs: Vec<BaseTrancheMarketQuote<Dual2<1>>> = quotes_f64
            .iter()
            .map(|q| BaseTrancheMarketQuote {
                attachment: q.attachment,
                detachment: q.detachment,
                running_spread: Dual2::from_value(q.running_spread),
                upfront: Dual2::from_value(q.upfront),
            })
            .collect();
        qs[1].running_spread += spread_shift_q1;

        let surf = calibrate_arbitrage_free_etl_surface(
            &qs,
            &idx_iss,
            BaseCorrelationCopulaKind::Gaussian,
            method,
            &disc,
            &payment_times,
            &[],
            true,
        )
        .unwrap();
        let bspec = BespokeCdoTrancheSpec {
            side: ProtectionSide::Buyer,
            notional: Dual2::from_value(1.0),
            attachment: 0.04,
            detachment: 0.09,
            running_spread: Dual2::from_value(0.02),
            upfront: Dual2::zero(),
            el_ratio_exponent_gamma: Dual2::one(),
            payment_times: payment_times.clone(),
            accrual_fractions: vec![],
            settles_accrual: true,
        };
        let bval = price_bespoke_cdo_tranche(&bspec, &besp_iss, &surf, &disc).unwrap();
        (surf.base_correlations[1], bval.npv)
    };

    // 1. Sensitivity wrt quote[1] running spread (1st and 2nd order Dual2 vs bumped recalibration):
    let zero = Dual2::<1>::zero();
    let seed = Dual2::<1>::variable(0.0, 0);
    let (rho_ad, npv_ad) = eval_pipeline(seed, zero, zero);
    let eps_s = 1e-4;
    let (rho_p, npv_p) = eval_pipeline(Dual2::from_value(eps_s), zero, zero);
    let (rho_m, npv_m) = eval_pipeline(Dual2::from_value(-eps_s), zero, zero);
    let (rho_p2, npv_p2) = eval_pipeline(Dual2::from_value(2.0 * eps_s), zero, zero);
    let (rho_m2, npv_m2) = eval_pipeline(Dual2::from_value(-2.0 * eps_s), zero, zero);
    let fd1_rho = (-rho_p2.val + 8.0 * rho_p.val - 8.0 * rho_m.val + rho_m2.val) / (12.0 * eps_s);
    let fd2_rho = (-rho_p2.val + 16.0 * rho_p.val - 30.0 * rho_ad.val + 16.0 * rho_m.val
        - rho_m2.val)
        / (12.0 * eps_s * eps_s);
    let fd1_npv = (-npv_p2.val + 8.0 * npv_p.val - 8.0 * npv_m.val + npv_m2.val) / (12.0 * eps_s);
    let fd2_npv = (-npv_p2.val + 16.0 * npv_p.val - 30.0 * npv_ad.val + 16.0 * npv_m.val
        - npv_m2.val)
        / (12.0 * eps_s * eps_s);
    assert!(
        (rho_ad.d1[0] - fd1_rho).abs() < 1e-7,
        "d(rho)/d(spread): ad={} vs fd={fd1_rho}",
        rho_ad.d1[0]
    );
    assert!(
        (rho_ad.d2[0][0] - fd2_rho).abs() / fd2_rho.abs().max(1.0) < 1e-7,
        "d2(rho)/d(spread)^2: ad={} vs fd={fd2_rho}",
        rho_ad.d2[0][0]
    );
    assert!(
        (npv_ad.d1[0] - fd1_npv).abs() < 1e-7,
        "d(npv)/d(spread): ad={} vs fd={fd1_npv}",
        npv_ad.d1[0]
    );
    assert!(
        (npv_ad.d2[0][0] - fd2_npv).abs() / fd2_npv.abs().max(1.0) < 1e-7,
        "d2(npv)/d(spread)^2: ad={} vs fd={fd2_npv}",
        npv_ad.d2[0][0]
    );

    // 2. Sensitivity wrt index issuer hazard rate h_0 (1st and 2nd order Dual2 vs bumped recalibration):
    let (rho_h, npv_h) = eval_pipeline(zero, seed, zero);
    let eps_h = 1e-4;
    let (rho_hp, npv_hp) = eval_pipeline(zero, Dual2::from_value(eps_h), zero);
    let (rho_hm, npv_hm) = eval_pipeline(zero, Dual2::from_value(-eps_h), zero);
    let (rho_hp2, npv_hp2) = eval_pipeline(zero, Dual2::from_value(2.0 * eps_h), zero);
    let (rho_hm2, npv_hm2) = eval_pipeline(zero, Dual2::from_value(-2.0 * eps_h), zero);
    let fd1_rho_h =
        (-rho_hp2.val + 8.0 * rho_hp.val - 8.0 * rho_hm.val + rho_hm2.val) / (12.0 * eps_h);
    let fd2_rho_h = (-rho_hp2.val + 16.0 * rho_hp.val - 30.0 * rho_h.val + 16.0 * rho_hm.val
        - rho_hm2.val)
        / (12.0 * eps_h * eps_h);
    let fd1_npv_h =
        (-npv_hp2.val + 8.0 * npv_hp.val - 8.0 * npv_hm.val + npv_hm2.val) / (12.0 * eps_h);
    let fd2_npv_h = (-npv_hp2.val + 16.0 * npv_hp.val - 30.0 * npv_h.val + 16.0 * npv_hm.val
        - npv_hm2.val)
        / (12.0 * eps_h * eps_h);
    assert!(
        (rho_h.d1[0] - fd1_rho_h).abs() < 1e-7,
        "d(rho)/d(hazard): ad={} vs fd={fd1_rho_h}",
        rho_h.d1[0]
    );
    assert!(
        (rho_h.d2[0][0] - fd2_rho_h).abs() / fd2_rho_h.abs().max(1.0) < 1e-7,
        "d2(rho)/d(hazard)^2: ad={} vs fd={fd2_rho_h}",
        rho_h.d2[0][0]
    );
    assert!((npv_h.d1[0] - fd1_npv_h).abs() < 1e-7);
    assert!((npv_h.d2[0][0] - fd2_npv_h).abs() / fd2_npv_h.abs().max(1.0) < 1e-7);

    // 3. Sensitivity wrt bespoke issuer recovery rate R_0 (1st and 2nd order Dual2 vs FD):
    let (_, npv_r) = eval_pipeline(zero, zero, seed);
    let eps_r = 1e-4;
    let (_, npv_rp) = eval_pipeline(zero, zero, Dual2::from_value(eps_r));
    let (_, npv_rm) = eval_pipeline(zero, zero, Dual2::from_value(-eps_r));
    let (_, npv_rp2) = eval_pipeline(zero, zero, Dual2::from_value(2.0 * eps_r));
    let (_, npv_rm2) = eval_pipeline(zero, zero, Dual2::from_value(-2.0 * eps_r));
    let fd1_npv_r =
        (-npv_rp2.val + 8.0 * npv_rp.val - 8.0 * npv_rm.val + npv_rm2.val) / (12.0 * eps_r);
    let fd2_npv_r = (-npv_rp2.val + 16.0 * npv_rp.val - 30.0 * npv_r.val + 16.0 * npv_rm.val
        - npv_rm2.val)
        / (12.0 * eps_r * eps_r);
    assert!((npv_r.d1[0] - fd1_npv_r).abs() < 1e-7);
    assert!((npv_r.d2[0][0] - fd2_npv_r).abs() / fd2_npv_r.abs().max(1.0) < 1e-7);

    // 4. Reverse-mode ArenaTape gradient matches Dual2:
    let guard = TapeScope::guard_with_capacity(65_536);
    let s_var = TapeScope::with_active(|t| t.input(quotes_f64[1].running_spread));
    let disc_tv = sample_discount_curve_ad(ref_date);
    let idx_tv: Vec<_> = (0..n)
        .map(|i| {
            InhomogeneousIssuerSpec::from_survival_curve(
                ql_ad::TapeVar::one(),
                ql_ad::TapeVar::from_f64(base_recoveries[i]),
                SurvivalProbabilityCurve::new(
                    ref_date,
                    vec![5.0],
                    vec![ql_ad::TapeVar::from_f64(base_hazards[i])],
                ),
            )
        })
        .collect();
    let mut qs_tv: Vec<_> = quotes_f64
        .iter()
        .map(|q| BaseTrancheMarketQuote {
            attachment: q.attachment,
            detachment: q.detachment,
            running_spread: ql_ad::TapeVar::from_f64(q.running_spread),
            upfront: ql_ad::TapeVar::from_f64(q.upfront),
        })
        .collect();
    qs_tv[1].running_spread = s_var;
    let surf_tv = calibrate_arbitrage_free_etl_surface(
        &qs_tv,
        &idx_tv,
        BaseCorrelationCopulaKind::Gaussian,
        method,
        &disc_tv,
        &payment_times,
        &[],
        true,
    )
    .unwrap();
    let adj = TapeScope::gradient_from(surf_tv.base_correlations[1]);
    let grad_tv = adj.gradient(s_var);
    let _ = guard.stop();
    assert!((grad_tv - rho_ad.d1[0]).abs() < 1e-11);

    // 5. Brigo-Morini (arXiv:0812.4156) Credit Index Swaption exact Put-Call Parity across all 5 copulas!
    let swp_copulas = [
        FactorCopulaFamily::Gaussian {
            loadings: vec![0.45],
        },
        FactorCopulaFamily::StudentT {
            loadings: vec![0.45],
            df_market: 4.5,
        },
        FactorCopulaFamily::DoubleT {
            loadings: vec![0.45],
            df_market: 5.0,
            df_idiosyncratic: 5.0,
        },
        FactorCopulaFamily::Clayton { theta: 0.7 },
        FactorCopulaFamily::MarshallOlkin {
            systemic_intensity: 0.12,
            sector_intensities: vec![0.10, 0.18],
            sector_assignments: (0..n).map(|i| i % 2).collect(),
        },
    ];
    let swp_dates: Vec<f64> = (1..=20).map(|k| 0.25 * k as f64).collect();
    for include_fep in [true, false] {
        for strike in [0.008, 0.015, 0.030] {
            for copula in &swp_copulas {
                let payer_spec = CreditIndexSwaptionSpec {
                    notional: 10_000_000.0,
                    index_coupon: 0.01,
                    strike_spread: strike,
                    option_expiry: 1.0,
                    maturity: 5.0,
                    payment_times: swp_dates.clone(),
                    spread_volatility: 0.55,
                    is_payer: true,
                    include_fep,
                };
                let mut rec_spec = payer_spec.clone();
                rec_spec.is_payer = false;

                let payer =
                    price_credit_index_swaption(&payer_spec, &idx_f64, copula, &discount_f64)
                        .unwrap();
                let receiver =
                    price_credit_index_swaption(&rec_spec, &idx_f64, copula, &discount_f64)
                        .unwrap();
                assert!(payer.npv >= 0.0 && receiver.npv >= 0.0);
                let parity_err =
                    ((payer.npv - receiver.npv) - payer.underlying_forward_swap_npv).abs();
                assert!(
                    parity_err < 1e-8,
                    "credit index swaption put-call parity error (fep={include_fep}, K={strike}): {parity_err}"
                );
            }
        }
    }
}

#[test]
fn isda_top_down_recovery_amortisation_conserves_surviving_pool_and_rolls_back_tape() {
    use ql_ad::TapeVar;
    use ql_credit::{BaseCorrelationTrancheQuote, try_bootstrap_base_correlation_curve};

    let ref_date = Date::from_ymd(2025, 1, 15).unwrap();
    let discount = sample_discount_curve(ref_date);
    let n = 100usize;
    let pd = 0.10;
    let hazard = -(1.0 - pd).ln();
    let issuers: Vec<InhomogeneousIssuerSpec<f64>> = (0..n)
        .map(|_| {
            let curve = SurvivalProbabilityCurve::new(ref_date, vec![1.0], vec![hazard]);
            InhomogeneousIssuerSpec::from_survival_curve(1.0, 0.40, curve)
        })
        .collect();
    let copula = FactorCopulaFamily::Gaussian {
        loadings: vec![0.3; n],
    };
    let method = LossAggregationMethod::MeanPreservingBucketing { buckets: 400 };
    let df1 = discount.discount_factor(1.0);

    // Super-senior [0.30, 1.00] surviving notional = 0.660000 and full partition sums to 0.900000.
    let partition_1 = [
        (0.00, 0.03),
        (0.03, 0.07),
        (0.07, 0.15),
        (0.15, 0.30),
        (0.30, 1.00),
    ];
    let mut total_surviving = 0.0;
    for &(a, d) in &partition_1 {
        let spec = CopulaCdoTrancheSpec {
            side: ProtectionSide::Buyer,
            notional: d - a,
            attachment: a,
            detachment: d,
            running_spread: 0.01,
            upfront: 0.0,
            payment_times: vec![1.0],
            accrual_fractions: vec![1.0],
            settles_accrual: false,
        };
        let v = price_copula_cdo_tranche(&spec, &issuers, &copula, method, &discount).unwrap();
        let surv = v.risky_annuity / df1;
        if (a - 0.30).abs() < 1e-12 && (d - 1.00).abs() < 1e-12 {
            assert!((surv - 0.66).abs() < 1e-5, "super-senior surv={surv}");
        }
        total_surviving += surv;
    }
    assert!(
        (total_surviving - 0.90).abs() < 1e-5,
        "partition 1 surviving sum={total_surviving} != 0.90"
    );

    // High-recovery senior mezzanine [0.50, 0.80] + [0.80, 1.00] (m_max = 0.40 > 1 - D = 0.20)
    // exercises the general 1D recovery convolution branch and preserves exact conservation.
    let mut total_surviving_2 = 0.0;
    for (a, d) in [(0.0, 0.50), (0.50, 0.80), (0.80, 1.00)] {
        let spec = CopulaCdoTrancheSpec {
            side: ProtectionSide::Buyer,
            notional: d - a,
            attachment: a,
            detachment: d,
            running_spread: 0.01,
            upfront: 0.0,
            payment_times: vec![1.0],
            accrual_fractions: vec![1.0],
            settles_accrual: false,
        };
        let v = price_copula_cdo_tranche(&spec, &issuers, &copula, method, &discount).unwrap();
        total_surviving_2 += v.risky_annuity / df1;
    }
    assert!(
        (total_surviving_2 - 0.90).abs() < 1e-5,
        "partition 2 surviving sum={total_surviving_2} != 0.90"
    );

    // ArenaTape rollback on step-2 error in price_copula_cdo_tranche & try_bootstrap_base_correlation_curve.
    let guard = TapeScope::guard();
    let w_tv = TapeScope::with_active(|t| t.input(1.0));
    let before = TapeScope::with_active(|t| t.len());
    let disc_tv = sample_discount_curve_ad::<TapeVar>(ref_date);
    let bad_issuers: Vec<InhomogeneousIssuerSpec<TapeVar>> = (0..5)
        .map(|_| {
            InhomogeneousIssuerSpec::from_horizon_probs(
                w_tv,
                TapeVar::from_f64(0.4),
                vec![TapeVar::from_f64(0.05), TapeVar::from_f64(1.0)],
            )
        })
        .collect();
    let copula_tv = FactorCopulaFamily::Gaussian {
        loadings: vec![TapeVar::from_f64(0.3); 5],
    };
    let spec_tv = CopulaCdoTrancheSpec {
        side: ProtectionSide::Buyer,
        notional: TapeVar::from_f64(1.0),
        attachment: 0.0,
        detachment: 0.10,
        running_spread: TapeVar::from_f64(0.01),
        upfront: TapeVar::from_f64(0.0),
        payment_times: vec![1.0, 2.0],
        accrual_fractions: vec![1.0, 1.0],
        settles_accrual: false,
    };
    assert!(
        price_copula_cdo_tranche(
            &spec_tv,
            &bad_issuers,
            &copula_tv,
            LossAggregationMethod::MeanPreservingBucketing { buckets: 50 },
            &disc_tv,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let h_tv = TapeScope::with_active(|t| t.input(0.02));
    let before2 = TapeScope::with_active(|t| t.len());
    let bad_quotes = vec![
        BaseCorrelationTrancheQuote {
            attachment: 0.0,
            detachment: 0.03,
            upfront: TapeVar::from_f64(0.0),
            running_spread: TapeVar::from_f64(0.05),
        },
        BaseCorrelationTrancheQuote {
            attachment: 0.03,
            detachment: 0.07,
            upfront: TapeVar::from_f64(10.0),
            running_spread: TapeVar::from_f64(0.01),
        },
    ];
    assert!(
        try_bootstrap_base_correlation_curve(
            &bad_quotes,
            h_tv,
            TapeVar::from_f64(0.4),
            TapeVar::from_f64(0.03),
            &[1.0, 2.0, 3.0],
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before2);
    let _ = guard.stop();
}

#[test]
fn bespoke_cdo_top_down_recovery_conservation_and_tape_rollback() {
    use ql_ad::{Dual, Real, TapeScope, TapeVar};
    use ql_credit::{
        CreditDefaultSwap, CreditError, IsdaCdsEngine, JarrowLandoTurnbullRatingMigrationSpec,
        try_evaluate_jlt_rating_migration_and_crcva,
    };

    let ref_date = Date::from_ymd(2025, 1, 15).unwrap();
    let discount = sample_discount_curve(ref_date);
    let n = 50usize;
    let pd = 0.10;
    let hazard = -(1.0 - pd).ln();
    let rho = 0.30;
    let method = LossAggregationMethod::MeanPreservingBucketing { buckets: 400 };
    let df1 = discount.discount_factor(1.0);

    for (rec, quote_bounds, partition) in [
        (
            0.40_f64,
            &[
                (0.0, 0.03),
                (0.03, 0.07),
                (0.07, 0.15),
                (0.15, 0.30),
                (0.30, 0.60),
            ][..],
            &[
                (0.00, 0.03),
                (0.03, 0.07),
                (0.07, 0.15),
                (0.15, 0.30),
                (0.30, 0.60),
                (0.60, 0.80),
                (0.80, 1.00),
            ][..],
        ),
        (
            0.85_f64,
            &[(0.0, 0.015), (0.015, 0.03), (0.03, 0.07), (0.07, 0.15)][..],
            &[
                (0.00, 0.03),
                (0.03, 0.07),
                (0.07, 0.15),
                (0.15, 0.50),
                (0.50, 0.83),
                (0.83, 1.00),
            ][..],
        ),
    ] {
        let issuers: Vec<InhomogeneousIssuerSpec<f64>> = (0..n)
            .map(|_| {
                let curve = SurvivalProbabilityCurve::new(ref_date, vec![1.0], vec![hazard]);
                InhomogeneousIssuerSpec::from_survival_curve(1.0, rec, curve)
            })
            .collect();
        let copula = FactorCopulaFamily::Gaussian {
            loadings: vec![rho.sqrt(); n],
        };
        let quotes: Vec<BaseTrancheMarketQuote<f64>> = quote_bounds
            .iter()
            .map(|&(a, d)| {
                let spec = CopulaCdoTrancheSpec {
                    side: ProtectionSide::Buyer,
                    notional: d - a,
                    attachment: a,
                    detachment: d,
                    running_spread: 0.01,
                    upfront: 0.0,
                    payment_times: vec![1.0],
                    accrual_fractions: vec![1.0],
                    settles_accrual: false,
                };
                let val =
                    price_copula_cdo_tranche(&spec, &issuers, &copula, method, &discount).unwrap();
                BaseTrancheMarketQuote {
                    attachment: a,
                    detachment: d,
                    running_spread: 0.01,
                    upfront: val.fair_upfront,
                }
            })
            .collect();
        let surface = calibrate_arbitrage_free_etl_surface(
            &quotes,
            &issuers,
            BaseCorrelationCopulaKind::Gaussian,
            method,
            &discount,
            &[1.0],
            &[1.0],
            false,
        )
        .unwrap();

        let mut total_surviving = 0.0;
        for &(a, d) in partition {
            let besp_spec = BespokeCdoTrancheSpec {
                side: ProtectionSide::Buyer,
                notional: d - a,
                attachment: a,
                detachment: d,
                running_spread: 0.01,
                upfront: 0.0,
                el_ratio_exponent_gamma: 1.0,
                payment_times: vec![1.0],
                accrual_fractions: vec![1.0],
                settles_accrual: false,
            };
            let besp_val =
                price_bespoke_cdo_tranche(&besp_spec, &issuers, &surface, &discount).unwrap();
            let surv = besp_val.risky_annuity / df1;
            total_surviving += surv;

            let cop_spec = CopulaCdoTrancheSpec {
                side: ProtectionSide::Buyer,
                notional: d - a,
                attachment: a,
                detachment: d,
                running_spread: 0.01,
                upfront: 0.0,
                payment_times: vec![1.0],
                accrual_fractions: vec![1.0],
                settles_accrual: false,
            };
            let cop_val =
                price_copula_cdo_tranche(&cop_spec, &issuers, &copula, method, &discount).unwrap();
            assert!(
                (besp_val.protection_leg_npv - cop_val.protection_leg_npv).abs() < 1e-4,
                "R={rec} [{a}, {d}] prot mismatch: bespoke={} copula={}",
                besp_val.protection_leg_npv,
                cop_val.protection_leg_npv
            );
            assert!(
                (besp_val.risky_annuity - cop_val.risky_annuity).abs() < 2e-3,
                "R={rec} [{a}, {d}] annuity mismatch: bespoke={} copula={}",
                besp_val.risky_annuity,
                cop_val.risky_annuity
            );
        }
        assert!(
            (total_surviving - (1.0 - pd)).abs() < 1e-12,
            "R={rec}: bespoke partition surviving sum={total_surviving} != {}",
            1.0 - pd
        );
    }

    let small_method = LossAggregationMethod::MeanPreservingBucketing { buckets: 40 };
    let small_issuers_f64: Vec<InhomogeneousIssuerSpec<f64>> = (0..5)
        .map(|_| {
            InhomogeneousIssuerSpec::from_survival_curve(
                1.0,
                0.40,
                SurvivalProbabilityCurve::new(ref_date, vec![1.0, 2.0], vec![0.05, 0.05]),
            )
        })
        .collect();
    let small_q0_val = price_copula_cdo_tranche(
        &CopulaCdoTrancheSpec {
            side: ProtectionSide::Buyer,
            notional: 0.25,
            attachment: 0.0,
            detachment: 0.25,
            running_spread: 0.01,
            upfront: 0.0,
            payment_times: vec![1.0],
            accrual_fractions: vec![1.0],
            settles_accrual: false,
        },
        &small_issuers_f64,
        &FactorCopulaFamily::Gaussian {
            loadings: vec![0.30_f64.sqrt(); 5],
        },
        small_method,
        &discount,
    )
    .unwrap();

    // TapeScope rollback on error across bespoke CDO, base/compound calibration,
    // index swaption, JLT migration, and ISDA CDS pricing.
    let guard = TapeScope::guard_with_capacity(65_536);
    let disc_tv = sample_discount_curve_ad::<TapeVar>(ref_date);
    let (h_tv, r_tv) = TapeScope::with_active(|t| (t.input(0.05), t.input(0.40)));
    let small_issuers_tv: Vec<InhomogeneousIssuerSpec<TapeVar>> = (0..5)
        .map(|_| {
            InhomogeneousIssuerSpec::from_survival_curve(
                TapeVar::one(),
                r_tv,
                SurvivalProbabilityCurve::new(ref_date, vec![1.0, 2.0], vec![h_tv, h_tv]),
            )
        })
        .collect();
    let valid_quote_tv = BaseTrancheMarketQuote {
        attachment: 0.0,
        detachment: 0.25,
        running_spread: TapeVar::from_f64(0.01),
        upfront: TapeVar::from_f64(small_q0_val.fair_upfront),
    };
    let surf_tv = calibrate_arbitrage_free_etl_surface(
        &[valid_quote_tv],
        &small_issuers_tv,
        BaseCorrelationCopulaKind::Gaussian,
        small_method,
        &disc_tv,
        &[1.0],
        &[1.0],
        false,
    )
    .unwrap();

    // 1. price_bespoke_cdo_tranche rolls back after step-1 nodes when step-2 default prob is invalid.
    let before = TapeScope::with_active(|t| t.len());
    let bad_besp_issuers: Vec<InhomogeneousIssuerSpec<TapeVar>> = (0..5)
        .map(|_| {
            InhomogeneousIssuerSpec::from_horizon_probs(
                TapeVar::one(),
                r_tv,
                vec![TapeVar::from_f64(0.05), TapeVar::from_f64(1.5)],
            )
        })
        .collect();
    let besp_err_spec = BespokeCdoTrancheSpec {
        side: ProtectionSide::Buyer,
        notional: TapeVar::one(),
        attachment: 0.0,
        detachment: 0.10,
        running_spread: TapeVar::from_f64(0.01),
        upfront: TapeVar::zero(),
        el_ratio_exponent_gamma: TapeVar::one(),
        payment_times: vec![1.0, 2.0],
        accrual_fractions: vec![1.0, 1.0],
        settles_accrual: false,
    };
    assert!(
        price_bespoke_cdo_tranche(&besp_err_spec, &bad_besp_issuers, &surf_tv, &disc_tv).is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 2. calibrate_arbitrage_free_etl_surface rolls back when pillar 2 fails after pillar 1 succeeds.
    let before = TapeScope::with_active(|t| t.len());
    let bad_etl_quotes = [
        valid_quote_tv,
        BaseTrancheMarketQuote {
            attachment: 0.25,
            detachment: 0.50,
            running_spread: TapeVar::from_f64(0.01),
            upfront: TapeVar::from_f64(5.0),
        },
    ];
    assert!(
        calibrate_arbitrage_free_etl_surface(
            &bad_etl_quotes,
            &small_issuers_tv,
            BaseCorrelationCopulaKind::Gaussian,
            LossAggregationMethod::MeanPreservingBucketing { buckets: 40 },
            &disc_tv,
            &[1.0],
            &[1.0],
            false,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 3. calibrate_compound_correlation rolls back on unachievable quote.
    let before = TapeScope::with_active(|t| t.len());
    let bad_compound_quote = BaseTrancheMarketQuote {
        attachment: 0.03,
        detachment: 0.10,
        running_spread: TapeVar::from_f64(0.01),
        upfront: TapeVar::from_f64(5.0),
    };
    assert!(
        calibrate_compound_correlation(
            &bad_compound_quote,
            &small_issuers_tv,
            BaseCorrelationCopulaKind::Gaussian,
            LossAggregationMethod::MeanPreservingBucketing { buckets: 40 },
            &disc_tv,
            &[1.0],
            &[1.0],
            false,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 4. price_credit_index_swaption rolls back when copula validation fails after curve loop.
    let before = TapeScope::with_active(|t| t.len());
    let swp_spec_tv = CreditIndexSwaptionSpec {
        notional: TapeVar::from_f64(1_000_000.0),
        index_coupon: TapeVar::from_f64(0.01),
        strike_spread: TapeVar::from_f64(0.015),
        option_expiry: 0.5,
        maturity: 2.0,
        payment_times: vec![1.0, 2.0],
        spread_volatility: TapeVar::from_f64(0.40),
        is_payer: true,
        include_fep: true,
    };
    let bad_copula_tv = FactorCopulaFamily::Clayton {
        theta: TapeVar::from_f64(-1.0),
    };
    assert!(
        price_credit_index_swaption(&swp_spec_tv, &small_issuers_tv, &bad_copula_tv, &disc_tv)
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 5. try_evaluate_jlt_rating_migration_and_crcva rolls back on non-finite valuation overflow.
    let rate_overflow_tv = TapeScope::with_active(|t| t.input(-1000.0));
    let before = TapeScope::with_active(|t| t.len());
    let jlt_spec = JarrowLandoTurnbullRatingMigrationSpec {
        initial_rating_index: 0,
        physical_generator_4x4: [
            [
                TapeVar::from_f64(-0.05),
                TapeVar::from_f64(0.04),
                TapeVar::from_f64(0.008),
                TapeVar::from_f64(0.002),
            ],
            [
                TapeVar::from_f64(0.01),
                TapeVar::from_f64(-0.08),
                TapeVar::from_f64(0.06),
                TapeVar::from_f64(0.01),
            ],
            [
                TapeVar::zero(),
                TapeVar::from_f64(0.02),
                TapeVar::from_f64(-0.07),
                TapeVar::from_f64(0.05),
            ],
            [TapeVar::zero(); 4],
        ],
        risk_premium_multipliers: [TapeVar::one(); 3],
        recovery_rate: r_tv,
        risk_free_rate: rate_overflow_tv,
        maturity: TapeVar::from_f64(2.0),
        base_coupon_rate: TapeVar::from_f64(0.05),
        hy_downgrade_stepup_spread: TapeVar::from_f64(0.01),
        counterparty_epe_notional: TapeVar::from_f64(100.0),
    };
    assert!(try_evaluate_jlt_rating_migration_and_crcva(&jlt_spec).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 6. IsdaCdsEngine::try_price rolls back on ZeroRiskyAnnuity and rejects non-finite AD annuity lanes.
    let before = TapeScope::with_active(|t| t.len());
    let zero_ann_cds = CreditDefaultSwap {
        side: ProtectionSide::Buyer,
        notional: 100.0,
        running_spread: 0.01,
        recovery_rate: 0.40,
        payment_times: vec![1.0, 2.0],
        accrual_fractions: vec![0.0, 0.0],
    };
    let surv_tv = SurvivalProbabilityCurve::new(ref_date, vec![1.0, 2.0], vec![h_tv, h_tv]);
    assert_eq!(
        IsdaCdsEngine::try_price(&zero_ann_cds, &disc_tv, &surv_tv),
        Err(CreditError::ZeroRiskyAnnuity)
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let _ = guard.stop();

    let disc_d = sample_discount_curve_ad::<Dual<1>>(ref_date);
    let huge_tan_h = Dual::<1> {
        val: 0.02,
        d: [3e307],
    };
    let surv_d = SurvivalProbabilityCurve::new(ref_date, vec![1.0], vec![huge_tan_h]);
    let cds_d = CreditDefaultSwap {
        side: ProtectionSide::Buyer,
        notional: 100.0,
        running_spread: 0.01,
        recovery_rate: 0.40,
        payment_times: vec![1.0],
        accrual_fractions: vec![100.0],
    };
    assert_eq!(
        IsdaCdsEngine::try_price(&cds_d, &disc_d, &surv_d),
        Err(CreditError::ZeroRiskyAnnuity)
    );
}

#[test]
fn monotone_concave_hermite_spline_tape_rollback_on_arbitrage_violation() {
    use ql_ad::TapeVar;

    let guard = TapeScope::guard_with_capacity(4_096);
    let y0 = TapeScope::with_active(|t| t.input(0.0));
    let y1 = TapeScope::with_active(|t| t.input(0.025));
    let y2_slope_gt_1 = TapeScope::with_active(|t| t.input(0.05));
    let y2_neg_slope = TapeScope::with_active(|t| t.input(0.01));
    let y2_convex = TapeScope::with_active(|t| t.input(0.04));
    let y3_convex = TapeScope::with_active(|t| t.input(0.095));
    let sentinel = y1 * y1 + y2_convex * 3.0;

    let before_len = TapeScope::with_active(|t| t.len());
    let before_ops = TapeScope::with_active(|t| t.ops.len());
    assert!(before_ops > 0);

    // 1. Initial secant slope > 1.0 -> BaseCorrelationArbitrageViolation, zero tape leak.
    let err1 = MonotoneConcaveHermiteSpline::try_new(vec![0.0, 0.03], vec![y0, y2_slope_gt_1]);
    assert!(matches!(
        err1,
        Err(BespokeCopulaError::BaseCorrelationArbitrageViolation { .. })
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before_len);
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), before_ops);

    // 2. Negative secant slope < 0.0 -> BaseCorrelationArbitrageViolation, zero tape leak.
    let err2 =
        MonotoneConcaveHermiteSpline::try_new(vec![0.0, 0.03, 0.07], vec![y0, y1, y2_neg_slope]);
    assert!(matches!(
        err2,
        Err(BespokeCopulaError::BaseCorrelationArbitrageViolation { .. })
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before_len);
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), before_ops);

    // 3. Convex kink s_{i+1} > s_i -> BaseCorrelationArbitrageViolation, zero tape leak.
    let err3 = MonotoneConcaveHermiteSpline::try_new(
        vec![0.0, 0.03, 0.07, 0.15],
        vec![y0, y1, y2_convex, y3_convex],
    );
    assert!(matches!(
        err3,
        Err(BespokeCopulaError::BaseCorrelationArbitrageViolation { .. })
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before_len);
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), before_ops);

    // Verify sentinel gradient on the active tape is completely uncorrupted after all rollbacks.
    let adj = TapeScope::gradient_from(sentinel);
    assert!((adj.gradient(y1) - 2.0 * 0.025).abs() < 1e-14);
    assert!((adj.gradient(y2_convex) - 3.0).abs() < 1e-14);
    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }

    // Valid TapeVar construction still succeeds and differentiates smoothly.
    let guard2 = TapeScope::guard_with_capacity(4_096);
    let vy0 = TapeVar::zero();
    let vy1 = TapeScope::with_active(|t| t.input(0.024));
    let vy2 = TapeScope::with_active(|t| t.input(0.044));
    let vy3 = TapeScope::with_active(|t| t.input(0.060));
    let sp = MonotoneConcaveHermiteSpline::try_new(
        vec![0.0, 0.03, 0.07, 0.15],
        vec![vy0, vy1, vy2, vy3],
    )
    .unwrap();
    let val = sp.eval(TapeVar::from_f64(0.05));
    let g2 = TapeScope::gradient_from(val);
    assert!(g2.gradient(vy1).is_finite() && g2.gradient(vy2).is_finite());
    if let Some(mut tape) = guard2.stop() {
        tape.clear();
    }
}

#[test]
fn hull_white_2state_bucketing_counterexample_fft_grid_sizing_ad_and_rollback() {
    use ql_ad::{Dual, TapeVar};

    // 1. Exact counterexample: losses=[1,1,1], cond_probs=[1,1,1], buckets=2.
    // Linear endpoint splitting produced negative probability -2/27 and senior ETL > 100%.
    let losses = [1.0_f64, 1.0, 1.0];
    let det_probs = [1.0_f64, 1.0, 1.0];
    let (levels, probs) = hull_white_mean_preserving_bucketing(&losses, &det_probs, 2).unwrap();
    assert_eq!(levels.len(), 3);
    assert_eq!(probs.len(), 3);
    for &p in &probs {
        assert!((0.0..=1.0).contains(&p), "probability out of [0, 1]: {p}");
    }
    let mass_sum: f64 = probs.iter().sum();
    let mean_loss: f64 = levels.iter().zip(&probs).map(|(a, p)| a * p).sum();
    assert!((mass_sum - 1.0).abs() < 1e-15);
    assert!((mean_loss - 3.0).abs() < 1e-15);
    let senior_etl: f64 = levels
        .iter()
        .zip(&probs)
        .map(|(&a, &p)| p * (a - 1.5).clamp(0.0, 1.5))
        .sum();
    assert!(senior_etl <= 1.5 + 1e-15 && (senior_etl - 1.5).abs() < 1e-14);

    // Partial probabilities with buckets = 1, 2, 3 match exact Binomial moments and stay in [0, 1].
    for buckets in [1usize, 2, 3] {
        for cond_probs in [[0.5, 0.5, 0.5], [0.8, 0.9, 0.7]] {
            let (lvls, ms) =
                hull_white_mean_preserving_bucketing(&losses, &cond_probs, buckets).unwrap();
            assert!(ms.iter().all(|&p| (0.0..=1.0).contains(&p)));
            let sum_m: f64 = ms.iter().sum();
            let mean: f64 = lvls.iter().zip(&ms).map(|(a, p)| a * p).sum();
            let exact: f64 = losses.iter().zip(&cond_probs).map(|(l, p)| l * p).sum();
            assert!((sum_m - 1.0).abs() < 1e-14);
            assert!((mean - exact).abs() < 1e-14);
            let senior: f64 = lvls
                .iter()
                .zip(&ms)
                .map(|(&a, &p)| p * (a - 1.5).clamp(0.0, 1.5))
                .sum();
            assert!((0.0..=1.5 + 1e-14).contains(&senior));
        }
    }

    // 2. Laurent-Gregory FFT grid sizing on 125-name and 250-name portfolios even at low grid_power.
    for n in [125usize, 250usize] {
        let port_losses: Vec<f64> = (0..n)
            .map(|i| (0.5 + ((i * 29 + 7) % n) as f64 / n as f64) * 0.6 / n as f64)
            .collect();
        let port_probs: Vec<f64> = (0..n)
            .map(|i| 0.03 + 0.12 * ((i * 17 + 3) % n) as f64 / n as f64)
            .collect();
        let exact_el: f64 = port_losses
            .iter()
            .zip(&port_probs)
            .map(|(l, p)| l * p)
            .sum();
        let l_max: f64 = port_losses.iter().sum();

        let (fft_lvls, fft_ms) = laurent_gregory_lattice_fft(&port_losses, &port_probs, 4).unwrap();
        let min_k = (2 * n + 2).next_power_of_two();
        assert!(fft_lvls.len() >= min_k);
        let resolving_bins = fft_lvls.len() - 1 - n;
        assert!(resolving_bins * 2 >= fft_lvls.len());
        let fft_mass: f64 = fft_ms.iter().sum();
        let fft_mean: f64 = fft_lvls.iter().zip(&fft_ms).map(|(a, p)| a * p).sum();
        assert!((fft_mass - 1.0).abs() < 1e-13);
        assert!((fft_mean - exact_el).abs() < 1e-13);

        let (fft_fine_lvls, fft_fine_ms) =
            laurent_gregory_lattice_fft(&port_losses, &port_probs, 11).unwrap();
        let (hw_lvls, hw_ms) =
            hull_white_mean_preserving_bucketing(&port_losses, &port_probs, 500).unwrap();
        assert!(hw_ms.iter().all(|&p| (0.0..=1.0).contains(&p)));
        for (a_frac, d_frac) in [(0.0, 0.1), (0.1, 0.3), (0.3, 1.0)] {
            let a = a_frac * l_max;
            let d = d_frac * l_max;
            let etl_fft_min: f64 = fft_lvls
                .iter()
                .zip(&fft_ms)
                .map(|(&l, &p)| p * (l - a).clamp(0.0, d - a))
                .sum();
            let etl_fft_fine: f64 = fft_fine_lvls
                .iter()
                .zip(&fft_fine_ms)
                .map(|(&l, &p)| p * (l - a).clamp(0.0, d - a))
                .sum();
            let etl_hw: f64 = hw_lvls
                .iter()
                .zip(&hw_ms)
                .map(|(&l, &p)| p * (l - a).clamp(0.0, d - a))
                .sum();
            assert!(
                (etl_fft_min - etl_hw).abs() < 1.5e-3 * l_max,
                "n={n} min-grid [{a_frac},{d_frac}] mismatch: fft={etl_fft_min}, hw={etl_hw}"
            );
            assert!(
                (etl_fft_fine - etl_hw).abs() < 1e-4 * l_max,
                "n={n} fine-grid [{a_frac},{d_frac}] mismatch: fft={etl_fft_fine}, hw={etl_hw}"
            );
        }
    }

    // 3. Dual and TapeVar AD parity vs central finite differences for both engines.
    let base_losses = [0.11_f64, 0.17, 0.23, 0.19, 0.30];
    let base_probs = [0.12_f64, 0.25, 0.18, 0.31, 0.09];
    let att = 0.15_f64;
    let det = 0.55_f64;
    let eval_etl = |lvls: &[f64], ms: &[f64]| -> f64 {
        lvls.iter()
            .zip(ms)
            .map(|(&l, &p)| p * (l - att).clamp(0.0, det - att))
            .sum()
    };

    // Dual check on p_1 and ell_2
    let mut l_d: Vec<Dual<2>> = base_losses.iter().copied().map(Dual::from_value).collect();
    let mut p_d: Vec<Dual<2>> = base_probs.iter().copied().map(Dual::from_value).collect();
    p_d[1] = Dual::variable(base_probs[1], 0);
    l_d[2] = Dual::variable(base_losses[2], 1);

    let (hw_l_d, hw_m_d) = hull_white_mean_preserving_bucketing(&l_d, &p_d, 60).unwrap();
    let hw_etl_d = hw_l_d
        .iter()
        .zip(&hw_m_d)
        .fold(Dual::zero(), |acc, (&l, &p)| {
            acc + p
                * (l - Dual::from_value(att))
                    .max_val(Dual::zero())
                    .min_val(Dual::from_value(det - att))
        });
    let (fft_l_d, fft_m_d) = laurent_gregory_lattice_fft(&l_d, &p_d, 8).unwrap();
    let fft_etl_d = fft_l_d
        .iter()
        .zip(&fft_m_d)
        .fold(Dual::zero(), |acc, (&l, &p)| {
            acc + p
                * (l - Dual::from_value(att))
                    .max_val(Dual::zero())
                    .min_val(Dual::from_value(det - att))
        });

    let eps = 1e-7;
    let mut p_up = base_probs;
    let mut p_dn = base_probs;
    p_up[1] += eps;
    p_dn[1] -= eps;
    let hw_dp_fd = {
        let (lu, mu) = hull_white_mean_preserving_bucketing(&base_losses, &p_up, 60).unwrap();
        let (ld, md) = hull_white_mean_preserving_bucketing(&base_losses, &p_dn, 60).unwrap();
        (eval_etl(&lu, &mu) - eval_etl(&ld, &md)) / (2.0 * eps)
    };
    let fft_dp_fd = {
        let (lu, mu) = laurent_gregory_lattice_fft(&base_losses, &p_up, 8).unwrap();
        let (ld, md) = laurent_gregory_lattice_fft(&base_losses, &p_dn, 8).unwrap();
        (eval_etl(&lu, &mu) - eval_etl(&ld, &md)) / (2.0 * eps)
    };
    let mut l_up = base_losses;
    let mut l_dn = base_losses;
    l_up[2] += eps;
    l_dn[2] -= eps;
    let hw_dl_fd = {
        let (lu, mu) = hull_white_mean_preserving_bucketing(&l_up, &base_probs, 60).unwrap();
        let (ld, md) = hull_white_mean_preserving_bucketing(&l_dn, &base_probs, 60).unwrap();
        (eval_etl(&lu, &mu) - eval_etl(&ld, &md)) / (2.0 * eps)
    };
    let fft_dl_fd = {
        let (lu, mu) = laurent_gregory_lattice_fft(&l_up, &base_probs, 8).unwrap();
        let (ld, md) = laurent_gregory_lattice_fft(&l_dn, &base_probs, 8).unwrap();
        (eval_etl(&lu, &mu) - eval_etl(&ld, &md)) / (2.0 * eps)
    };
    assert!((hw_etl_d.d[0] - hw_dp_fd).abs() < 1e-7);
    assert!((hw_etl_d.d[1] - hw_dl_fd).abs() < 1e-7);
    assert!((fft_etl_d.d[0] - fft_dp_fd).abs() < 1e-7);
    assert!((fft_etl_d.d[1] - fft_dl_fd).abs() < 1e-7);

    // TapeVar reverse-mode parity + rollback on invalid inputs.
    let guard = TapeScope::guard_with_capacity(65_536);
    let l_tv: Vec<TapeVar> = base_losses
        .iter()
        .map(|&x| TapeScope::with_active(|t| t.input(x)))
        .collect();
    let p_tv: Vec<TapeVar> = base_probs
        .iter()
        .map(|&x| TapeScope::with_active(|t| t.input(x)))
        .collect();
    let (hw_l_tv, hw_m_tv) = hull_white_mean_preserving_bucketing(&l_tv, &p_tv, 60).unwrap();
    let hw_etl_tv = hw_l_tv
        .iter()
        .zip(&hw_m_tv)
        .fold(TapeVar::zero(), |acc, (&l, &p)| {
            acc + p
                * (l - TapeVar::from_f64(att))
                    .max_val(TapeVar::zero())
                    .min_val(TapeVar::from_f64(det - att))
        });
    let g_hw = TapeScope::gradient_from(hw_etl_tv);
    assert!((g_hw.gradient(p_tv[1]) - hw_etl_d.d[0]).abs() < 1e-12);
    assert!((g_hw.gradient(l_tv[2]) - hw_etl_d.d[1]).abs() < 1e-12);

    let (fft_l_tv, fft_m_tv) = laurent_gregory_lattice_fft(&l_tv, &p_tv, 8).unwrap();
    let fft_etl_tv = fft_l_tv
        .iter()
        .zip(&fft_m_tv)
        .fold(TapeVar::zero(), |acc, (&l, &p)| {
            acc + p
                * (l - TapeVar::from_f64(att))
                    .max_val(TapeVar::zero())
                    .min_val(TapeVar::from_f64(det - att))
        });
    let g_fft = TapeScope::gradient_from(fft_etl_tv);
    assert!((g_fft.gradient(p_tv[1]) - fft_etl_d.d[0]).abs() < 1e-12);
    assert!((g_fft.gradient(l_tv[2]) - fft_etl_d.d[1]).abs() < 1e-12);

    // Invalid inputs must reject AND roll back the active tape cleanly.
    let before = TapeScope::with_active(|t| t.len());
    let neg_l = [l_tv[0], TapeVar::from_f64(-0.1)];
    let ok_p = [p_tv[0], p_tv[1]];
    let bad_p_hi = [p_tv[0], TapeVar::from_f64(1.1)];
    let bad_p_lo = [p_tv[0], TapeVar::from_f64(-0.01)];
    let nan_l = [l_tv[0], TapeVar::from_f64(f64::NAN)];
    assert!(hull_white_mean_preserving_bucketing(&neg_l, &ok_p, 8).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    assert!(hull_white_mean_preserving_bucketing(&l_tv[..2], &bad_p_hi, 8).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    assert!(hull_white_mean_preserving_bucketing(&l_tv[..2], &bad_p_lo, 8).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    assert!(hull_white_mean_preserving_bucketing(&nan_l, &ok_p, 8).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    assert!(laurent_gregory_lattice_fft(&neg_l, &ok_p, 6).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    assert!(laurent_gregory_lattice_fft(&l_tv[..2], &bad_p_hi, 6).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    assert!(laurent_gregory_lattice_fft(&nan_l, &ok_p, 6).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    // Non-finite Dual derivative lane is rejected too.
    let bad_dual_p = [
        Dual::<1> {
            val: 0.2,
            d: [f64::NAN],
        },
        Dual::from_value(0.3),
    ];
    let ok_dual_l = [Dual::from_value(0.5), Dual::from_value(0.5)];
    assert!(hull_white_mean_preserving_bucketing(&ok_dual_l, &bad_dual_p, 8).is_err());
    assert!(laurent_gregory_lattice_fft(&ok_dual_l, &bad_dual_p, 6).is_err());
    let _ = guard.stop();
}
