use ql_ad::{Dual2, Real, TapeScope, TapeVar};
use ql_credit::*;

fn close(x: f64, expected: f64) {
    let tol = expected.abs() * 2e-13;
    assert!((x - expected).abs() <= tol, "{x:e} vs {expected:e}");
}

fn fixed<T: Real>(
    switch: T,
    kill: T,
    recovery: T,
    t: T,
) -> JarrowLandoTurnbullRatingMigrationSpec<T> {
    let z = T::zero();
    JarrowLandoTurnbullRatingMigrationSpec {
        initial_rating_index: 0,
        physical_generator_4x4: [
            [-switch - kill, switch, z, kill],
            [switch, -switch * 2. - kill, switch, kill],
            [z, switch, -switch - kill, kill],
            [z; 4],
        ],
        risk_premium_multipliers: [T::one(); 3],
        recovery_rate: recovery,
        risk_free_rate: z,
        maturity: t,
        base_coupon_rate: z,
        hy_downgrade_stepup_spread: z,
        counterparty_epe_notional: T::one(),
    }
}

fn variable<T: Real>(s: JarrowLandoTurnbullRatingMigrationSpec<T>) -> JltRatingMigrationSpec<T> {
    JltRatingMigrationSpec {
        generator_matrix: s.physical_generator_4x4.map(Vec::from).to_vec(),
        risk_premium_multipliers: vec![T::one(); 4],
        initial_rating_index: s.initial_rating_index,
        horizon_years: s.maturity.val(),
        payment_times: vec![s.maturity.val()],
        base_coupon_rate: s.base_coupon_rate,
        downgrade_step_up_spreads: vec![
            T::zero(),
            T::zero(),
            s.hy_downgrade_stepup_spread,
            T::zero(),
        ],
        recovery_rate: s.recovery_rate,
        risk_free_rate: s.risk_free_rate,
    }
}

#[test]
fn immediate_redemption_and_short_stubs_use_their_actual_times() {
    for t in [0., 1e-10, 1e-8, 1e-6] {
        let mut s = variable(fixed(0., 0.2, 0.4, t));
        s.base_coupon_rate = 0.075;
        let x = evaluate_jlt_rating_migration_credit(&s);
        let pd = -(-0.2_f64 * t).exp_m1();
        close(x.default_probability, pd);
        close(x.transition_probabilities[3], pd);
        close(x.survival_probability, 1. - pd);
        close(
            x.step_up_bond_price,
            (1. - pd) * (1. + 0.075 * t) + 0.4 * pd,
        );
        close(
            x.implied_credit_spread,
            if t == 0. {
                0.12
            } else {
                -(-0.6 * pd).ln_1p() / t
            },
        );
    }
}

#[test]
fn risky_zero_spread_reprices_the_maturity_payoff_with_its_recovery() {
    for (h, t, r) in [
        (0.2, 5., 0.4),
        (1e-20, 1., 0.4),
        (50., 1., 0.),
        (1000., 1., 0.),
    ] {
        let s = fixed(0., h, r, t);
        let x = evaluate_jlt_rating_migration_credit(&variable(s));
        let p = (-h * t).exp();
        let q = -(-h * t).exp_m1();
        let z = if r == 0. {
            h
        } else {
            -(-(1. - r) * q).ln_1p() / t
        };
        close(x.survival_probability, p);
        close(x.default_probability, q);
        close(x.implied_credit_spread, z);
        close(x.step_up_bond_price, p + r * q);
        close(x.step_up_bond_price, (-x.implied_credit_spread * t).exp());
        let y = try_evaluate_jlt_rating_migration_and_crcva(&s).unwrap();
        close(y.credit_spreads_bps_by_rating[0], z * 1e4);
        close(y.vanilla_risky_bond_price, x.step_up_bond_price);
    }
}

#[test]
fn fast_migration_keeps_the_common_default_law_and_its_risk() {
    let c = Dual2::<1>::from_value;
    let h = Dual2::variable(0.03, 0);
    for speed in [1e8, 1e16] {
        let s = fixed(c(speed), h, c(0.4), c(1.));
        let x = try_evaluate_jlt_rating_migration_and_crcva(&s).unwrap();
        let y = evaluate_jlt_rating_migration_credit(&variable(s));
        let live = (-0.03_f64).exp();
        for row in x
            .transition_matrix_at_maturity
            .iter()
            .take(3)
            .map(|p| &p[..])
            .chain([y.transition_probabilities.as_slice()])
        {
            close(row.iter().map(|p| p.val).sum(), 1.);
            for p in &row[..3] {
                close(p.val, live / 3.);
                close(p.d1[0], -live / 3.);
                close(p.d2[0][0], live / 3.);
            }
            close(row[3].val, 1. - live);
        }
        let payoff = 0.4 + 0.6 * live;
        let z = 0.6 * live / payoff;
        close(y.implied_credit_spread.d1[0], z);
        close(y.implied_credit_spread.d2[0][0], z * (z - 1.));
    }
}

#[test]
fn sub_ulp_step_up_is_priced_separately() {
    let mut s = fixed(1., 0.03, 0.4, 1.);
    s.hy_downgrade_stepup_spread = 1e-20;
    let y = try_evaluate_jlt_rating_migration_and_crcva(&s).unwrap();
    // The symmetric chain has live eigenvalues 0, -1, -3 before killing.
    let p = 1. / 3. - (-1_f64).exp() * 0.5 + (-3_f64).exp() / 6.;
    close(y.stepup_clause_option_value, 1e-20 * p * (-0.03_f64).exp());
}

#[test]
fn a_common_hazard_can_outlive_the_transition_probability() {
    let mut s = fixed(1., 1000., 0., 1.);
    s.counterparty_epe_notional = 0.;
    s.risk_free_rate = -1000.;
    let x = try_evaluate_jlt_rating_migration_and_crcva(&s).unwrap();
    let y = evaluate_jlt_rating_migration_credit(&variable(s));
    close(x.vanilla_risky_bond_price, 1.);
    close(y.step_up_bond_price, 1.);
    close(x.credit_spreads_bps_by_rating[0], 1e7);
    close(y.implied_credit_spread, 1000.);
}

#[test]
fn disjoint_live_ratings_keep_their_own_hazards_during_joint_risk() {
    let c = Dual2::<1>::from_value;
    let x = Dual2::variable(0., 0);
    // The safe pair has a live sensitivity to a currently zero transition.
    // The isolated rating pays the same cash bond as in a one-rating model.
    for (isolated, hazard) in [(0, 1000.), (2, 745.)] {
        let risky = (isolated + 1) % 3;
        let safe = (isolated + 2) % 3;
        let mut s = fixed(c(0.), c(0.), c(0.), c(1.));
        s.physical_generator_4x4[isolated][isolated] = c(-hazard);
        s.physical_generator_4x4[isolated][3] = c(hazard);
        s.physical_generator_4x4[risky][risky] = -x - 1.;
        s.physical_generator_4x4[risky][safe] = x;
        s.physical_generator_4x4[risky][3] = c(1.);
        s.initial_rating_index = isolated;
        s.risk_free_rate = c(-hazard);
        s.counterparty_epe_notional = c(0.);
        let direct = try_evaluate_jlt_rating_migration_and_crcva(&s).unwrap();
        let price = direct.vanilla_risky_bond_price;
        close(price.val, 1.);
        assert_eq!(price.d1[0], 0.);
        assert_eq!(price.d2[0][0], 0.);
        close(
            direct.credit_spreads_bps_by_rating[isolated].val,
            hazard * 1e4,
        );
        let switched = direct.transition_matrix_at_maturity[risky][safe];
        close(switched.d1[0], 1. - (-1_f64).exp());
        close(switched.d2[0][0], 4. * (-1_f64).exp() - 2.);
        let mut schedule = variable(s);
        schedule.payment_times = vec![0.25, 0.75, 1.];
        let value = try_evaluate_jlt_rating_migration_credit(&schedule).unwrap();
        close(value.implied_credit_spread.val, hazard);
        close(value.step_up_bond_price.val, 1.);
    }
}

#[test]
fn a_risk_premium_does_not_create_transitions_across_disjoint_ratings() {
    let c = TapeVar::from_f64;
    for hazard in [745., 1000.] {
        let guard = TapeScope::guard_with_hessian();
        let premium = TapeScope::with_active(|g| g.input(1.));
        let zero = c(0.);
        let mut s = fixed(zero, zero, zero, c(1.));
        s.physical_generator_4x4[0] = [c(-hazard), zero, zero, c(hazard)];
        s.risk_premium_multipliers[0] = premium;
        let fixed = try_evaluate_jlt_rating_migration_and_crcva(&s).unwrap();
        let mut schedule = variable(s);
        schedule.risk_premium_multipliers[0] = premium;
        let term = try_evaluate_jlt_rating_migration_credit(&schedule).unwrap();
        let compact = evaluate_lando_jlt_markov_rating_migration(&LandoJltMarkovMigrationSpec {
            ig_to_hy_rate: zero,
            ig_to_default_rate: c(hazard),
            hy_to_ig_rate: zero,
            hy_to_ccc_rate: zero,
            hy_to_default_rate: zero,
            ccc_to_hy_rate: zero,
            ccc_to_default_rate: zero,
            risk_premium_multiplier_pi: premium,
            recovery_rate: zero,
            risk_free_rate: zero,
            horizon_years: c(1.),
        });
        let tape = guard.stop().unwrap();
        for (price, scale) in [
            (fixed.credit_spreads_bps_by_rating[0], 1e4),
            (term.implied_credit_spread, 1.),
            (compact.ig_credit_spread_bps, 1e4),
        ] {
            let (value, delta, gamma) = tape.value_grad_and_hessian(&price, &[premium]);
            close(value, hazard * scale);
            close(delta[0], hazard * scale);
            assert_eq!(gamma[0][0], 0.);
        }
    }

    // Two active zeros still carry the mixed derivative of q_01 π_0.
    let guard = TapeScope::guard_with_hessian();
    let (rate, premium) = TapeScope::with_active(|g| (g.input(0.), g.input(0.)));
    let mut s = fixed(rate, c(0.), c(0.), c(1.5));
    s.risk_premium_multipliers[0] = premium;
    let p = try_evaluate_jlt_rating_migration_and_crcva(&s)
        .unwrap()
        .transition_matrix_at_maturity[0][1];
    let jet = guard
        .stop()
        .unwrap()
        .value_grad_and_hessian(&p, &[rate, premium]);
    close(jet.2[0][1], 1.5);
}

#[test]
fn rare_switch_into_a_safer_rating_keeps_joint_probability_curvature() {
    let c = Dual2::<1>::from_value;
    for (h, switch, speed) in [
        (1., 0., 1e16),
        (40., 0., 0.),
        (100., 1e-14, 0.),
        (1000., 0., 1e16),
    ] {
        let x = Dual2::variable(switch, 0);
        let mut s = fixed(c(0.), c(0.03), c(0.4), c(1.));
        s.physical_generator_4x4[0] = [-x - (h + 0.03), c(0.), x, c(h + 0.03)];
        for i in [1, 2] {
            s.physical_generator_4x4[i][3 - i] = c(speed);
            s.physical_generator_4x4[i][i] -= c(speed);
        }
        s.hy_downgrade_stepup_spread = c(0.05);
        let single = try_evaluate_jlt_rating_migration_and_crcva(&s).unwrap();
        let mut schedule = variable(s);
        schedule.payment_times = vec![0.5, 1.];
        schedule.downgrade_step_up_spreads[1] = c(0.05);
        let bond = try_evaluate_jlt_rating_migration_credit(&schedule).unwrap();
        // The two destinations have identical default rates and step-ups.
        // Integrating the switch density eliminates their switching speed.
        let rate = x + h;
        let switched = |t: f64| x / rate * -(-rate * t).exp_m1() * (-0.03 * t).exp();
        let survive = (-(rate + 0.03)).exp() + switched(1.);
        let vanilla = survive * 0.6 + 0.4;
        let check = |got: Dual2<1>, expected: Dual2<1>| {
            close(got.val, expected.val);
            close(got.d1[0], expected.d1[0]);
            close(got.d2[0][0], expected.d2[0][0]);
        };
        check(single.downgrade_probability_at_maturity, switched(1.));
        check(single.vanilla_risky_bond_price, vanilla);
        check(bond.survival_probability, survive);
        check(bond.implied_credit_spread, -vanilla.ln());
        check(
            bond.step_up_bond_price,
            vanilla + (switched(0.5) + switched(1.)) * 0.025,
        );
    }
}

#[test]
fn zero_generator_keeps_mixed_and_second_order_spread_terms() {
    type D = Dual2<2>;
    let c = D::from_value;
    let h = D::variable(0., 0);
    let r = D::variable(0.35, 1);
    let s = variable(fixed(c(0.), h, r, c(2.)));
    let z = try_evaluate_jlt_rating_migration_credit(&s)
        .unwrap()
        .implied_credit_spread;
    close(z.val, 0.);
    close(z.d1[0], 0.65);
    close(z.d2[0][0], -2. * 0.65 * 0.35);
    close(z.d2[0][1], -1.);
}

#[test]
fn recovery_and_coupon_accruals_follow_payment_dates_independently_of_the_quote() {
    let mut s = variable(fixed(0., 40., 0.4, 0.5));
    s.payment_times = vec![1., 2., 3.];
    s.risk_free_rate = -40.;
    s.base_coupon_rate = 0.02;
    let x = try_evaluate_jlt_rating_migration_credit(&s).unwrap();
    // Discount exactly offsets killing. Every interval pays the same
    // discounted recovery even once cumulative default rounds to one.
    close(
        x.step_up_bond_price,
        1. + 3. * (0.02 + 0.4 * 40_f64.exp_m1()),
    );
    close(x.survival_probability, (-20_f64).exp());
    s.payment_times.clear();
    assert_eq!(
        try_evaluate_jlt_rating_migration_credit(&s),
        Err(CreditError::InvalidInput)
    );
    s.base_coupon_rate = 0.;
    let zero = try_evaluate_jlt_rating_migration_credit(&s).unwrap();
    close(zero.step_up_bond_price, 1. + 0.4 * 20_f64.exp_m1());
}

#[test]
fn checked_migration_rejects_bad_terms_and_rolls_back_trial_valuation() {
    let good = variable(fixed(0.1, 0.02, 0.4, 1.));
    let mut corrupt = vec![good; 9];
    corrupt[0].generator_matrix[1][1] = -0.5;
    corrupt[1].generator_matrix[3][0] = 0.1;
    corrupt[2].risk_premium_multipliers[2] = -0.1;
    corrupt[3].payment_times = vec![0.5, 0.5, 1.0];
    corrupt[4].payment_times[0] = f64::NAN;
    corrupt[5].recovery_rate = 1.1;
    corrupt[6].downgrade_step_up_spreads[2] = -0.1;
    corrupt[7].horizon_years = -1.;
    corrupt[8].generator_matrix[0].clear();
    assert!(
        evaluate_jlt_rating_migration_credit(&corrupt[8])
            .transition_probabilities
            .is_empty()
    );
    assert!(
        evaluate_jlt_rating_migration_credit(&corrupt[4])
            .step_up_bond_price
            .is_nan()
    );
    for bad in &corrupt {
        assert_eq!(
            try_evaluate_jlt_rating_migration_credit(bad),
            Err(CreditError::InvalidInput)
        );
    }

    let mut bad = fixed(0.1, 0.02, 0.4, 1.);
    bad.counterparty_epe_notional = -1.;
    assert!(try_evaluate_jlt_rating_migration_and_crcva(&bad).is_err());
    bad.counterparty_epe_notional = 1.;
    bad.hy_downgrade_stepup_spread = -0.01;
    assert!(try_evaluate_jlt_rating_migration_and_crcva(&bad).is_err());

    let guard = TapeScope::guard();
    let rate = TapeScope::with_active(|t| t.input(-1000.));
    let c = TapeVar::from_f64;
    let mut bad = variable(fixed(c(0.1), c(0.02), c(0.4), c(1.)));
    bad.risk_free_rate = rate;
    let mark = TapeScope::with_active(|t| t.len());
    assert!(matches!(
        try_evaluate_jlt_rating_migration_credit(&bad),
        Err(CreditError::Solver(_))
    ));
    assert_eq!(mark, TapeScope::with_active(|t| t.len()));
    assert_eq!(TapeScope::gradient_from(rate * 2.).gradient(rate), 2.);
    let _ = guard.stop();
}

#[test]
fn sparse_chain_preserves_the_first_reachable_default_path() {
    // Fifteen Poisson jumps to default. The last transient rating has
    // exactly fourteen jumps, well beyond a fixed twelve-term series.
    let mut s = variable(fixed(0., 0., 0.4, 0.1));
    let m = 16;
    s.generator_matrix = vec![vec![0.; m]; m];
    for (i, row) in s.generator_matrix.iter_mut().enumerate().take(m - 1) {
        row[i] = -1.;
        row[i + 1] = 1.;
    }
    s.risk_premium_multipliers = vec![1.; m];
    s.downgrade_step_up_spreads = vec![0.; m];
    let x = try_evaluate_jlt_rating_migration_credit(&s).unwrap();
    let mut mass = (-0.1_f64).exp();
    for (i, &p) in x.transition_probabilities.iter().take(15).enumerate() {
        close(p, mass);
        mass *= 0.1 / (i + 1) as f64;
    }
    let mut tail = mass;
    for k in 16..=25 {
        mass *= 0.1 / k as f64;
        tail += mass;
    }
    close(x.default_probability, tail);
    close(x.implied_credit_spread, -(-0.6 * tail).ln_1p() / 0.1);
}

#[test]
fn a_scaled_step_can_be_too_short_to_store_its_default_probability() {
    let mut s = fixed(1e250, 1e-100, 0.4, 1.);
    // The tiny default rate applies only in the middle rating. Under
    // fast symmetric switching its occupation fraction tends to 1/3.
    for i in [0, 2] {
        s.physical_generator_4x4[i][3] = 0.;
    }
    let x = try_evaluate_jlt_rating_migration_and_crcva(&s).unwrap();
    close(x.cumulative_default_probabilities_by_rating[0], 1e-100 / 3.);
    close(x.credit_spreads_bps_by_rating[0], 2e-97);
}

#[test]
fn absorbing_default_row_rejects_nonzero_derivative_lanes() {
    use ql_ad::Dual;
    fn transition<T: Real>(d: T) -> LandoIsraelGeneratorLogarithmSpec<T> {
        let c = T::from_f64;
        LandoIsraelGeneratorLogarithmSpec {
            transition_matrix_3x3: [
                [c(0.9), c(0.08), c(0.02)],
                [c(0.03), c(0.92), c(0.05)],
                [d, c(0.), c(1.) - d],
            ],
            fractional_horizon_years: c(0.5),
            recovery_rate: c(0.4),
            risk_free_rate: c(0.03),
            series_order_k: 12,
        }
    }
    let c = Dual::<1>::from_value;
    let tangent = Dual::variable(0., 0);
    assert_eq!(
        try_compute_lando_israel_generator_logarithm_and_migration(&transition(tangent)),
        Err(CreditError::InvalidInput)
    );
    for col in [0, 3] {
        let mut s = fixed(c(0.1), c(0.02), c(0.4), c(1.));
        s.physical_generator_4x4[3][col] = tangent;
        assert!(try_evaluate_jlt_rating_migration_and_crcva(&s).is_err());
        assert_eq!(
            try_evaluate_jlt_rating_migration_credit(&variable(s)),
            Err(CreditError::InvalidInput)
        );
    }
    let guard = TapeScope::guard();
    let zero_input = TapeScope::with_active(|t| t.input(0.));
    let c = TapeVar::from_f64;
    let mut s = fixed(c(0.1), c(0.02), c(0.4), c(1.));
    s.physical_generator_4x4[3][0] = zero_input;
    let matrix = transition(zero_input);
    let mark = TapeScope::with_active(|t| t.len());
    assert_eq!(
        try_compute_lando_israel_generator_logarithm_and_migration(&matrix),
        Err(CreditError::InvalidInput)
    );
    assert_eq!(mark, TapeScope::with_active(|t| t.len()));
    assert!(try_evaluate_jlt_rating_migration_and_crcva(&s).is_err());
    assert_eq!(mark, TapeScope::with_active(|t| t.len()));
    assert_eq!(
        try_evaluate_jlt_rating_migration_credit(&variable(s)),
        Err(CreditError::InvalidInput)
    );
    assert_eq!(mark, TapeScope::with_active(|t| t.len()));
    let _ = guard.stop();
}
