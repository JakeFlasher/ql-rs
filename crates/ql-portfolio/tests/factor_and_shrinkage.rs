use ql_ad::{Dual, Real};
use ql_portfolio::{
    AhmadiJavidEntropicVarPortfolioSpec as Spec,
    evaluate_ahmadi_javid_entropic_var_portfolio as evaluate,
};

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-12, "{a} vs {b}")
}

fn binary<T: Real>(tail: T) -> Spec<T> {
    Spec {
        scenario_returns: vec![vec![-T::one()], vec![T::zero()], vec![T::from_f64(-100.)]],
        scenario_probabilities: vec![T::from_f64(0.2), T::from_f64(0.8), T::zero()],
        initial_weights: vec![T::one()],
        tail_alpha: tail,
        risk_aversion_lambda: T::one(),
    }
}

#[test]
fn entropy_temperature_and_fractional_cvar() {
    // At KL(Ber(.6)||Ber(.2)), q1=.6 and the log odds ratio is ln(6).
    let tail = (-(0.6 * 3_f64.ln() + 0.4 * 0.5_f64.ln())).exp();
    let r = evaluate(&binary(Dual::<1>::variable(tail, 0)));
    let z = 1. / 6_f64.ln();
    close(r.optimal_chernoff_temperature_z.val(), z);
    close(r.exact_chernoff_evar.val(), 0.6);
    close(r.exact_chernoff_evar.d[0], -z / tail);
    close(r.empirical_cvar.val(), 0.2 / tail);
    close(r.empirical_cvar.d[0], -0.2 / (tail * tail));
    close(r.expected_portfolio_loss.val(), 0.2);
    close(r.evar_over_cvar_tightness_cushion.val(), 0.6 - 0.2 / tail);
    let r = evaluate(&binary(0.05));
    close(r.optimal_chernoff_temperature_z, 0.);
    close(r.empirical_cvar, 1.);
    close(r.exact_chernoff_evar, 1.);
}

#[test]
fn rare_loss_at_nearly_full_tail_mass() {
    let mut s = binary(1. - f64::EPSILON / 2.);
    s.scenario_returns[0][0] = -1e16;
    s.scenario_probabilities = vec![3e-17, 1. - 3e-17, 0.];
    let r = ql_portfolio::try_evaluate_ahmadi_javid_entropic_var_portfolio(&s).unwrap();
    close(r.expected_portfolio_loss, 0.3);
    close(r.empirical_cvar, 0.3);
    assert!(r.optimal_chernoff_temperature_z > 0.);
    assert!(r.exact_chernoff_evar > r.empirical_cvar);
}

#[test]
fn exponentiated_step_preserves_support_and_reverts_an_overshoot() {
    let mut s = Spec {
        scenario_returns: vec![vec![-1., 0., 1e6], vec![0., -1., 1e6]],
        scenario_probabilities: vec![0.4, 0.6],
        initial_weights: vec![0.6, 0.4, 0.],
        tail_alpha: 0.1,
        risk_aversion_lambda: 0.2,
    };
    let r = evaluate(&s);
    let x = 0.6 / (0.6 + 0.4 * 0.2_f64.exp());
    close(r.evar_optimized_weights[0], x);
    close(r.evar_optimized_weights[2], 0.);
    close(r.optimized_portfolio_evar, x);
    s.risk_aversion_lambda = 1e6;
    let r = evaluate(&s);
    assert_eq!(r.evar_optimized_weights, s.initial_weights);
    close(r.optimized_portfolio_evar, 0.6);
    s.initial_weights = vec![0.5, 0.5, 0.];
    let r = evaluate(&s);
    close(r.empirical_cvar, 0.5);
    close(r.gaussian_analytical_evar, 0.5);
    close(r.exact_chernoff_evar, 0.5);
}

#[test]
fn invalid_nonempty_data_is_not_priced_as_a_zero_loss() {
    let mut s = binary(0.05);
    s.scenario_probabilities[0] = f64::NAN;
    assert!(ql_portfolio::try_evaluate_ahmadi_javid_entropic_var_portfolio(&s).is_err());
    assert!(evaluate(&s).exact_chernoff_evar.is_nan());
    s.scenario_returns.clear();
    close(evaluate(&s).exact_chernoff_evar, 0.);
}
