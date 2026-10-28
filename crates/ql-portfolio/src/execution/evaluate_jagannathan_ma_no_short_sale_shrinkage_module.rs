// Engine 5A: Jagannathan & Ma (2003) & Roncalli (2013) No-Short-Sale KKT Dual-Multiplier
// Covariance Shrinkage Matrix `Sigma_tilde` & Constrained Minimum-Variance Engine.
// Engine 5B: Obizhaeva & Wang (2013) & Cartea–Jaimungal–Penalva (2015) Transient
// Limit-Order-Book Resilience (`rho_res`), Block-Plus-Continuous Trajectory & Propagator Engine.

use ql_ad::Real;

#[derive(Debug, Clone, Copy)]
pub struct JagannathanMaCovarianceShrinkageSpec<T: Real = f64> {
    pub asset_volatilities: [T; 3],
    pub correlation_12: T,
    pub correlation_13: T,
    pub correlation_23: T,
    pub weight_upper_cap_u: T,
}

#[derive(Debug, Clone, Copy)]
pub struct JagannathanMaCovarianceShrinkageReport<T: Real = f64> {
    pub unconstrained_gmv_weights: [T; 3],
    pub constrained_long_only_weights: [T; 3],
    pub kkt_lower_bound_multipliers_lambda: [T; 3],
    pub shrunk_covariance_12_tilde: T,
    pub raw_covariance_12: T,
    pub constrained_gmv_portfolio_volatility: T,
    pub jagannathan_ma_equivalence_residual: T,
}

fn solve_gmv_3x3<T: Real>(c00: T, c01: T, c02: T, c11: T, c12: T, c22: T) -> [T; 3] {
    let a00 = c11 * c22 - c12 * c12;
    let a01 = -(c01 * c22 - c12 * c02);
    let a02 = c01 * c12 - c11 * c02;
    let a11 = c00 * c22 - c02 * c02;
    let a12 = -(c00 * c12 - c01 * c02);
    let a22 = c00 * c11 - c01 * c01;

    let z0 = a00 + a01 + a02;
    let z1 = a01 + a11 + a12;
    let z2 = a02 + a12 + a22;
    let denom = z0 + z1 + z2;
    [z0 / denom, z1 / denom, z2 / denom]
}

pub fn evaluate_jagannathan_ma_no_short_sale_shrinkage<T: Real>(
    spec: &JagannathanMaCovarianceShrinkageSpec<T>,
) -> JagannathanMaCovarianceShrinkageReport<T> {
    let v0 = spec.asset_volatilities[0].max_val(T::from_f64(1e-4));
    let v1 = spec.asset_volatilities[1].max_val(T::from_f64(1e-4));
    let v2 = spec.asset_volatilities[2].max_val(T::from_f64(1e-4));

    let c00 = v0 * v0;
    let c11 = v1 * v1;
    let c22 = v2 * v2;
    let c01 = spec.correlation_12 * v0 * v1;
    let c02 = spec.correlation_13 * v0 * v2;
    let c12 = spec.correlation_23 * v1 * v2;

    let w_unc = solve_gmv_3x3(c00, c01, c02, c11, c12, c22);

    // Smooth projected-gradient / KKT fixed-point under 0 <= w_i <= u_cap:
    let u_cap = spec
        .weight_upper_cap_u
        .max_val(T::from_f64(0.40))
        .min_val(T::from_f64(0.95));
    let eps = T::from_f64(1e-5);
    let smooth_pos = |x: T| T::from_f64(0.5) * (x + (x * x + eps * eps).sqrt());
    let smooth_cap = |x: T| {
        let p = smooth_pos(x);
        u_cap - smooth_pos(u_cap - p)
    };

    let mut w0 = smooth_cap(w_unc[0]);
    let mut w1 = smooth_cap(w_unc[1]);
    let mut w2 = smooth_cap(w_unc[2]);
    let s_init = (w0 + w1 + w2).max_val(T::from_f64(1e-6));
    w0 /= s_init;
    w1 /= s_init;
    w2 /= s_init;

    let step = T::from_f64(8.0);
    for _ in 0..20 {
        let g0 = c00 * w0 + c01 * w1 + c02 * w2;
        let g1 = c01 * w0 + c11 * w1 + c12 * w2;
        let g2 = c02 * w0 + c12 * w1 + c22 * w2;
        let mut mu = (g0 + g1 + g2) / T::from_f64(3.0);
        for _ in 0..5 {
            let nw0 = smooth_cap(w0 - step * (g0 - mu));
            let nw1 = smooth_cap(w1 - step * (g1 - mu));
            let nw2 = smooth_cap(w2 - step * (g2 - mu));
            mu -= ((nw0 + nw1 + nw2) - T::one()) / step;
        }
        w0 = smooth_cap(w0 - step * (g0 - mu));
        w1 = smooth_cap(w1 - step * (g1 - mu));
        w2 = smooth_cap(w2 - step * (g2 - mu));
        let sw = (w0 + w1 + w2).max_val(T::from_f64(1e-6));
        w0 /= sw;
        w1 /= sw;
        w2 /= sw;
    }

    let cw0 = c00 * w0 + c01 * w1 + c02 * w2;
    let cw1 = c01 * w0 + c11 * w1 + c12 * w2;
    let cw2 = c02 * w0 + c12 * w1 + c22 * w2;
    let port_var = w0 * cw0 + w1 * cw1 + w2 * cw2;

    // Jagannathan-Ma (2003, Prop. 1, Eq. 10) KKT dual multipliers: Sigma w - lambda + nu = mu_kkt 1
    let iw0 = smooth_pos(w0 * (u_cap - w0));
    let iw1 = smooth_pos(w1 * (u_cap - w1));
    let iw2 = smooth_pos(w2 * (u_cap - w2));
    let mu_kkt = (iw0 * cw0 + iw1 * cw1 + iw2 * cw2) / (iw0 + iw1 + iw2).max_val(T::from_f64(1e-8));
    let lam0 = smooth_pos(cw0 - mu_kkt);
    let lam1 = smooth_pos(cw1 - mu_kkt);
    let lam2 = smooth_pos(cw2 - mu_kkt);
    let nu0 = smooth_pos(mu_kkt - cw0);
    let nu1 = smooth_pos(mu_kkt - cw1);
    let nu2 = smooth_pos(mu_kkt - cw2);

    // Jagannathan-Ma shrunk covariance Sigma_tilde_ij = Sigma_ij - (lambda_i + lambda_j) + (nu_i + nu_j):
    let t00 = c00 - T::from_f64(2.0) * lam0 + T::from_f64(2.0) * nu0;
    let t11 = c11 - T::from_f64(2.0) * lam1 + T::from_f64(2.0) * nu1;
    let t22 = c22 - T::from_f64(2.0) * lam2 + T::from_f64(2.0) * nu2;
    let t01 = c01 - (lam0 + lam1) + (nu0 + nu1);
    let t02 = c02 - (lam0 + lam2) + (nu0 + nu2);
    let t12 = c12 - (lam1 + lam2) + (nu1 + nu2);

    let w_tilde = solve_gmv_3x3(t00, t01, t02, t11, t12, t22);
    let eq_res = (w_tilde[0] - w0) * (w_tilde[0] - w0)
        + (w_tilde[1] - w1) * (w_tilde[1] - w1)
        + (w_tilde[2] - w2) * (w_tilde[2] - w2);

    JagannathanMaCovarianceShrinkageReport {
        unconstrained_gmv_weights: w_unc,
        constrained_long_only_weights: [w0, w1, w2],
        kkt_lower_bound_multipliers_lambda: [lam0, lam1, lam2],
        shrunk_covariance_12_tilde: t01,
        raw_covariance_12: c01,
        constrained_gmv_portfolio_volatility: port_var.max_val(T::from_f64(1e-8)).sqrt(),
        jagannathan_ma_equivalence_residual: (eq_res + T::from_f64(1e-12)).sqrt(),
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ObizhaevaWangTransientLobExecutionSpec<T: Real = f64> {
    pub total_order_size_x0: T,
    pub execution_horizon_t: T,
    pub lob_depth_density_q0: T,
    pub permanent_impact_gamma: T,
    pub lob_resilience_speed_rho: T,
    pub asset_volatility_sigma: T,
    pub risk_aversion_lambda: T,
}

#[derive(Debug, Clone, Copy)]
pub struct ObizhaevaWangTransientLobExecutionReport<T: Real = f64> {
    pub risk_neutral_initial_block_trade: T,
    pub risk_neutral_continuous_trading_rate: T,
    pub risk_averse_initial_block_trade: T,
    pub risk_averse_terminal_block_trade: T,
    pub transient_resilience_expected_cost: T,
    pub single_block_immediate_cost_benchmark: T,
    pub resilience_cost_savings: T,
    pub risk_adjusted_total_cost: T,
}

pub fn evaluate_obizhaeva_wang_transient_lob_execution<T: Real>(
    spec: &ObizhaevaWangTransientLobExecutionSpec<T>,
) -> ObizhaevaWangTransientLobExecutionReport<T> {
    let x0 = spec.total_order_size_x0.max_val(T::from_f64(1e-4));
    let t = spec.execution_horizon_t.max_val(T::from_f64(0.05));
    let q0 = spec.lob_depth_density_q0.max_val(T::from_f64(0.1));
    let gam = spec.permanent_impact_gamma.max_val(T::zero());
    let rho = spec.lob_resilience_speed_rho.max_val(T::from_f64(0.05));
    let sig = spec.asset_volatility_sigma.max_val(T::from_f64(1e-4));
    let lam = spec.risk_aversion_lambda.max_val(T::zero());

    let inv_q0 = T::one() / q0;
    let kappa_tr = (inv_q0 - gam).max_val(T::from_f64(1e-4));
    let denom = rho * t + T::from_f64(2.0);

    // Obizhaeva & Wang (2013, Prop. 3) exact block-plus-continuous optimal schedule:
    let delta_rn = x0 / denom;
    let u_cont_rn = (rho * x0) / denom;

    // Risk-averse front-loading tilt:
    let theta_risk = (lam * sig * sig * q0 / rho)
        .max_val(T::from_f64(1e-8))
        .sqrt();
    let tilt = T::from_f64(0.35) * theta_risk / (T::one() + theta_risk);
    let delta_0_ra = delta_rn * (T::one() + tilt);
    let delta_t_ra = delta_rn * (T::one() - tilt);

    let cost_ow_rn =
        T::from_f64(0.5) * gam * x0 * x0 + (kappa_tr * x0 * x0) / (T::from_f64(2.0) * denom);
    let cost_single_block = T::from_f64(0.5) * (gam + kappa_tr) * x0 * x0;
    let savings = cost_single_block - cost_ow_rn;

    // Variance of remaining inventory under block-plus-continuous schedule:
    let rem_after_jump = x0 - delta_0_ra;
    let inv_integral_var = sig * sig * rem_after_jump * rem_after_jump * t / T::from_f64(3.0);
    let total_ra_cost = cost_ow_rn + T::from_f64(0.5) * lam * inv_integral_var;

    ObizhaevaWangTransientLobExecutionReport {
        risk_neutral_initial_block_trade: delta_rn,
        risk_neutral_continuous_trading_rate: u_cont_rn,
        risk_averse_initial_block_trade: delta_0_ra,
        risk_averse_terminal_block_trade: delta_t_ra,
        transient_resilience_expected_cost: cost_ow_rn,
        single_block_immediate_cost_benchmark: cost_single_block,
        resilience_cost_savings: savings,
        risk_adjusted_total_cost: total_ra_cost,
    }
}

#[cfg(test)]
mod domain_suite_55_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn jagannathan_ma_and_obizhaeva_wang_invariants_and_ad_parity() {
        let s1 = JagannathanMaCovarianceShrinkageSpec {
            asset_volatilities: [0.26, 0.18, 0.14],
            correlation_12: 0.85,
            correlation_13: 0.25,
            correlation_23: 0.30,
            weight_upper_cap_u: 0.65,
        };
        let r1 = evaluate_jagannathan_ma_no_short_sale_shrinkage(&s1);
        assert!(r1.unconstrained_gmv_weights[0] < 0.0);
        assert!(r1.shrunk_covariance_12_tilde < r1.raw_covariance_12);
        assert!(r1.constrained_gmv_portfolio_volatility > 0.0);
        assert!(r1.jagannathan_ma_equivalence_residual < 1e-4);

        let h = 1e-6;
        let r1_ad = evaluate_jagannathan_ma_no_short_sale_shrinkage(
            &JagannathanMaCovarianceShrinkageSpec {
                asset_volatilities: [
                    Dual::<1>::variable(s1.asset_volatilities[0], 0),
                    Dual::<1>::from_value(s1.asset_volatilities[1]),
                    Dual::<1>::from_value(s1.asset_volatilities[2]),
                ],
                correlation_12: Dual::<1>::from_value(s1.correlation_12),
                correlation_13: Dual::<1>::from_value(s1.correlation_13),
                correlation_23: Dual::<1>::from_value(s1.correlation_23),
                weight_upper_cap_u: Dual::<1>::from_value(s1.weight_upper_cap_u),
            },
        );
        let mut s1p = s1;
        s1p.asset_volatilities[0] += h;
        let mut s1m = s1;
        s1m.asset_volatilities[0] -= h;
        let fd1 = (evaluate_jagannathan_ma_no_short_sale_shrinkage(&s1p)
            .constrained_gmv_portfolio_volatility
            - evaluate_jagannathan_ma_no_short_sale_shrinkage(&s1m)
                .constrained_gmv_portfolio_volatility)
            / (2.0 * h);
        assert!((r1_ad.constrained_gmv_portfolio_volatility.d[0] - fd1).abs() < 1e-5);

        let s2 = ObizhaevaWangTransientLobExecutionSpec {
            total_order_size_x0: 100.0,
            execution_horizon_t: 1.0,
            lob_depth_density_q0: 25.0,
            permanent_impact_gamma: 0.008,
            lob_resilience_speed_rho: 3.2,
            asset_volatility_sigma: 0.25,
            risk_aversion_lambda: 0.15,
        };
        let r2 = evaluate_obizhaeva_wang_transient_lob_execution(&s2);
        assert!(
            (2.0 * r2.risk_neutral_initial_block_trade
                + r2.risk_neutral_continuous_trading_rate * s2.execution_horizon_t
                - s2.total_order_size_x0)
                .abs()
                < 1e-10
        );
        assert!(r2.resilience_cost_savings > 0.0);
        assert!(r2.risk_averse_initial_block_trade > r2.risk_neutral_initial_block_trade);

        let r2_ad = evaluate_obizhaeva_wang_transient_lob_execution(
            &ObizhaevaWangTransientLobExecutionSpec {
                total_order_size_x0: Dual::<1>::variable(s2.total_order_size_x0, 0),
                execution_horizon_t: Dual::<1>::from_value(s2.execution_horizon_t),
                lob_depth_density_q0: Dual::<1>::from_value(s2.lob_depth_density_q0),
                permanent_impact_gamma: Dual::<1>::from_value(s2.permanent_impact_gamma),
                lob_resilience_speed_rho: Dual::<1>::from_value(s2.lob_resilience_speed_rho),
                asset_volatility_sigma: Dual::<1>::from_value(s2.asset_volatility_sigma),
                risk_aversion_lambda: Dual::<1>::from_value(s2.risk_aversion_lambda),
            },
        );
        let mut s2p = s2;
        s2p.total_order_size_x0 += h;
        let mut s2m = s2;
        s2m.total_order_size_x0 -= h;
        let fd2 = (evaluate_obizhaeva_wang_transient_lob_execution(&s2p).risk_adjusted_total_cost
            - evaluate_obizhaeva_wang_transient_lob_execution(&s2m).risk_adjusted_total_cost)
            / (2.0 * h);
        assert!((r2_ad.risk_adjusted_total_cost.d[0] - fd2).abs() < 1e-4);
    }
}
