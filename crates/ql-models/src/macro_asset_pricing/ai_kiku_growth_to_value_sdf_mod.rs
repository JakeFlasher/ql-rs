use ql_ad::Real;

/// Specification for the Ai & Kiku (2013, *Review of Financial Studies*
/// 26(8), 2046–2086) endogenous growth-option exercise model of the
/// value-minus-growth return spread.
#[derive(Debug, Clone, Copy)]
pub struct AiKikuGrowthToValueOptionExerciseSpec<T: Real> {
    /// Long-run aggregate productivity/consumption state $x_t$ (e.g., `0.18`).
    pub long_run_growth_state: T,
    /// Baseline assets-in-place beta $\beta_{\text{AIP}}$ (e.g., `0.95`).
    pub assets_in_place_beta: T,
    /// Unexercised growth-option leverage multiplier $\eta_{\text{GO}} > 1$ (e.g., `1.85`).
    pub growth_option_leverage_multiplier: T,
    /// Endogenous option exercise sensitivity $\kappa_{\text{ex}}$ (e.g., `1.45`).
    pub exercise_attenuation_sensitivity: T,
    /// Growth option investment exercise cost $I_c$ (e.g., `0.75`).
    pub option_exercise_cost: T,
    /// Aggregate macro risk premium $\lambda_m$ in basis points (e.g., `580.0`).
    pub aggregate_risk_premium_bps: T,
}

/// Analytics returned by [`evaluate_ai_kiku_growth_to_value_option_exercise_sdf`].
#[derive(Debug, Clone, Copy)]
pub struct AiKikuGrowthToValueOptionExerciseAnalytics<T: Real> {
    /// Endogenous exercise damping factor $\mathcal{D}_{\text{ex}}(x_t, I_c) \in (0, 1)$.
    pub option_exercise_damping_factor: T,
    /// Value-firm expected excess return in basis points.
    pub value_expected_return_bps: T,
    /// Growth-firm expected excess return in basis points (attenuated by exercise boundary).
    pub growth_expected_return_bps: T,
    /// Value-minus-growth premium (HML spread) in basis points.
    pub value_minus_growth_spread_bps: T,
}

/// Evaluates the Ai & Kiku (2013) endogenous growth-option exercise model,
/// showing how option exercise caps growth-firm long-run risk exposure and
/// generates a positive value-minus-growth premium.
#[inline]
pub fn evaluate_ai_kiku_growth_to_value_option_exercise_sdf<T: Real>(
    spec: &AiKikuGrowthToValueOptionExerciseSpec<T>,
) -> AiKikuGrowthToValueOptionExerciseAnalytics<T> {
    let one = T::from_f64(1.0);
    let x_state = spec.long_run_growth_state;
    let beta_aip = spec.assets_in_place_beta.max_val(T::from_f64(0.1));
    let eta_go = spec
        .growth_option_leverage_multiplier
        .max_val(T::from_f64(1.05));
    let kappa_ex = spec
        .exercise_attenuation_sensitivity
        .max_val(T::from_f64(0.1));
    let i_cost = spec.option_exercise_cost.max_val(T::from_f64(0.1));
    let lam_m = spec.aggregate_risk_premium_bps.max_val(T::from_f64(50.0));

    let damping = one / (one + (kappa_ex * x_state.exp()) / i_cost);
    let beta_growth = beta_aip * (one + (eta_go - one) * damping) * T::from_f64(0.65);
    let beta_value =
        beta_aip * (one + T::from_f64(0.45) * i_cost * (T::from_f64(-0.5) * x_state).exp());
    let ret_value = beta_value * lam_m;
    let ret_growth = beta_growth * lam_m;
    let hml_spread = ret_value - ret_growth;

    AiKikuGrowthToValueOptionExerciseAnalytics {
        option_exercise_damping_factor: damping,
        value_expected_return_bps: ret_value,
        growth_expected_return_bps: ret_growth,
        value_minus_growth_spread_bps: hml_spread,
    }
}

#[cfg(test)]
mod ai_kiku_growth_to_value_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ai_kiku_growth_to_value_sdf_invariants_and_ad_parity() {
        let x0 = [0.18, 0.95, 1.85, 1.45, 0.75, 580.0];
        let mk = |v: [f64; 6]| AiKikuGrowthToValueOptionExerciseSpec {
            long_run_growth_state: v[0],
            assets_in_place_beta: v[1],
            growth_option_leverage_multiplier: v[2],
            exercise_attenuation_sensitivity: v[3],
            option_exercise_cost: v[4],
            aggregate_risk_premium_bps: v[5],
        };
        let base = evaluate_ai_kiku_growth_to_value_option_exercise_sdf(&mk(x0));
        assert!(
            base.option_exercise_damping_factor > 0.0 && base.option_exercise_damping_factor < 1.0
        );
        assert!(base.value_expected_return_bps > base.growth_expected_return_bps);
        assert!(base.value_minus_growth_spread_bps > 50.0);

        let ad = evaluate_ai_kiku_growth_to_value_option_exercise_sdf(
            &AiKikuGrowthToValueOptionExerciseSpec {
                long_run_growth_state: Dual::<6>::variable(x0[0], 0),
                assets_in_place_beta: Dual::<6>::variable(x0[1], 1),
                growth_option_leverage_multiplier: Dual::<6>::variable(x0[2], 2),
                exercise_attenuation_sensitivity: Dual::<6>::variable(x0[3], 3),
                option_exercise_cost: Dual::<6>::variable(x0[4], 4),
                aggregate_risk_premium_bps: Dual::<6>::variable(x0[5], 5),
            },
        );
        for i in 0..6 {
            let h = (x0[i].abs() * 1e-6).max(1e-13);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fp = evaluate_ai_kiku_growth_to_value_option_exercise_sdf(&mk(xp));
            let fm = evaluate_ai_kiku_growth_to_value_option_exercise_sdf(&mk(xm));
            let fd =
                (fp.value_minus_growth_spread_bps - fm.value_minus_growth_spread_bps) / (2.0 * h);
            let d = ad.value_minus_growth_spread_bps.d[i];
            assert!(d.abs() > 1e-9, "zero derivative at index {i}");
            assert!((d - fd).abs() < 1e-4, "mismatch at {i}: ad={d} fd={fd}");
        }
    }
}
