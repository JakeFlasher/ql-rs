
use ql_ad::Real;

/// Specification for the Chen, Collin-Dufresne & Goldstein (2009, *Review of
/// Financial Studies* 22(9), 3367–3409) external-habit SDF and countercyclical
/// default boundary model resolving the Baa–Aaa credit spread puzzle.
#[derive(Debug, Clone, Copy)]
pub struct ChenCollinDufresneGoldsteinHabitCreditSpec<T: Real> {
    /// Physical distance-to-default $\text{DD}^{\mathbb{P}}$ (e.g., `2.65`).
    pub physical_distance_to_default: T,
    /// Asset-consumption correlation $\rho_{V,c} \in (0, 1)$ (e.g., `0.42`).
    pub asset_consumption_correlation: T,
    /// Campbell–Cochrane habit price-of-risk Sharpe ratio $\theta_{\text{habit}}$ (e.g., `0.52`).
    pub habit_sharpe_ratio: T,
    /// Countercyclical default boundary sensitivity $\beta_{\text{boundary}}$ (e.g., `0.38`).
    pub countercyclical_boundary_shift: T,
    /// Loss given default $L_{\text{def}} \in (0, 1)$ (e.g., `0.55`).
    pub loss_given_default: T,
    /// Horizon $T$ in years (e.g., `4.0`).
    pub horizon_years: T,
}

/// Analytics returned by [`evaluate_chen_collin_dufresne_goldstein_habit_credit_puzzle`].
#[derive(Debug, Clone, Copy)]
pub struct ChenCollinDufresneGoldsteinHabitCreditAnalytics<T: Real> {
    /// Habit-and-boundary-shifted risk-neutral distance to default $\text{DD}^{\mathbb{Q}}$.
    pub risk_neutral_distance_to_default: T,
    /// Physical actuarial credit spread $s^{\mathbb{P}}$ in basis points.
    pub physical_credit_spread_bps: T,
    /// Habit-adjusted risk-neutral credit spread $s^{\mathbb{Q}}$ in basis points.
    pub habit_risk_neutral_spread_bps: T,
    /// Credit spread puzzle multiplier $s^{\mathbb{Q}} / s^{\mathbb{P}}$.
    pub spread_puzzle_multiplier: T,
}

/// Evaluates the Chen, Collin-Dufresne & Goldstein (2009) external-habit
/// structural credit model with a countercyclical default boundary.
#[inline]
pub fn evaluate_chen_collin_dufresne_goldstein_habit_credit_puzzle<T: Real>(
    spec: &ChenCollinDufresneGoldsteinHabitCreditSpec<T>,
) -> ChenCollinDufresneGoldsteinHabitCreditAnalytics<T> {
    let one = T::from_f64(1.0);
    let bps = T::from_f64(10_000.0);
    let dd_p = spec.physical_distance_to_default.max_val(T::from_f64(0.8));
    let rho_vc = spec
        .asset_consumption_correlation
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));
    let theta_h = spec.habit_sharpe_ratio.max_val(T::from_f64(0.05));
    let beta_b = spec
        .countercyclical_boundary_shift
        .max_val(T::from_f64(0.01));
    let lgd = spec
        .loss_given_default
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));
    let t_yr = spec.horizon_years.max_val(T::from_f64(0.5));

    let sqrt_t = t_yr.sqrt();
    let habit_shift = rho_vc * theta_h * sqrt_t;
    let boundary_shift = beta_b * (one + T::from_f64(0.5) * theta_h) * sqrt_t * T::from_f64(0.35);
    let dd_q = (dd_p - habit_shift - boundary_shift).max_val(T::from_f64(0.2));

    let pd_p = (-dd_p).norm_cdf();
    let pd_q = (-dd_q).norm_cdf();
    let spread_p_bps = -(bps / t_yr) * (one - lgd * pd_p).max_val(T::from_f64(1e-6)).ln();
    let spread_q_bps = -(bps / t_yr) * (one - lgd * pd_q).max_val(T::from_f64(1e-6)).ln();
    let mult = spread_q_bps / spread_p_bps.max_val(T::from_f64(0.1));

    ChenCollinDufresneGoldsteinHabitCreditAnalytics {
        risk_neutral_distance_to_default: dd_q,
        physical_credit_spread_bps: spread_p_bps,
        habit_risk_neutral_spread_bps: spread_q_bps,
        spread_puzzle_multiplier: mult,
    }
}

#[cfg(test)]
mod chen_collin_dufresne_goldstein_habit_credit_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ccdg_habit_credit_puzzle_invariants_and_ad_parity() {
        let x0 = [2.65, 0.42, 0.52, 0.38, 0.55, 4.0];
        let mk = |v: [f64; 6]| ChenCollinDufresneGoldsteinHabitCreditSpec {
            physical_distance_to_default: v[0],
            asset_consumption_correlation: v[1],
            habit_sharpe_ratio: v[2],
            countercyclical_boundary_shift: v[3],
            loss_given_default: v[4],
            horizon_years: v[5],
        };
        let base = evaluate_chen_collin_dufresne_goldstein_habit_credit_puzzle(&mk(x0));
        assert!(base.risk_neutral_distance_to_default < x0[0]);
        assert!(base.habit_risk_neutral_spread_bps > base.physical_credit_spread_bps);
        assert!(base.spread_puzzle_multiplier > 2.0);

        let ad = evaluate_chen_collin_dufresne_goldstein_habit_credit_puzzle(
            &ChenCollinDufresneGoldsteinHabitCreditSpec {
                physical_distance_to_default: Dual::<6>::variable(x0[0], 0),
                asset_consumption_correlation: Dual::<6>::variable(x0[1], 1),
                habit_sharpe_ratio: Dual::<6>::variable(x0[2], 2),
                countercyclical_boundary_shift: Dual::<6>::variable(x0[3], 3),
                loss_given_default: Dual::<6>::variable(x0[4], 4),
                horizon_years: Dual::<6>::variable(x0[5], 5),
            },
        );
        for i in 0..6 {
            let h = (x0[i].abs() * 1e-6).max(1e-13);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fp = evaluate_chen_collin_dufresne_goldstein_habit_credit_puzzle(&mk(xp));
            let fm = evaluate_chen_collin_dufresne_goldstein_habit_credit_puzzle(&mk(xm));
            let fd =
                (fp.habit_risk_neutral_spread_bps - fm.habit_risk_neutral_spread_bps) / (2.0 * h);
            let d = ad.habit_risk_neutral_spread_bps.d[i];
            assert!(d.abs() > 1e-9, "zero derivative at index {i}");
            assert!((d - fd).abs() < 1e-4, "mismatch at {i}: ad={d} fd={fd}");
        }
    }
}
