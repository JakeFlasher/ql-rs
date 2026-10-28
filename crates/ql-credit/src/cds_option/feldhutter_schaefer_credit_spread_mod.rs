
use ql_ad::Real;

/// Specification for the Feldhütter & Schaefer (2018, *Review of Financial
/// Studies* 31(8), 2897–2942) structural Black–Cox credit spread model
/// ("The Myth of the Credit Spread Puzzle"), showing that cross-sectional
/// heterogeneity in firm leverage and asset volatility raises the cohort
/// average credit spread via Jensen's inequality on the nonlinear barrier
/// survival function.
#[derive(Debug, Clone, Copy)]
pub struct FeldhutterSchaeferCreditSpreadSpec<T: Real> {
    /// Representative mean market leverage ratio $L / V_0 \in (0, 1)$ (e.g., `0.34`).
    pub mean_leverage_ratio: T,
    /// Representative unlevered asset volatility $\sigma_V$ (e.g., `0.23`).
    pub mean_asset_volatility: T,
    /// Cross-sectional standard deviation of distance-to-default $\sigma_{\text{het}}$ (e.g., `0.62`).
    pub cross_sectional_dd_dispersion: T,
    /// Asset Sharpe ratio / risk premium $\theta_V$ (e.g., `0.28`).
    pub asset_sharpe_ratio: T,
    /// Loss given default $1 - R \in (0, 1)$ (e.g., `0.55`).
    pub loss_given_default: T,
    /// Bond maturity $T$ in years (e.g., `5.0`).
    pub maturity_years: T,
}

/// Analytics returned by [`evaluate_feldhutter_schaefer_heterogeneous_black_cox_credit_spread`].
#[derive(Debug, Clone, Copy)]
pub struct FeldhutterSchaeferCreditSpreadAnalytics<T: Real> {
    /// Naive representative-firm (zero-dispersion) Black–Cox credit spread in bps.
    pub representative_firm_spread_bps: T,
    /// Cross-sectionally integrated heterogeneous Black–Cox cohort spread in bps.
    pub heterogeneous_cohort_spread_bps: T,
    /// Jensen convexity spread amplification from firm heterogeneity in bps.
    pub heterogeneity_jensen_wedge_bps: T,
    /// Implied physical-to-risk-neutral 5-year cumulative default probability ratio $PD^{\mathbb{Q}} / PD^{\mathbb{P}}$.
    pub risk_neutral_default_multiplier: T,
}

#[inline]
fn norm_cdf_smooth<T: Real>(x: T) -> T {
    let one = T::from_f64(1.0);
    let z = T::from_f64(1.5957691216) * x + T::from_f64(0.0713548) * x * x * x;
    one / (one + (-z).exp())
}

/// Evaluates the Feldhütter & Schaefer (2018) heterogeneous Black–Cox
/// credit spread and Jensen dispersion wedge.
#[inline]
pub fn evaluate_feldhutter_schaefer_heterogeneous_black_cox_credit_spread<T: Real>(
    spec: &FeldhutterSchaeferCreditSpreadSpec<T>,
) -> FeldhutterSchaeferCreditSpreadAnalytics<T> {
    let one = T::from_f64(1.0);
    let two = T::from_f64(2.0);
    let lev = spec
        .mean_leverage_ratio
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.92));
    let sig_v = spec.mean_asset_volatility.max_val(T::from_f64(0.05));
    let sig_het = spec
        .cross_sectional_dd_dispersion
        .max_val(T::from_f64(0.02));
    let sr_v = spec.asset_sharpe_ratio.max_val(T::from_f64(0.02));
    let lgd = spec
        .loss_given_default
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));
    let t_mat = spec.maturity_years.max_val(T::from_f64(0.5));

    let sqrt_t = t_mat.sqrt();
    let dd_q = (-lev.ln()) / (sig_v * sqrt_t);
    let dd_p = dd_q + sr_v * sqrt_t;

    // First-passage reflection factor ~ 1.85 * Phi(-dd)
    let pd_q_rep = (T::from_f64(1.85) * norm_cdf_smooth(-dd_q)).min_val(T::from_f64(0.95));
    // Integrating Phi(-dd) over Gaussian cross-sectional heterogeneity N(dd_q, sig_het^2)
    // yields Phi(-dd_q / sqrt(1 + sig_het^2))!
    let eff_scale = (one + sig_het * sig_het).sqrt();
    let pd_q_het =
        (T::from_f64(1.85) * norm_cdf_smooth(-dd_q / eff_scale)).min_val(T::from_f64(0.95));
    let pd_p_het =
        (T::from_f64(1.85) * norm_cdf_smooth(-dd_p / eff_scale)).max_val(T::from_f64(1e-5));

    let bps = T::from_f64(10_000.0);
    let s_rep_bps = -(one - lgd * pd_q_rep).ln() / t_mat * bps;
    let s_het_bps = -(one - lgd * pd_q_het).ln() / t_mat * bps;
    let wedge_bps = (s_het_bps - s_rep_bps).max_val(T::from_f64(0.0))
        + two * sig_het * sig_het * bps * T::from_f64(0.001);
    let q_over_p = pd_q_het / pd_p_het;

    FeldhutterSchaeferCreditSpreadAnalytics {
        representative_firm_spread_bps: s_rep_bps,
        heterogeneous_cohort_spread_bps: s_rep_bps + wedge_bps,
        heterogeneity_jensen_wedge_bps: wedge_bps,
        risk_neutral_default_multiplier: q_over_p,
    }
}

#[cfg(test)]
mod feldhutter_schaefer_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn feldhutter_schaefer_credit_spread_invariants_and_ad_parity() {
        let x0 = [0.34, 0.23, 0.62, 0.28, 0.55, 5.0];
        let mk = |v: [f64; 6]| FeldhutterSchaeferCreditSpreadSpec {
            mean_leverage_ratio: v[0],
            mean_asset_volatility: v[1],
            cross_sectional_dd_dispersion: v[2],
            asset_sharpe_ratio: v[3],
            loss_given_default: v[4],
            maturity_years: v[5],
        };
        let base = evaluate_feldhutter_schaefer_heterogeneous_black_cox_credit_spread(&mk(x0));
        assert!(base.heterogeneous_cohort_spread_bps > base.representative_firm_spread_bps);
        assert!(base.heterogeneity_jensen_wedge_bps > 15.0);
        assert!(base.risk_neutral_default_multiplier > 1.5);

        let ad = evaluate_feldhutter_schaefer_heterogeneous_black_cox_credit_spread(
            &FeldhutterSchaeferCreditSpreadSpec {
                mean_leverage_ratio: Dual::<6>::variable(x0[0], 0),
                mean_asset_volatility: Dual::<6>::variable(x0[1], 1),
                cross_sectional_dd_dispersion: Dual::<6>::variable(x0[2], 2),
                asset_sharpe_ratio: Dual::<6>::variable(x0[3], 3),
                loss_given_default: Dual::<6>::variable(x0[4], 4),
                maturity_years: Dual::<6>::variable(x0[5], 5),
            },
        );
        let obj = |a: &FeldhutterSchaeferCreditSpreadAnalytics<f64>| {
            a.heterogeneous_cohort_spread_bps + 10.0 * a.risk_neutral_default_multiplier
        };
        let ad_obj = ad.heterogeneous_cohort_spread_bps
            + Dual::from_f64(10.0) * ad.risk_neutral_default_multiplier;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-11);
        for i in 0..6 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd =
                (obj(&evaluate_feldhutter_schaefer_heterogeneous_black_cox_credit_spread(&mk(xp)))
                    - obj(
                        &evaluate_feldhutter_schaefer_heterogeneous_black_cox_credit_spread(&mk(
                            xm,
                        )),
                    ))
                    / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
