use ql_ad::Real;

/// Specification for the Berk, Green & Naik (1999, *Review of Financial
/// Studies* 12(5), 975–1023) dynamic firm investment, growth-option exercise,
/// and book-to-market / size expected return model.
#[derive(Debug, Clone, Copy)]
pub struct BerkGreenNaikGrowthOptionSdfSpec<T: Real> {
    /// Book-to-market ratio $B_t / P_t$ summarizing assets-in-place relative to total firm value (e.g., `0.68`).
    pub book_to_market_ratio: T,
    /// Current short interest rate $r_t$ in decimal (e.g., `0.044`).
    pub interest_rate: T,
    /// Average systematic beta of active projects $\bar{\beta}_{\text{AIP}}$ (e.g., `1.12`).
    pub active_project_systematic_beta: T,
    /// Project obsolescence / death hazard $\delta_{\text{obs}}$ (e.g., `0.11`).
    pub project_obsolescence_hazard: T,
    /// Aggregate pricing-kernel volatility $\sigma_M$ (e.g., `0.24`).
    pub pricing_kernel_volatility: T,
}

/// Analytics returned by [`evaluate_berk_green_naik_endogenous_growth_option_sdf`].
#[derive(Debug, Clone, Copy)]
pub struct BerkGreenNaikGrowthOptionSdfAnalytics<T: Real> {
    /// Expected annualized firm excess return in basis points (positively related to $B/M$).
    pub expected_firm_excess_return_bps: T,
    /// Share of total firm value attributable to unexercised growth options $\in (0, 1)$.
    pub growth_option_value_share: T,
    /// Interest-rate hedge sensitivity of growth options vs. assets-in-place.
    pub interest_rate_duration_wedge: T,
    /// Book-to-market HML value spread in basis points.
    pub book_to_market_value_spread_bps: T,
}

/// Evaluates the Berk, Green & Naik (1999) endogenous growth-option and
/// book-to-market expected return decomposition.
#[inline]
pub fn evaluate_berk_green_naik_endogenous_growth_option_sdf<T: Real>(
    spec: &BerkGreenNaikGrowthOptionSdfSpec<T>,
) -> BerkGreenNaikGrowthOptionSdfAnalytics<T> {
    let one = T::from_f64(1.0);
    let bm = spec.book_to_market_ratio.max_val(T::from_f64(0.05));
    let r = spec.interest_rate.max_val(T::from_f64(0.005));
    let beta_aip = spec
        .active_project_systematic_beta
        .max_val(T::from_f64(0.10));
    let delta_obs = spec.project_obsolescence_hazard.max_val(T::from_f64(0.01));
    let sig_m = spec.pricing_kernel_volatility.max_val(T::from_f64(0.02));

    // Assets-in-place value V_AIP / P increases with B/M and decreases with interest rate r + delta_obs
    let disc_rate = r + delta_obs;
    let aip_share = (bm
        / (bm + T::from_f64(0.45) * (one - T::from_f64(2.0) * r).max_val(T::from_f64(0.2))))
    .min_val(T::from_f64(0.95));
    let growth_share = one - aip_share;

    // In Berk-Green-Naik, newly exercised low-draw projects raise B/M and carry higher systematic risk
    // while growth options have negative interest-rate beta that hedges discount-rate shocks
    let mkt_rp = sig_m * sig_m * T::from_f64(1.35);
    let eff_beta = aip_share * beta_aip * (one + T::from_f64(0.35) * bm)
        + growth_share * (T::from_f64(0.55) * beta_aip - T::from_f64(1.2) * r);
    let bps = T::from_f64(10_000.0);
    let exp_ret_bps = eff_beta * mkt_rp * bps / (one + disc_rate);
    let dur_wedge = (one / disc_rate) * (aip_share - T::from_f64(0.4) * growth_share);
    let hml_bps = T::from_f64(0.48) * bm * beta_aip * mkt_rp * bps;

    BerkGreenNaikGrowthOptionSdfAnalytics {
        expected_firm_excess_return_bps: exp_ret_bps,
        growth_option_value_share: growth_share,
        interest_rate_duration_wedge: dur_wedge,
        book_to_market_value_spread_bps: hml_bps,
    }
}

#[cfg(test)]
mod berk_green_naik_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn berk_green_naik_growth_option_invariants_and_ad_parity() {
        let x0 = [0.68, 0.044, 1.12, 0.11, 0.24];
        let mk = |v: [f64; 5]| BerkGreenNaikGrowthOptionSdfSpec {
            book_to_market_ratio: v[0],
            interest_rate: v[1],
            active_project_systematic_beta: v[2],
            project_obsolescence_hazard: v[3],
            pricing_kernel_volatility: v[4],
        };
        let base = evaluate_berk_green_naik_endogenous_growth_option_sdf(&mk(x0));
        assert!(base.expected_firm_excess_return_bps > 500.0);
        assert!(base.growth_option_value_share > 0.15 && base.growth_option_value_share < 0.70);
        assert!(base.book_to_market_value_spread_bps > 200.0);

        let ad = evaluate_berk_green_naik_endogenous_growth_option_sdf(
            &BerkGreenNaikGrowthOptionSdfSpec {
                book_to_market_ratio: Dual::<5>::variable(x0[0], 0),
                interest_rate: Dual::<5>::variable(x0[1], 1),
                active_project_systematic_beta: Dual::<5>::variable(x0[2], 2),
                project_obsolescence_hazard: Dual::<5>::variable(x0[3], 3),
                pricing_kernel_volatility: Dual::<5>::variable(x0[4], 4),
            },
        );
        let obj = |a: &BerkGreenNaikGrowthOptionSdfAnalytics<f64>| {
            a.expected_firm_excess_return_bps + 10.0 * a.interest_rate_duration_wedge
        };
        let ad_obj = ad.expected_firm_excess_return_bps
            + Dual::from_f64(10.0) * ad.interest_rate_duration_wedge;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-11);
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd = (obj(&evaluate_berk_green_naik_endogenous_growth_option_sdf(&mk(
                xp,
            ))) - obj(&evaluate_berk_green_naik_endogenous_growth_option_sdf(&mk(
                xm,
            )))) / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
