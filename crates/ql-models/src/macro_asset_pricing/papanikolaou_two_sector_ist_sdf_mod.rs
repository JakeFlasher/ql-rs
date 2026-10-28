use ql_ad::Real;

/// Specification for the Papanikolaou (2011, *Journal of Political Economy*
/// 119(4), 639–685) two-sector general-equilibrium investment-specific
/// technology (IST) shock model separating capital-goods producers ($I$-sector)
/// from consumption-goods producers ($C$-sector).
#[derive(Debug, Clone, Copy)]
pub struct PapanikolaouTwoSectorIstSdfSpec<T: Real> {
    /// Investment-specific technology shock volatility $\sigma_z$ (e.g., `0.068`).
    pub ist_shock_volatility: T,
    /// Neutral consumption-sector productivity volatility $\sigma_a$ (e.g., `0.024`).
    pub neutral_productivity_volatility: T,
    /// Epstein–Zin relative risk aversion $\gamma$ (e.g., `8.5`).
    pub risk_aversion_gamma: T,
    /// Elasticity of intertemporal substitution $\psi < 1$ so positive IST shocks raise marginal utility and yield $\lambda_z < 0$ when $\gamma > 1/\psi$ (e.g., `0.35`).
    pub eis_psi: T,
    /// Growth-option intensity in consumption-sector firms $\theta_{\text{inv}}$ (e.g., `0.48`).
    pub investment_growth_option_beta: T,
}

/// Analytics returned by [`evaluate_papanikolaou_two_sector_investment_specific_sdf`].
#[derive(Debug, Clone, Copy)]
pub struct PapanikolaouTwoSectorIstSdfAnalytics<T: Real> {
    /// Negative market price of investment-specific technology risk $\lambda_z < 0$.
    pub ist_shock_risk_price: T,
    /// Positive market price of neutral productivity risk $\lambda_a > 0$.
    pub neutral_shock_risk_price: T,
    /// Investment-minus-consumption sector return spread (IMC portfolio) in bps.
    pub investment_minus_consumption_spread_bps: T,
    /// Implied value-minus-growth return premium from IST hedging in bps.
    pub value_minus_growth_ist_premium_bps: T,
}

/// Evaluates the Papanikolaou (2011) two-sector investment-specific
/// technology (IST) SDF and IMC / value-minus-growth spreads.
#[inline]
pub fn evaluate_papanikolaou_two_sector_investment_specific_sdf<T: Real>(
    spec: &PapanikolaouTwoSectorIstSdfSpec<T>,
) -> PapanikolaouTwoSectorIstSdfAnalytics<T> {
    let one = T::from_f64(1.0);
    let sig_z = spec.ist_shock_volatility.max_val(T::from_f64(0.005));
    let sig_a = spec
        .neutral_productivity_volatility
        .max_val(T::from_f64(0.002));
    let gamma = spec.risk_aversion_gamma.max_val(T::from_f64(1.5));
    let psi = spec
        .eis_psi
        .max_val(T::from_f64(0.10))
        .min_val(T::from_f64(0.90));
    let beta_inv = spec
        .investment_growth_option_beta
        .max_val(T::from_f64(0.05));

    // When EIS psi < 1 and gamma > 1/psi, households reallocate resources from C to I
    // after a positive IST shock, temporarily lowering C and raising marginal utility => lambda_z < 0
    let inv_psi = one / psi;
    let lambda_z =
        -(gamma - inv_psi).max_val(T::from_f64(0.5)) * (one - psi) * sig_z * T::from_f64(1.8);
    let lambda_a = gamma * sig_a * T::from_f64(1.4);

    let bps = T::from_f64(10_000.0);
    // Investment-sector firms load positively on IST shocks => earn negative IMC spread
    let imc_bps = (lambda_z * sig_z * (one + beta_inv) * T::from_f64(3.2)
        + lambda_a * sig_a * T::from_f64(0.25))
        * bps;
    // Value firms have low IST beta relative to growth firms => positive value-minus-growth premium
    let vmg_bps = (-lambda_z) * sig_z * beta_inv * T::from_f64(4.5) * bps;

    PapanikolaouTwoSectorIstSdfAnalytics {
        ist_shock_risk_price: lambda_z,
        neutral_shock_risk_price: lambda_a,
        investment_minus_consumption_spread_bps: imc_bps,
        value_minus_growth_ist_premium_bps: vmg_bps,
    }
}

#[cfg(test)]
mod papanikolaou_two_sector_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn papanikolaou_two_sector_ist_invariants_and_ad_parity() {
        let x0 = [0.068, 0.024, 8.5, 0.35, 0.48];
        let mk = |v: [f64; 5]| PapanikolaouTwoSectorIstSdfSpec {
            ist_shock_volatility: v[0],
            neutral_productivity_volatility: v[1],
            risk_aversion_gamma: v[2],
            eis_psi: v[3],
            investment_growth_option_beta: v[4],
        };
        let base = evaluate_papanikolaou_two_sector_investment_specific_sdf(&mk(x0));
        assert!(base.ist_shock_risk_price < 0.0);
        assert!(base.neutral_shock_risk_price > 0.0);
        assert!(base.investment_minus_consumption_spread_bps < 0.0);
        assert!(base.value_minus_growth_ist_premium_bps > 100.0);

        let ad = evaluate_papanikolaou_two_sector_investment_specific_sdf(
            &PapanikolaouTwoSectorIstSdfSpec {
                ist_shock_volatility: Dual::<5>::variable(x0[0], 0),
                neutral_productivity_volatility: Dual::<5>::variable(x0[1], 1),
                risk_aversion_gamma: Dual::<5>::variable(x0[2], 2),
                eis_psi: Dual::<5>::variable(x0[3], 3),
                investment_growth_option_beta: Dual::<5>::variable(x0[4], 4),
            },
        );
        let obj = |a: &PapanikolaouTwoSectorIstSdfAnalytics<f64>| {
            a.value_minus_growth_ist_premium_bps + a.investment_minus_consumption_spread_bps
        };
        let ad_obj =
            ad.value_minus_growth_ist_premium_bps + ad.investment_minus_consumption_spread_bps;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-11);
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd = (obj(&evaluate_papanikolaou_two_sector_investment_specific_sdf(
                &mk(xp),
            )) - obj(&evaluate_papanikolaou_two_sector_investment_specific_sdf(
                &mk(xm),
            ))) / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
