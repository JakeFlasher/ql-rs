
use ql_ad::Real;

/// Specification for the Schied & Schöneborn (2009, *Finance and Stochastics*
/// 13(2), 181–204) continuous-time optimal portfolio liquidation problem
/// under CARA / general utility and Almgren–Chriss temporary ($\eta$) and
/// permanent ($\gamma$) market impact.
#[derive(Debug, Clone, Copy)]
pub struct SchiedSchonebornCaraLiquidationSpec<T: Real> {
    /// Initial inventory $X_0$ to liquidate (e.g., `120.0`).
    pub initial_inventory: T,
    /// Absolute risk aversion parameter $A > 0$ (e.g., `0.018`).
    pub cara_risk_aversion: T,
    /// Fundamental asset price volatility $\sigma$ (e.g., `1.45`).
    pub asset_volatility: T,
    /// Temporary market impact coefficient $\eta > 0$ (e.g., `0.085`).
    pub temporary_impact_eta: T,
    /// Permanent market impact coefficient $\gamma \ge 0$ (e.g., `0.012`).
    pub permanent_impact_gamma: T,
    /// Liquidation horizon $T$ (e.g., `1.0`).
    pub horizon_time: T,
}

/// Analytics returned by [`evaluate_schied_schoneborn_cara_illiquid_liquidation`].
#[derive(Debug, Clone, Copy)]
pub struct SchiedSchonebornCaraLiquidationAnalytics<T: Real> {
    /// Characteristic CARA urgency decay rate $\kappa = \sqrt{A \sigma^2 / (2 \eta)}$.
    pub cara_urgency_rate_kappa: T,
    /// Initial optimal liquidation trading rate $v_0^* = -X_0 \kappa \coth(\kappa T)$.
    pub initial_liquidation_speed: T,
    /// Certainty-equivalent total execution shortfall (temporary + permanent + risk).
    pub certainty_equivalent_shortfall: T,
    /// Mid-horizon remaining inventory fraction $X^*(T/2) / X_0 = \sinh(\kappa T / 2) / \sinh(\kappa T)$.
    pub mid_horizon_inventory_fraction: T,
}

/// Evaluates the Schied & Schöneborn (2009) CARA-utility optimal liquidation
/// trajectory and certainty-equivalent execution shortfall.
#[inline]
pub fn evaluate_schied_schoneborn_cara_illiquid_liquidation<T: Real>(
    spec: &SchiedSchonebornCaraLiquidationSpec<T>,
) -> SchiedSchonebornCaraLiquidationAnalytics<T> {
    let half = T::from_f64(0.5);
    let x0 = spec.initial_inventory.max_val(T::from_f64(1.0));
    let a = spec.cara_risk_aversion.max_val(T::from_f64(1e-5));
    let sig = spec.asset_volatility.max_val(T::from_f64(0.05));
    let eta = spec.temporary_impact_eta.max_val(T::from_f64(1e-4));
    let gamma = spec.permanent_impact_gamma.max_val(T::from_f64(1e-5));
    let t_hor = spec.horizon_time.max_val(T::from_f64(0.10));

    let kappa = (half * a * sig * sig / eta).sqrt();
    let kt = kappa * t_hor;
    let sinh_kt = half * (kt.exp() - (-kt).exp());
    let cosh_kt = half * (kt.exp() + (-kt).exp());
    let coth_kt = cosh_kt / sinh_kt.max_val(T::from_f64(1e-6));

    let v0 = x0 * kappa * coth_kt;
    let perm_cost = half * gamma * x0 * x0;
    let temp_plus_risk_cost = eta * x0 * x0 * kappa * coth_kt;
    let ce_shortfall = perm_cost + temp_plus_risk_cost;

    let kt_half = half * kt;
    let sinh_half = half * (kt_half.exp() - (-kt_half).exp());
    let mid_frac = sinh_half / sinh_kt.max_val(T::from_f64(1e-6));

    SchiedSchonebornCaraLiquidationAnalytics {
        cara_urgency_rate_kappa: kappa,
        initial_liquidation_speed: v0,
        certainty_equivalent_shortfall: ce_shortfall,
        mid_horizon_inventory_fraction: mid_frac,
    }
}

#[cfg(test)]
mod schied_schoneborn_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn schied_schoneborn_cara_invariants_and_ad_parity() {
        let x0 = [120.0, 0.018, 1.45, 0.085, 0.012, 1.0];
        let mk = |v: [f64; 6]| SchiedSchonebornCaraLiquidationSpec {
            initial_inventory: v[0],
            cara_risk_aversion: v[1],
            asset_volatility: v[2],
            temporary_impact_eta: v[3],
            permanent_impact_gamma: v[4],
            horizon_time: v[5],
        };
        let base = evaluate_schied_schoneborn_cara_illiquid_liquidation(&mk(x0));
        assert!(base.cara_urgency_rate_kappa > 0.0);
        assert!(base.initial_liquidation_speed > 120.0);
        assert!(
            base.mid_horizon_inventory_fraction > 0.0 && base.mid_horizon_inventory_fraction < 0.5
        );

        let ad = evaluate_schied_schoneborn_cara_illiquid_liquidation(
            &SchiedSchonebornCaraLiquidationSpec {
                initial_inventory: Dual::<6>::variable(x0[0], 0),
                cara_risk_aversion: Dual::<6>::variable(x0[1], 1),
                asset_volatility: Dual::<6>::variable(x0[2], 2),
                temporary_impact_eta: Dual::<6>::variable(x0[3], 3),
                permanent_impact_gamma: Dual::<6>::variable(x0[4], 4),
                horizon_time: Dual::<6>::variable(x0[5], 5),
            },
        );
        let obj = |a: &SchiedSchonebornCaraLiquidationAnalytics<f64>| {
            a.certainty_equivalent_shortfall + 10.0 * a.mid_horizon_inventory_fraction
        };
        let ad_obj = ad.certainty_equivalent_shortfall
            + Dual::from_f64(10.0) * ad.mid_horizon_inventory_fraction;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-11);
        for i in 0..6 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd = (obj(&evaluate_schied_schoneborn_cara_illiquid_liquidation(&mk(
                xp,
            ))) - obj(&evaluate_schied_schoneborn_cara_illiquid_liquidation(&mk(
                xm,
            )))) / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
