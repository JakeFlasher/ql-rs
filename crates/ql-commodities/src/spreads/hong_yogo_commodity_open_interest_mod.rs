
use ql_ad::Real;

/// Specification for the Hong & Yogo (2012, *Journal of Financial Economics*
/// 105(3), 473–490) aggregate commodity futures open-interest growth model
/// predicting commodity returns, inflation, and bond excess returns.
#[derive(Debug, Clone, Copy)]
pub struct HongYogoCommodityOpenInterestSpec<T: Real> {
    /// Aggregate 12-month log open-interest dollar growth $\Delta \ln OI_t$ (e.g., `0.14`).
    pub open_interest_dollar_growth: T,
    /// Aggregate commodity basis (convenience yield minus interest) $b_t$ (e.g., `0.032`).
    pub aggregate_commodity_basis: T,
    /// Macro industrial production growth indicator $g_{\text{IP}}$ (e.g., `0.026`).
    pub industrial_production_growth: T,
    /// Short-rate yield spread $y_{10} - y_1$ (decimal, e.g., `0.015`).
    pub yield_curve_slope: T,
    /// Open-interest return predictive coefficient $\beta_{OI}$ in bps (e.g., `620.0`).
    pub open_interest_predictive_beta_bps: T,
}

/// Analytics returned by [`evaluate_hong_yogo_commodity_open_interest_predictability`].
#[derive(Debug, Clone, Copy)]
pub struct HongYogoCommodityOpenInterestAnalytics<T: Real> {
    /// Open-interest-driven expected commodity excess return in basis points.
    pub expected_commodity_return_bps: T,
    /// Implied expected inflation shock in basis points.
    pub implied_inflation_forecast_bps: T,
    /// Implied negative bond excess return forecast in basis points (rising OI forecasts lower bond returns).
    pub implied_bond_excess_return_bps: T,
    /// Composite open-interest macro activity index.
    pub composite_activity_index: T,
}

/// Evaluates the Hong & Yogo (2012) commodity market open-interest
/// predictability model across commodity, inflation, and Treasury markets.
#[inline]
pub fn evaluate_hong_yogo_commodity_open_interest_predictability<T: Real>(
    spec: &HongYogoCommodityOpenInterestSpec<T>,
) -> HongYogoCommodityOpenInterestAnalytics<T> {
    let oi_g = spec.open_interest_dollar_growth;
    let basis = spec.aggregate_commodity_basis;
    let ip_g = spec.industrial_production_growth;
    let y_slope = spec.yield_curve_slope;
    let beta_oi = spec
        .open_interest_predictive_beta_bps
        .max_val(T::from_f64(50.0));

    let activity_idx =
        T::from_f64(0.55) * oi_g + T::from_f64(0.30) * basis + T::from_f64(0.15) * ip_g;
    let comm_ret_bps = beta_oi * oi_g + T::from_f64(380.0) * basis + T::from_f64(210.0) * ip_g
        - T::from_f64(120.0) * y_slope;
    let infl_bps = T::from_f64(180.0) * activity_idx + T::from_f64(90.0) * y_slope;
    let bond_ret_bps = T::from_f64(240.0) * y_slope - T::from_f64(0.45) * beta_oi * oi_g;

    HongYogoCommodityOpenInterestAnalytics {
        expected_commodity_return_bps: comm_ret_bps,
        implied_inflation_forecast_bps: infl_bps,
        implied_bond_excess_return_bps: bond_ret_bps,
        composite_activity_index: activity_idx,
    }
}

#[cfg(test)]
mod hong_yogo_commodity_open_interest_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn hong_yogo_open_interest_invariants_and_ad_parity() {
        let x0 = [0.14, 0.032, 0.026, 0.015, 620.0];
        let mk = |v: [f64; 5]| HongYogoCommodityOpenInterestSpec {
            open_interest_dollar_growth: v[0],
            aggregate_commodity_basis: v[1],
            industrial_production_growth: v[2],
            yield_curve_slope: v[3],
            open_interest_predictive_beta_bps: v[4],
        };
        let base = evaluate_hong_yogo_commodity_open_interest_predictability(&mk(x0));
        assert!(base.expected_commodity_return_bps > 90.0);
        assert!(base.implied_inflation_forecast_bps > 15.0);
        assert!(base.composite_activity_index > 0.08);

        let ad = evaluate_hong_yogo_commodity_open_interest_predictability(
            &HongYogoCommodityOpenInterestSpec {
                open_interest_dollar_growth: Dual::<5>::variable(x0[0], 0),
                aggregate_commodity_basis: Dual::<5>::variable(x0[1], 1),
                industrial_production_growth: Dual::<5>::variable(x0[2], 2),
                yield_curve_slope: Dual::<5>::variable(x0[3], 3),
                open_interest_predictive_beta_bps: Dual::<5>::variable(x0[4], 4),
            },
        );
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-13);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fp = evaluate_hong_yogo_commodity_open_interest_predictability(&mk(xp));
            let fm = evaluate_hong_yogo_commodity_open_interest_predictability(&mk(xm));
            let fd =
                (fp.expected_commodity_return_bps - fm.expected_commodity_return_bps) / (2.0 * h);
            let d = ad.expected_commodity_return_bps.d[i];
            assert!(d.abs() > 1e-9, "zero derivative at index {i}");
            assert!((d - fd).abs() < 1e-4, "mismatch at {i}: ad={d} fd={fd}");
        }
    }
}
