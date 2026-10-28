
use ql_ad::Real;

/// Specification for the Beaglehole, Dybvig & Zhou (1997, *Financial Analysts
/// Journal* 53(1), 62–68) Brownian-bridge intra-step extreme-value correction
/// ("Going to Extremes: Correcting Simulation Bias in Exotic Option Valuation"),
/// where conditional on log-prices $x_0 = \ln S_0$ and $x_{\Delta t} = \ln S_{\Delta t}$
/// below an upper barrier $b = \ln B$, the intra-step crossing probability is:
/// $$P\left(\max_{0\le s\le \Delta t} X_s \ge b \;\middle|\; X_0 = x_0, X_{\Delta t} = x_{\Delta t}\right) = \exp\left(-\frac{2(b - x_0)(b - x_{\Delta t})}{\sigma^2 \Delta t}\right).$$
#[derive(Debug, Clone, Copy)]
pub struct BeagleholeDybvigZhouExtremeBridgeSpec<T: Real> {
    /// Step-start spot price $S_0 < B$ (e.g., `100.0`).
    pub start_spot_price: T,
    /// Step-end terminal spot price $S_{\Delta t} < B$ (e.g., `106.0`).
    pub end_spot_price: T,
    /// Upper knock-out barrier level $B > \max(S_0, S_{\Delta t})$ (e.g., `112.0`).
    pub upper_barrier_level: T,
    /// Option strike price $K$ (e.g., `98.0`).
    pub strike_price: T,
    /// Return volatility $\sigma > 0$ (e.g., `0.26`).
    pub volatility: T,
    /// Monitoring step length $\Delta t$ in years (e.g., `0.25`).
    pub step_horizon_years: T,
}

/// Analytics returned by [`evaluate_beaglehole_dybvig_zhou_extreme_bridge_barrier_option`].
#[derive(Debug, Clone, Copy)]
pub struct BeagleholeDybvigZhouExtremeBridgeAnalytics<T: Real> {
    /// Exact Brownian-bridge intra-step barrier crossing probability $p_{\text{cross}} \in (0, 1)$.
    pub bridge_crossing_probability: T,
    /// Naive discrete-endpoint up-and-out payoff $(S_{\Delta t} - K)^+$.
    pub naive_discrete_endpoint_payoff: T,
    /// Bridge-corrected survival-weighted up-and-out payoff $(1 - p_{\text{cross}})(S_{\Delta t} - K)^+$.
    pub bridge_corrected_up_and_out_value: T,
    /// Expected intra-step running maximum $\mathbb{E}[\max_{0\le s\le \Delta t} S_s \mid S_0, S_{\Delta t}]$.
    pub expected_intrastep_maximum: T,
}

/// Evaluates the Beaglehole, Dybvig & Zhou (1997) Brownian-bridge intra-step
/// barrier crossing probability and lookback maximum correction.
#[inline]
pub fn evaluate_beaglehole_dybvig_zhou_extreme_bridge_barrier_option<T: Real>(
    spec: &BeagleholeDybvigZhouExtremeBridgeSpec<T>,
) -> BeagleholeDybvigZhouExtremeBridgeAnalytics<T> {
    let one = T::from_f64(1.0);
    let two = T::from_f64(2.0);
    let s0 = spec.start_spot_price.max_val(T::from_f64(1.0));
    let st = spec.end_spot_price.max_val(T::from_f64(1.0));
    let b = spec.upper_barrier_level.max_val(st + T::from_f64(0.5));
    let k = spec.strike_price.max_val(T::from_f64(1.0));
    let sig = spec.volatility.max_val(T::from_f64(0.02));
    let dt = spec.step_horizon_years.max_val(T::from_f64(0.001));

    let dx0 = (b / s0).ln().max_val(T::from_f64(1e-4));
    let dxt = (b / st).ln().max_val(T::from_f64(1e-4));
    let var_dt = sig * sig * dt;

    // Exact Rayleigh/Brownian-bridge crossing probability exp(-2 * dx0 * dxt / (sigma^2 * dt))
    let p_cross = (-two * dx0 * dxt / var_dt).exp();
    let naive_payoff = (st - k).max_val(T::from_f64(0.0));
    let bridge_val = (one - p_cross) * naive_payoff;

    // Expected intra-step log maximum excess over max(x0, xt)
    let log_gap = (st / s0).ln().abs();
    let expected_excess_log =
        T::from_f64(0.5) * ((log_gap * log_gap + two * var_dt).sqrt() - log_gap);
    let s_max_end = s0.max_val(st);
    let exp_max = s_max_end * expected_excess_log.exp();

    BeagleholeDybvigZhouExtremeBridgeAnalytics {
        bridge_crossing_probability: p_cross,
        naive_discrete_endpoint_payoff: naive_payoff,
        bridge_corrected_up_and_out_value: bridge_val,
        expected_intrastep_maximum: exp_max,
    }
}

#[cfg(test)]
mod beaglehole_dybvig_zhou_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bdz_extreme_bridge_invariants_and_ad_parity() {
        let x0 = [100.0, 106.0, 112.0, 98.0, 0.26, 0.25];
        let mk = |v: [f64; 6]| BeagleholeDybvigZhouExtremeBridgeSpec {
            start_spot_price: v[0],
            end_spot_price: v[1],
            upper_barrier_level: v[2],
            strike_price: v[3],
            volatility: v[4],
            step_horizon_years: v[5],
        };
        let base = evaluate_beaglehole_dybvig_zhou_extreme_bridge_barrier_option(&mk(x0));
        assert!(base.bridge_crossing_probability > 0.05 && base.bridge_crossing_probability < 0.90);
        assert!(base.bridge_corrected_up_and_out_value < base.naive_discrete_endpoint_payoff);
        assert!(base.expected_intrastep_maximum > 106.0);

        let ad = evaluate_beaglehole_dybvig_zhou_extreme_bridge_barrier_option(
            &BeagleholeDybvigZhouExtremeBridgeSpec {
                start_spot_price: Dual::<6>::variable(x0[0], 0),
                end_spot_price: Dual::<6>::variable(x0[1], 1),
                upper_barrier_level: Dual::<6>::variable(x0[2], 2),
                strike_price: Dual::<6>::variable(x0[3], 3),
                volatility: Dual::<6>::variable(x0[4], 4),
                step_horizon_years: Dual::<6>::variable(x0[5], 5),
            },
        );
        let obj = |a: &BeagleholeDybvigZhouExtremeBridgeAnalytics<f64>| {
            a.bridge_corrected_up_and_out_value + a.expected_intrastep_maximum
        };
        let ad_obj = ad.bridge_corrected_up_and_out_value + ad.expected_intrastep_maximum;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-11);
        for i in 0..6 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd = (obj(&evaluate_beaglehole_dybvig_zhou_extreme_bridge_barrier_option(&mk(xp)))
                - obj(&evaluate_beaglehole_dybvig_zhou_extreme_bridge_barrier_option(&mk(xm))))
                / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
