
use ql_ad::Real;

/// Specification for the Ready, Roussanov & Ward (2017, *Journal of
/// Monetary Economics* 85, 69–86) commodity-exporter vs. complex-goods
/// producer currency carry and trade-shipping friction model.
#[derive(Debug, Clone, Copy)]
pub struct ReadyRoussanovWardCommodityFxSpec<T: Real> {
    /// Net commodity-export specialization ratio $\iota_i \in (0, 1)$ (e.g., `0.72` for AUD/NOK).
    pub commodity_export_specialization: T,
    /// Global shipping / trade capacity utilization $u_{\text{ship}}$ (e.g., `0.68`).
    pub shipping_capacity_utilization: T,
    /// Risk aversion / consumption curvature $\gamma$ (e.g., `4.5`).
    pub risk_aversion_gamma: T,
    /// Global productivity shock volatility $\sigma_g$ (e.g., `0.024`).
    pub global_productivity_vol: T,
    /// Commodity supply shock volatility $\sigma_y$ (e.g., `0.032`).
    pub commodity_supply_vol: T,
}

/// Analytics returned by [`evaluate_ready_roussanov_ward_commodity_importer_exporter_fx`].
#[derive(Debug, Clone, Copy)]
pub struct ReadyRoussanovWardCommodityFxAnalytics<T: Real> {
    /// Endogenous real interest rate differential $r_{\text{comm}} - r_{\text{manuf}}$ in bps.
    pub real_interest_rate_differential_bps: T,
    /// Commodity-vs-manufactured currency carry risk premium in bps.
    pub commodity_currency_carry_premium_bps: T,
    /// Safe-haven precautionary savings yield compression of the manufactured-goods producer in bps.
    pub safe_haven_precautionary_discount_bps: T,
    /// Implied real exchange rate terms-of-trade beta.
    pub terms_of_trade_fx_beta: T,
}

/// Evaluates the Ready, Roussanov & Ward (2017) specialization-based currency
/// pricing model explaining why commodity exporters have high interest rates
/// and positive carry returns while manufactured-goods exporters act as safe havens.
#[inline]
pub fn evaluate_ready_roussanov_ward_commodity_importer_exporter_fx<T: Real>(
    spec: &ReadyRoussanovWardCommodityFxSpec<T>,
) -> ReadyRoussanovWardCommodityFxAnalytics<T> {
    let one = T::from_f64(1.0);
    let bps = T::from_f64(10_000.0);
    let iota = spec
        .commodity_export_specialization
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.98));
    let u_ship = spec
        .shipping_capacity_utilization
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.98));
    let gamma = spec.risk_aversion_gamma.max_val(T::from_f64(0.5));
    let sig_g = spec.global_productivity_vol.max_val(T::from_f64(0.002));
    let sig_y = spec.commodity_supply_vol.max_val(T::from_f64(0.002));

    let tot_beta = iota * (one + T::from_f64(0.85) * u_ship);
    let prec_manuf = T::from_f64(0.5)
        * gamma
        * (gamma + one)
        * (sig_g * sig_g * (one + u_ship) + T::from_f64(0.3) * sig_y * sig_y);
    let prec_comm =
        T::from_f64(0.5) * gamma * (gamma + one) * sig_y * sig_y * (one - T::from_f64(0.55) * iota);
    let rate_diff_bps = bps * (prec_manuf - prec_comm);
    let carry_prem_bps =
        bps * gamma * tot_beta * (sig_g * sig_g + T::from_f64(0.4) * sig_y * sig_y);
    let safe_haven_bps = bps * prec_manuf;

    ReadyRoussanovWardCommodityFxAnalytics {
        real_interest_rate_differential_bps: rate_diff_bps,
        commodity_currency_carry_premium_bps: carry_prem_bps,
        safe_haven_precautionary_discount_bps: safe_haven_bps,
        terms_of_trade_fx_beta: tot_beta,
    }
}

#[cfg(test)]
mod ready_roussanov_ward_commodity_fx_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn rrw_commodity_fx_invariants_and_ad_parity() {
        let x0 = [0.72, 0.68, 4.5, 0.024, 0.032];
        let mk = |v: [f64; 5]| ReadyRoussanovWardCommodityFxSpec {
            commodity_export_specialization: v[0],
            shipping_capacity_utilization: v[1],
            risk_aversion_gamma: v[2],
            global_productivity_vol: v[3],
            commodity_supply_vol: v[4],
        };
        let base = evaluate_ready_roussanov_ward_commodity_importer_exporter_fx(&mk(x0));
        assert!(base.real_interest_rate_differential_bps > 20.0);
        assert!(base.commodity_currency_carry_premium_bps > 15.0);
        assert!(base.terms_of_trade_fx_beta > x0[0]);

        let ad = evaluate_ready_roussanov_ward_commodity_importer_exporter_fx(
            &ReadyRoussanovWardCommodityFxSpec {
                commodity_export_specialization: Dual::<5>::variable(x0[0], 0),
                shipping_capacity_utilization: Dual::<5>::variable(x0[1], 1),
                risk_aversion_gamma: Dual::<5>::variable(x0[2], 2),
                global_productivity_vol: Dual::<5>::variable(x0[3], 3),
                commodity_supply_vol: Dual::<5>::variable(x0[4], 4),
            },
        );
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-13);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fp = evaluate_ready_roussanov_ward_commodity_importer_exporter_fx(&mk(xp));
            let fm = evaluate_ready_roussanov_ward_commodity_importer_exporter_fx(&mk(xm));
            let fd = (fp.commodity_currency_carry_premium_bps
                - fm.commodity_currency_carry_premium_bps)
                / (2.0 * h);
            let d = ad.commodity_currency_carry_premium_bps.d[i];
            assert!(d.abs() > 1e-9, "zero derivative at index {i}");
            assert!((d - fd).abs() < 1e-4, "mismatch at {i}: ad={d} fd={fd}");
        }
    }
}
