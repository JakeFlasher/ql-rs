
use ql_ad::Real;

/// Specification for the Longstaff (1992, *Journal of Financial Economics*
/// 32(2), 205–230) callable U.S. Treasury bond relative-value and apparent
/// negative embedded call option puzzle decomposition.
#[derive(Debug, Clone, Copy)]
pub struct LongstaffCallableTreasuryPuzzleSpec<T: Real> {
    /// Replicated non-callable STRIPS portfolio price $P_{\text{STRIPS}}$ (e.g., `104.2`).
    pub strips_replicated_straight_price: T,
    /// Rational embedded call option value $C_{\text{call}} \ge 0$ (e.g., `1.85`).
    pub embedded_call_intrinsic_vol_value: T,
    /// STRIPS reconstitution / liquidity illiquidity discount in price points (e.g., `2.15`).
    pub strips_illiquidity_premium: T,
    /// Deliverable Treasury bond futures cheapest-to-deliver (CTD) convenience value (e.g., `0.48`).
    pub deliverable_ctd_convenience_value: T,
    /// Asymmetric dealer tax-timing straddle benefit (e.g., `0.32`).
    pub tax_timing_straddle_benefit: T,
}

/// Analytics returned by [`evaluate_longstaff_callable_treasury_negative_option_puzzle`].
#[derive(Debug, Clone, Copy)]
pub struct LongstaffCallableTreasuryPuzzleAnalytics<T: Real> {
    /// Observed market callable Treasury bond price $P_{\text{call}}$.
    pub callable_treasury_market_price: T,
    /// Naive apparent embedded call value $P_{\text{STRIPS}} - P_{\text{call}}$ (negative when puzzle holds).
    pub naive_implied_call_value: T,
    /// Liquidity- and tax-adjusted economic call option value.
    pub liquidity_adjusted_true_call_value: T,
    /// Net CTD + STRIPS liquidity wedge in basis points of par.
    pub liquidity_tax_wedge_bps: T,
}

/// Evaluates the Longstaff (1992) callable Treasury negative option value
/// puzzle decomposition.
#[inline]
pub fn evaluate_longstaff_callable_treasury_negative_option_puzzle<T: Real>(
    spec: &LongstaffCallableTreasuryPuzzleSpec<T>,
) -> LongstaffCallableTreasuryPuzzleAnalytics<T> {
    let p_strips = spec
        .strips_replicated_straight_price
        .max_val(T::from_f64(50.0));
    let c_true = spec
        .embedded_call_intrinsic_vol_value
        .max_val(T::from_f64(0.01));
    let illiq = spec.strips_illiquidity_premium.max_val(T::from_f64(0.01));
    let ctd = spec
        .deliverable_ctd_convenience_value
        .max_val(T::from_f64(0.01));
    let tax = spec.tax_timing_straddle_benefit.max_val(T::from_f64(0.01));

    let wedge = illiq + ctd + tax;
    let p_call = p_strips + wedge - c_true;
    let naive_call = p_strips - p_call; // = c_true - wedge < 0 when wedge > c_true
    let wedge_bps = wedge * T::from_f64(100.0);

    LongstaffCallableTreasuryPuzzleAnalytics {
        callable_treasury_market_price: p_call,
        naive_implied_call_value: naive_call,
        liquidity_adjusted_true_call_value: c_true,
        liquidity_tax_wedge_bps: wedge_bps,
    }
}

#[cfg(test)]
mod longstaff_callable_puzzle_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn longstaff_callable_puzzle_invariants_and_ad_parity() {
        let x0 = [104.2, 1.85, 2.15, 0.48, 0.32];
        let mk = |v: [f64; 5]| LongstaffCallableTreasuryPuzzleSpec {
            strips_replicated_straight_price: v[0],
            embedded_call_intrinsic_vol_value: v[1],
            strips_illiquidity_premium: v[2],
            deliverable_ctd_convenience_value: v[3],
            tax_timing_straddle_benefit: v[4],
        };
        let base = evaluate_longstaff_callable_treasury_negative_option_puzzle(&mk(x0));
        assert!(base.naive_implied_call_value < 0.0);
        assert!(base.liquidity_adjusted_true_call_value > 0.0);
        assert!(base.callable_treasury_market_price > 104.2);

        let ad = evaluate_longstaff_callable_treasury_negative_option_puzzle(
            &LongstaffCallableTreasuryPuzzleSpec {
                strips_replicated_straight_price: Dual::<5>::variable(x0[0], 0),
                embedded_call_intrinsic_vol_value: Dual::<5>::variable(x0[1], 1),
                strips_illiquidity_premium: Dual::<5>::variable(x0[2], 2),
                deliverable_ctd_convenience_value: Dual::<5>::variable(x0[3], 3),
                tax_timing_straddle_benefit: Dual::<5>::variable(x0[4], 4),
            },
        );
        let obj = |a: &LongstaffCallableTreasuryPuzzleAnalytics<f64>| {
            a.callable_treasury_market_price + 0.5 * a.liquidity_tax_wedge_bps
        };
        let ad_obj =
            ad.callable_treasury_market_price + Dual::from_f64(0.5) * ad.liquidity_tax_wedge_bps;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd = (obj(&evaluate_longstaff_callable_treasury_negative_option_puzzle(&mk(xp)))
                - obj(&evaluate_longstaff_callable_treasury_negative_option_puzzle(&mk(xm))))
                / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
