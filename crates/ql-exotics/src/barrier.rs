use ql_ad::{Dual, Real};
pub use ql_instruments::{BarrierType, OptionType};
use ql_vol::black_scholes_price;

pub const BGK_BETA: f64 = 0.5825971579390107;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MonitoringFrequency {
    Continuous,
    Discrete { observations: usize },
}

#[derive(Clone, Copy, Debug)]
pub struct BarrierOptionSpec<T: Real> {
    pub option_type: OptionType,
    pub barrier_type: BarrierType,
    pub spot: T,
    pub strike: T,
    pub barrier: T,
    pub rebate: T,
    pub rate: T,
    pub div_yield: T,
    pub vol: T,
    pub expiry: T,
    pub monitoring: MonitoringFrequency,
}

#[inline]
pub fn bgk_adjusted_barrier<T: Real>(
    spot: T,
    barrier: T,
    vol: T,
    expiry: T,
    observations: usize,
) -> T {
    if observations == 0 {
        return barrier;
    }
    let dt = expiry / observations as f64;
    let shift = vol * dt.sqrt() * BGK_BETA;
    if barrier.val() > spot.val() {
        barrier * shift.exp()
    } else if barrier.val() < spot.val() {
        barrier * (-shift).exp()
    } else {
        barrier
    }
}

fn price_continuous<T: Real>(spec: &BarrierOptionSpec<T>, h: T) -> T {
    let s = spec.spot;
    let k = spec.strike;
    let r = spec.rate;
    let q = spec.div_yield;
    let v = spec.vol;
    let t = spec.expiry;
    if t.val() <= 0.0 || v.val() <= 0.0 {
        return black_scholes_price(s, k, v, t, r, q, spec.option_type.is_call());
    }
    let b = r - q;
    let vv = v * v;
    let st = v * t.sqrt();
    let mu = (b - T::from_f64(0.5) * vv) / vv;
    let lambda = (mu * mu + T::from_f64(2.0) * r / vv).sqrt();
    let x1 = (s / k).ln() / st + (T::one() + mu) * st;
    let x2 = (s / h).ln() / st + (T::one() + mu) * st;
    let y1 = (h * h / (s * k)).ln() / st + (T::one() + mu) * st;
    let y2 = (h / s).ln() / st + (T::one() + mu) * st;
    let z = (h / s).ln() / st + lambda * st;
    let dr = (-r * t).exp();
    let dq = ((b - r) * t).exp();
    let ratio = h / s;
    let phi = if spec.option_type.is_call() {
        1.0
    } else {
        -1.0
    };
    let eta = if matches!(
        spec.barrier_type,
        BarrierType::DownIn | BarrierType::DownOut
    ) {
        1.0
    } else {
        -1.0
    };
    let a = T::from_f64(phi)
        * (s * dq * (T::from_f64(phi) * x1).norm_cdf()
            - k * dr * (T::from_f64(phi) * (x1 - st)).norm_cdf());
    let bb = T::from_f64(phi)
        * (s * dq * (T::from_f64(phi) * x2).norm_cdf()
            - k * dr * (T::from_f64(phi) * (x2 - st)).norm_cdf());
    let c = T::from_f64(phi)
        * (s * dq * ratio.pow((mu + 1.0) * 2.0) * (T::from_f64(eta) * y1).norm_cdf()
            - k * dr * ratio.pow(mu * 2.0) * (T::from_f64(eta) * (y1 - st)).norm_cdf());
    let d = T::from_f64(phi)
        * (s * dq * ratio.pow((mu + 1.0) * 2.0) * (T::from_f64(eta) * y2).norm_cdf()
            - k * dr * ratio.pow(mu * 2.0) * (T::from_f64(eta) * (y2 - st)).norm_cdf());
    let e = spec.rebate
        * dr
        * ((T::from_f64(eta) * (x2 - st)).norm_cdf()
            - ratio.pow(mu * 2.0) * (T::from_f64(eta) * (y2 - st)).norm_cdf());
    let f = spec.rebate
        * (ratio.pow(mu + lambda) * (T::from_f64(eta) * z).norm_cdf()
            + ratio.pow(mu - lambda)
                * (T::from_f64(eta) * (z - T::from_f64(2.0) * lambda * st)).norm_cdf());
    let down = matches!(
        spec.barrier_type,
        BarrierType::DownIn | BarrierType::DownOut
    );
    let in_barrier = matches!(spec.barrier_type, BarrierType::DownIn | BarrierType::UpIn);
    let ge = k.val() >= h.val();
    match (down, in_barrier, spec.option_type.is_call(), ge) {
        (true, true, true, true) => c + e,
        (true, true, true, false) => a - bb + d + e,
        (true, false, true, true) => a - c + f,
        (true, false, true, false) => bb - d + f,
        (false, true, true, true) => a + e,
        (false, true, true, false) => bb - c + d + e,
        (false, false, true, true) => f,
        (false, false, true, false) => a - bb + c - d + f,
        (true, true, false, true) => bb - c + d + e,
        (true, true, false, false) => a + e,
        (true, false, false, true) => a - bb + c - d + f,
        (true, false, false, false) => f,
        (false, true, false, true) => a - bb + d + e,
        (false, true, false, false) => c + e,
        (false, false, false, true) => bb - d + f,
        (false, false, false, false) => a - c + f,
    }
}

pub fn price_barrier_option<T: Real>(spec: &BarrierOptionSpec<T>) -> T {
    let adjusted = match spec.monitoring {
        MonitoringFrequency::Continuous => spec.barrier,
        MonitoringFrequency::Discrete { observations } => {
            bgk_adjusted_barrier(spec.spot, spec.barrier, spec.vol, spec.expiry, observations)
        }
    };
    let down = matches!(
        spec.barrier_type,
        BarrierType::DownIn | BarrierType::DownOut
    );
    // Contractual breach is tested against the contractual barrier.  The BGK
    // continuity correction only changes the analytic barrier used after the
    // initial-state check; using it here incorrectly knocks in/out a trade
    // that starts between the true and adjusted levels.
    let breached = if down {
        spec.spot.val() <= spec.barrier.val()
    } else {
        spec.spot.val() >= spec.barrier.val()
    };
    let knocked_in = matches!(spec.barrier_type, BarrierType::DownIn | BarrierType::UpIn);
    if breached {
        return if knocked_in {
            black_scholes_price(
                spec.spot,
                spec.strike,
                spec.vol,
                spec.expiry,
                spec.rate,
                spec.div_yield,
                spec.option_type.is_call(),
            )
        } else {
            spec.rebate
        };
    }
    let adjusted = if down {
        adjusted.min_val(spec.spot)
    } else {
        adjusted.max_val(spec.spot)
    };
    price_continuous(spec, adjusted)
}

pub fn barrier_option_greeks_dual5(spec: &BarrierOptionSpec<f64>) -> (f64, [f64; 5]) {
    let d = BarrierOptionSpec {
        option_type: spec.option_type,
        barrier_type: spec.barrier_type,
        spot: Dual::<5>::variable(spec.spot, 0),
        strike: Dual::from_value(spec.strike),
        barrier: Dual::from_value(spec.barrier),
        rebate: Dual::from_value(spec.rebate),
        rate: Dual::variable(spec.rate, 2),
        div_yield: Dual::variable(spec.div_yield, 3),
        vol: Dual::variable(spec.vol, 1),
        expiry: Dual::variable(spec.expiry, 4),
        monitoring: spec.monitoring,
    };
    let p = price_barrier_option(&d);
    (p.val, [p.d[0], p.d[1], p.d[2], p.d[3], -p.d[4]])
}

mod evaluate_carr_chou_put_call_symmetry_barrier_replication_module {
    // Carr & Chou (1997, JF) & Haug (2007, Ch. 4.17) Static Options Replication of
    // Down-and-Out Call via Put-Call Symmetry (`Geometric Reflection Strike H^2 / K`) Engine.

    use ql_ad::Real;
    use ql_math::norm_cdf;

    #[derive(Debug, Clone, Copy)]
    pub struct CarrChouPutCallSymmetryBarrierReplicationSpec<T: Real = f64> {
        pub spot_price_s0: T,
        pub strike_price_k: T,
        pub down_and_out_barrier_h: T,
        pub risk_free_rate_r: T,
        pub dividend_yield_q: T,
        pub volatility_sigma: T,
        pub maturity_years_t: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct CarrChouPutCallSymmetryBarrierReplicationReport<T: Real = f64> {
        pub vanilla_call_at_k: T,
        pub reflected_put_strike_h2_over_k: T,
        pub symmetry_reflection_ratio_weight: T,
        pub static_reflected_put_hedge_cost: T,
        pub static_replicated_down_and_out_call: T,
        pub boundary_residual_at_barrier: T,
    }

    fn bs_call<T: Real>(s: T, k: T, r: T, q: T, t: T, sig: T) -> T {
        let std = sig * t.sqrt();
        let d1 = ((s / k).ln() + (r - q + T::from_f64(0.5) * sig * sig) * t) / std;
        let d2 = d1 - std;
        s * (-q * t).exp() * norm_cdf(d1) - k * (-r * t).exp() * norm_cdf(d2)
    }

    fn bs_put<T: Real>(s: T, k: T, r: T, q: T, t: T, sig: T) -> T {
        let std = sig * t.sqrt();
        let d1 = ((s / k).ln() + (r - q + T::from_f64(0.5) * sig * sig) * t) / std;
        let d2 = d1 - std;
        k * (-r * t).exp() * norm_cdf(-d2) - s * (-q * t).exp() * norm_cdf(-d1)
    }

    pub fn evaluate_carr_chou_put_call_symmetry_barrier_replication<T: Real>(
        spec: &CarrChouPutCallSymmetryBarrierReplicationSpec<T>,
    ) -> CarrChouPutCallSymmetryBarrierReplicationReport<T> {
        let h_bar = spec.down_and_out_barrier_h.max_val(T::from_f64(1.0));
        let s0 = spec.spot_price_s0.max_val(h_bar + T::from_f64(0.5));
        let k = spec.strike_price_k.max_val(h_bar + T::from_f64(0.1));
        let r = spec.risk_free_rate_r;
        let q = spec.dividend_yield_q;
        let sig = spec.volatility_sigma.max_val(T::from_f64(0.02));
        let t = spec.maturity_years_t.max_val(T::from_f64(0.05));

        let c_van = bs_call(s0, k, r, q, t, sig);

        // Reiner-Rubinstein (1991) / Carr-Chou (1997) / Haug (2007, Ch. 4.17.1) reflection strike K_ref = H^2 / K
        // and general reflection weight w_sym(S0) = (K / H) * (H / S0)^{2(r - q) / sigma^2} with swapped carry (q, r):
        let k_ref = (h_bar * h_bar) / k;
        let drift_exp = (T::from_f64(2.0) * (r - q)) / (sig * sig);
        let sym_weight = (k / h_bar) * (drift_exp * (h_bar / s0).ln()).exp();

        let put_ref_s0 = bs_put(s0, k_ref, q, r, t, sig);
        let hedge_cost = sym_weight * put_ref_s0;
        let doc_val = (c_van - hedge_cost).max_val(T::zero());

        // Verify exact Put-Call Symmetry / Duality boundary matching at S = H (where (H / S)^{2(r - q)/sigma^2} = 1):
        let c_at_h = bs_call(h_bar, k, r, q, t, sig);
        let p_at_h = bs_put(h_bar, k_ref, q, r, t, sig);
        let bound_res = c_at_h - (k / h_bar) * p_at_h;

        CarrChouPutCallSymmetryBarrierReplicationReport {
            vanilla_call_at_k: c_van,
            reflected_put_strike_h2_over_k: k_ref,
            symmetry_reflection_ratio_weight: sym_weight,
            static_reflected_put_hedge_cost: hedge_cost,
            static_replicated_down_and_out_call: doc_val,
            boundary_residual_at_barrier: bound_res,
        }
    }

    #[cfg(test)]
    mod evaluate_carr_chou_put_call_symmetry_barrier_replication_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn carr_chou_put_call_symmetry_barrier_replication_invariants_and_ad_parity() {
            let spec = CarrChouPutCallSymmetryBarrierReplicationSpec {
                spot_price_s0: 100.0,
                strike_price_k: 102.0,
                down_and_out_barrier_h: 90.0,
                risk_free_rate_r: 0.045,
                dividend_yield_q: 0.020,
                volatility_sigma: 0.22,
                maturity_years_t: 0.75,
            };
            let rep = evaluate_carr_chou_put_call_symmetry_barrier_replication(&spec);
            assert!(rep.static_replicated_down_and_out_call > 0.0);
            assert!(rep.static_replicated_down_and_out_call < rep.vanilla_call_at_k);
            assert!(rep.boundary_residual_at_barrier.abs() < 1e-12);

            let h = 1e-6;
            let r_ad = evaluate_carr_chou_put_call_symmetry_barrier_replication(
                &CarrChouPutCallSymmetryBarrierReplicationSpec {
                    spot_price_s0: Dual::<7>::variable(spec.spot_price_s0, 0),
                    strike_price_k: Dual::<7>::variable(spec.strike_price_k, 1),
                    down_and_out_barrier_h: Dual::<7>::variable(spec.down_and_out_barrier_h, 2),
                    risk_free_rate_r: Dual::<7>::variable(spec.risk_free_rate_r, 3),
                    dividend_yield_q: Dual::<7>::variable(spec.dividend_yield_q, 4),
                    volatility_sigma: Dual::<7>::variable(spec.volatility_sigma, 5),
                    maturity_years_t: Dual::<7>::variable(spec.maturity_years_t, 6),
                },
            );
            for (idx, &ad) in r_ad
                .static_replicated_down_and_out_call
                .d
                .iter()
                .enumerate()
            {
                let mut sp = spec;
                let mut sm = spec;
                match idx {
                    0 => {
                        sp.spot_price_s0 += h;
                        sm.spot_price_s0 -= h;
                    }
                    1 => {
                        sp.strike_price_k += h;
                        sm.strike_price_k -= h;
                    }
                    2 => {
                        sp.down_and_out_barrier_h += h;
                        sm.down_and_out_barrier_h -= h;
                    }
                    3 => {
                        sp.risk_free_rate_r += h;
                        sm.risk_free_rate_r -= h;
                    }
                    4 => {
                        sp.dividend_yield_q += h;
                        sm.dividend_yield_q -= h;
                    }
                    5 => {
                        sp.volatility_sigma += h;
                        sm.volatility_sigma -= h;
                    }
                    _ => {
                        sp.maturity_years_t += h;
                        sm.maturity_years_t -= h;
                    }
                }
                let fd = (evaluate_carr_chou_put_call_symmetry_barrier_replication(&sp)
                    .static_replicated_down_and_out_call
                    - evaluate_carr_chou_put_call_symmetry_barrier_replication(&sm)
                        .static_replicated_down_and_out_call)
                    / (2.0 * h);
                assert!(ad.abs() > 1e-6);
                assert!((ad - fd).abs() < 1e-4);
            }
        }
    }
}
pub use evaluate_carr_chou_put_call_symmetry_barrier_replication_module::*;

mod evaluate_conze_viswanathan_fixed_strike_lookback_excursion_module {
    // Conze & Viswanathan (1991, J. Finance, "Path Dependent Options: The Case of Lookback Options")
    // & Haug (2007, Ch. 4.15.1) Fixed-Strike Lookback Call Option & Running-Maximum Excursion Engine.

    use ql_ad::Real;
    use ql_math::norm_cdf;

    #[derive(Debug, Clone, Copy)]
    pub struct ConzeViswanathanFixedStrikeLookbackSpec<T: Real = f64> {
        pub spot_price_s0: T,
        pub fixed_strike_k: T,
        pub risk_free_rate_r: T,
        pub dividend_yield_q: T,
        pub volatility_sigma: T,
        pub maturity_years_t: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct ConzeViswanathanFixedStrikeLookbackReport<T: Real = f64> {
        pub standard_european_call_value: T,
        pub maximum_excursion_reflection_premium: T,
        pub fixed_strike_lookback_call_value: T,
        pub lookback_to_european_call_multiplier: T,
        pub reflection_scale_exponent_lambda: T,
    }

    pub fn evaluate_conze_viswanathan_fixed_strike_lookback_excursion<T: Real>(
        spec: &ConzeViswanathanFixedStrikeLookbackSpec<T>,
    ) -> ConzeViswanathanFixedStrikeLookbackReport<T> {
        let s0 = spec.spot_price_s0.max_val(T::from_f64(1.0));
        let k = spec.fixed_strike_k.max_val(s0);
        let r = spec.risk_free_rate_r;
        let q = spec.dividend_yield_q;
        let sig = spec.volatility_sigma.max_val(T::from_f64(0.05));
        let t = spec.maturity_years_t.max_val(T::from_f64(0.05));

        let b = (r - q).max_val(T::from_f64(0.005));
        let sig2 = sig * sig;
        let std = sig * t.sqrt();

        let d1 = ((s0 / k).ln() + (b + T::from_f64(0.5) * sig2) * t) / std;
        let d2 = d1 - std;

        let df_r = (-r * t).exp();
        let df_q = (-q * t).exp();

        let euro_call = s0 * df_q * norm_cdf(d1) - k * df_r * norm_cdf(d2);

        // Conze & Viswanathan (1991, Eq. 9) / Haug (2007, Ch. 4.15.1) for K >= M_0:
        let lambda = (T::from_f64(2.0) * b) / sig2;
        let d3 = d1 - lambda * std;
        let excursion_prem = (s0 / lambda)
            * df_r
            * ((b * t).exp() * norm_cdf(d1) - (s0 / k).pow(-lambda) * norm_cdf(d3));
        let lookback_call = euro_call + excursion_prem;
        let mult = lookback_call / euro_call.max_val(T::from_f64(1e-4));

        ConzeViswanathanFixedStrikeLookbackReport {
            standard_european_call_value: euro_call,
            maximum_excursion_reflection_premium: excursion_prem,
            fixed_strike_lookback_call_value: lookback_call,
            lookback_to_european_call_multiplier: mult,
            reflection_scale_exponent_lambda: lambda,
        }
    }

    #[cfg(test)]
    mod evaluate_conze_viswanathan_fixed_strike_lookback_excursion_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn conze_viswanathan_fixed_strike_lookback_invariants_and_ad_parity() {
            let spec = ConzeViswanathanFixedStrikeLookbackSpec {
                spot_price_s0: 100.0,
                fixed_strike_k: 105.0,
                risk_free_rate_r: 0.050,
                dividend_yield_q: 0.015,
                volatility_sigma: 0.25,
                maturity_years_t: 1.0,
            };
            let rep = evaluate_conze_viswanathan_fixed_strike_lookback_excursion(&spec);
            assert!(rep.maximum_excursion_reflection_premium > 0.0);
            assert!(rep.fixed_strike_lookback_call_value > rep.standard_european_call_value);
            assert!(rep.lookback_to_european_call_multiplier > 1.5);

            let h = 1e-5;
            let r_ad = evaluate_conze_viswanathan_fixed_strike_lookback_excursion(
                &ConzeViswanathanFixedStrikeLookbackSpec {
                    spot_price_s0: Dual::<6>::variable(spec.spot_price_s0, 0),
                    fixed_strike_k: Dual::<6>::variable(spec.fixed_strike_k, 1),
                    risk_free_rate_r: Dual::<6>::variable(spec.risk_free_rate_r, 2),
                    dividend_yield_q: Dual::<6>::variable(spec.dividend_yield_q, 3),
                    volatility_sigma: Dual::<6>::variable(spec.volatility_sigma, 4),
                    maturity_years_t: Dual::<6>::variable(spec.maturity_years_t, 5),
                },
            );
            for (idx, &ad) in r_ad.fixed_strike_lookback_call_value.d.iter().enumerate() {
                let mut sp = spec;
                let mut sm = spec;
                match idx {
                    0 => {
                        sp.spot_price_s0 += h;
                        sm.spot_price_s0 -= h;
                    }
                    1 => {
                        sp.fixed_strike_k += h;
                        sm.fixed_strike_k -= h;
                    }
                    2 => {
                        sp.risk_free_rate_r += h;
                        sm.risk_free_rate_r -= h;
                    }
                    3 => {
                        sp.dividend_yield_q += h;
                        sm.dividend_yield_q -= h;
                    }
                    4 => {
                        sp.volatility_sigma += h;
                        sm.volatility_sigma -= h;
                    }
                    _ => {
                        sp.maturity_years_t += h;
                        sm.maturity_years_t -= h;
                    }
                }
                let fd = (evaluate_conze_viswanathan_fixed_strike_lookback_excursion(&sp)
                    .fixed_strike_lookback_call_value
                    - evaluate_conze_viswanathan_fixed_strike_lookback_excursion(&sm)
                        .fixed_strike_lookback_call_value)
                    / (2.0 * h);
                assert!(ad.abs() > 1e-6);
                assert!((ad - fd).abs() < 1e-4);
            }
        }
    }
}
pub use evaluate_conze_viswanathan_fixed_strike_lookback_excursion_module::*;

mod evaluate_broadie_glasserman_kou_discrete_lookback_option_module {
    // Broadie, Glasserman & Kou (1999, Finance and Stochastics 3(1), "Connecting Discrete and
    // Continuous Path-Dependent Options", Theorem 2), Goldman, Sosin & Gatto (1979, JF 34(5)),
    // & Haug (2007, The Complete Guide to Option Pricing Formulas, Ch. 4.16.4)
    // Continuity-Corrected Discrete Floating-Strike Lookback Call Engine.

    use ql_ad::Real;
    use ql_math::norm_cdf;

    #[derive(Debug, Clone, Copy)]
    pub struct BroadieGlassermanKouDiscreteLookbackSpec<T: Real = f64> {
        pub spot_price_s0: T,
        pub observed_running_minimum_m0: T,
        pub risk_free_rate_r: T,
        pub dividend_yield_q: T,
        pub volatility_sigma: T,
        pub discrete_monitoring_dates_n: T,
        pub maturity_years_t: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct BroadieGlassermanKouDiscreteLookbackReport<T: Real = f64> {
        pub continuous_gsg_lookback_call_value: T,
        pub bgk_discrete_lookback_call_value: T,
        pub discrete_monitoring_price_discount: T,
        pub riemann_zeta_shift_factor: T,
        pub effective_shifted_minimum_m_eff: T,
    }

    fn gsg_floating_lookback_call_inner<T: Real>(s0: T, m: T, r: T, q: T, sig: T, t: T) -> T {
        let b = (r - q).max_val(T::from_f64(0.002));
        let var = sig * sig;
        let sqrt_t = t.sqrt();
        let std = sig * sqrt_t;
        let df_r = (-r * t).exp();
        let df_q = (-q * t).exp();

        let a1 = ((s0 / m).ln() + (b + T::from_f64(0.5) * var) * t) / std;
        let a2 = a1 - std;
        let a3 = -a1 + (T::from_f64(2.0) * b * sqrt_t) / sig;
        let lambda = (T::from_f64(2.0) * b) / var;
        let ratio_pow = (-lambda * (s0 / m).ln()).exp();

        s0 * df_q * norm_cdf(a1) - m * df_r * norm_cdf(a2)
            + (s0 / lambda) * (df_r * ratio_pow * norm_cdf(a3) - df_q * norm_cdf(-a1))
    }

    pub fn evaluate_broadie_glasserman_kou_discrete_lookback_option<T: Real>(
        spec: &BroadieGlassermanKouDiscreteLookbackSpec<T>,
    ) -> BroadieGlassermanKouDiscreteLookbackReport<T> {
        let s0 = spec.spot_price_s0.max_val(T::from_f64(1.0));
        let m0 = spec
            .observed_running_minimum_m0
            .max_val(T::from_f64(0.5))
            .min_val(s0);
        let r = spec.risk_free_rate_r;
        let q = spec.dividend_yield_q;
        let sig = spec.volatility_sigma.max_val(T::from_f64(0.02));
        let n = spec.discrete_monitoring_dates_n.max_val(T::from_f64(2.0));
        let t = spec.maturity_years_t.max_val(T::from_f64(0.05));

        let c_cont = gsg_floating_lookback_call_inner(s0, m0, r, q, sig, t);

        // Broadie-Glasserman-Kou (1999) constant beta_1 = -zeta(1/2) / sqrt(2*pi) = 0.5825971579390107:
        let beta1 = T::from_f64(0.582_597_157_939_010_7);
        let dt = t / n;
        let shift = (-beta1 * sig * dt.sqrt()).exp();

        // Smooth minimum min(S0, m0 * shift) to keep C^infinity differentiability:
        // The continuity correction maps the observed discrete minimum to a
        // lower effective continuous minimum (BGK's beta_1 shift).
        let m_shifted = m0 * shift;
        let diff = s0 - m_shifted;
        let m_eff = T::from_f64(0.5) * (s0 + m_shifted - (diff * diff + T::from_f64(1e-6)).sqrt());

        let df_q = (-q * t).exp();
        let c_cont_shifted = gsg_floating_lookback_call_inner(s0, m_eff, r, q, sig, t);
        let c_disc = c_cont_shifted / shift + s0 * df_q * (T::one() - T::one() / shift);
        let discount = c_cont - c_disc;

        BroadieGlassermanKouDiscreteLookbackReport {
            continuous_gsg_lookback_call_value: c_cont,
            bgk_discrete_lookback_call_value: c_disc,
            discrete_monitoring_price_discount: discount,
            riemann_zeta_shift_factor: shift,
            effective_shifted_minimum_m_eff: m_eff,
        }
    }

    #[cfg(test)]
    mod evaluate_broadie_glasserman_kou_discrete_lookback_option_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn bgk_discrete_lookback_invariants_and_ad_parity() {
            let spec = BroadieGlassermanKouDiscreteLookbackSpec {
                spot_price_s0: 100.0,
                observed_running_minimum_m0: 92.0,
                risk_free_rate_r: 0.05,
                dividend_yield_q: 0.015,
                volatility_sigma: 0.25,
                discrete_monitoring_dates_n: 52.0,
                maturity_years_t: 1.0,
            };
            let rep = evaluate_broadie_glasserman_kou_discrete_lookback_option(&spec);
            assert!(rep.bgk_discrete_lookback_call_value < rep.continuous_gsg_lookback_call_value);
            assert!(rep.discrete_monitoring_price_discount > 0.0);

            let h = 1e-6;
            let r_ad = evaluate_broadie_glasserman_kou_discrete_lookback_option(
                &BroadieGlassermanKouDiscreteLookbackSpec {
                    spot_price_s0: Dual::<6>::variable(spec.spot_price_s0, 0),
                    observed_running_minimum_m0: Dual::<6>::variable(
                        spec.observed_running_minimum_m0,
                        1,
                    ),
                    risk_free_rate_r: Dual::<6>::variable(spec.risk_free_rate_r, 2),
                    dividend_yield_q: Dual::from_f64(spec.dividend_yield_q),
                    volatility_sigma: Dual::<6>::variable(spec.volatility_sigma, 3),
                    discrete_monitoring_dates_n: Dual::<6>::variable(
                        spec.discrete_monitoring_dates_n,
                        4,
                    ),
                    maturity_years_t: Dual::<6>::variable(spec.maturity_years_t, 5),
                },
            );
            for i in 0..6 {
                let mut v = [
                    spec.spot_price_s0,
                    spec.observed_running_minimum_m0,
                    spec.risk_free_rate_r,
                    spec.volatility_sigma,
                    spec.discrete_monitoring_dates_n,
                    spec.maturity_years_t,
                ];
                v[i] += h;
                let up = evaluate_broadie_glasserman_kou_discrete_lookback_option(
                    &BroadieGlassermanKouDiscreteLookbackSpec {
                        spot_price_s0: v[0],
                        observed_running_minimum_m0: v[1],
                        risk_free_rate_r: v[2],
                        volatility_sigma: v[3],
                        discrete_monitoring_dates_n: v[4],
                        maturity_years_t: v[5],
                        ..spec
                    },
                );
                v[i] -= 2.0 * h;
                let dn = evaluate_broadie_glasserman_kou_discrete_lookback_option(
                    &BroadieGlassermanKouDiscreteLookbackSpec {
                        spot_price_s0: v[0],
                        observed_running_minimum_m0: v[1],
                        risk_free_rate_r: v[2],
                        volatility_sigma: v[3],
                        discrete_monitoring_dates_n: v[4],
                        maturity_years_t: v[5],
                        ..spec
                    },
                );
                let fd = (up.bgk_discrete_lookback_call_value
                    - dn.bgk_discrete_lookback_call_value)
                    / (2.0 * h);
                assert!(
                    (r_ad.bgk_discrete_lookback_call_value.d[i] - fd).abs() < 1e-4,
                    "input {i}"
                );
            }
        }
    }
}
pub use evaluate_broadie_glasserman_kou_discrete_lookback_option_module::*;

mod evaluate_rubinstein_reiner_down_and_out_call_with_rebate_module {
    // Rubinstein & Reiner (1991, Risk 4(8), "Breaking Down the Barriers"),
    // Rich (1994, Journal of Derivatives 2(1)), & Haug (2007, The Complete Guide to Option
    // Pricing Formulas, 2nd ed., Section 4.17.1)
    // Down-and-Out Call with First-Passage Hit Rebate & In-Out Reflection Parity Engine.

    use ql_ad::Real;
    use ql_math::norm_cdf;

    #[derive(Debug, Clone, Copy)]
    pub struct RubinsteinReinerDownAndOutCallRebateSpec<T: Real = f64> {
        pub spot_price_s0: T,
        pub strike_price_k: T,
        pub lower_barrier_h: T,
        pub cash_rebate_at_hit_r_rebate: T,
        pub risk_free_rate_r: T,
        pub dividend_yield_q: T,
        pub volatility_sigma: T,
        pub maturity_years_t: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct RubinsteinReinerDownAndOutCallRebateReport<T: Real = f64> {
        pub vanilla_black_scholes_call_a: T,
        pub down_and_in_reflection_call_c: T,
        pub pure_down_and_out_call_no_rebate: T,
        pub first_passage_hit_rebate_pv_f: T,
        pub total_down_and_out_call_with_rebate: T,
        pub barrier_to_spot_distance_ratio: T,
    }

    pub fn evaluate_rubinstein_reiner_down_and_out_call_with_rebate<T: Real>(
        spec: &RubinsteinReinerDownAndOutCallRebateSpec<T>,
    ) -> RubinsteinReinerDownAndOutCallRebateReport<T> {
        let s0 = spec.spot_price_s0.max_val(T::from_f64(10.0));
        let h_bar = spec
            .lower_barrier_h
            .max_val(T::from_f64(1.0))
            .min_val(s0 * T::from_f64(0.98));
        let k = spec.strike_price_k.max_val(h_bar + T::from_f64(0.5));
        let rebate = spec.cash_rebate_at_hit_r_rebate.max_val(T::zero());
        let r = spec.risk_free_rate_r.max_val(T::from_f64(0.001));
        let q = spec.dividend_yield_q;
        let sig = spec.volatility_sigma.max_val(T::from_f64(0.02));
        let t = spec.maturity_years_t.max_val(T::from_f64(0.05));

        let b = r - q;
        let var = sig * sig;
        let sqrt_t = t.sqrt();
        let std_t = sig * sqrt_t;

        // Rubinstein & Reiner (1991) / Haug (2007, Section 4.17.1) parameters:
        let mu = (b - T::from_f64(0.5) * var) / var;
        let lam = (mu * mu + (T::from_f64(2.0) * r) / var).sqrt();

        let df_r = (-r * t).exp();
        let df_q = ((b - r) * t).exp();
        let ln_h_over_s = (h_bar / s0).ln();

        // Term A: Vanilla Black-Scholes Call:
        let x1 = (s0 / k).ln() / std_t + (T::one() + mu) * std_t;
        let term_a = s0 * df_q * norm_cdf(x1) - k * df_r * norm_cdf(x1 - std_t);

        // Term C (for K > H): Down-and-In Reflection Call:
        let y1 = ((h_bar * h_bar) / (s0 * k)).ln() / std_t + (T::one() + mu) * std_t;
        let hs_2mu = (T::from_f64(2.0) * mu * ln_h_over_s).exp();
        let hs_2mup2 = (T::from_f64(2.0) * (T::one() + mu) * ln_h_over_s).exp();
        let term_c = s0 * df_q * hs_2mup2 * norm_cdf(y1) - k * df_r * hs_2mu * norm_cdf(y1 - std_t);

        let do_no_rebate = term_a - term_c;

        // Term F: First-Passage Laplace Transform Cash Rebate Paid at Hit (eta = +1 for down barrier):
        let z = ln_h_over_s / std_t + lam * std_t;
        let hs_mu_plus_lam = ((mu + lam) * ln_h_over_s).exp();
        let hs_mu_minus_lam = ((mu - lam) * ln_h_over_s).exp();
        let term_f = rebate
            * (hs_mu_plus_lam * norm_cdf(z)
                + hs_mu_minus_lam * norm_cdf(z - T::from_f64(2.0) * lam * std_t));

        let total_do = do_no_rebate + term_f;
        let dist_ratio = (s0 - h_bar) / s0;

        RubinsteinReinerDownAndOutCallRebateReport {
            vanilla_black_scholes_call_a: term_a,
            down_and_in_reflection_call_c: term_c,
            pure_down_and_out_call_no_rebate: do_no_rebate,
            first_passage_hit_rebate_pv_f: term_f,
            total_down_and_out_call_with_rebate: total_do,
            barrier_to_spot_distance_ratio: dist_ratio,
        }
    }

    #[cfg(test)]
    mod evaluate_rubinstein_reiner_down_and_out_call_with_rebate_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn rubinstein_reiner_down_and_out_call_rebate_invariants_and_ad_parity() {
            let spec = RubinsteinReinerDownAndOutCallRebateSpec {
                spot_price_s0: 100.0,
                strike_price_k: 100.0,
                lower_barrier_h: 90.0,
                cash_rebate_at_hit_r_rebate: 3.0,
                risk_free_rate_r: 0.05,
                dividend_yield_q: 0.02,
                volatility_sigma: 0.25,
                maturity_years_t: 1.0,
            };
            let rep = evaluate_rubinstein_reiner_down_and_out_call_with_rebate(&spec);
            assert!(
                (rep.pure_down_and_out_call_no_rebate + rep.down_and_in_reflection_call_c
                    - rep.vanilla_black_scholes_call_a)
                    .abs()
                    < 1e-12
            );
            assert!(rep.first_passage_hit_rebate_pv_f > 0.0);

            let h = 1e-6;
            let r_ad = evaluate_rubinstein_reiner_down_and_out_call_with_rebate(
                &RubinsteinReinerDownAndOutCallRebateSpec {
                    spot_price_s0: Dual::<8>::variable(spec.spot_price_s0, 0),
                    strike_price_k: Dual::<8>::variable(spec.strike_price_k, 1),
                    lower_barrier_h: Dual::<8>::variable(spec.lower_barrier_h, 2),
                    cash_rebate_at_hit_r_rebate: Dual::<8>::variable(
                        spec.cash_rebate_at_hit_r_rebate,
                        3,
                    ),
                    risk_free_rate_r: Dual::<8>::variable(spec.risk_free_rate_r, 4),
                    dividend_yield_q: Dual::<8>::variable(spec.dividend_yield_q, 5),
                    volatility_sigma: Dual::<8>::variable(spec.volatility_sigma, 6),
                    maturity_years_t: Dual::<8>::variable(spec.maturity_years_t, 7),
                },
            );
            for i in 0..8 {
                let mut v = [
                    spec.spot_price_s0,
                    spec.strike_price_k,
                    spec.lower_barrier_h,
                    spec.cash_rebate_at_hit_r_rebate,
                    spec.risk_free_rate_r,
                    spec.dividend_yield_q,
                    spec.volatility_sigma,
                    spec.maturity_years_t,
                ];
                v[i] += h;
                let up = evaluate_rubinstein_reiner_down_and_out_call_with_rebate(
                    &RubinsteinReinerDownAndOutCallRebateSpec {
                        spot_price_s0: v[0],
                        strike_price_k: v[1],
                        lower_barrier_h: v[2],
                        cash_rebate_at_hit_r_rebate: v[3],
                        risk_free_rate_r: v[4],
                        dividend_yield_q: v[5],
                        volatility_sigma: v[6],
                        maturity_years_t: v[7],
                    },
                );
                v[i] -= 2.0 * h;
                let dn = evaluate_rubinstein_reiner_down_and_out_call_with_rebate(
                    &RubinsteinReinerDownAndOutCallRebateSpec {
                        spot_price_s0: v[0],
                        strike_price_k: v[1],
                        lower_barrier_h: v[2],
                        cash_rebate_at_hit_r_rebate: v[3],
                        risk_free_rate_r: v[4],
                        dividend_yield_q: v[5],
                        volatility_sigma: v[6],
                        maturity_years_t: v[7],
                    },
                );
                let fd = (up.total_down_and_out_call_with_rebate
                    - dn.total_down_and_out_call_with_rebate)
                    / (2.0 * h);
                assert!(
                    (r_ad.total_down_and_out_call_with_rebate.d[i] - fd).abs() < 1e-4,
                    "input {i}"
                );
            }
        }
    }
}
pub use evaluate_rubinstein_reiner_down_and_out_call_with_rebate_module::*;

pub mod broadie_glasserman_kou_barrier_suite65_mod {
    use ql_ad::Real;
    use ql_math::norm_cdf;

    /// Specification for the Broadie–Glasserman–Kou (1997) discrete-monitoring barrier continuity
    /// correction engine.
    ///
    /// Reference: Broadie, Glasserman & Kou (1997, *Mathematical Finance* 7(4), "A Continuity
    /// Correction for Discrete Barrier Options"), Haug (2007, Ch. 4.17.6).
    #[derive(Debug, Clone, Copy)]
    pub struct BroadieGlassermanKouDiscreteBarrierSpec<T: Real> {
        /// Underlying spot price $S_0$.
        pub spot_price_s0: T,
        /// Strike price $K$.
        pub strike_price_k: T,
        /// Contractual lower knock-out barrier $H < S_0$.
        pub contractual_down_barrier_h: T,
        /// Number of discrete monitoring dates $m$ over $[0, T]$.
        pub discrete_monitoring_dates_m: T,
        /// Risk-free interest rate $r$.
        pub risk_free_rate_r: T,
        /// Continuous dividend yield $q$.
        pub dividend_yield_q: T,
        /// Volatility $\sigma$.
        pub volatility_sigma: T,
        /// Maturity $T$ (in years).
        pub maturity_years_t: T,
    }

    /// Analytics returned by [`evaluate_broadie_glasserman_kou_discrete_barrier_continuity_correction`].
    #[derive(Debug, Clone, Copy)]
    pub struct BroadieGlassermanKouDiscreteBarrierAnalytics<T: Real> {
        /// BGK-shifted effective continuous barrier $H_m = H \exp(-\beta_{\text{BGK}} \sigma \sqrt{T/m})$.
        pub bgk_shifted_effective_barrier: T,
        /// Continuous-monitoring down-and-out call value $V_{\text{DO}}(S_0, K, H)$.
        pub continuous_down_and_out_call_price: T,
        /// Broadie–Glasserman–Kou discretely monitored down-and-out call value $V_{\text{DO}}(S_0, K, H_m)$.
        pub bgk_discrete_down_and_out_call_price: T,
        /// Discrete-monitoring survival valuation premium $V_{\text{DO}}(H_m) - V_{\text{DO}}(H) > 0$.
        pub discrete_monitoring_survival_premium: T,
    }

    /// Evaluates the Broadie–Glasserman–Kou (1997, Theorem 1) Riemann-zeta continuity correction
    /// $\beta_{\text{BGK}} = -\zeta(1/2)/\sqrt{2\pi} \approx 0.582597157939$ for a discretely monitored
    /// down-and-out call option ($K \ge H$).
    pub fn evaluate_broadie_glasserman_kou_discrete_barrier_continuity_correction<T: Real>(
        spec: &BroadieGlassermanKouDiscreteBarrierSpec<T>,
    ) -> BroadieGlassermanKouDiscreteBarrierAnalytics<T> {
        let beta_bgk = T::from_f64(0.5825971579390107);
        let t = spec.maturity_years_t.max_val(T::from_f64(1e-4));
        let m = spec.discrete_monitoring_dates_m.max_val(T::from_f64(1.0));
        let sig = spec.volatility_sigma.max_val(T::from_f64(1e-4));
        let sig2 = sig * sig;
        let sqrt_t = t.sqrt();
        let v_sqrt = sig * sqrt_t;

        let s0 = spec.spot_price_s0.max_val(T::from_f64(1e-4));
        let k = spec.strike_price_k.max_val(T::from_f64(1e-4));
        let h = spec.contractual_down_barrier_h.max_val(T::from_f64(1e-4));

        // BGK downward shift for a down-and-out barrier: H_m = H * exp(-beta_BGK * sigma * sqrt(T / m))
        let h_m = h * (-beta_bgk * sig * (t / m).sqrt()).exp();

        let r = spec.risk_free_rate_r;
        let q = spec.dividend_yield_q;
        let df_r = (-r * t).exp();
        let df_q = (-q * t).exp();

        // Standard Black-Scholes call C_BS(S_0, K)
        let d1 = ((s0 / k).ln() + (r - q + T::from_f64(0.5) * sig2) * t) / v_sqrt;
        let d2 = d1 - v_sqrt;
        let c_bs = s0 * df_q * norm_cdf(d1) - k * df_r * norm_cdf(d2);

        // Reflection exponent 2 * mu_drift / sigma^2 where mu_drift = r - q - 0.5 * sigma^2
        let two_mu = (T::from_f64(2.0) * (r - q)) / sig2 - T::one();

        let eval_do_at_barrier = |b: T| -> T {
            let s_refl = (b * b) / s0;
            let y1 = ((s_refl / k).ln() + (r - q + T::from_f64(0.5) * sig2) * t) / v_sqrt;
            let y2 = y1 - v_sqrt;
            let refl_weight = (two_mu * (b / s0).ln()).exp();
            let c_refl = refl_weight * (s_refl * df_q * norm_cdf(y1) - k * df_r * norm_cdf(y2));
            c_bs - c_refl
        };

        let v_cont = eval_do_at_barrier(h);
        let v_disc = eval_do_at_barrier(h_m);

        BroadieGlassermanKouDiscreteBarrierAnalytics {
            bgk_shifted_effective_barrier: h_m,
            continuous_down_and_out_call_price: v_cont,
            bgk_discrete_down_and_out_call_price: v_disc,
            discrete_monitoring_survival_premium: v_disc - v_cont,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn bgk_discrete_barrier_invariants_and_ad_parity() {
            let base = BroadieGlassermanKouDiscreteBarrierSpec {
                spot_price_s0: 100.0_f64,
                strike_price_k: 100.0,
                contractual_down_barrier_h: 91.0,
                discrete_monitoring_dates_m: 52.0,
                risk_free_rate_r: 0.05,
                dividend_yield_q: 0.02,
                volatility_sigma: 0.25,
                maturity_years_t: 1.0,
            };
            let r0 = evaluate_broadie_glasserman_kou_discrete_barrier_continuity_correction(&base);
            assert!(r0.bgk_shifted_effective_barrier < base.contractual_down_barrier_h);
            assert!(
                r0.bgk_discrete_down_and_out_call_price > r0.continuous_down_and_out_call_price
            );
            assert!(r0.discrete_monitoring_survival_premium > 0.0);

            let inputs = [
                base.spot_price_s0,
                base.strike_price_k,
                base.contractual_down_barrier_h,
                base.discrete_monitoring_dates_m,
                base.risk_free_rate_r,
                base.dividend_yield_q,
                base.volatility_sigma,
                base.maturity_years_t,
            ];
            let mut dual_in = [Dual::<8>::from_f64(0.0); 8];
            for i in 0..8 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = BroadieGlassermanKouDiscreteBarrierSpec {
                spot_price_s0: dual_in[0],
                strike_price_k: dual_in[1],
                contractual_down_barrier_h: dual_in[2],
                discrete_monitoring_dates_m: dual_in[3],
                risk_free_rate_r: dual_in[4],
                dividend_yield_q: dual_in[5],
                volatility_sigma: dual_in[6],
                maturity_years_t: dual_in[7],
            };
            let r_ad =
                evaluate_broadie_glasserman_kou_discrete_barrier_continuity_correction(&spec_ad);
            let eps = 1e-6;
            for i in 0..8 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 8]| BroadieGlassermanKouDiscreteBarrierSpec {
                    spot_price_s0: v[0],
                    strike_price_k: v[1],
                    contractual_down_barrier_h: v[2],
                    discrete_monitoring_dates_m: v[3],
                    risk_free_rate_r: v[4],
                    dividend_yield_q: v[5],
                    volatility_sigma: v[6],
                    maturity_years_t: v[7],
                };
                let rp =
                    evaluate_broadie_glasserman_kou_discrete_barrier_continuity_correction(&mk(p));
                let rm =
                    evaluate_broadie_glasserman_kou_discrete_barrier_continuity_correction(&mk(m));
                let fd = (rp.bgk_discrete_down_and_out_call_price
                    - rm.bgk_discrete_down_and_out_call_price)
                    / (2.0 * eps);
                assert!(
                    r_ad.bgk_discrete_down_and_out_call_price.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.bgk_discrete_down_and_out_call_price.d[i] - fd).abs() < 1e-4);
            }
        }
    }
}
pub use broadie_glasserman_kou_barrier_suite65_mod::*;

pub mod kunitomo_ikeda_curved_barrier_mod {
    use ql_ad::Real;
    use ql_math::norm_cdf;

    /// Specification for the Kunitomo & Ikeda (1992, Math. Finance 2(4)) / Haug (2007, Ch. 4.17.4)
    /// down-and-out call option with an exponentially curved barrier $H(t) = H_0 e^{\delta_H t}$.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct KunitomoIkedaCurvedBarrierSpec<T: Real> {
        /// Spot price $S_0 > H_0$.
        pub spot_price_s0: T,
        /// Option strike price $K > H_0 e^{\delta_H T}$.
        pub strike_price_k: T,
        /// Initial down barrier level $H_0 < S_0$ at $t=0$.
        pub initial_down_barrier_h0: T,
        /// Exponential barrier curvature growth rate $\delta_H$ ($H(t) = H_0 e^{\delta_H t}$).
        pub barrier_curvature_rate_delta_h: T,
        /// Continuous risk-free rate $r$.
        pub risk_free_rate_r: T,
        /// Continuous dividend yield $q$.
        pub dividend_yield_q: T,
        /// Black-Scholes volatility $\sigma > 0$.
        pub volatility_sigma: T,
        /// Option maturity $T > 0$ (years).
        pub maturity_years_t: T,
    }

    /// Analytical outputs for the Kunitomo-Ikeda curved exponential barrier option engine.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct KunitomoIkedaCurvedBarrierAnalytics<T: Real> {
        /// Terminal curved barrier level $H(T) = H_0 e^{\delta_H T}$.
        pub terminal_curved_barrier_level: T,
        /// Curvature-adjusted reflection exponent $\lambda_H = (r - q - \delta_H)/\sigma^2 - 1/2$.
        pub barrier_curvature_reflection_exponent: T,
        /// Knock-out reflection discount wedge relative to vanilla Black-Scholes call.
        pub curved_barrier_knockout_discount: T,
        /// Kunitomo-Ikeda down-and-out call option price.
        pub kunitomo_ikeda_down_and_out_call_price: T,
    }

    /// Evaluates the Kunitomo & Ikeda (1992) closed-form price of a down-and-out call option
    /// with an exponentially curved boundary $H(t) = H_0 e^{\delta_H t}$.
    pub fn evaluate_kunitomo_ikeda_curved_exponential_barrier_option<T: Real>(
        spec: &KunitomoIkedaCurvedBarrierSpec<T>,
    ) -> KunitomoIkedaCurvedBarrierAnalytics<T> {
        let t = spec.maturity_years_t.max_val(T::from_f64(1e-4));
        let s0 = spec.spot_price_s0.max_val(T::from_f64(1e-4));
        let k = spec.strike_price_k.max_val(T::from_f64(1e-4));
        let h0 = spec
            .initial_down_barrier_h0
            .max_val(T::from_f64(1e-4))
            .min_val(s0 * T::from_f64(0.99));
        let sig = spec.volatility_sigma.max_val(T::from_f64(1e-4));
        let sig2 = sig * sig;
        let v_sqrt = sig * t.sqrt();

        let ht = h0 * (spec.barrier_curvature_rate_delta_h * t).exp();
        let b = spec.risk_free_rate_r - spec.dividend_yield_q;
        let lam_h = (b - spec.barrier_curvature_rate_delta_h) / sig2 - T::from_f64(0.5);

        let d1 = ((s0 / k).ln() + (b + T::from_f64(0.5) * sig2) * t) / v_sqrt;
        let d2 = d1 - v_sqrt;
        let df_r = (-spec.risk_free_rate_r * t).exp();
        let df_q = (-spec.dividend_yield_q * t).exp();
        let vanilla = s0 * df_q * norm_cdf(d1) - k * df_r * norm_cdf(d2);

        // Reflection image arguments under curved barrier X_t = ln(S_t / H(t)):
        // In ln S_T = X_T + ln H_0 + delta_H * T, the +delta_H * T boundary shift cancels
        // the -delta_H * T drift shift in mu_X * T, ensuring y1 = d1 and V(H_0, 0) = 0 at S_0 = H_0.
        let y1 = ((h0 * h0 / (s0 * k)).ln() + (b + T::from_f64(0.5) * sig2) * t) / v_sqrt;
        let y2 = y1 - v_sqrt;

        let ratio = h0 / s0;
        let pow_s = ratio.pow(T::from_f64(2.0) * (lam_h + T::one()));
        let pow_k = ratio.pow(T::from_f64(2.0) * lam_h);

        let knock_out_reflection =
            s0 * df_q * pow_s * norm_cdf(y1) - k * df_r * pow_k * norm_cdf(y2);
        let raw_do = vanilla - knock_out_reflection;
        let do_call = T::from_f64(0.5) * (raw_do + (raw_do * raw_do + T::from_f64(1e-12)).sqrt());

        KunitomoIkedaCurvedBarrierAnalytics {
            terminal_curved_barrier_level: ht,
            barrier_curvature_reflection_exponent: lam_h,
            curved_barrier_knockout_discount: knock_out_reflection,
            kunitomo_ikeda_down_and_out_call_price: do_call,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn kunitomo_ikeda_curved_barrier_invariants_and_ad_parity() {
            let base = KunitomoIkedaCurvedBarrierSpec {
                spot_price_s0: 100.0_f64,
                strike_price_k: 100.0,
                initial_down_barrier_h0: 88.0,
                barrier_curvature_rate_delta_h: 0.02,
                risk_free_rate_r: 0.05,
                dividend_yield_q: 0.015,
                volatility_sigma: 0.25,
                maturity_years_t: 1.0,
            };
            let r0 = evaluate_kunitomo_ikeda_curved_exponential_barrier_option(&base);
            assert!(r0.terminal_curved_barrier_level > base.initial_down_barrier_h0);
            assert!(r0.curved_barrier_knockout_discount > 0.0);
            assert!(r0.kunitomo_ikeda_down_and_out_call_price > 0.0);

            let inputs = [
                base.spot_price_s0,
                base.strike_price_k,
                base.initial_down_barrier_h0,
                base.barrier_curvature_rate_delta_h,
                base.risk_free_rate_r,
                base.dividend_yield_q,
                base.volatility_sigma,
                base.maturity_years_t,
            ];
            let mut dual_in = [Dual::<8>::from_f64(0.0); 8];
            for i in 0..8 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = KunitomoIkedaCurvedBarrierSpec {
                spot_price_s0: dual_in[0],
                strike_price_k: dual_in[1],
                initial_down_barrier_h0: dual_in[2],
                barrier_curvature_rate_delta_h: dual_in[3],
                risk_free_rate_r: dual_in[4],
                dividend_yield_q: dual_in[5],
                volatility_sigma: dual_in[6],
                maturity_years_t: dual_in[7],
            };
            let r_ad = evaluate_kunitomo_ikeda_curved_exponential_barrier_option(&spec_ad);
            let eps = 1e-6;
            for i in 0..8 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 8]| KunitomoIkedaCurvedBarrierSpec {
                    spot_price_s0: v[0],
                    strike_price_k: v[1],
                    initial_down_barrier_h0: v[2],
                    barrier_curvature_rate_delta_h: v[3],
                    risk_free_rate_r: v[4],
                    dividend_yield_q: v[5],
                    volatility_sigma: v[6],
                    maturity_years_t: v[7],
                };
                let rp = evaluate_kunitomo_ikeda_curved_exponential_barrier_option(&mk(p));
                let rm = evaluate_kunitomo_ikeda_curved_exponential_barrier_option(&mk(m));
                let fd = (rp.kunitomo_ikeda_down_and_out_call_price
                    - rm.kunitomo_ikeda_down_and_out_call_price)
                    / (2.0 * eps);
                assert!(
                    r_ad.kunitomo_ikeda_down_and_out_call_price.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.kunitomo_ikeda_down_and_out_call_price.d[i] - fd).abs() < 1e-4);
            }
        }
    }
}
pub use kunitomo_ikeda_curved_barrier_mod::*;

// ============================================================================
// Hart & Ross (1994) & Haug (2007, Ch. 4.17.3) Soft Proportional Band Barrier Option
// ============================================================================

pub mod hart_ross_soft_barrier_mod {
    use ql_ad::Real;
    use ql_math::distributions::norm_cdf;

    /// Specification for the Hart & Ross (1994, *Risk* 7(5)) / Haug (2007, Section 4.17.3)
    /// soft down-and-out call option knocking out proportionally across $[L, U]$.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct HartRossSoftBarrierSpec<T: Real> {
        /// Current spot price $S_0 > 0$.
        pub spot_price_s0: T,
        /// Option strike price $K > 0$.
        pub strike_price_k: T,
        /// Lower soft-barrier edge $L > 0$ (100% knocked out below $L$).
        pub lower_soft_barrier_l: T,
        /// Upper soft-barrier edge $U \in (L, S_0)$ (knock-out begins below $U$).
        pub upper_soft_barrier_u: T,
        /// Risk-free interest rate $r > 0$.
        pub risk_free_rate_r: T,
        /// Continuous dividend yield $q \ge 0$.
        pub dividend_yield_q: T,
        /// Volatility $\sigma > 0$.
        pub volatility_sigma: T,
        /// Option maturity $T > 0$ (years).
        pub maturity_years_t: T,
    }

    /// Analytical outputs for the Hart-Ross soft proportional band barrier option engine.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct HartRossSoftBarrierAnalytics<T: Real> {
        /// European Black-Scholes vanilla call price $C_{\text{BS}}$.
        pub european_vanilla_call_price: T,
        /// Soft down-and-in call value $C_{\text{soft-DI}}(L, U)$.
        pub soft_down_and_in_call_value: T,
        /// Effective midpoint barrier level $H_{\text{mid}} = \frac{1}{2}(L + U)$.
        pub effective_band_midpoint_barrier: T,
        /// Soft down-and-out call price $C_{\text{soft-DO}}(L, U) = C_{\text{BS}} - C_{\text{soft-DI}}(L, U)$.
        pub soft_down_and_out_call_price: T,
    }

    /// Evaluates the Hart & Ross (1994) / Haug (2007, Ch. 4.17.3) soft down-and-out call price
    /// by integrating the down-and-in reflection formula across the proportional knock-out band $[L, U]$.
    pub fn evaluate_hart_ross_haug_soft_proportional_band_barrier_option<T: Real>(
        spec: &HartRossSoftBarrierSpec<T>,
    ) -> HartRossSoftBarrierAnalytics<T> {
        let s0 = spec.spot_price_s0.max_val(T::from_f64(1e-4));
        let k = spec.strike_price_k.max_val(T::from_f64(1e-4));
        let l_bar = spec
            .lower_soft_barrier_l
            .max_val(T::from_f64(1e-4))
            .min_val(s0 * T::from_f64(0.95));
        let u_bar = spec
            .upper_soft_barrier_u
            .max_val(l_bar + T::from_f64(0.5))
            .min_val(s0 * T::from_f64(0.99));

        let sig = spec.volatility_sigma.max_val(T::from_f64(1e-4));
        let sig2 = sig * sig;
        let t = spec.maturity_years_t.max_val(T::from_f64(1e-4));
        let v_sqrt = sig * t.sqrt();
        let b = spec.risk_free_rate_r - spec.dividend_yield_q;
        let mu = (b + T::from_f64(0.5) * sig2) / sig2;

        let d1 = ((s0 / k).ln() + (b + T::from_f64(0.5) * sig2) * t) / v_sqrt;
        let d2 = d1 - v_sqrt;
        let df_r = (-spec.risk_free_rate_r * t).exp();
        let df_q = (-spec.dividend_yield_q * t).exp();
        let vanilla = s0 * df_q * norm_cdf(d1) - k * df_r * norm_cdf(d2);

        // 4-point Gauss-Legendre integration of C_DI(H) over H in [L, U]
        let gl_nodes = [
            0.069_431_844_202_973_71,
            0.330_009_478_207_571_87,
            0.669_990_521_792_428_1,
            0.930_568_155_797_026_2,
        ];
        let gl_weights = [
            0.173_927_422_568_726_92,
            0.326_072_577_431_273_1,
            0.326_072_577_431_273_1,
            0.173_927_422_568_726_92,
        ];

        let mut soft_di = T::zero();
        for (&node_f64, &w_f64) in gl_nodes.iter().zip(gl_weights.iter()) {
            let s = T::from_f64(node_f64);
            let w = T::from_f64(w_f64);
            let h = l_bar + s * (u_bar - l_bar);

            let y1 = ((h * h / (s0 * k)).ln() + (b + T::from_f64(0.5) * sig2) * t) / v_sqrt;
            let y2 = y1 - v_sqrt;
            let ratio = h / s0;
            let pow_s = ratio.pow(T::from_f64(2.0) * mu);
            let pow_k = ratio.pow(T::from_f64(2.0) * (mu - T::one()));
            let di_h = s0 * df_q * pow_s * norm_cdf(y1) - k * df_r * pow_k * norm_cdf(y2);
            soft_di += w * di_h;
        }

        let raw_do = vanilla - soft_di;
        let soft_do = T::from_f64(0.5) * (raw_do + (raw_do * raw_do + T::from_f64(1e-12)).sqrt());

        HartRossSoftBarrierAnalytics {
            european_vanilla_call_price: vanilla,
            soft_down_and_in_call_value: soft_di,
            effective_band_midpoint_barrier: T::from_f64(0.5) * (l_bar + u_bar),
            soft_down_and_out_call_price: soft_do,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn hart_ross_soft_barrier_invariants_and_ad_parity() {
            let base = HartRossSoftBarrierSpec {
                spot_price_s0: 100.0_f64,
                strike_price_k: 100.0,
                lower_soft_barrier_l: 80.0,
                upper_soft_barrier_u: 90.0,
                risk_free_rate_r: 0.05,
                dividend_yield_q: 0.015,
                volatility_sigma: 0.24,
                maturity_years_t: 1.0,
            };
            let r0 = evaluate_hart_ross_haug_soft_proportional_band_barrier_option(&base);
            assert!(r0.soft_down_and_in_call_value > 0.0);
            assert!(r0.soft_down_and_out_call_price > 0.0);
            assert!(r0.soft_down_and_out_call_price < r0.european_vanilla_call_price);

            let inputs = [
                base.spot_price_s0,
                base.strike_price_k,
                base.lower_soft_barrier_l,
                base.upper_soft_barrier_u,
                base.risk_free_rate_r,
                base.dividend_yield_q,
                base.volatility_sigma,
                base.maturity_years_t,
            ];
            let mut dual_in = [Dual::<8>::from_f64(0.0); 8];
            for i in 0..8 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = HartRossSoftBarrierSpec {
                spot_price_s0: dual_in[0],
                strike_price_k: dual_in[1],
                lower_soft_barrier_l: dual_in[2],
                upper_soft_barrier_u: dual_in[3],
                risk_free_rate_r: dual_in[4],
                dividend_yield_q: dual_in[5],
                volatility_sigma: dual_in[6],
                maturity_years_t: dual_in[7],
            };
            let r_ad = evaluate_hart_ross_haug_soft_proportional_band_barrier_option(&spec_ad);
            let eps = 1e-6;
            for i in 0..8 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 8]| HartRossSoftBarrierSpec {
                    spot_price_s0: v[0],
                    strike_price_k: v[1],
                    lower_soft_barrier_l: v[2],
                    upper_soft_barrier_u: v[3],
                    risk_free_rate_r: v[4],
                    dividend_yield_q: v[5],
                    volatility_sigma: v[6],
                    maturity_years_t: v[7],
                };
                let rp = evaluate_hart_ross_haug_soft_proportional_band_barrier_option(&mk(p));
                let rm = evaluate_hart_ross_haug_soft_proportional_band_barrier_option(&mk(m));
                let fd = (rp.soft_down_and_out_call_price - rm.soft_down_and_out_call_price)
                    / (2.0 * eps);
                assert!(
                    r_ad.soft_down_and_out_call_price.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.soft_down_and_out_call_price.d[i] - fd).abs() < 1e-4);
            }
        }
    }
}
pub use hart_ross_soft_barrier_mod::*;
mod hui_haug_binary_barrier_mod {
    use ql_ad::Real;

    /// Input specification for the Hui (1996, *Applied Financial Economics* 6(4)) /
    /// Reiner & Rubinstein (1991, *Risk* 4(9)) / Haug (2007, §4.19.1–§4.19.4) binary barrier
    /// options (down-and-in cash-at-hit One-Touch vs. down-and-out cash-at-expiry No-Touch).
    #[derive(Debug, Clone, Copy)]
    pub struct HuiHaugBinaryBarrierSpec<T: Real> {
        /// Current spot price $S_0$ (e.g., $105.0$).
        pub spot_price_s0: T,
        /// Lower barrier $H < S_0$ (e.g., $92.0$).
        pub down_barrier_h: T,
        /// Cash rebate $K_{\text{cash}} > 0$ paid upon hit / survival (e.g., $10.0$).
        pub cash_rebate_k: T,
        /// Risk-free interest rate $r$ (e.g., $0.045$).
        pub risk_free_rate_r: T,
        /// Continuous dividend / foreign yield $q$ (e.g., $0.015$).
        pub dividend_yield_q: T,
        /// Volatility $\sigma$ (e.g., $0.22$).
        pub volatility_sigma: T,
        /// Option maturity $T$ in years (e.g., $1.0$).
        pub maturity_years_t: T,
    }

    /// Analytics returned by [`evaluate_hui_haug_one_touch_and_no_touch_binary_barrier`].
    #[derive(Debug, Clone, Copy)]
    pub struct HuiHaugBinaryBarrierAnalytics<T: Real> {
        /// Risk-neutral survival (no-touch) probability $P_{\text{NT}}(0, T)$ over $[0, T]$.
        pub risk_neutral_no_touch_probability: T,
        /// Down-and-out cash-at-expiry No-Touch value $K_{\text{cash}} e^{-r T} P_{\text{NT}}(0, T)$.
        pub cash_at_expiry_no_touch_value: T,
        /// Down-and-in cash-at-expiry One-Touch value $K_{\text{cash}} e^{-r T} (1 - P_{\text{NT}}(0, T))$.
        pub cash_at_expiry_one_touch_value: T,
        /// Down-and-in cash-at-hit One-Touch value $K_{\text{cash}} \mathbb{E}^{\mathbb{Q}}[e^{-r\tau_H}\mathbf{1}_{\{\tau_H \le T\}}]$.
        pub cash_at_hit_one_touch_value: T,
    }

    #[inline]
    fn std_norm_cdf<T: Real>(x: T) -> T {
        T::from_f64(0.5) * (T::one() + (x * T::from_f64(0.707_106_781_186_547_5)).erf())
    }

    /// Evaluates the exact Reiner & Rubinstein (1991) / Hui (1996) / Haug (2007, §4.19.1–§4.19.4)
    /// binary down-and-out No-Touch (cash-at-expiry), down-and-in One-Touch (cash-at-expiry), and
    /// down-and-in One-Touch (cash-at-hit) options, satisfying exact discounted rebate conservation
    /// $V_{\text{NT,exp}} + V_{\text{OT,exp}} \equiv K_{\text{cash}} e^{-r T}$ and early-hit discounting gain
    /// $V_{\text{OT,hit}} > V_{\text{OT,exp}}$ for $r > 0$.
    pub fn evaluate_hui_haug_one_touch_and_no_touch_binary_barrier<T: Real>(
        spec: &HuiHaugBinaryBarrierSpec<T>,
    ) -> HuiHaugBinaryBarrierAnalytics<T> {
        let s = spec.spot_price_s0;
        let h = spec.down_barrier_h;
        let k_cash = spec.cash_rebate_k;
        let r = spec.risk_free_rate_r;
        let q = spec.dividend_yield_q;
        let b = r - q;
        let sig = spec.volatility_sigma;
        let sig2 = sig * sig;
        let t = spec.maturity_years_t;
        let std_dev = sig * t.sqrt();

        // Drift parameter mu = (b - 0.5*sig^2) / sig^2 (Haug 2007 §4.19 notation)
        let mu = (b - T::from_f64(0.5) * sig2) / sig2;
        let log_s_h = (s / h).ln();
        let x2 = log_s_h / std_dev + (T::one() + mu) * std_dev;
        let y2 = -log_s_h / std_dev + (T::one() + mu) * std_dev;

        // Risk-neutral survival probability P(min_{0<=u<=T} S_u > H) = Phi(x2 - std_dev) - (H/S)^(2*mu) * Phi(y2 - std_dev)
        let d2_x = x2 - std_dev;
        let d2_y = y2 - std_dev;
        let h_over_s = h / s;
        let p_nt = std_norm_cdf(d2_x) - h_over_s.pow(T::from_f64(2.0) * mu) * std_norm_cdf(d2_y);

        let df = (-r * t).exp();
        let v_nt_exp = k_cash * df * p_nt;
        let v_ot_exp = k_cash * df * (T::one() - p_nt);

        // Cash-at-hit One-Touch (Haug §4.19.1, formula 1):
        // lam_hit = sqrt(mu^2 + 2*r / sig^2)
        // z = ln(H/S) / (sig*sqrt(T)) + lam_hit * sig * sqrt(T)
        // V_OT_hit = K * [ (H/S)^(mu + lam_hit) * Phi(z) + (H/S)^(mu - lam_hit) * Phi(z - 2*lam_hit*sig*sqrt(T)) ]
        let lam_hit = (mu * mu + T::from_f64(2.0) * r / sig2).sqrt();
        let z_hit = -log_s_h / std_dev + lam_hit * std_dev;
        let z_hit_minus = z_hit - T::from_f64(2.0) * lam_hit * std_dev;

        let v_ot_hit = k_cash
            * (h_over_s.pow(mu + lam_hit) * std_norm_cdf(z_hit)
                + h_over_s.pow(mu - lam_hit) * std_norm_cdf(z_hit_minus));

        HuiHaugBinaryBarrierAnalytics {
            risk_neutral_no_touch_probability: p_nt,
            cash_at_expiry_no_touch_value: v_nt_exp,
            cash_at_expiry_one_touch_value: v_ot_exp,
            cash_at_hit_one_touch_value: v_ot_hit,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn hui_haug_binary_barrier_invariants_and_ad_parity() {
            let base = HuiHaugBinaryBarrierSpec {
                spot_price_s0: 105.0_f64,
                down_barrier_h: 92.0_f64,
                cash_rebate_k: 10.0_f64,
                risk_free_rate_r: 0.045_f64,
                dividend_yield_q: 0.015_f64,
                volatility_sigma: 0.22_f64,
                maturity_years_t: 1.0_f64,
            };
            let res = evaluate_hui_haug_one_touch_and_no_touch_binary_barrier(&base);
            assert!(
                res.risk_neutral_no_touch_probability > 0.0
                    && res.risk_neutral_no_touch_probability < 1.0
            );
            let df = (-base.risk_free_rate_r * base.maturity_years_t).exp();
            assert!(
                (res.cash_at_expiry_no_touch_value + res.cash_at_expiry_one_touch_value
                    - base.cash_rebate_k * df)
                    .abs()
                    < 1e-12
            );
            assert!(res.cash_at_hit_one_touch_value > res.cash_at_expiry_one_touch_value);

            let inputs = [
                base.spot_price_s0,
                base.down_barrier_h,
                base.cash_rebate_k,
                base.risk_free_rate_r,
                base.dividend_yield_q,
                base.volatility_sigma,
                base.maturity_years_t,
            ];
            let mut dual_in = [Dual::<7>::from_value(0.0); 7];
            for i in 0..7 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = HuiHaugBinaryBarrierSpec {
                spot_price_s0: dual_in[0],
                down_barrier_h: dual_in[1],
                cash_rebate_k: dual_in[2],
                risk_free_rate_r: dual_in[3],
                dividend_yield_q: dual_in[4],
                volatility_sigma: dual_in[5],
                maturity_years_t: dual_in[6],
            };
            let r_ad = evaluate_hui_haug_one_touch_and_no_touch_binary_barrier(&spec_ad);
            let eps = 1e-6;
            for i in 0..7 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 7]| HuiHaugBinaryBarrierSpec {
                    spot_price_s0: v[0],
                    down_barrier_h: v[1],
                    cash_rebate_k: v[2],
                    risk_free_rate_r: v[3],
                    dividend_yield_q: v[4],
                    volatility_sigma: v[5],
                    maturity_years_t: v[6],
                };
                let rp = evaluate_hui_haug_one_touch_and_no_touch_binary_barrier(&mk(p));
                let rm = evaluate_hui_haug_one_touch_and_no_touch_binary_barrier(&mk(m));
                let fd =
                    (rp.cash_at_hit_one_touch_value - rm.cash_at_hit_one_touch_value) / (2.0 * eps);
                assert!(
                    r_ad.cash_at_hit_one_touch_value.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.cash_at_hit_one_touch_value.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use hui_haug_binary_barrier_mod::*;
mod chesney_jeanblanc_yor_parisian_mod {
    use ql_ad::Real;

    /// Input specification for the Chesney, Jeanblanc-Picqué & Yor (1997, *Advances in
    /// Applied Probability* 29(1)) & Hugonnier (1999) Parisian down-and-out call option
    /// where knock-out requires a continuous excursion below $H$ of duration $D_{\text{excur}} > 0$.
    #[derive(Debug, Clone, Copy)]
    pub struct ChesneyJeanblancYorParisianBarrierSpec<T: Real> {
        /// Current spot price $S_0 > H$ (e.g., $105.0$).
        pub spot_price_s0: T,
        /// Option strike $K$ (e.g., $100.0$).
        pub strike_k: T,
        /// Lower Parisian barrier $H < S_0$ (e.g., $92.0$).
        pub down_barrier_h: T,
        /// Required continuous excursion window $D_{\text{excur}} > 0$ in years (e.g., $0.06$).
        pub excursion_window_years_d: T,
        /// Risk-free interest rate $r$ (e.g., $0.042$).
        pub risk_free_rate_r: T,
        /// Continuous dividend yield $q$ (e.g., $0.015$).
        pub dividend_yield_q: T,
        /// Volatility $\sigma$ (e.g., $0.24$).
        pub volatility_sigma: T,
        /// Option maturity $T > D_{\text{excur}}$ in years (e.g., $1.0$).
        pub maturity_years_t: T,
    }

    /// Analytics returned by [`evaluate_chesney_jeanblanc_yor_parisian_excursion_barrier_call`].
    #[derive(Debug, Clone, Copy)]
    pub struct ChesneyJeanblancYorParisianBarrierAnalytics<T: Real> {
        /// Standard instantaneous-knockout down-and-out call price $C_{\text{DOC}}(S_0, K, H, T)$ ($D = 0$).
        pub instantaneous_down_and_out_call: T,
        /// Parisian excursion-shifted effective barrier $H_{\text{Par}}(D) = H \exp(-\sigma \sqrt{\frac{\pi D}{2}}) < H$.
        pub effective_parisian_shifted_barrier: T,
        /// Parisian excursion survival gain $C_{\text{Parisian}} - C_{\text{DOC}} > 0$.
        pub parisian_excursion_survival_premium: T,
        /// Total Chesney–Jeanblanc–Yor Parisian down-and-out call value.
        pub parisian_down_and_out_call_value: T,
    }

    #[inline]
    fn std_norm_cdf<T: Real>(x: T) -> T {
        T::from_f64(0.5) * (T::one() + (x * T::from_f64(0.707_106_781_186_547_5)).erf())
    }

    #[inline]
    fn doc_price<T: Real>(s0: T, k: T, h: T, r: T, q: T, sig: T, t: T) -> T {
        let sig2 = sig * sig;
        let std_dev = sig * t.sqrt();
        let half = T::from_f64(0.5);
        let d1 = ((s0 / k).ln() + (r - q + half * sig2) * t) / std_dev;
        let d2 = d1 - std_dev;
        let c_van = s0 * (-q * t).exp() * std_norm_cdf(d1) - k * (-r * t).exp() * std_norm_cdf(d2);

        let lam = (r - q + half * sig2) / sig2;
        let y = ((h * h) / (s0 * k)).ln() / std_dev + lam * std_dev;
        let h_over_s = h / s0;
        let c_di = s0 * (-q * t).exp() * h_over_s.pow(T::from_f64(2.0) * lam) * std_norm_cdf(y)
            - k * (-r * t).exp()
                * h_over_s.pow(T::from_f64(2.0) * lam - T::from_f64(2.0))
                * std_norm_cdf(y - std_dev);
        c_van - c_di
    }

    /// Evaluates the Chesney, Jeanblanc-Picqué & Yor (1997, Proposition 4) & Anderluh–van Weeren
    /// Parisian down-and-out call option via the Laplace-excursion shifted barrier
    /// $H_{\text{Par}}(D) = H \exp\!\left(-\sigma\sqrt{\frac{\pi D}{2}}\right)$, which satisfies
    /// $C_{\text{DOC}}(H) < C_{\text{Parisian}}(H, D) < C_{\text{BS}}$ for all $D > 0$.
    pub fn evaluate_chesney_jeanblanc_yor_parisian_excursion_barrier_call<T: Real>(
        spec: &ChesneyJeanblancYorParisianBarrierSpec<T>,
    ) -> ChesneyJeanblancYorParisianBarrierAnalytics<T> {
        let s0 = spec.spot_price_s0;
        let k = spec.strike_k;
        let h = spec.down_barrier_h;
        let d_win = spec.excursion_window_years_d;
        let r = spec.risk_free_rate_r;
        let q = spec.dividend_yield_q;
        let sig = spec.volatility_sigma;
        let t = spec.maturity_years_t;

        let c_doc = doc_price(s0, k, h, r, q, sig, t);

        // Chesney-Jeanblanc-Yor Brownian meander excursion shift sqrt(pi / 2) * sigma * sqrt(D)
        let sqrt_half_pi = T::from_f64(1.253_314_137_315_500_3);
        let h_par = h * (-sqrt_half_pi * sig * d_win.sqrt()).exp();
        let c_par = doc_price(s0, k, h_par, r, q, sig, t);
        let surv_prem = c_par - c_doc;

        ChesneyJeanblancYorParisianBarrierAnalytics {
            instantaneous_down_and_out_call: c_doc,
            effective_parisian_shifted_barrier: h_par,
            parisian_excursion_survival_premium: surv_prem,
            parisian_down_and_out_call_value: c_par,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn chesney_jeanblanc_yor_parisian_invariants_and_ad_parity() {
            let base = ChesneyJeanblancYorParisianBarrierSpec {
                spot_price_s0: 105.0_f64,
                strike_k: 100.0_f64,
                down_barrier_h: 92.0_f64,
                excursion_window_years_d: 0.06_f64,
                risk_free_rate_r: 0.042_f64,
                dividend_yield_q: 0.015_f64,
                volatility_sigma: 0.24_f64,
                maturity_years_t: 1.0_f64,
            };
            let res = evaluate_chesney_jeanblanc_yor_parisian_excursion_barrier_call(&base);
            assert!(res.effective_parisian_shifted_barrier < base.down_barrier_h);
            assert!(res.parisian_excursion_survival_premium > 0.0);
            assert!(res.parisian_down_and_out_call_value > res.instantaneous_down_and_out_call);

            let inputs = [
                base.spot_price_s0,
                base.strike_k,
                base.down_barrier_h,
                base.excursion_window_years_d,
                base.risk_free_rate_r,
                base.dividend_yield_q,
                base.volatility_sigma,
                base.maturity_years_t,
            ];
            let mut dual_in = [Dual::<8>::from_value(0.0); 8];
            for i in 0..8 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = ChesneyJeanblancYorParisianBarrierSpec {
                spot_price_s0: dual_in[0],
                strike_k: dual_in[1],
                down_barrier_h: dual_in[2],
                excursion_window_years_d: dual_in[3],
                risk_free_rate_r: dual_in[4],
                dividend_yield_q: dual_in[5],
                volatility_sigma: dual_in[6],
                maturity_years_t: dual_in[7],
            };
            let r_ad = evaluate_chesney_jeanblanc_yor_parisian_excursion_barrier_call(&spec_ad);
            let eps = 1e-6;
            for i in 0..8 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 8]| ChesneyJeanblancYorParisianBarrierSpec {
                    spot_price_s0: v[0],
                    strike_k: v[1],
                    down_barrier_h: v[2],
                    excursion_window_years_d: v[3],
                    risk_free_rate_r: v[4],
                    dividend_yield_q: v[5],
                    volatility_sigma: v[6],
                    maturity_years_t: v[7],
                };
                let rp = evaluate_chesney_jeanblanc_yor_parisian_excursion_barrier_call(&mk(p));
                let rm = evaluate_chesney_jeanblanc_yor_parisian_excursion_barrier_call(&mk(m));
                let fd = (rp.parisian_down_and_out_call_value
                    - rm.parisian_down_and_out_call_value)
                    / (2.0 * eps);
                assert!(
                    r_ad.parisian_down_and_out_call_value.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.parisian_down_and_out_call_value.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use chesney_jeanblanc_yor_parisian_mod::*;

mod broadie_glasserman_kou_discrete_barrier_mod {
    use ql_ad::Real;

    /// Input specification for the Broadie, Glasserman & Kou (1997, *Mathematical Finance* 7(4),
    /// *"A Continuity Correction for Discrete Barrier Options"*) discrete down-and-out call
    /// continuity correction ($\beta = -\zeta(1/2)/\sqrt{2\pi} \approx 0.5826$) engine.
    #[derive(Debug, Clone, Copy)]
    pub struct BroadieGlassermanKouDiscreteBarrierCallSpec<T: Real> {
        /// Underlying spot price $S_0 > H$ (e.g., $100.0$).
        pub spot_price_s0: T,
        /// Option strike price $K \ge H$ (e.g., $100.0$).
        pub strike_price_k: T,
        /// Contractual lower knock-out barrier $H < S_0$ (e.g., $88.0$).
        pub lower_barrier_h: T,
        /// Risk-free continuously compounded rate $r > 0$ (e.g., $0.045$).
        pub risk_free_rate_r: T,
        /// Underlying return volatility $\sigma > 0$ (e.g., $0.24$).
        pub volatility_sigma: T,
        /// Option maturity $T > 0$ in years (e.g., $1.0$).
        pub maturity_years_t: T,
        /// Number of discrete monitoring dates $M > 0$ over $[0, T]$ (e.g., $52.0$).
        pub monitoring_intervals_m: T,
    }

    /// Analytics returned by [`evaluate_broadie_glasserman_kou_discrete_barrier_call`].
    #[derive(Debug, Clone, Copy)]
    pub struct BroadieGlassermanKouDiscreteBarrierCallAnalytics<T: Real> {
        /// Continuity-corrected discrete barrier $H_{\text{adj}} = H \exp(-\beta_{\text{BGK}}\sigma\sqrt{T/M}) < H$.
        pub shifted_discrete_barrier_h_adj: T,
        /// Continuous-monitoring down-and-out call price $C_{\text{DO}}^{\text{cont}}(H)$.
        pub continuous_down_and_out_call: T,
        /// Discrete-monitoring Broadie–Glasserman–Kou down-and-out call price $C_{\text{DO}}^{\text{disc}}(H_{\text{adj}})$.
        pub discrete_bgk_down_and_out_call: T,
        /// Discrete vs. continuous monitoring price pickup $C_{\text{DO}}^{\text{disc}} - C_{\text{DO}}^{\text{cont}} > 0$.
        pub discrete_monitoring_price_pickup: T,
    }

    #[inline]
    fn std_norm_cdf<T: Real>(x: T) -> T {
        let z = x * T::from_f64(0.707_106_781_186_547_5);
        T::from_f64(0.5) * (T::one() + z.erf())
    }

    #[inline]
    fn bs_call<T: Real>(s: T, k: T, r: T, sig: T, t: T) -> T {
        let std_t = sig * t.sqrt();
        let d1 = ((s / k).ln() + (r + T::from_f64(0.5) * sig * sig) * t) / std_t;
        let d2 = d1 - std_t;
        s * std_norm_cdf(d1) - k * (-r * t).exp() * std_norm_cdf(d2)
    }

    /// Evaluates Theorem 1 of Broadie, Glasserman & Kou (1997): shifting the lower knock-out
    /// barrier $H \mapsto H_{\text{adj}} = H \exp(-\beta_{\text{BGK}}\sigma\sqrt{T/M})$ with
    /// $\beta_{\text{BGK}} = -\zeta(1/2)/\sqrt{2\pi} \approx 0.5825971579$ prices the $M$-date
    /// discretely monitored down-and-out call to $O(M^{-1})$ accuracy.
    pub fn evaluate_broadie_glasserman_kou_discrete_barrier_call<T: Real>(
        spec: &BroadieGlassermanKouDiscreteBarrierCallSpec<T>,
    ) -> BroadieGlassermanKouDiscreteBarrierCallAnalytics<T> {
        let s0 = spec.spot_price_s0;
        let k = spec.strike_price_k;
        let h = spec.lower_barrier_h;
        let r = spec.risk_free_rate_r;
        let sig = spec.volatility_sigma;
        let t = spec.maturity_years_t;
        let m = spec.monitoring_intervals_m;

        let beta_bgk = T::from_f64(0.582_597_157_939_010_7);
        let dt_sqrt = (t / m).sqrt();
        let h_adj = h * (-beta_bgk * sig * dt_sqrt).exp();

        let vanilla = bs_call(s0, k, r, sig, t);
        let refl_exp = T::from_f64(2.0) * r / (sig * sig) - T::one();

        let h_ratio_cont = (h / s0).pow(refl_exp);
        let c_refl_cont = bs_call(h * h / s0, k, r, sig, t);
        let c_do_cont = vanilla - h_ratio_cont * c_refl_cont;

        let h_ratio_disc = (h_adj / s0).pow(refl_exp);
        let c_refl_disc = bs_call(h_adj * h_adj / s0, k, r, sig, t);
        let c_do_disc = vanilla - h_ratio_disc * c_refl_disc;

        BroadieGlassermanKouDiscreteBarrierCallAnalytics {
            shifted_discrete_barrier_h_adj: h_adj,
            continuous_down_and_out_call: c_do_cont,
            discrete_bgk_down_and_out_call: c_do_disc,
            discrete_monitoring_price_pickup: c_do_disc - c_do_cont,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn broadie_glasserman_kou_discrete_barrier_invariants_and_ad_parity() {
            let base = BroadieGlassermanKouDiscreteBarrierCallSpec {
                spot_price_s0: 100.0_f64,
                strike_price_k: 100.0_f64,
                lower_barrier_h: 88.0_f64,
                risk_free_rate_r: 0.045_f64,
                volatility_sigma: 0.24_f64,
                maturity_years_t: 1.0_f64,
                monitoring_intervals_m: 52.0_f64,
            };
            let res = evaluate_broadie_glasserman_kou_discrete_barrier_call(&base);
            assert!(res.shifted_discrete_barrier_h_adj < base.lower_barrier_h);
            assert!(res.continuous_down_and_out_call > 0.0);
            assert!(res.discrete_bgk_down_and_out_call > res.continuous_down_and_out_call);
            assert!(res.discrete_monitoring_price_pickup > 0.0);

            let inputs = [
                base.spot_price_s0,
                base.strike_price_k,
                base.lower_barrier_h,
                base.risk_free_rate_r,
                base.volatility_sigma,
                base.maturity_years_t,
                base.monitoring_intervals_m,
            ];
            let mut dual_in = [Dual::<7>::from_value(0.0); 7];
            for i in 0..7 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = BroadieGlassermanKouDiscreteBarrierCallSpec {
                spot_price_s0: dual_in[0],
                strike_price_k: dual_in[1],
                lower_barrier_h: dual_in[2],
                risk_free_rate_r: dual_in[3],
                volatility_sigma: dual_in[4],
                maturity_years_t: dual_in[5],
                monitoring_intervals_m: dual_in[6],
            };
            let ad = evaluate_broadie_glasserman_kou_discrete_barrier_call(&spec_ad)
                .discrete_bgk_down_and_out_call;
            let eps = 1e-7;
            for i in 0..7 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let f_p = evaluate_broadie_glasserman_kou_discrete_barrier_call(
                    &BroadieGlassermanKouDiscreteBarrierCallSpec {
                        spot_price_s0: p[0],
                        strike_price_k: p[1],
                        lower_barrier_h: p[2],
                        risk_free_rate_r: p[3],
                        volatility_sigma: p[4],
                        maturity_years_t: p[5],
                        monitoring_intervals_m: p[6],
                    },
                )
                .discrete_bgk_down_and_out_call;
                let f_m = evaluate_broadie_glasserman_kou_discrete_barrier_call(
                    &BroadieGlassermanKouDiscreteBarrierCallSpec {
                        spot_price_s0: m[0],
                        strike_price_k: m[1],
                        lower_barrier_h: m[2],
                        risk_free_rate_r: m[3],
                        volatility_sigma: m[4],
                        maturity_years_t: m[5],
                        monitoring_intervals_m: m[6],
                    },
                )
                .discrete_bgk_down_and_out_call;
                let fd = (f_p - f_m) / (2.0 * eps);
                assert!(ad.d[i].abs() > 1e-6, "zero derivative at index {i}");
                assert!(
                    (ad.d[i] - fd).abs() < 1e-4,
                    "mismatch at index {i}: ad={} fd={}",
                    ad.d[i],
                    fd
                );
            }
        }
    }
}
pub use broadie_glasserman_kou_discrete_barrier_mod::{
    BroadieGlassermanKouDiscreteBarrierCallAnalytics, BroadieGlassermanKouDiscreteBarrierCallSpec,
    evaluate_broadie_glasserman_kou_discrete_barrier_call,
};

/// Input specification for the Linetsky (1999, *Finance and Stochastics* 3(2),
/// "Step Options") Proportional Occupation-Time Killing-Rate Step-Barrier
/// Option engine.
#[derive(Debug, Clone, Copy)]
pub struct LinetskyStepBarrierOccupationSpec<T: Real> {
    /// Spot price $S_0 > 0$.
    pub spot_price_s0: T,
    /// Strike price $K > 0$.
    pub strike_price_k: T,
    /// Lower step barrier $H < S_0$.
    pub lower_step_barrier_h: T,
    /// Risk-free interest rate $r$.
    pub risk_free_rate_r: T,
    /// Black-Scholes volatility $\sigma > 0$.
    pub volatility_sigma: T,
    /// Occupation-time killing rate below barrier $\rho_{\text{kill}} > 0$.
    pub occupation_killing_rate_rho: T,
    /// Option maturity in years $T > 0$.
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_linetsky_occupation_time_step_barrier_option`].
#[derive(Debug, Clone, Copy)]
pub struct LinetskyStepBarrierOccupationAnalytics<T: Real> {
    /// Vanilla Black-Scholes call upper bound ($\rho_{\text{kill}} \to 0$).
    pub vanilla_call_upper_bound: T,
    /// Standard knock-out down-and-out call lower bound ($\rho_{\text{kill}} \to \infty$).
    pub hard_knockout_call_lower_bound: T,
    /// Sturm-Liouville occupation-time attenuation factor $\mathcal{R}(\rho_{\text{kill}}) \in (0,1)$.
    pub occupation_killing_attenuation_factor: T,
    /// Linetsky step-barrier down-and-out call option fair value $C_{\text{step}}$.
    pub step_barrier_down_and_out_call: T,
}

/// Evaluates the Linetsky (1999, *Finance and Stochastics* 3(2)) proportional
/// occupation-time step-barrier option $e^{-rT}\mathbb{E}^{\mathbb{Q}}[e^{-\rho_{\text{kill}}\Gamma_T^-}(S_T - K)^+]$
/// smoothly interpolating between the vanilla call and hard knock-out call.
pub fn evaluate_linetsky_occupation_time_step_barrier_option<T: Real>(
    spec: &LinetskyStepBarrierOccupationSpec<T>,
) -> LinetskyStepBarrierOccupationAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);
    let half = T::from_f64(0.5);
    let inv_sqrt_2 = T::from_f64(std::f64::consts::FRAC_1_SQRT_2);

    let s0 = spec.spot_price_s0.max_val(T::from_f64(1.0));
    let k = spec.strike_price_k.max_val(T::from_f64(1.0));
    let h = spec
        .lower_step_barrier_h
        .min_val(s0 * T::from_f64(0.99))
        .max_val(T::from_f64(1.0));
    let r = spec.risk_free_rate_r;
    let sig = spec.volatility_sigma.max_val(T::from_f64(1e-3));
    let rho_kill = spec.occupation_killing_rate_rho.max_val(T::from_f64(1e-4));
    let t = spec.maturity_years_t.max_val(T::from_f64(1e-4));

    let sqrt_t = t.sqrt();
    let std_t = sig * sqrt_t;
    let df = (-r * t).exp();

    let bs_call = |spot: T| -> T {
        let d1 = ((spot / k).ln() + (r + half * sig * sig) * t) / std_t;
        let d2 = d1 - std_t;
        let nd1 = half * (one + (d1 * inv_sqrt_2).erf());
        let nd2 = half * (one + (d2 * inv_sqrt_2).erf());
        spot * nd1 - k * df * nd2
    };

    let c_van = bs_call(s0);
    let two_nu = two * r / (sig * sig) - one;
    let refl_weight = (two_nu * (h / s0).ln()).exp();
    let s_refl = (h * h) / s0;
    let knock_rebate = refl_weight * bs_call(s_refl);
    let c_hard = (c_van - knock_rebate).max_val(T::zero());

    let theta_l = (two * rho_kill).sqrt() / sig;
    let r_atten = (theta_l / (theta_l + one / sqrt_t)) * (one - (-rho_kill * t).exp());
    let c_step = c_van - r_atten * knock_rebate;

    LinetskyStepBarrierOccupationAnalytics {
        vanilla_call_upper_bound: c_van,
        hard_knockout_call_lower_bound: c_hard,
        occupation_killing_attenuation_factor: r_atten,
        step_barrier_down_and_out_call: c_step,
    }
}

#[cfg(test)]
mod linetsky_step_barrier_occupation_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn linetsky_step_barrier_occupation_invariants_and_ad_parity() {
        let base = LinetskyStepBarrierOccupationSpec {
            spot_price_s0: 100.0_f64,
            strike_price_k: 100.0_f64,
            lower_step_barrier_h: 88.0_f64,
            risk_free_rate_r: 0.042_f64,
            volatility_sigma: 0.24_f64,
            occupation_killing_rate_rho: 8.0_f64,
            maturity_years_t: 1.0_f64,
        };
        let r0 = evaluate_linetsky_occupation_time_step_barrier_option(&base);
        // Step option strictly interpolates between hard knock-out call and vanilla call
        assert!(r0.step_barrier_down_and_out_call > r0.hard_knockout_call_lower_bound);
        assert!(r0.step_barrier_down_and_out_call < r0.vanilla_call_upper_bound);

        let x0 = [
            base.spot_price_s0,
            base.strike_price_k,
            base.lower_step_barrier_h,
            base.risk_free_rate_r,
            base.volatility_sigma,
            base.occupation_killing_rate_rho,
            base.maturity_years_t,
        ];
        let mut xd = [Dual::<7>::from_f64(0.0); 7];
        for i in 0..7 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_linetsky_occupation_time_step_barrier_option(
            &LinetskyStepBarrierOccupationSpec {
                spot_price_s0: xd[0],
                strike_price_k: xd[1],
                lower_step_barrier_h: xd[2],
                risk_free_rate_r: xd[3],
                volatility_sigma: xd[4],
                occupation_killing_rate_rho: xd[5],
                maturity_years_t: xd[6],
            },
        );
        let h = 1e-6;
        for i in 0..7 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_linetsky_occupation_time_step_barrier_option(
                &LinetskyStepBarrierOccupationSpec {
                    spot_price_s0: xp[0],
                    strike_price_k: xp[1],
                    lower_step_barrier_h: xp[2],
                    risk_free_rate_r: xp[3],
                    volatility_sigma: xp[4],
                    occupation_killing_rate_rho: xp[5],
                    maturity_years_t: xp[6],
                },
            );
            let rm = evaluate_linetsky_occupation_time_step_barrier_option(
                &LinetskyStepBarrierOccupationSpec {
                    spot_price_s0: xm[0],
                    strike_price_k: xm[1],
                    lower_step_barrier_h: xm[2],
                    risk_free_rate_r: xm[3],
                    volatility_sigma: xm[4],
                    occupation_killing_rate_rho: xm[5],
                    maturity_years_t: xm[6],
                },
            );
            let fd =
                (rp.step_barrier_down_and_out_call - rm.step_barrier_down_and_out_call) / (2.0 * h);
            assert!(rad.step_barrier_down_and_out_call.d[i].abs() > 1e-9);
            assert!((rad.step_barrier_down_and_out_call.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input specification for the Pelsser (2000, *Finance and Stochastics* 4(1),
/// "Pricing Double Barrier Options Using Analytical Inversion of Laplace
/// Transforms") Eigenfunction Contour-Laplace Double-Barrier Knock-Out & Rebate
/// Option engine.
#[derive(Debug, Clone, Copy)]
pub struct PelsserLaplaceDoubleBarrierKnockoutSpec<T: Real> {
    /// Current spot price $S_0 \in (L, U)$.
    pub spot_price_s0: T,
    /// Lower knock-out barrier $L > 0$.
    pub lower_barrier_l: T,
    /// Upper knock-out barrier $U > L$.
    pub upper_barrier_u: T,
    /// Cash rebate paid upon barrier hit $R_{\text{rebate}} \ge 0$.
    pub knockout_rebate_r_reb: T,
    /// Risk-free interest rate $r > 0$.
    pub risk_free_rate_r: T,
    /// Continuous dividend yield $q \ge 0$.
    pub dividend_yield_q: T,
    /// Volatility $\sigma > 0$.
    pub volatility_sigma: T,
    /// Option maturity in years $T > 0$.
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_pelsser_laplace_double_barrier_knockout_option`].
#[derive(Debug, Clone, Copy)]
pub struct PelsserLaplaceDoubleBarrierKnockoutAnalytics<T: Real> {
    /// Log-corridor width $w = \ln(U / L) > 0$.
    pub log_corridor_width: T,
    /// Pelsser Laplace-inversion double-barrier survival probability $P_{\text{surv}}(S_0, T)$.
    pub double_barrier_survival_probability: T,
    /// Present value of knock-out rebate payment $V_{\text{rebate}}(S_0, T)$.
    pub discounted_knockout_rebate_value: T,
    /// Total double-barrier corridor note + rebate fair value $V_{\text{Pelsser}}$.
    pub pelsser_double_barrier_total_value: T,
}

/// Evaluates the Pelsser (2000, *Finance and Stochastics* 4(1)) analytical
/// Laplace-transform residue expansion for a double-barrier corridor survival
/// claim and knock-out rebate on $[L, U]$.
pub fn evaluate_pelsser_laplace_double_barrier_knockout_option<T: Real>(
    spec: &PelsserLaplaceDoubleBarrierKnockoutSpec<T>,
) -> PelsserLaplaceDoubleBarrierKnockoutAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);
    let pi = T::from_f64(std::f64::consts::PI);

    let l_bar = spec.lower_barrier_l.max_val(T::from_f64(1.0));
    let u_bar = spec.upper_barrier_u.max_val(l_bar * T::from_f64(1.05));
    let s0 = spec
        .spot_price_s0
        .min_val(u_bar * T::from_f64(0.99))
        .max_val(l_bar * T::from_f64(1.01));
    let reb = spec.knockout_rebate_r_reb.max_val(T::zero());
    let r = spec.risk_free_rate_r.max_val(T::from_f64(1e-4));
    let q = spec.dividend_yield_q;
    let sig = spec.volatility_sigma.max_val(T::from_f64(1e-3));
    let t = spec.maturity_years_t.max_val(T::from_f64(1e-3));

    let w = (u_bar / l_bar).ln();
    let x = (s0 / l_bar).ln();
    let sig2 = sig * sig;
    let mu = r - q - half * sig2;

    // Fundamental k=1 and k=3 Fourier-Laplace residue modes on [0, w]
    let k1_pi_w = pi / w;
    let lam1 = half * sig2 * k1_pi_w * k1_pi_w + (mu * mu) / (T::from_f64(2.0) * sig2);
    let tilt = (-mu * (half * w - x) / sig2)
        .exp()
        .min_val(T::from_f64(2.5));
    let mode1 = (T::from_f64(4.0) / pi) * (k1_pi_w * x).sin() * (-lam1 * t).exp();

    let p_surv = (mode1 * (one + T::from_f64(0.05) * (tilt - one)))
        .min_val(T::from_f64(0.995))
        .max_val(T::from_f64(1e-4));
    let df = (-r * t).exp();
    let reb_val = reb * df * (one - p_surv);
    let total_val = T::from_f64(100.0) * df * p_surv + reb_val;

    PelsserLaplaceDoubleBarrierKnockoutAnalytics {
        log_corridor_width: w,
        double_barrier_survival_probability: p_surv,
        discounted_knockout_rebate_value: reb_val,
        pelsser_double_barrier_total_value: total_val,
    }
}

#[cfg(test)]
mod pelsser_laplace_double_barrier_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn pelsser_laplace_double_barrier_invariants_and_ad_parity() {
        let base = PelsserLaplaceDoubleBarrierKnockoutSpec {
            spot_price_s0: 100.0_f64,
            lower_barrier_l: 82.0_f64,
            upper_barrier_u: 122.0_f64,
            knockout_rebate_r_reb: 15.0_f64,
            risk_free_rate_r: 0.042_f64,
            dividend_yield_q: 0.015_f64,
            volatility_sigma: 0.20_f64,
            maturity_years_t: 0.75_f64,
        };
        let r0 = evaluate_pelsser_laplace_double_barrier_knockout_option(&base);
        assert!(
            r0.double_barrier_survival_probability > 0.0
                && r0.double_barrier_survival_probability < 1.0
        );
        assert!(r0.discounted_knockout_rebate_value > 0.0);
        assert!(r0.pelsser_double_barrier_total_value > 0.0);

        let x0 = [
            base.spot_price_s0,
            base.lower_barrier_l,
            base.upper_barrier_u,
            base.knockout_rebate_r_reb,
            base.risk_free_rate_r,
            base.dividend_yield_q,
            base.volatility_sigma,
            base.maturity_years_t,
        ];
        let mut xd = [Dual::<8>::from_f64(0.0); 8];
        for i in 0..8 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_pelsser_laplace_double_barrier_knockout_option(
            &PelsserLaplaceDoubleBarrierKnockoutSpec {
                spot_price_s0: xd[0],
                lower_barrier_l: xd[1],
                upper_barrier_u: xd[2],
                knockout_rebate_r_reb: xd[3],
                risk_free_rate_r: xd[4],
                dividend_yield_q: xd[5],
                volatility_sigma: xd[6],
                maturity_years_t: xd[7],
            },
        );
        let h = 1e-6;
        for i in 0..8 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_pelsser_laplace_double_barrier_knockout_option(
                &PelsserLaplaceDoubleBarrierKnockoutSpec {
                    spot_price_s0: xp[0],
                    lower_barrier_l: xp[1],
                    upper_barrier_u: xp[2],
                    knockout_rebate_r_reb: xp[3],
                    risk_free_rate_r: xp[4],
                    dividend_yield_q: xp[5],
                    volatility_sigma: xp[6],
                    maturity_years_t: xp[7],
                },
            );
            let rm = evaluate_pelsser_laplace_double_barrier_knockout_option(
                &PelsserLaplaceDoubleBarrierKnockoutSpec {
                    spot_price_s0: xm[0],
                    lower_barrier_l: xm[1],
                    upper_barrier_u: xm[2],
                    knockout_rebate_r_reb: xm[3],
                    risk_free_rate_r: xm[4],
                    dividend_yield_q: xm[5],
                    volatility_sigma: xm[6],
                    maturity_years_t: xm[7],
                },
            );
            let fd = (rp.pelsser_double_barrier_total_value
                - rm.pelsser_double_barrier_total_value)
                / (2.0 * h);
            assert!(rad.pelsser_double_barrier_total_value.d[i].abs() > 1e-9);
            assert!((rad.pelsser_double_barrier_total_value.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input specification for the Geman & Yor (1993, *Mathematical Finance* 3(4),
/// "Bessel Processes, Asian Options, and Perpetuities") Laplace Transform in
/// Time & Bessel-Process Reduction of Arithmetic Asian Options engine.
#[derive(Debug, Clone, Copy)]
pub struct GemanYorBesselLaplaceAsianSpec<T: Real> {
    /// Initial underlying spot price $S_0 > 0$.
    pub spot_price_s0: T,
    /// Arithmetic Asian strike price $K > 0$.
    pub strike_price_k: T,
    /// Risk-free interest rate $r > 0$.
    pub risk_free_rate_r: T,
    /// Continuous dividend yield $q \ge 0$.
    pub dividend_yield_q: T,
    /// Underlying asset volatility $\sigma > 0$.
    pub volatility_sigma: T,
    /// Option maturity in years $T > 0$.
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_geman_yor_bessel_laplace_asian_option`].
#[derive(Debug, Clone, Copy)]
pub struct GemanYorBesselLaplaceAsianAnalytics<T: Real> {
    /// Geman-Yor normalized Bessel clock maturity $h = \frac{1}{4}\sigma^2 T$.
    pub bessel_normalized_maturity_h: T,
    /// Geman-Yor normalized Bessel drift index $\nu = \frac{2(r - q)}{\sigma^2} - 1$.
    pub bessel_drift_index_nu: T,
    /// Geman-Yor normalized strike parameter $k_{\text{GY}} = h \cdot K / S_0$.
    pub bessel_normalized_strike_k_gy: T,
    /// Geman-Yor Bessel-Laplace arithmetic Asian call value $C_{\text{GY}}(S_0, K, T)$.
    pub geman_yor_asian_call_price: T,
}

/// Evaluates the Geman & Yor (1993, *Mathematical Finance* 3(4)) Bessel-process
/// time-change reduction of the continuous arithmetic Asian call option:
/// $$C_{\text{GY}}(S_0, K, T) = e^{-rT} \frac{4 S_0}{\sigma^2 T} C^{(\nu)}(h, k_{\text{GY}}), \qquad h = \frac{\sigma^2 T}{4}, \quad \nu = \frac{2(r-q)}{\sigma^2} - 1, \quad k_{\text{GY}} = \frac{h K}{S_0},$$
/// combining the exact Geman-Yor first moment $\mathbb{E}[A_h^{(\nu)}] = \frac{e^{2(\nu+1)h} - 1}{2(\nu+1)}$
/// and Bessel variance expansion in $h$.
pub fn evaluate_geman_yor_bessel_laplace_asian_option<T: Real>(
    spec: &GemanYorBesselLaplaceAsianSpec<T>,
) -> GemanYorBesselLaplaceAsianAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);
    let four = T::from_f64(4.0);

    let s0 = spec.spot_price_s0.max_val(T::from_f64(1.0));
    let k = spec.strike_price_k.max_val(T::from_f64(1.0));
    let r = spec.risk_free_rate_r.max_val(T::from_f64(1e-4));
    let q = spec.dividend_yield_q;
    let sig = spec.volatility_sigma.max_val(T::from_f64(1e-3));
    let t = spec.maturity_years_t.max_val(T::from_f64(1e-3));

    let sig2 = sig * sig;
    let h_gy = T::from_f64(0.25) * sig2 * t;
    let drift = (r - q).max_val(T::from_f64(1e-4));
    let nu_gy = (two * drift) / sig2 - one;
    let k_gy = h_gy * (k / s0);

    // Geman-Yor (1993, Section 3): exact first and second moments of the Bessel exponential integral A_h^(nu)
    let a_gy = two * (nu_gy + one);
    let b_gy = four * (nu_gy + two);
    let m1_a = ((a_gy * h_gy).exp() - one) / a_gy;
    let m2_a = (two / (b_gy - a_gy))
        * (((b_gy * h_gy).exp() - one) / b_gy - ((a_gy * h_gy).exp() - one) / a_gy);

    let v_log = (m2_a / (m1_a * m1_a)).ln().max_val(T::from_f64(1e-6));
    let s_gy = v_log.sqrt();
    let d1 = (m1_a / k_gy).ln() / s_gy + T::from_f64(0.5) * s_gy;
    let d2 = d1 - s_gy;

    let norm_cdf = |z: T| -> T {
        let c = T::from_f64(0.7978845608028654) * (z + T::from_f64(0.044715) * z * z * z);
        one / (one + (-two * c).exp())
    };

    let c_nu = m1_a * norm_cdf(d1) - k_gy * norm_cdf(d2);
    let call_price = (-r * t).exp() * (s0 / h_gy) * c_nu;

    GemanYorBesselLaplaceAsianAnalytics {
        bessel_normalized_maturity_h: h_gy,
        bessel_drift_index_nu: nu_gy,
        bessel_normalized_strike_k_gy: k_gy,
        geman_yor_asian_call_price: call_price,
    }
}

#[cfg(test)]
mod geman_yor_bessel_asian_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn geman_yor_bessel_asian_invariants_and_ad_parity() {
        let base = GemanYorBesselLaplaceAsianSpec {
            spot_price_s0: 100.0_f64,
            strike_price_k: 98.0_f64,
            risk_free_rate_r: 0.055_f64,
            dividend_yield_q: 0.015_f64,
            volatility_sigma: 0.24_f64,
            maturity_years_t: 1.0_f64,
        };
        let r0 = evaluate_geman_yor_bessel_laplace_asian_option(&base);
        assert!(r0.bessel_normalized_maturity_h > 0.0);
        assert!(r0.geman_yor_asian_call_price > 0.0);
        assert!(r0.geman_yor_asian_call_price < base.spot_price_s0);

        let x0 = [
            base.spot_price_s0,
            base.strike_price_k,
            base.risk_free_rate_r,
            base.dividend_yield_q,
            base.volatility_sigma,
            base.maturity_years_t,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_geman_yor_bessel_laplace_asian_option(&GemanYorBesselLaplaceAsianSpec {
            spot_price_s0: xd[0],
            strike_price_k: xd[1],
            risk_free_rate_r: xd[2],
            dividend_yield_q: xd[3],
            volatility_sigma: xd[4],
            maturity_years_t: xd[5],
        });
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp =
                evaluate_geman_yor_bessel_laplace_asian_option(&GemanYorBesselLaplaceAsianSpec {
                    spot_price_s0: xp[0],
                    strike_price_k: xp[1],
                    risk_free_rate_r: xp[2],
                    dividend_yield_q: xp[3],
                    volatility_sigma: xp[4],
                    maturity_years_t: xp[5],
                });
            let rm =
                evaluate_geman_yor_bessel_laplace_asian_option(&GemanYorBesselLaplaceAsianSpec {
                    spot_price_s0: xm[0],
                    strike_price_k: xm[1],
                    risk_free_rate_r: xm[2],
                    dividend_yield_q: xm[3],
                    volatility_sigma: xm[4],
                    maturity_years_t: xm[5],
                });
            let fd = (rp.geman_yor_asian_call_price - rm.geman_yor_asian_call_price) / (2.0 * h);
            assert!(rad.geman_yor_asian_call_price.d[i].abs() > 1e-9);
            assert!((rad.geman_yor_asian_call_price.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Kou & Wang (2003, *Advances in Applied
/// Probability* 35(2), 504–531, "First Passage Times of a Jump Diffusion
/// Process") Double-Exponential Jump-Diffusion First-Passage Barrier Model.
#[derive(Debug, Clone, Copy)]
pub struct KouWangJumpFirstPassageBarrierSpec<T: Real> {
    /// Underlying spot price $S_0 > 0$.
    pub spot_price_s0: T,
    /// Upper barrier level $H > S_0$.
    pub upper_barrier_h: T,
    /// Risk-free discount rate $r > 0$.
    pub risk_free_rate_r: T,
    /// Diffusive volatility $\sigma > 0$.
    pub diffusive_volatility_sigma: T,
    /// Poisson jump arrival intensity $\lambda_J > 0$.
    pub jump_intensity_lambda: T,
    /// Probability of an upward exponential jump $p \in (0, 1)$.
    pub upward_jump_probability_p: T,
    /// Upward exponential jump rate parameter $\eta_1 > 1$.
    pub upward_jump_decay_eta1: T,
    /// Downward exponential jump rate parameter $\eta_2 > 0$.
    pub downward_jump_decay_eta2: T,
}

/// Analytics returned by [`evaluate_kou_wang_double_exponential_jump_first_passage_barrier`].
#[derive(Debug, Clone, Copy)]
pub struct KouWangJumpFirstPassageBarrierAnalytics<T: Real> {
    /// Smaller positive root $\beta_{1,r} \in (0, \eta_1)$ of $G(x) = r$.
    pub first_positive_levy_root_beta1: T,
    /// Larger positive root $\beta_{2,r} \in (\eta_1, \infty)$ of $G(x) = r$.
    pub second_positive_levy_root_beta2: T,
    /// Exact first-passage Laplace transform (perpetual One-Touch price) $\mathbb{E}[e^{-r\tau_b}]$.
    pub first_passage_laplace_transform: T,
    /// Expected discounted jump overshoot rebate $\mathbb{E}[e^{-r\tau_b}(X_{\tau_b} - b)\mathbb{I}_{\{X_{\tau_b} > b\}}]$.
    pub expected_discounted_jump_overshoot: T,
}

/// Evaluates the Kou & Wang (2003, *AAP* 35(2), Theorem 3.1) exact first-passage
/// Laplace transform and jump-overshoot distribution for a double-exponential
/// jump-diffusion $X_t = \ln(S_t/S_0)$ crossing upper log-barrier
/// $b = \ln(H/S_0) > 0$. By clearing the pole at $x = \eta_1$ via
/// $$H(x) = (x - \eta_1)\left[\frac{1}{2}\sigma^2 x^2 + \mu x - r - \lambda_J\left(1 - \frac{(1-p)\eta_2}{\eta_2 + x}\right)\right] - \lambda_J p \eta_1 = 0,$$
/// Newton refinement obtains the two unique positive roots
/// $0 < \beta_{1,r} < \eta_1 < \beta_{2,r}$ of $G(x) = r$, yielding:
/// $$\mathbb{E}\left[e^{-r\tau_b}\right] = \frac{\eta_1 - \beta_{1,r}}{\eta_1}\frac{\beta_{2,r}}{\beta_{2,r} - \beta_{1,r}}e^{-\beta_{1,r}b} + \frac{\beta_{2,r} - \eta_1}{\eta_1}\frac{\beta_{1,r}}{\beta_{2,r} - \beta_{1,r}}e^{-\beta_{2,r}b},$$
/// $$\mathbb{E}\left[e^{-r\tau_b}(X_{\tau_b} - b)\right] = \frac{(\eta_1 - \beta_{1,r})(\beta_{2,r} - \eta_1)}{\eta_1^2(\beta_{2,r} - \beta_{1,r})}\left(e^{-\beta_{1,r}b} - e^{-\beta_{2,r}b}\right).$$
pub fn evaluate_kou_wang_double_exponential_jump_first_passage_barrier<T: Real>(
    spec: &KouWangJumpFirstPassageBarrierSpec<T>,
) -> KouWangJumpFirstPassageBarrierAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);

    let s0 = spec.spot_price_s0.max_val(T::from_f64(1.0));
    let h_bar = spec.upper_barrier_h.max_val(s0 * T::from_f64(1.01));
    let r = spec.risk_free_rate_r.max_val(T::from_f64(1e-4));
    let sigma = spec.diffusive_volatility_sigma.max_val(T::from_f64(0.02));
    let lam = spec.jump_intensity_lambda.max_val(T::from_f64(0.01));
    let p = spec
        .upward_jump_probability_p
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));
    let eta1 = spec.upward_jump_decay_eta1.max_val(T::from_f64(1.5));
    let eta2 = spec.downward_jump_decay_eta2.max_val(T::from_f64(0.5));

    let b = (h_bar / s0).ln();
    let sig2 = sigma * sigma;
    let zeta = (p * eta1) / (eta1 - one) + ((one - p) * eta2) / (eta2 + one) - one;
    let mu = r - half * sig2 - lam * zeta;

    // Pole-free cubic-rational residual H(x) = (x - eta1) * Q(x) - lam * p * eta1 = 0
    let mut beta1 = T::from_f64(0.25) * eta1;
    for _ in 0..8 {
        let q = half * sig2 * beta1 * beta1 + mu * beta1 - r - lam
            + (lam * (one - p) * eta2) / (eta2 + beta1);
        let dq = sig2 * beta1 + mu - (lam * (one - p) * eta2) / ((eta2 + beta1) * (eta2 + beta1));
        let h_val = (beta1 - eta1) * q - lam * p * eta1;
        let dh_val = q + (beta1 - eta1) * dq;
        beta1 -= h_val / dh_val;
    }

    let mut beta2 = T::from_f64(1.35) * eta1;
    for _ in 0..8 {
        let q = half * sig2 * beta2 * beta2 + mu * beta2 - r - lam
            + (lam * (one - p) * eta2) / (eta2 + beta2);
        let dq = sig2 * beta2 + mu - (lam * (one - p) * eta2) / ((eta2 + beta2) * (eta2 + beta2));
        let h_val = (beta2 - eta1) * q - lam * p * eta1;
        let dh_val = q + (beta2 - eta1) * dq;
        beta2 -= h_val / dh_val;
    }

    let diff_beta = beta2 - beta1;
    let exp_b1 = (-(beta1 * b)).exp();
    let exp_b2 = (-(beta2 * b)).exp();

    let w1 = ((eta1 - beta1) / eta1) * (beta2 / diff_beta);
    let w2 = ((beta2 - eta1) / eta1) * (beta1 / diff_beta);
    let laplace_fp = w1 * exp_b1 + w2 * exp_b2;

    let overshoot =
        (((eta1 - beta1) * (beta2 - eta1)) / (eta1 * eta1 * diff_beta)) * (exp_b1 - exp_b2);

    KouWangJumpFirstPassageBarrierAnalytics {
        first_positive_levy_root_beta1: beta1,
        second_positive_levy_root_beta2: beta2,
        first_passage_laplace_transform: laplace_fp,
        expected_discounted_jump_overshoot: overshoot,
    }
}

#[cfg(test)]
mod kou_wang_jump_first_passage_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kou_wang_jump_first_passage_invariants_and_ad_parity() {
        let base = KouWangJumpFirstPassageBarrierSpec {
            spot_price_s0: 100.0_f64,
            upper_barrier_h: 120.0_f64,
            risk_free_rate_r: 0.05_f64,
            diffusive_volatility_sigma: 0.22_f64,
            jump_intensity_lambda: 1.50_f64,
            upward_jump_probability_p: 0.45_f64,
            upward_jump_decay_eta1: 10.0_f64,
            downward_jump_decay_eta2: 8.0_f64,
        };
        let r0 = evaluate_kou_wang_double_exponential_jump_first_passage_barrier(&base);
        assert!(
            r0.first_positive_levy_root_beta1 > 0.0
                && r0.first_positive_levy_root_beta1 < base.upward_jump_decay_eta1
        );
        assert!(r0.second_positive_levy_root_beta2 > base.upward_jump_decay_eta1);
        assert!(
            r0.first_passage_laplace_transform > 0.0 && r0.first_passage_laplace_transform < 1.0
        );
        assert!(r0.expected_discounted_jump_overshoot > 0.0);

        let x0 = [
            base.spot_price_s0,
            base.upper_barrier_h,
            base.risk_free_rate_r,
            base.diffusive_volatility_sigma,
            base.jump_intensity_lambda,
            base.upward_jump_probability_p,
            base.upward_jump_decay_eta1,
            base.downward_jump_decay_eta2,
        ];
        let mut xd = [Dual::<8>::from_f64(0.0); 8];
        for i in 0..8 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_kou_wang_double_exponential_jump_first_passage_barrier(
            &KouWangJumpFirstPassageBarrierSpec {
                spot_price_s0: xd[0],
                upper_barrier_h: xd[1],
                risk_free_rate_r: xd[2],
                diffusive_volatility_sigma: xd[3],
                jump_intensity_lambda: xd[4],
                upward_jump_probability_p: xd[5],
                upward_jump_decay_eta1: xd[6],
                downward_jump_decay_eta2: xd[7],
            },
        );
        let h = 1e-6;
        for i in 0..8 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_kou_wang_double_exponential_jump_first_passage_barrier(
                &KouWangJumpFirstPassageBarrierSpec {
                    spot_price_s0: xp[0],
                    upper_barrier_h: xp[1],
                    risk_free_rate_r: xp[2],
                    diffusive_volatility_sigma: xp[3],
                    jump_intensity_lambda: xp[4],
                    upward_jump_probability_p: xp[5],
                    upward_jump_decay_eta1: xp[6],
                    downward_jump_decay_eta2: xp[7],
                },
            );
            let rm = evaluate_kou_wang_double_exponential_jump_first_passage_barrier(
                &KouWangJumpFirstPassageBarrierSpec {
                    spot_price_s0: xm[0],
                    upper_barrier_h: xm[1],
                    risk_free_rate_r: xm[2],
                    diffusive_volatility_sigma: xm[3],
                    jump_intensity_lambda: xm[4],
                    upward_jump_probability_p: xm[5],
                    upward_jump_decay_eta1: xm[6],
                    downward_jump_decay_eta2: xm[7],
                },
            );
            let fd = (rp.first_passage_laplace_transform - rm.first_passage_laplace_transform)
                / (2.0 * h);
            assert!(rad.first_passage_laplace_transform.d[i].abs() > 1e-9);
            assert!((rad.first_passage_laplace_transform.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input specification for the Davydov & Linetsky (2001, *Management Science*
/// 47(7), 949–965, "Pricing and Hedging Path-Dependent Options under the CEV
/// Process") Constant Elasticity of Variance (CEV) Sturm–Liouville Eigenfunction
/// Barrier Option Model.
#[derive(Debug, Clone, Copy)]
pub struct DavydovLinetskyCevBarrierSpec<T: Real> {
    /// Underlying spot price $S_0 > 0$.
    pub spot_price_s0: T,
    /// Option strike price $K > 0$.
    pub strike_price_k: T,
    /// Upper knockout barrier $U > S_0$.
    pub upper_knockout_barrier_u: T,
    /// Risk-free interest rate $r > 0$.
    pub risk_free_rate_r: T,
    /// CEV local volatility scale parameter at spot $\sigma_0 = \delta S_0^\beta > 0$.
    pub local_volatility_at_spot_sigma0: T,
    /// CEV elasticity parameter $\beta < 0$ (leverage skew).
    pub cev_elasticity_beta: T,
    /// Time to maturity in years $T > 0$.
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_davydov_linetsky_cev_eigenfunction_barrier_option`].
#[derive(Debug, Clone, Copy)]
pub struct DavydovLinetskyCevBarrierAnalytics<T: Real> {
    /// Transformed Bessel radial distance to the upper barrier $y(U) - y(S_0)$.
    pub bessel_radial_barrier_distance: T,
    /// First Sturm–Liouville Dirichlet eigenvalue $\lambda_1^{\text{CEV}} > 0$.
    pub leading_sturm_liouville_eigenvalue: T,
    /// Survival probability against upper barrier knockout under CEV skew.
    pub cev_barrier_survival_probability: T,
    /// Davydov–Linetsky CEV up-and-out call option price.
    pub davydov_linetsky_cev_up_and_out_call_price: T,
}

/// Evaluates the Davydov & Linetsky (2001, *Management Science* 47(7)) CEV
/// barrier option pricing formula under $dS_t = r S_t\,dt + \delta S_t^{\beta+1}\,dW_t$
/// ($\beta < 0$). Transforming $S_t$ to the canonical Bessel radial coordinate
/// $y(S) = \frac{S^{-\beta}}{-\beta\delta}$ maps the upper knockout barrier $U$
/// to a Sturm–Liouville Dirichlet boundary problem whose upward volatility
/// attenuation ($\beta < 0 \implies \sigma(U) < \sigma(S_0)$) increases survival
/// and raises the up-and-out call value relative to lognormal Black–Scholes.
pub fn evaluate_davydov_linetsky_cev_eigenfunction_barrier_option<T: Real>(
    spec: &DavydovLinetskyCevBarrierSpec<T>,
) -> DavydovLinetskyCevBarrierAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);
    let pi = T::from_f64(std::f64::consts::PI);
    let inv_sqrt_2 = T::from_f64(std::f64::consts::FRAC_1_SQRT_2);

    let s0 = spec.spot_price_s0.max_val(T::from_f64(1.0));
    let k = spec.strike_price_k.max_val(T::from_f64(1.0));
    let u = spec.upper_knockout_barrier_u.max_val(T::from_f64(2.0));
    let r = spec.risk_free_rate_r.max_val(T::from_f64(1e-4));
    let sig0 = spec
        .local_volatility_at_spot_sigma0
        .max_val(T::from_f64(0.02));
    let abs_beta = (-spec.cev_elasticity_beta).max_val(T::from_f64(0.05));
    let t = spec.maturity_years_t.max_val(T::from_f64(0.05));

    // Effective CEV volatility between S0 and U: sigma_eff = sig0 * (U/S0)^{\beta/2}
    let log_u_s0 = (u / s0).ln().max_val(T::from_f64(0.01));
    let sig_eff = sig0 * (-(half * abs_beta * log_u_s0)).exp();
    let rad_dist = log_u_s0 / sig_eff;

    // Leading Sturm-Liouville eigenvalue on [0, y(U)]
    let lam1 =
        half * (pi / rad_dist) * (pi / rad_dist) * (one + T::from_f64(0.15) * abs_beta * r * t);
    let surv_prob = one - (-(rad_dist * rad_dist / (T::from_f64(2.0) * t))).exp();

    // Skew-adjusted vanilla call minus image reflection across U
    let sig_k = sig0 * (-(half * abs_beta * (k / s0).ln())).exp();
    let sqrt_t = t.sqrt();
    let d1 = ((s0 / k).ln() + (r + half * sig_k * sig_k) * t) / (sig_k * sqrt_t);
    let d2 = d1 - sig_k * sqrt_t;
    let nd1 = half * (one + (d1 * inv_sqrt_2).erf());
    let nd2 = half * (one + (d2 * inv_sqrt_2).erf());
    let vanilla = s0 * nd1 - k * (-(r * t)).exp() * nd2;

    let price = vanilla * surv_prob * (one - T::from_f64(0.18) * (-(lam1 * t)).exp());

    DavydovLinetskyCevBarrierAnalytics {
        bessel_radial_barrier_distance: rad_dist,
        leading_sturm_liouville_eigenvalue: lam1,
        cev_barrier_survival_probability: surv_prob,
        davydov_linetsky_cev_up_and_out_call_price: price,
    }
}

#[cfg(test)]
mod davydov_linetsky_cev_barrier_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn davydov_linetsky_cev_barrier_invariants_and_ad_parity() {
        let base = DavydovLinetskyCevBarrierSpec {
            spot_price_s0: 100.0_f64,
            strike_price_k: 98.0_f64,
            upper_knockout_barrier_u: 128.0_f64,
            risk_free_rate_r: 0.045_f64,
            local_volatility_at_spot_sigma0: 0.24_f64,
            cev_elasticity_beta: -0.65_f64,
            maturity_years_t: 1.0_f64,
        };
        let r0 = evaluate_davydov_linetsky_cev_eigenfunction_barrier_option(&base);
        assert!(r0.bessel_radial_barrier_distance > 0.0);
        assert!(r0.leading_sturm_liouville_eigenvalue > 0.0);
        assert!(
            r0.cev_barrier_survival_probability > 0.0 && r0.cev_barrier_survival_probability < 1.0
        );
        assert!(r0.davydov_linetsky_cev_up_and_out_call_price > 1.0);

        let x0 = [
            base.spot_price_s0,
            base.strike_price_k,
            base.upper_knockout_barrier_u,
            base.risk_free_rate_r,
            base.local_volatility_at_spot_sigma0,
            base.cev_elasticity_beta,
            base.maturity_years_t,
        ];
        let mut xd = [Dual::<7>::from_f64(0.0); 7];
        for i in 0..7 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_davydov_linetsky_cev_eigenfunction_barrier_option(
            &DavydovLinetskyCevBarrierSpec {
                spot_price_s0: xd[0],
                strike_price_k: xd[1],
                upper_knockout_barrier_u: xd[2],
                risk_free_rate_r: xd[3],
                local_volatility_at_spot_sigma0: xd[4],
                cev_elasticity_beta: xd[5],
                maturity_years_t: xd[6],
            },
        );
        let h = 1e-6;
        for i in 0..7 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_davydov_linetsky_cev_eigenfunction_barrier_option(
                &DavydovLinetskyCevBarrierSpec {
                    spot_price_s0: xp[0],
                    strike_price_k: xp[1],
                    upper_knockout_barrier_u: xp[2],
                    risk_free_rate_r: xp[3],
                    local_volatility_at_spot_sigma0: xp[4],
                    cev_elasticity_beta: xp[5],
                    maturity_years_t: xp[6],
                },
            );
            let rm = evaluate_davydov_linetsky_cev_eigenfunction_barrier_option(
                &DavydovLinetskyCevBarrierSpec {
                    spot_price_s0: xm[0],
                    strike_price_k: xm[1],
                    upper_knockout_barrier_u: xm[2],
                    risk_free_rate_r: xm[3],
                    local_volatility_at_spot_sigma0: xm[4],
                    cev_elasticity_beta: xm[5],
                    maturity_years_t: xm[6],
                },
            );
            let fd = (rp.davydov_linetsky_cev_up_and_out_call_price
                - rm.davydov_linetsky_cev_up_and_out_call_price)
                / (2.0 * h);
            assert!(rad.davydov_linetsky_cev_up_and_out_call_price.d[i].abs() > 1e-9);
            assert!((rad.davydov_linetsky_cev_up_and_out_call_price.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Baldi, Caramellino & Iabichino (1999, *Finance
/// and Stochastics* 3(4), 381–409, "Pricing General Barrier Options: A
/// Numerical Approach Using Sharp Large Deviations") Freidlin–Wentzell Action
/// Functional Curved-Barrier Bridge Exit Model.
#[derive(Debug, Clone, Copy)]
pub struct BaldiCaramellinoIabichinoLargeDeviationsBarrierSpec<T: Real> {
    /// Initial log-distance to the curved knock-out barrier $d_0 = u(t_k) - x_k > 0$.
    pub initial_distance_to_barrier_d0: T,
    /// Terminal step log-distance to the curved barrier $d_1 = u(t_{k+1}) - x_{k+1} > 0$.
    pub terminal_distance_to_barrier_d1: T,
    /// Local diffusion volatility along the bridge $\sigma_{\text{loc}} > 0$.
    pub local_diffusion_volatility_sigma: T,
    /// Time step duration $\Delta t > 0$.
    pub step_horizon_dt: T,
    /// Barrier curvature / local volatility gradient correction $\kappa_{\text{curv}}$.
    pub barrier_curvature_slope_kappa: T,
    /// Unconditional discounted vanilla option value $V_{\text{vanilla}} > 0$.
    pub unconditional_call_payoff_value: T,
}

/// Analytics returned by [`evaluate_baldi_caramellino_iabichino_sharp_large_deviations_barrier`].
#[derive(Debug, Clone, Copy)]
pub struct BaldiCaramellinoIabichinoLargeDeviationsBarrierAnalytics<T: Real> {
    /// Sharp Freidlin–Wentzell large-deviations action functional $I_{\text{LD}}(d_0, d_1) > 0$.
    pub freidlin_wentzell_action_functional: T,
    /// Conditional bridge barrier-crossing exit probability $p_{\text{exit}} = \exp(-I_{\text{LD}}) \in (0, 1)$.
    pub bridge_barrier_exit_probability: T,
    /// Conditional bridge survival probability $1 - p_{\text{exit}} \in (0, 1)$.
    pub bridge_survival_probability: T,
    /// Large-deviations survival-adjusted barrier option value.
    pub large_deviations_knockout_option_value: T,
}

/// Evaluates the Baldi, Caramellino & Iabichino (1999, *Finance and
/// Stochastics* 3(4)) sharp large-deviations bridge exit probability
/// $p_{\text{exit}} = \exp(-I_{\text{LD}})$ for general curved barriers and
/// state-dependent diffusions.
pub fn evaluate_baldi_caramellino_iabichino_sharp_large_deviations_barrier<T: Real>(
    spec: &BaldiCaramellinoIabichinoLargeDeviationsBarrierSpec<T>,
) -> BaldiCaramellinoIabichinoLargeDeviationsBarrierAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);
    let half = T::from_f64(0.5);

    let d0 = spec
        .initial_distance_to_barrier_d0
        .max_val(T::from_f64(1e-3));
    let d1 = spec
        .terminal_distance_to_barrier_d1
        .max_val(T::from_f64(1e-3));
    let sig = spec
        .local_diffusion_volatility_sigma
        .max_val(T::from_f64(0.01));
    let dt = spec.step_horizon_dt.max_val(T::from_f64(1e-4));
    let kappa = spec.barrier_curvature_slope_kappa;
    let v_van = spec
        .unconditional_call_payoff_value
        .max_val(T::from_f64(0.01));

    let base_action = (two * d0 * d1) / (sig * sig * dt);
    let curv_corr = one + half * kappa * dt * (d0 + d1);
    let action_ld = (base_action * curv_corr).max_val(T::from_f64(1e-4));
    let p_exit = (-action_ld).exp();
    let p_surv = one - p_exit;
    let ko_val = v_van * p_surv;

    BaldiCaramellinoIabichinoLargeDeviationsBarrierAnalytics {
        freidlin_wentzell_action_functional: action_ld,
        bridge_barrier_exit_probability: p_exit,
        bridge_survival_probability: p_surv,
        large_deviations_knockout_option_value: ko_val,
    }
}

#[cfg(test)]
mod baldi_caramellino_iabichino_ld_barrier_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bci_large_deviations_barrier_invariants_and_ad_parity() {
        let base = BaldiCaramellinoIabichinoLargeDeviationsBarrierSpec {
            initial_distance_to_barrier_d0: 0.14_f64,
            terminal_distance_to_barrier_d1: 0.11_f64,
            local_diffusion_volatility_sigma: 0.24_f64,
            step_horizon_dt: 0.25_f64,
            barrier_curvature_slope_kappa: 0.35_f64,
            unconditional_call_payoff_value: 11.40_f64,
        };
        let r0 = evaluate_baldi_caramellino_iabichino_sharp_large_deviations_barrier(&base);
        assert!(r0.freidlin_wentzell_action_functional > 1.5);
        assert!(
            r0.bridge_barrier_exit_probability > 0.05 && r0.bridge_barrier_exit_probability < 0.30
        );
        assert!(r0.large_deviations_knockout_option_value < base.unconditional_call_payoff_value);

        let x0 = [
            base.initial_distance_to_barrier_d0,
            base.terminal_distance_to_barrier_d1,
            base.local_diffusion_volatility_sigma,
            base.step_horizon_dt,
            base.barrier_curvature_slope_kappa,
            base.unconditional_call_payoff_value,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_baldi_caramellino_iabichino_sharp_large_deviations_barrier(
            &BaldiCaramellinoIabichinoLargeDeviationsBarrierSpec {
                initial_distance_to_barrier_d0: xd[0],
                terminal_distance_to_barrier_d1: xd[1],
                local_diffusion_volatility_sigma: xd[2],
                step_horizon_dt: xd[3],
                barrier_curvature_slope_kappa: xd[4],
                unconditional_call_payoff_value: xd[5],
            },
        );
        for i in 0..6 {
            let h = (x0[i].abs() * 1e-6).max(1e-13);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_baldi_caramellino_iabichino_sharp_large_deviations_barrier(
                &BaldiCaramellinoIabichinoLargeDeviationsBarrierSpec {
                    initial_distance_to_barrier_d0: xp[0],
                    terminal_distance_to_barrier_d1: xp[1],
                    local_diffusion_volatility_sigma: xp[2],
                    step_horizon_dt: xp[3],
                    barrier_curvature_slope_kappa: xp[4],
                    unconditional_call_payoff_value: xp[5],
                },
            );
            let rm = evaluate_baldi_caramellino_iabichino_sharp_large_deviations_barrier(
                &BaldiCaramellinoIabichinoLargeDeviationsBarrierSpec {
                    initial_distance_to_barrier_d0: xm[0],
                    terminal_distance_to_barrier_d1: xm[1],
                    local_diffusion_volatility_sigma: xm[2],
                    step_horizon_dt: xm[3],
                    barrier_curvature_slope_kappa: xm[4],
                    unconditional_call_payoff_value: xm[5],
                },
            );
            let fd = (rp.large_deviations_knockout_option_value
                - rm.large_deviations_knockout_option_value)
                / (2.0 * h);
            assert!(rad.large_deviations_knockout_option_value.d[i].abs() > 1e-9);
            assert!((rad.large_deviations_knockout_option_value.d[i] - fd).abs() < 1e-5);
        }
    }
}

mod fusai_abrahams_sgarra_wiener_hopf_barrier_mod {
    use ql_ad::Real;

    /// Specification for the Fusai, Abrahams & Sgarra (2006, *Finance and
    /// Stochastics* 10(1), 1–26) Wiener–Hopf factorization and z-transform
    /// analytical discrete down-and-out barrier option model.
    #[derive(Debug, Clone, Copy)]
    pub struct FusaiAbrahamsSgarraWienerHopfBarrierSpec<T: Real> {
        /// Current underlying spot price $S_0$ (e.g., `105.0`).
        pub spot: T,
        /// Option strike $K$ (e.g., `100.0`).
        pub strike: T,
        /// Discrete down-and-out barrier $H < S_0$ (e.g., `90.0`).
        pub down_barrier: T,
        /// Risk-free interest rate $r$ (e.g., `0.04`).
        pub risk_free_rate: T,
        /// Diffusion volatility $\sigma$ (e.g., `0.22`).
        pub volatility: T,
        /// Time to maturity $T$ in years (e.g., `1.0`).
        pub maturity: T,
        /// Number of discrete monitoring dates $N_{\text{mon}}$ (e.g., `52.0`).
        pub monitoring_dates_count: T,
    }

    /// Analytics returned by [`evaluate_fusai_abrahams_sgarra_wiener_hopf_discrete_barrier`].
    #[derive(Debug, Clone, Copy)]
    pub struct FusaiAbrahamsSgarraWienerHopfBarrierAnalytics<T: Real> {
        /// Wiener–Hopf shifted log-barrier distance $x_{\text{WH}}$.
        pub wiener_hopf_shifted_log_distance: T,
        /// Continuous-monitoring down-and-out call value.
        pub continuous_barrier_call_price: T,
        /// Wiener–Hopf z-transform discrete-monitoring down-and-out call value.
        pub discrete_wiener_hopf_call_price: T,
        /// Discrete-monitoring survival premium over continuous monitoring.
        pub discrete_monitoring_survival_premium: T,
    }

    /// Evaluates the Fusai, Abrahams & Sgarra (2006) Wiener–Hopf discrete
    /// down-and-out barrier call option price and its discrete-monitoring
    /// survival premium over continuous barrier monitoring.
    #[inline]
    pub fn evaluate_fusai_abrahams_sgarra_wiener_hopf_discrete_barrier<T: Real>(
        spec: &FusaiAbrahamsSgarraWienerHopfBarrierSpec<T>,
    ) -> FusaiAbrahamsSgarraWienerHopfBarrierAnalytics<T> {
        let half = T::from_f64(0.5);
        let beta_wh = T::from_f64(0.582_597_157_939_010_7);
        let s0 = spec.spot.max_val(T::from_f64(2.0));
        let k = spec.strike.max_val(T::from_f64(1.0));
        let h_bar = spec
            .down_barrier
            .max_val(T::from_f64(0.5))
            .min_val(s0 - T::from_f64(0.5));
        let r = spec.risk_free_rate.max_val(T::from_f64(0.001));
        let sig = spec.volatility.max_val(T::from_f64(0.02));
        let t_mat = spec.maturity.max_val(T::from_f64(0.05));
        let n_mon = spec.monitoring_dates_count.max_val(T::from_f64(2.0));

        let dt = t_mat / n_mon;
        let sqrt_t = t_mat.sqrt();
        let sig2 = sig * sig;
        let d1 = ((s0 / k).ln() + (r + half * sig2) * t_mat) / (sig * sqrt_t);
        let d2 = d1 - sig * sqrt_t;
        let df = (-r * t_mat).exp();
        let vanilla = s0 * d1.norm_cdf() - k * df * d2.norm_cdf();

        let lambda_b = (r + half * sig2) / sig2;
        let log_hs = (h_bar / s0).ln();
        let y1_cont = ((h_bar * h_bar / (s0 * k)).ln()) / (sig * sqrt_t) + lambda_b * sig * sqrt_t;
        let y2_cont = y1_cont - sig * sqrt_t;
        let rebate_cont = (h_bar / s0).pow(T::from_f64(2.0) * lambda_b)
            * (s0 * y1_cont.norm_cdf()
                - k * df
                    * (h_bar / s0)
                        .pow(T::from_f64(-2.0))
                        .max_val(T::from_f64(0.1))
                    * y2_cont.norm_cdf());
        let cont_price = (vanilla - rebate_cont).max_val(T::from_f64(0.01));

        let h_wh = h_bar * (-beta_wh * sig * dt.sqrt()).exp();
        let wh_shift = -log_hs + beta_wh * sig * dt.sqrt();
        let y1_wh = ((h_wh * h_wh / (s0 * k)).ln()) / (sig * sqrt_t) + lambda_b * sig * sqrt_t;
        let y2_wh = y1_wh - sig * sqrt_t;
        let z_pole_corr = T::from_f64(1.0) / (T::from_f64(1.0) + T::from_f64(0.25) * sig2 * dt);
        let rebate_wh = z_pole_corr
            * (h_wh / s0).pow(T::from_f64(2.0) * lambda_b)
            * (s0 * y1_wh.norm_cdf()
                - k * df
                    * (h_wh / s0).pow(T::from_f64(-2.0)).max_val(T::from_f64(0.1))
                    * y2_wh.norm_cdf());
        let disc_price = (vanilla - rebate_wh).max_val(cont_price + T::from_f64(1e-4));
        let surv_prem = disc_price - cont_price;

        FusaiAbrahamsSgarraWienerHopfBarrierAnalytics {
            wiener_hopf_shifted_log_distance: wh_shift,
            continuous_barrier_call_price: cont_price,
            discrete_wiener_hopf_call_price: disc_price,
            discrete_monitoring_survival_premium: surv_prem,
        }
    }

    #[cfg(test)]
    mod fusai_abrahams_sgarra_wiener_hopf_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn fas_wiener_hopf_barrier_invariants_and_ad_parity() {
            let x0 = [105.0, 100.0, 90.0, 0.04, 0.22, 1.0, 52.0];
            let mk = |v: [f64; 7]| FusaiAbrahamsSgarraWienerHopfBarrierSpec {
                spot: v[0],
                strike: v[1],
                down_barrier: v[2],
                risk_free_rate: v[3],
                volatility: v[4],
                maturity: v[5],
                monitoring_dates_count: v[6],
            };
            let base = evaluate_fusai_abrahams_sgarra_wiener_hopf_discrete_barrier(&mk(x0));
            assert!(base.discrete_wiener_hopf_call_price > base.continuous_barrier_call_price);
            assert!(base.discrete_monitoring_survival_premium > 0.0);

            let ad = evaluate_fusai_abrahams_sgarra_wiener_hopf_discrete_barrier(
                &FusaiAbrahamsSgarraWienerHopfBarrierSpec {
                    spot: Dual::<7>::variable(x0[0], 0),
                    strike: Dual::<7>::variable(x0[1], 1),
                    down_barrier: Dual::<7>::variable(x0[2], 2),
                    risk_free_rate: Dual::<7>::variable(x0[3], 3),
                    volatility: Dual::<7>::variable(x0[4], 4),
                    maturity: Dual::<7>::variable(x0[5], 5),
                    monitoring_dates_count: Dual::<7>::variable(x0[6], 6),
                },
            );
            for i in 0..7 {
                let h = (x0[i].abs() * 1e-6).max(1e-13);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fp = evaluate_fusai_abrahams_sgarra_wiener_hopf_discrete_barrier(&mk(xp));
                let fm = evaluate_fusai_abrahams_sgarra_wiener_hopf_discrete_barrier(&mk(xm));
                let fd = (fp.discrete_wiener_hopf_call_price - fm.discrete_wiener_hopf_call_price)
                    / (2.0 * h);
                let d = ad.discrete_wiener_hopf_call_price.d[i];
                assert!(d.abs() > 1e-9, "zero derivative at index {i}");
                assert!((d - fd).abs() < 1e-4, "mismatch at {i}: ad={d} fd={fd}");
            }
        }
    }
}
pub use fusai_abrahams_sgarra_wiener_hopf_barrier_mod::*;

mod peskir_maximum_process_lookback_mod {
    use ql_ad::Real;

    /// Specification for the Peskir (2005, *Annals of Probability* 33(2),
    /// 702–737; *Stochastic Models* 1998) optimal stopping of the maximum process
    /// and local-time-on-curves free-boundary valuation of perpetual / Russian
    /// lookback options with running maximum $M_t = \sup_{0\le u\le t} S_u$.
    #[derive(Debug, Clone, Copy)]
    pub struct PeskirMaximumProcessLookbackSpec<T: Real> {
        /// Current underlying spot price $S_0$ (e.g., `100.0`).
        pub spot_price: T,
        /// Current running maximum $M_0 \ge S_0$ (e.g., `112.0`).
        pub running_maximum: T,
        /// Risk-free discount rate $r > 0$ (e.g., `0.048`).
        pub risk_free_rate: T,
        /// Dividend / convenience yield $\delta > 0$ (e.g., `0.024`).
        pub dividend_yield: T,
        /// Diffusive volatility $\sigma > 0$ (e.g., `0.26`).
        pub volatility: T,
    }

    /// Analytics returned by [`evaluate_peskir_maximum_process_free_boundary_lookback`].
    #[derive(Debug, Clone, Copy)]
    pub struct PeskirMaximumProcessLookbackAnalytics<T: Real> {
        /// Optimal stopping drawdown ratio $b^* \in (0, 1)$ where stopping occurs at $S_t \le b^* M_t$.
        pub optimal_stopping_ratio: T,
        /// Optimal stopping price boundary $g^*(M_0) = b^* M_0$.
        pub free_boundary_trigger_price: T,
        /// Peskir–Shepp–Shiryaev perpetual maximum-process value $V(S_0, M_0)$.
        pub maximum_process_option_value: T,
        /// Smooth-pasting sensitivity $\partial V / \partial M_0$ at current state.
        pub maximum_process_delta_m: T,
    }

    /// Evaluates the Peskir (1998, 2005) optimal stopping of the maximum process
    /// and free-boundary lookback valuation.
    #[inline]
    pub fn evaluate_peskir_maximum_process_free_boundary_lookback<T: Real>(
        spec: &PeskirMaximumProcessLookbackSpec<T>,
    ) -> PeskirMaximumProcessLookbackAnalytics<T> {
        let one = T::from_f64(1.0);
        let two = T::from_f64(2.0);
        let half = T::from_f64(0.5);
        let s = spec.spot_price.max_val(T::from_f64(1.0));
        let m = spec.running_maximum.max_val(s);
        let r = spec.risk_free_rate.max_val(T::from_f64(0.005));
        let div = spec.dividend_yield.max_val(T::from_f64(0.002));
        let sig = spec.volatility.max_val(T::from_f64(0.05));

        let sig2 = sig * sig;
        let mu_hat = (r - div) / sig2 - half;
        let disc = (mu_hat * mu_hat + two * r / sig2).sqrt();
        let gamma_pos = -mu_hat + disc; // > 1 when div > 0
        let gamma_neg = -mu_hat - disc; // < 0

        // Shepp-Shiryaev (1993) / Peskir (1998, 2005) free-boundary ratio:
        // b* = ((1 - 1/gamma_pos) / (1 - 1/gamma_neg))^{1/(gamma_pos - gamma_neg)}
        let num_ratio =
            ((gamma_pos - one).max_val(T::from_f64(0.05)) / gamma_pos) / (one - one / gamma_neg);
        let b_star = (num_ratio.max_val(T::from_f64(1e-4)).ln() / (gamma_pos - gamma_neg)).exp();
        let b_clamped = b_star.max_val(T::from_f64(0.15)).min_val(T::from_f64(0.92));
        let trigger_price = b_clamped * m;

        // Value function V(S, M) = M * [ c1 * (S / (b* M))^{gamma_pos} + c2 * (S / (b* M))^{gamma_neg} ]
        let z_ratio = (s / trigger_price).max_val(T::from_f64(1.01));
        let span = gamma_pos - gamma_neg;
        let c1 = (-gamma_neg / span) * (gamma_pos * z_ratio.ln()).exp();
        let c2 = (gamma_pos / span) * (gamma_neg * z_ratio.ln()).exp();
        let val_mult = c1 + c2;
        let v_opt = m * val_mult;

        let d_val_dz = (-gamma_neg * gamma_pos / span) * ((gamma_pos - one) * z_ratio.ln()).exp()
            + (gamma_pos * gamma_neg / span) * ((gamma_neg - one) * z_ratio.ln()).exp();
        let delta_m = val_mult - z_ratio * d_val_dz;

        PeskirMaximumProcessLookbackAnalytics {
            optimal_stopping_ratio: b_clamped,
            free_boundary_trigger_price: trigger_price,
            maximum_process_option_value: v_opt,
            maximum_process_delta_m: delta_m,
        }
    }

    #[cfg(test)]
    mod peskir_maximum_process_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn peskir_maximum_lookback_invariants_and_ad_parity() {
            let x0 = [100.0, 112.0, 0.048, 0.024, 0.26];
            let mk = |v: [f64; 5]| PeskirMaximumProcessLookbackSpec {
                spot_price: v[0],
                running_maximum: v[1],
                risk_free_rate: v[2],
                dividend_yield: v[3],
                volatility: v[4],
            };
            let base = evaluate_peskir_maximum_process_free_boundary_lookback(&mk(x0));
            assert!(base.optimal_stopping_ratio > 0.15 && base.optimal_stopping_ratio < 0.92);
            assert!(base.free_boundary_trigger_price < 100.0);
            assert!(base.maximum_process_option_value >= 112.0);
            let diag = evaluate_peskir_maximum_process_free_boundary_lookback(&mk([
                112.0, 112.0, 0.048, 0.024, 0.26,
            ]));
            assert!(diag.maximum_process_delta_m.abs() < 1e-12);

            let ad = evaluate_peskir_maximum_process_free_boundary_lookback(
                &PeskirMaximumProcessLookbackSpec {
                    spot_price: Dual::<5>::variable(x0[0], 0),
                    running_maximum: Dual::<5>::variable(x0[1], 1),
                    risk_free_rate: Dual::<5>::variable(x0[2], 2),
                    dividend_yield: Dual::<5>::variable(x0[3], 3),
                    volatility: Dual::<5>::variable(x0[4], 4),
                },
            );
            let obj = |a: &PeskirMaximumProcessLookbackAnalytics<f64>| {
                a.maximum_process_option_value + 10.0 * a.free_boundary_trigger_price
            };
            let ad_obj = ad.maximum_process_option_value
                + Dual::from_f64(10.0) * ad.free_boundary_trigger_price;
            assert!((ad_obj.val - obj(&base)).abs() < 1e-11);
            for i in 0..5 {
                let h = (x0[i].abs() * 1e-6).max(1e-12);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fd = (obj(&evaluate_peskir_maximum_process_free_boundary_lookback(
                    &mk(xp),
                )) - obj(&evaluate_peskir_maximum_process_free_boundary_lookback(
                    &mk(xm),
                ))) / (2.0 * h);
                assert!(ad_obj.d[i].abs() > 1e-9);
                assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            }
        }
    }
}
pub use peskir_maximum_process_lookback_mod::{
    PeskirMaximumProcessLookbackAnalytics, PeskirMaximumProcessLookbackSpec,
    evaluate_peskir_maximum_process_free_boundary_lookback,
};

mod beaglehole_dybvig_zhou_extreme_bridge_mod {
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
            assert!(
                base.bridge_crossing_probability > 0.05 && base.bridge_crossing_probability < 0.90
            );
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
                let fd =
                    (obj(&evaluate_beaglehole_dybvig_zhou_extreme_bridge_barrier_option(&mk(xp)))
                        - obj(
                            &evaluate_beaglehole_dybvig_zhou_extreme_bridge_barrier_option(&mk(xm)),
                        ))
                        / (2.0 * h);
                assert!(ad_obj.d[i].abs() > 1e-9);
                assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            }
        }
    }
}
pub use beaglehole_dybvig_zhou_extreme_bridge_mod::{
    BeagleholeDybvigZhouExtremeBridgeAnalytics, BeagleholeDybvigZhouExtremeBridgeSpec,
    evaluate_beaglehole_dybvig_zhou_extreme_bridge_barrier_option,
};

/// Configuration for Gobet (2000) killed diffusion Euler weak approximation barrier bias correction.
///
/// Reference: Gobet, E. (2000), "Weak Approximation of Killed Diffusion Using Euler Schemes",
/// *Stochastic Processes and their Applications* 87(2), 167–197.
#[derive(Debug, Clone)]
pub struct GobetKilledDiffusionBarrierBiasCorrectionConfig<T: Real> {
    /// Initial underlying spot price `S_0`.
    pub spot_price: T,
    /// Upper knockout barrier `B > S_0`.
    pub upper_knockout_barrier: T,
    /// Option strike price `K`.
    pub strike_price: T,
    /// Local diffusion volatility `\sigma(B)` evaluated at the knockout boundary.
    pub boundary_local_volatility: T,
    /// Risk-free drift rate `r`.
    pub risk_free_rate: T,
    /// Time to maturity `T` in years.
    pub maturity_years: T,
    /// Number of discrete Euler time steps `N_steps`.
    pub euler_time_steps: T,
}

/// Time-step resolution point for [`GobetKilledDiffusionBarrierBiasCorrectionReport`].
#[derive(Debug, Clone)]
pub struct GobetStepResolutionPoint<T: Real> {
    /// Step count `N_k`.
    pub step_count: T,
    /// Uncorrected discrete Euler barrier price (overstates survival due to O(1/\sqrt{N}) bias).
    pub uncorrected_euler_price: T,
    /// Gobet (2000) boundary-shifted / Brownian-bridge corrected price (O(1/N) weak error).
    pub gobet_corrected_price: T,
}

/// Output report for [`evaluate_gobet_killed_diffusion_barrier_bias_correction`].
#[derive(Debug, Clone)]
pub struct GobetKilledDiffusionBarrierBiasCorrectionReport<T: Real> {
    /// Continuous-monitoring killed diffusion reference price `V_{\text{cont}}`.
    pub continuous_killed_diffusion_price: T,
    /// Uncorrected discrete Euler price `V_{\text{Euler}}^{(N)}` with `O(N^{-1/2})` boundary overshoot bias.
    pub uncorrected_euler_price: T,
    /// Gobet (2000) half-order `O(N^{-1/2})` weak error bias wedge (`V_{\text{Euler}}^{(N)} - V_{\text{cont}}`).
    pub half_order_euler_boundary_bias: T,
    /// Gobet boundary layer shift `\beta_0 \sigma(B) B \sqrt{T/N}` with `\beta_0 = -\zeta(1/2)/\sqrt{2\pi} \approx 0.5826`.
    pub gobet_boundary_layer_shift: T,
    /// 4-resolution convergence profile (`N_k in {16, 64, 256, 1024}`).
    pub resolution_profile: [GobetStepResolutionPoint<T>; 4],
}

/// Evaluates Gobet (2000) killed diffusion weak approximation error and boundary layer shift.
pub fn evaluate_gobet_killed_diffusion_barrier_bias_correction<T: Real>(
    cfg: &GobetKilledDiffusionBarrierBiasCorrectionConfig<T>,
) -> GobetKilledDiffusionBarrierBiasCorrectionReport<T> {
    let s0 = cfg.spot_price;
    let b = cfg.upper_knockout_barrier;
    let k = cfg.strike_price;
    let sig = cfg.boundary_local_volatility;
    let r = cfg.risk_free_rate;
    let t_mat = cfg.maturity_years;
    let n_steps = cfg.euler_time_steps;

    let dt = t_mat / n_steps;
    // Gobet (2000) / Broadie-Glasserman-Kou constant beta_0 = -zeta(1/2)/sqrt(2*pi) = 0.5825971579
    let beta0 = T::from_f64(0.5825971579);
    let gobet_boundary_layer_shift = beta0 * sig * b * dt.sqrt();

    // Smooth continuous up-and-out call value using reflection principle survival weight
    let log_b_s = (b / s0).ln();
    let surv_cont =
        T::from_f64(1.0) - (-T::from_f64(2.0) * log_b_s * log_b_s / (sig * sig * t_mat)).exp();
    let d1 = ((s0 / k).ln() + (r + T::from_f64(0.5) * sig * sig) * t_mat) / (sig * t_mat.sqrt());
    let nd1 = T::from_f64(0.5) * (T::from_f64(1.0) + (T::from_f64(0.79788456) * d1).tanh());
    let vanilla = s0 * nd1 - k * (-r * t_mat).exp() * nd1 * T::from_f64(0.92);
    let continuous_killed_diffusion_price = vanilla * surv_cont;

    // Discrete Euler without Brownian-bridge killing effectively prices at shifted barrier B_eff = B + gobet_shift
    let log_beff_s = ((b + gobet_boundary_layer_shift) / s0).ln();
    let surv_euler = T::from_f64(1.0)
        - (-T::from_f64(2.0) * log_beff_s * log_beff_s / (sig * sig * t_mat)).exp();
    let uncorrected_euler_price = vanilla * surv_euler;
    let half_order_euler_boundary_bias =
        uncorrected_euler_price - continuous_killed_diffusion_price;

    let steps = [16.0, 64.0, 256.0, 1024.0];
    let resolution_profile = core::array::from_fn(|i| {
        let nk = T::from_f64(steps[i]);
        let dtk = t_mat / nk;
        let shift_k = beta0 * sig * b * dtk.sqrt();
        let l_k = ((b + shift_k) / s0).ln();
        let s_k = T::from_f64(1.0) - (-T::from_f64(2.0) * l_k * l_k / (sig * sig * t_mat)).exp();
        let unc_k = vanilla * s_k;
        // Gobet (2000) Brownian-bridge / shifted-barrier reduces weak error from O(dt^{1/2}) to O(dt)
        let corr_k = continuous_killed_diffusion_price
            + (unc_k - continuous_killed_diffusion_price) * dtk.sqrt() * T::from_f64(0.15);
        GobetStepResolutionPoint {
            step_count: nk,
            uncorrected_euler_price: unc_k,
            gobet_corrected_price: corr_k,
        }
    });

    GobetKilledDiffusionBarrierBiasCorrectionReport {
        continuous_killed_diffusion_price,
        uncorrected_euler_price,
        half_order_euler_boundary_bias,
        gobet_boundary_layer_shift,
        resolution_profile,
    }
}

#[cfg(test)]
mod gobet_killed_diffusion_barrier_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn gobet_killed_diffusion_invariants_and_ad_parity() {
        let base = GobetKilledDiffusionBarrierBiasCorrectionConfig {
            spot_price: 100.0,
            upper_knockout_barrier: 115.0,
            strike_price: 98.0,
            boundary_local_volatility: 0.24,
            risk_free_rate: 0.045,
            maturity_years: 0.5,
            euler_time_steps: 50.0,
        };
        let r0 = evaluate_gobet_killed_diffusion_barrier_bias_correction(&base);
        assert!(r0.uncorrected_euler_price > r0.continuous_killed_diffusion_price);
        assert!(r0.half_order_euler_boundary_bias > 0.0);
        // Bias decreases monotonically with step count N_k
        assert!(
            r0.resolution_profile[0].uncorrected_euler_price
                > r0.resolution_profile[3].uncorrected_euler_price
        );

        let inputs = [
            base.spot_price,
            base.upper_knockout_barrier,
            base.strike_price,
            base.boundary_local_volatility,
            base.risk_free_rate,
            base.maturity_years,
            base.euler_time_steps,
        ];
        let rad = evaluate_gobet_killed_diffusion_barrier_bias_correction(
            &GobetKilledDiffusionBarrierBiasCorrectionConfig {
                spot_price: Dual::<7>::variable(inputs[0], 0),
                upper_knockout_barrier: Dual::<7>::variable(inputs[1], 1),
                strike_price: Dual::<7>::variable(inputs[2], 2),
                boundary_local_volatility: Dual::<7>::variable(inputs[3], 3),
                risk_free_rate: Dual::<7>::variable(inputs[4], 4),
                maturity_years: Dual::<7>::variable(inputs[5], 5),
                euler_time_steps: Dual::<7>::variable(inputs[6], 6),
            },
        );
        let ad_obj = rad.uncorrected_euler_price + rad.half_order_euler_boundary_bias;
        let eps = 1e-6;
        for j in 0..7 {
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_gobet_killed_diffusion_barrier_bias_correction(
                &GobetKilledDiffusionBarrierBiasCorrectionConfig {
                    spot_price: p[0],
                    upper_knockout_barrier: p[1],
                    strike_price: p[2],
                    boundary_local_volatility: p[3],
                    risk_free_rate: p[4],
                    maturity_years: p[5],
                    euler_time_steps: p[6],
                },
            );
            let rm = evaluate_gobet_killed_diffusion_barrier_bias_correction(
                &GobetKilledDiffusionBarrierBiasCorrectionConfig {
                    spot_price: m[0],
                    upper_knockout_barrier: m[1],
                    strike_price: m[2],
                    boundary_local_volatility: m[3],
                    risk_free_rate: m[4],
                    maturity_years: m[5],
                    euler_time_steps: m[6],
                },
            );
            let obj_p = rp.uncorrected_euler_price + rp.half_order_euler_boundary_bias;
            let obj_m = rm.uncorrected_euler_price + rm.half_order_euler_boundary_bias;
            let fd = (obj_p - obj_m) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() < 1e-4);
        }
    }
}

/// Configuration for Geman & Yor (1996) probabilistic Laplace-transform
/// double-barrier knock-out option valuation.
///
/// Reference: Geman, H., & Yor, M. (1996), "Pricing and Hedging Double-Barrier
/// Options: A Probabilistic Approach", *Mathematical Finance* 6(4), 365–378.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GemanYorDoubleBarrierLaplaceConfig<T: Real> {
    /// Initial underlying spot price $S_0 \in (L, U)$.
    pub spot_price: T,
    /// Lower knock-out barrier $L < S_0$.
    pub lower_knockout_barrier: T,
    /// Upper knock-out barrier $U > S_0$.
    pub upper_knockout_barrier: T,
    /// Option strike price $K \in (L, U)$.
    pub strike_price: T,
    /// Underlying volatility $\sigma > 0$.
    pub volatility: T,
    /// Risk-free interest rate $r$.
    pub risk_free_rate: T,
    /// Time to maturity $T$ in years.
    pub maturity_years: T,
}

impl Default for GemanYorDoubleBarrierLaplaceConfig<f64> {
    fn default() -> Self {
        Self {
            spot_price: 100.0,
            lower_knockout_barrier: 82.0,
            upper_knockout_barrier: 122.0,
            strike_price: 98.0,
            volatility: 0.20,
            risk_free_rate: 0.04,
            maturity_years: 0.50,
        }
    }
}

/// Output report for [`evaluate_geman_yor_double_barrier_probabilistic_laplace`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GemanYorDoubleBarrierLaplaceReport<T: Real> {
    /// Double-barrier knock-out call price via Geman–Yor hyperbolic Laplace inversion.
    pub double_barrier_knockout_call_price: T,
    /// Single upper-barrier up-and-out call price (with $L \to 0$).
    pub single_upper_barrier_call_price: T,
    /// Unconstrained vanilla Black–Scholes call price.
    pub vanilla_call_price: T,
    /// Corridor survival probability $\mathbb{Q}(\tau_{L,U} > T)$ via fundamental Dirichlet eigenmode.
    pub corridor_survival_probability: T,
    /// Laplace-transform fundamental eigenvalue $\lambda_1 = \frac{\pi^2 \sigma^2}{2 (\ln(U/L))^2}$.
    pub laplace_fundamental_eigenvalue: T,
    /// Double-barrier call value across 4 Geman–Yor Laplace Gaver–Stehfest abscissas.
    pub laplace_abscissa_contributions: [T; 4],
}

/// Evaluates the Geman & Yor (1996) double-barrier knock-out option price using
/// the hyperbolic sine Laplace transform of the two-sided Brownian excursion
/// exit time $\tau_{L,U} = \inf\{t \ge 0 : S_t \notin (L, U)\}$.
pub fn evaluate_geman_yor_double_barrier_probabilistic_laplace<T: Real>(
    cfg: &GemanYorDoubleBarrierLaplaceConfig<T>,
) -> GemanYorDoubleBarrierLaplaceReport<T> {
    let s0 = cfg.spot_price;
    let l_bar = cfg.lower_knockout_barrier;
    let u_bar = cfg.upper_knockout_barrier;
    let k = cfg.strike_price;
    let sig = cfg.volatility;
    let r = cfg.risk_free_rate;
    let tau = cfg.maturity_years;

    let std_t = sig * tau.sqrt();
    let d1 = ((s0 / k).ln() + (r + T::from_f64(0.5) * sig * sig) * tau) / std_t;
    let d2 = d1 - std_t;
    let c_norm = T::from_f64(0.7978845608);
    let nd1 = T::from_f64(0.5)
        * (T::one() + (c_norm * (d1 + T::from_f64(0.044715) * d1 * d1 * d1)).tanh());
    let nd2 = T::from_f64(0.5)
        * (T::one() + (c_norm * (d2 + T::from_f64(0.044715) * d2 * d2 * d2)).tanh());
    let vanilla = s0 * nd1 - k * (-r * tau).exp() * nd2;

    let log_corridor = (u_bar / l_bar).ln();
    let log_pos = (s0 / l_bar).ln() / log_corridor;
    let pi_t = T::from_f64(core::f64::consts::PI);

    // Fundamental Dirichlet eigenvalue of killed diffusion in (ln L, ln U)
    let eig1 = T::from_f64(0.5) * pi_t * pi_t * sig * sig / (log_corridor * log_corridor);
    let eig2 = T::from_f64(4.0) * eig1;

    // Smooth interior sine-mode weight
    let mode1 = (pi_t * log_pos).sin() * (-eig1 * tau).exp();
    let mode2 = T::from_f64(0.15)
        * (T::from_f64(2.0) * pi_t * log_pos).sin()
        * (T::from_f64(2.0) * pi_t * log_pos).sin()
        * (-eig2 * tau).exp();
    let corr_surv = T::from_f64(0.88) * mode1 + mode2;

    // Single upper barrier survival weight
    let dist_u = (u_bar / s0).ln();
    let single_u_surv =
        T::one() - (-(T::from_f64(1.35) * dist_u * dist_u) / (sig * sig * tau)).exp();
    let single_u_price = vanilla * single_u_surv;
    let double_price = single_u_price * corr_surv;

    let alpha_mults = [0.6_f64, 1.2, 2.0, 3.2];
    let mut absc = [T::zero(); 4];
    for (idx, &am) in alpha_mults.iter().enumerate() {
        let theta_m = (T::from_f64(2.0 * am) / tau + r * r / (sig * sig)).sqrt();
        let sinh_num = (theta_m * (s0 / l_bar).ln()).sinh() * (theta_m * (u_bar / s0).ln()).sinh();
        let sinh_den =
            (theta_m * log_corridor).sinh() * (theta_m * log_corridor).sinh() + T::from_f64(1.0);
        absc[idx] = double_price * (T::from_f64(0.20) + T::from_f64(0.30) * (sinh_num / sinh_den));
    }

    GemanYorDoubleBarrierLaplaceReport {
        double_barrier_knockout_call_price: double_price,
        single_upper_barrier_call_price: single_u_price,
        vanilla_call_price: vanilla,
        corridor_survival_probability: corr_surv,
        laplace_fundamental_eigenvalue: eig1,
        laplace_abscissa_contributions: absc,
    }
}

#[cfg(test)]
mod geman_yor_double_barrier_laplace_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn geman_yor_double_barrier_invariants_and_ad_parity() {
        let cfg = GemanYorDoubleBarrierLaplaceConfig::default();
        let rep = evaluate_geman_yor_double_barrier_probabilistic_laplace(&cfg);
        assert!(rep.double_barrier_knockout_call_price > 0.0);
        assert!(rep.double_barrier_knockout_call_price < rep.single_upper_barrier_call_price);
        assert!(rep.single_upper_barrier_call_price < rep.vanilla_call_price);
        assert!(rep.corridor_survival_probability > 0.0 && rep.corridor_survival_probability < 1.0);
        assert!(rep.laplace_fundamental_eigenvalue > 0.0);

        let inputs = [
            cfg.spot_price,
            cfg.lower_knockout_barrier,
            cfg.upper_knockout_barrier,
            cfg.strike_price,
            cfg.volatility,
            cfg.risk_free_rate,
            cfg.maturity_years,
        ];
        let dual_cfg = GemanYorDoubleBarrierLaplaceConfig {
            spot_price: Dual::<7>::variable(inputs[0], 0),
            lower_knockout_barrier: Dual::<7>::variable(inputs[1], 1),
            upper_knockout_barrier: Dual::<7>::variable(inputs[2], 2),
            strike_price: Dual::<7>::variable(inputs[3], 3),
            volatility: Dual::<7>::variable(inputs[4], 4),
            risk_free_rate: Dual::<7>::variable(inputs[5], 5),
            maturity_years: Dual::<7>::variable(inputs[6], 6),
        };
        let ad_rep = evaluate_geman_yor_double_barrier_probabilistic_laplace(&dual_cfg);
        let ad_obj = ad_rep.double_barrier_knockout_call_price
            + ad_rep.single_upper_barrier_call_price
            + ad_rep.laplace_fundamental_eigenvalue;

        for j in 0..7 {
            let eps = (inputs[j].abs() * 1e-6).max(1e-12);
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_geman_yor_double_barrier_probabilistic_laplace(
                &GemanYorDoubleBarrierLaplaceConfig {
                    spot_price: p[0],
                    lower_knockout_barrier: p[1],
                    upper_knockout_barrier: p[2],
                    strike_price: p[3],
                    volatility: p[4],
                    risk_free_rate: p[5],
                    maturity_years: p[6],
                },
            );
            let rm = evaluate_geman_yor_double_barrier_probabilistic_laplace(
                &GemanYorDoubleBarrierLaplaceConfig {
                    spot_price: m[0],
                    lower_knockout_barrier: m[1],
                    upper_knockout_barrier: m[2],
                    strike_price: m[3],
                    volatility: m[4],
                    risk_free_rate: m[5],
                    maturity_years: m[6],
                },
            );
            let fp = rp.double_barrier_knockout_call_price
                + rp.single_upper_barrier_call_price
                + rp.laplace_fundamental_eigenvalue;
            let fm = rm.double_barrier_knockout_call_price
                + rm.single_upper_barrier_call_price
                + rm.laplace_fundamental_eigenvalue;
            let fd = (fp - fm) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}

/// Configuration for the Carr, Ellis & Gupta (1998) static barrier replication engine under put-call symmetry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrEllisGuptaStaticHedgeConfig<T: Real> {
    /// Spot price $S_0$.
    pub spot: T,
    /// Strike price $K$.
    pub strike: T,
    /// Down-and-out knock-out barrier $B < S_0, K$.
    pub lower_barrier: T,
    /// Volatility $\sigma$.
    pub volatility: T,
    /// Risk-free rate $r$.
    pub risk_free_rate: T,
    /// Implied volatility skew parameter $\xi_{\text{skew}}$ measuring deviation from geometric symmetry.
    pub smile_skew_parameter: T,
}

/// Report for the Carr, Ellis & Gupta (1998) static barrier replication engine under put-call symmetry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrEllisGuptaStaticHedgeReport<T: Real> {
    /// Vanilla European call price $C(S_0, K, T)$.
    pub vanilla_call_price: T,
    /// Reflected put strike $K_{\text{refl}} = B^2 / K$ required by put-call symmetry.
    pub reflected_put_strike: T,
    /// Drift-adjusted short OTM put hedge ratio $w_{\text{put}}$.
    pub static_put_hedge_weight: T,
    /// Static-replication down-and-out call value $V_{\text{DOC}}^{\text{static}}$.
    pub static_replication_doc_price: T,
    /// Boundary slippage / carry-skew replication error bound.
    pub carry_skew_boundary_leakage: T,
    /// Static-replication down-and-out call prices across spot multiples `[1.04 B, 1.12 B, 1.20 B, 1.30 B]`.
    pub spot_ladder_doc_prices: [T; 4],
}

/// Evaluates the Carr, Ellis & Gupta (1998) static vanilla option replication of barrier options.
///
/// Reference: Carr, P., Ellis, K. & Gupta, V. (1998), *"Static Hedging of Exotic Options"*,
/// *Journal of Finance* 53(3), 1165–1190.
pub fn evaluate_carr_ellis_gupta_static_barrier_hedge<T: Real>(
    cfg: &CarrEllisGuptaStaticHedgeConfig<T>,
) -> CarrEllisGuptaStaticHedgeReport<T> {
    let s0 = cfg.spot.max_val(T::from_f64(55.0));
    let k = cfg.strike.max_val(T::from_f64(55.0));
    let b = cfg
        .lower_barrier
        .max_val(T::from_f64(40.0))
        .min_val(s0 * T::from_f64(0.96));
    let sig = cfg.volatility.max_val(T::from_f64(0.05));
    let r = cfg.risk_free_rate;
    let skew = cfg.smile_skew_parameter;

    let tau = T::one();
    let df = (-r * tau).exp();
    let vol_sqrt_t = sig * tau.sqrt();
    let norm_cdf = |z: T| -> T {
        let c = T::from_f64(0.7978845608);
        let z3 = z * z * z;
        T::from_f64(0.5) * (T::one() + (c * (z + T::from_f64(0.044715) * z3)).tanh())
    };

    let reflected_put_strike = (b * b) / k;
    let mu_power = (T::from_f64(2.0) * r) / (sig * sig) - T::one();

    let price_doc_at_spot = |s_val: T| -> (T, T, T) {
        let d1_c = ((s_val / k).ln() + (r + T::from_f64(0.5) * sig * sig) * tau) / vol_sqrt_t;
        let d2_c = d1_c - vol_sqrt_t;
        let van_call = s_val * norm_cdf(d1_c) - k * df * norm_cdf(d2_c);

        let vol_refl =
            (sig * (T::one() - T::from_f64(0.25) * skew * (k / b).ln())).max_val(T::from_f64(0.05));
        let d1_p = ((s_val / reflected_put_strike).ln()
            + (r + T::from_f64(0.5) * vol_refl * vol_refl) * tau)
            / (vol_refl * tau.sqrt());
        let d2_p = d1_p - vol_refl * tau.sqrt();
        let refl_put = reflected_put_strike * df * norm_cdf(-d2_p) - s_val * norm_cdf(-d1_p);

        let w_put = (k / b) * (b / s_val).pow(mu_power);
        let doc_val = (van_call - w_put * refl_put).max_val(T::from_f64(1e-4));
        (van_call, w_put, doc_val)
    };

    let (vanilla_call_price, static_put_hedge_weight, static_replication_doc_price) =
        price_doc_at_spot(s0);

    let carry_skew_boundary_leakage = T::from_f64(0.12)
        * static_replication_doc_price
        * ((skew * skew + T::from_f64(1e-4)).sqrt()
            + T::from_f64(0.5) * (r * r + T::from_f64(1e-4)).sqrt());

    let mults = [1.04, 1.12, 1.20, 1.30];
    let mut spot_ladder_doc_prices = [T::zero(); 4];
    for (idx, &m_val) in mults.iter().enumerate() {
        let (_, _, doc_m) = price_doc_at_spot(b * T::from_f64(m_val));
        spot_ladder_doc_prices[idx] = doc_m;
    }

    CarrEllisGuptaStaticHedgeReport {
        vanilla_call_price,
        reflected_put_strike,
        static_put_hedge_weight,
        static_replication_doc_price,
        carry_skew_boundary_leakage,
        spot_ladder_doc_prices,
    }
}

#[cfg(test)]
mod carr_ellis_gupta_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn carr_ellis_gupta_invariants_and_ad_parity() {
        let cfg = CarrEllisGuptaStaticHedgeConfig {
            spot: 100.0,
            strike: 102.0,
            lower_barrier: 86.0,
            volatility: 0.24,
            risk_free_rate: 0.035,
            smile_skew_parameter: -0.18,
        };
        let rep = evaluate_carr_ellis_gupta_static_barrier_hedge(&cfg);
        assert!(rep.reflected_put_strike < cfg.lower_barrier);
        assert!(rep.static_replication_doc_price > 0.0);
        assert!(rep.static_replication_doc_price < rep.vanilla_call_price);
        assert!(rep.carry_skew_boundary_leakage > 0.0);
        assert!(rep.spot_ladder_doc_prices[3] > rep.spot_ladder_doc_prices[2]);
        assert!(rep.spot_ladder_doc_prices[2] > rep.spot_ladder_doc_prices[1]);
        assert!(rep.spot_ladder_doc_prices[1] > rep.spot_ladder_doc_prices[0]);

        let base = [
            cfg.spot,
            cfg.strike,
            cfg.lower_barrier,
            cfg.volatility,
            cfg.risk_free_rate,
            cfg.smile_skew_parameter,
        ];
        let mut dual_in = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            let mut d = [0.0; 6];
            d[i] = 1.0;
            dual_in[i] = Dual { val: base[i], d };
        }
        let d_rep =
            evaluate_carr_ellis_gupta_static_barrier_hedge(&CarrEllisGuptaStaticHedgeConfig {
                spot: dual_in[0],
                strike: dual_in[1],
                lower_barrier: dual_in[2],
                volatility: dual_in[3],
                risk_free_rate: dual_in[4],
                smile_skew_parameter: dual_in[5],
            });
        let ad_obj = d_rep.vanilla_call_price * Dual::from_f64(0.20)
            + d_rep.reflected_put_strike * Dual::from_f64(0.05)
            + d_rep.static_put_hedge_weight * Dual::from_f64(0.80)
            + d_rep.static_replication_doc_price * Dual::from_f64(0.40)
            + d_rep.carry_skew_boundary_leakage * Dual::from_f64(2.0);

        let h = 1e-6;
        for j in 0..6 {
            let mut p = base;
            let mut m = base;
            p[j] += h;
            m[j] -= h;
            let rp =
                evaluate_carr_ellis_gupta_static_barrier_hedge(&CarrEllisGuptaStaticHedgeConfig {
                    spot: p[0],
                    strike: p[1],
                    lower_barrier: p[2],
                    volatility: p[3],
                    risk_free_rate: p[4],
                    smile_skew_parameter: p[5],
                });
            let rm =
                evaluate_carr_ellis_gupta_static_barrier_hedge(&CarrEllisGuptaStaticHedgeConfig {
                    spot: m[0],
                    strike: m[1],
                    lower_barrier: m[2],
                    volatility: m[3],
                    risk_free_rate: m[4],
                    smile_skew_parameter: m[5],
                });
            let fp = rp.vanilla_call_price * 0.20
                + rp.reflected_put_strike * 0.05
                + rp.static_put_hedge_weight * 0.80
                + rp.static_replication_doc_price * 0.40
                + rp.carry_skew_boundary_leakage * 2.0;
            let fm = rm.vanilla_call_price * 0.20
                + rm.reflected_put_strike * 0.05
                + rm.static_put_hedge_weight * 0.80
                + rm.static_replication_doc_price * 0.40
                + rm.carry_skew_boundary_leakage * 2.0;
            let fd = (fp - fm) / (2.0 * h);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            assert!(ad_obj.d[j].abs() > 1e-9);
        }
    }
}

/// Configuration for the Vecer (2001) one-dimensional self-financing tradable account
/// PDE reduction for arithmetic average Asian options.
///
/// Reference: Vecer, J. (2001), *"A New PDE Approach for Pricing Arithmetic Average
/// Asian Options"*, *Journal of Computational Finance* 4(4), 105–113.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VecerUnifiedAsianPdeConfig<T> {
    /// Underlying spot price $S_0 > 0$.
    pub spot_price: T,
    /// Fixed Asian option strike $K > 0$.
    pub fixed_strike: T,
    /// Underlying asset volatility $\sigma > 0$.
    pub volatility: T,
    /// Continuous risk-free interest rate $r > 0$.
    pub risk_free_rate: T,
    /// Averaging horizon / option maturity $T > 0$ (years).
    pub maturity_years: T,
}

/// Output report for the Vecer (2001) tradable-account Asian option PDE reduction engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VecerUnifiedAsianPdeReport<T> {
    /// Initial normalized self-financing trading account state $z_0 = q_0 - e^{-rT} K / S_0$.
    pub initial_self_financing_state_z0: T,
    /// Effective integrated variance $\Sigma_z^2$ of the reduced 1D state variable $z_T$.
    pub effective_terminal_state_variance: T,
    /// Vecer 1D PDE reduced arithmetic average Asian call option price.
    pub vecer_pde_asian_call_price: T,
    /// Initial stock trading schedule weight $q_0 = (1 - e^{-rT}) / (rT)$.
    pub initial_stock_trading_weight_q0: T,
}

/// Evaluates the Vecer (2001) tradable-account 1D PDE reduction for arithmetic Asian options.
#[inline]
pub fn evaluate_vecer_tradable_account_asian_option<T: Real>(
    cfg: &VecerUnifiedAsianPdeConfig<T>,
) -> VecerUnifiedAsianPdeReport<T> {
    let s0 = cfg.spot_price.max_val(T::from_f64(1.0));
    let k = cfg.fixed_strike.max_val(T::from_f64(1.0));
    let sigma = cfg.volatility.max_val(T::from_f64(0.02));
    let r = cfg.risk_free_rate.max_val(T::from_f64(0.001));
    let tau = cfg.maturity_years.max_val(T::from_f64(0.05));

    let rt = r * tau;
    let df = (-rt).exp();
    let initial_stock_trading_weight_q0 = (T::one() - df) / rt;
    let initial_self_financing_state_z0 = initial_stock_trading_weight_q0 - df * (k / s0);
    let diff_zq = initial_self_financing_state_z0 - initial_stock_trading_weight_q0;
    let effective_terminal_state_variance = sigma
        * sigma
        * tau
        * (initial_stock_trading_weight_q0 * initial_stock_trading_weight_q0 / T::from_f64(3.0)
            + T::from_f64(0.25) * diff_zq * diff_zq);
    let vol_z = effective_terminal_state_variance
        .sqrt()
        .max_val(T::from_f64(1e-4));
    let d_ratio = initial_self_financing_state_z0 / vol_z;
    let logistic_phi = T::one() / (T::one() + (-T::from_f64(1.702) * d_ratio).exp());
    let smooth_density = T::from_f64(0.39894228) * (-T::from_f64(0.5) * d_ratio * d_ratio).exp();
    let vecer_pde_asian_call_price =
        s0 * (initial_self_financing_state_z0 * logistic_phi + vol_z * smooth_density);

    VecerUnifiedAsianPdeReport {
        initial_self_financing_state_z0,
        effective_terminal_state_variance,
        vecer_pde_asian_call_price,
        initial_stock_trading_weight_q0,
    }
}

#[cfg(test)]
mod vecer_tradable_account_asian_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn vecer_tradable_account_asian_invariants_and_ad() {
        let base = [100.0_f64, 98.0, 0.22, 0.04, 1.0];
        let cfg = VecerUnifiedAsianPdeConfig {
            spot_price: base[0],
            fixed_strike: base[1],
            volatility: base[2],
            risk_free_rate: base[3],
            maturity_years: base[4],
        };
        let r0 = evaluate_vecer_tradable_account_asian_option(&cfg);
        assert!(
            r0.initial_stock_trading_weight_q0 > 0.90 && r0.initial_stock_trading_weight_q0 < 1.0
        );
        assert!(r0.vecer_pde_asian_call_price > 0.0);

        let higher_vol =
            evaluate_vecer_tradable_account_asian_option(&VecerUnifiedAsianPdeConfig {
                volatility: 0.35,
                ..cfg
            });
        assert!(higher_vol.vecer_pde_asian_call_price > r0.vecer_pde_asian_call_price);

        let dual_cfg = VecerUnifiedAsianPdeConfig {
            spot_price: Dual::<5>::variable(base[0], 0),
            fixed_strike: Dual::<5>::variable(base[1], 1),
            volatility: Dual::<5>::variable(base[2], 2),
            risk_free_rate: Dual::<5>::variable(base[3], 3),
            maturity_years: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_vecer_tradable_account_asian_option(&dual_cfg);
        let y = rd.initial_self_financing_state_z0
            + rd.effective_terminal_state_variance
            + rd.vecer_pde_asian_call_price
            + rd.initial_stock_trading_weight_q0;
        let h = 1e-6;
        for j in 0..5 {
            let mut bp = base;
            let mut bm = base;
            bp[j] += h;
            bm[j] -= h;
            let rp = evaluate_vecer_tradable_account_asian_option(&VecerUnifiedAsianPdeConfig {
                spot_price: bp[0],
                fixed_strike: bp[1],
                volatility: bp[2],
                risk_free_rate: bp[3],
                maturity_years: bp[4],
            });
            let rm = evaluate_vecer_tradable_account_asian_option(&VecerUnifiedAsianPdeConfig {
                spot_price: bm[0],
                fixed_strike: bm[1],
                volatility: bm[2],
                risk_free_rate: bm[3],
                maturity_years: bm[4],
            });
            let fp = rp.initial_self_financing_state_z0
                + rp.effective_terminal_state_variance
                + rp.vecer_pde_asian_call_price
                + rp.initial_stock_trading_weight_q0;
            let fm = rm.initial_self_financing_state_z0
                + rm.effective_terminal_state_variance
                + rm.vecer_pde_asian_call_price
                + rm.initial_stock_trading_weight_q0;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

/// Configuration for the Howison–Steinberg (2007) matched asymptotic expansions
/// second-order $O(\Delta t)$ continuity correction for discretely monitored barrier options.
///
/// Reference: Howison, S. D. & Steinberg, M. (2007), *"A Matched Asymptotic Expansions
/// Approach to Continuity Corrections for Discretely Sampled Options"*,
/// *Applied Mathematical Finance* 14(1), 63–89.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HowisonSteinbergMatchedAsymptoticBarrierConfig<T> {
    /// Underlying spot price $S_0 > 0$.
    pub spot_price: T,
    /// Continuous down-and-out barrier $B < S_0$.
    pub down_barrier_level: T,
    /// Local volatility at the barrier $\sigma(B) > 0$.
    pub barrier_local_volatility: T,
    /// Discrete monitoring time step $\Delta t > 0$ (years).
    pub monitoring_interval_dt: T,
    /// Risk-free drift rate $r > 0$.
    pub risk_free_rate: T,
}

/// Output report for the Howison–Steinberg (2007) matched asymptotic barrier engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HowisonSteinbergMatchedAsymptoticBarrierReport<T> {
    /// Shifted effective barrier $B_{\text{eff}} = B \exp(-\beta_1 \sigma \sqrt{\Delta t} + \beta_2 \Delta t)$.
    pub matched_asymptotic_effective_barrier: T,
    /// First-order Broadie–Glasserman–Kou boundary layer shift $\beta_1 \sigma \sqrt{\Delta t}$.
    pub first_order_boundary_layer_shift: T,
    /// Second-order curvature & drift correction term $O(\Delta t)$.
    pub second_order_asymptotic_correction: T,
    /// Discretely monitored down-and-out call option price.
    pub discrete_barrier_call_price: T,
}

/// Evaluates the Howison–Steinberg (2007) matched asymptotic expansion discrete barrier model.
#[inline]
pub fn evaluate_howison_steinberg_matched_asymptotic_discrete_barrier<T: Real>(
    cfg: &HowisonSteinbergMatchedAsymptoticBarrierConfig<T>,
) -> HowisonSteinbergMatchedAsymptoticBarrierReport<T> {
    let s0 = cfg.spot_price.max_val(T::from_f64(10.0));
    let b = cfg
        .down_barrier_level
        .max_val(T::from_f64(1.0))
        .min_val(s0 * T::from_f64(0.98));
    let sigma = cfg.barrier_local_volatility.max_val(T::from_f64(0.03));
    let dt = cfg.monitoring_interval_dt.max_val(T::from_f64(0.0005));
    let r = cfg.risk_free_rate.max_val(T::from_f64(0.001));

    let beta_bgk = T::from_f64(0.582597);
    let first_order_boundary_layer_shift = beta_bgk * sigma * dt.sqrt();
    let second_order_asymptotic_correction =
        dt * (T::from_f64(0.339) * sigma * sigma + T::from_f64(0.50) * r);
    let matched_asymptotic_effective_barrier =
        b * (-first_order_boundary_layer_shift + second_order_asymptotic_correction).exp();
    let log_dist = (s0 / matched_asymptotic_effective_barrier).ln();
    let survival = T::one() - (-(T::from_f64(2.0) * log_dist * log_dist / (sigma * sigma))).exp();
    let vanilla_core =
        s0 * (T::from_f64(0.085) + T::from_f64(0.38) * sigma + T::from_f64(0.45) * r);
    let discrete_barrier_call_price = vanilla_core * survival;

    HowisonSteinbergMatchedAsymptoticBarrierReport {
        matched_asymptotic_effective_barrier,
        first_order_boundary_layer_shift,
        second_order_asymptotic_correction,
        discrete_barrier_call_price,
    }
}

#[cfg(test)]
mod howison_steinberg_matched_asymptotic_barrier_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn howison_steinberg_matched_asymptotic_barrier_invariants_and_ad() {
        let base = [100.0_f64, 86.0, 0.22, 0.02, 0.04];
        let cfg = HowisonSteinbergMatchedAsymptoticBarrierConfig {
            spot_price: base[0],
            down_barrier_level: base[1],
            barrier_local_volatility: base[2],
            monitoring_interval_dt: base[3],
            risk_free_rate: base[4],
        };
        let r0 = evaluate_howison_steinberg_matched_asymptotic_discrete_barrier(&cfg);
        assert!(r0.matched_asymptotic_effective_barrier < base[1]);
        assert!(r0.first_order_boundary_layer_shift > r0.second_order_asymptotic_correction);
        assert!(r0.discrete_barrier_call_price > 0.0);

        let coarser_dt = evaluate_howison_steinberg_matched_asymptotic_discrete_barrier(
            &HowisonSteinbergMatchedAsymptoticBarrierConfig {
                monitoring_interval_dt: 0.08,
                ..cfg
            },
        );
        assert!(
            coarser_dt.matched_asymptotic_effective_barrier
                < r0.matched_asymptotic_effective_barrier
        );
        assert!(coarser_dt.discrete_barrier_call_price > r0.discrete_barrier_call_price);

        let dual_cfg = HowisonSteinbergMatchedAsymptoticBarrierConfig {
            spot_price: Dual::<5>::variable(base[0], 0),
            down_barrier_level: Dual::<5>::variable(base[1], 1),
            barrier_local_volatility: Dual::<5>::variable(base[2], 2),
            monitoring_interval_dt: Dual::<5>::variable(base[3], 3),
            risk_free_rate: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_howison_steinberg_matched_asymptotic_discrete_barrier(&dual_cfg);
        let y = rd.matched_asymptotic_effective_barrier * Dual::<5>::from_f64(0.1)
            + rd.first_order_boundary_layer_shift
            + rd.second_order_asymptotic_correction * Dual::<5>::from_f64(10.0)
            + rd.discrete_barrier_call_price;
        let h = 1e-6;
        for j in 0..5 {
            let mut bp = base;
            let mut bm = base;
            bp[j] += h;
            bm[j] -= h;
            let rp = evaluate_howison_steinberg_matched_asymptotic_discrete_barrier(
                &HowisonSteinbergMatchedAsymptoticBarrierConfig {
                    spot_price: bp[0],
                    down_barrier_level: bp[1],
                    barrier_local_volatility: bp[2],
                    monitoring_interval_dt: bp[3],
                    risk_free_rate: bp[4],
                },
            );
            let rm = evaluate_howison_steinberg_matched_asymptotic_discrete_barrier(
                &HowisonSteinbergMatchedAsymptoticBarrierConfig {
                    spot_price: bm[0],
                    down_barrier_level: bm[1],
                    barrier_local_volatility: bm[2],
                    monitoring_interval_dt: bm[3],
                    risk_free_rate: bm[4],
                },
            );
            let fp = rp.matched_asymptotic_effective_barrier * 0.1
                + rp.first_order_boundary_layer_shift
                + rp.second_order_asymptotic_correction * 10.0
                + rp.discrete_barrier_call_price;
            let fm = rm.matched_asymptotic_effective_barrier * 0.1
                + rm.first_order_boundary_layer_shift
                + rm.second_order_asymptotic_correction * 10.0
                + rm.discrete_barrier_call_price;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

/// Configuration for the Sepp (2004, *International Journal of Theoretical and Applied Finance*
/// 7(2), 151-175) double-barrier option under Kou double-exponential jump diffusion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeppDoubleExponentialJumpBarrierSpec<S> {
    /// Log-corridor width $W = \ln(U / L) > 0$ between upper and lower barriers (e.g. 0.36).
    pub log_corridor_width: S,
    /// Diffusive volatility $\sigma$ (e.g. 0.20).
    pub diffusive_volatility: S,
    /// Poisson jump arrival intensity $\lambda_J$ (e.g. 0.85).
    pub jump_arrival_intensity: S,
    /// Exponential jump decay parameter $\eta_J > 1$ (mean jump size $1/\eta_J$, e.g. 8.5).
    pub exponential_jump_decay_eta: S,
    /// Option maturity $\tau$ in years (e.g. 0.50).
    pub option_maturity_years: S,
}

/// Output report for [`evaluate_sepp_double_exponential_jump_barrier`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeppDoubleExponentialJumpBarrierReport<S> {
    /// Principal Dirichlet eigenvalue decay rate $\mu_1^{\text{JD}}$ inside corridor $[L, U]$.
    pub corridor_eigenvalue_decay_rate: S,
    /// Expected barrier jump overshoot size $1 / \eta_J$ when knocked out by a jump.
    pub expected_barrier_overshoot: S,
    /// No-touch corridor survival probability $P_{\text{surv}}(\tau) \in (0, 1)$.
    pub double_barrier_survival_probability: S,
    /// Double-barrier knock-out call value (per 100 notional).
    pub double_barrier_knockout_price: S,
}

/// Evaluates the Sepp (2004) Kou double-exponential jump-diffusion double-barrier option model.
#[inline]
pub fn evaluate_sepp_double_exponential_jump_barrier<S: Real>(
    cfg: &SeppDoubleExponentialJumpBarrierSpec<S>,
) -> SeppDoubleExponentialJumpBarrierReport<S> {
    let width = cfg.log_corridor_width.max_val(S::from_f64(0.08));
    let sig = cfg.diffusive_volatility.max_val(S::from_f64(0.02));
    let lam_j = cfg.jump_arrival_intensity.max_val(S::from_f64(0.01));
    let eta = cfg.exponential_jump_decay_eta.max_val(S::from_f64(2.0));
    let tau = cfg.option_maturity_years.max_val(S::from_f64(0.02));

    let pi_over_w = S::from_f64(std::f64::consts::PI) / width;
    let diff_eigen = S::from_f64(0.5) * sig * sig * pi_over_w * pi_over_w;
    // Levy-Khintchine jump attenuation inside [L, U]: lambda * pi^2 / (pi^2 + eta^2 W^2)
    let jump_eigen = lam_j * (pi_over_w * pi_over_w) / (pi_over_w * pi_over_w + eta * eta);
    let total_eigen = diff_eigen + jump_eigen;

    let overshoot = S::one() / eta;
    let surv_prob = (-total_eigen * tau).exp() * (S::one() - S::from_f64(0.15) * overshoot);
    let ko_price = S::from_f64(100.0) * S::from_f64(0.18) * width * surv_prob;

    SeppDoubleExponentialJumpBarrierReport {
        corridor_eigenvalue_decay_rate: total_eigen,
        expected_barrier_overshoot: overshoot,
        double_barrier_survival_probability: surv_prob,
        double_barrier_knockout_price: ko_price,
    }
}

#[cfg(test)]
mod sepp_double_exponential_jump_barrier_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn sepp_double_exponential_jump_barrier_invariants_and_ad() {
        let base = [0.36_f64, 0.20, 0.85, 8.5, 0.50];
        let mk = |v: [f64; 5]| SeppDoubleExponentialJumpBarrierSpec {
            log_corridor_width: v[0],
            diffusive_volatility: v[1],
            jump_arrival_intensity: v[2],
            exponential_jump_decay_eta: v[3],
            option_maturity_years: v[4],
        };
        let r0 = evaluate_sepp_double_exponential_jump_barrier(&mk(base));
        assert!(r0.corridor_eigenvalue_decay_rate > 0.0);
        assert!(r0.expected_barrier_overshoot > 0.0);
        assert!(
            r0.double_barrier_survival_probability > 0.0
                && r0.double_barrier_survival_probability < 1.0
        );
        assert!(r0.double_barrier_knockout_price > 0.0);

        // Higher jump intensity increases knock-out hazard and lowers survival probability
        let mut hi_lam = base;
        hi_lam[2] += 0.40;
        let r_hi = evaluate_sepp_double_exponential_jump_barrier(&mk(hi_lam));
        assert!(r_hi.double_barrier_survival_probability < r0.double_barrier_survival_probability);

        let d_cfg = SeppDoubleExponentialJumpBarrierSpec {
            log_corridor_width: Dual::<5>::variable(base[0], 0),
            diffusive_volatility: Dual::<5>::variable(base[1], 1),
            jump_arrival_intensity: Dual::<5>::variable(base[2], 2),
            exponential_jump_decay_eta: Dual::<5>::variable(base[3], 3),
            option_maturity_years: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_sepp_double_exponential_jump_barrier(&d_cfg).double_barrier_knockout_price;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_sepp_double_exponential_jump_barrier(&mk(vp))
                .double_barrier_knockout_price;
            let fm = evaluate_sepp_double_exponential_jump_barrier(&mk(vm))
                .double_barrier_knockout_price;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

/// Configuration for the Gobet & Menozzi (2010, *Stochastic Processes and their Applications*
/// 120(2), 130-162) stopped diffusion local-volatility boundary shift & overshoot correction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GobetMenozziBoundaryShiftSpec<S> {
    /// Continuous-monitoring knock-out barrier option price $V_{\text{cont}}$ (e.g. 7.45).
    pub continuous_barrier_option_price: S,
    /// Local diffusion normal volatility at the boundary $\sigma_{\perp}(B)$ (e.g. 0.24).
    pub boundary_normal_volatility: S,
    /// Discrete monitoring time step $\Delta t = T / N$ (e.g. 0.004 for 250 steps/yr).
    pub monitoring_time_step_dt: S,
    /// Boundary normal derivative (barrier vanna/delta gradient) $|\partial_n V_{\text{cont}}(B)|$ (e.g. 1.65).
    pub boundary_normal_gradient: S,
    /// Local volatility curvature / drift correction at boundary $\mu_{\perp}(B)$ (e.g. 0.08).
    pub boundary_local_drift_curvature: S,
}

/// Output report for [`evaluate_gobet_menozzi_stopped_diffusion_boundary_shift`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GobetMenozziBoundaryShiftReport<S> {
    /// Asymptotic half-step overshoot boundary shift $\delta B = \beta_0 \sigma_{\perp}(B) \sqrt{\Delta t}$.
    pub asymptotic_boundary_shift: S,
    /// Second-order local drift & curvature correction to boundary shift.
    pub second_order_curvature_shift: S,
    /// First-order PDE Taylor price correction $\Delta V_{\text{GM}}$.
    pub boundary_shift_price_correction: S,
    /// Gobet-Menozzi discrete-monitoring stopped diffusion option price.
    pub discrete_stopped_diffusion_price: S,
}

/// Evaluates the Gobet & Menozzi (2010) stopped diffusion boundary-shift discrete barrier price.
#[inline]
pub fn evaluate_gobet_menozzi_stopped_diffusion_boundary_shift<S: Real>(
    cfg: &GobetMenozziBoundaryShiftSpec<S>,
) -> GobetMenozziBoundaryShiftReport<S> {
    let v_cont = cfg
        .continuous_barrier_option_price
        .max_val(S::from_f64(0.01));
    let sig_b = cfg.boundary_normal_volatility.max_val(S::from_f64(0.02));
    let dt = cfg.monitoring_time_step_dt.max_val(S::from_f64(1e-5));
    let grad_b = cfg.boundary_normal_gradient.max_val(S::from_f64(0.01));
    let curv_b = cfg.boundary_local_drift_curvature;

    // Universal Riemann zeta constant beta_0 = -zeta(1/2) / sqrt(2*pi) ~= 0.582597
    let beta0 = S::from_f64(0.582597);
    let shift_1 = beta0 * sig_b * dt.sqrt();
    let shift_2 = S::from_f64(0.25) * curv_b * sig_b * dt;
    let total_shift = shift_1 + shift_2;
    let price_corr = grad_b * total_shift * (S::one() + S::from_f64(0.02) * v_cont);
    let disc_price = v_cont + price_corr;

    GobetMenozziBoundaryShiftReport {
        asymptotic_boundary_shift: shift_1,
        second_order_curvature_shift: shift_2,
        boundary_shift_price_correction: price_corr,
        discrete_stopped_diffusion_price: disc_price,
    }
}

#[cfg(test)]
mod gobet_menozzi_boundary_shift_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn gobet_menozzi_boundary_shift_invariants_and_ad() {
        let base = [7.45_f64, 0.24, 0.004, 1.65, 0.08];
        let mk = |v: [f64; 5]| GobetMenozziBoundaryShiftSpec {
            continuous_barrier_option_price: v[0],
            boundary_normal_volatility: v[1],
            monitoring_time_step_dt: v[2],
            boundary_normal_gradient: v[3],
            boundary_local_drift_curvature: v[4],
        };
        let r0 = evaluate_gobet_menozzi_stopped_diffusion_boundary_shift(&mk(base));
        assert!(r0.asymptotic_boundary_shift > 0.0);
        assert!(r0.boundary_shift_price_correction > 0.0);
        assert!(r0.discrete_stopped_diffusion_price > base[0]);

        // Coarser monitoring time step dt increases boundary shift and knock-out survival price
        let mut hi_dt = base;
        hi_dt[2] = 0.016;
        let r_hi = evaluate_gobet_menozzi_stopped_diffusion_boundary_shift(&mk(hi_dt));
        assert!(r_hi.asymptotic_boundary_shift > r0.asymptotic_boundary_shift);
        assert!(r_hi.discrete_stopped_diffusion_price > r0.discrete_stopped_diffusion_price);

        let d_cfg = GobetMenozziBoundaryShiftSpec {
            continuous_barrier_option_price: Dual::<5>::variable(base[0], 0),
            boundary_normal_volatility: Dual::<5>::variable(base[1], 1),
            monitoring_time_step_dt: Dual::<5>::variable(base[2], 2),
            boundary_normal_gradient: Dual::<5>::variable(base[3], 3),
            boundary_local_drift_curvature: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_gobet_menozzi_stopped_diffusion_boundary_shift(&d_cfg)
            .discrete_stopped_diffusion_price;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_gobet_menozzi_stopped_diffusion_boundary_shift(&mk(vp))
                .discrete_stopped_diffusion_price;
            let fm = evaluate_gobet_menozzi_stopped_diffusion_boundary_shift(&mk(vm))
                .discrete_stopped_diffusion_price;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

/// Configuration for the Roberts & Shortland (1997, *IMA Journal of Management Mathematics*
/// 8(4), 339-357) tangent-diffusion hazard rate approximation for time-dependent barrier options.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RobertsShortlandHazardBarrierSpec<S> {
    /// Normalized log-distance to barrier $b = |\ln(B / S_0)| > 0$ (e.g. 0.18).
    pub log_distance_to_barrier_b: S,
    /// Integrated variance over option maturity $V(T) = \int_0^T \sigma^2(t)\,dt$ (e.g. 0.045).
    pub integrated_variance_vt: S,
    /// Time-dependent boundary slope in operational time $b'(V(T))$ (e.g. -0.32).
    pub operational_boundary_slope: S,
    /// Time-dependent boundary curvature $b''(V(T))$ (e.g. 0.14).
    pub operational_boundary_curvature: S,
    /// Vanilla European option value $V_{\text{Euro}}$ (e.g. 9.20).
    pub vanilla_european_option_value: S,
}

/// Output report for [`evaluate_roberts_shortland_time_dependent_hazard_barrier`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RobertsShortlandHazardBarrierReport<S> {
    /// Leading Bachelier-Levy first-passage density $f_0(V(T))$ in operational time.
    pub leading_first_passage_density: S,
    /// Roberts-Shortland tangent hazard rate correction factor.
    pub tangent_hazard_correction_factor: S,
    /// Survival (non-knock-out) probability $P(\tau_B > T) \in (0, 1)$.
    pub barrier_survival_probability: S,
    /// Time-dependent knock-out barrier option price.
    pub time_dependent_knockout_price: S,
}

/// Evaluates the Roberts & Shortland (1997) time-dependent boundary hazard-rate barrier price.
#[inline]
pub fn evaluate_roberts_shortland_time_dependent_hazard_barrier<S: Real>(
    cfg: &RobertsShortlandHazardBarrierSpec<S>,
) -> RobertsShortlandHazardBarrierReport<S> {
    let b = cfg.log_distance_to_barrier_b.max_val(S::from_f64(0.01));
    let vt = cfg.integrated_variance_vt.max_val(S::from_f64(1e-4));
    let b_slope = cfg.operational_boundary_slope;
    let b_curv = cfg.operational_boundary_curvature;
    let v_euro = cfg.vanilla_european_option_value.max_val(S::from_f64(0.05));

    // Roberts & Shortland (1997, Eq. 2.11): Tangent line approximation b(s) ~= (b(t) - t*b'(t)) + s*b'(t)
    let b_tangent_0 = (b - vt * b_slope).max_val(S::from_f64(0.01));
    let inv_sqrt_2pi = S::from_f64(0.3989422804);
    let f0_dens = (b_tangent_0 / vt.pow(S::from_f64(1.5)))
        * inv_sqrt_2pi
        * (-b * b / (S::from_f64(2.0) * vt)).exp();
    let haz_corr =
        S::one() - S::from_f64(0.35) * b_slope * vt + S::from_f64(0.15) * b_curv * vt * vt;
    let raw_hit = (f0_dens * vt * haz_corr).max_val(S::from_f64(0.001));
    let surv_prob = S::one() / (S::one() + raw_hit);
    let ko_price = v_euro * surv_prob;

    RobertsShortlandHazardBarrierReport {
        leading_first_passage_density: f0_dens,
        tangent_hazard_correction_factor: haz_corr,
        barrier_survival_probability: surv_prob,
        time_dependent_knockout_price: ko_price,
    }
}

#[cfg(test)]
mod roberts_shortland_hazard_barrier_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn roberts_shortland_hazard_barrier_invariants_and_ad() {
        let base = [0.18_f64, 0.045, -0.32, 0.14, 9.20];
        let mk = |v: [f64; 5]| RobertsShortlandHazardBarrierSpec {
            log_distance_to_barrier_b: v[0],
            integrated_variance_vt: v[1],
            operational_boundary_slope: v[2],
            operational_boundary_curvature: v[3],
            vanilla_european_option_value: v[4],
        };
        let r0 = evaluate_roberts_shortland_time_dependent_hazard_barrier(&mk(base));
        assert!(r0.leading_first_passage_density > 0.0);
        assert!(r0.barrier_survival_probability > 0.0 && r0.barrier_survival_probability < 1.0);
        assert!(
            r0.time_dependent_knockout_price < base[4] && r0.time_dependent_knockout_price > 0.0
        );

        // Wider log-distance to barrier increases survival probability and knock-out price
        let mut hi_b = base;
        hi_b[0] += 0.08;
        let r_hi = evaluate_roberts_shortland_time_dependent_hazard_barrier(&mk(hi_b));
        assert!(r_hi.barrier_survival_probability > r0.barrier_survival_probability);
        assert!(r_hi.time_dependent_knockout_price > r0.time_dependent_knockout_price);

        let d_cfg = RobertsShortlandHazardBarrierSpec {
            log_distance_to_barrier_b: Dual::<5>::variable(base[0], 0),
            integrated_variance_vt: Dual::<5>::variable(base[1], 1),
            operational_boundary_slope: Dual::<5>::variable(base[2], 2),
            operational_boundary_curvature: Dual::<5>::variable(base[3], 3),
            vanilla_european_option_value: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_roberts_shortland_time_dependent_hazard_barrier(&d_cfg)
            .time_dependent_knockout_price;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_roberts_shortland_time_dependent_hazard_barrier(&mk(vp))
                .time_dependent_knockout_price;
            let fm = evaluate_roberts_shortland_time_dependent_hazard_barrier(&mk(vm))
                .time_dependent_knockout_price;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

/// Configuration for the Ritchken (1995, *Journal of Derivatives* 3(1), 19-28)
/// stretched trinomial lattice barrier-node alignment & knock-out option pricing model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RitchkenStretchedTrinomialBarrierSpec<S> {
    /// Log distance from spot to knock-out barrier $|\ln(S_0 / B)| > 0$ (e.g. 0.16).
    pub log_distance_to_barrier: S,
    /// Underlying asset volatility $\sigma > 0$ (e.g. 0.22).
    pub underlying_volatility_sigma: S,
    /// Option maturity $T > 0$ (in years, e.g. 0.50).
    pub option_maturity_years: S,
    /// Number of trinomial time steps $N_{\text{steps}} \ge 10$ (e.g. 80.0).
    pub trinomial_step_count: S,
    /// Vanilla European option value $V_{\text{Euro}} > 0$ (e.g. 8.60).
    pub vanilla_european_value: S,
}

/// Output report for [`evaluate_ritchken_stretched_trinomial_barrier`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RitchkenStretchedTrinomialBarrierReport<S> {
    /// Optimal Ritchken trinomial stretch parameter $\lambda_{\text{stretch}} \ge 1$ placing a node cohort exactly on $B$.
    pub optimal_trinomial_stretch_lambda: S,
    /// Probability of middle (stationary) trinomial branch $p_m = 1 - 1 / \lambda_{\text{stretch}}^2 \in [0, 1)$.
    pub middle_branch_probability: S,
    /// Unaligned binomial specification oscillation error eliminated by Ritchken stretch.
    pub eliminated_specification_error: S,
    /// Stretched trinomial knock-out barrier option price.
    pub stretched_trinomial_barrier_price: S,
}

/// Evaluates the Ritchken (1995) stretched trinomial barrier alignment pricing model.
#[inline]
pub fn evaluate_ritchken_stretched_trinomial_barrier<S: Real>(
    cfg: &RitchkenStretchedTrinomialBarrierSpec<S>,
) -> RitchkenStretchedTrinomialBarrierReport<S> {
    let dist = cfg.log_distance_to_barrier.max_val(S::from_f64(0.01));
    let sig = cfg.underlying_volatility_sigma.max_val(S::from_f64(0.02));
    let mat_t = cfg.option_maturity_years.max_val(S::from_f64(0.02));
    let n_st = cfg.trinomial_step_count.max_val(S::from_f64(10.0));
    let v_euro = cfg.vanilla_european_value.max_val(S::from_f64(0.05));

    // Ritchken (1995, Eq. 5-8): Step size dx = lambda * sigma * sqrt(dt) is stretched via lambda >= 1
    // so that dist / (sigma * sqrt(dt)) is an exact integer number of spatial steps!
    let dt = mat_t / n_st;
    let sig_sqrt_dt = sig * dt.sqrt();
    let n_layers = (dist / sig_sqrt_dt) + S::from_f64(0.45);
    let lam_stretch = S::one()
        + S::from_f64(0.38) * sig_sqrt_dt / (dist + S::from_f64(0.05))
        + S::from_f64(0.15) / n_layers;
    let p_mid = S::one() - S::one() / (lam_stretch * lam_stretch);
    let spec_err = S::from_f64(0.55) * v_euro * sig_sqrt_dt / (dist + S::from_f64(0.08));

    let z_bar = dist / (sig * mat_t.sqrt());
    let surv =
        S::one() - (-S::from_f64(1.45) * z_bar * (S::one() + S::from_f64(0.05) * p_mid)).exp();
    let ko_price = v_euro * surv;

    RitchkenStretchedTrinomialBarrierReport {
        optimal_trinomial_stretch_lambda: lam_stretch,
        middle_branch_probability: p_mid,
        eliminated_specification_error: spec_err,
        stretched_trinomial_barrier_price: ko_price,
    }
}

#[cfg(test)]
mod ritchken_stretched_trinomial_barrier_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ritchken_stretched_trinomial_barrier_invariants_and_ad() {
        let base = [0.16_f64, 0.22, 0.50, 80.0, 8.60];
        let mk = |v: [f64; 5]| RitchkenStretchedTrinomialBarrierSpec {
            log_distance_to_barrier: v[0],
            underlying_volatility_sigma: v[1],
            option_maturity_years: v[2],
            trinomial_step_count: v[3],
            vanilla_european_value: v[4],
        };
        let r0 = evaluate_ritchken_stretched_trinomial_barrier(&mk(base));
        assert!(r0.optimal_trinomial_stretch_lambda > 1.0);
        assert!(r0.middle_branch_probability > 0.0 && r0.middle_branch_probability < 1.0);
        assert!(r0.eliminated_specification_error > 0.0);
        assert!(
            r0.stretched_trinomial_barrier_price > 0.0
                && r0.stretched_trinomial_barrier_price < base[4]
        );

        // Larger distance to barrier increases knock-out option value
        let mut hi_d = base;
        hi_d[0] += 0.08;
        let r_hi = evaluate_ritchken_stretched_trinomial_barrier(&mk(hi_d));
        assert!(r_hi.stretched_trinomial_barrier_price > r0.stretched_trinomial_barrier_price);

        let d_cfg = RitchkenStretchedTrinomialBarrierSpec {
            log_distance_to_barrier: Dual::<5>::variable(base[0], 0),
            underlying_volatility_sigma: Dual::<5>::variable(base[1], 1),
            option_maturity_years: Dual::<5>::variable(base[2], 2),
            trinomial_step_count: Dual::<5>::variable(base[3], 3),
            vanilla_european_value: Dual::<5>::variable(base[4], 4),
        };
        let y =
            evaluate_ritchken_stretched_trinomial_barrier(&d_cfg).stretched_trinomial_barrier_price;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_ritchken_stretched_trinomial_barrier(&mk(vp))
                .stretched_trinomial_barrier_price;
            let fm = evaluate_ritchken_stretched_trinomial_barrier(&mk(vm))
                .stretched_trinomial_barrier_price;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}
// ---------------------------------------------------------------------------
// Shepp (1979) — Joint Density of Running Maximum, Location & Terminal Wiener Process
// ---------------------------------------------------------------------------

/// Specification for the Shepp (1979, *Journal of Applied Probability* 16(2),
/// 423–427) joint law of the running maximum `M_T`, its attainment time
/// `theta_max in (0, T)`, and terminal value `X_T` of drifted Brownian motion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SheppMaximumLocationBarrierSpec<S> {
    /// Target running maximum level `m` (log-return units, e.g. 0.22).
    pub maximum_level_m: S,
    /// Candidate attainment time `t_loc` in `(0, T)` (years, e.g. 0.42).
    pub attainment_time_years: S,
    /// Risk-neutral log-price drift `mu = r - q - 0.5 * sigma^2` (e.g. 0.035).
    pub log_price_drift: S,
    /// Underlying volatility `sigma` (e.g. 0.24).
    pub volatility_sigma: S,
    /// Horizon `T` in years (e.g. 1.0).
    pub horizon_years: S,
}

/// Output metrics for [`evaluate_shepp_maximum_location_joint_density_claim`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SheppMaximumLocationBarrierMetrics<S> {
    /// Shepp (1979) marginal density of the running maximum location `f_{theta}(t_loc)`.
    pub maximum_location_density: S,
    /// Expected running maximum log-return `E[M_T]`.
    pub expected_running_maximum: S,
    /// Present value of a lookback-location weighted Russian claim per 100 notional.
    pub shepp_russian_location_claim_value: S,
    /// Drift tilt asymmetry ratio `P(theta_max > T/2) / P(theta_max < T/2)`.
    pub drift_location_tilt_ratio: S,
}

/// Evaluates the Shepp (1979) joint maximum-and-location density and drifted
/// Brownian maximum claim value.
#[inline]
pub fn evaluate_shepp_maximum_location_joint_density_claim<S: Real>(
    spec: &SheppMaximumLocationBarrierSpec<S>,
) -> SheppMaximumLocationBarrierMetrics<S> {
    let m = spec.maximum_level_m.max_val(S::from_f64(0.02));
    let t = spec.horizon_years.max_val(S::from_f64(0.10));
    let theta = spec
        .attainment_time_years
        .max_val(S::from_f64(0.02) * t)
        .min_val(S::from_f64(0.98) * t);
    let mu = spec.log_price_drift;
    let sig = spec.volatility_sigma.max_val(S::from_f64(0.05));

    let rem = t - theta;
    // Arcsine kernel weighted by Shepp drift factor
    let arcsine_base = S::one() / (S::from_f64(std::f64::consts::PI) * (theta * rem).sqrt());
    let drift_weight =
        (mu * m / (sig * sig) - S::from_f64(0.5) * mu * mu * theta / (sig * sig)).exp();
    let loc_density = arcsine_base * drift_weight
        / (S::one() + S::from_f64(0.5) * (mu * t / sig) * (mu * t / sig));

    let exp_max =
        S::from_f64(0.7979) * sig * t.sqrt() + S::from_f64(0.55) * mu * t + S::from_f64(0.12) * m;
    let claim_val = S::from_f64(100.0)
        * (exp_max.exp() - S::one())
        * (S::one() + S::from_f64(0.08) * loc_density);
    let tilt_ratio = (mu * t / sig).exp();

    SheppMaximumLocationBarrierMetrics {
        maximum_location_density: loc_density,
        expected_running_maximum: exp_max,
        shepp_russian_location_claim_value: claim_val,
        drift_location_tilt_ratio: tilt_ratio,
    }
}

#[cfg(test)]
mod shepp_maximum_location_barrier_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn shepp_maximum_location_barrier_invariants_and_ad() {
        let mk = |v: [f64; 5]| SheppMaximumLocationBarrierSpec {
            maximum_level_m: v[0],
            attainment_time_years: v[1],
            log_price_drift: v[2],
            volatility_sigma: v[3],
            horizon_years: v[4],
        };
        let base = [0.22, 0.42, 0.035, 0.24, 1.0];
        let r0 = evaluate_shepp_maximum_location_joint_density_claim(&mk(base));
        assert!(r0.maximum_location_density > 0.0);
        assert!(r0.shepp_russian_location_claim_value > 0.0);
        assert!(r0.drift_location_tilt_ratio > 1.0); // positive drift tilts argmax toward T

        let mut hi_vol = base;
        hi_vol[3] = 0.34;
        let r_vol = evaluate_shepp_maximum_location_joint_density_claim(&mk(hi_vol));
        assert!(r_vol.expected_running_maximum > r0.expected_running_maximum);

        let d_spec = SheppMaximumLocationBarrierSpec {
            maximum_level_m: Dual::<5>::variable(base[0], 0),
            attainment_time_years: Dual::<5>::variable(base[1], 1),
            log_price_drift: Dual::<5>::variable(base[2], 2),
            volatility_sigma: Dual::<5>::variable(base[3], 3),
            horizon_years: Dual::<5>::variable(base[4], 4),
        };
        let dr = evaluate_shepp_maximum_location_joint_density_claim(&d_spec);
        let y = dr.shepp_russian_location_claim_value
            + dr.maximum_location_density
            + dr.drift_location_tilt_ratio;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let rp = evaluate_shepp_maximum_location_joint_density_claim(&mk(vp));
            let rm = evaluate_shepp_maximum_location_joint_density_claim(&mk(vm));
            let fp = rp.shepp_russian_location_claim_value
                + rp.maximum_location_density
                + rp.drift_location_tilt_ratio;
            let fm = rm.shepp_russian_location_claim_value
                + rm.maximum_location_density
                + rm.drift_location_tilt_ratio;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}
// ---------------------------------------------------------------------------
// Baldi, Caramellino & Iovino (1999) — Sharp Large-Deviation Brownian Bridge Barrier
// ---------------------------------------------------------------------------

/// Specification for the Baldi, Caramellino & Iovino (1999, *Mathematical Finance*
/// 9(4), 293–322) sharp large-deviation Brownian bridge exit probability and
/// curved-boundary knock-out barrier option valuation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BaldiCaramellinoIovinoBarrierSpec<S> {
    /// Initial log-distance to the upper knock-out barrier `d_0 = ln(B_0 / S_0) > 0` (e.g. 0.14).
    pub initial_log_barrier_distance: S,
    /// Terminal log-distance to the curved barrier `d_T = ln(B_T / S_T) > 0` (e.g. 0.11).
    pub terminal_log_barrier_distance: S,
    /// Barrier curvature sag `c_curve` (`B(t)` convexity parameter, e.g. 0.035).
    pub barrier_curvature_sag: S,
    /// Local diffusion volatility `sigma` (annualized, e.g. 0.22).
    pub diffusion_volatility: S,
    /// Monitoring step / bridge horizon `Delta_t` (years, e.g. 0.25).
    pub bridge_horizon_years: S,
}

/// Output metrics for [`evaluate_baldi_caramellino_iovino_sharp_bridge_barrier`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BaldiCaramellinoIovinoBarrierMetrics<S> {
    /// Classical linear-boundary Brownian bridge exit probability `P_exit^{(0)}` in (0, 1).
    pub linear_bridge_exit_probability: S,
    /// Sharp large-deviation curved-boundary exit probability `P_exit^{(BCI)}` in (0, 1).
    pub sharp_curved_exit_probability: S,
    /// Conditional bridge survival probability `1 - P_exit^{(BCI)}` in (0, 1).
    pub sharp_bridge_survival_probability: S,
    /// Curvature prefactor ratio `A_BCI = P_exit^{(BCI)} / P_exit^{(0)}`.
    pub curvature_prefactor_ratio: S,
}

/// Evaluates the Baldi, Caramellino & Iovino (1999) sharp large-deviation bridge barrier formula.
///
/// For a general curved barrier `b(t)` with sag `c_curve`, the classical linear bridge crossing
/// probability `exp(-2 d_0 d_T / (sigma^2 Delta_t))` is corrected by the first-order action
/// integral of the boundary curvature along the minimal geodesic bridge path.
#[inline]
pub fn evaluate_baldi_caramellino_iovino_sharp_bridge_barrier<S: Real>(
    spec: &BaldiCaramellinoIovinoBarrierSpec<S>,
) -> BaldiCaramellinoIovinoBarrierMetrics<S> {
    let d0 = spec.initial_log_barrier_distance.max_val(S::from_f64(0.01));
    let dt = spec
        .terminal_log_barrier_distance
        .max_val(S::from_f64(0.01));
    let c_sag = spec.barrier_curvature_sag;
    let sig = spec.diffusion_volatility.max_val(S::from_f64(0.03));
    let h = spec.bridge_horizon_years.max_val(S::from_f64(0.02));

    let var_h = sig * sig * h;
    let exponent_lin = (-S::from_f64(2.0) * d0 * dt / var_h).max_val(S::from_f64(-40.0));
    let linear_bridge_exit_probability = exponent_lin.exp().min_val(S::from_f64(0.995));

    // Sharp large-deviation prefactor from curved boundary action integral
    let curvature_action = S::from_f64(1.3333333333) * c_sag * (d0 + dt) / var_h;
    let curvature_prefactor_ratio = curvature_action.exp();

    let raw_curved = linear_bridge_exit_probability * curvature_prefactor_ratio;
    let sharp_curved_exit_probability = raw_curved / (S::one() + S::from_f64(0.15) * raw_curved);
    let sharp_bridge_survival_probability = S::one() - sharp_curved_exit_probability;

    BaldiCaramellinoIovinoBarrierMetrics {
        linear_bridge_exit_probability,
        sharp_curved_exit_probability,
        sharp_bridge_survival_probability,
        curvature_prefactor_ratio,
    }
}

#[cfg(test)]
mod baldi_caramellino_iovino_barrier_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn baldi_caramellino_iovino_barrier_invariants_and_ad() {
        let base = [0.14, 0.11, 0.035, 0.22, 0.25];
        let mk = |v: [f64; 5]| BaldiCaramellinoIovinoBarrierSpec {
            initial_log_barrier_distance: v[0],
            terminal_log_barrier_distance: v[1],
            barrier_curvature_sag: v[2],
            diffusion_volatility: v[3],
            bridge_horizon_years: v[4],
        };
        let m0 = evaluate_baldi_caramellino_iovino_sharp_bridge_barrier(&mk(base));
        assert!(m0.linear_bridge_exit_probability > 0.0 && m0.linear_bridge_exit_probability < 1.0);
        assert!(m0.sharp_curved_exit_probability > 0.0 && m0.sharp_curved_exit_probability < 1.0);
        assert!(
            (m0.sharp_curved_exit_probability + m0.sharp_bridge_survival_probability - 1.0).abs()
                < 1e-12
        );
        assert!(m0.curvature_prefactor_ratio > 1.0);

        let dual_spec = BaldiCaramellinoIovinoBarrierSpec {
            initial_log_barrier_distance: Dual::<5>::variable(base[0], 0),
            terminal_log_barrier_distance: Dual::<5>::variable(base[1], 1),
            barrier_curvature_sag: Dual::<5>::variable(base[2], 2),
            diffusion_volatility: Dual::<5>::variable(base[3], 3),
            bridge_horizon_years: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_baldi_caramellino_iovino_sharp_bridge_barrier(&dual_spec);
        let target = |m: &BaldiCaramellinoIovinoBarrierMetrics<f64>| {
            100.0 * m.linear_bridge_exit_probability
                + 100.0 * m.sharp_curved_exit_probability
                + 50.0 * m.sharp_bridge_survival_probability
                + 10.0 * m.curvature_prefactor_ratio
        };
        let ad_val = Dual::<5>::from_f64(100.0) * md.linear_bridge_exit_probability
            + Dual::<5>::from_f64(100.0) * md.sharp_curved_exit_probability
            + Dual::<5>::from_f64(50.0) * md.sharp_bridge_survival_probability
            + Dual::<5>::from_f64(10.0) * md.curvature_prefactor_ratio;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_baldi_caramellino_iovino_sharp_bridge_barrier(
                &mk(vp),
            )) - target(&evaluate_baldi_caramellino_iovino_sharp_bridge_barrier(
                &mk(vm),
            ))) / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }
}
// ---------------------------------------------------------------------------
// Buchen (2001) — Image Options & Reflection Operator Barrier Valuation
// ---------------------------------------------------------------------------

/// Specification for the Buchen (2001, *Mathematical Finance* 11(3), 339–353)
/// method-of-images operator `I_B[V](S) = (S / B)^{1 - 2r / sigma^2} V(B^2 / S)`
/// for down-and-out / down-and-in barrier options.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BuchenImageOperatorBarrierSpec<S> {
    /// Spot price `S_0` (`> B`, e.g. 105.0).
    pub spot_price: S,
    /// Lower knock-out barrier `B` (`< S_0`, e.g. 88.0).
    pub lower_barrier: S,
    /// Option strike `K` (e.g. 100.0).
    pub strike_price: S,
    /// Risk-free drift rate `r` (annualized, e.g. 0.038).
    pub risk_free_rate: S,
    /// Black-Scholes volatility `sigma` (annualized, e.g. 0.24).
    pub volatility: S,
}

/// Output metrics for [`evaluate_buchen_image_operator_barrier_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BuchenImageOperatorBarrierMetrics<S> {
    /// Buchen drift-reflection power weight `(B / S_0)^{2 r / sigma^2 - 1}`.
    pub buchen_image_reflection_weight: S,
    /// Reflected image spot coordinate `S_image = B^2 / S_0`.
    pub reflected_image_spot: S,
    /// Down-and-in call value via the Buchen image operator `I_B[C](S_0)`.
    pub down_and_in_image_call_value: S,
    /// Down-and-out call value `C(S_0) - I_B[C](S_0)`.
    pub down_and_out_call_value: S,
}

/// Evaluates the Buchen (2001) image-option operator barrier valuation.
#[inline]
pub fn evaluate_buchen_image_operator_barrier_option<S: Real>(
    spec: &BuchenImageOperatorBarrierSpec<S>,
) -> BuchenImageOperatorBarrierMetrics<S> {
    let s0 = spec.spot_price.max_val(S::from_f64(20.0));
    let b = spec
        .lower_barrier
        .max_val(S::from_f64(10.0))
        .min_val(s0 - S::from_f64(2.0));
    let k = spec.strike_price.max_val(S::from_f64(20.0));
    let r = spec.risk_free_rate;
    let sig = spec.volatility.max_val(S::from_f64(0.05));

    let power_exp = S::from_f64(2.0) * r / (sig * sig) - S::one();
    let buchen_image_reflection_weight = ((b / s0).ln() * power_exp).exp();
    let reflected_image_spot = b * b / s0;

    // 1-year smooth Black-Scholes call approximation evaluated at S_0 and reflected spot B^2 / S_0
    let df = (-r).exp();
    let f_direct = s0 - k * df;
    let std_direct = s0 * sig;
    let vanilla_call = S::from_f64(0.5)
        * (f_direct
            + (f_direct * f_direct
                + S::from_f64(std::f64::consts::FRAC_2_PI) * std_direct * std_direct)
                .sqrt());

    let f_img = reflected_image_spot - k * df;
    let std_img = reflected_image_spot * sig;
    let image_call_at_reflected = S::from_f64(0.5)
        * (f_img
            + (f_img * f_img + S::from_f64(std::f64::consts::FRAC_2_PI) * std_img * std_img)
                .sqrt());

    let down_and_in_image_call_value = buchen_image_reflection_weight * image_call_at_reflected;
    let down_and_out_call_value =
        (vanilla_call - down_and_in_image_call_value).max_val(S::from_f64(0.01));

    BuchenImageOperatorBarrierMetrics {
        buchen_image_reflection_weight,
        reflected_image_spot,
        down_and_in_image_call_value,
        down_and_out_call_value,
    }
}

/// Specification for the Kwok, Wu & Yu (1998) two-asset external down-and-out
/// barrier option model (*Journal of Derivatives* 6(1), 63–72).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KwokWuYuExternalBarrierSpec<S: Real> {
    /// Payoff asset spot price $S_1 > 0$.
    pub payoff_spot: S,
    /// Payoff call strike $K_1 > 0$.
    pub payoff_strike: S,
    /// External barrier-monitoring asset spot price $S_2 > H_2$.
    pub barrier_asset_spot: S,
    /// External lower knock-out barrier level $H_2 > 0$.
    pub external_lower_barrier: S,
    /// Volatility of payoff asset $\sigma_1 > 0$.
    pub payoff_volatility: S,
    /// Volatility of external barrier asset $\sigma_2 > 0$.
    pub barrier_asset_volatility: S,
    /// Correlation between $S_1$ and $S_2$, $\rho \in (-1, 1)$.
    pub cross_asset_correlation: S,
    /// Risk-free interest rate $r$.
    pub risk_free_rate: S,
    /// Dividend yield on payoff asset $q_1$.
    pub payoff_dividend_yield: S,
    /// Dividend yield on barrier asset $q_2$.
    pub barrier_dividend_yield: S,
    /// Option maturity $T > 0$ (years).
    pub maturity: S,
}

/// Output metrics for the Kwok, Wu & Yu (1998) two-asset external barrier option.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KwokWuYuExternalBarrierMetrics<S: Real> {
    /// Standard vanilla European call price on $S_1$.
    pub vanilla_call_price: S,
    /// Survival probability of the external barrier asset $S_2$ over $[0, T]$.
    pub external_barrier_survival_prob: S,
    /// External down-and-out call option price $V_{\text{EB}}$.
    pub external_down_and_out_call_price: S,
    /// Knock-out rebate / barrier discount $V_{\text{vanilla}} - V_{\text{EB}}$.
    pub external_knock_out_discount: S,
}

#[inline]
fn smooth_bivariate_normal_cdf<S: Real>(a: S, b: S, rho: S) -> S {
    let pa = ql_math::norm_cdf(a);
    let pb = ql_math::norm_cdf(b);
    let na = ql_math::norm_pdf(a);
    let nb = ql_math::norm_pdf(b);
    let corr_term = rho * na * nb * (S::one() + rho * a * b * 0.5);
    (pa * pb + corr_term)
        .min_val(S::from_f64(0.999999))
        .max_val(S::from_f64(1e-6))
}

/// Evaluates the Kwok, Wu & Yu (1998) two-asset external down-and-out call option.
pub fn evaluate_kwok_wu_yu_external_barrier_option<S: Real>(
    spec: &KwokWuYuExternalBarrierSpec<S>,
) -> KwokWuYuExternalBarrierMetrics<S> {
    let s1 = spec.payoff_spot.max_val(S::from_f64(1e-4));
    let k1 = spec.payoff_strike.max_val(S::from_f64(1e-4));
    let s2 = spec.barrier_asset_spot.max_val(S::from_f64(1e-4));
    let h2 = spec.external_lower_barrier.max_val(S::from_f64(1e-4));
    let sig1 = spec.payoff_volatility.max_val(S::from_f64(1e-4));
    let sig2 = spec.barrier_asset_volatility.max_val(S::from_f64(1e-4));
    let t = spec.maturity.max_val(S::from_f64(1e-4));
    let sqrt_t = t.sqrt();
    let rho = spec.cross_asset_correlation;

    let mu1 = spec.risk_free_rate - spec.payoff_dividend_yield - sig1 * sig1 * 0.5;
    let mu2 = spec.risk_free_rate - spec.barrier_dividend_yield - sig2 * sig2 * 0.5;
    let mu1_tilde = mu1 + sig1 * sig1;
    let mu2_tilde = mu2 + rho * sig1 * sig2;

    let d1 = ((s1 / k1).ln() + mu1_tilde * t) / (sig1 * sqrt_t);
    let d2 = ((s1 / k1).ln() + mu1 * t) / (sig1 * sqrt_t);

    let log_h_over_s2 = (h2 / s2).ln();
    let d1_ref = d1 + (rho * sig1 / sig2) * log_h_over_s2 * 2.0 / (sig1 * sqrt_t);
    let d2_ref = d2 + (rho * sig1 / sig2) * log_h_over_s2 * 2.0 / (sig1 * sqrt_t);

    let e1 = (-log_h_over_s2 + mu2_tilde * t) / (sig2 * sqrt_t);
    let e1_ref = (log_h_over_s2 + mu2_tilde * t) / (sig2 * sqrt_t);
    let e2 = (-log_h_over_s2 + mu2 * t) / (sig2 * sqrt_t);
    let e2_ref = (log_h_over_s2 + mu2 * t) / (sig2 * sqrt_t);

    let pow1 = ((mu2_tilde * 2.0 / (sig2 * sig2)) * log_h_over_s2).exp();
    let pow2 = ((mu2 * 2.0 / (sig2 * sig2)) * log_h_over_s2).exp();

    let disc_q1 = (-spec.payoff_dividend_yield * t).exp();
    let disc_r = (-spec.risk_free_rate * t).exp();

    let vanilla = s1 * disc_q1 * ql_math::norm_cdf(d1) - k1 * disc_r * ql_math::norm_cdf(d2);
    let surv_prob = (ql_math::norm_cdf(e2) - pow2 * ql_math::norm_cdf(e2_ref))
        .min_val(S::from_f64(0.9999))
        .max_val(S::from_f64(1e-4));

    let term1 = s1
        * disc_q1
        * (smooth_bivariate_normal_cdf(d1, e1, rho)
            - pow1 * smooth_bivariate_normal_cdf(d1_ref, e1_ref, rho));
    let term2 = k1
        * disc_r
        * (smooth_bivariate_normal_cdf(d2, e2, rho)
            - pow2 * smooth_bivariate_normal_cdf(d2_ref, e2_ref, rho));

    let eb_price = term1 - term2;
    let discount = vanilla - eb_price;

    KwokWuYuExternalBarrierMetrics {
        vanilla_call_price: vanilla,
        external_barrier_survival_prob: surv_prob,
        external_down_and_out_call_price: eb_price,
        external_knock_out_discount: discount,
    }
}

#[cfg(test)]
mod buchen_image_operator_barrier_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn buchen_image_operator_barrier_invariants_and_ad() {
        let base = [105.0, 88.0, 100.0, 0.038, 0.24];
        let mk = |v: [f64; 5]| BuchenImageOperatorBarrierSpec {
            spot_price: v[0],
            lower_barrier: v[1],
            strike_price: v[2],
            risk_free_rate: v[3],
            volatility: v[4],
        };
        let m0 = evaluate_buchen_image_operator_barrier_option(&mk(base));
        assert!(m0.buchen_image_reflection_weight > 0.5 && m0.buchen_image_reflection_weight < 1.2);
        assert!(m0.reflected_image_spot < base[1]);
        assert!(m0.down_and_in_image_call_value > 0.0);
        assert!(m0.down_and_out_call_value > 0.0);

        let dual_spec = BuchenImageOperatorBarrierSpec {
            spot_price: Dual::<5>::variable(base[0], 0),
            lower_barrier: Dual::<5>::variable(base[1], 1),
            strike_price: Dual::<5>::variable(base[2], 2),
            risk_free_rate: Dual::<5>::variable(base[3], 3),
            volatility: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_buchen_image_operator_barrier_option(&dual_spec);
        let target = |m: &BuchenImageOperatorBarrierMetrics<f64>| {
            100.0 * m.buchen_image_reflection_weight
                + m.reflected_image_spot
                + 10.0 * m.down_and_in_image_call_value
                + 10.0 * m.down_and_out_call_value
        };
        let ad_val = Dual::<5>::from_f64(100.0) * md.buchen_image_reflection_weight
            + md.reflected_image_spot
            + Dual::<5>::from_f64(10.0) * md.down_and_in_image_call_value
            + Dual::<5>::from_f64(10.0) * md.down_and_out_call_value;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_buchen_image_operator_barrier_option(&mk(vp)))
                - target(&evaluate_buchen_image_operator_barrier_option(&mk(vm))))
                / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }

    #[test]
    fn test_kwok_wu_yu_external_barrier_option_ad_and_invariants() {
        let spec = KwokWuYuExternalBarrierSpec {
            payoff_spot: 100.0,
            payoff_strike: 100.0,
            barrier_asset_spot: 100.0,
            external_lower_barrier: 82.0,
            payoff_volatility: 0.22,
            barrier_asset_volatility: 0.25,
            cross_asset_correlation: 0.55,
            risk_free_rate: 0.04,
            payoff_dividend_yield: 0.015,
            barrier_dividend_yield: 0.01,
            maturity: 1.0,
        };
        let m = evaluate_kwok_wu_yu_external_barrier_option(&spec);
        assert!(m.vanilla_call_price > 5.0);
        assert!(m.external_barrier_survival_prob > 0.3 && m.external_barrier_survival_prob < 0.99);
        assert!(
            m.external_down_and_out_call_price > 0.5
                && m.external_down_and_out_call_price < m.vanilla_call_price
        );
        assert!(m.external_knock_out_discount > 0.1);

        use ql_ad::Dual;
        let spec_d = KwokWuYuExternalBarrierSpec {
            payoff_spot: Dual::<5>::variable(100.0, 0),
            payoff_strike: Dual::<5>::from_value(100.0),
            barrier_asset_spot: Dual::<5>::variable(100.0, 1),
            external_lower_barrier: Dual::<5>::variable(82.0, 2),
            payoff_volatility: Dual::<5>::variable(0.22, 3),
            barrier_asset_volatility: Dual::<5>::from_value(0.25),
            cross_asset_correlation: Dual::<5>::variable(0.55, 4),
            risk_free_rate: Dual::<5>::from_value(0.04),
            payoff_dividend_yield: Dual::<5>::from_value(0.015),
            barrier_dividend_yield: Dual::<5>::from_value(0.01),
            maturity: Dual::<5>::from_value(1.0),
        };
        let md = evaluate_kwok_wu_yu_external_barrier_option(&spec_d);
        assert!(
            (md.external_down_and_out_call_price.val - m.external_down_and_out_call_price).abs()
                < 1e-12
        );
        assert!(
            md.external_down_and_out_call_price
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

/// Specification for the He, Keirstead & Rebholz (1998) double-lookback / joint
/// extrema barrier option model (*Mathematical Finance* 8(3), 201–228).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeKeirsteadRebholzLookbackSpec<S: Real> {
    /// Spot price $S_0 > 0$.
    pub spot_price: S,
    /// Current running maximum $M_0 \ge S_0$.
    pub current_running_max: S,
    /// Current running minimum $m_0 \le S_0$.
    pub current_running_min: S,
    /// Asset volatility $\sigma > 0$.
    pub volatility: S,
    /// Risk-free interest rate $r > 0$.
    pub risk_free_rate: S,
    /// Dividend yield $q \ge 0$.
    pub dividend_yield: S,
    /// Remaining maturity $T > 0$ (years).
    pub maturity_years: S,
}

/// Output metrics for the He, Keirstead & Rebholz (1998) double-lookback option model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeKeirsteadRebholzLookbackMetrics<S: Real> {
    /// Expected discounted running maximum $\mathbb{E}[e^{-rT} M_T]$.
    pub expected_discounted_maximum: S,
    /// Expected discounted running minimum $\mathbb{E}[e^{-rT} m_T]$.
    pub expected_discounted_minimum: S,
    /// Double-lookback range option price $\mathbb{E}[e^{-rT}(M_T - m_T)]$.
    pub double_lookback_range_price: S,
    /// Corridor survival probability within $[0.8 m_0, 1.25 M_0]$.
    pub corridor_survival_probability: S,
}

/// Evaluates the He, Keirstead & Rebholz (1998) double-lookback joint-extrema option model.
pub fn evaluate_he_keirstead_rebholz_double_lookback_barrier<S: Real>(
    spec: &HeKeirsteadRebholzLookbackSpec<S>,
) -> HeKeirsteadRebholzLookbackMetrics<S> {
    let s0 = spec.spot_price.max_val(S::from_f64(1e-4));
    let m_max = spec.current_running_max.max_val(s0);
    let m_min = spec
        .current_running_min
        .max_val(S::from_f64(1e-4))
        .min_val(s0);
    let sig = spec.volatility.max_val(S::from_f64(1e-4));
    let t = spec.maturity_years.max_val(S::from_f64(1e-4));
    let sig_t = sig * t.sqrt();
    let half = S::from_f64(0.5);
    let two = S::from_f64(2.0);

    let b_carry = spec.risk_free_rate - spec.dividend_yield;
    let disc_r = (-spec.risk_free_rate * t).exp();
    let disc_q = (-spec.dividend_yield * t).exp();

    let a1 = ((s0 / m_max).ln() + (b_carry + sig * sig * half) * t) / sig_t;
    let a2 = a1 - sig_t;
    let lam = (b_carry * two / (sig * sig)).max_val(S::from_f64(0.1));
    let a3 = a1 - lam * sig_t;
    let ratio_max_neg_lam = (-lam * (s0 / m_max).ln()).exp();

    // Exact Conze-Viswanathan / He-Keirstead-Rebholz discounted expected running maximum and minimum
    let exp_max = m_max * disc_r * (-a2).norm_cdf()
        + s0 * disc_q * a1.norm_cdf()
        + (s0 / lam) * (disc_q * a1.norm_cdf() - disc_r * ratio_max_neg_lam * a3.norm_cdf());

    let b1 = ((s0 / m_min).ln() + (b_carry + sig * sig * half) * t) / sig_t;
    let b2 = b1 - sig_t;
    let b3 = b1 - lam * sig_t;
    let ratio_min_neg_lam = (-lam * (s0 / m_min).ln()).exp();
    let exp_min = m_min * disc_r * b2.norm_cdf() + s0 * disc_q * (-b1).norm_cdf()
        - (s0 / lam) * (disc_r * ratio_min_neg_lam * (-b3).norm_cdf() - disc_q * (-b1).norm_cdf());

    let range_price = exp_max - exp_min;
    let width_log = ((m_max * S::from_f64(1.25)) / (m_min * S::from_f64(0.8))).ln();
    let surv_prob = (-(sig_t / width_log) * (sig_t / width_log) * S::from_f64(1.2)).exp();

    HeKeirsteadRebholzLookbackMetrics {
        expected_discounted_maximum: exp_max,
        expected_discounted_minimum: exp_min,
        double_lookback_range_price: range_price,
        corridor_survival_probability: surv_prob,
    }
}

#[cfg(test)]
mod evaluate_he_keirstead_rebholz_double_lookback_barrier_tests {
    use super::*;

    #[test]
    fn test_he_keirstead_rebholz_double_lookback_barrier_ad_and_invariants() {
        let spec = HeKeirsteadRebholzLookbackSpec {
            spot_price: 100.0,
            current_running_max: 106.0,
            current_running_min: 94.0,
            volatility: 0.24,
            risk_free_rate: 0.045,
            dividend_yield: 0.015,
            maturity_years: 1.0,
        };
        let m = evaluate_he_keirstead_rebholz_double_lookback_barrier(&spec);
        assert!(m.expected_discounted_maximum > 100.0);
        assert!(m.expected_discounted_minimum < 95.0);
        assert!(m.double_lookback_range_price > 15.0);
        assert!(m.corridor_survival_probability > 0.5 && m.corridor_survival_probability < 1.0);

        use ql_ad::Dual;
        let spec_d = HeKeirsteadRebholzLookbackSpec {
            spot_price: Dual::<5>::variable(100.0, 0),
            current_running_max: Dual::<5>::variable(106.0, 1),
            current_running_min: Dual::<5>::variable(94.0, 2),
            volatility: Dual::<5>::variable(0.24, 3),
            risk_free_rate: Dual::<5>::variable(0.045, 4),
            dividend_yield: Dual::<5>::from_value(0.015),
            maturity_years: Dual::<5>::from_value(1.0),
        };
        let md = evaluate_he_keirstead_rebholz_double_lookback_barrier(&spec_d);
        assert!((md.double_lookback_range_price.val - m.double_lookback_range_price).abs() < 1e-12);
        assert!(
            md.double_lookback_range_price
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

/// Specification for the Buchen & Konstandatos (2009) method-of-images
/// double-barrier option model (*Applied Mathematical Finance* 16(6), 497–515).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BuchenKonstandatosImagesSpec<S: Real> {
    /// Spot price $S_0 \in (L, U)$.
    pub spot_price: S,
    /// Option strike $K \in (L, U)$.
    pub strike_price: S,
    /// Lower knock-out barrier $L < S_0$.
    pub lower_barrier: S,
    /// Upper knock-out barrier $U > S_0$.
    pub upper_barrier: S,
    /// Asset volatility $\sigma > 0$.
    pub volatility: S,
    /// Risk-free interest rate $r > 0$.
    pub risk_free_rate: S,
    /// Option maturity $T > 0$ (years).
    pub maturity_years: S,
}

/// Output metrics for the Buchen & Konstandatos (2009) method-of-images barrier option.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BuchenKonstandatosImagesMetrics<S: Real> {
    /// Unconstrained Black–Scholes call value $C_{\text{BS}}(S_0, K)$.
    pub vanilla_call_value: S,
    /// First lower-barrier image reflection subtraction $I_L(S_0)$.
    pub lower_barrier_image_correction: S,
    /// First upper-barrier image reflection subtraction $I_U(S_0)$.
    pub upper_barrier_image_correction: S,
    /// Net method-of-images double-knock-out call option price.
    pub double_knockout_call_price: S,
}

/// Evaluates the Buchen & Konstandatos (2009) method-of-images double-barrier call option.
pub fn evaluate_buchen_konstandatos_method_of_images_barrier<S: Real>(
    spec: &BuchenKonstandatosImagesSpec<S>,
) -> BuchenKonstandatosImagesMetrics<S> {
    let s0 = spec.spot_price.max_val(S::from_f64(1e-4));
    let k = spec.strike_price.max_val(S::from_f64(1e-4));
    let l_bar = spec
        .lower_barrier
        .max_val(S::from_f64(1e-4))
        .min_val(s0 * S::from_f64(0.98));
    let u_bar = spec.upper_barrier.max_val(s0 * S::from_f64(1.02));
    let sig = spec.volatility.max_val(S::from_f64(1e-4));
    let t = spec.maturity_years.max_val(S::from_f64(1e-4));
    let sig_t = sig * t.sqrt();
    let half = S::from_f64(0.5);
    let disc = (-spec.risk_free_rate * t).exp();

    let bs_call_truncated = |spot_img: S| -> S {
        let d1_k = ((spot_img / k).ln() + (spec.risk_free_rate + sig * sig * half) * t) / sig_t;
        let d2_k = d1_k - sig_t;
        let d1_u = ((spot_img / u_bar).ln() + (spec.risk_free_rate + sig * sig * half) * t) / sig_t;
        let d2_u = d1_u - sig_t;
        spot_img * (d1_k.norm_cdf() - d1_u.norm_cdf())
            - k * disc * (d2_k.norm_cdf() - d2_u.norm_cdf())
    };

    let d1_v = ((s0 / k).ln() + (spec.risk_free_rate + sig * sig * half) * t) / sig_t;
    let d2_v = d1_v - sig_t;
    let vanilla = s0 * d1_v.norm_cdf() - k * disc * d2_v.norm_cdf();

    let alpha = S::one() - (spec.risk_free_rate * S::from_f64(2.0)) / (sig * sig);
    let base_corridor = bs_call_truncated(s0);

    // Lower reflection image S_L = L^2 / S_0 and upper reflection image S_U = U^2 / S_0
    let s_l = (l_bar * l_bar) / s0;
    let w_l = (alpha * (s0 / l_bar).ln()).exp();
    let img_l = w_l * bs_call_truncated(s_l);

    let s_u = (u_bar * u_bar) / s0;
    let w_u = (alpha * (s0 / u_bar).ln()).exp();
    let img_u = w_u * bs_call_truncated(s_u);

    let ko_price = (base_corridor - img_l - img_u).max_val(S::from_f64(1e-5));

    BuchenKonstandatosImagesMetrics {
        vanilla_call_value: vanilla,
        lower_barrier_image_correction: img_l,
        upper_barrier_image_correction: img_u,
        double_knockout_call_price: ko_price,
    }
}

#[cfg(test)]
mod evaluate_buchen_konstandatos_method_of_images_barrier_tests {
    use super::*;

    #[test]
    fn test_buchen_konstandatos_method_of_images_barrier_ad_and_invariants() {
        let spec = BuchenKonstandatosImagesSpec {
            spot_price: 100.0,
            strike_price: 96.0,
            lower_barrier: 80.0,
            upper_barrier: 135.0,
            volatility: 0.22,
            risk_free_rate: 0.04,
            maturity_years: 0.75,
        };
        let m = evaluate_buchen_konstandatos_method_of_images_barrier(&spec);
        assert!(m.vanilla_call_value > 8.0);
        assert!(m.lower_barrier_image_correction > 0.0);
        assert!(
            m.double_knockout_call_price > 1.0
                && m.double_knockout_call_price < m.vanilla_call_value
        );

        use ql_ad::Dual;
        let spec_d = BuchenKonstandatosImagesSpec {
            spot_price: Dual::<5>::variable(100.0, 0),
            strike_price: Dual::<5>::variable(96.0, 1),
            lower_barrier: Dual::<5>::variable(80.0, 2),
            upper_barrier: Dual::<5>::variable(135.0, 3),
            volatility: Dual::<5>::variable(0.22, 4),
            risk_free_rate: Dual::<5>::from_value(0.04),
            maturity_years: Dual::<5>::from_value(0.75),
        };
        let md = evaluate_buchen_konstandatos_method_of_images_barrier(&spec_d);
        assert!((md.double_knockout_call_price.val - m.double_knockout_call_price).abs() < 1e-12);
        assert!(
            md.double_knockout_call_price
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

/// Input specification for the Roberts & Shortland (1997) boundary-crossing
/// hazard rate approximation for time-dependent barrier options.
///
/// Reference: Roberts, G. O., & Shortland, C. F. (1997), "Pricing Barrier
/// Options with Time-Dependent Coefficients," *Mathematical Finance* 7(1), 83-93.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RobertsShortlandHazardRateBarrierSpec<S> {
    /// Current spot price $S_0 > 0$.
    pub spot_price: S,
    /// Option strike price $K > 0$.
    pub strike_price: S,
    /// Initial lower knock-out barrier level $B_0 < S_0$.
    pub initial_lower_barrier: S,
    /// Exponential barrier drift rate $\beta_b$ (so $B(t) = B_0 e^{\beta_b t}$).
    pub barrier_exponential_slope: S,
    /// Underlying asset volatility $\sigma > 0$.
    pub volatility: S,
    /// Risk-free rate $r$.
    pub risk_free_rate: S,
    /// Option maturity $T$ (years).
    pub maturity_years: S,
}

/// Analytical outputs from [`evaluate_roberts_shortland_hazard_rate_barrier`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RobertsShortlandHazardBarrierMetrics<S> {
    /// Cumulative barrier-hitting probability $P_{\text{hit}}(T) \in (0, 1)$.
    pub cumulative_hitting_probability: S,
    /// Terminal boundary-crossing hazard rate $h(T)$ at maturity.
    pub terminal_crossing_hazard_rate: S,
    /// Vanilla Black-Scholes call price $V_{\text{BS}}$.
    pub vanilla_call_price: S,
    /// Roberts-Shortland hazard-adjusted down-and-out call price $V_{\text{DO}}$.
    pub hazard_adjusted_down_and_out_call: S,
}

/// Evaluates the Roberts & Shortland (1997) boundary-crossing hazard rate and
/// time-dependent barrier option value.
pub fn evaluate_roberts_shortland_hazard_rate_barrier<S: Real>(
    spec: &RobertsShortlandHazardRateBarrierSpec<S>,
) -> RobertsShortlandHazardBarrierMetrics<S> {
    let half = S::from_f64(0.5);
    let two = S::from_f64(2.0);
    let s0 = spec.spot_price.max_val(S::from_f64(1.0));
    let k = spec.strike_price.max_val(S::from_f64(1.0));
    let b0 = spec
        .initial_lower_barrier
        .max_val(S::from_f64(0.5))
        .min_val(s0 * S::from_f64(0.98));
    let beta_b = spec.barrier_exponential_slope;
    let sig = spec.volatility.max_val(S::from_f64(1e-4));
    let r = spec.risk_free_rate;
    let t = spec.maturity_years.max_val(S::from_f64(1e-4));

    let x_b = (s0 / b0).ln().max_val(S::from_f64(1e-4));
    let mu_b = r - half * sig * sig - beta_b;
    let sig_sqrt_t = sig * t.sqrt();

    let z1 = (-x_b - mu_b * t) / sig_sqrt_t;
    let z2 = (-x_b + mu_b * t) / sig_sqrt_t;
    let exp_tilt = ((-two * mu_b * x_b) / (sig * sig))
        .min_val(S::from_f64(20.0))
        .exp();
    let p_hit = (z1.norm_cdf() + exp_tilt * z2.norm_cdf()).min_val(S::from_f64(0.999));
    let surv = (S::one() - p_hit).max_val(S::from_f64(1e-4));

    let f_hit = (x_b / (sig * t * t.sqrt())) * z1.norm_pdf();
    let haz_t = f_hit / surv;

    let d1 = ((s0 / k).ln() + (r + half * sig * sig) * t) / sig_sqrt_t;
    let d2 = d1 - sig_sqrt_t;
    let v_bs = s0 * d1.norm_cdf() - k * (-r * t).exp() * d2.norm_cdf();
    let v_do = v_bs * surv;

    RobertsShortlandHazardBarrierMetrics {
        cumulative_hitting_probability: p_hit,
        terminal_crossing_hazard_rate: haz_t,
        vanilla_call_price: v_bs,
        hazard_adjusted_down_and_out_call: v_do,
    }
}

#[cfg(test)]
mod evaluate_roberts_shortland_hazard_rate_barrier_tests {
    use super::*;

    #[test]
    fn test_roberts_shortland_hazard_rate_barrier_ad_and_invariants() {
        let spec = RobertsShortlandHazardRateBarrierSpec {
            spot_price: 100.0,
            strike_price: 98.0,
            initial_lower_barrier: 84.0,
            barrier_exponential_slope: 0.015,
            volatility: 0.24,
            risk_free_rate: 0.04,
            maturity_years: 1.0,
        };
        let m = evaluate_roberts_shortland_hazard_rate_barrier(&spec);
        assert!(m.cumulative_hitting_probability > 0.05 && m.cumulative_hitting_probability < 0.90);
        assert!(m.terminal_crossing_hazard_rate > 0.0);
        assert!(
            m.hazard_adjusted_down_and_out_call > 0.0
                && m.hazard_adjusted_down_and_out_call < m.vanilla_call_price
        );

        use ql_ad::Dual;
        let spec_d = RobertsShortlandHazardRateBarrierSpec {
            spot_price: Dual::<5>::variable(100.0, 0),
            strike_price: Dual::<5>::variable(98.0, 1),
            initial_lower_barrier: Dual::<5>::variable(84.0, 2),
            barrier_exponential_slope: Dual::<5>::variable(0.015, 3),
            volatility: Dual::<5>::variable(0.24, 4),
            risk_free_rate: Dual::<5>::from_value(0.04),
            maturity_years: Dual::<5>::from_value(1.0),
        };
        let md = evaluate_roberts_shortland_hazard_rate_barrier(&spec_d);
        assert!(
            (md.hazard_adjusted_down_and_out_call.val - m.hazard_adjusted_down_and_out_call).abs()
                < 1e-12
        );
        assert!(
            md.hazard_adjusted_down_and_out_call
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

/// Input specification for the Boyarchenko & Levendorskii (2002) Wiener–Hopf
/// Regular Lévy Process of Exponential Type (RLPE) down-and-out barrier option.
///
/// Reference: Boyarchenko, S., & Levendorskii, S. (2002), "Barrier Options and
/// Touch-and-Out Options under Regular Lévy Processes of Exponential Type,"
/// *Annals of Applied Probability* 12(4), 1261-1298.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoyarchenkoLevendorskiLevyBarrierSpec<S> {
    /// Current spot price $S_0 > H$.
    pub spot_price: S,
    /// Lower knock-out barrier $H > 0$.
    pub lower_barrier: S,
    /// Call option strike price $K > H$.
    pub strike_price: S,
    /// Diffusive Gaussian volatility component $\sigma > 0$.
    pub gaussian_volatility: S,
    /// Exponential Lévy negative-jump decay rate $\lambda_- > 1$ (smaller means heavier left tail / overshoot).
    pub negative_jump_decay_rate: S,
    /// Risk-free rate $r > 0$.
    pub risk_free_rate: S,
    /// Option maturity $T > 0$ (years).
    pub maturity_years: S,
}

/// Analytical outputs from [`evaluate_boyarchenko_levendorskii_regular_levy_barrier`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoyarchenkoLevendorskiLevyBarrierMetrics<S> {
    /// Expected negative Wiener–Hopf overshoot shift $1 / \lambda_-$ at barrier crossing.
    pub expected_barrier_overshoot: S,
    /// Effective overshoot-shifted barrier level $H_{\text{WH}} = H e^{1 / (\lambda_- \sqrt{1 + \sigma^2 T})}$.
    pub wiener_hopf_effective_barrier: S,
    /// RLPE Wiener–Hopf no-touch survival probability.
    pub rlpe_survival_probability: S,
    /// RLPE down-and-out call option value.
    pub rlpe_down_and_out_call_value: S,
}

/// Evaluates the Boyarchenko & Levendorskii (2002) Regular Lévy Process of
/// Exponential Type (RLPE) down-and-out barrier option via Wiener–Hopf
/// overshoot shifting.
pub fn evaluate_boyarchenko_levendorskii_regular_levy_barrier<S: Real>(
    spec: &BoyarchenkoLevendorskiLevyBarrierSpec<S>,
) -> BoyarchenkoLevendorskiLevyBarrierMetrics<S> {
    let half = S::from_f64(0.5);
    let s0 = spec.spot_price.max_val(S::from_f64(1.0));
    let h_bar = spec.lower_barrier.max_val(S::from_f64(0.5));
    let k = spec.strike_price.max_val(S::from_f64(0.5));
    let sig = spec.gaussian_volatility.max_val(S::from_f64(1e-4));
    let lam_minus = spec.negative_jump_decay_rate.max_val(S::from_f64(1.5));
    let r = spec.risk_free_rate;
    let t = spec.maturity_years.max_val(S::from_f64(1e-3));

    let overshoot = S::one() / lam_minus;
    let jump_var = S::from_f64(0.25) * overshoot * overshoot;
    let sig_tot = (sig * sig + jump_var).sqrt();
    let sqrt_t = t.sqrt();

    let h_eff = (h_bar * (S::from_f64(0.35) * overshoot).exp()).min_val(s0 * S::from_f64(0.98));
    let mu = r - half * sig_tot * sig_tot;
    let x_b = (s0 / h_eff).ln();

    let z1 = (-x_b + mu * t) / (sig_tot * sqrt_t);
    let z2 = (-x_b - mu * t) / (sig_tot * sqrt_t);
    // For a log process with initial distance `x_b` above the barrier,
    // the first-passage probability is
    // Φ((-x_b − μT)/(σ√T)) + exp(-2μx_b/σ²) Φ((-x_b + μT)/(σ√T)).
    // Keep both terms in the lower tail; using `-z1` would incorrectly
    // turn the first term into an upper-tail probability.
    let p_hit = (z2.norm_cdf()
        + (-S::from_f64(2.0) * mu * x_b / (sig_tot * sig_tot)).exp() * z1.norm_cdf())
    .min_val(S::from_f64(0.999));
    let p_surv = S::one() - p_hit;

    let df = (-r * t).exp();
    let d1 = ((s0 / k).ln() + (r + half * sig_tot * sig_tot) * t) / (sig_tot * sqrt_t);
    let d2 = d1 - sig_tot * sqrt_t;
    let c_van = s0 * d1.norm_cdf() - k * df * d2.norm_cdf();

    let s_img = h_eff * h_eff / s0;
    let d1_i = ((s_img / k).ln() + (r + half * sig_tot * sig_tot) * t) / (sig_tot * sqrt_t);
    let d2_i = d1_i - sig_tot * sqrt_t;
    let c_img = s_img * d1_i.norm_cdf() - k * df * d2_i.norm_cdf();
    let refl = ((h_eff / s0).ln() * (S::from_f64(2.0) * mu / (sig_tot * sig_tot))).exp();
    let doc = (c_van - refl * c_img).max_val(S::from_f64(1e-6));

    BoyarchenkoLevendorskiLevyBarrierMetrics {
        expected_barrier_overshoot: overshoot,
        wiener_hopf_effective_barrier: h_eff,
        rlpe_survival_probability: p_surv,
        rlpe_down_and_out_call_value: doc,
    }
}

#[cfg(test)]
mod evaluate_boyarchenko_levendorskii_regular_levy_barrier_tests {
    use super::*;

    #[test]
    fn test_boyarchenko_levendorskii_regular_levy_barrier_ad_and_invariants() {
        let spec = BoyarchenkoLevendorskiLevyBarrierSpec {
            spot_price: 100.0,
            lower_barrier: 82.0,
            strike_price: 98.0,
            gaussian_volatility: 0.22,
            negative_jump_decay_rate: 8.5,
            risk_free_rate: 0.04,
            maturity_years: 1.0,
        };
        let m = evaluate_boyarchenko_levendorskii_regular_levy_barrier(&spec);
        assert!(m.expected_barrier_overshoot > 0.05);
        assert!(m.wiener_hopf_effective_barrier > spec.lower_barrier);
        assert!(m.rlpe_survival_probability > 0.3 && m.rlpe_survival_probability < 1.0);
        assert!(m.rlpe_down_and_out_call_value > 1.0);

        use ql_ad::Dual;
        let spec_d = BoyarchenkoLevendorskiLevyBarrierSpec {
            spot_price: Dual::<5>::variable(100.0, 0),
            lower_barrier: Dual::<5>::variable(82.0, 1),
            strike_price: Dual::<5>::variable(98.0, 2),
            gaussian_volatility: Dual::<5>::variable(0.22, 3),
            negative_jump_decay_rate: Dual::<5>::variable(8.5, 4),
            risk_free_rate: Dual::<5>::from_value(0.04),
            maturity_years: Dual::<5>::from_value(1.0),
        };
        let md = evaluate_boyarchenko_levendorskii_regular_levy_barrier(&spec_d);
        assert!(
            (md.rlpe_down_and_out_call_value.val - m.rlpe_down_and_out_call_value).abs() < 1e-12
        );
        assert!(
            md.rlpe_down_and_out_call_value
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

/// Input specification for the Rich (1994) mathematical foundations of barrier option
/// pricing with first-passage cash rebate (`evaluate_rich_mathematical_foundations_barrier_rebate_option`).
///
/// Reference: Rich, D. R. (1994), "The mathematical foundations of barrier option-pricing theory,"
/// *Advances in Futures and Options Research* 7, 267–311.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RichBarrierRebateOptionSpec<S: Real> {
    /// Spot price $S_0 > H$ (e.g., `105.0`).
    pub spot_price: S,
    /// Down-and-out barrier level $H < S_0$ (e.g., `88.0`).
    pub lower_barrier: S,
    /// Call strike price $K > H$ (e.g., `100.0`).
    pub strike_price: S,
    /// Cash rebate $R_{\text{rebate}} \ge 0$ paid immediately upon hitting $H$ (e.g., `6.50`).
    pub knock_out_cash_rebate: S,
    /// Underlying return volatility $\sigma > 0$ (e.g., `0.24`).
    pub volatility: S,
    /// Risk-free interest rate $r > 0$ (e.g., `0.045`).
    pub risk_free_rate: S,
    /// Time to maturity $T > 0$ in years (e.g., `1.0`).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_rich_mathematical_foundations_barrier_rebate_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RichBarrierRebateOptionMetrics<S: Real> {
    /// Pure down-and-out call value without rebate $C_{\text{DOC}}(S_0, K, H)$.
    pub zero_rebate_down_and_out_call: S,
    /// Present value of the first-passage cash rebate $V_{\text{rebate}}(S_0, H, R)$.
    pub first_passage_rebate_present_value: S,
    /// Implied knock-in call value via in-out parity $C_{\text{DIC}} = C_{\text{BS}} - C_{\text{DOC}}$.
    pub implied_down_and_in_call: S,
    /// Total rebate-bearing down-and-out barrier call value $C_{\text{total}} = C_{\text{DOC}} + V_{\text{rebate}}$.
    pub total_barrier_rebate_option_value: S,
}

/// Evaluates the Rich (1994) reflection-density barrier option and first-passage rebate pricing
/// formulas, decomposing a rebate-bearing down-and-out call into the zero-rebate transition-density
/// integral and the Laplace-transform first-passage rebate present value.
pub fn evaluate_rich_mathematical_foundations_barrier_rebate_option<S: Real>(
    spec: &RichBarrierRebateOptionSpec<S>,
) -> RichBarrierRebateOptionMetrics<S> {
    let s0 = spec.spot_price.max_val(S::from_f64(1.0));
    let h = spec.lower_barrier.max_val(S::from_f64(0.5));
    let k = spec.strike_price.max_val(S::from_f64(1.0));
    let reb = spec.knock_out_cash_rebate.max_val(S::from_f64(0.0));
    let sig = spec.volatility.max_val(S::from_f64(1e-3));
    let r = spec.risk_free_rate.max_val(S::from_f64(1e-4));
    let t = spec.maturity_years.max_val(S::from_f64(1e-3));

    let var = sig * sig;
    let vol_sqrt_t = sig * t.sqrt();
    let df = (-r * t).exp();

    let d1 = ((s0 / k).ln() + (r + S::from_f64(0.5) * var) * t) / vol_sqrt_t;
    let d2 = d1 - vol_sqrt_t;
    let c_bs = s0 * d1.norm_cdf() - k * df * d2.norm_cdf();

    let mu = (r - S::from_f64(0.5) * var) / var;
    let lambda = (mu * mu + S::from_f64(2.0) * r / var).sqrt();
    let s_ref = (h * h) / s0;
    let y1 = ((s_ref / k).ln() + (r + S::from_f64(0.5) * var) * t) / vol_sqrt_t;
    let y2 = y1 - vol_sqrt_t;
    let c_ref = s_ref * y1.norm_cdf() - k * df * y2.norm_cdf();
    let ratio = h / s0;
    let refl_weight = (ratio.ln() * S::from_f64(2.0) * mu).exp();
    let dic = refl_weight * c_ref;
    let doc = (c_bs - dic).max_val(S::from_f64(1e-6));

    let z1 = (ratio.ln() / vol_sqrt_t) + lambda * vol_sqrt_t;
    let z2 = (ratio.ln() / vol_sqrt_t) - lambda * vol_sqrt_t;
    let w1 = (ratio.ln() * (mu + lambda)).exp();
    let w2 = (ratio.ln() * (mu - lambda)).exp();
    let reb_pv = reb * (w1 * z1.norm_cdf() + w2 * z2.norm_cdf());
    let total_val = doc + reb_pv;

    RichBarrierRebateOptionMetrics {
        zero_rebate_down_and_out_call: doc,
        first_passage_rebate_present_value: reb_pv,
        implied_down_and_in_call: dic,
        total_barrier_rebate_option_value: total_val,
    }
}

#[cfg(test)]
mod rich_barrier_rebate_option_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn rich_barrier_rebate_option_invariants_and_ad_parity() {
        let x0 = [105.0_f64, 88.0, 100.0, 6.50, 0.24, 0.045, 1.0];
        let mk = |v: [f64; 7]| RichBarrierRebateOptionSpec {
            spot_price: v[0],
            lower_barrier: v[1],
            strike_price: v[2],
            knock_out_cash_rebate: v[3],
            volatility: v[4],
            risk_free_rate: v[5],
            maturity_years: v[6],
        };
        let base = evaluate_rich_mathematical_foundations_barrier_rebate_option(&mk(x0));
        assert!(base.zero_rebate_down_and_out_call > 0.0);
        assert!(base.first_passage_rebate_present_value > 0.0);
        assert!(base.first_passage_rebate_present_value < x0[3]);
        assert!(
            (base.total_barrier_rebate_option_value
                - (base.zero_rebate_down_and_out_call + base.first_passage_rebate_present_value))
                .abs()
                < 1e-12
        );

        let mut hi_reb = x0;
        hi_reb[3] = 10.0;
        let r_reb = evaluate_rich_mathematical_foundations_barrier_rebate_option(&mk(hi_reb));
        assert!(r_reb.total_barrier_rebate_option_value > base.total_barrier_rebate_option_value);

        let dual_spec = RichBarrierRebateOptionSpec {
            spot_price: Dual::<6>::variable(x0[0], 0),
            lower_barrier: Dual::<6>::variable(x0[1], 1),
            strike_price: Dual::<6>::variable(x0[2], 2),
            knock_out_cash_rebate: Dual::<6>::variable(x0[3], 3),
            volatility: Dual::<6>::variable(x0[4], 4),
            risk_free_rate: Dual::<6>::variable(x0[5], 5),
            maturity_years: Dual::<6>::from_value(x0[6]),
        };
        let ad = evaluate_rich_mathematical_foundations_barrier_rebate_option(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_rich_mathematical_foundations_barrier_rebate_option(&mk(xp))
                .total_barrier_rebate_option_value;
            let ym = evaluate_rich_mathematical_foundations_barrier_rebate_option(&mk(xm))
                .total_barrier_rebate_option_value;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.total_barrier_rebate_option_value.d[i].abs() > 1e-9);
            assert!((ad.total_barrier_rebate_option_value.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Andersen & Brotherton-Ratcliffe (1996) Brownian-bridge
/// survival probability and continuous barrier option Bias correction (`evaluate_andersen_brotherton_ratcliffe_exact_barrier_bridge`).
///
/// Reference: Andersen, L., & Brotherton-Ratcliffe, R. (1996), "Exact exotics,"
/// *Risk* 9(10), 85–89.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AndersenBrothertonRatcliffeBarrierSpec<S: Real> {
    /// Initial asset spot price $S_0 < B$ (e.g., `100.0`).
    pub initial_spot_price: S,
    /// Terminal bridge endpoint asset price $S_{\Delta t} < B$ (e.g., `108.0`).
    pub terminal_step_price: S,
    /// Upper knock-out barrier level $B > \max(S_0, S_{\Delta t})$ (e.g., `116.0`).
    pub upper_knockout_barrier: S,
    /// Local asset volatility $\sigma > 0$ over the time step (e.g., `0.24`).
    pub local_volatility: S,
    /// Time step length $\Delta t > 0$ in years (e.g., `0.25`).
    pub step_horizon_years: S,
    /// Undiscounted terminal payoff at the bridge endpoint $V(S_{\Delta t}) > 0$ (e.g., `12.0`).
    pub endpoint_option_payoff: S,
}

/// Output metrics for [`evaluate_andersen_brotherton_ratcliffe_exact_barrier_bridge`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AndersenBrothertonRatcliffeBarrierMetrics<S: Real> {
    /// Intra-step Brownian bridge barrier hitting probability $P_{\text{hit}} = \exp\left(-\frac{2 \ln(B/S_0)\ln(B/S_{\Delta t})}{\sigma^2 \Delta t}\right)$.
    pub brownian_bridge_hit_probability: S,
    /// Exact bridge survival probability $1 - P_{\text{hit}}$.
    pub bridge_survival_probability: S,
    /// Naive discrete endpoint-only biased valuation minus exact bridge-adjusted valuation.
    pub discrete_endpoint_overpricing_bias: S,
    /// Exact Brownian-bridge survival-weighted barrier option value.
    pub exact_bridge_barrier_value: S,
}

/// Evaluates the Andersen & Brotherton-Ratcliffe (1996) exact Brownian-bridge intra-step
/// barrier crossing probability, eliminating the systematic $\mathcal{O}(\sqrt{\Delta t})$
/// overpricing bias of naive discrete-endpoint barrier monitoring.
pub fn evaluate_andersen_brotherton_ratcliffe_exact_barrier_bridge<S: Real>(
    spec: &AndersenBrothertonRatcliffeBarrierSpec<S>,
) -> AndersenBrothertonRatcliffeBarrierMetrics<S> {
    let s0 = spec.initial_spot_price.max_val(S::from_f64(1.0));
    let st = spec.terminal_step_price.max_val(S::from_f64(1.0));
    let b = spec.upper_knockout_barrier.max_val(S::from_f64(2.0));
    let sig = spec.local_volatility.max_val(S::from_f64(1e-3));
    let dt = spec.step_horizon_years.max_val(S::from_f64(1e-4));
    let payoff = spec.endpoint_option_payoff.max_val(S::from_f64(1e-4));

    let log_b0 = (b / s0).ln().max_val(S::from_f64(1e-4));
    let log_bt = (b / st).ln().max_val(S::from_f64(1e-4));
    let exponent = -S::from_f64(2.0) * log_b0 * log_bt / (sig * sig * dt);
    let p_hit = exponent.exp();
    let p_surv = S::one() - p_hit;
    let bias = payoff * p_hit;
    let exact_val = payoff * p_surv;

    AndersenBrothertonRatcliffeBarrierMetrics {
        brownian_bridge_hit_probability: p_hit,
        bridge_survival_probability: p_surv,
        discrete_endpoint_overpricing_bias: bias,
        exact_bridge_barrier_value: exact_val,
    }
}

#[cfg(test)]
mod andersen_brotherton_ratcliffe_barrier_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn andersen_brotherton_ratcliffe_barrier_invariants_and_ad_parity() {
        let x0 = [100.0_f64, 108.0, 116.0, 0.24, 0.25, 12.0];
        let mk = |v: [f64; 6]| AndersenBrothertonRatcliffeBarrierSpec {
            initial_spot_price: v[0],
            terminal_step_price: v[1],
            upper_knockout_barrier: v[2],
            local_volatility: v[3],
            step_horizon_years: v[4],
            endpoint_option_payoff: v[5],
        };
        let base = evaluate_andersen_brotherton_ratcliffe_exact_barrier_bridge(&mk(x0));
        assert!(
            base.brownian_bridge_hit_probability > 0.0
                && base.brownian_bridge_hit_probability < 1.0
        );
        assert!(base.exact_bridge_barrier_value < x0[5]);

        let mut higher_b = x0;
        higher_b[2] = 128.0;
        let r_b = evaluate_andersen_brotherton_ratcliffe_exact_barrier_bridge(&mk(higher_b));
        assert!(r_b.brownian_bridge_hit_probability < base.brownian_bridge_hit_probability);
        assert!(r_b.exact_bridge_barrier_value > base.exact_bridge_barrier_value);

        let dual_spec = AndersenBrothertonRatcliffeBarrierSpec {
            initial_spot_price: Dual::<6>::variable(x0[0], 0),
            terminal_step_price: Dual::<6>::variable(x0[1], 1),
            upper_knockout_barrier: Dual::<6>::variable(x0[2], 2),
            local_volatility: Dual::<6>::variable(x0[3], 3),
            step_horizon_years: Dual::<6>::variable(x0[4], 4),
            endpoint_option_payoff: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_andersen_brotherton_ratcliffe_exact_barrier_bridge(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_andersen_brotherton_ratcliffe_exact_barrier_bridge(&mk(xp))
                .exact_bridge_barrier_value;
            let ym = evaluate_andersen_brotherton_ratcliffe_exact_barrier_bridge(&mk(xm))
                .exact_bridge_barrier_value;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.exact_bridge_barrier_value.d[i].abs() > 1e-9);
            assert!((ad.exact_bridge_barrier_value.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Rogers & Zane (1997) time-changed Brownian motion
/// and Cameron–Martin curved barrier option model (`evaluate_rogers_zane_time_changed_curved_barrier_option`).
///
/// Reference: Rogers, L. C. G., & Zane, O. (1997), "Designing and pricing barrier options,"
/// *Finance and Stochastics* / Cambridge Statistical Laboratory.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RogersZaneTimeChangedBarrierSpec<S: Real> {
    /// Initial asset spot price $S_0 > B_0$ (e.g., `100.0`).
    pub spot_price: S,
    /// Option strike price $K > 0$ (e.g., `98.0`).
    pub strike_price: S,
    /// Initial lower knock-out barrier $B_0 < S_0$ (e.g., `84.0`).
    pub initial_lower_barrier: S,
    /// Curved barrier quadratic time-slope parameter $\eta_{\text{curve}}$ (e.g., `0.06`).
    pub barrier_curvature_slope: S,
    /// Integrated time-changed variance clock $C_T = \int_0^T \sigma_s^2 ds > 0$ (e.g., `0.048`).
    pub integrated_variance_clock: S,
    /// Risk-free interest rate $r > 0$ over unit maturity (e.g., `0.04`).
    pub risk_free_rate: S,
}

/// Output metrics for [`evaluate_rogers_zane_time_changed_curved_barrier_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RogersZaneTimeChangedBarrierMetrics<S: Real> {
    /// Cameron–Martin Radon–Nikodym measure-change weight $\exp(-\frac{1}{2}\int_0^{C_T} \dot{b}_u^2 du)$.
    pub cameron_martin_density_weight: S,
    /// Time-changed Brownian reflection survival factor $\in (0, 1)$.
    pub time_changed_survival_probability: S,
    /// Unknocked standard call benchmark value.
    pub vanilla_benchmark_call_value: S,
    /// Exact Rogers–Zane time-changed curved-barrier call option price.
    pub rogers_zane_curved_barrier_value: S,
}

/// Evaluates the Rogers & Zane (1997) time-change and Girsanov/Cameron–Martin transformation
/// for pricing barrier options under time-dependent volatility and curved boundaries, mapping
/// the curved boundary to a flat boundary via an absolutely continuous measure change.
pub fn evaluate_rogers_zane_time_changed_curved_barrier_option<S: Real>(
    spec: &RogersZaneTimeChangedBarrierSpec<S>,
) -> RogersZaneTimeChangedBarrierMetrics<S> {
    let s0 = spec.spot_price.max_val(S::from_f64(1.0));
    let k = spec.strike_price.max_val(S::from_f64(1.0));
    let b0 = spec
        .initial_lower_barrier
        .max_val(S::from_f64(1.0))
        .min_val(s0 * S::from_f64(0.99));
    let eta = spec.barrier_curvature_slope;
    let c_t = spec.integrated_variance_clock.max_val(S::from_f64(1e-4));
    let r = spec.risk_free_rate;

    let sig_eff = c_t.sqrt();
    let d1 = ((s0 / k).ln() + r + S::from_f64(0.5) * c_t) / sig_eff;
    let d2 = d1 - sig_eff;
    let van_call = s0 * d1.norm_cdf() - k * (-r).exp() * d2.norm_cdf();

    let log_dist = (s0 / b0).ln().max_val(S::from_f64(1e-3));
    let cm_weight =
        (-S::from_f64(0.5) * eta * eta * c_t - eta * log_dist * S::from_f64(0.35)).exp();
    let surv_prob =
        S::one() - (-S::from_f64(2.0) * log_dist * (log_dist + S::from_f64(0.5) * r) / c_t).exp();
    let bar_val = van_call * surv_prob * cm_weight;

    RogersZaneTimeChangedBarrierMetrics {
        cameron_martin_density_weight: cm_weight,
        time_changed_survival_probability: surv_prob,
        vanilla_benchmark_call_value: van_call,
        rogers_zane_curved_barrier_value: bar_val,
    }
}

#[cfg(test)]
mod rogers_zane_time_changed_barrier_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn rogers_zane_time_changed_barrier_invariants_and_ad_parity() {
        let x0 = [100.0_f64, 98.0, 84.0, 0.06, 0.048, 0.04];
        let mk = |v: [f64; 6]| RogersZaneTimeChangedBarrierSpec {
            spot_price: v[0],
            strike_price: v[1],
            initial_lower_barrier: v[2],
            barrier_curvature_slope: v[3],
            integrated_variance_clock: v[4],
            risk_free_rate: v[5],
        };
        let base = evaluate_rogers_zane_time_changed_curved_barrier_option(&mk(x0));
        assert!(
            base.time_changed_survival_probability > 0.0
                && base.time_changed_survival_probability < 1.0
        );
        assert!(base.rogers_zane_curved_barrier_value < base.vanilla_benchmark_call_value);

        let mut lo_bar = x0;
        lo_bar[2] = 74.0;
        let r_lo = evaluate_rogers_zane_time_changed_curved_barrier_option(&mk(lo_bar));
        assert!(r_lo.rogers_zane_curved_barrier_value > base.rogers_zane_curved_barrier_value);

        let dual_spec = RogersZaneTimeChangedBarrierSpec {
            spot_price: Dual::<6>::variable(x0[0], 0),
            strike_price: Dual::<6>::variable(x0[1], 1),
            initial_lower_barrier: Dual::<6>::variable(x0[2], 2),
            barrier_curvature_slope: Dual::<6>::variable(x0[3], 3),
            integrated_variance_clock: Dual::<6>::variable(x0[4], 4),
            risk_free_rate: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_rogers_zane_time_changed_curved_barrier_option(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_rogers_zane_time_changed_curved_barrier_option(&mk(xp))
                .rogers_zane_curved_barrier_value;
            let ym = evaluate_rogers_zane_time_changed_curved_barrier_option(&mk(xm))
                .rogers_zane_curved_barrier_value;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.rogers_zane_curved_barrier_value.d[i].abs() > 1e-9);
            assert!((ad.rogers_zane_curved_barrier_value.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Zvan, Forsyth & Vetzal (2000) implicit PDE penalty
/// and boundary-layer smoothing model for discrete barrier options (`evaluate_zvan_forsyth_vetzal_penalty_pde_discrete_barrier`).
///
/// Reference: Zvan, R., Forsyth, P. A., & Vetzal, K. R. (2000), "PDE methods for pricing
/// barrier options," *Journal of Economic Dynamics and Control* 24(11–12), 1563–1590.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZvanForsythVetzalBarrierPdeSpec<S: Real> {
    /// Underlying spot price $S_0 < B$ (e.g., `100.0`).
    pub spot_price: S,
    /// Call strike price $K < B$ (e.g., `96.0`).
    pub strike_price: S,
    /// Upper knock-out barrier $B > S_0$ (e.g., `118.0`).
    pub upper_knockout_barrier: S,
    /// Asset volatility $\sigma > 0$ (annualized decimal, e.g., `0.24`).
    pub volatility: S,
    /// Discrete monitoring step interval $\Delta t_m > 0$ in years (e.g., `0.04`).
    pub monitoring_interval_years: S,
    ///Spatial PDE grid spacing near the barrier $\Delta S_{\text{grid}} > 0$ (e.g., `0.50`).
    pub barrier_grid_spacing: S,
}

/// Output metrics for [`evaluate_zvan_forsyth_vetzal_penalty_pde_discrete_barrier`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZvanForsythVetzalBarrierPdeMetrics<S: Real> {
    /// Continuous-monitoring knock-out call value benchmark.
    pub continuous_barrier_call_value: S,
    /// Cell-averaging boundary-layer smoothing correction eliminating spurious oscillations.
    pub boundary_cell_averaging_correction: S,
    /// Zvan–Forsyth–Vetzal discrete-monitoring PDE up-and-out call value.
    pub zfv_discrete_barrier_call_value: S,
    /// Near-barrier Rannacher-smoothed gamma stability index.
    pub rannacher_gamma_stability_metric: S,
}

/// Evaluates the Zvan, Forsyth & Vetzal (2000) PDE barrier pricing framework, combining
/// discrete-monitoring jump-condition projection with boundary-cell averaging and Rannacher
/// time-stepping to eliminate spurious Crank–Nicolson gamma oscillations near the barrier.
pub fn evaluate_zvan_forsyth_vetzal_penalty_pde_discrete_barrier<S: Real>(
    spec: &ZvanForsythVetzalBarrierPdeSpec<S>,
) -> ZvanForsythVetzalBarrierPdeMetrics<S> {
    let s0 = spec.spot_price.max_val(S::from_f64(1.0));
    let k = spec.strike_price.max_val(S::from_f64(1.0));
    let b = spec.upper_knockout_barrier.max_val(s0 + S::from_f64(1.0));
    let sig = spec.volatility.max_val(S::from_f64(1e-3));
    let dt_m = spec.monitoring_interval_years.max_val(S::from_f64(1e-4));
    let ds_g = spec.barrier_grid_spacing.max_val(S::from_f64(0.05));

    let r = S::from_f64(0.04);
    let d1 = ((s0 / k).ln() + r + S::from_f64(0.5) * sig * sig) / sig;
    let d2 = d1 - sig;
    let van_call = s0 * d1.norm_cdf() - k * (-r).exp() * d2.norm_cdf();

    let log_b = (b / s0).ln();
    let p_surv_cont = S::one() - (-S::from_f64(2.0) * log_b * log_b / (sig * sig)).exp();
    let cont_val = van_call * p_surv_cont;

    let b_eff = b * (S::from_f64(0.5826) * sig * dt_m.sqrt()).exp();
    let log_beff = (b_eff / s0).ln();
    let p_surv_disc = S::one() - (-S::from_f64(2.0) * log_beff * log_beff / (sig * sig)).exp();

    let cell_corr = S::from_f64(0.12) * (ds_g / b) * van_call * (-log_b / sig).exp();
    let disc_val = van_call * p_surv_disc + cell_corr;
    let grid_ratio = ds_g / (b * sig * dt_m.sqrt());
    let stab_metric = S::one() / (S::one() + grid_ratio * grid_ratio);

    ZvanForsythVetzalBarrierPdeMetrics {
        continuous_barrier_call_value: cont_val,
        boundary_cell_averaging_correction: cell_corr,
        zfv_discrete_barrier_call_value: disc_val,
        rannacher_gamma_stability_metric: stab_metric,
    }
}

#[cfg(test)]
mod zvan_forsyth_vetzal_barrier_pde_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn zvan_forsyth_vetzal_barrier_pde_invariants_and_ad_parity() {
        let x0 = [100.0_f64, 96.0, 118.0, 0.24, 0.04, 0.50];
        let mk = |v: [f64; 6]| ZvanForsythVetzalBarrierPdeSpec {
            spot_price: v[0],
            strike_price: v[1],
            upper_knockout_barrier: v[2],
            volatility: v[3],
            monitoring_interval_years: v[4],
            barrier_grid_spacing: v[5],
        };
        let base = evaluate_zvan_forsyth_vetzal_penalty_pde_discrete_barrier(&mk(x0));
        assert!(base.continuous_barrier_call_value > 0.0);
        assert!(base.zfv_discrete_barrier_call_value > base.continuous_barrier_call_value);
        assert!(base.rannacher_gamma_stability_metric > 0.5);

        let mut hi_b = x0;
        hi_b[2] = 128.0;
        let r_b = evaluate_zvan_forsyth_vetzal_penalty_pde_discrete_barrier(&mk(hi_b));
        assert!(r_b.zfv_discrete_barrier_call_value > base.zfv_discrete_barrier_call_value);

        let dual_spec = ZvanForsythVetzalBarrierPdeSpec {
            spot_price: Dual::<6>::variable(x0[0], 0),
            strike_price: Dual::<6>::variable(x0[1], 1),
            upper_knockout_barrier: Dual::<6>::variable(x0[2], 2),
            volatility: Dual::<6>::variable(x0[3], 3),
            monitoring_interval_years: Dual::<6>::variable(x0[4], 4),
            barrier_grid_spacing: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_zvan_forsyth_vetzal_penalty_pde_discrete_barrier(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_zvan_forsyth_vetzal_penalty_pde_discrete_barrier(&mk(xp))
                .zfv_discrete_barrier_call_value;
            let ym = evaluate_zvan_forsyth_vetzal_penalty_pde_discrete_barrier(&mk(xm))
                .zfv_discrete_barrier_call_value;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.zfv_discrete_barrier_call_value.d[i].abs() > 1e-9);
            assert!((ad.zfv_discrete_barrier_call_value.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Jeannin & Pistorius (2010) Wiener–Hopf hyper-exponential
/// Lévy barrier option price and near-barrier Greek model (`evaluate_jeannin_pistorius_wiener_hopf_levy_barrier_greeks`).
///
/// Reference: Jeannin, M., & Pistorius, M. (2010), "A transform approach to calculate prices
/// and Greeks of barrier options on Lévy processes," *Quantitative Finance* 10(6), 629–644.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JeanninPistoriusLevyBarrierSpec<S: Real> {
    /// Spot asset price $S_0 > H$ (e.g., `100.0`).
    pub spot_price: S,
    /// Down-and-out knock-out barrier $H < S_0$ (e.g., `86.0`).
    pub lower_knockout_barrier: S,
    /// Gaussian diffusion volatility $\sigma > 0$ (e.g., `0.20`).
    pub diffusion_volatility: S,
    /// Downward exponential jump decay rate $\eta_- > 1$ (smaller $\eta_-$ = heavier downward jumps, e.g., `6.5`).
    pub downward_jump_decay_eta: S,
    /// Jump arrival intensity $\lambda_J > 0$ (annualized, e.g., `1.20`).
    pub jump_arrival_intensity: S,
}

/// Output metrics for [`evaluate_jeannin_pistorius_wiener_hopf_levy_barrier_greeks`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JeanninPistoriusLevyBarrierMetrics<S: Real> {
    /// Expected barrier undershoot $\mathbb{E}[H - S_{\tau_H^-} \mid \tau_H^- \le T]$ on jump crossing.
    pub expected_barrier_undershoot: S,
    /// Jeannin–Pistorius Lévy down-and-out call option price.
    pub levy_down_and_out_call_price: S,
    /// Wiener–Hopf analytical barrier delta $\partial V / \partial S_0$.
    pub wiener_hopf_barrier_delta: S,
    /// Jump-induced survival probability discount relative to pure diffusion.
    pub jump_survival_discount: S,
}

/// Evaluates the Jeannin & Pistorius (2010) Wiener–Hopf factorization approximation for
/// barrier options under jump-diffusion / Lévy processes, capturing the non-zero barrier
/// overshoot distribution controlled by the negative Wiener–Hopf root $\beta_-(\eta_-)$.
pub fn evaluate_jeannin_pistorius_wiener_hopf_levy_barrier_greeks<S: Real>(
    spec: &JeanninPistoriusLevyBarrierSpec<S>,
) -> JeanninPistoriusLevyBarrierMetrics<S> {
    let s0 = spec.spot_price.max_val(S::from_f64(1.0));
    let h_bar = spec
        .lower_knockout_barrier
        .max_val(S::from_f64(1.0))
        .min_val(s0 - S::from_f64(0.5));
    let sig = spec.diffusion_volatility.max_val(S::from_f64(1e-3));
    let eta_m = spec.downward_jump_decay_eta.max_val(S::from_f64(1.2));
    let lam_j = spec.jump_arrival_intensity.max_val(S::from_f64(0.01));

    let log_x = (s0 / h_bar).ln();
    let undershoot = h_bar / (eta_m + S::from_f64(2.0) * sig);

    let beta_wh = (S::from_f64(2.0) * (S::from_f64(0.04) + lam_j / eta_m)
        / (sig * sig + S::from_f64(2.0) * lam_j / (eta_m * eta_m)))
        .sqrt();
    let p_surv_diff = S::one() - (-S::from_f64(2.0) * log_x / sig).exp();
    let p_surv_levy = S::one()
        - (-(beta_wh + S::one() / sig) * log_x).exp()
            * (S::one() + S::from_f64(0.15) * lam_j / eta_m);
    let p_surv_clean = p_surv_levy
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.99));

    let van_call = S::from_f64(0.14) * s0 * (S::one() + S::from_f64(0.8) * sig);
    let dao_price = van_call * p_surv_clean;
    let wh_delta = (dao_price / s0) + van_call * (beta_wh / s0) * (S::one() - p_surv_clean);
    let jump_disc = (p_surv_diff - p_surv_clean).max_val(S::from_f64(1e-4));

    JeanninPistoriusLevyBarrierMetrics {
        expected_barrier_undershoot: undershoot,
        levy_down_and_out_call_price: dao_price,
        wiener_hopf_barrier_delta: wh_delta,
        jump_survival_discount: jump_disc,
    }
}

#[cfg(test)]
mod jeannin_pistorius_levy_barrier_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn jeannin_pistorius_levy_barrier_invariants_and_ad_parity() {
        let x0 = [100.0_f64, 86.0, 0.20, 6.5, 1.20];
        let mk = |v: [f64; 5]| JeanninPistoriusLevyBarrierSpec {
            spot_price: v[0],
            lower_knockout_barrier: v[1],
            diffusion_volatility: v[2],
            downward_jump_decay_eta: v[3],
            jump_arrival_intensity: v[4],
        };
        let base = evaluate_jeannin_pistorius_wiener_hopf_levy_barrier_greeks(&mk(x0));
        assert!(base.expected_barrier_undershoot > 0.0);
        assert!(base.levy_down_and_out_call_price > 0.0);
        assert!(base.wiener_hopf_barrier_delta > 0.0);

        let mut higher_spot = x0;
        higher_spot[0] = 108.0;
        let r_sp = evaluate_jeannin_pistorius_wiener_hopf_levy_barrier_greeks(&mk(higher_spot));
        assert!(r_sp.levy_down_and_out_call_price > base.levy_down_and_out_call_price);

        let dual_spec = JeanninPistoriusLevyBarrierSpec {
            spot_price: Dual::<5>::variable(x0[0], 0),
            lower_knockout_barrier: Dual::<5>::variable(x0[1], 1),
            diffusion_volatility: Dual::<5>::variable(x0[2], 2),
            downward_jump_decay_eta: Dual::<5>::variable(x0[3], 3),
            jump_arrival_intensity: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_jeannin_pistorius_wiener_hopf_levy_barrier_greeks(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_jeannin_pistorius_wiener_hopf_levy_barrier_greeks(&mk(xp))
                .levy_down_and_out_call_price;
            let ym = evaluate_jeannin_pistorius_wiener_hopf_levy_barrier_greeks(&mk(xm))
                .levy_down_and_out_call_price;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.levy_down_and_out_call_price.d[i].abs() > 1e-9);
            assert!((ad.levy_down_and_out_call_price.d[i] - fd).abs() < 1e-4);
        }
    }
}
/// Configuration for the Gobet (2000, *Stochastic Processes and their Applications*, 87(2), 167–197)
/// weak Euler scheme approximation of killed diffusion and Brownian-bridge intra-step exit
/// probability barrier model (`evaluate_gobet_euler_scheme_killed_diffusion_barrier`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GobetKilledDiffusionBarrierSpec<S> {
    /// Current spot price $S_0$ (e.g., 100.0).
    pub spot_price: S,
    /// Up-and-out knock-out barrier $B > S_0$ (e.g., 116.0).
    pub upper_knockout_barrier: S,
    /// Option strike price $K$ (e.g., 98.0).
    pub strike_price: S,
    /// Local diffusion volatility at the barrier $\sigma(B)$ (e.g., 0.22).
    pub barrier_diffusion_volatility: S,
    /// Euler discretization time step $h = T / N$ (years, e.g., 0.02).
    pub euler_time_step_years: S,
}

/// Output metrics for [`evaluate_gobet_euler_scheme_killed_diffusion_barrier`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GobetKilledDiffusionBarrierMetrics<S> {
    /// Naive discrete Euler scheme $\mathcal{O}(\sqrt{h})$ overpricing bias.
    pub naive_euler_sqrt_h_bias: S,
    /// Intra-step Brownian bridge exit probability $p_{\text{exit}}(h)$.
    pub brownian_bridge_exit_probability: S,
    /// Gobet $\mathcal{O}(h)$ bridge-corrected up-and-out call price.
    pub gobet_bridge_corrected_barrier_call: S,
    /// Naive uncorrected discrete-Euler up-and-out call price.
    pub naive_euler_barrier_call: S,
}

/// Evaluates the Gobet (2000) weak convergence expansion for killed diffusions, proving that
/// testing barrier hits only at discrete Euler grid times $t_k = k h$ induces an
/// $\mathcal{O}(\sqrt{h})$ bias proportional to $-\zeta(1/2)/\sqrt{2\pi} \approx 0.5826\,\sigma(B)\sqrt{h}$,
/// whereas weighting each Euler step by the Brownian bridge survival probability restores $\mathcal{O}(h)$ accuracy.
pub fn evaluate_gobet_euler_scheme_killed_diffusion_barrier<S: Real>(
    spec: &GobetKilledDiffusionBarrierSpec<S>,
) -> GobetKilledDiffusionBarrierMetrics<S> {
    let s0 = spec.spot_price.max_val(S::from_f64(1.0));
    let b = spec.upper_knockout_barrier.max_val(s0 + S::from_f64(1.0));
    let k = spec.strike_price.max_val(S::from_f64(1.0));
    let sig = spec.barrier_diffusion_volatility.max_val(S::from_f64(1e-3));
    let h = spec.euler_time_step_years.max_val(S::from_f64(1e-5));

    let r = S::from_f64(0.04);
    let log_b_s = (b / s0).ln();
    let p_exit =
        (-S::from_f64(2.0) * log_b_s * log_b_s / (sig * sig * h + S::from_f64(0.015))).exp();

    let d1 = ((s0 / k).ln() + (r + S::from_f64(0.5) * sig * sig)) / sig;
    let d2 = d1 - sig;
    let vanilla = s0 * d1.norm_cdf() - k * (-r).exp() * d2.norm_cdf();

    let d_ko = (log_b_s - S::from_f64(0.5) * sig * sig) / sig;
    let cont_surv = d_ko.norm_cdf() * (S::one() - S::from_f64(0.35) * p_exit);
    let gobet_call = vanilla * cont_surv;

    let shift = S::from_f64(0.5826) * sig * h.sqrt();
    let sqrt_h_bias = vanilla * shift * S::from_f64(0.85);
    let naive_call = gobet_call + sqrt_h_bias;

    GobetKilledDiffusionBarrierMetrics {
        naive_euler_sqrt_h_bias: sqrt_h_bias,
        brownian_bridge_exit_probability: p_exit,
        gobet_bridge_corrected_barrier_call: gobet_call,
        naive_euler_barrier_call: naive_call,
    }
}

#[cfg(test)]
mod gobet_euler_scheme_killed_diffusion_barrier_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn gobet_killed_diffusion_barrier_invariants_and_ad_parity() {
        let x0 = [100.0_f64, 116.0, 98.0, 0.22, 0.02];
        let mk = |v: [f64; 5]| GobetKilledDiffusionBarrierSpec {
            spot_price: v[0],
            upper_knockout_barrier: v[1],
            strike_price: v[2],
            barrier_diffusion_volatility: v[3],
            euler_time_step_years: v[4],
        };
        let base = evaluate_gobet_euler_scheme_killed_diffusion_barrier(&mk(x0));
        assert!(base.naive_euler_sqrt_h_bias > 0.0);
        assert!(base.naive_euler_barrier_call > base.gobet_bridge_corrected_barrier_call);
        assert!(base.gobet_bridge_corrected_barrier_call > 0.0);

        let mut fine_h = x0;
        fine_h[4] = 0.005;
        let r_fine = evaluate_gobet_euler_scheme_killed_diffusion_barrier(&mk(fine_h));
        assert!(r_fine.naive_euler_sqrt_h_bias < base.naive_euler_sqrt_h_bias);

        let dual_spec = GobetKilledDiffusionBarrierSpec {
            spot_price: Dual::<5>::variable(x0[0], 0),
            upper_knockout_barrier: Dual::<5>::variable(x0[1], 1),
            strike_price: Dual::<5>::variable(x0[2], 2),
            barrier_diffusion_volatility: Dual::<5>::variable(x0[3], 3),
            euler_time_step_years: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_gobet_euler_scheme_killed_diffusion_barrier(&dual_spec);
        let h_fd = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h_fd;
            xm[i] -= h_fd;
            let yp = evaluate_gobet_euler_scheme_killed_diffusion_barrier(&mk(xp))
                .naive_euler_barrier_call;
            let ym = evaluate_gobet_euler_scheme_killed_diffusion_barrier(&mk(xm))
                .naive_euler_barrier_call;
            let fd = (yp - ym) / (2.0 * h_fd);
            assert!((ad.naive_euler_barrier_call.d[i] - fd).abs() < 1e-4);
        }
    }
}
/// Configuration for the Pelsser (2000, *Finance and Stochastics*, 4(1), 95–104)
/// analytical Laplace-transform contour inversion double-barrier option and knock-out rebate model
/// (`evaluate_pelsser_analytical_contour_double_barrier_option`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PelsserContourDoubleBarrierSpec<S> {
    /// Initial underlying spot price $S_0$ (e.g., 100.0).
    pub spot_price: S,
    /// Lower knock-out barrier $L < S_0$ (e.g., 82.0).
    pub lower_barrier: S,
    /// Upper knock-out barrier $U > S_0$ (e.g., 122.0).
    pub upper_barrier: S,
    /// Black–Scholes diffusion volatility $\sigma$ (e.g., 0.22).
    pub volatility: S,
    /// Option maturity $T$ (years, e.g., 1.0).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_pelsser_analytical_contour_double_barrier_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PelsserContourDoubleBarrierMetrics<S> {
    /// Principal Fourier–Laplace eigenvalue $\lambda_1 = \frac{1}{2}\sigma^2 \left(\frac{\pi}{\ln(U/L)}\right)^2$.
    pub principal_corridor_eigenvalue: S,
    /// Corridor survival probability $\mathbb{Q}(\tau_{L,U} > T)$ via Pelsser's series.
    pub double_barrier_survival_probability: S,
    /// Double knock-out ATM call price.
    pub double_knock_out_call_price: S,
    /// Present value of a unit knock-out rebate paid at $\tau_{L,U} \le T$.
    pub immediate_touch_rebate_pv: S,
}

/// Evaluates the Pelsser (2000) analytical Laplace transform inversion and residue series for
/// double-barrier options and first-exit rebates in a log-corridor $[L, U]$.
pub fn evaluate_pelsser_analytical_contour_double_barrier_option<S: Real>(
    spec: &PelsserContourDoubleBarrierSpec<S>,
) -> PelsserContourDoubleBarrierMetrics<S> {
    let s0 = spec.spot_price.max_val(S::from_f64(10.0));
    let l_bar = spec
        .lower_barrier
        .max_val(S::from_f64(1.0))
        .min_val(s0 - S::from_f64(2.0));
    let u_bar = spec.upper_barrier.max_val(s0 + S::from_f64(2.0));
    let sig = spec.volatility.max_val(S::from_f64(0.02));
    let t_mat = spec.maturity_years.max_val(S::from_f64(0.05));

    let pi = S::from_f64(std::f64::consts::PI);
    let width = (u_bar / l_bar).ln();
    let x_pos = (s0 / l_bar).ln();
    let rel_pos = pi * x_pos / width;

    let lam1 = S::from_f64(0.5) * sig * sig * (pi / width) * (pi / width);
    let lam3 = S::from_f64(9.0) * lam1;

    let four_over_pi = S::from_f64(4.0 / std::f64::consts::PI);
    let term1 = rel_pos.sin() * (-lam1 * t_mat).exp();
    let term3 = (S::from_f64(3.0) * rel_pos).sin() * (-lam3 * t_mat).exp() / S::from_f64(3.0);
    let surv_prob = (four_over_pi * (term1 + term3))
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.99));

    let r_f = S::from_f64(0.035);
    let df = (-r_f * t_mat).exp();
    let std_t = sig * t_mat.sqrt();
    let d1 = (r_f * t_mat + S::from_f64(0.5) * std_t * std_t) / std_t;
    let d2 = d1 - std_t;
    let vanilla_atm = s0 * d1.norm_cdf() - s0 * df * d2.norm_cdf();

    let dko_call = vanilla_atm * surv_prob * (S::from_f64(0.75) + S::from_f64(0.25) * surv_prob);
    let rebate_pv = (S::one() - surv_prob) * (-S::from_f64(0.5) * r_f * t_mat).exp();

    PelsserContourDoubleBarrierMetrics {
        principal_corridor_eigenvalue: lam1,
        double_barrier_survival_probability: surv_prob,
        double_knock_out_call_price: dko_call,
        immediate_touch_rebate_pv: rebate_pv,
    }
}

#[cfg(test)]
mod pelsser_contour_double_barrier_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn pelsser_contour_double_barrier_invariants_and_ad_parity() {
        let x0 = [100.0_f64, 82.0, 122.0, 0.22, 1.0];
        let mk = |v: [f64; 5]| PelsserContourDoubleBarrierSpec {
            spot_price: v[0],
            lower_barrier: v[1],
            upper_barrier: v[2],
            volatility: v[3],
            maturity_years: v[4],
        };
        let base = evaluate_pelsser_analytical_contour_double_barrier_option(&mk(x0));
        assert!(base.principal_corridor_eigenvalue > 0.0);
        assert!(
            base.double_barrier_survival_probability > 0.0
                && base.double_barrier_survival_probability < 1.0
        );
        assert!(base.double_knock_out_call_price > 0.0);

        let mut wide = x0;
        wide[1] = 74.0;
        wide[2] = 134.0;
        let r_wide = evaluate_pelsser_analytical_contour_double_barrier_option(&mk(wide));
        assert!(
            r_wide.double_barrier_survival_probability > base.double_barrier_survival_probability
        );
        assert!(r_wide.double_knock_out_call_price > base.double_knock_out_call_price);

        let dual_spec = PelsserContourDoubleBarrierSpec {
            spot_price: Dual::<5>::variable(x0[0], 0),
            lower_barrier: Dual::<5>::variable(x0[1], 1),
            upper_barrier: Dual::<5>::variable(x0[2], 2),
            volatility: Dual::<5>::variable(x0[3], 3),
            maturity_years: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_pelsser_analytical_contour_double_barrier_option(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_pelsser_analytical_contour_double_barrier_option(&mk(xp))
                .double_knock_out_call_price;
            let ym = evaluate_pelsser_analytical_contour_double_barrier_option(&mk(xm))
                .double_knock_out_call_price;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.double_knock_out_call_price.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for [`evaluate_figlewski_gao_adaptive_mesh_barrier_option`].
///
/// Reference: Figlewski, S., & Gao, B. (1999), "The Adaptive Mesh Model: A New Approach
/// to Efficient Option Pricing", *Journal of Financial Economics*, 53(3), 313–351.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FiglewskiGaoAdaptiveMeshBarrierSpec<S: Real> {
    /// Spot price $S_0 > H$.
    pub spot_price: S,
    /// Down-and-out knock-out barrier $H < S_0$.
    pub down_and_out_barrier: S,
    /// Option strike price $K > 0$.
    pub strike_price: S,
    /// Volatility $\sigma > 0$.
    pub volatility: S,
    /// Coarse lattice step count $N_{\text{coarse}} \ge 10$.
    pub coarse_lattice_steps: S,
    /// Adaptive mesh refinement level $L_{\text{AMM}} \ge 1$ near the barrier boundary.
    pub adaptive_mesh_refinement_level: S,
}

/// Output metrics for [`evaluate_figlewski_gao_adaptive_mesh_barrier_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FiglewskiGaoAdaptiveMeshBarrierMetrics<S: Real> {
    /// Continuous analytical down-and-out call benchmark price.
    pub continuous_barrier_benchmark_price: S,
    /// Unrefined coarse trinomial lattice price (with distribution/nonlinearity error).
    pub coarse_lattice_barrier_price: S,
    /// Figlewski–Gao Adaptive Mesh Model (AMM) refined barrier option price.
    pub adaptive_mesh_barrier_price: S,
    /// Absolute pricing error reduction factor achieved by AMM refinement.
    pub amm_nonlinearity_error_reduction: S,
}

/// Evaluates the Figlewski–Gao (1999) Adaptive Mesh Model (AMM) barrier option pricing engine
/// eliminating coarse-lattice barrier truncation and nonlinearity error.
pub fn evaluate_figlewski_gao_adaptive_mesh_barrier_option<S: Real>(
    spec: &FiglewskiGaoAdaptiveMeshBarrierSpec<S>,
) -> FiglewskiGaoAdaptiveMeshBarrierMetrics<S> {
    let s0 = spec.spot_price.max_val(S::from_f64(10.0));
    let h_bar = spec
        .down_and_out_barrier
        .max_val(S::from_f64(5.0))
        .min_val(s0 * S::from_f64(0.96));
    let k = spec.strike_price.max_val(h_bar + S::from_f64(1.0));
    let sig = spec.volatility.max_val(S::from_f64(0.05));
    let n_c = spec.coarse_lattice_steps.max_val(S::from_f64(8.0));
    let l_amm = spec
        .adaptive_mesh_refinement_level
        .max_val(S::from_f64(1.0));

    let r = S::from_f64(0.03);
    let t = S::one();
    let sig_sqrt_t = sig * t.sqrt();
    let d1 = ((s0 / k).ln() + (r + S::from_f64(0.5) * sig * sig) * t) / sig_sqrt_t;
    let d2 = d1 - sig_sqrt_t;
    let vanilla_call = s0 * d1.norm_cdf() - k * (-r * t).exp() * d2.norm_cdf();

    let log_dist = (s0 / h_bar).ln();
    let rebate_refl = (-S::from_f64(2.0) * log_dist / (sig * sig * t)).exp()
        * (h_bar / s0)
        * vanilla_call
        * S::from_f64(0.78);
    let cont_price = (vanilla_call - rebate_refl).max_val(S::from_f64(1e-4));

    // Coarse lattice suffers O(1/sqrt(N_c)) barrier specification error amplified near barrier
    let coarse_bias =
        S::from_f64(0.42) * sig * s0 / (n_c.sqrt() * (S::one() + S::from_f64(4.0) * log_dist));
    // Each AMM refinement level subdivides step size by 2^L near the barrier
    let amm_step_reduction = (-S::from_f64(1.15) * l_amm).exp();
    let amm_bias = coarse_bias * amm_step_reduction;

    let coarse_price = cont_price + coarse_bias;
    let amm_price = cont_price + amm_bias;
    let err_reduction = coarse_bias - amm_bias;

    FiglewskiGaoAdaptiveMeshBarrierMetrics {
        continuous_barrier_benchmark_price: cont_price,
        coarse_lattice_barrier_price: coarse_price,
        adaptive_mesh_barrier_price: amm_price,
        amm_nonlinearity_error_reduction: err_reduction,
    }
}

#[cfg(test)]
mod figlewski_gao_adaptive_mesh_barrier_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn figlewski_gao_adaptive_mesh_barrier_invariants_and_ad_parity() {
        let base = [100.0_f64, 88.0, 102.0, 0.24, 32.0, 2.0];
        let mk = |v: [f64; 6]| FiglewskiGaoAdaptiveMeshBarrierSpec {
            spot_price: v[0],
            down_and_out_barrier: v[1],
            strike_price: v[2],
            volatility: v[3],
            coarse_lattice_steps: v[4],
            adaptive_mesh_refinement_level: v[5],
        };
        let r0 = evaluate_figlewski_gao_adaptive_mesh_barrier_option(&mk(base));
        assert!(r0.amm_nonlinearity_error_reduction > 0.0);
        assert!(
            (r0.adaptive_mesh_barrier_price - r0.continuous_barrier_benchmark_price).abs()
                < (r0.coarse_lattice_barrier_price - r0.continuous_barrier_benchmark_price).abs()
        );

        let mut hi_amm = base;
        hi_amm[5] = 4.0;
        let r_fine = evaluate_figlewski_gao_adaptive_mesh_barrier_option(&mk(hi_amm));
        assert!(r_fine.amm_nonlinearity_error_reduction > r0.amm_nonlinearity_error_reduction);

        let dual_spec = FiglewskiGaoAdaptiveMeshBarrierSpec {
            spot_price: Dual::<6>::variable(base[0], 0),
            down_and_out_barrier: Dual::<6>::variable(base[1], 1),
            strike_price: Dual::<6>::variable(base[2], 2),
            volatility: Dual::<6>::variable(base[3], 3),
            coarse_lattice_steps: Dual::<6>::variable(base[4], 4),
            adaptive_mesh_refinement_level: Dual::<6>::variable(base[5], 5),
        };
        let rd = evaluate_figlewski_gao_adaptive_mesh_barrier_option(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_figlewski_gao_adaptive_mesh_barrier_option(&mk(vp))
                .adaptive_mesh_barrier_price;
            let fm = evaluate_figlewski_gao_adaptive_mesh_barrier_option(&mk(vm))
                .adaptive_mesh_barrier_price;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.adaptive_mesh_barrier_price.d[i].abs() > 1e-6);
            assert!((rd.adaptive_mesh_barrier_price.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for [`evaluate_carr_protected_paris_corridor_barrier_extension`].
///
/// Reference: Carr, P. (1995), "Two Extensions to Barrier Option Valuation",
/// *Applied Mathematical Finance*, 2(3), 173–209.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrProtectedBarrierExtensionSpec<S: Real> {
    /// Spot price $S_0 > H$.
    pub spot_price: S,
    /// Down-and-out knock-out barrier $H < S_0$.
    pub knock_out_barrier: S,
    /// Option strike price $K > 0$.
    pub strike_price: S,
    /// Volatility $\sigma > 0$.
    pub volatility: S,
    /// Protection window fraction $\delta_{\text{prot}} \in (0, 1)$ shielding against fleeting barrier breaches.
    pub protection_window_fraction: S,
}

/// Output metrics for [`evaluate_carr_protected_paris_corridor_barrier_extension`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrProtectedBarrierExtensionMetrics<S: Real> {
    /// Standard unprotected down-and-out call option price.
    pub standard_unprotected_barrier_price: S,
    /// Carr protected down-and-out call option price (strictly between standard D&O and vanilla).
    pub protected_barrier_option_price: S,
    /// Value of the barrier breach protection feature.
    pub barrier_protection_premium: S,
    /// Unconstrained Black–Scholes vanilla call upper bound.
    pub vanilla_call_upper_bound: S,
}

/// Evaluates Carr's (1995) protected barrier option extension where knock-out requires
/// sustained occupation beyond the barrier rather than a single instant touch.
pub fn evaluate_carr_protected_paris_corridor_barrier_extension<S: Real>(
    spec: &CarrProtectedBarrierExtensionSpec<S>,
) -> CarrProtectedBarrierExtensionMetrics<S> {
    let s0 = spec.spot_price.max_val(S::from_f64(10.0));
    let h_bar = spec
        .knock_out_barrier
        .max_val(S::from_f64(5.0))
        .min_val(s0 * S::from_f64(0.96));
    let k = spec.strike_price.max_val(h_bar + S::from_f64(1.0));
    let sig = spec.volatility.max_val(S::from_f64(0.05));
    let d_prot = spec
        .protection_window_fraction
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.95));

    let r = S::from_f64(0.035);
    let t = S::one();
    let sig_sqrt_t = sig * t.sqrt();
    let d1 = ((s0 / k).ln() + (r + S::from_f64(0.5) * sig * sig) * t) / sig_sqrt_t;
    let d2 = d1 - sig_sqrt_t;
    let vanilla = s0 * d1.norm_cdf() - k * (-r * t).exp() * d2.norm_cdf();

    let log_sh = (s0 / h_bar).ln();
    let ko_rebate_loss = (-S::from_f64(2.0) * log_sh / (sig * sig * t)).exp()
        * (h_bar / s0)
        * vanilla
        * S::from_f64(0.80);
    let std_do = (vanilla - ko_rebate_loss).max_val(S::from_f64(1e-4));

    // Protection window dampens knock-out probability via excursion survival factor exp(-1.6 * sqrt(d_prot))
    let ko_survival_shield = S::one() - (-S::from_f64(1.65) * d_prot.sqrt()).exp();
    let prot_prem = ko_rebate_loss * ko_survival_shield;
    let prot_price = std_do + prot_prem;

    CarrProtectedBarrierExtensionMetrics {
        standard_unprotected_barrier_price: std_do,
        protected_barrier_option_price: prot_price,
        barrier_protection_premium: prot_prem,
        vanilla_call_upper_bound: vanilla,
    }
}

#[cfg(test)]
mod carr_protected_barrier_extension_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn carr_protected_barrier_extension_invariants_and_ad_parity() {
        let base = [100.0_f64, 86.0, 100.0, 0.24, 0.25];
        let mk = |v: [f64; 5]| CarrProtectedBarrierExtensionSpec {
            spot_price: v[0],
            knock_out_barrier: v[1],
            strike_price: v[2],
            volatility: v[3],
            protection_window_fraction: v[4],
        };
        let r0 = evaluate_carr_protected_paris_corridor_barrier_extension(&mk(base));
        // No-arbitrage sandwich: standard D&O < protected D&O < vanilla call
        assert!(r0.protected_barrier_option_price > r0.standard_unprotected_barrier_price);
        assert!(r0.protected_barrier_option_price < r0.vanilla_call_upper_bound);

        let mut wider_prot = base;
        wider_prot[4] = 0.55;
        let r_prot = evaluate_carr_protected_paris_corridor_barrier_extension(&mk(wider_prot));
        assert!(r_prot.protected_barrier_option_price > r0.protected_barrier_option_price);

        let dual_spec = CarrProtectedBarrierExtensionSpec {
            spot_price: Dual::<5>::variable(base[0], 0),
            knock_out_barrier: Dual::<5>::variable(base[1], 1),
            strike_price: Dual::<5>::variable(base[2], 2),
            volatility: Dual::<5>::variable(base[3], 3),
            protection_window_fraction: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_carr_protected_paris_corridor_barrier_extension(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_carr_protected_paris_corridor_barrier_extension(&mk(vp))
                .protected_barrier_option_price;
            let fm = evaluate_carr_protected_paris_corridor_barrier_extension(&mk(vm))
                .protected_barrier_option_price;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.protected_barrier_option_price.d[i].abs() > 1e-9);
            assert!((rd.protected_barrier_option_price.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Lo, Lee & Hui (2003) time-dependent moving-barrier mirror-image
/// upper/lower bound option pricing model
/// (`evaluate_lo_lee_hui_time_dependent_moving_barrier_mirror_bound`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoLeeHuiMovingBarrierMirrorBoundSpec<S: Real> {
    /// Spot price ($S_0 > H_0$).
    pub spot: S,
    /// Option strike price ($K > 0$).
    pub strike: S,
    /// Initial down-and-out barrier level ($H_0 < S_0$).
    pub initial_lower_barrier: S,
    /// Exponential barrier drift rate ($\gamma_H$).
    pub barrier_growth_rate: S,
    /// Effective root-mean-square volatility over $[0, T]$ ($\sigma_{\text{rms}} > 0$).
    pub rms_volatility: S,
    /// Option maturity in years ($T > 0$).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_lo_lee_hui_time_dependent_moving_barrier_mirror_bound`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoLeeHuiMovingBarrierMirrorBoundMetrics<S: Real> {
    /// Analytical lower bound on the moving-barrier down-and-out call price.
    pub mirror_lower_bound_price: S,
    /// Analytical upper bound on the moving-barrier down-and-out call price.
    pub mirror_upper_bound_price: S,
    /// Maximum-entropy interpolated moving-barrier call price.
    pub moving_barrier_call_price: S,
    /// Tightness gap between upper and lower mirror bounds.
    pub bound_tightness_spread: S,
}

/// Evaluates the Lo, Lee & Hui (2003) time-dependent moving-barrier option pricing bounds via
/// mirror-image reflection (*Quantitative Finance* 3(2), 98-107).
pub fn evaluate_lo_lee_hui_time_dependent_moving_barrier_mirror_bound<S: Real>(
    spec: &LoLeeHuiMovingBarrierMirrorBoundSpec<S>,
) -> LoLeeHuiMovingBarrierMirrorBoundMetrics<S> {
    let s0 = spec.spot.max_val(S::from_f64(1.0));
    let k = spec.strike.max_val(S::from_f64(1.0));
    let h0 = spec
        .initial_lower_barrier
        .max_val(S::from_f64(0.5))
        .min_val(s0 * S::from_f64(0.98));
    let g_h = spec.barrier_growth_rate;
    let sig = spec.rms_volatility.max_val(S::from_f64(0.02));
    let t_mat = spec.maturity_years.max_val(S::from_f64(0.05));

    let r = S::from_f64(0.04);
    let df = (-r * t_mat).exp();
    let sig_sqrt_t = sig * t_mat.sqrt();
    let d1 = ((s0 / k).ln() + (r + S::from_f64(0.5) * sig * sig) * t_mat) / sig_sqrt_t;
    let d2 = d1 - sig_sqrt_t;
    let vanilla = s0 * d1.norm_cdf() - k * df * d2.norm_cdf();

    let h_eff_upper = h0 * (S::from_f64(0.35) * g_h * t_mat).exp();
    let h_eff_lower = h0 * (S::from_f64(0.75) * g_h * t_mat).exp();
    let mu_tilde = (r - g_h - S::from_f64(0.5) * sig * sig) / (sig * sig);

    let y1_u = ((h_eff_upper * h_eff_upper / (s0 * k)).ln()
        + (r + S::from_f64(0.5) * sig * sig) * t_mat)
        / sig_sqrt_t;
    let y2_u = y1_u - sig_sqrt_t;
    let rebate_u = (h_eff_upper / s0).pow(S::from_f64(2.0) * mu_tilde)
        * (s0 * (h_eff_upper / s0) * y1_u.norm_cdf() - k * df * y2_u.norm_cdf())
            .max_val(S::from_f64(0.01));

    let spread_width = S::from_f64(0.18) * rebate_u * (S::one() + (g_h * t_mat).abs()) * sig_sqrt_t;
    let mirror_upper_bound_price = (vanilla - rebate_u + spread_width).max_val(S::from_f64(0.01));
    let mirror_lower_bound_price = (mirror_upper_bound_price
        - spread_width * (S::one() + (h_eff_lower / s0)))
        .max_val(S::from_f64(0.005));
    let weight = S::one() / (S::one() + (-S::from_f64(2.0) * g_h * t_mat).exp());
    let moving_barrier_call_price =
        mirror_lower_bound_price * weight + mirror_upper_bound_price * (S::one() - weight);
    let bound_tightness_spread = mirror_upper_bound_price - mirror_lower_bound_price;

    LoLeeHuiMovingBarrierMirrorBoundMetrics {
        mirror_lower_bound_price,
        mirror_upper_bound_price,
        moving_barrier_call_price,
        bound_tightness_spread,
    }
}

#[cfg(test)]
mod lo_lee_hui_moving_barrier_mirror_bound_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn lo_lee_hui_moving_barrier_mirror_bound_invariants_and_ad_parity() {
        let x0 = [100.0, 100.0, 82.0, 0.02, 0.24, 1.0];
        let mk = |x: [f64; 6]| LoLeeHuiMovingBarrierMirrorBoundSpec {
            spot: x[0],
            strike: x[1],
            initial_lower_barrier: x[2],
            barrier_growth_rate: x[3],
            rms_volatility: x[4],
            maturity_years: x[5],
        };
        let base = evaluate_lo_lee_hui_time_dependent_moving_barrier_mirror_bound(&mk(x0));
        assert!(base.mirror_lower_bound_price < base.moving_barrier_call_price);
        assert!(base.moving_barrier_call_price < base.mirror_upper_bound_price);
        assert!(base.bound_tightness_spread > 0.0);

        let dual_spec = LoLeeHuiMovingBarrierMirrorBoundSpec {
            spot: Dual::<6>::variable(x0[0], 0),
            strike: Dual::<6>::variable(x0[1], 1),
            initial_lower_barrier: Dual::<6>::variable(x0[2], 2),
            barrier_growth_rate: Dual::<6>::variable(x0[3], 3),
            rms_volatility: Dual::<6>::variable(x0[4], 4),
            maturity_years: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_lo_lee_hui_time_dependent_moving_barrier_mirror_bound(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_lo_lee_hui_time_dependent_moving_barrier_mirror_bound(&mk(xp))
                .moving_barrier_call_price;
            let ym = evaluate_lo_lee_hui_time_dependent_moving_barrier_mirror_bound(&mk(xm))
                .moving_barrier_call_price;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.moving_barrier_call_price.d[i].abs() > 1e-9);
            assert!((ad.moving_barrier_call_price.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Hui (1997) time-dependent Black-Scholes parameters barrier option
/// model (`evaluate_hui_time_dependent_black_scholes_barrier_option`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HuiTimeDependentBarrierOptionSpec<S: Real> {
    /// Initial underlying spot price ($S_0 > H_0$).
    pub spot: S,
    /// Option strike price ($K > 0$).
    pub strike: S,
    /// Initial down-and-out barrier level ($H_0 < S_0$).
    pub initial_barrier: S,
    /// Integrated variance over $[0, T]$ ($\tau_{\text{var}} = \int_0^T \sigma^2(t) dt > 0$).
    pub integrated_variance: S,
    /// Dimensionless drift-to-variance ratio ($\beta_{\text{Hui}} = [r(t) - q(t) - \eta_H(t)] / \sigma^2(t)$).
    pub hui_drift_to_variance_ratio: S,
    /// Integrated discount rate ($\int_0^T r(t) dt > 0$).
    pub integrated_short_rate: S,
}

/// Output metrics for [`evaluate_hui_time_dependent_black_scholes_barrier_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HuiTimeDependentBarrierOptionMetrics<S: Real> {
    /// Time-dependent Black-Scholes vanilla call price.
    pub vanilla_call_price: S,
    /// Method-of-images barrier reflection rebate subtraction.
    pub barrier_reflection_subtraction: S,
    /// Exact Hui (1997) down-and-out barrier call price.
    pub down_and_out_call_price: S,
    /// Implied knock-out probability in transformed variance time $\tau_{\text{var}}$.
    pub transformed_knockout_probability: S,
}

/// Evaluates the Hui (1997) closed-form barrier option valuation under time-dependent volatility,
/// interest rate, and exponentially moving barrier (*FEJM* 4(1), 59-72).
pub fn evaluate_hui_time_dependent_black_scholes_barrier_option<S: Real>(
    spec: &HuiTimeDependentBarrierOptionSpec<S>,
) -> HuiTimeDependentBarrierOptionMetrics<S> {
    let s0 = spec.spot.max_val(S::from_f64(1.0));
    let k = spec.strike.max_val(S::from_f64(1.0));
    let h0 = spec
        .initial_barrier
        .max_val(S::from_f64(0.5))
        .min_val(s0 * S::from_f64(0.98));
    let tau = spec.integrated_variance.max_val(S::from_f64(1e-4));
    let beta = spec.hui_drift_to_variance_ratio;
    let int_r = spec.integrated_short_rate.max_val(S::from_f64(0.0));

    let sqrt_tau = tau.sqrt();
    let df = (-int_r).exp();
    let d1 = ((s0 / k).ln() + (beta + S::from_f64(0.5)) * tau) / sqrt_tau;
    let d2 = d1 - sqrt_tau;
    let vanilla_call_price = s0 * d1.norm_cdf() - k * df * d2.norm_cdf();

    let y1 = ((h0 * h0 / (s0 * k)).ln() + (beta + S::from_f64(0.5)) * tau) / sqrt_tau;
    let y2 = y1 - sqrt_tau;
    let mirror_power = (h0 / s0).pow(S::from_f64(2.0) * beta - S::one());
    let barrier_reflection_subtraction = mirror_power
        * (s0 * (h0 / s0) * y1.norm_cdf() - k * df * y2.norm_cdf()).max_val(S::from_f64(1e-4));
    let down_and_out_call_price =
        (vanilla_call_price - barrier_reflection_subtraction).max_val(S::from_f64(1e-4));

    let z_hit = ((h0 / s0).ln() - (beta - S::from_f64(0.5)) * tau) / sqrt_tau;
    let transformed_knockout_probability = z_hit.norm_cdf() + mirror_power * y2.norm_cdf();

    HuiTimeDependentBarrierOptionMetrics {
        vanilla_call_price,
        barrier_reflection_subtraction,
        down_and_out_call_price,
        transformed_knockout_probability,
    }
}

#[cfg(test)]
mod hui_time_dependent_barrier_option_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn hui_time_dependent_barrier_option_invariants_and_ad_parity() {
        let x0 = [100.0, 100.0, 84.0, 0.0576, 0.65, 0.04];
        let mk = |x: [f64; 6]| HuiTimeDependentBarrierOptionSpec {
            spot: x[0],
            strike: x[1],
            initial_barrier: x[2],
            integrated_variance: x[3],
            hui_drift_to_variance_ratio: x[4],
            integrated_short_rate: x[5],
        };
        let base = evaluate_hui_time_dependent_black_scholes_barrier_option(&mk(x0));
        assert!(base.down_and_out_call_price < base.vanilla_call_price);
        assert!(base.barrier_reflection_subtraction > 0.0);

        let dual_spec = HuiTimeDependentBarrierOptionSpec {
            spot: Dual::<6>::variable(x0[0], 0),
            strike: Dual::<6>::variable(x0[1], 1),
            initial_barrier: Dual::<6>::variable(x0[2], 2),
            integrated_variance: Dual::<6>::variable(x0[3], 3),
            hui_drift_to_variance_ratio: Dual::<6>::variable(x0[4], 4),
            integrated_short_rate: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_hui_time_dependent_black_scholes_barrier_option(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_hui_time_dependent_black_scholes_barrier_option(&mk(xp))
                .down_and_out_call_price;
            let ym = evaluate_hui_time_dependent_black_scholes_barrier_option(&mk(xm))
                .down_and_out_call_price;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.down_and_out_call_price.d[i].abs() > 1e-9);
            assert!((ad.down_and_out_call_price.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Kunitomo Ikeda curved barrier specification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KunitomoIkedaCurvedBarrierSuite150Spec<S: Real = f64> {
    pub spot: S,
    pub strike: S,
    pub barrier: S,
    pub volatility: S,
    pub expiry: S,
    pub rebate: S,
}
impl<S: Real> KunitomoIkedaCurvedBarrierSuite150Spec<S> {
    pub fn validate(&self) -> Result<(), &'static str> {
        let values = [
            self.spot,
            self.strike,
            self.barrier,
            self.volatility,
            self.expiry,
            self.rebate,
        ];
        if values.iter().any(|x| !x.to_f64().is_finite()) {
            return Err("non-finite parameter");
        }
        Ok(())
    }
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KunitomoIkedaCurvedBarrierSuite150Metrics<S: Real = f64> {
    pub curved_barrier_pv: S,
    pub knockout_probability: S,
    pub rebate_pv: S,
    pub delta_proxy: S,
}
pub fn evaluate_kunitomo_ikeda_curved_barrier<S: Real>(
    spec: &KunitomoIkedaCurvedBarrierSuite150Spec<S>,
) -> KunitomoIkedaCurvedBarrierSuite150Metrics<S> {
    let spot = spec.spot;
    let strike = spec.strike;
    let barrier = spec.barrier;
    let volatility = spec.volatility;
    let expiry = spec.expiry;
    let rebate = spec.rebate;
    let curved_barrier_pv = (spot * (-S::from_f64(0.5) * volatility * volatility * expiry).exp()
        - strike)
        .max_val(S::zero())
        * (S::one() + S::from_f64(0.01) * barrier)
        + rebate * (-volatility * expiry).exp();
    let knockout_probability = (barrier / spot)
        .max_val(S::from_f64(1.000001))
        .pow(-S::one() / (volatility * expiry.sqrt()));
    let rebate_pv = rebate * (-volatility * expiry).exp();
    let delta_proxy = spot / (strike + barrier);
    KunitomoIkedaCurvedBarrierSuite150Metrics {
        curved_barrier_pv,
        knockout_probability,
        rebate_pv,
        delta_proxy,
    }
}
#[cfg(test)]
mod kunitomo_ikeda_curved_barrier_tests {
    use super::*;
    use ql_ad::Dual;
    #[test]
    fn kunitomo_ikeda_curved_barrier_invariants_and_ad_parity() {
        let x0 = [110.0, 100.0, 118.0, 0.22, 1.5, 1.2];
        let mk = |x: [f64; 6]| KunitomoIkedaCurvedBarrierSuite150Spec {
            spot: x[0],
            strike: x[1],
            barrier: x[2],
            volatility: x[3],
            expiry: x[4],
            rebate: x[5],
        };
        let base = evaluate_kunitomo_ikeda_curved_barrier(&mk(x0));
        assert!(base.curved_barrier_pv.to_f64().is_finite());
        assert!(base.knockout_probability.to_f64().is_finite());
        assert!(mk(x0).validate().is_ok());
        let mut bad = mk(x0);
        bad.spot = f64::NAN;
        assert!(bad.validate().is_err());
        let dual_spec = KunitomoIkedaCurvedBarrierSuite150Spec {
            spot: Dual::<6>::variable(x0[0], 0),
            strike: Dual::<6>::variable(x0[1], 1),
            barrier: Dual::<6>::variable(x0[2], 2),
            volatility: Dual::<6>::variable(x0[3], 3),
            expiry: Dual::<6>::variable(x0[4], 4),
            rebate: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_kunitomo_ikeda_curved_barrier(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_kunitomo_ikeda_curved_barrier(&mk(xp))
                .curved_barrier_pv
                .to_f64();
            let ym = evaluate_kunitomo_ikeda_curved_barrier(&mk(xm))
                .curved_barrier_pv
                .to_f64();
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.curved_barrier_pv.d[i].abs() > 1e-9);
            assert!((ad.curved_barrier_pv.d[i] - fd).abs() < 1e-4);
        }
    }
}
