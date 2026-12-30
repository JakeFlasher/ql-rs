use super::levy_and_pde_barriers::{corridor, corridor_call, corridor_cash};
use crate::{
    AnalyticBinaryBarrierEngine, BarrierOptionSpec, BarrierType, BinaryBarrierPayoff,
    BinaryBarrierSettlement, MonitoringFrequency, OptionType, SingleBarrierBinarySpec,
    SoftBarrierSpec, TwoAssetBarrierSpec, price_analytic_soft_barrier, price_barrier_option,
    price_fixed_lookback_continuous, price_two_asset_barrier,
};
use ql_ad::Real;
use ql_math::scaled_math::{log_ratio, mul_ratio};
use ql_vol::black_scholes_price;

fn down_calls<T: Real>(
    spot: T,
    strike: T,
    barrier: T,
    vol: T,
    expiry: T,
    rate: T,
    div_yield: T,
) -> (T, T) {
    let claim = |barrier_type| {
        price_barrier_option(&BarrierOptionSpec {
            option_type: OptionType::Call,
            barrier_type,
            spot,
            strike,
            barrier,
            rebate: T::zero(),
            rate,
            div_yield,
            vol,
            expiry,
            monitoring: MonitoringFrequency::Continuous,
        })
    };
    (claim(BarrierType::DownIn), claim(BarrierType::DownOut))
}

fn down_binary<T: Real>(
    spot: T,
    barrier: T,
    vol: T,
    expiry: T,
    rate: T,
    div_yield: T,
    cash: T,
) -> SingleBarrierBinarySpec<T> {
    SingleBarrierBinarySpec {
        option_type: OptionType::Call,
        barrier_type: BarrierType::DownIn,
        payoff_type: BinaryBarrierPayoff::CashOrNothing { cash },
        settlement: BinaryBarrierSettlement::AtHit,
        spot,
        strike: T::zero(),
        barrier,
        rate,
        div_yield,
        vol,
        expiry,
    }
}

fn binary<T: Real>(spec: SingleBarrierBinarySpec<T>) -> T {
    AnalyticBinaryBarrierEngine
        .price_scalar(&spec)
        .unwrap_or_else(|_| T::from_f64(f64::NAN))
}

fn no_touch<T: Real>(spot: T, barrier: T, vol: T, expiry: T, rate: T, div_yield: T) -> T {
    binary(SingleBarrierBinarySpec {
        barrier_type: BarrierType::DownOut,
        settlement: BinaryBarrierSettlement::AtExpiry,
        ..down_binary(
            spot,
            barrier,
            vol,
            expiry,
            T::zero(),
            div_yield - rate,
            T::one(),
        )
    })
}

fn reflection_exponent<T: Real>(carry: T, vol: T) -> T {
    if vol.val() == 0. && carry.val() == 0. {
        T::zero()
    } else {
        (carry / vol) * 2. / vol
    }
}

// Carr & Chou (1997, JF) & Haug (2007, Ch. 4.17) Static Options Replication of
// Down-and-Out Call via Put-Call Symmetry (`Geometric Reflection Strike H^2 / K`) Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrChouPutCallSymmetryBarrierReplicationSpec<T: Real = f64> {
    pub spot_price_s0: T,
    pub strike_price_k: T,
    pub down_and_out_barrier_h: T,
    pub risk_free_rate_r: T,
    pub dividend_yield_q: T,
    pub volatility_sigma: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrChouPutCallSymmetryBarrierReplicationReport<T: Real = f64> {
    pub vanilla_call_at_k: T,
    pub reflected_put_strike_h2_over_k: T,
    pub symmetry_reflection_ratio_weight: T,
    pub static_reflected_put_hedge_cost: T,
    pub static_replicated_down_and_out_call: T,
    pub boundary_residual_at_barrier: T,
}

/// Reflected-put identity with swapped carry for K ≥ H. Below the wall,
/// the reported hedge cost includes the additional terminal payoff strip.
pub fn evaluate_carr_chou_put_call_symmetry_barrier_replication<T: Real>(
    spec: &CarrChouPutCallSymmetryBarrierReplicationSpec<T>,
) -> CarrChouPutCallSymmetryBarrierReplicationReport<T> {
    let (s, k, h) = (
        spec.spot_price_s0,
        spec.strike_price_k,
        spec.down_and_out_barrier_h,
    );
    let (r, q, v, t) = (
        spec.risk_free_rate_r,
        spec.dividend_yield_q,
        spec.volatility_sigma,
        spec.maturity_years_t,
    );
    let reflected = mul_ratio(h, h, k);
    let weight = if h.val() == s.val() && v.val() == 0. {
        k / h
    } else {
        (k / h) * (reflection_exponent(r - q, v) * log_ratio(h, s)).exp()
    };
    let (cost, value) = down_calls(s, k, h, v, t, r, q);
    let residual = black_scholes_price(h, k, v, t, r, q, true)
        - (k / h) * black_scholes_price(h, reflected, v, t, q, r, false);
    CarrChouPutCallSymmetryBarrierReplicationReport {
        vanilla_call_at_k: black_scholes_price(s, k, v, t, r, q, true),
        reflected_put_strike_h2_over_k: reflected,
        symmetry_reflection_ratio_weight: weight,
        static_reflected_put_hedge_cost: cost,
        static_replicated_down_and_out_call: value,
        boundary_residual_at_barrier: residual,
    }
}

// Conze & Viswanathan (1991, J. Finance, "Path Dependent Options: The Case of Lookback Options")
// & Haug (2007, Ch. 4.15.1) Fixed-Strike Lookback Call Option & Running-Maximum Excursion Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConzeViswanathanFixedStrikeLookbackSpec<T: Real = f64> {
    pub spot_price_s0: T,
    pub fixed_strike_k: T,
    pub risk_free_rate_r: T,
    pub dividend_yield_q: T,
    pub volatility_sigma: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConzeViswanathanFixedStrikeLookbackReport<T: Real = f64> {
    pub standard_european_call_value: T,
    pub maximum_excursion_reflection_premium: T,
    pub fixed_strike_lookback_call_value: T,
    /// Undefined (NaN) when the European call has zero value.
    pub lookback_to_european_call_multiplier: T,
    pub reflection_scale_exponent_lambda: T,
}

pub fn evaluate_conze_viswanathan_fixed_strike_lookback_excursion<T: Real>(
    spec: &ConzeViswanathanFixedStrikeLookbackSpec<T>,
) -> ConzeViswanathanFixedStrikeLookbackReport<T> {
    let (s, k) = (spec.spot_price_s0, spec.fixed_strike_k);
    let (r, q, v, t) = (
        spec.risk_free_rate_r,
        spec.dividend_yield_q,
        spec.volatility_sigma,
        spec.maturity_years_t,
    );
    let euro = black_scholes_price(s, k, v, t, r, q, true);
    let value = price_fixed_lookback_continuous(s, s, k, r, q, v, t, OptionType::Call);
    ConzeViswanathanFixedStrikeLookbackReport {
        standard_european_call_value: euro,
        maximum_excursion_reflection_premium: value - euro,
        fixed_strike_lookback_call_value: value,
        lookback_to_european_call_multiplier: if euro.val() == 0. {
            T::from_f64(f64::NAN)
        } else {
            value / euro
        },
        reflection_scale_exponent_lambda: reflection_exponent(r - q, v),
    }
}

// Broadie, Glasserman & Kou (1999, Finance and Stochastics 3(1), "Connecting Discrete and
// Continuous Path-Dependent Options", Theorem 3), Goldman, Sosin & Gatto (1979, JF 34(5)),
// & Haug (2007, The Complete Guide to Option Pricing Formulas, Ch. 4.16.4)
// Continuity-Corrected Discrete Floating-Strike Lookback Call Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BroadieGlassermanKouDiscreteLookbackSpec<T: Real = f64> {
    pub spot_price_s0: T,
    pub observed_running_minimum_m0: T,
    pub risk_free_rate_r: T,
    pub dividend_yield_q: T,
    pub volatility_sigma: T,
    pub discrete_monitoring_dates_n: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BroadieGlassermanKouDiscreteLookbackReport<T: Real = f64> {
    pub continuous_gsg_lookback_call_value: T,
    pub bgk_discrete_lookback_call_value: T,
    pub discrete_monitoring_price_discount: T,
    pub riemann_zeta_shift_factor: T,
    pub effective_shifted_minimum_m_eff: T,
}

pub fn evaluate_broadie_glasserman_kou_discrete_lookback_option<T: Real>(
    spec: &BroadieGlassermanKouDiscreteLookbackSpec<T>,
) -> BroadieGlassermanKouDiscreteLookbackReport<T> {
    let (s, m) = (spec.spot_price_s0, spec.observed_running_minimum_m0);
    let (r, q, v, t) = (
        spec.risk_free_rate_r,
        spec.dividend_yield_q,
        spec.volatility_sigma,
        spec.maturity_years_t,
    );
    let shift = crate::lookback::discrete_shift(v, t, spec.discrete_monitoring_dates_n);
    let c = crate::price_floating_lookback_continuous(s, m, r, q, v, t, OptionType::Call);
    let d =
        crate::lookback::floating_lookback_with_shift(s, m, r, q, v, t, OptionType::Call, shift);
    let factor = shift.deflator();
    BroadieGlassermanKouDiscreteLookbackReport {
        continuous_gsg_lookback_call_value: c,
        bgk_discrete_lookback_call_value: d,
        discrete_monitoring_price_discount: c - d,
        riemann_zeta_shift_factor: factor,
        effective_shifted_minimum_m_eff: m.min_val(s) * factor,
    }
}

// Rubinstein & Reiner (1991, Risk 4(8), "Breaking Down the Barriers"),
// Rich (1994, Journal of Derivatives 2(1)), & Haug (2007, The Complete Guide to Option
// Pricing Formulas, 2nd ed., Section 4.17.1)
// Down-and-Out Call with First-Passage Hit Rebate & In-Out Reflection Parity Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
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

#[derive(Debug, Clone, Copy, PartialEq)]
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
    let (s, k, h) = (
        spec.spot_price_s0,
        spec.strike_price_k,
        spec.lower_barrier_h,
    );
    let (r, q, v, t) = (
        spec.risk_free_rate_r,
        spec.dividend_yield_q,
        spec.volatility_sigma,
        spec.maturity_years_t,
    );
    let (inside, out) = down_calls(s, k, h, v, t, r, q);
    let rebate = binary(down_binary(
        s,
        h,
        v,
        t,
        r,
        q,
        spec.cash_rebate_at_hit_r_rebate,
    ));
    RubinsteinReinerDownAndOutCallRebateReport {
        vanilla_black_scholes_call_a: black_scholes_price(s, k, v, t, r, q, true),
        down_and_in_reflection_call_c: inside,
        pure_down_and_out_call_no_rebate: out,
        first_passage_hit_rebate_pv_f: rebate,
        total_down_and_out_call_with_rebate: out + rebate,
        barrier_to_spot_distance_ratio: (s - h) / s,
    }
}

// ============================================================================
// Hart & Ross (1994) & Haug (2007, Ch. 4.17.3) Soft Proportional Band Barrier Option
// ============================================================================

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
    let (s, k) = (spec.spot_price_s0, spec.strike_price_k);
    let (lo, hi) = (spec.lower_soft_barrier_l, spec.upper_soft_barrier_u);
    let (r, q, v, t) = (
        spec.risk_free_rate_r,
        spec.dividend_yield_q,
        spec.volatility_sigma,
        spec.maturity_years_t,
    );
    let vanilla = black_scholes_price(s, k, v, t, r, q, true);
    let inside = if v.val() == 0. || t.val() == 0. {
        let minimum = s.min_val(s * ((r - q) * t).exp());
        if minimum.val() <= lo.val() {
            vanilla
        } else if minimum.val() >= hi.val() {
            T::zero()
        } else {
            vanilla * ((hi - minimum) / (hi - lo))
        }
    } else {
        price_analytic_soft_barrier(&SoftBarrierSpec {
            option_type: OptionType::Call,
            barrier_type: BarrierType::DownIn,
            spot: s,
            strike: k,
            barrier_lo: lo,
            barrier_hi: hi,
            rate: r,
            div_yield: q,
            vol: v,
            expiry: t,
        })
        .unwrap_or_else(|_| T::from_f64(f64::NAN))
    };
    HartRossSoftBarrierAnalytics {
        european_vanilla_call_price: vanilla,
        soft_down_and_in_call_value: inside,
        effective_band_midpoint_barrier: lo + (hi - lo) * 0.5,
        soft_down_and_out_call_price: vanilla - inside,
    }
}

/// Input specification for the Hui (1996, *Applied Financial Economics* 6(4)) /
/// Reiner & Rubinstein (1991, *Risk* 4(9)) / Haug (2007, §4.19.1–§4.19.4) binary barrier
/// options (down-and-in cash-at-hit One-Touch vs. down-and-out cash-at-expiry No-Touch).
#[derive(Debug, Clone, Copy, PartialEq)]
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
#[derive(Debug, Clone, Copy, PartialEq)]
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

/// Evaluates the exact Reiner & Rubinstein (1991) / Hui (1996) / Haug (2007, §4.19.1–§4.19.4)
/// binary down-and-out No-Touch (cash-at-expiry), down-and-in One-Touch (cash-at-expiry), and
/// down-and-in One-Touch (cash-at-hit) options, satisfying exact discounted rebate conservation
/// $V_{\text{NT,exp}} + V_{\text{OT,exp}} \equiv K_{\text{cash}} e^{-r T}$ and early-hit discounting gain
/// $V_{\text{OT,hit}} > V_{\text{OT,exp}}$ for $r > 0$.
pub fn evaluate_hui_haug_one_touch_and_no_touch_binary_barrier<T: Real>(
    spec: &HuiHaugBinaryBarrierSpec<T>,
) -> HuiHaugBinaryBarrierAnalytics<T> {
    let (s, h) = (spec.spot_price_s0, spec.down_barrier_h);
    let (r, q, v, t) = (
        spec.risk_free_rate_r,
        spec.dividend_yield_q,
        spec.volatility_sigma,
        spec.maturity_years_t,
    );
    let hit = down_binary(s, h, v, t, r, q, spec.cash_rebate_k);
    let deferred = SingleBarrierBinarySpec {
        settlement: BinaryBarrierSettlement::AtExpiry,
        ..hit
    };
    HuiHaugBinaryBarrierAnalytics {
        risk_neutral_no_touch_probability: no_touch(s, h, v, t, r, q),
        cash_at_expiry_no_touch_value: binary(SingleBarrierBinarySpec {
            barrier_type: BarrierType::DownOut,
            ..deferred
        }),
        cash_at_expiry_one_touch_value: binary(deferred),
        cash_at_hit_one_touch_value: binary(hit),
    }
}

/// Continuous-average call and Geman & Yor (1993, *Mathematical Finance* 3(4),
/// "Bessel Processes, Asian Options, and Perpetuities") Bessel diagnostics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GemanYorBesselLaplaceAsianSpec<T: Real> {
    /// Initial underlying spot price $S_0 > 0$.
    pub spot_price_s0: T,
    /// Arithmetic Asian strike price $K \ge 0$.
    pub strike_price_k: T,
    /// Risk-free interest rate $r$.
    pub risk_free_rate_r: T,
    /// Continuous dividend yield $q$.
    pub dividend_yield_q: T,
    /// Underlying asset volatility $\sigma \ge 0$.
    pub volatility_sigma: T,
    /// Option maturity in years $T \ge 0$.
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_geman_yor_bessel_laplace_asian_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GemanYorBesselLaplaceAsianAnalytics<T: Real> {
    /// Geman-Yor normalized Bessel clock maturity $h = \frac{1}{4}\sigma^2 T$.
    pub bessel_normalized_maturity_h: T,
    /// Geman-Yor normalized Bessel drift index $\nu = \frac{2(r - q)}{\sigma^2} - 1$.
    pub bessel_drift_index_nu: T,
    /// Geman-Yor normalized strike parameter $k_{\text{GY}} = h \cdot K / S_0$.
    pub bessel_normalized_strike_k_gy: T,
    /// Continuous arithmetic Asian call value $C_{\text{GY}}(S_0, K, T)$.
    pub geman_yor_asian_call_price: T,
}

/// Geman–Yor Bessel clock, drift and normalized strike for a continuously
/// averaged call. The price uses Večer's one-dimensional PDE. At zero
/// volatility the drift index tends to signed infinity for nonzero carry.
pub fn evaluate_geman_yor_bessel_laplace_asian_option<T: Real>(
    spec: &GemanYorBesselLaplaceAsianSpec<T>,
) -> GemanYorBesselLaplaceAsianAnalytics<T> {
    let s0 = spec.spot_price_s0;
    let k = spec.strike_price_k;
    let r = spec.risk_free_rate_r;
    let q = spec.dividend_yield_q;
    let sigma = spec.volatility_sigma;
    let t = spec.maturity_years_t;
    let variance = sigma * sigma;
    let h_gy = variance * t * 0.25;
    let b = r - q;
    let nu_gy = if sigma.val() != 0. {
        (b / sigma) * 2. / sigma - 1.
    } else if b.val() == 0. {
        -T::one()
    } else {
        T::from_f64(f64::INFINITY.copysign(b.val()))
    };
    let k_gy = h_gy * (k / s0);
    let call_price = ql_mc::ql_pde::price_vecer_continuous_call(s0, k, r, q, sigma, t)
        .unwrap_or_else(|_| T::from_f64(f64::NAN));
    GemanYorBesselLaplaceAsianAnalytics {
        bessel_normalized_maturity_h: h_gy,
        bessel_drift_index_nu: nu_gy,
        bessel_normalized_strike_k_gy: k_gy,
        geman_yor_asian_call_price: call_price,
    }
}

/// Specification for the Peskir (2005, *Annals of Probability* 33(2),
/// 702–737; *Stochastic Models* 1998) optimal stopping of the maximum process
/// and local-time-on-curves free-boundary valuation of perpetual / Russian
/// lookback options with running maximum $M_t = \sup_{0\le u\le t} S_u$.
#[derive(Debug, Clone, Copy, PartialEq)]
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
#[derive(Debug, Clone, Copy, PartialEq)]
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
    let x = crate::lookback::perpetual_maximum(
        spec.spot_price,
        spec.running_maximum,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.volatility,
    );
    PeskirMaximumProcessLookbackAnalytics {
        optimal_stopping_ratio: x.ratio,
        free_boundary_trigger_price: x.boundary,
        maximum_process_option_value: x.value,
        maximum_process_delta_m: x.delta_max,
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
    /// Static short OTM put hedge ratio $w_{\text{put}}$.
    pub static_put_hedge_weight: T,
    /// Static-replication down-and-out call value $V_{\text{DOC}}^{\text{static}}$.
    pub static_replication_doc_price: T,
    /// Absolute residual at the wall for the current time to expiry.
    pub carry_skew_boundary_leakage: T,
    /// Static-replication down-and-out call prices across spot multiples `[1.04 B, 1.12 B, 1.20 B, 1.30 B]`.
    pub spot_ladder_doc_prices: [T; 4],
}

/// Carr, Ellis & Gupta (1998) one-year static hedge, with no dividends.
/// Exact at zero carry under put-call symmetry. The skew scenario marks
/// the reflected put at σ[1−ξ log(K/B)/4] and reports the boundary mismatch.
///
/// Reference: Carr, P., Ellis, K. & Gupta, V. (1998), *"Static Hedging of Exotic Options"*,
/// *Journal of Finance* 53(3), 1165–1190.
#[inline]
pub fn evaluate_carr_ellis_gupta_static_barrier_hedge<T: Real>(
    cfg: &CarrEllisGuptaStaticHedgeConfig<T>,
) -> CarrEllisGuptaStaticHedgeReport<T> {
    let (s, k, b) = (cfg.spot, cfg.strike, cfg.lower_barrier);
    let (v, r) = (cfg.volatility, cfg.risk_free_rate);
    let reflected = mul_ratio(b, b, k);
    let weight = k / b;
    let put_vol = v * (T::one() - cfg.smile_skew_parameter * log_ratio(k, b) * 0.25);
    let call = |spot| black_scholes_price(spot, k, v, T::one(), r, T::zero(), true);
    let hedge = |spot| {
        call(spot)
            - weight * black_scholes_price(spot, reflected, put_vol, T::one(), r, T::zero(), false)
    };
    CarrEllisGuptaStaticHedgeReport {
        vanilla_call_price: call(s),
        reflected_put_strike: reflected,
        static_put_hedge_weight: weight,
        static_replication_doc_price: hedge(s),
        carry_skew_boundary_leakage: hedge(b).abs(),
        spot_ladder_doc_prices: [1.04, 1.12, 1.20, 1.30].map(|m| hedge(b * m)),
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
    /// Fixed Asian option strike $K \ge 0$.
    pub fixed_strike: T,
    /// Underlying asset volatility $\sigma \ge 0$.
    pub volatility: T,
    /// Continuous risk-free interest rate $r$.
    pub risk_free_rate: T,
    /// Averaging horizon / option maturity $T \ge 0$ (years).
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
#[inline(always)]
pub fn evaluate_vecer_tradable_account_asian_option<T: Real>(
    cfg: &VecerUnifiedAsianPdeConfig<T>,
) -> VecerUnifiedAsianPdeReport<T> {
    use ql_math::ou_moments::{decay_moment2, decay_ratio};
    let s0 = cfg.spot_price;
    let k = cfg.fixed_strike;
    let r = cfg.risk_free_rate;
    let sigma = cfg.volatility;
    let tau = cfg.maturity_years;
    let rt = r * tau;
    let initial_stock_trading_weight_q0 = decay_ratio(rt);
    let initial_self_financing_state_z0 = if rt.val().abs() < 0.5 {
        (-rt).exp() * (s0.mul_add(rt * decay_moment2(-rt), s0 - k) / s0)
    } else {
        initial_stock_trading_weight_q0 - (-rt).exp() * (k / s0)
    };
    // Under the stock numeraire Z is a martingale and
    // d Var(Z)/dt = sigma² [Var(Z) + (Z0 - q(t))²].
    let w = sigma * sigma * tau;
    let rule = ql_math::quadrature::gauss_legendre(16);
    // Keep exp(w u) resolved through the finite range of the second moment.
    let intervals = ((w.val() + 2. * rt.val().abs()) / 8.)
        .ceil()
        .clamp(1., 128.) as usize;
    let half_step = 0.5 / intervals as f64;
    let mut integral = T::zero();
    for i in 0..intervals {
        for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
            let u = ((2 * i + 1) as f64 + node) * half_step;
            let delta = initial_self_financing_state_z0 - decay_ratio(rt * u) * u;
            integral += (w * u).exp() * delta * delta * (weight * half_step);
        }
    }
    let effective_terminal_state_variance = w * integral;
    let vecer_pde_asian_call_price =
        ql_mc::ql_pde::price_vecer_continuous_call(s0, k, r, T::zero(), sigma, tau)
            .unwrap_or_else(|_| T::from_f64(f64::NAN));
    VecerUnifiedAsianPdeReport {
        initial_self_financing_state_z0,
        effective_terminal_state_variance,
        vecer_pde_asian_call_price,
        initial_stock_trading_weight_q0,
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
    /// Level coordinate of the joint law. The unconditional marginals integrate it out.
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
    /// Example score of `100 expm1(E[M]) (1 + 0.08 fθ)`, where
    /// the location-density weight is a scenario assumption in years.
    pub shepp_russian_location_claim_value: S,
    /// Drift tilt asymmetry ratio `P(theta_max > T/2) / P(theta_max < T/2)`.
    pub drift_location_tilt_ratio: S,
}

/// Evaluates the Shepp (1979) joint maximum-and-location density and drifted
/// Brownian maximum. The example weights these marginals separately.
#[inline]
pub fn evaluate_shepp_maximum_location_joint_density_claim<S: Real>(
    spec: &SheppMaximumLocationBarrierSpec<S>,
) -> SheppMaximumLocationBarrierMetrics<S> {
    let (t, theta) = (spec.horizon_years, spec.attainment_time_years);
    let (mu, sigma) = (spec.log_price_drift, spec.volatility_sigma);
    let root = t.sqrt();
    let z = mu / sigma * root;
    // Integrating Shepp's joint density over the maximum and endpoint
    // produces a product of two first positive normal moments.
    let moment = |x: S| ql_vol::bachelier_price(x, S::zero(), S::one(), S::one(), S::one(), true);
    let (a, b) = (theta.sqrt(), (t - theta).sqrt());
    let density = moment(z * (a / root)) * moment(-z * (b / root)) * 2. / (a * b);
    let average = if z.val().abs() < 0.01 {
        let w = z * z;
        (S::one() + w * (S::from_f64(-1. / 6.) + w * (S::from_f64(1. / 40.) - w / 336.)))
            / std::f64::consts::TAU.sqrt()
    } else {
        (z * std::f64::consts::FRAC_1_SQRT_2).erf() / (z * 2.)
    };
    let expected = sigma * root * (moment(z) + average);
    // θ = T sin²(u) cancels both arcsine endpoint singularities.
    // Time reversal exchanges the two halves when the drift changes sign.
    let positive = z.val() >= 0.;
    let x = if positive { z } else { -z };
    let rule = ql_math::quadrature::gauss_legendre(16);
    let panels = (x.val().powi(2) / 32.).ceil().clamp(1., 128.) as usize;
    let du = std::f64::consts::FRAC_PI_4 / panels as f64;
    let mut early = S::zero();
    for i in 0..panels {
        for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
            let (s, c) = ((i as f64 + (node + 1.) * 0.5) * du).sin_cos();
            early += moment(x * s) * moment(-x * c) * (weight * 2. * du);
        }
    }
    let late = S::one() - early;
    SheppMaximumLocationBarrierMetrics {
        maximum_location_density: density,
        expected_running_maximum: expected,
        shepp_russian_location_claim_value: expected.exp_m1() * 100. * (S::one() + density * 0.08),
        drift_location_tilt_ratio: if positive { late / early } else { early / late },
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
    let (s, k, b) = (spec.spot_price, spec.strike_price, spec.lower_barrier);
    let (v, r) = (spec.volatility, spec.risk_free_rate);
    let (inside, out) = down_calls(s, k, b, v, S::one(), r, S::zero());
    BuchenImageOperatorBarrierMetrics {
        buchen_image_reflection_weight: ((reflection_exponent(r, v) - 1.) * log_ratio(b, s)).exp(),
        reflected_image_spot: mul_ratio(b, b, s),
        down_and_in_image_call_value: inside,
        down_and_out_call_value: out,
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

/// Evaluates the Kwok, Wu & Yu (1998) two-asset external down-and-out call option.
#[inline]
pub fn evaluate_kwok_wu_yu_external_barrier_option<S: Real>(
    spec: &KwokWuYuExternalBarrierSpec<S>,
) -> KwokWuYuExternalBarrierMetrics<S> {
    let (s, k, h) = (
        spec.payoff_spot,
        spec.payoff_strike,
        spec.external_lower_barrier,
    );
    let (s2, v, w, t) = (
        spec.barrier_asset_spot,
        spec.payoff_volatility,
        spec.barrier_asset_volatility,
        spec.maturity,
    );
    let (r, q1, q2) = (
        spec.risk_free_rate,
        spec.payoff_dividend_yield,
        spec.barrier_dividend_yield,
    );
    let vanilla = black_scholes_price(s, k, v, t, r, q1, true);
    let survival = no_touch(s2, h, w, t, r, q2);
    let value = if v.val() == 0. || w.val() == 0. || t.val() == 0. {
        vanilla * survival
    } else {
        price_two_asset_barrier(&TwoAssetBarrierSpec {
            option_type: OptionType::Call,
            barrier_type: BarrierType::DownOut,
            spot1: s,
            spot2: s2,
            strike: k,
            barrier: h,
            rate: r,
            div_yield1: q1,
            div_yield2: q2,
            vol1: v,
            vol2: w,
            correlation: spec.cross_asset_correlation,
            expiry: t,
        })
        .unwrap_or_else(|_| S::from_f64(f64::NAN))
    };
    KwokWuYuExternalBarrierMetrics {
        vanilla_call_price: vanilla,
        external_barrier_survival_prob: survival,
        external_down_and_out_call_price: value,
        external_knock_out_discount: vanilla - value,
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
#[inline]
pub fn evaluate_he_keirstead_rebholz_double_lookback_barrier<S: Real>(
    spec: &HeKeirsteadRebholzLookbackSpec<S>,
) -> HeKeirsteadRebholzLookbackMetrics<S> {
    let s = spec.spot_price;
    let (hi, lo) = (
        spec.current_running_max.max_val(s),
        spec.current_running_min.min_val(s),
    );
    let (r, q, v, t) = (
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.volatility,
        spec.maturity_years,
    );
    let gain = price_fixed_lookback_continuous(s, hi, hi, r, q, v, t, OptionType::Call);
    let loss = price_fixed_lookback_continuous(s, lo, lo, r, q, v, t, OptionType::Put);
    let df = (-r * t).exp();
    HeKeirsteadRebholzLookbackMetrics {
        expected_discounted_maximum: hi * df + gain,
        expected_discounted_minimum: lo * df - loss,
        double_lookback_range_price: (hi - lo) * df + gain + loss,
        corridor_survival_probability: corridor_cash(
            corridor(s, lo * 0.8, hi * 1.25, r, q, v, t),
            false,
        ),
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
#[inline]
pub fn evaluate_buchen_konstandatos_method_of_images_barrier<S: Real>(
    spec: &BuchenKonstandatosImagesSpec<S>,
) -> BuchenKonstandatosImagesMetrics<S> {
    let (s, k, l, u) = (
        spec.spot_price,
        spec.strike_price,
        spec.lower_barrier,
        spec.upper_barrier,
    );
    let (r, v, t) = (spec.risk_free_rate, spec.volatility, spec.maturity_years);
    let c = corridor(s, l, u, r, S::zero(), v, t);
    // Report the first two reflected densities restricted to the payoff
    // interval. The price also includes repeated reflections.
    let image = |wall| {
        if v.val() == 0. || t.val() == 0. || k.val() >= u.val() {
            return S::zero();
        }
        let width = v * t.sqrt();
        let offset = log_ratio(wall, s) / width;
        let low = log_ratio(k.max_val(l), s) / width;
        let high = log_ratio(u, s) / width;
        let mass = |d: S| {
            let z = d + offset * 2.;
            crate::digital_american::exp_power_times_norm_cdf_diff(
                d * offset * 2.,
                z - low,
                z - high,
            )
        };
        let drift = r * t / width;
        s * mass(drift + width * 0.5) - k * (-r * t).exp() * mass(drift - width * 0.5)
    };
    BuchenKonstandatosImagesMetrics {
        vanilla_call_value: black_scholes_price(s, k, v, t, r, S::zero(), true),
        lower_barrier_image_correction: image(l),
        upper_barrier_image_correction: image(u),
        double_knockout_call_price: corridor_call(c, k),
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
#[inline]
pub fn evaluate_rich_mathematical_foundations_barrier_rebate_option<S: Real>(
    spec: &RichBarrierRebateOptionSpec<S>,
) -> RichBarrierRebateOptionMetrics<S> {
    let report = evaluate_rubinstein_reiner_down_and_out_call_with_rebate(
        &RubinsteinReinerDownAndOutCallRebateSpec {
            spot_price_s0: spec.spot_price,
            strike_price_k: spec.strike_price,
            lower_barrier_h: spec.lower_barrier,
            cash_rebate_at_hit_r_rebate: spec.knock_out_cash_rebate,
            risk_free_rate_r: spec.risk_free_rate,
            dividend_yield_q: S::zero(),
            volatility_sigma: spec.volatility,
            maturity_years_t: spec.maturity_years,
        },
    );
    RichBarrierRebateOptionMetrics {
        zero_rebate_down_and_out_call: report.pure_down_and_out_call_no_rebate,
        first_passage_rebate_present_value: report.first_passage_hit_rebate_pv_f,
        implied_down_and_in_call: report.down_and_in_reflection_call_c,
        total_barrier_rebate_option_value: report.total_down_and_out_call_with_rebate,
    }
}
