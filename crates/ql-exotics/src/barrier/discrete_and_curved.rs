use super::{
    BarrierOptionSpec, BarrierType, MonitoringFrequency, OptionType, price_barrier_option,
};
use crate::digital_american::touch_probability;
use ql_ad::Real;
use ql_math::{normal_cdf_increment, normal_mills_ratio_ad, scaled_math::log_ratio};
use ql_vol::black_scholes_price;

pub(super) fn upper_bridge<T: Real>(start: T, end: T, wall: T, vol: T, t: T) -> (T, T) {
    if start.val() >= wall.val() || end.val() >= wall.val() {
        return (T::one(), T::zero());
    }
    if vol.val() == 0. || t.val() == 0. {
        return (T::zero(), T::one());
    }
    let width = vol * t.sqrt();
    let x = log_ratio(wall, start) / width;
    let y = log_ratio(wall, end) / width;
    let exponent = -x * y * 2.;
    (exponent.exp(), -exponent.exp_m1())
}

pub(super) fn continuous_call<T: Real>(
    spot: T,
    strike: T,
    barrier: T,
    vol: T,
    expiry: T,
    rate: T,
    barrier_type: BarrierType,
) -> T {
    price_barrier_option(&BarrierOptionSpec {
        option_type: OptionType::Call,
        barrier_type,
        spot,
        strike,
        barrier,
        rebate: T::zero(),
        vol,
        expiry,
        rate,
        div_yield: T::zero(),
        monitoring: MonitoringFrequency::Continuous,
    })
}

fn exponential_wall<T: Real>(
    spot: T,
    strike: T,
    wall: T,
    growth: T,
    vol: T,
    expiry: T,
    rate: T,
) -> KunitomoIkedaCurvedBarrierAnalytics<T> {
    evaluate_kunitomo_ikeda_curved_exponential_barrier_option(&KunitomoIkedaCurvedBarrierSpec {
        spot_price_s0: spot,
        strike_price_k: strike,
        initial_down_barrier_h0: wall,
        barrier_curvature_rate_delta_h: growth,
        risk_free_rate_r: rate,
        dividend_yield_q: T::zero(),
        volatility_sigma: vol,
        maturity_years_t: expiry,
    })
}

/// Specification for the Broadie–Glasserman–Kou (1997) discrete-monitoring barrier continuity
/// correction engine.
///
/// Reference: Broadie, Glasserman & Kou (1997, *Mathematical Finance* 7(4), "A Continuity
/// Correction for Discrete Barrier Options"), Haug (2007, Ch. 4.17.6).
#[derive(Debug, Clone, Copy, PartialEq)]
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
#[derive(Debug, Clone, Copy, PartialEq)]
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
    let prices = ql_models::evaluate_broadie_glasserman_kou_discrete_barrier_lookback(
        &ql_models::BroadieGlassermanKouDiscreteBarrierSpec {
            spot_price: spec.spot_price_s0,
            strike_price: spec.strike_price_k,
            down_barrier_h: spec.contractual_down_barrier_h,
            risk_free_rate: spec.risk_free_rate_r,
            dividend_yield: spec.dividend_yield_q,
            volatility: spec.volatility_sigma,
            maturity_years: spec.maturity_years_t,
            monitoring_steps_m: spec.discrete_monitoring_dates_m,
        },
    );
    BroadieGlassermanKouDiscreteBarrierAnalytics {
        bgk_shifted_effective_barrier: prices.shifted_effective_barrier,
        continuous_down_and_out_call_price: prices.continuous_down_and_out_call,
        bgk_discrete_down_and_out_call_price: prices.discrete_bgk_down_and_out_call,
        discrete_monitoring_survival_premium: prices.continuity_correction_price_uplift,
    }
}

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
/// At zero volatility only the singular exponent diagnostic retains
/// the legacy volatility of 1e-4. Cash values follow deterministic paths.
pub fn evaluate_kunitomo_ikeda_curved_exponential_barrier_option<T: Real>(
    spec: &KunitomoIkedaCurvedBarrierSpec<T>,
) -> KunitomoIkedaCurvedBarrierAnalytics<T> {
    let t = spec.maturity_years_t.max_val(T::zero());
    let sig = spec.volatility_sigma.max_val(T::zero());
    let delta = spec.barrier_curvature_rate_delta_h;
    let r = spec.risk_free_rate_r;
    let q = spec.dividend_yield_q;
    let diagnostic_vol = if sig.val() == 0. {
        T::from_f64(1e-4)
    } else {
        sig
    };
    let lam_h = (r - q - delta) / diagnostic_vol / diagnostic_vol - 0.5;

    let h = spec.initial_down_barrier_h0;
    let k = spec.strike_price_k;
    let terminal = h * (delta * t).exp();
    // Y(t) = S(t) exp(-anchor t) flattens the reference barrier.
    // The payoff's exp(anchor T) cancels the discount change.
    // Above H(T) the remaining dependence on curvature is an exponential
    // tilt of the bridge crossing weight. For falling barriers choose an
    // anchor that keeps the transformed strike at max(K,H).
    let can_tilt = t.val() > 0. && h.val() > 0. && spec.spot_price_s0 > h && k >= terminal;
    let (anchor, strike) = if can_tilt && delta.val() < 0. {
        if k >= h {
            (T::zero(), k)
        } else {
            (ql_math::scaled_math::log_ratio(k, h) / t, h)
        }
    } else {
        let anchor = if can_tilt {
            T::from_f64(delta.val())
        } else {
            delta
        };
        (anchor, k * (-anchor * t).exp())
    };
    let hit = BarrierOptionSpec {
        option_type: OptionType::Call,
        barrier_type: BarrierType::DownIn,
        spot: spec.spot_price_s0,
        strike,
        barrier: h,
        rebate: T::zero(),
        rate: r - anchor,
        div_yield: q,
        vol: sig,
        expiry: t,
        monitoring: MonitoringFrequency::Continuous,
    };
    let base_hit = price_barrier_option(&hit);
    let (reflection, change) = if !can_tilt || sig.val() == 0. {
        (base_hit, T::zero())
    } else {
        let distance = ql_math::scaled_math::log_ratio(hit.spot, h);
        let shift = (delta - anchor) * (distance * 2.);
        if shift.val() == 0. {
            // Exact second-order lift at the anchor. Scale the cash first
            // so that a tiny sigma never multiplies a zero hit by infinity.
            let first = base_hit * shift / sig / sig;
            let change = first + first * shift / sig / sig * 0.5;
            (base_hit + change, change)
        } else if !(shift.val() / sig.val() / sig.val()).is_finite() {
            (T::zero(), -base_hit)
        } else {
            let tilt = shift / sig / sig;
            if tilt.val() < -700. && base_hit.val() > 0. {
                let hit = (base_hit.ln() + tilt).exp();
                (hit, hit - base_hit)
            } else {
                (base_hit * tilt.exp(), base_hit * tilt.exp_m1())
            }
        }
    };
    let vanilla = ql_vol::black_scholes_price(hit.spot, spec.strike_price_k, sig, t, r, q, true);
    let out = if reflection.val() <= vanilla.val() * 0.5 {
        vanilla - reflection
    } else {
        price_barrier_option(&BarrierOptionSpec {
            barrier_type: BarrierType::DownOut,
            ..hit
        }) - change
    };

    KunitomoIkedaCurvedBarrierAnalytics {
        terminal_curved_barrier_level: terminal,
        barrier_curvature_reflection_exponent: lam_h,
        curved_barrier_knockout_discount: reflection,
        kunitomo_ikeda_down_and_out_call_price: out,
    }
}

/// Input specification for the Chesney, Jeanblanc-Picqué & Yor (1997, *Advances in
/// Applied Probability* 29(1)) & Hugonnier (1999) Parisian down-and-out call option
/// where knock-out requires a continuous excursion below $H$ of duration $D_{\text{excur}} > 0$.
#[derive(Debug, Clone, Copy, PartialEq)]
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
#[derive(Debug, Clone, Copy, PartialEq)]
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

/// Approximates a consecutive excursion window by shifting the continuous
/// lower barrier to $H \exp(-\sigma \sqrt{\pi D / 2})$. At zero window the
/// two continuous prices coincide.
pub fn evaluate_chesney_jeanblanc_yor_parisian_excursion_barrier_call<T: Real>(
    spec: &ChesneyJeanblancYorParisianBarrierSpec<T>,
) -> ChesneyJeanblancYorParisianBarrierAnalytics<T> {
    let contract = BarrierOptionSpec {
        option_type: OptionType::Call,
        barrier_type: BarrierType::DownOut,
        spot: spec.spot_price_s0,
        strike: spec.strike_k,
        barrier: spec.down_barrier_h,
        rebate: T::zero(),
        rate: spec.risk_free_rate_r,
        div_yield: spec.dividend_yield_q,
        vol: spec.volatility_sigma,
        expiry: spec.maturity_years_t,
        monitoring: MonitoringFrequency::Continuous,
    };
    let continuous = price_barrier_option(&contract);
    let window = spec.excursion_window_years_d;
    let (shifted, parisian) = if window.val() == 0. {
        (contract.barrier, continuous)
    } else {
        let shifted =
            contract.barrier * (-contract.vol * window.sqrt() * 1.253_314_137_315_500_3).exp();
        let parisian = price_barrier_option(&BarrierOptionSpec {
            barrier: shifted,
            ..contract
        });
        (shifted, parisian)
    };

    ChesneyJeanblancYorParisianBarrierAnalytics {
        instantaneous_down_and_out_call: continuous,
        effective_parisian_shifted_barrier: shifted,
        parisian_excursion_survival_premium: parisian - continuous,
        parisian_down_and_out_call_value: parisian,
    }
}

/// Input specification for the Broadie, Glasserman & Kou (1997, *Mathematical Finance* 7(4),
/// *"A Continuity Correction for Discrete Barrier Options"*) discrete down-and-out call
/// continuity correction ($\beta = -\zeta(1/2)/\sqrt{2\pi} \approx 0.5826$) engine.
#[derive(Debug, Clone, Copy, PartialEq)]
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
#[derive(Debug, Clone, Copy, PartialEq)]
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

/// Evaluates Theorem 1 of Broadie, Glasserman & Kou (1997): shifting the lower knock-out
/// barrier $H \mapsto H_{\text{adj}} = H \exp(-\beta_{\text{BGK}}\sigma\sqrt{T/M})$ with
/// $\beta_{\text{BGK}} = -\zeta(1/2)/\sqrt{2\pi} \approx 0.5825971579$ prices the $M$-date
/// discretely monitored down-and-out call to $O(M^{-1})$ accuracy.
pub fn evaluate_broadie_glasserman_kou_discrete_barrier_call<T: Real>(
    spec: &BroadieGlassermanKouDiscreteBarrierCallSpec<T>,
) -> BroadieGlassermanKouDiscreteBarrierCallAnalytics<T> {
    let prices = evaluate_broadie_glasserman_kou_discrete_barrier_continuity_correction(
        &BroadieGlassermanKouDiscreteBarrierSpec {
            spot_price_s0: spec.spot_price_s0,
            strike_price_k: spec.strike_price_k,
            contractual_down_barrier_h: spec.lower_barrier_h,
            discrete_monitoring_dates_m: spec.monitoring_intervals_m,
            risk_free_rate_r: spec.risk_free_rate_r,
            dividend_yield_q: T::zero(),
            volatility_sigma: spec.volatility_sigma,
            maturity_years_t: spec.maturity_years_t,
        },
    );
    BroadieGlassermanKouDiscreteBarrierCallAnalytics {
        shifted_discrete_barrier_h_adj: prices.bgk_shifted_effective_barrier,
        continuous_down_and_out_call: prices.continuous_down_and_out_call_price,
        discrete_bgk_down_and_out_call: prices.bgk_discrete_down_and_out_call_price,
        discrete_monitoring_price_pickup: prices.discrete_monitoring_survival_premium,
    }
}

/// Input specification for the Linetsky (1999, *Finance and Stochastics* 3(2),
/// "Step Options") Proportional Occupation-Time Killing-Rate Step-Barrier
/// Option engine.
#[derive(Debug, Clone, Copy, PartialEq)]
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
#[derive(Debug, Clone, Copy, PartialEq)]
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

// Linetsky, Steps to the Barrier (7)–(12), in log standard deviations.
// Between the first and last visit to the wall the bridge occupation
// fraction is uniform. Integrating its exponential gives decay_ratio.
fn step_occupation<T: Real>(spec: &LinetskyStepBarrierOccupationSpec<T>, loss: bool) -> T {
    use crate::digital_american::exp_power_times_norm_cdf;
    use ql_math::{
        gauss_kronrod_integrate,
        ou_moments::{decay_moment2, decay_ratio},
    };
    let (s, k, h) = (
        spec.spot_price_s0,
        spec.strike_price_k,
        spec.lower_step_barrier_h,
    );
    let time = spec.maturity_years_t;
    let width = spec.volatility_sigma * time.sqrt();
    let x = log_ratio(s, h) / width;
    let strike = log_ratio(k, h) / width;
    let r = spec.risk_free_rate_r * time;
    let kill = spec.occupation_killing_rate_rho * time;
    let m = r / width - width * 0.5;
    let below = x.val() < 0.;
    let eps = 2e-12 * s.val().max(h.val());
    let integrate = |end_below: bool, offset: T, first: T, log_density: T| {
        let sign = if end_below { -1. } else { 1. };
        let log_scale = log_density - r - m * (x + m * 0.5);
        let remaining = T::one() - first;
        let integrand = |theta: f64| {
            // u is the combined duration of the first and final passages
            // on a common side, or just the final passage on a side change.
            let (si, co) = theta.sin_cos();
            let root = remaining.sqrt() * si;
            let u = root * root;
            let bridge = kill * remaining * (co * co);
            let mut fixed = if below { first } else { T::zero() };
            if end_below {
                fixed += u;
            }
            let rate = kill * fixed;
            let weight = if loss {
                -(-rate).exp_m1() + (-rate).exp() * bridge * decay_moment2(bridge)
            } else {
                (-rate).exp() * decay_ratio(bridge)
            };
            // Integrate the final first-passage density against the payoff.
            // At the strike the two endpoint density terms cancel exactly.
            let leg = |c: T| {
                let power = log_scale + c * (c * u * 0.5 - offset);
                let tail = |y| exp_power_times_norm_cdf(power, c * root - (offset + y) / root);
                c * if end_below {
                    tail(T::zero()) - tail(-strike)
                } else {
                    tail(strike.max_val(T::zero()))
                }
            };
            let mut payoff = root * (h * leg((m + width) * sign) - k * leg(m * sign));
            if k.val() < h.val() {
                let z = offset / root;
                payoff += (h - k) * (log_scale - z * z * 0.5).exp() / std::f64::consts::TAU.sqrt();
            }
            payoff * weight * std::f64::consts::FRAC_2_PI.sqrt()
        };
        gauss_kronrod_integrate(integrand, 0., std::f64::consts::FRAC_PI_2, eps, 4096)
            .unwrap_or_else(|_| T::from_f64(f64::NAN))
    };
    let side = |negative: bool| {
        if below == negative || x.val() == 0. {
            return integrate(negative, if below { -x } else { x }, T::zero(), T::zero());
        }
        // Opposite sides: condition on the first passage from the initial
        // point. Its density becomes twice a normal density under z=|x|/√t.
        gauss_kronrod_integrate(
            |u| {
                let z = x.abs() + u * u;
                let root = x / z;
                integrate(negative, T::zero(), root * root, -z * z * 0.5)
                    * (std::f64::consts::FRAC_2_PI.sqrt() * 2. * u)
            },
            0.,
            12_f64.sqrt(),
            eps * 8.,
            4096,
        )
        .unwrap_or_else(|_| T::from_f64(f64::NAN))
    };
    let mut result = side(false);
    if k.val() < h.val() {
        result += side(true);
        if below {
            let up = continuous_call(
                s,
                k,
                h,
                spec.volatility_sigma,
                time,
                spec.risk_free_rate_r,
                BarrierType::UpOut,
            );
            result += up
                * if loss {
                    -(-kill).exp_m1()
                } else {
                    (-kill).exp()
                };
        }
    }
    result
}

/// Evaluates the Linetsky (1999, *Finance and Stochastics* 3(2)) proportional
/// occupation-time step-barrier option $e^{-rT}\mathbb{E}^{\mathbb{Q}}[e^{-\rho_{\text{kill}}\Gamma_T^-}(S_T - K)^+]$
/// smoothly interpolating between the vanilla call and hard knock-out call.
pub fn evaluate_linetsky_occupation_time_step_barrier_option<T: Real>(
    spec: &LinetskyStepBarrierOccupationSpec<T>,
) -> LinetskyStepBarrierOccupationAnalytics<T> {
    let (s, k, h) = (
        spec.spot_price_s0,
        spec.strike_price_k,
        spec.lower_step_barrier_h,
    );
    let (r, v, t) = (
        spec.risk_free_rate_r,
        spec.volatility_sigma,
        spec.maturity_years_t,
    );
    let kill = spec.occupation_killing_rate_rho * t;
    let vanilla = black_scholes_price(s, k, v, t, r, T::zero(), true);
    let hard = continuous_call(s, k, h, v, t, r, BarrierType::DownOut);
    let (value, attenuation) = if v.val() == 0. || t.val() == 0. {
        let start = log_ratio(s, h);
        let end = start + r * t;
        let fraction = match (start.val() < 0., end.val() < 0.) {
            (false, false) => T::zero(),
            (true, true) => T::one(),
            (true, false) => start / (start - end),
            (false, true) => end / (end - start),
        };
        (
            vanilla * (-kill * fraction).exp(),
            -(-kill * fraction).exp_m1(),
        )
    } else {
        let loss = kill.val() < 1. || s.val() == h.val();
        let delta = step_occupation(spec, loss);
        let affected = vanilla - hard;
        let value = if loss { vanilla - delta } else { hard + delta };
        let scale = if affected.val() == 0. {
            T::zero()
        } else if loss {
            delta / affected
        } else {
            T::one() - delta / affected
        };
        (value, scale)
    };
    LinetskyStepBarrierOccupationAnalytics {
        vanilla_call_upper_bound: vanilla,
        hard_knockout_call_lower_bound: hard,
        occupation_killing_attenuation_factor: attenuation,
        step_barrier_down_and_out_call: value,
    }
}

/// Input specification for the Baldi, Caramellino & Iabichino (1999, *Finance
/// and Stochastics* 3(4), 381–409, "Pricing General Barrier Options: A
/// Numerical Approach Using Sharp Large Deviations") Freidlin–Wentzell Action
/// Functional Curved-Barrier Bridge Exit Model.
#[derive(Debug, Clone, Copy, PartialEq)]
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
#[derive(Debug, Clone, Copy, PartialEq)]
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
/// state-dependent diffusions. This local scenario multiplies the linear
/// action by 1 + κ Δt (d₀+d₁)/2.
#[inline]
pub fn evaluate_baldi_caramellino_iabichino_sharp_large_deviations_barrier<T: Real>(
    spec: &BaldiCaramellinoIabichinoLargeDeviationsBarrierSpec<T>,
) -> BaldiCaramellinoIabichinoLargeDeviationsBarrierAnalytics<T> {
    let (a, b) = (
        spec.initial_distance_to_barrier_d0,
        spec.terminal_distance_to_barrier_d1,
    );
    let v = spec.local_diffusion_volatility_sigma;
    let t = spec.step_horizon_dt;
    let action = if a.val() <= 0. || b.val() <= 0. {
        T::zero()
    } else if v.val() == 0. || t.val() == 0. {
        T::from_f64(f64::INFINITY)
    } else {
        let width = v * t.sqrt();
        let scale = T::one() + spec.barrier_curvature_slope_kappa * t * (a + b) * 0.5;
        (a / width) * (b / width) * 2. * scale.max_val(T::zero())
    };
    let survival = -(-action).exp_m1();
    BaldiCaramellinoIabichinoLargeDeviationsBarrierAnalytics {
        freidlin_wentzell_action_functional: action,
        bridge_barrier_exit_probability: (-action).exp(),
        bridge_survival_probability: survival,
        large_deviations_knockout_option_value: spec.unconditional_call_payoff_value * survival,
    }
}

/// Specification for the Beaglehole, Dybvig & Zhou (1997, *Financial Analysts
/// Journal* 53(1), 62–68) Brownian-bridge intra-step extreme-value correction
/// ("Going to Extremes: Correcting Simulation Bias in Exotic Option Valuation"),
/// where conditional on log-prices $x_0 = \ln S_0$ and $x_{\Delta t} = \ln S_{\Delta t}$
/// below an upper barrier $b = \ln B$, the intra-step crossing probability is:
/// $$P\left(\max_{0\le s\le \Delta t} X_s \ge b \;\middle|\; X_0 = x_0, X_{\Delta t} = x_{\Delta t}\right) = \exp\left(-\frac{2(b - x_0)(b - x_{\Delta t})}{\sigma^2 \Delta t}\right).$$
#[derive(Debug, Clone, Copy, PartialEq)]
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
#[derive(Debug, Clone, Copy, PartialEq)]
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
    let (a, b, h) = (
        spec.start_spot_price,
        spec.end_spot_price,
        spec.upper_barrier_level,
    );
    let (v, t) = (spec.volatility, spec.step_horizon_years);
    let (cross, survive) = upper_bridge(a, b, h, v, t);
    let vanilla = (b - spec.strike_price).max_val(T::zero());
    let naive = if a.val() >= h.val() || b.val() >= h.val() {
        T::zero()
    } else {
        vanilla
    };
    let peak = a.max_val(b);
    // Integrate the crossing probability over all higher barriers. The
    // Gaussian tail starts at |log(b/a)| / width − width / 2.
    let mean = if v.val() == 0. || t.val() == 0. {
        peak
    } else {
        let w = v * t.sqrt();
        peak * (T::one() + w * 0.5 * normal_mills_ratio_ad(log_ratio(b, a).abs() / w - w * 0.5))
    };
    BeagleholeDybvigZhouExtremeBridgeAnalytics {
        bridge_crossing_probability: cross,
        naive_discrete_endpoint_payoff: naive,
        bridge_corrected_up_and_out_value: survive * vanilla,
        expected_intrastep_maximum: mean,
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

/// Howison–Steinberg §3.9, one-year ATM illustration with constant
/// coefficients and no dividends. For K > B the exponential shift already
/// includes the second-order correction, so its log has no extra dt term.
#[inline(always)]
pub fn evaluate_howison_steinberg_matched_asymptotic_discrete_barrier<T: Real>(
    cfg: &HowisonSteinbergMatchedAsymptoticBarrierConfig<T>,
) -> HowisonSteinbergMatchedAsymptoticBarrierReport<T> {
    let (s, b, sigma, dt, r) = (
        cfg.spot_price,
        cfg.down_barrier_level,
        cfg.barrier_local_volatility,
        cfg.monitoring_interval_dt,
        cfg.risk_free_rate,
    );
    let shift = if dt.val() == 0. {
        T::zero()
    } else {
        sigma * dt.sqrt() * crate::BGK_BETA
    };
    let effective = b * (-shift).exp();
    let price = if s.val() <= b.val() {
        T::zero()
    } else {
        continuous_call(s, s, effective, sigma, T::one(), r, BarrierType::DownOut)
    };
    HowisonSteinbergMatchedAsymptoticBarrierReport {
        matched_asymptotic_effective_barrier: effective,
        first_order_boundary_layer_shift: shift,
        second_order_asymptotic_correction: T::zero(),
        discrete_barrier_call_price: price,
    }
}

// Durbin's second-kind equation for b(t)=a+d t−c t(1−t) on the unit
// variance clock. The integral kernel is c√(t−u) φ((b(t)−b(u))/√(t−u)).
// Integrate the square root exactly on each cell and interpolate the
// remaining smooth factor. Subtract the known straight chord inside the
// quadrature, retaining the exact linear result as c tends to zero.
fn curved_flux<T: Real>(a: T, d: T, c: T, weight: impl Fn(f64, T) -> T) -> (T, T, T) {
    let solve = |n: usize| {
        let scale = std::f64::consts::FRAC_PI_2 / n as f64;
        let mut history = Vec::with_capacity(n + 1);
        history.push((0., T::zero()));
        let mut probability = T::zero();
        let mut weighted = T::zero();
        for i in 1..=n {
            let (si, co) = (i as f64 * scale).sin_cos();
            let t = si * si;
            let chord = a + d * t;
            let level = chord - c * (t * (1. - t));
            let mut value = (a - c * (t * t)) * (level / si).norm_pdf() / (si * t);
            let mut previous = T::zero();
            let mut left = t;
            let mut diagonal = T::one();
            for (u, f) in history.iter().copied().skip(1).chain([(t, T::zero())]) {
                let right = t - u;
                let x = left * left.sqrt();
                let y = right * right.sqrt();
                let area = (x - y) * (2. / 3.);
                let end = (left * area - (left * x - right * y) * 0.4) / (left - right);
                let current = f * ((d + c * (t + u - 1.)) * right.sqrt()).norm_pdf();
                value += c * (previous * (area - end) + current * end);
                if right == 0. {
                    diagonal -= c * (end / std::f64::consts::TAU.sqrt());
                }
                left = right;
                previous = current;
            }
            value /= diagonal;
            history.push((t, value));
            if i < n {
                let base = a * (chord / si).norm_pdf() / (si * t);
                let w = 2. * si * co * scale * (if i % 2 == 0 { 2. } else { 4. }) / 3.;
                probability += (value - base) * w;
                weighted += (value * weight(t, level) - base * weight(t, chord)) * w;
            }
        }
        [probability, weighted, history[n].1]
    };
    let coarse = solve(96);
    let fine = solve(192);
    let [p, v, f] = std::array::from_fn(|i| (fine[i] * 4. - coarse[i]) / 3.);
    (p, v, f)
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

/// Quadratic continuation of the supplied terminal distance, slope and
/// curvature in variance time. Price the supplied fixed European amount
/// by survival weighting. There is no strike or terminal state in this report.
#[inline]
pub fn evaluate_roberts_shortland_time_dependent_hazard_barrier<S: Real>(
    cfg: &RobertsShortlandHazardBarrierSpec<S>,
) -> RobertsShortlandHazardBarrierReport<S> {
    let (b, t) = (cfg.log_distance_to_barrier_b, cfg.integrated_variance_vt);
    let (slope, curvature) = (
        cfg.operational_boundary_slope,
        cfg.operational_boundary_curvature,
    );
    let v = t.sqrt();
    let c = curvature * t * v * 0.5;
    let tangent = b / v - slope * v;
    let a = tangent + c;
    let d = b / v - a;
    let leading = tangent * (b / v).norm_pdf();
    let (change, _, density) = curved_flux(a, d, c, |_, _| S::zero());
    let survival = if a.val() <= 0. {
        S::zero()
    } else {
        (crate::digital_american::expiry_probability(a, -d, false) - change)
            .max_val(S::zero())
            .min_val(S::one())
    };
    RobertsShortlandHazardBarrierReport {
        leading_first_passage_density: leading / t,
        tangent_hazard_correction_factor: if leading.val() == 0. && density.val() == 0. {
            S::one()
        } else {
            density / leading
        },
        barrier_survival_probability: survival,
        time_dependent_knockout_price: cfg.vanilla_european_option_value * survival,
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

/// Bridge with log-wall sag 4 c t(1−t) below the straight chord in
/// normalized time. Condition the first-passage density on the terminal
/// Brownian increment to obtain the curved crossing probability.
#[inline]
pub fn evaluate_baldi_caramellino_iovino_sharp_bridge_barrier<S: Real>(
    spec: &BaldiCaramellinoIovinoBarrierSpec<S>,
) -> BaldiCaramellinoIovinoBarrierMetrics<S> {
    let (d0, d1, sag) = (
        spec.initial_log_barrier_distance,
        spec.terminal_log_barrier_distance,
        spec.barrier_curvature_sag,
    );
    let w = spec.diffusion_volatility * spec.bridge_horizon_years.sqrt();
    let (linear, curved, survival) = if d0.val() <= 0. || d1.val() <= 0. {
        (S::one(), S::one(), S::zero())
    } else if w.val() == 0. {
        let touch = sag.val() * 4. >= (d0.val().sqrt() + d1.val().sqrt()).powi(2);
        if touch {
            (S::zero(), S::one(), S::zero())
        } else {
            (S::zero(), S::zero(), S::one())
        }
    } else {
        let (a, b) = (d0 / w, d1 / w);
        let exponent = -a * b * 2.;
        let linear = exponent.exp();
        let (_, change, _) = curved_flux(a, b - a, sag * 4. / w, |t, level| {
            let remaining = 1. - t;
            (-level * level * (0.5 / remaining)).exp() / remaining.sqrt()
        });
        (
            linear,
            (linear + change).max_val(S::zero()).min_val(S::one()),
            (-exponent.exp_m1() - change)
                .max_val(S::zero())
                .min_val(S::one()),
        )
    };
    BaldiCaramellinoIovinoBarrierMetrics {
        linear_bridge_exit_probability: linear,
        sharp_curved_exit_probability: curved,
        sharp_bridge_survival_probability: survival,
        curvature_prefactor_ratio: if linear.val() == 0. && curved.val() == 0. {
            S::one()
        } else {
            curved / linear
        },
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
#[inline]
pub fn evaluate_roberts_shortland_hazard_rate_barrier<S: Real>(
    spec: &RobertsShortlandHazardRateBarrierSpec<S>,
) -> RobertsShortlandHazardBarrierMetrics<S> {
    let (s, k, h) = (
        spec.spot_price,
        spec.strike_price,
        spec.initial_lower_barrier,
    );
    let (g, v, t, r) = (
        spec.barrier_exponential_slope,
        spec.volatility,
        spec.maturity_years,
        spec.risk_free_rate,
    );
    let hit = touch_probability(s, h, v, t, r - g, OptionType::Put, true);
    let hazard = if s.val() <= h.val() || v.val() == 0. || t.val() == 0. {
        S::zero()
    } else {
        let width = v * t.sqrt();
        let a = log_ratio(s, h) / width;
        let z = width * 0.5 - ((r - g) * t + log_ratio(s, h)) / width;
        if z.val() > 0. {
            // Cancel the common normal density against the survival tail.
            let drop = normal_mills_ratio_ad(z) - normal_mills_ratio_ad(z + a * 2.);
            a / (drop * t)
        } else {
            let survival = touch_probability(s, h, v, t, r - g, OptionType::Put, false);
            a * z.norm_pdf() / (t * survival)
        }
    };
    RobertsShortlandHazardBarrierMetrics {
        cumulative_hitting_probability: hit,
        terminal_crossing_hazard_rate: hazard,
        vanilla_call_price: black_scholes_price(s, k, v, t, r, S::zero(), true),
        hazard_adjusted_down_and_out_call: exponential_wall(s, k, h, g, v, t, r)
            .kunitomo_ikeda_down_and_out_call_price,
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
#[inline]
pub fn evaluate_andersen_brotherton_ratcliffe_exact_barrier_bridge<S: Real>(
    spec: &AndersenBrothertonRatcliffeBarrierSpec<S>,
) -> AndersenBrothertonRatcliffeBarrierMetrics<S> {
    let (a, b, h) = (
        spec.initial_spot_price,
        spec.terminal_step_price,
        spec.upper_knockout_barrier,
    );
    let (hit, survival) = upper_bridge(a, b, h, spec.local_volatility, spec.step_horizon_years);
    let payoff = spec.endpoint_option_payoff;
    AndersenBrothertonRatcliffeBarrierMetrics {
        brownian_bridge_hit_probability: hit,
        bridge_survival_probability: survival,
        discrete_endpoint_overpricing_bias: if a.val() >= h.val() || b.val() >= h.val() {
            S::zero()
        } else {
            payoff * hit
        },
        exact_bridge_barrier_value: payoff * survival,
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
    /// Time-changed call from numerical integration of the first-passage density.
    pub rogers_zane_curved_barrier_value: S,
}

/// Unit-maturity time-change example with zero dividends. Carry accrues
/// linearly in variance time u and the log barrier is log(B₀)+ηu².
/// The Cameron–Martin output is the deterministic energy factor only.
#[inline]
pub fn evaluate_rogers_zane_time_changed_curved_barrier_option<S: Real>(
    spec: &RogersZaneTimeChangedBarrierSpec<S>,
) -> RogersZaneTimeChangedBarrierMetrics<S> {
    let (s, k, h) = (
        spec.spot_price,
        spec.strike_price,
        spec.initial_lower_barrier,
    );
    let (t, r, eta) = (
        spec.integrated_variance_clock,
        spec.risk_free_rate,
        spec.barrier_curvature_slope,
    );
    let v = t.sqrt();
    let g = eta * t * t;
    let vanilla = black_scholes_price(s, k, v, S::one(), r, S::zero(), true);
    let (survival, price) = if s.val() <= h.val() {
        (S::zero(), S::zero())
    } else {
        let chord = exponential_wall(s, k, h, g, v, S::one(), r);
        let plain = touch_probability(s, h, v, S::one(), r - g, OptionType::Put, false);
        let (dp, dv, _) = if t.val() == 0. {
            (S::zero(), S::zero(), S::zero())
        } else {
            let a = log_ratio(s, h) / v;
            let d = (r - t * 0.5 - g) / v;
            curved_flux(a, d, -eta * t * v, |u, wall| {
                let level = s * ((r - t * 0.5) * u - v * wall).exp();
                (-r * u).exp()
                    * black_scholes_price(level, k, v, S::from_f64(1. - u), r, S::zero(), true)
            })
        };
        (
            (plain - dp).max_val(S::zero()).min_val(S::one()),
            (chord.kunitomo_ikeda_down_and_out_call_price - dv)
                .max_val(S::zero())
                .min_val(vanilla),
        )
    };
    RogersZaneTimeChangedBarrierMetrics {
        cameron_martin_density_weight: (-eta * g * t * (2. / 3.)).exp(),
        time_changed_survival_probability: survival,
        vanilla_benchmark_call_value: vanilla,
        rogers_zane_curved_barrier_value: price,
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

/// One-year example at 3.5%, with no dividends. This report uses a
/// sustained excursion window and the Chesney–Jeanblanc–Yor barrier-shift
/// approximation. Carr's initial protection period has a different trigger.
#[inline]
pub fn evaluate_carr_protected_paris_corridor_barrier_extension<S: Real>(
    spec: &CarrProtectedBarrierExtensionSpec<S>,
) -> CarrProtectedBarrierExtensionMetrics<S> {
    let (s, k, h, v) = (
        spec.spot_price,
        spec.strike_price,
        spec.knock_out_barrier,
        spec.volatility,
    );
    let t = S::one();
    let r = S::from_f64(0.035);
    let window = spec.protection_window_fraction.max_val(S::zero());
    let x = evaluate_chesney_jeanblanc_yor_parisian_excursion_barrier_call(
        &ChesneyJeanblancYorParisianBarrierSpec {
            spot_price_s0: s,
            strike_k: k,
            down_barrier_h: h,
            excursion_window_years_d: window,
            risk_free_rate_r: r,
            dividend_yield_q: S::zero(),
            volatility_sigma: v,
            maturity_years_t: t,
        },
    );
    let vanilla = black_scholes_price(s, k, v, t, r, S::zero(), true);
    let price = if window.val() >= 1. && s.val() >= h.val() {
        vanilla
    } else {
        x.parisian_down_and_out_call_value
    };
    CarrProtectedBarrierExtensionMetrics {
        standard_unprotected_barrier_price: x.instantaneous_down_and_out_call,
        protected_barrier_option_price: price,
        barrier_protection_premium: price - x.instantaneous_down_and_out_call,
        vanilla_call_upper_bound: vanilla,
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
    /// Moving-wall call under the supplied constant RMS volatility.
    pub moving_barrier_call_price: S,
    /// Tightness gap between upper and lower mirror bounds.
    pub bound_tightness_spread: S,
}

/// Evaluates the Lo, Lee & Hui (2003) time-dependent moving-barrier option pricing bounds via
/// mirror-image reflection (*Quantitative Finance* 3(2), 98-107).
/// In the 4% no-dividend example the exponential wall lies between its
/// endpoint levels, so the two constant-wall prices provide direct bounds.
#[inline]
pub fn evaluate_lo_lee_hui_time_dependent_moving_barrier_mirror_bound<S: Real>(
    spec: &LoLeeHuiMovingBarrierMirrorBoundSpec<S>,
) -> LoLeeHuiMovingBarrierMirrorBoundMetrics<S> {
    let (s, k, h) = (spec.spot, spec.strike, spec.initial_lower_barrier);
    let (g, v, t) = (
        spec.barrier_growth_rate,
        spec.rms_volatility,
        spec.maturity_years,
    );
    let r = S::from_f64(0.04);
    let moving = exponential_wall(s, k, h, g, v, t, r);
    let terminal = moving.terminal_curved_barrier_level;
    let flat = |b| continuous_call(s, k, b, v, t, r, BarrierType::DownOut);
    let low = flat(h.max_val(terminal));
    let high = flat(h.min_val(terminal));
    LoLeeHuiMovingBarrierMirrorBoundMetrics {
        mirror_lower_bound_price: low,
        mirror_upper_bound_price: high,
        moving_barrier_call_price: moving.kunitomo_ikeda_down_and_out_call_price,
        bound_tightness_spread: high - low,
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
/// Spot, strike and barrier are in the flattened coordinates. The integrated
/// carry is β times the variance clock and the discount uses the supplied rate.
#[inline]
pub fn evaluate_hui_time_dependent_black_scholes_barrier_option<S: Real>(
    spec: &HuiTimeDependentBarrierOptionSpec<S>,
) -> HuiTimeDependentBarrierOptionMetrics<S> {
    let (s, k, h) = (spec.spot, spec.strike, spec.initial_barrier);
    let variance = spec.integrated_variance;
    let v = if variance.val() == 0. {
        S::zero()
    } else {
        variance.sqrt()
    };
    let r = spec.integrated_short_rate;
    let carry = spec.hui_drift_to_variance_ratio * variance;
    let q = r - carry;
    let price = |barrier_type| {
        price_barrier_option(&BarrierOptionSpec {
            option_type: OptionType::Call,
            barrier_type,
            spot: s,
            strike: k,
            barrier: h,
            rebate: S::zero(),
            rate: r,
            div_yield: q,
            vol: v,
            expiry: S::one(),
            monitoring: MonitoringFrequency::Continuous,
        })
    };
    HuiTimeDependentBarrierOptionMetrics {
        vanilla_call_price: black_scholes_price(s, k, v, S::one(), r, q, true),
        barrier_reflection_subtraction: price(BarrierType::DownIn),
        down_and_out_call_price: price(BarrierType::DownOut),
        transformed_knockout_probability: touch_probability(
            s,
            h,
            v,
            S::one(),
            carry,
            OptionType::Put,
            true,
        ),
    }
}

/// Kunitomo–Ikeda zero-slope example. The single supplied level is an
/// upper wall for a call at zero rates and dividends, with cash at first hit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KunitomoIkedaCurvedBarrierRebateSpec<S: Real = f64> {
    pub spot: S,
    pub strike: S,
    pub barrier: S,
    pub volatility: S,
    pub expiry: S,
    pub rebate: S,
}
impl<S: Real> KunitomoIkedaCurvedBarrierRebateSpec<S> {
    pub fn validate(&self) -> Result<(), &'static str> {
        let values = [
            self.spot,
            self.strike,
            self.barrier,
            self.volatility,
            self.expiry,
            self.rebate,
        ];
        if values.iter().any(|x| !x.all_lanes_finite()) {
            return Err("non-finite parameter");
        }
        if self.spot.val() <= 0.
            || self.barrier.val() <= 0.
            || self.strike.val() < 0.
            || self.volatility.val() < 0.
            || self.expiry.val() < 0.
        {
            return Err("invalid barrier option inputs");
        }
        Ok(())
    }
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KunitomoIkedaCurvedBarrierRebateMetrics<S: Real = f64> {
    pub curved_barrier_pv: S,
    pub knockout_probability: S,
    pub rebate_pv: S,
    pub delta_proxy: S,
}
#[inline]
pub fn evaluate_kunitomo_ikeda_curved_barrier<S: Real>(
    spec: &KunitomoIkedaCurvedBarrierRebateSpec<S>,
) -> KunitomoIkedaCurvedBarrierRebateMetrics<S> {
    let (s, k, h) = (spec.spot, spec.strike, spec.barrier);
    let (v, t, rebate) = (spec.volatility, spec.expiry, spec.rebate);
    let p = touch_probability(s, h, v, t, S::zero(), OptionType::Call, true);
    let out = continuous_call(s, k, h, v, t, S::zero(), BarrierType::UpOut);
    let delta = if s.val() >= h.val() {
        S::zero()
    } else if v.val() == 0. || t.val() == 0. {
        if s.val() >= k.val() {
            S::one()
        } else {
            S::zero()
        }
    } else {
        let width = v * t.sqrt();
        let a = log_ratio(h, s) / width;
        let direct = -a - width * 0.5;
        let density = direct.norm_pdf() / s / width * 2.;
        let hit_delta = density + (-a + width * 0.5).norm_cdf() / h;
        let call_delta = if k.val() >= h.val() {
            S::zero()
        } else if k.val() == 0. {
            // Stopping the asset at the upper wall gives S − K − (H − K) P(hit)
            // to every derivative order at K = 0.
            S::one() - (h - k) * hit_delta
        } else {
            let strip = log_ratio(h, k) / width;
            let share = -a + width * 0.5;
            normal_cdf_increment(share, strip) + (k / h) * normal_cdf_increment(-share, strip)
                - (h - k) * density
        };
        call_delta + rebate * hit_delta
    };
    KunitomoIkedaCurvedBarrierRebateMetrics {
        curved_barrier_pv: out + rebate * p,
        knockout_probability: p,
        rebate_pv: rebate * p,
        delta_proxy: delta,
    }
}
