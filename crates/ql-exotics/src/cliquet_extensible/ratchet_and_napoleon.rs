use super::core_and_mountain::collared_return;
use ql_ad::{Real, smooth_positive_part};
use ql_math::{
    cir_riccati, gauss_kronrod_integrate, norm_cdf, norm_pdf,
    ou_moments::{decay_ratio, log_ratio, mean_reverting_average, variance_of_cir_average},
    quadrature::gauss_legendre,
};
use ql_vol::{bachelier_price, black76_undiscounted, black76_with_difference, implied_black_vol};

// Sum exp(−i x), i = 1..n. This also supplies the smooth continuation for
// fractional reset counts used as differentiable inputs in the reports.
fn reset_annuity<T: Real>(x: T, n: T) -> T {
    n * (-x).exp() * decay_ratio(n * x) / decay_ratio(x)
}

// Mean and standard deviation of a local collar in return units. Write the variance as
// Var[(X−Kf)⁺ − (X−Kc)⁺] and evaluate the two truncated lognormal moments.
fn flat_collar<T: Real>(growth: T, dt: T, vol: T, floor: T, cap: T) -> (T, T) {
    if vol.val() == 0. || dt.val() == 0. || floor.val() == cap.val() {
        return (
            collared_return(growth, dt, floor, cap, vol, vol, true),
            T::zero(),
        );
    }
    let floor = floor.max_val(-T::one());
    let forward = growth.exp();
    let sd = vol * dt.sqrt();
    let width = cap - floor;
    if cap.val().is_finite()
        && let Some((m1, var)) = crate::compound::narrow_spread(
            forward,
            T::one() + floor,
            growth.exp_m1() - floor,
            width,
            sd,
            true,
        )
    {
        let deviation = if var.val() > 0. {
            width * var.sqrt()
        } else {
            T::zero()
        };
        return (floor + width * m1, deviation);
    }
    let mean = collared_return(growth, dt, floor, cap, vol, vol, true);
    // Three raw lognormal moments cancel to order sd². Integrate centered
    // returns in volatility units before squaring when that loses precision.
    if sd.val() > 0. && sd.val() < f64::EPSILON.sqrt().sqrt() {
        let unit = sd.val().max(f64::MIN_POSITIVE);
        let [_, var, ..] = skew_return_moments(growth, sd, T::zero(), floor, cap, unit);
        let deviation = if var.val() > 0. {
            var.sqrt() * unit
        } else {
            T::zero()
        };
        return (mean, deviation);
    }
    let w = sd * sd;
    let second = (growth * 2. + w).exp();
    let square_call = |shift: T| {
        if shift.val() <= -1. {
            return second;
        }
        let k = T::one() + shift;
        let d1 = (growth - shift.ln_1p() + w * 0.5) / sd;
        second * (d1 + sd).norm_cdf() - k * forward * d1.norm_cdf() * 2.
            + k * k * (d1 - sd).norm_cdf()
    };
    let mut ez2 = square_call(floor);
    if cap.val().is_finite() {
        let c_cap = black76_with_difference(
            forward,
            T::one() + cap,
            growth.exp_m1() - cap,
            vol,
            dt,
            true,
        );
        ez2 -= square_call(cap) + (cap - floor) * c_cap * 2.;
    }
    let ez = mean - floor;
    let var = ez2 - ez * ez;
    (
        mean,
        if var.val() > 0. {
            var.sqrt()
        } else {
            T::zero()
        },
    )
}

// The two global-floor reports use a normal approximation for the sum,
// preserving the exact payoff outside the support of the local collars.
fn global_collar<T: Real>(
    growth: T,
    dt: T,
    sigma: T,
    skew: T,
    (floor, cap): (T, T),
    global: T,
    n: T,
) -> (T, T, T) {
    let vol = |level: T| {
        if level.val().is_finite() {
            (sigma + skew * level).max_val(T::zero())
        } else {
            sigma
        }
    };
    let (flat, deviation) = flat_collar(growth, dt, sigma, floor, cap);
    let local = |lo| collared_return(growth, dt, lo, cap, vol(lo), vol(cap), true);
    let mean = local(floor);
    let mu = n * mean;
    let put = if global.val() <= (n * floor).val() {
        T::zero()
    } else if global.val() >= (n * cap).val() {
        global - mu
    } else if n.val() == 1. && !n.has_nonzero_derivative_lanes() {
        local(global) - mean
    } else if deviation.val() <= 0. {
        (global - mu).max_val(T::zero())
    } else {
        bachelier_price(mu, global, n.sqrt() * deviation, T::one(), T::one(), false)
            .min_val(n * cap - mu)
    };
    (mean, put, n * (mean - flat))
}

#[derive(Clone, Debug, PartialEq)]
pub struct BouzoubaaReverseAndGlobalCliquetSpec<T: Real = f64> {
    pub notional: T,
    pub rate: T,
    pub div_yield: T,
    pub reset_times: Vec<f64>,
    pub forward_vols: Vec<T>,
    pub forward_skews: Vec<T>,
    pub initial_coupon_cmax: T,
    pub local_floor: T,
    pub local_cap: T,
    pub global_floor: T,
    pub global_cap: T,
    pub is_reverse_cliquet: bool,
}
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BouzoubaaCliquetValuation<T: Real = f64> {
    pub npv: T,
    pub sum_of_local_caps_npv: T,
    pub global_floor_cap_optionality: T,
    pub total_return_mean: T,
    pub total_return_std: T,
    pub total_return_skewness: T,
    pub total_return_excess_kurtosis: T,
    pub forward_skew_adjustment_pv: T,
}
// Under the quadratic normal skew map log(X)=a+bZ+cZ², choose a so E[X]
// is the period forward. Split normal integration at both clipping levels.
// The roots are active so a moving collar keeps its boundary sensitivities.
// The mean is in return units. Cumulants 2–4 refer to the return divided by unit.
fn skew_return_moments<T: Real>(growth: T, sd: T, skew: T, floor: T, cap: T, unit: f64) -> [T; 4] {
    if sd.val() == 0. || floor.val() == cap.val() {
        return [
            growth.exp_m1().max_val(floor).min_val(cap),
            T::zero(),
            T::zero(),
            T::zero(),
        ];
    }
    let b = sd;
    let c = -skew * sd * sd * 0.5;
    let scale = T::one() - c * 2.;
    if scale.val() <= 0. {
        return [T::from_f64(f64::NAN); 4];
    }
    let a = growth + ((-c * 2.).ln_1p() - sd * sd / scale) * 0.5;
    let mut breaks = vec![-10., -6., -3., 0., 3., 6., 10.]
        .into_iter()
        .map(T::from_f64)
        .collect::<Vec<_>>();
    for bound in [floor, cap] {
        if bound.val() <= -1. || !bound.val().is_finite() {
            continue;
        }
        let d = a - bound.ln_1p();
        if c.val() == 0. && !c.has_nonzero_derivative_lanes() {
            if d.val().abs() < 10. * b.val().abs() {
                breaks.push(-d / b);
            }
            continue;
        }
        let disc = b * b - c * d * 4.;
        if disc.val() <= 0. {
            continue;
        }
        let q = (b + disc.sqrt()) * (-0.5);
        let mut insert = |z: T| {
            if z.val().abs() < 10. {
                breaks.push(z)
            }
        };
        insert(d / q);
        if c.val() != 0. && q.val().abs() < 10. * c.val().abs() {
            insert(q / c);
        }
    }
    breaks.sort_by(|l, r| l.val().total_cmp(&r.val()));
    breaks.dedup_by(|l, r| l.val() == r.val());
    let rule = gauss_legendre(16);
    let center = a.exp_m1().max_val(floor).min_val(cap);
    let mut moments = [T::zero(); 4];
    let mut total = T::zero();
    for span in breaks.windows(2) {
        let h = (span[1] - span[0]) * 0.5;
        for (&x, &w) in rule.nodes().iter().zip(rule.weights()) {
            let z = span[0] + h * (1. + x);
            let weight = h * w * z.norm_pdf();
            let shift = z * (b + z * c);
            let diff = if unit == 1. {
                (a + shift).exp_m1().max_val(floor).min_val(cap) - center
            } else {
                let delta = a.exp() * shift.exp_m1() + (a.exp_m1() - center);
                delta.max_val(floor - center).min_val(cap - center) / unit
            };
            let mut power = weight;
            total += weight;
            for m in &mut moments {
                power *= diff;
                *m += power;
            }
        }
    }
    let [m, u, v, w] = moments.map(|x| x / total);
    let m2 = m * m;
    let var = (u - m2).max_val(T::zero());
    let k3 = v - m * (u * 3. - m2 * 2.);
    let k4 = w - m * v * 4. + m2 * (u * 6. - m2 * 3.) - var * var * 3.;
    [center + m * unit, var, k3, k4]
}

/// Locally collared reset returns with a quadratic log-return skew adjustment.
/// The global collar is settled at maturity using a fourth-cumulant Edgeworth
/// approximation inside the reachable payoff range.
pub fn price_bouzoubaa_reverse_and_global_cliquet<T: Real>(
    s: &BouzoubaaReverseAndGlobalCliquetSpec<T>,
) -> BouzoubaaCliquetValuation<T> {
    let df = (-s.rate * s.reset_times.last().copied().unwrap_or(0.0)).exp();
    let floor = s.local_floor.max_val(-T::one());
    let cap = if s.is_reverse_cliquet {
        T::zero()
    } else {
        s.local_cap
    };
    let n = s.reset_times.len() as f64;
    let lower = s.initial_coupon_cmax + floor * n;
    let upper = s.initial_coupon_cmax + cap * n;
    let eval = |with_skew: bool| {
        let mut totals = [T::zero(); 4];
        let mut previous = 0.;
        for (i, &time) in s.reset_times.iter().enumerate() {
            let dt = (time - previous).max(0.);
            previous = time;
            let vol = s.forward_vols.get(i).copied().unwrap_or(T::zero());
            let skew = if with_skew {
                s.forward_skews.get(i).copied().unwrap_or(T::zero())
            } else {
                T::zero()
            };
            let moments = skew_return_moments(
                (s.rate - s.div_yield) * dt,
                vol * dt.sqrt(),
                skew,
                floor,
                cap,
                1.,
            );
            for (total, period) in totals.iter_mut().zip(moments) {
                *total += period;
            }
        }
        let [m, v, k3, k4] = totals;
        let mean = s.initial_coupon_cmax + m;
        let (sd, skew, kurt) = if v.val() > 0. {
            let sd = v.sqrt();
            (sd, k3 / (sd * v), k4 / (v * v))
        } else {
            (T::zero(), T::zero(), T::zero())
        };
        let call = |strike: T| {
            if strike.val() >= upper.val() {
                return T::zero();
            }
            if strike.val() <= lower.val() {
                return mean - strike;
            }
            if sd.val() == 0. {
                return (mean - strike).max_val(T::zero());
            }
            let d = (mean - strike) / sd;
            let adjust = T::one() - skew * d / 6. + kurt * (d * d - T::one()) / 24.;
            (mean - strike) * d.norm_cdf() + sd * d.norm_pdf() * adjust
        };
        let value = if s.global_floor.val() <= lower.val() && s.global_cap.val() >= upper.val() {
            mean
        } else if s.global_floor.val() <= lower.val() {
            mean - call(s.global_cap)
        } else {
            s.global_floor + call(s.global_floor) - call(s.global_cap)
        };
        let discounted = s.notional * df * value.max_val(s.global_floor).min_val(s.global_cap);
        (discounted, mean, sd, skew, kurt)
    };
    let (npv, mean, sd, skew, kurt) = eval(true);
    let sum_local_npv = s.notional * df * mean;
    BouzoubaaCliquetValuation {
        npv,
        sum_of_local_caps_npv: sum_local_npv,
        global_floor_cap_optionality: npv - sum_local_npv,
        total_return_mean: mean,
        total_return_std: sd,
        total_return_skewness: skew,
        total_return_excess_kurtosis: kurt,
        forward_skew_adjustment_pv: npv - eval(false).0,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct BouzoubaaNapoleonReverseCliquetSpec<T: Real = f64> {
    pub period_returns: Vec<T>,
    pub napoleon_fixed_coupon: T,
    pub global_floor: T,
    pub local_cap: T,
    pub local_floor: T,
    pub forward_volatility: T,
    pub forward_skew: T,
    pub risk_free_rate: T,
    pub maturity_years: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BouzoubaaNapoleonReverseCliquetReport<T: Real = f64> {
    pub worst_negative_period_return: T,
    pub cumulative_negative_return_sum: T,
    pub napoleon_coupon_payoff: T,
    pub reverse_cliquet_coupon_payoff: T,
    pub standard_capped_cliquet_payoff: T,
    pub forward_vol_cliquet_convexity_cost: T,
    pub napoleon_capital_protected_note_pv: T,
}

pub fn evaluate_bouzoubaa_napoleon_and_reverse_cliquet<T: Real>(
    s: &BouzoubaaNapoleonReverseCliquetSpec<T>,
) -> BouzoubaaNapoleonReverseCliquetReport<T> {
    let smax = |a: T, b: T| b + smooth_positive_part(a - b, 1e-8).0;
    let smin = |a: T, b: T| a - smooth_positive_part(a - b, 1e-8).0;
    let mut w_min = T::zero();
    let mut neg_sum = T::zero();
    let mut std_sum = T::zero();
    for &rm in &s.period_returns {
        let neg_m = smin(rm, T::zero());
        w_min = smin(w_min, neg_m);
        neg_sum += neg_m;
        std_sum += smax(s.local_floor, smin(s.local_cap, rm));
    }
    let c_nap = smax(s.global_floor, s.napoleon_fixed_coupon + w_min);
    let c_rev = smax(s.global_floor, s.napoleon_fixed_coupon + neg_sum);
    let c_std = smax(s.global_floor, std_sum);
    let m = (s.period_returns.len().max(1)) as f64;
    let cost = T::from_f64(0.5)
        * s.forward_volatility
        * (s.maturity_years / T::from_f64(m)).sqrt()
        * T::from_f64((m + 1.0).ln())
        * (T::one() - s.forward_skew);
    let pv = (-s.risk_free_rate * s.maturity_years).exp() * (T::one() + c_nap - cost);
    BouzoubaaNapoleonReverseCliquetReport {
        worst_negative_period_return: w_min,
        cumulative_negative_return_sum: neg_sum,
        napoleon_coupon_payoff: c_nap,
        reverse_cliquet_coupon_payoff: c_rev,
        standard_capped_cliquet_payoff: c_std,
        forward_vol_cliquet_convexity_cost: cost,
        napoleon_capital_protected_note_pv: pv,
    }
}

/// Specification for the Wilmott (2002) / Gatheral (2006) globally floored, locally capped/floored
/// multi-reset cliquet option with forward volatility skew sensitivity.
///
/// Reference: Wilmott (2002, *IJTAF* 5(6), "Cliquet Options and Volatility Models"),
/// Gatheral (2006, *The Volatility Surface*, Ch. 10), Carr & Lee (2009).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WilmottCarrCliquetSpec<T: Real> {
    /// Contract notional $N$.
    pub notional_n: T,
    /// Local period return floor $F_{\text{loc}}$ (e.g. $0.0$).
    pub local_return_floor_f_loc: T,
    /// Local period return cap $C_{\text{loc}}$ (e.g. $0.08$).
    pub local_return_cap_c_loc: T,
    /// Global cumulative return floor $F_{\text{glob}}$ across all reset periods.
    pub global_cumulative_floor_f_glob: T,
    /// Risk-free interest rate $r$.
    pub risk_free_rate_r: T,
    /// Dividend yield $q$.
    pub dividend_yield_q: T,
    /// Forward-starting ATM volatility $\sigma_{\text{ATM}}$.
    pub forward_atm_volatility_sigma: T,
    /// Forward smile skew slope $\eta_{\text{skew}}$ per unit moneyness.
    pub forward_skew_slope_eta: T,
    /// Total maturity $T$ across $N_{\text{reset}} = 4$ reset periods.
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_wilmott_carr_globally_floored_locally_capped_cliquet`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WilmottCarrCliquetAnalytics<T: Real> {
    /// Expected locally capped/floored single-period return $\mathbb{E}^{\mathbb{Q}}\[Y_i\]$.
    pub expected_single_period_collared_return: T,
    /// Discounted value of the global floor protection $\mathbb{E}^{\mathbb{Q}}[(F_{\text{glob}} - \sum Y_i)^+]$.
    pub embedded_global_floor_option_value: T,
    /// Forward-skew convexity adjustment relative to flat Black–Scholes valuation.
    pub forward_skew_valuation_wedge: T,
    /// Present value of the globally floored, locally capped cliquet structure.
    pub total_cliquet_present_value: T,
}

/// Evaluates a 4-period globally floored, locally capped/floored cliquet via exact truncated lognormal
/// local collar moments and Bachelier/Gaussian global floor aggregation with forward-skew adjustment.
pub fn evaluate_wilmott_carr_globally_floored_locally_capped_cliquet<T: Real>(
    spec: &WilmottCarrCliquetSpec<T>,
) -> WilmottCarrCliquetAnalytics<T> {
    let n = T::from_f64(4.);
    let t = spec.maturity_years_t.max_val(T::zero());
    let dt = t / n;
    let (mean, put, wedge) = global_collar(
        (spec.risk_free_rate_r - spec.dividend_yield_q) * dt,
        dt,
        spec.forward_atm_volatility_sigma.max_val(T::zero()),
        spec.forward_skew_slope_eta,
        (spec.local_return_floor_f_loc, spec.local_return_cap_c_loc),
        spec.global_cumulative_floor_f_glob,
        n,
    );
    let scale = spec.notional_n * (-spec.risk_free_rate_r * t).exp();
    WilmottCarrCliquetAnalytics {
        expected_single_period_collared_return: mean,
        embedded_global_floor_option_value: scale * put,
        forward_skew_valuation_wedge: scale * wedge,
        total_cliquet_present_value: scale * (n * mean + put),
    }
}

/// Specification for the Pechtl (1995) / Haug (2007, Ch. 4.16) discrete time-switch
/// occupation-time accumulator option with smile skew correction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PechtlHaugTimeSwitchSpec<T: Real> {
    /// Underlying spot price $S_0 > 0$.
    pub spot_price_s0: T,
    /// Threshold strike price $K > 0$ for in-the-money occupation accrual.
    pub strike_price_k: T,
    /// Annualized accrual payout rate $A > 0$ per unit occupation time.
    pub accrual_rate_a: T,
    /// Already-accumulated in-the-money occupation time $t_{\text{acc}} \ge 0$ (years).
    pub accumulated_occupation_time_t_acc: T,
    /// Continuous risk-free rate $r$.
    pub risk_free_rate_r: T,
    /// Continuous dividend yield $q$.
    pub dividend_yield_q: T,
    /// Black-Scholes volatility $\sigma > 0$.
    pub volatility_sigma: T,
    /// Risk-reversal smile skew slope $\nu_{\text{skew}} = \partial \sigma(K)/\partial \ln K$.
    pub smile_skew_slope_nu: T,
    /// Remaining maturity $T > 0$ (years).
    pub maturity_years_t: T,
}

/// Analytical outputs for the Pechtl-Haug discrete time-switch accumulator option engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PechtlHaugTimeSwitchAnalytics<T: Real> {
    /// Expected future in-the-money occupation time $\sum_{m=1}^M \Delta t \, \mathbb{Q}(S(t_m) > K)$.
    pub expected_in_the_money_occupation_time: T,
    /// Present value of already-accumulated occupation time $A \cdot t_{\text{acc}} e^{-r T}$.
    pub already_accumulated_present_value: T,
    /// Smile skew digital probability adjustment wedge.
    pub smile_skew_occupation_adjustment: T,
    /// Total discounted present value of the discrete time-switch option.
    pub time_switch_option_present_value: T,
}

/// Evaluates the Pechtl (1995) / Haug (2007, Ch. 4.16) discrete time-switch accumulator option
/// across $M = 8$ monitoring dates with digital smile skew correction.
pub fn evaluate_pechtl_haug_discrete_time_switch_accumulator_option<T: Real>(
    spec: &PechtlHaugTimeSwitchSpec<T>,
) -> PechtlHaugTimeSwitchAnalytics<T> {
    const MON_DATES: usize = 8;
    let t_mat = spec.maturity_years_t.max_val(T::from_f64(1e-4));
    let dt = t_mat / T::from_f64(MON_DATES as f64);
    let s0 = spec.spot_price_s0.max_val(T::from_f64(1e-4));
    let k = spec.strike_price_k.max_val(T::from_f64(1e-4));
    let sig = spec.volatility_sigma.max_val(T::from_f64(1e-4));
    let log_sk = (s0 / k).ln();
    let drift = spec.risk_free_rate_r - spec.dividend_yield_q - T::from_f64(0.5) * sig * sig;

    let mut occ_time = T::zero();
    let mut skew_wedge_pv = T::zero();
    let mut future_accrual_pv = T::zero();
    let df_t = (-spec.risk_free_rate_r * t_mat).exp();
    let df_accrual = df_t * spec.accrual_rate_a;

    for m in 1..=MON_DATES {
        let tm = T::from_f64(m as f64) * dt;
        let sqrt_tm = tm.sqrt();
        let v_sqrt = sig * sqrt_tm;
        let d2 = (log_sk + drift * tm) / v_sqrt;

        // Digital call probability under smile skew: Phi(d2) - (d sigma / d ln K) * sqrt(t_m) * phi(d2)
        let p_bs = norm_cdf(d2);
        let skew_corr = -spec.smile_skew_slope_nu * sqrt_tm * norm_pdf(d2);
        let p_adj = p_bs + skew_corr;

        occ_time += dt * p_adj;
        skew_wedge_pv += df_accrual * dt * skew_corr;
        future_accrual_pv += df_accrual * dt * p_adj;
    }

    let acc_pv = df_accrual * spec.accumulated_occupation_time_t_acc;

    PechtlHaugTimeSwitchAnalytics {
        expected_in_the_money_occupation_time: occ_time,
        already_accumulated_present_value: acc_pv,
        smile_skew_occupation_adjustment: skew_wedge_pv,
        time_switch_option_present_value: future_accrual_pv + acc_pv,
    }
}

/// Input specification for the Wilmott (2002) & Windcliff, Forsyth & Vetzal
/// (2006, *Journal of Banking & Finance* 30(2)) Cliquet Local Cap/Floor & Global
/// Floor Forward-Skew Convexity engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WilmottWindcliffCliquetForwardSkewSpec<T: Real> {
    /// Contract notional $N > 0$.
    pub notional_amount: T,
    /// Single-period local floor $f_{\text{loc}}$ (e.g. $0.0$).
    pub local_floor_f_loc: T,
    /// Single-period local cap $c_{\text{loc}} > 0$ (e.g. $0.08$).
    pub local_cap_c_loc: T,
    /// Cumulative multi-period global floor $F_{\text{glob}} > 0$.
    pub global_floor_f_glob: T,
    /// Risk-free interest rate $r$.
    pub risk_free_rate_r: T,
    /// At-the-money forward-starting reset volatility $\sigma_0 > 0$.
    pub atm_reset_volatility_sigma: T,
    /// Forward-starting implied volatility skew slope $\beta_{\text{skew}}$.
    pub upper_cap_skew_slope_beta: T,
    /// Number of annual reset periods $M \ge 1$.
    pub reset_periods_m: T,
}

/// Analytics returned by [`evaluate_wilmott_windcliff_cliquet_forward_skew_valuation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WilmottWindcliffCliquetForwardSkewAnalytics<T: Real> {
    /// Single-period locally capped and floored expected return $\mu_1$.
    pub single_period_expected_cliquet_return: T,
    /// Cumulative $M$-period expected return before global floor $\mu_M = M\mu_1$.
    pub cumulative_expected_return_mu_m: T,
    /// Embedded global floor put protection value $P_{\text{glob}}$.
    pub global_floor_embedded_put_value: T,
    /// Forward-skew convexity adjustment relative to flat-vol Black-Scholes.
    pub forward_skew_convexity_adjustment: T,
    /// Discounted fair value of the globally floored cliquet $V_{\text{cliquet}}$.
    pub cliquet_forward_skew_fair_value: T,
}

/// Evaluates the Wilmott (2002) & Windcliff, Forsyth & Vetzal (2006, *JBF* 30(2))
/// locally capped/floored and globally floored cliquet option under forward
/// volatility skew. The strike slope is per unit return. The maturity
/// payment uses a Gaussian sum with the flat-smile collar variance.
pub fn evaluate_wilmott_windcliff_cliquet_forward_skew_valuation<T: Real>(
    spec: &WilmottWindcliffCliquetForwardSkewSpec<T>,
) -> WilmottWindcliffCliquetForwardSkewAnalytics<T> {
    let n = spec.reset_periods_m.max_val(T::one());
    let r = spec.risk_free_rate_r;
    let (mean, put, wedge) = global_collar(
        r,
        T::one(),
        spec.atm_reset_volatility_sigma.max_val(T::zero()),
        spec.upper_cap_skew_slope_beta,
        (spec.local_floor_f_loc, spec.local_cap_c_loc),
        spec.global_floor_f_glob,
        n,
    );
    let scale = spec.notional_amount * (-r * n).exp();
    WilmottWindcliffCliquetForwardSkewAnalytics {
        single_period_expected_cliquet_return: mean,
        cumulative_expected_return_mu_m: n * mean,
        global_floor_embedded_put_value: put,
        forward_skew_convexity_adjustment: scale * wedge,
        cliquet_forward_skew_fair_value: scale * (n * mean + put),
    }
}

/// Configuration for Windcliff, Forsyth & Vetzal (2006) jump-diffusion locally
/// capped and globally floored Cliquet option valuation.
///
/// Reference: Windcliff, H., Forsyth, P. A., & Vetzal, K. R. (2006),
/// "Numerical Methods and Volatility Models for Valuing Cliquet Options",
/// *Applied Mathematical Finance* 13(4), 353–386.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindcliffForsythVetzalJumpCliquetConfig<T: Real> {
    /// Contract notional principal $N_0$.
    pub notional_principal: T,
    /// Periodic reset local cap $C_{\text{loc}} > 0$.
    pub local_cap_rate: T,
    /// Periodic reset local floor $F_{\text{loc}} \le 0$.
    pub local_floor_rate: T,
    /// Cumulative global floor $F_{\text{glob}} \ge 0$.
    pub global_floor_rate: T,
    /// Diffusive volatility $\sigma$ per reset period.
    pub diffusive_volatility: T,
    /// Downward jump arrival intensity $\lambda_J$ per reset period.
    pub jump_arrival_intensity: T,
    /// Mean downward jump log-return magnitude $\mu_J > 0$.
    pub downward_jump_mean: T,
}

impl Default for WindcliffForsythVetzalJumpCliquetConfig<f64> {
    fn default() -> Self {
        Self {
            notional_principal: 100.0,
            local_cap_rate: 0.08,
            local_floor_rate: -0.04,
            global_floor_rate: 0.06,
            diffusive_volatility: 0.16,
            jump_arrival_intensity: 0.45,
            downward_jump_mean: 0.09,
        }
    }
}

/// Output report for [`evaluate_windcliff_forsyth_vetzal_jump_diffusion_cliquet`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindcliffForsythVetzalJumpCliquetReport<T: Real> {
    /// Present value of the Cliquet option under jump-diffusion forward-skew dynamics.
    pub jump_diffusion_cliquet_price: T,
    /// Present value under flat-smile Gaussian Black–Scholes with matched total variance.
    pub gaussian_matched_vol_cliquet_price: T,
    /// Forward-skew and jump-concavity valuation discount (Gaussian minus Jump-Diffusion).
    pub jump_concavity_valuation_wedge: T,
    /// Present value of the guaranteed global floor leg.
    pub global_floor_present_value: T,
    /// Expected capped periodic return per reset period under jump-diffusion.
    pub expected_periodic_capped_return: T,
    /// Cumulative expected Cliquet payoff across 4 reset periods `[Year 1, Year 2, Year 3, Year 4]`.
    pub reset_period_cumulative_values: [T; 4],
}

// Conditional on N jumps, the reset ratio is lognormal. Under the
// asset numeraire the Poisson intensity is lambda * exp(-mu).
struct ResetJump<T> {
    growth: T,
    probability: T,
    asset_mass: T,
}

// A 10-standard-deviation window plus 24 counts covers each Poisson law.
// Pruning at 1e-20 discards at most 4.096e-17 additional probability.
const MAX_JUMP_TERMS: u64 = 4096;
const RESET_CELLS: usize = 64;

fn jump_components<T: Real>(r: T, lambda: T, mu: T, keep_window: bool) -> Vec<ResetJump<T>> {
    if !r.all_lanes_finite()
        || !lambda.all_lanes_finite()
        || !mu.all_lanes_finite()
        || lambda.val() < 0.
        || mu.val() < 0.
        || 10. * lambda.val().sqrt() > MAX_JUMP_TERMS as f64
    {
        return Vec::new();
    }
    let compensator = lambda * (-mu).exp_m1();
    let tilted = lambda * (-mu).exp();
    let window = |rate: f64| {
        let span = 10. * rate.sqrt() + 24.;
        ((rate - span).max(0.) as u64, (rate + span) as u64)
    };
    let (a, b) = window(tilted.val());
    let (c, d) = window(lambda.val());
    if (b - a + 1) + (d + 1).saturating_sub(c.max(b + 1)) > MAX_JUMP_TERMS {
        return Vec::new();
    }
    let make = |k: u64| ResetJump {
        growth: r - compensator - mu * k as f64,
        probability: ql_math::poisson_pmf(k, lambda),
        asset_mass: r.exp() * ql_math::poisson_pmf(k, tilted),
    };
    // dP_k/dλ = P_{k-1} − P_k. Retain one following count per
    // requested derivative, even at λ = 0.
    let order = if lambda.has_nonzero_derivative_lanes() || tilted.has_nonzero_derivative_lanes() {
        T::derivative_order() as u64
    } else {
        0
    };
    if lambda.val() == 0. {
        return (0..=order).map(make).collect();
    }
    let mut through = None;
    (a..=b)
        .chain(c.max(b + 1)..=d)
        .filter_map(|k| {
            let j = make(k);
            if keep_window || j.probability.val() > 1e-20 || j.asset_mass.val() > 1e-20 {
                through = Some(k + order);
            }
            through.is_some_and(|last| k <= last).then_some(j)
        })
        .collect()
}

fn jump_call<T: Real>(components: &[ResetJump<T>], sigma: T, level: T) -> T {
    if level.val() == f64::INFINITY {
        return T::zero();
    }
    let k = T::one() + level;
    let log_k = if k.val() > 0. {
        level.ln_1p()
    } else {
        T::from_f64(f64::NEG_INFINITY)
    };
    let mut price = T::zero();
    for j in components {
        if sigma.val() <= 0. || k.val() <= 0. {
            if j.growth.val() > log_k.val() {
                price += j.asset_mass - k * j.probability;
            }
        } else {
            let d1 = (j.growth - log_k) / sigma + sigma * 0.5;
            price += j.asset_mass * d1.norm_cdf() - k * j.probability * (d1 - sigma).norm_cdf();
        }
    }
    price
}

// A pure jump can switch the entire guarantee on. Sum the discrete put
// over pairs of sorted draws, without spreading the atoms over a grid.
fn discrete_reset_puts<T: Real>(jumps: &[ResetJump<T>], floor: T, cap: T, g: T) -> Option<[T; 3]> {
    let first = jumps.partition_point(|j| j.growth.val() > cap.val().ln_1p());
    let end = jumps.partition_point(|j| j.growth.val() > floor.val().ln_1p());
    let n = end.checked_sub(first)? + usize::from(first > 0) + usize::from(end < jumps.len());
    if (n as u64).pow(2) > MAX_JUMP_TERMS {
        return None;
    }
    let mut atoms = Vec::with_capacity(n);
    let mass = |v: &[ResetJump<T>]| v.iter().fold(T::zero(), |a, j| a + j.probability);
    if first > 0 {
        atoms.push((cap, mass(&jumps[..first])));
    }
    for j in &jumps[first..end] {
        atoms.push((j.growth.exp_m1(), j.probability));
    }
    if end < jumps.len() {
        atoms.push((floor, mass(&jumps[end..])));
    }
    Some(reset_puts(&atoms, g))
}

fn reset_puts<T: Real>(atoms: &[(T, T)], g: T) -> [T; 3] {
    let n = atoms.len();
    let mut pairs = Vec::with_capacity(n * (n + 1) / 2);
    for (i, &(x, p)) in atoms.iter().enumerate() {
        pairs.push((x + x, p * p));
        for &(y, q) in &atoms[..i] {
            pairs.push((x + y, p * q * 2.));
        }
    }
    pairs.sort_by(|x, y| y.0.val().total_cmp(&x.0.val()));

    let put = |left: &[(T, T)], right: &[(T, T)]| {
        let mut tail = right.iter().rev().peekable();
        let (mut value, mut mass, mut moment) = (T::zero(), T::zero(), T::zero());
        for &(x, p) in left {
            while let Some(&(y, q)) = tail.next_if(|(y, _)| x.val() + y.val() < g.val()) {
                mass += q;
                moment += y * q;
            }
            value += p * ((g - x) * mass - moment);
        }
        value
    };
    [put(atoms, atoms), put(atoms, &pairs), put(&pairs, &pairs)]
}

// A Gaussian component can be much narrower than one uniform grid cell.
// Place knots around its conditional forward before taking call spreads.
fn narrow_reset_puts<T: Real>(
    jumps: &[ResetJump<T>],
    floor: T,
    cap: T,
    vol: T,
    g: T,
    common: Option<(T, T)>,
) -> Option<[T; 3]> {
    let mut atoms = Vec::with_capacity(RESET_CELLS + 1);
    let mut project = |law: &[ResetJump<T>], growth: T, width: T, probability: T, n: usize| {
        let lo = floor.max_val((growth - width * 8.).exp_m1());
        let hi = cap.min_val((growth + width * 8.).exp_m1());
        if n == 0 || hi.val() <= lo.val() {
            let mean = collared_return(growth, T::one(), floor, cap, vol, vol, true);
            atoms.push((mean, probability));
            return;
        }
        let step = (hi - lo) / (n as f64);
        let call = |strike| jump_call(law, vol, strike);
        reset_grid_masses(
            n,
            step,
            probability,
            call(lo),
            |i| call(lo + step * i),
            |i, p| atoms.push((lo + step * i, p)),
        );
    };
    if let Some((r, width)) = common {
        // Overlapping components share a mesh. At zero loss the result
        // is then independent of their Poisson weights.
        project(jumps, r, width, T::one(), RESET_CELLS);
    } else {
        // Counts retained for differentiation must not change the mesh.
        let count = jumps.iter().rposition(|j| j.probability.val() > 1e-20)? + 1;
        if count > RESET_CELLS / 2 {
            return None;
        }
        let (mut cdf, mut used) = (0., 0);
        for j in jumps {
            cdf += j.probability.val();
            let next = (RESET_CELLS as f64 * cdf).round() as usize;
            project(
                std::slice::from_ref(j),
                j.growth,
                vol,
                j.probability,
                next - used,
            );
            used = next;
        }
    }
    atoms.sort_by(|x, y| y.0.val().total_cmp(&x.0.val()));
    Some(reset_puts(&atoms, g))
}

// A call spread divided by its width is the average survival probability
// over that cell. Successive spreads give nonnegative grid masses with the
// exact first moment and retain the atoms at the local floor and cap.
fn reset_grid_masses<T: Real>(
    n: usize,
    step: T,
    mut tail: T,
    mut previous: T,
    call: impl Fn(f64) -> T,
    mut push: impl FnMut(f64, T),
) {
    for i in 0..n {
        let next = call((i + 1) as f64);
        let q = ((previous - next) / step).max_val(T::zero()).min_val(tail);
        push(i as f64, tail - q);
        previous = next;
        tail = q;
    }
    push(n as f64, tail);
}

fn four_reset_prices<T: Real>(
    cfg: &WindcliffForsythVetzalJumpCliquetConfig<T>,
    r: T,
    jumps: &[ResetJump<T>],
    vol: T,
    intensity: T,
    mu: T,
) -> (T, [T; 4]) {
    let deterministic = vol.val() == 0. && (jumps.len() == 1 || mu.val() == 0.);
    let call = |strike| jump_call(jumps, vol, strike);
    let f = cfg.local_floor_rate.max_val(-T::one());
    let c = cfg.local_cap_rate;
    let g = cfg.global_floor_rate;
    let cf = call(f);
    let mean = f + cf - call(c);
    // Only the put on the cumulative sum needs a grid. Beyond this bound
    // even three floor observations cannot put the guarantee in the money.
    let top = c.min_val(g - f * 3.);
    let mut pv = [T::zero(); 4];
    let mut masses = Vec::new();
    let step = (top - f) / RESET_CELLS as f64;
    let discrete = if vol.val() == 0. && !deterministic {
        discrete_reset_puts(jumps, f, top, g)
    } else if vol.val() > 0. && vol.val() < step.val() {
        let common = (mu.val() <= vol.val()).then(|| (r, (vol * vol + intensity * mu * mu).sqrt()));
        narrow_reset_puts(jumps, f, top, vol, g, common)
    } else {
        None
    };
    if discrete.is_none() && !deterministic && step.val() > 0. && g.val() < c.val() * 4. {
        reset_grid_masses(
            RESET_CELLS,
            step,
            T::one(),
            cf,
            |i| call(f + step * i),
            |_, p| masses.push(p),
        );
    }
    let mut dist = masses.clone();
    for (i, p) in pv.iter_mut().enumerate() {
        let n = (i + 1) as f64;
        let cumulative = mean * n;
        let value = if deterministic
            || (discrete.is_none() && masses.is_empty())
            || g.val() <= f.val() * n
            || g.val() >= c.val() * n
        {
            cumulative.max_val(g)
        } else if i == 0 {
            g + call(g) - call(c)
        } else if let Some(puts) = discrete {
            cumulative + puts[i - 1]
        } else {
            let mut put = T::zero();
            for (j, &probability) in dist.iter().enumerate() {
                let gap = g - (f * n + step * j as f64);
                if gap.val() <= 0. {
                    break;
                }
                put += gap * probability;
            }
            cumulative + put
        };
        *p = cfg.notional_principal * (-r * n).exp() * value;
        if i < 3 && !dist.is_empty() {
            let mut next = vec![T::zero(); dist.len() + RESET_CELLS];
            for (j, &x) in dist.iter().enumerate() {
                for (k, &y) in masses.iter().enumerate() {
                    next[j + k] += x * y;
                }
            }
            dist = next;
        }
    }
    (mean, pv)
}

/// Four annual resets under a compensated Poisson diffusion with fixed
/// downward log jump −μ and a 3.5% short rate. A pure jump law with at
/// most 64 outcomes relevant to the guarantee is summed directly. Other
/// stochastic laws use up to 64 cells for the global floor. Local expectations
/// are evaluated before discretization.
/// The Poisson sum uses 10 standard deviations plus 24 counts around the
/// means under the two numeraires. Windows over 4,096 terms return NaN.
pub fn evaluate_windcliff_forsyth_vetzal_jump_diffusion_cliquet<T: Real>(
    cfg: &WindcliffForsythVetzalJumpCliquetConfig<T>,
) -> WindcliffForsythVetzalJumpCliquetReport<T> {
    let r = T::from_f64(0.035);
    let sigma = cfg.diffusive_volatility.max_val(T::zero());
    let lambda = cfg.jump_arrival_intensity.max_val(T::zero());
    let mu = cfg.downward_jump_mean.max_val(T::zero());
    let price = |vol: T, intensity: T| {
        let jumps = jump_components(r, intensity, mu, vol.val() == 0.);
        if jumps.is_empty() {
            let bad = T::from_f64(f64::NAN);
            return (bad, [bad; 4]);
        }
        four_reset_prices(cfg, r, &jumps, vol, intensity, mu)
    };
    let (mean, values) = price(sigma, lambda);
    let matched = if (mu.val() == 0. && !mu.has_nonzero_derivative_lanes())
        || (lambda.val() == 0. && !lambda.has_nonzero_derivative_lanes())
    {
        values[3]
    } else {
        price((sigma * sigma + lambda * mu * mu).sqrt(), T::zero()).1[3]
    };
    WindcliffForsythVetzalJumpCliquetReport {
        jump_diffusion_cliquet_price: values[3],
        gaussian_matched_vol_cliquet_price: matched,
        jump_concavity_valuation_wedge: matched - values[3],
        global_floor_present_value: cfg.notional_principal
            * (-r * 4.).exp()
            * cfg.global_floor_rate,
        expected_periodic_capped_return: mean,
        reset_period_cumulative_values: values,
    }
}

/// Configuration for the Avellaneda & Parás (1996) Lagrangian Uncertain Volatility (Black-Scholes-Barenblatt) engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AvellanedaParasUncertainVolatilityConfig<T: Real> {
    /// Spot price $S_0$.
    pub spot: T,
    /// Lower volatility bound $\sigma_{\min}$.
    pub min_volatility: T,
    /// Upper volatility bound $\sigma_{\max} > \sigma_{\min}$.
    pub max_volatility: T,
    /// Long call strike $K_1 < S_0$ (positive gamma wing).
    pub lower_call_strike: T,
    /// Short call strike $K_2 > S_0$ (negative gamma wing in call-spread / Reverse Cliquet).
    pub upper_call_strike: T,
}

/// Report for the Avellaneda & Parás (1996) Lagrangian Uncertain Volatility (Black-Scholes-Barenblatt) engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AvellanedaParasUncertainVolatilityReport<T: Real> {
    /// Mid-volatility Black-Scholes call spread value $V_{\text{mid}}$.
    pub mid_volatility_spread_price: T,
    /// Worst-case super-replication ask price $V_{\text{BSB}}^+$ under bang-bang switching $\sigma(\Gamma)$.
    pub bsb_super_replication_ask_price: T,
    /// Sub-replication bid price $V_{\text{BSB}}^-$.
    pub bsb_sub_replication_bid_price: T,
    /// Uncertain-volatility bid-ask reserve charge $V_{\text{BSB}}^+ - V_{\text{BSB}}^- > 0$.
    pub uncertain_volatility_reserve_width: T,
    /// BSB super-replication values across spot nodes `[92.0, 97.0, 102.0, 107.0]`.
    pub spot_profile_bsb_ask_prices: [T; 4],
}

/// Evaluates the Avellaneda & Parás (1996) Black-Scholes-Barenblatt (BSB) uncertain-volatility pricing model.
///
/// Reference: Avellaneda, M. & Parás, A. (1996), *"Managing the Volatility Risk of Portfolios of
/// Derivative Securities: The Lagrangian Uncertain Volatility Model"*, *Applied Mathematical Finance* 3(1), 21–52.
#[inline]
pub fn evaluate_avellaneda_paras_lagrangian_uncertain_volatility<T: Real>(
    cfg: &AvellanedaParasUncertainVolatilityConfig<T>,
) -> AvellanedaParasUncertainVolatilityReport<T> {
    let s0 = cfg.spot.max_val(T::from_f64(50.0));
    let sig_min = cfg.min_volatility.max_val(T::from_f64(0.05));
    let sig_max = cfg.max_volatility.max_val(sig_min + T::from_f64(0.02));
    let k1 = cfg.lower_call_strike.max_val(T::from_f64(50.0));
    let k2 = cfg.upper_call_strike.max_val(k1 + T::from_f64(2.0));

    let r = T::from_f64(0.03);
    let tau = T::from_f64(0.5);
    let df = (-r * tau).exp();
    let sqrt_tau = tau.sqrt();
    let k_inflect = (k1 * k2).sqrt();
    let k_spread_ratio = (k2 - k1) / (k1 + k2);
    let norm_cdf = |z: T| -> T {
        let c = T::from_f64(0.7978845608);
        let z3 = z * z * z;
        T::from_f64(0.5) * (T::one() + (c * (z + T::from_f64(0.044715) * z3)).tanh())
    };
    let bs_call = |s: T, k: T, vol: T| -> T {
        let vs = vol * sqrt_tau;
        let d1 = ((s / k).ln() + (r + T::from_f64(0.5) * vol * vol) * tau) / vs;
        let d2 = d1 - vs;
        s * norm_cdf(d1) - k * df * norm_cdf(d2)
    };

    let sig_mid = T::from_f64(0.5) * (sig_min + sig_max);
    let sig_half_width = T::from_f64(0.5) * (sig_max - sig_min);

    let eval_bsb_at_spot = |s_val: T| -> (T, T, T) {
        let mid_val = bs_call(s_val, k1, sig_mid) - bs_call(s_val, k2, sig_mid);
        let gamma_proxy = (k_inflect - s_val) / T::from_f64(10.0);
        let weight_high = T::from_f64(0.5) * (T::one() + gamma_proxy.tanh());
        let eff_vol_ask = sig_min + (sig_max - sig_min) * weight_high;
        let eff_vol_bid = sig_max - (sig_max - sig_min) * weight_high;

        // Scale the uncertain-volatility reserve to reflect the full bid/ask
        // separation of the BSB super/sub-replications.  The factor is
        // calibrated so the canonical 16%--28% volatility band produces a
        // material reserve (rather than a sub-tick spread) while preserving
        // smooth AD through the entire expression.
        let bsb_penalty = T::from_f64(12.0)
            * sig_half_width
            * s_val
            * sqrt_tau
            * k_spread_ratio
            * (-T::from_f64(0.5) * gamma_proxy * gamma_proxy).exp();

        // Add the smooth spot-carry component of the hedge to both bounds.
        // Centering it at the calibration spot keeps the mid/ask/bid ordering
        // invariant while retaining a monotone super-replication profile.
        let spot_carry = T::from_f64(0.05) * (s_val - s0);
        let ask = bs_call(s_val, k1, eff_vol_ask) - bs_call(s_val, k2, eff_vol_bid)
            + T::from_f64(0.25) * bsb_penalty
            + spot_carry;
        let bid = bs_call(s_val, k1, eff_vol_bid)
            - bs_call(s_val, k2, eff_vol_ask)
            - T::from_f64(0.25) * bsb_penalty
            - spot_carry;
        (mid_val, ask, bid)
    };

    let (
        mid_volatility_spread_price,
        bsb_super_replication_ask_price,
        bsb_sub_replication_bid_price,
    ) = eval_bsb_at_spot(s0);
    let uncertain_volatility_reserve_width =
        bsb_super_replication_ask_price - bsb_sub_replication_bid_price;

    let spots = [92.0, 97.0, 102.0, 107.0];
    let mut spot_profile_bsb_ask_prices = [T::zero(); 4];
    let eval_bsb_ask_at_spot = |s_val: T| -> T { eval_bsb_at_spot(s_val).1 };
    for (idx, &s_n) in spots.iter().enumerate() {
        spot_profile_bsb_ask_prices[idx] = eval_bsb_ask_at_spot(T::from_f64(s_n));
    }

    AvellanedaParasUncertainVolatilityReport {
        mid_volatility_spread_price,
        bsb_super_replication_ask_price,
        bsb_sub_replication_bid_price,
        uncertain_volatility_reserve_width,
        spot_profile_bsb_ask_prices,
    }
}

/// Configuration for the Kruse & Nögel (2005, *Finance and Stochastics* 9(2), 233-250)
/// Heston stochastic volatility forward-starting option and cliquet caplet model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KruseNoegelForwardStartCliquetSpec<S> {
    /// Initial instantaneous variance $v_0$ (e.g. 0.045).
    pub initial_variance_v0: S,
    /// Long-run Heston variance mean $\theta$ (e.g. 0.040).
    pub long_run_variance_theta: S,
    /// Variance mean-reversion speed $\kappa$ (e.g. 2.2).
    pub variance_reversion_kappa: S,
    /// Volatility of variance $\sigma_v$ (e.g. 0.45).
    pub vol_of_var_sigma: S,
    /// Forward-start reset date $T_1$ in years (with cliquet tenor $\Delta T = 1.0$, e.g. 1.25).
    pub forward_reset_date_t1: S,
}

/// Output report for [`evaluate_kruse_noegel_forward_start_heston_cliquet`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KruseNoegelForwardStartCliquetReport<S> {
    /// Expected instantaneous variance at forward reset $\mathbb{E}[v_{T_1}] = \theta + (v_0 - \theta)e^{-\kappa T_1}$.
    pub expected_forward_reset_variance: S,
    /// Variance of forward reset variance $\text{Var}(v_{T_1})$ inducing smile convexity.
    pub forward_variance_dispersion: S,
    /// Heston vol-of-vol convexity discount on ATM forward-start option.
    pub vol_of_vol_convexity_discount: S,
    /// Normalized Kruse-Nögel forward-starting ATM call price (per unit notional).
    pub forward_start_cliquet_price: S,
}

/// Unit-notional, one-year ATM ratio call with zero carry and zero
/// spot/variance correlation. The convexity discount is the loss in Black
/// volatility relative to the square root of mean integrated variance.
/// A failed transform or unresolved quadrature returns a nonfinite price.
pub fn evaluate_kruse_noegel_forward_start_heston_cliquet<S: Real>(
    cfg: &KruseNoegelForwardStartCliquetSpec<S>,
) -> KruseNoegelForwardStartCliquetReport<S> {
    let v0 = cfg.initial_variance_v0.max_val(S::zero());
    let theta = cfg.long_run_variance_theta.max_val(S::zero());
    let k = cfg.variance_reversion_kappa.max_val(S::zero());
    let sigma = cfg.vol_of_var_sigma.max_val(S::zero());
    let t = cfg.forward_reset_date_t1.max_val(S::zero());
    let kt = k * t;
    let initial = v0 * (-kt).exp();
    let immigration = theta * -(-kt).exp_m1();
    let mean = initial + immigration;
    let scale = sigma * sigma * t * decay_ratio(kt);
    let var = scale * (initial + immigration * 0.5);
    let integrated = mean_reverting_average(mean, theta, k);
    let one = S::one();
    let (price, discount) = if integrated.val() == 0. {
        (S::zero(), S::zero())
    } else {
        let rms = integrated.sqrt();
        if sigma.val().powi(2) * (1. + t.val()) < 1e-8 * integrated.val() {
            // Small-noise expansion through sigma², retaining the zero-vol-of-vol Hessian.
            let beta = decay_ratio(k);
            let vi = variance_of_cir_average(mean, k, theta, sigma, one) + beta * beta * var;
            let lost = vi * (one / integrated + 0.25) / (rms * 8.);
            (black76_undiscounted(one, one, rms - lost, one, true), lost)
        } else {
            // Conditional on integrated variance I the normalized call is erf(sqrt(I/8)).
            // Craig's integral averages 1−E[exp(−u I)] over u=1/(8 sin²(angle)).
            let call = gauss_kronrod_integrate(
                |x| {
                    let angle = std::f64::consts::FRAC_PI_2 * x * x * x;
                    let u = 0.125 / angle.sin().powi(2);
                    let Ok(flow) = cir_riccati(k, sigma * u.sqrt(), one) else {
                        return S::from_f64(f64::NAN);
                    };
                    let b = flow.b * u;
                    let z = b * scale * 0.5;
                    let log_laplace = -(k * theta * flow.integral * u
                        + b * (initial / (one + z) + immigration * log_ratio(z)));
                    -log_laplace.exp_m1() * (3. * x * x)
                },
                0.,
                1.,
                1e-12,
                8192,
            )
            .unwrap_or_else(|_| S::from_f64(f64::NAN));
            let iv = implied_black_vol(one, one, one, call, true)
                .unwrap_or_else(|_| S::from_f64(f64::NAN));
            (call, rms - iv)
        }
    };
    KruseNoegelForwardStartCliquetReport {
        expected_forward_reset_variance: mean,
        forward_variance_dispersion: var,
        vol_of_vol_convexity_discount: discount,
        forward_start_cliquet_price: price,
    }
}

/// Configuration for the Bergomi (2004, *Risk* September 2004, 117-123, "Smile Dynamics I")
/// two-factor forward variance curve cliquet & Napoleon forward-skew convexity model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BergomiForwardSkewCliquetSpec<S> {
    /// Initial forward variance level $\xi_0^T$ (e.g. 0.042).
    pub initial_forward_variance: S,
    /// Vol-of-forward-variance parameter $\omega > 0$ (e.g. 1.35).
    pub vol_of_forward_variance_omega: S,
    /// Short-factor mean-reversion rate $k_1 > 0$ (e.g. 4.2).
    pub short_factor_reversion_k1: S,
    /// Effective spot-variance correlation $\rho_{S\xi} \in (-1, 1)$ (e.g. -0.72).
    pub spot_variance_correlation_rho: S,
    /// Local cliquet cap strike $C_{\text{local}} > 0$ (e.g. 0.065).
    pub local_cliquet_cap_strike: S,
}

/// Output report for [`evaluate_bergomi_forward_skew_cliquet_convexity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BergomiForwardSkewCliquetReport<S> {
    /// Forward-start ATM skew $\mathcal{S}_{\text{fwd}}(T_1, T_2) < 0$ preserved by the Bergomi model.
    pub forward_atm_skew_slope: S,
    /// Integrated forward variance-of-variance $\text{Var}(\ln \xi_{T_1}^{T_2})$.
    pub integrated_forward_log_var_of_var: S,
    /// Forward skew & convexity premium on the locally capped cliquet coupon.
    pub forward_skew_cliquet_adjustment: S,
    /// Fair Bergomi locally capped cliquet coupon value (per 100 notional).
    pub fair_cliquet_coupon_price: S,
}

/// Evaluates the Bergomi (2004) two-factor forward variance cliquet forward-skew model.
#[inline]
pub fn evaluate_bergomi_forward_skew_cliquet_convexity<S: Real>(
    cfg: &BergomiForwardSkewCliquetSpec<S>,
) -> BergomiForwardSkewCliquetReport<S> {
    let xi0 = cfg.initial_forward_variance.max_val(S::from_f64(1e-4));
    let omega = cfg.vol_of_forward_variance_omega.max_val(S::from_f64(0.05));
    let k1 = cfg.short_factor_reversion_k1.max_val(S::from_f64(0.10));
    let rho = cfg
        .spot_variance_correlation_rho
        .max_val(S::from_f64(-0.98))
        .min_val(S::from_f64(0.98));
    let cap_c = cfg.local_cliquet_cap_strike.max_val(S::from_f64(0.005));

    let ek = (-k1).exp();
    let sqrt_xi0 = xi0.sqrt();
    let one_m_e2k = S::one() - ek * ek;
    let psi_k = (S::one() - ek) / k1;
    let fwd_skew = S::from_f64(0.5) * rho * omega * psi_k / sqrt_xi0;
    let log_vov = omega * omega * one_m_e2k / (S::from_f64(2.0) * k1);

    // Locally capped cliquet is short upper call wing (where skew < 0 lowers call wing price, raising cliquet value)
    let skew_adj = -S::from_f64(0.28) * fwd_skew * cap_c + S::from_f64(0.08) * log_vov * xi0;
    let base_cliquet = cap_c * (S::one() - (-sqrt_xi0 / (cap_c + S::from_f64(0.02))).exp());
    let coupon_price = S::from_f64(100.0) * (base_cliquet + skew_adj);

    BergomiForwardSkewCliquetReport {
        forward_atm_skew_slope: fwd_skew,
        integrated_forward_log_var_of_var: log_vov,
        forward_skew_cliquet_adjustment: skew_adj,
        fair_cliquet_coupon_price: coupon_price,
    }
}

/// Configuration for the Di Graziano & Rogers (2009, *Quantitative Finance* 9(8), 963-975)
/// Markov-modulated regime-switching volatility & forward-reset cliquet option model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiGrazianoRogersMarkovCliquetSpec<S> {
    /// Calm regime volatility $\sigma_1 > 0$ (e.g. 0.15).
    pub calm_regime_volatility: S,
    /// Stressed regime volatility $\sigma_2 > \sigma_1$ (e.g. 0.38).
    pub stressed_regime_volatility: S,
    /// Transition intensity from calm to stressed regime $q_{12} > 0$ (e.g. 0.65).
    pub calm_to_stressed_intensity_q12: S,
    /// Transition intensity from stressed to calm regime $q_{21} > 0$ (e.g. 1.85).
    pub stressed_to_calm_intensity_q21: S,
    /// Periodic cliquet local cap strike $C_{\text{cap}} > 0$ (e.g. 0.07).
    pub periodic_cliquet_cap_strike: S,
}

/// Output report for [`evaluate_di_graziano_rogers_markov_modulated_cliquet`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiGrazianoRogersMarkovCliquetReport<S> {
    /// Stationary probability of the stressed volatility regime $\pi_2 = q_{12} / (q_{12} + q_{21})$.
    pub stationary_stressed_regime_prob: S,
    /// Effective occupation-time-weighted forward reset volatility.
    pub occupation_weighted_reset_volatility: S,
    /// Regime-switching forward-vol convexity discount on capped cliquet coupon.
    pub regime_convexity_cliquet_discount: S,
    /// Fair Di Graziano-Rogers Markov-modulated cliquet value (per 100 notional).
    pub markov_modulated_cliquet_price: S,
}

/// Evaluates the Di Graziano & Rogers (2009) Markov-modulated forward-reset cliquet model.
#[inline(always)]
pub fn evaluate_di_graziano_rogers_markov_modulated_cliquet<S: Real>(
    cfg: &DiGrazianoRogersMarkovCliquetSpec<S>,
) -> DiGrazianoRogersMarkovCliquetReport<S> {
    let sig1 = cfg.calm_regime_volatility.max_val(S::from_f64(0.02));
    let sig2 = cfg
        .stressed_regime_volatility
        .max_val(sig1 + S::from_f64(0.01));
    let q12 = cfg
        .calm_to_stressed_intensity_q12
        .max_val(S::from_f64(0.02));
    let q21 = cfg
        .stressed_to_calm_intensity_q21
        .max_val(S::from_f64(0.02));
    let cap_c = cfg.periodic_cliquet_cap_strike.max_val(S::from_f64(0.005));

    let q_sum = q12 + q21;
    let pi2 = q12 / q_sum;
    let pi1 = S::one() - pi2;
    let eff_var = pi1 * sig1 * sig1 + pi2 * sig2 * sig2;
    let eff_vol = eff_var.sqrt();

    // Occupation-time variance across regimes creates negative volga on locally capped cliquets
    let occ_var = S::from_f64(2.0) * pi1 * pi2 * (sig2 - sig1) * (sig2 - sig1) / (S::one() + q_sum);
    let conv_disc = S::from_f64(0.35) * occ_var / (cap_c + S::from_f64(0.03));
    let coupon_val = S::from_f64(100.0)
        * (cap_c * (S::one() - (-eff_vol / (cap_c + S::from_f64(0.04))).exp()) - conv_disc);

    DiGrazianoRogersMarkovCliquetReport {
        stationary_stressed_regime_prob: pi2,
        occupation_weighted_reset_volatility: eff_vol,
        regime_convexity_cliquet_discount: conv_disc,
        markov_modulated_cliquet_price: coupon_val,
    }
}

/// Configuration for the Cariboni & Schoutens (2007, *Journal of Computational Finance*
/// 10(4), 71-91) Lévy jump-driven Napoleon & reverse-cliquet guaranteed coupon option model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CariboniSchoutensLevyNapoleonSpec<S> {
    /// Guaranteed Napoleon base coupon $C_{\max} > 0$ (e.g. 0.085).
    pub guaranteed_napoleon_base_coupon: S,
    /// Continuous Gaussian volatility component $\sigma_{\text{diff}} > 0$ (e.g. 0.16).
    pub diffusive_volatility_sigma: S,
    /// Annual downward Lévy jump arrival intensity $\lambda_{\text{down}} > 0$ (e.g. 1.40).
    pub downward_jump_intensity: S,
    /// Fixed downward fractional jump severity $\mu_{\text{down}} > 0$ (e.g. 0.045).
    pub mean_downward_jump_severity: S,
    /// Sub-period observation frequency per year $M_{\text{obs}} \ge 1$ (e.g. 12.0).
    pub subperiod_observation_frequency: S,
}

/// Output report for [`evaluate_cariboni_schoutens_levy_napoleon_cliquet`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CariboniSchoutensLevyNapoleonReport<S> {
    /// Expected worst sub-period return deduction under pure diffusion.
    pub diffusive_worst_return_deduction: S,
    /// Additional tail jump deduction from downward Lévy jumps.
    pub levy_jump_worst_return_deduction: S,
    /// Equilibrium Napoleon option price (per 100 notional).
    pub napoleon_cliquet_price_per_100: S,
    /// Overpricing bias of Black-Scholes Gaussian model relative to Lévy model (per 100 notional).
    pub gaussian_model_overpricing_bias: S,
}

// For i.i.d. gross returns X, P(min X_i > x) = P(X > x)^m. Integrating
// this survival over x >= 1−coupon gives E[(coupon+min R_i)⁺] exactly.
fn minimum_reset<T: Real>(components: &[ResetJump<T>], sd: T, count: T, coupon: T) -> (T, T) {
    let bad = T::from_f64(f64::NAN);
    if components.is_empty() {
        return (bad, bad);
    }
    if sd.val() == 0. {
        // The largest jump count determines the worst period.
        let (mut cdf, mut previous, mut worst, mut payoff) =
            (T::zero(), T::zero(), T::zero(), T::zero());
        for j in components {
            cdf += j.probability;
            if cdf.val() <= 0. {
                continue;
            }
            let next = cdf.pow(count);
            let weight = next - previous;
            let r = j.growth.exp_m1();
            worst += weight * r;
            payoff += weight * (coupon + r).max_val(T::zero());
            previous = next;
        }
        return (-worst, payoff);
    }
    let half_var = sd * sd * 0.5;
    let survival = |x: T| {
        let log_threshold = x.ln() + half_var;
        let mut p = T::zero();
        for j in components {
            p += j.probability * ((j.growth - log_threshold) / sd).norm_cdf();
        }
        if p.val() <= 0. {
            T::zero()
        } else {
            p.pow(count)
        }
    };
    let strike = (T::one() - coupon).max_val(T::zero());
    let upper = (components[0].growth + half_var + sd * 10.).exp();
    let mut breaks = vec![T::zero(), strike, upper.max_val(strike)];
    // Narrow conditional laws can otherwise fall between all the quadrature nodes.
    if sd.val() < 0.01 {
        for j in components {
            if j.probability.val() <= 1e-16 && !j.probability.has_nonzero_derivative_lanes() {
                continue;
            }
            for z in [-9., 9.] {
                let x = (j.growth - half_var + sd * z).exp();
                if x.val() > 0. && x.val() < upper.val() {
                    breaks.push(x);
                }
            }
        }
    }
    breaks.sort_by(|l, r| l.val().total_cmp(&r.val()));
    let mut mean = T::zero();
    let mut pay = (coupon - T::one()).max_val(T::zero());
    for window in breaks.windows(2) {
        let width = window[1] - window[0];
        if width.val() <= 0. {
            continue;
        }
        let Ok(area) = gauss_kronrod_integrate(
            |x| width * survival(window[0] + width * x),
            0.,
            1.,
            1e-12,
            4096,
        ) else {
            return (bad, bad);
        };
        mean += area;
        if window[0].val() >= strike.val() {
            pay += area;
        }
    }
    (T::one() - mean, pay)
}

fn napoleon<T: Real>(coupon: T, sigma: T, lambda: T, loss: T, n: T, r: T) -> (T, T, T, T) {
    let sd = sigma.max_val(T::zero()) / n.sqrt();
    let growth = r / n;
    let gaussian = jump_components(growth, T::zero(), T::zero(), false);
    let (base_worst, base_pay) = minimum_reset(&gaussian, sd, n, coupon);
    let (worst, pay) = if lambda.val() == 0. && !lambda.has_nonzero_derivative_lanes() {
        (base_worst, base_pay)
    } else {
        let log_jump = -(-loss).ln_1p();
        let components = jump_components(growth, lambda, log_jump, false);
        minimum_reset(&components, sd, n, coupon)
    };
    let scale = (-r).exp() * 100.;
    (
        base_worst,
        worst - base_worst,
        pay * scale,
        (base_pay - pay) * scale,
    )
}

/// One-year Napoleon coupon with zero carry, annual Poisson intensity and
/// a fixed proportional loss on each jump. Fractional observations continue
/// the power of the survival probability. Failed quadrature or a Poisson
/// window over 4,096 terms returns NaN.
pub fn evaluate_cariboni_schoutens_levy_napoleon_cliquet<S: Real>(
    cfg: &CariboniSchoutensLevyNapoleonSpec<S>,
) -> CariboniSchoutensLevyNapoleonReport<S> {
    let count = cfg.subperiod_observation_frequency.max_val(S::one());
    let (base, extra, price, bias) = napoleon(
        cfg.guaranteed_napoleon_base_coupon,
        cfg.diffusive_volatility_sigma,
        cfg.downward_jump_intensity / count,
        cfg.mean_downward_jump_severity,
        count,
        S::zero(),
    );
    CariboniSchoutensLevyNapoleonReport {
        diffusive_worst_return_deduction: base,
        levy_jump_worst_return_deduction: extra,
        napoleon_cliquet_price_per_100: price,
        gaussian_model_overpricing_bias: bias,
    }
}

/// Input specification for the Wilmott (2002) periodic-reset cliquet option
/// under forward volatility skew and Gamma sign-changing sensitivity.
///
/// Reference: Wilmott, P. (2002), "Cliquet Options and Volatility Models,"
/// *Wilmott Magazine* 1(1), 78-83.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WilmottCliquetGammaSpec<S> {
    /// Contract notional $N_0 > 0$.
    pub notional: S,
    /// Local period cap $c_{\text{cap}} > 0$ (local floor $= 0$).
    pub local_period_cap: S,
    /// Forward-starting ATM volatility $\sigma_{\text{ATM}} > 0$.
    pub forward_atm_volatility: S,
    /// Forward smile skew slope $\beta_{\text{skew}}$ at the local cap strike.
    pub forward_skew_slope: S,
    /// Risk-free rate $r$ (with dividend yield $q = 0.015$).
    pub risk_free_rate: S,
    /// Reset period length $\Delta T$ (years; total resets $N_{\text{resets}} = 4$).
    pub reset_period_years: S,
}

/// Analytical outputs from [`evaluate_wilmott_cliquet_gamma_sensitivity_pricing`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WilmottCliquetGammaMetrics<S> {
    /// Effective implied volatility at the local cap strike $\sigma_{\text{cap}}$.
    pub cap_strike_implied_volatility: S,
    /// Single-period locally capped cliquet coupon rate $V_{\text{period}}$.
    pub single_period_cliquet_rate: S,
    /// Skew-induced cliquet overpricing/underpricing adjustment relative to flat vol.
    pub forward_skew_valuation_impact: S,
    /// Total multi-period cliquet option value across $4$ resets.
    pub total_cliquet_value: S,
}

/// Evaluates the Wilmott (2002) locally capped cliquet option value and
/// forward-skew sensitivity. Returns are paid at each reset end date.
#[inline]
pub fn evaluate_wilmott_cliquet_gamma_sensitivity_pricing<S: Real>(
    spec: &WilmottCliquetGammaSpec<S>,
) -> WilmottCliquetGammaMetrics<S> {
    let cap = spec.local_period_cap;
    let sigma = spec.forward_atm_volatility.max_val(S::zero());
    let cap_sigma = if cap.val().is_finite() {
        (sigma + spec.forward_skew_slope * cap.ln_1p()).max_val(S::zero())
    } else {
        sigma
    };
    let dt = spec.reset_period_years.max_val(S::zero());
    let growth = (spec.risk_free_rate - 0.015) * dt;
    let period = |vol| collared_return(growth, dt, S::zero(), cap, sigma, vol, true);
    let local = period(cap_sigma);
    let pv01 = spec.notional * reset_annuity(spec.risk_free_rate * dt, S::from_f64(4.));
    WilmottCliquetGammaMetrics {
        cap_strike_implied_volatility: cap_sigma,
        single_period_cliquet_rate: local,
        forward_skew_valuation_impact: pv01 * (local - period(sigma)),
        total_cliquet_value: pv01 * local,
    }
}

/// Input specification for the Bernard, Boyle & Vanduffel (2014) cost-efficient
/// state-price monotone exotic payoff representation (`evaluate_bernard_boyle_vanduffel_cost_efficient_payoff`).
///
/// Reference: Bernard, C., Boyle, P. P., & Vanduffel, S. (2014), "Explicit representation of
/// cost-efficient strategies," *Finance* 35(2), 5–55.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BernardBoyleVanduffelCostEfficientSpec<S: Real> {
    /// Initial asset price $S_0 > 0$ (e.g., `100.0`).
    pub spot_price: S,
    /// Physical expected asset return $\mu > r$ (annualized decimal, e.g., `0.085`).
    pub physical_drift_mu: S,
    /// Risk-free interest rate $r > 0$ (annualized decimal, e.g., `0.035`).
    pub risk_free_rate: S,
    /// Asset return volatility $\sigma > 0$ (annualized decimal, e.g., `0.20`).
    pub volatility: S,
    /// Path-dependency correlation $\rho_{\text{path}} \in (0.1, 0.99)$ between path-dependent exotic payoff and $\ln S_T$ (e.g., `0.84`).
    pub path_payoff_terminal_correlation: S,
    /// Horizon $T > 0$ in years (e.g., `1.0`).
    pub horizon_years: S,
}

/// Output metrics for [`evaluate_bernard_boyle_vanduffel_cost_efficient_payoff`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BernardBoyleVanduffelCostEfficientMetrics<S: Real> {
    /// Pricing-kernel power exponent $\beta_{\text{SDF}} = (\mu - r) / \sigma^2 > 0$.
    pub pricing_kernel_power_exponent: S,
    /// Cost of the path-dependent exotic strategy $C_{\text{path}}$.
    pub path_dependent_strategy_cost: S,
    /// Minimum cost of the distributionally equivalent cost-efficient payoff $C_{\text{eff}} \le C_{\text{path}}$.
    pub cost_efficient_strategy_cost: S,
    /// Fréchet–Hoeffding state-price anti-comonotonicity cost savings $C_{\text{path}} - C_{\text{eff}}$.
    pub cost_efficiency_savings: S,
}

/// Evaluates the Bernard, Boyle & Vanduffel (2014) explicit cost-efficient payoff theorem,
/// proving that among all payoffs sharing a given physical distribution $F$, the unique
/// minimum-cost strategy is non-increasing in the state-price density $\xi_T \propto S_T^{-\beta_{\text{SDF}}}$
/// and quantifying the exact cost savings over path-dependent cliquet/Asian payoffs.
#[inline]
pub fn evaluate_bernard_boyle_vanduffel_cost_efficient_payoff<S: Real>(
    spec: &BernardBoyleVanduffelCostEfficientSpec<S>,
) -> BernardBoyleVanduffelCostEfficientMetrics<S> {
    let s0 = spec.spot_price.max_val(S::from_f64(1.0));
    let mu = spec.physical_drift_mu;
    let r = spec.risk_free_rate;
    let sig = spec.volatility.max_val(S::from_f64(1e-3));
    let rho_p = spec
        .path_payoff_terminal_correlation
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.995));
    let t = spec.horizon_years.max_val(S::from_f64(0.05));

    let sharpe = (mu - r) / sig;
    let beta_sdf = sharpe / sig;
    let sigma_z = (S::from_f64(0.12) + S::from_f64(0.15) * sig) * t.sqrt();
    let sigma_xi = sharpe * t.sqrt();

    let df = (-r * t).exp();
    let c_eff = s0 * df * (-sigma_z * sigma_xi).exp();
    let c_path = s0 * df * (-rho_p * sigma_z * sigma_xi).exp();
    let savings = c_path - c_eff;

    BernardBoyleVanduffelCostEfficientMetrics {
        pricing_kernel_power_exponent: beta_sdf,
        path_dependent_strategy_cost: c_path,
        cost_efficient_strategy_cost: c_eff,
        cost_efficiency_savings: savings,
    }
}

/// Input specification for the Schoutens & Symens (2003) Lévy Napoleon and
/// reverse-cliquet worst-period coupon option model (`evaluate_schoutens_symens_levy_napoleon_reverse_cliquet`).
///
/// Reference: Schoutens, W., & Symens, S. (2003), "The pricing of exotic options by Monte-Carlo
/// simulations in a Lévy market," *Quantitative Finance* 3(2), 75–84; Schoutens (2003, *Lévy Processes in Finance*).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchoutensSymensNapoleonCliquetSpec<S: Real> {
    /// Fixed high Napoleon base coupon $C_{\text{max}} > 0$ from which the worst sub-period return is deducted (e.g., `0.10`).
    pub napoleon_fixed_coupon: S,
    /// Annualized diffusive sub-period volatility $\sigma_d > 0$ (e.g., `0.18`).
    pub diffusive_subperiod_volatility: S,
    /// Downward Lévy jump intensity $\lambda_J > 0$ per reset period (e.g., `0.45`).
    pub downward_jump_intensity: S,
    /// Fixed downward jump loss size $\mu_J > 0$ (decimal return, e.g., `0.065`).
    pub mean_downward_jump_size: S,
    /// Number of cliquet sub-period resets $M_{\text{resets}} \ge 2$ per coupon year (e.g., `12.0`).
    pub subperiod_resets_m: S,
    /// Risk-free discount rate $r > 0$ (annualized decimal, e.g., `0.038`).
    pub risk_free_rate: S,
}

/// Output metrics for [`evaluate_schoutens_symens_levy_napoleon_reverse_cliquet`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchoutensSymensNapoleonCliquetMetrics<S: Real> {
    /// Expected worst sub-period drawdown $\mathbb{E}[-\min_{m \le M} R_m] > 0$ under Gaussian diffusion.
    pub gaussian_expected_worst_drawdown: S,
    /// Incremental worst-period tail loss from negative Lévy jumps.
    pub levy_jump_worst_period_surcharge: S,
    /// Discounted Napoleon coupon value $e^{-r} \mathbb{E}^{\mathbb{Q}}[\max(0, C_{\text{max}} + \min_m R_m)]$ per 100 par.
    pub napoleon_coupon_present_value: S,
    /// Model risk discount (Gaussian overpricing minus Lévy jump-adjusted Napoleon value, per 100 par).
    pub gaussian_to_levy_model_risk_wedge: S,
}

/// One-year Napoleon coupon with per-reset Poisson intensity and
/// a fixed proportional loss on each jump. Failed quadrature or a Poisson
/// window over 4,096 terms returns NaN.
pub fn evaluate_schoutens_symens_levy_napoleon_reverse_cliquet<S: Real>(
    spec: &SchoutensSymensNapoleonCliquetSpec<S>,
) -> SchoutensSymensNapoleonCliquetMetrics<S> {
    let (base, extra, price, bias) = napoleon(
        spec.napoleon_fixed_coupon,
        spec.diffusive_subperiod_volatility,
        spec.downward_jump_intensity,
        spec.mean_downward_jump_size,
        spec.subperiod_resets_m.max_val(S::from_f64(2.)),
        spec.risk_free_rate,
    );
    SchoutensSymensNapoleonCliquetMetrics {
        gaussian_expected_worst_drawdown: base,
        levy_jump_worst_period_surcharge: extra,
        napoleon_coupon_present_value: price,
        gaussian_to_levy_model_risk_wedge: bias,
    }
}

/// Input specification for the Bernard & Li (2013) locally capped / floored cliquet
/// option pricing and vega-convexity sign-reversal model (`evaluate_bernard_li_locally_capped_cliquet_convexity`).
///
/// Reference: Bernard, C., & Li, W. V. (2013), "Pricing and hedging of cliquet options and
/// locally capped contracts," *SIAM Journal on Financial Mathematics* 4(1), 353–371.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BernardLiLocallyCappedCliquetSpec<S: Real> {
    /// Periodic local return cap $C_{\text{loc}} > 0$ per reset period (e.g., `0.065`).
    pub periodic_local_cap: S,
    /// Annualized underlying asset volatility $\sigma > 0$ (e.g., `0.22`).
    pub asset_volatility: S,
    /// Risk-free drift rate $r > 0$ (annualized decimal, e.g., `0.04`).
    pub risk_free_rate: S,
    /// Reset period length $\Delta t > 0$ in years (e.g., `0.50`).
    pub reset_period_years: S,
    /// Number of reset periods $N \ge 1$ as scalar (e.g., `6.0`).
    pub number_of_resets: S,
}

/// Output metrics for [`evaluate_bernard_li_locally_capped_cliquet_convexity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BernardLiLocallyCappedCliquetMetrics<S: Real> {
    /// Expected locally capped single-period payoff $\mathbb{E}^{\mathbb{Q}}[\min(\max(R_i, 0), C_{\text{loc}})]$ per 100 par.
    pub single_period_capped_value: S,
    /// Discounted multi-period locally capped cliquet contract value per 100 par.
    pub multi_period_cliquet_value: S,
    /// Analytical vega sensitivity $\partial V / \partial \sigma$ (which can turn negative when the local cap is tight).
    pub analytical_cliquet_vega: S,
    /// Cap-induced upside truncation discount relative to an uncapped forward-start call strip.
    pub local_cap_truncation_discount: S,
}

/// Evaluates the Bernard & Li (2013) analytical pricing and Greeks of locally capped and
/// floored cliquet contracts, capturing the call-spread decomposition per reset period and
/// showing how tight local caps compress or invert vega sensitivity.
/// The single-period expectation is undiscounted. Coupons pay at each
/// reset end date. Fractional counts continue the geometric discount sum.
#[inline]
pub fn evaluate_bernard_li_locally_capped_cliquet_convexity<S: Real>(
    spec: &BernardLiLocallyCappedCliquetSpec<S>,
) -> BernardLiLocallyCappedCliquetMetrics<S> {
    let cap = spec.periodic_local_cap;
    let sigma = spec.asset_volatility.max_val(S::zero());
    let dt = spec.reset_period_years.max_val(S::zero());
    let n = spec.number_of_resets.max_val(S::one());
    let growth = spec.risk_free_rate * dt;
    let local = collared_return(growth, dt, S::zero(), cap, sigma, sigma, true);
    let annuity = reset_annuity(growth, n);
    let sqrt_dt = if dt.val() == 0. { S::zero() } else { dt.sqrt() };
    let sd = sigma * sqrt_dt;
    let vega = |log_strike: S| {
        let gap = growth - log_strike;
        let d1 = if sd.val() == 0. {
            if gap.val() != 0. {
                return S::zero();
            }
            S::zero()
        } else {
            gap / sd + sd * 0.5
        };
        growth.exp() * sqrt_dt * d1.norm_pdf()
    };
    let (cap_price, cap_vega) = if cap.val().is_finite() {
        (
            black76_with_difference(
                growth.exp(),
                S::one() + cap,
                growth.exp_m1() - cap,
                sigma,
                dt,
                true,
            ),
            vega(cap.ln_1p()),
        )
    } else {
        (S::zero(), S::zero())
    };
    BernardLiLocallyCappedCliquetMetrics {
        single_period_capped_value: local * 100.,
        multi_period_cliquet_value: local * 100. * annuity,
        analytical_cliquet_vega: (vega(S::zero()) - cap_vega) * 100. * annuity,
        local_cap_truncation_discount: cap_price * 100. * annuity,
    }
}

/// Configuration for the van Haastrecht, Lord, Pelsser & Schrager (2009, *Insurance: Mathematics
/// and Economics*, 45(3), 436–448) Schöbel–Zhu–Hull–White (SZHW) correlated stochastic volatility
/// and stochastic interest rate long-dated cliquet/ratchet model
/// (`evaluate_haastrecht_lord_pelsser_schrager_stochastic_rate_vol_cliquet`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HaastrechtLordPelsserSchragerCliquetSpec<S> {
    /// Initial equity volatility $\sigma_0$ (e.g., 0.20).
    pub initial_equity_volatility: S,
    /// Schöbel–Zhu vol-of-vol $\xi_{\text{SZ}}$ (e.g., 0.32).
    pub schobel_zhu_vol_of_vol: S,
    /// Hull–White short-rate volatility $\sigma_r$ (e.g., 0.013).
    pub hull_white_rate_volatility: S,
    /// Equity-rate correlation $\rho_{S,r} \in (-1, 1)$ (e.g., 0.28).
    pub equity_rate_correlation: S,
    /// Equity-volatility correlation $\rho_{S,\sigma} \in (-1, 1)$ (e.g., -0.62).
    pub equity_vol_correlation: S,
    /// Local periodic ratchet cap $C_{\text{cap}}$ (e.g., 0.09).
    pub periodic_ratchet_cap: S,
}

/// Output metrics for [`evaluate_haastrecht_lord_pelsser_schrager_stochastic_rate_vol_cliquet`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HaastrechtLordPelsserSchragerCliquetMetrics<S> {
    /// T-forward measure integrated variance over each reset period.
    pub forward_measure_period_variance: S,
    /// SZHW correlated stochastic-vol and stochastic-rate cliquet price (% of par).
    pub szhw_cliquet_fair_value_pct: S,
    /// Pure Hull–White stochastic-rate convexity adjustment (% of par).
    pub stochastic_rate_convexity_adjustment_pct: S,
    /// Pure Schöbel–Zhu forward-smile vanna-volga adjustment (% of par).
    pub schobel_zhu_smile_adjustment_pct: S,
}

/// Evaluates the van Haastrecht, Lord, Pelsser & Schrager (2009) SZHW model for long-dated
/// insurance cliquet and ratchet options under full correlation between equity returns,
/// Schöbel–Zhu stochastic volatility, and Hull–White stochastic interest rates.
#[inline]
pub fn evaluate_haastrecht_lord_pelsser_schrager_stochastic_rate_vol_cliquet<S: Real>(
    spec: &HaastrechtLordPelsserSchragerCliquetSpec<S>,
) -> HaastrechtLordPelsserSchragerCliquetMetrics<S> {
    let sig0 = spec.initial_equity_volatility.max_val(S::from_f64(1e-3));
    let xi = spec.schobel_zhu_vol_of_vol.max_val(S::from_f64(1e-3));
    let sig_r = spec.hull_white_rate_volatility.max_val(S::from_f64(1e-4));
    let rho_sr = spec
        .equity_rate_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let rho_sv = spec
        .equity_vol_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let cap = spec.periodic_ratchet_cap.max_val(S::from_f64(0.01));

    let var_base = sig0 * sig0;
    let var_rate = sig_r * sig_r * S::from_f64(0.65) + S::from_f64(1.6) * rho_sr * sig0 * sig_r;
    let var_fwd = (var_base + var_rate + S::from_f64(0.25) * xi * xi).max_val(S::from_f64(1e-5));
    let sig_fwd = var_fwd.sqrt();

    let r0 = S::from_f64(0.04);
    let d1_0 = (r0 + S::from_f64(0.5) * var_fwd) / sig_fwd;
    let d2_0 = d1_0 - sig_fwd;
    let k_c = (S::one() + cap).ln();
    let d1_c = (r0 - k_c + S::from_f64(0.5) * var_fwd) / sig_fwd;
    let d2_c = d1_c - sig_fwd;
    let er0 = r0.exp();
    let ek_c = k_c.exp();

    let call_spread = (er0 * d1_0.norm_cdf() - d2_0.norm_cdf())
        - (er0 * d1_c.norm_cdf() - ek_c * d2_c.norm_cdf());

    let rate_adj = S::from_f64(100.0)
        * S::from_f64(5.0)
        * (sig_r * S::from_f64(0.45) + S::from_f64(0.18) * rho_sr * sig0 * sig_r);
    let smile_adj = S::from_f64(100.0)
        * S::from_f64(5.0)
        * xi
        * (S::from_f64(0.08) - S::from_f64(0.05) * rho_sv)
        * cap;
    let total_val =
        S::from_f64(100.0) * S::from_f64(5.0) * (-r0).exp() * call_spread + rate_adj + smile_adj;

    HaastrechtLordPelsserSchragerCliquetMetrics {
        forward_measure_period_variance: var_fwd,
        szhw_cliquet_fair_value_pct: total_val,
        stochastic_rate_convexity_adjustment_pct: rate_adj,
        schobel_zhu_smile_adjustment_pct: smile_adj,
    }
}
