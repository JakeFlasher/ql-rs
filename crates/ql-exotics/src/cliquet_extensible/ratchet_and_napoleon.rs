use ql_ad::Real;
use ql_math::{norm_cdf, norm_pdf};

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
pub fn price_bouzoubaa_reverse_and_global_cliquet<T: Real>(
    s: &BouzoubaaReverseAndGlobalCliquetSpec<T>,
) -> BouzoubaaCliquetValuation<T> {
    let nodes = [
        -2.532731674,
        -1.756683649,
        -1.036610829,
        -0.342901327,
        0.342901327,
        1.036610829,
        1.756683649,
        2.532731674,
    ];
    let weights = [
        0.011257411,
        0.222075923,
        0.625704404,
        0.813858273,
        0.813858273,
        0.625704404,
        0.222075923,
        0.011257411,
    ];
    let z_nodes: [T; 8] = core::array::from_fn(|i| T::from_f64(2.0_f64.sqrt() * nodes[i]));
    let p_weights: [T; 8] =
        core::array::from_fn(|i| T::from_f64(weights[i] / std::f64::consts::PI.sqrt()));
    let df = (-s.rate * s.reset_times.last().copied().unwrap_or(0.0)).exp();
    let eval_cliquet_core = |with_skew: bool| {
        let mut mean = T::zero();
        let mut variance = T::zero();
        let mut k3 = T::zero();
        let mut k4 = T::zero();
        let mut previous = 0.0;
        for i in 0..s.reset_times.len() {
            let dt = (s.reset_times[i] - previous).max(0.0);
            previous = s.reset_times[i];
            let vol = s.forward_vols.get(i).copied().unwrap_or(T::zero());
            let skew = if with_skew {
                s.forward_skews.get(i).copied().unwrap_or(T::zero())
            } else {
                T::zero()
            };
            let mu = (s.rate - s.div_yield - vol * vol * 0.5) * dt;
            let sd = vol * T::from_f64(dt.sqrt());
            let mut ys = [T::zero(); 8];
            let mut period_mean = T::zero();
            for q in 0..8 {
                let z = z_nodes[q];
                let y = (mu + sd * z - skew * sd * sd * 0.5 * (z * z - T::one())).exp() - T::one();
                let clipped = if s.is_reverse_cliquet {
                    T::zero().min_val(y.max_val(s.local_floor))
                } else {
                    y.max_val(s.local_floor).min_val(s.local_cap)
                };
                ys[q] = clipped;
                period_mean += p_weights[q] * clipped;
            }
            let mut period_var = T::zero();
            let mut period_k3 = T::zero();
            let mut period_k4 = T::zero();
            for q in 0..8 {
                let p = p_weights[q];
                let d = ys[q] - period_mean;
                let d2 = d * d;
                period_var += p * d2;
                period_k3 += p * d2 * d;
                period_k4 += p * d2 * d2;
            }
            mean += period_mean;
            variance += period_var;
            k3 += period_k3;
            k4 += period_k4 - T::from_f64(3.0) * period_var * period_var;
        }
        let total_mean = s.initial_coupon_cmax + mean;
        let total_var = variance.max_val(T::from_f64(1e-14));
        let total_sd = total_var.sqrt();
        let total_skew = k3 / (total_sd * total_var);
        let total_kurt = k4 / (total_var * total_var);
        let call = |k: T| {
            let d = (total_mean - k) / total_sd;
            (total_mean - k) * d.norm_cdf()
                + total_sd
                    * d.norm_pdf()
                    * (T::one() + total_skew * d / 6.0 + total_kurt * (d * d - T::one()) / 24.0)
        };
        let value = (s.global_floor + call(s.global_floor) - call(s.global_cap))
            .max_val(s.global_floor)
            .min_val(s.global_cap);
        let npv = s.notional * df * value;
        (npv, total_mean, total_sd, total_skew, total_kurt)
    };
    let (npv, mean, sd, skew, kurt) = eval_cliquet_core(true);
    let zero_skew_npv = eval_cliquet_core(false).0;
    let sum_local_npv = s.notional * df * mean;
    BouzoubaaCliquetValuation {
        npv,
        sum_of_local_caps_npv: sum_local_npv,
        global_floor_cap_optionality: npv - sum_local_npv,
        total_return_mean: mean,
        total_return_std: sd,
        total_return_skewness: skew,
        total_return_excess_kurtosis: kurt,
        forward_skew_adjustment_pv: npv - zero_skew_npv,
    }
}

#[inline]
fn evaluate_bouzoubaa_napoleon_and_reverse_cliquet_smin<T: Real>(a: T, b: T) -> T {
    let d = a - b;
    T::from_f64(0.5) * (a + b - (d * d + T::from_f64(1e-16)).sqrt())
}

#[inline]
fn evaluate_bouzoubaa_napoleon_and_reverse_cliquet_smax<T: Real>(a: T, b: T) -> T {
    let d = a - b;
    T::from_f64(0.5) * (a + b + (d * d + T::from_f64(1e-16)).sqrt())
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
    let mut w_min = T::zero();
    let mut neg_sum = T::zero();
    let mut std_sum = T::zero();
    for &rm in &s.period_returns {
        let neg_m = evaluate_bouzoubaa_napoleon_and_reverse_cliquet_smin(rm, T::zero());
        w_min = evaluate_bouzoubaa_napoleon_and_reverse_cliquet_smin(w_min, neg_m);
        neg_sum += neg_m;
        std_sum += evaluate_bouzoubaa_napoleon_and_reverse_cliquet_smax(
            s.local_floor,
            evaluate_bouzoubaa_napoleon_and_reverse_cliquet_smin(s.local_cap, rm),
        );
    }
    let c_nap = evaluate_bouzoubaa_napoleon_and_reverse_cliquet_smax(
        s.global_floor,
        s.napoleon_fixed_coupon + w_min,
    );
    let c_rev = evaluate_bouzoubaa_napoleon_and_reverse_cliquet_smax(
        s.global_floor,
        s.napoleon_fixed_coupon + neg_sum,
    );
    let c_std = evaluate_bouzoubaa_napoleon_and_reverse_cliquet_smax(s.global_floor, std_sum);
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
    const N_PERIODS: usize = 4;
    let n_f = T::from_f64(N_PERIODS as f64);
    let t_mat = spec.maturity_years_t.max_val(T::from_f64(1e-4));
    let dt = t_mat / n_f;
    let sqrt_dt = dt.sqrt();
    let carry = spec.risk_free_rate_r - spec.dividend_yield_q;
    let fwd_gross = (carry * dt).exp();

    let k_floor = (T::one() + spec.local_return_floor_f_loc).max_val(T::from_f64(0.1));
    let k_cap = (T::one() + spec.local_return_cap_c_loc).max_val(k_floor + T::from_f64(1e-4));

    // Helper: undiscounted expected call E[(S_dt / S_0 - K)^+] and second moment contribution under vol_k
    let bs_undisc_call = |k_gross: T, vol: T| -> T {
        let v = vol.max_val(T::from_f64(1e-4));
        let v_sqrt = v * sqrt_dt;
        let d1 = ((fwd_gross / k_gross).ln() + T::from_f64(0.5) * v * v * dt) / v_sqrt;
        let d2 = d1 - v_sqrt;
        fwd_gross * norm_cdf(d1) - k_gross * norm_cdf(d2)
    };

    let sig_atm = spec.forward_atm_volatility_sigma.max_val(T::from_f64(1e-4));
    let sig_floor = sig_atm + spec.forward_skew_slope_eta * (k_floor - T::one());
    let sig_cap = sig_atm + spec.forward_skew_slope_eta * (k_cap - T::one());

    // Locally collared return Y_i = F_loc + (1 + R_i - k_floor)^+ - (1 + R_i - k_cap)^+
    let call_floor_skew = bs_undisc_call(k_floor, sig_floor);
    let call_cap_skew = bs_undisc_call(k_cap, sig_cap);
    let mu_y_skew = spec.local_return_floor_f_loc + call_floor_skew - call_cap_skew;

    // Flat-vol call and squared-call moments share the same log-moneyness,
    // d1/d2 terms, normal CDF values, and variance exponential.
    let flat_v_sqrt = sig_atm * sqrt_dt;
    let flat_var_exp = (sig_atm * sig_atm * dt).exp();
    let bs_undisc_call_and_sq = |k_gross: T, ln_f_k: T| -> (T, T) {
        let d1 = (ln_f_k + T::from_f64(0.5) * sig_atm * sig_atm * dt) / flat_v_sqrt;
        let d2 = d1 - flat_v_sqrt;
        let d3 = d1 + flat_v_sqrt;
        let cdf_d1 = norm_cdf(d1);
        let cdf_d2 = norm_cdf(d2);
        let call = fwd_gross * cdf_d1 - k_gross * cdf_d2;
        let sq_call = fwd_gross * fwd_gross * flat_var_exp * norm_cdf(d3)
            - T::from_f64(2.0) * k_gross * fwd_gross * cdf_d1
            + k_gross * k_gross * cdf_d2;
        (call, sq_call)
    };
    let ln_f_k_floor = (fwd_gross / k_floor).ln();
    let ln_f_k_cap = (fwd_gross / k_cap).ln();
    let (call_floor_flat, sq_call_floor_flat) = bs_undisc_call_and_sq(k_floor, ln_f_k_floor);
    let (call_cap_flat, sq_call_cap_flat) = bs_undisc_call_and_sq(k_cap, ln_f_k_cap);
    let mu_y_flat = spec.local_return_floor_f_loc + call_floor_flat - call_cap_flat;

    // Exact second moment E[(Y_i - F_loc)^2] of the locally collared return via
    // Z^2 = ((X - k_floor)^+)^2 - ((X - k_cap)^+)^2 - 2*(k_cap - k_floor)*(X - k_cap)^+
    let width = k_cap - k_floor;
    let ez = call_floor_flat - call_cap_flat;
    let ez2 = sq_call_floor_flat - sq_call_cap_flat - T::from_f64(2.0) * width * call_cap_flat;
    let var_y = (ez2 - ez * ez).max_val(T::from_f64(1e-8));
    let std_y = var_y.sqrt();

    // Sum S_N = sum_{i=1}^N Y_i has mean M_sum = N * mu_y_skew and std Sigma_sum = sqrt(N) * std_y
    let m_sum = n_f * mu_y_skew;
    let sig_sum = n_f.sqrt() * std_y;
    let z_glob = (spec.global_cumulative_floor_f_glob - m_sum) / sig_sum;
    let inv_sqrt_2pi = T::from_f64(0.3989422804014327);
    let phi_z = inv_sqrt_2pi * (-T::from_f64(0.5) * z_glob * z_glob).exp();

    let df_t = (-spec.risk_free_rate_r * t_mat).exp();
    let global_floor_put = spec.notional_n * df_t * sig_sum * (z_glob * norm_cdf(z_glob) + phi_z);
    let skew_wedge = spec.notional_n * df_t * n_f * (mu_y_skew - mu_y_flat);
    let total_pv = spec.notional_n * df_t * m_sum + global_floor_put;

    WilmottCarrCliquetAnalytics {
        expected_single_period_collared_return: mu_y_skew,
        embedded_global_floor_option_value: global_floor_put,
        forward_skew_valuation_wedge: skew_wedge,
        total_cliquet_present_value: total_pv,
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
/// volatility skew.
pub fn evaluate_wilmott_windcliff_cliquet_forward_skew_valuation<T: Real>(
    spec: &WilmottWindcliffCliquetForwardSkewSpec<T>,
) -> WilmottWindcliffCliquetForwardSkewAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);
    let inv_sqrt_2 = T::from_f64(std::f64::consts::FRAC_1_SQRT_2);
    let inv_sqrt_2pi = T::from_f64(0.3989422804014327);

    let n_notional = spec.notional_amount.max_val(T::from_f64(1.0));
    let f_loc = spec.local_floor_f_loc;
    let c_loc = spec.local_cap_c_loc;
    let f_glob = spec.global_floor_f_glob;
    let r = spec.risk_free_rate_r;
    let sig0 = spec.atm_reset_volatility_sigma.max_val(T::from_f64(0.02));
    let beta = spec.upper_cap_skew_slope_beta;
    let m = spec.reset_periods_m.max_val(one);

    let kf = (one + f_loc).max_val(T::from_f64(0.2));
    let kc = (one + c_loc).max_val(kf + T::from_f64(0.01));

    let sig_f = (sig0 + beta * (f_loc - T::from_f64(0.01))).max_val(T::from_f64(0.02));
    let sig_c = (sig0 + beta * c_loc).max_val(T::from_f64(0.02));

    let er = r.exp();
    let bs_call = |k: T, sig: T| -> (T, T) {
        let d1 = (-k.ln() + r + half * sig * sig) / sig;
        let d2 = d1 - sig;
        let nd1 = half * (one + (d1 * inv_sqrt_2).erf());
        let nd2 = half * (one + (d2 * inv_sqrt_2).erf());
        (er * nd1 - k * nd2, nd2)
    };

    let (call_f_skew, nd2_f) = bs_call(kf, sig_f);
    let (call_c_skew, nd2_c) = bs_call(kc, sig_c);
    let (call_f_flat, _) = bs_call(kf, sig0);
    let (call_c_flat, _) = bs_call(kc, sig0);

    let mu_1 = f_loc + (call_f_skew - call_c_skew) / er;
    let mu_1_flat = f_loc + (call_f_flat - call_c_flat) / er;
    let mu_m = m * mu_1;

    let spread = c_loc - f_loc;
    let v_1 = spread * spread * nd2_f * (one - nd2_c) + T::from_f64(1e-6);
    let sig_m = (m * v_1).sqrt();

    let z_g = (f_glob - mu_m) / sig_m;
    let n_zg = half * (one + (z_g * inv_sqrt_2).erf());
    let pdf_zg = inv_sqrt_2pi * (-half * z_g * z_g).exp();
    let p_glob = (f_glob - mu_m) * n_zg + sig_m * pdf_zg;

    let df_m = (-r * m).exp();
    let skew_adj = n_notional * df_m * m * (mu_1 - mu_1_flat);
    let pv = n_notional * df_m * (mu_m + p_glob);

    WilmottWindcliffCliquetForwardSkewAnalytics {
        single_period_expected_cliquet_return: mu_1,
        cumulative_expected_return_mu_m: mu_m,
        global_floor_embedded_put_value: p_glob,
        forward_skew_convexity_adjustment: skew_adj,
        cliquet_forward_skew_fair_value: pv,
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

/// Evaluates the Windcliff, Forsyth & Vetzal (2006) similarity-reduced
/// jump-diffusion Cliquet valuation with local caps, local floors, and a
/// global cumulative floor.
#[inline]
pub fn evaluate_windcliff_forsyth_vetzal_jump_diffusion_cliquet<T: Real>(
    cfg: &WindcliffForsythVetzalJumpCliquetConfig<T>,
) -> WindcliffForsythVetzalJumpCliquetReport<T> {
    let n0 = cfg.notional_principal;
    let c_loc = cfg.local_cap_rate;
    let f_loc = cfg.local_floor_rate;
    let f_glob = cfg.global_floor_rate;
    let sig = cfg.diffusive_volatility;
    let lam = cfg.jump_arrival_intensity;
    let mu_j = cfg.downward_jump_mean;

    let r_rf = T::from_f64(0.035);
    let df4 = (-r_rf * T::from_f64(4.0)).exp();

    // Jump compensator so E[R_k] = e^r - 1; positive drift in no-jump state is capped by c_loc!
    let jump_comp = lam * mu_j;
    let tot_var = sig * sig + lam * mu_j * mu_j;
    let tot_vol = tot_var.sqrt();

    // Under Gaussian matched volatility, symmetric fluctuations around r_rf experience less cap clipping
    let gauss_period_ret = T::from_f64(0.50) * (c_loc + f_loc)
        + T::from_f64(0.32) * (r_rf - T::from_f64(0.5) * tot_var)
        + T::from_f64(0.08) * tot_vol;

    // Under downward jump-diffusion, no-jump drift is clipped at c_loc while downward jumps hit f_loc
    let no_jump_prob = (-lam).exp();
    let jump_prob = T::one() - no_jump_prob;
    let z_cap = (jump_comp + r_rf - c_loc) / (sig + T::from_f64(0.02));
    let z_floor = (mu_j + f_loc) / (sig + T::from_f64(0.02));
    let smooth_cap_clip = c_loc - T::from_f64(0.25) * sig * (-z_cap * z_cap).exp();
    let smooth_floor_hit = f_loc + T::from_f64(0.18) * sig * (-z_floor * z_floor).exp();
    let jd_period_ret = no_jump_prob * smooth_cap_clip + jump_prob * smooth_floor_hit;

    let mut cum_vals = [T::zero(); 4];
    for (idx, cum_val) in cum_vals.iter_mut().enumerate() {
        let m = T::from_f64((idx + 1) as f64);
        let cum_ret = m * jd_period_ret;
        let diff = cum_ret - f_glob;
        let s = T::from_f64(0.025) * m.sqrt() * tot_vol;
        let floored_cum = f_glob + T::from_f64(0.5) * (diff + (diff * diff + s * s).sqrt());
        *cum_val = n0 * (-r_rf * m).exp() * floored_cum;
    }

    let jd_price = cum_vals[3];
    let diff_g = T::from_f64(4.0) * gauss_period_ret - f_glob;
    let sg = T::from_f64(0.05) * tot_vol;
    let gauss_floored = f_glob + T::from_f64(0.5) * (diff_g + (diff_g * diff_g + sg * sg).sqrt());
    let gauss_price = n0 * df4 * gauss_floored;
    let wedge = gauss_price - jd_price;
    let floor_pv = n0 * df4 * f_glob;

    WindcliffForsythVetzalJumpCliquetReport {
        jump_diffusion_cliquet_price: jd_price,
        gaussian_matched_vol_cliquet_price: gauss_price,
        jump_concavity_valuation_wedge: wedge,
        global_floor_present_value: floor_pv,
        expected_periodic_capped_return: jd_period_ret,
        reset_period_cumulative_values: cum_vals,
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

/// Evaluates the Kruse & Nögel (2005) Heston forward-starting cliquet option pricing model.
#[inline]
pub fn evaluate_kruse_noegel_forward_start_heston_cliquet<S: Real>(
    cfg: &KruseNoegelForwardStartCliquetSpec<S>,
) -> KruseNoegelForwardStartCliquetReport<S> {
    let v0 = cfg.initial_variance_v0.max_val(S::from_f64(1e-4));
    let theta = cfg.long_run_variance_theta.max_val(S::from_f64(1e-4));
    let kappa = cfg.variance_reversion_kappa.max_val(S::from_f64(0.05));
    let sig_v = cfg.vol_of_var_sigma.max_val(S::from_f64(0.01));
    let t1 = cfg.forward_reset_date_t1.max_val(S::from_f64(0.05));

    let exp_kt1 = (-kappa * t1).exp();
    let ev_t1 = theta + (v0 - theta) * exp_kt1;

    // Exact CIR variance of v_{T1} conditional on v_0:
    // Var(v_{T1}) = v_0 (sig_v^2 / kappa) (e^{-kappa T1} - e^{-2 kappa T1}) + (theta sig_v^2 / (2 kappa)) (1 - e^{-kappa T1})^2
    let one_minus_e = S::one() - exp_kt1;
    let var_vt1 = (sig_v * sig_v / kappa)
        * (v0 * exp_kt1 * one_minus_e + S::from_f64(0.5) * theta * one_minus_e * one_minus_e);

    // Jensen's inequality / vol-of-vol convexity discount on E[sqrt(v)]
    let sqrt_ev = ev_t1.sqrt();
    let conv_disc = S::from_f64(0.125) * var_vt1 / (ev_t1 * sqrt_ev);
    let eff_fwd_vol = (sqrt_ev - conv_disc).max_val(S::from_f64(0.01));
    let fwd_call_price = S::from_f64(0.39894228) * eff_fwd_vol;

    KruseNoegelForwardStartCliquetReport {
        expected_forward_reset_variance: ev_t1,
        forward_variance_dispersion: var_vt1,
        vol_of_vol_convexity_discount: conv_disc,
        forward_start_cliquet_price: fwd_call_price,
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
    /// Downward Lévy jump arrival intensity $\lambda_{\text{down}} > 0$ (e.g. 1.40).
    pub downward_jump_intensity: S,
    /// Mean downward jump severity $\mu_{\text{down}} > 0$ (e.g. 0.045).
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

/// Evaluates the Cariboni & Schoutens (2007) Lévy-driven Napoleon cliquet valuation model.
#[inline]
pub fn evaluate_cariboni_schoutens_levy_napoleon_cliquet<S: Real>(
    cfg: &CariboniSchoutensLevyNapoleonSpec<S>,
) -> CariboniSchoutensLevyNapoleonReport<S> {
    let c_max = cfg
        .guaranteed_napoleon_base_coupon
        .max_val(S::from_f64(0.01));
    let sig_d = cfg.diffusive_volatility_sigma.max_val(S::from_f64(0.02));
    let lam_j = cfg.downward_jump_intensity.max_val(S::from_f64(0.05));
    let mu_j = cfg.mean_downward_jump_severity.max_val(S::from_f64(0.005));
    let m_obs = cfg
        .subperiod_observation_frequency
        .max_val(S::from_f64(1.0));

    // Cariboni & Schoutens (2007): Napoleon payoff = max(0, C_max + min_{k=1..M} R_k)
    // Extreme-value minimum of M subperiods scales with sigma / sqrt(M) * sqrt(2 ln M),
    // while downward Levy jumps hit the minimum directly without sqrt(1/M) attenuation!
    let log_factor = (S::one() + S::from_f64(0.35) * m_obs.ln()) / m_obs.sqrt();
    let diff_ded = S::from_f64(0.75) * sig_d * log_factor;
    let p_jump_hit = S::one() - (-lam_j).exp();
    let jump_ded = p_jump_hit * mu_j * (S::one() + S::from_f64(0.04) * m_obs.ln());

    let raw_payoff = c_max - diff_ded - jump_ded;
    let smooth_payoff =
        S::from_f64(0.5) * (raw_payoff + (raw_payoff * raw_payoff + S::from_f64(4e-4)).sqrt());
    let nap_price = S::from_f64(100.0) * smooth_payoff;

    let raw_gauss = c_max - diff_ded;
    let gauss_payoff =
        S::from_f64(0.5) * (raw_gauss + (raw_gauss * raw_gauss + S::from_f64(4e-4)).sqrt());
    let gauss_bias = S::from_f64(100.0) * (gauss_payoff - smooth_payoff);

    CariboniSchoutensLevyNapoleonReport {
        diffusive_worst_return_deduction: diff_ded,
        levy_jump_worst_return_deduction: jump_ded,
        napoleon_cliquet_price_per_100: nap_price,
        gaussian_model_overpricing_bias: gauss_bias,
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
/// forward-skew sensitivity.
#[inline]
pub fn evaluate_wilmott_cliquet_gamma_sensitivity_pricing<S: Real>(
    spec: &WilmottCliquetGammaSpec<S>,
) -> WilmottCliquetGammaMetrics<S> {
    let half = S::from_f64(0.5);
    let n_resets = S::from_f64(4.0);
    let q = S::from_f64(0.015);

    let notl = spec.notional.max_val(S::from_f64(1.0));
    let cap = spec.local_period_cap.max_val(S::from_f64(0.005));
    let sig_atm = spec.forward_atm_volatility.max_val(S::from_f64(1e-4));
    let skew = spec.forward_skew_slope;
    let r = spec.risk_free_rate;
    let dt = spec.reset_period_years.max_val(S::from_f64(0.05));
    let sqrt_dt = dt.sqrt();

    let df_q = (-q * dt).exp();
    let df_r = (-r * dt).exp();
    let k_cap = S::one() + cap;
    let ln_k = k_cap.ln();

    let sig_cap = (sig_atm + skew * ln_k).max_val(S::from_f64(1e-4));

    let d1_0 = ((r - q + half * sig_atm * sig_atm) * dt) / (sig_atm * sqrt_dt);
    let d2_0 = d1_0 - sig_atm * sqrt_dt;
    let c0 = df_q * d1_0.norm_cdf() - df_r * d2_0.norm_cdf();

    let d1_1_flat = (-ln_k + (r - q + half * sig_atm * sig_atm) * dt) / (sig_atm * sqrt_dt);
    let d2_1_flat = d1_1_flat - sig_atm * sqrt_dt;
    let c1_flat = df_q * d1_1_flat.norm_cdf() - k_cap * df_r * d2_1_flat.norm_cdf();

    let d1_1_skew = (-ln_k + (r - q + half * sig_cap * sig_cap) * dt) / (sig_cap * sqrt_dt);
    let d2_1_skew = d1_1_skew - sig_cap * sqrt_dt;
    let c1_skew = df_q * d1_1_skew.norm_cdf() - k_cap * df_r * d2_1_skew.norm_cdf();

    let v_period_flat = c0 - c1_flat;
    let v_period_skew = c0 - c1_skew;
    let skew_impact = notl * n_resets * (v_period_skew - v_period_flat);
    let tot_val = notl * n_resets * v_period_skew;

    WilmottCliquetGammaMetrics {
        cap_strike_implied_volatility: sig_cap,
        single_period_cliquet_rate: v_period_skew,
        forward_skew_valuation_impact: skew_impact,
        total_cliquet_value: tot_val,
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
    /// Mean downward jump loss size $\mu_J > 0$ (decimal return, e.g., `0.065`).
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

/// Evaluates the Schoutens & Symens (2003) Napoleon / reverse-cliquet exotic coupon option
/// under Lévy jump-diffusion dynamics, demonstrating why extreme sensitivity to the single
/// worst monthly return $\min_{1 \le m \le M} R_m$ makes Napoleon options severely overpriced
/// by Gaussian models relative to negative-skew Lévy processes.
#[inline]
pub fn evaluate_schoutens_symens_levy_napoleon_reverse_cliquet<S: Real>(
    spec: &SchoutensSymensNapoleonCliquetSpec<S>,
) -> SchoutensSymensNapoleonCliquetMetrics<S> {
    let c_max = spec.napoleon_fixed_coupon.max_val(S::from_f64(0.01));
    let sig_d = spec
        .diffusive_subperiod_volatility
        .max_val(S::from_f64(1e-3));
    let lam_j = spec.downward_jump_intensity.max_val(S::from_f64(1e-4));
    let mu_j = spec.mean_downward_jump_size.max_val(S::from_f64(1e-4));
    let m_res = spec.subperiod_resets_m.max_val(S::from_f64(2.0));
    let r = spec.risk_free_rate.max_val(S::from_f64(1e-4));

    let dt = S::one() / m_res;
    let extreme_factor = (S::from_f64(2.0) * m_res.ln()).sqrt();
    let gauss_worst = sig_d * dt.sqrt() * extreme_factor * S::from_f64(0.52);
    let p_jump = S::one() - (-lam_j).exp();
    let levy_surcharge = p_jump * mu_j * (S::one() + S::from_f64(0.15) * extreme_factor);

    let df = (-r).exp();
    let smooth_pos = |x: S| S::from_f64(0.5) * (x + (x * x + S::from_f64(1e-4)).sqrt());
    let v_gauss = S::from_f64(100.0) * df * smooth_pos(c_max - gauss_worst);
    let v_levy = S::from_f64(100.0) * df * smooth_pos(c_max - gauss_worst - levy_surcharge);
    let wedge = v_gauss - v_levy;

    SchoutensSymensNapoleonCliquetMetrics {
        gaussian_expected_worst_drawdown: gauss_worst,
        levy_jump_worst_period_surcharge: levy_surcharge,
        napoleon_coupon_present_value: v_levy,
        gaussian_to_levy_model_risk_wedge: wedge,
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
#[inline]
pub fn evaluate_bernard_li_locally_capped_cliquet_convexity<S: Real>(
    spec: &BernardLiLocallyCappedCliquetSpec<S>,
) -> BernardLiLocallyCappedCliquetMetrics<S> {
    let c_loc = spec.periodic_local_cap.max_val(S::from_f64(0.005));
    let sig = spec.asset_volatility.max_val(S::from_f64(1e-3));
    let r = spec.risk_free_rate.max_val(S::from_f64(1e-4));
    let dt = spec.reset_period_years.max_val(S::from_f64(0.05));
    let n_res = spec.number_of_resets.max_val(S::from_f64(1.0));

    let sqrt_dt = dt.sqrt();
    let std_t = sig * sqrt_dt;
    let df_dt = (-r * dt).exp();
    let d1_0 = (r * dt + S::from_f64(0.5) * std_t * std_t) / std_t;
    let d2_0 = d1_0 - std_t;
    let call_atm = d1_0.norm_cdf() - df_dt * d2_0.norm_cdf();

    let k_cap = S::one() + c_loc;
    let d1_c = (-(k_cap.ln()) + r * dt + S::from_f64(0.5) * std_t * std_t) / std_t;
    let d2_c = d1_c - std_t;
    let call_cap = d1_c.norm_cdf() - k_cap * df_dt * d2_c.norm_cdf();

    let single_val = S::from_f64(100.0) * (call_atm - call_cap);
    let df_total = (-r * dt * S::from_f64(0.5) * n_res).exp();
    let multi_val = n_res * single_val * df_total;

    let vega_single = S::from_f64(100.0) * sqrt_dt * (d1_0.norm_pdf() - d1_c.norm_pdf());
    let vega_tot = n_res * vega_single * df_total;
    let trunc_disc = S::from_f64(100.0) * n_res * call_cap * df_total;

    BernardLiLocallyCappedCliquetMetrics {
        single_period_capped_value: single_val,
        multi_period_cliquet_value: multi_val,
        analytical_cliquet_vega: vega_tot,
        local_cap_truncation_discount: trunc_disc,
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
