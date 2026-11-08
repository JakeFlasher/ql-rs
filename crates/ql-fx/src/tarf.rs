use ql_ad::Real;
use ql_ad::ift_lift_1d;
use ql_mc::PhiloxRng;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum FxTarfCapConvention {
    ExactCap,
    FullCouponAtKnockOut,
}
#[derive(Clone, Debug)]
pub struct FxTarfSpec<T: Real> {
    pub notional: T,
    pub spot: T,
    pub strike: T,
    pub r_dom: T,
    pub r_for: T,
    pub vol: T,
    pub fixing_times: Vec<f64>,
    pub target_profit: T,
    pub downside_leverage: T,
    pub is_exporter_call: bool,
    pub cap_convention: FxTarfCapConvention,
    pub smoothing_eps: f64,
}
#[derive(Copy, Clone, Debug)]
pub struct FxTarfValuation<T: Real> {
    pub npv: T,
    pub expected_knockout_time: T,
    pub expected_accumulated_profit: T,
}

pub fn price_fx_tarf_mc_ad<T: Real>(
    spec: &FxTarfSpec<T>,
    n_paths: usize,
    seed: u64,
) -> FxTarfValuation<T> {
    if spec.fixing_times.is_empty() || n_paths == 0 {
        return FxTarfValuation {
            npv: T::zero(),
            expected_knockout_time: T::zero(),
            expected_accumulated_profit: T::zero(),
        };
    }
    let rng = PhiloxRng::new(seed);
    let eps = T::from_f64(spec.smoothing_eps.max(1e-6));
    let eps_sq = eps * eps;
    let base_drift = spec.r_dom - spec.r_for - spec.vol * spec.vol * 0.5;
    let eta = T::from_f64(if spec.is_exporter_call { 1.0 } else { -1.0 });
    let mut dt_vec = vec![0.0; spec.fixing_times.len()];
    let mut sqrt_dt_vec = vec![0.0; spec.fixing_times.len()];
    let mut drift_dt_vec = vec![T::zero(); spec.fixing_times.len()];
    let mut df_vec = vec![T::zero(); spec.fixing_times.len()];
    let mut prev_t = 0.0;
    for (m, &time) in spec.fixing_times.iter().enumerate() {
        let dt = (time - prev_t).max(0.0);
        dt_vec[m] = dt;
        sqrt_dt_vec[m] = dt.sqrt();
        drift_dt_vec[m] = base_drift * T::from_f64(dt);
        df_vec[m] = (-spec.r_dom * T::from_f64(time)).exp();
        prev_t = time;
    }
    let mut pv = T::zero();
    let mut kt = T::zero();
    let mut ap = T::zero();
    for p in 0..n_paths {
        let sign = if p % 2 == 0 { 1.0 } else { -1.0 };
        let pair = (p / 2) as u64;
        let mut spot = spec.spot;
        let mut acc = T::zero();
        let mut path_pv = T::zero();
        let mut knocked = T::zero();
        for (m, _) in spec.fixing_times.iter().enumerate() {
            let z = rng.normal4(pair, m as u32)[0] * sign;
            spot *= (drift_dt_vec[m] + spec.vol * T::from_f64(sqrt_dt_vec[m] * z)).exp();
            let x = eta * (spot - spec.strike);
            let root = (x * x + eps_sq).sqrt();
            let gain = (x + root - eps).max_val(T::zero()) * 0.5;
            let loss = (-x + root - eps).max_val(T::zero()) * 0.5;
            let room = spec.target_profit - acc;
            let room_root = (room * room + eps_sq).sqrt();
            let alive = (T::one() + room / room_root) * 0.5;
            let positive_room = (room + room_root - eps).max_val(T::zero()) * 0.5;
            let capped = match spec.cap_convention {
                FxTarfCapConvention::ExactCap => {
                    let d = positive_room - gain;
                    let excess = (d + (d * d + eps_sq).sqrt()) * 0.5;
                    alive * (positive_room - excess).max_val(T::zero())
                }
                FxTarfCapConvention::FullCouponAtKnockOut => alive * gain,
            };
            let cf = spec.notional * df_vec[m] * (capped - alive * spec.downside_leverage * loss);
            path_pv += cf;
            acc += capped;
            knocked += alive * T::from_f64(dt_vec[m]);
        }
        pv += path_pv;
        kt += knocked;
        ap += acc;
    }
    let inv = T::from_f64(1.0 / n_paths as f64);
    FxTarfValuation {
        npv: pv * inv,
        expected_knockout_time: kt * inv,
        expected_accumulated_profit: ap * inv,
    }
}

#[derive(Clone, Debug)]
pub struct WystupFxStructuredProductSpec<T: Real = f64> {
    pub spot: T,
    pub accumulator_strike: T,
    pub knockout_barrier: T,
    pub downside_gearing: T,
    pub domestic_rate: T,
    pub foreign_rate: T,
    pub volatility: T,
    pub fixing_times: Vec<T>,
    pub guaranteed_fixings: usize,
    pub dcd_conversion_strike: T,
    pub dcd_tenor: T,
}
#[derive(Copy, Clone, Debug)]
pub struct WystupFxStructuredProductReport<T: Real = f64> {
    pub bgk_shifted_barrier: T,
    pub guaranteed_period_npv: T,
    pub ko_protected_strip_npv: T,
    pub total_accumulator_npv: T,
    pub unbarriered_strip_npv: T,
    pub fair_zero_cost_accumulator_strike: T,
    pub dcd_embedded_put_premium_pct: T,
    pub dcd_enhanced_yield_rate: T,
    pub dcd_yield_pickup_bps: T,
}
pub fn evaluate_wystup_fx_accumulator_and_dcd<T: Real>(
    s: &WystupFxStructuredProductSpec<T>,
) -> WystupFxStructuredProductReport<T> {
    let m = s.fixing_times.len();
    if m == 0 {
        return WystupFxStructuredProductReport {
            bgk_shifted_barrier: s.knockout_barrier,
            guaranteed_period_npv: T::zero(),
            ko_protected_strip_npv: T::zero(),
            total_accumulator_npv: T::zero(),
            unbarriered_strip_npv: T::zero(),
            fair_zero_cost_accumulator_strike: s.accumulator_strike,
            dcd_embedded_put_premium_pct: T::zero(),
            dcd_enhanced_yield_rate: s.domestic_rate,
            dcd_yield_pickup_bps: T::zero(),
        };
    }
    let dt = s.fixing_times.last().copied().unwrap_or(T::one()) / m as f64;
    let beta = T::from_f64(0.5825971579390107);
    let is_up = s.knockout_barrier.val() >= s.spot.val();
    let dir = if is_up { T::one() } else { -T::one() };
    let be = s.knockout_barrier * (dir * beta * s.volatility * dt.sqrt()).exp();
    let smiles: Vec<crate::FxVannaVolgaSmile<T>> = s
        .fixing_times
        .iter()
        .skip(s.guaranteed_fixings)
        .map(|&t| {
            crate::FxVannaVolgaSmile::new(
                s.spot,
                s.domestic_rate,
                s.foreign_rate,
                t,
                crate::FxSmileQuote {
                    atm_vol: s.volatility,
                    rr_25d: T::zero(),
                    bf_25d: T::zero(),
                },
            )
        })
        .collect();
    let strip = |k: T| {
        let mut u = T::zero();
        for (i, &t) in s.fixing_times.iter().enumerate() {
            let vv = if i < s.guaranteed_fixings {
                let c = crate::garman_kohlhagen_price(
                    s.spot,
                    k,
                    s.volatility,
                    t,
                    s.domestic_rate,
                    s.foreign_rate,
                    true,
                );
                let p = crate::garman_kohlhagen_price(
                    s.spot,
                    k,
                    s.volatility,
                    t,
                    s.domestic_rate,
                    s.foreign_rate,
                    false,
                );
                c - s.downside_gearing * p
            } else {
                let sm = &smiles[i - s.guaranteed_fixings];
                sm.price_knock_out_barrier(k, be, is_up, true)
                    - s.downside_gearing * sm.price_knock_out_barrier(k, be, is_up, false)
            };
            u += vv;
        }
        u
    };
    // Solve the primal root in f64, then lift its quote sensitivities with IFT.
    let mut k_star = s.spot.val() * 0.96;
    let h = s.spot.val().abs().max(1.0) * 1e-5;
    for _ in 0..16 {
        let f = strip(T::from_f64(k_star)).val();
        let der = (strip(T::from_f64(k_star + h)).val() - strip(T::from_f64(k_star - h)).val())
            / (2.0 * h);
        if der.abs() > 1e-12 {
            k_star -= f / der;
        }
    }
    // Recompute the scalar Jacobian at the converged root before lifting it
    // into the AD domain (the final Newton update may have moved the root).
    let h_final = h;
    let last_der_f64 = (strip(T::from_f64(k_star + h_final)).val()
        - strip(T::from_f64(k_star - h_final)).val())
        / (2.0 * h_final);
    let mut kf = T::from_f64(k_star);
    if last_der_f64.abs() > 1e-12 {
        kf = ift_lift_1d(kf.val(), strip, T::from_f64(last_der_f64), 0.0);
    }
    let guar = if s.guaranteed_fixings > 0 {
        let mut x = T::zero();
        for &t in s.fixing_times.iter().take(s.guaranteed_fixings) {
            x += crate::garman_kohlhagen_price(
                s.spot,
                s.accumulator_strike,
                s.volatility,
                t,
                s.domestic_rate,
                s.foreign_rate,
                true,
            ) - s.downside_gearing
                * crate::garman_kohlhagen_price(
                    s.spot,
                    s.accumulator_strike,
                    s.volatility,
                    t,
                    s.domestic_rate,
                    s.foreign_rate,
                    false,
                );
        }
        x
    } else {
        T::zero()
    };
    let mut total = guar;
    for (i, _) in s.fixing_times.iter().enumerate().skip(s.guaranteed_fixings) {
        let sm = &smiles[i - s.guaranteed_fixings];
        total += sm.price_knock_out_barrier(s.accumulator_strike, be, is_up, true)
            - s.downside_gearing
                * sm.price_knock_out_barrier(s.accumulator_strike, be, is_up, false);
    }
    let mut unbar = guar;
    for &t in s.fixing_times.iter().skip(s.guaranteed_fixings) {
        unbar += crate::garman_kohlhagen_price(
            s.spot,
            s.accumulator_strike,
            s.volatility,
            t,
            s.domestic_rate,
            s.foreign_rate,
            true,
        ) - s.downside_gearing
            * crate::garman_kohlhagen_price(
                s.spot,
                s.accumulator_strike,
                s.volatility,
                t,
                s.domestic_rate,
                s.foreign_rate,
                false,
            );
    }
    let ko = total - guar;
    let put = crate::garman_kohlhagen_price(
        s.spot,
        s.dcd_conversion_strike,
        s.volatility,
        s.dcd_tenor,
        s.domestic_rate,
        s.foreign_rate,
        false,
    );
    let prem = put / s.dcd_conversion_strike;
    let pickup =
        (s.domestic_rate * s.dcd_tenor).exp() / s.dcd_tenor.max_val(T::from_f64(1e-12)) * prem;
    WystupFxStructuredProductReport {
        bgk_shifted_barrier: be,
        guaranteed_period_npv: guar,
        ko_protected_strip_npv: ko,
        total_accumulator_npv: total,
        unbarriered_strip_npv: unbar,
        fair_zero_cost_accumulator_strike: kf,
        dcd_embedded_put_premium_pct: prem,
        dcd_enhanced_yield_rate: s.domestic_rate + pickup,
        dcd_yield_pickup_bps: T::from_f64(10000.0) * pickup,
    }
}

fn tarf_gh12() -> ([f64; 12], [f64; 12]) {
    let roots = [
        -3.889724, -3.020638, -2.279507, -1.597682, -0.947789, -0.314240, 0.314240, 0.947789,
        1.597682, 2.279507, 3.020638, 3.889724,
    ];
    let z = roots.map(|x| x * 2.0_f64.sqrt());
    let raw = [
        0.000007, 0.000333, 0.004011, 0.023187, 0.073674, 0.148844, 0.148844, 0.073674, 0.023187,
        0.004011, 0.000333, 0.000007,
    ];
    let sum: f64 = raw.iter().sum();
    let mut w = [0.0; 12];
    for i in 0..12 {
        w[i] = raw[i] / sum;
    }
    (z, w)
}
fn tarf_pos<T: Real>(x: T) -> T {
    T::from_f64(0.5) * (x + (x * x + T::from_f64(1e-12)).sqrt())
}
pub fn evaluate_wystup_pivot_tarf_and_corridor_strip<T: Real>(
    s: &WystupPivotTarfCorridorSpec<T>,
) -> WystupPivotTarfCorridorReport<T> {
    let (z, w) = tarf_gh12();
    let mut first_gain = T::zero();
    let mut first_loss = T::zero();
    let mut surv = Vec::with_capacity(s.fixing_times.len());
    let mut corr = Vec::with_capacity(s.fixing_times.len());
    let mut target = T::zero();
    let mut active = T::zero();
    let mut strip = T::zero();
    let mut unbarriered = T::zero();
    let inv_cap = T::one() / s.target_redemption_cap.max_val(T::from_f64(1e-8));
    for (j, &ti_raw) in s.fixing_times.iter().enumerate() {
        let ti = ti_raw.max_val(T::from_f64(1e-8));
        let f = s.spot * ((s.domestic_rate - s.foreign_rate) * ti).exp();
        let st = s.volatility.abs() * ti.sqrt();
        let half_st_sq = T::from_f64(0.5) * st * st;
        let mut gain = T::zero();
        let mut loss = T::zero();
        let mut pin = T::zero();
        for k in 0..12 {
            let wk = T::from_f64(w[k]);
            let x = f * (st * T::from_f64(z[k]) - half_st_sq).exp();
            let low = T::one() / (T::one() + ((s.strike_low - x) * T::from_f64(80.0)).exp());
            let high = T::one() / (T::one() + ((x - s.strike_high) * T::from_f64(80.0)).exp());
            let mid = low * high;
            gain += wk * tarf_pos(x - s.strike_pivot) * s.upside_gearing * mid;
            loss += wk * tarf_pos(s.strike_pivot - x) * s.downside_gearing * (T::one() - mid);
            pin += wk * mid;
        }
        if j == 0 {
            first_gain = gain;
            first_loss = loss;
        }
        let disc = (-s.domestic_rate * ti).exp();
        let p = (-target * inv_cap).exp();
        surv.push(p);
        corr.push(pin);
        active += p;
        let cash = (gain - loss) * disc;
        unbarriered += cash;
        strip += p * cash;
        target += gain * T::from_f64(0.25) * disc;
    }
    let client = strip.max_val(T::zero());
    let give = tarf_pos(unbarriered - client);
    WystupPivotTarfCorridorReport {
        single_fixing_expected_pivot_gain: first_gain,
        single_fixing_expected_tail_loss: first_loss,
        fixing_survival_probabilities: surv,
        expected_active_fixings: active,
        pivot_tarf_client_npv: client,
        unbarriered_pivot_strip_npv: unbarriered.max_val(client),
        target_knockout_giveup_value: give,
        corridor_in_range_probabilities: corr,
    }
}

#[derive(Clone, Debug)]
pub struct WystupPivotTarfCorridorSpec<T: Real = f64> {
    pub spot: T,
    pub strike_low: T,
    pub strike_pivot: T,
    pub strike_high: T,
    pub downside_gearing: T,
    pub upside_gearing: T,
    pub target_redemption_cap: T,
    pub domestic_rate: T,
    pub foreign_rate: T,
    pub volatility: T,
    pub fixing_times: Vec<T>,
}
#[derive(Clone, Debug)]
pub struct WystupPivotTarfCorridorReport<T: Real = f64> {
    pub single_fixing_expected_pivot_gain: T,
    pub single_fixing_expected_tail_loss: T,
    pub fixing_survival_probabilities: Vec<T>,
    pub expected_active_fixings: T,
    pub pivot_tarf_client_npv: T,
    pub unbarriered_pivot_strip_npv: T,
    pub target_knockout_giveup_value: T,
    pub corridor_in_range_probabilities: Vec<T>,
}

#[derive(Clone, Debug)]
pub struct FxAccumulatorSpec<T: Real = f64> {
    pub base_notional_per_fixing: T,
    pub spot: T,
    pub strike: T,
    pub knockout_barrier: T,
    pub r_dom: T,
    pub r_for: T,
    pub vol: T,
    pub fixing_times: Vec<f64>,
    pub guaranteed_fixings: usize,
    pub downside_gearing: T,
    pub is_accumulator: bool,
    pub smoothing_eps: f64,
}

#[derive(Copy, Clone, Debug)]
pub struct FxAccumulatorValuation<T: Real> {
    pub npv: T,
    pub expected_active_fixings: T,
    pub no_knockout_strip_npv: T,
}

pub fn price_fx_accumulator_strip_no_ko<T: Real>(spec: &FxAccumulatorSpec<T>) -> T {
    let mut sum = T::zero();
    for &t in &spec.fixing_times {
        if t <= 0.0 {
            continue;
        }
        let t_t = T::from_f64(t);
        let c = crate::garman_kohlhagen_price(
            spec.spot,
            spec.strike,
            spec.vol,
            t_t,
            spec.r_dom,
            spec.r_for,
            true,
        );
        let p = crate::garman_kohlhagen_price(
            spec.spot,
            spec.strike,
            spec.vol,
            t_t,
            spec.r_dom,
            spec.r_for,
            false,
        );
        let unit = if spec.is_accumulator {
            c - spec.downside_gearing * p
        } else {
            p - spec.downside_gearing * c
        };
        sum += spec.base_notional_per_fixing * unit;
    }
    sum
}

pub fn price_fx_accumulator_mc_ad<T: Real>(
    spec: &FxAccumulatorSpec<T>,
    n_paths: usize,
    seed: u64,
) -> FxAccumulatorValuation<T> {
    let no_ko = price_fx_accumulator_strip_no_ko(spec);
    if spec.fixing_times.is_empty() || n_paths == 0 {
        return FxAccumulatorValuation {
            npv: T::zero(),
            expected_active_fixings: T::zero(),
            no_knockout_strip_npv: no_ko,
        };
    }
    let paths = n_paths.max(2);
    let rng = PhiloxRng::new(seed);
    let eps = T::from_f64(spec.smoothing_eps.max(1e-4));
    let eps_sq = eps * eps;
    let base_drift = spec.r_dom - spec.r_for - spec.vol * spec.vol * 0.5;
    let omega = if spec.is_accumulator { 1.0 } else { -1.0 };
    let mut dt_vec = vec![0.0; spec.fixing_times.len()];
    let mut sqrt_dt_vec = vec![0.0; spec.fixing_times.len()];
    let mut drift_dt_vec = vec![T::zero(); spec.fixing_times.len()];
    let mut df_vec = vec![T::zero(); spec.fixing_times.len()];
    let mut prev_t = 0.0;
    for (m, &t) in spec.fixing_times.iter().enumerate() {
        let dt = (t - prev_t).max(1e-8);
        dt_vec[m] = dt;
        sqrt_dt_vec[m] = dt.sqrt();
        drift_dt_vec[m] = base_drift * dt;
        df_vec[m] = (-spec.r_dom * t).exp();
        prev_t = t;
    }
    let mut sum_pv = T::zero();
    let mut sum_active = T::zero();

    for p in 0..paths {
        let sign = if p % 2 == 0 { 1.0 } else { -1.0 };
        let pair = (p / 2) as u64;
        let mut s = spec.spot;
        let mut alive = T::one();
        let mut path_pv = T::zero();
        let mut path_active = T::zero();

        for (m, _) in spec.fixing_times.iter().enumerate() {
            let z = rng.normal4(pair, m as u32)[0] * sign;
            s *= (drift_dt_vec[m] + spec.vol * (sqrt_dt_vec[m] * z)).exp();

            let bar_dist = (spec.knockout_barrier - s) * omega;
            let step_surv =
                T::from_f64(0.5) * (T::one() + bar_dist / (bar_dist * bar_dist + eps_sq).sqrt());
            alive *= step_surv;
            let w_active = if m < spec.guaranteed_fixings {
                T::one()
            } else {
                alive
            };

            let x = (s - spec.strike) * omega;
            let root = (x * x + T::from_f64(1e-12)).sqrt();
            let gain = (x + root) * 0.5;
            let loss = (-x + root) * 0.5;
            path_pv += spec.base_notional_per_fixing
                * df_vec[m]
                * w_active
                * (gain - spec.downside_gearing * loss);
            path_active += w_active;
        }
        sum_pv += path_pv;
        sum_active += path_active;
    }

    let inv = 1.0 / (paths as f64);
    FxAccumulatorValuation {
        npv: sum_pv * inv,
        expected_active_fixings: sum_active * inv,
        no_knockout_strip_npv: no_ko,
    }
}
