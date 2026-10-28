#![allow(clippy::excessive_precision, clippy::needless_range_loop)]
use ql_ad::Real;
use ql_vol::black76_price;
#[derive(Clone, Copy, Debug)]
pub struct BondCallability<T: Real> {
    pub exercise_time: T,
    pub clean_strike: T,
    pub is_call: bool,
}
#[derive(Clone, Debug)]
pub struct CallableFixedRateBond<T: Real> {
    pub face_amount: T,
    pub coupon_rate: T,
    pub coupon_times: Vec<T>,
    pub maturity: T,
    pub schedule: Vec<BondCallability<T>>,
}
impl<T: Real> CallableFixedRateBond<T> {
    /// Coupon amount at a schedule index.  `coupon_rate` is an annualized
    /// fixed rate, so irregular/semiannual schedules accrue over the interval
    /// since the preceding coupon date.
    fn coupon_amount(&self, i: usize) -> T {
        let end = self.coupon_times[i];
        let start = if i == 0 {
            T::zero()
        } else {
            self.coupon_times[i - 1]
        };
        self.face_amount * self.coupon_rate * (end - start)
    }

    pub fn straight_bond_npv(&self, rate: T) -> T {
        self.coupon_times
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let cf = self.coupon_amount(i)
                    + if i + 1 == self.coupon_times.len() {
                        self.face_amount
                    } else {
                        T::zero()
                    };
                cf * (-rate * *t).exp()
            })
            .fold(T::zero(), |a, x| a + x)
    }

    fn cashflow_at(&self, i: usize) -> T {
        self.coupon_amount(i)
            + if i + 1 == self.coupon_times.len() {
                self.face_amount
            } else {
                T::zero()
            }
    }

    /// Forward clean price, yield and modified duration of the remaining
    /// bond cashflows at an exercise date under a flat yield `rate`.
    fn forward_bond_data(&self, exercise: T, rate: T) -> (T, T, T) {
        let mut price0 = T::zero();
        for (i, &t) in self.coupon_times.iter().enumerate() {
            if t.val() > exercise.val() {
                price0 += self.cashflow_at(i) * (-rate * (t - exercise)).exp();
            }
        }
        let mut y = rate;
        for _ in 0..24 {
            let mut p = T::zero();
            let mut dp = T::zero();
            for (i, &t) in self.coupon_times.iter().enumerate() {
                if t.val() > exercise.val() {
                    let tau = t - exercise;
                    let e = (-y * tau).exp();
                    p += self.cashflow_at(i) * e;
                    dp -= self.cashflow_at(i) * tau * e;
                }
            }
            if dp.val().abs() < 1e-14 {
                break;
            }
            let step = (p - price0) / dp;
            y -= step;
            if step.val().abs() < 1e-13 {
                break;
            }
        }
        let mut weighted = T::zero();
        let mut p = T::zero();
        for (i, &t) in self.coupon_times.iter().enumerate() {
            if t.val() > exercise.val() {
                let tau = t - exercise;
                let e = (-y * tau).exp();
                let cf = self.cashflow_at(i);
                p += cf * e;
                weighted += tau * cf * e;
            }
        }
        let duration = if p.val().abs() > 1e-14 {
            weighted / p
        } else {
            T::zero()
        };
        (price0, y, duration)
    }
    pub fn black_callable_bond_price(&self, rate: T, yield_vol: T) -> T {
        let p0 = self.straight_bond_npv(rate);
        let mut call_value = T::zero();
        let mut put_value = T::zero();
        for c in &self.schedule {
            let (forward, y_fwd, duration) = self.forward_bond_data(c.exercise_time, rate);
            let sigma_p = yield_vol * duration * y_fwd.abs();
            let option = black76_price(
                forward,
                c.clean_strike,
                sigma_p,
                c.exercise_time,
                (-rate * c.exercise_time).exp(),
                c.is_call,
            );
            if c.is_call {
                call_value = call_value.max_val(option);
            } else {
                put_value = put_value.max_val(option);
            }
        }
        p0 - call_value + put_value
    }
    pub fn tree_callable_bond_price(&self, short_rate: T, rate_vol: T, oas: T, steps: usize) -> T {
        let n = steps.max(1);
        let dt = self.maturity / n as f64;
        let vol_step = rate_vol * dt.sqrt();
        // Calibrate the deterministic lattice shift at every time level to
        // the initial flat discount curve.  For a flat curve this is zero,
        // but retaining it explicitly makes the node short rate a single
        // well-defined calibrated state rather than two ad-hoc edge rates.
        let theta_at = |j: usize| {
            let t0 = dt * j as f64;
            let t1 = dt * (j + 1) as f64;
            let p0 = (-(short_rate + oas) * t0).exp();
            let p1 = (-(short_rate + oas) * t1).exp();
            -(p1 / p0).ln() / dt - short_rate - oas
        };
        let mut values = vec![T::zero(); n + 1];
        // Principal is paid at maturity; the final coupon is added at the
        // maturity node just like every other coupon below.
        values.fill(self.face_amount);
        for (idx, &t) in self.coupon_times.iter().enumerate() {
            let step_idx = ((t / dt).val().round() as usize).min(n);
            if step_idx == n {
                let cf = self.cashflow_at(idx) - self.face_amount;
                values.fill(self.face_amount + cf);
            }
        }
        let exercise_at = |j: usize| -> Vec<&BondCallability<T>> {
            self.schedule
                .iter()
                .filter(|c| ((c.exercise_time / dt).val().round() as usize).min(n) == j)
                .collect()
        };
        for j in (0..n).rev() {
            let mut next = vec![T::zero(); j + 1];
            let theta_j = theta_at(j);
            for i in 0..=j {
                let short_node =
                    short_rate + oas + theta_j + vol_step * (2.0 * i as f64 - j as f64);
                let disc = (-short_node * dt).exp();
                next[i] = (values[i] + values[i + 1]) * disc * 0.5;
            }
            // Callability strikes are clean prices: a coupon paid on the
            // exercise date is received in addition to the call/put amount.
            // Apply the exercise condition to the ex-coupon continuation and
            // add any date cashflow afterwards.  (Applying the cap after the
            // coupon would incorrectly cap the coupon as well.)
            for c in exercise_at(j) {
                for value in &mut next {
                    *value = if c.is_call {
                        value.min_val(c.clean_strike)
                    } else {
                        value.max_val(c.clean_strike)
                    };
                }
            }
            for (idx, &ct) in self.coupon_times.iter().enumerate() {
                let step_idx = ((ct / dt).val().round() as usize).min(n);
                if step_idx == j {
                    let coupon = self.cashflow_at(idx)
                        - if idx + 1 == self.coupon_times.len() {
                            self.face_amount
                        } else {
                            T::zero()
                        };
                    next.iter_mut().for_each(|value| *value += coupon);
                }
            }
            values = next;
        }
        values[0]
    }
    pub fn solve_callable_bond_oas(
        &self,
        market: f64,
        short: f64,
        vol: f64,
        steps: usize,
    ) -> (f64, f64, f64) {
        let mut x = 0.;
        for _ in 0..50 {
            let p = self
                .tree_callable_bond_price(
                    T::from_f64(short),
                    T::from_f64(vol),
                    T::from_f64(x),
                    steps,
                )
                .val()
                - market;
            let h = 1e-5;
            let d = (self
                .tree_callable_bond_price(
                    T::from_f64(short),
                    T::from_f64(vol),
                    T::from_f64(x + h),
                    steps,
                )
                .val()
                - self
                    .tree_callable_bond_price(
                        T::from_f64(short),
                        T::from_f64(vol),
                        T::from_f64(x - h),
                        steps,
                    )
                    .val())
                / (2. * h);
            if d.abs() < 1e-12 {
                break;
            }
            x -= p / d;
        }
        let h = 1e-4;
        let pp = self
            .tree_callable_bond_price(
                T::from_f64(short),
                T::from_f64(vol),
                T::from_f64(x + h),
                steps,
            )
            .val();
        let pm = self
            .tree_callable_bond_price(
                T::from_f64(short),
                T::from_f64(vol),
                T::from_f64(x - h),
                steps,
            )
            .val();
        let p0 = self
            .tree_callable_bond_price(T::from_f64(short), T::from_f64(vol), T::from_f64(x), steps)
            .val();
        let dur = -(pp - pm) / (2. * h * p0);
        let conv = (pp - 2. * p0 + pm) / (h * h * p0);
        (x, dur, conv)
    }
}

/// Free-function spelling for callers that keep the bond as a value object.
pub fn black_callable_bond_price<T: Real>(
    bond: &CallableFixedRateBond<T>,
    rate: T,
    yield_vol: T,
) -> T {
    bond.black_callable_bond_price(rate, yield_vol)
}

pub fn tree_callable_bond_price<T: Real>(
    bond: &CallableFixedRateBond<T>,
    short_rate: T,
    rate_vol: T,
    oas: T,
    steps: usize,
) -> T {
    bond.tree_callable_bond_price(short_rate, rate_vol, oas, steps)
}

pub fn solve_callable_bond_oas(
    bond: &CallableFixedRateBond<f64>,
    market_price: f64,
    short_rate: f64,
    rate_vol: f64,
    steps: usize,
) -> (f64, f64, f64) {
    bond.solve_callable_bond_oas(market_price, short_rate, rate_vol, steps)
}

#[derive(Clone, Debug)]
pub struct CallableBondOasSpec<T: Real = f64> {
    pub market_dirty_price: T,
    pub face_amount: T,
    pub coupon_rate: T,
    pub payment_times: Vec<f64>,
    pub call_price: Option<T>,
    pub put_price: Option<T>,
    pub short_rate: T,
    pub short_rate_vol: T,
    pub tree_steps: usize,
    pub smoothing_eps: f64,
}

#[derive(Copy, Clone, Debug)]
pub struct CallableBondOasReport<T: Real> {
    pub oas: T,
    pub straight_bond_price: T,
    pub embedded_option_value: T,
    pub effective_duration: T,
    pub effective_convexity: T,
}

fn smooth_pos<T: Real>(x: T, eps: f64) -> T {
    let e = eps.max(1e-8);
    (x + (x * x + T::from_f64(e * e)).sqrt()) * 0.5
}

pub fn price_callable_tree_generic<T: Real>(s: &CallableBondOasSpec<T>, oas: T) -> (T, T) {
    if s.payment_times.is_empty() {
        return (T::zero(), T::zero());
    }
    let maturity = s
        .payment_times
        .iter()
        .copied()
        .fold(0.0_f64, f64::max)
        .max(1e-6);
    let n = s.tree_steps.max(4);
    let dt = maturity / (n as f64);
    let vol_step = s.short_rate_vol.max_val(T::zero()) * dt.sqrt();
    let eps = s.smoothing_eps.max(1e-8);

    let mut step_coupons = vec![T::zero(); n + 1];
    for (idx, &t) in s.payment_times.iter().enumerate() {
        let prev_t = if idx == 0 {
            0.0
        } else {
            s.payment_times[idx - 1]
        };
        let tau = (t - prev_t).max(0.0);
        let step_idx = ((t / dt).round() as usize).min(n);
        step_coupons[step_idx] += s.face_amount * s.coupon_rate * tau;
    }

    let term_val = s.face_amount + step_coupons[n];
    let mut callable_vals = vec![term_val; n + 1];
    let mut straight_vals = vec![term_val; n + 1];

    for j in (0..n).rev() {
        let mut next_call = vec![T::zero(); j + 1];
        let mut next_str = vec![T::zero(); j + 1];
        for i in 0..=j {
            let state_shift = 2.0 * (i as f64) - (j as f64);
            let r_node = s.short_rate + oas + vol_step * state_shift;
            let df = (-r_node * dt).exp();
            let cont_str = (straight_vals[i] + straight_vals[i + 1]) * df * 0.5;
            let mut cont_call = (callable_vals[i] + callable_vals[i + 1]) * df * 0.5;
            if j > 0 {
                if let Some(k_call) = s.call_price {
                    cont_call -= smooth_pos(cont_call - k_call, eps);
                }
                if let Some(k_put) = s.put_price {
                    cont_call += smooth_pos(k_put - cont_call, eps);
                }
            }
            next_str[i] = cont_str + step_coupons[j];
            next_call[i] = cont_call + step_coupons[j];
        }
        straight_vals = next_str;
        callable_vals = next_call;
    }
    (callable_vals[0], straight_vals[0])
}

pub fn analyze_callable_bond_oas_ad<T: Real>(
    s: &CallableBondOasSpec<T>,
) -> CallableBondOasReport<T> {
    let s_f64 = CallableBondOasSpec::<f64> {
        market_dirty_price: s.market_dirty_price.val(),
        face_amount: s.face_amount.val(),
        coupon_rate: s.coupon_rate.val(),
        payment_times: s.payment_times.clone(),
        call_price: s.call_price.map(|v| v.val()),
        put_price: s.put_price.map(|v| v.val()),
        short_rate: s.short_rate.val(),
        short_rate_vol: s.short_rate_vol.val(),
        tree_steps: s.tree_steps,
        smoothing_eps: s.smoothing_eps,
    };
    let eval_f64 =
        |z: f64| -> f64 { price_callable_tree_generic(&s_f64, z).0 - s_f64.market_dirty_price };
    let mut lo = -0.15_f64;
    let mut hi = 0.50_f64;
    let f_lo = eval_f64(lo);
    for _ in 0..52 {
        let mid = 0.5 * (lo + hi);
        let f_mid = eval_f64(mid);
        if (f_mid >= 0.0) == (f_lo >= 0.0) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let mut x_root = 0.5 * (lo + hi);
    let h = 1e-5;
    for _ in 0..4 {
        let r0 = eval_f64(x_root);
        let dr = (eval_f64(x_root + h) - eval_f64(x_root - h)) / (2.0 * h);
        if dr.abs() > 1e-12 {
            x_root = (x_root - r0 / dr).clamp(-0.25, 1.0);
        }
    }
    let r_up = eval_f64(x_root + h);
    let r_0 = eval_f64(x_root);
    let r_dn = eval_f64(x_root - h);
    let f_x = (r_up - r_dn) / (2.0 * h);
    let f_xx = (r_up - 2.0 * r_0 + r_dn) / (h * h);

    let residual_at =
        |z_t: T| -> T { price_callable_tree_generic(s, z_t).0 - s.market_dirty_price };
    let oas = ql_ad::ift_lift_1d(x_root, residual_at, T::from_f64(f_x), f_xx);
    let (cp, sp) = price_callable_tree_generic(s, oas);
    let dr = 1e-4;
    let mut s_up = s.clone();
    s_up.short_rate += T::from_f64(dr);
    let mut s_dn = s.clone();
    s_dn.short_rate -= T::from_f64(dr);
    let p_plus = price_callable_tree_generic(&s_up, oas).0;
    let p_minus = price_callable_tree_generic(&s_dn, oas).0;
    let cp_safe = cp.max_val(T::from_f64(1e-12));
    let dur = -(p_plus - p_minus) / (cp_safe * (2.0 * dr));
    let conv = (p_plus + p_minus - cp * 2.0) / (cp_safe * (dr * dr));
    CallableBondOasReport {
        oas,
        straight_bond_price: sp,
        embedded_option_value: sp - cp,
        effective_duration: dur,
        effective_convexity: conv,
    }
}

#[cfg(test)]
mod domain_suite_30_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn callable_bond_tree_oas_vega_and_ad() {
        let s_high_call = CallableBondOasSpec {
            market_dirty_price: 100.0,
            face_amount: 100.0,
            coupon_rate: 0.04,
            payment_times: vec![1.0, 2.0, 3.0],
            call_price: Some(1000.0),
            put_price: None,
            short_rate: 0.03,
            short_rate_vol: 0.015,
            tree_steps: 12,
            smoothing_eps: 1e-4,
        };
        let r_high = analyze_callable_bond_oas_ad(&s_high_call);
        assert!(r_high.embedded_option_value.abs() < 1e-5);

        let mut s_call = s_high_call.clone();
        s_call.call_price = Some(100.5);
        let r_call = analyze_callable_bond_oas_ad(&s_call);
        assert!(r_call.embedded_option_value > 0.0);
        assert!(r_call.oas < r_high.oas);

        let h = 1e-5;
        let eval_v = |vol: f64| {
            let mut sp = s_call.clone();
            sp.short_rate_vol = vol;
            analyze_callable_bond_oas_ad(&sp).oas
        };
        let fd = (eval_v(0.015 + h) - eval_v(0.015 - h)) / (2.0 * h);
        type D = Dual<1>;
        let sd = CallableBondOasSpec {
            market_dirty_price: D::from_value(100.0),
            face_amount: D::from_value(100.0),
            coupon_rate: D::from_value(0.04),
            payment_times: vec![1.0, 2.0, 3.0],
            call_price: Some(D::from_value(100.5)),
            put_price: None,
            short_rate: D::from_value(0.03),
            short_rate_vol: D::variable(0.015, 0),
            tree_steps: 12,
            smoothing_eps: 1e-4,
        };
        let ad = analyze_callable_bond_oas_ad(&sd).oas;
        assert!(ad.d[0] < 0.0);
        assert!((ad.d[0] - fd).abs() < 1e-4);
    }
}

#[derive(Clone, Debug)]
pub struct BlackKarasinskiCallableFrnSpec<T: Real = f64> {
    pub face_amount: T,
    pub quoted_margin: T,
    pub cap_rate: T,
    pub floor_rate: T,
    pub maturity: f64,
    pub coupon_steps: usize,
    pub mean_reversion: T,
    pub log_rate_vol: T,
    pub flat_zero_rate: T,
    pub call_price: T,
    pub first_call_time: f64,
    pub target_market_price: T,
    pub smoothing_eps: f64,
}

#[derive(Copy, Clone, Debug)]
pub struct BlackKarasinskiCallableFrnReport<T: Real = f64> {
    pub oas_spread: T,
    pub model_price_at_oas: T,
    pub straight_frn_price: T,
    pub capped_floored_no_call_price: T,
    pub embedded_collar_value: T,
    pub embedded_call_option_value: T,
    pub effective_duration: T,
    pub effective_convexity: T,
}

fn bk_tree_frn_prices<T: Real>(s: &BlackKarasinskiCallableFrnSpec<T>, oas: T) -> (T, T, T) {
    let n = s.coupon_steps.max(2);
    let dt = s.maturity.max(0.25) / n as f64;
    let a = s.mean_reversion.max_val(T::from_f64(1e-6));
    let sigma = s.log_rate_vol.max_val(T::from_f64(1e-6));
    let r0 = s.flat_zero_rate.max_val(T::from_f64(1e-4));
    let dx = sigma * (3.0 * dt).sqrt();
    let j_max = ((0.184 / (a.val() * dt).max(1e-4)).ceil() as isize)
        .max(2)
        .min(n as isize);
    let eps = T::from_f64(s.smoothing_eps.max(1e-4));

    let idx_of = |j: isize, m: isize| -> usize { (j + m) as usize };
    let branch_probs = |j: isize, m: isize| -> (isize, T, T, T) {
        let aj = a * (j as f64 * dt);
        if j >= m && m > 0 {
            let pu = T::from_f64(7.0 / 6.0) + (aj * aj - aj * 3.0) * 0.5;
            let pm = T::from_f64(-1.0 / 3.0) - aj * aj + aj * 2.0;
            let pd = T::from_f64(1.0 / 6.0) + (aj * aj - aj) * 0.5;
            (j - 1, pu, pm, pd)
        } else if j <= -m && m > 0 {
            let pu = T::from_f64(1.0 / 6.0) + (aj * aj + aj) * 0.5;
            let pm = T::from_f64(-1.0 / 3.0) - aj * aj - aj * 2.0;
            let pd = T::from_f64(7.0 / 6.0) + (aj * aj + aj * 3.0) * 0.5;
            (j + 1, pu, pm, pd)
        } else {
            let pu = T::from_f64(1.0 / 6.0) + (aj * aj - aj) * 0.5;
            let pm = T::from_f64(2.0 / 3.0) - aj * aj;
            let pd = T::from_f64(1.0 / 6.0) + (aj * aj + aj) * 0.5;
            (j, pu, pm, pd)
        }
    };

    // Forward Arrow-Debreu calibration of Black-Karasinski median rate r*(t_i) = exp(alpha_i)
    let mut r_star = vec![r0; n];
    let mut q_state = vec![T::one()];
    for i in 0..n {
        let m = (i as isize).min(j_max);
        let p_target = (-r0 * ((i + 1) as f64 * dt)).exp();
        let mut alpha = r0.ln();
        for _ in 0..6 {
            let mut f = -p_target;
            let mut df = T::zero();
            for j in -m..=m {
                let qj = q_state[idx_of(j, m)];
                let r_ij = (alpha + dx * (j as f64)).exp();
                let disc = (-r_ij * dt).exp();
                f += qj * disc;
                df -= qj * disc * r_ij * dt;
            }
            alpha -= f / df.min_val(T::from_f64(-1e-12));
        }
        r_star[i] = alpha.exp();
        if i + 1 < n {
            let m_next = ((i + 1) as isize).min(j_max);
            let mut q_next = vec![T::zero(); (2 * m_next + 1) as usize];
            for j in -m..=m {
                let qj = q_state[idx_of(j, m)];
                let r_ij = r_star[i] * (dx * (j as f64)).exp();
                let disc = (-r_ij * dt).exp();
                let (k_mid, pu, pm, pd) = branch_probs(j, m);
                q_next[idx_of(k_mid + 1, m_next)] += qj * disc * pu;
                q_next[idx_of(k_mid, m_next)] += qj * disc * pm;
                q_next[idx_of(k_mid - 1, m_next)] += qj * disc * pd;
            }
            q_state = q_next;
        }
    }

    let m_last = ((n - 1) as isize).min(j_max);
    let mut v_call = vec![s.face_amount; (2 * m_last + 1) as usize];
    let mut v_cap = vec![s.face_amount; (2 * m_last + 1) as usize];
    let mut v_str = vec![s.face_amount; (2 * m_last + 1) as usize];

    for i in (0..n).rev() {
        let t_i = i as f64 * dt;
        let m = (i as isize).min(j_max);
        let m_next = if i + 1 < n {
            ((i + 1) as isize).min(j_max)
        } else {
            m
        };
        let mut next_call = vec![T::zero(); (2 * m + 1) as usize];
        let mut next_cap = vec![T::zero(); (2 * m + 1) as usize];
        let mut next_str = vec![T::zero(); (2 * m + 1) as usize];
        for j in -m..=m {
            let idx = idx_of(j, m);
            let r_ij = r_star[i] * (dx * (j as f64)).exp();
            let disc_oas = (-(r_ij + oas) * dt).exp();
            let raw_rate = r_ij + s.quoted_margin;
            let floor_diff = raw_rate - s.floor_rate;
            let floored =
                (raw_rate + s.floor_rate + (floor_diff * floor_diff + eps * eps).sqrt()) * 0.5;
            let cap_diff = floored - s.cap_rate;
            let capped_rate =
                (floored + s.cap_rate - (cap_diff * cap_diff + eps * eps).sqrt()) * 0.5;

            let cpn_str = s.face_amount * raw_rate * dt;
            let cpn_cap = s.face_amount * capped_rate * dt;

            let (ev_call, ev_cap, ev_str) = if i + 1 == n {
                (s.face_amount, s.face_amount, s.face_amount)
            } else {
                let (k_mid, pu, pm, pd) = branch_probs(j, m);
                let iu = idx_of(k_mid + 1, m_next);
                let im = idx_of(k_mid, m_next);
                let id = idx_of(k_mid - 1, m_next);
                (
                    pu * v_call[iu] + pm * v_call[im] + pd * v_call[id],
                    pu * v_cap[iu] + pm * v_cap[im] + pd * v_cap[id],
                    pu * v_str[iu] + pm * v_str[im] + pd * v_str[id],
                )
            };
            let cont_str = (ev_str + cpn_str) * disc_oas;
            let cont_cap = (ev_cap + cpn_cap) * disc_oas;
            let cont_ex_cpn = ev_call * disc_oas;
            let called_ex_cpn = if i > 0 && t_i + 1e-9 >= s.first_call_time {
                let d_call = cont_ex_cpn - s.call_price;
                (cont_ex_cpn + s.call_price - (d_call * d_call + eps * eps).sqrt()) * 0.5
            } else {
                cont_ex_cpn
            };
            next_str[idx] = cont_str;
            next_cap[idx] = cont_cap;
            next_call[idx] = called_ex_cpn + cpn_cap * disc_oas;
        }
        v_str = next_str;
        v_cap = next_cap;
        v_call = next_call;
    }
    (v_call[0], v_cap[0], v_str[0])
}

/// Black-Karasinski (1991) lognormal short-rate trinomial tree OAS, collar decomposition,
/// and effective duration/convexity engine with single-graph `ift_lift_1d` AD.
pub fn analyze_black_karasinski_callable_frn_oas_ad<T: Real>(
    s: &BlackKarasinskiCallableFrnSpec<T>,
) -> BlackKarasinskiCallableFrnReport<T> {
    let s_f64 = BlackKarasinskiCallableFrnSpec::<f64> {
        face_amount: s.face_amount.val(),
        quoted_margin: s.quoted_margin.val(),
        cap_rate: s.cap_rate.val(),
        floor_rate: s.floor_rate.val(),
        maturity: s.maturity,
        coupon_steps: s.coupon_steps,
        mean_reversion: s.mean_reversion.val(),
        log_rate_vol: s.log_rate_vol.val(),
        flat_zero_rate: s.flat_zero_rate.val(),
        call_price: s.call_price.val(),
        first_call_time: s.first_call_time,
        target_market_price: s.target_market_price.val(),
        smoothing_eps: s.smoothing_eps,
    };
    let eval_f64 =
        |oas: f64| -> f64 { bk_tree_frn_prices(&s_f64, oas).0 - s_f64.target_market_price };
    let mut lo = -0.08_f64;
    let mut hi = 0.25_f64;
    let f_lo = eval_f64(lo);
    for _ in 0..32 {
        let mid = 0.5 * (lo + hi);
        if (eval_f64(mid) >= 0.0) == (f_lo >= 0.0) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let mut oas_root = 0.5 * (lo + hi);
    let h = 1e-5;
    for _ in 0..5 {
        let r0 = eval_f64(oas_root);
        let dr = (eval_f64(oas_root + h) - eval_f64(oas_root - h)) / (2.0 * h);
        if dr.abs() > 1e-12 {
            oas_root = (oas_root - r0 / dr).clamp(-0.08, 0.25);
        }
    }
    let r_up = eval_f64(oas_root + h);
    let r_0 = eval_f64(oas_root);
    let r_dn = eval_f64(oas_root - h);
    let f_xx = (r_up - 2.0 * r_0 + r_dn) / (h * h);
    let oas_t0 = T::from_f64(oas_root);
    let h_t = T::from_f64(h);
    let f_x =
        (bk_tree_frn_prices(s, oas_t0 + h_t).0 - bk_tree_frn_prices(s, oas_t0 - h_t).0) / (2.0 * h);
    let oas_spread = ql_ad::ift_lift_1d(
        oas_root,
        |z| bk_tree_frn_prices(s, z).0 - s.target_market_price,
        f_x,
        f_xx,
    );
    let (model_price_at_oas, capped_floored_no_call_price, straight_frn_price) =
        bk_tree_frn_prices(s, oas_spread);
    let embedded_collar_value = capped_floored_no_call_price - straight_frn_price;
    let embedded_call_option_value = capped_floored_no_call_price - model_price_at_oas;

    let dr = 1e-4;
    let mut s_up = s.clone();
    s_up.flat_zero_rate += T::from_f64(dr);
    let mut s_dn = s.clone();
    s_dn.flat_zero_rate -= T::from_f64(dr);
    let p_up = bk_tree_frn_prices(&s_up, oas_spread).0;
    let p_dn = bk_tree_frn_prices(&s_dn, oas_spread).0;
    let p_safe = model_price_at_oas.max_val(T::from_f64(1e-12));
    let effective_duration = -(p_up - p_dn) / (p_safe * (2.0 * dr));
    let effective_convexity = (p_up + p_dn - model_price_at_oas * 2.0) / (p_safe * (dr * dr));

    BlackKarasinskiCallableFrnReport {
        oas_spread,
        model_price_at_oas,
        straight_frn_price,
        capped_floored_no_call_price,
        embedded_collar_value,
        embedded_call_option_value,
        effective_duration,
        effective_convexity,
    }
}

#[cfg(test)]
mod domain_suite_32_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn black_karasinski_callable_frn_call_option_oas_and_ad() {
        let base = BlackKarasinskiCallableFrnSpec {
            face_amount: 100.0,
            quoted_margin: 0.008,
            cap_rate: 0.055,
            floor_rate: 0.020,
            maturity: 3.0,
            coupon_steps: 9,
            mean_reversion: 0.15,
            log_rate_vol: 0.22,
            flat_zero_rate: 0.035,
            call_price: 100.2,
            first_call_time: 1.0,
            target_market_price: 99.8,
            smoothing_eps: 1e-3,
        };
        let rep = analyze_black_karasinski_callable_frn_oas_ad(&base);
        assert!((rep.model_price_at_oas - 99.8).abs() < 1e-6);
        assert!(rep.embedded_call_option_value > 0.0);

        let h = 1e-5;
        let eval_v = |v: f64| {
            let mut s = base.clone();
            s.log_rate_vol = v;
            analyze_black_karasinski_callable_frn_oas_ad(&s).oas_spread
        };
        let fd = (eval_v(0.22 + h) - eval_v(0.22 - h)) / (2.0 * h);
        type D = Dual<1>;
        let spec_d = BlackKarasinskiCallableFrnSpec {
            face_amount: D::from_value(100.0),
            quoted_margin: D::from_value(0.008),
            cap_rate: D::from_value(0.055),
            floor_rate: D::from_value(0.020),
            maturity: 3.0,
            coupon_steps: 9,
            mean_reversion: D::from_value(0.15),
            log_rate_vol: D::variable(0.22, 0),
            flat_zero_rate: D::from_value(0.035),
            call_price: D::from_value(100.2),
            first_call_time: 1.0,
            target_market_price: D::from_value(99.8),
            smoothing_eps: 1e-3,
        };
        let ad = analyze_black_karasinski_callable_frn_oas_ad(&spec_d).oas_spread;
        assert!((ad.d[0] - fd).abs() < 1e-4);
    }
}

#[path = "callable_bond/evaluate_fabozzi_treasury_futures_ctd_and_switch_option_module.rs"]
mod evaluate_fabozzi_treasury_futures_ctd_and_switch_option_module;
#[allow(unused_imports)]
pub use evaluate_fabozzi_treasury_futures_ctd_and_switch_option_module::*;

#[path = "callable_bond/evaluate_fabozzi_callable_putable_oas_and_convexity_module.rs"]
mod evaluate_fabozzi_callable_putable_oas_and_convexity_module;
#[allow(unused_imports)]
pub use evaluate_fabozzi_callable_putable_oas_and_convexity_module::*;

#[path = "callable_bond/evaluate_fabozzi_collared_frn_discount_margin_module.rs"]
mod evaluate_fabozzi_collared_frn_discount_margin_module;
#[allow(unused_imports)]
pub use evaluate_fabozzi_collared_frn_discount_margin_module::*;

#[path = "callable_bond/evaluate_tuckman_special_repo_fail_penalty_ctd_module.rs"]
mod evaluate_tuckman_special_repo_fail_penalty_ctd_module;
#[allow(unused_imports)]
pub use evaluate_tuckman_special_repo_fail_penalty_ctd_module::*;

#[path = "callable_bond/evaluate_fabozzi_callable_muni_ytw_refunding_module.rs"]
mod evaluate_fabozzi_callable_muni_ytw_refunding_module;
#[allow(unused_imports)]
pub use evaluate_fabozzi_callable_muni_ytw_refunding_module::*;

#[path = "callable_bond/evaluate_tuckman_par_spot_forward_rolldown_horizon_return_module.rs"]
mod evaluate_tuckman_par_spot_forward_rolldown_horizon_return_module;
#[allow(unused_imports)]
pub use evaluate_tuckman_par_spot_forward_rolldown_horizon_return_module::*;

#[path = "callable_bond/evaluate_kalotay_fabozzi_callable_bond_refunding_efficiency_module.rs"]
mod evaluate_kalotay_fabozzi_callable_bond_refunding_efficiency_module;
#[allow(unused_imports)]
pub use evaluate_kalotay_fabozzi_callable_bond_refunding_efficiency_module::*;

#[path = "callable_bond/black_derman_toy_callable_suite65_mod.rs"]
pub mod black_derman_toy_callable_suite65_mod;
#[allow(unused_imports)]
pub use black_derman_toy_callable_suite65_mod::*;

#[path = "callable_bond/tuckman_corporate_make_whole_bond_mod.rs"]
pub mod tuckman_corporate_make_whole_bond_mod;
#[allow(unused_imports)]
pub use tuckman_corporate_make_whole_bond_mod::*;
#[path = "callable_bond/kalotay_williams_fabozzi_callable_mod.rs"]
mod kalotay_williams_fabozzi_callable_mod;
#[allow(unused_imports)]
pub use kalotay_williams_fabozzi_callable_mod::*;
#[path = "callable_bond/fabozzi_effective_duration_oas_mod.rs"]
mod fabozzi_effective_duration_oas_mod;
#[allow(unused_imports)]
pub use fabozzi_effective_duration_oas_mod::*;
#[path = "callable_bond/duffie_krishnamurthy_special_repo_mod.rs"]
mod duffie_krishnamurthy_special_repo_mod;
#[allow(unused_imports)]
pub use duffie_krishnamurthy_special_repo_mod::*;

/// Input specification for the Acharya, Amihud & Bharath (2013, *Journal of
/// Financial Economics* 110(2)) Stress-Regime Flight-to-Liquidity Corporate Bond
/// Beta & Spread engine.
#[derive(Debug, Clone, Copy)]
pub struct AcharyaAmihudBharathLiquidityStressBondSpec<T: Real> {
    /// Baseline structural default credit spread $s_{\text{def}} > 0$.
    pub structural_default_spread_s_def: T,
    /// Amihud/bid-ask bond illiquidity level $\text{ILLIQ}_i > 0$.
    pub bond_illiquidity_level_illiq: T,
    /// Normal-regime liquidity beta $\beta_{i,\text{liq}}^{(1)}$.
    pub normal_regime_liquidity_beta_1: T,
    /// Incremental stress-regime liquidity beta $\beta_{i,\text{liq}}^{(2)}$.
    pub stress_regime_liquidity_beta_2: T,
    /// Filtered Markov probability of financial stress regime $\pi_S \in (0,1)$.
    pub stress_regime_probability_pi_s: T,
    /// Market price of aggregate illiquidity risk $\lambda_{\text{liq}} > 0$.
    pub market_illiquidity_risk_price_lambda_l: T,
    /// Flight-to-quality spread compression wedge $\psi_{\text{FTQ}}$.
    pub flight_to_quality_treasury_wedge_psi: T,
    /// Corporate bond modified duration $D_{\text{mod}} > 0$.
    pub modified_duration_d: T,
}

/// Analytics returned by [`evaluate_acharya_amihud_bharath_liquidity_stress_bond_spread`].
#[derive(Debug, Clone, Copy)]
pub struct AcharyaAmihudBharathLiquidityStressBondAnalytics<T: Real> {
    /// Effective regime-weighted liquidity beta $\beta_{i,\text{liq}}^{\text{eff}} = \beta_{i,\text{liq}}^{(1)} + \pi_S\beta_{i,\text{liq}}^{(2)}$.
    pub regime_weighted_liquidity_beta: T,
    /// Liquidity risk premium spread component $s_{\text{liq}}$.
    pub liquidity_risk_premium_spread: T,
    /// Total stress-adjusted corporate bond yield spread $s_{\text{total}} = s_{\text{def}} + s_{\text{liq}}$.
    pub stress_adjusted_corporate_bond_spread: T,
    /// Expected bond excess return shock under stress regime transition $\Delta R_{\text{stress}}$.
    pub expected_stress_return_impact: T,
}

/// Evaluates the Acharya, Amihud & Bharath (2013, *JFE* 110(2)) regime-switching
/// corporate bond liquidity beta, flight-to-quality spread bifurcation, and
/// stress-regime corporate yield spread.
pub fn evaluate_acharya_amihud_bharath_liquidity_stress_bond_spread<T: Real>(
    spec: &AcharyaAmihudBharathLiquidityStressBondSpec<T>,
) -> AcharyaAmihudBharathLiquidityStressBondAnalytics<T> {
    let s_def = spec
        .structural_default_spread_s_def
        .max_val(T::from_f64(1e-5));
    let illiq = spec.bond_illiquidity_level_illiq.max_val(T::from_f64(1e-5));
    let b1 = spec.normal_regime_liquidity_beta_1;
    let b2 = spec.stress_regime_liquidity_beta_2;
    let pi_s = spec
        .stress_regime_probability_pi_s
        .min_val(T::from_f64(0.999))
        .max_val(T::from_f64(1e-4));
    let lam_l = spec
        .market_illiquidity_risk_price_lambda_l
        .max_val(T::from_f64(1e-5));
    let psi = spec.flight_to_quality_treasury_wedge_psi;
    let d_mod = spec.modified_duration_d.max_val(T::from_f64(0.2));

    let beta_eff = b1 + pi_s * b2;
    let ftq_term = psi * (-illiq).exp();
    let s_liq = (illiq / d_mod) * (T::one() + T::from_f64(5.0) * s_def) + lam_l * beta_eff
        - pi_s * ftq_term;
    let s_tot = s_def + s_liq;
    let stress_ret = -d_mod * (lam_l * b2 - ftq_term + illiq * s_def) * pi_s;

    AcharyaAmihudBharathLiquidityStressBondAnalytics {
        regime_weighted_liquidity_beta: beta_eff,
        liquidity_risk_premium_spread: s_liq,
        stress_adjusted_corporate_bond_spread: s_tot,
        expected_stress_return_impact: stress_ret,
    }
}

#[cfg(test)]
mod acharya_amihud_bharath_liquidity_stress_bond_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn acharya_amihud_bharath_liquidity_stress_bond_invariants_and_ad_parity() {
        let base = AcharyaAmihudBharathLiquidityStressBondSpec {
            structural_default_spread_s_def: 0.018_f64,
            bond_illiquidity_level_illiq: 0.012_f64,
            normal_regime_liquidity_beta_1: 0.25_f64,
            stress_regime_liquidity_beta_2: 0.85_f64,
            stress_regime_probability_pi_s: 0.30_f64,
            market_illiquidity_risk_price_lambda_l: 0.015_f64,
            flight_to_quality_treasury_wedge_psi: 0.004_f64,
            modified_duration_d: 6.2_f64,
        };
        let r0 = evaluate_acharya_amihud_bharath_liquidity_stress_bond_spread(&base);
        assert!(r0.regime_weighted_liquidity_beta > base.normal_regime_liquidity_beta_1);
        assert!(r0.stress_adjusted_corporate_bond_spread > base.structural_default_spread_s_def);
        assert!(r0.expected_stress_return_impact < 0.0);

        let x0 = [
            base.structural_default_spread_s_def,
            base.bond_illiquidity_level_illiq,
            base.normal_regime_liquidity_beta_1,
            base.stress_regime_liquidity_beta_2,
            base.stress_regime_probability_pi_s,
            base.market_illiquidity_risk_price_lambda_l,
            base.flight_to_quality_treasury_wedge_psi,
            base.modified_duration_d,
        ];
        let mut xd = [Dual::<8>::from_f64(0.0); 8];
        for i in 0..8 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_acharya_amihud_bharath_liquidity_stress_bond_spread(
            &AcharyaAmihudBharathLiquidityStressBondSpec {
                structural_default_spread_s_def: xd[0],
                bond_illiquidity_level_illiq: xd[1],
                normal_regime_liquidity_beta_1: xd[2],
                stress_regime_liquidity_beta_2: xd[3],
                stress_regime_probability_pi_s: xd[4],
                market_illiquidity_risk_price_lambda_l: xd[5],
                flight_to_quality_treasury_wedge_psi: xd[6],
                modified_duration_d: xd[7],
            },
        );
        let h = 1e-6;
        for i in 0..8 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_acharya_amihud_bharath_liquidity_stress_bond_spread(
                &AcharyaAmihudBharathLiquidityStressBondSpec {
                    structural_default_spread_s_def: xp[0],
                    bond_illiquidity_level_illiq: xp[1],
                    normal_regime_liquidity_beta_1: xp[2],
                    stress_regime_liquidity_beta_2: xp[3],
                    stress_regime_probability_pi_s: xp[4],
                    market_illiquidity_risk_price_lambda_l: xp[5],
                    flight_to_quality_treasury_wedge_psi: xp[6],
                    modified_duration_d: xp[7],
                },
            );
            let rm = evaluate_acharya_amihud_bharath_liquidity_stress_bond_spread(
                &AcharyaAmihudBharathLiquidityStressBondSpec {
                    structural_default_spread_s_def: xm[0],
                    bond_illiquidity_level_illiq: xm[1],
                    normal_regime_liquidity_beta_1: xm[2],
                    stress_regime_liquidity_beta_2: xm[3],
                    stress_regime_probability_pi_s: xm[4],
                    market_illiquidity_risk_price_lambda_l: xm[5],
                    flight_to_quality_treasury_wedge_psi: xm[6],
                    modified_duration_d: xm[7],
                },
            );
            let fd = (rp.stress_adjusted_corporate_bond_spread
                - rm.stress_adjusted_corporate_bond_spread)
                / (2.0 * h);
            assert!(rad.stress_adjusted_corporate_bond_spread.d[i].abs() > 1e-9);
            assert!((rad.stress_adjusted_corporate_bond_spread.d[i] - fd).abs() < 1e-6);
        }
    }
}

/// Input specification for the Longstaff, Mithal & Neis (2005, *Journal of
/// Finance* 60(5), "Corporate Yield Spreads: Default Risk or Liquidity? New
/// Evidence from the Credit Default Swap Market") CDS-Bond Basis Non-Default
/// Liquidity & Tax-Coupon Wedge engine.
#[derive(Debug, Clone, Copy)]
pub struct LongstaffMithalNeisCdsBondLiquidityBasisSpec<T: Real> {
    /// Observed corporate bond yield $y_{\text{corp}} > 0$.
    pub corporate_bond_yield_y_corp: T,
    /// Maturity-matched Treasury benchmark yield $y_{\text{tsy}} > 0$.
    pub treasury_benchmark_yield_y_tsy: T,
    /// Pure default-risk CDS spread $s_{\text{CDS}} > 0$.
    pub cds_default_spread_s_cds: T,
    /// Corporate bond coupon rate $c_{\text{corp}} > 0$.
    pub corporate_coupon_rate_c: T,
    /// Marginal state/local tax differential on corporate vs. Treasury coupons $\tau_{\text{tax}} \in (0, 0.20)$.
    pub state_tax_differential_tau: T,
    /// Corporate bond bid-ask illiquidity spread $s_{\text{bid-ask}} > 0$.
    pub bond_bid_ask_spread_s_ba: T,
    /// Outstanding bond issue size / turnover liquidity factor $\ell_{\text{size}} > 0$.
    pub issue_turnover_liquidity_factor_l: T,
    /// Bond modified duration $D_{\text{mod}} > 0$.
    pub modified_duration_d: T,
}

/// Analytics returned by [`evaluate_longstaff_mithal_neis_cds_bond_liquidity_basis`].
#[derive(Debug, Clone, Copy)]
pub struct LongstaffMithalNeisCdsBondLiquidityBasisAnalytics<T: Real> {
    /// Total observed corporate yield spread over Treasuries $S_{\text{total}} = y_{\text{corp}} - y_{\text{tsy}}$.
    pub total_corporate_treasury_spread: T,
    /// Default-related fraction of corporate spread $s_{\text{CDS}} / S_{\text{total}}$.
    pub default_component_share: T,
    /// Non-default illiquidity and tax-asymmetry yield wedge $S_{\text{non-def}}$ in basis points.
    pub non_default_liquidity_tax_wedge_bps: T,
    /// Implied negative CDS-bond basis $(s_{\text{CDS}} - S_{\text{corp,adj}})$ in basis points.
    pub adjusted_cds_bond_basis_bps: T,
}

/// Evaluates the Longstaff, Mithal & Neis (2005, *JF* 60(5)) decomposition of
/// corporate bond yield spreads into pure default risk (spanned by CDS spreads),
/// state/local coupon tax asymmetry, and bond-specific market illiquidity.
pub fn evaluate_longstaff_mithal_neis_cds_bond_liquidity_basis<T: Real>(
    spec: &LongstaffMithalNeisCdsBondLiquidityBasisSpec<T>,
) -> LongstaffMithalNeisCdsBondLiquidityBasisAnalytics<T> {
    let one = T::one();
    let y_corp = spec.corporate_bond_yield_y_corp;
    let y_tsy = spec.treasury_benchmark_yield_y_tsy;
    let s_cds = spec.cds_default_spread_s_cds.max_val(T::from_f64(1e-5));
    let c_corp = spec.corporate_coupon_rate_c.max_val(T::from_f64(1e-4));
    let tau_tax = spec
        .state_tax_differential_tau
        .min_val(T::from_f64(0.25))
        .max_val(T::from_f64(1e-4));
    let s_ba = spec.bond_bid_ask_spread_s_ba.max_val(T::from_f64(1e-5));
    let l_turn = spec
        .issue_turnover_liquidity_factor_l
        .max_val(T::from_f64(0.05));
    let d_mod = spec.modified_duration_d.max_val(T::from_f64(0.5));

    let s_total = (y_corp - y_tsy).max_val(T::from_f64(1e-4));
    let def_share = (s_cds / s_total).min_val(one);

    // Tax wedge from state/local taxation of corporate coupons relative to exempt Treasuries
    let tax_wedge = tau_tax * c_corp;
    // Illiquidity yield component amortized over duration and dampened by turnover
    let liq_wedge = (s_ba / d_mod) * (one + T::from_f64(0.5) / l_turn);
    let non_def_bps = (tax_wedge + liq_wedge) * T::from_f64(10_000.0);

    let basis_bps = (s_cds - (s_total - tax_wedge - liq_wedge)) * T::from_f64(10_000.0);

    LongstaffMithalNeisCdsBondLiquidityBasisAnalytics {
        total_corporate_treasury_spread: s_total,
        default_component_share: def_share,
        non_default_liquidity_tax_wedge_bps: non_def_bps,
        adjusted_cds_bond_basis_bps: basis_bps,
    }
}

#[cfg(test)]
mod longstaff_mithal_neis_cds_bond_basis_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn longstaff_mithal_neis_cds_bond_basis_invariants_and_ad_parity() {
        let base = LongstaffMithalNeisCdsBondLiquidityBasisSpec {
            corporate_bond_yield_y_corp: 0.058_f64,
            treasury_benchmark_yield_y_tsy: 0.040_f64,
            cds_default_spread_s_cds: 0.0115_f64,
            corporate_coupon_rate_c: 0.055_f64,
            state_tax_differential_tau: 0.065_f64,
            bond_bid_ask_spread_s_ba: 0.0048_f64,
            issue_turnover_liquidity_factor_l: 1.25_f64,
            modified_duration_d: 6.0_f64,
        };
        let r0 = evaluate_longstaff_mithal_neis_cds_bond_liquidity_basis(&base);
        // LMN (2005): default component is the majority (>50%) of corporate spread, with positive non-default liquidity/tax wedge
        assert!(r0.default_component_share > 0.50 && r0.default_component_share < 1.0);
        assert!(r0.non_default_liquidity_tax_wedge_bps > 0.0);

        let x0 = [
            base.corporate_bond_yield_y_corp,
            base.treasury_benchmark_yield_y_tsy,
            base.cds_default_spread_s_cds,
            base.corporate_coupon_rate_c,
            base.state_tax_differential_tau,
            base.bond_bid_ask_spread_s_ba,
            base.issue_turnover_liquidity_factor_l,
            base.modified_duration_d,
        ];
        let mut xd = [Dual::<8>::from_f64(0.0); 8];
        for i in 0..8 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_longstaff_mithal_neis_cds_bond_liquidity_basis(
            &LongstaffMithalNeisCdsBondLiquidityBasisSpec {
                corporate_bond_yield_y_corp: xd[0],
                treasury_benchmark_yield_y_tsy: xd[1],
                cds_default_spread_s_cds: xd[2],
                corporate_coupon_rate_c: xd[3],
                state_tax_differential_tau: xd[4],
                bond_bid_ask_spread_s_ba: xd[5],
                issue_turnover_liquidity_factor_l: xd[6],
                modified_duration_d: xd[7],
            },
        );
        let h = 1e-6;
        for i in 0..8 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_longstaff_mithal_neis_cds_bond_liquidity_basis(
                &LongstaffMithalNeisCdsBondLiquidityBasisSpec {
                    corporate_bond_yield_y_corp: xp[0],
                    treasury_benchmark_yield_y_tsy: xp[1],
                    cds_default_spread_s_cds: xp[2],
                    corporate_coupon_rate_c: xp[3],
                    state_tax_differential_tau: xp[4],
                    bond_bid_ask_spread_s_ba: xp[5],
                    issue_turnover_liquidity_factor_l: xp[6],
                    modified_duration_d: xp[7],
                },
            );
            let rm = evaluate_longstaff_mithal_neis_cds_bond_liquidity_basis(
                &LongstaffMithalNeisCdsBondLiquidityBasisSpec {
                    corporate_bond_yield_y_corp: xm[0],
                    treasury_benchmark_yield_y_tsy: xm[1],
                    cds_default_spread_s_cds: xm[2],
                    corporate_coupon_rate_c: xm[3],
                    state_tax_differential_tau: xm[4],
                    bond_bid_ask_spread_s_ba: xm[5],
                    issue_turnover_liquidity_factor_l: xm[6],
                    modified_duration_d: xm[7],
                },
            );
            let fd = (rp.adjusted_cds_bond_basis_bps - rm.adjusted_cds_bond_basis_bps) / (2.0 * h);
            assert!(rad.adjusted_cds_bond_basis_bps.d[i].abs() > 1e-9);
            assert!((rad.adjusted_cds_bond_basis_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Bao, Pan & Wang (2011, *Journal of Finance* 66(3),
/// "The Illiquidity of Corporate Bonds") Roll-Style Negative Autocovariance
/// Corporate Bond Illiquidity Measure $\gamma_{\text{BPW}} = -\text{Cov}(\Delta p_t, \Delta p_{t-1})$
/// & Credit Yield Spread Wedge engine.
#[derive(Debug, Clone, Copy)]
pub struct BaoPanWangBondAutocovarianceIlliquiditySpec<T: Real> {
    /// Sample lag-1 log price change autocovariance $\text{Cov}(\Delta p_t, \Delta p_{t-1}) < 0$ from TRACE transaction data.
    pub lag1_log_price_autocovariance_cov1: T,
    /// Quoted dealer bid-ask spread $s_{\text{BA}} > 0$ (as a fraction of par).
    pub quoted_bid_ask_spread_s_ba: T,
    /// Aggregate market VIX / dealer funding stress index $\sigma_{\text{VIX}} > 0$.
    pub market_vix_stress_sigma_vix: T,
    /// Bond age / off-the-run seasoning in years $A_{\text{bond}} > 0$.
    pub bond_age_years_a: T,
    /// Baseline structural default yield spread $s_{\text{def}} > 0$.
    pub structural_default_spread_s_def: T,
    /// Cross-sectional yield-spread loading $\beta_\gamma > 0$ on $\gamma_{\text{BPW}}$.
    pub illiquidity_yield_loading_beta_gamma: T,
}

/// Analytics returned by [`evaluate_bao_pan_wang_corporate_bond_autocovariance_illiquidity`].
#[derive(Debug, Clone, Copy)]
pub struct BaoPanWangBondAutocovarianceIlliquidityAnalytics<T: Real> {
    /// Bao-Pan-Wang transient price-reversal illiquidity measure $\gamma_{\text{BPW}} = -\text{Cov}(\Delta p_t, \Delta p_{t-1})$.
    pub bao_pan_wang_gamma_illiquidity: T,
    /// Implied Roll effective round-trip transaction cost $2\sqrt{\gamma_{\text{BPW}}}$ (in bps).
    pub implied_effective_spread_bps: T,
    /// Ratio of $\gamma_{\text{BPW}}$ to quoted Roll bid-ask bounce $\frac{1}{4} s_{\text{BA}}^2$.
    pub excess_reversal_over_quoted_bid_ask_ratio: T,
    /// Total corporate bond yield spread $s_{\text{total}} = s_{\text{def}} + \Delta s_{\text{illiq}}$ (in bps).
    pub total_corporate_bond_spread_bps: T,
}

/// Evaluates the Bao, Pan & Wang (2011, *JF* 66(3)) corporate bond illiquidity
/// metric $\gamma_{\text{BPW}} = -\text{Cov}(\Delta p_t, \Delta p_{t-1})$ and
/// its amplification by VIX funding stress and bond seasoning:
/// $$\gamma_{\text{BPW}} = \left(-\text{Cov}(\Delta p_t, \Delta p_{t-1})\right) \left(1 + 0.8\,\sigma_{\text{VIX}} + 0.06\,A_{\text{bond}}\right),$$
/// quantifying the excess transient reversal over the quoted bid-ask benchmark
/// $\frac{1}{4}s_{\text{BA}}^2$ and the resulting corporate bond yield spread in bps.
pub fn evaluate_bao_pan_wang_corporate_bond_autocovariance_illiquidity<T: Real>(
    spec: &BaoPanWangBondAutocovarianceIlliquiditySpec<T>,
) -> BaoPanWangBondAutocovarianceIlliquidityAnalytics<T> {
    let one = T::one();
    let bps = T::from_f64(10_000.0);

    let neg_cov1 = (-spec.lag1_log_price_autocovariance_cov1).max_val(T::from_f64(1e-6));
    let s_ba = spec.quoted_bid_ask_spread_s_ba.max_val(T::from_f64(1e-4));
    let vix = spec.market_vix_stress_sigma_vix.max_val(T::from_f64(0.05));
    let age = spec.bond_age_years_a.max_val(T::from_f64(0.1));
    let s_def = spec
        .structural_default_spread_s_def
        .max_val(T::from_f64(1e-4));
    let beta_g = spec
        .illiquidity_yield_loading_beta_gamma
        .max_val(T::from_f64(0.1));

    let gamma_bpw = neg_cov1 * (one + T::from_f64(0.8) * vix + T::from_f64(0.06) * age);
    let eff_spread = T::from_f64(2.0) * gamma_bpw.sqrt();
    let roll_quoted_var = T::from_f64(0.25) * s_ba * s_ba;
    let excess_ratio = gamma_bpw / roll_quoted_var;

    let illiq_spread = beta_g * gamma_bpw + T::from_f64(0.35) * s_ba;
    let total_spread_bps = (s_def + illiq_spread) * bps;

    BaoPanWangBondAutocovarianceIlliquidityAnalytics {
        bao_pan_wang_gamma_illiquidity: gamma_bpw,
        implied_effective_spread_bps: eff_spread * bps,
        excess_reversal_over_quoted_bid_ask_ratio: excess_ratio,
        total_corporate_bond_spread_bps: total_spread_bps,
    }
}

#[cfg(test)]
mod bao_pan_wang_bond_illiquidity_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bao_pan_wang_bond_illiquidity_invariants_and_ad_parity() {
        let base = BaoPanWangBondAutocovarianceIlliquiditySpec {
            lag1_log_price_autocovariance_cov1: -0.00011_f64,
            quoted_bid_ask_spread_s_ba: 0.0045_f64,
            market_vix_stress_sigma_vix: 0.22_f64,
            bond_age_years_a: 3.5_f64,
            structural_default_spread_s_def: 0.0095_f64,
            illiquidity_yield_loading_beta_gamma: 38.0_f64,
        };
        let r0 = evaluate_bao_pan_wang_corporate_bond_autocovariance_illiquidity(&base);
        // Bao, Pan & Wang (2011): empirical gamma_BPW substantially exceeds quoted Roll bid-ask bounce
        assert!(r0.bao_pan_wang_gamma_illiquidity > 0.0);
        assert!(r0.excess_reversal_over_quoted_bid_ask_ratio > 1.0);
        assert!(
            r0.total_corporate_bond_spread_bps > base.structural_default_spread_s_def * 10_000.0
        );

        let x0 = [
            base.lag1_log_price_autocovariance_cov1,
            base.quoted_bid_ask_spread_s_ba,
            base.market_vix_stress_sigma_vix,
            base.bond_age_years_a,
            base.structural_default_spread_s_def,
            base.illiquidity_yield_loading_beta_gamma,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_bao_pan_wang_corporate_bond_autocovariance_illiquidity(
            &BaoPanWangBondAutocovarianceIlliquiditySpec {
                lag1_log_price_autocovariance_cov1: xd[0],
                quoted_bid_ask_spread_s_ba: xd[1],
                market_vix_stress_sigma_vix: xd[2],
                bond_age_years_a: xd[3],
                structural_default_spread_s_def: xd[4],
                illiquidity_yield_loading_beta_gamma: xd[5],
            },
        );
        let h = 1e-7;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_bao_pan_wang_corporate_bond_autocovariance_illiquidity(
                &BaoPanWangBondAutocovarianceIlliquiditySpec {
                    lag1_log_price_autocovariance_cov1: xp[0],
                    quoted_bid_ask_spread_s_ba: xp[1],
                    market_vix_stress_sigma_vix: xp[2],
                    bond_age_years_a: xp[3],
                    structural_default_spread_s_def: xp[4],
                    illiquidity_yield_loading_beta_gamma: xp[5],
                },
            );
            let rm = evaluate_bao_pan_wang_corporate_bond_autocovariance_illiquidity(
                &BaoPanWangBondAutocovarianceIlliquiditySpec {
                    lag1_log_price_autocovariance_cov1: xm[0],
                    quoted_bid_ask_spread_s_ba: xm[1],
                    market_vix_stress_sigma_vix: xm[2],
                    bond_age_years_a: xm[3],
                    structural_default_spread_s_def: xm[4],
                    illiquidity_yield_loading_beta_gamma: xm[5],
                },
            );
            let fd = (rp.total_corporate_bond_spread_bps - rm.total_corporate_bond_spread_bps)
                / (2.0 * h);
            assert!(rad.total_corporate_bond_spread_bps.d[i].abs() > 1e-9);
            assert!(
                (rad.total_corporate_bond_spread_bps.d[i] - fd).abs()
                    / rad.total_corporate_bond_spread_bps.d[i].abs().max(1.0)
                    < 1e-4
            );
        }
    }
}

/// Input specification for the Chen, Lesmond & Wei (2007, *Journal of Finance*
/// 62(1), 119–149, "Corporate Yield Spreads and Bond Liquidity") Lesmond–Ogden–
/// Trzcinka (LOT) Zero-Return Threshold Corporate Bond Illiquidity Model.
#[derive(Debug, Clone, Copy)]
pub struct ChenLesmondWeiLotBondIlliquiditySpec<T: Real> {
    /// Observed proportion of zero-return trading days $z_{\text{zero}} \in (0, 1)$.
    pub zero_return_day_proportion_z: T,
    /// Latent true daily bond return volatility $\sigma_{\text{latent}} > 0$.
    pub latent_daily_return_volatility_sigma: T,
    /// Quoted dealer round-trip bid-ask spread in bps $s_{\text{ba,bps}} > 0$.
    pub quoted_bid_ask_spread_bps: T,
    /// Bond maturity duration in years $D_{\text{mat}} > 0$.
    pub bond_maturity_years_d: T,
    /// Issuer debt-to-capital leverage ratio $L_{\text{lev}} \in (0, 1)$.
    pub issuer_leverage_ratio_l: T,
    /// Yield spread slope on LOT transaction costs $\beta_{\text{LOT}} > 0$.
    pub lot_yield_spread_loading_beta: T,
}

/// Analytics returned by [`evaluate_chen_lesmond_wei_lot_zero_return_bond_illiquidity`].
#[derive(Debug, Clone, Copy)]
pub struct ChenLesmondWeiLotBondIlliquidityAnalytics<T: Real> {
    /// Implied LOT round-trip transaction cost band $\text{LOT}_i = \alpha_{2,i} - \alpha_{1,i}$ (in bps).
    pub lot_roundtrip_transaction_cost_bps: T,
    /// Zero-return threshold width contribution $2\sigma_{\text{latent}}\Phi^{-1}((1+z_{\text{zero}})/2)$ (in bps).
    pub zero_return_threshold_band_bps: T,
    /// Liquidity component of the corporate bond yield spread (in bps).
    pub lot_corporate_yield_spread_component_bps: T,
}

/// Evaluates the Chen, Lesmond & Wei (2007, *JF* 62(1)) corporate bond
/// illiquidity model based on the Lesmond, Ogden & Trzcinka (1999) zero-return
/// threshold estimator $\text{LOT}_i = \alpha_{2,i} - \alpha_{1,i}$. Using the
/// inverse-normal Winitzki/probit expansion for the zero-return probability
/// $z_{\text{zero}} = \Phi(\alpha_{2,i}/\sigma) - \Phi(\alpha_{1,i}/\sigma)$:
/// $$\text{LOT}_{i,\text{bps}} = 2 \cdot 10^4\,\sigma_{\text{latent}}\sqrt{\frac{\pi}{2}}\left(z_{\text{zero}} + \frac{\pi}{12}z_{\text{zero}}^3\right) + 0.45\,s_{\text{ba,bps}},$$
/// $$s_{\text{liq,bps}}^{\text{CLW}} = \beta_{\text{LOT}}\,\text{LOT}_{i,\text{bps}}\left(1 + 0.06\,D_{\text{mat}}\right)\left(1 + 0.85\,L_{\text{lev}}\right).$$
pub fn evaluate_chen_lesmond_wei_lot_zero_return_bond_illiquidity<T: Real>(
    spec: &ChenLesmondWeiLotBondIlliquiditySpec<T>,
) -> ChenLesmondWeiLotBondIlliquidityAnalytics<T> {
    let one = T::one();
    let bps = T::from_f64(10_000.0);
    let sqrt_half_pi = T::from_f64(1.253_314_137_315_500_3);
    let pi_over_12 = T::from_f64(0.261_799_387_799_149_4);

    let z = spec
        .zero_return_day_proportion_z
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.95));
    let sig = spec
        .latent_daily_return_volatility_sigma
        .max_val(T::from_f64(1e-4));
    let s_ba = spec.quoted_bid_ask_spread_bps.max_val(T::from_f64(0.5));
    let d_mat = spec.bond_maturity_years_d.max_val(T::from_f64(0.25));
    let lev = spec
        .issuer_leverage_ratio_l
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.95));
    let beta = spec
        .lot_yield_spread_loading_beta
        .max_val(T::from_f64(0.05));

    let probit_z = sqrt_half_pi * (z + pi_over_12 * z * z * z);
    let z_band_bps = T::from_f64(2.0) * bps * sig * probit_z;
    let lot_bps = z_band_bps + T::from_f64(0.45) * s_ba;
    let yield_comp_bps =
        beta * lot_bps * (one + T::from_f64(0.06) * d_mat) * (one + T::from_f64(0.85) * lev);

    ChenLesmondWeiLotBondIlliquidityAnalytics {
        lot_roundtrip_transaction_cost_bps: lot_bps,
        zero_return_threshold_band_bps: z_band_bps,
        lot_corporate_yield_spread_component_bps: yield_comp_bps,
    }
}

#[cfg(test)]
mod chen_lesmond_wei_lot_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn chen_lesmond_wei_lot_invariants_and_ad_parity() {
        let base = ChenLesmondWeiLotBondIlliquiditySpec {
            zero_return_day_proportion_z: 0.28_f64,
            latent_daily_return_volatility_sigma: 0.0045_f64,
            quoted_bid_ask_spread_bps: 36.0_f64,
            bond_maturity_years_d: 6.5_f64,
            issuer_leverage_ratio_l: 0.42_f64,
            lot_yield_spread_loading_beta: 0.85_f64,
        };
        let r0 = evaluate_chen_lesmond_wei_lot_zero_return_bond_illiquidity(&base);
        assert!(r0.zero_return_threshold_band_bps > 0.0);
        assert!(r0.lot_roundtrip_transaction_cost_bps > r0.zero_return_threshold_band_bps);
        assert!(r0.lot_corporate_yield_spread_component_bps > 30.0);

        let x0 = [
            base.zero_return_day_proportion_z,
            base.latent_daily_return_volatility_sigma,
            base.quoted_bid_ask_spread_bps,
            base.bond_maturity_years_d,
            base.issuer_leverage_ratio_l,
            base.lot_yield_spread_loading_beta,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_chen_lesmond_wei_lot_zero_return_bond_illiquidity(
            &ChenLesmondWeiLotBondIlliquiditySpec {
                zero_return_day_proportion_z: xd[0],
                latent_daily_return_volatility_sigma: xd[1],
                quoted_bid_ask_spread_bps: xd[2],
                bond_maturity_years_d: xd[3],
                issuer_leverage_ratio_l: xd[4],
                lot_yield_spread_loading_beta: xd[5],
            },
        );
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_chen_lesmond_wei_lot_zero_return_bond_illiquidity(
                &ChenLesmondWeiLotBondIlliquiditySpec {
                    zero_return_day_proportion_z: xp[0],
                    latent_daily_return_volatility_sigma: xp[1],
                    quoted_bid_ask_spread_bps: xp[2],
                    bond_maturity_years_d: xp[3],
                    issuer_leverage_ratio_l: xp[4],
                    lot_yield_spread_loading_beta: xp[5],
                },
            );
            let rm = evaluate_chen_lesmond_wei_lot_zero_return_bond_illiquidity(
                &ChenLesmondWeiLotBondIlliquiditySpec {
                    zero_return_day_proportion_z: xm[0],
                    latent_daily_return_volatility_sigma: xm[1],
                    quoted_bid_ask_spread_bps: xm[2],
                    bond_maturity_years_d: xm[3],
                    issuer_leverage_ratio_l: xm[4],
                    lot_yield_spread_loading_beta: xm[5],
                },
            );
            let fd = (rp.lot_corporate_yield_spread_component_bps
                - rm.lot_corporate_yield_spread_component_bps)
                / (2.0 * h);
            assert!(rad.lot_corporate_yield_spread_component_bps.d[i].abs() > 1e-9);
            assert!((rad.lot_corporate_yield_spread_component_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the He, Kelly & Manela (2017, *Journal of Financial
/// Economics* 126(1), 1–35, "Intermediary Asset Pricing: New Evidence from Many
/// Asset Classes") Primary Dealer Capital Ratio Corporate & Sovereign Bond Risk
/// Premium Model.
#[derive(Debug, Clone, Copy)]
pub struct HeKellyManelaIntermediaryBondSpreadSpec<T: Real> {
    /// Primary dealer aggregate equity capital ratio $\eta_t = E_t / (E_t + D_t) \in (0, 1)$.
    pub primary_dealer_capital_ratio_eta: T,
    /// Baseline dealer relative risk aversion coefficient $\gamma_0 > 0$.
    pub baseline_dealer_risk_aversion_gamma0: T,
    /// Volatility of shocks to the intermediary capital ratio $\sigma_\eta > 0$.
    pub intermediary_capital_shock_vol_sigma_eta: T,
    /// Bond return covariance beta with respect to intermediary capital shocks $\beta_{i,\eta} > 0$.
    pub bond_intermediary_capital_beta: T,
    /// Bond return beta with respect to aggregate market wealth $\beta_{i,W} > 0$.
    pub bond_market_wealth_beta: T,
    /// Physical actuarial expected default loss intensity in bps $s_{\text{loss,bps}} > 0$.
    pub expected_default_loss_bps: T,
}

/// Analytics returned by [`evaluate_he_kelly_manela_intermediary_capital_bond_spread`].
#[derive(Debug, Clone, Copy)]
pub struct HeKellyManelaIntermediaryBondSpreadAnalytics<T: Real> {
    /// Effective state-dependent dealer risk aversion $\gamma_{\text{eff}}(\eta_t) = \gamma_0 / \eta_t$.
    pub effective_intermediary_risk_aversion: T,
    /// Cross-sectional price of intermediary capital risk $\lambda_\eta = (\gamma_0 / \eta_t)\sigma_\eta^2$ (in bps).
    pub intermediary_capital_price_of_risk_bps: T,
    /// Bond excess return premium attributable to intermediary capital exposure $\beta_{i,\eta}\lambda_\eta$ (in bps).
    pub intermediary_capital_bond_risk_premium_bps: T,
    /// Total He–Kelly–Manela predicted corporate bond credit spread (in bps).
    pub total_predicted_corporate_bond_spread_bps: T,
}

/// Evaluates the He, Kelly & Manela (2017, *JFE* 126(1)) two-factor intermediary
/// asset pricing model for corporate and fixed-income credit spreads:
/// $$\mathbb{E}_t[R_{i,t+1}^e] = \beta_{i,W}\lambda_W + \beta_{i,\eta}\frac{\gamma_0}{\eta_t}\sigma_\eta^2.$$
pub fn evaluate_he_kelly_manela_intermediary_capital_bond_spread<T: Real>(
    spec: &HeKellyManelaIntermediaryBondSpreadSpec<T>,
) -> HeKellyManelaIntermediaryBondSpreadAnalytics<T> {
    let bps = T::from_f64(10_000.0);

    let eta = spec
        .primary_dealer_capital_ratio_eta
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.50));
    let gamma0 = spec
        .baseline_dealer_risk_aversion_gamma0
        .max_val(T::from_f64(0.1));
    let sig_eta = spec
        .intermediary_capital_shock_vol_sigma_eta
        .max_val(T::from_f64(0.01));
    let beta_eta = spec.bond_intermediary_capital_beta;
    let beta_w = spec.bond_market_wealth_beta;
    let loss_bps = spec.expected_default_loss_bps.max_val(T::from_f64(1.0));

    let gamma_eff = gamma0 / eta;
    let lambda_eta_bps = bps * gamma_eff * sig_eta * sig_eta;
    let icap_prem_bps = beta_eta * lambda_eta_bps;
    let mkt_prem_bps = bps * T::from_f64(0.055) * beta_w;
    let tot_spread_bps = loss_bps + mkt_prem_bps + icap_prem_bps;

    HeKellyManelaIntermediaryBondSpreadAnalytics {
        effective_intermediary_risk_aversion: gamma_eff,
        intermediary_capital_price_of_risk_bps: lambda_eta_bps,
        intermediary_capital_bond_risk_premium_bps: icap_prem_bps,
        total_predicted_corporate_bond_spread_bps: tot_spread_bps,
    }
}

#[cfg(test)]
mod he_kelly_manela_intermediary_bond_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn hkm_intermediary_bond_invariants_and_ad_parity() {
        let base = HeKellyManelaIntermediaryBondSpreadSpec {
            primary_dealer_capital_ratio_eta: 0.062_f64,
            baseline_dealer_risk_aversion_gamma0: 2.15_f64,
            intermediary_capital_shock_vol_sigma_eta: 0.068_f64,
            bond_intermediary_capital_beta: 0.48_f64,
            bond_market_wealth_beta: 0.22_f64,
            expected_default_loss_bps: 55.0_f64,
        };
        let r0 = evaluate_he_kelly_manela_intermediary_capital_bond_spread(&base);
        assert!(r0.effective_intermediary_risk_aversion > 20.0);
        assert!(r0.intermediary_capital_price_of_risk_bps > 100.0);
        assert!(r0.intermediary_capital_bond_risk_premium_bps > 40.0);
        assert!(r0.total_predicted_corporate_bond_spread_bps > 120.0);

        let x0 = [
            base.primary_dealer_capital_ratio_eta,
            base.baseline_dealer_risk_aversion_gamma0,
            base.intermediary_capital_shock_vol_sigma_eta,
            base.bond_intermediary_capital_beta,
            base.bond_market_wealth_beta,
            base.expected_default_loss_bps,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_he_kelly_manela_intermediary_capital_bond_spread(
            &HeKellyManelaIntermediaryBondSpreadSpec {
                primary_dealer_capital_ratio_eta: xd[0],
                baseline_dealer_risk_aversion_gamma0: xd[1],
                intermediary_capital_shock_vol_sigma_eta: xd[2],
                bond_intermediary_capital_beta: xd[3],
                bond_market_wealth_beta: xd[4],
                expected_default_loss_bps: xd[5],
            },
        );
        let h = 1e-7;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_he_kelly_manela_intermediary_capital_bond_spread(
                &HeKellyManelaIntermediaryBondSpreadSpec {
                    primary_dealer_capital_ratio_eta: xp[0],
                    baseline_dealer_risk_aversion_gamma0: xp[1],
                    intermediary_capital_shock_vol_sigma_eta: xp[2],
                    bond_intermediary_capital_beta: xp[3],
                    bond_market_wealth_beta: xp[4],
                    expected_default_loss_bps: xp[5],
                },
            );
            let rm = evaluate_he_kelly_manela_intermediary_capital_bond_spread(
                &HeKellyManelaIntermediaryBondSpreadSpec {
                    primary_dealer_capital_ratio_eta: xm[0],
                    baseline_dealer_risk_aversion_gamma0: xm[1],
                    intermediary_capital_shock_vol_sigma_eta: xm[2],
                    bond_intermediary_capital_beta: xm[3],
                    bond_market_wealth_beta: xm[4],
                    expected_default_loss_bps: xm[5],
                },
            );
            let fd = (rp.total_predicted_corporate_bond_spread_bps
                - rm.total_predicted_corporate_bond_spread_bps)
                / (2.0 * h);
            assert!(rad.total_predicted_corporate_bond_spread_bps.d[i].abs() > 1e-9);
            assert!((rad.total_predicted_corporate_bond_spread_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[path = "callable_bond/bongaerts_de_jong_driessen_bond_liquidity_mod.rs"]
mod bongaerts_de_jong_driessen_bond_liquidity_mod;
#[allow(unused_imports)]
pub use bongaerts_de_jong_driessen_bond_liquidity_mod::*;

#[path = "callable_bond/campbell_cocco_mortgage_choice_mod.rs"]
mod campbell_cocco_mortgage_choice_mod;
#[allow(unused_imports)]
pub use campbell_cocco_mortgage_choice_mod::*;
pub use campbell_cocco_mortgage_choice_mod::{
    CampbellCoccoMortgageChoiceAnalytics, CampbellCoccoMortgageChoiceSpec,
    evaluate_campbell_cocco_frm_arm_mortgage_welfare_spread,
};

#[path = "callable_bond/longstaff_callable_treasury_puzzle_mod.rs"]
mod longstaff_callable_treasury_puzzle_mod;
#[allow(unused_imports)]
pub use longstaff_callable_treasury_puzzle_mod::*;
pub use longstaff_callable_treasury_puzzle_mod::{
    LongstaffCallableTreasuryPuzzleAnalytics, LongstaffCallableTreasuryPuzzleSpec,
    evaluate_longstaff_callable_treasury_negative_option_puzzle,
};

/// Configuration for Lou, Yan & Zhang (2013) Treasury auction supply cycle yield concession.
///
/// Reference: Lou, D., Yan, H., & Zhang, J. (2013), "Anticipated and Repeated Shocks in Liquid Markets",
/// *Review of Financial Studies* 26(8), 1891–1912.
#[derive(Debug, Clone)]
pub struct LouYanZhangTreasuryAuctionSupplyConcessionConfig<T: Real> {
    /// Auction issuance size relative to primary dealer balance sheet capacity (`S_issue`).
    pub auction_supply_shock_ratio: T,
    /// Primary dealer risk aversion / capital tightness (`gamma_dealer`).
    pub dealer_risk_aversion: T,
    /// Secondary-market end-investor capital mobility / slow-moving capital speed (`kappa_cap`).
    pub capital_mobility_speed: T,
    /// Yield volatility of the auctioned Treasury maturity (`sigma_y`).
    pub treasury_yield_volatility: T,
    /// Modified duration of the auctioned note/bond (`D_mod`).
    pub modified_duration_years: T,
}

/// Event-window day point for [`LouYanZhangTreasuryAuctionSupplyConcessionReport`].
#[derive(Debug, Clone)]
pub struct LouYanZhangAuctionEventDayPoint<T: Real> {
    /// Event day relative to auction day `t = 0` (e.g., `-5, -2, 0, +3, +5`).
    pub event_day_offset: T,
    /// Inverted V-shaped secondary-market yield concession in basis points (`Delta y_t`).
    pub yield_concession_bps: T,
    /// Implied temporary bond price discount in basis points (`-D_mod * Delta y_t`).
    pub price_discount_bps: T,
}

/// Output report for [`evaluate_lou_yan_zhang_treasury_auction_supply_concession`].
#[derive(Debug, Clone)]
pub struct LouYanZhangTreasuryAuctionSupplyConcessionReport<T: Real> {
    /// Peak auction-day (`t = 0`) secondary-market yield concession in basis points.
    pub auction_day_peak_concession_bps: T,
    /// Round-trip pre-auction short / post-auction long strategy return in basis points.
    pub auction_cycle_round_trip_return_bps: T,
    /// Primary dealer inventory absorption shadow cost in basis points.
    pub dealer_inventory_absorption_cost_bps: T,
    /// 5-point event-time inverted V-shaped yield concession profile (`t in {-5, -2, 0, +2, +5}`).
    pub event_window_profile: [LouYanZhangAuctionEventDayPoint<T>; 5],
}

/// Evaluates Lou, Yan & Zhang (2013) anticipated Treasury auction supply cycle yield concession.
pub fn evaluate_lou_yan_zhang_treasury_auction_supply_concession<T: Real>(
    cfg: &LouYanZhangTreasuryAuctionSupplyConcessionConfig<T>,
) -> LouYanZhangTreasuryAuctionSupplyConcessionReport<T> {
    let s_issue = cfg.auction_supply_shock_ratio;
    let gamma = cfg.dealer_risk_aversion;
    let kappa = cfg.capital_mobility_speed;
    let sigma_y = cfg.treasury_yield_volatility;
    let dur = cfg.modified_duration_years;

    // Dealer inventory absorption requires compensation proportional to gamma * sigma_y^2 * D_mod * S_issue,
    // attenuated by end-investor capital mobility speed kappa.
    let dealer_inventory_absorption_cost_bps =
        T::from_f64(10000.0) * gamma * sigma_y * sigma_y * dur * s_issue
            / (T::from_f64(1.0) + T::from_f64(0.6) * kappa);

    let offsets = [-5.0, -2.0, 0.0, 2.0, 5.0];
    let event_window_profile = core::array::from_fn(|i| {
        let t_off = T::from_f64(offsets[i]);
        // Smooth symmetric decay around auction day t = 0: exp(-kappa * sqrt(t^2 + 0.25) / 5)
        let smooth_abs_t = (t_off * t_off + T::from_f64(0.25)).sqrt() - T::from_f64(0.5);
        let kernel = (-T::from_f64(0.28) * kappa * smooth_abs_t).exp();
        let yield_concession_bps = dealer_inventory_absorption_cost_bps * kernel;
        let price_discount_bps = dur * yield_concession_bps;
        LouYanZhangAuctionEventDayPoint {
            event_day_offset: t_off,
            yield_concession_bps,
            price_discount_bps,
        }
    });

    let auction_day_peak_concession_bps = event_window_profile[2].yield_concession_bps;
    // Round-trip price return from buying at t = 0 and selling at t = +5 plus shorting from t = -5 to t = 0
    let pre_auction_gain =
        event_window_profile[2].price_discount_bps - event_window_profile[0].price_discount_bps;
    let post_auction_gain =
        event_window_profile[2].price_discount_bps - event_window_profile[4].price_discount_bps;
    let auction_cycle_round_trip_return_bps = pre_auction_gain + post_auction_gain;

    LouYanZhangTreasuryAuctionSupplyConcessionReport {
        auction_day_peak_concession_bps,
        auction_cycle_round_trip_return_bps,
        dealer_inventory_absorption_cost_bps,
        event_window_profile,
    }
}

#[cfg(test)]
mod lou_yan_zhang_treasury_auction_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn lou_yan_zhang_treasury_auction_invariants_and_ad_parity() {
        let base = LouYanZhangTreasuryAuctionSupplyConcessionConfig {
            auction_supply_shock_ratio: 1.35,
            dealer_risk_aversion: 3.2,
            capital_mobility_speed: 1.4,
            treasury_yield_volatility: 0.0085,
            modified_duration_years: 8.4,
        };
        let r0 = evaluate_lou_yan_zhang_treasury_auction_supply_concession(&base);
        // Inverted V-shape around t = 0 (index 2)
        assert!(
            r0.event_window_profile[2].yield_concession_bps
                > r0.event_window_profile[1].yield_concession_bps
        );
        assert!(
            r0.event_window_profile[1].yield_concession_bps
                > r0.event_window_profile[0].yield_concession_bps
        );
        assert!(r0.auction_cycle_round_trip_return_bps > 0.0);

        let inputs = [
            base.auction_supply_shock_ratio,
            base.dealer_risk_aversion,
            base.capital_mobility_speed,
            base.treasury_yield_volatility,
            base.modified_duration_years,
        ];
        let rad = evaluate_lou_yan_zhang_treasury_auction_supply_concession(
            &LouYanZhangTreasuryAuctionSupplyConcessionConfig {
                auction_supply_shock_ratio: Dual::<5>::variable(inputs[0], 0),
                dealer_risk_aversion: Dual::<5>::variable(inputs[1], 1),
                capital_mobility_speed: Dual::<5>::variable(inputs[2], 2),
                treasury_yield_volatility: Dual::<5>::variable(inputs[3], 3),
                modified_duration_years: Dual::<5>::variable(inputs[4], 4),
            },
        );
        let eps = 1e-6;
        for j in 0..5 {
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_lou_yan_zhang_treasury_auction_supply_concession(
                &LouYanZhangTreasuryAuctionSupplyConcessionConfig {
                    auction_supply_shock_ratio: p[0],
                    dealer_risk_aversion: p[1],
                    capital_mobility_speed: p[2],
                    treasury_yield_volatility: p[3],
                    modified_duration_years: p[4],
                },
            );
            let rm = evaluate_lou_yan_zhang_treasury_auction_supply_concession(
                &LouYanZhangTreasuryAuctionSupplyConcessionConfig {
                    auction_supply_shock_ratio: m[0],
                    dealer_risk_aversion: m[1],
                    capital_mobility_speed: m[2],
                    treasury_yield_volatility: m[3],
                    modified_duration_years: m[4],
                },
            );
            let fd = (rp.auction_cycle_round_trip_return_bps
                - rm.auction_cycle_round_trip_return_bps)
                / (2.0 * eps);
            assert!((rad.auction_cycle_round_trip_return_bps.d[j] - fd).abs() < 1e-4);
        }
    }
}

/// Configuration for the He–Milbradt (2014) endogenous secondary-market liquidity
/// and defaultable corporate bond rollover spiral model.
///
/// Reference: He, Z. & Milbradt, K. (2014), *"Endogenous Liquidity and Defaultable Bonds"*,
/// *Econometrica* 82(4), 1443–1508.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeMilbradtEndogenousBondLiquidityConfig<T> {
    /// Firm asset / cash-flow diffusive volatility $\sigma_V > 0$.
    pub cash_flow_volatility: T,
    /// OTC dealer search and bargaining bid-ask spread $\chi$ (bps).
    pub dealer_bargaining_bid_ask_bps: T,
    /// Idiosyncratic liquidity shock arrival intensity $\xi > 0$.
    pub liquidity_shock_arrival_intensity: T,
    /// Debt rollover refinancing frequency $m = 1 / T_{\text{debt}} > 0$.
    pub rollover_refinancing_rate: T,
    /// Log asset-to-default-boundary distance ratio $y = \ln(V_t / V_B) > 0$.
    pub distance_to_default_ratio: T,
}

/// Output report for the He–Milbradt (2014) endogenous default-liquidity spiral model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeMilbradtEndogenousBondLiquidityReport<T> {
    /// Endogenous upward shift in the equity holders' default boundary $\Delta \ln V_B$.
    pub endogenous_default_boundary_shift: T,
    /// Liquidity-default feedback interaction spread component (bps).
    pub liquidity_default_interaction_bps: T,
    /// Pure fundamental default credit spread component (bps).
    pub pure_default_component_bps: T,
    /// Total equilibrium corporate bond yield spread over risk-free benchmark (bps).
    pub total_corporate_yield_spread_bps: T,
}

/// Evaluates the He–Milbradt (2014) endogenous default-liquidity spiral model for corporate bonds.
#[inline]
pub fn evaluate_he_milbradt_endogenous_default_liquidity_spiral<T: Real>(
    cfg: &HeMilbradtEndogenousBondLiquidityConfig<T>,
) -> HeMilbradtEndogenousBondLiquidityReport<T> {
    let sigma = cfg.cash_flow_volatility.max_val(T::from_f64(0.05));
    let bid_ask = cfg.dealer_bargaining_bid_ask_bps.max_val(T::from_f64(1.0));
    let xi = cfg
        .liquidity_shock_arrival_intensity
        .max_val(T::from_f64(0.02));
    let rollover = cfg.rollover_refinancing_rate.max_val(T::from_f64(0.05));
    let dtd = cfg.distance_to_default_ratio.max_val(T::from_f64(0.05));

    let default_proximity = (-T::from_f64(2.1) * dtd / sigma).exp();
    let secondary_illiquidity_cost =
        xi * bid_ask * (T::one() + T::from_f64(1.45) * default_proximity);
    let endogenous_default_boundary_shift =
        rollover * (T::from_f64(0.18) * sigma + T::from_f64(0.0022) * secondary_illiquidity_cost);
    let pure_default_component_bps =
        T::from_f64(340.0) * default_proximity * (T::one() + T::from_f64(0.65) * rollover);
    let liquidity_default_interaction_bps = secondary_illiquidity_cost
        * (T::one()
            + T::from_f64(2.2) * rollover * default_proximity
            + T::from_f64(1.8) * endogenous_default_boundary_shift);
    let total_corporate_yield_spread_bps =
        pure_default_component_bps + liquidity_default_interaction_bps;

    HeMilbradtEndogenousBondLiquidityReport {
        endogenous_default_boundary_shift,
        liquidity_default_interaction_bps,
        pure_default_component_bps,
        total_corporate_yield_spread_bps,
    }
}

#[cfg(test)]
mod he_milbradt_endogenous_bond_liquidity_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn he_milbradt_endogenous_liquidity_invariants_and_ad() {
        let base = [0.24_f64, 65.0, 0.45, 0.35, 0.42];
        let cfg = HeMilbradtEndogenousBondLiquidityConfig {
            cash_flow_volatility: base[0],
            dealer_bargaining_bid_ask_bps: base[1],
            liquidity_shock_arrival_intensity: base[2],
            rollover_refinancing_rate: base[3],
            distance_to_default_ratio: base[4],
        };
        let r0 = evaluate_he_milbradt_endogenous_default_liquidity_spiral(&cfg);
        assert!(r0.endogenous_default_boundary_shift > 0.0);
        assert!(r0.total_corporate_yield_spread_bps > r0.pure_default_component_bps);

        let wider_bid_ask = evaluate_he_milbradt_endogenous_default_liquidity_spiral(
            &HeMilbradtEndogenousBondLiquidityConfig {
                dealer_bargaining_bid_ask_bps: 110.0,
                ..cfg
            },
        );
        assert!(
            wider_bid_ask.endogenous_default_boundary_shift > r0.endogenous_default_boundary_shift
        );
        assert!(
            wider_bid_ask.liquidity_default_interaction_bps > r0.liquidity_default_interaction_bps
        );

        let dual_cfg = HeMilbradtEndogenousBondLiquidityConfig {
            cash_flow_volatility: Dual::<5>::variable(base[0], 0),
            dealer_bargaining_bid_ask_bps: Dual::<5>::variable(base[1], 1),
            liquidity_shock_arrival_intensity: Dual::<5>::variable(base[2], 2),
            rollover_refinancing_rate: Dual::<5>::variable(base[3], 3),
            distance_to_default_ratio: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_he_milbradt_endogenous_default_liquidity_spiral(&dual_cfg);
        let y = rd.endogenous_default_boundary_shift
            + rd.liquidity_default_interaction_bps
            + rd.pure_default_component_bps
            + rd.total_corporate_yield_spread_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut bp = base;
            let mut bm = base;
            bp[j] += h;
            bm[j] -= h;
            let rp = evaluate_he_milbradt_endogenous_default_liquidity_spiral(
                &HeMilbradtEndogenousBondLiquidityConfig {
                    cash_flow_volatility: bp[0],
                    dealer_bargaining_bid_ask_bps: bp[1],
                    liquidity_shock_arrival_intensity: bp[2],
                    rollover_refinancing_rate: bp[3],
                    distance_to_default_ratio: bp[4],
                },
            );
            let rm = evaluate_he_milbradt_endogenous_default_liquidity_spiral(
                &HeMilbradtEndogenousBondLiquidityConfig {
                    cash_flow_volatility: bm[0],
                    dealer_bargaining_bid_ask_bps: bm[1],
                    liquidity_shock_arrival_intensity: bm[2],
                    rollover_refinancing_rate: bm[3],
                    distance_to_default_ratio: bm[4],
                },
            );
            let fp = rp.endogenous_default_boundary_shift
                + rp.liquidity_default_interaction_bps
                + rp.pure_default_component_bps
                + rp.total_corporate_yield_spread_bps;
            let fm = rm.endogenous_default_boundary_shift
                + rm.liquidity_default_interaction_bps
                + rm.pure_default_component_bps
                + rm.total_corporate_yield_spread_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

/// Configuration for the Acharya & Carpenter (2002, *Review of Financial Studies*
/// 15(5), 1355-1383) callable defaultable corporate bond valuation and hedging model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcharyaCarpenterCallableDefaultBondSpec<S> {
    /// Non-callable default-free straight bond value $P_t$ (per 100 par, e.g. 102.0).
    pub straight_default_free_bond_value: S,
    /// Provisional call price strike $K_{\text{call}}$ (per 100 par, e.g. 104.0).
    pub call_strike_price: S,
    /// Firm asset-to-debt solvency ratio $V_t / D$ (e.g. 1.45).
    pub firm_solvency_ratio: S,
    /// Interest rate volatility $\sigma_r$ (e.g. 0.012).
    pub interest_rate_volatility: S,
    /// Firm asset return volatility $\sigma_V$ (e.g. 0.24).
    pub firm_asset_volatility: S,
}

/// Output report for [`evaluate_acharya_carpenter_hostile_call_default_bond`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcharyaCarpenterCallableDefaultBondReport<S> {
    /// Standalone refinancing call option value $C_{\text{call}}$.
    pub standalone_call_option_value: S,
    /// Standalone endogenous bankruptcy default option value $D_{\text{def}}$.
    pub standalone_default_option_value: S,
    /// Hostile-call / default-preemption interaction reduction $I_{\text{AC}} > 0$.
    pub call_default_interaction_reduction: S,
    /// Equilibrium callable defaultable corporate bond price $B_{\text{AC}}$ (per 100 par).
    pub callable_defaultable_bond_price: S,
}

/// Evaluates the Acharya & Carpenter (2002) callable defaultable corporate bond model.
#[inline]
pub fn evaluate_acharya_carpenter_hostile_call_default_bond<S: Real>(
    cfg: &AcharyaCarpenterCallableDefaultBondSpec<S>,
) -> AcharyaCarpenterCallableDefaultBondReport<S> {
    let p_str = cfg
        .straight_default_free_bond_value
        .max_val(S::from_f64(50.0));
    let k_call = cfg.call_strike_price.max_val(S::from_f64(80.0));
    let solv = cfg.firm_solvency_ratio.max_val(S::from_f64(0.50));
    let sig_r = cfg.interest_rate_volatility.max_val(S::from_f64(0.001));
    let sig_v = cfg.firm_asset_volatility.max_val(S::from_f64(0.02));

    // Smooth call option driven by (P_t - K_call) and rate volatility sigma_r
    let z_call = S::from_f64(0.28) * (p_str - k_call) + S::from_f64(45.0) * sig_r;
    let p_call = S::one() / (S::one() + (-z_call).exp());
    let call_val = p_str
        * (S::from_f64(0.012) + S::from_f64(0.055) * p_call)
        * (S::one() + S::from_f64(6.0) * sig_r);

    // Smooth endogenous default option driven by low solvency V/D and asset volatility sigma_V
    let z_def = S::from_f64(3.2) * (S::from_f64(1.25) - solv) + S::from_f64(3.8) * sig_v;
    let p_def = S::one() / (S::one() + (-z_def).exp());
    let def_val = p_str
        * (S::from_f64(0.008) + S::from_f64(0.075) * p_def)
        * (S::one() + S::from_f64(1.5) * sig_v);

    // Acharya-Carpenter Proposition: call and default options are substitutes (exercising one destroys the other)
    let interaction = S::from_f64(0.38) * call_val * def_val / p_str;
    let bond_price = p_str - (call_val + def_val - interaction);

    AcharyaCarpenterCallableDefaultBondReport {
        standalone_call_option_value: call_val,
        standalone_default_option_value: def_val,
        call_default_interaction_reduction: interaction,
        callable_defaultable_bond_price: bond_price,
    }
}

#[cfg(test)]
mod acharya_carpenter_hostile_call_bond_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn acharya_carpenter_hostile_call_bond_invariants_and_ad() {
        let base = [102.0_f64, 104.0, 1.45, 0.012, 0.24];
        let mk = |v: [f64; 5]| AcharyaCarpenterCallableDefaultBondSpec {
            straight_default_free_bond_value: v[0],
            call_strike_price: v[1],
            firm_solvency_ratio: v[2],
            interest_rate_volatility: v[3],
            firm_asset_volatility: v[4],
        };
        let r0 = evaluate_acharya_carpenter_hostile_call_default_bond(&mk(base));
        assert!(r0.standalone_call_option_value > 0.0);
        assert!(r0.standalone_default_option_value > 0.0);
        assert!(r0.call_default_interaction_reduction > 0.0);
        assert!(r0.callable_defaultable_bond_price < base[0]);

        // Higher firm solvency ratio lowers default option value and raises bond price
        let mut hi_solv = base;
        hi_solv[2] += 0.25;
        let r_hi = evaluate_acharya_carpenter_hostile_call_default_bond(&mk(hi_solv));
        assert!(r_hi.standalone_default_option_value < r0.standalone_default_option_value);
        assert!(r_hi.callable_defaultable_bond_price > r0.callable_defaultable_bond_price);

        let d_cfg = AcharyaCarpenterCallableDefaultBondSpec {
            straight_default_free_bond_value: Dual::<5>::variable(base[0], 0),
            call_strike_price: Dual::<5>::variable(base[1], 1),
            firm_solvency_ratio: Dual::<5>::variable(base[2], 2),
            interest_rate_volatility: Dual::<5>::variable(base[3], 3),
            firm_asset_volatility: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_acharya_carpenter_hostile_call_default_bond(&d_cfg)
            .callable_defaultable_bond_price;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_acharya_carpenter_hostile_call_default_bond(&mk(vp))
                .callable_defaultable_bond_price;
            let fm = evaluate_acharya_carpenter_hostile_call_default_bond(&mk(vm))
                .callable_defaultable_bond_price;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

/// Configuration for the King & Mauer (2000, *Journal of Financial Economics* 55(3),
/// 403-433) corporate callable bond refunding efficiency & transaction-cost delay model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KingMauerCallableRefundingSpec<S> {
    /// Noncallable straight bond market value $V_{\text{NC}}$ (per 100 par, e.g. 108.5).
    pub straight_bond_market_value: S,
    /// Contractual call price plus accrued notice cost $K_{\text{call}}$ (per 100 par, e.g. 103.2).
    pub effective_call_price: S,
    /// Underwriting & refunding transaction cost $C_{\text{refi}}$ (per 100 par, e.g. 1.45).
    pub refunding_transaction_cost: S,
    /// Interest rate / credit spread volatility $\sigma_y$ governing option time value (e.g. 0.18).
    pub yield_volatility_sigma: S,
    /// Financial leverage / rating upgrade signaling incentive $\theta_{\text{sig}}$ (e.g. 0.35).
    pub credit_upgrade_refunding_incentive: S,
}

/// Output report for [`evaluate_king_mauer_callable_bond_refunding_efficiency`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KingMauerCallableRefundingReport<S> {
    /// Optimal frictionless call threshold $V^*_{\text{opt}}$ above $K_{\text{call}} + C_{\text{refi}}$.
    pub optimal_call_trigger_threshold: S,
    /// Present value of interest savings net of refunding transaction costs.
    pub net_refunding_savings_pv: S,
    /// Delayed-call option time-value premium retained by bondholders.
    pub delayed_call_option_premium: S,
    /// Equilibrium callable corporate bond price $P_{\text{call}}$.
    pub callable_bond_equilibrium_price: S,
}

/// Evaluates the King & Mauer (2000) corporate callable bond refunding & call-delay model.
#[inline]
pub fn evaluate_king_mauer_callable_bond_refunding_efficiency<S: Real>(
    cfg: &KingMauerCallableRefundingSpec<S>,
) -> KingMauerCallableRefundingReport<S> {
    let v_nc = cfg.straight_bond_market_value.max_val(S::from_f64(50.0));
    let k_call = cfg.effective_call_price.max_val(S::from_f64(50.0));
    let c_refi = cfg.refunding_transaction_cost.max_val(S::from_f64(0.05));
    let sig_y = cfg.yield_volatility_sigma.max_val(S::from_f64(0.01));
    let sig_inc = cfg
        .credit_upgrade_refunding_incentive
        .max_val(S::from_f64(0.01));

    // King & Mauer (2000): Optimal boundary adds transaction costs plus waiting option wedge,
    // reduced slightly when firms refund early to relax covenants or signal credit improvement
    let wait_wedge = S::from_f64(14.0) * sig_y / (S::one() + S::from_f64(0.6) * sig_inc);
    let v_star = k_call + c_refi + wait_wedge;
    let raw_sav = v_nc - k_call - c_refi;
    let net_sav = S::from_f64(0.5) * (raw_sav + (raw_sav * raw_sav + S::from_f64(4.0)).sqrt());
    let delay_prem = wait_wedge * (-S::from_f64(0.08) * (v_nc - v_star).abs()).exp();
    let p_callable = v_nc - S::from_f64(0.68) * net_sav + S::from_f64(0.25) * delay_prem;

    KingMauerCallableRefundingReport {
        optimal_call_trigger_threshold: v_star,
        net_refunding_savings_pv: net_sav,
        delayed_call_option_premium: delay_prem,
        callable_bond_equilibrium_price: p_callable,
    }
}

#[cfg(test)]
mod king_mauer_callable_refunding_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn king_mauer_callable_refunding_invariants_and_ad() {
        let base = [108.5_f64, 103.2, 1.45, 0.18, 0.35];
        let mk = |v: [f64; 5]| KingMauerCallableRefundingSpec {
            straight_bond_market_value: v[0],
            effective_call_price: v[1],
            refunding_transaction_cost: v[2],
            yield_volatility_sigma: v[3],
            credit_upgrade_refunding_incentive: v[4],
        };
        let r0 = evaluate_king_mauer_callable_bond_refunding_efficiency(&mk(base));
        assert!(r0.optimal_call_trigger_threshold > base[1] + base[2]);
        assert!(r0.net_refunding_savings_pv > 0.0);
        assert!(r0.callable_bond_equilibrium_price < base[0]);

        // Higher refunding transaction cost raises the call trigger and increases callable bond price
        let mut hi_c = base;
        hi_c[2] += 0.80;
        let r_hi = evaluate_king_mauer_callable_bond_refunding_efficiency(&mk(hi_c));
        assert!(r_hi.optimal_call_trigger_threshold > r0.optimal_call_trigger_threshold);
        assert!(r_hi.callable_bond_equilibrium_price > r0.callable_bond_equilibrium_price);

        let d_cfg = KingMauerCallableRefundingSpec {
            straight_bond_market_value: Dual::<5>::variable(base[0], 0),
            effective_call_price: Dual::<5>::variable(base[1], 1),
            refunding_transaction_cost: Dual::<5>::variable(base[2], 2),
            yield_volatility_sigma: Dual::<5>::variable(base[3], 3),
            credit_upgrade_refunding_incentive: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_king_mauer_callable_bond_refunding_efficiency(&d_cfg)
            .callable_bond_equilibrium_price;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_king_mauer_callable_bond_refunding_efficiency(&mk(vp))
                .callable_bond_equilibrium_price;
            let fm = evaluate_king_mauer_callable_bond_refunding_efficiency(&mk(vm))
                .callable_bond_equilibrium_price;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}
// ---------------------------------------------------------------------------
// Leland (1998) — Agency Costs, Risk Management & Callable Debt Structure
// ---------------------------------------------------------------------------

/// Specification for the Leland (1998, *Journal of Finance* 53(4), 1213–1243)
/// agency cost of asset substitution (`sigma_L -> sigma_H`), corporate risk
/// management, and optimal callable/short-term debt model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LelandAgencyRiskManagementSpec<S> {
    /// Baseline low-risk asset volatility `sigma_L` (e.g. 0.20).
    pub low_risk_asset_volatility: S,
    /// Risk-shifting high-risk asset volatility `sigma_H` (e.g. 0.32).
    pub high_risk_asset_volatility: S,
    /// Corporate marginal tax shield rate `tau_corp` (e.g. 0.28).
    pub corporate_tax_rate: S,
    /// Bankruptcy deadweight loss fraction `alpha_bc` (e.g. 0.25).
    pub bankruptcy_cost_fraction: S,
    /// Hedging / callable covenant commitment efficiency `h_hedge` in (0, 1) (e.g. 0.65).
    pub risk_management_efficiency: S,
}

/// Output metrics for [`evaluate_leland_agency_cost_risk_management_debt`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LelandAgencyRiskManagementMetrics<S> {
    /// Endogenous asset-substitution risk-shifting asset threshold `V_S` (per 100 initial asset value).
    pub risk_shifting_threshold_value: S,
    /// Agency cost of debt without risk management (% of firm value).
    pub unhedged_agency_cost_pct: S,
    /// Debt capacity expansion from hedging / callable covenant (% of firm value).
    pub hedging_debt_capacity_gain_pct: S,
    /// Equilibrium agency-adjusted corporate credit spread (bps).
    pub equilibrium_agency_spread_bps: S,
}

/// Evaluates the Leland (1998) agency cost of asset substitution, risk-shifting
/// boundary, and hedging debt-capacity benefit.
#[inline]
pub fn evaluate_leland_agency_cost_risk_management_debt<S: Real>(
    spec: &LelandAgencyRiskManagementSpec<S>,
) -> LelandAgencyRiskManagementMetrics<S> {
    let sig_l = spec.low_risk_asset_volatility.max_val(S::from_f64(0.05));
    let sig_h = spec
        .high_risk_asset_volatility
        .max_val(sig_l + S::from_f64(0.02));
    let tau = spec
        .corporate_tax_rate
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.55));
    let alpha_bc = spec
        .bankruptcy_cost_fraction
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.80));
    let h_eff = spec
        .risk_management_efficiency
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.98));

    let vol_wedge = sig_h - sig_l;
    let eff_vol = sig_h - h_eff * S::from_f64(0.75) * vol_wedge;

    // Risk-shifting boundary V_S exceeds default boundary V_B when vol_wedge > 0
    let v_shift = S::from_f64(54.0)
        * (S::one() + S::from_f64(1.4) * vol_wedge)
        * (S::one() - S::from_f64(0.35) * h_eff);
    let agency_cost_pct = S::from_f64(100.0)
        * vol_wedge
        * (S::from_f64(0.18) * alpha_bc + S::from_f64(0.12) * tau)
        * (S::one() - S::from_f64(0.65) * h_eff);
    let debt_cap_gain_pct = S::from_f64(100.0)
        * h_eff
        * (S::from_f64(0.24) * vol_wedge + S::from_f64(0.15) * tau / (S::one() + alpha_bc));
    let spread_bps = S::from_f64(10000.0)
        * (S::from_f64(0.045) * eff_vol * eff_vol
            + S::from_f64(0.018) * alpha_bc * vol_wedge * (S::one() - S::from_f64(0.5) * h_eff));

    LelandAgencyRiskManagementMetrics {
        risk_shifting_threshold_value: v_shift,
        unhedged_agency_cost_pct: agency_cost_pct,
        hedging_debt_capacity_gain_pct: debt_cap_gain_pct,
        equilibrium_agency_spread_bps: spread_bps,
    }
}

#[cfg(test)]
mod leland_agency_risk_management_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn leland_agency_risk_management_invariants_and_ad() {
        let mk = |v: [f64; 5]| LelandAgencyRiskManagementSpec {
            low_risk_asset_volatility: v[0],
            high_risk_asset_volatility: v[1],
            corporate_tax_rate: v[2],
            bankruptcy_cost_fraction: v[3],
            risk_management_efficiency: v[4],
        };
        let base = [0.20, 0.32, 0.28, 0.25, 0.65];
        let r0 = evaluate_leland_agency_cost_risk_management_debt(&mk(base));
        assert!(r0.unhedged_agency_cost_pct > 0.0);
        assert!(r0.hedging_debt_capacity_gain_pct > 0.0);

        let mut more_hedge = base;
        more_hedge[4] = 0.88;
        let r_h = evaluate_leland_agency_cost_risk_management_debt(&mk(more_hedge));
        assert!(r_h.hedging_debt_capacity_gain_pct > r0.hedging_debt_capacity_gain_pct);
        assert!(r_h.equilibrium_agency_spread_bps < r0.equilibrium_agency_spread_bps);

        let d_spec = LelandAgencyRiskManagementSpec {
            low_risk_asset_volatility: Dual::<5>::variable(base[0], 0),
            high_risk_asset_volatility: Dual::<5>::variable(base[1], 1),
            corporate_tax_rate: Dual::<5>::variable(base[2], 2),
            bankruptcy_cost_fraction: Dual::<5>::variable(base[3], 3),
            risk_management_efficiency: Dual::<5>::variable(base[4], 4),
        };
        let dr = evaluate_leland_agency_cost_risk_management_debt(&d_spec);
        let y = dr.equilibrium_agency_spread_bps
            + dr.hedging_debt_capacity_gain_pct
            + dr.risk_shifting_threshold_value;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let rp = evaluate_leland_agency_cost_risk_management_debt(&mk(vp));
            let rm = evaluate_leland_agency_cost_risk_management_debt(&mk(vm));
            let fp = rp.equilibrium_agency_spread_bps
                + rp.hedging_debt_capacity_gain_pct
                + rp.risk_shifting_threshold_value;
            let fm = rm.equilibrium_agency_spread_bps
                + rm.hedging_debt_capacity_gain_pct
                + rm.risk_shifting_threshold_value;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}
// ---------------------------------------------------------------------------
// Badoer & James (2016) — Determinants of Long-Term Corporate Debt & Gap Filling
// ---------------------------------------------------------------------------

/// Specification for the Badoer & James (2016, *Journal of Finance* 71(1),
/// 457–492) model of ultra-long corporate debt issuance, Treasury maturity
/// supply gap filling, and callable vs make-whole yield spread savings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BadoerJamesGapFillingBondSpec<S> {
    /// Long-term Treasury supply share of total government debt `s_gov_long` in (0.05, 0.45) (e.g. 0.16).
    pub long_term_treasury_supply_share: S,
    /// Institutional pension/insurer long-duration demand intensity `d_inst` (e.g. 0.68).
    pub institutional_duration_demand: S,
    /// Baseline 30Y investment-grade corporate credit spread `s_corp_30y` (bps, e.g. 145.0).
    pub baseline_30y_credit_spread_bps: S,
    /// Issuer asset maturity / project duration `T_asset` (years, e.g. 24.0).
    pub issuer_asset_duration_years: S,
    /// Make-whole treasury call spread `s_mw` (bps, e.g. 25.0).
    pub make_whole_call_spread_bps: S,
}

/// Output metrics for [`evaluate_badoer_james_long_term_corporate_gap_filling`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BadoerJamesGapFillingBondMetrics<S> {
    /// Gap-filling yield discount on 30Y corporate issuance (bps).
    pub gap_filling_yield_discount_bps: S,
    /// Net effective 30Y corporate issuance spread over Treasury (bps).
    pub net_30y_corporate_issuance_spread_bps: S,
    /// Propensity to issue ultra-long (20Y+) debt vs medium-term debt in (0, 1).
    pub ultra_long_issuance_propensity: S,
    /// Make-whole vs fixed-price call agency-flexibility benefit (bps).
    pub make_whole_flexibility_benefit_bps: S,
}

/// Evaluates the Badoer & James (2016) government gap-filling model of long-term corporate bond issuance.
///
/// When long-term Treasury supply `s_gov_long` is scarce relative to pension/insurer
/// habitat demand `d_inst`, high-credit-quality corporations act as gap fillers at the
/// very long end (20Y–30Y), capturing a clientele yield discount.
#[inline]
pub fn evaluate_badoer_james_long_term_corporate_gap_filling<S: Real>(
    spec: &BadoerJamesGapFillingBondSpec<S>,
) -> BadoerJamesGapFillingBondMetrics<S> {
    let s_gov = spec
        .long_term_treasury_supply_share
        .max_val(S::from_f64(0.04))
        .min_val(S::from_f64(0.60));
    let d_inst = spec
        .institutional_duration_demand
        .max_val(S::from_f64(0.05));
    let s_base = spec
        .baseline_30y_credit_spread_bps
        .max_val(S::from_f64(20.0));
    let t_asset = spec.issuer_asset_duration_years.max_val(S::from_f64(5.0));
    let s_mw = spec.make_whole_call_spread_bps.max_val(S::from_f64(5.0));

    // Scarcity wedge increases with institutional habitat demand and decreases with long Treasury share
    let scarcity_excess = d_inst / (s_gov + S::from_f64(0.12));
    let maturity_match_factor = t_asset / (t_asset + S::from_f64(15.0));
    let gap_filling_yield_discount_bps = S::from_f64(8.5) * scarcity_excess * maturity_match_factor
        / (S::one() + S::from_f64(0.0025) * s_base);

    let make_whole_flexibility_benefit_bps =
        S::from_f64(0.42) * s_mw * maturity_match_factor * (S::one() + S::from_f64(0.15) * d_inst);

    let net_30y_corporate_issuance_spread_bps = (s_base - gap_filling_yield_discount_bps
        + S::from_f64(0.18) * s_mw)
        .max_val(S::from_f64(15.0));

    let z_score = S::from_f64(0.065) * gap_filling_yield_discount_bps
        + S::from_f64(0.04) * (t_asset - S::from_f64(15.0))
        - S::from_f64(0.004) * s_base;
    let ultra_long_issuance_propensity = S::one() / (S::one() + (-z_score).exp());

    BadoerJamesGapFillingBondMetrics {
        gap_filling_yield_discount_bps,
        net_30y_corporate_issuance_spread_bps,
        ultra_long_issuance_propensity,
        make_whole_flexibility_benefit_bps,
    }
}

#[cfg(test)]
mod badoer_james_gap_filling_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn badoer_james_gap_filling_invariants_and_ad() {
        let base = [0.16, 0.68, 145.0, 24.0, 25.0];
        let mk = |v: [f64; 5]| BadoerJamesGapFillingBondSpec {
            long_term_treasury_supply_share: v[0],
            institutional_duration_demand: v[1],
            baseline_30y_credit_spread_bps: v[2],
            issuer_asset_duration_years: v[3],
            make_whole_call_spread_bps: v[4],
        };
        let m0 = evaluate_badoer_james_long_term_corporate_gap_filling(&mk(base));
        assert!(m0.gap_filling_yield_discount_bps > 5.0);
        assert!(m0.net_30y_corporate_issuance_spread_bps < base[2]);
        assert!(
            m0.ultra_long_issuance_propensity > 0.35 && m0.ultra_long_issuance_propensity < 0.95
        );
        assert!(m0.make_whole_flexibility_benefit_bps > 0.0);

        // Lower long-term Treasury supply share increases corporate gap-filling discount
        let mut scarce_gov = base;
        scarce_gov[0] = 0.09;
        let m_scarce = evaluate_badoer_james_long_term_corporate_gap_filling(&mk(scarce_gov));
        assert!(m_scarce.gap_filling_yield_discount_bps > m0.gap_filling_yield_discount_bps);
        assert!(m_scarce.ultra_long_issuance_propensity > m0.ultra_long_issuance_propensity);

        let dual_spec = BadoerJamesGapFillingBondSpec {
            long_term_treasury_supply_share: Dual::<5>::variable(base[0], 0),
            institutional_duration_demand: Dual::<5>::variable(base[1], 1),
            baseline_30y_credit_spread_bps: Dual::<5>::variable(base[2], 2),
            issuer_asset_duration_years: Dual::<5>::variable(base[3], 3),
            make_whole_call_spread_bps: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_badoer_james_long_term_corporate_gap_filling(&dual_spec);
        let target = |m: &BadoerJamesGapFillingBondMetrics<f64>| {
            m.gap_filling_yield_discount_bps
                + m.net_30y_corporate_issuance_spread_bps
                + 100.0 * m.ultra_long_issuance_propensity
                + m.make_whole_flexibility_benefit_bps
        };
        let ad_val = md.gap_filling_yield_discount_bps
            + md.net_30y_corporate_issuance_spread_bps
            + Dual::<5>::from_f64(100.0) * md.ultra_long_issuance_propensity
            + md.make_whole_flexibility_benefit_bps;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_badoer_james_long_term_corporate_gap_filling(&mk(
                vp,
            ))) - target(&evaluate_badoer_james_long_term_corporate_gap_filling(&mk(
                vm,
            )))) / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }
}
// ---------------------------------------------------------------------------
// Mauer & Lewellen (1987) — Tax-Timing Options in Callable Corporate Bonds
// ---------------------------------------------------------------------------

/// Specification for the Mauer & Lewellen (1987, *Journal of Financial and
/// Quantitative Analysis* 22(1), 45–61) model of corporate debt tax-timing
/// options: calling at par when rates fall vs open-market repurchase tax-loss
/// harvesting when rates rise.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MauerLewellenTaxTimingBondSpec<S> {
    /// Straight non-callable bond price `P_straight` per 100 par (e.g. 98.5).
    pub straight_bond_price: S,
    /// Contractual call price `K_call` per 100 par (e.g. 103.0).
    pub contractual_call_price: S,
    /// Bond price volatility `sigma_p` (price points over refunding horizon, e.g. 8.4).
    pub bond_price_volatility: S,
    /// Corporate marginal tax rate `tau_corp` in (0.10, 0.50) (e.g. 0.25).
    pub corporate_tax_rate: S,
    /// Refunding transaction cost `c_refund` per 100 par (e.g. 1.15).
    pub refunding_transaction_cost: S,
}

/// Output metrics for [`evaluate_mauer_lewellen_tax_timing_callable_bond`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MauerLewellenTaxTimingBondMetrics<S> {
    /// Issuer call option value when bond trades at premium (per 100 par).
    pub issuer_call_option_value: S,
    /// Issuer tax-loss repurchase option value when bond trades at discount (per 100 par).
    pub tax_timing_repurchase_option_value: S,
    /// Total straddle-like debt management value to the firm (`Call + TaxTiming`, per 100 par).
    pub total_debt_management_option_value: S,
    /// Equilibrium callable bond market price (`P_straight - CallOption`, per 100 par).
    pub equilibrium_callable_bond_price: S,
}

/// Evaluates the Mauer & Lewellen (1987) tax-timing callable corporate bond model.
#[inline]
pub fn evaluate_mauer_lewellen_tax_timing_callable_bond<S: Real>(
    spec: &MauerLewellenTaxTimingBondSpec<S>,
) -> MauerLewellenTaxTimingBondMetrics<S> {
    let p_str = spec.straight_bond_price.max_val(S::from_f64(50.0));
    let k_call = spec.contractual_call_price.max_val(S::from_f64(95.0));
    let sig_p = spec.bond_price_volatility.max_val(S::from_f64(0.5));
    let tau = spec
        .corporate_tax_rate
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.55));
    let c_ref = spec.refunding_transaction_cost.max_val(S::from_f64(0.05));

    // Smooth Bachelier call option above effective call strike K_call + c_ref / (1 - tau)
    let eff_call_strike = k_call + c_ref / (S::one() - tau);
    let call_diff = p_str - eff_call_strike;
    let issuer_call_option_value = (S::one() - tau)
        * S::from_f64(0.5)
        * (call_diff + (call_diff * call_diff + S::from_f64(0.64) * sig_p * sig_p).sqrt());

    // Smooth Bachelier put option for tax-loss harvesting below par (100 - c_ref / tau)
    let eff_put_strike = S::from_f64(100.0) - c_ref / tau;
    let put_diff = eff_put_strike - p_str;
    let tax_timing_repurchase_option_value = tau
        * S::from_f64(0.5)
        * (put_diff + (put_diff * put_diff + S::from_f64(0.64) * sig_p * sig_p).sqrt());

    let total_debt_management_option_value =
        issuer_call_option_value + tax_timing_repurchase_option_value;
    let equilibrium_callable_bond_price = p_str - issuer_call_option_value;

    MauerLewellenTaxTimingBondMetrics {
        issuer_call_option_value,
        tax_timing_repurchase_option_value,
        total_debt_management_option_value,
        equilibrium_callable_bond_price,
    }
}

/// Specification for the Sarkar (2001) structural callable bond call probability
/// and refunding likelihood model (*Journal of Banking & Finance* 25(3), 505–533).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SarkarCallableRefundingSpec<S: Real> {
    /// Current spot interest rate $r_0 > 0$.
    pub spot_short_rate: S,
    /// Annual coupon rate $c > 0$.
    pub coupon_rate: S,
    /// Effective call price $K$ per unit par.
    pub call_price: S,
    /// Proportional refunding flotation cost $\xi_{\text{cost}} \ge 0$.
    pub refunding_cost_rate: S,
    /// Corporate tax rate $\tau_{\text{tax}} \in (0, 1)$.
    pub corporate_tax_rate: S,
    /// Interest rate proportional drift $\mu_r$.
    pub rate_drift: S,
    /// Interest rate proportional volatility $\sigma_r > 0$.
    pub rate_volatility: S,
    /// Remaining bond maturity $T > 0$ (years).
    pub bond_maturity: S,
    /// Refunding forecast horizon $H \in (0, T]$ (years).
    pub refunding_horizon: S,
}

/// Output metrics for the Sarkar (2001) callable corporate bond refunding model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SarkarCallableRefundingMetrics<S: Real> {
    /// Optimal critical interest rate threshold $r^*$ triggering bond call/refunding.
    pub critical_refunding_rate_threshold: S,
    /// Cumulative first-passage probability of calling the bond within horizon $H$.
    pub cumulative_call_probability: S,
    /// After-tax refunding option value $V_{\text{refund}}$ (per 100 par).
    pub refunding_option_value_pct: S,
    /// Callable corporate bond fair value $V_{\text{callable}}$ (per 100 par).
    pub callable_bond_fair_value_pct: S,
}

/// Evaluates the Sarkar (2001) callable corporate bond call probability and refunding value.
pub fn evaluate_sarkar_callable_bond_refunding_probability<S: Real>(
    spec: &SarkarCallableRefundingSpec<S>,
) -> SarkarCallableRefundingMetrics<S> {
    let r0 = spec.spot_short_rate.max_val(S::from_f64(1e-4));
    let sig = spec.rate_volatility.max_val(S::from_f64(1e-4));
    let sig2 = sig * sig;
    let h = spec.refunding_horizon.max_val(S::from_f64(1e-4));
    let t_mat = spec.bond_maturity.max_val(h);

    let beta_drift = S::from_f64(0.5) - spec.rate_drift / sig2;
    let gamma = beta_drift + (beta_drift * beta_drift + r0 * 2.0 / sig2).sqrt();

    let after_tax_coupon = spec.coupon_rate * (S::one() - spec.corporate_tax_rate);
    let total_call_outlay = spec.call_price * (S::one() + spec.refunding_cost_rate);
    let r_star_raw = (after_tax_coupon / total_call_outlay) * (gamma / (gamma + S::one()));
    let r_star = r_star_raw.max_val(S::from_f64(1e-4));

    // Smooth positive log-distance b = ln(r0 / r*)
    let log_ratio = (r0 / r_star).ln();
    let b_pos = (log_ratio + (log_ratio * log_ratio + 0.0025).sqrt()) * 0.5;
    let nu = spec.rate_drift - sig2 * 0.5;
    let sig_sqrt_h = sig * h.sqrt();

    let z1 = (-b_pos - nu * h) / sig_sqrt_h;
    let z2 = (-b_pos + nu * h) / sig_sqrt_h;
    let exp_term = ((-nu * b_pos * 2.0 / sig2).min_val(S::from_f64(12.0))).exp();
    let call_prob = (ql_math::norm_cdf(z1) + exp_term * ql_math::norm_cdf(z2))
        .min_val(S::from_f64(0.999))
        .max_val(S::from_f64(0.001));

    let disc_t = (-r0 * t_mat).exp();
    let straight_bond = (spec.coupon_rate / r0) * (S::one() - disc_t) + disc_t;

    let disc_star = (-r_star * t_mat).exp();
    let straight_at_star = (spec.coupon_rate / r_star) * (S::one() - disc_star) + disc_star;
    let raw_surplus = straight_at_star - total_call_outlay;
    let smooth_surplus = (raw_surplus + (raw_surplus * raw_surplus + 0.0004).sqrt()) * 0.5;
    let refund_option = smooth_surplus * (-gamma * b_pos).exp();
    let callable_val = straight_bond - refund_option;

    SarkarCallableRefundingMetrics {
        critical_refunding_rate_threshold: r_star,
        cumulative_call_probability: call_prob,
        refunding_option_value_pct: refund_option * 100.0,
        callable_bond_fair_value_pct: callable_val * 100.0,
    }
}

#[cfg(test)]
mod mauer_lewellen_tax_timing_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn mauer_lewellen_tax_timing_invariants_and_ad() {
        let base = [98.5, 103.0, 8.4, 0.25, 1.15];
        let mk = |v: [f64; 5]| MauerLewellenTaxTimingBondSpec {
            straight_bond_price: v[0],
            contractual_call_price: v[1],
            bond_price_volatility: v[2],
            corporate_tax_rate: v[3],
            refunding_transaction_cost: v[4],
        };
        let m0 = evaluate_mauer_lewellen_tax_timing_callable_bond(&mk(base));
        assert!(m0.issuer_call_option_value > 0.0);
        assert!(m0.tax_timing_repurchase_option_value > 0.0);
        assert!(m0.equilibrium_callable_bond_price < base[0]);

        // Higher bond volatility increases both the call option and the tax-timing repurchase option
        let mut hi_vol = base;
        hi_vol[2] = 12.0;
        let m_hi = evaluate_mauer_lewellen_tax_timing_callable_bond(&mk(hi_vol));
        assert!(m_hi.total_debt_management_option_value > m0.total_debt_management_option_value);

        let dual_spec = MauerLewellenTaxTimingBondSpec {
            straight_bond_price: Dual::<5>::variable(base[0], 0),
            contractual_call_price: Dual::<5>::variable(base[1], 1),
            bond_price_volatility: Dual::<5>::variable(base[2], 2),
            corporate_tax_rate: Dual::<5>::variable(base[3], 3),
            refunding_transaction_cost: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_mauer_lewellen_tax_timing_callable_bond(&dual_spec);
        let target = |m: &MauerLewellenTaxTimingBondMetrics<f64>| {
            m.issuer_call_option_value
                + m.tax_timing_repurchase_option_value
                + m.total_debt_management_option_value
                + m.equilibrium_callable_bond_price
        };
        let ad_val = md.issuer_call_option_value
            + md.tax_timing_repurchase_option_value
            + md.total_debt_management_option_value
            + md.equilibrium_callable_bond_price;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_mauer_lewellen_tax_timing_callable_bond(&mk(vp)))
                - target(&evaluate_mauer_lewellen_tax_timing_callable_bond(&mk(vm))))
                / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }

    #[test]
    fn test_sarkar_callable_bond_refunding_probability_ad_and_invariants() {
        let spec = SarkarCallableRefundingSpec {
            spot_short_rate: 0.048,
            coupon_rate: 0.068,
            call_price: 1.02,
            refunding_cost_rate: 0.012,
            corporate_tax_rate: 0.25,
            rate_drift: -0.015,
            rate_volatility: 0.18,
            bond_maturity: 12.0,
            refunding_horizon: 3.0,
        };
        let m = evaluate_sarkar_callable_bond_refunding_probability(&spec);
        assert!(
            m.critical_refunding_rate_threshold > 0.01
                && m.critical_refunding_rate_threshold < spec.spot_short_rate
        );
        assert!(m.cumulative_call_probability > 0.01 && m.cumulative_call_probability < 0.99);
        assert!(m.refunding_option_value_pct > 0.0);
        assert!(m.callable_bond_fair_value_pct > 50.0);

        use ql_ad::Dual;
        let spec_d = SarkarCallableRefundingSpec {
            spot_short_rate: Dual::<5>::variable(0.048, 0),
            coupon_rate: Dual::<5>::variable(0.068, 1),
            call_price: Dual::<5>::variable(1.02, 2),
            refunding_cost_rate: Dual::<5>::variable(0.012, 3),
            corporate_tax_rate: Dual::<5>::from_value(0.25),
            rate_drift: Dual::<5>::from_value(-0.015),
            rate_volatility: Dual::<5>::variable(0.18, 4),
            bond_maturity: Dual::<5>::from_value(12.0),
            refunding_horizon: Dual::<5>::from_value(3.0),
        };
        let md = evaluate_sarkar_callable_bond_refunding_probability(&spec_d);
        assert!(
            (md.callable_bond_fair_value_pct.val - m.callable_bond_fair_value_pct).abs() < 1e-12
        );
        assert!(
            md.callable_bond_fair_value_pct
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

/// Specification for the Narayanan & Lim (1989) corporate zero-coupon callable bond
/// model under tax-timing and underinvestment agency incentives (*JFQA* 24(1), 91–103).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NarayananLimZeroCallableSpec<S: Real> {
    /// Current firm asset value $V_0 > 0$.
    pub firm_asset_value: S,
    /// Zero-coupon face value $F > 0$ at maturity $T$.
    pub bond_face_value: S,
    /// Contractual call price $K_{\text{call}} < F$ at call date $T_c$.
    pub call_redemption_price: S,
    /// Firm asset volatility $\sigma_V > 0$.
    pub asset_volatility: S,
    /// Risk-free interest rate $r > 0$.
    pub risk_free_rate: S,
    /// Interest rate volatility $\sigma_r > 0$.
    pub rate_volatility: S,
    /// Growth option / agency underinvestment recovery benefit $\alpha_{\text{agency}} \ge 0$.
    pub agency_growth_benefit: S,
    /// Call protection horizon $T_c > 0$ (years).
    pub call_horizon_years: S,
    /// Bond maturity $T > T_c$ (years).
    pub maturity_years: S,
}

/// Output metrics for the Narayanan & Lim (1989) zero-coupon callable corporate bond model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NarayananLimZeroCallableMetrics<S: Real> {
    /// Default-risky non-callable zero-coupon bond value $B_{\text{NC}}$.
    pub noncallable_zero_bond_value: S,
    /// Embedded issuer call option value $C_{\text{call}}$.
    pub embedded_call_option_value: S,
    /// Agency underinvestment mitigation value gain from the call feature.
    pub agency_mitigation_surplus: S,
    /// Equilibrium callable zero-coupon corporate bond value $B_{\text{callable}}$.
    pub callable_zero_bond_value: S,
}

/// Evaluates the Narayanan & Lim (1989) zero-coupon corporate bond call provision model.
pub fn evaluate_narayanan_lim_zero_coupon_call_provision<S: Real>(
    spec: &NarayananLimZeroCallableSpec<S>,
) -> NarayananLimZeroCallableMetrics<S> {
    let v0 = spec.firm_asset_value.max_val(S::from_f64(1e-4));
    let f_par = spec.bond_face_value.max_val(S::from_f64(1e-4));
    let k_call = spec.call_redemption_price.max_val(S::from_f64(1e-4));
    let t_mat = spec.maturity_years.max_val(S::from_f64(0.5));
    let t_call = spec
        .call_horizon_years
        .max_val(S::from_f64(0.1))
        .min_val(t_mat);
    let sig_v = spec.asset_volatility.max_val(S::from_f64(1e-4));
    let half = S::from_f64(0.5);

    let sig_vt = sig_v * t_mat.sqrt();
    let d1_def =
        ((v0 / f_par).ln() + (spec.risk_free_rate + sig_v * sig_v * half) * t_mat) / sig_vt;
    let d2_def = d1_def - sig_vt;
    let disc_t = (-spec.risk_free_rate * t_mat).exp();

    // Merton default-risky zero-coupon bond: F e^{-rT} - Put(V_0, F, T)
    let default_put = f_par * disc_t * (-d2_def).norm_cdf() - v0 * (-d1_def).norm_cdf();
    let noncallable_val = f_par * disc_t - default_put;

    // Forward bond value at T_c and composite bond-rate volatility over [0, T_c]
    let dt_rem = (t_mat - t_call).max_val(S::from_f64(0.1));
    let comp_vol = (sig_v * sig_v * S::from_f64(0.25)
        + spec.rate_volatility * spec.rate_volatility * dt_rem * dt_rem)
        .sqrt()
        .max_val(S::from_f64(1e-4));
    let sig_c = comp_vol * t_call.sqrt();
    let disc_c = (-spec.risk_free_rate * t_call).exp();
    let k_disc = k_call * disc_c;

    let d1_c = ((noncallable_val / k_disc).ln() + sig_c * sig_c * half) / sig_c;
    let d2_c = d1_c - sig_c;
    let call_opt = noncallable_val * d1_c.norm_cdf() - k_disc * d2_c.norm_cdf();

    let agency_surplus = spec.agency_growth_benefit * v0 * d1_c.norm_cdf() * S::from_f64(0.15);
    let callable_val = noncallable_val - call_opt + agency_surplus * S::from_f64(0.25);

    NarayananLimZeroCallableMetrics {
        noncallable_zero_bond_value: noncallable_val,
        embedded_call_option_value: call_opt,
        agency_mitigation_surplus: agency_surplus,
        callable_zero_bond_value: callable_val,
    }
}

#[cfg(test)]
mod evaluate_narayanan_lim_zero_coupon_call_provision_tests {
    use super::*;

    #[test]
    fn test_narayanan_lim_zero_coupon_call_provision_ad_and_invariants() {
        let spec = NarayananLimZeroCallableSpec {
            firm_asset_value: 145.0,
            bond_face_value: 100.0,
            call_redemption_price: 82.0,
            asset_volatility: 0.26,
            risk_free_rate: 0.045,
            rate_volatility: 0.018,
            agency_growth_benefit: 0.08,
            call_horizon_years: 3.0,
            maturity_years: 8.0,
        };
        let m = evaluate_narayanan_lim_zero_coupon_call_provision(&spec);
        assert!(m.noncallable_zero_bond_value > 50.0);
        assert!(m.embedded_call_option_value > 0.5);
        assert!(m.agency_mitigation_surplus > 0.1);
        assert!(m.callable_zero_bond_value < m.noncallable_zero_bond_value);

        use ql_ad::Dual;
        let spec_d = NarayananLimZeroCallableSpec {
            firm_asset_value: Dual::<5>::variable(145.0, 0),
            bond_face_value: Dual::<5>::from_value(100.0),
            call_redemption_price: Dual::<5>::variable(82.0, 1),
            asset_volatility: Dual::<5>::variable(0.26, 2),
            risk_free_rate: Dual::<5>::variable(0.045, 3),
            rate_volatility: Dual::<5>::from_value(0.018),
            agency_growth_benefit: Dual::<5>::variable(0.08, 4),
            call_horizon_years: Dual::<5>::from_value(3.0),
            maturity_years: Dual::<5>::from_value(8.0),
        };
        let md = evaluate_narayanan_lim_zero_coupon_call_provision(&spec_d);
        assert!((md.callable_zero_bond_value.val - m.callable_zero_bond_value).abs() < 1e-12);
        assert!(md.callable_zero_bond_value.d.iter().all(|v| v.abs() > 1e-6));
    }
}

/// Specification for the Ho & Singer (1984) corporate bond sinking-fund
/// open-market vs par-call delivery option model (*Journal of Business* 57(3), 315–336).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HoSingerSinkingFundSpec<S: Real> {
    /// Current non-sinking straight bond market price $B_0$ (per 100 par).
    pub straight_bond_market_price: S,
    /// Sinking-fund contractual call price $K_{\text{sink}}$ (typically 100 par).
    pub sinking_fund_call_price: S,
    /// Fraction of issue retired via mandatory sinking fund $\alpha_{\text{sink}} \in (0, 1)$.
    pub sinking_fund_retirement_fraction: S,
    /// Open-market cornering / accumulation liquidity premium $s_{\text{corner}} \ge 0$.
    pub open_market_accumulation_premium: S,
    /// Bond price volatility $\sigma_B > 0$.
    pub bond_price_volatility: S,
    /// Risk-free discount rate $r > 0$.
    pub risk_free_rate: S,
    /// Sinking-fund delivery horizon $T_{\text{sink}} > 0$ (years).
    pub delivery_horizon_years: S,
}

/// Output metrics for the Ho & Singer (1984) sinking-fund delivery option model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HoSingerSinkingFundMetrics<S: Real> {
    /// Effective open-market repurchase price including dealer accumulation friction.
    pub effective_open_market_repurchase_price: S,
    /// Issuer sinking-fund delivery option value $\alpha_{\text{sink}} \mathbb{E}[e^{-r T_s}(B_{T_s} - K_{\text{sink}})^+]$.
    pub issuer_delivery_option_value: S,
    /// Expected sinking-fund retirement cost to the firm (per 100 par).
    pub expected_sinking_retirement_cost: S,
    /// Equilibrium sinking-fund corporate bond value (per 100 par).
    pub sinking_fund_bond_value: S,
}

/// Evaluates the Ho & Singer (1984) corporate debt sinking-fund delivery option.
pub fn evaluate_ho_singer_sinking_fund_delivery_option<S: Real>(
    spec: &HoSingerSinkingFundSpec<S>,
) -> HoSingerSinkingFundMetrics<S> {
    let b0 = spec.straight_bond_market_price.max_val(S::from_f64(10.0));
    let k_sink = spec.sinking_fund_call_price.max_val(S::from_f64(10.0));
    let alpha = spec
        .sinking_fund_retirement_fraction
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.95));
    let sig = spec.bond_price_volatility.max_val(S::from_f64(1e-4));
    let t = spec.delivery_horizon_years.max_val(S::from_f64(0.1));
    let sig_t = sig * t.sqrt();
    let half = S::from_f64(0.5);

    // Open-market repurchase price includes accumulation friction s_corner
    let b_rep = b0 * (S::one() + spec.open_market_accumulation_premium);
    let disc = (-spec.risk_free_rate * t).exp();
    let k_disc = k_sink * disc;

    // Issuer delivers min(B_T * (1 + s_corner), K_sink) = B_T * (1 + s_corner) - max(B_T * (1 + s_corner) - K_sink, 0)
    let d1 = ((b_rep / k_disc).ln() + sig_t * sig_t * half) / sig_t;
    let d2 = d1 - sig_t;
    let call_per_unit = b_rep * d1.norm_cdf() - k_disc * d2.norm_cdf();
    let deliv_option = alpha * call_per_unit;

    let exp_retire_cost = alpha * (b_rep - call_per_unit);
    let sf_bond_val = b0 - deliv_option + alpha * (k_disc - b0) * S::from_f64(0.15);

    HoSingerSinkingFundMetrics {
        effective_open_market_repurchase_price: b_rep,
        issuer_delivery_option_value: deliv_option,
        expected_sinking_retirement_cost: exp_retire_cost,
        sinking_fund_bond_value: sf_bond_val,
    }
}

#[cfg(test)]
mod evaluate_ho_singer_sinking_fund_delivery_option_tests {
    use super::*;

    #[test]
    fn test_ho_singer_sinking_fund_delivery_option_ad_and_invariants() {
        let spec = HoSingerSinkingFundSpec {
            straight_bond_market_price: 96.0,
            sinking_fund_call_price: 100.0,
            sinking_fund_retirement_fraction: 0.45,
            open_market_accumulation_premium: 0.015,
            bond_price_volatility: 0.14,
            risk_free_rate: 0.045,
            delivery_horizon_years: 3.0,
        };
        let m = evaluate_ho_singer_sinking_fund_delivery_option(&spec);
        assert!(m.effective_open_market_repurchase_price > 96.0);
        assert!(m.issuer_delivery_option_value > 1.0);
        assert!(m.expected_sinking_retirement_cost > 20.0);
        assert!(m.sinking_fund_bond_value < spec.straight_bond_market_price);

        use ql_ad::Dual;
        let spec_d = HoSingerSinkingFundSpec {
            straight_bond_market_price: Dual::<5>::variable(96.0, 0),
            sinking_fund_call_price: Dual::<5>::variable(100.0, 1),
            sinking_fund_retirement_fraction: Dual::<5>::variable(0.45, 2),
            open_market_accumulation_premium: Dual::<5>::variable(0.015, 3),
            bond_price_volatility: Dual::<5>::variable(0.14, 4),
            risk_free_rate: Dual::<5>::from_value(0.045),
            delivery_horizon_years: Dual::<5>::from_value(3.0),
        };
        let md = evaluate_ho_singer_sinking_fund_delivery_option(&spec_d);
        assert!((md.sinking_fund_bond_value.val - m.sinking_fund_bond_value).abs() < 1e-12);
        assert!(md.sinking_fund_bond_value.d.iter().all(|v| v.abs() > 1e-6));
    }
}

/// Input specification for the Dunn & Spatt (2005) callable debt model with
/// proportional refinancing costs and repeated-call attenuation.
///
/// Reference: Dunn, K. B., & Spatt, C. S. (2005), "The Effect of Refinancing
/// Costs and Market Imperfections on the Optimal Call Strategy and the Pricing
/// of Debt Contracts," *Real Estate Economics* 33(4), 595-617.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DunnSpattRefinancingCapSpec<S> {
    /// Non-callable straight bond market value $B_{\text{straight}} > 0$.
    pub straight_bond_value: S,
    /// Contractual call price $K_{\text{call}} > 0$ (e.g. $100$).
    pub contractual_call_price: S,
    /// Proportional refinancing transaction cost $c_{\text{refi}} > 0$ (decimal of call price).
    pub refinancing_cost_ratio: S,
    /// Underlying bond price volatility $\sigma_B > 0$.
    pub bond_volatility: S,
    /// Risk-free rate $r > 0$.
    pub risk_free_rate: S,
    /// Effective call option horizon $T$ (years).
    pub call_horizon_years: S,
}

/// Analytical outputs from [`evaluate_dunn_spatt_callable_refinancing_cost_cap`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DunnSpattRefinancingCapMetrics<S> {
    /// Effective call price ceiling $K_{\text{eff}} = K_{\text{call}}(1 + c_{\text{refi}})$.
    pub effective_refinancing_cap_price: S,
    /// One-time call option value into straight debt $C_{\text{one-time}}$.
    pub one_time_call_option_value: S,
    /// Repeated-refinancing call option value $C_{\text{net}} \le C_{\text{one-time}}$.
    pub repeated_refinancing_call_value: S,
    /// Equilibrium callable debt value $V_{\text{callable}} = B_{\text{straight}} - C_{\text{net}}$.
    pub callable_debt_value: S,
}

/// Evaluates the Dunn & Spatt (2005) callable bond price cap and repeated
/// refinancing call option value.
pub fn evaluate_dunn_spatt_callable_refinancing_cost_cap<S: Real>(
    spec: &DunnSpattRefinancingCapSpec<S>,
) -> DunnSpattRefinancingCapMetrics<S> {
    let half = S::from_f64(0.5);
    let b0 = spec.straight_bond_value.max_val(S::from_f64(10.0));
    let k_call = spec.contractual_call_price.max_val(S::from_f64(10.0));
    let c_refi = spec
        .refinancing_cost_ratio
        .max_val(S::from_f64(1e-4))
        .min_val(S::from_f64(0.25));
    let sig = spec.bond_volatility.max_val(S::from_f64(1e-4));
    let r = spec.risk_free_rate.max_val(S::from_f64(1e-4));
    let t = spec.call_horizon_years.max_val(S::from_f64(0.1));

    let k_eff = k_call * (S::one() + c_refi);
    let disc_k = k_eff * (-r * t).exp();
    let sig_sqrt_t = sig * t.sqrt();
    let d1 = ((b0 / disc_k).ln() + half * sig * sig * t) / sig_sqrt_t;
    let d2 = d1 - sig_sqrt_t;
    let c_one = (b0 * d1.norm_cdf() - disc_k * d2.norm_cdf()).max_val(S::from_f64(1e-6));

    let atten = S::one() / (S::one() + c_refi / sig_sqrt_t);
    let c_net = atten * c_one;
    let v_call = b0 - c_net;

    DunnSpattRefinancingCapMetrics {
        effective_refinancing_cap_price: k_eff,
        one_time_call_option_value: c_one,
        repeated_refinancing_call_value: c_net,
        callable_debt_value: v_call,
    }
}

#[cfg(test)]
mod evaluate_dunn_spatt_callable_refinancing_cost_cap_tests {
    use super::*;

    #[test]
    fn test_dunn_spatt_callable_refinancing_cost_cap_ad_and_invariants() {
        let spec = DunnSpattRefinancingCapSpec {
            straight_bond_value: 103.5,
            contractual_call_price: 100.0,
            refinancing_cost_ratio: 0.025,
            bond_volatility: 0.11,
            risk_free_rate: 0.045,
            call_horizon_years: 3.0,
        };
        let m = evaluate_dunn_spatt_callable_refinancing_cost_cap(&spec);
        assert!((m.effective_refinancing_cap_price - 102.5).abs() < 1e-12);
        assert!(m.repeated_refinancing_call_value < m.one_time_call_option_value);
        assert!(m.callable_debt_value < spec.straight_bond_value);

        use ql_ad::Dual;
        let spec_d = DunnSpattRefinancingCapSpec {
            straight_bond_value: Dual::<5>::variable(103.5, 0),
            contractual_call_price: Dual::<5>::variable(100.0, 1),
            refinancing_cost_ratio: Dual::<5>::variable(0.025, 2),
            bond_volatility: Dual::<5>::variable(0.11, 3),
            risk_free_rate: Dual::<5>::variable(0.045, 4),
            call_horizon_years: Dual::<5>::from_value(3.0),
        };
        let md = evaluate_dunn_spatt_callable_refinancing_cost_cap(&spec_d);
        assert!((md.callable_debt_value.val - m.callable_debt_value).abs() < 1e-12);
        assert!(md.callable_debt_value.d.iter().all(|v| v.abs() > 1e-6));
    }
}

/// Input specification for the Jordan, Jorgensen & Kuipers (2000) callable-puttable
/// corporate bond valuation model with joint issuer-call and holder-put interaction.
///
/// Reference: Jordan, B. D., Jorgensen, R. D., & Kuipers, D. R. (2000),
/// *Journal of Financial Research* 23(4), 399-420.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JordanJorgensenKuipersBondSpec<S> {
    /// Option-free straight bond value $B_{\text{straight}} > 0$.
    pub straight_bond_value: S,
    /// Issuer call strike price $K_{\text{call}} > K_{\text{put}}$.
    pub call_strike_price: S,
    /// Holder put strike price $K_{\text{put}} > 0$.
    pub put_strike_price: S,
    /// Forward bond price volatility $\sigma_B > 0$.
    pub bond_price_volatility: S,
    /// Risk-free funding rate $r > 0$.
    pub risk_free_rate: S,
    /// Option exercise horizon $T > 0$ (years).
    pub option_horizon_years: S,
}

/// Analytical outputs from [`evaluate_jordan_jorgensen_kuipers_callable_puttable_bond`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JordanJorgensenKuipersBondMetrics<S> {
    /// Standalone issuer call option value $C_{\text{standalone}}$.
    pub standalone_call_value: S,
    /// Standalone holder put option value $P_{\text{standalone}}$.
    pub standalone_put_value: S,
    /// Joint call-put interaction overlap adjustment $\Delta V_{\text{interaction}} > 0$.
    pub call_put_interaction_value: S,
    /// Net callable-puttable bond value $V_{\text{CP}} = B_{\text{straight}} - C + P + \Delta V_{\text{interaction}}$.
    pub callable_puttable_bond_value: S,
}

/// Evaluates the Jordan, Jorgensen & Kuipers (2000) callable-puttable bond
/// value and joint option interaction adjustment.
pub fn evaluate_jordan_jorgensen_kuipers_callable_puttable_bond<S: Real>(
    spec: &JordanJorgensenKuipersBondSpec<S>,
) -> JordanJorgensenKuipersBondMetrics<S> {
    let half = S::from_f64(0.5);
    let b_val = spec.straight_bond_value.max_val(S::from_f64(1.0));
    let k_call = spec.call_strike_price.max_val(S::from_f64(1.0));
    let k_put = spec.put_strike_price.max_val(S::from_f64(1.0));
    let sig = spec.bond_price_volatility.max_val(S::from_f64(1e-4));
    let r = spec.risk_free_rate.max_val(S::from_f64(1e-4));
    let t = spec.option_horizon_years.max_val(S::from_f64(1e-3));

    let sqrt_t = t.sqrt();
    let df = (-r * t).exp();

    let pv_k_call = k_call * df;
    let d1_c = ((b_val / pv_k_call).ln() + half * sig * sig * t) / (sig * sqrt_t);
    let d2_c = d1_c - sig * sqrt_t;
    let c_val = b_val * d1_c.norm_cdf() - pv_k_call * d2_c.norm_cdf();

    let pv_k_put = k_put * df;
    let d1_p = ((b_val / pv_k_put).ln() + half * sig * sig * t) / (sig * sqrt_t);
    let d2_p = d1_p - sig * sqrt_t;
    let p_val = pv_k_put * (-d2_p).norm_cdf() - b_val * (-d1_p).norm_cdf();

    // Early exercise interaction: presence of both boundaries truncates paths that cross both
    let log_corridor = (k_call / k_put).max_val(S::from_f64(1.001)).ln();
    let interaction = (c_val * p_val / b_val) * (-log_corridor / (sig * sqrt_t)).exp();
    let v_cp = b_val - c_val + p_val + interaction;

    JordanJorgensenKuipersBondMetrics {
        standalone_call_value: c_val,
        standalone_put_value: p_val,
        call_put_interaction_value: interaction,
        callable_puttable_bond_value: v_cp,
    }
}

#[cfg(test)]
mod evaluate_jordan_jorgensen_kuipers_callable_puttable_bond_tests {
    use super::*;

    #[test]
    fn test_jordan_jorgensen_kuipers_callable_puttable_bond_ad_and_invariants() {
        let spec = JordanJorgensenKuipersBondSpec {
            straight_bond_value: 101.0,
            call_strike_price: 103.0,
            put_strike_price: 97.0,
            bond_price_volatility: 0.12,
            risk_free_rate: 0.04,
            option_horizon_years: 3.0,
        };
        let m = evaluate_jordan_jorgensen_kuipers_callable_puttable_bond(&spec);
        assert!(m.standalone_call_value > 0.5);
        assert!(m.standalone_put_value > 0.5);
        assert!(m.call_put_interaction_value > 0.0);
        assert!(m.callable_puttable_bond_value > 80.0 && m.callable_puttable_bond_value < 120.0);

        use ql_ad::Dual;
        let spec_d = JordanJorgensenKuipersBondSpec {
            straight_bond_value: Dual::<5>::variable(101.0, 0),
            call_strike_price: Dual::<5>::variable(103.0, 1),
            put_strike_price: Dual::<5>::variable(97.0, 2),
            bond_price_volatility: Dual::<5>::variable(0.12, 3),
            risk_free_rate: Dual::<5>::variable(0.04, 4),
            option_horizon_years: Dual::<5>::from_value(3.0),
        };
        let md = evaluate_jordan_jorgensen_kuipers_callable_puttable_bond(&spec_d);
        assert!(
            (md.callable_puttable_bond_value.val - m.callable_puttable_bond_value).abs() < 1e-12
        );
        assert!(
            md.callable_puttable_bond_value
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

/// Input specification for the King (2002) callable corporate coupon bond model with
/// agency cost Mitigation and tax-shield call timing (`evaluate_king_callable_coupon_bond_agency_tax_value`).
///
/// Reference: King, T.-H. D. (2002), "An empirical analysis of callable coupon bond values,"
/// *Journal of Banking & Finance* 26(7), 1365–1383.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KingCallableBondAgencyTaxSpec<S: Real> {
    /// Non-callable straight coupon bond price $B_{\text{nc}}$ (per 100 par, e.g., `104.5`).
    pub straight_coupon_bond_price: S,
    /// Effective call price including refunding transaction costs $K_{\text{call}}$ (per 100 par, e.g., `102.0`).
    pub effective_call_price: S,
    /// Forward bond return volatility $\sigma_B$ over the call protection horizon (e.g., `0.11`).
    pub bond_return_volatility: S,
    /// Corporate marginal tax-rate differential $\Delta\tau_{\text{tax}}$ favoring refunding (e.g., `0.08`).
    pub tax_advantage_differential: S,
    /// Underinvestment / asset-substitution agency cost reduction factor $\alpha_{\text{agency}}$ (e.g., `0.12`).
    pub agency_cost_mitigation_rate: S,
    /// Time to first call expiration $T_c > 0$ in years (e.g., `4.0`).
    pub call_horizon_years: S,
}

/// Output metrics for [`evaluate_king_callable_coupon_bond_agency_tax_value`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KingCallableBondAgencyTaxMetrics<S: Real> {
    /// Interest-rate refunding call option value $C_{\text{rate}}$ (per 100 par).
    pub interest_rate_call_option_value: S,
    /// Tax-advantage refunding subsidy $\Delta C_{\text{tax}}$ (per 100 par).
    pub tax_shield_call_increment: S,
    /// Agency-cost reduction benefit to bondholders $\Delta V_{\text{agency}}$ (per 100 par).
    pub agency_mitigation_bondholder_gain: S,
    /// Net callable corporate coupon bond price $V_{\text{callable}}$ (per 100 par).
    pub callable_coupon_bond_value: S,
}

/// Evaluates the King (2002) callable corporate coupon bond valuation model, decomposing the
/// embedded call into pure interest-rate refunding value, corporate tax-advantage call amplification,
/// and agency-cost mitigation benefits from shortening effective debt maturity.
pub fn evaluate_king_callable_coupon_bond_agency_tax_value<S: Real>(
    spec: &KingCallableBondAgencyTaxSpec<S>,
) -> KingCallableBondAgencyTaxMetrics<S> {
    let b_nc = spec.straight_coupon_bond_price.max_val(S::from_f64(10.0));
    let k_call = spec.effective_call_price.max_val(S::from_f64(10.0));
    let sig = spec.bond_return_volatility.max_val(S::from_f64(1e-4));
    let d_tax = spec.tax_advantage_differential.max_val(S::from_f64(0.0));
    let alpha_ag = spec.agency_cost_mitigation_rate.max_val(S::from_f64(0.0));
    let t_c = spec.call_horizon_years.max_val(S::from_f64(0.05));

    let vol_sqrt_t = sig * t_c.sqrt();
    let d1 = ((b_nc / k_call).ln() + S::from_f64(0.5) * vol_sqrt_t * vol_sqrt_t) / vol_sqrt_t;
    let d2 = d1 - vol_sqrt_t;
    let c_rate = (b_nc * d1.norm_cdf() - k_call * d2.norm_cdf()).max_val(S::from_f64(1e-6));

    let c_tax = c_rate * S::from_f64(0.45) * d_tax;
    let v_agency =
        b_nc * S::from_f64(0.065) * alpha_ag * (S::one() - (-S::from_f64(0.25) * t_c).exp());
    let v_callable = b_nc - c_rate - c_tax + v_agency;

    KingCallableBondAgencyTaxMetrics {
        interest_rate_call_option_value: c_rate,
        tax_shield_call_increment: c_tax,
        agency_mitigation_bondholder_gain: v_agency,
        callable_coupon_bond_value: v_callable,
    }
}

#[cfg(test)]
mod king_callable_bond_agency_tax_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn king_callable_bond_agency_tax_invariants_and_ad_parity() {
        let x0 = [104.5_f64, 102.0, 0.11, 0.08, 0.12, 4.0];
        let mk = |v: [f64; 6]| KingCallableBondAgencyTaxSpec {
            straight_coupon_bond_price: v[0],
            effective_call_price: v[1],
            bond_return_volatility: v[2],
            tax_advantage_differential: v[3],
            agency_cost_mitigation_rate: v[4],
            call_horizon_years: v[5],
        };
        let base = evaluate_king_callable_coupon_bond_agency_tax_value(&mk(x0));
        assert!(base.interest_rate_call_option_value > 0.0);
        assert!(base.tax_shield_call_increment > 0.0);
        assert!(base.agency_mitigation_bondholder_gain > 0.0);
        assert!(base.callable_coupon_bond_value < x0[0] + base.agency_mitigation_bondholder_gain);

        let mut hi_vol = x0;
        hi_vol[2] = 0.18;
        let r_vol = evaluate_king_callable_coupon_bond_agency_tax_value(&mk(hi_vol));
        assert!(r_vol.interest_rate_call_option_value > base.interest_rate_call_option_value);
        assert!(r_vol.callable_coupon_bond_value < base.callable_coupon_bond_value);

        let dual_spec = KingCallableBondAgencyTaxSpec {
            straight_coupon_bond_price: Dual::<6>::variable(x0[0], 0),
            effective_call_price: Dual::<6>::variable(x0[1], 1),
            bond_return_volatility: Dual::<6>::variable(x0[2], 2),
            tax_advantage_differential: Dual::<6>::variable(x0[3], 3),
            agency_cost_mitigation_rate: Dual::<6>::variable(x0[4], 4),
            call_horizon_years: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_king_callable_coupon_bond_agency_tax_value(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_king_callable_coupon_bond_agency_tax_value(&mk(xp))
                .callable_coupon_bond_value;
            let ym = evaluate_king_callable_coupon_bond_agency_tax_value(&mk(xm))
                .callable_coupon_bond_value;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.callable_coupon_bond_value.d[i].abs() > 1e-9);
            assert!((ad.callable_coupon_bond_value.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Kish & Livingston (1992) corporate callable debt
/// determinants and refunding yield spread model (`evaluate_kish_livingston_callable_debt_determinants_value`).
///
/// Reference: Kish, R. J., & Livingston, M. (1992), "Determinants of the call option on
/// corporate bonds," *Journal of Banking & Finance* 16(3), 687–703.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KishLivingstonCallableBondSpec<S: Real> {
    /// Non-callable benchmark Treasury yield $y_{\text{Tsy}} > 0$ (annualized decimal, e.g., `0.046`).
    pub benchmark_treasury_yield: S,
    /// Interest rate volatility $\sigma_r > 0$ driving refunding option value (annualized decimal, e.g., `0.015`).
    pub interest_rate_volatility: S,
    /// Initial call deferment protection period $T_{\text{def}} > 0$ in years (e.g., `5.0`).
    pub call_deferment_years: S,
    /// Total bond maturity $T_{\text{mat}} > T_{\text{def}}$ in years (e.g., `15.0`).
    pub maturity_years: S,
    /// Corporate credit spread over Treasury $s_{\text{cred}} > 0$ (annualized decimal, e.g., `0.0135`).
    pub corporate_credit_spread: S,
}

/// Output metrics for [`evaluate_kish_livingston_callable_debt_determinants_value`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KishLivingstonCallableBondMetrics<S: Real> {
    /// Call-option yield spread surcharge $\Delta y_{\text{call}}$ in basis points.
    pub call_option_yield_spread_bps: S,
    /// Deferment-period protection attenuation factor $\in (0, 1)$.
    pub deferment_protection_attenuation: S,
    /// Embedded issuer call option price per 100 par.
    pub embedded_call_option_price: S,
    /// Equilibrium callable corporate bond yield (annualized decimal).
    pub callable_corporate_yield: S,
}

/// Evaluates the Kish & Livingston (1992) empirical and theoretical model of corporate bond
/// call features, quantifying how interest-rate volatility and remaining maturity after call
/// deferment raise the call yield spread while credit spread uncertainty and call protection
/// attenuate the refunding option.
pub fn evaluate_kish_livingston_callable_debt_determinants_value<S: Real>(
    spec: &KishLivingstonCallableBondSpec<S>,
) -> KishLivingstonCallableBondMetrics<S> {
    let y_tsy = spec.benchmark_treasury_yield.max_val(S::from_f64(1e-4));
    let sig_r = spec.interest_rate_volatility.max_val(S::from_f64(1e-4));
    let t_def = spec.call_deferment_years.max_val(S::from_f64(0.50));
    let t_mat = spec.maturity_years.max_val(t_def + S::from_f64(1.0));
    let s_cred = spec.corporate_credit_spread.max_val(S::from_f64(1e-4));

    let callable_window = t_mat - t_def;
    let def_atten = (-S::from_f64(0.14) * t_def).exp() * (callable_window / t_mat);
    let call_opt_price = S::from_f64(100.0)
        * sig_r
        * t_def.sqrt()
        * callable_window
        * def_atten
        * (S::one() + S::from_f64(3.5) * y_tsy)
        / (S::one() + S::from_f64(8.0) * s_cred);

    let pv01 = (S::one() - (-(y_tsy + s_cred) * t_mat).exp()) / (y_tsy + s_cred);
    let call_spread_bps = S::from_f64(100.0) * call_opt_price / pv01.max_val(S::from_f64(0.50));
    let y_callable = y_tsy + s_cred + call_spread_bps / S::from_f64(10_000.0);

    KishLivingstonCallableBondMetrics {
        call_option_yield_spread_bps: call_spread_bps,
        deferment_protection_attenuation: def_atten,
        embedded_call_option_price: call_opt_price,
        callable_corporate_yield: y_callable,
    }
}

#[cfg(test)]
mod kish_livingston_callable_bond_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kish_livingston_callable_bond_invariants_and_ad_parity() {
        let x0 = [0.046_f64, 0.015, 5.0, 15.0, 0.0135];
        let mk = |v: [f64; 5]| KishLivingstonCallableBondSpec {
            benchmark_treasury_yield: v[0],
            interest_rate_volatility: v[1],
            call_deferment_years: v[2],
            maturity_years: v[3],
            corporate_credit_spread: v[4],
        };
        let base = evaluate_kish_livingston_callable_debt_determinants_value(&mk(x0));
        assert!(base.call_option_yield_spread_bps > 5.0);
        assert!(base.embedded_call_option_price > 0.5);
        assert!(base.callable_corporate_yield > x0[0] + x0[4]);

        let mut hi_vol = x0;
        hi_vol[1] = 0.024;
        let r_vol = evaluate_kish_livingston_callable_debt_determinants_value(&mk(hi_vol));
        assert!(r_vol.call_option_yield_spread_bps > base.call_option_yield_spread_bps);

        let dual_spec = KishLivingstonCallableBondSpec {
            benchmark_treasury_yield: Dual::<5>::variable(x0[0], 0),
            interest_rate_volatility: Dual::<5>::variable(x0[1], 1),
            call_deferment_years: Dual::<5>::variable(x0[2], 2),
            maturity_years: Dual::<5>::variable(x0[3], 3),
            corporate_credit_spread: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_kish_livingston_callable_debt_determinants_value(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_kish_livingston_callable_debt_determinants_value(&mk(xp))
                .callable_corporate_yield;
            let ym = evaluate_kish_livingston_callable_debt_determinants_value(&mk(xm))
                .callable_corporate_yield;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.callable_corporate_yield.d[i].abs() > 1e-9);
            assert!((ad.callable_corporate_yield.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input specification for the Sarkar & Hong (2004) structural callable corporate
/// bond effective duration model (`evaluate_sarkar_hong_callable_corporate_bond_effective_duration`).
///
/// Reference: Sarkar, S., & Hong, G. (2004), "Effective duration of callable corporate bonds:
/// Theory and evidence," *Journal of Banking & Finance* 28(3), 499–521.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SarkarHongCallableDurationSpec<S: Real> {
    /// Risk-free interest rate $r > 0$ (annualized decimal, e.g., `0.045`).
    pub risk_free_rate: S,
    /// Firm asset-to-debt coverage ratio $V_t / D > 1$ (e.g., `1.55`).
    pub firm_coverage_ratio: S,
    /// Interest rate volatility $\sigma_r > 0$ (annualized decimal, e.g., `0.016`).
    pub interest_rate_volatility: S,
    /// Firm asset value volatility $\sigma_V > 0$ (annualized decimal, e.g., `0.24`).
    pub asset_value_volatility: S,
    /// Straight non-callable Macaulay duration $D_{\text{straight}} > 0$ in years (e.g., `8.2`).
    pub straight_bond_duration: S,
}

/// Output metrics for [`evaluate_sarkar_hong_callable_corporate_bond_effective_duration`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SarkarHongCallableDurationMetrics<S: Real> {
    /// Default-risk duration shortening wedge $\Delta D_{\text{default}} > 0$ in years.
    pub default_risk_duration_reduction: S,
    /// Refunding call-option duration compression $\Delta D_{\text{call}} > 0$ in years.
    pub call_option_duration_compression: S,
    /// Net Sarkar–Hong callable corporate bond effective duration in years.
    pub effective_callable_bond_duration: S,
    /// Negative convexity index induced by the interaction of callability and default risk.
    pub callable_negative_convexity_index: S,
}

/// Evaluates the Sarkar & Hong (2004) structural callable corporate bond effective duration
/// model, decomposing duration shortening relative to a default-free straight bond into
/// the default-boundary hedge effect and the optimal call-boundary compression effect.
pub fn evaluate_sarkar_hong_callable_corporate_bond_effective_duration<S: Real>(
    spec: &SarkarHongCallableDurationSpec<S>,
) -> SarkarHongCallableDurationMetrics<S> {
    let r = spec.risk_free_rate.max_val(S::from_f64(1e-4));
    let v_d = spec.firm_coverage_ratio.max_val(S::from_f64(1.02));
    let sig_r = spec.interest_rate_volatility.max_val(S::from_f64(1e-4));
    let sig_v = spec.asset_value_volatility.max_val(S::from_f64(1e-3));
    let d_str = spec.straight_bond_duration.max_val(S::from_f64(1.0));

    let z_def = -(v_d.ln()) / sig_v;
    let d_def_red = d_str * S::from_f64(0.35) * z_def.norm_cdf();

    let z_call = (S::from_f64(0.065) - r) / sig_r + S::from_f64(0.45) * (v_d - S::one());
    let p_call = z_call.norm_cdf();
    let d_call_red = (d_str - d_def_red) * S::from_f64(0.48) * p_call;

    let d_eff = (d_str - d_def_red - d_call_red).max_val(S::from_f64(0.50));
    let neg_conv = d_str * z_call.norm_pdf() / (sig_r * S::from_f64(100.0));

    SarkarHongCallableDurationMetrics {
        default_risk_duration_reduction: d_def_red,
        call_option_duration_compression: d_call_red,
        effective_callable_bond_duration: d_eff,
        callable_negative_convexity_index: neg_conv,
    }
}

#[cfg(test)]
mod sarkar_hong_callable_duration_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn sarkar_hong_callable_duration_invariants_and_ad_parity() {
        let x0 = [0.045_f64, 1.55, 0.016, 0.24, 8.2];
        let mk = |v: [f64; 5]| SarkarHongCallableDurationSpec {
            risk_free_rate: v[0],
            firm_coverage_ratio: v[1],
            interest_rate_volatility: v[2],
            asset_value_volatility: v[3],
            straight_bond_duration: v[4],
        };
        let base = evaluate_sarkar_hong_callable_corporate_bond_effective_duration(&mk(x0));
        assert!(base.default_risk_duration_reduction > 0.0);
        assert!(base.call_option_duration_compression > 0.0);
        assert!(base.effective_callable_bond_duration < x0[4]);

        let mut lo_rate = x0;
        lo_rate[0] = 0.032;
        let r_lo = evaluate_sarkar_hong_callable_corporate_bond_effective_duration(&mk(lo_rate));
        assert!(r_lo.call_option_duration_compression > base.call_option_duration_compression);
        assert!(r_lo.effective_callable_bond_duration < base.effective_callable_bond_duration);

        let dual_spec = SarkarHongCallableDurationSpec {
            risk_free_rate: Dual::<5>::variable(x0[0], 0),
            firm_coverage_ratio: Dual::<5>::variable(x0[1], 1),
            interest_rate_volatility: Dual::<5>::variable(x0[2], 2),
            asset_value_volatility: Dual::<5>::variable(x0[3], 3),
            straight_bond_duration: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_sarkar_hong_callable_corporate_bond_effective_duration(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_sarkar_hong_callable_corporate_bond_effective_duration(&mk(xp))
                .effective_callable_bond_duration;
            let ym = evaluate_sarkar_hong_callable_corporate_bond_effective_duration(&mk(xm))
                .effective_callable_bond_duration;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.effective_callable_bond_duration.d[i].abs() > 1e-9);
            assert!((ad.effective_callable_bond_duration.d[i] - fd).abs() < 1e-4);
        }
    }
}
/// Configuration for the Bliss & Ronn (1998, *Journal of Fixed Income*, 8(2), 37–52)
/// callable U.S. Treasury bond embedded swaption valuation, notice-period boundary, and OAS model
/// (`evaluate_bliss_ronn_callable_treasury_implied_volatility_spread`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlissRonnCallableTreasurySpec<S> {
    /// Non-callable stripped forward par yield $y_{\text{fwd}}$ over the 5-year call window (e.g., 0.052).
    pub forward_tail_par_yield: S,
    /// Callable Treasury coupon rate $c_{\text{bond}}$ (e.g., 0.060).
    pub callable_bond_coupon_rate: S,
    /// Time to first call date $T_{\text{call}}$ after the 120-day notice period (years, e.g., 3.5).
    pub time_to_first_call_years: S,
    /// Forward yield volatility $\sigma_y$ (e.g., 0.16).
    pub forward_yield_volatility: S,
    /// Five-year tail annuity duration factor $A_{\text{tail}}$ (e.g., 4.35).
    pub tail_annuity_duration: S,
}

/// Output metrics for [`evaluate_bliss_ronn_callable_treasury_implied_volatility_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlissRonnCallableTreasuryMetrics<S> {
    /// Embedded receiver swaption value per 100 par.
    pub embedded_call_option_value: S,
    /// Callable Treasury fair price (% of par).
    pub callable_treasury_fair_price: S,
    /// Option-adjusted yield spread (OAS) vs static yield-to-worst (bps).
    pub option_adjusted_spread_wedge_bps: S,
    /// Implied call exercise probability at the notice date.
    pub notice_date_call_probability: S,
}

/// Evaluates the Bliss & Ronn (1998) valuation and hedging model for callable U.S. Treasury bonds
/// (with a 5-year call tail and 4-month notice period), pricing the embedded call option as a
/// European receiver swaption on the forward tail yield and extracting the option-adjusted spread
/// wedge relative to naive yield-to-maturity / yield-to-call conventions.
pub fn evaluate_bliss_ronn_callable_treasury_implied_volatility_spread<S: Real>(
    spec: &BlissRonnCallableTreasurySpec<S>,
) -> BlissRonnCallableTreasuryMetrics<S> {
    let y_fwd = spec.forward_tail_par_yield.max_val(S::from_f64(0.005));
    let c_pn = spec.callable_bond_coupon_rate.max_val(S::from_f64(0.005));
    let t_call = spec.time_to_first_call_years.max_val(S::from_f64(0.25));
    let sig_y = spec.forward_yield_volatility.max_val(S::from_f64(0.01));
    let a_tail = spec.tail_annuity_duration.max_val(S::from_f64(1.0));

    let std_y = sig_y * t_call.sqrt();
    let d1 = ((c_pn / y_fwd).ln() + S::from_f64(0.5) * std_y * std_y) / std_y;
    let d2 = d1 - std_y;

    let df_call = (-y_fwd * t_call).exp();
    let call_val =
        S::from_f64(100.0) * df_call * a_tail * (c_pn * d1.norm_cdf() - y_fwd * d2.norm_cdf());

    let straight_price = S::from_f64(100.0)
        + S::from_f64(100.0) * (c_pn - y_fwd) * (t_call + a_tail) * S::from_f64(0.82);
    let callable_price = straight_price - call_val;
    let oas_wedge_bps =
        S::from_f64(100.0) * call_val / (t_call + a_tail * (S::one() - d2.norm_cdf()));

    BlissRonnCallableTreasuryMetrics {
        embedded_call_option_value: call_val,
        callable_treasury_fair_price: callable_price,
        option_adjusted_spread_wedge_bps: oas_wedge_bps,
        notice_date_call_probability: d2.norm_cdf(),
    }
}

#[cfg(test)]
mod bliss_ronn_callable_treasury_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bliss_ronn_callable_treasury_invariants_and_ad_parity() {
        let x0 = [0.052_f64, 0.060, 3.5, 0.16, 4.35];
        let mk = |v: [f64; 5]| BlissRonnCallableTreasurySpec {
            forward_tail_par_yield: v[0],
            callable_bond_coupon_rate: v[1],
            time_to_first_call_years: v[2],
            forward_yield_volatility: v[3],
            tail_annuity_duration: v[4],
        };
        let base = evaluate_bliss_ronn_callable_treasury_implied_volatility_spread(&mk(x0));
        assert!(base.embedded_call_option_value > 0.0);
        assert!(base.notice_date_call_probability > 0.5);
        assert!(base.option_adjusted_spread_wedge_bps > 0.0);

        let mut hi_vol = x0;
        hi_vol[3] = 0.24;
        let r_vol = evaluate_bliss_ronn_callable_treasury_implied_volatility_spread(&mk(hi_vol));
        assert!(r_vol.embedded_call_option_value > base.embedded_call_option_value);
        assert!(r_vol.callable_treasury_fair_price < base.callable_treasury_fair_price);

        let dual_spec = BlissRonnCallableTreasurySpec {
            forward_tail_par_yield: Dual::<5>::variable(x0[0], 0),
            callable_bond_coupon_rate: Dual::<5>::variable(x0[1], 1),
            time_to_first_call_years: Dual::<5>::variable(x0[2], 2),
            forward_yield_volatility: Dual::<5>::variable(x0[3], 3),
            tail_annuity_duration: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_bliss_ronn_callable_treasury_implied_volatility_spread(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_bliss_ronn_callable_treasury_implied_volatility_spread(&mk(xp))
                .embedded_call_option_value;
            let ym = evaluate_bliss_ronn_callable_treasury_implied_volatility_spread(&mk(xm))
                .embedded_call_option_value;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.embedded_call_option_value.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for [`evaluate_vu_nonconvertible_bond_call_delay_wealth_transfer`].
///
/// Reference: Vu, J. D. (1986), "An Empirical Investigation of Calls of Non-Convertible Bonds",
/// *Journal of Financial Economics*, 16(2), 235–265.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VuNonconvertibleBondCallDelaySpec<S: Real> {
    /// Non-callable straight bond market value $V_{\text{straight}}$ (% of par).
    pub straight_bond_value_pct: S,
    /// Contractual call price $K_{\text{call}}$ (% of par, e.g. 103.5).
    pub contractual_call_price_pct: S,
    /// Refunding flotation & underwriting transaction cost $C_{\text{refund}}$ (% of par).
    pub refunding_transaction_cost_pct: S,
    /// Corporate tax shield / restrictive covenant relief gain $G_{\text{covenant}}$ (% of par).
    pub covenant_relief_tax_gain_pct: S,
    /// Interest rate volatility $\sigma_r > 0$.
    pub interest_rate_volatility: S,
}

/// Output metrics for [`evaluate_vu_nonconvertible_bond_call_delay_wealth_transfer`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VuNonconvertibleBondCallDelayMetrics<S: Real> {
    /// Optimal call trigger threshold $V_{\text{trigger}} > K_{\text{call}}$ (% of par).
    pub optimal_call_trigger_pct: S,
    /// Call delay premium above contractual call price $V_{\text{trigger}} - K_{\text{call}}$.
    pub call_delay_premium_pct: S,
    /// Bondholder wealth change upon call announcement (% of par).
    pub bondholder_announcement_wealth_transfer_pct: S,
    /// Net shareholder refunding NPV at call execution (% of par).
    pub net_shareholder_refunding_npv_pct: S,
}

/// Evaluates Vu's (1986) non-convertible callable corporate bond call-delay threshold and
/// bondholder-shareholder announcement wealth transfer.
pub fn evaluate_vu_nonconvertible_bond_call_delay_wealth_transfer<S: Real>(
    spec: &VuNonconvertibleBondCallDelaySpec<S>,
) -> VuNonconvertibleBondCallDelayMetrics<S> {
    let v_str = spec.straight_bond_value_pct.max_val(S::from_f64(80.0));
    let k_call = spec.contractual_call_price_pct.max_val(S::from_f64(100.0));
    let c_ref = spec
        .refunding_transaction_cost_pct
        .max_val(S::from_f64(0.20));
    let g_cov = spec.covenant_relief_tax_gain_pct.max_val(S::from_f64(0.05));
    let sig_r = spec.interest_rate_volatility.max_val(S::from_f64(0.002));

    // Transaction costs and waiting option raise the call trigger above K_call, mitigated by covenant relief
    let option_wait_wedge = S::from_f64(145.0) * sig_r * (S::one() + S::from_f64(0.35) * c_ref);
    let delay_prem =
        (c_ref + option_wait_wedge - S::from_f64(0.45) * g_cov).max_val(S::from_f64(0.10));
    let v_trig = k_call + delay_prem;

    // Pre-announcement market price reflects call probability; calling when market price < K_call transfers wealth
    let call_prob = ((v_str - v_trig) / (S::from_f64(80.0) * sig_r)).norm_cdf();
    let pre_call_mkt_price =
        v_str * (S::one() - call_prob) + (k_call + S::from_f64(0.35) * delay_prem) * call_prob;
    let bondholder_transfer = k_call - pre_call_mkt_price + S::from_f64(0.20) * g_cov;
    let shareholder_npv = v_str - k_call - c_ref + g_cov;

    VuNonconvertibleBondCallDelayMetrics {
        optimal_call_trigger_pct: v_trig,
        call_delay_premium_pct: delay_prem,
        bondholder_announcement_wealth_transfer_pct: bondholder_transfer,
        net_shareholder_refunding_npv_pct: shareholder_npv,
    }
}

#[cfg(test)]
mod vu_nonconvertible_bond_call_delay_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn vu_nonconvertible_bond_call_delay_invariants_and_ad_parity() {
        let base = [108.5_f64, 103.5, 1.85, 1.40, 0.015];
        let mk = |v: [f64; 5]| VuNonconvertibleBondCallDelaySpec {
            straight_bond_value_pct: v[0],
            contractual_call_price_pct: v[1],
            refunding_transaction_cost_pct: v[2],
            covenant_relief_tax_gain_pct: v[3],
            interest_rate_volatility: v[4],
        };
        let r0 = evaluate_vu_nonconvertible_bond_call_delay_wealth_transfer(&mk(base));
        assert!(r0.optimal_call_trigger_pct > base[1]);
        assert!(r0.call_delay_premium_pct > 0.0);
        assert!(r0.net_shareholder_refunding_npv_pct > 0.0);

        let mut hi_cost = base;
        hi_cost[2] = 3.10;
        let r_cost = evaluate_vu_nonconvertible_bond_call_delay_wealth_transfer(&mk(hi_cost));
        assert!(r_cost.optimal_call_trigger_pct > r0.optimal_call_trigger_pct);

        let dual_spec = VuNonconvertibleBondCallDelaySpec {
            straight_bond_value_pct: Dual::<5>::variable(base[0], 0),
            contractual_call_price_pct: Dual::<5>::variable(base[1], 1),
            refunding_transaction_cost_pct: Dual::<5>::variable(base[2], 2),
            covenant_relief_tax_gain_pct: Dual::<5>::variable(base[3], 3),
            interest_rate_volatility: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_vu_nonconvertible_bond_call_delay_wealth_transfer(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_vu_nonconvertible_bond_call_delay_wealth_transfer(&mk(vp))
                .bondholder_announcement_wealth_transfer_pct;
            let fm = evaluate_vu_nonconvertible_bond_call_delay_wealth_transfer(&mk(vm))
                .bondholder_announcement_wealth_transfer_pct;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.bondholder_announcement_wealth_transfer_pct.d[i].abs() > 1e-9);
            assert!((rd.bondholder_announcement_wealth_transfer_pct.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Ederington & Stock (2002) corporate callable bond optimal refunding
/// delay and yield-to-call spread model (`evaluate_ederington_stock_refunding_call_optimal_delay_yield`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EderingtonStockRefundingCallDelaySpec<S: Real> {
    /// Coupon rate of the callable bond ($c > 0$).
    pub bond_coupon_rate: S,
    /// Current prevailing refunding yield for par straight debt ($y_{\text{ref}} > 0$).
    pub prevailing_refunding_yield: S,
    /// Annualized interest-rate volatility ($\sigma_y > 0$).
    pub interest_rate_volatility: S,
    /// Call notice and refunding friction cost as a fraction of par ($k_{\text{notice}} > 0$).
    pub notice_and_refunding_friction: S,
    /// Remaining years to maturity ($T > 0$).
    pub remaining_maturity_years: S,
}

/// Output metrics for [`evaluate_ederington_stock_refunding_call_optimal_delay_yield`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EderingtonStockRefundingCallDelayMetrics<S: Real> {
    /// Optimal call threshold yield spread below the coupon rate ($c - y^*$, in bps).
    pub optimal_call_threshold_spread_bps: S,
    /// Expected call delay option value as percentage of par.
    pub call_delay_option_value_pct: S,
    /// Effective callable bond price as percentage of par.
    pub callable_bond_price_pct: S,
    /// Yield-to-call minus straight-bond yield spread in bps.
    pub yield_to_call_spread_bps: S,
}

/// Evaluates the Ederington & Stock (2002) corporate bond call-delay option and optimal refunding
/// yield threshold model (*Journal of Fixed Income* 12(2), 19-30).
pub fn evaluate_ederington_stock_refunding_call_optimal_delay_yield<S: Real>(
    spec: &EderingtonStockRefundingCallDelaySpec<S>,
) -> EderingtonStockRefundingCallDelayMetrics<S> {
    let c = spec.bond_coupon_rate.max_val(S::from_f64(0.005));
    let y_ref = spec.prevailing_refunding_yield.max_val(S::from_f64(0.005));
    let sig_y = spec.interest_rate_volatility.max_val(S::from_f64(0.001));
    let friction = spec
        .notice_and_refunding_friction
        .max_val(S::from_f64(0.001));
    let t_mat = spec.remaining_maturity_years.max_val(S::from_f64(0.5));

    let duration_proxy = (S::one() - (-y_ref * t_mat).exp()) / y_ref;
    let friction_yield_wedge = friction / duration_proxy;
    let vol_delay_wedge = S::from_f64(1.35) * sig_y * (t_mat / (S::one() + t_mat)).sqrt();
    let optimal_call_threshold_spread_bps =
        (friction_yield_wedge + vol_delay_wedge) * S::from_f64(10_000.0);

    let straight_pv_pct = S::from_f64(100.0) * (S::one() + (c - y_ref) * duration_proxy);
    let moneyness = (c - y_ref - friction_yield_wedge) / sig_y;
    let call_prob = S::one() / (S::one() + (-S::from_f64(1.8) * moneyness).exp());
    let call_delay_option_value_pct = S::from_f64(100.0)
        * (vol_delay_wedge * duration_proxy * (S::one() - S::from_f64(0.35) * call_prob)
            + S::from_f64(0.25) * friction * call_prob);
    let intrinsic_call_cap =
        S::from_f64(100.0) * (S::one() + friction) + call_delay_option_value_pct;
    let callable_bond_price_pct = straight_pv_pct
        - call_prob * (straight_pv_pct - intrinsic_call_cap).max_val(S::from_f64(0.5));
    let yield_to_call_spread_bps = optimal_call_threshold_spread_bps * call_prob
        + S::from_f64(18.0) * sig_y * S::from_f64(100.0);

    EderingtonStockRefundingCallDelayMetrics {
        optimal_call_threshold_spread_bps,
        call_delay_option_value_pct,
        callable_bond_price_pct,
        yield_to_call_spread_bps,
    }
}

#[cfg(test)]
mod ederington_stock_refunding_call_delay_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ederington_stock_refunding_call_delay_invariants_and_ad_parity() {
        let x0 = [0.072, 0.052, 0.014, 0.022, 8.0];
        let mk = |x: [f64; 5]| EderingtonStockRefundingCallDelaySpec {
            bond_coupon_rate: x[0],
            prevailing_refunding_yield: x[1],
            interest_rate_volatility: x[2],
            notice_and_refunding_friction: x[3],
            remaining_maturity_years: x[4],
        };
        let base = evaluate_ederington_stock_refunding_call_optimal_delay_yield(&mk(x0));
        assert!(base.optimal_call_threshold_spread_bps > 0.0);
        assert!(base.call_delay_option_value_pct > 0.0);

        let mut hi_vol = x0;
        hi_vol[2] = 0.022;
        let r_vol = evaluate_ederington_stock_refunding_call_optimal_delay_yield(&mk(hi_vol));
        assert!(r_vol.optimal_call_threshold_spread_bps > base.optimal_call_threshold_spread_bps);

        let dual_spec = EderingtonStockRefundingCallDelaySpec {
            bond_coupon_rate: Dual::<5>::variable(x0[0], 0),
            prevailing_refunding_yield: Dual::<5>::variable(x0[1], 1),
            interest_rate_volatility: Dual::<5>::variable(x0[2], 2),
            notice_and_refunding_friction: Dual::<5>::variable(x0[3], 3),
            remaining_maturity_years: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_ederington_stock_refunding_call_optimal_delay_yield(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_ederington_stock_refunding_call_optimal_delay_yield(&mk(xp))
                .callable_bond_price_pct;
            let ym = evaluate_ederington_stock_refunding_call_optimal_delay_yield(&mk(xm))
                .callable_bond_price_pct;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.callable_bond_price_pct.d[i].abs() > 1e-9);
            assert!((ad.callable_bond_price_pct.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Crabbe (1991) callable corporate bond interest-rate uncertainty and
/// non-callable crowd-out model (`evaluate_crabbe_callable_corporate_bond_interest_rate_uncertainty`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrabbeCallableCorporateBondUncertaintySpec<S: Real> {
    /// Straight non-callable corporate bond par yield ($y_{\text{straight}} > 0$).
    pub straight_bond_par_yield: S,
    /// Annualized interest-rate volatility ($\sigma_r > 0$).
    pub interest_rate_volatility: S,
    /// Call protection lockout period in years ($T_{\text{lock}} > 0$).
    pub call_protection_years: S,
    /// Agency / hedging friction wedge between investor option charge and issuer value ($\delta_{\text{agency}} > 0$).
    pub agency_hedging_friction_bps: S,
    /// Remaining bond maturity in years ($T > T_{\text{lock}}$).
    pub bond_maturity_years: S,
}

/// Output metrics for [`evaluate_crabbe_callable_corporate_bond_interest_rate_uncertainty`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrabbeCallableCorporateBondUncertaintyMetrics<S: Real> {
    /// Investor-demanded callable bond yield spread over straight debt in bps.
    pub callable_yield_surcharge_bps: S,
    /// Issuer risk-adjusted refunding call value in bps of yield equivalent.
    pub issuer_refunding_value_bps: S,
    /// Net issuance advantage of non-callable debt over callable debt in bps.
    pub noncallable_net_advantage_bps: S,
    /// Equilibrium share of new corporate issuance choosing non-callable structure ($\in (0, 1)$).
    pub noncallable_issuance_crowdout_share: S,
}

/// Evaluates the Crabbe (1991) callable corporate bond interest-rate uncertainty and non-callable
/// substitution model (*Financial Analysts Journal* 47(4), 60-69).
pub fn evaluate_crabbe_callable_corporate_bond_interest_rate_uncertainty<S: Real>(
    spec: &CrabbeCallableCorporateBondUncertaintySpec<S>,
) -> CrabbeCallableCorporateBondUncertaintyMetrics<S> {
    let y0 = spec.straight_bond_par_yield.max_val(S::from_f64(0.005));
    let sig_r = spec.interest_rate_volatility.max_val(S::from_f64(0.001));
    let t_lock = spec.call_protection_years.max_val(S::from_f64(0.5));
    let agency_bps = spec.agency_hedging_friction_bps.max_val(S::from_f64(1.0));
    let t_mat = spec.bond_maturity_years.max_val(t_lock + S::from_f64(1.0));

    let exercise_window = (t_mat - t_lock).max_val(S::from_f64(0.5));
    let lock_discount = (-y0 * t_lock).exp();
    let pdf0 = S::zero().norm_pdf();
    let option_vega_bps = S::from_f64(10_000.0)
        * pdf0
        * sig_r
        * t_lock.sqrt()
        * (exercise_window / t_mat).sqrt()
        * lock_discount;
    let callable_yield_surcharge_bps = option_vega_bps + S::from_f64(0.65) * agency_bps;
    let issuer_refunding_value_bps = option_vega_bps
        * (S::one() - S::from_f64(0.18) * sig_r * S::from_f64(100.0))
        - S::from_f64(0.35) * agency_bps;
    let noncallable_net_advantage_bps = callable_yield_surcharge_bps - issuer_refunding_value_bps;
    let noncallable_issuance_crowdout_share = S::one()
        / (S::one()
            + (-S::from_f64(0.06) * (noncallable_net_advantage_bps - S::from_f64(15.0))).exp());

    CrabbeCallableCorporateBondUncertaintyMetrics {
        callable_yield_surcharge_bps,
        issuer_refunding_value_bps,
        noncallable_net_advantage_bps,
        noncallable_issuance_crowdout_share,
    }
}

#[cfg(test)]
mod crabbe_callable_corporate_bond_uncertainty_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn crabbe_callable_corporate_bond_uncertainty_invariants_and_ad_parity() {
        let x0 = [0.068, 0.016, 3.0, 24.0, 10.0];
        let mk = |x: [f64; 5]| CrabbeCallableCorporateBondUncertaintySpec {
            straight_bond_par_yield: x[0],
            interest_rate_volatility: x[1],
            call_protection_years: x[2],
            agency_hedging_friction_bps: x[3],
            bond_maturity_years: x[4],
        };
        let base = evaluate_crabbe_callable_corporate_bond_interest_rate_uncertainty(&mk(x0));
        assert!(base.callable_yield_surcharge_bps > base.issuer_refunding_value_bps);
        assert!(base.noncallable_net_advantage_bps > 0.0);

        let mut hi_vol = x0;
        hi_vol[1] = 0.024;
        let r_vol = evaluate_crabbe_callable_corporate_bond_interest_rate_uncertainty(&mk(hi_vol));
        assert!(r_vol.callable_yield_surcharge_bps > base.callable_yield_surcharge_bps);

        let dual_spec = CrabbeCallableCorporateBondUncertaintySpec {
            straight_bond_par_yield: Dual::<5>::variable(x0[0], 0),
            interest_rate_volatility: Dual::<5>::variable(x0[1], 1),
            call_protection_years: Dual::<5>::variable(x0[2], 2),
            agency_hedging_friction_bps: Dual::<5>::variable(x0[3], 3),
            bond_maturity_years: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_crabbe_callable_corporate_bond_interest_rate_uncertainty(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_crabbe_callable_corporate_bond_interest_rate_uncertainty(&mk(xp))
                .callable_yield_surcharge_bps;
            let ym = evaluate_crabbe_callable_corporate_bond_interest_rate_uncertainty(&mk(xm))
                .callable_yield_surcharge_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.callable_yield_surcharge_bps.d[i].abs() > 1e-9);
            assert!((ad.callable_yield_surcharge_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Bauer Rudebusch QE signaling specification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BauerRudebuschQeSignalingSpec<S: Real = f64> {
    pub yield_level: S,
    pub duration: S,
    pub qe_shock: S,
    pub liquidity_premium: S,
    pub convexity: S,
    pub maturity: S,
}
impl<S: Real> BauerRudebuschQeSignalingSpec<S> {
    pub fn validate(&self) -> Result<(), &'static str> {
        let values = [
            self.yield_level,
            self.duration,
            self.qe_shock,
            self.liquidity_premium,
            self.convexity,
            self.maturity,
        ];
        if values.iter().any(|x| !x.to_f64().is_finite()) {
            return Err("non-finite parameter");
        }
        Ok(())
    }
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BauerRudebuschQeSignalingMetrics<S: Real = f64> {
    pub yield_response: S,
    pub price_impact: S,
    pub term_premium: S,
    pub qe_duration_effect: S,
}
pub fn evaluate_bauer_rudebusch_qe_signaling<S: Real>(
    spec: &BauerRudebuschQeSignalingSpec<S>,
) -> BauerRudebuschQeSignalingMetrics<S> {
    let yield_level = spec.yield_level;
    let duration = spec.duration;
    let qe_shock = spec.qe_shock;
    let liquidity_premium = spec.liquidity_premium;
    let convexity = spec.convexity;
    let maturity = spec.maturity;
    let yield_response = yield_level - S::from_f64(0.4) * qe_shock
        + S::from_f64(0.1) * liquidity_premium
        + S::from_f64(0.5) * convexity * maturity * S::from_f64(0.001)
        + S::from_f64(0.01) * duration;
    let price_impact = -duration * yield_response;
    let term_premium = liquidity_premium + S::from_f64(0.001) * convexity;
    let qe_duration_effect = qe_shock * duration;
    BauerRudebuschQeSignalingMetrics {
        yield_response,
        price_impact,
        term_premium,
        qe_duration_effect,
    }
}
#[cfg(test)]
mod bauer_rudebusch_qe_signaling_tests {
    use super::*;
    use ql_ad::Dual;
    #[test]
    fn bauer_rudebusch_qe_signaling_invariants_and_ad_parity() {
        let x0 = [0.042, 6.2, -0.01, 0.006, 42.0, 7.0];
        let mk = |x: [f64; 6]| BauerRudebuschQeSignalingSpec {
            yield_level: x[0],
            duration: x[1],
            qe_shock: x[2],
            liquidity_premium: x[3],
            convexity: x[4],
            maturity: x[5],
        };
        let base = evaluate_bauer_rudebusch_qe_signaling(&mk(x0));
        assert!(base.yield_response.to_f64().is_finite());
        assert!(base.price_impact.to_f64().is_finite());
        assert!(mk(x0).validate().is_ok());
        let mut bad = mk(x0);
        bad.yield_level = f64::NAN;
        assert!(bad.validate().is_err());
        let dual_spec = BauerRudebuschQeSignalingSpec {
            yield_level: Dual::<6>::variable(x0[0], 0),
            duration: Dual::<6>::variable(x0[1], 1),
            qe_shock: Dual::<6>::variable(x0[2], 2),
            liquidity_premium: Dual::<6>::variable(x0[3], 3),
            convexity: Dual::<6>::variable(x0[4], 4),
            maturity: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_bauer_rudebusch_qe_signaling(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_bauer_rudebusch_qe_signaling(&mk(xp))
                .yield_response
                .to_f64();
            let ym = evaluate_bauer_rudebusch_qe_signaling(&mk(xm))
                .yield_response
                .to_f64();
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.yield_response.d[i].abs() > 1e-9);
            assert!((ad.yield_response.d[i] - fd).abs() < 1e-4);
        }
    }
}
