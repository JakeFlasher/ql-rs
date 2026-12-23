use crate::convertible_bond::{annuity, check_coupon_times, ex_coupon_accrued_interest};
use ql_ad::Real;
use ql_math::{norm_cdf, norm_pdf};
use ql_vol::black76_price;

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum CallableBondError {
    #[error("invalid callable bond input: {0}")]
    InvalidInput(&'static str),
    #[error("BK grid cannot represent the local mean-reversion step; refine the time grid")]
    InadmissibleGrid,
    #[error("OAS root could not be bracketed")]
    RootNotBracketed,
    #[error("OAS residual did not converge")]
    RootNotConverged,
    #[error("OAS price sensitivity is zero or non-finite")]
    UnidentifiableRoot,
    #[error("non-finite callable bond value")]
    NonFiniteValue,
}

fn solve_bracketed_oas(
    target: f64,
    residual: impl Fn(f64) -> Result<f64, CallableBondError>,
) -> Result<f64, CallableBondError> {
    if !target.is_finite() || target <= 0.0 {
        return Err(CallableBondError::InvalidInput(
            "positive finite market price required",
        ));
    }
    let eval = |x| {
        let f = residual(x)?;
        if f.is_finite() {
            Ok(f)
        } else {
            Err(CallableBondError::NonFiniteValue)
        }
    };
    let (mut lo, mut hi) = (-0.15, 0.5);
    let (mut fl, mut fh) = (eval(lo)?, eval(hi)?);
    for _ in 0..32 {
        if fl == 0.0 || fh == 0.0 || fl.is_sign_positive() != fh.is_sign_positive() {
            break;
        }
        // Bond prices decrease with OAS; expand only the missing side.
        let width = hi - lo;
        if fl < 0.0 {
            lo -= 2.0 * width;
            fl = eval(lo)?;
        } else {
            hi += 2.0 * width;
            fh = eval(hi)?;
        }
    }
    if fl != 0.0 && fh != 0.0 && fl.is_sign_positive() == fh.is_sign_positive() {
        return Err(CallableBondError::RootNotBracketed);
    }
    let mut root = if fl == 0.0 {
        lo
    } else if fh == 0.0 {
        hi
    } else {
        (lo + hi) * 0.5
    };
    for _ in 0..100 {
        let f = eval(root)?;
        if f.abs() <= 1e-12 * target.max(1.0) {
            break;
        }
        if f.is_sign_positive() == fl.is_sign_positive() {
            lo = root;
            fl = f;
        } else {
            hi = root;
        }
        root = (lo + hi) * 0.5;
    }
    if eval(root)?.abs() > 1e-6 * target.max(1.0) {
        return Err(CallableBondError::RootNotConverged);
    }
    let h = 1e-5;
    let slope = (eval(root + h)? - eval(root - h)?) / (2.0 * h);
    if !slope.is_finite() || slope.abs() <= 1e-12 * target.max(1.0) {
        return Err(CallableBondError::UnidentifiableRoot);
    }
    Ok(root)
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BondCallability<T: Real> {
    pub exercise_time: T,
    pub clean_strike: T,
    pub is_call: bool,
}
#[derive(Clone, Debug, PartialEq)]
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
            .map(|(i, t)| self.coupon_amount(i) * (-rate * *t).exp())
            .fold(self.face_amount * (-rate * self.maturity).exp(), |a, x| {
                a + x
            })
    }

    /// Forward dirty price, accrued interest, yield and modified duration of the
    /// remaining bond cashflows at an exercise date under a flat yield `rate`.
    fn forward_bond_data(&self, exercise: T, rate: T) -> (T, T, T, T) {
        let mut price0 = T::zero();
        let mut weighted = T::zero();
        if self.maturity.val() >= exercise.val() - 1e-12 {
            let tau = (self.maturity - exercise).max_val(T::zero());
            price0 = self.face_amount * (-rate * tau).exp();
            weighted = tau * price0;
        }
        for (i, &t) in self.coupon_times.iter().enumerate() {
            if t.val() > exercise.val() {
                let cf = self.coupon_amount(i);
                let tau = t - exercise;
                let e = (-rate * tau).exp();
                price0 += cf * e;
                weighted += tau * cf * e;
            }
        }
        let duration = if price0.val().abs() > 1e-14 {
            weighted / price0
        } else {
            T::zero()
        };
        let accrued = ex_coupon_accrued_interest(
            exercise,
            self.coupon_times
                .iter()
                .enumerate()
                .map(|(i, &t)| (t, self.coupon_amount(i))),
        );
        (price0, accrued, rate, duration)
    }
    pub fn black_callable_bond_price(&self, rate: T, yield_vol: T) -> T {
        let p0 = self.straight_bond_npv(rate);
        let mut call_value = T::zero();
        let mut put_value = T::zero();
        for c in &self.schedule {
            let (dirty_forward, accrued, y_fwd, duration) =
                self.forward_bond_data(c.exercise_time, rate);
            let sigma_p = yield_vol * duration * y_fwd.abs();
            let option = black76_price(
                dirty_forward,
                c.clean_strike + accrued,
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
        self.try_tree_callable_bond_price(short_rate, rate_vol, oas, steps)
            .expect("invalid callable bond tree")
    }

    /// Equal-date exercise terms are applied in schedule order, then coupons are paid.
    pub fn try_tree_callable_bond_price(
        &self,
        short_rate: T,
        rate_vol: T,
        oas: T,
        steps: usize,
    ) -> Result<T, CallableBondError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            check_coupon_times(
                self.coupon_times.iter().map(|t| t.val()),
                self.maturity.val(),
            )
            .map_err(|_| CallableBondError::InvalidInput("coupon schedule or maturity"))?;
            if [short_rate, oas, self.maturity]
                .iter()
                .any(|x| !x.all_lanes_finite())
                || self.coupon_times.iter().any(|t| !t.all_lanes_finite())
                || [rate_vol, self.face_amount, self.coupon_rate]
                    .iter()
                    .any(|x| !x.all_lanes_finite() || x.val() < 0.0)
                || self.schedule.iter().any(|c| {
                    !c.exercise_time.all_lanes_finite()
                        || c.exercise_time.val() < 0.0
                        || c.exercise_time.val() > self.maturity.val()
                        || !c.clean_strike.all_lanes_finite()
                        || c.clean_strike.val() < 0.0
                })
                || (self.maturity.val() > 0.0 && !(1..=4096).contains(&steps))
            {
                return Err(CallableBondError::InvalidInput(
                    "financial inputs, exercise schedule or steps",
                ));
            }
            if self.maturity.val() == 0.0 {
                let mut value = self.face_amount;
                for c in &self.schedule {
                    value = if c.is_call {
                        value.min_val(c.clean_strike)
                    } else {
                        value.max_val(c.clean_strike)
                    };
                }
                return value
                    .all_lanes_finite()
                    .then_some(value)
                    .ok_or(CallableBondError::NonFiniteValue);
            }
            let n = steps;
            let dt = self.maturity / n as f64;
            let vol_step = rate_vol * dt.sqrt();
            // Fit each level using discounted Arrow–Debreu state prices, not
            // deterministic forward rates: volatility changes expected discounts.
            let mut values = vec![T::zero(); n + 1];
            let mut next = vec![T::zero(); n + 1];
            let mut theta_step = Vec::with_capacity(n);
            values[0] = T::one();
            for j in 0..n {
                next[..=j + 1].fill(T::zero());
                for i in 0..=j {
                    let node_rate = short_rate + oas + vol_step * (2.0 * i as f64 - j as f64);
                    let state_price = values[i] * (-node_rate * dt).exp() * 0.5;
                    next[i] += state_price;
                    next[i + 1] += state_price;
                }
                let unshifted = next[..=j + 1].iter().copied().fold(T::zero(), |a, q| a + q);
                let target = (-(short_rate + oas) * dt * (j + 1) as f64).exp();
                let scale = target / unshifted;
                theta_step.push(-scale.ln() / dt);
                next[..=j + 1].iter_mut().for_each(|q| *q *= scale);
                std::mem::swap(&mut values, &mut next);
            }
            let mut step_coupons = vec![T::zero(); n + 1];
            for (idx, &t) in self.coupon_times.iter().enumerate() {
                let step_idx = ((t / dt).val().round() as usize).min(n);
                let cashflow = self.coupon_amount(idx);
                step_coupons[step_idx] += cashflow;
            }
            // Principal is paid at maturity; the final coupon is added at the
            // maturity node just like every other coupon below.
            let exercise_steps: Vec<(usize, bool, T)> = self
                .schedule
                .iter()
                .map(|c| {
                    (
                        ((c.exercise_time / dt).val().round() as usize).min(n),
                        c.is_call,
                        c.clean_strike,
                    )
                })
                .collect();
            let mut terminal = self.face_amount;
            for &(step, is_call, strike) in &exercise_steps {
                if step == n {
                    terminal = if is_call {
                        terminal.min_val(strike)
                    } else {
                        terminal.max_val(strike)
                    };
                }
            }
            values.fill(terminal + step_coupons[n]);
            for j in (0..n).rev() {
                let base_rate = short_rate + oas + theta_step[j];
                for i in 0..=j {
                    let short_node = base_rate + vol_step * (2.0 * i as f64 - j as f64);
                    let disc = (-short_node * dt).exp();
                    next[i] = (values[i] + values[i + 1]) * disc * 0.5;
                }
                // Callability strikes are clean prices: a coupon paid on the
                // exercise date is received in addition to the call/put amount.
                // Apply the exercise condition to the ex-coupon continuation and
                // add any date cashflow afterwards; between dates the strike must
                // also include interest accrued since the previous payment.
                let accrued = ex_coupon_accrued_interest(
                    dt * j as f64,
                    self.coupon_times.iter().enumerate().map(|(i, &time)| {
                        let step = ((time / dt).val().round() as usize).min(n);
                        (dt * step as f64, self.coupon_amount(i))
                    }),
                );
                for &(exercise_step, is_call, clean_strike) in &exercise_steps {
                    if exercise_step != j {
                        continue;
                    }
                    let strike = clean_strike + accrued;
                    for value in &mut next[..=j] {
                        *value = if is_call {
                            value.min_val(strike)
                        } else {
                            value.max_val(strike)
                        };
                    }
                }
                let coupon = step_coupons[j];
                next[..=j].iter_mut().for_each(|value| *value += coupon);
                std::mem::swap(&mut values, &mut next);
            }
            if !values[0].all_lanes_finite() {
                return Err(CallableBondError::NonFiniteValue);
            }
            Ok(values[0])
        })
    }
    pub fn solve_callable_bond_oas(
        &self,
        market: f64,
        short: f64,
        vol: f64,
        steps: usize,
    ) -> (f64, f64, f64) {
        let x = solve_bracketed_oas(market, |oas| {
            Ok(self
                .try_tree_callable_bond_price(
                    T::from_f64(short),
                    T::from_f64(vol),
                    T::from_f64(oas),
                    steps,
                )?
                .val()
                - market)
        })
        .expect("callable OAS solve failed");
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

#[derive(Clone, Debug, PartialEq)]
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

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CallableBondOasReport<T: Real> {
    pub oas: T,
    pub straight_bond_price: T,
    pub embedded_option_value: T,
    pub effective_duration: T,
    pub effective_convexity: T,
}

pub fn price_callable_tree_generic<T: Real>(s: &CallableBondOasSpec<T>, oas: T) -> (T, T) {
    if s.payment_times.is_empty() {
        return (T::zero(), T::zero());
    }
    let (price, straight, _, _) =
        callable_tree_with_spread_derivatives(s, oas).expect("invalid callable bond tree");
    (price, straight)
}

// The last two outputs are analytic OAS derivatives, themselves in T so
// mixed parameter derivatives survive the implicit root lift.
fn callable_tree_with_spread_derivatives<T: Real>(
    s: &CallableBondOasSpec<T>,
    oas: T,
) -> Result<(T, T, T, T), CallableBondError> {
    let maturity = s.payment_times.iter().copied().fold(0.0_f64, f64::max);
    let n = s.tree_steps.max(4);
    let dt = maturity / (n as f64);
    if !dt.is_finite() || dt <= 0.0 {
        return Err(CallableBondError::InvalidInput(
            "unrepresentable tree time step",
        ));
    }
    let vol_step = s.short_rate_vol.max_val(T::zero()) * dt.sqrt();
    let eps = s.smoothing_eps.max(1e-8);

    // Strip the deterministic base discount from state prices. Normalizing
    // each level avoids subtracting nearly equal log discounts at tiny dt.
    let base_discount = (-s.short_rate * dt).exp();
    let mut discounts = vec![T::zero(); n];
    let mut state_prices = vec![T::zero(); n + 1];
    let mut next_prices = vec![T::zero(); n + 1];
    state_prices[0] = T::one();
    if !vol_step.all_lanes_finite()
        || !base_discount.all_lanes_finite()
        || base_discount.val() <= 0.0
    {
        return Err(CallableBondError::NonFiniteValue);
    }
    for (j, discount) in discounts.iter_mut().enumerate() {
        let mut z = T::zero();
        for (i, &q) in state_prices[..=j].iter().enumerate() {
            z += q * (-vol_step * (2.0 * i as f64 - j as f64) * dt).exp();
        }
        if !z.all_lanes_finite() || z.val() <= 0.0 {
            return Err(CallableBondError::NonFiniteValue);
        }
        *discount = base_discount / z;
        if !discount.all_lanes_finite() || discount.val() <= 0.0 {
            return Err(CallableBondError::NonFiniteValue);
        }
        next_prices.fill(T::zero());
        for (i, &q) in state_prices[..=j].iter().enumerate() {
            let discounted = q * (-vol_step * (2.0 * i as f64 - j as f64) * dt).exp() / z * 0.5;
            next_prices[i] += discounted;
            next_prices[i + 1] += discounted;
        }
        if next_prices[..=j + 1]
            .iter()
            .any(|q| !q.all_lanes_finite() || q.val() < 0.0)
        {
            return Err(CallableBondError::NonFiniteValue);
        }
        std::mem::swap(&mut state_prices, &mut next_prices);
    }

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
    let mut next_call = vec![T::zero(); n + 1];
    let mut next_str = vec![T::zero(); n + 1];
    let mut first = vec![T::zero(); n + 1];
    let mut second = first.clone();

    for j in (0..n).rev() {
        for i in 0..=j {
            let state_shift = 2.0 * (i as f64) - (j as f64);
            let df = discounts[j] * (-(oas + vol_step * state_shift) * dt).exp();
            if !df.all_lanes_finite() || df.val() <= 0.0 {
                return Err(CallableBondError::NonFiniteValue);
            }
            let cont_str = (straight_vals[i] + straight_vals[i + 1]) * df * 0.5;
            let mut cont_call = (callable_vals[i] + callable_vals[i + 1]) * df * 0.5;
            let discounted_first = (first[i] + first[i + 1]) * df * 0.5;
            let mut d2 = (second[i] + second[i + 1]) * df * 0.5 - discounted_first * (2.0 * dt)
                + cont_call * dt * dt;
            let mut d1 = discounted_first - cont_call * dt;
            if j > 0 {
                for (strike, sign) in [(s.call_price, -1.0), (s.put_price, 1.0)] {
                    if let Some(k) = strike {
                        let x = (k - cont_call) * sign;
                        let eps2 = T::from_f64(eps * eps);
                        let norm = (x * x + eps2).sqrt();
                        let slope = (T::one() + x / norm) * 0.5;
                        let curvature = T::from_f64(0.5 * eps * eps) / (norm * norm * norm);
                        cont_call += crate::smooth_pos(x, eps2) * sign;
                        d2 = (T::one() - slope) * d2 + curvature * d1 * d1 * sign;
                        d1 *= T::one() - slope;
                    }
                }
            }
            next_str[i] = cont_str + step_coupons[j];
            next_call[i] = cont_call + step_coupons[j];
            // Ascending i leaves the i+1 derivatives available for this row.
            first[i] = d1;
            second[i] = d2;
            if [next_str[i], next_call[i], d1, d2]
                .iter()
                .any(|x| !x.all_lanes_finite())
            {
                return Err(CallableBondError::NonFiniteValue);
            }
        }
        std::mem::swap(&mut straight_vals, &mut next_str);
        std::mem::swap(&mut callable_vals, &mut next_call);
    }
    Ok((callable_vals[0], straight_vals[0], first[0], second[0]))
}

pub fn analyze_callable_bond_oas_ad<T: Real>(
    s: &CallableBondOasSpec<T>,
) -> CallableBondOasReport<T> {
    try_analyze_callable_bond_oas_ad(s).expect("callable OAS analysis failed")
}

pub fn try_analyze_callable_bond_oas_ad<T: Real>(
    s: &CallableBondOasSpec<T>,
) -> Result<CallableBondOasReport<T>, CallableBondError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        check_coupon_times(
            s.payment_times.iter().copied(),
            s.payment_times.last().copied().unwrap_or(0.0),
        )
        .map_err(|_| CallableBondError::InvalidInput("payment times"))?;
        if s.payment_times.is_empty()
            || !(1..=4096).contains(&s.tree_steps)
            || !s.short_rate.all_lanes_finite()
            || !s.market_dirty_price.all_lanes_finite()
            || !s.smoothing_eps.is_finite()
            || s.smoothing_eps < 0.0
            || [s.face_amount, s.coupon_rate, s.short_rate_vol]
                .into_iter()
                .chain(s.call_price)
                .chain(s.put_price)
                .any(|x| !x.all_lanes_finite() || x.val() < 0.0)
        {
            return Err(CallableBondError::InvalidInput("OAS model inputs"));
        }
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
        let maturity = *s.payment_times.last().unwrap();
        // Bracket in dimensionless spread*time, avoiding tiny-time FD cancellation
        // in the shared bracket solver's identifiability check.
        let mut x_root = solve_bracketed_oas(s_f64.market_dirty_price, |x| {
            Ok(
                callable_tree_with_spread_derivatives(&s_f64, x / maturity)?.0
                    - s_f64.market_dirty_price,
            )
        })? / maturity;
        for _ in 0..3 {
            let (price, _, slope, _) = callable_tree_with_spread_derivatives(&s_f64, x_root)?;
            if !slope.is_finite() || slope.abs() <= 1e-14 {
                return Err(CallableBondError::UnidentifiableRoot);
            }
            x_root -= (price - s_f64.market_dirty_price) / slope;
        }
        let (root_price, _, f_x, f_xx) =
            callable_tree_with_spread_derivatives(s, T::from_f64(x_root))?;
        let oas = ql_ad::try_ift_lift_1d(
            x_root,
            |_| root_price - s.market_dirty_price,
            f_x,
            f_xx.val(),
        )
        .map_err(|_| CallableBondError::UnidentifiableRoot)?;
        let (cp, sp, first, second) = callable_tree_with_spread_derivatives(s, oas)?;
        if cp.val() <= 0.0
            || (cp.val() - s.market_dirty_price.val()).abs()
                > 1e-10 * s.market_dirty_price.val().max(1.0)
        {
            return Err(CallableBondError::RootNotConverged);
        }
        // A parallel base-rate shift is exactly an OAS shift on this fitted tree.
        let dur = -first / cp;
        let conv = second / cp;
        if ![oas, sp, cp, dur, conv].iter().all(Real::all_lanes_finite) {
            return Err(CallableBondError::NonFiniteValue);
        }
        Ok(CallableBondOasReport {
            oas,
            straight_bond_price: sp,
            embedded_option_value: sp - cp,
            effective_duration: dur,
            effective_convexity: conv,
        })
    })
}

#[derive(Clone, Debug, Copy, PartialEq)]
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

#[derive(Copy, Clone, Debug, PartialEq)]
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

/// Moment-matched Euler-OU row, ordered up/middle/down. Only the fixed cap
/// uses an inward stencil; expanding edges keep destinations j+1, j, j-1.
pub fn black_karasinski_transition<T: Real>(
    mean_reversion: T,
    dt: f64,
    j: isize,
    j_max: isize,
) -> Result<[(isize, T); 3], CallableBondError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if !mean_reversion.all_lanes_finite()
            || mean_reversion.val() < 0.0
            || !dt.is_finite()
            || dt <= 0.0
            || j_max < 1
            || j.unsigned_abs() > j_max as usize
        {
            return Err(CallableBondError::InvalidInput("BK transition inputs"));
        }
        let center = if j == j_max {
            j - 1
        } else if j == -j_max {
            j + 1
        } else {
            j
        };
        let mean = -mean_reversion * (j as f64 * dt) - (center - j) as f64;
        let second = T::from_f64(1.0 / 3.0) + mean * mean;
        let weights = [
            (second + mean) * 0.5,
            T::one() - second,
            (second - mean) * 0.5,
        ];
        if weights
            .iter()
            .any(|p| !p.all_lanes_finite() || p.val() < 0.0)
            || (weights.iter().map(|p| p.val()).sum::<f64>() - 1.0).abs() > 32.0 * f64::EPSILON
        {
            return Err(CallableBondError::InadmissibleGrid);
        }
        Ok([
            (center + 1, weights[0]),
            (center, weights[1]),
            (center - 1, weights[2]),
        ])
    })
}

pub fn try_black_karasinski_frn_prices<T: Real>(
    s: &BlackKarasinskiCallableFrnSpec<T>,
    oas: T,
) -> Result<(T, T, T), CallableBondError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if !s.maturity.is_finite()
            || s.maturity <= 0.0
            || !(1..=4096).contains(&s.coupon_steps)
            || !s.first_call_time.is_finite()
            || s.first_call_time < 0.0
            || !s.smoothing_eps.is_finite()
            || s.smoothing_eps < 0.0
            || [oas, s.quoted_margin, s.cap_rate, s.floor_rate]
                .iter()
                .any(|x| !x.all_lanes_finite())
            || [
                s.face_amount,
                s.call_price,
                s.mean_reversion,
                s.log_rate_vol,
            ]
            .iter()
            .any(|x| !x.all_lanes_finite() || x.val() < 0.0)
            || !s.flat_zero_rate.all_lanes_finite()
            || s.flat_zero_rate.val() <= 0.0
            || s.floor_rate.val() > s.cap_rate.val()
        {
            return Err(CallableBondError::InvalidInput("BK model inputs"));
        }
        let n = s.coupon_steps.max(2);
        let dt = s.maturity / n as f64;
        let a = s.mean_reversion;
        let sigma = s.log_rate_vol;
        let r0 = s.flat_zero_rate;
        let dx = sigma * (3.0 * dt).sqrt();
        let j_max = if a.val() == 0.0 {
            n as isize
        } else {
            (0.184 / (a.val() * dt)).ceil().max(1.0).min(n as f64) as isize
        };
        // Validate only reachable transition rows, not the unused terminal level.
        let extent = ((n - 2) as isize).min(j_max);
        let rows = (-extent..=extent)
            .map(|j| black_karasinski_transition(a, dt, j, j_max))
            .collect::<Result<Vec<_>, _>>()?;
        let exp_j_dx: Vec<T> = (-j_max..=j_max).map(|j| (dx * (j as f64)).exp()).collect();
        let eps = T::from_f64(s.smoothing_eps.max(1e-4));
        let idx_of = |j: isize, m: isize| -> usize { (j + m) as usize };
        let branch_probs = |j: isize| -> (isize, T, T, T) {
            let [(_, pu), (center, pm), (_, pd)] = rows[(j + extent) as usize];
            (center, pu, pm, pd)
        };

        // Forward Arrow-Debreu calibration of Black-Karasinski median rate r*(t_i) = exp(alpha_i)
        let mut r_star = vec![r0; n];
        let state_width = (2 * j_max + 1) as usize;
        let mut q_state = vec![T::zero(); state_width];
        q_state[0] = T::one();
        let mut q_next = vec![T::zero(); state_width];
        for (i, r_star_i) in r_star.iter_mut().enumerate().take(n) {
            let m = (i as isize).min(j_max);
            let p_target = (-r0 * ((i + 1) as f64 * dt)).exp();
            let mut alpha = r0.ln();
            for _ in 0..6 {
                let mut f = -p_target;
                let mut df = T::zero();
                let alpha_exp = alpha.exp();
                for j in -m..=m {
                    let qj = q_state[idx_of(j, m)];
                    let r_ij = alpha_exp * exp_j_dx[(j + j_max) as usize];
                    let disc = (-r_ij * dt).exp();
                    f += qj * disc;
                    df -= qj * disc * r_ij * dt;
                }
                alpha -= f / df.min_val(T::from_f64(-1e-12));
            }
            *r_star_i = alpha.exp();
            if i + 1 < n {
                let m_next = ((i + 1) as isize).min(j_max);
                q_next[..=(2 * m_next) as usize].fill(T::zero());
                for j in -m..=m {
                    let qj = q_state[idx_of(j, m)];
                    let r_ij = *r_star_i * exp_j_dx[(j + j_max) as usize];
                    let disc = (-r_ij * dt).exp();
                    let (k_mid, pu, pm, pd) = branch_probs(j);
                    q_next[idx_of(k_mid + 1, m_next)] += qj * disc * pu;
                    q_next[idx_of(k_mid, m_next)] += qj * disc * pm;
                    q_next[idx_of(k_mid - 1, m_next)] += qj * disc * pd;
                }
                std::mem::swap(&mut q_state, &mut q_next);
            }
        }

        let m_last = ((n - 1) as isize).min(j_max);
        let mut v_call = vec![s.face_amount; (2 * m_last + 1) as usize];
        let mut v_cap = vec![s.face_amount; (2 * m_last + 1) as usize];
        let mut v_str = vec![s.face_amount; (2 * m_last + 1) as usize];
        let mut next_call = vec![T::zero(); v_call.len()];
        let mut next_cap = vec![T::zero(); v_cap.len()];
        let mut next_str = vec![T::zero(); v_str.len()];

        for i in (0..n).rev() {
            let t_i = i as f64 * dt;
            let m = (i as isize).min(j_max);
            let m_next = if i + 1 < n {
                ((i + 1) as isize).min(j_max)
            } else {
                m
            };
            for j in -m..=m {
                let idx = idx_of(j, m);
                let r_ij = r_star[i] * exp_j_dx[(j + j_max) as usize];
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
                    let (k_mid, pu, pm, pd) = branch_probs(j);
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
            std::mem::swap(&mut v_str, &mut next_str);
            std::mem::swap(&mut v_cap, &mut next_cap);
            std::mem::swap(&mut v_call, &mut next_call);
        }
        if [v_call[0], v_cap[0], v_str[0]]
            .iter()
            .any(|v| !v.all_lanes_finite())
        {
            return Err(CallableBondError::NonFiniteValue);
        }
        Ok((v_call[0], v_cap[0], v_str[0]))
    })
}

/// Black-Karasinski (1991) lognormal short-rate trinomial tree OAS, collar decomposition,
/// and effective duration/convexity engine with single-graph `ift_lift_1d` AD.
pub fn analyze_black_karasinski_callable_frn_oas_ad<T: Real>(
    s: &BlackKarasinskiCallableFrnSpec<T>,
) -> BlackKarasinskiCallableFrnReport<T> {
    try_analyze_black_karasinski_callable_frn_oas_ad(s).expect("BK OAS analysis failed")
}

pub fn try_analyze_black_karasinski_callable_frn_oas_ad<T: Real>(
    s: &BlackKarasinskiCallableFrnSpec<T>,
) -> Result<BlackKarasinskiCallableFrnReport<T>, CallableBondError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if !s.target_market_price.all_lanes_finite() {
            return Err(CallableBondError::InvalidInput("BK target market price"));
        }
        try_black_karasinski_frn_prices(s, T::zero())?;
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
        let oas_root = solve_bracketed_oas(s.target_market_price.val(), |oas| {
            Ok(try_black_karasinski_frn_prices(&s_f64, oas)?.0 - s_f64.target_market_price)
        })?;
        let seed_spec = BlackKarasinskiCallableFrnSpec {
            face_amount: ql_ad::Dual::<1>::from_value(s_f64.face_amount),
            quoted_margin: ql_ad::Dual::<1>::from_value(s_f64.quoted_margin),
            cap_rate: ql_ad::Dual::<1>::from_value(s_f64.cap_rate),
            floor_rate: ql_ad::Dual::<1>::from_value(s_f64.floor_rate),
            mean_reversion: ql_ad::Dual::<1>::from_value(s_f64.mean_reversion),
            log_rate_vol: ql_ad::Dual::<1>::from_value(s_f64.log_rate_vol),
            flat_zero_rate: ql_ad::Dual::<1>::from_value(s_f64.flat_zero_rate),
            call_price: ql_ad::Dual::<1>::from_value(s_f64.call_price),
            target_market_price: ql_ad::Dual::<1>::from_value(s_f64.target_market_price),
            maturity: s_f64.maturity,
            coupon_steps: s_f64.coupon_steps,
            first_call_time: s_f64.first_call_time,
            smoothing_eps: s_f64.smoothing_eps,
        };
        let slope =
            try_black_karasinski_frn_prices(&seed_spec, ql_ad::Dual::variable(oas_root, 0))?
                .0
                .d[0];
        if !slope.is_finite() || slope.abs() <= 1e-12 * s.target_market_price.val().max(1.0) {
            return Err(CallableBondError::UnidentifiableRoot);
        }
        let mut oas_spread = T::from_f64(oas_root);
        // The live second residual supplies f_xp and f_xx, unlike a frozen-slope IFT lift.
        for _ in 0..2 {
            let residual =
                try_black_karasinski_frn_prices(s, oas_spread)?.0 - s.target_market_price;
            oas_spread -= (residual - residual.val()) / slope;
        }
        let (model_price_at_oas, capped_floored_no_call_price, straight_frn_price) =
            try_black_karasinski_frn_prices(s, oas_spread)?;
        let embedded_collar_value = capped_floored_no_call_price - straight_frn_price;
        let embedded_call_option_value = capped_floored_no_call_price - model_price_at_oas;

        let dr = 1e-4;
        let mut s_up = *s;
        s_up.flat_zero_rate += T::from_f64(dr);
        let mut s_dn = *s;
        s_dn.flat_zero_rate -= T::from_f64(dr);
        let p_up = try_black_karasinski_frn_prices(&s_up, oas_spread)?.0;
        let p_dn = try_black_karasinski_frn_prices(&s_dn, oas_spread)?.0;
        let p_safe = model_price_at_oas.max_val(T::from_f64(1e-12));
        let effective_duration = -(p_up - p_dn) / (p_safe * (2.0 * dr));
        let effective_convexity = (p_up + p_dn - model_price_at_oas * 2.0) / (p_safe * (dr * dr));

        if ![
            oas_spread,
            model_price_at_oas,
            straight_frn_price,
            capped_floored_no_call_price,
            embedded_collar_value,
            embedded_call_option_value,
            effective_duration,
            effective_convexity,
        ]
        .iter()
        .all(Real::all_lanes_finite)
        {
            return Err(CallableBondError::NonFiniteValue);
        }

        Ok(BlackKarasinskiCallableFrnReport {
            oas_spread,
            model_price_at_oas,
            straight_frn_price,
            capped_floored_no_call_price,
            embedded_collar_value,
            embedded_call_option_value,
            effective_duration,
            effective_convexity,
        })
    })
}

#[inline]
fn evaluate_fabozzi_treasury_futures_ctd_and_switch_option_smin<T: Real>(a: T, b: T) -> T {
    let d = a - b;
    T::from_f64(0.5) * (a + b - (d * d + T::from_f64(1e-16)).sqrt())
}

#[inline]
fn evaluate_fabozzi_treasury_futures_ctd_and_switch_option_smax<T: Real>(a: T, b: T) -> T {
    let d = a - b;
    T::from_f64(0.5) * (a + b + (d * d + T::from_f64(1e-16)).sqrt())
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FabozziTreasuryFuturesCtdSwitchSpec<T: Real = f64> {
    pub bond_coupons: [T; 2],
    pub bond_maturities: [T; 2],
    pub bond_clean_prices: [T; 2],
    pub bond_modified_durations: [T; 2],
    pub futures_price: T,
    pub delivery_horizon_years: T,
    pub repo_rate: T,
    pub yield_volatility: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FabozziTreasuryFuturesCtdSwitchReport<T: Real = f64> {
    pub conversion_factors: [T; 2],
    pub gross_basis: [T; 2],
    pub net_basis_bnoc: [T; 2],
    pub implied_repo_rates: [T; 2],
    pub ctd_implied_repo_rate: T,
    pub ctd_net_basis_bnoc: T,
    pub quality_switch_option_value: T,
    pub switch_adjusted_theoretical_futures: T,
}

pub fn evaluate_fabozzi_treasury_futures_ctd_and_switch_option<T: Real>(
    spec: &FabozziTreasuryFuturesCtdSwitchSpec<T>,
) -> FabozziTreasuryFuturesCtdSwitchReport<T> {
    let mut cfs = [T::zero(); 2];
    let mut gbasis = [T::zero(); 2];
    let mut nbasis = [T::zero(); 2];
    let mut irrs = [T::zero(); 2];
    let mut f_conv = [T::zero(); 2];
    let tau = spec.delivery_horizon_years.max_val(T::from_f64(1e-6));
    for k in 0..2 {
        let disc = T::from_f64(1.03).pow(-T::from_f64(2.0) * spec.bond_maturities[k]);
        let cf = (spec.bond_coupons[k] / T::from_f64(0.06)) * (T::one() - disc) + disc;
        let p = spec.bond_clean_prices[k];
        let gb = p - spec.futures_price * cf;
        let carry = (T::from_f64(100.0) * spec.bond_coupons[k] - p * spec.repo_rate) * tau;
        let nb = gb - carry;
        let irr = (spec.futures_price * cf + T::from_f64(100.0) * spec.bond_coupons[k] * tau - p)
            / (p * tau);
        cfs[k] = cf;
        gbasis[k] = gb;
        nbasis[k] = nb;
        irrs[k] = irr;
        f_conv[k] = (p - carry) / cf;
    }
    let ctd_irr = evaluate_fabozzi_treasury_futures_ctd_and_switch_option_smax(irrs[0], irrs[1]);
    let ctd_bnoc =
        evaluate_fabozzi_treasury_futures_ctd_and_switch_option_smin(nbasis[0], nbasis[1]);
    let dv0 = spec.bond_modified_durations[0] * spec.bond_clean_prices[0] / cfs[0];
    let dv1 = spec.bond_modified_durations[1] * spec.bond_clean_prices[1] / cfs[1];
    let d_dv = dv1 - dv0;
    let sigma_s =
        ((d_dv * d_dv + T::from_f64(1e-6)) * spec.yield_volatility * spec.yield_volatility * tau)
            .sqrt();
    let diff_f = f_conv[1] - f_conv[0];
    let d = -((diff_f * diff_f + T::from_f64(1e-12)).sqrt()) / sigma_s;
    let switch_opt = (-spec.repo_rate * tau).exp()
        * (sigma_s * norm_pdf(d) + d * sigma_s * norm_cdf(d)).max_val(T::from_f64(1e-8));
    let min_conv =
        evaluate_fabozzi_treasury_futures_ctd_and_switch_option_smin(f_conv[0], f_conv[1]);
    FabozziTreasuryFuturesCtdSwitchReport {
        conversion_factors: cfs,
        gross_basis: gbasis,
        net_basis_bnoc: nbasis,
        implied_repo_rates: irrs,
        ctd_implied_repo_rate: ctd_irr,
        ctd_net_basis_bnoc: ctd_bnoc,
        quality_switch_option_value: switch_opt,
        switch_adjusted_theoretical_futures: min_conv - switch_opt,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AyacheForsythVetzalConvertibleSpec<T: Real = f64> {
    pub spot_price: T,
    pub bond_par: T,
    pub coupon_rate: T,
    pub conversion_ratio: T,
    pub maturity_years: T,
    pub risk_free_rate: T,
    pub dividend_yield: T,
    pub equity_volatility: T,
    pub hazard_rate: T,
    pub bond_recovery_rate: T,
    pub equity_default_jump_loss_eta: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AyacheForsythVetzalConvertibleReport<T: Real = f64> {
    pub tf_cash_only_bond_floor: T,
    pub tf_convertible_fair_value: T,
    pub afv_jump_compensated_equity_drift: T,
    pub afv_expected_default_recovery_pv: T,
    pub afv_survival_continuation_pv: T,
    pub afv_convertible_fair_value: T,
    pub tf_vs_afv_splitting_wedge: T,
}

fn evaluate_fabozzi_treasury_futures_ctd_and_switch_option_bs_call<T: Real>(
    s: T,
    k: T,
    sigma: T,
    r: T,
    q: T,
    t: T,
) -> T {
    let st = sigma * t.sqrt();
    let d1 = ((s / k).ln() + (r - q + T::from_f64(0.5) * sigma * sigma) * t) / st;
    let d2 = d1 - st;
    s * (-q * t).exp() * norm_cdf(d1) - k * (-r * t).exp() * norm_cdf(d2)
}

pub fn evaluate_ayache_forsyth_vetzal_default_coupled_cb<T: Real>(
    spec: &AyacheForsythVetzalConvertibleSpec<T>,
) -> AyacheForsythVetzalConvertibleReport<T> {
    let sc = (T::one() - spec.bond_recovery_rate) * spec.hazard_rate;
    let rc = spec.risk_free_rate + sc;
    let t = spec.maturity_years.max_val(T::from_f64(1e-6));
    let df_rc = (-rc * t).exp();
    let b_tf = spec.bond_par * df_rc + spec.coupon_rate * spec.bond_par * annuity(rc, t);
    let k_tf = b_tf / spec.conversion_ratio;
    let v_tf = b_tf
        + spec.conversion_ratio
            * evaluate_fabozzi_treasury_futures_ctd_and_switch_option_bs_call(
                spec.spot_price,
                k_tf,
                spec.equity_volatility,
                spec.risk_free_rate,
                spec.dividend_yield,
                t,
            );
    let drift_afv = spec.risk_free_rate - spec.dividend_yield
        + spec.hazard_rate * spec.equity_default_jump_loss_eta;
    let q_afv = spec.dividend_yield - spec.hazard_rate * spec.equity_default_jump_loss_eta;
    let r_rf = spec.risk_free_rate;
    let df_rf = (-r_rf * t).exp();
    let b_rf = spec.bond_par * df_rf + spec.coupon_rate * spec.bond_par * annuity(r_rf, t);
    let surv = (-spec.hazard_rate * t).exp()
        * (b_rf
            + spec.conversion_ratio
                * evaluate_fabozzi_treasury_futures_ctd_and_switch_option_bs_call(
                    spec.spot_price,
                    b_rf / spec.conversion_ratio,
                    spec.equity_volatility,
                    spec.risk_free_rate,
                    q_afv,
                    t,
                ));
    let rl = spec.risk_free_rate + spec.hazard_rate;
    let def_claim = evaluate_fabozzi_treasury_futures_ctd_and_switch_option_smax(
        spec.bond_recovery_rate * spec.bond_par,
        spec.conversion_ratio * (T::one() - spec.equity_default_jump_loss_eta) * spec.spot_price,
    );
    let rec_pv = spec.hazard_rate * annuity(rl, t) * def_claim;
    let v_afv = surv + rec_pv;
    let wedge_diff = v_afv - v_tf;
    AyacheForsythVetzalConvertibleReport {
        tf_cash_only_bond_floor: b_tf,
        tf_convertible_fair_value: v_tf,
        afv_jump_compensated_equity_drift: drift_afv,
        afv_expected_default_recovery_pv: rec_pv,
        afv_survival_continuation_pv: surv,
        afv_convertible_fair_value: v_afv,
        tf_vs_afv_splitting_wedge: (wedge_diff * wedge_diff + T::from_f64(1e-24)).sqrt(),
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FabozziCallablePutableOasSpec<T: Real = f64> {
    pub initial_short_rate: T,
    pub rate_drift_per_year: T,
    pub short_rate_vol: T,
    pub oas_spread: T,
    pub coupon_rate: T,
    pub call_strike_price: T,
    pub put_strike_price: T,
    pub maturity_years: T,
    pub yield_shift_dy: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FabozziCallablePutableOasReport<T: Real = f64> {
    pub straight_bond_fair_value: T,
    pub callable_bond_fair_value: T,
    pub putable_bond_fair_value: T,
    pub embedded_call_option_value: T,
    pub embedded_put_option_value: T,
    pub embedded_option_identity_error: T,
    pub straight_effective_duration: T,
    pub callable_effective_duration: T,
    pub straight_effective_convexity: T,
    pub callable_effective_convexity: T,
}

fn evaluate_fabozzi_callable_putable_oas_and_convexity_price_trees_shifted<T: Real>(
    spec: &FabozziCallablePutableOasSpec<T>,
    shift: T,
    node_multipliers: &[[T; 3]; 3],
) -> (T, T, T) {
    let dt = spec.maturity_years.max_val(T::from_f64(1e-6)) / T::from_f64(3.0);
    let par = T::from_f64(100.0);
    let cpn = par * spec.coupon_rate * dt;
    let term_payoff = par + cpn;
    let mut vs = [term_payoff; 4];
    let mut vc = [term_payoff; 4];
    let mut vp = [term_payoff; 4];
    let half = T::from_f64(0.5);

    for step in (0..3).rev() {
        let t_f = T::from_f64(step as f64);
        for j in 0..=step {
            let r_node = (spec.initial_short_rate + t_f * spec.rate_drift_per_year)
                * node_multipliers[step][j]
                + spec.oas_spread
                + shift;
            let df = (-r_node * dt).exp();
            let cont_s = df * half * (vs[j + 1] + vs[j]);
            let cont_c = df * half * (vc[j + 1] + vc[j]);
            let cont_p = df * half * (vp[j + 1] + vp[j]);
            if step > 0 {
                vs[j] = cont_s + cpn;
                vc[j] = evaluate_fabozzi_treasury_futures_ctd_and_switch_option_smin(
                    cont_c,
                    spec.call_strike_price,
                ) + cpn;
                vp[j] = evaluate_fabozzi_treasury_futures_ctd_and_switch_option_smax(
                    cont_p,
                    spec.put_strike_price,
                ) + cpn;
            } else {
                vs[j] = cont_s;
                vc[j] = cont_c;
                vp[j] = cont_p;
            }
        }
    }
    (vs[0], vc[0], vp[0])
}

pub fn evaluate_fabozzi_callable_putable_oas_and_convexity<T: Real>(
    spec: &FabozziCallablePutableOasSpec<T>,
) -> FabozziCallablePutableOasReport<T> {
    let dy = spec.yield_shift_dy.max_val(T::from_f64(1e-5));
    let dt = spec.maturity_years.max_val(T::from_f64(1e-6)) / T::from_f64(3.0);
    let sig_dt = spec.short_rate_vol * dt.sqrt();
    let mut node_multipliers = [[T::one(); 3]; 3];
    for (step, row) in node_multipliers.iter_mut().enumerate() {
        for (j, multiplier) in row.iter_mut().enumerate().take(step + 1) {
            let two_j_minus_t = T::from_f64((2 * j as i32 - step as i32) as f64);
            *multiplier = (two_j_minus_t * sig_dt).exp();
        }
    }
    let (vs_0, vc_0, vp_0) =
        evaluate_fabozzi_callable_putable_oas_and_convexity_price_trees_shifted(
            spec,
            T::zero(),
            &node_multipliers,
        );
    let (vs_up, vc_up, _) = evaluate_fabozzi_callable_putable_oas_and_convexity_price_trees_shifted(
        spec,
        dy,
        &node_multipliers,
    );
    let (vs_dn, vc_dn, _) = evaluate_fabozzi_callable_putable_oas_and_convexity_price_trees_shifted(
        spec,
        -dy,
        &node_multipliers,
    );

    let call_val = vs_0 - vc_0;
    let put_val = vp_0 - vs_0;
    let diff = (vc_0 + call_val) - (vp_0 - put_val);
    let id_err = (diff * diff + T::from_f64(1e-30)).sqrt();

    let two = T::from_f64(2.0);
    let d_eff_s = (vs_dn - vs_up) / (two * vs_0 * dy);
    let d_eff_c = (vc_dn - vc_up) / (two * vc_0 * dy);
    let c_eff_s = (vs_up + vs_dn - two * vs_0) / (vs_0 * dy * dy);
    let c_eff_c = (vc_up + vc_dn - two * vc_0) / (vc_0 * dy * dy);

    FabozziCallablePutableOasReport {
        straight_bond_fair_value: vs_0,
        callable_bond_fair_value: vc_0,
        putable_bond_fair_value: vp_0,
        embedded_call_option_value: call_val,
        embedded_put_option_value: put_val,
        embedded_option_identity_error: id_err,
        straight_effective_duration: d_eff_s,
        callable_effective_duration: d_eff_c,
        straight_effective_convexity: c_eff_s,
        callable_effective_convexity: c_eff_c,
    }
}
// Fabozzi (2021) & Tuckman (2011) Collared Floating-Rate Note (`FRN`) Discount Margin (`DM`),
// Spread Duration vs. Rate Duration & Option-Adjusted Discount Margin (`OADM`) Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FabozziCollaredFrnDiscountMarginSpec<T: Real = f64> {
    pub par_face: T,
    pub index_rate_r: T,
    pub quoted_margin_qm: T,
    pub discount_margin_dm: T,
    pub cap_strike: T,
    pub floor_strike: T,
    pub rate_normal_vol_sigma: T,
    pub time_to_next_reset_tau1: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FabozziCollaredFrnDiscountMarginReport<T: Real = f64> {
    pub straight_frn_price: T,
    pub par_reset_identity_error: T,
    pub embedded_cap_pv: T,
    pub embedded_floor_pv: T,
    pub collared_frn_price: T,
    pub spread_duration_dm: T,
    pub interest_rate_duration: T,
    pub option_adjusted_discount_margin_oadm: T,
}

fn evaluate_fabozzi_collared_frn_discount_margin_bachelier_caplet<T: Real>(
    fwd: T,
    strike: T,
    std: T,
    is_cap: bool,
) -> T {
    let s = std.max_val(T::from_f64(1e-8));
    let diff = if is_cap { fwd - strike } else { strike - fwd };
    let d = diff / s;
    diff * norm_cdf(d) + s * norm_pdf(d)
}

fn evaluate_fabozzi_collared_frn_discount_margin_straight_frn_pv<T: Real>(
    par: T,
    r: T,
    qm: T,
    dm: T,
    tau1: T,
) -> T {
    let n = 4usize;
    let mut pv = T::zero();
    let c_rate = r + qm;
    let disc_rate = (r + dm).max_val(T::from_f64(1e-4));
    let one_plus_disc = T::one() + disc_rate;
    let inv_one_plus_disc = T::one() / one_plus_disc;
    let mut df = one_plus_disc.pow(-tau1);
    for k in 1..=n {
        let accrual = if k == 1 { tau1 } else { T::one() };
        let cf = if k == n {
            par * (T::one() + c_rate * accrual)
        } else {
            par * c_rate * accrual
        };
        pv += cf * df;
        df *= inv_one_plus_disc;
    }
    pv
}

pub fn evaluate_fabozzi_collared_frn_discount_margin<T: Real>(
    spec: &FabozziCollaredFrnDiscountMarginSpec<T>,
) -> FabozziCollaredFrnDiscountMarginReport<T> {
    let par = spec.par_face;
    let r = spec.index_rate_r;
    let qm = spec.quoted_margin_qm;
    let dm = spec.discount_margin_dm;
    let tau1 = spec.time_to_next_reset_tau1.max_val(T::from_f64(0.01));

    let v_straight =
        evaluate_fabozzi_collared_frn_discount_margin_straight_frn_pv(par, r, qm, dm, tau1);
    // Exact Fabozzi/Tuckman FRN par-reset identity: at reset (tau1 = 1) with DM == QM, V == Par!
    let v_par_check =
        evaluate_fabozzi_collared_frn_discount_margin_straight_frn_pv(par, r, qm, qm, T::one());
    let par_err = (v_par_check - par).abs();

    let fwd_coupon = r + qm;
    let disc_rate = (r + dm).max_val(T::from_f64(1e-4));
    let mut cap_pv = T::zero();
    let mut floor_pv = T::zero();
    let mut risky_dv01 = T::zero();
    let one_plus_disc = T::one() + disc_rate;
    let inv_one_plus_disc = T::one() / one_plus_disc;
    let mut df = one_plus_disc.pow(-tau1);

    for k in 1..=4usize {
        let tk = tau1 + T::from_f64((k - 1) as f64);
        let std = spec.rate_normal_vol_sigma * tk.sqrt();
        let par_df = par * df;
        cap_pv += par_df
            * evaluate_fabozzi_collared_frn_discount_margin_bachelier_caplet(
                fwd_coupon,
                spec.cap_strike,
                std,
                true,
            );
        floor_pv += par_df
            * evaluate_fabozzi_collared_frn_discount_margin_bachelier_caplet(
                fwd_coupon,
                spec.floor_strike,
                std,
                false,
            );
        risky_dv01 += par_df;
        df *= inv_one_plus_disc;
    }

    // Collared FRN = Straight FRN + Long Floor - Short Cap:
    let v_collared = v_straight + floor_pv - cap_pv;

    // Analytical spread duration (w.r.t. DM) vs. interest-rate duration (w.r.t. parallel index shift):
    let bump = T::from_f64(1e-4);
    let two_bump_v = T::from_f64(2.0) * bump * v_straight;
    let sd_dm = (evaluate_fabozzi_collared_frn_discount_margin_straight_frn_pv(
        par,
        r,
        qm,
        dm - bump,
        tau1,
    ) - evaluate_fabozzi_collared_frn_discount_margin_straight_frn_pv(
        par,
        r,
        qm,
        dm + bump,
        tau1,
    )) / two_bump_v;
    let ir_dur = (evaluate_fabozzi_collared_frn_discount_margin_straight_frn_pv(
        par,
        r - bump,
        qm,
        dm,
        tau1,
    ) - evaluate_fabozzi_collared_frn_discount_margin_straight_frn_pv(
        par,
        r + bump,
        qm,
        dm,
        tau1,
    )) / two_bump_v;

    // Option-Adjusted Discount Margin (OADM):
    let oadm = dm + (floor_pv - cap_pv) / risky_dv01.max_val(T::from_f64(1e-6));

    FabozziCollaredFrnDiscountMarginReport {
        straight_frn_price: v_straight,
        par_reset_identity_error: par_err,
        embedded_cap_pv: cap_pv,
        embedded_floor_pv: floor_pv,
        collared_frn_price: v_collared,
        spread_duration_dm: sd_dm,
        interest_rate_duration: ir_dur.abs(),
        option_adjusted_discount_margin_oadm: oadm,
    }
}
// Tuckman & Serrat (2011) & Fabozzi (2021) Special Repo Rate (`GC` vs. `Special`),
// TMPG Fail-Penalty Floor & Cheapest-to-Deliver (`CTD`) Implied-Repo Switch Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TuckmanSpecialRepoFailPenaltyCtdSpec<T: Real = f64> {
    pub general_collateral_rate_gc: T,
    pub tmpg_fail_penalty_rate_p: T,
    pub issue_short_demand_ratio_d: T,
    pub lendable_supply_elasticity_k: T,
    pub bond_clean_price: T,
    pub accrued_interest_at_spot: T,
    pub coupon_rate_annual: T,
    pub futures_invoice_price_at_delivery: T,
    pub holding_period_year_frac_tau: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TuckmanSpecialRepoFailPenaltyCtdReport<T: Real = f64> {
    pub equilibrium_special_repo_rate: T,
    pub repo_specialness_spread_bps: T,
    pub tmpg_fail_floor_rate: T,
    pub financing_advantage_pv_per_100: T,
    pub implied_repo_rate_irr: T,
    pub net_basis_after_specialness: T,
    pub fail_probability_index: T,
}

pub fn evaluate_tuckman_special_repo_fail_penalty_ctd<T: Real>(
    spec: &TuckmanSpecialRepoFailPenaltyCtdSpec<T>,
) -> TuckmanSpecialRepoFailPenaltyCtdReport<T> {
    let gc = spec.general_collateral_rate_gc;
    let pen = spec.tmpg_fail_penalty_rate_p.max_val(T::from_f64(0.01));
    let tau = spec.holding_period_year_frac_tau.max_val(T::from_f64(0.01));

    // TMPG fail floor rate = -penalty (or GC - penalty in scarcity equilibrium):
    let fail_floor = gc - pen;
    let scarcity = (spec.issue_short_demand_ratio_d
        * spec.lendable_supply_elasticity_k.max_val(T::from_f64(0.01)))
    .max_val(T::zero());
    let fail_prob = T::one() - (-scarcity).exp();

    // Equilibrium special repo rate interpolates smoothly between GC and the TMPG fail floor:
    let special_rate = gc - pen * fail_prob;
    let specialness_bps = (gc - special_rate) * T::from_f64(1e4);

    let dirty_spot = (spec.bond_clean_price + spec.accrued_interest_at_spot).max_val(T::one());
    let fin_adv_pv = dirty_spot * (gc - special_rate) * tau;

    // Implied repo rate (IRR) from cash-and-carry to futures delivery:
    let carry_coupon = T::from_f64(100.0) * spec.coupon_rate_annual * tau;
    let proceeds = spec.futures_invoice_price_at_delivery + carry_coupon;
    let irr = ((proceeds - dirty_spot) / dirty_spot) / tau;

    // Net basis = DirtySpot * (1 + r_special * tau) - CarryCoupon - InvoicePrice:
    let net_basis = dirty_spot * (T::one() + special_rate * tau)
        - carry_coupon
        - spec.futures_invoice_price_at_delivery;

    TuckmanSpecialRepoFailPenaltyCtdReport {
        equilibrium_special_repo_rate: special_rate,
        repo_specialness_spread_bps: specialness_bps,
        tmpg_fail_floor_rate: fail_floor,
        financing_advantage_pv_per_100: fin_adv_pv,
        implied_repo_rate_irr: irr,
        net_basis_after_specialness: net_basis,
        fail_probability_index: fail_prob,
    }
}
// Fabozzi (2012) & Kalotay–Dorigan Tax-Exempt Callable Municipal Bond Yield-to-Worst
// (`YTW`), Refunding Efficiency & Implied Marginal Tax-Rate (`Muni/UST`) Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FabozziCallableMuniYtwRefundingSpec<T: Real = f64> {
    pub tax_exempt_coupon_rate_c: T,
    pub muni_mmd_benchmark_yield_ym: T,
    pub treasury_yield_y_ust: T,
    pub statutory_marginal_tax_rate_tau: T,
    pub call_protection_years_tc: T,
    pub final_maturity_years_t: T,
    pub call_price_par: T,
    pub muni_yield_volatility_sigma: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FabozziCallableMuniYtwRefundingReport<T: Real = f64> {
    pub option_free_muni_bond_price: T,
    pub embedded_refunding_call_value: T,
    pub callable_muni_market_price: T,
    pub yield_to_call_ytc: T,
    pub yield_to_maturity_ytm: T,
    pub smooth_yield_to_worst_ytw: T,
    pub muni_to_treasury_yield_ratio: T,
    pub implied_breakeven_marginal_tax_rate: T,
    pub kalotay_refunding_efficiency: T,
}

fn evaluate_fabozzi_callable_muni_ytw_refunding_bond_pv_and_dpv_cont<T: Real>(
    c: T,
    y: T,
    mat: T,
    par: T,
) -> (T, T) {
    let r = y.max_val(T::from_f64(1e-4));
    let df = (-r * mat).exp();
    let ann = (T::one() - df) / r;
    let pv = par * c * ann + par * df;
    let d_ann = (mat * df - ann) / r;
    let dpv_dy = par * c * d_ann - par * mat * df;
    (pv, dpv_dy)
}

fn evaluate_fabozzi_callable_muni_ytw_refunding_solve_yield_cont<T: Real>(
    c: T,
    target_pv: T,
    mat: T,
    par: T,
    y_init: T,
) -> T {
    let mut y = y_init.max_val(T::from_f64(1e-3));
    for _ in 0..3 {
        let (pv, dpv) =
            evaluate_fabozzi_callable_muni_ytw_refunding_bond_pv_and_dpv_cont(c, y, mat, par);
        let denom = dpv.min_val(T::from_f64(-1e-4));
        y = (y - (pv - target_pv) / denom).max_val(T::from_f64(1e-3));
    }
    y
}

pub fn evaluate_fabozzi_callable_muni_ytw_refunding<T: Real>(
    spec: &FabozziCallableMuniYtwRefundingSpec<T>,
) -> FabozziCallableMuniYtwRefundingReport<T> {
    let c = spec.tax_exempt_coupon_rate_c.max_val(T::from_f64(0.005));
    let ym = spec.muni_mmd_benchmark_yield_ym.max_val(T::from_f64(0.005));
    let y_ust = spec.treasury_yield_y_ust.max_val(T::from_f64(0.005));
    let tau_tax = spec
        .statutory_marginal_tax_rate_tau
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.60));
    let tc = spec.call_protection_years_tc.max_val(T::from_f64(0.5));
    let t_mat = spec.final_maturity_years_t.max_val(tc + T::from_f64(1.0));
    let par = spec.call_price_par.max_val(T::from_f64(50.0));
    let sig = spec.muni_yield_volatility_sigma.max_val(T::from_f64(0.02));

    // After-tax Treasury rate vs Muni rate wedge:
    let after_tax_ust = y_ust * (T::one() - tau_tax);
    let tax_exempt_disc = T::from_f64(0.75) * ym + T::from_f64(0.25) * after_tax_ust;

    let (p_opt_free, _) = evaluate_fabozzi_callable_muni_ytw_refunding_bond_pv_and_dpv_cont(
        c,
        tax_exempt_disc,
        t_mat,
        par,
    );

    // Forward bond value and exact forward modified duration at call date tc over remaining life (t_mat - tc):
    let rem_tenor = t_mat - tc;
    let (fwd_bond_tc, d_fwd_dy) = evaluate_fabozzi_callable_muni_ytw_refunding_bond_pv_and_dpv_cont(
        c,
        tax_exempt_disc,
        rem_tenor,
        par,
    );
    let fwd_mod_dur = (-d_fwd_dy) / fwd_bond_tc.max_val(T::from_f64(1e-4));
    let df_tc = (-tax_exempt_disc * tc).exp();

    // Black-76 swaption/bond-option on forward municipal bond at tc using exact duration mapping:
    let price_vol = sig * tax_exempt_disc * fwd_mod_dur;
    let std_b = (price_vol * tc.sqrt()).max_val(T::from_f64(1e-4));
    let d1 = ((fwd_bond_tc / par).ln() + T::from_f64(0.5) * std_b * std_b) / std_b;
    let d2 = d1 - std_b;
    let call_val = df_tc * (fwd_bond_tc * norm_cdf(d1) - par * norm_cdf(d2));
    let p_callable = p_opt_free - call_val;

    // Exact continuous-compounding YTC (over tc) and YTM (over t_mat) via 3 smooth Newton steps:
    let ann_tc = annuity(tax_exempt_disc, tc);
    let ann_tm = annuity(tax_exempt_disc, t_mat);
    let ytc_init = c - (p_callable - par) / (par * ann_tc);
    let ytm_init = c - (p_callable - par) / (par * ann_tm);
    let ytc = evaluate_fabozzi_callable_muni_ytw_refunding_solve_yield_cont(
        c, p_callable, tc, par, ytc_init,
    );
    let ytm = evaluate_fabozzi_callable_muni_ytw_refunding_solve_yield_cont(
        c, p_callable, t_mat, par, ytm_init,
    );

    let eps = T::from_f64(1e-4);
    let diff_y = ytc - ytm;
    let ytw = T::from_f64(0.5) * (ytc + ytm - (diff_y * diff_y + eps * eps).sqrt());

    let muni_ust_ratio = ytw / y_ust;
    let implied_tax_rate = T::one() - muni_ust_ratio;

    let diff_ref = fwd_bond_tc - par;
    let intrinsic_ref_savings =
        df_tc * T::from_f64(0.5) * (diff_ref + (diff_ref * diff_ref + eps * eps).sqrt());
    let kalotay_eff = intrinsic_ref_savings / call_val.max_val(T::from_f64(1e-4));

    FabozziCallableMuniYtwRefundingReport {
        option_free_muni_bond_price: p_opt_free,
        embedded_refunding_call_value: call_val,
        callable_muni_market_price: p_callable,
        yield_to_call_ytc: ytc,
        yield_to_maturity_ytm: ytm,
        smooth_yield_to_worst_ytw: ytw,
        muni_to_treasury_yield_ratio: muni_ust_ratio,
        implied_breakeven_marginal_tax_rate: implied_tax_rate,
        kalotay_refunding_efficiency: kalotay_eff,
    }
}
// Tuckman & Serrat (2012, Fixed Income Securities, 3rd ed., Ch. 4-5) & Fabozzi (2021)
// Par-Spot-Forward Roll-Down Horizon Return, Carry-Convexity Pickup & Breakeven Yield Widening Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TuckmanRolldownHorizonReturnSpec<T: Real = f64> {
    pub initial_maturity_years_t: T,
    pub holding_horizon_years_dt: T,
    pub current_bond_yield_y_t: T,
    pub rolled_maturity_yield_y_t_minus_dt: T,
    pub short_financing_rate_r_dt: T,
    pub annual_coupon_rate_c: T,
    pub modified_duration_at_horizon_d_mod: T,
    pub convexity_at_horizon_conv: T,
    pub expected_parallel_shift_bps: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TuckmanRolldownHorizonReturnReport<T: Real = f64> {
    pub implied_forward_rate_f_dt_t: T,
    pub annualized_rolldown_yield_pickup_bps: T,
    pub rolldown_price_appreciation_pct: T,
    pub convexity_return_pickup_pct: T,
    pub horizon_expected_excess_return_pct: T,
    pub breakeven_yield_widening_bps: T,
}

pub fn evaluate_tuckman_par_spot_forward_rolldown_horizon_return<T: Real>(
    spec: &TuckmanRolldownHorizonReturnSpec<T>,
) -> TuckmanRolldownHorizonReturnReport<T> {
    let t = spec.initial_maturity_years_t.max_val(T::from_f64(1.0));
    let dt = spec
        .holding_horizon_years_dt
        .max_val(T::from_f64(0.05))
        .min_val(t - T::from_f64(0.25));
    let y_t = spec.current_bond_yield_y_t;
    let y_roll = spec.rolled_maturity_yield_y_t_minus_dt;
    let r_fin = spec.short_financing_rate_r_dt;
    let c = spec.annual_coupon_rate_c;
    let d_mod = spec
        .modified_duration_at_horizon_d_mod
        .max_val(T::from_f64(0.25));
    let conv = spec.convexity_at_horizon_conv.max_val(T::zero());
    let dy_view = spec.expected_parallel_shift_bps * T::from_f64(1e-4);

    let rem_t = (t - dt).max_val(T::from_f64(0.25));
    let f_impl = (y_t * t - r_fin * dt) / rem_t;

    let rolldown_dy = y_t - y_roll;
    let rolldown_bps = rolldown_dy * T::from_f64(10_000.0);
    let rolldown_price_pct = d_mod * rolldown_dy * T::from_f64(100.0);

    let dy_total = (y_roll - y_t) + dy_view;
    let conv_pct = T::from_f64(0.5) * conv * dy_total * dy_total * T::from_f64(100.0);

    let y_safe = y_t.max_val(T::from_f64(1e-4));
    let ann_t = annuity(y_safe, t);
    let ann_rem = annuity(y_safe, rem_t);
    let p_0 = T::one() + (c - y_t) * ann_t;
    let p_const_y = T::one() + (c - y_t) * ann_rem;
    let carry_excess = (c * dt + (p_const_y - p_0)) / p_0 - r_fin * dt;
    let total_excess_pct = (carry_excess - d_mod * dy_total
        + T::from_f64(0.5) * conv * dy_total * dy_total)
        * T::from_f64(100.0);

    let breakeven_bps = ((carry_excess + d_mod * rolldown_dy) / d_mod) * T::from_f64(10_000.0);

    TuckmanRolldownHorizonReturnReport {
        implied_forward_rate_f_dt_t: f_impl,
        annualized_rolldown_yield_pickup_bps: rolldown_bps,
        rolldown_price_appreciation_pct: rolldown_price_pct,
        convexity_return_pickup_pct: conv_pct,
        horizon_expected_excess_return_pct: total_excess_pct,
        breakeven_yield_widening_bps: breakeven_bps,
    }
}
// Kalotay, Williams & Fabozzi (1993, Financial Analysts Journal 49(3), "A Model for
// Valuing Bonds and Embedded Options"), Kalotay, Yang & Fabozzi (2007, J. Fixed Income),
// & Fabozzi (2021, The Handbook of Fixed Income Securities, 9th ed., Ch. 16 & 40)
// Callable Bond Refunding NPV, Forfeited Call Time-Value & Refunding Efficiency Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KalotayFabozziRefundingEfficiencySpec<T: Real = f64> {
    pub notional_par_n: T,
    pub existing_coupon_rate_c_old: T,
    pub refunding_market_yield_y_ref: T,
    pub call_strike_price_k_call: T,
    pub refunding_issuance_cost_c_iss: T,
    pub yield_volatility_sigma_y: T,
    pub deferral_option_horizon_t_c: T,
    pub remaining_maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KalotayFabozziRefundingEfficiencyReport<T: Real = f64> {
    pub pv_gross_interest_savings: T,
    pub net_present_value_refunding_savings: T,
    pub forfeited_waiting_option_time_value: T,
    pub total_embedded_refunding_call_value: T,
    pub kalotay_refunding_efficiency_ratio: T,
    pub breakeven_refunding_yield_rate: T,
}

pub fn evaluate_kalotay_fabozzi_callable_bond_refunding_efficiency<T: Real>(
    spec: &KalotayFabozziRefundingEfficiencySpec<T>,
) -> KalotayFabozziRefundingEfficiencyReport<T> {
    let par = spec.notional_par_n.max_val(T::from_f64(1.0));
    let c_old = spec.existing_coupon_rate_c_old.max_val(T::from_f64(0.005));
    let y_ref = spec
        .refunding_market_yield_y_ref
        .max_val(T::from_f64(0.002));
    let k_call = spec.call_strike_price_k_call.max_val(par);
    let c_iss = spec.refunding_issuance_cost_c_iss.max_val(T::from_f64(0.0));
    let sig_y = spec.yield_volatility_sigma_y.max_val(T::from_f64(0.02));
    let t_c = spec.deferral_option_horizon_t_c.max_val(T::from_f64(0.25));
    let t_mat = spec
        .remaining_maturity_years_t
        .max_val(t_c + T::from_f64(1.0));

    let coupon_annuity = annuity(y_ref, t_mat);
    let gross_savings = par * (c_old - y_ref) * coupon_annuity;
    let call_prem_and_cost = (k_call - par) + c_iss;
    let npv_savings = gross_savings - call_prem_and_cost;

    // Black-76 receiver swaption / bond call value over deferral window t_c on remaining tail (t_mat - t_c):
    let tail_t = t_mat - t_c;
    let tail_ann = annuity(y_ref, tail_t);
    let k_yield = (c_old - call_prem_and_cost / (par * tail_ann)).max_val(T::from_f64(0.002));
    let sqrt_tc = t_c.sqrt();
    let std_y = sig_y * sqrt_tc;
    let d1 = ((k_yield / y_ref).ln() + T::from_f64(0.5) * sig_y * sig_y * t_c) / std_y;
    let d2 = d1 - std_y;

    let df_tc = (-y_ref * t_c).exp();
    // By Black-76 put-call parity, the pure extrinsic waiting time value over t_c on the
    // remaining tail (t_mat - t_c) is strictly positive:
    // V_rec(k_yield, y_ref) - Intrinsic_fwd = df_tc * Par * A_tail * (y_ref * N(-d2) - k_yield * N(-d1)) > 0
    let time_val = df_tc * par * tail_ann * (y_ref * norm_cdf(-d2) - k_yield * norm_cdf(-d1));
    let total_opt_val = npv_savings + time_val;

    let eff_ratio = npv_savings / total_opt_val.max_val(T::from_f64(1e-4));
    let breakeven_y = c_old - call_prem_and_cost / (par * coupon_annuity);

    KalotayFabozziRefundingEfficiencyReport {
        pv_gross_interest_savings: gross_savings,
        net_present_value_refunding_savings: npv_savings,
        forfeited_waiting_option_time_value: time_val,
        total_embedded_refunding_call_value: total_opt_val,
        kalotay_refunding_efficiency_ratio: eff_ratio,
        breakeven_refunding_yield_rate: breakeven_y,
    }
}
/// Specification for the Black–Derman–Toy (1990) lognormal short-rate lattice callable bond pricer.
///
/// Reference: Black, Derman & Toy (1990, *Financial Analysts Journal* 46(1), "A One-Factor Model
/// of Interest Rates and Its Application to Treasury Bond Options"), Tuckman & Serrat (2022, Ch. 11).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlackDermanToyCallableBondSpec<T: Real> {
    /// Bond par value $F_{\text{par}}$.
    pub par_value: T,
    /// Annualized coupon rate $c$.
    pub coupon_rate_c: T,
    /// Initial short-rate median level $r_0$.
    pub initial_short_rate_r0: T,
    /// Term structure drift slope $s_{\text{slope}}$ per year.
    pub term_slope_s: T,
    /// Lognormal short-rate volatility $\sigma_r$.
    pub short_rate_log_vol_sigma: T,
    /// Option-Adjusted Spread (OAS) $s_{\text{oas}}$.
    pub option_adjusted_spread_oas: T,
    /// Issuer call price $K_{\text{call}}$.
    pub call_price_k: T,
    /// Maturity $T$ (in years).
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_black_derman_toy_lognormal_short_rate_callable_bond`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlackDermanToyCallableBondAnalytics<T: Real> {
    /// Option-free straight bond price on the BDT lattice.
    pub straight_bond_price: T,
    /// Callable bond price on the BDT lattice with smooth call exercise.
    pub bdt_callable_bond_price: T,
    /// Embedded issuer call option value $V_{\text{call}} = B_{\text{straight}} - B_{\text{callable}}$.
    pub embedded_call_option_value: T,
    /// Effective BDT lattice rate sensitivity (modified duration proxy).
    pub effective_callable_duration: T,
}

/// Evaluates an option-free and callable bond on a 4-step recombining Black–Derman–Toy (1990)
/// lognormal short-rate binomial tree with $N = 4$ discounted period coupons.
pub fn evaluate_black_derman_toy_lognormal_short_rate_callable_bond<T: Real>(
    spec: &BlackDermanToyCallableBondSpec<T>,
) -> BlackDermanToyCallableBondAnalytics<T> {
    const STEPS: usize = 4;
    let t_mat = spec.maturity_years_t.max_val(T::from_f64(1e-4));
    let dt = t_mat / T::from_f64(STEPS as f64);
    let sqrt_dt = dt.sqrt();
    let sig = spec.short_rate_log_vol_sigma.max_val(T::from_f64(1e-4));
    let step_coupon = spec.par_value * spec.coupon_rate_c * dt;
    let node_multipliers: [[T; STEPS + 1]; STEPS] = core::array::from_fn(|n| {
        core::array::from_fn(|j| {
            let node_shift = (2 * j as isize - n as isize) as f64;
            (T::from_f64(node_shift) * sig * sqrt_dt).exp()
        })
    });
    let eps = spec.par_value * T::from_f64(0.025);
    let eps2 = eps * eps;

    let eval_tree = |rate_shift: T| -> (T, T) {
        let mut straight = [spec.par_value; STEPS + 1];
        let mut callable = [spec.par_value; STEPS + 1];

        for n in (0..STEPS).rev() {
            let t_n = T::from_f64(n as f64) * dt;
            let median_r = (spec.initial_short_rate_r0 + spec.term_slope_s * t_n + rate_shift)
                .max_val(T::from_f64(1e-4));
            for j in 0..=n {
                let r_nj = median_r * node_multipliers[n][j];
                let df_nj = (-(r_nj + spec.option_adjusted_spread_oas) * dt).exp();

                let s_cont =
                    df_nj * (T::from_f64(0.5) * (straight[j + 1] + straight[j]) + step_coupon);
                straight[j] = s_cont;

                let c_cont =
                    df_nj * (T::from_f64(0.5) * (callable[j + 1] + callable[j]) + step_coupon);
                callable[j] = c_cont - crate::smooth_pos(c_cont - spec.call_price_k, eps2);
            }
        }
        (straight[0], callable[0])
    };

    let (s0, c0) = eval_tree(T::zero());
    let dr = T::from_f64(0.001);
    let (_s_up, c_up) = eval_tree(dr);
    let (_s_dn, c_dn) = eval_tree(-dr);
    let eff_dur = (c_dn - c_up) / (T::from_f64(2.0) * dr * c0.max_val(T::from_f64(1.0)));

    BlackDermanToyCallableBondAnalytics {
        straight_bond_price: s0,
        bdt_callable_bond_price: c0,
        embedded_call_option_value: s0 - c0,
        effective_callable_duration: eff_dur,
    }
}
/// Specification for the Tuckman & Serrat (2022, Ch. 19) / Fabozzi (2021, Ch. 16)
/// corporate bond with a make-whole call provision and a late-stage par-call window.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TuckmanMakeWholeCallableBondSpec<T: Real> {
    /// Bond par face value $F > 0$.
    pub par_value_f: T,
    /// Annual contractual coupon rate $c > 0$.
    pub coupon_rate_c: T,
    /// Benchmark risk-free Treasury yield $y_{\text{tsy}}$.
    pub treasury_benchmark_yield_y: T,
    /// Issuer corporate credit spread $s_{\text{corp}} > 0$ over Treasury.
    pub issuer_credit_spread_s_corp: T,
    /// Contractual make-whole discount spread $s_{\text{mw}} > 0$ over Treasury.
    pub make_whole_treasury_spread_s_mw: T,
    /// Normal volatility $\sigma_s > 0$ of the issuer's credit spread.
    pub credit_spread_volatility_sigma_s: T,
    /// Normal volatility $\sigma_y > 0$ of the benchmark Treasury yield.
    pub treasury_yield_volatility_sigma_y: T,
    /// Make-whole evaluation horizon $T_{\text{mw}} > 0$ (years).
    pub make_whole_horizon_t_mw: T,
    /// Par-call window start date $T_{\text{par}} > T_{\text{mw}}$ (years).
    pub par_call_window_start_t_par: T,
    /// Final stated bond maturity $T_{\text{mat}} > T_{\text{par}}$ (years).
    pub maturity_years_t_mat: T,
}

/// Analytical outputs for the Tuckman corporate make-whole & par-call bond engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TuckmanMakeWholeCallableBondAnalytics<T: Real> {
    /// Straight non-callable corporate bond present value.
    pub straight_corporate_bond_price: T,
    /// Contractual make-whole redemption price at current Treasury yield + $s_{\text{mw}}$.
    pub make_whole_redemption_price: T,
    /// Combined value of the embedded make-whole spread option and late par-call option.
    pub embedded_make_whole_and_par_call_value: T,
    /// Callable corporate bond price (straight bond minus embedded issuer call options).
    pub callable_corporate_bond_price: T,
}

fn tuckman_corporate_make_whole_bond_mod_risky_bond_pv<T: Real>(
    par: T,
    c: T,
    yield_rate: T,
    tau: T,
) -> T {
    let y = yield_rate.max_val(T::from_f64(1e-4));
    let df = (-y * tau).exp();
    let ann = (T::one() - df) / y;
    par * c * ann + par * df
}

/// Evaluates a corporate bond with a make-whole call at $T_{\text{mw}}$ (driven by credit-spread
/// compression below $s_{\text{mw}}$) and a par-call window at $T_{\text{par}}$.
pub fn evaluate_tuckman_corporate_make_whole_and_par_call_bond<T: Real>(
    spec: &TuckmanMakeWholeCallableBondSpec<T>,
) -> TuckmanMakeWholeCallableBondAnalytics<T> {
    let par = spec.par_value_f.max_val(T::from_f64(1.0));
    let t_mat = spec.maturity_years_t_mat.max_val(T::from_f64(0.5));
    let t_par = spec
        .par_call_window_start_t_par
        .max_val(T::from_f64(0.25))
        .min_val(t_mat - T::from_f64(0.1));
    let t_mw = spec
        .make_whole_horizon_t_mw
        .max_val(T::from_f64(0.1))
        .min_val(t_par - T::from_f64(0.1));

    let y_corp = spec.treasury_benchmark_yield_y + spec.issuer_credit_spread_s_corp;
    let y_mw = spec.treasury_benchmark_yield_y + spec.make_whole_treasury_spread_s_mw;

    let straight_pv =
        tuckman_corporate_make_whole_bond_mod_risky_bond_pv(par, spec.coupon_rate_c, y_corp, t_mat);
    let rem_mw = t_mat - t_mw;
    let mw_redemption =
        tuckman_corporate_make_whole_bond_mod_risky_bond_pv(par, spec.coupon_rate_c, y_mw, rem_mw)
            .max_val(par);

    // 1. Make-whole call at T_mw: exercised only if issuer credit spread s_corp(T_mw) compresses below s_mw.
    // Forward bond value at T_mw is sensitivity-scaled by risky duration D_mw * par.
    let dur_mw = annuity(y_corp.max_val(T::from_f64(1e-4)), rem_mw);
    let sig_s = spec
        .credit_spread_volatility_sigma_s
        .max_val(T::from_f64(1e-5));
    let std_s_mw = sig_s * t_mw.sqrt();
    let spread_diff_mw = spec.make_whole_treasury_spread_s_mw - spec.issuer_credit_spread_s_corp;
    let d_mw = spread_diff_mw / std_s_mw;
    let df_mw = (-y_corp * t_mw).exp();
    let mw_call_val =
        df_mw * par * dur_mw * (spread_diff_mw * norm_cdf(d_mw) + std_s_mw * norm_pdf(d_mw));

    // 2. Par-call window at T_par (e.g. 3-6 months prior to maturity): standard call at par F
    // driven by total corporate yield volatility sqrt(sigma_y^2 + sigma_s^2).
    let rem_par = t_mat - t_par;
    let dur_par = annuity(y_corp.max_val(T::from_f64(1e-4)), rem_par);
    let sig_y = spec
        .treasury_yield_volatility_sigma_y
        .max_val(T::from_f64(1e-5));
    let sig_tot = (sig_y * sig_y + sig_s * sig_s).sqrt();
    let std_y_par = sig_tot * t_par.sqrt();
    let yield_in_the_money = spec.coupon_rate_c - y_corp;
    let d_par = yield_in_the_money / std_y_par;
    let df_par = (-y_corp * t_par).exp();
    let par_call_val = df_par
        * par
        * dur_par
        * (yield_in_the_money * norm_cdf(d_par) + std_y_par * norm_pdf(d_par));

    let total_call = mw_call_val + par_call_val;

    TuckmanMakeWholeCallableBondAnalytics {
        straight_corporate_bond_price: straight_pv,
        make_whole_redemption_price: mw_redemption,
        embedded_make_whole_and_par_call_value: total_call,
        callable_corporate_bond_price: straight_pv - total_call,
    }
}
/// Input specification for the Kalotay, Williams & Fabozzi (1993, *FAJ*) lognormal
/// short-rate lattice callable bond valuation and refunding efficiency model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KalotayWilliamsFabozziCallableSpec<T: Real> {
    /// Initial 1-period benchmark short rate $r_0$ (e.g., $0.042$).
    pub initial_short_rate_r0: T,
    /// Annualized short-rate drift $\mu_r$ (e.g., $0.005$).
    pub short_rate_drift_mu: T,
    /// Lognormal short-rate volatility $\sigma_r$ (e.g., $0.18$).
    pub lognormal_short_rate_volatility_sigma: T,
    /// Option-Adjusted Spread (OAS) $s_{\text{OAS}}$ over benchmark short rates (e.g., $0.011$).
    pub option_adjusted_spread_oas: T,
    /// Annual coupon rate $c$ on par $100$ face value (e.g., $0.058$).
    pub coupon_rate_c: T,
    /// Call strike price $K_{\text{call}}$ per $100$ par (e.g., $100.5$).
    pub call_strike_price_k: T,
    /// Refunding issuance transaction cost per $100$ par $c_{\text{ref}}$ (e.g., $0.65$).
    pub refunding_transaction_cost: T,
    /// Lattice period step $\Delta t$ in years (e.g., $1.0$).
    pub step_years_dt: T,
}

/// Analytics returned by [`evaluate_kalotay_williams_fabozzi_callable_bond_refunding_efficiency`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KalotayWilliamsFabozziCallableAnalytics<T: Real> {
    /// Straight (non-callable) option-free bond value per $100$ par.
    pub straight_option_free_bond_value: T,
    /// Callable bond value per $100$ par under OAS discounting.
    pub callable_bond_value: T,
    /// Embedded issuer call option value $V_{\text{str}} - V_{\text{call}}$.
    pub embedded_call_option_value: T,
    /// Kalotay–Williams–Fabozzi net refunding efficiency ratio $\text{PV}(\text{Net Savings}) / V_{\text{opt}}$.
    pub refunding_efficiency_ratio: T,
}

/// Evaluates a 2-period Kalotay, Williams & Fabozzi (1993) lognormal short-rate lattice
/// for a callable corporate/municipal bond, returning the option-free value, callable value,
/// embedded call option value, and net refunding efficiency.
pub fn evaluate_kalotay_williams_fabozzi_callable_bond_refunding_efficiency<T: Real>(
    spec: &KalotayWilliamsFabozziCallableSpec<T>,
) -> KalotayWilliamsFabozziCallableAnalytics<T> {
    let par = T::from_f64(100.0);
    let dt = spec.step_years_dt;
    let sqrt_dt = dt.sqrt();
    let cpn = par * spec.coupon_rate_c * dt;
    let mu_dt = spec.short_rate_drift_mu * dt;
    let sig_sqrt_dt = spec.lognormal_short_rate_volatility_sigma * sqrt_dt;

    // Period-1 lognormal short-rate states r_{1,u} and r_{1,d}
    let r1_u = spec.initial_short_rate_r0 * (mu_dt + sig_sqrt_dt).exp();
    let r1_d = spec.initial_short_rate_r0 * (mu_dt - sig_sqrt_dt).exp();

    let disc0 =
        T::one() / (T::one() + (spec.initial_short_rate_r0 + spec.option_adjusted_spread_oas) * dt);
    let disc1_u = T::one() / (T::one() + (r1_u + spec.option_adjusted_spread_oas) * dt);
    let disc1_d = T::one() / (T::one() + (r1_d + spec.option_adjusted_spread_oas) * dt);

    // Straight ex-coupon continuation values at t = dt
    let v1_u_str = (par + cpn) * disc1_u;
    let v1_d_str = (par + cpn) * disc1_d;

    let half = T::from_f64(0.5);
    let v0_str = disc0 * (cpn + half * (v1_u_str + v1_d_str));

    // Smooth call exercise payoff max(V_1^str - K_call, 0) at t = dt
    let eps_sm = T::from_f64(1e-6);
    let diff_u = v1_u_str - spec.call_strike_price_k;
    let diff_d = v1_d_str - spec.call_strike_price_k;
    let call_intr_u = half * (diff_u + (diff_u * diff_u + eps_sm).sqrt());
    let call_intr_d = half * (diff_d + (diff_d * diff_d + eps_sm).sqrt());

    let v1_u_call = v1_u_str - call_intr_u;
    let v1_d_call = v1_d_str - call_intr_d;
    let v0_call = disc0 * (cpn + half * (v1_u_call + v1_d_call));

    let v_opt = v0_str - v0_call;

    // Net refunding savings after issuance cost c_ref in states where call is exercised
    let net_diff_u = v1_u_str - spec.call_strike_price_k - spec.refunding_transaction_cost;
    let net_diff_d = v1_d_str - spec.call_strike_price_k - spec.refunding_transaction_cost;
    let net_sav_u = half * (net_diff_u + (net_diff_u * net_diff_u + eps_sm).sqrt());
    let net_sav_d = half * (net_diff_d + (net_diff_d * net_diff_d + eps_sm).sqrt());
    let pv_net_savings = disc0 * half * (net_sav_u + net_sav_d);

    let efficiency = pv_net_savings / (v_opt + T::from_f64(1e-8));

    KalotayWilliamsFabozziCallableAnalytics {
        straight_option_free_bond_value: v0_str,
        callable_bond_value: v0_call,
        embedded_call_option_value: v_opt,
        refunding_efficiency_ratio: efficiency,
    }
}
/// Input specification for the Fabozzi (2012, *The Handbook of Fixed Income Securities*,
/// 8th ed., Ch. 38–40) & Tuckman & Serrat (2022, Ch. 19) Option-Adjusted Spread (OAS),
/// effective duration $D_{\text{eff}}$, and negative effective convexity $\text{Conv}_{\text{eff}}$ engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FabozziEffectiveDurationOasSpec<T: Real> {
    /// Benchmark risk-free yield $y_0$ (e.g., $0.042$).
    pub benchmark_yield_y0: T,
    /// Option-Adjusted Spread $\text{OAS}$ over the benchmark curve (e.g., $0.0085$).
    pub option_adjusted_spread_oas: T,
    /// Annual bond coupon rate $c$ per unit par (e.g., $0.056$).
    pub coupon_rate_c: T,
    /// Issuer call price $K_{\text{call}}$ per $100$ par (e.g., $100.5$).
    pub call_price_k: T,
    /// Forward price volatility $\sigma_P$ of the underlying option-free bond at call horizon (e.g., $0.065$).
    pub bond_price_volatility_sigma: T,
    /// Parallel curve shift $\Delta y > 0$ used for effective duration/convexity (e.g., $0.0025$).
    pub parallel_yield_shift_dy: T,
    /// Effective bond maturity $T$ in years (e.g., $5.0$).
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_fabozzi_tuckman_effective_duration_and_convexity_oas`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FabozziEffectiveDurationOasAnalytics<T: Real> {
    /// Option-free corporate bond value $V_{\text{nc}}(y_0 + \text{OAS})$ per $100$ par.
    pub option_free_bond_price: T,
    /// Callable corporate bond value $V_{\text{call}}(y_0 + \text{OAS}) = V_{\text{nc}} - C_{\text{call}}$.
    pub callable_bond_price: T,
    /// Fabozzi–Tuckman effective duration $D_{\text{eff}} = \frac{V_{\text{call}}(-\Delta y) - V_{\text{call}}(+\Delta y)}{2 V_{\text{call}}(0)\Delta y}$.
    pub effective_duration: T,
    /// Fabozzi–Tuckman effective convexity $\text{Conv}_{\text{eff}} = \frac{V_{\text{call}}(-\Delta y) + V_{\text{call}}(+\Delta y) - 2 V_{\text{call}}(0)}{V_{\text{call}}(0)(\Delta y)^2}$.
    pub effective_convexity: T,
}

#[inline]
fn fabozzi_effective_duration_oas_mod_callable_price_at_yield<T: Real>(
    y_tot: T,
    c: T,
    k_call: T,
    t_call: T,
    std_p: T,
    t: T,
) -> (T, T) {
    let par = T::from_f64(100.0);
    let df = (-y_tot * t).exp();
    let annuity = annuity(y_tot, t);
    let v_nc = par * (c * annuity + df);

    // Embedded issuer call option value via Bachelier normal bond-price call at half-maturity
    let df_call = (-y_tot * t_call).exp();
    let diff = v_nc - k_call;
    let z = diff / std_p;
    let call_val = df_call * (diff * norm_cdf(z) + std_p * norm_pdf(z));
    (v_nc, v_nc - call_val)
}

/// Evaluates the Fabozzi (2012, Ch. 38–40) & Tuckman & Serrat (2022, Ch. 19) callable bond
/// price, effective duration $D_{\text{eff}}$, and negative effective convexity $\text{Conv}_{\text{eff}}$
/// holding the Option-Adjusted Spread (OAS) constant across $\pm \Delta y$ curve shifts.
pub fn evaluate_fabozzi_tuckman_effective_duration_and_convexity_oas<T: Real>(
    spec: &FabozziEffectiveDurationOasSpec<T>,
) -> FabozziEffectiveDurationOasAnalytics<T> {
    let y_base = spec.benchmark_yield_y0 + spec.option_adjusted_spread_oas;
    let dy = spec.parallel_yield_shift_dy;
    let c = spec.coupon_rate_c;
    let k_call = spec.call_price_k;
    let sig_p = spec.bond_price_volatility_sigma;
    let t = spec.maturity_years_t;
    let par = T::from_f64(100.0);
    let t_call = T::from_f64(0.5) * t;
    let std_p = par * sig_p * t_call.sqrt();

    let (v_nc_0, v_call_0) = fabozzi_effective_duration_oas_mod_callable_price_at_yield(
        y_base, c, k_call, t_call, std_p, t,
    );
    let (_, v_call_dn) = fabozzi_effective_duration_oas_mod_callable_price_at_yield(
        y_base - dy,
        c,
        k_call,
        t_call,
        std_p,
        t,
    );
    let (_, v_call_up) = fabozzi_effective_duration_oas_mod_callable_price_at_yield(
        y_base + dy,
        c,
        k_call,
        t_call,
        std_p,
        t,
    );

    let eff_dur = (v_call_dn - v_call_up) / (T::from_f64(2.0) * v_call_0 * dy);
    let eff_conv = (v_call_dn + v_call_up - T::from_f64(2.0) * v_call_0) / (v_call_0 * dy * dy);

    FabozziEffectiveDurationOasAnalytics {
        option_free_bond_price: v_nc_0,
        callable_bond_price: v_call_0,
        effective_duration: eff_dur,
        effective_convexity: eff_conv,
    }
}
/// Input specification for the Duffie (1996, *Journal of Finance* 51(2), *"Special Repo Rates"*)
/// & Krishnamurthy (2002, *Journal of Financial Economics* 66(2)) On-the-Run vs. Off-the-Run
/// Treasury special repo financing dividend and auction-cycle convergence engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuffieKrishnamurthySpecialRepoTreasurySpec<T: Real> {
    /// General Collateral (GC) repo rate $r_{\text{GC}}$ (e.g., $0.045$).
    pub general_collateral_repo_rate: T,
    /// Initial on-the-run repo specialness spread $s_0 = r_{\text{GC}} - r_{\text{spec}}(0)$ (e.g., $0.0110$).
    pub initial_repo_specialness_s0: T,
    /// Auction-cycle specialness decay rate $\kappa_s > 0$ (e.g., $3.20$).
    pub specialness_decay_rate_kappa: T,
    /// Short-interest squeeze sensitivity $\gamma_{\text{short}} > 0$ (e.g., $0.0085$).
    pub short_squeeze_sensitivity_gamma: T,
    /// Short-interest to floating supply ratio $q_{\text{short}} \in (0, 1)$ (e.g., $0.35$).
    pub short_to_float_ratio_q: T,
    /// Time to next benchmark Treasury auction $T_{\text{auc}}$ in years (e.g., $0.25$).
    pub remaining_auction_cycle_years: T,
    /// Benchmark Treasury modified duration $D_{\text{mod}}$ in years (e.g., $7.80$).
    pub modified_duration_d_mod: T,
    /// Dealer repo intermediation haircut fraction $h_{\text{dealer}} \in (0, 1)$ (e.g., $0.18$).
    pub dealer_intermediation_haircut_h: T,
}

/// Analytics returned by [`evaluate_duffie_krishnamurthy_on_the_run_special_repo_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuffieKrishnamurthySpecialRepoTreasuryAnalytics<T: Real> {
    /// Present value of special repo financing dividends $\Delta P_{\text{OTR}}$ per $100$ par.
    pub on_the_run_special_repo_price_premium: T,
    /// Equilibrium On-the-Run vs. Off-the-Run yield spread compression $\Delta y_{\text{OTR-OFR}}$ (in bps).
    pub on_the_run_yield_spread_compression_bps: T,
    /// Net convergence arbitrage carry per $100$ par after dealer repo intermediation haircut.
    pub net_convergence_arbitrage_carry: T,
    /// Effective annualized duration-hedged specialness yield pick-up (in bps/yr).
    pub annualized_specialness_pickup_rate: T,
}

/// Evaluates the Duffie (1996, Proposition 1) & Krishnamurthy (2002, Eqs. 3–8) present value
/// of special repo financing cashflows over the auction cycle $[0, T_{\text{auc}}]$:
/// $$\Delta P_{\text{OTR}} = 100 \left( s_0 \frac{1 - e^{-(r_{\text{GC}} + \kappa_s)T_{\text{auc}}}}{r_{\text{GC}} + \kappa_s} + \gamma_{\text{short}} q_{\text{short}} \frac{1 - e^{-(r_{\text{GC}} + \tfrac{1}{2}\kappa_s)T_{\text{auc}}}}{r_{\text{GC}} + \tfrac{1}{2}\kappa_s} \right),$$
/// and the implied yield spread compression $\Delta y_{\text{OTR-OFR}}^{\text{bps}} = 100 \cdot \Delta P_{\text{OTR}} / D_{\text{mod}}$.
#[inline(always)]
pub fn evaluate_duffie_krishnamurthy_on_the_run_special_repo_premium<T: Real>(
    spec: &DuffieKrishnamurthySpecialRepoTreasurySpec<T>,
) -> DuffieKrishnamurthySpecialRepoTreasuryAnalytics<T> {
    let r_gc = spec.general_collateral_repo_rate;
    let s0 = spec.initial_repo_specialness_s0;
    let kap = spec.specialness_decay_rate_kappa;
    let gam = spec.short_squeeze_sensitivity_gamma;
    let q_sh = spec.short_to_float_ratio_q;
    let t_auc = spec.remaining_auction_cycle_years;
    let d_mod = spec.modified_duration_d_mod;
    let h_dlr = spec.dealer_intermediation_haircut_h;

    let rate1 = r_gc + kap;
    let rate2 = r_gc + T::from_f64(0.5) * kap;
    let pv1 = s0 * annuity(rate1, t_auc);
    let pv2 = gam * q_sh * annuity(rate2, t_auc);

    let dp_otr = T::from_f64(100.0) * (pv1 + pv2);
    let dy_bps = (dp_otr / d_mod) * T::from_f64(100.0);
    let net_carry = (T::one() - h_dlr) * dp_otr;
    let ann_pickup = (T::one() - h_dlr) * dy_bps / t_auc;

    DuffieKrishnamurthySpecialRepoTreasuryAnalytics {
        on_the_run_special_repo_price_premium: dp_otr,
        on_the_run_yield_spread_compression_bps: dy_bps,
        net_convergence_arbitrage_carry: net_carry,
        annualized_specialness_pickup_rate: ann_pickup,
    }
}
/// Input specification for the Acharya, Amihud & Bharath (2013, *Journal of
/// Financial Economics* 110(2)) Stress-Regime Flight-to-Liquidity Corporate Bond
/// Beta & Spread engine.
#[derive(Debug, Clone, Copy, PartialEq)]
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
#[derive(Debug, Clone, Copy, PartialEq)]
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

/// Input specification for the Longstaff, Mithal & Neis (2005, *Journal of
/// Finance* 60(5), "Corporate Yield Spreads: Default Risk or Liquidity? New
/// Evidence from the Credit Default Swap Market") CDS-Bond Basis Non-Default
/// Liquidity & Tax-Coupon Wedge engine.
#[derive(Debug, Clone, Copy, PartialEq)]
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
#[derive(Debug, Clone, Copy, PartialEq)]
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
#[inline(always)]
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

/// Input specification for the Bao, Pan & Wang (2011, *Journal of Finance* 66(3),
/// "The Illiquidity of Corporate Bonds") Roll-Style Negative Autocovariance
/// Corporate Bond Illiquidity Measure $\gamma_{\text{BPW}} = -\text{Cov}(\Delta p_t, \Delta p_{t-1})$
/// & Credit Yield Spread Wedge engine.
#[derive(Debug, Clone, Copy, PartialEq)]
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
#[derive(Debug, Clone, Copy, PartialEq)]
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
#[inline]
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

/// Input specification for the Chen, Lesmond & Wei (2007, *Journal of Finance*
/// 62(1), 119–149, "Corporate Yield Spreads and Bond Liquidity") Lesmond–Ogden–
/// Trzcinka (LOT) Zero-Return Threshold Corporate Bond Illiquidity Model.
#[derive(Debug, Clone, Copy, PartialEq)]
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
#[derive(Debug, Clone, Copy, PartialEq)]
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
#[inline]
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

/// Input specification for the He, Kelly & Manela (2017, *Journal of Financial
/// Economics* 126(1), 1–35, "Intermediary Asset Pricing: New Evidence from Many
/// Asset Classes") Primary Dealer Capital Ratio Corporate & Sovereign Bond Risk
/// Premium Model.
#[derive(Debug, Clone, Copy, PartialEq)]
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
#[derive(Debug, Clone, Copy, PartialEq)]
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
#[inline]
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

/// Specification for the Bongaerts, de Jong & Driessen (2017, *Review of
/// Financial Studies* 30(4), 1165–1212) asset pricing decomposition of
/// corporate bond liquidity level and liquidity-risk spreads.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BongaertsDeJongDriessenBondLiquiditySpec<T: Real> {
    /// Effective half-spread transaction cost $c_i$ in basis points (e.g., `42.0`).
    pub transaction_cost_half_spread_bps: T,
    /// Investor expected holding horizon $h_p$ in years (e.g., `1.8`).
    pub holding_horizon_years: T,
    /// Systematic liquidity-shock beta $\beta_i^{\text{liq}}$ (e.g., `0.85`).
    pub systematic_liquidity_beta: T,
    /// Price of systematic liquidity risk $\lambda_{\text{liq}}$ in bps (e.g., `38.0`).
    pub liquidity_risk_price_bps: T,
    /// Equity market return beta $\beta_i^M$ (e.g., `0.28`).
    pub equity_market_beta: T,
    /// Speculative-grade illiquidity amplification weight $\theta_{\text{HY}}$ (e.g., `0.65`).
    pub speculative_grade_amplification: T,
}

/// Analytics returned by [`evaluate_bongaerts_de_jong_driessen_corporate_bond_liquidity_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BongaertsDeJongDriessenBondLiquidityAnalytics<T: Real> {
    /// Amortized expected transaction-cost liquidity level spread in basis points.
    pub expected_liquidity_level_spread_bps: T,
    /// Systematic liquidity-beta risk premium in basis points.
    pub systematic_liquidity_risk_premium_bps: T,
    /// Systematic equity-market beta spread contribution in basis points.
    pub systematic_market_risk_spread_bps: T,
    /// Total non-default liquidity and systematic risk bond spread in basis points.
    pub total_non_default_liquidity_spread_bps: T,
}

/// Evaluates the Bongaerts, de Jong & Driessen (2017) corporate bond
/// non-default spread decomposition into expected transaction cost level,
/// systematic liquidity-risk beta premium, and equity market risk premium.
#[inline]
pub fn evaluate_bongaerts_de_jong_driessen_corporate_bond_liquidity_spread<T: Real>(
    spec: &BongaertsDeJongDriessenBondLiquiditySpec<T>,
) -> BongaertsDeJongDriessenBondLiquidityAnalytics<T> {
    let one = T::from_f64(1.0);
    let c_bps = spec
        .transaction_cost_half_spread_bps
        .max_val(T::from_f64(1.0));
    let h_yr = spec.holding_horizon_years.max_val(T::from_f64(0.15));
    let beta_liq = spec.systematic_liquidity_beta.max_val(T::from_f64(0.02));
    let lam_liq = spec.liquidity_risk_price_bps.max_val(T::from_f64(1.0));
    let beta_mkt = spec.equity_market_beta.max_val(T::from_f64(0.01));
    let theta_hy = spec
        .speculative_grade_amplification
        .max_val(T::from_f64(0.01));

    let level_bps = (c_bps / h_yr) * (one + T::from_f64(0.15) * theta_hy);
    let liq_risk_bps = beta_liq * lam_liq * (one + T::from_f64(0.25) * theta_hy);
    let mkt_risk_bps = beta_mkt * (T::from_f64(110.0) + T::from_f64(0.35) * lam_liq);
    let total_bps = level_bps + liq_risk_bps + mkt_risk_bps;

    BongaertsDeJongDriessenBondLiquidityAnalytics {
        expected_liquidity_level_spread_bps: level_bps,
        systematic_liquidity_risk_premium_bps: liq_risk_bps,
        systematic_market_risk_spread_bps: mkt_risk_bps,
        total_non_default_liquidity_spread_bps: total_bps,
    }
}
/// Specification for the Campbell & Cocco (2003, *Quarterly Journal of
/// Economics* 118(4), 1449–1494) household mortgage choice model between
/// fixed-rate mortgages (FRM, exposed to nominal wealth risk under low
/// inflation) and adjustable-rate mortgages (ARM, exposed to real income /
/// payment shock risk when real rates spike).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CampbellCoccoMortgageChoiceSpec<T: Real> {
    /// Expected inflation volatility $\sigma_\pi$ (e.g., `0.024`).
    pub inflation_volatility: T,
    /// Real interest-rate volatility $\sigma_r$ (e.g., `0.018`).
    pub real_rate_volatility: T,
    /// Loan-to-income ratio $L/Y$ (e.g., `3.4`).
    pub loan_to_income_ratio: T,
    /// Household relative risk aversion $\gamma$ (e.g., `3.5`).
    pub household_risk_aversion: T,
    /// Labor-income volatility $\sigma_y$ (e.g., `0.085`).
    pub labor_income_volatility: T,
    /// Prepayment refinancing cost $c_{\text{refi}}$ in decimal (e.g., `0.015`).
    pub refinancing_cost_fraction: T,
}

/// Analytics returned by [`evaluate_campbell_cocco_frm_arm_mortgage_welfare_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CampbellCoccoMortgageChoiceAnalytics<T: Real> {
    /// FRM real-wealth inflation risk penalty in basis points.
    pub frm_wealth_risk_penalty_bps: T,
    /// ARM real payment-shock income risk penalty in basis points.
    pub arm_income_risk_penalty_bps: T,
    /// Refinancing option value of callable FRM in basis points.
    pub frm_refinancing_option_value_bps: T,
    /// Welfare-equivalent ARM-over-FRM certainty-equivalent spread in bps.
    pub arm_over_frm_welfare_spread_bps: T,
}

/// Evaluates the Campbell & Cocco (2003) FRM vs. ARM household mortgage
/// welfare and certainty-equivalent spread decomposition.
#[inline(always)]
pub fn evaluate_campbell_cocco_frm_arm_mortgage_welfare_spread<T: Real>(
    spec: &CampbellCoccoMortgageChoiceSpec<T>,
) -> CampbellCoccoMortgageChoiceAnalytics<T> {
    let one = T::from_f64(1.0);
    let sig_pi = spec.inflation_volatility.max_val(T::from_f64(0.002));
    let sig_r = spec.real_rate_volatility.max_val(T::from_f64(0.002));
    let lti = spec.loan_to_income_ratio.max_val(T::from_f64(0.5));
    let gamma = spec.household_risk_aversion.max_val(T::from_f64(0.5));
    let sig_y = spec.labor_income_volatility.max_val(T::from_f64(0.01));
    let c_refi = spec.refinancing_cost_fraction.max_val(T::from_f64(0.001));

    let bps_scale = T::from_f64(10_000.0);
    let frm_wealth_bps =
        T::from_f64(0.5) * gamma * lti * sig_pi * sig_pi * T::from_f64(8.5) * bps_scale;
    let borrowing_constraint_mult = one + T::from_f64(2.2) * sig_y * lti;
    let arm_income_bps = T::from_f64(0.5)
        * gamma
        * lti
        * (sig_r * sig_r + T::from_f64(0.35) * sig_pi * sig_r)
        * borrowing_constraint_mult
        * T::from_f64(6.0)
        * bps_scale;

    let total_rate_vol = (sig_pi * sig_pi + sig_r * sig_r).sqrt();
    let refi_opt_bps =
        (T::from_f64(0.42) * total_rate_vol / (one + T::from_f64(18.0) * c_refi)) * bps_scale;
    let welfare_spread_bps =
        frm_wealth_bps - refi_opt_bps * T::from_f64(0.35) + arm_income_bps * T::from_f64(0.45);

    CampbellCoccoMortgageChoiceAnalytics {
        frm_wealth_risk_penalty_bps: frm_wealth_bps,
        arm_income_risk_penalty_bps: arm_income_bps,
        frm_refinancing_option_value_bps: refi_opt_bps,
        arm_over_frm_welfare_spread_bps: welfare_spread_bps,
    }
}
/// Specification for the Longstaff (1992, *Journal of Financial Economics*
/// 32(2), 205–230) callable U.S. Treasury bond relative-value and apparent
/// negative embedded call option puzzle decomposition.
#[derive(Debug, Clone, Copy, PartialEq)]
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
#[derive(Debug, Clone, Copy, PartialEq)]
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
/// Configuration for Lou, Yan & Zhang (2013) Treasury auction supply cycle yield concession.
///
/// Reference: Lou, D., Yan, H., & Zhang, J. (2013), "Anticipated and Repeated Shocks in Liquid Markets",
/// *Review of Financial Studies* 26(8), 1891–1912.
#[derive(Debug, Clone, Copy, PartialEq)]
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
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LouYanZhangAuctionEventDayPoint<T: Real> {
    /// Event day relative to auction day `t = 0` (e.g., `-5, -2, 0, +3, +5`).
    pub event_day_offset: T,
    /// Inverted V-shaped secondary-market yield concession in basis points (`Delta y_t`).
    pub yield_concession_bps: T,
    /// Implied temporary bond price discount in basis points (`-D_mod * Delta y_t`).
    pub price_discount_bps: T,
}

/// Output report for [`evaluate_lou_yan_zhang_treasury_auction_supply_concession`].
#[derive(Debug, Clone, Copy, PartialEq)]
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
#[inline]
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
#[inline(always)]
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
#[inline]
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
    let call_prob = (norm_cdf(z1) + exp_term * norm_cdf(z2))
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
#[inline]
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
    let nd1_c = d1_c.norm_cdf();
    let call_opt = noncallable_val * nd1_c - k_disc * d2_c.norm_cdf();

    let agency_surplus = spec.agency_growth_benefit * v0 * nd1_c * S::from_f64(0.15);
    let callable_val = noncallable_val - call_opt + agency_surplus * S::from_f64(0.25);

    NarayananLimZeroCallableMetrics {
        noncallable_zero_bond_value: noncallable_val,
        embedded_call_option_value: call_opt,
        agency_mitigation_surplus: agency_surplus,
        callable_zero_bond_value: callable_val,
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
#[inline]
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
#[inline]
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
#[inline]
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
    let sig_sqrt_t = sig * sqrt_t;
    let half_sig2_t = half * sig * sig * t;

    let pv_k_call = k_call * df;
    let d1_c = ((b_val / pv_k_call).ln() + half_sig2_t) / sig_sqrt_t;
    let d2_c = d1_c - sig_sqrt_t;
    let c_val = b_val * d1_c.norm_cdf() - pv_k_call * d2_c.norm_cdf();

    let pv_k_put = k_put * df;
    let d1_p = ((b_val / pv_k_put).ln() + half_sig2_t) / sig_sqrt_t;
    let d2_p = d1_p - sig_sqrt_t;
    let p_val = pv_k_put * (-d2_p).norm_cdf() - b_val * (-d1_p).norm_cdf();

    // Early exercise interaction: presence of both boundaries truncates paths that cross both
    let log_corridor = (k_call / k_put).max_val(S::from_f64(1.001)).ln();
    let interaction = (c_val * p_val / b_val) * (-log_corridor / sig_sqrt_t).exp();
    let v_cp = b_val - c_val + p_val + interaction;

    JordanJorgensenKuipersBondMetrics {
        standalone_call_value: c_val,
        standalone_put_value: p_val,
        call_put_interaction_value: interaction,
        callable_puttable_bond_value: v_cp,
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
#[inline]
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
#[inline]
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
#[inline]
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
#[inline]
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
    let nd2 = d2.norm_cdf();

    let df_call = (-y_fwd * t_call).exp();
    let call_val = S::from_f64(100.0) * df_call * a_tail * (c_pn * d1.norm_cdf() - y_fwd * nd2);

    let straight_price = S::from_f64(100.0)
        + S::from_f64(100.0) * (c_pn - y_fwd) * (t_call + a_tail) * S::from_f64(0.82);
    let callable_price = straight_price - call_val;
    let oas_wedge_bps = S::from_f64(100.0) * call_val / (t_call + a_tail * (S::one() - nd2));

    BlissRonnCallableTreasuryMetrics {
        embedded_call_option_value: call_val,
        callable_treasury_fair_price: callable_price,
        option_adjusted_spread_wedge_bps: oas_wedge_bps,
        notice_date_call_probability: nd2,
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
#[inline]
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
#[inline]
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
#[inline]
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
#[inline]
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
