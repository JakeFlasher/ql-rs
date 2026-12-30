use crate::convertible_bond::{annuity, check_coupon_times, ex_coupon_accrued_interest};
use crate::mbs_and_cpi::logistic_sigmoid;
use ql_ad::Real;
use ql_instruments::try_lift_cashflow_rate;
use ql_vol::{bachelier_price, black_scholes_delta, black_scholes_price, black76_price};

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

// All three trees use a continuous OAS. Scale both axes so bracket
// expansion and the identifiability check are independent of cash units.
fn solve_bracketed_oas(
    target: f64,
    maturity: f64,
    price: impl Fn(f64) -> Result<f64, CallableBondError>,
) -> Result<f64, CallableBondError> {
    use CallableBondError::{
        InvalidInput, NonFiniteValue, RootNotBracketed, RootNotConverged, UnidentifiableRoot,
    };
    if !target.is_finite() || target <= 0. {
        return Err(InvalidInput("positive finite market price required"));
    }
    if !maturity.is_finite() || maturity <= 0. {
        return Err(UnidentifiableRoot);
    }
    let eval = |x: f64| {
        let oas = x / maturity;
        if !oas.is_finite() {
            return Ok(None);
        }
        match price(oas) {
            Ok(p) if p.is_finite() => Ok(Some((p - target) / p.abs().max(target))),
            Ok(_) | Err(NonFiniteValue) => Ok(None),
            Err(e) => Err(e),
        }
    };
    let initial = eval(0.)?.ok_or(NonFiniteValue)?;
    let root = ql_math::solve_monotone_spread_brent(
        initial,
        initial.signum(),
        200,
        RootNotBracketed,
        eval,
    )?;
    if eval(root)?.is_none_or(|v| v.abs() > 1e-10) {
        return Err(RootNotConverged);
    }
    let h = 1e-5 * root.abs().max(1.);
    if eval(root + h)? == eval(root - h)? {
        return Err(UnidentifiableRoot);
    }
    Ok(root / maturity)
}

// Apply a floor (sign +1) or cap (−1), returning the value and its
// continuation weight. Form the smaller smooth tail without cancellation.
pub(crate) fn exercise_bound<T: Real>(continuation: T, strike: T, sign: f64, width: f64) -> (T, T) {
    if width == 0. {
        return if (strike.val() - continuation.val()) * sign > 0. {
            (strike, T::zero())
        } else {
            (continuation, T::one())
        };
    }
    let x = (strike - continuation) * sign;
    if x.val() > 0. {
        let (tail, weight) = ql_ad::smooth_positive_part(-x, width);
        (strike + tail * sign, weight)
    } else {
        let (tail, weight) = ql_ad::smooth_positive_part(x, width);
        (continuation + tail * sign, T::one() - weight)
    }
}

// In the equal-probability Ho–Lee tree the unshifted discount to
// step j+1 contains the product of cosh(k*x) for k = 1..j, where
// x = sigma*dt^(3/2). Divide level j by cosh(j*x). Factoring out
// exp(j*x) gives the discounted weight of either outgoing branch.
fn binomial_weight<T: Real>(
    n: usize,
    dt: T,
    rate: T,
    vol: T,
) -> Result<impl Fn(usize, usize) -> T, CallableBondError> {
    if !dt.all_lanes_finite() || dt.val() <= 0. {
        return Err(CallableBondError::InvalidInput(
            "unrepresentable tree time step",
        ));
    }
    let step = -vol * dt.sqrt() * dt * 2.;
    let base = (-rate * dt).exp();
    let tilt: Vec<_> = (0..n).map(|i| (step * i as f64).exp()).collect();
    let level: Vec<_> = tilt.iter().map(|&x| base / (T::one() + x)).collect();
    if tilt
        .iter()
        .zip(&level)
        .any(|(&t, &l)| !t.all_lanes_finite() || !l.all_lanes_finite() || t.val() * l.val() <= 0.)
    {
        return Err(CallableBondError::NonFiniteValue);
    }
    Ok(move |j, i| level[j] * tilt[i])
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
        let duration = if price0.val() != 0. {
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
            let weight = binomial_weight(n, dt, short_rate + oas, rate_vol)?;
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
            let mut values = vec![terminal + step_coupons[n]; n + 1];
            for j in (0..n).rev() {
                for i in 0..=j {
                    let w = weight(j, i);
                    values[i] = values[i] * w + values[i + 1] * w;
                }
                // Exercise uses clean continuation. Between payments the
                // strike includes accrued interest on the snapped schedule.
                let mut accrued = None;
                for &(exercise_step, is_call, clean_strike) in &exercise_steps {
                    if exercise_step != j {
                        continue;
                    }
                    let strike = clean_strike
                        + *accrued.get_or_insert_with(|| {
                            ex_coupon_accrued_interest(
                                dt * j as f64,
                                self.coupon_times.iter().enumerate().map(|(i, &time)| {
                                    let step = ((time / dt).val().round() as usize).min(n);
                                    (dt * step as f64, self.coupon_amount(i))
                                }),
                            )
                        });
                    for value in &mut values[..=j] {
                        *value = if is_call {
                            value.min_val(strike)
                        } else {
                            value.max_val(strike)
                        };
                    }
                }
                let coupon = step_coupons[j];
                values[..=j].iter_mut().for_each(|value| *value += coupon);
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
        let price = |oas| {
            ql_ad::TapeScope::probe(|| {
                self.try_tree_callable_bond_price(
                    T::from_f64(short),
                    T::from_f64(vol),
                    T::from_f64(oas),
                    steps,
                )
                .map(|p| p.val())
            })
        };
        let x = solve_bracketed_oas(market, self.maturity.val(), price)
            .expect("callable OAS solve failed");
        let h = 1e-4;
        let pp = price(x + h).expect("invalid callable bond tree");
        let pm = price(x - h).expect("invalid callable bond tree");
        let p0 = price(x).expect("invalid callable bond tree");
        let dur = (pm - pp) / p0 / (2. * h);
        let conv = ((pp - p0) + (pm - p0)) / p0 / (h * h);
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
    let weight = binomial_weight(
        n,
        T::from_f64(dt),
        s.short_rate + oas,
        s.short_rate_vol.max_val(T::zero()),
    )?;
    let eps = s.smoothing_eps;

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
    let mut first = vec![T::zero(); n + 1];
    let mut second = first.clone();

    for j in (0..n).rev() {
        for i in 0..=j {
            let w = weight(j, i);
            let discounted = |v: &[T]| v[i] * w + v[i + 1] * w;
            let cont_str = discounted(&straight_vals);
            let mut cont_call = discounted(&callable_vals);
            let discounted_first = discounted(&first);
            let mut d2 = discounted(&second) - discounted_first * (2. * dt) + cont_call * dt * dt;
            let mut d1 = discounted_first - cont_call * dt;
            if j > 0 {
                for (strike, sign) in [(s.call_price, -1.0), (s.put_price, 1.0)] {
                    if let Some(k) = strike {
                        let (bounded, weight) = exercise_bound(cont_call, k, sign, eps);
                        let gamma = if eps == 0. {
                            T::zero()
                        } else {
                            let radius =
                                ql_math::scaled_math::hypot(k - cont_call, T::from_f64(eps));
                            let v = d1 * (T::from_f64(eps) / radius);
                            v * (v / radius) * (sign * 0.5)
                        };
                        cont_call = bounded;
                        d2 = weight * d2 + gamma;
                        d1 *= weight;
                    }
                }
            }
            // Ascending i leaves the i+1 continuation available for this row.
            straight_vals[i] = cont_str + step_coupons[j];
            callable_vals[i] = cont_call + step_coupons[j];
            first[i] = d1;
            second[i] = d2;
            if [straight_vals[i], callable_vals[i], d1, d2]
                .iter()
                .any(|x| !x.all_lanes_finite())
            {
                return Err(CallableBondError::NonFiniteValue);
            }
        }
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
        let scale = s_f64.market_dirty_price;
        let mut x_root = solve_bracketed_oas(scale, maturity, |oas| {
            Ok(callable_tree_with_spread_derivatives(&s_f64, oas)?.0)
        })?;
        for _ in 0..3 {
            let (price, _, slope, _) = callable_tree_with_spread_derivatives(&s_f64, x_root)?;
            if !slope.is_finite() || slope == 0. {
                return Err(CallableBondError::UnidentifiableRoot);
            }
            x_root -= (price - s_f64.market_dirty_price) / slope;
        }
        let (root_price, _, f_x, f_xx) =
            callable_tree_with_spread_derivatives(s, T::from_f64(x_root))?;
        let oas = try_lift_cashflow_rate(
            x_root,
            || (root_price - s.market_dirty_price) / scale,
            f_x / scale,
            f_xx.val() / scale,
            |z| Ok((callable_tree_with_spread_derivatives(s, z)?.0 - s.market_dirty_price) / scale),
            |_| CallableBondError::UnidentifiableRoot,
        )?;
        let (cp, sp, first, second) = callable_tree_with_spread_derivatives(s, oas)?;
        if cp.val() <= 0.0 || (cp.val() - scale).abs() / scale > 1e-10 {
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

impl<T: Real> BlackKarasinskiCallableFrnSpec<T> {
    fn map<U: Real>(&self, f: impl Fn(T) -> U) -> BlackKarasinskiCallableFrnSpec<U> {
        BlackKarasinskiCallableFrnSpec {
            face_amount: f(self.face_amount),
            quoted_margin: f(self.quoted_margin),
            cap_rate: f(self.cap_rate),
            floor_rate: f(self.floor_rate),
            maturity: self.maturity,
            coupon_steps: self.coupon_steps,
            mean_reversion: f(self.mean_reversion),
            log_rate_vol: f(self.log_rate_vol),
            flat_zero_rate: f(self.flat_zero_rate),
            call_price: f(self.call_price),
            first_call_time: self.first_call_time,
            target_market_price: f(self.target_market_price),
            smoothing_eps: self.smoothing_eps,
        }
    }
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

// Fit the median as a log shift of the flat rate. State prices are divided
// by the market discount, so each level targets unit mass. exp_m1 retains
// the rate dependence even if the one-period discount rounds to one.
fn bk_median<T: Real>(r0: T, dt: f64, state: &[T], factors: &[T]) -> Result<T, CallableBondError> {
    if state.len() == 1 {
        return Ok(r0);
    }
    let bound = 1. + factors.last().unwrap().val().ln();
    let residual = |shift: f64| {
        let median = r0.val() * shift.exp();
        let mut f = 0.;
        for (&q, &factor) in state.iter().zip(factors) {
            f += q.val() * ((r0.val() - median * factor.val()) * dt).exp_m1();
        }
        Ok(f)
    };
    let root = ql_math::try_brent_solve(residual, -bound, bound, 0., 128, |_| {
        CallableBondError::InadmissibleGrid
    })?;
    let median = r0 * root.exp();
    let mut value = T::zero();
    let mut slope = T::zero();
    let mut curvature = 0.;
    for (&q, &factor) in state.iter().zip(factors) {
        let rate = median * factor;
        let gap = (r0 - rate) * dt;
        value += q * gap.exp_m1();
        let sensitivity = q * gap.exp() * (rate * dt);
        slope -= sensitivity;
        curvature += sensitivity.val() * (rate.val() * dt - 1.);
    }
    if value.val().abs() > 1e-11 * (r0.val() * dt).min(1.) {
        return Err(CallableBondError::InadmissibleGrid);
    }
    let shift = try_lift_cashflow_rate(
        root,
        || value,
        slope,
        curvature,
        |shift| {
            let median = r0 * shift.exp();
            let mut residual = T::zero();
            for (&q, &factor) in state.iter().zip(factors) {
                residual += q * ((r0 - median * factor) * dt).exp_m1();
            }
            Ok(residual)
        },
        |_| CallableBondError::InadmissibleGrid,
    )?;
    Ok(r0 * shift.exp())
}

/// The node rate plus margin is a simple annual coupon reset at the
/// beginning of each period and paid in arrears. An issuer call after
/// the vested coupon cancels all remaining resets.
pub fn try_black_karasinski_frn_prices<T: Real>(
    s: &BlackKarasinskiCallableFrnSpec<T>,
    oas: T,
) -> Result<(T, T, T), CallableBondError> {
    ql_ad::TapeScope::rollback_on_err(|| prepare_bk_frn(s)?(oas))
}

type FrnPrices<T> = Result<(T, T, T), CallableBondError>;

// Calibration is independent of the OAS and shared by all trial prices.
fn prepare_bk_frn<T: Real>(
    s: &BlackKarasinskiCallableFrnSpec<T>,
) -> Result<impl Fn(T) -> FrnPrices<T> + '_, CallableBondError> {
    if !s.maturity.is_finite()
        || s.maturity <= 0.0
        || !(1..=4096).contains(&s.coupon_steps)
        || !s.first_call_time.is_finite()
        || s.first_call_time < 0.0
        || !s.smoothing_eps.is_finite()
        || s.smoothing_eps < 0.0
        || [s.quoted_margin, s.cap_rate, s.floor_rate]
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
    let n = s.coupon_steps;
    let dt = s.maturity / n as f64;
    if dt <= 0. {
        return Err(CallableBondError::InadmissibleGrid);
    }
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
    let extent = (n.saturating_sub(2) as isize).min(j_max);
    let rows = (-extent..=extent)
        .map(|j| black_karasinski_transition(a, dt, j, j_max))
        .collect::<Result<Vec<_>, _>>()?;
    let exp_j_dx: Vec<T> = (-j_max..=j_max).map(|j| (dx * (j as f64)).exp()).collect();
    let eps = s.smoothing_eps;
    let idx_of = |j: isize, m: isize| -> usize { (j + m) as usize };
    let branch_probs = move |j: isize| -> (isize, T, T, T) {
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
        let level = &exp_j_dx[(j_max - m) as usize..=(j_max + m) as usize];
        *r_star_i = bk_median(r0, dt, &q_state[..level.len()], level)?;
        if i + 1 < n {
            let m_next = ((i + 1) as isize).min(j_max);
            q_next[..=(2 * m_next) as usize].fill(T::zero());
            for j in -m..=m {
                let qj = q_state[idx_of(j, m)];
                let r_ij = *r_star_i * exp_j_dx[(j + j_max) as usize];
                let disc = ((r0 - r_ij) * dt).exp();
                let (k_mid, pu, pm, pd) = branch_probs(j);
                q_next[idx_of(k_mid + 1, m_next)] += qj * disc * pu;
                q_next[idx_of(k_mid, m_next)] += qj * disc * pm;
                q_next[idx_of(k_mid - 1, m_next)] += qj * disc * pd;
            }
            std::mem::swap(&mut q_state, &mut q_next);
        }
    }

    Ok(move |oas: T| {
        if !oas.all_lanes_finite() {
            return Err(CallableBondError::InvalidInput("BK model inputs"));
        }
        let m_last = ((n - 1) as isize).min(j_max);
        let mut v_call = vec![s.face_amount; (2 * m_last + 1) as usize];
        let mut v_cap = vec![s.face_amount; (2 * m_last + 1) as usize];
        let mut v_str = vec![s.face_amount; (2 * m_last + 1) as usize];
        let mut next_call = vec![T::zero(); v_call.len()];
        let mut next_cap = vec![T::zero(); v_cap.len()];
        let mut next_str = vec![T::zero(); v_str.len()];

        for i in (0..n).rev() {
            // A rounded grid time can fall one ULP before the reset date.
            let callable = i > 0 && (i as f64 * dt).next_up() >= s.first_call_time;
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
                let floored = exercise_bound(raw_rate, s.floor_rate, 1., eps).0;
                let capped_rate = exercise_bound(floored, s.cap_rate, -1., eps).0;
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
                // The preceding reset pays at i. This reset pays at i+1
                // only if the issuer continues at i.
                let continuation = (ev_call + cpn_cap) * disc_oas;
                next_str[idx] = cont_str;
                next_cap[idx] = cont_cap;
                next_call[idx] = if callable {
                    exercise_bound(continuation, s.call_price, -1., eps).0
                } else {
                    continuation
                };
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

/// Black–Karasinski OAS, collar value and parallel-rate risk. Central
/// rate bumps shrink when needed to keep the down curve positive.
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
        let prices = prepare_bk_frn(s)?;
        let s_f64 = s.map(Real::val);
        let primal_prices = prepare_bk_frn(&s_f64)?;
        let oas_root = solve_bracketed_oas(s_f64.target_market_price, s.maturity, |oas| {
            Ok(primal_prices(oas)?.0)
        })?;
        let seed_spec = s_f64.map(ql_ad::Dual::<1>::from_value);
        let slope =
            try_black_karasinski_frn_prices(&seed_spec, ql_ad::Dual::variable(oas_root, 0))?
                .0
                .d[0];
        let oas_spread = ql_ad::try_ift_lift_1d_fallible(
            oas_root,
            slope,
            |z| {
                let residual = prices(z)?.0 - s.target_market_price;
                Ok(residual - residual.val())
            },
            |_| CallableBondError::UnidentifiableRoot,
        )?;
        let (model_price_at_oas, capped_floored_no_call_price, straight_frn_price) =
            prices(oas_spread)?;
        let embedded_collar_value = capped_floored_no_call_price - straight_frn_price;
        let embedded_call_option_value = capped_floored_no_call_price - model_price_at_oas;

        let dr = 1e-4_f64.min(0.5 * s.flat_zero_rate.val());
        let mut s_up = *s;
        s_up.flat_zero_rate += T::from_f64(dr);
        let mut s_dn = *s;
        s_dn.flat_zero_rate -= T::from_f64(dr);
        let p_up = try_black_karasinski_frn_prices(&s_up, oas_spread)?.0;
        let p_dn = try_black_karasinski_frn_prices(&s_dn, oas_spread)?.0;
        let effective_duration = (p_dn - p_up) / model_price_at_oas / (2. * dr);
        let effective_convexity = ((p_up - model_price_at_oas) + (p_dn - model_price_at_oas))
            / model_price_at_oas
            / (dr * dr);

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
    /// Present value per 100, discounted at the supplied simple repo rate.
    pub quality_switch_option_value: T,
    /// Expected cheaper delivery quote in futures points.
    pub switch_adjusted_theoretical_futures: T,
}

/// Two-bond approximation with linear coupon accrual to delivery. The
/// supplied repo rate sets carry, and the implied rate solves zero net basis.
pub fn evaluate_fabozzi_treasury_futures_ctd_and_switch_option<T: Real>(
    spec: &FabozziTreasuryFuturesCtdSwitchSpec<T>,
) -> FabozziTreasuryFuturesCtdSwitchReport<T> {
    let mut cfs = [T::zero(); 2];
    let mut gbasis = [T::zero(); 2];
    let mut nbasis = [T::zero(); 2];
    let mut irrs = [T::zero(); 2];
    let mut f_conv = [T::zero(); 2];
    let tau = if spec.delivery_horizon_years.val() > 0. {
        spec.delivery_horizon_years
    } else {
        T::from_f64(1e-6)
    };
    for k in 0..2 {
        let log_df = spec.bond_maturities[k] * (-2. * 0.03_f64.ln_1p());
        let cf = log_df.exp() - (spec.bond_coupons[k] / 0.06) * log_df.exp_m1();
        let p = spec.bond_clean_prices[k];
        let gb = p - spec.futures_price * cf;
        let coupon = spec.bond_coupons[k] * 100.;
        let carry = (coupon - p * spec.repo_rate) * tau;
        let nb = gb - carry;
        let irr = (coupon - gb / tau) / p;
        cfs[k] = cf;
        gbasis[k] = gb;
        nbasis[k] = nb;
        irrs[k] = irr;
        f_conv[k] = (p - carry) / cf;
    }
    // Keep symmetric sensitivities for an exact tie.
    let pair = |[a, b]: [T; 2]| {
        if a.val() == b.val() {
            let middle = a + (b - a) * 0.5;
            (middle, middle)
        } else {
            (a.min_val(b), a.max_val(b))
        }
    };
    let (_, ctd_irr) = pair(irrs);
    let (ctd_bnoc, _) = pair(nbasis);
    let dv0 = spec.bond_modified_durations[0] * spec.bond_clean_prices[0] / cfs[0];
    let dv1 = spec.bond_modified_durations[1] * spec.bond_clean_prices[1] / cfs[1];
    let (min_conv, max_conv) = pair(f_conv);
    let switch_at_delivery = bachelier_price(
        min_conv,
        max_conv,
        (dv1 - dv0).abs() * spec.yield_volatility,
        tau,
        T::one(),
        true,
    );
    FabozziTreasuryFuturesCtdSwitchReport {
        conversion_factors: cfs,
        gross_basis: gbasis,
        net_basis_bnoc: nbasis,
        implied_repo_rates: irrs,
        ctd_implied_repo_rate: ctd_irr,
        ctd_net_basis_bnoc: ctd_bnoc,
        quality_switch_option_value: switch_at_delivery / (T::one() + spec.repo_rate * tau),
        switch_adjusted_theoretical_futures: min_conv - switch_at_delivery,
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

/// European conversion with continuous coupons and a fixed default claim
/// evaluated at today's spot. Only principal competes with conversion at
/// maturity. Coupons accrue while the issuer survives.
pub fn evaluate_ayache_forsyth_vetzal_default_coupled_cb<T: Real>(
    spec: &AyacheForsythVetzalConvertibleSpec<T>,
) -> AyacheForsythVetzalConvertibleReport<T> {
    let sc = (T::one() - spec.bond_recovery_rate) * spec.hazard_rate;
    let rc = spec.risk_free_rate + sc;
    let t = spec.maturity_years.max_val(T::zero());
    let parity = spec.spot_price * spec.conversion_ratio;
    let continuation = |rate: T, q| {
        let principal = spec.bond_par * (-rate * t).exp();
        let floor = principal + spec.bond_par * spec.coupon_rate * annuity(rate, t);
        let option = black_scholes_price(
            parity,
            principal,
            spec.equity_volatility,
            t,
            T::zero(),
            q,
            true,
        );
        (floor, floor + option)
    };
    let (b_tf, v_tf) = continuation(rc, spec.dividend_yield);
    let drift_afv = spec.risk_free_rate - spec.dividend_yield
        + spec.hazard_rate * spec.equity_default_jump_loss_eta;
    let q_afv =
        spec.dividend_yield + spec.hazard_rate * (T::one() - spec.equity_default_jump_loss_eta);
    let rl = spec.risk_free_rate + spec.hazard_rate;
    let (_, surv) = continuation(rl, q_afv);
    let def_claim = (spec.bond_recovery_rate * spec.bond_par)
        .max_val(parity * (T::one() - spec.equity_default_jump_loss_eta));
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
        tf_vs_afv_splitting_wedge: wedge_diff.abs(),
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
    /// Largest discrepancy in price points between an independently
    /// rolled option and the corresponding difference of bond prices.
    pub embedded_option_identity_error: T,
    pub straight_effective_duration: T,
    pub callable_effective_duration: T,
    pub straight_effective_convexity: T,
    pub callable_effective_convexity: T,
}

fn three_step_bond_prices<T: Real, const OPTIONS: bool>(
    spec: &FabozziCallablePutableOasSpec<T>,
    shift: T,
    dt: T,
    node_multipliers: &[[T; 3]; 3],
) -> [T; 5] {
    let par = T::from_f64(100.0);
    let cpn = par * spec.coupon_rate * dt;
    let term_payoff = par + cpn;
    let mut vs = [term_payoff; 4];
    let mut vc = [term_payoff; 4];
    let mut vp = [term_payoff; 4];
    let mut calls = [T::zero(); 4];
    let mut puts = calls;
    let half = T::from_f64(0.5);

    for step in (0..3).rev() {
        let t_f = dt * step as f64;
        for j in 0..=step {
            let r_node = (spec.initial_short_rate + t_f * spec.rate_drift_per_year)
                * node_multipliers[step][j]
                + spec.oas_spread
                + shift;
            let df = (-r_node * dt).exp();
            let continuation = |v: &[T; 4]| df * half * (v[j + 1] + v[j]);
            let cont_s = continuation(&vs);
            let cont_c = continuation(&vc);
            let cont_p = continuation(&vp);
            if OPTIONS {
                // At each ex-coupon date compare the option continuation
                // with exercise on the straight bond, including its sign.
                let option = |v: &[T; 4], exercise| {
                    let hold = continuation(v);
                    if step == 0 {
                        hold
                    } else {
                        exercise_bound(hold, exercise, 1., 1e-8).0
                    }
                };
                calls[j] = option(&calls, cont_s - spec.call_strike_price);
                puts[j] = option(&puts, spec.put_strike_price - cont_s);
            }
            if step > 0 {
                vs[j] = cont_s + cpn;
                vc[j] = exercise_bound(cont_c, spec.call_strike_price, -1., 1e-8).0 + cpn;
                vp[j] = exercise_bound(cont_p, spec.put_strike_price, 1., 1e-8).0 + cpn;
            } else {
                vs[j] = cont_s;
                vc[j] = cont_c;
                vp[j] = cont_p;
            }
        }
    }
    [vs[0], vc[0], vp[0], calls[0], puts[0]]
}

pub fn evaluate_fabozzi_callable_putable_oas_and_convexity<T: Real>(
    spec: &FabozziCallablePutableOasSpec<T>,
) -> FabozziCallablePutableOasReport<T> {
    let dy = spec.yield_shift_dy.max_val(T::from_f64(1e-5));
    let dt = spec.maturity_years.max_val(T::zero()) / 3.;
    let sig_dt = if dt.val() > 0. {
        spec.short_rate_vol * dt.sqrt()
    } else {
        T::zero()
    };
    let mut node_multipliers = [[T::one(); 3]; 3];
    for (step, row) in node_multipliers.iter_mut().enumerate() {
        for (j, multiplier) in row.iter_mut().enumerate().take(step + 1) {
            let two_j_minus_t = T::from_f64((2 * j as i32 - step as i32) as f64);
            *multiplier = (two_j_minus_t * sig_dt).exp();
        }
    }
    let [vs_0, vc_0, vp_0, call_val, put_val] =
        three_step_bond_prices::<_, true>(spec, T::zero(), dt, &node_multipliers);
    let prices = |shift| three_step_bond_prices::<_, false>(spec, shift, dt, &node_multipliers);
    let [vs_up, vc_up, ..] = prices(dy);
    let [vs_dn, vc_dn, ..] = prices(-dy);

    let id_err = (vs_0 - vc_0 - call_val)
        .abs()
        .max_val((vp_0 - vs_0 - put_val).abs());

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
    /// Absolute pricing error when the floating coupon resets to the
    /// discount rate on each accrual, independent of the collar and quote.
    pub par_reset_identity_error: T,
    pub embedded_cap_pv: T,
    pub embedded_floor_pv: T,
    pub collared_frn_price: T,
    pub spread_duration_dm: T,
    pub interest_rate_duration: T,
    pub option_adjusted_discount_margin_oadm: T,
}

/// Four payments with a first stub and annual resets. The supplied index is
/// the current fixing and flat future forward. Use simple accrual and
/// discount over each reset period. Both durations are signed sensitivities
/// of the straight price to their named quote.
pub fn evaluate_fabozzi_collared_frn_discount_margin<T: Real>(
    spec: &FabozziCollaredFrnDiscountMarginSpec<T>,
) -> FabozziCollaredFrnDiscountMarginReport<T> {
    let par = spec.par_face;
    let r = spec.index_rate_r;
    let dm = spec.discount_margin_dm;
    let rate = r + spec.quoted_margin_qm;
    let tau = spec.time_to_next_reset_tau1.max_val(T::zero());
    let y = r + dm;
    let y = if y.val() > -1. && y.val() * tau.val() > -1. {
        y
    } else {
        T::from_f64(1e-4)
    };
    let inverse = T::one() / (T::one() + y);
    let mut df = T::one() / (T::one() + y * tau);
    let stub_duration = tau * df;
    let mut annuity = T::zero();
    let mut duration_pv = T::zero();
    let mut cap = T::zero();
    let mut floor = T::zero();
    for i in 0..4 {
        let (reset, accrual) = if i == 0 {
            (T::zero(), tau)
        } else {
            (tau + (i - 1) as f64, T::one())
        };
        let weight = df * accrual;
        let option = |strike, is_cap| {
            bachelier_price(
                rate,
                strike,
                spec.rate_normal_vol_sigma,
                reset,
                weight,
                is_cap,
            )
        };
        cap += option(spec.cap_strike, true);
        floor += option(spec.floor_strike, false);
        annuity += weight;
        duration_pv += weight * (stub_duration + inverse * i as f64);
        if i < 3 {
            df *= inverse;
        }
    }
    // At reset P = 1 + (QM − DM) A. A parallel move changes only A.
    // For nonnegative coupons, sum the principal and coupon moments
    // directly so a deeply discounted principal retains its duration.
    let margin_gap = spec.quoted_margin_qm - dm;
    let (straight, spread_moment) = if rate.val() >= 0. {
        let principal_moment = df * (stub_duration + inverse * 3.);
        (df + rate * annuity, principal_moment + rate * duration_pv)
    } else {
        (
            T::one() + margin_gap * annuity,
            annuity + margin_gap * duration_pv,
        )
    };
    let reset = df + y * annuity;
    FabozziCollaredFrnDiscountMarginReport {
        straight_frn_price: par * straight,
        par_reset_identity_error: par * (reset - T::one()).abs(),
        embedded_cap_pv: par * cap,
        embedded_floor_pv: par * floor,
        collared_frn_price: par * (straight + floor - cap),
        spread_duration_dm: spread_moment / straight,
        interest_rate_duration: margin_gap * duration_pv / straight,
        option_adjusted_discount_margin_oadm: dm + (floor - cap) / annuity,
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

/// Scarcity proxy with the supplied annual fails fee. Failing costs both
/// foregone GC interest and the fee. The quoted floor is therefore −fee.
/// Approximate intervening coupon cash by linear accrual, take the invoice
/// in dirty units and discount the financing advantage at simple GC.
pub fn evaluate_tuckman_special_repo_fail_penalty_ctd<T: Real>(
    spec: &TuckmanSpecialRepoFailPenaltyCtdSpec<T>,
) -> TuckmanSpecialRepoFailPenaltyCtdReport<T> {
    let gc = spec.general_collateral_rate_gc;
    let pen = spec.tmpg_fail_penalty_rate_p.max_val(T::zero());
    let tau = if spec.holding_period_year_frac_tau.val() > 0. {
        spec.holding_period_year_frac_tau
    } else {
        T::from_f64(0.01)
    };
    let fail_floor = -pen;
    let scarcity = (spec.issue_short_demand_ratio_d
        * spec.lendable_supply_elasticity_k.max_val(T::zero()))
    .max_val(T::zero());
    let fail_prob = -(-scarcity).exp_m1();
    let specialness = (gc - fail_floor).max_val(T::zero()) * fail_prob;
    let special_rate = gc - specialness;
    let specialness_bps = specialness * 1e4;

    let dirty = spec.bond_clean_price + spec.accrued_interest_at_spot;
    let dirty_spot = if dirty.val() > 0. { dirty } else { T::one() };
    let fin_adv_pv = dirty_spot * specialness * tau / (T::one() + gc * tau);
    let coupon = spec.coupon_rate_annual * 100.;
    let gross = dirty_spot - spec.futures_invoice_price_at_delivery;
    let irr = (coupon - gross / tau) / dirty_spot;
    let net_basis = gross + (dirty_spot * special_rate - coupon) * tau;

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

fn refunding_efficiency<T: Real>(savings: T, option: T) -> T {
    if option.val() == 0. {
        T::zero()
    } else {
        savings / option
    }
}

// Price sensitivity per unit par. The coupon moment is the integral
// of t exp(-yt) over the bond's life, including the zero-yield limit.
fn muni_price_slope<T: Real>(coupon: T, y: T, term: T) -> T {
    let x = y * term;
    let df = (-x).exp();
    let a = annuity(y, term);
    let moment = if x.val().abs() <= 0.5 {
        a - term * ql_math::ou_moments::decay_moment2(x)
    } else {
        (a - term * df) / x
    };
    -term * (df + coupon * moment)
}

fn muni_yield<T: Real>(coupon: T, term: T, price: T, premium: T) -> T {
    fn residual<T: Real>(y: T, coupon: T, term: T, price: T, premium: T) -> T {
        // Near par a premium can be smaller than one price ulp. For deep
        // discounts use the price directly to retain the remaining principal.
        if premium.val().abs() < 0.5 {
            (coupon - y) * annuity(y, term) - premium
        } else {
            coupon * annuity(y, term) + (-y * term).exp() - price
        }
    }
    let trial = |y| residual(y, coupon.val(), term.val(), price.val(), premium.val());
    let f0 = trial(0.);
    let Ok(root) = ql_math::solve_monotone_spread_brent(f0, f0.signum(), 160, (), |y| {
        let v = trial(y);
        Ok(v.is_finite().then_some(v))
    }) else {
        return T::from_f64(f64::NAN);
    };
    if !T::needs_second_order()
        && ![coupon, term, price, premium]
            .iter()
            .any(Real::has_nonzero_derivative_lanes)
    {
        return T::from_f64(root);
    }
    let slope = muni_price_slope(coupon.val(), root, term.val());
    ql_ad::try_ift_lift_1d_iterated(root, slope, |y| residual(y, coupon, term, price, premium))
        .unwrap_or_else(|_| T::from_f64(f64::NAN))
}

/// Continuous coupons and yields, with the same par amount at call and maturity.
/// The smoothed yield to worst is a model diagnostic. At zero Treasury yield the
/// yield ratio and implied tax rate are undefined (NaN). A worthless call has zero efficiency.
pub fn evaluate_fabozzi_callable_muni_ytw_refunding<T: Real>(
    spec: &FabozziCallableMuniYtwRefundingSpec<T>,
) -> FabozziCallableMuniYtwRefundingReport<T> {
    let c = spec.tax_exempt_coupon_rate_c.max_val(T::zero());
    let treasury = spec.treasury_yield_y_ust;
    let tax = spec
        .statutory_marginal_tax_rate_tau
        .max_val(T::zero())
        .min_val(T::one());
    let y = spec.muni_mmd_benchmark_yield_ym * 0.75 + treasury * (T::one() - tax) * 0.25;
    let tc = if spec.call_protection_years_tc.val() > 0. {
        spec.call_protection_years_tc
    } else {
        T::from_f64(0.5)
    };
    let maturity = spec.final_maturity_years_t.max_val(tc);
    let par = spec.call_price_par.max_val(T::zero());
    let vol = spec.muni_yield_volatility_sigma.max_val(T::zero());
    let price = |t| c * annuity(y, t) + (-y * t).exp();
    let straight = price(maturity);
    let tail = maturity - tc;
    let forward = price(tail);
    let gap = (c - y) * annuity(y, tail);
    let duration = if forward.val() == 0. {
        T::zero()
    } else {
        -muni_price_slope(c, y, tail) / forward
    };
    let df = (-y * tc).exp();
    // Value only the out-of-the-money side. In the money, par redemption
    // at the call date already accounts for the intrinsic savings.
    let called = gap.val() > 0.;
    let time_value = ql_vol::black76_price_with_difference(
        forward,
        T::one(),
        gap,
        vol * y.abs() * duration,
        tc,
        df,
        !called,
    );
    let savings = if called { df * gap } else { T::zero() };
    let call = savings + time_value;
    let horizon = if called { tc } else { maturity };
    let callable = if called { price(tc) } else { straight } - time_value;
    let premium = (c - y) * annuity(y, horizon) - time_value;
    let ytc = muni_yield(c, tc, callable, premium);
    let ytm = muni_yield(c, maturity, callable, premium);
    let ytw = crate::smooth_min(ytc, ytm, T::from_f64(1e-8));
    let ratio = if treasury.val() == 0. {
        T::from_f64(f64::NAN)
    } else {
        ytw / treasury
    };
    FabozziCallableMuniYtwRefundingReport {
        option_free_muni_bond_price: par * straight,
        embedded_refunding_call_value: par * call,
        callable_muni_market_price: par * callable,
        yield_to_call_ytc: ytc,
        yield_to_maturity_ytm: ytm,
        smooth_yield_to_worst_ytw: ytw,
        muni_to_treasury_yield_ratio: ratio,
        implied_breakeven_marginal_tax_rate: T::one() - ratio,
        kalotay_refunding_efficiency: refunding_efficiency(savings, call),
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
    /// First-order break-even move, excluding the convexity pickup.
    pub breakeven_yield_widening_bps: T,
}

/// Continuously compounded yield proxy for 0 < horizon < maturity.
/// Yield pickup is per year. Price effects and carry are for the holding period.
pub fn evaluate_tuckman_par_spot_forward_rolldown_horizon_return<T: Real>(
    spec: &TuckmanRolldownHorizonReturnSpec<T>,
) -> TuckmanRolldownHorizonReturnReport<T> {
    let t = spec.initial_maturity_years_t;
    let dt = spec.holding_horizon_years_dt;
    let y_t = spec.current_bond_yield_y_t;
    let y_roll = spec.rolled_maturity_yield_y_t_minus_dt;
    let r_fin = spec.short_financing_rate_r_dt;
    let c = spec.annual_coupon_rate_c;
    let d_mod = spec.modified_duration_at_horizon_d_mod;
    let conv = spec.convexity_at_horizon_conv;
    let dy_view = spec.expected_parallel_shift_bps * T::from_f64(1e-4);

    let rem_t = t - dt;
    let f_impl = y_t + (y_t - r_fin) * dt / rem_t;

    let rolldown_dy = y_t - y_roll;
    let rolldown_bps = rolldown_dy * 10_000. / dt;
    let rolldown_price_pct = d_mod * rolldown_dy * T::from_f64(100.0);

    let dy_total = (y_roll - y_t) + dy_view;
    let conv_pct = T::from_f64(0.5) * conv * dy_total * dy_total * T::from_f64(100.0);

    // P(t−dt) − P(t) = (y−c) exp(−y(t−dt)) A(y,dt).
    // Separate the coupon's complementary weight at small or signed yields.
    let p_0 = (-y_t * t).exp() + c * annuity(y_t, t);
    let (a, b) = ql_math::ou_moments::mean_reverting_weights(y_t * dt);
    let rem = -y_t * rem_t;
    let carry = y_t * a * rem.exp() + c * (b - a * rem.exp_m1());
    let carry_excess = (carry / p_0 - r_fin) * dt;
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
    /// Continuous yield at which the old bond pays for call and issuance.
    /// Undefined (NaN) without positive par and remaining maturity.
    pub breakeven_refunding_yield_rate: T,
}

/// The waiting premium uses a frozen tail annuity. The immediate
/// breakeven reprices the entire remaining coupon stream at the new yield.
/// Immediate savings accept a signed yield. The lognormal waiting premium
/// is undefined (NaN) at a negative forward with positive expiry and volatility.
pub fn evaluate_kalotay_fabozzi_callable_bond_refunding_efficiency<T: Real>(
    spec: &KalotayFabozziRefundingEfficiencySpec<T>,
) -> KalotayFabozziRefundingEfficiencyReport<T> {
    let par = spec.notional_par_n.max_val(T::zero());
    let c_old = spec.existing_coupon_rate_c_old.max_val(T::zero());
    let y_ref = spec.refunding_market_yield_y_ref;
    let k_call = spec.call_strike_price_k_call.max_val(par);
    let c_iss = spec.refunding_issuance_cost_c_iss.max_val(T::zero());
    let sig_y = spec.yield_volatility_sigma_y.max_val(T::zero());
    let t_c = spec.deferral_option_horizon_t_c.max_val(T::zero());
    let t_mat = spec.remaining_maturity_years_t.max_val(t_c);
    let coupon_annuity = annuity(y_ref, t_mat);
    let gross_savings = par * ((c_old - y_ref) * coupon_annuity);
    let call_prem_and_cost = (k_call - par) + c_iss;
    let npv_savings = gross_savings - call_prem_and_cost;
    let benefit = npv_savings.max_val(T::zero());

    // Only the OTM Black premium is waiting time value. The exercise right
    // cannot have negative intrinsic value even if immediate refunding loses money.
    let tail_ann = annuity(y_ref, t_mat - t_c);
    let time_val = if tail_ann.val() <= 0. || par.val() <= 0. {
        T::zero()
    } else if y_ref.val() < 0. {
        if t_c.val() == 0. || sig_y.val() == 0. {
            T::zero()
        } else {
            T::from_f64(f64::NAN)
        }
    } else {
        let k = c_old - (call_prem_and_cost / par) / tail_ann;
        let df = (-y_ref * t_c).exp();
        if k.val() > 0. {
            black76_price(
                y_ref,
                k,
                sig_y,
                t_c,
                par * (df * tail_ann),
                y_ref.val() < k.val(),
            )
        } else {
            T::zero()
        }
    };
    let total_opt_val = benefit + time_val;
    let eff_ratio = refunding_efficiency(benefit, total_opt_val);
    let breakeven_y = if par.val() > 0. && t_mat.val() > 0. {
        let premium = call_prem_and_cost / par;
        muni_yield(c_old, t_mat, T::one() + premium, premium)
    } else {
        T::from_f64(f64::NAN)
    };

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
    let dt = spec.maturity_years_t.max_val(T::zero()) / STEPS as f64;
    let sqrt_dt = if dt.val() > 0. { dt.sqrt() } else { T::zero() };
    let sig = spec.short_rate_log_vol_sigma.max_val(T::zero());
    let step_coupon = spec.coupon_rate_c * dt;
    if spec.par_value.val() == 0.
        && (spec.call_price_k.val() <= 0. || spec.call_price_k.val().is_nan())
    {
        return BlackDermanToyCallableBondAnalytics {
            straight_bond_price: T::zero(),
            bdt_callable_bond_price: T::zero(),
            embedded_call_option_value: T::zero(),
            effective_callable_duration: T::zero(),
        };
    }
    let node_multipliers: [[T; STEPS + 1]; STEPS] = core::array::from_fn(|n| {
        core::array::from_fn(|j| {
            let node_shift = (2 * j as isize - n as isize) as f64;
            (T::from_f64(node_shift) * sig * sqrt_dt).exp()
        })
    });

    // At zero par a fixed positive cash strike leaves the unit bond uncallable.
    let strike = (spec.par_value.val() != 0.).then(|| spec.call_price_k / spec.par_value);
    let eval_tree = |rate_shift: T| -> (T, T) {
        let mut straight = [T::one(); STEPS + 1];
        let mut callable = straight;

        for n in (0..STEPS).rev() {
            let t_n = T::from_f64(n as f64) * dt;
            let median_r = spec.initial_short_rate_r0 + spec.term_slope_s * t_n + rate_shift;
            for j in 0..=n {
                let r_nj = median_r * node_multipliers[n][j];
                let df_nj = (-(r_nj + spec.option_adjusted_spread_oas) * dt).exp();

                let s_cont =
                    df_nj * (T::from_f64(0.5) * (straight[j + 1] + straight[j]) + step_coupon);
                straight[j] = s_cont;

                if let Some(strike) = strike {
                    let c_cont =
                        df_nj * (T::from_f64(0.5) * (callable[j + 1] + callable[j]) + step_coupon);
                    callable[j] = exercise_bound(c_cont, strike, -1., 0.025).0;
                }
            }
        }
        (straight[0], strike.map_or(straight[0], |_| callable[0]))
    };

    let (s0, c0) = eval_tree(T::zero());
    let dr = T::from_f64(0.001);
    let (_, c_up) = eval_tree(dr);
    let (_, c_dn) = eval_tree(-dr);
    let eff_dur = (c_dn - c_up) / (T::from_f64(2.0) * dr * c0);

    BlackDermanToyCallableBondAnalytics {
        straight_bond_price: s0 * spec.par_value,
        bdt_callable_bond_price: c0 * spec.par_value,
        embedded_call_option_value: (s0 - c0) * spec.par_value,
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

mod make_whole;

/// Frozen-annuity Bachelier model with independent normal Treasury and
/// credit-spread shocks. At the make-whole date the issuer compares redemption
/// (floored at par) with retaining the later par call.
pub fn evaluate_tuckman_corporate_make_whole_and_par_call_bond<T: Real>(
    spec: &TuckmanMakeWholeCallableBondSpec<T>,
) -> TuckmanMakeWholeCallableBondAnalytics<T> {
    let par = spec.par_value_f;
    let end = spec.maturity_years_t_mat;
    let first = spec.make_whole_horizon_t_mw;
    let last = spec.par_call_window_start_t_par;
    let coupon = spec.coupon_rate_c;
    let y = spec.treasury_benchmark_yield_y + spec.issuer_credit_spread_s_corp;
    let y_mw = spec.treasury_benchmark_yield_y + spec.make_whole_treasury_spread_s_mw;
    let gap = coupon - y;
    let premium = coupon - y_mw;
    let straight = coupon * annuity(y, end) + (-y * end).exp();
    let strike_annuity = annuity(y_mw, end - first);
    let redemption = T::one() + (strike_annuity * premium).max_val(T::zero());
    let df = (-y * first).exp();
    let strike = df * strike_annuity;
    let short = df * annuity(y, last - first);
    let late = (-y * last).exp() * annuity(y, end - last);
    let sy = spec.treasury_yield_volatility_sigma_y.max_val(T::zero());
    let ss = spec.credit_spread_volatility_sigma_s.max_val(T::zero());
    let scale = sy.val().max(ss.val());
    let option = if scale == 0. {
        let early = (short + late) * gap - strike * premium.max_val(T::zero());
        early.max_val(late * gap.max_val(T::zero()))
    } else {
        let a = sy / scale;
        let b = ss / scale;
        let sigma = (a * a + b * b).sqrt() * scale;
        let shock = sigma * first.sqrt();
        let deferred = sigma * (last - first).sqrt();
        let common = strike * first.sqrt() * (sy / sigma);
        let terms = [
            gap,
            shock,
            deferred,
            short,
            late,
            strike * premium,
            common * sy,
            common * ss,
        ];
        late * ql_vol::bachelier_price(gap, T::zero(), sigma, last, T::one(), true)
            + make_whole::increment(terms)
    };
    TuckmanMakeWholeCallableBondAnalytics {
        straight_corporate_bond_price: par * straight,
        make_whole_redemption_price: par * redemption,
        embedded_make_whole_and_par_call_value: par * option,
        callable_corporate_bond_price: par * (straight - option),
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

    // Discount the exercise claims directly. Even when the call is worth
    // less than a bond-price ulp, its efficiency is well defined.
    let savings = |cost: T| {
        let at = |continuation: T| {
            ql_ad::smooth_positive_part(continuation - spec.call_strike_price_k - cost, 1e-3).0
        };
        disc0 * half * (at(v1_u_str) + at(v1_d_str))
    };
    let v_opt = savings(T::zero());
    let v0_call = v0_str - v_opt;
    let efficiency = refunding_efficiency(savings(spec.refunding_transaction_cost), v_opt);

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

/// Bachelier proxy with continuous coupons and one issuer call at half maturity.
/// The volatility is quoted in fractions of par per square-root year.
/// Both parallel shifts hold the OAS fixed.
pub fn evaluate_fabozzi_tuckman_effective_duration_and_convexity_oas<T: Real>(
    spec: &FabozziEffectiveDurationOasSpec<T>,
) -> FabozziEffectiveDurationOasAnalytics<T> {
    let y_base = spec.benchmark_yield_y0 + spec.option_adjusted_spread_oas;
    let dy = spec.parallel_yield_shift_dy;
    let strike = spec.call_price_k;
    let expiry = spec.maturity_years_t * 0.5;
    let normal_vol = spec.bond_price_volatility_sigma * 100.;
    let price = |rate: T| {
        let df = (-rate * expiry).exp();
        let income = spec.coupon_rate_c * annuity(rate, expiry) * 100.;
        // The two halves have equal length. Only the remaining coupons and
        // redemption enter the exercise-date forward.
        let forward = income + df * 100.;
        let straight = income + df * forward;
        let call_otm = forward.val() <= strike.val();
        let capped = if call_otm {
            straight
        } else {
            income + df * strike
        };
        let option = bachelier_price(forward, strike, normal_vol, expiry, df, call_otm);
        (straight, capped - option)
    };
    let (v_nc_0, v_call_0) = price(y_base);
    let v_call_dn = price(y_base - dy).1;
    let v_call_up = price(y_base + dy).1;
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
/// & Krishnamurthy (2002, *Journal of Financial Economics* 66(2–3)) On-the-Run vs. Off-the-Run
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
    /// Off-the-run yield less on-the-run yield in bps.
    pub on_the_run_yield_spread_compression_bps: T,
    /// Financing carry per 100 par for long old, short new after the
    /// haircut. Specialness is a cost to the short.
    pub net_convergence_arbitrage_carry: T,
    /// Annualized yield pickup for the lender in bps per year.
    pub annualized_specialness_pickup_rate: T,
}

/// Discount repo savings at GC, assuming exponential decay of base
/// specialness and half-speed decay of the squeeze. The haircut reduces
/// the financed fraction. The convergence trade follows Krishnamurthy
/// (2002, p. 465). Its mark-to-market gains are outside this calculation.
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
    let avg = |rate| ql_math::ou_moments::decay_ratio(rate * t_auc);
    let annual = (s0 * avg(rate1) + gam * q_sh * avg(rate2)) * 100.;
    let dp_otr = annual * t_auc;
    let dy_bps = dp_otr / d_mod * 100.;
    let net_carry = -(T::one() - h_dlr) * dp_otr;
    let ann_pickup = (T::one() - h_dlr) * (annual / d_mod * 100.);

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
    /// Filtered Markov probability of financial stress regime $\pi_S \in [0, 1]$.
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

/// Combine supplied regime exposures using the incremental stress beta.
/// The spread and return formulas are scenarios. Estimating the regimes
/// as in Acharya, Amihud & Bharath (2013) requires return histories.
pub fn evaluate_acharya_amihud_bharath_liquidity_stress_bond_spread<T: Real>(
    spec: &AcharyaAmihudBharathLiquidityStressBondSpec<T>,
) -> AcharyaAmihudBharathLiquidityStressBondAnalytics<T> {
    let s_def = spec.structural_default_spread_s_def;
    let illiq = spec.bond_illiquidity_level_illiq;
    let b1 = spec.normal_regime_liquidity_beta_1;
    let b2 = spec.stress_regime_liquidity_beta_2;
    let pi_s = spec
        .stress_regime_probability_pi_s
        .max_val(T::zero())
        .min_val(T::one());
    let lam_l = spec.market_illiquidity_risk_price_lambda_l;
    let psi = spec.flight_to_quality_treasury_wedge_psi;
    let d_mod = spec.modified_duration_d;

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
    /// CDS spread divided by the observed spread. Can exceed one.
    /// Undefined (NaN) for a zero observed spread.
    pub default_component_share: T,
    /// Non-default illiquidity and tax-asymmetry yield wedge $S_{\text{non-def}}$ in basis points.
    pub non_default_liquidity_tax_wedge_bps: T,
    /// Signed CDS spread less the adjusted bond spread in basis points.
    pub adjusted_cds_bond_basis_bps: T,
}

/// Uses the simple CDS comparison in Longstaff, Mithal & Neis (2005).
/// The tax and turnover adjustments are scenario assumptions. A full
/// default-component fit needs a term structure of CDS and bond prices.
#[inline(always)]
pub fn evaluate_longstaff_mithal_neis_cds_bond_liquidity_basis<T: Real>(
    spec: &LongstaffMithalNeisCdsBondLiquidityBasisSpec<T>,
) -> LongstaffMithalNeisCdsBondLiquidityBasisAnalytics<T> {
    let one = T::one();
    let y_corp = spec.corporate_bond_yield_y_corp;
    let y_tsy = spec.treasury_benchmark_yield_y_tsy;
    let s_cds = spec.cds_default_spread_s_cds;
    let c_corp = spec.corporate_coupon_rate_c;
    let tau_tax = spec.state_tax_differential_tau;
    let s_ba = spec.bond_bid_ask_spread_s_ba;
    let l_turn = spec.issue_turnover_liquidity_factor_l;
    let d_mod = spec.modified_duration_d;
    let s_total = y_corp - y_tsy;
    let def_share = if s_total.val() == 0. {
        T::from_f64(f64::NAN)
    } else {
        s_cds / s_total
    };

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

/// Equations (2) and (4) of [Bao, Pan & Wang (2011)](https://web.mit.edu/wangj/www/pap/BaoPanWang11.pdf)
/// use the observed covariance directly. The VIX, seasoning and quoted
/// spread adjustments apply only to the illustrative yield scenario.
#[inline]
pub fn evaluate_bao_pan_wang_corporate_bond_autocovariance_illiquidity<T: Real>(
    spec: &BaoPanWangBondAutocovarianceIlliquiditySpec<T>,
) -> BaoPanWangBondAutocovarianceIlliquidityAnalytics<T> {
    let one = T::one();
    let bps = T::from_f64(10_000.0);

    let gamma_bpw = -spec.lag1_log_price_autocovariance_cov1;
    let s_ba = spec.quoted_bid_ask_spread_s_ba;
    let eff_spread = gamma_bpw.sqrt() * 2.;
    let excess_ratio = (gamma_bpw / s_ba) / s_ba * 4.;

    let vix = spec.market_vix_stress_sigma_vix;
    let age = spec.bond_age_years_a;
    let s_def = spec.structural_default_spread_s_def;
    let stressed = gamma_bpw * (one + vix * 0.8 + age * 0.06);
    let illiq_spread = spec.illiquidity_yield_loading_beta_gamma * stressed + s_ba * 0.35;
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

/// Infer symmetric thresholds for a centered normal daily return. The
/// empirical LOT model in Chen, Lesmond & Wei (2007) needs return histories
/// to estimate two distinct thresholds. The quote, duration and leverage
/// adjustments here affect only the illustrative yield scenario.
#[inline]
pub fn evaluate_chen_lesmond_wei_lot_zero_return_bond_illiquidity<T: Real>(
    spec: &ChenLesmondWeiLotBondIlliquiditySpec<T>,
) -> ChenLesmondWeiLotBondIlliquidityAnalytics<T> {
    let one = T::one();
    let z = spec.zero_return_day_proportion_z;
    let quantile = if !(0. ..=1.).contains(&z.val()) {
        T::from_f64(f64::NAN)
    } else if z.val() < 1e-3 {
        // Avoid rounding a small probability mass away at the median.
        let u = z * z * std::f64::consts::PI;
        z * 1.253_314_137_315_500_3 * (one + u * (one / 12. + u * (7. / 480.)))
    } else {
        -ql_math::inv_norm_cdf((one - z) * 0.5)
    };
    let band = quantile * spec.latent_daily_return_volatility_sigma * 20_000.;
    let yield_comp_bps = spec.lot_yield_spread_loading_beta
        * (band + spec.quoted_bid_ask_spread_bps * 0.45)
        * (one + spec.bond_maturity_years_d * 0.06)
        * (one + spec.issuer_leverage_ratio_l * 0.85);

    ChenLesmondWeiLotBondIlliquidityAnalytics {
        lot_roundtrip_transaction_cost_bps: band,
        zero_return_threshold_band_bps: band,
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
    /// Signed exposure to intermediary capital shocks.
    pub bond_intermediary_capital_beta: T,
    /// Signed exposure to aggregate market wealth.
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
    /// Total scenario credit spread (in bps).
    pub total_predicted_corporate_bond_spread_bps: T,
}

/// Two-factor scenario inspired by He, Kelly & Manela (2017).
/// The inverse-capital risk aversion and 550 bp wealth premium are
/// assumptions. Empirical factor prices require return and shock histories.
#[inline]
pub fn evaluate_he_kelly_manela_intermediary_capital_bond_spread<T: Real>(
    spec: &HeKellyManelaIntermediaryBondSpreadSpec<T>,
) -> HeKellyManelaIntermediaryBondSpreadAnalytics<T> {
    let bps = T::from_f64(10_000.0);

    let eta = spec.primary_dealer_capital_ratio_eta;
    let gamma0 = spec.baseline_dealer_risk_aversion_gamma0;
    let sig_eta = spec.intermediary_capital_shock_vol_sigma_eta;
    let beta_eta = spec.bond_intermediary_capital_beta;
    let beta_w = spec.bond_market_wealth_beta;
    let loss_bps = spec.expected_default_loss_bps;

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
/// Financial Studies* 30(4), 1229–1269) asset pricing decomposition of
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

/// Amortize one half-spread per holding horizon. The grade multipliers
/// and market premium are scenario assumptions. Both betas are signed.
#[inline]
pub fn evaluate_bongaerts_de_jong_driessen_corporate_bond_liquidity_spread<T: Real>(
    spec: &BongaertsDeJongDriessenBondLiquiditySpec<T>,
) -> BongaertsDeJongDriessenBondLiquidityAnalytics<T> {
    let one = T::from_f64(1.0);
    let c_bps = spec.transaction_cost_half_spread_bps;
    let h_yr = spec.holding_horizon_years;
    let beta_liq = spec.systematic_liquidity_beta;
    let lam_liq = spec.liquidity_risk_price_bps;
    let beta_mkt = spec.equity_market_beta;
    let theta_hy = spec.speculative_grade_amplification;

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

/// Fixed-weight mortgage risk scenario. The life-cycle optimization in
/// Campbell & Cocco (2003) also needs wealth, the income process,
/// borrowing constraints and a moving policy.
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
    /// Scenario callable Treasury bond price $P_{\text{call}}$.
    pub callable_treasury_market_price: T,
    /// Naive apparent embedded call value $P_{\text{STRIPS}} - P_{\text{call}}$ (negative when puzzle holds).
    pub naive_implied_call_value: T,
    /// Liquidity- and tax-adjusted economic call option value.
    pub liquidity_adjusted_true_call_value: T,
    /// Net CTD, STRIPS and tax wedge in basis points of par.
    pub liquidity_tax_wedge_bps: T,
}

/// Illustrate the Longstaff (1992) puzzle using supplied price adjustments.
#[inline]
pub fn evaluate_longstaff_callable_treasury_negative_option_puzzle<T: Real>(
    spec: &LongstaffCallableTreasuryPuzzleSpec<T>,
) -> LongstaffCallableTreasuryPuzzleAnalytics<T> {
    let c_true = spec.embedded_call_intrinsic_vol_value;
    let wedge = spec.strips_illiquidity_premium
        + spec.deliverable_ctd_convenience_value
        + spec.tax_timing_straddle_benefit;
    let naive_call = c_true - wedge;
    let p_call = spec.strips_replicated_straight_price - naive_call;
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
    /// Event day relative to auction day `t = 0`.
    pub event_day_offset: T,
    /// Inverted V-shaped secondary-market yield concession in basis points (`Delta y_t`).
    pub yield_concession_bps: T,
    /// Price discount magnitude in basis points (`D_mod * Delta y_t`).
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

/// Symmetric concession scenario inspired by Lou, Yan & Zhang (2013).
/// The decay kernel is assumed. The return excludes trading costs.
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

/// Reduced-form rollover scenario inspired by He & Milbradt (2014).
/// The proximity and spread coefficients are illustrative. Solving for
/// equilibrium also needs dealer meeting rates and bargaining parameters.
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

/// Illustrative call and default charges with assumed logistic weights.
/// Acharya & Carpenter (2002) solve a stopping problem that also needs
/// the coupon, maturity, call schedule and joint rate and firm dynamics.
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

    // Scenario overlap between the two charges.
    let interaction = S::from_f64(0.38) * call_val * def_val / p_str;
    let bond_price = p_str - (call_val + def_val - interaction);

    AcharyaCarpenterCallableDefaultBondReport {
        standalone_call_option_value: call_val,
        standalone_default_option_value: def_val,
        call_default_interaction_reduction: interaction,
        callable_defaultable_bond_price: bond_price,
    }
}

/// Single refunding decision with an assumed waiting threshold.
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
    /// Call price plus refinancing costs and an assumed waiting premium.
    pub optimal_call_trigger_threshold: S,
    /// Signed savings from immediate refunding, net of transaction costs.
    pub net_refunding_savings_pv: S,
    /// Delayed-call option time-value premium retained by bondholders.
    pub delayed_call_option_premium: S,
    /// Bondholder value after the current call decision.
    pub callable_bond_equilibrium_price: S,
}

/// The issuer calls above the trigger and continues at equality. Holders
/// receive the call price on exercise or keep the straight bond otherwise.
/// The volatility and signaling adjustments are illustrative. King & Mauer
/// (2000, Journal of Business 73, 403–444) study observed call timing.
#[inline]
pub fn evaluate_king_mauer_callable_bond_refunding_efficiency<S: Real>(
    cfg: &KingMauerCallableRefundingSpec<S>,
) -> KingMauerCallableRefundingReport<S> {
    let straight = cfg.straight_bond_market_value;
    let strike = cfg.effective_call_price;
    let cost = cfg.refunding_transaction_cost;
    let wait = cfg.yield_volatility_sigma * 14.
        / (S::one() + cfg.credit_upgrade_refunding_incentive * 0.6);
    let trigger = strike + cost + wait;
    let holder = if straight.val() > trigger.val() {
        strike
    } else {
        straight
    };

    KingMauerCallableRefundingReport {
        optimal_call_trigger_threshold: trigger,
        net_refunding_savings_pv: straight - strike - cost,
        delayed_call_option_premium: (holder - strike).max_val(S::zero()),
        callable_bond_equilibrium_price: holder,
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

/// Illustrative risk-shifting scenario inspired by Leland (1998). The
/// unhedged agency cost is measured before applying the hedging policy.
#[inline]
pub fn evaluate_leland_agency_cost_risk_management_debt<S: Real>(
    spec: &LelandAgencyRiskManagementSpec<S>,
) -> LelandAgencyRiskManagementMetrics<S> {
    let sig_l = spec.low_risk_asset_volatility;
    let sig_h = spec.high_risk_asset_volatility.max_val(sig_l);
    let tau = spec.corporate_tax_rate;
    let alpha_bc = spec.bankruptcy_cost_fraction;
    let h_eff = spec.risk_management_efficiency;

    let vol_wedge = sig_h - sig_l;
    let eff_vol = sig_h - h_eff * S::from_f64(0.75) * vol_wedge;

    let v_shift = S::from_f64(54.0)
        * (S::one() + S::from_f64(1.4) * vol_wedge)
        * (S::one() - S::from_f64(0.35) * h_eff);
    let agency_cost_pct =
        S::from_f64(100.0) * vol_wedge * (S::from_f64(0.18) * alpha_bc + S::from_f64(0.12) * tau);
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

/// Long-dated issuance scenario inspired by Badoer & James (2016).
/// The spread adjustments, make-whole benefit and propensity coefficients
/// are illustrative. An empirical fit requires observed issuance data.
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

/// Normal bond-price scenario for calling at the contractual strike
/// or repurchasing below par. All prices are per 100 par.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MauerLewellenTaxTimingBondSpec<S> {
    /// Straight non-callable bond price `P_straight` per 100 par (e.g. 98.5).
    pub straight_bond_price: S,
    /// Contractual call price `K_call` per 100 par (e.g. 103.0).
    pub contractual_call_price: S,
    /// Bond price volatility `sigma_p` (price points over refunding horizon, e.g. 8.4).
    pub bond_price_volatility: S,
    /// Corporate marginal tax rate in [0, 1].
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

/// Price the two positive after-tax cash differences using a normal
/// price with the supplied horizon standard deviation and unit discount.
/// The repurchase leg assumes a benefit of the tax rate times the discount
/// to par. These are illustrative cash flows, independent of tax law.
#[inline]
pub fn evaluate_mauer_lewellen_tax_timing_callable_bond<S: Real>(
    spec: &MauerLewellenTaxTimingBondSpec<S>,
) -> MauerLewellenTaxTimingBondMetrics<S> {
    let p_str = spec.straight_bond_price;
    let tau = spec.corporate_tax_rate;
    let option = |gap: S, weight: S| {
        bachelier_price(
            gap * weight,
            spec.refunding_transaction_cost,
            spec.bond_price_volatility * weight,
            S::one(),
            S::one(),
            true,
        )
    };
    let issuer_call_option_value = option(p_str - spec.contractual_call_price, S::one() - tau);
    let tax_timing_repurchase_option_value = option(S::from_f64(100.) - p_str, tau);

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
    /// Assumed short-rate threshold $r^*$ triggering refunding.
    pub critical_refunding_rate_threshold: S,
    /// Cumulative first-passage probability of calling the bond within horizon $H$.
    pub cumulative_call_probability: S,
    /// Discounted gross coupon savings net of call outlay (per 100 par).
    pub refunding_option_value_pct: S,
    /// Callable corporate bond fair value $V_{\text{callable}}$ (per 100 par).
    pub callable_bond_fair_value_pct: S,
}

/// Short-rate scenario inspired by Sarkar (2001), whose trigger depends on
/// firm value. The assumed trigger scales after-tax coupon savings by a
/// drift and volatility adjustment. The forecast probability is for the
/// supplied horizon. Option value uses perpetual first passage at constant
/// discount rate r₀ with the original bond tenor held fixed at exercise.
#[inline]
pub fn evaluate_sarkar_callable_bond_refunding_probability<S: Real>(
    spec: &SarkarCallableRefundingSpec<S>,
) -> SarkarCallableRefundingMetrics<S> {
    let r0 = spec.spot_short_rate;
    let sig = spec.rate_volatility.max_val(S::zero());
    let h = spec.refunding_horizon.max_val(S::zero());
    let t_mat = spec.bond_maturity.max_val(h);
    let nu = spec.rate_drift - sig * sig * 0.5;
    let root = ql_math::scaled_math::hypot(nu, (r0 * 2.).sqrt() * sig);
    // Keep the assumed policy separate from the discount to a lower barrier.
    let weight = if nu.val() < 0. {
        (root - nu) / (root - nu + sig * sig)
    } else {
        r0 * 2. / (r0 * 2. + root + nu)
    };
    let after_tax_coupon = spec.coupon_rate * (S::one() - spec.corporate_tax_rate);
    let total_call_outlay = spec.call_price * (S::one() + spec.refunding_cost_rate);
    let r_star = after_tax_coupon / total_call_outlay * weight;
    let call_prob = crate::coco_bond::lower_barrier(r0, r_star, nu, sig)(h).0;
    let straight = |r: S| spec.coupon_rate * annuity(r, t_mat) + (-r * t_mat).exp();
    let straight_bond = straight(r0);
    let refund_option = if r0.val() <= r_star.val() {
        (straight_bond - total_call_outlay).max_val(S::zero())
    } else if r_star.val() <= 0. || (sig.val() == 0. && nu.val() >= 0.) {
        S::zero()
    } else {
        // E[exp(-r₀ τ)] = (r*/r₀)^a, with σ²a²/2 − νa = r₀.
        let exponent = if nu.val() <= 0. {
            r0 * 2. / (root - nu)
        } else {
            (root + nu) / sig / sig
        };
        let log_ratio = if r_star.val() > r0.val() * 0.5 {
            ((r_star - r0) / r0).ln_1p()
        } else {
            r_star.ln() - r0.ln()
        };
        let surplus = (straight(r_star) - total_call_outlay).max_val(S::zero());
        surplus * (exponent * log_ratio).exp()
    };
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

// A call and the complementary claim min(S_T,K) in present-value units.
// For deep exercise, retain the two positive, truncated cash contributions.
fn call_and_capped<T: Real>(spot: T, strike: T, vol: T, t: T, rate: T) -> (T, T) {
    let c = black_scholes_price(spot, strike, vol, t, rate, T::zero(), true);
    let capped = if c.val() <= spot.val() * 0.5 {
        spot - c
    } else {
        -spot * black_scholes_delta(spot, strike, vol, t, rate, T::zero(), false)
            - strike * black_scholes_delta(strike, spot, vol, t, T::zero(), rate, false)
    };
    (c, capped)
}

/// Merton debt floor with an illustrative composite call volatility and
/// agency surplus. One quarter of the surplus accrues to the callable bond.
#[inline]
pub fn evaluate_narayanan_lim_zero_coupon_call_provision<S: Real>(
    spec: &NarayananLimZeroCallableSpec<S>,
) -> NarayananLimZeroCallableMetrics<S> {
    let v0 = spec.firm_asset_value;
    let t_mat = spec.maturity_years.max_val(S::zero());
    let t_call = spec.call_horizon_years.max_val(S::zero()).min_val(t_mat);
    let sig_v = spec.asset_volatility.max_val(S::zero());
    let r = spec.risk_free_rate;
    let (_, noncallable_val) = call_and_capped(v0, spec.bond_face_value, sig_v, t_mat, r);
    let comp_vol =
        ql_math::scaled_math::hypot(sig_v * 0.5, spec.rate_volatility * (t_mat - t_call));
    let k_call = spec.call_redemption_price;
    let (call_opt, capped) = call_and_capped(noncallable_val, k_call, comp_vol, t_call, r);
    let nd1_c = black_scholes_delta(
        noncallable_val,
        k_call,
        comp_vol,
        t_call,
        r,
        S::zero(),
        true,
    );
    let agency_surplus = spec.agency_growth_benefit * v0 * nd1_c * 0.15;
    let callable_val = capped + agency_surplus * 0.25;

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
    /// Issuer delivery option on the premium-inclusive repurchase price.
    pub issuer_delivery_option_value: S,
    /// Expected sinking-fund retirement cost to the firm (per 100 par).
    pub expected_sinking_retirement_cost: S,
    /// Equilibrium sinking-fund corporate bond value (per 100 par).
    pub sinking_fund_bond_value: S,
}

/// Single delivery-date proxy. The retiring slice costs the lesser of the
/// premium-inclusive repurchase price and the sinking-fund strike. Both
/// the retired and outstanding slices are valued per 100 original par.
/// The accumulation premium is included in repurchase proceeds.
#[inline]
pub fn evaluate_ho_singer_sinking_fund_delivery_option<S: Real>(
    spec: &HoSingerSinkingFundSpec<S>,
) -> HoSingerSinkingFundMetrics<S> {
    let b0 = spec.straight_bond_market_price;
    let alpha = spec
        .sinking_fund_retirement_fraction
        .max_val(S::zero())
        .min_val(S::one());
    let b_rep = b0 * (S::one() + spec.open_market_accumulation_premium);
    let (delivery, cost) = call_and_capped(
        b_rep,
        spec.sinking_fund_call_price,
        spec.bond_price_volatility,
        spec.delivery_horizon_years,
        spec.risk_free_rate,
    );
    let deliv_option = alpha * delivery;
    let exp_retire_cost = alpha * cost;
    let sf_bond_val = (S::one() - alpha) * b0 + exp_retire_cost;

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

/// The repeated-refinancing proxy attenuates the one-time premium by
/// σ√T / (σ√T + cost), subject to the immediate refinancing price ceiling.
#[inline]
pub fn evaluate_dunn_spatt_callable_refinancing_cost_cap<S: Real>(
    spec: &DunnSpattRefinancingCapSpec<S>,
) -> DunnSpattRefinancingCapMetrics<S> {
    let b0 = spec.straight_bond_value;
    let cost = spec.refinancing_cost_ratio.max_val(S::zero());
    let k_eff = spec.contractual_call_price * (S::one() + cost);
    let sig = spec.bond_volatility.max_val(S::zero());
    let t = spec.call_horizon_years.max_val(S::zero());
    let (call, capped) = call_and_capped(b0, k_eff, sig, t, spec.risk_free_rate);
    let intrinsic = (b0 - k_eff).max_val(S::zero());
    let c_one = call.max_val(intrinsic);
    let (c_net, v_call) = if cost.val() == 0. {
        (c_one, capped.min_val(k_eff))
    } else {
        let width = if t.val() > 0. {
            sig * t.sqrt()
        } else {
            S::zero()
        };
        let attenuated = call * (width / (width + cost));
        (
            attenuated.max_val(intrinsic),
            (capped + call * (cost / (width + cost))).min_val(k_eff),
        )
    };

    DunnSpattRefinancingCapMetrics {
        effective_refinancing_cap_price: k_eff,
        one_time_call_option_value: c_one,
        repeated_refinancing_call_value: c_net,
        callable_debt_value: v_call,
    }
}

/// Issuer call and holder put with the same European exercise date.
/// No intervening coupons or separate notice dates are supplied.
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
    /// Zero for ordered strikes and a common exercise date.
    pub call_put_interaction_value: S,
    /// Net callable-puttable bond value $V_{\text{CP}} = B_{\text{straight}} - C + P + \Delta V_{\text{interaction}}$.
    pub callable_puttable_bond_value: S,
}

/// The exercise payoff is the bond value clipped to the two strikes.
/// See [Ben-Ameur et al. (2007), Eq. (5)](https://www.iro.umontreal.ca/~lecuyer/ift6521/callput.pdf).
#[inline]
pub fn evaluate_jordan_jorgensen_kuipers_callable_puttable_bond<S: Real>(
    spec: &JordanJorgensenKuipersBondSpec<S>,
) -> JordanJorgensenKuipersBondMetrics<S> {
    let b_val = spec.straight_bond_value;
    let k_call = spec.call_strike_price;
    let k_put = spec.put_strike_price;
    let sig = spec.bond_price_volatility;
    let r = spec.risk_free_rate;
    let t = spec.option_horizon_years;
    let (c_val, capped) = call_and_capped(b_val, k_call, sig, t, r);
    let p_val = black_scholes_price(b_val, k_put, sig, t, r, S::zero(), false);

    JordanJorgensenKuipersBondMetrics {
        standalone_call_value: c_val,
        standalone_put_value: p_val,
        call_put_interaction_value: S::zero(),
        callable_puttable_bond_value: capped + p_val,
    }
}

/// One European bond-price call with separate tax and agency assumptions.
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

/// Apply Black pricing at zero carry and unit discount. Tax and agency
/// multipliers are illustrative, with no calibration to King's (2002) sample.
#[inline]
pub fn evaluate_king_callable_coupon_bond_agency_tax_value<S: Real>(
    spec: &KingCallableBondAgencyTaxSpec<S>,
) -> KingCallableBondAgencyTaxMetrics<S> {
    let b_nc = spec.straight_coupon_bond_price;
    let t_c = spec.call_horizon_years;
    let (c_rate, capped) = call_and_capped(
        b_nc,
        spec.effective_call_price,
        spec.bond_return_volatility,
        t_c,
        S::zero(),
    );
    let c_tax = c_rate * 0.45 * spec.tax_advantage_differential;
    let v_agency = b_nc * 0.065 * spec.agency_cost_mitigation_rate * -(-t_c * 0.25).exp_m1();
    let v_callable = capped - c_tax + v_agency;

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
/// corporate bonds," *Journal of Banking & Finance* 16(4), 687–703.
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

/// Illustrative call charge for a protected bond. Kish & Livingston
/// (1992) study the presence of a call feature. The attenuation and
/// surcharge here are assumptions for a given call window.
#[inline]
pub fn evaluate_kish_livingston_callable_debt_determinants_value<S: Real>(
    spec: &KishLivingstonCallableBondSpec<S>,
) -> KishLivingstonCallableBondMetrics<S> {
    let y_tsy = spec.benchmark_treasury_yield;
    let sig_r = spec.interest_rate_volatility;
    let t_def = spec.call_deferment_years;
    let t_mat = spec.maturity_years;
    let s_cred = spec.corporate_credit_spread;

    let callable_window = (t_mat - t_def).max_val(S::zero());
    let def_atten = (-S::from_f64(0.14) * t_def).exp() * (callable_window / t_mat);
    let call_opt_price = S::from_f64(100.0)
        * sig_r
        * t_def.sqrt()
        * callable_window
        * def_atten
        * (S::one() + S::from_f64(3.5) * y_tsy)
        / (S::one() + S::from_f64(8.0) * s_cred);

    let call_spread_bps = call_opt_price * 100. / annuity(y_tsy + s_cred, t_mat);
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

fn exercise_probability<T: Real>(gap: T, width: T, cdf: impl FnOnce(T) -> T) -> T {
    if width.val() != 0. {
        cdf(gap / width)
    } else if gap.val() > 0. {
        T::one()
    } else if gap.val() < 0. {
        T::zero()
    } else {
        T::from_f64(0.5)
    }
}

/// Illustrative duration reductions with a fixed 6.5% rate threshold.
/// The inputs do not specify the firm payout and tax rates or exercise
/// policy needed for the structural model of Sarkar & Hong (2004).
#[inline]
pub fn evaluate_sarkar_hong_callable_corporate_bond_effective_duration<S: Real>(
    spec: &SarkarHongCallableDurationSpec<S>,
) -> SarkarHongCallableDurationMetrics<S> {
    let r = spec.risk_free_rate;
    let v_d = spec.firm_coverage_ratio;
    let sig_r = spec.interest_rate_volatility;
    let sig_v = spec.asset_value_volatility;
    let d_str = spec.straight_bond_duration;

    let p_def = exercise_probability(-v_d.ln(), sig_v, S::norm_cdf);
    let d_def_red = d_str * 0.35 * p_def;

    let gap = S::from_f64(0.065) - r;
    let p_call = exercise_probability(gap, sig_r, |z| (z + (v_d - S::one()) * 0.45).norm_cdf());
    let d_call_red = (d_str - d_def_red) * S::from_f64(0.48) * p_call;

    let d_eff = d_str - d_def_red - d_call_red;
    let neg_conv = if sig_r.val() == 0. {
        if gap.val() == 0. {
            S::from_f64(f64::NAN)
        } else {
            S::zero()
        }
    } else {
        let z_call = gap / sig_r + (v_d - S::one()) * 0.45;
        d_str * z_call.norm_pdf() / (sig_r * 100.)
    };

    SarkarHongCallableDurationMetrics {
        default_risk_duration_reduction: d_def_red,
        call_option_duration_compression: d_call_red,
        effective_callable_bond_duration: d_eff,
        callable_negative_convexity_index: neg_conv,
    }
}

/// European receiver scenario for callable U.S. Treasury bonds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlissRonnCallableTreasurySpec<S> {
    /// Non-callable stripped forward par yield $y_{\text{fwd}}$ over the 5-year call window (e.g., 0.052).
    pub forward_tail_par_yield: S,
    /// Callable Treasury coupon rate $c_{\text{bond}}$ (e.g., 0.060).
    pub callable_bond_coupon_rate: S,
    /// Common exercise and redemption horizon in years.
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
    /// Option premium divided by a delta-adjusted duration proxy (bps).
    /// Undefined (NaN) when the duration vanishes.
    pub option_adjusted_spread_wedge_bps: S,
    /// Exercise probability under the forward annuity measure.
    /// Deterministic equality counts as one half.
    pub notice_date_call_probability: S,
}

/// Use the forward yield as a flat discount rate before exercise and pay
/// continuous coupons until then. At exercise the straight tail is worth
/// 100 times one plus the coupon gap times the supplied tail annuity.
/// A separate notice lag, the Bermudan exercise policy of Bliss & Ronn and
/// a market OAS fit require additional dates, curve data and a bond quote.
#[inline]
pub fn evaluate_bliss_ronn_callable_treasury_implied_volatility_spread<S: Real>(
    spec: &BlissRonnCallableTreasurySpec<S>,
) -> BlissRonnCallableTreasuryMetrics<S> {
    let f = spec.forward_tail_par_yield;
    let k = spec.callable_bond_coupon_rate;
    let t = spec.time_to_first_call_years;
    let vol = spec.forward_yield_volatility;
    let a = spec.tail_annuity_duration;
    let df = (-f * t).exp();
    let cash = df * a * 100.;
    let receiver = black76_price(f, k, vol, t, cash, false);
    // Receiver-payer parity leaves par less the payer on the callable tail.
    let payer = black76_price(f, k, vol, t, cash, true);
    let callable_price = (k * annuity(f, t) + df) * 100. - payer;
    let width = if t.val() > 0. {
        vol * t.sqrt()
    } else {
        S::zero()
    };
    let probability = ql_vol::black76_digital_with_difference(f, k, f - k, width, S::one(), false);
    let delta = black_scholes_delta(f, k, vol, t, S::zero(), S::zero(), true);
    let duration = t + a * delta;
    let oas_wedge_bps = if duration.val() == 0. {
        S::from_f64(f64::NAN)
    } else {
        receiver * 100. / duration
    };

    BlissRonnCallableTreasuryMetrics {
        embedded_call_option_value: receiver,
        callable_treasury_fair_price: callable_price,
        option_adjusted_spread_wedge_bps: oas_wedge_bps,
        notice_date_call_probability: probability,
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

/// Illustrate an announcement at which bondholders receive the strike.
/// Their pre-announcement value is a probability-weighted average of
/// straight value and strike. Refunding costs and covenant relief belong
/// to the issuer. The threshold and probability are scenario assumptions.
#[inline]
pub fn evaluate_vu_nonconvertible_bond_call_delay_wealth_transfer<S: Real>(
    spec: &VuNonconvertibleBondCallDelaySpec<S>,
) -> VuNonconvertibleBondCallDelayMetrics<S> {
    let v_str = spec.straight_bond_value_pct;
    let k_call = spec.contractual_call_price_pct;
    let c_ref = spec.refunding_transaction_cost_pct;
    let g_cov = spec.covenant_relief_tax_gain_pct;
    let sig_r = spec.interest_rate_volatility;

    // Transaction costs and waiting option raise the call trigger above K_call, mitigated by covenant relief
    let option_wait_wedge = S::from_f64(145.0) * sig_r * (S::one() + S::from_f64(0.35) * c_ref);
    let delay_prem = (c_ref + option_wait_wedge - g_cov * 0.45).max_val(S::zero());
    let v_trig = k_call + delay_prem;

    let hold_prob = exercise_probability(v_trig - v_str, sig_r * 80., S::norm_cdf);
    let bondholder_transfer = (k_call - v_str) * hold_prob;
    let shareholder_npv = v_str - k_call - c_ref + g_cov;

    VuNonconvertibleBondCallDelayMetrics {
        optimal_call_trigger_pct: v_trig,
        call_delay_premium_pct: delay_prem,
        bondholder_announcement_wealth_transfer_pct: bondholder_transfer,
        net_shareholder_refunding_npv_pct: shareholder_npv,
    }
}

/// Corporate refunding scenario with call notice and financing costs.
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
    /// Scenario yield surcharge in bps. A contractual yield to call
    /// requires the call date, redemption cash and market quote.
    pub yield_to_call_spread_bps: S,
}

/// Apply a probability-weighted loss only above the friction-adjusted
/// call cap. The delay and spread coefficients are illustrative, with
/// no calibration to Ederington & Stock (2002).
#[inline]
pub fn evaluate_ederington_stock_refunding_call_optimal_delay_yield<S: Real>(
    spec: &EderingtonStockRefundingCallDelaySpec<S>,
) -> EderingtonStockRefundingCallDelayMetrics<S> {
    let c = spec.bond_coupon_rate;
    let y_ref = spec.prevailing_refunding_yield;
    let sig_y = spec.interest_rate_volatility;
    let friction = spec.notice_and_refunding_friction;
    let t_mat = spec.remaining_maturity_years;
    let duration_proxy = annuity(y_ref, t_mat);
    let friction_yield_wedge = friction / duration_proxy;
    let vol_delay_wedge = S::from_f64(1.35) * sig_y * (t_mat / (S::one() + t_mat)).sqrt();
    let optimal_call_threshold_spread_bps =
        (friction_yield_wedge + vol_delay_wedge) * S::from_f64(10_000.0);

    let straight_pv_pct = S::from_f64(100.0) * (S::one() + (c - y_ref) * duration_proxy);
    let call_prob = exercise_probability(c - y_ref - friction_yield_wedge, sig_y, |z| {
        logistic_sigmoid(z * 1.8)
    });
    let call_delay_option_value_pct = S::from_f64(100.0)
        * (vol_delay_wedge * duration_proxy * (S::one() - S::from_f64(0.35) * call_prob)
            + S::from_f64(0.25) * friction * call_prob);
    let intrinsic_call_cap =
        S::from_f64(100.0) * (S::one() + friction) + call_delay_option_value_pct;
    let callable_bond_price_pct =
        straight_pv_pct - call_prob * (straight_pv_pct - intrinsic_call_cap).max_val(S::zero());
    let yield_to_call_spread_bps = optimal_call_threshold_spread_bps * call_prob
        + S::from_f64(18.0) * sig_y * S::from_f64(100.0);

    EderingtonStockRefundingCallDelayMetrics {
        optimal_call_threshold_spread_bps,
        call_delay_option_value_pct,
        callable_bond_price_pct,
        yield_to_call_spread_bps,
    }
}

/// Interest rate uncertainty and issuance friction scenario.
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

/// The option charge scales with the square root of the exercisable
/// fraction of the term. The friction split and issuance response are
/// scenario assumptions inspired by Crabbe (1991, FEDS 155).
#[inline]
pub fn evaluate_crabbe_callable_corporate_bond_interest_rate_uncertainty<S: Real>(
    spec: &CrabbeCallableCorporateBondUncertaintySpec<S>,
) -> CrabbeCallableCorporateBondUncertaintyMetrics<S> {
    let y0 = spec.straight_bond_par_yield;
    let sig_r = spec.interest_rate_volatility;
    let t_lock = spec.call_protection_years;
    let agency_bps = spec.agency_hedging_friction_bps;
    let t_mat = spec.bond_maturity_years;

    let exercise_window = (t_mat - t_lock).max_val(S::zero());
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

/// Yield scenario at one fixed maturity. Rates are decimals, duration is
/// modified duration in years, and convexity is P″/P in years squared.
/// The yield level already includes the quoted liquidity premium.
/// The signed shock is a parallel yield change. A cut has negative sign.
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
        if values.iter().any(|x| !x.all_lanes_finite()) {
            return Err("non-finite parameter");
        }
        if self.maturity.val() < 0. {
            return Err("maturity must be non-negative");
        }
        Ok(())
    }
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BauerRudebuschQeSignalingMetrics<S: Real = f64> {
    /// Yield after the shock.
    pub yield_response: S,
    /// Approximate price change divided by the pre-shock price.
    pub price_impact: S,
    /// The supplied premium, held fixed in this signaling-only scenario.
    pub term_premium: S,
    /// First-order contribution to the fractional price change.
    pub qe_duration_effect: S,
}

/// A supplied rate-path shock at fixed term premium. This uses the
/// [Bauer–Rudebusch decomposition](https://www.frbsf.org/wp-content/uploads/sites/4/wp11-21bk.pdf#page=12).
/// The inputs do not identify a causal response to a purchase amount.
/// Duration and convexity already refer to the supplied maturity.
#[inline]
pub fn evaluate_bauer_rudebusch_qe_signaling<S: Real>(
    spec: &BauerRudebuschQeSignalingSpec<S>,
) -> BauerRudebuschQeSignalingMetrics<S> {
    let q = spec.qe_shock;
    let price_impact = S::sum_products(&[
        (
            ql_ad::ScaledJetCoeff::from_f64(-1.),
            [spec.duration, q, S::one()],
        ),
        (ql_ad::ScaledJetCoeff::from_f64(0.5), [spec.convexity, q, q]),
    ]);
    BauerRudebuschQeSignalingMetrics {
        yield_response: spec.yield_level + q,
        price_impact,
        term_premium: spec.liquidity_premium,
        qe_duration_effect: -spec.duration * q,
    }
}
