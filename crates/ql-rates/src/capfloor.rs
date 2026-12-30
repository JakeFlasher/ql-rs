use crate::dated_optionlet_strip::NestedStrip;
use ql_ad::{Real, ScaledJetCoeff as Wide, TapeScope, TapeVar};
use ql_curves::{DiscountCurve, YieldTermStructure, discount_growth};
use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum RatesError {
    #[error("invalid rates calibration input: {0}")]
    InvalidInput(String),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CapFloorLet {
    pub notional: f64,
    pub strike: f64,
    pub fixing_time: f64,
    pub start_time: f64,
    pub end_time: f64,
    pub pay_time: f64,
    pub accrual: f64,
    pub is_cap: bool,
}
#[derive(Clone, Debug, PartialEq)]
pub struct IborCapFloor {
    pub caplets: Vec<CapFloorLet>,
}

// Price with the signed cash annuity. If its factors have opposing scales,
// combine them before rounding and leave only an exact power of two outside.
pub(crate) fn option_factors<T: Real>(
    notional: f64,
    accrual: f64,
    discount: T,
    gearing: T,
) -> (T, f64) {
    let base = discount.val() * accrual;
    let annuity = base * gearing.val();
    if base.is_normal() && annuity.is_normal() && (notional * annuity).is_normal() {
        return (discount * accrual * gearing * notional, 1.);
    }
    let amount = Wide::from_f64(notional) * accrual;
    let e = (amount * discount.val() * gearing.val()).exp2;
    let outside = (e - e.clamp(-1021, 1023)).clamp(-1074, 1023);
    let cash = T::sum_products(&[(amount.scale_exp2(-outside), [discount, gearing])]);
    (cash, Wide::from_f64(1.).scale_exp2(outside).to_f64())
}

pub(crate) fn option_pv<T: Real>(notional: f64, annuity: T, price: impl FnOnce(T) -> T) -> T {
    if (notional * annuity.val()).is_normal() {
        price(annuity * notional)
    } else {
        price(T::from_f64(notional)) * annuity
    }
}

fn growth<T: Real>(fwd: &impl YieldTermStructure<T>, t0: f64, t1: f64) -> T {
    discount_growth(
        fwd,
        t0,
        fwd.discount_factor(t0),
        t1,
        fwd.discount_factor(t1),
    )
}

#[derive(Clone, Copy)]
struct CapletTerms<'a, T: Real> {
    caplet: &'a CapFloorLet,
    forward: T,
    discount: T,
}

impl<'a, T: Real> CapletTerms<'a, T> {
    fn new(
        c: &'a CapFloorLet,
        ois: &impl YieldTermStructure<T>,
        fwd: &impl YieldTermStructure<T>,
    ) -> Self {
        Self {
            caplet: c,
            forward: growth(fwd, c.start_time, c.end_time) / c.accrual,
            discount: ois.discount_factor(c.pay_time),
        }
    }

    fn cash(self) -> (T, f64) {
        option_factors(
            self.caplet.notional,
            self.caplet.accrual,
            self.discount,
            T::one(),
        )
    }

    fn bachelier(self, vol: T) -> T {
        let (cash, remaining) = self.cash();
        ql_vol::bachelier_price(
            self.forward,
            T::from_f64(self.caplet.strike),
            vol,
            T::from_f64(self.caplet.fixing_time),
            cash,
            self.caplet.is_cap,
        ) * remaining
    }
}

#[derive(Clone, Copy)]
struct StickyRatchetStepTerms<T: Real> {
    step_dt: f64,
    b_dt: T,
    sqrt_var_dx: T,
    decay_dt: T,
    shift_x_rn: T,
    b_tau: T,
    half_b2_vx: T,
    p_ois_ratio: T,
    fwd_growth: T,
    df_t0_curve: T,
    tau_vec: f64,
    half_var_int: T,
    int_x_z_x_loading: T,
    sqrt_cond_var_int: T,
}

impl IborCapFloor {
    pub fn from_schedule(notional: f64, strike: f64, period_times: &[f64], is_cap: bool) -> Self {
        let mut caplets = Vec::with_capacity(period_times.len().saturating_sub(1));
        for w in period_times.windows(2) {
            let tau = w[1] - w[0];
            caplets.push(CapFloorLet {
                notional,
                strike,
                fixing_time: w[0],
                start_time: w[0],
                end_time: w[1],
                pay_time: w[1],
                accrual: if tau > 0. { tau } else { 1e-12 },
                is_cap,
            });
        }
        Self { caplets }
    }
    pub fn price_bachelier<T: Real, D: YieldTermStructure<T>, F: YieldTermStructure<T>>(
        &self,
        ois: &D,
        fwd: &F,
        vols: &[T],
    ) -> T {
        self.caplets
            .iter()
            .enumerate()
            .fold(T::zero(), |sum, (j, c)| {
                let vol = vols.get(j).copied().unwrap_or_else(T::zero);
                sum + CapletTerms::new(c, ois, fwd).bachelier(vol)
            })
    }
    pub fn price_shifted_black76<T: Real, D: YieldTermStructure<T>, F: YieldTermStructure<T>>(
        &self,
        ois: &D,
        fwd: &F,
        vols: &[T],
        shift: f64,
    ) -> T {
        self.caplets
            .iter()
            .enumerate()
            .fold(T::zero(), |sum, (j, c)| {
                let terms = CapletTerms::new(c, ois, fwd);
                let (cash, remaining) = terms.cash();
                sum + ql_vol::black76_price_with_difference(
                    terms.forward + shift,
                    T::from_f64(c.strike + shift),
                    terms.forward - c.strike,
                    vols.get(j).copied().unwrap_or_else(T::zero),
                    T::from_f64(c.fixing_time),
                    cash,
                    c.is_cap,
                ) * remaining
            })
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct CalibratedCapletVolCurve {
    pub caplet_vols: Vec<f64>,
    pub ift_jacobian: Vec<Vec<f64>>,
    pub quotes: Vec<(IborCapFloor, f64)>,
}
impl CalibratedCapletVolCurve {
    pub fn bootstrap_bachelier(
        ois: &DiscountCurve<f64>,
        fwd: &DiscountCurve<f64>,
        quotes: &[(IborCapFloor, f64)],
    ) -> Result<Self, String> {
        if quotes.is_empty() {
            return Err("empty quote strip".into());
        }
        let m = quotes.len();
        let mut terms = Vec::with_capacity(m);
        for (i, (cap, vol)) in quotes.iter().enumerate() {
            let (c, prefix) = cap.caplets.split_last().ok_or("empty cap/floor quote")?;
            if !vol.is_finite()
                || *vol < 0.0
                || prefix.len() != i
                || (i > 0 && (c.fixing_time == 0. || prefix != quotes[i - 1].0.caplets))
                || ![
                    c.notional,
                    c.strike,
                    c.fixing_time,
                    c.start_time,
                    c.end_time,
                    c.pay_time,
                    c.accrual,
                ]
                .iter()
                .all(|x| x.is_finite())
                || c.notional <= 0.0
                || c.fixing_time < 0.0
                || c.start_time < c.fixing_time
                || c.end_time <= c.start_time
                || c.pay_time < c.end_time
                || c.accrual <= 0.0
            {
                return Err("each finite nested quote must add one identifiable caplet".into());
            }
            terms.push(CapletTerms::new(c, ois, fwd));
        }

        let mut vols = Vec::with_capacity(m);
        let mut ift = vec![vec![0.; m]; m];
        let mut previous_vega = Wide::ZERO;
        let mut strip = NestedStrip::new(crate::OptionletModel::Normal, m);
        for (i, &(_, flat)) in quotes.iter().enumerate() {
            let term = terms[i];
            let c = term.caplet;
            let pillar = strip
                .push::<true>(
                    term.forward,
                    c.strike,
                    c.fixing_time,
                    Wide::from_f64(c.notional) * c.accrual * term.discount,
                    c.is_cap,
                    flat,
                )
                .map_err(|e| e.to_string())?;
            if !pillar.quote_vega.to_f64().is_finite() {
                return Err("non-finite cap/floor quote value or vega".into());
            }
            if c.fixing_time == 0. {
                // Legacy deterministic first caplet has no quote-volatility risk.
                vols.push(1e-6);
            } else {
                let vega = pillar.pillar_vega;
                if !vega.to_f64().is_finite() || vega.to_f64() <= 0. {
                    return Err("unidentifiable caplet volatility".into());
                }
                // Each caplet premium is the difference of adjacent flat-vol premiums.
                ift[i][i] = (pillar.quote_vega / vega).to_f64();
                if i > 0 && !previous_vega.is_zero() {
                    ift[i][i - 1] = (-previous_vega / vega).to_f64();
                }
                if ift[i].iter().any(|x| !x.is_finite()) {
                    return Err("non-finite caplet volatility sensitivity".into());
                }
                vols.push(pillar.volatility);
            }
            previous_vega = pillar.quote_vega;
        }
        Ok(Self {
            caplet_vols: vols,
            ift_jacobian: ift,
            quotes: quotes.to_vec(),
        })
    }
    /// Strict strip admission: each new pillar must have nonzero volatility sensitivity.
    pub fn try_bootstrap_bachelier(
        ois: &DiscountCurve<f64>,
        fwd: &DiscountCurve<f64>,
        quotes: &[(IborCapFloor, f64)],
    ) -> Result<Self, String> {
        if quotes
            .iter()
            .any(|(cap, _)| cap.caplets.iter().any(|c| c.fixing_time <= 0.0))
        {
            return Err("deterministic caplets do not identify volatility pillars".into());
        }
        Self::bootstrap_bachelier(ois, fwd, quotes)
    }

    pub fn bootstrap_bachelier_typed(
        ois: &DiscountCurve<f64>,
        fwd: &DiscountCurve<f64>,
        quotes: &[(IborCapFloor, f64)],
    ) -> Result<Self, RatesError> {
        Self::bootstrap_bachelier(ois, fwd, quotes).map_err(RatesError::InvalidInput)
    }

    pub fn value_and_par_cap_vega<F: FnOnce(&[TapeVar<f64>]) -> TapeVar<f64>>(
        &self,
        pricer: F,
    ) -> (f64, Vec<f64>) {
        let (value, gradient) = TapeScope::value_and_gradient(&self.caplet_vols, pricer);
        let mut q = vec![0.; self.ift_jacobian.len()];
        for (j, g) in gradient.into_iter().enumerate() {
            for (k, v) in q.iter_mut().take(j + 1).enumerate() {
                *v += g * self.ift_jacobian[j][k];
            }
        }
        (value, q)
    }
}
pub type CapletVolStripper = CalibratedCapletVolCurve;

#[derive(Clone, Debug, PartialEq)]
pub struct RangeAccrualSpec<T: Real = f64> {
    pub notional: T,
    pub coupon_rate: T,
    pub accrual_fraction: f64,
    pub pay_time: f64,
    pub fixing_times: Vec<f64>,
    pub rate_tenor: f64,
    pub lower_bound: T,
    pub upper_bound: T,
    pub atm_normal_vol: T,
    pub smile_skew: T,
    pub timing_correlation: T,
}

pub fn price_range_accrual_coupon<T: Real, D: YieldTermStructure<T>, F: YieldTermStructure<T>>(
    spec: &RangeAccrualSpec<T>,
    ois: &D,
    fwd: &F,
) -> T {
    if spec.fixing_times.is_empty()
        || spec.pay_time <= 0.0
        || spec.accrual_fraction <= 0.0
        || spec.lower_bound.val() >= spec.upper_bound.val()
    {
        return T::zero();
    }
    let delta = spec.rate_tenor.max(1e-4);
    let vol_sq = spec.timing_correlation * spec.atm_normal_vol * spec.atm_normal_vol;
    let mut prob = T::zero();
    for &tm in &spec.fixing_times {
        let f = growth(fwd, tm, tm + delta) / delta;
        let adj = f + T::from_f64(delta) / (T::one() + f * delta).max_val(T::from_f64(1e-8))
            * vol_sq
            * tm
            * ((tm + delta - spec.pay_time) / delta);
        let sqrt_tm = tm.max(0.).sqrt();
        let std_dev = spec.atm_normal_vol * sqrt_tm;
        let skew = spec.smile_skew * sqrt_tm;
        if std_dev.val() > 0. && skew.val() == 0. && !skew.has_nonzero_derivative_lanes() {
            // The perfectly anticorrelated normal CDF is a stable interval
            // probability, including two thin or remote bounds.
            prob += ql_math::bivariate_normal_cdf(
                (adj - spec.lower_bound) / std_dev,
                (spec.upper_bound - adj) / std_dev,
                -T::one(),
            );
            continue;
        }
        let sign = if adj.val() > spec.upper_bound.val() {
            -1.
        } else {
            1.
        };
        let digital = |k: T| {
            let st = std_dev + skew * (k - adj);
            let gap = (adj - k) * sign;
            if st.val() <= 0. {
                return T::from_f64(if gap.val() > 0. {
                    1.
                } else if gap.val() < 0. {
                    0.
                } else {
                    0.5
                });
            }
            let d = gap / st;
            (d.norm_cdf() - d.norm_pdf() * skew * sign)
                .max_val(T::zero())
                .min_val(T::one())
        };
        prob += ((digital(spec.lower_bound) - digital(spec.upper_bound)) * sign).max_val(T::zero());
    }
    spec.notional
        * ois.discount_factor(spec.pay_time)
        * spec.accrual_fraction
        * spec.coupon_rate
        * prob
        / spec.fixing_times.len() as f64
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PathDependentCapFloorKind {
    Ratchet,
    StickyCap,
    StickyFloor,
}
#[derive(Clone, Debug, PartialEq)]
pub struct StickyRatchetCapFloorSpec<T: Real = f64> {
    pub notional: T,
    pub period_times: Vec<f64>,
    pub initial_coupon: T,
    pub spread: T,
    pub max_step_up: T,
    pub max_step_down: T,
    pub smoothing_eps: f64,
    pub kind: PathDependentCapFloorKind,
}

pub fn price_sticky_ratchet_capfloor_hw1f<
    T: Real,
    D: YieldTermStructure<T>,
    F: YieldTermStructure<T>,
>(
    spec: &StickyRatchetCapFloorSpec<T>,
    model: &ql_models::HullWhite1F<T>,
    ois: &D,
    fwd: &F,
    n_paths: usize,
    seed: u64,
) -> (T, Vec<T>) {
    let eps = spec.smoothing_eps.max(1e-6);
    let smooth_pos = |u: T| ((u + (u * u + eps * eps).sqrt() - eps).max_val(T::zero())) * 0.5;
    let smooth_min = |a: T, b: T| a - smooth_pos(a - b);
    let smooth_max = |a: T, b: T| a + smooth_pos(b - a);
    let m = spec.period_times.len().saturating_sub(1);
    if m == 0 {
        return (T::zero(), Vec::new());
    }
    let hw_b = |a: T, dt: f64| crate::g2::G2PlusPlus::<T>::b_fn(a, dt.max(0.0));
    // All quantities below depend only on the deterministic period schedule
    // and the curves.  Compute them once; the path loop then only updates the
    // OU state and coupon state (and consumes the unchanged RNG stream).
    let mut steps = Vec::with_capacity(m);
    let mut prev_schedule_t = 0.0;
    for k in 1..=m {
        let idx = k - 1;
        let t0 = spec.period_times[idx].max(0.0);
        let t1 = spec.period_times[k].max(t0 + 1e-8);
        let dt = (t0 - prev_schedule_t).max(0.0);
        let b_dt = hw_b(model.a, dt);
        let decay_dt = (-model.a * dt).exp();
        let b_0_t0 = hw_b(model.a, t0);
        let shift_x_rn = model.sigma * model.sigma * b_0_t0 * b_0_t0 * 0.5;
        let b_tau = hw_b(model.a, t1 - t0);
        let vx_t0 = model.sigma * model.sigma * hw_b(model.a * 2.0, t0);
        let half_b2_vx = b_tau * b_tau * vx_t0 * 0.5;
        let df_t0_curve = ois.discount_factor(t0);
        let p_ois_ratio = ois.discount_factor(t1) / df_t0_curve;
        let fwd_growth = growth(fwd, t0, t1);
        let tau_vec = (t1 - t0).max(1e-12);
        // Factor sigma before taking square roots, including at sigma=0.
        // Cov(X, integral X) at unit sigma is B(a, dt)^2 / 2.
        // The deflator needs Var(∫₀ᵗ X_s ds) at the fixing. Step variances
        // omit the covariance with the OU state carried into the next step.
        let half_var_int = model.sigma
            * model.sigma
            * crate::g2::G2PlusPlus::<T>::integrated_b_product(model.a, model.a, t0)
            * 0.5;
        let (sqrt_var_dx, int_x_z_x_loading, sqrt_cond_var_int) = if dt > 0.0 {
            let u_xx = hw_b(model.a * 2.0, dt);
            let u_ii = crate::g2::G2PlusPlus::<T>::integrated_b_product(model.a, model.a, dt);
            let u_xi = b_dt * b_dt * 0.5;
            let sqrt_u_xx = u_xx.sqrt();
            let u_cond_ii = u_ii - u_xi * u_xi / u_xx;
            (
                model.sigma * sqrt_u_xx,
                model.sigma * (u_xi / sqrt_u_xx),
                model.sigma * u_cond_ii.sqrt(),
            )
        } else {
            (T::zero(), T::zero(), T::zero())
        };
        steps.push(StickyRatchetStepTerms {
            step_dt: dt,
            b_dt,
            sqrt_var_dx,
            decay_dt,
            shift_x_rn,
            b_tau,
            half_b2_vx,
            p_ois_ratio,
            fwd_growth,
            df_t0_curve,
            tau_vec,
            half_var_int,
            int_x_z_x_loading,
            sqrt_cond_var_int,
        });
        prev_schedule_t = t0;
    }
    let rng = ql_mc::PhiloxRng::new(seed);
    let mut total = T::zero();
    let mut path_vals = Vec::with_capacity(n_paths);
    for pth in 0..n_paths.max(1) {
        let anti = pth % 2 == 1;
        let id = (pth / 2) as u64;
        let mut x_ou = T::zero();
        let mut int_x = T::zero();
        let mut pv = T::zero();
        let mut coupon = spec.initial_coupon;
        for k in 1..=m {
            let idx = k - 1;
            let step = steps[idx];
            let dt = step.step_dt;
            if dt > 0.0 {
                let q = rng.normal4(id, idx as u32);
                let sign = if anti { -1.0 } else { 1.0 };
                let z_x = q[0] * sign;
                let z_i = q[1] * sign;
                let int_noise = step.int_x_z_x_loading * z_x + step.sqrt_cond_var_int * z_i;
                int_x += x_ou * step.b_dt + int_noise;
                x_ou = x_ou * step.decay_dt + step.sqrt_var_dx * z_x;
            }
            let x_rn = x_ou + step.shift_x_rn;
            let shock = step.b_tau * x_rn + step.half_b2_vx;
            let p1 = step.p_ois_ratio * (-shock).exp();
            let tau = step.tau_vec;
            let l = (step.fwd_growth + (T::one() + step.fwd_growth) * shock.exp_m1()) / tau;
            let cf = match spec.kind {
                PathDependentCapFloorKind::Ratchet => {
                    coupon = smooth_min(
                        smooth_max(l + spec.spread, coupon - spec.max_step_down),
                        coupon + spec.max_step_up,
                    );
                    spec.notional * tau * coupon
                }
                PathDependentCapFloorKind::StickyCap => {
                    let kcap = coupon + spec.spread;
                    let v = spec.notional * tau * smooth_pos(l - kcap);
                    coupon = smooth_min(l, kcap);
                    v
                }
                PathDependentCapFloorKind::StickyFloor => {
                    let kfloor = coupon - spec.spread;
                    let v = spec.notional * tau * smooth_pos(kfloor - l);
                    coupon = smooth_max(l, kfloor);
                    v
                }
            };
            let df_t0 = step.df_t0_curve * (-int_x - step.half_var_int).exp();
            pv += cf * df_t0 * p1;
        }
        total += pv;
        path_vals.push(pv);
    }
    (total / n_paths.max(1) as f64, path_vals)
}
