use ql_ad::{Dual2, Real};
use ql_curves::YieldTermStructure;
use ql_math::solve_tridiagonal;

fn normal_sabr_vol<T: Real>(f: T, k: T, expiry: f64, alpha: T, beta: f64, rho: T, nu: T) -> T {
    ql_vol::sabr::normal_sabr_vol(f, k, T::from_f64(expiry), alpha, T::from_f64(beta), rho, nu)
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum EuropeanSwaptionError {
    #[error("invalid swaption contract specification: {0}")]
    InvalidContract(&'static str),
    #[error("invalid swaption volatility or SABR parameter: {0}")]
    InvalidVolatility(&'static str),
    #[error("invalid discount or forward curve value: {0}")]
    InvalidCurve(&'static str),
    #[error("non-finite swaption valuation or AD derivative lane")]
    NonFinite,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SwaptionSettlement {
    Physical,
    CashParYield,
}
#[derive(Clone, Debug, PartialEq)]
pub struct EuropeanSwaption {
    pub notional: f64,
    pub strike: f64,
    pub expiry: f64,
    pub swap_times: Vec<f64>,
    pub is_payer: bool,
    pub settlement: SwaptionSettlement,
}
impl EuropeanSwaption {
    fn forward_annuity<T: Real, D: YieldTermStructure<T>, F: YieldTermStructure<T>>(
        &self,
        ois: &D,
        fwd: &F,
    ) -> (T, T, T) {
        assert!(
            self.notional.is_finite()
                && self.strike.is_finite()
                && self.expiry.is_finite()
                && self.expiry >= 0.0
                && self.swap_times.iter().all(|t| t.is_finite())
                && self.swap_times.windows(2).all(|w| w[1] > w[0]),
            "swaption requires finite inputs and strictly increasing swap dates"
        );
        if self.swap_times.len() < 2 {
            return (T::zero(), T::zero(), T::zero());
        }
        self.forward_annuity_core(ois, fwd)
            .expect("swaption requires finite forwards and a positive annuity")
    }
    pub fn price_bachelier<T: Real, D: YieldTermStructure<T>, F: YieldTermStructure<T>>(
        &self,
        ois: &D,
        fwd: &F,
        normal_vol: T,
    ) -> T {
        if normal_vol.to_f64().is_nan() || normal_vol.val() < 0.0 {
            return T::from_f64(f64::NAN);
        }
        assert!(
            normal_vol.all_lanes_finite(),
            "swaption volatility must be finite"
        );
        let (s, a, _) = self.forward_annuity(ois, fwd);
        let st = normal_vol * self.expiry.sqrt();
        let om = if self.is_payer { 1.0 } else { -1.0 };
        if normal_vol.val() == 0.0 || self.expiry == 0.0 {
            let intrinsic = (T::from_f64(om) * (s - self.strike)).max_val(T::zero());
            if normal_vol.val() == 0.0 && self.expiry > 0.0 && s.val() == self.strike {
                // At a curve-seeded ATM point the forward max is a kink.  A
                // zero-valued singular jet poisons only derivative lanes;
                // its primal stays zero.  With no forward lanes, retain the
                // right-volatility jet used by ql-vol's bachelier_greeks.
                let kink = if s.has_nonzero_derivative_lanes() {
                    (s - s.val()).powf(0.5) * T::zero()
                } else {
                    T::zero()
                };
                return T::from_f64(self.notional)
                    * a
                    * (intrinsic
                        + kink
                        + normal_vol
                            * self.expiry.sqrt()
                            * (2.0 * std::f64::consts::PI).sqrt().recip());
            }
            return T::from_f64(self.notional) * a * intrinsic;
        }
        // Keep strictly positive tiny volatilities on the smooth pricing
        // expression rather than collapsing them to the intrinsic value.
        let d = (s - self.strike) / st;
        T::from_f64(self.notional)
            * a
            * (T::from_f64(om) * (s - self.strike) * (T::from_f64(om) * d).norm_cdf()
                + st * d.norm_pdf())
    }
    pub fn price_shifted_black76<T: Real, D: YieldTermStructure<T>, F: YieldTermStructure<T>>(
        &self,
        ois: &D,
        fwd: &F,
        vol: T,
        shift: f64,
    ) -> T {
        if vol.to_f64().is_nan() || vol.val() < 0.0 {
            return T::from_f64(f64::NAN);
        }
        assert!(
            vol.all_lanes_finite() && shift.is_finite(),
            "swaption volatility and shift must be finite"
        );
        let (s, a, _) = self.forward_annuity(ois, fwd);
        let st = vol * self.expiry.sqrt();
        let f = s + shift;
        let k = T::from_f64(self.strike + shift);
        if f.val() <= 0.0 || k.val() <= 0.0 || vol.val() == 0.0 || self.expiry == 0.0 {
            let om = if self.is_payer { 1.0 } else { -1.0 };
            let intrinsic = (T::from_f64(om) * (s - self.strike)).max_val(T::zero());
            if vol.val() == 0.0 && self.expiry > 0.0 && s.val() == self.strike {
                let kink = if s.has_nonzero_derivative_lanes() {
                    (s - s.val()).powf(0.5) * T::zero()
                } else {
                    T::zero()
                };
                let right_vega =
                    f * self.expiry.sqrt() * (2.0 * std::f64::consts::PI).sqrt().recip();
                return T::from_f64(self.notional) * a * (intrinsic + kink + vol * right_vega);
            }
            return T::from_f64(self.notional) * a * intrinsic;
        }
        self.shifted_black76_from_forward_annuity(s, a, f, k, st)
    }
    pub fn price_sabr_bachelier<T: Real, D: YieldTermStructure<T>, F: YieldTermStructure<T>>(
        &self,
        ois: &D,
        fwd: &F,
        alpha: T,
        beta: f64,
        rho: T,
        nu: T,
    ) -> T {
        let (s, _, _) = self.forward_annuity(ois, fwd);
        let vol = normal_sabr_vol(
            s,
            T::from_f64(self.strike),
            self.expiry,
            alpha,
            beta,
            rho,
            nu,
        );
        self.price_bachelier(ois, fwd, vol)
    }

    fn forward_annuity_core<T: Real, D: YieldTermStructure<T>, F: YieldTermStructure<T>>(
        &self,
        ois: &D,
        fwd: &F,
    ) -> Result<(T, T, T), EuropeanSwaptionError> {
        let mut a = T::zero();
        let mut num = T::zero();
        for w in self.swap_times.windows(2) {
            let tau = w[1] - w[0];
            let df_f0 = fwd.discount_factor(w[0]);
            let df_f1 = fwd.discount_factor(w[1]);
            let df_ois = ois.discount_factor(w[1]);
            if ![df_f0, df_f1, df_ois].iter().all(Real::all_lanes_finite) {
                return Err(EuropeanSwaptionError::NonFinite);
            }
            if df_f0.val() <= 0.0 || df_f1.val() <= 0.0 || df_ois.val() <= 0.0 {
                return Err(EuropeanSwaptionError::InvalidCurve(
                    "discount and forward curve discount factors must be positive",
                ));
            }
            let ff = (df_f0 / df_f1 - T::one()) / tau;
            a += T::from_f64(tau) * df_ois;
            num += T::from_f64(tau) * ff * df_ois;
        }
        if !a.all_lanes_finite() || !num.all_lanes_finite() {
            return Err(EuropeanSwaptionError::NonFinite);
        }
        if a.val() <= 0.0 {
            return Err(EuropeanSwaptionError::InvalidCurve(
                "swaption annuity must be positive",
            ));
        }
        let s = num / a;
        if !s.all_lanes_finite() {
            return Err(EuropeanSwaptionError::NonFinite);
        }
        let ann = match self.settlement {
            SwaptionSettlement::Physical => a,
            SwaptionSettlement::CashParYield => {
                let mut df = ois.discount_factor(self.swap_times[0]);
                if !df.all_lanes_finite() {
                    return Err(EuropeanSwaptionError::NonFinite);
                }
                if df.val() <= 0.0 {
                    return Err(EuropeanSwaptionError::InvalidCurve(
                        "cash settlement start discount factor must be positive",
                    ));
                }
                let mut x = T::zero();
                for w in self.swap_times.windows(2) {
                    let tau = w[1] - w[0];
                    let denominator = T::one() + s * tau;
                    if !denominator.all_lanes_finite() {
                        return Err(EuropeanSwaptionError::NonFinite);
                    }
                    if denominator.val() <= 0.0 {
                        return Err(EuropeanSwaptionError::InvalidCurve(
                            "cash par-yield denominator 1 + s*tau must be positive",
                        ));
                    }
                    df /= denominator;
                    x += df * tau;
                }
                if !x.all_lanes_finite() {
                    return Err(EuropeanSwaptionError::NonFinite);
                }
                if x.val() <= 0.0 {
                    return Err(EuropeanSwaptionError::InvalidCurve(
                        "cash par-yield annuity must be positive",
                    ));
                }
                x
            }
        };
        Ok((s, ann, num))
    }

    fn try_forward_annuity<T: Real, D: YieldTermStructure<T>, F: YieldTermStructure<T>>(
        &self,
        ois: &D,
        fwd: &F,
    ) -> Result<(T, T, T), EuropeanSwaptionError> {
        if !self.notional.is_finite() || !self.strike.is_finite() {
            return Err(EuropeanSwaptionError::InvalidContract(
                "notional and strike must be finite",
            ));
        }
        if !self.expiry.is_finite() || self.expiry <= 0.0 {
            return Err(EuropeanSwaptionError::InvalidContract(
                "expiry must be finite and positive",
            ));
        }
        if self.swap_times.len() < 2
            || !self.swap_times.iter().all(|t| t.is_finite() && *t >= 0.0)
            || self.swap_times[0] < self.expiry
            || !self.swap_times.windows(2).all(|w| w[1] > w[0])
        {
            return Err(EuropeanSwaptionError::InvalidContract(
                "swap dates must contain at least two finite, strictly increasing times on or after expiry",
            ));
        }
        self.forward_annuity_core(ois, fwd)
    }

    fn shifted_black76_from_forward_annuity<T: Real>(&self, s: T, a: T, f: T, k: T, st: T) -> T {
        let om = if self.is_payer { 1.0 } else { -1.0 };
        if s.val() == self.strike && st.val() <= 1e-12 {
            let delta = s - self.strike;
            let inv_sqrt_2pi = (2.0 * std::f64::consts::PI).sqrt().recip();
            let st2 = st * st;
            let erf_series = T::one() - st2 / 24.0;
            let v0 = k * st * inv_sqrt_2pi * erf_series;
            let d_v = T::from_f64(0.5 * om) + st * (0.5 * inv_sqrt_2pi) * erf_series;
            let gamma_term = delta
                * (delta / (k * st))
                * ((-T::from_f64(0.125) * st2).exp() * (0.5 * inv_sqrt_2pi));
            T::from_f64(self.notional) * a * (v0 + delta * d_v + gamma_term)
        } else {
            let d1 = ((f / k).ln() + T::from_f64(0.5) * st * st) / st;
            let d2 = d1 - st;
            T::from_f64(self.notional)
                * a
                * (T::from_f64(om)
                    * (f * (T::from_f64(om) * d1).norm_cdf()
                        - k * (T::from_f64(om) * d2).norm_cdf()))
        }
    }

    fn bachelier_from_forward_annuity<T: Real>(
        &self,
        s: T,
        a: T,
        normal_vol: T,
    ) -> Result<T, EuropeanSwaptionError> {
        if !normal_vol.all_lanes_finite() {
            return Err(EuropeanSwaptionError::NonFinite);
        }
        if normal_vol.val() <= 0.0 {
            return Err(EuropeanSwaptionError::InvalidVolatility(
                "normal volatility must be positive",
            ));
        }
        let st = normal_vol * self.expiry.sqrt();
        if !st.all_lanes_finite() {
            return Err(EuropeanSwaptionError::NonFinite);
        }
        if st.val() <= 0.0 {
            return Err(EuropeanSwaptionError::InvalidVolatility(
                "volatility times sqrt(expiry) must be positive",
            ));
        }
        let om = if self.is_payer { 1.0 } else { -1.0 };
        let d = (s - self.strike) / st;
        let price = T::from_f64(self.notional)
            * a
            * (T::from_f64(om) * (s - self.strike) * (T::from_f64(om) * d).norm_cdf()
                + st * d.norm_pdf());
        if !price.all_lanes_finite() {
            return Err(EuropeanSwaptionError::NonFinite);
        }
        Ok(price)
    }

    /// Checked Bachelier swaption valuation, rolling back any active AD tape on error.
    pub fn try_price_bachelier<T: Real, D: YieldTermStructure<T>, F: YieldTermStructure<T>>(
        &self,
        ois: &D,
        fwd: &F,
        normal_vol: T,
    ) -> Result<T, EuropeanSwaptionError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !normal_vol.all_lanes_finite() {
                return Err(EuropeanSwaptionError::NonFinite);
            }
            if normal_vol.val() <= 0.0 {
                return Err(EuropeanSwaptionError::InvalidVolatility(
                    "normal volatility must be positive",
                ));
            }
            let (s, a, _) = self.try_forward_annuity(ois, fwd)?;
            self.bachelier_from_forward_annuity(s, a, normal_vol)
        })
    }

    /// Checked shifted Black-76 swaption valuation, rolling back any active AD tape on error.
    pub fn try_price_shifted_black76<
        T: Real,
        D: YieldTermStructure<T>,
        F: YieldTermStructure<T>,
    >(
        &self,
        ois: &D,
        fwd: &F,
        vol: T,
        shift: f64,
    ) -> Result<T, EuropeanSwaptionError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !vol.all_lanes_finite() || !shift.is_finite() {
                return Err(EuropeanSwaptionError::NonFinite);
            }
            if vol.val() <= 0.0 {
                return Err(EuropeanSwaptionError::InvalidVolatility(
                    "shifted Black-76 volatility must be positive",
                ));
            }
            let (s, a, _) = self.try_forward_annuity(ois, fwd)?;
            let f = s + shift;
            let k = T::from_f64(self.strike + shift);
            if !f.all_lanes_finite() || !k.all_lanes_finite() {
                return Err(EuropeanSwaptionError::NonFinite);
            }
            if f.val() <= 0.0 || k.val() <= 0.0 {
                return Err(EuropeanSwaptionError::InvalidContract(
                    "shifted forward and strike must be positive",
                ));
            }
            let st = vol * self.expiry.sqrt();
            if !st.all_lanes_finite() {
                return Err(EuropeanSwaptionError::NonFinite);
            }
            if st.val() <= 0.0 {
                return Err(EuropeanSwaptionError::InvalidVolatility(
                    "volatility times sqrt(expiry) must be positive",
                ));
            }
            let price = self.shifted_black76_from_forward_annuity(s, a, f, k, st);
            if !price.all_lanes_finite() {
                return Err(EuropeanSwaptionError::NonFinite);
            }
            Ok(price)
        })
    }

    /// Checked normal-SABR Bachelier swaption valuation, rolling back any active AD tape on error.
    pub fn try_price_sabr_bachelier<T: Real, D: YieldTermStructure<T>, F: YieldTermStructure<T>>(
        &self,
        ois: &D,
        fwd: &F,
        alpha: T,
        beta: f64,
        rho: T,
        nu: T,
    ) -> Result<T, EuropeanSwaptionError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !alpha.all_lanes_finite()
                || !beta.is_finite()
                || !rho.all_lanes_finite()
                || !nu.all_lanes_finite()
            {
                return Err(EuropeanSwaptionError::NonFinite);
            }
            let (s, a, _) = self.try_forward_annuity(ois, fwd)?;
            let vol = ql_vol::sabr::try_normal_sabr_vol(
                s,
                T::from_f64(self.strike),
                T::from_f64(self.expiry),
                alpha,
                T::from_f64(beta),
                rho,
                nu,
            )
            .map_err(|_| {
                EuropeanSwaptionError::InvalidVolatility(
                    "invalid SABR parameters or implied normal volatility",
                )
            })?;
            self.bachelier_from_forward_annuity(s, a, vol)
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct BermudanSwaption {
    /// Signed position. The option holder chooses when to exercise on either side.
    pub notional: f64,
    pub strike: f64,
    pub exercise_times: Vec<f64>,
    pub swap_times: Vec<f64>,
    pub is_payer: bool,
    pub settlement: SwaptionSettlement,
}
impl BermudanSwaption {
    pub(crate) fn signed_value<T: Real>(&self, holder_value: T) -> T {
        if self.notional < 0.0 {
            -holder_value
        } else {
            holder_value
        }
    }

    pub(crate) fn remaining_swap_times(&self, expiry: f64) -> &[f64] {
        let start = self.swap_times.partition_point(|&t| t < expiry - 1e-10);
        &self.swap_times[start..]
    }

    pub(crate) fn exercise_schedule(&self) -> Option<Vec<f64>> {
        if !self.notional.is_finite()
            || !self.strike.is_finite()
            || self
                .swap_times
                .iter()
                .chain(&self.exercise_times)
                .any(|t| !t.is_finite())
            || self.swap_times.windows(2).any(|w| w[0] >= w[1])
        {
            return None;
        }
        let mut dates: Vec<_> = self
            .exercise_times
            .iter()
            .copied()
            .filter(|&t| t >= 0. && self.remaining_swap_times(t).len() >= 2)
            .collect();
        dates.sort_by(f64::total_cmp);
        dates.dedup();
        Some(dates)
    }

    pub fn from_european(s: &EuropeanSwaption) -> Self {
        Self {
            notional: s.notional,
            strike: s.strike,
            exercise_times: vec![s.expiry],
            swap_times: s.swap_times.clone(),
            is_payer: s.is_payer,
            settlement: s.settlement,
        }
    }
    pub fn from_resolved_swap(
        swap: &ql_instruments::ResolvedVanillaSwap,
        exercise_times: Vec<f64>,
        settlement: SwaptionSettlement,
    ) -> Self {
        let mut times = Vec::with_capacity(swap.fixed_leg.payment_times.len() + 1);
        if let Some(&t0) = swap.fixed_leg.accrual_start_times.first() {
            times.push(t0);
        }
        times.extend(swap.fixed_leg.payment_times.iter().copied());
        let notional = swap.fixed_leg.notionals.first().copied().unwrap_or(0.0);
        let strike = swap
            .fixed_leg
            .rates_or_spreads
            .first()
            .copied()
            .unwrap_or(0.0);
        Self {
            notional,
            strike,
            exercise_times,
            swap_times: times,
            is_payer: matches!(swap.swap_type, ql_instruments::SwapType::Payer),
            settlement,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SwaptionSabrNode<T: Real> {
    pub expiry: f64,
    pub swap_tenor: f64,
    pub forward: T,
    pub alpha: T,
    pub beta: f64,
    pub rho: T,
    pub nu: T,
}
#[derive(Clone, Debug, PartialEq)]
pub struct SwaptionSabrCube<T: Real> {
    pub expiries: Vec<f64>,
    pub swap_tenors: Vec<f64>,
    pub beta: f64,
    pub nodes: Vec<Vec<SwaptionSabrNode<T>>>,
    pub use_normal_vol: bool,
}

impl<T: Real> SwaptionSabrCube<T> {
    fn bracket(xs: &[f64], x: f64) -> (usize, usize, f64) {
        if xs.len() <= 1 {
            return (0, 0, 0.0);
        }
        if x <= xs[0] {
            return (0, 1, 0.0);
        }
        if x >= xs[xs.len() - 1] {
            return (xs.len() - 2, xs.len() - 1, 1.0);
        }
        let i = xs.partition_point(|v| *v <= x).saturating_sub(1);
        (
            i,
            i + 1,
            ((x - xs[i]) / (xs[i + 1] - xs[i])).clamp(0.0, 1.0),
        )
    }
    pub fn interpolate_params(&self, expiry: f64, tenor: f64) -> (T, T, T) {
        if self.expiries.is_empty()
            || self.swap_tenors.is_empty()
            || self.nodes.is_empty()
            || self.nodes.len() != self.expiries.len()
            || self
                .nodes
                .iter()
                .any(|row| row.len() != self.swap_tenors.len())
        {
            return (T::zero(), T::zero(), T::zero());
        }
        let (i0, i1, we) = Self::bracket(&self.expiries, expiry);
        let (j0, j1, ws) = Self::bracket(&self.swap_tenors, tenor);
        let w = |a: usize, b: usize| {
            T::from_f64(if a == 0 { 1.0 - we } else { we } * if b == 0 { 1.0 - ws } else { ws })
        };
        let alpha = self.nodes[i0][j0].alpha * w(0, 0)
            + self.nodes[i0][j1].alpha * w(0, 1)
            + self.nodes[i1][j0].alpha * w(1, 0)
            + self.nodes[i1][j1].alpha * w(1, 1);
        let rho = (self.nodes[i0][j0].rho * w(0, 0)
            + self.nodes[i0][j1].rho * w(0, 1)
            + self.nodes[i1][j0].rho * w(1, 0)
            + self.nodes[i1][j1].rho * w(1, 1))
        .max_val(T::from_f64(-0.999))
        .min_val(T::from_f64(0.999));
        let nu = self.nodes[i0][j0].nu * w(0, 0)
            + self.nodes[i0][j1].nu * w(0, 1)
            + self.nodes[i1][j0].nu * w(1, 0)
            + self.nodes[i1][j1].nu * w(1, 1);
        (
            alpha.max_val(T::from_f64(1e-8)),
            rho,
            nu.max_val(T::from_f64(1e-8)),
        )
    }
    fn eval_sabr<U: Real>(
        levels: (U, U),
        expiry: f64,
        parameters: (U, f64, U, U),
        normal: bool,
    ) -> U {
        let (forward, strike) = levels;
        let (alpha, beta, rho, nu) = parameters;

        let t = U::from_f64(expiry.max(1e-8));
        let b = U::from_f64(beta);
        if normal {
            ql_vol::sabr::normal_sabr_vol(forward, strike, t, alpha, b, rho, nu)
        } else {
            ql_vol::AdSabrSmile::new(forward, t, alpha, b, rho, nu).vol(strike)
        }
    }
    pub fn implied_vol(&self, expiry: f64, tenor: f64, forward: T, strike: T) -> T {
        let (a, r, n) = self.interpolate_params(expiry, tenor);
        Self::eval_sabr(
            (forward, strike),
            expiry,
            (a, self.beta, r, n),
            self.use_normal_vol,
        )
    }
    pub fn alpha_from_atm_vol(
        forward: T,
        expiry: f64,
        atm: T,
        beta: f64,
        rho: T,
        nu: T,
        normal: bool,
    ) -> T {
        let a = if normal {
            atm * forward.max_val(T::from_f64(1e-6)).powf(-beta)
        } else {
            atm * forward.max_val(T::from_f64(1e-6)).powf(1.0 - beta)
        }
        .max_val(T::from_f64(1e-8));
        let mut ar = a.val();
        for _ in 0..8 {
            let ad = Dual2::<1>::variable(ar, 0);
            let v = Self::eval_sabr(
                (
                    Dual2::from_value(forward.val()),
                    Dual2::from_value(forward.val()),
                ),
                expiry,
                (
                    ad,
                    beta,
                    Dual2::from_value(rho.val()),
                    Dual2::from_value(nu.val()),
                ),
                normal,
            );
            if v.d1[0].abs() <= 1e-14 {
                break;
            }
            ar = (ar - (v.val - atm.val()) / v.d1[0]).max(1e-8);
        }
        let ad = Dual2::<1>::variable(ar, 0);
        let vad = Self::eval_sabr(
            (
                Dual2::from_value(forward.val()),
                Dual2::from_value(forward.val()),
            ),
            expiry,
            (
                ad,
                beta,
                Dual2::from_value(rho.val()),
                Dual2::from_value(nu.val()),
            ),
            normal,
        );
        let fx0 = vad.d1[0];
        if !fx0.is_finite() || fx0.abs() <= 1e-14 {
            return T::from_f64(ar);
        }
        let r0 = Self::eval_sabr(
            (forward, forward),
            expiry,
            (T::from_f64(ar), beta, rho, nu),
            normal,
        ) - atm;
        let delta1 = -r0 / fx0;
        let ar_p = ar + delta1.val();
        let a1 = T::from_f64(ar_p) + (delta1 - T::from_f64(delta1.val()));
        // Re-evaluate the full residual to retain all mixed parameter Hessians.
        let r1 = Self::eval_sabr((forward, forward), expiry, (a1, beta, rho, nu), normal) - atm;
        a1 - r1 / fx0
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct CalibratedSwaptionSabrCube {
    pub cube: SwaptionSabrCube<f64>,
    pub node_calibrations: Vec<Vec<ql_vol::CalibratedSabrSmile>>,
}
impl CalibratedSwaptionSabrCube {
    pub fn calibrate(
        expiries: Vec<f64>,
        tenors: Vec<f64>,
        beta: f64,
        initial: (f64, f64, f64),
        quotes: &[Vec<(f64, Vec<ql_vol::SmileStrikeQuote>)>],
    ) -> Result<Self, ql_math::MathError> {
        let mut nodes = Vec::new();
        let mut cal = Vec::new();
        for (i, &e) in expiries.iter().enumerate() {
            let mut nr = Vec::new();
            let mut nc = Vec::new();
            for (j, &tenor) in tenors.iter().enumerate() {
                let (f, q) = quotes
                    .get(i)
                    .and_then(|r| r.get(j))
                    .cloned()
                    .ok_or(ql_math::MathError::NotBracketed)?;
                let c = ql_vol::CalibratedSabrSmile::calibrate(f, e, beta, initial, &q)?;
                nr.push(SwaptionSabrNode {
                    expiry: e,
                    swap_tenor: tenor,
                    forward: f,
                    alpha: c.smile.alpha,
                    beta,
                    rho: c.smile.rho,
                    nu: c.smile.nu,
                });
                nc.push(c);
            }
            nodes.push(nr);
            cal.push(nc);
        }
        Ok(Self {
            cube: SwaptionSabrCube {
                expiries,
                swap_tenors: tenors,
                beta,
                nodes,
                use_normal_vol: false,
            },
            node_calibrations: cal,
        })
    }
    pub fn vol_and_quote_vega(
        &self,
        expiry: f64,
        tenor: f64,
        forward: f64,
        strike: f64,
    ) -> (f64, Vec<f64>) {
        let (i0, i1, we) = SwaptionSabrCube::<f64>::bracket(&self.cube.expiries, expiry);
        let (j0, j1, ws) = SwaptionSabrCube::<f64>::bracket(&self.cube.swap_tenors, tenor);
        let (aa, rr, nn) = self.cube.interpolate_params(expiry, tenor);
        let d = SwaptionSabrCube::<ql_ad::Dual<3>>::eval_sabr(
            (
                ql_ad::Dual::<3>::from_value(forward),
                ql_ad::Dual::<3>::from_value(strike),
            ),
            expiry,
            (
                ql_ad::Dual::<3>::variable(aa, 0),
                self.cube.beta,
                ql_ad::Dual::<3>::variable(rr, 1),
                ql_ad::Dual::<3>::variable(nn, 2),
            ),
            self.cube.use_normal_vol,
        );
        let n = self
            .node_calibrations
            .iter()
            .flat_map(|r| r.iter().map(|c| c.quotes.len()))
            .sum();
        let mut g = vec![0.0; n];
        let mut off = 0;
        for (i, row) in self.node_calibrations.iter().enumerate() {
            for (j, c) in row.iter().enumerate() {
                // Only the four bilinear corners can carry weight.  Evaluate
                // those corner weights directly instead of materialising a
                // full rows-by-columns matrix for every vega request.
                let w = if i == i0 && j == j0 {
                    (1.0 - we) * (1.0 - ws)
                } else if i == i0 && j == j1 {
                    (1.0 - we) * ws
                } else if i == i1 && j == j0 {
                    we * (1.0 - ws)
                } else if i == i1 && j == j1 {
                    we * ws
                } else {
                    0.0
                };
                if w != 0.0 {
                    let v = c.sensitivity.vjp(&[w * d.d[0], w * d.d[1], w * d.d[2]]);
                    for k in 0..v.len() {
                        g[off + k] += v[k];
                    }
                }
                off += c.quotes.len();
            }
        }
        (d.val, g)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MidCurveSwaptionSpec {
    pub notional: f64,
    pub strike: f64,
    pub option_expiry: f64,
    pub forward_swap_times: Vec<f64>,
    pub is_payer: bool,
}
pub fn price_midcurve_swaption_hw1f<T: Real, D: YieldTermStructure<T>, F: YieldTermStructure<T>>(
    model: &ql_models::HullWhite1F<T>,
    ois: &D,
    fwd: &F,
    s: &MidCurveSwaptionSpec,
) -> T {
    if s.option_expiry <= 0.0
        || s.forward_swap_times.len() < 2
        || s.forward_swap_times[0] < s.option_expiry - 1e-12
    {
        return T::zero();
    }
    let te = s.option_expiry;
    let t0 = s.forward_swap_times[0];
    let m = s.forward_swap_times.len() - 1;
    let vx = model.sigma.abs() * hw_var(model, T::from_f64(te)).max_val(T::zero()).sqrt();
    let sig_t0 = model.b_factor(te, t0) * vx;
    let p_ois_t0 = ois.discount_factor(t0);
    let mut betas = Vec::with_capacity(m);
    for j in 0..m {
        let ta = s.forward_swap_times[j];
        let tb = s.forward_swap_times[j + 1];
        let f_ratio = fwd.discount_factor(ta) / fwd.discount_factor(tb);
        let d_ratio = ois.discount_factor(ta) / ois.discount_factor(tb);
        betas.push(f_ratio / d_ratio);
    }
    let mut coeffs = Vec::with_capacity(m);
    let mut p_ois = Vec::with_capacity(m);
    let mut sig_tj = Vec::with_capacity(m);
    for j in 0..m {
        let tj = s.forward_swap_times[j + 1];
        let tau = tj - s.forward_swap_times[j];
        let c = if j + 1 < m {
            T::one() + T::from_f64(s.strike * tau) - betas[j + 1]
        } else {
            T::one() + T::from_f64(s.strike * tau)
        };
        coeffs.push(c);
        p_ois.push(ois.discount_factor(tj));
        sig_tj.push(model.b_factor(te, tj) * vx);
    }
    let omega = T::from_f64(if s.is_payer { 1.0 } else { -1.0 });
    if vx.val() <= 1e-12 {
        let mut pv = betas[0] * p_ois_t0;
        for j in 0..m {
            pv -= coeffs[j] * p_ois[j];
        }
        return T::from_f64(s.notional) * (omega * pv).max_val(T::zero());
    }
    let dsig_vec: Vec<T> = sig_tj.iter().map(|&sig| sig - sig_t0).collect();
    let base_term_vec: Vec<T> = (0..m)
        .map(|j| {
            let dvar = sig_tj[j] * sig_tj[j] - sig_t0 * sig_t0;
            coeffs[j] * (p_ois[j] / p_ois_t0) * (-dvar * 0.5).exp()
        })
        .collect();
    let eval_g = |z: T| -> (T, T) {
        let mut g = betas[0];
        let mut dg = T::zero();
        for j in 0..m {
            let dsig = dsig_vec[j];
            let term = base_term_vec[j] * (-dsig * z).exp();
            g -= term;
            dg += term * dsig;
        }
        (g, dg)
    };
    let eval_g_val = |z: f64| -> f64 {
        let mut g = betas[0].val();
        for j in 0..m {
            g -= base_term_vec[j].val() * (-dsig_vec[j].val() * z).exp();
        }
        g
    };
    let mut lo = -15.0_f64;
    let mut hi = 15.0_f64;
    while eval_g_val(lo) < 0.0 && lo > -120.0 {
        lo *= 2.0;
    }
    while eval_g_val(hi) > 0.0 && hi < 120.0 {
        hi *= 2.0;
    }
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if eval_g_val(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let mut z_star = T::from_f64(0.5 * (lo + hi));
    for _ in 0..3 {
        let (g, dg) = eval_g(z_star);
        if dg.val().abs() > 1e-14 {
            z_star -= g / dg;
        }
    }
    let mut price = betas[0] * p_ois_t0 * (-omega * (z_star + sig_t0)).norm_cdf();
    for j in 0..m {
        price -= coeffs[j] * p_ois[j] * (-omega * (z_star + sig_tj[j])).norm_cdf();
    }
    T::from_f64(s.notional) * omega * price
}

pub fn price_midcurve_swaption_g2pp<T: Real, D: YieldTermStructure<T>, F: YieldTermStructure<T>>(
    model: &crate::G2PlusPlus<T>,
    ois: &D,
    fwd: &F,
    s: &MidCurveSwaptionSpec,
    n_quad: usize,
) -> T {
    if s.option_expiry <= 0.0
        || s.forward_swap_times.len() < 2
        || s.forward_swap_times[0] < s.option_expiry - 1e-12
    {
        return T::zero();
    }
    let te = s.option_expiry;
    let t0 = s.forward_swap_times[0];
    let m = s.forward_swap_times.len() - 1;
    let mut betas = Vec::with_capacity(m);
    for j in 0..m {
        let ta = s.forward_swap_times[j];
        let tb = s.forward_swap_times[j + 1];
        betas.push(
            (fwd.discount_factor(ta) / fwd.discount_factor(tb))
                / (ois.discount_factor(ta) / ois.discount_factor(tb)),
        );
    }
    let mut coeffs = Vec::with_capacity(m);
    for j in 0..m {
        let tau = s.forward_swap_times[j + 1] - s.forward_swap_times[j];
        let c = if j + 1 < m {
            T::one() + T::from_f64(s.strike * tau) - betas[j + 1]
        } else {
            T::one() + T::from_f64(s.strike * tau)
        };
        coeffs.push(c);
    }
    let var_x = model.sigma * model.sigma * crate::G2PlusPlus::b_fn(model.a * 2.0, te);
    let var_y = model.eta * model.eta * crate::G2PlusPlus::b_fn(model.b * 2.0, te);
    let sigmax = var_x.max_val(T::zero()).sqrt();
    let sigmay = var_y.max_val(T::zero()).sqrt();
    let sign = if s.is_payer { 1.0 } else { -1.0 };
    if sigmay.val().abs() <= 1e-14 {
        return price_midcurve_swaption_hw1f(
            &ql_models::HullWhite1F {
                a: model.a,
                sigma: model.sigma,
            },
            ois,
            fwd,
            s,
        );
    }
    if sigmax.val().abs() <= 1e-14 {
        return price_midcurve_swaption_hw1f(
            &ql_models::HullWhite1F {
                a: model.b,
                sigma: model.eta,
            },
            ois,
            fwd,
            s,
        );
    }
    if sigmax.val().abs() <= 1e-14 && sigmay.val().abs() <= 1e-14 {
        let mut pv = betas[0] * ois.discount_factor(t0);
        for j in 0..m {
            pv -= coeffs[j] * ois.discount_factor(s.forward_swap_times[j + 1]);
        }
        return T::from_f64(s.notional) * (T::from_f64(sign) * pv).max_val(T::zero());
    }
    let cov_xy =
        model.rho * model.sigma * model.eta * crate::G2PlusPlus::b_fn(model.a + model.b, te);
    let rhoxy = if sigmax.val().abs() > 1e-14 && sigmay.val().abs() > 1e-14 {
        (cov_xy / (sigmax * sigmay))
            .max_val(T::from_f64(-0.999_999))
            .min_val(T::from_f64(0.999_999))
    } else {
        T::zero()
    };
    let txy = (T::one() - rhoxy * rhoxy)
        .max_val(T::from_f64(1e-12))
        .sqrt();
    let bdiff = |z: T, other: T| crate::G2PlusPlus::b_difference(z, other, te);
    let ba_te = crate::G2PlusPlus::b_fn(model.a, te);
    let bb_te = crate::G2PlusPlus::b_fn(model.b, te);
    let mux = -(model.sigma * model.sigma * ba_te * ba_te * 0.5
        + model.rho * model.sigma * model.eta * bdiff(model.a, model.b));
    let muy = -(model.eta * model.eta * bb_te * bb_te * 0.5
        + model.rho * model.sigma * model.eta * bdiff(model.b, model.a));
    let a0 = model.a_factor(ois, te, t0);
    let ba0 = crate::G2PlusPlus::b_fn(model.a, t0 - te);
    let bb0 = crate::G2PlusPlus::b_fn(model.b, t0 - te);
    let mut a_vec = Vec::with_capacity(m);
    let mut ba_vec = Vec::with_capacity(m);
    let mut bb_vec = Vec::with_capacity(m);
    for j in 0..m {
        let tj = s.forward_swap_times[j + 1];
        a_vec.push(model.a_factor(ois, te, tj));
        ba_vec.push(crate::G2PlusPlus::b_fn(model.a, tj - te));
        bb_vec.push(crate::G2PlusPlus::b_fn(model.b, tj - te));
    }
    let rule = crate::quadrature::gauss_legendre(n_quad.max(8));
    let nodes = rule.nodes();
    let weights = rule.weights();
    let n = nodes.len();
    let inv_sqrt_2pi = 1.0 / std::f64::consts::TAU.sqrt();
    let sigmay_txy = sigmay * txy;
    let mut lambda = vec![T::zero(); m];
    let mut integral = T::zero();
    for q in 0..n {
        let z = 6.0 * nodes[q];
        let x = mux + sigmax * z;
        let lam0 = betas[0] * a0 * (-ba0 * x).exp();
        for j in 0..m {
            lambda[j] = coeffs[j] * a_vec[j] * (-ba_vec[j] * x).exp();
        }
        let f_scalar = |yv: f64| -> f64 {
            let mut r = lam0.val() * (-bb0.val() * yv).exp();
            for j in 0..m {
                r -= lambda[j].val() * (-bb_vec[j].val() * yv).exp();
            }
            r
        };
        let mut lo = -10.0 * sigmay.val().max(0.2);
        let mut hi = 10.0 * sigmay.val().max(0.2);
        while f_scalar(lo) < 0.0 && lo > -100.0 {
            lo *= 2.0;
        }
        while f_scalar(hi) > 0.0 && hi < 100.0 {
            hi *= 2.0;
        }
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            if f_scalar(mid) > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let mut yb = T::from_f64(0.5 * (lo + hi));
        for _ in 0..3 {
            let mut g = lam0 * (-bb0 * yb).exp();
            let mut dg = -lam0 * bb0 * (-bb0 * yb).exp();
            for j in 0..m {
                let term = lambda[j] * (-bb_vec[j] * yb).exp();
                g -= term;
                dg += term * bb_vec[j];
            }
            if dg.val().abs() > 1e-14 {
                yb -= g / dg;
            }
        }
        let h1 = (yb - muy) / (sigmay_txy) - rhoxy * z / txy;
        let h0 = h1 + bb0 * sigmay_txy;
        let kap0 = -bb0 * (muy - txy * txy * sigmay * sigmay * bb0 * 0.5 + rhoxy * sigmay * z);
        let mut val = lam0 * kap0.exp() * (-h0 * sign).norm_cdf();
        for j in 0..m {
            let h2 = h1 + bb_vec[j] * sigmay_txy;
            let kap = -bb_vec[j]
                * (muy - txy * txy * sigmay * sigmay * bb_vec[j] * 0.5 + rhoxy * sigmay * z);
            val -= lambda[j] * kap.exp() * (-h2 * sign).norm_cdf();
        }
        integral += val * T::from_f64(6.0 * weights[q] * (-0.5 * z * z).exp() * inv_sqrt_2pi);
    }
    ois.discount_factor(te) * T::from_f64(s.notional * sign) * integral
}

fn hw_var<T: Real>(model: &ql_models::HullWhite1F<T>, t: T) -> T {
    t * crate::g2::decay_ratio(model.a * t * 2.0)
}
fn bermudan_payoff<T: Real, D: YieldTermStructure<T>, F: YieldTermStructure<T>>(
    model: &ql_models::HullWhite1F<T>,
    ois: &D,
    fwd: &F,
    s: &BermudanSwaption,
    t: f64,
    x: T,
) -> T {
    let remaining = s.remaining_swap_times(t);
    if remaining.len() < 2 {
        return T::zero();
    }
    let ois_df_t = ois.discount_factor(t);
    let fwd_df_t = fwd.discount_factor(t);
    let vr = hw_var(model, T::from_f64(t));
    // Rollback's x is risk-neutral OU; x + phi(t) - f(0,t) is centered
    // under the t-forward measure used in the conditional discount bond.
    let sb = model.sigma * model.b_factor(0., t);
    let centered = x + sb * sb * 0.5;
    let cond_bonds = |t_pay: f64| -> (T, T) {
        if t_pay <= t {
            (T::one(), T::one())
        } else {
            let b = model.b_factor(t, t_pay);
            let stochastic =
                (-T::from_f64(0.5) * model.sigma * model.sigma * b * b * vr - b * centered).exp();
            (
                ois.discount_factor(t_pay) / ois_df_t * stochastic,
                fwd.discount_factor(t_pay) / fwd_df_t * stochastic,
            )
        }
    };
    let (p_start, mut p_fwd_prev) = cond_bonds(remaining[0]);
    let mut ann = T::zero();
    let mut float = T::zero();
    for w in remaining.windows(2) {
        let (p_end, p_fwd) = cond_bonds(w[1]);
        let tau = T::from_f64(w[1] - w[0]);
        ann += tau * p_end;
        float += (p_fwd_prev / p_fwd - T::one()) * p_end;
        p_fwd_prev = p_fwd;
    }
    let sign = T::from_f64(if s.is_payer { 1.0 } else { -1.0 });
    let intrinsic = match s.settlement {
        SwaptionSettlement::Physical => float - T::from_f64(s.strike) * ann,
        SwaptionSettlement::CashParYield => {
            let rate = float / ann.max_val(T::from_f64(1e-14));
            let mut cash_ann = T::zero();
            let mut df_par = T::one();
            for w in remaining.windows(2) {
                let tau = T::from_f64(w[1] - w[0]);
                df_par /= (T::one() + tau * rate).max_val(T::from_f64(1e-12));
                cash_ann += p_start * tau * df_par;
            }
            cash_ann * (rate - T::from_f64(s.strike))
        }
    };
    T::from_f64(s.notional.abs()) * (sign * intrinsic).max_val(T::zero())
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HullWhiteBermudanTreeEngine {
    pub steps: usize,
}
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Fd1dHullWhiteBermudanEngine {
    pub time_steps: usize,
    pub state_points: usize,
}

struct HwDate {
    time: f64,
    exercise: bool,
}

// Keep the exercise flag on the actual date. Only merge a mesh point into a
// nearby exercise when they agree to floating-point rounding.
fn hw_grid(s: &BermudanSwaption, steps: usize) -> Result<Vec<HwDate>, FdHwSwaptionError> {
    let ex = s.exercise_schedule().ok_or(FdHwSwaptionError::NonFinite)?;
    let Some(&expiry) = ex.last() else {
        return Ok(Vec::new());
    };
    let mut grid: Vec<_> = ex
        .into_iter()
        .map(|time| HwDate {
            time,
            exercise: true,
        })
        .collect();
    if expiry == 0. {
        return Ok(grid);
    }
    grid.try_reserve_exact(steps)
        .map_err(|_| FdHwSwaptionError::NonFinite)?;
    let dt = expiry / steps as f64;
    grid.extend((0..steps).map(|k| HwDate {
        time: k as f64 * dt,
        exercise: false,
    }));
    grid.sort_unstable_by(|a, b| a.time.total_cmp(&b.time));
    grid.dedup_by(|b, a| {
        if a.time == b.time
            || (!(a.exercise && b.exercise) && b.time - a.time <= 4.0 * f64::EPSILON * b.time)
        {
            if b.exercise {
                a.time = b.time;
                a.exercise = true;
            }
            true
        } else {
            false
        }
    });
    Ok(grid)
}

impl HullWhiteBermudanTreeEngine {
    pub fn price<T: Real, D: YieldTermStructure<T>, F: YieldTermStructure<T>>(
        &self,
        model: &ql_models::HullWhite1F<T>,
        ois: &D,
        fwd: &F,
        s: &BermudanSwaption,
    ) -> T {
        let Ok(grid) = hw_grid(s, self.steps.max(1)) else {
            return T::from_f64(f64::NAN);
        };
        let Some(last) = grid.last() else {
            return T::zero();
        };
        if !model.a.all_lanes_finite() || !model.sigma.all_lanes_finite() || model.sigma.val() < 0.
        {
            return T::from_f64(f64::NAN);
        }
        let msteps = grid.len() - 1;
        if msteps == 0 {
            return s.signed_value(bermudan_payoff(model, ois, fwd, s, 0., T::zero()));
        }
        let max_dt = grid
            .windows(2)
            .map(|w| w[1].time - w[0].time)
            .fold(0.0, f64::max);
        let v_max = model.sigma * model.sigma * hw_var(model, T::from_f64(max_dt));
        let dx = (v_max * 3.0).max_val(T::from_f64(1e-16)).sqrt();
        let jmax = if model.a.val() * max_dt > 1e-4 {
            ((0.184 / (model.a.val() * max_dt)).ceil() as isize).max(1)
        } else {
            msteps as isize
        };
        let bound = |m: usize| (m as isize).min(jmax);
        let state = |m: usize, idx: usize| dx * T::from_f64((idx as isize - bound(m)) as f64);
        let step = |dt: T, limit| {
            ql_math::ou_moments::trinomial_step(
                dx,
                (-model.a * dt).exp(),
                model.sigma * model.sigma * hw_var(model, dt),
                limit,
            )
        };

        // Calibration and rollback each need only two adjacent tree levels.
        let mut current = vec![T::one()];
        let mut next = Vec::new();
        let mut alpha = Vec::with_capacity(msteps);
        for m in 0..msteps {
            let dt = T::from_f64(grid[m + 1].time - grid[m].time);
            let limit = bound(m + 1);
            let transition = step(dt, limit);
            let sum = current.iter().enumerate().fold(T::zero(), |acc, (i, &q)| {
                acc + q * (-state(m, i) * dt).exp()
            });
            let shift = (sum / ois.discount_factor(grid[m + 1].time)).ln() / dt;
            alpha.push(shift);
            next.clear();
            next.resize((2 * limit + 1) as usize, T::zero());
            for (i, &q) in current.iter().enumerate() {
                let x = state(m, i);
                let (start, weights) = transition(x);
                let disc = (-(shift + x) * dt).exp() * q;
                for (target, p) in next[start..start + 3].iter_mut().zip(weights) {
                    *target += disc * p;
                }
            }
            std::mem::swap(&mut current, &mut next);
        }
        for (i, value) in current.iter_mut().enumerate() {
            *value = bermudan_payoff(model, ois, fwd, s, last.time, state(msteps, i));
        }
        for m in (0..msteps).rev() {
            let dt = T::from_f64(grid[m + 1].time - grid[m].time);
            let transition = step(dt, bound(m + 1));
            next.resize((2 * bound(m) + 1) as usize, T::zero());
            for (i, value) in next.iter_mut().enumerate() {
                let x = state(m, i);
                let (k, [pd, pm, pu]) = transition(x);
                *value = (-(alpha[m] + x) * dt).exp()
                    * (pd * current[k] + pm * current[k + 1] + pu * current[k + 2]);
                if grid[m].exercise {
                    *value = value.max_val(bermudan_payoff(model, ois, fwd, s, grid[m].time, x));
                }
            }
            std::mem::swap(&mut current, &mut next);
        }
        s.signed_value(current[0])
    }
    pub fn price_single_curve<T: Real, C: YieldTermStructure<T>>(
        &self,
        m: &ql_models::HullWhite1F<T>,
        c: &C,
        s: &BermudanSwaption,
    ) -> T {
        self.price(m, c, c, s)
    }
    pub fn price_from_context<T: Real + 'static>(
        &self,
        m: &ql_models::HullWhite1F<T>,
        ctx: &ql_curves::MarketContext<T>,
        d: ql_curves::DiscountCurveId,
        f: ql_curves::ForwardIndexId,
        s: &BermudanSwaption,
    ) -> Option<T> {
        Some(self.price(m, ctx.discount_curve(d)?, ctx.forward_curve(f)?, s))
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum FdHwSwaptionError {
    #[error("non-finite PDE state or AD derivative lane in Hull-White Bermudan engine")]
    NonFinite,
}

impl Fd1dHullWhiteBermudanEngine {
    pub fn try_price<T: Real, D: YieldTermStructure<T>, F: YieldTermStructure<T>>(
        &self,
        model: &ql_models::HullWhite1F<T>,
        ois: &D,
        fwd: &F,
        s: &BermudanSwaption,
    ) -> Result<T, FdHwSwaptionError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !model.a.all_lanes_finite()
                || !model.sigma.all_lanes_finite()
                || model.sigma.val() < 0.
            {
                return Err(FdHwSwaptionError::NonFinite);
            }
            let grid = hw_grid(s, self.time_steps.max(2))?;
            let Some(last) = grid.last() else {
                return Ok(T::zero());
            };
            let last_t = last.time;
            if last_t == 0. {
                let value = bermudan_payoff(model, ois, fwd, s, 0., T::zero());
                return value
                    .all_lanes_finite()
                    .then(|| s.signed_value(value))
                    .ok_or(FdHwSwaptionError::NonFinite);
            }
            let nx = self.state_points.max(51) | 1;
            std::alloc::Layout::array::<T>(nx).map_err(|_| FdHwSwaptionError::NonFinite)?;
            let xmax = (model.sigma * hw_var(model, T::from_f64(last_t)).sqrt() * 5.5)
                .max_val(T::from_f64(1e-4));
            let dx = xmax * 2.0 / T::from_f64((nx - 1) as f64);
            let xgrid = (0..nx)
                .map(|i| -xmax + dx * T::from_f64(i as f64))
                .collect::<Vec<_>>();
            let msteps = grid.len() - 1;
            let dx2 = dx * dx;
            let sig2 = model.sigma * model.sigma;
            let half_sig2_dx2 = sig2 / (dx2 * 2.0);
            let sig2_dx2 = sig2 / dx2;
            let a_over_2dx = model.a / (dx * 2.0);
            let mut values = vec![T::zero(); nx];
            for (i, x) in xgrid.iter().enumerate() {
                values[i] = bermudan_payoff(model, ois, fwd, s, last_t, *x);
            }
            if !values.iter().all(Real::all_lanes_finite) {
                return Err(FdHwSwaptionError::NonFinite);
            }
            let nint = nx - 2;
            let mut lower = vec![T::zero(); nint.saturating_sub(1)];
            let mut diag = vec![T::zero(); nint];
            let mut upper = vec![T::zero(); nint.saturating_sub(1)];
            let mut rhs = vec![T::zero(); nint];
            let mut out = vec![T::zero(); nint];
            let mut scratch = vec![T::zero(); nint];
            let mut new_values = vec![T::zero(); nx];
            let mut df_next = ois.discount_factor(last_t);
            let b_next = model.b_factor(0.0, last_t);
            let mut b_next_sq = b_next * b_next;
            for m in (0..msteps).rev() {
                let dt_f = grid[m + 1].time - grid[m].time;
                let dt = T::from_f64(dt_f);
                let theta = if msteps - m <= 2 {
                    T::one()
                } else {
                    T::from_f64(0.5)
                };
                let df_curr = ois.discount_factor(grid[m].time);
                let b_curr = model.b_factor(0.0, grid[m].time);
                let b_curr_sq = b_curr * b_curr;
                let phi = -((df_next / df_curr).ln()) / dt
                    + model.sigma * model.sigma * (b_curr_sq + b_next_sq) * 0.25;
                let bc_low = bermudan_payoff(model, ois, fwd, s, grid[m].time, xgrid[0]);
                let bc_high = bermudan_payoff(model, ois, fwd, s, grid[m].time, xgrid[nx - 1]);
                new_values[0] = bc_low;
                new_values[nx - 1] = bc_high;
                for i in 1..nx - 1 {
                    let ell = half_sig2_dx2 + a_over_2dx * xgrid[i];
                    let upp = half_sig2_dx2 - a_over_2dx * xgrid[i];
                    let c = -sig2_dx2 - (xgrid[i] + phi);
                    let ii = i - 1;
                    let a_left = -theta * dt * ell;
                    let a_right = -theta * dt * upp;
                    diag[ii] = T::one() - theta * dt * c;
                    if ii > 0 {
                        lower[ii - 1] = a_left;
                    }
                    if ii + 1 < nint {
                        upper[ii] = a_right;
                    }
                    rhs[ii] = values[i]
                        + (T::one() - theta)
                            * dt
                            * (ell * values[i - 1] + c * values[i] + upp * values[i + 1]);
                    if ii == 0 {
                        rhs[ii] -= a_left * bc_low;
                    }
                    if ii + 1 == nint {
                        rhs[ii] -= a_right * bc_high;
                    }
                }
                solve_tridiagonal(&lower, &diag, &upper, &rhs, &mut out, &mut scratch);
                new_values[1..nx - 1].copy_from_slice(&out);
                if grid[m].exercise {
                    for i in 1..nx - 1 {
                        new_values[i] = new_values[i].max_val(bermudan_payoff(
                            model,
                            ois,
                            fwd,
                            s,
                            grid[m].time,
                            xgrid[i],
                        ));
                    }
                }
                std::mem::swap(&mut values, &mut new_values);
                df_next = df_curr;
                b_next_sq = b_curr_sq;
                if !values.iter().all(Real::all_lanes_finite) {
                    return Err(FdHwSwaptionError::NonFinite);
                }
            }
            let out_val = values[nx / 2];
            out_val
                .all_lanes_finite()
                .then(|| s.signed_value(out_val))
                .ok_or(FdHwSwaptionError::NonFinite)
        })
    }

    pub fn price<T: Real, D: YieldTermStructure<T>, F: YieldTermStructure<T>>(
        &self,
        model: &ql_models::HullWhite1F<T>,
        ois: &D,
        fwd: &F,
        s: &BermudanSwaption,
    ) -> T {
        self.try_price(model, ois, fwd, s)
            .unwrap_or_else(|_| T::from_f64(f64::NAN))
    }
    pub fn price_single_curve<T: Real, C: YieldTermStructure<T>>(
        &self,
        m: &ql_models::HullWhite1F<T>,
        c: &C,
        s: &BermudanSwaption,
    ) -> T {
        self.price(m, c, c, s)
    }
    pub fn price_from_context<T: Real + 'static>(
        &self,
        m: &ql_models::HullWhite1F<T>,
        ctx: &ql_curves::MarketContext<T>,
        d: ql_curves::DiscountCurveId,
        f: ql_curves::ForwardIndexId,
        s: &BermudanSwaption,
    ) -> Option<T> {
        Some(self.price(m, ctx.discount_curve(d)?, ctx.forward_curve(f)?, s))
    }
}
