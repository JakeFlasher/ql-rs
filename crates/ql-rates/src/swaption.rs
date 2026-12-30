use crate::capfloor::option_pv;
use ql_ad::{Dual2, Real};
use ql_curves::{YieldTermStructure, discount_growth};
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
    ) -> (T, T) {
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
            return (T::zero(), T::zero());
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
        let (s, a) = self.forward_annuity(ois, fwd);
        self.normal_value(s, a, normal_vol)
    }

    fn normal_value<T: Real>(&self, s: T, a: T, vol: T) -> T {
        if vol.val() == 0. || self.expiry == 0. {
            return self.intrinsic(s, a, vol, T::one());
        }
        option_pv(self.notional, a, |cash| {
            ql_vol::bachelier_price(
                s,
                T::from_f64(self.strike),
                vol,
                T::from_f64(self.expiry),
                cash,
                self.is_payer,
            )
        })
    }

    fn intrinsic<T: Real>(&self, s: T, a: T, vol: T, scale: T) -> T {
        let gap = s - self.strike;
        let mut unit = (if self.is_payer { gap } else { -gap }).max_val(T::zero());
        if vol.val() == 0. && self.expiry > 0. && gap.val() == 0. {
            // Preserve fixed-ATM right vega and the legacy singular jet for a
            // moving forward at the deterministic exercise kink.
            if gap.has_nonzero_derivative_lanes() {
                unit += gap.powf(0.5) * T::zero();
            }
            unit += vol * scale * self.expiry.sqrt() / std::f64::consts::TAU.sqrt();
        }
        T::sum_products(&[(ql_ad::ScaledJetCoeff::from_f64(self.notional), [a, unit])])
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
        let (s, a) = self.forward_annuity(ois, fwd);
        let f = s + shift;
        let k = T::from_f64(self.strike + shift);
        if f.val() <= 0.0 || k.val() <= 0.0 || vol.val() == 0.0 || self.expiry == 0.0 {
            return self.intrinsic(s, a, vol, f);
        }
        self.shifted_black76_from_forward_annuity(s, a, f, k, vol)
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
        let (s, a) = self.forward_annuity(ois, fwd);
        let vol = normal_sabr_vol(
            s,
            T::from_f64(self.strike),
            self.expiry,
            alpha,
            beta,
            rho,
            nu,
        );
        if vol.val().is_nan() || vol.val() < 0. {
            return T::from_f64(f64::NAN);
        }
        assert!(vol.all_lanes_finite(), "swaption volatility must be finite");
        self.normal_value(s, a, vol)
    }

    fn forward_annuity_core<T: Real, D: YieldTermStructure<T>, F: YieldTermStructure<T>>(
        &self,
        ois: &D,
        fwd: &F,
    ) -> Result<(T, T), EuropeanSwaptionError> {
        let mut a = T::zero();
        let mut num = T::zero();
        let mut single = T::zero();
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
            let interest = discount_growth(fwd, w[0], df_f0, w[1], df_f1);
            a += df_ois * tau;
            if self.swap_times.len() == 2 {
                single = interest / tau;
            } else {
                num += interest * df_ois;
            }
        }
        if !a.all_lanes_finite() || !num.all_lanes_finite() {
            return Err(EuropeanSwaptionError::NonFinite);
        }
        if a.val() <= 0.0 {
            return Err(EuropeanSwaptionError::InvalidCurve(
                "swaption annuity must be positive",
            ));
        }
        let s = if self.swap_times.len() == 2 {
            single
        } else {
            num / a
        };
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
                    let denominator = crate::market_model::accrual_factor(s, tau);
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
        Ok((s, ann))
    }

    fn try_forward_annuity<T: Real, D: YieldTermStructure<T>, F: YieldTermStructure<T>>(
        &self,
        ois: &D,
        fwd: &F,
    ) -> Result<(T, T), EuropeanSwaptionError> {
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

    fn shifted_black76_from_forward_annuity<T: Real>(&self, s: T, a: T, f: T, k: T, vol: T) -> T {
        option_pv(self.notional, a, |cash| {
            ql_vol::black76_price_with_difference(
                f,
                k,
                s - self.strike,
                vol,
                T::from_f64(self.expiry),
                cash,
                self.is_payer,
            )
        })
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
        let price = self.normal_value(s, a, normal_vol);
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
            let (s, a) = self.try_forward_annuity(ois, fwd)?;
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
            let (s, a) = self.try_forward_annuity(ois, fwd)?;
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
            let price = self.shifted_black76_from_forward_annuity(s, a, f, k, vol);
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
            let (s, a) = self.try_forward_annuity(ois, fwd)?;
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
        let interpolate = |f: fn(&SwaptionSabrNode<T>) -> T| {
            f(&self.nodes[i0][j0]) * w(0, 0)
                + f(&self.nodes[i0][j1]) * w(0, 1)
                + f(&self.nodes[i1][j0]) * w(1, 0)
                + f(&self.nodes[i1][j1]) * w(1, 1)
        };
        let alpha = interpolate(|p| p.alpha);
        let rho = interpolate(|p| p.rho);
        let nu = interpolate(|p| p.nu);
        // Keep valid supplied smiles, including a zero vol of vol. The
        // smile fitter's narrower bounds apply only inside the optimizer.
        (
            if alpha.val() > 0. {
                alpha
            } else {
                T::from_f64(1e-8)
            },
            if rho.val().abs() < 1. {
                rho
            } else {
                rho.max_val(T::from_f64(-0.999)).min_val(T::from_f64(0.999))
            },
            if nu.val() >= 0. {
                nu
            } else {
                T::from_f64(1e-8)
            },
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
        if let Ok(alpha) = crate::solve_sabr_alpha_from_atm(
            normal,
            forward,
            expiry,
            atm,
            T::from_f64(beta),
            nu,
            rho,
        ) {
            return alpha;
        }
        // Keep the legacy best-effort Newton fallback outside the checked domain.
        let a = if normal {
            atm * forward.max_val(T::from_f64(1e-6)).powf(-beta)
        } else {
            atm * forward.max_val(T::from_f64(1e-6)).powf(1.0 - beta)
        }
        .max_val(T::from_f64(1e-8));
        let at = |ar| {
            let f = Dual2::<1>::from_value(forward.val());
            Self::eval_sabr(
                (f, f),
                expiry,
                (
                    Dual2::variable(ar, 0),
                    beta,
                    Dual2::from_value(rho.val()),
                    Dual2::from_value(nu.val()),
                ),
                normal,
            )
        };
        let mut ar = a.val();
        for _ in 0..8 {
            let v = at(ar);
            if v.d1[0].abs() <= 1e-14 {
                break;
            }
            ar = (ar - (v.val - atm.val()) / v.d1[0]).max(1e-8);
        }
        let vad = at(ar);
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
        let valid = |axis: &[f64]| {
            !axis.is_empty()
                && axis.iter().all(|v| v.is_finite() && *v > 0.)
                && axis.windows(2).all(|w| w[0] < w[1])
        };
        if !valid(&expiries)
            || !valid(&tenors)
            || quotes.len() != expiries.len()
            || quotes.iter().any(|r| r.len() != tenors.len())
        {
            return Err(ql_math::MathError::NotBracketed);
        }
        let mut nodes = Vec::with_capacity(expiries.len());
        let mut cal = Vec::with_capacity(expiries.len());
        for (&e, row) in expiries.iter().zip(quotes) {
            let mut nr = Vec::with_capacity(tenors.len());
            let mut nc = Vec::with_capacity(tenors.len());
            for (&tenor, (f, q)) in tenors.iter().zip(row) {
                let c = ql_vol::CalibratedSabrSmile::calibrate(*f, e, beta, initial, q)?;
                nr.push(SwaptionSabrNode {
                    expiry: e,
                    swap_tenor: tenor,
                    forward: *f,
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
impl MidCurveSwaptionSpec {
    fn live(&self) -> bool {
        self.option_expiry > 0.
            && self.forward_swap_times.len() >= 2
            && self.forward_swap_times[0] >= self.option_expiry - 1e-12
    }
}

// Under the start-bond measure the receiver owns the signed coupon
// portfolio less the initial exchange. Keep its exact interest gap.
pub(crate) fn coupon_swaption<T: Real>(
    mut terms: Vec<ql_vol::gaussian_exposure::GaussianTerm<T>>,
    initial: T,
    gap: T,
    payer: bool,
) -> Result<T, ql_models::HwBondOptionError> {
    use ql_vol::gaussian_exposure::{
        GaussianTerm, gaussian_exposure_pair, net_value, positive_basket_option,
    };
    terms.retain(|t| t.pv.val() != 0. || t.pv.has_nonzero_derivative_lanes());
    if terms.iter().all(|p| p.pv.val() >= 0.) {
        return positive_basket_option(terms, initial, gap, !payer);
    }
    // A negative fixed rate makes the terminal bond the natural numeraire.
    if let Some((last, prior)) = terms.split_last()
        && prior.iter().all(|p| p.pv.val() <= 0.)
    {
        let terminal = *last;
        terms.pop();
        for p in &mut terms {
            p.pv = -p.pv;
            p.vol = terminal.vol - p.vol;
        }
        terms.push(GaussianTerm {
            pv: initial,
            vol: terminal.vol,
        });
        return positive_basket_option(terms, terminal.pv, -gap, payer);
    }
    // A varying projection basis can create several exercise regions.
    terms.push(GaussianTerm {
        pv: -initial,
        vol: T::zero(),
    });
    let correction = gap - net_value(&terms);
    terms.push(GaussianTerm {
        pv: correction,
        vol: T::zero(),
    });
    let (receive, pay) = gaussian_exposure_pair(&terms)?;
    Ok(if payer { pay } else { receive })
}

/// Physical midcurve swaption under the swap-start bond measure. The
/// floating basis is deterministic for each projected deposit.
pub fn price_midcurve_swaption_hw1f<T: Real, D: YieldTermStructure<T>, F: YieldTermStructure<T>>(
    model: &ql_models::HullWhite1F<T>,
    ois: &D,
    fwd: &F,
    s: &MidCurveSwaptionSpec,
) -> T {
    use ql_vol::gaussian_exposure::{CashSum, GaussianTerm};
    if !s.live() {
        return T::zero();
    }
    ql_ad::TapeScope::rollback_on_err(|| {
        let expiry = s.option_expiry;
        let start = s.forward_swap_times[0];
        let width = model.sigma.abs()
            * hw_var(model, T::from_f64(expiry)).sqrt()
            * (-model.a * (start - expiry)).exp();

        // Each reset exchanges two bonds. Adjacent coupons share a date.
        // Keep the net interest separately from the principal for small rates.
        let mut terms = Vec::<GaussianTerm<T>>::with_capacity(s.forward_swap_times.len());
        let mut initial = T::zero();
        let mut gap = CashSum::new(T::zero());
        let mut f0 = fwd.discount_factor(start);
        for w in s.forward_swap_times.windows(2) {
            let f1 = fwd.discount_factor(w[1]);
            let df = ois.discount_factor(w[1]);
            let growth = discount_growth(fwd, w[0], f0, w[1], f1);
            let reset = if growth.val() < -0.5 {
                ql_math::scaled_math::mul_ratio(df, f0, f1)
            } else {
                growth.mul_add(df, df)
            };
            if let Some(last) = terms.last_mut() {
                last.pv -= reset;
            } else {
                initial = reset;
            }
            let fixed = s.strike * (w[1] - w[0]);
            gap.add((T::from_f64(fixed) - growth) * df);
            terms.push(GaussianTerm {
                pv: T::from_f64(fixed).mul_add(df, df),
                vol: width * model.b_factor(start, w[1]),
            });
            f0 = f1;
        }
        let pv = coupon_swaption(terms, initial, gap.value(), s.is_payer)?;
        Ok::<_, ql_vol::gaussian_exposure::GaussianExposureError>(pv * s.notional)
    })
    .unwrap_or_else(|_| T::from_f64(f64::NAN))
}

/// A midcurve contract is a physical European option with deferred swap start.
pub fn price_midcurve_swaption_g2pp<T: Real, D: YieldTermStructure<T>, F: YieldTermStructure<T>>(
    model: &crate::G2PlusPlus<T>,
    ois: &D,
    fwd: &F,
    s: &MidCurveSwaptionSpec,
    n_quad: usize,
) -> T {
    if !s.live() {
        return T::zero();
    }
    let swaption = EuropeanSwaption {
        notional: s.notional,
        strike: s.strike,
        expiry: s.option_expiry,
        swap_times: s.forward_swap_times.clone(),
        is_payer: s.is_payer,
        settlement: SwaptionSettlement::Physical,
    };
    model.swaption_price_dual_curve(ois, fwd, &swaption, n_quad)
}

fn hw_var<T: Real>(model: &ql_models::HullWhite1F<T>, t: T) -> T {
    t * crate::g2::decay_ratio(model.a * t * 2.0)
}
// Resolve the deterministic curve factors and OU loadings once at each
// decision date. The short-rate grid is expressed in units of sigma.
fn bermudan_payoff<T: Real, D: YieldTermStructure<T>, F: YieldTermStructure<T>>(
    model: &ql_models::HullWhite1F<T>,
    ois: &D,
    fwd: &F,
    s: &BermudanSwaption,
    t: f64,
) -> impl Fn(T) -> T {
    let remaining = s.remaining_swap_times(t);
    let variance = model.sigma * model.sigma * hw_var(model, T::from_f64(t));
    let sb = model.sigma * model.b_factor(0., t);
    let shift = sb * sb * 0.5;
    let discount = ois.discount_factor(t);
    let bond = |pay: f64| {
        if pay <= t {
            return (T::one(), T::zero());
        }
        let b = model.b_factor(t, pay);
        let level = ois.discount_factor(pay) / discount * (-b * (shift + b * variance * 0.5)).exp();
        (level, b)
    };
    let start = remaining.first().copied().unwrap_or(t);
    let (p_start, b_start) = bond(start);
    let mut b_prev = b_start;
    let mut f_prev = fwd.discount_factor(start);
    let mut periods = Vec::with_capacity(remaining.len().saturating_sub(1));
    for w in remaining.windows(2) {
        let (df, b) = bond(w[1]);
        let next = fwd.discount_factor(w[1]);
        let load = if w[0] > t {
            (-model.a * (w[0] - t)).exp() * model.b_factor(w[0], w[1])
        } else {
            b
        };
        let log = ql_curves::log_discount_ratio(fwd, w[0], f_prev, w[1], next)
            + load * (shift + (b_prev + b) * variance * 0.5);
        periods.push((w[1] - w[0], df, b, log, load));
        f_prev = next;
        b_prev = b;
    }
    move |state: T| {
        if periods.is_empty() {
            return T::zero();
        }
        let x = model.sigma * state;
        let mut ann = T::zero();
        let mut float = T::zero();
        for &(tau, df, b, log, load) in &periods {
            let end = df * (-b * x).exp();
            ann += end * tau;
            float += (log + load * x).exp_m1() * end;
        }
        let intrinsic = match s.settlement {
            SwaptionSettlement::Physical => float - ann * s.strike,
            SwaptionSettlement::CashParYield => {
                let rate = float / ann;
                let mut cash_ann = T::zero();
                let mut df_par = p_start * (-b_start * x).exp();
                for &(tau, ..) in &periods {
                    let denominator = crate::market_model::accrual_factor(rate, tau);
                    if denominator.val() <= 0. {
                        return T::from_f64(f64::NAN);
                    }
                    df_par /= denominator;
                    cash_ann += df_par * tau;
                }
                cash_ann * (rate - s.strike)
            }
        };
        if !intrinsic.all_lanes_finite() {
            return T::from_f64(f64::NAN);
        }
        T::from_f64(s.notional.abs())
            * (if s.is_payer { intrinsic } else { -intrinsic }).max_val(T::zero())
    }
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
            return s.signed_value(bermudan_payoff(model, ois, fwd, s, 0.)(T::zero()));
        }
        let max_dt = grid
            .windows(2)
            .map(|w| w[1].time - w[0].time)
            .fold(0.0, f64::max);
        let dx = (hw_var(model, T::from_f64(max_dt)) * 3.).sqrt();
        let jmax = if model.a.val() * max_dt > 1e-4 {
            ((0.184 / (model.a.val() * max_dt)).ceil() as isize).max(1)
        } else {
            msteps as isize
        };
        let bound = |m: usize| (m as isize).min(jmax);
        let state = |m: usize, idx: usize| dx * T::from_f64((idx as isize - bound(m)) as f64);
        let step = |dt: T, limit| {
            ql_math::ou_moments::trinomial_step(dx, (-model.a * dt).exp(), hw_var(model, dt), limit)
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
                acc + q * (-model.sigma * state(m, i) * dt).exp()
            });
            let shift = (sum / ois.discount_factor(grid[m + 1].time)).ln() / dt;
            alpha.push(shift);
            next.clear();
            next.resize((2 * limit + 1) as usize, T::zero());
            for (i, &q) in current.iter().enumerate() {
                let x = state(m, i);
                let (start, weights) = transition(x);
                let disc = (-(shift + model.sigma * x) * dt).exp() * q;
                for (target, p) in next[start..start + 3].iter_mut().zip(weights) {
                    *target += disc * p;
                }
            }
            std::mem::swap(&mut current, &mut next);
        }
        let terminal = bermudan_payoff(model, ois, fwd, s, last.time);
        for (i, value) in current.iter_mut().enumerate() {
            *value = terminal(state(msteps, i));
        }
        for m in (0..msteps).rev() {
            let dt = T::from_f64(grid[m + 1].time - grid[m].time);
            let transition = step(dt, bound(m + 1));
            let exercise = grid[m]
                .exercise
                .then(|| bermudan_payoff(model, ois, fwd, s, grid[m].time));
            next.resize((2 * bound(m) + 1) as usize, T::zero());
            for (i, value) in next.iter_mut().enumerate() {
                let x = state(m, i);
                let (k, [pd, pm, pu]) = transition(x);
                *value = (-(alpha[m] + model.sigma * x) * dt).exp()
                    * (pd * current[k] + pm * current[k + 1] + pu * current[k + 2]);
                if let Some(payoff) = &exercise {
                    *value = value.max_val(payoff(x));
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
                let value = bermudan_payoff(model, ois, fwd, s, 0.)(T::zero());
                return value
                    .all_lanes_finite()
                    .then(|| s.signed_value(value))
                    .ok_or(FdHwSwaptionError::NonFinite);
            }
            let nx = self.state_points.max(51) | 1;
            std::alloc::Layout::array::<T>(nx).map_err(|_| FdHwSwaptionError::NonFinite)?;
            let xmax = hw_var(model, T::from_f64(last_t)).sqrt() * 5.5;
            let dx = xmax * 2.0 / T::from_f64((nx - 1) as f64);
            let xgrid = (0..nx)
                .map(|i| -xmax + dx * T::from_f64(i as f64))
                .collect::<Vec<_>>();
            let msteps = grid.len() - 1;
            let dx2 = dx * dx;
            let sig2_dx2 = T::one() / dx2;
            let half_sig2_dx2 = sig2_dx2 * 0.5;
            let a_over_2dx = model.a / (dx * 2.0);
            let terminal = bermudan_payoff(model, ois, fwd, s, last_t);
            let mut values: Vec<_> = xgrid.iter().copied().map(terminal).collect();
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
                let payoff = bermudan_payoff(model, ois, fwd, s, grid[m].time);
                let bc_low = payoff(xgrid[0]);
                let bc_high = payoff(xgrid[nx - 1]);
                new_values[0] = bc_low;
                new_values[nx - 1] = bc_high;
                for i in 1..nx - 1 {
                    let ell = half_sig2_dx2 + a_over_2dx * xgrid[i];
                    let upp = half_sig2_dx2 - a_over_2dx * xgrid[i];
                    let c = -sig2_dx2 - (model.sigma * xgrid[i] + phi);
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
                        let exercise = payoff(xgrid[i]);
                        if !exercise.all_lanes_finite() || !new_values[i].all_lanes_finite() {
                            return Err(FdHwSwaptionError::NonFinite);
                        }
                        new_values[i] = new_values[i].max_val(exercise);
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
