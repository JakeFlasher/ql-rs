use crate::cev_gjr_clv::nc_chi2_cdf;
use crate::short_rate::decay_integral_ratio;
use ql_ad::Real;
use ql_curves::YieldTermStructure;
use ql_math::quadrature::gauss_legendre;
use ql_math::{MathError, brent_solve_ad_analytic};

// =============================================================================
// 1. Cox–Ingersoll–Ross (1985) Short-Rate Engine (`QuantLib::CoxIngersollRoss`)
// =============================================================================

/// Parameters for the Cox–Ingersoll–Ross short-rate model
/// `dr_t = \kappa (\theta - r_t) dt + \sigma \sqrt{r_t} dW_t`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CirShortRateParams<T: Real = f64> {
    pub r0: T,
    pub kappa: T,
    pub theta: T,
    pub sigma: T,
}

impl<T: Real> CirShortRateParams<T> {
    pub fn new(r0: T, kappa: T, theta: T, sigma: T) -> Self {
        Self {
            r0,
            kappa,
            theta,
            sigma,
        }
    }

    pub fn feller_ratio(&self) -> T {
        if self.sigma.val().abs() < 1e-14 {
            T::from_f64(f64::INFINITY)
        } else {
            self.kappa * self.theta * 2.0 / (self.sigma * self.sigma)
        }
    }

    pub fn satisfies_feller(&self) -> bool {
        self.feller_ratio().val() >= 1.0
    }

    /// Affine bond sensitivity `B(t, T)` in `P(t, T) = A(t, T) e^{-B(t, T) r_t}`,
    /// written in terms of `e^{-h(T - t)}` so large horizons never overflow and
    /// `\sigma -> 0` or `h(T - t) -> 0` remain smooth in `Dual` / `Dual2`.
    pub fn b_factor(&self, t: f64, big_t: f64) -> T {
        let tau = big_t - t;
        if tau <= 0.0 {
            return T::zero();
        }
        let tau_t = T::from_f64(tau);
        let sig2 = self.sigma * self.sigma;
        let h = (self.kappa * self.kappa + sig2 * 2.0).sqrt();
        let ht = h * tau_t;
        if ht.val().abs() < 1e-6 {
            return tau_t * decay_integral_ratio(self.kappa * tau_t);
        }
        let e_mht = (-ht).exp();
        let one_m_e = T::one() - e_mht;
        let denom = (self.kappa + h) + (h - self.kappa) * e_mht;
        one_m_e * 2.0 / denom
    }

    /// Affine bond factor `A(t, T)` in `P(t, T) = A(t, T) e^{-B(t, T) r_t}`,
    /// factoring `\sigma^2` before the logarithm so `\sigma = 0` has zero `0/0` singularity.
    pub fn a_factor(&self, t: f64, big_t: f64) -> T {
        let tau = big_t - t;
        if tau <= 0.0 {
            return T::one();
        }
        let tau_t = T::from_f64(tau);
        let sig2 = self.sigma * self.sigma;
        let h = (self.kappa * self.kappa + sig2 * 2.0).sqrt();
        if h.val() < 1e-12 {
            return T::one();
        }
        let ht = h * tau_t;
        let one_m_e = ht * decay_integral_ratio(ht);
        let h_plus_k = h + self.kappa;
        // denom / (2*h) = 1 - u, where u = sigma^2 * (1 - e^{-h*tau}) / (h * (h + kappa)).
        let s_ratio = one_m_e / (h * h_plus_k);
        let u = sig2 * s_ratio;
        let log_a = if u.val().abs() < 0.01 {
            let mut series = T::one();
            let mut pow_u = T::one();
            for m in 1..=14 {
                pow_u *= u;
                series += pow_u / T::from_f64((m + 1) as f64);
            }
            self.kappa * self.theta * 2.0 * (-tau_t / h_plus_k + s_ratio * series)
        } else {
            (self.kappa * self.theta * 2.0 / sig2)
                * ((self.kappa - h) * tau_t * 0.5 - (T::one() - u).ln())
        };
        log_a.exp()
    }

    pub fn zcb_affine_coeffs(&self, t: f64, big_t: f64) -> (T, T) {
        (self.a_factor(t, big_t), self.b_factor(t, big_t))
    }

    pub fn zcb_price(&self, t: f64, big_t: f64, r_t: T) -> T {
        let (a, b) = self.zcb_affine_coeffs(t, big_t);
        a * (-b * r_t).exp()
    }

    pub fn discount_factor(&self, big_t: f64) -> T {
        self.zcb_price(0.0, big_t, self.r0)
    }

    /// Exact Cox–Ingersoll–Ross (1985) European Call/Put on a zero-coupon bond
    /// `P(expiry, maturity)` with strike `strike` (`QuantLib::CoxIngersollRoss::discountBondOption`).
    pub fn zcb_call_put(&self, expiry: f64, maturity: f64, strike: T, is_call: bool) -> T {
        assert!(
            strike.val() > 0.0 && maturity >= expiry && expiry >= 0.0,
            "CIR bond option requires positive strike and 0 <= expiry <= maturity"
        );
        let p_t = self.discount_factor(expiry);
        let p_s = self.discount_factor(maturity);
        if expiry < 1e-14 {
            return if is_call {
                (p_s - strike).max_val(T::zero())
            } else {
                (strike - p_s).max_val(T::zero())
            };
        }
        if self.sigma.val().abs() < 1e-12 || (maturity - expiry) < 1e-14 {
            return if is_call {
                (p_s - strike * p_t).max_val(T::zero())
            } else {
                (strike * p_t - p_s).max_val(T::zero())
            };
        }

        let a_ts = self.a_factor(expiry, maturity);
        let b_ts = self.b_factor(expiry, maturity);
        // Since r_{expiry} >= 0, P(expiry, maturity) <= A(expiry, maturity) almost surely.
        if strike.val() >= a_ts.val() {
            return if is_call {
                T::zero()
            } else {
                (strike * p_t - p_s).max_val(T::zero())
            };
        }

        let sig2 = self.sigma * self.sigma;
        let h = (self.kappa * self.kappa + sig2 * 2.0).sqrt();
        let e_mht = (-h * T::from_f64(expiry)).exp();
        let one_m_e = T::one() - e_mht;
        // rho = 2*h / (sigma^2 * (e^{h*t} - 1)) = 2*h * e^{-h*t} / (sigma^2 * (1 - e^{-h*t}))
        // rho_exp_ht = rho * e^{h*t} = 2*h / (sigma^2 * (1 - e^{-h*t}))
        let rho_exp_ht = h * 2.0 / (sig2 * one_m_e);
        let rho = rho_exp_ht * e_mht;
        let psi = (self.kappa + h) / sig2;

        let df = self.kappa * self.theta * 4.0 / sig2;
        let ncps = rho * rho_exp_ht * self.r0 * 2.0 / (rho + psi + b_ts);
        let ncpt = rho * rho_exp_ht * self.r0 * 2.0 / (rho + psi);

        let z = (a_ts / strike).ln() / b_ts;
        let call = p_s * nc_chi2_cdf(df, ncps, z * (rho + psi + b_ts) * 2.0)
            - strike * p_t * nc_chi2_cdf(df, ncpt, z * (rho + psi) * 2.0);
        if is_call {
            call.max_val(T::zero())
        } else {
            (call - p_s + strike * p_t).max_val(T::zero())
        }
    }

    /// Analytical CIR caplet (`is_caplet = true`) or floorlet (`is_caplet = false`)
    /// via zero-coupon bond option equivalence (`QuantLib::AnalyticCapFloorEngine`).
    pub fn caplet_floorlet(
        &self,
        fixing_time: f64,
        payment_time: f64,
        accrual: f64,
        strike_rate: T,
        notional: T,
        is_caplet: bool,
    ) -> T {
        let scale = T::one() + strike_rate * accrual;
        assert!(
            scale.val() > 0.0,
            "1 + accrual * strike_rate must be positive"
        );
        let bond_strike = T::one() / scale;
        notional * scale * self.zcb_call_put(fixing_time, payment_time, bond_strike, !is_caplet)
    }

    /// Jamshidian (1989) exact decomposition for an option on a coupon-bearing bond
    /// with future cashflows `(cashflow_times[i], cashflow_amounts[i])` after `expiry`.
    pub fn coupon_bond_option(
        &self,
        expiry: f64,
        cashflow_times: &[f64],
        cashflow_amounts: &[T],
        strike: T,
        is_call: bool,
    ) -> Result<T, MathError> {
        price_cir_bond_option(
            self,
            expiry,
            cashflow_times,
            cashflow_amounts,
            strike,
            is_call,
        )
    }

    /// Jamshidian (1989) payer/receiver European swaption under CIR.
    pub fn swaption_jamshidian(
        &self,
        expiry: f64,
        payment_times: &[f64],
        accruals: &[f64],
        fixed_rate: T,
        payer: bool,
    ) -> Result<T, MathError> {
        if payment_times.is_empty() {
            return Ok(T::zero());
        }
        let cashflows: Vec<T> = payment_times
            .iter()
            .enumerate()
            .map(|(i, _)| {
                let tau = accruals.get(i).copied().unwrap_or(1.0);
                if i + 1 == payment_times.len() {
                    fixed_rate * tau + T::one()
                } else {
                    fixed_rate * tau
                }
            })
            .collect();
        price_cir_bond_option(self, expiry, payment_times, &cashflows, T::one(), !payer)
    }
}

/// Jamshidian (1989) coupon-bond option decomposition under `CirShortRateParams`:
/// solves `\sum_i c_i A(t_E, t_i) e^{-B(t_E, t_i) r^*} = K` via AD-lifted Brent and sums
/// component non-central `\chi^2` zero-coupon bond options.
pub fn price_cir_bond_option<T: Real>(
    params: &CirShortRateParams<T>,
    expiry: f64,
    cashflow_times: &[f64],
    cashflow_amounts: &[T],
    strike: T,
    is_call: bool,
) -> Result<T, MathError> {
    assert_eq!(
        cashflow_times.len(),
        cashflow_amounts.len(),
        "cashflow_times and cashflow_amounts must have equal length"
    );
    let active: Vec<(f64, T, T, T)> = cashflow_times
        .iter()
        .zip(cashflow_amounts.iter())
        .filter(|&(&ti, ci)| ti > expiry && ci.val() > 0.0)
        .map(|(&ti, &ci)| {
            let (ai, bi) = params.zcb_affine_coeffs(expiry, ti);
            (ti, ci, ai, bi)
        })
        .collect();
    if active.is_empty() {
        return Ok(T::zero());
    }

    let p_exp = params.discount_factor(expiry);
    let pv_flows: T = active
        .iter()
        .map(|&(ti, ci, _, _)| ci * params.discount_factor(ti))
        .fold(T::zero(), |acc, x| acc + x);

    if expiry < 1e-14 || params.sigma.val().abs() < 1e-12 {
        return Ok(if is_call {
            (pv_flows - strike * p_exp).max_val(T::zero())
        } else {
            (strike * p_exp - pv_flows).max_val(T::zero())
        });
    }

    let max_bond_price: T = active
        .iter()
        .map(|&(_, ci, ai, _)| ci * ai)
        .fold(T::zero(), |acc, x| acc + x);

    if strike.val() <= 0.0 {
        return Ok(if is_call {
            pv_flows - strike * p_exp
        } else {
            T::zero()
        });
    }
    if strike.val() >= max_bond_price.val() {
        return Ok(if is_call {
            T::zero()
        } else {
            (strike * p_exp - pv_flows).max_val(T::zero())
        });
    }

    let f = |r: T| -> T {
        let mut sum = T::zero();
        for &(_, ci, ai, bi) in &active {
            sum += ci * ai * (-bi * r).exp();
        }
        sum - strike
    };

    let mut hi = 0.25_f64;
    while f(T::from_f64(hi)).val() > 0.0 && hi < 1e6 {
        hi *= 2.0;
    }

    let derivatives = |r: f64| -> (T, f64) {
        let mut fx = T::zero();
        let mut fxx = 0.0;
        for &(_, ci, ai, bi) in &active {
            let term = ci * ai * (-bi * T::from_f64(r)).exp();
            fx -= term * bi;
            fxx += term.val() * bi.val() * bi.val();
        }
        (fx, fxx)
    };

    let r_star = brent_solve_ad_analytic(f, derivatives, 0.0, hi, 1e-13, 200)?;
    let mut total = T::zero();
    for &(ti, ci, ai, bi) in &active {
        let ki = ai * (-bi * r_star).exp();
        total += ci * params.zcb_call_put(expiry, ti, ki, is_call);
    }
    Ok(total)
}

// =============================================================================
// 2. Brigo–Mercurio Extended CIR (`CIR++` / `QuantLib::ExtendedCoxIngersollRoss`)
// =============================================================================

/// Extended Cox–Ingersoll–Ross (`CIR++`) short-rate model `r_t = \varphi(t) + x_t`
/// where `dx_t = \kappa(\theta - x_t) dt + \sigma \sqrt{x_t} dW_t` and `\varphi(t)`
/// fits any initial `YieldTermStructure` identically (`QuantLib::ExtendedCoxIngersollRoss`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ExtendedCirModel<T: Real = f64> {
    pub x0: T,
    pub kappa: T,
    pub theta: T,
    pub sigma: T,
}

impl<T: Real> ExtendedCirModel<T> {
    pub fn new(x0: T, kappa: T, theta: T, sigma: T) -> Self {
        Self {
            x0,
            kappa,
            theta,
            sigma,
        }
    }

    pub fn from_cir(cir: CirShortRateParams<T>) -> Self {
        Self {
            x0: cir.r0,
            kappa: cir.kappa,
            theta: cir.theta,
            sigma: cir.sigma,
        }
    }

    pub fn base_cir(&self) -> CirShortRateParams<T> {
        CirShortRateParams {
            r0: self.x0,
            kappa: self.kappa,
            theta: self.theta,
            sigma: self.sigma,
        }
    }

    /// Deterministic term-structure shift `\varphi(t) = r_t - x_t` matching
    /// `QuantLib::ExtendedCoxIngersollRoss::FittingParameter`.
    pub fn shift_phi(&self, curve: &impl YieldTermStructure<T>, t: f64) -> T {
        let fwd = curve.instantaneous_forward(t);
        if t <= 0.0 {
            return fwd - self.x0;
        }
        let sig2 = self.sigma * self.sigma;
        let h = (self.kappa * self.kappa + sig2 * 2.0).sqrt();
        let t_t = T::from_f64(t);
        let e_mht = (-h * t_t).exp();
        let one_m_e = T::one() - e_mht;
        let denom_scaled = (self.kappa + h) + (h - self.kappa) * e_mht;
        let term1 = self.kappa * self.theta * 2.0 * one_m_e / denom_scaled;
        let term2 = self.x0 * h * h * 4.0 * e_mht / (denom_scaled * denom_scaled);
        fwd - term1 - term2
    }

    pub fn b_factor(&self, t: f64, big_t: f64) -> T {
        self.base_cir().b_factor(t, big_t)
    }

    pub fn zcb_affine_coeffs(
        &self,
        curve: &impl YieldTermStructure<T>,
        t: f64,
        big_t: f64,
    ) -> (T, T) {
        let base = self.base_cir();
        let b = base.b_factor(t, big_t);
        if big_t <= t {
            return (T::one(), T::zero());
        }
        let pt_mkt = curve.discount_factor(t);
        let ps_mkt = curve.discount_factor(big_t);
        let pt_cir = base.discount_factor(t);
        let ps_cir = base.discount_factor(big_t);
        let phi_t = self.shift_phi(curve, t);
        let a = base.a_factor(t, big_t) * (b * phi_t).exp() * (ps_mkt * pt_cir) / (pt_mkt * ps_cir);
        (a, b)
    }

    /// Zero-coupon bond price `P(t, T; r_t) = A^{ECIR}(t, T) e^{-B(t, T) r_t}`.
    pub fn zcb_price(&self, curve: &impl YieldTermStructure<T>, t: f64, big_t: f64, r_t: T) -> T {
        let (a, b) = self.zcb_affine_coeffs(curve, t, big_t);
        a * (-b * r_t).exp()
    }

    /// Model-implied initial discount factor `P(0, T)` (reproduces `curve.discount_factor(T)`).
    pub fn discount_factor(&self, curve: &impl YieldTermStructure<T>, big_t: f64) -> T {
        let r0 = curve.instantaneous_forward(0.0);
        self.zcb_price(curve, 0.0, big_t, r0)
    }

    /// Analytical zero-coupon bond Call/Put under `ExtendedCirModel` matching
    /// `QuantLib::ExtendedCoxIngersollRoss::discountBondOption`.
    pub fn zcb_call_put(
        &self,
        curve: &impl YieldTermStructure<T>,
        expiry: f64,
        maturity: f64,
        strike: T,
        is_call: bool,
    ) -> T {
        assert!(
            strike.val() > 0.0 && maturity >= expiry && expiry >= 0.0,
            "Extended CIR bond option requires positive strike and 0 <= expiry <= maturity"
        );
        let p_t = curve.discount_factor(expiry);
        let p_s = curve.discount_factor(maturity);
        if expiry < 1e-14 {
            return if is_call {
                (p_s - strike).max_val(T::zero())
            } else {
                (strike - p_s).max_val(T::zero())
            };
        }
        if self.sigma.val().abs() < 1e-12 || (maturity - expiry) < 1e-14 {
            return if is_call {
                (p_s - strike * p_t).max_val(T::zero())
            } else {
                (strike * p_t - p_s).max_val(T::zero())
            };
        }

        let base = self.base_cir();
        let a_cir = base.a_factor(expiry, maturity);
        let b = base.b_factor(expiry, maturity);
        let discount_shift =
            (p_t * base.discount_factor(maturity)) / (p_s * base.discount_factor(expiry));
        let eff_strike = strike * discount_shift;
        if eff_strike.val() >= a_cir.val() {
            return if is_call {
                T::zero()
            } else {
                (strike * p_t - p_s).max_val(T::zero())
            };
        }

        let sig2 = self.sigma * self.sigma;
        let h = (self.kappa * self.kappa + sig2 * 2.0).sqrt();
        let e_mht = (-h * T::from_f64(expiry)).exp();
        let one_m_e = T::one() - e_mht;
        let rho_exp_ht = h * 2.0 / (sig2 * one_m_e);
        let rho = rho_exp_ht * e_mht;
        let psi = (self.kappa + h) / sig2;

        // Note: r_0 - phi(0) == x_0 identically!
        let df = self.kappa * self.theta * 4.0 / sig2;
        let ncps = rho * rho_exp_ht * self.x0 * 2.0 / (rho + psi + b);
        let ncpt = rho * rho_exp_ht * self.x0 * 2.0 / (rho + psi);

        let z = (a_cir / eff_strike).ln() / b;
        let call = p_s * nc_chi2_cdf(df, ncps, z * (rho + psi + b) * 2.0)
            - strike * p_t * nc_chi2_cdf(df, ncpt, z * (rho + psi) * 2.0);
        if is_call {
            call.max_val(T::zero())
        } else {
            (call - p_s + strike * p_t).max_val(T::zero())
        }
    }

    /// Jamshidian (1989) coupon-bond option decomposition under `ExtendedCirModel` (`CIR++`).
    pub fn coupon_bond_option(
        &self,
        curve: &impl YieldTermStructure<T>,
        expiry: f64,
        cashflow_times: &[f64],
        cashflow_amounts: &[T],
        strike: T,
        is_call: bool,
    ) -> Result<T, MathError> {
        assert_eq!(cashflow_times.len(), cashflow_amounts.len());
        let base = self.base_cir();
        let p_t = curve.discount_factor(expiry);
        let p_t_cir = base.discount_factor(expiry);

        // P^{ECIR}(t_E, t_i; phi(t_E) + x) = a_tilde_i * exp(-B(t_E, t_i) * x) for x >= 0
        let active: Vec<(f64, T, T, T)> = cashflow_times
            .iter()
            .zip(cashflow_amounts.iter())
            .filter(|&(&ti, ci)| ti > expiry && ci.val() > 0.0)
            .map(|(&ti, &ci)| {
                let p_i = curve.discount_factor(ti);
                let p_i_cir = base.discount_factor(ti);
                let a_tilde = base.a_factor(expiry, ti) * (p_i * p_t_cir) / (p_t * p_i_cir);
                let b_i = base.b_factor(expiry, ti);
                (ti, ci, a_tilde, b_i)
            })
            .collect();
        if active.is_empty() {
            return Ok(T::zero());
        }

        let pv_flows: T = active
            .iter()
            .map(|&(ti, ci, _, _)| ci * curve.discount_factor(ti))
            .fold(T::zero(), |acc, x| acc + x);

        if expiry < 1e-14 || self.sigma.val().abs() < 1e-12 {
            return Ok(if is_call {
                (pv_flows - strike * p_t).max_val(T::zero())
            } else {
                (strike * p_t - pv_flows).max_val(T::zero())
            });
        }

        let max_bond_price: T = active
            .iter()
            .map(|&(_, ci, a_tilde, _)| ci * a_tilde)
            .fold(T::zero(), |acc, x| acc + x);

        if strike.val() <= 0.0 {
            return Ok(if is_call {
                pv_flows - strike * p_t
            } else {
                T::zero()
            });
        }
        if strike.val() >= max_bond_price.val() {
            return Ok(if is_call {
                T::zero()
            } else {
                (strike * p_t - pv_flows).max_val(T::zero())
            });
        }

        let f = |x: T| -> T {
            let mut sum = T::zero();
            for &(_, ci, a_tilde, bi) in &active {
                sum += ci * a_tilde * (-bi * x).exp();
            }
            sum - strike
        };

        let mut hi = 0.25_f64;
        while f(T::from_f64(hi)).val() > 0.0 && hi < 1e6 {
            hi *= 2.0;
        }

        let derivatives = |x: f64| -> (T, f64) {
            let mut fx = T::zero();
            let mut fxx = 0.0;
            for &(_, ci, a_tilde, bi) in &active {
                let term = ci * a_tilde * (-bi * T::from_f64(x)).exp();
                fx -= term * bi;
                fxx += term.val() * bi.val() * bi.val();
            }
            (fx, fxx)
        };

        let x_star = brent_solve_ad_analytic(f, derivatives, 0.0, hi, 1e-13, 200)?;
        let mut total = T::zero();
        for &(ti, ci, a_tilde, bi) in &active {
            let ki = a_tilde * (-bi * x_star).exp();
            total += ci * self.zcb_call_put(curve, expiry, ti, ki, is_call);
        }
        Ok(total)
    }
}

// =============================================================================
// 3. Generalized Hull–White & Black–Karasinski Short-Rate Engine / Tree
// =============================================================================

/// Short-rate transformation `f(r)` in `df(r_t) = [\theta(t) - a(t) f(r_t)] dt + \sigma(t) dW_t`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum GhwShortRateMapping {
    /// `f(r) = r`, `f^{-1}(y) = y` (Generalized Hull–White with piecewise `a(t), \sigma(t)`).
    #[default]
    Arithmetic,
    /// `f(r) = \ln r`, `f^{-1}(y) = e^y` (Black–Karasinski with piecewise `a(t), \sigma(t)`).
    LogRate,
}

#[derive(Clone, Debug, PartialEq)]
struct LinearFlatSchedule<T: Real> {
    times: Vec<f64>,
    values: Vec<T>,
}

impl<T: Real> LinearFlatSchedule<T> {
    fn new(times: Vec<f64>, values: Vec<T>) -> Self {
        assert!(
            !times.is_empty() && times.len() == values.len(),
            "GeneralizedHullWhite schedule requires non-empty aligned times and values"
        );
        for w in times.windows(2) {
            assert!(
                w[0] < w[1],
                "GeneralizedHullWhite schedule times must be strictly increasing"
            );
        }
        Self { times, values }
    }

    fn eval(&self, t: f64) -> T {
        let n = self.times.len();
        if n == 1 || t <= self.times[0] {
            return self.values[0];
        }
        if t >= self.times[n - 1] {
            return self.values[n - 1];
        }
        let i = self
            .times
            .partition_point(|&x| x <= t)
            .saturating_sub(1)
            .min(n - 2);
        let w = (t - self.times[i]) / (self.times[i + 1] - self.times[i]);
        self.values[i] * (1.0 - w) + self.values[i + 1] * w
    }

    /// Exact definite integral `\int_{t_0}^{t_1} s(u) du` of the piecewise-linear flat schedule.
    fn integrate(&self, t0: f64, t1: f64) -> T {
        if t1 <= t0 {
            return T::zero();
        }
        let mut knots = Vec::with_capacity(self.times.len() + 2);
        knots.push(t0);
        for &tk in &self.times {
            if tk > t0 && tk < t1 {
                knots.push(tk);
            }
        }
        knots.push(t1);
        let mut sum = T::zero();
        for w in knots.windows(2) {
            let (a, b) = (w[0], w[1]);
            sum += (self.eval(a) + self.eval(b)) * (0.5 * (b - a));
        }
        sum
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GhwBranch<T: Real = f64> {
    /// Central target index `k` in step `i + 1` (relative to `j_min[i + 1]`, target offsets are `k_rel - 1, k_rel, k_rel + 1`).
    pub k_center: i32,
    pub p_down: T,
    pub p_mid: T,
    pub p_up: T,
}

/// Calibrated trinomial short-rate tree for `GeneralizedHullWhite` (both Hull–White
/// `Arithmetic` and Black–Karasinski `LogRate`), reproducing initial discount factors
/// to machine precision at every grid horizon.
#[derive(Clone, Debug, PartialEq)]
pub struct GhwTrinomialTree<T: Real = f64> {
    pub mapping: GhwShortRateMapping,
    pub time_grid: Vec<f64>,
    pub dx: Vec<T>,
    pub j_min: Vec<i32>,
    pub j_max: Vec<i32>,
    pub shift_g: Vec<T>,
    pub state_prices: Vec<Vec<T>>,
    branchings: Vec<Vec<GhwBranch<T>>>,
}

impl<T: Real> GhwTrinomialTree<T> {
    pub fn num_steps(&self) -> usize {
        self.time_grid.len().saturating_sub(1)
    }

    pub fn level_size(&self, step: usize) -> usize {
        (self.j_max[step] - self.j_min[step] + 1) as usize
    }

    #[inline]
    pub fn short_rate(&self, step: usize, node_idx: usize) -> T {
        let j = self.j_min[step] + (node_idx as i32);
        let y = self.shift_g[step] + self.dx[step] * (j as f64);
        match self.mapping {
            GhwShortRateMapping::Arithmetic => y,
            GhwShortRateMapping::LogRate => y.exp(),
        }
    }

    /// Sum of Arrow–Debreu state prices `\sum_j Q_{step, j}` at `step`.
    pub fn state_price_discount(&self, step: usize) -> T {
        self.state_prices[step]
            .iter()
            .copied()
            .fold(T::zero(), |acc, q| acc + q)
    }

    /// Roll back a slice of values at `step + 1` to `step` with single-step discounting.
    pub fn rollback_step(&self, step: usize, next_values: &[T]) -> Vec<T> {
        let n_curr = self.level_size(step);
        assert_eq!(next_values.len(), self.level_size(step + 1));
        let dt = self.time_grid[step + 1] - self.time_grid[step];
        let j_min_next = self.j_min[step + 1];
        let mut curr = Vec::with_capacity(n_curr);
        for node_idx in 0..n_curr {
            let br = &self.branchings[step][node_idx];
            let c_idx = (br.k_center - j_min_next) as usize;
            let cont = br.p_down * next_values[c_idx - 1]
                + br.p_mid * next_values[c_idx]
                + br.p_up * next_values[c_idx + 1];
            let df = (-self.short_rate(step, node_idx) * dt).exp();
            curr.push(df * cont);
        }
        curr
    }

    /// Roll back a vector of values defined on `from_step` all the way to step `0`.
    pub fn rollback_to_zero(&self, from_step: usize, terminal_values: &[T]) -> T {
        let mut vals = terminal_values.to_vec();
        for step in (0..from_step).rev() {
            vals = self.rollback_step(step, &vals);
        }
        vals[0]
    }

    /// Compute the vector of zero-coupon bond prices `P(t_{expiry_step}, t_{maturity_step})`
    /// across all nodes at `expiry_step`.
    pub fn discount_bond_slice(&self, expiry_step: usize, maturity_step: usize) -> Vec<T> {
        assert!(expiry_step <= maturity_step && maturity_step <= self.num_steps());
        let mut vals = vec![T::one(); self.level_size(maturity_step)];
        for step in (expiry_step..maturity_step).rev() {
            vals = self.rollback_step(step, &vals);
        }
        vals
    }

    /// Zero-coupon bond price `P(0, t_{maturity_step})` computed via backward induction.
    pub fn discount_bond(&self, maturity_step: usize) -> T {
        self.discount_bond_slice(0, maturity_step)[0]
    }

    /// European Call or Put at `expiry_step` on a zero-coupon bond maturing at `maturity_step`.
    pub fn zcb_option(
        &self,
        expiry_step: usize,
        maturity_step: usize,
        strike: T,
        is_call: bool,
    ) -> T {
        let bond_slice = self.discount_bond_slice(expiry_step, maturity_step);
        let payoff: Vec<T> = bond_slice
            .into_iter()
            .map(|p| {
                if is_call {
                    (p - strike).max_val(T::zero())
                } else {
                    (strike - p).max_val(T::zero())
                }
            })
            .collect();
        self.rollback_to_zero(expiry_step, &payoff)
    }

    /// European Call or Put at `expiry_step` on a coupon-bearing bond with `(step_idx, amount)`
    /// cashflows strictly after `expiry_step`.
    pub fn coupon_bond_option(
        &self,
        expiry_step: usize,
        cashflows: &[(usize, T)],
        strike: T,
        is_call: bool,
    ) -> T {
        let max_step = cashflows
            .iter()
            .filter(|&&(s, _)| s > expiry_step)
            .map(|&(s, _)| s)
            .max()
            .unwrap_or(expiry_step);
        if max_step <= expiry_step {
            return T::zero();
        }
        let mut bond_vals = vec![T::zero(); self.level_size(max_step)];
        for &(s, amt) in cashflows {
            if s == max_step {
                for v in &mut bond_vals {
                    *v += amt;
                }
            }
        }
        for step in (expiry_step..max_step).rev() {
            bond_vals = self.rollback_step(step, &bond_vals);
            if step > expiry_step {
                for &(s, amt) in cashflows {
                    if s == step {
                        for v in &mut bond_vals {
                            *v += amt;
                        }
                    }
                }
            }
        }
        let opt_payoff: Vec<T> = bond_vals
            .into_iter()
            .map(|p| {
                if is_call {
                    (p - strike).max_val(T::zero())
                } else {
                    (strike - p).max_val(T::zero())
                }
            })
            .collect();
        self.rollback_to_zero(expiry_step, &opt_payoff)
    }
}

/// Generalized Hull–White / Black–Karasinski short-rate model
/// `df(r_t) = [\theta(t) - a(t) f(r_t)] dt + \sigma(t) dW_t`
/// (`QuantLib::GeneralizedHullWhite`).
#[derive(Clone, Debug, PartialEq)]
pub struct GeneralizedHullWhite<T: Real = f64> {
    speed: LinearFlatSchedule<T>,
    vol: LinearFlatSchedule<T>,
    pub mapping: GhwShortRateMapping,
}

impl<T: Real> GeneralizedHullWhite<T> {
    pub fn new(
        speed_times: Vec<f64>,
        speed_values: Vec<T>,
        vol_times: Vec<f64>,
        vol_values: Vec<T>,
        mapping: GhwShortRateMapping,
    ) -> Self {
        Self {
            speed: LinearFlatSchedule::new(speed_times, speed_values),
            vol: LinearFlatSchedule::new(vol_times, vol_values),
            mapping,
        }
    }

    pub fn hull_white(
        speed_times: Vec<f64>,
        speed_values: Vec<T>,
        vol_times: Vec<f64>,
        vol_values: Vec<T>,
    ) -> Self {
        Self::new(
            speed_times,
            speed_values,
            vol_times,
            vol_values,
            GhwShortRateMapping::Arithmetic,
        )
    }

    pub fn black_karasinski(
        speed_times: Vec<f64>,
        speed_values: Vec<T>,
        vol_times: Vec<f64>,
        vol_values: Vec<T>,
    ) -> Self {
        Self::new(
            speed_times,
            speed_values,
            vol_times,
            vol_values,
            GhwShortRateMapping::LogRate,
        )
    }

    pub fn constant_hull_white(a: T, sigma: T) -> Self {
        Self::hull_white(vec![0.0], vec![a], vec![0.0], vec![sigma])
    }

    pub fn constant_black_karasinski(a: T, sigma: T) -> Self {
        Self::black_karasinski(vec![0.0], vec![a], vec![0.0], vec![sigma])
    }

    pub fn speed_at(&self, t: f64) -> T {
        self.speed.eval(t)
    }

    pub fn vol_at(&self, t: f64) -> T {
        self.vol.eval(t)
    }

    fn subintervals(&self, t0: f64, t1: f64) -> Vec<(f64, f64)> {
        let mut pts = Vec::with_capacity(self.speed.times.len() + self.vol.times.len() + 2);
        pts.push(t0);
        for &tk in self.speed.times.iter().chain(self.vol.times.iter()) {
            if tk > t0 && tk < t1 {
                pts.push(tk);
            }
        }
        pts.push(t1);
        pts.sort_by(|a, b| a.total_cmp(b));
        pts.dedup_by(|a, b| (*a - *b).abs() < 1e-14);
        pts.windows(2).map(|w| (w[0], w[1])).collect()
    }

    /// Gurrieri–Nakabayashi–Wong (2009) analytical `B(t, T) = \int_t^T \exp(-\int_t^u a(s) ds) du`
    /// (`QuantLib::GeneralizedHullWhite::B`, exact for `Arithmetic` Hull–White).
    pub fn analytic_hw_b(&self, t: f64, big_t: f64) -> T {
        if big_t <= t {
            return T::zero();
        }
        let rule = gauss_legendre(24);
        let mut b = T::zero();
        for (left, right) in self.subintervals(t, big_t) {
            let mid = 0.5 * (left + right);
            let half = 0.5 * (right - left);
            for (&node, &weight) in rule.nodes().iter().zip(rule.weights().iter()) {
                let u = mid + half * node;
                let int_a = self.speed.integrate(t, u);
                b += (-int_a).exp() * (half * weight);
            }
        }
        b
    }

    /// Gurrieri–Nakabayashi–Wong (2009) analytical short-rate variance
    /// `V(t, T) = \int_t^T \sigma(u)^2 \exp(-2 \int_u^T a(s) ds) du` (`QuantLib::GeneralizedHullWhite::V`).
    pub fn analytic_hw_v(&self, t: f64, big_t: f64) -> T {
        if big_t <= t {
            return T::zero();
        }
        let rule = gauss_legendre(24);
        let mut v = T::zero();
        for (left, right) in self.subintervals(t, big_t) {
            let mid = 0.5 * (left + right);
            let half = 0.5 * (right - left);
            for (&node, &weight) in rule.nodes().iter().zip(rule.weights().iter()) {
                let u = mid + half * node;
                let sig = self.vol.eval(u);
                let int_a = self.speed.integrate(u, big_t);
                v += sig * sig * (-int_a * 2.0).exp() * (half * weight);
            }
        }
        v
    }

    /// Analytical zero-coupon bond Call/Put for `Arithmetic` Generalized Hull–White
    /// (`QuantLib::GeneralizedHullWhite::discountBondOption`).
    pub fn analytic_hw_zcb_option(
        &self,
        curve: &impl YieldTermStructure<T>,
        expiry: f64,
        maturity: f64,
        strike: T,
        is_call: bool,
    ) -> T {
        assert_eq!(
            self.mapping,
            GhwShortRateMapping::Arithmetic,
            "analytic_hw_zcb_option is only valid for Arithmetic (Hull-White) mapping"
        );
        let pe = curve.discount_factor(expiry);
        let pm = curve.discount_factor(maturity);
        if expiry <= 0.0 || maturity <= expiry {
            return if is_call {
                (pm - strike * pe).max_val(T::zero())
            } else {
                (strike * pe - pm).max_val(T::zero())
            };
        }
        let b_tt = self.analytic_hw_b(expiry, maturity);
        let v_r = self.analytic_hw_v(0.0, expiry);
        let sigma_p = b_tt * v_r.max_val(T::zero()).sqrt();
        if sigma_p.val() <= 1e-15 {
            return if is_call {
                (pm - strike * pe).max_val(T::zero())
            } else {
                (strike * pe - pm).max_val(T::zero())
            };
        }
        let h = ((pm / (pe * strike)).ln() + sigma_p * sigma_p * 0.5) / sigma_p;
        if is_call {
            pm * h.norm_cdf() - strike * pe * (h - sigma_p).norm_cdf()
        } else {
            strike * pe * (-h + sigma_p).norm_cdf() - pm * (-h).norm_cdf()
        }
    }

    /// Build a calibrated trinomial short-rate tree on a uniform grid `[0, horizon]`
    /// with `n_steps` intervals.
    pub fn build_uniform_tree(
        &self,
        curve: &impl YieldTermStructure<T>,
        horizon: f64,
        n_steps: usize,
    ) -> Result<GhwTrinomialTree<T>, MathError> {
        assert!(horizon > 0.0 && n_steps >= 1);
        let dt = horizon / (n_steps as f64);
        let mut grid: Vec<f64> = (0..=n_steps).map(|i| (i as f64) * dt).collect();
        grid[n_steps] = horizon;
        self.build_tree(curve, &grid)
    }

    /// Build a Hull–White / Clewlow–Strickland trinomial short-rate tree on `time_grid`
    /// (`0 = t_0 < t_1 < ... < t_N`), calibrating `g(t_i)` at each step via forward Arrow–Debreu
    /// induction so `P^{tree}(0, t_{i+1}) == curve.discount_factor(t_{i+1})` to machine precision.
    pub fn build_tree(
        &self,
        curve: &impl YieldTermStructure<T>,
        time_grid: &[f64],
    ) -> Result<GhwTrinomialTree<T>, MathError> {
        assert!(
            time_grid.len() >= 2 && time_grid[0].abs() < 1e-14,
            "GhwTrinomialTree requires time_grid starting at 0.0 with at least 2 points"
        );
        for w in time_grid.windows(2) {
            assert!(
                w[1] > w[0],
                "GhwTrinomialTree time_grid must be strictly increasing"
            );
        }

        let n_steps = time_grid.len() - 1;
        let mut dt_max = 0.0_f64;
        let mut v2_cache = Vec::with_capacity(n_steps);
        let mut dx_floor_var = T::zero();

        for i in 0..n_steps {
            let t = time_grid[i];
            let dt = time_grid[i + 1] - t;
            dt_max = dt_max.max(dt);
            let a_i = self.speed.eval(t);
            let sig_i = self.vol.eval(t);
            let v2 = sig_i * sig_i * T::from_f64(dt) * decay_integral_ratio(a_i * (2.0 * dt));
            dx_floor_var = dx_floor_var.max_val(v2);
            v2_cache.push(v2);
        }
        let dx_floor = (dx_floor_var * 3.0).sqrt();

        let mut dx = Vec::with_capacity(n_steps + 1);
        dx.push(T::zero());
        let mut j_min = Vec::with_capacity(n_steps + 1);
        let mut j_max = Vec::with_capacity(n_steps + 1);
        j_min.push(0);
        j_max.push(0);

        let mut branchings: Vec<Vec<GhwBranch<T>>> = Vec::with_capacity(n_steps);
        for i in 0..n_steps {
            let t = time_grid[i];
            let dt = time_grid[i + 1] - t;
            let v2 = v2_cache[i];
            let v = v2.max_val(T::from_f64(1e-30)).sqrt();
            let dx_nat = v * 3.0_f64.sqrt();
            let use_floor = dt < 0.01 * dt_max && dx_nat.val() < dx_floor.val();
            let dx_next = if use_floor { dx_floor } else { dx_nat };
            dx.push(dx_next);

            let a_i = self.speed.eval(t);
            let decay_exp = (-a_i * dt).exp();
            let dx2 = dx_next * dx_next;

            let lo_j = j_min[i];
            let hi_j = j_max[i];
            let mut step_branches = Vec::with_capacity((hi_j - lo_j + 1) as usize);
            let mut next_min = i32::MAX;
            let mut next_max = i32::MIN;

            for j in lo_j..=hi_j {
                let x = dx[i] * (j as f64);
                let m = x * decay_exp;
                let k_center = (m.val() / dx_next.val() + 0.5).floor() as i32;
                let e = m - dx_next * (k_center as f64);
                let e2 = e * e;

                let (p_down, p_mid, p_up) = if use_floor {
                    (
                        (v2 + e2 - e * dx_next) / (dx2 * 2.0),
                        T::one() - (v2 + e2) / dx2,
                        (v2 + e2 + e * dx_next) / (dx2 * 2.0),
                    )
                } else {
                    let e_sqrt3 = e * 3.0_f64.sqrt();
                    (
                        (T::one() + e2 / v2 - e_sqrt3 / v) / 6.0,
                        (T::from_f64(2.0) - e2 / v2) / 3.0,
                        (T::one() + e2 / v2 + e_sqrt3 / v) / 6.0,
                    )
                };

                next_min = next_min.min(k_center - 1);
                next_max = next_max.max(k_center + 1);
                step_branches.push(GhwBranch {
                    k_center,
                    p_down,
                    p_mid,
                    p_up,
                });
            }

            j_min.push(next_min);
            j_max.push(next_max);
            branchings.push(step_branches);
        }

        // Forward Arrow–Debreu induction to calibrate shift_g[i] to P^{mkt}(0, t_{i+1})
        let mut state_prices: Vec<Vec<T>> = Vec::with_capacity(n_steps + 1);
        state_prices.push(vec![T::one()]);
        let mut shift_g = Vec::with_capacity(n_steps + 1);

        for i in 0..n_steps {
            let dt = time_grid[i + 1] - time_grid[i];
            let target_df = curve.discount_factor(time_grid[i + 1]);
            let q_curr = &state_prices[i];
            let lo_j = j_min[i];
            let n_curr = q_curr.len();

            let g_i = match self.mapping {
                GhwShortRateMapping::Arithmetic => {
                    // Closed-form exact solution for f(r) = r:
                    // \sum_j Q_{i,j} e^{-(g_i + x_{i,j}) dt} = target_df
                    let mut weighted = T::zero();
                    for (idx, &q_val) in q_curr.iter().enumerate() {
                        let j = lo_j + (idx as i32);
                        let x = dx[i] * (j as f64);
                        weighted += q_val * (-x * dt).exp();
                    }
                    -(target_df / weighted).ln() / dt
                }
                GhwShortRateMapping::LogRate => {
                    // Black–Karasinski f(r) = ln(r): strictly monotone root of
                    // \psi(g) = \sum_j Q_{i,j} \exp(-e^{g + x_{i,j}} dt) - target_df = 0
                    let sum_q = q_curr
                        .iter()
                        .copied()
                        .fold(T::zero(), |acc, q| acc + q)
                        .val();
                    let fwd_approx = (-(target_df.val() / sum_q.max(1e-15)).ln() / dt).max(1e-8);
                    let center = fwd_approx.ln();

                    let psi = |g: T| -> T {
                        let mut s = T::zero();
                        for (idx, &q_val) in q_curr.iter().enumerate() {
                            let j = lo_j + (idx as i32);
                            let x = dx[i] * (j as f64);
                            let r_node = (g + x).exp();
                            s += q_val * (-r_node * dt).exp();
                        }
                        s - target_df
                    };

                    let mut lo = center - 6.0;
                    let mut hi = center + 6.0;
                    while psi(T::from_f64(lo)).val() <= 0.0 && lo > -60.0 {
                        lo -= 6.0;
                    }
                    while psi(T::from_f64(hi)).val() >= 0.0 && hi < 60.0 {
                        hi += 6.0;
                    }

                    let derivatives = |g: f64| -> (T, f64) {
                        let g_t = T::from_f64(g);
                        let mut d1 = T::zero();
                        let mut d2 = 0.0;
                        for (idx, &q_val) in q_curr.iter().enumerate() {
                            let j = lo_j + (idx as i32);
                            let x = dx[i] * (j as f64);
                            let r_node = (g_t + x).exp();
                            let disc = (-r_node * dt).exp();
                            let w = q_val * disc * r_node * dt;
                            d1 -= w;
                            d2 += w.val() * (r_node.val() * dt - 1.0);
                        }
                        (d1, d2)
                    };

                    brent_solve_ad_analytic(psi, derivatives, lo, hi, 1e-14, 200)?
                }
            };

            shift_g.push(g_i);

            let n_next = (j_max[i + 1] - j_min[i + 1] + 1) as usize;
            let mut q_next = vec![T::zero(); n_next];
            let j_min_next = j_min[i + 1];

            for idx in 0..n_curr {
                let j = lo_j + (idx as i32);
                let y = g_i + dx[i] * (j as f64);
                let r_node = match self.mapping {
                    GhwShortRateMapping::Arithmetic => y,
                    GhwShortRateMapping::LogRate => y.exp(),
                };
                let q_disc = q_curr[idx] * (-r_node * dt).exp();
                let br = &branchings[i][idx];
                let c_idx = (br.k_center - j_min_next) as usize;
                q_next[c_idx - 1] += q_disc * br.p_down;
                q_next[c_idx] += q_disc * br.p_mid;
                q_next[c_idx + 1] += q_disc * br.p_up;
            }
            state_prices.push(q_next);
        }
        // Extend shift_g at terminal horizon for completeness
        shift_g.push(*shift_g.last().unwrap_or(&T::zero()));

        Ok(GhwTrinomialTree {
            mapping: self.mapping,
            time_grid: time_grid.to_vec(),
            dx,
            j_min,
            j_max,
            shift_g,
            state_prices,
            branchings,
        })
    }
}
