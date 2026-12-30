use crate::cev_gjr_clv::nc_chi2_cdf_or_sf;
use crate::short_rate::decay_integral_ratio;
use ql_ad::Real;
use ql_curves::YieldTermStructure;
use ql_math::quadrature::gauss_legendre;
use ql_math::{MathError, brent_solve_ad_analytic, cir_riccati, ou_moments::log_ratio};

#[inline]
fn option_payoff<T: Real>(spot: T, strike: T, is_call: bool) -> T {
    if is_call {
        (spot - strike).max_val(T::zero())
    } else {
        (strike - spot).max_val(T::zero())
    }
}

// At exercise the unit cash flow is exp(log_a - b * state). Its initial
// discount is a zero bond for rates or a survival probability for credit.
#[derive(Clone, Copy)]
pub(crate) struct CirOptionFlow<T> {
    pub amount: T,
    pub discount: T,
    pub log_a: T,
    pub b: T,
    // Preserve P(0,T)-P(0,t) when the levels round together.
    pub change: Option<T>,
}

enum CirExerciseLaw<T> {
    Deterministic,
    SmallNoise(T),
    ChiSquare { df: T, rate: T, numerator: T },
}

impl<T: Real> CirExerciseLaw<T> {
    fn new(base: &CirShortRateParams<T>, expiry: f64) -> Self {
        let zero = crate::cos::passive_zero;
        if expiry == 0.
            || zero(base.sigma)
            || (zero(base.r0) && (zero(base.kappa) || zero(base.theta)))
        {
            return Self::Deterministic;
        }
        let sig2 = base.sigma * base.sigma;
        let kt = base.kappa * expiry;
        let duration = decay_integral_ratio(kt) * expiry;
        let level = base.r0 * (-kt).exp() - base.theta * (-kt).exp_m1() * 0.5;
        // The two noncentral chi-square probabilities coincide to roundoff
        // at small noise. Use the variance of the linearized CIR state.
        if level.val() > 0. && sig2.val() * duration.val() < f64::EPSILON.sqrt() * level.val() {
            let sigma = if base.sigma.val() < 0. {
                -base.sigma
            } else {
                base.sigma
            };
            return Self::SmallNoise(sigma * (duration * level).sqrt());
        }
        let h = (base.kappa * base.kappa + sig2 * 2.).sqrt();
        let ht = h * expiry;
        let rho_exp_ht = h * 2. / (sig2 * -(-ht).exp_m1());
        let rho = rho_exp_ht * (-ht).exp();
        Self::ChiSquare {
            df: base.feller_ratio() * 2.,
            rate: rho + (base.kappa + h) / sig2,
            numerator: rho * rho_exp_ht * base.r0 * 2.,
        }
    }

    fn price(
        &self,
        flow: CirOptionFlow<T>,
        p_t: T,
        strike: T,
        is_call: bool,
        boundary: Option<T>,
    ) -> T {
        let CirOptionFlow {
            discount: p_s,
            log_a,
            b,
            change,
            ..
        } = flow;
        if let Some(delta) = change
            && !matches!(self, Self::ChiSquare { .. })
        {
            let width = if let Self::SmallNoise(sd) = self {
                *sd * b
            } else {
                T::zero()
            };
            let gap = delta + (T::one() - strike) * p_t;
            return ql_vol::black76_with_difference(
                p_s,
                p_t * strike,
                gap,
                width,
                T::one(),
                is_call,
            );
        }
        if matches!(self, Self::Deterministic) || b.val() == 0. {
            return option_payoff(p_s, strike * p_t, is_call);
        }
        if strike.val().ln() >= log_a.val() {
            return if is_call {
                T::zero()
            } else {
                (strike * p_t - p_s).max_val(T::zero())
            };
        }
        match *self {
            Self::Deterministic => unreachable!(),
            Self::SmallNoise(sd) => {
                p_t * ql_vol::black76_undiscounted(p_s / p_t, strike, sd * b, T::one(), is_call)
            }
            Self::ChiSquare {
                df,
                rate,
                numerator,
            } => {
                let state = boundary.unwrap_or_else(|| (log_a - strike.ln()) / b);
                let prob = |d: T| nc_chi2_cdf_or_sf(df, numerator / d, state * d * 2., !is_call);
                let value = p_s * prob(rate + b) - strike * p_t * prob(rate);
                (if is_call { value } else { -value }).max_val(T::zero())
            }
        }
    }
}

pub(crate) fn jamshidian_cir_bond_option<T: Real>(
    base: &CirShortRateParams<T>,
    active: &[CirOptionFlow<T>],
    p_exp: T,
    expiry: f64,
    strike: T,
    is_call: bool,
) -> Result<T, MathError> {
    let checked = |x: T| {
        x.all_lanes_finite()
            .then_some(x)
            .ok_or(MathError::NonFiniteEvaluation)
    };
    checked(p_exp)?;
    let law = CirExerciseLaw::new(base, expiry);
    if matches!(law, CirExerciseLaw::Deterministic) {
        let mut net = ql_vol::gaussian_exposure::CashSum::new(-strike * p_exp);
        for f in active {
            if let Some(delta) = f.change {
                net.add(f.amount * p_exp);
                net.add(f.amount * delta);
            } else {
                net.add(f.amount * f.discount);
            }
        }
        return Ok(option_payoff(checked(net.value())?, T::zero(), is_call));
    }
    if let &[flow] = active
        && flow.amount.val() > 0.
    {
        let k = checked(strike / flow.amount)?;
        if k.val() <= 0. {
            return Err(MathError::NonFiniteEvaluation);
        }
        return checked(flow.amount * law.price(flow, p_exp, k, is_call, None));
    }
    // Scale all terms at a trial state by the same positive factor.
    // The shift is held fixed for the implicit derivatives at the root.
    let shift = |r: f64| {
        active
            .iter()
            .map(|f| f.log_a.val() - f.b.val() * r)
            .fold(0., f64::max)
    };
    let residual = |r: T| {
        let offset = shift(r.val());
        active.iter().fold(T::zero(), |sum, f| {
            sum + f.amount * (f.log_a - f.b * r - offset).exp()
        }) - strike * (-offset).exp()
    };
    let probe = |r: f64| ql_ad::TapeScope::probe(|| residual(T::from_f64(r)).val());
    if probe(0.) <= 0. {
        let pv_flows = checked(
            active
                .iter()
                .fold(T::zero(), |sum, f| sum + f.amount * f.discount),
        )?;
        return checked(if is_call {
            T::zero()
        } else {
            (strike * p_exp - pv_flows).max_val(T::zero())
        });
    }

    let mut hi = 0.25_f64;
    loop {
        let f_hi = probe(hi);
        if !f_hi.is_finite() {
            return Err(MathError::NonFiniteEvaluation);
        }
        if f_hi <= 0. || hi >= 1e8 {
            break;
        }
        hi *= 2.;
    }
    let derivatives = |r: f64| -> (T, f64) {
        let mut fx = T::zero();
        let mut fxx = 0.;
        let offset = shift(r);
        for f in active {
            let term = f.amount * (f.log_a - f.b * r - offset).exp();
            fx -= term * f.b;
            fxx += term.val() * f.b.val() * f.b.val();
        }
        (fx, fxx)
    };
    let state = checked(brent_solve_ad_analytic(
        residual,
        derivatives,
        0.,
        hi,
        1e-13,
        200,
    )?)?;
    let mut total = T::zero();
    for &flow in active {
        let k = checked((flow.log_a - flow.b * state).exp())?;
        if k.val() <= 0. {
            return Err(MathError::NonFiniteEvaluation);
        }
        total += flow.amount * law.price(flow, p_exp, k, is_call, Some(state));
    }
    checked(total)
}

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

/// Rate-model projection; κ∫B can be representable even when ∫B is not.
#[derive(Clone, Copy)]
struct CirBondTerms<T> {
    b: T,
    k_integral: T,
    b_prime: T,
}
impl<T: Real> CirBondTerms<T> {
    fn price(self, theta: T, state: T) -> T {
        (-self.b.mul_add(state, self.k_integral * theta)).exp()
    }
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
        crate::heston::cir_feller_ratio(self.kappa, self.theta, self.sigma)
    }

    pub fn satisfies_feller(&self) -> bool {
        crate::heston::cir_feller_ratio(self.kappa.val(), self.theta.val(), self.sigma.val()) >= 1.
    }

    fn bond_terms(&self, tau: f64) -> CirBondTerms<T> {
        if tau <= 0.0 {
            return CirBondTerms {
                b: T::zero(),
                k_integral: T::zero(),
                b_prime: T::one(),
            };
        }
        // A signed volatility has always meant the same variance in this API.
        let vol = if self.sigma.val() < 0.0 {
            -self.sigma
        } else {
            self.sigma
        };
        let q = cir_riccati(self.kappa, vol, T::from_f64(tau));
        if self.kappa.val() >= 0.0 && !q.as_ref().is_ok_and(|q| q.integral.val().is_normal()) {
            // In units of the tenor: B=τB*, κ∫B=τ(κτ)I*. No division by an
            // underflowed moment or rejection of an otherwise representable B.
            let k = self.kappa * tau;
            if let Ok(q) = cir_riccati(k, vol * tau, T::one()) {
                return CirBondTerms {
                    b: q.b * tau,
                    k_integral: (k * q.integral) * tau,
                    b_prime: q.b_prime,
                };
            }
        }
        if let Ok(q) = q {
            return CirBondTerms {
                b: q.b,
                k_integral: self.kappa * q.integral,
                b_prime: q.b_prime,
            };
        }

        // Compatibility with permissive signed speeds and a requested rate
        // coefficient that can fit even when another Riccati risk lane cannot.
        let v = vol * vol;
        let h = (self.kappa * self.kappa + v * 2.0).sqrt();
        let ht = h * tau;
        let e = (-ht).exp();
        let decay = decay_integral_ratio(ht) * tau;
        let sum = h + self.kappa;
        let d = e * 2.0 + sum * decay;
        let k_integral = if h.val() < 1e-12 {
            T::zero()
        } else {
            let u = (v * decay) / sum;
            (self.kappa * 2.0 / sum) * (T::from_f64(tau) - decay * log_ratio(-u))
        };
        CirBondTerms {
            b: decay * 2.0 / d,
            k_integral,
            b_prime: (e / d) * (T::from_f64(4.0) / d),
        }
    }

    // Compose the two Riccati intervals instead of taking a ratio of
    // potentially underflowed prices. B times this state is the forward
    // log-bond adjustment shared by interest rates and survival bonds.
    pub(crate) fn forward_state(&self, b: T, start_b: T, start_prime: T) -> T {
        let z = (self.sigma * b) * (self.sigma * start_b) * 0.5;
        self.r0 * start_prime / (T::one() + z) + (self.kappa * start_b) * self.theta * log_ratio(z)
    }

    fn option_flow(
        &self,
        curve: Option<&dyn YieldTermStructure<T>>,
        expiry: f64,
        maturity: f64,
        p_t: T,
        discount: T,
        amount: T,
    ) -> CirOptionFlow<T> {
        let end = self.bond_terms(maturity - expiry);
        let b = end.b;
        let close = (discount.val() - p_t.val()).abs() <= f64::EPSILON.sqrt() * p_t.val();
        let log_a = -end.k_integral * self.theta;
        let (log_a, change) = if curve.is_some() || close {
            let start = self.bond_terms(expiry);
            let loading = b * self.forward_state(b, start.b, start.b_prime);
            let (growth, log_a) = if let Some(curve) = curve {
                let growth = ql_curves::log_discount_ratio(curve, expiry, p_t, maturity, discount);
                (growth, loading - growth)
            } else {
                (loading - log_a, log_a)
            };
            (log_a, close.then(|| p_t * (-growth).exp_m1()))
        } else {
            (log_a, None)
        };
        CirOptionFlow {
            amount,
            discount,
            log_a,
            b,
            change,
        }
    }

    /// Affine bond loading in `P(t,T;r)=A(t,T) exp(−B(t,T)r)`.
    pub fn b_factor(&self, t: f64, big_t: f64) -> T {
        self.bond_terms(big_t - t).b
    }

    pub fn a_factor(&self, t: f64, big_t: f64) -> T {
        self.zcb_affine_coeffs(t, big_t).0
    }

    pub fn zcb_affine_coeffs(&self, t: f64, big_t: f64) -> (T, T) {
        if big_t <= t {
            return (T::one(), T::zero());
        }
        let q = self.bond_terms(big_t - t);
        ((-q.k_integral * self.theta).exp(), q.b)
    }

    pub fn zcb_price(&self, t: f64, big_t: f64, r_t: T) -> T {
        self.bond_terms(big_t - t).price(self.theta, r_t)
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
        let flow = self.option_flow(None, expiry, maturity, p_t, p_s, T::one());
        CirExerciseLaw::new(self, expiry).price(flow, p_t, strike, is_call, None)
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
        if (scale.val() - 1.).abs() <= f64::EPSILON.sqrt()
            && fixing_time >= 0.
            && payment_time >= fixing_time
        {
            let law = CirExerciseLaw::new(self, fixing_time);
            if !matches!(law, CirExerciseLaw::ChiSquare { .. }) {
                let pt = self.discount_factor(fixing_time);
                let ps = self.discount_factor(payment_time);
                let f = self.option_flow(None, fixing_time, payment_time, pt, ps, T::one());
                if let Some(delta) = f.change {
                    let width = if let CirExerciseLaw::SmallNoise(sd) = law {
                        sd * f.b
                    } else {
                        T::zero()
                    };
                    let gap = delta + (strike_rate * accrual) * ps;
                    return notional
                        * ql_vol::black76_with_difference(
                            ps * scale,
                            pt,
                            gap,
                            width,
                            T::one(),
                            !is_caplet,
                        );
                }
            }
        }
        let bond_strike = T::one() / scale;
        notional * scale * self.zcb_call_put(fixing_time, payment_time, bond_strike, !is_caplet)
    }

    /// Jamshidian (1989) exact decomposition for an option on a coupon-bearing bond
    /// with nonnegative cashflows strictly after `expiry`.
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
    /// Dates must increase strictly after exercise. Missing accruals default to one year.
    pub fn swaption_jamshidian(
        &self,
        expiry: f64,
        payment_times: &[f64],
        accruals: &[f64],
        fixed_rate: T,
        payer: bool,
    ) -> Result<T, MathError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if payment_times.is_empty() {
                return Ok(T::zero());
            }
            crate::hull_white::validate_swaption_schedule(expiry, payment_times, accruals)?;
            let mut cashflows: Vec<T> = payment_times
                .iter()
                .enumerate()
                .map(|(i, _)| fixed_rate * accruals.get(i).copied().unwrap_or(1.))
                .collect();
            let last = payment_times.len() - 1;
            if cashflows[last].val() >= 0.
                && cashflows[last].val() <= f64::EPSILON.sqrt()
                && matches!(
                    CirExerciseLaw::new(self, expiry),
                    CirExerciseLaw::Deterministic
                )
            {
                // Add principal separately from a sub-ulp coupon.
                let mut times = payment_times.to_vec();
                times.push(times[last]);
                cashflows.push(T::one());
                return price_cir_bond_option(self, expiry, &times, &cashflows, T::one(), !payer);
            }
            cashflows[last] += T::one();
            price_cir_bond_option(self, expiry, payment_times, &cashflows, T::one(), !payer)
        })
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
    cir_coupon_option(
        params,
        None,
        expiry,
        cashflow_times,
        cashflow_amounts,
        strike,
        is_call,
    )
}

fn cir_coupon_option<T: Real>(
    params: &CirShortRateParams<T>,
    curve: Option<&dyn YieldTermStructure<T>>,
    expiry: f64,
    cashflow_times: &[f64],
    cashflow_amounts: &[T],
    strike: T,
    is_call: bool,
) -> Result<T, MathError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if cashflow_times.len() != cashflow_amounts.len() {
            return Err(MathError::NotBracketed);
        }
        if !expiry.is_finite()
            || ![params.r0, params.kappa, params.theta, params.sigma, strike]
                .iter()
                .all(Real::all_lanes_finite)
            || cashflow_times.iter().any(|t| !t.is_finite())
            || cashflow_amounts.iter().any(|c| !c.all_lanes_finite())
        {
            return Err(MathError::NonFiniteEvaluation);
        }
        if expiry < 0.0 || strike.val() <= 0.0 {
            return Err(MathError::NotBracketed);
        }
        let discount = |t| {
            let p = curve.map_or_else(|| params.discount_factor(t), |c| c.discount_factor(t));
            if !p.all_lanes_finite() || (curve.is_some() && p.val() <= 0.) {
                return Err(MathError::NonFiniteEvaluation);
            }
            Ok(p)
        };
        let p_exp = discount(expiry)?;
        let mut active = Vec::with_capacity(cashflow_times.len());
        for (&ti, &amount) in cashflow_times.iter().zip(cashflow_amounts.iter()) {
            if ti > expiry && amount.val() < 0. {
                return Err(MathError::NotBracketed);
            }
            if ti > expiry && !crate::cos::passive_zero(amount) {
                let flow = params.option_flow(curve, expiry, ti, p_exp, discount(ti)?, amount);
                if !flow.log_a.all_lanes_finite()
                    || !flow.b.all_lanes_finite()
                    || flow.change.is_some_and(|delta| !delta.all_lanes_finite())
                {
                    return Err(MathError::NonFiniteEvaluation);
                }
                active.push(flow);
            }
        }
        jamshidian_cir_bond_option(params, &active, p_exp, expiry, strike, is_call)
    })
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
        self.shift_from_terms(fwd, self.base_cir().bond_terms(t))
    }

    fn shift_from_terms(&self, fwd: T, q: CirBondTerms<T>) -> T {
        fwd - ((self.kappa * q.b) * self.theta + self.x0 * q.b_prime)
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
        if big_t <= t {
            return (T::one(), T::zero());
        }
        let (log_a, b) = self.log_price_and_b(curve, t, big_t, T::zero());
        (log_a.exp(), b)
    }

    fn log_price_and_b(
        &self,
        curve: &impl YieldTermStructure<T>,
        t: f64,
        big_t: f64,
        r: T,
    ) -> (T, T) {
        let base = self.base_cir();
        let start = base.bond_terms(t);
        let b = base.b_factor(t, big_t);
        let growth = ql_curves::log_discount_ratio(
            curve,
            t,
            curve.discount_factor(t),
            big_t,
            curve.discount_factor(big_t),
        );
        let adjustment = base.forward_state(b, start.b, start.b_prime)
            - ((self.kappa * start.b) * self.theta + self.x0 * start.b_prime);
        let forward = curve.instantaneous_forward(t);
        (b * ((forward - r) + adjustment) - growth, b)
    }

    /// Zero-coupon bond price `P(t, T; r_t) = A^{ECIR}(t, T) e^{-B(t, T) r_t}`.
    pub fn zcb_price(&self, curve: &impl YieldTermStructure<T>, t: f64, big_t: f64, r_t: T) -> T {
        if big_t <= t {
            return T::one();
        }
        self.log_price_and_b(curve, t, big_t, r_t).0.exp()
    }

    /// Model-implied initial discount factor `P(0, T)` (reproduces `curve.discount_factor(T)`).
    pub fn discount_factor(&self, curve: &impl YieldTermStructure<T>, big_t: f64) -> T {
        if big_t <= 0. {
            T::one()
        } else {
            curve.discount_factor(big_t)
        }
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
        let base = self.base_cir();
        let flow = base.option_flow(Some(curve), expiry, maturity, p_t, p_s, T::one());
        CirExerciseLaw::new(&base, expiry).price(flow, p_t, strike, is_call, None)
    }

    /// Jamshidian (1989) decomposition for nonnegative cashflows strictly after expiry.
    pub fn coupon_bond_option(
        &self,
        curve: &impl YieldTermStructure<T>,
        expiry: f64,
        cashflow_times: &[f64],
        cashflow_amounts: &[T],
        strike: T,
        is_call: bool,
    ) -> Result<T, MathError> {
        cir_coupon_option(
            &self.base_cir(),
            Some(curve),
            expiry,
            cashflow_times,
            cashflow_amounts,
            strike,
            is_call,
        )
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
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GhwBranch<T: Real = f64> {
    /// Central state index on the successor level. Subtract `j_min[i + 1]` for the array offset.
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
        self.rollback(step, next_values, false)
    }

    // Roll back V−1 directly for bond options near par.
    fn rollback(&self, step: usize, next_values: &[T], relative: bool) -> Vec<T> {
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
            let log_df = -self.short_rate(step, node_idx) * dt;
            let value = log_df.exp() * cont;
            curr.push(if relative {
                value + log_df.exp_m1()
            } else {
                value
            });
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

    fn rollback_bond_option(
        &self,
        expiry_step: usize,
        bond_vals: Vec<T>,
        strike: T,
        is_call: bool,
    ) -> T {
        let payoff: Vec<T> = bond_vals
            .into_iter()
            .map(|p| option_payoff(p, strike, is_call))
            .collect();
        self.rollback_to_zero(expiry_step, &payoff)
    }

    /// European Call or Put at `expiry_step` on a zero-coupon bond maturing at `maturity_step`.
    pub fn zcb_option(
        &self,
        expiry_step: usize,
        maturity_step: usize,
        strike: T,
        is_call: bool,
    ) -> T {
        if (strike.val() - 1.).abs() <= f64::EPSILON.sqrt() {
            assert!(expiry_step <= maturity_step && maturity_step <= self.num_steps());
            let mut relative = vec![T::zero(); self.level_size(maturity_step)];
            for step in (expiry_step..maturity_step).rev() {
                relative = self.rollback(step, &relative, true);
            }
            return self.rollback_bond_option(expiry_step, relative, strike - T::one(), is_call);
        }
        let bond_slice = self.discount_bond_slice(expiry_step, maturity_step);
        self.rollback_bond_option(expiry_step, bond_slice, strike, is_call)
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
            return self.state_price_discount(expiry_step)
                * option_payoff(T::zero(), strike, is_call);
        }
        let add_at = |step: usize, vals: &mut [T]| {
            for &(s, amt) in cashflows {
                if s == step {
                    for v in vals.iter_mut() {
                        *v += amt;
                    }
                }
            }
        };
        let mut bond_vals = vec![T::zero(); self.level_size(max_step)];
        add_at(max_step, &mut bond_vals);
        for step in (expiry_step..max_step).rev() {
            bond_vals = self.rollback_step(step, &bond_vals);
            if step > expiry_step {
                add_at(step, &mut bond_vals);
            }
        }
        self.rollback_bond_option(expiry_step, bond_vals, strike, is_call)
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

    // On each slab evaluate the decay from its near endpoint. B accumulates
    // backwards from maturity, while V accumulates forwards from the start.
    fn exposure(&self, t: f64, end: f64, power: f64, scale: Option<f64>) -> T {
        if end <= t {
            return T::zero();
        }
        if self.speed.values.len() == 1 && (scale.is_none() || self.vol.values.len() == 1) {
            let dt = end - t;
            let x = self.speed.values[0] * dt;
            let integral = decay_integral_ratio(x * power) * dt;
            let Some(scale) = scale else {
                return integral;
            };
            let sd = (self.vol.values[0] / scale) * integral.sqrt();
            return sd * sd;
        }
        let mut knots = vec![t, end];
        for &u in self.speed.times.iter().chain(&self.vol.times) {
            if u > t && u < end {
                knots.push(u);
            }
        }
        knots.sort_by(f64::total_cmp);
        knots.dedup();
        if power == 1. {
            knots.reverse();
        }
        let rule = gauss_legendre(48);
        let mut sum = T::zero();
        for pair in knots.windows(2) {
            let (near, far) = (pair[1], pair[0]);
            let dt = (far - near).abs();
            let (a, b) = (self.speed_at(near), self.speed_at(far));
            let (v, w) = if let Some(scale) = scale {
                (self.vol_at(near) / scale, self.vol_at(far) / scale)
            } else {
                (T::one(), T::one())
            };
            // Solve dt * power * u * (a + (b-a)*u/2) = 48 for the
            // integration limit before a fast transient is missed.
            let (x, y) = (a.val(), b.val());
            let cutoff = (48. / power) / dt;
            let width = if x >= 0. && y >= 0. && x.midpoint(y) > cutoff {
                let max = x.max(y);
                let (x, y, c) = (x / max, y / max, cutoff / max);
                2. * c / (x + (x * x + 2. * c * (y - x)).max(0.).sqrt())
            } else {
                1.
            };
            let mut local = T::zero();
            for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
                let u = width * ((1. + node) * 0.5);
                let speed = a * (1. - 0.5 * u) + b * (0.5 * u);
                let sigma = v * (1. - u) + w * u;
                local += sigma * sigma * (-speed * (dt * u) * power).exp() * (0.5 * weight);
            }
            sum = local * (dt * width) + sum * (-(a * 0.5 + b * 0.5) * dt * power).exp();
        }
        sum
    }

    /// Gurrieri–Nakabayashi–Wong (2009) analytical `B(t,T) = \int_t^T \exp(-\int_t^u a(s) ds) du`.
    pub fn analytic_hw_b(&self, t: f64, big_t: f64) -> T {
        self.exposure(t, big_t, 1., None)
    }

    /// Analytical short-rate variance `V(t,T) = \int_t^T \sigma(u)^2 \exp(-2 \int_u^T a(s) ds) du`.
    pub fn analytic_hw_v(&self, t: f64, big_t: f64) -> T {
        self.exposure(t, big_t, 2., Some(1.))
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
        let gap = if (pm.val() - pe.val()).abs() <= f64::EPSILON.sqrt() * pe.val() {
            pe * (ql_curves::discount_growth(curve, maturity, pm, expiry, pe) + (T::one() - strike))
        } else {
            (-strike).mul_add(pe, pm)
        };
        let sigma_p = if expiry <= 0. || maturity <= expiry {
            T::zero()
        } else {
            let scale = self
                .vol
                .values
                .iter()
                .map(|x| x.val().abs())
                .fold(0., f64::max);
            let sd = if self.vol.values.len() == 1 {
                // Factor out the volatility before squaring it. This keeps
                // the one-sided ATM derivative at zero and very small widths.
                let sigma = self.vol.values[0];
                let width = self.exposure(0., expiry, 2., None).sqrt();
                if sigma.val() < 0. {
                    -sigma * width
                } else {
                    sigma * width
                }
            } else if scale > 0. {
                self.exposure(0., expiry, 2., Some(scale)).sqrt() * scale
            } else {
                T::zero()
            };
            self.analytic_hw_b(expiry, maturity) * sd
        };
        ql_vol::black76_with_difference(pm, pe * strike, gap, sigma_p, T::one(), is_call)
    }

    /// Build a calibrated trinomial short-rate tree on a uniform grid `[0, horizon]`
    /// with `n_steps` intervals.
    pub fn build_uniform_tree(
        &self,
        curve: &impl YieldTermStructure<T>,
        horizon: f64,
        n_steps: usize,
    ) -> Result<GhwTrinomialTree<T>, MathError> {
        if !horizon.is_finite() {
            return Err(MathError::NonFiniteEvaluation);
        }
        if horizon <= 0. || n_steps == 0 || n_steps > i32::MAX as usize / 2 {
            return Err(MathError::NotBracketed);
        }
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
        ql_ad::TapeScope::rollback_on_err(|| self.calibrate(curve, time_grid))
    }

    fn calibrate(
        &self,
        curve: &impl YieldTermStructure<T>,
        time_grid: &[f64],
    ) -> Result<GhwTrinomialTree<T>, MathError> {
        if self
            .speed
            .times
            .iter()
            .chain(&self.vol.times)
            .chain(time_grid)
            .any(|x| !x.is_finite())
            || self
                .speed
                .values
                .iter()
                .chain(&self.vol.values)
                .any(|x| !x.all_lanes_finite())
        {
            return Err(MathError::NonFiniteEvaluation);
        }
        if time_grid.len() < 2
            || time_grid.len() - 1 > i32::MAX as usize / 2
            || time_grid[0] != 0.
            || time_grid.windows(2).any(|t| t[1] <= t[0])
            || self.vol.values.iter().any(|v| v.val() < 0.)
        {
            return Err(MathError::NotBracketed);
        }
        let n_steps = time_grid.len() - 1;
        let mut dx = Vec::with_capacity(n_steps + 1);
        dx.push(T::zero());
        let mut j_min = Vec::with_capacity(n_steps + 1);
        let mut j_max = Vec::with_capacity(n_steps + 1);
        j_min.push(0);
        j_max.push(0);

        // Constant volatility scales every grid identically. It cancels
        // from the branch weights, including in the zero-noise limit.
        let common = (self.vol.values.len() == 1).then_some(self.vol.values[0]);
        let mut last_spacing = T::zero();
        let mut branchings: Vec<Vec<GhwBranch<T>>> = Vec::with_capacity(n_steps);
        for i in 0..n_steps {
            let t = time_grid[i];
            let dt = time_grid[i + 1] - t;
            // Match QuantLib's left-endpoint OU step. A shorter or
            // deterministic step may need the decayed previous grid to
            // represent its conditional mean with nonnegative weights.
            let adt = self.speed_at(t) * dt;
            let vol = if common.is_some() {
                T::one()
            } else {
                self.vol_at(t)
            };
            let sd = vol * (decay_integral_ratio(adt * 2.) * dt).sqrt();
            let natural = sd * 3f64.sqrt();
            let aligned = last_spacing * (-adt).exp();
            if !natural.all_lanes_finite() || !aligned.all_lanes_finite() {
                return Err(MathError::NonFiniteEvaluation);
            }
            let (spacing, ratio, var) = if aligned.val() > natural.val() {
                let r = sd / aligned;
                (aligned, T::one(), r * r)
            } else if natural.val() > 0. {
                (natural, aligned / natural, T::from_f64(1. / 3.))
            } else {
                (T::zero(), T::zero(), T::zero())
            };
            last_spacing = spacing;
            dx.push(common.map_or(spacing, |sigma| sigma * spacing));
            let lo_j = j_min[i];
            let hi_j = j_max[i];
            let mut step_branches = Vec::with_capacity((hi_j - lo_j + 1) as usize);
            let mut next_min = i32::MAX;
            let mut next_max = i32::MIN;

            for j in lo_j..=hi_j {
                let mean = ratio * (j as f64);
                let k_center = (mean.val() + 0.5).floor() as i32;
                let e = mean - (k_center as f64);
                let second = var + e * e;
                let p_down = (second - e) * 0.5;
                let p_mid = T::one() - second;
                let p_up = (second + e) * 0.5;
                if ![p_down, p_mid, p_up].iter().all(Real::all_lanes_finite) {
                    return Err(MathError::NonFiniteEvaluation);
                }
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

        // Store Q/P(0,t) during induction, so the next step stays well
        // conditioned even for very small and very large market discounts.
        let mut q_curr = vec![T::one()];
        let mut prev_df = T::one();
        for i in 0..n_steps {
            let (start, end) = (time_grid[i], time_grid[i + 1]);
            let dt = end - start;
            let target_df = curve.discount_factor(end);
            if !target_df.all_lanes_finite() || target_df.val() <= 0. {
                return Err(MathError::NonFiniteEvaluation);
            }
            let growth = ql_curves::log_discount_ratio(curve, start, prev_df, end, target_df);
            prev_df = target_df;
            let lo_j = j_min[i];
            let n_curr = q_curr.len();
            let total = q_curr.iter().fold(T::zero(), |a, &q| a + q);
            if !total.all_lanes_finite() || total.val() <= 0. || !growth.all_lanes_finite() {
                return Err(MathError::NonFiniteEvaluation);
            }
            let x = |idx: usize| dx[i] * ((lo_j + idx as i32) as f64);
            let g_i = match self.mapping {
                GhwShortRateMapping::Arithmetic => {
                    let residual = q_curr
                        .iter()
                        .enumerate()
                        .fold(T::zero(), |sum, (j, &q)| sum + q * (-x(j) * dt).exp_m1());
                    (growth + (residual / total).ln_1p()) / dt
                }
                GhwShortRateMapping::LogRate => {
                    if growth.val() <= 0. {
                        return Err(MathError::NotBracketed);
                    }
                    if n_curr == 1 {
                        growth.ln() - dt.ln()
                    } else {
                        // All node discounts straddle the market discount
                        // when g spans log(forward) plus or minus max |x|.
                        let center = growth.val().ln() - dt.ln();
                        let radius = x(0).val().abs().max(x(n_curr - 1).val().abs()) + 1.;
                        let offset = (growth.val() - 500.).max(0.);
                        let psi = |g: T| {
                            let mut s = T::zero();
                            for (j, &q) in q_curr.iter().enumerate() {
                                let arg = growth - (g + x(j)).exp() * dt;
                                let diff = if offset == 0. {
                                    arg.exp_m1()
                                } else {
                                    (arg - offset).exp() - (-offset).exp()
                                };
                                s += q / total * diff;
                            }
                            s
                        };
                        let derivatives = |g: f64| {
                            let mut d1 = T::zero();
                            let mut d2 = 0.;
                            for (j, &q) in q_curr.iter().enumerate() {
                                let rdt = (x(j) + g).exp() * dt;
                                let w = q / total * (growth - rdt - offset).exp() * rdt;
                                d1 -= w;
                                d2 += w.val() * (rdt.val() - 1.);
                            }
                            (d1, d2)
                        };
                        brent_solve_ad_analytic(
                            psi,
                            derivatives,
                            center - radius,
                            center + radius,
                            1e-14,
                            200,
                        )?
                    }
                }
            };
            if !g_i.all_lanes_finite() {
                return Err(MathError::NonFiniteEvaluation);
            }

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
                if !r_node.all_lanes_finite()
                    || (self.mapping == GhwShortRateMapping::LogRate && r_node.val() <= 0.)
                {
                    return Err(MathError::NonFiniteEvaluation);
                }
                let q_disc = q_curr[idx] * (growth - r_node * dt).exp();
                let br = &branchings[i][idx];
                let c_idx = (br.k_center - j_min_next) as usize;
                q_next[c_idx - 1] += q_disc * br.p_down;
                q_next[c_idx] += q_disc * br.p_mid;
                q_next[c_idx + 1] += q_disc * br.p_up;
            }
            let norm = q_next.iter().fold(T::zero(), |sum, &q| sum + q);
            if !norm.all_lanes_finite() || norm.val() <= 0. || q_next.iter().any(|q| q.val() < 0.) {
                return Err(MathError::NonFiniteEvaluation);
            }
            let mut prices = Vec::with_capacity(n_next);
            let mut cumulative = T::zero();
            let mut previous = T::zero();
            for w in &mut q_next {
                *w /= norm;
                let price = if target_df.val().is_subnormal() {
                    // Individual prices may round to zero even though their
                    // total is representable. Round cumulative masses instead.
                    cumulative += *w;
                    let level = cumulative * target_df;
                    let diff = level - previous;
                    previous = level;
                    diff
                } else {
                    *w * target_df
                };
                if !price.all_lanes_finite() {
                    return Err(MathError::NonFiniteEvaluation);
                }
                prices.push(price);
            }
            state_prices.push(prices);
            q_curr = q_next;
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
