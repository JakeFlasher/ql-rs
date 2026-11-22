use ql_ad::Real;
use ql_mc::PhiloxRng;
use std::sync::LazyLock;
use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CatBondError {
    #[error("invalid catastrophe-bond input: {0}")]
    InvalidInput(String),
}
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum NotionalRisk<T: Real> {
    Digital { threshold: T },
    Proportional { attachment: T, exhaustion: T },
}
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum CatPerilSpec<T: Real> {
    PoissonExponential {
        lambda: T,
        mean_severity: T,
    },
    PoissonPareto {
        lambda: T,
        scale_xm: T,
        shape_alpha: T,
    },
}
#[derive(Clone, Debug, PartialEq)]
pub struct CatBondSpec<T: Real = f64> {
    pub face_amount: T,
    pub coupon_rate: T,
    pub payment_times: Vec<f64>,
    pub accrual_fractions: Vec<f64>,
    pub discount_rate: T,
    pub risk: NotionalRisk<T>,
    pub peril: CatPerilSpec<T>,
}
/// Type alias for [`CatBondSpec`].
pub type CatBond<T = f64> = CatBondSpec<T>;

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CatBondValuation<T: Real> {
    pub price: T,
    pub attachment_prob: T,
    pub exhaustion_prob: T,
    pub expected_loss: T,
}
impl<T: Real> CatBondValuation<T> {
    fn ensure_finite(self, label: &str) -> Result<Self, CatBondError> {
        if [
            self.price,
            self.attachment_prob,
            self.exhaustion_prob,
            self.expected_loss,
        ]
        .iter()
        .any(|x| !x.all_lanes_finite())
        {
            return Err(CatBondError::InvalidInput(format!(
                "catastrophe-bond {label} valuation is non-finite"
            )));
        }
        Ok(self)
    }
}
// The logarithms are only used for arguments above 500, where the direct
// Poisson recurrence would otherwise underflow before the relevant tail terms
// are reached.  Keeping the table in a `LazyLock` avoids rebuilding it for
// every payment date while retaining a compact, immutable `[f64; 258]`.
static LOG_FACTORIAL: LazyLock<[f64; 258]> = LazyLock::new(|| {
    let mut table = [0.0; 258];
    let mut n = 1;
    while n < table.len() {
        table[n] = table[n - 1] + (n as f64).ln();
        n += 1;
    }
    table
});

#[inline]
fn poisson_term<T: Real>(x: T, log_x: Option<T>, n: usize) -> T {
    match log_x {
        Some(log_x) => (log_x * T::from_f64(n as f64) - x - T::from_f64(LOG_FACTORIAL[n])).exp(),
        None if n == 0 => (-x).exp(),
        None => unreachable!("direct Poisson terms are advanced by recurrence"),
    }
}
impl<T: Real> CatBondSpec<T> {
    /// Validate all contractual and peril-domain inputs.  Infallible
    /// convenience constructors assert this contract; callers needing a
    /// recoverable error should use `try_new`.
    pub fn validate(&self) -> Result<(), CatBondError> {
        if !self.face_amount.val().is_finite() || self.face_amount.val() <= 0.0 {
            return Err(CatBondError::InvalidInput(
                "face amount must be finite and positive".into(),
            ));
        }
        if !self.coupon_rate.val().is_finite() || self.coupon_rate.val() < 0.0 {
            return Err(CatBondError::InvalidInput(
                "coupon rate must be finite and non-negative".into(),
            ));
        }
        if !self.discount_rate.val().is_finite() {
            return Err(CatBondError::InvalidInput(
                "discount rate must be finite".into(),
            ));
        }
        if self.payment_times.is_empty()
            || self
                .payment_times
                .iter()
                .any(|&t| !t.is_finite() || t <= 0.0)
            || self.payment_times.windows(2).any(|w| w[1] <= w[0])
        {
            return Err(CatBondError::InvalidInput(
                "payment times must be finite, positive and strictly increasing".into(),
            ));
        }
        if self.accrual_fractions.len() > self.payment_times.len() {
            return Err(CatBondError::InvalidInput(
                "accrual fractions must be empty or no longer than payment times".into(),
            ));
        }
        if self
            .accrual_fractions
            .iter()
            .any(|&a| !a.is_finite() || a <= 0.0)
        {
            return Err(CatBondError::InvalidInput(
                "accrual fractions must be finite and positive".into(),
            ));
        }
        match self.risk {
            NotionalRisk::Digital { threshold }
                if !threshold.val().is_finite() || threshold.val() < 0.0 =>
            {
                return Err(CatBondError::InvalidInput(
                    "digital threshold must be finite and non-negative".into(),
                ));
            }
            NotionalRisk::Proportional {
                attachment,
                exhaustion,
            } if !attachment.val().is_finite()
                || !exhaustion.val().is_finite()
                || attachment.val() < 0.0
                || exhaustion.val() < attachment.val() =>
            {
                return Err(CatBondError::InvalidInput(
                    "proportional attachment/exhaustion must satisfy 0 <= attachment <= exhaustion"
                        .into(),
                ));
            }
            _ => {}
        }
        match self.peril {
            CatPerilSpec::PoissonExponential {
                lambda,
                mean_severity,
            } if !lambda.val().is_finite()
                || lambda.val() < 0.0
                || !mean_severity.val().is_finite()
                || mean_severity.val() <= 0.0 =>
            {
                return Err(CatBondError::InvalidInput(
                    "exponential peril parameters must be finite with lambda >= 0 and mean > 0"
                        .into(),
                ));
            }
            CatPerilSpec::PoissonPareto {
                lambda,
                scale_xm,
                shape_alpha,
            } if !lambda.val().is_finite()
                || lambda.val() < 0.0
                || !scale_xm.val().is_finite()
                || scale_xm.val() <= 0.0
                || !shape_alpha.val().is_finite()
                || shape_alpha.val() <= 0.0 =>
            {
                return Err(CatBondError::InvalidInput(
                    "Pareto peril parameters must be finite with lambda >= 0 and scale/shape > 0"
                        .into(),
                ));
            }
            _ => {}
        }
        Ok(())
    }

    pub fn try_new(
        face_amount: T,
        coupon_rate: T,
        payment_times: Vec<f64>,
        accrual_fractions: Vec<f64>,
        discount_rate: T,
        risk: NotionalRisk<T>,
        peril: CatPerilSpec<T>,
    ) -> Result<Self, CatBondError> {
        let spec = Self {
            face_amount,
            coupon_rate,
            payment_times,
            accrual_fractions,
            discount_rate,
            risk,
            peril,
        };
        spec.validate()?;
        Ok(spec)
    }

    fn survival_exponential(&self, t: f64, lambda: T, mean_severity: T) -> (T, T, T) {
        let mu = T::one() / mean_severity.max_val(T::from_f64(1e-12));
        let (at, ex) = match self.risk {
            NotionalRisk::Digital { threshold } => (threshold, threshold),
            NotionalRisk::Proportional {
                attachment,
                exhaustion,
            } => (attachment, exhaustion),
        };
        let gap = ex - at;
        // A proportional layer converges to a digital trigger as its width
        // vanishes.  Use the limit explicitly to avoid the catastrophic
        // cancellation in the finite-width expected-loss expression.
        let scale = at.val().abs().max(ex.val().abs()).max(1.0);
        let digital_limit =
            !matches!(self.risk, NotionalRisk::Digital { .. }) && gap.val() <= 1e-8 * scale;
        let is_digital = matches!(self.risk, NotionalRisk::Digital { .. }) || digital_limit;
        let lt = lambda * T::from_f64(t);
        let y_at = (mu * at).max_val(T::zero());
        let y_ex = (mu * ex).max_val(T::zero());
        let lt_log = (lt.val() > 500.0).then(|| lt.ln());
        let at_log = (y_at.val() > 500.0).then(|| y_at.ln());
        let ex_log = (!is_digital && y_ex.val() > 500.0).then(|| y_ex.ln());

        // `tail_*` is Erlang tail for the current n.  The term registers are
        // Poisson probabilities for n and are advanced once at the end of the
        // iteration, so every quantity is evaluated in one O(256) pass.
        let mut term_p = poisson_term(lt, lt_log, 0);
        let mut term_at = poisson_term(y_at, at_log, 0);
        let mut term_ex = if is_digital {
            T::zero()
        } else {
            poisson_term(y_ex, ex_log, 0)
        };
        let mut tail_at = T::zero();
        let mut tail_ex = T::zero();
        let mut surv = T::zero();
        let mut ap = T::zero();
        let mut ep = T::zero();
        for n in 0..=256 {
            if at_log.is_some() {
                term_at = poisson_term(y_at, at_log, n);
            }
            if !is_digital && ex_log.is_some() {
                term_ex = poisson_term(y_ex, ex_log, n);
            }
            let w = if lt_log.is_some() {
                poisson_term(lt, lt_log, n)
            } else {
                term_p
            };
            let pa = tail_at;
            let pe = if is_digital { pa } else { tail_ex };
            let term_ex_current = if is_digital { term_at } else { term_ex };
            ap += w * pa;
            ep += w * pe;
            let rem = match self.risk {
                NotionalRisk::Digital { .. } => T::one() - pa,
                NotionalRisk::Proportional { .. } if !digital_limit => {
                    if n == 0 {
                        T::one()
                    } else {
                        let ea = (T::from_f64(n as f64) / mu) * (pa + term_at) - at * pa;
                        let ee = (T::from_f64(n as f64) / mu) * (pe + term_ex_current) - ex * pe;
                        T::one() - (ea - ee) / gap
                    }
                }
                NotionalRisk::Proportional { .. } => T::one() - pa,
            };
            surv += w * rem;
            if n != 256 {
                tail_at += term_at;
                if !is_digital {
                    tail_ex += term_ex;
                }
                if lt_log.is_none() {
                    term_p *= lt / T::from_f64((n + 1) as f64);
                }
                if at_log.is_none() {
                    term_at *= y_at / T::from_f64((n + 1) as f64);
                }
                if !is_digital && ex_log.is_none() {
                    term_ex *= y_ex / T::from_f64((n + 1) as f64);
                }
            }
        }
        (surv, ap, ep)
    }
    pub fn new(
        face_amount: T,
        coupon_rate: T,
        payment_times: Vec<f64>,
        accrual_fractions: Vec<f64>,
        discount_rate: T,
        risk: NotionalRisk<T>,
        peril: CatPerilSpec<T>,
    ) -> Self {
        let spec = Self {
            face_amount,
            coupon_rate,
            payment_times,
            accrual_fractions,
            discount_rate,
            risk,
            peril,
        };
        spec.validate().expect("invalid catastrophe-bond input");
        spec
    }
    pub fn loss_free_price(&self) -> T {
        self.payment_times
            .iter()
            .enumerate()
            .map(|(i, &t)| {
                let a = T::from_f64(*self.accrual_fractions.get(i).unwrap_or(&1.0));
                let red = if i + 1 == self.payment_times.len() {
                    T::one()
                } else {
                    T::zero()
                };
                self.face_amount * (self.coupon_rate * a + red) * (-self.discount_rate * t).exp()
            })
            .fold(T::zero(), |a, b| a + b)
    }
    pub fn price_analytical(&self) -> CatBondValuation<T> {
        self.try_price_analytical()
            .expect("invalid catastrophe-bond input")
    }
    pub fn try_price_analytical(&self) -> Result<CatBondValuation<T>, CatBondError> {
        self.validate()?;
        if matches!(self.peril, CatPerilSpec::PoissonPareto { .. }) {
            return self.try_price_mc(4096, 0x9e3779b97f4a7c15);
        }
        let (lambda, ms) = match self.peril {
            CatPerilSpec::PoissonExponential {
                lambda,
                mean_severity,
            } => (lambda.max_val(T::zero()), mean_severity),
            _ => unreachable!(),
        };
        let mut price = T::zero();
        let mut loss = T::zero();
        let mut attach = T::zero();
        let mut exhaust = T::zero();
        let mut prev_surv = T::one();
        for (i, &t) in self.payment_times.iter().enumerate() {
            let a = T::from_f64(*self.accrual_fractions.get(i).unwrap_or(&1.0));
            let (surv, ap, ep) = self.survival_exponential(t, lambda, ms);
            let df = (-self.discount_rate * t).exp();
            let red = if i + 1 == self.payment_times.len() {
                surv
            } else {
                T::zero()
            };
            price += self.face_amount * (self.coupon_rate * a * surv + red) * df;
            loss += self.face_amount * (prev_surv - surv) * df;
            prev_surv = surv;
            if i + 1 == self.payment_times.len() {
                attach = ap;
                exhaust = ep;
            }
        }
        CatBondValuation {
            price,
            attachment_prob: attach,
            exhaustion_prob: exhaust,
            expected_loss: loss,
        }
        .ensure_finite("analytical")
    }
    pub fn price_mc(&self, n_paths: usize, seed: u64) -> CatBondValuation<T> {
        self.try_price_mc(n_paths, seed)
            .expect("invalid catastrophe-bond input")
    }
    pub fn try_price_mc(
        &self,
        n_paths: usize,
        seed: u64,
    ) -> Result<CatBondValuation<T>, CatBondError> {
        self.validate()?;
        let np = n_paths.max(1);
        let dfs: Vec<T> = self
            .payment_times
            .iter()
            .map(|&t| (-self.discount_rate * T::from_f64(t)).exp())
            .collect();
        let accrs: Vec<T> = self
            .payment_times
            .iter()
            .enumerate()
            .map(|(i, _)| T::from_f64(*self.accrual_fractions.get(i).unwrap_or(&1.0)))
            .collect();
        let mut p = T::zero();
        let mut l = T::zero();
        let mut a_prob = T::zero();
        let mut e_prob = T::zero();
        self.for_each_mc_survival(np, seed, |i, surv, prev_surv, at, ex| {
            let df = dfs[i];
            let accr = accrs[i];
            let red = if i + 1 == self.payment_times.len() {
                surv
            } else {
                T::zero()
            };
            p += self.face_amount * (self.coupon_rate * accr * surv + red) * df;
            l += self.face_amount * (prev_surv - surv) * df;
            if i + 1 == self.payment_times.len() {
                a_prob += T::from_f64(at as u8 as f64);
                e_prob += T::from_f64(ex as u8 as f64);
            }
        });
        let den = T::from_f64(np as f64);
        CatBondValuation {
            price: p / den,
            attachment_prob: a_prob / den,
            exhaustion_prob: e_prob / den,
            expected_loss: l / den,
        }
        .ensure_finite("Monte Carlo")
    }
    fn for_each_mc_survival(
        &self,
        n_paths: usize,
        seed: u64,
        mut visit: impl FnMut(usize, T, T, bool, bool),
    ) {
        let rng = PhiloxRng::new(seed);
        let (lambda, sev_kind, mean_severity, scale_xm, shape_alpha) = match self.peril {
            CatPerilSpec::PoissonExponential {
                lambda,
                mean_severity,
            } => (lambda, 0u8, mean_severity, T::zero(), T::one()),
            CatPerilSpec::PoissonPareto {
                lambda,
                scale_xm,
                shape_alpha,
            } => (lambda, 1u8, T::zero(), scale_xm, shape_alpha),
        };
        let inv_minus_alpha = -T::one() / shape_alpha.max_val(T::from_f64(1e-12));
        for path in 0..n_paths {
            let mut sev = T::zero();
            let mut prev_surv = T::one();
            let mut step = 0u32;
            for (i, &t) in self.payment_times.iter().enumerate() {
                let prev_t = if i == 0 {
                    0.0
                } else {
                    self.payment_times[i - 1]
                };
                let mut te = T::from_f64(prev_t);
                loop {
                    if lambda.val() <= 0.0 {
                        break;
                    }
                    let u = rng.uniform4(path as u64, step)[0].clamp(1e-15, 1. - 1e-15);
                    step += 1;
                    te += T::from_f64(-u.ln()) / lambda;
                    if te.val() > t {
                        break;
                    }
                    let u2 = rng.uniform4(path as u64, step)[1].clamp(1e-15, 1. - 1e-15);
                    step += 1;
                    sev += if sev_kind == 0 {
                        mean_severity * T::from_f64(-u2.ln())
                    } else {
                        scale_xm * T::from_f64(u2).pow(inv_minus_alpha)
                    };
                }
                let (surv, at, ex) = match self.risk {
                    NotionalRisk::Digital { threshold } => {
                        let hit = sev.val() > threshold.val();
                        (if hit { T::zero() } else { T::one() }, hit, hit)
                    }
                    NotionalRisk::Proportional {
                        attachment,
                        exhaustion,
                    } => {
                        let aa = attachment;
                        let ee = exhaustion;
                        let gap = ee - aa;
                        let digital_limit =
                            gap.val() <= 1e-8 * aa.val().abs().max(ee.val().abs()).max(1.0);
                        (
                            if digital_limit {
                                if sev.val() > aa.val() {
                                    T::zero()
                                } else {
                                    T::one()
                                }
                            } else {
                                (T::one() - (sev - aa).max_val(T::zero()) / gap)
                                    .max_val(T::zero())
                                    .min_val(T::one())
                            },
                            sev.val() > aa.val(),
                            sev.val() > ee.val(),
                        )
                    }
                };
                visit(i, surv, prev_surv, at, ex);
                prev_surv = surv;
            }
        }
    }
    fn expected_cashflows(&self) -> Vec<T> {
        // Survival is independent of discounting for both peril models.
        let survivals = match self.peril {
            CatPerilSpec::PoissonExponential {
                lambda,
                mean_severity,
            } => self
                .payment_times
                .iter()
                .map(|&t| {
                    self.survival_exponential(t, lambda.max_val(T::zero()), mean_severity)
                        .0
                })
                .collect::<Vec<_>>(),
            CatPerilSpec::PoissonPareto { .. } => {
                let mut survivals = vec![T::zero(); self.payment_times.len()];
                self.for_each_mc_survival(4096, 0x9e3779b97f4a7c15, |i, surv, _, _, _| {
                    survivals[i] += surv;
                });
                for surv in &mut survivals {
                    *surv /= T::from_f64(4096.0);
                }
                survivals
            }
        };
        survivals
            .into_iter()
            .enumerate()
            .map(|(i, surv)| {
                let accr = T::from_f64(*self.accrual_fractions.get(i).unwrap_or(&1.0));
                let red = if i + 1 == self.payment_times.len() {
                    surv
                } else {
                    T::zero()
                };
                self.face_amount * (self.coupon_rate * accr * surv + red)
            })
            .collect()
    }
}
pub fn price_analytical<T: Real>(s: &CatBondSpec<T>) -> CatBondValuation<T> {
    s.price_analytical()
}
pub fn try_price_analytical<T: Real>(
    s: &CatBondSpec<T>,
) -> Result<CatBondValuation<T>, CatBondError> {
    s.try_price_analytical()
}
pub fn price_mc<T: Real>(s: &CatBondSpec<T>, n: usize, seed: u64) -> CatBondValuation<T> {
    s.price_mc(n, seed)
}
pub fn try_price_mc<T: Real>(
    s: &CatBondSpec<T>,
    n: usize,
    seed: u64,
) -> Result<CatBondValuation<T>, CatBondError> {
    s.try_price_mc(n, seed)
}
pub fn cat_bond_z_spread<T: Real>(s: &CatBondSpec<T>, market: T) -> Result<T, String> {
    let saved = ql_ad::TapeScope::try_with_active(|tape| (tape.len(), tape.mark()));
    let cashflows = s.expected_cashflows();
    let result = ql_math::brent_solve_ad_analytic(
        |z: T| {
            cashflows
                .iter()
                .zip(&s.payment_times)
                .fold(T::zero(), |sum, (&cashflow, &t)| {
                    sum + cashflow * (-(s.discount_rate + z) * t).exp()
                })
                - market
        },
        |z| {
            let mut fx = T::zero();
            let mut fxx = 0.0;
            for (&cashflow, &t) in cashflows.iter().zip(&s.payment_times) {
                let discounted = cashflow * (-(s.discount_rate + T::from_f64(z)) * t).exp();
                fx -= discounted * t;
                fxx += discounted.val() * t * t;
            }
            (fx, fxx)
        },
        -1.0,
        1.0,
        1e-12,
        200,
    );
    if let Some((len, mark)) = saved.filter(|_| result.is_err()) {
        ql_ad::TapeScope::try_with_active(|tape| tape.truncate_to(len, mark));
    }
    result.map_err(|e| e.to_string())
}

pub fn cat_bond_z_spread_typed<T: Real>(s: &CatBondSpec<T>, market: T) -> Result<T, CatBondError> {
    cat_bond_z_spread(s, market).map_err(CatBondError::InvalidInput)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ql_ad::{Dual, Dual2, TapeScope, TapeVar};

    fn spec<T: Real>(
        [peril_a, peril_b, coupon_rate, discount_rate, _]: [T; 5],
        pareto: bool,
    ) -> CatBondSpec<T> {
        CatBondSpec {
            face_amount: T::one(),
            coupon_rate,
            payment_times: vec![2.0],
            accrual_fractions: vec![2.0],
            discount_rate,
            risk: NotionalRisk::Proportional {
                attachment: T::from_f64(0.15),
                exhaustion: T::from_f64(1.2),
            },
            peril: if pareto {
                CatPerilSpec::PoissonPareto {
                    lambda: T::from_f64(0.35),
                    scale_xm: peril_a,
                    shape_alpha: peril_b,
                }
            } else {
                CatPerilSpec::PoissonExponential {
                    lambda: peril_a,
                    mean_severity: peril_b,
                }
            },
        }
    }

    fn close(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < 1e-11, "{actual} != {expected}");
    }

    #[test]
    fn spread_dual_and_tape_hessians_match_exact_single_cashflow_identity() {
        for (pareto, values) in [
            (false, [0.3, 0.4, 0.04, 0.03, 0.85]),
            (true, [0.15, 2.7, 0.04, 0.03, 0.85]),
        ] {
            let jets = std::array::from_fn(|i| Dual2::<5>::variable(values[i], i));
            let mut undiscounted = spec(jets, pareto);
            undiscounted.discount_rate = Dual2::zero();
            // With one cashflow, z = log(C / market) / maturity - rate.
            let reference = (undiscounted.price_analytical().price / jets[4]).ln() / 2.0 - jets[3];
            let dual2 = cat_bond_z_spread(&spec(jets, pareto), jets[4]).unwrap();
            let first = std::array::from_fn(|i| Dual::<5>::variable(values[i], i));
            let dual = cat_bond_z_spread(&spec(first, pareto), first[4]).unwrap();
            let guard = TapeScope::guard_with_hessian();
            let vars = TapeScope::with_active(|t| values.map(|v| t.input(v)));
            let out = cat_bond_z_spread(&spec(vars, pareto), vars[4]).unwrap();
            let (value, gradient, hessian) =
                guard.stop().unwrap().value_grad_and_hessian(&out, &vars);
            close(value, reference.val);
            close(dual.val, reference.val);
            close(dual2.val, reference.val);
            for (i, row) in hessian.iter().enumerate() {
                close(gradient[i], reference.d1[i]);
                close(dual.d[i], reference.d1[i]);
                close(dual2.d1[i], reference.d1[i]);
                for (j, &entry) in row.iter().enumerate() {
                    close(entry, reference.d2[i][j]);
                    close(dual2.d2[i][j], reference.d2[i][j]);
                }
            }
        }
    }

    #[test]
    fn cached_cashflows_reprice_both_perils_and_risks() {
        for (pareto, values) in [
            (false, [0.3, 0.4, 0.04, 0.03, 0.85]),
            (true, [0.15, 2.7, 0.04, 0.03, 0.85]),
        ] {
            for digital in [false, true] {
                let mut s = spec(values, pareto);
                if digital {
                    s.risk = NotionalRisk::Digital { threshold: 0.5 };
                }
                s.payment_times = vec![0.5, 1.0, 2.0];
                s.accrual_fractions = vec![0.5, 0.5];
                let cashflows = s.expected_cashflows();
                for rate in [-0.02, 0.03, 0.15] {
                    s.discount_rate = rate;
                    let price = cashflows
                        .iter()
                        .zip(&s.payment_times)
                        .map(|(&c, &t)| c * (-rate * t).exp())
                        .sum::<f64>();
                    close(price, s.price_analytical().price);
                    let mut shifted = s.clone();
                    shifted.discount_rate += 0.025;
                    close(
                        cat_bond_z_spread(&s, shifted.price_analytical().price).unwrap(),
                        0.025,
                    );
                }
            }
        }
    }

    #[test]
    fn spread_errors_discard_precomputed_cashflow_hessians() {
        for pareto in [false, true] {
            let guard = TapeScope::guard_with_hessian();
            let coupon = TapeScope::with_active(|t| {
                let coupon = t.input(0.04);
                t.set_mark();
                coupon
            });
            let mut values = [0.15, 2.7, 0.04, 0.03, 0.85].map(TapeVar::from_f64);
            values[2] = coupon;
            assert!(cat_bond_z_spread(&spec(values, pareto), TapeVar::from_f64(-1.0)).is_err());
            assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), (1, 1));
            let out = coupon * coupon;
            assert_eq!(
                guard
                    .stop()
                    .unwrap()
                    .value_grad_and_hessian(&out, &[coupon])
                    .2,
                [vec![2.0]]
            );
        }
    }
}
