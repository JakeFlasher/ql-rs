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
static LOG_FACTORIAL: LazyLock<Vec<f64>> = LazyLock::new(|| {
    let mut table = vec![0.0; 2049];
    for n in 1..table.len() {
        table[n] = table[n - 1] + (n as f64).ln();
    }
    table
});

const POISSON_LOG_SWITCH: f64 = 60.0;

#[inline]
pub(crate) fn log_factorial(n: usize) -> f64 {
    if let Some(&v) = LOG_FACTORIAL.get(n) {
        v
    } else {
        let x = (n as f64) + 1.0;
        let inv_x = 1.0 / x;
        let inv_x2 = inv_x * inv_x;
        (x - 0.5) * x.ln() - x
            + 0.5 * std::f64::consts::TAU.ln()
            + inv_x * (1.0 / 12.0 - inv_x2 * (1.0 / 360.0 - inv_x2 / 1260.0))
    }
}

#[inline]
fn poisson_window(mean: f64) -> (usize, usize) {
    let m = mean.max(0.0);
    let mode = m.floor() as usize;
    let hw = (12.0 * m.max(25.0).sqrt() + 50.0).ceil() as usize;
    (mode.saturating_sub(hw), mode.saturating_add(hw))
}

#[inline]
fn poisson_term_log<T: Real>(x: T, log_x: T, n: usize) -> T {
    if n == 0 {
        (-x).exp()
    } else {
        (log_x * T::from_f64(n as f64) - x - T::from_f64(log_factorial(n))).exp()
    }
}

/// Evaluates `(Q(n_lo, y), P(N_y = n_lo))` in `<T: Real>` where `Q(n, y) = e^{-y} sum_{k=0}^{n-1} y^k / k!`,
/// without underflow, `0.ln()` AD singularities, or telescoping derivative cancellation.
fn init_erlang_state<T: Real>(n_lo: usize, y: T, log_y: Option<T>) -> (T, T) {
    let yv = y.val();
    if let Some(ly) = log_y {
        let term = poisson_term_log(y, ly, n_lo);
        if n_lo == 0 {
            return (T::zero(), term);
        }
        let mode = yv.floor() as usize;
        let (k_lo, k_hi) = poisson_window(yv);
        let tail = if n_lo <= mode {
            if n_lo <= k_lo {
                T::zero()
            } else {
                let mut sum = T::zero();
                for k in k_lo..n_lo {
                    sum += poisson_term_log(y, ly, k);
                }
                sum
            }
        } else if n_lo > k_hi {
            T::one()
        } else {
            let mut upper = T::zero();
            for k in n_lo..=k_hi {
                upper += poisson_term_log(y, ly, k);
            }
            T::one() - upper
        };
        return (tail, term);
    }

    // Small-mean path (`y <= POISSON_LOG_SWITCH`): exact multiplicative recurrence
    // avoids `ln(y)` completely (smooth down to `y = 0.0` and subnormals).
    if n_lo == 0 {
        return (T::zero(), (-y).exp());
    }
    if yv <= 0.0 {
        let tail = match n_lo {
            1 => (-y).exp(),
            2 => (T::one() + y) * (-y).exp(),
            _ => T::one(),
        };
        let term = match n_lo {
            1 => y * (-y).exp(),
            2 => y * y * T::from_f64(0.5) * (-y).exp(),
            _ => T::zero(),
        };
        return (tail, term);
    }
    let (_, k_hi) = poisson_window(yv);
    if n_lo > k_hi {
        return (T::one(), T::zero());
    }
    let mut term = (-y).exp();
    let mut tail = T::zero();
    let mode = yv.floor() as usize;
    if n_lo <= mode {
        for k in 0..n_lo {
            tail += term;
            term *= y / T::from_f64((k + 1) as f64);
        }
        (tail, term)
    } else {
        for k in 0..n_lo {
            term *= y / T::from_f64((k + 1) as f64);
        }
        let term_at_nlo = term;
        let mut upper = T::zero();
        let mut cur = term_at_nlo;
        for k in n_lo..=k_hi {
            upper += cur;
            cur *= y / T::from_f64((k + 1) as f64);
        }
        (T::one() - upper, term_at_nlo)
    }
}
impl<T: Real> CatBondSpec<T> {
    /// Validate all contractual and peril-domain inputs.  Infallible
    /// convenience constructors assert this contract; callers needing a
    /// recoverable error should use `try_new`.
    pub fn validate(&self) -> Result<(), CatBondError> {
        if !self.face_amount.all_lanes_finite() || self.face_amount.val() <= 0.0 {
            return Err(CatBondError::InvalidInput(
                "face amount must be finite and positive".into(),
            ));
        }
        if !self.coupon_rate.all_lanes_finite() || self.coupon_rate.val() < 0.0 {
            return Err(CatBondError::InvalidInput(
                "coupon rate must be finite and non-negative".into(),
            ));
        }
        if !self.discount_rate.all_lanes_finite() {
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
                if !threshold.all_lanes_finite() || threshold.val() < 0.0 =>
            {
                return Err(CatBondError::InvalidInput(
                    "digital threshold must be finite and non-negative".into(),
                ));
            }
            NotionalRisk::Proportional {
                attachment,
                exhaustion,
            } if !attachment.all_lanes_finite()
                || !exhaustion.all_lanes_finite()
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
            } if !lambda.all_lanes_finite()
                || lambda.val() < 0.0
                || !mean_severity.all_lanes_finite()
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
            } if !lambda.all_lanes_finite()
                || lambda.val() < 0.0
                || !scale_xm.all_lanes_finite()
                || scale_xm.val() <= 0.0
                || !shape_alpha.all_lanes_finite()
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
        let (n_lo, n_hi) = poisson_window(lt.val());
        let lt_log = (lt.val() > POISSON_LOG_SWITCH).then(|| lt.ln());
        let at_log = (y_at.val() > POISSON_LOG_SWITCH).then(|| y_at.ln());
        let ex_log = (!is_digital && y_ex.val() > POISSON_LOG_SWITCH).then(|| y_ex.ln());

        // Mode-centered Poisson window `[n_lo, n_hi]` retains > 1 - 1e-32 of
        // probability mass for arbitrarily large `lambda * t` while advancing
        // the Erlang tails `Q(n, y)` accurately in `<T: Real>`.
        let mut term_p = if let Some(lx) = lt_log {
            poisson_term_log(lt, lx, n_lo)
        } else {
            init_erlang_state(n_lo, lt, None).1
        };
        let (mut tail_at, mut term_at) = init_erlang_state(n_lo, y_at, at_log);
        let (mut tail_ex, mut term_ex) = if is_digital {
            (T::zero(), T::zero())
        } else {
            init_erlang_state(n_lo, y_ex, ex_log)
        };
        let mut surv = T::zero();
        let mut ap = T::zero();
        let mut ep = T::zero();
        for n in n_lo..=n_hi {
            if let Some(ly) = at_log {
                term_at = poisson_term_log(y_at, ly, n);
            }
            if !is_digital && let Some(ly) = ex_log {
                term_ex = poisson_term_log(y_ex, ly, n);
            }
            let w = if let Some(lx) = lt_log {
                poisson_term_log(lt, lx, n)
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
            if n != n_hi {
                tail_at += term_at;
                if !is_digital {
                    tail_ex += term_ex;
                }
                let inv_next = T::from_f64(1.0 / (n + 1) as f64);
                if lt_log.is_none() {
                    term_p *= lt * inv_next;
                }
                if at_log.is_none() {
                    term_at *= y_at * inv_next;
                }
                if !is_digital && ex_log.is_none() {
                    term_ex *= y_ex * inv_next;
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
        ql_ad::TapeScope::rollback_on_err(|| {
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
        })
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
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate()?;
            let (lambda, sev_ad_active) = match self.peril {
                CatPerilSpec::PoissonExponential {
                    lambda,
                    mean_severity,
                } => (lambda, mean_severity.has_nonzero_derivative_lanes()),
                CatPerilSpec::PoissonPareto {
                    lambda,
                    scale_xm,
                    shape_alpha,
                } => (
                    lambda,
                    scale_xm.has_nonzero_derivative_lanes()
                        || shape_alpha.has_nonzero_derivative_lanes(),
                ),
            };
            if lambda.has_nonzero_derivative_lanes() {
                return Err(CatBondError::InvalidInput(
                    "Monte Carlo pathwise AD is discontinuous with respect to Poisson intensity lambda"
                        .into(),
                ));
            }
            let digital_ad_blocked = match self.risk {
                NotionalRisk::Digital { threshold } => {
                    threshold.has_nonzero_derivative_lanes() || sev_ad_active
                }
                NotionalRisk::Proportional {
                    attachment,
                    exhaustion,
                } => {
                    let gap = exhaustion.val() - attachment.val();
                    let scale = attachment.val().abs().max(exhaustion.val().abs()).max(1.0);
                    gap <= 1e-8 * scale
                        && (attachment.has_nonzero_derivative_lanes()
                            || exhaustion.has_nonzero_derivative_lanes()
                            || sev_ad_active)
                }
            };
            if digital_ad_blocked {
                return Err(CatBondError::InvalidInput(
                    "Monte Carlo pathwise AD is discontinuous for digital trigger or severity lanes"
                        .into(),
                ));
            }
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
        })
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
    ql_ad::TapeScope::rollback_on_err(|| {
        s.validate().map_err(|e| e.to_string())?;
        if !market.all_lanes_finite() || market.val() <= 0.0 {
            return Err("catastrophe-bond market price must be finite and positive".into());
        }
        let cashflows = s.expected_cashflows();
        if cashflows.iter().any(|c| !c.all_lanes_finite()) {
            return Err("catastrophe-bond expected cashflows are non-finite".into());
        }
        if !cashflows.iter().any(|c| c.val() > 0.0) {
            return Err("catastrophe-bond expected cashflows are identically zero".into());
        }
        let primal_residual = |z: f64| -> f64 {
            cashflows
                .iter()
                .zip(&s.payment_times)
                .map(|(cf, &t)| cf.val() * (-(s.discount_rate.val() + z) * t).exp())
                .sum::<f64>()
                - market.val()
        };
        let (mut lo, mut hi) = (-1.0_f64, 1.0_f64);
        let mut f_lo = primal_residual(lo);
        let mut f_hi = primal_residual(hi);
        for _ in 0..64 {
            if f_lo.is_finite() && f_lo >= 0.0 {
                break;
            }
            let step = (hi - lo).max(1.0);
            let cand = lo - step;
            let f_cand = primal_residual(cand);
            if f_cand.is_finite() {
                if f_lo.is_finite() && f_lo < 0.0 {
                    hi = lo;
                    f_hi = f_lo;
                }
                lo = cand;
                f_lo = f_cand;
            } else {
                let mut good = if f_lo.is_finite() { lo } else { hi };
                let mut bad = cand;
                for _ in 0..64 {
                    let mid = 0.5 * (good + bad);
                    if mid == good || mid == bad {
                        break;
                    }
                    let fm = primal_residual(mid);
                    if fm.is_finite() {
                        good = mid;
                        if fm >= 0.0 {
                            lo = mid;
                            f_lo = fm;
                            break;
                        }
                    } else {
                        bad = mid;
                    }
                }
                if !f_lo.is_finite() || f_lo < 0.0 {
                    lo = good;
                    f_lo = primal_residual(lo);
                }
                break;
            }
        }
        for _ in 0..64 {
            if f_hi.is_finite() && f_hi <= 0.0 {
                break;
            }
            let step = (hi - lo).max(1.0);
            let cand = hi + step;
            let f_cand = primal_residual(cand);
            if !f_cand.is_finite() {
                break;
            }
            if f_hi > 0.0 {
                lo = hi;
                f_lo = f_hi;
            }
            hi = cand;
            f_hi = f_cand;
        }
        if !f_lo.is_finite() || !f_hi.is_finite() || f_lo < 0.0 || f_hi > 0.0 {
            return Err("catastrophe-bond z-spread root could not be bracketed".into());
        }
        ql_math::brent_solve_ad_analytic(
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
            lo,
            hi,
            1e-12,
            200,
        )
        .map_err(|e| e.to_string())
    })
}

pub fn cat_bond_z_spread_typed<T: Real>(s: &CatBondSpec<T>, market: T) -> Result<T, CatBondError> {
    cat_bond_z_spread(s, market).map_err(CatBondError::InvalidInput)
}
