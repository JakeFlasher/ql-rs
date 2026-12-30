use ql_ad::{Real, ScaledJetCoeff as Wide};
use ql_mc::PhiloxRng;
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

impl<T: Real> NotionalRisk<T> {
    fn endpoints(self) -> (T, T) {
        match self {
            Self::Digital { threshold } => (threshold, threshold),
            Self::Proportional {
                attachment,
                exhaustion,
            } => (attachment, exhaustion),
        }
    }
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
// Difference the smaller quantities so a small haircut survives rounding
// at either end of the layer.
fn loss_increment<T: Real>(surv: T, loss: T, prev_surv: T, prev_loss: T) -> T {
    if prev_loss.val() < surv.val() {
        loss - prev_loss
    } else {
        prev_surv - surv
    }
}

#[inline]
fn poisson_window(mean: f64) -> (usize, usize) {
    let m = mean.max(0.0);
    let mode = m.floor() as usize;
    let hw = (12.0 * m.max(25.0).sqrt() + 50.0).ceil() as usize;
    (mode.saturating_sub(hw), mode.saturating_add(hw))
}

// Return P(Gamma(n,1) <= y) and its complement. Evaluate the smaller
// tail directly, including the no-event atom at n=0.
fn erlang_tails<T: Real>(n: usize, y: T) -> (T, T) {
    if n == 0 {
        return (T::one(), T::zero());
    }
    let shape = T::from_f64(n as f64);
    if y.val() < shape.val() {
        let below = ql_math::incomplete_gamma_p(shape, y);
        (below, T::one() - below)
    } else {
        let above = ql_math::incomplete_gamma_q(shape, y);
        (T::one() - above, above)
    }
}

fn layer_probability<T: Real>((sa, pa): (T, T), (se, pe): (T, T)) -> T {
    if pa.val() < se.val() {
        pa - pe
    } else {
        se - sa
    }
}

impl<T: Real> CatBondSpec<T> {
    /// Validate all contractual and peril-domain inputs.  Infallible
    /// convenience constructors assert this contract; callers needing a
    /// recoverable error should use `try_new`. The Poisson count window
    /// plus payment dates must fit the per-path Philox counter, with two
    /// draws per event and one terminating interarrival per interval.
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
        let lambda = match self.peril {
            CatPerilSpec::PoissonExponential { lambda, .. }
            | CatPerilSpec::PoissonPareto { lambda, .. } => lambda,
        };
        let mean = lambda.val() * self.payment_times.last().unwrap();
        let budget = (u32::MAX as usize).saturating_sub(self.payment_times.len()) / 2;
        if !mean.is_finite() || poisson_window(mean).1 > budget {
            return Err(CatBondError::InvalidInput(
                "catastrophe event count exceeds the Philox counter range".into(),
            ));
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

    // Return remaining fraction, cumulative loss, attachment and exhaustion.
    fn survival_exponential(&self, t: f64, lambda: T, mean_severity: T) -> (T, T, T, T) {
        let (at, ex) = self.risk.endpoints();
        let gap = ex - at;
        let is_digital = at.val() == ex.val();
        let lt = lambda * t;
        if lt.val() == 0. && !lt.has_nonzero_derivative_lanes() {
            return (T::one(), T::zero(), T::zero(), T::zero());
        }
        if is_digital && at.val() == 0. && !at.has_nonzero_derivative_lanes() {
            let loss = -(-lt).exp_m1();
            return ((-lt).exp(), loss, loss, loss);
        }
        let scaled = |x: T| {
            let y = x / mean_severity;
            if y.val().is_infinite() {
                T::from_f64(f64::MAX)
            } else {
                y
            }
        };
        let y_at = scaled(at);
        let y_ex = scaled(ex);
        // P(S <= x) = P(N <= M) for independent Poisson counts with
        // means lt and y = x / mean_severity. In the rarer tail the
        // joint mass near N = M peaks around sqrt(lt*y). Include that
        // mode as well as lt. Beyond a root separation of 28 the
        // Chernoff bound exp(-(sqrt(lt) - sqrt(y))^2) underflows.
        let root = lt.val().sqrt();
        let lower = root * y_at.val().sqrt().clamp(root - 28., root);
        let upper = root * y_ex.val().sqrt().clamp(root, root + 28.);
        let n_lo = poisson_window(lower).0;
        let n_hi = poisson_window(upper).1;
        // Integrate over layer coordinates when differencing neighboring
        // moments would lose the distinct risks of the two endpoints.
        let narrow =
            !is_digital && gap.val() / mean_severity.val() < 0.02 * (1. + y_at.val().sqrt());
        let nodes = narrow.then(|| {
            let rule = ql_math::quadrature::gauss_legendre(8);
            let span = y_ex - y_at;
            rule.nodes()
                .iter()
                .zip(rule.weights())
                .map(|(&x, &w)| (y_at + span * (0.5 * (1. + x)), w * 0.5))
                .collect::<Vec<_>>()
        });
        let mut surv = T::zero();
        let mut loss = T::zero();
        let mut ap = T::zero();
        let mut ep = T::zero();
        let bounds = |n| {
            let at = erlang_tails(n, y_at);
            let ex = if is_digital {
                at
            } else {
                erlang_tails(n, y_ex)
            };
            (at, ex)
        };
        let mut current = bounds(n_lo);
        for n in n_lo..=n_hi {
            let w = ql_math::poisson_pmf(n as u64, lt);
            let ((sa, pa), (_, pe)) = current;
            let next = bounds(n + 1);
            ap += w * pa;
            ep += w * pe;
            let (remaining, lost) = if is_digital || n == 0 {
                (sa, pa)
            } else if let Some(nodes) = &nodes {
                let mut below = T::zero();
                let mut above = T::zero();
                for &(y, weight) in nodes {
                    let (p, q) = erlang_tails(n, y);
                    below += p * weight;
                    above += q * weight;
                }
                (below, above)
            } else {
                let mass = layer_probability(current.0, current.1);
                // x f_n(x) = n * mean * f_{n+1}(x).
                let moment = layer_probability(next.0, next.1) * (n as f64) * mean_severity;
                (
                    sa + (ex * mass - moment) / gap,
                    pe + (moment - at * mass) / gap,
                )
            };
            loss += w * lost;
            surv += w * remaining;
            current = next;
        }
        (surv, loss, ap, ep)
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
        Self::try_new(
            face_amount,
            coupon_rate,
            payment_times,
            accrual_fractions,
            discount_rate,
            risk,
            peril,
        )
        .expect("invalid catastrophe-bond input")
    }

    fn cash(&self, i: usize, surv: T, loss: T, face: T, df: T) -> (T, T) {
        let accr = *self.accrual_fractions.get(i).unwrap_or(&1.);
        let red = if i + 1 == self.payment_times.len() {
            surv
        } else {
            T::zero()
        };
        let coupon = self.coupon_rate * accr * surv;
        let payment = face * (coupon + red);
        let reduction = face * loss;
        let coupon_ok =
            coupon.val().is_normal() || self.coupon_rate.val() == 0. || surv.val() == 0.;
        if coupon_ok
            && df.val().is_normal()
            && payment.all_lanes_finite()
            && reduction.all_lanes_finite()
            && (df.val() <= 1.
                || (payment.val().is_normal() && (loss.val() == 0. || reduction.val().is_normal())))
        {
            return (payment * df, reduction * df);
        }
        // Keep the discount exponent separate when unrounded coupons or
        // discounts fall outside the range of the final cash amounts.
        let (scale, delta) = if df.val().is_normal() {
            (Wide::from_f64(1.), df)
        } else {
            let log = -self.discount_rate * self.payment_times[i];
            let delta = if log.val().is_finite() {
                (log - log.val()).exp()
            } else {
                T::one()
            };
            (Wide::from_log_product(1., log.val()), delta)
        };
        (
            T::sum_products(&[
                (scale * accr, [face, self.coupon_rate, surv, delta]),
                (scale, [face, T::one(), red, delta]),
            ]),
            T::sum_products(&[(scale, [face, loss, delta])]),
        )
    }

    pub fn loss_free_price(&self) -> T {
        self.payment_times
            .iter()
            .enumerate()
            .fold(T::zero(), |pv, (i, &t)| {
                pv + self
                    .cash(
                        i,
                        T::one(),
                        T::zero(),
                        self.face_amount,
                        (-self.discount_rate * t).exp(),
                    )
                    .0
            })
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
            let mut prev_loss = T::zero();
            for (i, &t) in self.payment_times.iter().enumerate() {
                let (surv, cumulative, ap, ep) = self.survival_exponential(t, lambda, ms);
                let increment = loss_increment(surv, cumulative, prev_surv, prev_loss);
                let (payment, reduction) = self.cash(
                    i,
                    surv,
                    increment,
                    self.face_amount,
                    (-self.discount_rate * t).exp(),
                );
                price += payment;
                loss += reduction;
                prev_surv = surv;
                prev_loss = cumulative;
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
            let np = n_paths.max(1);
            let dfs: Vec<T> = self
                .payment_times
                .iter()
                .map(|&t| (-self.discount_rate * T::from_f64(t)).exp())
                .collect();
            let mut p = T::zero();
            let mut l = T::zero();
            let mut scale = 1.0;
            let mut a_prob = T::zero();
            let mut e_prob = T::zero();
            self.for_each_mc_survival(np, seed, |i, surv, increment, at, ex| {
                let (payment, reduction) = self.cash(i, surv, increment, self.face_amount, dfs[i]);
                if !(p.val() + payment.val() * scale).is_finite()
                    || !(l.val() + reduction.val() * scale).is_finite()
                {
                    scale *= 0.5;
                    p = p * 0.5;
                    l = l * 0.5;
                }
                p += payment * scale;
                l += reduction * scale;
                if i + 1 == self.payment_times.len() {
                    a_prob += T::from_f64(at as u8 as f64);
                    e_prob += T::from_f64(ex as u8 as f64);
                }
            })?;
            let den = T::from_f64(np as f64);
            CatBondValuation {
                price: p / (den * scale),
                attachment_prob: a_prob / den,
                exhaustion_prob: e_prob / den,
                expected_loss: l / (den * scale),
            }
            .ensure_finite("Monte Carlo")
        })
    }
    fn validate_mc_lanes(&self) -> Result<(), CatBondError> {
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
        let (at, ex) = self.risk.endpoints();
        if at.val() == ex.val()
            && (at.has_nonzero_derivative_lanes()
                || ex.has_nonzero_derivative_lanes()
                || sev_ad_active)
        {
            return Err(CatBondError::InvalidInput(
                "Monte Carlo pathwise AD is discontinuous for digital trigger or severity lanes"
                    .into(),
            ));
        }
        Ok(())
    }
    fn for_each_mc_survival(
        &self,
        n_paths: usize,
        seed: u64,
        mut visit: impl FnMut(usize, T, T, bool, bool),
    ) -> Result<(), CatBondError> {
        self.validate_mc_lanes()?;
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
        let inv_minus_alpha = -T::one() / shape_alpha;
        let (aa, ee) = self.risk.endpoints();
        let overflow =
            || CatBondError::InvalidInput("catastrophe path exceeded the Philox counter".into());
        for path in 0..n_paths {
            let mut sev = T::zero();
            let mut prev_surv = T::one();
            let mut prev_loss = T::zero();
            let mut step = 0u32;
            for (i, &t) in self.payment_times.iter().enumerate() {
                let prev_t = if i == 0 {
                    0.0
                } else {
                    self.payment_times[i - 1]
                };
                let mut te = prev_t;
                while lambda.val() > 0. && sev.val() <= ee.val() {
                    let u = rng.uniform4(path as u64, step)[0].clamp(1e-15, 1. - 1e-15);
                    step = step.checked_add(1).ok_or_else(overflow)?;
                    let next = te - u.ln() / lambda.val();
                    if next > t {
                        break;
                    }
                    if next <= te {
                        return Err(CatBondError::InvalidInput(
                            "catastrophe interarrival cannot advance the path clock".into(),
                        ));
                    }
                    te = next;
                    let u2 = rng.uniform4(path as u64, step)[1].clamp(1e-15, 1. - 1e-15);
                    step = step.checked_add(1).ok_or_else(overflow)?;
                    sev += if sev_kind == 0 {
                        mean_severity * T::from_f64(-u2.ln())
                    } else {
                        // The Pareto multiplier can overflow before applying
                        // a small scale. Keep exactly the same uniform draw.
                        if u2.ln() * inv_minus_alpha.val() > 700. {
                            let log = inv_minus_alpha * u2.ln();
                            if log.val().is_infinite() {
                                T::from_f64(f64::INFINITY)
                            } else {
                                let wide = Wide::from_log_product(1., log.val());
                                T::sum_products(&[(wide, [scale_xm, (log - log.val()).exp()])])
                            }
                        } else {
                            scale_xm * T::from_f64(u2).pow(inv_minus_alpha)
                        }
                    };
                }
                let at = sev.val() > aa.val();
                let ex = sev.val() > ee.val();
                let (surv, loss) = if ex {
                    (T::zero(), T::one())
                } else if sev.val() < aa.val() || aa.val() == ee.val() {
                    (T::one(), T::zero())
                } else {
                    let width = ee - aa;
                    ((ee - sev) / width, (sev - aa) / width)
                };
                let increment = loss_increment(surv, loss, prev_surv, prev_loss);
                visit(i, surv, increment, at, ex);
                prev_surv = surv;
                prev_loss = loss;
            }
        }
        Ok(())
    }
    fn expected_cashflows(&self, face: T) -> Result<Vec<T>, CatBondError> {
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
                })?;
                for surv in &mut survivals {
                    *surv /= T::from_f64(4096.0);
                }
                survivals
            }
        };
        Ok(survivals
            .into_iter()
            .enumerate()
            .map(|(i, surv)| self.cash(i, surv, T::zero(), face, T::one()).0)
            .collect())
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
        // Solve per unit face when its price is representable. Otherwise
        // retain the original absolute-cash formulation.
        let (face, market) = if (market.val() / s.face_amount.val()).is_normal() {
            (T::one(), market / s.face_amount)
        } else {
            (s.face_amount, market)
        };
        let cashflows = s.expected_cashflows(face).map_err(|e| e.to_string())?;
        if cashflows.iter().any(|c| !c.all_lanes_finite()) {
            return Err("catastrophe-bond expected cashflows are non-finite".into());
        }
        if !cashflows.iter().any(|c| c.val() > 0.0) {
            return Err("catastrophe-bond expected cashflows are identically zero".into());
        }
        crate::mbs_cmo_path_oas::fitted_spread(
            &cashflows,
            |i| s.payment_times[i],
            T::one(),
            s.discount_rate,
            T::zero(),
            market,
        )
        .ok_or_else(|| "catastrophe-bond z-spread root could not be bracketed".into())
    })
}

pub fn cat_bond_z_spread_typed<T: Real>(s: &CatBondSpec<T>, market: T) -> Result<T, CatBondError> {
    cat_bond_z_spread(s, market).map_err(CatBondError::InvalidInput)
}
