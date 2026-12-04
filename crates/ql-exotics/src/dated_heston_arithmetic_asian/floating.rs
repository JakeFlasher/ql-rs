use super::*;
use ql_models::GeometricHestonAverageStrike;

// E[terminal stock] minus a floating arithmetic strike made of known prints
// and terminal observations. Multiply by P(T) before subtracting almost equal
// legs. A power-of-two stock unit keeps a long schedule out of currency sums.
fn linear_part(
    spot: f64,
    q: f64,
    p: f64,
    k: f64,
    history: &[f64],
    terminal: usize,
    total: usize,
) -> Result<f64> {
    let count = (history.len() + terminal) as f64;
    let mult = terminal as f64;
    let prod = k * mult;
    let a = count - prod;
    let bv = a - count;
    // TwoSum(count,-prod) and the multiplication roundoff. In particular
    // this keeps a sub-ulp net even when a itself is of ordinary magnitude.
    let low = (count - (a - bv)) - (prod + bv) - k.mul_add(mult, -prod);
    let largest = history.iter().copied().fold(spot, f64::max);
    let unit = f64::from_bits(largest.to_bits() & f64::INFINITY.to_bits()).max(f64::MIN_POSITIVE);
    let mut sum = Sum::default();
    let mut product = |x: f64, y: f64, z: f64| {
        let xy = x * y;
        let v = xy * z;
        sum.add(v);
        sum.add(xy.mul_add(z, -v));
        sum.add(x.mul_add(y, -xy) * z);
    };
    product(a, spot / unit, q);
    product(low, spot / unit, q);
    for &s in history {
        product(-k, s / unit, p);
    }
    finite(unit * ((sum.value() / total as f64) / p))
}

fn mul_exp(value: f64, exponent: f64) -> f64 {
    if value == 0. {
        return 0.;
    }
    let e = exponent.exp();
    if e.is_normal() {
        value * e
    } else {
        value.signum() * (value.abs().ln() + exponent).exp()
    }
}
// exp(base)*(exp(x)-1), with the small difference retained even when two
// complete simulated stock prices round to the same floating-point value.
fn increment(base: f64, x: f64) -> f64 {
    if x > 1. {
        mul_exp(-(-x).exp_m1(), base + x)
    } else {
        mul_exp(x.exp_m1(), base)
    }
}
fn weighted_expm1(w: f64, x: f64) -> f64 {
    if w == 0. {
        0.
    } else if x > 1. {
        mul_exp(-w * (-x).exp_m1(), x)
    } else {
        w * x.exp_m1()
    }
}
fn jensen(log_base: f64, delta: f64) -> f64 {
    if delta > 1.0 {
        mul_exp(1. - (1. + delta) * (-delta).exp(), log_base + delta)
    } else {
        mul_exp(expm1_minus_x(delta), log_base)
    }
}
fn diff_ratio(k: f64, log_ratio: f64) -> f64 {
    if log_ratio.abs() < 0.5 && (k - 1.).abs() < 0.5 {
        (-k).mul_add(log_ratio.exp_m1(), 1. - k)
    } else {
        -(k.ln() + log_ratio).exp_m1()
    }
}

pub(super) struct FloatingCash {
    k: f64,
    carry_t: f64,
    past_weight: f64,
    past_log_mean: f64,
    past_gap: f64,
    origin: f64,
    live_coefficient: f64,
    // (log k E[G]/spot, diffusion log moment) for a parity-centered control.
    centered: Option<(f64, f64)>,
}
impl FloatingCash {
    pub(super) fn cash<const P: usize>(
        &self,
        law: &ResidualLaw<'_>,
        obs: &mut [[f64; P]],
        i: usize,
    ) -> Result<f64> {
        let mut later = Sum::default();
        let mut mean = Sum::default();
        let mut tail = Sum::default();
        let mut random_g = Sum::default();
        for (x, &(_, w, carry_relative)) in obs.iter_mut().zip(law.segments).rev() {
            let shock = x[i];
            x[i] = carry_relative - later.value();
            if law.control {
                mean.add(w * x[i]);
            }
            if self.centered.is_some() {
                tail.add(w);
                random_g.add(shock * tail.value());
            }
            later.add(shock);
        }
        let log_noise = finite(later.value())?;
        later.add(self.carry_t);
        let terminal = finite(later.value())?;
        let mut net = Sum::default();
        net.add(self.origin);
        net.add(weighted_expm1(self.live_coefficient, terminal));
        for (x, &(_, w, _)) in obs.iter().zip(law.segments) {
            if w > 0. {
                net.add((-self.k * w) * increment(terminal, x[i]));
            }
        }
        let ar = finite(net.value())?;
        if !law.control {
            return finite((law.side * ar).max(0.));
        }
        let past = self.past_log_mean - terminal;
        mean.add(self.past_weight * past);
        let mu = finite(mean.value())?;
        let g = finite(mul_exp(diff_ratio(self.k, mu), terminal))?;
        if let Some((log_kg, lm)) = self.centered {
            // Same coefficient-one geometric call control, but use its put
            // and centered terminal/share legs. This avoids combining an ITM
            // analytic call with an opposite, equally large simulated amount.
            let mut r = Sum::default();
            r.add(ar.max(0.));
            r.add(-(-g).max(0.));
            r.add(increment(log_kg, random_g.value() - lm));
            r.add(-increment(self.carry_t, log_noise));
            return finite(r.value());
        }
        let log_kg = self.k.ln() + terminal + mu;
        let mut gap = Sum::default();
        gap.add(self.k * self.past_gap);
        if self.past_weight > 0. {
            gap.add(self.past_weight * jensen(log_kg, past - mu));
        }
        for (x, &(_, w, _)) in obs.iter().zip(law.segments) {
            if w > 0. {
                gap.add(w * jensen(log_kg, x[i] - mu));
            }
        }
        let gap = finite(gap.value())?; // k(A−G)/spot, not a difference of two option premiums
        finite(if law.side > 0. {
            -g.max(0.).min(gap)
        } else if g <= 0. {
            gap
        } else {
            (-ar).max(0.)
        })
    }
}

impl DatedArithmeticHestonAsian {
    pub(super) fn calculate_floating(
        &self,
        t: Date,
        m: &HestonEquityMarket<'_>,
        history: &EquityFixings,
        include: bool,
        sampling: Sampling,
        integration: ForwardStartIntegration,
    ) -> Result<Estimate> {
        if self.payment < t || (self.payment == t && !include) {
            return fixed(0.);
        }
        let (k, n, call) = (self.strike, self.fixings.len(), self.side.is_call());
        let side = if call { 1. } else { -1. };
        let terminal = n - self.fixings.partition_point(|&d| d < self.exercise);
        let coefficient = (-k).mul_add(terminal as f64, n as f64) / n as f64;
        if t < self.exercise
            && ((call && coefficient <= 0.)
                || (!call && k == 0.)
                || (terminal == n && !call && k <= 1.))
        {
            return fixed(0.);
        }
        if history.index() != &self.index {
            return Err(ArithmeticAsianError::Invalid);
        }
        let df = if t == self.payment {
            1.
        } else {
            m.funding
                .relative_discount(t, self.payment)
                .map_err(DatedForwardStartError::from)?
        };
        let cash = |v: f64| fixed(self.notional * (v * df));
        let known = self.fixings.partition_point(|&d| d <= t);
        if self.exercise <= t {
            let last = m.observation(t, self.exercise, history)?;
            if k == 0. {
                return cash(if call { last } else { 0. });
            }
            let past = self.fixings[..n - terminal]
                .iter()
                .map(|&d| m.observation(t, d, history))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            return cash((side * linear_part(last, 1., 1., k, &past, terminal, n)?).max(0.));
        }
        if coefficient == 0. && known + terminal == n {
            if known == 0 {
                return fixed(0.);
            }
            let mut amount = Sum::default();
            for &d in &self.fixings[..known] {
                amount.add((m.observation(t, d, history)? / n as f64) * k);
            }
            return cash(amount.value()); // only a put can reach this branch
        }
        let carry = |a, b| {
            let p = m
                .funding
                .relative_discount(a, b)
                .map_err(DatedForwardStartError::from)?;
            let q = m
                .dividends
                .relative_discount(a, b)
                .map_err(DatedForwardStartError::from)?;
            Ok::<_, ArithmeticAsianError>((p, q))
        };
        let (pt, qt) = carry(t, self.exercise)?;
        if !(m.spot.is_finite() && m.spot > 0.) {
            return Err(ArithmeticAsianError::Invalid);
        }
        let ct = log_ratio(qt, pt);
        let ft = finite(mul_exp(m.spot, ct))?;
        if k == 0. {
            return cash(ft);
        }
        let past = self.fixings[..known]
            .iter()
            .map(|&d| m.observation(t, d, history))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let dates = grouped(&self.fixings[known..n - terminal]);
        let years = |d| m.model_clock.year_fraction(t, d, None, None);
        let expiry = years(self.exercise);
        let payday = years(self.payment);
        if !(expiry.is_finite() && expiry > 0. && payday.is_finite() && payday >= expiry) {
            return Err(ArithmeticAsianError::Invalid);
        }
        let absorbing = m.params.v0 == 0. && (m.params.kappa == 0. || m.params.theta == 0.);
        let direct = absorbing || coefficient <= 0.;
        let affine = linear_part(m.spot, qt, pt, k, &past, terminal, n)?;
        if dates.is_empty() {
            if absorbing && !past.is_empty() && coefficient > 0. {
                HestonQeStep::new(&m.params, 1., 0.)?;
            }
            if past.is_empty() || direct {
                return cash((side * affine).max(0.));
            }
            // (a S_T−K)⁺ with a>0. Use a normalized strike, preserving a
            // separately computed tiny forward difference instead of rounding K/a.
            let mut gross = Sum::default();
            for &s in &past {
                gross.add((s / n as f64) * k);
            }
            let strike = finite(gross.value())?;
            if strike <= 0. {
                return Err(ArithmeticAsianError::Numerical);
            }
            let ell = if affine.abs() < 0.5 * strike {
                (affine / strike).ln_1p()
            } else {
                coefficient.ln() + m.spot.ln() + ct - strike.ln()
            };
            let scale = finite(self.notional * strike)?;
            let v = GeometricHestonAsian {
                spot: 1.,
                strike: 1.,
                expiry_time: expiry,
                payment_time: payday,
                discount_expiry: pt,
                discount_payment: df,
                observed_count: 0,
                observed_log_sum: 0.,
                fixing_times: &[expiry],
                fixing_log_carries: &[ell],
            }
            .price(&m.params, call, per_unit(integration, scale)?)
            .map_err(DatedForwardStartError::from)?;
            return Ok(Estimate {
                price: finite(scale * v.price)?,
                estimated_integration_error: finite(scale * v.estimated_error)?,
                evaluations: v.evaluations,
                standard_error: 0.,
                groups: 0,
            });
        }

        let (steps, control) = sampling.settings();
        let single = past.is_empty() && terminal == 0 && dates.len() == 1;
        if absorbing && coefficient > 0. {
            HestonQeStep::new(&m.params, 1., 0.)?;
        } else if !single && !direct {
            sampling.validate(dates.len() + 1)?;
        }
        let mut times = Vec::new();
        let mut weights = Vec::new();
        let mut relative = Vec::new();
        let mut obs_times = Vec::new();
        let mut carries = Vec::new();
        let mut net = Sum::default();
        net.add(affine);
        for &(d, w) in &dates {
            let u = years(d);
            if !u.is_finite() || u <= times.last().copied().unwrap_or(0.) || u >= expiry {
                return Err(ArithmeticAsianError::Invalid);
            }
            let (pi, qi) = carry(d, self.exercise)?;
            let ri = log_ratio(pi, qi);
            times.push(u);
            weights.push(w as f64 / n as f64);
            relative.push(ri);
            if direct || control {
                net.add((w as f64 / n as f64) * mul_exp(diff_ratio(k, ri) * m.spot, ct));
            }
            if control || single {
                let (p, q) = carry(t, d)?;
                obs_times.extend(std::iter::repeat_n(u, w));
                carries.extend(std::iter::repeat_n(log_ratio(q, p), w));
            }
        }
        if direct {
            return cash((side * finite(net.value())?).max(0.));
        }
        times.push(expiry);
        weights.push(terminal as f64 / n as f64);
        relative.push(0.);
        let scale = finite(self.notional * m.spot)?;
        if scale <= 0. {
            return Err(ArithmeticAsianError::Numerical);
        }
        let mut logsum = Sum::default();
        if control || single {
            for &v in &past {
                logsum.add(log_ratio(v, m.spot));
            }
        }
        let logs = finite(logsum.value())?;
        let historic_mean = if past.is_empty() {
            0.
        } else {
            logs / past.len() as f64
        };
        let mut centered = None;
        let (mut center, mut numerical, mut evaluations) = (0., 0., 0);
        if control || single {
            obs_times.extend(std::iter::repeat_n(expiry, terminal));
            carries.extend(std::iter::repeat_n(ct, terminal));
            let g = GeometricHestonAverageStrike {
                spot: 1.,
                multiplier: k,
                terminal_log_carry: ct,
                expiry_time: expiry,
                payment_time: payday,
                discount_expiry: pt,
                discount_payment: df,
                observed_count: known,
                observed_log_sum: logs,
                fixing_times: &obs_times,
                fixing_log_carries: &carries,
            };
            let mut log_forward_g = Sum::default();
            log_forward_g.add(logs / n as f64);
            for &ell in &carries {
                log_forward_g.add(ell / n as f64);
            }
            let log_forward_g = log_forward_g.value();
            let geom_intrinsic = mul_exp(diff_ratio(k, log_forward_g - ct), ct);
            if call
                && !single
                && geom_intrinsic > 0.
                && net.value() / m.spot < 0.25 * geom_intrinsic
            {
                let lm = g
                    .log_mean_adjustment(&m.params)
                    .map_err(DatedForwardStartError::from)?;
                centered = Some((k.ln() + log_forward_g + lm, lm));
            }
            let v = g
                .price(
                    &m.params,
                    call && centered.is_none(),
                    per_unit(integration, scale)?,
                )
                .map_err(DatedForwardStartError::from)?;
            center = finite(scale * v.price)?;
            numerical = finite(scale * v.estimated_error)?;
            evaluations = v.evaluations;
            if single {
                return Ok(Estimate {
                    price: center,
                    standard_error: 0.,
                    estimated_integration_error: numerical,
                    evaluations,
                    groups: 0,
                });
            }
        }
        let mut past_gap = Sum::default();
        if control && centered.is_none() {
            for &v in &past {
                past_gap
                    .add(jensen(historic_mean, log_ratio(v, m.spot) - historic_mean) / n as f64);
            }
        }
        let mut segments = Vec::with_capacity(times.len());
        let mut before = 0.;
        for ((&time, w), rel) in times.iter().zip(weights).zip(relative) {
            segments.push((
                HestonQeStep::new(&m.params, (time - before) / steps as f64, 0.)?,
                w,
                rel,
            ));
            before = time;
        }
        let law = ResidualLaw {
            segments: &segments,
            initial_variance: m.params.v0,
            steps,
            first_log: 0.,
            side,
            control,
            floating: Some(FloatingCash {
                k,
                carry_t: ct,
                past_weight: known as f64 / n as f64,
                past_log_mean: historic_mean,
                past_gap: finite(past_gap.value())?,
                centered,
                origin: linear_part(m.spot, 1., 1., k, &past, n - known, n)? / m.spot,
                live_coefficient: (-k).mul_add((n - known) as f64, n as f64) / n as f64,
            }),
        };
        let (mean, stderr, groups) = sampling.sample(&times, &law)?;
        Ok(Estimate {
            price: finite(center + scale * (df * mean))?,
            standard_error: finite(scale * (df * stderr))?,
            estimated_integration_error: numerical,
            evaluations,
            groups,
        })
    }
}
