//! Continuously monitored extrema on date curves with piecewise Gaussian increments.
//!
//! Write X for the signed log return and M for its running maximum.
//! For consecutive steps, M = max(M₁, X₁ + M₂). Propagate the survival
//! function of M₂ backwards through the transition killed at M₁'s barrier.
//! The last integral against the conditional vanilla delta converts that
//! probability to cash. No time steps are needed within an affine cell.
use super::{Date, DatedEquityMarket, DatedLookbackError, MonitoringFrequency, OptionType, Real};
use ql_math::quadrature::gauss_legendre;
use ql_math::scaled_math::log_ratio;
use ql_math::{ChebyshevInterpolator as Interpolant, ChebyshevPointsKind, Interpolator1D};

// A monitored log increment, followed by any deterministic growth up to
// the next volatility interval. Include the prior extremum in the last step.
#[derive(Clone, Copy, Debug)]
struct Record<T> {
    drift: T,
    variance: T,
    advance: T,
    high: T,
}

fn record<T: Real>(d: T, v: T) -> Record<T> {
    Record {
        drift: d,
        variance: v,
        advance: T::zero(),
        high: T::zero(),
    }
}

impl<T: Real> Record<T> {
    fn extend(&mut self, movement: T) {
        self.advance += movement;
        self.high = self.high.max_val(self.advance);
    }
    // P(max(max X_s, X_end + high) > x), x >= 0. Absorb the
    // reflection weight into the normal density on the upper tail.
    // The image term is exp(2mx/v) Phi(-(m + high + x) / sqrt(v)).
    fn tail(self, x: T, sd: T) -> (T, T) {
        let b = self.high;
        let m = self.drift;
        let z = (b + m - x) / sd;
        let u = (b + m + x) / sd;
        let image = if u.val() > 0. {
            let l = if m.val() > 0. {
                -z * z * 0.5 - (b / sd) * (x / sd) * 2.
            } else {
                -u * u * 0.5 + (x / sd) * (m / sd) * 2.
            };
            l.exp() * ql_math::normal_mills_ratio_ad(u) / std::f64::consts::TAU.sqrt()
        } else {
            ((x / sd) * (m / sd) * 2.).exp() * (-u).norm_cdf()
        };
        (z.norm_cdf(), image)
    }
}

// Tabulate the remaining survival function once per step. Short panels
// store weighted quadrature nodes and long panels store an interpolant.
struct SampledTail<T: Real> {
    nodes: Vec<(T, T)>,
    wide: Vec<(T, T, Interpolant<T>)>,
}

// Include the remote strike in both the convolution and the payoff
// integral. The final normal panels extend twelve deviations past it.
#[derive(Clone, Copy)]
struct Domain {
    panels: i32,
    scale: f64,
}
impl Domain {
    fn knots<T: Real>(self, knots: &mut Vec<T>, c: T, a: T) {
        for j in -self.panels..=self.panels {
            knots.push(c + a * (3. * j as f64));
        }
    }
    // Bracket the drifted peaks, their exponential tilts, and the
    // boundary layers with characteristic scale v / |m|.
    fn peaks<T: Real>(self, knots: &mut Vec<T>, steps: &[Record<T>], sign: f64) {
        let mut m = T::zero();
        let mut v = T::zero();
        let mut last_scale = 0.;
        let mut last_peak = 0.;
        for (i, r) in steps.iter().enumerate() {
            m += r.drift;
            v += r.variance;
            let a = v.sqrt();
            let peak = m + r.high;
            if i + 1 == steps.len()
                || a.val() > last_scale * 1.6
                || (peak.val() - last_peak).abs() > a.val()
            {
                last_scale = a.val();
                last_peak = peak.val();
                self.knots(knots, peak, a);
                if sign > 0. && a.val() > 1. {
                    self.knots(knots, peak + v, a);
                }
                if m.val() < -a.val() {
                    for z in [1., 4., 12., 24.] {
                        knots.push(-v / m * z);
                    }
                }
            }
            m += r.advance;
        }
    }
}

impl<T: Real> SampledTail<T> {
    // For distances x,y from the barrier, the killed density equals
    // the free Gaussian density times 1 − exp(−2xy/v).
    fn transfer(&self, x: T, r: Record<T>, a: T, domain: Domain) -> T {
        let (p, q) = r.tail(x, a);
        let mut sum = (p + q) * domain.scale;
        let radius = 3. * domain.panels as f64;
        let c = x - r.drift;
        let lo = c.val() - a.val() * radius;
        let hi = c.val() + a.val() * radius;
        let u = x / a * 2.;
        let start = self.nodes.partition_point(|(y, _)| y.val() < lo);
        for &(y, w) in &self.nodes[start..] {
            if y.val() > hi {
                break;
            }
            sum += w / a * ((y - c) / a).norm_pdf() * (-(-u * (y / a)).exp_m1());
        }
        // When the next tail varies much more slowly than this step,
        // interpolate the tail and integrate in this step's normal units.
        for (l, h, interp) in &self.wide {
            if h.val() < lo || l.val() > hi {
                continue;
            }
            let lower = ((*l - c) / a).max_val(T::from_f64(-radius));
            let upper = ((*h - c) / a).min_val(T::from_f64(radius));
            let mut last = lower;
            for j in 1 - domain.panels..=domain.panels {
                let k = 3. * j as f64;
                let b = upper.min_val(T::from_f64(k));
                if b.val() <= last.val() {
                    continue;
                }
                let width = b - last;
                for (p, w) in gauss_legendre(16).unit_interval() {
                    let z = last + width * p;
                    let y = c + a * z;
                    let v = interp.eval((y - *l) / (*h - *l));
                    sum += v * width * w * z.norm_pdf() * (-(-u * (y / a)).exp_m1());
                }
                last = b;
            }
        }
        sum
    }
    fn sample(
        &mut self,
        l: T,
        h: T,
        a: T,
        step: T,
        value: impl Fn(T) -> T,
    ) -> Result<(), DatedLookbackError> {
        let width = h - l;
        if width.val() > 6. * step.val() {
            let f = Interpolant::from_function_on_interval(
                0.,
                1.,
                24,
                |u| value(l + width * u),
                ChebyshevPointsKind::FirstKind,
            )
            .map_err(|_| DatedLookbackError::InvalidInput("non-finite lookback transition"))?;
            self.wide.push((l + a, h + a, f));
        } else {
            for (p, w) in gauss_legendre(24).unit_interval() {
                let x = l + width * p;
                self.nodes.push((x + a, value(x) * width * w));
            }
        }
        Ok(())
    }
}

// The conditional Black delta integrated through the first step.
// Applying the adjoint here leaves only one integral for two steps.
fn first_step_weight<T: Real>(
    r: Record<T>,
    y: T,
    threshold: T,
    cut: T,
    pre: Option<T>,
    sign: f64,
) -> T {
    let sd = r.variance.sqrt();
    let d = r.drift + r.variance * sign;
    let law = if let Some(pre) = pre {
        let s = ql_math::scaled_math::hypot(sd, pre);
        let cdf = |x: T, weight: T| {
            ql_math::scaled_bivariate_normal_cdf(
                weight,
                (x + d - threshold) / sd,
                (x + d - cut) / s,
                sd / s,
                pre.val() / s.val(),
            )
        };
        cdf(y, T::zero()) - cdf(-y, -d / sd * (y / sd) * 2.)
    } else {
        let z = Record {
            drift: -d,
            high: threshold,
            ..r
        };
        let (_, image) = z.tail(y, sd);
        ((y + d - threshold) / sd).norm_cdf() - image
    };
    law * ((r.advance + r.drift) * sign + r.variance * 0.5).exp()
}

struct Claim<T> {
    steps: Vec<Record<T>>,
    head: Record<T>,
    sign: f64,
    spot: T,
    strike: T,
    multiplier: T,
    pre_growth: T,
    pre_var: T,
    discount: T,
}

impl<T: Copy> Claim<T> {
    fn map<U>(&self, mut f: impl FnMut(T) -> U) -> Claim<U> {
        let mut map_step = |r: Record<T>| Record {
            drift: f(r.drift),
            variance: f(r.variance),
            high: f(r.high),
            advance: f(r.advance),
        };
        Claim {
            head: map_step(self.head),
            steps: self.steps.iter().copied().map(map_step).collect(),
            sign: self.sign,
            spot: f(self.spot),
            strike: f(self.strike),
            multiplier: f(self.multiplier),
            pre_growth: f(self.pre_growth),
            pre_var: f(self.pre_var),
            discount: f(self.discount),
        }
    }
}

impl<T: Real> Claim<T> {
    // A transition can have thousands of grid edges but only a few
    // curve inputs. Store the local derivatives on the caller's tape.
    fn price(&self) -> Result<T, DatedLookbackError> {
        if !(1..=2).contains(&T::derivative_order()) || self.steps.is_empty() {
            return self.integrate();
        }
        let mut xs = vec![];
        let slots = self.map(|x| {
            let slot = if x.shares_recorded_node(&x) {
                xs.iter()
                    .position(|v| x.shares_recorded_node(v))
                    .unwrap_or_else(|| {
                        xs.push(x);
                        xs.len() - 1
                    })
            } else if T::has_nested_derivatives() && x.has_nonzero_derivative_lanes() {
                // In a tangent over a tape the same primal can have
                // distinct tangents. Keep these coordinates separate.
                xs.push(x);
                xs.len() - 1
            } else {
                usize::MAX
            };
            (x.val(), slot)
        });
        let count = xs.len();
        if count == 0 {
            return self.integrate();
        }
        let mut value = 0.;
        let mut gradient = vec![0.; count];
        let mut hessian = Vec::new();
        if T::needs_second_order() {
            let size = count
                .checked_mul(count)
                .ok_or(DatedLookbackError::InvalidInput(
                    "lookback Hessian is too large",
                ))?;
            hessian
                .try_reserve_exact(size)
                .map_err(|_| DatedLookbackError::InvalidInput("lookback Hessian is too large"))?;
            hessian.resize(size, 0.);
            for a in (0..count).step_by(2) {
                for b in (a..count).step_by(2) {
                    let v = slots
                        .map(|(x, i)| {
                            let mut y = ql_ad::Dual2::<4>::from_value(x);
                            if (a..a + 2).contains(&i) {
                                y.d1[i - a] = 1.;
                            }
                            if (b..b + 2).contains(&i) {
                                y.d1[i - b + 2] = 1.;
                            }
                            y
                        })
                        .integrate()?;
                    value = v.val;
                    for i in a..(a + 2).min(count) {
                        gradient[i] = v.d1[i - a];
                        for j in b..(b + 2).min(count) {
                            let h = v.d2[i - a][j - b + 2];
                            hessian[i * count + j] = h;
                            hessian[j * count + i] = h;
                        }
                    }
                }
            }
        } else {
            for (i, chunk) in gradient.chunks_mut(8).enumerate() {
                let v = slots
                    .map(|(x, j)| {
                        let mut y = ql_ad::Dual::<8>::from_value(x);
                        if (i * 8..i * 8 + 8).contains(&j) {
                            y.d[j - i * 8] = 1.;
                        }
                        y
                    })
                    .integrate()?;
                value = v.val;
                chunk.copy_from_slice(&v.d[..chunk.len()]);
            }
        }
        if !gradient.iter().chain(&hessian).all(|x| x.is_finite()) {
            return Err(DatedLookbackError::InvalidInput(
                "non-finite lookback transition derivative",
            ));
        }
        let c = ql_ad::ScaledJetCoeff::from_f64;
        Ok(T::lift_jet2_fn(
            &xs,
            value,
            |i| c(gradient[i]),
            |i, j| c(hessian[i * count + j]),
        ))
    }

    fn integrate(&self) -> Result<T, DatedLookbackError> {
        let Self {
            spot,
            strike,
            multiplier: mult,
            pre_growth,
            pre_var,
            discount,
            ref steps,
            head,
            sign,
        } = *self;
        let growth = pre_growth + head.high * sign;
        let mut base = crate::vanilla_from_growth(
            spot * mult,
            strike,
            growth,
            pre_var,
            discount,
            if sign > 0. {
                OptionType::Call
            } else {
                OptionType::Put
            },
        );
        if steps.is_empty() {
            return Ok(base);
        }
        let cut = if strike.val() > 0. {
            -(log_ratio(spot, strike) + mult.ln() + pre_growth + pre_var * 0.5) * sign
                - head.advance
        } else {
            T::zero()
        };
        let pre = (pre_var.val() > 0. && strike.val() > 0.).then(|| pre_var.sqrt());
        let mut premium = T::zero();
        // With no initial randomness the delta has a jump at the strike.
        // Move the integration limit with it to retain both derivatives.
        let threshold = if pre.is_none()
            && cut.val() >= (head.high - head.advance).val()
            && strike.val() > 0.
        {
            base = T::zero();
            cut
        } else {
            head.high - head.advance
        };
        let width = (pre_var.val() + steps.iter().map(|x| x.variance.val()).sum::<f64>()).sqrt();
        let extra = if width > 0. {
            (cut.val().max(0.) / (width * 3.)).floor().min(16.) as i32
        } else {
            0
        };
        let domain = Domain {
            panels: 4 + extra,
            scale: if extra > 0 {
                spot.val().clamp(1., f64::MAX.sqrt())
            } else {
                1.
            },
        };
        let mut next = SampledTail {
            nodes: vec![],
            wide: vec![],
        };
        for i in (0..steps.len()).rev() {
            let r = steps[i];
            let sd = r.variance.sqrt();
            let value = |x: T| next.transfer(x, r, sd, domain);
            let mut out = SampledTail {
                nodes: vec![],
                wide: vec![],
            };
            let prev = if i == 0 { head } else { steps[i - 1] };
            let prev_sd = if i == 0 {
                T::zero()
            } else {
                prev.variance.sqrt()
            };
            let lo = if i == 0 {
                threshold
            } else {
                prev.high - prev.advance
            };
            let mut knots = vec![];
            if i == 0 {
                if let Some(sd) = pre {
                    domain.knots(&mut knots, cut, sd);
                }
                domain.peaks(&mut knots, &steps[..1], sign);
            } else {
                let mut d = prev.drift;
                if i == 1 {
                    d += prev.variance * sign;
                    domain.knots(&mut knots, threshold - d - prev.advance, prev_sd);
                    if pre.is_some() {
                        domain.knots(
                            &mut knots,
                            cut - d - prev.advance,
                            (prev.variance + pre_var).sqrt(),
                        );
                    }
                }
                if d.val() > prev_sd.val() {
                    for z in [1., 4., 12., 24.] {
                        knots.push(-prev.advance + prev.variance / d * z);
                    }
                }
                domain.peaks(&mut knots, &steps[i..], sign);
            }
            knots.retain(|k| k.val() > lo.val());
            knots.push(lo);
            knots.sort_by(|x, y| x.val().total_cmp(&y.val()));
            knots.dedup_by(|x, y| (x.val() - y.val()).abs() <= 32. * f64::EPSILON * x.val().abs());
            for p in knots.windows(2) {
                if i >= 2 {
                    out.sample(p[0], p[1], prev.advance, prev_sd, value)?;
                    continue;
                }
                let dx = p[1] - p[0];
                for (u, w) in gauss_legendre(24).unit_interval() {
                    let x = p[0] + dx * u;
                    let weight = if i == 1 {
                        first_step_weight(prev, x + prev.advance, threshold, cut, pre, sign)
                    } else if let Some(sd) = pre {
                        ((x - cut) / sd).norm_cdf()
                    } else {
                        T::one()
                    };
                    premium += dx * w * value(x) * weight * (x * sign).exp();
                }
            }
            next = out;
        }
        Ok(base
            + (spot / domain.scale)
                * mult
                * (pre_growth + head.advance * sign).exp()
                * discount
                * premium)
    }
}
// Date cells have affine log forwards and accumulated variance. A common
// affine clock retains the single Heynen–Kat formula, including active risks.
fn market_cells<T: Real>(
    market: &DatedEquityMarket<T>,
    start: Date,
    end: Date,
) -> Vec<(Date, Date)> {
    let (r, q, v) = (&market.risk_free, &market.carry, &market.variance);
    let clocks = [r.clock(), q.clock(), v.clock()];
    let origins = [r.reference_date(), q.reference_date(), v.reference_date()];
    let piecewise = clocks.iter().all(|c| c.is_linear_in_days())
        || (clocks[0] == clocks[1]
            && clocks[1] == clocks[2]
            && origins[0] == origins[1]
            && origins[1] == origins[2]);
    let dates = [r.knot_dates(), q.knot_dates(), v.knot_dates()];
    let iter = crate::curve_cells(start, end, dates, piecewise);
    if piecewise {
        return iter.collect();
    }
    let times = |date| {
        std::array::from_fn::<_, 3, _>(|i| clocks[i].year_fraction(origins[i], date, None, None))
    };
    let mut previous = times(start);
    let mut slope = [0.; 3];
    let mut cells = Vec::new();
    let mut begin = start;
    for (a, b) in iter {
        let next = times(b);
        let move_by = std::array::from_fn(|i| next[i] - previous[i]);
        if a != start
            && (dates.iter().any(|ds| ds.binary_search(&a).is_ok())
                || (0..3)
                    .any(|i| (move_by[i] - slope[i]).abs() > 16. * f64::EPSILON * next[i].abs()))
        {
            cells.push((begin, a));
            begin = a;
        }
        slope = move_by;
        previous = next;
    }
    cells.push((begin, end));
    cells
}

pub(super) fn price<T: Real>(
    market: &DatedEquityMarket<T>,
    [as_of, boundary, expiry]: [Date; 3],
    [spot, level]: [T; 2],
    [rate, dividend, variance]: [T; 3],
    side: OptionType,
    lambda: Option<T>,
    monitoring: MonitoringFrequency,
) -> Result<Option<T>, DatedLookbackError> {
    let cells = market_cells(market, as_of, expiry);
    if cells.len() == 1 {
        return Ok(None);
    }
    let growth = |d, e| -> Result<T, DatedLookbackError> {
        Ok(market.carry.log_discount_change(d, e)? - market.risk_free.log_discount_change(d, e)?)
    };
    let maximum = if lambda.is_some() {
        !side.is_call()
    } else {
        side.is_call()
    };
    let sign = if maximum { 1. } else { -1. };
    let mut steps = Vec::new();
    let mut head = record(T::zero(), T::zero());
    let reverse = lambda.is_some() && matches!(monitoring, MonitoringFrequency::Continuous);
    let mut append = |l, h| -> Result<(), DatedLookbackError> {
        let v = market.variance.variance_increment(l, h)?;
        let g = growth(l, h)?;
        let m = (if reverse { -g } else { g }) * sign - v * (0.5 * sign);
        if v.val() > 0. {
            steps.push(record(m, v));
        } else {
            steps.last_mut().unwrap_or(&mut head).extend(m);
        }
        Ok(())
    };
    let fixed_side = if sign > 0. {
        OptionType::Call
    } else {
        OptionType::Put
    };
    if let Some(multiplier) = lambda.filter(|_| reverse) {
        // Under the share measure read the inverse returns backwards.
        // A floating call becomes a put on the minimum and vice versa.
        // The accrued extremum is an extra terminal observation.
        for &(l, h) in cells.iter().rev() {
            if l < boundary {
                append(l, h.min(boundary))?;
            }
        }
        if steps.is_empty() {
            // All remaining variance is after the last fixing. Keep
            // the observed level in cash, including its rounding residual.
            let best = spot * ((head.high - head.advance) * sign).exp();
            let locked = if maximum {
                level.max_val(best)
            } else {
                level.min_val(best)
            };
            return Ok(Some(super::locked_floating_payoff(
                spot,
                locked,
                multiplier,
                rate - dividend,
                variance.sqrt(),
                (-rate).exp(),
                side,
            )));
        }
        steps
            .last_mut()
            .unwrap_or(&mut head)
            .extend(log_ratio(level, spot) * sign);
        return Claim {
            steps,
            head,
            sign,
            spot,
            strike: spot,
            multiplier,
            pre_growth: -growth(boundary, expiry)?,
            pre_var: market.variance.variance_increment(boundary, expiry)?,
            discount: (-dividend).exp(),
        }
        .price()
        .map(Some);
    }
    let start = if lambda.is_some() { as_of } else { boundary };
    for &(l, h) in &cells {
        if h > start {
            append(l.max(start), h)?;
        }
    }
    let shift = variance.sqrt() * monitoring.shift_per_sd();
    let pv = Claim {
        steps,
        head,
        sign,
        spot,
        strike: level,
        multiplier: T::one(),
        pre_growth: growth(as_of, start)? - shift * sign,
        pre_var: market.variance.variance_increment(as_of, start)?,
        discount: (-rate).exp(),
    }
    .price()?;
    if let MonitoringFrequency::Discrete { .. } = monitoring {
        let vanilla = |side| {
            crate::vanilla_from_growth(spot, level, rate - dividend, variance, (-rate).exp(), side)
        };
        let terminal = vanilla(fixed_side);
        if lambda.is_some() {
            return Ok(Some(vanilla(side) + (pv - terminal).max_val(T::zero())));
        }
        return Ok(Some(pv.max_val(terminal)));
    }
    Ok(Some(pv))
}
