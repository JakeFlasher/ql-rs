//! Coherent, convex, spectral, distortion, entropic, expectile, deviation, and multiperiod risk measures.

use ql_ad::{Real, ScaledJetCoeff as Wide};
use ql_math::{inv_norm_cdf, norm_cdf, norm_pdf};

#[derive(Clone, Debug, PartialEq)]
pub struct ExpectileRiskAndPortfolioSpec<T: Real = f64> {
    pub scenario_returns: Vec<Vec<T>>,
    pub initial_weights: Vec<T>,
    pub tau_confidence: f64,
    pub return_weight_lambda: T,
    pub smoothing_eps: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ExpectileRiskAndPortfolioReport<T: Real = f64> {
    pub initial_expectile_exvar: T,
    pub initial_component_exvar: Vec<T>,
    pub optimal_weights: Vec<T>,
    pub optimal_expectile_exvar: T,
    pub optimal_component_exvar: Vec<T>,
    pub optimal_expected_return: T,
    pub omega_gain_loss_ratio: T,
}

fn empirical_expectile<T: Real>(
    rows: &[Vec<T>],
    weights: &[T],
    origin: T,
    tau: f64,
    eps: f64,
) -> (T, Vec<T>, T) {
    use super::empirical_and_drawdown::dot;
    let losses: Vec<_> = rows.iter().map(|r| -dot(r, weights)).collect();
    let mut sorted: Vec<_> = losses.iter().map(|l| l.val()).collect();
    sorted.sort_by(|a, b| b.total_cmp(a));
    // Move observations to the upper side until the weighted mean lies
    // between the adjacent losses. Only the partition is primal.
    let low = 1. - tau;
    let mut numerator = sorted
        .iter()
        .fold(Wide::ZERO, |a, &x| a + Wide::from_f64(x) * low);
    let mut denominator = Wide::from_f64(low) * sorted.len() as f64;
    let step = Wide::from_f64(2. * tau - 1.);
    for &x in &sorted {
        if !denominator.is_zero() && x <= (numerator / denominator).to_f64() {
            break;
        }
        numerator = numerator + step * x;
        denominator = denominator + step;
    }
    let level = (numerator / denominator).to_f64();
    let probabilities: Vec<_> = losses
        .iter()
        .map(|l| {
            if l.val() > level {
                tau
            } else if l.val() < level {
                low
            } else {
                0.5
            }
        })
        .collect();
    let mass = probabilities
        .iter()
        .fold(Wide::ZERO, |a, &x| a + Wide::from_f64(x));
    let mut components = Vec::with_capacity(weights.len());
    for (j, &w) in weights.iter().enumerate() {
        let terms: Vec<_> = rows
            .iter()
            .zip(&probabilities)
            .map(|(r, &p)| (-Wide::from_f64(p) / mass, [w, r[j] + origin]))
            .collect();
        components.push(T::sum_products(&terms));
    }
    let terms: Vec<_> = losses
        .iter()
        .zip(&probabilities)
        .map(|(&l, &p)| (Wide::from_f64(p) / mass, [l]))
        .collect();
    let ex = T::sum_products(&terms);
    let unit = sorted.iter().fold(eps, |a, &x| a.max(x.abs()));
    let mut gains = T::zero();
    let mut shortfall = T::zero();
    for l in losses {
        let u = ex / unit - l / unit;
        let width = T::from_f64(eps / unit);
        gains += crate::allocation::smooth_hinge(u, width).0;
        shortfall += crate::allocation::smooth_hinge(-u, width).0;
    }
    (ex, components, gains / shortfall)
}

/// Minimize smoothed loss expectile minus λ times mean return on the
/// long-only simplex. The reported expectiles and Euler components use
/// exact scenario losses. A tie takes the midpoint slope, confidence one
/// selects the worst loss and shares its weight equally across ties.
/// Omega compares smoothed gains and losses around the fitted expectile.
/// A singular face keeps its primal allocation fixed. A failed primal fit
/// returns NaN weights. Nonpositive widths use 1e−4 in return units.
pub fn evaluate_and_optimize_expectile_portfolio<T: Real>(
    spec: &ExpectileRiskAndPortfolioSpec<T>,
) -> ExpectileRiskAndPortfolioReport<T> {
    use super::empirical_and_drawdown::{PathRisk, dot, scenario_weights};
    let rows = &spec.scenario_returns;
    let n = spec.initial_weights.len();
    if rows.is_empty() || n == 0 || rows.iter().any(|r| r.len() != n) {
        return ExpectileRiskAndPortfolioReport {
            initial_expectile_exvar: T::zero(),
            initial_component_exvar: Vec::new(),
            optimal_weights: Vec::new(),
            optimal_expectile_exvar: T::zero(),
            optimal_component_exvar: Vec::new(),
            optimal_expected_return: T::zero(),
            omega_gain_loss_ratio: T::one(),
        };
    }
    let tau = spec.tau_confidence.clamp(0.5, 1.);
    let width = if spec.smoothing_eps > 0. {
        spec.smoothing_eps
    } else {
        1e-4
    };
    // A common cash return translates the risk and reward on the
    // simplex. Eliminate it before computing the scenario differences.
    let mut origin = rows[0][0];
    for &x in rows.iter().flatten() {
        if x.val().is_sign_negative() != origin.val().is_sign_negative() {
            origin = T::zero();
            break;
        }
        if x.val().abs() < origin.val().abs() {
            origin = x;
        }
    }
    let centered;
    let rows = if origin.val() == 0. {
        origin = T::zero();
        rows
    } else {
        centered = rows
            .iter()
            .map(|r| r.iter().map(|&x| x - origin).collect())
            .collect();
        &centered
    };
    let means: Vec<_> = (0..n)
        .map(|j| {
            let mut sample = ql_math::sample_moments::AntitheticMean::new(false);
            for row in rows {
                sample.push(row[j]);
            }
            sample.finish().unwrap_or_else(|_| T::from_f64(f64::NAN))
        })
        .collect();
    let reward: Vec<_> = means
        .iter()
        .map(|&x| x * spec.return_weight_lambda)
        .collect();
    let weights = scenario_weights(PathRisk::Expectile, rows, &reward, T::one(), tau, width);
    let (initial, initial_component_exvar, _) =
        empirical_expectile(rows, &spec.initial_weights, origin, tau, width);
    let (optimal, optimal_component_exvar, omega_gain_loss_ratio) =
        empirical_expectile(rows, &weights, origin, tau, width);
    let initial_budget = spec.initial_weights.iter().fold(T::zero(), |a, &x| a + x);
    ExpectileRiskAndPortfolioReport {
        initial_expectile_exvar: initial - origin * initial_budget,
        initial_component_exvar,
        optimal_expected_return: origin + dot(&weights, &means),
        optimal_weights: weights,
        optimal_expectile_exvar: optimal - origin,
        optimal_component_exvar,
        omega_gain_loss_ratio,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct FollmerSchiedGennaioliDiagnosticRiskSpec<T: Real = f64> {
    pub scenario_pnl: Vec<T>,
    pub baseline_probabilities: Vec<T>,
    pub entropic_ambiguity_theta: T,
    pub kl_divergence_budget_eta: T,
    pub diagnostic_overreaction_theta: T,
    pub boom_news_drift_shock: T,
    pub bust_news_drift_shock: T,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FollmerSchiedGennaioliDiagnosticRiskReport<T: Real = f64> {
    pub rational_expected_loss: T,
    pub follmer_schied_entropic_risk_measure: T,
    pub worst_case_kl_divergence: T,
    pub ambiguity_penalty_premium: T,
    pub kl_ball_robust_superhedging_bound: T,
    pub diagnostic_boom_perceived_risk: T,
    pub diagnostic_bust_perceived_risk: T,
    pub gennaioli_shleifer_crisis_belief_reversal_spike: T,
    pub boom_tail_neglect_bias: T,
}

struct LossAtom<T> {
    loss: T,
    probability: T,
    log_probability: T,
}

struct LossLaw<T> {
    // Center at a fixed origin before summing large, nearly equal cash amounts.
    points: Vec<LossAtom<T>>,
    origin: f64,
    mean: T,
}

struct Esscher<T> {
    risk: T,
    premium: T,
    tilted: T,
    kl: T,
    cash_penalty: T,
}

fn loss_gap<T: Real>(x: T, y: T) -> (T, f64) {
    if (x.val() - y.val()).is_finite() {
        (x - y, 1.)
    } else {
        (x * 0.5 - y * 0.5, 2.)
    }
}

fn tilt_exponent<T: Real>(x: T, y: T, rate: T, scale: T) -> T {
    // At zero tolerance only the maximum loss atoms retain any mass.
    if scale.val() == 0. {
        return if x.val() == y.val() {
            T::zero()
        } else {
            T::from_f64(f64::NEG_INFINITY)
        };
    }
    let (d, unit) = loss_gap(x, y);
    if scale.val() > 1. && rate.val().abs() > 1. {
        d / scale * rate * unit
    } else {
        rate * d / scale * unit
    }
}

impl<T: Real> LossLaw<T> {
    fn new(mut points: Vec<(T, T)>) -> Self {
        points.retain(|&(_, p)| p.val() != 0.);
        let (lo, hi, largest) = points.iter().fold(
            (f64::INFINITY, f64::NEG_INFINITY, 0_f64),
            |(lo, hi, w), &(x, p)| (lo.min(x.val()), hi.max(x.val()), w.max(p.val())),
        );
        let origin = if hi - lo <= lo.abs().max(hi.abs()) * 0.5 {
            lo
        } else {
            0.
        };
        // Bound each summand by one even when MAX / n rounds upwards.
        let unit = largest.max(1.);
        let mass = points.iter().fold(T::zero(), |a, &(_, p)| a + p / unit);
        // Keep the cash and probability factors separate through cancellation.
        // The normalization remains active even when the weights do not sum to one.
        let weight = Wide::from_f64(1.) / unit / mass.val();
        let terms: Vec<_> = points
            .iter()
            .map(|&(x, w)| (weight, [x - origin, w]))
            .collect();
        let mean = T::sum_products(&terms) / (mass / mass.val());
        let points = points
            .into_iter()
            .map(|(x, w)| {
                let loss = x - origin;
                let probability = w / unit / mass;
                // Keep support when a positive relative weight itself underflows.
                let log_probability = if probability.val().is_normal() {
                    probability.ln()
                } else {
                    w.ln() - unit.ln() - mass.ln()
                };
                LossAtom {
                    loss,
                    probability,
                    log_probability,
                }
            })
            .collect();
        Self {
            points,
            origin,
            mean,
        }
    }

    fn diagnostic_sigma(&self) -> T {
        // The variance includes 1e-8. A positive relative probability may
        // underflow even though its square root times the loss is material.
        self.points.iter().fold(T::from_f64(1e-4), |sigma, a| {
            let weight = if a.probability.val().is_normal() {
                a.probability.sqrt()
            } else {
                (a.log_probability * 0.5).exp()
            };
            let (gap, unit) = loss_gap(a.loss, self.mean);
            ql_math::scaled_math::hypot(sigma, weight * gap * unit)
        })
    }

    // Log moment and Esscher tilt with exponent rate / scale. The ambiguity
    // input is risk tolerance, while the spectral report takes risk aversion.
    fn esscher(&self, rate: T, scale: T) -> Esscher<T> {
        use ql_math::ou_moments::{decay_moment2, decay_ratio, log_ratio};
        let mut lo = T::from_f64(f64::INFINITY);
        let mut hi = T::from_f64(f64::NEG_INFINITY);
        for point in &self.points {
            lo = lo.min_val(point.loss);
            hi = hi.max_val(point.loss);
        }
        let extreme = if rate.val() < 0. { lo } else { hi };
        let span = hi.val() * 0.5 - lo.val() * 0.5;
        if rate.val().abs() * span / scale.val() <= 0.125 {
            // With d=L−E[L], z=γd and q=E[(exp(z)−1−z)/γ], the
            // premium is log(1+γq)/γ and the tilted gain is E[d expm1(z)]/(1+γq).
            let mut q = T::zero();
            let mut gain = T::zero();
            for a in &self.points {
                let (d, unit) = loss_gap(a.loss, self.mean);
                let z = tilt_exponent(a.loss, self.mean, rate, scale);
                let weight = a.probability * d * z * unit;
                q += weight * decay_moment2(-z);
                gain += weight * decay_ratio(-z);
            }
            let factor = rate * q / scale;
            let premium = q * log_ratio(factor);
            gain /= T::one() + factor;
            // KL/γ remains representable even when KL itself rounds to zero.
            let cash_penalty = gain - premium;
            return Esscher {
                risk: self.mean + premium + self.origin,
                premium,
                tilted: self.mean + gain + self.origin,
                kl: rate * cash_penalty / scale,
                cash_penalty,
            };
        }
        // Center on the largest tilted mass. Centering on an extremely
        // unlikely maximum loss can erase the entire ambiguity premium.
        let mut top = f64::NEG_INFINITY;
        let mut shift = extreme;
        let mut anchor = 0.;
        let exponent = |x: f64, y: f64| tilt_exponent(x, y, rate.val(), scale.val());
        for a in &self.points {
            let score = a.log_probability.val() + exponent(a.loss.val(), extreme.val());
            if score > top {
                top = score;
                shift = a.loss;
                anchor = a.log_probability.val();
            }
        }
        let mut weights = Vec::with_capacity(self.points.len());
        let mut sum = T::zero();
        let mut correction = T::zero();
        for a in &self.points {
            let x = a.loss;
            if a.log_probability.val() + exponent(x.val(), shift.val()) - anchor < -746. {
                weights.push((T::zero(), T::zero()));
                correction -= a.probability;
                continue;
            }
            let z = tilt_exponent(x, shift, rate, scale);
            let score = a.log_probability + z;
            let w = (score - anchor).exp();
            correction += if z.val() < 0.5 {
                a.probability * z.exp_m1()
            } else {
                score.exp() - a.probability
            };
            weights.push((z, w));
            sum += w;
        }
        let log_z = if correction.val().abs() < 0.5 {
            correction.ln_1p()
        } else {
            sum.ln() + anchor
        };
        let risk = shift + log_z * scale / rate;
        let mut tilted = T::zero();
        let mut kl = T::zero();
        for (a, (z, w)) in self.points.iter().zip(weights) {
            let p = a.probability;
            if w.val() == 0. {
                kl += p;
                continue;
            }
            let q = w / sum;
            tilted += q * a.loss;
            // Relative entropy as a sum of nonnegative q log(q/p) − q + p.
            let r = z - log_z;
            kl += if r.val() < -0.5 {
                p + q * (r - 1.)
            } else {
                q * r * r * decay_moment2(r)
            };
        }
        Esscher {
            risk: risk + self.origin,
            premium: risk - self.mean,
            tilted: tilted + self.origin,
            kl,
            cash_penalty: kl * scale / rate,
        }
    }
}

/// The ambiguity parameter is risk tolerance. At zero tolerance the risk
/// is the worst loss with positive baseline probability. Nonempty scenarios
/// require matching finite, nonnegative weights with positive mass. Invalid
/// combinations return NaN, and valid relative weights are normalized.
#[inline]
pub fn evaluate_follmer_schied_convex_risk_and_diagnostic_expectations<T: Real>(
    s: &FollmerSchiedGennaioliDiagnosticRiskSpec<T>,
) -> FollmerSchiedGennaioliDiagnosticRiskReport<T> {
    let probabilities = &s.baseline_probabilities;
    assert!(!s.scenario_pnl.is_empty() && !probabilities.is_empty());
    if s.scenario_pnl.len() != probabilities.len()
        || s.scenario_pnl.iter().any(|x| !x.all_lanes_finite())
        || probabilities
            .iter()
            .any(|p| !p.all_lanes_finite() || p.val() < 0.)
        || !probabilities.iter().any(|p| p.val() > 0.)
    {
        let nan = T::from_f64(f64::NAN);
        return FollmerSchiedGennaioliDiagnosticRiskReport {
            rational_expected_loss: nan,
            follmer_schied_entropic_risk_measure: nan,
            worst_case_kl_divergence: nan,
            ambiguity_penalty_premium: nan,
            kl_ball_robust_superhedging_bound: nan,
            diagnostic_boom_perceived_risk: nan,
            diagnostic_bust_perceived_risk: nan,
            gennaioli_shleifer_crisis_belief_reversal_spike: nan,
            boom_tail_neglect_bias: nan,
        };
    }
    let points: Vec<_> = s
        .scenario_pnl
        .iter()
        .zip(probabilities)
        .map(|(&x, &p)| (-x, p))
        .collect();
    let law = LossLaw::new(points);
    let theta = s.entropic_ambiguity_theta.abs();
    let r = law.esscher(T::one(), theta);
    let sigma = law.diagnostic_sigma();
    let boom = law.esscher(
        -s.diagnostic_overreaction_theta * s.boom_news_drift_shock.abs(),
        sigma,
    );
    let bust = law.esscher(
        s.diagnostic_overreaction_theta * s.bust_news_drift_shock.abs(),
        sigma,
    );
    // The change in tilted mean is the premium plus the signed entropy penalty.
    let neglect = -(boom.premium + boom.cash_penalty);
    let exp_loss = law.mean + law.origin;
    FollmerSchiedGennaioliDiagnosticRiskReport {
        rational_expected_loss: exp_loss,
        follmer_schied_entropic_risk_measure: r.risk,
        worst_case_kl_divergence: r.kl,
        ambiguity_penalty_premium: r.premium,
        kl_ball_robust_superhedging_bound: r.risk
            + theta * s.kl_divergence_budget_eta.max_val(T::zero()),
        diagnostic_boom_perceived_risk: boom.tilted,
        diagnostic_bust_perceived_risk: bust.tilted,
        gennaioli_shleifer_crisis_belief_reversal_spike: neglect
            + (bust.premium + bust.cash_penalty),
        boom_tail_neglect_bias: neglect,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct FollmerSchiedEntropicSpectralRiskSpec<T: Real = f64> {
    pub ordered_losses: Vec<T>,
    pub entropic_theta: T,
    pub spectral_power_gamma: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FollmerSchiedEntropicSpectralRiskReport<T: Real = f64> {
    pub expected_loss: T,
    pub entropic_convex_risk_measure: T,
    pub worst_case_esscher_expected_loss: T,
    pub relative_entropy_kl_penalty: T,
    pub fenchel_duality_conservation_error: T,
    pub kusuoka_power_spectral_risk_measure: T,
    pub spectral_weights_sum_error: T,
    /// Ratio to the signed mean loss, undefined at zero mean.
    pub spectral_risk_loading_over_mean: T,
}

/// Here θ is risk aversion. The θ=0 limit is the mean loss.
#[inline]
pub fn evaluate_follmer_schied_entropic_and_spectral_risk<T: Real>(
    s: &FollmerSchiedEntropicSpectralRiskSpec<T>,
) -> FollmerSchiedEntropicSpectralRiskReport<T> {
    if s.ordered_losses.is_empty() {
        return FollmerSchiedEntropicSpectralRiskReport {
            expected_loss: T::zero(),
            entropic_convex_risk_measure: T::zero(),
            worst_case_esscher_expected_loss: T::zero(),
            relative_entropy_kl_penalty: T::zero(),
            fenchel_duality_conservation_error: T::zero(),
            kusuoka_power_spectral_risk_measure: T::zero(),
            spectral_weights_sum_error: T::zero(),
            spectral_risk_loading_over_mean: T::zero(),
        };
    }
    let n = T::from_f64(s.ordered_losses.len() as f64);
    let law = LossLaw::new(s.ordered_losses.iter().map(|&x| (x, T::one())).collect());
    let e = law.mean + law.origin;
    let theta = s.entropic_theta.max_val(T::zero());
    let r = law.esscher(theta, T::one());
    // Near the uniform spectrum integrate p^gamma - p, then add the mean.
    // This retains the common 1/n weight and its exact cancellation.
    let relative = (s.spectral_power_gamma.val() - 1.).abs() <= 0.5;
    let mut w_sum = if relative { T::one() } else { T::zero() };
    let mut terms = Vec::with_capacity(law.points.len());
    let mut prev_pow = T::zero();
    for (i, point) in law.points.iter().enumerate() {
        let a = T::from_f64((i + 1) as f64) / n;
        let next_pow = if relative {
            a * ((s.spectral_power_gamma - 1.) * a.ln()).exp_m1()
        } else {
            a.pow(s.spectral_power_gamma)
        };
        let wi = next_pow - prev_pow;
        prev_pow = next_pow;
        terms.push((Wide::from_f64(1.), [wi, point.loss]));
        w_sum += wi;
    }
    let base = if relative { law.mean } else { T::zero() };
    let sp = base + T::sum_products(&terms) + law.origin;
    FollmerSchiedEntropicSpectralRiskReport {
        expected_loss: e,
        entropic_convex_risk_measure: r.risk,
        worst_case_esscher_expected_loss: r.tilted,
        relative_entropy_kl_penalty: r.kl,
        fenchel_duality_conservation_error: (r.risk - (r.tilted - r.cash_penalty)).abs(),
        kusuoka_power_spectral_risk_measure: sp,
        spectral_weights_sum_error: (w_sum - T::one()).abs(),
        spectral_risk_loading_over_mean: if e.val() == 0. {
            T::from_f64(f64::NAN)
        } else {
            sp / e
        },
    }
}

// Acerbi (2002, Journal of Banking & Finance 26(7), "Spectral Measures of Risk:
// A Coherent Representation of Subjective Risk Aversion"), Acerbi & Tasche (2002, JBF 26(7)),
// & McNeil, Frey & Embrechts (2015, Quantitative Risk Management, Ch. 8)
// Coherent Exponential Spectral Risk Measure (SRM) & Cornish-Fisher Tail Distortion Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcerbiTascheExponentialSpectralRiskSpec<T: Real = f64> {
    pub portfolio_expected_return_mu: T,
    pub portfolio_volatility_sigma: T,
    pub return_skewness_gamma1: T,
    pub return_excess_kurtosis_gamma2: T,
    pub cara_spectral_risk_aversion_k: T,
    pub reference_es_confidence_alpha: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcerbiTascheExponentialSpectralRiskReport<T: Real = f64> {
    pub gaussian_expected_shortfall_es: T,
    pub cornish_fisher_tail_var_alpha: T,
    pub exponential_spectral_risk_measure: T,
    pub spectral_tail_aversion_add_on: T,
    pub terminal_spectral_weight_at_one: T,
}

fn terminal_spectral_weight<T: Real>(k: T) -> T {
    if k.val() < 1. {
        T::one() / ql_math::ou_moments::decay_ratio(k)
    } else {
        k / -(-k).exp_m1()
    }
}

// Spectral expectations of z, z²−1 and z³−3z. Integration by parts
// replaces H_m(z) φ(z) with k H_{m−1}(z) φ(z)². Pair ±z, and work
// in k/scale so the quadrature and its derivatives stay in range.
fn exponential_moments<T: Real>(k: T) -> [T; 3] {
    let scale = k.val().max(1.);
    let x = k / scale;
    let mode = 2. * scale.ln();
    // In z² the important interval moves with 2 log k. Outside this
    // window the exponential tilt or the squared density suppresses it.
    let lo = (mode - 18.).max(0.).sqrt();
    let hi = (mode + 58.).sqrt();
    let panels = if scale <= 100. {
        8
    } else if scale <= 1e5 {
        16
    } else {
        24
    };
    let half = (hi - lo) / (2 * panels) as f64;
    let rule = ql_math::quadrature::gauss_legendre(16);
    let order = T::derivative_order();
    let mut low = [[0.; 3]; 3];
    let mut high;
    let moments: &mut [[f64; 3]] = if order > 2 {
        high = vec![[0.; 3]; order + 1];
        &mut high
    } else {
        &mut low
    };
    for i in 0..panels {
        for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
            let z = lo + half * ((2 * i + 1) as f64 + node);
            let q = norm_cdf(-z);
            let pair = half * weight * (scale * norm_pdf(z)).powi(2);
            let mut plus = pair * (-k.val() * q).exp();
            let mut minus = pair * (-k.val() * (1. - q)).exp();
            let diff = -plus * (-k.val() * (1. - 2. * q)).exp_m1();
            for (j, m) in moments.iter_mut().enumerate() {
                let even = plus + minus;
                m[0] += even;
                m[1] += z * if j == 0 { diff } else { plus - minus };
                m[2] += (z * z - 1.) * even;
                plus *= -scale * q;
                minus *= -scale * (1. - q);
            }
        }
    }
    let factor = x * (terminal_spectral_weight(k) / scale);
    std::array::from_fn(|i| {
        if order > 2 {
            let dx = x - x.val();
            let mut jet = T::from_f64(moments[order][i]);
            for j in (1..=order).rev() {
                jet = T::from_f64(moments[j - 1][i]) + (jet / j as f64) * dx;
            }
            return factor * jet;
        }
        factor
            * T::lift_jet2_fn(
                &[x],
                moments[0][i],
                |_| Wide::from_f64(moments[1][i]),
                |_, _| Wide::from_f64(moments[2][i]),
            )
    })
}

fn cornish_fisher_loss<T: Real>([z, h2, h3]: [T; 3], skew: T, kurtosis: T) -> T {
    z - skew * h2 / 6. + kurtosis * h3 / 24. - skew * skew * (h3 * 2. + z) / 36.
}

pub(super) fn cornish_fisher_quantile<T: Real>(z: T, skew: T, kurtosis: T) -> T {
    cornish_fisher_loss([z, z * z - 1., z * (z * z - 3.)], skew, kurtosis)
}

// Conditional averages of H₁,H₂,H₃ above z, divided by the inverse Mills ratio.
pub(super) fn cornish_fisher_es_factor<T: Real>(z: T, skew: T, kurtosis: T) -> T {
    cornish_fisher_loss([T::one(), z, z * z - 1.], skew, kurtosis)
}

/// Integrate the Cornish–Fisher loss quantile under the normalized
/// exponential spectrum, which becomes uniform at zero aversion.
pub fn evaluate_acerbi_tasche_exponential_spectral_risk_measure<T: Real>(
    spec: &AcerbiTascheExponentialSpectralRiskSpec<T>,
) -> AcerbiTascheExponentialSpectralRiskReport<T> {
    let mu = spec.portfolio_expected_return_mu;
    let sig = spec.portfolio_volatility_sigma.max_val(T::zero());
    let skew = spec.return_skewness_gamma1;
    let kurtosis = spec.return_excess_kurtosis_gamma2;
    let k = spec.cara_spectral_risk_aversion_k.max_val(T::zero());
    let alpha = spec
        .reference_es_confidence_alpha
        .max_val(T::from_f64(0.5))
        .min_val(T::from_f64(1_f64.next_down()));
    let z = inv_norm_cdf(alpha);
    let es_factor = norm_pdf(z) / (T::one() - alpha);
    let spectral_factor = cornish_fisher_loss(exponential_moments(k), skew, kurtosis);
    AcerbiTascheExponentialSpectralRiskReport {
        gaussian_expected_shortfall_es: sig.mul_add(es_factor, -mu),
        cornish_fisher_tail_var_alpha: sig.mul_add(cornish_fisher_quantile(z, skew, kurtosis), -mu),
        exponential_spectral_risk_measure: sig.mul_add(spectral_factor, -mu),
        spectral_tail_aversion_add_on: sig * (spectral_factor - es_factor),
        terminal_spectral_weight_at_one: terminal_spectral_weight(k),
    }
}

// Bellini, Klar, Müller & Rosazza Gianin (2014, Insurance: Mathematics and Economics 54,
// "Generalized Quantiles as Risk Measures"), Newey & Powell (1987, Econometrica 55(4)),
// & Holzmann and Klar (2016, Electronic Journal of Statistics 10(2))
// Elicitable Coherent Expectile Risk Measure (EVaR) & Hampel Influence Function Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BelliniContExpectileRiskMeasureSpec<T: Real = f64> {
    pub loss_mean_mu: T,
    pub loss_volatility_sigma: T,
    pub tail_asymmetry_tau: T,
    pub contamination_loss_shock_z: T,
    pub contamination_weight_eps: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BelliniContExpectileRiskMeasureReport<T: Real = f64> {
    pub standardized_gaussian_expectile: T,
    pub coherent_expectile_risk_measure: T,
    pub gaussian_value_at_risk_benchmark: T,
    pub hampel_expectile_influence_function: T,
    pub contaminated_robust_expectile: T,
    pub expectile_to_var_tail_ratio: T,
}

/// Gaussian expectile and first-order point-mass contamination response for
/// 0 < tau < 1. The standardised expectile/quantile ratio tends to 2/pi at the mean.
#[inline]
pub fn evaluate_bellini_cont_expectile_evar_influence_sensitivity<T: Real>(
    spec: &BelliniContExpectileRiskMeasureSpec<T>,
) -> BelliniContExpectileRiskMeasureReport<T> {
    let mu = spec.loss_mean_mu;
    let sig = spec.loss_volatility_sigma;
    let tau = spec.tail_asymmetry_tau;
    let lower_weight = T::one() - tau;
    let z_q = inv_norm_cdf(tau);
    // Balance the two one-sided first moments. The derivative is the expected weight.
    let slope = |e: T| lower_weight * norm_cdf(e) + tau * norm_cdf(-e);
    let e_std = ql_math::brent_solve_ad_analytic(
        |e| (lower_weight - tau) * norm_pdf(e) + e * slope(e),
        |e| (slope(T::from_f64(e)), (1. - 2. * tau.val()) * norm_pdf(e)),
        z_q.val().min(0.),
        z_q.val().max(0.),
        0.,
        128,
    )
    .unwrap_or_else(|_| T::from_f64(f64::NAN));
    let evar = mu + sig * e_std;
    let deviation = spec.contamination_loss_shock_z - evar;
    let weight = if deviation.val() >= 0. {
        tau
    } else {
        lower_weight
    };
    let mass = slope(e_std);
    let denom = if sig.val() == 0. {
        T::one() - weight
    } else {
        mass
    };
    let hampel_if = deviation * (weight / denom);
    let ratio = if z_q.val().abs() < 0.01 {
        // Use the balance equation and (Phi(z) - 1/2) / z around the removable 0/0.
        let z2 = z_q * z_q;
        let integral =
            T::one() - z2 * (T::from_f64(1. / 6.) - z2 * (T::from_f64(1. / 40.) - z2 / 336.));
        norm_pdf(e_std) * (2. * norm_pdf(0.)) * integral / mass
    } else {
        e_std / z_q
    };

    BelliniContExpectileRiskMeasureReport {
        standardized_gaussian_expectile: e_std,
        coherent_expectile_risk_measure: evar,
        gaussian_value_at_risk_benchmark: mu + sig * z_q,
        hampel_expectile_influence_function: hampel_if,
        contaminated_robust_expectile: evar + spec.contamination_weight_eps * hampel_if,
        expectile_to_var_tail_ratio: ratio,
    }
}

/// Specification for the Ahmadi-Javid (2012) / Föllmer–Schied (2002) Entropic Value-at-Risk ($\text{EVaR}_{1-\alpha}$)
/// coherent risk measure under compound Poisson-Gaussian jump losses.
///
/// Reference: Ahmadi-Javid (2012, *Journal of Optimization Theory and Applications* 155(3),
/// "Entropic Value-at-Risk: A New Coherent Risk Measure"), Föllmer & Schied (2002, *Finance & Stochastics* 6(4)).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AhmadiJavidEntropicVarSpec<T: Real> {
    /// Expected diffusive loss $\mu_L$.
    pub mean_diffusive_loss_mu: T,
    /// Diffusive loss standard deviation $\sigma_L$.
    pub diffusive_loss_volatility_sigma: T,
    /// Poisson tail jump intensity $\lambda_J$.
    pub jump_loss_intensity_lambda: T,
    /// Mean jump loss severity $\mu_J$.
    pub mean_jump_loss_mu_j: T,
    /// Jump loss severity standard deviation $\delta_J$.
    pub jump_loss_volatility_delta_j: T,
    /// Tail significance level $\alpha \in (0, 1)$ (e.g. $\alpha = 0.01$ for $99\%$ EVaR).
    pub tail_significance_alpha: T,
}

/// Analytics returned by [`evaluate_ahmadi_javid_follmer_schied_entropic_var_evar`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AhmadiJavidEntropicVarAnalytics<T: Real> {
    /// Pure Gaussian Entropic Value-at-Risk benchmark $\mu_L + \sigma_L \sqrt{-2 \ln \alpha}$.
    pub gaussian_benchmark_evar: T,
    /// Optimal Chernoff / Esscher risk-aversion saddlepoint parameter $z^* > 0$.
    pub optimal_chernoff_saddlepoint_z: T,
    /// Exact Jump-Diffusion Entropic Value-at-Risk $\text{EVaR}_{1-\alpha}(L) = \inf_{z>0} \frac{\psi_L(z) - \ln \alpha}{z}$.
    pub jump_diffusion_entropic_var: T,
    /// Föllmer–Schied worst-case Esscher-tilted jump arrival intensity $\lambda_J^* = \lambda_J e^{\mu_J z^* + \frac{1}{2}\delta_J^2 (z^*)^2}$.
    pub worst_case_tilted_jump_intensity: T,
}

// Log jump MGF, tilted intensity and mean severity.
fn jump_tilt<T: Real>(t: T, lambda: T, mu: T, delta: T) -> (T, T, T) {
    let jump_sd = delta * t;
    let a = t * (mu + delta * (jump_sd * 0.5));
    let tilt = if a.val().abs() > 700. && lambda.val() > 0. {
        (lambda.ln() + a).exp()
    } else {
        lambda * a.exp()
    };
    (a, tilt, mu + delta * jump_sd)
}

fn chernoff_terms<T: Real>(t: T, sigma: T, lambda: T, mu: T, delta: T, q: T) -> (T, T, T) {
    let (a, tilt, d) = jump_tilt(t, lambda, mu, delta);
    let sd = sigma * t;
    let jump_sd = delta * t;
    // 1 + exp(a) (a - 1) = exp(a) a² decay_moment2(a).
    let jump = if a.val().abs() <= 0.5 {
        tilt * a * a * ql_math::ou_moments::decay_moment2(a) + tilt * jump_sd * jump_sd * 0.5 - q
    } else {
        (lambda - q) + tilt * (a + jump_sd * jump_sd * 0.5 - 1.)
    };
    (sd * sd * 0.5 + jump, tilt, d)
}

/// Minimize the Chernoff objective for a compound Poisson–Gaussian loss.
/// The stationarity function is monotone since its derivative is the tilt
/// times the tilted variance. At a maximum atom of sufficient mass the
/// infimum is reached as z tends to infinity. Invalid parameters give NaN.
#[inline]
pub fn evaluate_ahmadi_javid_follmer_schied_entropic_var_evar<T: Real>(
    spec: &AhmadiJavidEntropicVarSpec<T>,
) -> AhmadiJavidEntropicVarAnalytics<T> {
    let mean = spec.mean_diffusive_loss_mu;
    let alpha = spec.tail_significance_alpha;
    let sig = spec.diffusive_loss_volatility_sigma;
    let lambda = spec.jump_loss_intensity_lambda;
    let mu = spec.mean_jump_loss_mu_j;
    let delta = spec.jump_loss_volatility_delta_j;
    let missing = T::from_f64(f64::NAN);
    let valid = alpha.val() > 0. && alpha.val() < 1. && sig.val() >= 0. && sig.val().is_finite();
    let q = if valid { -alpha.ln() } else { missing };
    let gaussian_z = (q * 2.).sqrt();
    let gaussian = mean + sig * gaussian_z;
    let report = |z, value, tilt| AhmadiJavidEntropicVarAnalytics {
        gaussian_benchmark_evar: gaussian,
        optimal_chernoff_saddlepoint_z: z,
        jump_diffusion_entropic_var: value,
        worst_case_tilted_jump_intensity: tilt,
    };
    if !valid
        || [mean, lambda, mu, delta]
            .iter()
            .any(|x| !x.val().is_finite())
        || lambda.val() < 0.
        || delta.val() < 0.
    {
        return report(missing, missing, missing);
    }
    let no_size = delta.val() == 0. && mu.val() == 0.;
    let capped = delta.val() == 0. && mu.val() < 0. && q.val() >= lambda.val();
    if sig.val() == 0. && (lambda.val() == 0. || no_size || capped) {
        return report(
            T::from_f64(f64::INFINITY),
            mean,
            if no_size { lambda } else { T::zero() },
        );
    }
    if lambda.val() == 0. && !lambda.has_nonzero_derivative_lanes() {
        return report(gaussian_z / sig, gaussian, T::zero());
    }

    // Work in relative loss units and keep trial roots off the tape.
    let scale = sig
        .val()
        .max(mu.val().abs().max(delta.val()) * lambda.val().max(1.).sqrt())
        .min(f64::MAX);
    let sigma = sig / scale;
    let mu = mu / scale;
    let delta = delta / scale;
    let residual = |t| {
        let g = chernoff_terms(t, sigma.val(), lambda.val(), mu.val(), delta.val(), q.val()).0;
        if g == f64::INFINITY { f64::MAX } else { g }
    };
    let mut hi = 1.;
    while hi < f64::MAX && residual(hi) < 0. {
        hi = (hi * 2.).min(f64::MAX);
    }
    let Ok(root) = ql_math::brent_solve(residual, 0., hi, 0., 128) else {
        return report(missing, missing, missing);
    };
    let (_, tilt, d) = jump_tilt(root, lambda.val(), mu.val(), delta.val());
    // Scale before squaring when a tiny diffusion resolves a no-jump atom.
    let slope = (sigma.val() * root) * sigma.val()
        + (tilt * d) * (d * root)
        + (tilt * delta.val()) * (delta.val() * root);
    let t = ql_ad::try_ift_lift_1d_iterated(root, slope, |t| {
        chernoff_terms(t, sigma, lambda, mu, delta, q).0
    });
    let Ok(t) = t else {
        return report(missing, missing, missing);
    };
    let (_, tilt, d) = jump_tilt(t, lambda, mu, delta);
    // At stationarity the minimized objective equals the tilted mean.
    let value = mean + ((sigma * t) * sigma + tilt * d) * scale;
    report(t / scale, value, tilt)
}

/// Specification for the Rockafellar & Uryasev (2013, SORMS) / Föllmer & Schied (2016, Ch. 4)
/// Fundamental Risk Quadrangle Mixed-CVaR spectral risk, deviation, and regret engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RockafellarUryasevMixedCvarSpec<T: Real> {
    /// Expected portfolio loss mean $\mu_L$.
    pub mean_loss_mu: T,
    /// Portfolio loss scale / standard deviation $\sigma_L > 0$.
    pub loss_volatility_sigma: T,
    /// Moderate tail confidence level $\alpha_1 \in (0.5, 0.99)$ (e.g. 0.95).
    pub moderate_confidence_alpha1: T,
    /// Extreme tail confidence level $\alpha_2 \in (\alpha_1, 0.999)$ (e.g. 0.99).
    pub extreme_confidence_alpha2: T,
    /// Spectral mixture weight $\lambda_1 \in (0, 1)$ on $\text{CVaR}_{\alpha_1}$ (with $\lambda_2 = 1 - \lambda_1$).
    pub moderate_spectral_weight_lambda1: T,
    /// Excess tail kurtosis amplification $\kappa_{\text{tail}} \ge 0$.
    pub tail_kurtosis_amplification_kappa: T,
}

/// Analytical outputs for the Rockafellar-Uryasev Mixed-CVaR Risk Quadrangle engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RockafellarUryasevMixedCvarAnalytics<T: Real> {
    /// Moderate tail Conditional Value-at-Risk $\text{CVaR}_{\alpha_1}(L)$.
    pub moderate_tail_cvar_alpha1: T,
    /// Extreme tail Conditional Value-at-Risk $\text{CVaR}_{\alpha_2}(L)$.
    pub extreme_tail_cvar_alpha2: T,
    /// Quadrangle Mixed-CVaR Deviation $\mathcal{D}(L) = \mathcal{R}(L - \mathbb{E}\[L\])$.
    pub quadrangle_mixed_deviation: T,
    /// Coherent Mixed-CVaR Spectral Risk $\mathcal{R}(L) = \lambda_1 \text{CVaR}_{\alpha_1} + (1-\lambda_1)\text{CVaR}_{\alpha_2}$.
    pub quadrangle_mixed_cvar_risk: T,
}

/// Mixed CVaR and its deviation about the mean. Integrating a first-order
/// Cornish–Fisher excess-kurtosis adjustment replaces z³−3z by z²−1 in
/// the tail mean. This local approximation assumes zero skew and small
/// kurtosis. Large corrections need not produce a monotone quantile.
#[inline]
pub fn evaluate_rockafellar_uryasev_mixed_cvar_risk_quadrangle<T: Real>(
    spec: &RockafellarUryasevMixedCvarSpec<T>,
) -> RockafellarUryasevMixedCvarAnalytics<T> {
    let sig = spec.loss_volatility_sigma.max_val(T::zero());
    let lam1 = spec
        .moderate_spectral_weight_lambda1
        .max_val(T::zero())
        .min_val(T::one());
    let kap = spec.tail_kurtosis_amplification_kappa.max_val(T::zero());
    let es = |alpha: T| {
        let a = alpha.max_val(T::from_f64(0.5)).min_val(T::from_f64(0.999));
        let z = inv_norm_cdf(a);
        norm_pdf(z) / (T::one() - a) * cornish_fisher_es_factor(z, T::zero(), kap)
    };
    let es1_std = es(spec.moderate_confidence_alpha1);
    let es2_std = es(spec.extreme_confidence_alpha2);
    let cvar1 = spec.mean_loss_mu + sig * es1_std;
    let cvar2 = spec.mean_loss_mu + sig * es2_std;

    let mixed_dev = sig * (lam1 * es1_std + (T::one() - lam1) * es2_std);
    let mixed_risk = spec.mean_loss_mu + mixed_dev;

    RockafellarUryasevMixedCvarAnalytics {
        moderate_tail_cvar_alpha1: cvar1,
        extreme_tail_cvar_alpha2: cvar2,
        quadrangle_mixed_deviation: mixed_dev,
        quadrangle_mixed_cvar_risk: mixed_risk,
    }
}

/// Input specification for the Cont, Deguest & Scandolo (2010, *Quantitative Finance* 10(6))
/// & Kou, Peng & Heyde (2013, *Mathematics of Operations Research* 38(3)) Hampel influence
/// function and tail robustness comparison of VaR, Expected Shortfall, and Median Shortfall ($\text{MS}_\alpha$).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContDeguestScandoloRobustRiskSpec<T: Real> {
    /// Portfolio location loss parameter $\mu_L$ (e.g., $0.012$).
    pub loss_location_mu: T,
    /// Generalized Pareto / heavy-tail scale parameter $s_L > 0$ (e.g., $0.025$).
    pub tail_scale_s: T,
    /// Tail shape. Zero gives an exponential tail, and ES is finite for shapes below one.
    pub tail_index_xi: T,
    /// Tail probability level $p = 1 - \alpha \in (0, 0.10)$ (e.g., $0.025$ for $97.5\%$ ES/MS).
    pub tail_probability_p: T,
    /// Dirac point-mass contamination weight $\varepsilon_{\text{cont}} > 0$ (e.g., $0.002$).
    pub contamination_epsilon: T,
    /// Contaminating loss (e.g., $0.28$).
    pub stress_outlier_loss_z: T,
}

/// Analytics returned by [`evaluate_cont_deguest_scandolo_tail_risk_influence_sensitivity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContDeguestScandoloRobustRiskAnalytics<T: Real> {
    /// Baseline Generalized Pareto Value-at-Risk $\text{VaR}_{1-p}$.
    pub baseline_value_at_risk: T,
    /// Baseline Kou–Peng–Heyde Median Shortfall $\text{MS}_{1-p} = \text{VaR}_{1-p/2}$.
    pub baseline_median_shortfall: T,
    /// Baseline Expected Shortfall $\text{ES}_{1-p}$.
    pub baseline_expected_shortfall: T,
    /// Contamination-perturbed Median Shortfall vs. ES robustness ratio $\text{MS}_{1-p}^{(\varepsilon)} / \text{ES}_{1-p}^{(\varepsilon)}$.
    pub contaminated_median_to_expected_shortfall_ratio: T,
}

/// Cont, Deguest & Scandolo (2010, §4) influence functions in the loss convention.
/// Median shortfall is the quantile at 1 − p/2. Contamination below it lowers the
/// quantile, contamination above it raises it, and an atom at it leaves it unchanged.
#[inline]
pub fn evaluate_cont_deguest_scandolo_tail_risk_influence_sensitivity<T: Real>(
    spec: &ContDeguestScandoloRobustRiskSpec<T>,
) -> ContDeguestScandoloRobustRiskAnalytics<T> {
    let mu = spec.loss_location_mu;
    let s = spec.tail_scale_s;
    let xi = spec.tail_index_xi;
    let p = spec.tail_probability_p;
    let eps = spec.contamination_epsilon;
    let z_out = spec.stress_outlier_loss_z;

    use super::evt_backtesting_and_systemic::{gpd_quantile, gpd_tail};
    let l = -p.ln();
    let (var_p, es_p) = gpd_tail(mu, s, xi, l);
    let half_log = l + std::f64::consts::LN_2;
    let ms_p = gpd_quantile(mu, s, xi, half_log);
    let ms_scale = s * (xi * half_log).exp();
    let if_ms = if z_out.val() < ms_p.val() {
        -ms_scale
    } else if z_out.val() > ms_p.val() {
        ms_scale * (T::from_f64(2.) / p - T::one())
    } else {
        T::zero()
    };
    let if_es = var_p - es_p + (z_out - var_p).max_val(T::zero()) / p;

    let ms_cont = ms_p + eps * if_ms;
    let es_cont = es_p + eps * if_es;
    let rob_ratio = ms_cont / es_cont;

    ContDeguestScandoloRobustRiskAnalytics {
        baseline_value_at_risk: var_p,
        baseline_median_shortfall: ms_p,
        baseline_expected_shortfall: es_p,
        contaminated_median_to_expected_shortfall_ratio: rob_ratio,
    }
}

/// Input specification for the Artzner, Delbaen, Eber & Heath (1999,
/// *Mathematical Finance* 9(3), 203–228, "Coherent Measures of Risk") & Kusuoka
/// (2001) Coherent Multi-Tail Spectral & Generalized Scenario Envelope Risk
/// Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArtznerDelbaenKusuokaCoherentRiskSpec<T: Real> {
    /// Moderate tail Expected Shortfall $\text{ES}_{\alpha_1} > 0$ (e.g., 97.5% ES).
    pub moderate_tail_es_alpha1: T,
    /// Extreme stress tail Expected Shortfall $\text{ES}_{\alpha_2} > \text{ES}_{\alpha_1}$ (e.g., 99.5% ES).
    pub extreme_stress_tail_es_alpha2: T,
    /// Kusuoka spectral measure weight on extreme tail $w_{\text{stress}} \in (0, 1)$.
    pub stress_kusuoka_weight_w: T,
    /// Total variation radius of the two-point spectral mixing law.
    pub scenario_envelope_ambiguity_radius: T,
    /// Cross-desk loss correlation −1 ≤ ρ ≤ 1.
    pub diversification_correlation_rho: T,
}

/// Analytics returned by [`evaluate_artzner_delbaen_kusuoka_coherent_spectral_scenario_envelope`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArtznerDelbaenKusuokaCoherentRiskAnalytics<T: Real> {
    /// Law-invariant Kusuoka spectral mixture Expected Shortfall $\rho_{\text{Kusuoka}}$.
    pub kusuoka_spectral_mixture_es: T,
    /// Dual scenario-envelope worst-case uplift $\Delta\rho_{\text{scenario}}$.
    pub dual_scenario_envelope_uplift: T,
    /// Coherent subadditivity diversification benefit relative to standalone sum.
    pub subadditivity_diversification_benefit: T,
    /// Total diversified Artzner–Delbaen–Kusuoka coherent risk capital.
    pub total_coherent_kusuoka_risk_capital: T,
}

/// Kusuoka mixture of two ES levels. Within the total variation ball
/// shift as much probability as possible to the larger ES. On a tie
/// retain the supplied weights. Treat the inputs as sums of standalone
/// ES for two equal, centered, jointly elliptical desks. Their combined
/// risk scales by √((1+ρ)/2), zero at a perfect hedge.
pub fn evaluate_artzner_delbaen_kusuoka_coherent_spectral_scenario_envelope<T: Real>(
    spec: &ArtznerDelbaenKusuokaCoherentRiskSpec<T>,
) -> ArtznerDelbaenKusuokaCoherentRiskAnalytics<T> {
    let a = spec.moderate_tail_es_alpha1;
    let b = spec.extreme_stress_tail_es_alpha2;
    let w = spec
        .stress_kusuoka_weight_w
        .max_val(T::zero())
        .min_val(T::one());
    let delta = spec.scenario_envelope_ambiguity_radius.max_val(T::zero());
    let rho = spec
        .diversification_correlation_rho
        .max_val(-T::one())
        .min_val(T::one());
    let base = (T::one() - w) * a + w * b;
    let uplift = if b.val() > a.val() {
        delta.min_val(T::one() - w) * (b - a)
    } else if b.val() < a.val() {
        delta.min_val(w) * (a - b)
    } else {
        T::zero()
    };
    let standalone = base + uplift;
    let factor = if rho.val() == -1. {
        T::zero()
    } else {
        ((T::one() + rho) * 0.5).sqrt()
    };
    ArtznerDelbaenKusuokaCoherentRiskAnalytics {
        kusuoka_spectral_mixture_es: base,
        dual_scenario_envelope_uplift: uplift,
        subadditivity_diversification_benefit: standalone
            * ((T::one() - rho) * 0.5 / (T::one() + factor)),
        total_coherent_kusuoka_risk_capital: standalone * factor,
    }
}

/// Specification for the Cherny & Madan (2009, *Review of Financial Studies*
/// 22(7), 2571–2606) `MINMAXVAR` concave distortion acceptability index and
/// conic bid-ask capital charge.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChernyMadanAcceptabilityIndexSpec<T: Real> {
    /// Expected portfolio excess cashflow $\mu_X$ (e.g., `14.5`).
    pub expected_excess_pnl: T,
    /// Portfolio standard deviation $\sigma_X$ (e.g., `22.0`).
    pub pnl_volatility: T,
    /// Signed P&L skewness (e.g., `-0.65`).
    pub downside_skewness: T,
    /// Excess kurtosis (e.g., `2.4`).
    pub excess_kurtosis: T,
    /// Nonnegative MINMAXVAR stress parameter γ (e.g., `0.48`).
    pub minmaxvar_stress_gamma: T,
}

/// Analytics returned by [`evaluate_cherny_madan_minmaxvar_acceptability_index`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChernyMadanAcceptabilityIndexAnalytics<T: Real> {
    /// `MINMAXVAR` distortion risk shift multiplier $m(\gamma_{\text{conic}})$.
    pub distortion_shift_multiplier: T,
    /// Conic distorted floor valuation (bid price / acceptability floor).
    pub conic_acceptability_floor: T,
    /// Cherny–Madan acceptability index, in [0, +∞].
    pub cherny_madan_acceptability_index: T,
    /// Conic bid-ask prudence spread $2(\mu_X - \text{Bid}_{\text{conic}})$.
    pub conic_bid_ask_spread: T,
}

// Outer roots z² = skew·z + d for a standardized moment-matched
// law on {low,0,high}. At d=1 the central mass vanishes.
pub(super) fn moment_support<T: Real>(skew: T, d: T) -> (T, T) {
    let half = skew * 0.5;
    let root = ql_math::scaled_math::hypot(half, d.sqrt());
    if half.val() >= 0. {
        (-d / (half + root), half + root)
    } else {
        (half - root, d / (root - half))
    }
}

// Drop in standardized mean from distorting the two CDF jumps.
fn minmaxvar_shift<T: Real>(low: T, high: T, gamma: T) -> T {
    let c = gamma + 1.;
    let excess = |p: T, q: T| {
        // Ψ(p)−p, retaining the zero-stress limit and its derivatives.
        let log_p = if p.val() < 0.5 { p.ln() } else { (-q).ln_1p() };
        let log_q = if q.val() < 0.5 { q.ln() } else { (-p).ln_1p() };
        let diff = if gamma.val() < 0.5 {
            let change = p * (-log_p * gamma / c).exp_m1();
            gamma * log_q + c * (-change / q).ln_1p()
        } else {
            c * (-(log_p / c).exp_m1()).ln() - log_q
        };
        -q * diff.exp_m1()
    };
    let mass = T::one() / (high - low);
    let p = -mass / low;
    let q = mass / high;
    high * excess(T::one() - q, q) - low * excess(p, T::one() - p)
}

/// Match the four P&L moments with standardized outcomes l, 0, u where
/// l+u=skew, −lu=d=3+excess−skew². The central probability is 1−1/d.
/// A nonconstant P&L with infeasible moments (d<1) returns NaNs.
///
/// Distort the CDF by Cherny–Madan MINMAXVAR, Ψ(p)=1−(1−p^(1/c))^c,
/// c=1+γ. The index is the largest γ≥0 with nonnegative bid, independent
/// of the displayed stress. Use zero for negative mean and +∞ for
/// nonnegative cash flows. A failed index solve gives NaN. The spread
/// diagnostic reflects the bid discount symmetrically around the mean.
pub fn evaluate_cherny_madan_minmaxvar_acceptability_index<T: Real>(
    spec: &ChernyMadanAcceptabilityIndexSpec<T>,
) -> ChernyMadanAcceptabilityIndexAnalytics<T> {
    use ql_ad::{Dual2, Jet1};
    let mu = spec.expected_excess_pnl;
    let sigma = spec.pnl_volatility;
    let skew = spec.downside_skewness;
    let d = spec.excess_kurtosis + 3. - skew * skew;
    let gamma = spec.minmaxvar_stress_gamma.max_val(T::zero());
    let nan = T::from_f64(f64::NAN);
    let inf = T::from_f64(f64::INFINITY);
    let (shift, index) = if sigma.val() == 0. {
        (T::zero(), if mu.val() < 0. { T::zero() } else { inf })
    } else if d.val() < 1. {
        (nan, nan)
    } else {
        let (low, high) = moment_support(skew, d);
        let index = if mu.val() + sigma.val() * low.val() >= 0. {
            inf
        } else if mu.val() <= 0. {
            T::zero()
        } else {
            let target = mu / sigma;
            // By γ=1024 even a smallest positive f64 probability
            // distorts to one within double precision.
            ql_math::brent_solve_ad_analytic(
                |g| minmaxvar_shift(low, high, g) - target,
                |g| {
                    let slope = minmaxvar_shift(
                        Jet1::<T>::constant(low),
                        Jet1::constant(high),
                        Jet1::variable(T::from_f64(g)),
                    );
                    let curvature = minmaxvar_shift(
                        Dual2::from_value(low.val()),
                        Dual2::from_value(high.val()),
                        Dual2::<1>::variable(g, 0),
                    );
                    (slope.dv, curvature.d2[0][0])
                },
                0.,
                1024.,
                0.,
                160,
            )
            .unwrap_or(nan)
        };
        (minmaxvar_shift(low, high, gamma), index)
    };
    let charge = sigma * shift;
    ChernyMadanAcceptabilityIndexAnalytics {
        distortion_shift_multiplier: shift,
        conic_acceptability_floor: mu - charge,
        cherny_madan_acceptability_index: index,
        conic_bid_ask_spread: charge * 2.,
    }
}

/// Föllmer & Knispel (2011, *Stochastics and Dynamics* 11, 333–351)
/// motivate the comparison of robust convex and coherent entropic risk.
/// $$e_\theta(X) = \sup_{Q \in \mathcal{Q}} \left\{ \frac{1}{\theta} \ln \mathbb{E}_Q[e^{-\theta X}] - c(Q) \right\}.$$
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FollmerKnispelCoherentEntropicRiskSpec<T: Real> {
    /// Baseline expected portfolio gain $\mu_0$ (e.g., `8.5`).
    pub baseline_expected_gain: T,
    /// Baseline portfolio volatility $\sigma_0$ (e.g., `16.0`).
    pub baseline_volatility: T,
    /// Entropic risk-aversion parameter $\theta > 0$ (e.g., `0.14`).
    pub entropic_theta: T,
    /// Knightian drift ambiguity radius $\Delta_\mu \ge 0$ (e.g., `2.4`).
    pub drift_ambiguity_radius: T,
    /// Knightian variance ambiguity multiplier $\zeta_\sigma > 0$ (e.g., `0.35`).
    pub variance_ambiguity_spread: T,
}

/// Analytics returned by [`evaluate_follmer_knispel_coherent_entropic_ambiguity_risk`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FollmerKnispelCoherentEntropicRiskAnalytics<T: Real> {
    /// Classical single-prior entropic risk measure $e_{\theta,0}(X) = -\mu_0 + \frac{1}{2}\theta \sigma_0^2$.
    pub single_prior_entropic_risk: T,
    /// Robust convex entropic risk measure under drift and variance ambiguity.
    pub ambiguity_adjusted_entropic_risk: T,
    /// Coherent positive-homogeneous hull $\rho^{\text{coh}}(X) = \inf_{\gamma > 0} \gamma e_\theta(X/\gamma)$.
    pub coherent_entropic_hull_capital: T,
    /// Model-ambiguity capital surcharge over single-prior entropic risk.
    pub model_ambiguity_surcharge: T,
}

/// Worst case over a Gaussian ambiguity set with mean gain down to μ−Δ
/// and variance up to σ²(1+ζ). The stated homogeneous hull has no extra
/// entropy budget. Its scaled variance loading tends to zero as the
/// scale tends to infinity, leaving only the worst mean loss.
#[inline]
pub fn evaluate_follmer_knispel_coherent_entropic_ambiguity_risk<T: Real>(
    spec: &FollmerKnispelCoherentEntropicRiskSpec<T>,
) -> FollmerKnispelCoherentEntropicRiskAnalytics<T> {
    let loss = -spec.baseline_expected_gain;
    let sigma = spec.baseline_volatility.max_val(T::zero());
    let theta = spec.entropic_theta.max_val(T::zero());
    let drift = spec.drift_ambiguity_radius.max_val(T::zero());
    let spread = spec.variance_ambiguity_spread.max_val(T::zero());
    let premium = T::sum_products(&[(ql_ad::ScaledJetCoeff::from_f64(0.5), [theta, sigma, sigma])]);
    let worst_mean = loss + drift;
    FollmerKnispelCoherentEntropicRiskAnalytics {
        single_prior_entropic_risk: loss + premium,
        ambiguity_adjusted_entropic_risk: worst_mean + premium * (T::one() + spread),
        coherent_entropic_hull_capital: worst_mean,
        model_ambiguity_surcharge: drift + premium * spread,
    }
}

/// Inputs for asymmetric quadratic scoring and the corresponding loss
/// expectile. See Bellini & Bignozzi (2015, *Quantitative Finance* 15, 725–733).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BelliniBignozziExpectileRiskSpec<S> {
    /// Portfolio expected loss mean `mu_loss` (% of NAV, e.g. 0.45).
    pub portfolio_loss_mean_pct: S,
    /// Portfolio loss volatility `sigma_loss` (% of NAV, e.g. 2.15).
    pub portfolio_loss_vol_pct: S,
    /// Tail asymmetry / right-skewness of losses `skew_loss` (e.g. 0.62).
    pub loss_tail_skewness: S,
    /// Coherent expectile level 1/2 ≤ τ < 1 (e.g. 0.96).
    pub expectile_confidence_level: S,
    /// Candidate forecast risk number `r_forecast` (% of NAV, e.g. 4.10).
    pub candidate_risk_forecast_pct: S,
}

/// Output metrics for [`evaluate_bellini_bignozzi_elicitable_expectile_risk`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BelliniBignozziExpectileRiskMetrics<S> {
    /// Coherent expectile risk measure `e_tau(L)` (% of NAV).
    pub coherent_expectile_risk_pct: S,
    /// Implied ratio E[(e−L)₊] / E[(L−e)₊] = τ/(1−τ) for a nonconstant loss.
    pub implied_omega_loss_gain_ratio: S,
    /// Expected asymmetric squared forecast error in percentage points squared.
    pub asymmetric_expectile_score_loss: S,
    /// Forecast calibration gap `r_forecast - e_tau(L)` (% of NAV).
    pub forecast_calibration_gap_pct: S,
}

/// Three moments do not specify a distribution. Use a two-point law
/// matching them exactly. Its standardized outcomes satisfy z²=1+skew·z
/// with probabilities 1/(1+z²). A zero volatility gives a constant loss.
/// At each forecast tie use the midpoint curvature of the two score branches.
pub fn evaluate_bellini_bignozzi_elicitable_expectile_risk<S: Real>(
    spec: &BelliniBignozziExpectileRiskSpec<S>,
) -> BelliniBignozziExpectileRiskMetrics<S> {
    use ql_math::scaled_math::hypot;
    let mu = spec.portfolio_loss_mean_pct;
    let sig = spec.portfolio_loss_vol_pct;
    let tau = spec.expectile_confidence_level;
    let forecast = spec.candidate_risk_forecast_pct;
    let (low, high) = moment_support(spec.loss_tail_skewness, S::one());
    let z = (tau * 2. - S::one()) / ((S::one() - tau) * high - tau * low);
    let score = |x: S| {
        let scale = hypot(x, S::one());
        let residual = sig * (x / scale) - (forecast - mu) / scale;
        let weight = if residual.val() > 0. {
            tau
        } else if residual.val() < 0. {
            S::one() - tau
        } else {
            S::from_f64(0.5)
        };
        weight * residual * residual
    };
    BelliniBignozziExpectileRiskMetrics {
        coherent_expectile_risk_pct: mu + sig * z,
        implied_omega_loss_gain_ratio: tau / (S::one() - tau),
        asymmetric_expectile_score_loss: score(low) + score(high),
        forecast_calibration_gap_pct: (forecast - mu) - sig * z,
    }
}

/// Compare Wang’s proportional-hazards transform (1995), u^(1/γ),
/// with the normal shift (2000), Φ(Φ⁻¹(u)+λ).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WangDistortionRiskSpec<S> {
    /// Portfolio expected loss mean `mu_loss` (% of NAV, e.g. 0.85).
    pub loss_mean_pct: S,
    /// Portfolio loss volatility `sigma_loss` (% of NAV, e.g. 2.40).
    pub loss_volatility_pct: S,
    /// Wang normal distortion shift parameter `lambda_wang > 0` (market price of risk, e.g. 0.45).
    pub wang_distortion_lambda: S,
    /// Proportional-hazard exponent `gamma_ph >= 1` (`1.0` = undistorted, e.g. 1.38).
    pub proportional_hazard_gamma: S,
    /// Pareto / heavy-tail thickness parameter `xi_tail` in (0, 0.45) (e.g. 0.16).
    pub tail_heaviness_xi: S,
}

/// Output metrics for [`evaluate_wang_proportional_hazard_distortion_risk`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WangDistortionRiskMetrics<S> {
    /// Wang normal-transform distorted risk measure (% of NAV).
    pub wang_normal_distortion_risk_pct: S,
    /// Proportional-hazard distorted risk measure (% of NAV).
    pub proportional_hazard_risk_pct: S,
    /// Implied coherent distortion safety loading over expected loss (% of NAV).
    pub distortion_safety_loading_pct: S,
    /// Inflation of a 1% tail probability under the equal blend of the two distortions.
    pub decile_tail_weight_multiplier: S,
}

/// The Wang shift uses normal losses. Proportional hazards uses a
/// shifted GPD with the same mean and standard deviation and shape ξ.
/// Raising survival to 1/γ multiplies both GPD scale and shape by γ.
/// Its mean is infinite for γξ ≥ 1 unless the loss is constant.
/// The safety loading averages the two individual loadings.
pub fn evaluate_wang_proportional_hazard_distortion_risk<S: Real>(
    spec: &WangDistortionRiskSpec<S>,
) -> WangDistortionRiskMetrics<S> {
    let mu = spec.loss_mean_pct;
    let sig = spec.loss_volatility_pct.max_val(S::zero());
    let lam = spec.wang_distortion_lambda.max_val(S::zero());
    let gamma = spec.proportional_hazard_gamma.max_val(S::one());
    let xi = spec
        .tail_heaviness_xi
        .max_val(S::zero())
        .min_val(S::from_f64(0.45));
    let wang = lam * sig;
    let remaining = S::one() - gamma * xi;
    let ph = if remaining.val() > 0. {
        sig * (S::one() - xi * 2.).sqrt() * (gamma - 1.) / remaining
    } else if sig.val() == 0. {
        S::zero()
    } else {
        S::from_f64(f64::INFINITY)
    };
    let wang_normal_distortion_risk_pct = mu + wang;
    let proportional_hazard_risk_pct = mu + ph;
    let distortion_safety_loading_pct = wang * 0.5 + ph * 0.5;
    let log100 = 100_f64.ln();
    let wang_tail = norm_cdf(S::from_f64(inv_norm_cdf(0.01)) + lam);
    let ph_tail = (-S::from_f64(log100) / gamma).exp();
    let decile_tail_weight_multiplier = (wang_tail + ph_tail) * 50.;
    WangDistortionRiskMetrics {
        wang_normal_distortion_risk_pct,
        proportional_hazard_risk_pct,
        distortion_safety_loading_pct,
        decile_tail_weight_multiplier,
    }
}

/// Specification for the Kusuoka (2001) spectral law-invariant coherent risk
/// representation $\rho_\mu(X) = \int_0^1 \text{AVaR}_\alpha(X)\,d\mu(\alpha)$
/// (*Advances in Mathematical Economics* 3, 83–95).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KusuokaSpectralRiskSpec<S: Real> {
    /// Expected portfolio return $\mu_p$.
    pub portfolio_expected_return: S,
    /// Portfolio return volatility $\sigma_p > 0$.
    pub portfolio_volatility: S,
    /// Portfolio return skewness $\gamma_3$.
    pub portfolio_skewness: S,
    /// Weight $w_1 \in (0, 1)$ on moderate tail confidence $\alpha_1 = 0.90$.
    pub weight_alpha_90: S,
    /// Weight $w_2 \in (0, 1)$ on deep tail confidence $\alpha_2 = 0.975$ (with $w_3 = 1 - w_1 - w_2$ on $\alpha_3 = 0.99$).
    pub weight_alpha_975: S,
}

/// Output metrics for the Kusuoka (2001) law-invariant coherent spectral risk functional.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KusuokaSpectralRiskMetrics<S: Real> {
    /// Baseline $\text{AVaR}_{0.95}$ risk measure.
    pub baseline_avar_95: S,
    /// Kusuoka-weighted coherent spectral risk measure $\rho_\mu$.
    pub kusuoka_spectral_risk: S,
    /// Skewness tail-amplification adjustment in $\rho_\mu$.
    pub skewness_spectral_penalty: S,
    /// Effective risk-aversion spectral multiplier over $\sigma_p$.
    pub effective_spectral_vol_multiplier: S,
}

/// Evaluates the Kusuoka (2001) law-invariant coherent spectral risk representation.
#[inline]
pub fn evaluate_kusuoka_spectral_law_invariant_coherent_risk<S: Real>(
    spec: &KusuokaSpectralRiskSpec<S>,
) -> KusuokaSpectralRiskMetrics<S> {
    let w1 = spec.weight_alpha_90;
    let w2 = spec.weight_alpha_975;
    let w3 = S::one() - w1 - w2;
    let mut eff_mult = S::zero();
    let mut skew_mult = S::zero();
    for (weight, confidence) in [(w1, 0.90), (w2, 0.975), (w3, 0.99)] {
        let z = inv_norm_cdf(confidence);
        let es = norm_pdf(z) / (1. - confidence);
        eff_mult += weight * es;
        // The integral of (z²−1) φ(z) over the upper tail is z_alpha φ(z_alpha).
        skew_mult += weight * (es * z / 6.);
    }
    let avar_95 = super::empirical_and_drawdown::gaussian_expected_shortfall(
        spec.portfolio_expected_return,
        spec.portfolio_volatility,
        0.95,
    );
    let skew_penalty = -spec.portfolio_skewness * spec.portfolio_volatility * skew_mult;

    let kusuoka_risk =
        -spec.portfolio_expected_return + spec.portfolio_volatility * eff_mult + skew_penalty;

    KusuokaSpectralRiskMetrics {
        baseline_avar_95: avar_95,
        kusuoka_spectral_risk: kusuoka_risk,
        skewness_spectral_penalty: skew_penalty,
        effective_spectral_vol_multiplier: eff_mult,
    }
}

/// Inputs for the [Dowd & Cotter exponential spectrum](https://arxiv.org/abs/1103.5409)
/// $\phi(p) = \frac{k e^{-k(1-p)}}{1 - e^{-k}}$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DowdBlakeCairnsSpectralSpec<S: Real> {
    /// Portfolio expected return $\mu_p$.
    pub portfolio_expected_return: S,
    /// Portfolio return volatility $\sigma_p > 0$.
    pub portfolio_volatility: S,
    /// Portfolio excess kurtosis $\kappa_4 \ge 0$.
    pub portfolio_excess_kurtosis: S,
    /// Exponential risk-aversion coefficient $k_{\text{exp}} > 0$.
    pub exponential_risk_aversion_k: S,
    /// Horizon $T > 0$ (years).
    pub horizon_years: S,
}

/// Gaussian spectral risk with a horizon-specific excess-kurtosis adjustment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DowdBlakeCairnsSpectralMetrics<S: Real> {
    /// Spectral weight at the $99\%$ tail quantile $\phi(0.99)$.
    pub spectral_weight_at_99: S,
    /// Gaussian baseline exponential spectral risk measure.
    pub gaussian_exponential_srm: S,
    /// Signed Cornish–Fisher correction for excess kurtosis at the supplied horizon.
    pub kurtosis_spectral_surcharge: S,
    /// Total exponential spectral risk including the signed adjustment.
    pub total_exponential_spectral_risk: S,
}

/// Integrate the Gaussian loss quantile and its first-order kurtosis correction.
#[inline]
pub fn evaluate_dowd_blake_cairns_exponential_spectral_risk<S: Real>(
    spec: &DowdBlakeCairnsSpectralSpec<S>,
) -> DowdBlakeCairnsSpectralMetrics<S> {
    let k = spec.exponential_risk_aversion_k.max_val(S::zero());
    let t = spec.horizon_years.max_val(S::zero());
    let sig_t = spec.portfolio_volatility.max_val(S::zero()) * t.sqrt();
    let mu_t = spec.portfolio_expected_return * t;
    let phi_99 = terminal_spectral_weight(k) * (-k * 0.01).exp();
    let [z, _, h3] = exponential_moments(k);
    let gauss_srm = -mu_t + sig_t * z;
    let kurt_surcharge = spec.portfolio_excess_kurtosis * sig_t * h3 / 24.;
    let total_srm = gauss_srm + kurt_surcharge;

    DowdBlakeCairnsSpectralMetrics {
        spectral_weight_at_99: phi_99,
        gaussian_exponential_srm: gauss_srm,
        kurtosis_spectral_surcharge: kurt_surcharge,
        total_exponential_spectral_risk: total_srm,
    }
}

/// Input specification for the Kou, Peng & Heyde (2013) Median Shortfall (MS)
/// robust external risk measure and Lévy-Prokhorov tail robustness model.
///
/// Reference: Kou, S., Peng, X., & Heyde, C. C. (2013), "External Risk
/// Measures and Basel Accords," *Mathematics of Operations Research*
/// 38(3), 393–417.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KouPengHeydeMedianShortfallSpec<S> {
    /// Expected portfolio return $\mu$ (annualized decimal).
    pub expected_return: S,
    /// Portfolio return volatility $\sigma > 0$ (annualized decimal).
    pub portfolio_volatility: S,
    /// Pareto / Fréchet heavy-tail index $\xi \in (0, 0.8)$.
    pub heavy_tail_index_xi: S,
    /// Regulatory tail confidence level $\alpha \in (0.90, 0.999)$.
    pub confidence_level_alpha: S,
    /// Holding horizon $T$ (years).
    pub horizon_years: S,
}

/// Analytical outputs from [`evaluate_kou_peng_heyde_external_risk_measure`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KouPengHeydeMedianShortfallMetrics<S> {
    /// Effective Median Shortfall quantile level $q_{\text{MS}} = (1 + \alpha) / 2$.
    pub median_shortfall_quantile_level: S,
    /// Baseline Gaussian Median Shortfall $\text{MS}_{\text{Gauss}}(\alpha)$.
    pub gaussian_median_shortfall: S,
    /// Heavy-tailed Median Shortfall $\text{MS}_{\text{heavy}}(\alpha)$.
    pub heavy_tail_median_shortfall: S,
    /// Non-robust Expected Shortfall tail-inflation surcharge over Median Shortfall.
    pub expected_shortfall_instability_surcharge: S,
}

/// Compare the normal conditional median with a generalized Pareto tail
/// above the normal α-quantile. Choose its scale to match densities at
/// the join. The supplied drift and volatility parameterize the Gaussian
/// body. The excess mean exists for ξ < 1 and variance only for ξ < 1/2.
/// The compatibility range caps ξ at 0.85 and includes its exponential limit.
#[inline]
pub fn evaluate_kou_peng_heyde_external_risk_measure<S: Real>(
    spec: &KouPengHeydeMedianShortfallSpec<S>,
) -> KouPengHeydeMedianShortfallMetrics<S> {
    let sig = spec.portfolio_volatility.max_val(S::zero());
    let xi = spec
        .heavy_tail_index_xi
        .max_val(S::zero())
        .min_val(S::from_f64(0.85));
    let alpha = spec
        .confidence_level_alpha
        .max_val(S::from_f64(0.80))
        .min_val(S::from_f64(0.999));
    let t = spec.horizon_years.max_val(S::zero());
    let q_ms = (S::one() + alpha) * 0.5;
    let location = -spec.expected_return * t;
    let scale = if t.val() == 0. {
        S::zero()
    } else {
        sig * t.sqrt()
    };
    let z = inv_norm_cdf(alpha);
    let beta = scale * ql_math::normal_mills_ratio_ad(z);
    let median_excess = super::evt_backtesting_and_systemic::gpd_quantile(
        S::zero(),
        beta,
        xi,
        S::from_f64(std::f64::consts::LN_2),
    );
    KouPengHeydeMedianShortfallMetrics {
        median_shortfall_quantile_level: q_ms,
        gaussian_median_shortfall: location + scale * inv_norm_cdf(q_ms),
        heavy_tail_median_shortfall: location + scale * z + median_excess,
        expected_shortfall_instability_surcharge: beta / (S::one() - xi) - median_excess,
    }
}

/// Input specification for the Artzner, Delbaen, Eber, Heath & Ku (2007)
/// time-consistent multiperiod coherent risk measure via backward Bellman
/// recursion.
///
/// Reference: Artzner, P., Delbaen, F., Eber, J.-M., Heath, D., & Ku, H. (2007),
/// "Coherent Multiperiod Risk Adjusted Values and Bellman's Principle,"
/// *Annals of Operations Research* 152(1), 5-22.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArtznerMultiperiodCoherentRiskSpec<S> {
    /// Single-period expected portfolio return $\mu_1$.
    pub period_expected_return: S,
    /// Baseline period volatility $\sigma_1 > 0$.
    pub baseline_period_volatility: S,
    /// Stressed-regime period volatility $\sigma_{\text{stress}} > \sigma_1$.
    pub stressed_period_volatility: S,
    /// Ambiguity-set worst-case transition weight $q_{\text{stress}} \in (0, 1)$ on the stressed state.
    pub worst_case_stress_weight: S,
    /// Conditional tail risk aversion multiplier $m_{\text{tail}} > 1$.
    pub tail_risk_multiplier: S,
}

/// Analytical outputs from [`evaluate_artzner_delbaen_eber_heath_ku_multiperiod_coherent_risk`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArtznerMultiperiodCoherentRiskMetrics<S> {
    /// Period-2 conditional coherent risk in the normal state $\rho_1^{\text{normal}}$.
    pub normal_state_conditional_risk: S,
    /// Period-2 conditional coherent risk in the stressed state $\rho_1^{\text{stress}}$.
    pub stressed_state_conditional_risk: S,
    /// Time-consistent two-period Bellman dynamic risk $\rho_{0,2}^{\text{Bellman}}$.
    pub bellman_time_consistent_risk: S,
    /// Signed difference from the moment-matched static comparison.
    pub dynamic_time_consistency_surcharge: S,
}

/// Two-step Bellman scenario. The first period has baseline risk and
/// an independent transition selects the second period's volatility.
/// Use the supplied worst-case transition probability and the same
/// conditional tail multiplier in both periods. Compare to one application
/// of the multiplier to the total standard deviation under that transition.
/// The static comparator matches moments and can exceed the nested risk.
pub fn evaluate_artzner_delbaen_eber_heath_ku_multiperiod_coherent_risk<S: Real>(
    spec: &ArtznerMultiperiodCoherentRiskSpec<S>,
) -> ArtznerMultiperiodCoherentRiskMetrics<S> {
    let mu = spec.period_expected_return;
    let n = spec.baseline_period_volatility.max_val(S::zero());
    let s = spec.stressed_period_volatility.max_val(n);
    let q = spec
        .worst_case_stress_weight
        .max_val(S::zero())
        .min_val(S::one());
    let m = spec.tail_risk_multiplier;
    let normal = m * n - mu;
    let stress = m * s - mu;
    let next = (S::one() - q) * n + q * s;
    let vol = super::empirical_and_drawdown::weighted_norm([(S::from_f64(2.) - q, n), (q, s)]);
    ArtznerMultiperiodCoherentRiskMetrics {
        normal_state_conditional_risk: normal,
        stressed_state_conditional_risk: stress,
        bellman_time_consistent_risk: normal + (S::one() - q) * normal + q * stress,
        dynamic_time_consistency_surcharge: m * (n + next - vol),
    }
}

/// Input specification for the Rockafellar, Uryasev & Zabarankin (2006) generalized
/// deviation and CVaR-deviation CAPM model (`evaluate_rockafellar_uryasev_zabarankin_generalized_deviation_capm`).
///
/// Reference: Rockafellar, R. T., Uryasev, S., & Zabarankin, M. (2006), "Generalized deviations
/// in risk analysis," *Finance and Stochastics* 10(1), 51–74.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RockafellarUryasevZabarankinDeviationSpec<S: Real> {
    /// Asset return volatility $\sigma_i > 0$ (annualized decimal, e.g., `0.22`).
    pub asset_volatility: S,
    /// Market portfolio volatility $\sigma_M > 0$ (annualized decimal, e.g., `0.16`).
    pub market_volatility: S,
    /// Linear correlation $\rho_{i,M} \in (-0.95, 0.95)$ between asset and market (e.g., `0.65`).
    pub market_correlation: S,
    /// Standardized downside co-skewness `ξ = −E[XM²]` (e.g., `0.28`).
    pub downside_tail_asymmetry: S,
    /// Signed market excess return (annualized decimal, e.g., `0.065`).
    pub market_risk_premium: S,
}

/// Output metrics for [`evaluate_rockafellar_uryasev_zabarankin_generalized_deviation_capm`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RockafellarUryasevZabarankinDeviationMetrics<S: Real> {
    /// Portfolio CVaR-deviation $\mathcal{D}_\alpha(R_i) = \text{CVaR}_\alpha(R_i - \mathbb{E}\[R_i\])$.
    pub asset_cvar_deviation: S,
    /// Standard symmetric CAPM beta $\beta_i^{\text{sym}} = \rho_{i,M} \sigma_i / \sigma_M$.
    pub symmetric_capm_beta: S,
    /// Generalized CVaR-deviation beta $\beta_i^{\mathcal{D}}$ accounting for lower-tail co-movement.
    pub generalized_deviation_beta: S,
    /// Generalized deviation CAPM required excess return $\beta_i^{\mathcal{D}} (\mu_M - r_f)$.
    pub required_deviation_excess_return: S,
}

/// Local 95% CVaR-deviation CAPM. For independent standard normals M,E
/// model the standardized asset return as
/// X=ρM−ξ(M²−1)/2+√(1−ρ²−ξ²/2) E. The market-tail conditional means
/// give the deviation beta. Standalone CVaR uses the first-order
/// Cornish–Fisher correction with asset skew −3ρ²ξ.
///
/// The perturbation is local around ξ=0. Outside ρ²+ξ²/2 ≤ 1 the
/// formulas are only an extrapolation. A zero market volatility leaves
/// the betas undefined and uses IEEE division.
pub fn evaluate_rockafellar_uryasev_zabarankin_generalized_deviation_capm<S: Real>(
    spec: &RockafellarUryasevZabarankinDeviationSpec<S>,
) -> RockafellarUryasevZabarankinDeviationMetrics<S> {
    let sigma = spec.asset_volatility;
    let market = spec.market_volatility;
    let rho = spec.market_correlation;
    let z = -inv_norm_cdf(0.05);
    let es = norm_pdf(z) / 0.05;
    let tail = spec.downside_tail_asymmetry * (0.5 * z);
    let beta = (rho + tail) * sigma / market;
    RockafellarUryasevZabarankinDeviationMetrics {
        asset_cvar_deviation: sigma * es * (S::one() + rho * rho * tail),
        symmetric_capm_beta: rho * sigma / market,
        generalized_deviation_beta: beta,
        required_deviation_excess_return: beta * spec.market_risk_premium,
    }
}

/// Input specification for the Jouini, Schachermayer & Touzi (2008) law-invariant monetary
/// utility inf-convolution optimal risk-sharing model
/// (`evaluate_jouini_schachermayer_touzi_law_invariant_inf_convolution_risk`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JouiniSchachermayerTouziInfConvolutionSpec<S: Real> {
    /// Aggregate portfolio loss standard deviation ($\sigma_X > 0$).
    pub aggregate_loss_volatility: S,
    /// Agent 1 base risk tolerance ($\tau_1 > 0$).
    pub agent1_risk_tolerance: S,
    /// Agent 2 base risk tolerance ($\tau_2 > 0$).
    pub agent2_risk_tolerance: S,
    /// Tail confidence quantile level ($\alpha \in (0.5, 0.999)$).
    pub tail_quantile_alpha: S,
    /// Aggregate expected loss drift ($\mu_X$).
    pub expected_aggregate_loss: S,
}

/// Output metrics for [`evaluate_jouini_schachermayer_touzi_law_invariant_inf_convolution_risk`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JouiniSchachermayerTouziInfConvolutionMetrics<S: Real> {
    /// Standalone risk measure if Agent 1 bears the entire aggregate risk $\rho_1(X)$.
    pub standalone_agent1_risk: S,
    /// Inf-convolution optimal shared risk measure $(\rho_1 \Box \rho_2)(X)$.
    pub inf_convolution_shared_risk: S,
    /// Optimal comonotone risk share allocated to Agent 1 ($\theta_1^* \in (0, 1)$).
    pub optimal_agent1_comonotone_share: S,
    /// Pareto risk-sharing welfare gain $\rho_1(X) - (\rho_1 \Box \rho_2)(X) > 0$.
    pub risk_sharing_welfare_gain: S,
}

/// Gaussian loss and two entropic risk measures. The scenario scales
/// each base tolerance τᵢ by √(1−α). Sharing in proportion to these
/// effective tolerances minimizes total risk. For a constant loss keep
/// the same share. See Jouini et al. (2008), *Mathematical Finance* 18.
pub fn evaluate_jouini_schachermayer_touzi_law_invariant_inf_convolution_risk<S: Real>(
    spec: &JouiniSchachermayerTouziInfConvolutionSpec<S>,
) -> JouiniSchachermayerTouziInfConvolutionMetrics<S> {
    let sigma = spec.aggregate_loss_volatility;
    let mu = spec.expected_aggregate_loss;
    let t1 = spec.agent1_risk_tolerance;
    let t2 = spec.agent2_risk_tolerance;
    let unit = t1.val().max(t2.val());
    let (a, b) = (t1 / unit, t2 / unit);
    let scale = S::from_f64(0.5) / (S::one() - spec.tail_quantile_alpha).sqrt();
    let standalone = sigma * (sigma / t1) * scale;
    let shared = sigma * ((sigma / unit) / (a + b)) * scale;
    JouiniSchachermayerTouziInfConvolutionMetrics {
        standalone_agent1_risk: mu + standalone,
        inf_convolution_shared_risk: mu + shared,
        optimal_agent1_comonotone_share: a / (a + b),
        risk_sharing_welfare_gain: standalone * (b / (a + b)),
    }
}
