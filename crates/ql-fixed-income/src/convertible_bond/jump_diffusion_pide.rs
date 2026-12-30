//! Multi-factor 2D TF lattices (dual-listed basket and cross-currency convertibles)
//! and Merton/Kou jump-diffusion PIDE convertible bond valuation.

use super::tf_and_afv_pde::{
    ConvertibleBondError, CrrWeights, TridiagonalFactors, annuity, assert_finite,
    assert_nonnegative, assert_positive, diffusion_stencil, ex_coupon_accrued_interest,
    tf_exercise, tf_redemption, tf_step_discounts, tf_terminal,
};
use ql_ad::Real;
use ql_math::norm_cdf;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DualListedConversionPayoffStyle {
    BestOfTwoExchangeable,
    WeightedBasket,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DualListedBasketConvertibleSpec<T: Real = f64> {
    pub face_value: T,
    pub maturity: T,
    pub rate: T,
    pub credit_spread: T,
    pub coupon_rate: T,
    pub spot_1: T,
    pub vol_1: T,
    pub div_yield_1: T,
    pub conversion_ratio_1: T,
    pub spot_2: T,
    pub vol_2: T,
    pub div_yield_2: T,
    pub conversion_ratio_2: T,
    pub fx_rate_2_to_base: T,
    pub correlation: T,
    pub style: DualListedConversionPayoffStyle,
    pub call_price: Option<T>,
    pub put_price: Option<T>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DualListedBasketConvertibleReport<T: Real = f64> {
    pub total_price: T,
    pub debt_component: T,
    pub equity_option_component: T,
    pub single_leg_1_price: T,
    pub single_leg_2_price: T,
    pub multi_asset_switch_value: T,
}

enum JointWeights<T> {
    Ordinary([T; 4]),
    // Conditional probability of Y-up given the rarer X-up branch.
    Conditional {
        x: [T; 2],
        y: [T; 2],
        qy: T,
        w: T,
        swap: bool,
    },
}

impl<T: Real> JointWeights<T> {
    fn new(x: CrrWeights<T>, y: CrrWeights<T>, rho: T) -> Self {
        let (p1, q1, p2, q2) = (x.p, x.q, y.p, y.q);
        let variance = p1 * q1 * p2 * q2;
        if x.split_up.is_some()
            || y.split_up.is_some()
            || (!variance.val().is_normal() && [p1, q1, p2, q2].iter().all(|p| p.val() > 0.))
        {
            // Form the conditional law while both square roots still fit.
            // If P(X up) <= P(Y up), the upper Frechet bound on w is one.
            let parts = |step: CrrWeights<T>| step.split_up.unwrap_or([step.p, T::one()]);
            let root = |[a, b]: [T; 2]| a.sqrt() * b.sqrt();
            let (mut first, mut second) = (parts(x), parts(y));
            let (mut rx, mut ry) = (root(first), root(second));
            let swap = rx.val() > ry.val();
            let other = if swap {
                std::mem::swap(&mut first, &mut second);
                std::mem::swap(&mut rx, &mut ry);
                x
            } else {
                y
            };
            let w = if rx.val() == 0. || other.q.val() == 0. {
                other.p
            } else {
                let raw = other.p + rho * (q1 * q2).sqrt() * ry / rx;
                raw.max_val(T::zero()).min_val(T::one())
            };
            return Self::Conditional {
                x: first,
                y: second,
                qy: other.q,
                w,
                swap,
            };
        }
        let raw = if variance.val() > 0. {
            rho * variance.sqrt()
        } else {
            T::zero()
        };
        let delta = raw
            .max_val(-(p1 * p2).min_val(q1 * q2))
            .min_val((p1 * q2).min_val(q1 * p2));
        Self::Ordinary([
            p1 * p2 + delta,
            p1 * q2 - delta,
            q1 * p2 - delta,
            q1 * q2 + delta,
        ])
    }

    fn discount(&self, mut values: [[T; 2]; 4], coupon: T, rf: T, risky: T) -> [T; 2] {
        // Average conditional equity directly. Expected total and debt can
        // round to the same value before their distinct discounts are applied.
        let (cash, equity) = match *self {
            Self::Ordinary(probabilities) => {
                let (mut cash, mut equity) = (T::zero(), T::zero());
                for (p, [total, debt]) in probabilities.into_iter().zip(values) {
                    cash += p * debt;
                    equity += p * (total - debt);
                }
                (risky * cash, rf * equity)
            }
            Self::Conditional {
                x: [a, b],
                y: [c, d],
                qy,
                w,
                swap,
            } => {
                if swap {
                    values.swap(1, 2);
                }
                // Start on the X-down row, then add the conditional X-up
                // differences. Never round the probability before the payoff.
                let one = ql_ad::ScaledJetCoeff::from_f64(1.);
                let average = |[uu, ud, du, dd]: [T; 4], df: T| {
                    ql_ad::sum_products(&[
                        (one, [a, b, w, uu - du, df]),
                        (one, [a, b, T::one() - w, ud - dd, df]),
                        (one, [c, d, T::one(), du, df]),
                        (one, [qy, T::one(), T::one(), dd, df]),
                    ])
                };
                (
                    average(values.map(|p| p[1]), risky),
                    average(values.map(|p| p[0] - p[1]), rf),
                )
            }
        };
        let debt = cash + coupon;
        [equity + debt, debt]
    }
}

/// Correlated CRR lattice with TF cash/equity splitting and a coupon each step.
/// FX is fixed; conversion ratios incorporate any basket weights.
pub fn price_dual_listed_basket_convertible_2d<T: Real>(
    spec: &DualListedBasketConvertibleSpec<T>,
    steps: usize,
) -> DualListedBasketConvertibleReport<T> {
    assert!((1..=150).contains(&steps), "steps must be in 1..=150");
    assert_positive(
        [
            spec.face_value,
            spec.maturity,
            spec.spot_1,
            spec.spot_2,
            spec.vol_1,
            spec.vol_2,
            spec.conversion_ratio_1,
            spec.conversion_ratio_2,
            spec.fx_rate_2_to_base,
        ],
        "positive finite input required",
    );
    assert_nonnegative(
        [spec.credit_spread, spec.coupon_rate],
        "nonnegative finite input required",
    );
    assert_finite(
        [spec.rate, spec.div_yield_1, spec.div_yield_2],
        "finite rate required",
    );
    assert_positive(
        [spec.call_price, spec.put_price].into_iter().flatten(),
        "positive exercise price required",
    );
    assert!(
        (-0.999..=0.999).contains(&spec.correlation.val()),
        "invalid correlation"
    );
    let dt = spec.maturity / steps as f64;
    let (u1, d1, p1) = CrrWeights::validated(spec.rate - spec.div_yield_1, spec.vol_1, dt);
    let (u2, d2, p2) = CrrWeights::validated(spec.rate - spec.div_yield_2, spec.vol_2, dt);
    let probabilities = JointWeights::new(p1, p2, spec.correlation);
    let (rf, risky) = tf_step_discounts(spec.rate, spec.credit_spread, dt);
    let coupon = spec.face_value * spec.coupon_rate * dt;
    let terminal = |c: T| tf_redemption(c, spec.face_value + coupon);
    let exercise = |v, c| tf_exercise(v, c, spec.call_price, spec.put_price);
    let parity1 = spec.conversion_ratio_1 * spec.spot_1;
    let parity2 = spec.fx_rate_2_to_base * spec.conversion_ratio_2 * spec.spot_2;
    let width = steps + 1;
    let mut values = vec![[T::zero(); 2]; width * width];
    let mut single1 = vec![[T::zero(); 2]; width];
    let mut single2 = single1.clone();
    let mut legs = single1.clone();
    for k in (0..=steps).rev() {
        let coupon = if k > 0 { coupon } else { T::zero() };
        let row = &mut legs[..=k];
        for (i, pair) in row.iter_mut().enumerate() {
            *pair = [
                parity1 * u1.powf((k - i) as f64) * d1.powf(i as f64),
                parity2 * u2.powf((k - i) as f64) * d2.powf(i as f64),
            ];
        }
        for (i, &[c1, own2]) in row.iter().enumerate() {
            for (j, &[_, c2]) in row.iter().enumerate() {
                let c = match spec.style {
                    DualListedConversionPayoffStyle::BestOfTwoExchangeable => c1.max_val(c2),
                    DualListedConversionPayoffStyle::WeightedBasket => c1 + c2,
                };
                let index = i * width + j;
                values[index] = if k == steps {
                    terminal(c)
                } else {
                    let branches = [0, 1, width, width + 1].map(|j| values[index + j]);
                    exercise(probabilities.discount(branches, coupon, rf, risky), c)
                };
            }
            for (single, p, c) in [(&mut single1, p1, c1), (&mut single2, p2, own2)] {
                single[i] = if k == steps {
                    terminal(c)
                } else {
                    let branches = [single[i], single[i + 1]];
                    exercise(p.tf_discount(branches, coupon, rf, risky), c)
                };
            }
        }
    }
    let [total_price, debt_component] = values[0];
    assert!(
        total_price.val().is_finite() && debt_component.val().is_finite(),
        "non-finite convertible value"
    );
    DualListedBasketConvertibleReport {
        total_price,
        debt_component,
        equity_option_component: total_price - debt_component,
        single_leg_1_price: single1[0][0],
        single_leg_2_price: single2[0][0],
        multi_asset_switch_value: total_price - single1[0][0].max_val(single2[0][0]),
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CrossCurrencyConvertibleMode<T: Real = f64> {
    CompositeStochasticFx {
        fx_floor: Option<T>,
        fx_cap: Option<T>,
    },
    QuantoFixedFx {
        fixed_fx_rate: T,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct CrossCurrencyConvertibleSpec<T: Real = f64> {
    pub face_value: T,
    pub maturity: T,
    pub domestic_rate: T,
    pub foreign_rate: T,
    pub credit_spread: T,
    pub coupon_rate: T,
    pub foreign_spot: T,
    pub equity_vol: T,
    pub div_yield: T,
    pub conversion_ratio: T,
    pub fx_spot_dom_per_for: T,
    pub fx_vol: T,
    pub eq_fx_correlation: T,
    pub mode: CrossCurrencyConvertibleMode<T>,
    pub call_price: Option<T>,
    pub put_price: Option<T>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrossCurrencyConvertibleReport<T: Real = f64> {
    pub total_price: T,
    pub debt_component: T,
    pub equity_option_component: T,
    pub zero_correlation_price: T,
    pub correlation_or_quanto_adjustment: T,
}

/// Domestic-measure equity/FX CRR lattice with TF credit splitting.
/// Coupons and exercise follow `price_dual_listed_basket_convertible_2d`.
/// Both modes share the moment-matched stock law, using an auxiliary FX step.
/// Panics on invalid inputs, infeasible product moments or FX probabilities.
pub fn price_cross_currency_convertible_2d<T: Real>(
    spec: &CrossCurrencyConvertibleSpec<T>,
    steps: usize,
) -> CrossCurrencyConvertibleReport<T> {
    assert!((1..=150).contains(&steps), "steps must be in 1..=150");
    assert_positive(
        [
            spec.face_value,
            spec.maturity,
            spec.foreign_spot,
            spec.equity_vol,
            spec.conversion_ratio,
            spec.fx_spot_dom_per_for,
        ],
        "positive finite input required",
    );
    assert_nonnegative(
        [spec.fx_vol, spec.credit_spread, spec.coupon_rate],
        "nonnegative finite input required",
    );
    assert_finite(
        [spec.domestic_rate, spec.foreign_rate, spec.div_yield],
        "finite rate required",
    );
    assert!(
        (-0.999..=0.999).contains(&spec.eq_fx_correlation.val()),
        "invalid equity/FX correlation"
    );
    let fx_bounds = match spec.mode {
        CrossCurrencyConvertibleMode::CompositeStochasticFx { fx_floor, fx_cap } => {
            if let (Some(floor), Some(cap)) = (fx_floor, fx_cap) {
                assert!(cap.val() >= floor.val(), "FX cap must not be below floor");
            }
            [fx_floor, fx_cap]
        }
        CrossCurrencyConvertibleMode::QuantoFixedFx { fixed_fx_rate } => {
            [Some(fixed_fx_rate), None]
        }
    };
    assert_positive(
        [spec.call_price, spec.put_price]
            .into_iter()
            .chain(fx_bounds)
            .flatten(),
        "positive finite exercise price or FX bound required",
    );
    let [total_price, debt_component] = cross_currency_convertible_value(spec, steps);
    let zero_correlation_price = cross_currency_convertible_value(
        &CrossCurrencyConvertibleSpec {
            eq_fx_correlation: T::zero(),
            ..spec.clone()
        },
        steps,
    )[0];
    CrossCurrencyConvertibleReport {
        total_price,
        debt_component,
        equity_option_component: total_price - debt_component,
        zero_correlation_price,
        correlation_or_quanto_adjustment: total_price - zero_correlation_price,
    }
}

// Dividing the product-forward identity by the stock jump and FX
// forward reduces it to p + beta*sqrt(p*(1-p)) = t. The two Frechet
// bounds on each side also give linear bounds on p. Clamp ties keep
// the raw root to match the joint law.
fn domestic_stock_probability<T: Real>(
    mut stock: CrrWeights<T>,
    ux: T,
    dx: T,
    gap: T,
    px: T,
    rho: T,
) -> CrrWeights<T> {
    let t = stock.p;
    let qx = T::one() - px;
    if px.val() == 0. || qx.val() == 0. || gap.val() == 0. {
        return stock;
    }
    let mean = dx + px * gap;
    let beta = rho * (px * qx).sqrt() * gap / mean;
    if let Some([a, b]) = stock.split_up {
        // Solve for p/t instead of p. On either active Frechet face
        // the up stock is paired entirely with the corresponding FX jump.
        let lower = mean / ux;
        let upper = mean / dx;
        let sqrt_t = a.sqrt() * b.sqrt();
        let z = beta.val() / sqrt_t.val();
        let factor = if z > (1. - lower.val()) / lower.val().sqrt() {
            lower
        } else if z < (1. - upper.val()) / upper.val().sqrt() {
            upper
        } else {
            let z = beta / sqrt_t;
            let root = (z * z + stock.q * 4.).sqrt();
            if z.val() > 0. {
                T::from_f64(2.) / (z * (z + root) + 2.)
            } else {
                (z * (z - root) + 2.) / ((T::one() + beta * beta) * 2.)
            }
        };
        let b = b * factor;
        stock.split_up = Some([a, b]);
        stock.p = a * b;
        stock.q = T::one() - stock.p;
        return stock;
    }
    let root = (beta * beta + t * (T::one() - t) * 4.).sqrt();
    let twice_t = t * 2.;
    let raw = if beta.val() > 0. {
        // Rationalize the smaller root to avoid subtracting two beta² terms.
        t * (twice_t / (twice_t + beta * (beta + root)))
    } else {
        (twice_t + beta * (beta - root)) / ((T::one() + beta * beta) * 2.)
    };
    let mass = t * mean;
    let lower = (mass / ux).max_val((mass - px * gap) / dx);
    let upper = (mass / dx).min_val((mass + qx * gap) / ux);
    let p = raw.max_val(lower).min_val(upper);
    assert!(
        p.val().is_finite() && p.val() > 0.0 && p.val() < 1.0,
        "invalid domestic stock probability"
    );
    stock.p = p;
    stock.q = T::one() - p;
    stock
}

fn cross_currency_convertible_value<T: Real>(
    spec: &CrossCurrencyConvertibleSpec<T>,
    steps: usize,
) -> [T; 2] {
    let dt = spec.maturity / steps as f64;
    let carry = spec.foreign_rate - spec.div_yield;
    assert!(
        (carry.val() * dt.val()).abs() < spec.equity_vol.val() * dt.val().sqrt(),
        "domestic product moment infeasible; refine the time grid"
    );
    let (us, ds, stock) = CrrWeights::validated(carry, spec.equity_vol, dt);
    // The auxiliary FX law is shared even when fixed-FX rollback is 1D.
    let (ux, dx, px) =
        CrrWeights::validated(spec.domestic_rate - spec.foreign_rate, spec.fx_vol, dt);
    let correlation = if spec.fx_vol.val() == 0.0 {
        T::zero()
    } else {
        spec.eq_fx_correlation
    };
    let gap = (spec.fx_vol * dt.sqrt()).sinh() * 2.;
    let ps = domestic_stock_probability(stock, ux, dx, gap, px.p, correlation);
    let probabilities = match spec.mode {
        CrossCurrencyConvertibleMode::QuantoFixedFx { .. } => None,
        CrossCurrencyConvertibleMode::CompositeStochasticFx { .. } => {
            Some(JointWeights::new(ps, px, correlation))
        }
    };
    let (rf, risky) = tf_step_discounts(spec.domestic_rate, spec.credit_spread, dt);
    let coupon = spec.face_value * spec.coupon_rate * dt;
    let width = if probabilities.is_some() {
        steps + 1
    } else {
        1
    };
    let mut values = vec![[T::zero(); 2]; (steps + 1) * width];
    for n in (0..=steps).rev() {
        let fx_nodes = if probabilities.is_some() { n + 1 } else { 1 };
        let fx: Vec<T> = (0..fx_nodes)
            .map(|j| match spec.mode {
                CrossCurrencyConvertibleMode::CompositeStochasticFx { fx_floor, fx_cap } => {
                    let mut x =
                        spec.fx_spot_dom_per_for * ux.powf((n - j) as f64) * dx.powf(j as f64);
                    if let Some(floor) = fx_floor {
                        x = x.max_val(floor);
                    }
                    if let Some(cap) = fx_cap {
                        x = x.min_val(cap);
                    }
                    x
                }
                CrossCurrencyConvertibleMode::QuantoFixedFx { fixed_fx_rate } => fixed_fx_rate,
            })
            .collect();
        for i in 0..=n {
            let equity = spec.conversion_ratio
                * spec.foreign_spot
                * us.powf((n - i) as f64)
                * ds.powf(i as f64);
            for (j, &fx_rate) in fx.iter().enumerate() {
                let conversion = equity * fx_rate;
                let index = i * width + j;
                values[index] = if n == steps {
                    tf_terminal(
                        conversion,
                        spec.face_value + coupon,
                        us.val() == 1. && i > n - i,
                    )
                } else {
                    let coupon = if n > 0 { coupon } else { T::zero() };
                    let value = if let Some(probabilities) = &probabilities {
                        let branches = [0, 1, width, width + 1].map(|i| values[index + i]);
                        probabilities.discount(branches, coupon, rf, risky)
                    } else {
                        let branches = [values[index], values[index + 1]];
                        ps.tf_discount(branches, coupon, rf, risky)
                    };
                    tf_exercise(value, conversion, spec.call_price, spec.put_price)
                };
            }
        }
    }
    assert!(
        values[0].iter().all(|v| v.val().is_finite()),
        "non-finite cross-currency convertible value"
    );
    values[0]
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum JumpDistributionSpec<T: Real> {
    MertonLognormal { mean_log_jump: T, std_log_jump: T },
    KouDoubleExponential { prob_up: T, eta_up: T, eta_down: T },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JumpDiffusionConvertibleSpec<T: Real> {
    pub spot: T,
    pub volatility: T,
    pub risk_free_rate: T,
    pub dividend_yield: T,
    pub base_hazard_rate: T,
    pub hazard_elasticity: T,
    pub jump_to_default_intensity: T,
    pub recovery_rate: T,
    pub jump_intensity: T,
    pub jump_distribution: JumpDistributionSpec<T>,
    pub par: T,
    pub coupon_rate: T,
    pub coupon_frequency: usize,
    pub maturity: f64,
    pub conversion_ratio: T,
    /// Clean cash call price; accrued interest is paid in addition.
    pub call_price: Option<T>,
    /// Clean cash put price; accrued interest is paid in addition.
    pub put_price: Option<T>,
    pub spot_nodes: usize,
    pub time_steps: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JumpDiffusionConvertibleResult<T: Real> {
    pub total_value: T,
    pub cash_bond_component: T,
    pub equity_component: T,
    /// Otherwise identical debt without conversion, calls or puts.
    pub straight_bond_floor: T,
    /// Same-grid difference with only the ordinary jump intensity set to zero.
    pub jump_convexity_uplift: T,
}

impl<T: Real> JumpDistributionSpec<T> {
    fn moments(self) -> Result<(T, T), ConvertibleBondError> {
        let invalid = ConvertibleBondError::InvalidInput("jump distribution");
        let (mean_factor, second_log_moment) = match self {
            Self::MertonLognormal {
                mean_log_jump: mean,
                std_log_jump: std,
            } => {
                if !mean.all_lanes_finite() || !std.all_lanes_finite() || std.val() < 0.0 {
                    return Err(invalid);
                }
                ((mean + std * std * 0.5).exp(), mean * mean + std * std)
            }
            Self::KouDoubleExponential {
                prob_up: p,
                eta_up: up,
                eta_down: down,
            } => {
                if !p.all_lanes_finite()
                    || !(0.0..=1.0).contains(&p.val())
                    || !up.all_lanes_finite()
                    || up.val() <= 1.0
                    || !down.all_lanes_finite()
                    || down.val() <= 0.0
                {
                    return Err(invalid);
                }
                (
                    p * up / (up - 1.0) + (T::one() - p) * down / (down + 1.0),
                    p * 2.0 / (up * up) + (T::one() - p) * 2.0 / (down * down),
                )
            }
        };
        if !mean_factor.all_lanes_finite()
            || mean_factor.val() <= 0.0
            || !second_log_moment.all_lanes_finite()
        {
            return Err(ConvertibleBondError::NonFiniteValue);
        }
        Ok((mean_factor, second_log_moment))
    }

    fn quadrature(self, mean_factor: T) -> Result<Vec<(T, T)>, ConvertibleBondError> {
        let mut nodes = Vec::new();
        match self {
            Self::MertonLognormal {
                mean_log_jump: mean,
                std_log_jump: std,
            } => {
                // Normal-bin probabilities are positive constants; a common shift
                // below restores the exact exponential moment after truncation.
                for k in 0..128 {
                    let lo = -8.0 + k as f64 * 0.125;
                    let hi = lo + 0.125;
                    let weight = if lo >= 0.0 {
                        norm_cdf(-lo) - norm_cdf(-hi)
                    } else {
                        norm_cdf(hi) - norm_cdf(lo)
                    };
                    nodes.push((mean + std * ((lo + hi) * 0.5), T::from_f64(weight)));
                }
            }
            Self::KouDoubleExponential {
                prob_up,
                eta_up,
                eta_down,
            } => {
                // Conditional exponential means represent each bin, including the
                // infinite tail. This remains moment-exact even as eta_up -> 1.
                for (probability, eta, sign) in
                    [(prob_up, eta_up, 1.0), (T::one() - prob_up, eta_down, -1.0)]
                {
                    let alpha = T::one() - T::from_f64(sign) / eta;
                    let width: f64 = 0.25;
                    for k in 0..=64 {
                        let lo = k as f64 * width;
                        let (weight, log_mean) = if k == 64 {
                            ((-lo).exp(), -alpha.ln())
                        } else {
                            (
                                (-lo).exp() * (1.0 - (-width).exp()),
                                (annuity(alpha, T::from_f64(width)) / (1.0 - (-width).exp())).ln(),
                            )
                        };
                        nodes.push((
                            T::from_f64(sign * lo) / eta + log_mean,
                            probability * weight,
                        ));
                    }
                }
            }
        }
        let mass = nodes.iter().fold(T::zero(), |sum, &(_, w)| sum + w);
        for (_, weight) in &mut nodes {
            *weight /= mass;
        }
        let moment = nodes
            .iter()
            .fold(T::zero(), |sum, &(y, w)| sum + w * y.exp());
        let shift = (mean_factor / moment).ln();
        for (y, weight) in &mut nodes {
            *y += shift;
            if !y.all_lanes_finite() || !weight.all_lanes_finite() || weight.val() < 0.0 {
                return Err(ConvertibleBondError::NonFiniteValue);
            }
        }
        Ok(nodes)
    }
}

fn jump_diffusion_stencil<T: Real>(variance: T, drift: T, dx: T) -> [T; 3] {
    let mut a = diffusion_stencil(variance, drift, dx);
    let down = (-dx).exp() - 1.0;
    let up = dx.exp() - 1.0;
    let correction = drift + variance * 0.5 - (a[0] * down + a[2] * up);
    // A nonnegative correction to one transition matches L(exp(x)) exactly;
    // it vanishes with grid refinement and preserves monotonicity.
    if correction.val() >= 0.0 {
        a[2] += correction / up;
    } else {
        a[0] += correction / down;
    }
    a[1] = -a[0] - a[2];
    a
}

struct ConvertibleJumpOperator<T: Real> {
    // Destination, probability, equity extension factor. Debt extends flat;
    // equity extends linearly in spot, not in log spot, at either boundary.
    rows: Vec<Vec<(usize, T, T)>>,
}

impl<T: Real> ConvertibleJumpOperator<T> {
    fn new(nodes: &[(T, T)], dx: T, n: usize) -> Result<Self, ConvertibleBondError> {
        let mut kernel = std::collections::BTreeMap::<isize, T>::new();
        for &(y, weight) in nodes {
            let coordinate = (y / dx).val().floor();
            if !coordinate.is_finite() || coordinate.abs() > (isize::MAX / 4) as f64 {
                return Err(ConvertibleBondError::NonFiniteValue);
            }
            let lo = coordinate as isize;
            // Spot-linear interpolation preserves the exponential jump moment.
            let fraction = (((y - dx * coordinate).exp() - 1.0) / (dx.exp() - 1.0))
                .max_val(T::zero())
                .min_val(T::one());
            *kernel.entry(lo).or_insert(T::zero()) += weight * (T::one() - fraction);
            *kernel.entry(lo + 1).or_insert(T::zero()) += weight * fraction;
        }
        let mut rows = Vec::with_capacity(n);
        for i in 0..n {
            let mut row = Vec::with_capacity(kernel.len());
            for (&offset, &weight) in &kernel {
                let target = i as isize + offset;
                let j = target.clamp(0, n as isize - 1) as usize;
                let scale = (dx * (target - j as isize) as f64).exp();
                if !scale.all_lanes_finite() {
                    return Err(ConvertibleBondError::NonFiniteValue);
                }
                row.push((j, weight, scale));
            }
            rows.push(row);
        }
        Ok(Self { rows })
    }

    fn apply(&self, values: &[[T; 3]], intensity: T) -> Vec<[T; 3]> {
        self.rows
            .iter()
            .enumerate()
            .map(|(i, row)| {
                let mut jump = [T::zero(); 3];
                for &(j, weight, scale) in row {
                    jump[0] += weight * (values[j][0] * scale - values[i][0]);
                    for m in 1..3 {
                        jump[m] += weight * (values[j][m] - values[i][m]);
                    }
                }
                jump.map(|x| intensity * x)
            })
            .collect()
    }
}

fn validate_jump_convertible<T: Real>(
    s: &JumpDiffusionConvertibleSpec<T>,
) -> Result<(), ConvertibleBondError> {
    let invalid = ConvertibleBondError::InvalidInput;
    if !s.spot.all_lanes_finite() || s.spot.val() <= 0.0 {
        return Err(invalid("spot must be positive and finite"));
    }
    if [
        s.volatility,
        s.base_hazard_rate,
        s.hazard_elasticity,
        s.jump_to_default_intensity,
        s.jump_intensity,
        s.par,
        s.coupon_rate,
        s.conversion_ratio,
    ]
    .into_iter()
    .chain([s.call_price, s.put_price].into_iter().flatten())
    .any(|v| !v.all_lanes_finite() || v.val() < 0.0)
    {
        return Err(invalid(
            "nonnegative finite volatility, credit, coupon and payoff terms required",
        ));
    }
    if !s.risk_free_rate.all_lanes_finite()
        || !s.dividend_yield.all_lanes_finite()
        || !s.recovery_rate.all_lanes_finite()
        || !(0.0..=1.0).contains(&s.recovery_rate.val())
    {
        return Err(invalid("finite rates and recovery in [0, 1] required"));
    }
    if !s.maturity.is_finite()
        || s.maturity < 0.0
        || s.coupon_frequency == 0
        || s.spot_nodes < 5
        || std::alloc::Layout::array::<[T; 3]>(s.spot_nodes | 1).is_err()
        || s.time_steps == 0
        || std::alloc::Layout::array::<T>(s.time_steps.saturating_add(1)).is_err()
        || std::alloc::Layout::array::<(T, T)>(
            (s.maturity * s.coupon_frequency as f64).ceil() as usize
        )
        .is_err()
    {
        return Err(invalid("invalid maturity, coupon frequency or grid"));
    }
    Ok(())
}

/// TF PIDE with ordinary equity jumps and an independent equity-wiping default.
/// Cash discounts at r + h(S); equity at r + jump_to_default_intensity. Recovery
/// is a cash source h(S) * recovery_rate * par, not a second equity source.
///
/// Uses a centered log-spot mesh (even node counts round up), positive,
/// exponential-moment-matched quadrature, CN/explicit-trapezoid transport and
/// four Rannacher half steps. Exact reaction half steps handle stiff hazards.
/// Coupons include a final stub and round to time steps; clean call, clean put
/// and conversion are projected in that order, with coupons forfeited on conversion. With par = 0 the claim is a zero-strike warrant.
/// AD includes mesh/interpolation weights; exercise and grid-index choices are
/// piecewise differentiable. Transport CFL refinement retains the requested coupons.
/// Cash settlement wins a call/parity tie, as in the original TF lattice.
pub fn price_jump_diffusion_convertible_pide<T: Real>(
    spec: &JumpDiffusionConvertibleSpec<T>,
) -> Result<JumpDiffusionConvertibleResult<T>, ConvertibleBondError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        validate_jump_convertible(spec)?;
        let (mean_factor, jump_second_moment) = spec.jump_distribution.moments()?;
        if spec.maturity == 0.0 {
            let [total_value, cash_bond_component] =
                tf_redemption(spec.spot * spec.conversion_ratio, spec.par);
            if !total_value.all_lanes_finite() || !cash_bond_component.all_lanes_finite() {
                return Err(ConvertibleBondError::NonFiniteValue);
            }
            return Ok(JumpDiffusionConvertibleResult {
                total_value,
                cash_bond_component,
                equity_component: total_value - cash_bond_component,
                straight_bond_floor: spec.par,
                jump_convexity_uplift: T::zero(),
            });
        }
        let variance = spec.volatility * spec.volatility;
        let carry = spec.risk_free_rate - spec.dividend_yield + spec.jump_to_default_intensity;
        let drift = carry - variance * 0.5 - spec.jump_intensity * (mean_factor - 1.0);
        let variance_time = (variance + spec.jump_intensity * jump_second_moment) * spec.maturity;
        let diffusion_range = if variance_time.val() > 0.0 {
            variance_time.sqrt() * 6.0
        } else {
            T::zero()
        };
        let mut xmax = (diffusion_range + drift.abs() * spec.maturity).max_val(T::from_f64(2.0));
        if spec.par.val() > 0.0 && spec.conversion_ratio.val() > 0.0 {
            xmax = xmax.max_val((spec.par / (spec.spot * spec.conversion_ratio)).ln().abs() + 1.0);
        }
        let n = spec.spot_nodes | 1;
        // Resolve the hard-call cash/stock indifference point on the mesh when
        // possible without narrowing the tails, avoiding a sub-grid cash boundary.
        if let Some(call) = spec
            .call_price
            .filter(|c| c.val() > 0.0 && spec.conversion_ratio.val() > 0.0)
        {
            let distance = (call / (spec.spot * spec.conversion_ratio)).ln().abs();
            let cells = (distance / (xmax * 2.0 / (n - 1) as f64)).val().floor();
            if cells >= 1.0 && cells <= (n / 2) as f64 {
                xmax = distance * ((n - 1) as f64 / (2.0 * cells));
            }
        }
        let dx = xmax * 2.0 / (n - 1) as f64;
        if !dx.all_lanes_finite() || dx.val() <= 0.0 || !(xmax * 2.0).exp().all_lanes_finite() {
            return Err(ConvertibleBondError::NonFiniteValue);
        }
        let local = [
            jump_diffusion_stencil(variance, drift, dx),
            jump_diffusion_stencil(variance, carry - variance * 0.5, dx),
        ];
        if local.iter().flatten().any(|a| !a.all_lanes_finite()) {
            return Err(ConvertibleBondError::NonFiniteValue);
        }
        // Bound the explicit CN/jump loss by 1/4 of nodal mass. Stability alone
        // is insufficient for the cash discontinuities created by repeated calls.
        let outgoing =
            (-local[0][1]).val().max((-local[1][1]).val()) * 0.5 + spec.jump_intensity.val();
        let min_steps = (outgoing * spec.maturity * 4.0).ceil();
        if !min_steps.is_finite() || min_steps >= usize::MAX as f64 {
            return Err(ConvertibleBondError::NonFiniteValue);
        }
        let refinement = ((min_steps / spec.time_steps as f64).ceil() as usize).max(1);
        let steps = spec
            .time_steps
            .checked_mul(refinement)
            .filter(|&n| std::alloc::Layout::array::<T>(n.saturating_add(1)).is_ok())
            .ok_or(ConvertibleBondError::NonFiniteValue)?;
        let dt = spec.maturity / steps as f64;
        if dt == 0.0 {
            return Err(ConvertibleBondError::NonFiniteValue);
        }
        let nodes = spec.jump_distribution.quadrature(mean_factor)?;
        let jumps = ConvertibleJumpOperator::new(&nodes, dx, n)?;
        let mut coupons = vec![T::zero(); steps + 1];
        let mut coupon_schedule = Vec::new();
        // Keep coupon rounding on the user's grid even if stability adds steps.
        let requested_dt = spec.maturity / spec.time_steps as f64;
        let mut previous = 0.0;
        for k in 1..=(spec.maturity * spec.coupon_frequency as f64).ceil() as usize {
            let time = (k as f64 / spec.coupon_frequency as f64).min(spec.maturity);
            let step =
                ((time / requested_dt).round() as usize).clamp(1, spec.time_steps) * refinement;
            let coupon = spec.par * spec.coupon_rate * (time - previous);
            coupons[step] += coupon;
            coupon_schedule.push((T::from_f64(dt * step as f64), coupon));
            previous = time;
        }
        let spots: Vec<T> = (0..n)
            .map(|i| spec.spot * (-xmax + dx * i as f64).exp())
            .collect();
        let hazards: Vec<T> = (0..n)
            .map(|i| {
                spec.base_hazard_rate * (spec.hazard_elasticity * (xmax - dx * i as f64)).exp()
                    + spec.jump_to_default_intensity
            })
            .collect();
        if spots.iter().chain(&hazards).any(|x| !x.all_lanes_finite())
            || hazards
                .iter()
                .any(|&h| !(spec.risk_free_rate + h).all_lanes_finite())
        {
            return Err(ConvertibleBondError::NonFiniteValue);
        }
        let solve = |intensity, operator, stencil| {
            jump_convertible_solve(
                spec,
                JumpConvertibleGrid {
                    spots: &spots,
                    hazards: &hazards,
                    coupons: &coupons,
                    coupon_schedule: &coupon_schedule,
                },
                stencil,
                (carry, dt, intensity),
                operator,
            )
        };
        let [equity_component, cash_bond_component, straight_bond_floor] =
            solve(spec.jump_intensity, Some(&jumps), local[0])?;
        // In the pure diffusion, flat-hazard case, evaluate the straight-bond
        // floor directly from the risky cashflow annuity rather than running a
        // second three-component PIDE sweep.
        let no_jump =
            spec.jump_intensity.val() == 0.0 && !spec.jump_intensity.has_nonzero_derivative_lanes();
        let baseline = if no_jump {
            let hazard = spec.base_hazard_rate + spec.jump_to_default_intensity;
            let risky = spec.risk_free_rate + hazard;
            let mut floor = spec.par * (-risky * spec.maturity).exp()
                + hazard
                    * spec.recovery_rate
                    * spec.par
                    * annuity(risky, T::from_f64(spec.maturity));
            for k in 1..=(spec.maturity * spec.coupon_frequency as f64).ceil() as usize {
                let time = (k as f64 / spec.coupon_frequency as f64).min(spec.maturity);
                let previous = ((k - 1) as f64 / spec.coupon_frequency as f64).min(spec.maturity);
                floor += spec.par * spec.coupon_rate * (time - previous) * (-risky * time).exp();
            }
            [T::zero(), floor, floor]
        } else {
            solve(T::zero(), None, local[1])?
        };
        let total_value = equity_component + cash_bond_component;
        let jump_convexity_uplift = if no_jump {
            T::zero()
        } else {
            total_value - (baseline[0] + baseline[1])
        };
        if ![
            total_value,
            cash_bond_component,
            equity_component,
            straight_bond_floor,
            jump_convexity_uplift,
        ]
        .iter()
        .all(|v| v.all_lanes_finite())
        {
            return Err(ConvertibleBondError::NonFiniteValue);
        }
        Ok(JumpDiffusionConvertibleResult {
            total_value,
            cash_bond_component,
            equity_component,
            straight_bond_floor,
            jump_convexity_uplift,
        })
    })
}

struct JumpConvertibleGrid<'a, T> {
    spots: &'a [T],
    hazards: &'a [T],
    coupons: &'a [T],
    coupon_schedule: &'a [(T, T)],
}

fn jump_convertible_solve<T: Real>(
    spec: &JumpDiffusionConvertibleSpec<T>,
    grid: JumpConvertibleGrid<'_, T>,
    stencil: [T; 3],
    step: (T, f64, T),
    jumps: Option<&ConvertibleJumpOperator<T>>,
) -> Result<[T; 3], ConvertibleBondError> {
    let JumpConvertibleGrid {
        spots,
        hazards,
        coupons,
        coupon_schedule,
    } = grid;
    let (carry, dt, intensity) = step;
    // Preserve the jump operator for AD lanes, but avoid traversing every
    // quadrature row when its primal intensity is exactly zero (the diffusion
    // limit is a common hot path).
    let active_jumps =
        jumps.filter(|_| intensity.val() != 0.0 || intensity.has_nonzero_derivative_lanes());

    let n = spots.len();
    let steps = coupons.len() - 1;
    if stencil.iter().any(|&x| !(x * dt).all_lanes_finite()) {
        return Err(ConvertibleBondError::NonFiniteValue);
    }
    let mut values: Vec<[T; 3]> = spots
        .iter()
        .map(|&spot| {
            let cash = spec.par + coupons[steps];
            let [total, bond] = tf_redemption(spec.conversion_ratio * spot, cash);
            [total - bond, bond, cash]
        })
        .collect();
    let mut solution = vec![T::zero(); n];
    let mut rhs = vec![[T::zero(); 3]; n];
    let mut next = vec![[T::zero(); 3]; n];
    let recovery = spec.recovery_rate * spec.par;
    // The implicit transport matrix is time-invariant across regular and
    // Rannacher startup steps; factor both tridiagonal operators once upfront.
    let make_factors = |h: f64, theta: f64| {
        let mut lower = vec![T::zero(); n];
        let mut diagonal = vec![T::one(); n];
        let mut high = vec![T::zero(); n];
        for i in 1..n - 1 {
            let th = T::from_f64(theta * h);
            lower[i] = -stencil[0] * th;
            diagonal[i] = T::one() + (stencil[0] + stencil[2]) * th;
            high[i] = -stencil[2] * th;
        }
        TridiagonalFactors::new(lower, diagonal, high)
    };
    let regular_factors = make_factors(dt, 0.5);
    let startup_factors = make_factors(dt / 2.0, 1.0);
    for k in (0..steps).rev() {
        let startup = steps - k <= 2;
        let substeps = if startup { 2 } else { 1 };
        let h = dt / substeps as f64;
        let theta = if startup { 1.0 } else { 0.5 };
        let equity_discount =
            (-(spec.risk_free_rate + spec.jump_to_default_intensity) * (h * 0.5)).exp();
        let reaction = |values: &mut [[T; 3]]| {
            for (value, &hazard) in values.iter_mut().zip(hazards) {
                let rate = spec.risk_free_rate + hazard;
                let discount = (-rate * (h * 0.5)).exp();
                let source = recovery * (hazard * annuity(rate, T::from_f64(h * 0.5)));
                value[0] *= equity_discount;
                for component in &mut value[1..] {
                    *component = *component * discount + source;
                }
            }
        };
        for substep in 0..substeps {
            reaction(&mut values);
            let jump = active_jumps.map(|op| op.apply(&values, intensity));
            rhs.copy_from_slice(&values);
            let explicit_weight = (1.0 - theta) * h;
            if let Some(ref jump) = jump {
                for i in 1..n - 1 {
                    for m in 0..3 {
                        rhs[i][m] += (stencil[0] * (values[i - 1][m] - values[i][m])
                            + stencil[2] * (values[i + 1][m] - values[i][m]))
                            * explicit_weight
                            + jump[i][m] * h;
                    }
                }
            } else if explicit_weight != 0.0 {
                for i in 1..n - 1 {
                    for m in 0..3 {
                        rhs[i][m] += (stencil[0] * (values[i - 1][m] - values[i][m])
                            + stencil[2] * (values[i + 1][m] - values[i][m]))
                            * explicit_weight;
                    }
                }
            }
            for i in [0, n - 1] {
                rhs[i][0] *= (carry * h).exp();
            }
            next.copy_from_slice(&rhs);
            // One IMEX predictor; a trapezoidal jump correction outside startup.
            for pass in 0..if startup || active_jumps.is_none() {
                1
            } else {
                2
            } {
                if pass == 1 {
                    let jump = jump.as_ref().expect("jump predictor");
                    let predicted_jump = active_jumps
                        .expect("jump corrector")
                        .apply(&next, intensity);
                    for i in 1..n - 1 {
                        for m in 0..3 {
                            rhs[i][m] += (predicted_jump[i][m] - jump[i][m]) * (h * 0.5);
                        }
                    }
                }
                for m in 0..3 {
                    for i in 0..n {
                        solution[i] = rhs[i][m];
                    }
                    if startup {
                        startup_factors.solve(&mut solution);
                    } else {
                        regular_factors.solve(&mut solution);
                    }
                    for i in 0..n {
                        next[i][m] = solution[i];
                    }
                }
            }
            reaction(&mut next);
            let coupon = if substep + 1 == substeps {
                coupons[k]
            } else {
                T::zero()
            };
            let time = T::from_f64(dt * k as f64 + h * (substeps - substep - 1) as f64);
            let accrued = ex_coupon_accrued_interest(time, coupon_schedule.iter().copied());
            // At a payment date, add the due coupon to BOTH continuation and
            // clean strikes. Between dates, only the strikes need accrued interest.
            let call_price = spec.call_price.map(|call| call + accrued + coupon);
            let put_price = spec.put_price.map(|put| put + accrued + coupon);
            for (i, value) in next.iter_mut().enumerate() {
                value[1] += coupon;
                value[2] += coupon;
                let [total, mut bond] = tf_exercise(
                    [value[0] + value[1], value[1]],
                    spec.conversion_ratio * spots[i],
                    call_price,
                    put_price,
                );
                // A holder can take cash at the call/parity indifference point.
                if let Some(call) = call_price {
                    let parity = spec.conversion_ratio * spots[i];
                    if (parity.val() - call.val()).abs() < 1e-12 * call.val() {
                        bond = total;
                    }
                }
                *value = [total - bond, bond, value[2]];
                if value.iter().any(|v| !v.all_lanes_finite()) {
                    return Err(ConvertibleBondError::NonFiniteValue);
                }
            }
            std::mem::swap(&mut values, &mut next);
        }
    }
    Ok(values[n / 2])
}
