use crate::{
    OptionType, QdAmericanSpec, QdFpEquation, QdFpScheme, RainbowKind, StulzRainbowEngine,
    price_qd_fp_american,
};
use ql_ad::Real;
use ql_math::{bivariate_normal_cdf, correlated_difference_std_dev};
use ql_vol::black_scholes_price;

/// Configuration for Broadie & Detemple (1997) two-asset American max-call option valuation.
///
/// Reference: Broadie, M., & Detemple, J. (1997), "The Valuation of American Options on Multiple Assets",
/// *Mathematical Finance* 7(3), 241–286.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BroadieDetempleMultiAssetAmericanMaxOptionConfig<T: Real> {
    /// Spot price `S_1` of asset 1.
    pub spot_asset_1: T,
    /// Spot price `S_2` of asset 2.
    pub spot_asset_2: T,
    /// Strike price `K` of the American call on `max(S_1, S_2)`.
    pub strike_price: T,
    /// Risk-free interest rate `r > 0`.
    pub risk_free_rate: T,
    /// Continuous dividend yield `q > 0` on both assets (generating non-trivial early exercise).
    pub dividend_yield: T,
    /// Volatility `sigma` of each asset.
    pub asset_volatility: T,
    /// Instantaneous return correlation `rho` between asset 1 and asset 2.
    pub asset_correlation: T,
    /// Time to maturity `T` in years.
    pub maturity_years: T,
}

/// Exercise-boundary slice point for [`BroadieDetempleMultiAssetAmericanMaxOptionReport`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BroadieDetempleExerciseRegionPoint<T: Real> {
    /// Remaining time to maturity `tau` in years.
    pub remaining_maturity: T,
    /// Lower bound for asset 1's exercise threshold at the current asset 2
    /// price, from the right to wait to expiry. Infinite if exercise is never optimal.
    pub asset_1_exercise_boundary: T,
    /// Discounted early-exercise gain over the preceding quarter of the
    /// remaining-tenor axis.
    pub early_exercise_premium_slice: T,
}

/// Output report for [`evaluate_broadie_detemple_multi_asset_american_max_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BroadieDetempleMultiAssetAmericanMaxOptionReport<T: Real> {
    /// Stulz (1982) European call on the maximum of two assets `c_Euro(S_1, S_2, K, T)`.
    pub european_max_call_value: T,
    /// Estimated early-exercise premium across the two stopping regions.
    pub multi_asset_early_exercise_premium: T,
    /// Total Broadie & Detemple (1997) American max-call option value `C_Amer = c_Euro + EEP`.
    pub american_max_call_value: T,
    /// Cash value of the Margrabe exchange option in excess of the positive
    /// prepaid spread. Denominated in the same currency as the option.
    pub continuation_corridor_exchange_option_wedge: T,
    /// 4-point stopping-boundary profile across remaining time to maturity.
    pub boundary_profile: [BroadieDetempleExerciseRegionPoint<T>; 4],
}

impl<T: Real> BroadieDetempleMultiAssetAmericanMaxOptionConfig<T> {
    fn european(&self, first: T, tau: T) -> T {
        StulzRainbowEngine::price(
            first,
            self.spot_asset_2,
            self.strike_price,
            self.risk_free_rate,
            self.dividend_yield,
            self.dividend_yield,
            self.asset_volatility,
            self.asset_volatility,
            self.asset_correlation,
            tau,
            RainbowKind::CallOnMax,
        )
    }

    // Broadie & Detemple, Prop. 2.1. Waiting a short time and choosing the
    // higher gross return earns (S1 + S2) exp(-qt) Phi(z) before strike,
    // z = exchange_vol sqrt(t)/2. This strategy is available even when
    // the lattice cannot resolve the continuation region near equal spots.
    fn short_wait(&self, exchange_vol: T) -> Option<(T, T, T)> {
        let q = self.dividend_yield;
        let c = exchange_vol * (exchange_vol / q) * 0.125;
        if !(c.val().is_finite() && c.val() > 0.) {
            return None;
        }
        // Choose a feasible date near the maximum of the zero-strike bound.
        // Its stationary point satisfies z Phi(z) = c phi(z).
        let mut z = c.min_val(T::one());
        for _ in 0..8 {
            let (p, d) = (z.norm_cdf(), z.norm_pdf());
            z -= (z * p - c * d) / (p + z * d * (T::one() + c));
        }
        let root = z * 2. / exchange_vol;
        let wait = root * root;
        if wait.val() <= 0. || wait.val() >= self.maturity_years.val() {
            return None;
        }
        let weight = (-q * wait).exp() * z.norm_cdf();
        let interest = -self.strike_price * (-self.risk_free_rate * wait).exp_m1();
        Some((wait, weight, interest))
    }

    // Exercise must dominate the European continuation and earn at least
    // the interest on the strike. Solve C_E(x,S2,tau) = x-K by Newton.
    fn boundary_bound(&self, tau: T, exchange_vol: T) -> T {
        let (s2, k, r, q, vol) = (
            self.spot_asset_2,
            self.strike_price,
            self.risk_free_rate,
            self.dividend_yield,
            self.asset_volatility,
        );
        if tau.val() == 0. {
            return s2.max_val(k);
        }
        if q.val() <= 0. {
            return T::from_f64(f64::INFINITY);
        }
        let floor = s2.max_val(k).max_val(k * r / q);
        if vol.val() == 0. {
            return floor;
        }
        let sqrt_t = tau.sqrt();
        let std = vol * sqrt_t;
        let spread = exchange_vol * sqrt_t;
        if k.val() == 0. && (s2.val() == 0. || spread.val() == 0.) {
            return floor;
        }
        if self.european(floor, tau).val() <= (floor - k).val() {
            return floor;
        }
        let corr = (exchange_vol / (vol * 2.)).min_val(T::one());
        let mut x = floor;
        for _ in 0..12 {
            let delta = if k.val() == 0. {
                let lead = (x / s2).ln() / spread + spread * 0.5;
                (-q * tau).exp() * lead.norm_cdf()
            } else if s2.val() == 0. || spread.val() == 0. {
                let d1 = ((x / k).ln() + (r - q) * tau) / std + std * 0.5;
                (-q * tau).exp() * d1.norm_cdf()
            } else {
                let d1 = ((x / k).ln() + (r - q) * tau) / std + std * 0.5;
                let lead = (x / s2).ln() / spread + spread * 0.5;
                (-q * tau).exp() * bivariate_normal_cdf(d1, lead, corr)
            };
            let step = (self.european(x, tau) - (x - k)) / (T::one() - delta);
            x += step;
            if step.val().abs() <= 1e-12 * x.val() {
                break;
            }
        }
        x.max_val(floor)
    }

    // Recombining equiprobable log moves, drifted to fit the forwards.
    // The four joint probabilities reproduce the log-return correlation.
    fn exercise_gains(&self, steps: usize) -> ([T; 4], bool) {
        let dt = self.maturity_years / steps as f64;
        let jump = self.asset_volatility * dt.sqrt();
        let drift = (self.risk_free_rate - self.dividend_yield) * dt
            - ((jump.exp() + (-jump).exp()) * 0.5).ln();
        let quarter = (-self.risk_free_rate * dt).exp() * 0.25;
        let same = (T::one() + self.asset_correlation) * quarter;
        let opposite = (T::one() - self.asset_correlation) * quarter;
        // First column is the Snell envelope. The other four carry discounted
        // exercise gains per quarter, including gains at descendant nodes.
        let stride = steps + 1;
        let mut nodes = vec![[T::zero(); 5]; stride * stride];
        let mut factors = vec![T::zero(); stride];
        let mut exercise_now = false;
        for n in (0..=steps).rev() {
            for (i, f) in factors[..=n].iter_mut().enumerate() {
                *f = (drift * n as f64 + jump * (2. * i as f64 - n as f64)).exp();
            }
            for i in 0..=n {
                let first = self.spot_asset_1 * factors[i];
                for (j, &f) in factors[..=n].iter().enumerate() {
                    let index = i * stride + j;
                    let intrinsic = (first.max_val(self.spot_asset_2 * f) - self.strike_price)
                        .max_val(T::zero());
                    if n == steps {
                        nodes[index][0] = intrinsic;
                        continue;
                    }
                    let bucket = (steps - 1 - n) / (steps / 4) + 1;
                    let mut row = [T::zero(); 5];
                    for (m, cell) in row[..=bucket].iter_mut().enumerate() {
                        *cell = (nodes[index][m] + nodes[index + stride + 1][m]) * same
                            + (nodes[index + 1][m] + nodes[index + stride][m]) * opposite;
                    }
                    if intrinsic.val() > row[0].val() {
                        row[bucket] += intrinsic - row[0];
                        row[0] = intrinsic;
                        exercise_now |= n == 0;
                    }
                    nodes[index] = row;
                }
            }
        }
        let [_, a, b, c, d] = nodes[0];
        ([a, b, c, d], exercise_now)
    }
}

/// Estimate the American premium over the Stulz European control with a
/// 48-step correlated binomial lattice. This is a fixed-resolution estimate.
/// The four boundary diagnostics are lower bounds from European continuation,
/// independent of the lattice exercise decisions. At known ordering use a
/// single American call and allocate its premium by the lattice gain weights.
pub fn evaluate_broadie_detemple_multi_asset_american_max_option<T: Real>(
    cfg: &BroadieDetempleMultiAssetAmericanMaxOptionConfig<T>,
) -> BroadieDetempleMultiAssetAmericanMaxOptionReport<T> {
    let (a, b, k, r, q, v, rho, t) = (
        cfg.spot_asset_1,
        cfg.spot_asset_2,
        cfg.strike_price,
        cfg.risk_free_rate,
        cfg.dividend_yield,
        cfg.asset_volatility,
        cfg.asset_correlation,
        cfg.maturity_years,
    );
    let valid = [a, b, k, r, q, v, rho, t]
        .iter()
        .all(Real::all_lanes_finite)
        && a.val() >= 0.
        && b.val() >= 0.
        && k.val() >= 0.
        && v.val() >= 0.
        && rho.val().abs() <= 1.
        && t.val() >= 0.;
    if !valid {
        let nan = T::from_f64(f64::NAN);
        return BroadieDetempleMultiAssetAmericanMaxOptionReport {
            european_max_call_value: nan,
            multi_asset_early_exercise_premium: nan,
            american_max_call_value: nan,
            continuation_corridor_exchange_option_wedge: nan,
            boundary_profile: [BroadieDetempleExerciseRegionPoint {
                remaining_maturity: nan,
                asset_1_exercise_boundary: nan,
                early_exercise_premium_slice: nan,
            }; 4],
        };
    }
    let exchange_vol = correlated_difference_std_dev(v, v, rho);
    let leader = a.max_val(b);
    let exchange_time = black_scholes_price(a.min_val(b), leader, exchange_vol, t, q, q, true);
    let european = cfg.european(a, t);
    let intrinsic = (leader - k).max_val(T::zero());
    let active = t.val() > 0. && q.val() > 0.;
    let (mut gains, exercise_now) = if active {
        cfg.exercise_gains(if v.val() == 0. { 4 } else { 48 })
    } else {
        ([T::zero(); 4], false)
    };
    let sum = gains.iter().fold(T::zero(), |x, &y| x + y);
    let single_asset = active && (exchange_vol.val() == 0. || a.val() == 0. || b.val() == 0.);
    let single = if single_asset && k.val() > 0. {
        price_qd_fp_american(
            &QdAmericanSpec {
                option_type: OptionType::Call,
                spot: leader,
                strike: k,
                rate: r,
                div_yield: q,
                vol: v,
                expiry: t,
            },
            QdFpScheme::Accurate,
            QdFpEquation::Auto,
        )
        .ok()
    } else {
        None
    };
    let mut american = if let Some(p) = &single {
        if leader.val() >= p.boundary.boundary_at_tau(t).val() {
            intrinsic
        } else {
            p.price
        }
    } else if single_asset && k.val() == 0. {
        intrinsic
    } else if exercise_now {
        intrinsic.max_val(european)
    } else {
        (european + sum).max_val(intrinsic)
    };
    let short_wait = if active && !single_asset {
        cfg.short_wait(exchange_vol)
    } else {
        None
    };
    if let Some((_, weight, interest)) = short_wait {
        american = american.max_val((a * weight + b * weight - k) + interest);
    }
    let premium = american - european;
    if sum.val() > 0. {
        gains = gains.map(|g| g * (premium / sum));
    } else {
        gains[0] = premium;
    }
    // At longer tenors waiting to any earlier diagnostic date is still
    // available. Keep the strongest lower bound seen so far.
    let mut bound = k.max_val(b);
    let boundary_profile = core::array::from_fn(|i| {
        let tau = t * ((i + 1) as f64 * 0.25);
        let boundary = if let Some(p) = &single {
            p.boundary.boundary_at_tau(tau).max_val(b)
        } else {
            cfg.boundary_bound(tau, exchange_vol)
        };
        if let Some((wait, weight, interest)) = short_wait
            && wait.val() <= tau.val()
            && weight.val() < 1.
        {
            // x - K must also dominate the short-wait payoff.
            bound = bound.max_val((b * weight + interest) / (T::one() - weight));
        }
        bound = bound.max_val(boundary);
        BroadieDetempleExerciseRegionPoint {
            remaining_maturity: tau,
            asset_1_exercise_boundary: bound,
            early_exercise_premium_slice: gains[i],
        }
    });
    BroadieDetempleMultiAssetAmericanMaxOptionReport {
        european_max_call_value: european,
        multi_asset_early_exercise_premium: premium,
        american_max_call_value: american,
        continuation_corridor_exchange_option_wedge: exchange_time,
        boundary_profile,
    }
}
