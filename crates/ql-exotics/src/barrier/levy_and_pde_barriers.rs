use super::discrete_and_curved::{continuous_call, upper_bridge};
use crate::ctmc_parisian::{
    RealTridiagFactor, TridiagResolventExp, invert_barrier_laplace, lo_skindilias_pair,
};
use crate::{
    AnalyticDoubleBarrierBinaryEngine, BarrierOptionSpec, BarrierType, BinaryBarrierPayoff,
    DoubleBarrierBinarySettlement, DoubleBarrierBinarySpec, DoubleBarrierOptionSpec,
    DoubleBarrierType, MonitoringFrequency, OptionType, digital_american::touch_probability,
    price_barrier_option, price_double_barrier_option,
};
use ql_ad::Real;
use ql_math::{
    brent_solve_ad_analytic,
    ou_moments::decay_ratio,
    scaled_math::{hypot, log_ratio},
};
use ql_models::{Complex, complex_expm1};
use ql_vol::black_scholes_price;

pub(super) fn corridor<T: Real>(
    spot: T,
    barrier_lo: T,
    barrier_hi: T,
    rate: T,
    div_yield: T,
    vol: T,
    expiry: T,
) -> DoubleBarrierBinarySpec<T> {
    DoubleBarrierBinarySpec {
        payoff_type: BinaryBarrierPayoff::CashOrNothing { cash: T::one() },
        settlement: DoubleBarrierBinarySettlement::OneTouchAtHit,
        spot,
        barrier_lo,
        barrier_hi,
        rate,
        div_yield,
        vol,
        expiry,
    }
}

// The same killed diffusion prices both Pelsser reports and the Geman–Yor
// call. To obtain an undiscounted probability preserve the drift at r = 0.
pub(super) fn corridor_cash<T: Real>(mut spec: DoubleBarrierBinarySpec<T>, at_hit: bool) -> T {
    let (s, l, u) = (spec.spot, spec.barrier_lo, spec.barrier_hi);
    if s.val() <= l.val() || s.val() >= u.val() {
        return if at_hit { T::one() } else { T::zero() };
    }
    let carry = spec.rate - spec.div_yield;
    if spec.expiry.val() == 0. || spec.vol.val() == 0. {
        let wall = if carry.val() > 0. { u } else { l };
        let distance = log_ratio(wall, s);
        if (carry * spec.expiry).val().abs() >= distance.val().abs() {
            return if at_hit {
                (-spec.rate * (distance / carry)).exp()
            } else {
                T::zero()
            };
        }
        return if at_hit { T::zero() } else { T::one() };
    }
    if !at_hit {
        spec.rate = T::zero();
        spec.div_yield = -carry;
        spec.settlement = DoubleBarrierBinarySettlement::KnockOutAtExpiry;
    }
    AnalyticDoubleBarrierBinaryEngine::default()
        .price_scalar(&spec)
        .unwrap_or_else(|_| T::from_f64(f64::NAN))
}

pub(super) fn corridor_call<T: Real>(s: DoubleBarrierBinarySpec<T>, strike: T) -> T {
    price_double_barrier_option(&DoubleBarrierOptionSpec {
        option_type: OptionType::Call,
        barrier_type: DoubleBarrierType::KnockOut,
        spot: s.spot,
        strike,
        barrier_lo: s.barrier_lo,
        barrier_hi: s.barrier_hi,
        rate: s.rate,
        div_yield: s.div_yield,
        vol: s.vol,
        expiry: s.expiry,
        series_terms: 64,
    })
}

fn fundamental<T: Real>(s: DoubleBarrierBinarySpec<T>) -> T {
    let k = s.vol * std::f64::consts::PI / log_ratio(s.barrier_hi, s.barrier_lo);
    k * k * 0.5
}

/// Input specification for the Pelsser (2000, *Finance and Stochastics* 4(1),
/// "Pricing double barrier options using Laplace transforms") Eigenfunction Contour-Laplace Double-Barrier Knock-Out & Rebate
/// Option engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PelsserLaplaceDoubleBarrierKnockoutSpec<T: Real> {
    /// Current spot price $S_0 \in (L, U)$.
    pub spot_price_s0: T,
    /// Lower knock-out barrier $L > 0$.
    pub lower_barrier_l: T,
    /// Upper knock-out barrier $U > L$.
    pub upper_barrier_u: T,
    /// Cash rebate paid upon barrier hit $R_{\text{rebate}} \ge 0$.
    pub knockout_rebate_r_reb: T,
    /// Risk-free interest rate $r > 0$.
    pub risk_free_rate_r: T,
    /// Continuous dividend yield $q \ge 0$.
    pub dividend_yield_q: T,
    /// Volatility $\sigma > 0$.
    pub volatility_sigma: T,
    /// Option maturity in years $T > 0$.
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_pelsser_laplace_double_barrier_knockout_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PelsserLaplaceDoubleBarrierKnockoutAnalytics<T: Real> {
    /// Log-corridor width $w = \ln(U / L) > 0$.
    pub log_corridor_width: T,
    /// Pelsser Laplace-inversion double-barrier survival probability $P_{\text{surv}}(S_0, T)$.
    pub double_barrier_survival_probability: T,
    /// Present value of knock-out rebate payment $V_{\text{rebate}}(S_0, T)$.
    pub discounted_knockout_rebate_value: T,
    /// Total double-barrier corridor note + rebate fair value $V_{\text{Pelsser}}$.
    pub pelsser_double_barrier_total_value: T,
}

/// Evaluates the Pelsser (2000, *Finance and Stochastics* 4(1)) analytical
/// Laplace-transform residue expansion for a double-barrier corridor survival
/// claim. The note pays 100 at expiry on survival or the rebate at first hit.
#[inline(always)]
pub fn evaluate_pelsser_laplace_double_barrier_knockout_option<T: Real>(
    spec: &PelsserLaplaceDoubleBarrierKnockoutSpec<T>,
) -> PelsserLaplaceDoubleBarrierKnockoutAnalytics<T> {
    let c = corridor(
        spec.spot_price_s0,
        spec.lower_barrier_l,
        spec.upper_barrier_u,
        spec.risk_free_rate_r,
        spec.dividend_yield_q,
        spec.volatility_sigma,
        spec.maturity_years_t,
    );
    let p = corridor_cash(c, false);
    let rebate = spec.knockout_rebate_r_reb * corridor_cash(c, true);
    PelsserLaplaceDoubleBarrierKnockoutAnalytics {
        log_corridor_width: log_ratio(c.barrier_hi, c.barrier_lo),
        double_barrier_survival_probability: p,
        discounted_knockout_rebate_value: rebate,
        pelsser_double_barrier_total_value: p * 100. * (-c.rate * c.expiry).exp() + rebate,
    }
}

/// Input specification for the Kou & Wang (2003, *Advances in Applied
/// Probability* 35(2), 504–531, "First Passage Times of a Jump Diffusion
/// Process") Double-Exponential Jump-Diffusion First-Passage Barrier Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KouWangJumpFirstPassageBarrierSpec<T: Real> {
    /// Underlying spot price $S_0 > 0$.
    pub spot_price_s0: T,
    /// Upper barrier level $H > S_0$.
    pub upper_barrier_h: T,
    /// Risk-free discount rate $r > 0$.
    pub risk_free_rate_r: T,
    /// Diffusive volatility $\sigma > 0$.
    pub diffusive_volatility_sigma: T,
    /// Poisson jump arrival intensity $\lambda_J > 0$.
    pub jump_intensity_lambda: T,
    /// Probability of an upward exponential jump $p \in (0, 1)$.
    pub upward_jump_probability_p: T,
    /// Upward exponential jump rate parameter $\eta_1 > 1$.
    pub upward_jump_decay_eta1: T,
    /// Downward exponential jump rate parameter $\eta_2 > 0$.
    pub downward_jump_decay_eta2: T,
}

/// Analytics returned by [`evaluate_kou_wang_double_exponential_jump_first_passage_barrier`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KouWangJumpFirstPassageBarrierAnalytics<T: Real> {
    /// Smaller positive root $\beta_{1,r} \in (0, \eta_1)$ of $G(x) = r$.
    pub first_positive_levy_root_beta1: T,
    /// Larger positive root $\beta_{2,r} \in (\eta_1, \infty)$ of $G(x) = r$.
    pub second_positive_levy_root_beta2: T,
    /// Exact first-passage Laplace transform (perpetual One-Touch price) $\mathbb{E}[e^{-r\tau_b}]$.
    pub first_passage_laplace_transform: T,
    /// Expected discounted jump overshoot rebate $\mathbb{E}[e^{-r\tau_b}(X_{\tau_b} - b)\mathbb{I}_{\{X_{\tau_b} > b\}}]$.
    pub expected_discounted_jump_overshoot: T,
}

/// Evaluates the Kou & Wang (2003, *AAP* 35(2), Theorem 3.1) exact first-passage
/// Laplace transform and jump-overshoot distribution for a double-exponential
/// jump-diffusion $X_t = \ln(S_t/S_0)$ crossing upper log-barrier
/// $b = \ln(H/S_0) > 0$. The martingale condition fixes $\beta_{1,r}=1$.
/// Factor it out and solve monotonically for $d=\beta_{2,r}-\eta_1$.
/// At zero upward intensity use the continuous limit $d=0$.
/// The two roots yield
/// $$\mathbb{E}\left[e^{-r\tau_b}\right] = \frac{\eta_1 - \beta_{1,r}}{\eta_1}\frac{\beta_{2,r}}{\beta_{2,r} - \beta_{1,r}}e^{-\beta_{1,r}b} + \frac{\beta_{2,r} - \eta_1}{\eta_1}\frac{\beta_{1,r}}{\beta_{2,r} - \beta_{1,r}}e^{-\beta_{2,r}b},$$
/// $$\mathbb{E}\left[e^{-r\tau_b}(X_{\tau_b} - b)\right] = \frac{(\eta_1 - \beta_{1,r})(\beta_{2,r} - \eta_1)}{\eta_1^2(\beta_{2,r} - \beta_{1,r})}\left(e^{-\beta_{1,r}b} - e^{-\beta_{2,r}b}\right).$$
#[inline]
pub fn evaluate_kou_wang_double_exponential_jump_first_passage_barrier<T: Real>(
    spec: &KouWangJumpFirstPassageBarrierSpec<T>,
) -> KouWangJumpFirstPassageBarrierAnalytics<T> {
    let (spot, barrier) = (spec.spot_price_s0, spec.upper_barrier_h);
    let (eta, down) = (spec.upward_jump_decay_eta1, spec.downward_jump_decay_eta2);
    let (r, vol) = (spec.risk_free_rate_r, spec.diffusive_volatility_sigma);
    let (lambda, p) = (spec.jump_intensity_lambda, spec.upward_jump_probability_p);
    let invalid = || T::from_f64(f64::NAN);
    if ![spot, barrier, r, vol, lambda, p, eta, down]
        .iter()
        .all(|x| x.all_lanes_finite())
        || spot.val() <= 0.
        || barrier.val() <= 0.
        || r.val() < 0.
        || vol.val() < 0.
        || lambda.val() < 0.
        || !(0. ..=1.).contains(&p.val())
        || eta.val() <= 1.
        || down.val() <= 0.
    {
        return KouWangJumpFirstPassageBarrierAnalytics {
            first_positive_levy_root_beta1: invalid(),
            second_positive_levy_root_beta2: invalid(),
            first_passage_laplace_transform: invalid(),
            expected_discounted_jump_overshoot: invalid(),
        };
    }
    let a = vol * vol * 0.5;
    let b = lambda * (T::one() - p) / (down + 1.);
    let c = lambda * p / (eta - 1.);
    let span = eta + down;
    // (G(x)−r)(x−η₁)/(x(x−1)), where x=η₁+d. All three
    // d-dependent terms increase, and the linear one bounds the root.
    let d = if a.val() == 0. && (r + b).val() <= c.val() {
        if c.val() > 0. {
            T::from_f64(f64::INFINITY)
        } else {
            T::zero()
        }
    } else {
        let mut upper = if a.val() > 0. {
            c.val() / a.val()
        } else {
            f64::INFINITY
        };
        if (r + b).val() > c.val() {
            upper = upper.min(c.val() / (r + b - c).val() * span.val());
        }
        let residual = |d: T| {
            if d.val() > span.val() {
                a * d + (r + b - c) - (r * (eta / (eta + d)) + b * (span / (span + d)))
            } else {
                (a * d - c) + r * (d / (eta + d)) + b * (d / (span + d))
            }
        };
        let derivatives = |d: f64| {
            let slope = |weight: T, x: T| (weight * (x / (x + d))) / (x + d);
            let u = slope(r, eta);
            let v = slope(b, span);
            (
                a + u + v,
                -2. * (u.val() / (eta.val() + d) + v.val() / (span.val() + d)),
            )
        };
        brent_solve_ad_analytic(
            residual,
            derivatives,
            0.,
            (2. * upper).min(f64::MAX),
            0.,
            128,
        )
        .unwrap_or_else(|_| invalid())
    };
    let (touch, overshoot) = if spot.val() >= barrier.val() {
        (T::one(), T::zero())
    } else if a.val() == 0. && (r + b + c).val() == 0. {
        (T::zero(), T::zero())
    } else {
        let ratio = spot / barrier;
        let gap = eta - 1. + d;
        let (part, loss) = if d.val() == f64::INFINITY {
            (T::one(), T::one())
        } else {
            (d / gap, -(-gap * log_ratio(barrier, spot)).exp_m1())
        };
        let weight = part / eta;
        let hit = if weight.val() > 0.5 {
            let w1 = (eta - 1.) / eta * (T::one() + T::one() / gap);
            let second = if d.val() == f64::INFINITY {
                T::zero()
            } else {
                (-gap * log_ratio(barrier, spot)).exp()
            };
            w1 + weight * second
        } else {
            T::one() - weight * loss
        };
        (ratio * hit, ratio * ((eta - 1.) / eta) * weight * loss)
    };
    KouWangJumpFirstPassageBarrierAnalytics {
        first_positive_levy_root_beta1: T::one(),
        second_positive_levy_root_beta2: eta + d,
        first_passage_laplace_transform: touch,
        expected_discounted_jump_overshoot: overshoot,
    }
}

/// Input specification for the Davydov & Linetsky (2001, *Management Science*
/// 47(7), 949–965, "Pricing and Hedging Path-Dependent Options under the CEV
/// Process") Constant Elasticity of Variance (CEV) Sturm–Liouville Eigenfunction
/// Barrier Option Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DavydovLinetskyCevBarrierSpec<T: Real> {
    /// Underlying spot price $S_0 > 0$.
    pub spot_price_s0: T,
    /// Option strike price $K > 0$.
    pub strike_price_k: T,
    /// Upper knockout barrier $U > S_0$.
    pub upper_knockout_barrier_u: T,
    /// Risk-free interest rate $r > 0$.
    pub risk_free_rate_r: T,
    /// CEV local volatility scale parameter at spot $\sigma_0 = \delta S_0^\beta > 0$.
    pub local_volatility_at_spot_sigma0: T,
    /// CEV elasticity parameter $\beta < 0$ (leverage skew).
    pub cev_elasticity_beta: T,
    /// Time to maturity in years $T > 0$.
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_davydov_linetsky_cev_eigenfunction_barrier_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DavydovLinetskyCevBarrierAnalytics<T: Real> {
    /// Transformed Bessel radial distance to the upper barrier $y(U) - y(S_0)$.
    pub bessel_radial_barrier_distance: T,
    /// First Sturm–Liouville Dirichlet eigenvalue $\lambda_1^{\text{CEV}} > 0$.
    pub leading_sturm_liouville_eigenvalue: T,
    /// Survival probability against upper barrier knockout under CEV skew.
    pub cev_barrier_survival_probability: T,
    /// Davydov–Linetsky CEV up-and-out call option price.
    pub davydov_linetsky_cev_up_and_out_call_price: T,
}

// With b=−β, z=(S/U)^b and a=σ(U)²/2, factor the regular solution
// S exp(−r⁺z²/(2ab)) from the eigenfunction. The remaining even radial
// problem has a reflecting origin and a single Dirichlet wall at z=1.
fn cev_decay<T: Real>(a: T, b: T, r: T, n: usize) -> T {
    let shift = if r.val() > 0. { r * b * 2. } else { -r };
    if a.val() == 0. {
        return shift;
    }
    let dx = T::from_f64(1. / n as f64);
    let diffusion = a * b * b * 2.;
    let rates: Vec<_> = (0..n)
        .map(|i| {
            if i == 0 {
                return (T::zero(), a * b * (b * 2. + 1.) * 2. / (dx * dx));
            }
            let z = dx * i as f64;
            let drift = b * (a * (b + 1.) / z - r.abs() * z);
            lo_skindilias_pair(drift, diffusion, dx, dx)
        })
        .collect();
    // Sturm count by shifted pivots. The first loss of positive
    // definiteness brackets the lowest eigenvalue. Never form a determinant.
    let below = |x: f64| {
        let mut p = rates[0].1.val();
        let mut u = x;
        for &(down, up) in &rates[1..] {
            if u >= p {
                return false;
            }
            u = x + down.val() * (u / (p - u));
            p = up.val();
        }
        u < p
    };
    let mut lo = 0.;
    let mut hi = rates[0].1.val();
    if !hi.is_finite() {
        return T::from_f64(f64::NAN);
    }
    loop {
        let mid = lo + (hi - lo) * 0.5;
        if mid == lo || mid == hi {
            break;
        }
        if hi <= shift.val() * f64::EPSILON {
            return shift;
        }
        if below(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    // Two implicit corrections at the scalar root lift its gradient and
    // Hessian without recording the bisection on the caller's tape.
    let mut x = T::from_f64(lo);
    for _ in 0..2 {
        let mut p = rates[0].1;
        let mut u = x;
        let mut slope = T::one();
        for &(down, up) in &rates[1..] {
            let ratio = down / (p - u);
            slope = T::one() + ratio * (p / (p - u)) * slope;
            u = x + ratio * u;
            p = up;
        }
        x += (p - u) / slope;
    }
    x + shift
}

fn interpolating_mass<T: Real>(x: T, n: usize) -> Vec<T> {
    let j = (x.val().floor() as usize).saturating_sub(1).min(n - 4);
    let z = x - j as f64;
    let mut out = vec![T::zero(); n];
    out[j] = -(z - 1.) * (z - 2.) * (z - 3.) / 6.;
    out[j + 1] = z * (z - 2.) * (z - 3.) * 0.5;
    out[j + 2] = -z * (z - 1.) * (z - 3.) * 0.5;
    out[j + 3] = z * (z - 1.) * (z - 2.) / 6.;
    out
}

// Propagate one distribution on the normalized stock grid [0,1].
// The transpose retains mass absorbed at zero and loses mass at U.
fn cev_terminal<T: Real>(limits: [T; 2], strike: T, width: T, b: T, carry: T, n: usize) -> (T, T) {
    let [lo, hi] = limits;
    let span = hi - lo;
    let s = -lo / span;
    let k = (strike - lo) / span;
    let sig = width / span;
    let drift = carry / span;
    let h = T::from_f64(1. / n as f64);
    let mut down = Vec::with_capacity(n - 1);
    let mut up = Vec::with_capacity(n - 1);
    let mut diag = Vec::with_capacity(n);
    diag.push(T::zero());
    up.push(T::zero());
    for i in 1..n {
        let y = h * i as f64;
        let asset = lo + 1. + span * y;
        let var = sig * sig * asset.pow((T::one() - b) * 2.);
        let (m, p) = lo_skindilias_pair(drift * asset, var, h, h);
        down.push(m);
        if i + 1 < n {
            up.push(p);
        }
        diag.push(-m - p);
    }
    let Ok(op) = TridiagResolventExp::build(&up, &diag, &down, T::one(), 48) else {
        return (T::from_f64(f64::NAN), T::from_f64(f64::NAN));
    };
    let mut initial = interpolating_mass(s / h, n + 1);
    initial.pop();
    let mut survival = T::zero();
    let mut call = T::zero();
    for (i, p) in op.apply_real(&initial).into_iter().enumerate() {
        survival += p;
        if i > 0 && k.val() < 1. {
            // Integrate the kink against a linear hat on each cell.
            let d = h * i as f64 - k;
            let tent = (T::one() - d.abs() / h).max_val(T::zero());
            call += p * (d.max_val(T::zero()) + h * tent * tent * tent / 6.);
        }
    }
    (survival, span * call)
}

/// Davydov–Linetsky (2003), section 3.3. The principal eigenvalue
/// excludes discounting, as in equation (81). Use a radial Sturm solve
/// for the spectrum and an extrapolated tridiagonal diffusion for prices.
/// At β=0 report the lower edge of the continuous spectrum.
#[inline]
pub fn evaluate_davydov_linetsky_cev_eigenfunction_barrier_option<T: Real>(
    spec: &DavydovLinetskyCevBarrierSpec<T>,
) -> DavydovLinetskyCevBarrierAnalytics<T> {
    let (s, k, u) = (
        spec.spot_price_s0,
        spec.strike_price_k,
        spec.upper_knockout_barrier_u,
    );
    let (r, t) = (spec.risk_free_rate_r, spec.maturity_years_t);
    let (v, b) = (
        spec.local_volatility_at_spot_sigma0,
        -spec.cev_elasticity_beta,
    );
    let d = log_ratio(u, s);
    let vol = v * (-b * d).exp();
    let a = vol * vol * 0.5;
    let extrapolate = |x: T, y: T| (y * 4. - x) / 3.;
    let decay = if b.val() == 0. {
        if v.val() == 0. && r.val() == 0. {
            T::zero()
        } else {
            let drift = (r - a) / v;
            drift * drift * 0.5
        }
    } else {
        extrapolate(cev_decay(a, b, r, 192), cev_decay(a, b, r, 384))
    };
    let (survival, price) = if s.val() >= u.val() {
        (T::zero(), T::zero())
    } else if b.val() == 0. || t.val() == 0. || v.val() == 0. {
        (
            touch_probability(s, u, v, t, r, OptionType::Call, false),
            continuous_call(s, k, u, v, t, r, BarrierType::UpOut),
        )
    } else {
        let growth = r * t;
        let w = v * t.sqrt();
        // Keep a narrow law resolved even when its width is less than
        // one stock-price ulp. With a remote upper wall, discounting the
        // stock removes the drift and changes the CEV variance clock.
        let noise = w * decay_ratio(b * growth * 2.).sqrt();
        let range = |z: T| {
            if z.val() * b.val() <= -1. {
                -T::one()
            } else {
                ((z * b).ln_1p() / b).exp_m1()
            }
        };
        let remote = d.val() - growth.val().max(0.) > 12. * noise.val();
        let (bounds, strike, width, carry) = if remote {
            let diff =
                crate::digital_american::barrier_log_gap(s, k, r, T::zero(), t, log_ratio(k, s));
            (
                [range(noise * (-12.)), range(noise * 12.)],
                (-diff).exp_m1(),
                noise,
                T::zero(),
            )
        } else {
            let change = growth.min_val(T::zero()).exp_m1();
            let lower = change + (change + 1.) * range(noise * (-12.));
            ([lower, (u - s) / s], (k - s) / s, w, growth)
        };
        let solve = |n| cev_terminal(bounds, strike, width, b, carry, n);
        let (p0, v0) = solve(192);
        let (p1, v1) = solve(384);
        (
            extrapolate(p0, p1).max_val(T::zero()).min_val(T::one()),
            s * extrapolate(v0, v1).max_val(T::zero()) * (-carry).exp(),
        )
    };
    DavydovLinetskyCevBarrierAnalytics {
        bessel_radial_barrier_distance: d * decay_ratio(-b * d) / v,
        leading_sturm_liouville_eigenvalue: decay,
        cev_barrier_survival_probability: survival,
        davydov_linetsky_cev_up_and_out_call_price: price,
    }
}

/// Specification for the Fusai, Abrahams & Sgarra (2006, *Finance and
/// Stochastics* 10(1), 1–26) Wiener–Hopf factorization and z-transform
/// analytical discrete down-and-out barrier option model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FusaiAbrahamsSgarraWienerHopfBarrierSpec<T: Real> {
    /// Current underlying spot price $S_0$ (e.g., `105.0`).
    pub spot: T,
    /// Option strike $K$ (e.g., `100.0`).
    pub strike: T,
    /// Discrete down-and-out barrier $H < S_0$ (e.g., `90.0`).
    pub down_barrier: T,
    /// Risk-free interest rate $r$ (e.g., `0.04`).
    pub risk_free_rate: T,
    /// Diffusion volatility $\sigma$ (e.g., `0.22`).
    pub volatility: T,
    /// Time to maturity $T$ in years (e.g., `1.0`).
    pub maturity: T,
    /// Number of discrete monitoring dates $N_{\text{mon}}$ (e.g., `52.0`).
    pub monitoring_dates_count: T,
}

/// Analytics returned by [`evaluate_fusai_abrahams_sgarra_wiener_hopf_discrete_barrier`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FusaiAbrahamsSgarraWienerHopfBarrierAnalytics<T: Real> {
    /// First-order continuity correction to the log-barrier distance $x_{\text{WH}}$.
    pub wiener_hopf_shifted_log_distance: T,
    /// Continuous-monitoring down-and-out call value.
    pub continuous_barrier_call_price: T,
    /// Wiener–Hopf z-transform discrete-monitoring down-and-out call value.
    pub discrete_wiener_hopf_call_price: T,
    /// Discrete-monitoring survival premium over continuous monitoring.
    pub discrete_monitoring_survival_premium: T,
}

const DIRECT_DATES: usize = 512;

fn interpolate_count<T: Real, const N: usize>(count: T, run: impl Fn(usize) -> [T; N]) -> [T; N] {
    if !count.val().is_finite() || count.val() < 0. {
        return [T::from_f64(f64::NAN); N];
    }
    let n = count.val().floor() as usize;
    let a = run(n);
    if count.val() == n as f64 || n == usize::MAX {
        return a;
    }
    let b = run(n + 1);
    std::array::from_fn(|i| a[i] + (count - n as f64) * (b[i] - a[i]))
}

// Absorbed Gaussian random walk, Green–Fusai–Abrahams (2.4). Work
// in units of one log step. Absorb after every transition up to N−1,
// then integrate the final truncated call analytically.
fn monitored_call<T: Real>(spec: &FusaiAbrahamsSgarraWienerHopfBarrierSpec<T>, n: usize) -> T {
    let (s, k, h) = (spec.spot, spec.strike, spec.down_barrier);
    let (r, v, t) = (spec.risk_free_rate, spec.volatility, spec.maturity);
    let dt = t / n as f64;
    let w = v * dt.sqrt();
    let m = r * dt / w - w * 0.5;
    let x = log_ratio(s, h) / w;
    let cutoff = log_ratio(k.max_val(h), h) / w;
    let last = |spot: T, y: T| {
        if k.val() >= h.val() {
            black_scholes_price(spot, k, v, dt, r, T::zero(), true)
        } else {
            let z = y - cutoff + m;
            spot * (z + w).norm_cdf() - k * (-r * dt).exp() * z.norm_cdf()
        }
    };
    if n == 1 {
        return last(s, x);
    }
    // For a large variance or carry keep cash and stock in their own
    // measures. Each centered transition grid then has bounded extent.
    if v.val() * t.val().sqrt() > 6. || (r.val() * t.val()).abs() > 100. {
        let probability =
            |drift: T| absorbed_walk(x, drift, n, 0., |y| (y - cutoff + drift).norm_cdf());
        return s * probability(m + w) - k * (-r * t).exp() * probability(m);
    }
    let value = absorbed_walk(x, m, n, w.val() * n as f64, |y| last(h * (w * y).exp(), y));
    value * (-r * dt * ((n - 1) as f64)).exp()
}

fn absorbed_walk<T: Real>(x: T, m: T, n: usize, shift: f64, last: impl Fn(T) -> T) -> T {
    // Use a moving grid in centered coordinates. Its lower edge follows
    // the true wall and both outer tails are beyond twelve deviations.
    let radius = 12. * (n as f64).sqrt();
    let high = radius + shift;
    let low = |i: usize| (-x.val() - m.val() * i as f64).max(-radius);
    let rule = ql_math::quadrature::gauss_legendre(8);
    let nodes = |lo: f64| {
        let panels = ((high - lo) * 0.5).ceil().max(0.) as usize;
        (0..panels)
            .flat_map(|i| {
                rule.nodes()
                    .iter()
                    .zip(rule.weights())
                    .map(move |(&z, &weight)| (lo + (2 * i + 1) as f64 + z, weight))
            })
            .collect::<Vec<_>>()
    };
    let mut grid = nodes(low(1));
    let mut mass: Vec<_> = grid
        .iter()
        .map(|&(z, weight)| {
            let p = z.norm_pdf() * weight;
            [p, z * p, (z * z - 1.) * p]
        })
        .collect();
    for step in 2..n {
        let next = nodes(low(step));
        let mut values = Vec::with_capacity(next.len());
        let (mut left, mut right) = (0, 0);
        for &(z, weight) in &next {
            while left < grid.len() && grid[left].0 < z - 10. {
                left += 1;
            }
            while right < grid.len() && grid[right].0 <= z + 10. {
                right += 1;
            }
            let mut out = [0.; 3];
            for (&(y, _), p) in grid[left..right].iter().zip(&mass[left..right]) {
                let a = (z - y).norm_pdf();
                for j in 0..3 {
                    out[j] += a * p[j];
                }
            }
            values.push(out.map(|p| p * weight));
        }
        grid = next;
        mass = values;
    }

    // Only the first transition depends on x at fixed physical nodes.
    // Carry derivatives follow from the exact terminal drift tilt. Keep
    // the dense convolution off the caller's tape.
    let steps = (n - 1) as f64;
    let dx = x - x.val();
    let dm = m - m.val();
    let mut value = T::zero();
    for ((z, _), [p, d, d2]) in grid.into_iter().zip(mass) {
        let y = T::from_f64(z + x.val() + m.val() * steps);
        let density = T::from_f64(p) + dx * (T::from_f64(d) + dx * (0.5 * d2));
        let tilt = (dm * (T::from_f64(z) - dx - dm * (steps * 0.5))).exp();
        value += density * tilt * last(y);
    }
    value
}

/// Evaluates the Fusai, Abrahams & Sgarra (2006) Wiener–Hopf discrete
/// down-and-out barrier call option price and its discrete-monitoring
/// survival premium over continuous barrier monitoring. Evaluate the
/// half-line recursion directly through 512 dates. Fractional counts blend
/// neighboring schedules. Beyond this range use the leading continuous
/// barrier shift from the asymptotic expansion of the Wiener–Hopf solution.
#[inline(always)]
pub fn evaluate_fusai_abrahams_sgarra_wiener_hopf_discrete_barrier<T: Real>(
    spec: &FusaiAbrahamsSgarraWienerHopfBarrierSpec<T>,
) -> FusaiAbrahamsSgarraWienerHopfBarrierAnalytics<T> {
    let (s, k, h) = (spec.spot, spec.strike, spec.down_barrier);
    let (r, v, t) = (spec.risk_free_rate, spec.volatility, spec.maturity);
    let n = spec.monitoring_dates_count.max_val(T::one());
    let continuous = continuous_call(s, k, h, v, t, r, BarrierType::DownOut);
    let shift = if t.val() > 0. {
        v * (t / n).sqrt() * crate::BGK_BETA
    } else {
        T::zero()
    };
    let [discrete] = if s.val() <= h.val() || v.val() == 0. || t.val() == 0. {
        [continuous]
    } else {
        interpolate_count(n, |m| {
            [if m > DIRECT_DATES {
                continuous_call(s, k, h * (-shift).exp(), v, t, r, BarrierType::DownOut)
            } else {
                monitored_call(spec, m)
            }]
        })
    };
    FusaiAbrahamsSgarraWienerHopfBarrierAnalytics {
        wiener_hopf_shifted_log_distance: log_ratio(s, h) + shift,
        continuous_barrier_call_price: continuous,
        discrete_wiener_hopf_call_price: discrete,
        discrete_monitoring_survival_premium: discrete - continuous,
    }
}

/// Configuration for Gobet (2000) killed diffusion Euler weak approximation barrier bias correction.
///
/// Reference: Gobet, E. (2000), "Weak Approximation of Killed Diffusion Using Euler Schemes",
/// *Stochastic Processes and their Applications* 87(2), 167–197.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GobetKilledDiffusionBarrierBiasCorrectionConfig<T: Real> {
    /// Initial underlying spot price `S_0`.
    pub spot_price: T,
    /// Upper knockout barrier `B > S_0`.
    pub upper_knockout_barrier: T,
    /// Option strike price `K`.
    pub strike_price: T,
    /// Local diffusion volatility `\sigma(B)` evaluated at the knockout boundary.
    pub boundary_local_volatility: T,
    /// Risk-free drift rate `r`.
    pub risk_free_rate: T,
    /// Time to maturity `T` in years.
    pub maturity_years: T,
    /// Number of discrete Euler time steps `N_steps`.
    pub euler_time_steps: T,
}

/// Time-step resolution point for [`GobetKilledDiffusionBarrierBiasCorrectionReport`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GobetStepResolutionPoint<T: Real> {
    /// Step count `N_k`.
    pub step_count: T,
    /// Uncorrected discrete Euler barrier price (overstates survival due to O(1/\sqrt{N}) bias).
    pub uncorrected_euler_price: T,
    /// Gobet (2000) boundary-shifted / Brownian-bridge corrected price (O(1/N) weak error).
    pub gobet_corrected_price: T,
}

/// Output report for [`evaluate_gobet_killed_diffusion_barrier_bias_correction`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GobetKilledDiffusionBarrierBiasCorrectionReport<T: Real> {
    /// Continuous-monitoring killed diffusion reference price `V_{\text{cont}}`.
    pub continuous_killed_diffusion_price: T,
    /// Uncorrected discrete Euler price `V_{\text{Euler}}^{(N)}` with `O(N^{-1/2})` boundary overshoot bias.
    pub uncorrected_euler_price: T,
    /// Gobet (2000) half-order `O(N^{-1/2})` weak error bias wedge (`V_{\text{Euler}}^{(N)} - V_{\text{cont}}`).
    pub half_order_euler_boundary_bias: T,
    /// Gobet boundary layer shift `\beta_0 \sigma(B) B \sqrt{T/N}` with `\beta_0 = -\zeta(1/2)/\sqrt{2\pi} \approx 0.5826`.
    pub gobet_boundary_layer_shift: T,
    /// 4-resolution convergence profile (`N_k in {16, 64, 256, 1024}`).
    pub resolution_profile: [GobetStepResolutionPoint<T>; 4],
}

// The log-Euler transition is exact under constant volatility. Bridge
// conditioning therefore gives the continuous value at every resolution.
// Approximate endpoint-only monitoring by the leading boundary displacement.
fn gobet_endpoint<T: Real>(s: T, k: T, b: T, v: T, t: T, r: T, dt: T) -> (T, T) {
    let move_log = if dt.val() == 0. {
        T::zero()
    } else {
        v * dt.sqrt() * crate::BGK_BETA
    };
    let endpoint = if s.val() >= b.val() || k.val() >= b.val() {
        T::zero()
    } else {
        continuous_call(s, k, b * move_log.exp(), v, t, r, BarrierType::UpOut)
    };
    (endpoint, b * move_log)
}

/// Gobet (2000) with constant boundary volatility. The log-Euler bridge
/// price is exact here. Endpoint-only prices use the leading BGK shift.
#[inline]
pub fn evaluate_gobet_killed_diffusion_barrier_bias_correction<T: Real>(
    cfg: &GobetKilledDiffusionBarrierBiasCorrectionConfig<T>,
) -> GobetKilledDiffusionBarrierBiasCorrectionReport<T> {
    let (s, k, b) = (cfg.spot_price, cfg.strike_price, cfg.upper_knockout_barrier);
    let (v, t, r) = (
        cfg.boundary_local_volatility,
        cfg.maturity_years,
        cfg.risk_free_rate,
    );
    let exact = continuous_call(s, k, b, v, t, r, BarrierType::UpOut);
    let values = |n| gobet_endpoint(s, k, b, v, t, r, t / n);
    let (endpoint, shift) = values(cfg.euler_time_steps);
    let resolution_profile = [16., 64., 256., 1024.].map(|n| {
        let step_count = T::from_f64(n);
        GobetStepResolutionPoint {
            step_count,
            uncorrected_euler_price: values(step_count).0,
            gobet_corrected_price: exact,
        }
    });
    GobetKilledDiffusionBarrierBiasCorrectionReport {
        continuous_killed_diffusion_price: exact,
        uncorrected_euler_price: endpoint,
        half_order_euler_boundary_bias: endpoint - exact,
        gobet_boundary_layer_shift: shift,
        resolution_profile,
    }
}

/// Configuration for Geman & Yor (1996) probabilistic Laplace-transform
/// double-barrier knock-out option valuation.
///
/// Reference: Geman, H., & Yor, M. (1996), "Pricing and Hedging Double-Barrier
/// Options: A Probabilistic Approach", *Mathematical Finance* 6(4), 365–378.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GemanYorDoubleBarrierLaplaceConfig<T: Real> {
    /// Initial underlying spot price $S_0 \in (L, U)$.
    pub spot_price: T,
    /// Lower knock-out barrier $L < S_0$.
    pub lower_knockout_barrier: T,
    /// Upper knock-out barrier $U > S_0$.
    pub upper_knockout_barrier: T,
    /// Option strike price $K \in (L, U)$.
    pub strike_price: T,
    /// Underlying volatility $\sigma > 0$.
    pub volatility: T,
    /// Risk-free interest rate $r$.
    pub risk_free_rate: T,
    /// Time to maturity $T$ in years.
    pub maturity_years: T,
}

impl Default for GemanYorDoubleBarrierLaplaceConfig<f64> {
    fn default() -> Self {
        Self {
            spot_price: 100.0,
            lower_knockout_barrier: 82.0,
            upper_knockout_barrier: 122.0,
            strike_price: 98.0,
            volatility: 0.20,
            risk_free_rate: 0.04,
            maturity_years: 0.50,
        }
    }
}

/// Output report for [`evaluate_geman_yor_double_barrier_probabilistic_laplace`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GemanYorDoubleBarrierLaplaceReport<T: Real> {
    /// Double-barrier knock-out call price from the converged killed terminal density.
    pub double_barrier_knockout_call_price: T,
    /// Single upper-barrier up-and-out call price (with $L \to 0$).
    pub single_upper_barrier_call_price: T,
    /// Unconstrained vanilla Black–Scholes call price.
    pub vanilla_call_price: T,
    /// Corridor survival probability $\mathbb{Q}(\tau_{L,U} > T)$ under the risk-neutral drift.
    pub corridor_survival_probability: T,
    /// Laplace-transform fundamental eigenvalue $\lambda_1 = \frac{\pi^2 \sigma^2}{2 (\ln(U/L))^2}$.
    pub laplace_fundamental_eigenvalue: T,
    /// Four weighted Gaver–Stehfest contributions at $s_i=i\ln(2)/T$.
    /// Their sum is a low-order inversion diagnostic, separate from the price.
    pub laplace_abscissa_contributions: [T; 4],
}

// Geman–Yor (7)–(11). Evaluate s times the discounted call resolvent
// at y=sT, subtracting its two first-exit values by the strong Markov property.
fn killed_call_transform<T: Real>(c: DoubleBarrierBinarySpec<T>, k: T, y: f64) -> T {
    let (s, l, u) = (c.spot, c.barrier_lo, c.barrier_hi);
    if s.val() <= l.val() || s.val() >= u.val() || k.val() >= u.val() {
        return T::zero();
    }
    let (low, high) = (log_ratio(s, l), log_ratio(u, s));
    let rho = c.rate * c.expiry;
    let a = c.vol * c.vol * c.expiry * 0.5;
    if a.val() == 0. {
        // Integrate the discounted intrinsic over the interval before exit.
        if rho.val() == 0. {
            return (s - k).max_val(T::zero());
        }
        let crossing = log_ratio(k, s) / rho;
        let (start, end) = if rho.val() > 0. {
            (crossing.max_val(T::zero()), high / rho)
        } else {
            (T::zero(), crossing.min_val(-low / rho))
        };
        if start.val() >= end.val() {
            return T::zero();
        }
        let dt = end - start;
        return s * ((-start * y).exp() - (-end * y).exp())
            - k * (-(rho + y) * start).exp() * (dt * y) * decay_ratio((rho + y) * dt);
    }
    let rad = hypot(rho + a, (a * y).sqrt() * 2.);
    let plus = if (rho + a).val() >= 0. {
        T::one() + T::from_f64(2. * y) / (rad + rho + a)
    } else {
        (rad - rho + a) / (a * 2.)
    };
    let ap = a * plus;
    let minus = -(rho + y) / ap;
    let span = rad / a;
    // Continuity and smooth pasting at K determine the free resolvent.
    let at_k = k * (a + rho / plus) / rad;
    let free = |x: T| {
        let h = log_ratio(x, k);
        if h.val() < 0. {
            at_k * (plus * h).exp()
        } else {
            let z = minus * h;
            (x - k) + at_k * z.exp() + k * (rho / ap) * h * decay_ratio(-z)
        }
    };
    let weight = |x: T| -(-span * x).exp_m1();
    let lower = (minus * low).exp() * weight(high);
    let upper = (-plus * high).exp() * weight(low);
    free(s) - (lower * free(l) + upper * free(u)) / weight(low + high)
}

/// Evaluates the Geman & Yor (1996) double-barrier knock-out option price using
/// the hyperbolic sine Laplace transform of the two-sided Brownian excursion
/// exit time $\tau_{L,U} = \inf\{t \ge 0 : S_t \notin (L, U)\}$.
#[inline]
pub fn evaluate_geman_yor_double_barrier_probabilistic_laplace<T: Real>(
    cfg: &GemanYorDoubleBarrierLaplaceConfig<T>,
) -> GemanYorDoubleBarrierLaplaceReport<T> {
    let c = corridor(
        cfg.spot_price,
        cfg.lower_knockout_barrier,
        cfg.upper_knockout_barrier,
        cfg.risk_free_rate,
        T::zero(),
        cfg.volatility,
        cfg.maturity_years,
    );
    let k = cfg.strike_price;
    let single = price_barrier_option(&BarrierOptionSpec {
        option_type: OptionType::Call,
        barrier_type: BarrierType::UpAndOut,
        spot: c.spot,
        strike: k,
        barrier: c.barrier_hi,
        rebate: T::zero(),
        rate: c.rate,
        div_yield: T::zero(),
        vol: c.vol,
        expiry: c.expiry,
        monitoring: MonitoringFrequency::Continuous,
    });
    let terms = std::array::from_fn(|i| {
        let n = (i + 1) as f64;
        killed_call_transform(c, k, n * std::f64::consts::LN_2) * ([-2., 26., -48., 24.][i] / n)
    });
    GemanYorDoubleBarrierLaplaceReport {
        double_barrier_knockout_call_price: corridor_call(c, k),
        single_upper_barrier_call_price: single,
        vanilla_call_price: black_scholes_price(
            c.spot,
            k,
            c.vol,
            c.expiry,
            c.rate,
            T::zero(),
            true,
        ),
        corridor_survival_probability: corridor_cash(c, false),
        laplace_fundamental_eigenvalue: fundamental(c),
        laplace_abscissa_contributions: terms,
    }
}

/// Configuration for the Sepp (2004, *International Journal of Theoretical and Applied Finance*
/// 7(2), 151-175) double-barrier option under Kou double-exponential jump diffusion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeppDoubleExponentialJumpBarrierSpec<S> {
    /// Log-corridor width $W = \ln(U / L) > 0$ between upper and lower barriers (e.g. 0.36).
    pub log_corridor_width: S,
    /// Diffusive volatility $\sigma$ (e.g. 0.20).
    pub diffusive_volatility: S,
    /// Poisson jump arrival intensity $\lambda_J$ (e.g. 0.85).
    pub jump_arrival_intensity: S,
    /// Exponential jump decay parameter $\eta_J > 1$ (mean jump size $1/\eta_J$, e.g. 8.5).
    pub exponential_jump_decay_eta: S,
    /// Option maturity $\tau$ in years (e.g. 0.50).
    pub option_maturity_years: S,
}

/// Output report for [`evaluate_sepp_double_exponential_jump_barrier`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeppDoubleExponentialJumpBarrierReport<S> {
    /// Principal Dirichlet eigenvalue decay rate $\mu_1^{\text{JD}}$ inside corridor $[L, U]$.
    pub corridor_eigenvalue_decay_rate: S,
    /// Expected barrier jump overshoot size $1 / \eta_J$ when knocked out by a jump.
    pub expected_barrier_overshoot: S,
    /// No-touch corridor survival probability $P_{\text{surv}}(\tau) \in (0, 1)$.
    pub double_barrier_survival_probability: S,
    /// Double-barrier knock-out call value (per 100 notional).
    pub double_barrier_knockout_price: S,
}

// Two roots have sum w + k + b and product wk. Work with scaled
// coefficients before the discriminant, then recover the smaller root
// from the product. Both jump models can otherwise overflow as σ→0.
fn jump_factors<T: Real>(w: Complex<T>, k: T, b: Complex<T>) -> (Complex<T>, Complex<T>) {
    let scale = T::from_f64(
        k.val()
            .abs()
            .max(w.re.val().abs())
            .max(w.im.val().abs())
            .max(b.re.val().abs())
            .max(b.im.val().abs()),
    );
    let (a, c, d) = (w / scale, k / scale, b / scale);
    let gap = ((a - c) * (a - c) + d * ((a + c) * T::from_f64(2.) + d)).sqrt() * scale;
    ((w + k + b + gap) * T::from_f64(0.5), gap)
}

// Even fundamental mode of the killed symmetric generator. The jump
// convolution J satisfies J''=η²(J−f), J'(h)+ηJ(h)=0, h=W/2.
// Eliminate the hyperbolic mode and solve for the oscillatory angle kh.
fn symmetric_decay<T: Real>(h: T, a: T, lambda: T, eta: T) -> T {
    let eq = |angle: T| {
        let k = angle / h;
        let u = a * (eta * eta + k * k);
        let x = k / eta;
        let y = if u.val() == 0. {
            T::zero()
        } else {
            let z = (u / (u + lambda)).sqrt();
            z * (z + (eta * h / z).tanh())
        };
        let weight = if u.val() == 0. {
            T::one()
        } else {
            lambda / (u + lambda)
        };
        weight * (x * angle.sin() - angle.cos()) / (T::one() + x * x) - y * angle.cos()
    };
    let angle = ql_math::brent_solve_ad(eq, 0., std::f64::consts::FRAC_PI_2.next_up(), 1e-14, 80)
        .unwrap_or_else(|_| T::from_f64(f64::NAN));
    let k = angle / h;
    a * k * k + lambda * (k * k / (eta * eta + k * k))
}

// Subtract the free resolvent from each of the two first exits. By
// symmetry it suffices to integrate the surviving density on (0,h).
fn symmetric_jump_transform<T: Real>(q: Complex<T>, h: T, a: T, lambda: T, eta: T) -> [T; 2] {
    let one = Complex::one();
    let e = eta * eta;
    let two = T::from_f64(2.);
    let row = |u: Complex<T>| {
        let y = (-u * h).exp();
        let d = one - u / eta;
        [
            d * (one + y * y),
            one + (-u + eta) / (u + eta) * y * y,
            d * y * two,
        ]
    };
    // c is the free-density coefficient of exp(−u|y|). Integrate its
    // ATM payoff and both images, including the conditional jump tail.
    let value = |u: Complex<T>, c: Complex<T>, continuous: Complex<T>, jump: Complex<T>| {
        let exp_int = |z: Complex<T>| {
            if z.re.val() == 0. && z.im.val() == 0. {
                Complex::from_real(h)
            } else {
                -complex_expm1(-z * h) / z
            }
        };
        let y = (-u * h).exp();
        let direct = exp_int(u - T::one()) - exp_int(u);
        let upper = exp_int(u + T::one()) * h.exp() - exp_int(u);
        let hit = continuous + jump * eta / (u + eta);
        c * (direct - hit * (upper + y * direct) / two)
    };
    let (continuous, jump, price) = if a.val() == 0. {
        let u = (q / (q + lambda)).sqrt() * eta;
        let [_, b, d] = row(u);
        let jump = d / b;
        let c = Complex::from_real(e * lambda) / (u * (q + lambda) * (q + lambda) * two);
        (Complex::zero(), jump, value(u, c, Complex::zero(), jump))
    } else {
        // G(z)=a z²+λ z²/(η²−z²). Its positive roots at q
        // supply the two exponential terms of the free resolvent.
        let (root, gap) = jump_factors(q, a * e, Complex::from_real(lambda));
        let v = root.sqrt() / a.sqrt();
        let u = (q / root).sqrt() * eta;
        let [x1, y1, z1] = row(u);
        let [x2, y2, z2] = row(v);
        let det = x1 * y2 - x2 * y1;
        let continuous = (z1 * y2 - z2 * y1) / det;
        let jump = (x1 * z2 - x2 * z1) / det;
        let cu = (-u + eta) * (u + eta) / gap / (u * two);
        let cv = (v - eta) * ((v + eta) / v) / (gap * two);
        let price = value(u, cu, continuous, jump) + value(v, cv, continuous, jump);
        (continuous, jump, price)
    };
    [((one - continuous - jump) / q).re, price.re]
}

/// Sepp-style double-barrier example with symmetric exponential log
/// jumps, zero log drift and log spot centered in the corridor. The
/// ATM strike and spot are 100. No dividends and r=σ²/2+λ/(η²−1)
/// make discounted spot a martingale.
#[inline]
pub fn evaluate_sepp_double_exponential_jump_barrier<S: Real>(
    cfg: &SeppDoubleExponentialJumpBarrierSpec<S>,
) -> SeppDoubleExponentialJumpBarrierReport<S> {
    let (h, v, t) = (
        cfg.log_corridor_width * 0.5,
        cfg.diffusive_volatility,
        cfg.option_maturity_years,
    );
    let (lambda, eta) = (cfg.jump_arrival_intensity, cfg.exponential_jump_decay_eta);
    let a = v * v * 0.5;
    let rate = a + lambda / ((eta - 1.) * (eta + 1.));
    let no_jumps = lambda.val() == 0. && !lambda.has_nonzero_derivative_lanes();
    let decay = if no_jumps {
        a * (S::from_f64(std::f64::consts::FRAC_PI_2) / h).powf(2.)
    } else {
        symmetric_decay(h, a, lambda, eta)
    };
    let (probability, price) = if t.val() == 0. {
        (S::one(), S::zero())
    } else if no_jumps {
        let spot = S::from_f64(100.);
        let c = corridor(
            spot,
            spot * (-h).exp(),
            spot * h.exp(),
            rate,
            S::zero(),
            v,
            t,
        );
        (corridor_cash(c, false), corridor_call(c, spot))
    } else {
        let [p, value] =
            invert_barrier_laplace(t, |q| symmetric_jump_transform(q, h, a, lambda, eta));
        (
            p.max_val(S::zero()).min_val(S::one()),
            value.max_val(S::zero()) * (-rate * t).exp() * 100.,
        )
    };
    SeppDoubleExponentialJumpBarrierReport {
        corridor_eigenvalue_decay_rate: decay,
        expected_barrier_overshoot: S::one() / eta,
        double_barrier_survival_probability: probability,
        double_barrier_knockout_price: price,
    }
}

/// Configuration for the Gobet & Menozzi (2010, *Stochastic Processes and their Applications*
/// 120(2), 130-162) stopped diffusion local-volatility boundary shift & overshoot correction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GobetMenozziBoundaryShiftSpec<S> {
    /// Continuous-monitoring knock-out barrier option price $V_{\text{cont}}$ (e.g. 7.45).
    pub continuous_barrier_option_price: S,
    /// Local diffusion normal volatility at the boundary $\sigma_{\perp}(B)$ (e.g. 0.24).
    pub boundary_normal_volatility: S,
    /// Discrete monitoring time step $\Delta t = T / N$ (e.g. 0.004 for 250 steps/yr).
    pub monitoring_time_step_dt: S,
    /// Boundary normal derivative (barrier vanna/delta gradient) $|\partial_n V_{\text{cont}}(B)|$ (e.g. 1.65).
    pub boundary_normal_gradient: S,
    /// Local volatility curvature / drift correction at boundary $\mu_{\perp}(B)$ (e.g. 0.08).
    pub boundary_local_drift_curvature: S,
}

/// Output report for [`evaluate_gobet_menozzi_stopped_diffusion_boundary_shift`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GobetMenozziBoundaryShiftReport<S> {
    /// Asymptotic half-step overshoot boundary shift $\delta B = \beta_0 \sigma_{\perp}(B) \sqrt{\Delta t}$.
    pub asymptotic_boundary_shift: S,
    /// Second-order local drift & curvature correction to boundary shift.
    pub second_order_curvature_shift: S,
    /// First-order PDE Taylor price correction $\Delta V_{\text{GM}}$.
    pub boundary_shift_price_correction: S,
    /// Gobet-Menozzi discrete-monitoring stopped diffusion option price.
    pub discrete_stopped_diffusion_price: S,
}

/// Linearized price effect of the Gobet–Menozzi leading boundary shift.
/// This example adds the scenario term μ⊥σ⊥Δt/4 for local curvature.
/// Only the leading square-root coefficient is universal.
#[inline]
pub fn evaluate_gobet_menozzi_stopped_diffusion_boundary_shift<S: Real>(
    cfg: &GobetMenozziBoundaryShiftSpec<S>,
) -> GobetMenozziBoundaryShiftReport<S> {
    let v_cont = cfg.continuous_barrier_option_price;
    let sig_b = cfg.boundary_normal_volatility;
    let dt = cfg.monitoring_time_step_dt;
    let shift_1 = if dt.val() == 0. {
        S::zero()
    } else {
        sig_b * crate::BGK_BETA * dt.sqrt()
    };
    let shift_2 = cfg.boundary_local_drift_curvature * sig_b * dt * 0.25;
    let price_corr = cfg.boundary_normal_gradient * (shift_1 + shift_2);
    GobetMenozziBoundaryShiftReport {
        asymptotic_boundary_shift: shift_1,
        second_order_curvature_shift: shift_2,
        boundary_shift_price_correction: price_corr,
        discrete_stopped_diffusion_price: v_cont + price_corr,
    }
}

/// Configuration for the Ritchken (1995, *Journal of Derivatives* 3(1), 19-28)
/// stretched trinomial lattice barrier-node alignment & knock-out option pricing model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RitchkenStretchedTrinomialBarrierSpec<S> {
    /// Log distance from spot to knock-out barrier $|\ln(S_0 / B)| > 0$ (e.g. 0.16).
    pub log_distance_to_barrier: S,
    /// Underlying asset volatility $\sigma > 0$ (e.g. 0.22).
    pub underlying_volatility_sigma: S,
    /// Option maturity $T > 0$ (in years, e.g. 0.50).
    pub option_maturity_years: S,
    /// Number of trinomial time steps $N_{\text{steps}} \ge 10$ (e.g. 80.0).
    pub trinomial_step_count: S,
    /// Vanilla European option value $V_{\text{Euro}} > 0$ (e.g. 8.60).
    pub vanilla_european_value: S,
}

/// Output report for [`evaluate_ritchken_stretched_trinomial_barrier`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RitchkenStretchedTrinomialBarrierReport<S> {
    /// Optimal Ritchken trinomial stretch parameter $\lambda_{\text{stretch}} \ge 1$ placing a node cohort exactly on $B$.
    pub optimal_trinomial_stretch_lambda: S,
    /// Probability of middle (stationary) trinomial branch $p_m = 1 - 1 / \lambda_{\text{stretch}}^2 \in [0, 1)$.
    pub middle_branch_probability: S,
    /// Unaligned binomial specification oscillation error eliminated by Ritchken stretch.
    pub eliminated_specification_error: S,
    /// Stretched trinomial knock-out barrier option price.
    pub stretched_trinomial_barrier_price: S,
}

// Reflection in a wall h nodes away gives P(−h < X_n ≤ h).
// Integrate that finite sum of Fourier coefficients in pairs near 0
// and π. This also handles a very close wall requiring many more dates.
fn lattice_survival<T: Real>(h: f64, middle: T, steps: T) -> T {
    use std::f64::consts::{FRAC_PI_2, PI};
    let n = steps.val().floor();
    if h > steps.val().ceil() || h > 10. * n.sqrt() {
        return T::one();
    }
    let p = T::one() - middle;
    let end = (14. / (p.val() * n).sqrt()).min(FRAC_PI_2);
    let panels = 4 + (end * h / PI).ceil() as usize;
    let half = end / (2 * panels) as f64;
    let rule = ql_math::quadrature::gauss_legendre(16);
    let frac = steps - n;
    let characteristic = |d: T| {
        // (1−d)^n with a fractional mixture of the next step.
        let power = if d.val() < 0.5 {
            ((-d).ln_1p() * n).exp()
        } else if d.val() > 1.5 {
            ((d - 2.).ln_1p() * n).exp() * if n % 2. == 0. { 1. } else { -1. }
        } else {
            (T::one() - d).powf(n)
        };
        power * (T::one() - frac * d)
    };
    let sign = if h % 2. == 0. { -1. } else { 1. };
    let mut result = T::zero();
    for panel in 0..panels {
        for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
            let x = (node + (2 * panel + 1) as f64) * half;
            let (s, c) = (0.5 * x).sin_cos();
            let d = p * (2. * s * s);
            let area = characteristic(d) * (c / s) + characteristic(p * 2. - d) * (sign * s / c);
            result += area * ((h * x).sin() * weight);
        }
    }
    result * (half / PI)
}

/// Ritchken's integer layer alignment. With only a European value
/// supplied, the example prices that constant claim on survival under
/// zero log drift. Compare with the first crossing node of the unstretched
/// binomial. Refine the time step if one layer would be too wide.
/// Fractional counts mix neighboring horizons at the same lattice spacing.
#[inline]
pub fn evaluate_ritchken_stretched_trinomial_barrier<S: Real>(
    cfg: &RitchkenStretchedTrinomialBarrierSpec<S>,
) -> RitchkenStretchedTrinomialBarrierReport<S> {
    let d = cfg.log_distance_to_barrier;
    let w = cfg.underlying_volatility_sigma * cfg.option_maturity_years.sqrt();
    let value = cfg.vanilla_european_value;
    let (stretch, mid, price, error) = if d.val() <= 0. || w.val() == 0. {
        (
            S::one(),
            S::zero(),
            if d.val() <= 0. { S::zero() } else { value },
            S::zero(),
        )
    } else if (w.val() / d.val()).powi(2).is_infinite() {
        // The aligned one-layer lattice then has more than f64::MAX
        // steps. Its centered normal limit is linear at this distance.
        (
            S::one(),
            S::zero(),
            value * (d / w) * std::f64::consts::FRAC_2_PI.sqrt(),
            S::zero(),
        )
    } else {
        let min = (w.val() / d.val()).powi(2).ceil();
        let steps = cfg.trinomial_step_count.max_val(S::from_f64(min));
        let raw = d * steps.sqrt() / w;
        let h = raw.val().floor().max(1.);
        let stretch = (raw / h).max_val(S::one());
        let mid = S::one() - S::one() / (stretch * stretch);
        let price = value * lattice_survival(h, mid, steps);
        let naive = value * lattice_survival(raw.val().ceil(), S::zero(), steps);
        (stretch, mid, price, (price - naive).abs())
    };
    RitchkenStretchedTrinomialBarrierReport {
        optimal_trinomial_stretch_lambda: stretch,
        middle_branch_probability: mid,
        eliminated_specification_error: error,
        stretched_trinomial_barrier_price: price,
    }
}

/// Input specification for the Boyarchenko & Levendorskii (2002) Wiener–Hopf
/// Regular Lévy Process of Exponential Type (RLPE) down-and-out barrier option.
///
/// Reference: Boyarchenko, S., & Levendorskii, S. (2002), "Barrier Options and
/// Touch-and-Out Options under Regular Lévy Processes of Exponential Type,"
/// *Annals of Applied Probability* 12(4), 1261-1298.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoyarchenkoLevendorskiLevyBarrierSpec<S> {
    /// Current spot price $S_0 > H$.
    pub spot_price: S,
    /// Lower knock-out barrier $H > 0$.
    pub lower_barrier: S,
    /// Call option strike price $K > H$.
    pub strike_price: S,
    /// Diffusive Gaussian volatility component $\sigma > 0$.
    pub gaussian_volatility: S,
    /// Exponential Lévy negative-jump decay rate $\lambda_- > 1$ (smaller means heavier left tail / overshoot).
    pub negative_jump_decay_rate: S,
    /// Risk-free rate $r > 0$.
    pub risk_free_rate: S,
    /// Option maturity $T > 0$ (years).
    pub maturity_years: S,
}

/// Analytical outputs from [`evaluate_boyarchenko_levendorskii_regular_levy_barrier`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoyarchenkoLevendorskiLevyBarrierMetrics<S> {
    /// Expected negative Wiener–Hopf overshoot shift $1 / \lambda_-$ at barrier crossing.
    pub expected_barrier_overshoot: S,
    /// Effective overshoot-shifted barrier level $H_{\text{WH}} = H e^{1 / (\lambda_- \sqrt{1 + \sigma^2 T})}$.
    pub wiener_hopf_effective_barrier: S,
    /// Shifted-diffusion no-touch survival probability.
    pub rlpe_survival_probability: S,
    /// Shifted-diffusion down-and-out call option value.
    pub rlpe_down_and_out_call_value: S,
}

/// Shifted-diffusion demonstration. No Lévy intensity is supplied.
/// Use the stated effective wall and add 1/(4λ₋²) to the Gaussian
/// variance rate as the scenario proxy for jump variance.
#[inline]
pub fn evaluate_boyarchenko_levendorskii_regular_levy_barrier<S: Real>(
    spec: &BoyarchenkoLevendorskiLevyBarrierSpec<S>,
) -> BoyarchenkoLevendorskiLevyBarrierMetrics<S> {
    let (s, k, h) = (spec.spot_price, spec.strike_price, spec.lower_barrier);
    let (v, t, r) = (
        spec.gaussian_volatility,
        spec.maturity_years,
        spec.risk_free_rate,
    );
    let overshoot = S::one() / spec.negative_jump_decay_rate;
    let total = hypot(v, overshoot * 0.5);
    let width = if t.val() == 0. {
        S::zero()
    } else {
        v * t.sqrt()
    };
    let h_eff = h * (overshoot / hypot(S::one(), width)).exp();
    let p_surv = touch_probability(s, h_eff, total, t, r, OptionType::Put, false);
    let doc = continuous_call(s, k, h_eff, total, t, r, BarrierType::DownOut);
    BoyarchenkoLevendorskiLevyBarrierMetrics {
        expected_barrier_overshoot: overshoot,
        wiener_hopf_effective_barrier: h_eff,
        rlpe_survival_probability: p_surv,
        rlpe_down_and_out_call_value: doc,
    }
}

/// Input specification for the Zvan, Forsyth & Vetzal (2000) implicit PDE penalty
/// and boundary-layer smoothing model for discrete barrier options (`evaluate_zvan_forsyth_vetzal_penalty_pde_discrete_barrier`).
///
/// Reference: Zvan, R., Forsyth, P. A., & Vetzal, K. R. (2000), "PDE methods for pricing
/// barrier options," *Journal of Economic Dynamics and Control* 24(11–12), 1563–1590.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZvanForsythVetzalBarrierPdeSpec<S: Real> {
    /// Underlying spot price $S_0 < B$ (e.g., `100.0`).
    pub spot_price: S,
    /// Call strike price $K < B$ (e.g., `96.0`).
    pub strike_price: S,
    /// Upper knock-out barrier $B > S_0$ (e.g., `118.0`).
    pub upper_knockout_barrier: S,
    /// Asset volatility $\sigma > 0$ (annualized decimal, e.g., `0.24`).
    pub volatility: S,
    /// Discrete monitoring step interval $\Delta t_m > 0$ in years (e.g., `0.04`).
    pub monitoring_interval_years: S,
    /// Spatial PDE grid spacing near the barrier $\Delta S_{\text{grid}} > 0$ (e.g., `0.50`).
    pub barrier_grid_spacing: S,
}

/// Output metrics for [`evaluate_zvan_forsyth_vetzal_penalty_pde_discrete_barrier`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZvanForsythVetzalBarrierPdeMetrics<S: Real> {
    /// Continuous-monitoring knock-out call value benchmark.
    pub continuous_barrier_call_value: S,
    /// Averaged price less the unaveraged grid price.
    pub boundary_cell_averaging_correction: S,
    /// Zvan–Forsyth–Vetzal discrete-monitoring PDE up-and-out call value.
    pub zfv_discrete_barrier_call_value: S,
    /// Resolution diagnostic 1/(1+(ΔS/(Bσ√Δt))²).
    pub rannacher_gamma_stability_metric: S,
}

// Constant log-diffusion between observation dates. Use a grid in
// log(B/S) with the requested first cell at B and cubic stretching
// towards the tails. The same tridiagonal factor serves both prices.
fn projected_up_out<T: Real>(s: T, k: T, b: T, v: T, r: T, ds: T, n: usize) -> [T; 2] {
    const WALL: usize = 48;
    const BELOW: usize = 192;
    let x = log_ratio(b, s);
    let drift = v * v * 0.5 - r;
    let dx = ds / b;
    let spacing = |i: usize, n: usize, edge: T, reach: T| {
        let p = (i as f64 - 1.) / (n - 1) as f64;
        edge * i as f64 + (reach - edge * n as f64).max_val(T::zero()) * p.powi(3)
    };
    let dt = T::from_f64(1. / n as f64);
    let mut grid = Vec::with_capacity(WALL + BELOW + 1);
    let high = drift.abs() * dt + v * dt.sqrt() * 10.;
    let low = x + drift.abs() + v * 10.;
    let left = dx.ln_1p();
    let right = -(-dx).ln_1p();
    grid.extend((1..=WALL).rev().map(|i| -spacing(i, WALL, left, high)));
    grid.push(T::zero());
    grid.extend((1..=BELOW).map(|i| spacing(i, BELOW, right, low)));
    let size = grid.len();
    let steps = 16.max(128_usize.div_ceil(n));
    let half = dt / (2 * steps) as f64;
    let mut lower = vec![T::zero(); size - 1];
    let mut upper = lower.clone();
    let mut diag = vec![T::one(); size];
    for i in 1..size - 1 {
        let (m, p) = lo_skindilias_pair(drift, v * v, grid[i] - grid[i - 1], grid[i + 1] - grid[i]);
        lower[i - 1] = -m * half;
        upper[i] = -p * half;
        diag[i] += (m + p) * half;
    }
    let Ok(factor) = RealTridiagFactor::factor(&lower, &diag, &upper) else {
        return [T::from_f64(f64::NAN); 2];
    };
    let start = grid
        .partition_point(|z| z.val() < x.val())
        .saturating_sub(2)
        .min(size - 4);
    let mut initial = vec![T::zero(); size];
    for i in WALL + 1..size - 1 {
        initial[i] = (b * (-grid[i]).exp() - k).max_val(T::zero());
    }
    let mut temp = vec![T::zero(); size];
    [false, true].map(|average| {
        let mut y = initial.clone();
        if average {
            let width = (b - k).min_val(ds * 0.5);
            y[WALL] = (b - k - width * 0.5) * (width / ds)
        }
        for date in 0..n {
            if date != 0 {
                y[..WALL].fill(T::zero());
                y[WALL] = if average {
                    (y[WALL] * 3. + y[WALL + 1]) / 8.
                } else {
                    T::zero()
                };
            }
            // Rannacher smoothing after every discontinuity. Four
            // implicit half steps replace two Crank–Nicolson steps.
            for j in 0..steps + 2 {
                if j >= 4 {
                    temp.copy_from_slice(&y);
                }
                factor.solve_real_in_place(&mut y);
                if j >= 4 {
                    for (v, &prev) in y.iter_mut().zip(&temp) {
                        *v = *v * 2. - prev;
                    }
                }
            }
        }
        let mut value = T::zero();
        for i in start..start + 4 {
            let mut term = y[i];
            for j in start..start + 4 {
                if i != j {
                    term *= (x - grid[j]) / (grid[i] - grid[j]);
                }
            }
            value += term;
        }
        (-r).exp() * value
    })
}

/// One-year, 4% no-dividend Zvan–Forsyth–Vetzal example. Apply the
/// killing condition only on monitoring dates, averaging across the cell
/// centered on the barrier. Fractional counts blend adjacent schedules.
/// Beyond 512 dates use the leading boundary shift and no cell correction.
#[inline]
pub fn evaluate_zvan_forsyth_vetzal_penalty_pde_discrete_barrier<S: Real>(
    spec: &ZvanForsythVetzalBarrierPdeSpec<S>,
) -> ZvanForsythVetzalBarrierPdeMetrics<S> {
    let (s, k, b) = (
        spec.spot_price,
        spec.strike_price,
        spec.upper_knockout_barrier,
    );
    let (v, dt, ds) = (
        spec.volatility,
        spec.monitoring_interval_years,
        spec.barrier_grid_spacing,
    );
    let r = S::from_f64(0.04);
    let exact = continuous_call(s, k, b, v, S::one(), r, BarrierType::UpOut);
    let length = if dt.val() == 0. {
        S::zero()
    } else {
        b * v * dt.sqrt()
    };
    let [raw, smoothed] = if s.val() >= b.val() || k.val() >= b.val() || length.val() == 0. {
        [exact; 2]
    } else if ds.val() <= 0. || ds.val() >= b.val() {
        [S::from_f64(f64::NAN); 2]
    } else {
        let count = (S::one() / dt).max_val(S::one());
        interpolate_count(count, |n| {
            if n > DIRECT_DATES {
                [gobet_endpoint(s, k, b, v, S::one(), r, dt).0; 2]
            } else {
                projected_up_out(s, k, b, v, r, ds, n)
            }
        })
    };
    let ratio = length / hypot(ds, length);
    ZvanForsythVetzalBarrierPdeMetrics {
        continuous_barrier_call_value: exact,
        boundary_cell_averaging_correction: smoothed - raw,
        zfv_discrete_barrier_call_value: smoothed,
        rannacher_gamma_stability_metric: ratio * ratio,
    }
}

/// Input specification for the Jeannin & Pistorius (2010) Wiener–Hopf hyper-exponential
/// Lévy barrier option price and near-barrier Greek model (`evaluate_jeannin_pistorius_wiener_hopf_levy_barrier_greeks`).
///
/// Reference: Jeannin, M., & Pistorius, M. (2010), "A transform approach to calculate prices
/// and Greeks of barrier options on Lévy processes," *Quantitative Finance* 10(6), 629–644.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JeanninPistoriusLevyBarrierSpec<S: Real> {
    /// Spot asset price $S_0 > H$ (e.g., `100.0`).
    pub spot_price: S,
    /// Down-and-out knock-out barrier $H < S_0$ (e.g., `86.0`).
    pub lower_knockout_barrier: S,
    /// Gaussian diffusion volatility $\sigma > 0$ (e.g., `0.20`).
    pub diffusion_volatility: S,
    /// Downward exponential jump decay rate $\eta_- > 1$ (smaller $\eta_-$ = heavier downward jumps, e.g., `6.5`).
    pub downward_jump_decay_eta: S,
    /// Jump arrival intensity $\lambda_J > 0$ (annualized, e.g., `1.20`).
    pub jump_arrival_intensity: S,
}

/// Output metrics for [`evaluate_jeannin_pistorius_wiener_hopf_levy_barrier_greeks`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JeanninPistoriusLevyBarrierMetrics<S: Real> {
    /// Expected barrier undershoot $\mathbb{E}[H - S_{\tau_H^-} \mid \tau_H^- \le T]$ on jump crossing.
    pub expected_barrier_undershoot: S,
    /// Jeannin–Pistorius Lévy down-and-out call option price.
    pub levy_down_and_out_call_price: S,
    /// Wiener–Hopf analytical barrier delta $\partial V / \partial S_0$.
    pub wiener_hopf_barrier_delta: S,
    /// Pure-diffusion survival less jump-diffusion survival, possibly negative.
    pub jump_survival_discount: S,
}

// Write β=1+z for the positive root of G(β)=r+q. Factoring out z
// analytically keeps the martingale root separate from the negative pole.
fn jump_root_step<T: Real>(
    z: Complex<T>,
    q: Complex<T>,
    a: T,
    b: T,
    eta: T,
    r: T,
) -> (Complex<T>, Complex<T>) {
    let beta = z + T::one();
    let denom = beta + eta;
    let rate = beta * a + r + beta / denom * b;
    let slope = rate + z * (Complex::from_real(b * eta) / (denom * denom) + a);
    (z - (z * rate - q) / slope, slope)
}

fn lower_jump_transform<T: Real>(q: Complex<T>, x: T, a: T, lambda: T, eta: T, r: T) -> [T; 3] {
    let b = lambda / (eta + 1.);
    let c = a.val() + r.val();
    let s = Complex::new(q.re.val(), q.im.val());
    let mut z = s * 2. / ((s * (4. * a.val()) + c * c).sqrt() + c);
    for _ in 0..32 {
        let next = jump_root_step(z, s, a.val(), b.val(), eta.val(), r.val()).0;
        if (next - z).abs() <= 4. * f64::EPSILON * z.abs() {
            break;
        }
        z = next;
    }
    // Lift once for the gradient and once for curvature. Newton probes
    // above are scalar and leave no discarded iterations on a reverse tape.
    let lift = |z| jump_root_step(z, q, a, b, eta, r);
    let z = lift(lift(Complex::from_f64(z.re, z.im)).0).0;
    let slope = lift(z).1;
    let beta = z + T::one();
    let d = q + r;
    let free = Complex::one() / (beta * z * slope);
    // Decompose the first down-crossing by continuous hit and exponential
    // overshoot. For each q the cash transform and ATM call use the same
    // two negative roots −u, −v. Differentiate at a held strike.
    let (price, delta, survival) = if a.val() == 0. {
        let u = d / beta * (eta / (r + b));
        let p = Complex::one() - (-u + eta) / (beta + eta) * (-(u + beta) * x).exp();
        (
            p,
            beta + u * (Complex::one() - p),
            Complex::one() - (-u + eta) / eta * (-u * x).exp(),
        )
    } else {
        let w = d / beta;
        let pole = a * eta;
        let (v, gap) = jump_factors(w, pole, Complex::from_real(lambda) / (beta + eta));
        let u = w / v * eta;
        let divided = if gap.re.val() == 0. && gap.im.val() == 0. {
            Complex::from_real(x / a)
        } else if gap.re.val() * x.val() > 746. * a.val() {
            Complex::one() / gap
        } else {
            -complex_expm1(-gap * x / a) / gap
        };
        let coeff = |k: Complex<T>| (u + k) / (k + eta) * (v - pole);
        let survive = |k: Complex<T>| {
            let y = -(u + k) * x;
            -complex_expm1(y) + coeff(k) * y.exp() * divided
        };
        let p = survive(beta);
        let short = if v.re.val() * x.val() > 746. * a.val() {
            Complex::zero()
        } else {
            coeff(beta) * (-v * x / a - beta * x).exp() / a
        };
        let delta = beta + u * (Complex::one() - p) + short;
        (p, delta, survive(Complex::zero()))
    };
    [(free * price).re, (free * delta).re, (survival / d).re]
}

/// Jeannin–Pistorius transform with negative exponential log jumps.
/// This one-year, zero-dividend example uses 4% interest and sets the
/// strike to the initial spot. Delta holds the strike fixed. The reported
/// conditional undershoot is for a jump crossing, even in the λ→0 limit.
#[inline]
pub fn evaluate_jeannin_pistorius_wiener_hopf_levy_barrier_greeks<S: Real>(
    spec: &JeanninPistoriusLevyBarrierSpec<S>,
) -> JeanninPistoriusLevyBarrierMetrics<S> {
    let (s, h, v) = (
        spec.spot_price,
        spec.lower_knockout_barrier,
        spec.diffusion_volatility,
    );
    let (lambda, eta) = (spec.jump_arrival_intensity, spec.downward_jump_decay_eta);
    let r = S::from_f64(0.04);
    let (price, delta, loss) = if s.val() <= h.val() {
        (S::zero(), S::zero(), S::zero())
    } else {
        let x = log_ratio(s, h);
        let [price, delta, discounted] = invert_barrier_laplace(S::one(), |q| {
            lower_jump_transform(q, x, v * v * 0.5, lambda, eta, r)
        });
        let base = touch_probability(s, h, v, S::one(), r, OptionType::Put, false);
        let loss = base - discounted * r.exp();
        (
            s * price,
            delta,
            if lambda.val() == 0. {
                loss - loss.val()
            } else {
                loss
            },
        )
    };
    JeanninPistoriusLevyBarrierMetrics {
        expected_barrier_undershoot: h / (eta + 1.),
        levy_down_and_out_call_price: price,
        wiener_hopf_barrier_delta: delta,
        jump_survival_discount: loss,
    }
}

/// Configuration for the Gobet (2000, *Stochastic Processes and their Applications*, 87(2), 167–197)
/// weak Euler scheme approximation of killed diffusion and Brownian-bridge intra-step exit
/// probability barrier model (`evaluate_gobet_euler_scheme_killed_diffusion_barrier`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GobetKilledDiffusionBarrierSpec<S> {
    /// Current spot price $S_0$ (e.g., 100.0).
    pub spot_price: S,
    /// Up-and-out knock-out barrier $B > S_0$ (e.g., 116.0).
    pub upper_knockout_barrier: S,
    /// Option strike price $K$ (e.g., 98.0).
    pub strike_price: S,
    /// Local diffusion volatility at the barrier $\sigma(B)$ (e.g., 0.22).
    pub barrier_diffusion_volatility: S,
    /// Euler discretization time step $h = T / N$ (years, e.g., 0.02).
    pub euler_time_step_years: S,
}

/// Output metrics for [`evaluate_gobet_euler_scheme_killed_diffusion_barrier`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GobetKilledDiffusionBarrierMetrics<S> {
    /// Naive discrete Euler scheme $\mathcal{O}(\sqrt{h})$ overpricing bias.
    pub naive_euler_sqrt_h_bias: S,
    /// Intra-step Brownian bridge exit probability $p_{\text{exit}}(h)$.
    pub brownian_bridge_exit_probability: S,
    /// Gobet $\mathcal{O}(h)$ bridge-corrected up-and-out call price.
    pub gobet_bridge_corrected_barrier_call: S,
    /// Naive uncorrected discrete-Euler up-and-out call price.
    pub naive_euler_barrier_call: S,
}

/// Evaluates the Gobet (2000) weak convergence expansion for killed diffusions, proving that
/// testing barrier hits only at discrete Euler grid times $t_k = k h$ induces an
/// $\mathcal{O}(\sqrt{h})$ bias proportional to $-\zeta(1/2)/\sqrt{2\pi} \approx 0.5826\,\sigma(B)\sqrt{h}$,
/// whereas bridge conditioning restores the continuous value for log-GBM.
/// This one-year illustration uses 4% interest, no dividends and a bridge
/// returning to the starting spot. Endpoint pricing uses the leading shift.
#[inline]
pub fn evaluate_gobet_euler_scheme_killed_diffusion_barrier<S: Real>(
    spec: &GobetKilledDiffusionBarrierSpec<S>,
) -> GobetKilledDiffusionBarrierMetrics<S> {
    let (s, k, b) = (
        spec.spot_price,
        spec.strike_price,
        spec.upper_knockout_barrier,
    );
    let (v, h) = (
        spec.barrier_diffusion_volatility,
        spec.euler_time_step_years,
    );
    let r = S::from_f64(0.04);
    let exact = continuous_call(s, k, b, v, S::one(), r, BarrierType::UpOut);
    let (endpoint, _) = gobet_endpoint(s, k, b, v, S::one(), r, h);
    GobetKilledDiffusionBarrierMetrics {
        naive_euler_sqrt_h_bias: endpoint - exact,
        brownian_bridge_exit_probability: upper_bridge(s, s, b, v, h).0,
        gobet_bridge_corrected_barrier_call: exact,
        naive_euler_barrier_call: endpoint,
    }
}

/// Configuration for the Pelsser (2000, *Finance and Stochastics*, 4(1), 95–104)
/// analytical Laplace-transform contour inversion double-barrier option and knock-out rebate model
/// (`evaluate_pelsser_analytical_contour_double_barrier_option`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PelsserContourDoubleBarrierSpec<S> {
    /// Initial underlying spot price $S_0$ (e.g., 100.0).
    pub spot_price: S,
    /// Lower knock-out barrier $L < S_0$ (e.g., 82.0).
    pub lower_barrier: S,
    /// Upper knock-out barrier $U > S_0$ (e.g., 122.0).
    pub upper_barrier: S,
    /// Black–Scholes diffusion volatility $\sigma$ (e.g., 0.22).
    pub volatility: S,
    /// Option maturity $T$ (years, e.g., 1.0).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_pelsser_analytical_contour_double_barrier_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PelsserContourDoubleBarrierMetrics<S> {
    /// Principal Fourier–Laplace eigenvalue $\lambda_1 = \frac{1}{2}\sigma^2 \left(\frac{\pi}{\ln(U/L)}\right)^2$.
    pub principal_corridor_eigenvalue: S,
    /// Corridor survival probability $\mathbb{Q}(\tau_{L,U} > T)$ via Pelsser's series.
    pub double_barrier_survival_probability: S,
    /// Double knock-out ATM call price.
    pub double_knock_out_call_price: S,
    /// Present value of a unit knock-out rebate paid at $\tau_{L,U} \le T$.
    pub immediate_touch_rebate_pv: S,
}

/// Evaluates the Pelsser (2000) analytical Laplace transform inversion and residue series for
/// double-barrier options and first-exit rebates in a log-corridor $[L, U]$.
/// The ATM example uses a fixed rate of 3.5% and no dividends.
#[inline]
pub fn evaluate_pelsser_analytical_contour_double_barrier_option<S: Real>(
    spec: &PelsserContourDoubleBarrierSpec<S>,
) -> PelsserContourDoubleBarrierMetrics<S> {
    let c = corridor(
        spec.spot_price,
        spec.lower_barrier,
        spec.upper_barrier,
        S::from_f64(0.035),
        S::zero(),
        spec.volatility,
        spec.maturity_years,
    );
    PelsserContourDoubleBarrierMetrics {
        principal_corridor_eigenvalue: fundamental(c),
        double_barrier_survival_probability: corridor_cash(c, false),
        double_knock_out_call_price: corridor_call(c, c.spot),
        immediate_touch_rebate_pv: corridor_cash(c, true),
    }
}

/// Input specification for [`evaluate_figlewski_gao_adaptive_mesh_barrier_option`].
///
/// Reference: Figlewski, S., & Gao, B. (1999), "The Adaptive Mesh Model: A New Approach
/// to Efficient Option Pricing", *Journal of Financial Economics*, 53(3), 313–351.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FiglewskiGaoAdaptiveMeshBarrierSpec<S: Real> {
    /// Spot price $S_0 > H$.
    pub spot_price: S,
    /// Down-and-out knock-out barrier $H < S_0$.
    pub down_and_out_barrier: S,
    /// Option strike price $K > 0$.
    pub strike_price: S,
    /// Volatility $\sigma > 0$.
    pub volatility: S,
    /// Coarse lattice step count $N_{\text{coarse}} \ge 10$.
    pub coarse_lattice_steps: S,
    /// Adaptive mesh refinement level $L_{\text{AMM}} \ge 1$ near the barrier boundary.
    pub adaptive_mesh_refinement_level: S,
}

/// Output metrics for [`evaluate_figlewski_gao_adaptive_mesh_barrier_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FiglewskiGaoAdaptiveMeshBarrierMetrics<S: Real> {
    /// Continuous analytical down-and-out call benchmark price.
    pub continuous_barrier_benchmark_price: S,
    /// Unrefined coarse trinomial lattice price (with distribution/nonlinearity error).
    pub coarse_lattice_barrier_price: S,
    /// Figlewski–Gao Adaptive Mesh Model (AMM) refined barrier option price.
    pub adaptive_mesh_barrier_price: S,
    /// Decrease in absolute pricing error, in price units. May be negative.
    pub amm_nonlinearity_error_reduction: S,
}

fn trinomial_step<T: Real>(row: &mut [T], (down, up): (T, T)) {
    let mut left = row[0];
    for j in 1..row.len() - 1 {
        let center = row[j];
        row[j] = center + down * (left - center) + up * (row[j + 1] - center);
        left = center;
    }
}

// One coarse tree supplies the two time traces at the edges of a local
// four-cell panel. Position the panel at the barrier for nearby spots
// and translate it in whole cells for more distant spots.
fn adaptive_tree<T: Real>(s: T, k: T, h: T, v: T, n: usize, level: T, limit: T) -> [T; 2] {
    let r = T::from_f64(0.03);
    let step = v * (3. / n as f64).sqrt() + r / n as f64;
    let height = log_ratio(s, h) / step;
    let offset = (height.val().floor() - 2.).max(0.);
    let base = (offset as usize).min(n);
    let z = height - offset;
    let anchor = s * (-step * z).exp();
    let at = |row: &[T], x: T| {
        let j = (x.val().floor() as usize).min(row.len() - 2);
        row[j] + (x - j as f64) * (row[j + 1] - row[j])
    };
    let branch = |dx: T, m: usize| {
        let (down, up) = lo_skindilias_pair(r, v * v, -(-dx).exp_m1(), dx.exp_m1());
        (down / m as f64, up / m as f64)
    };
    let payoff = |distance: T| (anchor * distance.exp() - k).max_val(T::zero());
    let mut row: Vec<_> = (0..=base + 4 + n)
        .map(|i| payoff(step * (i as f64 - base as f64)))
        .collect();
    row[0] = T::zero();
    let mut edges = Vec::with_capacity(n + 1);
    let probabilities = branch(step, n);
    for j in 0..=n {
        edges.push([row[base], row[base + 4]]);
        if j < n {
            trinomial_step(&mut row, probabilities);
            row.pop();
        }
    }
    let discount = (-r).exp();
    let coarse = at(&row[base..], z) * discount;
    let [fine] = interpolate_count(level, |i| {
        if i == 0 {
            return [coarse];
        }
        // As h/2^i and dt/4^i shrink, the node count grows by eight
        // per level. Use the continuous limit beyond the cost of the
        // largest explicitly solved lattice.
        if i >= (usize::BITS / 3) as usize || (1_usize << (3 * i)) > DIRECT_DATES * DIRECT_DATES / n
        {
            return [limit];
        }
        let f = 1_usize << i;
        let dx = step / f as f64;
        let intervals = f * f;
        let probabilities = branch(dx, n * intervals);
        let last = 4 * f;
        let mut prices: Vec<_> = (0..=last).map(|j| payoff(dx * j as f64)).collect();
        for pair in edges.windows(2) {
            for j in 0..intervals {
                let edge = |side: usize| {
                    pair[0][side] + (pair[1][side] - pair[0][side]) * (j as f64 / intervals as f64)
                };
                prices[0] = edge(0);
                prices[last] = edge(1);
                trinomial_step(&mut prices, probabilities);
            }
        }
        prices[0] = edges[n][0];
        prices[last] = edges[n][1];
        [at(&prices, z * f as f64) * discount]
    });
    [coarse, fine]
}

/// Figlewski–Gao local refinement with half log steps and quarter time
/// steps per level. This one-year 3% no-dividend example interpolates the
/// coarse edge values in time. Fractional counts mix neighboring lattices.
/// Use the continuous limit past 512 coarse steps or N·8^L > 512².
#[inline]
pub fn evaluate_figlewski_gao_adaptive_mesh_barrier_option<S: Real>(
    spec: &FiglewskiGaoAdaptiveMeshBarrierSpec<S>,
) -> FiglewskiGaoAdaptiveMeshBarrierMetrics<S> {
    let (s, k, h, v) = (
        spec.spot_price,
        spec.strike_price,
        spec.down_and_out_barrier,
        spec.volatility,
    );
    let rate = S::from_f64(0.03);
    let exact = continuous_call(s, k, h, v, S::one(), rate, BarrierType::DownOut);
    let levels = spec.adaptive_mesh_refinement_level.max_val(S::zero());
    let count = spec.coarse_lattice_steps.max_val(S::one());
    let [coarse, fine] = if s.val() <= h.val() || v.val() == 0. {
        [exact; 2]
    } else {
        interpolate_count(count, |n| {
            if n > DIRECT_DATES {
                [exact; 2]
            } else {
                adaptive_tree(s, k, h, v, n, levels, exact)
            }
        })
    };
    FiglewskiGaoAdaptiveMeshBarrierMetrics {
        continuous_barrier_benchmark_price: exact,
        coarse_lattice_barrier_price: coarse,
        adaptive_mesh_barrier_price: fine,
        amm_nonlinearity_error_reduction: (coarse - exact).abs() - (fine - exact).abs(),
    }
}
