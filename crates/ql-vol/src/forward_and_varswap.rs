mod cir_bridge;
mod dispersion;
mod jump;
mod sampling;
mod strip;
use crate::surface::raw_svi_terms;
use ql_ad::Real;
use ql_math::norm_pdf;
use ql_math::scaled_math::log_ratio;
pub(crate) use strip::{VarianceStrip, unit_mean};
use strip::{forward_moments, volatility_density};
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AndreasenHugeOneStepZabrSpec<T: Real = f64> {
    pub forward: T,
    pub strike: T,
    pub expiry: T,
    pub alpha: T,
    pub beta: T,
    pub rho: T,
    pub nu: T,
    pub discount_factor: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AndreasenHugeOneStepZabrReport<T: Real = f64> {
    pub transformed_distance_y: T,
    pub effective_local_vol_at_strike: T,
    pub one_step_fd_call_price: T,
    pub hagan_analytic_call_price: T,
    pub one_step_bachelier_implied_vol: T,
    pub min_grid_butterfly_density: T,
    pub density_mass_conservation_error: T,
}
/// Single implicit Dupire step with lognormal volatility dynamics (gamma = 1).
/// The normal quote inverts that step. The Hagan reference prices independently
/// from its asymptotic lognormal smile. Grid densities are per strike unit.
pub fn evaluate_andreasen_huge_one_step_zabr_calibration<T: Real>(
    s: &AndreasenHugeOneStepZabrSpec<T>,
) -> AndreasenHugeOneStepZabrReport<T> {
    use crate::forest_and_zabr::{ZabrMesh, solve_zabr_dupire_smile_steps_inner};
    use crate::{AdSabrSmile, VolError, ZabrFullParams, black76_price};
    let (f, k, t) = (s.forward, s.strike, s.expiry);
    ql_ad::TapeScope::rollback_on_err(|| {
        if ![f, k, t, s.alpha, s.beta, s.rho, s.nu, s.discount_factor]
            .iter()
            .all(Real::all_lanes_finite)
            || f.val() <= 0.
            || k.val() <= 0.
            || t.val() < 0.
            || s.alpha.val() < 0.
            || s.discount_factor.val() <= 0.
        {
            return Err(VolError::InvalidInput);
        }
        let y = (f - k) * crate::sabr::inverse_cev_chord(f, k, s.beta);
        if s.alpha.val() == 0. || t.val() == 0. {
            let pv = s.discount_factor * (f - k).max_val(T::zero());
            return Ok(AndreasenHugeOneStepZabrReport {
                transformed_distance_y: y,
                effective_local_vol_at_strike: s.alpha * k.pow(s.beta),
                one_step_fd_call_price: pv,
                hagan_analytic_call_price: pv,
                one_step_bachelier_implied_vol: T::zero(),
                min_grid_butterfly_density: T::zero(),
                density_mass_conservation_error: T::zero(),
            });
        }
        let hagan = AdSabrSmile::try_new(f, t, s.alpha, s.beta, s.rho, s.nu)?;
        // Solve in forward units to keep the PDE independent of cash scale.
        let params = ZabrFullParams {
            alpha: s.alpha * f.pow(s.beta - 1.),
            beta: s.beta,
            rho: s.rho,
            nu: s.nu,
            gamma: T::one(),
            shift: T::zero(),
        };
        let result = solve_zabr_dupire_smile_steps_inner(
            &params,
            T::one(),
            t,
            &[k / f],
            ZabrMesh::SingleStrike,
            1,
        )?;
        let dk = result.grid_strikes[1] - result.grid_strikes[0];
        let density = &result.grid_densities[1..result.grid_densities.len() - 1];
        let mass = density.iter().copied().fold(T::zero(), |sum, p| sum + p) * dk;
        let minimum = density
            .iter()
            .copied()
            .reduce(Real::min_val)
            .ok_or(VolError::SolverFailed)?;
        Ok(AndreasenHugeOneStepZabrReport {
            transformed_distance_y: y,
            effective_local_vol_at_strike: f * result.effective_local_vols[0],
            one_step_fd_call_price: s.discount_factor * (f * result.undiscounted_calls[0]),
            hagan_analytic_call_price: black76_price(
                f,
                k,
                hagan.vol(k),
                t,
                s.discount_factor,
                true,
            ),
            one_step_bachelier_implied_vol: f * result.normal_vols[0],
            min_grid_butterfly_density: minimum / f,
            density_mass_conservation_error: (mass - 1.).abs(),
        })
    })
    .unwrap_or_else(|_| {
        let nan = T::from_f64(f64::NAN);
        AndreasenHugeOneStepZabrReport {
            transformed_distance_y: nan,
            effective_local_vol_at_strike: nan,
            one_step_fd_call_price: nan,
            hagan_analytic_call_price: nan,
            one_step_bachelier_implied_vol: nan,
            min_grid_butterfly_density: nan,
            density_mass_conservation_error: nan,
        }
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct GatheralBergomiVarianceSwapCorridorSpec<T: Real = f64> {
    pub forward_price: T,
    pub risk_free_rate: T,
    pub maturity_years: T,
    pub atm_vol: T,
    pub skew_slope_beta: T,
    pub smile_curvature_gamma: T,
    pub strike_grid: Vec<T>,
    pub corridor_lower_barrier: T,
    pub corridor_upper_barrier: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GatheralBergomiVarianceSwapCorridorReport<T: Real = f64> {
    pub replicated_variance_strike: T,
    pub replicated_volatility_strike: T,
    pub atm_variance_baseline: T,
    pub smile_convexity_vol_uplift_bps: T,
    pub corridor_variance_strike: T,
    pub corridor_volatility_strike: T,
    pub corridor_variance_share: T,
    pub log_contract_static_hedge_cost: T,
}

/// Static log-contract replication over the quoted strike range. Each
/// supplied interval is split at the forward and clipped at corridor edges.
pub fn evaluate_gatheral_bergomi_variance_swap_and_corridor<T: Real>(
    spec: &GatheralBergomiVarianceSwapCorridorSpec<T>,
) -> GatheralBergomiVarianceSwapCorridorReport<T> {
    let f = spec.forward_price;
    let t = spec.maturity_years;
    let strip = VarianceStrip {
        atm: spec.atm_vol,
        skew: spec.skew_slope_beta,
        curvature: spec.smile_curvature_gamma,
        t,
        flat_wings: false,
    };
    let (a, b) = (spec.corridor_lower_barrier, spec.corridor_upper_barrier);
    let mut full = T::zero();
    let mut corridor = T::zero();
    for (i, pair) in spec.strike_grid.windows(2).enumerate() {
        // An internal knot at the forward is the moving put/call split.
        // True corridor and outer grid boundaries keep their own jets.
        let lo = if i > 0 && pair[0].val() == f.val() {
            f
        } else {
            pair[0]
        };
        let hi = if i + 2 < spec.strike_grid.len() && pair[1].val() == f.val() {
            f
        } else {
            pair[1]
        };
        let piece = strip.variance(f, lo, hi);
        full += piece;
        corridor += if a.val() < lo.val() && hi.val() < b.val() {
            piece
        } else {
            strip.variance(f, a.max_val(lo), b.min_val(hi))
        };
    }
    let root = |v: T| if v.val() > 0. { v.sqrt() } else { T::zero() };
    let vol = root(full);
    GatheralBergomiVarianceSwapCorridorReport {
        replicated_variance_strike: full,
        replicated_volatility_strike: vol,
        atm_variance_baseline: spec.atm_vol * spec.atm_vol,
        smile_convexity_vol_uplift_bps: (vol - spec.atm_vol) * 1e4,
        corridor_variance_strike: corridor,
        corridor_volatility_strike: root(corridor),
        corridor_variance_share: if full.val() == 0. {
            T::zero()
        } else {
            corridor / full
        },
        log_contract_static_hedge_cost: full * t * (-spec.risk_free_rate * t).exp(),
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GatheralBergomiStickyLocalVolDeltaSpec<T: Real = f64> {
    pub spot_price: T,
    pub strike_price: T,
    pub risk_free_rate: T,
    pub dividend_yield: T,
    pub forward_start_t1: T,
    pub maturity_t2: T,
    pub atm_vol: T,
    pub log_moneyness_skew_s0: T,
    pub sv_mean_reversion_kappa: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GatheralBergomiStickyLocalVolDeltaReport<T: Real = f64> {
    pub bs_call_price: T,
    pub bs_vega: T,
    pub sticky_strike_delta: T,
    pub sticky_delta_moneyness_delta: T,
    pub dupire_local_vol_delta: T,
    pub shadow_vega_delta_adjustment: T,
    pub sticky_local_vol_symmetry_error: T,
    pub local_vol_forward_start_skew: T,
    pub stochastic_vol_forward_start_skew: T,
}

// Carry the vega per spot separately. It can stay finite after the
// cash vega underflows, or conversely for a large notional in a tail.
fn spot_vega<T: Real>(spot: T, log_forward: T, sigma: T, t: T, q: T) -> (T, T) {
    if t.val() <= 0. || (sigma.val() == 0. && log_forward.val() != 0.) {
        return (T::zero(), T::zero());
    }
    let root = t.sqrt();
    let std = sigma * root;
    let d1 = if std.val() == 0. {
        std * 0.5
    } else {
        log_forward / std + std * 0.5
    };
    let carry = -q * t;
    if d1.val().abs() > 32. || carry.val().abs() > 500. {
        let scale = carry + root.ln() - d1 * d1 * 0.5 - 0.5 * std::f64::consts::TAU.ln();
        return ((spot.ln() + scale).exp(), scale.exp());
    }
    let unit = carry.exp() * root * norm_pdf(d1);
    (spot * unit, unit)
}

/// The call uses a linear log-forward smile. The two forward skew
/// scenarios retain the duration and mean-reversion approximations.
pub fn evaluate_gatheral_bergomi_sticky_vs_local_vol_delta<T: Real>(
    spec: &GatheralBergomiStickyLocalVolDeltaSpec<T>,
) -> GatheralBergomiStickyLocalVolDeltaReport<T> {
    let s0 = spec.spot_price;
    let k = spec.strike_price;
    let t2 = spec.maturity_t2;
    let r = spec.risk_free_rate;
    let q = spec.dividend_yield;
    let skew = spec.log_moneyness_skew_s0;
    let log_fk = ql_math::scaled_math::forward_log_ratio(s0, k, (r - q) * t2);
    let sig = (spec.atm_vol - skew * log_fk).max_val(T::zero());
    let call = crate::black_scholes_price(s0, k, sig, t2, r, q, true);
    let delta_ss = crate::black_scholes_delta(s0, k, sig, t2, r, q, true);
    let (vega, unit) = spot_vega(s0, log_fk, sig, t2, q);
    let shadow_adj = unit * skew;
    let delta_sd = delta_ss - shadow_adj;
    let delta_lv = delta_ss + shadow_adj;
    let sym_err = ((delta_sd + delta_lv) - delta_ss * 2.).abs();
    let dt_fwd = (t2 - spec.forward_start_t1).max_val(T::zero());
    let lv_fwd_skew = if t2.val() > 0. {
        skew * (dt_fwd / t2)
    } else {
        T::zero()
    };
    let sv_fwd_skew =
        skew * ql_math::ou_moments::decay_ratio(spec.sv_mean_reversion_kappa * dt_fwd);
    GatheralBergomiStickyLocalVolDeltaReport {
        bs_call_price: call,
        bs_vega: vega,
        sticky_strike_delta: delta_ss,
        sticky_delta_moneyness_delta: delta_sd,
        dupire_local_vol_delta: delta_lv,
        shadow_vega_delta_adjustment: shadow_adj,
        sticky_local_vol_symmetry_error: sym_err,
        local_vol_forward_start_skew: lv_fwd_skew,
        stochastic_vol_forward_start_skew: sv_fwd_skew,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GatheralJacquierSviDensitySpec<T: Real = f64> {
    pub forward_price: T,
    pub strike_price: T,
    pub expiry_years: T,
    pub svi_a: T,
    pub svi_b: T,
    pub svi_rho: T,
    pub svi_m: T,
    pub svi_sigma: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GatheralJacquierSviDensityReport<T: Real = f64> {
    pub log_moneyness_k: T,
    pub svi_total_variance_w: T,
    pub svi_implied_vol: T,
    pub durrleman_butterfly_g: T,
    pub breeden_litzenberger_pdf: T,
    pub roger_lee_right_wing_margin: T,
    pub roger_lee_left_wing_margin: T,
}

pub fn evaluate_gatheral_jacquier_arbitrage_free_svi_density<T: Real>(
    spec: &GatheralJacquierSviDensitySpec<T>,
) -> GatheralJacquierSviDensityReport<T> {
    let k = log_ratio(spec.strike_price, spec.forward_price);
    let b = spec.svi_b;
    let rho = spec.svi_rho;
    let t = raw_svi_terms(k, spec.svi_a, b, rho, spec.svi_m, spec.svi_sigma);
    GatheralJacquierSviDensityReport {
        log_moneyness_k: k,
        svi_total_variance_w: t.w,
        svi_implied_vol: (t.w / spec.expiry_years).sqrt(),
        durrleman_butterfly_g: t.g,
        breeden_litzenberger_pdf: t.density(spec.strike_price),
        roger_lee_right_wing_margin: T::from_f64(2.) - b * (T::one() + rho),
        roger_lee_left_wing_margin: T::from_f64(2.) - b * (T::one() - rho),
    }
}
// Gatheral (2006) & Bergomi (2016) VIX Futures Concavity Discount,
// Variance-Swap vs. VIX Payoff Gap & VVIX Log-Contract Smile Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatheralBergomiVixVvixSpec<T: Real = f64> {
    pub forward_variance_swap_var: T,
    pub vvix_vol_of_vol_omega: T,
    pub vix_option_strike_k: T,
    pub risk_free_rate: T,
    pub expiry_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatheralBergomiVixVvixReport<T: Real = f64> {
    pub fair_volatility_sqrt_var: T,
    pub vix_futures_price: T,
    pub jensen_concavity_discount: T,
    pub vix_variance_swap_replication_variance: T,
    pub black76_vix_call_price: T,
    pub vvix_log_contract_implied_vol: T,
}

/// Lognormal VIX level with annualized log volatility omega. The quoted
/// variance is `E[VIX²]`, so the futures price is `sqrt(E[VIX²]) exp(−ω²T/2)`.
pub fn evaluate_gatheral_bergomi_vix_futures_and_vvix_smile<T: Real>(
    s: &GatheralBergomiVixVvixSpec<T>,
) -> GatheralBergomiVixVvixReport<T> {
    let v = s.forward_variance_swap_var;
    let t = s.expiry_years_t;
    let omega = s.vvix_vol_of_vol_omega;
    let k = s.vix_option_strike_k;
    let root = variance_root(v);
    let x = if omega.val().abs() < 1e-150 || omega.val().abs() > 1e150 {
        T::sum_products(&[(ql_ad::ScaledJetCoeff::from_f64(1.), [omega, omega, t])])
    } else {
        omega * omega * t
    };
    let future = root * (-x * 0.5).exp();
    let loss = -root * (-x * 0.5).exp_m1();
    let df = (-s.risk_free_rate * t).exp();
    let call = if omega.val() == 0. && root.val() == k.val() && t.val() > 0. {
        // At fixed K = √V, d₁ = 0 for every positive ω. Take the right
        // derivatives along the moving future, including its curvature.
        let s = omega * t.sqrt();
        df * (root * (s * std::f64::consts::FRAC_1_SQRT_2).erf() - loss) * 0.5
    } else {
        let gap = ql_math::scaled_math::forward_gap(root, k, -x * 0.5, future);
        crate::black76_price_with_difference(future, k, gap, omega, t, df, true)
    };
    GatheralBergomiVixVvixReport {
        fair_volatility_sqrt_var: root,
        vix_futures_price: future,
        jensen_concavity_discount: loss,
        vix_variance_swap_replication_variance: -v * (-x).exp_m1(),
        black76_vix_call_price: call,
        vvix_log_contract_implied_vol: omega,
    }
}
// Bergomi (2016) & Gatheral (2006) Two-Factor Bergomi Forward-Variance Curve,
// Normalisation Factor alpha_theta & ATMF Skew Term-Structure Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BergomiTwoFactorSkewTermStructureSpec<T: Real = f64> {
    pub flat_forward_variance_xi0: T,
    pub vol_of_vol_omega: T,
    pub mixing_weight_theta: T,
    pub fast_mean_reversion_k1: T,
    pub slow_mean_reversion_k2: T,
    pub factor_corr_rho12: T,
    pub spot_fast_corr_rho_s1: T,
    pub spot_slow_corr_rho_s2: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BergomiTwoFactorSkewTermStructureReport<T: Real = f64> {
    pub bergomi_normalization_alpha_theta: T,
    pub fast_factor_kernel_decay: T,
    pub slow_factor_kernel_decay: T,
    pub instantaneous_fwd_var_vol_of_vol: T,
    pub atmf_implied_vol_skew_slope: T,
    pub single_factor_fast_only_skew_slope: T,
    pub slow_factor_long_end_skew_uplift: T,
}

/// The three correlations must define a joint Gaussian shock. An infeasible
/// matrix or a zero initial mixture norm gives a report of NaNs.
pub fn evaluate_bergomi_two_factor_skew_term_structure<T: Real>(
    spec: &BergomiTwoFactorSkewTermStructureSpec<T>,
) -> BergomiTwoFactorSkewTermStructureReport<T> {
    use ql_math::ou_moments::{decay_moment2, decay_ratio};
    let rho = spec.factor_corr_rho12;
    let fast = spec.spot_fast_corr_rho_s1;
    let slow = spec.spot_slow_corr_rho_s2;
    if ![rho, fast, slow].iter().all(Real::all_lanes_finite)
        || !ql_math::is_psd_correlation3(rho.val(), fast.val(), slow.val())
        || (rho.val() == -1. && spec.mixing_weight_theta.val() == 0.5)
    {
        let nan = T::from_f64(f64::NAN);
        return BergomiTwoFactorSkewTermStructureReport {
            bergomi_normalization_alpha_theta: nan,
            fast_factor_kernel_decay: nan,
            slow_factor_kernel_decay: nan,
            instantaneous_fwd_var_vol_of_vol: nan,
            atmf_implied_vol_skew_slope: nan,
            single_factor_fast_only_skew_slope: nan,
            slow_factor_long_end_skew_uplift: nan,
        };
    }
    let th = spec
        .mixing_weight_theta
        .max_val(T::zero())
        .min_val(T::one());
    let w1 = T::one() - th;
    let t = spec.maturity_years_t;
    let x = spec.fast_mean_reversion_k1 * t;
    let y = spec.slow_mean_reversion_k2 * t;
    let norm = |a: T, b: T| ql_math::correlated_difference_std_dev(a, -b, rho);
    let alpha_th = T::one() / norm(w1, th);
    let omega = spec.vol_of_vol_omega;
    let base = spec.flat_forward_variance_xi0;
    let inst_vov = if x.val().max(y.val()) > 600. {
        alpha_th
            * norm(
                w1 * decayed_product(base, omega, x),
                th * decayed_product(base, omega, y),
            )
    } else {
        base * omega * alpha_th * norm(w1 * (-x).exp(), th * (-y).exp())
    };

    // Bergomi (Smile Dynamics IV, 2.4) integrates over the triangle
    // 0 < shock time < forward date < T. The level cancels for flat xi.
    let skew_1f = omega * fast * decay_moment2(x) * 0.5;
    let skew_2f = alpha_th * (w1 * skew_1f + th * omega * slow * decay_moment2(y) * 0.5);
    let uplift = skew_2f.abs() - skew_1f.abs();
    BergomiTwoFactorSkewTermStructureReport {
        bergomi_normalization_alpha_theta: alpha_th,
        fast_factor_kernel_decay: decay_ratio(x),
        slow_factor_kernel_decay: decay_ratio(y),
        instantaneous_fwd_var_vol_of_vol: inst_vov,
        atmf_implied_vol_skew_slope: skew_2f,
        single_factor_fast_only_skew_slope: skew_1f,
        slow_factor_long_end_skew_uplift: uplift,
    }
}
// Gatheral (2006) & Bergomi–Guyon (2012) Skew-Stickiness Ratio (`SSR`),
// Smile-Adjusted Minimum-Variance Delta & Tanaka Local-Time Stop-Loss Slippage Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatheralSsrTanakaStopLossSpec<T: Real = f64> {
    pub spot_price_s0: T,
    pub strike_price_k: T,
    pub risk_free_rate_r: T,
    pub atm_implied_vol_sigma0: T,
    pub atm_skew_slope_dsigma_dk: T,
    pub spot_vol_regression_beta: T,
    pub maturity_years_t: T,
    pub rebalancing_steps_n: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatheralSsrTanakaStopLossReport<T: Real = f64> {
    pub skew_stickiness_ratio_ssr: T,
    pub black_scholes_delta: T,
    pub black_scholes_vega: T,
    pub sticky_strike_delta_adjustment: T,
    pub minimum_variance_smile_delta: T,
    pub tanaka_local_time_expected_cost: T,
    pub discrete_stop_loss_slippage_std: T,
}

/// Beta is the ATMF volatility response to a log-spot move. At fixed
/// strike the response is beta minus skew. The stop-loss time value is
/// measured against discounted intrinsic. Slippage is a frequency proxy.
pub fn evaluate_gatheral_ssr_tanaka_stop_loss_hedging<T: Real>(
    spec: &GatheralSsrTanakaStopLossSpec<T>,
) -> GatheralSsrTanakaStopLossReport<T> {
    let s0 = spec.spot_price_s0;
    let k = spec.strike_price_k;
    let r = spec.risk_free_rate_r;
    let sig = spec.atm_implied_vol_sigma0;
    let t = spec.maturity_years_t;
    let skew = spec.atm_skew_slope_dsigma_dk;
    let beta = spec.spot_vol_regression_beta;
    let zero = T::zero();
    let log_fk = ql_math::scaled_math::forward_log_ratio(s0, k, r * t);
    let bs_delta = crate::black_scholes_delta(s0, k, sig, t, r, zero, true);
    let (bs_vega, unit) = spot_vega(s0, log_fk, sig, t, zero);
    let ssr = if skew.val() == 0. {
        T::from_f64(f64::NAN)
    } else {
        beta / skew
    };
    let sticky_strike_adj = -unit * skew;
    let mv_delta = bs_delta + unit * (beta - skew);
    let tanaka_cost = crate::black_scholes_price(s0, k, sig, t, r, zero, log_fk.val() < 0.);
    let n_steps = spec.rebalancing_steps_n.max_val(T::one());
    let slippage_std = tanaka_cost / n_steps.sqrt().sqrt();
    GatheralSsrTanakaStopLossReport {
        skew_stickiness_ratio_ssr: ssr,
        black_scholes_delta: bs_delta,
        black_scholes_vega: bs_vega,
        sticky_strike_delta_adjustment: sticky_strike_adj,
        minimum_variance_smile_delta: mv_delta,
        tanaka_local_time_expected_cost: tanaka_cost,
        discrete_stop_loss_slippage_std: slippage_std,
    }
}
// Gatheral (2006) & Demeterfi–Derman–Kamal–Zou (1999) Variance-Swap Log-Strip
// Replication, Wing-Truncation Bias & Jump-to-Default Variance Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatheralVarSwapTruncationJumpSpec<T: Real = f64> {
    pub forward_price_f0: T,
    pub diffusive_vol_sigma: T,
    pub lower_cutoff_moneyness_kl_over_f: T,
    pub upper_cutoff_moneyness_ku_over_f: T,
    pub jump_intensity_lambda_j: T,
    pub mean_jump_log_size_mu_j: T,
    pub jump_log_vol_sigma_j: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatheralVarSwapTruncationJumpReport<T: Real = f64> {
    pub exact_diffusive_variance: T,
    pub corridor_replicated_diffusive_variance: T,
    pub wing_truncation_variance_loss: T,
    pub jump_quadratic_variation_addon: T,
    pub third_order_jump_skew_error: T,
    pub total_fair_variance_swap_strike: T,
    pub fair_volatility_swap_convexity_adjusted: T,
}

/// The cutoff inputs are K/F. The full strike is annualized quadratic
/// variation, independent of both cutoff choices. The signed log-hedge
/// error includes all orders beyond quadratic. Integrate the Merton
/// quadratic-variation transform for the volatility strike. Its zero-time
/// limit is the diffusion volatility.
pub fn evaluate_gatheral_varswap_log_strip_tail_truncation<T: Real>(
    spec: &GatheralVarSwapTruncationJumpSpec<T>,
) -> GatheralVarSwapTruncationJumpReport<T> {
    let t = spec.maturity_years_t;
    let sigma = spec.diffusive_vol_sigma;
    let lo = spec.lower_cutoff_moneyness_kl_over_f;
    let hi = spec.upper_cutoff_moneyness_ku_over_f;
    let var = sigma * sigma;
    let zero = T::zero();
    let strip = VarianceStrip {
        atm: sigma,
        skew: zero,
        curvature: zero,
        t,
        flat_wings: true,
    };
    let (corridor, loss) = if spec.forward_price_f0.val() > 0.
        && spec.forward_price_f0.all_lanes_finite()
        && lo.val() >= 0.
        && hi.val() >= lo.val()
    {
        let inside = strip.variance(T::one(), lo, hi);
        if inside.val() > 0.5 * var.val() {
            let outside = strip.variance(T::one(), zero, lo)
                + strip.variance(T::one(), hi, T::from_f64(f64::INFINITY));
            (var - outside, outside)
        } else {
            (inside, var - inside)
        }
    } else {
        (T::from_f64(f64::NAN), T::from_f64(f64::NAN))
    };
    let lam = spec.jump_intensity_lambda_j;
    let mu = spec.mean_jump_log_size_mu_j;
    let std = spec.jump_log_vol_sigma_j;
    let v = std * std;
    let qv = lam * (mu * mu + v);
    // Keep the third-order residual even for tiny deterministic jumps.
    let z = mu + v * 0.5;
    let bias = if z.val().abs() <= 0.5 {
        lam * (v * (mu + v * 0.25) + jump_cubic_remainder(z))
    } else {
        weighted_jump_gap(lam, mu, v) * 2. - qv
    };
    let full = var + qv;
    let vol = jump::continuous(sigma, lam, mu, std, t);
    GatheralVarSwapTruncationJumpReport {
        exact_diffusive_variance: var,
        corridor_replicated_diffusive_variance: corridor,
        wing_truncation_variance_loss: loss,
        jump_quadratic_variation_addon: qv,
        third_order_jump_skew_error: bias,
        total_fair_variance_swap_strike: full,
        fair_volatility_swap_convexity_adjusted: vol,
    }
}
// Gatheral (2006) & Bergomi (2016) Forward-Start Cliquet Option & Forward-Smile
// Reset Vol-of-Vol Convexity Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatheralForwardStartCliquetSmileSpec<T: Real = f64> {
    pub spot_price_s0: T,
    pub reset_strike_moneyness_alpha: T,
    pub reset_time_years_t1: T,
    pub maturity_time_years_t2: T,
    pub forward_initial_variance_v0: T,
    pub mean_reversion_speed_kappa: T,
    pub vol_of_vol_eta: T,
    pub spot_vol_correlation_rho: T,
    pub risk_free_rate_r: T,
    pub dividend_yield_q: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatheralForwardStartCliquetSmileReport<T: Real = f64> {
    pub black_scholes_forward_start_call: T,
    pub forward_25d_risk_reversal: T,
    pub forward_25d_butterfly_convexity: T,
    pub local_vol_flattened_forward_call: T,
    pub stochastic_vol_forward_start_call: T,
    pub sv_minus_lv_forward_smile_premium: T,
    pub reset_integrated_variance_std: T,
}

/// Black price of a call struck at alpha times the reset spot. The
/// small-vol-of-vol smile uses unadjusted Black forward deltas ±0.25
/// and delta-neutral ATM. Each quote sets its own strike. The quadratic
/// in log strike is flat outside these wings. The local scenario transmits
/// 35% of the shift times the pre-reset decay. This is a scenario proxy.
///
/// With no interval, initial variance or volatility shock, both scenarios
/// equal the Black price. If a stressed expansion fails to give positive
/// wing quotes bracketing ATM, the smile diagnostics are NaN. The reset
/// deviation is in integrated variance units on the remaining interval.
pub fn evaluate_gatheral_forward_start_cliquet_smile<T: Real>(
    s: &GatheralForwardStartCliquetSmileSpec<T>,
) -> GatheralForwardStartCliquetSmileReport<T> {
    use ql_math::ou_moments::decay_ratio;
    let (r, q) = (s.risk_free_rate_r, s.dividend_yield_q);
    let alpha = s.reset_strike_moneyness_alpha;
    let (t1, t2) = (s.reset_time_years_t1, s.maturity_time_years_t2);
    let v0 = s.forward_initial_variance_v0;
    let kappa = s.mean_reversion_speed_kappa;
    let eta = s.vol_of_vol_eta;
    let rho = s.spot_vol_correlation_rho;
    let nan = T::from_f64(f64::NAN);
    let missing = |black| GatheralForwardStartCliquetSmileReport {
        black_scholes_forward_start_call: black,
        forward_25d_risk_reversal: nan,
        forward_25d_butterfly_convexity: nan,
        local_vol_flattened_forward_call: nan,
        stochastic_vol_forward_start_call: nan,
        sv_minus_lv_forward_smile_premium: nan,
        reset_integrated_variance_std: nan,
    };
    if ![s.spot_price_s0, alpha, r, q, t1, t2, v0]
        .iter()
        .all(Real::all_lanes_finite)
        || s.spot_price_s0.val() < 0.
        || alpha.val() <= 0.
        || t1.val() < 0.
        || t2.val() < t1.val()
        || v0.val() < 0.
    {
        return missing(nan);
    }
    let tau = t2 - t1;
    let spot = s.spot_price_s0 * (-q * t1).exp();
    let call = |sig| spot * crate::black_scholes_price(T::one(), alpha, sig, tau, r, q, true);
    let sigma = variance_root(v0);
    let bs_call = call(sigma);
    if ![kappa, eta, rho].iter().all(Real::all_lanes_finite)
        || kappa.val() < 0.
        || eta.val() < 0.
        || rho.val().abs() > 1.
    {
        return missing(bs_call);
    }
    let zero = T::zero();
    if tau.val() == 0. || v0.val() == 0. || (eta.val() == 0. && !eta.has_nonzero_derivative_lanes())
    {
        return GatheralForwardStartCliquetSmileReport {
            black_scholes_forward_start_call: bs_call,
            forward_25d_risk_reversal: zero,
            forward_25d_butterfly_convexity: zero,
            local_vol_flattened_forward_call: bs_call,
            stochastic_vol_forward_start_call: bs_call,
            sv_minus_lv_forward_smile_premium: zero,
            reset_integrated_variance_std: zero,
        };
    }

    ql_ad::TapeScope::rollback_on_err(|| {
        let kernel = decay_ratio(kappa * tau);
        let reset_var = t1 * decay_ratio(kappa * t1 * 2.);
        let reset_std = if t1.val() == 0. {
            zero
        } else {
            eta * sigma * reset_var.sqrt() * kernel * tau
        };
        let z25 = 0.674_489_750_196_081_7;
        let root = tau.sqrt();
        let rr = root * rho * eta * kernel * z25;
        let bf = eta
            * eta
            * kernel
            * kernel
            * ((T::one() - rho * rho) * tau + reset_var)
            * (z25 * z25 / 8.)
            / sigma;
        // Log strikes measured from the ATM straddle, in ATM standard deviations.
        let wing = |dv: T, z: f64| {
            let vol = sigma + dv;
            (vol, (vol * z + dv * (vol + sigma) * root * 0.5) / sigma)
        };
        let (put_shift, call_shift) = (bf - rr * 0.5, bf + rr * 0.5);
        let (put_vol, left) = wing(put_shift, -z25);
        let (call_vol, right) = wing(call_shift, z25);
        if put_vol.val() <= 0. || call_vol.val() <= 0. || left.val() >= 0. || right.val() <= 0. {
            return Err(());
        }
        let m = (alpha.ln() - (r - q + v0 * 0.5) * tau) / (sigma * root);
        let shift = if m.val() <= left.val() {
            put_shift
        } else if m.val() >= right.val() {
            call_shift
        } else {
            let slope = put_shift / left;
            m * (slope + (m - left) / (right - left) * (call_shift / right - slope))
        };
        let sv = sigma + shift;
        if sv.val() <= 0.
            || ![sv, left, right, reset_std]
                .iter()
                .all(Real::all_lanes_finite)
        {
            return Err(());
        }
        let lv_call = call(sigma + (-kappa * t1).exp() * 0.35 * shift);
        let sv_call = call(sv);
        Ok(GatheralForwardStartCliquetSmileReport {
            black_scholes_forward_start_call: bs_call,
            forward_25d_risk_reversal: rr,
            forward_25d_butterfly_convexity: bf,
            local_vol_flattened_forward_call: lv_call,
            stochastic_vol_forward_start_call: sv_call,
            sv_minus_lv_forward_smile_premium: sv_call - lv_call,
            reset_integrated_variance_std: reset_std,
        })
    })
    .unwrap_or_else(|()| missing(bs_call))
}

// Bakshi, Kapadia & Madan (`BKM`, 2003) & Gatheral (2006) Model-Free Risk-Neutral
// Volatility, Cubic Skewness (`W_t`), Quartic Kurtosis (`X_t`) & CBOE `SKEW` Index Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BakshiKapadiaMadanMomentStripSpec<T: Real = f64> {
    pub spot_price_s0: T,
    pub atm_implied_vol_sigma0: T,
    pub smile_skew_slope_beta: T,
    pub smile_curvature_gamma: T,
    pub risk_free_rate_r: T,
    pub dividend_yield_q: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BakshiKapadiaMadanMomentStripReport<T: Real = f64> {
    pub bkm_quadratic_volatility_contract_v: T,
    pub bkm_cubic_skewness_contract_w: T,
    pub bkm_quartic_kurtosis_contract_x: T,
    pub model_free_annualized_volatility: T,
    pub model_free_risk_neutral_skewness: T,
    pub model_free_risk_neutral_kurtosis: T,
    pub cboe_skew_index_level: T,
}

/// Discounted second through fourth log-return contracts and their
/// risk-neutral central diagnostics. The quadratic volatility smile uses
/// log(K/S), nonnegative vols and flat extrapolation beyond 0.755S and
/// 1.245S, the outer strikes of the original strip. The mean is from the
/// same log contract. The index is model-implied 100 − 10 ×
/// skewness. Degenerate flat returns use the Gaussian limiting shape.
pub fn evaluate_bakshi_kapadia_madan_moment_strip<T: Real>(
    s: &BakshiKapadiaMadanMomentStripSpec<T>,
) -> BakshiKapadiaMadanMomentStripReport<T> {
    let t = s.maturity_years_t;
    if ![
        s.spot_price_s0,
        s.atm_implied_vol_sigma0,
        s.smile_skew_slope_beta,
        s.smile_curvature_gamma,
        s.risk_free_rate_r,
        s.dividend_yield_q,
        t,
    ]
    .iter()
    .all(Real::all_lanes_finite)
        || s.spot_price_s0.val() <= 0.
        || t.val() < 0.
        || s.atm_implied_vol_sigma0.val() < 0.
    {
        let nan = T::from_f64(f64::NAN);
        return BakshiKapadiaMadanMomentStripReport {
            bkm_quadratic_volatility_contract_v: nan,
            bkm_cubic_skewness_contract_w: nan,
            bkm_quartic_kurtosis_contract_x: nan,
            model_free_annualized_volatility: nan,
            model_free_risk_neutral_skewness: nan,
            model_free_risk_neutral_kurtosis: nan,
            cboe_skew_index_level: nan,
        };
    }
    let carry = (s.risk_free_rate_r - s.dividend_yield_q) * t;
    let df = (-s.risk_free_rate_r * t).exp();
    let flat = [s.smile_skew_slope_beta, s.smile_curvature_gamma]
        .iter()
        .all(|x| x.val() == 0. && !x.has_nonzero_derivative_lanes());
    let (mean, vol, skew, kurt) = if t.val() == 0. || flat {
        let vol = s.atm_implied_vol_sigma0;
        (carry - vol * vol * t * 0.5, vol, T::zero(), T::from_f64(3.))
    } else {
        let ([m, q, r, h], scale) = forward_moments(s, carry);
        let var = q - m * m;
        let std = var.sqrt();
        let skew = (r - m * q * 3. + m * m * m * 2.) / var / std;
        let kurt = (h - m * r * 4. + m * m * (q * 6. - m * m * 3.)) / var / var;
        (carry + m * scale, std * scale / t.sqrt(), skew, kurt)
    };
    let var = vol * vol * t;
    let cubic = if var.val() > 0. {
        skew * var * var.sqrt()
    } else {
        T::zero()
    };
    let m2 = mean * mean;
    BakshiKapadiaMadanMomentStripReport {
        bkm_quadratic_volatility_contract_v: df * (m2 + var),
        bkm_cubic_skewness_contract_w: df * (mean * (m2 + var * 3.) + cubic),
        bkm_quartic_kurtosis_contract_x: df
            * (m2 * (m2 + var * 6.) + mean * cubic * 4. + kurt * var * var),
        model_free_annualized_volatility: vol,
        model_free_risk_neutral_skewness: skew,
        model_free_risk_neutral_kurtosis: kurt,
        cboe_skew_index_level: T::from_f64(100.) - skew * 10.,
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatheralTotalVarianceDupireLocalVolSpec<T: Real = f64> {
    pub log_forward_moneyness_y: T,
    pub atm_implied_vol_sigma0: T,
    pub log_moneyness_skew_s: T,
    pub log_moneyness_convexity_c: T,
    pub term_structure_slope_theta_t: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatheralTotalVarianceDupireLocalVolReport<T: Real = f64> {
    pub implied_volatility_at_y: T,
    pub total_implied_variance_w: T,
    pub calendar_variance_derivative_dw_dt: T,
    pub durrleman_butterfly_denominator_g: T,
    pub dupire_local_variance: T,
    pub dupire_local_volatility: T,
    pub local_to_implied_vol_ratio: T,
}

pub fn evaluate_gatheral_total_variance_dupire_local_vol<T: Real>(
    spec: &GatheralTotalVarianceDupireLocalVolSpec<T>,
) -> GatheralTotalVarianceDupireLocalVolReport<T> {
    let y = spec.log_forward_moneyness_y;
    let c = spec.log_moneyness_convexity_c;
    let t = spec.maturity_years_t;
    let sig = spec.atm_implied_vol_sigma0 + y * (spec.log_moneyness_skew_s + c * y * 0.5);
    let slope = spec.log_moneyness_skew_s + c * y;
    let w = sig * sig * t;
    let dw_dt = sig * (sig + t * spec.term_structure_slope_theta_t * 2.);
    let g = volatility_density(y, sig, slope, c, t);
    let var = if g.val() > 0. && sig.val() >= 0. {
        dw_dt / g
    } else {
        T::from_f64(f64::NAN)
    };
    let (local, ratio) =
        if sig.val() == 0. && g.val() == 1. && spec.term_structure_slope_theta_t.val() == 0. {
            (sig, T::one())
        } else {
            let local = var.sqrt();
            (local, local / sig)
        };
    GatheralTotalVarianceDupireLocalVolReport {
        implied_volatility_at_y: sig,
        total_implied_variance_w: w,
        calendar_variance_derivative_dw_dt: dw_dt,
        durrleman_butterfly_denominator_g: g,
        dupire_local_variance: var,
        dupire_local_volatility: local,
        local_to_implied_vol_ratio: ratio,
    }
}
// Roger Lee (2004, J. Financial Econometrics) & Gatheral (2006, The Volatility Surface, Ch. 3)
// Moment Formula, Extreme Wing Implied Variance Slopes & Critical Moment Explosion Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RogerLeeWingMomentSlopeBoundSpec<T: Real = f64> {
    pub critical_upper_moment_p_tilde: T,
    pub critical_lower_moment_q_tilde: T,
    pub atm_total_variance_w0: T,
    pub extreme_log_moneyness_k: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RogerLeeWingMomentSlopeBoundReport<T: Real = f64> {
    pub right_wing_variance_slope_beta_r: T,
    pub left_wing_variance_slope_beta_l: T,
    pub inverted_upper_moment_from_slope: T,
    pub inverted_lower_moment_from_slope: T,
    /// Sum of squared round-trip errors, relative for moments above one.
    pub lee_moment_bijection_residual: T,
    pub asymptotic_wing_total_variance: T,
    pub asymptotic_wing_implied_volatility: T,
}

/// Lee's moment formula, rationalized to avoid cancellation for large moments.
pub(crate) fn lee_wing_slope<T: Real>(moment: T) -> T {
    if moment.val() == f64::INFINITY {
        return T::zero();
    }
    let den = moment.sqrt() + (moment + 1.).sqrt();
    T::from_f64(2.) / den / den
}

pub fn evaluate_roger_lee_wing_moment_slope_bound<T: Real>(
    spec: &RogerLeeWingMomentSlopeBoundSpec<T>,
) -> RogerLeeWingMomentSlopeBoundReport<T> {
    // Lee's moment formula, rationalized both at beta=2 and at beta=0.
    let wing = |moment: T| {
        if moment.val() == f64::INFINITY {
            return (T::zero(), moment, T::zero());
        }
        let beta = lee_wing_slope(moment);
        let m = moment.val();
        let gap = if m < 0.25 {
            let root = m.sqrt();
            root * 4. / (root + (m + 1.).sqrt())
        } else {
            2. - beta.val()
        };
        // The inverse composed with the slope is the identity. Keep its
        // exact risk even where the intermediate slope derivative underflows.
        let inverse = (gap * gap / (beta.val() * 8.)).clamp(0., f64::MAX);
        let error = (m - inverse) / m.max(1.);
        (beta, moment + (inverse - m), T::from_f64(error * error))
    };
    let (beta_r, p_inv, p_err) = wing(spec.critical_upper_moment_p_tilde);
    let (beta_l, q_inv, q_err) = wing(spec.critical_lower_moment_q_tilde);
    let bij_res = p_err + q_err;
    let k = spec.extreme_log_moneyness_k;
    // The two smooth splice weights multiply to 0.01²/4. Compute the
    // smaller one by division to retain the far opposite wing.
    let abs_k = ql_math::scaled_math::hypot(k, T::from_f64(0.01));
    let right = k.val() >= 0.;
    let large = abs_k * 0.5 + if right { k * 0.5 } else { -k * 0.5 };
    let small = T::from_f64(0.000025) / large;
    let (pos_k, neg_k) = if right {
        (large, small)
    } else {
        (small, large)
    };
    let w_wing = spec.atm_total_variance_w0 + beta_r * pos_k + beta_l * neg_k;
    let iv_wing = w_wing.sqrt() / spec.maturity_years_t.sqrt();
    RogerLeeWingMomentSlopeBoundReport {
        right_wing_variance_slope_beta_r: beta_r,
        left_wing_variance_slope_beta_l: beta_l,
        inverted_upper_moment_from_slope: p_inv,
        inverted_lower_moment_from_slope: q_inv,
        lee_moment_bijection_residual: bij_res,
        asymptotic_wing_total_variance: w_wing,
        asymptotic_wing_implied_volatility: iv_wing,
    }
}
// Fukasawa (2014, Finance and Stochastics 18(1), "Volatility Derivatives and Model-Free
// Implied Quantities"), Neuberger (2012, Review of Financial Studies 25(11), "Realized Skewness"),
// & Gatheral (2006, The Volatility Surface, Ch. 11)
// Gamma Swap, Variance Swap & Neuberger Realized Skewness Swap Strip Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FukasawaNeubergerGammaSkewnessSwapSpec<T: Real = f64> {
    pub forward_price_f0: T,
    pub atm_volatility_sigma0: T,
    pub log_moneyness_skew_slope_alpha: T,
    pub log_moneyness_curvature_beta: T,
    pub realized_spot_weighted_variance: T,
    pub maturity_years_t: T,
    pub variance_notional_n_var: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FukasawaNeubergerGammaSkewnessSwapReport<T: Real = f64> {
    pub fair_variance_swap_variance_strike: T,
    pub fair_gamma_swap_variance_strike: T,
    pub gamma_minus_variance_swap_basis_bps: T,
    pub neuberger_model_free_skewness_swap_rate: T,
    pub entropy_contract_annualized_vol: T,
    pub gamma_swap_mark_to_market_npv: T,
}

/// Annualized log and entropy contracts for a forward martingale. Their
/// continuous-path variance and gamma interpretations assume continuous
/// monitoring. The quadratic volatility smile has flat wings outside
/// [0.25 F, 2.5 F]. The skew quote divides Neuberger's horizon third moment
/// by the cubed ATM standard deviation. Realized variance already includes
/// the spot weight. MTM is the undiscounted long-side cash difference.
pub fn evaluate_fukasawa_neuberger_gamma_skewness_swap_strip<T: Real>(
    s: &FukasawaNeubergerGammaSkewnessSwapSpec<T>,
) -> FukasawaNeubergerGammaSkewnessSwapReport<T> {
    let t = s.maturity_years_t;
    let sigma = s.atm_volatility_sigma0;
    let strip = VarianceStrip {
        atm: sigma,
        skew: s.log_moneyness_skew_slope_alpha,
        curvature: s.log_moneyness_curvature_beta * 0.5,
        t,
        flat_wings: true,
    };
    let (variance, basis) = if s.forward_price_f0.val() > 0.
        && s.forward_price_f0.all_lanes_finite()
        && t.val() >= 0.
        && sigma.val() >= 0.
    {
        strip.full_strip::<true>()
    } else {
        (T::from_f64(f64::NAN), T::from_f64(f64::NAN))
    };
    let gamma = variance + basis;
    let skew = if t.val() == 0. || (basis.val() == 0. && sigma.val() == 0.) {
        T::zero()
    } else {
        basis * 3. / sigma / sigma / sigma / t.sqrt()
    };
    FukasawaNeubergerGammaSkewnessSwapReport {
        fair_variance_swap_variance_strike: variance,
        fair_gamma_swap_variance_strike: gamma,
        gamma_minus_variance_swap_basis_bps: basis * 10_000.,
        neuberger_model_free_skewness_swap_rate: skew,
        entropy_contract_annualized_vol: if gamma.val() == 0. {
            sigma
        } else {
            gamma.sqrt()
        },
        gamma_swap_mark_to_market_npv: s.variance_notional_n_var
            * (s.realized_spot_weighted_variance - gamma),
    }
}

// E[(J² + 2 d J)²] for a normal log jump J. Expanding in orthogonal
// Gaussian polynomials keeps the expression nonnegative under offsetting drift.
pub(super) fn jump_square_moment<T: Real>(mean: T, std: T, d: T) -> T {
    let v = std * std;
    let constant = mean * (mean + d * 2.) + v;
    let linear = (mean + d) * std * 2.;
    constant * constant + linear * linear + v * v * 2.
}

// Keep the Poisson intensity with the exponential when an individual
// jump's gross mean is outside binary64 but its compensator is finite.
fn jump_compensator<T: Real>(rate: T, log_mean: T) -> T {
    if log_mean.val() <= 700. {
        return rate * log_mean.exp_m1();
    }
    if rate.val() == 0. && !rate.has_nonzero_derivative_lanes() {
        return T::zero();
    }
    let gross = ql_math::scaled_math::scaled_exp(ql_ad::ScaledJetCoeff::from_f64(log_mean.val()));
    T::sum_products(&[(gross, [rate, (log_mean - log_mean.val()).exp()])]) - rate
}

// λ E[exp(J)−1−J]. The compensated drift can be much smaller than the jump.
fn weighted_jump_gap<T: Real>(rate: T, mean: T, variance: T) -> T {
    let u = mean + variance * 0.5;
    if u.val().abs() <= 0.5 {
        rate * (variance * 0.5 + u * u * ql_math::ou_moments::decay_moment2(-u))
    } else if u.val() <= 700. {
        rate * (u.exp_m1() - mean)
    } else {
        jump_compensator(rate, u) - rate * mean
    }
}

// 2 (exp(z)−1−z−z²/2), for |z| <= 1/2.
fn jump_cubic_remainder<T: Real>(z: T) -> T {
    use ql_math::ou_moments::{INV_FACTORIAL, lift_maclaurin};
    z * z * z * 2. * lift_maclaurin(z, &INV_FACTORIAL[3..])
}

// Taylor estimate of E[sqrt(RV)] around E[RV]. It can leave the physical
// range when dispersion is large, particularly for rare jumps.
pub(super) fn volatility_swap_approximation<T: Real>(mean: T, variance: T, skew: T) -> (T, T, T) {
    if mean.val() == 0. && variance.val() == 0. {
        return (T::zero(), T::zero(), T::zero());
    }
    let root = mean.sqrt();
    let second = (variance / mean / root) * 0.125;
    let wedge = if variance.val() > 0. && (skew.val() != 0. || skew.has_nonzero_derivative_lanes())
    {
        second * (T::one() - skew * variance.sqrt() / mean * 0.5)
    } else {
        second
    };
    (root, root - wedge, wedge)
}

/// Specification for the Broadie–Jain (2008) discrete-sampling and Merton jump-diffusion variance
/// and volatility swap engine.
///
/// Reference: Broadie & Jain (2008, *International Journal of Theoretical and Applied Finance* 11(8), "The Effect of Jumps and Discrete
/// Sampling on Volatility and Variance Swaps"), Gatheral (2006), Carr & Wu (2009).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BroadieJainVarianceSwapSpec<T: Real> {
    /// Diffusive volatility $\sigma$.
    pub diffusive_volatility_sigma: T,
    /// Poisson jump arrival intensity $\lambda_J$ (per year).
    pub jump_intensity_lambda_j: T,
    /// Mean log-jump size $\mu_J$.
    pub mean_log_jump_mu_j: T,
    /// Standard deviation of log-jump size $\delta_J$.
    pub std_log_jump_delta_j: T,
    /// Risk-free interest rate $r$.
    pub risk_free_rate_r: T,
    /// Dividend yield $q$.
    pub dividend_yield_q: T,
    /// Number of discrete monitoring periods $n$ over $[0, T]$.
    pub discrete_sampling_periods_n: T,
    /// Swap maturity $T$ (in years).
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_broadie_jain_discrete_sampling_jump_variance_swap`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BroadieJainVarianceSwapAnalytics<T: Real> {
    /// Continuously sampled jump-diffusion fair variance swap strike $K_{\text{var}}^{\text{cont}}$.
    pub continuous_variance_swap_strike: T,
    /// Discretely sampled fair variance swap strike $K_{\text{var}}^{\text{disc}}(n)$.
    pub discrete_variance_swap_strike: T,
    /// Total jump + discrete-sampling variance strike bias in variance points ($\times 10^4$).
    pub jump_and_discretization_bias_bps: T,
    /// Convexity-adjusted fair volatility swap strike $K_{\text{vol}}^{\text{disc}}(n)$.
    pub convexity_adjusted_vol_swap_strike: T,
}

/// Merton jump diffusion with n equally spaced returns. Annualize their
/// squared sum by T = n Δt. Condition on the jump count per interval and
/// integrate the transform of the squared returns for the volatility strike.
/// At T = 0 take the short-time limit with the number of returns fixed.
/// The volatility leg supports n ≥ 1 and up to 2^52 expected jumps per
/// observation. Outside this count range it reports NaN.
pub fn evaluate_broadie_jain_discrete_sampling_jump_variance_swap<T: Real>(
    s: &BroadieJainVarianceSwapSpec<T>,
) -> BroadieJainVarianceSwapAnalytics<T> {
    let sigma = s.diffusive_volatility_sigma;
    let (lam, mu, std) = (
        s.jump_intensity_lambda_j,
        s.mean_log_jump_mu_j,
        s.std_log_jump_delta_j,
    );
    let n = s.discrete_sampling_periods_n;
    let t = s.maturity_years_t;
    let dt = t / n;
    let diff = sigma * sigma;
    let jump = lam * (mu * mu + std * std);
    let cont = diff + jump;
    let drift = s.risk_free_rate_r
        - s.dividend_yield_q
        - diff * 0.5
        - weighted_jump_gap(lam, mu, std * std);
    let sampling = dt * drift * drift;
    let disc = cont + sampling;
    let vol = jump::discrete(sigma, lam, mu, std, drift, n, t);
    BroadieJainVarianceSwapAnalytics {
        continuous_variance_swap_strike: cont,
        discrete_variance_swap_strike: disc,
        jump_and_discretization_bias_bps: (jump + sampling) * 10_000.,
        convexity_adjusted_vol_swap_strike: vol,
    }
}

/// Specification for the Carr & Lee (2009, Annual Review of Financial Economics) /
/// Gatheral (2006, Ch. 11) volatility swap convexity correction and variance dispersion engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrLeeVolatilitySwapSpec<T: Real> {
    /// Initial instantaneous variance $v_0 > 0$.
    pub initial_variance_v0: T,
    /// Long-run mean-reverting variance level $\theta > 0$.
    pub long_run_variance_theta: T,
    /// Variance mean-reversion speed $\kappa > 0$.
    pub mean_reversion_speed_kappa: T,
    /// Volatility of variance (vol-of-vol) $\xi > 0$.
    pub vol_of_vol_xi: T,
    /// Standardized skewness $\gamma_{\text{skew}}$ of realized variance distribution.
    pub realized_variance_skewness_gamma: T,
    /// Maturity $T > 0$ (years).
    pub maturity_years_t: T,
}

/// Analytical outputs for the Carr-Lee volatility swap convexity engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrLeeVolatilitySwapAnalytics<T: Real> {
    /// Fair variance swap volatility strike $K_{\text{var}} = \sqrt{\mathbb{E}\[RV_{\[0,T\]}\]}$.
    pub variance_swap_fair_strike_k_var: T,
    /// Exact integrated variance-of-variance $\text{Var}(RV_{\[0,T\]})$.
    pub integrated_variance_of_variance: T,
    /// Taylor convexity wedge $K_{\text{var}} - K_{\text{vol}}$.
    pub volatility_swap_convexity_wedge: T,
    /// Taylor estimate of the fair volatility strike.
    pub volatility_swap_fair_strike_k_vol: T,
}

/// Exact first two moments of annualized Heston integrated variance.
/// The third-order Taylor estimate of the volatility strike uses the supplied
/// skewness and is intended for small relative dispersion.
pub fn evaluate_carr_lee_robust_volatility_swap_convexity_correction<T: Real>(
    s: &CarrLeeVolatilitySwapSpec<T>,
) -> CarrLeeVolatilitySwapAnalytics<T> {
    use ql_math::ou_moments::{mean_reverting_average, variance_of_cir_average};
    let (t, k) = (s.maturity_years_t, s.mean_reversion_speed_kappa);
    let (v, theta) = (s.initial_variance_v0, s.long_run_variance_theta);
    let mean = mean_reverting_average(v, theta, k * t);
    let variance = variance_of_cir_average(v, k, theta, s.vol_of_vol_xi, t);
    let (root, vol, wedge) =
        volatility_swap_approximation(mean, variance, s.realized_variance_skewness_gamma);
    CarrLeeVolatilitySwapAnalytics {
        variance_swap_fair_strike_k_var: root,
        integrated_variance_of_variance: variance,
        volatility_swap_convexity_wedge: wedge,
        volatility_swap_fair_strike_k_vol: vol,
    }
}
// ============================================================================
// Gatheral (2006) & Gatheral-Jacquier (2014) SVI Raw-to-Jump-Wing & Durrleman Density
// ============================================================================
/// Specification for the Gatheral (2006, Ch. 3) / Gatheral & Jacquier (2014, *QF* 14(1))
/// Raw-SVI to Jump-Wing (SVI-JW) reparameterization and Durrleman butterfly density engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatheralJacquierSviJumpWingSpec<T: Real> {
    /// Raw SVI vertical total-variance level $a$.
    pub raw_svi_a: T,
    /// Raw SVI wing slope factor $b > 0$.
    pub raw_svi_b: T,
    /// Raw SVI correlation/asymmetry parameter $\rho \in (-1, 1)$.
    pub raw_svi_rho: T,
    /// Raw SVI log-moneyness vertex shift $m$.
    pub raw_svi_m: T,
    /// Raw SVI ATM vertex smoothing parameter $\sigma > 0$.
    pub raw_svi_sigma: T,
    /// Evaluation log-forward moneyness $k = \ln(K / F)$.
    pub evaluation_log_moneyness_k: T,
    /// Option expiry $T > 0$ (years).
    pub expiry_years_t: T,
}

/// Analytical outputs for the Gatheral-Jacquier SVI-JW and Durrleman density engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatheralJacquierSviJumpWingAnalytics<T: Real> {
    /// SVI-Jump-Wing ATM variance $v_t = w(0) / T$.
    pub atm_jump_wing_variance_v_t: T,
    /// SVI-Jump-Wing ATM volatility skew $\psi_t = \left.\frac{\partial \sigma_{\text{BS}}}{\partial k}\right|_{k=0} \sqrt{T}$.
    pub atm_jump_wing_skew_psi_t: T,
    /// Durrleman (2010) / Gatheral-Jacquier butterfly no-arbitrage density factor $g(k) > 0$.
    pub durrleman_butterfly_density_g_k: T,
    /// Exact SVI implied volatility $\sigma_{\text{SVI}}(k, T) = \sqrt{w(k) / T}$ at $(k, T)$.
    pub svi_implied_volatility_sigma_k: T,
}

/// Evaluates the Gatheral & Jacquier (2014, Section 3.3 & Eq. 2.1) Raw-SVI to SVI-Jump-Wing
/// reparameterization and Durrleman butterfly arbitrage density $g(k)$ at log-moneyness $k$.
pub fn evaluate_gatheral_jacquier_svi_raw_to_jump_wing_reparameterization<T: Real>(
    spec: &GatheralJacquierSviJumpWingSpec<T>,
) -> GatheralJacquierSviJumpWingAnalytics<T> {
    let slice = |k| {
        raw_svi_terms(
            k,
            spec.raw_svi_a,
            spec.raw_svi_b,
            spec.raw_svi_rho,
            spec.raw_svi_m,
            spec.raw_svi_sigma,
        )
    };
    let atm = slice(T::zero());
    let point = slice(spec.evaluation_log_moneyness_k);
    GatheralJacquierSviJumpWingAnalytics {
        atm_jump_wing_variance_v_t: atm.w / spec.expiry_years_t,
        atm_jump_wing_skew_psi_t: atm.wp / (atm.w.sqrt() * 2.),
        durrleman_butterfly_density_g_k: point.g,
        svi_implied_volatility_sigma_k: (point.w / spec.expiry_years_t).sqrt(),
    }
}
/// Input specification for the Buehler (2006, *Finance and Stochastics*) / Bergomi (2016)
/// consistent double-exponential forward variance curve and vol-of-vol term structure model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BuehlerVarianceCurveSpec<T: Real> {
    /// Short-end spot instantaneous variance $\xi_0 = v_0(0)$ (e.g., $0.040$).
    pub short_variance_xi0: T,
    /// Long-run asymptotic forward variance $\xi_\infty$ (e.g., $0.048$).
    pub long_variance_xi_inf: T,
    /// Intermediate variance hump amplitude $\xi_{\text{hump}}$ (e.g., $0.015$).
    pub hump_variance_amplitude_xi_hump: T,
    /// Fast mean-reversion speed $\kappa_1 > 0$ (e.g., $2.4$).
    pub fast_mean_reversion_kappa1: T,
    /// Slow/hump mean-reversion speed $\kappa_2 > 0$ (e.g., $0.55$).
    pub slow_mean_reversion_kappa2: T,
    /// Fast factor volatility of variance $\omega_1$ (e.g., $1.35$).
    pub fast_factor_vol_of_vol_omega1: T,
    /// Slow factor volatility of variance $\omega_2$ (e.g., $0.45$).
    pub slow_factor_vol_of_vol_omega2: T,
    /// Factor Brownian correlation $\rho_{12} \in (-1, 1)$ (e.g., $0.35$).
    pub factor_correlation_rho12: T,
    /// Option / variance swap maturity $T$ in years (e.g., $1.5$).
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_buehler_consistent_double_exponential_variance_curve`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BuehlerVarianceCurveAnalytics<T: Real> {
    /// Terminal instantaneous forward variance $v_0(T)$.
    pub terminal_forward_variance: T,
    /// Integrated total variance $W_0(T) = \int_0^T v_0(u)\,du$.
    pub integrated_total_variance: T,
    /// Fair variance swap volatility strike $\sigma_{\text{VS}}(T) = \sqrt{W_0(T)/T}$.
    pub fair_variance_swap_volatility_strike: T,
    /// Effective term-structure vol-of-variance $\nu_{\text{eff}}(T)$ on the $T$-maturity variance swap.
    pub effective_variance_swap_vol_of_vol: T,
}

fn decayed_product<T: Real>(a: T, b: T, x: T) -> T {
    if x.val() <= 600. && (a.val() * b.val()).is_normal() {
        return a * b * (-x).exp();
    }
    let decay = ql_ad::ScaledJetCoeff::from_log_product(1., -x.val());
    if decay.is_zero() {
        T::zero()
    } else {
        T::sum_products(&[(decay, [a, b, (T::from_f64(x.val()) - x).exp()])])
    }
}

// Terminal variance, integrated variance and its time average. Carry the
// integral separately to preserve a small endpoint derivative at long tenors.
fn exponential_variance<T: Real>(v: T, theta: T, k: T, t: T, x: T) -> [T; 3] {
    use ql_math::ou_moments::{decay_moment2, decay_ratio, mean_reverting_average};
    if x.val() > 8. {
        let diff = v - theta;
        let forward = if x.val() <= 600. {
            diff.mul_add((-x).exp(), theta)
        } else {
            theta + decayed_product(diff, T::one(), x)
        };
        // Integrate f'=k(θ−f) directly.
        let excess = exposure_ratio(v - forward, k);
        let average = if x.val().is_infinite() {
            excess / t
        } else {
            (v - forward) / x
        };
        [forward, theta.mul_add(t, excess), theta + average]
    } else if x.val() < f64::MIN_POSITIVE && k.val() != 0. && t.val() != 0. {
        let one = ql_ad::ScaledJetCoeff::from_f64(1.);
        let forward = v + T::sum_products(&[(one, [theta - v, k, t, decay_ratio(x)])]);
        let avg = v + T::sum_products(&[(one, [theta - v, k, t, decay_moment2(x)])]);
        [forward, t * avg, avg]
    } else {
        let avg = mean_reverting_average(v, theta, x);
        [v * (-x).exp() - theta * (-x).exp_m1(), t * avg, avg]
    }
}

/// Evaluates the Buehler (2006) / Bergomi (2016) consistent double-exponential forward variance
/// curve $v_0(t) = \xi_\infty + (\xi_0 - \xi_\infty)e^{-\kappa_1 t} + \xi_{\text{hump}}\kappa_2 t e^{-\kappa_2 t}$,
/// its exact analytical integral $W_0(T)$, fair variance swap strike, and two-factor vol-of-variance.
pub fn evaluate_buehler_consistent_double_exponential_variance_curve<T: Real>(
    spec: &BuehlerVarianceCurveSpec<T>,
) -> BuehlerVarianceCurveAnalytics<T> {
    use ql_math::ou_moments::{
        decay_moment2, decay_ratio, exponential_b, exponential_difference_square,
    };
    let t = spec.maturity_years_t;
    let (fast, slow) = (
        spec.fast_mean_reversion_kappa1,
        spec.slow_mean_reversion_kappa2,
    );
    let x = fast * t;
    let y = slow * t;
    let v0 = spec.short_variance_xi0;
    let long = spec.long_variance_xi_inf;
    let hump = spec.hump_variance_amplitude_xi_hump;
    let [base, total, avg] = exponential_variance(v0, long, fast, t, x);
    let (terminal, integrated, mean) = if y.val() > 8. {
        let tail = decayed_product(hump, T::one(), y);
        let end = decayed_product(hump, y, y);
        let residual = hump - tail - end;
        let area = exposure_ratio(residual, slow);
        let component = if y.val().is_infinite() {
            area / t
        } else {
            residual / y
        };
        (base + end, total + area, avg + component)
    } else if y.val() < f64::MIN_POSITIVE && slow.val() != 0. && t.val() != 0. {
        let one = ql_ad::ScaledJetCoeff::from_f64(1.);
        let end = T::sum_products(&[(one, [hump, slow, t, (-y).exp()])]);
        let weight = decay_ratio(y) - decay_moment2(y);
        let component = T::sum_products(&[(one, [hump, slow, t, weight])]);
        (base + end, total + t * component, avg + component)
    } else {
        let e = (-y).exp();
        let integrated_hump = if y.val().abs() <= 0.5 {
            y * (decay_ratio(y) - decay_moment2(y))
        } else {
            decay_ratio(y) - e
        };
        let component = hump * integrated_hump;
        (base + hump * y * e, total + t * component, avg + component)
    };
    let a = spec.fast_factor_vol_of_vol_omega1;
    let b = spec.slow_factor_vol_of_vol_omega2;
    let scale = a.val().abs().max(b.val().abs());
    let (a, b, scale) = if scale > 0. && !(1e-100..=1e100).contains(&scale) {
        (a / scale, b / scale, scale)
    } else {
        (a, b, 1.)
    };
    let rho = spec.factor_correlation_rho12;
    let m = x + y;
    let d = (slow - fast) * t;
    let second = || decay_ratio(y * 2.);
    let mut norm_scale = T::from_f64(scale);
    let variance = if rho.val().abs() > 0.9 && d.val().abs() <= 0.25 && m.val() <= 80. {
        // Resolve nearly opposing loadings before taking their squared norm.
        let sum = rho.mul_add(b, a);
        let delta = a * d;
        let orth = (T::one() - rho) * (T::one() + rho) * b * b;
        (sum * sum + orth) * second()
            + sum * delta * exponential_b(m, d, 1.) * 2.
            + delta * delta * exponential_difference_square(m, d)
    } else if x.val().min(y.val()) > 35. {
        // Project exp(-x u) on exp(-y u) at the infinite-horizon limit.
        // Omitted squared loadings are below exp(-70).
        let unit = T::from_f64(fast.val().min(slow.val()));
        norm_scale /= unit.sqrt() * t.sqrt();
        let delta = a * ((slow - fast) * 0.5 / (slow * 0.5 + fast * 0.5));
        let parallel = rho.mul_add(b, a) + delta;
        let orth = (T::one() - rho) * (T::one() + rho) * b * b;
        ((parallel * parallel + orth) * (unit / slow) + delta * delta * (unit / fast)) * 0.5
    } else {
        a * a * decay_ratio(x * 2.) + rho * a * b * decay_ratio(m) * 2. + b * b * second()
    };
    BuehlerVarianceCurveAnalytics {
        terminal_forward_variance: terminal,
        integrated_total_variance: integrated,
        fair_variance_swap_volatility_strike: variance_root(mean),
        effective_variance_swap_vol_of_vol: if variance.val() == 0. {
            T::zero()
        } else {
            variance.sqrt() * norm_scale
        },
    }
}
/// Input specification for the Gatheral & Jacquier (2014, *Quantitative Finance* 14(1))
/// & Roper (2010) SVI implied volatility surface calendar-spread and Durrleman butterfly
/// no-arbitrage density and Dupire local volatility engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatheralJacquierSviSurfaceArbitrageSpec<T: Real> {
    /// Log-moneyness $k = \ln(K / F_T)$ (e.g., $-0.10$).
    pub log_moneyness_k: T,
    /// SVI level parameter $a$ at slice $T_1$ (e.g., $0.024$).
    pub svi_level_a: T,
    /// SVI wing slope parameter $b > 0$ (e.g., $0.14$).
    pub svi_slope_b: T,
    /// SVI skew correlation parameter $\rho \in (-1, 1)$ (e.g., $-0.45$).
    pub svi_correlation_rho: T,
    /// SVI translation center $m$ (e.g., $0.02$).
    pub svi_center_m: T,
    /// SVI curvature smoothing parameter $\sigma > 0$ (e.g., $0.18$).
    pub svi_smoothness_sigma: T,
    /// Slice maturity $T_1$ in years (e.g., $1.0$).
    pub maturity_years_t1: T,
    /// Instantaneous forward variance rate $\partial_T w(k, T_1) > 0$ across slices (e.g., $0.048$).
    pub calendar_variance_growth_dw_dt: T,
}

/// Analytics returned by [`evaluate_gatheral_jacquier_svi_calendar_and_butterfly_arbitrage`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatheralJacquierSviSurfaceArbitrageAnalytics<T: Real> {
    /// Total implied variance $w(k, T_1) = a + b\big(\rho(k - m) + \sqrt{(k - m)^2 + \sigma^2}\big)$.
    pub total_implied_variance_w: T,
    /// Gatheral–Jacquier / Durrleman butterfly density function $g(k) > 0$.
    pub durrleman_butterfly_density_g: T,
    /// Roger Lee right/left wing slope margin $2 - b(1 + |\rho|) > 0$.
    pub roger_lee_wing_slope_margin: T,
    /// Extracted Dupire local volatility $\sigma_{\text{loc}}(k, T_1) = \sqrt{\frac{\partial_T w(k, T_1)}{g(k)}}$.
    pub dupire_local_volatility: T,
}

/// Evaluates the Gatheral & Jacquier (2014, Eqs. 2.1, 3.1–3.4) SVI total variance $w(k)$,
/// Durrleman butterfly density
/// $$g(k) = \left(1 - \frac{k w'(k)}{2 w(k)}\right)^2 - \frac{(w'(k))^2}{4}\left(\frac{1}{w(k)} + \frac{1}{4}\right) + \frac{w''(k)}{2},$$
/// and the Dupire local volatility $\sigma_{\text{loc}}(k, T_1)$ at fixed forward log-moneyness.
pub fn evaluate_gatheral_jacquier_svi_calendar_and_butterfly_arbitrage<T: Real>(
    spec: &GatheralJacquierSviSurfaceArbitrageSpec<T>,
) -> GatheralJacquierSviSurfaceArbitrageAnalytics<T> {
    let b = spec.svi_slope_b;
    let rho = spec.svi_correlation_rho;
    let terms = raw_svi_terms(
        spec.log_moneyness_k,
        spec.svi_level_a,
        b,
        rho,
        spec.svi_center_m,
        spec.svi_smoothness_sigma,
    );
    let dw = spec.calendar_variance_growth_dw_dt;
    let local = if spec.maturity_years_t1.val() > 0.
        && terms.w.val() > 0.
        && terms.g.val() > 0.
        && dw.val() >= 0.
    {
        dw.sqrt() / terms.g.sqrt()
    } else {
        T::from_f64(f64::NAN)
    };
    GatheralJacquierSviSurfaceArbitrageAnalytics {
        total_implied_variance_w: terms.w,
        durrleman_butterfly_density_g: terms.g,
        roger_lee_wing_slope_margin: T::from_f64(2.) - b * (T::one() + rho.abs()),
        dupire_local_volatility: local,
    }
}
/// Input specification for the Carr & Madan (1998, *Towards a Theory of Volatility Trading*),
/// Neuberger (1994, *Review of Financial Studies* 7(4)), & Demeterfi, Derman, Kamal & Zou
/// (1999, *Journal of Derivatives* 6(4)) log-contract $1/K^2$ static strip variance swap
/// replication and discrete-rebalancing slippage engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrMadanNeubergerLogContractReplicationSpec<T: Real> {
    /// ATMF implied volatility $\sigma_{\text{ATM}}$ (e.g., $0.20$).
    pub atm_implied_volatility_sigma: T,
    /// Implied volatility log-moneyness skew $\psi_{\text{skew}} = \partial_k \sigma(0) < 0$ (e.g., $-0.22$).
    pub smile_skew_slope_psi: T,
    /// Implied volatility smile wing curvature $\kappa_{\text{wing}} = \partial_{kk}^2 \sigma(0) > 0$ (e.g., $0.45$).
    pub smile_wing_curvature_kappa: T,
    /// Dimensionless strike grid spacing $\Delta k = \Delta K / F_0$ (e.g., $0.025$).
    pub strike_grid_spacing_dk: T,
    /// Number of discrete dynamic delta-hedging rebalancings $N_{\text{reb}}$ over $[0, T]$ (e.g., $252.0$).
    pub discrete_rebalancing_count_n: T,
    /// Maturity $T$ in years (e.g., $1.0$).
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_carr_madan_neuberger_log_contract_variance_replication`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrMadanNeubergerLogContractReplicationAnalytics<T: Real> {
    /// Fair variance swap strike $K_{\text{var}} = \frac{2e^{rT}}{T}\big(\int_0^{F_0}\frac{P(K)}{K^2}dK + \int_{F_0}^\infty \frac{C(K)}{K^2}dK\big)$.
    pub fair_variance_swap_strike: T,
    /// OTM put strip contribution $K_{\text{var,put}} = \frac{2e^{rT}}{T}\int_0^{F_0}\frac{P(K)}{K^2}dK$.
    pub otm_put_strip_variance_contribution: T,
    /// OTM call strip contribution $K_{\text{var,call}} = \frac{2e^{rT}}{T}\int_{F_0}^\infty\frac{C(K)}{K^2}dK$.
    pub otm_call_strip_variance_contribution: T,
    /// Approximate replication RMSE from grid spacing and hedge frequency.
    pub discrete_replication_rmse: T,
}

/// Static replication in log strike, with the supplied quadratic volatility
/// smile on [0.25 F, 2.5 F] and flat wings beyond it. The discrete strike
/// and rebalancing RMSE is a separate tracking-error approximation.
pub fn evaluate_carr_madan_neuberger_log_contract_variance_replication<T: Real>(
    s: &CarrMadanNeubergerLogContractReplicationSpec<T>,
) -> CarrMadanNeubergerLogContractReplicationAnalytics<T> {
    let sigma = s.atm_implied_volatility_sigma;
    let strip = VarianceStrip {
        atm: sigma,
        skew: s.smile_skew_slope_psi,
        curvature: s.smile_wing_curvature_kappa * 0.5,
        t: s.maturity_years_t,
        flat_wings: true,
    };
    let put = strip.variance(T::one(), T::zero(), T::one());
    let call = strip.variance(T::one(), T::one(), T::from_f64(f64::INFINITY));
    let strike = put + call;
    let relative = if strip.flat() {
        sigma
    } else if sigma.val() == 0. && strike.val() == 0. {
        T::zero()
    } else {
        strike / sigma
    };
    let rmse = relative * ql_math::scaled_math::hypot(sigma, s.strike_grid_spacing_dk)
        / (s.discrete_rebalancing_count_n.sqrt() * std::f64::consts::SQRT_2);
    CarrMadanNeubergerLogContractReplicationAnalytics {
        fair_variance_swap_strike: strike,
        otm_put_strip_variance_contribution: put,
        otm_call_strip_variance_contribution: call,
        discrete_replication_rmse: rmse,
    }
}
/// Input specification for the Martin (2017, *Quarterly Journal of Economics*
/// 132(1)) & Bondarenko (2014, *Review of Derivatives Research* 17(1)) Simple
/// Variance Swap (SVIX) Jump-Robust Lower Bound & Crash-Entropy Wedge engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MartinBondarenkoSimpleVarianceSvixSpec<T: Real> {
    /// Forward index price $F_{t,T} > 0$.
    pub forward_price_f0: T,
    /// Risk-free interest rate $r$.
    pub risk_free_rate_r: T,
    /// At-the-money Black-Scholes volatility $\sigma_{\text{ATM}} > 0$.
    pub atm_volatility_sigma: T,
    /// Downside implied-volatility skew slope $\psi_{\text{skew}} < 0$.
    pub downside_skew_slope_psi: T,
    /// Crash jump arrival intensity $\lambda_J > 0$.
    pub crash_jump_intensity_lambda: T,
    /// Mean log jump size in a market crash $\mu_J < 0$.
    pub crash_log_jump_mean_mu_j: T,
    /// Representative agent relative risk aversion $\gamma > 0$.
    pub relative_risk_aversion_gamma: T,
    /// Option horizon in years $T > 0$.
    pub horizon_years_t: T,
}

/// Analytics returned by [`evaluate_martin_bondarenko_simple_variance_svix_lower_bound`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MartinBondarenkoSimpleVarianceSvixAnalytics<T: Real> {
    /// Simple variance index squared $\text{SVIX}_{t,T}^2 = \frac{2e^{rT}}{T F_{t,T}^2}\int_0^\infty \Omega(K)\,dK$.
    pub simple_variance_svix_squared: T,
    /// Log-contract VIX squared $\text{VIX}_{t,T}^2 = \frac{2e^{rT}}{T}\int_0^\infty \frac{\Omega(K)}{K^2}\,dK$.
    pub log_contract_vix_squared: T,
    /// Higher-order crash-entropy wedge $\Delta_{\text{crash}} = \text{VIX}_{t,T}^2 - \text{SVIX}_{t,T}^2$.
    pub vix_minus_svix_crash_entropy_wedge: T,
    /// Martin (2017) log-utility ($\gamma=1$) equity risk premium lower bound $R_{f,T}\text{SVIX}_{t,T}^2$.
    pub martin_log_utility_ep_lower_bound: T,
    /// Annualized power-utility scenario premium when the investor holds the market.
    pub martin_generalized_equity_premium_bound: T,
}

/// Martin's lower bound assumes his negative correlation condition.
/// The annualized power-utility scenario uses `Rf (E[Y^(gamma+1)]/E[Y^gamma]−1)/T`
/// for the normalized market return Y. It agrees with the bound at gamma=1.
/// Use a linear log-strike diffusion smile with flat tails beyond `[0.25F,2.5F]`,
/// plus independent compensated fixed log jumps. The flat tails give finite
/// power moments. Interpreting them as expectations requires arbitrage-free
/// input quotes. A nonpositive power moment leaves the scenario undefined.
pub fn evaluate_martin_bondarenko_simple_variance_svix_lower_bound<T: Real>(
    spec: &MartinBondarenkoSimpleVarianceSvixSpec<T>,
) -> MartinBondarenkoSimpleVarianceSvixAnalytics<T> {
    use ql_math::ou_moments::{decay_moment2, decay_ratio};
    let t = spec.horizon_years_t;
    let gamma = spec.relative_risk_aversion_gamma;
    let lam = spec.crash_jump_intensity_lambda;
    let mu = spec.crash_log_jump_mean_mu_j;
    let zero = T::zero();
    let strip = VarianceStrip {
        atm: spec.atm_volatility_sigma,
        skew: spec.downside_skew_slope_psi,
        curvature: zero,
        t,
        flat_wings: true,
    };
    let valid_power = gamma.val() >= 0. && gamma.all_lanes_finite();
    let tilt = if valid_power { gamma } else { T::one() };
    let [log, simple, wedge, power] = if [spec.forward_price_f0, t, strip.atm, strip.skew, mu, lam]
        .iter()
        .all(Real::all_lanes_finite)
        && spec.forward_price_f0.val() > 0.
        && t.val() >= 0.
        && strip.atm.val() >= 0.
        && lam.val() >= 0.
    {
        strip.equity_rates(tilt)
    } else {
        [T::from_f64(f64::NAN); 4]
    };
    let jump = mu.exp_m1();
    let j2 = lam * jump * jump;
    let compound = |rate: T, j: T| rate + (rate * t + 1.) * j * decay_ratio(-j * t);
    let svix2 = compound(simple, j2);
    let gap = weighted_jump_gap(T::one(), mu, zero);
    let vix2 = log + lam * gap * 2.;
    // Keep the third-order gap between simple and log jump weights.
    let jump_wedge = if mu.val().abs() <= 0.5 {
        lam * (jump_cubic_remainder(mu) - gap * (jump + mu))
    } else {
        lam * (gap * 2. - jump * jump)
    };
    let crash_wedge =
        wedge + jump_wedge - j2 * (j2 * t) * decay_moment2(-j2 * t) - simple * (j2 * t).exp_m1();
    let gross = (spec.risk_free_rate_r * t).exp();
    let ep_log = gross * svix2;
    let ep_gen = if valid_power {
        gross * compound(power, lam * jump * (gamma * mu).exp_m1())
    } else {
        T::from_f64(f64::NAN)
    };
    MartinBondarenkoSimpleVarianceSvixAnalytics {
        simple_variance_svix_squared: svix2,
        log_contract_vix_squared: vix2,
        vix_minus_svix_crash_entropy_wedge: crash_wedge,
        martin_log_utility_ep_lower_bound: ep_log,
        martin_generalized_equity_premium_bound: ep_gen,
    }
}

// Scale a homogeneous amount before squaring it.
fn square_scale(level: f64) -> f64 {
    if level > 0. && !(1e-70..=1e70).contains(&level) {
        level
    } else {
        1.
    }
}

fn variance_root<T: Real>(v: T) -> T {
    if v.val() == 0. { T::zero() } else { v.sqrt() }
}

// A share or standardized moment is undefined without its denominator.
// Scenario reports use zero for that field when the exposure is absent.
fn exposure_ratio<T: Real>(part: T, total: T) -> T {
    if total.val() == 0. {
        T::zero()
    } else {
        ql_math::scaled_math::mul_ratio(part, T::one(), total)
    }
}

fn absolute_share<T: Real>(first: T, second: T) -> T {
    let (a, b) = (first.abs(), second.abs());
    if (a.val() + b.val()).is_infinite() {
        exposure_ratio(a * 0.5, a * 0.5 + b * 0.5)
    } else {
        exposure_ratio(a, a + b)
    }
}

fn standardized_third<T: Real>(third: T, variance: T) -> T {
    if variance.val() == 0. {
        return T::zero();
    }
    // Dividing in stages also covers variances whose 3/2 power
    // would round to zero or infinity.
    exposure_ratio(third, variance) / variance.sqrt()
}

/// Inputs for a short-tenor characteristic-function spot variance estimate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TodorovOptionImpliedSpotVolatilityJumpSpec<T: Real> {
    /// Short option time-to-maturity in years $\tau > 0$.
    pub short_tenor_years_tau: T,
    /// Normalized Fourier characteristic wavenumber $u > 0$.
    pub characteristic_wavenumber_u: T,
    /// Option-spanned log characteristic modulus $L_T(u) = -\ln|\hat{\mathcal{L}}_T(u/\sqrt{\tau})| > 0$.
    pub empirical_log_characteristic_modulus_l_u: T,
    /// Scenario wavenumber ratio k ≥ 1, with the continuous limit at one.
    pub high_frequency_wavenumber_ratio_k: T,
    /// Jump activity exponent β in (0, 2). The correction vanishes at β = 2.
    pub jump_activity_blumenthal_getoor_beta: T,
    /// Nonnegative amplitude of the modeled log-modulus correction.
    pub tail_jump_intensity_scale_c_j: T,
    /// Retained for compatibility. Deterministic drift changes phase only.
    pub risk_free_rate_r: T,
}

/// Analytics returned by [`evaluate_todorov_characteristic_option_spot_volatility`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TodorovOptionImpliedSpotVolatilityJumpAnalytics<T: Real> {
    /// Uncorrected single-wavenumber spot variance estimate $2 L_T(u) / u^2$.
    pub uncorrected_characteristic_variance: T,
    /// Small-time jump Lévy bias correction $J_{\text{bias}}(u)$.
    pub jump_levy_characteristic_bias: T,
    /// Spot variance after the modeled jump correction, floored at zero.
    pub jump_robust_spot_variance: T,
    /// Todorov jump-robust option-implied spot volatility $\hat{\sigma}_t^{\text{Tod}} = \sqrt{\hat{V}_t^{\text{Tod}}}$.
    pub jump_robust_spot_volatility: T,
}

/// Uses Todorov (2019), equation 2.8, for the raw variance. With a single
/// observed modulus, the bias is a scenario assumption. Its amplitude is
/// multiplied by τ^(1−β/2) u^β and the weight (k²−k^β)/(k²−1).
pub fn evaluate_todorov_characteristic_option_spot_volatility<T: Real>(
    spec: &TodorovOptionImpliedSpotVolatilityJumpSpec<T>,
) -> TodorovOptionImpliedSpotVolatilityJumpAnalytics<T> {
    use ql_math::ou_moments::decay_ratio;
    let tau = spec.short_tenor_years_tau;
    let u = spec.characteristic_wavenumber_u;
    let lu = spec
        .empirical_log_characteristic_modulus_l_u
        .max_val(T::zero());
    let ku = spec.high_frequency_wavenumber_ratio_k.max_val(T::one());
    let beta = spec
        .jump_activity_blumenthal_getoor_beta
        .max_val(T::zero())
        .min_val(T::from_f64(2.));
    let cj = spec.tail_jump_intensity_scale_c_j.max_val(T::zero());

    let variance = |x: T| (x / u / u) * 2.;
    let raw_var = variance(lu);
    let log_k = ku.ln();
    let power = T::from_f64(2.) - beta;
    let weight = power * 0.5 * decay_ratio(power * log_k) / decay_ratio(log_k * 2.);
    let j_bias = if tau.val() == 0. {
        T::zero()
    } else {
        cj * weight * (power * 0.5 * tau.ln() + beta * u.ln()).exp()
    };
    let v_spot = variance(lu - j_bias).max_val(T::zero());
    let sig_spot = variance_root(v_spot);

    TodorovOptionImpliedSpotVolatilityJumpAnalytics {
        uncorrected_characteristic_variance: raw_var,
        jump_levy_characteristic_bias: j_bias,
        jump_robust_spot_variance: v_spot,
        jump_robust_spot_volatility: sig_spot,
    }
}

/// Input specification for the Bollerslev & Todorov (2011, *Journal of Finance*
/// 66(6), "Tails, Fears, and Risk Premia") Rare-Jump Fear Index, Left- vs.
/// Right-Tail Option-Implied Jump Intensity & Variance Risk Premium Decomposition
/// engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BollerslevTodorovJumpTailFearPremiumSpec<T: Real> {
    /// Physical left-tail jump intensity scale $\phi_t^{-,\mathbb{P}} > 0$.
    pub physical_left_tail_scale_phi_minus_p: T,
    /// Risk-neutral left-tail scale. Either measure can have the larger intensity.
    pub risk_neutral_left_tail_scale_phi_minus_q: T,
    /// Physical right-tail jump intensity scale $\phi_t^{+,\mathbb{P}} > 0$.
    pub physical_right_tail_scale_phi_plus_p: T,
    /// Risk-neutral right-tail jump intensity scale $\phi_t^{+,\mathbb{Q}} > 0$.
    pub risk_neutral_right_tail_scale_phi_plus_q: T,
    /// Left-tail Pareto power-law decay exponent $\alpha_- > 2$.
    pub left_tail_decay_exponent_alpha_minus: T,
    /// Right-tail Pareto power-law decay exponent $\alpha_+ > 2$.
    pub right_tail_decay_exponent_alpha_plus: T,
    /// Tail jump log-return threshold $k_0 > 0$ (e.g. 5% move).
    pub tail_jump_cutoff_k0: T,
    /// Diffusive continuous variance risk premium $VRP_t^{\text{diff}}$.
    pub diffusive_variance_risk_premium_vrp_c: T,
}

/// Analytics returned by [`evaluate_bollerslev_todorov_jump_tail_fear_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BollerslevTodorovJumpTailFearPremiumAnalytics<T: Real> {
    /// Left-tail jump quadratic variation under Q minus that under P.
    pub left_tail_jump_variance_risk_premium: T,
    /// Right-tail jump variance risk premium $JVRP_t^+ = QV_t^{+,\mathbb{Q}} - QV_t^{+,\mathbb{P}}$.
    pub right_tail_jump_variance_risk_premium: T,
    /// Left premium less right premium, in signed variance units.
    pub bollerslev_todorov_fear_index: T,
    /// Sum of the diffusive, left and right premia.
    pub total_variance_risk_premium: T,
}

/// Pareto scenario for the Bollerslev–Todorov (2011) decomposition. Each
/// side has intensity density 2φ x^(−1−α) on x ≥ k0, with α > 2 and k0 > 0.
/// Integrate x² times this density separately under the two measures.
#[inline]
pub fn evaluate_bollerslev_todorov_jump_tail_fear_premium<T: Real>(
    spec: &BollerslevTodorovJumpTailFearPremiumSpec<T>,
) -> BollerslevTodorovJumpTailFearPremiumAnalytics<T> {
    let log_k = spec.tail_jump_cutoff_k0.ln();
    let premium = |q: T, p: T, alpha: T| {
        let exponent = alpha - 2.;
        let diff = q.max_val(T::zero()) - p.max_val(T::zero());
        diff * (-exponent * log_k).exp() / exponent * 2.
    };
    let jvrp_minus = premium(
        spec.risk_neutral_left_tail_scale_phi_minus_q,
        spec.physical_left_tail_scale_phi_minus_p,
        spec.left_tail_decay_exponent_alpha_minus,
    );
    let jvrp_plus = premium(
        spec.risk_neutral_right_tail_scale_phi_plus_q,
        spec.physical_right_tail_scale_phi_plus_p,
        spec.right_tail_decay_exponent_alpha_plus,
    );
    let fear_idx = jvrp_minus - jvrp_plus;
    let total_vrp = spec.diffusive_variance_risk_premium_vrp_c + (jvrp_minus + jvrp_plus);

    BollerslevTodorovJumpTailFearPremiumAnalytics {
        left_tail_jump_variance_risk_premium: jvrp_minus,
        right_tail_jump_variance_risk_premium: jvrp_plus,
        bollerslev_todorov_fear_index: fear_idx,
        total_variance_risk_premium: total_vrp,
    }
}

/// Input specification for the Christoffersen, Heston & Jacobs (2013, *Review
/// of Financial Studies* 26(8), 1962–2004, "Capturing Option Anomalies with a
/// Variance-Dependent Pricing Kernel") U-Shaped Option Pricing Kernel and
/// Variance Risk Premium Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChristoffersenHestonJacobsVarianceKernelSpec<T: Real> {
    /// Equity return risk aversion parameter $\gamma > 0$.
    pub equity_risk_aversion_gamma: T,
    /// Signed variance preference $\xi_{\text{var}}$.
    pub variance_preference_xi: T,
    /// Spot variance $V_0 > 0$.
    pub spot_variance_v0: T,
    /// Volatility of variance $\sigma_v > 0$.
    pub variance_of_variance_sigma_v: T,
    /// Return-variance leverage correlation $\rho \in (-1, 0)$.
    pub return_variance_correlation_rho: T,
    /// Physical variance mean-reversion speed $\kappa^{\mathbb{P}} > 0$.
    pub physical_mean_reversion_kappa_p: T,
    /// Standardized log return innovation $z_R$.
    pub standardized_log_return_z: T,
}

/// Analytics returned by [`evaluate_christoffersen_heston_jacobs_variance_dependent_kernel`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChristoffersenHestonJacobsVarianceKernelAnalytics<T: Real> {
    /// Risk-neutral variance mean-reversion speed $\kappa^{\mathbb{Q}} = \kappa^{\mathbb{P}} - \xi_{\text{var}}\sigma_v^2$.
    pub risk_neutral_mean_reversion_kappa_q: T,
    /// Instantaneous variance risk premium wedge $(\kappa^{\mathbb{P}} - \kappa^{\mathbb{Q}})V_0$.
    pub variance_risk_premium_wedge: T,
    /// Quadratic U-shaped projected log pricing kernel $\ln M(z_R)$.
    pub projected_log_pricing_kernel: T,
    /// Projected state-price density ratio $M(z_R) = \exp(\ln M(z_R))$ with physical drift scaling.
    pub state_price_density_kernel_ratio: T,
}

/// Quadratic log-kernel scenario motivated by Christoffersen, Heston &
/// Jacobs (2013). Uses a centered quadratic return term and a fixed
/// drift adjustment of −0.05 κᴾ V₀. The variance loading can be zero.
#[inline]
pub fn evaluate_christoffersen_heston_jacobs_variance_dependent_kernel<T: Real>(
    spec: &ChristoffersenHestonJacobsVarianceKernelSpec<T>,
) -> ChristoffersenHestonJacobsVarianceKernelAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);

    let gamma = spec.equity_risk_aversion_gamma;
    let xi = spec.variance_preference_xi;
    let v0 = spec.spot_variance_v0.max_val(T::zero());
    let sig_v = spec.variance_of_variance_sigma_v.max_val(T::zero());
    let rho = spec
        .return_variance_correlation_rho
        .max_val(-one)
        .min_val(one);
    let kappa_p = spec.physical_mean_reversion_kappa_p.max_val(T::zero());
    let z = spec.standardized_log_return_z;

    let kappa_q = kappa_p - xi * sig_v * sig_v;
    let vrp = xi * sig_v * sig_v * v0;
    let sqrt_v0 = variance_root(v0);

    let log_m = -gamma * sqrt_v0 * z
        + xi * sig_v * sqrt_v0 * (rho * z + half * (one - rho * rho) * (z * z - one))
        - T::from_f64(0.05) * kappa_p * v0;
    let m_ratio = log_m.exp();

    ChristoffersenHestonJacobsVarianceKernelAnalytics {
        risk_neutral_mean_reversion_kappa_q: kappa_q,
        variance_risk_premium_wedge: vrp,
        projected_log_pricing_kernel: log_m,
        state_price_density_kernel_ratio: m_ratio,
    }
}

/// Input specification for the Drechsler & Yaron (2011, *Review of Financial
/// Studies* 24(1), 1–45, "What's Vol Got to Do with It") Macroeconomic
/// Uncertainty Jump-Intensity Tilting and Variance Risk Premium Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DrechslerYaronUncertaintyJumpVrpSpec<T: Real> {
    /// Spot macroeconomic variance state $\sigma_t^2 > 0$.
    pub spot_macro_variance_sigma2: T,
    /// Physical jump arrival intensity slope on variance $l_1 > 0$ ($\lambda_{J,t}^{\mathbb{P}} = l_1\sigma_t^2$).
    pub jump_intensity_variance_slope_l1: T,
    /// Effective jump risk-aversion loading. Zero leaves the jump law unchanged.
    pub effective_jump_risk_aversion_gamma: T,
    /// Mean upward jump size in variance $\mu_{J,\sigma} > 0$.
    pub mean_variance_jump_size_mu_j: T,
    /// Standard deviation of growth jump shocks $\sigma_{J,x} > 0$.
    pub growth_jump_volatility_sigma_jx: T,
    /// Market return variance leverage loading $\beta_{\text{mkt}} > 1$.
    pub market_variance_leverage_beta: T,
}

/// Analytics returned by [`evaluate_drechsler_yaron_uncertainty_jump_variance_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DrechslerYaronUncertaintyJumpVrpAnalytics<T: Real> {
    /// Physical jump arrival intensity $\lambda_{J,t}^{\mathbb{P}} = l_1\sigma_t^2$.
    pub physical_jump_intensity: T,
    /// Risk-neutral exponentially tilted jump arrival intensity $\lambda_{J,t}^{\mathbb{Q}}$.
    pub risk_neutral_tilted_jump_intensity: T,
    /// Risk-neutral mean variance jump size $\mu_{J,\sigma}^{\mathbb{Q}}$.
    pub risk_neutral_mean_variance_jump: T,
    /// Total Drechsler–Yaron Variance Risk Premium $\text{VRP}_t^{\text{DY}} = \mathbb{E}_t^{\mathbb{Q}}[RV_{t+1}] - \mathbb{E}_t^{\mathbb{P}}[RV_{t+1}]$.
    pub drechsler_yaron_variance_risk_premium: T,
}

/// Drechsler–Yaron jump scenario. The exponential intensity tilt and the
/// linear change in mean size are supplied-model approximations.
#[inline]
pub fn evaluate_drechsler_yaron_uncertainty_jump_variance_premium<T: Real>(
    spec: &DrechslerYaronUncertaintyJumpVrpSpec<T>,
) -> DrechslerYaronUncertaintyJumpVrpAnalytics<T> {
    let gamma = spec.effective_jump_risk_aversion_gamma;
    let mu_j = spec.mean_variance_jump_size_mu_j.max_val(T::zero());
    let sig_jx = spec.growth_jump_volatility_sigma_jx.max_val(T::zero());
    let beta_m = spec.market_variance_leverage_beta;
    let lam_p = spec.jump_intensity_variance_slope_l1.max_val(T::zero())
        * spec.spot_macro_variance_sigma2.max_val(T::zero());
    let shift = gamma * sig_jx;
    let excess = (gamma * mu_j + shift * shift * 0.5).exp_m1();
    let lam_q = lam_p * (T::one() + excess);
    let mu_j_q = mu_j * (T::one() + shift);
    let vrp = beta_m * beta_m * lam_p * mu_j * (shift + excess * (T::one() + shift));

    DrechslerYaronUncertaintyJumpVrpAnalytics {
        physical_jump_intensity: lam_p,
        risk_neutral_tilted_jump_intensity: lam_q,
        risk_neutral_mean_variance_jump: mu_j_q,
        drechsler_yaron_variance_risk_premium: vrp,
    }
}

/// Input specification for the Bates (2000, *Journal of Econometrics* 94(1–2),
/// 181–238, "Post-'87 Crash Fears in the S&P 500 Futures Option Market")
/// Two-Factor Stochastic Volatility with State-Dependent Crash-Jump Intensity
/// Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BatesTwoFactorCrashFearSkewSpec<T: Real> {
    /// Fast-decaying instantaneous variance factor $V_{1,t} > 0$.
    pub fast_variance_factor_v1: T,
    /// Persistent instantaneous variance factor $V_{2,t} > 0$.
    pub persistent_variance_factor_v2: T,
    /// Signed product of the leverage correlation and vol of vol.
    pub diffusive_leverage_skew_slope_psi: T,
    /// State-dependent jump arrival sensitivity to variance $\lambda_{v1}, \lambda_{v2} > 0$.
    pub crash_jump_intensity_slope_lambda_v: T,
    /// Risk-neutral mean log-jump size $\mu_J < 0$.
    pub crash_jump_mean_mu_j: T,
    /// Risk-neutral log-jump standard deviation $\delta_J > 0$.
    pub crash_jump_std_delta_j: T,
}

/// Analytics returned by [`evaluate_bates_two_factor_crash_fear_skew_varswap`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BatesTwoFactorCrashFearSkewAnalytics<T: Real> {
    /// Total annualized two-factor SVJ variance swap strike $K_{\text{var}}^{\text{Bates2F}}$.
    pub total_annualized_varswap_strike_variance: T,
    /// Diffusive leverage-effect third cumulant contribution $\kappa_{3,\text{diff}}$.
    pub diffusive_leverage_skewness_contribution: T,
    /// State-dependent crash-jump third cumulant contribution $\kappa_{3,\text{jump}}$.
    pub crash_jump_fear_skewness_contribution: T,
    /// Total standardized risk-neutral return skewness, or zero at zero variance.
    pub total_risk_neutral_return_skewness: T,
}

/// Bates-style two-factor scenario. The persistent factor has weight
/// 1.35 in jump intensity and 0.80 in the leverage contribution to skew.
#[inline]
pub fn evaluate_bates_two_factor_crash_fear_skew_varswap<T: Real>(
    spec: &BatesTwoFactorCrashFearSkewSpec<T>,
) -> BatesTwoFactorCrashFearSkewAnalytics<T> {
    let three = T::from_f64(3.0);
    let v1 = spec.fast_variance_factor_v1;
    let v2 = spec.persistent_variance_factor_v2;
    let psi_lev = spec.diffusive_leverage_skew_slope_psi;
    let lam_v = spec.crash_jump_intensity_slope_lambda_v;
    let mu_j = spec.crash_jump_mean_mu_j;
    let del_j = spec.crash_jump_std_delta_j;
    let v_diff = v1 + v2;
    let lam_t = lam_v * (v1 + T::from_f64(1.35) * v2);
    let j_var = mu_j * mu_j + del_j * del_j;
    let v_tot = v_diff + lam_t * j_var;

    let k3_diff = three * psi_lev * (v1 + T::from_f64(0.80) * v2);
    let k3_jump = lam_t * mu_j * (mu_j * mu_j + three * del_j * del_j);
    let tot_skew = standardized_third(k3_diff + k3_jump, v_tot);

    BatesTwoFactorCrashFearSkewAnalytics {
        total_annualized_varswap_strike_variance: v_tot,
        diffusive_leverage_skewness_contribution: k3_diff,
        crash_jump_fear_skewness_contribution: k3_jump,
        total_risk_neutral_return_skewness: tot_skew,
    }
}

/// Specification for the Neuberger (2012, *Review of Financial Studies*
/// 25(11), 3423–3455) horizon-invariant realized third-moment skewness swap.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NeubergerRealizedSkewnessSwapSpec<T: Real> {
    /// High-frequency cubed log-return sum $\sum_t (\Delta p_t)^3$ (e.g., `-0.0012`).
    pub realized_return_cubed_sum: T,
    /// Forward entropy-variance and return cross-term $\sum_t \Delta v_t^E \Delta p_t$ (e.g., `-0.0028`).
    pub variance_return_cov_sum: T,
    /// Option-implied entropy third moment $M_3^{\mathbb{Q}}$ (e.g., `-0.0145`).
    pub implied_third_moment: T,
    /// Realized variance $RV_T$ over the horizon (e.g., `0.036`).
    pub realized_variance: T,
    /// Implied variance $IV_T$ at inception (e.g., `0.044`).
    pub implied_variance: T,
}

/// Analytics returned by [`evaluate_neuberger_realized_skewness_third_moment_swap`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NeubergerRealizedSkewnessSwapAnalytics<T: Real> {
    /// Third moment from the supplied aggregate increments $M_3^{\text{realized}}$.
    pub realized_third_moment: T,
    /// Dimensionless realized skewness $M_3^{\text{realized}} / RV_T^{3/2}$.
    pub realized_skewness: T,
    /// Dimensionless option-implied skewness $M_3^{\mathbb{Q}} / IV_T^{3/2}$.
    pub implied_skewness: T,
    /// Skewness risk premium $\text{Skew}^{\text{realized}} - \text{Skew}^{\mathbb{Q}}$.
    pub skewness_risk_premium: T,
}

/// Neuberger (2012) increment decomposition. Cubed log returns give the
/// small-return approximation to the exact entropy payoff. Both moments
/// and variances must cover the same horizon. Skew at zero variance is
/// undefined and reported as zero.
#[inline]
pub fn evaluate_neuberger_realized_skewness_third_moment_swap<T: Real>(
    spec: &NeubergerRealizedSkewnessSwapSpec<T>,
) -> NeubergerRealizedSkewnessSwapAnalytics<T> {
    let r3 = spec.realized_return_cubed_sum;
    let cov_vp = spec.variance_return_cov_sum;
    let m3_q = spec.implied_third_moment;
    let m3_real = cov_vp.mul_add(T::from_f64(3.), r3);
    let skew_real = standardized_third(m3_real, spec.realized_variance);
    let skew_imp = standardized_third(m3_q, spec.implied_variance);
    let srp = skew_real - skew_imp;

    NeubergerRealizedSkewnessSwapAnalytics {
        realized_third_moment: m3_real,
        realized_skewness: skew_real,
        implied_skewness: skew_imp,
        skewness_risk_premium: srp,
    }
}
/// Specification for the Aït-Sahalia, Karaman & Mancini (2020, *Journal of
/// Econometrics* 219(1), 204–226) two-factor stochastic volatility and jump
/// variance-swap term structure and horizon-dependent variance risk premium
/// decomposition.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AitSahaliaKaramanManciniVarSwapTermSpec<T: Real> {
    /// Short-horizon diffusive variance factor $v_{1,t}$ (e.g., `0.036`).
    pub fast_variance_factor: T,
    /// Long-horizon persistent variance factor $v_{2,t}$ (e.g., `0.044`).
    pub slow_variance_factor: T,
    /// Risk-neutral jump variance intensity $\lambda^{\mathbb{Q}} \mu_J^2$ (e.g., `0.014`).
    pub risk_neutral_jump_variance: T,
    /// Fast factor risk-neutral mean-reversion speed $\kappa_1^{\mathbb{Q}}$ (e.g., `4.8`).
    pub fast_mean_reversion_q: T,
    /// Slow factor risk-neutral mean-reversion speed $\kappa_2^{\mathbb{Q}}$ (e.g., `0.55`).
    pub slow_mean_reversion_q: T,
    /// Variance swap maturity $\tau$ in years (e.g., `0.50`).
    pub maturity_years: T,
}

/// Analytics returned by [`evaluate_ait_sahalia_karaman_mancini_varswap_term_structure`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AitSahaliaKaramanManciniVarSwapTermAnalytics<T: Real> {
    /// Model variance swap strike $VS_t(\tau)$ at horizon $\tau$.
    pub variance_swap_strike: T,
    /// Physical expected integrated variance $\mathbb{E}_t^{\mathbb{P}}[RV_{t,\tau}]/\tau$.
    pub physical_expected_variance: T,
    /// Horizon-dependent variance risk premium $VRP_t(\tau) = VS_t(\tau) - \mathbb{E}_t^{\mathbb{P}}[RV_{t,\tau}]/\tau$.
    pub term_variance_risk_premium: T,
    /// Jump wedge divided by the absolute total premium, or zero if absent.
    pub jump_vrp_share: T,
}

/// Two-factor scenario with equal shares of the 4.8% risk-neutral and
/// 3.2% physical long-run variances. Physical speeds are 1.35 and 1.45
/// times the quoted speeds. Physical jump variance is 38% of the quote.
#[inline(always)]
pub fn evaluate_ait_sahalia_karaman_mancini_varswap_term_structure<T: Real>(
    spec: &AitSahaliaKaramanManciniVarSwapTermSpec<T>,
) -> AitSahaliaKaramanManciniVarSwapTermAnalytics<T> {
    use ql_math::ou_moments::{mean_reverting_average, mean_reverting_weights};
    let tau = spec.maturity_years.max_val(T::zero());
    let factor = |initial: T, speed: T, multiplier: f64| {
        let v = initial.max_val(T::zero());
        let x = speed.max_val(T::zero()) * tau;
        let y = x * multiplier;
        let (q, p) = (T::from_f64(0.024), T::from_f64(0.016));
        let risk_neutral = mean_reverting_average(v, q, x);
        let physical = mean_reverting_average(v, p, y);
        // Subtract the drifts directly before the two levels round together.
        let premium = if x.val() < 0.5 {
            (q - v) * mean_reverting_weights(x).1 - (p - v) * mean_reverting_weights(y).1
        } else {
            risk_neutral - physical
        };
        (risk_neutral, physical, premium)
    };
    let fast = factor(spec.fast_variance_factor, spec.fast_mean_reversion_q, 1.35);
    let slow = factor(spec.slow_variance_factor, spec.slow_mean_reversion_q, 1.45);
    let jump = spec.risk_neutral_jump_variance.max_val(T::zero());
    let vs_strike = fast.0 + slow.0 + jump;
    let phys_var = fast.1 + slow.1 + jump * 0.38;
    let vrp = fast.2 + slow.2 + jump * 0.62;
    let jump_share = exposure_ratio(jump * 0.62, vrp.abs());

    AitSahaliaKaramanManciniVarSwapTermAnalytics {
        variance_swap_strike: vs_strike,
        physical_expected_variance: phys_var,
        term_variance_risk_premium: vrp,
        jump_vrp_share: jump_share,
    }
}
/// Specification for the Dew-Becker, Giglio, Le & Rodriguez (2017, *Journal
/// of Financial Economics* 123(2), 225–250) forward variance swap term
/// structure model ("The Price of Variance Risk"), separating the large
/// negative risk price on **realized variance shocks** from the near-zero
/// risk price on **forward expected future variance news**.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DewBeckerGiglioForwardVarianceSpec<T: Real> {
    /// Current spot instantaneous variance $v_t$ (e.g., `0.036`).
    pub spot_variance: T,
    /// Long-run variance mean $\bar{v}$ (e.g., `0.040`).
    pub long_run_variance: T,
    /// Market price of realized cash-flow variance shocks $\lambda_{\text{RV}} > 0$ (e.g., `1.45`).
    pub realized_variance_shock_price: T,
    /// Market price of forward variance news $\lambda_{\text{FV}}$ (empirically small, e.g., `0.08`).
    pub forward_variance_news_price: T,
    /// Forward start maturity $n$ in months (e.g., `3.0`).
    pub forward_horizon_months: T,
}

/// Analytics returned by [`evaluate_dew_becker_giglio_le_rodriguez_forward_variance_claim`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DewBeckerGiglioForwardVarianceAnalytics<T: Real> {
    /// One-month spot variance swap annualized Sharpe ratio (strongly negative for long position).
    pub spot_realized_variance_sharpe: T,
    /// Forward variance claim $F_{t}^{(n)}$ at horizon $n$ months.
    pub forward_variance_swap_strike: T,
    /// Annualized Sharpe ratio of the $n$-month forward variance claim.
    pub forward_variance_claim_sharpe: T,
    /// Share of total variance swap risk premium concentrated in the front month.
    pub front_month_premium_concentration: T,
}

/// Dew-Becker et al. (2017) scenario. Risk prices are signed. The monthly
/// exponential response speeds and the variance scale 0.004 are fixed
/// scenario inputs. The concentration is zero if both Sharpe ratios vanish.
#[inline]
pub fn evaluate_dew_becker_giglio_le_rodriguez_forward_variance_claim<T: Real>(
    spec: &DewBeckerGiglioForwardVarianceSpec<T>,
) -> DewBeckerGiglioForwardVarianceAnalytics<T> {
    let v_t = spec.spot_variance.max_val(T::zero());
    let v_bar = spec.long_run_variance.max_val(T::zero());
    let lam_rv = spec.realized_variance_shock_price;
    let lam_fv = spec.forward_variance_news_price;
    let n_mo = spec.forward_horizon_months.max_val(T::zero());
    let x = n_mo * -0.38;
    let decay = x.exp();
    let drift = -x.exp_m1();
    let fwd_strike =
        decay * v_t + drift * v_bar + (lam_rv * (n_mo * -1.2).exp() + lam_fv * drift) * 0.004;
    let loading = if v_t.val() == 0. || v_bar.val() == 0. {
        T::zero()
    } else {
        v_t.sqrt() / v_bar.sqrt()
    };
    let spot_sharpe = -(lam_rv * loading + lam_fv * 0.25);
    let fwd_sharpe = -(lam_rv * (n_mo * -1.1).exp() + lam_fv * decay);
    let front_conc = absolute_share(spot_sharpe, fwd_sharpe);

    DewBeckerGiglioForwardVarianceAnalytics {
        spot_realized_variance_sharpe: spot_sharpe,
        forward_variance_swap_strike: fwd_strike,
        forward_variance_claim_sharpe: fwd_sharpe,
        front_month_premium_concentration: front_conc,
    }
}
/// Configuration for Todorov (2010) jump-driven variance risk premium dynamics.
///
/// Reference: Todorov, V. (2010), "Variance Risk-Premium Dynamics: The Role of Jumps",
/// *Review of Financial Studies* 23(1), 345–383.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TodorovJumpDrivenVarianceRiskPremiumConfig<T: Real> {
    /// Instantaneous continuous diffusive variance `V_t^c`.
    pub continuous_spot_variance: T,
    /// Instantaneous jump-intensity state `lambda_t^J`.
    pub jump_intensity_state: T,
    /// Mean squared jump size under physical measure `E^P[J^2]`.
    pub physical_mean_squared_jump: T,
    /// Pricing-kernel jump fear tilt parameter `gamma_J > 0` (`E^Q[lambda J^2] = e^{gamma_J} E^P[lambda J^2]`).
    pub jump_fear_pricing_tilt: T,
    /// Mean reversion speed of jump intensity `kappa_J`.
    pub jump_intensity_mean_reversion: T,
    /// Continuous diffusive variance risk premium wedge `theta_c`.
    pub continuous_vrp_wedge: T,
}

/// Horizon point for [`TodorovJumpDrivenVarianceRiskPremiumReport`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TodorovJumpVarianceHorizonPoint<T: Real> {
    /// Horizon `tau` in years.
    pub horizon_years: T,
    /// Expected integrated total variance under Q (`E_t^Q[IV_{t,t+tau}] / tau`).
    pub risk_neutral_annualized_variance: T,
    /// Expected integrated total variance under P (`E_t^P[IV_{t,t+tau}] / tau`).
    pub physical_annualized_variance: T,
    /// Annualized variance risk premium (`VRP(tau) = E^Q - E^P`).
    pub annualized_vrp: T,
}

/// Output report for [`evaluate_todorov_jump_driven_variance_risk_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TodorovJumpDrivenVarianceRiskPremiumReport<T: Real> {
    /// Instantaneous jump component of the variance risk premium (`VRP_t^J`).
    pub jump_component_vrp: T,
    /// Instantaneous continuous diffusive component of the variance risk premium (`VRP_t^c`).
    pub continuous_component_vrp: T,
    /// Share of total 1-month variance risk premium driven by jumps (`VRP^J / VRP_total`).
    pub jump_vrp_share: T,
    /// Post-jump spike sensitivity of 1-month VRP (`d VRP / d lambda_t^J`).
    pub jump_intensity_vrp_loading: T,
    /// 4-horizon term structure of annualized VRP (`tau in {1/12, 3/12, 6/12, 1.0}`).
    pub horizon_profile: [TodorovJumpVarianceHorizonPoint<T>; 4],
}

/// Todorov-style scenario with exponentially decaying jump intensity
/// and constant continuous variance. Zero total premium gives a zero share.
#[inline]
pub fn evaluate_todorov_jump_driven_variance_risk_premium<T: Real>(
    cfg: &TodorovJumpDrivenVarianceRiskPremiumConfig<T>,
) -> TodorovJumpDrivenVarianceRiskPremiumReport<T> {
    let v_c = cfg.continuous_spot_variance;
    let lam = cfg.jump_intensity_state;
    let ej2_p = cfg.physical_mean_squared_jump;
    let kappa_j = cfg.jump_intensity_mean_reversion;
    let loading = ej2_p * cfg.jump_fear_pricing_tilt.exp_m1();
    let jump_var_p = lam * ej2_p;
    let jump_component_vrp = lam * loading;
    let continuous_component_vrp = v_c * cfg.continuous_vrp_wedge;
    let horizons = [1. / 12., 0.25, 0.5, 1.].map(|h| {
        let t = T::from_f64(h);
        (t, ql_math::ou_moments::decay_ratio(kappa_j * t))
    });
    let horizon_profile = horizons.map(|(tau, decay)| {
        let physical_annualized_variance = v_c + jump_var_p * decay;
        let annualized_vrp = continuous_component_vrp + jump_component_vrp * decay;
        TodorovJumpVarianceHorizonPoint {
            horizon_years: tau,
            risk_neutral_annualized_variance: physical_annualized_variance + annualized_vrp,
            physical_annualized_variance,
            annualized_vrp,
        }
    });
    let jump_intensity_vrp_loading = loading * horizons[0].1;
    let jump_vrp_share = exposure_ratio(
        lam * jump_intensity_vrp_loading,
        horizon_profile[0].annualized_vrp,
    );
    TodorovJumpDrivenVarianceRiskPremiumReport {
        jump_component_vrp,
        continuous_component_vrp,
        jump_vrp_share,
        jump_intensity_vrp_loading,
        horizon_profile,
    }
}

/// Configuration for Feunou, Jahan-Parvar & Okou (2018) downside vs. upside
/// variance risk premium decomposition.
///
/// Reference: Feunou, B., Jahan-Parvar, M. R., & Okou, C. (2018),
/// "Downside Variance Risk Premium", *Journal of Financial Econometrics* 16(3), 341–383.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FeunouJahanParvarOkouDownsideVrpConfig<T: Real> {
    /// Risk-neutral out-of-the-money put corridor downside implied variance $IV_t^-$.
    pub risk_neutral_downside_variance: T,
    /// Risk-neutral out-of-the-money call corridor upside implied variance $IV_t^+$.
    pub risk_neutral_upside_variance: T,
    /// Physical expected downside realized semivariance $\mathbb{E}_t^{\mathbb{P}}[RV_{t+1}^-]$.
    pub physical_expected_downside_semivariance: T,
    /// Physical expected upside realized semivariance $\mathbb{E}_t^{\mathbb{P}}[RV_{t+1}^+]$.
    pub physical_expected_upside_semivariance: T,
    /// Downside-variance equity return predictability loading $\beta_{VRP^-}$.
    pub downside_vrp_return_loading: T,
}

impl Default for FeunouJahanParvarOkouDownsideVrpConfig<f64> {
    fn default() -> Self {
        Self {
            risk_neutral_downside_variance: 0.0265,
            risk_neutral_upside_variance: 0.0115,
            physical_expected_downside_semivariance: 0.0135,
            physical_expected_upside_semivariance: 0.0120,
            downside_vrp_return_loading: 2.85,
        }
    }
}

/// Output report for [`evaluate_feunou_jahan_parvar_okou_downside_variance_risk_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FeunouJahanParvarOkouDownsideVrpReport<T: Real> {
    /// Downside variance risk premium $VRP_t^- = IV_t^- - \mathbb{E}_t^{\mathbb{P}}[RV_{t+1}^-]$.
    pub downside_variance_risk_premium: T,
    /// Upside variance risk premium $VRP_t^+ = IV_t^+ - \mathbb{E}_t^{\mathbb{P}}[RV_{t+1}^+]$.
    pub upside_variance_risk_premium: T,
    /// Total variance risk premium $VRP_t = VRP_t^- + VRP_t^+$.
    pub total_variance_risk_premium: T,
    /// Signed variance risk premium asymmetry $VRP_t^- - VRP_t^+$.
    pub signed_vrp_asymmetry: T,
    /// Downside share of absolute premia, or zero if both legs have no premium.
    pub downside_premium_share: T,
    /// Predicted annualized excess equity return across 4 horizons `[1M, 3M, 6M, 12M]`.
    pub horizon_expected_excess_returns: [T; 4],
}

/// Evaluates the Feunou, Jahan-Parvar & Okou (2018) decomposition of the total
/// variance risk premium into downside ($VRP^-$) and upside ($VRP^+$) semivariance
/// risk premia.
#[inline]
pub fn evaluate_feunou_jahan_parvar_okou_downside_variance_risk_premium<T: Real>(
    cfg: &FeunouJahanParvarOkouDownsideVrpConfig<T>,
) -> FeunouJahanParvarOkouDownsideVrpReport<T> {
    let iv_dn = cfg.risk_neutral_downside_variance;
    let iv_up = cfg.risk_neutral_upside_variance;
    let rv_dn = cfg.physical_expected_downside_semivariance;
    let rv_up = cfg.physical_expected_upside_semivariance;
    let beta_dn = cfg.downside_vrp_return_loading;

    let vrp_dn = iv_dn - rv_dn;
    let vrp_up = iv_up - rv_up;
    let vrp_tot = vrp_dn + vrp_up;
    let asym = vrp_dn - vrp_up;

    let dn_share = absolute_share(vrp_dn, vrp_up);
    let horizons = [1.0_f64 / 12.0, 0.25, 0.50, 1.00];
    let rets = std::array::from_fn(|idx| {
        let h = horizons[idx];
        let tau = T::from_f64(h);
        let decay = (-T::from_f64(1.6) * tau).exp();
        T::from_f64(0.045) + beta_dn * vrp_dn * (T::from_f64(0.55) + T::from_f64(0.45) * decay)
            - T::from_f64(0.65) * vrp_up
    });

    FeunouJahanParvarOkouDownsideVrpReport {
        downside_variance_risk_premium: vrp_dn,
        upside_variance_risk_premium: vrp_up,
        total_variance_risk_premium: vrp_tot,
        signed_vrp_asymmetry: asym,
        downside_premium_share: dn_share,
        horizon_expected_excess_returns: rets,
    }
}

/// Configuration for the Bekaert & Hoerova (2014) squared-VIX decomposition into conditional variance and VRP.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BekaertHoerovaVixDecompositionConfig<T: Real> {
    /// Squared VIX level $VIX_t^2$ (annualized variance units, e.g. $0.20^2 = 0.04$).
    pub vix_squared: T,
    /// Continuous HAR realized variance component $RV_t^{(c)}$.
    pub continuous_realized_variance: T,
    /// High-frequency jump variation component $J_t$.
    pub jump_variation_component: T,
    /// Negative-return asymmetric leverage semivariance $RV_t^{(-)}$.
    pub downside_leverage_semivariance: T,
    /// Risk-aversion predictive loading $b_{VRP}$ on the variance risk premium.
    pub vrp_return_loading: T,
}

/// Report for the Bekaert & Hoerova (2014) squared-VIX decomposition into conditional variance and VRP.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BekaertHoerovaVixDecompositionReport<T: Real> {
    /// CORS-HAR-J physical conditional variance forecast $\widehat{CV}_t = \mathbb{E}_t^{\mathbb{P}}[RV_{t+1}]$.
    pub conditional_physical_variance: T,
    /// Pure variance risk premium $VRP_t = VIX_t^2 - \widehat{CV}_t$.
    pub variance_risk_premium: T,
    /// 1-quarter ahead annualized expected equity excess return (in bps).
    pub expected_equity_excess_return_bps: T,
    /// Macroeconomic industrial-production contraction impulse (negative under elevated $\widehat{CV}_t$).
    pub macro_activity_contraction_impulse: T,
    /// Expected equity excess return profile across `[1M, 3M, 6M, 12M]` horizons (in bps).
    pub horizon_expected_return_profile_bps: [T; 4],
}

/// Evaluates the Bekaert & Hoerova (2014) squared-VIX decomposition into conditional variance and VRP.
///
/// Reference: Bekaert, G. & Hoerova, M. (2014), *"The VIX, the Variance Premium and Stock Market
/// Volatility"*, *Journal of Econometrics* 183(2), 181–192.
#[inline]
pub fn evaluate_bekaert_hoerova_vix_variance_premium_decomposition<T: Real>(
    cfg: &BekaertHoerovaVixDecompositionConfig<T>,
) -> BekaertHoerovaVixDecompositionReport<T> {
    let vix2 = cfg.vix_squared.max_val(T::zero());
    let rv_c = cfg.continuous_realized_variance.max_val(T::zero());
    let j_var = cfg.jump_variation_component.max_val(T::zero());
    let rv_neg = cfg.downside_leverage_semivariance.max_val(T::zero());
    let b_vrp = cfg.vrp_return_loading;

    // Fixed annualized forecast coefficients for this scenario.
    let conditional_physical_variance = T::from_f64(0.0018)
        + T::from_f64(0.42) * rv_c
        + T::from_f64(0.24) * j_var
        + T::from_f64(0.28) * rv_neg
        + T::from_f64(0.14) * vix2;
    let variance_risk_premium = vix2 - conditional_physical_variance;

    let vrp_term = b_vrp * variance_risk_premium;
    let cv_term = T::from_f64(0.35) * conditional_physical_variance;
    let macro_activity_contraction_impulse = -(T::from_f64(1.45) * conditional_physical_variance
        + T::from_f64(0.18) * variance_risk_premium);

    let horizon_expected_return_profile_bps = [1., 3., 6., 12.].map(|months: f64| {
        let h = months - 1.;
        (T::from_f64(0.035) + vrp_term * (-0.14 * h).exp() + cv_term * (-0.05 * h).exp()) * 1e4
    });
    let expected_equity_excess_return_bps = horizon_expected_return_profile_bps[1];

    BekaertHoerovaVixDecompositionReport {
        conditional_physical_variance,
        variance_risk_premium,
        expected_equity_excess_return_bps,
        macro_activity_contraction_impulse,
        horizon_expected_return_profile_bps,
    }
}

/// Configuration for the Gatheral–Jaisson–Rosenbaum (2018) rough fractional
/// volatility variogram scaling and power-law ATM skew model.
///
/// Reference: Gatheral, J., Jaisson, T. & Rosenbaum, M. (2018), *"Volatility is Rough"*,
/// *Quantitative Finance* 18(6), 933–949.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatheralJaissonRosenbaumRoughVolConfig<T> {
    /// Roughness Hurst exponent $H \in (0, 0.5)$ (empirically $\approx 0.10\text{--}0.14$).
    pub hurst_exponent: T,
    /// Fractional Brownian motion log-volatility scale $\nu > 0$.
    pub vol_of_vol_nu: T,
    /// Instantaneous spot volatility level $\sigma_0 > 0$.
    pub spot_instantaneous_vol: T,
    /// Spot-volatility correlation $\rho \in (-1, 1)$.
    pub spot_vol_correlation_rho: T,
    /// Option / variance swap time to maturity $\tau > 0$ (years).
    pub time_to_maturity: T,
}

/// Output report for the Gatheral–Jaisson–Rosenbaum (2018) rough volatility engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatheralJaissonRosenbaumRoughVolReport<T> {
    /// Second-order log-volatility variogram scaling exponent $2H + \text{finite-lag correction}$.
    pub variogram_scaling_exponent: T,
    /// Signed power-law ATM implied volatility skew $\psi(\tau) \propto \rho \nu \tau^{H - 1/2}$.
    pub short_dated_atm_skew_explosion: T,
    /// Rough lognormal forward variance level $\xi_0(\tau) = \sigma_0^2 \exp(\frac{1}{2}\nu^2 \tau^{2H})$.
    pub rough_forward_variance_level: T,
    /// Short-maturity implied variance term-structure curvature.
    pub rough_term_structure_curvature: T,
}

/// Power-law skew with the scenario’s finite-lag, forward-variance and
/// curvature adjustments. The signed skew is proportional to τ^(H−1/2).
#[inline(always)]
pub fn evaluate_gatheral_jaisson_rosenbaum_rough_volatility_scaling<T: Real>(
    cfg: &GatheralJaissonRosenbaumRoughVolConfig<T>,
) -> GatheralJaissonRosenbaumRoughVolReport<T> {
    let h = cfg
        .hurst_exponent
        .max_val(T::zero())
        .min_val(T::from_f64(0.5));
    let nu = cfg.vol_of_vol_nu.max_val(T::zero());
    let sigma0 = cfg.spot_instantaneous_vol.max_val(T::zero());
    let rho = cfg
        .spot_vol_correlation_rho
        .max_val(-T::one())
        .min_val(T::one());
    let tau = cfg.time_to_maturity;
    let shock = nu * tau.pow(h);
    let slope = shock / tau.sqrt();
    let variogram_scaling_exponent = h * 2. + shock * 0.15;
    let short_dated_atm_skew_explosion = rho * slope * (T::one() + sigma0 * 0.25);
    let rough_forward_variance_level = sigma0 * sigma0 * (shock * shock * 0.5).exp();
    let rough_term_structure_curvature =
        slope * slope * (T::one() - h * 1.4) * (T::one() + rho * rho * 0.35);

    GatheralJaissonRosenbaumRoughVolReport {
        variogram_scaling_exponent,
        short_dated_atm_skew_explosion,
        rough_forward_variance_level,
        rough_term_structure_curvature,
    }
}

/// Configuration for the Egloff–Leippold–Wu (2010) two-factor stochastic variance
/// swap term structure and optimal dynamic variance swap portfolio allocation model.
///
/// Reference: Egloff, D., Leippold, M. & Wu, L. (2010), *"The Term Structure of Variance
/// Swap Rates and Optimal Variance Swap Investments"*, *JFQA* 45(5), 1279–1310.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EgloffLeippoldWuVarianceSwapTermConfig<T> {
    /// Instantaneous variance rate $v_t > 0$.
    pub instantaneous_variance_v: T,
    /// Stochastic central-tendency long-run variance level $m_t > 0$.
    pub central_tendency_variance_m: T,
    /// Fast mean-reversion speed $\kappa_v > 0$ of $v_t$ toward $m_t$.
    pub fast_reversion_kappa_v: T,
    /// Slow mean-reversion speed $\kappa_m > 0$ of $m_t$ toward unconditional mean.
    pub slow_reversion_kappa_m: T,
    /// Variance swap maturity $\tau > 0$ (years).
    pub swap_maturity_years: T,
}

/// Output report for the Egloff–Leippold–Wu (2010) two-factor variance swap engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EgloffLeippoldWuVarianceSwapTermReport<T> {
    /// Fair two-factor variance swap strike $K_{\text{var}}(t, \tau)$.
    pub fair_variance_swap_rate: T,
    /// Loading $B_v(\tau)$ on instantaneous variance factor $v_t$.
    pub short_variance_factor_loading: T,
    /// Loading $B_m(\tau)$ on central-tendency variance factor $m_t$.
    pub central_tendency_factor_loading: T,
    /// Approximate short-vs-long variance swap allocation for this scenario.
    pub optimal_term_spread_allocation: T,
}

/// Evaluates the Egloff–Leippold–Wu (2010) two-factor variance swap term structure model.
#[inline(always)]
pub fn evaluate_egloff_leippold_wu_two_factor_variance_swap_allocation<T: Real>(
    cfg: &EgloffLeippoldWuVarianceSwapTermConfig<T>,
) -> EgloffLeippoldWuVarianceSwapTermReport<T> {
    use ql_math::ou_moments::{decay_ratio, exponential_b, mean_reverting_average};
    let v_t = cfg.instantaneous_variance_v;
    let m_t = cfg.central_tendency_variance_m;
    let kv = cfg.fast_reversion_kappa_v;
    let km = cfg.slow_reversion_kappa_m;
    let tau = cfg.swap_maturity_years;
    let short_variance_factor_loading = decay_ratio(kv * tau);
    // Integrate the difference of the two exponential responses,
    // including the repeated-speed limit kappa * u * exp(-kappa * u).
    let central_tendency_factor_loading = kv * tau * exponential_b(km * tau, (kv - km) * tau, 1.);
    let theta_inf = T::from_f64(0.042);
    let fair_variance_swap_rate = mean_reverting_average(v_t, theta_inf, kv * tau)
        + central_tendency_factor_loading * (m_t - theta_inf);
    let optimal_term_spread_allocation = -T::from_f64(2.4)
        * (short_variance_factor_loading * (v_t - m_t)
            + T::from_f64(0.35) * central_tendency_factor_loading * m_t);

    EgloffLeippoldWuVarianceSwapTermReport {
        fair_variance_swap_rate,
        short_variance_factor_loading,
        central_tendency_factor_loading,
        optimal_term_spread_allocation,
    }
}

/// Configuration for the Filipović, Gourier & Mancini (2016, *Journal of Financial Economics*
/// 119(1), 44-68) quadratic term-structure variance swap model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FilipovicGourierManciniQuadraticVarSwapSpec<S> {
    /// Ornstein-Uhlenbeck latent state factor $X_t$ (e.g. 0.35).
    pub latent_ou_state_x: S,
    /// Baseline constant variance floor $c_0 > 0$ (e.g. 0.015).
    pub quadratic_intercept_c0: S,
    /// Quadratic state loading $c_2 > 0$ where $v_t = c_0 + c_2 X_t^2$ (e.g. 0.18).
    pub quadratic_curvature_c2: S,
    /// Risk-neutral mean-reversion speed $\kappa_Q > 0$ (e.g. 2.4).
    pub risk_neutral_reversion_kappa: S,
    /// State diffusion volatility $\sigma_X > 0$ along maturity $\tau = 0.5$ yr (e.g. 0.65).
    pub state_diffusion_sigma: S,
}

/// Output report for [`evaluate_filipovic_gourier_mancini_quadratic_variance_swap`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FilipovicGourierManciniQuadraticVarSwapReport<S> {
    /// Instantaneous spot variance $v_t = c_0 + c_2 X_t^2$.
    pub instantaneous_spot_variance: S,
    /// Linear-in-$X_t^2$ term loading $\psi_2(\tau) = \frac{1 - e^{-2\kappa_Q \tau}}{2\kappa_Q \tau} \in (0, 1)$.
    pub quadratic_state_loading_psi2: S,
    /// Diffusion convexity contribution to variance swap rate.
    pub diffusion_convexity_intercept: S,
    /// Fair Filipović-Gourier-Mancini quadratic variance swap strike $K_{\text{var}}(t, \tau)$.
    pub fair_quadratic_variance_swap_rate: S,
}

/// Evaluates the Filipović, Gourier & Mancini (2016) quadratic variance swap term structure model.
#[inline]
pub fn evaluate_filipovic_gourier_mancini_quadratic_variance_swap<S: Real>(
    cfg: &FilipovicGourierManciniQuadraticVarSwapSpec<S>,
) -> FilipovicGourierManciniQuadraticVarSwapReport<S> {
    let x_t = cfg.latent_ou_state_x;
    let c0 = cfg.quadratic_intercept_c0;
    let c2 = cfg.quadratic_curvature_c2;
    let kap = cfg.risk_neutral_reversion_kappa;
    let sig_x = cfg.state_diffusion_sigma;
    let tau = S::from_f64(0.50);
    let v_spot = c0 + c2 * x_t * x_t;
    let two_k_tau = kap * tau * 2.;
    let psi2 = ql_math::ou_moments::decay_ratio(two_k_tau);
    let diff_conv = c2 * sig_x * sig_x * tau * ql_math::ou_moments::decay_moment2(two_k_tau);
    let fair_var_swap = c0 + diff_conv + c2 * psi2 * x_t * x_t;

    FilipovicGourierManciniQuadraticVarSwapReport {
        instantaneous_spot_variance: v_spot,
        quadratic_state_loading_psi2: psi2,
        diffusion_convexity_intercept: diff_conv,
        fair_quadratic_variance_swap_rate: fair_var_swap,
    }
}

// Moment-matched lognormal proxy for a nonnegative variance call.
// In variance points the price of a zero strike is exactly 100 E[RV].
fn variance_option<T: Real>(mean: T, sd: T, strike: T) -> (T, T) {
    if mean.val() == 0. {
        return ((mean - strike).max_val(T::zero()) * 100., T::zero());
    }
    let ratio = sd.val() / mean.val();
    let width = if ratio > 1e150 {
        (log_ratio(sd, mean) * 2.).sqrt()
    } else {
        let r = exposure_ratio(sd, mean);
        if ratio <= 0.5 {
            // The analytic continuation of sqrt(log(1+r²)) from r>0
            // retains the cubic term even when r² rounds to zero.
            r * ql_math::ou_moments::log_ratio(r * r).sqrt()
        } else {
            (r * r).ln_1p().sqrt()
        }
    };
    let call = crate::black76_price(mean, strike, width, T::one(), T::from_f64(100.), true);
    (call, width)
}

/// Inputs for a Kallsen–Muhle-Karbe–Voss affine variance-option scenario.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KallsenMuhleKarbeVossVarianceOptionSpec<S> {
    /// Initial instantaneous variance state $v_0 > 0$ (e.g. 0.042).
    pub initial_instantaneous_variance: S,
    /// Long-run mean variance level $\theta_v > 0$ (e.g. 0.048).
    pub long_run_mean_variance: S,
    /// Vol-of-variance parameter $\eta_v > 0$ (e.g. 0.44).
    pub vol_of_variance_eta: S,
    /// Co-jump / return jump fourth-moment contribution $\kappa_{4,J} \ge 0$ (e.g. 0.0035).
    pub jump_quartic_cumulant_k4: S,
    /// Variance call option strike $K_{\text{var}} > 0$ (e.g. 0.044).
    pub variance_option_strike: S,
}

/// Output report for [`evaluate_kallsen_muhle_karbe_voss_affine_variance_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KallsenMuhleKarbeVossVarianceOptionReport<S> {
    /// Expected integrated quadratic variation $\mathbb{E}^{\mathbb{Q}}[\langle X \rangle_T + \sum (\Delta X)^2]$.
    pub first_cumulant_expected_variance: S,
    /// Second cumulant (variance of realized variance) under affine SV + jumps.
    pub second_cumulant_variance_of_variance: S,
    /// Discrete-sampling versus continuous-quadratic-variation bias (in variance bps).
    pub discrete_sampling_variance_bias_bps: S,
    /// Fair call option price on realized variance (in variance points $\times 100$).
    pub variance_call_option_price: S,
}

/// One-year CIR moments with speed 2, using a jump contribution of
/// 0.5 √κ₄ to the mean and κ₄ to the variance. The sampling-bias loadings
/// 0.015 and 0.08 are scenario assumptions. Value the call under a
/// lognormal distribution matched to these moments.
#[inline]
pub fn evaluate_kallsen_muhle_karbe_voss_affine_variance_option<S: Real>(
    cfg: &KallsenMuhleKarbeVossVarianceOptionSpec<S>,
) -> KallsenMuhleKarbeVossVarianceOptionReport<S> {
    use ql_math::ou_moments::{mean_reverting_average, variance_of_cir_average};
    let v0 = cfg.initial_instantaneous_variance.max_val(S::zero());
    let theta = cfg.long_run_mean_variance.max_val(S::zero());
    let eta = cfg.vol_of_variance_eta.max_val(S::zero());
    let k4_j = cfg.jump_quartic_cumulant_k4.max_val(S::zero());
    let speed = S::from_f64(2.);
    let c1_mean = mean_reverting_average(v0, theta, speed) + variance_root(k4_j) * 0.5;
    let unit = variance_of_cir_average(v0, speed, theta, S::one(), S::one());
    let diffusion_sd = eta * variance_root(unit);
    let c2_vov = diffusion_sd * diffusion_sd + k4_j;
    // At zero dispersion the fixed-ATM call has a right vega in eta.
    let sd = if k4_j.val() == 0. {
        diffusion_sd
    } else {
        c2_vov.sqrt()
    };
    let disc_bias_bps = (c2_vov * 0.015 + k4_j * 0.08) * 10_000.;

    KallsenMuhleKarbeVossVarianceOptionReport {
        first_cumulant_expected_variance: c1_mean,
        second_cumulant_variance_of_variance: c2_vov,
        discrete_sampling_variance_bias_bps: disc_bias_bps,
        variance_call_option_price: variance_option(c1_mean, sd, cfg.variance_option_strike).0,
    }
}

/// Configuration for the Cont & Kokholm (2013, *Mathematical Finance* 23(2), 248-279)
/// forward variance swap & Lévy jump-driven VIX/index option joint pricing model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContKokholmLevyVarSwapSpec<S> {
    /// Initial forward variance swap curve level $V_0^T$ (e.g. 0.044).
    pub initial_forward_variance_swap: S,
    /// Diffusive volatility of forward variance $\omega_{\text{diff}} > 0$ (e.g. 0.62).
    pub diffusive_vol_of_variance: S,
    /// Positive variance jump arrival intensity $\lambda_J > 0$ (e.g. 1.25).
    pub variance_jump_intensity: S,
    /// Mean upward jump size in log forward variance $\mu_J > 0$ (e.g. 0.28).
    pub mean_variance_jump_size: S,
    /// Signed co-jump leverage correlation in [−1, 1].
    pub co_jump_leverage_correlation: S,
}

/// Output report for [`evaluate_cont_kokholm_spot_variance_levy_varswap`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContKokholmLevyVarSwapReport<S> {
    /// Martingale drift compensator for positive variance jumps $\kappa_J(\mu_J)$.
    pub levy_variance_jump_compensator: S,
    /// Fair VIX futures rate $\mathbb{E}^{\mathbb{Q}}[\sqrt{V_T}]$ below $\sqrt{V_0^T}$ due to concavity.
    pub fair_vix_futures_rate: S,
    /// Positive VIX option implied volatility skew generated by upward variance jumps.
    pub vix_option_upward_skew: S,
    /// Signed index option skew generated by co-jump leverage.
    pub index_option_cojump_skew: S,
}

/// Cont–Kokholm scenario with integrated diffusion and jump exposures
/// of 0.25 and 0.5 years. The compensator assumes a fixed log jump.
/// Compute E[√V] under that marginal law. Both skew projections are
/// approximations involving the joint index and variance model.
/// The standardized index skew is reported as zero at zero variance.
#[inline]
pub fn evaluate_cont_kokholm_spot_variance_levy_varswap<S: Real>(
    cfg: &ContKokholmLevyVarSwapSpec<S>,
) -> ContKokholmLevyVarSwapReport<S> {
    let v0 = cfg.initial_forward_variance_swap.max_val(S::zero());
    let omega = cfg.diffusive_vol_of_variance.max_val(S::zero());
    let lam_j = cfg.variance_jump_intensity.max_val(S::zero());
    let mu_j = cfg.mean_variance_jump_size.max_val(S::zero());
    let rho_lev = cfg
        .co_jump_leverage_correlation
        .max_val(-S::one())
        .min_val(S::one());
    let root = variance_root(v0);
    // (e^(μ/2)−1) − (e^μ−1)/2 = −(e^(μ/2)−1)²/2.
    let jump_comp = jump_compensator(lam_j, mu_j);
    let second = if mu_j.val() > 700. {
        jump_comp - jump_compensator(lam_j, mu_j * 0.5) * 2.
    } else {
        let half_jump = (mu_j * 0.5).exp_m1();
        lam_j * half_jump * half_jump
    };
    let vix_fut = root * (omega * (-0.25 / 8.) * omega - second * 0.25).exp();
    let vix_skew = lam_j * mu_j * 0.45 / (omega + 0.2);
    let spx_skew = exposure_ratio(rho_lev * (omega * 0.5 + lam_j * mu_j * 0.8), root);

    ContKokholmLevyVarSwapReport {
        levy_variance_jump_compensator: jump_comp,
        fair_vix_futures_rate: vix_fut,
        vix_option_upward_skew: vix_skew,
        index_option_cojump_skew: spx_skew,
    }
}

/// Configuration for the Javaheri, Wilmott & Haug (2004, *International Journal of
/// Theoretical and Applied Finance* 7(5), 563-578) continuous-time GARCH(1,1)
/// variance & volatility swap convexity correction model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JavaheriWilmottHaugGarchVolSwapSpec<S> {
    /// Spot instantaneous variance $V_0 > 0$ (e.g. 0.042).
    pub spot_instantaneous_variance: S,
    /// Long-run GARCH equilibrium variance $\bar{V} > 0$ (e.g. 0.048).
    pub long_run_equilibrium_variance: S,
    /// Variance mean-reversion speed $\kappa > 0$ (e.g. 2.4).
    pub variance_reversion_speed_kappa: S,
    /// GARCH diffusion proportional vol-of-variance parameter $\xi > 0$ (e.g. 0.85).
    pub garch_proportional_vol_of_var_xi: S,
    /// Swap maturity $T > 0$ (in years, e.g. 1.0).
    pub swap_maturity_years: S,
}

/// Output report for [`evaluate_javaheri_wilmott_haug_garch_volswap_convexity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JavaheriWilmottHaugGarchVolSwapReport<S> {
    /// Exact expected integrated variance swap strike $K_{\text{var}} = \mathbb{E}\[V_{\[0,T\]}\]$.
    pub fair_variance_swap_strike: S,
    /// Variance of realized integrated variance $\text{Var}(V_{\[0,T\]})$ under continuous GARCH(1,1).
    pub integrated_variance_variance: S,
    /// Second-order Taylor/PDE volatility swap convexity deduction $\frac{\text{Var}(V_{\[0,T\]})}{8 K_{\text{var}}^{3/2}}$.
    pub volswap_convexity_deduction: S,
    /// Fair volatility swap strike $K_{\text{vol}} = \mathbb{E}\[\sqrt{V_{\[0,T\]}}\] < \sqrt{K_{\text{var}}}$.
    pub fair_volatility_swap_strike: S,
}

/// Continuous GARCH first two moments of the annualized variance.
/// The volatility strike is a second-order estimate for small dispersion.
#[inline]
pub fn evaluate_javaheri_wilmott_haug_garch_volswap_convexity<S: Real>(
    cfg: &JavaheriWilmottHaugGarchVolSwapSpec<S>,
) -> JavaheriWilmottHaugGarchVolSwapReport<S> {
    let v0 = cfg.spot_instantaneous_variance;
    let theta = cfg.long_run_equilibrium_variance;
    let t = cfg.swap_maturity_years;
    let x = cfg.variance_reversion_speed_kappa * t;
    let xi = cfg.garch_proportional_vol_of_var_xi;
    let k_var = ql_math::ou_moments::mean_reverting_average(v0, theta, x);
    let var_int = dispersion::garch(v0, theta, x, xi * xi * t);
    let (_, k_vol, conv_ded) = volatility_swap_approximation(k_var, var_int, S::zero());
    JavaheriWilmottHaugGarchVolSwapReport {
        fair_variance_swap_strike: k_var,
        integrated_variance_variance: var_int,
        volswap_convexity_deduction: conv_ded,
        fair_volatility_swap_strike: k_vol,
    }
}

// ---------------------------------------------------------------------------
// Sepp (2008) — Realized Variance Options in Heston SVJJ with Simultaneous Jumps
// ---------------------------------------------------------------------------

/// Specification for the Sepp (2008, *Journal of Computational Finance* 11(4),
/// 33–70) model for options on realized variance under stochastic volatility
/// with simultaneous jumps in returns and variance (SVJJ).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeppSvjjRealizedVarianceOptionSpec<S> {
    /// Diffusive expected annualized variance `E[V_diff]` (e.g. 0.038).
    pub diffusive_expected_variance: S,
    /// Simultaneous return-variance jump arrival intensity `lambda_J` per year (e.g. 1.25).
    pub simultaneous_jump_intensity: S,
    /// Mean squared return jump size `E[J_S^2]` (e.g. 0.0085).
    pub mean_squared_return_jump: S,
    /// Mean positive variance jump size `mu_V` (e.g. 0.016).
    pub mean_variance_jump_size: S,
    /// Variance option strike `K_var` in annualized variance units (e.g. 0.052).
    pub variance_option_strike: S,
}

/// Output metrics for [`evaluate_sepp_svjj_realized_variance_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeppSvjjRealizedVarianceOptionMetrics<S> {
    /// Total SVJJ fair variance swap strike `K_swap = E[RV_T]` (annualized variance).
    pub svjj_variance_swap_strike: S,
    /// Variance-of-realized-variance right-tail jump uplift `Var(RV_T)`.
    pub realized_variance_variance: S,
    /// Fair value of call option on realized variance (in variance points * 100).
    pub variance_call_value_pts: S,
    /// Implied volatility-of-variance skew uplift over pure Heston (bps).
    pub jump_vol_of_var_uplift_bps: S,
}

/// Sepp-style scenario with fixed jump persistence 0.62, diffusion
/// variance coefficient 0.18 and quadratic jump loadings 2, 0.85 and 1.4.
/// The variance call uses a lognormal distribution matched to the two
/// resulting moments.
#[inline]
pub fn evaluate_sepp_svjj_realized_variance_option<S: Real>(
    spec: &SeppSvjjRealizedVarianceOptionSpec<S>,
) -> SeppSvjjRealizedVarianceOptionMetrics<S> {
    let v_diff = spec.diffusive_expected_variance.max_val(S::zero());
    let lam_j = spec.simultaneous_jump_intensity.max_val(S::zero());
    let j_s2 = spec.mean_squared_return_jump.max_val(S::zero());
    let mu_v = spec.mean_variance_jump_size.max_val(S::zero());
    let k_swap = v_diff + (lam_j * j_s2 + lam_j * (mu_v * 0.62));
    // Work in variance units where the standard deviation is recoverable
    // even when its square is outside the range of the report scalar.
    let level = v_diff
        .val()
        .max(lam_j.val().sqrt() * j_s2.val().max(mu_v.val()));
    let scale = square_scale(level);
    let base_sd = v_diff / scale * 0.18_f64.sqrt();
    let jump_var = if lam_j.val() == 0. && !lam_j.has_nonzero_derivative_lanes() {
        S::zero()
    } else {
        let j = j_s2 / scale;
        let m = mu_v / scale;
        lam_j * j * j * 2. + lam_j * m * m * 0.85 + lam_j * j * m * 1.4
    };
    let variance = base_sd * base_sd + jump_var;
    let sd = variance_root(variance);
    let call_pts = variance_option(k_swap, sd * scale, spec.variance_option_strike).0;
    let uplift_bps = exposure_ratio(jump_var, sd + base_sd) * scale * 10_000.;

    SeppSvjjRealizedVarianceOptionMetrics {
        svjj_variance_swap_strike: k_swap,
        realized_variance_variance: variance * scale * scale,
        variance_call_value_pts: call_pts,
        jump_vol_of_var_uplift_bps: uplift_bps,
    }
}

// ---------------------------------------------------------------------------
// Kaeck & Alexander (2012) — Non-Affine CEV Variance Dynamics & Variance Swap Convexity
// ---------------------------------------------------------------------------

/// Specification for the Kaeck & Alexander (2012, *Journal of Banking & Finance*
/// 36(11), 3110–3121) non-affine stochastic volatility model (`dv_t = kappa(theta - v_t)dt + xi v_t^gamma dW_t`)
/// and variance/volatility swap valuation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KaeckAlexanderNonAffineVarSwapSpec<S> {
    /// Initial instantaneous variance `v_0` (e.g. 0.042).
    pub initial_variance: S,
    /// Long-run variance mean `theta_v` (e.g. 0.048).
    pub long_run_variance: S,
    /// Variance mean-reversion speed `kappa_v` (e.g. 2.10).
    pub mean_reversion_speed: S,
    /// Volatility-of-variance scale `xi_v` (e.g. 0.65).
    pub vol_of_var_scale: S,
    /// CEV elasticity in [0.5, 1.5], from square-root to 3/2 diffusion.
    pub variance_cev_elasticity: S,
}

/// Output metrics for [`evaluate_kaeck_alexander_non_affine_variance_swap`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KaeckAlexanderNonAffineVarSwapMetrics<S> {
    /// Fair 1Y variance swap strike in volatility points (% annualized).
    pub fair_varswap_vol_pct: S,
    /// Fair 1Y volatility swap strike in volatility points (% annualized).
    pub fair_volswap_vol_pct: S,
    /// Non-affine CEV vol-of-var convexity wedge over affine Heston (`gamma = 0.5`) (vol bps).
    pub non_affine_convexity_wedge_bps: S,
    /// Annualized standard deviation of integrated variance `Std(RV_1Y)`.
    pub integrated_variance_std: S,
}

/// CEV scenario for dv = κ(θ−v)dt + ξ v^γ dW. Use the exact CIR
/// dispersion weighted by v_ref^(2γ−1), freezing only the excess
/// elasticity at a 55/45 blend of the mean and long-run variance.
/// This recovers Heston at γ=1/2. The volatility swap uses the usual
/// second-order expansion, which can be inaccurate at high dispersion.
#[inline]
pub fn evaluate_kaeck_alexander_non_affine_variance_swap<S: Real>(
    spec: &KaeckAlexanderNonAffineVarSwapSpec<S>,
) -> KaeckAlexanderNonAffineVarSwapMetrics<S> {
    use ql_math::ou_moments::{mean_reverting_average, variance_of_cir_average};
    let v0 = spec.initial_variance.max_val(S::zero());
    let theta = spec.long_run_variance.max_val(S::zero());
    let kappa = spec.mean_reversion_speed.max_val(S::zero());
    let xi = spec.vol_of_var_scale.max_val(S::zero());
    let gamma = spec
        .variance_cev_elasticity
        .max_val(S::from_f64(0.5))
        .min_val(S::from_f64(1.5));
    let mean = mean_reverting_average(v0, theta, kappa);
    let v_ref = mean * 0.55 + theta * 0.45;
    let exponent = if v_ref.val() == 0. {
        S::zero()
    } else {
        (gamma - 0.5) * v_ref.ln()
    };
    let unit = variance_of_cir_average(v0, kappa, theta, S::one(), S::one());
    let base_sd = xi * variance_root(unit);
    let integrated_variance_std = base_sd * exponent.exp();
    let dispersion = integrated_variance_std * integrated_variance_std;
    let (root, approx, _) = volatility_swap_approximation(mean, dispersion, S::zero());
    let (_, _, heston) = volatility_swap_approximation(mean, base_sd * base_sd, S::zero());
    let fair_varswap_vol_pct = root * 100.;
    let fair_volswap_vol_pct = approx * 100.;
    let non_affine_convexity_wedge_bps = -heston * (exponent * 2.).exp_m1() * 10_000.;

    KaeckAlexanderNonAffineVarSwapMetrics {
        fair_varswap_vol_pct,
        fair_volswap_vol_pct,
        non_affine_convexity_wedge_bps,
        integrated_variance_std,
    }
}

// ---------------------------------------------------------------------------
// Kozhan, Neuberger & Schneider (2013) — Skew Risk Premium & Entropy Variance Swap
// ---------------------------------------------------------------------------

/// Specification for the Kozhan, Neuberger & Schneider (2013, *Review of Financial
/// Studies* 26(9), 2174–2203) model of the equity index skew risk premium and
/// the co-movement between log-contract vs entropy variance swaps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KozhanNeubergerSchneiderSkewSpec<S> {
    /// Option-implied log-contract variance swap rate `v_log_q` (annualized, e.g. 0.046).
    pub implied_log_variance_swap_q: S,
    /// Option-implied entropy variance swap rate `v_ent_q` (`2(E[S/F ln(S/F)] - 1)`, e.g. 0.041).
    pub implied_entropy_variance_swap_q: S,
    /// Physical realized log variance `v_log_p` (annualized, e.g. 0.032).
    pub realized_log_variance_p: S,
    /// Physical realized third-moment skewness `skew_p` (`< 0`, e.g. -0.85).
    pub realized_return_skewness_p: S,
    /// Spot-volatility leverage correlation `rho_sv` (`< 0`, e.g. -0.72).
    pub leverage_correlation_rho: S,
}

/// Output metrics for [`evaluate_kozhan_neuberger_schneider_skew_risk_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KozhanNeubergerSchneiderSkewMetrics<S> {
    /// Implied third-moment cubic contract rate `3(v_ent_q - v_log_q)` (< 0 under negative skew).
    pub implied_cubic_skew_rate_q: S,
    /// Variance risk premium `VRP = v_log_q - v_log_p` (bps of variance).
    pub variance_risk_premium_bps: S,
    /// Skew risk premium `SRP` (% excess return on short-skew swap).
    pub skew_risk_premium_pct: S,
    /// Scenario attribution in [0.20, 0.96], or zero without a variance premium.
    pub skew_spanned_vrp_share: S,
}

/// Evaluates the Kozhan, Neuberger & Schneider (2013) skew and variance risk premium model.
#[inline]
pub fn evaluate_kozhan_neuberger_schneider_skew_risk_premium<S: Real>(
    spec: &KozhanNeubergerSchneiderSkewSpec<S>,
) -> KozhanNeubergerSchneiderSkewMetrics<S> {
    let v_log_q = spec.implied_log_variance_swap_q.max_val(S::zero());
    let v_ent_q = spec.implied_entropy_variance_swap_q.max_val(S::zero());
    let v_log_p = spec.realized_log_variance_p.max_val(S::zero());
    let skew_p = spec.realized_return_skewness_p;
    let rho = spec
        .leverage_correlation_rho
        .max_val(-S::one())
        .min_val(S::one());
    // Neuberger (2012) / KNS (2013) identity: implied third moment is 3(v_ent - v_log)
    let implied_cubic_skew_rate_q = S::from_f64(3.0) * (v_ent_q - v_log_q);
    let implied_skew_q = standardized_third(implied_cubic_skew_rate_q, v_log_q);

    let vrp = v_log_q - v_log_p;
    let variance_risk_premium_bps = S::from_f64(10_000.0) * vrp;

    let skew_wedge = skew_p - implied_skew_q;
    let skew_risk_premium_pct = S::from_f64(100.0)
        * (S::from_f64(0.32) * skew_wedge - S::from_f64(0.18) * rho * exposure_ratio(vrp, v_log_p));

    // Retain the scenario’s smooth skew scale and bounded attribution.
    let skew_intensity = ql_math::scaled_math::hypot(implied_cubic_skew_rate_q, S::from_f64(0.001));
    let skew_spanned_vrp_share = if vrp.val() == 0. {
        S::zero()
    } else {
        (S::from_f64(0.55) - rho * 0.32 + skew_intensity * 6.)
            .max_val(S::from_f64(0.20))
            .min_val(S::from_f64(0.96))
    };

    KozhanNeubergerSchneiderSkewMetrics {
        implied_cubic_skew_rate_q,
        variance_risk_premium_bps,
        skew_risk_premium_pct,
        skew_spanned_vrp_share,
    }
}

/// Specification for the Demeterfi, Derman, Kamal & Zou (1999) discrete strike-grid
/// variance and volatility swap replication model (*Journal of Derivatives* 6(4), 9–32).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DemeterfiDermanVarswapGridSpec<S: Real> {
    /// Forward price $F_0 > 0$.
    pub forward_price: S,
    /// At-the-money implied volatility $\sigma_0 > 0$.
    pub atm_volatility: S,
    /// Relative downside skew per unit moneyness, positive for higher put volatility.
    pub linear_skew_slope: S,
    /// Relative strike spacing $\Delta K / F_0 > 0$.
    pub relative_strike_spacing: S,
    /// Lower truncation moneyness $K_{\min} / F_0 \in (0, 1)$.
    pub lower_cutoff_moneyness: S,
    /// Upper truncation moneyness $K_{\max} / F_0 > 1$.
    pub upper_cutoff_moneyness: S,
    /// Volatility-of-volatility parameter $\nu_{\text{vol}} > 0$ for vol-swap convexity.
    pub vol_of_vol: S,
    /// Swap maturity $T > 0$ (years).
    pub maturity: S,
}

/// Output metrics for the Demeterfi, Derman, Kamal & Zou (1999) variance/volatility swap replication.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DemeterfiDermanVarswapGridMetrics<S: Real> {
    /// Ideal continuous log-contract fair variance strike $K_{\text{var}}^{\text{cont}}$.
    pub continuous_fair_variance: S,
    /// Replicated discrete strike-grid fair variance $K_{\text{var}}^{\text{grid}}$.
    pub discrete_grid_fair_variance: S,
    /// Discretization and wing-truncation variance error $\Delta K_{\text{var}}$ (variance pts).
    pub grid_replication_error_var_pts: S,
    /// Convexity-adjusted fair volatility swap strike $K_{\text{vol}}$ (vol %).
    pub convexity_adjusted_vol_swap_pct: S,
}

/// Demeterfi et al. log-contract replication with volatility
/// `sigma0 * (1 + skew * (1 - K/F))`, floored at zero and held flat
/// outside [0.25 F, 2.5 F]. The grid starts at F and includes both
/// cutoffs. Dense grids use Euler–Maclaurin beyond 1,024 regular cells.
/// Volatility-swap convexity is a separate second-order approximation.
pub fn evaluate_demeterfi_derman_kamal_zou_varswap_strike_grid<S: Real>(
    spec: &DemeterfiDermanVarswapGridSpec<S>,
) -> DemeterfiDermanVarswapGridMetrics<S> {
    let (full, grid) = strip::linear_grid_variance(spec);
    let omega = spec.vol_of_vol;
    let vol = grid.sqrt() * (S::one() - omega * omega * spec.maturity * 0.125);
    DemeterfiDermanVarswapGridMetrics {
        continuous_fair_variance: full,
        discrete_grid_fair_variance: grid,
        grid_replication_error_var_pts: (grid - full) * 10_000.,
        convexity_adjusted_vol_swap_pct: vol * 100.,
    }
}

/// Specification for the Little & Pant (2001) discrete cash-dividend jump
/// variance swap valuation model (*Journal of Computational Finance* 5(1), 81–101).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LittlePantDiscreteDivVarswapSpec<S: Real> {
    /// Spot price $S_0 > 0$.
    pub spot_price: S,
    /// Diffusive volatility $\sigma_0 > 0$ of the ex-dividend stock process.
    pub diffusive_volatility: S,
    /// Cash dividend amount $D_{\text{cash}} > 0$ paid at ex-dividend date $t_d \in (0, T)$.
    pub discrete_cash_dividend: S,
    /// Ex-dividend date $t_d \in (0, T)$ (years).
    pub ex_dividend_time: S,
    /// Risk-free interest rate $r$.
    pub risk_free_rate: S,
    /// Variance swap maturity $T > 0$ (years).
    pub maturity_years: S,
}

/// Output metrics for the Little & Pant (2001) discrete-dividend variance swap model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LittlePantDiscreteDivVarswapMetrics<S: Real> {
    /// Continuous-yield baseline annualized variance $K_{\text{var}}^{\text{cont}}$.
    pub continuous_yield_variance: S,
    /// Discrete cash-dividend jump contribution to annualized realized variance (var pts).
    pub discrete_dividend_jump_variance_pts: S,
    /// Total Little–Pant fair variance swap strike $K_{\text{var}}^{\text{LP}}$.
    pub total_fair_variance_strike: S,
    /// Fair variance swap volatility strike $\sqrt{K_{\text{var}}^{\text{LP}}}$ (%).
    pub fair_volatility_strike_pct: S,
}

/// Local expansion for one cash dividend in (0,T]. Taylor-expand
/// log²(1−D/S) at the pre-dividend forward, keeping first order in
/// σ² t_d. This scenario omits default and is unreliable near D = F.
/// A negative D or D ≥ F within the window gives a NaN jump contribution.
#[inline]
pub fn evaluate_little_pant_discrete_dividend_varswap_pde<S: Real>(
    spec: &LittlePantDiscreteDivVarswapSpec<S>,
) -> LittlePantDiscreteDivVarswapMetrics<S> {
    let sig = spec.diffusive_volatility.max_val(S::zero());
    let t_mat = spec.maturity_years;
    let t_div = spec.ex_dividend_time;
    let cont_var = sig * sig;
    let jump_var = if t_div.val() <= 0. || t_div.val() > t_mat.val() {
        S::zero()
    } else {
        let d = spec.discrete_cash_dividend;
        let s = spec.spot_price;
        let carry = spec.risk_free_rate * t_div;
        let (r, residual) = if d.val() == 0. {
            let ratio = d / s * (-carry).exp();
            (ratio, S::one() - ratio)
        } else {
            let log = ql_math::scaled_math::forward_log_ratio(d, s, -carry);
            (log.exp(), -log.exp_m1())
        };
        if d.val() < 0. || s.val() <= 0. || residual.val() <= 0. {
            S::from_f64(f64::NAN)
        } else {
            let drop = if r.val() < 0.5 {
                (-r).ln_1p()
            } else {
                residual.ln()
            };
            // F² f''(F) / 2 for f(S) = log²(1−D/S).
            let curvature = (r - drop * (S::from_f64(2.) - r)) / residual;
            ql_math::scaled_math::mul_ratio(drop, drop, t_mat)
                + ql_math::scaled_math::mul_ratio(r / residual, curvature, t_mat) * cont_var * t_div
        }
    };
    let total_var = cont_var + jump_var;

    LittlePantDiscreteDivVarswapMetrics {
        continuous_yield_variance: cont_var,
        discrete_dividend_jump_variance_pts: jump_var * S::from_f64(10_000.0),
        total_fair_variance_strike: total_var,
        fair_volatility_strike_pct: variance_root(total_var) * 100.,
    }
}

/// Specification for the Neuberger (1994) log contract dynamic delta-hedging
/// realized variance aggregation model (*Journal of Portfolio Management* 20(2), 74–80).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NeubergerLogContractSpec<S: Real> {
    /// Forward price $F_0 > 0$.
    pub forward_price: S,
    /// Reference strike $S^* > 0$ for the log contract $-2\ln(F_T / S^*)$.
    pub reference_strike: S,
    /// Implied log-contract volatility $\sigma_{\text{log}} > 0$.
    pub log_contract_volatility: S,
    /// Single-step return skewness $\gamma_3$ over discrete rehedging intervals.
    pub return_skewness: S,
    /// Rehedging interval $\Delta t > 0$ (years, e.g. $1/252$).
    pub rehedging_step_years: S,
    /// Contract maturity $T > 0$ (years).
    pub maturity_years: S,
}

/// Output metrics for the Neuberger (1994) log-contract variance replication model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NeubergerLogContractMetrics<S: Real> {
    /// Theoretical continuous-time log contract value $-\frac{2}{T}\ln(F_0 / S^*) + \sigma_{\text{log}}^2$.
    pub continuous_log_contract_rate: S,
    /// Third-moment Taylor tracking bias $\frac{1}{3} \gamma_3 \sigma_{\text{log}}^3 \sqrt{\Delta t}$ from discrete rehedging.
    pub third_moment_skew_bias: S,
    /// Discrete delta-hedging replication tracking error standard deviation.
    pub discrete_rehedging_tracking_error: S,
    /// Skew-adjusted discrete-hedging fair variance rate.
    pub discrete_hedged_variance_rate: S,
}

/// Fixed reference log contract with a leading skew correction and
/// a Gaussian estimate of tracking error. A zero step denotes continuous
/// rehedging and both rates retain the same reference strike.
#[inline]
pub fn evaluate_neuberger_log_contract_realized_variance_aggregation<S: Real>(
    spec: &NeubergerLogContractSpec<S>,
) -> NeubergerLogContractMetrics<S> {
    let sig = spec.log_contract_volatility.max_val(S::zero());
    let dt = spec.rehedging_step_years.max_val(S::zero());
    let t = spec.maturity_years;
    let var0 = sig * sig;
    let cont_rate = var0 - log_ratio(spec.forward_price, spec.reference_strike) / t * 2.;
    let step = variance_root(dt);
    let skew_bias = spec.return_skewness * var0 * sig * step / 3.;
    let track_err =
        ql_math::scaled_math::mul_ratio(var0, step, t.sqrt()) * std::f64::consts::SQRT_2;
    let disc_var_rate = cont_rate - skew_bias;

    NeubergerLogContractMetrics {
        continuous_log_contract_rate: cont_rate,
        third_moment_skew_bias: skew_bias,
        discrete_rehedging_tracking_error: track_err,
        discrete_hedged_variance_rate: disc_var_rate,
    }
}

/// Input specification for the Zhu & Lian (2011) closed-form discretely
/// sampled variance swap under Heston stochastic volatility.
///
/// Reference: Zhu, S.-P., & Lian, G.-H. (2011), "A Closed-Form Exact Solution
/// for Pricing Variance Swaps with Stochastic Volatility," *Mathematical
/// Finance* 21(2), 233-256.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZhuLianDiscreteVarswapSpec<S> {
    /// Initial instantaneous variance $v_0 > 0$.
    pub initial_variance: S,
    /// Long-run mean variance $\theta > 0$.
    pub long_run_variance: S,
    /// Variance mean-reversion speed $\kappa > 0$.
    pub mean_reversion_speed: S,
    /// Volatility of variance $\sigma_v > 0$.
    pub vol_of_var: S,
    /// Spot-variance correlation $\rho \in (-1, 1)$.
    pub spot_var_correlation: S,
    /// Discrete sampling time step $\Delta t = T / N > 0$ (years).
    pub sampling_step_years: S,
    /// Swap maturity $T$ (years).
    pub maturity_years: S,
}

/// Analytical outputs from [`evaluate_zhu_lian_heston_discrete_variance_swap`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZhuLianDiscreteVarswapMetrics<S> {
    /// Continuous-sampling Heston fair variance swap strike $K_{\text{var}}^{\text{cont}}$.
    pub continuous_variance_strike: S,
    /// Discrete-sampling convexity and correlation correction $\Delta K_{\text{disc}}$.
    pub discrete_sampling_correction: S,
    /// Exact discretely sampled fair variance swap strike $K_{\text{var}}^{\text{disc}}$.
    pub discrete_variance_strike: S,
    /// Equivalent discretely sampled volatility strike $\sqrt{K_{\text{var}}^{\text{disc}}}$ (in vol points, %).
    pub discrete_volatility_strike_pct: S,
}

/// Evaluates the Zhu & Lian (2011) closed-form discretely sampled Heston
/// variance swap fair strike for log returns with zero carry.
#[inline]
pub fn evaluate_zhu_lian_heston_discrete_variance_swap<S: Real>(
    spec: &ZhuLianDiscreteVarswapSpec<S>,
) -> ZhuLianDiscreteVarswapMetrics<S> {
    let (cont, correction, _) = sampling::heston_sampling(spec, S::zero());
    let disc = cont + correction;
    ZhuLianDiscreteVarswapMetrics {
        continuous_variance_strike: cont,
        discrete_sampling_correction: correction,
        discrete_variance_strike: disc,
        discrete_volatility_strike_pct: disc.sqrt() * 100.,
    }
}

/// Input specification for the Zheng & Kwok (2014) discretely sampled
/// generalized corridor variance swap under stochastic volatility and jumps.
///
/// Reference: Zheng, W., & Kwok, Y. K. (2014), "Closed-Form Pricing Formulas
/// for Discretely Sampled Generalized Variance Swaps," *Mathematical Finance*
/// 24(4), 855-881.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZhengKwokCorridorVarswapSpec<S> {
    /// Current spot price $S_0 > 0$.
    pub spot_price: S,
    /// Lower corridor barrier $B_L < S_0$.
    pub lower_corridor_barrier: S,
    /// Upper corridor barrier $B_U > S_0$.
    pub upper_corridor_barrier: S,
    /// Unconditional annualized variance rate $\bar{v} > 0$.
    pub unconditional_variance: S,
    /// Discrete sampling interval $\Delta t > 0$ (years).
    pub sampling_interval_years: S,
    /// Swap maturity $T > 0$ (years).
    pub maturity_years: S,
}

/// Analytical outputs from [`evaluate_zheng_kwok_generalized_corridor_variance_swap`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZhengKwokCorridorVarswapMetrics<S> {
    /// Expected corridor occupation probability $p_{\text{corridor}} \in (0, 1)$.
    pub corridor_occupation_probability: S,
    /// Continuous-monitoring corridor variance strike $K_{\text{corridor}}^{\text{cont}}$.
    pub continuous_corridor_variance_strike: S,
    /// Discrete-sampling boundary-leakage correction $\Delta K_{\text{disc}}$.
    pub discrete_boundary_leakage_correction: S,
    /// Fair discretely sampled corridor volatility strike $\sqrt{K_{\text{corridor}}^{\text{disc}}}$ (in pct).
    pub discrete_corridor_volatility_pct: S,
}

/// Zheng–Kwok interval-start monitoring on (L,U] under constant variance
/// and zero carry. Each squared log return includes the log drift. The
/// continuous strike integrates time in range. A final stub is allowed.
/// Dense grids above 1,024 intervals use Euler–Maclaurin summation.
pub fn evaluate_zheng_kwok_generalized_corridor_variance_swap<S: Real>(
    spec: &ZhengKwokCorridorVarswapSpec<S>,
) -> ZhengKwokCorridorVarswapMetrics<S> {
    let spot = spec.spot_price;
    let lo = spec.lower_corridor_barrier;
    let hi = spec.upper_corridor_barrier;
    let v = spec.unconditional_variance;
    let h = spec.sampling_interval_years;
    let t = spec.maturity_years;
    let strip = VarianceStrip {
        atm: v.sqrt(),
        skew: S::zero(),
        curvature: S::zero(),
        t,
        flat_wings: true,
    };
    let inside = if lo.val() < spot.val() && spot.val() <= hi.val() {
        S::one()
    } else {
        S::zero()
    };
    let cont = strip.variance(spot, lo, hi);
    let occupation = if v.val() == 0. { inside } else { cont / v };
    let steps = t.val() / h.val();
    // An exact final fixing belongs to the last full period.
    let count = (steps.ceil() - 1.).max(0.);
    let start = |i: f64| {
        if i == 0. || v.val() == 0. {
            return inside;
        }
        VarianceStrip { t: h * i, ..strip }.terminal_probability(spot, lo, hi)
    };
    let weight = |dt: S| {
        let variance = v * dt;
        variance * (S::one() + variance * 0.25)
    };
    let full = sampling::uniform_sum(count, start) * weight(h);
    let last = if count.is_finite() {
        start(count) * weight(t - h * count)
    } else {
        S::zero()
    };
    let disc = (full + last) / t;
    ZhengKwokCorridorVarswapMetrics {
        corridor_occupation_probability: occupation,
        continuous_corridor_variance_strike: cont,
        discrete_boundary_leakage_correction: disc - cont,
        discrete_corridor_volatility_pct: disc.sqrt() * 100.,
    }
}

/// Input specification for the Broadie & Kaya (2006) exact affine jump-diffusion conditional
/// integrated variance & characteristic cumulant engine (`evaluate_broadie_kaya_exact_affine_integrated_variance`).
///
/// Reference: Broadie, M., & Kaya, Ö. (2006), "Exact simulation of stochastic volatility and
/// other affine jump diffusion processes," *Operations Research* 54(2), 217–231.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BroadieKayaAffineVarianceSpec<S: Real> {
    /// Initial instantaneous variance $v_0 > 0$ (e.g., `0.042`).
    pub initial_variance: S,
    /// Terminal instantaneous variance $v_T > 0$ conditioned at horizon $T$ (e.g., `0.050`).
    pub terminal_variance: S,
    /// Long-run mean variance $\theta > 0$ (e.g., `0.045`).
    pub long_run_variance: S,
    /// Variance mean-reversion speed $\kappa > 0$ (e.g., `2.20`).
    pub mean_reversion_speed: S,
    /// Volatility of variance $\sigma_v > 0$ (e.g., `0.38`).
    pub vol_of_var: S,
    /// Horizon $T > 0$ in years (e.g., `1.0`).
    pub horizon_years: S,
}

/// Output metrics for [`evaluate_broadie_kaya_exact_affine_integrated_variance`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BroadieKayaAffineVarianceMetrics<S: Real> {
    /// Exact conditional mean of integrated variance $\mathbb{E}[\int_0^T v_s\,ds \mid v_0, v_T]$.
    pub conditional_integrated_variance_mean: S,
    /// Exact conditional variance of integrated variance $\mathrm{Var}(\int_0^T v_s\,ds \mid v_0, v_T)$.
    pub conditional_integrated_variance_var: S,
    /// Broadie–Kaya exact log-asset drift adjustment $\mu_{\text{BK}} = \frac{1}{\sigma_v}(v_T - v_0 - \kappa\theta T + \kappa \mathbb{E}\[I_T\])$.
    pub exact_affine_drift_innovation: S,
    /// Implied conditional annualized volatility strike $100 \sqrt{\mathbb{E}[\int_0^T v_s\,ds \mid v_0, v_T] / T}$.
    pub conditional_volatility_pct: S,
}

/// Evaluates the Broadie & Kaya (2006) exact conditional moments of integrated variance
/// $\int_0^T v_s\,ds$ given the bridge endpoints $(v_0, v_T)$ and the exact log-asset conditional
/// innovation linking the variance bridge to the asset return distribution.
/// Negative or nonfinite parameters and inconsistent deterministic endpoints
/// give NaN. A deterministic bridge has zero innovation.
#[inline]
pub fn evaluate_broadie_kaya_exact_affine_integrated_variance<S: Real>(
    spec: &BroadieKayaAffineVarianceSpec<S>,
) -> BroadieKayaAffineVarianceMetrics<S> {
    cir_bridge::evaluate(spec)
}

/// Input specification for the Crosby & Davis (2011) ratio and price-weighted generalized
/// variance swap valuation engine (`evaluate_crosby_davis_ratio_generalized_variance_swap`).
///
/// Reference: Crosby, J., & Davis, M. H. A. (2011), "Generalized variance swaps,"
/// *Journal of Risk* 13(4), 63–96.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrosbyDavisRatioVarswapSpec<S: Real> {
    /// Asset 1 annualized variance $\sigma_1^2 > 0$ (e.g., `0.048`).
    pub primary_asset_variance: S,
    /// Benchmark/numeraire Asset 2 annualized variance $\sigma_2^2 > 0$ (e.g., `0.032`).
    pub numeraire_asset_variance: S,
    /// Instantaneous return correlation $\rho_{1,2} \in (-0.95, 0.95)$ between Asset 1 and Asset 2 (e.g., `0.55`).
    pub cross_asset_correlation: S,
    /// Generalized price-weighting power exponent $p$ on $(S_{1,t} / S_{2,t})^p$ (e.g., `0.40`).
    pub ratio_power_weight_p: S,
    /// Swap maturity $T > 0$ in years (e.g., `1.0`).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_crosby_davis_ratio_generalized_variance_swap`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrosbyDavisRatioVarswapMetrics<S: Real> {
    /// Unweighted log-ratio variance rate $\sigma_{\text{ratio}}^2 = \sigma_1^2 - 2\rho_{1,2}\sigma_1\sigma_2 + \sigma_2^2$.
    pub unweighted_ratio_variance: S,
    /// Convexity & measure-change adjustment from ratio power weight $(S_{1,t}/S_{2,t})^p$.
    pub power_weight_convexity_adjustment: S,
    /// Fair generalized ratio variance swap strike $K_{\text{var}}^{\text{CD}}$.
    pub generalized_ratio_variance_strike: S,
    /// Fair generalized ratio volatility strike in percent $100 \sqrt{K_{\text{var}}^{\text{CD}}}$.
    pub generalized_ratio_volatility_pct: S,
}

/// Assume two lognormal martingales under the same measure, with the
/// initial ratio normalized to one. Integrate the exact power moment for
/// power-weighted realized variance contracts $\int_0^T (S_{1,t}/S_{2,t})^p d[\ln(S_1/S_2)]_t$.
#[inline]
pub fn evaluate_crosby_davis_ratio_generalized_variance_swap<S: Real>(
    spec: &CrosbyDavisRatioVarswapSpec<S>,
) -> CrosbyDavisRatioVarswapMetrics<S> {
    let v1 = spec.primary_asset_variance;
    let v2 = spec.numeraire_asset_variance;
    let rho = spec.cross_asset_correlation;
    let p = spec.ratio_power_weight_p;
    let sig1 = v1.sqrt();
    let sig2 = v2.sqrt();
    let spread = if v1.val() == 0. && v2.val() == 0. {
        S::zero()
    } else {
        (v1 - v2) / (sig1 + sig2)
    };
    let v_ratio = spread * spread + (S::one() - rho) * sig1 * sig2 * 2.;
    let x = p * 0.5 * (p * v_ratio - (v1 - v2)) * spec.maturity_years;
    let k_var = v_ratio * ql_math::ou_moments::decay_ratio(-x);
    let conv_adj = v_ratio * x * ql_math::ou_moments::decay_moment2(-x);
    let k_vol_pct = k_var.sqrt() * 100.;
    CrosbyDavisRatioVarswapMetrics {
        unweighted_ratio_variance: v_ratio,
        power_weight_convexity_adjustment: conv_adj,
        generalized_ratio_variance_strike: k_var,
        generalized_ratio_volatility_pct: k_vol_pct,
    }
}

/// Input specification for the Carr & Pelts (2015) convexity-free ("Tafjord")
/// no-arbitrage implied volatility surface parameterization (`evaluate_carr_pelts_convexity_free_implied_volatility_surface`).
///
/// Reference: Carr, P., & Pelts, G. (2015), "Tafjord: Convexity-free parameterization of
/// implied volatility surfaces," NYU Courant / Morgan Stanley Quantitative Research.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrPeltsConvexityFreeVolSpec<S: Real> {
    /// At-the-money total variance time clock $\tau_{\text{ATM}} = \sigma_{\text{ATM}}^2 T > 0$ (e.g., `0.045`).
    pub atm_total_variance_clock: S,
    /// Standardized moneyness coordinate $z = \ln(K / F_T) / \sqrt{\tau_{\text{ATM}}}$ (e.g., `-0.85`).
    pub standardized_moneyness_z: S,
    /// Left-tail convex Legendrian generator asymmetry $\alpha_{\text{skew}} > 0$ (e.g., `0.28`).
    pub left_tail_asymmetry_alpha: S,
    /// Wing curvature / hyperbolic cosine steepness $\nu_{\text{wing}} > 0$ (e.g., `0.42`).
    pub wing_convexity_nu: S,
    /// Option maturity $T > 0$ in years (e.g., `1.0`).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_carr_pelts_convexity_free_implied_volatility_surface`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrPeltsConvexityFreeVolMetrics<S: Real> {
    /// Hyperbolic smile multiplier h(z).
    pub convex_potential_multiplier: S,
    /// Scenario total variance τ h(z)². Check the density margin separately.
    pub no_arbitrage_total_variance: S,
    /// Carr–Pelts annualized implied volatility $\sigma_{\text{CP}}(k, T) = \sqrt{w(k, T)/T}$.
    pub carr_pelts_implied_volatility: S,
    /// Signed Durrleman density factor. Negative values imply butterfly arbitrage.
    pub butterfly_positivity_margin: S,
}

/// Hyperbolic smile scenario with skew and curvature weights 0.35 and
/// 0.45. Reports the local density factor at fixed ATM clock. The name
/// is historical and conveys no global butterfly or calendar guarantee.
#[inline]
pub fn evaluate_carr_pelts_convexity_free_implied_volatility_surface<S: Real>(
    spec: &CarrPeltsConvexityFreeVolSpec<S>,
) -> CarrPeltsConvexityFreeVolMetrics<S> {
    let tau = spec.atm_total_variance_clock;
    let z = spec.standardized_moneyness_z;
    let alpha = spec.left_tail_asymmetry_alpha.max_val(S::zero());
    let nu = spec.wing_convexity_nu.max_val(S::zero());
    let t = spec.maturity_years;

    let a = ql_math::scaled_math::hypot(S::one(), z * 0.5);
    let r = nu * z;
    let b = (S::one() + r * z).sqrt();
    let skew = alpha * 0.35;
    let h_z = S::one() - skew * (z / a) + (r / (b + 1.)) * z * 0.45;
    let dh = r / b * 0.45 - skew / a / a / a;
    let d2h = nu / b / b / b * 0.45 + skew * 0.75 * (z / a) / a / a / a / a;
    let clock = variance_root(tau);
    let width = clock * h_z;
    let tot_var = width * width;
    let imp_vol = width.abs() / t.sqrt();
    let wp = width * dh * 2.;
    let wpp = (dh * dh + h_z * d2h) * 2.;
    let bfly_margin = crate::surface::durrleman_terms(clock * z, tot_var, wp, wpp).1;

    CarrPeltsConvexityFreeVolMetrics {
        convex_potential_multiplier: h_z,
        no_arbitrage_total_variance: tot_var,
        carr_pelts_implied_volatility: imp_vol,
        butterfly_positivity_margin: bfly_margin,
    }
}

/// Input specification for the Keller-Ressel & Muhle-Karbe (2013) asymptotic and
/// saddlepoint option pricing on realized variance (`evaluate_keller_ressel_muhle_karbe_variance_option_asymptotics`).
///
/// Reference: Keller-Ressel, M., & Muhle-Karbe, J. (2013), "Asymptotic and exact pricing of
/// options on variance," *Finance and Stochastics* 17(1), 107–145.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KellerResselMuhleKarbeVarianceOptionSpec<S: Real> {
    /// Expected integrated realized variance $\mathbb{E}\[V_T\] > 0$ (e.g., `0.046`).
    pub expected_integrated_variance: S,
    /// Variance option strike $K_V > 0$ (e.g., `0.052`).
    pub variance_strike: S,
    /// Volatility of variance parameter $\eta_V > 0$ driving Laplace cumulant convexity (e.g., `0.38`).
    pub vol_of_variance_eta: S,
    /// Variance mean-reversion speed $\kappa_V > 0$ (e.g., `1.85`).
    pub variance_mean_reversion: S,
    /// Option maturity $T > 0$ in years (e.g., `0.50`).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_keller_ressel_muhle_karbe_variance_option_asymptotics`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KellerResselMuhleKarbeVarianceOptionMetrics<S: Real> {
    /// Integrated variance standard deviation $\Sigma_V(T)$ from affine cumulant generating function.
    pub integrated_variance_std: S,
    /// Saddlepoint right-tail skewness correction for integrated variance.
    pub laplace_cumulant_skewness: S,
    /// Keller-Ressel & Muhle-Karbe variance call option price (in variance points $\times 100$).
    pub variance_call_price_pts: S,
    /// Implied volatility of realized variance (annualized decimal).
    pub implied_variance_volatility: S,
}

/// Constant-mean CIR scenario fitted to the integrated mean M by setting
/// V₀ = θ = M/T. Reports the first three moments of the continuous integral.
/// The call uses a matched lognormal law with annualized Black volatility.
/// These assumptions do not identify a general variance law from M.
#[inline]
pub fn evaluate_keller_ressel_muhle_karbe_variance_option_asymptotics<S: Real>(
    spec: &KellerResselMuhleKarbeVarianceOptionSpec<S>,
) -> KellerResselMuhleKarbeVarianceOptionMetrics<S> {
    let ev = spec.expected_integrated_variance.max_val(S::zero());
    let eta = spec.vol_of_variance_eta.max_val(S::zero());
    let kap = spec.variance_mean_reversion.max_val(S::zero());
    let t = spec.maturity_years.max_val(S::zero());
    let (sig_v, skew_v) = dispersion::integrated_cir(ev, eta, kap, t);
    let (call_pts, width) = variance_option(ev, sig_v, spec.variance_strike);
    let imp_vvol = exposure_ratio(width, variance_root(t));

    KellerResselMuhleKarbeVarianceOptionMetrics {
        integrated_variance_std: sig_v,
        laplace_cumulant_skewness: skew_v,
        variance_call_price_pts: call_pts,
        implied_variance_volatility: imp_vvol,
    }
}

/// Input specification for the Jacquier & Roome (2015) forward-start implied
/// volatility smile asymptotics model (`evaluate_jacquier_roome_forward_start_implied_vol_asymptotics`).
///
/// Reference: Jacquier, A., & Roome, P. (2015), "Asymptotics of forward implied volatility,"
/// *SIAM Journal on Financial Mathematics* 6(1), 307–351.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JacquierRoomeForwardSmileSpec<S: Real> {
    /// Forward-start fixing date $t_f > 0$ in years (e.g., `1.0`).
    pub forward_start_date_years: S,
    /// Forward option remaining tenor $\tau > 0$ after $t_f$ in years (e.g., `0.25`).
    pub forward_tenor_years: S,
    /// Long-run variance level $\theta_V > 0$ (e.g., `0.044`).
    pub long_run_variance_theta: S,
    /// Volatility-of-variance parameter $\xi_V > 0$ (e.g., `0.42`).
    pub vol_of_variance_xi: S,
    /// Spot-variance correlation $\rho \in (-0.98, 0.98)$ (e.g., `-0.68`).
    pub spot_vol_correlation_rho: S,
    /// Forward log-strike $k_f = \ln(K / S_{t_f})$ (e.g., `-0.08`).
    pub forward_log_moneyness: S,
}

/// Output metrics for [`evaluate_jacquier_roome_forward_start_implied_vol_asymptotics`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JacquierRoomeForwardSmileMetrics<S: Real> {
    /// Forward-start ATM implied volatility $\sigma_{\text{fwd,ATM}}(t_f, \tau)$.
    pub forward_atm_implied_volatility: S,
    /// Forward smile skew slope $\partial_k \sigma_{\text{fwd}}$ attenuated by pre-fixing variance dispersion.
    pub forward_smile_skew_slope: S,
    /// Fourth-order forward smile curvature (volga) amplified by Bessel/CIR pre-fixing variance tail.
    pub forward_smile_curvature: S,
    /// Reconstructed Jacquier–Roome forward-start implied volatility $\sigma_{\text{fwd}}(k_f; t_f, \tau)$.
    pub forward_start_implied_volatility: S,
}

/// Local quadratic forward-smile proxy. Uses variance response speed 1.5
/// and fixed skew and curvature adjustments 0.35 and 1.8. The expansion
/// is intended near the money, away from the zero-tenor wing singularity.
#[inline]
pub fn evaluate_jacquier_roome_forward_start_implied_vol_asymptotics<S: Real>(
    spec: &JacquierRoomeForwardSmileSpec<S>,
) -> JacquierRoomeForwardSmileMetrics<S> {
    let tf = spec.forward_start_date_years.max_val(S::zero());
    let tau = spec.forward_tenor_years;
    let th = spec.long_run_variance_theta;
    let xi = spec.vol_of_variance_xi.max_val(S::zero());
    let rho = spec
        .spot_vol_correlation_rho
        .max_val(-S::one())
        .min_val(S::one());
    let kf = spec.forward_log_moneyness;
    let root = th.sqrt();
    let relative = xi / root;
    let response = -(tf * -1.5).exp_m1() / 1.5;
    let fwd_atm = root * (S::one() - relative * relative * response * 0.125);
    let spot_skew = rho * relative * 0.25;
    let fwd_skew = spot_skew / (S::one() + tf * 0.35 / tau.sqrt());
    let fwd_curv = relative * relative / root / 12.
        * (S::from_f64(2.) - rho * rho * 3. + (tf / (tf + tau)) * 1.8);
    let fwd_iv = fwd_atm + fwd_skew * kf + fwd_curv * 0.5 * kf * kf;

    JacquierRoomeForwardSmileMetrics {
        forward_atm_implied_volatility: fwd_atm,
        forward_smile_skew_slope: fwd_skew,
        forward_smile_curvature: fwd_curv,
        forward_start_implied_volatility: fwd_iv,
    }
}

/// Configuration for the Howison, Rafailidis & Rasmussen (2004, *Applied Mathematical Finance*,
/// 11(4), 333–369) similarity-reduced PDE and asymptotic moment expansion for discrete volatility
/// and variance swaps (`evaluate_howison_rafailidis_rasmussen_volatility_derivatives_pde`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HowisonRafailidisRasmussenVolDerivSpec<S> {
    /// Current instantaneous volatility $\sigma_0$ (e.g., 0.21).
    pub initial_instantaneous_volatility: S,
    /// Long-run mean-reverting volatility level $\bar{\sigma}$ (e.g., 0.23).
    pub long_run_mean_volatility: S,
    /// Volatility mean-reversion speed $\kappa_\sigma$ (e.g., 2.2).
    pub volatility_mean_reversion_speed: S,
    /// Volatility-of-volatility $\nu_\sigma$ (e.g., 0.36).
    pub volatility_of_volatility: S,
    /// Discrete sampling interval $\Delta t$ (years, e.g., 0.004).
    pub discrete_sampling_interval_years: S,
}

/// Output metrics for [`evaluate_howison_rafailidis_rasmussen_volatility_derivatives_pde`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HowisonRafailidisRasmussenVolDerivMetrics<S> {
    /// Continuous-sampling fair variance swap strike $K_{\text{var}}^{\text{cont}}$.
    pub continuous_variance_swap_strike: S,
    /// Discrete-sampling PDE boundary layer correction $\Delta K_{\text{var}}^{\text{disc}}$.
    pub discrete_sampling_variance_correction: S,
    /// Fair volatility swap strike $K_{\text{vol}}$ after Jensen convexity adjustment.
    pub fair_volatility_swap_strike: S,
    /// Volatility-vs-variance convexity wedge $\sqrt{K_{\text{var}}} - K_{\text{vol}}$.
    pub volatility_convexity_wedge: S,
}

/// One year of OU volatility with independent price and volatility shocks,
/// zero carry and log returns. The first-order sampling correction to the
/// mean is Δt E[∫σ⁴]/4 and the leading conditional sampling variance is
/// 2Δt E[∫σ⁴]. Apply the second-order square-root expansion for volatility.
/// The approximation omits higher sampling terms and bias covariances.
#[inline]
pub fn evaluate_howison_rafailidis_rasmussen_volatility_derivatives_pde<S: Real>(
    spec: &HowisonRafailidisRasmussenVolDerivSpec<S>,
) -> HowisonRafailidisRasmussenVolDerivMetrics<S> {
    let sig0 = spec.initial_instantaneous_volatility.max_val(S::zero());
    let sig_bar = spec.long_run_mean_volatility.max_val(S::zero());
    let kap = spec.volatility_mean_reversion_speed.max_val(S::zero());
    let nu = spec.volatility_of_volatility.max_val(S::zero());
    let dt = spec.discrete_sampling_interval_years.max_val(S::zero());
    let [k_var_cont, dispersion, fourth] = dispersion::ou_vol(sig0, sig_bar, kap, nu);
    let disc_corr = dt * fourth * 0.25;
    let (_, k_vol, jensen_wedge) = volatility_swap_approximation(
        k_var_cont + disc_corr,
        dispersion + dt * fourth * 2.,
        S::zero(),
    );

    HowisonRafailidisRasmussenVolDerivMetrics {
        continuous_variance_swap_strike: k_var_cont,
        discrete_sampling_variance_correction: disc_corr,
        fair_volatility_swap_strike: k_vol,
        volatility_convexity_wedge: jensen_wedge,
    }
}

/// Configuration for the Swishchuk (2004, *Stochastic Analysis and Applications*, 22(4), 853–873)
/// Markov-modulated Heston stochastic volatility variance and volatility swap pricing model
/// (`evaluate_swishchuk_markov_modulated_stochastic_vol_variance_swap`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SwishchukMarkovModulatedVarswapSpec<S> {
    /// Initial instantaneous variance $V_0$ (e.g., 0.042).
    pub initial_instantaneous_variance: S,
    /// Calm-regime long-run variance $\theta_1$ (e.g., 0.032).
    pub calm_regime_long_run_variance: S,
    /// Stressed-regime long-run variance $\theta_2$ (e.g., 0.095).
    pub stressed_regime_long_run_variance: S,
    /// Markov generator transition rate from calm to stressed $\lambda_{12}$ (e.g., 0.85).
    pub calm_to_stressed_transition_rate: S,
    /// Variance mean-reversion speed $\kappa_V$ (e.g., 2.40).
    pub variance_mean_reversion_speed: S,
    /// Vol-of-variance parameter $\xi_V$ (e.g., 0.38).
    pub vol_of_variance: S,
}

/// Output metrics for [`evaluate_swishchuk_markov_modulated_stochastic_vol_variance_swap`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SwishchukMarkovModulatedVarswapMetrics<S> {
    /// Stationary Markov-modulated ergodic variance $\bar{\theta}_{\text{MM}}$.
    pub stationary_ergodic_variance: S,
    /// Fair 1-year Markov-modulated variance swap strike $K_{\text{var}}$.
    pub fair_variance_swap_strike: S,
    /// Brockhaus–Long–Swishchuk second-order volatility swap convexity correction.
    pub volatility_swap_convexity_correction: S,
    /// Fair 1-year Markov-modulated volatility swap strike $K_{\text{vol}}$.
    pub fair_volatility_swap_strike: S,
}

/// Evaluates the Swishchuk (2004) inhomogeneous Markov-modulated stochastic volatility model for
/// variance and volatility swaps, where the mean-reversion target $\theta(x_t)$ switches between
/// calm and stressed regimes. The chain starts in its stationary distribution,
/// switches back to calm at rate 1.8, and is independent of the CIR driver.
/// The volatility strike uses a second-order Taylor correction.
#[inline]
pub fn evaluate_swishchuk_markov_modulated_stochastic_vol_variance_swap<S: Real>(
    spec: &SwishchukMarkovModulatedVarswapSpec<S>,
) -> SwishchukMarkovModulatedVarswapMetrics<S> {
    let v0 = spec.initial_instantaneous_variance;
    let th1 = spec.calm_regime_long_run_variance;
    let th2 = spec.stressed_regime_long_run_variance;
    let l12 = spec.calm_to_stressed_transition_rate;
    let kap = spec.variance_mean_reversion_speed;
    let l21 = S::from_f64(1.8);
    let total = l12 + l21;
    let p = l12 / total;
    let q = l21 / total;
    let th_erg = q * th1 + p * th2;
    let k_var = ql_math::ou_moments::mean_reverting_average(v0, th_erg, kap);
    let spread = th2 - th1;
    let switching = spread * spread * dispersion::switching_target(kap, total, p, q, S::zero());
    let diffusion = ql_math::ou_moments::variance_of_cir_average(
        v0,
        kap,
        th_erg,
        spec.vol_of_variance,
        S::one(),
    );
    let (_, k_vol, conv_corr) =
        volatility_swap_approximation(k_var, diffusion + switching, S::zero());
    SwishchukMarkovModulatedVarswapMetrics {
        stationary_ergodic_variance: th_erg,
        fair_variance_swap_strike: k_var,
        volatility_swap_convexity_correction: conv_corr,
        fair_volatility_swap_strike: k_vol,
    }
}

/// Input specification for [`evaluate_elliott_siu_chan_regime_switching_heston_volatility_swap`].
///
/// Reference: Elliott, R. J., Siu, T. K., & Chan, L. (2007), "Pricing Volatility Swaps
/// Under Heston's Stochastic Volatility Model with Regime Switching",
/// *Applied Mathematical Finance*, 14(1), 41–62.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElliottSiuChanRegimeHestonVolSwapSpec<S: Real> {
    /// Instantaneous initial variance $v_0 > 0$.
    pub initial_variance: S,
    /// Calm-regime long-run variance level $\theta_1 > 0$.
    pub calm_regime_theta: S,
    /// Stressed-regime long-run variance level $\theta_2 > \theta_1$.
    pub stressed_regime_theta: S,
    /// Continuous-time transition intensity from calm to stressed $\lambda_{12} > 0$.
    pub transition_rate_calm_to_stressed: S,
    /// Continuous-time transition intensity from stressed to calm $\lambda_{21} > 0$.
    pub transition_rate_stressed_to_calm: S,
    /// Dimensionless mean-reversion speed κT for the one-year scenario.
    pub mean_reversion_vol_of_vol_scale: S,
}

/// Output metrics for [`evaluate_elliott_siu_chan_regime_switching_heston_volatility_swap`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElliottSiuChanRegimeHestonVolSwapMetrics<S: Real> {
    /// Expected integrated variance strike $K_{\text{var}} = \mathbb{E}[\bar{V}_T]$.
    pub regime_switching_variance_swap_strike: S,
    /// Laplace/Brockhaus–Long convexity correction $\frac{\operatorname{Var}(\bar{V}_T)}{8 K_{\text{var}}^{3/2}}$.
    pub volatility_convexity_correction: S,
    /// Fair regime-switching Heston volatility swap strike $K_{\text{vol}}$.
    pub fair_volatility_swap_strike: S,
    /// Expected occupation fraction in the stressed regime over $[0, T]$.
    pub stressed_regime_occupation_weight: S,
}

/// One-year two-state target scenario. The initial stressed probability
/// is 65% of its stationary value. Start calm if both rates vanish.
/// Weight the Markov mean and covariance by the OU response. Since no
/// separate diffusion parameter is supplied, retain the variance proxy
/// 0.18 K²/(1+κT) in the second-order volatility estimate.
#[inline]
pub fn evaluate_elliott_siu_chan_regime_switching_heston_volatility_swap<S: Real>(
    spec: &ElliottSiuChanRegimeHestonVolSwapSpec<S>,
) -> ElliottSiuChanRegimeHestonVolSwapMetrics<S> {
    use ql_math::ou_moments::{decay_ratio, mean_reverting_average};
    let v0 = spec.initial_variance.max_val(S::zero());
    let th1 = spec.calm_regime_theta.max_val(S::zero());
    let th2 = spec.stressed_regime_theta.max_val(S::zero());
    let l12 = spec.transition_rate_calm_to_stressed.max_val(S::zero());
    let l21 = spec.transition_rate_stressed_to_calm.max_val(S::zero());
    let k = spec.mean_reversion_vol_of_vol_scale.max_val(S::zero());
    let lambda = l12 + l21;
    let (p, q) = if lambda.val() == 0. {
        (S::zero(), S::one())
    } else {
        (l12 / lambda, l21 / lambda)
    };
    let deficit = p * 0.35;
    let occ_2 = p - deficit * decay_ratio(lambda);
    let spread = th2 - th1;
    let k_var = mean_reverting_average(v0, q * th1 + p * th2, k)
        - deficit * spread * dispersion::target_loading(k, lambda);
    let switching = spread * spread * dispersion::switching_target(k, lambda, p, q, deficit);
    let diffusion = k_var * k_var * 0.18 / (S::one() + k);
    let (_, k_vol, conv_corr) =
        volatility_swap_approximation(k_var, diffusion + switching, S::zero());

    ElliottSiuChanRegimeHestonVolSwapMetrics {
        regime_switching_variance_swap_strike: k_var,
        volatility_convexity_correction: conv_corr,
        fair_volatility_swap_strike: k_vol,
        stressed_regime_occupation_weight: occ_2,
    }
}

/// Input specification for [`evaluate_bernard_cui_discrete_sampling_variance_swap_asymptotics`].
///
/// Reference: Bernard, C., & Cui, Z. (2014), "Prices and Asymptotics for Discrete Variance Swaps",
/// *Applied Mathematical Finance*, 21(2), 140–173.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BernardCuiDiscreteVarianceSwapSpec<S: Real> {
    /// Continuous-sampling fair variance swap strike $K_{\text{var}}^{\text{cont}} > 0$.
    pub continuous_variance_swap_strike: S,
    /// Initial instantaneous variance $v_0 > 0$.
    pub initial_instantaneous_variance: S,
    /// Volatility-of-variance parameter $\xi > 0$.
    pub vol_of_variance_xi: S,
    /// Spot-volatility leverage correlation $\rho \in (-1, 1)$.
    pub spot_vol_correlation_rho: S,
    /// Number of discrete monitoring dates $N_{\text{obs}} \ge 4$.
    pub discrete_observation_count: S,
    /// Risk-free drift rate $r$ (annualized).
    pub risk_free_rate: S,
}

/// Output metrics for [`evaluate_bernard_cui_discrete_sampling_variance_swap_asymptotics`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BernardCuiDiscreteVarianceSwapMetrics<S: Real> {
    /// Leading-order $O(1/N)$ discrete-sampling correction $\Delta_1 / N$.
    pub first_order_discretization_correction: S,
    /// Second-order $O(1/N^2)$ discrete-sampling correction $\Delta_2 / N^2$.
    pub second_order_discretization_correction: S,
    /// Fair discretely sampled variance swap strike $K_{\text{var}}^{(N)}$.
    pub discrete_variance_swap_strike: S,
    /// Fair discrete variance swap strike in volatility points $\sqrt{K_{\text{var}}^{(N)}} \times 100$.
    pub discrete_variance_swap_vol_points: S,
}

/// One-year Heston scenario for equally spaced log returns. The mean K
/// and initial variance alone do not identify the process. Use κ = 2,
/// increasing it to V₀/K when greater to keep the fitted target nonnegative.
/// The first coefficient follows Bernard–Cui, Proposition 6.1. The second
/// follows by expanding the interval variance and return covariance one
/// step further. The truncated series is intended for large N.
#[inline]
pub fn evaluate_bernard_cui_discrete_sampling_variance_swap_asymptotics<S: Real>(
    spec: &BernardCuiDiscreteVarianceSwapSpec<S>,
) -> BernardCuiDiscreteVarianceSwapMetrics<S> {
    use ql_math::ou_moments::decay_ratio;
    let k_cont = spec.continuous_variance_swap_strike.max_val(S::zero());
    let v0 = spec.initial_instantaneous_variance.max_val(S::zero());
    let xi = spec.vol_of_variance_xi.max_val(S::zero());
    let rho = spec
        .spot_vol_correlation_rho
        .max_val(-S::one())
        .min_val(S::one());
    let n = spec.discrete_observation_count.max_val(S::from_f64(4.));
    let rate = spec.risk_free_rate;
    let adapt = v0.val() > 2. * k_cont.val();
    let k = if adapt { v0 / k_cont } else { S::from_f64(2.) };
    let a = decay_ratio(k);
    let b = decay_ratio(k * 2.);
    let target = if adapt {
        k_cont * (-k).exp()
    } else {
        k_cont - v0 * a
    };
    let theta = target / (S::one() - a);

    // Time-averaged second moment minus K², including movement of the mean.
    let spread = v0 - theta;
    let variance = spread * spread * (b - a * a)
        + xi * xi / k * (v0 * (a - b) + theta * (S::one() - a * 2. + b) * 0.5);
    let drift = rate - k_cont * 0.5;
    let c1 = drift * drift + variance * 0.25 - rho * xi * k_cont * 0.5;
    // The interval average loses ξ²K/(6N) of its second moment.
    // The return covariance loses ρξκ(θ+K)/(12N).
    let c2 = rho * xi * k * (theta + k_cont) / 12. - xi * xi * k_cont / 24.;
    let delta_1 = c1 / n;
    let delta_2 = c2 / n / n;
    let k_disc = k_cont + delta_1 + delta_2;
    let vol_pts = variance_root(k_disc) * 100.;

    BernardCuiDiscreteVarianceSwapMetrics {
        first_order_discretization_correction: delta_1,
        second_order_discretization_correction: delta_2,
        discrete_variance_swap_strike: k_disc,
        discrete_variance_swap_vol_points: vol_pts,
    }
}

/// Input specification for the Itkin & Carr (2010) generalized power quadratic-variation swap
/// pricing model under Lévy processes (`evaluate_itkin_carr_generalized_power_levy_variance_swap`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ItkinCarrGeneralizedPowerVarswapSpec<S: Real> {
    /// Continuous diffusive variance rate ($\sigma^2 > 0$).
    pub diffusive_variance_rate: S,
    /// Lévy jump arrival intensity ($\lambda_J > 0$).
    pub jump_arrival_intensity: S,
    /// Mean squared jump size ($\nu_2 = \mathbb{E}[J^2] > 0$).
    pub mean_squared_jump_size: S,
    /// Fourth jump moment ($\nu_4 = \mathbb{E}[J^4] > 0$).
    pub fourth_jump_moment: S,
    /// Power exponent applied to realized quadratic variation ($p > 0$, e.g., $p = 0.5$ for vol swap).
    pub variation_power_exponent: S,
    /// Swap maturity in years ($T > 0$).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_itkin_carr_generalized_power_levy_variance_swap`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ItkinCarrGeneralizedPowerVarswapMetrics<S: Real> {
    /// Expected annualized quadratic variation ($\kappa_1 / T = \sigma^2 + \lambda_J \nu_2$).
    pub expected_annualized_quadratic_variation: S,
    /// Variance of realized quadratic variation over $[0, T]$ ($\kappa_2 = \lambda_J \nu_4 T$).
    pub quadratic_variation_variance: S,
    /// Second-order estimate of the generalized power-variation strike $\mathbb{E}[(\mathrm{QV}_T / T)^p]$.
    pub fair_power_variation_strike: S,
    /// Jensen / Lévy jump convexity adjustment $\mathbb{E}[(\mathrm{QV}_T / T)^p] - (\mathbb{E}[\mathrm{QV}_T / T])^p$.
    pub power_convexity_adjustment: S,
}

/// Evaluates the Itkin & Carr (2010) generalized power quadratic-variation swap strike under
/// Lévy jump processes via cumulant Taylor expansion (*Applied Mathematical Finance* 17(2), 167-196).
#[inline]
pub fn evaluate_itkin_carr_generalized_power_levy_variance_swap<S: Real>(
    spec: &ItkinCarrGeneralizedPowerVarswapSpec<S>,
) -> ItkinCarrGeneralizedPowerVarswapMetrics<S> {
    let lam = spec.jump_arrival_intensity;
    let p = spec.variation_power_exponent;
    let t = spec.maturity_years;
    let expected_annualized_quadratic_variation =
        spec.diffusive_variance_rate + lam * spec.mean_squared_jump_size;
    let fourth = lam * spec.fourth_jump_moment;
    let quadratic_variation_variance = fourth * t;
    let mean = expected_annualized_quadratic_variation;
    let (fair_power_variation_strike, power_convexity_adjustment) =
        if mean.val() == 0. && fourth.val() == 0. {
            (S::zero(), S::zero())
        } else {
            let base = mean.pow(p);
            let adjustment = p * (p - S::one()) * 0.5 * (base / mean) * (fourth / mean) / t;
            (base + adjustment, adjustment)
        };
    ItkinCarrGeneralizedPowerVarswapMetrics {
        expected_annualized_quadratic_variation,
        quadratic_variation_variance,
        fair_power_variation_strike,
        power_convexity_adjustment,
    }
}

/// Input specification for the Cui, Kirkby & Nguyen (2017) general stochastic volatility with
/// jumps discrete-sampled variance swap model
/// (`evaluate_cui_kirkby_nguyen_general_stochastic_vol_discrete_varswap`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CuiKirkbyNguyenDiscreteVarswapSpec<S: Real> {
    /// Initial instantaneous variance ($v_0 > 0$).
    pub initial_variance: S,
    /// Long-run mean variance ($\theta > 0$).
    pub long_run_variance: S,
    /// Variance mean-reversion speed ($\kappa > 0$).
    pub mean_reversion_speed: S,
    /// Vol-of-variance ($\xi > 0$).
    pub vol_of_variance: S,
    /// Number of discrete monitoring periods ($N \ge 4$).
    pub monitoring_periods_n: S,
    /// Swap maturity in years ($T > 0$).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_cui_kirkby_nguyen_general_stochastic_vol_discrete_varswap`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CuiKirkbyNguyenDiscreteVarswapMetrics<S: Real> {
    /// Continuous-sampling fair variance swap strike $K_{\text{cont}}$.
    pub continuous_variance_strike: S,
    /// Discrete-sampling fair variance swap strike $K_{\text{disc}}(N)$.
    pub discrete_variance_strike: S,
    /// Discretization wedge $K_{\text{disc}}(N) - K_{\text{cont}}$ in variance points ($\times 10^4$).
    pub discretization_wedge_var_bps: S,
    /// Discrete volatility estimate, or NaN if the Taylor strike is negative.
    pub discrete_volatility_strike: S,
}

/// Exact squared-log-return strike for the square-root variance scenario,
/// with 4% carry and zero leverage. The volatility quote uses a second-order
/// Taylor estimate with approximate sampling dispersion. A negative estimate
/// is outside the expansion's range and leaves the variance strikes intact.
#[inline]
pub fn evaluate_cui_kirkby_nguyen_general_stochastic_vol_discrete_varswap<S: Real>(
    spec: &CuiKirkbyNguyenDiscreteVarswapSpec<S>,
) -> CuiKirkbyNguyenDiscreteVarswapMetrics<S> {
    let n = spec.monitoring_periods_n;
    let t = spec.maturity_years;
    let dt = t / n;
    let r = S::from_f64(0.04);
    let s = ZhuLianDiscreteVarswapSpec {
        initial_variance: spec.initial_variance,
        long_run_variance: spec.long_run_variance,
        mean_reversion_speed: spec.mean_reversion_speed,
        vol_of_var: spec.vol_of_variance,
        spot_var_correlation: S::zero(),
        sampling_step_years: dt,
        maturity_years: t,
    };
    let (cont, wedge, step_var) = sampling::heston_sampling(&s, r);
    let disc = cont + wedge;
    // Continuous CIR dispersion plus the leading conditional Gaussian
    // sampling noise. Evaluate its drift correction at the mean variance.
    let drift = r - cont * 0.5;
    let dispersion = ql_math::ou_moments::variance_of_cir_average(
        s.initial_variance,
        s.mean_reversion_speed,
        s.long_run_variance,
        s.vol_of_var,
        t,
    ) + (cont * cont + step_var + drift * drift * cont * dt * 2.) * 2. / n;
    let (_, vol, _) = volatility_swap_approximation(disc, dispersion, S::zero());
    CuiKirkbyNguyenDiscreteVarswapMetrics {
        continuous_variance_strike: cont,
        discrete_variance_strike: disc,
        discretization_wedge_var_bps: wedge * 10_000.,
        discrete_volatility_strike: if vol.val() < 0. {
            S::from_f64(f64::NAN)
        } else {
            vol
        },
    }
}

/// Bergomi forward variance specification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BergomiForwardVarianceSpec<S: Real = f64> {
    pub spot_variance: S,
    pub long_run_variance: S,
    pub mean_reversion: S,
    pub vol_of_vol: S,
    pub correlation: S,
    pub expiry: S,
}
impl<S: Real> BergomiForwardVarianceSpec<S> {
    pub fn validate(&self) -> Result<(), &'static str> {
        let values = [
            self.spot_variance,
            self.long_run_variance,
            self.mean_reversion,
            self.vol_of_vol,
            self.correlation,
            self.expiry,
        ];
        if values.iter().any(|x| !x.all_lanes_finite()) {
            return Err("non-finite parameter");
        }
        if self.spot_variance.val() < 0.
            || self.long_run_variance.val() < 0.
            || self.mean_reversion.val() < 0.
            || self.vol_of_vol.val() < 0.
            || self.expiry.val() < 0.
            || self.correlation.val().abs() > 1.
        {
            return Err("invalid forward variance parameters");
        }
        Ok(())
    }
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BergomiForwardVarianceMetrics<S: Real = f64> {
    pub forward_variance: S,
    pub forward_volatility: S,
    /// Correlation loading proxy, separate from the variance expectation.
    pub skew_loading: S,
    /// Expected cumulative variance from time zero to expiry.
    pub term_variance: S,
}
/// Exponentially mean-reverting initial forward variance curve and its integral.
/// See Gatheral and Keller-Ressel, Affine Forward Variance Models, Example 2.10.
#[inline]
pub fn evaluate_bergomi_forward_variance<S: Real>(
    spec: &BergomiForwardVarianceSpec<S>,
) -> BergomiForwardVarianceMetrics<S> {
    use ql_math::scaled_math::mul_ratio;
    let (v, theta) = (spec.spot_variance, spec.long_run_variance);
    let (k, t) = (spec.mean_reversion, spec.expiry);
    let x = k * t;
    let [forward_variance, term_variance, _] = exponential_variance(v, theta, k, t, x);
    let forward_volatility =
        if forward_variance.val() < f64::MIN_POSITIVE && v.val() > 0. && x.val() > 600. {
            // The volatility can remain representable after variance underflows.
            let root = decayed_product(v.sqrt(), S::one(), x * 0.5);
            ql_math::scaled_math::hypot(root, variance_root(theta))
        } else {
            variance_root(forward_variance)
        };
    let skew_loading = if x.val().is_infinite() {
        mul_ratio(spec.vol_of_vol / k, spec.correlation, t)
    } else {
        mul_ratio(spec.vol_of_vol, spec.correlation, S::one() + x)
    };
    BergomiForwardVarianceMetrics {
        forward_variance,
        forward_volatility,
        skew_loading,
        term_variance,
    }
}
