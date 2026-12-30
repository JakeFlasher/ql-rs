//! Standalone pricing and scenario reports. The scalar liquidity and
//! monetary-policy scenarios are reduced forms. Fixed coefficients are
//! illustrative assumptions unless an input or a source specifies them.
//! Rate inputs are annual decimals unless a field specifies basis points.
//! A zero spread has zero attributed shares. Invalid scales specified
//! as strictly positive leave dependent outputs unavailable (`NaN`).

use ql_ad::{Real, ScaledJetCoeff};
use ql_math::scaled_math::{forward_gap, log_ratio, mul_ratio};
use ql_vol::{bachelier_price, black_scholes_delta, black76_price, black76_price_with_difference};

use ql_math::ou_moments::{
    decay_moment2, decay_ratio, exponential_b, integrated_b_product, integrated_decay_square,
    mean_reverting_average, mean_reverting_weights,
};

fn positive_scale<T: Real>(x: T) -> T {
    if x.val() > 0. && x.all_lanes_finite() {
        x
    } else {
        T::from_f64(f64::NAN)
    }
}

fn fraction<T: Real>(x: T) -> T {
    x.max_val(T::zero()).min_val(T::one())
}

// A zero basis has no attributable spread.
fn spread_share<T: Real>(part: T, total: T) -> T {
    if total.val() == 0. {
        T::zero()
    } else {
        part / total
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct AdbRbiNdirsAssetSwapSpec<T: Real = f64> {
    /// Increasing payment times in years, also used as relative shock horizons.
    pub payment_tenors: Vec<T>,
    pub onshore_forward_rates: Vec<T>,
    pub usd_ois_discount_factors: Vec<T>,
    /// Relative annual volatility of the local floating rate.
    pub local_rate_vol: T,
    /// Relative annual volatility of FX quoted as local currency per USD.
    pub ndf_fx_vol: T,
    pub rate_fx_corr: T,
    pub sovereign_bond_yield: T,
    pub usd_sofr_yield: T,
    /// Signed spread received over USD SOFR in the cross-currency swap.
    pub ndf_ccs_basis_spread: T,
    pub withholding_tax_rate: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdbRbiNdirsAssetSwapReport<T: Real = f64> {
    pub onshore_par_irs_rate: T,
    pub offshore_par_ndirs_rate: T,
    pub ndirs_quanto_convexity_bps: T,
    pub after_tax_sovereign_yield: T,
    pub fx_hedged_usd_asset_swap_yield: T,
    pub usd_asset_swap_pickup_bps: T,
}
/// USD-settled local IRS scenario over the common prefix of the payment arrays.
/// Assume the same expected USD conversion factor at each payment. With
/// joint lognormal shocks to the local forward and local/USD quote X,
/// both legs convert by 1/X. The normalized floating expectation is
/// `E[L/X]/E[1/X] = F exp(-rho * sigma_L * sigma_X * t)`.
/// For a positive matched annuity, pay the offshore fixed rate and
/// receive USD SOFR plus basis. The bond coupon is net of withholding.
pub fn evaluate_adb_rbi_ndirs_and_asset_swap_basis<T: Real>(
    s: &AdbRbiNdirsAssetSwapSpec<T>,
) -> AdbRbiNdirsAssetSwapReport<T> {
    let mut w = T::zero();
    let mut on = T::zero();
    let mut off = T::zero();
    let mut adjustment = T::zero();
    let cov = s.rate_fx_corr * s.local_rate_vol * s.ndf_fx_vol;
    let payments = s
        .payment_tenors
        .iter()
        .zip(&s.onshore_forward_rates)
        .zip(&s.usd_ois_discount_factors);
    let scale = payments
        .clone()
        .map(|(_, df)| df.val().abs())
        .fold(0., f64::max);
    let scale = if scale == 0. { 1. } else { scale };
    let mut previous = T::zero();
    for ((&time, &rate), &df) in payments {
        let weight = (time - previous).max_val(T::zero()) * (df / scale);
        previous = time;
        let cash = weight * rate;
        let log_adjustment = -cov * time;
        w += weight;
        on += cash;
        off += cash * log_adjustment.exp();
        adjustment += cash * log_adjustment.exp_m1();
    }
    let annuity = positive_scale(w);
    let after_tax_yield = s.sovereign_bond_yield * (T::one() - s.withholding_tax_rate);
    let onshore = on / annuity;
    let quanto = adjustment / annuity;
    let pickup = (after_tax_yield - onshore) + (s.ndf_ccs_basis_spread - quanto);
    AdbRbiNdirsAssetSwapReport {
        onshore_par_irs_rate: onshore,
        offshore_par_ndirs_rate: off / annuity,
        ndirs_quanto_convexity_bps: quanto * 1e4,
        after_tax_sovereign_yield: after_tax_yield,
        fx_hedged_usd_asset_swap_yield: s.usd_sofr_yield + pickup,
        usd_asset_swap_pickup_bps: pickup * T::from_f64(1e4),
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TuckmanRepoSpecialnessBasisSpec<T: Real = f64> {
    /// Positive on-the-run dirty price per 100 face.
    pub otr_dirty_price: T,
    pub otr_yield: T,
    pub oftr_yield: T,
    /// Strictly positive duration for converting repo PV to yield.
    pub modified_duration: T,
    pub gc_repo_rate: T,
    pub special_repo_rate: T,
    pub specialness_horizon_years: T,
    /// Haircut on each leg, between zero and one inclusive.
    pub repo_haircut_fraction: T,
    pub equity_funding_rate: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TuckmanRepoSpecialnessBasisReport<T: Real = f64> {
    pub repo_specialness_spread_bps: T,
    /// Discounted specialness benefit to the bond holder per 100 cash invested.
    pub repo_specialness_pv_per_100: T,
    pub total_oftr_otr_yield_spread_bps: T,
    pub repo_specialness_yield_equiv_bps: T,
    pub structural_liquidity_yield_spread_bps: T,
    pub spread_decomposition_conservation_error: T,
    pub levered_basis_net_carry_bps: T,
    /// Annual return per unit of haircut capital. At zero haircut the
    /// right limit is signed infinity for nonzero gross carry. With
    /// zero gross carry it is the GC rate minus the equity funding rate.
    pub haircut_funded_levered_roe: T,
}
/// Matched cash amounts, long off-the-run at GC and short on-the-run.
/// Borrowing the special issue costs GC minus its repo rate. Both legs
/// fund a haircut at the equity rate in excess of GC. PV per 100 cash and
/// the duration-equivalent yield are independent of the dirty price scale.
pub fn evaluate_tuckman_repo_specialness_and_oftr_basis<T: Real>(
    s: &TuckmanRepoSpecialnessBasisSpec<T>,
) -> TuckmanRepoSpecialnessBasisReport<T> {
    let d = s.gc_repo_rate - s.special_repo_rate;
    let yield_spread = s.oftr_yield - s.otr_yield;
    let t = s.specialness_horizon_years;
    let relative_pv = if s.otr_dirty_price.val() <= 0. || !s.otr_dirty_price.all_lanes_finite() {
        T::from_f64(f64::NAN)
    } else {
        d * t * (-s.gc_repo_rate * t).exp()
    };
    let total = yield_spread * 1e4;
    let repo = relative_pv / positive_scale(s.modified_duration) * 1e4;
    let liq = total - repo;
    let gross = yield_spread - d;
    let excess_cost = s.equity_funding_rate - s.gc_repo_rate;
    let haircut = s.repo_haircut_fraction;
    let capital = if (0.0..=1.0).contains(&haircut.val()) && haircut.all_lanes_finite() {
        haircut * 2.
    } else {
        T::from_f64(f64::NAN)
    };
    let carry = gross - capital * excess_cost;
    let roe = if capital.val() == 0. && gross.val().is_finite() {
        if gross.val() == 0. {
            -excess_cost
        } else {
            T::from_f64(f64::INFINITY.copysign(gross.val()))
        }
    } else {
        gross / capital - excess_cost
    };
    TuckmanRepoSpecialnessBasisReport {
        repo_specialness_spread_bps: d * T::from_f64(1e4),
        repo_specialness_pv_per_100: relative_pv * 100.,
        total_oftr_otr_yield_spread_bps: total,
        repo_specialness_yield_equiv_bps: repo,
        structural_liquidity_yield_spread_bps: liq,
        spread_decomposition_conservation_error: (total - (repo + liq)).abs(),
        levered_basis_net_carry_bps: carry * T::from_f64(1e4),
        haircut_funded_levered_roe: roe,
    }
}
fn normal_positive_part<T: Real>(x: T, width: T) -> T {
    bachelier_price(x, T::zero(), width, T::one(), T::one(), true)
}

fn ou_standard_deviation<T: Real>(speed: T, sigma: T, time: T) -> T {
    if time.val() == 0. {
        T::zero()
    } else {
        sigma * (time * decay_ratio(speed * time * 2.)).sqrt()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BrigoGregoryMultiCurrencyCsaCtdSpec<T: Real = f64> {
    pub domestic_ois_rate: T,
    pub foreign_ois_rate: T,
    pub xccy_basis_spread: T,
    pub csa_spread_volatility: T,
    pub spot_fx: T,
    pub maturity_years: T,
    pub promised_cashflow: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BrigoGregoryMultiCurrencyCsaCtdReport<T: Real = f64> {
    pub domestic_ois_df: T,
    pub foreign_csa_equiv_rate: T,
    pub foreign_csa_equiv_df: T,
    pub basis_adjusted_fx_forward: T,
    pub intrinsic_ctd_collateral_rate: T,
    pub expected_ctd_collateral_rate: T,
    pub csa_switch_option_rate_pickup_bps: T,
    pub ois_discounted_pv: T,
    pub ctd_csa_discounted_pv: T,
    pub ctd_valuation_discount: T,
}

pub fn evaluate_brigo_gregory_multicurrency_csa_ctd<T: Real>(
    spec: &BrigoGregoryMultiCurrencyCsaCtdSpec<T>,
) -> BrigoGregoryMultiCurrencyCsaCtdReport<T> {
    let mat = spec.maturity_years;
    let rd = spec.domestic_ois_rate;
    let rf = spec.foreign_ois_rate;
    let bx = spec.xccy_basis_spread;
    let r_fx_csa = rd - bx;
    let df_ois = (-rd * mat).exp();
    let df_fx_csa = (-r_fx_csa * mat).exp();
    let fx_fwd = spec.spot_fx * ((rd - rf - bx) * mat).exp();
    let width = ou_standard_deviation(T::zero(), spec.csa_spread_volatility, mat);
    let (intrinsic_gain, otm) = if bx.val() < 0. {
        (-bx, bx)
    } else {
        (T::zero(), -bx)
    };
    let time_value = normal_positive_part(otm, width);
    let gain = intrinsic_gain + time_value;
    let intrinsic_ctd = rd + intrinsic_gain;
    let expected_ctd = rd + gain;
    let pickup_bps = time_value * 1e4;
    let ois_pv = spec.promised_cashflow * df_ois;
    let ctd_pv = spec.promised_cashflow * (-expected_ctd * mat).exp();
    let discount = -ois_pv * (-gain * mat).exp_m1();
    BrigoGregoryMultiCurrencyCsaCtdReport {
        domestic_ois_df: df_ois,
        foreign_csa_equiv_rate: r_fx_csa,
        foreign_csa_equiv_df: df_fx_csa,
        basis_adjusted_fx_forward: fx_fwd,
        intrinsic_ctd_collateral_rate: intrinsic_ctd,
        expected_ctd_collateral_rate: expected_ctd,
        csa_switch_option_rate_pickup_bps: pickup_bps,
        ois_discounted_pv: ois_pv,
        ctd_csa_discounted_pv: ctd_pv,
        ctd_valuation_discount: discount,
    }
}
// Brigo & Mercurio (2006) & Gregory (2020) Collateralized Cross-Currency Basis Swap (`XCCY`)
// Mark-to-Market (`MtM`) Principal-Reset & FX-Forward Implied Basis-Spread Bootstrapper.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrigoXccyMtmBasisCurveSpec<T: Real = f64> {
    pub spot_fx_s0: T,
    pub domestic_csa_rate_rd: T,
    pub foreign_local_ois_rate_rf: T,
    pub fx_forward_quote_f0t: T,
    pub mtm_xccy_par_basis_spread_bm: T,
    pub fx_vol_sigma_s: T,
    pub foreign_rate_vol_sigma_rf: T,
    pub fx_rate_corr_rho: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrigoXccyMtmBasisCurveReport<T: Real = f64> {
    pub domestic_csa_df_pd: T,
    pub fx_implied_foreign_csa_df_pf: T,
    pub fx_implied_ccy_basis_spread: T,
    pub mtm_stripped_foreign_csa_zero_rate: T,
    pub constant_notional_vs_mtm_convexity_adj_bps: T,
    pub constant_notional_par_basis_spread_bc: T,
    /// Absolute difference between the observed FX forward and the one
    /// implied by the independently quoted MtM basis, in FX quote units.
    pub covered_interest_parity_residual: T,
}

/// Annualizes the basis from positive FX quotes at a strictly positive maturity.
pub fn evaluate_brigo_xccy_mtm_collateralized_basis_curve<T: Real>(
    spec: &BrigoXccyMtmBasisCurveSpec<T>,
) -> BrigoXccyMtmBasisCurveReport<T> {
    let t = spec.maturity_years_t;
    let s0 = spec.spot_fx_s0;
    let f0t = spec.fx_forward_quote_f0t;

    // Domestic CSA discount factor P_{d,CSA}(0,T) = exp(-r_d T)
    let pd = (-spec.domestic_csa_rate_rd * t).exp();
    // By Covered Interest Parity under domestic CSA collateral:
    // F_{FX}(0,T) = S_0 * P_{f,CSA}(0,T) / P_{d,CSA}(0,T)
    let pf_fx = pd * (f0t / s0);
    let fx_implied_basis =
        spec.foreign_local_ois_rate_rf - spec.domestic_csa_rate_rd + log_ratio(f0t, s0) / t;

    // MtM XCCY swap par basis spread b_M shifts the foreign collateralized curve:
    let r_f_csa_mtm = spec.foreign_local_ois_rate_rf - spec.mtm_xccy_par_basis_spread_bm;
    let forward_points = s0 * ((spec.domestic_csa_rate_rd - r_f_csa_mtm) * t).exp_m1();
    let cip_residual = (f0t - s0 - forward_points).abs();

    // Constant-notional vs. Mark-to-Market XCCY convexity adjustment:
    // Under correlated FX and foreign short rate, constant-notional principal lacks the
    // periodic FX reset N_{d,i} = N_f S(t_{i-1})/S(0), inducing covariance adjustment
    // Delta_b_conv = -rho_{S,r_f} * sigma_S * sigma_{r_f} * T / 2
    let conv_adj = -T::from_f64(0.5)
        * spec.fx_rate_corr_rho
        * spec.fx_vol_sigma_s
        * spec.foreign_rate_vol_sigma_rf
        * t;
    let conv_adj_bps = conv_adj * T::from_f64(1e4);
    let bc = spec.mtm_xccy_par_basis_spread_bm + conv_adj;

    BrigoXccyMtmBasisCurveReport {
        domestic_csa_df_pd: pd,
        fx_implied_foreign_csa_df_pf: pf_fx,
        fx_implied_ccy_basis_spread: fx_implied_basis,
        mtm_stripped_foreign_csa_zero_rate: r_f_csa_mtm,
        constant_notional_vs_mtm_convexity_adj_bps: conv_adj_bps,
        constant_notional_par_basis_spread_bc: bc,
        covered_interest_parity_residual: cip_residual,
    }
}
// Brigo & Mercurio (2006) & Andersen–Piterbarg (2010) IBOR-to-OIS Fallback Spread,
// Compounded-in-Arrears vs. In-Advance Convexity & Seasoned Accrual Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrigoOisInArrearsFallbackSpec<T: Real = f64> {
    pub ois_df_start_p0t1: T,
    pub ois_df_end_p0t2: T,
    pub accrual_year_fraction_delta: T,
    pub short_rate_vol_sigma_r: T,
    pub mean_reversion_a: T,
    pub isda_historical_fallback_spread: T,
    pub realized_accrued_rfr_rate: T,
    pub elapsed_accrual_fraction_w: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrigoOisInArrearsFallbackReport<T: Real = f64> {
    pub forward_compounded_in_arrears_rate: T,
    /// Early-payment rate minus the ordinary forward, in basis points.
    pub in_advance_timing_convexity_adj_bps: T,
    pub convexity_adjusted_in_advance_rate: T,
    pub isda_fallback_ibor_all_in_rate: T,
    /// Independent seasoning scenario with the same annual projection for the unexpired span.
    pub seasoned_period_blended_rfr_rate: T,
    pub martingale_arrears_parity_error: T,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum OisFallbackError {
    #[error("invalid OIS discount, accrual, fixing horizon or Hull–White input")]
    InvalidInput,
    #[error("non-finite OIS fallback rate or sensitivity")]
    NonFiniteResult,
}

/// Compare payment at T1 and T2 of a term RFR fixed at T1 under Hull–White.
/// Use positive discounts, positive accrual δ in years and nonnegative
/// time to fixing T1, mean reversion and short-rate volatility. The
/// separate seasoning scenario requires a fraction in `[0,1]` and positive
/// realized gross accrual. All inputs and derivative lanes must be finite.
pub fn try_evaluate_brigo_ois_compounded_in_arrears_and_fallback<T: Real>(
    spec: &BrigoOisInArrearsFallbackSpec<T>,
    fixing_time_years: T,
) -> Result<BrigoOisInArrearsFallbackReport<T>, OisFallbackError> {
    let start = fixing_time_years;
    let delta = spec.accrual_year_fraction_delta;
    let sigma = spec.short_rate_vol_sigma_r;
    let a = spec.mean_reversion_a;
    let p1 = spec.ois_df_start_p0t1;
    let p2 = spec.ois_df_end_p0t2;
    let w = spec.elapsed_accrual_fraction_w;
    let realized = spec.realized_accrued_rfr_rate;
    if ![
        start,
        delta,
        sigma,
        a,
        p1,
        p2,
        w,
        realized,
        spec.isda_historical_fallback_spread,
    ]
    .iter()
    .all(Real::all_lanes_finite)
        || start.val() < 0.
        || delta.val() <= 0.
        || sigma.val() < 0.
        || a.val() < 0.
        || p1.val() <= 0.
        || p2.val() <= 0.
        || !(0.0..=1.0).contains(&w.val())
        || delta.val() * w.val() * realized.val() <= -1.
    {
        return Err(OisFallbackError::InvalidInput);
    }
    ql_ad::TapeScope::rollback_on_err(|| {
        // G=1/P(T1,T2) is lognormal under the T2 measure. Changing to
        // the T1 measure weights by G/E[G], so the mean grows by exp(V).
        // V=σ² B(a,δ)² B(2a,T1). Form V/δ before rounding a short accrual.
        let b = decay_ratio(a * delta);
        let v = start * decay_ratio(a * start * 2.);
        let log_rate =
            T::sum_products(&[(ScaledJetCoeff::from_f64(1.), [sigma, sigma, b, b, delta, v])]);
        let adjustment = mul_ratio(log_rate * decay_ratio(-log_rate * delta), p1, p2);
        let r = ois_fallback_report(spec, adjustment);
        if ![
            r.forward_compounded_in_arrears_rate,
            r.in_advance_timing_convexity_adj_bps,
            r.convexity_adjusted_in_advance_rate,
            r.isda_fallback_ibor_all_in_rate,
            r.seasoned_period_blended_rfr_rate,
            r.martingale_arrears_parity_error,
        ]
        .iter()
        .all(Real::all_lanes_finite)
        {
            return Err(OisFallbackError::NonFiniteResult);
        }
        Ok(r)
    })
}

/// The fixing horizon is absent. Only the deterministic limit identifies
/// the two early-payment fields here. With stochastic rates they return
/// `NaN`. Use [`try_evaluate_brigo_ois_compounded_in_arrears_and_fallback`]
/// when the time to fixing is available.
pub fn evaluate_brigo_ois_compounded_in_arrears_and_fallback<T: Real>(
    spec: &BrigoOisInArrearsFallbackSpec<T>,
) -> BrigoOisInArrearsFallbackReport<T> {
    let adjustment = if spec.short_rate_vol_sigma_r.val() == 0. {
        T::zero()
    } else {
        T::from_f64(f64::NAN)
    };
    ois_fallback_report(spec, adjustment)
}

fn ois_fallback_report<T: Real>(
    spec: &BrigoOisInArrearsFallbackSpec<T>,
    adjustment: T,
) -> BrigoOisInArrearsFallbackReport<T> {
    let delta = spec.accrual_year_fraction_delta;
    let p1 = spec.ois_df_start_p0t1;
    let p2 = spec.ois_df_end_p0t2;

    // Under T_2-forward measure, daily compounded-in-arrears RFR paid at T_2 has
    // exact martingale expectation F_0(T_1, T_2) = (P(0, T_1) / P(0, T_2) - 1) / delta:
    let f_arrears = (p1 - p2) / p2 / delta;
    let parity_err = ((T::one() + delta * f_arrears) * p2 - p1).abs();

    // ISDA IBOR Fallback all-in rate = Compounded-in-arrears RFR + 5Y median spread adjustment:
    let fallback_ibor = f_arrears + spec.isda_historical_fallback_spread;

    // Seasoned mid-period valuation with elapsed weight w in [0, 1]:
    // (1 + delta * R_blended) = (1 + w * delta * R_realized) * (1 + (1 - w) * delta * F_arrears)
    let w = fraction(spec.elapsed_accrual_fraction_w);
    let realized = w * spec.realized_accrued_rfr_rate;
    let blended_rate = realized + (T::one() + delta * realized) * (T::one() - w) * f_arrears;

    BrigoOisInArrearsFallbackReport {
        forward_compounded_in_arrears_rate: f_arrears,
        in_advance_timing_convexity_adj_bps: adjustment * 1e4,
        convexity_adjusted_in_advance_rate: f_arrears + adjustment,
        isda_fallback_ibor_all_in_rate: fallback_ibor,
        seasoned_period_blended_rfr_rate: blended_rate,
        martingale_arrears_parity_error: parity_err,
    }
}
// Darbyshire (2016) & Henrard (2014) Central-Bank Meeting-Dated Step-OIS Curve
// & Turn-of-Year (`ToY`) Repo Spike Decomposition Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DarbyshireCentralBankStepOisTurnSpec<T: Real = f64> {
    pub current_overnight_ois_r0: T,
    pub meeting_1_time_years_t1: T,
    pub meeting_1_expected_step_bps: T,
    pub meeting_2_time_years_t2: T,
    pub meeting_2_expected_step_bps: T,
    pub turn_of_year_spike_bps: T,
    /// Year fraction exposed to the turn, limited to the discount horizon.
    pub turn_effective_day_weight_tau: T,
    pub horizon_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DarbyshireCentralBankStepOisTurnReport<T: Real = f64> {
    pub terminal_policy_ois_rate: T,
    pub integrated_step_ois_zero_rate: T,
    pub turn_of_year_zero_rate_addon_bps: T,
    pub all_in_discount_factor_p0t: T,
    pub strip_without_turn_discount_factor: T,
    pub meeting_1_mp01_per_bp: T,
    pub meeting_2_mp01_per_bp: T,
}

pub fn evaluate_darbyshire_central_bank_step_ois_and_turn<T: Real>(
    spec: &DarbyshireCentralBankStepOisTurnSpec<T>,
) -> DarbyshireCentralBankStepOisTurnReport<T> {
    let r0 = spec.current_overnight_ois_r0;
    let t = spec.horizon_years_t;
    let meeting = |date: T, bps: T| {
        if date.val() <= t.val() {
            (bps * 1e-4, t - date)
        } else {
            (T::zero(), T::zero())
        }
    };
    let (step1, span1) = meeting(
        spec.meeting_1_time_years_t1,
        spec.meeting_1_expected_step_bps,
    );
    let (step2, span2) = meeting(
        spec.meeting_2_time_years_t2,
        spec.meeting_2_expected_step_bps,
    );
    let terminal_rate = r0 + step1 + step2;

    // Integrated step-function OIS rate over [0, T]:
    // int_0^T r(u) du = r0 * t + step1 * (t - t1) + step2 * (t - t2)
    let int_step = r0 * t + step1 * span1 + step2 * span2;
    let zero_step = if t.val() == 0. {
        terminal_rate
    } else {
        int_step / t
    };

    // Turn-of-year (ToY) spike contribution over effective year fraction tau_turn:
    let tau_turn = spec
        .turn_effective_day_weight_tau
        .max_val(T::zero())
        .min_val(t);
    let int_turn = (spec.turn_of_year_spike_bps * 1e-4) * tau_turn;
    let turn_zero_bps = if t.val() == 0. {
        T::zero()
    } else {
        (int_turn / t) * 1e4
    };

    let df_no_turn = (-int_step).exp();
    let df_all_in = (-(int_step + int_turn)).exp();

    // Meeting-date Jacobian sensitivities (MP01 per 1bp step on a 10,000 notional OIS):
    let mp01_1 = span1 * df_all_in;
    let mp01_2 = span2 * df_all_in;

    DarbyshireCentralBankStepOisTurnReport {
        terminal_policy_ois_rate: terminal_rate,
        integrated_step_ois_zero_rate: zero_step,
        turn_of_year_zero_rate_addon_bps: turn_zero_bps,
        all_in_discount_factor_p0t: df_all_in,
        strip_without_turn_discount_factor: df_no_turn,
        meeting_1_mp01_per_bp: mp01_1,
        meeting_2_mp01_per_bp: mp01_2,
    }
}
// Henrard (2014) & Andersen–Piterbarg (2010) Multi-Curve Tenor-Basis Multiplicative
// Spread Factor `K_mult` & Sub-Period 3M-vs-6M Compounded FRA Convexity Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HenrardTenorBasisMultiplicativeSpreadSpec<T: Real = f64> {
    pub ois_discount_rate_r: T,
    pub forward_3m_period1_f1: T,
    pub forward_3m_period2_f2: T,
    pub quoted_forward_6m_f6: T,
    pub vol_3m_period1_sigma1: T,
    pub vol_3m_period2_sigma2: T,
    pub subperiod_correlation_rho12: T,
    pub start_time_years_t0: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HenrardTenorBasisMultiplicativeSpreadReport<T: Real = f64> {
    pub deterministic_compounded_3m_rate: T,
    pub convexity_adjusted_compounded_3m_rate: T,
    pub subperiod_fra_convexity_bps: T,
    pub multiplicative_spread_factor_k_mult: T,
    pub additive_tenor_basis_bps: T,
    pub multiplicative_equivalent_basis_bps: T,
    pub ois_discounted_basis_swaplet_pv: T,
}

/// The two gross accrual factors are jointly lognormal until the
/// first reset. Approximate each log volatility by multiplying the
/// supplied simple-rate volatility by its initial gross-rate elasticity.
pub fn evaluate_henrard_tenor_basis_multiplicative_spread<T: Real>(
    spec: &HenrardTenorBasisMultiplicativeSpreadSpec<T>,
) -> HenrardTenorBasisMultiplicativeSpreadReport<T> {
    let d1 = T::from_f64(0.25);
    let d2 = T::from_f64(0.25);
    let d6 = T::from_f64(0.50);

    let f1 = spec.forward_3m_period1_f1;
    let f2 = spec.forward_3m_period2_f2;
    let f6 = spec.quoted_forward_6m_f6;
    let sig1 = spec.vol_3m_period1_sigma1;
    let sig2 = spec.vol_3m_period2_sigma2;
    let rho = spec.subperiod_correlation_rho12;
    let t0 = spec.start_time_years_t0;

    let g1 = T::one() + d1 * f1;
    let g2 = T::one() + d2 * f2;
    let g_det = g1 * g2;
    let f_comp_det = (f1 + f2 + d1 * f1 * f2) * 0.5;

    // Henrard (2014, Ch. 3) / Mercurio (2010) sub-period log-FRA covariance multiplier:
    let w1 = (d1 * f1) / g1;
    let w2 = (d2 * f2) / g2;
    let adjustment = g_det * (w1 * w2 * rho * sig1 * sig2 * t0).exp_m1() / d6;
    let f_comp_conv = f_comp_det + adjustment;
    let conv_bps = adjustment * 10_000.;

    let g_conv = T::one() + d6 * f_comp_conv;
    let k_mult = (T::one() + d6 * f6) / g_conv;
    let add_basis_bps = (f6 - f_comp_conv) * T::from_f64(10_000.0);
    let mult_basis_bps = add_basis_bps / g_conv;

    let df_pay = (-spec.ois_discount_rate_r * (t0 + d6)).exp();
    let pv_swaplet = T::from_f64(10_000.0) * d6 * df_pay * (f6 - f_comp_conv);

    HenrardTenorBasisMultiplicativeSpreadReport {
        deterministic_compounded_3m_rate: f_comp_det,
        convexity_adjusted_compounded_3m_rate: f_comp_conv,
        subperiod_fra_convexity_bps: conv_bps,
        multiplicative_spread_factor_k_mult: k_mult,
        additive_tenor_basis_bps: add_basis_bps,
        multiplicative_equivalent_basis_bps: mult_basis_bps,
        ois_discounted_basis_swaplet_pv: pv_swaplet,
    }
}
// Brigo & Mercurio (2006, Ch. 13) & Piterbarg (2012) Differential Swap (`Diff-Swap`)
// & Quanto FRA FX-Rate Covariance Convexity Adjustment Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrigoDifferentialSwapQuantoFraSpec<T: Real = f64> {
    pub domestic_ois_rate_rd: T,
    pub domestic_forward_rate_ld: T,
    pub foreign_forward_rate_lf: T,
    pub foreign_rate_vol_sigma_lf: T,
    pub fx_spot_vol_sigma_fx: T,
    pub rate_fx_correlation_rho: T,
    pub reset_time_years_t1: T,
    pub accrual_fraction_tau: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrigoDifferentialSwapQuantoFraReport<T: Real = f64> {
    pub unadjusted_foreign_forward_rate: T,
    pub quanto_drift_multiplier: T,
    pub timing_in_arrears_convexity_bps: T,
    pub quanto_covariance_adjustment_bps: T,
    pub quanto_adjusted_foreign_rate: T,
    pub fair_differential_swap_spread_bps: T,
    pub domestic_discounted_diff_swaplet_pv: T,
}

/// The two simple rates reset together at T1 and pay at T1+τ. There is
/// no separate payment lag. Use the supplied FX volatility for the FX
/// forward to payment, quoted as domestic per foreign currency.
pub fn evaluate_brigo_differential_swap_quanto_fra<T: Real>(
    spec: &BrigoDifferentialSwapQuantoFraSpec<T>,
) -> BrigoDifferentialSwapQuantoFraReport<T> {
    let rd = spec.domestic_ois_rate_rd;
    let ld = spec.domestic_forward_rate_ld;
    let lf = spec.foreign_forward_rate_lf;
    let sig_lf = spec.foreign_rate_vol_sigma_lf;
    let sig_fx = spec.fx_spot_vol_sigma_fx;
    let rho = spec.rate_fx_correlation_rho;
    let t1 = spec.reset_time_years_t1;
    let tau = spec.accrual_fraction_tau;

    // Brigo & Mercurio (2006, Section 13.4) Girsanov quanto measure change:
    // Under domestic forward measure Q_d^{T2}, foreign rate L_f acquires drift -rho * sigma_Lf * sigma_FX
    let drift = -rho * sig_lf * sig_fx * t1;
    let quanto_mult = drift.exp();
    let adjusted = lf * quanto_mult;
    let quanto_adj_bps = lf * drift.exp_m1() * 10_000.;
    let diff_spread_bps = forward_gap(lf, ld, drift, adjusted) * 10_000.;
    let df_d = (-rd * (t1 + tau)).exp();
    let pv_swaplet = tau * df_d * diff_spread_bps;

    BrigoDifferentialSwapQuantoFraReport {
        unadjusted_foreign_forward_rate: lf,
        quanto_drift_multiplier: quanto_mult,
        timing_in_arrears_convexity_bps: T::zero(),
        quanto_covariance_adjustment_bps: quanto_adj_bps,
        quanto_adjusted_foreign_rate: adjusted,
        fair_differential_swap_spread_bps: diff_spread_bps,
        domestic_discounted_diff_swaplet_pv: pv_swaplet,
    }
}

/// Compounded SOFR futures with daily margining and a continuous short-rate
/// approximation during accrual. Times are in years, rates are annual decimals.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AndersenSofrFuturesFraConvexitySpec<T: Real = f64> {
    pub unadjusted_fra_forward_rate_f0: T,
    pub short_rate_volatility_sigma_r: T,
    pub hull_white_mean_reversion_kappa: T,
    pub accrual_start_years_t1: T,
    pub accrual_fraction_tau: T,
    pub contract_notional_mm: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AndersenSofrFuturesFraConvexityReport<T: Real = f64> {
    pub unadjusted_fra_rate: T,
    pub ho_lee_zero_mean_reversion_convexity_bps: T,
    pub hull_white_convexity_exponent_gamma: T,
    pub hull_white_futures_fra_convexity_bps: T,
    pub implied_sofr_futures_rate: T,
    pub implied_imm_futures_price: T,
    pub convexity_bias_pv_dollars: T,
}

/// Annualised log adjustment for a compounded overnight future under Hull–White.
/// For an accrual starting in `start` years and lasting `span` years, multiply
/// forward gross growth by exp(span × adjustment) to get expected gross growth.
/// The model clock and the contract's accrual day count may differ.
pub fn hull_white_compounded_log_convexity_per_year<T: Real>(
    mean_reversion: T,
    sigma: T,
    start: T,
    span: T,
) -> T {
    // Cov(I_end, I_end − I_start) / span for I_t = integral of the short rate.
    // Split the Brownian integral at the accrual start.
    let x = mean_reversion * start;
    let y = mean_reversion * span;
    let b_start = start * decay_ratio(x);
    let b_ratio = decay_ratio(y);
    let var_start = start * decay_ratio(x * 2.);
    let before = b_ratio * (b_start * b_start * 0.5 + span * b_ratio * var_start);
    let during = span * span * integrated_decay_square(y);
    sigma * sigma * (before + during)
}

pub fn evaluate_andersen_sofr_futures_fra_convexity<T: Real>(
    spec: &AndersenSofrFuturesFraConvexitySpec<T>,
) -> AndersenSofrFuturesFraConvexityReport<T> {
    let f0 = spec.unadjusted_fra_forward_rate_f0;
    let t1 = spec.accrual_start_years_t1;
    let tau = spec.accrual_fraction_tau;
    let adjustment = |speed| {
        let log_rate = hull_white_compounded_log_convexity_per_year(
            speed,
            spec.short_rate_volatility_sigma_r,
            t1,
            tau,
        );
        let gamma = log_rate * tau;
        // expm1(gamma) / tau, also continuous as the accrual vanishes.
        let bias = (T::one() + tau * f0) * log_rate * decay_ratio(-gamma);
        (gamma, bias)
    };
    let (gamma_hw, bias) = adjustment(spec.hull_white_mean_reversion_kappa);
    let hl_conv_bps = adjustment(T::zero()).1 * 10_000.;
    let fut_rate = f0 + bias;
    let hw_conv_bps = bias * 10_000.;
    let imm_price = T::from_f64(100.) * (T::one() - fut_rate);
    let pv_bias = spec.contract_notional_mm * 1_000_000. * tau * bias;

    AndersenSofrFuturesFraConvexityReport {
        unadjusted_fra_rate: f0,
        ho_lee_zero_mean_reversion_convexity_bps: hl_conv_bps,
        hull_white_convexity_exponent_gamma: gamma_hw,
        hull_white_futures_fra_convexity_bps: hw_conv_bps,
        implied_sofr_futures_rate: fut_rate,
        implied_imm_futures_price: imm_price,
        convexity_bias_pv_dollars: pv_bias,
    }
}
// Piterbarg (2010, Risk, "Funding Beyond Discounting: Collateral Agreements and Derivatives Pricing")
// & Andersen-Piterbarg (2010, Vol. I) Collateralized vs. Uncollateralized Option Discounting & Funding Wedge Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PiterbargCollateralOptionFundingWedgeSpec<T: Real = f64> {
    pub spot_price_s0: T,
    pub strike_price_k: T,
    pub csa_collateral_rate_r_c: T,
    pub equity_repo_financing_rate_r_r: T,
    pub unsecured_funding_spread_s_f: T,
    pub dividend_yield_q: T,
    pub equity_volatility_sigma_s: T,
    pub funding_spread_volatility_sigma_f: T,
    pub equity_funding_correlation_rho_sf: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PiterbargCollateralOptionFundingWedgeReport<T: Real = f64> {
    pub repo_implied_forward_price: T,
    pub csa_collateralized_call_price: T,
    pub uncollateralized_funding_discounted_call_price: T,
    pub deterministic_funding_discount_wedge: T,
    pub funding_equity_correlation_convexity_adj: T,
    pub total_piterbarg_funding_adjusted_call_price: T,
    pub implied_funding_value_adjustment_fva: T,
}

/// The repo rate determines the equity forward. Add a Gaussian funding
/// spread shock with a discount multiplier normalized to have mean one.
/// Under that discount tilt log equity shifts by minus its covariance
/// with the integrated spread shock, with unchanged log variance.
pub fn evaluate_piterbarg_collateral_choice_option_funding_wedge<T: Real>(
    spec: &PiterbargCollateralOptionFundingWedgeSpec<T>,
) -> PiterbargCollateralOptionFundingWedgeReport<T> {
    let r_c = spec.csa_collateral_rate_r_c;
    let s_f = spec.unsecured_funding_spread_s_f;
    let sig_s = spec.equity_volatility_sigma_s;
    let t = spec.maturity_years_t;
    let carry = spec.equity_repo_financing_rate_r_r - spec.dividend_yield_q;
    let spot = spec.spot_price_s0;
    let strike = spec.strike_price_k;
    let growth = carry * t;
    let f_repo = spot * growth.exp();
    let gap = forward_gap(spot, strike, growth, f_repo);
    let price = |df| black76_price_with_difference(f_repo, strike, gap, sig_s, t, df, true);
    let df_fund = (-(r_c + s_f) * t).exp();
    let v_csa = price((-r_c * t).exp());
    let v_uncoll = price(df_fund);
    let det_wedge = -v_csa * (-s_f * t).exp_m1();

    // The funding–equity covariance integrates to rho sigma_s sigma_f T²/2.
    let shift_rate = -spec.equity_funding_correlation_rho_sf
        * sig_s
        * spec.funding_spread_volatility_sigma_f
        * t
        * 0.5;
    let shift = shift_rate * t;
    let tilted = spot * (growth + shift).exp();
    let tilted_gap = forward_gap(spot, strike, growth + shift, tilted);
    let v_total =
        black76_price_with_difference(tilted, strike, tilted_gap, sig_s, t, df_fund, true);
    let width = sig_s.val() * t.val().sqrt();
    let conv_adj = if shift.val().abs() < 1e-4 * width.min(1.) {
        // Tiny changes can disappear when prices round to the same value.
        // Integrate dC/d(log F) over the shift before rounding to cash.
        let slope = |u: f64| {
            let rate = carry + shift_rate * u;
            let delta = black_scholes_delta(spot, strike, sig_s, t, rate, T::zero(), true);
            spot * (rate * t).exp() * delta
        };
        df_fund * shift * ((slope(0.) + slope(0.5) * 4. + slope(1.)) / 6.)
    } else {
        v_total - v_uncoll
    };
    let fva = det_wedge - conv_adj;

    PiterbargCollateralOptionFundingWedgeReport {
        repo_implied_forward_price: f_repo,
        csa_collateralized_call_price: v_csa,
        uncollateralized_funding_discounted_call_price: v_uncoll,
        deterministic_funding_discount_wedge: det_wedge,
        funding_equity_correlation_convexity_adj: conv_adj,
        total_piterbarg_funding_adjusted_call_price: v_total,
        implied_funding_value_adjustment_fva: fva,
    }
}
// Kim & Wright (2005, FEDS 2005-33, "An Arbitrage-Free Three-Factor Term Structure Model
// and the Recent Behavior of Long-Term Yields and Distant-Horizon Forward Rates"),
// Black (1995, "Interest Rates as Options"), Krippner (2013), & Wu & Xia (2016)
// Shadow-Rate Effective-Lower-Bound (ELB) & Survey-Anchored Forward Term Premium Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KimWrightShadowRateTermPremiumSpec<T: Real = f64> {
    pub current_shadow_short_rate_s0: T,
    pub effective_lower_bound_r_min: T,
    pub mean_reversion_speed_kappa: T,
    pub risk_neutral_long_run_mean_theta_q: T,
    pub physical_long_run_mean_theta_p: T,
    pub shadow_rate_volatility_sigma_s: T,
    pub survey_long_run_short_rate_r_surv: T,
    pub survey_kalman_shrinkage_weight_w: T,
    pub horizon_years_tau: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KimWrightShadowRateTermPremiumReport<T: Real = f64> {
    /// Risk-neutral expectation of the future shadow short rate.
    pub unconstrained_q_shadow_forward_mean: T,
    pub survey_anchored_p_shadow_mean: T,
    pub expected_elb_constrained_short_rate_p: T,
    /// Positive amount subtracted from the risk-neutral mean to obtain
    /// the shadow bond's instantaneous forward before applying the floor.
    pub krippner_shadow_convexity_adjustment: T,
    pub instantaneous_elb_forward_rate_q: T,
    pub zlb_call_option_wedge_bps: T,
    pub survey_anchored_forward_term_premium: T,
}

/// One Gaussian factor. The survey updates the long-run physical level.
/// Apply Krippner's floor approximation to the shadow bond forward.
pub fn evaluate_kim_wright_shadow_rate_survey_term_premium<T: Real>(
    spec: &KimWrightShadowRateTermPremiumSpec<T>,
) -> KimWrightShadowRateTermPremiumReport<T> {
    let s0 = spec.current_shadow_short_rate_s0;
    let r_min = spec.effective_lower_bound_r_min;
    let kappa = spec.mean_reversion_speed_kappa;
    let theta_q = spec.risk_neutral_long_run_mean_theta_q;
    let theta_p = spec.physical_long_run_mean_theta_p;
    let sig_s = spec.shadow_rate_volatility_sigma_s;
    let r_surv = spec.survey_long_run_short_rate_r_surv;
    let w_surv = fraction(spec.survey_kalman_shrinkage_weight_w);
    let tau = spec.horizon_years_tau;
    let pull = -(-kappa * tau).exp_m1();
    let b_kt = tau * decay_ratio(kappa * tau);
    let mu_q = s0 + (theta_q - s0) * pull;
    let target = (T::one() - w_surv) * theta_p + w_surv * r_surv;
    let mu_p = s0 + (target - s0) * pull;
    let std_s = ou_standard_deviation(kappa, sig_s, tau);

    // The bond measure shifts the Gaussian mean by −cov(s(T), ∫s).
    let loading = sig_s * b_kt;
    let conv_adj = loading * loading * 0.5;
    let shadow = mu_q - conv_adj;
    let wedge = normal_positive_part(r_min - shadow, std_s);
    let q = normal_positive_part(shadow - r_min, std_s);
    let p = normal_positive_part(mu_p - r_min, std_s);
    let ftp = if shadow.val() > r_min.val() && mu_p.val() > r_min.val() {
        (theta_q - target) * pull - conv_adj + (wedge - normal_positive_part(r_min - mu_p, std_s))
    } else {
        q - p
    };

    KimWrightShadowRateTermPremiumReport {
        unconstrained_q_shadow_forward_mean: mu_q,
        survey_anchored_p_shadow_mean: mu_p,
        expected_elb_constrained_short_rate_p: r_min + p,
        krippner_shadow_convexity_adjustment: conv_adj,
        instantaneous_elb_forward_rate_q: r_min + q,
        zlb_call_option_wedge_bps: wedge * 10_000.,
        survey_anchored_forward_term_premium: ftp,
    }
}
// Lyashenko & Mercurio (2019, Risk, "Looking Forward to Backward-Looking Rates")
// & Andersen & Piterbarg (2010, Interest Rate Modeling, Vol. I & III)
// Forward Market Model (FMM) Backward-Looking Compounded-in-Arrears RFR Caplet Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LyashenkoMercurioFmmInArrearsCapletSpec<T: Real = f64> {
    pub notional_n: T,
    pub forward_rfr_rate_f0: T,
    pub caplet_strike_k: T,
    pub fixing_start_years_t0: T,
    pub accrual_fraction_tau: T,
    pub forward_vol_sigma_f: T,
    pub ois_discount_rate_r: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LyashenkoMercurioFmmInArrearsCapletReport<T: Real = f64> {
    pub forward_looking_integrated_variance: T,
    pub in_arrears_integrated_variance: T,
    pub effective_in_arrears_black_vol: T,
    pub forward_looking_ibor_caplet_npv: T,
    pub backward_looking_in_arrears_caplet_npv: T,
    pub in_arrears_accrual_volatility_premium: T,
}

/// Compare caplets before or at the fixing start, with positive accrual and
/// a common forward. The OIS rate is continuously compounded and may be negative.
pub fn evaluate_lyashenko_mercurio_fmm_in_arrears_caplet_convexity<T: Real>(
    spec: &LyashenkoMercurioFmmInArrearsCapletSpec<T>,
) -> LyashenkoMercurioFmmInArrearsCapletReport<T> {
    let n = spec.notional_n;
    let f0 = spec.forward_rfr_rate_f0;
    let k = spec.caplet_strike_k;
    let t0 = spec.fixing_start_years_t0.max_val(T::zero());
    let tau = spec.accrual_fraction_tau;
    let sig_f = spec.forward_vol_sigma_f.max_val(T::zero());
    let t1 = t0 + tau;
    let annuity = n * tau * (-spec.ois_discount_rate_r * t1).exp();

    // The squared linear volatility decay integrates to tau / 3 during accrual.
    let effective_time = t0 + tau / 3.;
    let sig2 = sig_f * sig_f;
    // The intrinsic cash is common to both maturities. Compare the time
    // values directly before adding it back to each reported premium.
    let call = f0.val() <= k.val();
    let intrinsic = if call { T::zero() } else { (f0 - k) * annuity };
    let price = |time| black76_price(f0, k, sig_f, time, annuity, call);
    let c_fwd = price(t0);
    let c_arr = price(effective_time);

    LyashenkoMercurioFmmInArrearsCapletReport {
        forward_looking_integrated_variance: sig2 * t0,
        in_arrears_integrated_variance: sig2 * effective_time,
        effective_in_arrears_black_vol: sig_f * (effective_time / t1).sqrt(),
        forward_looking_ibor_caplet_npv: intrinsic + c_fwd,
        backward_looking_in_arrears_caplet_npv: intrinsic + c_arr,
        in_arrears_accrual_volatility_premium: c_arr - c_fwd,
    }
}
/// Specification for the Bianchetti (2010) / Ametrano–Bianchetti (2013) two-curve
/// OIS vs. projection forward-measure change-of-numeraire quanto convexity engine.
///
/// Reference: Bianchetti (2010, *Risk*, "Two Curves, One Price"), Ametrano & Bianchetti (2013,
/// *Interest Rate Modelling After the Financial Crisis*), Henrard (2014).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BianchettiTwoCurveForwardQuantoSpec<T: Real> {
    /// Contract notional $N$.
    pub notional_n: T,
    /// Projection-curve forward rate $F_x(0; T_1, T_2)$ under $\mathbb{Q}_x^{T_2}$.
    pub projection_forward_rate_f0: T,
    /// Multiplicative tenor-basis spread $s_{\text{basis},0}$ between projection and OIS curves.
    pub tenor_basis_spread_s0: T,
    /// Caplet strike rate $K$.
    pub caplet_strike_k: T,
    /// Fixing expiry $T_1$ (in years).
    pub fixing_expiry_years_t1: T,
    /// Accrual year fraction $\tau = T_2 - T_1$.
    pub accrual_fraction_tau: T,
    /// Lognormal volatility $\sigma_F$ of the projection forward rate $F_x$.
    pub forward_rate_vol_sigma_f: T,
    /// Lognormal volatility $\sigma_s$ of the basis spread ratio.
    pub basis_spread_vol_sigma_s: T,
    /// Correlation $\rho_{F,s}$ between projection forward rate and tenor basis spread.
    pub forward_basis_correlation_rho: T,
    /// OIS discount rate $r_{\text{OIS}}$.
    pub ois_discount_rate_r: T,
}

/// Analytics returned by [`evaluate_bianchetti_two_curve_forward_measure_quanto_convexity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BianchettiTwoCurveForwardQuantoAnalytics<T: Real> {
    /// OIS $T_2$-forward measure quanto-adjusted forward rate $F_x^{\mathbb{Q}_d^{T_2}}(0; T_1, T_2)$.
    pub ois_measure_quanto_adjusted_forward_rate: T,
    /// Two-curve change-of-numeraire convexity drift basis-point adjustment.
    pub two_curve_quanto_convexity_bps: T,
    /// Unadjusted single-measure Black–76 caplet PV (discounted at OIS).
    pub unadjusted_two_curve_caplet_pv: T,
    /// Bianchetti quanto-adjusted collateralized Black–76 caplet PV.
    pub bianchetti_quanto_adjusted_caplet_pv: T,
}

/// Evaluates the Bianchetti (2010) change-of-numeraire internal-currency quanto adjustment
/// between the projection forward measure $\mathbb{Q}_x^{T_2}$ and the OIS forward measure
/// $\mathbb{Q}_d^{T_2}$ and prices the resulting collateralized caplet.
pub fn evaluate_bianchetti_two_curve_forward_measure_quanto_convexity<T: Real>(
    spec: &BianchettiTwoCurveForwardQuantoSpec<T>,
) -> BianchettiTwoCurveForwardQuantoAnalytics<T> {
    let t1 = spec.fixing_expiry_years_t1;
    let tau = spec.accrual_fraction_tau;
    let f0 = spec.projection_forward_rate_f0;
    let k = spec.caplet_strike_k;
    let sig_f = spec.forward_rate_vol_sigma_f;

    // Local log-variance proxy for the internal exchange rate proportional
    // to 1/(1+tau*s). Its negative spread elasticity reverses the quanto sign.
    let spread = tau * spec.tenor_basis_spread_s0;
    let basis_weight = spread / (T::one() + spread);
    let quanto_exponent = spec.forward_basis_correlation_rho
        * sig_f
        * spec.basis_spread_vol_sigma_s
        * basis_weight
        * t1;
    let f_quanto = f0 * quanto_exponent.exp();
    let convexity_bps = f0 * quanto_exponent.exp_m1() * 10_000.;
    let annuity = spec.notional_n * tau * (-spec.ois_discount_rate_r * (t1 + tau)).exp();
    let gap = forward_gap(f0, k, quanto_exponent, f_quanto);
    let pv_unadj = black76_price(f0, k, sig_f, t1, annuity, true);
    let pv_quanto = black76_price_with_difference(f_quanto, k, gap, sig_f, t1, annuity, true);

    BianchettiTwoCurveForwardQuantoAnalytics {
        ois_measure_quanto_adjusted_forward_rate: f_quanto,
        two_curve_quanto_convexity_bps: convexity_bps,
        unadjusted_two_curve_caplet_pv: pv_unadj,
        bianchetti_quanto_adjusted_caplet_pv: pv_quanto,
    }
}
/// Specification for the Piterbarg (2010, Risk; 2012, Risk) & Henrard (2014, Ch. 3)
/// multi-currency Cheapest-to-Deliver (CTD) collateral choice discounting engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PiterbargMultiCurrencyCtdCollateralSpec<T: Real> {
    /// Domestic OIS rate $r_{d,\text{ois}}$.
    pub domestic_ois_rate_rd: T,
    /// Domestic CSA collateral spread $s_1$ over domestic OIS ($r_{c,1} = r_{d,\text{ois}} - s_1$).
    pub domestic_collateral_spread_s1: T,
    /// Foreign-currency synthetic CSA spread $s_2$ over domestic OIS after FX swap basis ($r_{c,2} = r_{d,\text{ois}} - s_2$).
    pub foreign_synthetic_collateral_spread_s2: T,
    /// Normal volatility $\sigma_X > 0$ of the collateral spread differential $X_t = s_1(t) - s_2(t)$.
    pub collateral_spread_diff_volatility_sigma_x: T,
    /// Mean-reversion speed $\kappa_X > 0$ of the collateral spread differential.
    pub spread_reversion_speed_kappa_x: T,
    /// Horizon maturity $T > 0$ (years).
    pub maturity_years_t: T,
}

/// Analytical outputs for the Piterbarg multi-currency CTD collateral choice discounting engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PiterbargMultiCurrencyCtdCollateralAnalytics<T: Real> {
    /// Stand-alone domestic-collateral discount factor $P_1(0, T) = \exp(-(r_{d,\text{ois}} - s_1)T)$.
    pub domestic_collateral_discount_factor: T,
    /// Stand-alone foreign-collateral discount factor $P_2(0, T) = \exp(-(r_{d,\text{ois}} - s_2)T)$.
    pub foreign_collateral_discount_factor: T,
    /// Annualized CTD collateral switch option yield pickup (in rate units).
    pub ctd_collateral_switch_yield_pickup: T,
    /// Cheapest-to-Deliver (CTD) collateral-adjusted discount factor $P_{\text{CTD}}(0, T)$.
    pub ctd_collateral_discount_factor: T,
}

/// Evaluates the Piterbarg (2010, 2012) multi-currency CTD collateral discount factor over a
/// 4-period Ornstein-Uhlenbeck Bachelier collateral choice strip.
pub fn evaluate_piterbarg_multi_currency_ctd_collateral_choice_discount<T: Real>(
    spec: &PiterbargMultiCurrencyCtdCollateralSpec<T>,
) -> PiterbargMultiCurrencyCtdCollateralAnalytics<T> {
    const PERIODS: usize = 4;
    let t_mat = spec.maturity_years_t;
    let dt = t_mat / PERIODS as f64;
    let kx = spec.spread_reversion_speed_kappa_x;
    let sig_x = spec.collateral_spread_diff_volatility_sigma_x;

    let p1 = (-(spec.domestic_ois_rate_rd - spec.domestic_collateral_spread_s1) * t_mat).exp();
    let p2 =
        (-(spec.domestic_ois_rate_rd - spec.foreign_synthetic_collateral_spread_s2) * t_mat).exp();

    // Collateral poster chooses currency i maximizing r_{c,i}(t) = r_d - s_i(t),
    // which minimizes the effective spread min(s_1(t), s_2(t)) = s_1(t) - max(s_1(t) - s_2(t), 0).
    let diff_s = spec.domestic_collateral_spread_s1 - spec.foreign_synthetic_collateral_spread_s2;
    let mut pickup = T::zero();
    for m in 1..=PERIODS {
        let tm = dt * (m as f64 - 0.5);
        let std_x = ou_standard_deviation(kx, sig_x, tm);
        pickup += normal_positive_part(diff_s, std_x);
    }
    pickup /= T::from_f64(PERIODS as f64);
    let ctd_rate = spec.domestic_ois_rate_rd - spec.domestic_collateral_spread_s1 + pickup;
    let p_ctd = (-ctd_rate * t_mat).exp();

    PiterbargMultiCurrencyCtdCollateralAnalytics {
        domestic_collateral_discount_factor: p1,
        foreign_collateral_discount_factor: p2,
        ctd_collateral_switch_yield_pickup: pickup,
        ctd_collateral_discount_factor: p_ctd,
    }
}
// ============================================================================
// Ametrano & Bianchetti (2009, 2013) & Henrard (2014) Dual-Curve 3M-vs-6M Tenor Basis Bootstrap
// ============================================================================
/// Specification for the Ametrano & Bianchetti (2009; 2013, Ch. 2) / Henrard (2014, Ch. 2)
/// OIS-discounted 3M-vs-6M IBOR tenor basis swap curve bootstrap engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AmetranoBianchettiTenorBasisSpec<T: Real> {
    /// Initial instantaneous OIS short rate $r_{\text{OIS}}$.
    pub ois_discount_rate_r_ois: T,
    /// OIS term-structure slope parameter $\theta_{\text{OIS}}$.
    pub ois_slope_theta_ois: T,
    /// 3M IBOR credit/liquidity spread over OIS $s_{3\text{M}} > 0$.
    pub ibor_3m_spread_over_ois_s3: T,
    /// Base 3M-vs-6M tenor basis swap spread $b_{3\text{v}6} > 0$.
    pub tenor_basis_3m_vs_6m_spread_b36: T,
    /// Term-structure steepening slope of the 3M-vs-6M tenor basis $\gamma_{3\text{v}6}$.
    pub tenor_basis_term_steepening_gamma: T,
    /// 3M forward rate volatility $\sigma_{3\text{M}} > 0$ driving intra-period compounding convexity.
    pub compounding_convexity_vol_sigma3: T,
    /// Nonnegative swap maturity in years. Zero selects the instantaneous limit.
    pub swap_maturity_years_t: T,
}

/// Analytical outputs for the Ametrano-Bianchetti dual-curve tenor basis bootstrap engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AmetranoBianchettiTenorBasisAnalytics<T: Real> {
    /// Terminal bootstrapped 6M pseudo-discount factor $P^{6\text{M}}(0, T)$.
    pub terminal_6m_pseudo_discount_factor: T,
    /// OIS-discounted 3M IBOR par swap rate $S_{3\text{M}}(0, T)$.
    pub ois_discounted_3m_par_swap_rate: T,
    /// Implied 6M-over-3M effective par swap spread $S_{6\text{M}}(0, T) - S_{3\text{M}}(0, T)$.
    pub implied_6m_over_3m_swap_spread: T,
    /// Bootstrapped OIS-discounted 6M IBOR par swap rate $S_{6\text{M}}(0, T)$.
    pub bootstrapped_6m_ibor_par_swap_rate: T,
}

/// Evaluates the Ametrano & Bianchetti (2009, 2013) / Henrard (2014, Section 2.4)
/// dual-curve 3M-into-6M tenor basis swap bootstrap across four equal
/// periods. At two years these are literal semiannual periods.
pub fn evaluate_ametrano_bianchetti_dual_curve_tenor_basis_swap_bootstrap<T: Real>(
    spec: &AmetranoBianchettiTenorBasisSpec<T>,
) -> AmetranoBianchettiTenorBasisAnalytics<T> {
    const SEMI_PERIODS: usize = 4;
    let t_mat = if spec.swap_maturity_years_t.val() >= 0.
        && spec.swap_maturity_years_t.all_lanes_finite()
    {
        spec.swap_maturity_years_t
    } else {
        T::from_f64(f64::NAN)
    };
    let tau6 = t_mat / SEMI_PERIODS as f64;
    let tau3 = tau6 * 0.5;
    let sig3 = spec.compounding_convexity_vol_sigma3.max_val(T::zero());
    let spread = spec.ibor_3m_spread_over_ois_s3;
    let ois_zero = |t: T| {
        let slope = -(-t * 0.5).exp_m1() * 2.;
        spec.ois_discount_rate_r_ois + spec.ois_slope_theta_ois * slope
    };
    let ois_integral = |t: T| ois_zero(t) * t;

    let mut p6_term = T::one();
    let mut end_discounts = T::zero();
    let mut mid_discounts = T::zero();
    let mut basis = ql_math::sample_moments::OrderedSum::default();
    let mut start_integral = T::zero();
    let conv_coeff = (tau6 * 0.25) * sig3 * sig3;
    for k in 1..=SEMI_PERIODS {
        let t_start = tau6 * (k - 1) as f64;
        let t_end = tau6 * k as f64;
        let mid = ois_integral(t_start + tau3);
        let end = ois_integral(t_end);
        let p_end = (-end).exp();
        let first = (mid - start_integral).exp_m1() + tau3 * spread;
        let second = (end - mid).exp_m1() + tau3 * spread;
        let b =
            spec.tenor_basis_3m_vs_6m_spread_b36 + spec.tenor_basis_term_steepening_gamma * t_end;
        let adjustment = conv_coeff * (t_start + tau6 * 0.25) + b;
        p6_term /= (T::one() + first) * (T::one() + second) + tau6 * adjustment;
        // The OIS part telescopes. Only the extra spread earned on the
        // first return and the quoted adjustment distinguish the two legs.
        basis.add(p_end * (spread * (first * 0.5) + adjustment));
        end_discounts += p_end;
        mid_discounts += (-mid).exp();
        start_integral = end;
    }
    // (1−P(T)) / (T/4) remains finite at zero maturity.
    let s3_par = (ois_zero(t_mat) * SEMI_PERIODS as f64 * decay_ratio(start_integral)
        + spread * ((mid_discounts + end_discounts) * 0.5))
        / end_discounts;
    let net = basis.value() / end_discounts;
    AmetranoBianchettiTenorBasisAnalytics {
        terminal_6m_pseudo_discount_factor: p6_term,
        ois_discounted_3m_par_swap_rate: s3_par,
        implied_6m_over_3m_swap_spread: net,
        bootstrapped_6m_ibor_par_swap_rate: s3_par + net,
    }
}
/// Input specification for the McCulloch (1975, *Journal of Finance* 30(3)) &
/// Litzenberger & Rolfo (1984, *JFE* 13(1)) tax-clientele discount curve and
/// municipal-Treasury tax-exempt yield ratio model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct McCullochTaxClienteleCurveSpec<T: Real> {
    /// Pre-tax Treasury par coupon rate $c_{\text{low}}$ of low-coupon discount bond (e.g., $0.025$).
    pub low_coupon_rate_c_low: T,
    /// Pre-tax Treasury par coupon rate $c_{\text{high}}$ of high-coupon premium bond (e.g., $0.060$).
    pub high_coupon_rate_c_high: T,
    /// Observed market price $P_{\text{low}}$ per unit face of the 1-period low-coupon bond (e.g., $0.985$).
    pub low_coupon_bond_price_p_low: T,
    /// Observed market price $P_{\text{high}}$ per unit face of the 1-period high-coupon bond (e.g., $1.011$).
    pub high_coupon_bond_price_p_high: T,
    /// Investor's ordinary tax rate for the taxable par-yield comparison.
    pub marginal_income_tax_rate_tau_inc: T,
    /// Effective capital gains tax rate, applied symmetrically to gains and losses.
    pub capital_gains_tax_rate_tau_cg: T,
    /// Municipal credit/liquidity spread $s_{\text{muni}}$ over the tax-exempt discount curve (e.g., $0.0035$).
    pub municipal_credit_liquidity_spread: T,
}

/// Analytics returned by [`evaluate_mcculloch_litzenberger_tax_clientele_discount_curve`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct McCullochTaxClienteleCurveAnalytics<T: Real> {
    /// Implied tax-clientele after-tax discount factor $d_{\text{tax}}(1)$.
    pub after_tax_discount_factor: T,
    /// Implied marginal clientele tax bracket $\hat{\tau}_{\text{imp}}$ from the low/high coupon bond pair.
    pub implied_marginal_tax_bracket: T,
    /// After-tax zero-coupon yield $y_{\text{after-tax}}$.
    pub after_tax_zero_yield: T,
    /// Municipal yield divided by the equivalent taxable par Treasury
    /// yield, both continuously compounded.
    pub municipal_to_treasury_yield_ratio: T,
}

/// One-year hold-to-maturity model with net redemption 1−g(1−P).
/// Each price satisfies P = D[1−g(1−P)+(1−τ)c]. Solve both quotes
/// for the market bracket τ and discount D. Require positive prices and
/// price intercept, distinct coupons and tax rates in `[0,1)`. The investor's
/// rate applies only to the taxable equivalent of the after-tax par coupon.
/// A nonpositive taxable gross return leaves the yield ratio undefined.
pub fn evaluate_mcculloch_litzenberger_tax_clientele_discount_curve<T: Real>(
    spec: &McCullochTaxClienteleCurveSpec<T>,
) -> McCullochTaxClienteleCurveAnalytics<T> {
    let c_l = spec.low_coupon_rate_c_low;
    let c_h = spec.high_coupon_rate_c_high;
    let p_l = spec.low_coupon_bond_price_p_low;
    let p_h = spec.high_coupon_bond_price_p_high;
    let tau_i = spec.marginal_income_tax_rate_tau_inc;
    let tau_g = spec.capital_gains_tax_rate_tau_cg;

    let one = T::one();
    let missing = T::from_f64(f64::NAN);
    // The coupon-price intercept, still multiplied by the coupon difference.
    let q = ScaledJetCoeff::from_f64(1.);
    let cross = |a, b| T::sum_products(&[(q, [c_h, a]), (-q, [c_l, b])]);
    let intercept = cross(p_l, p_h);
    let gap = c_h.val() - c_l.val();
    let denominator = if [p_l, p_h, c_l, c_h, tau_g]
        .iter()
        .all(Real::all_lanes_finite)
        && p_l.val() > 0.
        && p_h.val() > 0.
        && (0.0..1.0).contains(&tau_g.val())
        && gap != 0.
        && intercept.val() * gap.signum() > 0.
    {
        intercept
    } else {
        missing
    };
    let scaled = |difference| mul_ratio(one - tau_g, difference, denominator);
    let net_coupon = scaled(cross(one - p_l, one - p_h));
    let y_after_tax = net_coupon.ln_1p();
    let spread = spec.municipal_credit_liquidity_spread;
    let keep = one - tau_i;
    let muni_tsy_ratio = if !(0.0..1.0).contains(&tau_i.val()) || net_coupon.val() <= -keep.val() {
        missing
    } else if spread.same_value_and_risk(&T::zero()) {
        // The zero-rate limit is the investor's retained coupon fraction.
        use ql_math::ou_moments::log_ratio;
        keep * log_ratio(net_coupon) / log_ratio(net_coupon / keep)
    } else {
        (y_after_tax + spread) / (net_coupon / keep).ln_1p()
    };

    McCullochTaxClienteleCurveAnalytics {
        after_tax_discount_factor: one / (one + net_coupon),
        implied_marginal_tax_bracket: one - scaled(p_h - p_l),
        after_tax_zero_yield: y_after_tax,
        municipal_to_treasury_yield_ratio: muni_tsy_ratio,
    }
}
/// Input specification for the Mercurio (2018, *Risk*) & Russo & Torricelli (2019,
/// *European Journal of Operational Research* 273(2)) multi-curve IBOR–OIS credit
/// vs. funding-liquidity tenor basis decomposition engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MercurioRussoIborOisCreditLiquiditySpec<T: Real> {
    /// Overnight RFR / OIS continuously compounded rate $r_{\text{OIS}}$ (e.g., $0.034$).
    pub ois_rate_r: T,
    /// Interbank panel credit hazard intensity $\lambda_{\text{bank}}$ (e.g., $0.0045$).
    pub interbank_credit_hazard_lambda: T,
    /// Interbank panel Loss Given Default $\text{LGD}_{\text{bank}} \in (0, 1)$ (e.g., $0.60$).
    pub interbank_loss_given_default: T,
    /// Term funding-liquidity spread $\ell_{\text{liq}}(0, \tau)$ (e.g., $0.0018$).
    pub term_liquidity_spread_l: T,
    /// Credit-liquidity covariance intensity $\sigma_c \sigma_\ell \rho_{c\ell}$ (e.g., $0.0008$).
    pub credit_liquidity_covariance_gamma: T,
    /// Tenor accrual fraction $\tau$ in years (e.g., $0.50$ for 6M).
    pub accrual_tenor_tau: T,
}

/// Analytics returned by [`evaluate_mercurio_russo_ibor_ois_credit_liquidity_basis`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MercurioRussoIborOisCreditLiquidityAnalytics<T: Real> {
    /// Simple compounded OIS forward rate $F_{\text{OIS}}(0; 0, \tau) = \frac{e^{r_{\text{OIS}}\tau} - 1}{\tau}$.
    pub ois_simple_forward_rate: T,
    /// Multiplicative credit-liquidity spread factor $\beta_{\text{mult}}(\tau) > 1$.
    pub multiplicative_basis_factor: T,
    /// Pure credit-default component of the additive IBOR–OIS spread.
    pub credit_default_spread_component: T,
    /// Total equilibrium IBOR–OIS additive basis spread $L_{\text{IBOR}}(0, \tau) - F_{\text{OIS}}(0, \tau)$.
    pub total_ibor_ois_additive_basis: T,
}

/// Evaluates the Mercurio (2018) / Russo & Torricelli (2019, Eqs. 9–17) multiplicative
/// and additive IBOR–OIS basis decomposition:
/// $$1 + \tau L(0, \tau) = e^{r_{\text{OIS}}\tau} \exp\!\Big(\big(\text{LGD}_{\text{bank}}\lambda_{\text{bank}} + \ell_{\text{liq}} + \tfrac{1}{2}\gamma_{c\ell}\tau\big)\tau\Big),$$
/// separating pure panel default compensation from term funding-liquidity and covariance convexity.
pub fn evaluate_mercurio_russo_ibor_ois_credit_liquidity_basis<T: Real>(
    spec: &MercurioRussoIborOisCreditLiquiditySpec<T>,
) -> MercurioRussoIborOisCreditLiquidityAnalytics<T> {
    let tau = spec.accrual_tenor_tau;
    let r_ois = spec.ois_rate_r;
    let s_cred = spec.interbank_loss_given_default * spec.interbank_credit_hazard_lambda;
    let s_liq = spec.term_liquidity_spread_l;
    let cov_adj = T::from_f64(0.5) * spec.credit_liquidity_covariance_gamma * tau;

    let simple = |r: T| r * decay_ratio(-r * tau);
    let total = s_cred + s_liq + cov_adj;
    let gross = (r_ois * tau).exp();
    MercurioRussoIborOisCreditLiquidityAnalytics {
        ois_simple_forward_rate: simple(r_ois),
        multiplicative_basis_factor: (total * tau).exp(),
        credit_default_spread_component: gross * simple(s_cred),
        total_ibor_ois_additive_basis: gross * simple(total),
    }
}
/// Input specification for the Lyashenko & Mercurio (2019, *Risk*, *"Looking Forward to
/// Backward-Looking Rates: A Modeling Framework for Term Rates Replaced by Overnight
/// Averages"*) Extended-FMM overnight RFR in-arrears vs. in-advance caplet convexity engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LyashenkoMercurioRfrInArrearsCapletSpec<T: Real> {
    /// Initial forward overnight RFR term rate $F_{i,0} > 0$ over $[T_{i-1}, T_i]$ (e.g., $0.042$).
    pub forward_rfr_rate_f0: T,
    /// Caplet strike rate $K > 0$ (e.g., $0.040$).
    pub strike_rate_k: T,
    /// Accrual start date $T_{i-1} > 0$ in years (e.g., $0.50$).
    pub fixing_start_years_t_prev: T,
    /// Accrual period year fraction $\tau_i = T_i - T_{i-1} > 0$ (e.g., $0.25$).
    pub accrual_fraction_tau: T,
    /// Pre-accrual Black volatility $\sigma_i \ge 0$ of the forward rate (e.g., $0.24$).
    pub rfr_forward_volatility_sigma: T,
    /// Discount factor $P(0, T_i) \in (0, 1)$ to payment date $T_i$ (e.g., $0.968$).
    pub discount_factor_p_ti: T,
}

/// Analytics returned by [`evaluate_lyashenko_mercurio_rfr_in_arrears_caplet_convexity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LyashenkoMercurioRfrInArrearsCapletAnalytics<T: Real> {
    /// Effective annualized Black volatility $\sigma_{\text{eff,arr}} = \sigma_i\sqrt{\frac{T_{i-1} + \tau_i / 3}{T_{i-1} + \tau_i}}$.
    pub effective_in_arrears_volatility: T,
    /// Integrated variance pickup ratio $V_{\text{arr}} / V_{\text{adv}} = 1 + \frac{\tau_i}{3 T_{i-1}} > 1$.
    pub in_arrears_variance_pickup_ratio: T,
    /// Early-settlement in-advance convexity adjustment $\Delta F_{\text{conv}}^{\text{bps}}$ in basis points.
    pub in_arrears_convexity_adjustment_bps: T,
    /// Present value of the backward-looking in-arrears RFR caplet per $100$ notional.
    pub in_arrears_rfr_caplet_pv: T,
}

/// Evaluates the Lyashenko & Mercurio (2019, §3–§4) Extended-FMM linear volatility decay
/// inside the accrual period $[T_{i-1}, T_i]$, yielding integrated in-arrears variance:
/// $$V_{\text{arr}} = \sigma_i^2\left(T_{i-1} + \frac{1}{3}\tau_i\right), \qquad V_{\text{adv}} = \sigma_i^2 T_{i-1},$$
/// early-payment convexity spread $\Delta F_{\text{conv}} = \frac{\tau_i F_{i,0}^2}{1 + \tau_i F_{i,0}}\sigma_i^2 T_{i-1}$,
/// and Black-76 in-arrears RFR caplet present value per $100$ par notional.
pub fn evaluate_lyashenko_mercurio_rfr_in_arrears_caplet_convexity<T: Real>(
    spec: &LyashenkoMercurioRfrInArrearsCapletSpec<T>,
) -> LyashenkoMercurioRfrInArrearsCapletAnalytics<T> {
    let f0 = spec.forward_rfr_rate_f0;
    let k = spec.strike_rate_k;
    let t_prev = spec.fixing_start_years_t_prev;
    let tau = spec.accrual_fraction_tau;
    let sig = spec.rfr_forward_volatility_sigma;
    let df = spec.discount_factor_p_ti;

    let t_eff = t_prev + tau / 3.;
    let t_end = t_prev + tau;
    let sig2 = sig * sig;
    let sig_eff = sig * (t_eff / t_end).sqrt();
    let var_ratio = T::one() + tau / (T::from_f64(3.0) * t_prev);

    let conv_adj = (tau * f0 * f0 / (T::one() + tau * f0)) * sig2 * t_prev;
    let conv_bps = T::from_f64(10_000.0) * conv_adj;

    let caplet_pv = black76_price(f0, k, sig, t_eff, df * 100. * tau, true);

    LyashenkoMercurioRfrInArrearsCapletAnalytics {
        effective_in_arrears_volatility: sig_eff,
        in_arrears_variance_pickup_ratio: var_ratio,
        in_arrears_convexity_adjustment_bps: conv_bps,
        in_arrears_rfr_caplet_pv: caplet_pv,
    }
}
/// Input specification for the Bianchetti (2010, *Risk* 23(8)) & Mercurio
/// (2010, *International Journal of Theoretical and Applied Finance* 13(1))
/// Multi-Curve FRA Quanto-Basis Convexity Adjustment engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BianchettiMercurioMultiCurveFraQuantoSpec<T: Real> {
    /// OIS discounting forward rate $F_D(0; T_1, T_2)$ over $[T_1, T_2]$.
    pub ois_forward_rate_f_d: T,
    /// Additive IBOR-OIS forward funding spread $S_0(T_1, T_2) > 0$.
    pub ibor_funding_spread_s0: T,
    /// Fixed FRA contract rate $K$.
    pub fixed_fra_rate_k: T,
    /// Annual relative OIS forward rate volatility $\sigma_D > 0$.
    pub ois_forward_volatility_sigma_d: T,
    /// Annual relative funding spread volatility $\sigma_S > 0$.
    pub spread_volatility_sigma_s: T,
    /// Correlation between OIS forward rate and funding spread $\rho_{DS} \in (-1,1)$.
    pub ois_spread_correlation_rho: T,
    /// Fixing time in years $T_1 > 0$.
    pub fixing_time_years_t1: T,
    /// Accrual year fraction $\tau = T_2 - T_1 > 0$.
    pub accrual_fraction_tau: T,
}

/// Analytics returned by [`evaluate_bianchetti_mercurio_multi_curve_fra_quanto_convexity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BianchettiMercurioMultiCurveFraQuantoAnalytics<T: Real> {
    /// Classical single-curve textbook forward IBOR rate $L_0 = F_D + S_0$.
    pub textbook_forward_ibor_rate: T,
    /// Textbook forward minus adjusted par FRA rate in annual decimal units.
    pub multi_curve_quanto_convexity_adjustment: T,
    /// Convexity-adjusted par FRA rate $R_{\text{FRA}}^{\text{BM}}$.
    pub adjusted_par_fra_rate: T,
    /// OIS-discounted value per unit notional, receiving floating and paying fixed.
    pub multi_curve_payer_fra_pv: T,
}

/// Start-settled FRA with a local second-order basis adjustment.
/// Assume a flat continuous discount rate F to fixing T1, then simple
/// OIS accrual `1 + tau * F` to T2. The OIS forward F and spread S are
/// martingales under the T2 measure with relative volatility inputs.
/// For L = F + S the upfront payoff is weighted by
/// `w = (1 + tau * F) / (1 + tau * L)` under that measure.
/// Approximate par by `L + cov(L, w) / w` through second order in volatility.
/// Use positive simple accrual factors and the adjusted par rate in settlement.
pub fn evaluate_bianchetti_mercurio_multi_curve_fra_quanto_convexity<T: Real>(
    spec: &BianchettiMercurioMultiCurveFraQuantoSpec<T>,
) -> BianchettiMercurioMultiCurveFraQuantoAnalytics<T> {
    let fd = spec.ois_forward_rate_f_d;
    let s0 = spec.ibor_funding_spread_s0;
    let l0 = fd + s0;
    let tau = spec.accrual_fraction_tau.max_val(T::zero());
    let t1 = spec.fixing_time_years_t1.max_val(T::zero());
    let rho = spec
        .ois_spread_correlation_rho
        .max_val(-T::one())
        .min_val(T::one());
    let a = fd * spec.ois_forward_volatility_sigma_d.max_val(T::zero());
    let b = s0 * spec.spread_volatility_sigma_s.max_val(T::zero());
    // Separate the two contributions so a zero funding spread cancels exactly.
    let f_loading = tau * s0 / (tau * fd + 1.);
    let delta_bm = tau * t1 * (b * (b + rho * a) - f_loading * a * (a + rho * b)) / (tau * l0 + 1.);
    let par_fra = l0 - delta_bm;
    // Keep an exact quoted par tie while preserving the displacement
    // when the strike is close to the textbook forward.
    let k = spec.fixed_fra_rate_k;
    let gap = if par_fra.val() == k.val() {
        par_fra - k
    } else {
        (l0 - k) - delta_bm
    };
    let pv = (-fd * t1).exp() * tau * gap / (tau * par_fra + 1.);

    BianchettiMercurioMultiCurveFraQuantoAnalytics {
        textbook_forward_ibor_rate: l0,
        multi_curve_quanto_convexity_adjustment: delta_bm,
        adjusted_par_fra_rate: par_fra,
        multi_curve_payer_fra_pv: pv,
    }
}

/// Input specification for the Klingler & Syrstad (2021, *Journal of Financial
/// Economics* 141(2), "Life After LIBOR") & Schrimpf & Sushko (2019, *BIS Quarterly Review*)
/// Repo-Backed SOFR Quarter-End Balance-Sheet Spike & Credit-Sensitive Term Spread engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KlinglerSyrstadSofrRepoSpecialnessSpikeSpec<T: Real> {
    /// Baseline OIS / Fed Funds policy rate $r_{\text{OIS}}$.
    pub ois_policy_rate_r_ois: T,
    /// Treasury collateral scarcity / specialness downward pull $s_{\text{spec}} > 0$.
    pub treasury_collateral_specialness_s_spec: T,
    /// Primary dealer Treasury inventory congestion share $q_{\text{dealer}} > 0$.
    pub dealer_treasury_inventory_congestion_q: T,
    /// Quarter-end G-SIB leverage ratio window-dressing spike amplitude $A_{\text{QE}} > 0$.
    pub quarter_end_balance_sheet_spike_a_qe: T,
    /// Fraction of accrual window exposed to quarter/year-end reporting dates $\omega_{\text{QE}} \in [0, 1]$.
    pub reporting_date_weight_omega_qe: T,
    /// Unsecured wholesale bank credit-sensitive funding spread $s_{\text{credit}} > 0$.
    pub bank_credit_sensitive_spread_s_cr: T,
    /// Repo rate volatility $\sigma_{\text{repo}} > 0$.
    pub repo_rate_volatility_sigma_repo: T,
    /// Tenor in years $\tau > 0$.
    pub tenor_years_tau: T,
}

/// Analytics returned by [`evaluate_klingler_syrstad_sofr_repo_balance_sheet_spike`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KlinglerSyrstadSofrRepoSpecialnessSpikeAnalytics<T: Real> {
    /// Normal-day secured SOFR rate $r_{\text{SOFR}}^{\text{norm}}$ reflecting collateral specialness vs. dealer inventory congestion.
    pub normal_day_secured_sofr_rate: T,
    /// Expected quarter-end balance-sheet repo rate spike contribution $\Delta r_{\text{QE}}$.
    pub expected_quarter_end_repo_spike_bps: T,
    /// Term SOFR rate incorporating compounding convexity and reporting-date spikes $R_{\text{SOFR}}(\tau)$.
    pub compounded_term_sofr_rate: T,
    /// Credit-sensitive vs. secured SOFR basis wedge $B_{\text{credit-SOFR}}$ in basis points.
    pub credit_vs_sofr_term_basis_bps: T,
}

/// Evaluates the Klingler & Syrstad (2021, *JFE* 141(2)) and Schrimpf & Sushko
/// (2019, *BIS*) secured reference rate model decomposing SOFR into Treasury
/// collateral specialness, dealer inventory congestion, quarter-end G-SIB
/// balance-sheet spikes, and the credit-sensitive funding wedge.
#[inline(always)]
pub fn evaluate_klingler_syrstad_sofr_repo_balance_sheet_spike<T: Real>(
    spec: &KlinglerSyrstadSofrRepoSpecialnessSpikeSpec<T>,
) -> KlinglerSyrstadSofrRepoSpecialnessSpikeAnalytics<T> {
    let r_ois = spec.ois_policy_rate_r_ois;
    let q_deal = spec
        .dealer_treasury_inventory_congestion_q
        .max_val(T::zero());
    let special = spec
        .treasury_collateral_specialness_s_spec
        .max_val(T::zero())
        * (T::one() - q_deal * 0.35);
    let tau = spec.tenor_years_tau.max_val(T::zero());
    let r_sofr_norm = r_ois - special;
    let qe_spike = fraction(spec.reporting_date_weight_omega_qe)
        * spec.quarter_end_balance_sheet_spike_a_qe.max_val(T::zero())
        * (q_deal + 1.);
    let qe_spike_bps = qe_spike * 1e4;
    let vol = spec.repo_rate_volatility_sigma_repo.max_val(T::zero());
    let conv_adj = vol * vol * tau * 0.5;
    let term_sofr = r_sofr_norm + qe_spike + conv_adj;
    // The local term credit proxy includes a policy-rate rollover loading.
    let credit_addon = r_ois * 0.01 * tau
        + spec.bank_credit_sensitive_spread_s_cr.max_val(T::zero()) * (tau * 0.20 + 1.);
    let basis_bps = (credit_addon + special - qe_spike - conv_adj) * 1e4;

    KlinglerSyrstadSofrRepoSpecialnessSpikeAnalytics {
        normal_day_secured_sofr_rate: r_sofr_norm,
        expected_quarter_end_repo_spike_bps: qe_spike_bps,
        compounded_term_sofr_rate: term_sofr,
        credit_vs_sofr_term_basis_bps: basis_bps,
    }
}

/// Input specification for the Nakamura & Steinsson (2018, *Quarterly Journal
/// of Economics* 133(3), 1283–1330, "High-Frequency Identification of Monetary
/// Non-Neutrality: The Information Effect") FOMC Information Effect vs. Real
/// Interest Rate Shock Decomposition across Nominal and TIPS Forward Curves.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NakamuraSteinssonFomcInformationEffectSpec<T: Real> {
    /// 30-minute FOMC policy news composite shock $\Delta s_{\text{NS}}$ (in rate units).
    pub policy_news_composite_shock_ds: T,
    /// Fraction of policy news driven by Fed macroeconomic growth information $\omega_{\text{info}} \in [0, 1]$.
    pub fed_information_share_omega: T,
    /// Natural real rate loading on Fed growth news $\psi_{\text{nat}} > 0$.
    pub natural_rate_information_loading_psi: T,
    /// Natural rate information persistence decay $\kappa_{\text{info}} > 0$.
    pub information_decay_kappa_info: T,
    /// Conventional monetary real-rate gap mean-reversion speed $\kappa_{\text{mp}} > 0$.
    pub monetary_gap_decay_kappa_mp: T,
    /// Break-even inflation loading on positive Fed growth news $\gamma_{\text{inf}} > 0$.
    pub information_inflation_loading_gamma_inf: T,
    /// Conventional monetary tightening disinflation loading $\gamma_{\text{mp}} > 0$.
    pub monetary_disinflation_loading_gamma_mp: T,
    /// Forward curve maturity horizon in years $\tau > 0$.
    pub maturity_years_tau: T,
}

/// Analytics returned by [`evaluate_nakamura_steinsson_fomc_information_effect`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NakamuraSteinssonFomcInformationEffectAnalytics<T: Real> {
    /// Fed information natural real forward rate revision $\Delta r_t^*(\tau)$ (in bps).
    pub natural_real_rate_revision_bps: T,
    /// Conventional monetary policy real-rate gap shock $\Delta \tilde{r}_t(\tau)$ (in bps).
    pub monetary_real_rate_gap_shock_bps: T,
    /// Total TIPS real forward rate response $\Delta r_t^{\text{TIPS}}(\tau)$ (in bps).
    pub tips_real_forward_rate_response_bps: T,
    /// Break-even inflation forward response $\Delta \pi_t^{\text{BEI}}(\tau)$ (in bps).
    pub breakeven_inflation_forward_response_bps: T,
    /// Nominal Treasury forward rate response $\Delta f_t^{\text{nom}}(\tau)$ (in bps).
    pub nominal_forward_rate_response_bps: T,
}

/// Evaluates the Nakamura & Steinsson (2018, *QJE* 133(3)) decomposition of
/// high-frequency FOMC policy news $\Delta s_{\text{NS}}$ into a **Fed
/// macroeconomic information component** (which raises expected natural real
/// rates $\Delta r_t^*(\tau)$ and break-even inflation $\Delta \pi_t^{\text{BEI}}(\tau)$)
/// and a **conventional monetary tightening component** (which raises the real
/// interest rate gap $\Delta \tilde{r}_t(\tau)$ while lowering expected inflation):
/// $$\Delta r_t^{\text{TIPS}}(\tau) = \omega_{\text{info}} \psi_{\text{nat}} e^{-\kappa_{\text{info}}\tau}\Delta s_{\text{NS}} + (1 - \omega_{\text{info}})\frac{1 - e^{-\kappa_{\text{mp}}\tau}}{\kappa_{\text{mp}}\tau}\Delta s_{\text{NS}},$$
/// $$\Delta \pi_t^{\text{BEI}}(\tau) = \left[\gamma_{\text{inf}}\omega_{\text{info}} e^{-\kappa_{\text{info}}\tau} - \gamma_{\text{mp}}(1 - \omega_{\text{info}})e^{-\kappa_{\text{mp}}\tau}\right]\Delta s_{\text{NS}}.$$
#[inline]
pub fn evaluate_nakamura_steinsson_fomc_information_effect<T: Real>(
    spec: &NakamuraSteinssonFomcInformationEffectSpec<T>,
) -> NakamuraSteinssonFomcInformationEffectAnalytics<T> {
    let one = T::one();
    let bps = T::from_f64(10_000.0);

    let ds = spec.policy_news_composite_shock_ds;
    let omega = fraction(spec.fed_information_share_omega);
    let psi = spec.natural_rate_information_loading_psi.max_val(T::zero());
    let k_info = spec.information_decay_kappa_info.max_val(T::zero());
    let k_mp = spec.monetary_gap_decay_kappa_mp.max_val(T::zero());
    let g_inf = spec
        .information_inflation_loading_gamma_inf
        .max_val(T::zero());
    let g_mp = spec
        .monetary_disinflation_loading_gamma_mp
        .max_val(T::zero());
    let tau = spec.maturity_years_tau.max_val(T::zero());

    let exp_info = (-(k_info * tau)).exp();
    let k_mp_tau = k_mp * tau;
    let exp_mp = (-k_mp_tau).exp();
    let ns_mp = decay_ratio(k_mp_tau);

    let dr_nat = omega * psi * exp_info * ds;
    let dr_gap = (one - omega) * ns_mp * ds;
    let dr_tips = dr_nat + dr_gap;

    let d_bei = (g_inf * omega * exp_info - g_mp * (one - omega) * exp_mp) * ds;
    let df_nom = dr_tips + d_bei;

    NakamuraSteinssonFomcInformationEffectAnalytics {
        natural_real_rate_revision_bps: dr_nat * bps,
        monetary_real_rate_gap_shock_bps: dr_gap * bps,
        tips_real_forward_rate_response_bps: dr_tips * bps,
        breakeven_inflation_forward_response_bps: d_bei * bps,
        nominal_forward_rate_response_bps: df_nom * bps,
    }
}

/// Input specification for the Duffie & Singleton (1997, *Journal of Finance*
/// 52(4), 1287–1321, "An Econometric Model of the Term Structure of
/// Interest-Rate Swap Yields") Default-and-Liquidity Adjusted Swap Spread
/// Decomposition.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuffieSingletonSwapSpreadCreditLiquiditySpec<T: Real> {
    /// Instantaneous interbank credit mean-loss rate $s_t^{\text{cred}} = h_t L_t > 0$.
    pub spot_interbank_credit_loss_rate_sc: T,
    /// Long-run interbank credit loss rate $\theta_c > 0$.
    pub long_run_credit_loss_rate_theta_c: T,
    /// Credit factor mean-reversion speed $\kappa_c > 0$.
    pub credit_mean_reversion_kappa_c: T,
    /// Instantaneous Treasury repo specialness / liquidity convenience yield $l_t > 0$.
    pub spot_treasury_specialness_convenience_sl: T,
    /// Long-run Treasury liquidity convenience yield $\theta_l > 0$.
    pub long_run_liquidity_convenience_theta_l: T,
    /// Liquidity factor mean-reversion speed $\kappa_l > 0$.
    pub liquidity_mean_reversion_kappa_l: T,
    /// Correlation-scaled joint credit-liquidity volatility product $\psi_{\text{cov}} = \rho_{c,l}\sigma_c\sigma_l$.
    pub credit_liquidity_covariance_psi: T,
    /// Swap maturity horizon in years $\tau > 0$.
    pub maturity_years_tau: T,
}

/// Analytics returned by [`evaluate_duffie_singleton_swap_spread_credit_liquidity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuffieSingletonSwapSpreadCreditLiquidityAnalytics<T: Real> {
    /// Interbank counterparty credit component of the $\tau$-year swap spread (in bps).
    pub swap_spread_credit_component_bps: T,
    /// Treasury repo specialness / convenience-yield component of the $\tau$-year swap spread (in bps).
    pub swap_spread_liquidity_convenience_component_bps: T,
    /// Joint credit-liquidity convexity adjustment (in bps).
    pub joint_convexity_adjustment_bps: T,
    /// Approximate $\tau$-year swap yield spread over Treasury yield $S_t^{\text{swap}}(\tau)$ (in bps).
    pub total_swap_spread_bps: T,
}

/// Yield-spread approximation to the Duffie–Singleton adjusted short rate.
/// The only convexity input is joint OU covariance. Its yield contribution
/// is $-\psi\int_0^\tau B_c(u)B_\ell(u)\,du/\tau$, with
/// $B_i(u)=(1-e^{-\kappa_i u})/\kappa_i$. Individual variance inputs
/// are absent. A par swap quote also requires discounts and a payment schedule.
#[inline]
pub fn evaluate_duffie_singleton_swap_spread_credit_liquidity<T: Real>(
    spec: &DuffieSingletonSwapSpreadCreditLiquiditySpec<T>,
) -> DuffieSingletonSwapSpreadCreditLiquidityAnalytics<T> {
    let tau = spec.maturity_years_tau.max_val(T::zero());
    let x = spec.credit_mean_reversion_kappa_c.max_val(T::zero()) * tau;
    let y = spec.liquidity_mean_reversion_kappa_l.max_val(T::zero()) * tau;
    let cred_bps = mean_reverting_average(
        spec.spot_interbank_credit_loss_rate_sc.max_val(T::zero()),
        spec.long_run_credit_loss_rate_theta_c.max_val(T::zero()),
        x,
    ) * 1e4;
    let liq_bps = mean_reverting_average(
        spec.spot_treasury_specialness_convenience_sl
            .max_val(T::zero()),
        spec.long_run_liquidity_convenience_theta_l
            .max_val(T::zero()),
        y,
    ) * 1e4;
    let conv_bps =
        -spec.credit_liquidity_covariance_psi * tau * tau * integrated_b_product(x, y, 1.) * 1e4;
    let tot_bps = cred_bps + liq_bps + conv_bps;

    DuffieSingletonSwapSpreadCreditLiquidityAnalytics {
        swap_spread_credit_component_bps: cred_bps,
        swap_spread_liquidity_convenience_component_bps: liq_bps,
        joint_convexity_adjustment_bps: conv_bps,
        total_swap_spread_bps: tot_bps,
    }
}

/// Input specification for the Ang & Piazzesi (2003, *Journal of Monetary
/// Economics* 50(4), 745–787, "A No-Arbitrage Vector Autoregression of Term
/// Structure Dynamics with Macroeconomic and Latent Variables") Macro-VAR
/// Affine Term Structure Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AngPiazzesiMacroVarTermStructureSpec<T: Real> {
    /// Standardized inflation macro factor $f_{t,1}^{o} = \pi_t$.
    pub inflation_factor_pi: T,
    /// Standardized real activity macro factor $f_{t,2}^{o} = y_{g,t}$.
    pub real_activity_factor_yg: T,
    /// Latent term-structure level/slope factor $f_{t}^{u} = L_t$.
    pub latent_level_slope_factor_l: T,
    /// Physical macro-VAR quarterly persistence $\phi_{\text{macro}}^{\mathbb{P}} \in [0, 1]$.
    pub physical_macro_persistence_phi_p: T,
    /// Time-varying market price of risk slope $\lambda_1$ shifting $\phi^{\mathbb{Q}} = \phi^{\mathbb{P}} - \sigma_X \lambda_1$.
    pub market_price_of_risk_slope_lambda1: T,
    /// Unconditional annualized Taylor-rule short-rate intercept $\delta_0 > 0$.
    pub unconditional_short_rate_delta0: T,
    /// Maturity horizon in quarters $n > 0$.
    pub maturity_quarters_n: T,
}

/// Analytics returned by [`evaluate_ang_piazzesi_macro_var_term_structure`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AngPiazzesiMacroVarTermStructureAnalytics<T: Real> {
    /// Annualized Taylor-rule instantaneous short rate $r_t$ (in bps).
    pub short_rate_taylor_rule_bps: T,
    /// Observable macroeconomic factor contribution to the $n$-quarter yield (in bps).
    pub macro_factor_yield_contribution_bps: T,
    /// Unobservable latent factor contribution to the $n$-quarter yield (in bps).
    pub latent_factor_yield_contribution_bps: T,
    /// Conditional-mean Macro-VAR $n$-quarter nominal yield $y_{t,n}^{\text{AP}}$ (in bps).
    pub model_implied_nominal_yield_bps: T,
    /// Macro-VAR term premium (difference between $\mathbb{Q}$-yield and $\mathbb{P}$-expectations yield, in bps).
    pub macro_var_term_premium_bps: T,
}

// Geometric average and the part that varies with persistence. Subtract
// quarter zero analytically before differencing near n = 1 or p = 0.
fn persistence_average<T: Real>(p: T, n: T) -> (T, T) {
    let tail = if p.val() == 0. || (p.val() <= 0.5 && (n.val() - 1.).abs() >= 0.25) {
        (p - p.pow(n)) / (T::one() - p)
    } else {
        let x = -p.ln();
        p * (n - 1.) * decay_ratio((n - 1.) * x) / decay_ratio(x)
    };
    if n.val() < 0.5 && p.val() > 0. {
        let x = -p.ln();
        (decay_ratio(n * x) / decay_ratio(x), tail / n)
    } else {
        ((tail + 1.) / n, tail / n)
    }
}

pub(super) fn macro_loading<T: Real>(p: T, shift: T, n: T) -> (T, T) {
    if n.val() <= 0. || ![p, shift, n].iter().all(|x| x.all_lanes_finite()) {
        let nan = T::from_f64(f64::NAN);
        return (nan, nan);
    }
    let p = fraction(p);
    let (q, shift) = if shift.val() < -p.val() {
        (T::zero(), -p)
    } else if shift.val() > 1. - p.val() {
        (T::one(), T::one() - p)
    } else {
        (p + shift, shift)
    };
    if n.val().fract() == 0. && n.val() <= f64::from(u32::MAX) {
        // Double the number of quarters using S(2k) = S(k)(1+p^k).
        // Keep Q−P differences through the recursion even when q rounds to p.
        let count = n.val() as u32;
        let (mut value, mut change) = (T::one(), T::zero());
        let (mut a, mut b, mut delta) = (p, q, shift);
        for bit in (0..count.ilog2()).rev() {
            change = change * (a + 1.) + value * delta;
            value *= b + 1.;
            delta *= a + b;
            a *= a;
            b *= b;
            if count & (1 << bit) != 0 {
                change += delta;
                value += b;
                delta = delta * p + b * shift;
                a *= p;
                b *= q;
            }
        }
        if n.has_nonzero_derivative_lanes() {
            // Retain the analytic horizon variation at an integral tenor.
            let fraction = n - n.val();
            let extra = |base: T, power: T| {
                if base.val() == 0. {
                    T::zero()
                } else {
                    let x = -base.ln();
                    power * fraction * decay_ratio(fraction * x) / decay_ratio(x)
                }
            };
            let f = extra(q, b);
            value += f;
            change += f - extra(p, a);
        }
        return (value / n, change / n);
    }
    let (value, tail) = persistence_average(q, n);
    if shift.val() == 0. && !shift.has_nonzero_derivative_lanes() {
        return (value, T::zero());
    }
    let change =
        if shift.val() != 0. && shift.val().abs() * n.val().max(1.) < p.val().min(q.val()) * 1e-3 {
            // Integrate the loading slope for nearly identical paths.
            let mut slope = T::zero();
            let order = (T::derivative_order().div_ceil(2) + 2).max(3);
            for (u, w) in ql_math::quadrature::gauss_legendre(order).unit_interval() {
                let at = ql_ad::Jet1::<T>::variable(shift.mul_add(T::from_f64(u), p));
                slope += persistence_average(at, ql_ad::Jet1::constant(n)).1.dv * w;
            }
            slope * shift
        } else {
            let (old, old_tail) = persistence_average(p, n);
            if n.val() < 0.5 && tail.val().min(old_tail.val()) < -0.5 / n.val() {
                value - old
            } else {
                tail - old_tail
            }
        };
    (value, change)
}

/// Ang–Piazzesi-inspired conditional-mean reduction. Both measures
/// use the same Taylor rule, with shifted persistence bounded to `[0,1]`.
/// The first observation is today's short rate. No innovation covariance
/// is supplied, so no additional Jensen adjustment is assumed.
/// Nonpositive tenors and nonfinite inputs give NaN in affected loadings.
#[inline]
pub fn evaluate_ang_piazzesi_macro_var_term_structure<T: Real>(
    spec: &AngPiazzesiMacroVarTermStructureSpec<T>,
) -> AngPiazzesiMacroVarTermStructureAnalytics<T> {
    let bps = T::from_f64(1e4);
    let d0 = spec.unconditional_short_rate_delta0;
    let n = spec.maturity_quarters_n;
    let lambda = spec.market_price_of_risk_slope_lambda1;
    let phi_p = spec.physical_macro_persistence_phi_p;
    let phi_l = T::from_f64(0.92);
    let macro_state = spec.inflation_factor_pi * 0.58 + spec.real_activity_factor_yg * 0.36;
    let latent_state = spec.latent_level_slope_factor_l * 0.72;
    let r_short = d0 + macro_state + latent_state;

    let (b_macro_q, delta_macro) = macro_loading(phi_p, lambda * -0.08, n);
    let (b_lat_q, delta_lat) = macro_loading(phi_l, lambda * -0.05, n);
    let macro_contrib = b_macro_q * macro_state;
    let latent_contrib = b_lat_q * latent_state;
    let y_q = d0 + macro_contrib + latent_contrib;
    let term_prem = delta_macro * macro_state + delta_lat * latent_state;

    AngPiazzesiMacroVarTermStructureAnalytics {
        short_rate_taylor_rule_bps: bps * r_short,
        macro_factor_yield_contribution_bps: bps * macro_contrib,
        latent_factor_yield_contribution_bps: bps * latent_contrib,
        model_implied_nominal_yield_bps: bps * y_q,
        macro_var_term_premium_bps: bps * term_prem,
    }
}

/// Specification for the Dai, Singleton & Yang (2007, *Review of Financial Studies*
/// 20(5), 1669–1706) regime-shifting dynamic term structure model where the
/// market price of regime-shift risk drives a wedge between physical and
/// risk-neutral transition probabilities.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DaiSingletonYangRegimeShiftTermStructureSpec<T: Real> {
    /// Low-volatility regime baseline yield $y_L^{(n)}$ (decimal, e.g., `0.032`).
    pub low_vol_regime_yield: T,
    /// High-volatility regime baseline yield $y_H^{(n)}$ (decimal, e.g., `0.054`).
    pub high_vol_regime_yield: T,
    /// Physical regime transition probability $p_{LH}^{\mathbb{P}} \in [0, 1]$ (e.g., `0.12`).
    pub physical_transition_prob: T,
    /// Market price of regime-shift risk $\gamma_{LH}$ (e.g., `0.65`).
    pub regime_shift_risk_price: T,
    /// Within-regime diffusive Gaussian risk premium $rp_{\text{diff}}$ (decimal, e.g., `0.0035`).
    pub diffusive_risk_premium: T,
    /// Bond maturity $n$ in years (e.g., `10.0`).
    pub maturity_years: T,
}

/// Analytics returned by [`evaluate_dai_singleton_yang_regime_shift_term_structure`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DaiSingletonYangRegimeShiftTermStructureAnalytics<T: Real> {
    /// Risk-neutral transition probability $p_{LH}^{\mathbb{Q}} \in [0, 1]$.
    pub risk_neutral_transition_prob: T,
    /// Regime-shift term premium component in basis points.
    pub regime_shift_term_premium_bps: T,
    /// Within-regime diffusive term premium component in basis points.
    pub diffusive_term_premium_bps: T,
    /// Total term premium $\text{TP}_{\text{regime}} + \text{TP}_{\text{diff}}$ in basis points.
    pub total_term_premium_bps: T,
    /// Regime-weighted model yield in basis points.
    pub regime_weighted_yield_bps: T,
}

/// Two-state scenario inspired by Dai, Singleton & Yang (2007).
/// The risk price is the additive change in log odds. The transition-weighted
/// yield uses the full tilted probability. Only the reported regime premium
/// uses the illustrative horizon weight $1-e^{-0.25n}$.
#[inline]
pub fn evaluate_dai_singleton_yang_regime_shift_term_structure<T: Real>(
    spec: &DaiSingletonYangRegimeShiftTermStructureSpec<T>,
) -> DaiSingletonYangRegimeShiftTermStructureAnalytics<T> {
    let y_l = spec.low_vol_regime_yield;
    let y_h = spec.high_vol_regime_yield;
    let p = fraction(spec.physical_transition_prob);
    let q = T::one() - p;
    let gamma = spec.regime_shift_risk_price;
    let n = spec.maturity_years.max_val(T::zero());

    // Tilt the odds, evaluating only a nonpositive exponential. Compute the
    // change directly so a small risk price survives rounding of the probability.
    let (p_q, q_q, change) = if p.val() == 0. || q.val() == 0. {
        (p, q, T::zero())
    } else if gamma.val() >= 0. {
        let w = q * (-gamma).exp();
        let sum = p + w;
        (p / sum, w / sum, -(p / sum) * q * (-gamma).exp_m1())
    } else {
        let w = p * gamma.exp();
        let sum = q + w;
        (w / sum, q / sum, (q / sum) * p * gamma.exp_m1())
    };
    let horizon_decay = -(-n * 0.25).exp_m1();
    let regime_tp_bps = change * (y_h - y_l) * horizon_decay * 1e4;
    let diff_tp_bps = spec.diffusive_risk_premium * n.sqrt() * 1e4;
    let total_tp_bps = regime_tp_bps + diff_tp_bps;
    let weighted_yield_bps = (q_q * y_l + p_q * y_h) * 1e4 + diff_tp_bps;

    DaiSingletonYangRegimeShiftTermStructureAnalytics {
        risk_neutral_transition_prob: p_q,
        regime_shift_term_premium_bps: regime_tp_bps,
        diffusive_term_premium_bps: diff_tp_bps,
        total_term_premium_bps: total_tp_bps,
        regime_weighted_yield_bps: weighted_yield_bps,
    }
}
/// Inputs for the Balduzzi, Das, Foresi & Sundaram central-tendency reduction
/// $$dr_t = \kappa_r(\theta_t - r_t)\,dt + \sqrt{v_t}\,dW_{r,t},\quad d\theta_t = \kappa_\theta(\bar{\theta} - \theta_t)\,dt + \sigma_\theta\,dW_{\theta,t}.$$
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BalduzziDasForesiSundaramCentralTendencySpec<T: Real> {
    /// Current instantaneous short rate $r_t$ (e.g., `0.042`).
    pub short_rate: T,
    /// Stochastic central tendency factor $\theta_t$ (e.g., `0.048`).
    pub central_tendency_theta: T,
    /// Instantaneous short-rate variance factor $v_t$ (e.g., `0.00018`).
    pub short_rate_variance: T,
    /// Fast short-rate mean-reversion speed $\kappa_r$ (e.g., `1.35`).
    pub short_rate_mean_reversion: T,
    /// Slow central-tendency mean-reversion speed $\kappa_\theta$ (e.g., `0.24`).
    pub central_tendency_mean_reversion: T,
    /// Bond maturity $\tau$ in years (e.g., `7.0`).
    pub maturity_years: T,
}

/// Analytics returned by [`evaluate_balduzzi_das_foresi_sundaram_central_tendency_yield`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BalduzziDasForesiSundaramCentralTendencyAnalytics<T: Real> {
    /// Short-rate affine loading $B_r(\tau)/\tau$.
    pub short_rate_loading: T,
    /// Central-tendency affine loading $B_\theta(\tau)/\tau$.
    pub central_tendency_loading: T,
    /// Variance convexity loading $B_v(\tau)/\tau$.
    pub variance_convexity_loading: T,
    /// Reduced BDFS zero-coupon bond yield $y(\tau)$ in basis points.
    pub model_zero_yield_bps: T,
}

// Long-run weight at small x and y. Expand the divided difference of
// decay_moment2 directly, starting at xy/6 − xy(x+y)/24.
fn small_anchor<T: Real>(x: T, y: T) -> T {
    let (mut h, mut power) = (T::one(), T::one());
    let mut coefficient = 1. / 6.;
    let mut sum = T::from_f64(coefficient);
    for k in 1..=16 {
        power *= y;
        h = x * h + power;
        coefficient /= -f64::from(k + 3);
        sum += h * coefficient;
    }
    x * y * sum
}

/// Reduced Balduzzi–Das–Foresi–Sundaram yield with a 4.5% long-run anchor.
/// The supplied short-rate variance is frozen. There is no independent
/// tendency diffusion input. The integrated Gaussian rate therefore gives
/// a convexity deduction of $v\int_0^\tau B_r(u)^2\,du/(2\tau)$.
#[inline(always)]
pub fn evaluate_balduzzi_das_foresi_sundaram_central_tendency_yield<T: Real>(
    spec: &BalduzziDasForesiSundaramCentralTendencySpec<T>,
) -> BalduzziDasForesiSundaramCentralTendencyAnalytics<T> {
    let tau = spec.maturity_years.max_val(T::zero());
    let x = spec.short_rate_mean_reversion.max_val(T::zero()) * tau;
    let y = spec.central_tendency_mean_reversion.max_val(T::zero()) * tau;
    let (b_r, drift) = mean_reverting_weights(x);
    let (b_theta, anchor) = if x.val().max(y.val()) <= 0.5 {
        let w = if T::has_nested_derivatives() {
            small_anchor(x, y)
        } else {
            ql_math::ou_moments::lift_kernel2(x, y, small_anchor, small_anchor, small_anchor)
        };
        (drift - w, w)
    } else {
        // For fast reversion integrate by parts to keep the exponentially
        // small sensitivity to x separate from the average at y.
        let target = if x.val() < 0.5 {
            x * exponential_b(x, y - x, 1.)
        } else {
            let (lo, gap) = if x.val() >= y.val() {
                (y, x - y)
            } else {
                (x, y - x)
            };
            decay_ratio(y) - (-lo).exp() * decay_ratio(gap)
        };
        let w = if y.val() < 0.5 {
            y * (decay_moment2(y) - target / x)
        } else {
            drift - target
        };
        (target, w)
    };
    let b_v = tau * tau * 0.5 * integrated_decay_square(x);
    let y_bps = (b_r * spec.short_rate + b_theta * spec.central_tendency_theta + anchor * 0.045
        - b_v * spec.short_rate_variance.max_val(T::zero()))
        * 1e4;

    BalduzziDasForesiSundaramCentralTendencyAnalytics {
        short_rate_loading: b_r,
        central_tendency_loading: b_theta,
        variance_convexity_loading: b_v,
        model_zero_yield_bps: y_bps,
    }
}
/// Specification for the Duffee (2011, *Review of Financial Studies* 24(9),
/// 2895–2934) hidden / unspanned factor affine term structure model
/// ("Information in (and not in) the Term Structure"), where a state variable
/// $h_t$ drives opposite movements in expected future short rates and bond
/// risk premia so its net loading on current yields nearly cancels out while
/// strongly forecasting excess bond returns.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuffeeHiddenFactorTermStructureSpec<T: Real> {
    /// Spanned level factor $l_t$ in decimal (e.g., `0.044`).
    pub spanned_level_factor: T,
    /// Spanned slope factor $s_t$ in decimal (e.g., `0.014`).
    pub spanned_slope_factor: T,
    /// Hidden / unspanned macroeconomic factor $h_t$ (e.g., `0.65`).
    pub hidden_risk_premium_factor: T,
    /// Physical short-rate expectation loading on $h_t$ ($\kappa_h^{\mathbb{P}}$, e.g., `0.42`).
    pub physical_expectation_loading: T,
    /// Market price of risk sensitivity to $h_t$ ($\Lambda_h$, e.g., `0.45`).
    pub market_price_of_risk_loading: T,
    /// Bond maturity $\tau$ in years (e.g., `5.0`).
    pub maturity_years: T,
}

/// Analytics returned by [`evaluate_duffee_hidden_unspanned_factor_term_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuffeeHiddenFactorTermStructureAnalytics<T: Real> {
    /// Observed zero-coupon bond yield $y_t(\tau)$ in basis points.
    pub observed_zero_yield_bps: T,
    /// Expected average future short rate component in basis points.
    pub expected_short_rate_path_bps: T,
    /// Hidden-factor-driven bond term premium in basis points.
    pub unspanned_term_premium_bps: T,
    /// Variance share of expected excess bond returns unspanned by current yields.
    pub unspanned_return_forecast_share: T,
}

/// Evaluates the Duffee (2011) hidden/unspanned factor yield and bond risk
/// premium decomposition.
#[inline]
pub fn evaluate_duffee_hidden_unspanned_factor_term_premium<T: Real>(
    spec: &DuffeeHiddenFactorTermStructureSpec<T>,
) -> DuffeeHiddenFactorTermStructureAnalytics<T> {
    let l = spec.spanned_level_factor;
    let s = spec.spanned_slope_factor;
    let h = spec.hidden_risk_premium_factor;
    let k = spec.physical_expectation_loading.max_val(T::zero());
    let lambda = spec.market_price_of_risk_loading;
    let tau = spec.maturity_years.max_val(T::zero());
    let (b_s, drift) = mean_reverting_weights(tau * 0.55);
    let b_h = decay_ratio(k * tau);
    let unspanned = lambda * b_h * h;
    let spanned = s * drift;
    let path = l + b_s * s;
    let carry = drift * tau * 0.004;
    let exp_short_bps = (path - k * b_h * h * 0.012) * 1e4;
    let tp_bps = (carry + unspanned * 0.012) * 1e4;
    let y_bps = (path + carry + (lambda - k) * b_h * h * 0.012) * 1e4;
    let scale = unspanned.val().abs().max(spanned.val().abs()).max(1.);
    let (u, v) = (unspanned / scale, spanned / scale);
    let unspanned_share = u * u / (u * u + v * v + 0.015 / scale / scale);

    DuffeeHiddenFactorTermStructureAnalytics {
        observed_zero_yield_bps: y_bps,
        expected_short_rate_path_bps: exp_short_bps,
        unspanned_term_premium_bps: tp_bps,
        unspanned_return_forecast_share: unspanned_share,
    }
}
/// Configuration for Bauer & Hamilton (2018) robust spanning bond risk premia.
///
/// Reference: Bauer, M. D., & Hamilton, J. D. (2018), "Robust Bond Risk Premia",
/// *Review of Financial Studies* 31(2), 399–448.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BauerHamiltonRobustSpanningBondRiskPremiaConfig<T: Real> {
    /// First three yield-curve principal components `(PC1_level, PC2_slope, PC3_curvature)`.
    pub yield_pc1_level: T,
    pub yield_pc2_slope: T,
    pub yield_pc3_curvature: T,
    /// Unspanned macro/trend-inflation predictor `Z_t`.
    pub macro_predictor_z: T,
    /// Persistence of yield PC1 under the null hypothesis (`rho_1` near unity).
    pub pc1_persistence_rho: T,
    /// Effective sample length `T_obs` in months for small-sample Stambaugh/Bauer-Hamilton bias.
    pub sample_months: T,
}

/// Tenor point for [`BauerHamiltonRobustSpanningBondRiskPremiaReport`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BauerHamiltonBondTenorPoint<T: Real> {
    /// Bond maturity `n` in years.
    pub maturity_years: T,
    /// Spanning-null expected excess bond return (yield PCs only).
    pub spanning_null_excess_return: T,
    /// Unavailable without a fitted predictive regression (`NaN`).
    pub naive_macro_augmented_return: T,
    /// Unavailable without the bootstrap sample (`NaN`).
    pub robust_bias_corrected_return: T,
}

/// Output report for [`evaluate_bauer_hamilton_robust_spanning_bond_risk_premia`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BauerHamiltonRobustSpanningBondRiskPremiaReport<T: Real> {
    /// Unavailable without the joint innovations (`NaN`).
    pub small_sample_stambaugh_bias_wedge: T,
    /// Spanning-null 10Y expected excess bond return.
    pub ten_year_spanning_null_return: T,
    /// Unavailable without the fitted return model (`NaN`).
    pub ten_year_robust_bias_corrected_return: T,
    /// Unavailable without the bootstrap sample (`NaN`).
    pub bootstrap_adjusted_macro_delta_r2: T,
    /// Term structure of spanning-null vs bias-corrected bond risk premia across 4 maturities.
    pub tenor_profile: [BauerHamiltonBondTenorPoint<T>; 4],
}

/// Illustrative spanning null. The 10-year loadings on level, slope and
/// curvature are fixed at 0.22, 0.68 and −0.15 and scale with maturity.
/// Bauer & Hamilton (2018) fit time series of yields and predictors
/// and bootstrap the regressions. One snapshot cannot identify those
/// estimates, so their fields return `NaN`.
pub fn evaluate_bauer_hamilton_robust_spanning_bond_risk_premia<T: Real>(
    cfg: &BauerHamiltonRobustSpanningBondRiskPremiaConfig<T>,
) -> BauerHamiltonRobustSpanningBondRiskPremiaReport<T> {
    let null =
        cfg.yield_pc1_level * 0.22 + cfg.yield_pc2_slope * 0.68 - cfg.yield_pc3_curvature * 0.15;
    let missing = T::from_f64(f64::NAN);
    BauerHamiltonRobustSpanningBondRiskPremiaReport {
        small_sample_stambaugh_bias_wedge: missing,
        ten_year_spanning_null_return: null,
        ten_year_robust_bias_corrected_return: missing,
        bootstrap_adjusted_macro_delta_r2: missing,
        tenor_profile: [2., 5., 7., 10.].map(|years| BauerHamiltonBondTenorPoint {
            maturity_years: T::from_f64(years),
            spanning_null_excess_return: null * (years / 10.),
            naive_macro_augmented_return: missing,
            robust_bias_corrected_return: missing,
        }),
    }
}

/// Configuration for Abrahams, Adrian, Crump, Moench & Yu (2016) joint real and
/// nominal yield curve decomposition.
///
/// Reference: Abrahams, M., Adrian, T., Crump, R. K., Moench, E., & Yu, R. (2016),
/// "Decomposing Real and Nominal Yield Curves", *Journal of Monetary Economics*
/// 84, 182–200.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AbrahamsAdrianCrumpMoenchYuRealNominalConfig<T: Real> {
    /// Ten-year nominal Treasury zero-coupon yield $y_t^{\text{nom}}(10)$.
    pub ten_year_nominal_yield: T,
    /// Observed ten-year TIPS real yield $y_t^{\text{TIPS}}(10)$.
    pub ten_year_observed_tips_yield: T,
    /// TIPS market illiquidity state factor $L_t^{\text{TIPS}} > 0$.
    pub tips_illiquidity_factor: T,
    /// Long-run inflation anchor $\pi^*$.
    pub long_run_inflation_anchor: T,
    /// Cyclical inflation gap $\pi_t - \pi^*$.
    pub cyclical_inflation_gap: T,
    /// Inflation risk premium loading $\theta_\pi$.
    pub inflation_risk_premium_loading: T,
}

impl Default for AbrahamsAdrianCrumpMoenchYuRealNominalConfig<f64> {
    fn default() -> Self {
        Self {
            ten_year_nominal_yield: 0.042,
            ten_year_observed_tips_yield: 0.019,
            tips_illiquidity_factor: 0.0045,
            long_run_inflation_anchor: 0.021,
            cyclical_inflation_gap: 0.004,
            inflation_risk_premium_loading: 0.0035,
        }
    }
}

/// Output report for [`evaluate_abrahams_adrian_crump_moench_yu_real_nominal_yield_decomposition`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AbrahamsAdrianCrumpMoenchYuRealNominalReport<T: Real> {
    /// Observed unadjusted 10-year breakeven inflation $y^{\text{nom}}(10) - y^{\text{TIPS}}(10)$.
    pub raw_ten_year_breakeven_inflation: T,
    /// Ten-year TIPS liquidity premium wedge $\Lambda^{\text{TIPS}}(10) > 0$.
    pub ten_year_tips_liquidity_wedge: T,
    /// Liquidity-adjusted frictionless 10-year real yield $y^{\text{real,true}}(10)$.
    pub liquidity_adjusted_ten_year_real_yield: T,
    /// Liquidity-corrected 10-year breakeven inflation $BEI^{\text{corr}}(10)$.
    pub liquidity_corrected_ten_year_breakeven: T,
    /// Ten-year subjective inflation expectation $\pi_t^e(10)$.
    pub ten_year_expected_inflation: T,
    /// Ten-year inflation risk premium $IRP_t(10)$.
    pub ten_year_inflation_risk_premium: T,
    /// Implied 10-year real term premium $RTP_t(10)$.
    pub ten_year_real_term_premium: T,
    /// Liquidity-corrected breakeven inflation curve across maturities `[2Y, 5Y, 10Y, 30Y]`.
    pub corrected_breakeven_curve: [T; 4],
}

/// Single-observation approximation to Abrahams et al. (2016).
/// The TIPS liquidity wedge anchors the corrected ten-year breakeven.
/// The inflation premium is the residual above expected inflation. Away
/// from ten years, the gap and premium vary with opposite decay loadings.
/// The real premium uses an illustrative expected real rate of half the
/// inflation anchor minus 0.4 times the premium loading.
#[inline]
pub fn evaluate_abrahams_adrian_crump_moench_yu_real_nominal_yield_decomposition<T: Real>(
    cfg: &AbrahamsAdrianCrumpMoenchYuRealNominalConfig<T>,
) -> AbrahamsAdrianCrumpMoenchYuRealNominalReport<T> {
    let y_nom10 = cfg.ten_year_nominal_yield;
    let y_tips10 = cfg.ten_year_observed_tips_yield;
    let liq = cfg.tips_illiquidity_factor;
    let pi_star = cfg.long_run_inflation_anchor;
    let pi_gap = cfg.cyclical_inflation_gap;
    let theta_pi = cfg.inflation_risk_premium_loading;

    let raw_bei10 = y_nom10 - y_tips10;
    let liq_wedge10 = liq * (0.75 + 0.25 * (-0.8_f64).exp());
    let true_real10 = y_tips10 - liq_wedge10;
    let corr_bei10 = raw_bei10 + liq_wedge10;
    let b10 = decay_ratio(3.5);
    let exp_inf10 = pi_star + pi_gap * b10;
    let irp10 = corr_bei10 - exp_inf10;
    let real_tp10 = true_real10 - pi_star * 0.5 + theta_pi * 0.4;
    let curve = [2., 5., 10., 30.]
        .map(|years| corr_bei10 + (pi_gap - theta_pi) * (decay_ratio(0.35 * years) - b10));

    AbrahamsAdrianCrumpMoenchYuRealNominalReport {
        raw_ten_year_breakeven_inflation: raw_bei10,
        ten_year_tips_liquidity_wedge: liq_wedge10,
        liquidity_adjusted_ten_year_real_yield: true_real10,
        liquidity_corrected_ten_year_breakeven: corr_bei10,
        ten_year_expected_inflation: exp_inf10,
        ten_year_inflation_risk_premium: irp10,
        ten_year_real_term_premium: real_tp10,
        corrected_breakeven_curve: curve,
    }
}

/// Configuration for the Boenkost & Schmidt (2005) dual-curve cross-currency swap discounting engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoenkostSchmidtCrossCurrencyBasisConfig<T: Real> {
    /// Domestic OIS zero rate $r_d^{\text{OIS}}$.
    pub domestic_ois_rate: T,
    /// Foreign OIS zero rate $r_f^{\text{OIS}}$.
    pub foreign_ois_rate: T,
    /// Domestic IBOR-OIS tenor basis spread $s_{d,\text{IBOR-OIS}}$.
    pub domestic_ibor_ois_spread: T,
    /// Foreign IBOR-OIS tenor basis spread $s_{f,\text{IBOR-OIS}}$.
    pub foreign_ibor_ois_spread: T,
    /// Quoted five-year basis b deducted from the foreign projected rate.
    pub cross_currency_basis_spread: T,
    /// Signed covariance per year between log FX and the foreign floating rate.
    pub fx_rate_covariance_adjustment: T,
}

/// Report for the Boenkost & Schmidt (2005) dual-curve cross-currency swap discounting engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoenkostSchmidtCrossCurrencyBasisReport<T: Real> {
    /// Implied foreign-currency CSA discount rate $r_f^{\text{CSA}}(5\text{Y})$ collateralized in domestic currency.
    pub foreign_csa_discount_rate_5y: T,
    /// 5-year foreign CSA discount factor $D_f^{\text{CSA}}(5\text{Y})$.
    pub foreign_csa_discount_factor_5y: T,
    /// Receive-foreign, pay-domestic PV under single-curve IBOR discounting
    /// less PV under the calibrated CSA curves, in basis points of notional.
    pub single_vs_dual_curve_npv_wedge_bps: T,
    /// Equilibrium 5-year par cross-currency basis swap spread (in bps) including IBOR-OIS differential.
    pub par_xccy_basis_swap_spread_bps: T,
    /// Implied 5-year covered interest parity forward FX log premium.
    pub implied_cip_forward_fx_log_premium: T,
    /// Term structure of par cross-currency basis spreads `[1Y, 2Y, 5Y, 10Y]` (in bps).
    pub tenor_par_basis_curve_bps: [T; 4],
}

// Par foreign spread from the two floating legs with principal exchange.
// A_i = ∫exp(−r_i t)dt. Write A_f−A_d as a divided difference to retain
// the effect of a basis smaller than one ulp of the foreign rate.
fn xccy_par_basis<T: Real>([rd, rf, sd, sf, covariance]: [T; 5], shift: T, years: f64) -> T {
    let foreign = rf + shift;
    let gap = (rd - rf) - shift;
    let annuity = decay_ratio(foreign * years) * years;
    let difference = gap * exponential_b(foreign, gap, years);
    let adjustment = covariance * exponential_b(foreign, T::zero(), years);
    (sf - sd) - shift + (sd * difference + adjustment) / annuity
}

/// Continuous-coupon version of Boenkost & Schmidt, equation (6).
/// Match initial notionals at spot. The domestic coupon is r_d+s_d.
/// Under joint lognormal FX and normal foreign-rate shocks, converting
/// the foreign coupon gives r_f+s_f−b+covariance×t in forward FX units.
/// One five-year quote calibrates a flat foreign CSA rate. A failed
/// calibration leaves the curve and its dependent outputs unavailable.
pub fn evaluate_boenkost_schmidt_cross_currency_basis_discounting<T: Real>(
    cfg: &BoenkostSchmidtCrossCurrencyBasisConfig<T>,
) -> BoenkostSchmidtCrossCurrencyBasisReport<T> {
    let rd = cfg.domestic_ois_rate;
    let rf = cfg.foreign_ois_rate;
    let sd = cfg.domestic_ibor_ois_spread;
    let sf = cfg.foreign_ibor_ois_spread;
    let quote = cfg.cross_currency_basis_spread;
    let covariance = cfg.fx_rate_covariance_adjustment;
    let rates = [rd, rf, sd, sf, covariance];
    let inputs = rates.map(Real::val);
    let residual = |s| xccy_par_basis(inputs, s, 5.) - quote.val();
    let at_zero = residual(0.);
    let Some(shift) =
        ql_math::solve_monotone_spread_brent(at_zero, at_zero.signum(), 160, (), |s| {
            Ok(Some(residual(s)))
        })
        .ok()
        .and_then(|root| {
            let slope = xccy_par_basis(
                inputs.map(ql_ad::Dual::<1>::from_value),
                ql_ad::Dual::variable(root, 0),
                5.,
            )
            .d[0];
            ql_ad::try_ift_lift_1d_iterated(root, slope, |s| xccy_par_basis(rates, s, 5.) - quote)
                .ok()
        })
    else {
        let missing = T::from_f64(f64::NAN);
        return BoenkostSchmidtCrossCurrencyBasisReport {
            foreign_csa_discount_rate_5y: missing,
            foreign_csa_discount_factor_5y: missing,
            single_vs_dual_curve_npv_wedge_bps: missing,
            par_xccy_basis_swap_spread_bps: missing,
            implied_cip_forward_fx_log_premium: missing,
            tenor_par_basis_curve_bps: [missing; 4],
        };
    };
    let foreign = rf + shift;
    let curve = [1., 2., 5., 10.].map(|t| xccy_par_basis(rates, shift, t) * 1e4);
    // Each base-rate floater is par under its own IBOR curve. Only the
    // spread and conversion covariance remain in the single-curve value.
    let ibor = rf + sf;
    let wedge =
        covariance * exponential_b(ibor, T::zero(), 5.) - quote * (decay_ratio(ibor * 5.) * 5.);
    BoenkostSchmidtCrossCurrencyBasisReport {
        foreign_csa_discount_rate_5y: foreign,
        foreign_csa_discount_factor_5y: (-foreign * 5.).exp(),
        single_vs_dual_curve_npv_wedge_bps: wedge * 1e4,
        par_xccy_basis_swap_spread_bps: curve[2],
        implied_cip_forward_fx_log_premium: ((rd - rf) - shift) * 5.,
        tenor_par_basis_curve_bps: curve,
    }
}

/// Configuration for the Hu–Pan–Wang (2013) Treasury yield curve fitting noise
/// and arbitrage capital illiquidity factor model.
///
/// Reference: Hu, G. X., Pan, J. & Wang, J. (2013), *"Noise as Information for Illiquidity"*,
/// *Journal of Finance* 68(6), 2341–2382.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HuPanWangYieldCurveNoiseConfig<T> {
    /// Cross-sectional root-mean-squared Treasury yield fitting error $\text{Noise}_t$ (bps).
    pub rmse_fitting_deviation_bps: T,
    /// Intermediary balance-sheet leverage tightness $L_t > 0$.
    pub intermediary_leverage_tightness: T,
    /// Cross-sectional seasoned issue age dispersion $\sigma_{\text{age}} > 0$ (years).
    pub seasoned_issue_age_dispersion: T,
    /// Dealer repo haircut shock $h_t$ (bps).
    pub repo_haircut_shock_bps: T,
    /// Asset-level exposure $\beta^{\text{Noise}}$ to the systemic noise illiquidity factor.
    pub noise_beta_sensitivity: T,
}

/// Output report for the Hu–Pan–Wang (2013) Treasury noise illiquidity factor engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HuPanWangYieldCurveNoiseReport<T> {
    /// Composite systemic yield-curve noise illiquidity index (bps).
    pub systemic_noise_illiquidity_index_bps: T,
    /// Shadow cost of intermediary arbitrage capital (bps).
    pub arbitrage_capital_shadow_spread_bps: T,
    /// Cross-sectional noise risk premium demanded on exposed assets (bps).
    pub noise_risk_premium_bps: T,
    /// Implied on-the-run / off-the-run yield dislocation wedge (bps).
    pub on_off_run_dislocation_wedge_bps: T,
}

/// Scenario based on the Hu–Pan–Wang (2013) Treasury fitting error.
/// Takes RMSE as an input. Additional leverage, age and haircut weights
/// and the standalone beta-squared dislocation are local modeling choices.
#[inline(always)]
pub fn evaluate_hu_pan_wang_treasury_noise_illiquidity_factor<T: Real>(
    cfg: &HuPanWangYieldCurveNoiseConfig<T>,
) -> HuPanWangYieldCurveNoiseReport<T> {
    let rmse = cfg.rmse_fitting_deviation_bps.max_val(T::zero());
    let lev = cfg.intermediary_leverage_tightness.max_val(T::zero());
    let age_disp = cfg.seasoned_issue_age_dispersion.max_val(T::zero());
    let haircut = cfg.repo_haircut_shock_bps.max_val(T::zero());
    let beta = cfg.noise_beta_sensitivity;

    let systemic_noise_illiquidity_index_bps = rmse
        * (T::one() + T::from_f64(0.28) * lev + T::from_f64(0.12) * age_disp)
        + T::from_f64(0.09) * haircut;
    let arbitrage_capital_shadow_spread_bps = lev
        * (T::from_f64(6.5) * rmse + T::from_f64(0.45) * haircut)
        * (T::one() + T::from_f64(0.08) * age_disp);
    let noise_risk_premium_bps = beta
        * (T::from_f64(8.4) * systemic_noise_illiquidity_index_bps
            + T::from_f64(0.35) * arbitrage_capital_shadow_spread_bps);
    let on_off_run_dislocation_wedge_bps = systemic_noise_illiquidity_index_bps
        * (T::from_f64(1.4) + T::from_f64(0.22) * age_disp)
        + T::from_f64(0.18) * arbitrage_capital_shadow_spread_bps
        + T::from_f64(2.5) * beta * beta;

    HuPanWangYieldCurveNoiseReport {
        systemic_noise_illiquidity_index_bps,
        arbitrage_capital_shadow_spread_bps,
        noise_risk_premium_bps,
        on_off_run_dislocation_wedge_bps,
    }
}

/// Configuration for the Filipović–Trolle (2013) term structure of interbank risk
/// decomposing the LIBOR–OIS basis spread into default and non-default liquidity components.
///
/// Reference: Filipović, D. & Trolle, A. B. (2013), *"The Term Structure of Interbank Risk"*,
/// *Journal of Financial Economics* 109(3), 707–733.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FilipovicTrolleInterbankRiskConfig<T> {
    /// Reference panel bank CDS-implied default intensity $\lambda^{\text{def}}_t > 0$.
    pub panel_bank_default_intensity: T,
    /// Non-default interbank funding illiquidity factor $\xi^{\text{liq}}_t > 0$.
    pub interbank_liquidity_factor: T,
    /// Panel survival / credit quality renewal refreshment rate $\delta_{\text{panel}} > 0$.
    pub panel_renewal_attenuation_rate: T,
    /// Loss given interbank default $L_{\text{IB}} \in [0, 1]$.
    pub loss_given_interbank_default: T,
    /// Forward FRA / basis swap maturity horizon $\tau > 0$ (years).
    pub tenor_horizon_years: T,
}

/// Output report for the Filipović–Trolle (2013) interbank risk term structure engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FilipovicTrolleInterbankRiskReport<T> {
    /// Default component of the LIBOR–OIS spread at horizon $\tau$ (bps).
    pub default_spread_component_bps: T,
    /// Non-default liquidity component of the LIBOR–OIS spread at horizon $\tau$ (bps).
    pub liquidity_spread_component_bps: T,
    /// Total equilibrium LIBOR–OIS term basis spread (bps).
    pub total_interbank_basis_bps: T,
    /// Share of the interbank spread explained by default risk at horizon $\tau$.
    pub default_component_share: T,
}

/// Evaluates the Filipović–Trolle (2013) interbank risk term-structure decomposition.
#[inline(always)]
pub fn evaluate_filipovic_trolle_interbank_basis_decomposition<T: Real>(
    cfg: &FilipovicTrolleInterbankRiskConfig<T>,
) -> FilipovicTrolleInterbankRiskReport<T> {
    let lambda_def = cfg.panel_bank_default_intensity.max_val(T::zero());
    let xi_liq = cfg.interbank_liquidity_factor.max_val(T::zero());
    let delta_ren = cfg.panel_renewal_attenuation_rate.max_val(T::zero());
    let lgd = fraction(cfg.loss_given_interbank_default);
    let tau = cfg.tenor_horizon_years.max_val(T::zero());

    let def_loading =
        (T::one() + T::from_f64(0.55) * tau) / (T::one() + T::from_f64(0.25) * delta_ren * tau);
    let default_spread_component_bps = T::from_f64(10000.0) * lgd * lambda_def * def_loading;
    let liq_decay = (-T::from_f64(0.85) * tau).exp() * (T::one() + T::from_f64(0.18) * delta_ren);
    let liquidity_spread_component_bps =
        T::from_f64(10000.0) * xi_liq * (T::from_f64(0.35) + T::from_f64(0.65) * liq_decay);
    let total_interbank_basis_bps = default_spread_component_bps + liquidity_spread_component_bps;
    let default_component_share =
        spread_share(default_spread_component_bps, total_interbank_basis_bps);

    FilipovicTrolleInterbankRiskReport {
        default_spread_component_bps,
        liquidity_spread_component_bps,
        total_interbank_basis_bps,
        default_component_share,
    }
}

/// Configuration for the Schrimpf & Sushko (2019, *BIS Quarterly Review* March 2019, 29-52)
/// RFR compounded-in-arrears versus wholesale bank credit-sensitive term spread model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchrimpfSushkoRfrCreditBasisSpec<S> {
    /// Overnight Treasury repo / SOFR rate $r_{\text{RFR}}$ (e.g. 0.045 for 4.5%).
    pub overnight_rfr_rate: S,
    /// Wholesale bank CP/CD credit-funding spread $\lambda_{\text{bank}}$ (in bps, e.g. 28.0).
    pub bank_wholesale_funding_spread_bps: S,
    /// Treasury collateral scarcity / repo specialness wedge (in bps, e.g. 9.5).
    pub treasury_collateral_scarcity_bps: S,
    /// Expected monetary policy rate hike slope over term (in bps/yr, e.g. 35.0).
    pub expected_policy_rate_slope_bps: S,
    /// Benchmark tenor $\tau$ in years (e.g. 0.25 for 3M).
    pub benchmark_tenor_years: S,
}

/// Output report for [`evaluate_schrimpf_sushko_rfr_term_credit_sensitive_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchrimpfSushkoRfrCreditBasisReport<S> {
    /// Forward-looking vs. backward-looking RFR policy convexity wedge (in bps).
    pub forward_vs_arrears_policy_wedge_bps: S,
    /// Credit-sensitive bank marginal funding premium over RFR (in bps).
    pub bank_credit_sensitivity_add_on_bps: S,
    /// Total credit-sensitive term rate minus RFR-in-arrears basis (in bps).
    pub total_credit_sensitive_rfr_basis_bps: S,
    /// All-in wholesale credit-sensitive term benchmark yield (in bps).
    pub wholesale_term_benchmark_rate_bps: S,
}

/// Evaluates the Schrimpf & Sushko (2019) RFR vs. credit-sensitive term benchmark spread model.
#[inline]
pub fn evaluate_schrimpf_sushko_rfr_term_credit_sensitive_spread<S: Real>(
    cfg: &SchrimpfSushkoRfrCreditBasisSpec<S>,
) -> SchrimpfSushkoRfrCreditBasisReport<S> {
    let r_rfr = cfg.overnight_rfr_rate;
    let bank_cp = cfg.bank_wholesale_funding_spread_bps.max_val(S::zero());
    let repo_scarcity = cfg.treasury_collateral_scarcity_bps.max_val(S::zero());
    let pol_slope = cfg.expected_policy_rate_slope_bps;
    let tau = cfg.benchmark_tenor_years.max_val(S::zero());

    // Forward-looking term RFR vs backward-looking in-arrears policy expectation wedge
    let fwd_arrears_wedge =
        S::from_f64(0.5) * pol_slope * tau * (S::one() + S::from_f64(2.0) * r_rfr);
    // Bank credit-sensitive add-on widens with tenor and collateral scarcity (which pushes SOFR down relative to unsecured CP)
    let credit_addon =
        bank_cp * (S::one() + S::from_f64(0.45) * tau) + S::from_f64(0.85) * repo_scarcity;
    let total_basis = credit_addon + fwd_arrears_wedge;
    let all_in_rate_bps = S::from_f64(10_000.0) * r_rfr + total_basis;

    SchrimpfSushkoRfrCreditBasisReport {
        forward_vs_arrears_policy_wedge_bps: fwd_arrears_wedge,
        bank_credit_sensitivity_add_on_bps: credit_addon,
        total_credit_sensitive_rfr_basis_bps: total_basis,
        wholesale_term_benchmark_rate_bps: all_in_rate_bps,
    }
}

/// Configuration for the Corradin & Maddaloni (2020, *Journal of Financial Economics*
/// 137(2), 392–429) special repo rate scarcity & central-bank QE collateral squeeze model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CorradinMaddaloniSpecialRepoSpec<S> {
    /// General collateral (GC) overnight repo rate $r_t^{\text{GC}}$ (in bps, e.g. 340.0).
    pub general_collateral_repo_rate_bps: S,
    /// Central-bank QE bond holdings share of free float $\theta_{\text{QE}} \in [0, 1]$ (e.g. 0.34).
    pub central_bank_qe_holding_share: S,
    /// Dealer short-covering demand / futures delivery demand ratio $D_{\text{short}}$ (e.g. 0.28).
    pub dealer_short_covering_intensity: S,
    /// Statutory fail-to-deliver penalty rate $P_{\text{fail}}$ (in bps, e.g. 250.0).
    pub fail_to_deliver_penalty_bps: S,
    /// Securities lending facility (SLF) fee cap $\bar{f}_{\text{SLF}}$ (in bps, e.g. 85.0).
    pub securities_lending_fee_cap_bps: S,
}

/// Output report for [`evaluate_corradin_maddaloni_special_repo_scarcity_basis`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CorradinMaddaloniSpecialRepoReport<S> {
    /// Uncapped scarcity premium before lending-facility relief (bps).
    pub uncapped_scarcity_specialness_bps: S,
    /// Effective SLF and fail-penalty bounded specialness spread (in bps).
    pub equilibrium_repo_specialness_bps: S,
    /// Implied special collateral repo rate $r_t^{\text{spec}}$ (in bps).
    pub implied_special_repo_rate_bps: S,
    /// Cash-bond on-the-run / scarcity price premium (in bps of par).
    pub cash_bond_scarcity_price_premium_bps: S,
}

/// Corradin–Maddaloni-inspired scarcity scenario. The effective ceiling
/// combines the lending fee, 22% of the fail penalty and 2% of absolute GC.
#[inline]
pub fn evaluate_corradin_maddaloni_special_repo_scarcity_basis<S: Real>(
    cfg: &CorradinMaddaloniSpecialRepoSpec<S>,
) -> CorradinMaddaloniSpecialRepoReport<S> {
    let r_gc = cfg.general_collateral_repo_rate_bps;
    let qe = fraction(cfg.central_bank_qe_holding_share);
    let d_short = cfg.dealer_short_covering_intensity.max_val(S::zero());
    let p_fail = cfg.fail_to_deliver_penalty_bps.max_val(S::zero());
    let slf_cap = cfg.securities_lending_fee_cap_bps.max_val(S::zero());

    // Nonlinear collateral scarcity multiplier as QE locks up available float (1 - qe)
    let float_squeeze = d_short / (S::one() - S::from_f64(0.85) * qe);
    let raw_spec_bps = p_fail * float_squeeze * (S::from_f64(0.45) + S::from_f64(0.35) * qe);
    // Smooth saturation guided by central-bank securities lending fee cap and fail penalty
    let eff_cap = slf_cap + S::from_f64(0.22) * p_fail + S::from_f64(0.02) * r_gc.abs();
    let eq_spec_bps = if eff_cap.val() == 0. && raw_spec_bps.val() == 0. {
        S::zero()
    } else if raw_spec_bps.val() < eff_cap.val() {
        raw_spec_bps / (S::one() + raw_spec_bps / eff_cap)
    } else {
        eff_cap / (S::one() + eff_cap / raw_spec_bps)
    };
    let r_spec_bps = r_gc - eq_spec_bps;
    let bond_prem_bps = eq_spec_bps * (S::from_f64(1.35) + S::from_f64(0.60) * qe);

    CorradinMaddaloniSpecialRepoReport {
        uncapped_scarcity_specialness_bps: raw_spec_bps,
        equilibrium_repo_specialness_bps: eq_spec_bps,
        implied_special_repo_rate_bps: r_spec_bps,
        cash_bond_scarcity_price_premium_bps: bond_prem_bps,
    }
}

/// Configuration for the Eisenschmidt & Tapking (2009, *ECB Working Paper* No. 1025)
/// unsecured interbank EURIBOR-OIS funding liquidity & term hoarding premium model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EisenschmidtTapkingInterbankBasisSpec<S> {
    /// Expected borrower counterparty default probability over term $\tau$ (e.g. 0.008).
    pub borrower_default_probability: S,
    /// Lender own interim liquidity shock probability $q_{\text{liq}} \in [0, 1]$ (e.g. 0.24).
    pub lender_liquidity_shock_prob: S,
    /// Lender distressed refinancing surcharge spread over OIS $s_{\text{refi}}$ (in bps, e.g. 145.0).
    pub lender_refinancing_surcharge_bps: S,
    /// Central bank collateralized refinancing haircut $\eta_{\text{CB}} \in [0, 1]$ (e.g. 0.18).
    pub central_bank_collateral_haircut: S,
    /// Strictly positive unsecured money-market tenor in years.
    pub money_market_tenor_years: S,
}

/// Output report for [`evaluate_eisenschmidt_tapking_interbank_liquidity_basis`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EisenschmidtTapkingInterbankBasisReport<S> {
    /// Pure borrower default-risk spread component of IBOR-OIS (in bps).
    pub borrower_credit_spread_component_bps: S,
    /// Lender precautionary liquidity hoarding / refinancing spread component (in bps).
    pub lender_liquidity_hoarding_component_bps: S,
    /// Total equilibrium unsecured IBOR-OIS basis spread (in bps).
    pub total_unsecured_ibor_ois_basis_bps: S,
    /// Share of IBOR-OIS spread explained by funding liquidity hoarding $\in [0, 1]$.
    pub liquidity_hoarding_basis_share: S,
}

/// Eisenschmidt–Tapking-inspired lender liquidity proxy and borrower credit spread.
/// Recover 40% of promised payoff on default over the supplied positive tenor.
/// The annual continuous credit spread satisfies `exp(-spread * tenor) = 1 - 0.60 * PD`.
#[inline]
pub fn evaluate_eisenschmidt_tapking_interbank_liquidity_basis<S: Real>(
    cfg: &EisenschmidtTapkingInterbankBasisSpec<S>,
) -> EisenschmidtTapkingInterbankBasisReport<S> {
    let pd = fraction(cfg.borrower_default_probability);
    let q_liq = fraction(cfg.lender_liquidity_shock_prob);
    let s_refi = cfg.lender_refinancing_surcharge_bps.max_val(S::zero());
    let haircut = fraction(cfg.central_bank_collateral_haircut);
    let tau = positive_scale(cfg.money_market_tenor_years);

    let credit_bps = -(-pd * 0.60).ln_1p() / tau * 1e4;
    // Lender demands compensation for probability q_liq of needing interim funding when unsecured loan cannot be repoed at CB
    let liq_bps = q_liq
        * s_refi
        * (S::from_f64(0.55) + S::from_f64(0.85) * haircut)
        * (S::one() + S::from_f64(0.8) * tau);
    let total_bps = credit_bps + liq_bps;
    let liq_share = spread_share(liq_bps, total_bps);

    EisenschmidtTapkingInterbankBasisReport {
        borrower_credit_spread_component_bps: credit_bps,
        lender_liquidity_hoarding_component_bps: liq_bps,
        total_unsecured_ibor_ois_basis_bps: total_bps,
        liquidity_hoarding_basis_share: liq_share,
    }
}

/// Configuration for the Taylor & Williams (2009, *American Economic Journal:
/// Macroeconomics* 1(1), 58-83) Black-Swan LIBOR-OIS counterparty credit vs TAF
/// liquidity auction decomposition model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TaylorWilliamsLiborOisBasisSpec<S> {
    /// Interbank panel median 5Y CDS spread $s_t^{\text{CDS}}$ (in bps, e.g. 142.0).
    pub bank_panel_cds_spread_bps: S,
    /// Unsecured LIBOR minus repo spread differential $s_t^{\text{Libor-Repo}}$ (in bps, e.g. 88.0).
    pub libor_minus_repo_spread_bps: S,
    /// Term Auction Facility (TAF) central-bank liquidity injection volume ratio $V_{\text{TAF}}$ (e.g. 0.35).
    pub taf_auction_liquidity_ratio: S,
    /// Overnight federal funds vs target expectations dispersion $\sigma_{\text{OIS}}$ (in bps, e.g. 18.0).
    pub ois_expectations_dispersion_bps: S,
    /// Term money-market maturity $T$ (in years, e.g. 0.25).
    pub term_maturity_years: S,
}

/// Output report for [`evaluate_taylor_williams_black_swan_libor_ois_basis`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TaylorWilliamsLiborOisBasisReport<S> {
    /// Counterparty default risk component of the 3M LIBOR-OIS spread (in bps).
    pub counterparty_credit_component_bps: S,
    /// Positive TAF relief applied to the funding component (bps).
    pub taf_liquidity_relief_bps: S,
    /// Equilibrium Black-Swan 3M LIBOR-OIS spread (in bps).
    pub equilibrium_libor_ois_spread_bps: S,
    /// Fraction of LIBOR-OIS spread driven by counterparty credit risk $\in [0, 1]$.
    pub counterparty_credit_basis_share: S,
}

/// Taylor–Williams-inspired scenario. Auction relief is capped at the
/// available funding premium. Credit share uses the post-auction spread.
#[inline]
pub fn evaluate_taylor_williams_black_swan_libor_ois_basis<S: Real>(
    cfg: &TaylorWilliamsLiborOisBasisSpec<S>,
) -> TaylorWilliamsLiborOisBasisReport<S> {
    let s_cds = cfg.bank_panel_cds_spread_bps.max_val(S::zero());
    let s_lr = cfg.libor_minus_repo_spread_bps.max_val(S::zero());
    let v_taf = cfg.taf_auction_liquidity_ratio.max_val(S::zero());
    let sig_ois = cfg.ois_expectations_dispersion_bps.max_val(S::zero());
    let tau = cfg.term_maturity_years.max_val(S::zero());

    // Taylor & Williams (2009): Counterparty credit risk (measured by bank CDS and Libor-Repo)
    // dominates the persistent LIBOR-OIS jump, while TAF auctions provide only modest temporary relief
    let cred_bps = (S::from_f64(0.42) * s_cds + S::from_f64(0.58) * s_lr)
        * (S::from_f64(0.8) + S::from_f64(0.8) * tau);
    let non_credit = sig_ois * 0.45 + S::from_f64(8.) / (v_taf + 1.);
    let taf_relief_bps = (v_taf / (s_cds * 0.02 + 1.) * 12.).min_val(non_credit);
    let total_bps = cred_bps + (non_credit - taf_relief_bps);
    let cred_share = spread_share(cred_bps, total_bps);

    TaylorWilliamsLiborOisBasisReport {
        counterparty_credit_component_bps: cred_bps,
        taf_liquidity_relief_bps: taf_relief_bps,
        equilibrium_libor_ois_spread_bps: total_bps,
        counterparty_credit_basis_share: cred_share,
    }
}

// ---------------------------------------------------------------------------
// McAndrews, Sarkar & Wang (2017) — Term Auction Facility & Interbank LIBOR-OIS Basis
// ---------------------------------------------------------------------------

/// Specification for the McAndrews, Sarkar & Wang (2017, *Journal of Banking &
/// Finance* 83, 135–152) central bank Term Auction Facility (TAF) liquidity relief
/// and 3M LIBOR-OIS interbank funding basis model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct McAndrewsSarkarWangTafBasisSpec<S> {
    /// Counterparty default CDS spread component of interbank banks `s_cds` (bps, e.g. 95.0).
    pub interbank_cds_spread_bps: S,
    /// Funding liquidity hoarding stress intensity `lambda_liq` (e.g. 0.65).
    pub funding_hoarding_intensity: S,
    /// Central bank Term Auction Facility allotment ratio `q_taf` (fraction of funding gap, e.g. 0.42).
    pub taf_allotment_fraction: S,
    /// Stigma-free auction participation elasticity `eta_taf` (e.g. 0.78).
    pub auction_participation_elasticity: S,
    /// Overnight OIS policy expectations volatility `sigma_ois` (bps, e.g. 38.0).
    pub ois_rate_volatility_bps: S,
}

/// Output metrics for [`evaluate_mcandrews_sarkar_wang_taf_interbank_basis`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct McAndrewsSarkarWangTafBasisMetrics<S> {
    /// Pre-intervention stressed 3M LIBOR-OIS spread (bps).
    pub stressed_libor_ois_basis_bps: S,
    /// TAF liquidity relief basis compression (bps, positive relief).
    pub taf_liquidity_relief_bps: S,
    /// Post-TAF equilibrium 3M LIBOR-OIS spread (bps).
    pub equilibrium_libor_ois_basis_bps: S,
    /// Non-default liquidity share of the equilibrium LIBOR-OIS spread between zero and one.
    pub non_default_liquidity_share: S,
}

/// McAndrews–Sarkar–Wang-inspired auction scenario. The assumed relief
/// saturates with participation and applies to the liquidity component only.
#[inline]
pub fn evaluate_mcandrews_sarkar_wang_taf_interbank_basis<S: Real>(
    spec: &McAndrewsSarkarWangTafBasisSpec<S>,
) -> McAndrewsSarkarWangTafBasisMetrics<S> {
    let s_cds = spec.interbank_cds_spread_bps.max_val(S::zero());
    let lam_liq = spec.funding_hoarding_intensity.max_val(S::zero());
    let q_taf = fraction(spec.taf_allotment_fraction);
    let eta = spec.auction_participation_elasticity.max_val(S::zero());
    let sig_ois = spec.ois_rate_volatility_bps.max_val(S::zero());

    let pre_liq_wedge =
        lam_liq * (S::from_f64(82.0) + S::from_f64(0.65) * sig_ois + S::from_f64(0.18) * s_cds);
    let stressed_basis = S::from_f64(0.72) * s_cds + pre_liq_wedge;

    let relief_factor = -(-eta * q_taf).exp_m1()
        * (S::from_f64(0.55) + S::from_f64(0.25) * lam_liq / (S::one() + lam_liq));
    let taf_relief = pre_liq_wedge * relief_factor;
    let post_liq_wedge = pre_liq_wedge - taf_relief;
    let eq_basis = S::from_f64(0.72) * s_cds + post_liq_wedge;
    let liq_share = spread_share(post_liq_wedge, eq_basis);

    McAndrewsSarkarWangTafBasisMetrics {
        stressed_libor_ois_basis_bps: stressed_basis,
        taf_liquidity_relief_bps: taf_relief,
        equilibrium_libor_ois_basis_bps: eq_basis,
        non_default_liquidity_share: liq_share,
    }
}

// ---------------------------------------------------------------------------
// Gyntelberg & Wooldridge (2008) — Interbank Rate Fixings & Trimmed-Mean Stigma Bias
// ---------------------------------------------------------------------------

/// Specification for the Gyntelberg & Wooldridge (2008, *BIS Quarterly Review*,
/// March 2008, 59–72) model of interbank rate fixings, trimmed-mean panel
/// aggregation, and strategic credit-stigma under-reporting bias.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GyntelbergWooldridgeFixingBiasSpec<S> {
    /// True unsecured interbank funding spread over OIS `s_true` (bps, e.g. 112.0).
    pub true_unsecured_funding_spread_bps: S,
    /// Cross-sectional contributor quote dispersion `sigma_panel` (bps, e.g. 28.0).
    pub contributor_quote_dispersion_bps: S,
    /// Strategic stigma lowballing intensity `theta_stigma` between zero and one (e.g. 0.36).
    pub stigma_underreporting_intensity: S,
    /// Interquartile trimming fraction `alpha_trim` per tail in (0.10, 0.35) (e.g. 0.25).
    pub tail_trimming_fraction: S,
    /// FX swap-implied dollar funding spread `s_fx_swap` (bps, e.g. 134.0).
    pub fx_swap_implied_spread_bps: S,
}

/// Output metrics for [`evaluate_gyntelberg_wooldridge_trimmed_interbank_fixing`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GyntelbergWooldridgeFixingBiasMetrics<S> {
    /// Published trimmed-mean interbank fixing spread over OIS (bps).
    pub published_trimmed_fixing_bps: S,
    /// Strategic stigma downward fixing bias `s_true - s_published` (bps).
    pub strategic_stigma_downward_bias_bps: S,
    /// FX-swap implied minus published fixing dislocation wedge (bps).
    pub fx_swap_fixing_dislocation_bps: S,
    /// Effective outlier attenuation efficiency of interquartile trimming.
    pub trimming_outlier_attenuation: S,
}

/// Gyntelberg–Wooldridge-inspired fixing bias scenario. No individual panel
/// quotes are supplied. Modeled underreporting is capped at the true spread.
#[inline]
pub fn evaluate_gyntelberg_wooldridge_trimmed_interbank_fixing<S: Real>(
    spec: &GyntelbergWooldridgeFixingBiasSpec<S>,
) -> GyntelbergWooldridgeFixingBiasMetrics<S> {
    let s_true = spec.true_unsecured_funding_spread_bps.max_val(S::zero());
    let sig_p = spec.contributor_quote_dispersion_bps.max_val(S::zero());
    let theta_st = fraction(spec.stigma_underreporting_intensity);
    let a_trim = spec
        .tail_trimming_fraction
        .max_val(S::zero())
        .min_val(S::from_f64(0.5));
    let s_fx = spec.fx_swap_implied_spread_bps;

    // Trimming removes upper-tail distressed quotes while widespread stigma shifts the median downward
    let trim_attenuation = -(-a_trim * 4.5).exp_m1();
    let downward_bias =
        (theta_st * (s_true * 0.22 + sig_p * 0.65 * trim_attenuation)).min_val(s_true);
    let published_fixing = s_true - downward_bias;
    let fx_dislocation = s_fx - published_fixing;

    GyntelbergWooldridgeFixingBiasMetrics {
        published_trimmed_fixing_bps: published_fixing,
        strategic_stigma_downward_bias_bps: downward_bias,
        fx_swap_fixing_dislocation_bps: fx_dislocation,
        trimming_outlier_attenuation: trim_attenuation,
    }
}

// ---------------------------------------------------------------------------
// Gefang, Koop & Potter (2011) — LIBOR-OIS Liquidity vs Credit Decomposition
// ---------------------------------------------------------------------------

/// Specification for the Gefang, Koop & Potter (2011, *Journal of Empirical
/// Finance* 18(5), 903–914) econometric decomposition of the LIBOR-OIS
/// term structure into repo-collateral liquidity stress and interbank CDS credit risk.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GefangKoopPotterLiborOisSpec<S> {
    /// Contributor bank 5Y senior CDS spread `s_cds` (bps, e.g. 135.0).
    pub bank_cds_spread_bps: S,
    /// Agency/MBS repo minus Treasury GCrepo spread `s_repo` (bps, e.g. 48.0).
    pub repo_gc_liquidity_spread_bps: S,
    /// Interbank precautionary liquidity hoarding factor `f_liq` (e.g. 1.25).
    pub liquidity_hoarding_factor: S,
    /// Tenor maturity `tau_m` (years, e.g. 0.50 for 6M LIBOR-OIS).
    pub tenor_years: S,
    /// Credit-liquidity feedback interaction intensity `psi_cl` between zero and one (e.g. 0.34).
    pub credit_liquidity_interaction: S,
}

/// Output metrics for [`evaluate_gefang_koop_potter_libor_ois_decomposition`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GefangKoopPotterLiborOisMetrics<S> {
    /// Total model-implied LIBOR-OIS spread at tenor `tau_m` (bps).
    pub total_libor_ois_spread_bps: S,
    /// Pure funding-liquidity component (bps).
    pub funding_liquidity_component_bps: S,
    /// Pure bank-default credit component (bps).
    pub bank_credit_component_bps: S,
    /// Share of LIBOR-OIS spread attributable to funding liquidity stress between zero and one.
    pub liquidity_stress_share: S,
}

/// Evaluates the Gefang, Koop & Potter (2011) LIBOR-OIS credit-liquidity decomposition.
#[inline(always)]
pub fn evaluate_gefang_koop_potter_libor_ois_decomposition<S: Real>(
    spec: &GefangKoopPotterLiborOisSpec<S>,
) -> GefangKoopPotterLiborOisMetrics<S> {
    let s_cds = spec.bank_cds_spread_bps.max_val(S::zero());
    let s_repo = spec.repo_gc_liquidity_spread_bps.max_val(S::zero());
    let f_liq = spec.liquidity_hoarding_factor.max_val(S::zero());
    let tau = spec.tenor_years.max_val(S::zero());
    let psi = fraction(spec.credit_liquidity_interaction);

    // Short-maturity term loading amplifies liquidity hoarding at 1M-6M tenors
    let liq_term_loading = S::from_f64(0.65) + S::from_f64(0.55) * (-S::from_f64(1.2) * tau).exp();
    let cred_term_loading = S::from_f64(0.35) - (-tau * 1.5).exp_m1() * 0.45;

    let interaction_boost = S::one() + S::from_f64(0.25) * psi * (s_cds / S::from_f64(100.0));
    let funding_liquidity_component_bps = s_repo * f_liq * liq_term_loading * interaction_boost;
    let bank_credit_component_bps = S::from_f64(0.42)
        * s_cds
        * cred_term_loading
        * (S::one() + S::from_f64(0.18) * psi * f_liq);

    let total_libor_ois_spread_bps = funding_liquidity_component_bps + bank_credit_component_bps;
    let liquidity_stress_share =
        spread_share(funding_liquidity_component_bps, total_libor_ois_spread_bps);

    GefangKoopPotterLiborOisMetrics {
        total_libor_ois_spread_bps,
        funding_liquidity_component_bps,
        bank_credit_component_bps,
        liquidity_stress_share,
    }
}

// ---------------------------------------------------------------------------
// Schwarz (2019) — Mind the Gap: Disentangling Credit and Liquidity in Risk Spreads
// ---------------------------------------------------------------------------

/// Specification for the Schwarz (2019, *Review of Finance* 23(3),
/// 557–597) decomposition of Euribor-OIS / LIBOR-OIS and sovereign
/// yield spreads using exact-maturity microfounded order-book liquidity measures
/// (`KfW-Bund` agency liquidity spread) and stratified bank credit tiers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchwarzMindTheGapSpreadSpec<S> {
    /// Guaranteed agency-sovereign pure liquidity spread `s_kfw_bund` (bps, e.g. 34.0).
    pub agency_sovereign_liquidity_bps: S,
    /// Interbank order-book effective bid-ask microstructure spread `s_micro` (bps, e.g. 18.0).
    pub interbank_order_book_spread_bps: S,
    /// High-risk vs low-risk bank credit tier spread differential `Delta_credit` (bps, e.g. 52.0).
    pub bank_tier_credit_differential_bps: S,
    /// Rollover maturity horizon `T_tenor` (years, e.g. 0.50).
    pub tenor_years: S,
    /// Crisis market-wide liquidity amplification beta `beta_liq` (e.g. 1.28).
    pub liquidity_amplification_beta: S,
}

/// Output metrics for [`evaluate_schwarz_mind_the_gap_liquidity_credit_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchwarzMindTheGapSpreadMetrics<S> {
    /// Pure market-microstructure liquidity component of the money-market spread (bps).
    pub pure_market_liquidity_component_bps: S,
    /// Pure default-risk credit component of the money-market spread (bps).
    pub pure_credit_risk_component_bps: S,
    /// Total model-implied IBOR-OIS spread (bps).
    pub total_ibor_ois_spread_bps: S,
    /// Share of the total spread attributed to market liquidity.
    pub liquidity_explained_share: S,
}

/// Illustrative credit and liquidity components inspired by Schwarz (2019).
#[inline(always)]
pub fn evaluate_schwarz_mind_the_gap_liquidity_credit_spread<S: Real>(
    spec: &SchwarzMindTheGapSpreadSpec<S>,
) -> SchwarzMindTheGapSpreadMetrics<S> {
    let s_kfw = spec.agency_sovereign_liquidity_bps.max_val(S::zero());
    let s_mic = spec.interbank_order_book_spread_bps.max_val(S::zero());
    let d_cred = spec.bank_tier_credit_differential_bps.max_val(S::zero());
    let tau = spec.tenor_years.max_val(S::zero());
    let beta_l = spec.liquidity_amplification_beta.max_val(S::zero());

    let pure_market_liquidity_component_bps =
        beta_l * (S::from_f64(0.85) * s_kfw + S::from_f64(1.35) * s_mic) * tau.sqrt();
    let pure_credit_risk_component_bps = d_cred * (S::from_f64(0.55) + S::from_f64(0.30) * tau);

    let total_ibor_ois_spread_bps =
        pure_market_liquidity_component_bps + pure_credit_risk_component_bps;
    let liquidity_explained_share = spread_share(
        pure_market_liquidity_component_bps,
        total_ibor_ois_spread_bps,
    );

    SchwarzMindTheGapSpreadMetrics {
        pure_market_liquidity_component_bps,
        pure_credit_risk_component_bps,
        total_ibor_ois_spread_bps,
        liquidity_explained_share,
    }
}

/// Specification for the Dubecq, Monfort, Renne & Roussellet (2016) quadratic
/// credit-and-liquidity interbank spread model (*Journal of Banking & Finance* 68, 29–46).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DubecqMonfortQuadraticBasisSpec<S: Real> {
    /// Signed latent credit state. Its square is the credit intensity.
    pub credit_latent_state: S,
    /// Signed latent liquidity state. The reported contribution includes interaction.
    pub liquidity_latent_state: S,
    /// Credit-liquidity interaction between −2 and 2, inclusive.
    pub cross_quadratic_interaction: S,
    /// Nonnegative mean-reversion rate of the credit state.
    pub credit_mean_reversion: S,
    /// Nonnegative mean-reversion rate of the liquidity state.
    pub liquidity_mean_reversion: S,
    /// Nonnegative volatility of the credit state.
    pub credit_state_vol: S,
    /// Nonnegative volatility of the liquidity state.
    pub liquidity_state_vol: S,
    /// Interbank tenor in years. Zero gives the instantaneous spread.
    pub tenor_years: S,
}

/// Output metrics for the Dubecq, Monfort, Renne & Roussellet (2016) quadratic interbank basis model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DubecqMonfortQuadraticBasisMetrics<S: Real> {
    /// Instantaneous quadratic credit intensity $\lambda_{c,t} = x_{c,t}^2$ (bps).
    pub quadratic_credit_intensity_bps: S,
    /// Instantaneous quadratic liquidity intensity $\lambda_{\ell,t} = x_{\ell,t}^2 + \psi_{c\ell} x_{c,t} x_{\ell,t}$ (bps).
    pub quadratic_liquidity_intensity_bps: S,
    /// Term EURIBOR-OIS / IBOR-OIS spread $s(\tau)$ (bps).
    pub term_ibor_ois_spread_bps: S,
    /// Liquidity-plus-interaction share of the total interbank spread.
    pub non_default_liquidity_share: S,
}

/// Expected-spread reduction inspired by Dubecq et al. (2016).
/// Assume independent zero-mean OU factors. The tenor spread averages
/// the expected instantaneous quadratic form, including each OU variance.
/// The interaction is assigned to liquidity, whose share may be signed.
/// The spread and share require $|\psi| \leq 2$ for a nonnegative
/// quadratic form. Both are `NaN` beyond this range.
#[inline]
pub fn evaluate_dubecq_monfort_renne_roussellet_quadratic_interbank_basis<S: Real>(
    spec: &DubecqMonfortQuadraticBasisSpec<S>,
) -> DubecqMonfortQuadraticBasisMetrics<S> {
    let tau = spec.tenor_years.max_val(S::zero());
    let xc = spec.credit_latent_state;
    let xl = spec.liquidity_latent_state;
    let interaction = spec.cross_quadratic_interaction * xc * xl;
    let lam_c = xc * xc;
    let lam_l = xl * xl + interaction;
    let x = spec.credit_mean_reversion.max_val(S::zero()) * tau;
    let y = spec.liquidity_mean_reversion.max_val(S::zero()) * tau;
    let noise = |kt: S, vol: S| vol * vol * tau * decay_moment2(kt * 2.);
    let vc = noise(x, spec.credit_state_vol);
    let vl = noise(y, spec.liquidity_state_vol);
    let m = x + y;
    let term_credit = lam_c * decay_ratio(x * 2.) + vc;
    let term_liq = xl * xl * decay_ratio(y * 2.) + vl + interaction * decay_ratio(m);
    let psi = spec.cross_quadratic_interaction;
    let gap = x - y;
    let total_spread = if psi.val().abs() > 2. {
        S::from_f64(f64::NAN)
    } else if interaction.val() < 0.
        && (gap.val().abs() <= 0.25 || (m.val() > 80. && gap.val().abs() <= m.val() * 0.25))
    {
        // Near a perfect offset integrate the squared difference of the
        // two exponential loadings directly. At equal speeds only the
        // squared residual and any incomplete offset remain.
        let sign = psi.val().signum();
        let a = xc + xl * sign;
        let b = xc * gap;
        let norm = if m.val() <= 80. {
            ql_math::ou_moments::exponential_difference_square(m, gap)
        } else {
            // Both squared loadings have decayed by at least exp(−60).
            S::from_f64(0.5) / m / x / y
        };
        let square = a * a * decay_ratio(y * 2.) - a * b * exponential_b(y * 2., gap, 1.) * 2.
            + b * b * norm;
        square + (psi - 2. * sign) * xc * xl * decay_ratio(m) + (vc + vl)
    } else {
        term_credit + term_liq
    };
    let liq_share = spread_share(term_liq, total_spread);
    let bps = S::from_f64(1e4);

    DubecqMonfortQuadraticBasisMetrics {
        quadratic_credit_intensity_bps: lam_c * bps,
        quadratic_liquidity_intensity_bps: lam_l * bps,
        term_ibor_ois_spread_bps: total_spread * bps,
        non_default_liquidity_share: liq_share,
    }
}

/// Specification for the Çetin, Jarrow & Protter (2004) / Jarrow & Protter (2005)
/// liquidity supply curve and block-trade yield impact.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JarrowProtterLiquidityCurveSpec<S: Real> {
    /// Frictionless mid-market zero-coupon yield $y_0(\tau)$ at maturity $\tau$.
    pub frictionless_zero_yield: S,
    /// Net dealer block-trade bond order size $x_{\text{order}}$ (positive = buyer-initiated).
    pub block_order_size: S,
    /// Linear supply-curve price impact slope $\alpha_{\text{liq}} > 0$.
    pub linear_supply_slope: S,
    /// Convexity / quadratic supply-curve curvature $\beta_{\text{liq}} \ge 0$.
    pub quadratic_supply_curvature: S,
    /// Cross-maturity resiliency decay rate $\kappa_{\text{res}} > 0$.
    pub maturity_resiliency_decay: S,
    /// Bond maturity $\tau > 0$ (years).
    pub maturity_years: S,
}

/// Output metrics for the Jarrow & Protter (2005) liquidity supply term-structure model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JarrowProtterLiquidityCurveMetrics<S: Real> {
    /// Frictionless zero-coupon bond price $P(t, T, 0) = e^{-y_0 \tau}$.
    pub frictionless_bond_price: S,
    /// Execution bond price along the supply curve $P(t, T, x) = P(t, T, 0)\exp(\Lambda(\tau, x))$.
    pub execution_supply_bond_price: S,
    /// Local quadratic liquidity cost at the midpoint in price units $\frac{1}{2} \frac{\partial P}{\partial x} x^2$.
    pub quadratic_liquidity_cost: S,
    /// Liquidity-adjusted execution yield concession (bps).
    pub execution_yield_impact_bps: S,
}

/// Local log-price supply curve inspired by Çetin, Jarrow & Protter (2004).
/// The signed markup is $\Lambda=B(\tau)(\alpha x+\beta x^2/2)$.
/// A buyer pays more and receives a lower yield. For sales the local model
/// is increasing in order size only where $\alpha+\beta x\geq0$.
#[inline]
pub fn evaluate_jarrow_protter_liquidity_supply_term_structure<S: Real>(
    spec: &JarrowProtterLiquidityCurveSpec<S>,
) -> JarrowProtterLiquidityCurveMetrics<S> {
    let tau = spec.maturity_years.max_val(S::zero());
    let p_mid = (-spec.frictionless_zero_yield * tau).exp();
    let loading = decay_ratio(spec.maturity_resiliency_decay.max_val(S::zero()) * tau);
    let x = spec.block_order_size;
    let markup =
        loading * x * (spec.linear_supply_slope + spec.quadratic_supply_curvature * x * 0.5);
    let p_exec = ((markup - spec.frictionless_zero_yield) * tau).exp();
    let quad_cost = p_mid * tau * loading * spec.linear_supply_slope * x * x * 0.5;
    let yield_impact = -markup;

    JarrowProtterLiquidityCurveMetrics {
        frictionless_bond_price: p_mid,
        execution_supply_bond_price: p_exec,
        quadratic_liquidity_cost: quad_cost,
        execution_yield_impact_bps: yield_impact * S::from_f64(10_000.0),
    }
}

/// Input specification for the Kijima, Tanaka & Wong (2009) multi-quality
/// linear-Gaussian IBOR-OIS basis curve and convexity adjustment model.
///
/// Reference: Kijima, M., Tanaka, K., & Wong, T. (2009), "A Multi-Quality
/// Model of Interest Rates," *Quantitative Finance* 9(2), 133-145.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KijimaTanakaMultiCurveSpec<S> {
    /// Current instantaneous IBOR-OIS spread $s_0$ (decimal).
    pub initial_ibor_ois_spread: S,
    /// Long-run mean IBOR-OIS spread $\theta_s$ (decimal).
    pub long_run_ibor_ois_spread: S,
    /// Nonnegative mean-reversion speed of the IBOR-OIS spread.
    pub spread_mean_reversion: S,
    /// Nonnegative OIS discount short-rate volatility.
    pub ois_volatility: S,
    /// Nonnegative IBOR-OIS spread volatility.
    pub spread_volatility: S,
    /// Instantaneous correlation between OIS rate and spread, in `[-1,1]`.
    pub rate_spread_correlation: S,
    /// Basis swap horizon in years. Zero gives the instantaneous spread.
    pub swap_maturity_years: S,
}

/// Analytical outputs from [`evaluate_kijima_tanaka_linear_basis_multi_curve_swap`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KijimaTanakaMultiCurveMetrics<S> {
    /// Risk-neutral expected average spread $\bar{s}_{\mathbb{Q}}(T)$ (in bps).
    pub expected_average_spread_bps: S,
    /// OIS forward-measure cross-factor Girsanov convexity adjustment (in bps).
    pub cross_curve_convexity_bps: S,
    /// Self-spread Jensen variance convexity adjustment (in bps).
    pub spread_variance_convexity_bps: S,
    /// Continuously compounded par spread for one terminal payment, in basis points.
    pub multi_curve_basis_swap_spread_bps: S,
}

/// Gaussian spread scenario inspired by Kijima, Tanaka & Wong (2009).
/// The OIS factor reverts at half the speed of the spread. Match terminal
/// growth under the OIS forward measure. For integrated spread I and
/// integrated OIS rate R the annual quote is `(E[I] + Var(I)/2 − Cov(R,I))/T`.
#[inline]
pub fn evaluate_kijima_tanaka_linear_basis_multi_curve_swap<S: Real>(
    spec: &KijimaTanakaMultiCurveSpec<S>,
) -> KijimaTanakaMultiCurveMetrics<S> {
    let bps = S::from_f64(10000.0);
    let t = spec.swap_maturity_years.max_val(S::zero());
    let kappa_s = spec.spread_mean_reversion.max_val(S::zero());
    let sig_d = spec.ois_volatility.max_val(S::zero());
    let sig_s = spec.spread_volatility.max_val(S::zero());
    let rho = spec
        .rate_spread_correlation
        .max_val(-S::one())
        .min_val(S::one());
    let x = kappa_s * t;
    let s_bar = mean_reverting_average(
        spec.initial_ibor_ois_spread,
        spec.long_run_ibor_ois_spread,
        x,
    );
    let conv_cross = -rho * (sig_d * t) * (sig_s * t) * integrated_b_product(x * 0.5, x, 1.);
    let conv_var = (sig_s * t) * (sig_s * t) * integrated_decay_square(x) * 0.5;
    let par_basis = s_bar + conv_cross + conv_var;

    KijimaTanakaMultiCurveMetrics {
        expected_average_spread_bps: s_bar * bps,
        cross_curve_convexity_bps: conv_cross * bps,
        spread_variance_convexity_bps: conv_var * bps,
        multi_curve_basis_swap_spread_bps: par_basis * bps,
    }
}

/// Input specification for the Filipović & Trolle (2013) term structure of
/// interbank risk decomposing LIBOR-OIS spreads into default and liquidity components.
///
/// Reference: Filipović, D., & Trolle, A. B. (2013), "The Term Structure of
/// Interbank Risk," *Journal of Financial Economics* 109(3), 707-733.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FilipovicTrolleInterbankSpec<S> {
    /// Current interbank default arrival intensity $\lambda_{\text{def},0} > 0$.
    pub initial_default_intensity: S,
    /// Long-run interbank default intensity $\bar{\lambda}_{\text{def}} > 0$.
    pub long_run_default_intensity: S,
    /// Default intensity mean-reversion speed $\kappa_{\text{def}} > 0$.
    pub default_mean_reversion: S,
    /// Current non-default liquidity funding spread $\phi_{\text{liq},0} > 0$.
    pub initial_liquidity_spread: S,
    /// Long-run liquidity funding spread $\bar{\phi}_{\text{liq}} > 0$.
    pub long_run_liquidity_spread: S,
    /// Liquidity factor mean-reversion speed $\kappa_{\text{liq}} > 0$.
    pub liquidity_mean_reversion: S,
    /// Interbank tenor $\tau$ (years).
    pub tenor_years: S,
}

/// Analytical outputs from [`evaluate_filipovic_trolle_interbank_risk_term_structure`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FilipovicTrolleInterbankMetrics<S> {
    /// Panel-refreshment-attenuated interbank default spread component (in bps).
    pub default_spread_component_bps: S,
    /// Non-default interbank liquidity spread component (in bps).
    pub liquidity_spread_component_bps: S,
    /// Total interbank LIBOR-OIS spread at tenor $\tau$ (in bps).
    pub total_interbank_spread_bps: S,
    /// Share of interbank spread attributable to credit default risk $\in [0, 1]$.
    pub default_risk_share: S,
}

/// Reduced term averages inspired by Filipović & Trolle (2013).
/// The credit input is an intensity with 60% LGD. The local panel-refresh
/// proxy multiplies mean credit loss by its average decay over one quarter.
#[inline]
pub fn evaluate_filipovic_trolle_interbank_risk_term_structure<S: Real>(
    spec: &FilipovicTrolleInterbankSpec<S>,
) -> FilipovicTrolleInterbankMetrics<S> {
    let bps = S::from_f64(1e4);
    let tau = spec.tenor_years.max_val(S::zero());
    let k = spec.default_mean_reversion.max_val(S::zero());
    let def_rate = mean_reverting_average(
        spec.initial_default_intensity.max_val(S::zero()),
        spec.long_run_default_intensity.max_val(S::zero()),
        k * tau,
    ) * decay_ratio(k * 0.25)
        * 0.6;
    let liq_rate = mean_reverting_average(
        spec.initial_liquidity_spread.max_val(S::zero()),
        spec.long_run_liquidity_spread.max_val(S::zero()),
        spec.liquidity_mean_reversion.max_val(S::zero()) * tau,
    );
    let tot_rate = def_rate + liq_rate;
    let def_share = spread_share(def_rate, tot_rate);

    FilipovicTrolleInterbankMetrics {
        default_spread_component_bps: def_rate * bps,
        liquidity_spread_component_bps: liq_rate * bps,
        total_interbank_spread_bps: tot_rate * bps,
        default_risk_share: def_share,
    }
}

/// Input specification for the Angelini, Nobili & Picillo (2011) unsecured
/// interbank money-market spread decomposition into borrower credit risk,
/// lender liquidity hoarding, and aggregate risk aversion.
///
/// Reference: Angelini, P., Nobili, A., & Picillo, C. (2011), "The Interbank
/// Market after August 2007: What Has Changed, and Why?," *Journal of Money,
/// Credit and Banking* 43(5), 923–958.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AngeliniNobiliPicilloInterbankSpec<S> {
    /// Aggregate market risk aversion / VIX proxy $RA_t > 0$.
    pub aggregate_risk_aversion: S,
    /// Borrower bank solvency / non-performing loan ratio $B_{\text{credit}} > 0$.
    pub borrower_credit_weakness: S,
    /// Lender bank liquidity-hoarding shortfall ratio $L_{\text{hoard}} > 0$.
    pub lender_liquidity_hoarding: S,
    /// Loan maturity tenor $\tau > 0$ (years).
    pub loan_tenor_years: S,
    /// Borrower relationship discount factor $\delta_{\text{rel}} \in [0, 1)$.
    pub relationship_lending_discount: S,
}

/// Analytical outputs from [`evaluate_angelini_nobili_picillo_interbank_borrower_lender_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AngeliniNobiliPicilloInterbankMetrics<S> {
    /// Aggregate risk-aversion common component of the interbank spread (in bps).
    pub common_risk_aversion_spread_bps: S,
    /// Borrower-specific credit risk surcharge (in bps).
    pub borrower_credit_surcharge_bps: S,
    /// Lender-specific precautionary liquidity-hoarding premium (in bps).
    pub lender_hoarding_premium_bps: S,
    /// Total unsecured interbank over OIS spread (in bps).
    pub total_interbank_spread_bps: S,
}

/// Evaluates the Angelini, Nobili & Picillo (2011) borrower-credit vs
/// lender-hoarding interbank money-market spread decomposition.
#[inline]
pub fn evaluate_angelini_nobili_picillo_interbank_borrower_lender_spread<S: Real>(
    spec: &AngeliniNobiliPicilloInterbankSpec<S>,
) -> AngeliniNobiliPicilloInterbankMetrics<S> {
    let bps = S::from_f64(10000.0);
    let ra = spec.aggregate_risk_aversion.max_val(S::zero());
    let b_cred = spec.borrower_credit_weakness.max_val(S::zero());
    let l_hoard = spec.lender_liquidity_hoarding.max_val(S::zero());
    let tau = spec.loan_tenor_years.max_val(S::zero());
    let rel = fraction(spec.relationship_lending_discount);

    let tenor_scale = S::from_f64(0.5) + tau.sqrt();
    let s_common = S::from_f64(0.012) * ra * tenor_scale;
    // Borrower credit sensitivity rises nonlinearly with aggregate risk aversion
    let s_borrower = S::from_f64(0.045)
        * b_cred
        * (S::one() + S::from_f64(1.5) * ra)
        * (S::one() - S::from_f64(0.4) * rel);
    // Lender liquidity hoarding increases steeper with loan maturity tau
    let s_lender = S::from_f64(0.038) * l_hoard * (S::one() + ra) * tenor_scale;
    let s_tot = s_common + s_borrower + s_lender;

    AngeliniNobiliPicilloInterbankMetrics {
        common_risk_aversion_spread_bps: s_common * bps,
        borrower_credit_surcharge_bps: s_borrower * bps,
        lender_hoarding_premium_bps: s_lender * bps,
        total_interbank_spread_bps: s_tot * bps,
    }
}

/// Input specification for the Bech & Klee (2011) federal funds market GSE vs bank
/// bargaining power and IOER-EFFR corridor spread model (`evaluate_bech_klee_fed_funds_bargaining_basis`).
///
/// Reference: Bech, M. L., & Klee, E. (2011), "The mechanics of a graceful exit: Bargaining in
/// the federal funds market," *Journal of Monetary Economics* 58(2), 99–111.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BechKleeFedFundsBargainingSpec<S: Real> {
    /// Interest on Excess Reserves (IOER) rate $r_{\text{IOER}}$ (annualized decimal, e.g., `0.045`).
    pub ioer_rate: S,
    /// Discount window primary credit penalty rate $r_{\text{DW}} > r_{\text{IOER}}$ (annualized decimal, e.g., `0.0525`).
    pub discount_window_rate: S,
    /// Depository institution bargaining power against non-IOER-eligible GSEs $\theta_{\text{bank}} \in [0, 1]$ (e.g., `0.62`).
    pub bank_bargaining_power: S,
    /// Aggregate excess reserve balance scarcity factor $\zeta_{\text{scarcity}} > 0$ (e.g., `0.25`).
    pub reserve_scarcity_probability: S,
    /// GSE overnight cash share in total federal funds volume $\omega_{\text{GSE}} \in [0, 1]$ (e.g., `0.58`).
    pub gse_lending_market_share: S,
}

/// Output metrics for [`evaluate_bech_klee_fed_funds_bargaining_basis`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BechKleeFedFundsBargainingMetrics<S: Real> {
    /// Inter-bank competitive overnight rate $r_{\text{bank}} = r_{\text{IOER}} + \zeta_{\text{scarcity}}(r_{\text{DW}} - r_{\text{IOER}})$.
    pub interbank_clearing_rate: S,
    /// Bilateral Nash-bargained GSE lending rate between the outside option and the bank rate.
    pub gse_bargained_lending_rate: S,
    /// Model volume-weighted mean federal funds rate $r_{\text{EFFR}}$.
    pub effective_fed_funds_rate: S,
    /// IOER-minus-EFFR segmented corridor wedge in basis points $10000(r_{\text{IOER}} - r_{\text{EFFR}})$.
    pub ioer_effr_corridor_wedge_bps: S,
}

/// Two-segment scenario inspired by Bech & Klee (2011).
/// The assumed GSE outside option is 76% of IOER. We report the model's
/// volume-weighted mean. Scarcity can raise either segment above IOER.
#[inline]
pub fn evaluate_bech_klee_fed_funds_bargaining_basis<S: Real>(
    spec: &BechKleeFedFundsBargainingSpec<S>,
) -> BechKleeFedFundsBargainingMetrics<S> {
    let r_ioer = spec.ioer_rate;
    let scarcity =
        fraction(spec.reserve_scarcity_probability) * (spec.discount_window_rate - r_ioer);
    let r_bank = r_ioer + scarcity;
    let concession = fraction(spec.bank_bargaining_power) * (scarcity + r_ioer * 0.24);
    let r_gse = r_bank - concession;
    let average_concession = fraction(spec.gse_lending_market_share) * concession;
    let r_effr = r_bank - average_concession;
    let wedge_bps = (average_concession - scarcity) * 1e4;

    BechKleeFedFundsBargainingMetrics {
        interbank_clearing_rate: r_bank,
        gse_bargained_lending_rate: r_gse,
        effective_fed_funds_rate: r_effr,
        ioer_effr_corridor_wedge_bps: wedge_bps,
    }
}

/// Input specification for the Hamilton (1996) daily reserve maintenance period
/// and settlement-Wednesday federal funds rate model (`evaluate_hamilton_daily_reserve_maintenance_fed_funds`).
///
/// Reference: Hamilton, J. D. (1996), "The daily market for federal funds,"
/// *Journal of Political Economy* 104(1), 26–56.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HamiltonDailyReserveFedFundsSpec<S: Real> {
    /// Target / baseline interbank federal funds rate $i_{\text{target}} > 0$ (annualized decimal, e.g., `0.045`).
    pub baseline_fed_funds_rate: S,
    /// Discount window penalty spread over target $\pi_{\text{dw}} > 0$ (annualized decimal, e.g., `0.0075`).
    pub discount_window_penalty_spread: S,
    /// Cumulative reserve deficiency ratio $z_t$ relative to settlement requirement (e.g., `0.32`).
    pub reserve_deficiency_z_score: S,
    /// Line-of-defense transaction / overnight carry friction $\delta_{\text{line}} > 0$ breaking the martingale hypothesis (e.g., `0.0012`).
    pub line_of_defense_friction: S,
    /// Remaining days in the two-week reserve maintenance period $D_{\text{rem}} \ge 1$ (e.g., `2.0`).
    pub remaining_maintenance_days: S,
}

/// Output metrics for [`evaluate_hamilton_daily_reserve_maintenance_fed_funds`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HamiltonDailyReserveFedFundsMetrics<S: Real> {
    /// Probability of end-of-period reserve deficiency forcing discount window borrowing $\Phi(z_t / \sqrt{D_{\text{rem}}})$.
    pub settlement_deficiency_probability: S,
    /// Expected martingale violation drift $i_t - \mathbb{E}_t[i_{T_{\text{settle}}}]$ in basis points.
    pub martingale_departure_wedge_bps: S,
    /// Settlement-Wednesday conditional rate volatility amplification in basis points.
    pub settlement_day_volatility_bps: S,
    /// Equilibrium daily federal funds rate in basis points.
    pub equilibrium_daily_fed_funds_bps: S,
}

/// Evaluates the Hamilton (1996) daily federal funds reserve-maintenance model, showing why
/// line-of-defense reserve accounting frictions violate the martingale hypothesis across the
/// two-week maintenance period and generate sharp rate spikes and volatility on settlement Wednesday.
#[inline]
pub fn evaluate_hamilton_daily_reserve_maintenance_fed_funds<S: Real>(
    spec: &HamiltonDailyReserveFedFundsSpec<S>,
) -> HamiltonDailyReserveFedFundsMetrics<S> {
    let i_base = spec.baseline_fed_funds_rate;
    let pen = spec.discount_window_penalty_spread.max_val(S::zero());
    let z_def = spec.reserve_deficiency_z_score;
    let fric = spec.line_of_defense_friction.max_val(S::zero());
    let d_rem = positive_scale(spec.remaining_maintenance_days);
    let sqrt_d_rem = d_rem.sqrt();

    let eff_z = z_def / sqrt_d_rem;
    let p_short = eff_z.norm_cdf();
    let phi_z = eff_z.norm_pdf();

    let mart_wedge_bps = S::from_f64(10_000.0)
        * fric
        * (S::one() + S::from_f64(1.5) / d_rem)
        * (S::one() + S::from_f64(0.2) * p_short);
    let settle_vol_bps =
        S::from_f64(10_000.0) * pen * phi_z / sqrt_d_rem + S::from_f64(0.5) * mart_wedge_bps;
    let eq_rate_bps = S::from_f64(10_000.0) * (i_base + pen * p_short) + mart_wedge_bps;

    HamiltonDailyReserveFedFundsMetrics {
        settlement_deficiency_probability: p_short,
        martingale_departure_wedge_bps: mart_wedge_bps,
        settlement_day_volatility_bps: settle_vol_bps,
        equilibrium_daily_fed_funds_bps: eq_rate_bps,
    }
}

// Limit of Φ(gap / width − threshold) for a deterministic payment gap.
fn normal_probability<T: Real>(gap: T, width: T, threshold: f64) -> T {
    if width.val() > 0. {
        (gap / width - threshold).norm_cdf()
    } else if gap.val() > 0. {
        T::one()
    } else if gap.val() < 0. {
        T::zero()
    } else {
        T::from_f64((-threshold).norm_cdf())
    }
}

/// Input specification for the Afonso & Lagos (2015) intraday over-the-counter search
/// and bilateral bargaining model for the federal funds market (`evaluate_afonso_lagos_otc_fed_funds_search_bargaining`).
///
/// Reference: Afonso, G., & Lagos, R. (2015), "Trade dynamics in the market for federal funds,"
/// *Econometrica* 83(1), 263–313.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AfonsoLagosFedFundsSearchSpec<S: Real> {
    /// Discount window primary credit penalty rate $r_{\text{DW}} > 0$ (annualized decimal, e.g., `0.055`).
    pub discount_window_penalty_rate: S,
    /// Interest on reserve balances rate $r_{\text{IOR}} < r_{\text{DW}}$ (annualized decimal, e.g., `0.048`).
    pub interest_on_reserves_rate: S,
    /// Bilateral OTC meeting arrival intensity $\lambda_{\text{search}} > 0$ over the remaining trading session (e.g., `3.2`).
    pub otc_meeting_intensity: S,
    /// Aggregate banking system excess reserve ratio $\bar{k} \in (-0.5, 0.8)$ relative to target (e.g., `0.15`).
    pub aggregate_excess_reserve_ratio: S,
    /// Cross-sectional dispersion of bank reserve imbalances $\sigma_k > 0$ (e.g., `0.24`).
    pub reserve_imbalance_dispersion: S,
}

/// Output metrics for [`evaluate_afonso_lagos_otc_fed_funds_search_bargaining`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AfonsoLagosFedFundsSearchMetrics<S: Real> {
    /// Probability of at least one effective meeting, assuming each encounter clears with probability 1/2.
    pub expected_reallocation_efficiency: S,
    /// Equilibrium volume-weighted OTC federal funds rate (annualized decimal).
    pub equilibrium_otc_fed_funds_rate: S,
    /// Intraday cross-sectional fed funds rate dispersion in basis points.
    pub bilateral_rate_dispersion_bps: S,
    /// Corridor spread compression relative to discount window penalty in basis points.
    pub corridor_window_discount_bps: S,
}

/// Afonso–Lagos-inspired Poisson search scenario. The meeting efficiency
/// uses independent 50% thinning. The corridor and dispersion loadings are
/// illustrative reductions of bilateral trade dynamics.
#[inline]
pub fn evaluate_afonso_lagos_otc_fed_funds_search_bargaining<S: Real>(
    spec: &AfonsoLagosFedFundsSearchSpec<S>,
) -> AfonsoLagosFedFundsSearchMetrics<S> {
    let r_dw = spec.discount_window_penalty_rate;
    let r_ior = spec.interest_on_reserves_rate.min_val(r_dw);
    let corridor = r_dw - r_ior;
    let lam = spec.otc_meeting_intensity.max_val(S::zero());
    let sig = spec.reserve_imbalance_dispersion.max_val(S::zero());
    let realloc_eff = -(-lam * 0.5).exp_m1();
    let excess = spec.aggregate_excess_reserve_ratio;
    let width = sig * (lam * 0.35 + 1.);
    let p_deficit = normal_probability(-excess, width, 0.);
    let credit = realloc_eff * 0.25;
    let eq_rate = r_ior + corridor * p_deficit * (S::one() - credit);
    let disp_bps = corridor * sig * (S::one() - realloc_eff * 0.6) * (p_deficit * 0.2 + 1.) * 1e4;
    let win_disc_bps =
        corridor * (normal_probability(excess, width, 0.) + p_deficit * credit) * 1e4;

    AfonsoLagosFedFundsSearchMetrics {
        expected_reallocation_efficiency: realloc_eff,
        equilibrium_otc_fed_funds_rate: eq_rate,
        bilateral_rate_dispersion_bps: disp_bps,
        corridor_window_discount_bps: win_disc_bps,
    }
}

/// Input specification for the Furfine (2001) overnight interbank peer monitoring,
/// credit tiering, and relationship-lending spread model (`evaluate_furfine_interbank_overnight_credit_tiering`).
///
/// Reference: Furfine, C. H. (2001), "Banks as monitors of other banks: Evidence from the
/// overnight federal funds market," *Journal of Business* 74(1), 33–57.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FurfineInterbankCreditTieringSpec<S: Real> {
    /// Risk-free overnight policy benchmark rate $r_{\text{OIS}} > 0$ (annualized decimal, e.g., `0.045`).
    pub benchmark_overnight_rate: S,
    /// Borrower bank non-performing asset / credit risk ratio $NPA_i > 0$ (decimal, e.g., `0.022`).
    pub borrower_credit_risk_ratio: S,
    /// Borrower bank Tier-1 capital buffer above regulatory minimum $k_{\text{buffer}} > 0$ (decimal, e.g., `0.035`).
    pub borrower_capital_buffer: S,
    /// Bilateral interbank relationship intensity / repeated-dealing index $\theta_{\text{rel}} \in (0, 2)$ (e.g., `0.65`).
    pub bilateral_relationship_intensity: S,
    /// Log transaction loan size indicator $q_{\text{size}} > 0$ (e.g., `1.20`).
    pub log_transaction_size_factor: S,
}

/// Output metrics for [`evaluate_furfine_interbank_overnight_credit_tiering`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FurfineInterbankCreditTieringMetrics<S: Real> {
    /// Peer-monitored credit tiering surcharge in basis points before relationship discount.
    pub unmitigated_credit_tiering_bps: S,
    /// Bilateral relationship monitoring discount in basis points.
    pub relationship_monitoring_discount_bps: S,
    /// Net Furfine overnight interbank borrowing spread over benchmark in basis points.
    pub net_interbank_borrowing_spread_bps: S,
    /// Equilibrium transaction-specific overnight interbank rate in basis points.
    pub equilibrium_overnight_rate_bps: S,
}

/// Evaluates the Furfine (2001) overnight interbank peer-monitoring pricing model, showing
/// that banks price borrower default and capital-adequacy risk even in overnight unsecured loans,
/// while strong bilateral lending relationships reduce informational monitoring costs and narrow spreads.
#[inline]
pub fn evaluate_furfine_interbank_overnight_credit_tiering<S: Real>(
    spec: &FurfineInterbankCreditTieringSpec<S>,
) -> FurfineInterbankCreditTieringMetrics<S> {
    let r_ois = spec.benchmark_overnight_rate;
    let npa = spec.borrower_credit_risk_ratio.max_val(S::zero());
    let cap_buf = positive_scale(spec.borrower_capital_buffer);
    let rel = spec.bilateral_relationship_intensity.max_val(S::zero());
    let q_sz = spec.log_transaction_size_factor.max_val(S::zero());

    let raw_tier_bps = S::from_f64(18.0) * (npa / cap_buf) * (S::one() + S::from_f64(0.15) * q_sz);
    let rel_factor = S::one() / (S::one() + S::from_f64(0.45) * rel);
    let net_spread_bps = raw_tier_bps * rel_factor;
    let rel_disc_bps = net_spread_bps * (rel * 0.45);
    let eq_rate_bps = S::from_f64(10_000.0) * r_ois + net_spread_bps;

    FurfineInterbankCreditTieringMetrics {
        unmitigated_credit_tiering_bps: raw_tier_bps,
        relationship_monitoring_discount_bps: rel_disc_bps,
        net_interbank_borrowing_spread_bps: net_spread_bps,
        equilibrium_overnight_rate_bps: eq_rate_bps,
    }
}

/// Configuration for the Poole (1968, *Journal of Finance*, 23(5), 769–791) and
/// Whitesell (2006, *Journal of Monetary Economics*, 53(6), 1177–1195) central bank
/// standing-facility corridor and stochastic reserve-demand model (`evaluate_poole_whitesell_corridor_reserve_demand`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PooleWhitesellCorridorReserveSpec<S> {
    /// Central bank overnight deposit facility floor rate $r_{\text{dep}}$ (bps, e.g., 425.0).
    pub deposit_facility_rate_bps: S,
    /// Central bank overnight marginal lending (Lombard / discount) ceiling rate $r_{\text{lomb}}$ (bps, e.g., 475.0).
    pub lending_facility_rate_bps: S,
    /// Aggregate banking system excess reserve buffer $R$ ($B, e.g., 18.0).
    pub aggregate_reserve_buffer: S,
    /// End-of-day clearing payment shock volatility $\sigma_u$ ($B, e.g., 25.0).
    pub payment_shock_volatility: S,
    /// OTC interbank search and transaction friction wedge $\delta_{\text{otc}}$ (bps, e.g., 6.0).
    pub interbank_friction_wedge_bps: S,
}

/// Output metrics for [`evaluate_poole_whitesell_corridor_reserve_demand`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PooleWhitesellCorridorReserveMetrics<S> {
    /// Probability of an end-of-day reserve deficiency $\Phi(-R / \sigma_u)$.
    pub reserve_deficiency_probability: S,
    /// Equilibrium overnight interbank rate $r_{\text{ON}}(R)$ (bps).
    pub equilibrium_overnight_rate_bps: S,
    /// Spread of the overnight rate above the deposit floor $r_{\text{ON}}(R) - r_{\text{dep}}$ (bps).
    pub floor_to_overnight_spread_bps: S,
    /// Marginal liquidity slope $-\partial r_{\text{ON}} / \partial R$ (bps per $B of reserves).
    pub marginal_reserve_liquidity_slope_bps: S,
}

/// One-day Poole–Whitesell corridor with an illustrative OTC wedge.
/// Zero shock volatility uses the symmetric Gaussian limit. At zero reserves
/// the limiting slope is infinite for a positive corridor width.
/// The signed slope includes the wedge, which can reverse it in a tight corridor.
/// With deficiency probability `p`, multiply the shock density by
/// `width + 4 * wedge * (1 - 2p)` to obtain the slope in bps per billion.
/// $$r_{\text{ON}}(R) = r_{\text{dep}} + (r_{\text{lomb}} - r_{\text{dep}})\Phi\!\left(-\frac{R}{\sigma_u}\right) + \delta_{\text{otc}} \cdot 4\Phi\!\left(-\frac{R}{\sigma_u}\right)\left(1 - \Phi\!\left(-\frac{R}{\sigma_u}\right)\right)$$
#[inline]
pub fn evaluate_poole_whitesell_corridor_reserve_demand<S: Real>(
    spec: &PooleWhitesellCorridorReserveSpec<S>,
) -> PooleWhitesellCorridorReserveMetrics<S> {
    let r_dep = spec.deposit_facility_rate_bps;
    let r_lomb = spec.lending_facility_rate_bps;
    let r_buf = spec.aggregate_reserve_buffer;
    let sigma = spec.payment_shock_volatility.max_val(S::zero());
    let width = (r_lomb - r_dep).max_val(S::zero());
    let wedge = spec.interbank_friction_wedge_bps.max_val(S::zero());
    // Price from the nearer facility, so the distance to the ceiling can
    // be quadratic in a small Gaussian tail when width = 4 × wedge.
    let shortage = r_buf.val() < 0.;
    let d = if shortage { -wedge } else { wedge };
    let (tail, gap, slope_bps) = if sigma.val() == 0. {
        if r_buf.val() == 0. {
            let slope = if width.val() > 0. {
                S::from_f64(f64::INFINITY)
            } else {
                S::zero()
            };
            (S::from_f64(0.5), width * 0.5 + d, slope)
        } else {
            (S::zero(), S::zero(), S::zero())
        }
    } else {
        let x = (if shortage { -r_buf } else { r_buf }) / sigma;
        if x.val() <= 0.5 {
            // Close to balance, computing 1 − 2Φ(−x) by subtraction loses the slope.
            let e = (x * std::f64::consts::FRAC_1_SQRT_2).erf();
            let tail = (S::one() - e) * 0.5;
            let gap = width * tail + d * (S::one() - e * e);
            (tail, gap, (width + d * e * 4.) * x.norm_pdf() / sigma)
        } else if x.val() < 26. {
            let tail = (-x).norm_cdf();
            let linear = width + d * 4.;
            let quad = d * tail * 4.;
            (
                tail,
                (linear - quad) * tail,
                (linear - quad * 2.) * x.norm_pdf() / sigma,
            )
        } else {
            scaled_corridor_tail(x, sigma, width, d)
        }
    };
    let (p_def, spread_bps, r_on) = if shortage {
        (S::one() - tail, width - gap, (r_dep + width) - gap)
    } else {
        (tail, gap, r_dep + gap)
    };

    PooleWhitesellCorridorReserveMetrics {
        reserve_deficiency_probability: p_def,
        equilibrium_overnight_rate_bps: r_on,
        floor_to_overnight_spread_bps: spread_bps,
        marginal_reserve_liquidity_slope_bps: slope_bps,
    }
}

// The square of the tail approaches subnormal range by 26 standard
// deviations. Carry φ(x) outside the products until the result is in bps.
#[cold]
fn scaled_corridor_tail<S: Real>(x: S, sigma: S, width: S, wedge: S) -> (S, S, S) {
    let c = ScaledJetCoeff::from_f64;
    let (_, phi) = ql_math::scaled_math::scaled_normal_tail(c(x.val()));
    if phi.is_zero() {
        return (S::zero(), S::zero(), S::zero());
    }
    let density = (-(x - x.val()) * (x + x.val()) * 0.5).exp();
    let t = density * ql_math::normal_mills_ratio_ad(x);
    let linear = width + wedge * 4.;
    let inv = S::from_f64(sigma.val()) / sigma;
    let tail = S::sum_products(&[(phi, [t])]);
    let gap = S::sum_products(&[
        (phi, [linear, t, S::one()]),
        (-phi * phi * 4., [wedge, t, t]),
    ]);
    let slope = S::sum_products(&[
        (phi / sigma.val(), [linear, density, inv, S::one()]),
        (-phi * phi * 8. / sigma.val(), [wedge, density, inv, t]),
    ]);
    (tail, gap, slope)
}

/// Configuration for the Carpenter & Demiralp (2006, *Journal of Money, Credit and Banking*, 38(4), 901–920)
/// non-linear daily open-market-operations liquidity effect and reserve maintenance cycle model
/// (`evaluate_carpenter_demiralp_liquidity_effect_reserve_balances`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarpenterDemiralpLiquidityEffectSpec<S> {
    /// Target federal funds rate $r_{\text{target}}$ (bps, e.g., 450.0).
    pub target_fed_funds_rate_bps: S,
    /// Unanticipated reserve supply shock $\Delta R_t$ ($B, e.g., -3.5).
    pub unanticipated_reserve_shock: S,
    /// Strictly positive baseline reserve balance in billions.
    pub baseline_reserve_balance: S,
    /// Maintenance period day convexity weight $\omega_{\text{maint}} \in (0, 2)$ (e.g., 1.35).
    pub maintenance_period_day_weight: S,
    /// Large-bank clearing concentration share $\theta_{\text{large}} \in [0, 1]$ (e.g., 0.62).
    pub large_bank_clearing_share: S,
}

/// Output metrics for [`evaluate_carpenter_demiralp_liquidity_effect_reserve_balances`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarpenterDemiralpLiquidityEffectMetrics<S> {
    /// Non-linear liquidity-effect fed funds rate deviation $\Delta r_{\text{FF}}$ (bps).
    pub liquidity_effect_rate_deviation_bps: S,
    /// Realized equilibrium federal funds rate (bps).
    pub realized_fed_funds_rate_bps: S,
    /// Marginal liquidity slope $-\partial r_{\text{FF}} / \partial \Delta R_t$ (bps per $B).
    pub marginal_reserve_shock_slope_bps: S,
    /// Large-bank distribution pressure index.
    pub large_bank_distribution_pressure: S,
}

/// Evaluates the Carpenter & Demiralp (2006) daily open-market-operations liquidity effect model,
/// capturing the non-linear inverse relationship between unanticipated reserve supply shocks
/// $\Delta R_t$ and the federal funds–target spread across the reserve maintenance period.
#[inline]
pub fn evaluate_carpenter_demiralp_liquidity_effect_reserve_balances<S: Real>(
    spec: &CarpenterDemiralpLiquidityEffectSpec<S>,
) -> CarpenterDemiralpLiquidityEffectMetrics<S> {
    let r_tgt = spec.target_fed_funds_rate_bps;
    let d_r = spec.unanticipated_reserve_shock;
    let r0 = positive_scale(spec.baseline_reserve_balance);
    let w_m = spec.maintenance_period_day_weight.max_val(S::zero());
    let th_l = fraction(spec.large_bank_clearing_share);
    let rel_shock = d_r / r0;
    let impact = w_m * 28. * (S::from_f64(0.70) + th_l * 0.60);
    let quadratic = rel_shock * rel_shock * 1.8;
    let dev_bps = -impact * rel_shock * (quadratic + 1.);
    // The deviation is cubic in the shock.
    let slope_bps = impact / r0 * (quadratic * 3. + 1.);
    let r_ff = r_tgt + dev_bps;
    let dist_press = th_l * w_m * (-rel_shock).exp();

    CarpenterDemiralpLiquidityEffectMetrics {
        liquidity_effect_rate_deviation_bps: dev_bps,
        realized_fed_funds_rate_bps: r_ff,
        marginal_reserve_shock_slope_bps: slope_bps,
        large_bank_distribution_pressure: dist_press,
    }
}

/// Configuration for Bartolini, Bertola & Prati (2002, *Journal of Money, Credit and Banking*, 34(1), 137–159)
/// day-to-day federal funds reserve maintenance period martingale deviation and settlement volatility model
/// (`evaluate_bartolini_bertola_prati_day_to_day_monetary_policy_fed_funds`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BartoliniBertolaPratiFedFundsSpec<S> {
    /// Target federal funds rate $r_{\text{target}}$ (bps, e.g., 450.0).
    pub target_fed_funds_rate_bps: S,
    /// Daily liquidity shock standard deviation $\sigma_\nu$ (bps, e.g., 18.0).
    pub daily_liquidity_shock_vol_bps: S,
    /// Central bank intervention aggressiveness / commitment weight $\theta_{\text{CB}} \in [0, 1]$ (e.g., 0.72).
    pub central_bank_intervention_weight: S,
    /// Positive remaining time until reserve maintenance settlement, in days.
    pub days_to_settlement: S,
    /// Transaction cost / overnight interbank friction $c_{\text{tx}}$ (bps, e.g., 3.5).
    pub interbank_transaction_cost_bps: S,
}

/// Output metrics for [`evaluate_bartolini_bertola_prati_day_to_day_monetary_policy_fed_funds`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BartoliniBertolaPratiFedFundsMetrics<S> {
    /// Day-$t$ equilibrium overnight rate volatility $\sigma_r(t)$ (bps).
    pub intraday_rate_volatility_bps: S,
    /// Settlement-day volatility ratio, extended by continuity at zero shock volatility.
    pub settlement_day_volatility_spike_ratio: S,
    /// Martingale deviation spread $r_t - \mathbb{E}_t\[r_T\]$ from transaction and penalty costs (bps).
    pub martingale_deviation_spread_bps: S,
    /// Expected end-of-period reserve deficiency penalty rate (bps).
    pub expected_settlement_rate_bps: S,
}

/// Evaluates the Bartolini, Bertola & Prati (2002) model of day-to-day federal funds rate
/// dynamics across the two-week reserve maintenance period, explaining why interest-rate
/// volatility rises sharply on settlement Wednesdays and decreases with stronger Fed high-frequency
/// intervention commitment $\theta_{\text{CB}}$.
#[inline]
pub fn evaluate_bartolini_bertola_prati_day_to_day_monetary_policy_fed_funds<S: Real>(
    spec: &BartoliniBertolaPratiFedFundsSpec<S>,
) -> BartoliniBertolaPratiFedFundsMetrics<S> {
    let r_tgt = spec.target_fed_funds_rate_bps;
    let sig_v = spec.daily_liquidity_shock_vol_bps.max_val(S::zero());
    let th_cb = fraction(spec.central_bank_intervention_weight);
    let rem_d = positive_scale(spec.days_to_settlement);
    let c_tx = spec.interbank_transaction_cost_bps.max_val(S::zero());

    let today = (S::one() - th_cb * 0.55) / (S::one() + rem_d * 0.45 * th_cb);
    let settlement = S::one() - th_cb * 0.20;
    let vol_t = sig_v * today;
    let vol_settlement = sig_v * settlement;
    let spike_ratio = settlement / today;

    let mart_dev =
        c_tx * (S::one() + S::from_f64(0.30) / rem_d) * (S::one() - S::from_f64(0.40) * th_cb);
    let exp_settle = r_tgt + mart_dev + S::from_f64(0.15) * vol_settlement;

    BartoliniBertolaPratiFedFundsMetrics {
        intraday_rate_volatility_bps: vol_t,
        settlement_day_volatility_spike_ratio: spike_ratio,
        martingale_deviation_spread_bps: mart_dev,
        expected_settlement_rate_bps: exp_settle,
    }
}

/// Input specification for [`evaluate_ashcraft_mcandrews_skeie_precautionary_reserves_interbank`].
///
/// Reference: Ashcraft, A., McAndrews, J., & Skeie, D. (2011), "Precautionary Reserves
/// and the Interbank Market", *Journal of Money, Credit and Banking*, 43(s2), 311–348.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AshcraftMcAndrewsSkeiePrecautionaryReservesSpec<S: Real> {
    /// Late-afternoon payment outflow shock volatility $\sigma_{\text{pay}}$ ($ billions).
    pub payment_shock_volatility_bn: S,
    /// Interbank credit-line rationing / counterparty lending reluctance $\theta_{\text{credit}} \in [0, 1]$.
    pub interbank_credit_reluctance: S,
    /// Discount window stigma plus penalty rate spread above target $s_{\text{DW}}$ (bps).
    pub discount_window_stigma_bps: S,
    /// Aggregate excess reserve supply in the banking system $R_{\text{excess}}$ ($ billions).
    pub aggregate_excess_reserves_bn: S,
    /// Morning vs. afternoon intraday settlement timing weight $\omega_{\text{AM}} \in [0, 1]$.
    pub morning_hoarding_weight: S,
}

/// Output metrics for [`evaluate_ashcraft_mcandrews_skeie_precautionary_reserves_interbank`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AshcraftMcAndrewsSkeiePrecautionaryReservesMetrics<S: Real> {
    /// Precautionary excess reserve demand hoarded by banks ($ billions).
    pub precautionary_reserve_demand_bn: S,
    /// Morning precautionary interbank borrowing premium above target (bps).
    pub morning_precautionary_spread_bps: S,
    /// Afternoon excess-reserve dumping discount below target (bps).
    pub afternoon_dumping_discount_bps: S,
    /// Intraday Fed funds rate volatility induced by precautionary hoarding (bps).
    pub intraday_fed_funds_volatility_bps: S,
}

/// Evaluates the Ashcraft–McAndrews–Skeie (2011) precautionary reserve hoarding and intraday
/// morning-hoarding / afternoon-dumping fed funds rate spread model.
#[inline]
pub fn evaluate_ashcraft_mcandrews_skeie_precautionary_reserves_interbank<S: Real>(
    spec: &AshcraftMcAndrewsSkeiePrecautionaryReservesSpec<S>,
) -> AshcraftMcAndrewsSkeiePrecautionaryReservesMetrics<S> {
    let sigma = spec.payment_shock_volatility_bn.max_val(S::zero());
    let reluctance = fraction(spec.interbank_credit_reluctance);
    let stigma = spec.discount_window_stigma_bps.max_val(S::zero());
    let reserves = spec.aggregate_excess_reserves_bn.max_val(S::zero());
    let am = fraction(spec.morning_hoarding_weight);
    let prec_demand = sigma * (reluctance * 1.65 + 1.) * (stigma / 100.).ln_1p();
    let scarcity = if reserves.val() > 0. {
        -(-prec_demand / reserves).exp_m1()
    } else if prec_demand.val() > 0. {
        S::one()
    } else {
        S::zero()
    };
    let share = if prec_demand.val() > reserves.val() {
        S::one() / (S::one() + reserves / prec_demand)
    } else if reserves.val() > 0. {
        let r = prec_demand / reserves;
        r / (S::one() + r)
    } else {
        S::zero()
    };
    let am_spread = stigma * am * reluctance * scarcity;
    let pm_discount = stigma * 0.45 * (S::one() - am) * share;
    let intraday_vol =
        ql_math::scaled_math::hypot(am_spread, pm_discount) * (reluctance * 0.30 + 1.);

    AshcraftMcAndrewsSkeiePrecautionaryReservesMetrics {
        precautionary_reserve_demand_bn: prec_demand,
        morning_precautionary_spread_bps: am_spread,
        afternoon_dumping_discount_bps: pm_discount,
        intraday_fed_funds_volatility_bps: intraday_vol,
    }
}

/// Input specification for [`evaluate_demiralp_preslopsky_whitesell_fed_funds_intraday_regime`].
///
/// Demiralp, Preslopsky & Whitesell (2006), "Overnight interbank loan markets",
/// *Journal of Economics and Business*, 58(1), 67–83.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DemiralpPreslopskyWhitesellIntradayFedFundsSpec<S: Real> {
    /// Late-afternoon Fedwire payment flow surge volatility $\sigma_{\text{late}}$ (bps).
    pub late_afternoon_flow_volatility_bps: S,
    /// Daylight overdraft fee rate charged by the central bank $f_{\text{OD}}$ (bps).
    pub daylight_overdraft_fee_bps: S,
    /// Maintenance-period settlement-day urgency indicator $\theta_{\text{settle}} \in [0, 1]$.
    pub settlement_day_urgency_weight: S,
    /// Open-market-operation morning liquidity injection size $I_{\text{OMO}}$ ($ billions).
    pub morning_omo_injection_bn: S,
    /// Brokered vs direct interbank trading share $\omega_{\text{broker}} \in [0, 1]$.
    pub brokered_market_share: S,
}

/// Output metrics for [`evaluate_demiralp_preslopsky_whitesell_fed_funds_intraday_regime`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DemiralpPreslopskyWhitesellIntradayFedFundsMetrics<S: Real> {
    /// Late-afternoon (post-15:30 EST) annualized intraday rate volatility (bps).
    pub late_afternoon_volatility_bps: S,
    /// Morning post-OMO rate volatility (bps).
    pub morning_post_omo_volatility_bps: S,
    /// Late-to-morning volatility ratio, extended by continuity at zero shock volatility.
    pub intraday_volatility_amplification_ratio: S,
    /// Daylight overdraft fee-induced intraday term spread (bps).
    pub daylight_overdraft_intraday_spread_bps: S,
}

/// Evaluates the Demiralp–Preslopsky–Whitesell (2006) intraday Federal funds rate volatility
/// timing model across morning OMO execution, daylight overdraft fees, and late-day settlement pressure.
#[inline]
pub fn evaluate_demiralp_preslopsky_whitesell_fed_funds_intraday_regime<S: Real>(
    spec: &DemiralpPreslopskyWhitesellIntradayFedFundsSpec<S>,
) -> DemiralpPreslopskyWhitesellIntradayFedFundsMetrics<S> {
    let sig_late = spec.late_afternoon_flow_volatility_bps.max_val(S::zero());
    let f_od = spec.daylight_overdraft_fee_bps.max_val(S::zero());
    let th_set = fraction(spec.settlement_day_urgency_weight);
    let i_omo = spec.morning_omo_injection_bn.max_val(S::zero());
    let om_brk = fraction(spec.brokered_market_share);

    let morning = (th_set * 0.25 + 1.) * 0.42 / (S::one() + i_omo * 0.08 + om_brk * 0.15);
    let afternoon = (S::one() + th_set * 0.85 + f_od * 0.015)
        * (S::one() - om_brk * 0.12)
        * (S::one() + S::from_f64(0.02) / (S::one() + i_omo));
    let am_vol = sig_late * morning;
    let pm_vol = sig_late * afternoon;
    let amp_ratio = afternoon / morning;
    let od_spread = f_od
        * (S::from_f64(0.55) + S::from_f64(0.45) * th_set)
        * (S::one() - S::from_f64(0.20) * om_brk);

    DemiralpPreslopskyWhitesellIntradayFedFundsMetrics {
        late_afternoon_volatility_bps: pm_vol,
        morning_post_omo_volatility_bps: am_vol,
        intraday_volatility_amplification_ratio: amp_ratio,
        daylight_overdraft_intraday_spread_bps: od_spread,
    }
}

/// Input specification for the Clouse & Dow (1999) discount window fixed cost / regulatory stigma
/// and reserve settlement-day Federal funds rate spike model
/// (`evaluate_clouse_dow_discount_window_stigma_fixed_cost_fed_funds`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClouseDowDiscountWindowStigmaSpec<S: Real> {
    /// Statutory discount window rate in bps ($r_{\text{DW}} > 0$).
    pub discount_window_rate_bps: S,
    /// Non-pecuniary regulatory stigma and fixed administrative borrowing cost in bps ($c_{\text{fixed}} > 0$).
    pub discount_window_stigma_bps: S,
    /// Aggregate reserve deficiency relative to required reserves.
    pub reserve_deficiency_ratio: S,
    /// Reserve shock volatility on settlement days ($\sigma_R > 0$).
    pub reserve_shock_volatility: S,
    /// Statutory overdraft penalty rate in bps ($p_{\text{pen}} > r_{\text{DW}}$).
    pub overdraft_penalty_rate_bps: S,
}

/// Output metrics for [`evaluate_clouse_dow_discount_window_stigma_fixed_cost_fed_funds`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClouseDowDiscountWindowStigmaMetrics<S: Real> {
    /// Effective discount window borrowing threshold rate in bps ($r_{\text{DW}} + c_{\text{fixed}}$).
    pub effective_discount_window_ceiling_bps: S,
    /// Probability of aggregate reserve deficiency forcing discount window usage.
    pub discount_window_borrowing_probability: S,
    /// Equilibrium settlement-day Federal funds rate in bps (can exceed $r_{\text{DW}}$ due to stigma).
    pub equilibrium_fed_funds_rate_bps: S,
    /// Spread of equilibrium Federal funds rate over the statutory discount rate in bps.
    pub spread_over_discount_rate_bps: S,
}

/// Evaluates the Clouse & Dow (1999) fixed-cost / stigma discount window and Federal funds rate
/// scenario (*Journal of Banking & Finance* 23(7), 1015–1029).
#[inline]
pub fn evaluate_clouse_dow_discount_window_stigma_fixed_cost_fed_funds<S: Real>(
    spec: &ClouseDowDiscountWindowStigmaSpec<S>,
) -> ClouseDowDiscountWindowStigmaMetrics<S> {
    let r_dw = spec.discount_window_rate_bps;
    let stigma = spec.discount_window_stigma_bps.max_val(S::zero());
    let gap = spec.reserve_deficiency_ratio - 0.15;
    let sig = spec.reserve_shock_volatility.max_val(S::zero());
    let penalty = (spec.overdraft_penalty_rate_bps - r_dw).max_val(S::zero());
    let effective_discount_window_ceiling_bps = r_dw + stigma;
    let discount_window_borrowing_probability = normal_probability(gap, sig, 0.);
    let tail_penalty_prob = normal_probability(gap, sig, 1.2);
    let spread_over_discount_rate_bps =
        stigma * discount_window_borrowing_probability + penalty * 0.25 * tail_penalty_prob;
    let equilibrium_fed_funds_rate_bps = r_dw + spread_over_discount_rate_bps;

    ClouseDowDiscountWindowStigmaMetrics {
        effective_discount_window_ceiling_bps,
        discount_window_borrowing_probability,
        equilibrium_fed_funds_rate_bps,
        spread_over_discount_rate_bps,
    }
}

/// Input specification for the Ho & Saunders (1981) banking dealer pure interest-rate margin and
/// money-market inventory risk spread model
/// (`evaluate_ho_saunders_dealer_interest_rate_margin_interbank_spread`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HoSaundersDealerInterestMarginSpec<S: Real> {
    /// Loan/deposit arrival intercept-to-slope market power ratio ($\alpha / \beta$ in bps).
    pub arrival_inelasticity_markup_bps: S,
    /// Bank absolute risk aversion parameter ($R > 0$).
    pub bank_risk_aversion: S,
    /// Annualized money-market refinancing volatility in decimal rate units.
    pub refinancing_rate_volatility: S,
    /// Average interbank / institutional transaction size ($Q > 0$, normalized units).
    pub transaction_block_size: S,
    /// Net credit inventory $I_0$ (loans minus deposits), in the same units as Q.
    pub inventory_imbalance: S,
}

/// Output metrics for [`evaluate_ho_saunders_dealer_interest_rate_margin_interbank_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HoSaundersDealerInterestMarginMetrics<S: Real> {
    /// Risk-neutral monopoly / market-structure spread component $\alpha / \beta$ in bps.
    pub market_power_spread_component_bps: S,
    /// Pure interest-rate inventory risk premium $\frac{1}{2} R \sigma_I^2 Q$ in bps.
    pub rate_risk_inventory_premium_bps: S,
    /// Total Ho–Saunders pure dealer interest margin, independent of inventory, in bps.
    pub total_pure_dealer_margin_bps: S,
    /// Inventory contribution to the loan quote, $R \sigma_I^2 I_0 / 2$ in bps.
    pub inventory_skew_quote_adjustment_bps: S,
}

/// Evaluates the Ho & Saunders (1981) pure dealer bank interest margin and money-market rate-risk
/// inventory model (*Journal of Financial and Quantitative Analysis* 16(4), 581-600).
#[inline]
pub fn evaluate_ho_saunders_dealer_interest_rate_margin_interbank_spread<S: Real>(
    spec: &HoSaundersDealerInterestMarginSpec<S>,
) -> HoSaundersDealerInterestMarginMetrics<S> {
    let market_power_spread_component_bps = spec.arrival_inelasticity_markup_bps.max_val(S::zero());
    let risk = spec.bank_risk_aversion.max_val(S::zero());
    let vol = spec.refinancing_rate_volatility.max_val(S::zero());
    // The two symmetric fee quotes each contain a quarter-block premium
    // and opposite inventory adjustments. Convert annual decimals to bps once.
    let premium =
        |size| S::sum_products(&[(ScaledJetCoeff::from_f64(5_000.), [risk, vol, vol, size])]);
    let rate_risk_inventory_premium_bps = premium(spec.transaction_block_size.max_val(S::zero()));
    let inventory_skew_quote_adjustment_bps = premium(spec.inventory_imbalance);
    let total_pure_dealer_margin_bps =
        market_power_spread_component_bps + rate_risk_inventory_premium_bps;

    HoSaundersDealerInterestMarginMetrics {
        market_power_spread_component_bps,
        rate_risk_inventory_premium_bps,
        total_pure_dealer_margin_bps,
        inventory_skew_quote_adjustment_bps,
    }
}
