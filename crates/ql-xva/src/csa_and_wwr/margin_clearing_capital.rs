//! Initial margin (SIMM/MVA), checked vega/curvature IM registries, central clearing (CCP),
//! default fund watermarks, SA-CCR/SA-CVA, Euler netting allocation, and KVA capital engines.

use super::{
    annuity, collateral_csa_mpor::exposure_intervals, default_probability, exposure_multiplier,
    midpoints,
};
use ql_ad::Real;
use std::collections::{BTreeMap, BTreeSet};

// Basel RBC20.1 total minimum capital per unit of RWA, excluding buffers.
const PILLAR_ONE: f64 = 0.08;

#[derive(Clone, Debug, PartialEq)]
pub struct TurlakovGreenKenyonWwrKvaSpec<T: Real = f64> {
    pub time_grid: Vec<T>,
    pub independent_epe_profile: Vec<T>,
    pub pfe_addon_profile: Vec<T>,
    pub base_cpty_hazard: T,
    pub hazard_log_vol: T,
    pub exposure_vol: T,
    pub wwr_correlation_rho: T,
    pub lgd: T,
    pub risk_free_rate: T,
    pub bank_hazard_rate: T,
    /// Counterparty risk weight, e.g. 1.0 for 100% of EAD.
    pub ccr_risk_weight: T,
    pub shareholder_cost_of_capital: T,
    pub capital_return_offset_beta: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TurlakovGreenKenyonWwrKvaReport<T: Real = f64> {
    pub independent_cva: T,
    pub turlakov_wwr_cva: T,
    pub wwr_amplification_multiplier: T,
    pub ccr_sa_ead_t0: T,
    pub green_kenyon_kva: T,
    pub total_wwr_cva_plus_kva: T,
}

/// Each EPE and PFE amount applies to the interval ending on its date.
/// The profiles must match the strictly increasing grid. The first pair
/// also supplies the opening EAD, including when its date is zero.
/// Capital uses the 8% total minimum. Only CVA receives the WWR tilt.
#[inline]
pub fn evaluate_turlakov_green_kenyon_wwr_and_kva<T: Real>(
    s: &TurlakovGreenKenyonWwrKvaSpec<T>,
) -> TurlakovGreenKenyonWwrKvaReport<T> {
    let rows = exposure_intervals(&s.time_grid, &s.independent_epe_profile);
    assert_eq!(
        s.time_grid.len(),
        s.pfe_addon_profile.len(),
        "unpaired PFE profile"
    );
    let lgd_haz = s.lgd * s.base_cpty_hazard;
    let rho_sig = s.wwr_correlation_rho * s.hazard_log_vol * s.exposure_vol;
    let rate_tot = s.risk_free_rate + s.base_cpty_hazard + s.bank_hazard_rate;
    let alpha = crate::sa_ccr_capital::RegulatoryProfileV15::BaselIII2023.alpha();
    let capital_rate = s.ccr_risk_weight * PILLAR_ONE;
    let cap_spread =
        s.shareholder_cost_of_capital - s.capital_return_offset_beta * s.risk_free_rate;
    let mut independent = T::zero();
    let mut tilted = T::zero();
    let mut kva = T::zero();
    let mut opening_ead = T::zero();
    for (i, ((start, end, epe), &addon)) in rows.zip(&s.pfe_addon_profile).enumerate() {
        let ead = (epe + addon) * alpha;
        if i == 0 {
            opening_ead = ead;
        }
        let pv = |rate: T| (-rate * start).exp() * annuity(rate, end - start);
        let weight = pv(rate_tot);
        independent += weight * epe;
        tilted += pv(rate_tot - rho_sig) * epe;
        kva += weight * cap_spread * (capital_rate * ead);
    }
    let ic = lgd_haz * independent;
    let wc = lgd_haz * tilted;
    TurlakovGreenKenyonWwrKvaReport {
        independent_cva: ic,
        turlakov_wwr_cva: wc,
        wwr_amplification_multiplier: exposure_multiplier(independent, tilted),
        ccr_sa_ead_t0: opening_ead,
        green_kenyon_kva: kva,
        total_wwr_cva_plus_kva: wc + kva,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GregorySaCvaEulerNettingSpec<T: Real = f64> {
    pub cva_delta_sensitivities: [T; 2],
    pub cva_hedge_sensitivities: [T; 2],
    pub delta_risk_weights: [T; 2],
    pub intra_bucket_corr_rho: T,
    pub cva_vega_sensitivity: T,
    pub vega_risk_weight: T,
    /// Signed factor loadings. Each stand-alone exposure is its absolute norm.
    pub subportfolio_exposures: [T; 3],
    pub exposure_corr_3x3: [[T; 3]; 3],
    pub cpty_hazard_rate: T,
    pub cpty_lgd: T,
    pub horizon_years: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GregorySaCvaEulerNettingReport<T: Real = f64> {
    pub sa_cva_delta_capital: T,
    pub sa_cva_vega_capital: T,
    pub total_sa_cva_capital: T,
    pub standalone_cva_sum: T,
    pub netted_portfolio_cva: T,
    pub netting_cva_reduction_benefit: T,
    pub euler_allocated_cva: [T; 3],
    pub netting_set_euler_allocation_error: T,
}

#[inline]
/// Legacy two-factor educational proxy (m=1.25 and smoothed zero Vega/Euler error),
/// not MAR50 SA-CVA. The checked sibling uses exact zero norms and m=1.
pub fn evaluate_gregory_sa_cva_and_euler_netting_allocation<T: Real>(
    s: &GregorySaCvaEulerNettingSpec<T>,
) -> GregorySaCvaEulerNettingReport<T> {
    let kd = gregory_delta(s).map_or_else(|_| T::from_f64(f64::NAN), |(v, _)| v * 1.25);
    let kv = crate::saccr::scaled_hypot(
        s.vega_risk_weight * s.cva_vega_sensitivity,
        T::from_f64(1e-12),
    ) * 1.25;
    let net = crate::sa_cva::norm_v16(&s.subportfolio_exposures, |i, j| s.exposure_corr_3x3[i][j])
        .map_or_else(|_| T::from_f64(f64::NAN), |(v, _)| v);
    let mut report = allocate_cva(s, net, kd, kv);
    report.netting_set_euler_allocation_error = crate::saccr::scaled_hypot(
        report.netting_set_euler_allocation_error,
        T::from_f64(1e-15),
    );
    report
}

fn gregory_delta<T: Real>(
    s: &GregorySaCvaEulerNettingSpec<T>,
) -> Result<(T, bool), crate::SaCvaErrorV16> {
    let h =
        std::array::from_fn::<_, 2, _>(|i| s.delta_risk_weights[i] * s.cva_hedge_sensitivities[i]);
    let w = std::array::from_fn::<_, 2, _>(|i| {
        s.delta_risk_weights[i] * (s.cva_delta_sensitivities[i] - s.cva_hedge_sensitivities[i])
    });
    crate::sa_cva::norm_v16(&[w[0], w[1], h[0] * 0.1, h[1] * 0.1], |i, j| {
        if i == j {
            T::one()
        } else if i < 2 && j < 2 {
            s.intra_bucket_corr_rho
        } else {
            T::zero()
        }
    })
}

fn allocate_cva<T: Real>(
    s: &GregorySaCvaEulerNettingSpec<T>,
    net: T,
    kd: T,
    kv: T,
) -> GregorySaCvaEulerNettingReport<T> {
    use ql_ad::{ScaledJetCoeff, sum_products};
    let one = ScaledJetCoeff::from_f64(1.0);
    let alpha = s.cpty_lgd * default_probability(s.cpty_hazard_rate, s.horizon_years);
    let positions = s.subportfolio_exposures;
    let cva = alpha * net;
    let standalone = sum_products(&positions.map(|v| (one, [alpha, v.abs()])));
    let euler = std::array::from_fn(|i| {
        if net.val() == 0.0 {
            return T::zero();
        }
        let row = sum_products(&std::array::from_fn::<_, 3, _>(|j| {
            (one, [s.exposure_corr_3x3[i][j], positions[j]])
        }));
        alpha * positions[i] * (row / net)
    });
    let error = sum_products(&[
        (one, [cva]),
        (-one, [euler[0]]),
        (-one, [euler[1]]),
        (-one, [euler[2]]),
    ]);
    GregorySaCvaEulerNettingReport {
        sa_cva_delta_capital: kd,
        sa_cva_vega_capital: kv,
        total_sa_cva_capital: kd + kv,
        standalone_cva_sum: standalone,
        netted_portfolio_cva: cva,
        netting_cva_reduction_benefit: standalone - cva,
        euler_allocated_cva: euler,
        netting_set_euler_allocation_error: error.abs(),
    }
}

// Gregory (2020, Ch. 16) & Green–Kenyon (2015) Initial-Margin Valuation Adjustment
// (`MVA`) under ISDA SIMM vs. CCP Clearing with Joint Survival & Custodian Haircut Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GregoryKenyonSimmMvaFundingSpec<T: Real = f64> {
    pub initial_simm_margin_im0: T,
    pub ccp_cleared_margin_ratio: T,
    pub bank_funding_spread_s_f: T,
    pub custodian_remuneration_spread_s_c: T,
    pub bank_hazard_rate_lambda_b: T,
    pub counterparty_hazard_rate_lambda_c: T,
    pub ois_discount_rate_r: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GregoryKenyonSimmMvaFundingReport<T: Real = f64> {
    pub bilateral_simm_expected_im_pv: T,
    pub bilateral_simm_mva_charge: T,
    pub ccp_cleared_mva_charge: T,
    pub mva_savings_from_central_clearing: T,
    pub static_peak_im_mva_overstatement: T,
    pub effective_annualized_mva_drag_bps: T,
}

#[inline]
pub fn evaluate_gregory_kenyon_simm_mva_funding<T: Real>(
    spec: &GregoryKenyonSimmMvaFundingSpec<T>,
) -> GregoryKenyonSimmMvaFundingReport<T> {
    let im0 = spec.initial_simm_margin_im0.max_val(T::zero());
    let ccp_ratio = spec.ccp_cleared_margin_ratio.max_val(T::zero());
    let spread = spec.bank_funding_spread_s_f - spec.custodian_remuneration_spread_s_c;
    let rate = spec.ois_discount_rate_r
        + spec.bank_hazard_rate_lambda_b.max_val(T::zero())
        + spec.counterparty_hazard_rate_lambda_c.max_val(T::zero());
    let t = spec.maturity_years_t.max_val(T::zero());

    // Average discounted profile per unit of initial margin. This also
    // defines annualized drag when IM or the horizon is zero.
    let mut profile = T::zero();
    let mut flat = T::zero();
    for (_, remaining, df) in midpoints(rate, t) {
        profile += df * (remaining.sqrt() * (1.0 + 0.15 * (1.0 - remaining)));
        flat += df;
    }
    let scale = t * 0.25 * im0;
    let eim_pv = scale * profile;
    let mva_bilat = eim_pv * spread;
    let mva_ccp = mva_bilat * ccp_ratio;
    let mva_saved = mva_bilat * (T::one() - ccp_ratio);
    let static_over = scale * (flat - profile) * spread;
    let drag_bps = profile * spread * 2_500.0;

    GregoryKenyonSimmMvaFundingReport {
        bilateral_simm_expected_im_pv: eim_pv,
        bilateral_simm_mva_charge: mva_bilat,
        ccp_cleared_mva_charge: mva_ccp,
        mva_savings_from_central_clearing: mva_saved,
        static_peak_im_mva_overstatement: static_over,
        effective_annualized_mva_drag_bps: drag_bps,
    }
}

// Gregory (2020, The xVA Challenge, 4th ed., Ch. 7 & 14) & Brigo-Morini-Pallavicini (2013)
// Incremental vs. Euler Marginal Netting-Set CVA Decomposition & Bilateral Netting Benefit Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GregoryIncrementalMarginalNettingCvaSpec<T: Real = f64> {
    pub existing_portfolio_mtm_m1: T,
    pub new_trade_mtm_m2: T,
    pub existing_portfolio_vol_sigma1: T,
    pub new_trade_vol_sigma2: T,
    pub exposure_correlation_rho12: T,
    pub counterparty_hazard_rate_lambda: T,
    pub counterparty_recovery_rate_r: T,
    pub ois_discount_rate_r: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GregoryIncrementalMarginalNettingCvaReport<T: Real = f64> {
    pub standalone_existing_portfolio_cva: T,
    pub standalone_new_trade_cva: T,
    pub netted_portfolio_total_cva: T,
    pub incremental_trade_cva: T,
    pub euler_marginal_existing_cva: T,
    pub euler_marginal_trade_cva: T,
    pub bilateral_netting_benefit_ratio: T,
}

// Gaussian net EPE and the two Euler contributions E[V_i 1_{V_1 + V_2 > 0}].
fn normal_net_epe<T: Real>(m1: T, m2: T, s1: T, s2: T, rho: T) -> (T, T, T) {
    use ql_math::scaled_math::mul_ratio;
    let mu = m1 + m2;
    let sigma = ql_math::correlated_difference_std_dev(s1, s2, -rho);
    if sigma.val() == 0. || mu.val().abs() >= 80. * sigma.val() {
        return if mu.val() > 0.0 {
            (mu, m1, m2)
        } else {
            (T::zero(), T::zero(), T::zero())
        };
    }
    let net = crate::bachelier_pos_mean(mu, sigma);
    let z = mu / sigma;
    let p = z.norm_cdf();
    let density = z.norm_pdf();
    let (a, b) = if rho.val().abs() == 1. && !rho.has_nonzero_derivative_lanes() {
        // A single fixed shock has a constant projection until the net sign flips.
        let sign = (s1.val() + rho.val() * s2.val()).signum();
        (s1 * sign, s2 * (sign * rho.val()))
    } else {
        (
            mul_ratio(s1, rho.mul_add(s2, s1), sigma),
            mul_ratio(s2, rho.mul_add(s1, s2), sigma),
        )
    };
    let e1 = m1 * p + a * density;
    let e2 = m2 * p + b * density;
    (net, e1, e2)
}

#[inline]
pub fn evaluate_gregory_incremental_marginal_netting_set_cva<T: Real>(
    spec: &GregoryIncrementalMarginalNettingCvaSpec<T>,
) -> GregoryIncrementalMarginalNettingCvaReport<T> {
    let m1 = spec.existing_portfolio_mtm_m1;
    let m2 = spec.new_trade_mtm_m2;
    let t = spec.maturity_years_t.max_val(T::zero());
    let sqrt_tau = (t * 0.5).sqrt();
    let s1 = spec.existing_portfolio_vol_sigma1.max_val(T::zero()) * sqrt_tau;
    let s2 = spec.new_trade_vol_sigma2.max_val(T::zero()) * sqrt_tau;
    let rho = spec
        .exposure_correlation_rho12
        .max_val(-T::one())
        .min_val(T::one());
    let lam = spec.counterparty_hazard_rate_lambda.max_val(T::zero());
    let rec = spec
        .counterparty_recovery_rate_r
        .max_val(T::zero())
        .min_val(T::one());

    let epe1 = crate::bachelier_pos_mean(m1, s1);
    let epe2 = crate::bachelier_pos_mean(m2, s2);
    let (epe_net, marginal1, marginal2) = normal_net_epe(m1, m2, s1, s2, rho);
    let loss = (T::one() - rec) * lam * annuity(spec.ois_discount_rate_r + lam, t);
    let cva1 = loss * epe1;
    let cva2 = loss * epe2;
    let cva_net = loss * epe_net;
    let inc_cva2 = cva_net - cva1;
    let euler1 = loss * marginal1;
    let euler2 = loss * marginal2;
    let gross = epe1 + epe2;
    let nbr = if gross.val() == 0.0 {
        T::zero()
    } else {
        T::one() - epe_net / gross
    };

    GregoryIncrementalMarginalNettingCvaReport {
        standalone_existing_portfolio_cva: cva1,
        standalone_new_trade_cva: cva2,
        netted_portfolio_total_cva: cva_net,
        incremental_trade_cva: inc_cva2,
        euler_marginal_existing_cva: euler1,
        euler_marginal_trade_cva: euler2,
        bilateral_netting_benefit_ratio: nbr,
    }
}

/// Specification for the Albanese–Caenazzo–Crépey (2017) / Green (2015) Basel III SA-CCR
/// Exposure-at-Default and Capital Valuation Adjustment (KVA) engine.
///
/// Reference: Albanese, Caenazzo & Crépey (2017, *Risk*, "Credit, Funding, Margin, and Capital
/// Valuation Adjustments"), Green (2015, *XVA*, Ch. 16), Gregory (2020, Ch. 18).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlbaneseCrepeySaCcrKvaSpec<T: Real> {
    /// Trade notional $N_{\text{notional}}$.
    pub trade_notional: T,
    /// Current mark-to-market value $V_0$.
    pub current_mtm_value_v0: T,
    /// Collateral held $C_0$, positive for receipts.
    pub collateral_balance_c0: T,
    /// Supervisory risk weight $w_{\text{CCR}}$ for counterparty default risk capital.
    pub counterparty_risk_weight_w: T,
    /// Shareholder capital hurdle rate $h_{\text{KVA}}$.
    pub capital_hurdle_rate_h: T,
    /// OIS risk-free discount rate $r$.
    pub ois_discount_rate_r: T,
    /// Joint survival hazard rate $\lambda_{\text{joint}} = \lambda_C + \lambda_B$.
    pub joint_hazard_rate_lambda: T,
    /// Portfolio maturity $T$ (in years).
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_albanese_crepey_sa_ccr_kadd_capital_xva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlbaneseCrepeySaCcrKvaAnalytics<T: Real> {
    /// Initial SA-CCR exposure, 1.4 times replacement cost plus PFE.
    pub initial_sa_ccr_exposure_at_default: T,
    /// Initial SA-CCR over-collateralization multiplier $m_0 \in [0.05, 1]$.
    pub sa_ccr_pfe_multiplier: T,
    /// Initial CCR capital target including a 2.5% conservation buffer.
    pub initial_regulatory_capital_k0: T,
    /// Lifetime discounted Capital Valuation Adjustment $KVA$.
    pub lifetime_sa_ccr_kva: T,
}

/// Evaluates Basel III SA-CCR Exposure-at-Default ($EAD = 1.4 \cdot (RC + m \cdot \text{AddOn})$)
/// for one unmargined linear IR position and integrates KVA over four equal periods.
/// The exposure proxy decays the initial mark with the square root of remaining
/// maturity, holds collateral fixed and applies an 8% minimum plus a 2.5% buffer.
#[inline]
pub fn evaluate_albanese_crepey_sa_ccr_kadd_capital_xva<T: Real>(
    spec: &AlbaneseCrepeySaCcrKvaSpec<T>,
) -> AlbaneseCrepeySaCcrKvaAnalytics<T> {
    use crate::sa_ccr_capital::{
        RegulatoryProfileV15, SaCcrAssetClassV15, exposure_components_v15,
    };
    let profile = RegulatoryProfileV15::BaselIII2023;
    let sf = profile.supervisory_factor(SaCcrAssetClassV15::InterestRate, 0);
    let t = spec.maturity_years_t.max_val(T::zero());
    let k_reg_scale = spec.counterparty_risk_weight_w * (PILLAR_ONE + 0.025);
    let exposure = |remaining: f64| {
        let tau = t * remaining;
        let addon = if tau.val() == 0.0 {
            T::zero()
        } else {
            let sd = crate::saccr::supervisory_duration(T::zero(), tau);
            let mf = tau
                .max_val(T::from_f64(10.0 / 250.0))
                .min_val(T::one())
                .sqrt();
            spec.trade_notional.abs() * sf * sd * mf
        };
        let net = spec.current_mtm_value_v0 * remaining.sqrt() - spec.collateral_balance_c0;
        let (_, mult, _, ead, _) = exposure_components_v15(profile, net, None, addon);
        (ead, mult, ead * k_reg_scale)
    };
    let (ead0, mult0, k0) = exposure(1.0);
    let rate = spec.ois_discount_rate_r + spec.joint_hazard_rate_lambda;
    let mut kva = T::zero();
    for (_, remaining, df) in midpoints(rate, t) {
        kva += t * 0.25 * df * spec.capital_hurdle_rate_h * exposure(remaining).2;
    }

    AlbaneseCrepeySaCcrKvaAnalytics {
        initial_sa_ccr_exposure_at_default: ead0,
        sa_ccr_pfe_multiplier: mult0,
        initial_regulatory_capital_k0: k0,
        lifetime_sa_ccr_kva: kva,
    }
}

/// Specification for the Brigo–Pallavicini (2014) / Gregory (2020) centrally cleared CCP
/// Initial Margin MVA, MPoR tail-breach CVA, and Default Fund mutualization engine.
///
/// Reference: Brigo & Pallavicini (2014, *IJTAF* 17(1), "Nonlinear Consistent Valuation of CCP
/// Cleared or CSA Bilateral Trades"), Crépey (2015, *Math. Finance*), Gregory (2020, Ch. 17).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrigoPallaviciniCcpXvaSpec<T: Real> {
    /// Portfolio mark-to-market volatility $\sigma_V$ (in currency units per $\sqrt{\text{year}}$).
    pub portfolio_mtm_volatility_sigma_v: T,
    /// Margin Period of Risk $\Delta_{\text{MPoR}}$ (in years, e.g., $10/252$).
    pub margin_period_of_risk_years: T,
    /// Initial Margin confidence level $\alpha_{\text{IM}} \in (0.90, 0.999)$ (e.g., $0.99$).
    pub im_confidence_alpha: T,
    /// Initial Margin funding spread $s_{\text{IM}}$.
    pub im_funding_spread_s_im: T,
    /// Clearing member default hazard rate $\lambda_{\text{CM}}$ (for residual tail breach CVA).
    pub clearing_member_hazard_lambda_cm: T,
    /// Default Fund to Initial Margin scaling ratio $\theta_{\text{DF}}$.
    pub default_fund_scaling_theta_df: T,
    /// Default Fund capital + fellow-member mutualization hazard spread $s_{\text{DF}}$.
    pub default_fund_mutualization_spread_s_df: T,
    /// OIS risk-free discount rate $r$.
    pub ois_discount_rate_r: T,
    /// Portfolio maturity $T$ (in years).
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_brigo_pallavicini_ccp_default_fund_cva_mva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrigoPallaviciniCcpXvaAnalytics<T: Real> {
    /// Lifetime Initial Margin Valuation Adjustment ($MVA_{\text{CCP}}$).
    pub initial_margin_mva: T,
    /// Residual MPoR tail-exceedance CVA above Initial Margin ($CVA_{\text{CCP}}$).
    pub residual_mpor_breach_cva: T,
    /// CCP Default Fund capital and loss-mutualization valuation adjustment ($DFVA$).
    pub default_fund_mutualization_cost: T,
    /// Total CCP clearing valuation adjustment $XVA_{\text{CCP}} = MVA + CVA_{\text{CCP}} + DFVA$.
    pub total_ccp_clearing_xva: T,
}

/// Evaluates the Brigo–Pallavicini (2014) centrally cleared CCP valuation adjustments ($MVA$,
/// residual tail-breach $CVA$, and Default Fund $DFVA$) via 4-point midpoint quadrature.
#[inline]
pub fn evaluate_brigo_pallavicini_ccp_default_fund_cva_mva<T: Real>(
    spec: &BrigoPallaviciniCcpXvaSpec<T>,
) -> BrigoPallaviciniCcpXvaAnalytics<T> {
    let t = spec.maturity_years_t.max_val(T::zero());
    let mpor = spec.margin_period_of_risk_years.max_val(T::zero());
    let alpha = spec
        .im_confidence_alpha
        .max_val(T::from_f64(0.80))
        .min_val(T::from_f64(0.9999));
    let q = ql_math::inv_norm_cdf(alpha);
    let breach = crate::bachelier_pos_mean(-q, T::one());
    let rate = spec.ois_discount_rate_r + spec.clearing_member_hazard_lambda_cm;
    let mut exposure = T::zero();
    for (_, remaining, df) in midpoints(rate, t) {
        exposure += df * remaining.sqrt();
    }
    exposure = exposure * (t * 0.25) * spec.portfolio_mtm_volatility_sigma_v * mpor.sqrt();
    let im = exposure * q;
    let mva = im * spec.im_funding_spread_s_im;
    let cva_ccp = exposure * breach * spec.clearing_member_hazard_lambda_cm * 0.60;
    let dfva =
        im * spec.default_fund_scaling_theta_df * spec.default_fund_mutualization_spread_s_df;

    BrigoPallaviciniCcpXvaAnalytics {
        initial_margin_mva: mva,
        residual_mpor_breach_cva: cva_ccp,
        default_fund_mutualization_cost: dfva,
        total_ccp_clearing_xva: mva + cva_ccp + dfva,
    }
}

/// Specification for the Green (2015, Ch. 13-15) / Albanese, Andersen & Iabichino (2015)
/// dual-constraint RWA and Basel III Leverage Ratio KVA engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GreenBaselLeverageRatioKvaSpec<T: Real> {
    /// Initial SA-CCR exposure-at-default $\text{EAD}_0 > 0$.
    pub initial_sa_ccr_ead0: T,
    /// Gross trade notional $N_{\text{gross}} > 0$ subject to SA-CCR leverage add-on.
    pub gross_trade_notional: T,
    /// Incremental leverage exposure per unit of gross notional, beyond EAD.
    pub sa_ccr_addon_factor_psi: T,
    /// Counterparty risk weight under Standardized/IRB CCR, e.g. 0.50 for 50%.
    /// An IRB capital charge K must already have been converted to RW = 12.5 K.
    pub counterparty_risk_weight_w: T,
    /// Supplied capital target including any buffers (e.g. 0.105).
    pub cet1_capital_ratio_k: T,
    /// Basel III Tier 1 Leverage Ratio requirement $\gamma_{\text{LR}}$ (e.g. 0.035).
    pub leverage_ratio_requirement_gamma: T,
    /// CVA capital multiplier $\beta_{\text{cva}} > 0$ per year of effective maturity.
    pub cva_capital_loading_beta: T,
    /// Shareholder return-on-equity hurdle rate $h_{\text{ROE}} > 0$.
    pub capital_hurdle_rate_h: T,
    /// Fraction $\phi_{\text{cap}} \in [0, 1]$ of capital funding benefit at OIS rate.
    pub capital_funding_offset_phi: T,
    /// Counterparty hazard rate $\lambda_C > 0$.
    pub counterparty_hazard_rate_lambda: T,
    /// Continuous OIS discount rate $r_{\text{ois}}$.
    pub ois_discount_rate_r: T,
    /// Trade maturity $T > 0$ (years).
    pub maturity_years_t: T,
}

/// Analytical outputs for the Green Basel III Leverage Ratio & RWA KVA engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GreenBaselLeverageRatioKvaAnalytics<T: Real> {
    /// Stand-alone Pillar 1 RWA (CCR + CVA) KVA charge.
    pub rwa_only_kva_charge: T,
    /// Stand-alone Basel III Leverage Ratio KVA charge.
    pub leverage_ratio_only_kva_charge: T,
    /// Incremental surcharge $\text{KVA}_{\text{dual}} - \text{KVA}_{\text{RWA}}$ from LR binding.
    pub leverage_ratio_binding_surcharge: T,
    /// Total dual-constraint regulatory KVA charge.
    pub total_dual_constraint_kva: T,
}

/// Evaluates the Green (2015) / Albanese-Andersen (2015) Capital Valuation Adjustment (KVA)
/// using the binding capital target at each midpoint. The leverage input
/// adds only exposure omitted from the supplied EAD.
#[inline]
pub fn evaluate_green_basel_leverage_ratio_rwa_hurdle_kva<T: Real>(
    spec: &GreenBaselLeverageRatioKvaSpec<T>,
) -> GreenBaselLeverageRatioKvaAnalytics<T> {
    let t = spec.maturity_years_t.max_val(T::zero());
    let net_hurdle =
        spec.capital_hurdle_rate_h - spec.capital_funding_offset_phi * spec.ois_discount_rate_r;
    let rwa_base = spec.cet1_capital_ratio_k * spec.counterparty_risk_weight_w;
    let lr_addon = spec.sa_ccr_addon_factor_psi * spec.gross_trade_notional;
    let rate = spec.ois_discount_rate_r
        + spec.counterparty_hazard_rate_lambda
        + spec.capital_hurdle_rate_h;
    let mut rwa_kva = T::zero();
    let mut lr_kva = T::zero();
    let mut surcharge = T::zero();
    for (_, remaining, df) in midpoints(rate, t) {
        let ead = spec.initial_sa_ccr_ead0 * remaining;
        let k_rwa = rwa_base * ead * (T::one() + spec.cva_capital_loading_beta * (t * remaining));
        let k_lr = spec.leverage_ratio_requirement_gamma * (ead + lr_addon * remaining);
        let weight = t * 0.25 * df * net_hurdle;
        rwa_kva += weight * k_rwa;
        lr_kva += weight * k_lr;
        surcharge += weight * (k_lr - k_rwa).max_val(T::zero());
    }

    GreenBaselLeverageRatioKvaAnalytics {
        rwa_only_kva_charge: rwa_kva,
        leverage_ratio_only_kva_charge: lr_kva,
        leverage_ratio_binding_surcharge: surcharge,
        total_dual_constraint_kva: rwa_kva + surcharge,
    }
}

// ============================================================================
// Gregory (2020, Ch. 15) & Andersen-Pykhtin-Sokol (2017) Dynamic ISDA SIMM MVA
// ============================================================================
/// Specification for the Gregory (2020, *The xVA Challenge*, 4th ed., Ch. 15) and
/// Andersen, Pykhtin & Sokol (2017) dynamic ISDA SIMM Initial Margin and MVA engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GregoryIsdaSimmMvaSpec<T: Real> {
    /// Initial net SIMM delta-equivalent risk weight / DV01 exposure $W_0 > 0$.
    pub trade_notional_dv01_w0: T,
    /// ISDA SIMM stress-calibrated annualized volatility $\sigma_{\text{SIMM}} > 0$.
    pub simm_calibrated_volatility_sigma_im: T,
    /// Margin Period of Risk in business days $\text{MPOR}_{\text{days}} > 0$ (e.g., 10 days).
    pub margin_period_of_risk_days_mpor: T,
    /// Initial Margin funding spread over CSA remuneration rate $s_{\text{IM}} > 0$.
    pub im_funding_spread_s_im: T,
    /// Counterparty default hazard rate $\lambda_C > 0$.
    pub counterparty_hazard_rate_lambda_c: T,
    /// Bank (own) default hazard rate $\lambda_B > 0$.
    pub bank_hazard_rate_lambda_b: T,
    /// OIS risk-free discount rate $r > 0$.
    pub ois_discount_rate_r: T,
    /// Portfolio maturity $T > 0$ (years).
    pub maturity_years_t: T,
}

/// Analytical outputs for the Gregory ISDA SIMM Margin Valuation Adjustment (MVA) engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GregoryIsdaSimmMvaAnalytics<T: Real> {
    /// Inception 99% ISDA SIMM Initial Margin requirement $\text{IM}_0$.
    pub inception_simm_initial_margin: T,
    /// Time-averaged expected forward Initial Margin $\overline{\text{IM}}$.
    pub expected_average_forward_im: T,
    /// Survival-discounted expected IM integral $\int_0^T D_{\text{surv}}(0, t)\mathbb{E}[\text{IM}(t)]\,dt$.
    pub discounted_im_exposure_integral: T,
    /// Lifetime Margin Valuation Adjustment charge $\text{MVA}$.
    pub lifetime_simm_mva_charge: T,
}

/// Evaluates the Gregory (2020, Ch. 15) / Green (2015, Ch. 13) lifetime Margin Valuation
/// Adjustment (MVA) across a 4-period amortizing ISDA SIMM profile.
#[inline]
pub fn evaluate_gregory_isda_simm_dynamic_initial_margin_mva<T: Real>(
    spec: &GregoryIsdaSimmMvaSpec<T>,
) -> GregoryIsdaSimmMvaAnalytics<T> {
    let w0 = spec.trade_notional_dv01_w0.max_val(T::zero());
    let sig_im = spec.simm_calibrated_volatility_sigma_im.max_val(T::zero());
    let mpor_years = spec.margin_period_of_risk_days_mpor.max_val(T::zero()) / 250.0;
    let t = spec.maturity_years_t.max_val(T::zero());
    let im0 = T::from_f64(2.326_347_874_040_840_8) * w0 * sig_im * mpor_years.sqrt();
    let rate = spec.ois_discount_rate_r
        + spec.counterparty_hazard_rate_lambda_c
        + spec.bank_hazard_rate_lambda_b;
    let mut sum_im = T::zero();
    let mut disc_im_int = T::zero();
    for (u, remaining, df) in midpoints(rate, t) {
        let im = im0 * remaining * (T::one() + sig_im * 2.5 * u);
        sum_im += im;
        disc_im_int += t * 0.25 * df * im;
    }
    let avg_im = sum_im * 0.25;
    let mva = spec.im_funding_spread_s_im * disc_im_int;

    GregoryIsdaSimmMvaAnalytics {
        inception_simm_initial_margin: im0,
        expected_average_forward_im: avg_im,
        discounted_im_exposure_integral: disc_im_int,
        lifetime_simm_mva_charge: mva,
    }
}

/// Input specification for the Pykhtin & Rosen (2010, *Risk*) / Gregory (2020, Ch. 13)
/// Euler homogeneous marginal CVA allocation across netting-set subportfolios.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PykhtinRosenMarginalCvaSpec<T: Real> {
    /// Expected MTM $\mu_1$ of subportfolio 1 (e.g., $12.0$).
    pub subportfolio_1_expected_mtm_mu1: T,
    /// Expected MTM $\mu_2$ of subportfolio 2 (e.g., $-4.5$).
    pub subportfolio_2_expected_mtm_mu2: T,
    /// MTM volatility $\sigma_1$ of subportfolio 1 (e.g., $28.0$).
    pub subportfolio_1_volatility_sigma1: T,
    /// MTM volatility $\sigma_2$ of subportfolio 2 (e.g., $22.0$).
    pub subportfolio_2_volatility_sigma2: T,
    /// Cross-subportfolio MTM correlation $\rho_{12} \in (-1, 1)$ (e.g., $-0.35$).
    pub mtm_correlation_rho12: T,
    /// Counterparty hazard rate $\lambda_C$ (e.g., $0.024$).
    pub counterparty_hazard_lambda_c: T,
    /// Counterparty recovery rate $R_C \in (0, 1)$ (e.g., $0.40$).
    pub counterparty_recovery_rate_rc: T,
    /// Risk-free discount rate $r$ (e.g., $0.032$).
    pub risk_free_rate_r: T,
}

/// Analytics returned by [`evaluate_pykhtin_rosen_euler_marginal_cva_netting_allocation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PykhtinRosenMarginalCvaAnalytics<T: Real> {
    /// Netting-set Expected Positive Exposure $\text{EPE}_P = \mathbb{E}[\max(V_1 + V_2, 0)]$.
    pub netting_set_epe: T,
    /// Pykhtin–Rosen Euler marginal CVA allocated to subportfolio 1.
    pub marginal_cva_subportfolio_1: T,
    /// Pykhtin–Rosen Euler marginal CVA allocated to subportfolio 2.
    pub marginal_cva_subportfolio_2: T,
    /// Total netting-set CVA $\text{CVA}_P = \text{CVA}_1^{\text{marg}} + \text{CVA}_2^{\text{marg}}$.
    pub total_netting_set_cva: T,
}

/// Evaluates the exact Pykhtin & Rosen (2010) Euler marginal EPE and CVA decomposition
/// $\text{EPE}_i^{\text{marg}} = \mathbb{E}[V_i \mathbf{1}_{\{V_P > 0\}}] = \mu_i \Phi(\mu_P/\sigma_P) + \frac{\operatorname{Cov}(V_i, V_P)}{\sigma_P}\phi(\mu_P/\sigma_P)$,
/// satisfying exact Euler additivity $\text{CVA}_1^{\text{marg}} + \text{CVA}_2^{\text{marg}} \equiv \text{CVA}_P$.
#[inline]
pub fn evaluate_pykhtin_rosen_euler_marginal_cva_netting_allocation<T: Real>(
    spec: &PykhtinRosenMarginalCvaSpec<T>,
) -> PykhtinRosenMarginalCvaAnalytics<T> {
    let (epe_p, epe_1_marg, epe_2_marg) = normal_net_epe(
        spec.subportfolio_1_expected_mtm_mu1,
        spec.subportfolio_2_expected_mtm_mu2,
        spec.subportfolio_1_volatility_sigma1,
        spec.subportfolio_2_volatility_sigma2,
        spec.mtm_correlation_rho12,
    );
    let lam = spec.counterparty_hazard_lambda_c;
    let cva_mult = (T::one() - spec.counterparty_recovery_rate_rc)
        * lam
        * annuity(spec.risk_free_rate_r + lam, T::from_f64(5.0));
    let cva_1 = cva_mult * epe_1_marg;
    let cva_2 = cva_mult * epe_2_marg;
    let cva_tot = cva_mult * epe_p;

    PykhtinRosenMarginalCvaAnalytics {
        netting_set_epe: epe_p,
        marginal_cva_subportfolio_1: cva_1,
        marginal_cva_subportfolio_2: cva_2,
        total_netting_set_cva: cva_tot,
    }
}

/// Input specification for the Albanese, Caenazzo & Crépey (2017, *Risk* /
/// *Mathematical Finance*, "Credit, Funding, Margin, and Capital Valuation
/// Adjustments for Bilateral Portfolios") Cost-of-Capital KVA & Shareholder
/// Hurdle-Rate Netting engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlbaneseCaenazzoCrepeyBilateralKvaMvaSpec<T: Real> {
    /// SA-CCR Exposure at Default $\text{EAD}_0 > 0$.
    pub regulatory_capital_ead: T,
    /// Counterparty risk weight, e.g. 1.0 for 100% of EAD.
    pub counterparty_risk_weight_rw: T,
    /// Standalone CVA regulatory capital charge $K_{\text{CVA}} > 0$.
    pub cva_capital_charge_k_cva: T,
    /// Shareholder hurdle return rate on regulatory capital $h_{\text{sh}} > 0$.
    pub shareholder_hurdle_rate_h: T,
    /// Bilateral initial margin posted $\text{IM}_0 > 0$.
    pub initial_margin_posted_im0: T,
    /// Initial margin funding spread $s_{\text{IM}} > 0$.
    pub im_funding_spread_s_im: T,
    /// Common capital and posted-margin amortization / survival decay rate.
    pub capital_decay_rate_lambda_k: T,
    /// Portfolio horizon in years $T > 0$.
    pub horizon_years_t: T,
}

/// Analytics returned by [`evaluate_albanese_caenazzo_crepey_bilateral_kva_mva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlbaneseCaenazzoCrepeyBilateralKvaMvaAnalytics<T: Real> {
    /// Total Pillar 1 required regulatory capital $K_{\text{req}}$.
    pub total_required_regulatory_capital: T,
    /// Bilateral Margin Valuation Adjustment $\text{MVA}_{\text{ACC}}$.
    pub bilateral_margin_valuation_adjustment_mva: T,
    /// Bilateral Capital Valuation Adjustment $\text{KVA}_{\text{ACC}}$.
    pub bilateral_capital_valuation_adjustment_kva: T,
    /// Combined bilateral KVA + MVA capital/margin cost $\text{KMVA}_{\text{total}}$.
    pub total_bilateral_kva_plus_mva: T,
}

/// Evaluates the Albanese, Caenazzo & Crépey (2017) bilateral cost-of-capital
/// KVA and initial-margin MVA. The 8% minimum applies to CCR risk-weighted
/// assets. The CVA charge is already capital. With zero base discount rate,
/// only KVA includes the shareholder hurdle in its discount rate (eqs. 7, 19).
#[inline]
pub fn evaluate_albanese_caenazzo_crepey_bilateral_kva_mva<T: Real>(
    spec: &AlbaneseCaenazzoCrepeyBilateralKvaMvaSpec<T>,
) -> AlbaneseCaenazzoCrepeyBilateralKvaMvaAnalytics<T> {
    let ead = spec.regulatory_capital_ead.max_val(T::zero());
    let rw = spec.counterparty_risk_weight_rw.max_val(T::zero());
    let kcva = spec.cva_capital_charge_k_cva.max_val(T::zero());
    let h = spec.shareholder_hurdle_rate_h.max_val(T::zero());
    let im = spec.initial_margin_posted_im0.max_val(T::zero());
    let decay = spec.capital_decay_rate_lambda_k.max_val(T::zero());
    let t = spec.horizon_years_t.max_val(T::zero());
    let k_req = (rw * PILLAR_ONE) * ead + kcva;
    let mva = spec.im_funding_spread_s_im * im * annuity(decay, t);
    let kva = h * k_req * annuity(h + decay, t);
    let total_kmva = kva + mva;

    AlbaneseCaenazzoCrepeyBilateralKvaMvaAnalytics {
        total_required_regulatory_capital: k_req,
        bilateral_margin_valuation_adjustment_mva: mva,
        bilateral_capital_valuation_adjustment_kva: kva,
        total_bilateral_kva_plus_mva: total_kmva,
    }
}

/// Input specification for the Duffie & Zhu (2011, *Review of Asset Pricing
/// Studies* 1(1), "Does a Central Clearing Counterparty Reduce Counterparty Risk?")
/// Multilateral CCP vs. Bilateral Cross-Asset Netting Efficiency & Expected
/// Exposure Fragmentation engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuffieZhuCentralClearingNettingEfficiencySpec<T: Real> {
    /// Number of clearing member dealers $N \ge 2$.
    pub clearing_member_count_n: T,
    /// Number of derivative asset classes $K \ge 2$.
    pub asset_class_count_k: T,
    /// Fraction of Class-1 derivatives cleared through a single-class CCP $\alpha_{\text{CCP}} \in (0, 1]$.
    pub cleared_class_share_alpha: T,
    /// Standalone per-counterparty per-class bilateral exposure volatility $\sigma_X > 0$.
    pub bilateral_exposure_volatility_sigma: T,
    /// Equicorrelation across classes, bounded below by −1/(K−1).
    pub cross_asset_correlation_rho: T,
    /// Default fund mutualization weight in the illustrative CCP adjustment.
    pub default_fund_mutualization_weight_phi: T,
}

/// Analytics returned by [`evaluate_duffie_zhu_central_clearing_netting_efficiency`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuffieZhuCentralClearingNettingEfficiencyAnalytics<T: Real> {
    /// Pure bilateral cross-asset expected positive exposure $\text{EPE}_{\text{bilat}}$.
    pub bilateral_cross_asset_epe: T,
    /// Fragmented single-class CCP + residual bilateral expected exposure $\text{EPE}_{\text{CCP}+}$.
    pub fragmented_single_ccp_plus_bilateral_epe: T,
    /// Fully unified multi-class CCP multilateral expected exposure $\text{EPE}_{\text{multi-CCP}}$.
    pub unified_multilateral_ccp_epe: T,
    /// Unified to bilateral exposure ratio, continuous at zero portfolio volatility.
    pub multilateral_netting_efficiency_ratio: T,
}

/// Evaluates the Duffie & Zhu (2011, *RAPS* 1(1)) central clearing vs. bilateral
/// netting theorem: for normal zero-mean exposures with $\mathbb{E}[\max(X, 0)] = \sigma / \sqrt{2\pi}$,
/// netting across $N-1$ independent links scales volatility by $\sqrt{N-1}$.
/// Following Eqs. 11–12, a fraction α of class one clears at the single CCP.
/// The mutualization discounts are additional proxy assumptions.
#[inline(always)]
pub fn evaluate_duffie_zhu_central_clearing_netting_efficiency<T: Real>(
    spec: &DuffieZhuCentralClearingNettingEfficiencySpec<T>,
) -> DuffieZhuCentralClearingNettingEfficiencyAnalytics<T> {
    let one = T::one();
    let n = spec.clearing_member_count_n.max_val(T::from_f64(2.0));
    let k = spec.asset_class_count_k.max_val(T::from_f64(2.0));
    let alpha = spec
        .cleared_class_share_alpha
        .max_val(T::zero())
        .min_val(one);
    let rho = spec
        .cross_asset_correlation_rho
        .min_val(one)
        .max_val(-one / (k - one));
    let phi = spec
        .default_fund_mutualization_weight_phi
        .max_val(T::zero());
    let unit =
        spec.bilateral_exposure_volatility_sigma.max_val(T::zero()) * 0.398_942_280_401_432_7;
    let links = n - one;
    let root = links.sqrt();
    let row = (one + (k - one) * rho).max_val(T::zero());
    let epe_bilat = unit * links * (k * row).sqrt();
    // Residual weights (1−α,1,…,1) under the same equicorrelation matrix.
    let rem_var = (k - alpha * 2.0) * row + alpha * alpha;
    let epe_ccp_single = unit * alpha * root * (one - phi * 0.1);
    let epe_frag = epe_ccp_single + unit * links * rem_var.sqrt();
    let eff_ratio = (one - phi * 0.15 * alpha) / root;
    let epe_multi_ccp = epe_bilat * eff_ratio;

    DuffieZhuCentralClearingNettingEfficiencyAnalytics {
        bilateral_cross_asset_epe: epe_bilat,
        fragmented_single_ccp_plus_bilateral_epe: epe_frag,
        unified_multilateral_ccp_epe: epe_multi_ccp,
        multilateral_netting_efficiency_ratio: eff_ratio,
    }
}

/// Input specification for the Ghamami & Glasserman (2017, *Management Science*
/// 63(9), "Does OTC Derivatives Reform Incentivize Central Clearing?") Bilateral
/// SIMM Initial Margin vs. CCP Default-Fund Cost Comparison & Clearing Incentive
/// engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GhamamiGlassermanClearingIncentiveMvaSpec<T: Real> {
    /// Bilateral portfolio exposure volatility $\sigma_{\text{bilat}} > 0$ across uncleared netting sets.
    pub bilateral_netting_set_volatility_sigma_b: T,
    /// Multilateral CCP cleared portfolio volatility $\sigma_{\text{CCP}} > 0$.
    pub ccp_multilateral_volatility_sigma_c: T,
    /// Bilateral Margin Period of Risk $\Delta_{\text{MPOR}}^{\text{bilat}}$ in days (e.g. 10 days).
    pub bilateral_mpor_days_m_b: T,
    /// CCP Margin Period of Risk $\Delta_{\text{MPOR}}^{\text{CCP}}$ in days (e.g. 5 days).
    pub ccp_mpor_days_m_c: T,
    /// Initial margin funding spread $s_{\text{IM}} > 0$.
    pub im_funding_spread_s_im: T,
    /// CCP default fund contribution ratio $\delta_{\text{DF}} > 0$ and capital cost rate $s_{\text{DF}} > 0$ combined product.
    pub ccp_default_fund_cost_rate_c_df: T,
    /// Uncleared bilateral CVA / regulatory capital surcharge rate $c_{\text{bilat,KVA}} > 0$.
    pub bilateral_capital_surcharge_c_kva: T,
}

/// Analytics returned by [`evaluate_ghamami_glasserman_clearing_incentive_mva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GhamamiGlassermanClearingIncentiveMvaAnalytics<T: Real> {
    /// Total all-in bilateral uncleared IM MVA + capital cost $C_{\text{bilat}}$.
    pub total_bilateral_uncleared_cost: T,
    /// Total all-in CCP cleared IM MVA + default fund cost $C_{\text{CCP}}$.
    pub total_ccp_cleared_cost: T,
    /// Net central clearing cost saving $S_{\text{clear}} = C_{\text{bilat}} - C_{\text{CCP}}$.
    pub central_clearing_cost_saving: T,
    /// Ghamami-Glasserman clearing incentive ratio $C_{\text{CCP}} / C_{\text{bilat}}$.
    pub clearing_cost_ratio: T,
}

/// Evaluates the Ghamami & Glasserman (2017, *Management Science* 63(9)) total
/// collateral and capital cost comparison between bilateral uncleared OTC
/// trading (10-day MPOR SIMM + bilateral CVA/KVA capital) and CCP central
/// clearing (5-day MPOR IM + CCP default fund contribution), quantifying when
/// post-crisis margin rules incentivize central clearing.
#[inline]
pub fn evaluate_ghamami_glasserman_clearing_incentive_mva<T: Real>(
    spec: &GhamamiGlassermanClearingIncentiveMvaSpec<T>,
) -> GhamamiGlassermanClearingIncentiveMvaAnalytics<T> {
    let initial_margin = |sigma: T, days: T| {
        sigma.max_val(T::zero())
            * 2.326_347_874_040_840_8
            * (days.max_val(T::zero()) / 252.0).sqrt()
    };
    let im_bilat = initial_margin(
        spec.bilateral_netting_set_volatility_sigma_b,
        spec.bilateral_mpor_days_m_b,
    );
    let im_ccp = initial_margin(
        spec.ccp_multilateral_volatility_sigma_c,
        spec.ccp_mpor_days_m_c,
    );
    let funding = spec.im_funding_spread_s_im.max_val(T::zero());
    let cost_bilat =
        (funding + spec.bilateral_capital_surcharge_c_kva.max_val(T::zero())) * im_bilat;
    let cost_ccp = (funding + spec.ccp_default_fund_cost_rate_c_df.max_val(T::zero())) * im_ccp;
    let saving = cost_bilat - cost_ccp;
    let ratio = exposure_multiplier(cost_bilat, cost_ccp);

    GhamamiGlassermanClearingIncentiveMvaAnalytics {
        total_bilateral_uncleared_cost: cost_bilat,
        total_ccp_cleared_cost: cost_ccp,
        central_clearing_cost_saving: saving,
        clearing_cost_ratio: ratio,
    }
}

/// Exponential-loss proxy inspired by Capponi & Cheng (2018, *Operations
/// Research* 66(6), "Clearinghouse Margin Requirements").
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CapponiChengClearinghouseMarginSpec<T: Real> {
    /// Clearing member portfolio exposure scale $\sigma_{\text{pos}} > 0$.
    pub member_position_volatility_sigma: T,
    /// Exponential tail loss decay rate $\alpha_{\text{tail}} > 0$ of defaulted member exposure.
    pub tail_loss_decay_alpha: T,
    /// Clearing member default probability $\pi_{\text{def}} \in (0, 1)$.
    pub member_default_probability_pi: T,
    /// Collateral funding cost spread $\lambda_{\text{coll}} > 0$ per unit of posted initial margin.
    pub collateral_funding_cost_lambda_c: T,
    /// Default waterfall fire-sale / systemic deadweight penalty $\gamma_{\text{def}} > \lambda_{\text{coll}}$.
    pub default_waterfall_penalty_gamma_d: T,
    /// CCP skin-in-the-game capital commitment share $s_{\text{SITG}} \in (0, 1)$.
    pub ccp_skin_in_the_game_share_s: T,
}

/// Analytics returned by [`evaluate_capponi_cheng_clearinghouse_margin_skin_in_game`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CapponiChengClearinghouseMarginAnalytics<T: Real> {
    /// Capponi-Cheng optimal initial margin requirement $IM^*$ balancing funding cost and tail default loss.
    pub optimal_initial_margin_requirement: T,
    /// Expected uncollateralized default fund loss $\mathbb{E}[(L - IM^*)^+]$ absorbed by SITG and surviving members.
    pub expected_default_waterfall_shortfall: T,
    /// CCP skin-in-the-game capital at risk $SITG_{\text{risk}} = s_{\text{SITG}} \cdot \mathbb{E}[(L - IM^*)^+]$.
    pub ccp_skin_in_the_game_exposure: T,
    /// Total clearinghouse social cost (collateral funding cost + expected default deadweight cost).
    pub total_clearing_social_cost: T,
}

/// Minimize funding plus expected waterfall losses over nonnegative margin.
/// The proxy weights the loss penalty by 1 + 0.5 times the CCP share.
/// The interior solution is
/// $$IM^* = \frac{\sigma_{\text{pos}}}{\alpha_{\text{tail}}} \ln\!\left(\frac{\pi_{\text{def}}\,\gamma_{\text{def}}(1 + 0.5\,s_{\text{SITG}})}{\lambda_{\text{coll}}}\right),$$
/// where higher default deadweight cost $\gamma_{\text{def}}$, higher default
/// probability $\pi_{\text{def}}$, and higher CCP skin-in-the-game $s_{\text{SITG}}$
/// raise the optimal initial margin $IM^*$ and compress tail default waterfall losses.
#[inline]
pub fn evaluate_capponi_cheng_clearinghouse_margin_skin_in_game<T: Real>(
    spec: &CapponiChengClearinghouseMarginSpec<T>,
) -> CapponiChengClearinghouseMarginAnalytics<T> {
    let sig = spec.member_position_volatility_sigma.max_val(T::zero());
    let pi_d = spec
        .member_default_probability_pi
        .max_val(T::zero())
        .min_val(T::one());
    let gam_d = spec.default_waterfall_penalty_gamma_d.max_val(T::zero());
    let s_sitg = spec
        .ccp_skin_in_the_game_share_s
        .max_val(T::zero())
        .min_val(T::one());
    // Retain the legacy fallback only for nonpositive scale parameters.
    let alpha = if spec.tail_loss_decay_alpha.val() <= 0.0 {
        T::from_f64(0.1)
    } else {
        spec.tail_loss_decay_alpha
    };
    let lam_c = if spec.collateral_funding_cost_lambda_c.val() <= 0.0 {
        T::from_f64(1e-4)
    } else {
        spec.collateral_funding_cost_lambda_c
    };

    let penalty = gam_d * (T::one() + s_sitg * 0.5);
    let ratio = (pi_d * penalty / lam_c).max_val(T::one());
    let scale = sig / alpha;
    let im_star = scale * ratio.ln();
    let tail_shortfall = pi_d * scale / ratio;
    let sitg_exp = s_sitg * tail_shortfall;
    let total_cost = lam_c * im_star + penalty * tail_shortfall;

    CapponiChengClearinghouseMarginAnalytics {
        optimal_initial_margin_requirement: im_star,
        expected_default_waterfall_shortfall: tail_shortfall,
        ccp_skin_in_the_game_exposure: sitg_exp,
        total_clearing_social_cost: total_cost,
    }
}

/// Input specification for the Crépey, Sabbagh & Song (2020, *SIAM Journal on
/// Financial Mathematics* 11(1), 65–95, "When Capital is a Funding Source: The
/// XVA Anticipated BSDEs") Capital-as-Funding-Source KVA–FVA Overlap Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrepeySabbaghSongCapitalFundingXvaSpec<T: Real> {
    /// Expected uncollateralized variation margin funding requirement $M > 0$.
    pub uncollateralized_funding_need_m: T,
    /// Regulatory / economic capital at risk $\text{EC} > 0$.
    pub economic_capital_at_risk_ec: T,
    /// Fraction of economic capital fungible for variation margin funding $\phi_{\text{fung}} \in (0, 1]$.
    pub capital_fungibility_fraction_phi: T,
    /// Unsecured treasury funding spread over risk-free rate $\lambda_{\text{fund}} > 0$.
    pub unsecured_funding_spread_lambda_f: T,
    /// Shareholder hurdle rate over risk-free rate $h_{\text{hurdle}} > 0$.
    pub shareholder_hurdle_rate_h: T,
    /// Portfolio effective maturity in years $T > 0$.
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_crepey_sabbagh_song_capital_funding_kva_fva_overlap`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrepeySabbaghSongCapitalFundingXvaAnalytics<T: Real> {
    /// Naive unadjusted Funding Valuation Adjustment $\text{FVA}_{\text{naive}}$ (ignoring capital fungibility).
    pub naive_unadjusted_fva: T,
    /// Funding deduction from using regulatory capital as a funding source.
    pub capital_fungibility_fva_deduction: T,
    /// Capital-adjusted Funding Valuation Adjustment $\text{FVA}_{\text{CSS}}$.
    pub capital_adjusted_fva: T,
    /// Anticipated-BSDE Capital Valuation Adjustment $\text{KVA}_{\text{CSS}}$.
    pub anticipated_bsde_kva: T,
    /// Total non-overlapping Crépey–Sabbagh–Song funding and capital adjustment $\text{FVA}_{\text{CSS}} + \text{KVA}_{\text{CSS}}$.
    pub total_crepey_sabbagh_song_fva_kva: T,
}

/// Evaluates the Crépey, Sabbagh & Song (2020, *SIFIN* 11(1)) anticipated-BSDE
/// XVA framework where regulatory capital $\phi_{\text{fung}}\text{EC}_t$
/// reduces unsecured treasury borrowing needs $(M_t - \phi_{\text{fung}}\text{EC}_t)^+$.
#[inline]
pub fn evaluate_crepey_sabbagh_song_capital_funding_kva_fva_overlap<T: Real>(
    spec: &CrepeySabbaghSongCapitalFundingXvaSpec<T>,
) -> CrepeySabbaghSongCapitalFundingXvaAnalytics<T> {
    let r = T::from_f64(0.035);
    let need = spec.uncollateralized_funding_need_m.max_val(T::zero());
    let ec = spec.economic_capital_at_risk_ec.max_val(T::zero());
    let phi = spec
        .capital_fungibility_fraction_phi
        .max_val(T::zero())
        .min_val(T::one());
    let funding = spec.unsecured_funding_spread_lambda_f.max_val(T::zero());
    let hurdle = spec.shareholder_hurdle_rate_h.max_val(T::zero());
    let t = spec.maturity_years_t.max_val(T::zero());
    let unit = funding * annuity(r + funding, t);
    let offset = (phi * ec).min_val(need);
    let fva_naive = unit * need;
    let fva_css = unit * (need - offset);
    let fva_deduction = unit * offset;
    let kva_css = hurdle * ec * annuity(r + hurdle, t);
    let tot_css = fva_css + kva_css;

    CrepeySabbaghSongCapitalFundingXvaAnalytics {
        naive_unadjusted_fva: fva_naive,
        capital_fungibility_fva_deduction: fva_deduction,
        capital_adjusted_fva: fva_css,
        anticipated_bsde_kva: kva_css,
        total_crepey_sabbagh_song_fva_kva: tot_css,
    }
}

/// Specification for the Duffie, Scheicher & Vuillemey (2015, *Journal of
/// Financial Economics* 116(2), 237–256) OTC derivatives network collateral
/// demand model comparing bilateral CSA initial/variation margin against
/// central clearing (CCP) multilateral netting and cross-asset fragmentation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuffieScheicherVuillemeyCollateralDemandSpec<T: Real> {
    /// Gross bilateral exposure volatility across dealer pairs $V_{\text{gross}}$ (e.g., `145.0`).
    pub gross_bilateral_exposure_vol: T,
    /// Number of clearing dealers $N_D$ in the core network (e.g., `14.0`).
    pub dealer_network_count: T,
    /// Fraction of standardizable derivatives cleared at CCP $\alpha_{\text{CCP}} \in (0, 1)$ (e.g., `0.68`).
    pub central_clearing_share: T,
    /// Cross-asset bilateral netting correlation $\rho_{\text{cross}}$ lost upon single-asset clearing (e.g., `0.35`).
    pub cross_asset_netting_correlation: T,
    /// Collateral funding spread $s_{\text{MVA}}$ in basis points (e.g., `42.0`).
    pub collateral_funding_spread_bps: T,
}

/// Analytics returned by [`evaluate_duffie_scheicher_vuillemey_ccp_collateral_demand`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuffieScheicherVuillemeyCollateralDemandAnalytics<T: Real> {
    /// Uncleared bilateral initial margin demand across dealers.
    pub bilateral_initial_margin_demand: T,
    /// Centrally cleared multilateral initial margin demand.
    pub ccp_initial_margin_demand: T,
    /// Net system-wide initial margin change (% of baseline bilateral demand).
    pub net_collateral_saving_ratio: T,
    /// Margin Valuation Adjustment in basis points of gross exposure.
    pub clearing_adjusted_mva_bps: T,
}

/// Evaluates the Duffie, Scheicher & Vuillemey (2015) central clearing and
/// system-wide collateral / MVA demand model.
#[inline]
pub fn evaluate_duffie_scheicher_vuillemey_ccp_collateral_demand<T: Real>(
    spec: &DuffieScheicherVuillemeyCollateralDemandSpec<T>,
) -> DuffieScheicherVuillemeyCollateralDemandAnalytics<T> {
    let one = T::one();
    let gross = spec.gross_bilateral_exposure_vol.max_val(T::zero());
    let links = (spec.dealer_network_count.max_val(T::from_f64(2.0)) - one).sqrt();
    let cleared = spec.central_clearing_share.max_val(T::zero()).min_val(one);
    let bilateral = one - cleared;
    let rho = spec
        .cross_asset_netting_correlation
        .max_val(-one)
        .min_val(one);
    let spread = spec.collateral_funding_spread_bps.max_val(T::zero());

    // Compute ratios per unit of gross exposure before scaling cash amounts.
    let base = links * (one - rho * 0.45).sqrt();
    let bilateral_ratio = bilateral * links * (one - rho * 0.45 * bilateral).sqrt();
    let ccp_ratio = cleared * (one + rho * 0.32 * cleared * bilateral) * 1.35;
    let bilat_im = gross * bilateral_ratio;
    let ccp_im = gross * ccp_ratio;
    let total = bilateral_ratio + ccp_ratio;
    let saving_ratio = (base - total) / base;
    let mva_bps = total * spread * 0.42;

    DuffieScheicherVuillemeyCollateralDemandAnalytics {
        bilateral_initial_margin_demand: bilat_im,
        ccp_initial_margin_demand: ccp_im,
        net_collateral_saving_ratio: saving_ratio,
        clearing_adjusted_mva_bps: mva_bps,
    }
}

/// Configuration for Biais, Heider & Hoerova (2016) moral-hazard incentive-compatible margin XVA.
///
/// Reference: Biais, B., Heider, F., & Hoerova, M. (2016), "Risk-Sharing or Risk-Taking? Counterparty
/// Risk, Incentives and Margins", *Journal of Finance* 71(4), 1669–1708.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BiaisHeiderHoerovaMarginIncentiveXvaConfig<T: Real> {
    /// Private benefit `B_shirk > 0` of counterparty risk-management shirking / asset substitution.
    pub moral_hazard_private_benefit: T,
    /// Reduction in survival probability `\Delta p = p_{\text{good}} - p_{\text{shirk}} > 0` from diligent risk management.
    pub risk_prevention_probability_gain: T,
    /// Derivative downside default exposure `L_{\text{default}}` on bad-state states.
    pub default_state_derivative_exposure: T,
    /// Opportunity cost rate `c_margin > 0` of immobilizing liquid initial/variation margin in a segregated account.
    pub segregated_margin_opportunity_cost: T,
    /// Counterparty initial balance-sheet pledgeable asset capacity `A_0`.
    pub counterparty_pledgeable_assets: T,
}

/// Margin regime point for [`BiaisHeiderHoerovaMarginIncentiveXvaReport`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BiaisHeiderHoerovaMarginRegimePoint<T: Real> {
    /// Bad-news signal severity multiplier `s_k`.
    pub signal_severity: T,
    /// Incentive-compatible variation margin call `VM^*(s_k)`.
    pub incentive_compatible_margin_call: T,
    /// Associated MVA shadow funding cost.
    pub regime_mva_cost: T,
}

/// Output report for [`evaluate_biais_heider_hoerova_margin_incentive_xva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BiaisHeiderHoerovaMarginIncentiveXvaReport<T: Real> {
    /// Minimum incentive-compatible margin threshold `M_{\text{IC}}^* = B_{\text{shirk}} / \Delta p` to prevent risk-taking.
    pub incentive_compatible_margin_threshold: T,
    /// Optimal MVA funding cost of posting `M_{\text{IC}}^*` at opportunity cost `c_margin`.
    pub incentive_compatible_mva_cost: T,
    /// Unmargined moral-hazard CVA loss when margin falls below `M_{\text{IC}}^*`.
    pub unmargined_moral_hazard_cva_loss: T,
    /// Net social surplus gain from margin-enforced risk prevention (`\Delta p * L_{\text{default}} - \text{MVA}`).
    pub margin_risk_prevention_net_surplus: T,
    /// 4-signal severity profile of variation margin calls and MVA.
    pub regime_profile: [BiaisHeiderHoerovaMarginRegimePoint<T>; 4],
}

/// Evaluates Biais, Heider & Hoerova (2016) moral-hazard incentive-compatible margin and XVA.
#[inline]
pub fn evaluate_biais_heider_hoerova_margin_incentive_xva<T: Real>(
    cfg: &BiaisHeiderHoerovaMarginIncentiveXvaConfig<T>,
) -> BiaisHeiderHoerovaMarginIncentiveXvaReport<T> {
    let b_shirk = cfg.moral_hazard_private_benefit;
    let dp = cfg.risk_prevention_probability_gain;
    let l_def = cfg.default_state_derivative_exposure;
    let c_m = cfg.segregated_margin_opportunity_cost;
    let a0 = cfg.counterparty_pledgeable_assets;

    // Incentive compatibility constraint: counterparty exerts risk-prevention effort iff
    // margin at stake upon default satisfies M >= B_shirk / dp (adjusted smoothly by pledgeable slack).
    let dp_l_def = dp * l_def;
    let pledge_adj = T::from_f64(1.0) + T::from_f64(0.15) * (l_def / a0);
    let incentive_compatible_margin_threshold = (b_shirk / dp) * pledge_adj;
    let incentive_compatible_mva_cost = c_m * incentive_compatible_margin_threshold;
    let unmargined_moral_hazard_cva_loss = dp_l_def + T::from_f64(0.2) * b_shirk;
    let margin_risk_prevention_net_surplus = dp_l_def - incentive_compatible_mva_cost;

    let severities = [0.5, 1.0, 1.5, 2.0];
    let regime_profile = core::array::from_fn(|i| {
        let s = T::from_f64(severities[i]);
        let incentive_compatible_margin_call = incentive_compatible_margin_threshold * s;
        let regime_mva_cost = c_m * incentive_compatible_margin_call;
        BiaisHeiderHoerovaMarginRegimePoint {
            signal_severity: s,
            incentive_compatible_margin_call,
            regime_mva_cost,
        }
    });

    BiaisHeiderHoerovaMarginIncentiveXvaReport {
        incentive_compatible_margin_threshold,
        incentive_compatible_mva_cost,
        unmargined_moral_hazard_cva_loss,
        margin_risk_prevention_net_surplus,
        regime_profile,
    }
}

/// Configuration for the Armenti & Crépey (2017, *SIAM Journal on Financial Mathematics*
/// 8(1), 274-313) central clearing valuation adjustment (CCVA), initial margin MVA &
/// default fund KVA allocation model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArmentiCrepeyCcpDefaultFundSpec<S> {
    /// Clearing member posted initial margin $IM_i > 0$ (in $M, e.g. 42.0).
    pub member_initial_margin: S,
    /// Member tail expected shortfall exposure beyond initial margin $ES_i^{\text{tail}}$ (in $M, e.g. 18.5).
    pub tail_expected_shortfall_beyond_im: S,
    /// Initial margin funding spread $s_{\text{IM}}$ (in bps/yr, e.g. 68.0).
    pub initial_margin_funding_spread_bps: S,
    /// Hurdle cost of capital on CCP default fund contribution $\gamma_{\text{KVA}}$ (e.g. 0.105).
    pub default_fund_capital_hurdle_rate: S,
    /// Surviving member mutualized loss-sharing weight $w_i^{\text{DF}} \in (0, 1)$ (e.g. 0.14).
    pub mutualized_default_fund_share: S,
}

/// Output report for [`evaluate_armenti_crepey_ccp_default_fund_mva_kva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArmentiCrepeyCcpDefaultFundReport<S> {
    /// Initial margin valuation adjustment $\text{MVA}_i$ (in $M).
    pub initial_margin_mva: S,
    /// Required CCP default fund contribution $DF_i$ under Cover-2 stress (in $M).
    pub required_default_fund_contribution: S,
    /// Default fund capital valuation adjustment $\text{KVA}_i^{\text{DF}}$ + mutualized CCVA (in $M).
    pub default_fund_kva_and_ccva: S,
    /// Total central clearing valuation adjustment $\text{Total XVA}_{\text{CCP}}$ (in $M).
    pub total_ccp_clearing_xva: S,
}

/// Evaluates the Armenti & Crépey (2017) CCP initial margin MVA and default fund KVA/CCVA model.
#[inline]
pub fn evaluate_armenti_crepey_ccp_default_fund_mva_kva<S: Real>(
    cfg: &ArmentiCrepeyCcpDefaultFundSpec<S>,
) -> ArmentiCrepeyCcpDefaultFundReport<S> {
    let im = cfg.member_initial_margin.max_val(S::zero());
    let es_tail = cfg.tail_expected_shortfall_beyond_im.max_val(S::zero());
    let s_im_bps = cfg.initial_margin_funding_spread_bps.max_val(S::zero());
    let gam_k = cfg.default_fund_capital_hurdle_rate.max_val(S::zero());
    let w_df = cfg
        .mutualized_default_fund_share
        .max_val(S::zero())
        .min_val(S::one());
    let mva = im * (s_im_bps * S::from_f64(1e-4)) * S::from_f64(3.6);
    let df_req = S::from_f64(0.55) * es_tail * (S::one() + S::from_f64(1.8) * w_df);
    let kva_ccva = df_req * gam_k * S::from_f64(3.6) + S::from_f64(0.12) * w_df * es_tail;
    let total_xva = mva + kva_ccva;

    ArmentiCrepeyCcpDefaultFundReport {
        initial_margin_mva: mva,
        required_default_fund_contribution: df_req,
        default_fund_kva_and_ccva: kva_ccva,
        total_ccp_clearing_xva: total_xva,
    }
}

// ---------------------------------------------------------------------------
// Kenyon & Green (2015) — Initial Margin Valuation Adjustment (MVA) by Replication
// ---------------------------------------------------------------------------

/// Specification for the Kenyon & Green (2015, *Risk* 28(4), 60–65) PDE/semi-replication
/// model for Initial Margin Valuation Adjustment (`MVA`) under ISDA SIMM / CCP margin.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KenyonGreenSimmMvaSpec<S> {
    /// Expected forward initial margin profile `EIM` (bps of notional, e.g. 280.0).
    pub expected_initial_margin_bps: S,
    /// Hedger unsecured funding spread over OIS `s_fund` (bps, e.g. 95.0).
    pub hedger_funding_spread_bps: S,
    /// Initial margin custodian remuneration basis under OIS `s_im_remun` (bps, e.g. 15.0).
    pub im_custodian_haircut_bps: S,
    /// Combined dealer + counterparty survival probability over horizon `S_joint` in (0.3, 0.99) (e.g. 0.84).
    pub joint_survival_probability: S,
    /// Effective trade amortization duration `T_eff` (years, e.g. 4.2).
    pub effective_duration_years: S,
}

/// Output metrics for [`evaluate_kenyon_green_simm_mva_replication`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KenyonGreenSimmMvaMetrics<S> {
    /// Net initial margin carrying cost rate (`(1 - R_B) lambda_B + s_im_remun`, bps/yr).
    pub net_im_carrying_spread_bps: S,
    /// Replicated Initial Margin Valuation Adjustment `MVA` (bps of notional).
    pub replicated_simm_mva_bps: S,
    /// CVA mitigation benefit from posted counterparty initial margin (bps of notional).
    pub im_cva_mitigation_benefit_bps: S,
    /// Net balance-sheet margin drag (`MVA - CVA_mitigation`, bps of notional).
    pub net_margin_drag_bps: S,
}

/// Evaluates the Kenyon & Green (2015) SIMM Initial Margin Valuation Adjustment model.
#[inline]
pub fn evaluate_kenyon_green_simm_mva_replication<S: Real>(
    spec: &KenyonGreenSimmMvaSpec<S>,
) -> KenyonGreenSimmMvaMetrics<S> {
    let eim = spec.expected_initial_margin_bps.max_val(S::zero());
    let s_fund = spec.hedger_funding_spread_bps.max_val(S::zero());
    let s_cust = spec.im_custodian_haircut_bps;
    let s_joint = spec
        .joint_survival_probability
        .max_val(S::zero())
        .min_val(S::one());
    let t_eff = spec.effective_duration_years.max_val(S::zero());
    let net_im_carrying_spread_bps = s_fund + s_cust;
    let replicated_simm_mva_bps =
        eim * (net_im_carrying_spread_bps / S::from_f64(10_000.0)) * s_joint * t_eff;

    let cum_def_prob = S::one() - s_joint;
    let im_cva_mitigation_benefit_bps = S::from_f64(0.48) * cum_def_prob * eim;
    let net_margin_drag_bps = replicated_simm_mva_bps - im_cva_mitigation_benefit_bps;

    KenyonGreenSimmMvaMetrics {
        net_im_carrying_spread_bps,
        replicated_simm_mva_bps,
        im_cva_mitigation_benefit_bps,
        net_margin_drag_bps,
    }
}

/// Units of a declared shock, not a regulatory SIMM parameter set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarginShockUnit {
    SpotCurrency,
    DecimalRate,
    DecimalVolatility,
}

/// Unit tag attached to a named volatility quote.  Normal and lognormal
/// decimal volatilities are deliberately distinct registry keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VolQuoteUnit {
    DecimalNormal,
    DecimalLognormal,
}

#[derive(Clone, Debug, PartialEq)]
pub struct VegaFactorDescriptor {
    pub quote_id: String,
    pub unit: VolQuoteUnit,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CurvatureFactorDescriptor {
    pub factor_ids: [String; 2],
    pub units: [MarginShockUnit; 2],
}

#[derive(Clone, Debug, PartialEq)]
pub struct CheckedVegaCurvatureFactorRegistry {
    pub vega: Vec<VegaFactorDescriptor>,
    pub curvature: Vec<CurvatureFactorDescriptor>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum VegaCurvatureRegistryError {
    InvalidDescriptor,
    UnknownFactor,
    MismatchedUnit,
    DuplicateFactor,
    MissingFactor,
}

impl std::fmt::Display for VegaCurvatureRegistryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::InvalidDescriptor => "invalid vega/curvature factor descriptor",
            Self::UnknownFactor => "unknown named quote factor",
            Self::MismatchedUnit => "named quote unit differs from its registry",
            Self::DuplicateFactor => "duplicate or unordered symmetric factor pair",
            Self::MissingFactor => "incomplete named quote factor registry",
        })
    }
}

impl std::error::Error for VegaCurvatureRegistryError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarginDerivativeScope {
    /// Primitive inputs are fixed quote-space values; evaluate the checked
    /// margin convention without redefining the quote itself.
    FixedPrimitiveInputs,
    /// Inputs already carry derivatives of primitive scalar margin ingredients.
    PrimitiveScalarChannels,
    /// A new quote-delta/quote-Hessian definition cannot supply margin risk from T/U alone.
    QuoteRedefinedMargin,
}

#[derive(Clone, Debug, PartialEq)]
pub struct VolatilityQuoteSensitivity<T> {
    pub quote_id: String,
    /// Cash per unit decimal volatility, measured rather than inferred from absent factors.
    pub sensitivity: T,
    pub shock: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CurvatureMarginProxy<T> {
    pub factor_ids: [String; 2],
    pub units: [MarginShockUnit; 2],
    pub shocks: [f64; 2],
    pub hessian: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct NamedVolatilityQuoteSensitivity<T> {
    pub quote_id: String,
    pub unit: VolQuoteUnit,
    pub sensitivity: T,
    pub shock: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct NamedCurvatureMarginProxy<T> {
    pub factor_ids: [String; 2],
    pub units: [MarginShockUnit; 2],
    pub shocks: [f64; 2],
    pub hessian: T,
}

/// Additive component evaluator using the public checked SIMM norm machinery.
/// Curvature is the norm of supplied `0.5 * H_ab * shock_a * shock_b` terms,
/// not regulatory stressed-repricing curvature. Component margins are added.
#[derive(Clone, Debug, PartialEq)]
pub struct CheckedVegaCurvatureImModel {
    pub delta: crate::CheckedCrossClassImModel,
    pub vega: Option<crate::CheckedCrossClassImModel>,
    pub curvature: Option<crate::CheckedCrossClassImModel>,
}

/// Registry-bound adapter.  The original three-field model remains constructible
/// for legacy callers; new named-quote callers use this typed binding so IDs,
/// units, unordered pairs and completeness are checked before evaluation.
#[derive(Clone, Debug, PartialEq)]
pub struct CheckedVegaCurvatureImModelBinding {
    model: CheckedVegaCurvatureImModel,
    registry: CheckedVegaCurvatureFactorRegistry,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CheckedVegaCurvatureImResult<T: Real> {
    pub delta: crate::CrossClassImResult<T>,
    pub vega: Option<crate::CrossClassImResult<T>>,
    pub curvature_margin_proxy: Option<crate::CrossClassImResult<T>>,
    pub total: T,
    pub scope: MarginDerivativeScope,
}

fn pair_key(ids: &[String; 2]) -> [&str; 2] {
    let mut key = [ids[0].as_str(), ids[1].as_str()];
    key.sort_unstable();
    key
}

// Registry keys are unique. Once the length and membership match, a
// vacant slot means some other input key was supplied more than once.
fn ordered_inputs<'a, X, K: Ord>(
    keys: impl ExactSizeIterator<Item = K>,
    inputs: Option<&'a [X]>,
    input_key: impl Fn(&'a X) -> K,
) -> Result<Vec<&'a X>, VegaCurvatureRegistryError> {
    use VegaCurvatureRegistryError::*;
    if keys.len() == 0 {
        return if inputs.is_some() {
            Err(UnknownFactor)
        } else {
            Ok(Vec::new())
        };
    }
    let inputs = inputs.ok_or(MissingFactor)?;
    if keys.len() != inputs.len() {
        return Err(MissingFactor);
    }
    let slots: BTreeMap<_, _> = keys.zip(0..).collect();
    let mut ordered = vec![None; inputs.len()];
    for x in inputs {
        let i = slots.get(&input_key(x)).ok_or(UnknownFactor)?;
        ordered[*i] = Some(x);
    }
    ordered
        .into_iter()
        .collect::<Option<_>>()
        .ok_or(DuplicateFactor)
}

impl CheckedVegaCurvatureImModel {
    fn factor_ids(model: Option<&crate::CheckedCrossClassImModel>) -> impl Iterator<Item = &str> {
        model
            .into_iter()
            .flat_map(|m| m.classes())
            .flat_map(|c| c.factors())
            .map(|f| f.id.as_str())
    }

    /// Bind named quote descriptors without changing the legacy struct shape.
    pub fn bind_registry(
        self,
        registry: CheckedVegaCurvatureFactorRegistry,
    ) -> Result<CheckedVegaCurvatureImModelBinding, VegaCurvatureRegistryError> {
        let mut quotes = BTreeSet::new();
        if registry.vega.len() != Self::factor_ids(self.vega.as_ref()).count()
            || registry
                .vega
                .iter()
                .any(|d| d.quote_id.trim().is_empty() || !quotes.insert(&d.quote_id))
        {
            return Err(VegaCurvatureRegistryError::MissingFactor);
        }
        if self.curvature.is_none() && !registry.curvature.is_empty() {
            return Err(VegaCurvatureRegistryError::UnknownFactor);
        }
        if registry.curvature.len() != Self::factor_ids(self.curvature.as_ref()).count()
            || self.curvature.is_some() && registry.curvature.is_empty()
        {
            return Err(VegaCurvatureRegistryError::MissingFactor);
        }
        let mut pairs = BTreeSet::new();
        for d in &registry.curvature {
            if d.factor_ids.iter().any(|x| x.trim().is_empty()) {
                return Err(VegaCurvatureRegistryError::InvalidDescriptor);
            }
            if !pairs.insert(pair_key(&d.factor_ids)) {
                return Err(VegaCurvatureRegistryError::DuplicateFactor);
            }
        }
        Ok(CheckedVegaCurvatureImModelBinding {
            model: self,
            registry,
        })
    }

    /// Strict registry binding: vega IDs equal model slots; curvature slot IDs explicitly
    /// identify the model factor associated with each registry pair in the same order.
    pub fn bind_registry_v16(
        self,
        registry: CheckedVegaCurvatureFactorRegistry,
        curvature_slot_ids: &[String],
    ) -> Result<CheckedVegaCurvatureImModelBinding, VegaCurvatureRegistryError> {
        let mut seen = BTreeSet::new();
        if Self::factor_ids(self.vega.as_ref())
            .ne(registry.vega.iter().map(|d| d.quote_id.as_str()))
            || Self::factor_ids(self.curvature.as_ref())
                .ne(curvature_slot_ids.iter().map(String::as_str))
            || curvature_slot_ids.iter().any(|id| !seen.insert(id))
        {
            return Err(VegaCurvatureRegistryError::UnknownFactor);
        }
        self.bind_registry(registry)
    }

    pub fn try_new_with_registry(
        self,
        registry: CheckedVegaCurvatureFactorRegistry,
    ) -> Result<CheckedVegaCurvatureImModelBinding, VegaCurvatureRegistryError> {
        self.bind_registry(registry)
    }

    pub fn with_registry(
        self,
        registry: CheckedVegaCurvatureFactorRegistry,
    ) -> Result<CheckedVegaCurvatureImModelBinding, VegaCurvatureRegistryError> {
        self.bind_registry(registry)
    }

    pub fn evaluate<T: crate::SensitivityImScalar>(
        &self,
        delta: &[T],
        vega: Option<&[VolatilityQuoteSensitivity<T>]>,
        curvature: Option<&[CurvatureMarginProxy<T>]>,
        scope: MarginDerivativeScope,
    ) -> Result<CheckedVegaCurvatureImResult<T>, &'static str> {
        if scope == MarginDerivativeScope::QuoteRedefinedMargin && T::ORDER > 0 {
            return Err(
                "quote-redefined margin risk requires third/fourth-order pricing and map jets",
            );
        }
        let delta = self.delta.evaluate_netted(delta)?;
        let vega = match (&self.vega, vega) {
            (Some(model), Some(xs)) if !xs.is_empty() => {
                let mut ids = BTreeSet::new();
                if xs.iter().any(|x| {
                    x.quote_id.trim().is_empty()
                        || !ids.insert(&x.quote_id)
                        || !x.shock.is_finite()
                        || x.shock <= 0.0
                        || !x.sensitivity.finite()
                }) {
                    return Err("invalid genuine volatility quote sensitivities");
                }
                Some(
                    model.evaluate_netted(
                        &xs.iter()
                            .map(|x| x.sensitivity * x.shock)
                            .collect::<Vec<_>>(),
                    )?,
                )
            }
            (None, None) => None,
            _ => return Err("vega requires genuine volatility quote factors; missing is not zero"),
        };
        let curvature_margin_proxy = match (&self.curvature, curvature) {
            (Some(model), Some(xs)) if !xs.is_empty() => {
                if xs.iter().any(|x| {
                    x.factor_ids.iter().any(|id| id.trim().is_empty())
                        || x.shocks.iter().any(|s| !s.is_finite() || *s <= 0.0)
                        || !x.hessian.finite()
                }) {
                    return Err("invalid curvature proxy shock units or Hessian");
                }
                Some(
                    model.evaluate_netted(
                        &xs.iter()
                            .map(|x| {
                                let weight = ql_ad::ScaledJetCoeff::from_f64(0.5)
                                    * x.shocks[0]
                                    * x.shocks[1];
                                ql_ad::sum_products(&[(weight, [x.hessian])])
                            })
                            .collect::<Vec<_>>(),
                    )?,
                )
            }
            (None, None) => None,
            _ => return Err("curvature proxy requires explicitly unit-tagged shock terms"),
        };
        let total = delta.margin
            + vega.as_ref().map_or(T::zero(), |v| v.margin)
            + curvature_margin_proxy
                .as_ref()
                .map_or(T::zero(), |v| v.margin);
        if !total.finite() {
            return Err("margin component aggregation overflow");
        }
        Ok(CheckedVegaCurvatureImResult {
            delta,
            vega,
            curvature_margin_proxy,
            total,
            scope,
        })
    }
}

impl CheckedVegaCurvatureImModelBinding {
    pub fn model(&self) -> &CheckedVegaCurvatureImModel {
        &self.model
    }

    pub fn registry(&self) -> &CheckedVegaCurvatureFactorRegistry {
        &self.registry
    }

    pub fn evaluate_named<T: crate::SensitivityImScalar>(
        &self,
        delta: &[T],
        vega: Option<&[NamedVolatilityQuoteSensitivity<T>]>,
        curvature: Option<&[NamedCurvatureMarginProxy<T>]>,
        scope: MarginDerivativeScope,
    ) -> Result<CheckedVegaCurvatureImResult<T>, VegaCurvatureRegistryError> {
        use VegaCurvatureRegistryError::{InvalidDescriptor, MismatchedUnit};
        let quotes = &self.registry.vega;
        let inputs = ordered_inputs(quotes.iter().map(|d| d.quote_id.as_str()), vega, |x| {
            x.quote_id.as_str()
        })?;
        let mut ordered_vega = Vec::with_capacity(inputs.len());
        for (d, x) in quotes.iter().zip(inputs) {
            if x.unit != d.unit {
                return Err(MismatchedUnit);
            }
            if x.shock <= 0.0 || !x.shock.is_finite() || !x.sensitivity.finite() {
                return Err(InvalidDescriptor);
            }
            ordered_vega.push(VolatilityQuoteSensitivity {
                quote_id: x.quote_id.clone(),
                sensitivity: x.sensitivity,
                shock: x.shock,
            });
        }
        let pairs = &self.registry.curvature;
        let inputs = ordered_inputs(
            pairs.iter().map(|d| pair_key(&d.factor_ids)),
            curvature,
            |x| pair_key(&x.factor_ids),
        )?;
        let mut ordered_curvature = Vec::with_capacity(inputs.len());
        for (d, x) in pairs.iter().zip(inputs) {
            let (mut units, mut shocks) = (x.units, x.shocks);
            if x.factor_ids != d.factor_ids {
                units.reverse();
                shocks.reverse();
            }
            if units != d.units {
                return Err(MismatchedUnit);
            }
            if shocks.iter().any(|s| !s.is_finite() || *s <= 0.0) || !x.hessian.finite() {
                return Err(InvalidDescriptor);
            }
            ordered_curvature.push(CurvatureMarginProxy {
                factor_ids: d.factor_ids.clone(),
                units,
                shocks,
                hessian: x.hessian,
            });
        }
        self.model
            .evaluate(
                delta,
                vega.map(|_| ordered_vega.as_slice()),
                curvature.map(|_| ordered_curvature.as_slice()),
                scope,
            )
            .map_err(|_| VegaCurvatureRegistryError::InvalidDescriptor)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GregorySaCvaEulerDiagnosticsV16<T: Real> {
    pub report: GregorySaCvaEulerNettingReport<T>,
    pub non_differentiable: bool,
}

/// Checked two-factor educational proxy, with m=1 and exact zero norms; not a
/// substitute for the factor classification and all-class MAR50 [`crate::sa_cva`] engine.
#[inline]
pub fn try_evaluate_gregory_sa_cva_and_euler_netting_allocation<T: Real>(
    s: &GregorySaCvaEulerNettingSpec<T>,
) -> Result<GregorySaCvaEulerDiagnosticsV16<T>, crate::SaCvaErrorV16> {
    ql_ad::TapeScope::rollback_on_err(|| {
        use crate::SaCvaErrorV16 as E;
        let scalar = [
            s.intra_bucket_corr_rho,
            s.cva_vega_sensitivity,
            s.vega_risk_weight,
            s.cpty_hazard_rate,
            s.cpty_lgd,
            s.horizon_years,
        ];
        if scalar
            .iter()
            .chain(&s.cva_delta_sensitivities)
            .chain(&s.cva_hedge_sensitivities)
            .chain(&s.delta_risk_weights)
            .chain(&s.subportfolio_exposures)
            .chain(s.exposure_corr_3x3.iter().flatten())
            .any(|x| !x.all_lanes_finite())
        {
            return Err(E::NonFinite("CVA/Euler inputs".into()));
        }
        if s.intra_bucket_corr_rho.val().abs() > 1.0
            || [
                s.delta_risk_weights[0],
                s.delta_risk_weights[1],
                s.vega_risk_weight,
                s.cpty_hazard_rate,
                s.cpty_lgd,
                s.horizon_years,
            ]
            .iter()
            .any(|x| x.val() < 0.0)
            || s.cpty_lgd.val() > 1.0
        {
            return Err(E::InvalidParameter("CVA/Euler domain".into()));
        }
        let matrix = s
            .exposure_corr_3x3
            .iter()
            .map(|row| row.iter().map(|x| x.val()).collect())
            .collect::<Vec<_>>();
        crate::frtb::psd_symmetric(&matrix, "exposure correlation")
            .map_err(|e| E::InvalidParameter(e.to_string()))?;
        let (kd, dk) = gregory_delta(s)?;
        let (kv, vk) =
            crate::sa_cva::norm_v16(&[s.vega_risk_weight * s.cva_vega_sensitivity], |_, _| {
                T::one()
            })?;
        let (e_net, ek) =
            crate::sa_cva::norm_v16(&s.subportfolio_exposures, |i, j| s.exposure_corr_3x3[i][j])?;
        let report = allocate_cva(s, e_net, kd, kv);
        if [
            report.total_sa_cva_capital,
            report.standalone_cva_sum,
            report.netted_portfolio_cva,
            report.netting_cva_reduction_benefit,
            report.netting_set_euler_allocation_error,
        ]
        .iter()
        .chain(&report.euler_allocated_cva)
        .any(|x| !x.all_lanes_finite())
        {
            return Err(E::Numerical("CVA/Euler output".into()));
        }
        Ok(GregorySaCvaEulerDiagnosticsV16 {
            report,
            non_differentiable: dk
                || vk
                || ek
                || s.subportfolio_exposures
                    .iter()
                    .any(|x| x.val() == 0. && x.has_nonzero_derivative_lanes()),
        })
    })
}
