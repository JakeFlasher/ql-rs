//! CSA thresholds, minimum transfer amounts, multi-currency CTD collateral,
//! margin period of risk (MPoR), break clauses, and collateral valuation adjustments.

use ql_ad::Real;
use ql_math::norm_cdf;

#[derive(Clone, Debug, PartialEq)]
pub struct GregoryCsaThresholdMtaCtdColvaSpec<T: Real = f64> {
    pub time_grid: Vec<T>,
    pub expected_mtm_profile: Vec<T>,
    pub exposure_vol: T,
    pub mpor_years: T,
    pub csa_threshold: T,
    pub minimum_transfer_amount: T,
    pub independent_amount: T,
    pub hazard_rate: T,
    pub lgd: T,
    pub risk_free_rate: T,
    pub ccy1_collateral_spread: T,
    pub ccy2_collateral_spread: T,
    pub collateral_spread_vol: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GregoryCsaThresholdMtaCtdColvaReport<T: Real = f64> {
    pub effective_csa_threshold: T,
    pub uncollateralized_cva: T,
    pub threshold_mta_collateralized_cva: T,
    pub csa_cva_reduction_benefit: T,
    pub single_currency_colva: T,
    pub ctd_multi_currency_colva: T,
    pub ctd_collateral_switch_option_value: T,
}

#[inline]
pub fn evaluate_gregory_csa_threshold_mta_and_ctd_colva<T: Real>(
    s: &GregoryCsaThresholdMtaCtdColvaSpec<T>,
) -> GregoryCsaThresholdMtaCtdColvaReport<T> {
    let threshold = (s.csa_threshold + s.minimum_transfer_amount / T::from_f64(2.0)
        - s.independent_amount)
        .max_val(T::zero());
    let sigma = (s.exposure_vol * s.mpor_years.sqrt()).max_val(T::from_f64(1e-10));
    let mut ucva = T::zero();
    let mut ccva = T::zero();
    let mut single = T::zero();
    let mut ctd = T::zero();
    let ctd_spread = s.ccy1_collateral_spread - s.ccy2_collateral_spread;
    for i in 0..s.time_grid.len().min(s.expected_mtm_profile.len()) {
        let t = s.time_grid[i];
        let mu = s.expected_mtm_profile[i];
        let epe0 = crate::bachelier_pos_mean(mu, sigma);
        let epet = crate::bachelier_pos_mean(mu - threshold, sigma);
        let disc = (-s.risk_free_rate * t).exp();
        let dp = s.hazard_rate * (-s.hazard_rate * t).exp() * disc * s.lgd;
        ucva += dp * epe0;
        ccva += dp * epet;
        let ds = s.collateral_spread_vol * t.sqrt();
        let ds_safe = ds.max_val(T::from_f64(1e-10));
        let zeta = ctd_spread / ds_safe;
        let zeta_cdf = zeta.norm_cdf();
        let max_spread = s.ccy1_collateral_spread * zeta_cdf
            + s.ccy2_collateral_spread * (T::one() - zeta_cdf)
            + ds * zeta.norm_pdf();
        let dt = if i == 0 {
            t.max_val(T::from_f64(1e-8))
        } else {
            (t - s.time_grid[i - 1]).max_val(T::from_f64(1e-8))
        };
        let col_bal = (mu - threshold).max_val(T::zero());
        let disc_dt_bal = disc * dt * col_bal;
        single += disc_dt_bal * s.ccy1_collateral_spread;
        ctd += disc_dt_bal * max_spread;
    }
    let option = (ctd - single).max_val(T::zero());
    GregoryCsaThresholdMtaCtdColvaReport {
        effective_csa_threshold: threshold,
        uncollateralized_cva: ucva,
        threshold_mta_collateralized_cva: ccva,
        csa_cva_reduction_benefit: ucva - ccva,
        single_currency_colva: single,
        ctd_multi_currency_colva: ctd,
        ctd_collateral_switch_option_value: option,
    }
}

// Gregory (2020) & Pykhtin–Rosen (2010) Bilateral CSA Threshold, Minimum Transfer
// Amount (`MTA`), Independent Amount (`IA`) & MPOR Collateralized `CVA` Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GregoryPykhtinCsaThresholdMtaCvaSpec<T: Real = f64> {
    pub uncollateralized_exposure_vol_sigma_v: T,
    pub current_mtm_value_v0: T,
    pub csa_threshold_h: T,
    pub minimum_transfer_amount_mta: T,
    pub independent_amount_ia: T,
    pub margin_period_of_risk_days: T,
    pub counterparty_hazard_rate_lambda: T,
    pub recovery_rate_r: T,
    pub ois_discount_rate_r: T,
    pub horizon_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GregoryPykhtinCsaThresholdMtaCvaReport<T: Real = f64> {
    pub uncollateralized_epe: T,
    pub effective_csa_threshold_buffer: T,
    pub mpor_residual_epe_floor: T,
    pub mta_leakage_epe_addon: T,
    pub collateralized_epe: T,
    pub uncollateralized_cva: T,
    pub collateralized_cva: T,
    pub csa_cva_reduction_ratio: T,
}

#[inline]
pub fn evaluate_gregory_pykhtin_csa_threshold_mta_cva<T: Real>(
    spec: &GregoryPykhtinCsaThresholdMtaCvaSpec<T>,
) -> GregoryPykhtinCsaThresholdMtaCvaReport<T> {
    let sig_v = spec
        .uncollateralized_exposure_vol_sigma_v
        .max_val(T::from_f64(1e-4));
    let v0 = spec.current_mtm_value_v0;
    let t = spec.horizon_years_t.max_val(T::from_f64(0.25));
    let dt_mpor = spec.margin_period_of_risk_days.max_val(T::one()) / T::from_f64(252.0);
    let s_mpor = sig_v * dt_mpor.sqrt();

    // Smooth effective threshold H_eff = softplus(H + 0.5 * MTA - IA)
    let raw_h = spec.csa_threshold_h + T::from_f64(0.5) * spec.minimum_transfer_amount_mta
        - spec.independent_amount_ia;
    // Use a capital-scale smoothing width so the leverage constraint remains
    // differentiable even when the RWA leg is materially dominant.
    let eps = T::from_f64(1.0);
    let h_eff = T::from_f64(0.5) * (raw_h + (raw_h * raw_h + eps * eps).sqrt());
    let raw_h_no_mta = spec.csa_threshold_h - spec.independent_amount_ia;
    let h_no_mta =
        T::from_f64(0.5) * (raw_h_no_mta + (raw_h_no_mta * raw_h_no_mta + eps * eps).sqrt());

    let time_fracs = [0.25, 0.55, 0.85];
    let weights = [0.30, 0.40, 0.30];
    let inv_sqrt_2pi = T::from_f64(0.398_942_280_401_432_7);
    let mpor_pdf_scale = s_mpor * inv_sqrt_2pi;

    let mut epe_uncoll = T::zero();
    let mut epe_coll = T::zero();
    let mut epe_no_mta = T::zero();
    let mut epe_mpor_only = T::zero();

    for (&tf, &wf) in time_fracs.iter().zip(weights.iter()) {
        let tk = t * T::from_f64(tf);
        let wk = T::from_f64(wf);
        let sk = sig_v * tk.sqrt();
        let sk_pos = sk.max_val(T::from_f64(1e-6));

        let ee_u = crate::bachelier_pos_mean(v0, sk_pos);
        let p_above_h = norm_cdf((v0 - h_eff) / sk);
        let p_above_h0 = norm_cdf((v0 - h_no_mta) / sk);
        let p_above_0 = norm_cdf(v0 / sk);

        let ee_c =
            ee_u - crate::bachelier_pos_mean(v0 - h_eff, sk_pos) + p_above_h * mpor_pdf_scale;
        let ee_c0 =
            ee_u - crate::bachelier_pos_mean(v0 - h_no_mta, sk_pos) + p_above_h0 * mpor_pdf_scale;
        let ee_mpor = p_above_0 * mpor_pdf_scale;

        epe_uncoll += wk * ee_u;
        epe_coll += wk * ee_c;
        epe_no_mta += wk * ee_c0;
        epe_mpor_only += wk * ee_mpor;
    }

    let mta_addon = (epe_coll - epe_no_mta).max_val(T::zero());
    let lgd = (T::one() - spec.recovery_rate_r).max_val(T::from_f64(0.05));
    let lam = spec
        .counterparty_hazard_rate_lambda
        .max_val(T::from_f64(1e-4));
    let pd = T::one() - (-lam * t).exp();
    let df = (-spec.ois_discount_rate_r * t * T::from_f64(0.5)).exp();

    let cva_uncoll = lgd * pd * df * epe_uncoll;
    let cva_coll = lgd * pd * df * epe_coll;
    let red_ratio = (cva_uncoll - cva_coll) / cva_uncoll.max_val(T::from_f64(1e-6));

    GregoryPykhtinCsaThresholdMtaCvaReport {
        uncollateralized_epe: epe_uncoll,
        effective_csa_threshold_buffer: h_eff,
        mpor_residual_epe_floor: epe_mpor_only,
        mta_leakage_epe_addon: mta_addon,
        collateralized_epe: epe_coll,
        uncollateralized_cva: cva_uncoll,
        collateralized_cva: cva_coll,
        csa_cva_reduction_ratio: red_ratio,
    }
}

// Gregory (2020) & Brigo–Mercurio (2006) Mandatory/Optional Early-Termination
// Break-Clause (`ATB`) & Extinguishable Swap `CVA` Reduction Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GregoryBreakClauseExtinguishableCvaSpec<T: Real = f64> {
    pub unmitigated_swap_epe_profile: [T; 3],
    pub break_clause_date_years_tb: T,
    pub final_maturity_years_t: T,
    pub counterparty_hazard_rate_lambda: T,
    pub break_execution_probability_p_exec: T,
    pub break_settlement_slippage_fraction: T,
    pub recovery_rate_r: T,
    pub ois_discount_rate_r: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GregoryBreakClauseExtinguishableCvaReport<T: Real = f64> {
    pub unmitigated_full_horizon_cva: T,
    pub pre_break_truncated_cva: T,
    pub post_break_unexercised_leakage_cva: T,
    pub break_clause_mitigated_cva: T,
    pub extinguishable_swap_survival_discount: T,
    pub cva_reduction_from_break_clause: T,
    pub break_clause_hedge_effectiveness: T,
}

#[inline]
pub fn evaluate_gregory_break_clause_extinguishable_cva<T: Real>(
    spec: &GregoryBreakClauseExtinguishableCvaSpec<T>,
) -> GregoryBreakClauseExtinguishableCvaReport<T> {
    let e0 = spec.unmitigated_swap_epe_profile[0].max_val(T::from_f64(1e-4));
    let e1 = spec.unmitigated_swap_epe_profile[1].max_val(T::from_f64(1e-4));
    let e2 = spec.unmitigated_swap_epe_profile[2].max_val(T::from_f64(1e-4));
    let tb = spec.break_clause_date_years_tb.max_val(T::from_f64(0.25));
    let t_mat = spec.final_maturity_years_t.max_val(tb + T::from_f64(0.5));
    let lam = spec
        .counterparty_hazard_rate_lambda
        .max_val(T::from_f64(1e-4));
    let p_exec = spec
        .break_execution_probability_p_exec
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.99));
    let slip = spec
        .break_settlement_slippage_fraction
        .max_val(T::zero())
        .min_val(T::from_f64(0.50));
    let lgd = (T::one() - spec.recovery_rate_r).max_val(T::from_f64(0.05));
    let r = spec.ois_discount_rate_r.max_val(T::from_f64(1e-4));

    let t1 = T::from_f64(0.5) * tb;
    let t2 = tb;
    let t3 = T::from_f64(0.5) * (tb + t_mat);

    let s0 = T::one();
    let s1 = (-lam * t1).exp();
    let s2 = (-lam * t2).exp();
    let s3 = (-lam * t_mat).exp();

    let d1 = (-r * t1).exp() * (s0 - s1);
    let d2 = (-r * t2).exp() * (s1 - s2);
    let d3 = (-r * t3).exp() * (s2 - s3);

    let cva_p1 = lgd * e0 * d1;
    let cva_p2 = lgd * e1 * d2;
    let cva_p3 = lgd * e2 * d3;

    let cva_unmit = cva_p1 + cva_p2 + cva_p3;
    let cva_pre_break = cva_p1 + cva_p2;

    // Post-break exposure survives with probability (1 - p_exec) plus close-out settlement slippage scaled by EPE(tb)/EPE_post:
    let closeout_ratio = (T::from_f64(2.0) * e1) / (e1 + e2);
    let post_weight =
        ((T::one() - p_exec) + p_exec * slip * closeout_ratio).min_val(T::from_f64(0.99));
    let cva_post_leakage = cva_p3 * post_weight;
    let cva_mitigated = cva_pre_break + cva_post_leakage;

    let cva_saved = cva_unmit - cva_mitigated;
    let eff = cva_saved / cva_unmit.max_val(T::from_f64(1e-6));
    // Exact risky OIS survival/extinguishment discount factor at T:
    let ext_surv = (-r * t_mat).exp() * (p_exec * s2 + (T::one() - p_exec) * s3);

    GregoryBreakClauseExtinguishableCvaReport {
        unmitigated_full_horizon_cva: cva_unmit,
        pre_break_truncated_cva: cva_pre_break,
        post_break_unexercised_leakage_cva: cva_post_leakage,
        break_clause_mitigated_cva: cva_mitigated,
        extinguishable_swap_survival_discount: ext_surv,
        cva_reduction_from_break_clause: cva_saved,
        break_clause_hedge_effectiveness: eff,
    }
}

// Pykhtin (2009, J. Credit Risk) & Andersen, Pykhtin & Sokol (2017, Risk, "Rethinking Margin Period of Risk")
// Margin Period of Risk (MPoR) Brownian-Bridge Unpaid Cashflow Spike & Collateralized EPE Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PykhtinMporCashflowSpikeEpeSpec<T: Real = f64> {
    pub annualized_portfolio_mtm_volatility_sigma: T,
    pub margin_period_of_risk_years_tau_mpor: T,
    pub csa_threshold_plus_mta: T,
    pub independent_amount_held_ia: T,
    pub contractual_cashflow_paid_in_mpor: T,
    pub post_payment_lookback_weight_theta: T,
    pub counterparty_hazard_rate_lambda: T,
    pub counterparty_recovery_rate_r: T,
    pub ois_discount_rate_r: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PykhtinMporCashflowSpikeEpeReport<T: Real = f64> {
    pub mpor_exposure_volatility_sigma_mpor: T,
    pub classical_continuous_collateralized_epe: T,
    pub unpaid_cashflow_spike_collateralized_epe: T,
    pub epe_spike_amplification_ratio: T,
    pub incremental_cashflow_spike_cva: T,
    pub total_mpor_collateralized_cva: T,
}

#[inline]
pub fn evaluate_pykhtin_brownian_bridge_mpor_cashflow_spike_epe<T: Real>(
    spec: &PykhtinMporCashflowSpikeEpeSpec<T>,
) -> PykhtinMporCashflowSpikeEpeReport<T> {
    let sig = spec
        .annualized_portfolio_mtm_volatility_sigma
        .max_val(T::from_f64(0.1));
    let tau = spec
        .margin_period_of_risk_years_tau_mpor
        .max_val(T::from_f64(1.0 / 365.0));
    let h_mta = spec.csa_threshold_plus_mta;
    let ia = spec.independent_amount_held_ia;
    let cf_paid = spec.contractual_cashflow_paid_in_mpor.max_val(T::zero());
    let theta = spec
        .post_payment_lookback_weight_theta
        .max_val(T::from_f64(0.05))
        .min_val(T::one());
    let lam = spec
        .counterparty_hazard_rate_lambda
        .max_val(T::from_f64(1e-4));
    let lgd = (T::one() - spec.counterparty_recovery_rate_r).max_val(T::from_f64(0.05));
    let r = spec.ois_discount_rate_r;
    let t = spec.maturity_years_t.max_val(T::from_f64(0.25));

    let sig_mpor = sig * tau.sqrt();
    let mu_classical = h_mta - ia;
    let mu_spike = mu_classical + theta * cf_paid;

    let epe_classical = crate::bachelier_pos_mean(mu_classical, sig_mpor);
    let epe_spike = crate::bachelier_pos_mean(mu_spike, sig_mpor);
    let amp_ratio = epe_spike / epe_classical.max_val(T::from_f64(1e-4));

    let pd = T::one() - (-lam * t).exp();
    let df_mid = (-r * T::from_f64(0.5) * t).exp();
    let cva_classical = lgd * pd * df_mid * epe_classical;
    let cva_total = lgd * pd * df_mid * epe_spike;
    let cva_spike_addon = cva_total - cva_classical;

    PykhtinMporCashflowSpikeEpeReport {
        mpor_exposure_volatility_sigma_mpor: sig_mpor,
        classical_continuous_collateralized_epe: epe_classical,
        unpaid_cashflow_spike_collateralized_epe: epe_spike,
        epe_spike_amplification_ratio: amp_ratio,
        incremental_cashflow_spike_cva: cva_spike_addon,
        total_mpor_collateralized_cva: cva_total,
    }
}

/// Input specification for the Kenyon & Green (2014; 2015, *Risk*) / Green (2015, Ch. 9)
/// Asymmetric CSA Collateral & Liquidity Valuation Adjustment (LVA / COLVA) model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KenyonGreenCsaLvaSpec<T: Real> {
    /// Expected MTM $\mu_V$ of the CSA portfolio (e.g., $6.0$).
    pub expected_portfolio_mtm_mu: T,
    /// Portfolio MTM volatility $\sigma_V$ (e.g., $24.0$).
    pub portfolio_mtm_volatility_sigma: T,
    /// Counterparty CSA threshold $H_{\text{rec}} \ge 0$ above which collateral is received (e.g., $5.0$).
    pub csa_receive_threshold_h_rec: T,
    /// Bank CSA posting threshold $H_{\text{post}} \ge 0$ below which collateral is posted (e.g., $2.0$).
    pub csa_post_threshold_h_post: T,
    /// Spread $s_{\text{post}} = r_{\text{liq}} - r_{\text{CSA,post}}$ paid on posted collateral (e.g., $0.0045$).
    pub posted_collateral_liquidity_spread: T,
    /// Spread $s_{\text{rec}} = r_{\text{CSA,rec}} - r_{\text{OIS}}$ lost on received collateral (e.g., $0.0020$).
    pub received_collateral_remuneration_drag: T,
    /// OIS discount rate $r_{\text{OIS}}$ (e.g., $0.035$).
    pub ois_discount_rate_r: T,
    /// Horizon $T$ in years (e.g., $5.0$).
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_kenyon_green_asymmetric_csa_collateral_liquidity_lva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KenyonGreenCsaLvaAnalytics<T: Real> {
    /// Expected posted collateral balance $\mathbb{E}[\max(-V - H_{\text{post}}, 0)]$.
    pub expected_posted_collateral_balance: T,
    /// Expected received collateral balance $\mathbb{E}[\max(V - H_{\text{rec}}, 0)]$.
    pub expected_received_collateral_balance: T,
    /// Present value of posted-collateral liquidity cost.
    pub posted_collateral_lva_cost: T,
    /// Total asymmetric CSA Liquidity & Collateral Valuation Adjustment (LVA).
    pub total_asymmetric_csa_lva_charge: T,
}

/// Evaluates the Kenyon & Green (2014; 2015) / Green (2015, Ch. 9) asymmetric CSA
/// Collateral & Liquidity Valuation Adjustment:
/// $$\text{LVA} = \int_0^T D(0, t)\Big(s_{\text{post}}\mathbb{E}[(-V_t - H_{\text{post}})^+] + s_{\text{rec}}\mathbb{E}[(V_t - H_{\text{rec}})^+]\Big)dt.$$
#[inline]
pub fn evaluate_kenyon_green_asymmetric_csa_collateral_liquidity_lva<T: Real>(
    spec: &KenyonGreenCsaLvaSpec<T>,
) -> KenyonGreenCsaLvaAnalytics<T> {
    let mu = spec.expected_portfolio_mtm_mu;
    let sig = spec.portfolio_mtm_volatility_sigma;

    // Expected received collateral E[(V - H_rec)^+] and posted collateral E[(-V - H_post)^+]
    let exp_rec = crate::bachelier_pos_mean(mu - spec.csa_receive_threshold_h_rec, sig);
    let exp_post = crate::bachelier_pos_mean(-mu - spec.csa_post_threshold_h_post, sig);

    let r = spec.ois_discount_rate_r;
    let t = spec.maturity_years_t;
    let annuity = (T::one() - (-r * t).exp()) / r;

    let post_lva = annuity * spec.posted_collateral_liquidity_spread * exp_post;
    let rec_lva = annuity * spec.received_collateral_remuneration_drag * exp_rec;
    let total_lva = post_lva + rec_lva;

    KenyonGreenCsaLvaAnalytics {
        expected_posted_collateral_balance: exp_post,
        expected_received_collateral_balance: exp_rec,
        posted_collateral_lva_cost: post_lva,
        total_asymmetric_csa_lva_charge: total_lva,
    }
}

/// Input specification for the Andersen, Pykhtin & Sokol (2017, *Risk* 30(7),
/// *"Rethinking Margin Period of Risk"*) Classical vs. Sticky vs. Unpaid-Cashflow
/// MPoR exposure spike and collateral dispute CVA engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AndersenPykhtinSokolMporDisputeSpec<T: Real> {
    /// Annualized portfolio MTM diffusive volatility $\sigma_V$ (e.g., $42.0$).
    pub portfolio_mtm_volatility_sigma: T,
    /// Base Margin Period of Risk $\delta_{\text{MPoR}}$ in years (e.g., $10.0 / 252.0 \approx 0.0397$).
    pub base_mpor_years_delta: T,
    /// Scheduled net trade cashflow spike $\Delta C_{\text{paid}}$ paid to counterparty during MPoR (e.g., $3.20$).
    pub unpaid_cashflow_spike_c: T,
    /// Collateral call dispute attenuation factor $\alpha_{\text{disp}} \in (0, 1)$ (fraction of variation margin received during MPoR, e.g., $0.25$).
    pub variation_margin_receipt_fraction_alpha: T,
    /// Independent Amount / Initial Margin cushion $I_0 \ge 0$ (e.g., $4.50$).
    pub initial_margin_cushion_i0: T,
    /// Counterparty credit hazard rate $\lambda_C$ (e.g., $0.024$).
    pub counterparty_hazard_lambda: T,
    /// Counterparty Loss Given Default $\text{LGD}_C \in (0, 1)$ (e.g., $0.60$).
    pub counterparty_lgd: T,
    /// OIS discount rate $r$ (e.g., $0.035$).
    pub ois_discount_rate_r: T,
}

/// Analytics returned by [`evaluate_andersen_pykhtin_sokol_mpor_dispute_spike_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AndersenPykhtinSokolMporDisputeAnalytics<T: Real> {
    /// Classical MPoR standard deviation $\sigma_{\text{MPoR}}^{\text{class}} = \sigma_V \sqrt{\delta_{\text{MPoR}}}$.
    pub classical_mpor_volatility: T,
    /// Effective Andersen–Pykhtin–Sokol partially margined MPoR volatility $\sigma_{\text{MPoR}}^{\text{APS}}$.
    pub effective_aps_mpor_volatility: T,
    /// Expected Positive Exposure $\text{EPE}_{\text{MPoR}}$ including cashflow spike and IM cushion.
    pub mpor_spike_expected_positive_exposure: T,
    /// Total 5-year Andersen–Pykhtin–Sokol MPoR-adjusted CVA charge.
    pub aps_mpor_adjusted_cva: T,
}

/// Evaluates the Andersen, Pykhtin & Sokol (2017) MPoR exposure and CVA under partial
/// variation-margin pass-through $\alpha_{\text{disp}}$ and unpaid trade cashflow spikes $\Delta C_{\text{paid}}$.
#[inline]
pub fn evaluate_andersen_pykhtin_sokol_mpor_dispute_spike_cva<T: Real>(
    spec: &AndersenPykhtinSokolMporDisputeSpec<T>,
) -> AndersenPykhtinSokolMporDisputeAnalytics<T> {
    let sig_class = spec.portfolio_mtm_volatility_sigma * spec.base_mpor_years_delta.sqrt();
    // Partial margining during disputed MPoR reduces exposure volatility by sqrt(1 - 0.5 * alpha_disp)
    let damp = (T::one() - T::from_f64(0.5) * spec.variation_margin_receipt_fraction_alpha).sqrt();
    let sig_aps = sig_class * damp;

    // Net drift over MPoR from unpaid trade cashflows minus Initial Margin cushion
    let mean_exposure = spec.unpaid_cashflow_spike_c - spec.initial_margin_cushion_i0;
    let epe_mpor = crate::bachelier_pos_mean(mean_exposure, sig_aps);

    let eff_rate = spec.ois_discount_rate_r + spec.counterparty_hazard_lambda;
    let horizon = T::from_f64(5.0);
    let risky_annuity = (T::one() - (-eff_rate * horizon).exp()) / eff_rate;
    let cva_aps =
        spec.counterparty_lgd * spec.counterparty_hazard_lambda * epe_mpor * risky_annuity;

    AndersenPykhtinSokolMporDisputeAnalytics {
        classical_mpor_volatility: sig_class,
        effective_aps_mpor_volatility: sig_aps,
        mpor_spike_expected_positive_exposure: epe_mpor,
        aps_mpor_adjusted_cva: cva_aps,
    }
}

/// Input specification for the Piterbarg (2012, *Risk*, "Cooking with
/// Collateral") / Fujii & Takahashi (2011, *Journal of Fixed Income* 21(1),
/// 68–79, "Choice of Collateral Currency") Multi-Currency CSA Cheapest-to-Deliver
/// (CTD) Collateral Switch Option Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PiterbargLouMulticurrencyCsaCtdSpec<T: Real> {
    /// Collateralized derivative positive exposure $E_0 > 0$.
    pub collateralized_exposure_e0: T,
    /// Domestic CSA collateral spread over OIS $s_1$ (in rate units).
    pub domestic_collateral_spread_s1: T,
    /// FX-swapped foreign CSA collateral spread (including cross-currency basis) $s_2$ (in rate units).
    pub foreign_swapped_collateral_spread_s2: T,
    /// Annualized volatility of collateral spread differential $\sigma_{\Delta s} > 0$.
    pub collateral_spread_diff_vol_sigma: T,
    /// Effective switch horizon in years $T > 0$.
    pub switch_horizon_years_t: T,
    /// Sticky collateral operational switching friction $c_{\text{switch}} \ge 0$.
    pub operational_switching_friction_c: T,
}

/// Analytics returned by [`evaluate_piterbarg_lou_multicurrency_csa_ctd_collateral`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PiterbargLouMulticurrencyCsaCtdAnalytics<T: Real> {
    /// Expected CTD collateral discount spread $\mathbb{E}[\max(s_1, s_2 - c_{\text{switch}})]$ (in bps).
    pub expected_ctd_collateral_spread_bps: T,
    /// Pure Margrabe/Bachelier collateral switch option convexity value (in bps).
    pub ctd_switch_option_convexity_bps: T,
    /// Total Multi-Currency CSA CTD Collateral Valuation Adjustment (CTD-COLVA).
    pub multicurrency_ctd_colva: T,
}

/// Evaluates the Piterbarg (2012) / Fujii & Takahashi (2011) Cheapest-to-Deliver
/// (CTD) multi-currency CSA discount spread and collateral valuation adjustment.
/// Under Gaussian spread differential innovations with dispersion
/// $v = \sigma_{\Delta s}\sqrt{T}$ and net spread advantage
/// $\mu_\Delta = s_2 - s_1 - c_{\text{switch}}$:
/// $$\mathbb{E}\left[\max(s_1, s_2 - c_{\text{switch}})\right] = s_1 + \mu_\Delta \Phi\!\left(\frac{\mu_\Delta}{v}\right) + v\,\phi\!\left(\frac{\mu_\Delta}{v}\right),$$
/// $$\text{CTD-COLVA} = E_0 \cdot T \cdot \mathbb{E}\left[\max(s_1, s_2 - c_{\text{switch}})\right].$$
#[inline]
pub fn evaluate_piterbarg_lou_multicurrency_csa_ctd_collateral<T: Real>(
    spec: &PiterbargLouMulticurrencyCsaCtdSpec<T>,
) -> PiterbargLouMulticurrencyCsaCtdAnalytics<T> {
    let half = T::from_f64(0.5);
    let bps = T::from_f64(10_000.0);

    let e0 = spec.collateralized_exposure_e0.max_val(T::from_f64(1.0));
    let s1 = spec.domestic_collateral_spread_s1;
    let s2 = spec.foreign_swapped_collateral_spread_s2;
    let sig = spec
        .collateral_spread_diff_vol_sigma
        .max_val(T::from_f64(1e-4));
    let t = spec.switch_horizon_years_t.max_val(T::from_f64(0.05));
    let c_sw = spec
        .operational_switching_friction_c
        .max_val(T::from_f64(0.0));

    let v = sig * t.sqrt();
    let mu_d = s2 - s1 - c_sw;

    let expected_max = s1 + crate::bachelier_pos_mean(mu_d, v);
    let smooth_intrinsic = s1 + half * (mu_d + (mu_d * mu_d + T::from_f64(1e-10)).sqrt());
    let opt_conv = expected_max - smooth_intrinsic;
    let colva = e0 * t * expected_max;

    PiterbargLouMulticurrencyCsaCtdAnalytics {
        expected_ctd_collateral_spread_bps: expected_max * bps,
        ctd_switch_option_convexity_bps: opt_conv * bps,
        multicurrency_ctd_colva: colva,
    }
}

/// Specification for the Gârleanu & Pedersen (2011, *Review of Financial
/// Studies* 24(6), 1980–2022) Margin-CAPM and Law-of-One-Price basis model
/// $\text{Basis}_{i,t} = (m_{i,\text{cash}} - m_{i,\text{deriv}})\,\psi_t$
/// linking uncollateralized / high-haircut cash bonds and low-margin CSA
/// derivatives through the intermediary shadow cost of funding capital $\psi_t$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GarleanuPedersenMarginCapmBasisSpec<T: Real> {
    /// Cash asset funding haircut / margin requirement $m_{\text{cash}} \in (0, 1)$ (e.g., `0.28`).
    pub cash_asset_haircut: T,
    /// CSA derivative initial margin requirement $m_{\text{CSA}} \in (0, 1)$ (e.g., `0.04`).
    pub csa_derivative_margin: T,
    /// Intermediary shadow cost of funding capital $\psi_t$ in bps (e.g., `185.0`).
    pub shadow_funding_cost_bps: T,
    /// Fundamental CAPM consumption beta $\beta_i^c$ (e.g., `0.75`).
    pub consumption_capm_beta: T,
    /// Aggregate market risk premium in basis points (e.g., `520.0`).
    pub market_risk_premium_bps: T,
}

/// Analytics returned by [`evaluate_garleanu_pedersen_margin_capm_csa_basis`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GarleanuPedersenMarginCapmBasisAnalytics<T: Real> {
    /// Law-of-One-Price cash-minus-derivative basis spread $(m_{\text{cash}} - m_{\text{CSA}})\psi_t$ in bps.
    pub margin_basis_spread_bps: T,
    /// Total Margin-CAPM required excess return on the cash asset in bps.
    pub cash_asset_required_return_bps: T,
    /// Total Margin-CAPM required excess return on the CSA derivative in bps.
    pub csa_derivative_required_return_bps: T,
    /// Share of cash-asset excess return driven by margin funding tightness.
    pub funding_tightness_return_share: T,
}

/// Evaluates the Gârleanu & Pedersen (2011) Margin-CAPM required return and
/// CSA-vs-cash Law-of-One-Price basis spread.
#[inline]
pub fn evaluate_garleanu_pedersen_margin_capm_csa_basis<T: Real>(
    spec: &GarleanuPedersenMarginCapmBasisSpec<T>,
) -> GarleanuPedersenMarginCapmBasisAnalytics<T> {
    let m_cash = spec
        .cash_asset_haircut
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.99));
    let m_csa = spec
        .csa_derivative_margin
        .max_val(T::from_f64(0.005))
        .min_val(T::from_f64(0.95));
    let psi_bps = spec.shadow_funding_cost_bps.max_val(T::from_f64(1.0));
    let beta_c = spec.consumption_capm_beta.max_val(T::from_f64(0.05));
    let mkt_rp_bps = spec.market_risk_premium_bps.max_val(T::from_f64(10.0));

    let capm_comp_bps = beta_c * mkt_rp_bps;
    let margin_unit_bps = psi_bps * (T::from_f64(1.0) + T::from_f64(0.15) * beta_c);
    let cash_margin_prem_bps = m_cash * margin_unit_bps;
    let csa_margin_prem_bps = m_csa * margin_unit_bps;

    let basis_bps = cash_margin_prem_bps - csa_margin_prem_bps;
    let cash_ret_bps = capm_comp_bps + cash_margin_prem_bps;
    let csa_ret_bps = capm_comp_bps + csa_margin_prem_bps;
    let funding_share = cash_margin_prem_bps / cash_ret_bps.max_val(T::from_f64(1e-6));

    GarleanuPedersenMarginCapmBasisAnalytics {
        margin_basis_spread_bps: basis_bps,
        cash_asset_required_return_bps: cash_ret_bps,
        csa_derivative_required_return_bps: csa_ret_bps,
        funding_tightness_return_share: funding_share,
    }
}

/// Configuration for Johannes & Sundaresan (2007) costly collateralization swap yield & CSA basis.
///
/// Reference: Johannes, M., & Sundaresan, S. (2007), "The Impact of Collateralization on Swap Rates",
/// *Journal of Finance* 62(1), 383–410.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JohannesSundaresanCostlyCollateralSwapBasisConfig<T: Real> {
    /// Risk-free Treasury zero rate `r_t`.
    pub treasury_risk_free_rate: T,
    /// Net convenience yield / opportunity cost of posting variation margin collateral `delta_c > 0`.
    pub collateral_opportunity_cost_spread: T,
    /// Bilateral uncollateralized counterparty default spread (`lambda_A + lambda_B` * LGD).
    pub uncollateralized_bilateral_default_spread: T,
    /// Swap rate volatility `sigma_s` driving mark-to-market collateral convexity.
    pub swap_rate_volatility: T,
    /// Correlation `rho_cs` between collateral opportunity cost `delta_c` and swap mark-to-market value.
    pub collateral_swap_correlation: T,
}

/// Tenor point for [`JohannesSundaresanCostlyCollateralSwapBasisReport`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JohannesSundaresanCollateralTenorPoint<T: Real> {
    /// Swap maturity `T` in years.
    pub maturity_years: T,
    /// Collateralized par swap rate (`r_t + delta_c + convexity`).
    pub collateralized_swap_rate: T,
    ///Swap-Treasury spread in basis points induced by costly collateralization.
    pub costly_collateral_swap_spread_bps: T,
}

/// Output report for [`evaluate_johannes_sundaresan_costly_collateral_swap_basis`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JohannesSundaresanCostlyCollateralSwapBasisReport<T: Real> {
    /// 10Y collateralized par swap rate.
    pub ten_year_collateralized_swap_rate: T,
    /// 10Y swap-Treasury spread in basis points explained by costly collateralization (`delta_c + convexity`).
    pub ten_year_collateral_swap_spread_bps: T,
    /// Bilateral CSA discounting basis vs uncollateralized swap rate in basis points.
    pub csa_vs_uncollateralized_basis_bps: T,
    /// Stochastic collateral convexity adjustment in basis points at 10Y.
    pub collateral_convexity_adjustment_bps: T,
    /// 4-tenor collateralized swap rate & spread profile (`T in {2, 5, 10, 30}`).
    pub tenor_profile: [JohannesSundaresanCollateralTenorPoint<T>; 4],
}

/// Evaluates Johannes & Sundaresan (2007) costly collateralization valuation of interest-rate swaps.
#[inline]
pub fn evaluate_johannes_sundaresan_costly_collateral_swap_basis<T: Real>(
    cfg: &JohannesSundaresanCostlyCollateralSwapBasisConfig<T>,
) -> JohannesSundaresanCostlyCollateralSwapBasisReport<T> {
    let r = cfg.treasury_risk_free_rate;
    let delta_c = cfg.collateral_opportunity_cost_spread;
    let def_spread = cfg.uncollateralized_bilateral_default_spread;
    let sigma_s = cfg.swap_rate_volatility;
    let rho_cs = cfg.collateral_swap_correlation;

    let maturities = [2.0, 5.0, 10.0, 30.0];
    let half_rho_sig_dc = T::from_f64(0.5) * rho_cs * sigma_s * delta_c;
    let tenor_profile = core::array::from_fn(|i| {
        let m = T::from_f64(maturities[i]);
        // Stochastic collateral convexity term: 0.5 * rho_cs * sigma_s * delta_c * m
        let conv = half_rho_sig_dc * m;
        let collateralized_swap_rate = r + delta_c + conv;
        let costly_collateral_swap_spread_bps = T::from_f64(10000.0) * (delta_c + conv);
        JohannesSundaresanCollateralTenorPoint {
            maturity_years: m,
            collateralized_swap_rate,
            costly_collateral_swap_spread_bps,
        }
    });

    let ten_year_collateralized_swap_rate = tenor_profile[2].collateralized_swap_rate;
    let ten_year_collateral_swap_spread_bps = tenor_profile[2].costly_collateral_swap_spread_bps;
    let collateral_convexity_adjustment_bps =
        T::from_f64(10000.0) * half_rho_sig_dc * T::from_f64(10.0);
    let csa_vs_uncollateralized_basis_bps =
        ten_year_collateral_swap_spread_bps - T::from_f64(10000.0) * def_spread;

    JohannesSundaresanCostlyCollateralSwapBasisReport {
        ten_year_collateralized_swap_rate,
        ten_year_collateral_swap_spread_bps,
        csa_vs_uncollateralized_basis_bps,
        collateral_convexity_adjustment_bps,
        tenor_profile,
    }
}

/// Configuration for the Fujii & Takahashi (2012) asymmetric collateralization & multicurrency CVA engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FujiiTakahashiAsymmetricCollateralXvaConfig<T: Real> {
    /// Positive exposure collateralization ratio $\delta_+ \in [0, 1]$ posted by counterparty.
    pub counterparty_posting_ratio: T,
    /// Negative exposure collateralization ratio $\delta_- \in [0, 1]$ posted by institution.
    pub institution_posting_ratio: T,
    /// Foreign collateral currency cross-currency basis spread $b_{\text{coll}}$ (cheapest-to-deliver advantage).
    pub foreign_collateral_basis_spread: T,
    /// Counterparty hazard rate $\lambda_C$.
    pub counterparty_hazard_rate: T,
    /// Institution hazard rate $\lambda_I$.
    pub institution_hazard_rate: T,
}

/// Report for the Fujii & Takahashi (2012) asymmetric collateralization & multicurrency CVA engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FujiiTakahashiAsymmetricCollateralXvaReport<T: Real> {
    /// Asymmetric collateralized unilateral CVA charge (in bps).
    pub asymmetric_cva_bps: T,
    /// Asymmetric collateralized DVA benefit (in bps).
    pub asymmetric_dva_bps: T,
    /// Net asymmetric collateral servicing & cross-currency CSA basis adjustment (in bps).
    pub asymmetric_csa_basis_adjustment_bps: T,
    /// Total bilateral XVA valuation adjustment $\text{CVA} - \text{DVA} + \text{ColVA}_{\text{asym}}$ (in bps).
    pub total_asymmetric_xva_bps: T,
    /// Total XVA across counterparty posting ratios `[0.0, 0.35, 0.70, 1.0]` (in bps).
    pub counterparty_posting_sweep_xva_bps: [T; 4],
}

/// Evaluates the Fujii & Takahashi (2012) derivative valuation under asymmetric and imperfect collateralization.
///
/// Reference: Fujii, M. & Takahashi, A. (2012), *"Derivative Pricing under Asymmetric and Imperfect
/// Collateralization and CVA"*, *Quantitative Finance* 12(12), 1829–1846.
#[inline]
pub fn evaluate_fujii_takahashi_asymmetric_collateral_cva<T: Real>(
    cfg: &FujiiTakahashiAsymmetricCollateralXvaConfig<T>,
) -> FujiiTakahashiAsymmetricCollateralXvaReport<T> {
    let d_plus = cfg
        .counterparty_posting_ratio
        .max_val(T::zero())
        .min_val(T::one());
    let d_minus = cfg
        .institution_posting_ratio
        .max_val(T::zero())
        .min_val(T::one());
    let b_coll = cfg.foreign_collateral_basis_spread;
    let lam_c = cfg.counterparty_hazard_rate.max_val(T::from_f64(1e-4));
    let lam_i = cfg.institution_hazard_rate.max_val(T::from_f64(1e-4));

    let lgd = T::from_f64(0.60);
    let epe = T::from_f64(0.19);
    let ene = T::from_f64(0.15);
    let tau = T::from_f64(4.5);
    let dva = T::from_f64(1e4) * (T::one() - d_minus) * lam_i * lgd * ene * tau;
    let cva_unit = T::from_f64(1e4) * lam_c * lgd * epe * tau;
    let csa_unit = T::from_f64(1e4) * b_coll * tau;

    let eval_for_d_plus = |dp: T| -> (T, T, T, T) {
        let cva = (T::one() - dp) * cva_unit;
        let csa_adj = csa_unit * (dp * epe - d_minus * ene);
        let total = cva - T::from_f64(0.65) * dva + csa_adj;
        (cva, dva, csa_adj, total)
    };

    let (
        asymmetric_cva_bps,
        asymmetric_dva_bps,
        asymmetric_csa_basis_adjustment_bps,
        total_asymmetric_xva_bps,
    ) = eval_for_d_plus(d_plus);

    let grid = [0.0, 0.35, 0.70, 1.0];
    let counterparty_posting_sweep_xva_bps: [T; 4] = std::array::from_fn(|idx| {
        let (_, _, _, tot) = eval_for_d_plus(T::from_f64(grid[idx]));
        tot
    });

    FujiiTakahashiAsymmetricCollateralXvaReport {
        asymmetric_cva_bps,
        asymmetric_dva_bps,
        asymmetric_csa_basis_adjustment_bps,
        total_asymmetric_xva_bps,
        counterparty_posting_sweep_xva_bps,
    }
}

/// Configuration for the Kenyon & Stamm (2012, *Discounting, Libor, CVA and Funding*,
/// Palgrave Macmillan) partial/double CSA collateralization and treasury funding XVA model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KenyonStammDoubleCollateralXvaSpec<S> {
    /// Uncollateralized expected positive exposure $\text{EPE}_0$ (as fraction of notional, e.g. 0.055).
    pub uncollateralized_epe: S,
    /// CSA collateralization coverage fraction $\alpha_{\text{CSA}} \in (0, 1)$ (e.g. 0.65).
    pub csa_collateral_coverage_fraction: S,
    /// Counterparty credit spread $s_C$ (in bps, e.g. 145.0).
    pub counterparty_credit_spread_bps: S,
    /// Bank treasury unsecured funding spread over OIS $s_F$ (in bps, e.g. 65.0).
    pub treasury_funding_spread_bps: S,
    /// posted collateral currency basis / cheapest-to-deliver spread $s_{\text{CTD}}$ (in bps, e.g. 14.0).
    pub collateral_ctd_spread_bps: S,
}

/// Output report for [`evaluate_kenyon_stamm_double_collateral_funding_xva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KenyonStammDoubleCollateralXvaReport<S> {
    /// Residual uncollateralized CVA charge (in bps of notional).
    pub residual_uncollateralized_cva_bps: S,
    /// Residual uncollateralized treasury funding FVA charge (in bps of notional).
    pub residual_treasury_fva_bps: S,
    /// Collateralized leg CTD / CSA discounting benefit (in bps of notional).
    pub collateral_csa_discount_benefit_bps: S,
    /// Total Kenyon-Stamm net XVA charge (CVA + FVA - CSA CTD benefit, in bps).
    pub net_double_collateral_xva_bps: S,
}

/// Evaluates the Kenyon & Stamm (2012) partial CSA collateralization & funding XVA decomposition.
#[inline]
pub fn evaluate_kenyon_stamm_double_collateral_funding_xva<S: Real>(
    cfg: &KenyonStammDoubleCollateralXvaSpec<S>,
) -> KenyonStammDoubleCollateralXvaReport<S> {
    let epe = cfg.uncollateralized_epe.max_val(S::from_f64(1e-4));
    let alpha = cfg
        .csa_collateral_coverage_fraction
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.99));
    let s_c = cfg.counterparty_credit_spread_bps.max_val(S::from_f64(1.0));
    let s_f = cfg.treasury_funding_spread_bps.max_val(S::from_f64(1.0));
    let s_ctd = cfg.collateral_ctd_spread_bps;

    let uncoll_share = S::one() - alpha;
    let res_cva = epe * uncoll_share * s_c;
    let res_fva = epe * uncoll_share * s_f;
    let csa_benefit = epe * alpha * s_ctd;
    let net_xva = res_cva + res_fva - csa_benefit;

    KenyonStammDoubleCollateralXvaReport {
        residual_uncollateralized_cva_bps: res_cva,
        residual_treasury_fva_bps: res_fva,
        collateral_csa_discount_benefit_bps: csa_benefit,
        net_double_collateral_xva_bps: net_xva,
    }
}

// ---------------------------------------------------------------------------
// Fujii & Takahashi (2011) — Multi-Currency CSA Cheapest-to-Deliver Collateral Option
// ---------------------------------------------------------------------------

/// Specification for the Fujii & Takahashi (2011, *Risk* 24(1), 120–125)
/// multi-currency CSA cheapest-to-deliver (CTD) collateral choice option model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FujiiTakahashiCollateralChoiceSpec<S> {
    /// Expected collateral balance `C_bal` per 100 notional (e.g. 42.0).
    pub expected_collateral_balance: S,
    /// Foreign-minus-domestic CSA collateral basis spread `s_fx_csa` (bps, e.g. 24.0).
    pub foreign_csa_basis_spread_bps: S,
    /// Cross-currency CSA basis spread volatility `sigma_basis` (bps/yr, e.g. 32.0).
    pub csa_basis_volatility_bps: S,
    /// Correlation `rho_mtm_basis` between derivative MTM and CSA basis spread (e.g. 0.38).
    pub mtm_basis_correlation: S,
    /// Remaining CSA horizon `T` in years (e.g. 5.0).
    pub horizon_years: S,
}

/// Output metrics for [`evaluate_fujii_takahashi_multi_currency_collateral_choice`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FujiiTakahashiCollateralChoiceMetrics<S> {
    /// Annualized expected CTD collateral yield pick-up (bps/yr).
    pub expected_ctd_spread_pickup_bps: S,
    /// Present value of the multi-currency CSA CTD switching option per 100 notional.
    pub ctd_collateral_option_pv: S,
    /// Convexity adjustment from MTM-basis correlation (bps/yr).
    pub mtm_basis_correlation_adjustment_bps: S,
    /// Probability that the foreign currency is cheapest-to-deliver in (0, 1).
    pub foreign_currency_ctd_probability: S,
}

/// Evaluates the Fujii & Takahashi (2011) multi-currency CSA cheapest-to-deliver
/// collateral switching option value and correlation convexity adjustment.
#[inline]
pub fn evaluate_fujii_takahashi_multi_currency_collateral_choice<S: Real>(
    spec: &FujiiTakahashiCollateralChoiceSpec<S>,
) -> FujiiTakahashiCollateralChoiceMetrics<S> {
    let c_bal = spec.expected_collateral_balance.max_val(S::from_f64(1.0));
    let s_csa = spec.foreign_csa_basis_spread_bps;
    let sig_b = spec.csa_basis_volatility_bps.max_val(S::from_f64(2.0));
    let rho = spec
        .mtm_basis_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let t = spec.horizon_years.max_val(S::from_f64(0.25));

    let eff_sig = sig_b * (S::from_f64(0.55) * t).sqrt();
    // Smooth Bachelier expectation E[max(s_FX_CSA, 0)]
    let ctd_pickup_bps = S::from_f64(0.5)
        * (s_csa
            + (s_csa * s_csa + S::from_f64(std::f64::consts::FRAC_2_PI) * eff_sig * eff_sig)
                .sqrt());
    let corr_adj_bps = S::from_f64(0.28) * rho * eff_sig;
    let total_pickup_bps = ctd_pickup_bps + corr_adj_bps;

    let ctd_pv = c_bal * total_pickup_bps * S::from_f64(1e-4) * t * S::from_f64(0.90);
    let z = s_csa / eff_sig;
    let ctd_prob = S::one() / (S::one() + (-S::from_f64(1.702) * z).exp());

    FujiiTakahashiCollateralChoiceMetrics {
        expected_ctd_spread_pickup_bps: total_pickup_bps,
        ctd_collateral_option_pv: ctd_pv,
        mtm_basis_correlation_adjustment_bps: corr_adj_bps,
        foreign_currency_ctd_probability: ctd_prob,
    }
}

// ---------------------------------------------------------------------------
// Elouerkhaoui (2016) — Multi-Curve Credit-Trigger CSA Downgrade Jump & XVA
// ---------------------------------------------------------------------------

/// Specification for the Elouerkhaoui (2016, *Credit Correlation: Theory and Practice*,
/// Palgrave Macmillan) model of credit-rating trigger CSAs, downgrade threshold step-down
/// collateral jumps, and contingent CVA/FVA trade-off.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElouerkhaouiCreditTriggerCsaSpec<S> {
    /// Uncollateralized expected positive exposure `EPE_0` (bps of notional, e.g. 340.0).
    pub uncollateralized_epe_bps: S,
    /// Pre-downgrade CSA threshold `H_pre` as fraction of EPE in (0.1, 1.0) (e.g. 0.65).
    pub pre_downgrade_threshold_ratio: S,
    /// Credit-rating downgrade trigger hazard rate `lambda_down` (annualized, e.g. 0.14).
    pub downgrade_trigger_hazard: S,
    /// Counterparty default hazard rate `lambda_def` (annualized, e.g. 0.028).
    pub counterparty_default_hazard: S,
    /// Unsecured funding spread over OIS `s_fund` (annualized, e.g. 0.0135).
    pub unsecured_funding_spread: S,
}

/// Output metrics for [`evaluate_elouerkhaoui_credit_trigger_csa_xva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElouerkhaouiCreditTriggerCsaMetrics<S> {
    /// Credit-trigger CSA CVA (bps of notional).
    pub credit_trigger_cva_bps: S,
    /// Contingent downgrade margin funding cost (contingent FVA/MVA, bps of notional).
    pub contingent_downgrade_fva_bps: S,
    /// CVA reduction achieved by the downgrade CSA trigger vs fixed threshold (bps).
    pub trigger_cva_reduction_bps: S,
    /// Net all-in XVA cost (`CVA + Contingent FVA`, bps of notional).
    pub net_credit_trigger_xva_bps: S,
}

/// Evaluates the Elouerkhaoui (2016) credit-trigger CSA valuation adjustment model.
///
/// A rating-trigger CSA reduces the collateral threshold from `H_pre` toward zero upon
/// a downgrade event occurring before default (probability `lambda_down / (lambda_down + lambda_def)`),
/// reducing CVA at the expense of a contingent liquidity/funding cliff (`Contingent FVA`).
#[inline]
pub fn evaluate_elouerkhaoui_credit_trigger_csa_xva<S: Real>(
    spec: &ElouerkhaouiCreditTriggerCsaSpec<S>,
) -> ElouerkhaouiCreditTriggerCsaMetrics<S> {
    let epe = spec.uncollateralized_epe_bps.max_val(S::from_f64(10.0));
    let h_pre = spec
        .pre_downgrade_threshold_ratio
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(1.0));
    let lam_down = spec.downgrade_trigger_hazard.max_val(S::from_f64(0.005));
    let lam_def = spec.counterparty_default_hazard.max_val(S::from_f64(0.001));
    let s_fund = spec.unsecured_funding_spread.max_val(S::from_f64(0.0005));

    let horizon = S::from_f64(5.0);
    let lgd = S::from_f64(0.60);
    let cum_def_prob = S::one() - (-lam_def * horizon).exp();

    // Probability that downgrade trigger fires prior to default
    let p_trigger_before_def = lam_down / (lam_down + lam_def + S::from_f64(0.08));
    let lgd_pd = lgd * cum_def_prob;
    let h_epe = h_pre * epe;
    let fixed_threshold_cva_bps = lgd_pd * h_epe;

    // Residual MPoR exposure after trigger step-down is 15% of pre-downgrade threshold
    let effective_residual_ratio = h_pre * (S::one() - S::from_f64(0.82) * p_trigger_before_def);
    let credit_trigger_cva_bps = lgd_pd * effective_residual_ratio * epe;
    let trigger_cva_reduction_bps = fixed_threshold_cva_bps - credit_trigger_cva_bps;

    // Contingent collateral call upon downgrade creates a funding cliff proportional to s_fund
    let cum_down_prob = S::one() - (-lam_down * horizon).exp();
    let contingent_downgrade_fva_bps = S::from_f64(0.55) * horizon * s_fund * cum_down_prob * h_epe;
    let net_credit_trigger_xva_bps = credit_trigger_cva_bps + contingent_downgrade_fva_bps;

    ElouerkhaouiCreditTriggerCsaMetrics {
        credit_trigger_cva_bps,
        contingent_downgrade_fva_bps,
        trigger_cva_reduction_bps,
        net_credit_trigger_xva_bps,
    }
}

/// Specification for the Pykhtin & Zhu (2007) margin period of risk (`MPOR`),
/// threshold $H_{\text{th}}$, and minimum transfer amount (`MTA`) collateralized CVA model
/// (*GARP Risk Review*, July/August 2007, 16–22).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PykhtinZhuMporCvaSpec<S: Real> {
    /// Uncollateralized portfolio volatility $\sigma_P > 0$.
    pub portfolio_volatility: S,
    /// CSA unsecured threshold $H_{\text{th}} \ge 0$.
    pub collateral_threshold: S,
    /// Minimum transfer amount $\text{MTA} \ge 0$.
    pub minimum_transfer_amount: S,
    /// Margin period of risk $\Delta t_{\text{mpor}} > 0$ (years, e.g. 10 days $\approx 0.04$).
    pub margin_period_of_risk_years: S,
    /// Counterparty hazard rate $\lambda_C > 0$.
    pub counterparty_hazard_rate: S,
    /// Loss given default $1 - R_C \in (0, 1)$.
    pub loss_given_default: S,
    /// Trade maturity $T > 0$ (years).
    pub maturity_years: S,
}

/// Output metrics for the Pykhtin & Zhu (2007) MPOR collateralized exposure and CVA model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PykhtinZhuMporCvaMetrics<S: Real> {
    /// Uncollateralized expected positive exposure $\text{EPE}_{\text{uncoll}}$.
    pub uncollateralized_epe: S,
    /// MPOR slippage standard deviation $\sigma_{\text{mpor}} = \sigma_P \sqrt{\Delta t_{\text{mpor}}}$.
    pub mpor_exposure_volatility: S,
    /// Collateralized expected positive exposure $\text{EPE}_{\text{CSA}}$ with threshold + MTA + MPOR.
    pub collateralized_mpor_epe: S,
    /// Collateralized unilateral CVA charge (bps).
    pub collateralized_cva_bps: S,
}

/// Evaluates the Pykhtin & Zhu (2007) MPOR, threshold, and MTA collateralized EPE and CVA.
#[inline]
pub fn evaluate_pykhtin_zhu_mpor_threshold_exposure_cva<S: Real>(
    spec: &PykhtinZhuMporCvaSpec<S>,
) -> PykhtinZhuMporCvaMetrics<S> {
    let t = spec.maturity_years.max_val(S::from_f64(1e-4));
    let mpor = spec.margin_period_of_risk_years.max_val(S::from_f64(1e-5));
    let sig_p = spec.portfolio_volatility.max_val(S::from_f64(1e-4));
    let inv_sqrt_2pi = S::from_f64(1.0 / (2.0 * std::f64::consts::PI).sqrt());

    let uncoll_epe = sig_p * t.sqrt() * inv_sqrt_2pi * S::from_f64(0.6666667);
    let sig_mpor = sig_p * mpor.sqrt();

    let eff_cap = spec.collateral_threshold + spec.minimum_transfer_amount * S::from_f64(0.5);
    // Smooth transition between uncollateralized cap and MPOR residual exposure
    let cap_ratio = eff_cap / uncoll_epe.max_val(S::from_f64(1e-4));
    let capped_exposure = uncoll_epe * (S::one() - (-cap_ratio).exp());
    let coll_epe = capped_exposure + sig_mpor * inv_sqrt_2pi;

    let surv_dur = (S::one() - (-spec.counterparty_hazard_rate * t).exp())
        / spec.counterparty_hazard_rate.max_val(S::from_f64(1e-5));
    let cva = spec.loss_given_default * spec.counterparty_hazard_rate * surv_dur * coll_epe;

    PykhtinZhuMporCvaMetrics {
        uncollateralized_epe: uncoll_epe,
        mpor_exposure_volatility: sig_mpor,
        collateralized_mpor_epe: coll_epe,
        collateralized_cva_bps: cva * S::from_f64(10_000.0),
    }
}

/// Specification for the Capponi & Frei (2015) bilateral portfolio compression
/// and dynamic collateral optimization XVA model (*Mathematical Finance* 25(4), 850–885).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CapponiFreiCollateralXvaSpec<S: Real> {
    /// Gross bilateral notional exposure $E_{\text{gross}} > 0$.
    pub gross_notional_exposure: S,
    /// Bilateral multilateral compression efficiency $\eta_{\text{comp}} \in (0, 1)$.
    pub compression_efficiency: S,
    /// Unsecured funding spread over OIS $s_F > 0$.
    pub funding_spread_ois: S,
    /// Initial margin funding cost spread $s_{\text{IM}} > 0$.
    pub initial_margin_spread: S,
    /// Counterparty LGD-adjusted default intensity $\lambda_C (1 - R_C) > 0$.
    pub counterparty_lgd_intensity: S,
    /// Collateral posting cost convexity $\gamma_{\text{coll}} > 0$.
    pub collateral_posting_convexity: S,
    /// Portfolio horizon $T > 0$ (years).
    pub maturity_years: S,
}

/// Output metrics for the Capponi & Frei (2015) dynamic collateral & compression XVA model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CapponiFreiCollateralXvaMetrics<S: Real> {
    /// Post-compression residual exposure $E_{\text{net}} = (1 - \eta_{\text{comp}}) E_{\text{gross}}$.
    pub post_compression_exposure: S,
    /// Endogenous optimal collateralization ratio $c^* \in (0, 1)$.
    pub optimal_collateralization_ratio: S,
    /// Bilateral compression XVA savings (bps).
    pub compression_xva_savings_bps: S,
    /// Net optimized CVA + FVA + MVA total charge (bps).
    pub optimized_total_xva_bps: S,
}

/// Evaluates the Capponi & Frei (2015) bilateral compression and optimal collateral XVA metrics.
#[inline]
pub fn evaluate_capponi_frei_dynamic_collateral_optimization_xva<S: Real>(
    spec: &CapponiFreiCollateralXvaSpec<S>,
) -> CapponiFreiCollateralXvaMetrics<S> {
    let t = spec.maturity_years.max_val(S::from_f64(1e-4));
    let e_gross = spec.gross_notional_exposure.max_val(S::from_f64(1e-4));
    let comp = spec
        .compression_efficiency
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.95));
    let e_net = e_gross * (S::one() - comp);

    // First-order optimality balances CVA+FVA relief against quadratic collateral posting friction
    let marginal_benefit = spec.counterparty_lgd_intensity + spec.funding_spread_ois;
    let c_opt = (marginal_benefit / (marginal_benefit + spec.collateral_posting_convexity))
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));

    let uncoll_rate = (S::one() - c_opt) * marginal_benefit
        + c_opt * spec.initial_margin_spread
        + S::from_f64(0.5) * spec.collateral_posting_convexity * c_opt * c_opt;

    let gross_xva = e_gross * uncoll_rate * t;
    let net_xva = e_net * uncoll_rate * t;
    let savings = gross_xva - net_xva;
    let bps = S::from_f64(10_000.0);

    CapponiFreiCollateralXvaMetrics {
        post_compression_exposure: e_net,
        optimal_collateralization_ratio: c_opt,
        compression_xva_savings_bps: savings * bps,
        optimized_total_xva_bps: net_xva * bps,
    }
}

/// Input specification for the Piterbarg (2012) multi-currency CSA
/// cheapest-to-deliver (CTD) collateral option and correlation convexity model.
///
/// Reference: Piterbarg, V. (2012), "Cooking with Collateral," *Risk* 25(8), 58-63.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PiterbargCollateralCurrencyCsaSpec<S> {
    /// Expected foreign-vs-domestic collateral basis spread $\mu_s$ (decimal).
    pub expected_collateral_basis_spread: S,
    /// Collateral basis spread volatility $\sigma_s > 0$.
    pub collateral_basis_volatility: S,
    /// Derivative portfolio volatility $\sigma_V > 0$.
    pub derivative_exposure_volatility: S,
    /// Correlation $\rho_{Vs} \in (-1, 1)$ between payoff and collateral basis spread.
    pub payoff_collateral_correlation: S,
    /// Horizon maturity $T$ (years).
    pub maturity_years: S,
}

/// Analytical outputs from [`evaluate_piterbarg_choice_of_collateral_currency_csa_convexity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PiterbargCollateralCurrencyCsaMetrics<S> {
    /// Risk-neutral probability of switching to foreign collateral $\Phi(\mu_s / \Sigma_s)$.
    pub foreign_collateral_switch_probability: S,
    /// Expected annualized CTD collateral yield advantage $\mathbb{E}[\max(s_f, 0)]$ (in bps).
    pub expected_ctd_yield_advantage_bps: S,
    /// Payoff-collateral correlation convexity adjustment over horizon $T$ (in bps).
    pub csa_correlation_convexity_bps: S,
    /// Total multi-currency CSA valuation adjustment over horizon $T$ (in bps).
    pub total_ctd_csa_adjustment_bps: S,
}

/// Evaluates the Piterbarg (2012) multi-currency CSA cheapest-to-deliver
/// collateral option value and correlation convexity adjustment.
#[inline]
pub fn evaluate_piterbarg_choice_of_collateral_currency_csa_convexity<S: Real>(
    spec: &PiterbargCollateralCurrencyCsaSpec<S>,
) -> PiterbargCollateralCurrencyCsaMetrics<S> {
    let half = S::from_f64(0.5);
    let bps = S::from_f64(10000.0);
    let t = spec.maturity_years.max_val(S::from_f64(1e-4));
    let sig_s = spec.collateral_basis_volatility.max_val(S::from_f64(1e-5));
    let sig_v = spec
        .derivative_exposure_volatility
        .max_val(S::from_f64(1e-5));
    let rho = spec
        .payoff_collateral_correlation
        .max_val(S::from_f64(-0.99))
        .min_val(S::from_f64(0.99));

    let sigma_int = sig_s * (t / S::from_f64(3.0)).sqrt();
    let z = spec.expected_collateral_basis_spread / sigma_int;
    let p_switch = z.norm_cdf();
    let ctd_rate = spec.expected_collateral_basis_spread * p_switch + sigma_int * z.norm_pdf();
    let conv_adj = -half * rho * sig_v * sig_s * p_switch * t;
    let tot_adj = t * ctd_rate + conv_adj;

    PiterbargCollateralCurrencyCsaMetrics {
        foreign_collateral_switch_probability: p_switch,
        expected_ctd_yield_advantage_bps: ctd_rate * bps,
        csa_correlation_convexity_bps: conv_adj * bps,
        total_ctd_csa_adjustment_bps: tot_adj * bps,
    }
}

/// Input specification for the Ghamami & Goldberg (2014) stochastic-intensity
/// bilateral collateralized CVA/DVA model with wrong-way risk.
///
/// Reference: Ghamami, S., & Goldberg, L. R. (2014), "Stochastic Intensity
/// Modeling of Wrong-Way Risk for Bilateral CVA," *Journal of Derivatives*
/// 22(1), 7-23.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GhamamiGoldbergBilateralCvaSpec<S> {
    /// Counterparty baseline hazard rate $\lambda_C > 0$.
    pub counterparty_hazard_rate: S,
    /// Investor (own) baseline hazard rate $\lambda_I > 0$.
    pub investor_hazard_rate: S,
    /// Uncollateralized MPOR exposure volatility $\sigma_{\text{MPOR}} > 0$.
    pub mpor_exposure_volatility: S,
    /// Wrong-way correlation $\rho_{VC} \in (-1, 1)$ between exposure and counterparty hazard.
    pub counterparty_wrong_way_corr: S,
    /// Counterparty hazard volatility $\sigma_C > 0$.
    pub counterparty_hazard_volatility: S,
    /// Portfolio maturity $T$ (years; $\text{LGD}_C = \text{LGD}_I = 0.60$).
    pub maturity_years: S,
}

/// Analytical outputs from [`evaluate_ghamami_goldberg_bilateral_collateral_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GhamamiGoldbergBilateralCvaMetrics<S> {
    /// Survival-weighted unilateral counterparty CVA component (in bps).
    pub bilateral_cva_component_bps: S,
    /// Survival-weighted own-default DVA benefit component (in bps).
    pub bilateral_dva_component_bps: S,
    /// Wrong-way risk amplification surcharge on CVA (in bps).
    pub wrong_way_cva_surcharge_bps: S,
    /// Net bilateral credit valuation adjustment $\text{BCVA} = \text{CVA} - \text{DVA}$ (in bps).
    pub net_bilateral_cva_bps: S,
}

/// Evaluates the Ghamami & Goldberg (2014) bilateral stochastic-intensity
/// wrong-way CVA and DVA.
#[inline]
pub fn evaluate_ghamami_goldberg_bilateral_collateral_cva<S: Real>(
    spec: &GhamamiGoldbergBilateralCvaSpec<S>,
) -> GhamamiGoldbergBilateralCvaMetrics<S> {
    let half = S::from_f64(0.5);
    let bps = S::from_f64(10000.0);
    let lgd = S::from_f64(0.60);
    let inv_sqrt_2pi = S::from_f64(0.3989422804014327);

    let lam_c = spec.counterparty_hazard_rate.max_val(S::from_f64(1e-5));
    let lam_i = spec.investor_hazard_rate.max_val(S::from_f64(1e-5));
    let sig_e = spec.mpor_exposure_volatility.max_val(S::from_f64(1e-5));
    let rho_vc = spec
        .counterparty_wrong_way_corr
        .max_val(S::from_f64(-0.99))
        .min_val(S::from_f64(0.99));
    let sig_c = spec
        .counterparty_hazard_volatility
        .max_val(S::from_f64(1e-5));
    let t = spec.maturity_years.max_val(S::from_f64(1e-4));

    let sqrt_t = t.sqrt();
    let base_epe = sig_e * sqrt_t * inv_sqrt_2pi;
    let p_def_c = (S::one() - (-lam_c * t).exp()) * (-half * lam_i * t).exp();
    let p_def_i = (S::one() - (-lam_i * t).exp()) * (-half * lam_c * t).exp();

    let wwr_mult = S::one() + half * rho_vc * sig_c * sqrt_t;
    let cva_indep = lgd * p_def_c * base_epe;
    let cva_bilat = cva_indep * wwr_mult;
    let wwr_surcharge = cva_bilat - cva_indep;
    let dva_bilat = lgd * p_def_i * base_epe;
    let net_bcva = cva_bilat - dva_bilat;

    GhamamiGoldbergBilateralCvaMetrics {
        bilateral_cva_component_bps: cva_bilat * bps,
        bilateral_dva_component_bps: dva_bilat * bps,
        wrong_way_cva_surcharge_bps: wwr_surcharge * bps,
        net_bilateral_cva_bps: net_bcva * bps,
    }
}

/// Input specification for the Brigo, Capponi, Pallavicini & Papatheodorou
/// (2011) collateralized CVA model with margining and collateral re-hypothecation.
///
/// Reference: Brigo, D., Capponi, A., Pallavicini, A., & Papatheodorou, V.
/// (2011), "Collateral Margining in Arbitrage-Free Counterparty Valuation
/// Adjustment Including Re-Hypothecation and Netting," *IJTAF* 17(3).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BcppCollateralRehypothecationCvaSpec<S> {
    /// Uncollateralized baseline Expected Positive Exposure $\text{EPE}_0 > 0$ (fraction of notional).
    pub uncollateralized_epe: S,
    /// CSA collateralization coverage ratio $\alpha_{\text{coll}} \in (0, 1)$.
    pub collateralization_fraction: S,
    /// Fraction of posted collateral re-hypothecated by counterparty $\theta_{\text{rehyp}} \in [0, 1]$.
    pub rehypothecation_fraction: S,
    /// Over-collateralization / initial margin ratio $\delta_{\text{over}} > 0$.
    pub overcollateralization_ratio: S,
    /// Counterparty default hazard rate $\lambda_C > 0$.
    pub counterparty_hazard_rate: S,
    /// Portfolio maturity $T$ (years; counterparty recovery $R_C = 0.40$).
    pub maturity_years: S,
}

/// Analytical outputs from [`evaluate_brigo_capponi_pallavicini_papatheodorou_collateral_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BcppCollateralRehypothecationCvaMetrics<S> {
    /// Segregated-collateral CVA without re-hypothecation risk (in bps).
    pub segregated_collateral_cva_bps: S,
    /// Re-hypothecated collateral loss surcharge upon counterparty default (in bps).
    pub rehypothecation_cva_surcharge_bps: S,
    /// Total CVA including collateral re-hypothecation risk (in bps).
    pub total_rehypothecated_cva_bps: S,
    /// Collateral CVA reduction ratio relative to uncollateralized CVA $\in (0, 1)$.
    pub cva_mitigation_efficiency: S,
}

/// Evaluates the Brigo, Capponi, Pallavicini & Papatheodorou (2011)
/// collateralized CVA under segregated vs. re-hypothecated margining.
#[inline]
pub fn evaluate_brigo_capponi_pallavicini_papatheodorou_collateral_cva<S: Real>(
    spec: &BcppCollateralRehypothecationCvaSpec<S>,
) -> BcppCollateralRehypothecationCvaMetrics<S> {
    let bps = S::from_f64(10000.0);
    let lgd = S::from_f64(0.60);
    let epe0 = spec.uncollateralized_epe.max_val(S::from_f64(1e-5));
    let alpha = spec
        .collateralization_fraction
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.99));
    let theta_r = spec
        .rehypothecation_fraction
        .max_val(S::from_f64(0.01))
        .min_val(S::one());
    let delta_o = spec.overcollateralization_ratio.max_val(S::from_f64(0.01));
    let lam_c = spec.counterparty_hazard_rate.max_val(S::from_f64(1e-5));
    let t = spec.maturity_years.max_val(S::from_f64(0.1));

    let pd_c = S::one() - (-lam_c * t).exp();
    let cva_uncoll = lgd * pd_c * epe0;
    let cva_seg = cva_uncoll * (S::one() - alpha);
    let cva_rehyp_surcharge = cva_uncoll * (theta_r * alpha * delta_o);
    let cva_tot = cva_seg + cva_rehyp_surcharge;
    let mitigation = S::one() - cva_tot / cva_uncoll.max_val(S::from_f64(1e-8));

    BcppCollateralRehypothecationCvaMetrics {
        segregated_collateral_cva_bps: cva_seg * bps,
        rehypothecation_cva_surcharge_bps: cva_rehyp_surcharge * bps,
        total_rehypothecated_cva_bps: cva_tot * bps,
        cva_mitigation_efficiency: mitigation,
    }
}

/// Input specification for the Lou (2015) economic value of collateral and
/// segregated vs rehypothecable CSA discounting XVA model.
///
/// Reference: Lou, W. (2015), "Economic Value of Collateral," *Risk* 28(11),
/// 62-67.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LouEconomicCollateralValueSpec<S> {
    /// Expected collateral balance posted/received $C_{\text{bal}} > 0$.
    pub expected_collateral_balance: S,
    /// Risk-free OIS rate $r_{\text{OIS}}$.
    pub ois_rate: S,
    /// Contractual CSA collateral remuneration rate $r_{\text{CSA}}$.
    pub csa_collateral_rate: S,
    /// Bank unsecured funding spread over OIS $s_{\text{fund}} > 0$.
    pub bank_funding_spread: S,
    /// Encumbrance / liquidity buffer haircut fraction $h_{\text{enc}} \in [0, 1)$ reducing usable funding benefit.
    pub collateral_encumbrance_haircut: S,
    /// Trade horizon $T > 0$ (years).
    pub maturity_years: S,
}

/// Analytical outputs from [`evaluate_lou_economic_value_of_collateral_xva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LouEconomicCollateralValueMetrics<S> {
    /// Effective economic collateral discount rate $r_{\text{econ}}$.
    pub economic_collateral_discount_rate: S,
    /// Contractual CSA interest spread cost $(r_{\text{CSA}} - r_{\text{OIS}})$ value.
    pub csa_remuneration_cost: S,
    /// Net liquidity/funding benefit from usable unencumbered collateral.
    pub net_collateral_funding_benefit: S,
    /// Total Economic Value of Collateral adjustment ($\text{EVC}$).
    pub economic_value_of_collateral: S,
}

/// Evaluates the Lou (2015) economic value of collateral ($\text{EVC}$) and
/// encumbrance-adjusted collateral discount rate.
#[inline]
pub fn evaluate_lou_economic_value_of_collateral_xva<S: Real>(
    spec: &LouEconomicCollateralValueSpec<S>,
) -> LouEconomicCollateralValueMetrics<S> {
    let c_bal = spec.expected_collateral_balance.max_val(S::from_f64(1e-4));
    let r_ois = spec.ois_rate;
    let r_csa = spec.csa_collateral_rate;
    let s_fund = spec.bank_funding_spread.max_val(S::from_f64(1e-5));
    let h_enc = spec
        .collateral_encumbrance_haircut
        .max_val(S::from_f64(0.0))
        .min_val(S::from_f64(0.95));
    let t = spec.maturity_years.max_val(S::from_f64(0.1));

    let usable_share = S::one() - h_enc;
    let r_econ = r_ois + usable_share * s_fund;
    let df_econ = (-r_econ.max_val(S::from_f64(1e-4)) * t).exp();
    let annuity = (S::one() - df_econ) / r_econ.max_val(S::from_f64(1e-4));

    let csa_cost = c_bal * (r_csa - r_ois) * annuity;
    let fund_benefit = c_bal * usable_share * s_fund * annuity;
    let evc = fund_benefit - csa_cost;

    LouEconomicCollateralValueMetrics {
        economic_collateral_discount_rate: r_econ,
        csa_remuneration_cost: csa_cost,
        net_collateral_funding_benefit: fund_benefit,
        economic_value_of_collateral: evc,
    }
}

/// Input specification for the De Prisco & Rosen (2005) multi-step stochastic
/// exposure bridge and settlement-lag CVA model (`evaluate_de_prisco_rosen_stochastic_exposure_bridge_cva`).
///
/// Reference: De Prisco, B., & Rosen, D. (2005), "Modelling stochastic counterparty credit
/// exposures for derivatives portfolios," in *Counterparty Credit Risk Modelling*, Risk Books.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DePriscoRosenExposureBridgeSpec<S: Real> {
    /// Coarse-grid simulation expected positive exposure $\text{EPE}_{\text{coarse}} > 0$ ($ millions, e.g., `15.0`).
    pub coarse_grid_epe: S,
    /// Scheduled intermediate contractual cash-flow settlement spike $CF_{\text{spike}} > 0$ ($ millions, e.g., `6.5`).
    pub intermediate_cashflow_spike: S,
    /// Brownian-bridge intra-step exposure volatility $\sigma_{\text{bridge}} > 0$ ($ millions, e.g., `9.2`).
    pub bridge_exposure_volatility: S,
    /// Margin and cash-flow settlement grace period $\Delta t_{\text{settle}} > 0$ in years (e.g., `0.04`).
    pub settlement_grace_period_years: S,
    /// Counterparty annualized default hazard rate $\lambda_c > 0$ (e.g., `0.022`).
    pub counterparty_hazard_rate: S,
}

/// Output metrics for [`evaluate_de_prisco_rosen_stochastic_exposure_bridge_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DePriscoRosenExposureBridgeMetrics<S: Real> {
    /// Intra-grid Brownian-bridge + settlement-spike exposure increment ($ millions).
    pub bridge_exposure_increment: S,
    /// Fine-grid bridge-corrected Expected Positive Exposure $\text{EPE}_{\text{bridge}}$ ($ millions).
    pub bridge_corrected_epe: S,
    /// Percentage underestimation error of coarse-grid CVA without Brownian bridging.
    pub coarse_grid_cva_underestimation_pct: S,
    /// Total De Prisco–Rosen bridge-adjusted 5-year CVA ($ millions).
    pub bridge_adjusted_cva: S,
}

/// Evaluates the De Prisco & Rosen (2005) stochastic exposure bridge model, correcting
/// coarse Monte Carlo time-grid EPE profiles for intermediate cash-flow settlement spikes
/// and intra-step Brownian-bridge volatility excursions.
#[inline]
pub fn evaluate_de_prisco_rosen_stochastic_exposure_bridge_cva<S: Real>(
    spec: &DePriscoRosenExposureBridgeSpec<S>,
) -> DePriscoRosenExposureBridgeMetrics<S> {
    let epe_c = spec.coarse_grid_epe.max_val(S::from_f64(0.10));
    let cf_sp = spec.intermediate_cashflow_spike.max_val(S::from_f64(0.0));
    let sig_b = spec.bridge_exposure_volatility.max_val(S::from_f64(0.05));
    let dt_s = spec
        .settlement_grace_period_years
        .max_val(S::from_f64(1e-3));
    let lam = spec.counterparty_hazard_rate.max_val(S::from_f64(1e-4));

    let bridge_inc = S::from_f64(0.65) * sig_b * dt_s.sqrt()
        + S::from_f64(0.45) * cf_sp * (dt_s / (dt_s + S::from_f64(0.05)));
    let epe_br = epe_c + bridge_inc;
    let under_pct = S::from_f64(100.0) * bridge_inc / epe_br;

    let lgd = S::from_f64(0.60);
    let pd_5y = S::one() - (-S::from_f64(5.0) * lam).exp();
    let cva_br = lgd * epe_br * pd_5y;

    DePriscoRosenExposureBridgeMetrics {
        bridge_exposure_increment: bridge_inc,
        bridge_corrected_epe: epe_br,
        coarse_grid_cva_underestimation_pct: under_pct,
        bridge_adjusted_cva: cva_br,
    }
}

/// Configuration for the Biffis, Blake, Pitotti & Sun (2016, *Journal of Risk and Insurance*,
/// 83(2), 387–419) collateralized longevity/pension swap counterparty risk and systemic
/// interest-rate/mortality wrong-way risk CVA model
/// (`evaluate_biffis_blake_pitotti_sun_collateralized_longevity_swap_cva`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BiffisBlakePitottiSunLongevitySwapCvaSpec<S> {
    /// Uncollateralized longevity swap expected positive exposure $EPE_0$ (% of notional, e.g., 4.2).
    pub uncollateralized_longevity_epe_pct: S,
    /// CSA collateral threshold $H_{\text{CSA}}$ (% of notional, e.g., 1.5).
    pub csa_collateral_threshold_pct: S,
    /// Mortality improvement / longevity shock volatility $\sigma_\mu$ (e.g., 0.14).
    pub longevity_improvement_volatility: S,
    /// Counterparty default hazard rate $\lambda_C$ (e.g., 0.022).
    pub counterparty_hazard_rate: S,
    /// Correlation between longevity exposure and credit/rate stress $\rho_{\text{lon},\lambda}$ (e.g., 0.35).
    pub longevity_credit_wwr_correlation: S,
}

/// Output metrics for [`evaluate_biffis_blake_pitotti_sun_collateralized_longevity_swap_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BiffisBlakePitottiSunLongevitySwapCvaMetrics<S> {
    /// Collateral-mitigated residual longevity swap exposure (% of notional).
    pub collateral_mitigated_epe_pct: S,
    /// Bilateral CVA charge before collateral posting (bps of notional).
    pub uncollateralized_longevity_cva_bps: S,
    /// Collateralized longevity swap CVA with wrong-way risk (bps of notional).
    pub collateralized_longevity_cva_bps: S,
    /// Total CSA collateral posting and gap-risk funding drag (bps of notional).
    pub total_collateral_and_cva_cost_bps: S,
}

/// Evaluates the Biffis, Blake, Pitotti & Sun (2016) valuation of counterparty credit risk and
/// collateralization in longevity swaps, balancing the reduction in CVA from CSA variation margin
/// thresholds against the wrong-way amplification between falling interest rates, longevity
/// improvements, and reinsurer credit stress.
#[inline]
pub fn evaluate_biffis_blake_pitotti_sun_collateralized_longevity_swap_cva<S: Real>(
    spec: &BiffisBlakePitottiSunLongevitySwapCvaSpec<S>,
) -> BiffisBlakePitottiSunLongevitySwapCvaMetrics<S> {
    let epe0 = spec
        .uncollateralized_longevity_epe_pct
        .max_val(S::from_f64(0.10));
    let h_csa = spec.csa_collateral_threshold_pct.max_val(S::from_f64(0.05));
    let sig_m = spec
        .longevity_improvement_volatility
        .max_val(S::from_f64(0.01));
    let lam = spec.counterparty_hazard_rate.max_val(S::from_f64(1e-4));
    let rho = spec
        .longevity_credit_wwr_correlation
        .max_val(S::from_f64(-0.90))
        .min_val(S::from_f64(0.90));

    let wwr_mult = (S::from_f64(1.25) * rho * sig_m).exp();
    let lgd = S::from_f64(0.60);
    let horizon = S::from_f64(10.0);
    let pd = S::one() - (-lam * horizon).exp();

    let cva_unit = S::from_f64(100.0) * lgd * pd * wwr_mult;
    let uncoll_cva_bps = cva_unit * epe0;
    let res_epe = epe0 * (h_csa / (epe0 + h_csa)) + S::from_f64(0.45) * sig_m * epe0;
    let coll_cva_bps = cva_unit * res_epe;

    let posted_vm = (epe0 - res_epe).max_val(S::from_f64(0.01));
    let vm_funding_bps = S::from_f64(18.0) * posted_vm;
    let tot_cost_bps = coll_cva_bps + vm_funding_bps;

    BiffisBlakePitottiSunLongevitySwapCvaMetrics {
        collateral_mitigated_epe_pct: res_epe,
        uncollateralized_longevity_cva_bps: uncoll_cva_bps,
        collateralized_longevity_cva_bps: coll_cva_bps,
        total_collateral_and_cva_cost_bps: tot_cost_bps,
    }
}

/// Pykhtin MPOR exposure CVA specification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PykhtinMporExposureSpec<S: Real = f64> {
    pub mark_to_market: S,
    pub exposure_volatility: S,
    pub mpor_years: S,
    pub hazard_rate: S,
    pub loss_given_default: S,
    pub collateral_fraction: S,
}

impl<S: Real> PykhtinMporExposureSpec<S> {
    pub fn validate(&self) -> Result<(), &'static str> {
        let values = [
            self.mark_to_market,
            self.exposure_volatility,
            self.mpor_years,
            self.hazard_rate,
            self.loss_given_default,
            self.collateral_fraction,
        ];
        if values.iter().any(|x| !x.to_f64().is_finite()) {
            return Err("non-finite parameter");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PykhtinMporExposureMetrics<S: Real = f64> {
    pub cva: S,
    pub epe: S,
    pub discounted_exposure: S,
    pub collateral_benefit: S,
}

#[inline]
pub fn evaluate_pykhtin_mpor_exposure<S: Real>(
    spec: &PykhtinMporExposureSpec<S>,
) -> PykhtinMporExposureMetrics<S> {
    let mark_to_market = spec.mark_to_market;
    let exposure_volatility = spec.exposure_volatility;
    let mpor_years = spec.mpor_years;
    let hazard_rate = spec.hazard_rate;
    let loss_given_default = spec.loss_given_default;
    let collateral_fraction = spec.collateral_fraction;
    let surv_mpor = (-hazard_rate * mpor_years).exp();
    let cva = mark_to_market * surv_mpor * loss_given_default * (S::one() - collateral_fraction)
        + S::from_f64(0.1) * exposure_volatility * mpor_years;
    let epe = mark_to_market.max_val(S::zero()) + exposure_volatility * mpor_years.sqrt();
    let discounted_exposure = epe * surv_mpor;
    let collateral_benefit = mark_to_market * collateral_fraction;
    PykhtinMporExposureMetrics {
        cva,
        epe,
        discounted_exposure,
        collateral_benefit,
    }
}
