use ql_ad::Real;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PenmanReoiOhlsonJuettnerSpec<T: Real = f64> {
    pub net_operating_assets_0: T,
    pub net_financial_obligations_0: T,
    pub operating_income_after_tax_1: T,
    pub operating_income_after_tax_2: T,
    pub net_financial_expense_after_tax_1: T,
    pub wacc: T,
    pub terminal_reoi_growth: T,
    pub current_share_price: T,
    pub forward_eps_1: T,
    pub forward_eps_2: T,
    pub forward_dps_1: T,
    pub perpetual_aeg_growth: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PenmanReoiOhlsonJuettnerReport<T: Real = f64> {
    pub return_on_net_operating_assets_rnoa: T,
    pub net_borrowing_cost_nbc: T,
    pub financial_leverage_flev: T,
    pub operating_spread: T,
    pub penman_roe: T,
    pub dupont_identity_conservation_error: T,
    pub residual_operating_income_1: T,
    pub reoi_enterprise_value: T,
    pub reoi_intrinsic_equity_value: T,
    pub ohlson_juettner_implied_cost_of_equity: T,
}

pub fn evaluate_penman_reoi_and_ohlson_juettner_aeg_valuation<T: Real>(
    s: &PenmanReoiOhlsonJuettnerSpec<T>,
) -> PenmanReoiOhlsonJuettnerReport<T> {
    let noa = s.net_operating_assets_0.max_val(T::from_f64(1e-12));
    let nfo = s.net_financial_obligations_0;
    let cse = (noa - nfo).max_val(T::from_f64(1e-12));
    let rnoa = s.operating_income_after_tax_1 / noa;
    let nbc = s.net_financial_expense_after_tax_1 / nfo.abs().max_val(T::from_f64(1e-12));
    let flev = nfo / cse;
    let spread = rnoa - nbc;
    let roe = rnoa + flev * spread;
    let roe_direct = (s.operating_income_after_tax_1 - s.net_financial_expense_after_tax_1) / cse;
    let reoi1 = s.operating_income_after_tax_1 - s.wacc * noa;
    let noa1 = noa * (T::one() + s.terminal_reoi_growth);
    let reoi2 = s.operating_income_after_tax_2 - s.wacc * noa1;
    let rw = s.wacc.max_val(T::from_f64(1e-8));
    let one_plus_rw = T::one() + rw;
    let ev = noa
        + reoi1 / one_plus_rw
        + reoi2 / (one_plus_rw * (rw - s.terminal_reoi_growth).max_val(T::from_f64(1e-8)));
    let g = s.perpetual_aeg_growth;
    let p0_safe = s.current_share_price.max_val(T::from_f64(1e-12));
    let a = (g + s.forward_dps_1 / p0_safe) / T::from_f64(2.0);
    let growth_component =
        (s.forward_eps_2 - s.forward_eps_1) / s.forward_eps_1.max_val(T::from_f64(1e-12)) - g;
    let disc = (a * a + s.forward_eps_1 / p0_safe * growth_component)
        .max_val(T::zero())
        .sqrt();
    PenmanReoiOhlsonJuettnerReport {
        return_on_net_operating_assets_rnoa: rnoa,
        net_borrowing_cost_nbc: nbc,
        financial_leverage_flev: flev,
        operating_spread: spread,
        penman_roe: roe,
        dupont_identity_conservation_error: (roe_direct - roe).abs(),
        residual_operating_income_1: reoi1,
        reoi_enterprise_value: ev,
        reoi_intrinsic_equity_value: ev - nfo,
        ohlson_juettner_implied_cost_of_equity: a + disc,
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct DamodaranRdCapitalizationRealOptionSpec<T: Real = f64> {
    pub reported_ebit: T,
    pub reported_invested_capital: T,
    pub effective_tax_rate: T,
    pub current_rd_expense: T,
    pub historical_rd_expenses: Vec<T>,
    pub patent_project_pv: T,
    pub patent_development_cost: T,
    pub patent_life_years: T,
    pub project_volatility: T,
    pub risk_free_rate: T,
    pub abandonment_salvage_value: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DamodaranRdCapitalizationRealOptionReport<T: Real = f64> {
    pub unamortized_research_asset: T,
    pub current_rd_amortization: T,
    pub adjusted_operating_ebit: T,
    pub adjusted_invested_capital: T,
    pub reported_after_tax_roic: T,
    pub rd_adjusted_after_tax_roic: T,
    pub delay_cost_dividend_yield: T,
    pub patent_commercialization_option_value: T,
    pub abandonment_put_option_value: T,
    pub total_strategic_expanded_npv: T,
}
pub fn evaluate_damodaran_rd_capitalization_and_patent_real_option<T: Real>(
    s: &DamodaranRdCapitalizationRealOptionSpec<T>,
) -> DamodaranRdCapitalizationRealOptionReport<T> {
    let l = s.historical_rd_expenses.len();
    let mut a = s.current_rd_expense;
    for (k, v) in s.historical_rd_expenses.iter().enumerate() {
        a += *v * T::from_f64((l - k - 1) as f64) / (l as f64);
    }
    let amort = s
        .historical_rd_expenses
        .iter()
        .copied()
        .fold(T::zero(), |x, y| x + y)
        / (l as f64);
    let e = s.reported_ebit + s.current_rd_expense - amort;
    let ic = s.reported_invested_capital + a;
    let rat = T::one() - s.effective_tax_rate;
    let q = T::one() / s.patent_life_years;
    let v = s.patent_project_pv;
    let k = s.patent_development_cost;
    let t = s.patent_life_years;
    let vol = s.project_volatility;
    let sqrt_t = t.sqrt();
    let vol_sqrt_t = vol * sqrt_t;
    let df_q = (-q * t).exp();
    let df_r = (-s.risk_free_rate * t).exp();
    let drift_t = (s.risk_free_rate - q + T::from_f64(0.5) * vol * vol) * t;
    let d1 = ((v / k).ln() + drift_t) / vol_sqrt_t;
    let d2 = d1 - vol_sqrt_t;
    let call = v * df_q * d1.norm_cdf() - k * df_r * d2.norm_cdf();
    let lq = s.abandonment_salvage_value.max_val(T::from_f64(1e-8));
    let pd1 = ((v / lq).ln() + drift_t) / vol_sqrt_t;
    let pd2 = pd1 - vol_sqrt_t;
    let put = lq * df_r * (-pd2).norm_cdf() - v * df_q * (-pd1).norm_cdf();
    DamodaranRdCapitalizationRealOptionReport {
        unamortized_research_asset: a,
        current_rd_amortization: amort,
        adjusted_operating_ebit: e,
        adjusted_invested_capital: ic,
        reported_after_tax_roic: rat * s.reported_ebit / s.reported_invested_capital,
        rd_adjusted_after_tax_roic: rat * e / ic,
        delay_cost_dividend_yield: q,
        patent_commercialization_option_value: call,
        abandonment_put_option_value: put,
        total_strategic_expanded_npv: call + put,
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MasColellCochraneArrowDebreuSdfSpec<T: Real = f64> {
    pub state_probabilities: [T; 3],
    pub consumption_growth_ratios: [T; 3],
    pub equity_payoff_states: [T; 3],
    pub subjective_discount_beta: T,
    pub crra_risk_aversion_gamma: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MasColellCochraneArrowDebreuSdfReport<T: Real = f64> {
    pub arrow_debreu_state_prices: [T; 3],
    pub risk_neutral_probabilities_q: [T; 3],
    pub risk_free_gross_rate: T,
    pub equilibrium_equity_price: T,
    pub expected_physical_equity_return: T,
    pub ccapm_equity_risk_premium: T,
    pub sdf_volatility_to_mean_ratio: T,
    pub equity_sharpe_ratio: T,
    pub hansen_jagannathan_bound_slack: T,
    pub q_measure_conservation_error: T,
}
pub fn evaluate_mascolell_cochrane_arrow_debreu_sdf<T: Real>(
    s: &MasColellCochraneArrowDebreuSdfSpec<T>,
) -> MasColellCochraneArrowDebreuSdfReport<T> {
    let m: [T; 3] = std::array::from_fn(|i| {
        s.subjective_discount_beta * s.consumption_growth_ratios[i].pow(-s.crra_risk_aversion_gamma)
    });
    let psi: [T; 3] = std::array::from_fn(|i| s.state_probabilities[i] * m[i]);
    let p = psi.iter().copied().fold(T::zero(), |a, x| a + x);
    let rf = T::one() / p;
    let q: [T; 3] = std::array::from_fn(|i| psi[i] / p);
    let mut ep_raw = T::zero();
    let mut ep = T::zero();
    for i in 0..3 {
        ep_raw += s.state_probabilities[i] * s.equity_payoff_states[i];
        ep += psi[i] * s.equity_payoff_states[i];
    }
    let ep_safe = ep.max_val(T::from_f64(1e-12));
    let er = ep_raw / ep_safe;
    let cov = T::one() - p * er;
    let prem = -rf * cov;
    let vm = s
        .state_probabilities
        .iter()
        .enumerate()
        .map(|(i, pr)| *pr * (m[i] - p) * (m[i] - p))
        .fold(T::zero(), |a, x| a + x)
        .sqrt();
    let vr = s
        .state_probabilities
        .iter()
        .enumerate()
        .map(|(i, pr)| {
            let ri = s.equity_payoff_states[i] / ep_safe;
            *pr * (ri - er) * (ri - er)
        })
        .fold(T::zero(), |a, x| a + x)
        .sqrt()
        .max_val(T::from_f64(1e-12));
    let sharpe = ((er - rf) * (er - rf) + T::from_f64(1e-30)).sqrt() / vr;
    let vm_over_p = vm / p;
    MasColellCochraneArrowDebreuSdfReport {
        arrow_debreu_state_prices: psi,
        risk_neutral_probabilities_q: q,
        risk_free_gross_rate: rf,
        equilibrium_equity_price: ep,
        expected_physical_equity_return: er,
        ccapm_equity_risk_premium: prem,
        sdf_volatility_to_mean_ratio: vm_over_p,
        equity_sharpe_ratio: sharpe,
        hansen_jagannathan_bound_slack: vm_over_p - sharpe,
        q_measure_conservation_error: {
            let q_err = q.iter().copied().fold(T::zero(), |a, x| a + x) - T::one();
            (q_err * q_err + T::from_f64(1e-30)).sqrt()
        },
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KollerMckinseyKvdEvaValuationSpec<T: Real = f64> {
    pub invested_capital_0: T,
    pub noplat_1: T,
    pub ronic: T,
    pub wacc: T,
    pub perpetual_growth_g: T,
    pub net_debt: T,
    pub diluted_shares: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KollerMckinseyKvdEvaValuationReport<T: Real = f64> {
    pub existing_roic_1: T,
    pub reinvestment_rate_ir: T,
    pub free_cash_flow_1: T,
    pub economic_profit_eva_1: T,
    pub kvd_dcf_enterprise_value: T,
    pub economic_profit_eva_enterprise_value: T,
    pub dcf_eva_equivalence_error: T,
    pub ev_to_invested_capital_multiple: T,
    pub intrinsic_share_price: T,
}

pub fn evaluate_koller_mckinsey_kvd_dcf_and_eva_valuation<T: Real>(
    s: &KollerMckinseyKvdEvaValuationSpec<T>,
) -> KollerMckinseyKvdEvaValuationReport<T> {
    let roic1 = s.noplat_1 / s.invested_capital_0;
    let ir = s.perpetual_growth_g / s.ronic;
    let fcf1 = s.noplat_1 * (T::one() - ir);
    let spread = (s.wacc - s.perpetual_growth_g).max_val(T::from_f64(1e-8));
    let v_dcf = fcf1 / spread;
    let eva1 = s.invested_capital_0 * (roic1 - s.wacc);
    let v_eva = s.invested_capital_0
        + eva1 / s.wacc
        + (s.noplat_1 * ir * (s.ronic - s.wacc)) / (s.wacc * spread);
    let diff = v_dcf - v_eva;
    KollerMckinseyKvdEvaValuationReport {
        existing_roic_1: roic1,
        reinvestment_rate_ir: ir,
        free_cash_flow_1: fcf1,
        economic_profit_eva_1: eva1,
        kvd_dcf_enterprise_value: v_dcf,
        economic_profit_eva_enterprise_value: v_eva,
        dcf_eva_equivalence_error: (diff * diff + T::from_f64(1e-30)).sqrt(),
        ev_to_invested_capital_multiple: v_dcf / s.invested_capital_0,
        intrinsic_share_price: (v_dcf - s.net_debt) / s.diluted_shares,
    }
}

#[inline]
fn evaluate_penman_nissim_dupont_and_reoi_valuation_smax<T: Real>(a: T, b: T) -> T {
    let d = a - b;
    T::from_f64(0.5) * (a + b + (d * d + T::from_f64(1e-16)).sqrt())
}

#[inline]
fn evaluate_penman_nissim_dupont_and_reoi_valuation_smooth_ind<T: Real>(z: T) -> T {
    T::one() / (T::one() + (-z).exp())
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PenmanNissimDuPontReoiValuationSpec<T: Real = f64> {
    pub net_operating_assets_0: T,
    pub net_financial_obligations_0: T,
    pub sales_revenue_1: T,
    pub after_tax_operating_income_1: T,
    pub after_tax_net_financial_expense_1: T,
    pub required_return_operations_rho: T,
    pub perpetual_growth_g: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PenmanNissimDuPontReoiValuationReport<T: Real = f64> {
    pub operating_profit_margin_pm: T,
    pub asset_turnover_ato: T,
    pub return_on_net_operating_assets_rnoa: T,
    pub net_borrowing_cost_nbc: T,
    pub financial_leverage_flev: T,
    pub operating_spread: T,
    pub return_on_common_equity_roe: T,
    pub dupont_roe_conservation_error: T,
    pub residual_operating_income_1: T,
    pub reoi_enterprise_value: T,
    pub fcf_enterprise_value: T,
    pub reoi_fcf_equivalence_error: T,
    pub intrinsic_common_equity_value: T,
}

pub fn evaluate_penman_nissim_dupont_and_reoi_valuation<T: Real>(
    spec: &PenmanNissimDuPontReoiValuationSpec<T>,
) -> PenmanNissimDuPontReoiValuationReport<T> {
    let noa0 = spec.net_operating_assets_0.max_val(T::from_f64(1e-6));
    let nfo0 = spec.net_financial_obligations_0.max_val(T::from_f64(1e-6));
    let cse0 = (noa0 - nfo0).max_val(T::from_f64(1e-6));
    let sales1 = spec.sales_revenue_1.max_val(T::from_f64(1e-6));
    let oi1 = spec.after_tax_operating_income_1;
    let nfe1 = spec.after_tax_net_financial_expense_1;

    let pm = oi1 / sales1;
    let ato = sales1 / noa0;
    let rnoa = pm * ato;
    let nbc = nfe1 / nfo0;
    let flev = nfo0 / cse0;
    let spread = rnoa - nbc;
    let roe_direct = (oi1 - nfe1) / cse0;
    let roe_np = rnoa + flev * spread;
    let d_roe = roe_direct - roe_np;
    let roe_err = (d_roe * d_roe + T::from_f64(1e-30)).sqrt();

    let denom =
        (spec.required_return_operations_rho - spec.perpetual_growth_g).max_val(T::from_f64(1e-6));
    let reoi1 = oi1 - spec.required_return_operations_rho * noa0;
    let v_reoi = noa0 + reoi1 / denom;
    let fcf1 = oi1 - spec.perpetual_growth_g * noa0;
    let v_fcf = fcf1 / denom;
    let d_val = v_reoi - v_fcf;
    let val_err = (d_val * d_val + T::from_f64(1e-30)).sqrt();

    PenmanNissimDuPontReoiValuationReport {
        operating_profit_margin_pm: pm,
        asset_turnover_ato: ato,
        return_on_net_operating_assets_rnoa: rnoa,
        net_borrowing_cost_nbc: nbc,
        financial_leverage_flev: flev,
        operating_spread: spread,
        return_on_common_equity_roe: roe_direct,
        dupont_roe_conservation_error: roe_err,
        residual_operating_income_1: reoi1,
        reoi_enterprise_value: v_reoi,
        fcf_enterprise_value: v_fcf,
        reoi_fcf_equivalence_error: val_err,
        intrinsic_common_equity_value: v_reoi - nfo0,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LjungqvistSargentMccallSearchSpec<T: Real = f64> {
    pub offer_states: [T; 4],
    pub offer_probabilities: [T; 4],
    pub waiting_compensation_c: T,
    pub discount_factor_beta: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LjungqvistSargentMccallSearchReport<T: Real = f64> {
    pub reservation_threshold_w_bar: T,
    pub bellman_lifetime_value: T,
    pub option_value_of_waiting: T,
    pub acceptance_probability_per_period: T,
    pub expected_stopping_duration_periods: T,
    pub bellman_reservation_residual: T,
}

pub fn evaluate_ljungqvist_sargent_mccall_bellman_search<T: Real>(
    spec: &LjungqvistSargentMccallSearchSpec<T>,
) -> LjungqvistSargentMccallSearchReport<T> {
    let p_sum = (spec.offer_probabilities[0]
        + spec.offer_probabilities[1]
        + spec.offer_probabilities[2]
        + spec.offer_probabilities[3])
        .max_val(T::from_f64(1e-8));
    let p = spec.offer_probabilities.map(|prob| prob / p_sum);
    let beta = spec.discount_factor_beta.min_val(T::from_f64(0.999));
    let one_m_b = (T::one() - beta).max_val(T::from_f64(1e-6));
    let mut w_bar = p[0] * spec.offer_states[0]
        + p[1] * spec.offer_states[1]
        + p[2] * spec.offer_states[2]
        + p[3] * spec.offer_states[3];

    for _ in 0..80 {
        let mut exp_max = T::zero();
        for i in 0..4 {
            exp_max += p[i]
                * evaluate_penman_nissim_dupont_and_reoi_valuation_smax(
                    spec.offer_states[i],
                    w_bar,
                );
        }
        w_bar = one_m_b * spec.waiting_compensation_c + beta * exp_max;
    }

    let mut exp_max_final = T::zero();
    let mut exp_excess = T::zero();
    let mut acc_prob = T::zero();
    for i in 0..4 {
        let surplus = evaluate_penman_nissim_dupont_and_reoi_valuation_smax(
            spec.offer_states[i] - w_bar,
            T::zero(),
        );
        exp_max_final += p[i] * (w_bar + surplus);
        exp_excess += p[i] * surplus;
        acc_prob += p[i]
            * evaluate_penman_nissim_dupont_and_reoi_valuation_smooth_ind(
                T::from_f64(30.0) * (spec.offer_states[i] - w_bar),
            );
    }
    let rhs = one_m_b * spec.waiting_compensation_c + beta * exp_max_final;
    let d_res = w_bar - rhs;
    let res_err = (d_res * d_res + T::from_f64(1e-30)).sqrt();

    LjungqvistSargentMccallSearchReport {
        reservation_threshold_w_bar: w_bar,
        bellman_lifetime_value: w_bar / one_m_b,
        option_value_of_waiting: (beta / one_m_b) * exp_excess,
        acceptance_probability_per_period: acc_prob,
        expected_stopping_duration_periods: T::one() / acc_prob.max_val(T::from_f64(1e-6)),
        bellman_reservation_residual: res_err,
    }
}

/// Checked R&D capitalization; validates all financial inputs, finite AD lanes, and rolls back
/// any partial reverse-AD tape allocations on error.
pub fn try_evaluate_damodaran_rd_capitalization_and_patent_real_option<T: Real>(
    s: &DamodaranRdCapitalizationRealOptionSpec<T>,
) -> Result<DamodaranRdCapitalizationRealOptionReport<T>, &'static str> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if s.historical_rd_expenses.is_empty()
            || s.historical_rd_expenses
                .iter()
                .any(|x| !x.all_lanes_finite())
        {
            return Err("finite nonempty R&D history required");
        }
        if ![
            s.reported_ebit,
            s.reported_invested_capital,
            s.effective_tax_rate,
            s.current_rd_expense,
            s.patent_project_pv,
            s.patent_development_cost,
            s.patent_life_years,
            s.project_volatility,
            s.risk_free_rate,
            s.abandonment_salvage_value,
        ]
        .iter()
        .all(Real::all_lanes_finite)
        {
            return Err("finite R&D capitalization and patent option inputs required");
        }
        if s.patent_life_years.val() <= 0.0
            || s.patent_project_pv.val() <= 0.0
            || s.patent_development_cost.val() <= 0.0
            || s.project_volatility.val() <= 0.0
            || s.reported_invested_capital.val() == 0.0
        {
            return Err("invalid R&D capitalization or patent option domain inputs");
        }
        let report = evaluate_damodaran_rd_capitalization_and_patent_real_option(s);
        if ![
            report.unamortized_research_asset,
            report.current_rd_amortization,
            report.adjusted_operating_ebit,
            report.adjusted_invested_capital,
            report.reported_after_tax_roic,
            report.rd_adjusted_after_tax_roic,
            report.delay_cost_dividend_yield,
            report.patent_commercialization_option_value,
            report.abandonment_put_option_value,
            report.total_strategic_expanded_npv,
        ]
        .iter()
        .all(Real::all_lanes_finite)
        {
            return Err("non-finite R&D capitalization or patent option output");
        }
        Ok(report)
    })
}
