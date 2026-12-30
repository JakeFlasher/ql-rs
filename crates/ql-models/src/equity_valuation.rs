use ql_ad::Real;
use ql_math::{
    ou_moments::decay_ratio,
    scaled_math::{log_ratio, mul_ratio},
};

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

struct PenmanReturns<T> {
    rnoa: T,
    nbc: T,
    flev: T,
    spread: T,
    roe: T,
    error: T,
}

// Preserve the compatibility fallback only outside the positive denominator domain.
pub(crate) fn positive_or<T: Real>(x: T, fallback: f64) -> T {
    if x.val() <= 0. {
        T::from_f64(fallback)
    } else {
        x
    }
}

fn penman_returns<T: Real>(noa: T, nfo: T, income: T, expense: T) -> PenmanReturns<T> {
    let common_equity = positive_or(noa - nfo, 1e-12);
    let rnoa = income / noa;
    // Net financial assets make both leverage and net financing expense negative.
    // Use zero borrowing cost at zero debt and compute ROE directly even there.
    let nbc = if nfo.val() == 0. {
        T::zero()
    } else {
        expense / nfo
    };
    let flev = nfo / common_equity;
    let spread = rnoa - nbc;
    let roe = (income - expense) / common_equity;
    let error = (roe - (rnoa + flev * spread)).abs();
    PenmanReturns {
        rnoa,
        nbc,
        flev,
        spread,
        roe,
        error,
    }
}

pub fn evaluate_penman_reoi_and_ohlson_juettner_aeg_valuation<T: Real>(
    s: &PenmanReoiOhlsonJuettnerSpec<T>,
) -> PenmanReoiOhlsonJuettnerReport<T> {
    let noa = positive_or(s.net_operating_assets_0, 1e-12);
    let nfo = s.net_financial_obligations_0;
    let returns = penman_returns(
        noa,
        nfo,
        s.operating_income_after_tax_1,
        s.net_financial_expense_after_tax_1,
    );
    let reoi1 = s.operating_income_after_tax_1 - s.wacc * noa;
    let noa1 = noa * (T::one() + s.terminal_reoi_growth);
    let reoi2 = s.operating_income_after_tax_2 - s.wacc * noa1;
    let rw = positive_or(s.wacc, 1e-8);
    let one_plus_rw = T::one() + rw;
    let ev = noa
        + reoi1 / one_plus_rw
        + reoi2 / (one_plus_rw * positive_or(rw - s.terminal_reoi_growth, 1e-8));
    let g = s.perpetual_aeg_growth;
    let p0 = positive_or(s.current_share_price, 1e-12);
    let a = (g + s.forward_dps_1 / p0) * 0.5;
    // Cancel EPS1 before evaluating the abnormal earnings growth term.
    let growth = s.forward_eps_2 - s.forward_eps_1 - g * s.forward_eps_1;
    let disc = (a * a + growth / p0).max_val(T::zero()).sqrt();
    PenmanReoiOhlsonJuettnerReport {
        return_on_net_operating_assets_rnoa: returns.rnoa,
        net_borrowing_cost_nbc: returns.nbc,
        financial_leverage_flev: returns.flev,
        operating_spread: returns.spread,
        penman_roe: returns.roe,
        dupont_identity_conservation_error: returns.error,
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
    /// Prior annual expenses, newest first. The number of years sets
    /// the amortization life, excluding the current expense.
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
/// Damodaran’s immediate tax-expensing convention (Investment Valuation,
/// Illustration 10.3). Book capitalization leaves cash tax unchanged, so the
/// full expense less amortization adjusts after-tax earnings. Deferred tax
/// deductions would require a separate tax schedule.
///
/// The delay and abandonment rights are priced as separate European options
/// on the project with a cost of delay of 1 / patent life.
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
    let adjustment = s.current_rd_expense - amort;
    let e = s.reported_ebit + adjustment;
    let ic = s.reported_invested_capital + a;
    let nopat = (T::one() - s.effective_tax_rate) * s.reported_ebit;
    let t = s.patent_life_years;
    let q = T::one() / t;
    let option = |strike, is_call| {
        ql_vol::black_scholes_price(
            s.patent_project_pv,
            strike,
            s.project_volatility,
            t,
            s.risk_free_rate,
            q,
            is_call,
        )
    };
    let call = option(s.patent_development_cost, true);
    let put = if s.abandonment_salvage_value.val() <= 0. {
        T::zero()
    } else {
        option(s.abandonment_salvage_value, false)
    };
    DamodaranRdCapitalizationRealOptionReport {
        unamortized_research_asset: a,
        current_rd_amortization: amort,
        adjusted_operating_ebit: e,
        adjusted_invested_capital: ic,
        reported_after_tax_roic: nopat / s.reported_invested_capital,
        rd_adjusted_after_tax_roic: (nopat + adjustment) / ic,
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
    let gamma = s.crra_risk_aversion_gamma;
    let growth = s.consumption_growth_ratios;
    let utility = growth.map(|x| x.pow(-gamma));
    let psi: [T; 3] = std::array::from_fn(|i| {
        s.state_probabilities[i] * (s.subjective_discount_beta * utility[i])
    });
    let p = psi.iter().copied().fold(T::zero(), |a, x| a + x);
    let rf = T::one() / p;
    let q: [T; 3] = std::array::from_fn(|i| psi[i] / p);
    let mut ep_raw = T::zero();
    let mut ep = T::zero();
    for i in 0..3 {
        ep_raw += s.state_probabilities[i] * s.equity_payoff_states[i];
        ep += psi[i] * s.equity_payoff_states[i];
    }
    let ep_safe = positive_or(ep, 1e-12);
    let er = ep_raw / ep_safe;

    // The common discount cancels in M/E[M], and a common payoff unit
    // cancels in Sharpe. Remove both before squaring differences. The
    // decay ratio divides the utility difference by γ analytically.
    let utility_mean = (0..3).fold(T::zero(), |a, i| a + s.state_probabilities[i] * utility[i]);
    let cash_scale = s
        .equity_payoff_states
        .iter()
        .map(|x| x.val().abs())
        .fold(0., f64::max);
    let cash_scale = if cash_scale == 0. { 1. } else { cash_scale };
    let mut vm = T::zero();
    let mut vr = T::zero();
    let mut cov = T::zero();
    for i in 0..3 {
        for j in i + 1..3 {
            let weight = s.state_probabilities[i] * s.state_probabilities[j];
            let d = log_ratio(growth[j], growth[i]);
            let gap = gamma * d;
            let dm = if gap.val() > 0. {
                d * decay_ratio(gap) * (utility[i] / utility_mean)
            } else {
                d * decay_ratio(-gap) * (utility[j] / utility_mean)
            };
            let dr = (s.equity_payoff_states[i] - s.equity_payoff_states[j]) / cash_scale;
            vm += weight * dm * dm;
            vr += weight * dr * dr;
            cov += weight * dm * dr;
        }
    }
    let prem = -cov * gamma * (T::from_f64(cash_scale) / ep_safe);
    let sharpe = if vr.val() == 0. {
        T::zero()
    } else {
        (-cov * gamma).abs() / vr.sqrt()
    };
    let vm_over_p = if vm.val() == 0. || gamma.val() == 0. {
        T::zero()
    } else {
        vm.sqrt() * gamma.abs()
    };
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
    let g = s.perpetual_growth_g;
    let gap = s.ronic - g;
    let fcf1 = mul_ratio(s.noplat_1, gap, s.ronic);
    let spread = positive_or(s.wacc - g, 1e-8);
    let eva1 = (-s.wacc).mul_add(s.invested_capital_0, s.noplat_1);
    // Capital + PV(EVA) has a removable singularity at WACC = 0.
    // (WACC − g) + IR·(RONIC − WACC) = WACC·(1 − IR).
    let v_eva = if ir.val().is_finite() {
        mul_ratio(s.noplat_1, gap / s.ronic, spread)
    } else {
        mul_ratio(s.noplat_1, gap / spread, s.ronic)
    };
    // Discount before rounding when the first cash flow is subnormal.
    let v_dcf = if fcf1.val().is_normal() {
        fcf1 / spread
    } else {
        v_eva
    };
    let diff = v_dcf - v_eva;
    KollerMckinseyKvdEvaValuationReport {
        existing_roic_1: roic1,
        reinvestment_rate_ir: ir,
        free_cash_flow_1: fcf1,
        economic_profit_eva_1: eva1,
        kvd_dcf_enterprise_value: v_dcf,
        economic_profit_eva_enterprise_value: v_eva,
        dcf_eva_equivalence_error: diff.abs(),
        ev_to_invested_capital_multiple: v_dcf / s.invested_capital_0,
        intrinsic_share_price: (v_dcf - s.net_debt) / s.diluted_shares,
    }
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
    let noa0 = positive_or(spec.net_operating_assets_0, 1e-6);
    let nfo0 = spec.net_financial_obligations_0;
    let sales1 = positive_or(spec.sales_revenue_1, 1e-6);
    let oi1 = spec.after_tax_operating_income_1;
    let returns = penman_returns(noa0, nfo0, oi1, spec.after_tax_net_financial_expense_1);

    let denom = positive_or(
        spec.required_return_operations_rho - spec.perpetual_growth_g,
        1e-6,
    );
    let reoi1 = oi1 - spec.required_return_operations_rho * noa0;
    let v_reoi = noa0 + reoi1 / denom;
    let fcf1 = oi1 - spec.perpetual_growth_g * noa0;
    let v_fcf = fcf1 / denom;
    let d_val = v_reoi - v_fcf;

    PenmanNissimDuPontReoiValuationReport {
        operating_profit_margin_pm: oi1 / sales1,
        asset_turnover_ato: sales1 / noa0,
        return_on_net_operating_assets_rnoa: returns.rnoa,
        net_borrowing_cost_nbc: returns.nbc,
        financial_leverage_flev: returns.flev,
        operating_spread: returns.spread,
        return_on_common_equity_roe: returns.roe,
        dupont_roe_conservation_error: returns.error,
        residual_operating_income_1: reoi1,
        reoi_enterprise_value: v_reoi,
        fcf_enterprise_value: v_fcf,
        reoi_fcf_equivalence_error: d_val.abs(),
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
    /// Reciprocal acceptance probability, with the historical one-million fallback at zero.
    pub expected_stopping_duration_periods: T,
    pub bellman_reservation_residual: T,
}

/// Solve the four-state Bellman equation for a discount factor below one.
/// A tied offer receives half its probability, matching the previous smooth indicator at zero.
pub fn evaluate_ljungqvist_sargent_mccall_bellman_search<T: Real>(
    spec: &LjungqvistSargentMccallSearchSpec<T>,
) -> LjungqvistSargentMccallSearchReport<T> {
    let p_sum = spec
        .offer_probabilities
        .into_iter()
        .fold(T::zero(), |a, b| a + b);
    let p = spec
        .offer_probabilities
        .map(|prob| prob / positive_or(p_sum, 1e-8));
    let beta = if spec.discount_factor_beta.val() < 1. {
        spec.discount_factor_beta
    } else {
        T::from_f64(0.999)
    };
    let one_m_b = T::one() - beta;
    let c = spec.waiting_compensation_c;
    let mut w_bar = c;

    // Solve the linear equation on the current acceptance set. Starting at c,
    // each step either reaches the solution or excludes at least one more offer.
    for _ in 0..p.len() {
        let mut mass = T::zero();
        let mut surplus = T::zero();
        for (prob, offer) in p.into_iter().zip(spec.offer_states) {
            if offer > w_bar {
                mass += prob;
                surplus += prob * (offer - c);
            }
        }
        w_bar = c + beta * surplus / (one_m_b + beta * mass);
    }

    let mut acc_prob = T::zero();
    let mut excess = T::zero();
    for (prob, offer) in p.into_iter().zip(spec.offer_states) {
        if offer > w_bar {
            acc_prob += prob;
            excess += prob * (offer - w_bar);
        } else if offer.val() == w_bar.val() {
            acc_prob += prob * 0.5;
        }
    }
    let value = w_bar - c;
    LjungqvistSargentMccallSearchReport {
        reservation_threshold_w_bar: w_bar,
        bellman_lifetime_value: w_bar / one_m_b,
        option_value_of_waiting: value,
        acceptance_probability_per_period: acc_prob,
        expected_stopping_duration_periods: T::one() / positive_or(acc_prob, 1e-6),
        bellman_reservation_residual: (one_m_b * value - beta * excess).abs(),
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
