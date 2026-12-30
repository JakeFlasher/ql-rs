//! Heterogeneous-agent incomplete-market SDFs, limited participation, and equity/cash-flow
//! valuation, predictability (cay, CAPE, ICAPM betas, dividend strips), and discrete barrier pricing.

use super::consumption_habit_and_preferences::lognormal_hj;
use crate::equity_valuation::positive_or;
use ql_ad::Real;
use ql_math::{
    normal_cdf_increment, normal_mills_ratio_ad,
    ou_moments::{decay_ratio, mean_reverting_weights, projected_std_dev},
    scaled_math::log_ratio,
};
use ql_vol::{black_scholes_price, lookback};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BroadieGlassermanKouDiscreteBarrierSpec<T: Real = f64> {
    pub spot_price: T,
    pub strike_price: T,
    pub down_barrier_h: T,
    pub risk_free_rate: T,
    pub dividend_yield: T,
    pub volatility: T,
    pub maturity_years: T,
    pub monitoring_steps_m: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BroadieGlassermanKouDiscreteBarrierReport<T: Real = f64> {
    pub shifted_effective_barrier: T,
    pub continuous_down_and_out_call: T,
    pub discrete_bgk_down_and_out_call: T,
    pub continuity_correction_price_uplift: T,
    /// Floating-strike call with today's spot as the observed minimum.
    pub continuous_lookback_call: T,
    /// Future discrete minima with the expiry payoff as a lower bound.
    pub discrete_bgk_lookback_call: T,
}

/// Continuous down-and-out values before and after the BGK barrier shift.
/// The floating call uses BGK Theorem 3 for intermediate fixings. With
/// only the expiry check, its price equals a vanilla struck at spot.
pub fn evaluate_broadie_glasserman_kou_discrete_barrier_lookback<T: Real>(
    spec: &BroadieGlassermanKouDiscreteBarrierSpec<T>,
) -> BroadieGlassermanKouDiscreteBarrierReport<T> {
    let s = spec.spot_price;
    let k = spec.strike_price;
    let h = spec.down_barrier_h;
    let r = spec.risk_free_rate;
    let q = spec.dividend_yield;
    let sig = spec.volatility.max_val(T::zero());
    let mat = spec.maturity_years.max_val(T::zero());
    let st = if mat.val() == 0. {
        T::zero()
    } else {
        sig * mat.sqrt()
    };
    let steps = spec.monitoring_steps_m.max_val(T::one());
    let shift_in_std = T::from_f64(lookback::BGK_BETA) / steps.sqrt();
    let shift = (-st * shift_in_std).exp();
    let h_eff = h * shift;
    let discounted_spot = s * (-q * mat).exp();
    let discount = (-r * mat).exp();
    let growth = (r - q) * mat;
    let discounted_gap = |strike| {
        if growth.val().abs() < 0.5 {
            s.mul_add(growth.exp_m1(), s - strike) * discount
        } else {
            discounted_spot - strike * discount
        }
    };
    let down_out = |b: T, correction: T| {
        if s <= b {
            return T::zero();
        }
        let vanilla = || black_scholes_price(s, k, sig, mat, r, q, true);
        if b.val() <= 0. {
            return vanilla();
        }
        if st.val() == 0. {
            return if discounted_gap(b).val() <= 0. {
                T::zero()
            } else {
                discounted_gap(k).max_val(T::zero())
            };
        }
        // Keep the shift in standard deviations, including when H and its
        // shifted level round to the same float. Terminal spot exceeds max(K,H).
        let a = log_ratio(s, h) / st + correction;
        let (c, d) = if k >= b {
            (log_ratio(k, h) / st + correction, log_ratio(s, k) / st)
        } else {
            (T::zero(), a)
        };
        let carry = growth / st;
        if st.val() < 1e-8
            && a.val() * c.val() > 750.
            && carry.val() + st.val() * 0.5 < a.val() + c.val() - 4.
        {
            return vanilla();
        }
        let image = |drift: T| {
            let y = drift - a - c;
            if y.val() < -4. {
                // Combine the reflected power with the Gaussian before exponentiating.
                (d + drift).norm_pdf() * (-a * c * 2.).exp() * normal_mills_ratio_ad(-y)
            } else {
                (-a * drift * 2.).exp() * y.norm_cdf()
            }
        };
        let survival = |drift: T| {
            let y = drift - a - c;
            if a.val() * (1. + y.val().abs()) < 0.004 && y.val() > -37. {
                normal_cdf_increment(y, a * 2.) - (-a * drift * 2.).exp_m1() * y.norm_cdf()
            } else {
                (d + drift).norm_cdf() - image(drift)
            }
        };
        let cash = survival(carry - st * 0.5);
        let price = if st.val() * (1. + (d.val() + carry.val()).abs()) < 0.04 {
            // Share and cash survival can round together. Integrate their
            // common drift derivative over the short interval by Gauss–Legendre.
            let unreflected = -(-a * c * 2.).exp_m1();
            let slope = |u: T| (d + u).norm_pdf() * unreflected + a * 2. * image(u);
            let half = st * (3_f64 / 20.).sqrt();
            let change =
                ((slope(carry - half) + slope(carry + half)) * 5. + slope(carry) * 8.) * (st / 18.);
            discounted_spot * change + discounted_gap(k) * cash
        } else {
            discounted_spot * survival(carry + st * 0.5) - k * discount * cash
        };
        price.max_val(T::zero())
    };
    let c_cont = down_out(h, T::zero());
    let c_disc = down_out(h_eff, shift_in_std);
    BroadieGlassermanKouDiscreteBarrierReport {
        shifted_effective_barrier: h_eff,
        continuous_down_and_out_call: c_cont,
        discrete_bgk_down_and_out_call: c_disc,
        continuity_correction_price_uplift: c_disc - c_cont,
        continuous_lookback_call: lookback::continuous(s, s, None, r, q, sig, mat, true),
        discrete_bgk_lookback_call: lookback::discrete(
            s,
            s,
            None,
            r,
            q,
            sig,
            mat,
            true,
            spec.monitoring_steps_m,
        ),
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OhlsonPenmanLinearInfoDynamicsSpec<T: Real = f64> {
    pub current_book_value_bt: T,
    pub current_earnings_xt: T,
    pub current_dividends_dt: T,
    pub other_information_shock_nu: T,
    pub cost_of_equity_re: T,
    pub abnormal_earnings_persistence_omega: T,
    pub other_info_persistence_gamma: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OhlsonPenmanLinearInfoDynamicsReport<T: Real = f64> {
    pub prior_clean_surplus_book_value: T,
    pub current_abnormal_earnings: T,
    pub abnormal_earnings_multiplier_alpha1: T,
    pub other_information_multiplier_alpha2: T,
    pub earnings_valuation_weight_k: T,
    pub lid_intrinsic_equity_value: T,
    pub weighted_earnings_book_value: T,
    pub ohlson_weighted_book_earnings_error: T,
    pub implied_price_to_book_ratio: T,
}

/// Ohlson (1995), Eqs. (1)–(3). Book values are signed. At a zero rate,
/// capital charges vanish and the reduced weighted formula remains finite.
/// Zero book makes P/B undefined. A diverging persistence series has no value.
pub fn evaluate_ohlson_penman_linear_information_dynamics<T: Real>(
    spec: &OhlsonPenmanLinearInfoDynamicsSpec<T>,
) -> OhlsonPenmanLinearInfoDynamicsReport<T> {
    let bt = spec.current_book_value_bt;
    let xt = spec.current_earnings_xt;
    let dt = spec.current_dividends_dt;
    let nu = spec.other_information_shock_nu;
    let re = spec.cost_of_equity_re;
    let big_r = T::one() + re;
    let omega = spec.abnormal_earnings_persistence_omega;
    let gamma = spec.other_info_persistence_gamma;

    let unit = ql_ad::ScaledJetCoeff::from_f64(1.);
    let b_tm1 = T::sum_products(&[(unit, [bt]), (unit, [dt]), (-unit, [xt])]);
    let x_a = (-re).mul_add(b_tm1, xt);

    let gap = |persistence: T| {
        let d = if persistence.val() >= 0.5 {
            (T::one() - persistence) + re
        } else {
            big_r - persistence
        };
        if d.val() > 0. && (big_r + persistence).val() > 0. {
            d
        } else {
            T::from_f64(f64::NAN)
        }
    };
    let r_m_om = gap(omega);
    let r_m_gm = gap(gamma);
    let alpha1 = omega / r_m_om;
    let alpha2 = big_r / r_m_om / r_m_gm;
    let k_wt = re * alpha1;

    let v_lid = T::sum_products(&[
        (unit, [bt, T::one()]),
        (unit, [alpha1, x_a]),
        (unit, [alpha2, nu]),
    ]);
    // Cancel the rate in k * (1 + r) / r before capitalizing earnings.
    let v_weighted = T::sum_products(&[
        (unit, [alpha1, big_r, xt]),
        (-unit, [alpha1, re, dt]),
        (unit, [(T::one() - omega) * big_r / r_m_om, bt, T::one()]),
        (unit, [alpha2, nu, T::one()]),
    ]);

    OhlsonPenmanLinearInfoDynamicsReport {
        prior_clean_surplus_book_value: b_tm1,
        current_abnormal_earnings: x_a,
        abnormal_earnings_multiplier_alpha1: alpha1,
        other_information_multiplier_alpha2: alpha2,
        earnings_valuation_weight_k: k_wt,
        lid_intrinsic_equity_value: v_lid,
        weighted_earnings_book_value: v_weighted,
        ohlson_weighted_book_earnings_error: (v_lid - v_weighted).abs(),
        implied_price_to_book_ratio: if bt.val() != 0. {
            v_lid / bt
        } else {
            T::from_f64(f64::NAN)
        },
    }
}

// Lettau & Ludvigson (2001, J. Finance) & Cochrane (2005, Ch. 20) Cointegrated
// Consumption-Wealth Ratio (cay), Human-Capital Labor Share & Conditional Equity Premium Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LettauLudvigsonCayForecastSpec<T: Real = f64> {
    pub log_consumption_c: T,
    pub log_asset_wealth_a: T,
    pub log_labor_income_y: T,
    pub asset_wealth_cointegrating_share_omega: T,
    pub unconditional_equity_premium_gamma0: T,
    pub cay_predictive_slope_beta_cay: T,
    pub conditional_market_volatility_sigma_m: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LettauLudvigsonCayForecastReport<T: Real = f64> {
    pub human_capital_cointegrating_share: T,
    pub cointegrating_residual_cay: T,
    pub forecasted_annual_equity_risk_premium: T,
    pub conditional_market_sharpe_ratio: T,
    /// Full log-optimal weight for a continuously rebalanced diffusion.
    pub kelly_optimal_equity_allocation: T,
}

fn consumption_wealth_residual<T: Real>(c: T, a: T, y: T, omega: T) -> T {
    omega.mul_add(y - a, c - y)
}

pub fn evaluate_lettau_ludvigson_cay_consumption_wealth_forecast<T: Real>(
    spec: &LettauLudvigsonCayForecastSpec<T>,
) -> LettauLudvigsonCayForecastReport<T> {
    let c = spec.log_consumption_c;
    let a = spec.log_asset_wealth_a;
    let y = spec.log_labor_income_y;
    let omega = spec
        .asset_wealth_cointegrating_share_omega
        .max_val(T::zero())
        .min_val(T::one());
    let gam0 = spec.unconditional_equity_premium_gamma0;
    let beta_cay = spec.cay_predictive_slope_beta_cay;
    // No finite risk-scaled forecast when the assumed volatility vanishes.
    let sig_m = positive_or(spec.conditional_market_volatility_sigma_m, f64::NAN);

    let human_share = T::one() - omega;
    // Lettau & Ludvigson (2001, Eq. 6): cay_t = c_t - omega * a_t - (1 - omega) * y_t:
    let cay = consumption_wealth_residual(c, a, y, omega);

    // Predictive regression for next-year excess stock market return:
    let erp = gam0 + beta_cay * cay;
    let cond_sr = erp / sig_m;
    // Maximize w * ERP - w² * variance / 2.
    let kelly_w = cond_sr / sig_m;

    LettauLudvigsonCayForecastReport {
        human_capital_cointegrating_share: human_share,
        cointegrating_residual_cay: cay,
        forecasted_annual_equity_risk_premium: erp,
        conditional_market_sharpe_ratio: cond_sr,
        kelly_optimal_equity_allocation: kelly_w,
    }
}

// Shiller (1981, AER), Campbell & Shiller (1988, RFS; 1998, J. Portfolio Management)
// & Ilmanen (2011, Expected Returns, Ch. 8) Cyclically Adjusted Price-to-Earnings (CAPE),
// Excess CAPE Yield (ECY) & Mean-Reverting Valuation Multiple Return Forecast Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CampbellShillerCapeExcessYieldSpec<T: Real = f64> {
    pub real_equity_index_price_p: T,
    pub ten_year_real_average_earnings_e10: T,
    pub historical_mean_log_cape: T,
    pub annual_valuation_reversion_speed_phi: T,
    pub expected_real_earnings_growth_g: T,
    pub dividend_payout_ratio_d: T,
    pub ten_year_real_bond_yield_y10: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CampbellShillerCapeExcessYieldReport<T: Real = f64> {
    pub cyclically_adjusted_pe_cape: T,
    pub cyclically_adjusted_earnings_yield_caey: T,
    pub shiller_excess_cape_yield_ecy: T,
    pub valuation_reversion_annual_drag: T,
    pub expected_annualized_real_equity_return: T,
    pub implied_ten_year_equity_risk_premium: T,
}

/// Earnings yields remain signed. A nonpositive average leaves the
/// positive CAPE multiple and the log-reversion forecast undefined.
pub fn evaluate_campbell_shiller_cape_excess_yield_forecast<T: Real>(
    spec: &CampbellShillerCapeExcessYieldSpec<T>,
) -> CampbellShillerCapeExcessYieldReport<T> {
    let p = positive_or(spec.real_equity_index_price_p, f64::NAN);
    let e10 = spec.ten_year_real_average_earnings_e10;
    let mu_log_cape = spec.historical_mean_log_cape;
    let phi = spec.annual_valuation_reversion_speed_phi.max_val(T::zero());
    let g = spec.expected_real_earnings_growth_g;
    let d_pay = spec
        .dividend_payout_ratio_d
        .max_val(T::zero())
        .min_val(T::one());
    let y10 = spec.ten_year_real_bond_yield_y10;

    let cape = p / positive_or(e10, f64::NAN);
    let caey = e10 / p;
    let ecy = caey - y10;

    let val_drag = if e10.val() > 0. {
        -phi * (log_ratio(p, e10) - mu_log_cape)
    } else {
        T::from_f64(f64::NAN)
    };
    let exp_real_ret = d_pay * caey + g + val_drag;
    let erp_10 = exp_real_ret - y10;

    CampbellShillerCapeExcessYieldReport {
        cyclically_adjusted_pe_cape: cape,
        cyclically_adjusted_earnings_yield_caey: caey,
        shiller_excess_cape_yield_ecy: ecy,
        valuation_reversion_annual_drag: val_drag,
        expected_annualized_real_equity_return: exp_real_ret,
        implied_ten_year_equity_risk_premium: erp_10,
    }
}

use crate::ModelsError;

fn finite_moments<S: Real>(terms: &[S]) -> Result<(), ModelsError> {
    if terms.iter().all(|term| term.all_lanes_finite()) {
        Ok(())
    } else {
        Err(ModelsError::InvalidInput("nonfinite asset pricing moment"))
    }
}

fn check_correlation<S: Real>(rho: S) -> Result<(), ModelsError> {
    if rho.all_lanes_finite() && rho.val().abs() <= 1. {
        Ok(())
    } else {
        Err(ModelsError::InvalidInput("correlation must be in [-1, 1]"))
    }
}

/// Input specification for the Lettau & Ludvigson (2001, *Journal of Finance* 56(3),
/// *"Consumption, Aggregate Wealth, and Expected Stock Returns"*; 2001b, *JPE* 109(6))
/// cointegrating consumption–wealth ratio ($\text{cay}_t$) conditional CCAPM engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LettauLudvigsonCayConditionalRiskPremiumSpec<T: Real> {
    /// Standardized log aggregate consumption $c_t$ (e.g., $10.24$).
    pub log_consumption_c: T,
    /// Standardized log household financial asset wealth $a_t$ (e.g., $10.05$).
    pub log_asset_wealth_a: T,
    /// Standardized log labor income $y_t$ (e.g., $10.28$).
    pub log_labor_income_y: T,
    /// Cointegrating asset-wealth share $\omega_a \in (0, 1)$ (e.g., $0.32$).
    pub asset_wealth_cointegration_share_omega: T,
    /// Baseline unconditional relative risk aversion $\gamma_0 > 0$ (e.g., $12.0$).
    pub baseline_risk_aversion_gamma0: T,
    /// Conditioning sensitivity $\gamma_1 > 0$ of risk aversion to $\text{cay}_t$ (e.g., $185.0$).
    pub cay_conditioning_sensitivity_gamma1: T,
    /// Annualized aggregate consumption growth volatility $\sigma_c > 0$ (e.g., $0.018$).
    pub consumption_volatility_sigma_c: T,
    /// Annualized equity market return volatility $\sigma_m > 0$ (e.g., $0.165$).
    pub equity_return_volatility_sigma_m: T,
}

/// Analytics returned by [`evaluate_lettau_ludvigson_cay_conditional_equity_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LettauLudvigsonCayConditionalRiskPremiumAnalytics<T: Real> {
    /// Cointegrating consumption-wealth residual $\text{cay}_t = c_t - \omega_a a_t - (1 - \omega_a) y_t$.
    pub cointegrating_residual_cay: T,
    /// Time-varying effective relative risk aversion $\gamma_{\text{eff}}(\text{cay}_t) = \gamma_0 + \gamma_1\text{cay}_t$.
    pub conditional_effective_risk_aversion: T,
    /// Conditional expected equity risk premium $\mathbb{E}_t[R_{m,t+1} - R_{f,t}]$.
    pub conditional_equity_risk_premium: T,
    /// Conditional equity market Sharpe ratio $SR_t(\text{cay}_t) = \mathbb{E}_t[R_{m,t+1} - R_{f,t}] / \sigma_m$.
    pub conditional_sharpe_ratio: T,
}

/// Compute CAY and the specified conditional risk aversion. Without a
/// consumption/return correlation the premium and Sharpe are NaN unless
/// their exposure vanishes. For the complete CCAPM report see
/// [`LettauLudvigsonCayConditionalRiskPremiumSpec::try_with_consumption_market_correlation`].
pub fn evaluate_lettau_ludvigson_cay_conditional_equity_premium<T: Real>(
    spec: &LettauLudvigsonCayConditionalRiskPremiumSpec<T>,
) -> LettauLudvigsonCayConditionalRiskPremiumAnalytics<T> {
    let cay = consumption_wealth_residual(
        spec.log_consumption_c,
        spec.log_asset_wealth_a,
        spec.log_labor_income_y,
        spec.asset_wealth_cointegration_share_omega,
    );
    let gamma = spec
        .cay_conditioning_sensitivity_gamma1
        .mul_add(cay, spec.baseline_risk_aversion_gamma0);
    let no_risk = gamma.val() == 0. || spec.consumption_volatility_sigma_c.val() == 0.;
    let sr = if no_risk {
        T::zero()
    } else {
        T::from_f64(f64::NAN)
    };
    LettauLudvigsonCayConditionalRiskPremiumAnalytics {
        cointegrating_residual_cay: cay,
        conditional_effective_risk_aversion: gamma,
        conditional_equity_risk_premium: if spec.equity_return_volatility_sigma_m.val() == 0. {
            T::zero()
        } else {
            sr
        },
        conditional_sharpe_ratio: sr,
    }
}

impl<T: Real> LettauLudvigsonCayConditionalRiskPremiumSpec<T> {
    /// Annualized premium γ(CAY) ρ σc σm. The Sharpe uses its continuous
    /// limit as market volatility falls to zero at fixed correlation.
    pub fn try_with_consumption_market_correlation(
        &self,
        rho: T,
    ) -> Result<LettauLudvigsonCayConditionalRiskPremiumAnalytics<T>, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            check_correlation(rho)?;
            finite_moments(&[
                self.log_consumption_c,
                self.log_asset_wealth_a,
                self.log_labor_income_y,
                self.asset_wealth_cointegration_share_omega,
                self.baseline_risk_aversion_gamma0,
                self.cay_conditioning_sensitivity_gamma1,
                self.consumption_volatility_sigma_c,
                self.equity_return_volatility_sigma_m,
            ])?;
            let mut report = evaluate_lettau_ludvigson_cay_conditional_equity_premium(self);
            let gamma = report.conditional_effective_risk_aversion;
            let sc = self.consumption_volatility_sigma_c;
            let sm = self.equity_return_volatility_sigma_m;
            if !(0.0..=1.0).contains(&self.asset_wealth_cointegration_share_omega.val())
                || self.baseline_risk_aversion_gamma0.val() < 0.
                || gamma.val() < 0.
                || sc.val() < 0.
                || sm.val() < 0.
            {
                return Err(ModelsError::InvalidInput(
                    "invalid conditional CCAPM inputs",
                ));
            }
            let sr = gamma * sc * rho;
            report.conditional_sharpe_ratio = sr;
            report.conditional_equity_risk_premium = sr * sm;
            finite_moments(&[
                report.cointegrating_residual_cay,
                gamma,
                sr,
                report.conditional_equity_risk_premium,
            ])?;
            Ok(report)
        })
    }
}

/// Input specification for the Campbell & Vuolteenaho (2004, *American Economic
/// Review* 94(5)) Bad Beta (Cash-Flow News $\beta_{i,CF}$) vs. Good Beta
/// (Discount-Rate News $\beta_{i,DR}$) Intertemporal ICAPM engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CampbellVuolteenahoBadGoodBetaIcapmSpec<T: Real> {
    /// Covariance of asset return with market cash-flow news $\text{Cov}_t(r_{i,t+1}, N_{CF,t+1})$.
    pub cash_flow_news_covariance_cov_cf: T,
    /// Covariance of asset return with negative market discount-rate news $\text{Cov}_t(r_{i,t+1}, -N_{DR,t+1})$.
    pub discount_rate_news_covariance_cov_dr: T,
    /// Total market return variance $\sigma_M^2 = \text{Var}_t(r_{M,t+1}) > 0$.
    pub market_return_variance_var_m: T,
    /// Representative investor relative risk aversion (one gives the log-investor limit).
    pub investor_relative_risk_aversion_gamma: T,
    /// Upstream news-estimation input, already reflected in the supplied covariances.
    pub log_linearization_discount_rho: T,
    /// Upstream VAR persistence, already reflected in the supplied covariances.
    pub return_forecasting_var_persistence_phi: T,
    /// Compatibility field. The two-news ICAPM has no independent tilt.
    pub idiosyncratic_alpha_adjustment_xi: T,
}

/// Analytics returned by [`evaluate_campbell_vuolteenaho_bad_beta_good_beta_icapm`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CampbellVuolteenahoBadGoodBetaIcapmAnalytics<T: Real> {
    /// Bad beta (cash-flow news beta) $\beta_{i,CF}$.
    pub bad_cash_flow_beta_cf: T,
    /// Good beta (discount-rate news beta) $\beta_{i,DR}$.
    pub good_discount_rate_beta_dr: T,
    /// Total CAPM market beta $\beta_{i,M} = \beta_{i,CF} + \beta_{i,DR}$.
    pub total_capm_beta_m: T,
    /// Two-beta required premium, in the same units as the covariances.
    pub icapm_two_beta_required_risk_premium: T,
    /// Unavailable (NaN). Use `capm_alpha` with a supplied market premium.
    pub single_beta_capm_value_alpha: T,
}

impl<T: Real> CampbellVuolteenahoBadGoodBetaIcapmAnalytics<T> {
    /// Compare the required return with a single-beta CAPM using a
    /// separately supplied market premium on the same horizon.
    pub fn capm_alpha(&self, market_premium: T) -> T {
        (-self.total_capm_beta_m).mul_add(market_premium, self.icapm_two_beta_required_risk_premium)
    }
}

/// Campbell & Vuolteenaho, *Bad Beta, Good Beta*, Eqs. (13)–(14) of
/// NBER Working Paper 9509. Discount-rate news already carries its
/// return sign. The premium is the expected log excess return plus the
/// Jensen correction. A CAPM comparison requires a market premium.
pub fn evaluate_campbell_vuolteenaho_bad_beta_good_beta_icapm<T: Real>(
    spec: &CampbellVuolteenahoBadGoodBetaIcapmSpec<T>,
) -> CampbellVuolteenahoBadGoodBetaIcapmAnalytics<T> {
    let var_m = positive_or(spec.market_return_variance_var_m, f64::NAN);
    let cf = spec.cash_flow_news_covariance_cov_cf;
    let dr = spec.discount_rate_news_covariance_cov_dr;
    let beta_cf = cf / var_m;
    let beta_dr = dr / var_m;
    // Cancel opposing news before normalizing by a possibly small variance.
    let beta_m = if cf.val().is_sign_negative() == dr.val().is_sign_negative() {
        beta_cf + beta_dr
    } else {
        (cf + dr) / var_m
    };
    let req_rp = spec.investor_relative_risk_aversion_gamma.mul_add(cf, dr);
    CampbellVuolteenahoBadGoodBetaIcapmAnalytics {
        bad_cash_flow_beta_cf: beta_cf,
        good_discount_rate_beta_dr: beta_dr,
        total_capm_beta_m: beta_m,
        icapm_two_beta_required_risk_premium: req_rp,
        single_beta_capm_value_alpha: T::from_f64(f64::NAN),
    }
}

/// Input specification for the Constantinides & Duffie (1996, *Journal of
/// Political Economy* 104(2), 219–240, "Asset Pricing with Heterogeneous
/// Consumers") Countercyclical Idiosyncratic Income Variance Incomplete-Markets
/// SDF Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstantinidesDuffieHeterogeneousSdfSpec<T: Real> {
    /// Subjective time discount factor $\beta \in (0, 1)$.
    pub subjective_discount_factor_beta: T,
    /// Coefficient of relative risk aversion $\gamma > 0$.
    pub relative_risk_aversion_gamma: T,
    /// Aggregate log consumption growth $\Delta c_{t+1} = \ln(C_{t+1}/C_t)$.
    pub aggregate_consumption_growth_dc: T,
    /// Baseline cross-sectional variance of permanent idiosyncratic income shocks $y_0^2 > 0$.
    pub baseline_idiosyncratic_variance_y02: T,
    /// Countercyclical sensitivity of idiosyncratic variance to negative consumption shocks $b_{\text{cd}} > 0$.
    pub countercyclical_variance_slope_b: T,
    /// Aggregate consumption growth volatility $\sigma_c > 0$.
    pub aggregate_consumption_volatility_sigma_c: T,
}

/// Analytics returned by [`evaluate_constantinides_duffie_heterogeneous_idiosyncratic_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstantinidesDuffieHeterogeneousSdfAnalytics<T: Real> {
    /// Realized cross-sectional idiosyncratic income variance $y_{t+1}^2$.
    pub realized_idiosyncratic_variance_y2: T,
    /// Heterogeneous-agent Stochastic Discount Factor $M_{t+1}^{\text{CD}}$.
    pub constantinides_duffie_sdf: T,
    /// Incomplete-markets precautionary savings interest-rate compression $\Delta r_f^{\text{CD}}$.
    pub precautionary_rate_compression: T,
    /// Implied heterogeneous-agent equity risk premium $\text{ERP}^{\text{CD}}$.
    pub implied_heterogeneous_equity_premium: T,
}

/// Evaluates the Constantinides & Duffie (1996, *JPE* 104(2)) no-trade
/// equilibrium Stochastic Discount Factor with uninsurable permanent
/// idiosyncratic consumption shocks. The local affine specification uses
/// $y_{t+1}^2 = \max(0, y_0^2 + b_{\text{cd}}(\sigma_c^2 - \Delta c_{t+1}))$
/// in the realized kernel and the ex ante slope in the equity premium.
/// $$M_{t+1}^{\text{CD}} = \beta\exp\!\left(-\gamma\Delta c_{t+1} + \frac{\gamma(\gamma + 1)}{2}y_{t+1}^2\right),$$
/// $$\text{ERP}^{\text{CD}} = \left[\gamma + \frac{\gamma(\gamma + 1)}{2}b_{\text{cd}}\right]\sigma_c^2.$$
#[inline]
pub fn evaluate_constantinides_duffie_heterogeneous_idiosyncratic_sdf<T: Real>(
    spec: &ConstantinidesDuffieHeterogeneousSdfSpec<T>,
) -> ConstantinidesDuffieHeterogeneousSdfAnalytics<T> {
    let beta = spec.subjective_discount_factor_beta;
    let gamma = spec.relative_risk_aversion_gamma;
    let dc = spec.aggregate_consumption_growth_dc;
    let y02 = spec.baseline_idiosyncratic_variance_y02;
    let b_cd = spec.countercyclical_variance_slope_b;
    let sig_c = spec.aggregate_consumption_volatility_sigma_c;
    if !(dc.all_lanes_finite()
        && beta.all_lanes_finite()
        && beta.val() > 0.
        && beta.val() < 1.
        && [gamma, y02, b_cd, sig_c]
            .iter()
            .all(|x| x.all_lanes_finite() && x.val() >= 0.))
    {
        let nan = T::from_f64(f64::NAN);
        return ConstantinidesDuffieHeterogeneousSdfAnalytics {
            realized_idiosyncratic_variance_y2: nan,
            constantinides_duffie_sdf: nan,
            precautionary_rate_compression: nan,
            implied_heterogeneous_equity_premium: nan,
        };
    }

    let sig_c2 = sig_c * sig_c;
    let y2 = (y02 + b_cd * (sig_c2 - dc)).max_val(T::zero());
    let curv = gamma * 0.5 * (gamma + T::one());
    let prec_comp = curv * y2;
    let m_cd = beta * (-gamma * dc + prec_comp).exp();
    let erp_cd = (gamma + curv * b_cd) * sig_c2;

    ConstantinidesDuffieHeterogeneousSdfAnalytics {
        realized_idiosyncratic_variance_y2: y2,
        constantinides_duffie_sdf: m_cd,
        precautionary_rate_compression: prec_comp,
        implied_heterogeneous_equity_premium: erp_cd,
    }
}

// ---------------------------------------------------------------------------
// Lettau & Wachter (2007) — Cash-Flow Duration & Downward-Sloping Equity Term Structure
// ---------------------------------------------------------------------------

/// Lettau & Wachter (2007) zero-coupon equity. The two claims differ
/// only in their maturities and can be compared in either order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LettauWachterDurationSdfConfig<S> {
    /// Dividend strip maturity in years (at least one quarter).
    pub value_strip_duration_years: S,
    /// Dividend strip maturity in years (at least one quarter).
    pub growth_strip_duration_years: S,
    /// Priced aggregate dividend growth volatility `sigma_d` (annualized, e.g. 0.115).
    pub dividend_growth_volatility: S,
    /// Market price of cash-flow risk persistence `phi_x` in (0.5, 0.98) (e.g. 0.87).
    pub risk_price_persistence: S,
    /// Correlation between shocks to x and to dividends. Only the projected component is priced.
    pub discount_rate_cashflow_correlation: S,
}

/// Output report for [`evaluate_lettau_wachter_cash_flow_duration_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LettauWachterDurationSdfReport<S> {
    /// Expected excess return on short-duration value strip (% annualized).
    pub short_duration_value_return_pct: S,
    /// Expected excess return on long-duration growth strip (% annualized).
    pub long_duration_growth_return_pct: S,
    /// Signed value-minus-growth equity term spread (annualized percentage points).
    pub value_minus_growth_duration_spread_pct: S,
    /// NaN. Market-portfolio weights and exposures are absent.
    pub growth_capm_beta_exaggeration: S,
}

/// Lettau & Wachter, Eqs. (12)–(16) and Table IV. Reports four times
/// the quarterly log of the expected gross return relative to risk free.
/// Uses the paper's mean risk price (0.625), quarterly risk-price
/// shock volatility (0.12) and dividend-predictor calibration. Fractional
/// quarters use the continuous extension of the geometric sums.
/// At zero dividend volatility the priced shock direction is undefined.
/// Negative correlation can make longer maturities riskier.
pub fn evaluate_lettau_wachter_cash_flow_duration_sdf<S: Real>(
    cfg: &LettauWachterDurationSdfConfig<S>,
) -> LettauWachterDurationSdfReport<S> {
    let one = S::one();
    let d = cfg.dividend_growth_volatility * 0.5;
    let u = cfg.discount_rate_cashflow_correlation * 0.12;
    let v = S::from_f64(-0.83 * 0.0032 * 0.5);
    let z = S::from_f64(0.91_f64.powf(0.25));
    let a = cfg.risk_price_persistence.powf(0.25) - u;

    let premium = |years: S| {
        if !(years.val() >= 0.25
            && d.val() > 0.
            && a.val() > 0.
            && cfg.discount_rate_cashflow_correlation.val().abs() <= 1.)
        {
            return S::from_f64(f64::NAN);
        }
        let n = years * 4. - one;
        // h(q) = 1 + q + ... + q^(n−1), including q = 1.
        let h = |q: S| {
            let k = -q.ln();
            n * decay_ratio(n * k) / decay_ratio(k)
        };
        let ha = h(a);
        let hz = h(z);
        // (h(a) − h(z))/(a − z) via the divided difference of q^n.
        let (lo, hi) = if a.val() < z.val() { (a, z) } else { (z, a) };
        let mixed = (ha - hi.pow(n - one) * h(lo / hi)) / (one - z);
        let bx = -d * ha - v * mixed;
        (d + u * bx + v * hz) * (4. * 100. * 0.625)
    };

    let value = premium(cfg.value_strip_duration_years);
    let growth = premium(cfg.growth_strip_duration_years);
    LettauWachterDurationSdfReport {
        short_duration_value_return_pct: value,
        long_duration_growth_return_pct: growth,
        value_minus_growth_duration_spread_pct: value - growth,
        growth_capm_beta_exaggeration: S::from_f64(f64::NAN),
    }
}

// ---------------------------------------------------------------------------
// Koijen, Lustig & Van Nieuwerburgh (2017) — Joint Stock & Bond Return Predictability SDF
// ---------------------------------------------------------------------------

/// Configuration for the Koijen, Lustig & Van Nieuwerburgh (2017, *Journal of
/// Financial Economics* 123(2), 259–282) joint pricing kernel for value/growth
/// equities and Treasury bonds driven by the Cochrane-Piazzesi bond risk factor (`CP`),
/// the nominal yield curve level (`Level`), and cyclical dividend growth expectations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KoijenLustigVanNieuwerburghCyclicalSdfConfig<S> {
    /// Cochrane-Piazzesi tent-shaped bond return forecasting factor `CP_t` (annualized, e.g. 0.024).
    pub cochrane_piazzesi_bond_factor: S,
    /// Yield curve level factor `Level_t` (annualized, e.g. 0.038).
    pub nominal_yield_level_factor: S,
    /// Value-minus-growth cyclical cash-flow sensitivity beta to `CP_t` (`> 0`, e.g. 2.15).
    pub value_cyclical_cashflow_beta: S,
    /// Price of macro recession/business-cycle risk `lambda_cp` (e.g. 0.62).
    pub macro_business_cycle_risk_price: S,
    /// Stock-bond nominal inflation correlation `rho_sb` (e.g. -0.34).
    pub stock_bond_nominal_correlation: S,
}

/// Output report for [`evaluate_koijen_lustig_van_nieuwerburgh_bond_stock_cyclical_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KoijenLustigVanNieuwerburghCyclicalSdfReport<S> {
    /// Jensen-adjusted annual value-minus-growth log premium (%).
    pub cyclical_value_premium_pct: S,
    /// Jensen-adjusted annual ten-year Treasury log premium (%).
    pub long_bond_term_premium_pct: S,
    /// Joint stock-bond SDF pricing kernel Hansen-Jagannathan bound (`max Sharpe`).
    pub joint_sdf_maximum_sharpe_ratio: S,
    /// NaN. A timing uplift also requires portfolio and benchmark returns.
    pub cross_market_timing_sharpe_uplift_pct: S,
}

/// All fields are NaN without return innovations. Use
/// [`KoijenLustigVanNieuwerburghCyclicalSdfConfig::try_with_news_covariances`]
/// for prices or
/// [`KoijenLustigVanNieuwerburghCyclicalSdfConfig::try_cyclical_cashflow_contribution_pct`]
/// for the forecast contribution.
pub fn evaluate_koijen_lustig_van_nieuwerburgh_bond_stock_cyclical_sdf<S: Real>(
    _cfg: &KoijenLustigVanNieuwerburghCyclicalSdfConfig<S>,
) -> KoijenLustigVanNieuwerburghCyclicalSdfReport<S> {
    let nan = S::from_f64(f64::NAN);
    KoijenLustigVanNieuwerburghCyclicalSdfReport {
        cyclical_value_premium_pct: nan,
        long_bond_term_premium_pct: nan,
        joint_sdf_maximum_sharpe_ratio: nan,
        cross_market_timing_sharpe_uplift_pct: nan,
    }
}

impl<S: Real> KoijenLustigVanNieuwerburghCyclicalSdfConfig<S> {
    /// Predicted CP contribution to value-minus-growth cash flows in percent.
    pub fn try_cyclical_cashflow_contribution_pct(&self) -> Result<S, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            finite_moments(&[
                self.value_cyclical_cashflow_beta,
                self.cochrane_piazzesi_bond_factor,
            ])?;
            let contribution =
                self.value_cyclical_cashflow_beta * self.cochrane_piazzesi_bond_factor * 100.;
            finite_moments(&[contribution])?;
            Ok(contribution)
        })
    }

    /// Koijen, Lustig & Van Nieuwerburgh, Eq. (5). Use annual return
    /// innovation covariances in [market, yield level, CP] order and the
    /// three conditional risk prices. The configured CP risk price is
    /// already conditional. The bound assumes a lognormal SDF.
    pub fn try_with_news_covariances(
        &self,
        market_risk_price: S,
        level_risk_price: S,
        value_covariances: [S; 3],
        bond_covariances: [S; 3],
        log_sdf_volatility: S,
    ) -> Result<KoijenLustigVanNieuwerburghCyclicalSdfReport<S>, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            finite_moments(&[
                market_risk_price,
                level_risk_price,
                self.macro_business_cycle_risk_price,
                log_sdf_volatility,
            ])?;
            finite_moments(&value_covariances)?;
            finite_moments(&bond_covariances)?;
            let annual = |[market, level, cp]: [S; 3]| {
                (market * market_risk_price
                    + level * level_risk_price
                    + cp * self.macro_business_cycle_risk_price)
                    * 100.
            };
            let value = annual(value_covariances);
            let bond = annual(bond_covariances);
            let sigma = log_sdf_volatility;
            if sigma.val() < 0. || (sigma.val() == 0. && (value.val() != 0. || bond.val() != 0.)) {
                return Err(ModelsError::InvalidInput("inconsistent SDF volatility"));
            }
            let bound = lognormal_hj(sigma);
            finite_moments(&[value, bond, bound])?;
            Ok(KoijenLustigVanNieuwerburghCyclicalSdfReport {
                cyclical_value_premium_pct: value,
                long_bond_term_premium_pct: bond,
                joint_sdf_maximum_sharpe_ratio: bound,
                cross_market_timing_sharpe_uplift_pct: S::from_f64(f64::NAN),
            })
        })
    }
}

/// Configuration for the Van Binsbergen, Brandt & Koijen (2012) short-horizon
/// equity dividend strip SDF model (*American Economic Review* 102(4), 1596–1618).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VanBinsbergenBrandtKoijenStripSdfConfig<S: Real> {
    /// Aggregate index spot level $S_0 > 0$.
    pub index_spot: S,
    /// European call price $C_0(K, \tau)$ at strike $K$.
    pub call_option_price: S,
    /// European put price $P_0(K, \tau)$ at strike $K$.
    pub put_option_price: S,
    /// Common option strike $K > 0$.
    pub option_strike: S,
    /// Risk-free interest rate $r$.
    pub risk_free_rate: S,
    /// Short-horizon dividend risk premium $\pi_{\text{short}} > 0$.
    pub short_horizon_risk_premium: S,
    /// Long-horizon equity risk premium $\pi_{\text{long}} > 0$.
    pub long_horizon_risk_premium: S,
    /// Risk-premium mean-reversion speed $\kappa_{\text{rp}} > 0$.
    pub risk_premium_mean_reversion: S,
    /// Expected dividend growth state $g_t$.
    pub expected_dividend_growth: S,
    /// Dividend strip maturity $\tau > 0$ (years).
    pub strip_maturity: S,
}

/// Report for the Van Binsbergen, Brandt & Koijen (2012) short-maturity dividend strip model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VanBinsbergenBrandtKoijenStripSdfReport<S: Real> {
    /// Present value of dividends through $\tau$ recovered via put-call parity.
    pub synthetic_dividend_strip_price: S,
    /// Short-maturity dividend strip risk premium $\text{RP}_{\text{strip}}(\tau)$ (bps).
    pub strip_expected_excess_return_bps: S,
    /// Equity risk premium term-structure slope $\pi_{\text{long}} - \text{RP}_{\text{strip}}(\tau)$ (bps).
    pub equity_term_structure_slope_bps: S,
    /// Model yield on the dividend dated $\tau$, $r + \text{RP}_{\text{strip}}(\tau)-g_t$ (bps).
    pub implied_strip_yield_bps: S,
}

/// Evaluates the Van Binsbergen, Brandt & Koijen (2012) short-horizon equity dividend strip SDF model.
/// The separate dated yield follows *Equity Yields* §1, Eq. (4), with a
/// time-averaged mean-reverting premium and constant log dividend growth.
#[inline]
pub fn evaluate_van_binsbergen_brandt_koijen_short_dividend_strip_sdf<S: Real>(
    cfg: &VanBinsbergenBrandtKoijenStripSdfConfig<S>,
) -> VanBinsbergenBrandtKoijenStripSdfReport<S> {
    let tau = positive_or(cfg.strip_maturity, 1e-4);
    // Put-call parity, Eq. (2). Keep short carry even when the discount
    // factor rounds to one and intrinsic value cancels the spot gap.
    let z = -cfg.risk_free_rate * tau;
    let strike = cfg.option_strike;
    let (principal, carry) = if z.val().abs() <= 0.5 {
        (strike, z.exp_m1())
    } else {
        (S::zero(), z.exp())
    };
    let unit = ql_ad::ScaledJetCoeff::from_f64(1.);
    let p_strip = S::sum_products(&[
        (unit, [cfg.index_spot, S::one()]),
        (-unit, [cfg.call_option_price, S::one()]),
        (unit, [cfg.put_option_price, S::one()]),
        (-unit, [principal, S::one()]),
        (-unit, [strike, carry]),
    ]);

    let k_tau = cfg.risk_premium_mean_reversion.max_val(S::zero()) * tau;
    let (w_short, w_long) = mean_reverting_weights(k_tau);
    let strip_rp =
        cfg.short_horizon_risk_premium * w_short + cfg.long_horizon_risk_premium * w_long;
    let erp_slope = (cfg.long_horizon_risk_premium - cfg.short_horizon_risk_premium) * w_short;
    let strip_yield = cfg.risk_free_rate + strip_rp - cfg.expected_dividend_growth;

    VanBinsbergenBrandtKoijenStripSdfReport {
        synthetic_dividend_strip_price: p_strip,
        strip_expected_excess_return_bps: strip_rp * 10_000.0,
        equity_term_structure_slope_bps: erp_slope * 10_000.0,
        implied_strip_yield_bps: strip_yield * 10_000.0,
    }
}

/// Configuration for the Santos & Veronesi (2006) labor-income-to-consumption
/// share conditional equity risk premium SDF model (*Review of Financial Studies* 19(1), 1–44).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SantosVeronesiLaborShareSdfConfig<S: Real> {
    /// Current labor income share of total consumption $s_t^w = W_t / C_t \in (0, 1)$.
    pub labor_income_share: S,
    /// Long-run steady-state labor share $\bar{s}^w \in (0, 1)$.
    pub steady_state_labor_share: S,
    /// Mean-reversion speed of the dividend share $\phi_s > 0$.
    pub share_mean_reversion: S,
    /// Aggregate consumption growth volatility $\sigma_c > 0$.
    pub consumption_volatility: S,
    /// Volatility of the log dividend-to-labor-income ratio.
    pub share_volatility: S,
    /// Coefficient of relative risk aversion $\gamma > 0$.
    pub risk_aversion_gamma: S,
    /// Correlation between consumption growth and dividend share $\rho_{cs}$.
    pub corr_consumption_dividend_share: S,
}

/// Report for the Santos & Veronesi (2006) labor-income share conditional asset pricing model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SantosVeronesiLaborShareSdfReport<S: Real> {
    /// Current financial dividend share of consumption $s_t^d = 1 - s_t^w$.
    pub dividend_consumption_share: S,
    /// Market P/D divided by total wealth per unit of consumption.
    pub cash_flow_duration_multiplier: S,
    /// Conditional equity return volatility $\sigma_R(s_t^w)$ (%).
    pub conditional_equity_volatility_pct: S,
    /// Conditional market equity risk premium $\mathbb{E}_t[R_m^e]$ (bps).
    pub conditional_equity_premium_bps: S,
}

/// Two-sector specialization of Santos & Veronesi (2006), Eqs. (11),
/// (14) and (16). Use Table 4's subjective discount rate and trend growth.
pub fn evaluate_santos_veronesi_labor_income_share_sdf<S: Real>(
    cfg: &SantosVeronesiLaborShareSdfConfig<S>,
) -> SantosVeronesiLaborShareSdfReport<S> {
    cfg.evaluate_with_rates(S::from_f64(0.0984), S::from_f64(0.0223))
}

impl<S: Real> SantosVeronesiLaborShareSdfConfig<S> {
    /// Price the equity portfolio with explicit annual subjective discount
    /// and mean consumption growth rates.
    pub fn evaluate_with_rates(
        &self,
        discount: S,
        growth: S,
    ) -> SantosVeronesiLaborShareSdfReport<S> {
        let one = S::one();
        let sw = self.labor_income_share;
        let sd = one - sw;
        let avg_w = self.steady_state_labor_share;
        let avg_d = one - avg_w;
        let phi = self.share_mean_reversion;
        let vol = self.consumption_volatility;
        let rho = self.corr_consumption_dividend_share;
        let gamma = self.risk_aversion_gamma;
        // Eq. (11) fixes the share-weighted mean covariance at zero.
        let theta = rho * vol * self.share_volatility;
        let spread = gamma - one;
        let base = discount + spread * (growth - gamma * vol * vol * 0.5);
        let rw = base - spread * avg_d * theta;
        let dr = spread * theta;
        let rd = base + dr * avg_w;
        // In the inverse 2×2 system the determinant cancels from both ratios.
        let det = rw * rd + phi * (rw * avg_w + rd * avg_d);
        let weight = rw * sd + phi * avg_d;
        if !(det.val() > 0.
            && weight.val() > 0.
            && (0.0..1.0).contains(&sw.val())
            && (0.0..=1.0).contains(&avg_w.val())
            && phi.val() >= 0.
            && vol.val() >= 0.
            && self.share_volatility.val() >= 0.
            && rho.val().abs() <= 1.
            && gamma.val() >= 0.)
        {
            let nan = S::from_f64(f64::NAN);
            return SantosVeronesiLaborShareSdfReport {
                dividend_consumption_share: sd,
                cash_flow_duration_multiplier: nan,
                conditional_equity_volatility_pct: nan,
                conditional_equity_premium_bps: nan,
            };
        }
        let pd = rw + phi * avg_d / sd;
        let share_loading = sw * self.share_volatility * (rw * sd / weight);
        let projected = rho.mul_add(share_loading, vol);
        let residual = (one - rho) * (one + rho) * share_loading * share_loading;
        SantosVeronesiLaborShareSdfReport {
            dividend_consumption_share: sd,
            cash_flow_duration_multiplier: pd / (rw + dr * sw + phi),
            conditional_equity_volatility_pct: projected_std_dev(projected, residual) * 100.,
            conditional_equity_premium_bps: gamma * vol * projected * 10_000.,
        }
    }
}

/// Configuration for the Menzly, Santos & Veronesi (2004) cross-sectional
/// cash-flow share and habit-surplus predictability SDF model (*Journal of Political Economy* 112(1), 1–47).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MenzlySantosVeronesiSdfConfig<S: Real> {
    /// Asset $i$'s current share of aggregate consumption $s_t^i \in (0, 1)$.
    pub asset_cash_flow_share: S,
    /// Asset $i$'s long-run mean share $\bar{s}^i \in (0, 1)$.
    pub long_run_cash_flow_share: S,
    /// Share mean-reversion speed $\phi_i > 0$.
    pub share_mean_reversion_speed: S,
    /// Inverse surplus consumption ratio $Y_t = C_t / (C_t - X_t) > 1$.
    pub inverse_surplus_consumption_y: S,
    /// Aggregate consumption growth volatility $\sigma_c > 0$.
    pub consumption_growth_volatility: S,
    /// Relative share innovation loading on consumption growth. Multiply
    /// by consumption variance for the annual covariance in Eq. (14).
    pub cash_flow_consumption_beta: S,
}

/// Report for the Menzly, Santos & Veronesi (2004) cash-flow share predictability SDF model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MenzlySantosVeronesiSdfReport<S: Real> {
    /// Equilibrium price-to-dividend ratio $P_t^i / D_t^i$.
    pub equilibrium_price_dividend_ratio: S,
    /// Cash-flow duration channel $1 + \frac{\phi_i}{\rho + \phi_i}(\frac{\bar{s}^i}{s_t^i} - 1)$.
    pub share_mean_reversion_multiplier: S,
    /// Return loading on negative SDF innovations, using the limiting
    /// diffusion loading at zero consumption volatility.
    pub conditional_sdf_beta: S,
    /// Equilibrium conditional expected excess return (bps).
    pub conditional_expected_return_bps: S,
}

/// Annual preference parameters in Menzly, Santos & Veronesi (2004),
/// Eqs. (3)–(5). Defaults are the calibration from Table 1, panel A.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MenzlySantosVeronesiHabit<S> {
    pub discount_rate: S,
    pub inverse_surplus_mean: S,
    pub inverse_surplus_reversion: S,
    pub inverse_surplus_floor: S,
    pub habit_sensitivity: S,
}

impl<S: Real> Default for MenzlySantosVeronesiHabit<S> {
    fn default() -> Self {
        Self {
            discount_rate: S::from_f64(0.04),
            inverse_surplus_mean: S::from_f64(34.),
            inverse_surplus_reversion: S::from_f64(0.16),
            inverse_surplus_floor: S::from_f64(20.),
            habit_sensitivity: S::from_f64(79.39),
        }
    }
}

/// Use Table 1's habit process and the supplied consumption volatility.
/// Y=1 selects Proposition 4's no-habit economy. For other values below
/// 20 the calibrated process is inapplicable. Only the share multiplier
/// remains available. Supply a compatible process via
/// [`MenzlySantosVeronesiSdfConfig::try_with_habit`].
pub fn evaluate_menzly_santos_veronesi_cash_flow_share_predictability_sdf<S: Real>(
    cfg: &MenzlySantosVeronesiSdfConfig<S>,
) -> MenzlySantosVeronesiSdfReport<S> {
    let mut habit = MenzlySantosVeronesiHabit::default();
    if cfg.inverse_surplus_consumption_y.val() == 1. {
        habit.inverse_surplus_floor = S::one();
        habit.inverse_surplus_mean = S::one();
        habit.inverse_surplus_reversion = S::zero();
        habit.habit_sensitivity = S::zero();
    }
    cfg.try_with_habit(&habit).unwrap_or_else(|_| {
        let nan = S::from_f64(f64::NAN);
        MenzlySantosVeronesiSdfReport {
            equilibrium_price_dividend_ratio: nan,
            share_mean_reversion_multiplier: ql_ad::TapeScope::rollback_on_err(|| {
                cfg.share_multiplier(habit.discount_rate)
            })
            .unwrap_or(nan),
            conditional_sdf_beta: nan,
            conditional_expected_return_bps: nan,
        }
    })
}

impl<S: Real> MenzlySantosVeronesiSdfConfig<S> {
    fn share_multiplier(&self, discount: S) -> Result<S, ModelsError> {
        let current = self.asset_cash_flow_share;
        let target = self.long_run_cash_flow_share;
        let phi = self.share_mean_reversion_speed;
        finite_moments(&[current, target, phi, discount])?;
        if !(current.val() > 0.
            && current.val() <= 1.
            && (0.0..=1.0).contains(&target.val())
            && phi.val() >= 0.
            && discount.val() > 0.)
        {
            return Err(ModelsError::InvalidInput(
                "invalid share process or discount rate",
            ));
        }
        let multiplier = (discount + phi * target / current) / (discount + phi);
        finite_moments(&[multiplier])?;
        Ok(multiplier)
    }

    /// Eq. (29) and Appendix (A15). Replace the share-weighted cash-flow
    /// covariance by its long-run mean of zero, as in the paper. Exact for
    /// log utility without habit and for zero share/consumption covariance.
    pub fn try_with_habit(
        &self,
        habit: &MenzlySantosVeronesiHabit<S>,
    ) -> Result<MenzlySantosVeronesiSdfReport<S>, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let r = habit.discount_rate;
            let k = habit.inverse_surplus_reversion;
            let floor = habit.inverse_surplus_floor;
            let mean = habit.inverse_surplus_mean;
            let alpha = habit.habit_sensitivity;
            let y = self.inverse_surplus_consumption_y;
            let sigma = self.consumption_growth_volatility;
            let beta = self.cash_flow_consumption_beta;
            let phi = self.share_mean_reversion_speed;
            let multiplier = self.share_multiplier(r)?;
            finite_moments(&[k, floor, mean, alpha, y, sigma, beta])?;
            if floor.val() < 1.
                || y.val() < floor.val()
                || mean.val() < floor.val()
                || k.val() < 0.
                || alpha.val() < 0.
                || sigma.val() < 0.
            {
                return Err(ModelsError::InvalidInput("invalid inverse surplus process"));
            }

            // Discount the joint moment of inverse surplus Y and dividend
            // share s. Keep the two terms proportional to mean share together.
            let variance = sigma * sigma;
            let cov = alpha * beta * variance;
            let speed = phi + k + cov;
            if speed.val() < 0. {
                return Err(ModelsError::InvalidInput(
                    "unstable joint share and habit process",
                ));
            }
            let s = self.asset_cash_flow_share;
            let flow = phi * self.long_run_cash_flow_share;
            let a1 = (k * mean + floor * cov) / (r + phi) / y;
            let a2 = flow / (r + k);
            let a3 = (a2 * k * mean / y + flow * a1) / r;
            let base = S::one() + a1;
            let tail = a2 + a3;
            let pd = (base + tail / s) / (r + speed);
            if pd.val() <= 0. {
                return Err(ModelsError::InvalidInput("nonpositive share price"));
            }

            // Project the return diffusion of P = C s (P/D) onto consumption.
            let habit_exposure = alpha * ((y - floor) / y);
            let price_of_risk = S::one() + habit_exposure;
            // Cancel the common 1/s before differentiating near a vanishing share.
            let current = base * s;
            let total = current + tail;
            let exposure = if current.val().abs() > tail.val().abs() {
                let direct = beta + habit_exposure * a1 / base;
                S::one() + direct + (habit_exposure * a3 - direct * tail) / total
            } else {
                S::one() + (beta * current + habit_exposure * (a1 * s + a3)) / total
            };
            let sdf_beta = exposure / price_of_risk;
            let premium = exposure * price_of_risk * variance * 10_000.;
            finite_moments(&[pd, sdf_beta, premium])?;
            Ok(MenzlySantosVeronesiSdfReport {
                equilibrium_price_dividend_ratio: pd,
                share_mean_reversion_multiplier: multiplier,
                conditional_sdf_beta: sdf_beta,
                conditional_expected_return_bps: premium,
            })
        })
    }
}

/// One-year conditional moments from a solved household model. M is
/// the level of its stochastic discount factor, R a simple equity return.
/// The Euler equation gives `Rf = 1/E[M]` and `E[R−Rf] = −Cov(M,R)/E[M]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnnualSdfReturnMoments<S> {
    pub mean_discount_factor: S,
    pub discount_factor_volatility: S,
    pub equity_return_volatility: S,
    pub discount_factor_return_correlation: S,
}

impl<S: Real> AnnualSdfReturnMoments<S> {
    fn covariance(&self) -> Result<S, ModelsError> {
        let m = self.mean_discount_factor;
        let sm = self.discount_factor_volatility;
        let sr = self.equity_return_volatility;
        let rho = self.discount_factor_return_correlation;
        check_correlation(rho)?;
        finite_moments(&[m, sm, sr])?;
        if m.val() <= 0. || sm.val() < 0. || sr.val() < 0. {
            return Err(ModelsError::InvalidInput(
                "invalid discount factor or volatility",
            ));
        }
        let unit = ql_ad::ScaledJetCoeff::from_f64(1.);
        let cov = S::sum_products(&[(unit, [sm, sr, rho])]);
        if !cov.all_lanes_finite() || cov.val() >= 1. {
            return Err(ModelsError::InvalidInput(
                "invalid covariance or nonpositive gross return",
            ));
        }
        Ok(cov)
    }

    fn simple_rates_bps(&self) -> Result<(S, S), ModelsError> {
        let m = self.mean_discount_factor;
        let premium = -self.covariance()? / m * 10_000.;
        let rate = (S::one() - m) / m * 10_000.;
        finite_moments(&[rate, premium])?;
        Ok((rate, premium))
    }
}

/// Input configuration for the Guvenen (2009) limited stock-market
/// participation and heterogeneous-EIS macroeconomic asset-pricing model.
///
/// Reference: Guvenen, F. (2009), "A Parsimonious Macroeconomic Model for
/// Asset Pricing," *Econometrica* 77(6), 1711-1750.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GuvenenLimitedParticipationConfig<S> {
    /// Stockholder aggregate consumption share $s_h \in (0, 1)$.
    pub stockholder_consumption_share: S,
    /// Stockholder elasticity of intertemporal substitution $\psi_h > 0$.
    pub stockholder_eis: S,
    /// Non-stockholder elasticity of intertemporal substitution $\psi_n \in (0, \psi_h)$.
    pub non_stockholder_eis: S,
    /// Stockholder relative risk aversion $\gamma_h > 0$.
    pub stockholder_risk_aversion: S,
    /// Aggregate output growth volatility $\sigma_Y > 0$.
    pub aggregate_output_volatility: S,
}

/// Analytical report from [`evaluate_guvenen_limited_stock_market_participation_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GuvenenLimitedParticipationReport<S> {
    /// Annual stockholder consumption growth volatility.
    pub stockholder_consumption_volatility: S,
    /// Standard deviation of the level of the annual stockholder SDF.
    pub stockholder_sdf_volatility: S,
    /// Equilibrium real risk-free rate $r_f$ (in bps).
    pub equilibrium_risk_free_rate_bps: S,
    /// Equilibrium limited-participation levered equity risk premium (in bps).
    pub limited_participation_equity_premium_bps: S,
}

/// All fields are NaN without solved household dynamics. Use
/// [`GuvenenLimitedParticipationReport::try_from_moments`] for prices or
/// [`GuvenenLimitedParticipationConfig::try_consumption_weighted_eis`]
/// for the observable fixed-share elasticity.
pub fn evaluate_guvenen_limited_stock_market_participation_sdf<S: Real>(
    _cfg: &GuvenenLimitedParticipationConfig<S>,
) -> GuvenenLimitedParticipationReport<S> {
    let nan = S::from_f64(f64::NAN);
    GuvenenLimitedParticipationReport {
        stockholder_consumption_volatility: nan,
        stockholder_sdf_volatility: nan,
        equilibrium_risk_free_rate_bps: nan,
        limited_participation_equity_premium_bps: nan,
    }
}

impl<S: Real> GuvenenLimitedParticipationConfig<S> {
    /// Consumption-share-weighted household elasticity at fixed shares.
    pub fn try_consumption_weighted_eis(&self) -> Result<S, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let s = self.stockholder_consumption_share;
            let h = self.stockholder_eis;
            let n = self.non_stockholder_eis;
            finite_moments(&[s, h, n])?;
            if !(0.0..=1.0).contains(&s.val()) || h.val() <= 0. || n.val() <= 0. {
                return Err(ModelsError::InvalidInput(
                    "invalid consumption share or elasticity",
                ));
            }
            let weighted = s.mul_add(h, (S::one() - s) * n);
            finite_moments(&[weighted])?;
            Ok(weighted)
        })
    }
}

impl<S: Real> GuvenenLimitedParticipationReport<S> {
    /// Stockholder consumption growth volatility and marginal-utility
    /// moments must refer to the same solved annual allocation.
    pub fn try_from_moments(
        consumption_volatility: S,
        moments: &AnnualSdfReturnMoments<S>,
    ) -> Result<Self, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !consumption_volatility.all_lanes_finite() || consumption_volatility.val() < 0. {
                return Err(ModelsError::InvalidInput(
                    "invalid stockholder consumption volatility",
                ));
            }
            let (rate, premium) = moments.simple_rates_bps()?;
            Ok(Self {
                stockholder_consumption_volatility: consumption_volatility,
                stockholder_sdf_volatility: moments.discount_factor_volatility,
                equilibrium_risk_free_rate_bps: rate,
                limited_participation_equity_premium_bps: premium,
            })
        })
    }
}

/// Input configuration for the Krusell & Smith (1998) heterogeneous-agent
/// incomplete-markets precautionary savings and approximate aggregation SDF.
///
/// Reference: Krusell, P., & Smith, A. A., Jr. (1998), "Income and Wealth
/// Heterogeneity in the Macroeconomy," *Journal of Political Economy* 106(5),
/// 867-896.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KrusellSmithHeterogeneityConfig<S> {
    /// Aggregate capital-to-output ratio $K_t / Y_t > 1$.
    pub aggregate_capital_output_ratio: S,
    /// Fraction of borrowing-constrained hand-to-mouth households $\omega_{\text{htm}} \in (0, 1)$.
    pub constrained_household_share: S,
    /// Uninsurable idiosyncratic unemployment income volatility $\sigma_{\text{idio}} > 0$.
    pub idiosyncratic_income_volatility: S,
    /// Aggregate TFP shock volatility $\sigma_A > 0$.
    pub aggregate_tfp_volatility: S,
    /// Relative risk aversion $\gamma > 0$.
    pub risk_aversion_gamma: S,
}

/// Analytical report from [`evaluate_krusell_smith_wealth_heterogeneity_precautionary_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KrusellSmithHeterogeneityReport<S> {
    /// Precautionary savings downward shift in the equilibrium risk-free rate (in bps).
    pub precautionary_rate_depression_bps: S,
    /// Equilibrium incomplete-markets real risk-free rate (in bps).
    pub equilibrium_real_rate_bps: S,
    /// Marginal propensity to consume heterogeneity multiplier.
    pub mpc_heterogeneity_multiplier: S,
    /// Equilibrium SDF equity risk premium (in bps).
    pub heterogeneous_wealth_equity_premium_bps: S,
}

/// All fields are NaN without solved policies and a counterfactual. Use
/// [`KrusellSmithHeterogeneityReport::try_from_moments`] for that comparison or
/// [`KrusellSmithHeterogeneityConfig::try_net_capital_rental_rate_bps`]
/// for the technology-side capital return.
pub fn evaluate_krusell_smith_wealth_heterogeneity_precautionary_sdf<S: Real>(
    _cfg: &KrusellSmithHeterogeneityConfig<S>,
) -> KrusellSmithHeterogeneityReport<S> {
    let nan = S::from_f64(f64::NAN);
    KrusellSmithHeterogeneityReport {
        precautionary_rate_depression_bps: nan,
        equilibrium_real_rate_bps: nan,
        mpc_heterogeneity_multiplier: nan,
        heterogeneous_wealth_equity_premium_bps: nan,
    }
}

impl<S: Real> KrusellSmithHeterogeneityConfig<S> {
    /// Net Cobb–Douglas capital rental rate αY/K − δ, in basis points
    /// per output period. Depreciation must cover that same period.
    pub fn try_net_capital_rental_rate_bps(
        &self,
        capital_share: S,
        depreciation: S,
    ) -> Result<S, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let ky = self.aggregate_capital_output_ratio;
            finite_moments(&[ky, capital_share, depreciation])?;
            if ky.val() <= 0.
                || !(0.0..=1.0).contains(&capital_share.val())
                || !(0.0..=1.0).contains(&depreciation.val())
            {
                return Err(ModelsError::InvalidInput("invalid technology inputs"));
            }
            let rate = (capital_share / ky - depreciation) * 10_000.;
            finite_moments(&[rate])?;
            Ok(rate)
        })
    }
}

impl<S: Real> KrusellSmithHeterogeneityReport<S> {
    /// Compare a solved economy to a supplied complete-market benchmark.
    pub fn try_from_moments(
        moments: &AnnualSdfReturnMoments<S>,
        benchmark_real_rate_bps: S,
        aggregate_mpc: S,
        benchmark_mpc: S,
    ) -> Result<Self, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let (rate, premium) = moments.simple_rates_bps()?;
            finite_moments(&[benchmark_real_rate_bps, aggregate_mpc, benchmark_mpc])?;
            if benchmark_mpc.val() <= 0. || aggregate_mpc.val() < 0. {
                return Err(ModelsError::InvalidInput(
                    "invalid marginal propensity to consume",
                ));
            }
            let shift = benchmark_real_rate_bps - rate;
            let multiplier = aggregate_mpc / benchmark_mpc;
            finite_moments(&[shift, multiplier])?;
            Ok(Self {
                precautionary_rate_depression_bps: shift,
                equilibrium_real_rate_bps: rate,
                mpc_heterogeneity_multiplier: multiplier,
                heterogeneous_wealth_equity_premium_bps: premium,
            })
        })
    }
}

/// Input configuration for the Storesletten, Telmer & Yaron (2007) overlapping-generations
/// (OLG) countercyclical idiosyncratic labor income risk SDF model (`evaluate_storesletten_telmer_yaron_countercyclical_idiosyncratic_olg_sdf`).
///
/// Reference: Storesletten, K., Telmer, C. I., & Yaron, A. (2007), "Asset pricing with
/// idiosyncratic risk and overlapping generations," *Review of Economic Dynamics* 10(4), 519–548.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StoreslettenTelmerYaronOlgConfig<S: Real> {
    /// Aggregate macro consumption volatility $\sigma_C > 0$ (e.g., `0.022`).
    pub aggregate_consumption_volatility: S,
    /// Expansion-regime idiosyncratic labor income volatility $\sigma_{\eta,\text{exp}} > 0$ (e.g., `0.12`).
    pub expansion_idiosyncratic_volatility: S,
    /// Recession-regime idiosyncratic labor income volatility $\sigma_{\eta,\text{rec}} > \sigma_{\eta,\text{exp}}$ (e.g., `0.21`).
    pub recession_idiosyncratic_volatility: S,
    /// Persistent life-cycle income shock autocorrelation $\rho_{\eta} \in (0.5, 0.99)$ (e.g., `0.94`).
    pub income_shock_persistence_rho: S,
    /// Relative risk aversion $\gamma > 0$ (e.g., `7.5`).
    pub risk_aversion_gamma: S,
}

/// Output report for [`evaluate_storesletten_telmer_yaron_countercyclical_idiosyncratic_olg_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StoreslettenTelmerYaronOlgReport<S: Real> {
    /// Representative-agent Lucas/Mehra–Prescott equity premium in basis points.
    pub representative_agent_premium_bps: S,
    /// Countercyclical idiosyncratic variance dispersion wedge $\sigma_{\eta,\text{rec}}^2 - \sigma_{\eta,\text{exp}}^2$.
    pub countercyclical_idiosyncratic_variance_wedge: S,
    /// Incomplete-markets OLG precautionary equity premium amplification in basis points.
    pub olg_idiosyncratic_risk_amplification_bps: S,
    /// Total Storesletten–Telmer–Yaron equilibrium equity risk premium in basis points.
    pub sty_equilibrium_equity_premium_bps: S,
}

/// The variance wedge uses the supplied regime volatilities. The
/// unit-loaded lognormal Lucas benchmark is `log(E[R]/Rf) = γ σc²`.
/// A life-cycle premium requires solved equilibrium moments, so its
/// level and amplification are NaN in this partial report. See
/// [`StoreslettenTelmerYaronOlgConfig::try_with_equilibrium_moments`].
pub fn evaluate_storesletten_telmer_yaron_countercyclical_idiosyncratic_olg_sdf<S: Real>(
    cfg: &StoreslettenTelmerYaronOlgConfig<S>,
) -> StoreslettenTelmerYaronOlgReport<S> {
    let c = cfg.aggregate_consumption_volatility;
    let e = cfg.expansion_idiosyncratic_volatility;
    let r = cfg.recession_idiosyncratic_volatility;
    let gamma = cfg.risk_aversion_gamma;
    let nan = S::from_f64(f64::NAN);
    StoreslettenTelmerYaronOlgReport {
        representative_agent_premium_bps: if c.val() >= 0. && gamma.val() >= 0. {
            gamma * c * c * 10_000.
        } else {
            nan
        },
        countercyclical_idiosyncratic_variance_wedge: if e.val() >= 0. && r.val() >= 0. {
            (r - e) * (r + e)
        } else {
            nan
        },
        olg_idiosyncratic_risk_amplification_bps: nan,
        sty_equilibrium_equity_premium_bps: nan,
    }
}

impl<S: Real> StoreslettenTelmerYaronOlgConfig<S> {
    /// Express both annual premia as log expected gross returns relative
    /// to risk free. The exact Euler equation gives `E[R]/Rf = 1−Cov(M,R)`.
    pub fn try_with_equilibrium_moments(
        &self,
        moments: &AnnualSdfReturnMoments<S>,
    ) -> Result<StoreslettenTelmerYaronOlgReport<S>, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            finite_moments(&[
                self.aggregate_consumption_volatility,
                self.expansion_idiosyncratic_volatility,
                self.recession_idiosyncratic_volatility,
                self.risk_aversion_gamma,
            ])?;
            let mut report =
                evaluate_storesletten_telmer_yaron_countercyclical_idiosyncratic_olg_sdf(self);
            let total = (-moments.covariance()?).ln_1p() * 10_000.;
            let amplification = total - report.representative_agent_premium_bps;
            finite_moments(&[
                report.countercyclical_idiosyncratic_variance_wedge,
                total,
                amplification,
            ])?;
            report.sty_equilibrium_equity_premium_bps = total;
            report.olg_idiosyncratic_risk_amplification_bps = amplification;
            Ok(report)
        })
    }
}

/// Input configuration for the Mankiw & Zeldes (1991) stockholder vs. non-stockholder
/// consumption segmentation SDF model (`evaluate_mankiw_zeldes_stockholder_consumption_segmentation_sdf`).
///
/// Reference: Mankiw, N. G., & Zeldes, S. P. (1991), "The consumption of stockholders and
/// nonstockholders," *Journal of Financial Economics* 29(1), 97–112.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MankiwZeldesStockholderConfig<S: Real> {
    /// Aggregate per-capita consumption volatility $\sigma_{C,\text{agg}} > 0$ (e.g., `0.018`).
    pub aggregate_consumption_volatility: S,
    /// Stockholder consumption volatility ratio $\sigma_{C,\text{SH}} / \sigma_{C,\text{agg}} > 1$ (e.g., `1.85`).
    pub stockholder_volatility_multiplier: S,
    /// Signed stockholder consumption/return correlation in [−1, 1].
    pub stockholder_return_correlation: S,
    /// Aggregate equity market volatility $\sigma_M > 0$ (e.g., `0.17`).
    pub equity_market_volatility: S,
    /// Stockholder relative risk aversion $\gamma_{\text{SH}} > 0$ (e.g., `9.5`).
    pub stockholder_risk_aversion: S,
}

/// Output report for [`evaluate_mankiw_zeldes_stockholder_consumption_segmentation_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MankiwZeldesStockholderReport<S: Real> {
    /// Naive aggregate-consumption CCAPM equity premium in basis points.
    pub aggregate_ccapm_equity_premium_bps: S,
    /// Signed covariance in decimal-return units squared.
    pub stockholder_return_covariance: S,
    /// Ratio to aggregate premium. NaN when the aggregate price is zero or unknown.
    pub segmentation_amplification_ratio: S,
    /// Equilibrium Mankiw–Zeldes stockholder-priced equity risk premium in basis points.
    pub mankiw_zeldes_equity_premium_bps: S,
}

/// Mankiw & Zeldes (1991), Eq. (3) and Table 4. Stockholder and
/// aggregate consumption correlations are separate observations. The
/// aggregate premium and amplification are unavailable without the latter.
/// Supply it via [`MankiwZeldesStockholderConfig::try_with_aggregate_correlation`].
pub fn evaluate_mankiw_zeldes_stockholder_consumption_segmentation_sdf<S: Real>(
    cfg: &MankiwZeldesStockholderConfig<S>,
) -> MankiwZeldesStockholderReport<S> {
    let agg = cfg.aggregate_consumption_volatility;
    let mult = cfg.stockholder_volatility_multiplier;
    let rho = cfg.stockholder_return_correlation;
    let market = cfg.equity_market_volatility;
    let gamma = cfg.stockholder_risk_aversion;
    let nan = S::from_f64(f64::NAN);
    let cov = if agg.val() >= 0. && mult.val() >= 0. && market.val() >= 0. && rho.val().abs() <= 1.
    {
        agg * mult * market * rho
    } else {
        nan
    };
    let zero = agg.val() == 0. || market.val() == 0. || gamma.val() == 0.;
    MankiwZeldesStockholderReport {
        aggregate_ccapm_equity_premium_bps: if zero { S::zero() } else { nan },
        stockholder_return_covariance: cov,
        segmentation_amplification_ratio: nan,
        mankiw_zeldes_equity_premium_bps: if gamma.val() >= 0. {
            gamma * cov * 10_000.
        } else {
            nan
        },
    }
}

impl<S: Real> MankiwZeldesStockholderConfig<S> {
    /// Compare the two consumption covariances using a common risk aversion.
    pub fn try_with_aggregate_correlation(
        &self,
        rho: S,
    ) -> Result<MankiwZeldesStockholderReport<S>, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            check_correlation(rho)?;
            finite_moments(&[
                self.aggregate_consumption_volatility,
                self.stockholder_volatility_multiplier,
                self.stockholder_return_correlation,
                self.equity_market_volatility,
                self.stockholder_risk_aversion,
            ])?;
            let mut report = evaluate_mankiw_zeldes_stockholder_consumption_segmentation_sdf(self);
            let gamma = self.stockholder_risk_aversion;
            let consumption = self.aggregate_consumption_volatility;
            let market = self.equity_market_volatility;
            let aggregate = gamma * consumption * market * rho * 10_000.;
            finite_moments(&[
                report.stockholder_return_covariance,
                report.mankiw_zeldes_equity_premium_bps,
                aggregate,
            ])?;
            report.aggregate_ccapm_equity_premium_bps = aggregate;
            if rho.val() != 0. && consumption.val() != 0. && market.val() != 0. && gamma.val() != 0.
            {
                report.segmentation_amplification_ratio = self.stockholder_volatility_multiplier
                    * self.stockholder_return_correlation
                    / rho;
                finite_moments(&[report.segmentation_amplification_ratio])?;
            }
            Ok(report)
        })
    }
}

/// Configuration for the Campbell & Mankiw (1989, *NBER Macroeconomics Annual*, 4, 185–216)
/// rule-of-thumb hand-to-mouth consumption and permanent-income asset pricing model
/// (`evaluate_campbell_mankiw_rule_of_thumb_consumption_sdf`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CampbellMankiwRuleOfThumbConfig<S> {
    /// Fraction of aggregate income accruing to rule-of-thumb hand-to-mouth consumers $\lambda_{\text{CM}} \in (0, 1)$ (e.g., 0.48).
    pub rule_of_thumb_income_share_lambda: S,
    /// Expected predictable disposable income growth $\mathbb{E}_t[\Delta y_{t+1}]$ (e.g., 0.022).
    pub expected_income_growth: S,
    /// Permanent-income optimizer intertemporal elasticity of substitution $\sigma_{\text{EIS}}$ (e.g., 0.45).
    pub optimizer_intertemporal_elasticity: S,
    /// Aggregate disposable income growth volatility $\sigma_y$ (e.g., 0.026).
    pub disposable_income_volatility: S,
    /// Optimizer relative risk aversion $\gamma_{\text{opt}}$ (e.g., 6.5).
    pub optimizer_risk_aversion_gamma: S,
}

/// Output report for [`evaluate_campbell_mankiw_rule_of_thumb_consumption_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CampbellMankiwRuleOfThumbReport<S> {
    /// Excess sensitivity of consumption to predictable income growth $\lambda_{\text{CM}}$.
    pub excess_income_sensitivity_beta: S,
    /// Equilibrium real interest rate $r_t^{\text{real}}$ (bps).
    pub equilibrium_real_interest_rate_bps: S,
    /// Optimizer consumption growth volatility $\sigma_{\Delta c,\text{opt}}$.
    pub optimizer_consumption_volatility: S,
    /// Annual simple excess return implied by optimizer moments (bp).
    pub campbell_mankiw_equity_premium_bps: S,
}

/// Campbell & Mankiw (1989), Eq. (1.4). The sensitivity to predictable
/// current income is λ. A separate permanent-income innovation and
/// optimizer pricing kernel are required for the other three fields,
/// which are reported as NaN when absent. Supply these observations via
/// [`CampbellMankiwRuleOfThumbConfig::try_with_optimizer_moments`].
pub fn evaluate_campbell_mankiw_rule_of_thumb_consumption_sdf<S: Real>(
    cfg: &CampbellMankiwRuleOfThumbConfig<S>,
) -> CampbellMankiwRuleOfThumbReport<S> {
    let share = cfg.rule_of_thumb_income_share_lambda;
    let nan = S::from_f64(f64::NAN);
    CampbellMankiwRuleOfThumbReport {
        excess_income_sensitivity_beta: if (0.0..=1.0).contains(&share.val()) {
            share
        } else {
            nan
        },
        equilibrium_real_interest_rate_bps: nan,
        optimizer_consumption_volatility: nan,
        campbell_mankiw_equity_premium_bps: nan,
    }
}

impl<S: Real> CampbellMankiwRuleOfThumbConfig<S> {
    /// Supply conditional volatility and SDF moments for the optimizers.
    /// No optimizer consumption exists when all income is hand to mouth.
    pub fn try_with_optimizer_moments(
        &self,
        consumption_volatility: S,
        moments: &AnnualSdfReturnMoments<S>,
    ) -> Result<CampbellMankiwRuleOfThumbReport<S>, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let share = self.rule_of_thumb_income_share_lambda;
            finite_moments(&[share, consumption_volatility])?;
            if !(0.0..1.0).contains(&share.val()) || consumption_volatility.val() < 0. {
                return Err(ModelsError::InvalidInput(
                    "invalid optimizer share or volatility",
                ));
            }
            let (rate, premium) = moments.simple_rates_bps()?;
            Ok(CampbellMankiwRuleOfThumbReport {
                excess_income_sensitivity_beta: share,
                equilibrium_real_interest_rate_bps: rate,
                optimizer_consumption_volatility: consumption_volatility,
                campbell_mankiw_equity_premium_bps: premium,
            })
        })
    }
}

/// Input specification for the Mankiw (1986) ex-post concentration of aggregate shocks and
/// incomplete-markets prudence equity premium model
/// (`evaluate_mankiw_idiosyncratic_shock_concentration_equity_premium_sdf`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MankiwShockConcentrationEquityPremiumSdfSpec<S: Real> {
    /// Scale of aggregate consumption returns used to size the equity shock.
    pub aggregate_consumption_volatility: S,
    /// Aggregate recession consumption loss per capita ($\delta_c > 0$).
    pub aggregate_recession_drop: S,
    /// Affected fraction, strictly above the aggregate drop and at most one.
    pub affected_population_fraction: S,
    /// Relative risk aversion ($\gamma > 0$).
    pub relative_risk_aversion: S,
    /// Signed recession exposure. The equity shock is ±β times aggregate volatility.
    pub recession_equity_sensitivity: S,
}

/// Output metrics for [`evaluate_mankiw_idiosyncratic_shock_concentration_equity_premium_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MankiwShockConcentrationEquityPremiumSdfMetrics<S: Real> {
    /// Complete-market representative-agent equity risk premium in percent.
    pub complete_market_equity_premium_pct: S,
    /// Concentrated premium less the fully shared premium, in percentage points.
    pub concentration_prudence_surcharge_pct: S,
    /// Total Mankiw (1986) incomplete-markets equity risk premium in percent.
    pub concentrated_shock_equity_premium_pct: S,
    /// Marginal utility wedge between affected and unaffected consumers.
    pub affected_marginal_utility_wedge: S,
}

/// Mankiw (1986), Eqs. (6), (11) and (12). For equally likely states the
/// good-state payoff quote is π = λ[(1 − δ/λ)^−γ − 1]. With excess returns
/// μ ± βσ, the Euler equation gives μ = βσ π/(2 + π).
pub fn evaluate_mankiw_idiosyncratic_shock_concentration_equity_premium_sdf<S: Real>(
    spec: &MankiwShockConcentrationEquityPremiumSdfSpec<S>,
) -> MankiwShockConcentrationEquityPremiumSdfMetrics<S> {
    let one = S::one();
    let loss = spec.aggregate_recession_drop;
    let gamma = spec.relative_risk_aversion;
    let share = spec.affected_population_fraction;
    let amplitude =
        spec.aggregate_consumption_volatility * spec.recession_equity_sensitivity * 100.;
    if !(0. <= loss.val()
        && loss.val() < share.val()
        && share.val() <= 1.
        && gamma.val() >= 0.
        && spec.aggregate_consumption_volatility.val() >= 0.)
    {
        let nan = S::from_f64(f64::NAN);
        return MankiwShockConcentrationEquityPremiumSdfMetrics {
            complete_market_equity_premium_pct: nan,
            concentration_prudence_surcharge_pct: nan,
            concentrated_shock_equity_premium_pct: nan,
            affected_marginal_utility_wedge: nan,
        };
    }

    // Normalize by marginal utility in the bad state. Keep the small
    // change with expm1 and the residual consumption near ruin with pow.
    let utility = |fraction: S| {
        let x = loss / fraction;
        let y = (fraction - loss) / fraction;
        let log_mu = if x.val() > 0.5 {
            -gamma * y.ln()
        } else {
            -gamma * (-x).ln_1p()
        };
        let inverse = if x.val() > 0.5 {
            y.pow(gamma)
        } else {
            (-log_mu).exp()
        };
        let spread = if log_mu.val() < 0.25 {
            -(-log_mu).exp_m1()
        } else {
            one - inverse
        };
        (inverse, spread, log_mu)
    };
    let (ua, change, _) = utility(one);
    let (ub, affected, b) = utility(share);
    let denom_a = one + ua;
    let denom_b = share * affected + ub * 2.;
    let complete = change / denom_a;
    let x = loss / share;
    let small = x.val() * (1. + gamma.val()) <= 0.03;
    let surcharge = if small {
        // The linear terms agree. Sum the remaining binomial difference
        // without subtracting two nearly equal prices.
        let mut term = gamma * loss;
        let mut sum = S::zero();
        let mut geometric = one;
        for n in 2..=14 {
            term *= (gamma + (n - 1) as f64) * x / n as f64;
            sum += term * geometric;
            geometric = share.mul_add(geometric, one);
        }
        (one - share) * sum * ua * ub * 2. / denom_a / denom_b
    } else if ub.val() * denom_a.val() < 0.5 * ua.val() * denom_b.val() {
        (ua / denom_a - ub / denom_b) * 2.
    } else {
        // Retain the gap even when only one ulp of risk is uninsured.
        let gap = (loss * (one - share) / (share - loss)).ln_1p();
        let difference = if gamma.val() >= 1. {
            // Factor out one power so the log-utility Hessian stays finite at the boundary.
            let extra = ((one - gamma) * gap).exp_m1();
            ua / (one - loss) * (x * (one - share) - (share - loss) / share * extra)
        } else {
            -ua * (-gamma * gap).exp_m1()
        };
        (share * difference - (one - share) * ub * change) * 2. / denom_a / denom_b
    };
    let concentrated = if small {
        complete + surcharge
    } else if (share * affected).val() > ub.val() {
        one - ub * 2. / denom_b
    } else {
        share * affected / denom_b
    };

    MankiwShockConcentrationEquityPremiumSdfMetrics {
        complete_market_equity_premium_pct: amplitude * complete,
        concentration_prudence_surcharge_pct: amplitude * surcharge,
        concentrated_shock_equity_premium_pct: amplitude * concentrated,
        affected_marginal_utility_wedge: b.exp_m1(),
    }
}
