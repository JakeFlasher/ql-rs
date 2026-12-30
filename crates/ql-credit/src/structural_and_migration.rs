use ql_ad::Real;

#[derive(Clone, Debug, PartialEq)]
pub struct DamodaranRsmCountryRiskAndDebtModSpec<T: Real = f64> {
    pub mature_market_erp: T,
    pub sovereign_cds_spread: T,
    pub sovereign_default_drag_bps: T,
    pub emerging_equity_vol: T,
    pub emerging_govt_bond_vol: T,
    pub firm_domestic_revenue_share: T,
    pub ebit_operating_income: T,
    pub annual_interest_expense: T,
    pub original_debt_carrying_value: T,
    pub original_effective_interest_rate: T,
    pub modified_cashflows: Vec<T>,
    pub modified_payment_times: Vec<T>,
    pub modification_fees_paid: T,
}
#[derive(Clone, Debug, Copy, PartialEq)]
pub struct DamodaranRsmCountryRiskAndDebtModReport<T: Real = f64> {
    pub net_sovereign_default_spread: T,
    pub relative_equity_to_bond_vol_multiplier: T,
    pub country_risk_premium_crp: T,
    pub firm_exposure_lambda: T,
    pub total_cost_of_equity_ke: T,
    pub interest_coverage_ratio: T,
    pub synthetic_corporate_default_spread: T,
    pub discounted_modified_debt_pv: T,
    pub rsm_pv_percentage_change: T,
    pub is_substantial_extinguishment_10pct: bool,
    pub extinguishment_gain_or_loss: T,
}
/// Uses a unit equity beta and measures exposure relative to a firm with
/// all revenue domestic. The original debt carrying amount stands in for
/// the PV of its remaining payments. A lender fee is positive when paid.
///
/// The cost of equity, corporate spread and fair value of replacement
/// debt require market rates. These fields return `NaN` when unavailable.
/// The cash-flow test still runs, with zero gain below the 10% threshold.
/// Invalid schedules return `NaN` debt amounts and no affirmative decision.
/// See [`DamodaranRsmCountryRiskAndDebtModSpec::try_with_market_rates`].
pub fn evaluate_damodaran_rsm_country_risk_and_debt_modification<T: Real>(
    s: &DamodaranRsmCountryRiskAndDebtModSpec<T>,
) -> DamodaranRsmCountryRiskAndDebtModReport<T> {
    let absent = T::from_f64(f64::NAN);
    s.evaluate(absent, absent)
}

fn signed_cash<T: Real, const N: usize>(flows: [T; N]) -> T {
    T::sum_products(&flows.map(|x| (ql_ad::ScaledJetCoeff::from_f64(1.), [x])))
}

impl<T: Real> DamodaranRsmCountryRiskAndDebtModSpec<T> {
    /// Supply the current risk-free rate and the firm's total market spread
    /// above that curve, both continuously compounded. The interest coverage
    /// ratio alone does not determine a spread without a rating table and date.
    pub fn try_with_market_rates(
        &self,
        risk_free_rate: T,
        corporate_spread: T,
    ) -> Result<DamodaranRsmCountryRiskAndDebtModReport<T>, crate::CreditError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !risk_free_rate.all_lanes_finite()
                || !corporate_spread.all_lanes_finite()
                || corporate_spread.val() < 0.
                || !(risk_free_rate.val() + corporate_spread.val()).is_finite()
            {
                return Err(crate::CreditError::InvalidInput);
            }
            let out = self.evaluate(risk_free_rate, corporate_spread);
            if [
                out.net_sovereign_default_spread,
                out.relative_equity_to_bond_vol_multiplier,
                out.country_risk_premium_crp,
                out.firm_exposure_lambda,
                out.total_cost_of_equity_ke,
                out.interest_coverage_ratio,
                out.discounted_modified_debt_pv,
                out.rsm_pv_percentage_change,
                out.extinguishment_gain_or_loss,
            ]
            .iter()
            .all(Real::all_lanes_finite)
            {
                Ok(out)
            } else {
                Err(crate::CreditError::InvalidInput)
            }
        })
    }

    fn evaluate(&self, risk_free_rate: T, spread: T) -> DamodaranRsmCountryRiskAndDebtModReport<T> {
        let nan = T::from_f64(f64::NAN);
        let nonnegative = |x: T| x.all_lanes_finite() && x.val() >= 0.;
        let net = if nonnegative(self.sovereign_cds_spread)
            && nonnegative(self.sovereign_default_drag_bps)
        {
            self.sovereign_cds_spread - self.sovereign_default_drag_bps * 1e-4
        } else {
            nan
        };
        let rel = if nonnegative(self.emerging_equity_vol)
            && self.emerging_govt_bond_vol.all_lanes_finite()
            && self.emerging_govt_bond_vol.val() > 0.
        {
            self.emerging_equity_vol / self.emerging_govt_bond_vol
        } else {
            nan
        };
        let crp = net * rel;
        let share = self.firm_domestic_revenue_share;
        let lambda = if nonnegative(share) && share.val() <= 1. {
            share
        } else {
            nan
        };
        let ke = if risk_free_rate.all_lanes_finite() && self.mature_market_erp.all_lanes_finite() {
            risk_free_rate + self.mature_market_erp + lambda * crp
        } else {
            nan
        };
        let expense = self.annual_interest_expense;
        let coverage = if self.ebit_operating_income.all_lanes_finite()
            && expense.all_lanes_finite()
            && expense.val() != 0.
        {
            self.ebit_operating_income / expense.abs()
        } else {
            nan
        };

        let rate = self.original_effective_interest_rate;
        let value = self.original_debt_carrying_value;
        let fee = self.modification_fees_paid;
        let valid_schedule = !self.modified_cashflows.is_empty()
            && self.modified_cashflows.len() == self.modified_payment_times.len()
            && self.modified_cashflows.iter().all(Real::all_lanes_finite)
            && self.modified_payment_times.iter().copied().all(nonnegative);
        let mut payments = Vec::with_capacity(self.modified_cashflows.len() + 2);
        let unit = ql_ad::ScaledJetCoeff::from_f64(1.);
        let populate = |amounts: &mut Vec<_>, discount_rate: T| {
            amounts.clear();
            for (&cf, &time) in self
                .modified_cashflows
                .iter()
                .zip(&self.modified_payment_times)
            {
                amounts.push((
                    unit,
                    [discounted_fraction(-discount_rate * time, cf, T::one())],
                ));
            }
        };
        let pv = if valid_schedule && rate.all_lanes_finite() {
            populate(&mut payments, rate);
            T::sum_products(&payments)
        } else {
            nan
        };
        let pct = if pv.all_lanes_finite()
            && value.all_lanes_finite()
            && value.val() > 0.
            && fee.all_lanes_finite()
        {
            payments.extend([(unit, [fee]), (unit, [-value])]);
            T::sum_products(&payments).abs() / value
        } else {
            nan
        };
        let substantial = pct.all_lanes_finite() && pct.val() >= 0.10;
        let gain = if !pct.all_lanes_finite() {
            nan
        } else if !substantial {
            T::zero()
        } else if spread.all_lanes_finite() {
            populate(&mut payments, risk_free_rate + spread);
            payments.extend([(unit, [fee]), (unit, [-value])]);
            -T::sum_products(&payments)
        } else {
            nan
        };
        DamodaranRsmCountryRiskAndDebtModReport {
            net_sovereign_default_spread: net,
            relative_equity_to_bond_vol_multiplier: rel,
            country_risk_premium_crp: crp,
            firm_exposure_lambda: lambda,
            total_cost_of_equity_ke: ke,
            interest_coverage_ratio: coverage,
            synthetic_corporate_default_spread: spread,
            discounted_modified_debt_pv: pv,
            rsm_pv_percentage_change: pct,
            is_substantial_extinguishment_10pct: substantial,
            extinguishment_gain_or_loss: gain,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FsbFinmaGsibResolutionBailInWaterfallSpec<T: Real = f64> {
    pub total_rwa: T,
    pub pre_resolution_cet1: T,
    pub at1_principal: T,
    pub tier2_principal: T,
    pub senior_tlac_principal: T,
    pub valuation_loss_shock: T,
    pub target_post_resolution_cet1_ratio: T,
    pub liquidation_insolvency_haircut: T,
    pub existing_share_count: T,
    pub bail_in_conversion_discount: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FsbFinmaGsibResolutionBailInWaterfallReport<T: Real = f64> {
    pub total_loss_plus_recap_need: T,
    pub cet1_absorbed_loss: T,
    pub at1_written_down_or_converted: T,
    pub tier2_bailed_in: T,
    pub senior_tlac_bailed_in: T,
    pub senior_tlac_resolution_recovery_rate: T,
    pub senior_tlac_insolvency_counterfactual_recovery: T,
    pub ncwo_compensation_shortfall: T,
    pub post_bail_in_creditor_ownership_share: T,
    pub waterfall_conservation_error: T,
}
/// CET1 absorbs losses first. In this scenario a Tier 2 or senior
/// conversion cancels the existing shares. AT1 alone is written down.
///
/// With senior debt converted, recovery and the no-creditor-worse-off
/// shortfall require a valuation of what those creditors receive. Use
/// [`FsbFinmaGsibResolutionBailInWaterfallSpec::try_with_senior_equity_value`]
/// for those two fields. Otherwise both are `NaN`. A missing liquidation
/// haircut affects only the counterfactual and shortfall. Invalid capital,
/// loss or target inputs return an unavailable report.
pub fn evaluate_fsb_finma_gsib_resolution_bail_in_waterfall<T: Real>(
    s: &FsbFinmaGsibResolutionBailInWaterfallSpec<T>,
) -> FsbFinmaGsibResolutionBailInWaterfallReport<T> {
    ql_ad::TapeScope::rollback_on_err(|| resolution_waterfall(s, None)).unwrap_or_else(|_| {
        let nan = T::from_f64(f64::NAN);
        FsbFinmaGsibResolutionBailInWaterfallReport {
            total_loss_plus_recap_need: nan,
            cet1_absorbed_loss: nan,
            at1_written_down_or_converted: nan,
            tier2_bailed_in: nan,
            senior_tlac_bailed_in: nan,
            senior_tlac_resolution_recovery_rate: nan,
            senior_tlac_insolvency_counterfactual_recovery: nan,
            ncwo_compensation_shortfall: nan,
            post_bail_in_creditor_ownership_share: nan,
            waterfall_conservation_error: nan,
        }
    })
}

impl<T: Real> FsbFinmaGsibResolutionBailInWaterfallSpec<T> {
    /// Supply the total fair value of stock delivered to the senior class,
    /// in the same currency as its principal. The surviving debt is at par.
    /// No equity may be assigned to an untouched class. The conversion
    /// discount and old share count cannot identify this valuation.
    pub fn try_with_senior_equity_value(
        &self,
        value: T,
    ) -> Result<FsbFinmaGsibResolutionBailInWaterfallReport<T>, crate::CreditError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !value.all_lanes_finite() || value.val() < 0. {
                return Err(crate::CreditError::InvalidInput);
            }
            resolution_waterfall(self, Some(value))
        })
    }
}

fn resolution_waterfall<T: Real>(
    s: &FsbFinmaGsibResolutionBailInWaterfallSpec<T>,
    equity: Option<T>,
) -> Result<FsbFinmaGsibResolutionBailInWaterfallReport<T>, crate::CreditError> {
    let nan = T::from_f64(f64::NAN);
    if [
        s.total_rwa,
        s.pre_resolution_cet1,
        s.at1_principal,
        s.tier2_principal,
        s.senior_tlac_principal,
        s.valuation_loss_shock,
        s.target_post_resolution_cet1_ratio,
    ]
    .into_iter()
    .any(|x| !x.all_lanes_finite() || x.val() < 0.)
        || !(s.total_rwa.val() * s.valuation_loss_shock.val()).is_finite()
        || !(s.target_post_resolution_cet1_ratio.val() * s.total_rwa.val()).is_finite()
    {
        return Err(crate::CreditError::InvalidInput);
    }
    let loss = s.total_rwa * s.valuation_loss_shock;
    let target_cet1 = s.target_post_resolution_cet1_ratio * s.total_rwa;
    if !loss.all_lanes_finite() || !target_cet1.all_lanes_finite() {
        return Err(crate::CreditError::InvalidInput);
    }
    let ins_rec = if s.liquidation_insolvency_haircut.all_lanes_finite()
        && (0.0..=1.0).contains(&s.liquidation_insolvency_haircut.val())
    {
        T::one() - s.liquidation_insolvency_haircut
    } else {
        nan
    };

    // Recompute each excess from the original terms. A small earlier
    // write-down can disappear if subtracted from the loss in isolation.
    let pre = s.pre_resolution_cet1;
    let cet = loss.min_val(pre);
    let caps = [s.at1_principal, s.tier2_principal, s.senior_tlac_principal];
    let zero = T::zero();
    let mut terms = [loss, target_cet1, -pre, zero, zero, zero];
    let demand = signed_cash(terms);
    let mut remaining = demand;
    let mut draws = [zero; 3];
    for (i, cap) in caps.into_iter().enumerate() {
        if remaining.val() <= 0. {
            break;
        }
        terms[3 + i] = -cap;
        let excess = signed_cash(terms);
        draws[i] = if excess.val() > 0. { cap } else { remaining };
        remaining = excess;
    }
    let [at1, tier2, senior] = draws;
    let need = if loss.val() > pre.val() {
        loss + target_cet1
    } else if demand.val() > 0. {
        signed_cash([loss, loss, target_cet1, -pre])
    } else {
        loss
    };
    let conservation = if remaining.val() > 0. {
        signed_cash([caps[0], caps[1], caps[2], -at1, -tier2, -senior]).abs()
    } else if demand.val() > 0. {
        signed_cash([loss, target_cet1, -pre, -at1, -tier2, -senior]).abs()
    } else {
        zero
    };

    let principal = s.senior_tlac_principal;
    let (recovery, shortfall) = if senior.val() > 0. {
        if let Some(mark) = equity {
            // Recover the intact principal even if the rounded write-down
            // appears to consume the entire class.
            let capped = remaining.val() > 0.;
            let intact = if capped { zero } else { -remaining };
            let restored = intact + mark;
            let recovery = if restored.all_lanes_finite() {
                restored / principal
            } else {
                intact / principal + mark / principal
            };
            // Compare losses directly. A tiny write-down need not change
            // the reported recovery ratio at binary64 precision.
            let haircut = principal * s.liquidation_insolvency_haircut;
            let gap = if capped {
                signed_cash([principal, -haircut, -mark])
            } else {
                signed_cash([loss, target_cet1, -pre, -caps[0], -caps[1], -haircut, -mark])
            };
            (recovery, zero.max_val(gap))
        } else {
            (nan, nan)
        }
    } else {
        if equity.is_some_and(|x| x.val() != 0.) {
            return Err(crate::CreditError::InvalidInput);
        }
        (
            if principal.val() > 0. { T::one() } else { zero },
            if ins_rec.all_lanes_finite() {
                zero
            } else {
                nan
            },
        )
    };
    if equity.is_some()
        && [
            need,
            at1,
            tier2,
            senior,
            conservation,
            ins_rec,
            recovery,
            shortfall,
        ]
        .iter()
        .any(|x| !x.all_lanes_finite())
    {
        return Err(crate::CreditError::InvalidInput);
    }
    Ok(FsbFinmaGsibResolutionBailInWaterfallReport {
        total_loss_plus_recap_need: if need.all_lanes_finite() { need } else { nan },
        cet1_absorbed_loss: cet,
        at1_written_down_or_converted: at1,
        tier2_bailed_in: tier2,
        senior_tlac_bailed_in: senior,
        senior_tlac_resolution_recovery_rate: recovery,
        senior_tlac_insolvency_counterfactual_recovery: ins_rec,
        ncwo_compensation_shortfall: shortfall,
        post_bail_in_creditor_ownership_share: if tier2.val() > 0. || senior.val() > 0. {
            T::one()
        } else {
            zero
        },
        waterfall_conservation_error: conservation,
    })
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RsmAsc470DebtModificationSpec<T: Real = f64> {
    pub carrying_amount: T,
    pub original_par: T,
    pub original_coupon_rate: T,
    pub original_effective_rate: T,
    pub modified_par: T,
    pub modified_coupon_rate: T,
    pub remaining_years: T,
    pub lender_fee_paid: T,
    pub conversion_option_fv_change: T,
    pub market_exit_yield: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RsmAsc470DebtModificationReport<T: Real = f64> {
    pub pv_original_cashflows_at_orig_eir: T,
    pub pv_modified_cashflows_at_orig_eir: T,
    pub asc470_50_pv_difference_pct: T,
    pub smooth_extinguishment_weight: T,
    pub extinguishment_gain_or_loss: T,
    pub prospective_modified_eir: T,
    pub tdr_creditor_concession_loss: T,
}

// Near par keep 1 + (coupon - yield) * annuity split until the
// cash comparison. At deep discounts keep the redemption directly.
fn debt_parts<T: Real>(r: T, n: T, coupon: T) -> [T; 2] {
    let k = n * r.ln_1p();
    if k.val().abs() < 0.5 {
        let annuity = n * ql_math::ou_moments::log_ratio(r) * ql_math::ou_moments::decay_ratio(k);
        [T::one(), (coupon - r) * annuity]
    } else {
        let redemption = (-k).exp();
        [redemption, coupon * ((T::one() - redemption) / r)]
    }
}

fn debt_residual<T: Real>(r: T, n: T, coupon: T, base: f64, target: T) -> T {
    let [a, b] = debt_parts(r, n, coupon);
    signed_cash([a, b, -T::from_f64(base), -target])
}

// For deeply discounted debt the coupon leg approaches c/r. At a positive
// root, multiply the pricing equation by r before differentiating. This
// keeps its almost linear inverse from subtracting two large curvatures.
fn debt_lift<T: Real>(r: T, n: T, coupon: T, base: f64, target: T) -> T {
    if base != 0. {
        return debt_residual(r, n, coupon, base, target);
    }
    let redemption = (-n * r.ln_1p()).exp();
    let unit = ql_ad::ScaledJetCoeff::from_f64(1.);
    T::sum_products(&[
        (unit, [target, r]),
        (unit, [-coupon, T::one()]),
        (unit, [coupon - r, redemption]),
    ])
}

fn modified_yield<T: Real>(n: T, coupon: T, base: f64, target: T, price: f64) -> Result<T, String> {
    if n.same_value_and_risk(&T::one()) {
        // One payment is affine in the coupon, even at extremely low prices.
        let rate = signed_cash([coupon, T::from_f64(1. - base), -target]) / (target + base);
        return (rate.val() > -1.)
            .then_some(rate)
            .ok_or_else(|| "unrepresentable modified effective yield".into());
    }
    let residual = |r| debt_residual(r, n.val(), coupon.val(), base, target.val());
    let lo = (-500. / n.val()).max(-30.).exp_m1();
    let mut hi = coupon.val().max(0.1);
    while residual(hi) > 0. && hi < f64::MAX {
        hi = (2. * hi + 1.).min(f64::MAX);
    }
    let root = ql_math::brent_solve(residual, lo, hi, 0., 300).map_err(|e| e.to_string())?;
    if residual(root).abs() > 1e-9 * price {
        return Err("effective-yield residual exceeds tolerance".into());
    }
    let slope = debt_lift(
        ql_ad::Dual::<1>::variable(root, 0),
        ql_ad::Dual::from_value(n.val()),
        ql_ad::Dual::from_value(coupon.val()),
        base,
        ql_ad::Dual::from_value(target.val()),
    )
    .d[0];
    ql_ad::try_ift_lift_1d_iterated(root, slope, |r| debt_lift(r, n, coupon, base, target))
        .map_err(|e| e.to_string())
}

/// ASC 470-50 comparisons for a straight annual payment stream and a
/// change to an existing embedded conversion option. The cash-flow test
/// includes lender fees. The separate option test uses the pre-change
/// carrying amount. The smooth weight uses the larger of the two ratios.
///
/// The gain compares carrying value to replacement debt priced at the
/// exit yield plus fees. The concession compares carrying value to the new
/// cash flows at the original rate. These are scenario values, independent
/// of the accounting treatment ultimately selected.
pub fn try_evaluate_rsm_asc470_debt_modification_and_restructuring<T: Real>(
    s: &RsmAsc470DebtModificationSpec<T>,
) -> Result<RsmAsc470DebtModificationReport<T>, String> {
    let inputs = [
        s.original_effective_rate,
        s.remaining_years,
        s.original_coupon_rate,
        s.original_par,
        s.modified_coupon_rate,
        s.modified_par,
        s.lender_fee_paid,
        s.conversion_option_fv_change,
        s.market_exit_yield,
        s.carrying_amount,
    ];
    if inputs.iter().any(|x| !x.all_lanes_finite())
        || s.original_effective_rate.val() <= -1.0
        || s.market_exit_yield.val() <= -1.0
        || s.remaining_years.val() <= 0.0
        || s.original_par.val() <= 0.
        || s.original_coupon_rate.val() < 0.
        || s.carrying_amount.val() <= 0.
        || s.modified_par.val() <= 0.0
        || s.modified_coupon_rate.val() < 0.0
    {
        return Err("invalid debt-modification inputs".into());
    }
    ql_ad::TapeScope::rollback_on_err(|| {
        // Only an increase in the option's value reduces the basis for the
        // new effective rate. Calibrate per par, independent of currency units.
        let option = s.conversion_option_fv_change.max_val(T::zero());
        let price = signed_cash([
            s.carrying_amount.val(),
            -s.lender_fee_paid.val(),
            -option.val(),
        ]) / s.modified_par.val();
        if !price.is_finite() || price <= 0. {
            return Err("unidentifiable modified effective yield".into());
        }
        let base = if price >= 0.5 { 1. } else { 0. };
        let target = signed_cash([
            s.carrying_amount,
            -s.lender_fee_paid,
            -option,
            -s.modified_par * base,
        ]) / s.modified_par;
        let n = s.remaining_years;
        let coupon = s.modified_coupon_rate;
        let r = modified_yield(n, coupon, base, target, price)?;
        let [a, b] = debt_parts(s.original_effective_rate, n, s.original_coupon_rate)
            .map(|x| s.original_par * x);
        let pv_orig = a + b;
        let modified = |rate| debt_parts(rate, n, coupon).map(|x| s.modified_par * x);
        let [p, q] = modified(s.original_effective_rate);
        let [u, v] = modified(s.market_exit_yield);
        let fee = s.lender_fee_paid;
        let pct = signed_cash([p, q, fee, -a, -b]).abs() / pv_orig;
        let option_pct = s.conversion_option_fv_change.abs() / s.carrying_amount;
        let weight = T::one() / (T::one() + ((pct.max_val(option_pct) - 0.10) * -50.).exp());
        let report = RsmAsc470DebtModificationReport {
            pv_original_cashflows_at_orig_eir: pv_orig,
            pv_modified_cashflows_at_orig_eir: signed_cash([p, q, fee]),
            asc470_50_pv_difference_pct: pct,
            smooth_extinguishment_weight: weight,
            extinguishment_gain_or_loss: signed_cash([s.carrying_amount, -u, -v, -fee]),
            prospective_modified_eir: r,
            tdr_creditor_concession_loss: signed_cash([s.carrying_amount, -p, -q, -fee])
                .max_val(T::zero()),
        };
        if [
            report.pv_original_cashflows_at_orig_eir,
            report.pv_modified_cashflows_at_orig_eir,
            report.asc470_50_pv_difference_pct,
            report.smooth_extinguishment_weight,
            report.extinguishment_gain_or_loss,
            report.prospective_modified_eir,
            report.tdr_creditor_concession_loss,
        ]
        .iter()
        .any(|x| !x.all_lanes_finite())
        {
            Err("non-finite debt-modification valuation".into())
        } else {
            Ok(report)
        }
    })
}

pub fn evaluate_rsm_asc470_debt_modification_and_restructuring<T: Real>(
    s: &RsmAsc470DebtModificationSpec<T>,
) -> RsmAsc470DebtModificationReport<T> {
    try_evaluate_rsm_asc470_debt_modification_and_restructuring(s)
        .expect("invalid debt-modification calibration; use the checked sibling")
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DuffieSingletonLelandToftSpec<T: Real = f64> {
    pub unlevered_asset_value: T,
    pub annual_coupon_c: T,
    pub debt_principal_p: T,
    pub rollover_maturity_t: T,
    pub corporate_tax_rate: T,
    pub bankruptcy_cost_alpha: T,
    pub asset_payout_rate: T,
    pub risk_free_rate: T,
    pub asset_volatility: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DuffieSingletonLelandToftReport<T: Real = f64> {
    pub characteristic_exponent_x: T,
    pub endogenous_default_boundary_vb: T,
    pub arrow_debreu_default_pv: T,
    pub tax_shield_present_value: T,
    pub bankruptcy_cost_present_value: T,
    pub total_levered_firm_value: T,
    pub risky_debt_fair_value: T,
    pub endogenous_equity_value: T,
    pub structural_credit_spread_bps: T,
}
pub fn try_evaluate_duffie_singleton_leland_toft_capital_structure<T: Real>(
    s: &DuffieSingletonLelandToftSpec<T>,
) -> Result<DuffieSingletonLelandToftReport<T>, &'static str> {
    let fields = [
        s.unlevered_asset_value,
        s.annual_coupon_c,
        s.debt_principal_p,
        s.rollover_maturity_t,
        s.corporate_tax_rate,
        s.bankruptcy_cost_alpha,
        s.asset_payout_rate,
        s.risk_free_rate,
        s.asset_volatility,
    ];
    if fields.iter().any(|x| !x.all_lanes_finite())
        || s.risk_free_rate.val() <= 0.0
        || s.asset_volatility.val() <= 0.0
        || s.rollover_maturity_t.val() <= 0.0
        || s.unlevered_asset_value.val() <= 0.0
        || s.annual_coupon_c.val() < 0.
        || s.debt_principal_p.val() < 0.
        || !(0.0..=1.0).contains(&s.corporate_tax_rate.val())
        || !(0.0..=1.0).contains(&s.bankruptcy_cost_alpha.val())
    {
        return Err("invalid or divergent structural-credit perpetuity");
    }
    ql_ad::TapeScope::rollback_on_err(|| {
        let out = evaluate_duffie_singleton_leland_toft_capital_structure(s);
        if [
            out.characteristic_exponent_x,
            out.endogenous_default_boundary_vb,
            out.arrow_debreu_default_pv,
            out.tax_shield_present_value,
            out.bankruptcy_cost_present_value,
            out.total_levered_firm_value,
            out.risky_debt_fair_value,
            out.endogenous_equity_value,
            out.structural_credit_spread_bps,
        ]
        .iter()
        .all(|v| v.all_lanes_finite())
        {
            Ok(out)
        } else {
            Err("non-finite structural-credit perpetuity")
        }
    })
}

/// A stationary debt book with total face P and total annual coupon C.
/// Residual maturities are uniform from zero to T. Default liquidates the
/// current assets immediately. The spread is the book's current yield
/// C / debt less the risk-free rate, in basis points.
pub fn evaluate_duffie_singleton_leland_toft_capital_structure<T: Real>(
    s: &DuffieSingletonLelandToftSpec<T>,
) -> DuffieSingletonLelandToftReport<T> {
    let v = s.unlevered_asset_value;
    let c = s.annual_coupon_c;
    let p = s.debt_principal_p;
    let t = s.rollover_maturity_t;
    let tax = s.corporate_tax_rate;
    let alpha = s.bankruptcy_cost_alpha;
    let r = s.risk_free_rate;
    let sigma = s.asset_volatility;
    let m = r - s.asset_payout_rate - sigma * sigma * 0.5;
    let y = ql_math::scaled_math::hypot(m, (r * 2.).sqrt() * sigma);
    let x = if m.val() < 0. {
        r * 2. / (y - m)
    } else {
        (m + y) / sigma / sigma
    };

    // Average discounted survival for the face and the running coupon.
    // Remaining coupons at time t u have weight 1-u. Use u=w² to
    // remove the inverse square-root singularity of the boundary slope.
    let width = sigma * t.sqrt();
    let shift = m * t;
    let discount = r * t;
    let rule = ql_math::quadrature::gauss_legendre(24);
    let book = |distance: Option<T>| {
        let mut cuts = vec![0., 1.];
        let mut first = 0.25_f64
            .min(1. / discount.val().sqrt())
            .min(width.val() / shift.val().abs());
        if let Some(d) = distance {
            first = first.min(0.125 * d.val() / width.val());
            if shift.val() < 0. {
                // Very low volatility resolves the near-deterministic crossing.
                let middle = (d.val() / -shift.val()).sqrt();
                let span = 6. * width.val() / -shift.val();
                if middle > span && middle - span < 1. {
                    cuts.extend([middle - span, (middle + span).min(1.)]);
                }
            }
        }
        let mut cut = first;
        while cut > 0. && cut < 1. {
            cuts.push(cut);
            cut *= 4.;
        }
        cuts.sort_unstable_by(f64::total_cmp);
        let mut face = T::zero();
        let mut coupon = T::zero();
        for range in cuts.windows(2) {
            let half = 0.5 * (range[1] - range[0]);
            for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
                let w = range[0] + half * (1. + node);
                let u = w * w;
                let weighted = if let Some(d) = distance {
                    let survival = ql_instruments::single_barrier_probabilities(
                        d,
                        shift * u,
                        width * w,
                        T::zero(),
                        false,
                    )
                    .1;
                    survival * w
                } else {
                    // dP(survive)/d log(V/B) at V=B.
                    let a = shift * w / width;
                    (a.norm_pdf() + a * a.norm_cdf()) * 2. / width
                };
                let flow = weighted * (-discount * u).exp() * (weight * half * 2.);
                face += flow;
                coupon += flow * (1. - u);
            }
        }
        (face, coupon * t)
    };
    // Leland–Toft (3–11). At the boundary, smooth pasting the
    // equity gives this linear equation for the liquidation trigger.
    let (a, b) = book(None);
    let trigger = ((p * a + c * b - tax * c * (x / r))
        / (T::one() + alpha * x + (T::one() - alpha) * (a + r * b)))
        .max_val(T::zero());
    let (pv, shield, loss, debt) = if v.val() <= trigger.val() {
        (T::one(), T::zero(), v * alpha, (T::one() - alpha) * v)
    } else if trigger.val() == 0. {
        let face = ql_math::ou_moments::decay_ratio(discount);
        let coupon = t * ql_math::ou_moments::decay_moment2(discount);
        (T::zero(), tax * c / r, T::zero(), p * face + c * coupon)
    } else {
        let d = ql_math::scaled_math::log_ratio(v, trigger);
        let lp = -x * d;
        let pv = lp.exp();
        let (face, coupon) = book(Some(d));
        // Discounted recovery at default is 1 - face - r * coupon.
        let recovery = (T::one() - alpha) * trigger;
        let debt = p * face + c * coupon + recovery * (T::one() - face - r * coupon);
        (pv, tax * c * (-lp.exp_m1() / r), alpha * trigger * pv, debt)
    };
    let firm = if v.val() <= trigger.val() {
        debt
    } else {
        v + shield - loss
    };
    DuffieSingletonLelandToftReport {
        characteristic_exponent_x: x,
        endogenous_default_boundary_vb: trigger,
        arrow_debreu_default_pv: pv,
        tax_shield_present_value: shield,
        bankruptcy_cost_present_value: loss,
        total_levered_firm_value: firm,
        risky_debt_fair_value: debt,
        endogenous_equity_value: firm - debt,
        structural_credit_spread_bps: if debt.val() == 0. && p.val() == 0. && c.val() == 0. {
            T::zero()
        } else {
            (c / debt - r) * 1e4
        },
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LandoJltMarkovMigrationSpec<T: Real = f64> {
    pub ig_to_hy_rate: T,
    pub ig_to_default_rate: T,
    pub hy_to_ig_rate: T,
    pub hy_to_ccc_rate: T,
    pub hy_to_default_rate: T,
    pub ccc_to_hy_rate: T,
    pub ccc_to_default_rate: T,
    pub risk_premium_multiplier_pi: T,
    pub recovery_rate: T,
    pub risk_free_rate: T,
    pub horizon_years: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LandoJltMarkovMigrationReport<T: Real = f64> {
    pub ig_transition_probs_q: [T; 4],
    pub hy_transition_probs_q: [T; 4],
    pub ccc_transition_probs_q: [T; 4],
    pub row_sum_stochastic_error: T,
    pub ig_risky_zero_bond_price: T,
    pub hy_risky_zero_bond_price: T,
    pub ccc_risky_zero_bond_price: T,
    pub ig_credit_spread_bps: T,
    pub hy_credit_spread_bps: T,
    pub ig_to_hy_downgrade_price_loss: T,
}

// The live transition matrix is diag(exp(log_scale)) * live. Normally
// the scale is survival and each live row is conditional on survival.
pub(super) struct Migration<T> {
    pub(super) log_scale: Vec<T>,
    live: Vec<T>,
    joint: bool,
    default_per_year: Vec<T>,
    pub(super) time: T,
}

// A constant killing rate commutes with the live generator on each
// connected block. Include active zero transitions in the same block.
fn common_killing_rates<T: Real>(q: &[T], m: usize) -> Vec<f64> {
    let n = m - 1;
    let mut group = (0..n).collect::<Vec<_>>();
    let mut rate = q
        .chunks_exact(m)
        .take(n)
        .map(|row| row[n].val())
        .collect::<Vec<_>>();
    for (i, row) in q.chunks_exact(m).take(n).enumerate() {
        for (j, x) in row[..n].iter().enumerate() {
            let (a, b) = (group[i], group[j]);
            if a == b || x.same_value_and_risk(&T::zero()) {
                continue;
            }
            // At most n − 1 merges, each a single scan.
            let common = rate[i].min(rate[j]);
            for (g, h) in group.iter_mut().zip(&mut rate) {
                if *g == a || *g == b {
                    *g = a;
                    *h = common;
                }
            }
        }
    }
    rate
}

impl<T: Real> Migration<T> {
    // Include paths through every rating plus twelve terms.
    // Even MAX * (1/4)^255 / 256! is below the subnormal range.
    fn terms(m: usize) -> usize {
        (12 + m).min(256).max(12 + T::derivative_order())
    }

    pub(super) fn new(q: &[T], m: usize, t: T) -> Result<Self, &'static str> {
        let n = m - 1;
        if !t.all_lanes_finite() || t.val() < 0. || q.iter().any(|x| !x.all_lanes_finite()) {
            return Err("unrepresentable migration generator or time");
        }
        let common = common_killing_rates(q, m);
        // A vanishing switch to a safer rating can give conditional
        // weights exponentially large derivatives. Keep the joint law
        // when the switch is tiny relative to the difference in killing.
        let joint = q.chunks_exact(m).take(n).any(|row| {
            row[..n].iter().enumerate().any(|(j, x)| {
                let gap = row[n].val() - q[j * m + n].val();
                gap > 0. && x.val() <= gap * f64::EPSILON.sqrt() && x.has_nonzero_derivative_lanes()
            })
        });
        let mut a = q.to_vec();
        for (i, row) in a.chunks_exact_mut(m).take(n).enumerate() {
            if common[i] > 0. {
                row[n] -= T::from_f64(common[i]);
                row[i] = T::zero();
                row[i] = -row.iter().copied().fold(T::zero(), |sum, x| sum + x);
            }
        }
        let exit = a.iter().map(|x| x.val().abs()).fold(0., f64::max);
        // ||Q dt||_∞ <= 1/4. Scale the product when dt alone underflows.
        let s = (exit.log2() + t.val().log2() + 3.).ceil().max(0.) as i32;
        let factor = ql_ad::ScaledJetCoeff::from_f64(1.).scale_exp2(-i64::from(s));
        let dt = if s > 1022 {
            T::sum_products(&[(factor, [t])])
        } else {
            t * factor.to_f64()
        };
        // Only scale the transient block. Then the last column of
        // the series is PD/dt, even for dt = 0 or a subnormal PD.
        for row in a.chunks_exact_mut(m) {
            for x in &mut row[..n] {
                *x = if s > 1022 || dt.val().is_subnormal() {
                    T::sum_products(&[(factor, [*x, t])])
                } else {
                    *x * dt
                };
            }
        }

        let mut p = a.clone();
        let mut term = a.clone();
        let mut next = vec![T::zero(); m * m];
        for i in 0..m {
            p[i * m + i] += T::one();
        }
        for order in 2..=Self::terms(m) {
            crate::mat_mul_flat(&term, &a, &mut next, m);
            for k in 0..m * m {
                term[k] = next[k] / order as f64;
                p[k] += term[k];
            }
        }
        let mut result = Self {
            time: dt,
            joint,
            log_scale: Vec::with_capacity(n),
            default_per_year: Vec::with_capacity(n),
            live: Vec::with_capacity(n * n),
        };
        for row in p.chunks_exact(m).take(n) {
            result.default_per_year.push(row[n]);
            let pd = row[n] * dt;
            result
                .log_scale
                .push(if joint { T::zero() } else { (-pd).ln_1p() });
            let mass = if joint { T::one() - pd } else { T::one() };
            let total = row[..n].iter().copied().fold(T::zero(), |sum, x| sum + x);
            result
                .live
                .extend(row[..n].iter().map(|&x| (x / total) * mass));
        }
        let (live, rest) = next.split_at_mut(n * n);
        let (defaults, logs) = rest.split_at_mut(n);
        for step in (0..s).rev() {
            let time = if step == 0 { t } else { result.time * 2. };
            for i in 0..n {
                let dst = &mut live[i * n..(i + 1) * n];
                let (d, lp) = result.advance(i, result.live_row(i), dst, &mut term[..n]);
                let rate = result.default_per_year[i];
                let log = result.log_scale[i];
                // P(D by 2t) = P(D by t) + S(t) P(D in the next t | alive).
                let mean = rate + (log.exp() * d - rate) * 0.5;
                defaults[i] = mean;
                logs[i] = if joint {
                    // Resolve the smaller mass directly and conserve the
                    // other even through many fast-migration squarings.
                    let mass = result.live_mass(dst);
                    if mean.val() * time.val() < 0.5 {
                        let survival = T::one() - mean * time;
                        for p in dst {
                            *p = (*p / mass) * survival;
                        }
                    } else {
                        defaults[i] = (T::one() - mass) / time;
                    }
                    T::zero()
                } else if mean.val() * time.val() < 0.5 {
                    (-mean * time).ln_1p()
                } else {
                    log + lp
                };
            }
            result.time = time;
            result.live.copy_from_slice(live);
            result.default_per_year.copy_from_slice(defaults);
            result.log_scale.copy_from_slice(&logs[..n]);
        }
        // Restore the removed hazard in logs, retaining PD/time at zero.
        for ((lp, d), common) in result
            .log_scale
            .iter_mut()
            .zip(&mut result.default_per_year)
            .zip(common)
        {
            if common > 0. {
                let hazard = t * common;
                let rate = ql_math::ou_moments::decay_ratio(hazard) * common;
                let survival = (-hazard).exp();
                *lp -= hazard;
                *d = rate + survival * *d;
            }
        }
        if result
            .default_per_year
            .iter()
            .any(|x| !x.all_lanes_finite() || x.val() < 0.)
            || result
                .log_scale
                .iter()
                .any(|x| !x.all_lanes_finite() || x.val() > 0.)
            || result
                .live
                .iter()
                .any(|x| !x.all_lanes_finite() || !(0.0..=1. + 1e-12).contains(&x.val()))
        {
            return Err("invalid migration probabilities");
        }
        Ok(result)
    }

    pub(super) fn live_row(&self, i: usize) -> &[T] {
        let n = self.log_scale.len();
        &self.live[i * n..(i + 1) * n]
    }

    pub(super) fn live_mass(&self, row: &[T]) -> T {
        if self.joint {
            row.iter().copied().fold(T::zero(), |s, x| s + x)
        } else {
            T::one()
        }
    }

    pub(super) fn default_mass(&self, rate: T, log: T) -> T {
        if self.joint {
            rate * self.time
        } else {
            -log.exp_m1()
        }
    }

    pub(super) fn default_probability(&self, i: usize) -> T {
        self.default_mass(self.default_per_year[i], self.log_scale[i])
    }

    // Propagate a live row, returning PD per year and the log scale increment.
    pub(super) fn advance(
        &self,
        start: usize,
        row: &[T],
        next: &mut [T],
        weights: &mut [T],
    ) -> (T, T) {
        if self.joint {
            next.fill(T::zero());
            let mut rate = T::zero();
            for (i, &p) in row.iter().enumerate() {
                rate += p * self.default_per_year[i];
                for (v, &x) in next.iter_mut().zip(self.live_row(i)) {
                    *v += p * x;
                }
            }
            return (rate, self.log_scale[start]);
        }
        let pivot = row
            .iter()
            .zip(&self.log_scale)
            .filter(|(p, _)| p.val() > 0.)
            .map(|(_, lp)| lp.val())
            .fold(f64::NEG_INFINITY, f64::max);
        let mut total = T::zero();
        for ((w, &p), &lp) in weights.iter_mut().zip(row).zip(&self.log_scale) {
            *w = discounted_fraction(lp - pivot, p, T::one());
            total += *w;
        }
        next.fill(T::zero());
        for (i, &w) in weights.iter().enumerate() {
            let weight = w / total;
            for (p, &x) in next.iter_mut().zip(self.live_row(i)) {
                *p += weight * x;
            }
        }
        let mass = next.iter().copied().fold(T::zero(), |sum, x| sum + x);
        for p in next {
            *p /= mass;
        }

        // Center the default rates before taking the conditional mean.
        let floor = self
            .default_per_year
            .iter()
            .map(|x| x.val())
            .fold(f64::INFINITY, f64::min);
        let mean = row
            .iter()
            .zip(&self.default_per_year)
            .fold(T::from_f64(floor), |sum, (&p, &x)| sum + p * (x - floor));
        let lp = if mean.val() * self.time.val() < 0.5 {
            (-mean * self.time).ln_1p()
        } else {
            total.ln() + pivot
        };
        (mean, lp)
    }

    pub(super) fn row(&self, i: usize) -> impl Iterator<Item = T> + '_ {
        let lp = self.log_scale[i];
        let live = lp.exp();
        self.live_row(i)
            .iter()
            .map(move |&x| x * live)
            .chain(std::iter::once(self.default_probability(i)))
    }

    pub(super) fn matrix<const N: usize>(&self) -> [[T; N]; N] {
        let mut p = [[T::zero(); N]; N];
        for (i, row) in p.iter_mut().enumerate().take(N - 1) {
            for (target, x) in row.iter_mut().zip(self.row(i)) {
                *target = x;
            }
        }
        p[N - 1][N - 1] = T::one();
        p
    }

    fn log_payoff(&self, i: usize, rec: T) -> T {
        let lp = self.log_scale[i];
        let mass = self.live_mass(self.live_row(i));
        if rec.val() == 0. && !rec.has_nonzero_derivative_lanes() {
            lp + mass.ln()
        } else {
            log_credit_payoff(lp.exp() * mass, self.default_probability(i), rec)
        }
    }

    // JLT Eq (3). The risk-free discount cancels. Using PD per year
    // removes the singularity at zero maturity and preserves its jets.
    pub(super) fn spread(&self, i: usize, rec: T) -> T {
        let loss = (T::one() - rec) * self.default_per_year[i];
        if loss.val() * self.time.val() < 0.5 {
            loss * ql_math::ou_moments::log_ratio(-loss * self.time)
        } else {
            -self.log_payoff(i, rec) / self.time
        }
    }
}

pub(super) fn row_sum_error<T: Real>(p: &[[T; 4]; 4]) -> T {
    p.iter().fold(T::zero(), |error, row| {
        let sum = row.iter().copied().fold(T::zero(), |sum, x| sum + x);
        error.max_val((sum - T::one()).abs())
    })
}

/// Panics on nonfinite inputs, negative rates/multiplier/horizon, or recovery
/// outside [0, 1]. Risk-free rates may be negative. No probability/price floors.
pub fn evaluate_lando_jlt_markov_rating_migration<T: Real>(
    spec: &LandoJltMarkovMigrationSpec<T>,
) -> LandoJltMarkovMigrationReport<T> {
    let rates = [
        spec.ig_to_hy_rate,
        spec.ig_to_default_rate,
        spec.hy_to_ig_rate,
        spec.hy_to_ccc_rate,
        spec.hy_to_default_rate,
        spec.ccc_to_hy_rate,
        spec.ccc_to_default_rate,
    ];
    let pi = spec.risk_premium_multiplier_pi;
    let mat = spec.horizon_years;
    assert!(
        rates
            .iter()
            .chain([&pi, &mat])
            .all(|r| r.all_lanes_finite() && r.val() >= 0.)
            && spec.risk_free_rate.all_lanes_finite()
            && spec.recovery_rate.all_lanes_finite()
            && (0.0..=1.0).contains(&spec.recovery_rate.val()),
        "migration requires finite nonnegative generator inputs/horizon and recovery in [0, 1]"
    );
    let [l01, l03, l10, l12, l13, l21, l23] =
        rates.map(|rate| crate::migration_intensity(rate, pi));

    let z = T::zero();
    let generator = [
        [-(l01 + l03), l01, z, l03],
        [l10, -(l10 + l12 + l13), l12, l13],
        [z, l21, -(l21 + l23), l23],
        [z, z, z, z],
    ];
    assert!(
        generator.iter().flatten().all(|x| x.val().is_finite()),
        "unrepresentable migration generator"
    );
    let law = Migration::new(generator.as_flattened(), 4, mat)
        .expect("unstable migration transition probabilities");
    let p_q = law.matrix::<4>();
    let max_err = row_sum_error(&p_q);

    let rec = spec.recovery_rate;
    let payoff: [T; 3] = std::array::from_fn(|i| law.log_payoff(i, rec));
    let [b_ig, b_hy, b_ccc] = payoff.map(|lp| (lp - spec.risk_free_rate * mat).exp());
    let [s_ig_bps, s_hy_bps] = [0, 1].map(|i| law.spread(i, rec) * 1e4);
    let downgrade = if payoff[0].val() >= payoff[1].val() {
        -b_ig * (payoff[1] - payoff[0]).exp_m1()
    } else {
        b_hy * (payoff[0] - payoff[1]).exp_m1()
    };

    LandoJltMarkovMigrationReport {
        ig_transition_probs_q: p_q[0],
        hy_transition_probs_q: p_q[1],
        ccc_transition_probs_q: p_q[2],
        row_sum_stochastic_error: max_err,
        ig_risky_zero_bond_price: b_ig,
        hy_risky_zero_bond_price: b_hy,
        ccc_risky_zero_bond_price: b_ccc,
        ig_credit_spread_bps: s_ig_bps,
        hy_credit_spread_bps: s_hy_bps,
        ig_to_hy_downgrade_price_loss: downgrade,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SchonbucherLandoRecoveryConventionSpec<T: Real = f64> {
    pub par_amount: T,
    pub risk_free_rate: T,
    pub hazard_rate_lambda: T,
    pub recovery_rate: T,
    pub coupon_rate: T,
    pub maturity_years: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SchonbucherLandoRecoveryConventionReport<T: Real = f64> {
    pub rmv_zero_bond_price: T,
    pub rt_zero_bond_price: T,
    pub rfv_zero_bond_price: T,
    pub rmv_implied_spread_bps: T,
    pub rt_implied_spread_bps: T,
    pub rfv_implied_spread_bps: T,
    pub rt_minus_rmv_jensen_wedge: T,
    pub rfv_minus_rt_discounting_wedge: T,
    pub rfv_coupon_bond_fair_value: T,
}

// Keep the currency scale and discount together when the latter alone
// would overflow or underflow.
pub(super) fn discounted_fraction<T: Real>(log: T, amount: T, share: T) -> T {
    if log.val() == f64::NEG_INFINITY && amount.all_lanes_finite() && share.all_lanes_finite() {
        return T::zero();
    }
    if log.val().abs() < 500. {
        return amount * (share * log.exp());
    }
    let factor = ql_math::scaled_math::scaled_exp(ql_ad::ScaledJetCoeff::from_f64(log.val()));
    T::sum_products(&[(factor, [amount, share, (log - log.val()).exp()])])
}

/// Constant hazard and continuous coupons. Treasury recovery delivers a
/// fraction of the risk-free zero. Face recovery pays that fraction of
/// par immediately at default. At zero maturity all bonds pay par, with
/// limiting spreads equal to hazard times loss given default.
///
/// Panics on invalid par, hazard, recovery, maturity or nonfinite inputs.
/// Signed risk-free rates are admitted.
pub fn evaluate_schonbucher_lando_rmv_rt_rfv_recovery_triangle<T: Real>(
    spec: &SchonbucherLandoRecoveryConventionSpec<T>,
) -> SchonbucherLandoRecoveryConventionReport<T> {
    assert!(
        [
            spec.par_amount,
            spec.risk_free_rate,
            spec.hazard_rate_lambda,
            spec.recovery_rate,
            spec.coupon_rate,
            spec.maturity_years
        ]
        .iter()
        .all(|x| x.val().is_finite())
            && spec.par_amount.val() > 0.0
            && spec.hazard_rate_lambda.val() >= 0.0
            && spec.maturity_years.val() >= 0.0
            && (0.0..=1.0).contains(&spec.recovery_rate.val()),
        "recovery pricing requires finite positive par, nonnegative hazard/maturity and recovery in [0, 1]"
    );
    let f = spec.par_amount;
    let r = spec.risk_free_rate;
    let lam = spec.hazard_rate_lambda;
    let rec = spec.recovery_rate;
    use ql_math::ou_moments::{decay_ratio, exponential_b, log_ratio};
    let mat = spec.maturity_years;
    let x = lam * mat;
    let y = r * mat;
    let z = (r + lam) * mat;
    let lgd = T::one() - rec;
    let spread = lgd * lam;
    let b_rmv = discounted_fraction(-(r + spread) * mat, f, T::one());
    let live = discounted_fraction(-z, f, T::one());
    let treasury = discounted_fraction(-y, f, rec * -(-x).exp_m1());
    let b_rt = live + treasury;
    // Reverse the running integration for negative rates so that the
    // annuity factor itself never needs an unbounded exponential.
    let (shift, ann) = if z.val() < 0. {
        (-z, decay_ratio(-z))
    } else {
        (T::zero(), decay_ratio(z))
    };
    let face = discounted_fraction(shift, f, rec * (x * ann));
    let coupon = discounted_fraction(shift, f, spec.coupon_rate * (mat * ann));
    let b_rfv = live + face;

    // E(u) = integral_0^1 exp(-u t) dt. Both price differences are
    // divided differences of E, including their smooth limits at zero.
    let jensen = discounted_fraction(
        -y,
        f,
        lgd * x * (rec * x * exponential_b(lgd * x, rec * x, 1.)),
    );
    let timing = (y.val().abs() <= 32.).then(|| rec * y * exponential_b(y, x, 1.));
    let wedge = timing.map_or_else(|| face - treasury, |d| f * (x * d));

    // Write the credit payoff as 1 - hazard * time * factor before
    // applying -log(payoff)/time. Use log levels for vanishing payoffs.
    let loss_ratio = lgd * decay_ratio(x);
    let no_recovery = rec.val() == 0. && !rec.has_nonzero_derivative_lanes();
    let s_rt = if no_recovery {
        lam
    } else if (x * loss_ratio).val() <= 0.5 {
        lam * loss_ratio * log_ratio(-x * loss_ratio)
    } else {
        -((-x).exp() + rec * -(-x).exp_m1()).ln() / mat
    };
    let factor = timing.map(|d| loss_ratio - y.exp() * d);
    let s_rfv = if no_recovery {
        lam
    } else if let Some(a) = factor
        && (x * a).val() <= 0.5
    {
        lam * a * log_ratio(-x * a)
    } else if z.val() < 0. {
        let q = rec * ann;
        lam * (T::one() - q * log_ratio(x * q))
    } else {
        let q = rec * (x * ann);
        if z.val() + q.val().ln() <= 0. {
            lam - discounted_fraction(z, rec, x * ann).ln_1p() / mat
        } else {
            -(y + ((-z).exp() + q).ln()) / mat
        }
    };
    SchonbucherLandoRecoveryConventionReport {
        rmv_zero_bond_price: b_rmv,
        rt_zero_bond_price: b_rt,
        rfv_zero_bond_price: b_rfv,
        rmv_implied_spread_bps: spread * 1e4,
        rt_implied_spread_bps: s_rt * 1e4,
        rfv_implied_spread_bps: s_rfv * 1e4,
        rt_minus_rmv_jensen_wedge: jensen,
        rfv_minus_rt_discounting_wedge: wedge,
        rfv_coupon_bond_fair_value: b_rfv + coupon,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DuffieLandoNoisyCreditSpec<T: Real = f64> {
    pub reported_log_distance_x_hat: T,
    pub initial_log_distance_x0: T,
    pub asset_volatility_sigma: T,
    pub risk_free_rate: T,
    pub payout_rate_delta: T,
    pub report_age_t0: T,
    pub accounting_noise_std_a: T,
    pub recovery_rate: T,
    pub horizon_tau: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DuffieLandoNoisyCreditReport<T: Real = f64> {
    pub posterior_mean_distance: T,
    pub noisy_accounting_survival_prob: T,
    pub instantaneous_default_intensity: T,
    pub noisy_credit_spread_bps: T,
    pub transparent_black_cox_spread_bps: T,
    pub accounting_opacity_spread_premium_bps: T,
}

fn log_credit_payoff<T: Real>(survival: T, default: T, recovery: T) -> T {
    let loss = (T::one() - recovery) * default;
    if loss.val() < 0.5 {
        (-loss).ln_1p()
    } else {
        (survival + recovery * default).ln()
    }
}

/// One noisy report of log distance with zero-mean additive noise. Both
/// spreads quote a zero paying recovery at maturity. Their signed difference
/// can be negative when the report understates the likely distance.
pub fn evaluate_duffie_lando_noisy_accounting_credit_spread<T: Real>(
    spec: &DuffieLandoNoisyCreditSpec<T>,
) -> DuffieLandoNoisyCreditReport<T> {
    let y = spec.reported_log_distance_x_hat;
    let x0 = spec.initial_log_distance_x0;
    let sig = spec.asset_volatility_sigma;
    let m = spec.risk_free_rate - spec.payout_rate_delta - sig * sig * 0.5;
    let age = spec.report_age_t0;
    let a = spec.accounting_noise_std_a;
    let tau = spec.horizon_tau;
    let drift = m * tau;
    let width = if tau.val() == 0. {
        T::zero()
    } else {
        sig * tau.sqrt()
    };
    let known = |x: T| {
        let (p, s) = if x.val() <= 0. || (width.val() == 0. && (x + drift).val() <= 0.) {
            (T::one(), T::zero())
        } else if width.val() == 0. {
            (T::zero(), T::one())
        } else {
            let (p, s, ..) =
                ql_instruments::single_barrier_probabilities(x, drift, width, T::zero(), false);
            (p, s)
        };
        (x, T::zero(), s, p)
    };
    let (_, _, surv_bc, pd_bc) = known(y);
    let (mean_x, intensity, surv, pd) = if a.val() == 0. {
        (y, T::zero(), surv_bc, pd_bc)
    } else if age.val() == 0. || sig.val() == 0. {
        known(x0 + m * age)
    } else {
        let prior = sig * age.sqrt();
        let norm = ql_math::scaled_math::hypot(prior, a);
        let beta = a * (prior / norm);
        let mean = y * (prior / norm) * (prior / norm) + (x0 + m * age) * (a / norm) * (a / norm);
        let k = x0 * 2. / prior / prior;
        let (boundary, mean, s, p) =
            ql_instruments::duffie_lando_posterior(mean, beta, k, drift, width);
        (mean, x0 / age * boundary / beta, s, p)
    };
    let spread = |s: T, p: T, hazard: T| {
        if tau.val() == 0. {
            (T::one() - spec.recovery_rate) * hazard * 1e4
        } else {
            -log_credit_payoff(s, p, spec.recovery_rate) / tau * 1e4
        }
    };
    let sp_dl = spread(surv, pd, intensity);
    let sp_bc = spread(surv_bc, pd_bc, T::zero());
    DuffieLandoNoisyCreditReport {
        posterior_mean_distance: mean_x,
        noisy_accounting_survival_prob: surv,
        instantaneous_default_intensity: intensity,
        noisy_credit_spread_bps: sp_dl,
        transparent_black_cox_spread_bps: sp_bc,
        accounting_opacity_spread_premium_bps: sp_dl - sp_bc,
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BieleckiRatingStepUpCouponBondSpec<T: Real = f64> {
    pub base_coupon_rate_c0: T,
    pub downgrade_step_up_spread_dc: T,
    pub ig_to_hy_downgrade_intensity_lambda_down: T,
    pub hy_to_ig_upgrade_intensity_lambda_up: T,
    pub ig_default_hazard_rate_lambda_d_ig: T,
    pub hy_default_hazard_rate_lambda_d_hy: T,
    pub recovery_rate_r: T,
    pub ois_discount_rate_r: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BieleckiRatingStepUpCouponBondReport<T: Real = f64> {
    pub terminal_ig_survival_probability: T,
    pub terminal_hy_downgraded_probability: T,
    pub cumulative_default_probability: T,
    pub uncovenanted_straight_bond_value: T,
    pub step_up_coupon_protection_pv: T,
    pub step_up_covenanted_bond_value: T,
    /// Step-up PV divided by the positive loss relative to staying IG.
    /// Zero if the downgrade causes no positive loss.
    pub downgrade_loss_hedge_ratio: T,
}

/// Exponential of a two-state transient Markov generator. Row deficits are
/// default intensities. Zero and repeated eigenvalues retain their full jets.
pub fn try_markov_transition_2x2<T: Real>(
    a: [[T; 2]; 2],
    dt: T,
) -> Result<[[T; 2]; 2], &'static str> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if a.iter().flatten().any(|x| !x.all_lanes_finite()) {
            return Err("invalid transient two-state generator");
        }
        let rows = two_state_default([a[0][1], a[1][0]], a.map(|r| -(r[0] + r[1])), dt)?;
        Ok(rows.map(|r| [r[0], r[1]]))
    })
}

// Return both live states and the absorbing default column. Accumulating
// the latter directly retains default intensities smaller than one ulp
// of a competing migration intensity.
pub(super) fn two_state_default<T: Real>(
    switching: [T; 2],
    default: [T; 2],
    dt: T,
) -> Result<[[T; 3]; 2], &'static str> {
    if switching
        .iter()
        .chain(&default)
        .chain([&dt])
        .any(|x| !x.all_lanes_finite() || x.val() < 0.0)
    {
        return Err("invalid transient two-state generator");
    }
    let [b, c] = switching.map(|x| x * dt);
    let [u, v] = default.map(|x| x * dt);
    let (a, d) = (b + u, c + v);
    if !a.all_lanes_finite() || !d.all_lanes_finite() {
        return Err("unrepresentable two-state scale");
    }
    let h = a * 0.5 + d * 0.5;
    let x = (d - a) * 0.5;
    let scale = a.val().max(d.val()).max(1.0);
    let y = x / scale;
    let bc = (b / scale) * (c / scale);
    let gap2 = y * y + bc;
    let out = if gap2.val().sqrt() * scale <= 0.5 {
        // cosh(r) and sinh(r)/r as analytic series in r².
        let z = x * x + b * c;
        let mut ch = T::one();
        let mut sh = T::one();
        for n in (1..=16).rev() {
            ch = T::one() + z * ch / ((2 * n - 1) * (2 * n)) as f64;
            sh = T::one() + z * sh / ((2 * n) * (2 * n + 1)) as f64;
        }
        let e = (-h).exp();
        let ss = e * sh;
        // The default column is c0 + ss * (u,v). Near zero write
        // c0 = det * sum (-1)^k h_k(s,f)/(k+2)! in the two decay rates.
        let common = if h.val() <= 1.0 {
            let det = u * d + b * v;
            let (mut prev, mut term) = (T::zero(), T::one());
            let mut sum = T::zero();
            for (k, &coeff) in ql_math::ou_moments::INV_FACTORIAL[2..].iter().enumerate() {
                sum += term * if k % 2 == 0 { coeff } else { -coeff };
                (prev, term) = (term, h * 2.0 * term - det * prev);
            }
            det * sum
        } else {
            T::one() - e * (ch + h * sh)
        };
        [
            [e * ch + ss * x, ss * b, common + ss * u],
            [ss * c, e * ch - ss * x, common + ss * v],
        ]
    } else {
        // Rationalize the slow eigenvalue and the two projectors. Direct
        // h-r and r-|x| each erase a small but representable mode.
        let r = gap2.sqrt();
        let f = h / scale + r;
        let product_over_fast = |p: T, q: T| {
            if p.val() > q.val() {
                ((p / scale) / f) * q
            } else {
                ((q / scale) / f) * p
            }
        };
        let slow = product_over_fast(u, d) + product_over_fast(b, v);
        let ep = (-slow).exp();
        let em = if (f.val() * scale).is_finite() {
            (-f * scale).exp()
        } else {
            T::zero()
        };
        let ss = (ep - em) / (r * 2.0);
        let (plus, minus) = if y.val() >= 0.0 {
            (r + y, bc / (r + y))
        } else {
            (bc / (r - y), r - y)
        };
        let common = -(-slow).exp_m1() - ss * (slow / scale);
        [
            [em + ss * plus, ss * (b / scale), common + ss * (u / scale)],
            [ss * (c / scale), em + ss * minus, common + ss * (v / scale)],
        ]
    };
    if out
        .iter()
        .flatten()
        .any(|x| !x.all_lanes_finite() || !(0.0..=1.0 + 1e-12).contains(&x.val()))
    {
        Err("invalid two-state transition")
    } else {
        Ok(out)
    }
}

/// Four equally spaced dates over T years, with 100 face. Annual coupon
/// rates accrue over T/4. The step-up applies in HY at each payment date.
/// Recovery is paid at the first scheduled date following default.
pub fn evaluate_bielecki_rating_step_up_coupon_bond<T: Real>(
    spec: &BieleckiRatingStepUpCouponBondSpec<T>,
) -> BieleckiRatingStepUpCouponBondReport<T> {
    let c0 = spec.base_coupon_rate_c0.max_val(T::zero());
    let dc = spec.downgrade_step_up_spread_dc.max_val(T::zero());
    let l_down = spec
        .ig_to_hy_downgrade_intensity_lambda_down
        .max_val(T::zero());
    let l_up = spec.hy_to_ig_upgrade_intensity_lambda_up.max_val(T::zero());
    let ld_ig = spec.ig_default_hazard_rate_lambda_d_ig.max_val(T::zero());
    let ld_hy = spec.hy_default_hazard_rate_lambda_d_hy.max_val(T::zero());
    let rec = spec.recovery_rate_r.max_val(T::zero()).min_val(T::one());
    let r = spec.ois_discount_rate_r;
    let t_mat = spec.maturity_years_t.max_val(T::zero());

    let dt = t_mat * 0.25;
    let mut p_ig = T::one();
    let mut p_hy = T::zero();
    let mut p_def = T::zero();

    let mut pv_base_coupons = T::zero();
    let mut pv_step_up_coupons = T::zero();
    let mut pv_recovery = T::zero();
    // Factor out the common kill rate so that a small hazard gap
    // remains visible even when the two bond prices round together.
    let common = ld_ig.min_val(ld_hy);
    let common_live = (-common * dt).exp();
    let common_default = -(-common * dt).exp_m1();
    let pure_live = (-ld_ig * dt).exp();
    let pure_extra = -(-(ld_ig - common) * dt).exp_m1();
    let [[p_ig_ig, p_ig_hy, p_ig_def], [p_hy_ig, p_hy_hy, p_hy_def]] =
        two_state_default([l_down, l_up], [ld_ig - common, ld_hy - common], dt)
            .expect("invalid two-state rating generator");

    let c0_100_dt = dt * 100. * c0;
    let dc_100_dt = dt * 100. * dc;
    let rec_100 = rec * 100.;
    let df_change = (-r * dt).exp_m1();
    let mut df_t = T::zero();
    let mut extra_default = T::zero();
    let mut downgrade_drag = T::zero();
    for step in 1..=4 {
        let df = (-r * dt * (step as f64)).exp();
        df_t = df;
        let next_ig = (p_ig * p_ig_ig + p_hy * p_hy_ig) * common_live;
        let next_hy = (p_ig * p_ig_hy + p_hy * p_hy_hy) * common_live;
        let d_def =
            (p_ig + p_hy) * common_default + common_live * (p_ig * p_ig_def + p_hy * p_hy_def);
        extra_default = extra_default * pure_live
            + common_live * (p_ig * (p_ig_def - pure_extra) + p_hy * (p_hy_def - pure_extra));

        p_ig = next_ig;
        p_hy = next_hy;
        p_def += d_def;
        pv_base_coupons += df * c0_100_dt * (p_ig + p_hy);
        pv_step_up_coupons += df * dc_100_dt * p_hy;
        pv_recovery += df * rec_100 * d_def;

        // Sum by parts. Excess cumulative default removes the coupon
        // and either advances recovery or loses principal on the last date.
        let loss = if step == 4 {
            (T::one() - rec) * 100.
        } else {
            rec_100 * df_change
        };
        downgrade_drag += df * extra_default * (c0_100_dt + loss);
    }
    let straight_val = pv_base_coupons + pv_recovery + T::from_f64(100.) * df_t * (p_ig + p_hy);
    let covenanted_val = straight_val + pv_step_up_coupons;
    let hedge_ratio = if downgrade_drag.val() > 0. {
        pv_step_up_coupons / downgrade_drag
    } else {
        T::zero()
    };

    BieleckiRatingStepUpCouponBondReport {
        terminal_ig_survival_probability: p_ig,
        terminal_hy_downgraded_probability: p_hy,
        cumulative_default_probability: p_def,
        uncovenanted_straight_bond_value: straight_val,
        step_up_coupon_protection_pv: pv_step_up_coupons,
        step_up_covenanted_bond_value: covenanted_val,
        downgrade_loss_hedge_ratio: hedge_ratio,
    }
}
